//! Read an agent directory, check every reference, and build the bundle.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use golem_context_dir::parse_front_matter;
use golem_core::prompt::{sha256_hex, FrozenPrompt};
use golem_core::spec::Bundle;
use golem_core::types::{ToolSearch, MIN_MAX_MODEL_CALLS};
use golem_mcp::bridge::config::HookKind;
use golem_mcp::bridge::Config;

use crate::bundle;
use crate::dir::{Dir, DirError};
use crate::error::{did_you_mean, LoadError};
use crate::files::{
    AgentFile, BudgetSection, DelegationSection, Persona, ProfileFile, PromptSection,
    SkillsSection, SoulSection, WordsFile, WordsRef,
};
use crate::hook::hook_key;
use crate::prompt_lock::{self, FragmentSource, PromptVariant};
use crate::search;
use crate::warn;

/// One skill as the bundle holds it.
#[derive(Clone, Debug)]
pub struct Skill {
    /// Skill id (the file stem).
    pub id: String,
    /// Display name from frontmatter.
    pub name: String,
    /// Short description for listings.
    pub description: String,
    /// Tool names required before this skill may load.
    pub requires: Vec<String>,
    /// Markdown body after frontmatter.
    pub body: String,
}

/// One profile, resolved.
#[derive(Clone, Debug)]
pub struct ResolvedProfile {
    /// Profile name from `[delegation.profiles]`.
    pub name: String,
    /// One-line purpose for the delegate tool.
    pub purpose: String,
    /// Persona mode string (`fixed` or `from_call`).
    pub persona: String,
    /// Whether the call supplies persona text.
    pub from_call: bool,
    /// Tools this profile may grant.
    pub tools: Vec<String>,
    /// Skill ids this profile may load.
    pub skills: Vec<String>,
    /// Model-call budget for a sub agent using this profile.
    pub model_calls: u32,
    /// Tool-call budget for a sub agent using this profile.
    pub tool_calls: u32,
    /// Fixed model name, when set.
    pub model: Option<String>,
    /// Profile prompt files joined with blank lines, as for the session agent.
    pub persona_prompt: String,
    /// This profile's deferred tools, when its `[hands]` has a search table.
    pub tool_search: Option<ToolSearch>,
}

/// A checked agent directory.
pub struct Agent {
    agent: AgentFile,
    prompt: String,
    frozen_prompt: FrozenPrompt,
    prompt_fragments: Vec<FragmentSource>,
    prompt_is_sectioned: bool,
    prompt_variants: Vec<PromptVariant>,
    session_prompt_paths: Vec<(String, String)>,
    profile_prompts: Vec<(String, String, String, Vec<String>)>,
    mcp: Config,
    declared: BTreeMap<String, (bool, bool)>,
    tools: Vec<String>,
    skills: BTreeMap<String, Skill>,
    session_skills: Option<Vec<String>>,
    skills_section: Option<SkillsSection>,
    skills_dir: Option<String>,
    all_skill_ids: BTreeSet<String>,
    profile_file_stems: BTreeSet<String>,
    listed_profiles: BTreeSet<String>,
    profiles: Vec<ResolvedProfile>,
    tool_search: Option<ToolSearch>,
    words: Option<WordsFile>,
    resolved_words_toml: Option<String>,
    files: BTreeMap<String, Vec<u8>>,
    bundle: Bundle,
    warnings: Vec<String>,
}

impl Agent {
    /// Read and check every file. Nothing is reached over the network.
    ///
    /// `models` is every model name the binary registered.
    pub fn load(dir: &Path, models: &[&str]) -> Result<Self, Vec<LoadError>> {
        let mut dir = match Dir::open(dir) {
            Ok(d) => d,
            Err(e) => {
                return Err(vec![LoadError {
                    file: "agent.toml".to_string(),
                    message: e.to_string(),
                }]);
            }
        };

        let agent_bytes = match dir.read("agent.toml") {
            Ok(b) => b,
            Err(DirError::NotFound) => {
                return Err(vec![LoadError {
                    file: "agent.toml".to_string(),
                    message: "not found".to_string(),
                }]);
            }
            Err(e) => {
                return Err(vec![LoadError {
                    file: "agent.toml".to_string(),
                    message: dir_err_message(e),
                }]);
            }
        };

        let agent: AgentFile = match std::str::from_utf8(agent_bytes)
            .ok()
            .and_then(|t| toml::from_str(t).ok())
        {
            Some(a) => a,
            None => {
                let msg = match std::str::from_utf8(agent_bytes) {
                    Ok(t) => match toml::from_str::<AgentFile>(t) {
                        Ok(_) => "invalid agent.toml".to_string(),
                        Err(e) => normalize_toml_err(&e.to_string()),
                    },
                    Err(_) => "invalid utf-8".to_string(),
                };
                return Err(vec![LoadError {
                    file: "agent.toml".to_string(),
                    message: msg,
                }]);
            }
        };

        let mut errs = Vec::new();
        let model_set: BTreeSet<&str> = models.iter().copied().collect();

        let (prompt_fragments, prompt_is_sectioned, session_prompt_paths) =
            read_session_prompts(&mut dir, &agent.soul, &mut errs);
        let missing_prompt_file = errs
            .iter()
            .any(|e| e.file == "agent.toml" && e.message.starts_with("[soul] prompt "));
        verify_vendored_files(&mut dir, agent.prompt.as_ref(), &mut errs);
        if let Some(model) = &agent.soul.model {
            if !model_set.contains(model.as_str()) {
                errs.push(LoadError {
                    file: "agent.toml".to_string(),
                    message: format!(
                        r#"[soul] model "{model}" is not a model this binary offers: {}"#,
                        models.join(", ")
                    ),
                });
            }
        }

        let (mcp, declared) = read_mcp(&mut dir, &agent.hands.mcp, &agent.hands.tools, &mut errs);

        if agent.budget.model_calls < MIN_MAX_MODEL_CALLS {
            errs.push(LoadError {
                file: "agent.toml".to_string(),
                message: format!(
                    "[budget] model_calls {} is below the minimum of {MIN_MAX_MODEL_CALLS}",
                    agent.budget.model_calls
                ),
            });
        }

        let needs_words = agent.skills.is_some() || agent.delegation.is_some();
        let loaded_words = if needs_words {
            match &agent.words {
                None => {
                    let key = if agent.delegation.is_some() {
                        "[delegation]"
                    } else {
                        "[skills]"
                    };
                    errs.push(LoadError {
                        file: "agent.toml".to_string(),
                        message: format!("{key} needs [words] file"),
                    });
                    LoadedWords::default()
                }
                Some(wref) => read_words(&mut dir, wref, &agent, &mut errs),
            }
        } else {
            LoadedWords::default()
        };
        let words = loaded_words.words;
        let resolved_words_toml = loaded_words.resolved_toml;
        let synthetic_words_file = loaded_words.synthetic_file;

        let skills_section = agent.skills.clone();
        let (skills, session_skills, all_skill_ids) =
            read_skills(&mut dir, &agent, skills_section.as_ref(), &mut errs);

        let session_offered: Vec<&Skill> = match &session_skills {
            Some(ids) => ids.iter().filter_map(|id| skills.get(id)).collect(),
            None => skills.values().collect(),
        };
        let tool_search = search::resolve(
            "agent.toml",
            agent.hands.search.as_ref(),
            &mcp,
            &agent.hands.tools,
            &session_offered,
            &mut errs,
        );

        let listed_profiles: BTreeSet<String> = agent
            .delegation
            .as_ref()
            .map(|d| d.profiles.keys().cloned().collect())
            .unwrap_or_default();

        let (profiles, profile_prompts) = read_delegation(
            &mut dir, &agent, &mcp, &declared, &skills, &model_set, models, &mut errs,
        );

        let prompt_variants = resolve_prompt_variants(
            &agent,
            &declared,
            &prompt_fragments,
            prompt_is_sectioned,
            tool_search.is_some(),
            &mut errs,
        );

        let all_files = dir.all_files();
        if !missing_prompt_file {
            check_unreferenced_prompt_files(
                &all_files,
                &session_prompt_paths,
                &profile_prompts,
                &mut errs,
            );
        }

        if !errs.is_empty() {
            return Err(errs);
        }

        let frozen_prompt = prompt_variants
            .first()
            .map(|v| v.frozen.clone())
            .unwrap_or_default();
        let prompt = frozen_prompt.render();
        let tools = agent.hands.tools.clone();
        let mut files = dir.files().clone();
        if let Some((syn_path, syn_bytes)) = synthetic_words_file {
            files.insert(syn_path, syn_bytes);
        }
        let profile_file_stems = profile_stems_from_paths(&all_files);
        let skills_dir = skills_section.as_ref().map(|s| s.dir.clone());
        let bundle = bundle::build(&agent.agent.id, &files, &frozen_prompt.to_canonical_json());
        let scan_warnings = dir.filesystem_read_warnings();
        let mut loaded = Agent {
            agent,
            prompt,
            frozen_prompt,
            prompt_fragments,
            prompt_is_sectioned,
            prompt_variants,
            session_prompt_paths,
            profile_prompts,
            mcp,
            declared,
            tools,
            skills,
            session_skills,
            skills_section,
            skills_dir,
            all_skill_ids,
            profile_file_stems,
            listed_profiles,
            profiles,
            tool_search,
            words,
            resolved_words_toml,
            files,
            bundle,
            warnings: Vec::new(),
        };
        loaded.warnings = warn::warnings(&loaded, &all_files, &scan_warnings);
        Ok(loaded)
    }

    /// Stable agent id from `agent.toml`.
    pub fn id(&self) -> &str {
        &self.agent.agent.id
    }

    /// Content-addressed bundle over every read file and the session prompt.
    pub fn bundle(&self) -> &Bundle {
        &self.bundle
    }

    /// The prompt files joined with a blank line.
    pub fn prompt(&self) -> &str {
        &self.prompt
    }

    /// Compiled [`FrozenPrompt`] for the default variant.
    pub fn frozen_prompt(&self) -> &FrozenPrompt {
        &self.frozen_prompt
    }

    /// All resolved prompt variants (`default` plus any `[[prompt.variants]]`).
    pub fn prompt_variants(&self) -> &[PromptVariant] {
        &self.prompt_variants
    }

    /// Look up one resolved prompt variant by name.
    pub fn prompt_variant(&self, name: &str) -> Option<&PromptVariant> {
        self.prompt_variants.iter().find(|v| v.name == name)
    }

    /// Configured `[soul] max_bytes` cap, when set.
    pub fn max_prompt_bytes(&self) -> Option<usize> {
        self.agent.soul.max_bytes
    }

    /// Compile the session prompt filtered to the runtime `held` tool set.
    pub fn compile_prompt_for_held(&self, held: &[String]) -> FrozenPrompt {
        let held_set: BTreeSet<String> = held.iter().cloned().collect();
        prompt_lock::compile_frozen_prompt(
            &self.prompt_fragments,
            &held_set,
            self.prompt_is_sectioned,
        )
    }

    pub(crate) fn all_files_map(&self) -> &BTreeMap<String, Vec<u8>> {
        &self.files
    }

    pub(crate) fn resolved_words_toml(&self) -> Option<&str> {
        self.resolved_words_toml.as_deref()
    }

    /// Registered model name, when set on the session agent.
    pub fn model(&self) -> Option<&str> {
        self.agent.soul.model.as_deref()
    }

    /// The held tools, in `[hands] tools` order.
    pub fn tools(&self) -> &[String] {
        &self.tools
    }

    /// `mcp.toml`, decoded.
    pub fn mcp(&self) -> &Config {
        &self.mcp
    }

    /// Path to the MCP config file, relative to the agent directory.
    pub fn mcp_path(&self) -> &str {
        &self.agent.hands.mcp
    }

    /// A file's bytes as the bundle holds them.
    pub fn file(&self, rel: &str) -> Option<&[u8]> {
        self.files.get(rel).map(Vec::as_slice)
    }

    /// Every skill in the bundle, by id.
    pub fn skills(&self) -> &BTreeMap<String, Skill> {
        &self.skills
    }

    /// The session agent's offer: `None` when there is no `[skills]` table or when
    /// `[skills]` omits `offer` (every `*.md` in `dir` is then implicit).
    pub fn session_skills(&self) -> Option<Vec<String>> {
        self.session_skills.clone()
    }

    /// Named sub-agent profiles, in map order.
    pub fn profiles(&self) -> &[ResolvedProfile] {
        &self.profiles
    }

    /// Default profile name from `[delegation]`.
    pub fn default_profile(&self) -> Option<&str> {
        self.agent.delegation.as_ref().map(|d| d.default.as_str())
    }

    /// Decoded `words.toml`, when the agent needed one.
    pub fn words(&self) -> Option<&WordsFile> {
        self.words.as_ref()
    }

    /// Session and child budget from `agent.toml`.
    pub fn budget(&self) -> &BudgetSection {
        &self.agent.budget
    }

    /// Sub-agent delegation settings, when present.
    pub fn delegation(&self) -> Option<&DelegationSection> {
        self.agent.delegation.as_ref()
    }

    /// Warnings `check` prints; they never stop a load.
    pub fn warnings(&self) -> &[String] {
        &self.warnings
    }

    /// The session agent's deferred tools, when `[hands]` has a search table
    /// with at least one group.
    pub fn tool_search(&self) -> Option<&ToolSearch> {
        self.tool_search.as_ref()
    }

    pub(crate) fn declared_tool_names(&self) -> BTreeSet<String> {
        self.declared.keys().cloned().collect()
    }

    pub(crate) fn session_prompt_parts(&self) -> &[(String, String)] {
        &self.session_prompt_paths
    }

    pub(crate) fn profile_prompt_parts(&self) -> &[(String, String, String, Vec<String>)] {
        &self.profile_prompts
    }

    pub(crate) fn has_skills_dir(&self) -> bool {
        self.skills_section.is_some()
    }

    pub(crate) fn all_skill_ids(&self) -> &BTreeSet<String> {
        &self.all_skill_ids
    }

    pub(crate) fn profile_file_stems(&self) -> &BTreeSet<String> {
        &self.profile_file_stems
    }

    pub(crate) fn listed_profiles(&self) -> &BTreeSet<String> {
        &self.listed_profiles
    }

    pub(crate) fn skill_rel_path(&self, id: &str) -> String {
        match &self.skills_dir {
            Some(dir) => format!("{}/{}.md", dir.trim_end_matches('/'), id),
            None => format!("skills/{id}.md"),
        }
    }
}

fn profile_stems_from_paths(paths: &[String]) -> BTreeSet<String> {
    paths
        .iter()
        .filter_map(|path| {
            path.strip_suffix(".agent.toml")
                .and_then(|stem| Path::new(stem).file_name())
                .and_then(|n| n.to_str())
                .map(str::to_string)
        })
        .collect()
}

fn read_session_prompts(
    dir: &mut Dir,
    soul: &SoulSection,
    errs: &mut Vec<LoadError>,
) -> (Vec<FragmentSource>, bool, Vec<(String, String)>) {
    let has_flat = !soul.prompt.is_empty();
    let has_sections = soul.role.is_some()
        || !soul.voice.is_empty()
        || !soul.behaviors.is_empty()
        || !soul.task.is_empty();

    if has_flat && has_sections {
        errs.push(LoadError {
            file: "agent.toml".to_string(),
            message: "[soul] cannot combine prompt with role/voice/behaviors/task".to_string(),
        });
        return (Vec::new(), false, Vec::new());
    }
    if !has_flat && !has_sections {
        errs.push(LoadError {
            file: "agent.toml".to_string(),
            message: "[soul] prompt is empty".to_string(),
        });
        return (Vec::new(), false, Vec::new());
    }

    let mut specs: Vec<(String, Option<String>, &str)> = Vec::new();
    if has_flat {
        for path in &soul.prompt {
            specs.push((path.clone(), None, path.as_str()));
        }
    } else {
        if let Some(role) = &soul.role {
            specs.push((
                "role".to_string(),
                Some("# Role".to_string()),
                role.as_str(),
            ));
        }
        for (i, path) in soul.voice.iter().enumerate() {
            specs.push((
                format!("voice/{i}"),
                Some("# Voice".to_string()),
                path.as_str(),
            ));
        }
        for (i, path) in soul.behaviors.iter().enumerate() {
            specs.push((
                format!("behaviors/{i}"),
                Some("# Behaviors".to_string()),
                path.as_str(),
            ));
        }
        for (i, path) in soul.task.iter().enumerate() {
            specs.push((
                format!("task/{i}"),
                Some("# Task".to_string()),
                path.as_str(),
            ));
        }
    }

    let mut fragments = Vec::new();
    let mut out_paths = Vec::new();
    for (id, heading, path) in specs {
        match dir.read(path) {
            Ok(bytes) => {
                let raw = match std::str::from_utf8(bytes) {
                    Ok(t) => t,
                    Err(_) => {
                        errs.push(LoadError {
                            file: "agent.toml".to_string(),
                            message: format!(r#"[soul] prompt "{path}" is not valid utf-8"#),
                        });
                        continue;
                    }
                };
                let (fm, body) = match prompt_lock::parse_fragment(raw) {
                    Ok(parsed) => parsed,
                    Err(msg) => {
                        errs.push(LoadError {
                            file: path.to_string(),
                            message: msg,
                        });
                        continue;
                    }
                };
                if body.trim().is_empty() {
                    errs.push(LoadError {
                        file: "agent.toml".to_string(),
                        message: format!(r#"[soul] prompt "{path}" is empty"#),
                    });
                    continue;
                }
                let placeholders = prompt_lock::find_unresolved_placeholders(&body);
                if !placeholders.is_empty() {
                    errs.push(LoadError {
                        file: path.to_string(),
                        message: format!(
                            "unresolved prompt placeholder(s): {}",
                            placeholders
                                .iter()
                                .map(|p| format!("{{{p}}}"))
                                .collect::<Vec<_>>()
                                .join(", ")
                        ),
                    });
                }
                out_paths.push((path.to_string(), body.clone()));
                fragments.push(FragmentSource {
                    id,
                    heading,
                    path: path.to_string(),
                    requires: fm.requires,
                    ignore_tool_refs: fm.ignore_tool_refs,
                    body,
                });
            }
            Err(DirError::NotFound) => {
                errs.push(LoadError {
                    file: "agent.toml".to_string(),
                    message: format!(r#"[soul] prompt "{path}" not found"#),
                });
            }
            Err(DirError::Outside) => {
                errs.push(LoadError {
                    file: "agent.toml".to_string(),
                    message: format!(r#"[soul] prompt "{path}" is outside the agent directory"#),
                });
            }
            Err(e) => {
                errs.push(LoadError {
                    file: "agent.toml".to_string(),
                    message: format!(r#"[soul] prompt "{path}": {}"#, dir_err_message(e)),
                });
            }
        }
    }

    (fragments, has_sections, out_paths)
}

fn verify_vendored_files(
    dir: &mut Dir,
    section: Option<&PromptSection>,
    errs: &mut Vec<LoadError>,
) {
    let Some(section) = section else {
        return;
    };
    for spec in &section.vendor {
        let expected = spec.sha256.trim().to_ascii_lowercase();
        if expected.len() != 64 || !expected.bytes().all(|b| b.is_ascii_hexdigit()) {
            errs.push(LoadError {
                file: "agent.toml".to_string(),
                message: format!(
                    r#"[[prompt.vendor]] "{}" sha256 must be 64 hex characters"#,
                    spec.path
                ),
            });
            continue;
        }
        match dir.read(&spec.path) {
            Ok(bytes) => {
                let actual = sha256_hex(bytes);
                if actual != expected {
                    errs.push(LoadError {
                        file: spec.path.clone(),
                        message: format!(
                            "vendored file sha256 mismatch: expected {expected}, got {actual}"
                        ),
                    });
                }
            }
            Err(DirError::NotFound) => {
                errs.push(LoadError {
                    file: "agent.toml".to_string(),
                    message: format!(r#"[[prompt.vendor]] "{}" not found"#, spec.path),
                });
            }
            Err(e) => {
                errs.push(LoadError {
                    file: "agent.toml".to_string(),
                    message: format!(
                        r#"[[prompt.vendor]] "{}": {}"#,
                        spec.path,
                        dir_err_message(e)
                    ),
                });
            }
        }
    }
}

fn resolve_prompt_variants(
    agent: &AgentFile,
    declared: &BTreeMap<String, (bool, bool)>,
    fragments: &[FragmentSource],
    is_sectioned: bool,
    has_tool_search: bool,
    errs: &mut Vec<LoadError>,
) -> Vec<PromptVariant> {
    let mut builtins: BTreeSet<String> = BTreeSet::new();
    if agent.skills.is_some() {
        builtins.insert("load_skill".to_string());
    }
    if agent.delegation.is_some() {
        for name in [
            "delegate",
            "list_sub_agents",
            "check_sub_agent",
            "read_sub_agent",
            "steer_sub_agent",
            "cancel_sub_agent",
            "ask_parent",
            "give_up",
        ] {
            builtins.insert(name.to_string());
        }
    }
    if has_tool_search {
        builtins.insert("search_tools".to_string());
    }

    let mut declared_universe: BTreeSet<String> = declared.keys().cloned().collect();
    declared_universe.extend(builtins.iter().cloned());

    // 1. Validate every fragment's `requires` entries against the declared universe.
    let known_vec: Vec<&str> = declared_universe.iter().map(String::as_str).collect();
    for frag in fragments {
        for req in &frag.requires {
            if !declared_universe.contains(req) {
                errs.push(LoadError {
                    file: frag.path.clone(),
                    message: format!(
                        r#"prompt frontmatter requires undeclared tool "{req}"{}"#,
                        did_you_mean(req, known_vec.clone())
                    ),
                });
            }
        }
    }

    // 2. Build default + declared variants.
    let default_held: BTreeSet<String> = agent
        .hands
        .tools
        .iter()
        .cloned()
        .chain(builtins.iter().cloned())
        .collect();
    let mut variant_defs: Vec<(String, BTreeSet<String>, BTreeMap<String, String>)> =
        vec![("default".to_string(), default_held.clone(), BTreeMap::new())];

    if let Some(prompt_sec) = &agent.prompt {
        let mut seen = BTreeSet::from(["default".to_string()]);
        let held_list: Vec<&str> = default_held.iter().map(String::as_str).collect();
        for spec in &prompt_sec.variants {
            if spec.name.trim().is_empty() {
                errs.push(LoadError {
                    file: "agent.toml".to_string(),
                    message: "[[prompt.variants]] name cannot be empty".to_string(),
                });
                continue;
            }
            if !seen.insert(spec.name.clone()) {
                errs.push(LoadError {
                    file: "agent.toml".to_string(),
                    message: format!(
                        r#"[[prompt.variants]] duplicate variant name "{}""#,
                        spec.name
                    ),
                });
                continue;
            }
            let mut held = default_held.clone();
            for disabled in &spec.disabled_tools {
                if !default_held.contains(disabled) {
                    errs.push(LoadError {
                        file: "agent.toml".to_string(),
                        message: format!(
                            r#"[[prompt.variants]] "{}" disables unknown tool "{disabled}"{}"#,
                            spec.name,
                            did_you_mean(disabled, held_list.clone())
                        ),
                    });
                } else {
                    held.remove(disabled);
                }
            }
            variant_defs.push((spec.name.clone(), held, spec.facts.clone()));
        }
    }

    // 3. Compile each variant, enforce max_bytes, and run AST tool-ref checks on every included fragment.
    let mut out = Vec::with_capacity(variant_defs.len());
    for (name, held_tools, facts) in variant_defs {
        let frozen = prompt_lock::compile_frozen_prompt(fragments, &held_tools, is_sectioned);
        if let Some(cap) = agent.soul.max_bytes {
            let actual = frozen.byte_len();
            if actual > cap {
                errs.push(LoadError {
                    file: "agent.toml".to_string(),
                    message: format!(
                        r#"[soul] max_bytes exceeded in variant "{name}": {actual} bytes > {cap} byte cap"#
                    ),
                });
            }
        }
        for frag in fragments {
            if !frag.requires.iter().all(|req| held_tools.contains(req)) {
                continue;
            }
            let refs = prompt_lock::detect_tool_refs(
                &frag.body,
                &declared_universe,
                &frag.ignore_tool_refs,
            );
            for tool_ref in refs {
                if !held_tools.contains(&tool_ref) {
                    errs.push(LoadError {
                        file: frag.path.clone(),
                        message: format!(
                            r#"variant "{name}" includes this fragment, which references unavailable tool "{tool_ref}" (gate with `requires: [{tool_ref}]` or split into a gated fragment)"#
                        ),
                    });
                }
            }
        }
        out.push(PromptVariant {
            name,
            held_tools,
            facts,
            frozen,
        });
    }
    out
}

fn check_unreferenced_prompt_files(
    all_files: &[String],
    session_prompt_paths: &[(String, String)],
    profile_prompts: &[(String, String, String, Vec<String>)],
    errs: &mut Vec<LoadError>,
) {
    let mut referenced: BTreeSet<&str> = session_prompt_paths
        .iter()
        .map(|(p, _)| p.as_str())
        .collect();
    for (_, path, _, _) in profile_prompts {
        referenced.insert(path.as_str());
    }
    for path in all_files {
        if path.starts_with("prompts/")
            && path.ends_with(".md")
            && !referenced.contains(path.as_str())
        {
            errs.push(LoadError {
                file: path.clone(),
                message: "unreferenced prompt file under prompts/".to_string(),
            });
        }
    }
}

fn read_prompts(
    dir: &mut Dir,
    file: &str,
    paths: &[String],
    errs: &mut Vec<LoadError>,
) -> (String, Vec<(String, String)>) {
    if paths.is_empty() {
        errs.push(LoadError {
            file: file.to_string(),
            message: "[soul] prompt is empty".to_string(),
        });
        return (String::new(), Vec::new());
    }
    let mut parts = Vec::new();
    let mut out_paths = Vec::new();
    for path in paths {
        match dir.read(path) {
            Ok(bytes) => {
                let text = match std::str::from_utf8(bytes) {
                    Ok(t) => t,
                    Err(_) => {
                        errs.push(LoadError {
                            file: file.to_string(),
                            message: format!(r#"[soul] prompt "{path}" is not valid utf-8"#),
                        });
                        continue;
                    }
                };
                if text.trim().is_empty() {
                    errs.push(LoadError {
                        file: file.to_string(),
                        message: format!(r#"[soul] prompt "{path}" is empty"#),
                    });
                    continue;
                }
                parts.push(trim_trailing_newlines(text).to_string());
                out_paths.push((path.clone(), text.to_string()));
            }
            Err(DirError::NotFound) => {
                errs.push(LoadError {
                    file: file.to_string(),
                    message: format!(r#"[soul] prompt "{path}" not found"#),
                });
            }
            Err(DirError::Outside) => {
                errs.push(LoadError {
                    file: file.to_string(),
                    message: format!(r#"[soul] prompt "{path}" is outside the agent directory"#),
                });
            }
            Err(e) => {
                errs.push(LoadError {
                    file: file.to_string(),
                    message: format!(r#"[soul] prompt "{path}": {}"#, dir_err_message(e)),
                });
            }
        }
    }
    (parts.join("\n\n"), out_paths)
}

fn trim_trailing_newlines(s: &str) -> &str {
    s.trim_end_matches(['\n', '\r'])
}

fn read_mcp(
    dir: &mut Dir,
    mcp_path: &str,
    tools: &[String],
    errs: &mut Vec<LoadError>,
) -> (Config, BTreeMap<String, (bool, bool)>) {
    let mcp_file = mcp_path;
    let bytes = match dir.read(mcp_path) {
        Ok(b) => b,
        Err(DirError::NotFound) => {
            errs.push(LoadError {
                file: "agent.toml".to_string(),
                message: format!(r#"[hands] mcp "{mcp_path}" not found"#),
            });
            return (empty_config(), BTreeMap::new());
        }
        Err(e) => {
            errs.push(LoadError {
                file: "agent.toml".to_string(),
                message: format!(r#"[hands] mcp "{mcp_path}": {}"#, dir_err_message(e)),
            });
            return (empty_config(), BTreeMap::new());
        }
    };

    let text = match std::str::from_utf8(bytes) {
        Ok(t) => t,
        Err(_) => {
            errs.push(LoadError {
                file: mcp_file.to_string(),
                message: "invalid utf-8".to_string(),
            });
            return (empty_config(), BTreeMap::new());
        }
    };

    let config = match Config::parse(text) {
        Ok(c) => c,
        Err(e) => {
            errs.push(LoadError {
                file: mcp_file.to_string(),
                message: e.0,
            });
            return (empty_config(), BTreeMap::new());
        }
    };

    let mut declared: BTreeMap<String, (bool, bool)> = BTreeMap::new();
    for (server_name, server) in &config.servers {
        if let Some(hook) = &server.hook {
            if hook.kind == HookKind::Python {
                if let Some(path) = &hook.path {
                    let quoted = path.to_string_lossy();
                    match hook_key(mcp_path, path.as_path()) {
                        Ok(key) => {
                            if let Err(e) = dir.read(&key) {
                                let msg = match e {
                                    DirError::NotFound => {
                                        format!(
                                            r#"servers.{server_name}.hook path "{quoted}" not found"#
                                        )
                                    }
                                    _ => format!(
                                        r#"servers.{server_name}.hook path "{quoted}": {}"#,
                                        dir_err_message(e)
                                    ),
                                };
                                errs.push(LoadError {
                                    file: mcp_file.to_string(),
                                    message: msg,
                                });
                            }
                        }
                        Err(why) => {
                            errs.push(LoadError {
                                file: mcp_file.to_string(),
                                message: format!(
                                    r#"servers.{server_name}.hook path "{quoted}": {why}"#
                                ),
                            });
                        }
                    }
                }
            }
        }
        for (tool_name, tool) in &server.tools {
            let exposed = tool.exposed_name(tool_name).to_string();
            declared.insert(exposed, (tool.mutating, tool.egress));
        }
    }

    let known: Vec<&str> = declared.keys().map(String::as_str).collect();
    for tool in tools {
        if !declared.contains_key(tool) {
            errs.push(LoadError {
                file: "agent.toml".to_string(),
                message: format!(
                    r#"[hands] tool "{tool}" is not declared in mcp.toml{}"#,
                    did_you_mean(tool, known.clone())
                ),
            });
        }
    }

    (config, declared)
}

fn empty_config() -> Config {
    Config {
        servers: BTreeMap::new(),
    }
}

#[derive(Default)]
struct LoadedWords {
    words: Option<WordsFile>,
    resolved_toml: Option<String>,
    synthetic_file: Option<(String, Vec<u8>)>,
}

fn read_words(
    dir: &mut Dir,
    wref: &WordsRef,
    agent: &AgentFile,
    errs: &mut Vec<LoadError>,
) -> LoadedWords {
    let overlay = match &wref.file {
        Some(path) => match dir.read(path) {
            Ok(bytes) => match std::str::from_utf8(bytes) {
                Ok(t) => Some((path.clone(), t.to_string())),
                Err(_) => {
                    errs.push(LoadError {
                        file: path.clone(),
                        message: "invalid utf-8".to_string(),
                    });
                    return LoadedWords::default();
                }
            },
            Err(DirError::NotFound) => {
                errs.push(LoadError {
                    file: "agent.toml".to_string(),
                    message: format!(r#"[words] file "{path}" not found"#),
                });
                return LoadedWords::default();
            }
            Err(e) => {
                errs.push(LoadError {
                    file: "agent.toml".to_string(),
                    message: format!(r#"[words] file "{path}": {}"#, dir_err_message(e)),
                });
                return LoadedWords::default();
            }
        },
        None => None,
    };

    if let Some(preset) = &wref.preset {
        let (path_label, overlay_str) = match &overlay {
            Some((p, t)) => (p.as_str(), Some(t.as_str())),
            None => ("agent.toml", None),
        };
        match prompt_lock::resolve_words_preset(preset, overlay_str) {
            Ok((words, canonical)) => {
                validate_words(path_label, &words, agent, errs);
                let synthetic_name = if overlay.is_some() {
                    "words.resolved.toml".to_string()
                } else {
                    "words.preset.toml".to_string()
                };
                let synthetic_bytes = canonical.as_bytes().to_vec();
                return LoadedWords {
                    words: Some(words),
                    resolved_toml: Some(canonical),
                    synthetic_file: Some((synthetic_name, synthetic_bytes)),
                };
            }
            Err(msg) => {
                errs.push(LoadError {
                    file: path_label.to_string(),
                    message: msg,
                });
                return LoadedWords::default();
            }
        }
    }

    let Some((path, text)) = overlay else {
        errs.push(LoadError {
            file: "agent.toml".to_string(),
            message: "[words] must set file or preset".to_string(),
        });
        return LoadedWords::default();
    };

    let words: WordsFile = match toml::from_str(&text) {
        Ok(w) => w,
        Err(e) => {
            errs.push(LoadError {
                file: path.clone(),
                message: e.to_string(),
            });
            return LoadedWords::default();
        }
    };

    validate_words(&path, &words, agent, errs);
    LoadedWords {
        words: Some(words),
        resolved_toml: Some(text),
        synthetic_file: None,
    }
}

fn validate_words(path: &str, words: &WordsFile, agent: &AgentFile, errs: &mut Vec<LoadError>) {
    let delegation = agent.delegation.is_some();
    let skills = agent.skills.is_some();

    if delegation {
        require_table(path, words.delegate.is_some(), "[delegate]", errs);
        require_table(
            path,
            words.list_sub_agents.is_some(),
            "[list_sub_agents]",
            errs,
        );
        require_table(
            path,
            words.check_sub_agent.is_some(),
            "[check_sub_agent]",
            errs,
        );
        require_table(
            path,
            words.read_sub_agent.is_some(),
            "[read_sub_agent]",
            errs,
        );
        require_table(
            path,
            words.steer_sub_agent.is_some(),
            "[steer_sub_agent]",
            errs,
        );
        require_table(
            path,
            words.cancel_sub_agent.is_some(),
            "[cancel_sub_agent]",
            errs,
        );
        require_table(path, words.ask_parent.is_some(), "[ask_parent]", errs);
        require_table(path, words.give_up.is_some(), "[give_up]", errs);
        require_table(path, words.messages.is_some(), "[messages]", errs);
        require_table(path, words.child.is_some(), "[child]", errs);

        if let Some(d) = &words.delegate {
            blank(path, "[delegate]", "description", &d.description, errs);
            blank(
                path,
                "[delegate]",
                "profiles_heading",
                &d.profiles_heading,
                errs,
            );
            blank(path, "[delegate.args]", "task", &d.args.task, errs);
            blank(path, "[delegate.args]", "profile", &d.args.profile, errs);
            blank(path, "[delegate.args]", "persona", &d.args.persona, errs);
            blank(path, "[delegate.args]", "hands", &d.args.hands, errs);
            blank(path, "[delegate.args]", "model", &d.args.model, errs);
            blank(
                path,
                "[delegate.args]",
                "model_calls",
                &d.args.model_calls,
                errs,
            );
        }
        validate_tool_words(
            path,
            words.list_sub_agents.as_ref(),
            "list_sub_agents",
            &[],
            errs,
        );
        validate_tool_words(
            path,
            words.check_sub_agent.as_ref(),
            "check_sub_agent",
            &["id"],
            errs,
        );
        validate_tool_words(
            path,
            words.read_sub_agent.as_ref(),
            "read_sub_agent",
            &["id", "call"],
            errs,
        );
        validate_tool_words(
            path,
            words.steer_sub_agent.as_ref(),
            "steer_sub_agent",
            &["id", "text", "interrupt"],
            errs,
        );
        validate_tool_words(
            path,
            words.cancel_sub_agent.as_ref(),
            "cancel_sub_agent",
            &["id"],
            errs,
        );
        validate_tool_words(
            path,
            words.ask_parent.as_ref(),
            "ask_parent",
            &["question"],
            errs,
        );
        validate_tool_words(path, words.give_up.as_ref(), "give_up", &["reason"], errs);

        if let Some(m) = &words.messages {
            blank(path, "[messages]", "asked", &m.asked, errs);
            blank(path, "[messages]", "check_in", &m.check_in, errs);
            blank(path, "[messages]", "no_answer", &m.no_answer, errs);
            blank(path, "[messages]", "too_many", &m.too_many, errs);
        }
        if let Some(c) = &words.child {
            blank(path, "[child]", "morals", &c.morals, errs);
            blank(path, "[child]", "hands_heading", &c.hands_heading, errs);
            blank(
                path,
                "[child]",
                "allowance_heading",
                &c.allowance_heading,
                errs,
            );
            blank(path, "[child]", "closing_heading", &c.closing_heading, errs);
            blank(path, "[child]", "resume", &c.resume, errs);
        }
    }

    if skills {
        require_table(path, words.load_skill.is_some(), "[load_skill]", errs);
        if let Some(l) = &words.load_skill {
            blank(path, "[load_skill]", "description", &l.description, errs);
            blank(
                path,
                "[load_skill]",
                "skills_heading",
                &l.skills_heading,
                errs,
            );
            blank(path, "[load_skill.args]", "skill", &l.args.skill, errs);
        }
    }
}

fn require_table(path: &str, present: bool, table: &str, errs: &mut Vec<LoadError>) {
    if !present {
        errs.push(LoadError {
            file: path.to_string(),
            message: format!("{table} is missing"),
        });
    }
}

fn blank(path: &str, table: &str, key: &str, value: &str, errs: &mut Vec<LoadError>) {
    if value.trim().is_empty() {
        errs.push(LoadError {
            file: path.to_string(),
            message: format!("{table} {key} is empty"),
        });
    }
}

fn validate_tool_words(
    path: &str,
    tw: Option<&crate::files::ToolWords>,
    table: &str,
    required: &[&str],
    errs: &mut Vec<LoadError>,
) {
    let Some(tw) = tw else {
        return;
    };
    blank(
        path,
        &format!("[{table}]"),
        "description",
        &tw.description,
        errs,
    );
    let req: BTreeSet<&str> = required.iter().copied().collect();
    for key in tw.args.keys() {
        if !req.contains(key.as_str()) {
            errs.push(LoadError {
                file: path.to_string(),
                message: format!(
                    "[{table}.args] has no argument \"{key}\"{}",
                    did_you_mean(key, req.iter().copied())
                ),
            });
        }
    }
    for key in required {
        if !tw.args.contains_key(*key) {
            errs.push(LoadError {
                file: path.to_string(),
                message: format!("[{table}.args] {key} is missing"),
            });
        } else if tw.args[*key].trim().is_empty() {
            blank(path, &format!("[{table}.args]"), key, &tw.args[*key], errs);
        }
    }
}

fn profile_skill_offer_ids(agent: &AgentFile, dir: &mut Dir) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    let Some(delegation) = &agent.delegation else {
        return out;
    };
    for profile_path in delegation.profiles.values() {
        let Ok(bytes) = dir.read(profile_path) else {
            continue;
        };
        let Ok(text) = std::str::from_utf8(bytes) else {
            continue;
        };
        let Ok(profile) = toml::from_str::<ProfileFile>(text) else {
            continue;
        };
        if let Some(skills) = profile.skills {
            out.extend(skills.offer);
        }
    }
    out
}

fn read_skills(
    dir: &mut Dir,
    agent: &AgentFile,
    skills_section: Option<&SkillsSection>,
    errs: &mut Vec<LoadError>,
) -> (
    BTreeMap<String, Skill>,
    Option<Vec<String>>,
    BTreeSet<String>,
) {
    let Some(section) = skills_section else {
        return (BTreeMap::new(), None, BTreeSet::new());
    };

    if normalize_skills_dir(&section.dir).is_err() {
        errs.push(LoadError {
            file: "agent.toml".to_string(),
            message: format!(
                r#"[skills] dir "{}" is outside the agent directory"#,
                section.dir
            ),
        });
    }

    let listed = match dir.list_md(&section.dir) {
        Ok(v) => v,
        Err(DirError::Outside) => {
            errs.push(LoadError {
                file: "agent.toml".to_string(),
                message: format!(
                    r#"[skills] dir "{}" is outside the agent directory"#,
                    section.dir
                ),
            });
            Vec::new()
        }
        Err(DirError::NotFound) => {
            errs.push(LoadError {
                file: "agent.toml".to_string(),
                message: format!(r#"[skills] dir "{}" does not exist"#, section.dir),
            });
            Vec::new()
        }
        Err(DirError::Symlink) => {
            errs.push(LoadError {
                file: "agent.toml".to_string(),
                message: format!(r#"[skills] dir "{}" is a symlink"#, section.dir),
            });
            Vec::new()
        }
        Err(DirError::Io(message)) => {
            errs.push(LoadError {
                file: "agent.toml".to_string(),
                message: format!(r#"[skills] dir "{}": {message}"#, section.dir),
            });
            Vec::new()
        }
    };

    let ids: BTreeSet<String> = listed
        .iter()
        .filter_map(|p| skill_id_from_path(p))
        .collect();

    if let Some(offer) = &section.offer {
        let known: Vec<&str> = ids.iter().map(String::as_str).collect();
        for id in offer {
            if !ids.contains(id) {
                errs.push(LoadError {
                    file: "agent.toml".to_string(),
                    message: format!(
                        r#"[skills] offer "{id}" is not in skills/{}"#,
                        did_you_mean(id, known.clone())
                    ),
                });
            }
        }
    }

    let profile_offers = profile_skill_offer_ids(agent, dir);
    let to_read: BTreeSet<String> = match &section.offer {
        None => ids.iter().cloned().collect(),
        Some(offer) => offer.iter().cloned().chain(profile_offers).collect(),
    };

    let mut skills = BTreeMap::new();
    for id in &to_read {
        let rel = format!("{}/{}.md", section.dir.trim_end_matches('/'), id);
        if let Some(skill) = read_skill_file(dir, &rel, id, errs) {
            skills.insert(id.clone(), skill);
        }
    }

    let session_skills = section.offer.clone();

    (skills, session_skills, ids)
}

fn normalize_skills_dir(dir: &str) -> Result<(), ()> {
    let path = Path::new(dir);
    if path.is_absolute() {
        return Err(());
    }
    for component in path.components() {
        if matches!(
            component,
            std::path::Component::ParentDir
                | std::path::Component::RootDir
                | std::path::Component::Prefix(_)
        ) {
            return Err(());
        }
    }
    Ok(())
}

fn skill_id_from_path(path: &str) -> Option<String> {
    Path::new(path)
        .file_stem()
        .and_then(|s| s.to_str())
        .map(ToString::to_string)
}

fn read_skill_file(dir: &mut Dir, rel: &str, id: &str, errs: &mut Vec<LoadError>) -> Option<Skill> {
    let bytes = match dir.read(rel) {
        Ok(b) => b,
        Err(DirError::NotFound) => {
            errs.push(LoadError {
                file: rel.to_string(),
                message: "not found".to_string(),
            });
            return None;
        }
        Err(e) => {
            errs.push(LoadError {
                file: rel.to_string(),
                message: dir_err_message(e),
            });
            return None;
        }
    };
    let raw = match std::str::from_utf8(bytes) {
        Ok(t) => t,
        Err(_) => {
            errs.push(LoadError {
                file: rel.to_string(),
                message: "invalid utf-8".to_string(),
            });
            return None;
        }
    };
    let fm = parse_front_matter(id, raw);
    if !fm.fenced || fm.description.trim().is_empty() {
        errs.push(LoadError {
            file: rel.to_string(),
            message: "no description; the model chooses skills by it".to_string(),
        });
    }
    if fm.body.trim().is_empty() {
        errs.push(LoadError {
            file: rel.to_string(),
            message: "blank body".to_string(),
        });
    }
    Some(Skill {
        id: id.to_string(),
        name: fm.name,
        description: fm.description,
        requires: fm.requires,
        body: fm.body,
    })
}

#[allow(clippy::type_complexity, clippy::too_many_arguments)]
fn read_delegation(
    dir: &mut Dir,
    agent: &AgentFile,
    mcp: &Config,
    declared: &BTreeMap<String, (bool, bool)>,
    skills: &BTreeMap<String, Skill>,
    model_set: &BTreeSet<&str>,
    models: &[&str],
    errs: &mut Vec<LoadError>,
) -> (
    Vec<ResolvedProfile>,
    Vec<(String, String, String, Vec<String>)>,
) {
    let Some(delegation) = &agent.delegation else {
        return (Vec::new(), Vec::new());
    };

    if delegation.max_delegations == 0 {
        errs.push(LoadError {
            file: "agent.toml".to_string(),
            message: "max_delegations is 0; omit [delegation] instead".to_string(),
        });
    }

    if agent.budget.child_model_calls.is_none() || agent.budget.child_tool_calls.is_none() {
        errs.push(LoadError {
            file: "agent.toml".to_string(),
            message: "[delegation] needs [budget] child_model_calls and child_tool_calls"
                .to_string(),
        });
    }

    let child_model = agent.budget.child_model_calls.unwrap_or(0);
    let child_tool = agent.budget.child_tool_calls.unwrap_or(0);
    let session_tools: BTreeSet<&str> = agent.hands.tools.iter().map(String::as_str).collect();

    let mut profiles = Vec::new();
    let mut profile_prompts = Vec::new();
    let profile_names: Vec<&str> = delegation.profiles.keys().map(String::as_str).collect();

    for (name, profile_path) in &delegation.profiles {
        let bytes = match dir.read(profile_path) {
            Ok(b) => b,
            Err(DirError::NotFound) => {
                errs.push(LoadError {
                    file: "agent.toml".to_string(),
                    message: format!(
                        r#"[delegation.profiles] {name} = "{profile_path}" not found"#
                    ),
                });
                continue;
            }
            Err(e) => {
                errs.push(LoadError {
                    file: "agent.toml".to_string(),
                    message: format!(
                        r#"[delegation.profiles] {name} = "{profile_path}": {}"#,
                        dir_err_message(e)
                    ),
                });
                continue;
            }
        };

        let text = match std::str::from_utf8(bytes) {
            Ok(t) => t,
            Err(_) => {
                errs.push(LoadError {
                    file: profile_path.clone(),
                    message: "invalid utf-8".to_string(),
                });
                continue;
            }
        };

        let profile: ProfileFile = match toml::from_str(text) {
            Ok(p) => p,
            Err(e) => {
                errs.push(LoadError {
                    file: profile_path.clone(),
                    message: normalize_toml_err(&e.to_string()),
                });
                continue;
            }
        };

        if profile.delegation.is_some() {
            errs.push(LoadError {
                file: profile_path.clone(),
                message: "a profile may not delegate".to_string(),
            });
        }

        if profile.agent.id != *name {
            errs.push(LoadError {
                file: profile_path.clone(),
                message: format!(
                    r#"[agent] id "{}" differs from its name in [delegation.profiles], "{name}""#,
                    profile.agent.id
                ),
            });
        }

        if profile.agent.purpose.trim().is_empty() {
            errs.push(LoadError {
                file: profile_path.clone(),
                message: "[agent] purpose is empty; the session agent chooses by it".to_string(),
            });
        }

        let (persona_prompt, paths) = read_prompts(dir, profile_path, &profile.soul.prompt, errs);
        let tools = profile.hands.tools.clone();
        for (path, text) in &paths {
            profile_prompts.push((name.clone(), path.clone(), text.clone(), tools.clone()));
        }

        if let Some(model) = &profile.soul.model {
            if !model_set.contains(model.as_str()) {
                errs.push(LoadError {
                    file: profile_path.clone(),
                    message: format!(
                        r#"[soul] model "{model}" is not a model this binary offers: {}"#,
                        models.join(", ")
                    ),
                });
            }
        }

        for tool in &profile.hands.tools {
            if !session_tools.contains(tool.as_str()) {
                errs.push(LoadError {
                    file: profile_path.clone(),
                    message: format!(r#"[hands] tool "{tool}" is not in agent.toml [hands]"#),
                });
            }
        }

        let from_call = matches!(profile.soul.persona, Persona::FromCall);
        if from_call {
            for tool in &profile.hands.tools {
                if declared
                    .get(tool)
                    .is_some_and(|(mutating, egress)| *mutating || *egress)
                {
                    let kind = declared
                        .get(tool)
                        .map(|(mutating, _)| if *mutating { "mutating" } else { "egress" })
                        .unwrap_or("dangerous");
                    errs.push(LoadError {
                        file: profile_path.clone(),
                        message: format!(
                            r#"persona = "from_call" cannot hold {kind} tool "{tool}""#
                        ),
                    });
                }
            }
        }

        if profile.budget.model_calls < MIN_MAX_MODEL_CALLS {
            errs.push(LoadError {
                file: profile_path.clone(),
                message: format!(
                    "[budget] model_calls {} is below the minimum of {MIN_MAX_MODEL_CALLS}",
                    profile.budget.model_calls
                ),
            });
        }
        if profile.budget.model_calls > child_model {
            errs.push(LoadError {
                file: profile_path.clone(),
                message: format!(
                    "[budget] model_calls {} exceeds agent.toml child_model_calls {child_model}",
                    profile.budget.model_calls
                ),
            });
        }
        if profile.budget.tool_calls > child_tool {
            errs.push(LoadError {
                file: profile_path.clone(),
                message: format!(
                    "[budget] tool_calls {} exceeds agent.toml child_tool_calls {child_tool}",
                    profile.budget.tool_calls
                ),
            });
        }

        let profile_skills: Vec<String> = profile
            .skills
            .as_ref()
            .map(|s| s.offer.clone())
            .unwrap_or_default();

        for skill_id in &profile_skills {
            let Some(skill) = skills.get(skill_id) else {
                errs.push(LoadError {
                    file: profile_path.clone(),
                    message: format!(r#"[skills] offer "{skill_id}" is not in skills/"#),
                });
                continue;
            };
            let held: BTreeSet<&str> = profile.hands.tools.iter().map(String::as_str).collect();
            for req in &skill.requires {
                if !held.contains(req.as_str()) {
                    errs.push(LoadError {
                        file: profile_path.clone(),
                        message: format!(
                            r#"[skills] offer "{skill_id}" requires "{req}", which this profile does not hold"#
                        ),
                    });
                }
            }
        }

        let persona = match profile.soul.persona {
            Persona::Fixed => "fixed",
            Persona::FromCall => "from_call",
        };

        let offered: Vec<&Skill> = profile_skills
            .iter()
            .filter_map(|id| skills.get(id))
            .collect();
        let tool_search = search::resolve(
            profile_path,
            profile.hands.search.as_ref(),
            mcp,
            &profile.hands.tools,
            &offered,
            errs,
        );

        profiles.push(ResolvedProfile {
            name: name.clone(),
            purpose: profile.agent.purpose.clone(),
            persona: persona.to_string(),
            from_call,
            tools: profile.hands.tools.clone(),
            skills: profile_skills,
            model_calls: profile.budget.model_calls,
            tool_calls: profile.budget.tool_calls,
            model: profile.soul.model.clone(),
            persona_prompt,
            tool_search,
        });
    }

    if !profile_names.contains(&delegation.default.as_str()) {
        errs.push(LoadError {
            file: "agent.toml".to_string(),
            message: format!(
                r#"[delegation] default "{}" is not a profile{}"#,
                delegation.default,
                did_you_mean(&delegation.default, profile_names.clone())
            ),
        });
    }

    (profiles, profile_prompts)
}

fn normalize_toml_err(raw: &str) -> String {
    raw.lines()
        .find(|line| line.contains("unknown field"))
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .unwrap_or(raw)
        .to_string()
}

fn dir_err_message(e: DirError) -> String {
    match e {
        DirError::Outside => "is outside the agent directory".to_string(),
        DirError::NotFound => "not found".to_string(),
        DirError::Symlink => "is a symlink".to_string(),
        DirError::Io(s) => s,
    }
}
