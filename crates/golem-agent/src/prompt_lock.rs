//! Prompt frontmatter, AST tool-reference linting, word presets, and `prompt.lock`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use golem_core::prompt::{sha256_hex, FragmentStat, FrozenPrompt, PromptFragment};
use pulldown_cmark::{Event, Parser, Tag, TagEnd};
use serde::{Deserialize, Serialize};

use crate::bundle;
use crate::error::LoadError;
use crate::files::WordsFile;
use crate::load::Agent;

/// Canonical filename for the committed prompt lockfile beside `agent.toml`.
pub const LOCK_FILE_NAME: &str = "prompt.lock";

/// Built-in versioned wording preset name for `[words] preset = "standard-v1"`.
pub const WORDS_PRESET_STANDARD_V1: &str = "standard-v1";

/// Schema version recorded in `prompt.lock`.
pub const LOCK_SCHEMA_VERSION: u32 = 1;

/// Optional YAML frontmatter accepted at the top of prompt `.md` fragments.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PromptFrontMatter {
    /// Tool names that must all be held for this fragment to be included.
    #[serde(default)]
    pub requires: Vec<String>,
    /// Literal tool-name collisions intentionally ignored by AST ref linting.
    #[serde(default)]
    pub ignore_tool_refs: Vec<String>,
}

/// One parsed session prompt fragment prior to variant filtering.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FragmentSource {
    /// Stable fragment identifier (`"role"`, `"voice/0"`, or relative path).
    pub id: String,
    /// Optional Markdown heading (`# Role`, `# Voice`, `# Behaviors`, `# Task`).
    pub heading: Option<String>,
    /// Relative path in the agent directory.
    pub path: String,
    /// Tool names required to include this fragment.
    pub requires: Vec<String>,
    /// Tool names exempted from AST reference checks for this fragment.
    pub ignore_tool_refs: Vec<String>,
    /// Markdown body with any leading YAML frontmatter stripped.
    pub body: String,
}

/// One resolved prompt variant (`default` or a named `[[prompt.variants]]` entry).
#[derive(Debug, Clone)]
pub struct PromptVariant {
    /// Variant name (`"default"` for the full config tool set).
    pub name: String,
    /// Held tools (plus enabled built-ins) available in this variant.
    pub held_tools: BTreeSet<String>,
    /// Eligibility facts associated with this variant.
    pub facts: BTreeMap<String, String>,
    /// Compiled `FrozenPrompt` for this variant.
    pub frozen: FrozenPrompt,
}

/// Top-level committed `prompt.lock` document.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PromptLock {
    /// Lockfile format version.
    pub schema_version: u32,
    /// Stable agent id from `agent.toml`.
    pub agent_id: String,
    /// Locked variants keyed by variant name (sorted alphabetically).
    pub variants: BTreeMap<String, LockedVariant>,
}

/// One locked variant entry inside `prompt.lock`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LockedVariant {
    /// Content-addressed `BundleHash` hex for this variant's bundle.
    pub bundle_hash: String,
    /// SHA-256 hex digest of `rendered_prompt`.
    pub prompt_hash: String,
    /// Exact UTF-8 byte length of `rendered_prompt`.
    pub total_bytes: usize,
    /// Approximate token estimate (`ceil(total_bytes / 4)`).
    pub approx_tokens: usize,
    /// Sorted tool names held in this variant.
    pub held_tools: Vec<String>,
    /// Eligibility facts associated with this variant.
    pub facts: BTreeMap<String, String>,
    /// Per-fragment Operational stats (`id`, `source`, `bytes`, `sha256`).
    pub fragments: Vec<FragmentStat>,
    /// Exact rendered agent `FrozenPrompt` text.
    pub rendered_prompt: String,
    /// Resolved sub-agent profile prompts, keyed by profile name.
    pub profiles: BTreeMap<String, String>,
    /// SHA-256 hex digest of materialized `words_toml`, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub words_sha256: Option<String>,
    /// Materialized `words.toml` text (including expanded presets), if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub words_toml: Option<String>,
}

/// Strip optional YAML frontmatter (`--- ... ---`) from a prompt `.md` file.
///
/// # Errors
///
/// Returns an error string when frontmatter starts with `---` but is
/// unterminated or contains invalid/unknown YAML keys.
pub fn parse_fragment(raw: &str) -> Result<(PromptFrontMatter, String), String> {
    let normalized = raw.replace("\r\n", "\n");
    let Some(rest) = normalized.strip_prefix("---\n") else {
        return Ok((PromptFrontMatter::default(), raw.to_string()));
    };

    let mut yaml_lines = Vec::new();
    let mut consumed = 0usize;
    let mut closed = false;
    for segment in rest.split_inclusive('\n') {
        let trimmed = segment.trim_end_matches('\n');
        consumed += segment.len();
        if trimmed == "---" {
            closed = true;
            break;
        }
        yaml_lines.push(trimmed);
    }
    if !closed {
        return Err("unterminated YAML frontmatter (missing closing `---`)".to_string());
    }

    let yaml = yaml_lines.join("\n");
    let fm: PromptFrontMatter = if yaml.trim().is_empty() {
        PromptFrontMatter::default()
    } else {
        serde_norway::from_str(&yaml).map_err(|e| format!("invalid prompt frontmatter: {e}"))?
    };

    let body = rest[consumed..].trim_start_matches('\n').to_string();
    Ok((fm, body))
}

/// Return any unresolved `{placeholder}` tokens found in Markdown prose
/// (outside inline code spans and fenced/indented code blocks).
pub fn find_unresolved_placeholders(body: &str) -> Vec<String> {
    let mut found = BTreeSet::new();
    let mut in_code_block = false;
    for event in Parser::new(body) {
        match event {
            Event::Start(Tag::CodeBlock(_)) => in_code_block = true,
            Event::End(TagEnd::CodeBlock) => in_code_block = false,
            Event::Text(text) if !in_code_block => {
                scan_placeholders(&text, &mut found);
            }
            _ => {}
        }
    }
    found.into_iter().collect()
}

fn scan_placeholders(text: &str, out: &mut BTreeSet<String>) {
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'{' {
            if let Some(rel_end) = bytes[i + 1..].iter().position(|&b| b == b'}') {
                let inner = &text[i + 1..i + 1 + rel_end];
                if is_placeholder_ident(inner) {
                    out.insert(inner.to_string());
                }
                i += rel_end + 2;
                continue;
            }
        }
        i += 1;
    }
}

fn is_placeholder_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == '_') {
        return false;
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Extract tool references from a Markdown fragment AST.
///
/// Inspects:
/// 1. Inline code spans (`` `tool_name` ``) matching `declared_universe` or `mcp__<server>__<tool>`.
/// 2. Fenced/indented code blocks matching `declared_universe` or `mcp__<server>__<tool>`.
/// 3. Canonical `mcp__<server>__<tool>` identifiers anywhere in prose.
///
/// Names listed in `ignore` are excluded.
pub fn detect_tool_refs(
    body: &str,
    declared_universe: &BTreeSet<String>,
    ignore: &[String],
) -> BTreeSet<String> {
    let ignored: BTreeSet<&str> = ignore.iter().map(String::as_str).collect();
    let mut refs = BTreeSet::new();
    let mut in_code_block = false;

    for event in Parser::new(body) {
        match event {
            Event::Start(Tag::CodeBlock(_)) => in_code_block = true,
            Event::End(TagEnd::CodeBlock) => in_code_block = false,
            Event::Code(code) => {
                collect_identifiers(&code, declared_universe, &ignored, true, &mut refs);
            }
            Event::Text(text) if in_code_block => {
                collect_identifiers(&text, declared_universe, &ignored, true, &mut refs);
            }
            Event::Text(text) => {
                collect_identifiers(&text, declared_universe, &ignored, false, &mut refs);
            }
            _ => {}
        }
    }
    refs
}

fn collect_identifiers(
    text: &str,
    declared_universe: &BTreeSet<String>,
    ignored: &BTreeSet<&str>,
    match_declared: bool,
    out: &mut BTreeSet<String>,
) {
    let mut current = String::new();
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            current.push(ch);
        } else if !current.is_empty() {
            record_ident(&current, declared_universe, ignored, match_declared, out);
            current.clear();
        }
    }
    if !current.is_empty() {
        record_ident(&current, declared_universe, ignored, match_declared, out);
    }
}

fn record_ident(
    token: &str,
    declared_universe: &BTreeSet<String>,
    ignored: &BTreeSet<&str>,
    match_declared: bool,
    out: &mut BTreeSet<String>,
) {
    if ignored.contains(token) {
        return;
    }
    if is_canonical_mcp_ident(token) {
        out.insert(token.to_string());
        return;
    }
    if match_declared && declared_universe.contains(token) {
        out.insert(token.to_string());
    }
}

fn is_canonical_mcp_ident(token: &str) -> bool {
    let Some(rest) = token.strip_prefix("mcp__") else {
        return false;
    };
    let Some((server, tool)) = rest.split_once("__") else {
        return false;
    };
    !server.is_empty() && !tool.is_empty()
}

/// Compile session prompt fragments into a [`FrozenPrompt`] for a held tool set.
pub fn compile_frozen_prompt(
    fragments: &[FragmentSource],
    held: &BTreeSet<String>,
    is_sectioned: bool,
) -> FrozenPrompt {
    let included: Vec<&FragmentSource> = fragments
        .iter()
        .filter(|frag| frag.requires.iter().all(|req| held.contains(req)))
        .collect();

    if is_sectioned {
        let mut role: Option<(&str, &str)> = None;
        let mut voice: Vec<(&str, &str)> = Vec::new();
        let mut behaviors: Vec<(&str, &str)> = Vec::new();
        let mut task: Vec<(&str, &str)> = Vec::new();
        for frag in included {
            let body = frag.body.trim_end_matches(['\n', '\r']);
            match frag.heading.as_deref() {
                Some("# Role") => role = Some((frag.path.as_str(), body)),
                Some("# Voice") => voice.push((frag.path.as_str(), body)),
                Some("# Behaviors") => behaviors.push((frag.path.as_str(), body)),
                Some("# Task") => task.push((frag.path.as_str(), body)),
                _ => task.push((frag.path.as_str(), body)),
            }
        }
        return FrozenPrompt::from_sections(role, &voice, &behaviors, &task);
    }

    let compiled = included
        .into_iter()
        .map(|frag| {
            PromptFragment::new(
                &frag.id,
                frag.heading.clone(),
                &frag.path,
                frag.body.trim_end_matches(['\n', '\r']),
            )
        })
        .collect();
    FrozenPrompt {
        fragments: compiled,
    }
}

/// Return the canonical TOML text for a named built-in wording preset.
pub fn words_preset_toml(name: &str) -> Option<&'static str> {
    match name {
        WORDS_PRESET_STANDARD_V1 => Some(STANDARD_V1_WORDS_TOML),
        _ => None,
    }
}

/// Merge a named built-in preset with optional local `words.toml` overrides.
///
/// # Errors
///
/// Returns an error if the preset name is unknown, the overlay TOML fails to
/// parse, or the merged result does not decode into [`WordsFile`].
pub fn resolve_words_preset(
    preset: &str,
    overlay_toml: Option<&str>,
) -> Result<(WordsFile, String), String> {
    let base_text = words_preset_toml(preset).ok_or_else(|| {
        format!(r#"unknown [words] preset "{preset}" (known presets: {WORDS_PRESET_STANDARD_V1})"#)
    })?;
    let mut base_val: toml::Value =
        toml::from_str(base_text).map_err(|e| format!("preset {preset} invalid: {e}"))?;
    if let Some(overlay) = overlay_toml {
        let overlay_val: toml::Value =
            toml::from_str(overlay).map_err(|e| format!("words override invalid: {e}"))?;
        merge_toml_values(&mut base_val, overlay_val);
    }
    let canonical =
        toml::to_string_pretty(&base_val).map_err(|e| format!("words serialize failed: {e}"))?;
    let words: WordsFile =
        toml::from_str(&canonical).map_err(|e| format!("merged words invalid: {e}"))?;
    Ok((words, canonical))
}

fn merge_toml_values(base: &mut toml::Value, overlay: toml::Value) {
    match (base, overlay) {
        (toml::Value::Table(base_map), toml::Value::Table(overlay_map)) => {
            for (k, v) in overlay_map {
                match base_map.get_mut(&k) {
                    Some(existing) => merge_toml_values(existing, v),
                    None => {
                        base_map.insert(k, v);
                    }
                }
            }
        }
        (slot, replacement) => *slot = replacement,
    }
}

/// Build the deterministic [`PromptLock`] for all variants declared on `agent`.
pub fn build_lock(agent: &Agent) -> PromptLock {
    let profiles: BTreeMap<String, String> = agent
        .profiles()
        .iter()
        .map(|p| (p.name.clone(), p.persona_prompt.clone()))
        .collect();
    let words_toml = agent.resolved_words_toml().map(str::to_string);
    let words_sha256 = words_toml.as_deref().map(|t| sha256_hex(t.as_bytes()));

    let mut variants = BTreeMap::new();
    for variant in agent.prompt_variants() {
        let rendered = variant.frozen.render();
        let prompt_hash = variant.frozen.hash();
        let total_bytes = rendered.len();
        let approx_tokens = total_bytes.div_ceil(4);
        let variant_bundle = bundle::build(
            agent.id(),
            agent.all_files_map(),
            &variant.frozen.to_canonical_json(),
        );
        variants.insert(
            variant.name.clone(),
            LockedVariant {
                bundle_hash: variant_bundle.hash().hex(),
                prompt_hash,
                total_bytes,
                approx_tokens,
                held_tools: variant.held_tools.iter().cloned().collect(),
                facts: variant.facts.clone(),
                fragments: variant.frozen.stats(),
                rendered_prompt: rendered,
                profiles: profiles.clone(),
                words_sha256: words_sha256.clone(),
                words_toml: words_toml.clone(),
            },
        );
    }

    PromptLock {
        schema_version: LOCK_SCHEMA_VERSION,
        agent_id: agent.id().to_string(),
        variants,
    }
}

/// Render a [`PromptLock`] to canonical pretty-printed JSON with trailing newline.
///
/// # Errors
///
/// Returns an error if serialization fails.
pub fn render_lock_text(lock: &PromptLock) -> Result<String, String> {
    let mut text =
        serde_json::to_string_pretty(lock).map_err(|e| format!("serialize prompt.lock: {e}"))?;
    text.push('\n');
    Ok(text)
}

/// Write `prompt.lock` beside `agent.toml` in `dir`.
///
/// # Errors
///
/// Returns an error if serialization or file writing fails.
pub fn write_lock(dir: &Path, agent: &Agent) -> Result<PathBuf, String> {
    let lock = build_lock(agent);
    let text = render_lock_text(&lock)?;
    let path = dir.join(LOCK_FILE_NAME);
    std::fs::write(&path, text).map_err(|e| format!("write {}: {e}", path.display()))?;
    Ok(path)
}

/// Verify an existing `prompt.lock` in `dir` against `agent`.
///
/// When `variant` is `Some(name)`, only that variant is verified (and it must
/// exist in both `agent` and `prompt.lock`). When `None`, every variant must
/// match byte-for-byte.
///
/// # Errors
///
/// Returns one or more [`LoadError`] items describing any missing, corrupted,
/// or stale lockfile entries.
pub fn verify_lock(dir: &Path, agent: &Agent, variant: Option<&str>) -> Result<(), Vec<LoadError>> {
    let path = dir.join(LOCK_FILE_NAME);
    let raw = match std::fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) => {
            return Err(vec![LoadError {
                file: LOCK_FILE_NAME.to_string(),
                message: format!("cannot read {LOCK_FILE_NAME}: {e}"),
            }]);
        }
    };
    let committed: PromptLock = match serde_json::from_str(&raw) {
        Ok(lock) => lock,
        Err(e) => {
            return Err(vec![LoadError {
                file: LOCK_FILE_NAME.to_string(),
                message: format!("invalid {LOCK_FILE_NAME}: {e}"),
            }]);
        }
    };

    let expected = build_lock(agent);
    let mut errs = Vec::new();
    if committed.schema_version != expected.schema_version {
        errs.push(LoadError {
            file: LOCK_FILE_NAME.to_string(),
            message: format!(
                "schema_version {} does not match expected {}; run `golem agent prompt --bless`",
                committed.schema_version, expected.schema_version
            ),
        });
    }
    if committed.agent_id != expected.agent_id {
        errs.push(LoadError {
            file: LOCK_FILE_NAME.to_string(),
            message: format!(
                r#"agent_id "{}" does not match "{}"; run `golem agent prompt --bless`"#,
                committed.agent_id, expected.agent_id
            ),
        });
    }

    if let Some(name) = variant {
        let Some(exp_v) = expected.variants.get(name) else {
            let known: Vec<&str> = expected.variants.keys().map(String::as_str).collect();
            errs.push(LoadError {
                file: "agent.toml".to_string(),
                message: format!(
                    r#"unknown prompt variant "{name}" (declared: {})"#,
                    known.join(", ")
                ),
            });
            return Err(errs);
        };
        match committed.variants.get(name) {
            None => errs.push(LoadError {
                file: LOCK_FILE_NAME.to_string(),
                message: format!(
                    r#"variant "{name}" missing from {LOCK_FILE_NAME}; run `golem agent prompt --bless`"#
                ),
            }),
            Some(got_v) if got_v != exp_v => errs.push(LoadError {
                file: LOCK_FILE_NAME.to_string(),
                message: format!(
                    r#"variant "{name}" is stale (committed prompt_hash {}, expected {}); run `golem agent prompt --bless`"#,
                    got_v.prompt_hash, exp_v.prompt_hash
                ),
            }),
            Some(_) => {}
        }
    } else {
        for (name, exp_v) in &expected.variants {
            match committed.variants.get(name) {
                None => errs.push(LoadError {
                    file: LOCK_FILE_NAME.to_string(),
                    message: format!(
                        r#"variant "{name}" missing from {LOCK_FILE_NAME}; run `golem agent prompt --bless`"#
                    ),
                }),
                Some(got_v) if got_v != exp_v => errs.push(LoadError {
                    file: LOCK_FILE_NAME.to_string(),
                    message: format!(
                        r#"variant "{name}" is stale (committed prompt_hash {}, expected {}); run `golem agent prompt --bless`"#,
                        got_v.prompt_hash, exp_v.prompt_hash
                    ),
                }),
                Some(_) => {}
            }
        }
        for name in committed.variants.keys() {
            if !expected.variants.contains_key(name) {
                errs.push(LoadError {
                    file: LOCK_FILE_NAME.to_string(),
                    message: format!(
                        r#"variant "{name}" in {LOCK_FILE_NAME} is no longer declared; run `golem agent prompt --bless`"#
                    ),
                });
            }
        }
    }

    if errs.is_empty() {
        Ok(())
    } else {
        Err(errs)
    }
}

/// Produce a human-readable diff summary between committed `prompt.lock` and
/// the freshly assembled lock, or `Ok(None)` when they match.
///
/// # Errors
///
/// Returns an error if `prompt.lock` does not exist or cannot be parsed.
pub fn diff_lock(dir: &Path, agent: &Agent) -> Result<Option<String>, String> {
    let path = dir.join(LOCK_FILE_NAME);
    let raw = std::fs::read_to_string(&path)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let committed: PromptLock =
        serde_json::from_str(&raw).map_err(|e| format!("invalid {LOCK_FILE_NAME}: {e}"))?;
    let expected = build_lock(agent);
    if committed == expected {
        return Ok(None);
    }

    let mut out = String::new();
    let _ = writeln!(out, "prompt.lock differs for agent {}", agent.id());
    let all_names: BTreeSet<&str> = committed
        .variants
        .keys()
        .chain(expected.variants.keys())
        .map(String::as_str)
        .collect();
    for name in all_names {
        match (committed.variants.get(name), expected.variants.get(name)) {
            (None, Some(exp)) => {
                let _ = writeln!(
                    out,
                    "+ variant {name}: prompt_hash={} ({} bytes)",
                    exp.prompt_hash, exp.total_bytes
                );
            }
            (Some(got), None) => {
                let _ = writeln!(
                    out,
                    "- variant {name}: prompt_hash={} ({} bytes)",
                    got.prompt_hash, got.total_bytes
                );
            }
            (Some(got), Some(exp)) if got != exp => {
                let _ = writeln!(
                    out,
                    "~ variant {name}: prompt_hash {} -> {}, bytes {} -> {}",
                    got.prompt_hash, exp.prompt_hash, got.total_bytes, exp.total_bytes
                );
                if got.rendered_prompt != exp.rendered_prompt {
                    let _ = writeln!(out, "  --- committed ({name})");
                    for line in got.rendered_prompt.lines() {
                        let _ = writeln!(out, "  - {line}");
                    }
                    let _ = writeln!(out, "  +++ assembled ({name})");
                    for line in exp.rendered_prompt.lines() {
                        let _ = writeln!(out, "  + {line}");
                    }
                }
            }
            _ => {}
        }
    }
    Ok(Some(out))
}

/// Format a human-readable inspection report for `golem agent prompt <DIR> --inspect`.
pub fn inspect_text(agent: &Agent) -> String {
    let lock = build_lock(agent);
    let mut out = String::new();
    let _ = writeln!(out, "agent {}", agent.id());
    if let Some(cap) = agent.max_prompt_bytes() {
        let _ = writeln!(out, "max_bytes {cap}");
    }
    for (name, v) in &lock.variants {
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "variant {name}  prompt_hash={}  bytes={}  ~tokens={}",
            v.prompt_hash, v.total_bytes, v.approx_tokens
        );
        let _ = writeln!(out, "  bundle_hash {}", v.bundle_hash);
        if !v.facts.is_empty() {
            let pairs: Vec<String> = v
                .facts
                .iter()
                .map(|(k, val)| format!("{k}={val}"))
                .collect();
            let _ = writeln!(out, "  facts {}", pairs.join(", "));
        }
        for frag in &v.fragments {
            let _ = writeln!(
                out,
                "  fragment {:<24} {:>6} B  {}  ({})",
                frag.id,
                frag.bytes,
                &frag.sha256[..12.min(frag.sha256.len())],
                frag.source
            );
        }
    }
    out
}

const STANDARD_V1_WORDS_TOML: &str = r#"[delegate]
description = "Hand a separable sub-task to a sub agent and get back its report. Use it when a sub-task would fill your context with searching, or when a draft is long enough to write on its own. Do not delegate what one tool call answers."
profiles_heading = "Profiles you can choose:"

[delegate.args]
task = "What the sub agent should do, in full. It sees nothing but this and its profile's prompt."
profile = "Which profile to use, from the list above. Omit for the default."
persona = "Who the sub agent should be. Only profiles that take a persona use it."
hands = "Tools to grant, from the profile's list. Fewer is better. Empty for a profile with no tools."
model = "Which model the sub agent runs on, when its profile does not fix one."
model_calls = "A cap on the sub agent's model calls, below its profile's budget."

[list_sub_agents]
description = "List the sub agents you started, with each one's profile, state, and spend."

[check_sub_agent]
description = "See what one sub agent has done so far: its calls, what it last said, and any question it is waiting on."

[check_sub_agent.args]
id = "The sub agent's id, from list_sub_agents."

[read_sub_agent]
description = "Read the full result of one call a sub agent made."

[read_sub_agent.args]
id = "The sub agent's id."
call = "Which call, numbered from 1 as check_sub_agent lists them."

[steer_sub_agent]
description = "Tell a running sub agent something: an answer to its question, or a correction."

[steer_sub_agent.args]
id = "The sub agent's id."
text = "What to tell it."
interrupt = "Cut in now instead of at its next step. Only for a sub agent going the wrong way."

[cancel_sub_agent]
description = "Stop a sub agent. It reports nothing further."

[cancel_sub_agent.args]
id = "The sub agent's id."

[ask_parent]
description = "Ask the agent that started you one question, when you cannot go on without its answer."

[ask_parent.args]
question = "The question, complete enough to answer without reading your work."

[give_up]
description = "Stop and say why, when the task cannot be done with what you hold."

[give_up.args]
reason = "What stopped you, and what would be needed to finish."

[messages]
asked = "Harness note: a sub agent is waiting on your answer. Read its question with check_sub_agent and answer with steer_sub_agent. Sub agent"
check_in = "Harness note: check this sub agent with check_sub_agent if it may be stuck, steer or cancel it if it is off track, and otherwise end your turn. Sub agent"
no_answer = "No answer came. Carry on with your best judgement and say in your report what you assumed, or call give_up if you cannot."
too_many = "You have asked all the questions you may. Carry on with your best judgement, or call give_up with your reason."

[child]
morals = "Report what you found and what you did not check. Never invent an identifier or a fact. If the task asks for something you cannot do with the tools you hold, say so instead of working around it."
hands_heading = "Tools you hold:"
allowance_heading = "Model calls you may make:"
closing_heading = "Model calls you have left:"
resume = "Your last model call failed. Continue from where you were; do not repeat calls that already returned."

[load_skill]
description = "Pull in a working method before starting the kind of work it covers. The body applies from the point you load it."
skills_heading = "Skills you can load, by id:"

[load_skill.args]
skill = "The id of the skill, exactly as listed."
"#;

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn parse_fragment_strips_yaml_frontmatter_and_preserves_plain_files() {
        let plain = "# Hello\n\nBody.\n";
        let (fm, body) = parse_fragment(plain).unwrap();
        assert!(fm.requires.is_empty());
        assert_eq!(body, plain);

        let gated = "---\nrequires: [run_kpi, describe_data]\nignore_tool_refs: [read]\n---\n\nUse `run_kpi`.\n";
        let (fm, body) = parse_fragment(gated).unwrap();
        assert_eq!(fm.requires, vec!["run_kpi", "describe_data"]);
        assert_eq!(fm.ignore_tool_refs, vec!["read"]);
        assert_eq!(body, "Use `run_kpi`.\n");
    }

    #[test]
    fn unresolved_placeholders_caught_in_prose_but_ignored_in_json_and_code() {
        let clean = "Return JSON like {\"satisfied\": true} or `{catalog}` in code:\n```json\n{\"key\": \"{value}\"}\n```\n";
        assert!(find_unresolved_placeholders(clean).is_empty());

        let dirty = "Fill {catalog} and {user_name} before sending.\n";
        assert_eq!(
            find_unresolved_placeholders(dirty),
            vec!["catalog".to_string(), "user_name".to_string()]
        );
    }

    #[test]
    fn detect_tool_refs_scans_code_spans_fenced_blocks_and_mcp_idents_not_plain_prose() {
        let declared: BTreeSet<String> = ["read", "write_file", "run_kpi"]
            .into_iter()
            .map(str::to_string)
            .collect();
        let body = "Always read the plan carefully before acting.\n\
                    Call `write_file` or mcp__bi__run_query.\n\
                    ```python\n\
                    run_kpi(name='rev')\n\
                    ```\n";
        let refs = detect_tool_refs(body, &declared, &[]);
        assert!(!refs.contains("read"), "plain prose word must not match");
        assert!(refs.contains("write_file"));
        assert!(refs.contains("run_kpi"));
        assert!(refs.contains("mcp__bi__run_query"));

        let filtered = detect_tool_refs(body, &declared, &["write_file".to_string()]);
        assert!(!filtered.contains("write_file"));
    }

    #[test]
    fn standard_v1_preset_merges_partial_local_override() {
        let (words, toml_text) = resolve_words_preset(
            WORDS_PRESET_STANDARD_V1,
            Some("[child]\nmorals = \"Custom morals.\"\n"),
        )
        .unwrap();
        assert_eq!(words.child.as_ref().unwrap().morals, "Custom morals.");
        assert_eq!(
            words.child.as_ref().unwrap().hands_heading,
            "Tools you hold:"
        );
        assert!(toml_text.contains("Custom morals."));
    }
}
