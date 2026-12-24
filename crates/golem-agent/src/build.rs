//! Turn a loaded agent into a session [`Config`](golem_session::Config).

use std::collections::BTreeSet;
use std::sync::Arc;
use std::time::Duration;

use golem_core::context::{ContextId, ContextPort, MemoryContext};
use golem_core::journal::JournalPort;
use golem_core::prompt::PromptFragment;
use golem_core::protocol::Disclosure;
use golem_core::trace::Tracing;
use golem_core::types::{BudgetAllowance, CapabilityId, SessionKey, TrustedScope};
use golem_session::delegate::{self, Delegation, Profile, Profiles, Prose};
use golem_session::handle::{Config, PromptConfig};
use golem_session::models::{Models, SharedModel};
use golem_session::skills::{self, SkillWords, Skills};
use golem_session::supervise::{self, CheckIn, Spec, Words};
use golem_session::tool_search;
use golem_session::tools::Tools;
use golem_session::Memory;

use crate::files::{ChildWords, DelegateWords, LoadSkillWords, ToolWords, WordsFile};
use crate::load::Agent;

/// The binary's share of a session: everything the files do not say.
pub struct Base<J> {
    /// Journal port for this session.
    pub journal: J,
    /// Session identity.
    pub key: SessionKey,
    /// Authority tools may read.
    pub scope: TrustedScope,
    /// Model-call queue deadline.
    pub queue_deadline: Duration,
    /// Client replay depth on attach.
    pub replay_turns: usize,
    /// Stream disclosure policy.
    pub disclose: Disclosure,
    /// Cross-session memory settings.
    pub memory: Memory,
    /// Model and capability tracing.
    pub trace: Tracing,
}

impl Agent {
    /// One session's `Config`. `offered` is every tool the binary registered
    /// from this agent's bridge; tools the agent holds but `offered` lacks are
    /// left out, as the bridge withheld them. Reads nothing from disk.
    ///
    /// # Errors
    ///
    /// A registration the session's table refuses, or a model `models` lacks.
    pub fn config<J>(
        &self,
        offered: &Tools,
        models: &Models,
        base: Base<J>,
    ) -> Result<Config<SharedModel, J>, String>
    where
        J: JournalPort + Clone + Send + Sync + 'static,
    {
        let (held_ids, held_names) = held_in_offered(self, offered)?;
        let mut tools = offered.retain(&held_ids)?;
        let tools_for_profiles = tools.clone();

        let skill_source = skill_source(self);
        let skill_words = self.words().and_then(|w| w.load_skill.as_ref());

        if self.has_skills_dir() {
            let words =
                skill_words.ok_or_else(|| "words.toml: [load_skill] is missing".to_string())?;
            skills::install(
                &mut tools,
                &Skills {
                    source: Arc::clone(&skill_source) as Arc<dyn ContextPort + Send + Sync>,
                    offer: session_skill_offer(self),
                    words: skill_words_from(words),
                },
                &held_names,
            )?;
        }

        let max_delegations = self.delegation().map(|d| d.max_delegations).unwrap_or(0);

        if self.delegation().is_some() {
            let words = self
                .words()
                .ok_or_else(|| "agent.toml: [delegation] needs [words] file".to_string())?;
            let delegation = build_delegation(
                self,
                &tools_for_profiles,
                &held_names,
                Arc::clone(&skill_source),
                skill_words,
                models,
                &base,
            )?;
            let supervise_words = supervise_words(self, words, &held_names)?;
            supervise::install(&mut tools, delegation, supervise_words)?;
        }

        let budget = self.budget();
        let child_allowance = BudgetAllowance::new(
            budget.child_model_calls.unwrap_or(0),
            budget.child_tool_calls.unwrap_or(0),
        );

        let search = self
            .tool_search()
            .and_then(|policy| policy.narrowed(&held_ids.iter().copied().collect()))
            .map(Arc::new);
        if let Some(policy) = &search {
            let skills = skill_words
                .filter(|_| self.has_skills_dir())
                .map(|words| Skills {
                    source: Arc::clone(&skill_source) as Arc<dyn ContextPort + Send + Sync>,
                    offer: session_skill_offer(self),
                    words: skill_words_from(words),
                });
            skills::ensure_search_routes(policy, skills.as_ref(), &held_names)?;
            tool_search::install(&mut tools, Arc::clone(policy))?;
        }
        let mut effective_held = held_names.clone();
        for spec in tools.specs() {
            let name = spec.capability.as_str().to_string();
            if !effective_held.contains(&name) {
                effective_held.push(name);
            }
        }
        let mut frozen = self.compile_prompt_for_held(&effective_held);
        if let Some(policy) = &search {
            if let Some(catalogue) = golem_core::capabilities::tool_search::catalogue(policy) {
                frozen = frozen.with_fragment(PromptFragment::new(
                    "tool_catalogue",
                    None,
                    "tool_search",
                    catalogue,
                ));
            }
        }
        let prompt = frozen.render();

        let model = models.get(self.model(), tools.specs())?;

        Ok(Config {
            model,
            journal: base.journal,
            key: base.key,
            scope: base.scope,
            prompt,
            prompt_config: PromptConfig {
                frozen: Some(frozen),
                tenant_policy: None,
                attachments: Vec::new(),
            },
            resolutions: None,
            tools,
            sandbox: None,
            model_budget: budget.model_calls,
            cap_budget: budget.tool_calls,
            child_allowance,
            max_delegations,
            queue_deadline: base.queue_deadline,
            replay_turns: base.replay_turns,
            disclose: base.disclose,
            memory: base.memory,
            retool: None,
            trace: base.trace,
        })
    }

    /// `delegate`'s description from the files alone: profile tool lines use
    /// every name in `[hands]`. [`Self::config`] rebuilds this text with only
    /// tools the bridge registered in `offered`, omitting withheld ones.
    pub fn delegate_description(&self) -> Option<String> {
        self.delegate_text(self.tools())
    }

    fn delegate_text(&self, held: &[String]) -> Option<String> {
        let words = self.words()?;
        let delegate = words.delegate.as_ref()?;
        let default = self.default_profile()?;
        let lines: Vec<String> = self
            .profiles()
            .iter()
            .map(|p| {
                let tools = profile_tool_names(p, held);
                profile_line(&p.name, p.name == default, &p.purpose, &tools)
            })
            .collect();
        Some(format!(
            "{}\n\n{}\n{}",
            delegate.description.trim(),
            delegate.profiles_heading.trim(),
            lines.join("\n")
        ))
    }
}

fn held_in_offered(
    agent: &Agent,
    offered: &Tools,
) -> Result<(Vec<CapabilityId>, Vec<String>), String> {
    let offered: BTreeSet<&str> = offered
        .specs()
        .iter()
        .map(|s| s.capability.as_str())
        .collect();
    let mut ids = Vec::new();
    let mut names = Vec::new();
    for name in agent.tools() {
        if !offered.contains(name.as_str()) {
            continue;
        }
        ids.push(CapabilityId::new(name).map_err(|e| format!("invalid tool name {name:?}: {e}"))?);
        names.push(name.clone());
    }
    Ok((ids, names))
}

fn skill_source(agent: &Agent) -> Arc<MemoryContext> {
    let ctx = MemoryContext::default();
    for skill in agent.skills().values() {
        let requires: Vec<&str> = skill.requires.iter().map(String::as_str).collect();
        ctx.offer_requiring(
            &skill.id,
            &skill.name,
            &skill.description,
            &requires,
            &skill.body,
        );
    }
    Arc::new(ctx)
}

fn session_skill_offer(agent: &Agent) -> Option<Vec<ContextId>> {
    agent
        .session_skills()
        .map(|ids| ids.into_iter().map(|id| ContextId::new(&id)).collect())
}

fn skill_words_from(words: &LoadSkillWords) -> SkillWords {
    SkillWords {
        description: words.description.clone(),
        skills_heading: words.skills_heading.clone(),
        skill_arg: words.args.skill.clone(),
    }
}

fn with_space(heading: &str) -> String {
    if heading.is_empty() {
        return String::new();
    }
    if heading.ends_with(char::is_whitespace) {
        heading.to_string()
    } else {
        format!("{heading} ")
    }
}

fn child_prose(child: &ChildWords) -> Prose {
    Prose {
        morals: child.morals.clone(),
        hands_heading: with_space(&child.hands_heading),
        allowance_heading: with_space(&child.allowance_heading),
        closing_heading: with_space(&child.closing_heading),
        resume: child.resume.clone(),
    }
}

fn format_purpose(purpose: &str) -> String {
    let p = purpose.trim();
    if p.ends_with('.') || p.ends_with('!') || p.ends_with('?') {
        p.to_string()
    } else {
        format!("{p}.")
    }
}

fn profile_line(name: &str, is_default: bool, purpose: &str, tools: &[String]) -> String {
    let suffix = if is_default { " (default)" } else { "" };
    let purpose = format_purpose(purpose);
    if tools.is_empty() {
        format!("- {name}{suffix}: {purpose} No tools.")
    } else {
        format!("- {name}{suffix}: {purpose} Tools: {}.", tools.join(", "))
    }
}

fn profile_tool_names(profile: &crate::load::ResolvedProfile, held: &[String]) -> Vec<String> {
    let held: BTreeSet<&str> = held.iter().map(String::as_str).collect();
    profile
        .tools
        .iter()
        .filter(|t| held.contains(t.as_str()))
        .cloned()
        .collect()
}

fn profile_persona(agent: &Agent, name: &str) -> Result<String, String> {
    agent
        .profiles()
        .iter()
        .find(|p| p.name == name)
        .map(|p| p.persona_prompt.clone())
        .ok_or_else(|| format!("profile {name:?} has no resolved persona prompt"))
}

fn build_delegation<J>(
    agent: &Agent,
    tools_for_profiles: &Tools,
    held_names: &[String],
    skill_source: Arc<MemoryContext>,
    skill_words: Option<&LoadSkillWords>,
    models: &Models,
    base: &Base<J>,
) -> Result<Delegation<J>, String>
where
    J: JournalPort + Clone + Send + Sync + 'static,
{
    let section = agent
        .delegation()
        .ok_or_else(|| "delegation missing".to_string())?;
    let words = agent.words().ok_or_else(|| "words missing".to_string())?;
    let child = words
        .child
        .as_ref()
        .ok_or_else(|| "words.toml: [child] is missing".to_string())?;

    let held: BTreeSet<&str> = held_names.iter().map(String::as_str).collect();
    let mut by_name = std::collections::BTreeMap::new();
    for profile in agent.profiles() {
        let profile_tools: Vec<CapabilityId> = profile
            .tools
            .iter()
            .filter(|t| held.contains(t.as_str()))
            .map(|t| CapabilityId::new(t).map_err(|e| format!("invalid tool name {t:?}: {e}")))
            .collect::<Result<Vec<_>, _>>()?;
        let tools = tools_for_profiles.subset(&profile_tools)?;

        let skills = if profile.skills.is_empty() {
            None
        } else {
            let words =
                skill_words.ok_or_else(|| "words.toml: [load_skill] is missing".to_string())?;
            Some(Skills {
                source: Arc::clone(&skill_source) as Arc<dyn ContextPort + Send + Sync>,
                offer: Some(profile.skills.iter().map(ContextId::new).collect()),
                words: skill_words_from(words),
            })
        };

        by_name.insert(
            profile.name.clone(),
            Profile {
                purpose: profile.purpose.clone(),
                persona: profile_persona(agent, &profile.name)?,
                persona_from_call: profile.from_call,
                tools,
                skills,
                tool_search: profile
                    .tool_search
                    .as_ref()
                    .and_then(|policy| policy.narrowed(&profile_tools.iter().copied().collect()))
                    .map(Arc::new),
                allowance: BudgetAllowance::new(profile.model_calls, profile.tool_calls),
                model: profile.model.clone(),
            },
        );
    }

    let check_in = section.check_in.as_ref().map(check_in);
    let ask_deadline = Duration::from_secs(section.ask_deadline_secs.unwrap_or(600));

    Ok(Delegation {
        models: models.clone(),
        profiles: Profiles {
            by_name,
            default: section.default.clone(),
        },
        prose: child_prose(child),
        journal: base.journal.clone(),
        queue_deadline: base.queue_deadline,
        check_in,
        ask_deadline,
    })
}

fn check_in(c: &crate::files::CheckInSection) -> CheckIn {
    CheckIn {
        every_model_calls: c.every_model_calls,
        near_allowance: c.near_allowance,
        quiet: Duration::from_secs(c.quiet_secs),
    }
}

fn spec_from_tool(words: &ToolWords, arg_keys: &[&'static str]) -> Spec {
    Spec {
        description: words.description.clone(),
        args: arg_keys
            .iter()
            .map(|key| (*key, words.args.get(*key).cloned().unwrap_or_default()))
            .collect(),
    }
}

fn delegate_spec(agent: &Agent, delegate: &DelegateWords, held: &[String]) -> Result<Spec, String> {
    let description = agent
        .delegate_text(held)
        .ok_or_else(|| "delegate description unavailable".to_string())?;
    Ok(Spec {
        description,
        args: vec![
            (delegate::arg::TASK, delegate.args.task.clone()),
            (delegate::arg::PROFILE, delegate.args.profile.clone()),
            (delegate::arg::PERSONA, delegate.args.persona.clone()),
            (delegate::arg::HANDS, delegate.args.hands.clone()),
            (delegate::arg::MODEL, delegate.args.model.clone()),
            (
                delegate::arg::MODEL_CALLS,
                delegate.args.model_calls.clone(),
            ),
        ],
    })
}

fn supervise_words(agent: &Agent, words: &WordsFile, held: &[String]) -> Result<Words, String> {
    let delegate = words
        .delegate
        .as_ref()
        .ok_or_else(|| "words.toml: [delegate] is missing".to_string())?;
    let list = words
        .list_sub_agents
        .as_ref()
        .ok_or_else(|| "words.toml: [list_sub_agents] is missing".to_string())?;
    let check = words
        .check_sub_agent
        .as_ref()
        .ok_or_else(|| "words.toml: [check_sub_agent] is missing".to_string())?;
    let read = words
        .read_sub_agent
        .as_ref()
        .ok_or_else(|| "words.toml: [read_sub_agent] is missing".to_string())?;
    let steer = words
        .steer_sub_agent
        .as_ref()
        .ok_or_else(|| "words.toml: [steer_sub_agent] is missing".to_string())?;
    let cancel = words
        .cancel_sub_agent
        .as_ref()
        .ok_or_else(|| "words.toml: [cancel_sub_agent] is missing".to_string())?;
    let ask_parent = words
        .ask_parent
        .as_ref()
        .ok_or_else(|| "words.toml: [ask_parent] is missing".to_string())?;
    let give_up = words
        .give_up
        .as_ref()
        .ok_or_else(|| "words.toml: [give_up] is missing".to_string())?;
    let messages = words
        .messages
        .as_ref()
        .ok_or_else(|| "words.toml: [messages] is missing".to_string())?;

    Ok(Words {
        delegate: delegate_spec(agent, delegate, held)?,
        list: spec_from_tool(list, &[]),
        check: spec_from_tool(check, &[supervise::arg::ID]),
        read: spec_from_tool(read, &[supervise::arg::ID, supervise::arg::CALL]),
        steer: spec_from_tool(
            steer,
            &[
                supervise::arg::ID,
                supervise::arg::TEXT,
                supervise::arg::INTERRUPT,
            ],
        ),
        cancel: spec_from_tool(cancel, &[supervise::arg::ID]),
        ask_parent: spec_from_tool(ask_parent, &[supervise::arg::QUESTION]),
        give_up: spec_from_tool(give_up, &[supervise::arg::REASON]),
        asked: messages.asked.clone(),
        check_in: messages.check_in.clone(),
        no_answer: messages.no_answer.clone(),
        too_many: messages.too_many.clone(),
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, missing_docs)]
mod tests {
    use std::fs;
    use std::path::Path;
    use std::sync::Arc;
    use std::time::Duration;

    use golem_core::capabilities::DeclBuilder;
    use golem_core::journal::MemoryJournal;
    use golem_core::model::ScriptedModel;
    use golem_core::protocol::Disclosure;
    use golem_core::trace::Tracing;
    use golem_core::types::{
        BudgetAllowance, CapabilityId, CapabilityResult, Class, Outcome, Payload, SessionId,
        SessionKey, SubjectId, TenantId, Trust,
    };
    use golem_session::handle::Config;
    use golem_session::models::{Models, SharedModel};
    use golem_session::tools::Tools;
    use golem_session::Memory;

    use super::*;
    use crate::Agent;

    fn fixture_dir() -> &'static Path {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/good")
            .leak()
    }

    fn agent() -> Agent {
        Agent::load(fixture_dir(), &["default", "fast"]).unwrap()
    }

    fn offered() -> Tools {
        let mut t = Tools::new();
        t.add_text("read_thing", |_| async { "read".into() })
            .unwrap();
        t.add_declared(
            DeclBuilder::new(CapabilityId::from_static("write_thing")).mutating(true),
            |_| async {
                CapabilityResult {
                    effect: golem_core::types::EffectId::new(
                        SessionId::from_raw(1),
                        golem_core::types::EpochId::INITIAL,
                        golem_core::types::Seq::from_raw(1),
                        golem_core::types::EffectPath::root(0),
                    ),
                    capability: CapabilityId::from_static("write_thing"),
                    outcome: Outcome::Ok,
                    payload: Payload::inline_text("wrote", Class::Operational),
                    classification: Class::Operational,
                    trust: Trust::Trusted,
                    subtree: None,
                    block: golem_core::types::BlockIndex::from_raw(0),
                }
            },
        )
        .unwrap();
        t.describe("read_thing", "Read a thing.", &[]).unwrap();
        t.describe("write_thing", "Write a thing.", &[]).unwrap();
        t
    }

    fn offered_read_only() -> Tools {
        let mut t = Tools::new();
        t.add_text("read_thing", |_| async { "read".into() })
            .unwrap();
        t.describe("read_thing", "Read a thing.", &[]).unwrap();
        t
    }

    fn models() -> Models {
        let mut m = Models::new("default");
        m.add("default", |_| Arc::new(ScriptedModel { events: vec![] }));
        m.add("fast", |_| Arc::new(ScriptedModel { events: vec![] }));
        m
    }

    fn base() -> Base<MemoryJournal> {
        Base {
            journal: MemoryJournal::new(),
            key: SessionKey {
                tenant: TenantId::from_raw(1),
                subject: SubjectId::from_raw(1),
                session: SessionId::from_raw(1),
            },
            scope: TrustedScope::resolve(
                TenantId::from_raw(1),
                SubjectId::from_raw(1),
                SessionId::from_raw(1),
                Vec::new(),
                0,
            ),
            queue_deadline: Duration::from_secs(120),
            replay_turns: 0,
            disclose: Disclosure::default(),
            memory: Memory::default(),
            trace: Tracing::off(),
        }
    }

    #[test]
    fn the_session_holds_its_tools_skills_and_delegation() {
        let cfg = agent().config(&offered(), &models(), base()).unwrap();
        let names: Vec<&str> = cfg
            .tools
            .specs()
            .iter()
            .map(|s| s.capability.as_str())
            .collect();
        for want in [
            "read_thing",
            "write_thing",
            "load_skill",
            "delegate",
            "list_sub_agents",
            "check_sub_agent",
            "read_sub_agent",
            "steer_sub_agent",
            "cancel_sub_agent",
        ] {
            assert!(names.contains(&want), "{want} missing from {names:?}");
        }
        assert_eq!(cfg.prompt, "You are the fixture session agent.");
        assert_eq!(cfg.model_budget, 10);
        assert_eq!(cfg.cap_budget, 20);
        assert_eq!(cfg.child_allowance, BudgetAllowance::new(5, 8));
        assert_eq!(cfg.max_delegations, 2);
    }

    fn offered_write_only() -> Tools {
        let mut t = Tools::new();
        t.add_declared(
            DeclBuilder::new(CapabilityId::from_static("write_thing")).mutating(true),
            |_| async {
                CapabilityResult {
                    effect: golem_core::types::EffectId::new(
                        SessionId::from_raw(1),
                        golem_core::types::EpochId::INITIAL,
                        golem_core::types::Seq::from_raw(1),
                        golem_core::types::EffectPath::root(0),
                    ),
                    capability: CapabilityId::from_static("write_thing"),
                    outcome: Outcome::Ok,
                    payload: Payload::inline_text("wrote", Class::Operational),
                    classification: Class::Operational,
                    trust: Trust::Trusted,
                    subtree: None,
                    block: golem_core::types::BlockIndex::from_raw(0),
                }
            },
        )
        .unwrap();
        t.describe("write_thing", "Write a thing.", &[]).unwrap();
        t
    }

    fn delegate_description_in(tools: &Tools) -> &str {
        &tools
            .specs()
            .iter()
            .find(|s| s.capability.as_str() == "delegate")
            .unwrap()
            .description
    }

    #[test]
    fn a_withheld_tool_is_left_out_not_fatal() {
        let cfg = agent()
            .config(&offered_read_only(), &models(), base())
            .unwrap();
        let names: Vec<&str> = cfg
            .tools
            .specs()
            .iter()
            .map(|s| s.capability.as_str())
            .collect();
        assert!(names.contains(&"read_thing"));
        assert!(!names.contains(&"write_thing"));

        let cfg = agent()
            .config(&offered_write_only(), &models(), base())
            .unwrap();
        let names: Vec<&str> = cfg
            .tools
            .specs()
            .iter()
            .map(|s| s.capability.as_str())
            .collect();
        assert!(!names.contains(&"read_thing"));
        assert!(names.contains(&"write_thing"));
        let delegate_desc = delegate_description_in(&cfg.tools);
        assert!(
            delegate_desc.contains("No tools."),
            "withheld read_thing must drop from delegate listing: {delegate_desc}"
        );
        assert!(
            !delegate_desc.contains("read_thing"),
            "delegate description must not name withheld tool: {delegate_desc}"
        );
    }

    #[test]
    fn quiet_secs_becomes_the_quiet_check_in() {
        let section = |quiet_secs| crate::files::CheckInSection {
            every_model_calls: 6,
            near_allowance: true,
            quiet_secs,
        };
        assert_eq!(check_in(&section(0)).quiet, Duration::ZERO);
        assert_eq!(check_in(&section(90)).quiet, Duration::from_secs(90));
        assert_eq!(check_in(&section(90)).every_model_calls, 6);
    }

    #[test]
    fn the_delegate_description_lists_profiles() {
        assert_eq!(
            agent().delegate_description().unwrap(),
            "Delegate a sub-task.\n\nProfiles:\n- helper (default): Reads things for the session agent. Tools: read_thing."
        );
    }

    fn agent_from(dir: &Path) -> Agent {
        Agent::load(dir, &["default", "fast"]).unwrap()
    }

    fn copy_fixture(from: &Path, to: &Path) {
        for entry in fs::read_dir(from).unwrap() {
            let entry = entry.unwrap();
            let path = entry.path();
            let dest = to.join(path.file_name().unwrap());
            if path.is_dir() {
                fs::create_dir_all(&dest).unwrap();
                copy_fixture(&path, &dest);
            } else {
                if let Some(parent) = dest.parent() {
                    fs::create_dir_all(parent).unwrap();
                }
                fs::copy(&path, &dest).unwrap();
            }
        }
    }

    #[test]
    fn a_profile_persona_joins_every_prompt_file() {
        let tmp = tempfile::tempdir().unwrap();
        copy_fixture(fixture_dir(), tmp.path());
        fs::write(
            tmp.path().join("prompts/helper-extra.md"),
            "Second helper paragraph.",
        )
        .unwrap();
        let profile = tmp.path().join("helper.agent.toml");
        let text = fs::read_to_string(&profile).unwrap();
        fs::write(
            profile,
            text.replace(
                r#"prompt = ["prompts/helper.md"]"#,
                r#"prompt = ["prompts/helper.md", "prompts/helper-extra.md"]"#,
            ),
        )
        .unwrap();
        let a = agent_from(tmp.path());
        let helper = a.profiles().iter().find(|p| p.name == "helper").unwrap();
        assert_eq!(
            helper.persona_prompt,
            "You are the helper profile. Use write_thing when needed. The helpr name is not a profile.\n\nSecond helper paragraph."
        );
    }

    fn hidden() -> Agent {
        Agent::load(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/hidden"),
            &["default", "fast"],
        )
        .unwrap()
    }

    const HIDDEN_TOOLS: [&str; 7] = [
        "get_ticket",
        "post_reply",
        "find_transaction",
        "list_bank_connections",
        "post_pending_txns",
        "describe_data",
        "batch_query_data",
    ];

    /// The hidden agent's tools as stubs, less any the bridge withheld.
    fn hidden_offered(withheld: &[&str]) -> Tools {
        let mut t = Tools::new();
        for name in HIDDEN_TOOLS.iter().filter(|n| !withheld.contains(n)) {
            t.add_text(name, |_| async { "ok".into() }).unwrap();
            t.describe(name, "A stub.", &[]).unwrap();
        }
        t
    }

    fn spec_names(cfg: &Config<SharedModel, MemoryJournal>) -> Vec<String> {
        cfg.tools
            .specs()
            .iter()
            .map(|s| s.capability.as_str().to_string())
            .collect()
    }

    #[test]
    fn a_search_policy_installs_search_tools_and_lists_its_groups() {
        let agent = hidden();
        let cfg = agent
            .config(&hidden_offered(&[]), &models(), base())
            .unwrap();
        assert!(spec_names(&cfg).contains(&"search_tools".to_string()));
        let offered = hidden_offered(&[]);
        let (held_ids, _) = held_in_offered(&agent, &offered).unwrap();
        let narrowed = agent
            .tool_search()
            .and_then(|policy| policy.narrowed(&held_ids.iter().copied().collect()))
            .unwrap();
        let expected = tool_search::with_catalogue(agent.prompt(), &narrowed);
        assert_eq!(cfg.prompt, expected);
        assert!(cfg
            .prompt
            .contains("- portal: Find transactions and bank connections in the portal (2 tools)"));
        assert!(
            !cfg.prompt.contains("- ledger:"),
            "skill-only groups are not listed"
        );
        assert!(!cfg.prompt.contains("- analysis:"));
    }

    #[test]
    fn a_withheld_tool_leaves_the_policy() {
        let cfg = hidden()
            .config(
                &hidden_offered(&["list_bank_connections"]),
                &models(),
                base(),
            )
            .unwrap();
        assert!(cfg
            .prompt
            .contains("- portal: Find transactions and bank connections in the portal (1 tool)"));
    }

    #[test]
    fn without_a_search_table_the_session_is_unchanged() {
        let cfg = agent().config(&offered(), &models(), base()).unwrap();
        assert_eq!(cfg.prompt, "You are the fixture session agent.");
        assert!(!spec_names(&cfg).contains(&"search_tools".to_string()));
    }

    #[test]
    fn a_profile_carries_its_own_policy() {
        let tmp = tempfile::tempdir().unwrap();
        copy_fixture(fixture_dir(), tmp.path());
        let profile = tmp.path().join("helper.agent.toml");
        let text = fs::read_to_string(&profile).unwrap();
        fs::write(
            &profile,
            format!(
                "{text}\n[hands.search.groups.reads]\nabout = \"Read things\"\ntools = [\"read_thing\"]\n"
            ),
        )
        .unwrap();
        let a = agent_from(tmp.path());
        let tools = offered();
        let held = vec!["read_thing".to_string(), "write_thing".to_string()];
        let delegation = build_delegation(
            &a,
            &tools,
            &held,
            skill_source(&a),
            a.words().and_then(|w| w.load_skill.as_ref()),
            &models(),
            &base(),
        )
        .unwrap();
        let policy = delegation.profiles.by_name["helper"]
            .tool_search
            .as_ref()
            .unwrap();
        assert_eq!(policy.groups.keys().collect::<Vec<_>>(), ["reads"]);
    }

    #[test]
    fn headings_get_a_space_before_the_list() {
        let a = agent();
        let child = a.words().unwrap().child.as_ref().unwrap();
        let prose = child_prose(child);
        assert_eq!(prose.hands_heading, "Tools: ");
        assert_eq!(prose.allowance_heading, "Budget: ");
        assert_eq!(prose.closing_heading, "When done: ");
    }
}
