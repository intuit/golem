//! Register `load_skill` for a holder from config, with loadable skills in the tool description.
//!
//! Agents loaded from config list skills in the tool description so a
//! subagent granted the tool also receives the catalog.

use std::collections::BTreeSet;
use std::sync::Arc;

use golem_core::capabilities::pack_context;
use golem_core::context::{ContextError, ContextId, ContextMeta, ContextPort, Requiring};
use golem_core::types::{CapabilityId, CapabilityResult, Class, Outcome, Payload, Trust};

use crate::tools::{AsyncCall, Tools};

/// `load_skill`'s words, from the root.
#[derive(Clone, Debug, Default)]
pub struct SkillWords {
    /// What the tool is for.
    pub description: String,
    /// Introduces the generated list of loadable skills.
    pub skills_heading: String,
    /// The `skill` argument's description.
    pub skill_arg: String,
}

/// Skills one holder may load.
#[derive(Clone)]
pub struct Skills {
    /// Every skill the agent has. Must be a source no session can write.
    pub source: Arc<dyn ContextPort + Send + Sync>,
    /// Which ids this holder is offered; every id in `source` when `None`.
    pub offer: Option<Vec<ContextId>>,
    /// The tool's words.
    pub words: SkillWords,
}

/// Refuse a narrowed policy if any skill-only tool has no loadable skill.
pub fn ensure_search_routes(
    policy: &golem_core::types::ToolSearch,
    skills: Option<&Skills>,
    present: &[String],
) -> Result<(), String> {
    let available: BTreeSet<String> = match skills {
        Some(skills) => Requiring::new(Port(Arc::clone(&skills.source)), present.iter().cloned())
            .list()
            .map_err(unavailable)?
            .into_iter()
            .filter(|m| {
                skills
                    .offer
                    .as_ref()
                    .is_none_or(|offer| offer.contains(&m.id))
            })
            .map(|m| m.id.as_str().to_string())
            .collect(),
        None => BTreeSet::new(),
    };
    for group in policy.groups.values().filter(|group| !group.search) {
        for tool in group.tools.keys() {
            if !policy
                .skills_loading(*tool)
                .into_iter()
                .any(|skill| available.contains(skill))
            {
                return Err(format!(
                    "skill-only tool {tool} has no loadable skill with the available tools"
                ));
            }
        }
    }
    Ok(())
}

/// Register `load_skill` on `tools` for a holder whose tools are `present`.
///
/// Registers nothing, and returns `Ok(false)`, when no offered skill's
/// `requires` are all in `present`.
///
/// # Errors
///
/// A blank word, a listing the source cannot give, or a refused registration.
pub fn install(tools: &mut Tools, skills: &Skills, present: &[String]) -> Result<bool, String> {
    if skills.words.description.trim().is_empty() {
        return Err("skill words: description is empty".into());
    }
    if skills.words.skills_heading.trim().is_empty() {
        return Err("skill words: skills_heading is empty".into());
    }
    if skills.words.skill_arg.trim().is_empty() {
        return Err("skill words: skill_arg is empty".into());
    }

    let port = Port(Arc::clone(&skills.source));
    let all = port.list().map_err(unavailable)?;
    if let Some(offer) = &skills.offer {
        let ids: BTreeSet<_> = all.iter().map(|m| &m.id).collect();
        for id in offer {
            if !ids.contains(id) {
                return Err(format!("skills offer: no skill named {id}"));
            }
        }
    }

    let requiring = Requiring::new(Port(Arc::clone(&skills.source)), present.iter().cloned());
    let visible: Vec<ContextMeta> = requiring
        .list()
        .map_err(unavailable)?
        .into_iter()
        .filter(|m| skills.offer.as_ref().is_none_or(|o| o.contains(&m.id)))
        .collect();
    if visible.is_empty() {
        return Ok(false);
    }

    let visible_ids: BTreeSet<ContextId> = visible.iter().map(|m| m.id.clone()).collect();
    let offered = Offered {
        inner: requiring,
        visible: visible_ids,
        metas: visible,
    };

    let description = tool_description(&skills.words, &offered.metas);

    tools.add_declared(pack_context::load_skill(), move |call: AsyncCall| {
        let offered = offered.clone();
        let effect = call.request.effect.clone();
        let args = call.request.args.clone();
        let block = call.request.block;
        async move {
            let done = tokio::task::spawn_blocking({
                let effect = effect.clone();
                move || golem_core::capabilities::skills::load(&offered, &args, &effect)
            })
            .await;
            match done {
                Ok(mut r) => {
                    r.block = block;
                    r
                }
                Err(_) => CapabilityResult {
                    effect: effect.clone(),
                    capability: CapabilityId::LoadSkill,
                    outcome: Outcome::Failed,
                    payload: Payload::inline_text(
                        "the skills source is unavailable for this session",
                        Class::Operational,
                    ),
                    classification: Class::Operational,
                    trust: Trust::Trusted,
                    subtree: None,
                    block,
                },
            }
        }
    })?;

    tools.describe(
        "load_skill",
        &description,
        &[(
            golem_core::capabilities::skills::ARG,
            &skills.words.skill_arg,
        )],
    )?;

    Ok(true)
}

fn tool_description(words: &SkillWords, visible: &[ContextMeta]) -> String {
    let lines: Vec<String> = visible
        .iter()
        .map(|m| format!("- {}: {}", m.id, m.description.trim()))
        .collect();
    format!(
        "{}\n\n{}\n{}",
        words.description.trim(),
        words.skills_heading.trim(),
        lines.join("\n")
    )
}

fn unavailable(err: ContextError) -> String {
    match err {
        ContextError::Unavailable(why) => why,
        ContextError::NotFound(id) => format!("no authored context item {id}"),
    }
}

#[derive(Clone)]
struct Port(Arc<dyn ContextPort + Send + Sync>);

impl ContextPort for Port {
    fn list(&self) -> Result<Vec<ContextMeta>, ContextError> {
        self.0.list()
    }

    fn get(&self, id: &ContextId) -> Result<String, ContextError> {
        self.0.get(id)
    }
}

#[derive(Clone)]
struct Offered {
    inner: Requiring<Port>,
    visible: BTreeSet<ContextId>,
    metas: Vec<ContextMeta>,
}

impl ContextPort for Offered {
    fn list(&self) -> Result<Vec<ContextMeta>, ContextError> {
        Ok(self.metas.clone())
    }

    fn get(&self, id: &ContextId) -> Result<String, ContextError> {
        if !self.visible.contains(id) {
            return Err(ContextError::NotFound(id.clone()));
        }
        self.inner.get(id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use golem_core::context::MemoryContext;
    use golem_core::types::TrustedScope;
    use golem_core::types::{
        BlockIndex, DispatchRequest, EffectId, EffectPath, EpochId, FlowLabel, Seq, SessionId,
        SubjectId, TenantId,
    };

    fn source() -> Arc<dyn ContextPort + Send + Sync> {
        let s = MemoryContext::default();
        s.offer(
            "escalation",
            "Escalation",
            "When to hand a ticket to a person.",
            "esc body",
        );
        s.offer_requiring(
            "refund-policy",
            "Refunds",
            "The refund rules.",
            &["lookup_account"],
            "refund body",
        );
        s.offer("unoffered", "Other", "Not offered.", "other body");
        Arc::new(s)
    }

    fn words() -> SkillWords {
        SkillWords {
            description: "Pull in a working method.".into(),
            skills_heading: "Skills you can load, by id:".into(),
            skill_arg: "The id, exactly as listed.".into(),
        }
    }

    fn offered() -> Skills {
        Skills {
            source: source(),
            offer: Some(vec![
                ContextId::new("refund-policy"),
                ContextId::new("escalation"),
            ]),
            words: words(),
        }
    }

    #[test]
    fn skill_only_tool_requires_a_loadable_skill_after_tools_are_narrowed() {
        let s = MemoryContext::default();
        s.offer_requiring(
            "refund-policy",
            "Refunds",
            "Rules",
            &["lookup_account", "read_thing"],
            "body",
        );
        let skills = Skills {
            source: Arc::new(s),
            offer: None,
            words: words(),
        };
        let read = CapabilityId::from_static("read_thing");
        let policy = golem_core::types::ToolSearch {
            groups: std::collections::BTreeMap::from([(
                "refunds".into(),
                golem_core::types::ToolGroup {
                    about: "Refunds".into(),
                    tools: std::collections::BTreeMap::from([(read, "Read".into())]),
                    search: false,
                },
            )]),
            loaded_limit: 10,
            idle_runs: 20,
            skill_tools: std::collections::BTreeMap::from([("refund-policy".into(), vec![read])]),
        };
        assert_eq!(
            ensure_search_routes(&policy, Some(&skills), &["read_thing".into()]),
            Err("skill-only tool read_thing has no loadable skill with the available tools".into()),
            "a narrowed holder must not retain a skill-only route after losing a required tool"
        );
        assert!(ensure_search_routes(
            &policy,
            Some(&skills),
            &["read_thing".into(), "lookup_account".into()]
        )
        .is_ok());
    }

    fn load_skill_call(tools: &Tools, skill: &str) -> CapabilityResult {
        let rt = tokio::runtime::Runtime::new().expect("runtime");
        let tool = tools
            .get(CapabilityId::LoadSkill)
            .expect("load_skill registered");
        rt.block_on(tool(load_call(skill)))
    }

    fn load_call(skill: &str) -> AsyncCall {
        let label = FlowLabel::new(Class::Operational, Trust::Trusted);
        AsyncCall {
            request: DispatchRequest {
                effect: EffectId::new(
                    SessionId::from_raw(1),
                    EpochId::INITIAL,
                    Seq::from_raw(1),
                    EffectPath::root(0),
                ),
                capability: CapabilityId::LoadSkill,
                args: serde_json::json!({"skill": skill}),
                initiator_is_model: true,
                nested: false,
                pc_label: label,
                arg_label: label,
                classification_ceiling: Class::Operational,
                mutating: false,
                block: BlockIndex::from_raw(0),
            },
            scope: TrustedScope::resolve(
                TenantId::from_raw(1),
                SubjectId::from_raw(1),
                SessionId::from_raw(1),
                Vec::new(),
                0,
            ),
            grant: None,
            progress: None,
            control: crate::tools::CallControl::default(),
        }
    }

    #[test]
    fn the_description_lists_offered_skills_whose_tools_are_held() {
        let mut tools = Tools::new();
        assert!(install(&mut tools, &offered(), &["lookup_account".to_string()]).unwrap());
        let spec = tools
            .specs()
            .iter()
            .find(|s| s.capability.as_str() == "load_skill")
            .unwrap();
        assert_eq!(
            spec.description,
            "Pull in a working method.\n\nSkills you can load, by id:\n\
             - escalation: When to hand a ticket to a person.\n\
             - refund-policy: The refund rules."
        );
    }

    #[test]
    fn a_skill_whose_tools_are_missing_is_neither_listed_nor_loadable() {
        let mut tools = Tools::new();
        install(&mut tools, &offered(), &[]).unwrap();
        let spec = tools
            .specs()
            .iter()
            .find(|s| s.capability.as_str() == "load_skill")
            .unwrap();
        assert!(!spec.description.contains("refund-policy"));

        let refund = load_skill_call(&tools, "refund-policy");
        assert_eq!(refund.outcome, Outcome::Failed);
        assert_eq!(
            refund.payload.as_text(),
            Some("no skill named refund-policy")
        );

        let escalation = load_skill_call(&tools, "escalation");
        assert_eq!(escalation.outcome, Outcome::Ok);
        assert_eq!(
            escalation.payload.as_text(),
            Some("skill escalation:\nesc body")
        );
    }

    #[test]
    fn an_unoffered_skill_cannot_be_loaded() {
        let mut tools = Tools::new();
        install(&mut tools, &offered(), &["lookup_account".to_string()]).unwrap();
        let unoffered = load_skill_call(&tools, "unoffered");
        assert_eq!(unoffered.outcome, Outcome::Failed);
        assert_eq!(
            unoffered.payload.as_text(),
            Some("no skill named unoffered")
        );
    }

    #[test]
    fn a_holder_with_nothing_visible_gets_no_load_skill() {
        let only_refunds = Skills {
            offer: Some(vec![ContextId::new("refund-policy")]),
            ..offered()
        };
        let mut tools = Tools::new();
        assert!(!install(&mut tools, &only_refunds, &[]).unwrap());
        assert!(tools.specs().is_empty());
        assert!(tools.registry().get(CapabilityId::LoadSkill).is_none());
    }

    #[test]
    fn loading_a_skill_leaves_the_holder_able_to_write() {
        let mut tools = Tools::new();
        install(&mut tools, &offered(), &[]).unwrap();
        let decl = tools.registry().get(CapabilityId::LoadSkill).unwrap();
        assert_eq!(decl.trust, Trust::Trusted);
    }
}
