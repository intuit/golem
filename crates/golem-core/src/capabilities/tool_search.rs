//! Finding deferred tools: keyword search, the group catalogue, and what a
//! result loads.
//!
//! Pure functions of a [`ToolSearch`] policy and a call's arguments. The
//! handler that answers the model ([`run`]) and the driver that journals a
//! result's `loads` ([`loads_for`]) both call [`search`], so the tools the
//! model is told it got and the tools the fold loads cannot disagree.
//!
//! A handler sees no session state, so a tool that is already loaded can be
//! found again; loading it again only refreshes when it was last used.

use std::collections::BTreeSet;

use serde_json::Value;

use crate::model::ToolSpec;
use crate::types::*;

use super::skills;
use super::workspace::fail;

/// The argument holding the keywords.
pub const QUERY: &str = "query";
/// The argument naming one group.
pub const GROUP: &str = "group";
/// The most tools one query returns.
pub const MAX_HITS: usize = 5;
/// The most tools listing one group returns.
pub const MAX_LISTED: usize = 20;

/// One tool a search found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hit<'a> {
    /// The tool.
    pub tool: CapabilityId,
    /// The group it is in.
    pub group: &'a str,
    /// Its description, as the model is offered it.
    pub description: &'a str,
}

/// What a search found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Found<'a> {
    /// The tools, best first.
    pub hits: Vec<Hit<'a>>,
    /// How many more a capped group listing left out.
    pub more: usize,
}

/// Why a search could not run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Miss {
    /// Neither a query nor a group.
    NoArguments,
    /// The named group does not exist.
    UnknownGroup(String),
    /// The named group is skill-only.
    SkillOnly {
        /// The group.
        group: String,
        /// The skills that load any of its tools, in id order.
        skills: Vec<String>,
    },
}

/// Lowercased runs of letters and digits. Underscores split, so a tool name
/// is its words.
pub(crate) fn words(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(str::to_lowercase)
        .collect()
}

/// Equal, or one a prefix of the other with the shorter at least four
/// characters, so "connection" finds "connections" and "con" finds nothing.
fn same_word(a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    let (short, long) = if a.chars().count() <= b.chars().count() {
        (a, b)
    } else {
        (b, a)
    };
    short.chars().count() >= 4 && long.starts_with(short)
}

/// How many of `wanted` appear among `text`'s words.
fn matched(wanted: &BTreeSet<String>, text: &str) -> u32 {
    let tokens = words(text);
    let n = wanted
        .iter()
        .filter(|w| tokens.iter().any(|t| same_word(w, t)))
        .count();
    u32::try_from(n).unwrap_or(u32::MAX)
}

fn present(value: Option<&str>) -> Option<&str> {
    value.map(str::trim).filter(|v| !v.is_empty())
}

/// Search `policy`'s searchable groups.
///
/// A tool scores 3 per query word in its name, 2 per query word in its
/// group's name, and 1 per query word in its description; the top
/// [`MAX_HITS`] above zero come back, ties by id. `group` restricts the
/// search to one group; `group` with no query lists it, capped at
/// [`MAX_LISTED`].
///
/// # Errors
///
/// [`Miss`] when there is nothing to search with, or `group` names no group
/// or a skill-only one.
pub fn search<'a>(
    policy: &'a ToolSearch,
    query: Option<&str>,
    group: Option<&str>,
) -> Result<Found<'a>, Miss> {
    let query = present(query);
    let scope: Vec<(&'a str, &'a ToolGroup)> = match present(group) {
        Some(name) => {
            let (key, found) = policy
                .groups
                .get_key_value(name)
                .ok_or_else(|| Miss::UnknownGroup(name.to_string()))?;
            if !found.search {
                let skills: BTreeSet<String> = found
                    .tools
                    .keys()
                    .flat_map(|tool| policy.skills_loading(*tool))
                    .map(str::to_string)
                    .collect();
                return Err(Miss::SkillOnly {
                    group: key.clone(),
                    skills: skills.into_iter().collect(),
                });
            }
            vec![(key.as_str(), found)]
        }
        None => policy
            .groups
            .iter()
            .filter(|(_, g)| g.search)
            .map(|(name, g)| (name.as_str(), g))
            .collect(),
    };
    let Some(query) = query else {
        return match (present(group), scope.first()) {
            (Some(_), Some((name, listed))) => {
                let all: Vec<Hit<'a>> = listed
                    .tools
                    .iter()
                    .map(|(tool, description)| Hit {
                        tool: *tool,
                        group: name,
                        description,
                    })
                    .collect();
                let more = all.len().saturating_sub(MAX_LISTED);
                Ok(Found {
                    hits: all.into_iter().take(MAX_LISTED).collect(),
                    more,
                })
            }
            _ => Err(Miss::NoArguments),
        };
    };
    let wanted: BTreeSet<String> = words(query).into_iter().collect();
    let mut scored: Vec<(u32, Hit<'a>)> = Vec::new();
    for (name, g) in scope {
        let group_score = 2 * matched(&wanted, name);
        for (tool, description) in &g.tools {
            let score =
                3 * matched(&wanted, tool.as_str()) + group_score + matched(&wanted, description);
            if score > 0 {
                scored.push((
                    score,
                    Hit {
                        tool: *tool,
                        group: name,
                        description,
                    },
                ));
            }
        }
    }
    scored.sort_by(|(a, x), (b, y)| b.cmp(a).then(x.tool.cmp(&y.tool)));
    Ok(Found {
        hits: scored
            .into_iter()
            .take(MAX_HITS)
            .map(|(_, hit)| hit)
            .collect(),
        more: 0,
    })
}

fn arg<'v>(args: &'v Value, name: &str) -> Option<&'v str> {
    args.get(name).and_then(Value::as_str)
}

fn quoted_or(names: &[String]) -> String {
    names
        .iter()
        .map(|name| format!("\"{name}\""))
        .collect::<Vec<_>>()
        .join(" or ")
}

fn groups_line(policy: &ToolSearch) -> String {
    let listed: Vec<String> = policy
        .groups
        .iter()
        .filter(|(_, g)| g.search)
        .map(|(name, g)| format!("{name} — {}", g.about))
        .collect();
    if listed.is_empty() {
        "There are no searchable groups.".to_string()
    } else {
        format!("Groups: {}", listed.join("; "))
    }
}

fn answer(effect: &EffectId, text: &str) -> CapabilityResult {
    CapabilityResult {
        effect: effect.clone(),
        capability: CapabilityId::SearchTools,
        outcome: Outcome::Ok,
        payload: Payload::inline_text(text, Class::Operational),
        classification: Class::Operational,
        trust: Trust::Trusted,
        subtree: None,
        block: BlockIndex::from_raw(0),
    }
}

/// Answer one `search_tools` call.
///
/// `block` is left at zero; the composer puts the caller's back, as for
/// [`skills::load`].
pub fn run(policy: &ToolSearch, args: &Value, effect: &EffectId) -> CapabilityResult {
    let query = arg(args, QUERY);
    match search(policy, query, arg(args, GROUP)) {
        Ok(found) if found.hits.is_empty() => answer(
            effect,
            &format!(
                "No tools matched \"{}\". {}",
                query.unwrap_or("").trim(),
                groups_line(policy)
            ),
        ),
        Ok(found) => {
            let n = found.hits.len();
            let mut lines = vec![format!(
                "Loaded {n} tool{}; you can call them from your next step:",
                if n == 1 { "" } else { "s" }
            )];
            lines.extend(
                found
                    .hits
                    .iter()
                    .map(|hit| format!("- {} ({}): {}", hit.tool, hit.group, hit.description)),
            );
            if found.more > 0 {
                lines.push(format!(
                    "{} more in this group; search it with a query to narrow it.",
                    found.more
                ));
            }
            answer(effect, &lines.join("\n"))
        }
        Err(Miss::NoArguments) => fail(
            effect,
            CapabilityId::SearchTools,
            &format!(
                "search_tools needs a query, a group, or both. {}",
                groups_line(policy)
            ),
        ),
        Err(Miss::UnknownGroup(name)) => fail(
            effect,
            CapabilityId::SearchTools,
            &format!("no group named \"{name}\". {}", groups_line(policy)),
        ),
        Err(Miss::SkillOnly { group, skills }) if skills.is_empty() => fail(
            effect,
            CapabilityId::SearchTools,
            &format!(
                "group \"{group}\" is loaded by skills, not search, and no skill you were \
                 offered loads it"
            ),
        ),
        Err(Miss::SkillOnly { group, skills }) => fail(
            effect,
            CapabilityId::SearchTools,
            &format!(
                "group \"{group}\" is loaded by skills, not search: load_skill {}",
                quoted_or(&skills)
            ),
        ),
    }
}

/// The deferred tools a result loads, for the driver to journal as `loads`.
///
/// A successful `search_tools` call loads what [`search`] returns for the
/// same arguments; a successful `load_skill` call loads the skill's deferred
/// `requires`. Nothing else loads anything.
#[must_use]
pub fn loads_for(
    policy: &ToolSearch,
    capability: CapabilityId,
    args: &Value,
    outcome: Outcome,
) -> Vec<CapabilityId> {
    if outcome != Outcome::Ok {
        return Vec::new();
    }
    if capability == CapabilityId::SearchTools {
        return search(policy, arg(args, QUERY), arg(args, GROUP))
            .map(|found| found.hits.iter().map(|hit| hit.tool).collect())
            .unwrap_or_default();
    }
    if capability == CapabilityId::LoadSkill {
        return present(arg(args, skills::ARG))
            .and_then(|skill| policy.skill_tools.get(skill))
            .map(|tools| {
                tools
                    .iter()
                    .copied()
                    .filter(|tool| policy.is_deferred(*tool))
                    .collect()
            })
            .unwrap_or_default();
    }
    Vec::new()
}

/// The group catalogue for the system prompt, or `None` when no group is
/// searchable. Stable for a policy, so it stays in the cached prefix.
#[must_use]
pub fn catalogue(policy: &ToolSearch) -> Option<String> {
    let lines: Vec<String> = policy
        .groups
        .iter()
        .filter(|(_, g)| g.search)
        .map(|(name, g)| {
            let n = g.tools.len();
            format!(
                "- {name}: {} ({n} tool{})",
                g.about,
                if n == 1 { "" } else { "s" }
            )
        })
        .collect();
    if lines.is_empty() {
        return None;
    }
    Some(format!(
        "Some tools are not loaded until you ask for them. Call search_tools with a query, or \
         with a group to list it:\n{}",
        lines.join("\n")
    ))
}

/// What the model is told about `search_tools`.
#[must_use]
pub fn spec() -> ToolSpec {
    ToolSpec {
        capability: CapabilityId::SearchTools,
        description: "Find and load tools that are not loaded yet. Pass a query of keywords for \
                      what you need to do, a group from the catalogue to list it, or both. \
                      Found tools become callable from your next step."
            .to_string(),
        parameters: serde_json::json!({
            "type": "object",
            "properties": {
                QUERY: { "type": "string", "description": "Keywords for what you need to do." },
                GROUP: { "type": "string", "description": "One group from the catalogue, to search or list only it." }
            },
            "additionalProperties": false
        }),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::capabilities::{pack_context, Registry};
    use crate::types::tool_search::sample;

    fn effect() -> EffectId {
        EffectId::new(
            SessionId::from_raw(1),
            EpochId::INITIAL,
            Seq::from_raw(1),
            EffectPath::root(0),
        )
    }

    fn text(r: &CapabilityResult) -> String {
        match &r.payload {
            Payload::Inline { bytes, .. } => String::from_utf8_lossy(bytes).into_owned(),
            other => panic!("expected inline text, got {other:?}"),
        }
    }

    fn found(query: Option<&str>, group: Option<&str>) -> Vec<String> {
        let policy = sample();
        search(&policy, query, group)
            .unwrap()
            .hits
            .iter()
            .map(|h| h.tool.as_str().to_string())
            .collect()
    }

    /// `bi_plan` scores name 3 + group 2 + description 1; `bi_sync` name 3;
    /// `run_report` group 2 + description 1, tied with `bi_sync` and after it
    /// by id; `run_kpi` group 2; `export_ledger` description 1.
    #[test]
    fn a_name_match_outranks_a_group_match_which_outranks_a_description_match() {
        let mut policy = sample();
        let portal = policy.groups.get_mut("portal").unwrap();
        portal.tools.insert(
            CapabilityId::from_static("export_ledger"),
            "Export a bi summary as CSV.".into(),
        );
        portal.tools.insert(
            CapabilityId::from_static("bi_sync"),
            "Copy portal data to the warehouse.".into(),
        );
        let hits: Vec<String> = search(&policy, Some("bi"), None)
            .unwrap()
            .hits
            .iter()
            .map(|h| h.tool.as_str().to_string())
            .collect();
        assert_eq!(
            hits,
            vec![
                "bi_plan",
                "bi_sync",
                "run_report",
                "run_kpi",
                "export_ledger"
            ]
        );
    }

    #[test]
    fn words_match_whole_or_by_a_shared_stem_of_four_letters() {
        assert_eq!(
            found(Some("bank connection"), None),
            vec!["list_bank_connections"]
        );
        assert!(
            found(Some("con"), None).is_empty(),
            "three letters is too short a stem"
        );
    }

    #[test]
    fn at_most_five_tools_come_back_in_score_then_id_order() {
        let mut policy = sample();
        let bi = policy.groups.get_mut("bi").unwrap();
        for name in ["report_a", "report_b", "report_c", "report_d", "report_e"] {
            bi.tools
                .insert(CapabilityId::new(name).unwrap(), "A report.".into());
        }
        let hits: Vec<_> = search(&policy, Some("report"), None)
            .unwrap()
            .hits
            .iter()
            .map(|h| h.tool.as_str().to_string())
            .collect();
        assert_eq!(hits.len(), MAX_HITS);
        assert_eq!(hits[0], "report_a");
    }

    #[test]
    fn a_group_alone_lists_it_capped_at_twenty() {
        let mut policy = sample();
        let bi = policy.groups.get_mut("bi").unwrap();
        for n in 0..25 {
            bi.tools.insert(
                CapabilityId::new(&format!("extra_{n:02}")).unwrap(),
                "x".into(),
            );
        }
        let listed = search(&policy, None, Some("bi")).unwrap();
        assert_eq!(listed.hits.len(), MAX_LISTED);
        assert_eq!(listed.more, 28 - MAX_LISTED);
    }

    #[test]
    fn skill_only_tools_are_never_found_even_by_exact_name() {
        assert!(found(Some("post_pending_txns"), None).is_empty());
        assert!(found(Some("post pending txns"), None).is_empty());
    }

    #[test]
    fn naming_a_skill_only_group_says_which_skills_load_it() {
        let policy = sample();
        assert_eq!(
            search(&policy, Some("post"), Some("ledger")).err(),
            Some(Miss::SkillOnly {
                group: "ledger".into(),
                skills: vec!["bookkeeping".into()]
            })
        );
    }

    #[test]
    fn neither_argument_and_an_unknown_group_are_misses() {
        let policy = sample();
        assert_eq!(search(&policy, None, None).err(), Some(Miss::NoArguments));
        assert_eq!(
            search(&policy, Some("  "), Some(" ")).err(),
            Some(Miss::NoArguments)
        );
        assert_eq!(
            search(&policy, Some("kpi"), Some("nope")).err(),
            Some(Miss::UnknownGroup("nope".into()))
        );
    }

    #[test]
    fn the_same_search_gives_the_same_answer() {
        let policy = sample();
        let once = search(&policy, Some("date range"), None).unwrap().hits;
        let again = search(&policy, Some("date range"), None).unwrap().hits;
        assert_eq!(once, again);
    }

    #[test]
    fn a_hit_is_loaded_and_the_text_says_when_it_can_be_called() {
        let r = run(&sample(), &serde_json::json!({ QUERY: "kpi" }), &effect());
        assert_eq!(r.outcome, Outcome::Ok);
        let out = text(&r);
        assert!(
            out.starts_with("Loaded 1 tool; you can call them from your next step:"),
            "{out}"
        );
        assert!(
            out.contains("- run_kpi (bi): Compute one KPI over a date range."),
            "{out}"
        );
    }

    #[test]
    fn no_match_succeeds_and_lists_the_searchable_groups() {
        let r = run(
            &sample(),
            &serde_json::json!({ QUERY: "churn forecast" }),
            &effect(),
        );
        assert_eq!(r.outcome, Outcome::Ok);
        assert_eq!(
            text(&r),
            "No tools matched \"churn forecast\". Groups: bi — Reports, KPIs and plans from the \
             BI warehouse; portal — Find transactions and bank connections in the portal"
        );
    }

    #[test]
    fn bad_arguments_fail_with_the_groups() {
        for args in [
            serde_json::json!({}),
            serde_json::json!({ QUERY: 7 }),
            serde_json::json!({ GROUP: "nope" }),
        ] {
            let r = run(&sample(), &args, &effect());
            assert_eq!(r.outcome, Outcome::Failed, "{args}");
            assert!(text(&r).contains("Groups: bi"), "{}", text(&r));
        }
        let r = run(
            &sample(),
            &serde_json::json!({ GROUP: "ledger" }),
            &effect(),
        );
        assert_eq!(r.outcome, Outcome::Failed);
        assert_eq!(
            text(&r),
            "group \"ledger\" is loaded by skills, not search: load_skill \"bookkeeping\""
        );
    }

    #[test]
    fn loads_follow_the_search_and_the_skill() {
        let policy = sample();
        assert_eq!(
            loads_for(
                &policy,
                CapabilityId::SearchTools,
                &serde_json::json!({ QUERY: "kpi" }),
                Outcome::Ok
            ),
            vec![CapabilityId::from_static("run_kpi")]
        );
        assert_eq!(
            loads_for(
                &policy,
                CapabilityId::LoadSkill,
                &serde_json::json!({ skills::ARG: "reporting" }),
                Outcome::Ok
            ),
            vec![
                CapabilityId::from_static("run_report"),
                CapabilityId::from_static("run_kpi")
            ]
        );
        assert!(loads_for(
            &policy,
            CapabilityId::LoadSkill,
            &serde_json::json!({ skills::ARG: "reporting" }),
            Outcome::Failed
        )
        .is_empty());
        assert!(loads_for(
            &policy,
            CapabilityId::ReadFiles,
            &serde_json::json!({ QUERY: "kpi" }),
            Outcome::Ok
        )
        .is_empty());
    }

    #[test]
    fn the_catalogue_lists_searchable_groups_only() {
        assert_eq!(
            catalogue(&sample()).unwrap(),
            "Some tools are not loaded until you ask for them. Call search_tools with a query, \
             or with a group to list it:\n\
             - bi: Reports, KPIs and plans from the BI warehouse (3 tools)\n\
             - portal: Find transactions and bank connections in the portal (2 tools)"
        );
        let mut skill_only = sample();
        for group in skill_only.groups.values_mut() {
            group.search = false;
        }
        assert_eq!(catalogue(&skill_only), None);
    }

    #[test]
    fn the_declaration_is_trusted_and_reads_rather_than_writes() {
        let mut r = Registry::new();
        r.register(pack_context::search_tools()).unwrap();
        let decl = r.get(CapabilityId::SearchTools).unwrap();
        assert_eq!(decl.trust, Trust::Trusted);
        assert_eq!(decl.classification, Class::Operational);
        assert!(!decl.mutating);
        assert!(Registry::builtin().get(CapabilityId::SearchTools).is_some());
    }

    #[test]
    fn the_spec_names_the_capability_and_its_two_arguments() {
        let spec = spec();
        assert_eq!(spec.capability, CapabilityId::SearchTools);
        let props = &spec.parameters["properties"];
        assert!(props[QUERY].is_object() && props[GROUP].is_object());
    }
}
