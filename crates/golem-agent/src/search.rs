//! Resolve `[hands.search]` into the policy the core pins.
//!
//! Server names stop here: the policy holds tool ids only, each in exactly
//! one group, with the description `mcp.toml` gives it.

use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet};

use golem_core::types::{CapabilityId, ToolGroup, ToolSearch};
use golem_mcp::bridge::Config;

use crate::error::{did_you_mean, LoadError};
use crate::files::SearchSection;
use crate::load::Skill;

/// The policy for one holder of tools, or `None` when it defers nothing or
/// its table is wrong. `held` is the holder's `[hands] tools` and `offered`
/// the skills it offers; problems are pushed to `errs` against `file`.
pub(crate) fn resolve(
    file: &str,
    section: Option<&SearchSection>,
    mcp: &Config,
    held: &[String],
    offered: &[&Skill],
    errs: &mut Vec<LoadError>,
) -> Option<ToolSearch> {
    let section = section.filter(|s| !s.groups.is_empty())?;
    let before = errs.len();
    let mut fail = |group: &str, message: String| {
        errs.push(LoadError {
            file: file.to_string(),
            message: format!("[hands.search.groups.{group}] {message}"),
        });
    };
    let held: BTreeSet<&str> = held.iter().map(String::as_str).collect();
    let (served, described) = served(mcp, &held);

    let mut named: BTreeMap<&str, &str> = BTreeMap::new();
    for (name, group) in &section.groups {
        for tool in &group.tools {
            if !held.contains(tool.as_str()) {
                fail(
                    name,
                    format!(
                        r#"tool "{tool}" is not in [hands] tools{}"#,
                        did_you_mean(tool, held.iter().copied())
                    ),
                );
                continue;
            }
            match named.entry(tool.as_str()) {
                Entry::Vacant(slot) => {
                    slot.insert(name.as_str());
                }
                Entry::Occupied(first) if *first.get() != name.as_str() => fail(
                    name,
                    format!(
                        r#"tool "{tool}" is already named by group "{}""#,
                        first.get()
                    ),
                ),
                Entry::Occupied(_) => {}
            }
        }
    }

    let mut listed: BTreeMap<&str, &str> = BTreeMap::new();
    let mut groups = BTreeMap::new();
    for (name, group) in &section.groups {
        let mut members: BTreeSet<&str> = group
            .tools
            .iter()
            .map(String::as_str)
            .filter(|tool| named.get(tool) == Some(&name.as_str()))
            .collect();
        for server in &group.servers {
            if !mcp.servers.contains_key(server) {
                fail(
                    name,
                    format!(
                        r#"server "{server}" is not declared in mcp.toml{}"#,
                        did_you_mean(server, mcp.servers.keys().map(String::as_str))
                    ),
                );
                continue;
            }
            match listed.entry(server.as_str()) {
                Entry::Vacant(slot) => {
                    slot.insert(name.as_str());
                }
                Entry::Occupied(first) if *first.get() != name.as_str() => {
                    fail(
                        name,
                        format!(
                            r#"server "{server}" is already listed by group "{}""#,
                            first.get()
                        ),
                    );
                    continue;
                }
                Entry::Occupied(_) => continue,
            }
            let Some(tools) = served.get(server.as_str()) else {
                fail(
                    name,
                    format!(r#"server "{server}" has no tool in [hands] tools"#),
                );
                continue;
            };
            members.extend(
                tools
                    .iter()
                    .copied()
                    .filter(|tool| !named.contains_key(tool)),
            );
        }
        if group.about.trim().is_empty() {
            fail(name, "needs an about line".to_string());
        }
        if group.tools.is_empty() && group.servers.is_empty() {
            fail(name, "has no tools".to_string());
        }
        if members.is_empty() {
            continue;
        }
        let mut tools = BTreeMap::new();
        for tool in members {
            match CapabilityId::new(tool) {
                Ok(id) => {
                    tools.insert(
                        id,
                        described.get(tool).copied().unwrap_or_default().to_string(),
                    );
                }
                Err(_) => fail(
                    name,
                    format!(r#"tool "{tool}" is not a valid capability name"#),
                ),
            }
        }
        groups.insert(
            name.clone(),
            ToolGroup {
                about: group.about.clone(),
                tools,
                search: group.search,
            },
        );
    }

    let deferred: BTreeSet<CapabilityId> = groups
        .values()
        .flat_map(|g| g.tools.keys().copied())
        .collect();
    let mut skill_tools = BTreeMap::new();
    for skill in offered {
        let tools: Vec<CapabilityId> = skill
            .requires
            .iter()
            .filter_map(|r| CapabilityId::new(r).ok())
            .filter(|id| deferred.contains(id))
            .collect();
        if !tools.is_empty() {
            skill_tools.insert(skill.id.clone(), tools);
        }
    }
    for (name, group) in groups.iter().filter(|(_, g)| !g.search) {
        for tool in group.tools.keys() {
            if !skill_tools.values().any(|tools| tools.contains(tool)) {
                fail(
                    name,
                    format!(r#"tool "{tool}" is skill-only but no offered skill requires it"#),
                );
            }
        }
    }

    if errs.len() > before {
        return None;
    }
    Some(ToolSearch {
        groups,
        loaded_limit: section.loaded_limit,
        idle_runs: section.idle_runs,
        skill_tools,
    })
}

/// The held tools each server serves, by server, and each held tool's
/// description, by its exposed name.
fn served<'a>(
    mcp: &'a Config,
    held: &BTreeSet<&str>,
) -> (BTreeMap<&'a str, Vec<&'a str>>, BTreeMap<&'a str, &'a str>) {
    let mut served: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    let mut described = BTreeMap::new();
    for (server, config) in &mcp.servers {
        for (key, tool) in &config.tools {
            let name = tool.exposed_name(key);
            if held.contains(name) {
                served.entry(server.as_str()).or_default().push(name);
                described.insert(name, tool.description.as_str());
            }
        }
    }
    (served, described)
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)]

    use super::*;
    use crate::files::SearchGroup;

    fn mcp() -> Config {
        toml::from_str(
            r#"
[servers.support]
url = "http://support"
auth = "none"
[servers.support.tools.get_ticket]
description = "Read a support ticket."
[servers.support.tools.post_reply]
description = "Reply on a support ticket."

[servers.portal]
url = "http://portal"
auth = "none"
[servers.portal.tools.find_transaction]
description = "Find a transaction by amount, date or payee."
[servers.portal.tools.list_bank_connections]
description = "List the bank connections on the company."
[servers.portal.tools.post_pending_txns]
description = "Post pending transactions to the ledger."

[servers.analysis]
url = "http://analysis"
auth = "none"
[servers.analysis.tools.describe_data]
description = "Describe the columns of a data reference."
[servers.analysis.tools.batch_query_data]
description = "Run SQL over data references."
"#,
        )
        .unwrap()
    }

    fn held() -> Vec<String> {
        [
            "get_ticket",
            "post_reply",
            "find_transaction",
            "list_bank_connections",
            "post_pending_txns",
            "describe_data",
            "batch_query_data",
        ]
        .map(String::from)
        .to_vec()
    }

    fn skill(id: &str, requires: &[&str]) -> Skill {
        Skill {
            id: id.to_string(),
            name: id.to_string(),
            description: String::new(),
            requires: requires.iter().map(|r| r.to_string()).collect(),
            body: String::new(),
        }
    }

    fn group(about: &str, servers: &[&str], tools: &[&str], search: bool) -> SearchGroup {
        SearchGroup {
            about: about.to_string(),
            servers: servers.iter().map(|s| s.to_string()).collect(),
            tools: tools.iter().map(|t| t.to_string()).collect(),
            search,
        }
    }

    fn section(groups: Vec<(&str, SearchGroup)>) -> SearchSection {
        SearchSection {
            loaded_limit: 10,
            idle_runs: 20,
            groups: groups
                .into_iter()
                .map(|(name, g)| (name.to_string(), g))
                .collect(),
        }
    }

    fn run(section: &SearchSection, offered: &[&Skill]) -> (Option<ToolSearch>, Vec<String>) {
        let mut errs = Vec::new();
        let policy = resolve(
            "agent.toml",
            Some(section),
            &mcp(),
            &held(),
            offered,
            &mut errs,
        );
        (policy, errs.into_iter().map(|e| e.to_string()).collect())
    }

    fn members(policy: &ToolSearch, group: &str) -> Vec<String> {
        policy.groups[group]
            .tools
            .keys()
            .map(|t| t.as_str().to_string())
            .collect()
    }

    #[test]
    fn no_table_or_no_groups_defers_nothing() {
        let mut errs = Vec::new();
        assert!(resolve("agent.toml", None, &mcp(), &held(), &[], &mut errs).is_none());
        assert!(run(&section(vec![]), &[]).0.is_none());
        assert!(errs.is_empty());
    }

    #[test]
    fn a_server_brings_exactly_its_held_tools_with_their_descriptions() {
        let mut held = held();
        held.retain(|t| t != "list_bank_connections");
        let mut errs = Vec::new();
        let policy = resolve(
            "agent.toml",
            Some(&section(vec![(
                "portal",
                group("Portal", &["portal"], &[], true),
            )])),
            &mcp(),
            &held,
            &[],
            &mut errs,
        )
        .unwrap();
        assert!(errs.is_empty(), "{errs:?}");
        assert_eq!(
            members(&policy, "portal"),
            ["find_transaction", "post_pending_txns"]
        );
        assert_eq!(
            policy.groups["portal"].tools[&CapabilityId::new("find_transaction").unwrap()],
            "Find a transaction by amount, date or payee."
        );
        assert_eq!(policy.loaded_limit, 10);
        assert_eq!(policy.idle_runs, 20);
    }

    #[test]
    fn naming_a_tool_takes_it_out_of_the_group_that_has_its_server() {
        let (policy, errs) = run(
            &section(vec![
                ("portal", group("Portal", &["portal"], &[], true)),
                (
                    "ledger",
                    group("Ledger", &[], &["post_pending_txns"], false),
                ),
            ]),
            &[&skill("bookkeeping", &["post_pending_txns"])],
        );
        assert!(errs.is_empty(), "{errs:?}");
        let policy = policy.unwrap();
        assert_eq!(
            members(&policy, "portal"),
            ["find_transaction", "list_bank_connections"]
        );
        assert_eq!(members(&policy, "ledger"), ["post_pending_txns"]);
        assert!(!policy.groups["ledger"].search);
    }

    #[test]
    fn omits_server_group_when_all_its_tools_are_named_elsewhere() {
        let held = vec!["post_pending_txns".to_string()];
        let mut errs = Vec::new();
        let policy = resolve(
            "agent.toml",
            Some(&section(vec![
                ("portal", group("Portal", &["portal"], &[], true)),
                ("ledger", group("Ledger", &[], &["post_pending_txns"], true)),
            ])),
            &mcp(),
            &held,
            &[],
            &mut errs,
        )
        .unwrap();
        assert!(errs.is_empty(), "{errs:?}");
        assert!(!policy.groups.contains_key("portal"));
        assert_eq!(members(&policy, "ledger"), ["post_pending_txns"]);
    }

    #[test]
    fn skill_tools_keep_only_grouped_requires_in_order() {
        let (policy, errs) = run(
            &section(vec![("analysis", group("SQL", &["analysis"], &[], true))]),
            &[
                &skill(
                    "data-analysis",
                    &["describe_data", "get_ticket", "batch_query_data"],
                ),
                &skill("triage", &["get_ticket"]),
            ],
        );
        assert!(errs.is_empty(), "{errs:?}");
        let policy = policy.unwrap();
        let tools: Vec<&str> = policy.skill_tools["data-analysis"]
            .iter()
            .map(|t| t.as_str())
            .collect();
        assert_eq!(tools, ["describe_data", "batch_query_data"]);
        assert!(
            !policy.skill_tools.contains_key("triage"),
            "core tools only"
        );
    }

    #[test]
    fn every_reference_is_checked() {
        let (policy, errs) = run(
            &section(vec![
                ("a", group("A", &["portl"], &["find_transactions"], true)),
                ("b", group("", &[], &[], true)),
            ]),
            &[],
        );
        assert!(policy.is_none());
        assert_eq!(
            errs,
            [
                r#"agent.toml: [hands.search.groups.a] tool "find_transactions" is not in [hands] tools; did you mean find_transaction?"#,
                r#"agent.toml: [hands.search.groups.a] server "portl" is not declared in mcp.toml; did you mean portal?"#,
                r#"agent.toml: [hands.search.groups.b] needs an about line"#,
                r#"agent.toml: [hands.search.groups.b] has no tools"#,
            ]
        );
    }

    #[test]
    fn a_server_with_nothing_held_is_refused() {
        let mut held = held();
        held.retain(|t| t != "describe_data" && t != "batch_query_data");
        let mut errs = Vec::new();
        let policy = resolve(
            "agent.toml",
            Some(&section(vec![(
                "analysis",
                group("SQL", &["analysis"], &[], true),
            )])),
            &mcp(),
            &held,
            &[],
            &mut errs,
        );
        assert!(policy.is_none());
        assert_eq!(
            errs[0].to_string(),
            r#"agent.toml: [hands.search.groups.analysis] server "analysis" has no tool in [hands] tools"#
        );
    }

    #[test]
    fn a_tool_or_a_server_belongs_to_one_group() {
        let (policy, errs) = run(
            &section(vec![
                ("a", group("A", &["portal"], &["get_ticket"], true)),
                ("b", group("B", &["portal"], &["get_ticket"], true)),
            ]),
            &[],
        );
        assert!(policy.is_none());
        assert_eq!(
            errs,
            [
                r#"agent.toml: [hands.search.groups.b] tool "get_ticket" is already named by group "a""#,
                r#"agent.toml: [hands.search.groups.b] server "portal" is already listed by group "a""#,
            ]
        );
    }

    #[test]
    fn a_group_may_repeat_its_own_tool_or_server() {
        let (policy, errs) = run(
            &section(vec![(
                "portal",
                group(
                    "Portal",
                    &["portal", "portal"],
                    &["get_ticket", "get_ticket"],
                    true,
                ),
            )]),
            &[],
        );
        assert_eq!(errs, Vec::<String>::new());
        assert!(policy.is_some());
    }

    #[test]
    fn a_skill_only_tool_no_offered_skill_requires_is_refused() {
        let (policy, errs) = run(
            &section(vec![(
                "ledger",
                group("Ledger", &[], &["post_pending_txns"], false),
            )]),
            &[&skill("triage", &["get_ticket"])],
        );
        assert!(policy.is_none());
        assert_eq!(
            errs,
            [
                r#"agent.toml: [hands.search.groups.ledger] tool "post_pending_txns" is skill-only but no offered skill requires it"#
            ]
        );
    }

    #[test]
    fn a_searchable_tool_needs_no_skill() {
        let (policy, errs) = run(
            &section(vec![(
                "ledger",
                group("Ledger", &[], &["post_pending_txns"], true),
            )]),
            &[],
        );
        assert!(errs.is_empty(), "{errs:?}");
        assert!(policy.unwrap().skill_tools.is_empty());
    }
}
