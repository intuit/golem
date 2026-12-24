#![allow(clippy::unwrap_used, missing_docs)]

//! The "hidden unless revealed" agent the docs quote: every server grouped,
//! one searchable group, two skill-only groups.

use std::path::Path;

use golem_agent::Agent;

fn hidden() -> Agent {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/hidden");
    Agent::load(&dir, &["default", "fast"]).unwrap()
}

fn names<'a>(ids: impl IntoIterator<Item = &'a golem_core::types::CapabilityId>) -> Vec<&'a str> {
    ids.into_iter().map(|id| id.as_str()).collect()
}

#[test]
fn every_server_is_grouped_and_only_two_tools_stay_core() {
    let agent = hidden();
    let policy = agent.tool_search().unwrap();
    let core: Vec<&str> = agent
        .tools()
        .iter()
        .map(String::as_str)
        .filter(|tool| {
            !policy
                .groups
                .values()
                .any(|g| g.tools.keys().any(|t| t.as_str() == *tool))
        })
        .collect();
    assert_eq!(core, ["get_ticket", "post_reply"]);
}

#[test]
fn the_groups_resolve_as_documented() {
    let policy = hidden().tool_search().unwrap().clone();
    assert_eq!(
        policy.groups.keys().map(String::as_str).collect::<Vec<_>>(),
        ["analysis", "ledger", "portal"]
    );
    assert_eq!(
        names(policy.groups["portal"].tools.keys()),
        ["find_transaction", "list_bank_connections"],
        "post_pending_txns is named by ledger, so it leaves portal"
    );
    assert!(policy.groups["portal"].search);
    assert_eq!(
        names(policy.groups["ledger"].tools.keys()),
        ["post_pending_txns"]
    );
    assert!(!policy.groups["ledger"].search);
    assert_eq!(
        names(policy.groups["analysis"].tools.keys()),
        ["batch_query_data", "describe_data"]
    );
    assert!(!policy.groups["analysis"].search);
    assert_eq!(policy.loaded_limit, 10);
    assert_eq!(policy.idle_runs, 20);
}

#[test]
fn skills_load_the_skill_only_groups() {
    let policy = hidden().tool_search().unwrap().clone();
    assert_eq!(
        names(&policy.skill_tools["bookkeeping"]),
        ["post_pending_txns"]
    );
    assert_eq!(
        names(&policy.skill_tools["data-analysis"]),
        ["describe_data", "batch_query_data"]
    );
}

#[test]
fn a_skill_whose_tools_are_all_deferred_is_still_offered() {
    let agent = hidden();
    assert!(agent.skills().contains_key("bookkeeping"));
    assert!(
        agent
            .warnings()
            .iter()
            .all(|w| !w.contains("hidden from the session agent")),
        "{:?}",
        agent.warnings()
    );
}
