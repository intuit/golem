//! Which tools an agent keeps out of the model's tool list until something
//! loads them.
//!
//! Plain data, pinned with the agent bundle. `golem-agent` resolves an
//! author's `[hands.search]` table into this: server names are gone by the
//! time it gets here, and every deferred tool is in exactly one group.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::types::capability::CapabilityId;

/// An agent's tool search policy.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToolSearch {
    /// Deferred tools, by group name.
    pub groups: BTreeMap<String, ToolGroup>,
    /// Cleanup only runs while more than this many tools are loaded.
    pub loaded_limit: u32,
    /// Cleanup drops a tool once this many runs have opened since its last use.
    pub idle_runs: u32,
    /// The deferred tools loading each skill also loads, by skill id.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub skill_tools: BTreeMap<String, Vec<CapabilityId>>,
}

/// One group of deferred tools.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToolGroup {
    /// One line on what the group is for, shown in the group catalogue.
    pub about: String,
    /// Member tools, each with the description the model is offered it with.
    pub tools: BTreeMap<CapabilityId, String>,
    /// Whether `search_tools` may find this group. `false` is skill-only:
    /// only a skill that requires a tool loads it.
    pub search: bool,
}

impl ToolSearch {
    /// `loaded_limit` when the author sets none.
    pub const DEFAULT_LOADED_LIMIT: u32 = 10;
    /// `idle_runs` when the author sets none.
    pub const DEFAULT_IDLE_RUNS: u32 = 20;

    /// A policy over `groups` with the default cleanup settings and no skills.
    #[must_use]
    pub fn new(groups: BTreeMap<String, ToolGroup>) -> Self {
        Self {
            groups,
            loaded_limit: Self::DEFAULT_LOADED_LIMIT,
            idle_runs: Self::DEFAULT_IDLE_RUNS,
            skill_tools: BTreeMap::new(),
        }
    }

    /// The group holding `tool`, by name, when `tool` is deferred.
    #[must_use]
    pub fn group_of(&self, tool: CapabilityId) -> Option<(&str, &ToolGroup)> {
        self.groups
            .iter()
            .find(|(_, group)| group.tools.contains_key(&tool))
            .map(|(name, group)| (name.as_str(), group))
    }

    /// Whether `tool` is in a group. A tool in none is core: always visible.
    #[must_use]
    pub fn is_deferred(&self, tool: CapabilityId) -> bool {
        self.group_of(tool).is_some()
    }

    /// Whether any group is searchable, which is when `search_tools` is offered.
    #[must_use]
    pub fn any_searchable(&self) -> bool {
        self.groups.values().any(|group| group.search)
    }

    /// The skills whose loading loads `tool`, in skill id order.
    #[must_use]
    pub fn skills_loading(&self, tool: CapabilityId) -> Vec<&str> {
        self.skill_tools
            .iter()
            .filter(|(_, tools)| tools.contains(&tool))
            .map(|(skill, _)| skill.as_str())
            .collect()
    }

    /// This policy over only the tools in `keep`.
    ///
    /// A member outside `keep` leaves its group, a group left with no
    /// members goes, and each skill keeps only its tools still in `keep`.
    /// `None` when no group is left, which defers nothing.
    #[must_use]
    pub fn narrowed(&self, keep: &BTreeSet<CapabilityId>) -> Option<Self> {
        let groups: BTreeMap<String, ToolGroup> = self
            .groups
            .iter()
            .filter_map(|(name, group)| {
                let tools: BTreeMap<CapabilityId, String> = group
                    .tools
                    .iter()
                    .filter(|(tool, _)| keep.contains(tool))
                    .map(|(tool, description)| (*tool, description.clone()))
                    .collect();
                (!tools.is_empty()).then(|| {
                    (
                        name.clone(),
                        ToolGroup {
                            about: group.about.clone(),
                            tools,
                            search: group.search,
                        },
                    )
                })
            })
            .collect();
        if groups.is_empty() {
            return None;
        }
        let skill_tools = self
            .skill_tools
            .iter()
            .filter_map(|(skill, tools)| {
                let kept: Vec<CapabilityId> =
                    tools.iter().copied().filter(|t| keep.contains(t)).collect();
                (!kept.is_empty()).then(|| (skill.clone(), kept))
            })
            .collect();
        Some(Self {
            groups,
            loaded_limit: self.loaded_limit,
            idle_runs: self.idle_runs,
            skill_tools,
        })
    }
}

/// The policy the tool search tests share: two searchable groups, one
/// skill-only group, and two skills.
#[cfg(test)]
pub(crate) fn sample() -> ToolSearch {
    fn group(about: &str, search: bool, tools: &[(&'static str, &str)]) -> ToolGroup {
        ToolGroup {
            about: about.to_string(),
            tools: tools
                .iter()
                .map(|&(name, description)| {
                    (CapabilityId::from_static(name), description.to_string())
                })
                .collect(),
            search,
        }
    }
    let mut policy = ToolSearch::new(BTreeMap::from([
        (
            "bi".to_string(),
            group(
                "Reports, KPIs and plans from the BI warehouse",
                true,
                &[
                    ("bi_plan", "Plan a BI query before running it."),
                    ("run_report", "Run a saved BI report for a date range."),
                    ("run_kpi", "Compute one KPI over a date range."),
                ],
            ),
        ),
        (
            "portal".to_string(),
            group(
                "Find transactions and bank connections in the portal",
                true,
                &[
                    (
                        "find_transaction",
                        "Find a transaction by amount, date or payee.",
                    ),
                    (
                        "list_bank_connections",
                        "List the bank connections on the company.",
                    ),
                ],
            ),
        ),
        (
            "ledger".to_string(),
            group(
                "Post pending transactions to the ledger",
                false,
                &[(
                    "post_pending_txns",
                    "Post every pending transaction to the ledger.",
                )],
            ),
        ),
    ]));
    policy.skill_tools = BTreeMap::from([
        (
            "bookkeeping".to_string(),
            vec![CapabilityId::from_static("post_pending_txns")],
        ),
        (
            "reporting".to_string(),
            vec![
                CapabilityId::from_static("run_report"),
                CapabilityId::from_static("run_kpi"),
            ],
        ),
    ]);
    policy
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn id(name: &'static str) -> CapabilityId {
        CapabilityId::from_static(name)
    }

    #[test]
    fn a_policy_round_trips_through_json() {
        let policy = sample();
        let json = serde_json::to_string(&policy).unwrap();
        let back: ToolSearch = serde_json::from_str(&json).unwrap();
        assert_eq!(back, policy);
    }

    #[test]
    fn a_policy_without_skill_tools_decodes() {
        let json = r#"{"groups":{},"loaded_limit":10,"idle_runs":20}"#;
        let policy: ToolSearch = serde_json::from_str(json).unwrap();
        assert!(policy.skill_tools.is_empty());
    }

    #[test]
    fn a_tool_is_found_in_the_one_group_that_holds_it() {
        let policy = sample();
        let (name, group) = policy.group_of(id("run_kpi")).unwrap();
        assert_eq!(name, "bi");
        assert!(group.search);
        assert!(policy.is_deferred(id("post_pending_txns")));
        assert!(
            !policy.is_deferred(id("get_ticket")),
            "a tool in no group is core"
        );
    }

    #[test]
    fn skills_that_load_a_tool_are_listed_in_id_order() {
        let mut policy = sample();
        policy
            .skill_tools
            .insert("audit".to_string(), vec![id("post_pending_txns")]);
        assert_eq!(
            policy.skills_loading(id("post_pending_txns")),
            vec!["audit", "bookkeeping"]
        );
        assert!(policy.skills_loading(id("find_transaction")).is_empty());
    }

    #[test]
    fn search_is_offered_only_while_some_group_is_searchable() {
        let mut policy = sample();
        assert!(policy.any_searchable());
        for group in policy.groups.values_mut() {
            group.search = false;
        }
        assert!(!policy.any_searchable());
    }

    #[test]
    fn a_new_policy_has_the_default_cleanup_settings() {
        let policy = ToolSearch::new(BTreeMap::new());
        assert_eq!(policy.loaded_limit, ToolSearch::DEFAULT_LOADED_LIMIT);
        assert_eq!(policy.idle_runs, ToolSearch::DEFAULT_IDLE_RUNS);
    }

    #[test]
    fn narrowing_keeps_only_the_tools_held() {
        let keep = std::collections::BTreeSet::from([
            id("get_ticket"),
            id("run_kpi"),
            id("find_transaction"),
            id("post_pending_txns"),
        ]);
        let narrowed = sample().narrowed(&keep).unwrap();
        let members: Vec<(&str, Vec<&str>)> = narrowed
            .groups
            .iter()
            .map(|(name, group)| {
                (
                    name.as_str(),
                    group.tools.keys().map(|t| t.as_str()).collect(),
                )
            })
            .collect();
        assert_eq!(
            members,
            [
                ("bi", vec!["run_kpi"]),
                ("ledger", vec!["post_pending_txns"]),
                ("portal", vec!["find_transaction"]),
            ]
        );
        assert_eq!(
            narrowed.skill_tools,
            BTreeMap::from([
                ("bookkeeping".to_string(), vec![id("post_pending_txns")]),
                ("reporting".to_string(), vec![id("run_kpi")]),
            ])
        );
        assert_eq!(narrowed.loaded_limit, sample().loaded_limit);
        assert_eq!(narrowed.idle_runs, sample().idle_runs);
    }

    #[test]
    fn narrowing_drops_a_group_and_a_skill_left_empty() {
        let keep = std::collections::BTreeSet::from([id("run_report")]);
        let narrowed = sample().narrowed(&keep).unwrap();
        assert_eq!(narrowed.groups.keys().collect::<Vec<_>>(), ["bi"]);
        assert_eq!(
            narrowed.skill_tools.keys().collect::<Vec<_>>(),
            ["reporting"]
        );
    }

    #[test]
    fn narrowing_to_no_deferred_tool_is_no_policy() {
        let keep = std::collections::BTreeSet::from([id("get_ticket")]);
        assert_eq!(sample().narrowed(&keep), None);
    }
}
