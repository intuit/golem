//! How tool search went in a session, counted from its journal.
//!
//! Measurement rather than audit, so it is recomputed rather than journaled:
//! everything it needs is already in the log (`tool_call`, a result's
//! `loads`, `tools_unloaded`) plus the pinned policy. A call refused for
//! not being loaded is recognised the way the fold decides it: a deferred
//! tool absent from the loaded set when its `tool_call` folded.

use std::collections::{BTreeMap, BTreeSet};

use crate::capabilities::tool_search::{words, GROUP, QUERY};
use crate::reducer::effect_key;
use crate::types::*;

/// Tool search counts over a span of a session.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SearchCounts {
    /// `search_tools` results.
    pub searches: u32,
    /// Successful searches that loaded nothing.
    pub empty_searches: u32,
    /// Empty searches whose normalised query had already come back empty in
    /// the same run.
    pub repeated_empty: u32,
    /// Deferred tools newly loaded.
    pub loaded: u32,
    /// Of those, how many the model called before they were unloaded, in
    /// this run or a later one.
    pub loaded_then_used: u32,
    /// Calls to a deferred tool that was not loaded.
    pub not_loaded_calls: u32,
    /// Loaded tools removed by a journaled `tools_unloaded` row (the cleanup
    /// that runs when a run opens).
    pub unloaded: u32,
}

impl SearchCounts {
    fn add(&mut self, other: &Self) {
        self.searches += other.searches;
        self.empty_searches += other.empty_searches;
        self.repeated_empty += other.repeated_empty;
        self.loaded += other.loaded;
        self.loaded_then_used += other.loaded_then_used;
        self.not_loaded_calls += other.not_loaded_calls;
        self.unloaded += other.unloaded;
    }
}

/// How one deferred tool fared over a session.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ToolCounts {
    /// Times it was newly loaded (asking for a loaded tool again is not a load).
    pub loads: u32,
    /// Calls made while it was loaded.
    pub calls: u32,
    /// Calls refused because it was not loaded.
    pub not_loaded_calls: u32,
    /// Times cleanup dropped it.
    pub unloads: u32,
    /// The run, numbered from 1, it was last newly loaded in.
    pub last_loaded_run: Option<u32>,
    /// The run, numbered from 1, it was last used in: called while loaded,
    /// or asked for again while loaded. Loading it counts as a use.
    pub last_used_run: Option<u32>,
    /// Still loaded at the end of the journal.
    pub loaded: bool,
}

/// Tool search counts for a whole session and for each run in it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ToolSearchStats {
    /// The whole session.
    pub session: SearchCounts,
    /// One entry per run, in order. A run ends at its `terminal` row; rows
    /// after the last one are a run still open.
    pub runs: Vec<SearchCounts>,
    /// Per deferred tool, only tools something happened to.
    pub tools: BTreeMap<CapabilityId, ToolCounts>,
}

fn run_number(stats: &ToolSearchStats) -> u32 {
    u32::try_from(stats.runs.len())
        .unwrap_or(u32::MAX)
        .saturating_add(1)
}

fn tool_entry(
    tools: &mut BTreeMap<CapabilityId, ToolCounts>,
    tool: CapabilityId,
) -> &mut ToolCounts {
    tools.entry(tool).or_default()
}

fn normalised(args: &serde_json::Value) -> String {
    let field = |name| {
        args.get(name)
            .and_then(serde_json::Value::as_str)
            .map(|text| words(text).join(" "))
            .unwrap_or_default()
    };
    format!("{}|{}", field(GROUP), field(QUERY))
}

/// Count how tool search went in `events`, a session's journal in order.
#[must_use]
pub fn tool_search_stats(events: &[JournalEvent], policy: &ToolSearch) -> ToolSearchStats {
    let mut stats = ToolSearchStats::default();
    let mut run = SearchCounts::default();
    let mut open = false;
    let mut loaded: BTreeSet<CapabilityId> = BTreeSet::new();
    // Each loaded tool not yet called, with the index of the run that loaded it.
    let mut unused: BTreeMap<CapabilityId, usize> = BTreeMap::new();
    let mut queries: BTreeMap<String, String> = BTreeMap::new();
    let mut empty_this_run: BTreeSet<String> = BTreeSet::new();
    // A missing unload audit row can be written after later runs. Process it
    // at the event that decided the unload so a subsequent reload is not
    // mistaken for a tool that was still unloaded at the end of the session.
    let mut ordered: Vec<&JournalEvent> = events.iter().collect();
    ordered.sort_by_key(|event| match &event.body {
        EventBody::ToolsUnloaded {
            decision_seq: Some(seq),
            ..
        } => (seq.raw(), 1u8),
        _ => (event.seq.raw(), 0u8),
    });
    for event in ordered {
        let run_no = run_number(&stats);
        match &event.body {
            EventBody::ToolCall {
                effect,
                capability,
                args,
                ..
            } => {
                open = true;
                if *capability == CapabilityId::SearchTools {
                    queries.insert(effect_key(effect), normalised(args));
                } else if policy.is_deferred(*capability) {
                    let tool = tool_entry(&mut stats.tools, *capability);
                    if loaded.contains(capability) {
                        tool.calls += 1;
                        tool.last_used_run = Some(run_no);
                        match unused.remove(capability) {
                            Some(at) if at < stats.runs.len() => {
                                stats.runs[at].loaded_then_used += 1;
                                stats.session.loaded_then_used += 1;
                            }
                            Some(_) => run.loaded_then_used += 1,
                            None => {}
                        }
                    } else {
                        run.not_loaded_calls += 1;
                        tool.not_loaded_calls += 1;
                    }
                }
            }
            EventBody::CapabilityResult {
                effect,
                capability,
                outcome,
                loads,
                ..
            } => {
                open = true;
                if *capability == CapabilityId::SearchTools {
                    run.searches += 1;
                    let query = queries.remove(&effect_key(effect)).unwrap_or_default();
                    if *outcome == Outcome::Ok && loads.is_empty() {
                        run.empty_searches += 1;
                        if !empty_this_run.insert(query) {
                            run.repeated_empty += 1;
                        }
                    }
                }
                for tool in loads.iter().filter(|t| policy.is_deferred(**t)) {
                    let counts = tool_entry(&mut stats.tools, *tool);
                    if loaded.insert(*tool) {
                        run.loaded += 1;
                        unused.insert(*tool, stats.runs.len());
                        counts.loads += 1;
                        counts.last_loaded_run = Some(run_no);
                        counts.last_used_run = Some(run_no);
                        counts.loaded = true;
                    } else {
                        counts.last_used_run = Some(run_no);
                    }
                }
            }
            EventBody::ToolsUnloaded { tools: dropped, .. } => {
                open = true;
                for tool in dropped {
                    if loaded.remove(tool) {
                        run.unloaded += 1;
                        let counts = tool_entry(&mut stats.tools, *tool);
                        counts.unloads += 1;
                        counts.loaded = false;
                    }
                    unused.remove(tool);
                }
            }
            EventBody::UserMessage { .. } => open = true,
            EventBody::Terminal { .. } => {
                stats.session.add(&run);
                stats.runs.push(run);
                run = SearchCounts::default();
                empty_this_run.clear();
                open = false;
            }
            _ => {}
        }
    }
    if open {
        stats.session.add(&run);
        stats.runs.push(run);
    }
    for tool in &loaded {
        tool_entry(&mut stats.tools, *tool).loaded = true;
    }
    stats
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::types::tool_search::sample;

    fn key() -> SessionKey {
        SessionKey::new(
            TenantId::from_raw(1),
            SubjectId::from_raw(2),
            SessionId::from_raw(3),
        )
    }

    fn ev(seq: u64, body: EventBody) -> JournalEvent {
        JournalEvent {
            event_id: EventId::from_raw(u128::from(seq)),
            key: key(),
            seq: Seq::from_raw(seq),
            epoch: EpochId::INITIAL,
            fence: None,
            injected_at_boundary: None,
            timestamp_ms: None,
            body,
        }
    }

    fn effect(seq: u64) -> EffectId {
        EffectId::new(
            key().session,
            EpochId::INITIAL,
            Seq::from_raw(seq),
            EffectPath::root(0),
        )
    }

    fn call(seq: u64, tool: &'static str, args: serde_json::Value) -> JournalEvent {
        ev(
            seq,
            EventBody::ToolCall {
                effect: effect(seq),
                capability: CapabilityId::from_static(tool),
                block: BlockIndex::from_raw(0),
                args,
                pc_label: FlowLabel::operational_trusted(),
            },
        )
    }

    fn result(seq: u64, of: u64, tool: &'static str, loads: &[&'static str]) -> JournalEvent {
        ev(
            seq,
            EventBody::CapabilityResult {
                effect: effect(of),
                capability: CapabilityId::from_static(tool),
                outcome: Outcome::Ok,
                payload: Payload::inline_text("x", Class::Operational),
                classification: Class::Operational,
                trust: Trust::Trusted,
                subtree: None,
                loads: loads
                    .iter()
                    .copied()
                    .map(CapabilityId::from_static)
                    .collect(),
                block: BlockIndex::from_raw(0),
                refused: false,
            },
        )
    }

    fn user(seq: u64) -> JournalEvent {
        ev(
            seq,
            EventBody::UserMessage {
                text: Payload::inline_text("hi", Class::CustomerContent),
                interrupt: false,
                client_msg_id: ClientMsgId::from_raw(u128::from(seq)),
                source: EventSource::Transport,
                attachments: vec![],
            },
        )
    }

    fn end(seq: u64) -> JournalEvent {
        ev(
            seq,
            EventBody::Terminal {
                disposition: Terminal::Achieved,
                counters: RunCounters::default(),
            },
        )
    }

    #[test]
    fn a_session_is_counted_per_run_and_in_total() {
        let journal = vec![
            user(1),
            call(2, "search_tools", serde_json::json!({ QUERY: "kpi" })),
            result(3, 2, "search_tools", &["run_kpi"]),
            call(
                4,
                "search_tools",
                serde_json::json!({ QUERY: "Churn  forecast" }),
            ),
            result(5, 4, "search_tools", &[]),
            call(
                6,
                "search_tools",
                serde_json::json!({ QUERY: "churn forecast" }),
            ),
            result(7, 6, "search_tools", &[]),
            call(8, "run_kpi", serde_json::json!({})),
            result(9, 8, "run_kpi", &[]),
            call(10, "run_kpi", serde_json::json!({})),
            result(11, 10, "run_kpi", &[]),
            call(12, "find_transaction", serde_json::json!({})),
            end(13),
            user(14),
            ev(
                15,
                EventBody::ToolsUnloaded {
                    tools: vec![CapabilityId::from_static("run_kpi")],
                    decision_seq: Some(Seq::from_raw(14)),
                },
            ),
            call(
                16,
                "search_tools",
                serde_json::json!({ QUERY: "churn forecast" }),
            ),
            result(17, 16, "search_tools", &[]),
            end(18),
        ];
        let stats = tool_search_stats(&journal, &sample());
        assert_eq!(
            stats.runs[0],
            SearchCounts {
                searches: 3,
                empty_searches: 2,
                repeated_empty: 1,
                loaded: 1,
                loaded_then_used: 1,
                not_loaded_calls: 1,
                unloaded: 0,
            }
        );
        assert_eq!(
            stats.runs[1],
            SearchCounts {
                searches: 1,
                empty_searches: 1,
                repeated_empty: 0,
                unloaded: 1,
                ..SearchCounts::default()
            },
            "a repeat is within one run"
        );
        assert_eq!(stats.runs.len(), 2);
        assert_eq!(stats.session.searches, 4);
        assert_eq!(stats.session.unloaded, 1);
    }

    #[test]
    fn a_later_use_is_credited_to_the_run_that_loaded_the_tool() {
        let journal = vec![
            user(1),
            call(2, "search_tools", serde_json::json!({ QUERY: "kpi" })),
            result(3, 2, "search_tools", &["run_kpi"]),
            end(4),
            user(5),
            call(6, "run_kpi", serde_json::json!({})),
            result(7, 6, "run_kpi", &[]),
            end(8),
        ];
        let stats = tool_search_stats(&journal, &sample());
        assert_eq!(
            (stats.runs[0].loaded, stats.runs[0].loaded_then_used),
            (1, 1)
        );
        assert_eq!(
            (stats.runs[1].loaded, stats.runs[1].loaded_then_used),
            (0, 0)
        );
        assert_eq!(stats.session.loaded_then_used, 1);
    }

    #[test]
    fn a_journal_with_no_tool_search_counts_nothing() {
        let stats = tool_search_stats(&[user(1), end(2)], &sample());
        assert_eq!(stats.session, SearchCounts::default());
        assert_eq!(stats.runs, vec![SearchCounts::default()]);
        assert!(stats.tools.is_empty());
    }

    #[test]
    fn a_deferred_tool_is_counted_through_load_call_unload_and_reload() {
        let journal = vec![
            user(1),
            call(2, "search_tools", serde_json::json!({ QUERY: "kpi" })),
            result(3, 2, "search_tools", &["run_kpi"]),
            call(4, "run_kpi", serde_json::json!({})),
            call(5, "run_kpi", serde_json::json!({})),
            end(6),
            user(7),
            ev(
                8,
                EventBody::ToolsUnloaded {
                    tools: vec![CapabilityId::from_static("run_kpi")],
                    decision_seq: Some(Seq::from_raw(7)),
                },
            ),
            call(9, "run_kpi", serde_json::json!({})),
            call(10, "search_tools", serde_json::json!({ QUERY: "kpi" })),
            result(11, 10, "search_tools", &["run_kpi"]),
            end(12),
        ];
        let tool = CapabilityId::from_static("run_kpi");
        let stats = tool_search_stats(&journal, &sample());
        assert_eq!(
            stats.tools[&tool],
            ToolCounts {
                loads: 2,
                calls: 2,
                not_loaded_calls: 1,
                unloads: 1,
                last_loaded_run: Some(2),
                last_used_run: Some(2),
                loaded: true,
            }
        );
    }

    #[test]
    fn a_delayed_unload_audit_is_counted_at_its_decision_before_a_reload() {
        let journal = vec![
            user(1),
            call(2, "search_tools", serde_json::json!({ QUERY: "kpi" })),
            result(3, 2, "search_tools", &["run_kpi"]),
            call(4, "search_tools", serde_json::json!({ QUERY: "plan" })),
            result(5, 4, "search_tools", &["bi_plan"]),
            end(6),
            user(7),
            call(8, "search_tools", serde_json::json!({ QUERY: "kpi again" })),
            result(9, 8, "search_tools", &["run_kpi"]),
            end(10),
            user(11),
            ev(
                12,
                EventBody::ToolsUnloaded {
                    tools: vec![CapabilityId::from_static("bi_plan")],
                    decision_seq: Some(Seq::from_raw(11)),
                },
            ),
            end(13),
            // This row was appended after the reload and second unload, but
            // it records the decision made when run two opened.
            ev(
                14,
                EventBody::ToolsUnloaded {
                    tools: vec![CapabilityId::from_static("run_kpi")],
                    decision_seq: Some(Seq::from_raw(7)),
                },
            ),
        ];
        let stats = tool_search_stats(&journal, &sample());
        let run_kpi = CapabilityId::from_static("run_kpi");
        let bi_plan = CapabilityId::from_static("bi_plan");
        assert_eq!(stats.session.unloaded, 2);
        assert_eq!(stats.runs[1].unloaded, 1);
        assert_eq!(stats.runs[2].unloaded, 1);
        assert_eq!(
            stats.tools[&run_kpi],
            ToolCounts {
                loads: 2,
                unloads: 1,
                last_loaded_run: Some(2),
                last_used_run: Some(2),
                loaded: true,
                ..ToolCounts::default()
            }
        );
        assert_eq!(
            stats.tools[&bi_plan],
            ToolCounts {
                loads: 1,
                unloads: 1,
                last_loaded_run: Some(1),
                last_used_run: Some(1),
                loaded: false,
                ..ToolCounts::default()
            }
        );
    }

    #[test]
    fn asking_for_a_loaded_tool_again_is_a_use_not_a_load() {
        let journal = vec![
            user(1),
            call(2, "search_tools", serde_json::json!({ QUERY: "kpi" })),
            result(3, 2, "search_tools", &["run_kpi"]),
            call(4, "search_tools", serde_json::json!({ QUERY: "kpi again" })),
            result(5, 4, "search_tools", &["run_kpi"]),
            end(6),
        ];
        let tool = CapabilityId::from_static("run_kpi");
        let stats = tool_search_stats(&journal, &sample());
        assert_eq!(
            stats.tools[&tool],
            ToolCounts {
                loads: 1,
                calls: 0,
                not_loaded_calls: 0,
                unloads: 0,
                last_loaded_run: Some(1),
                last_used_run: Some(1),
                loaded: true,
            }
        );
    }

    #[test]
    fn a_core_tool_gets_no_per_tool_entry() {
        let journal = vec![
            user(1),
            call(2, "get_ticket", serde_json::json!({})),
            result(3, 2, "get_ticket", &[]),
            end(4),
        ];
        let stats = tool_search_stats(&journal, &sample());
        assert!(!stats
            .tools
            .contains_key(&CapabilityId::from_static("get_ticket")));
    }
}
