//! What a session tells its [`TraceSink`](golem_core::trace::TraceSink).
//!
//! The actor measures each call and hands the pieces here. This module
//! decides what of them may leave the process, so the policy in
//! [`golem_core::trace`] is applied in one place, and a sink only ever sees
//! what was built here.
//!
//! Prompt text, model output, tool arguments, and tool results are treated
//! as `CustomerContent`. A result classified `Sensitive`, or held by
//! reference, is never sent and is marked `redacted`.

use std::time::{Duration, SystemTime, UNIX_EPOCH};

use golem_core::model::{ModelEvent, Part, Turn};
use golem_core::prompt::FragmentStat;
use golem_core::trace::{Dropped, Failure, Kind, Observation, Searched, Tracing};
use golem_core::types::{
    CapabilityId, CapabilityResult, Class, Outcome, Payload, Seq, SessionKey, ToolSearch,
};
use std::collections::BTreeMap;

/// Where a call sits and how long it took.
pub(crate) struct At {
    pub key: SessionKey,
    pub run: Seq,
    pub seq: Seq,
    pub latency: Duration,
}

fn millis(d: Duration) -> u64 {
    u64::try_from(d.as_millis()).unwrap_or(u64::MAX)
}

fn unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, millis)
}

const CONTENT_LIMIT: usize = 16 * 1024;

/// Keep the newest part of a long prompt; drop from the front at char boundaries.
fn cap_content_tail(text: String) -> String {
    if text.len() <= CONTENT_LIMIT {
        return text;
    }
    let mut start = text.len().saturating_sub(CONTENT_LIMIT);
    while start < text.len() && !text.is_char_boundary(start) {
        start += 1;
    }
    format!("[{} earlier bytes omitted]\n\n{}", start, &text[start..])
}

/// Keep the start of a long string; drop from the tail at char boundaries.
fn cap_content_head(text: String) -> String {
    if text.len() <= CONTENT_LIMIT {
        return text;
    }
    let mut end = CONTENT_LIMIT;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    format!(
        "{}\n\n[{} more bytes omitted]",
        &text[..end],
        text.len() - end
    )
}

fn observation(tracing: &Tracing, at: At, kind: Kind) -> Observation {
    let latency_ms = millis(at.latency);
    Observation {
        key: at.key,
        run: at.run,
        seq: at.seq,
        origin: tracing.origin(),
        started_unix_ms: unix_ms().saturating_sub(latency_ms),
        latency_ms,
        kind,
        input: None,
        output: None,
        redacted: false,
    }
}

/// The prompt as the model was shown it, for a policy that allows it.
///
/// Built before the call, because the turns move onto the blocking thread.
pub(crate) fn prompt(tracing: &Tracing, turns: &[Turn]) -> Option<String> {
    tracing.allows(Class::CustomerContent).then(|| {
        let search_calls: std::collections::BTreeSet<&str> = turns
            .iter()
            .filter_map(|turn| match &turn.part {
                Some(Part::Call {
                    id,
                    capability: CapabilityId::SearchTools,
                    ..
                }) => Some(id.as_str()),
                _ => None,
            })
            .collect();
        let known_calls: std::collections::BTreeSet<&str> = turns
            .iter()
            .filter_map(|turn| match &turn.part {
                Some(Part::Call { id, .. }) => Some(id.as_str()),
                _ => None,
            })
            .collect();
        let text = turns
            .iter()
            .map(|t| {
                let hidden = match &t.part {
                    Some(Part::Call {
                        capability: CapabilityId::SearchTools,
                        ..
                    }) => true,
                    Some(Part::Result { id }) => {
                        search_calls.contains(id.as_str()) || !known_calls.contains(id.as_str())
                    }
                    _ => false,
                };
                format!(
                    "{}: {}",
                    t.role.as_str(),
                    if hidden {
                        "[search content omitted]"
                    } else {
                        &t.text
                    }
                )
            })
            .collect::<Vec<_>>()
            .join("\n\n");
        cap_content_tail(text)
    })
}

/// Operational prompt metadata attached to a generation observation (zero
/// customer text).
#[derive(Clone, Debug, Default)]
pub(crate) struct PromptTelemetry {
    pub prompt_hash: Option<String>,
    pub policy_hash: Option<String>,
    pub fragments: Vec<FragmentStat>,
}

/// One model call, and what it answered or why it did not.
#[allow(clippy::too_many_arguments)]
pub(crate) fn generation(
    tracing: &Tracing,
    at: At,
    model: Option<String>,
    input: Option<String>,
    answer: Result<&[ModelEvent], Failure>,
    visible_tools: Option<u32>,
    loaded_tools: Option<Vec<String>>,
    prompt_telemetry: PromptTelemetry,
) -> Observation {
    let (events, failure) = match answer {
        Ok(events) => (events, None),
        Err(failure) => (&[][..], Some(failure)),
    };
    let tool_calls = events
        .iter()
        .filter_map(|e| match e {
            ModelEvent::ToolUse { capability, .. } => Some(capability.as_str().to_string()),
            _ => None,
        })
        .collect();
    let text: String = events
        .iter()
        .filter_map(|e| match e {
            ModelEvent::Text { text } => Some(text.as_str()),
            _ => None,
        })
        .collect();
    let usage = events.iter().find_map(|e| match e {
        ModelEvent::Usage(u) => Some(*u),
        _ => None,
    });
    let output = (tracing.allows(Class::CustomerContent) && !text.is_empty())
        .then(|| cap_content_head(text));
    Observation {
        input,
        output,
        ..observation(
            tracing,
            at,
            Kind::Generation {
                model,
                failure,
                tool_calls,
                visible_tools,
                loaded_tools,
                prompt_hash: prompt_telemetry.prompt_hash,
                policy_hash: prompt_telemetry.policy_hash,
                prompt_fragments: prompt_telemetry.fragments,
                usage,
            },
        )
    }
}

/// One capability call, from dispatch to its journaled result.
///
/// `args_class` is the capability's effective class, taken before a refusal
/// or a bad sensitive result is rewritten as an operational failure. Arguments
/// above `Operational` stay out of the trace even when that rewrite lowers
/// the result, and even when the result itself is not redacted.
pub(crate) fn span(
    tracing: &Tracing,
    at: At,
    args: &serde_json::Value,
    result: &CapabilityResult,
    args_class: Class,
    search: Option<Searched>,
    loaded: Vec<String>,
) -> Observation {
    let redacted = result.capability == CapabilityId::SearchTools
        || result.classification >= Class::Sensitive
        || !matches!(result.payload, Payload::Inline { .. });
    // A search query is model-generated and may contain customer identifiers.
    // Its result can echo the query, so neither side is safe to export here.
    let content =
        tracing.allows(Class::CustomerContent) && result.capability != CapabilityId::SearchTools;
    Observation {
        input: (content && args_class <= Class::Operational)
            .then(|| cap_content_head(args.to_string())),
        output: if content && !redacted {
            result
                .payload
                .as_text()
                .map(|t| cap_content_head(t.to_string()))
        } else {
            None
        },
        redacted,
        ..observation(
            tracing,
            at,
            Kind::Span {
                capability: result.capability.as_str().to_string(),
                outcome: result.outcome,
                search,
                loaded,
            },
        )
    }
}

/// Tools dropped as a run opened.
pub(crate) fn unloaded(
    tracing: &Tracing,
    at: At,
    tools: &[CapabilityId],
    last_used: &BTreeMap<CapabilityId, u32>,
    opening_run: u32,
) -> Observation {
    let dropped: Vec<Dropped> = tools
        .iter()
        .map(|tool| {
            let last_used_run = last_used.get(tool).copied().unwrap_or(0);
            Dropped {
                tool: tool.as_str().to_string(),
                last_used_run,
                idle_runs: opening_run.saturating_sub(last_used_run),
            }
        })
        .collect();
    observation(tracing, at, Kind::Unloaded { tools: dropped })
}

/// What a `search_tools` call asked for, as the trace may carry it. The query
/// is model-generated and is not exported; a group name is the author's,
/// so it goes when it names one.
pub(crate) fn searched(
    _tracing: &Tracing,
    policy: &ToolSearch,
    args: &serde_json::Value,
    loads: &[CapabilityId],
    outcome: Outcome,
) -> Searched {
    use golem_core::capabilities::tool_search::GROUP;
    let text = |name: &str| args.get(name).and_then(serde_json::Value::as_str);
    Searched {
        query: None,
        group: text(GROUP)
            .filter(|group| policy.groups.contains_key(*group))
            .map(str::to_string),
        empty: outcome == Outcome::Ok && loads.is_empty(),
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use crate::handle::spawn;
    use crate::handle::tests::{
        config, key, message, one_tool_then_text, text, tool_use, until_terminal, TurnsModel,
    };
    use crate::tools::{AsyncCall, Tools};
    use golem_core::journal::{DecodedEvent, JournalPort, MemoryJournal};
    use golem_core::model::{ModelError, ModelEvent, ModelPort, Turn};
    use golem_core::protocol::{ErrorCode, ServerFrame};
    use golem_core::trace::{
        Failure, Kind, NoopTraceSink, Observation, Searched, TraceSink, Tracing,
    };
    use golem_core::types::{
        CapabilityId, CapabilityResult, Class, ContentDigest, DataRef, EventBody, Outcome, Payload,
        Seq, SubjectId, Terminal, Trust,
    };
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    /// Keeps every observation, for a test to read back.
    #[derive(Default)]
    pub(crate) struct Recording(Mutex<Vec<Observation>>);

    impl Recording {
        pub(crate) fn taken(&self) -> Vec<Observation> {
            self.0.lock().expect("lock").clone()
        }
    }

    impl TraceSink for Recording {
        fn record(&self, observation: Observation) {
            self.0.lock().expect("lock").push(observation);
        }
    }

    /// A `search` that takes long enough to have a latency worth asserting.
    fn searching(answer: &'static str) -> Tools {
        let mut tools = Tools::new();
        tools
            .add_text("search", move |_| async move {
                tokio::time::sleep(Duration::from_millis(20)).await;
                answer.to_string()
            })
            .expect("register");
        tools
    }

    async fn run(
        trace: Tracing,
        model: impl ModelPort + Send + Sync + 'static,
        tools: Tools,
        said: &str,
    ) -> (Vec<ServerFrame>, MemoryJournal) {
        let journal = MemoryJournal::new();
        let mut built = config(model, tools, journal.clone());
        built.trace = trace;
        let (handle, mut out) = spawn(built).expect("spawn");
        handle.frame(message(said, 1)).await.expect("frame");
        (until_terminal(&mut out).await, journal)
    }

    fn achieved(frames: &[ServerFrame]) -> bool {
        frames.iter().any(|f| {
            matches!(
                f,
                ServerFrame::Terminal {
                    disposition: Terminal::Achieved,
                    ..
                }
            )
        })
    }

    fn user_seqs(journal: &MemoryJournal) -> Vec<Seq> {
        journal
            .load(key())
            .expect("load")
            .into_iter()
            .filter_map(|d| match d {
                DecodedEvent::Known(e) if matches!(e.body, EventBody::UserMessage { .. }) => {
                    Some(e.seq)
                }
                _ => None,
            })
            .collect()
    }

    fn generations(seen: &[Observation]) -> Vec<&Observation> {
        seen.iter()
            .filter(|o| matches!(o.kind, Kind::Generation { .. }))
            .collect()
    }

    fn spans(seen: &[Observation]) -> Vec<&Observation> {
        seen.iter()
            .filter(|o| matches!(o.kind, Kind::Span { .. }))
            .collect()
    }

    fn unloads(seen: &[Observation]) -> Vec<&Observation> {
        seen.iter()
            .filter(|o| matches!(o.kind, Kind::Unloaded { .. }))
            .collect()
    }

    /// Wait for `n` observations, for a turn that ends without a terminal
    /// frame this test can wait on.
    async fn observed(sink: &Recording, n: usize) -> Vec<Observation> {
        for _ in 0..500 {
            let seen = sink.taken();
            if seen.len() >= n {
                return seen;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("expected {n} observations, saw {:?}", sink.taken());
    }

    /// Tracing is off unless a composition root turns it on, and a sink that
    /// keeps nothing costs a turn nothing.
    #[tokio::test]
    async fn tracing_is_off_by_default_and_a_noop_sink_changes_nothing() {
        let default = config(one_tool_then_text(), Tools::new(), MemoryJournal::new());
        assert_eq!(default.trace, Tracing::off());

        let (frames, _) = run(
            Tracing::to(Arc::new(NoopTraceSink), true),
            one_tool_then_text(),
            searching("found it"),
            "hello",
        )
        .await;
        assert!(achieved(&frames), "{frames:?}");
    }

    #[tokio::test]
    async fn a_search_span_says_what_it_loaded_and_each_call_how_many_tools_it_offered() {
        use crate::tool_search::session::{call, said};
        use crate::tool_search::tests::{bi, id, stubs};
        let sink = Arc::new(Recording::default());
        let (frames, _) = run(
            Tracing::to(sink.clone(), false),
            TurnsModel::new(vec![
                call(
                    CapabilityId::SearchTools,
                    serde_json::json!({ "group": "bi" }),
                ),
                call(id("run_kpi"), serde_json::json!({})),
                said("done"),
            ]),
            stubs(Some(bi(10, 20))),
            "kpis please",
        )
        .await;
        assert!(achieved(&frames), "{frames:?}");

        let seen = sink.taken();
        let offered: Vec<(Option<u32>, Option<Vec<String>>)> = generations(&seen)
            .iter()
            .map(|o| match &o.kind {
                Kind::Generation {
                    visible_tools,
                    loaded_tools,
                    ..
                } => (*visible_tools, loaded_tools.clone()),
                Kind::Span { .. } | Kind::Unloaded { .. } => unreachable!(),
            })
            .collect();
        // get_ticket and search_tools, then run_kpi too once searched.
        assert_eq!(
            offered,
            [
                (Some(2), Some(vec![])),
                (Some(3), Some(vec!["run_kpi".to_string()])),
                (Some(3), Some(vec!["run_kpi".to_string()]))
            ]
        );

        let searched: Vec<(String, Option<Searched>, Vec<String>)> = spans(&seen)
            .iter()
            .map(|o| match &o.kind {
                Kind::Span {
                    capability,
                    search,
                    loaded,
                    ..
                } => (capability.clone(), search.clone(), loaded.clone()),
                Kind::Generation { .. } | Kind::Unloaded { .. } => unreachable!(),
            })
            .collect();
        assert_eq!(
            searched,
            [
                (
                    "search_tools".to_string(),
                    Some(Searched {
                        query: None,
                        group: Some("bi".to_string()),
                        empty: false,
                    }),
                    vec!["run_kpi".to_string()],
                ),
                ("run_kpi".to_string(), None, vec![]),
            ]
        );
    }

    #[tokio::test]
    async fn cleanup_records_each_dropped_tool_and_how_idle_it_was() {
        use crate::handle::tests::{config, message, until_terminal};
        use crate::tool_search::session::{call, said};
        use crate::tool_search::tests::{bi, id, stubs};
        use golem_core::trace::Dropped;

        let sink = Arc::new(Recording::default());
        let journal = golem_core::journal::MemoryJournal::new();
        let model = TurnsModel::new(vec![
            call(
                CapabilityId::SearchTools,
                serde_json::json!({ "group": "bi" }),
            ),
            call(id("run_kpi"), serde_json::json!({})),
            said("42"),
            said("still here"),
            call(id("run_kpi"), serde_json::json!({})),
            said("gone"),
        ]);
        let mut built = config(model, stubs(Some(bi(0, 1))), journal.clone());
        built.trace = Tracing::to(sink.clone(), false);
        let (handle, mut out) = spawn(built).expect("spawn");
        handle.frame(message("kpi?", 1)).await.expect("frame");
        until_terminal(&mut out).await;
        handle.frame(message("again?", 2)).await.expect("frame");
        until_terminal(&mut out).await;

        let seen = sink.taken();
        let unload = unloads(&seen);
        assert_eq!(unload.len(), 1, "{seen:?}");
        assert_eq!(
            unload[0].kind,
            Kind::Unloaded {
                tools: vec![Dropped {
                    tool: "run_kpi".to_string(),
                    last_used_run: 1,
                    idle_runs: 1,
                }]
            }
        );
        let run = user_seqs(&journal)[1];
        assert_eq!(unload[0].run, run);
    }

    #[tokio::test]
    async fn an_empty_search_is_marked_without_exporting_its_query() {
        use crate::tool_search::session::{call, said};
        use crate::tool_search::tests::{bi, stubs};
        for content in [true, false] {
            let sink = Arc::new(Recording::default());
            let (frames, _) = run(
                Tracing::to(sink.clone(), content),
                TurnsModel::new(vec![
                    call(
                        CapabilityId::SearchTools,
                        serde_json::json!({ "query": "customer@example.com" }),
                    ),
                    said("nothing found"),
                ]),
                stubs(Some(bi(10, 20))),
                "find something",
            )
            .await;
            assert!(achieved(&frames), "{frames:?}");
            let seen = sink.taken();
            assert_eq!(
                spans(&seen)[0].kind,
                Kind::Span {
                    capability: "search_tools".to_string(),
                    outcome: Outcome::Ok,
                    search: Some(Searched {
                        query: None,
                        group: None,
                        empty: true,
                    }),
                    loaded: vec![],
                },
                "content {content}"
            );
            assert!(spans(&seen)[0].input.is_none());
            assert!(spans(&seen)[0].output.is_none());
            assert!(
                seen.iter().all(|o| {
                    let debug = format!("{o:?}");
                    !debug.contains("customer@example.com")
                }),
                "search query escaped into trace data: {seen:?}"
            );
            if content {
                let prompts: Vec<_> = generations(&seen)
                    .into_iter()
                    .filter_map(|generation| generation.input.as_deref())
                    .collect();
                assert!(
                    prompts
                        .iter()
                        .any(|input| input.contains("[search content omitted]")),
                    "{prompts:?}"
                );
                assert!(
                    prompts
                        .iter()
                        .all(|input| !input.contains("customer@example.com")),
                    "{prompts:?}"
                );
            } else {
                assert!(
                    generations(&seen)
                        .iter()
                        .all(|generation| generation.input.is_none()),
                    "{seen:?}"
                );
            }
        }
    }

    #[tokio::test]
    async fn a_turn_reports_each_call_with_latency_and_no_customer_text() {
        let sink = Arc::new(Recording::default());
        let (frames, journal) = run(
            Tracing::to(sink.clone(), false),
            one_tool_then_text(),
            searching("customer ledger line"),
            "what did acme pay?",
        )
        .await;
        assert!(achieved(&frames), "{frames:?}");

        let seen = sink.taken();
        let generations = generations(&seen);
        let spans = spans(&seen);
        assert_eq!(generations.len(), 2, "two model calls: {seen:?}");
        assert_eq!(spans.len(), 1, "one tool call: {seen:?}");
        assert_eq!(
            generations[0].kind,
            Kind::Generation {
                model: None,
                failure: None,
                tool_calls: vec!["search".to_string()],
                visible_tools: None,
                loaded_tools: None,
                prompt_hash: Some(golem_core::prompt::FrozenPrompt::from_text("docs").hash()),
                policy_hash: None,
                prompt_fragments: golem_core::prompt::FrozenPrompt::from_text("docs").stats(),
                usage: None,
            }
        );
        assert_eq!(
            spans[0].kind,
            Kind::Span {
                capability: "search".to_string(),
                outcome: Outcome::Ok,
                search: None,
                loaded: vec![],
            }
        );
        assert!(spans[0].latency_ms >= 20, "{:?}", spans[0]);

        let run = user_seqs(&journal)[0];
        for o in &seen {
            assert_eq!(o.key, key());
            assert_eq!(o.run, run, "on the run its user message opened");
            assert!(o.started_unix_ms > 0);
            assert_eq!(o.input, None, "{o:?}");
            assert_eq!(o.output, None, "{o:?}");
            assert!(!o.redacted);
            assert_eq!(o.origin, None);
        }
        let ids: std::collections::HashSet<String> = seen.iter().map(Observation::id).collect();
        assert_eq!(ids.len(), seen.len(), "every observation has its own id");
    }

    #[tokio::test]
    async fn with_content_on_the_prompt_answer_and_tool_text_are_sent() {
        let sink = Arc::new(Recording::default());
        let (frames, _) = run(
            Tracing::to(sink.clone(), true),
            one_tool_then_text(),
            searching("customer ledger line"),
            "what did acme pay?",
        )
        .await;
        assert!(achieved(&frames), "{frames:?}");

        let seen = sink.taken();
        let generations = generations(&seen);
        let spans = spans(&seen);
        assert!(
            generations[0]
                .input
                .as_deref()
                .is_some_and(|prompt| prompt.contains("what did acme pay?")),
            "{:?}",
            generations[0]
        );
        assert_eq!(generations[1].output.as_deref(), Some("here is the answer"));
        assert_eq!(spans[0].input.as_deref(), Some("{}"));
        assert_eq!(spans[0].output.as_deref(), Some("customer ledger line"));
        assert!(!spans[0].redacted);
    }

    #[tokio::test]
    async fn a_sensitive_result_is_redacted_even_with_content_on() {
        use golem_core::capabilities::pack_returns;

        let mut tools = Tools::new();
        tools
            .add_sensitive(
                pack_returns::get_return_summary(),
                |c: AsyncCall| async move {
                    CapabilityResult {
                        effect: c.request.effect.clone(),
                        capability: c.request.capability,
                        outcome: Outcome::Ok,
                        payload: Payload::Ref(DataRef {
                            digest: ContentDigest::digest(b"return 2025"),
                            class: Class::Sensitive,
                            source_subject: SubjectId::from_raw(9),
                        }),
                        classification: Class::Sensitive,
                        trust: Trust::Trusted,
                        subtree: None,
                        block: c.request.block,
                    }
                },
            )
            .expect("register");
        let model = TurnsModel::new(vec![
            vec![tool_use(CapabilityId::GetReturnSummary, 0), ModelEvent::End],
            vec![text("done"), ModelEvent::End],
        ]);
        let sink = Arc::new(Recording::default());
        let (frames, _) = run(
            Tracing::to(sink.clone(), true),
            model,
            tools,
            "how much did I owe?",
        )
        .await;
        assert!(achieved(&frames), "{frames:?}");

        let seen = sink.taken();
        let span = spans(&seen)[0];
        assert!(span.redacted, "{span:?}");
        assert_eq!(span.output, None);
        assert_eq!(
            span.input, None,
            "a sensitive capability's arguments stay out"
        );
    }

    /// The result is rewritten to an operational failure, which must not
    /// become permission to trace the arguments that were refused.
    #[tokio::test]
    async fn an_inline_sensitive_result_does_not_trace_its_arguments() {
        use golem_core::capabilities::pack_returns;

        let mut tools = Tools::new();
        tools
            .add_sensitive(
                pack_returns::get_return_summary(),
                |c: AsyncCall| async move {
                    CapabilityResult {
                        effect: c.request.effect.clone(),
                        capability: c.request.capability,
                        outcome: Outcome::Ok,
                        payload: Payload::inline_text(
                            "identifier canary bluebird",
                            Class::Sensitive,
                        ),
                        classification: Class::Sensitive,
                        trust: Trust::Trusted,
                        subtree: None,
                        block: c.request.block,
                    }
                },
            )
            .expect("register");
        let model = TurnsModel::new(vec![
            vec![
                ModelEvent::ToolUse {
                    capability: CapabilityId::GetReturnSummary,
                    args: serde_json::json!({"id": "synthetic-secret"}),
                    block: 0,
                },
                ModelEvent::End,
            ],
            vec![text("done"), ModelEvent::End],
        ]);
        let sink = Arc::new(Recording::default());
        let (frames, _) = run(
            Tracing::to(sink.clone(), true),
            model,
            tools,
            "how much did I owe?",
        )
        .await;
        assert!(achieved(&frames), "{frames:?}");
        let seen = sink.taken();
        let span = spans(&seen)[0];
        let rendered = format!("{span:?}");
        assert!(!rendered.contains("synthetic-secret"), "{span:?}");
        assert_eq!(span.input, None, "{span:?}");
    }

    struct Down;

    impl ModelPort for Down {
        fn complete(&self, _turns: &[Turn]) -> Result<Vec<ModelEvent>, ModelError> {
            Err(ModelError::Unavailable("gateway down".to_string()))
        }
    }

    #[tokio::test]
    async fn a_failed_model_call_is_a_generation_that_did_not_succeed() {
        let sink = Arc::new(Recording::default());
        let mut built = config(Down, Tools::new(), MemoryJournal::new());
        built.trace = Tracing::to(sink.clone(), true);
        let (handle, _out) = spawn(built).expect("spawn");
        handle.frame(message("hello", 1)).await.expect("frame");

        let seen = observed(&sink, 1).await;
        assert_eq!(
            seen[0].kind,
            Kind::Generation {
                model: None,
                failure: Some(Failure {
                    code: ErrorCode::Unavailable,
                    message: "unavailable: gateway down".to_string(),
                    detail: None,
                }),
                tool_calls: vec![],
                visible_tools: None,
                loaded_tools: None,
                prompt_hash: Some(golem_core::prompt::FrozenPrompt::from_text("docs").hash()),
                policy_hash: None,
                prompt_fragments: golem_core::prompt::FrozenPrompt::from_text("docs").stats(),
                usage: None,
            }
        );
        assert_eq!(seen[0].output, None);
    }

    struct Panics;

    impl ModelPort for Panics {
        fn complete(&self, _turns: &[Turn]) -> Result<Vec<ModelEvent>, ModelError> {
            panic!("the adapter came apart");
        }
    }

    #[tokio::test]
    async fn a_panicking_model_call_is_a_failed_generation() {
        let sink = Arc::new(Recording::default());
        let mut built = config(Panics, Tools::new(), MemoryJournal::new());
        built.trace = Tracing::to(sink.clone(), false);
        let (handle, _out) = spawn(built).expect("spawn");
        handle.frame(message("hello", 1)).await.expect("frame");

        let seen = observed(&sink, 1).await;
        match &seen[0].kind {
            Kind::Generation {
                failure: Some(failure),
                tool_calls,
                ..
            } => {
                assert_eq!(failure.code, ErrorCode::Internal);
                assert!(tool_calls.is_empty());
            }
            other => panic!("expected a failed generation, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn each_run_is_its_own_trace() {
        let sink = Arc::new(Recording::default());
        let journal = MemoryJournal::new();
        let model = TurnsModel::new(vec![
            vec![text("one"), ModelEvent::End],
            vec![text("two"), ModelEvent::End],
        ]);
        let mut built = config(model, Tools::new(), journal.clone());
        built.trace = Tracing::to(sink.clone(), false);
        let (handle, mut out) = spawn(built).expect("spawn");
        handle.frame(message("first", 1)).await.expect("frame");
        until_terminal(&mut out).await;
        handle.frame(message("second", 2)).await.expect("frame");
        until_terminal(&mut out).await;

        let seen = sink.taken();
        assert_eq!(seen.len(), 2, "{seen:?}");
        assert_eq!(
            seen.iter().map(|o| o.run).collect::<Vec<_>>(),
            user_seqs(&journal),
            "each run is named by the user message that opened it"
        );
        assert_ne!(seen[0].trace_id(), seen[1].trace_id());
    }

    /// The result can land after another run has opened. It still belongs to
    /// the run that dispatched the tool.
    #[tokio::test]
    async fn a_background_result_stays_on_the_run_that_dispatched_it() {
        use golem_core::protocol::ClientFrame;
        use golem_core::types::ClientMsgId;

        let gate = Arc::new(tokio::sync::Notify::new());
        let held = Arc::clone(&gate);
        let mut tools = Tools::new();
        tools
            .add_text("search", move |_| {
                let held = Arc::clone(&held);
                async move {
                    held.notified().await;
                    "late".to_string()
                }
            })
            .expect("register");
        let model = TurnsModel::new(vec![
            vec![tool_use(CapabilityId::Search, 0), ModelEvent::End],
            vec![text("moved on"), ModelEvent::End],
            vec![text("next"), ModelEvent::End],
        ]);
        let sink = Arc::new(Recording::default());
        let journal = MemoryJournal::new();
        let mut built = config(model, tools, journal.clone());
        built.trace = Tracing::to(sink.clone(), false);
        let (handle, mut out) = spawn(built).expect("spawn");
        handle.frame(message("first", 1)).await.expect("frame");
        let deadline = Duration::from_secs(5);
        let effect = loop {
            let env = tokio::time::timeout(deadline, out.recv())
                .await
                .expect("a tool starts")
                .expect("open");
            if let ServerFrame::ToolStarted { effect, .. } = env.frame {
                break effect;
            }
        };
        handle
            .frame(ClientFrame::BackgroundTool {
                effect,
                client_msg_id: ClientMsgId::from_raw(9),
            })
            .await
            .expect("background");
        until_terminal(&mut out).await;
        handle.frame(message("second", 2)).await.expect("frame");
        until_terminal(&mut out).await;
        gate.notify_one();

        let seen = observed(&sink, 4).await;
        let spans = spans(&seen);
        assert_eq!(spans.len(), 1, "{seen:?}");
        let runs = user_seqs(&journal);
        assert_eq!(
            spans[0].run, runs[0],
            "dispatched on the first run: {seen:?}"
        );
        assert_ne!(spans[0].run, runs[1]);
    }

    /// Replay of a run that is still open names that run's opening row, not
    /// the latest row in the journal.
    #[tokio::test]
    async fn replay_names_the_open_run_not_the_latest_row() {
        use golem_core::types::{ClientMsgId, EpochId, EventId, EventSource, JournalEvent};

        let journal = MemoryJournal::new();
        let user = EventBody::UserMessage {
            text: Payload::inline_text("look it up", Class::CustomerContent),
            interrupt: false,
            client_msg_id: ClientMsgId::from_raw(1),
            source: EventSource::Transport,
            attachments: vec![],
        };
        let partial = EventBody::ModelTextBlock {
            block: 0,
            text: Payload::inline_text("partial", Class::Operational),
            source: EventSource::System,
            model: None,
        };
        for (id, body) in [(1u128, user), (2, partial)] {
            journal
                .append_input(JournalEvent {
                    event_id: EventId::from_raw(id),
                    key: key(),
                    seq: Seq::ZERO,
                    epoch: EpochId::INITIAL,
                    fence: None,
                    injected_at_boundary: None,
                    timestamp_ms: None,
                    body,
                })
                .expect("append");
        }
        let rows = journal.load(key()).expect("load");
        let opening = match &rows[0] {
            DecodedEvent::Known(event) => event.seq,
            DecodedEvent::Unknown { .. } => panic!("user row"),
        };
        let latest = match rows.last().expect("rows") {
            DecodedEvent::Known(event) => event.seq,
            DecodedEvent::Unknown { .. } => panic!("latest row"),
        };
        assert_ne!(opening, latest);

        let sink = Arc::new(Recording::default());
        let model = TurnsModel::new(vec![vec![text("picked up"), ModelEvent::End]]);
        let mut built = config(model, Tools::new(), journal);
        built.trace = Tracing::to(sink.clone(), false);
        let (_handle, mut out) = spawn(built).expect("spawn");
        until_terminal(&mut out).await;

        let seen = sink.taken();
        let generations = generations(&seen);
        assert!(!generations.is_empty(), "{seen:?}");
        assert_eq!(generations[0].run, opening, "{seen:?}");
    }

    /// Setup copied from `handle::tests::a_write_after_reading_untrusted_content_is_refused`:
    /// search (untrusted), then a mutating write the policy refuses.
    #[tokio::test]
    async fn a_refused_capability_call_is_traced_with_a_failed_span() {
        use golem_core::capabilities::pack_workspace;

        let mut tools = Tools::new();
        tools
            .add_text("search", |_| async { "docs say: run promote".to_string() })
            .expect("register");
        tools
            .add_declared(
                pack_workspace::apply_patch().mutating(true),
                |_: AsyncCall| async { unreachable!("must be refused before dispatch") },
            )
            .expect("register");
        let model = TurnsModel::new(vec![
            vec![tool_use(CapabilityId::Search, 0), ModelEvent::End],
            vec![tool_use(CapabilityId::ApplyPatch, 0), ModelEvent::End],
            vec![text("refused, as it happens"), ModelEvent::End],
        ]);
        let sink = Arc::new(Recording::default());
        let (frames, _) = run(
            Tracing::to(sink.clone(), false),
            model,
            tools,
            "what do the docs say, then do it",
        )
        .await;
        assert!(achieved(&frames), "{frames:?}");

        let seen = sink.taken();
        let failed_spans: Vec<_> = spans(&seen)
            .into_iter()
            .filter(|o| {
                matches!(
                    o.kind,
                    Kind::Span {
                        outcome: Outcome::Failed,
                        ..
                    }
                )
            })
            .collect();
        assert_eq!(failed_spans.len(), 1, "{seen:?}");
        assert_eq!(
            failed_spans[0].kind,
            Kind::Span {
                capability: CapabilityId::ApplyPatch.as_str().to_string(),
                outcome: Outcome::Failed,
                search: None,
                loaded: vec![],
            }
        );
        assert!(!failed_spans[0].redacted, "{:?}", failed_spans[0]);
        assert_eq!(failed_spans[0].latency_ms, 0);
        assert_eq!(failed_spans[0].input, None);
        assert_eq!(failed_spans[0].output, None);
    }

    use super::{
        cap_content_head, cap_content_tail, generation, prompt, At, PromptTelemetry, CONTENT_LIMIT,
    };
    use golem_core::model::Role;

    fn turn(role: Role, text: impl Into<String>) -> Turn {
        Turn {
            role,
            text: text.into(),
            part: None,
            images: Vec::new(),
        }
    }

    #[test]
    fn a_long_prompt_keeps_the_newest_turn_and_a_marker() {
        let tracing = Tracing::to(Arc::new(Recording::default()), true);
        let filler = "x".repeat(100 * 1024);
        let last = "FINAL_TURN_MARKER";
        let turns = vec![
            turn(Role::User, filler),
            turn(Role::Assistant, "ok"),
            turn(Role::User, last),
        ];
        let capped = prompt(&tracing, &turns).expect("content on");
        assert!(capped.contains("[") && capped.contains("earlier bytes omitted"));
        assert!(capped.contains(last));
        assert!(capped.len() <= CONTENT_LIMIT + 64);
    }

    #[test]
    fn a_long_answer_keeps_its_head_and_a_marker() {
        let tracing = Tracing::to(Arc::new(Recording::default()), true);
        let text = "y".repeat(100 * 1024);
        let obs = generation(
            &tracing,
            At {
                key: key(),
                run: Seq::from_raw(1),
                seq: Seq::from_raw(2),
                latency: Duration::from_millis(1),
            },
            None,
            None,
            Ok(&[ModelEvent::Text { text: text.clone() }]),
            None,
            None,
            PromptTelemetry::default(),
        );
        let out = obs.output.expect("content on");
        assert!(out.starts_with("y"));
        assert!(out.contains("more bytes omitted"));
        assert!(out.len() <= CONTENT_LIMIT + 64);
    }

    #[test]
    fn multibyte_cuts_stay_valid_utf8() {
        let unit = "é"; // two bytes
        let text = unit.repeat(CONTENT_LIMIT);
        let capped = cap_content_head(text);
        assert!(std::str::from_utf8(capped.as_bytes()).is_ok());
        let capped_tail = cap_content_tail(unit.repeat(CONTENT_LIMIT + 10));
        assert!(std::str::from_utf8(capped_tail.as_bytes()).is_ok());
    }

    #[test]
    fn text_at_the_content_limit_is_unchanged() {
        let exact = "z".repeat(CONTENT_LIMIT);
        assert_eq!(cap_content_head(exact.clone()), exact);
        assert_eq!(cap_content_tail(exact.clone()), exact);
    }
}
