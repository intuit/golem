//! Observations as a Langfuse ingestion batch.
//!
//! Each observation is sent with a `trace-create` for its run. Langfuse
//! upserts by id, so repeating the trace for every observation in the run
//! costs one small event and spares the worker from remembering which runs
//! it has already announced.

use std::time::{Duration, UNIX_EPOCH};

use golem_core::trace::{session_id, Kind, Observation};
use golem_core::types::Outcome;
use serde_json::{json, Value};

/// `unix_ms` as an RFC 3339 timestamp with milliseconds.
pub fn iso(unix_ms: u64) -> String {
    let at = UNIX_EPOCH
        .checked_add(Duration::from_millis(unix_ms))
        .unwrap_or(UNIX_EPOCH);
    humantime::format_rfc3339_millis(at).to_string()
}

/// The body to POST to `/api/public/ingestion` for `observations`.
///
/// `event_id` names each event; Langfuse deduplicates events by it.
pub fn batch(
    observations: &[Observation],
    now_unix_ms: u64,
    mut event_id: impl FnMut() -> String,
) -> Value {
    let now = iso(now_unix_ms);
    let mut events = Vec::with_capacity(observations.len() * 2);
    for o in observations {
        events.push(json!({
            "id": event_id(),
            "timestamp": now,
            "type": "trace-create",
            "body": trace(o),
        }));
        let (kind, body) = observed(o);
        events.push(json!({
            "id": event_id(),
            "timestamp": now,
            "type": kind,
            "body": body,
        }));
    }
    json!({ "batch": events })
}

fn trace(o: &Observation) -> Value {
    let mut body = json!({
        "id": o.trace_id(),
        "sessionId": o.session_id(),
        "name": "golem run",
    });
    if let Some(origin) = o.origin {
        body["metadata"] = json!({
            "origin_session": session_id(origin.session),
            "origin_seq": origin.seq.raw(),
        });
    }
    body
}

fn observed(o: &Observation) -> (&'static str, Value) {
    let mut metadata = json!({
        "latency_ms": o.latency_ms,
        "redacted": o.redacted,
    });
    let (kind, mut body) = match &o.kind {
        Kind::Unloaded { tools } => {
            let unloaded: Vec<Value> = tools
                .iter()
                .map(|d| {
                    json!({
                        "tool": d.tool,
                        "last_used_run": d.last_used_run,
                        "idle_runs": d.idle_runs,
                    })
                })
                .collect();
            metadata["unloaded"] = json!(unloaded);
            let body = json!({
                "id": o.id(),
                "traceId": o.trace_id(),
                "name": "tools_unloaded",
                "startTime": iso(o.started_unix_ms),
            });
            ("event-create", body)
        }
        Kind::Generation {
            model,
            failure,
            tool_calls,
            visible_tools,
            loaded_tools,
            prompt_hash,
            policy_hash,
            prompt_fragments,
            usage,
        } => {
            let mut body = json!({
                "id": o.id(),
                "traceId": o.trace_id(),
                "startTime": iso(o.started_unix_ms),
                "endTime": iso(o.started_unix_ms.saturating_add(o.latency_ms)),
                "name": "model",
            });
            if let Some(model) = model {
                body["model"] = json!(model);
            }
            if let Some(u) = usage {
                let uncached_input = u
                    .input_tokens
                    .saturating_sub(u.cached_tokens.saturating_add(u.cache_write_tokens));
                body["usage"] = json!({
                    "input": u.input_tokens,
                    "output": u.output_tokens,
                    "total": u.input_tokens.saturating_add(u.output_tokens),
                });
                body["usageDetails"] = json!({
                    "input": uncached_input,
                    "output": u.output_tokens,
                    "cache_read_input_tokens": u.cached_tokens,
                    "cache_creation_input_tokens": u.cache_write_tokens,
                });
                metadata["cached_tokens"] = json!(u.cached_tokens);
                metadata["cache_write_tokens"] = json!(u.cache_write_tokens);
            }
            if let Some(failure) = failure {
                body["level"] = json!("ERROR");
                body["statusMessage"] = json!(failure.message);
                metadata["error_code"] = json!(failure.code);
                if let Some(detail) = &failure.detail {
                    metadata["gateway_detail"] = json!(detail);
                }
            }
            metadata["status"] = json!(if failure.is_none() { "ok" } else { "error" });
            if !tool_calls.is_empty() {
                metadata["tool_calls"] = json!(tool_calls);
            }
            if let Some(n) = visible_tools {
                metadata["visible_tools"] = json!(n);
            }
            if let Some(names) = loaded_tools {
                metadata["loaded_tools"] = json!(names);
            }
            if let Some(hash) = prompt_hash {
                metadata["prompt_hash"] = json!(hash);
            }
            if let Some(hash) = policy_hash {
                metadata["policy_hash"] = json!(hash);
            }
            if !prompt_fragments.is_empty() {
                metadata["prompt_fragments"] = json!(prompt_fragments);
            }
            ("generation-create", body)
        }
        Kind::Span {
            capability,
            outcome,
            search,
            loaded,
        } => {
            let mut body = json!({
                "id": o.id(),
                "traceId": o.trace_id(),
                "startTime": iso(o.started_unix_ms),
                "endTime": iso(o.started_unix_ms.saturating_add(o.latency_ms)),
                "name": capability,
            });
            if outcome.is_error() {
                body["level"] = json!("ERROR");
            }
            metadata["outcome"] = json!(outcome_name(*outcome));
            if let Some(search) = search {
                if let Some(group) = &search.group {
                    metadata["group"] = json!(group);
                }
                metadata["empty"] = json!(search.empty);
            }
            if search.is_some() || !loaded.is_empty() {
                metadata["loaded"] = json!(loaded);
            }
            ("span-create", body)
        }
    };
    if let Some(input) = &o.input {
        body["input"] = json!(input);
    }
    if let Some(output) = &o.output {
        body["output"] = json!(output);
    }
    body["metadata"] = metadata;
    (kind, body)
}

fn outcome_name(outcome: Outcome) -> &'static str {
    match outcome {
        Outcome::Ok => "ok",
        Outcome::Failed => "failed",
        Outcome::Conflict => "conflict",
        Outcome::Pending => "pending",
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use golem_core::protocol::ErrorCode;
    use golem_core::trace::{Dropped, Failure, Searched, TraceOrigin};
    use golem_core::types::{Outcome, Seq, SessionId, SessionKey, SubjectId, TenantId};
    use serde_json::json;

    fn key(session: u128) -> SessionKey {
        SessionKey::new(
            TenantId::from_raw(7),
            SubjectId::from_raw(9),
            SessionId::from_raw(session),
        )
    }

    fn observation(kind: Kind) -> Observation {
        Observation {
            key: key(42),
            run: Seq::from_raw(3),
            seq: Seq::from_raw(5),
            origin: None,
            started_unix_ms: 1_000,
            latency_ms: 250,
            kind,
            input: None,
            output: None,
            redacted: false,
        }
    }

    fn numbered() -> impl FnMut() -> String {
        let mut n = 0;
        move || {
            n += 1;
            format!("event-{n}")
        }
    }

    #[test]
    fn timestamps_are_rfc3339_with_millis() {
        assert_eq!(iso(0), "1970-01-01T00:00:00.000Z");
        assert_eq!(iso(1_250), "1970-01-01T00:00:01.250Z");
    }

    #[test]
    fn a_generation_is_a_trace_and_a_generation_without_usage() {
        let o = observation(Kind::Generation {
            model: Some("anthropic.claude-test".to_string()),
            failure: None,
            tool_calls: vec!["search".to_string()],
            visible_tools: None,
            loaded_tools: None,
            prompt_hash: None,
            policy_hash: None,
            prompt_fragments: vec![],
            usage: None,
        });
        assert_eq!(
            batch(&[o], 2_000, numbered()),
            json!({"batch": [
                {
                    "id": "event-1",
                    "timestamp": "1970-01-01T00:00:02.000Z",
                    "type": "trace-create",
                    "body": {"id": "7/9/42:3", "sessionId": "7/9/42", "name": "golem run"}
                },
                {
                    "id": "event-2",
                    "timestamp": "1970-01-01T00:00:02.000Z",
                    "type": "generation-create",
                    "body": {
                        "id": "7/9/42:3:5:generation",
                        "traceId": "7/9/42:3",
                        "name": "model",
                        "model": "anthropic.claude-test",
                        "startTime": "1970-01-01T00:00:01.000Z",
                        "endTime": "1970-01-01T00:00:01.250Z",
                        "metadata": {
                            "latency_ms": 250,
                            "redacted": false,
                            "status": "ok",
                            "tool_calls": ["search"]
                        }
                    }
                }
            ]})
        );
    }

    #[test]
    fn a_failed_span_carries_its_outcome_content_and_error_level() {
        let o = Observation {
            input: Some("{\"q\":\"acme\"}".to_string()),
            output: Some("no rows".to_string()),
            ..observation(Kind::Span {
                capability: "search".to_string(),
                outcome: Outcome::Failed,
                search: None,
                loaded: Vec::new(),
            })
        };
        let body = batch(&[o], 2_000, numbered());
        assert_eq!(
            body["batch"][1],
            json!({
                "id": "event-2",
                "timestamp": "1970-01-01T00:00:02.000Z",
                "type": "span-create",
                "body": {
                    "id": "7/9/42:3:5:span",
                    "traceId": "7/9/42:3",
                    "name": "search",
                    "level": "ERROR",
                    "startTime": "1970-01-01T00:00:01.000Z",
                    "endTime": "1970-01-01T00:00:01.250Z",
                    "input": "{\"q\":\"acme\"}",
                    "output": "no rows",
                    "metadata": {"latency_ms": 250, "redacted": false, "outcome": "failed"}
                }
            })
        );
    }

    /// The gateway's own words go to the operator even when the person was
    /// told something plainer: they are what says whose content was screened.
    #[test]
    fn a_failed_generation_is_an_error_with_its_code_and_the_gateway_s_words() {
        let o = observation(Kind::Generation {
            model: None,
            failure: Some(Failure {
                code: ErrorCode::Screened,
                message: "Model service: the model's own reply was rejected".to_string(),
                detail: Some("Risk Screening failed for LLM generated output".to_string()),
            }),
            tool_calls: vec![],
            visible_tools: None,
            loaded_tools: None,
            prompt_hash: None,
            policy_hash: None,
            prompt_fragments: vec![],
            usage: None,
        });
        let body = batch(&[o], 2_000, numbered());
        let generation = &body["batch"][1]["body"];
        assert_eq!(generation["level"], "ERROR");
        assert_eq!(
            generation["statusMessage"],
            "Model service: the model's own reply was rejected"
        );
        assert_eq!(generation["metadata"]["status"], "error");
        assert_eq!(generation["metadata"]["error_code"], "screened");
        assert_eq!(
            generation["metadata"]["gateway_detail"],
            "Risk Screening failed for LLM generated output"
        );
        assert!(generation.get("model").is_none());
        assert!(generation["metadata"].get("tool_calls").is_none());
        assert!(generation["metadata"].get("visible_tools").is_none());
        assert!(generation["metadata"].get("loaded_tools").is_none());
    }

    #[test]
    fn a_search_span_omits_its_query_but_carries_group_and_loads() {
        let o = observation(Kind::Span {
            capability: "search_tools".to_string(),
            outcome: Outcome::Ok,
            search: Some(Searched {
                query: Some("customer@example.com".to_string()),
                group: Some("portal".to_string()),
                empty: false,
            }),
            loaded: vec!["list_bank_connections".to_string()],
        });
        let body = batch(&[o], 2_000, numbered());
        assert_eq!(
            body["batch"][1]["body"]["metadata"],
            json!({
                "latency_ms": 250,
                "redacted": false,
                "outcome": "ok",
                "group": "portal",
                "loaded": ["list_bank_connections"],
                "empty": false
            })
        );
        assert!(body["batch"][1]["body"]["metadata"].get("query").is_none());
        assert!(!body.to_string().contains("customer@example.com"));
    }

    #[test]
    fn an_empty_search_without_its_query_says_only_that() {
        let o = observation(Kind::Span {
            capability: "search_tools".to_string(),
            outcome: Outcome::Ok,
            search: Some(Searched {
                query: None,
                group: None,
                empty: true,
            }),
            loaded: vec![],
        });
        let body = batch(&[o], 2_000, numbered());
        assert_eq!(
            body["batch"][1]["body"]["metadata"],
            json!({
                "latency_ms": 250,
                "redacted": false,
                "outcome": "ok",
                "loaded": [],
                "empty": true
            })
        );
    }

    #[test]
    fn a_generation_says_how_many_tools_it_offered() {
        let o = observation(Kind::Generation {
            model: None,
            failure: None,
            tool_calls: vec![],
            visible_tools: Some(4),
            loaded_tools: Some(vec!["run_kpi".to_string()]),
            prompt_hash: None,
            policy_hash: None,
            prompt_fragments: vec![],
            usage: None,
        });
        let body = batch(&[o], 2_000, numbered());
        assert_eq!(
            body["batch"][1]["body"]["metadata"],
            json!({
                "latency_ms": 250,
                "redacted": false,
                "status": "ok",
                "visible_tools": 4,
                "loaded_tools": ["run_kpi"]
            })
        );
    }

    #[test]
    fn a_generation_with_no_loaded_tools_omits_the_key() {
        let o = observation(Kind::Generation {
            model: None,
            failure: None,
            tool_calls: vec![],
            visible_tools: Some(2),
            loaded_tools: None,
            prompt_hash: None,
            policy_hash: None,
            prompt_fragments: vec![],
            usage: None,
        });
        let body = batch(&[o], 2_000, numbered());
        assert!(body["batch"][1]["body"]["metadata"]
            .get("loaded_tools")
            .is_none());
    }

    #[test]
    fn a_generation_exports_operational_prompt_metadata_without_customer_text() {
        use golem_core::prompt::FragmentStat;
        let o = observation(Kind::Generation {
            model: Some("anthropic.claude-test".to_string()),
            failure: None,
            tool_calls: vec![],
            visible_tools: None,
            loaded_tools: None,
            prompt_hash: Some("deadbeef".to_string()),
            policy_hash: Some("cafebabe".to_string()),
            prompt_fragments: vec![FragmentStat {
                id: "role".to_string(),
                source: "role.md".to_string(),
                bytes: 42,
                sha256: "abc123".to_string(),
            }],
            usage: None,
        });
        let body = batch(&[o], 2_000, numbered());
        let meta = &body["batch"][1]["body"]["metadata"];
        assert_eq!(meta["prompt_hash"], "deadbeef");
        assert_eq!(meta["policy_hash"], "cafebabe");
        assert_eq!(
            meta["prompt_fragments"],
            json!([{"id": "role", "source": "role.md", "bytes": 42, "sha256": "abc123"}])
        );
    }

    #[test]
    fn a_generation_exports_usage_and_cache_counters_when_present() {
        use golem_core::model::ModelUsage;
        let o = observation(Kind::Generation {
            model: Some("anthropic.claude-test".to_string()),
            failure: None,
            tool_calls: vec![],
            visible_tools: None,
            loaded_tools: None,
            prompt_hash: None,
            policy_hash: None,
            prompt_fragments: vec![],
            usage: Some(ModelUsage {
                input_tokens: 1000,
                cached_tokens: 750,
                cache_write_tokens: 120,
                output_tokens: 64,
            }),
        });
        let body = batch(&[o], 2_000, numbered());
        let gen = &body["batch"][1]["body"];
        assert_eq!(
            gen["usage"],
            json!({"input": 1000, "output": 64, "total": 1064})
        );
        assert_eq!(
            gen["usageDetails"],
            json!({
                "input": 130,
                "output": 64,
                "cache_read_input_tokens": 750,
                "cache_creation_input_tokens": 120
            })
        );
        assert_eq!(gen["metadata"]["cached_tokens"], 750);
        assert_eq!(gen["metadata"]["cache_write_tokens"], 120);
    }

    #[test]
    fn a_non_search_span_with_loaded_tools_carries_them() {
        let o = observation(Kind::Span {
            capability: "load_skill".to_string(),
            outcome: Outcome::Ok,
            search: None,
            loaded: vec!["refund-policy".to_string()],
        });
        let body = batch(&[o], 2_000, numbered());
        assert_eq!(
            body["batch"][1]["body"]["metadata"]["loaded"],
            json!(["refund-policy"])
        );
    }

    #[test]
    fn cleanup_is_an_event_without_end_time() {
        let o = observation(Kind::Unloaded {
            tools: vec![Dropped {
                tool: "run_kpi".to_string(),
                last_used_run: 1,
                idle_runs: 2,
            }],
        });
        let body = batch(&[o], 2_000, numbered());
        let event = &body["batch"][1];
        assert_eq!(event["type"], "event-create");
        let observed_body = &event["body"];
        assert_eq!(observed_body["name"], "tools_unloaded");
        assert!(observed_body.get("endTime").is_none());
        assert_eq!(
            observed_body["metadata"]["unloaded"],
            json!([{
                "tool": "run_kpi",
                "last_used_run": 1,
                "idle_runs": 2
            }])
        );
    }

    #[test]
    fn a_delegated_trace_names_its_origin() {
        let o = Observation {
            origin: Some(TraceOrigin {
                session: key(1),
                seq: Seq::from_raw(11),
            }),
            ..observation(Kind::Span {
                capability: "search".to_string(),
                outcome: Outcome::Ok,
                search: None,
                loaded: Vec::new(),
            })
        };
        let body = batch(&[o], 2_000, numbered());
        assert_eq!(
            body["batch"][0]["body"]["metadata"],
            json!({"origin_session": "7/9/1", "origin_seq": 11})
        );
    }
}
