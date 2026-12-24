use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use super::*;
use crate::capabilities::{pack_returns, MemoryPort, Registry};
use crate::journal::{JournalPort, MemoryJournal};
use crate::policies::Policy;

fn parent() -> EffectId {
    EffectId::new(
        SessionId::from_raw(1),
        EpochId::INITIAL,
        Seq::from_raw(4),
        EffectPath::root(0),
    )
}

#[test]
fn panic_synthesizes_failed_join_driven_r17() {
    let mut set = DrainSet::new();
    set.spawn(parent(), || panic!("boom"));
    let mut beats = 0u32;
    let (out, _done) = set.drain(|| beats += 1);
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].outcome, Outcome::Failed);
    assert!(beats >= 1);
}

#[test]
fn long_drain_renews_while_joining() {
    let mut set = DrainSet::new();
    set.spawn(parent(), || {
        thread::sleep(Duration::from_millis(30));
        CapabilityResult {
            effect: parent(),
            capability: CapabilityId::Search,
            outcome: Outcome::Ok,
            payload: Payload::inline_text("ok", Class::Operational),
            classification: Class::Operational,
            trust: Trust::Trusted,
            subtree: None,
            block: BlockIndex::from_raw(0),
        }
    });
    let beats = Arc::new(AtomicU32::new(0));
    let b = beats.clone();
    let (out, _) = set.drain(move || {
        b.fetch_add(1, Ordering::SeqCst);
    });
    assert_eq!(out[0].outcome, Outcome::Ok);
    assert!(beats.load(Ordering::SeqCst) >= 1);
}

#[test]
fn cancel_stops_before_next_nested_call() {
    let mut reg = Registry::new();
    reg.register(pack_returns::get_return_summary()).unwrap();
    let nested = NestedRuntime::new();
    nested.cancel();
    let program = serde_json::json!({
        "calls": [
            {"capability":"get_return_summary","args":{"year":2025}},
            {"capability":"get_return_summary","args":{"year":2024}}
        ]
    });
    let mut seen = 0u32;
    let result = run_restricted(&program, &NoScript, &ctx(&reg), &parent(), &nested, |_| {
        seen += 1;
        dispatch_direct(
            &MemoryPort,
            &reg,
            &dummy_req(),
            ctx(&reg).scope,
            &Policy::default(),
            false,
        )
    });
    assert_eq!(seen, 0);
    assert_eq!(result.capability, CapabilityId::RunCode);
}

#[test]
fn implicit_flow_refuses_untrusted_mutation() {
    let mut reg = Registry::new();
    reg.register(pack_returns::start_amendment()).unwrap();
    let program = serde_json::json!({
        "calls": [{"capability":"start_amendment","args":{},"pc_untrusted":true}]
    });
    let result = run_restricted(
        &program,
        &NoScript,
        &ctx(&reg),
        &parent(),
        &NestedRuntime::new(),
        |_| panic!("should not dispatch"),
    );
    assert_eq!(result.outcome, Outcome::Failed);
}

#[test]
fn hydrate_many_bounds_tombstones() {
    let j = MemoryJournal::new();
    let r = j
        .store_sensitive(SubjectId::from_raw(1), &[0u8; 128])
        .unwrap();
    let out = hydrate_many(
        &j,
        std::slice::from_ref(&r),
        &HydrateBounds {
            max_refs: 1,
            max_bytes: 8,
            max_concurrency: 1,
            deadline: Duration::from_millis(10),
        },
    );
    assert!(out[0].is_tombstone());
}

#[test]
fn channel_full_fails_effect() {
    let r = channel_full_fail(parent());
    assert_eq!(r.outcome, Outcome::Failed);
}

fn ok_child(req: DispatchRequest) -> CapabilityResult {
    child(req, "{}", Class::Operational, Trust::Trusted)
}

fn child(req: DispatchRequest, text: &str, class: Class, trust: Trust) -> CapabilityResult {
    CapabilityResult {
        effect: req.effect.clone(),
        capability: req.capability,
        outcome: Outcome::Ok,
        payload: Payload::inline_text(text, class),
        classification: class,
        trust,
        subtree: None,
        block: req.block,
    }
}

fn fail_child_result(req: DispatchRequest) -> CapabilityResult {
    CapabilityResult {
        outcome: Outcome::Failed,
        ..child(req, "failed", Class::Operational, Trust::Trusted)
    }
}

/// A port that replays a program written as JSON steps, so these tests pin
/// the core's rules without a sandbox.
///
/// Steps are `{"call": name, "args": {...}}`, `{"print": text}` and
/// `{"raise": text}`. The value is every call's result, in order. A port that
/// honours aborts stops at the first; `Ignore` keeps going, as a hostile
/// guest would.
struct Replay {
    ignore_aborts: bool,
}

impl ScriptPort for Replay {
    fn run(&self, source: &str, host: &mut dyn ScriptHost) -> ScriptRun {
        let steps: Vec<serde_json::Value> = serde_json::from_str(source).unwrap();
        let mut values = Vec::new();
        let mut stdout = String::new();
        for step in steps {
            if let Some(text) = step.get("print").and_then(|t| t.as_str()) {
                stdout.push_str(text);
            } else if let Some(text) = step.get("raise").and_then(|t| t.as_str()) {
                return ScriptRun {
                    result: Err(text.into()),
                    stdout,
                };
            } else {
                let name = step["call"].as_str().unwrap();
                let args = step.get("args").cloned().unwrap_or(serde_json::json!({}));
                match host.call(name, args) {
                    Ok(v) => values.push(v),
                    Err(ScriptAbort(why)) if !self.ignore_aborts => {
                        return ScriptRun {
                            result: Err(why),
                            stdout,
                        };
                    }
                    Err(ScriptAbort(why)) => values.push(serde_json::json!({ "aborted": why })),
                }
            }
        }
        ScriptRun {
            result: Ok(serde_json::Value::Array(values)),
            stdout,
        }
    }
}

fn run_with(
    reg: &Registry,
    ctx: &NestedContext<'_>,
    steps: serde_json::Value,
    nested: &NestedRuntime,
    on_child: impl FnMut(DispatchRequest) -> CapabilityResult,
) -> CapabilityResult {
    let _ = reg;
    run_restricted(
        &serde_json::json!({ "program": steps.to_string() }),
        &Replay {
            ignore_aborts: false,
        },
        ctx,
        &parent(),
        nested,
        on_child,
    )
}

fn run_steps(
    reg: &Registry,
    steps: serde_json::Value,
    on_child: impl FnMut(DispatchRequest) -> CapabilityResult,
) -> CapabilityResult {
    run_with(reg, &ctx(reg), steps, &NestedRuntime::new(), on_child)
}

fn payload_text(r: &CapabilityResult) -> String {
    match &r.payload {
        Payload::Inline { bytes, .. } => String::from_utf8_lossy(bytes).into_owned(),
        other => panic!("expected inline payload, got {other:?}"),
    }
}

fn payload_json(r: &CapabilityResult) -> serde_json::Value {
    serde_json::from_str(&payload_text(r)).unwrap()
}

#[test]
fn script_returns_value_and_stdout() {
    let reg = Registry::new();
    let r = run_steps(&reg, serde_json::json!([{"print": "owed 880"}]), |_| {
        panic!("must not dispatch")
    });
    assert_eq!(r.outcome, Outcome::Ok);
    assert_eq!(r.capability, CapabilityId::RunCode);
    let v = payload_json(&r);
    assert_eq!(v["ok"], true);
    assert_eq!(v["value"], serde_json::json!([]));
    assert_eq!(v["stdout"], "owed 880");
    assert_eq!(
        r.trust,
        Trust::Trusted,
        "a program that read nothing stays trusted"
    );
}

#[test]
fn script_error_fails_and_keeps_output() {
    let reg = Registry::new();
    let r = run_steps(
        &reg,
        serde_json::json!([{"print": "before"}, {"raise": "ZeroDivisionError: division by zero"}]),
        |_| panic!("must not dispatch"),
    );
    assert_eq!(r.outcome, Outcome::Failed);
    let v = payload_json(&r);
    assert_eq!(v["ok"], false);
    assert_eq!(v["error"], "ZeroDivisionError: division by zero");
    assert_eq!(v["stdout"], "before");
}

#[test]
fn script_calls_are_nested_children_in_order() {
    let mut reg = Registry::new();
    reg.register(pack_returns::get_return_summary()).unwrap();
    reg.register(pack_returns::compare_years()).unwrap();
    let mut seen = Vec::new();
    let r = run_steps(
        &reg,
        serde_json::json!([
            {"call": "get_return_summary", "args": {"year": 2025}},
            {"call": "compare_years", "args": {"left": 2025, "right": 2024}}
        ]),
        |req| {
            assert!(req.nested && req.initiator_is_model);
            seen.push((req.capability, req.effect.path.clone(), req.args.clone()));
            child(req, r#"{"total": 7}"#, Class::Operational, Trust::Trusted)
        },
    );
    assert_eq!(r.outcome, Outcome::Ok);
    assert_eq!(seen.len(), 2);
    assert_eq!(seen[0].0, CapabilityId::GetReturnSummary);
    assert_eq!(seen[0].1, parent().path.child(0));
    assert_eq!(seen[0].2, serde_json::json!({"year": 2025}));
    assert_eq!(seen[1].1, parent().path.child(1));
    let v = payload_json(&r);
    assert_eq!(v["value"][0], serde_json::json!({"ok": true, "total": 7}));
    assert_eq!(
        v["calls"],
        serde_json::json!([
            {"capability": "get_return_summary", "outcome": "ok", "child": 0},
            {"capability": "compare_years", "outcome": "ok", "child": 1}
        ])
    );
}

#[test]
fn script_list_payloads_are_items_and_text_is_text() {
    let mut reg = Registry::new();
    reg.register(pack_returns::get_return_summary()).unwrap();
    let mut n = 0;
    let r = run_steps(
        &reg,
        serde_json::json!([
            {"call": "get_return_summary", "args": {}},
            {"call": "get_return_summary", "args": {}}
        ]),
        |req| {
            n += 1;
            let text = if n == 1 { "[1, 2]" } else { "plain words" };
            child(req, text, Class::Operational, Trust::Trusted)
        },
    );
    let v = payload_json(&r);
    assert_eq!(
        v["value"][0],
        serde_json::json!({"ok": true, "items": [1, 2]})
    );
    assert_eq!(
        v["value"][1],
        serde_json::json!({"ok": true, "text": "plain words"})
    );
}

#[test]
fn script_refuses_eval_and_quality_signal_by_aborting() {
    let reg = Registry::new();
    for name in ["eval", "quality_signal"] {
        let r = run_steps(
            &reg,
            serde_json::json!([{"call": name, "args": {"code": "1"}}]),
            |_| panic!("must not dispatch"),
        );
        assert_eq!(r.outcome, Outcome::Failed);
        assert!(
            payload_text(&r).contains("model cannot write quality or eval"),
            "{}",
            payload_text(&r)
        );
    }
}

/// Once aborted, the program is over: a guest that swallows the abort and
/// calls again reaches nothing, and its own result is discarded.
#[test]
fn script_abort_is_final_even_when_the_guest_ignores_it() {
    let mut reg = Registry::new();
    reg.register(pack_returns::start_amendment()).unwrap();
    reg.register(pack_returns::get_return_summary()).unwrap();
    let mut seen = Vec::new();
    let steps = serde_json::json!([
        {"call": "start_amendment", "args": {"year": 2025}},
        {"call": "get_return_summary", "args": {"year": 2025}}
    ]);
    let r = run_restricted(
        &serde_json::json!(steps.to_string()),
        &Replay {
            ignore_aborts: true,
        },
        &ctx(&reg),
        &parent(),
        &NestedRuntime::new(),
        |req| {
            seen.push(req.capability);
            fail_child_result(req)
        },
    );
    assert_eq!(seen, [CapabilityId::StartAmendment]);
    assert_eq!(r.outcome, Outcome::Failed);
    assert_eq!(
        payload_json(&r)["calls"],
        serde_json::json!([{"capability": "start_amendment", "outcome": "mutation_aborted", "child": 0}]),
        "the journal records the call that ran, not the ones the guest tried after"
    );
}

#[test]
fn script_cancel_stops_before_the_next_call() {
    let mut reg = Registry::new();
    reg.register(pack_returns::get_return_summary()).unwrap();
    let nested = NestedRuntime::new();
    let mut seen = 0u32;
    let r = run_with(
        &reg,
        &ctx(&reg),
        serde_json::json!([
            {"call": "get_return_summary", "args": {"year": 2025}},
            {"call": "get_return_summary", "args": {"year": 2024}}
        ]),
        &nested,
        |req| {
            seen += 1;
            nested.cancel();
            ok_child(req)
        },
    );
    assert_eq!(seen, 1);
    assert_eq!(r.outcome, Outcome::Failed);
    assert!(payload_text(&r).contains("stopped"));
}

#[test]
fn script_call_budget_stops_the_program() {
    let mut reg = Registry::new();
    reg.register(pack_returns::get_return_summary()).unwrap();
    let steps: Vec<_> = (0..=DEFAULT_MAX_CALLS)
        .map(|_| serde_json::json!({"call": "get_return_summary", "args": {}}))
        .collect();
    let mut seen = 0u32;
    let r = run_steps(&reg, serde_json::json!(steps), |req| {
        seen += 1;
        ok_child(req)
    });
    assert_eq!(seen, DEFAULT_MAX_CALLS);
    assert_eq!(r.outcome, Outcome::Failed);
    assert!(payload_text(&r).contains("max_capability_calls"));
}

#[test]
fn script_unknown_non_composable_and_positional_calls_are_values() {
    let mut reg = Registry::new();
    reg.register(crate::capabilities::ask_user()).unwrap();
    reg.register(pack_returns::get_return_summary()).unwrap();
    let r = run_steps(
        &reg,
        serde_json::json!([
            {"call": "not_a_capability", "args": {}},
            {"call": "ask_user", "args": {"prompt": "hi"}},
            {"call": "run_code", "args": {}},
            {"call": "get_return_summary", "args": [2025]}
        ]),
        |_| panic!("must not dispatch"),
    );
    assert_eq!(r.outcome, Outcome::Ok, "the program handled every refusal");
    let v = payload_json(&r);
    assert_eq!(v["value"][0]["text"], "unknown capability");
    assert_eq!(v["value"][1]["text"], "not composable");
    assert_eq!(v["value"][2]["text"], "unknown capability");
    assert_eq!(
        v["value"][3]["text"],
        "capabilities take keyword arguments only"
    );
}

#[test]
fn script_sees_only_composable_capabilities() {
    struct Names;
    impl ScriptPort for Names {
        fn run(&self, _: &str, host: &mut dyn ScriptHost) -> ScriptRun {
            ScriptRun {
                result: Ok(serde_json::json!(host.capabilities())),
                stdout: String::new(),
            }
        }
    }
    let mut reg = Registry::new();
    reg.register(crate::capabilities::ask_user()).unwrap();
    reg.register(pack_returns::get_return_summary()).unwrap();
    let r = run_restricted(
        &serde_json::json!("names"),
        &Names,
        &ctx(&reg),
        &parent(),
        &NestedRuntime::new(),
        |_| panic!("must not dispatch"),
    );
    assert_eq!(
        payload_json(&r)["value"],
        serde_json::json!(["get_return_summary"])
    );
}

#[test]
fn script_failed_read_is_a_value_and_failed_mutation_aborts() {
    let mut reg = Registry::new();
    reg.register(crate::capabilities::pack_workspace::read_files())
        .unwrap();
    reg.register(crate::capabilities::pack_workspace::apply_patch())
        .unwrap();
    let mut seen = Vec::new();
    let r = run_steps(
        &reg,
        serde_json::json!([
            {"call": "read_files", "args": {}},
            {"call": "apply_patch", "args": {}},
            {"call": "read_files", "args": {}}
        ]),
        |req| {
            seen.push(req.capability);
            fail_child_result(req)
        },
    );
    assert_eq!(seen, [CapabilityId::ReadFiles, CapabilityId::ApplyPatch]);
    assert_eq!(r.outcome, Outcome::Failed);
    assert!(payload_text(&r).contains("mutation_aborted"));
}

#[test]
fn script_revoked_refuses_reads_as_values_and_aborts_mutations() {
    let mut reg = Registry::new();
    reg.register(pack_returns::get_return_summary()).unwrap();
    reg.register(pack_returns::start_amendment()).unwrap();
    let mut revoked = ctx(&reg);
    revoked.revoked = true;
    let r = run_with(
        &reg,
        &revoked,
        serde_json::json!([
            {"call": "get_return_summary", "args": {}},
            {"call": "start_amendment", "args": {}}
        ]),
        &NestedRuntime::new(),
        |_| panic!("revoked must not dispatch"),
    );
    assert_eq!(r.outcome, Outcome::Failed);
    assert!(payload_text(&r).contains("refused"));
}

/// The implicit flow a per-value label misses: `if untrusted: mutate()`.
/// The mutation's arguments are clean, but the decision to make it was not.
#[test]
fn script_untrusted_read_refuses_a_later_mutation() {
    let mut reg = Registry::new();
    reg.register(crate::capabilities::pack_knowledge::search_help())
        .unwrap();
    reg.register(pack_returns::start_amendment()).unwrap();
    let mut seen = Vec::new();
    let r = run_steps(
        &reg,
        serde_json::json!([
            {"call": "search_help", "args": {"query": "amend"}},
            {"call": "start_amendment", "args": {"year": 2025}}
        ]),
        |req| {
            seen.push(req.capability);
            ok_child(req)
        },
    );
    assert_eq!(seen, [CapabilityId::SearchHelp]);
    assert_eq!(r.outcome, Outcome::Failed);
    assert!(payload_text(&r).contains("refused"));
    assert_eq!(r.trust, Trust::Untrusted);
}

/// A program cannot be paused for a question, so a scoped capability is
/// refused inside one even when nothing untrusted has been read.
#[test]
fn a_program_cannot_call_a_scoped_capability_in_a_clean_session() {
    let p = |s| ArgPointer::parse(s).unwrap();
    let mut reg = Registry::new();
    reg.register(
        crate::capabilities::pack_workspace::apply_patch()
            .approval(Approval::AskOrAuto)
            .scope(ScopeRule::Entity {
                kind: vec![],
                record: vec![p("/id")],
            }),
    )
    .unwrap();
    reg.register(
        crate::capabilities::DeclBuilder::new(CapabilityId::Search)
            .initiator(Initiator::Either)
            .egress(true)
            .approval(Approval::AskOrAuto)
            .scope(ScopeRule::Domain { url: p("/url") }),
    )
    .unwrap();

    let fetch = run_steps(
        &reg,
        serde_json::json!([{"call": "search", "args": {"url": "https://example.com/"}}]),
        |_| panic!("a scoped fetch ran inside a program"),
    );
    assert_eq!(fetch.outcome, Outcome::Ok, "a refused fetch is a value");
    assert_eq!(payload_json(&fetch)["value"][0]["ok"], false);

    let write = run_steps(
        &reg,
        serde_json::json!([{"call": "apply_patch", "args": {"id": "a", "patch": "..."}}]),
        |_| panic!("a scoped write ran inside a program"),
    );
    assert_eq!(write.outcome, Outcome::Failed, "a refused write aborts");
    assert!(payload_text(&write).contains("refused"));

    for capability in ["search", "apply_patch"] {
        let calls = serde_json::json!({
            "calls": [{"capability": capability, "args": {"id": "a", "url": "https://example.com/"}}]
        });
        let flat = run_restricted(
            &calls,
            &NoScript,
            &ctx(&reg),
            &parent(),
            &NestedRuntime::new(),
            |_| panic!("a scoped {capability} ran from a call list"),
        );
        assert_eq!(flat.outcome, Outcome::Failed, "{capability}");
    }
}

#[test]
fn script_trusted_read_then_mutation_is_allowed() {
    let mut reg = Registry::new();
    reg.register(crate::capabilities::pack_workspace::read_files())
        .unwrap();
    reg.register(crate::capabilities::pack_workspace::apply_patch())
        .unwrap();
    let mut seen = Vec::new();
    let r = run_steps(
        &reg,
        serde_json::json!([
            {"call": "read_files", "args": {"glob": "src/*.rs"}},
            {"call": "apply_patch", "args": {"patch": "..."}}
        ]),
        |req| {
            seen.push(req.capability);
            ok_child(req)
        },
    );
    assert_eq!(seen, [CapabilityId::ReadFiles, CapabilityId::ApplyPatch]);
    assert_eq!(r.outcome, Outcome::Ok);
    assert_eq!(r.trust, Trust::Trusted);
}

#[test]
fn script_tainted_parent_refuses_mutation() {
    let mut reg = Registry::new();
    reg.register(pack_returns::start_amendment()).unwrap();
    let mut tainted = ctx(&reg);
    tainted.pc_label = FlowLabel::new(Class::CustomerContent, Trust::Untrusted);
    let r = run_with(
        &reg,
        &tainted,
        serde_json::json!([{"call": "start_amendment", "args": {}}]),
        &NestedRuntime::new(),
        |_| panic!("untrusted parent must not dispatch mutation"),
    );
    assert_eq!(r.outcome, Outcome::Failed);
    assert_eq!(r.trust, Trust::Untrusted);
}

/// A child's declared class reaches the program even when the adapter
/// under-labels, and then keeps sensitive data out of operational sinks.
#[test]
fn script_stamps_children_so_the_class_rule_can_fire() {
    let mut reg = Registry::new();
    reg.register(pack_returns::get_return_summary()).unwrap();
    reg.register(crate::capabilities::pack_knowledge::search_docs())
        .unwrap();
    let mut reached = Vec::new();
    let r = run_steps(
        &reg,
        serde_json::json!([
            {"call": "get_return_summary", "args": {"year": 2025}},
            {"call": "search_docs", "args": {"query": "anything"}}
        ]),
        |req| {
            reached.push(req.capability);
            ok_child(req)
        },
    );
    assert_eq!(
        reached,
        [CapabilityId::GetReturnSummary],
        "sensitive return data reached an operational capability"
    );
    assert_eq!(r.outcome, Outcome::Ok, "a refused read is a value");
    assert_eq!(payload_json(&r)["value"][1]["text"], "refused");
    assert_eq!(r.classification, Class::Sensitive);
}

/// What a program says about data carries that data's label, error or not.
#[test]
fn script_error_text_carries_the_label() {
    let mut reg = Registry::new();
    reg.register(pack_returns::get_return_summary()).unwrap();
    let r = run_steps(
        &reg,
        serde_json::json!([
            {"call": "get_return_summary", "args": {}},
            {"raise": "KeyError: 'IDENTIFIER CANARY BLUEBIRD'"}
        ]),
        |req| {
            child(
                req,
                r#"{"synthetic_id": "IDENTIFIER CANARY BLUEBIRD"}"#,
                Class::Sensitive,
                Trust::Trusted,
            )
        },
    );
    assert_eq!(r.outcome, Outcome::Failed);
    assert_eq!(r.classification, Class::Sensitive);
    assert_eq!(r.payload.class(), Class::Sensitive);
}

#[test]
fn script_output_is_bounded() {
    let reg = Registry::new();
    let big = "x".repeat(MAX_OUTPUT * 2);
    let r = run_steps(&reg, serde_json::json!([{"print": big}]), |_| {
        panic!("must not dispatch")
    });
    let text = payload_text(&r);
    assert!(text.len() <= MAX_OUTPUT, "{}", text.len());
    assert_eq!(payload_json(&r)["truncated"], true);

    let escaped = "\"\n\u{1}".repeat(MAX_OUTPUT);
    let r = run_steps(&reg, serde_json::json!([{"print": escaped}]), |_| {
        panic!("must not dispatch")
    });
    let text = payload_text(&r);
    assert!(
        text.len() <= MAX_OUTPUT,
        "escapes grew it to {}",
        text.len()
    );
    assert_eq!(payload_json(&r)["truncated"], true);
}

/// `records` is `call` under the same rules, returning the payload's text.
#[test]
fn script_records_returns_payload_text_under_the_same_rules() {
    struct Records;
    impl ScriptPort for Records {
        fn run(&self, _: &str, host: &mut dyn ScriptHost) -> ScriptRun {
            let read = host.records("get_return_summary", serde_json::json!({"year": 1}));
            let unknown = host.records("compare_years", serde_json::json!({}));
            let eval = host.records("eval", serde_json::json!({}));
            ScriptRun {
                result: Ok(serde_json::json!([
                    String::from_utf8(read.unwrap().unwrap()).unwrap(),
                    unknown.unwrap().unwrap_err(),
                    eval.is_err(),
                ])),
                stdout: String::new(),
            }
        }
    }
    let mut reg = Registry::new();
    reg.register(pack_returns::get_return_summary()).unwrap();
    let r = run_restricted(
        &serde_json::json!("records"),
        &Records,
        &ctx(&reg),
        &parent(),
        &NestedRuntime::new(),
        |req| child(req, r#"[{"a": 1}]"#, Class::Operational, Trust::Trusted),
    );
    // The abort wins over whatever the port returned.
    assert_eq!(r.outcome, Outcome::Failed);
    assert!(payload_text(&r).contains("model cannot write quality or eval"));
    assert_eq!(
        r.classification,
        Class::Sensitive,
        "the read was still joined"
    );
}

#[test]
fn no_script_fails_closed() {
    let reg = Registry::new();
    let r = run_restricted(
        &serde_json::json!("1 + 1"),
        &NoScript,
        &ctx(&reg),
        &parent(),
        &NestedRuntime::new(),
        |_| panic!("must not dispatch"),
    );
    assert_eq!(r.outcome, Outcome::Failed);
    assert!(payload_text(&r).contains("no script runtime is configured"));
}

fn dummy_req() -> DispatchRequest {
    DispatchRequest {
        effect: parent(),
        capability: CapabilityId::GetReturnSummary,
        args: serde_json::json!({}),
        initiator_is_model: true,
        nested: true,
        pc_label: FlowLabel::operational_trusted(),
        arg_label: FlowLabel::operational_trusted(),
        classification_ceiling: Class::Sensitive,
        mutating: false,
        block: BlockIndex::from_raw(0),
    }
}

/// A clean-context program: nothing untrusted read, no authority facts.
fn ctx(registry: &Registry) -> NestedContext<'_> {
    NestedContext {
        registry,
        policy: POLICY.get_or_init(Policy::default),
        scope: SCOPE.get_or_init(|| {
            TrustedScope::resolve(
                TenantId::from_raw(1),
                SubjectId::from_raw(1),
                SessionId::from_raw(1),
                Vec::new(),
                0,
            )
        }),
        pc_label: FlowLabel::operational_trusted(),
        revoked: false,
        max_calls: DEFAULT_MAX_CALLS,
    }
}

static POLICY: std::sync::OnceLock<Policy> = std::sync::OnceLock::new();
static SCOPE: std::sync::OnceLock<TrustedScope> = std::sync::OnceLock::new();
