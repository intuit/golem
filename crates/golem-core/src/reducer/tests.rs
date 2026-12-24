use super::*;

fn key() -> SessionKey {
    SessionKey::new(
        TenantId::from_raw(1),
        SubjectId::from_raw(2),
        SessionId::from_raw(3),
    )
}

fn ev(seq: u64, body: EventBody) -> JournalEvent {
    JournalEvent {
        event_id: EventId::from_raw(seq as u128),
        key: key(),
        seq: Seq::from_raw(seq),
        epoch: EpochId::INITIAL,
        fence: Some(Fence::from_raw(1)),
        injected_at_boundary: None,
        timestamp_ms: None,
        body,
    }
}

fn user(text: &str, interrupt: bool, id: u128) -> EventBody {
    EventBody::UserMessage {
        text: Payload::inline_text(text, Class::CustomerContent),
        interrupt,
        client_msg_id: ClientMsgId::from_raw(id),
        source: EventSource::Transport,
        attachments: vec![],
    }
}

/// The session flow label only ever moves toward less trusted and more
/// sensitive. A clean result arriving after a dirty one must not launder it.
#[test]
fn flow_label_joins_result_labels_and_never_declassifies() {
    fn result(seq: u64, class: Class, trust: Trust) -> JournalEvent {
        ev(
            seq,
            EventBody::CapabilityResult {
                effect: EffectId::new(
                    key().session,
                    EpochId::INITIAL,
                    Seq::from_raw(seq),
                    EffectPath::root(0),
                ),
                capability: CapabilityId::Search,
                outcome: Outcome::Ok,
                payload: Payload::inline_text("x", class),
                classification: class,
                trust,
                subtree: None,
                loads: Vec::new(),
                block: BlockIndex::from_raw(0),
                refused: false,
            },
        )
    }

    let s = State::new(key(), 8, 8);
    assert_eq!(s.flow, FlowLabel::operational_trusted());

    let (s, _) = reduce(&s, &result(1, Class::CustomerContent, Trust::Untrusted));
    assert_eq!(
        s.flow,
        FlowLabel::new(Class::CustomerContent, Trust::Untrusted)
    );

    let (s, _) = reduce(&s, &result(2, Class::Operational, Trust::Trusted));
    assert_eq!(
        s.flow,
        FlowLabel::new(Class::CustomerContent, Trust::Untrusted)
    );
}

#[test]
fn capability_result_is_authoritative_r16() {
    let s = State::new(key(), 8, 16);
    let effect = EffectId::new(
        key().session,
        EpochId::INITIAL,
        Seq::from_raw(2),
        EffectPath::root(0),
    );
    let (s, _) = reduce(
        &s,
        &ev(
            2,
            EventBody::CapabilityResult {
                effect: effect.clone(),
                capability: CapabilityId::Search,
                outcome: Outcome::Failed,
                payload: Payload::inline_text("no", Class::Operational),
                classification: Class::Operational,
                trust: Trust::Trusted,
                subtree: None,
                loads: Vec::new(),
                block: BlockIndex::from_raw(0),
                refused: false,
            },
        ),
    );
    assert_eq!(
        s.results.get(&super::effect_key(&effect)),
        Some(&Outcome::Failed)
    );
}

#[test]
fn invoke_and_authz_revoked_are_core_kinds() {
    let s = State::new(key(), 8, 16);
    let (s, _) = reduce(
        &s,
        &ev(
            1,
            EventBody::AuthzRevoked {
                reason: "grant_removed".into(),
            },
        ),
    );
    assert!(s.revoked);
    let (s, effects) = reduce(
        &s,
        &ev(
            2,
            EventBody::Invoke {
                capability: CapabilityId::FileAmendment,
                args: serde_json::json!({}),
                client_msg_id: ClientMsgId::from_raw(9),
            },
        ),
    );
    assert!(s.revoked);
    assert!(!effects.is_empty());
}

#[test]
fn probabilistic_signal_never_hard_gates_r26() {
    let s = State::new(key(), 8, 16);
    let (s, effects) = reduce(
        &s,
        &ev(
            3,
            EventBody::QualitySignal(QualitySignal {
                source: SourceId::from_raw(1),
                method: MethodId::from_raw(1),
                method_version: 1,
                applies_through: Seq::from_raw(3),
                evidence: EvidenceRef::Artifact(ArtifactId::from_raw(1)),
                signal_kind: SignalKind::Probabilistic,
                confidence: Some(0.99),
                classification: Class::Operational,
                axis: QualityAxis::Correctness,
                passed: true,
            }),
        ),
    );
    assert!(!effects
        .iter()
        .any(|e| matches!(e, Effect::EmitTerminal { .. })));
    assert_eq!(s.snapshot().correctness, AxisStatus::Soft);
    assert!(!s.snapshot().hard_fail());
}

#[test]
fn hard_validator_can_suspend() {
    let s = State::new(key(), 8, 16);
    let (s, effects) = reduce(
        &s,
        &ev(
            4,
            EventBody::QualitySignal(QualitySignal {
                source: SourceId::from_raw(2),
                method: MethodId::from_raw(2),
                method_version: 1,
                applies_through: Seq::from_raw(4),
                evidence: EvidenceRef::Artifact(ArtifactId::from_raw(2)),
                signal_kind: SignalKind::Hard,
                confidence: None,
                classification: Class::Operational,
                axis: QualityAxis::Correctness,
                passed: false,
            }),
        ),
    );
    assert!(effects.iter().any(|e| matches!(
        e,
        Effect::EmitTerminal {
            disposition: Terminal::Suspended {
                cause: SuspendCause::Validation,
                ..
            }
        }
    )));
    assert_eq!(s.snapshot().correctness, AxisStatus::Fail);
}

#[test]
fn snapshot_replay_equality() {
    let s = State::new(key(), 8, 16);
    let evs = [
        ev(
            1,
            EventBody::QualitySignal(QualitySignal {
                source: SourceId::from_raw(1),
                method: MethodId::from_raw(1),
                method_version: 1,
                applies_through: Seq::from_raw(1),
                evidence: EvidenceRef::Artifact(ArtifactId::from_raw(1)),
                signal_kind: SignalKind::Hard,
                confidence: None,
                classification: Class::Operational,
                axis: QualityAxis::Progress,
                passed: true,
            }),
        ),
        ev(
            2,
            EventBody::UserMessage {
                text: Payload::inline_text("hi", Class::CustomerContent),
                interrupt: false,
                client_msg_id: ClientMsgId::from_raw(1),
                source: EventSource::Transport,
                attachments: vec![],
            },
        ),
    ];
    let mut a = s.clone();
    for e in &evs {
        a = reduce(&a, e).0;
    }
    let mut b = s;
    for e in &evs {
        b = reduce(&b, e).0;
    }
    assert_eq!(a.snapshot(), b.snapshot());
}

#[test]
fn budget_reserved_is_durable() {
    let s = State::new(key(), 8, 16);
    let hint = ChildHint::from_raw(7);
    let (s, _) = reduce(
        &s,
        &ev(
            5,
            EventBody::BudgetReserved {
                child_hint: hint,
                allowance: BudgetAllowance::new(4, 8),
            },
        ),
    );
    assert_eq!(
        s.reservations.get(&hint.raw()).map(|a| a.model_calls),
        Some(4)
    );
}

#[test]
fn user_message_starts_run_and_exposes() {
    let s = State::new(key(), 8, 16);
    let (s, effects) = reduce(
        &s,
        &ev(
            1,
            EventBody::UserMessage {
                text: Payload::inline_text("go", Class::CustomerContent),
                interrupt: false,
                client_msg_id: ClientMsgId::from_raw(2),
                source: EventSource::Transport,
                attachments: vec![],
            },
        ),
    );
    assert!(s.exposed);
    assert!(effects
        .iter()
        .any(|e| matches!(e, Effect::CallModel { .. })));
}

#[test]
fn checkpoint_mismatch_is_detectable() {
    let s = State::new(key(), 8, 16);
    assert!(!verify_checkpoint(
        &s,
        crate::types::ContentDigest::from_bytes([9; 32])
    ));
    assert!(verify_checkpoint(&s, s.digest()));
}

fn effect() -> EffectId {
    EffectId::new(
        key().session,
        EpochId::INITIAL,
        Seq::from_raw(2),
        EffectPath::root(0),
    )
}

/// An `Ok` result for a call that was dispatched in the foreground.
fn ok_result(effect: EffectId, capability: CapabilityId) -> EventBody {
    EventBody::CapabilityResult {
        effect,
        capability,
        outcome: Outcome::Ok,
        payload: Payload::inline_text("{}", Class::Operational),
        classification: Class::Operational,
        trust: Trust::Trusted,
        subtree: None,
        loads: Vec::new(),
        block: BlockIndex::from_raw(0),
        refused: false,
    }
}

fn signal(axis: QualityAxis, kind: SignalKind, passed: bool, through: u64) -> QualitySignal {
    QualitySignal {
        source: SourceId::from_raw(1),
        method: MethodId::from_raw(1),
        method_version: 1,
        applies_through: Seq::from_raw(through),
        evidence: EvidenceRef::Artifact(ArtifactId::from_raw(1)),
        signal_kind: kind,
        confidence: None,
        classification: Class::Operational,
        axis,
        passed,
    }
}

/// A failure does not expire. `max_signal_age` bounds how long a *pending*
/// validator may lag (`docs/architecture/quality.md`, "Staleness"), not how
/// long a verdict counts. Ageing every signal by journal distance turned a
/// correctness `Fail` into `Stale` nine rows later, and `hard_gate` reads
/// `hard_fail`, which only `Fail` trips — so the gate opened on its own.
#[test]
fn an_old_failure_still_gates() {
    let mut s = State::new(key(), 8, 8);
    s.signals
        .push(signal(QualityAxis::Correctness, SignalKind::Hard, false, 1));
    s.quality_through = Seq::from_raw(1 + s.max_signal_age * 10);
    let snap = project_quality(&s);
    assert_eq!(snap.correctness, AxisStatus::Fail);
    assert!(snap.hard_fail());
    assert_eq!(
        snap.safety,
        AxisStatus::Unknown,
        "an axis with no signal has nothing to be stale about"
    );
}

#[test]
fn remaining_event_kinds_fold() {
    let mut s = State::new(key(), 8, 16);
    let pin = EpochPin {
        bundle: BundleHash::from_bytes([1; 32]),
        resolution: ResolutionHash::from_bytes([2; 32]),
        runtime: RuntimeCompatId::current(),
        assignment: None,
        experiment_key: None,
        config_fallback: false,
        build_id: "b".into(),
        resolved_model: "m".into(),
    };
    let bodies = [
        EventBody::Epoch { pin: pin.clone() },
        EventBody::Invoke {
            capability: CapabilityId::Search,
            args: serde_json::json!({}),
            client_msg_id: ClientMsgId::from_raw(20),
        },
        EventBody::UserMessage {
            text: Payload::inline_text("stop", Class::CustomerContent),
            interrupt: true,
            client_msg_id: ClientMsgId::from_raw(21),
            source: EventSource::Transport,
            attachments: vec![],
        },
        EventBody::Approval {
            gate_id: GateId::from_raw(1),
            approved: true,
            note: None,
            remember: None,
            by: Approver::Principal,
            client_msg_id: ClientMsgId::from_raw(22),
        },
        EventBody::Approval {
            gate_id: GateId::from_raw(1),
            approved: false,
            note: Some("no".into()),
            remember: None,
            by: Approver::Principal,
            client_msg_id: ClientMsgId::from_raw(23),
        },
        EventBody::Cancel {
            client_msg_id: ClientMsgId::from_raw(24),
        },
        EventBody::Revert {
            to_seq: Seq::from_raw(1),
            client_msg_id: ClientMsgId::from_raw(25),
        },
        EventBody::Fork {
            parent: key(),
            at_seq: Seq::from_raw(1),
            bundle_inherited: true,
        },
        EventBody::ToolCall {
            effect: effect(),
            capability: CapabilityId::Search,
            block: BlockIndex::from_raw(0),
            args: serde_json::json!({}),
            pc_label: FlowLabel::operational_trusted(),
        },
        EventBody::CapabilityResult {
            effect: effect(),
            capability: CapabilityId::RunCode,
            outcome: Outcome::Failed,
            payload: Payload::inline_text("x", Class::Operational),
            classification: Class::Operational,
            trust: Trust::Trusted,
            subtree: None,
            loads: Vec::new(),
            block: BlockIndex::from_raw(0),
            refused: false,
        },
        EventBody::BackgroundResult {
            effect: effect(),
            capability: CapabilityId::Search,
            outcome: Outcome::Ok,
            payload: Payload::inline_text("x", Class::Operational),
            classification: Class::Operational,
            trust: Trust::Trusted,
            subtree: None,
        },
        EventBody::ModelTextBlock {
            block: 0,
            text: Payload::inline_text("tok", Class::Operational),
            source: EventSource::Model,
            model: None,
        },
        EventBody::ModelInterrupted {
            cause: InterruptCause::User,
        },
        EventBody::Budget {
            budget_kind: BudgetKind::ModelCalls,
            remaining: 3,
        },
        EventBody::Budget {
            budget_kind: BudgetKind::Tokens,
            remaining: 1,
        },
        EventBody::QualitySignal(signal(QualityAxis::Safety, SignalKind::Hard, true, 10)),
        EventBody::QualitySignal(signal(QualityAxis::Progress, SignalKind::Hard, true, 11)),
        EventBody::QualitySignal(signal(QualityAxis::Budget, SignalKind::Hard, true, 12)),
        EventBody::QualitySignal(signal(QualityAxis::Latency, SignalKind::Hard, true, 13)),
        EventBody::QualitySignal(signal(
            QualityAxis::UserCorrection,
            SignalKind::Hard,
            true,
            14,
        )),
        EventBody::QualitySignal(signal(QualityAxis::Correctness, SignalKind::Hard, true, 99)),
        EventBody::Checkpoint {
            at_seq: Seq::from_raw(1),
            state_digest: ContentDigest::from_bytes([0; 32]),
        },
        EventBody::DeliveryAck {
            event_id: EventId::from_raw(1),
            result: DeliveryResult::Confirmed,
        },
        EventBody::ApprovalRequired {
            gate_id: GateId::from_raw(2),
            effect: effect(),
            capability: CapabilityId::ApplyPatch,
            mode: Approval::Ask,
            offers: None,
        },
        EventBody::GrantRevoked {
            capability: CapabilityId::ApplyPatch,
            scope: GrantScope::Record {
                kind: vec![],
                record: vec!["\"1042\"".into()],
            },
            client_msg_id: ClientMsgId::from_raw(26),
        },
        EventBody::ToolBackgrounded {
            effect: effect(),
            client_msg_id: ClientMsgId::from_raw(1),
        },
        EventBody::Terminal {
            disposition: Terminal::Achieved,
            counters: RunCounters::default(),
        },
        EventBody::Artifact {
            artifact_id: ArtifactId::from_raw(1),
            supersedes: None,
            payload: Payload::inline_text("a", Class::Operational),
        },
        EventBody::Compaction {
            through: Seq::from_raw(1),
        },
        EventBody::KnowledgeRecalled {
            recalled: crate::knowledge::Recalled::default(),
            digest: ContentDigest::digest(b""),
        },
        EventBody::TimerFired { name: "n".into() },
    ];
    for (i, body) in bodies.into_iter().enumerate() {
        s = reduce(&s, &ev(u64::try_from(i + 10).unwrap(), body)).0;
    }
    let (dup, effects) = reduce(
        &s,
        &ev(
            80,
            EventBody::Cancel {
                client_msg_id: ClientMsgId::from_raw(24),
            },
        ),
    );
    assert!(effects.is_empty());
    assert_eq!(dup.seq, Seq::from_raw(80));
}

#[test]
fn budget_exhaustion_and_revoked_boundary() {
    let mut s = State::new(key(), 3, 1);
    s.model_calls_left = 0;
    let (_, effects) = reduce(
        &s,
        &ev(
            1,
            EventBody::UserMessage {
                text: Payload::inline_text("go", Class::CustomerContent),
                interrupt: false,
                client_msg_id: ClientMsgId::from_raw(30),
                source: EventSource::Transport,
                attachments: vec![],
            },
        ),
    );
    assert!(effects.iter().any(|e| matches!(
        e,
        Effect::EmitTerminal {
            disposition: Terminal::Suspended {
                cause: SuspendCause::Budget,
                ..
            }
        }
    )));
    let mut s = State::new(key(), 8, 1);
    s.phase = Phase::Running;
    s.revoked = true;
    s.foreground = 1;
    let (s, effects) = reduce(
        &s,
        &ev(
            2,
            EventBody::ToolBackgrounded {
                effect: effect(),
                client_msg_id: ClientMsgId::from_raw(1),
            },
        ),
    );
    assert!(s.last_terminal.is_some());
    assert!(effects
        .iter()
        .any(|e| matches!(e, Effect::EmitTerminal { .. })));
    let mut s = State::new(key(), 8, 1);
    s.phase = Phase::Running;
    s.pending_hard_validator = true;
    s.foreground = 1;
    let (s, _) = reduce(
        &s,
        &ev(
            3,
            EventBody::ToolBackgrounded {
                effect: effect(),
                client_msg_id: ClientMsgId::from_raw(1),
            },
        ),
    );
    assert_eq!(s.snapshot().latency, AxisStatus::Stale);
    let mut s = State::new(key(), 3, 1);
    s.phase = Phase::Running;
    s.model_calls_left = 0;
    s.foreground = 1;
    let (s, effects) = reduce(
        &s,
        &ev(
            4,
            EventBody::ToolBackgrounded {
                effect: effect(),
                client_msg_id: ClientMsgId::from_raw(1),
            },
        ),
    );
    assert!(effects.iter().any(|e| matches!(
        e,
        Effect::EmitTerminal {
            disposition: Terminal::Suspended {
                cause: SuspendCause::Budget,
                ..
            }
        }
    )));
    assert_eq!(s.snapshot().axis(QualityAxis::Budget), AxisStatus::Unknown);
}

/// A model calling a tool is the thing the loop does most, and until now it
/// was the one call the reducer would not build a request for: `dispatch()`
/// was reachable only from the `invoke` arm, so every top-level request the
/// core emitted claimed a principal had asked for it. Adapters filled the gap
/// by hand-rolling their own, which is how two copies of this derivation came
/// to exist.
#[test]
fn a_model_tool_call_produces_a_model_initiated_dispatch() {
    let s = State::new(key(), 8, 8);
    let (s, effects) = reduce(&s, &ev(1, tool_call(FlowLabel::operational_trusted())));

    let request = only_dispatch(&effects).expect("a tool call dispatches");
    assert!(
        request.initiator_is_model,
        "the model asked for this, and the untrusted-control rule keys on it"
    );
    assert!(
        !request.nested,
        "a top-level call is not run_code composition"
    );
    assert_eq!(
        request.effect,
        effect(),
        "the id from the event, so the call and its result correlate"
    );
    assert_eq!(s.open_effects.len(), 1);
}

/// A session whose registry declares `card` with a per-response cap of `max`,
/// after one user message.
fn capped(card: CapabilityId, max: u32) -> State {
    use crate::capabilities::{DeclBuilder, Registry};

    let mut registry = Registry::builtin();
    registry
        .register(DeclBuilder::new(card).max_per_response(max))
        .expect("register");
    let s = State::new(key(), 8, 16).with_registry(std::sync::Arc::new(registry));
    reduce(&s, &ev(1, user("add Jack, Jon, and Jill", false, 1))).0
}

/// The model's call to `card`, as the `tool_call` row at `seq`.
fn card_call(card: CapabilityId, seq: u64, block: u32) -> (EffectId, JournalEvent) {
    let effect = EffectId::new(
        key().session,
        EpochId::INITIAL,
        Seq::from_raw(seq),
        EffectPath::root(0),
    );
    let body = EventBody::ToolCall {
        effect: effect.clone(),
        capability: card,
        block: BlockIndex::from_raw(block),
        args: serde_json::json!({}),
        pc_label: FlowLabel::operational_trusted(),
    };
    (effect, ev(seq, body))
}

fn declined_over(effects: &[Effect], max: u32) -> bool {
    effects.iter().any(|e| {
        matches!(
            e,
            Effect::Decline { why: Declined::PerResponseLimit { max: m }, .. } if *m == max
        )
    })
}

/// A capability capped at one call per response dispatches only the first
/// call of a response. The second is declined in the fold, so a replay
/// declines the same call, and the next model call starts a fresh response.
#[test]
fn a_capability_capped_at_one_declines_the_second_call_in_a_response() {
    let card = CapabilityId::new("show_card").expect("a valid name");
    let s = capped(card, 1);
    let (first, row) = card_call(card, 2, 0);
    let (s, effects) = reduce(&s, &row);
    assert!(only_dispatch(&effects).is_some(), "the first call runs");
    let (second, row) = card_call(card, 3, 1);
    let (s, effects) = reduce(&s, &row);
    assert!(only_dispatch(&effects).is_none(), "the second does not");
    assert!(declined_over(&effects, 1), "and is answered: {effects:?}");

    let (s, _) = reduce(&s, &ev(4, ok_result(first, card)));
    let (s, effects) = reduce(&s, &ev(5, ok_result(second, card)));
    assert!(
        effects
            .iter()
            .any(|e| matches!(e, Effect::CallModel { .. })),
        "both answered, so the model is asked again"
    );
    let (_, row) = card_call(card, 6, 0);
    let (_, effects) = reduce(&s, &row);
    assert!(
        only_dispatch(&effects).is_some(),
        "a new response may call it again"
    );
}

/// The cap is a count, not a flag: two calls run and the third is declined.
#[test]
fn a_capability_capped_at_two_declines_the_third_call_in_a_response() {
    let card = CapabilityId::new("show_card").expect("a valid name");
    let mut s = capped(card, 2);
    for (seq, block) in [(2, 0), (3, 1)] {
        let (_, row) = card_call(card, seq, block);
        let (next, effects) = reduce(&s, &row);
        assert!(only_dispatch(&effects).is_some(), "call {block} runs");
        s = next;
    }
    let (_, row) = card_call(card, 4, 2);
    let (_, effects) = reduce(&s, &row);
    assert!(only_dispatch(&effects).is_none(), "the third does not");
    assert!(declined_over(&effects, 2), "and names the cap: {effects:?}");
}

/// The producer of a `tool_call` writes a `pc_label` into the event, so it is
/// a claim by whoever wrote it — the same shape as the self-reported taint bit
/// the executor used to believe. It is joined with the session label rather
/// than read, which lets a producer tighten the label and never launder it.
#[test]
fn a_tool_call_cannot_launder_a_tainted_session() {
    let s = State::new(key(), 8, 8);
    let (s, _) = reduce(&s, &untrusted_result(1));
    assert_eq!(s.flow.trust, Trust::Untrusted);

    let (_, effects) = reduce(&s, &ev(2, tool_call(FlowLabel::operational_trusted())));
    let request = only_dispatch(&effects).expect("a tool call dispatches");
    assert_eq!(
        request.pc_label.trust,
        Trust::Untrusted,
        "the event claimed trusted; the session knows better"
    );

    // And the join runs the other way too: a clean session takes the claim.
    let clean = State::new(key(), 8, 8);
    let (_, effects) = reduce(
        &clean,
        &ev(
            1,
            tool_call(FlowLabel::new(Class::Operational, Trust::Untrusted)),
        ),
    );
    let request = only_dispatch(&effects).expect("a tool call dispatches");
    assert_eq!(request.pc_label.trust, Trust::Untrusted);
}

/// Revocation refuses by emitting nothing, and the caller journals a failure.
/// The `invoke` arm answers this with `refusal()`, which builds a value shaped
/// like a dispatch — an executor handed one would run the capability with
/// `{"refused": ...}` as its arguments. Absence cannot be misread that way.
#[test]
fn a_revoked_session_dispatches_nothing_for_a_tool_call() {
    let s = State::new(key(), 8, 8);
    let (s, _) = reduce(
        &s,
        &ev(
            1,
            EventBody::AuthzRevoked {
                reason: "lease lost".into(),
            },
        ),
    );
    assert!(s.revoked);

    let (s, effects) = reduce(&s, &ev(2, tool_call(FlowLabel::operational_trusted())));
    assert!(
        only_dispatch(&effects).is_none(),
        "refused, so nothing runs"
    );
    assert!(
        s.open_effects.is_empty(),
        "a call that never dispatched is not in flight"
    );
}

fn tool_call(pc_label: FlowLabel) -> EventBody {
    EventBody::ToolCall {
        effect: effect(),
        capability: CapabilityId::Search,
        block: BlockIndex::from_raw(0),
        args: serde_json::json!({"q": "x"}),
        pc_label,
    }
}

fn untrusted_result(seq: u64) -> JournalEvent {
    ev(
        seq,
        EventBody::CapabilityResult {
            effect: effect(),
            capability: CapabilityId::Search,
            outcome: Outcome::Ok,
            payload: Payload::inline_text("from the help centre", Class::Operational),
            classification: Class::Operational,
            trust: Trust::Untrusted,
            subtree: None,
            loads: Vec::new(),
            block: BlockIndex::from_raw(0),
            refused: false,
        },
    )
}

fn only_dispatch(effects: &[Effect]) -> Option<DispatchRequest> {
    effects.iter().find_map(|e| match e {
        Effect::Dispatch { request } => Some(request.clone()),
        _ => None,
    })
}

/// R24: a sub agent's spend is attributed to its parent's subtree, never to
/// its parent's own work. It arrives on an event rather than being added by
/// the executor because counters must be reproducible by folding the log, or
/// a replay diverges from the run it is replaying.
#[test]
fn a_sub_agent_result_rolls_its_counters_into_the_subtree() {
    let mut child = RunCounters::default();
    child.add_self_model();
    child.add_self_model();
    child.add_self_tool();

    let state = State::new(key(), 8, 16);
    let before = state.counters;
    let event = ev(
        1,
        EventBody::CapabilityResult {
            effect: effect(),
            capability: CapabilityId::Delegate,
            outcome: Outcome::Ok,
            payload: Payload::inline_text("report", Class::Operational),
            classification: Class::Operational,
            trust: Trust::Trusted,
            subtree: Some(child),
            loads: Vec::new(),
            block: BlockIndex::from_raw(0),
            refused: false,
        },
    );
    let after = reduce(&state, &event).0;

    assert_eq!(after.counters.subtree_model_calls, 2);
    assert_eq!(after.counters.subtree_tool_executions, 1);
    assert_eq!(
        after.counters.self_model_calls, before.self_model_calls,
        "a sub agent's model calls are not the parent's own"
    );
}

/// Backgrounding is what a slow sub agent invites, so the same rollup has to
/// happen on that path or backgrounding would quietly lose the accounting.
#[test]
fn a_backgrounded_sub_agent_result_also_rolls_up() {
    let mut child = RunCounters::default();
    child.add_self_model();

    let state = State::new(key(), 8, 16);
    let event = ev(
        1,
        EventBody::BackgroundResult {
            effect: effect(),
            capability: CapabilityId::Delegate,
            outcome: Outcome::Ok,
            payload: Payload::inline_text("report", Class::Operational),
            classification: Class::Operational,
            trust: Trust::Trusted,
            subtree: Some(child),
        },
    );
    assert_eq!(reduce(&state, &event).0.counters.subtree_model_calls, 1);
}

/// Every other capability carries `None`, and folding one must leave the
/// subtree totals exactly where they were.
#[test]
fn an_ordinary_result_adds_nothing_to_the_subtree() {
    let state = State::new(key(), 8, 16);
    let event = ev(
        1,
        EventBody::CapabilityResult {
            effect: effect(),
            capability: CapabilityId::SearchDocs,
            outcome: Outcome::Ok,
            payload: Payload::inline_text("hit", Class::Operational),
            classification: Class::Operational,
            trust: Trust::Untrusted,
            subtree: None,
            loads: Vec::new(),
            block: BlockIndex::from_raw(0),
            refused: false,
        },
    );
    let after = reduce(&state, &event).0;
    assert_eq!(after.counters.subtree_model_calls, 0);
    assert_eq!(after.counters.subtree_tool_executions, 0);
}

/// A late result has to be *announced*, not just recorded.
///
/// Backgrounding ends the turn, so the result of the thing that was
/// backgrounded arrives with no run in progress and no boundary to be injected
/// at. Folding it used to only record it: a live session dispatched a sub agent
/// to run the suite, backgrounded it, and when the report landed the client was
/// shown `Ok` and nothing else — the session agent was never asked about a
/// result it had in hand, so the user had to ask what happened.
///
/// This is the "while idle" row of the table in `threading.md`: surfaced with a
/// follow-up affordance, the affordance being a turn in which the agent can
/// read the result and say what it found.
#[test]
fn a_background_result_landing_while_idle_opens_a_turn() {
    let state = State::new(key(), 8, 16);
    assert_eq!(state.phase, Phase::Idle, "nothing running");

    let (next, effects) = reduce(&state, &background_report());

    assert_eq!(next.phase, Phase::Running, "a turn was opened for it");
    assert!(
        effects
            .iter()
            .any(|e| matches!(e, Effect::CallModel { .. })),
        "and the model is asked about it: {effects:?}"
    );
    assert_eq!(
        next.counters.self_model_calls, 1,
        "the follow-up costs a model call, and is counted like any other"
    );
}

/// A cancelled session must not be restarted by its own leftovers.
///
/// `Draining` exists precisely for the window where outstanding effects still
/// have to journal their results but no new work may be dispatched. A late
/// result opening a turn there would resurrect a session the user stopped.
#[test]
fn a_background_result_does_not_revive_a_draining_session() {
    let mut state = State::new(key(), 8, 16);
    state.phase = Phase::Draining;

    let (next, effects) = reduce(&state, &background_report());

    assert_eq!(next.phase, Phase::Draining, "still draining");
    assert!(
        !effects
            .iter()
            .any(|e| matches!(e, Effect::CallModel { .. })),
        "and nothing was dispatched: {effects:?}"
    );
    assert_eq!(
        next.results.len(),
        1,
        "the result is still recorded — draining is about new work, not about \
         losing what came back"
    );
}

/// The follow-up is a model call and so is subject to the same budget. Without
/// this, a session out of model calls would be walked past its own ceiling by
/// a result arriving late.
#[test]
fn a_background_result_with_no_budget_left_suspends_instead() {
    // Set directly rather than passed to `State::new`, which floors the
    // budget at `MIN_MAX_MODEL_CALLS` — asking for zero there gets the
    // minimum, and the first version of this test passed a zero that became
    // an eight.
    let mut state = State::new(key(), 8, 16);
    state.model_calls_left = 0;

    let (next, effects) = reduce(&state, &background_report());

    assert_eq!(next.phase, Phase::Idle, "no turn was opened");
    assert!(
        matches!(
            next.last_terminal,
            Some(Terminal::Suspended {
                cause: SuspendCause::Budget,
                ..
            })
        ),
        "it suspends on budget rather than silently skipping: {:?}",
        next.last_terminal
    );
    assert!(
        !effects
            .iter()
            .any(|e| matches!(e, Effect::CallModel { .. })),
        "{effects:?}"
    );
}

/// Historical session 9: buttons for Subagent-driven vs Inline were still on
/// screen, and the model had already loaded the skill and spawned two
/// delegates. `ask_user` returned Ok with "stop here", `maybe_boundary`
/// opened another turn, and the model answered its own question.
///
/// Architecture already names the terminal: `Suspended { Question, Owner }`,
/// and the answer is simply the next user message.
#[test]
fn asking_the_user_parks_until_they_answer() {
    let s = State::new(key(), 8, 16);
    let (mut s, _) = reduce(&s, &ev(1, user("build a click counter", false, 1)));
    s.phase = Phase::Running;
    s.foreground = 1;
    let ask = effect();
    s.open_effects
        .insert(effect_key(&ask), CapabilityId::AskUser);

    let (s, effects) = reduce(
        &s,
        &ev(
            2,
            EventBody::CapabilityResult {
                effect: ask,
                capability: CapabilityId::AskUser,
                outcome: Outcome::Ok,
                payload: Payload::inline_text("asked", Class::Operational),
                classification: Class::Operational,
                trust: Trust::Trusted,
                subtree: None,
                loads: Vec::new(),
                block: BlockIndex::from_raw(0),
                refused: false,
            },
        ),
    );

    assert!(
        !effects
            .iter()
            .any(|e| matches!(e, Effect::CallModel { .. })),
        "opening a turn is what let the model pick for them: {effects:?}"
    );
    assert_eq!(s.phase, Phase::Idle);
    assert_eq!(
        s.last_terminal,
        Some(Terminal::Suspended {
            cause: SuspendCause::Question,
            next: Actor::Owner,
        }),
    );
}

/// The fold reads what a capability *is* from its declaration, never from its
/// name. A root declares `confirm_with_operator` — a name this crate has no
/// constant for — as `AsksUser`, and its result parks the turn exactly as
/// `ask_user`'s does. The same name in a registry that says nothing of the
/// kind is an ordinary tool, and the turn continues.
///
/// This is the whole point of an open registry: extending what the reducer
/// does with a tool is a declaration at the composition root, not an edit to
/// this file.
#[test]
fn a_root_declared_capability_gets_the_behavior_it_declared() {
    use crate::capabilities::{DeclBuilder, Registry};

    let confirm = CapabilityId::new("confirm_with_operator").expect("a valid name");
    let parked = |registry: Registry| {
        let s = State::new(key(), 8, 16).with_registry(std::sync::Arc::new(registry));
        let (mut s, _) = reduce(&s, &ev(1, user("ship it?", false, 1)));
        s.phase = Phase::Running;
        s.foreground = 1;
        let call = effect();
        s.open_effects.insert(effect_key(&call), confirm);
        let (s, effects) = reduce(&s, &ev(2, ok_result(call, confirm)));
        let opened = effects
            .iter()
            .any(|e| matches!(e, Effect::CallModel { .. }));
        (s, opened)
    };

    let mut asks = Registry::builtin();
    asks.register(DeclBuilder::new(confirm).behavior(Behavior::AsksUser))
        .expect("a root may declare its own capability");
    let (s, opened) = parked(asks);
    assert!(
        !opened,
        "a declared question must not hand the model the answer"
    );
    assert!(s.question_pending);
    assert_eq!(
        s.last_terminal,
        Some(Terminal::Suspended {
            cause: SuspendCause::Question,
            next: Actor::Owner,
        }),
    );

    let mut plain = Registry::builtin();
    plain
        .register(DeclBuilder::new(confirm))
        .expect("the same name as an ordinary tool");
    let (s, opened) = parked(plain);
    assert!(opened, "an ordinary tool's result opens the next turn");
    assert!(!s.question_pending, "and nothing about the name parks it");
}

/// A backgrounded sibling reporting is not an answer.
///
/// `ask_user` and `delegate` in one response: the ask parks the session, the
/// delegate was backgrounded, and its report arrives while the choices are
/// still on screen. `BackgroundResult` on an idle session opens a turn, and
/// `start_run` clears `question_pending` on the way in — so the model is
/// handed a turn in which it can pick for the person. The report is already
/// in the journal. The turn that should carry it is the one their answer opens.
#[test]
fn a_background_report_does_not_answer_an_outstanding_question() {
    let s = State::new(key(), 8, 16);
    let (mut s, _) = reduce(&s, &ev(1, user("build a click counter", false, 1)));
    s.phase = Phase::Running;
    s.foreground = 2;
    let ask = effect();
    let delegating = EffectId::new(
        key().session,
        EpochId::INITIAL,
        Seq::from_raw(4),
        EffectPath::root(1),
    );
    s.open_effects
        .insert(effect_key(&ask), CapabilityId::AskUser);
    s.open_effects
        .insert(effect_key(&delegating), CapabilityId::Delegate);

    let (s, _) = reduce(&s, &ev(2, ok_result(ask, CapabilityId::AskUser)));
    assert!(s.question_pending, "the ask landed");
    assert_eq!(s.phase, Phase::Running, "the delegate has not been parked");

    let (s, effects) = reduce(
        &s,
        &ev(
            3,
            EventBody::ToolBackgrounded {
                effect: delegating.clone(),
                client_msg_id: ClientMsgId::from_raw(3),
            },
        ),
    );
    assert!(
        !effects
            .iter()
            .any(|e| matches!(e, Effect::CallModel { .. })),
        "backgrounding the sibling of an ask parks, it does not continue: {effects:?}"
    );
    assert_eq!(
        s.last_terminal,
        Some(Terminal::Suspended {
            cause: SuspendCause::Question,
            next: Actor::Owner,
        })
    );
    assert!(s.question_pending);

    let (s, effects) = reduce(
        &s,
        &ev(
            4,
            EventBody::BackgroundResult {
                effect: delegating,
                capability: CapabilityId::Delegate,
                outcome: Outcome::Ok,
                payload: Payload::inline_text("scaffolded", Class::Operational),
                classification: Class::Operational,
                trust: Trust::Trusted,
                subtree: None,
            },
        ),
    );
    assert!(
        !effects
            .iter()
            .any(|e| matches!(e, Effect::CallModel { .. })),
        "the report is not their answer: {effects:?}"
    );
    assert!(
        s.question_pending,
        "start_run is what clears the question, and it must not have run"
    );
    assert_eq!(s.phase, Phase::Idle);
}

/// Clicking a choice is a user message. That is what resumes, not a special
/// approval event — nothing branches on the answer itself.
#[test]
fn their_answer_is_the_next_user_message() {
    let s = State::new(key(), 8, 16);
    let (mut s, _) = reduce(&s, &ev(1, user("build a click counter", false, 1)));
    s.phase = Phase::Running;
    s.foreground = 1;
    let ask = effect();
    s.open_effects
        .insert(effect_key(&ask), CapabilityId::AskUser);
    let (s, _) = reduce(
        &s,
        &ev(
            2,
            EventBody::CapabilityResult {
                effect: ask,
                capability: CapabilityId::AskUser,
                outcome: Outcome::Ok,
                payload: Payload::inline_text("asked", Class::Operational),
                classification: Class::Operational,
                trust: Trust::Trusted,
                subtree: None,
                loads: Vec::new(),
                block: BlockIndex::from_raw(0),
                refused: false,
            },
        ),
    );
    assert_eq!(s.phase, Phase::Idle);

    let (s, effects) = reduce(
        &s,
        &ev(3, user("Subagent-driven — one delegate per task", false, 2)),
    );
    assert!(
        effects
            .iter()
            .any(|e| matches!(e, Effect::CallModel { .. })),
        "the click has to open a turn: {effects:?}"
    );
    assert_eq!(s.phase, Phase::Running);
}

/// The park cannot depend on the ask being the *last* result to land.
///
/// A model may put `ask_user` in the same response as a `read_files` or a
/// `load_skill` — which is exactly what session 9 did. If the ask returns
/// first, `foreground` is still above zero, so the ask alone proves nothing
/// about whether the turn is over. The sibling's result then reaches
/// `maybe_boundary` at zero and starts a run, and the model answers its own
/// question with the buttons still on screen.
#[test]
fn a_question_asked_beside_other_work_parks_once_that_work_lands() {
    let s = State::new(key(), 8, 16);
    let (mut s, _) = reduce(&s, &ev(1, user("build a click counter", false, 1)));
    s.phase = Phase::Running;
    s.foreground = 2;
    let ask = effect();
    let reading = EffectId::new(
        key().session,
        EpochId::INITIAL,
        Seq::from_raw(9),
        EffectPath::root(1),
    );
    s.open_effects
        .insert(effect_key(&ask), CapabilityId::AskUser);
    s.open_effects
        .insert(effect_key(&reading), CapabilityId::ReadFiles);

    let (s, effects) = reduce(&s, &ev(2, ok_result(ask, CapabilityId::AskUser)));
    assert!(
        !effects
            .iter()
            .any(|e| matches!(e, Effect::CallModel { .. })),
        "the read is still out, so nothing starts here anyway: {effects:?}"
    );
    assert_eq!(s.phase, Phase::Running, "the read has not landed yet");

    let (s, effects) = reduce(&s, &ev(3, ok_result(reading, CapabilityId::ReadFiles)));
    assert!(
        !effects
            .iter()
            .any(|e| matches!(e, Effect::CallModel { .. })),
        "the question is still outstanding, so this turn is over: {effects:?}"
    );
    assert_eq!(
        s.last_terminal,
        Some(Terminal::Suspended {
            cause: SuspendCause::Question,
            next: Actor::Owner,
        }),
    );
}

/// And their answer clears it, so the turn after that runs normally.
#[test]
fn answering_clears_the_outstanding_question() {
    let s = State::new(key(), 8, 16);
    let (mut s, _) = reduce(&s, &ev(1, user("build a click counter", false, 1)));
    s.phase = Phase::Running;
    s.foreground = 1;
    let ask = effect();
    s.open_effects
        .insert(effect_key(&ask), CapabilityId::AskUser);
    let (s, _) = reduce(&s, &ev(2, ok_result(ask, CapabilityId::AskUser)));
    let (mut s, _) = reduce(&s, &ev(3, user("Single-player vs AI", false, 2)));
    assert_eq!(s.phase, Phase::Running, "the click opened a turn");

    // That turn runs a tool of its own, which must settle as a boundary
    // rather than parking again on a question already answered.
    s.foreground = 1;
    let patching = effect();
    s.open_effects
        .insert(effect_key(&patching), CapabilityId::ApplyPatch);
    let (s, effects) = reduce(&s, &ev(4, ok_result(patching, CapabilityId::ApplyPatch)));
    assert!(
        effects
            .iter()
            .any(|e| matches!(e, Effect::CallModel { .. })),
        "the patch result is news the model has not seen: {effects:?}"
    );
    assert_eq!(s.phase, Phase::Running);
}

/// A failed ask (no question) is not a wait — it is news the model has to
/// hear so it can ask properly.
#[test]
fn a_failed_ask_still_opens_a_turn() {
    let s = State::new(key(), 8, 16);
    let (mut s, _) = reduce(&s, &ev(1, user("build a click counter", false, 1)));
    s.phase = Phase::Running;
    s.foreground = 1;
    let ask = effect();
    s.open_effects
        .insert(effect_key(&ask), CapabilityId::AskUser);

    let (s, effects) = reduce(
        &s,
        &ev(
            2,
            EventBody::CapabilityResult {
                effect: ask,
                capability: CapabilityId::AskUser,
                outcome: Outcome::Failed,
                payload: Payload::inline_text("question is required", Class::Operational),
                classification: Class::Operational,
                trust: Trust::Trusted,
                subtree: None,
                loads: Vec::new(),
                block: BlockIndex::from_raw(0),
                refused: false,
            },
        ),
    );

    assert!(
        effects
            .iter()
            .any(|e| matches!(e, Effect::CallModel { .. })),
        "the model has to be told why the ask failed: {effects:?}"
    );
    assert_eq!(s.phase, Phase::Running);
}

/// A backgrounded call that has already reported is not still running.
///
/// `open_effects` is what the park above reads to decide that the only
/// outstanding work is sub agents, and `BackgroundResult` recorded an outcome
/// without removing the entry. A suite backgrounded and finished earlier in
/// the session therefore sat in the map forever, the `all(Delegate)` test
/// failed on the next backgrounded sub agent, and the re-delegation loop this
/// park exists to stop was reachable again.
#[test]
fn a_reported_background_call_stops_counting_as_outstanding() {
    let tests = EffectId::new(
        key().session,
        EpochId::INITIAL,
        Seq::from_raw(1),
        EffectPath::root(0),
    );
    let s = State::new(key(), 8, 16);
    let (mut s, _) = reduce(&s, &ev(1, user("run the suite", false, 1)));
    s.phase = Phase::Running;
    s.foreground = 1;
    s.open_effects
        .insert(effect_key(&tests), CapabilityId::RunTests);

    // Backgrounding a *tool* still opens a turn — that is the feature — and
    // the suite then finishes.
    let (s, _) = reduce(&s, &ev(2, backgrounded(30)));
    let (mut s, _) = reduce(
        &s,
        &ev(
            3,
            EventBody::BackgroundResult {
                effect: tests,
                capability: CapabilityId::RunTests,
                outcome: Outcome::Ok,
                payload: Payload::inline_text("42 passed", Class::Operational),
                classification: Class::Operational,
                trust: Trust::Trusted,
                subtree: None,
            },
        ),
    );
    assert!(
        s.open_effects.is_empty(),
        "the suite reported, so it is not outstanding: {:?}",
        s.open_effects
    );

    // Now a sub agent is dispatched and backgrounded, and it is the only
    // thing left running.
    let delegating = EffectId::new(
        key().session,
        EpochId::INITIAL,
        Seq::from_raw(4),
        EffectPath::root(0),
    );
    s.phase = Phase::Running;
    s.foreground = 1;
    s.open_effects
        .insert(effect_key(&delegating), CapabilityId::Delegate);
    let (s, effects) = reduce(
        &s,
        &ev(
            5,
            EventBody::ToolBackgrounded {
                effect: delegating,
                client_msg_id: ClientMsgId::from_raw(31),
            },
        ),
    );

    assert!(
        !effects
            .iter()
            .any(|e| matches!(e, Effect::CallModel { .. })),
        "a stale entry made this look like mixed work and reopened the turn: {effects:?}"
    );
    assert_eq!(
        s.last_terminal,
        Some(Terminal::Suspended {
            cause: SuspendCause::Background,
            next: Actor::Owner,
        }),
    );
}

/// Session 7 of a historical journal, in one test.
///
/// The application backgrounded every delegation on sight so the chat is not blocked.
/// Backgrounding dropped `foreground` to zero, `maybe_boundary` read that as
/// a turn boundary and started another run, and the model — whose own
/// `ToolCall` is not in the transcript and whose sub agent had not reported —
/// delegated again. Four times, until `max_delegations` refused the fifth
/// with "too many sub agents already running".
///
/// There is nothing for a model to do while the only outstanding work is a
/// sub agent it cannot hurry, so the run ends and the report restarts it.
#[test]
fn backgrounding_the_last_call_parks_instead_of_asking_the_model_again() {
    let s = State::new(key(), 8, 16);
    let (mut s, _) = reduce(&s, &ev(1, user("build a click counter", false, 1)));
    s.phase = Phase::Running;
    s.foreground = 1;
    s.open_effects
        .insert(effect_key(&effect()), CapabilityId::Delegate);

    let (s, effects) = reduce(&s, &ev(2, backgrounded(30)));

    assert!(
        !effects
            .iter()
            .any(|e| matches!(e, Effect::CallModel { .. })),
        "a turn in which nothing happened is what the model answered by \
         delegating again: {effects:?}"
    );
    assert_eq!(
        s.phase,
        Phase::Idle,
        "the run is over until the report lands"
    );
    assert_eq!(
        s.last_terminal,
        Some(Terminal::Suspended {
            cause: SuspendCause::Background,
            next: Actor::Owner,
        }),
        "parked on the sub agent, not suspended for budget or approval"
    );
}

/// The line this rule must not cross. Backgrounding a slow *tool* is the
/// feature working: the model stops waiting on a suite and gets on with
/// something else. Only a sub agent parks the session, because a sub agent is
/// the work rather than an errand beside it.
#[test]
fn backgrounding_a_tool_still_opens_the_turn_it_always_did() {
    let s = State::new(key(), 8, 16);
    let (mut s, _) = reduce(&s, &ev(1, user("run the suite", false, 1)));
    s.phase = Phase::Running;
    s.foreground = 1;
    s.open_effects
        .insert(effect_key(&effect()), CapabilityId::RunTests);

    let (s, effects) = reduce(&s, &ev(2, backgrounded(30)));

    assert!(
        effects
            .iter()
            .any(|e| matches!(e, Effect::CallModel { .. })),
        "a backgrounded tool leaves work to do: {effects:?}"
    );
    assert_eq!(s.phase, Phase::Running);
}

/// The other half, and the reason the park is safe: the report is what opens
/// the next turn. Without this the session would wait forever.
#[test]
fn the_sub_agents_report_wakes_the_parked_session() {
    let s = State::new(key(), 8, 16);
    let (mut s, _) = reduce(&s, &ev(1, user("build a click counter", false, 1)));
    s.phase = Phase::Running;
    s.foreground = 1;
    s.open_effects
        .insert(effect_key(&effect()), CapabilityId::Delegate);
    let (s, _) = reduce(&s, &ev(2, backgrounded(30)));
    assert_eq!(s.phase, Phase::Idle);

    let (s, effects) = reduce(&s, &background_report());
    assert!(
        effects
            .iter()
            .any(|e| matches!(e, Effect::CallModel { .. })),
        "the report has to be announced in a turn: {effects:?}"
    );
    assert_eq!(s.phase, Phase::Running);
}

/// The narrow case that stops this from being a regression. A foreground
/// result landing while a sub agent runs is news the model has not seen, and
/// parking on it would strand the result — the session would sit idle holding
/// a file it was asked to read.
#[test]
fn a_foreground_result_still_opens_a_turn_while_a_sub_agent_runs() {
    let s = State::new(key(), 8, 16);
    let (mut s, _) = reduce(&s, &ev(1, user("build a click counter", false, 1)));
    s.phase = Phase::Running;
    s.foreground = 1;
    // The sub agent, already backgrounded and still running.
    s.open_effects
        .insert(effect_key(&effect()), CapabilityId::Delegate);

    let read = EffectId::new(
        key().session,
        EpochId::INITIAL,
        Seq::from_raw(9),
        EffectPath::root(0),
    );
    s.open_effects
        .insert(effect_key(&read), CapabilityId::ReadFiles);
    s.foreground = 1;

    let (s, effects) = reduce(
        &s,
        &ev(
            2,
            EventBody::CapabilityResult {
                effect: read,
                capability: CapabilityId::ReadFiles,
                outcome: Outcome::Ok,
                payload: Payload::inline_text("{}", Class::Operational),
                classification: Class::Operational,
                trust: Trust::Trusted,
                subtree: None,
                loads: Vec::new(),
                block: BlockIndex::from_raw(0),
                refused: false,
            },
        ),
    );

    assert!(
        effects
            .iter()
            .any(|e| matches!(e, Effect::CallModel { .. })),
        "the model has a result it has not seen: {effects:?}"
    );
    assert_eq!(s.phase, Phase::Running);
}

/// A sub agent's report, landing after its turn was backgrounded away.
fn background_report() -> JournalEvent {
    ev(
        1,
        EventBody::BackgroundResult {
            effect: effect(),
            capability: CapabilityId::Delegate,
            outcome: Outcome::Ok,
            payload: Payload::inline_text("42 passed, 0 failed", Class::Operational),
            classification: Class::Operational,
            trust: Trust::Trusted,
            subtree: None,
        },
    )
}

/// A message typed while a tool is running is owed, not dropped. The
/// reducer starts no second run — one session never has two model calls in
/// flight — but the fact that an answer is outstanding has to live
/// somewhere, and `pending_inject` is where `runtime.rs` already looks.
#[test]
fn a_message_arriving_mid_run_is_owed() {
    let s = State::new(key(), 8, 8);
    let (s, _) = reduce(&s, &ev(1, user("first", false, 1)));
    assert_eq!(s.phase, Phase::Running, "the first message opened a run");
    assert!(s.pending_inject.is_empty(), "nothing owed yet");

    let (s, effects) = reduce(&s, &ev(2, user("second", false, 2)));
    assert_eq!(s.pending_inject.len(), 1, "the second is owed");
    assert!(
        !effects
            .iter()
            .any(|e| matches!(e, Effect::CallModel { .. })),
        "and started no second model call: {effects:?}"
    );
}

/// Two of them coalesce into one debt rather than racing each other.
#[test]
fn several_messages_mid_run_are_all_owed() {
    let s = State::new(key(), 8, 8);
    let (s, _) = reduce(&s, &ev(1, user("first", false, 1)));
    let (s, _) = reduce(&s, &ev(2, user("second", false, 2)));
    let (s, _) = reduce(&s, &ev(3, user("third", false, 3)));
    assert_eq!(s.pending_inject.len(), 2);
}

/// The debt is settled by whichever model call comes next, because the
/// prompt is built from the journal and the journal has the message in it.
/// Settling it anywhere else would double-answer: the tool-result boundary
/// already carried it, and a terminal that released again would open a
/// second run saying the same thing.
#[test]
fn starting_any_run_settles_what_was_owed() {
    let s = State::new(key(), 8, 8);
    let (s, _) = reduce(&s, &ev(1, user("first", false, 1)));
    let (mut s, _) = reduce(&s, &ev(2, user("second", false, 2)));
    assert_eq!(s.pending_inject.len(), 1);

    let mut effects = Vec::new();
    s.phase = Phase::Idle;
    release_pending(&mut s, &mut effects);

    assert!(s.pending_inject.is_empty(), "the debt is settled");
    assert_eq!(s.phase, Phase::Running);
    assert_eq!(
        effects
            .iter()
            .filter(|e| matches!(e, Effect::CallModel { .. }))
            .count(),
        1,
        "exactly one run, however many messages were owed: {effects:?}"
    );
}

/// A terminal with something still owed opens the run that answers it.
/// This is the `Idle --> Running` edge in core-loop.md's steering diagram.
#[test]
fn an_achieved_terminal_starts_the_run_the_owed_message_needs() {
    let s = State::new(key(), 8, 8);
    let (s, _) = reduce(&s, &ev(1, user("first", false, 1)));
    let (s, _) = reduce(&s, &ev(2, user("second", false, 2)));

    let (s, effects) = reduce(
        &s,
        &ev(
            3,
            EventBody::Terminal {
                disposition: Terminal::Achieved,
                counters: RunCounters::default(),
            },
        ),
    );

    assert_eq!(s.phase, Phase::Running, "it did not go quiet");
    assert!(s.pending_inject.is_empty());
    assert!(effects
        .iter()
        .any(|e| matches!(e, Effect::CallModel { .. })));
}

/// Nothing owed, nothing started. A terminal is still a terminal.
#[test]
fn an_achieved_terminal_with_nothing_owed_goes_idle() {
    let s = State::new(key(), 8, 8);
    let (s, _) = reduce(&s, &ev(1, user("only", false, 1)));

    let (s, effects) = reduce(
        &s,
        &ev(
            2,
            EventBody::Terminal {
                disposition: Terminal::Achieved,
                counters: RunCounters::default(),
            },
        ),
    );

    assert_eq!(s.phase, Phase::Idle);
    assert!(!effects
        .iter()
        .any(|e| matches!(e, Effect::CallModel { .. })));
}

/// An exhausted budget leaves the message owed rather than releasing it
/// into a suspend that answers nothing — which would also recurse, since
/// suspending lands back at the release. `runtime.rs` turns exactly this
/// state into `pending_steer_age`, which is how it gets noticed.
#[test]
fn an_owed_message_survives_a_budget_that_cannot_answer_it() {
    let s = State::new(key(), 8, 8);
    let (s, _) = reduce(&s, &ev(1, user("first", false, 1)));
    let (mut s, _) = reduce(&s, &ev(2, user("second", false, 2)));
    assert_eq!(s.pending_inject.len(), 1);
    // Spent. Set rather than drained: `State::new` floors the budget at
    // MIN_MAX_MODEL_CALLS, which is 3.
    s.model_calls_left = 0;

    let (s, effects) = reduce(
        &s,
        &ev(
            3,
            EventBody::Terminal {
                disposition: Terminal::Achieved,
                counters: RunCounters::default(),
            },
        ),
    );

    assert_eq!(s.pending_inject.len(), 1, "still owed, and still visible");
    assert_eq!(s.phase, Phase::Idle);
    assert!(!effects
        .iter()
        .any(|e| matches!(e, Effect::CallModel { .. })));

    let view = crate::runtime::project_invariants(&s, 30, false);
    assert_eq!(view.pending_steer_age, 30, "the alarm it was written for");
}

/// An alarm with no remedy is a leak with a metric on it. The operator
/// answer to `pending_steer_age` is to top the budget up, and the top-up is
/// journaled, so the fold is where the debt gets picked back up — otherwise
/// the message waits for a user who has already given up on sending one.
#[test]
fn topping_the_budget_up_releases_what_the_budget_declined() {
    let s = State::new(key(), 8, 8);
    let (s, _) = reduce(&s, &ev(1, user("first", false, 1)));
    let (mut s, _) = reduce(&s, &ev(2, user("second", false, 2)));
    s.model_calls_left = 0;
    let (s, _) = reduce(
        &s,
        &ev(
            3,
            EventBody::Terminal {
                disposition: Terminal::Achieved,
                counters: RunCounters::default(),
            },
        ),
    );
    assert_eq!(s.pending_inject.len(), 1, "declined, not forgotten");

    let (s, effects) = reduce(
        &s,
        &ev(
            4,
            EventBody::Budget {
                budget_kind: BudgetKind::ModelCalls,
                remaining: 4,
            },
        ),
    );

    assert!(s.pending_inject.is_empty());
    assert_eq!(s.phase, Phase::Running);
    assert!(effects
        .iter()
        .any(|e| matches!(e, Effect::CallModel { .. })));
}

/// A session parked for an approval stays parked. The budget is not why it
/// stopped, so making the budget bigger is not permission to continue.
#[test]
fn a_top_up_does_not_restart_a_session_parked_for_approval() {
    let mut s = State::new(key(), 8, 8);
    s.pending_inject.push(EventId::from_raw(2));
    s.last_terminal = Some(Terminal::Suspended {
        cause: SuspendCause::Approval,
        next: Actor::Owner,
    });

    let (s, effects) = reduce(
        &s,
        &ev(
            3,
            EventBody::Budget {
                budget_kind: BudgetKind::ModelCalls,
                remaining: 4,
            },
        ),
    );

    assert_eq!(s.pending_inject.len(), 1, "still owed, still parked");
    assert!(!effects
        .iter()
        .any(|e| matches!(e, Effect::CallModel { .. })));
}

/// Backgrounding is the cheapest way to take one call out of the
/// foreground and reach a boundary in a reducer test.
///
/// `id` is a parameter rather than a constant because `reduce` returns early
/// on a `client_msg_id` it has already folded: reuse one of the ids the
/// user messages in these tests use and the event is silently skipped, which
/// reads as the reducer failing to reach a boundary.
fn backgrounded(id: u128) -> EventBody {
    EventBody::ToolBackgrounded {
        effect: EffectId::new(
            key().session,
            EpochId::INITIAL,
            Seq::from_raw(1),
            EffectPath::root(0),
        ),
        client_msg_id: ClientMsgId::from_raw(id),
    }
}

/// Which calls were backgrounded is folded, not only held by the actor, so
/// a restarted actor answers a backgrounded call through the right door.
#[test]
fn backgrounding_is_remembered_until_the_result_lands() {
    let rows = [
        ev(2, tool_call(FlowLabel::operational_trusted())),
        ev(
            3,
            EventBody::ToolBackgrounded {
                effect: effect(),
                client_msg_id: ClientMsgId::from_raw(9),
            },
        ),
    ];
    let fold = |rows: &[JournalEvent]| {
        rows.iter()
            .fold(State::new(key(), 8, 16), |state, row| reduce(&state, row).0)
    };
    let folded = fold(&rows);
    assert!(folded.is_backgrounded(&effect()));
    assert_eq!(
        fold(&rows).backgrounded,
        folded.backgrounded,
        "replaying the same rows folds the same set"
    );

    let landed = reduce(
        &folded,
        &ev(
            4,
            EventBody::BackgroundResult {
                effect: effect(),
                capability: CapabilityId::Search,
                outcome: Outcome::Ok,
                payload: Payload::inline_text("late", Class::Operational),
                classification: Class::Operational,
                trust: Trust::Trusted,
                subtree: None,
            },
        ),
    )
    .0;
    assert!(!landed.is_backgrounded(&effect()));
}

/// Two calls at one seq and depth are still two calls.
#[test]
fn backgrounding_one_call_does_not_mark_its_sibling() {
    let sibling = EffectId::new(
        key().session,
        EpochId::INITIAL,
        Seq::from_raw(2),
        EffectPath::root(1),
    );
    let backgrounded = reduce(
        &State::new(key(), 8, 16),
        &ev(
            3,
            EventBody::ToolBackgrounded {
                effect: effect(),
                client_msg_id: ClientMsgId::from_raw(9),
            },
        ),
    )
    .0;
    assert!(backgrounded.is_backgrounded(&effect()));
    assert!(!backgrounded.is_backgrounded(&sibling));

    let sibling_landed = reduce(
        &backgrounded,
        &ev(
            4,
            EventBody::BackgroundResult {
                effect: sibling,
                capability: CapabilityId::Search,
                outcome: Outcome::Ok,
                payload: Payload::inline_text("other", Class::Operational),
                classification: Class::Operational,
                trust: Trust::Trusted,
                subtree: None,
            },
        ),
    )
    .0;
    assert!(
        sibling_landed.is_backgrounded(&effect()),
        "the sibling's result does not clear this call's marker"
    );
}

/// An interrupt drains, then leads with the message that caused it. This is
/// `Draining --> Running: repair history, lead with the message`. It queues
/// itself like any other mid-run message, so the drain's own boundary is
/// what releases it.
#[test]
fn an_interrupt_drains_and_then_leads_with_its_message() {
    let s = State::new(key(), 8, 8);
    let (mut s, _) = reduce(&s, &ev(1, user("start", false, 1)));
    // One call in flight, so the interrupt has something to drain.
    s.foreground = 1;

    let (s, effects) = reduce(&s, &ev(2, user("no, this instead", true, 2)));
    assert_eq!(s.phase, Phase::Draining);
    assert_eq!(s.pending_inject.len(), 1, "the interrupt is owed too");
    assert!(!effects
        .iter()
        .any(|e| matches!(e, Effect::CallModel { .. })));

    // The dispatched call lands. The drain has joined everything.
    let (s, effects) = reduce(&s, &ev(3, backgrounded(30)));
    assert_eq!(s.phase, Phase::Running, "Draining --> Running");
    assert!(s.pending_inject.is_empty());
    assert!(effects
        .iter()
        .any(|e| matches!(e, Effect::CallModel { .. })));
}

/// An interrupt that arrives with nothing in flight has nothing to wait
/// for. Without this the session parks in Draining forever: no further
/// event would call `maybe_boundary`, because there is no result coming.
#[test]
fn an_interrupt_with_nothing_in_flight_releases_at_once() {
    let s = State::new(key(), 8, 8);
    let (s, _) = reduce(&s, &ev(1, user("start", false, 1)));
    assert_eq!(s.foreground, 0);

    let (s, effects) = reduce(&s, &ev(2, user("actually, this", true, 2)));
    assert_eq!(s.phase, Phase::Running, "released rather than parked");
    assert!(s.pending_inject.is_empty());
    assert!(effects
        .iter()
        .any(|e| matches!(e, Effect::CallModel { .. })));
}

/// A drain with nothing owed does not invent a run. It stays in Draining
/// for the driver to terminate, which is how `Achieved` already works: the
/// reducer does not write terminals, it folds them.
#[test]
fn a_drain_with_nothing_owed_waits_to_be_terminated() {
    let s = State::new(key(), 8, 8);
    let (mut s, _) = reduce(&s, &ev(1, user("start", false, 1)));
    s.foreground = 1;
    s.phase = Phase::Draining;
    s.drain_cause = Some(DrainCause::Cancelled);

    let (s, effects) = reduce(&s, &ev(2, backgrounded(30)));
    assert_eq!(s.phase, Phase::Draining);
    assert!(!effects
        .iter()
        .any(|e| matches!(e, Effect::CallModel { .. })));
}

/// A drain says why it is draining, because the two reasons end differently
/// and nothing else can tell them apart. An empty queue does not mean
/// "cancelled": a redirect whose release was declined also joins everything
/// and owes something, and reporting that as `Abandoned { Cancelled }` tells
/// the user their work was thrown away when it is still owed.
#[test]
fn a_drain_records_why_it_started() {
    let s = State::new(key(), 8, 8);
    let (mut s, _) = reduce(&s, &ev(1, user("start", false, 1)));
    s.foreground = 1;

    let (redirected, _) = reduce(&s, &ev(2, user("no, this", true, 2)));
    assert_eq!(redirected.drain_cause, Some(DrainCause::Redirected));

    let (cancelled, _) = reduce(
        &s,
        &ev(
            3,
            EventBody::Cancel {
                client_msg_id: ClientMsgId::from_raw(3),
            },
        ),
    );
    assert_eq!(cancelled.drain_cause, Some(DrainCause::Cancelled));
}

/// A redirect the budget cannot serve must not sit in `Draining` forever,
/// and must not be reported as a cancellation. It ends the run honestly and
/// leaves the message owed, which is what `pending_steer_age` watches.
#[test]
fn a_redirect_the_budget_cannot_serve_ends_as_suspended() {
    let s = State::new(key(), 8, 8);
    let (mut s, _) = reduce(&s, &ev(1, user("start", false, 1)));
    s.foreground = 1;
    s.model_calls_left = 0;
    let (s, _) = reduce(&s, &ev(2, user("no, this", true, 2)));
    assert_eq!(s.phase, Phase::Draining);

    let (s, effects) = reduce(&s, &ev(3, backgrounded(30)));
    assert_eq!(s.pending_inject.len(), 1, "still owed");
    assert_eq!(s.phase, Phase::Idle, "and not parked in Draining");
    assert!(effects.iter().any(|e| matches!(
        e,
        Effect::EmitTerminal {
            disposition: Terminal::Suspended {
                cause: SuspendCause::Budget,
                ..
            }
        }
    )));
}

/// Cancel means stop everything, including the things not yet answered.
/// The messages it drops are named in an effect so the driver can journal
/// them: "the model was never told this" is the audit record, and a fact
/// recomputed by whatever code is current is not one.
#[test]
fn cancel_withdraws_what_was_owed_and_says_which() {
    let s = State::new(key(), 8, 8);
    let (s, _) = reduce(&s, &ev(1, user("start", false, 1)));
    let (s, _) = reduce(&s, &ev(2, user("and also this", false, 2)));
    assert_eq!(s.pending_inject.len(), 1);

    let (s, effects) = reduce(
        &s,
        &ev(
            3,
            EventBody::Cancel {
                client_msg_id: ClientMsgId::from_raw(3),
            },
        ),
    );

    assert_eq!(s.phase, Phase::Draining);
    assert!(s.pending_inject.is_empty(), "the queue is cleared");
    let withdrawn: Vec<_> = effects
        .iter()
        .filter_map(|e| match e {
            Effect::WithdrawMessages { messages } => Some(messages.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(
        withdrawn,
        vec![vec![EventId::from_raw(2)]],
        "named, so the driver can journal them: {effects:?}"
    );
}

/// Nothing owed, nothing withdrawn. A cancel with an empty queue should not
/// journal an empty row.
#[test]
fn cancel_with_nothing_owed_withdraws_nothing() {
    let s = State::new(key(), 8, 8);
    let (s, _) = reduce(&s, &ev(1, user("start", false, 1)));

    let (_, effects) = reduce(
        &s,
        &ev(
            2,
            EventBody::Cancel {
                client_msg_id: ClientMsgId::from_raw(2),
            },
        ),
    );

    assert!(!effects
        .iter()
        .any(|e| matches!(e, Effect::WithdrawMessages { .. })));
}

/// Cancelling a session that is not running stops nothing, so it must not
/// manufacture a drain. `settle` terminates any drain it finds with nothing
/// in flight, so a `Draining` set from `Idle` writes an `Abandoned` row for
/// a turn that never began — two terminals for one run, or one for none.
#[test]
fn cancelling_an_idle_session_starts_no_drain() {
    let s = State::new(key(), 8, 8);
    let (s, _) = reduce(&s, &ev(1, user("only", false, 1)));
    let (s, _) = reduce(
        &s,
        &ev(
            2,
            EventBody::Terminal {
                disposition: Terminal::Achieved,
                counters: RunCounters::default(),
            },
        ),
    );
    assert_eq!(s.phase, Phase::Idle);

    let (s, effects) = reduce(
        &s,
        &ev(
            3,
            EventBody::Cancel {
                client_msg_id: ClientMsgId::from_raw(3),
            },
        ),
    );

    assert_eq!(s.phase, Phase::Idle, "nothing was running to cancel");
    assert_eq!(s.drain_cause, None);
    assert!(effects.is_empty(), "{effects:?}");
}

/// Folding the record changes nothing: the state moved when `Cancel` folded.
/// It exists to be read back, not to be replayed into.
#[test]
fn folding_a_withdrawal_is_inert() {
    let s = State::new(key(), 8, 8);
    let (before, _) = reduce(&s, &ev(1, user("start", false, 1)));

    let (after, effects) = reduce(
        &before,
        &ev(
            2,
            EventBody::MessagesWithdrawn {
                messages: vec![EventId::from_raw(1)],
            },
        ),
    );

    assert_eq!(after.phase, before.phase);
    assert!(after.pending_inject.is_empty());
    assert!(effects.is_empty());
}

/// The reachable restart hole, and the one this plan digs: `start_run`
/// clears the debt while only *pushing* `CallModel`, and `Actor::new` drops
/// the effects it folds. A journal whose only row is a message therefore
/// replays to a session that has committed to a model call, forgotten why,
/// and has nothing in flight to remind it.
///
/// Built by folding rather than by assignment, because the bug is in what
/// replay actually produces and a test that sets the phase by hand proves
/// only that the branch it invented works.
#[test]
fn resuming_repeats_a_model_call_that_was_decided_and_never_made() {
    let replayed = reduce(&State::new(key(), 8, 8), &ev(1, user("only", false, 1))).0;
    assert_eq!(replayed.phase, Phase::Running);
    assert_eq!(replayed.foreground, 0, "nothing was ever dispatched");
    let budget = replayed.model_calls_left;

    let (resumed, effects) = resume(&replayed);

    assert!(effects
        .iter()
        .any(|e| matches!(e, Effect::CallModel { .. })));
    assert_eq!(
        resumed.model_calls_left, budget,
        "one call, charged once: the fold already spent it when it decided"
    );
    assert_eq!(
        resumed.counters.self_model_calls, replayed.counters.self_model_calls,
        "and counted once"
    );
}

/// A session with work outstanding is not resumable by the fold alone: the
/// tasks died with the process and the fold cannot know that. Doing nothing
/// is the honest answer; inventing a boundary here would close a turn whose
/// results never arrived.
#[test]
fn resuming_a_session_with_calls_in_flight_starts_nothing() {
    let mut replayed = reduce(&State::new(key(), 8, 8), &ev(1, user("only", false, 1))).0;
    replayed.foreground = 1;

    let (resumed, effects) = resume(&replayed);
    assert!(effects.is_empty(), "{effects:?}");
    assert_eq!(resumed.phase, Phase::Running);
}

/// Resuming a session that owes nothing starts nothing.
#[test]
fn resuming_a_settled_session_starts_nothing() {
    let s = State::new(key(), 8, 8);
    let (s, _) = reduce(&s, &ev(1, user("only", false, 1)));
    let (s, _) = reduce(
        &s,
        &ev(
            2,
            EventBody::Terminal {
                disposition: Terminal::Achieved,
                counters: RunCounters::default(),
            },
        ),
    );

    let (_, effects) = resume(&s);
    assert!(effects.is_empty());
}

/// A restart is not permission. A session suspended for an approval replays
/// to `Idle` like any finished one, and the only thing separating them is
/// `last_terminal` — so a resume that looked at the phase alone would answer
/// a queued message on behalf of someone who never approved it, and a
/// revoked session would get one more model call out of the bargain.
#[test]
fn resuming_does_not_restart_a_session_that_was_parked() {
    let mut parked = State::new(key(), 8, 8);
    parked.pending_inject.push(EventId::from_raw(2));
    parked.last_terminal = Some(Terminal::Suspended {
        cause: SuspendCause::Approval,
        next: Actor::Owner,
    });

    let (resumed, effects) = resume(&parked);
    assert!(effects.is_empty(), "{effects:?}");
    assert_eq!(resumed.pending_inject.len(), 1, "still owed, still parked");

    let mut revoked = State::new(key(), 8, 8);
    revoked.pending_inject.push(EventId::from_raw(2));
    revoked.revoked = true;
    assert!(resume(&revoked).1.is_empty());
}

/// Resuming twice does what resuming once did, and nothing more.
///
/// A limit rather than a triumph: nothing in the journal distinguishes
/// "decided and never dispatched" from "dispatched and answered with text",
/// so a restart loop asks again each time. Closing that needs a
/// `model_call_started` row.
#[test]
fn resuming_is_idempotent() {
    let replayed = reduce(&State::new(key(), 8, 8), &ev(1, user("only", false, 1))).0;
    let (once, _) = resume(&replayed);
    let (twice, effects) = resume(&once);
    assert_eq!(once.phase, twice.phase);
    assert_eq!(once.model_calls_left, twice.model_calls_left);
    assert!(
        effects
            .iter()
            .any(|e| matches!(e, Effect::CallModel { .. })),
        "the decision is still outstanding until a row says otherwise"
    );
}

fn artifact(id: u128, supersedes: Option<u128>, tree: &str) -> EventBody {
    EventBody::Artifact {
        artifact_id: ArtifactId::from_raw(id),
        supersedes: supersedes.map(ArtifactId::from_raw),
        payload: Payload::inline_text(
            &serde_json::json!({ "tree": tree }).to_string(),
            Class::Operational,
        ),
    }
}

/// Folding an artifact moves both pointers together. Before a revert they are
/// the same value, which is why one looked sufficient.
#[test]
fn an_artifact_advances_both_pointers() {
    let mut s = State::new(key(), 8, 8);
    assert_eq!(s.newest_artifact, None);
    assert_eq!(s.current_artifact, None);

    s = reduce(&s, &ev(1, artifact(1, None, "sha-a"))).0;
    assert_eq!(s.newest_artifact, Some(ArtifactId::from_raw(1)));
    assert_eq!(s.current_artifact, Some(ArtifactId::from_raw(1)));

    s = reduce(&s, &ev(2, artifact(2, Some(1), "sha-b"))).0;
    assert_eq!(s.newest_artifact, Some(ArtifactId::from_raw(2)));
    assert_eq!(s.current_artifact, Some(ArtifactId::from_raw(2)));
}

/// Two folds of the same prefix are equal — the property checkpoints and
/// `State::digest` rely on. A pointer that folded non-deterministically would
/// break replay long before it broke a preview.
#[test]
fn folding_artifacts_is_deterministic() {
    let base = State::new(key(), 8, 8);
    let a = reduce(&base, &ev(1, artifact(1, None, "sha-a"))).0;
    let b = reduce(&base, &ev(1, artifact(1, None, "sha-a"))).0;
    assert_eq!(a.newest_artifact, b.newest_artifact);
    assert_eq!(a.current_artifact, b.current_artifact);
    assert_eq!(a.digest(), b.digest());
}

/// Revert is still a no-op, and this pins that rather than hiding it.
/// `core-loop.md` owns the rules and records them as not yet built, so a fold
/// invented here would be this change deciding someone else's question.
#[test]
fn revert_does_not_move_either_pointer_yet() {
    let s = reduce(&State::new(key(), 8, 8), &ev(1, artifact(1, None, "sha-a"))).0;
    let after = reduce(
        &s,
        &ev(
            2,
            EventBody::Revert {
                to_seq: Seq::from_raw(1),
                client_msg_id: ClientMsgId::from_raw(77),
            },
        ),
    )
    .0;
    assert_eq!(after.newest_artifact, s.newest_artifact);
    assert_eq!(after.current_artifact, s.current_artifact);
}

/// A revert is the user correcting the agent, so the axis records it as a
/// correction, says so at once, and leaves the session running: whether a
/// correction should stop work is the owner's call, not the fold's.
#[test]
fn a_revert_records_a_user_correction() {
    let (after, effects) = reduce(
        &State::new(key(), 8, 8),
        &ev(
            1,
            EventBody::Revert {
                to_seq: Seq::from_raw(0),
                client_msg_id: ClientMsgId::from_raw(1),
            },
        ),
    );
    let snap = project_quality(&after);
    assert_eq!(snap.user_correction, AxisStatus::Fail);
    assert!(!snap.hard_fail(), "a correction does not stop the session");
    assert!(
        effects.iter().any(|e| matches!(
            e,
            Effect::ProjectQuality { snapshot } if snapshot.user_correction == AxisStatus::Fail
        )),
        "projected when it happens: {effects:?}"
    );
    let signal = after.signals.last().unwrap();
    assert_eq!(signal.signal_kind, SignalKind::Hard);
    assert_eq!(signal.confidence, None, "confidence is for judged signals");
}

// ---- approval gates ----

fn held_effect(seq: u64) -> EffectId {
    EffectId::new(
        key().session,
        EpochId::INITIAL,
        Seq::from_raw(seq),
        EffectPath::root(0),
    )
}

fn patch_call(seq: u64) -> EventBody {
    EventBody::ToolCall {
        effect: held_effect(seq),
        capability: CapabilityId::ApplyPatch,
        block: BlockIndex::from_raw(0),
        args: serde_json::json!({ "patch": "p" }),
        pc_label: FlowLabel::new(Class::Operational, Trust::Untrusted),
    }
}

fn gate_on(seq: u64, mode: Approval) -> EventBody {
    EventBody::ApprovalRequired {
        gate_id: GateId::from_raw(u128::from(seq)),
        effect: held_effect(seq),
        capability: CapabilityId::ApplyPatch,
        mode,
        offers: None,
    }
}

fn answer(seq: u64, approved: bool, note: Option<&str>, id: u128) -> EventBody {
    EventBody::Approval {
        gate_id: GateId::from_raw(u128::from(seq)),
        approved,
        note: note.map(str::to_string),
        remember: None,
        by: Approver::Principal,
        client_msg_id: ClientMsgId::from_raw(id),
    }
}

/// Fold `bodies` in order from a fresh session, starting at seq 1.
fn fold(bodies: Vec<EventBody>) -> (State, Vec<Effect>) {
    let mut state = State::new(key(), 8, 16);
    let mut last = Vec::new();
    for (i, body) in bodies.into_iter().enumerate() {
        let (next, effects) = reduce(&state, &ev(i as u64 + 1, body));
        state = next;
        last = effects;
    }
    (state, last)
}

fn suspended_for_approval(state: &State) -> bool {
    state.phase == Phase::Idle
        && state.last_terminal
            == Some(Terminal::Suspended {
                cause: SuspendCause::Approval,
                next: Actor::Owner,
            })
}

#[test]
fn a_lone_held_call_suspends_the_turn() {
    let (s, effects) = fold(vec![
        user("go", false, 1),
        patch_call(2),
        gate_on(2, Approval::Ask),
    ]);
    assert!(suspended_for_approval(&s), "{s:?}");
    assert!(effects
        .iter()
        .any(|e| matches!(e, Effect::EmitTerminal { .. })));
    assert_eq!(s.gates.len(), 1);
    assert_eq!(s.foreground, 1, "the held call is still owed a result");
}

#[test]
fn a_held_call_beside_a_running_one_waits_for_it() {
    let sibling = EventBody::ToolCall {
        effect: held_effect(3),
        capability: CapabilityId::Search,
        block: BlockIndex::from_raw(1),
        args: serde_json::json!({ "q": "docs" }),
        pc_label: FlowLabel::new(Class::Operational, Trust::Untrusted),
    };
    let (s, _) = fold(vec![
        user("go", false, 1),
        patch_call(2),
        sibling,
        gate_on(2, Approval::Ask),
    ]);
    assert_eq!(s.phase, Phase::Running, "the sibling has not landed");

    let (s, effects) = reduce(&s, &ev(5, ok_result(held_effect(3), CapabilityId::Search)));
    assert!(suspended_for_approval(&s), "{s:?}");
    assert!(!effects
        .iter()
        .any(|e| matches!(e, Effect::CallModel { .. })));
}

#[test]
fn approving_runs_the_held_call_as_the_principal() {
    let (s, effects) = fold(vec![
        user("go", false, 1),
        patch_call(2),
        gate_on(2, Approval::Ask),
        answer(2, true, None, 9),
    ]);
    let request = only_dispatch(&effects).expect("dispatch");
    assert_eq!(request.effect, held_effect(2));
    assert_eq!(request.args, serde_json::json!({ "patch": "p" }));
    assert!(!request.initiator_is_model);
    assert_eq!(s.phase, Phase::Running);
    assert!(s.gates.is_empty());
}

/// The approval reopened the turn, so the suspend it answered is history. A
/// restart after the held call's result and before the next model call
/// still owes that model call.
#[test]
fn resuming_an_approved_turn_calls_the_model() {
    let (s, _) = fold(vec![
        user("go", false, 1),
        patch_call(2),
        gate_on(2, Approval::Ask),
        answer(2, true, None, 9),
        ok_result(held_effect(2), CapabilityId::ApplyPatch),
    ]);
    assert_eq!(s.phase, Phase::Running);
    assert_eq!(s.foreground, 0);

    let (_, effects) = resume(&s);
    assert!(
        effects
            .iter()
            .any(|e| matches!(e, Effect::CallModel { .. })),
        "{effects:?}"
    );
}

#[test]
fn declining_answers_the_held_call_and_the_turn_goes_on() {
    let (s, effects) = fold(vec![
        user("go", false, 1),
        patch_call(2),
        gate_on(2, Approval::Ask),
        answer(2, false, Some("wrong file"), 9),
    ]);
    assert_eq!(
        effects,
        vec![Effect::Decline {
            effect: held_effect(2),
            capability: CapabilityId::ApplyPatch,
            block: BlockIndex::from_raw(0),
            why: Declined::Principal {
                note: Some("wrong file".into())
            },
        }]
    );
    assert_eq!(s.phase, Phase::Running);
}

#[test]
fn an_answer_to_no_open_gate_changes_nothing() {
    let (before, _) = fold(vec![
        user("go", false, 1),
        patch_call(2),
        gate_on(2, Approval::Ask),
    ]);
    let (after, effects) = reduce(&before, &ev(4, answer(99, true, None, 9)));
    assert!(effects.is_empty(), "{effects:?}");
    assert_eq!(after.gates, before.gates);
    assert_eq!(after.phase, before.phase);
}

#[test]
fn auto_mode_answers_without_suspending() {
    let auto = EventBody::AutoApprove {
        capability: CapabilityId::ApplyPatch,
        enabled: true,
        client_msg_id: ClientMsgId::from_raw(5),
    };
    let (s, effects) = fold(vec![
        auto.clone(),
        user("go", false, 1),
        patch_call(3),
        gate_on(3, Approval::AskOrAuto),
    ]);
    assert_eq!(s.phase, Phase::Running);
    assert!(s.gates.values().all(|g| g.auto));
    assert!(!effects
        .iter()
        .any(|e| matches!(e, Effect::EmitTerminal { .. })));

    let (s, _) = fold(vec![
        auto,
        user("go", false, 1),
        patch_call(3),
        gate_on(3, Approval::Ask),
    ]);
    assert!(suspended_for_approval(&s));
}

#[test]
fn a_message_while_a_gate_is_open_waits_for_the_answer() {
    let (s, effects) = fold(vec![
        user("go", false, 1),
        patch_call(2),
        gate_on(2, Approval::Ask),
        user("also this", false, 2),
    ]);
    assert!(effects.is_empty(), "{effects:?}");
    assert_eq!(s.pending_gated.len(), 1);
    assert!(s.pending_inject.is_empty());
    assert_eq!(s.gates.len(), 1);
}

#[test]
fn cancelling_withdraws_open_gates() {
    let (s, effects) = fold(vec![
        user("go", false, 1),
        patch_call(2),
        gate_on(2, Approval::Ask),
        EventBody::Cancel {
            client_msg_id: ClientMsgId::from_raw(8),
        },
    ]);
    assert!(effects.contains(&Effect::Decline {
        effect: held_effect(2),
        capability: CapabilityId::ApplyPatch,
        block: BlockIndex::from_raw(0),
        why: Declined::Withdrawn,
    }));
    assert_eq!(s.phase, Phase::Draining);
    assert_eq!(s.drain_cause, Some(DrainCause::Cancelled));
    assert!(s.gates.is_empty());
}

#[test]
fn cancel_at_an_open_gate_withdraws_the_gate_and_the_held_message() {
    let (s, effects) = fold(vec![
        user("go", false, 1),
        patch_call(2),
        gate_on(2, Approval::Ask),
        user("also this", false, 2),
        EventBody::Cancel {
            client_msg_id: ClientMsgId::from_raw(8),
        },
    ]);
    let declines: Vec<_> = effects
        .iter()
        .filter_map(|e| match e {
            Effect::Decline { .. } => Some(e.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(
        declines,
        vec![Effect::Decline {
            effect: held_effect(2),
            capability: CapabilityId::ApplyPatch,
            block: BlockIndex::from_raw(0),
            why: Declined::Withdrawn,
        }],
        "{effects:?}"
    );
    assert!(
        effects.contains(&Effect::WithdrawMessages {
            messages: vec![EventId::from_raw(4)],
        }),
        "{effects:?}"
    );
    assert!(
        !effects
            .iter()
            .any(|e| matches!(e, Effect::CallModel { .. })),
        "{effects:?}"
    );
    assert!(s.gates.is_empty());
    assert!(s.pending_gated.is_empty());
    assert!(s.pending_inject.is_empty());
    assert_eq!(s.phase, Phase::Draining);
    assert_eq!(s.drain_cause, Some(DrainCause::Cancelled));
}

#[test]
fn an_interrupt_withdraws_open_gates_and_redirects() {
    let (s, effects) = fold(vec![
        user("go", false, 1),
        patch_call(2),
        gate_on(2, Approval::Ask),
        user("no, do this instead", true, 2),
    ]);
    assert!(effects.iter().any(|e| matches!(
        e,
        Effect::Decline {
            why: Declined::Withdrawn,
            ..
        }
    )));
    assert_eq!(s.drain_cause, Some(DrainCause::Redirected));
    assert_eq!(s.pending_inject.len(), 1);

    let (_, effects) = reduce(
        &s,
        &ev(5, ok_result(held_effect(2), CapabilityId::ApplyPatch)),
    );
    assert!(
        effects
            .iter()
            .any(|e| matches!(e, Effect::CallModel { .. })),
        "{effects:?}"
    );
}

#[test]
fn a_second_answer_to_an_answered_gate_dispatches_nothing() {
    let (s, effects) = fold(vec![
        user("go", false, 1),
        patch_call(2),
        gate_on(2, Approval::Ask),
        answer(2, true, None, 9),
    ]);
    assert!(effects.iter().any(|e| matches!(e, Effect::Dispatch { .. })));

    let (_, effects) = reduce(&s, &ev(5, answer(2, true, None, 10)));
    assert!(
        effects.is_empty(),
        "a duplicate approval must not dispatch again: {effects:?}"
    );
}

#[test]
fn a_late_background_result_does_not_open_a_turn_past_a_gate() {
    let late = EventBody::BackgroundResult {
        effect: held_effect(40),
        capability: CapabilityId::Search,
        outcome: Outcome::Ok,
        payload: Payload::inline_text("x", Class::Operational),
        classification: Class::Operational,
        trust: Trust::Trusted,
        subtree: None,
    };
    let (s, effects) = fold(vec![
        user("go", false, 1),
        patch_call(2),
        gate_on(2, Approval::Ask),
        late,
    ]);
    assert!(
        !effects
            .iter()
            .any(|e| matches!(e, Effect::CallModel { .. })),
        "{effects:?}"
    );
    assert!(suspended_for_approval(&s));
}

fn record(id: &str) -> GrantScope {
    GrantScope::Record {
        kind: vec![],
        record: vec![serde_json::to_string(id).unwrap()],
    }
}

fn gate_offering(seq: u64, offers: Vec<Remember>) -> EventBody {
    EventBody::ApprovalRequired {
        gate_id: GateId::from_raw(u128::from(seq)),
        effect: held_effect(seq),
        capability: CapabilityId::ApplyPatch,
        mode: Approval::AskOrAuto,
        offers: Some(offers),
    }
}

fn remembering(seq: u64, remember: Remember, id: u128) -> EventBody {
    EventBody::Approval {
        gate_id: GateId::from_raw(u128::from(seq)),
        approved: true,
        note: None,
        remember: Some(remember),
        by: Approver::Principal,
        client_msg_id: ClientMsgId::from_raw(id),
    }
}

#[test]
fn a_remembered_record_answers_the_next_gate_for_it() {
    let offers = |id| vec![Remember::Scope(record(id)), Remember::Tool];
    let (s, _) = fold(vec![
        user("go", false, 1),
        patch_call(2),
        gate_offering(2, offers("1042")),
        remembering(2, Remember::Scope(record("1042")), 9),
        ok_result(held_effect(2), CapabilityId::ApplyPatch),
        patch_call(6),
        gate_offering(6, offers("1042")),
    ]);
    assert!(s
        .grants
        .contains(&(CapabilityId::ApplyPatch, record("1042"))));
    assert!(s.gates.values().all(|g| g.auto), "{:?}", s.gates);

    let (s, _) = fold(vec![
        user("go", false, 1),
        patch_call(2),
        gate_offering(2, offers("1042")),
        remembering(2, Remember::Scope(record("1042")), 9),
        ok_result(held_effect(2), CapabilityId::ApplyPatch),
        patch_call(6),
        gate_offering(6, offers("1043")),
    ]);
    assert!(suspended_for_approval(&s), "a different record asks: {s:?}");
}

#[test]
fn remembering_the_tool_is_auto_mode() {
    let (s, _) = fold(vec![
        user("go", false, 1),
        patch_call(2),
        gate_offering(2, vec![Remember::Tool]),
        remembering(2, Remember::Tool, 9),
    ]);
    assert!(s.auto_approve.contains(&CapabilityId::ApplyPatch));
    assert!(s.grants.is_empty());
}

#[test]
fn a_decline_or_a_stray_answer_remembers_nothing() {
    let mut declined = remembering(2, Remember::Tool, 9);
    if let EventBody::Approval { approved, .. } = &mut declined {
        *approved = false;
    }
    let (s, _) = fold(vec![
        user("go", false, 1),
        patch_call(2),
        gate_offering(2, vec![Remember::Tool]),
        declined,
        remembering(99, Remember::Scope(record("1")), 10),
    ]);
    assert!(s.auto_approve.is_empty());
    assert!(s.grants.is_empty());
}

#[test]
fn a_revoked_scope_no_longer_answers() {
    let (s, _) = fold(vec![
        user("go", false, 1),
        patch_call(2),
        gate_offering(2, vec![Remember::Scope(record("1042"))]),
        remembering(2, Remember::Scope(record("1042")), 9),
        ok_result(held_effect(2), CapabilityId::ApplyPatch),
        EventBody::GrantRevoked {
            capability: CapabilityId::ApplyPatch,
            scope: record("1042"),
            client_msg_id: ClientMsgId::from_raw(11),
        },
        patch_call(7),
        gate_offering(7, vec![Remember::Scope(record("1042"))]),
    ]);
    assert!(s.grants.is_empty());
    assert!(suspended_for_approval(&s), "{s:?}");
}

#[test]
fn a_gate_reads_only_its_journaled_offers() {
    let (s, _) = fold(vec![
        EventBody::AutoApprove {
            capability: CapabilityId::ApplyPatch,
            enabled: true,
            client_msg_id: ClientMsgId::from_raw(5),
        },
        user("go", false, 1),
        patch_call(3),
        gate_offering(3, vec![Remember::Scope(record("1042"))]),
    ]);
    assert!(
        suspended_for_approval(&s),
        "auto mode is on, but this gate did not offer the tool: {s:?}"
    );

    let (s, _) = fold(vec![
        EventBody::AutoApprove {
            capability: CapabilityId::ApplyPatch,
            enabled: true,
            client_msg_id: ClientMsgId::from_raw(5),
        },
        user("go", false, 1),
        patch_call(3),
        gate_on(3, Approval::AskOrAuto),
    ]);
    assert!(
        s.gates.values().all(|g| g.auto),
        "a row without offers folds by the old rule"
    );
}

#[test]
fn covering_picks_the_narrowest_standing_grant() {
    let (s, _) = fold(vec![
        user("go", false, 1),
        patch_call(2),
        gate_offering(2, vec![Remember::Scope(record("1042")), Remember::Tool]),
        remembering(2, Remember::Scope(record("1042")), 9),
        EventBody::AutoApprove {
            capability: CapabilityId::ApplyPatch,
            enabled: true,
            client_msg_id: ClientMsgId::from_raw(12),
        },
    ]);
    let offers = [Remember::Scope(record("1042")), Remember::Tool];
    assert_eq!(
        s.covering(CapabilityId::ApplyPatch, &offers),
        Some(&Remember::Scope(record("1042")))
    );
    assert_eq!(s.covering(CapabilityId::Search, &offers), None);
}

fn ended() -> EventBody {
    EventBody::Terminal {
        disposition: Terminal::Achieved,
        counters: RunCounters::default(),
    }
}

/// The row a fork opens with is provenance: it says where the history came
/// from and changes nothing the session decides.
#[test]
fn a_fork_row_records_where_the_history_came_from() {
    let parent = SessionKey::new(
        TenantId::from_raw(1),
        SubjectId::from_raw(2),
        SessionId::from_raw(9),
    );
    let s = State::new(key(), 8, 8);
    let (s, _) = reduce(&s, &ev(1, user("hi", false, 1)));
    let (s, _) = reduce(&s, &ev(2, ended()));
    let (s, effects) = reduce(
        &s,
        &ev(
            3,
            EventBody::Fork {
                parent,
                at_seq: Seq::from_raw(2),
                bundle_inherited: true,
            },
        ),
    );
    assert_eq!(
        s.fork_of,
        Some(ForkOf {
            parent,
            at_seq: Seq::from_raw(2)
        })
    );
    assert_eq!(s.phase, Phase::Idle);
    assert!(effects.is_empty(), "{effects:?}");
}

/// At rest means between runs with nothing left over: the only place a fork
/// can cut a history without leaving a call unanswered or a message owed.
#[test]
fn a_session_is_at_rest_only_between_runs() {
    let s = State::new(key(), 8, 8);
    assert!(at_rest(&s), "nothing has happened yet");
    let (s, _) = reduce(&s, &ev(1, user("hi", false, 1)));
    assert!(!at_rest(&s), "a run is open");
    let (s, _) = reduce(&s, &ev(2, ended()));
    assert!(at_rest(&s), "the run ended and nothing is owed");

    let mut open = s.clone();
    open.open_effects
        .insert("e".to_string(), CapabilityId::Search);
    assert!(
        !at_rest(&open),
        "a backgrounded call would never answer in the child"
    );

    let mut owed = s.clone();
    owed.pending_inject.push(EventId::from_raw(7));
    assert!(!at_rest(&owed), "a message is owed an answer");
}

/// A terminal that finds a message still owed opens the run that answers it
/// in the same fold, so it is not a rest.
#[test]
fn a_terminal_that_opens_the_next_run_is_not_a_rest() {
    let s = State::new(key(), 8, 8);
    let (s, _) = reduce(&s, &ev(1, user("first", false, 1)));
    let (s, _) = reduce(&s, &ev(2, user("second", false, 2)));
    let (s, _) = reduce(&s, &ev(3, ended()));
    assert_eq!(s.phase, Phase::Running);
    assert!(!at_rest(&s));
}

fn searching() -> State {
    State::new(key(), 8, 16)
        .with_tool_search(std::sync::Arc::new(crate::types::tool_search::sample()))
}

fn tool(name: &'static str) -> CapabilityId {
    CapabilityId::from_static(name)
}

/// An `Ok` result at `seq` whose row says it loaded `loads`.
fn loading(seq: u64, capability: CapabilityId, loads: &[&'static str]) -> JournalEvent {
    ev(
        seq,
        EventBody::CapabilityResult {
            effect: EffectId::new(
                key().session,
                EpochId::INITIAL,
                Seq::from_raw(seq),
                EffectPath::root(0),
            ),
            capability,
            outcome: Outcome::Ok,
            payload: Payload::inline_text("{}", Class::Operational),
            classification: Class::Operational,
            trust: Trust::Trusted,
            subtree: None,
            loads: loads.iter().copied().map(tool).collect(),
            block: BlockIndex::from_raw(0),
            refused: false,
        },
    )
}

fn finished(seq: u64) -> JournalEvent {
    ev(
        seq,
        EventBody::Terminal {
            disposition: Terminal::Achieved,
            counters: RunCounters::default(),
        },
    )
}

#[test]
fn opening_a_run_counts_and_a_message_joining_one_does_not() {
    let s = searching();
    assert_eq!(s.runs, 0);
    let (s, _) = reduce(&s, &ev(1, user("hello", false, 1)));
    assert_eq!(s.runs, 1);
    let (s, _) = reduce(&s, &ev(2, user("and also", false, 2)));
    assert_eq!(
        s.runs, 1,
        "a message folded into a running run opens nothing"
    );
}

#[test]
fn a_result_loads_its_deferred_tools_and_ignores_the_rest() {
    let s = reduce(&searching(), &ev(1, user("hello", false, 1))).0;
    let (s, _) = reduce(
        &s,
        &loading(
            2,
            CapabilityId::SearchTools,
            &["run_kpi", "get_ticket", "find_transaction"],
        ),
    );
    assert_eq!(
        s.loaded.keys().copied().collect::<Vec<_>>(),
        vec![tool("find_transaction"), tool("run_kpi")],
        "get_ticket is in no group, so it is core and never loaded"
    );
    assert_eq!(
        s.loaded[&tool("run_kpi")],
        Loaded {
            loaded_run: 1,
            last_used_run: 1
        }
    );
}

#[test]
fn a_session_without_a_policy_loads_nothing() {
    let s = reduce(&State::new(key(), 8, 16), &ev(1, user("hello", false, 1))).0;
    let (s, _) = reduce(&s, &loading(2, CapabilityId::SearchTools, &["run_kpi"]));
    assert!(s.loaded.is_empty());
}

#[test]
fn calling_a_loaded_tool_marks_it_used_in_this_run() {
    let s = reduce(&searching(), &ev(1, user("hello", false, 1))).0;
    let s = reduce(&s, &loading(2, CapabilityId::SearchTools, &["run_kpi"])).0;
    let s = reduce(&s, &finished(3)).0;
    let s = reduce(&s, &ev(4, user("again", false, 2))).0;
    assert_eq!(s.runs, 2);
    let (_, call) = card_call(tool("run_kpi"), 5, 0);
    let (s, _) = reduce(&s, &call);
    assert_eq!(
        s.loaded[&tool("run_kpi")],
        Loaded {
            loaded_run: 1,
            last_used_run: 2
        }
    );
}

#[test]
fn loading_a_loaded_tool_again_refreshes_its_use_and_keeps_its_load() {
    let s = reduce(&searching(), &ev(1, user("hello", false, 1))).0;
    let s = reduce(&s, &loading(2, CapabilityId::SearchTools, &["run_kpi"])).0;
    let s = reduce(&s, &finished(3)).0;
    let s = reduce(&s, &ev(4, user("again", false, 2))).0;
    let (s, _) = reduce(&s, &loading(5, CapabilityId::LoadSkill, &["run_kpi"]));
    assert_eq!(
        s.loaded[&tool("run_kpi")],
        Loaded {
            loaded_run: 1,
            last_used_run: 2
        }
    );
}

/// A session under `sample()` with cleanup set to `limit` and `idle`, at
/// run `runs`, with `loaded` as `(tool, last_used_run)`.
fn with_loaded(limit: u32, idle: u32, runs: u32, loaded: &[(&'static str, u32)]) -> State {
    let mut policy = crate::types::tool_search::sample();
    policy.loaded_limit = limit;
    policy.idle_runs = idle;
    let mut s = State::new(key(), 8, 16).with_tool_search(std::sync::Arc::new(policy));
    s.runs = runs;
    for (name, last) in loaded {
        s.loaded.insert(
            tool(name),
            Loaded {
                loaded_run: 0,
                last_used_run: *last,
            },
        );
        s.loaded_at.insert(tool(name), Seq::ZERO);
    }
    s
}

#[test]
fn cleanup_waits_until_more_than_the_limit_are_loaded() {
    let s = with_loaded(2, 0, 9, &[("run_kpi", 0), ("bi_plan", 0)]);
    assert!(to_unload(&s).is_empty());
}

#[test]
fn cleanup_drops_the_longest_idle_first_and_stops_at_the_limit() {
    let s = with_loaded(
        2,
        3,
        9,
        &[
            ("run_kpi", 2),
            ("bi_plan", 1),
            ("run_report", 1),
            ("find_transaction", 8),
        ],
    );
    assert_eq!(
        to_unload(&s),
        vec![tool("bi_plan"), tool("run_report")],
        "two over the limit; the two used longest ago go, ties by id"
    );
}

#[test]
fn cleanup_keeps_everything_when_nothing_is_idle_long_enough() {
    let s = with_loaded(1, 20, 9, &[("run_kpi", 5), ("bi_plan", 6)]);
    assert!(to_unload(&s).is_empty(), "over the limit stays over it");
}

/// Every small configuration: what cleanup drops was loaded and idle, it
/// never takes the set below the limit, and no tool it keeps idle was used
/// longer ago than one it dropped.
#[test]
fn cleanup_holds_its_rules_over_every_small_configuration() {
    let names = ["bi_plan", "run_report", "run_kpi", "find_transaction"];
    for limit in 0..4u32 {
        for idle in 0..4u32 {
            let policy = {
                let mut p = crate::types::tool_search::sample();
                p.loaded_limit = limit;
                p.idle_runs = idle;
                std::sync::Arc::new(p)
            };
            for runs in 0..6u32 {
                for code in 0..5u32.pow(4) {
                    let mut loaded = Vec::new();
                    let mut rest = code;
                    for name in names {
                        let slot = rest % 5;
                        rest /= 5;
                        if slot > 0 {
                            loaded.push((name, (slot - 1).min(runs)));
                        }
                    }
                    let mut s = State::new(key(), 8, 16).with_tool_search(policy.clone());
                    s.runs = runs;
                    for (name, last) in &loaded {
                        s.loaded.insert(
                            tool(name),
                            Loaded {
                                loaded_run: 0,
                                last_used_run: *last,
                            },
                        );
                    }
                    let out = to_unload(&s);
                    let kept = s.loaded.len() - out.len();
                    assert!(out.iter().all(|t| s.loaded.contains_key(t)));
                    assert!(
                        out.is_empty() || kept >= limit as usize,
                        "below the limit: {loaded:?} limit {limit}"
                    );
                    let is_idle =
                        |t: &CapabilityId| s.loaded[t].last_used_run.saturating_add(idle) <= runs;
                    assert!(out.iter().all(is_idle), "dropped a fresh tool: {loaded:?}");
                    let eligible = s.loaded.keys().filter(|t| is_idle(t)).count();
                    let excess = s.loaded.len().saturating_sub(limit as usize);
                    assert_eq!(
                        out.len(),
                        eligible.min(excess),
                        "dropped too few: {loaded:?} limit {limit} idle {idle}"
                    );
                    let newest_dropped = out.iter().map(|t| s.loaded[t].last_used_run).max();
                    if let Some(newest) = newest_dropped {
                        assert!(
                            s.loaded
                                .iter()
                                .filter(|(t, _)| !out.contains(t) && is_idle(t))
                                .all(|(_, l)| l.last_used_run >= newest),
                            "kept an older idle tool: {loaded:?}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn opening_a_run_unloads_before_the_model_is_called() {
    let s = with_loaded(
        2,
        3,
        5,
        &[("run_kpi", 1), ("bi_plan", 2), ("find_transaction", 5)],
    );
    let (s, effects) = reduce(&s, &ev(1, user("hello", false, 1)));
    assert_eq!(s.runs, 6);
    assert_eq!(
        s.loaded.keys().copied().collect::<Vec<_>>(),
        vec![tool("bi_plan"), tool("find_transaction")]
    );
    let unload = effects
        .iter()
        .position(|e| {
            *e == Effect::UnloadTools {
                tools: vec![tool("run_kpi")],
                decision_seq: Seq::from_raw(1),
                last_used: std::collections::BTreeMap::from([(tool("run_kpi"), 1)]),
            }
        })
        .expect("the record of the drop");
    let call = effects
        .iter()
        .position(|e| matches!(e, Effect::CallModel { .. }))
        .expect("the run's model call");
    assert!(unload < call, "the record precedes the call: {effects:?}");
}

#[test]
fn folding_the_unload_record_changes_nothing_the_opening_did_not() {
    let s = with_loaded(
        2,
        3,
        5,
        &[("run_kpi", 1), ("bi_plan", 2), ("find_transaction", 5)],
    );
    let (opened, _) = reduce(&s, &ev(1, user("hello", false, 1)));
    let (recorded, effects) = reduce(
        &opened,
        &ev(
            2,
            EventBody::ToolsUnloaded {
                tools: vec![tool("run_kpi")],
                decision_seq: None,
            },
        ),
    );
    assert_eq!(recorded.loaded, opened.loaded);
    assert!(effects.is_empty());
}

#[test]
fn a_delayed_unload_record_does_not_remove_a_later_reload() {
    // This loaded state can come from replay before a resume-only unload was
    // decided; replay has no row to fold for that decision yet. A later load
    // refreshes its sequence before the delayed audit row is appended.
    let state = with_loaded(2, 3, 5, &[("run_kpi", 1)]);
    let (reloaded, _) = reduce(&state, &loading(3, CapabilityId::SearchTools, &["run_kpi"]));
    assert_eq!(reloaded.loaded_at[&tool("run_kpi")], Seq::from_raw(3));
    let (after, effects) = reduce(
        &reloaded,
        &ev(
            4,
            EventBody::ToolsUnloaded {
                tools: vec![tool("run_kpi")],
                decision_seq: Some(Seq::from_raw(2)),
            },
        ),
    );
    assert_eq!(after.loaded, reloaded.loaded);
    assert_eq!(after.loaded_at, reloaded.loaded_at);
    assert!(effects.is_empty());
}

#[test]
fn an_unload_audit_for_a_resume_only_decision_removes_an_older_load() {
    let mut state = with_loaded(2, 3, 5, &[("run_kpi", 1)]);
    state.loaded_at.insert(tool("run_kpi"), Seq::from_raw(2));
    let (after, _) = reduce(
        &state,
        &ev(
            9,
            EventBody::ToolsUnloaded {
                tools: vec![tool("run_kpi")],
                decision_seq: Some(Seq::from_raw(4)),
            },
        ),
    );
    assert!(!after.loaded.contains_key(&tool("run_kpi")));
    assert!(!after.loaded_at.contains_key(&tool("run_kpi")));
}

/// Folding a journal twice gives the same loaded set, and folding a prefix
/// gives the set a fork cut at that prefix would inherit.
#[test]
fn replay_and_a_fork_reproduce_the_loaded_set() {
    let events = [
        ev(1, user("hello", false, 1)),
        loading(2, CapabilityId::SearchTools, &["run_kpi", "bi_plan"]),
        finished(3),
        ev(4, user("again", false, 2)),
        loading(5, CapabilityId::LoadSkill, &["post_pending_txns"]),
        finished(6),
    ];
    let fold = |upto: usize| {
        events[..upto]
            .iter()
            .fold(searching(), |s, e| reduce(&s, e).0)
    };
    assert_eq!(fold(events.len()).loaded, fold(events.len()).loaded);
    let at_cut = fold(3);
    assert_eq!(
        at_cut.loaded.keys().copied().collect::<Vec<_>>(),
        vec![tool("bi_plan"), tool("run_kpi")]
    );
    assert_eq!(fold(events.len()).loaded.len(), 3);
}

fn declined_not_loaded(effects: &[Effect]) -> Option<Reveal> {
    effects.iter().find_map(|e| match e {
        Effect::Decline {
            why: Declined::NotLoaded { via, .. },
            ..
        } => Some(via.clone()),
        _ => None,
    })
}

#[test]
fn a_searchable_tool_that_is_not_loaded_is_declined_naming_its_group() {
    let s = reduce(&searching(), &ev(1, user("hello", false, 1))).0;
    let (_, call) = card_call(tool("run_kpi"), 2, 0);
    let (s, effects) = reduce(&s, &call);
    assert!(only_dispatch(&effects).is_none());
    assert_eq!(
        declined_not_loaded(&effects),
        Some(Reveal::Search { group: "bi".into() })
    );
    assert!(
        !s.loaded.contains_key(&tool("run_kpi")),
        "a declined call loads nothing and marks nothing used"
    );
}

#[test]
fn a_skill_only_tool_that_is_not_loaded_names_the_skills_that_load_it() {
    let s = reduce(&searching(), &ev(1, user("hello", false, 1))).0;
    let (_, call) = card_call(tool("post_pending_txns"), 2, 0);
    let (_, effects) = reduce(&s, &call);
    assert_eq!(
        declined_not_loaded(&effects),
        Some(Reveal::Skills {
            skills: vec!["bookkeeping".into()]
        })
    );
}

#[test]
fn a_loaded_tool_dispatches() {
    let s = reduce(&searching(), &ev(1, user("hello", false, 1))).0;
    let s = reduce(&s, &loading(2, CapabilityId::SearchTools, &["run_kpi"])).0;
    let (_, call) = card_call(tool("run_kpi"), 3, 0);
    let (_, effects) = reduce(&s, &call);
    assert!(only_dispatch(&effects).is_some());
    assert_eq!(declined_not_loaded(&effects), None);
}

#[test]
fn a_core_tool_is_never_declined_for_not_being_loaded() {
    let s = reduce(&searching(), &ev(1, user("hello", false, 1))).0;
    let (_, call) = card_call(tool("get_ticket"), 2, 0);
    let (_, effects) = reduce(&s, &call);
    assert!(only_dispatch(&effects).is_some());
}

#[test]
fn without_a_policy_nothing_is_declined_for_not_being_loaded() {
    let s = reduce(&State::new(key(), 8, 16), &ev(1, user("hello", false, 1))).0;
    let (_, call) = card_call(tool("run_kpi"), 2, 0);
    let (_, effects) = reduce(&s, &call);
    assert!(only_dispatch(&effects).is_some());
}

fn offered() -> Vec<CapabilityId> {
    [
        "get_ticket",
        "load_skill",
        "search_tools",
        "run_kpi",
        "bi_plan",
        "find_transaction",
        "post_pending_txns",
    ]
    .into_iter()
    .map(tool)
    .collect()
}

fn names(set: &std::collections::BTreeSet<CapabilityId>) -> Vec<&str> {
    set.iter().map(CapabilityId::as_str).collect()
}

#[test]
fn without_a_policy_every_offered_tool_is_visible() {
    let s = State::new(key(), 8, 16);
    assert_eq!(s.visible_tools(&offered()).len(), offered().len());
}

#[test]
fn with_a_policy_core_and_loaded_tools_and_search_are_visible() {
    let s = reduce(&searching(), &ev(1, user("hello", false, 1))).0;
    let s = reduce(&s, &loading(2, CapabilityId::SearchTools, &["run_kpi"])).0;
    assert_eq!(
        names(&s.visible_tools(&offered())),
        vec!["get_ticket", "load_skill", "run_kpi", "search_tools"]
    );
}

#[test]
fn search_is_not_offered_when_every_group_is_skill_only() {
    let mut policy = crate::types::tool_search::sample();
    for group in policy.groups.values_mut() {
        group.search = false;
    }
    let s = State::new(key(), 8, 16).with_tool_search(std::sync::Arc::new(policy));
    assert_eq!(
        names(&s.visible_tools(&offered())),
        vec!["get_ticket", "load_skill"]
    );
}

#[test]
fn task_boundary_resets_flow_only_when_idle_and_clean_and_recall_joins_flow() {
    use crate::types::knowledge::{Entry, EntryScope, Recalled};

    // Clean untrusted read (no mutation) -> TaskBoundary resets flow when Idle.
    let s = State::new(key(), 8, 16);
    let (s, _) = reduce(
        &s,
        &ev(
            1,
            EventBody::CapabilityResult {
                effect: EffectId::new(
                    key().session,
                    EpochId::INITIAL,
                    Seq::from_raw(1),
                    EffectPath::root(0),
                ),
                capability: CapabilityId::Search,
                outcome: Outcome::Ok,
                payload: Payload::inline_text("hit", Class::CustomerContent),
                classification: Class::CustomerContent,
                trust: Trust::Untrusted,
                subtree: None,
                loads: vec![],
                block: BlockIndex::from_raw(0),
                refused: false,
            },
        ),
    );
    assert_eq!(s.flow.trust, Trust::Untrusted);
    assert!(!s.mutated_while_untrusted);
    let (s, _) = reduce(
        &s,
        &ev(
            2,
            EventBody::TaskBoundary {
                through: Seq::from_raw(1),
                client_msg_id: None,
            },
        ),
    );
    assert_eq!(s.flow, FlowLabel::operational_trusted());

    // Org Operational recall keeps Trusted; Personal Sensitive recall raises Class
    // while keeping Trusted (harvested from the user's own turns, not untrusted external data).
    let (s, _) = reduce(
        &s,
        &ev(
            3,
            EventBody::KnowledgeRecalled {
                recalled: Recalled {
                    entries: vec![Entry::new(
                        "convention",
                        "team",
                        Payload::inline_text("ok", Class::Operational),
                    )
                    .with_scope(EntryScope::Org)],
                    edges: vec![],
                },
                digest: ContentDigest::digest(b"org"),
            },
        ),
    );
    assert_eq!(s.flow, FlowLabel::operational_trusted());

    let (s, _) = reduce(
        &s,
        &ev(
            4,
            EventBody::KnowledgeRecalled {
                recalled: Recalled {
                    entries: vec![Entry::new(
                        "topic",
                        "priv",
                        Payload::inline_text("pii", Class::Sensitive),
                    )
                    .with_scope(EntryScope::Personal)],
                    edges: vec![],
                },
                digest: ContentDigest::digest(b"pers"),
            },
        ),
    );
    assert_eq!(s.flow, FlowLabel::new(Class::Sensitive, Trust::Trusted));

    // Reading untrusted external content flips trust to Untrusted.
    let (s, _) = reduce(
        &s,
        &ev(
            5,
            EventBody::CapabilityResult {
                effect: EffectId::new(
                    key().session,
                    EpochId::INITIAL,
                    Seq::from_raw(5),
                    EffectPath::root(0),
                ),
                capability: CapabilityId::Search,
                outcome: Outcome::Ok,
                payload: Payload::inline_text("external", Class::CustomerContent),
                classification: Class::CustomerContent,
                trust: Trust::Untrusted,
                subtree: None,
                loads: vec![],
                block: BlockIndex::from_raw(0),
                refused: false,
            },
        ),
    );
    assert_eq!(s.flow, FlowLabel::new(Class::Sensitive, Trust::Untrusted));

    // Refused mutating capability while untrusted does NOT set mutated_while_untrusted
    // because nothing actually executed.
    let (s_refused, _) = reduce(
        &s,
        &ev(
            6,
            EventBody::CapabilityResult {
                effect: EffectId::new(
                    key().session,
                    EpochId::INITIAL,
                    Seq::from_raw(5),
                    EffectPath::root(0),
                ),
                capability: CapabilityId::ApplyPatch,
                outcome: Outcome::Failed,
                payload: Payload::inline_text("refused", Class::Operational),
                classification: Class::Operational,
                trust: Trust::Trusted,
                subtree: None,
                loads: vec![],
                block: BlockIndex::from_raw(0),
                refused: true,
            },
        ),
    );
    assert!(
        !s_refused.mutated_while_untrusted,
        "pre-execution refusal must not taint future task boundaries"
    );
    let (s_after_refused_tb, _) = reduce(
        &s_refused,
        &ev(
            6,
            EventBody::TaskBoundary {
                through: Seq::from_raw(5),
                client_msg_id: None,
            },
        ),
    );
    assert_eq!(
        s_after_refused_tb.flow,
        FlowLabel::operational_trusted(),
        "TaskBoundary resets flow after a refused mutation"
    );

    // Mutating capability while untrusted sets mutated_while_untrusted -> TaskBoundary preserves flow.
    let (s, _) = reduce(
        &s,
        &ev(
            5,
            EventBody::CapabilityResult {
                effect: EffectId::new(
                    key().session,
                    EpochId::INITIAL,
                    Seq::from_raw(5),
                    EffectPath::root(0),
                ),
                capability: CapabilityId::ApplyPatch,
                outcome: Outcome::Ok,
                payload: Payload::inline_text("patched", Class::Operational),
                classification: Class::Operational,
                trust: Trust::Trusted,
                subtree: None,
                loads: vec![],
                block: BlockIndex::from_raw(0),
                refused: false,
            },
        ),
    );
    assert!(s.mutated_while_untrusted);
    let (s, _) = reduce(
        &s,
        &ev(
            6,
            EventBody::TaskBoundary {
                through: Seq::from_raw(5),
                client_msg_id: None,
            },
        ),
    );
    assert_eq!(
        s.flow,
        FlowLabel::new(Class::Sensitive, Trust::Untrusted),
        "flow preserved after untrusted mutation"
    );
}

#[test]
fn mutated_while_untrusted_tracks_dispatch_time_trust_not_fold_time_trust() {
    let eff = |seq: u64| {
        EffectId::new(
            key().session,
            EpochId::INITIAL,
            Seq::from_raw(seq),
            EffectPath::root(0),
        )
    };
    let s = State::new(key(), 8, 16);
    // Batch emits Search (seq 1) and ApplyPatch (seq 2) while flow is Trusted.
    let (s, _) = reduce(
        &s,
        &ev(
            1,
            EventBody::ToolCall {
                effect: eff(1),
                capability: CapabilityId::Search,
                args: serde_json::json!({}),
                pc_label: FlowLabel::operational_trusted(),
                block: BlockIndex::from_raw(0),
            },
        ),
    );
    let (s, _) = reduce(
        &s,
        &ev(
            2,
            EventBody::ToolCall {
                effect: eff(2),
                capability: CapabilityId::ApplyPatch,
                args: serde_json::json!({}),
                pc_label: FlowLabel::operational_trusted(),
                block: BlockIndex::from_raw(1),
            },
        ),
    );
    // Search folds first and taints flow to Untrusted.
    let (s, _) = reduce(
        &s,
        &ev(
            3,
            EventBody::CapabilityResult {
                effect: eff(1),
                capability: CapabilityId::Search,
                outcome: Outcome::Ok,
                payload: Payload::inline_text("hit", Class::CustomerContent),
                classification: Class::CustomerContent,
                trust: Trust::Untrusted,
                subtree: None,
                loads: vec![],
                block: BlockIndex::from_raw(0),
                refused: false,
            },
        ),
    );
    assert_eq!(s.flow.trust, Trust::Untrusted);
    // ApplyPatch folds second — it was dispatched while Trusted, so it MUST NOT
    // set mutated_while_untrusted.
    let (s, _) = reduce(
        &s,
        &ev(
            4,
            EventBody::CapabilityResult {
                effect: eff(2),
                capability: CapabilityId::ApplyPatch,
                outcome: Outcome::Ok,
                payload: Payload::inline_text("ok", Class::Operational),
                classification: Class::Operational,
                trust: Trust::Trusted,
                subtree: None,
                loads: vec![],
                block: BlockIndex::from_raw(1),
                refused: false,
            },
        ),
    );
    assert!(
        !s.mutated_while_untrusted,
        "mutation dispatched while trusted must not poison future task boundaries"
    );
    let (s_reset, _) = reduce(
        &s,
        &ev(
            5,
            EventBody::TaskBoundary {
                through: Seq::from_raw(4),
                client_msg_id: None,
            },
        ),
    );
    assert_eq!(s_reset.flow, FlowLabel::operational_trusted());

    // Now test the approval-gate path: ApplyPatch raised while Trusted,
    // tainted before approval, then approved and dispatched while Untrusted.
    let s2 = State::new(key(), 8, 16);
    let (s2, _) = reduce(
        &s2,
        &ev(
            1,
            EventBody::ToolCall {
                effect: eff(1),
                capability: CapabilityId::Search,
                args: serde_json::json!({}),
                pc_label: FlowLabel::operational_trusted(),
                block: BlockIndex::from_raw(0),
            },
        ),
    );
    let (s2, _) = reduce(
        &s2,
        &ev(
            2,
            EventBody::ToolCall {
                effect: eff(2),
                capability: CapabilityId::ApplyPatch,
                args: serde_json::json!({}),
                pc_label: FlowLabel::operational_trusted(),
                block: BlockIndex::from_raw(1),
            },
        ),
    );
    let gate_id = GateId::from_raw(77);
    let (s2, _) = reduce(
        &s2,
        &ev(
            3,
            EventBody::ApprovalRequired {
                gate_id,
                effect: eff(2),
                capability: CapabilityId::ApplyPatch,
                mode: Approval::Ask,
                offers: None,
            },
        ),
    );
    // Sibling Search taints session before gate is approved.
    let (s2, _) = reduce(
        &s2,
        &ev(
            4,
            EventBody::CapabilityResult {
                effect: eff(1),
                capability: CapabilityId::Search,
                outcome: Outcome::Ok,
                payload: Payload::inline_text("hit", Class::CustomerContent),
                classification: Class::CustomerContent,
                trust: Trust::Untrusted,
                subtree: None,
                loads: vec![],
                block: BlockIndex::from_raw(0),
                refused: false,
            },
        ),
    );
    let (s2, _) = reduce(
        &s2,
        &ev(
            5,
            EventBody::Approval {
                gate_id,
                approved: true,
                remember: None,
                note: None,
                by: Approver::Principal,
                client_msg_id: ClientMsgId::from_bytes([0x55; 16]),
            },
        ),
    );
    let (s2, _) = reduce(
        &s2,
        &ev(
            6,
            EventBody::CapabilityResult {
                effect: eff(2),
                capability: CapabilityId::ApplyPatch,
                outcome: Outcome::Ok,
                payload: Payload::inline_text("ok", Class::Operational),
                classification: Class::Operational,
                trust: Trust::Trusted,
                subtree: None,
                loads: vec![],
                block: BlockIndex::from_raw(1),
                refused: false,
            },
        ),
    );
    assert!(
        s2.mutated_while_untrusted,
        "mutation dispatched after approval under untrusted flow must set mutated_while_untrusted"
    );
}
