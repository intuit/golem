//! One contract, checked against every adapter.
//!
//! Stored rows must replay what the adapter assigned. `MemoryJournal` holds
//! `JournalEvent` structs and so cannot exhibit a serde fault at all; only a
//! storage adapter encodes a body and reads it back. Holding both to the same
//! claims is the only way a disagreement shows up as a failure rather than as
//! a production surprise, since the adapter a deployment runs is never the
//! one the port's own tests covered.
//!
//! Adapters live in their own crates, so these helpers are public rather than
//! `#[cfg(test)]`: `golem-journal-sqlite` cannot reach a test-only module here.
//! The durability claims take a factory instead of an instance, because
//! proving bytes survived means dropping the handle and opening it again.

#![allow(clippy::unwrap_used)]

use crate::types::*;

use crate::journal::{CowHandle, FencedWriter, JournalError, JournalPort};

/// The session every claim below writes to.
pub fn session_key() -> SessionKey {
    SessionKey::new(
        TenantId::from_raw(0x11),
        SubjectId::from_raw(0x22),
        SessionId::from_raw(0x33),
    )
}

/// Max-width ids, to catch a column that silently narrows one.
pub fn boundary_session_key() -> SessionKey {
    SessionKey::new(
        TenantId::from_raw(u128::MAX),
        SubjectId::from_raw(u128::MAX),
        SessionId::from_raw(u128::MAX),
    )
}

/// Adding an `EventBody` variant breaks this match, which is the point:
/// [`every_body`] must gain a case for it too.
fn _every_variant_is_covered(body: &EventBody) {
    match body {
        EventBody::UserMessage { .. } => {}
        EventBody::Approval { .. } => {}
        EventBody::Fork { .. } => {}
        EventBody::Cancel { .. } => {}
        EventBody::MessagesWithdrawn { .. } => {}
        EventBody::ToolsUnloaded { .. } => {}
        EventBody::Revert { .. } => {}
        EventBody::Invoke { .. } => {}
        EventBody::Artifact { .. } => {}
        EventBody::ModelTextBlock { .. } => {}
        EventBody::ToolCall { .. } => {}
        EventBody::ModelInterrupted { .. } => {}
        EventBody::CapabilityResult { .. } => {}
        EventBody::BackgroundResult { .. } => {}
        EventBody::Budget { .. } => {}
        EventBody::BudgetReserved { .. } => {}
        EventBody::Epoch { .. } => {}
        EventBody::ApprovalRequired { .. } => {}
        EventBody::AutoApprove { .. } => {}
        EventBody::GrantRevoked { .. } => {}
        EventBody::ToolBackgrounded { .. } => {}
        EventBody::Terminal { .. } => {}
        EventBody::AuthzRevoked { .. } => {}
        EventBody::QualitySignal(_) => {}
        EventBody::Checkpoint { .. } => {}
        EventBody::DeliveryAck { .. } => {}
        EventBody::Compaction { .. } => {}
        EventBody::TaskBoundary { .. } => {}
        EventBody::ContextStatus { .. } => {}
        EventBody::KnowledgeRecalled { .. } => {}
        EventBody::TimerFired { .. } => {}
    }
}

fn distinctive_counters() -> RunCounters {
    RunCounters {
        self_model_calls: 11,
        subtree_model_calls: 22,
        self_tool_executions: 33,
        subtree_tool_executions: 44,
        self_auto_continues: 55,
        subtree_auto_continues: 66,
        self_compaction: 77,
        subtree_compaction: 88,
        self_verify_llm: 99,
        subtree_verify_llm: 100,
    }
}

fn sample_effect() -> EffectId {
    EffectId::new(
        SessionId::from_raw(0xAA),
        EpochId::from_raw(7),
        Seq::from_raw(8),
        EffectPath::root(3),
    )
}

/// One populated value of every `EventBody` variant.
///
/// Fields carry distinctive values so a column that drops or defaults one
/// fails rather than comparing equal by luck.
pub fn every_body() -> Vec<EventBody> {
    let data_ref = DataRef {
        digest: ContentDigest::from_bytes([0xAB; 32]),
        class: Class::Sensitive,
        source_subject: SubjectId::from_raw(0xDE),
    };
    let bodies = vec![
        EventBody::UserMessage {
            text: Payload::inline_text("user-roundtrip", Class::CustomerContent),
            interrupt: true,
            client_msg_id: ClientMsgId::from_raw(101),
            source: EventSource::Transport,
            attachments: Vec::new(),
        },
        EventBody::Approval {
            gate_id: GateId::from_raw(102),
            approved: false,
            note: Some("needs review".into()),
            remember: None,
            by: Approver::Principal,
            client_msg_id: ClientMsgId::from_raw(103),
        },
        EventBody::Fork {
            parent: SessionKey::new(
                TenantId::from_raw(5),
                SubjectId::from_raw(6),
                SessionId::from_raw(7),
            ),
            at_seq: Seq::from_raw(4),
            bundle_inherited: true,
        },
        EventBody::Cancel {
            client_msg_id: ClientMsgId::from_raw(104),
        },
        EventBody::MessagesWithdrawn {
            messages: vec![EventId::from_raw(105), EventId::from_raw(106)],
        },
        EventBody::ToolsUnloaded {
            tools: vec![CapabilityId::from_static("run_kpi")],
            decision_seq: Some(Seq::from_raw(1)),
        },
        EventBody::Revert {
            to_seq: Seq::from_raw(2),
            client_msg_id: ClientMsgId::from_raw(105),
        },
        EventBody::Invoke {
            capability: CapabilityId::ReadFiles,
            args: serde_json::json!({"path": "/tmp/golem-roundtrip"}),
            client_msg_id: ClientMsgId::from_raw(106),
        },
        EventBody::Artifact {
            artifact_id: ArtifactId::from_raw(107),
            supersedes: Some(ArtifactId::from_raw(108)),
            payload: Payload::Ref(data_ref.clone()),
        },
        EventBody::ModelTextBlock {
            block: 9,
            text: Payload::Inline {
                bytes: vec![0xC0, 0xFF, 0xEE],
                class: Class::Operational,
            },
            source: EventSource::Model,
            model: None,
        },
        EventBody::ToolCall {
            effect: sample_effect(),
            capability: CapabilityId::SearchDocs,
            block: BlockIndex::from_raw(10),
            args: serde_json::json!({"q": "journal roundtrip"}),
            pc_label: FlowLabel::new(Class::Sensitive, Trust::Untrusted),
        },
        EventBody::ModelInterrupted {
            cause: InterruptCause::LeaseTakeover,
        },
        EventBody::CapabilityResult {
            effect: sample_effect(),
            capability: CapabilityId::ApplyPatch,
            outcome: Outcome::Conflict,
            // Deliberately not `Operational`: a classification that silently
            // downgraded on write would still match the lowest class, so the
            // fixture has to sit above it for the comparison to mean anything.
            payload: Payload::inline_text("cap-result", Class::CustomerContent),
            classification: Class::CustomerContent,
            trust: Trust::Trusted,
            subtree: None,
            // Non-empty, so an adapter that drops `loads` fails the round trip.
            loads: vec![CapabilityId::from_static("run_kpi")],
            block: BlockIndex::from_raw(11),
            refused: true,
        },
        EventBody::BackgroundResult {
            effect: sample_effect(),
            capability: CapabilityId::RunTests,
            outcome: Outcome::Pending,
            payload: Payload::Tombstone {
                digest: ContentDigest::from_bytes([0xCD; 32]),
                class: Class::Sensitive,
            },
            classification: Class::Sensitive,
            trust: Trust::Untrusted,
            subtree: None,
        },
        EventBody::Budget {
            budget_kind: BudgetKind::Tokens,
            remaining: 12_345,
        },
        EventBody::BudgetReserved {
            child_hint: ChildHint::from_raw(109),
            allowance: BudgetAllowance::new(13, 14),
        },
        EventBody::Epoch {
            pin: EpochPin {
                bundle: BundleHash::from_bytes([0x01; 32]),
                resolution: ResolutionHash::from_bytes([0x02; 32]),
                runtime: RuntimeCompatId::from_bytes([0x03; 32]),
                assignment: None,
                experiment_key: None,
                config_fallback: true,
                build_id: "roundtrip-build-42".into(),
                resolved_model: "gpt-roundtrip".into(),
            },
        },
        EventBody::ApprovalRequired {
            gate_id: GateId::from_raw(110),
            effect: sample_effect(),
            capability: CapabilityId::ApplyPatch,
            mode: Approval::AskOrAuto,
            offers: Some(vec![Remember::Tool]),
        },
        EventBody::AutoApprove {
            capability: CapabilityId::ApplyPatch,
            enabled: true,
            client_msg_id: ClientMsgId::from_raw(117),
        },
        EventBody::GrantRevoked {
            capability: CapabilityId::ApplyPatch,
            scope: GrantScope::Record {
                kind: vec![],
                record: vec!["\"1042\"".into()],
            },
            client_msg_id: ClientMsgId::from_raw(118),
        },
        EventBody::ToolBackgrounded {
            effect: sample_effect(),
            client_msg_id: ClientMsgId::from_raw(116),
        },
        EventBody::Terminal {
            disposition: Terminal::Suspended {
                cause: SuspendCause::Budget,
                next: Actor::Other(RoleId::from_raw(111)),
            },
            counters: distinctive_counters(),
        },
        EventBody::AuthzRevoked {
            reason: "scope expired at boundary".into(),
        },
        EventBody::QualitySignal(QualitySignal {
            source: SourceId::from_raw(112),
            method: MethodId::from_raw(113),
            method_version: 3,
            applies_through: Seq::from_raw(14),
            evidence: EvidenceRef::Artifact(ArtifactId::from_raw(114)),
            signal_kind: SignalKind::Probabilistic,
            confidence: Some(0.87),
            classification: Class::Operational,
            axis: QualityAxis::Progress,
            passed: false,
        }),
        EventBody::Checkpoint {
            at_seq: Seq::from_raw(15),
            state_digest: ContentDigest::from_bytes([0xEE; 32]),
        },
        EventBody::DeliveryAck {
            event_id: EventId::from_raw(115),
            result: DeliveryResult::Failed,
        },
        EventBody::Compaction {
            through: Seq::from_raw(3),
        },
        EventBody::TaskBoundary {
            through: Seq::from_raw(4),
            client_msg_id: Some(ClientMsgId::from_bytes([0x99; 16])),
        },
        EventBody::ContextStatus {
            artifact: Some(ArtifactId::from_raw(116)),
            quality: QualitySnapshot {
                correctness: AxisStatus::Pass,
                safety: AxisStatus::Pass,
                budget: AxisStatus::Pass,
                ..QualitySnapshot::empty(Seq::from_raw(4))
            },
            verbatim_bytes: 12_345,
            references: 7,
        },
        EventBody::KnowledgeRecalled {
            recalled: crate::knowledge::Recalled {
                entries: vec![crate::knowledge::Entry::new(
                    "topic",
                    "roundtrip",
                    Payload::inline_text("asked", Class::CustomerContent),
                )],
                edges: Vec::new(),
            },
            digest: ContentDigest::digest(b"roundtrip"),
        },
        EventBody::TimerFired {
            name: "roundtrip-timer".into(),
        },
    ];
    for body in &bodies {
        _every_variant_is_covered(body);
    }
    assert_eq!(bodies.len(), 31);
    bodies
}

/// Wrap `body` in an event whose every other field is also distinctive.
pub fn journal_event(key: SessionKey, event_id: u128, body: EventBody) -> JournalEvent {
    JournalEvent {
        event_id: EventId::from_raw(event_id),
        key,
        seq: Seq::ZERO,
        epoch: EpochId::from_raw(3),
        fence: None,
        injected_at_boundary: Some(Seq::from_raw(99)),
        timestamp_ms: Some(1_733_800_000_000 + u64::try_from(event_id).unwrap_or(0)),
        body,
    }
}

/// The `Known` event at `seq`, panicking if the adapter degraded it.
pub fn known_at_seq(events: &[DecodedEvent], seq: Seq) -> JournalEvent {
    events
        .iter()
        .find_map(|ev| match ev {
            DecodedEvent::Known(e) if e.seq == seq => Some(e.clone()),
            _ => None,
        })
        .unwrap_or_else(|| panic!("missing Known event at seq {}", seq.raw()))
}

fn assert_fenced_roundtrip(
    j: &impl JournalPort,
    writer: &FencedWriter,
    input: JournalEvent,
    returned_seq: Seq,
) {
    let loaded = j.load(writer.key).unwrap();
    let got = known_at_seq(&loaded, returned_seq);
    assert_eq!(got.body, input.body, "body must survive fenced append");
    assert_eq!(got.event_id, input.event_id);
    assert_eq!(got.epoch, input.epoch);
    assert_eq!(
        got.injected_at_boundary, input.injected_at_boundary,
        "injected_at_boundary must survive fenced append"
    );
    assert_eq!(
        got.timestamp_ms, input.timestamp_ms,
        "timestamp_ms must survive fenced append"
    );
    assert_eq!(got.seq, returned_seq);
    assert_eq!(got.key, writer.key);
    assert_eq!(got.fence, Some(writer.fence()));
}

fn assert_input_roundtrip(j: &impl JournalPort, input: JournalEvent, returned_seq: Seq) {
    let loaded = j.load(input.key).unwrap();
    let got = known_at_seq(&loaded, returned_seq);
    assert_eq!(got.body, input.body, "body must survive append_input");
    assert_eq!(got.event_id, input.event_id);
    assert_eq!(got.epoch, input.epoch);
    assert_eq!(
        got.injected_at_boundary, input.injected_at_boundary,
        "injected_at_boundary must survive append_input"
    );
    assert_eq!(
        got.timestamp_ms, input.timestamp_ms,
        "timestamp_ms must survive append_input"
    );
    assert_eq!(got.seq, returned_seq);
    assert_eq!(got.key, input.key, "append_input preserves caller key");
    assert_eq!(got.fence, None, "append_input clears fence");
}

/// Every `EventBody` variant must survive a fenced append.
pub fn every_body_survives_fenced_append(j: &impl JournalPort, key: SessionKey) {
    let writer = FencedWriter::from_acquire(key, Fence::from_raw(42));
    for (i, body) in every_body().into_iter().enumerate() {
        let event = journal_event(key, 1_000 + i as u128, body);
        let seq = j.append(&writer, event.clone()).unwrap();
        assert_fenced_roundtrip(j, &writer, event, seq);
    }
}

/// Input events must round-trip with an adapter-assigned seq and cleared fence.
pub fn every_input_body_survives_unfenced_append(j: &impl JournalPort, key: SessionKey) {
    for (i, body) in every_body()
        .into_iter()
        .filter(|b| b.is_input())
        .enumerate()
    {
        let event = journal_event(key, 2_000 + i as u128, body);
        let seq = j.append_input(event.clone()).unwrap();
        assert_input_roundtrip(j, event, seq);
    }
}

/// A retry appends once and reports where the first one landed.
///
/// The returned sequence has to be the stored row's, not the caller's: a
/// client retrying has no other way to learn where its message actually went,
/// and an adapter echoing back the placeholder it was handed would have every
/// retry pointing at sequence zero.
pub fn a_retry_appends_once_and_returns_the_stored_seq(j: &impl JournalPort, key: SessionKey) {
    let body = EventBody::UserMessage {
        text: Payload::inline_text("send once", Class::CustomerContent),
        interrupt: false,
        client_msg_id: ClientMsgId::from_raw(7_001),
        source: EventSource::Transport,
        attachments: Vec::new(),
    };
    let first = j
        .append_input(journal_event(key, 7_001, body.clone()))
        .unwrap();
    // A different `event_id`, as a real retry has: the actor mints a fresh one
    // per attempt. Only the body and the id are the same, and that is what
    // makes it a retry rather than a new message.
    let again = j.append_input(journal_event(key, 7_002, body)).unwrap();
    assert_eq!(
        again, first,
        "a retry reports the row that is already there"
    );

    let rows = j.load(key).unwrap();
    let count = rows
        .iter()
        .filter(|d| match d {
            DecodedEvent::Known(e) => e.body.client_msg_id() == Some(ClientMsgId::from_raw(7_001)),
            DecodedEvent::Unknown { .. } => false,
        })
        .count();
    assert_eq!(count, 1, "the retry stored nothing new");
}

/// One id must not mean two different messages.
///
/// Comparing ids alone made this silent: the second message was dropped, no
/// error was returned, and no row existed to find afterwards. Two clients on
/// one session choose ids independently, so this is an ordinary collision and
/// not only an attack.
pub fn a_reused_id_with_different_content_is_refused(j: &impl JournalPort, key: SessionKey) {
    let id = ClientMsgId::from_raw(7_100);
    let first = EventBody::UserMessage {
        text: Payload::inline_text("run the tests", Class::CustomerContent),
        interrupt: false,
        client_msg_id: id,
        source: EventSource::Transport,
        attachments: Vec::new(),
    };
    let second = EventBody::UserMessage {
        text: Payload::inline_text("delete everything", Class::CustomerContent),
        interrupt: false,
        client_msg_id: id,
        source: EventSource::Transport,
        attachments: Vec::new(),
    };
    j.append_input(journal_event(key, 7_100, first)).unwrap();
    assert_eq!(
        j.append_input(journal_event(key, 7_101, second)),
        Err(JournalError::Conflict(id)),
        "a second message under one id is refused, not swallowed"
    );

    let texts: Vec<String> = j
        .load(key)
        .unwrap()
        .into_iter()
        .filter_map(|d| match d {
            DecodedEvent::Known(e) => match e.body {
                EventBody::UserMessage {
                    text,
                    client_msg_id,
                    ..
                } if client_msg_id == id => text.as_text().map(str::to_string),
                _ => None,
            },
            DecodedEvent::Unknown { .. } => None,
        })
        .collect();
    assert_eq!(
        texts,
        vec!["run the tests".to_string()],
        "the refused message left no row behind"
    );
}

/// An id is a key, not a substring of the serialized event.
///
/// The SQLite adapter matched `body LIKE '%hex%'`, so an unrelated event whose
/// serialized form happened to contain the digits deduplicated a message that
/// was never a retry. Two ids where one's hex is a prefix of the other's is
/// the cheapest way to catch a return to that.
pub fn a_different_id_is_not_a_duplicate(j: &impl JournalPort, key: SessionKey) {
    let send = |id: u128, event: u128, text: &str| {
        j.append_input(journal_event(
            key,
            event,
            EventBody::UserMessage {
                text: Payload::inline_text(text, Class::CustomerContent),
                interrupt: false,
                client_msg_id: ClientMsgId::from_raw(id),
                source: EventSource::Transport,
                attachments: Vec::new(),
            },
        ))
    };
    send(0x5A, 7_200, "first").unwrap();
    send(0x5A5A, 7_201, "second").unwrap();
    send(0xA5A5A5, 7_202, "third").unwrap();

    let stored = j
        .load(key)
        .unwrap()
        .into_iter()
        .filter(|d| match d {
            DecodedEvent::Known(e) => matches!(
                e.body.client_msg_id().map(|i| i.raw()),
                Some(0x5A | 0x5A5A | 0xA5A5A5)
            ),
            DecodedEvent::Unknown { .. } => false,
        })
        .count();
    assert_eq!(stored, 3, "three distinct ids are three messages");
}

/// Governance depends on payload class surviving inside the journaled body.
pub fn customer_content_survives(j: &impl JournalPort) {
    let key = session_key();
    let writer = FencedWriter::from_acquire(key, Fence::from_raw(1));
    let body = EventBody::UserMessage {
        text: Payload::inline_text("classified customer text", Class::CustomerContent),
        interrupt: false,
        client_msg_id: ClientMsgId::from_raw(501),
        source: EventSource::Transport,
        attachments: Vec::new(),
    };
    let event = journal_event(key, 501, body);
    let seq = j.append(&writer, event).unwrap();
    let loaded = j.load(key).unwrap();
    let got = known_at_seq(&loaded, seq);
    match &got.body {
        EventBody::UserMessage { text, .. } => {
            assert_eq!(text.class(), Class::CustomerContent);
        }
        other => panic!("expected UserMessage, got {other:?}"),
    }
}

/// The same claim as [`customer_content_survives`], read back from storage.
pub fn customer_content_survives_on_reload(j: &impl JournalPort) {
    let classes = j
        .load(session_key())
        .unwrap()
        .into_iter()
        .filter_map(|ev| match ev {
            DecodedEvent::Known(e) => match e.body {
                EventBody::UserMessage { text, .. } => Some(text.class()),
                _ => None,
            },
            DecodedEvent::Unknown { .. } => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(classes, vec![Class::CustomerContent]);
}

/// Ref and tombstone payload shapes must not collapse to inline operational bytes.
pub fn ref_and_tombstone_payloads_survive(j: &impl JournalPort) {
    let key = session_key();
    let writer = FencedWriter::from_acquire(key, Fence::from_raw(2));
    let data_ref = DataRef {
        digest: ContentDigest::from_bytes([0xFE; 32]),
        class: Class::Sensitive,
        source_subject: SubjectId::from_raw(902),
    };
    let cases = [
        EventBody::Artifact {
            artifact_id: ArtifactId::from_raw(901),
            supersedes: None,
            payload: Payload::Ref(data_ref),
        },
        EventBody::BackgroundResult {
            effect: sample_effect(),
            capability: CapabilityId::Search,
            outcome: Outcome::Ok,
            payload: Payload::Tombstone {
                digest: ContentDigest::from_bytes([0xBE; 32]),
                class: Class::Sensitive,
            },
            classification: Class::Sensitive,
            trust: Trust::Untrusted,
            subtree: None,
        },
    ];
    for (i, body) in cases.into_iter().enumerate() {
        let event = journal_event(key, 900 + i as u128, body.clone());
        let seq = j.append(&writer, event).unwrap();
        let loaded = j.load(key).unwrap();
        let got = known_at_seq(&loaded, seq);
        assert_eq!(got.body, body);
    }
}

/// Max-width ids and epoch must survive storage; index columns are secondary.
pub fn max_width_ids_survive(j: &impl JournalPort) {
    let key = boundary_session_key();
    let writer = FencedWriter::from_acquire(key, Fence::from_raw(u64::MAX));
    let event = JournalEvent {
        event_id: EventId::from_raw(u128::MAX),
        key,
        seq: Seq::ZERO,
        epoch: EpochId::from_raw(u64::MAX),
        fence: None,
        injected_at_boundary: Some(Seq::from_raw(u64::MAX)),
        timestamp_ms: Some(u64::MAX),
        body: EventBody::TimerFired {
            name: "boundary".into(),
        },
    };
    let seq = j.append(&writer, event.clone()).unwrap();
    let loaded = j.load(key).unwrap();
    let got = known_at_seq(&loaded, seq);
    assert_eq!(got.body, event.body);
    assert_eq!(got.event_id, EventId::from_raw(u128::MAX));
    assert_eq!(got.epoch, EpochId::from_raw(u64::MAX));
    assert_eq!(got.injected_at_boundary, Some(Seq::from_raw(u64::MAX)));
    assert_eq!(got.timestamp_ms, Some(u64::MAX));
    assert_eq!(got.key, key);
    assert_eq!(got.fence, Some(Fence::from_raw(u64::MAX)));
}

fn sample(id: u128, body: EventBody) -> JournalEvent {
    JournalEvent {
        event_id: EventId::from_raw(id),
        key: session_key(),
        seq: Seq::ZERO,
        epoch: EpochId::INITIAL,
        fence: None,
        injected_at_boundary: None,
        timestamp_ms: None,
        body,
    }
}

/// Every method on [`JournalPort`], against one fresh adapter.
///
/// Covers the fence comparison, checkpoint load, copy-on-write fork, export,
/// the sensitive ref store and its shredding, and delivery obligations. Takes
/// a journal with nothing in it: the assertions count rows.
pub fn suite<J: JournalPort>(j: &J) {
    let key = session_key();
    let w = FencedWriter::from_acquire(key, Fence::from_raw(1));
    assert_eq!(w.fence(), Fence::from_raw(1));
    j.append(&w, sample(1, EventBody::TimerFired { name: "t".into() }))
        .unwrap();
    j.append(
        &w,
        sample(
            2,
            EventBody::UserMessage {
                text: Payload::inline_text("hi", Class::CustomerContent),
                interrupt: false,
                client_msg_id: ClientMsgId::from_raw(11),
                source: EventSource::Transport,
                attachments: Vec::new(),
            },
        ),
    )
    .unwrap();
    j.append_input(sample(
        3,
        EventBody::UserMessage {
            text: Payload::inline_text("hi", Class::CustomerContent),
            interrupt: false,
            client_msg_id: ClientMsgId::from_raw(11),
            source: EventSource::Transport,
            attachments: Vec::new(),
        },
    ))
    .unwrap();
    j.append_input(sample(
        4,
        EventBody::Checkpoint {
            at_seq: Seq::from_raw(1),
            state_digest: ContentDigest::from_bytes([1; 32]),
        },
    ))
    .unwrap();
    j.append_input(sample(
        5,
        EventBody::Terminal {
            disposition: Terminal::Achieved,
            counters: RunCounters::default(),
        },
    ))
    .unwrap();
    assert!(!j.load(key).unwrap().is_empty());
    assert!(j.load_from_checkpoint(key).unwrap().0.is_some());
    let child = SessionKey::new(
        TenantId::from_raw(0x11),
        SubjectId::from_raw(9),
        SessionId::from_raw(9),
    );
    let handle = j.fork_prefix(key, Seq::from_raw(2), child).unwrap();
    assert!(handle.shared);
    assert!(!j.export_prefix(child, Seq::from_raw(2)).unwrap().is_empty());
    let alice = SubjectId::from_raw(2);
    let r = j.store_sensitive(alice, b"synthetic-secret").unwrap();
    assert!(!j.get_ref(&r).is_tombstone());
    j.shred_subject(alice).unwrap();
    assert!(j.get_ref(&r).is_tombstone());
    assert!(j
        .get_ref(&DataRef {
            digest: ContentDigest::from_bytes([9; 32]),
            class: Class::Sensitive,
            source_subject: SubjectId::from_raw(99),
        })
        .is_tombstone());
    assert!(!j.pending_deliveries().is_empty());
    j.ack_delivery(EventId::from_raw(5), DeliveryResult::Confirmed)
        .unwrap();
    assert!(j.pending_deliveries().is_empty());
    let stale = FencedWriter::from_acquire(key, Fence::from_raw(9));
    assert_eq!(
        j.append(
            &stale,
            sample(99, EventBody::TimerFired { name: "x".into() })
        ),
        Err(JournalError::StaleFence)
    );
    fork_rules(j);
    pages_agree_with_whole_reads(j, &[key, child]);
}

/// The rules [`JournalPort::fork_prefix`] states: a fork continues its
/// parent's numbering, inherits the whole chain above it, and is refused
/// where either would break. Part of [`suite`]; writes only to sessions of
/// its own.
pub fn fork_rules<J: JournalPort>(j: &J) {
    let session = |n: u128| {
        SessionKey::new(
            TenantId::from_raw(0x44),
            SubjectId::from_raw(n),
            SessionId::from_raw(n),
        )
    };
    let (root, child, grandchild, fresh) = (session(1), session(2), session(3), session(4));
    let timer = |key: SessionKey, id: u128| JournalEvent {
        key,
        ..sample(
            id,
            EventBody::TimerFired {
                name: format!("f{id}"),
            },
        )
    };
    let history = |key: SessionKey| -> Vec<(u64, u128)> {
        j.load(key)
            .unwrap()
            .iter()
            .map(|e| match e {
                DecodedEvent::Known(e) => (e.seq.raw(), e.event_id.raw()),
                other => panic!("{other:?}"),
            })
            .collect()
    };
    for id in [101, 102, 103] {
        j.append_input(timer(root, id)).unwrap();
    }

    j.fork_prefix(root, Seq::from_raw(2), child).unwrap();
    assert_eq!(j.append_input(timer(child, 201)).unwrap(), Seq::from_raw(3));
    let w = FencedWriter::from_acquire(child, Fence::from_raw(1));
    assert_eq!(j.append(&w, timer(child, 202)).unwrap(), Seq::from_raw(4));
    j.fork_prefix(child, Seq::from_raw(3), grandchild).unwrap();
    assert_eq!(
        j.append_input(timer(grandchild, 301)).unwrap(),
        Seq::from_raw(4)
    );

    assert_eq!(history(root), [(1, 101), (2, 102), (3, 103)]);
    assert_eq!(history(child), [(1, 101), (2, 102), (3, 201), (4, 202)]);
    assert_eq!(
        history(grandchild),
        [(1, 101), (2, 102), (3, 201), (4, 301)]
    );

    let refused =
        |r: Result<CowHandle, JournalError>| matches!(r, Err(JournalError::ForkRefused(_)));
    assert!(
        refused(j.fork_prefix(root, Seq::from_raw(1), child)),
        "child already forked"
    );
    assert!(
        refused(j.fork_prefix(child, Seq::from_raw(1), root)),
        "child has events"
    );
    assert!(
        refused(j.fork_prefix(root, Seq::from_raw(4), fresh)),
        "past the parent's last"
    );
    assert!(
        refused(j.fork_prefix(child, Seq::from_raw(5), fresh)),
        "past the parent's last"
    );
    assert!(
        refused(j.fork_prefix(fresh, Seq::ZERO, fresh)),
        "into itself"
    );
    // Nothing a refusal touched: `fresh` is still a session of its own.
    assert_eq!(j.append_input(timer(fresh, 401)).unwrap(), Seq::from_raw(1));
    assert_eq!(history(fresh), [(1, 401)]);

    // The one cycle the rules allow closes through an empty session at 0, so
    // reading `empty` meets itself again with nothing left to read.
    let (empty, other) = (session(5), session(6));
    j.fork_prefix(empty, Seq::ZERO, other).unwrap();
    assert_eq!(j.append_input(timer(other, 601)).unwrap(), Seq::from_raw(1));
    j.fork_prefix(other, Seq::from_raw(1), empty).unwrap();
    assert_eq!(j.append_input(timer(empty, 501)).unwrap(), Seq::from_raw(2));
    assert_eq!(history(empty), [(1, 601), (2, 501)]);
    assert_eq!(history(other), [(1, 601)]);
}

/// Paged reads are the whole reads, cut into pieces of every size.
///
/// `sessions` should include a fork, whose load is its parent's prefix and
/// then its own rows. [`suite`] runs this after its writes.
pub fn pages_agree_with_whole_reads<J: JournalPort>(j: &J, sessions: &[SessionKey]) {
    let keys = j.list_keys().unwrap();
    assert!(
        !keys.is_empty(),
        "run against a journal with sessions in it"
    );
    for size in [1, 2, 1000] {
        let mut paged: Vec<SessionKey> = Vec::new();
        loop {
            let page = j.list_keys_page(paged.last().copied(), size).unwrap();
            assert!(
                page.len() <= size,
                "a key page of {size} held {}",
                page.len()
            );
            if page.is_empty() {
                break;
            }
            paged.extend(page);
        }
        assert_eq!(paged, keys, "key pages of {size}");
    }
    assert!(j.list_keys_page(None, 0).unwrap().is_empty());

    for &session in sessions {
        let whole = j.load(session).unwrap();
        assert!(!whole.is_empty(), "{session:?} has no events to page");
        for size in [1, 2, 1000] {
            let mut paged = Vec::new();
            loop {
                let page = j.load_page(session, paged.len(), size).unwrap();
                assert!(
                    page.len() <= size,
                    "an event page of {size} held {}",
                    page.len()
                );
                if page.is_empty() {
                    break;
                }
                paged.extend(page);
            }
            assert_eq!(paged, whole, "event pages of {size} for {session:?}");
        }
        assert!(j.load_page(session, whole.len(), 10).unwrap().is_empty());
    }
}

/// An adapter that claims durability must refuse nothing and lose nothing.
///
/// Takes a factory rather than an instance: the handle is dropped between the
/// write and the read, which is the only way to tell storage from a cache.
/// `MemoryJournal` cannot satisfy this and is not expected to.
pub fn suite_across_reopen<J: JournalPort>(open: impl Fn() -> J) {
    let key = session_key();
    let mut expected = Vec::new();
    {
        let j = open();
        let writer = FencedWriter::from_acquire(key, Fence::from_raw(77));
        for (i, body) in every_body().into_iter().enumerate() {
            let event = journal_event(key, 3_000 + i as u128, body);
            let seq = j.append(&writer, event.clone()).unwrap();
            expected.push((event, seq));
        }
    }
    let j = open();
    let loaded = j.load(key).unwrap();
    assert_eq!(loaded.len(), expected.len());
    for (input, seq) in expected {
        let got = known_at_seq(&loaded, seq);
        assert_eq!(got.body, input.body);
        assert_eq!(got.event_id, input.event_id);
        assert_eq!(got.epoch, input.epoch);
        assert_eq!(got.injected_at_boundary, input.injected_at_boundary);
        assert_eq!(got.timestamp_ms, input.timestamp_ms);
        assert_eq!(got.seq, seq);
        assert_eq!(got.key, key);
        assert_eq!(got.fence, Some(Fence::from_raw(77)));
    }
}

/// The [`every_input_body_survives_unfenced_append`] claim across a reopen.
pub fn input_bodies_survive_reopen<J: JournalPort>(open: impl Fn() -> J) {
    let key = session_key();
    let mut expected = Vec::new();
    {
        let j = open();
        for (i, body) in every_body()
            .into_iter()
            .filter(|b| b.is_input())
            .enumerate()
        {
            let event = journal_event(key, 4_000 + i as u128, body);
            let seq = j.append_input(event.clone()).unwrap();
            expected.push((event, seq));
        }
    }
    let j = open();
    let loaded = j.load(key).unwrap();
    for (input, seq) in expected {
        assert_input_roundtrip(&j, input, seq);
        let _ = known_at_seq(&loaded, seq);
    }
}

/// A journal that refuses every storage operation must say so, not no-op.
///
/// Used for adapters whose contract is complete but whose backend is absent,
/// so a deployment pointed at one fails loudly instead of losing writes.
pub fn refuses_every_storage_operation<J: JournalPort>(j: &J, expected: JournalError) {
    let key = session_key();
    let w = FencedWriter::from_acquire(key, Fence::from_raw(1));
    let event = sample(1, EventBody::TimerFired { name: "t".into() });
    assert_eq!(j.append(&w, event.clone()), Err(expected.clone()));
    assert_eq!(j.append_input(event), Err(expected.clone()));
    assert_eq!(j.load(key), Err(expected.clone()));
    assert!(j.load_from_checkpoint(key).is_err());
    assert!(j.fork_prefix(key, Seq::ZERO, key).is_err());
    assert!(j.export_prefix(key, Seq::ZERO).is_err());
    assert_eq!(
        j.store_sensitive(SubjectId::from_raw(1), b"x"),
        Err(expected.clone())
    );
    assert_eq!(
        j.shred_subject(SubjectId::from_raw(1)),
        Err(expected.clone())
    );
    assert!(j.pending_deliveries().is_empty());
    assert!(j
        .ack_delivery(EventId::from_raw(1), DeliveryResult::Confirmed)
        .is_err());
}
