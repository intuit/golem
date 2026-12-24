//! Pure projections from journal state to customer and operator views.
//!
//! The journal is authoritative; clients and scorecards must not read raw
//! [`EventBody`] rows when a filtered view exists. This crate turns folded
//! [`State`] plus a single [`JournalEvent`] into the [`Envelope`] a transport
//! sends, and exposes operator counters without customer-facing framing.
//!
//! Encoding lives in [`crate::protocol`]; **what to show** lives here. That split
//! keeps redaction and summarization deterministic and replayable — the same
//! journal always produces the same customer timeline.
//!
//! # Customer projection
//!
//! [`project_event`] maps selected journal kinds to [`ServerFrame`] variants.
//! It returns `None` for everything else — inputs, reducer control events, and
//! operational rows are intentionally invisible on the customer stream.
//!
//! ```
//! use golem_core::projection::{operator_counters, project_event};
//! use golem_core::protocol::ServerFrame;
//! use golem_core::reducer::{reduce, State};
//! use golem_core::types::*;
//!
//! let key = SessionKey::new(
//!     TenantId::from_raw(1),
//!     SubjectId::from_raw(1),
//!     SessionId::from_raw(1),
//! );
//! let mut state = State::new(key, 8, 8);
//!
//! let terminal = JournalEvent {
//!     event_id: EventId::from_raw(2),
//!     key,
//!     seq: Seq::from_raw(1),
//!     epoch: EpochId::INITIAL,
//!     fence: None,
//!     injected_at_boundary: None,
//!     timestamp_ms: None,
//!     body: EventBody::Terminal {
//!         disposition: Terminal::Achieved,
//!         counters: RunCounters::default(),
//!     },
//! };
//! let (state, _) = reduce(&state, &terminal);
//!
//! // The caller supplies the stream position; projection cannot know how
//! // many frames it has already sent.
//! let env = project_event(&state, &terminal, 1).unwrap();
//! assert!(matches!(env.frame, ServerFrame::Terminal { .. }));
//! assert_eq!(env.index, 1);
//!
//! // User input is journaled but not re-emitted on the outbound stream.
//! let steer = JournalEvent {
//!     event_id: EventId::from_raw(3),
//!     key,
//!     seq: Seq::from_raw(2),
//!     epoch: EpochId::INITIAL,
//!     fence: None,
//!     injected_at_boundary: None,
//!     timestamp_ms: None,
//!     body: EventBody::UserMessage {
//!         text: Payload::inline_text("go faster", Class::CustomerContent),
//!         interrupt: true,
//!         client_msg_id: ClientMsgId::from_raw(1),
//!         source: EventSource::Transport,
//!         attachments: Vec::new(),
//!     },
//! };
//! assert!(project_event(&state, &steer, 2).is_none());
//!
//! assert_eq!(operator_counters(&state).self_model_calls, 0);
//! ```
//!
//! # Operator projection
//!
//! [`operator_counters`] reads [`State::counters`] directly — the same split
//! counters persisted on the `terminal` row (`self_*` vs `subtree_*`). Global
//! cost sums `self` only; do not add subtree fields at aggregate time.
//!
//! # Properties you can rely on
//!
//! - **Pure.** No IO, clocks, or tracing — safe to call during replay and tests.
//! - **Rendering, not authority.** [`ServerFrame::ToolResult`] carries a
//!   [`ToolResultView`] summary; sensitive payloads never appear in `summary`
//!   (see the `tool_result_is_rendering_not_authority` test in this crate).
//! - **Deterministic.** Given the same `(state, event)` pair, the output is
//!   stable across replicas and time.
//!
//! # Status
//!
//! [`project_event`] covers six journal kinds today: `capability_result`,
//! `background_result`, `quality_signal`, `terminal`, `artifact`, and
//! `model_text_block` (inline text only). The catch-all arm returns `None`
//! for all other kinds, including `tool_call`, `approval_required`, `budget`,
//! `epoch`, `compaction`, `timer_fired`, and every input event
//! (`user_message`, `approval`, `invoke`, …). `background_result` is
//! projected the same way as `capability_result` since both represent
//! authoritative tool outcomes. Non-inline `model_text_block` payloads
//! produce no frame. Operator metrics beyond [`RunCounters`] are not
//! implemented here yet.

use crate::protocol::{Envelope, ServerFrame};
use crate::reducer::{project_quality, State};
use crate::types::*;

/// Project one journal row into a customer-facing [`Envelope`], if any.
///
/// Call after folding `event` into `state` when building a live stream or
/// replay buffer. Returns `None` when the event should not appear on the
/// customer timeline — not an error, just intentionally omitted.
///
/// Mapped kinds today:
///
/// - `capability_result` → [`ServerFrame::ToolResult`] (summary only)
/// - `background_result` → [`ServerFrame::ToolResult`] (summary only)
/// - `quality_signal` → [`ServerFrame::Quality`] (full snapshot at `event.seq`)
/// - `terminal` → [`ServerFrame::Terminal`]
/// - `artifact` → [`ServerFrame::Artifact`] (id only; no payload)
/// - `model_text_block` → [`ServerFrame::Token`] when the text payload is inline
///
/// All other [`EventBody`] variants hit the catch-all and return `None`.
///
/// `index` is the caller's position in the frame stream for this frame.
/// Projection cannot derive it: frames are not one-to-one with rows — most
/// kinds produce none — so only the thing doing the streaming knows how many
/// it has sent.
pub fn project_event(state: &State, event: &JournalEvent, index: u64) -> Option<Envelope> {
    let frame = match &event.body {
        EventBody::CapabilityResult {
            effect,
            capability,
            outcome,
            ..
        }
        | EventBody::BackgroundResult {
            effect,
            capability,
            outcome,
            ..
        } => Some(ServerFrame::ToolResult(ToolResultView::from_result(
            effect.clone(),
            *capability,
            *outcome,
            event.event_id,
        ))),
        EventBody::QualitySignal(_) => Some(ServerFrame::Quality {
            snapshot: project_quality(state),
            evidence_seq: event.seq,
        }),
        EventBody::Terminal {
            disposition,
            counters,
        } => Some(ServerFrame::Terminal {
            disposition: disposition.clone(),
            counters: *counters,
        }),
        EventBody::Artifact { artifact_id, .. } => Some(ServerFrame::Artifact {
            artifact_id: *artifact_id,
        }),
        EventBody::ModelTextBlock { text, .. } => text.as_text().map(|t| ServerFrame::Token {
            text: t.to_string(),
        }),
        _ => None,
    };
    frame.map(|frame| Envelope {
        session: event.key,
        seq: event.seq,
        index,
        timestamp_ms: event.timestamp_ms,
        frame,
    })
}

/// Operator-facing invocation counters from folded session state.
///
/// These are the same [`RunCounters`] attached to the terminal event. Use
/// `self_*` fields for per-session scorecards; subtree fields attribute cost
/// to delegated work without double-counting at aggregate boundaries.
pub fn operator_counters(state: &State) -> RunCounters {
    state.counters
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::reducer::State;

    #[test]
    fn tool_result_is_rendering_not_authority() {
        let key = SessionKey::new(
            TenantId::from_raw(1),
            SubjectId::from_raw(1),
            SessionId::from_raw(1),
        );
        let state = State::new(key, 8, 8);
        let effect = EffectId::new(
            key.session,
            EpochId::INITIAL,
            Seq::from_raw(1),
            EffectPath::root(0),
        );
        let ev = JournalEvent {
            event_id: EventId::from_raw(9),
            key,
            seq: Seq::from_raw(1),
            epoch: EpochId::INITIAL,
            fence: None,
            injected_at_boundary: None,
            timestamp_ms: Some(1_733_800_000_009),
            body: EventBody::CapabilityResult {
                effect: effect.clone(),
                capability: CapabilityId::Search,
                outcome: Outcome::Ok,
                payload: Payload::inline_text("secret", Class::Sensitive),
                classification: Class::Sensitive,
                trust: Trust::Untrusted,
                subtree: None,
                loads: Vec::new(),
                block: BlockIndex::from_raw(0),
                refused: false,
            },
        };
        let env = project_event(&state, &ev, 1).unwrap();
        assert_eq!(env.timestamp_ms, Some(1_733_800_000_009));
        match env.frame {
            ServerFrame::ToolResult(view) => {
                assert_eq!(view.result_event, EventId::from_raw(9));
                assert!(!view.summary.contains("secret"));
            }
            _ => panic!("expected rendering"),
        }
    }

    #[test]
    fn background_result_merges_with_capability_result_rendering() {
        let key = SessionKey::new(
            TenantId::from_raw(1),
            SubjectId::from_raw(1),
            SessionId::from_raw(1),
        );
        let state = State::new(key, 8, 8);
        let effect = EffectId::new(
            key.session,
            EpochId::INITIAL,
            Seq::from_raw(1),
            EffectPath::root(0),
        );
        let ev = JournalEvent {
            event_id: EventId::from_raw(10),
            key,
            seq: Seq::from_raw(1),
            epoch: EpochId::INITIAL,
            fence: None,
            injected_at_boundary: None,
            timestamp_ms: None,
            body: EventBody::BackgroundResult {
                effect: effect.clone(),
                capability: CapabilityId::Search,
                outcome: Outcome::Ok,
                payload: Payload::inline_text("result", Class::Operational),
                classification: Class::Operational,
                trust: Trust::Untrusted,
                subtree: None,
            },
        };
        let env = project_event(&state, &ev, 1).unwrap();
        match env.frame {
            ServerFrame::ToolResult(view) => {
                assert_eq!(view.result_event, EventId::from_raw(10));
                assert_eq!(view.capability, CapabilityId::Search);
                assert_eq!(view.outcome, Outcome::Ok);
            }
            _ => panic!("expected ToolResult frame for background_result"),
        }
    }

    #[test]
    fn remaining_frames_and_operator_counters() {
        let key = SessionKey::new(
            TenantId::from_raw(1),
            SubjectId::from_raw(1),
            SessionId::from_raw(1),
        );
        let mut state = State::new(key, 8, 8);
        state.counters.self_model_calls = 2;
        assert_eq!(operator_counters(&state).self_model_calls, 2);
        let evs = [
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
            EventBody::Terminal {
                disposition: Terminal::Achieved,
                counters: RunCounters::default(),
            },
            EventBody::Artifact {
                artifact_id: ArtifactId::from_raw(3),
                supersedes: None,
                payload: Payload::inline_text("a", Class::Operational),
            },
            EventBody::ModelTextBlock {
                block: 0,
                text: Payload::inline_text("tok", Class::Operational),
                source: EventSource::Model,
                model: None,
            },
            EventBody::TimerFired { name: "n".into() },
        ];
        for (i, body) in evs.into_iter().enumerate() {
            let ev = JournalEvent {
                event_id: EventId::from_raw(i as u128 + 1),
                key,
                seq: Seq::from_raw(i as u64 + 1),
                epoch: EpochId::INITIAL,
                fence: None,
                injected_at_boundary: None,
                timestamp_ms: None,
                body,
            };
            let _ = project_event(&state, &ev, 1);
        }
    }
}
