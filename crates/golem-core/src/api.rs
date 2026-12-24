//! Transports and delivery adapters for the wire protocol.
//!
//! [`crate::protocol`] defines [`ClientFrame`] and [`ServerFrame`] shapes with
//! no IO. This crate is the **adapter ring**: marker types for the transports
//! a composition root may bind, helpers that wrap frames for sending, and
//! journal-backed outbound delivery. Authentication, bind paths, and encoding
//! happen here — the reducer and projection crates never import axum or sockets.
//!
//! # Choosing transports
//!
//! | Marker | Direction | Intended bind | Role |
//! |---|---|---|---|
//! | [`Command`] | Client → server | HTTP POST paths | One [`ClientFrame`] per request |
//! | [`Sse`] | Server → client | `GET …/events` | Durable replay + live tap |
//! | [`Websocket`] | Duplex | `GET …/ws` | Mid-run steers without a second POST |
//! | [`Outbound`] | Server → client | Webhook or queue | Send-only; terminal and selected kinds |
//!
//! Combine markers with [`.and`](Sse::and) when wiring several adapters into
//! [`CompositionBuilder::transports`](crate::runtime::CompositionBuilder::transports).
//! SSE and WebSocket are both required in production — neither is a fallback
//! for the other.
//!
//! # Journal-backed outbound
//!
//! Headless runs finish with nobody on the SSE socket. A `terminal` journal row
//! creates a **delivery obligation** that outlives the lease holder. Any replica
//! may call [`deliver_pending`] to mark obligations confirmed via
//! [`JournalPort::ack_delivery`] (a side table today, not yet a journaled
//! `delivery_ack` row).
//! Operational telemetry distinguishes sends from confirmed deliveries.
//!
//! ```
//! use golem_core::api::{command, deliver_pending, envelope, outbound_from_spec, sse, websocket};
//! use golem_core::journal::{JournalPort, MemoryJournal};
//! use golem_core::protocol::ServerFrame;
//! use golem_core::types::*;
//!
//! // Marker types compose for the runtime builder; they carry no socket state.
//! let _ = sse().and(websocket()).and(command()).and(outbound_from_spec());
//!
//! let journal = MemoryJournal::new();
//! let key = SessionKey::new(
//!     TenantId::from_raw(1),
//!     SubjectId::from_raw(1),
//!     SessionId::from_raw(1),
//! );
//!
//! journal.append_input(JournalEvent {
//!     event_id: EventId::from_raw(1),
//!     key,
//!     seq: Seq::ZERO,
//!     epoch: EpochId::INITIAL,
//!     fence: None,
//!     injected_at_boundary: None,
//!     timestamp_ms: None,
//!     body: EventBody::Terminal {
//!         disposition: Terminal::Achieved,
//!         counters: RunCounters::default(),
//!     },
//! })?;
//!
//! // Obligations survive without a live lease on the session.
//! let confirmed = deliver_pending(&journal, &["pinned://allowlist"]);
//! assert_eq!(confirmed, 1);
//! assert!(journal.pending_deliveries().is_empty());
//!
//! let env = envelope(
//!     key,
//!     Seq::from_raw(1),
//!     1,
//!     ServerFrame::Terminal {
//!         disposition: Terminal::Achieved,
//!         counters: RunCounters::default(),
//!     },
//! );
//! assert_eq!(env.session, key);
//! # Ok::<(), golem_core::journal::JournalError>(())
//! ```
//!
//! # Properties you can rely on
//!
//! - **Dependency direction.** This crate depends on protocol and journal; the
//!   core loop does not depend on it.
//! - **Allowlist gate.** [`deliver_pending`] skips obligations whose destination
//!   is not on the supplied allowlist (or the sentinel `pinned://allowlist`).
//! - **Lease-independent retry.** Delivery reads obligations from the journal,
//!   not from in-memory subscriber state.
//!
//! # Status
//!
//! Transports are **declared, not wired**. [`Sse`], [`Websocket`], [`Command`],
//! and [`Outbound`] are zero-sized markers implementing [`TransportSet`]; there
//! is no axum router, SSE encoder, or WebSocket upgrade in this crate yet.
//! [`deliver_pending`] confirms obligations without performing an HTTP POST or
//! queue send — a stand-in until real outbound adapters exist. Confirmed
//! deliveries update the journal ack table only; no `delivery_ack` event row is
//! appended yet. Bind-path tables in the architecture doc describe the target
//! surface, not live routes.

use crate::journal::JournalPort;
use crate::protocol::{Envelope, ServerFrame};
use crate::runtime::TransportSet;
use crate::types::*;

/// Server-to-client HTTP Server-Sent Events transport marker.
///
/// Bind at `GET /v1/sessions/{id}/events`. Emits [`ServerFrame`] sequences;
/// `Last-Event-ID` on reconnect maps to journal replay then live tap.
#[derive(Clone, Copy, Debug, Default)]
pub struct Sse;

/// Duplex WebSocket transport marker.
///
/// Bind at `GET /v1/sessions/{id}/ws`. Carries both [`ClientFrame`] and
/// [`ServerFrame`] as JSON text messages so clients can steer mid-run.
#[derive(Clone, Copy, Debug, Default)]
pub struct Websocket;

/// HTTP command transport marker (client → server only).
///
/// One [`ClientFrame`] per POST on the session command paths.
#[derive(Clone, Copy, Debug, Default)]
pub struct Command;

/// Send-only outbound transport marker (webhook or queue).
///
/// Delivers selected [`ServerFrame`] kinds — especially
/// [`ServerFrame::Terminal`] — to tenant-pinned destinations. Never accepts
/// client frames.
#[derive(Clone, Copy, Debug, Default)]
pub struct Outbound;

/// Returns the SSE transport marker for composition wiring.
pub fn sse() -> Sse {
    Sse
}

/// Returns the WebSocket transport marker for composition wiring.
pub fn websocket() -> Websocket {
    Websocket
}

/// Returns the HTTP command transport marker for composition wiring.
pub fn command() -> Command {
    Command
}

/// Returns the outbound transport marker resolved from session spec at create time.
///
/// Destination allowlists are pinned in the epoch, not supplied per send.
pub fn outbound_from_spec() -> Outbound {
    Outbound
}

impl Sse {
    /// Compose this transport with another for [`TransportSet`] registration.
    pub fn and<T>(self, other: T) -> TransportPair<Sse, T> {
        TransportPair {
            _a: self,
            _b: other,
        }
    }
}

impl Command {
    /// Compose this transport with another for [`TransportSet`] registration.
    pub fn and<T>(self, other: T) -> TransportPair<Command, T> {
        TransportPair {
            _a: self,
            _b: other,
        }
    }
}

impl Outbound {
    /// Compose this transport with another for [`TransportSet`] registration.
    pub fn and<T>(self, other: T) -> TransportPair<Outbound, T> {
        TransportPair {
            _a: self,
            _b: other,
        }
    }
}

/// Pair of transport markers built by [`.and`](Sse::and) chaining.
#[derive(Clone, Copy, Debug)]
pub struct TransportPair<A, B> {
    _a: A,
    _b: B,
}

impl<A, B> TransportPair<A, B> {
    /// Extend this pair with another transport marker.
    pub fn and<T>(self, other: T) -> TransportPair<Self, T> {
        TransportPair {
            _a: self,
            _b: other,
        }
    }
}

impl TransportSet for Sse {}
impl TransportSet for Websocket {}
impl TransportSet for Command {}
impl TransportSet for Outbound {}
impl<A, B> TransportSet for TransportPair<A, B> {}

/// Attempt delivery for every pending journal obligation on the allowlist.
///
/// Scans [`JournalPort::pending_deliveries`], skips destinations not present in
/// `allowlist` (unless the list contains the sentinel `pinned://allowlist`),
/// and records confirmation via [`JournalPort::ack_delivery`] for each match.
/// Returns how many obligations were confirmed.
///
/// Does not perform an HTTP or queue send yet, and does not append a journaled
/// [`EventBody::DeliveryAck`] row — only the adapter ack table is updated.
pub fn deliver_pending<J: JournalPort>(journal: &J, allowlist: &[&str]) -> usize {
    let mut n = 0;
    for obl in journal.pending_deliveries() {
        if !allowlist.contains(&obl.destination.as_str())
            && !allowlist.contains(&"pinned://allowlist")
        {
            continue;
        }
        let _ = journal.ack_delivery(obl.event_id, DeliveryResult::Confirmed);
        n += 1;
    }
    n
}

/// Build a [`ServerFrame::Quality`] without going through projection.
///
/// Useful when adapters emit a quality snapshot tied to a known evidence
/// sequence (for example, after folding state locally).
pub fn quality_frame(snapshot: QualitySnapshot, seq: Seq) -> ServerFrame {
    ServerFrame::Quality {
        snapshot,
        evidence_seq: seq,
    }
}

/// Wrap a [`ServerFrame`] with the session key and sequence for wire send.
///
/// This is the shape SSE and WebSocket encoders serialize. Adapters set `seq`
/// from the journaled row that produced the frame.
pub fn envelope(key: SessionKey, seq: Seq, index: u64, frame: ServerFrame) -> Envelope {
    Envelope {
        session: key,
        seq,
        index,
        timestamp_ms: None,
        frame,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::journal::{JournalPort, MemoryJournal};

    #[test]
    fn delivery_survives_without_lease() {
        let j = MemoryJournal::new();
        let key = SessionKey::new(
            TenantId::from_raw(1),
            SubjectId::from_raw(1),
            SessionId::from_raw(1),
        );
        j.append_input(JournalEvent {
            event_id: EventId::from_raw(7),
            key,
            seq: Seq::ZERO,
            epoch: EpochId::INITIAL,
            fence: None,
            injected_at_boundary: None,
            timestamp_ms: None,
            body: EventBody::Terminal {
                disposition: Terminal::Achieved,
                counters: RunCounters::default(),
            },
        })
        .unwrap();
        assert_eq!(deliver_pending(&j, &["pinned://allowlist"]), 1);
        assert!(j.pending_deliveries().is_empty());
    }

    #[test]
    fn transports_and_quality_envelope() {
        let _ = sse()
            .and(websocket())
            .and(command())
            .and(outbound_from_spec());
        let _ = command().and(sse());
        let _ = outbound_from_spec().and(sse());
        let key = SessionKey::new(
            TenantId::from_raw(1),
            SubjectId::from_raw(1),
            SessionId::from_raw(1),
        );
        let snap = QualitySnapshot::empty(Seq::ZERO);
        let frame = quality_frame(snap.clone(), Seq::from_raw(3));
        let env = envelope(key, Seq::from_raw(3), 1, frame.clone());
        assert_eq!(env.session, key);
        assert!(matches!(frame, ServerFrame::Quality { .. }));
        let j = MemoryJournal::new();
        assert_eq!(deliver_pending(&j, &["other://x"]), 0);
    }
}
