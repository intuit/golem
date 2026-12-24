//! The append-only log that is the authority for every session.
//!
//! Session state is not stored anywhere. It is *derived* by folding this log
//! through the reducer, which is what makes a session replayable, resumable
//! after a crash, and explainable after the fact. If it did not happen in the
//! journal, it did not happen.
//!
//! # Picking an adapter
//!
//! | Adapter | Crate | Use for |
//! |---|---|---|
//! | [`MemoryJournal`] | here | Tests, T0 agents, one process |
//! | `SqliteJournal` | `golem-journal-sqlite` | Local durability, single node |
//! | `PostgresJournal` | `golem-journal-postgres` | Production, more than one replica |
//!
//! Storage adapters live in their own crates so that depending on the log does
//! not link a database driver. `golem::journal::open` selects one from a DSN;
//! it lives in the composition root because choosing an adapter means naming
//! every adapter, and the log should not know what is implementing it.
//!
//! ```
//! use golem_core::journal::{JournalPort, MemoryJournal};
//! use golem_core::types::*;
//!
//! let journal = MemoryJournal::new();
//! let key = SessionKey::new(
//!     TenantId::from_raw(1),
//!     SubjectId::from_raw(1),
//!     SessionId::from_raw(1),
//! );
//!
//! let seq = journal.append_input(JournalEvent {
//!     event_id: EventId::from_raw(1),
//!     key,
//!     seq: Seq::ZERO,
//!     epoch: EpochId::INITIAL,
//!     fence: None,
//!     injected_at_boundary: None,
//!     timestamp_ms: None,
//!     body: EventBody::UserMessage {
//!         text: Payload::inline_text("hello", Class::CustomerContent),
//!         interrupt: false,
//!         client_msg_id: ClientMsgId::from_raw(1),
//!         source: EventSource::Transport,
//!         attachments: Vec::new(),
//!     },
//! })?;
//!
//! // The journal assigns the sequence number; callers do not choose it.
//! assert_eq!(seq, Seq::from_raw(1));
//! assert_eq!(journal.load(key)?.len(), 1);
//! # Ok::<(), golem_core::journal::JournalError>(())
//! ```
//!
//! # Two ways to write, and why
//!
//! [`JournalPort::append`] requires a [`FencedWriter`], which only comes from
//! acquiring a session lease. The write compares against that fence and fails
//! atomically if another holder has taken over, so two model streams can never
//! braid into one journal.
//!
//! [`JournalPort::append_input`] takes no writer. User messages, approvals, and
//! principal-initiated invokes are order-independent and deduplicated by
//! `client_msg_id`, so whichever holder is current consumes them. Sending the
//! same input twice appends once.
//!
//! That split is the concurrency model in two methods: loop output is fenced,
//! user input is not.
//!
//! # Beyond appending
//!
//! The port also carries the operations that only make sense against a log:
//! [`JournalPort::fork_prefix`] branches a session copy-on-write,
//! [`JournalPort::load_from_checkpoint`] skips re-folding from zero,
//! [`JournalPort::store_sensitive`] keeps regulated payloads out of the log by
//! reference, and [`JournalPort::shred_subject`] makes those references
//! permanently unreadable for deletion requests.
//!
//! # Status
//!
//! [`MemoryJournal`] and the SQLite, Postgres and DynamoDB adapters are
//! complete and enforce the fence.
//!
//! Every adapter is held to [`conformance`], not to its own tests.
//!

pub mod conformance;

/// A handle to bytes held outside the log; see [`JournalPort::store_sensitive`].
pub use crate::types::DataRef;
/// One event read back, with the sequence it landed at.
pub use crate::types::DecodedEvent;
/// What a pending delivery still owes.
pub use crate::types::DeliveryObligation;
/// How a delivery finished; see [`JournalPort::ack_delivery`].
pub use crate::types::DeliveryResult;
/// Correlates a delivery acknowledgement with the event that owed it.
pub use crate::types::EventId;
/// One event on its way in; see [`JournalPort::append`].
pub use crate::types::JournalEvent;
/// The value an event carries.
pub use crate::types::Payload;
/// Position in a session's log.
pub use crate::types::Seq;
/// Identifies one session's log.
pub use crate::types::SessionKey;
/// Whose data an event holds; see [`JournalPort::shred_subject`].
pub use crate::types::SubjectId;

use std::collections::{BTreeSet, HashMap};
use std::sync::{Arc, Mutex};

use crate::types::*;
use thiserror::Error;

/// Why a journal operation was refused.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum JournalError {
    /// Another holder has taken this session's lease. The write did not land.
    ///
    /// Not retryable with the same writer: the caller has lost the session and
    /// should stop, not re-acquire and overwrite.
    #[error("stale fence")]
    StaleFence,
    /// A stored event has a kind this build does not know.
    ///
    /// Expected during a rolling deploy. The session parks rather than
    /// crashing, so an older replica cannot corrupt a newer session.
    #[error("unknown event kind: {0}")]
    UnknownKind(String),
    /// The adapter exists but its backing store is not reachable.
    #[error("unavailable: {0}")]
    Unavailable(&'static str),
    /// A loaded prefix did not match its recorded content hash.
    #[error("hash mismatch")]
    HashMismatch,
    /// This replica declined to take on another session.
    #[error("admission refused")]
    Admission,
    /// A `client_msg_id` already in this session arrived carrying different
    /// content.
    ///
    /// The id is an idempotency key, so the same id must always mean the same
    /// message. Two different messages under one id cannot both be honoured
    /// and the adapter cannot tell which one the client meant, so neither is
    /// guessed: the write is refused and the caller is told.
    ///
    /// Silently keeping the first was the old behaviour and it is worse than
    /// it looks. Two clients on one session — an overlapping reconnect, a
    /// second tab — pick ids independently, so a collision is ordinary rather
    /// than adversarial, and the loser's message disappeared with no error to
    /// see and no row to find afterwards.
    #[error("client_msg_id {:032x} is already in this session with different content", .0.raw())]
    Conflict(ClientMsgId),
    /// A fork the rules in [`JournalPort::fork_prefix`] do not allow. Nothing
    /// was written.
    #[error("fork refused: {0}")]
    ForkRefused(&'static str),
    /// The underlying store failed. Carries its message.
    #[error("{0}")]
    Backend(String),
}

/// A checkpoint to fold from, plus the events after it.
///
/// The first element is `None` when no checkpoint exists, in which case the
/// events are the whole session and folding starts from `State::new`.
pub type CheckpointLoad = (Option<(Seq, ContentDigest)>, Vec<DecodedEvent>);

/// Durable, append-only, per-session event storage.
///
/// Implementations must assign sequence numbers themselves, never trust one
/// from the caller, and never mutate or delete an appended event. The only
/// permitted erasure is [`JournalPort::shred_subject`], which destroys
/// out-of-line payloads while leaving the log's shape intact.
pub trait JournalPort {
    /// Append a loop-generated event under a session lease.
    ///
    /// The write is conditional on `writer`'s fence still being current.
    ///
    /// # Errors
    ///
    /// [`JournalError::StaleFence`] if another holder has taken the session.
    /// The event is not stored, and the caller no longer owns the session.
    fn append(&self, writer: &FencedWriter, event: JournalEvent) -> Result<Seq, JournalError>;
    /// Append an unfenced input event — user message, approval, or invoke.
    ///
    /// Deduplicated by the event's `client_msg_id`, comparing the body and not
    /// only the id: appending the same input twice stores it once and returns
    /// the sequence of the row already there, so a client may retry freely.
    ///
    /// # Errors
    ///
    /// [`JournalError::Conflict`] when the id is already in this session
    /// carrying a *different* body. An idempotency key that admitted two
    /// different messages would not be one, and dropping the second silently —
    /// which is what comparing ids alone does — loses a message with no error
    /// and no row.
    fn append_input(&self, event: JournalEvent) -> Result<Seq, JournalError>;
    /// Every event for a session, in sequence order, including any inherited
    /// copy-on-write prefix from a fork parent and, through it, from every
    /// ancestor.
    fn load(&self, key: SessionKey) -> Result<Vec<DecodedEvent>, JournalError>;
    /// The newest checkpoint and the events after it, to avoid folding from
    /// zero. Verify the digest before trusting it — see
    /// `golem_core::reducer::verify_checkpoint`.
    fn load_from_checkpoint(&self, key: SessionKey) -> Result<CheckpointLoad, JournalError>;
    /// Branch `child` from `parent` at sequence `at`, sharing the prefix
    /// copy-on-write rather than copying rows.
    ///
    /// The child reads as `parent` through `at` — including whatever `parent`
    /// itself inherited — and then its own events, which continue the
    /// numbering: the first lands at `at + 1`. A forked session's sequence
    /// numbers therefore never repeat, and a `seq` names one event.
    ///
    /// # Errors
    ///
    /// [`JournalError::ForkRefused`] when `child` is `parent`, when `child`
    /// already has history — an event, or a fork of its own — that the
    /// inherited prefix would collide with, or when `at` is past `parent`'s
    /// last sequence number, where events `parent` appends later would change
    /// a history the child already has.
    fn fork_prefix(
        &self,
        parent: SessionKey,
        at: Seq,
        child: SessionKey,
    ) -> Result<CowHandle, JournalError>;
    /// Serialize a session prefix for transfer or inspection. Byte-identical
    /// to a logical copy of the same range.
    fn export_prefix(&self, key: SessionKey, at: Seq) -> Result<Vec<u8>, JournalError>;
    /// Store regulated bytes outside the log and return a reference to them.
    ///
    /// Sensitive content is never journaled as a value, so retention and
    /// deletion act on the payload without rewriting history. A write the
    /// backend refused is an error, not a reference that reads as a tombstone.
    /// Storing for an already-shredded subject is not an error; its reference
    /// reads as a tombstone.
    fn store_sensitive(&self, subject: SubjectId, bytes: &[u8]) -> Result<DataRef, JournalError>;
    /// Resolve a reference back to its payload.
    ///
    /// Returns a tombstone — never an error — when the payload has been shred
    /// or is unavailable, so replay over deleted data still works.
    fn get_ref(&self, r: &DataRef) -> Payload;
    /// Destroy every out-of-line payload belonging to a subject.
    ///
    /// This is the deletion path. Events remain and replay continues; their
    /// referenced payloads resolve to tombstones from here on. An error means
    /// the payloads may still be readable; the call is idempotent, so retry.
    fn shred_subject(&self, subject: SubjectId) -> Result<(), JournalError>;
    /// Terminals whose delivery has not yet been acknowledged.
    ///
    /// Durable, so an obligation survives the death of the holder that created
    /// it and is picked up by whoever takes over.
    fn pending_deliveries(&self) -> Vec<DeliveryObligation>;
    /// Mark one delivery obligation settled, by event id.
    fn ack_delivery(&self, event_id: EventId, result: DeliveryResult) -> Result<(), JournalError>;
    /// List the session keys stored in this journal.
    fn list_keys(&self) -> Result<Vec<SessionKey>, JournalError>;

    /// Up to `limit` session keys after `after`, in [`JournalPort::list_keys`]
    /// order. `None` starts from the first key.
    ///
    /// The default slices `list_keys`; a store that can seek overrides it.
    ///
    /// # Errors
    ///
    /// As [`JournalPort::list_keys`].
    fn list_keys_page(
        &self,
        after: Option<SessionKey>,
        limit: usize,
    ) -> Result<Vec<SessionKey>, JournalError> {
        let after = after.map(key_order);
        Ok(self
            .list_keys()?
            .into_iter()
            .filter(|k| after.is_none_or(|a| key_order(*k) > a))
            .take(limit)
            .collect())
    }

    /// Up to `limit` of a session's events, skipping the first `offset`, in
    /// [`JournalPort::load`] order.
    ///
    /// A position rather than a seq. The log is append-only, so a position
    /// never moves.
    ///
    /// # Errors
    ///
    /// As [`JournalPort::load`].
    fn load_page(
        &self,
        key: SessionKey,
        offset: usize,
        limit: usize,
    ) -> Result<Vec<DecodedEvent>, JournalError> {
        Ok(self
            .load(key)?
            .into_iter()
            .skip(offset)
            .take(limit)
            .collect())
    }
}

/// Proof that the holder owns a session, required to append loop events.
///
/// Deliberately not [`Clone`] and constructible only from a lease acquisition,
/// so "may I write to this session?" is answered by the type system rather
/// than by a runtime check that someone can forget.
#[derive(Debug)]
pub struct FencedWriter {
    /// The session this writer is authorized for.
    pub key: SessionKey,
    fence: Fence,
}

impl FencedWriter {
    /// Build a writer from a lease acquisition.
    ///
    /// Call this only from the lease layer. Constructing one elsewhere forges
    /// authority over a session and defeats the fencing guarantee.
    pub fn from_acquire(key: SessionKey, fence: Fence) -> Self {
        Self { key, fence }
    }

    /// The fence token this writer appends under.
    pub fn fence(&self) -> Fence {
        self.fence
    }
}

/// The order [`JournalPort::list_keys`] returns keys in: tenant, subject,
/// session.
///
/// A page boundary compares with this, so it means the same thing whichever
/// adapter drew it.
pub fn key_order(key: SessionKey) -> (u128, u128, u128) {
    (key.tenant.raw(), key.subject.raw(), key.session.raw())
}

/// A forked session's shared, copy-on-write view of its parent's prefix.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CowHandle {
    /// Storage segment holding the shared prefix.
    pub segment: u64,
    /// Parent sequence the fork was taken at. Events up to here are shared.
    pub at_seq: Seq,
    /// Whether the prefix is still shared rather than materialized.
    pub shared: bool,
}

/// In-process journal. Complete, fenced, and not durable.
///
/// The real adapter for tests and T0 agents, not a stub — it enforces the same
/// fence and dedup rules as SQLite, so behavior verified against it holds. All
/// clones share one underlying log.
#[derive(Clone)]
pub struct MemoryJournal {
    inner: Arc<Mutex<Inner>>,
}

struct Inner {
    rows: HashMap<SessionKey, Vec<JournalEvent>>,
    fences: HashMap<SessionKey, Fence>,
    refs: HashMap<[u8; 32], (SubjectId, Vec<u8>, Class)>,
    shredded: BTreeSet<u128>,
    acks: BTreeSet<u128>,
    next_segment: u64,
    prefixes: HashMap<SessionKey, (CowHandle, SessionKey)>,
}

impl MemoryJournal {
    /// Create an empty in-process journal.
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(Inner {
                rows: HashMap::new(),
                fences: HashMap::new(),
                refs: HashMap::new(),
                shredded: BTreeSet::new(),
                acks: BTreeSet::new(),
                next_segment: 1,
                prefixes: HashMap::new(),
            })),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        match self.inner.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        }
    }
}

impl Inner {
    /// The session's last sequence number, counting a fork's inherited prefix.
    fn last(&self, key: SessionKey) -> u64 {
        match self.rows.get(&key).and_then(|rows| rows.last()) {
            Some(ev) => ev.seq.raw(),
            None => self.prefixes.get(&key).map_or(0, |(h, _)| h.at_seq.raw()),
        }
    }

    /// The session and each ancestor it inherits from, child first, with the
    /// last sequence number read from each.
    fn chain(&self, key: SessionKey) -> Vec<(SessionKey, u64)> {
        let mut chain = vec![(key, u64::MAX)];
        let (mut cur, mut bound) = (key, u64::MAX);
        // Stopping at 0 is what ends a cycle: one can only close through a
        // session that was empty when forked from, so its edge is at 0.
        while bound > 0 {
            let Some((handle, parent)) = self.prefixes.get(&cur) else {
                break;
            };
            bound = bound.min(handle.at_seq.raw());
            cur = *parent;
            chain.push((cur, bound));
        }
        chain
    }
}

impl Default for MemoryJournal {
    fn default() -> Self {
        Self::new()
    }
}

impl JournalPort for MemoryJournal {
    fn append(&self, writer: &FencedWriter, mut event: JournalEvent) -> Result<Seq, JournalError> {
        let mut g = self.lock();
        let current = *g.fences.entry(writer.key).or_insert(writer.fence());
        if current != writer.fence() {
            return Err(JournalError::StaleFence);
        }
        let seq = Seq::from_raw(g.last(writer.key).saturating_add(1));
        event.seq = seq;
        event.fence = Some(writer.fence());
        event.key = writer.key;
        g.rows.entry(writer.key).or_default().push(event);
        Ok(seq)
    }

    fn append_input(&self, mut event: JournalEvent) -> Result<Seq, JournalError> {
        let mut g = self.lock();
        if let Some(id) = event.body.client_msg_id() {
            let existing = g
                .rows
                .get(&event.key)
                .and_then(|rows| rows.iter().find(|e| e.body.client_msg_id() == Some(id)));
            if let Some(existing) = existing {
                if existing.body != event.body {
                    return Err(JournalError::Conflict(id));
                }
                // The row already there, not the caller's placeholder: a
                // retry has to learn where its message actually landed.
                return Ok(existing.seq);
            }
        }
        let seq = Seq::from_raw(g.last(event.key).saturating_add(1));
        event.seq = seq;
        event.fence = None;
        g.rows.entry(event.key).or_default().push(event);
        Ok(seq)
    }

    fn load(&self, key: SessionKey) -> Result<Vec<DecodedEvent>, JournalError> {
        let g = self.lock();
        let mut out = Vec::new();
        for (session, bound) in g.chain(key).into_iter().rev() {
            for ev in g.rows.get(&session).into_iter().flatten() {
                if ev.seq.raw() <= bound {
                    out.push(DecodedEvent::Known(ev.clone()));
                }
            }
        }
        Ok(out)
    }

    fn load_from_checkpoint(&self, key: SessionKey) -> Result<CheckpointLoad, JournalError> {
        let events = self.load(key)?;
        let mut ck = None;
        for ev in &events {
            if let DecodedEvent::Known(e) = ev {
                if let EventBody::Checkpoint {
                    at_seq,
                    state_digest,
                } = &e.body
                {
                    ck = Some((*at_seq, *state_digest));
                }
            }
        }
        Ok((ck, events))
    }

    fn fork_prefix(
        &self,
        parent: SessionKey,
        at: Seq,
        child: SessionKey,
    ) -> Result<CowHandle, JournalError> {
        let mut g = self.lock();
        if child == parent {
            return Err(JournalError::ForkRefused(
                "a session cannot be forked into itself",
            ));
        }
        if g.rows.contains_key(&child) || g.prefixes.contains_key(&child) {
            return Err(JournalError::ForkRefused(
                "the child session already has history",
            ));
        }
        if at.raw() > g.last(parent) {
            return Err(JournalError::ForkRefused(
                "at is past the parent's last event",
            ));
        }
        let handle = CowHandle {
            segment: g.next_segment,
            at_seq: at,
            shared: true,
        };
        g.next_segment += 1;
        g.prefixes.insert(child, (handle.clone(), parent));
        Ok(handle)
    }

    fn export_prefix(&self, key: SessionKey, at: Seq) -> Result<Vec<u8>, JournalError> {
        let events = self.load(key)?;
        let mut bytes = Vec::new();
        for ev in events {
            if let DecodedEvent::Known(e) = ev {
                if e.seq.raw() <= at.raw() {
                    if let Ok(chunk) = serde_json::to_vec(&e.body) {
                        bytes.extend_from_slice(&chunk);
                        bytes.push(b'\n');
                    }
                }
            }
        }
        Ok(bytes)
    }

    fn store_sensitive(&self, subject: SubjectId, bytes: &[u8]) -> Result<DataRef, JournalError> {
        let digest = ContentDigest::digest(bytes);
        let mut g = self.lock();
        g.refs
            .insert(digest.bytes(), (subject, bytes.to_vec(), Class::Sensitive));
        Ok(DataRef {
            digest,
            class: Class::Sensitive,
            source_subject: subject,
        })
    }

    fn get_ref(&self, r: &DataRef) -> Payload {
        let g = self.lock();
        if g.shredded.contains(&r.source_subject.raw()) {
            return Payload::Tombstone {
                digest: r.digest,
                class: r.class,
            };
        }
        match g.refs.get(&r.digest.bytes()) {
            Some((_, bytes, class)) => Payload::Inline {
                bytes: bytes.clone(),
                class: *class,
            },
            None => Payload::Tombstone {
                digest: r.digest,
                class: r.class,
            },
        }
    }

    fn shred_subject(&self, subject: SubjectId) -> Result<(), JournalError> {
        self.lock().shredded.insert(subject.raw());
        Ok(())
    }

    fn pending_deliveries(&self) -> Vec<DeliveryObligation> {
        let g = self.lock();
        let mut out = Vec::new();
        for rows in g.rows.values() {
            for ev in rows {
                if let EventBody::Terminal { .. } = ev.body {
                    if !g.acks.contains(&ev.event_id.raw()) {
                        out.push(DeliveryObligation {
                            event_id: ev.event_id,
                            at_seq: ev.seq,
                            destination: "pinned://allowlist".into(),
                            acked: false,
                        });
                    }
                }
            }
        }
        out
    }

    fn ack_delivery(&self, event_id: EventId, _result: DeliveryResult) -> Result<(), JournalError> {
        self.lock().acks.insert(event_id.raw());
        Ok(())
    }

    fn list_keys(&self) -> Result<Vec<SessionKey>, JournalError> {
        let g = self.lock();
        let mut keys: Vec<SessionKey> = g.rows.keys().copied().collect();
        keys.extend(g.prefixes.keys().copied());
        keys.sort_by_key(|k| (k.tenant.raw(), k.subject.raw(), k.session.raw()));
        keys.dedup();
        Ok(keys)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn key() -> SessionKey {
        SessionKey::new(
            TenantId::from_raw(1),
            SubjectId::from_raw(2),
            SessionId::from_raw(3),
        )
    }

    #[test]
    fn stale_writer_fails_fence() {
        let j = MemoryJournal::new();
        let w = FencedWriter::from_acquire(key(), Fence::from_raw(1));
        j.lock().fences.insert(key(), Fence::from_raw(2));
        let ev = JournalEvent {
            event_id: EventId::from_raw(1),
            key: key(),
            seq: Seq::ZERO,
            epoch: EpochId::INITIAL,
            fence: Some(Fence::from_raw(1)),
            injected_at_boundary: None,
            timestamp_ms: None,
            body: EventBody::TimerFired { name: "t".into() },
        };
        assert_eq!(j.append(&w, ev), Err(JournalError::StaleFence));
    }

    #[test]
    fn cow_fork_export_matches_logical_copy() {
        let j = MemoryJournal::new();
        let w = FencedWriter::from_acquire(key(), Fence::from_raw(1));
        for i in 1..=3 {
            let ev = JournalEvent {
                event_id: EventId::from_raw(i),
                key: key(),
                seq: Seq::ZERO,
                epoch: EpochId::INITIAL,
                fence: None,
                injected_at_boundary: None,
                timestamp_ms: None,
                body: EventBody::TimerFired {
                    name: format!("{i}"),
                },
            };
            j.append(&w, ev).unwrap();
        }
        let child = SessionKey::new(
            TenantId::from_raw(1),
            SubjectId::from_raw(9),
            SessionId::from_raw(9),
        );
        let handle = j.fork_prefix(key(), Seq::from_raw(3), child).unwrap();
        assert!(handle.shared);
        let a = j.export_prefix(key(), Seq::from_raw(3)).unwrap();
        let b = j.export_prefix(child, Seq::from_raw(3)).unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn terminal_creates_delivery_obligation() {
        let j = MemoryJournal::new();
        let mut ev = JournalEvent {
            event_id: EventId::from_raw(42),
            key: key(),
            seq: Seq::ZERO,
            epoch: EpochId::INITIAL,
            fence: None,
            injected_at_boundary: None,
            timestamp_ms: None,
            body: EventBody::Terminal {
                disposition: Terminal::Achieved,
                counters: RunCounters::default(),
            },
        };
        j.append_input(ev.clone()).unwrap();
        ev.seq = Seq::from_raw(1);
        assert_eq!(j.pending_deliveries().len(), 1);
        j.ack_delivery(EventId::from_raw(42), DeliveryResult::Confirmed)
            .unwrap();
        assert!(j.pending_deliveries().is_empty());
    }

    #[test]
    fn shred_keeps_source_subject_lineage() {
        let j = MemoryJournal::new();
        let alice = SubjectId::from_raw(2);
        let r = j.store_sensitive(alice, b"synthetic-secret").unwrap();
        j.shred_subject(alice).unwrap();
        assert!(j.get_ref(&r).is_tombstone());
    }

    /// The in-process adapter must satisfy every method on the port.
    #[test]
    fn memory_holds_the_whole_port_contract() {
        conformance::suite(&MemoryJournal::default());
    }

    /// Every `EventBody` variant must survive a fenced append in memory.
    #[test]
    fn every_event_body_survives_fenced_append_in_memory() {
        conformance::every_body_survives_fenced_append(
            &MemoryJournal::new(),
            conformance::session_key(),
        );
    }

    #[test]
    fn every_input_event_body_survives_unfenced_append_in_memory() {
        conformance::every_input_body_survives_unfenced_append(
            &MemoryJournal::new(),
            conformance::session_key(),
        );
    }

    #[test]
    fn a_retry_appends_once_and_reports_the_stored_seq_in_memory() {
        conformance::a_retry_appends_once_and_returns_the_stored_seq(
            &MemoryJournal::new(),
            conformance::session_key(),
        );
    }

    #[test]
    fn one_id_cannot_mean_two_messages_in_memory() {
        conformance::a_reused_id_with_different_content_is_refused(
            &MemoryJournal::new(),
            conformance::session_key(),
        );
    }

    #[test]
    fn distinct_ids_are_distinct_messages_in_memory() {
        conformance::a_different_id_is_not_a_duplicate(
            &MemoryJournal::new(),
            conformance::session_key(),
        );
    }

    /// Governance depends on payload class surviving inside the body.
    #[test]
    fn a_customer_content_payload_does_not_come_back_operational() {
        conformance::customer_content_survives(&MemoryJournal::new());
    }
}
