//! Session runtime: leases, admission, invariant projection, and the composition
//! builder that wires ports together.
//!
//! This crate sits between the pure loop (`golem-reducer`, `golem-executor`) and
//! the adapters (`golem-journal`, `golem-model`, …). It is the only crate that
//! is meant to see both the spec plane and the ports, assemble them into a
//! running session, and enforce replica-level capacity limits before a lease is
//! taken.
//!
//! # Assembling an agent
//!
//! [`Composition`] is the main integration surface. The typed builder means
//! [`CompositionBuilder::build`] only compiles once journal, model, identity, and
//! sandbox are all supplied; sandbox defaults to [`NoExec`](crate::sandbox::NoExec)
//! so agents that never execute code can omit it safely.
//!
//! ```
//! use golem_core::identity::{Principal, PrincipalKind, StaticIdentity};
//! use golem_core::journal::MemoryJournal;
//! use golem_core::model::ScriptedModel;
//! use golem_core::runtime::Composition;
//! use golem_core::sandbox::NoExec;
//! use golem_core::types::{SubjectId, TenantId};
//!
//! let composition = Composition::builder()
//!     .journal(MemoryJournal::new())
//!     .model(ScriptedModel::default())
//!     .identity(StaticIdentity {
//!         principal: Principal {
//!             kind: PrincipalKind::User,
//!             tenant: TenantId::from_raw(1),
//!             subject: SubjectId::from_raw(1),
//!         },
//!     })
//!     .sandbox(NoExec)
//!     .build()
//!     .unwrap();
//!
//! // The builder moved each port into one struct; nothing runs yet.
//! let _ = composition.journal;
//! ```
//!
//! Optional wiring — capability registry, governance config, residency region,
//! and a transport marker — can be added before [`CompositionBuilder::build`].
//!
//! A [`Composition`] collects the ports. Binding them to a socket is
//! `golem_server::serve`, which takes a session factory rather than a
//! composition: a replica builds one session per key, and each is told its own
//! tool table.
//!
//! # What is here today
//!
//! - [`acquire`] — admission and `RuntimeCompatId` gate before minting a
//!   [`FencedWriter`].
//! - [`fork`] — branch a session at its last rest point at or before a
//!   sequence, recording the parent in the child's first own row.
//! - [`replay`] — fold a journal prefix through [`reduce`] into [`State`].
//! - [`project_invariants`] — rebuildable alarm inputs for missing terminals,
//!   pending steers, and parked sessions.
//! - [`BoundedChannel`] — bounded queue that fails an effect when full rather
//!   than growing without limit.
//! - [`w3c_link`] — parse and propagate W3C traceparent headers.
//!
//! # Status
//!
//! **There is no working session actor loop in this crate.** Nothing here
//! spawns a task per session, runs a `select!` loop, drives model streams, or
//! implements a sweeper — `golem-session` does that, and `golem-server` binds
//! it to a socket.
//!
//! [`acquire`] checks admission and compatibility but does not perform a
//! database compare-and-swap; it mints a writer with a placeholder session key.
//! [`LeaseTable`] is declared but unused — no code reads or writes it.
//! `Resolve()` from the design docs is not implemented here yet; spec resolution
//! lives in [`crate::spec`] for now.
//!

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use crate::capabilities::Registry;
use crate::governance::Config as GovConfig;
use crate::identity::IdentityPort;
use crate::journal::{FencedWriter, JournalError, JournalEvent, JournalPort};
use crate::model::ModelPort;
use crate::reducer::at_rest;
pub use crate::reducer::{reduce, Phase, State};
use crate::sandbox::SandboxPort;
use crate::types::*;
use thiserror::Error;

/// Why a runtime operation was refused or could not proceed.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum RuntimeError {
    /// The worker's [`RuntimeCompatId`] cannot resume this epoch.
    ///
    /// Another compatible replica should take the session, or the epoch must
    /// cross an explicit migration boundary.
    #[error("incompatible runtime")]
    Incompatible,
    /// This replica is at its actor-count or memory watermark.
    ///
    /// Check happens before lease acquisition so saturated replicas never
    /// silently queue work.
    #[error("admission refused")]
    Admission,
    /// The session cannot proceed — typically an unknown journal event kind
    /// during replay that should park the session for a newer replica.
    #[error("parked: {0}")]
    Parked(&'static str),
    /// A composition slot was missing at [`CompositionBuilder::build`], or a
    /// journal load failed.
    #[error("{0}")]
    Other(&'static str),
}

/// A held session lease: who owns the tenure and which fence guards writes.
#[derive(Clone, Debug)]
pub struct Lease {
    /// The session this lease covers.
    pub key: SessionKey,
    /// The fence value for this tenure. Renewals do not bump it.
    pub fence: Fence,
    /// Which replica currently holds the lease.
    pub holder: ReplicaId,
    /// The runtime compatibility id advertised at acquisition.
    pub runtime: RuntimeCompatId,
}

/// Replica capacity snapshot used before lease acquisition.
#[derive(Clone, Debug)]
pub struct Admission {
    /// Maximum concurrent session actors on this replica.
    pub max_actors: usize,
    /// Maximum resident memory for actors, tap buffers, and hydrate cache.
    pub max_memory_bytes: usize,
    /// Current actor count.
    pub actors: usize,
    /// Current resident memory in bytes.
    pub memory_bytes: usize,
}

impl Admission {
    /// Returns whether this replica may accept another session actor.
    pub fn allow(&self) -> bool {
        self.actors < self.max_actors && self.memory_bytes < self.max_memory_bytes
    }
}

/// Gate lease acquisition on admission and runtime compatibility.
///
/// Returns a [`FencedWriter`] when both checks pass. The `migrating` flag
/// allows a worker whose id differs from the pin to acquire during an explicit
/// epoch migration.
///
/// # Status
///
/// This is a stub: it does not touch a lease table or perform compare-and-swap.
/// The returned writer carries a placeholder session key, not `pin`'s session.
pub fn acquire(
    lease: Option<&Lease>,
    worker: RuntimeCompatId,
    admission: &Admission,
    migrating: bool,
    pin: &EpochPin,
) -> Result<FencedWriter, RuntimeError> {
    if !admission.allow() {
        return Err(RuntimeError::Admission);
    }
    match pin.acquire_allowed(worker, migrating) {
        CompatDecision::Refuse => Err(RuntimeError::Incompatible),
        CompatDecision::Compatible | CompatDecision::Migrate => {
            let fence = lease.map(|l| l.fence.next()).unwrap_or(Fence::from_raw(1));
            Ok(FencedWriter::from_acquire(pin_key_placeholder(), fence))
        }
    }
}

fn pin_key_placeholder() -> SessionKey {
    SessionKey::new(
        TenantId::from_raw(0),
        SubjectId::from_raw(0),
        SessionId::from_raw(0),
    )
}

/// Alarm inputs derived from reducer state — rebuildable from the journal alone.
#[derive(Clone, Debug, PartialEq)]
pub struct InvariantView {
    /// Seconds (or ticks) since the last event while running without a terminal.
    /// Zero when idle or when a terminal has been recorded.
    pub missing_terminal_age: u64,
    /// Seconds while idle with undelivered steer injections waiting.
    pub pending_steer_age: u64,
    /// Whether the session is parked (unknown events, sweeper decline, etc.).
    pub parked: bool,
}

/// Project invariant-monitor fields from folded state and wall-clock age.
///
/// `last_event_age` is the caller's measure of time since the last journal
/// event; this function does not read a clock itself.
pub fn project_invariants(state: &State, last_event_age: u64, parked: bool) -> InvariantView {
    let missing = if state.last_terminal.is_none() && state.phase != Phase::Idle {
        last_event_age
    } else {
        0
    };
    let pending_steer = if state.phase == Phase::Idle
        && (!state.pending_inject.is_empty() || !state.pending_gated.is_empty())
    {
        last_event_age
    } else {
        0
    };
    InvariantView {
        missing_terminal_age: missing,
        pending_steer_age: pending_steer,
        parked,
    }
}

/// A fixed-capacity queue for actor-side channels.
///
/// When full, [`BoundedChannel::push`] returns [`ChannelFull::FailEffect`] so
/// the producer journals a failed outcome instead of buffering without bound.
#[derive(Clone, Debug)]
pub struct BoundedChannel<T> {
    cap: usize,
    q: Vec<T>,
}

impl<T> BoundedChannel<T> {
    /// Create a channel that accepts at most `cap` items before refusing pushes.
    pub fn new(cap: usize) -> Self {
        Self { cap, q: Vec::new() }
    }

    /// Append `item`, or return [`ChannelFull::FailEffect`] if at capacity.
    pub fn push(&mut self, item: T) -> Result<(), ChannelFull> {
        if self.q.len() >= self.cap {
            Err(ChannelFull::FailEffect)
        } else {
            self.q.push(item);
            Ok(())
        }
    }
}

/// A fully wired agent: all ports and policy hooks in one place.
///
/// Built through [`Composition::builder`]. Fields are public so the composition
/// root (`golem-server`) can move them into actors and HTTP handlers.
pub struct Composition<J, M, I, S> {
    /// Append-only session log and fence authority.
    pub journal: J,
    /// Model streaming port.
    pub model: M,
    /// Principal resolution at the transport edge.
    pub identity: I,
    /// Code execution isolation, if any. `None` only before build completes.
    pub sandbox: Option<S>,
    /// Registered capability packs for dispatch.
    pub registry: Registry,
    /// Data-governance hooks (classification, retention).
    pub governance: Option<GovConfig>,
    /// Residency region stamped on traces and pins.
    pub residency: Option<String>,
}

/// Type-state builder for [`Composition`].
///
/// Each `.journal()`, `.model()`, `.identity()`, and `.sandbox()` call narrows
/// the generic parameters so missing slots become compile errors at `.build()`.
pub struct CompositionBuilder<J, M, I, S> {
    journal: Option<J>,
    model: Option<M>,
    identity: Option<I>,
    sandbox: Option<S>,
    registry: Option<Registry>,
    governance: Option<GovConfig>,
    residency: Option<String>,
    _transports: u8,
}

impl Composition<(), (), (), crate::sandbox::NoExec> {
    /// Start building a composition. Sandbox defaults to [`NoExec`](crate::sandbox::NoExec).
    pub fn builder() -> CompositionBuilder<(), (), (), crate::sandbox::NoExec> {
        CompositionBuilder {
            journal: None,
            model: None,
            identity: None,
            sandbox: Some(crate::sandbox::NoExec),
            registry: None,
            governance: None,
            residency: None,
            _transports: 0,
        }
    }
}

impl<J, M, I, S> CompositionBuilder<J, M, I, S> {
    /// Supply the journal adapter.
    pub fn journal<NJ>(self, journal: NJ) -> CompositionBuilder<NJ, M, I, S> {
        CompositionBuilder {
            journal: Some(journal),
            model: self.model,
            identity: self.identity,
            sandbox: self.sandbox,
            registry: self.registry,
            governance: self.governance,
            residency: self.residency,
            _transports: self._transports,
        }
    }

    /// Supply the model adapter.
    pub fn model<NM>(self, model: NM) -> CompositionBuilder<J, NM, I, S> {
        CompositionBuilder {
            journal: self.journal,
            model: Some(model),
            identity: self.identity,
            sandbox: self.sandbox,
            registry: self.registry,
            governance: self.governance,
            residency: self.residency,
            _transports: self._transports,
        }
    }

    /// Supply the identity adapter.
    pub fn identity<NI>(self, identity: NI) -> CompositionBuilder<J, M, NI, S> {
        CompositionBuilder {
            journal: self.journal,
            model: self.model,
            identity: Some(identity),
            sandbox: self.sandbox,
            registry: self.registry,
            governance: self.governance,
            residency: self.residency,
            _transports: self._transports,
        }
    }

    /// Supply the sandbox adapter, replacing the default [`NoExec`](crate::sandbox::NoExec).
    pub fn sandbox<NS>(self, sandbox: NS) -> CompositionBuilder<J, M, I, NS> {
        CompositionBuilder {
            journal: self.journal,
            model: self.model,
            identity: self.identity,
            sandbox: Some(sandbox),
            registry: self.registry,
            governance: self.governance,
            residency: self.residency,
            _transports: self._transports,
        }
    }

    /// Register capability packs for executor dispatch.
    pub fn capabilities(mut self, registry: Registry) -> Self {
        self.registry = Some(registry);
        self
    }

    /// Attach data-governance configuration.
    pub fn governance(mut self, gov: GovConfig) -> Self {
        self.governance = Some(gov);
        self
    }

    /// Set the residency region for this deployment.
    pub fn residency(mut self, region: impl Into<String>) -> Self {
        self.residency = Some(region.into());
        self
    }

    /// Marker that transports were considered at the composition root.
    ///
    /// The transport value is not stored yet; this only records that wiring
    /// happened so review can grep for `.transports(`.
    pub fn transports(mut self, _: impl TransportSet) -> Self {
        self._transports = 1;
        self
    }

    /// Finish the composition, erroring if journal, model, or identity are missing.
    pub fn build(self) -> Result<Composition<J, M, I, S>, RuntimeError>
    where
        J: JournalPort,
        M: ModelPort,
        I: IdentityPort,
        S: SandboxPort,
    {
        Ok(Composition {
            journal: self.journal.ok_or(RuntimeError::Other("journal"))?,
            model: self.model.ok_or(RuntimeError::Other("model"))?,
            identity: self.identity.ok_or(RuntimeError::Other("identity"))?,
            sandbox: self.sandbox,
            registry: self.registry.unwrap_or_default(),
            governance: self.governance,
            residency: self.residency,
        })
    }
}

/// Marker trait for transport wiring at the composition root.
///
/// Implement on a zero-sized type in tests or the server binary once HTTP/SSE
/// handlers are connected.
pub trait TransportSet {}

/// In-memory lease index — declared for the sweeper design, not wired yet.
///
/// No production code reads or updates this table today.
#[derive(Clone, Debug, Default)]
pub struct LeaseTable {
    #[allow(dead_code)]
    inner: Arc<Mutex<HashMap<u128, Lease>>>,
}

impl LeaseTable {
    /// Create an empty lease table.
    pub fn new() -> Self {
        Self::default()
    }
}

/// Fold all durable events for `key` through [`reduce`], starting from `state`.
///
/// Returns [`RuntimeError::Parked`] when the journal contains an unknown event
/// kind — the session should stay leased-expired until a newer replica can decode it.
pub fn replay<J: JournalPort>(
    journal: &J,
    key: SessionKey,
    mut state: State,
) -> Result<State, RuntimeError> {
    for ev in journal.load(key).map_err(|_| RuntimeError::Other("load"))? {
        match ev {
            DecodedEvent::Unknown { .. } => return Err(RuntimeError::Parked("unknown_event")),
            DecodedEvent::Known(e) => state = reduce(&state, &e).0,
        }
    }
    Ok(state)
}

/// Why a fork was refused. Nothing was written.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum ForkError {
    /// The child would belong to a different tenant or subject.
    ///
    /// Grants, auto mode, and recalled knowledge travel with the history,
    /// and they are the parent principal's. Handing them to someone else
    /// needs `Resolve()`, which is not built.
    #[error("a session can only be forked by the principal it belongs to")]
    OtherPrincipal,
    /// The parent holds a row this build cannot read, at or before the
    /// point asked for, so where it was at rest cannot be known.
    #[error("the parent holds a row this build cannot read")]
    Unreadable,
    /// The parent was never at rest at or before the sequence asked for.
    #[error("the parent was never at rest at or before seq {0}")]
    NoRestPoint(u64),
    /// The journal refused or failed.
    #[error(transparent)]
    Journal(#[from] JournalError),
}

/// A fork that landed: the child, and the last parent sequence it holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Forked {
    /// The new session.
    pub child: SessionKey,
    /// Where its inherited history ends.
    pub at_seq: Seq,
}

/// The parent's folded state at the last rest point at or before `wanted`.
///
/// Folds with the built-in registry and an unlimited budget, because a
/// fork has no session config to read the real ones from. That can only
/// round further down, never up: calls open and close from journal rows
/// alone, so a rest found this way never leaves a call unanswered, and every
/// stop a smaller budget or a custom declaration would have made is followed
/// by a journaled terminal this fold also rests on.
///
/// One declaration changes what is owed rather than when a run stops: a
/// capability the parent declared `AsksUser` parks on its result and keeps a
/// message sent during the call owed, where this fold reads a tool and hands
/// that message to the next model call. The journal still shows the parent's
/// `Suspended { Question }` terminal, which this fold did not reach itself. A
/// question like that, in a run where this fold handed queued messages to a
/// model call, leaves them owed until the next run starts.
///
/// # Errors
///
/// [`ForkError::NoRestPoint`] when there is none, and
/// [`ForkError::Unreadable`] when a row at or before `wanted` cannot be
/// decoded.
pub fn fork_point(
    parent: SessionKey,
    events: &[DecodedEvent],
    wanted: Seq,
) -> Result<State, ForkError> {
    let mut state = State::new(parent, u32::MAX, u32::MAX);
    let mut rest = None;
    // Whether this run handed queued messages to a model call, and whether a
    // question this fold did not expect has left them owed.
    let mut handed_over = false;
    let mut owed = false;
    for decoded in events {
        match decoded {
            DecodedEvent::Unknown { seq, .. } if *seq > wanted => break,
            DecodedEvent::Unknown { .. } => return Err(ForkError::Unreadable),
            DecodedEvent::Known(event) if event.seq > wanted => break,
            DecodedEvent::Known(event) => {
                let was = state.phase;
                let queued = !state.pending_inject.is_empty() || !state.pending_gated.is_empty();
                let expected_question = state.question_pending;
                state = reduce(&state, event).0;
                let still_queued =
                    !state.pending_inject.is_empty() || !state.pending_gated.is_empty();
                if was == Phase::Idle && state.phase != Phase::Idle {
                    handed_over = false;
                    owed = false;
                } else if was == Phase::Running && queued && !still_queued {
                    handed_over = true;
                }
                if handed_over
                    && !expected_question
                    && matches!(
                        event.body,
                        EventBody::Terminal {
                            disposition: Terminal::Suspended {
                                cause: SuspendCause::Question,
                                ..
                            },
                            ..
                        }
                    )
                {
                    owed = true;
                }
                if at_rest(&state) && !owed {
                    rest = Some(state.clone());
                }
            }
        }
    }
    rest.ok_or(ForkError::NoRestPoint(wanted.raw()))
}

/// Make `child` a new session holding `parent`'s history through the last
/// rest point at or before `wanted`, and record where it came from.
///
/// The parent is only read. The child shares its prefix copy-on-write
/// ([`JournalPort::fork_prefix`]) and then opens with an
/// [`EventBody::Fork`] row of its own. Ask for `Seq::from_raw(u64::MAX)` to
/// fork at the latest rest point.
///
/// Two writes, not one transaction: if the row fails after the prefix
/// landed, the child holds the history without its provenance row, and a
/// retry into the same child is refused. Retry with a new one.
///
/// # Errors
///
/// [`ForkError::OtherPrincipal`] when `child` is not the same tenant and
/// subject; whatever [`fork_point`] returns; and
/// [`ForkError::Journal`], including [`JournalError::ForkRefused`] when
/// `child` is `parent` or already has history.
pub fn fork<J: JournalPort>(
    journal: &J,
    parent: SessionKey,
    wanted: Seq,
    child: SessionKey,
) -> Result<Forked, ForkError> {
    if parent.tenant != child.tenant || parent.subject != child.subject {
        return Err(ForkError::OtherPrincipal);
    }
    let events = journal.load(parent)?;
    let rest = fork_point(parent, &events, wanted)?;
    journal.fork_prefix(parent, rest.seq, child)?;
    let event_id = events
        .iter()
        .filter_map(|decoded| match decoded {
            DecodedEvent::Known(e) if e.seq <= rest.seq => Some(e.event_id.raw()),
            _ => None,
        })
        .max()
        .map_or(1, |m| m.saturating_add(1));
    journal.append_input(JournalEvent {
        event_id: EventId::from_raw(event_id),
        key: child,
        seq: Seq::ZERO,
        epoch: rest.epoch,
        fence: None,
        injected_at_boundary: None,
        timestamp_ms: None,
        body: EventBody::Fork {
            parent,
            at_seq: rest.seq,
            bundle_inherited: true,
        },
    })?;
    Ok(Forked {
        child,
        at_seq: rest.seq,
    })
}

/// Parse a W3C `traceparent` header and emit a child span link string.
///
/// Returns `None` when `incoming` is not a valid traceparent. The `origin`
/// argument is reserved for future span naming; it is not used yet.
pub fn w3c_link(incoming: &str, origin: OriginLink) -> Option<String> {
    let (tid, pid) = TraceContext::parse_w3c(incoming)?;
    let _ = origin;
    Some(TraceContext::child_parent(tid, pid))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn incompatible_worker_refuses_acquire() {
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
        let adm = Admission {
            max_actors: 10,
            max_memory_bytes: 1024,
            actors: 0,
            memory_bytes: 0,
        };
        let other = RuntimeCompatId::of_components("0.0.1", "old", "old", "old");
        assert!(matches!(
            acquire(None, other, &adm, false, &pin),
            Err(RuntimeError::Incompatible)
        ));
        assert!(acquire(None, RuntimeCompatId::current(), &adm, false, &pin).is_ok());
    }

    #[test]
    fn admission_refuses_over_watermark() {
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
        let adm = Admission {
            max_actors: 1,
            max_memory_bytes: 10,
            actors: 1,
            memory_bytes: 10,
        };
        assert!(matches!(
            acquire(None, RuntimeCompatId::current(), &adm, false, &pin),
            Err(RuntimeError::Admission)
        ));
    }

    #[test]
    fn missing_terminal_age_is_rebuildable() {
        let key = SessionKey::new(
            TenantId::from_raw(1),
            SubjectId::from_raw(1),
            SessionId::from_raw(1),
        );
        let mut s = State::new(key, 8, 8);
        s.phase = Phase::Running;
        let v = project_invariants(&s, 30, false);
        assert!(v.missing_terminal_age >= 30);
    }

    #[test]
    fn w3c_propagates() {
        let header = "00-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa-bbbbbbbbbbbbbbbb-01";
        assert!(w3c_link(header, OriginLink::Nested).is_some());
        assert!(w3c_link("bad", OriginLink::Fork).is_none());
    }

    struct DummyTransport;
    impl TransportSet for DummyTransport {}

    #[test]
    fn composition_replay_channel_and_invariants() {
        use crate::identity::{Principal, PrincipalKind, StaticIdentity};
        use crate::journal::{JournalPort, MemoryJournal};
        use crate::model::ScriptedModel;
        use crate::sandbox::NoExec;

        let key = SessionKey::new(
            TenantId::from_raw(1),
            SubjectId::from_raw(1),
            SessionId::from_raw(1),
        );
        let journal = MemoryJournal::new();
        journal
            .append_input(JournalEvent {
                event_id: EventId::from_raw(1),
                key,
                seq: Seq::ZERO,
                epoch: EpochId::INITIAL,
                fence: None,
                injected_at_boundary: None,
                timestamp_ms: None,
                body: EventBody::TimerFired { name: "t".into() },
            })
            .unwrap();
        let state = replay(&journal, key, State::new(key, 8, 8)).unwrap();
        assert_eq!(state.seq, Seq::from_raw(1));
        let mut ch = BoundedChannel::new(1);
        assert!(ch.push(1).is_ok());
        assert_eq!(ch.push(2), Err(ChannelFull::FailEffect));
        let _ = LeaseTable::new();
        let mut idle = State::new(key, 8, 8);
        idle.pending_inject.push(EventId::from_raw(1));
        let v = project_invariants(&idle, 5, true);
        assert_eq!(v.pending_steer_age, 5);
        assert!(v.parked);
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
        let other = RuntimeCompatId::of_components("0.0.1", "old", "old", "old");
        let adm = Admission {
            max_actors: 10,
            max_memory_bytes: 1024,
            actors: 0,
            memory_bytes: 0,
        };
        assert!(acquire(None, other, &adm, true, &pin).is_ok());
        let built = Composition::builder()
            .journal(journal)
            .model(ScriptedModel::default())
            .identity(StaticIdentity {
                principal: Principal {
                    kind: PrincipalKind::User,
                    tenant: TenantId::from_raw(1),
                    subject: SubjectId::from_raw(1),
                },
            })
            .sandbox(NoExec)
            .capabilities(Registry::new())
            .governance(crate::governance::Config::default())
            .residency("us-west-2")
            .transports(DummyTransport)
            .build()
            .unwrap();
        assert_eq!(built.residency.as_deref(), Some("us-west-2"));
    }
}

/// What an erasure request actually did.
///
/// A deletion request needs an auditable answer, and the answer is not always
/// "done". Returned rather than logged so a caller answering a regulator
/// cannot mistake a policy that declined to act for data that is gone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Erasure {
    /// Journal payloads tombstoned, and personal knowledge dropped when a
    /// store was supplied.
    Erased {
        /// Whether a knowledge store was present and cleared.
        knowledge_cleared: bool,
    },
    /// The tenant's policy has `shred_on_subject_deletion` off, so nothing was
    /// touched.
    ///
    /// Distinct from [`Erasure::Erased`] on purpose. A tenant that erases out
    /// of band is a legitimate configuration; a caller that reads "no error"
    /// as "the data is gone" is a compliance incident.
    DeclinedByPolicy,
}

/// Erase one subject: tombstone their journal payloads and drop their
/// knowledge.
///
/// This is the deletion path `golem-governance` describes and nothing called.
/// The pieces all existed — [`GovConfig::shred_on_subject_deletion`],
/// [`JournalPort::shred_subject`], and `KnowledgePort::forget_subject` — with
/// no one reading the policy to drive the two stores together.
///
/// **Knowledge is cleared before the journal is shredded.** Either order
/// leaves a window if the process dies midway, so the order is chosen for
/// which residue is tolerable: knowledge is a derived copy of what the journal
/// holds, and a copy outliving its source is strictly worse than a source
/// briefly outliving its copy. Retrying is safe either way — both operations
/// are idempotent.
///
/// Retention expiry for the journal is *not* here, and cannot be until
/// journal content carries a timestamp. Knowledge does, and its expiry is
/// [`expire_knowledge`].
///
/// # Errors
///
/// Whatever [`JournalPort::shred_subject`] returns. The journal's payloads
/// may still be readable then, so the erasure is not reported done; retry.
pub fn erase_subject<J: JournalPort, K: crate::knowledge::KnowledgePort>(
    governance: &GovConfig,
    journal: &J,
    knowledge: Option<&K>,
    tenant: TenantId,
    subject: SubjectId,
) -> Result<Erasure, JournalError> {
    if !governance.shred_on_subject_deletion {
        return Ok(Erasure::DeclinedByPolicy);
    }
    let knowledge_cleared = match knowledge {
        Some(k) => {
            k.forget_subject(tenant, subject);
            true
        }
        None => false,
    };
    journal.shred_subject(subject)?;
    Ok(Erasure::Erased { knowledge_cleared })
}

/// What a new session for this principal should be given: their knowledge,
/// minus what retention has expired, bounded to fit a prompt.
///
/// Called once per session, before its first row, by whoever composes the
/// session; the result is journaled as
/// [`EventBody::KnowledgeRecalled`] via
/// [`crate::knowledge::recall::event`]. `now` is supplied rather than read
/// because this crate has no clock.
///
/// # Errors
///
/// Whatever the store's [`KnowledgePort::recall`](crate::knowledge::KnowledgePort::recall)
/// returns. A caller that would rather start a session with no memory than
/// not start it should say so by matching, not by this function guessing.
pub fn recall<K: crate::knowledge::KnowledgePort + ?Sized>(
    knowledge: &K,
    tenant: TenantId,
    subject: SubjectId,
    governance: &GovConfig,
    now: crate::knowledge::UnixMillis,
    limits: &crate::knowledge::recall::RecallLimits,
) -> Result<crate::knowledge::Recalled, crate::knowledge::KnowledgeError> {
    let cutoffs = crate::knowledge::Expiry::from_policy(governance, now);
    Ok(crate::knowledge::recall::bound(
        knowledge.recall(tenant, subject)?,
        &cutoffs,
        limits,
    ))
}

/// Delete this tenant's knowledge that retention has expired.
///
/// Recall already hides expired entries; this is what makes them gone. A
/// policy with no retention set deletes nothing, and that is the default.
///
/// # Errors
///
/// Whatever the store's
/// [`KnowledgePort::expire`](crate::knowledge::KnowledgePort::expire) returns.
pub fn expire_knowledge<K: crate::knowledge::KnowledgePort + ?Sized>(
    knowledge: &K,
    tenant: TenantId,
    governance: &GovConfig,
    now: crate::knowledge::UnixMillis,
) -> Result<usize, crate::knowledge::KnowledgeError> {
    knowledge.expire(
        tenant,
        &crate::knowledge::Expiry::from_policy(governance, now),
    )
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod erasure_tests {
    use super::*;
    use crate::journal::MemoryJournal;
    use crate::knowledge::{Entry, KnowledgePort, MemoryKnowledge};
    use crate::types::{Class, Payload};

    fn enabled() -> GovConfig {
        GovConfig::builder().shred_on_subject_deletion(true).build()
    }

    /// Erasure reaches both stores, not just the one the journal owns.
    ///
    /// Knowledge is a second place the subject's content lives; a deletion
    /// that cleaned only the journal would leave it readable in recall.
    #[test]
    fn erasing_a_subject_clears_journal_and_knowledge() {
        let journal = MemoryJournal::default();
        let knowledge = MemoryKnowledge::default();
        let tenant = TenantId::from_raw(1);
        let subject = SubjectId::from_raw(2);
        let r = journal.store_sensitive(subject, b"regulated").unwrap();
        knowledge
            .harvest_personal(
                tenant,
                subject,
                vec![Entry::new(
                    "topic",
                    "theirs",
                    Payload::inline_text("body", Class::CustomerContent),
                )],
            )
            .unwrap();

        let out = erase_subject(&enabled(), &journal, Some(&knowledge), tenant, subject).unwrap();

        assert_eq!(
            out,
            Erasure::Erased {
                knowledge_cleared: true
            }
        );
        assert!(journal.get_ref(&r).is_tombstone());
        assert!(knowledge
            .recall(tenant, subject)
            .unwrap()
            .entries
            .is_empty());
    }

    /// A policy that declines must not read as a completed erasure.
    ///
    /// This is the whole reason the return type is not `()`: a caller
    /// answering a deletion request would otherwise take "no error" for "the
    /// data is gone", which is the failure that matters here.
    #[test]
    fn a_declined_policy_is_not_a_deletion() {
        let journal = MemoryJournal::default();
        let knowledge = MemoryKnowledge::default();
        let tenant = TenantId::from_raw(1);
        let subject = SubjectId::from_raw(2);
        let r = journal.store_sensitive(subject, b"regulated").unwrap();

        let out = erase_subject(
            &GovConfig::default(),
            &journal,
            Some(&knowledge),
            tenant,
            subject,
        )
        .unwrap();

        assert_eq!(out, Erasure::DeclinedByPolicy);
        assert!(!journal.get_ref(&r).is_tombstone());
    }

    /// Compositions without a knowledge store still erase, and say so rather
    /// than claiming they cleared something that was never there.
    #[test]
    fn erasure_reports_when_there_was_no_knowledge_store() {
        let journal = MemoryJournal::default();
        let out = erase_subject(
            &enabled(),
            &journal,
            None::<&MemoryKnowledge>,
            TenantId::from_raw(1),
            SubjectId::from_raw(2),
        )
        .unwrap();
        assert_eq!(
            out,
            Erasure::Erased {
                knowledge_cleared: false
            }
        );
    }

    /// Erasure is idempotent, so a retry after a partial failure is safe.
    #[test]
    fn erasing_twice_is_the_same_as_erasing_once() {
        let journal = MemoryJournal::default();
        let knowledge = MemoryKnowledge::default();
        let tenant = TenantId::from_raw(1);
        let subject = SubjectId::from_raw(2);
        let r = journal.store_sensitive(subject, b"regulated").unwrap();
        let first = erase_subject(&enabled(), &journal, Some(&knowledge), tenant, subject).unwrap();
        let second =
            erase_subject(&enabled(), &journal, Some(&knowledge), tenant, subject).unwrap();
        assert_eq!(first, second);
        assert!(journal.get_ref(&r).is_tombstone());
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod fork_tests {
    use super::*;
    use crate::journal::MemoryJournal;

    fn parent() -> SessionKey {
        SessionKey::new(
            TenantId::from_raw(1),
            SubjectId::from_raw(2),
            SessionId::from_raw(3),
        )
    }

    fn child() -> SessionKey {
        SessionKey::new(
            TenantId::from_raw(1),
            SubjectId::from_raw(2),
            SessionId::from_raw(4),
        )
    }

    fn input(journal: &MemoryJournal, key: SessionKey, id: u128, body: EventBody) {
        journal
            .append_input(JournalEvent {
                event_id: EventId::from_raw(id),
                key,
                seq: Seq::ZERO,
                epoch: EpochId::INITIAL,
                fence: None,
                injected_at_boundary: None,
                timestamp_ms: None,
                body,
            })
            .unwrap();
    }

    fn said(text: &str, id: u128) -> EventBody {
        EventBody::UserMessage {
            text: Payload::inline_text(text, Class::CustomerContent),
            interrupt: false,
            client_msg_id: ClientMsgId::from_raw(id),
            source: EventSource::Transport,
            attachments: Vec::new(),
        }
    }

    fn replied(text: &str) -> EventBody {
        EventBody::ModelTextBlock {
            block: 0,
            text: Payload::inline_text(text, Class::Operational),
            source: EventSource::Model,
            model: None,
        }
    }

    fn ended() -> EventBody {
        EventBody::Terminal {
            disposition: Terminal::Achieved,
            counters: RunCounters::default(),
        }
    }

    /// Two whole turns, rows 1-3 and 4-6: at rest after 3 and after 6.
    fn two_turns() -> MemoryJournal {
        let j = MemoryJournal::new();
        input(&j, parent(), 1, said("first", 1));
        input(&j, parent(), 2, replied("one"));
        input(&j, parent(), 3, ended());
        input(&j, parent(), 4, said("second", 4));
        input(&j, parent(), 5, replied("two"));
        input(&j, parent(), 6, ended());
        j
    }

    fn known(rows: &[DecodedEvent]) -> Vec<JournalEvent> {
        rows.iter()
            .filter_map(|d| match d {
                DecodedEvent::Known(e) => Some(e.clone()),
                DecodedEvent::Unknown { .. } => None,
            })
            .collect()
    }

    #[test]
    fn a_fork_inherits_the_prefix_and_records_its_parent() {
        let j = two_turns();
        let forked = fork(&j, parent(), Seq::from_raw(6), child()).unwrap();
        assert_eq!(
            forked,
            Forked {
                child: child(),
                at_seq: Seq::from_raw(6)
            }
        );
        let rows = known(&j.load(child()).unwrap());
        assert_eq!(rows.len(), 7);
        let last = rows.last().unwrap();
        assert_eq!(last.seq, Seq::from_raw(7));
        assert_eq!(
            last.body,
            EventBody::Fork {
                parent: parent(),
                at_seq: Seq::from_raw(6),
                bundle_inherited: true,
            }
        );
        assert_eq!(
            j.load(parent()).unwrap().len(),
            6,
            "the parent is untouched"
        );
    }

    #[test]
    fn a_fork_mid_turn_rounds_down_to_the_last_rest() {
        let j = two_turns();
        let forked = fork(&j, parent(), Seq::from_raw(5), child()).unwrap();
        assert_eq!(forked.at_seq, Seq::from_raw(3));
        assert_eq!(j.load(child()).unwrap().len(), 4);
    }

    #[test]
    fn a_fork_past_the_end_takes_the_last_rest() {
        let j = two_turns();
        let forked = fork(&j, parent(), Seq::from_raw(u64::MAX), child()).unwrap();
        assert_eq!(forked.at_seq, Seq::from_raw(6));
    }

    #[test]
    fn a_fork_before_any_rest_is_refused_and_writes_nothing() {
        let j = two_turns();
        assert_eq!(
            fork(&j, parent(), Seq::from_raw(2), child()),
            Err(ForkError::NoRestPoint(2))
        );
        assert!(j.load(child()).unwrap().is_empty());
    }

    #[test]
    fn a_fork_into_another_principal_is_refused() {
        let j = two_turns();
        let stranger = SessionKey::new(
            TenantId::from_raw(1),
            SubjectId::from_raw(9),
            SessionId::from_raw(4),
        );
        assert_eq!(
            fork(&j, parent(), Seq::from_raw(6), stranger),
            Err(ForkError::OtherPrincipal)
        );
        assert!(j.load(stranger).unwrap().is_empty());
    }

    #[test]
    fn forking_into_a_session_with_history_is_refused() {
        let j = two_turns();
        fork(&j, parent(), Seq::from_raw(6), child()).unwrap();
        assert!(matches!(
            fork(&j, parent(), Seq::from_raw(6), child()),
            Err(ForkError::Journal(JournalError::ForkRefused(_)))
        ));
    }

    /// A turn in which the parent's own `search` declaration — `AsksUser`,
    /// which the built-in registry does not know — parked on a question,
    /// optionally with a message the person sent while it ran. Rows 1-3 are
    /// a finished turn before it; the question's terminal is the last row.
    fn a_custom_question(queued: bool) -> (MemoryJournal, Seq) {
        let j = MemoryJournal::new();
        input(&j, parent(), 1, said("first", 1));
        input(&j, parent(), 2, replied("one"));
        input(&j, parent(), 3, ended());
        input(&j, parent(), 4, said("pick a bank", 4));
        let effect = EffectId::new(
            parent().session,
            EpochId::INITIAL,
            Seq::from_raw(5),
            EffectPath::root(0),
        );
        input(
            &j,
            parent(),
            5,
            EventBody::ToolCall {
                effect: effect.clone(),
                capability: CapabilityId::Search,
                block: BlockIndex::from_raw(0),
                args: serde_json::json!({}),
                pc_label: FlowLabel::operational_trusted(),
            },
        );
        if queued {
            input(&j, parent(), 6, said("and add Chase", 6));
        }
        input(
            &j,
            parent(),
            7,
            EventBody::CapabilityResult {
                effect,
                capability: CapabilityId::Search,
                outcome: Outcome::Ok,
                payload: Payload::inline_text("asked", Class::Operational),
                classification: Class::Operational,
                trust: Trust::Trusted,
                subtree: None,
                loads: Vec::new(),
                block: BlockIndex::from_raw(0),
                refused: false,
            },
        );
        input(
            &j,
            parent(),
            8,
            EventBody::Terminal {
                disposition: Terminal::Suspended {
                    cause: SuspendCause::Question,
                    next: Actor::Owner,
                },
                counters: RunCounters::default(),
            },
        );
        let last = known(&j.load(parent()).unwrap()).last().unwrap().seq;
        (j, last)
    }

    /// The parent's reducer parked on the question and still owes the
    /// message sent during it. The fork's fold, not knowing the declaration,
    /// handed that message to a model call that never happened; the point
    /// must not read as rest on that fold's say-so.
    #[test]
    fn a_question_the_fold_did_not_expect_still_owes_its_queued_message() {
        let (j, question) = a_custom_question(true);
        let forked = fork(&j, parent(), question, child()).unwrap();
        assert_eq!(
            forked.at_seq,
            Seq::from_raw(3),
            "rounds down past the question"
        );

        input(&j, parent(), 9, said("the first one", 9));
        input(&j, parent(), 10, replied("done"));
        input(&j, parent(), 11, ended());
        let later = SessionKey::new(parent().tenant, parent().subject, SessionId::from_raw(5));
        let answered = fork(&j, parent(), Seq::from_raw(u64::MAX), later).unwrap();
        assert!(
            answered.at_seq > question,
            "the run the answer opened carries the message, so its end is rest: {answered:?}"
        );
    }

    /// The same question with nothing queued owes nothing: the parent is at
    /// rest there, waiting for an answer, and a fork may cut there.
    #[test]
    fn a_question_with_nothing_queued_is_a_rest_point() {
        let (j, question) = a_custom_question(false);
        let forked = fork(&j, parent(), question, child()).unwrap();
        assert_eq!(forked.at_seq, question);
    }

    #[test]
    fn the_child_folds_to_rest_and_knows_its_parent() {
        let j = two_turns();
        fork(&j, parent(), Seq::from_raw(3), child()).unwrap();
        let state = replay(&j, child(), State::new(child(), 8, 8)).unwrap();
        assert!(at_rest(&state));
        assert_eq!(
            state.fork_of.map(|f| (f.parent, f.at_seq)),
            Some((parent(), Seq::from_raw(3)))
        );
    }
}
