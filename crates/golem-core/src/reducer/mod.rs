//! The control flow of a session, as a pure function.
//!
//! Every decision the harness makes — call the model again, dispatch a tool,
//! suspend for approval, end the run — is made here, by [`reduce`]. Nothing in
//! this crate performs IO, sleeps, reads a clock, or logs. It takes the state
//! you have and the event that just happened, and returns the next state plus
//! a list of [`Effect`]s for someone else to carry out.
//!
//! ```text
//!     (State, JournalEvent)  ->  (State, Vec<Effect>)
//! ```
//!
//! That signature is the whole design. Because it is pure, the entire behavior
//! of the system is testable with no database, no network, and no async
//! runtime. Because it is total, there is no error path to reason about: any
//! event is foldable against any state.
//!
//! # How it fits together
//!
//! The reducer never acts. It *decides*, and the executor acts:
//!
//! 1. An event is appended to the journal.
//! 2. [`reduce`] folds it into the current [`State`] and returns effects.
//! 3. The executor performs those effects, producing new events.
//! 4. Those events are appended, and the cycle repeats.
//!
//! State is therefore never authoritative — the journal is. [`State`] is just
//! the fold of every event so far, which is why replaying a journal from
//! [`State::new`] reconstructs a session exactly.
//!
//! # Example
//!
//! A user message on an idle session starts a run and asks for a model call:
//!
//! ```
//! use golem_core::reducer::{reduce, Phase, State};
//! use golem_core::types::*;
//!
//! let key = SessionKey::new(
//!     TenantId::from_raw(1),
//!     SubjectId::from_raw(1),
//!     SessionId::from_raw(1),
//! );
//! let state = State::new(key, 8, 8);
//!
//! let event = JournalEvent {
//!     event_id: EventId::from_raw(1),
//!     key,
//!     seq: Seq::from_raw(1),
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
//! };
//!
//! let (next, effects) = reduce(&state, &event);
//!
//! assert_eq!(next.phase, Phase::Running);
//! assert!(effects.iter().any(|e| matches!(e, Effect::CallModel { .. })));
//! ```
//!
//! # Properties you can rely on
//!
//! - **Deterministic.** The same state and event always produce the same
//!   result, so a journal replays identically on any machine at any time.
//! - **Infallible.** [`reduce`] cannot fail or panic; it has no `Result`.
//! - **Uninstrumented.** The reducer emits no logs or spans on purpose. Its
//!   decisions are already journaled, and an event is a stronger record than a
//!   log line describing the same decision.
//! - **Idempotent on input.** Events carrying a `client_msg_id` are folded at
//!   most once, so a retried message cannot start two runs.
//!
//! # Not yet implemented
//!
//! `Revert` and `TimerFired` are accepted and advance the sequence, but do
//! not otherwise change state. Their handling is not yet implemented. `Fork` records where a
//! forked session's history came from, in [`State::fork_of`], and changes
//! nothing else. `Compaction` and
//! `KnowledgeRecalled` are inert here by design: they shape the prompt, which
//! the transcript reads from the journal, and change nothing the fold decides.
//!
//! `Artifact` moves both artifact pointers. They diverge only under `Revert`,
//! which is why that one is still inert.
//!

use std::collections::{BTreeMap, BTreeSet};

use crate::capabilities::Registry;
use crate::types::*;
use sha2::{Digest, Sha256};

/// Where a forked session's history came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ForkOf {
    /// The session whose prefix this one inherited.
    pub parent: SessionKey,
    /// The last parent sequence it inherited.
    pub at_seq: Seq,
}

/// Whether the session is between runs, in one, or winding one down.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// No run in progress. A user message here starts one.
    Idle,
    /// A run is in progress: the model is being called, or effects are out.
    Running,
    /// Cancelled or interrupted. Outstanding effects finish and journal their
    /// results, but no new work is dispatched and no further model call is made.
    Draining,
}

/// A model call the fold has dispatched and not yet seen answered.
#[derive(Clone, Debug, PartialEq)]
pub struct OpenCall {
    /// The call's effect id.
    pub effect: EffectId,
    /// What it runs.
    pub capability: CapabilityId,
    /// Its arguments, kept so an approved gate can dispatch it.
    pub args: serde_json::Value,
    /// Its block in the model response.
    pub block: BlockIndex,
    /// Control-context trust recorded when the call was dispatched (and
    /// refreshed if an approval gate later dispatches it under an untrusted
    /// flow), so result folding checks execution-time trust rather than
    /// fold-time trust.
    pub trust: Trust,
}

/// A held call waiting on an approval answer.
#[derive(Clone, Debug, PartialEq)]
pub struct OpenGate {
    /// The held call.
    pub call: OpenCall,
    /// The effective setting the gate was raised under.
    pub mode: Approval,
    /// Whether a standing grant or auto mode answers it, in which case the turn does not wait.
    pub auto: bool,
}

/// Why a session is draining.
///
/// [`Phase::Draining`] alone cannot say, and the two ends differ: a cancelled
/// run is `Abandoned { Cancelled }` and a redirected one is the run the
/// release starts. Inferring it from an empty queue is wrong in the case
/// that matters — a redirect whose release was declined has joined
/// everything and still owes a message.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrainCause {
    /// The user took the work back. `Cancel` emptied the queue.
    Cancelled,
    /// The user redirected. The queue holds the message that redirected them.
    Redirected,
}

/// When a deferred tool was loaded into the model's view and last used, by
/// run number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Loaded {
    /// The run in which it was first loaded.
    pub loaded_run: u32,
    /// The latest run in which the model called it or asked for it again.
    pub last_used_run: u32,
}

/// The fold of every event in a session so far.
///
/// Derived, never authoritative — the journal is the source of truth, and this
/// is what you get by folding it. Two folds of the same prefix are equal, which
/// is what [`State::digest`] and checkpoints rely on.
///
/// Fields are public so projections and tests can read them. Only [`reduce`]
/// should write them.
#[derive(Clone, Debug, PartialEq)]
pub struct State {
    /// Which tenant, subject, and session this state belongs to.
    pub key: SessionKey,
    /// Sequence number of the most recently folded event.
    pub seq: Seq,
    /// Current epoch. Advances on `Epoch`, invalidating older effect ids.
    pub epoch: EpochId,
    /// Runtime compatibility pin carried by the current epoch, if any.
    pub pin: Option<EpochPin>,
    /// Whether a run is in progress. See [`Phase`].
    pub phase: Phase,
    /// Count of dispatched effects the next model call is still waiting on.
    /// A turn boundary is reached when this hits zero.
    pub foreground: u32,
    /// Whether a mutating capability is in flight. At most one at a time;
    /// later ones queue behind it.
    pub mutating_in_flight: bool,
    /// Events that arrived mid-run and are waiting for the next boundary.
    pub pending_inject: Vec<EventId>,
    /// User messages journaled while an approval gate was open. They must not
    /// enter a prompt until the gated turn finishes and [`release_pending`]
    /// opens the next run.
    pub pending_gated: Vec<EventId>,
    /// Why this session is draining, when it is. `None` in every other phase.
    pub drain_cause: Option<DrainCause>,
    /// Model calls remaining in this session's budget. Reaching zero suspends
    /// the run rather than failing it.
    pub model_calls_left: u32,
    /// Capability calls remaining in this session's budget.
    pub cap_calls_left: u32,
    /// Budget reserved for delegated children, keyed by child hint. Reserved
    /// before the child exists so takeover cannot double-spend it.
    pub reservations: BTreeMap<u128, BudgetAllowance>,
    /// Model calls, tool executions, and other counts for this session and its
    /// subtree. Reported on the terminal event.
    pub counters: RunCounters,
    /// Quality signals folded so far. See [`project_quality`].
    pub signals: Vec<QualitySignal>,
    /// Whether authorization was revoked mid-session. Once set, dispatches are
    /// refused and the run ends at the next boundary.
    pub revoked: bool,
    /// The session's accumulated information-flow label — the join of every
    /// capability result folded so far.
    ///
    /// Monotonic, because both halves of the join are: `Untrusted` absorbs on
    /// the trust side and the more sensitive class wins on the other. Once a
    /// capability declaring [`crate::types::Trust::Untrusted`] returns, the
    /// session's control context stays untrusted for the rest of the session.
    ///
    /// [`dispatch`] stamps this onto the `pc_label` of every request it builds.
    /// That is what makes `RefuseUntrustedControl` reachable: without it the
    /// label is a constant and the implicit-flow rule cannot fire.
    pub flow: FlowLabel,
    /// Whether any mutating capability executed while `flow.trust` was
    /// [`Trust::Untrusted`]. When set, external state (such as files on disk)
    /// may carry tainted writes, so `TaskBoundary` keeps `flow` rather than
    /// resetting it.
    pub mutated_while_untrusted: bool,
    /// `client_msg_id`s already folded, so a retried input is ignored.
    pub seen_client: BTreeSet<u128>,
    /// Dispatched effects that have not yet returned a result.
    pub open_effects: BTreeMap<String, CapabilityId>,
    /// Outcomes of completed effects, for replay and reconciliation.
    pub results: BTreeMap<String, Outcome>,
    /// The disposition this run ended with, once it has ended.
    pub last_terminal: Option<Terminal>,
    /// Whether any model call has been made, so an empty session is
    /// distinguishable from one that ran.
    pub exposed: bool,
    /// Whether a terminal is waiting on delivery acknowledgement.
    pub delivery_pending: bool,
    /// How many sequence numbers a pending hard validator may lag before its
    /// axis is treated as stale.
    pub max_signal_age: u64,
    /// Whether a deterministic validator is outstanding. While set, quality is
    /// reported stale rather than passed.
    pub pending_hard_validator: bool,
    /// Subject chain for this session, including forks and delegation parents.
    pub lineage: Vec<SubjectId>,
    /// Where this session's history came from, when it is a fork.
    ///
    /// Provenance only: nothing the fold decides reads it, so it is not part
    /// of [`State::digest`] and adding it changed no checkpoint.
    pub fork_of: Option<ForkOf>,
    /// Sequence through which quality signals have been projected.
    pub quality_through: Seq,
    /// Head of the build chain: the newest artifact folded, following
    /// `supersedes`.
    ///
    /// Forward only. Superseding emits a new artifact linked to the old and
    /// overwrites nothing, so a revert leaves this where it is and moves
    /// [`State::current_artifact`] instead.
    pub newest_artifact: Option<ArtifactId>,
    /// The artifact the working tree is supposed to match.
    ///
    /// Equal to [`State::newest_artifact`] until a revert separates them. The
    /// sandbox reconciles toward this rather than being commanded backward,
    /// which is what keeps a revert a pure fold: a checkout that failed
    /// halfway would leave state and tree disagreeing with no transaction to
    /// undo.
    pub current_artifact: Option<ArtifactId>,
    /// Whether a question has been put to the owner and not yet answered.
    ///
    /// State rather than a test on the result being folded, because a model
    /// may call `ask_user` alongside other work in one response. The ask can
    /// then return while `foreground` is still above zero, which proves
    /// nothing about whether the turn is over — and the sibling's result
    /// would reach the boundary at zero and start a run, handing the model
    /// the chance to answer its own question.
    ///
    /// Cleared by [`start_run`], because the answer is the next user message
    /// and the run it opens is what settles the question.
    pub question_pending: bool,
    /// Model calls dispatched and not yet answered, by effect key.
    pub calls: BTreeMap<String, OpenCall>,
    /// Dispatched calls the principal stopped waiting on, by effect key,
    /// until their result lands.
    ///
    /// Folded rather than left to the executor, which also knows, because
    /// the executor's copy dies with its process. A restarted session that
    /// answered a backgrounded call as a foreground one would take one off a
    /// foreground count the call no longer holds.
    pub backgrounded: BTreeSet<String>,
    /// Open approval gates, by raw gate id.
    pub gates: BTreeMap<u128, OpenGate>,
    /// Capabilities the principal has turned auto mode on for.
    pub auto_approve: BTreeSet<CapabilityId>,
    /// Calls the current model response has run, for each capability that
    /// declares `max_per_response`. Emptied when a model call is dispatched.
    pub calls_this_response: BTreeMap<CapabilityId, u32>,
    /// Scopes the principal remembered this session, by capability.
    pub grants: BTreeSet<(CapabilityId, GrantScope)>,
    /// How many runs this session has opened. The first run is 1.
    ///
    /// Not part of [`State::digest`]: adding it would make every checkpoint
    /// written before tool search existed fail verification.
    pub runs: u32,
    /// Deferred tools currently in the model's view. Core tools never appear.
    pub loaded: BTreeMap<CapabilityId, Loaded>,
    /// Journal sequence of each currently loaded tool's latest load request.
    /// Used to avoid applying a delayed unload record to a later load request.
    pub loaded_at: BTreeMap<CapabilityId, Seq>,
    /// What this agent defers. `None` defers nothing and loads nothing.
    ///
    /// Configuration, like [`State::registry`]: pinned with the bundle, not
    /// folded from events, and not part of [`State::digest`]. Behind an
    /// `Arc` because the fold clones state per event.
    pub tool_search: Option<std::sync::Arc<ToolSearch>>,
    /// What each capability this session can call was declared to be.
    ///
    /// The fold used to recognise names — `ask_user` parks the turn,
    /// `delegate` suspends it, `apply_patch` mutates — and so the set of
    /// capabilities a session could reason about was the set this crate had
    /// heard of. Now it reads [`CapabilityDecl::behavior`] and `mutating`
    /// from here, and a root that declares a capability of its own gets the
    /// same treatment its declaration asks for.
    ///
    /// Configuration, like the budgets: not folded from events, not part of
    /// [`State::digest`], and the same for every event in a session. Roots
    /// set it with [`State::with_registry`] to the registry they dispatch
    /// against; [`State::new`] assumes the built-in declarations, which is
    /// right for every session that registers only built-in packs and wrong
    /// for one that redeclares a built-in name differently — hence the
    /// setter. Behind an `Arc` because the fold clones state per event.
    pub registry: std::sync::Arc<Registry>,
}

impl State {
    /// Open a fresh session state, before any event has been folded.
    ///
    /// `model_budget` is raised to the read-dependent-edit floor if it is below
    /// it — a budget too small to do useful work is treated as a mistake rather
    /// than honored.
    pub fn new(key: SessionKey, model_budget: u32, cap_budget: u32) -> Self {
        Self {
            registry: std::sync::Arc::new(Registry::builtin()),
            key,
            seq: Seq::ZERO,
            epoch: EpochId::INITIAL,
            pin: None,
            phase: Phase::Idle,
            foreground: 0,
            mutating_in_flight: false,
            pending_inject: Vec::new(),
            pending_gated: Vec::new(),
            drain_cause: None,
            model_calls_left: model_budget.max(MIN_MAX_MODEL_CALLS),
            cap_calls_left: cap_budget,
            reservations: BTreeMap::new(),
            counters: RunCounters::default(),
            signals: Vec::new(),
            revoked: false,
            flow: FlowLabel::operational_trusted(),
            mutated_while_untrusted: false,
            seen_client: BTreeSet::new(),
            open_effects: BTreeMap::new(),
            results: BTreeMap::new(),
            last_terminal: None,
            exposed: false,
            delivery_pending: false,
            max_signal_age: 8,
            pending_hard_validator: false,
            lineage: vec![key.subject],
            fork_of: None,
            quality_through: Seq::ZERO,
            newest_artifact: None,
            current_artifact: None,
            question_pending: false,
            calls: BTreeMap::new(),
            backgrounded: BTreeSet::new(),
            gates: BTreeMap::new(),
            auto_approve: BTreeSet::new(),
            calls_this_response: BTreeMap::new(),
            grants: BTreeSet::new(),
            runs: 0,
            loaded: BTreeMap::new(),
            loaded_at: BTreeMap::new(),
            tool_search: None,
        }
    }

    /// The first of `offers` a standing grant answers, narrowest first.
    #[must_use]
    pub fn covering<'a>(
        &self,
        capability: CapabilityId,
        offers: &'a [Remember],
    ) -> Option<&'a Remember> {
        offers.iter().find(|offer| match offer {
            Remember::Tool => self.auto_approve.contains(&capability),
            Remember::Scope(scope) => self.grants.contains(&(capability, scope.clone())),
        })
    }

    /// Gates the principal has to answer, as opposed to ones auto mode takes.
    #[must_use]
    pub fn awaiting(&self) -> usize {
        self.gates.values().filter(|g| !g.auto).count()
    }

    /// Whether the principal stopped waiting on `effect` and its result has
    /// not landed yet.
    #[must_use]
    pub fn is_backgrounded(&self, effect: &EffectId) -> bool {
        self.backgrounded.contains(&effect_key(effect))
    }

    /// Fold against `registry`'s declarations instead of the built-in ones.
    ///
    /// Hand this the same registry dispatch authorizes against. See
    /// [`State::registry`].
    #[must_use]
    pub fn with_registry(mut self, registry: std::sync::Arc<Registry>) -> Self {
        self.registry = registry;
        self
    }

    /// Fold under `policy`: its deferred tools stay out of the model's view
    /// until a result loads them.
    #[must_use]
    pub fn with_tool_search(mut self, policy: std::sync::Arc<ToolSearch>) -> Self {
        self.tool_search = Some(policy);
        self
    }

    /// The tools a model call offers, out of the `offered` ones the root
    /// registered.
    ///
    /// Without a policy, all of them. With one: every core tool, every
    /// loaded deferred tool, and `search_tools` while some group is
    /// searchable.
    #[must_use]
    pub fn visible_tools(&self, offered: &[CapabilityId]) -> BTreeSet<CapabilityId> {
        let Some(policy) = self.tool_search.as_deref() else {
            return offered.iter().copied().collect();
        };
        offered
            .iter()
            .copied()
            .filter(|tool| {
                if *tool == CapabilityId::SearchTools {
                    return policy.any_searchable();
                }
                !policy.is_deferred(*tool) || self.loaded.contains_key(tool)
            })
            .collect()
    }

    /// How this session's registry declares `capability` to behave.
    ///
    /// [`Behavior::Tool`] for anything unregistered: a name the registry does
    /// not hold cannot have been dispatched, and if it turns up in a result
    /// anyway — a refused call, a journal from a binary that linked more —
    /// treating it as an ordinary tool is the fold that changes nothing.
    pub fn behavior_of(&self, capability: CapabilityId) -> Behavior {
        self.registry
            .get(capability)
            .map_or(Behavior::Tool, |d| d.behavior)
    }

    /// The quality view for this state. Shorthand for [`project_quality`].
    pub fn snapshot(&self) -> QualitySnapshot {
        project_quality(self)
    }

    /// A content hash over the control-flow-carrying parts of this state.
    ///
    /// Used to verify a journaled checkpoint against a fresh fold — see
    /// [`verify_checkpoint`]. Covers sequence, epoch, phase, remaining model
    /// budget, model-call counters, and revocation; not the full struct.
    pub fn digest(&self) -> crate::types::ContentDigest {
        let mut h = Sha256::new();
        h.update(self.seq.raw().to_be_bytes());
        h.update(self.epoch.raw().to_be_bytes());
        h.update([self.phase as u8]);
        h.update(self.model_calls_left.to_be_bytes());
        h.update(self.counters.self_model_calls.to_be_bytes());
        h.update(self.counters.subtree_model_calls.to_be_bytes());
        h.update(u32::from(self.revoked).to_be_bytes());
        crate::types::ContentDigest::from_bytes(h.finalize().into())
    }
}

/// Fold one event into the session state and return the work it implies.
///
/// This is the only place session control flow is decided. It is pure, total,
/// and deterministic: no IO, no clock, no panic, no `Result`.
///
/// The returned [`Effect`]s are requests, not actions — the caller performs
/// them and journals what happened, which produces the next event to fold.
/// Dropping them stalls the session but cannot corrupt it, since the journal
/// still holds everything that actually occurred.
///
/// An event whose `client_msg_id` has already been folded is ignored, and the
/// returned effects are empty.
pub fn reduce(state: &State, event: &JournalEvent) -> (State, Vec<Effect>) {
    let mut next = state.clone();
    next.seq = event.seq;
    if let Some(id) = event.body.client_msg_id() {
        if !next.seen_client.insert(id.raw()) {
            return (next, Vec::new());
        }
    }
    let mut effects = Vec::new();
    match &event.body {
        EventBody::Epoch { pin } => {
            next.epoch = next.epoch.next();
            next.pin = Some(pin.clone());
        }
        EventBody::UserMessage { interrupt, .. } => {
            let gated = !next.gates.is_empty();
            if next.phase == Phase::Idle && !gated {
                start_run(&mut next, &mut effects);
            } else {
                // Owed: journaled, and no model call has been assembled that
                // includes it yet. One session never has two model calls in
                // flight, so the answer is deferred rather than refused, and
                // the debt is state rather than something a driver works out
                // by watching frames go past.
                let open = next.phase == Phase::Running || (next.phase == Phase::Idle && gated);
                if *interrupt && open {
                    next.pending_inject.push(event.event_id);
                    next.phase = Phase::Draining;
                    next.drain_cause = Some(DrainCause::Redirected);
                    withdraw_gates(&mut next, &mut effects);
                    // An interrupt with nothing in flight has nothing to
                    // drain, and no later event would arrive to notice.
                    maybe_boundary(&mut next, &mut effects);
                } else if gated {
                    next.pending_gated.push(event.event_id);
                } else {
                    next.pending_inject.push(event.event_id);
                }
            }
        }
        EventBody::Invoke {
            capability, args, ..
        } => {
            if next.revoked {
                effects.push(refusal(&next, *capability, "authz_revoked"));
            } else {
                effects.push(dispatch(
                    &next,
                    next_effect(&next, 0),
                    *capability,
                    args.clone(),
                    BlockIndex::from_raw(0),
                    false,
                    Trust::Trusted,
                ));
                next.foreground = next.foreground.saturating_add(1);
                next.phase = Phase::Running;
            }
        }
        EventBody::Approval {
            gate_id,
            approved,
            note,
            remember,
            ..
        } => {
            // An answer to no open gate is a retry or a race with a cancel,
            // and changes nothing.
            if let Some(gate) = next.gates.remove(&gate_id.raw()) {
                if *approved {
                    match remember {
                        Some(Remember::Tool) => {
                            next.auto_approve.insert(gate.call.capability);
                        }
                        Some(Remember::Scope(scope)) => {
                            next.grants.insert((gate.call.capability, scope.clone()));
                        }
                        None => {}
                    }
                }
                if next.phase == Phase::Idle {
                    next.phase = Phase::Running;
                    next.drain_cause = None;
                }
                let OpenCall {
                    effect,
                    capability,
                    args,
                    block,
                    trust,
                } = gate.call;
                if *approved {
                    let exec_trust = next.flow.trust.join(trust);
                    if let Some(open) = next.calls.get_mut(&effect_key(&effect)) {
                        open.trust = exec_trust;
                    }
                    effects.push(dispatch(
                        &next, effect, capability, args, block, false, trust,
                    ));
                } else {
                    effects.push(Effect::Decline {
                        effect,
                        capability,
                        block,
                        why: Declined::Principal { note: note.clone() },
                    });
                }
            }
        }
        EventBody::Cancel { .. } => {
            // Only a run can be cancelled. Draining from `Idle` would put the
            // session in a phase that only a terminal leaves, and `settle`
            // would then write an `Abandoned` row for a turn that never
            // began — the mirror of the rule `fail_turn` already follows.
            // A turn parked on a gate began, so it can be cancelled.
            if next.phase != Phase::Idle || !next.gates.is_empty() {
                next.phase = Phase::Draining;
                next.drain_cause = Some(DrainCause::Cancelled);
                withdraw_gates(&mut next, &mut effects);
            }
            // A cancel is not a pause. Messages that never reached a prompt
            // are taken back with the work, and named so the driver can
            // journal what was dropped. Outside `Running` too: an idle
            // session can be holding a debt a declined release left there,
            // and the user cancelling means they want it back.
            let mut withdrawn = std::mem::take(&mut next.pending_inject);
            withdrawn.append(&mut std::mem::take(&mut next.pending_gated));
            if !withdrawn.is_empty() {
                effects.push(Effect::WithdrawMessages {
                    messages: withdrawn,
                });
            }
        }
        EventBody::Revert { .. } => {
            // The user undoing the agent's work is the correction this axis
            // counts, so it does not pass. Hard because the row is the
            // evidence: nobody judged it. `UserCorrection` is outside
            // `hard_fail`, so recording it never stops the session; that
            // stays the owner's call.
            next.signals.push(QualitySignal {
                source: SourceId::from_raw(0),
                method: MethodId::from_raw(0),
                method_version: 0,
                applies_through: event.seq,
                // No `EvidenceRef` names a journal row, and a revert has no
                // artifact of its own. Zero says "none", not some build.
                evidence: EvidenceRef::Artifact(ArtifactId::from_raw(0)),
                signal_kind: SignalKind::Hard,
                confidence: None,
                classification: Class::Operational,
                axis: QualityAxis::UserCorrection,
                passed: false,
            });
            // Shown when it happens, like any other signal, not at whatever
            // boundary next projects quality. `quality_through` moves to this
            // row at the end of `reduce`; moved first here, or the signal
            // this row just recorded is ahead of the snapshot and left out.
            next.quality_through = event.seq;
            effects.push(Effect::ProjectQuality {
                snapshot: project_quality(&next),
            });
        }
        EventBody::Fork { parent, at_seq, .. } => {
            next.fork_of = Some(ForkOf {
                parent: *parent,
                at_seq: *at_seq,
            });
            if !next.lineage.contains(&parent.subject) {
                next.lineage.push(parent.subject);
            }
        }
        EventBody::AutoApprove {
            capability,
            enabled,
            ..
        } => {
            if *enabled {
                next.auto_approve.insert(*capability);
            } else {
                next.auto_approve.remove(capability);
            }
        }
        EventBody::GrantRevoked {
            capability, scope, ..
        } => {
            next.grants.remove(&(*capability, scope.clone()));
        }
        EventBody::AuthzRevoked { .. } => {
            next.revoked = true;
        }
        EventBody::ToolCall {
            effect,
            capability,
            block,
            args,
            pc_label,
        } => {
            // A revoked session emits no dispatch at all. Absence is the
            // refusal, and the caller journals a failed result. The `invoke`
            // arm above says this with `refusal()`, which builds something
            // shaped like a dispatch — an executor handed one would run the
            // capability with `{"refused": ...}` as its arguments. Not copied
            // here on purpose.
            if !next.revoked {
                let dispatch_trust = next.flow.trust.join(pc_label.trust);
                next.open_effects.insert(effect_key(effect), *capability);
                next.calls.insert(
                    effect_key(effect),
                    OpenCall {
                        effect: effect.clone(),
                        capability: *capability,
                        args: args.clone(),
                        block: *block,
                        trust: dispatch_trust,
                    },
                );
                next.foreground = next.foreground.saturating_add(1);
                let run = next.runs;
                if let Some(loaded) = next.loaded.get_mut(capability) {
                    loaded.last_used_run = run;
                }
                // Decided here rather than at dispatch, so a held call and
                // a replayed one are judged by the same response.
                if let Some(via) = not_loaded(&next, *capability) {
                    effects.push(Effect::Decline {
                        effect: effect.clone(),
                        capability: *capability,
                        block: *block,
                        why: Declined::NotLoaded {
                            tool: *capability,
                            via,
                        },
                    });
                } else {
                    let cap = next
                        .registry
                        .get(*capability)
                        .and_then(|d| d.max_per_response);
                    let over = cap.filter(|max| {
                        let used = next.calls_this_response.entry(*capability).or_insert(0);
                        if *used >= *max {
                            return true;
                        }
                        *used += 1;
                        false
                    });
                    if let Some(max) = over {
                        effects.push(Effect::Decline {
                            effect: effect.clone(),
                            capability: *capability,
                            block: *block,
                            why: Declined::PerResponseLimit { max },
                        });
                    } else {
                        effects.push(dispatch(
                            &next,
                            effect.clone(),
                            *capability,
                            args.clone(),
                            *block,
                            true,
                            pc_label.trust,
                        ));
                    }
                }
            }
        }
        EventBody::CapabilityResult {
            effect,
            capability,
            outcome,
            classification,
            trust,
            subtree,
            loads,
            refused,
            ..
        } => {
            let dispatch_trust = next
                .calls
                .remove(&effect_key(effect))
                .map_or(next.flow.trust, |call| call.trust);
            if !*refused
                && dispatch_trust == Trust::Untrusted
                && next.registry.get(*capability).is_some_and(|d| d.mutating)
            {
                next.mutated_while_untrusted = true;
            }
            next.flow = next.flow.join(FlowLabel::new(*classification, *trust));
            next.open_effects.remove(&effect_key(effect));
            next.results.insert(effect_key(effect), *outcome);
            next.foreground = next.foreground.saturating_sub(1);
            next.mutating_in_flight = false;
            next.counters.add_self_tool();
            // A sub agent's spend is this session's subtree, never its own
            // work. Folded here rather than added by the executor so the
            // totals are reproducible from the journal alone.
            if let Some(child) = subtree {
                next.counters.add_subtree(*child);
            }
            fold_loads(&mut next, loads);
            if next.cap_calls_left > 0 {
                next.cap_calls_left -= 1;
            }
            // A question ends the turn until the user answers. Calling
            // `maybe_boundary` here could let the model select an option
            // while the user was still looking at the question.
            //
            // Read from the declaration, not the name: any capability a root
            // declares `AsksUser` parks the turn the same way.
            if next.behavior_of(*capability) == Behavior::AsksUser && *outcome == Outcome::Ok {
                next.question_pending = true;
            }
            if next.question_pending
                && next.foreground == 0
                && next.phase == Phase::Running
                && !next.revoked
            {
                terminal(
                    &mut next,
                    &mut effects,
                    Terminal::Suspended {
                        cause: SuspendCause::Question,
                        next: Actor::Owner,
                    },
                );
            } else if !park_on_gates(&mut next, &mut effects) {
                maybe_boundary(&mut next, &mut effects);
            }
        }
        EventBody::BackgroundResult {
            effect,
            capability,
            outcome,
            classification,
            trust,
            subtree,
            ..
        } => {
            let dispatch_trust = next
                .calls
                .remove(&effect_key(effect))
                .map_or(next.flow.trust, |call| call.trust);
            if dispatch_trust == Trust::Untrusted
                && next.registry.get(*capability).is_some_and(|d| d.mutating)
            {
                next.mutated_while_untrusted = true;
            }
            next.flow = next.flow.join(FlowLabel::new(*classification, *trust));
            // A call that has reported is no longer outstanding, whichever
            // door its result came through. Left in, a finished background
            // call sat in `open_effects` for the rest of the session, and the
            // `all(Delegate)` test in `ToolBackgrounded` above reads that map
            // to decide whether the only work left is sub agents — so one
            // earlier backgrounded suite was enough to reopen the turn and
            // make the re-delegation loop reachable again.
            next.open_effects.remove(&effect_key(effect));
            next.results.insert(effect_key(effect), *outcome);
            if let Some(child) = subtree {
                next.counters.add_subtree(*child);
            }
            next.counters.add_self_tool();
            // A late result needs a turn to be announced in. Backgrounding
            // ends the turn, so the result of the backgrounded thing arrives
            // with no run in progress and therefore no boundary to be
            // injected at — folding it recorded it and asked nobody about it,
            // and a user who backgrounded a sub agent saw `Ok` and silence.
            //
            // `Idle` only. A `Draining` session is one whose outstanding
            // effects are still journaling their results after it was
            // stopped, and opening a turn there would restart what the user
            // cancelled.
            //
            // Not while a question is unanswered. `ask_user` beside a
            // backgrounded delegate parks on the question; the delegate's
            // report then lands here, idle, and `start_run` would clear
            // `question_pending` and hand the model a turn in which it can
            // pick for the person. The report is in the journal. The turn
            // their answer opens is the one that carries it.
            //
            // Nor past an open gate: the turn is parked on the principal, and
            // the answer reopens it.
            next.backgrounded.remove(&effect_key(effect));
            if next.phase == Phase::Idle && !next.question_pending && next.gates.is_empty() {
                start_run(&mut next, &mut effects);
            } else {
                maybe_boundary(&mut next, &mut effects);
            }
        }
        EventBody::ModelTextBlock { .. } => {}
        EventBody::ModelInterrupted { .. } => {
            next.phase = Phase::Draining;
        }
        EventBody::BudgetReserved {
            child_hint,
            allowance,
        } => {
            next.reservations.insert(child_hint.raw(), *allowance);
        }
        EventBody::Budget {
            budget_kind,
            remaining,
        } => {
            if *budget_kind == BudgetKind::ModelCalls {
                next.model_calls_left = *remaining;
                // The remedy for `pending_steer_age`. A release declined for
                // want of budget is the one decline that a later event can
                // honestly reverse, and an operator topping the budget up is
                // that event. Guarded by `parked`, because an approval hold
                // is not a budget problem and more budget is not consent.
                if next.phase == Phase::Idle && !parked(&next) {
                    release_pending(&mut next, &mut effects);
                }
            }
        }
        EventBody::QualitySignal(signal) => {
            if signal.signal_kind == SignalKind::Probabilistic {
                next.signals.push(signal.clone());
            } else {
                next.signals.push(signal.clone());
                next.pending_hard_validator = false;
                if !signal.passed && signal.axis == QualityAxis::Correctness {
                    terminal(
                        &mut next,
                        &mut effects,
                        Terminal::Suspended {
                            cause: SuspendCause::Validation,
                            next: Actor::Owner,
                        },
                    );
                }
            }
            effects.push(Effect::ProjectQuality {
                snapshot: project_quality(&next),
            });
        }
        EventBody::Checkpoint {
            at_seq,
            state_digest,
        } => {
            let fold = state.digest();
            if fold != *state_digest {
                // mismatch: caller must fold from journal; reducer stays on current state
                let _ = at_seq;
            }
        }
        EventBody::DeliveryAck { .. } => {
            next.delivery_pending = false;
        }
        EventBody::ApprovalRequired {
            gate_id,
            effect,
            mode,
            offers,
            ..
        } => {
            if let Some(call) = next.calls.get(&effect_key(effect)).cloned() {
                let auto = match offers {
                    Some(offers) => next.covering(call.capability, offers).is_some(),
                    None => {
                        *mode == Approval::AskOrAuto && next.auto_approve.contains(&call.capability)
                    }
                };
                next.gates.insert(
                    gate_id.raw(),
                    OpenGate {
                        call,
                        mode: *mode,
                        auto,
                    },
                );
                park_on_gates(&mut next, &mut effects);
            }
        }
        EventBody::ToolBackgrounded { effect, .. } => {
            next.backgrounded.insert(effect_key(effect));
            next.foreground = next.foreground.saturating_sub(1);
            // Backgrounding really does end the turn now. It used to fall
            // through to `maybe_boundary`, which sees `foreground == 0` in
            // `Running` and starts another run — handing the model a fresh
            // turn in which nothing has happened, its own call is invisible
            // (`ToolCall` is not in the transcript), and the only evidence is
            // a system line naming capabilities. A real session read that as
            // "the delegation did not take" and re-delegated on every turn
            // until `max_delegations` refused the fifth.
            //
            // Sub agents only. Backgrounding a *tool* is the feature working
            // as designed — a slow suite the model should stop waiting on and
            // work around — and that turn must still open. A sub agent is not
            // a side errand: it is the work, and the model has nothing to add
            // until it reports.
            //
            // `open_effects` keeps an entry until its result lands, through
            // either door, so at `foreground == 0` a non-empty map is exactly
            // the set of calls that were backgrounded and have not reported. The
            // report wakes the session through the `Idle` branch of
            // `BackgroundResult` below, which already existed for this.
            //
            // Only from here, not from `maybe_boundary` in general: a
            // foreground result landing while a sub agent runs is news the
            // model has not seen, and parking on it would strand it.
            // An outstanding question outranks both, and for the same reason
            // it parks at all: backgrounding the sibling of an `ask_user`
            // empties the foreground just as its result would, and the turn
            // this opened is one the model would spend answering itself.
            if next.question_pending
                && next.phase == Phase::Running
                && next.foreground == 0
                && !next.revoked
            {
                terminal(
                    &mut next,
                    &mut effects,
                    Terminal::Suspended {
                        cause: SuspendCause::Question,
                        next: Actor::Owner,
                    },
                );
            } else if next.phase == Phase::Running
                && next.foreground == 0
                && !next.revoked
                && !next.open_effects.is_empty()
                && next
                    .open_effects
                    .values()
                    .all(|c| next.behavior_of(*c) == Behavior::Delegates)
            {
                terminal(
                    &mut next,
                    &mut effects,
                    Terminal::Suspended {
                        cause: SuspendCause::Background,
                        next: Actor::Owner,
                    },
                );
            } else if !park_on_gates(&mut next, &mut effects) {
                maybe_boundary(&mut next, &mut effects);
            }
        }
        EventBody::Terminal {
            disposition,
            counters,
        } => {
            next.last_terminal = Some(disposition.clone());
            next.counters = *counters;
            next.phase = Phase::Idle;
            next.drain_cause = None;
            next.delivery_pending = true;
            effects.push(Effect::CreateDeliveryObligation { at_seq: event.seq });
            // Only a run that finished. `Suspended` and `Abandoned` are
            // parked deliberately — for an approval, a budget, a failed
            // validator, a revocation — and restarting one here would
            // override the decision that stopped it.
            if matches!(disposition, Terminal::Achieved) {
                release_pending(&mut next, &mut effects);
            }
        }
        EventBody::Artifact { artifact_id, .. } => {
            // Both pointers, because a new build is also the build the tree
            // should be at. Only a revert separates them.
            next.newest_artifact = Some(*artifact_id);
            next.current_artifact = Some(*artifact_id);
        }
        EventBody::ToolsUnloaded {
            tools,
            decision_seq,
        } => {
            for tool in tools {
                // Decisions normally fold at run opening. A restart can also
                // decide an unload during resume, with no opening event to
                // replay. Apply its record only to a load that predates it;
                // a recovered audit must never remove a later reload.
                let applies = decision_seq.is_none_or(|decision| {
                    next.loaded_at
                        .get(tool)
                        .is_some_and(|loaded| *loaded <= decision)
                });
                if applies {
                    next.loaded.remove(tool);
                    next.loaded_at.remove(tool);
                }
            }
        }
        EventBody::TaskBoundary { .. } => {
            if next.phase == Phase::Idle
                && next.open_effects.is_empty()
                && next.calls.is_empty()
                && next.gates.is_empty()
                && !next.mutated_while_untrusted
            {
                next.flow = FlowLabel::operational_trusted();
            }
        }
        EventBody::KnowledgeRecalled { recalled, .. } => {
            for entry in &recalled.entries {
                next.flow = next.flow.join(entry.flow());
            }
        }
        EventBody::Compaction { .. }
        | EventBody::ContextStatus { .. }
        | EventBody::MessagesWithdrawn { .. }
        | EventBody::TimerFired { .. } => {}
    }
    next.quality_through = event.seq;
    (next, effects)
}

/// Whether the session is between runs with nothing left over: no run open,
/// no call in flight or backgrounded, no gate open, and no message owed.
///
/// These are the points a fork may cut a history at. Anywhere else the child
/// would inherit a call whose answer lands only in the parent, or a message
/// the parent was about to answer.
#[must_use]
pub fn at_rest(state: &State) -> bool {
    state.phase == Phase::Idle
        && state.foreground == 0
        && state.open_effects.is_empty()
        && state.calls.is_empty()
        && state.gates.is_empty()
        && state.pending_inject.is_empty()
        && state.pending_gated.is_empty()
}

fn dispatch_model_call(state: &mut State, effects: &mut Vec<Effect>) {
    state.question_pending = false;
    state.phase = Phase::Running;
    state.drain_cause = None;
    state.model_calls_left = state.model_calls_left.saturating_sub(1);
    state.counters.add_self_model();
    state.exposed = true;
    state.calls_this_response.clear();
    let snap = project_quality(state);
    effects.push(Effect::HydrateRefs { at_seq: state.seq });
    effects.push(Effect::CallModel {
        snapshot: snap,
        at_seq: state.seq,
    });
}

fn start_run(state: &mut State, effects: &mut Vec<Effect>) {
    if state.model_calls_left == 0 {
        terminal(
            state,
            effects,
            Terminal::Suspended {
                cause: SuspendCause::Budget,
                next: Actor::Owner,
            },
        );
        return;
    }
    state.runs = state.runs.saturating_add(1);
    let unload = to_unload(state);
    if !unload.is_empty() {
        let mut last_used = BTreeMap::new();
        for tool in &unload {
            if let Some(loaded) = state.loaded.get(tool) {
                last_used.insert(*tool, loaded.last_used_run);
            }
            state.loaded.remove(tool);
            state.loaded_at.remove(tool);
        }
        effects.push(Effect::UnloadTools {
            tools: unload,
            decision_seq: state.seq,
            last_used,
        });
    }
    // Every message journaled so far is about to be in a prompt: the
    // transcript is built from the journal, not from what a caller
    // remembered to pass. So starting a run is what settles the debt, and
    // it settles all of it at once — which is why steering costs no extra
    // model call.
    state.pending_inject.clear();
    state.pending_gated.clear();
    dispatch_model_call(state, effects);
}

/// Put a result's deferred tools into the model's view.
///
/// Ids that are not deferred are ignored, so a driver that names a core or
/// unknown tool cannot make it look loaded. A tool already loaded keeps its
/// `loaded_run`: asking for it again is a use, not a new load.
fn fold_loads(state: &mut State, loads: &[CapabilityId]) {
    let Some(policy) = state.tool_search.clone() else {
        return;
    };
    let run = state.runs;
    for tool in loads.iter().filter(|tool| policy.is_deferred(**tool)) {
        state.loaded_at.insert(*tool, state.seq);
        state
            .loaded
            .entry(*tool)
            .and_modify(|loaded| loaded.last_used_run = run)
            .or_insert(Loaded {
                loaded_run: run,
                last_used_run: run,
            });
    }
}

/// The deferred tools to drop as a run opens, in id order.
///
/// Nothing while no more than `loaded_limit` are loaded. Above it, tools
/// unused for at least `idle_runs` runs, the longest idle first (ties by id),
/// until the set is back at the limit. With nothing idle long enough the
/// set stays over the limit.
#[must_use]
pub fn to_unload(state: &State) -> Vec<CapabilityId> {
    let Some(policy) = state.tool_search.as_deref() else {
        return Vec::new();
    };
    let limit = usize::try_from(policy.loaded_limit).unwrap_or(usize::MAX);
    if state.loaded.len() <= limit {
        return Vec::new();
    }
    let mut idle: Vec<(u32, CapabilityId)> = state
        .loaded
        .iter()
        .filter(|(_, loaded)| loaded.last_used_run.saturating_add(policy.idle_runs) <= state.runs)
        .map(|(tool, loaded)| (loaded.last_used_run, *tool))
        .collect();
    idle.sort();
    let mut out: Vec<CapabilityId> = idle
        .into_iter()
        .take(state.loaded.len() - limit)
        .map(|(_, tool)| tool)
        .collect();
    out.sort();
    out
}

/// What would load `tool`, when it is deferred and not loaded.
fn not_loaded(state: &State, tool: CapabilityId) -> Option<Reveal> {
    let policy = state.tool_search.as_deref()?;
    let (name, group) = policy.group_of(tool)?;
    if state.loaded.contains_key(&tool) {
        return None;
    }
    Some(if group.search {
        Reveal::Search {
            group: name.to_string(),
        }
    } else {
        Reveal::Skills {
            skills: policy
                .skills_loading(tool)
                .into_iter()
                .map(str::to_string)
                .collect(),
        }
    })
}

/// Continue the current run at a tool boundary without settling messages that
/// were queued while a gate was still open.
fn continue_run_at_boundary(state: &mut State, effects: &mut Vec<Effect>) {
    if state.model_calls_left == 0 {
        terminal(
            state,
            effects,
            Terminal::Suspended {
                cause: SuspendCause::Budget,
                next: Actor::Owner,
            },
        );
        return;
    }
    state.pending_inject.clear();
    dispatch_model_call(state, effects);
}

/// Open a run for whatever is still owed, if one can be opened.
///
/// Declining is not the same as forgetting. When the budget is spent or a
/// hard quality gate is failing, `start_run` would turn straight around and
/// suspend — which would clear the debt while answering nothing, and
/// recurse, since suspending lands back here. So the list stays as it is
/// and `runtime::project_invariants` reports it as `pending_steer_age`.
fn release_pending(state: &mut State, effects: &mut Vec<Effect>) {
    if state.pending_inject.is_empty() && state.pending_gated.is_empty() {
        return;
    }
    if state.model_calls_left == 0 || hard_gate(state) {
        return;
    }
    start_run(state, effects);
}

/// What a session must do before serving, having replayed its journal.
///
/// Every other release happens inside a fold, because every other release is
/// caused by an event. A restart is caused by nothing, and the fold's own
/// decisions do not survive one: the driver replays the journal and drops the
/// effects, so anything decided but not yet performed is gone.
///
/// Two shapes are repaired here. A debt standing against an idle session is
/// released — rare, because every arm that reaches `Idle` releases or parks
/// on purpose, and kept because it is two lines. A `Running` session with
/// nothing in flight is a model call that was decided and never dispatched:
/// [`start_run`] clears the queue while only pushing [`Effect::CallModel`],
/// so after a crash there is no debt left to say why the session is running.
///
/// The call is repeated without re-charging the budget or the counters. The
/// fold spent them when it committed to the call, and replay has restored
/// exactly that one charge; `start_run` here would bill a second time for a
/// model call that has still only happened once.
///
/// Parked sessions are left alone. `last_terminal` is what separates an idle
/// session that finished from one suspended for an approval or abandoned by
/// a revocation, and a restart is not a decision to override either. A
/// `Running` session's `last_terminal` belongs to an earlier run, such as the
/// suspend an approval answered, so it does not park one.
///
/// Not repaired: `foreground` calls whose tasks died with the process. The
/// fold cannot tell them from calls still running, and the journal can — that
/// is a different task, and the driver's `settle` is guarded so this one
/// cannot mistake them for a boundary.
#[must_use]
pub fn resume(state: &State) -> (State, Vec<Effect>) {
    let mut next = state.clone();
    let mut effects = Vec::new();
    if next.revoked || next.foreground != 0 {
        return (next, effects);
    }
    match next.phase {
        Phase::Idle if parked(&next) => {}
        Phase::Idle => release_pending(&mut next, &mut effects),
        Phase::Running => {
            if !hard_gate(&next) {
                let snapshot = project_quality(&next);
                effects.push(Effect::HydrateRefs { at_seq: next.seq });
                effects.push(Effect::CallModel {
                    snapshot,
                    at_seq: next.seq,
                });
            }
        }
        // The drain joined everything and the terminal never got written.
        // The driver writes terminals; its `settle` finds this one.
        Phase::Draining => {}
    }
    (next, effects)
}

/// Whether an idle session stopped on purpose.
///
/// Only meaningful while `phase == Idle`: `last_terminal` is the *previous*
/// run's disposition, so a session that suspended, was asked something else,
/// and is now running again still reports the old suspend. Read it at the
/// two places that ask "may this session start work nobody just asked for" —
/// a budget top-up and a resume — and nowhere else.
fn parked(state: &State) -> bool {
    state.revoked
        || matches!(
            state.last_terminal,
            Some(Terminal::Suspended { .. } | Terminal::Abandoned { .. })
        )
}

/// Suspend the turn when every call it still waits on is held for the
/// principal. Returns whether it suspended.
fn park_on_gates(state: &mut State, effects: &mut Vec<Effect>) -> bool {
    let awaiting = state.awaiting();
    if awaiting == 0
        || state.phase != Phase::Running
        || state.revoked
        || usize::try_from(state.foreground).ok() != Some(awaiting)
    {
        return false;
    }
    terminal(
        state,
        effects,
        Terminal::Suspended {
            cause: SuspendCause::Approval,
            next: Actor::Owner,
        },
    );
    true
}

/// Answer every open gate as withdrawn: the principal moved on.
fn withdraw_gates(state: &mut State, effects: &mut Vec<Effect>) {
    for gate in std::mem::take(&mut state.gates).into_values() {
        effects.push(Effect::Decline {
            effect: gate.call.effect,
            capability: gate.call.capability,
            block: gate.call.block,
            why: Declined::Withdrawn,
        });
    }
}

fn maybe_boundary(state: &mut State, effects: &mut Vec<Effect>) {
    if state.foreground != 0 {
        return;
    }
    if state.phase == Phase::Draining {
        // The drain has joined everything it was waiting on.
        release_pending(state, effects);
        if state.phase == Phase::Draining
            && (!state.pending_inject.is_empty() || !state.pending_gated.is_empty())
        {
            // Redirected, and the release was declined — no budget, or a
            // hard gate. Staying here would park the session in a phase
            // nothing leaves, and would hand `settle` a drain it reads as a
            // cancellation. End the run honestly instead; the message stays
            // owed, and `pending_steer_age` is what notices.
            let cause = if state.model_calls_left == 0 {
                SuspendCause::Budget
            } else {
                SuspendCause::Validation
            };
            terminal(
                state,
                effects,
                Terminal::Suspended {
                    cause,
                    next: Actor::Owner,
                },
            );
        }
        // A cancel-drain stays in `Draining`: the reducer does not write
        // terminals, it folds them, so the driver appends the `Abandoned`
        // row and that fold is what reaches `Idle`.
        return;
    }
    if state.phase != Phase::Running {
        return;
    }
    if state.revoked {
        terminal(
            state,
            effects,
            Terminal::Abandoned {
                cause: AbandonCause::Cancelled,
            },
        );
        return;
    }
    if state.pending_hard_validator {
        let snap = project_quality(state);
        if snap.latency == AxisStatus::Stale {
            terminal(
                state,
                effects,
                Terminal::Suspended {
                    cause: SuspendCause::Validation,
                    next: Actor::Owner,
                },
            );
            return;
        }
    }
    if state.model_calls_left == 0 {
        terminal(
            state,
            effects,
            Terminal::Suspended {
                cause: SuspendCause::Budget,
                next: Actor::Owner,
            },
        );
        return;
    }
    if hard_gate(state) {
        return;
    }
    continue_run_at_boundary(state, effects);
}

fn hard_gate(state: &State) -> bool {
    let snap = project_quality(state);
    snap.hard_fail()
}

fn terminal(state: &mut State, effects: &mut Vec<Effect>, disposition: Terminal) {
    state.phase = Phase::Idle;
    state.drain_cause = None;
    state.last_terminal = Some(disposition.clone());
    effects.push(Effect::EmitTerminal { disposition });
}

/// The effect id the reducer would assign to a call made now.
///
/// Used for a principal's `invoke`, which arrives without one. A model's
/// `tool_call` carries the id assigned when the block was emitted, so that the
/// call and its result correlate; that id is used as given.
fn next_effect(state: &State, block: u32) -> EffectId {
    EffectId::new(
        state.key.session,
        state.epoch,
        state.seq.next(),
        EffectPath::root(block),
    )
}

/// Build the dispatch for one call, whoever asked for it.
///
/// This is the only place a top-level [`DispatchRequest`] is constructed. The
/// fields a caller must not get to choose — who initiated the call, and the
/// labels it carries — are derived here from folded state rather than accepted
/// as arguments, which is what makes it safe for an adapter to use.
///
/// `claimed_trust` is the producer's own account of the call site. It is joined
/// rather than read, so a producer can tighten the label and never launder it.
fn dispatch(
    state: &State,
    effect: EffectId,
    capability: CapabilityId,
    args: serde_json::Value,
    block: BlockIndex,
    model: bool,
    claimed_trust: Trust,
) -> Effect {
    let trust = state.flow.trust.join(claimed_trust);
    Effect::Dispatch {
        request: DispatchRequest {
            effect,
            capability,
            args,
            initiator_is_model: model,
            // The reducer never composes inside `run_code`. `run_restricted`
            // builds the nested requests, because only it can see the subtree.
            nested: false,
            // Implicit flow, trust only. Everything this session has read is in
            // the model's context, so it is part of the control context of
            // anything decided afterwards, and the same holds for the argument
            // values composed out of that context. Neither is a carve-out for a
            // principal-initiated dispatch: the human may be reading the same
            // untrusted text.
            //
            // The class stays operational deliberately. The ceiling check is an
            // explicit-flow rule — a sensitive value *passed to* a lower-ceiling
            // capability is refused — and carrying the session class here would
            // silently widen it to "no operational capability may be called
            // after reading anything sensitive", which refuses `explain_line`
            // once `get_return_summary` has run.
            //
            // A tainted session refuses model-initiated mutations outright.
            // Nothing recoverable from the arguments clears that — only a
            // principal's invoke does, since only that changes who chose the
            // call. See `authorize_dispatch`.
            pc_label: FlowLabel::new(Class::Operational, trust),
            arg_label: FlowLabel::new(Class::Operational, trust),
            classification_ceiling: Class::Sensitive,
            // From the declaration. This used to be a hand-written list of
            // ids that had drifted from the packs — `authorize_dispatch`
            // stopped trusting it for exactly that reason and reads the
            // registry itself. The request's copy is a hint for the executor,
            // and now the same hint the registry would give.
            mutating: state.registry.get(capability).is_some_and(|d| d.mutating),
            block,
        },
    }
}

fn refusal(state: &State, capability: CapabilityId, why: &str) -> Effect {
    let seq = state.seq.next();
    Effect::Dispatch {
        request: DispatchRequest {
            effect: EffectId::new(state.key.session, state.epoch, seq, EffectPath::root(0)),
            capability,
            args: serde_json::json!({ "refused": why }),
            initiator_is_model: false,
            nested: false,
            pc_label: FlowLabel::operational_trusted(),
            arg_label: FlowLabel::operational_trusted(),
            classification_ceiling: Class::Operational,
            mutating: false,
            block: BlockIndex::from_raw(0),
        },
    }
}

/// Every segment, not only the depth: a script's children share their
/// parent's seq and epoch and differ only in the last segment.
pub(crate) fn effect_key(id: &EffectId) -> String {
    let path: Vec<String> = id.path.segments().iter().map(u32::to_string).collect();
    format!("{}:{}:{}", id.seq.raw(), id.epoch.raw(), path.join("."))
}

/// Collapse folded quality signals into the snapshot shown to model and user.
///
/// Pure and replay-equal: every model call over a given journal prefix sees the
/// identical snapshot. Signals that apply beyond `quality_through` are ignored,
/// so the projection never reports ahead of the fold.
///
/// Probabilistic signals — an LLM judge, for instance — report as
/// [`AxisStatus::Soft`] and can never satisfy a hard gate. Only deterministic
/// validators can pass or fail an axis outright.
pub fn project_quality(state: &State) -> QualitySnapshot {
    let mut snap = QualitySnapshot::empty(state.quality_through);
    let mut newest: Option<u64> = None;
    for signal in &state.signals {
        if signal.applies_through.raw() > state.quality_through.raw() {
            continue;
        }
        newest = Some(newest.map_or(signal.applies_through.raw(), |n| {
            n.max(signal.applies_through.raw())
        }));
        let status = if signal.signal_kind == SignalKind::Probabilistic {
            AxisStatus::Soft
        } else if signal.passed {
            AxisStatus::Pass
        } else {
            AxisStatus::Fail
        };
        match signal.axis {
            QualityAxis::Correctness => snap.correctness = status,
            QualityAxis::Safety => snap.safety = status,
            QualityAxis::Progress => snap.progress = status,
            QualityAxis::Budget => snap.budget = status,
            QualityAxis::Latency => snap.latency = status,
            QualityAxis::UserCorrection => snap.user_correction = status,
        }
    }
    snap.newest_signal = newest.map(Seq::from_raw);
    snap.pending_hard = state.pending_hard_validator;
    if state.pending_hard_validator {
        snap.latency = AxisStatus::Stale;
        if snap.correctness == AxisStatus::Unknown {
            snap.correctness = AxisStatus::Stale;
        }
    }
    snap
}

/// Check a folded state against a digest recorded in a journaled checkpoint.
///
/// Returns `false` when they disagree, which means the checkpoint cannot be
/// trusted as a shortcut. The caller should fold the journal from zero and
/// raise an alarm rather than continuing from the checkpoint.
pub fn verify_checkpoint(folded: &State, recorded: crate::types::ContentDigest) -> bool {
    folded.digest() == recorded
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests;
