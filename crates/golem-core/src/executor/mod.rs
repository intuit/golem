//! Carries out the effects the reducer decides on.
//!
//! `golem-reducer` is pure: it returns a list of [`DispatchRequest`]s and other
//! effects but performs none of them. This crate is the other half — the layer
//! that actually calls capabilities, hydrates payloads, and appends results
//! back to the journal. It is deliberately the only place in the loop where
//! things happen to the outside world.
//!
//! # What it gives you
//!
//! - [`DrainSet`] — run effects concurrently and collect every result, even
//!   when one panics.
//! - [`dispatch_direct`] — authorize a single capability call and execute it.
//! - [`run_restricted`] — execute a small program of several capability calls
//!   within one model turn.
//! - [`hydrate_many`] — resolve payload references under explicit bounds.
//! - [`journal_append`] — append under a fence, mapping errors to [`ExecError`].
//!
//! # The drain is join-driven, and that is load-bearing
//!
//! When a run is cancelled, effects already dispatched cannot be un-sent — an
//! HTTP mutation is gone the moment it leaves. So cancellation waits for them
//! and journals what happened, rather than dropping them.
//!
//! [`DrainSet::drain`] joins each task rather than waiting on a completion
//! channel. The difference matters: a panicking task never sends on a channel,
//! so a receive-driven drain would hang forever. Joining always returns, and a
//! panic becomes an ordinary [`Outcome::Failed`] result:
//!
//! ```
//! use golem_core::executor::DrainSet;
//! use golem_core::types::*;
//!
//! let effect = EffectId::new(
//!     SessionId::from_raw(1),
//!     EpochId::INITIAL,
//!     Seq::from_raw(1),
//!     EffectPath::root(0),
//! );
//!
//! let mut set = DrainSet::new();
//! set.spawn(effect, || panic!("the tool blew up"));
//!
//! let (results, _complete) = set.drain(|| { /* renew the lease */ });
//!
//! // The panic is a result, not a hang and not a lost effect.
//! assert_eq!(results.len(), 1);
//! assert_eq!(results[0].outcome, Outcome::Failed);
//! ```
//!
//! The closure passed to [`DrainSet::drain`] is called between joins so the
//! session lease keeps being renewed. A drain that takes longer than the lease
//! TTL must not lose the session it is draining.
//!
//! [`DrainComplete`] is returned only by a finished drain and cannot be
//! constructed elsewhere, so any step that must happen after draining can
//! demand one as evidence rather than trusting call order.
//!
//! # Not the session loop
//!
//! These are the pieces a session actor uses, not the actor itself. Nothing
//! here owns a session, holds a lease, or drives a turn — see `golem-runtime`.
//!

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::Duration;

use crate::capabilities::{CapabilityPort, Registry};
use crate::journal::{JournalError, JournalPort};
use crate::policies::Policy;
use crate::types::*;
use thiserror::Error;

mod script;
pub use script::{
    NoScript, ScriptAbort, ScriptHost, ScriptPort, ScriptRun, DEFAULT_MAX_CALLS, MAX_OUTPUT,
};

/// Why an executor operation could not be completed.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum ExecError {
    /// The journal refused the append. A stale fence reports as `"stale"`,
    /// meaning this holder no longer owns the session and should stop.
    #[error("journal: {0}")]
    Journal(String),
    /// A bounded channel was saturated. The effect fails rather than the queue
    /// growing without limit.
    #[error("overloaded")]
    Overloaded,
    /// Payload hydration exceeded its deadline. Callers get tombstones rather
    /// than a hang.
    #[error("hydrate timeout")]
    HydrateTimeout,
}

/// Evidence that a drain ran to completion.
///
/// Constructible only by [`DrainSet::drain`], so a function that must not run
/// until every in-flight effect has settled can require one as an argument
/// instead of documenting the ordering and hoping.
pub struct DrainComplete {
    _priv: (),
}

impl DrainComplete {
    fn new() -> Self {
        Self { _priv: () }
    }
}

/// One in-flight effect: the thread running it and the id it answers.
pub struct EffectTask {
    handle: JoinHandle<CapabilityResult>,
    effect: EffectId,
}

/// A group of concurrently running effects that will all be accounted for.
///
/// Effects are detached rather than held in a structure that aborts them on
/// drop: an already-dispatched capability must be allowed to finish and record
/// its result, because its side effects have already left the process.
pub struct DrainSet {
    tasks: Vec<EffectTask>,
}

impl DrainSet {
    /// An empty set.
    pub fn new() -> Self {
        Self { tasks: Vec::new() }
    }

    /// Start an effect, tagged with the id its result will be attributed to.
    ///
    /// A panic inside `f` is caught and converted into an [`Outcome::Failed`]
    /// result with an operational payload, so one bad capability cannot take
    /// down the session or strand the drain.
    pub fn spawn<F>(&mut self, effect: EffectId, f: F)
    where
        F: FnOnce() -> CapabilityResult + Send + 'static,
    {
        let handle = thread::spawn(move || match catch_unwind(AssertUnwindSafe(f)) {
            Ok(r) => r,
            Err(_) => CapabilityResult {
                effect: EffectId::new(
                    SessionId::from_raw(0),
                    EpochId::INITIAL,
                    Seq::ZERO,
                    EffectPath::root(0),
                ),
                capability: CapabilityId::Closure,
                outcome: Outcome::Failed,
                payload: Payload::inline_text("panic", Class::Operational),
                classification: Class::Operational,
                trust: Trust::Trusted,
                subtree: None,
                block: BlockIndex::from_raw(0),
            },
        });
        self.tasks.push(EffectTask { handle, effect });
    }

    /// Wait for every effect and return one result each.
    ///
    /// Joins rather than waiting on a channel, so a panicking task cannot hang
    /// the drain. `heartbeat` is invoked before each join and should renew the
    /// session lease — a drain longer than the lease TTL must not lose the
    /// session underneath it.
    ///
    /// Always yields exactly one result per spawned effect, so every
    /// outstanding `tool_use` can be answered.
    pub fn drain<H: FnMut()>(mut self, mut heartbeat: H) -> (Vec<CapabilityResult>, DrainComplete) {
        let mut out = Vec::new();
        for task in self.tasks.drain(..) {
            heartbeat();
            match task.handle.join() {
                Ok(mut r) => {
                    if r.effect.session.raw() == 0 {
                        r.effect = task.effect;
                    }
                    out.push(r);
                }
                Err(_) => out.push(CapabilityResult {
                    effect: task.effect,
                    capability: CapabilityId::Closure,
                    outcome: Outcome::Failed,
                    payload: Payload::inline_text("join_error", Class::Operational),
                    classification: Class::Operational,
                    trust: Trust::Trusted,
                    subtree: None,
                    block: BlockIndex::from_raw(0),
                }),
            }
        }
        (out, DrainComplete::new())
    }
}

impl Default for DrainSet {
    fn default() -> Self {
        Self::new()
    }
}

/// Limits applied when resolving payload references.
///
/// Hydration reaches storage, so it is bounded on every axis: a prompt must not
/// be able to stall a turn or grow without limit by referencing enough data.
pub struct HydrateBounds {
    /// Maximum number of references resolved. Extras are dropped.
    pub max_refs: usize,
    /// Maximum bytes per payload. Larger ones become tombstones.
    pub max_bytes: usize,
    /// Maximum concurrent fetches. Currently unenforced.
    pub max_concurrency: usize,
    /// Wall-clock limit for the batch. Currently unenforced.
    pub deadline: Duration,
}

impl Default for HydrateBounds {
    fn default() -> Self {
        Self {
            max_refs: 32,
            max_bytes: 64 * 1024,
            max_concurrency: 4,
            deadline: Duration::from_millis(200),
        }
    }
}

/// Resolve payload references into values, within `bounds`.
///
/// Never fails and never hangs. A reference that is missing, shredded, or over
/// the size limit resolves to a tombstone, so context assembly stays a pure
/// function of values it was handed. This is why hydration lives out here
/// rather than inside `golem-derive`.
pub fn hydrate_many<J: JournalPort>(
    journal: &J,
    refs: &[DataRef],
    bounds: &HydrateBounds,
) -> Vec<Payload> {
    refs.iter()
        .take(bounds.max_refs)
        .map(|r| {
            let p = journal.get_ref(r);
            match &p {
                Payload::Inline { bytes, .. } if bytes.len() > bounds.max_bytes => {
                    Payload::Tombstone {
                        digest: r.digest,
                        class: r.class,
                    }
                }
                _ => p,
            }
        })
        .collect()
}

/// Cancellation state shared with a running [`run_restricted`] program.
pub struct NestedRuntime {
    /// Set once the program should stop before its next call.
    pub stop: Arc<AtomicBool>,
    /// Whether a mutating call has already begun in this program.
    pub started_mutation: bool,
}

impl NestedRuntime {
    /// A runtime that has not been cancelled.
    pub fn new() -> Self {
        Self {
            stop: Arc::new(AtomicBool::new(false)),
            started_mutation: false,
        }
    }

    /// Ask the program to stop.
    ///
    /// Takes effect *before the next* nested call. A call already dispatched
    /// runs to completion and records its result — cancellation stops future
    /// work, it does not retract work in flight.
    pub fn cancel(&self) {
        self.stop.store(true, Ordering::SeqCst);
    }

    /// Whether the program should stop before its next call.
    pub fn should_stop(&self) -> bool {
        self.stop.load(Ordering::SeqCst)
    }
}

impl Default for NestedRuntime {
    fn default() -> Self {
        Self::new()
    }
}

/// Everything a composed program is authorized against.
///
/// Bundled rather than passed loose because all five are session facts that
/// travel together, and because a nested call must be judged by exactly what a
/// direct call would be judged by.
pub struct NestedContext<'a> {
    /// Capabilities this session may reach.
    pub registry: &'a Registry,
    /// Session policy carried into every authorization.
    pub policy: &'a Policy,
    /// Resolved authority the scope bind draws from.
    pub scope: &'a TrustedScope,
    /// Control label inherited from the dispatch that started the program.
    ///
    /// Joined with each call's own claim, so a program cannot launder the
    /// session's taint by omitting `pc_untrusted`.
    pub pc_label: FlowLabel,
    /// Whether authorization was revoked mid-session.
    pub revoked: bool,
    /// Capability calls one program may make before it is stopped.
    pub max_calls: u32,
}

/// Execute several capability calls as one composed step.
///
/// This backs `run_code`, letting the model accomplish in a single turn what
/// would otherwise take one model call per tool.
///
/// Two program shapes are accepted:
/// - JSON `{ "calls": [ { "capability", "args" } ] }` — a flat sequence
/// - Python source in a string or `{ "program": "..." }`, run by `script` in
///   a fresh sandbox; see [`ScriptPort`] for what it may and may not reach
///
/// There is no public `eval` capability and no ambient filesystem or network.
///
/// Each call is authorized independently through `registry`, and children get
/// hierarchical effect ids beneath `parent` so results stay attributable.
///
/// The rules that make this safe to hand a model:
///
/// - A call the model is not permitted to make is refused; if it was
///   **mutating**, the whole program aborts rather than continuing past it.
/// - A failed **read** is returned as an outcome the program continues past.
///   A failed **mutation** aborts, leaving prior mutations standing and
///   journaled.
/// - `eval` and `quality_signal` are refused outright, so a model cannot
///   grade itself or suppress a validator.
/// - Cancellation, revocation, and budget exhaustion all stop the program
///   before its next call.
///
/// Returns a single [`CapabilityResult`] for the whole program, carrying the
/// last outcome.
pub fn run_restricted(
    program: &serde_json::Value,
    script: &dyn ScriptPort,
    ctx: &NestedContext<'_>,
    parent: &EffectId,
    nested: &NestedRuntime,
    mut on_child: impl FnMut(DispatchRequest) -> CapabilityResult,
) -> CapabilityResult {
    let (registry, policy, revoked) = (ctx.registry, ctx.policy, ctx.revoked);
    if let Some(src) = program_source(program) {
        return script::run_script(script, src, ctx, parent, nested, &mut on_child);
    }
    let calls = program.get("calls").and_then(|v| v.as_array());
    let Some(calls) = calls else {
        return fail(parent, "invalid program");
    };
    let mut last = Outcome::Ok;
    let mut child_n = 0u32;
    for call in calls {
        if nested.should_stop() {
            break;
        }
        if child_n >= ctx.max_calls {
            return fail(parent, "max_capability_calls");
        }
        let Some(name) = call.get("capability").and_then(|v| v.as_str()) else {
            last = Outcome::Failed;
            break;
        };
        if name == "eval" || name == "quality_signal" {
            return fail(parent, "model cannot write quality or eval");
        }
        let Some(id) = registry.parse(name) else {
            last = Outcome::Failed;
            break;
        };
        let args = call
            .get("args")
            .cloned()
            .unwrap_or_else(|| serde_json::json!({}));
        // The model may declare a call untrusted; it may not declare one
        // trusted. Its claim is joined with the label inherited from the
        // parent dispatch, so the only direction it can move the label is
        // toward refusal.
        let claimed = call
            .get("pc_untrusted")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let pc_label = ctx.pc_label.join(if claimed {
            FlowLabel {
                class: Class::CustomerContent,
                trust: Trust::Untrusted,
            }
        } else {
            FlowLabel::operational_trusted()
        });
        let req = DispatchRequest {
            effect: EffectId {
                session: parent.session,
                epoch: parent.epoch,
                seq: parent.seq,
                path: parent.path.child(child_n),
            },
            capability: id,
            args,
            initiator_is_model: true,
            nested: true,
            pc_label,
            arg_label: pc_label,
            classification_ceiling: Class::Sensitive,
            mutating: registry.get(id).is_some_and(|d| d.mutating),
            block: BlockIndex::from_raw(child_n),
        };
        if !registry.allows_nested(&req, revoked, policy) {
            last = Outcome::Failed;
            if req.mutating {
                return fail_child(parent, &req.effect, "refused");
            }
            child_n += 1;
            continue;
        }
        if req.mutating {
            // At most one mutating capability in flight; already-started mutations drain.
        }
        let result = on_child(req);
        last = result.outcome;
        if result.outcome.is_error() && registry.get(id).is_some_and(|d| d.mutating) {
            return fail_child(parent, &result.effect, "mutation_aborted");
        }
        child_n += 1;
    }
    CapabilityResult {
        effect: parent.clone(),
        capability: CapabilityId::RunCode,
        outcome: last,
        payload: Payload::inline_text("run_code", Class::Operational),
        classification: Class::Operational,
        trust: Trust::Trusted,
        subtree: None,
        block: BlockIndex::from_raw(0),
    }
}

/// The source of a script program: a string, or `{ "program": "..." }`.
pub fn program_source(program: &serde_json::Value) -> Option<&str> {
    program
        .as_str()
        .or_else(|| program.get("program").and_then(|p| p.as_str()))
}

pub(crate) fn fail(parent: &EffectId, why: &str) -> CapabilityResult {
    CapabilityResult {
        effect: parent.clone(),
        capability: CapabilityId::RunCode,
        outcome: Outcome::Failed,
        payload: Payload::inline_text(why, Class::Operational),
        classification: Class::Operational,
        trust: Trust::Trusted,
        subtree: None,
        block: BlockIndex::from_raw(0),
    }
}

pub(crate) fn fail_child(parent: &EffectId, child: &EffectId, why: &str) -> CapabilityResult {
    let mut p = fail(parent, why);
    p.payload = Payload::inline_text(
        &format!("{why} @ {}", child.path.segments().len()),
        Class::Operational,
    );
    p
}

/// Authorize one capability call and execute it through `port`.
///
/// Authorization always happens first: a refused request still produces a
/// [`CapabilityResult`] with [`Outcome::Failed`], never an error and never a
/// silent no-op, so every `tool_use` gets exactly one answer.
///
/// The result comes back carrying the class and trust its *declaration* names,
/// stamped by the seam rather than reported by the adapter. Pass
/// [`crate::capabilities::MemoryPort`] when no pack is linked.
pub fn dispatch_direct(
    port: &dyn CapabilityPort,
    registry: &Registry,
    request: &DispatchRequest,
    scope: &TrustedScope,
    policy: &Policy,
    revoked: bool,
) -> CapabilityResult {
    match crate::capabilities::dispatch(port, registry, request, scope, revoked, policy) {
        Ok(r) => r,
        Err(_) => CapabilityResult {
            effect: request.effect.clone(),
            capability: request.capability,
            outcome: Outcome::Failed,
            payload: Payload::inline_text("refused", Class::Operational),
            classification: Class::Operational,
            trust: Trust::Trusted,
            subtree: None,
            block: request.block,
        },
    }
}

/// The result to record when a bounded effect channel is saturated.
///
/// Backpressure fails the effect instead of growing the queue, so an
/// overloaded session degrades into recorded failures rather than unbounded
/// memory.
pub fn channel_full_fail(effect: EffectId) -> CapabilityResult {
    CapabilityResult {
        effect,
        capability: CapabilityId::Closure,
        outcome: Outcome::Failed,
        payload: Payload::inline_text("channel_full", Class::Operational),
        classification: Class::Operational,
        trust: Trust::Trusted,
        subtree: None,
        block: BlockIndex::from_raw(0),
    }
}

/// Append a loop event under the session fence.
///
/// # Errors
///
/// [`ExecError::Journal`] on any refusal. A stale fence reports as `"stale"`,
/// which means another holder owns the session: stop, do not retry.
pub fn journal_append<J: JournalPort>(
    journal: &J,
    writer: &crate::journal::FencedWriter,
    event: JournalEvent,
) -> Result<Seq, ExecError> {
    journal.append(writer, event).map_err(|e| match e {
        JournalError::StaleFence => ExecError::Journal("stale".into()),
        other => ExecError::Journal(other.to_string()),
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
