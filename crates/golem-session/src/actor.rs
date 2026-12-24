//! The task that owns reducer state.
//!
//! Exactly one task touches [`State`], and it is this one. Tool calls become
//! spawned tasks that receive owned data and report back over a channel, so
//! they cannot reach state even by accident.
//!
//! # What is not guarded here
//!
//! State is exclusive, but the journal is not: it is behind its own lock and
//! shared by every session on the process. So "append, then fold" is two
//! atomic steps, not one. With a single actor per [`SessionKey`] that is
//! invisible. With two — two replicas, or a takeover — both would append and
//! neither would be refused, because [`JournalPort::append_input`] sets
//! `fence = None` unconditionally and the fenced path needs a
//! [`golem_core::journal::FencedWriter`], which is constructible only from a
//! lease acquisition this slice does not have. That is the ceiling, and it is
//! why nothing here claims to be safe across processes.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::sync::Arc;

use golem_core::capabilities::{stamp, CapabilityDecl};
use golem_core::journal::{JournalError, JournalPort};
use golem_core::model::{ModelError, ModelEvent, ModelPort, Retry, Turn, Watch};
use golem_core::policies::{Decision, Gate};
use golem_core::protocol::{ClientFrame, Envelope, ErrorCode, HeldGrant, ServerFrame};
use golem_core::reducer::{reduce, DrainCause, OpenCall, OpenGate, Phase, State};
use golem_core::types::*;
use golem_core::window;
use tokio::sync::mpsc;

use crate::device::{ConnectionId, DeviceCall, Links};
use crate::grants;
use crate::handle::{Command, Config, Harvesting, PromptSize, Snapshot, Waiting};
use crate::tools::{AsyncCall, CallControl, Grant, ToolFn};

/// Largest single attached image the session will journal: 3.75 MiB, the
/// most whose base64 fits Bedrock's 5 MiB per image. The limit is on the
/// encoded bytes — a 4.8 MB PNG came back "image exceeds 5 MB maximum:
/// 6405348 bytes > 5242880 bytes". Bytes ride inline on the row and are
/// replayed and resent on every model call, so the cap is enforced here,
/// not only in the composer.
pub const MAX_IMAGE_BYTES: usize = 5 * 1024 * 1024 / 4 * 3;
/// Most images one message may carry.
pub const MAX_IMAGES: usize = 4;
/// Most images one model call carries.
///
/// User messages are never evicted from the window, so without this every
/// screenshot of a long session would ride on every call until the request
/// was refused for size. Counted newest first, a whole message at a time:
/// one message at the per-message caps always fits, so the message being
/// answered always carries its own images.
const MAX_IMAGES_SENT: usize = 20;
/// Most image bytes one model call carries, counted as [`MAX_IMAGES_SENT`].
/// Base64 makes 20 MiB about 28 MB of request, under the 32 MB Anthropic's
/// API accepts.
const MAX_IMAGE_BYTES_SENT: usize = 20 * 1024 * 1024;
/// Largest [`ServerFrame::History`] page, serialized. A page of turns that
/// carried screenshots can outgrow the 64 MiB a WebSocket message may be, and
/// a frame over it closes the socket rather than failing the one request.
const MAX_HISTORY_PAGE_BYTES: usize = 48 * 1024 * 1024;

/// The default for [`Config::queue_deadline`].
///
/// Bounds the queue, not the gateway: a real completion may legitimately take
/// a minute, and this is not the budget for one. Long enough that a briefly
/// busy pool serves turns it would have served anyway, short enough that a
/// user hears something before they give up and reload.
pub const QUEUE_DEADLINE: std::time::Duration = std::time::Duration::from_secs(30);

/// The default for [`Config::replay_turns`].
///
/// Three because a client arriving cold needs enough to see what it is
/// looking at and not so much that a cold attach pays for a whole session.
/// Related to `golem_transport_ws::Config::ring`: a seeded window larger than
/// the ring is truncated for the *second* connection onward, which would
/// silently shorten history for a reconnect.
pub const REPLAY_TURNS: usize = 3;

/// The most turns one [`ClientFrame::History`] may ask for.
///
/// `turns` arrives from a client, and a client asking for four billion turns
/// would project the whole journal into one frame. Capped rather than refused
/// because a large number is a reasonable thing to mean "as much as you have".
pub const MAX_HISTORY_TURNS: u32 = 50;

/// How many times an append is attempted before its turn is failed.
///
/// A shared SQLite file returns `SQLITE_BUSY` under concurrent writers, which
/// is contention rather than breakage: the next attempt usually lands. Four
/// attempts with doubling backoff spends under a fifth of a second before
/// giving up, which is short enough to still be inside a turn a user is
/// waiting on.
pub const APPEND_ATTEMPTS: u32 = 4;

/// A journal that would not take a write, after retries.
///
/// A named type rather than a message because [`Actor::run`] has to tell it
/// apart from the errors that really do end a session — nobody reading the
/// frames, or a journal that refused on grounds no retry will change.
#[derive(Debug)]
struct Stalled(JournalError);

impl std::fmt::Display for Stalled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "journal still busy after {APPEND_ATTEMPTS} attempts: {}",
            self.0
        )
    }
}

impl std::error::Error for Stalled {}

/// Post-`TaskBoundary` knowledge recall or boundary-completion read failed;
/// surfaced to the caller without killing the actor so a subsequent retry can
/// finish the boundary once the store recovers.
#[derive(Debug)]
struct RecallFailed(String);

impl std::fmt::Display for RecallFailed {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for RecallFailed {}

/// Whether a refusal is worth another attempt.
///
/// [`JournalError::StaleFence`] deliberately is not: the journal's own
/// contract is that the caller has lost the session and should stop, not
/// re-acquire and overwrite. `Admission`, `HashMismatch`, and `UnknownKind`
/// will not answer differently for being asked twice.
fn worth_retrying(e: &JournalError) -> bool {
    matches!(e, JournalError::Backend(_) | JournalError::Unavailable(_))
}

type UnloadDecision = (
    Seq,
    u32,
    Vec<CapabilityId>,
    std::collections::BTreeMap<CapabilityId, u32>,
);

/// One in-flight effect the actor is tracking.
///
/// Deliberately does not hold the `JoinHandle`. A spawned tokio task is
/// detached when its handle drops, so keeping one would buy nothing but the
/// ability to abort — and this slice does not cancel. Storing a handle it
/// What a `client_msg_id` arriving with a body turned out to be.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Admission {
    /// Not seen before. Journal it.
    Fresh,
    /// Seen, carrying the same content. A resend; do nothing and do not fail,
    /// because the client did nothing wrong and the message is already in.
    Retry,
    /// Seen, carrying different content. Refuse and say so.
    Conflict,
}

/// Digest of a body, for deciding whether one id means one message.
///
/// Over the serialized form rather than a field-by-field comparison so that a
/// field added later is covered without anyone remembering to extend this.
/// A body that will not serialize cannot be journaled either, so the empty
/// digest it falls back to is never compared against a stored one.
fn body_digest(body: &EventBody) -> ContentDigest {
    // `TaskBoundary::through` captures the session seq when the boundary was
    // first journaled, so a retry arriving after `seq` advances (for example,
    // after post-boundary recall/budget rows or a restart) would carry a
    // different `through` for the same logical `new_task` request. Normalize
    // `through` away so retries match `Admission::Retry` while a different
    // command reusing the same `client_msg_id` still hits `Admission::Conflict`.
    let bytes = match body {
        EventBody::TaskBoundary { client_msg_id, .. } => {
            serde_json::to_vec(&EventBody::TaskBoundary {
                through: Seq::from_raw(0),
                client_msg_id: *client_msg_id,
            })
            .unwrap_or_default()
        }
        other => serde_json::to_vec(other).unwrap_or_default(),
    };
    ContentDigest::digest(&bytes)
}

/// The `client_msg_id` of a row the harness writes on the principal's behalf.
///
/// Derived from the gate, so a retried write of the same answer is the same
/// row, and tagged so it cannot collide with an id a client chose.
fn harness_msg_id(tag: &str, gate: GateId) -> ClientMsgId {
    let digest = ContentDigest::digest(format!("golem/harness/{tag}/{}", gate.raw()).as_bytes());
    let mut half = [0u8; 16];
    half.copy_from_slice(&digest.bytes()[..16]);
    ClientMsgId::from_bytes(half)
}

/// never used would read as though it could.
struct Pending {
    capability: CapabilityId,
    block: BlockIndex,
    decl: CapabilityDecl,
    backgrounded: bool,
    /// The arguments it was called with, kept so an identical call arriving
    /// while this one is still in flight can be recognised as a duplicate.
    args: serde_json::Value,
    /// Content sensitivity ceiling when the model authored `args`, used to
    /// gate live [`ServerFrame::ToolResult`] frames against [`Actor::disclose`].
    args_class: Class,
    /// When the dispatch went out, for [`Waiting::elapsed`].
    ///
    /// Executor bookkeeping and deliberately not journaled: a replay would
    /// have to invent it, and any number it invented would be wrong.
    started: std::time::Instant,
    /// The run that dispatched the call.
    ///
    /// A background result can land after a later run has opened. The span
    /// still belongs to this one, so it is taken when the tool starts rather
    /// than when the result is journaled.
    run: Seq,
    /// The call's last report of how far it has got. Not journaled, for the
    /// same reason as `started`.
    progress: Option<golem_core::protocol::RunProgress>,
    /// Waiting in [`Actor::serial`] and not started yet. Still set when the
    /// turn answers it as not started, because it never did.
    queued: bool,
    /// Where a device-run call was sent. `None` for a call a handler on this
    /// server is running.
    device: Option<DeviceCall>,
    /// Stops the call at its next capability call; see [`CallControl`].
    control: CallControl,
}

/// A call held back until its serial group is free.
struct Queued {
    tool: std::sync::Arc<ToolFn>,
    call: AsyncCall,
    effect: EffectId,
}

/// The outcome of trying to reserve for a dispatch.
///
/// Three cases rather than an `Option`, because "this was not a delegation"
/// and "this was a delegation and was refused" lead to different code: the
/// second has already journaled its refusal and the dispatch must stop.
enum Reservation {
    /// Not a delegating capability; carry on with no grant.
    NotDelegating,
    /// A sub agent identity and allowance, already journaled.
    Granted(Grant),
    /// Refused and answered; the caller must not spawn.
    Refused,
}

/// What a finished tool task sends back.
struct Done {
    effect: EffectId,
    result: CapabilityResult,
}

/// How a model call's outcome is traced, made when the call starts.
type Record = dyn Fn(std::time::Duration, Result<&[ModelEvent], &Failed>) + Send + Sync;

/// What a model call sends back to the actor, tagged with which call.
enum ModelNote {
    /// A send failed and the call will send again.
    Retrying { call: u64, retry: Retry },
    /// The call returned.
    Answered {
        call: u64,
        answer: Result<Vec<ModelEvent>, ModelError>,
        took: std::time::Duration,
    },
    /// The call never returned: no thread took it, or the adapter panicked.
    Lost {
        call: u64,
        why: String,
        took: std::time::Duration,
    },
}

impl ModelNote {
    fn call(&self) -> u64 {
        match self {
            Self::Retrying { call, .. } | Self::Answered { call, .. } | Self::Lost { call, .. } => {
                *call
            }
        }
    }
}

/// The model call in flight.
struct Calling {
    call: u64,
    stop: Arc<Stop>,
    started: std::time::Instant,
    model_name: Option<String>,
    record: Box<Record>,
}

/// A model call's [`Watch`]: passes each retry to the actor, and waits on a
/// condition [`Stop::stop`] wakes, so a cancelled call stops waiting at once.
struct Stop {
    call: u64,
    stopped: std::sync::Mutex<bool>,
    woken: std::sync::Condvar,
    notes: mpsc::UnboundedSender<ModelNote>,
}

impl Stop {
    fn new(call: u64, notes: mpsc::UnboundedSender<ModelNote>) -> Self {
        Self {
            call,
            stopped: std::sync::Mutex::new(false),
            woken: std::sync::Condvar::new(),
            notes,
        }
    }

    fn stop(&self) {
        *self
            .stopped
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = true;
        self.woken.notify_all();
    }
}

impl Watch for Stop {
    fn retrying(&self, retry: Retry) {
        let _ = self.notes.send(ModelNote::Retrying {
            call: self.call,
            retry,
        });
    }

    fn wait(&self, span: std::time::Duration) -> bool {
        let stopped = self
            .stopped
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let (stopped, _) = self
            .woken
            .wait_timeout_while(stopped, span, |stopped| !*stopped)
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        !*stopped
    }
}

/// The session. Lives in one task; nothing else holds a reference.
pub struct Actor<M, J> {
    /// Shared so a clone can be moved onto a blocking thread. See
    /// [`Actor::call_model`].
    model: Arc<M>,
    journal: J,
    key: SessionKey,
    scope: TrustedScope,
    prompt: golem_core::prompt::FrozenPrompt,
    tenant_policy: Option<String>,
    attachments: Vec<golem_core::prompt::ContextAttachment>,
    tools: crate::tools::Tools,
    /// Rebuilds the table when the deployment says something new arrived.
    retool: Option<Arc<dyn crate::retool::Retool<M>>>,
    /// The retool generation this session's table was last built at.
    generation: u64,
    sandbox: Option<Arc<dyn golem_core::sandbox::SandboxPort + Send + Sync>>,
    wrote_ok: bool,
    preview: Option<ServiceStatus>,
    state: State,
    next_id: u128,
    /// Client message ids already applied, against a digest of what each one
    /// carried.
    ///
    /// `append_input` deduplicates the journal *row*, but the fold runs
    /// regardless — so a resend would still open a run and produce a whole
    /// spurious turn against a journal that recorded one message. The check
    /// has to happen before the fold, and it cannot be delegated to the
    /// journal's return value without depending on one adapter's internals.
    ///
    /// The digest, and not the id alone, because an id is an idempotency key
    /// and two different messages under one key are not a retry. Matching on
    /// the id alone made the second one disappear — no run, no row, no error —
    /// and two clients on one session pick ids independently, so that is an
    /// ordinary collision rather than only an attack.
    seen: std::collections::HashMap<ClientMsgId, ContentDigest>,
    /// Rows the fold asked for during replay that the journal does not have.
    ///
    /// [`Actor::new`] folds the whole journal and throws the effects away,
    /// which is right for effects that were performed and wrong for the ones
    /// that were not. Only `WithdrawMessages` is carried: it is the one
    /// decision whose evidence disappears from the fold — `Cancel` clears the
    /// queue, so after replay nothing else can say what was taken back.
    unwritten: Vec<EventBody>,
    /// Original run and last-use metadata for each unwritten unload.
    unwritten_unload_last_used: Vec<(Seq, u32, std::collections::BTreeMap<CapabilityId, u32>)>,
    pending: HashMap<EffectId, Pending>,
    ready: Vec<Done>,
    /// Calls waiting for an earlier call in their serial group to finish,
    /// per group, in dispatch order. See [`CapabilityDecl::serial`]. Each is
    /// also in `pending`, marked `queued`, so the turn waits for it.
    serial: BTreeMap<String, VecDeque<Queued>>,
    child_allowance: BudgetAllowance,
    max_delegations: u32,
    /// How long [`Actor::call_model`] waits for a blocking thread.
    queue_deadline: std::time::Duration,
    /// How many sub agents this actor has minted, ever.
    ///
    /// Combined with the session id rather than used alone, so two sessions
    /// delegating at once cannot mint the same child.
    children_minted: u32,
    frames: mpsc::Sender<Envelope>,
    /// Next value for [`Envelope::index`]. Starts at 1, so 0 is never a frame
    /// and a client that has seen nothing can say so.
    ///
    /// Atomic rather than a plain counter because [`Actor::emit`] takes
    /// `&self` and holds it across an await: a `Cell` would make the actor
    /// `!Sync`, which makes the future `tokio::spawn` is given `!Send`.
    index: std::sync::atomic::AtomicU64,
    done_tx: mpsc::Sender<Done>,
    /// Taken by [`Actor::run`] so the receiver becomes a local.
    ///
    /// It cannot stay a field: `select!` evaluates both arms up front, so
    /// `self.done_rx.recv()` would hold a borrow of `self` for the whole
    /// statement and the handlers need `&mut self`.
    done_rx: Option<mpsc::Receiver<Done>>,
    /// Handed to each delegating call as its [`crate::tools::Progress`].
    progress_tx: mpsc::Sender<(EffectId, crate::tools::Note)>,
    /// Taken by [`Actor::run`], for the same reason as `done_rx`.
    progress_rx: Option<mpsc::Receiver<(EffectId, crate::tools::Note)>>,
    /// The model call in flight. See [`Actor::call_model`].
    calling: Option<Calling>,
    /// Model calls started, ever; names each one, so a note from a call
    /// already abandoned is recognised.
    calls: u64,
    /// Where model calls report. Unbounded so a blocking thread can send.
    model_tx: mpsc::UnboundedSender<ModelNote>,
    /// Taken by [`Actor::run`], for the same reason as `done_rx`.
    model_rx: Option<mpsc::UnboundedReceiver<ModelNote>>,
    /// The window this actor will replay as its first act.
    seed: Option<golem_core::project::Page>,
    /// What this session's stream may carry.
    disclose: golem_core::protocol::Disclosure,
    /// Content-sensitivity ceiling folded across the session's journaled rows,
    /// matching [`golem_core::project::args_by_effect`] for live arg gating.
    args_flow_class: Class,
    /// The recalled set still to be journaled, present only for a session
    /// whose journal was empty when this actor was built.
    recall: Option<golem_core::knowledge::Recalled>,
    /// Where terminals harvest to. `None` remembers nothing.
    harvest: Option<Harvesting>,
    /// Optional recall source for [`CapabilityId::NewTask`] boundaries.
    recall_on_new_task: Option<crate::handle::RecallSource>,
    /// Optional per-task budget refilled after [`CapabilityId::NewTask`],
    /// capped by a cumulative session ceiling.
    task_budget: Option<crate::handle::TaskBudget>,
    /// When rows start rendering by reference. `None` renders all verbatim.
    window: Option<window::WindowLimits>,
    /// Delimiter nonce for recalled content.
    ///
    /// Drawn once per actor rather than per turn, so the recall section is
    /// byte-identical on every model call of this process and a provider's
    /// prompt cache can hold it. Random because a nonce content could guess
    /// is a delimiter it could forge.
    nonce: u64,
    /// The last prompt's size, for [`Snapshot::prompt`].
    prompt_size: PromptSize,
    /// Token and prompt-cache usage from the last model call, if reported.
    last_usage: Option<golem_core::model::ModelUsage>,
    /// Publishes [`State::flow`] whenever the fold moves it.
    flow_tx: tokio::sync::watch::Sender<FlowLabel>,
    /// Where this session reports its model and capability calls.
    trace: golem_core::trace::Tracing,
    /// The row that opened the current run, which names its trace.
    ///
    /// Set when a fold opens a run. That includes a terminal which starts one
    /// for a message still owed, where the phase is running on both sides of
    /// the fold. A session resumed mid-run restores this from the journal
    /// instead of adopting whatever sequence replay stopped on.
    run_origin: Option<Seq>,
    /// The connections attached to this session and what each can run.
    links: Links,
    /// Wall-clock UTC millisecond timestamp recorded on the most recent
    /// [`Self::append`], paired with its sequence number so live frames emitted
    /// for that row carry the exact timestamp persisted in the journal.
    last_timestamp: Option<(Seq, u64)>,
}

/// A nonce no journaled content could have predicted.
///
/// `RandomState` is seeded from the OS per process and perturbed per
/// instance, which is all a delimiter needs; this crate has no RNG and
/// needs no more than this.
fn fresh_nonce() -> u64 {
    use std::hash::BuildHasher;
    std::collections::hash_map::RandomState::new().hash_one(0u8)
}

/// Wall-clock milliseconds, for stamping harvested entries.
fn now_millis() -> golem_core::knowledge::UnixMillis {
    let ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX));
    golem_core::knowledge::UnixMillis::from_raw(ms)
}

/// What the model is told when a reply never arrived.
const OUTAGE_NOTE: &str = "your previous reply never arrived: the model call \
    failed, and nothing from that turn ran. The person was shown the error.";

/// What the model is told when its reply ran past the output limit.
const TRUNCATED_NOTE: &str = "your previous reply ran past the output limit \
    and was discarded whole; none of its calls ran. Do the same work in \
    smaller replies: put long content, such as a plan or a large file, into \
    several shorter calls rather than one.";

/// The note for a failed model call. Fixed text and never the error itself,
/// because an adapter's message may quote the provider and must not reach a
/// prompt; see [`golem_core::model::ModelError::Unavailable`].
fn failure_note(error: &golem_core::model::ModelError) -> &'static str {
    match error {
        golem_core::model::ModelError::Truncated => TRUNCATED_NOTE,
        _ => OUTAGE_NOTE,
    }
}

/// A model call that returned no answer: what the client is told, and what
/// the trace keeps besides.
struct Failed {
    code: ErrorCode,
    attempts: Option<u32>,
    message: String,
    detail: Option<String>,
}

impl Failed {
    fn of(error: &golem_core::model::ModelError) -> Self {
        Self {
            code: error.code(),
            attempts: error.attempts(),
            message: error.to_string(),
            detail: error.detail().map(str::to_string),
        }
    }

    /// A failure on this side of the adapter: the thread pool, a panic.
    fn internal(message: String) -> Self {
        Self {
            code: ErrorCode::Internal,
            attempts: None,
            message,
            detail: None,
        }
    }

    fn traced(&self) -> golem_core::trace::Failure {
        golem_core::trace::Failure {
            code: self.code,
            message: self.message.clone(),
            detail: self.detail.clone(),
        }
    }
}

/// End the transcript with a note in the harness's voice: what is running,
/// or a sub agent's last few model calls.
///
/// On the result that just answered, when that is where the transcript ends:
/// a gateway with no slot for a mid-conversation system turn sends one as the
/// user, and a model told after every call, apparently by a person, that it
/// had claimed work it never started answered that instead of working.
/// Standing alone only when the model is about to answer someone.
pub(crate) fn report(out: &mut Vec<Turn>, note: String) {
    match out.last_mut() {
        Some(last) if last.role == golem_core::model::Role::Tool => {
            last.text = format!("{}\n\n{note}", last.text);
        }
        _ => out.push(Turn::system(note)),
    }
}

/// The sequence of a fold that opened a new run, if this one did.
///
/// Idle to running is the usual edge. A terminal can also open a run for a
/// message that was still owed without the phase ever looking idle from
/// outside the fold: the reducer passes through idle and back to running in
/// one step. A model call at a tool boundary is the same run, so it does not
/// count.
fn run_opened(
    before: Phase,
    event: &JournalEvent,
    after: Phase,
    effects: &[Effect],
) -> Option<Seq> {
    if matches!(before, Phase::Idle) && matches!(after, Phase::Running) {
        return Some(event.seq);
    }
    let calls_model = effects
        .iter()
        .any(|effect| matches!(effect, Effect::CallModel { .. }));
    if !calls_model || !matches!(after, Phase::Running) {
        return None;
    }
    let same_run = matches!(before, Phase::Running)
        && matches!(
            event.body,
            EventBody::CapabilityResult { .. }
                | EventBody::ToolBackgrounded { .. }
                | EventBody::BackgroundResult { .. }
        );
    if same_run {
        None
    } else {
        Some(event.seq)
    }
}

impl<M: ModelPort + Send + Sync + 'static, J: JournalPort> Actor<M, J> {
    /// Build an actor, resuming whatever the journal already holds.
    ///
    /// Folding the prior log rather than starting at zero is what makes
    /// reconnect possible: a second actor over the same key continues the
    /// session instead of writing a second beginning.
    pub fn new(config: Config<M, J>, frames: mpsc::Sender<Envelope>) -> anyhow::Result<Self> {
        // The reducer decides what a result *means* — whether it parks the
        // turn on a question, whether a backgrounded call is a sub agent —
        // by reading the declaration. Given this table's registry, it reads
        // the same declarations dispatch authorizes against, so a capability
        // the root declared and the core never named gets the behavior the
        // root asked for.
        let mut state = State::new(config.key, config.model_budget, config.cap_budget)
            .with_registry(std::sync::Arc::new(config.tools.registry().clone()));
        if let Some(policy) = config.tools.tool_search() {
            state = state.with_tool_search(Arc::clone(policy));
        }
        // One load, two readers. The fold wants known rows only; the
        // projection wants all of them, because a row this build cannot
        // decode has to be visible in a transcript rather than filtered out
        // of one. A second `load` is the single most expensive thing this
        // constructor could do — a full read and JSON decode of every row —
        // so it reads once and uses it twice.
        let rows = config.journal.load(config.key)?;
        let prior: Vec<JournalEvent> = rows
            .iter()
            .filter_map(|d| match d {
                DecodedEvent::Known(e) => Some(e.clone()),
                DecodedEvent::Unknown { .. } => None,
            })
            .collect();
        let mut withdrawals: Vec<EventBody> = Vec::new();
        let mut written = 0usize;
        let mut drops: Vec<UnloadDecision> = Vec::new();
        let mut run_origin = None;
        for event in &prior {
            let before = state.phase;
            let (next, effects) = reduce(&state, event);
            if let Some(seq) = run_opened(before, event, next.phase, &effects) {
                run_origin = Some(seq);
            }
            state = next;
            if matches!(event.body, EventBody::MessagesWithdrawn { .. }) {
                written += 1;
            }
            if let EventBody::ToolsUnloaded {
                tools,
                decision_seq,
            } = &event.body
            {
                // A failed append can leave an older decision unwritten while
                // a later one succeeds. Match the newest preceding identical
                // decision, rather than assuming recorded rows form a prefix.
                if let Some(index) = drops.iter().rposition(|(seq, _, decided, _)| {
                    decided == tools && decision_seq.is_none_or(|recorded| recorded == *seq)
                }) {
                    drops.remove(index);
                }
            }
            for effect in effects {
                match effect {
                    Effect::WithdrawMessages { messages } => {
                        withdrawals.push(EventBody::MessagesWithdrawn { messages });
                    }
                    Effect::UnloadTools {
                        tools,
                        last_used,
                        decision_seq,
                    } => {
                        drops.push((decision_seq, state.runs, tools, last_used));
                    }
                    _ => {}
                }
            }
        }
        // Withdrawals are still counted in decision order. Unloads have
        // already been matched to the decisions they record.
        let mut unwritten = withdrawals.split_off(written.min(withdrawals.len()));
        let mut unwritten_unload_last_used = Vec::new();
        for (decision_seq, run_number, tools, last_used) in drops {
            unwritten.push(EventBody::ToolsUnloaded {
                tools,
                decision_seq: Some(decision_seq),
            });
            unwritten_unload_last_used.push((decision_seq, run_number, last_used));
        }
        let seen = prior
            .iter()
            .filter_map(|e| Some((e.body.client_msg_id()?, body_digest(&e.body))))
            .collect();
        let (done_tx, done_rx) = mpsc::channel(config.cap_budget.max(1) as usize);
        let (progress_tx, progress_rx) = mpsc::channel(64);
        let (model_tx, model_rx) = mpsc::unbounded_channel();
        // Resume must not assume ids are dense: deduplicated appends write no row,
        // and forks can share a prefix with gaps. Mint max(existing) + 1, not len + 1.
        let next_id = prior
            .iter()
            .map(|e| e.event_id.raw())
            .max()
            .map_or(1, |m| m.saturating_add(1));
        // Computed here and emitted in `run`, because emitting is async and
        // this is not — and because a projection failure should surface where
        // the journal read already can.
        let args_flow_class = golem_core::project::flow_class_of(&rows);
        let seed = Some(golem_core::project::project_with_registry(
            &rows,
            golem_core::project::Window::Tail {
                turns: config.replay_turns,
            },
            config.disclose,
            &state.registry,
        ));
        // A session keeps what it was first given: recall is journaled once,
        // into an empty journal, and a resumed actor reads it back from there.
        let recall = if rows.is_empty() {
            config.memory.recalled.filter(|r| !r.is_empty())
        } else {
            None
        };
        let sandbox = config.sandbox;
        let preview = sandbox.as_ref().and_then(|adapter| {
            adapter
                .service_status(config.key, ServiceId::DevServer)
                .ok()
                .filter(|status| !matches!(status, ServiceStatus::Unknown | ServiceStatus::Stopped))
        });
        // A pin's bytes live in the resolution store; `EventBody::Epoch`
        // carries only their hash. So a prompt has to be recovered here or it
        // is lost: the refold above restores `state.pin`, and an actor that
        // then ran the configured prompt would be claiming an epoch it was
        // not honouring. Re-pinning would not repair it either — the `Pin`
        // arm treats an identical pin as already in force and returns early.
        let prompt = state
            .pin
            .as_ref()
            .and_then(|pin| {
                let store = config.resolutions.as_ref()?;
                store
                    .get(&golem_core::context::ContextId::new(pin.bundle.hex()))
                    .ok()
            })
            .map(|raw| golem_core::prompt::FrozenPrompt::from_stored(&raw))
            .or(config.prompt_config.frozen)
            .unwrap_or_else(|| golem_core::prompt::FrozenPrompt::from_text(&config.prompt));
        let tenant_policy = config.prompt_config.tenant_policy;
        let attachments = config.prompt_config.attachments;

        let generation = config.retool.as_ref().map_or(0, |r| r.generation());
        let (flow_tx, _) = tokio::sync::watch::channel(state.flow);
        // Idle has no open run. Adopting one here would name the next
        // observation after a finished session for the run that already
        // ended. A running or draining session still has that run.
        let run_origin = match state.phase {
            Phase::Idle => None,
            Phase::Running | Phase::Draining => run_origin,
        };

        Ok(Self {
            model: Arc::new(config.model),
            journal: config.journal,
            key: config.key,
            scope: config.scope,
            prompt,
            tenant_policy,
            attachments,
            tools: config.tools,
            retool: config.retool,
            generation,
            sandbox,
            wrote_ok: false,
            preview,
            state,
            next_id,
            seen,
            unwritten,
            unwritten_unload_last_used,
            pending: HashMap::new(),
            ready: Vec::new(),
            serial: BTreeMap::new(),
            child_allowance: config.child_allowance,
            max_delegations: config.max_delegations,
            queue_deadline: config.queue_deadline,
            children_minted: 0,
            frames,
            index: std::sync::atomic::AtomicU64::new(1),
            done_tx,
            done_rx: Some(done_rx),
            progress_tx,
            progress_rx: Some(progress_rx),
            calling: None,
            calls: 0,
            model_tx,
            model_rx: Some(model_rx),
            seed,
            disclose: config.disclose,
            args_flow_class,
            recall,
            harvest: config.memory.harvest,
            recall_on_new_task: config.memory.recall_on_new_task,
            task_budget: config.memory.task_budget,
            window: config.memory.window,
            nonce: fresh_nonce(),
            prompt_size: PromptSize::default(),
            last_usage: None,
            flow_tx,
            trace: config.trace,
            run_origin,
            links: Links::default(),
            last_timestamp: None,
        })
    }

    pub(crate) fn watch_flow(&self) -> tokio::sync::watch::Receiver<FlowLabel> {
        self.flow_tx.subscribe()
    }

    /// The loop. Commands and completions race; state is touched by neither
    /// concurrently, because both arms run to completion in this one task.
    ///
    /// Both awaits are channel receives, and both are cancel safe, so losing
    /// a race drops nothing.
    ///
    /// Not every error ends the session. A journal that would not take a
    /// write costs the turn it happened in: the fold never ran, so the state
    /// is the state from before, and the next message can be served. That is
    /// the difference between a replica shedding a turn under write
    /// contention and one dropping every conversation it was holding.
    ///
    /// What does end it is a frame nobody will read — the transport is gone,
    /// so there is nothing left to serve — or a failure while reporting the
    /// first failure, which would otherwise loop.
    pub(crate) async fn run(mut self, mut commands: mpsc::Receiver<Command>) {
        let (Some(mut done_rx), Some(mut progress_rx), Some(mut model_rx)) = (
            self.done_rx.take(),
            self.progress_rx.take(),
            self.model_rx.take(),
        ) else {
            return;
        };
        // First, so the seeded page takes indices 1..=m and live frames
        // continue at m + 1. A first client racing the pump cannot miss it:
        // `Registry::attach` spawns, then subscribes, then reads the backlog,
        // so a seed still in the channel arrives as live frames instead of
        // backlog — same frames, same order, same indices.
        if let Some(page) = self.seed.take() {
            for framed in page.frames {
                if self.emit_framed(framed).await.is_err() {
                    return;
                }
            }
            // After the seed frames so indices stay 1..=m and live traffic
            // continues at m + 1. `index: 0` matches [`Self::history`]: a
            // statement about held state, not the next position in the stream.
            if self
                .emit_attach_bounds(page.oldest_seq, page.more)
                .await
                .is_err()
            {
                return;
            }
        }
        if self.restore_tree().await.is_err() {
            return;
        }
        if !self.state.auto_approve.is_empty() && self.emit_auto_approved().await.is_err() {
            return;
        }
        if !self.state.grants.is_empty() && self.emit_grants().await.is_err() {
            return;
        }
        if self.emit_preview().await.is_err() {
            return;
        }
        // Before anything a client can send, so a session's first row is
        // what it was given to remember.
        if let Some(recalled) = self.recall.take() {
            if self
                .append(golem_core::knowledge::recall::event(recalled))
                .await
                .is_err()
            {
                return;
            }
        }
        // Replay rebuilt the fold. It did not rebuild what the fold had
        // decided and the last process had not yet done, because `new` drops
        // the effects it folds — so a restart is the one boundary nothing
        // else arrives to notice.
        let mut unload_last_used = std::mem::take(&mut self.unwritten_unload_last_used).into_iter();
        for body in std::mem::take(&mut self.unwritten) {
            let unload = match &body {
                EventBody::ToolsUnloaded { tools, .. } => {
                    unload_last_used.next().map(|(run, run_number, last_used)| {
                        (tools.clone(), run, run_number, last_used)
                    })
                }
                _ => None,
            };
            if self.append(body).await.is_err() {
                return;
            }
            if let Some((tools, run, run_number, last_used)) = unload {
                self.record_unload(&tools, &last_used, self.state.seq, run, run_number);
            }
        }
        // If a previous process crashed between journaling a `TaskBoundary`
        // and appending its post-boundary recall / per-task budget rows, finish
        // those rows before handling new traffic.
        if self.complete_pending_task_boundary().await.is_err() {
            return;
        }
        self.reopen_device_calls();
        // The last process journaled a cancel and died before failing its
        // device calls. Nothing else would: a device may never answer.
        if self.state.phase == Phase::Draining
            && self.state.drain_cause == Some(DrainCause::Cancelled)
            && self.cancel_device_calls().await.is_err()
        {
            return;
        }
        let (next, effects) = golem_core::reducer::resume(&self.state);
        self.state = next;
        if self.act(effects).await.is_err() {
            return;
        }
        // Unconditionally, and safe to do so: `settle` returns on `Idle`, on
        // an actor holding foreground work, and — the case that matters here
        // — on a fold that still counts calls this process never dispatched.
        // What it catches is a drain whose terminal was never written.
        if self.settle().await.is_err() {
            return;
        }
        // A process that died between a terminal and its harvest left the
        // store short. Harvest is idempotent, so doing it again on every
        // idle resume costs a read and fixes that.
        if self.state.phase == Phase::Idle {
            self.remember().await;
        }
        loop {
            let outcome = tokio::select! {
                command = commands.recv() => match command {
                    Some(command) => self.command(command).await,
                    None => return,
                },
                Some(note) = model_rx.recv() => self.model_note(note).await,
                // Not while a model call is in flight: folding a result now
                // would ask for a second call before the first one answered.
                Some(done) = done_rx.recv(), if self.calling.is_none() => {
                    self.completed(done).await
                }
                Some((effect, note)) = progress_rx.recv() => match note {
                    crate::tools::Note::Progress(progress) => {
                        self.progressed(&effect, progress).await
                    }
                    crate::tools::Note::Wake { text, id } => self.wake(text, id).await,
                },
            };
            if let Err(e) = outcome {
                let message = if let Some(stalled) = e.downcast_ref::<Stalled>() {
                    stalled.to_string()
                } else if let Some(recall) = e.downcast_ref::<RecallFailed>() {
                    recall.to_string()
                } else {
                    return;
                };
                if self
                    .fail_turn(&message, ErrorCode::Internal, None)
                    .await
                    .is_err()
                {
                    return;
                }
            }
        }
    }

    /// Apply one command.
    async fn command(&mut self, command: Command) -> anyhow::Result<()> {
        match command {
            Command::Snapshot(reply) => {
                let _ = reply.send(Snapshot {
                    phase: self.state.phase,
                    foreground: self.state.foreground,
                    seq: self.state.seq,
                    epoch: self.state.epoch,
                    waiting: self.waiting(),
                    prompt: self.prompt_size,
                    last_usage: self.last_usage,
                    flow: self.state.flow,
                    tools: self.tools_in_view(),
                });
                Ok(())
            }
            Command::Frame(ClientFrame::Message {
                text,
                interrupt,
                client_msg_id,
                attachments,
            }) => {
                // Server backstop for the text and attachment caps. The
                // composer enforces the same, but a crafted client is not
                // trusted: an over-cap message is refused before anything is
                // journalled, because the bytes would otherwise be replayed
                // and resent on every call.
                if text.len() > window::MAX_USER_MESSAGE_BYTES {
                    return self
                        .emit(ServerFrame::error(format!(
                            "a message may be at most {} bytes; got {}",
                            window::MAX_USER_MESSAGE_BYTES,
                            text.len()
                        )))
                        .await;
                }
                if attachments.len() > MAX_IMAGES {
                    return self
                        .emit(ServerFrame::error(format!(
                            "a message may carry at most {MAX_IMAGES} images; this one has {}",
                            attachments.len()
                        )))
                        .await;
                }
                for a in &attachments {
                    if a.bytes.len() > MAX_IMAGE_BYTES {
                        return self
                            .emit(ServerFrame::error(format!(
                                "an attached image may be at most {MAX_IMAGE_BYTES} bytes; got {}",
                                a.bytes.len()
                            )))
                            .await;
                    }
                    // The bytes, not the frame's `mime`: that is whatever the
                    // client said, and replay reads the type from the bytes.
                    let sniffed = golem_core::types::sniff_mime(&a.bytes);
                    if sniffed != "image/png" && sniffed != "image/jpeg" {
                        return self
                            .emit(ServerFrame::error(format!(
                                    "attachments must be image/png or image/jpeg; these bytes, labelled {}, are neither",
                                    a.mime
                                )))
                            .await;
                    }
                }
                let payload_attachments: Vec<Payload> = attachments
                    .into_iter()
                    .map(|a| Payload::Inline {
                        bytes: a.bytes,
                        class: Class::CustomerContent,
                    })
                    .collect();
                // The client's id, not one minted here, so `append_input`
                // can deduplicate the row as a second line of defence.
                //
                // `interrupt` is the caller's too. Whether a message should
                // cut in front of work already running is the one thing only
                // the person typing it knows, and it was dropped on the floor
                // here from the day the frame was defined.
                let body = EventBody::UserMessage {
                    text: Payload::inline_text(&text, Class::CustomerContent),
                    interrupt,
                    client_msg_id,
                    source: EventSource::Transport,
                    attachments: payload_attachments,
                };
                self.take_message(client_msg_id, body).await
            }
            Command::Frame(ClientFrame::BackgroundTool {
                effect,
                client_msg_id,
            }) => self.background(effect, client_msg_id).await,
            Command::Frame(ClientFrame::Cancel { client_msg_id }) => {
                // Deduplicated the same way a message is, through `admit` and
                // not by touching `seen` — which is a map from id to body
                // digest, and `append` is what records the id. The journal
                // dropping a duplicate row would not stop the fold from
                // draining a second time, which is why this check exists.
                let body = EventBody::Cancel { client_msg_id };
                match self.admit(client_msg_id, &body) {
                    Admission::Retry => return Ok(()),
                    Admission::Conflict => return self.refuse_conflict(client_msg_id).await,
                    Admission::Fresh => {}
                }
                // Before the drain. A foreground sub agent's `delegate` call is
                // what the drain waits on, so it ends before this session's
                // terminal; a backgrounded one is stopped too, but may end
                // after it. Spawned because a sub agent's command queue is not
                // this actor's to wait on.
                if let Some(table) = self.tools.sub_agents().cloned() {
                    tokio::spawn(async move { table.stop_all().await });
                }
                // A foreground program stops at its next call. A backgrounded
                // one carries on, as a backgrounded server tool does.
                for pending in self.pending.values().filter(|p| !p.backgrounded) {
                    pending.control.stop();
                }
                let (_, effects) = self.append(body).await?;
                self.act(effects).await?;
                self.cancel_device_calls().await?;
                // A drain is worth watching: the calls it is joining are what
                // the user is now waiting on.
                self.emit_waiting().await?;
                self.settle().await
            }
            Command::Frame(ClientFrame::History {
                before_seq,
                turns,
                client_msg_id,
            }) => self.history(before_seq, turns, client_msg_id).await,
            // A person asking for a capability directly. The journal, the
            // fold, and the authorization rules have all carried this since
            // the frame was defined; the actor dropped it on the floor, which
            // left `Initiator::Principal` capabilities unreachable by anyone
            // and the untrusted-control rule without the resolution it names.
            Command::Frame(ClientFrame::Invoke {
                capability,
                args,
                client_msg_id,
            }) => {
                if capability == CapabilityId::NewTask {
                    return self.invoke_new_task(client_msg_id).await;
                }
                if self.state.phase == Phase::Draining {
                    return self
                        .emit(ServerFrame::error(
                            "session is draining; retry once the session is idle".to_string(),
                        ))
                        .await;
                }
                let body = EventBody::Invoke {
                    capability,
                    args,
                    client_msg_id,
                };
                match self.admit(client_msg_id, &body) {
                    Admission::Retry => return Ok(()),
                    Admission::Conflict => return self.refuse_conflict(client_msg_id).await,
                    Admission::Fresh => {}
                }
                let (_, effects) = self.append(body).await?;
                self.act(effects).await?;
                self.emit_waiting().await?;
                self.settle().await
            }
            Command::Frame(ClientFrame::Approve {
                gate_id,
                approved,
                note,
                remember,
                client_msg_id,
            }) => {
                let body = EventBody::Approval {
                    gate_id,
                    approved,
                    note: note.clone(),
                    remember: remember.clone(),
                    by: Approver::Principal,
                    client_msg_id,
                };
                match self.admit(client_msg_id, &body) {
                    Admission::Retry => return Ok(()),
                    Admission::Conflict => return self.refuse_conflict(client_msg_id).await,
                    Admission::Fresh => {}
                }
                let Some(gate) = self
                    .state
                    .gates
                    .get(&gate_id.raw())
                    .filter(|g| !g.auto)
                    .cloned()
                else {
                    return self
                        .emit(ServerFrame::error(format!(
                            "no approval is waiting on gate {}",
                            gate_id.raw()
                        )))
                        .await;
                };
                if let Some(wanted) = &remember {
                    if !approved || !self.offers_now(&gate).contains(wanted) {
                        return self
                            .emit(ServerFrame::error(format!(
                                "gate {} does not offer that grant",
                                gate_id.raw()
                            )))
                            .await;
                    }
                }
                let mut queue = VecDeque::new();
                self.decide(
                    gate_id,
                    approved,
                    note,
                    remember.clone(),
                    Approver::Principal,
                    client_msg_id,
                    &mut queue,
                )
                .await?;
                match remember {
                    Some(Remember::Tool) => self.emit_auto_approved().await?,
                    Some(Remember::Scope(_)) => self.emit_grants().await?,
                    None => {}
                }
                self.act(Vec::from(queue)).await?;
                self.emit_waiting().await?;
                self.settle().await
            }
            Command::Frame(ClientFrame::AutoApprove {
                capability,
                enabled,
                client_msg_id,
            }) => {
                // Turning it off is always allowed. Turning it on needs the
                // capability to offer the whole tool under the config in force.
                if enabled && !self.offers_auto(capability) {
                    return self
                        .emit(ServerFrame::error(format!(
                            "auto mode is not offered for {}",
                            capability.as_str()
                        )))
                        .await;
                }
                let body = EventBody::AutoApprove {
                    capability,
                    enabled,
                    client_msg_id,
                };
                match self.admit(client_msg_id, &body) {
                    Admission::Retry => return Ok(()),
                    Admission::Conflict => return self.refuse_conflict(client_msg_id).await,
                    Admission::Fresh => {}
                }
                self.append(body).await?;
                self.emit_auto_approved().await
            }
            Command::Frame(ClientFrame::Revoke {
                capability,
                scope,
                client_msg_id,
            }) => {
                let body = EventBody::GrantRevoked {
                    capability,
                    scope: scope.clone(),
                    client_msg_id,
                };
                match self.admit(client_msg_id, &body) {
                    Admission::Retry => return Ok(()),
                    Admission::Conflict => return self.refuse_conflict(client_msg_id).await,
                    Admission::Fresh => {}
                }
                if !self.state.grants.contains(&(capability, scope)) {
                    return self
                        .emit(ServerFrame::error(format!(
                            "no such grant is held for {}",
                            capability.as_str()
                        )))
                        .await;
                }
                self.append(body).await?;
                self.emit_grants().await
            }
            Command::Connect(reply) => {
                let (tx, rx) = mpsc::channel(crate::device::LINK_QUEUE);
                let id = self.links.add(tx);
                let _ = reply.send((id, rx));
                Ok(())
            }
            Command::Disconnect(connection) => {
                if self.links.remove(connection) {
                    self.reroute();
                }
                Ok(())
            }
            Command::From {
                connection,
                frame: ClientFrame::Hello { device },
            } => {
                if self.links.hello(connection, device) {
                    self.reroute();
                }
                Ok(())
            }
            Command::From {
                connection,
                frame: ClientFrame::EffectResult { effect, ok, result },
            } => self.device_answer(connection, effect, ok, result).await,
            // `Connection::frame` sends every other frame as `Frame`.
            Command::From { .. } => Ok(()),
            Command::Frame(ClientFrame::Hello { .. } | ClientFrame::EffectResult { .. }) => {
                self.emit(ServerFrame::error(
                    "hello and effect_result speak for one connection; send them \
                     on a Connection from Handle::connect",
                ))
                .await
            }
            // Above the catch-all below, and it has to stay there. A frame
            // added underneath it compiles and does nothing, which is what
            // happened to `Invoke` — see the comment on that arm.
            Command::Frame(ClientFrame::Pin {
                prompt,
                pin,
                client_msg_id: _,
            }) => {
                // Already in force. `EventBody::Epoch` carries no
                // `client_msg_id`, so the reducer's `seen_client` cannot
                // deduplicate a retry; content is the only idempotency key
                // there is, and comparing pins is what makes a retried frame
                // free instead of a second boundary that changed nothing.
                if self.state.pin.as_ref() == Some(pin.as_ref()) {
                    return Ok(());
                }
                // An epoch advance mid-turn would change the prefix under an
                // in-flight model call, which is the silent context mutation
                // the spec plane refuses.
                if self.state.phase != Phase::Idle || !self.state.gates.is_empty() {
                    return self
                        .emit(ServerFrame::error(
                            "session is mid-turn or waiting on an approval; pin once it is idle"
                                .to_string(),
                        ))
                        .await;
                }
                let (_, effects) = self
                    .append(EventBody::Epoch {
                        pin: (*pin).clone(),
                    })
                    .await?;
                self.prompt = golem_core::prompt::FrozenPrompt::from_stored(&prompt);
                self.act(effects).await?;
                self.settle().await
            }
            // Sink for a `ClientFrame` variant added without an arm. Today
            // every variant is handled above; keep this so a new one does not
            // compile-and-no-op silently once someone adds it to the enum.
            #[allow(unreachable_patterns)]
            Command::Frame(_) => Ok(()),
        }
    }

    /// Handle a principal-initiated [`CapabilityId::NewTask`] boundary.
    ///
    /// Refuses unless the session is completely at rest (idle, no open effects,
    /// no active/backgrounded calls, no pending gates, no model call in flight).
    /// When at rest, appends `EventBody::TaskBoundary { through }` followed by
    /// fresh recall (`KnowledgeRecalled`) and optional per-task `Budget` capped
    /// by the configured cumulative session ceiling.
    async fn invoke_new_task(&mut self, client_msg_id: ClientMsgId) -> anyhow::Result<()> {
        if self.state.revoked {
            return self
                .emit(ServerFrame::error("authz_revoked".to_string()))
                .await;
        }
        let body = EventBody::TaskBoundary {
            through: self.state.seq,
            client_msg_id: Some(client_msg_id),
        };
        match self.admit(client_msg_id, &body) {
            Admission::Retry => return self.complete_pending_task_boundary().await,
            Admission::Conflict => return self.refuse_conflict(client_msg_id).await,
            Admission::Fresh => {}
        }

        let mut blockers = Vec::new();
        for (effect, p) in &self.pending {
            let kind = if p.backgrounded {
                "backgrounded"
            } else {
                "active"
            };
            blockers.push(format!(
                "{kind} call {} ({})",
                effect.seq.raw(),
                p.capability.as_str()
            ));
        }
        for (key, call) in &self.state.calls {
            if !self
                .pending
                .values()
                .any(|p| p.capability == call.capability)
            {
                blockers.push(format!(
                    "unsettled call {} ({})",
                    key,
                    call.capability.as_str()
                ));
            }
        }
        for (key, cap) in &self.state.open_effects {
            let entry = format!("open effect {key} ({})", cap.as_str());
            if !blockers.iter().any(|b| b.contains(key)) {
                blockers.push(entry);
            }
        }
        for (gate_id, gate) in &self.state.gates {
            blockers.push(format!(
                "open gate {gate_id} ({})",
                gate.call.capability.as_str()
            ));
        }
        if self.calling.is_some() {
            blockers.push("model call in flight".to_string());
        }
        if self.state.phase != Phase::Idle || !blockers.is_empty() {
            let detail = if blockers.is_empty() {
                format!("session phase is {:?}", self.state.phase)
            } else {
                blockers.join(", ")
            };
            return self
                .emit(ServerFrame::error(format!(
                    "cannot start a new task while work is still open: {detail}"
                )))
                .await;
        }

        self.append(body.clone()).await?;
        self.seen.insert(client_msg_id, body_digest(&body));
        self.complete_pending_task_boundary().await
    }

    /// Finish any post-`TaskBoundary` follow-up rows (`KnowledgeRecalled` and
    /// optional per-task `Budget`) that were not yet journaled after the newest
    /// `EventBody::TaskBoundary`, including after a crash/restart or transient
    /// recall/journal read error.
    async fn complete_pending_task_boundary(&mut self) -> anyhow::Result<()> {
        let events = decoded(&self.journal, self.key)
            .map_err(|e| RecallFailed(format!("failed to read journal for task boundary: {e}")))?;
        let Some(tb_seq) = window::latest_task_boundary_seq(&events) else {
            return Ok(());
        };
        let has_recalled = events
            .iter()
            .any(|e| e.seq > tb_seq && matches!(e.body, EventBody::KnowledgeRecalled { .. }));
        if !has_recalled {
            let key = self.key;
            let now = now_millis();
            let recalled = if let Some(src) = self.recall_on_new_task.clone() {
                tokio::task::spawn_blocking(move || {
                    golem_core::runtime::recall(
                        &*src.store,
                        key.tenant,
                        key.subject,
                        &src.governance,
                        now,
                        &src.limits,
                    )
                })
                .await
                .map_err(|e| RecallFailed(format!("new_task recall worker failed: {e}")))?
                .map_err(|e| RecallFailed(format!("new_task recall failed: {e}")))?
            } else {
                golem_core::knowledge::Recalled::default()
            };
            self.append(golem_core::knowledge::recall::event(recalled))
                .await?;
        }
        if let Some(budget) = self.task_budget {
            let has_budget = events
                .iter()
                .any(|e| e.seq > tb_seq && matches!(e.body, EventBody::Budget { .. }));
            if !has_budget {
                let spent = self
                    .state
                    .counters
                    .self_model_calls
                    .saturating_add(self.state.counters.subtree_model_calls);
                let ceiling_left = budget.session_ceiling.saturating_sub(spent);
                let remaining = budget.allowance.model_calls.min(ceiling_left);
                self.append(EventBody::Budget {
                    budget_kind: golem_core::types::BudgetKind::ModelCalls,
                    remaining,
                })
                .await?;
            }
        }
        Ok(())
    }

    /// Stop waiting on one effect. The task is untouched.
    async fn background(
        &mut self,
        effect: EffectId,
        client_msg_id: ClientMsgId,
    ) -> anyhow::Result<()> {
        let body = EventBody::ToolBackgrounded {
            effect: effect.clone(),
            client_msg_id,
        };
        // Backgrounding is a principal request like any other, so a retry of
        // one is deduplicated the same way. The `pending.backgrounded` check
        // below is still needed but is no longer the only guard: it lives in
        // memory and does not survive a refold, so a retry arriving after a
        // restart used to be applied twice.
        match self.admit(client_msg_id, &body) {
            Admission::Retry => return Ok(()),
            Admission::Conflict => return self.refuse_conflict(client_msg_id).await,
            Admission::Fresh => {}
        }
        let Some(pending) = self.pending.get_mut(&effect) else {
            // A stale effect journals nothing. Decrementing the foreground
            // count for a call that never left would manufacture a boundary.
            return Ok(());
        };
        let cap = pending.capability;
        if matches!(cap, CapabilityId::FoldContext | CapabilityId::Expand) {
            return self
                .emit(ServerFrame::error(format!(
                    "{} cannot be backgrounded",
                    cap.as_str()
                )))
                .await;
        }
        if pending.backgrounded {
            return Ok(());
        }
        // Marked only once the row is written: a failed write fails the turn
        // and leaves the call in the foreground, where a cancel still stops it.
        let (_, effects) = self.append(body).await?;
        if let Some(pending) = self.pending.get_mut(&effect) {
            pending.backgrounded = true;
        }
        self.emit_row(ServerFrame::ToolBackgrounded { effect })
            .await?;
        self.emit_waiting().await?;
        self.act(effects).await?;
        self.settle().await
    }

    /// Take on tools that became available since this session's table was
    /// built. Only when no tool call of this turn is still in flight, because
    /// a swap mid-call would change the tools under a running dispatch; only
    /// additive, because tools are never removed when a server goes down.
    async fn retool(&mut self) -> anyhow::Result<()> {
        let Some(retool) = self.retool.clone() else {
            return Ok(());
        };
        let generation = retool.generation();
        if generation <= self.generation {
            return Ok(());
        }
        if self.state.foreground != 0 || self.foreground_pending() {
            return Ok(());
        }
        // Recorded before the build, so a build that fails is logged once and
        // not retried on every message until the next change.
        self.generation = generation;
        let key = self.key;
        let built = match tokio::task::spawn_blocking(move || retool.build(key)).await {
            Ok(Ok(built)) => built,
            Ok(Err(e)) => {
                tracing::warn!(session = ?self.key.session, error = %e, "new tools could not be added");
                return Ok(());
            }
            Err(e) => {
                tracing::warn!(session = ?self.key.session, error = %e, "new tools could not be added");
                return Ok(());
            }
        };
        let had: std::collections::BTreeSet<String> = self
            .tools
            .registry()
            .iter()
            .map(|d| d.id.as_str().to_string())
            .collect();
        let mut added: Vec<String> = built
            .tools
            .registry()
            .iter()
            .map(|d| d.id.as_str().to_string())
            .filter(|name| !had.contains(name))
            .collect();
        if added.is_empty() {
            return Ok(());
        }
        added.sort();
        self.tools = built.tools;
        self.model = Arc::new(built.model);
        // A pinned prompt is frozen by contract. The tools still change under
        // it, and the notice below is how the model learns of them.
        if self.state.pin.is_none() {
            self.prompt = golem_core::prompt::FrozenPrompt::from_stored(&built.prompt);
        }
        let body = EventBody::ModelTextBlock {
            block: 0,
            text: Payload::inline_text(
                &format!("New tools are available: {}.", added.join(", ")),
                Class::Operational,
            ),
            source: EventSource::System,
            model: None,
        };
        let (id, _) = self.append(body.clone()).await?;
        if let Some(frame) = golem_core::project::conversation_frame(&body, id, self.disclose) {
            self.emit_row(frame).await?;
        }
        Ok(())
    }

    /// Whether this id-and-body pair is new, a retry, or a collision.
    ///
    /// Takes `&self`: recording the id belongs with the append that journals
    /// it, because [`Actor::new`] rebuilds `seen` from the journal and a set
    /// holding ids no row can account for would disagree with itself after a
    /// refold.
    fn admit(&self, id: ClientMsgId, body: &EventBody) -> Admission {
        match self.seen.get(&id) {
            None => Admission::Fresh,
            Some(prior) if *prior == body_digest(body) => Admission::Retry,
            Some(_) => Admission::Conflict,
        }
    }

    /// Tell the client its id already means something else.
    ///
    /// An answer rather than a drop: the client picked this id, it is the only
    /// party that can pick another, and it cannot do that without being told.
    async fn refuse_conflict(&self, id: ClientMsgId) -> anyhow::Result<()> {
        self.emit(ServerFrame::error(format!(
            "client_msg_id {:032x} already names a different message in this session; \
                 retry the same message with the same id, or send a new one with a new id",
            id.raw()
        )))
        .await
    }

    /// Act on the effects a fold produced.
    ///
    /// Effects sit in one [`VecDeque`]: newly produced effects join the back,
    /// so traversal is breadth-first, not depth-first. An `async fn` cannot
    /// call itself without boxing; the queue is the alternative to a boxed
    /// recursive future, not a stylistic choice.
    ///
    /// Journal row order is unchanged: [`Self::model_note`] still appends blocks
    /// in model response order before any queued [`Effect::Dispatch`] runs.
    /// The visible consequence is frame order: when one model turn interleaves
    /// [`ModelEvent::ToolUse`] and [`ModelEvent::Text`], the text [`ServerFrame::Token`]
    /// is emitted before [`ServerFrame::ToolStarted`] for that tool, because
    /// dispatch waits until the response's blocks are journaled.
    ///
    /// Breadth-first is not equivalent to depth-first globally — for example,
    /// a queued `Dispatch` runs before a later `CallModel` enqueued by
    /// [`Self::refuse`] — but that mix is unreachable with today's folds.
    async fn act(&mut self, effects: Vec<Effect>) -> anyhow::Result<()> {
        let mut queue = VecDeque::from(effects);
        while let Some(effect) = queue.pop_front() {
            match effect {
                Effect::CallModel { .. } => {
                    self.retool().await?;
                    self.call_model().await?;
                }
                Effect::Dispatch { request } => self.dispatch(&request, &mut queue).await?,
                Effect::EmitTerminal { disposition } => {
                    let counters = self.state.counters;
                    self.emit(ServerFrame::Terminal {
                        disposition,
                        counters,
                    })
                    .await?;
                }
                Effect::WithdrawMessages { messages } => {
                    let (_, more) = self
                        .append(EventBody::MessagesWithdrawn { messages })
                        .await?;
                    queue.extend(more);
                }
                Effect::UnloadTools {
                    tools,
                    last_used,
                    decision_seq,
                } => {
                    let tools_copy = tools.clone();
                    let last_used_copy = last_used.clone();
                    let (_, more) = self
                        .append(EventBody::ToolsUnloaded {
                            tools,
                            decision_seq: Some(decision_seq),
                        })
                        .await?;
                    if self.trace.is_on() {
                        let run = self.trace_run();
                        self.record_unload(
                            &tools_copy,
                            &last_used_copy,
                            self.state.seq,
                            run,
                            self.state.runs,
                        );
                    }
                    queue.extend(more);
                }
                Effect::Decline {
                    effect,
                    capability,
                    block,
                    why,
                } => {
                    self.decline(effect, capability, block, &why, &mut queue)
                        .await?;
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// The system prompt followed by the conversation so far, as turns.
    ///
    /// Built from the journal because the journal is the authority on what was
    /// said — the same reason `ask()` folds prior events before appending.
    /// No hydration and no quality snapshot; those live at higher tiers.
    ///
    /// Two things shape it beyond the rows themselves, and both are rows:
    /// what recall gave this session ([`EventBody::KnowledgeRecalled`],
    /// rendered right after the system prompt, wrapped by class) and the
    /// newest [`EventBody::Compaction`] boundary, before which settled rows
    /// render as reference lines the model can `expand` — see
    /// [`golem_core::window`]. Neither is a summary, so neither makes the
    /// prompt depend on a model's opinion of the session.
    ///
    /// Turns rather than one string, because a speaker written into text is a
    /// speaker anyone who controls the text can claim. This used to join
    /// everything with `\nuser:` and `\nassistant:` prefixes: models read the
    /// result as a transcript to continue and wrote their own `user:` lines,
    /// and the session dispatched real tool calls against turns nobody typed.
    /// Tool output is untrusted, so the same trick was available to any file
    /// or endpoint a capability could reach. See [`Turn`].
    fn transcript(&self, events: &[JournalEvent]) -> (Vec<Turn>, PromptSize) {
        let pending_calls: Vec<(EffectId, CapabilityId)> = self
            .pending
            .iter()
            .map(|(effect, p)| (effect.clone(), p.capability))
            .collect();
        let quality = (!self.state.signals.is_empty()).then(|| self.state.snapshot());
        golem_core::derive::project_turns(&golem_core::derive::ProjectInput {
            tenant_policy: self.tenant_policy.as_deref(),
            frozen: &self.prompt,
            events,
            pending_gated: &self.state.pending_gated,
            pending_calls: &pending_calls,
            attachments: &self.attachments,
            quality: quality.as_ref(),
            nonce: self.nonce,
            image_limits: golem_core::derive::ImageLimits {
                max_image_bytes: MAX_IMAGE_BYTES,
                max_images_sent: MAX_IMAGES_SENT,
                max_image_bytes_sent: MAX_IMAGE_BYTES_SENT,
            },
            window_limits: self.window,
        })
    }

    /// Harvest this session into its principal's store, if it has one.
    ///
    /// After a terminal, never mid-turn: a store written mid-turn is how a
    /// model ends up choosing what to remember. Off the actor's thread,
    /// because a store is a database. A failure costs the memory and not the
    /// session — the turn it would have remembered is already over and
    /// answered — so it is logged rather than raised.
    async fn remember(&self) {
        let Some(harvesting) = self.harvest.clone() else {
            return;
        };
        let events = match decoded(&self.journal, self.key) {
            Ok(events) => events,
            Err(e) => {
                tracing::warn!(session = ?self.key.session, error = %e, "harvest could not read the journal");
                return;
            }
        };
        let found = golem_core::knowledge::harvest::harvest(&events, &harvesting.limits);
        if found.is_empty() {
            return;
        }
        let key = self.key;
        let now = now_millis();
        let written = tokio::task::spawn_blocking(move || {
            let entries = found.entries.into_iter().map(|e| e.at(now)).collect();
            harvesting
                .store
                .harvest_personal(key.tenant, key.subject, entries)?;
            if found.edges.is_empty() {
                return Ok(());
            }
            harvesting
                .store
                .relate_personal(key.tenant, key.subject, found.edges)
        })
        .await;
        match written {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                tracing::warn!(session = ?self.key.session, error = %e, "harvest was not stored");
            }
            Err(e) => {
                tracing::warn!(session = ?self.key.session, error = %e, "harvest did not finish");
            }
        }
    }

    /// Start one model call, and return without waiting for it.
    ///
    /// The call runs on a blocking thread, because `ModelPort` is synchronous
    /// and the adapter that matters uses `reqwest::blocking`, and its answer
    /// comes back to [`Actor::run`] as a [`ModelNote`]. Meanwhile the actor
    /// serves its commands: a snapshot, a steer, and a Cancel are answered
    /// while the gateway is slow or the call is waiting to retry, rather than
    /// after. The state still has one writer — the answer is folded by this
    /// task like everything else.
    ///
    /// One call at a time, which the reducer assumes and this enforces: a
    /// call started while another is in flight replaces it, because the
    /// reducer only asks for a new one when it wants a newer prompt. Tool
    /// results wait in their channel until the answer is in (see
    /// [`Actor::run`]), so a result cannot open a second call either.
    ///
    /// The pool is finite — 512 threads by default — and a saturated pool is
    /// indistinguishable from a slow model from out here. So the *queue* is
    /// timed separately from the call: the job signals as its first act, and
    /// a job that has not started by the deadline is aborted and reported.
    async fn call_model(&mut self) -> anyhow::Result<()> {
        if let Some(old) = self.calling.take() {
            self.abandon(old, "replaced by a newer model call");
        }
        self.complete_pending_task_boundary().await?;
        let mut events = decoded(&self.journal, self.key)?;
        // Before the prompt is built and never inside one, so a boundary
        // moves between two model calls and the prompt either call saw is
        // exactly what its rows say.
        if let Some(limits) = self.window {
            if let Some(through) = window::boundary(&events, &limits) {
                let body = EventBody::Compaction { through };
                let (event_id, _) = self.append(body.clone()).await?;
                events.push(JournalEvent {
                    event_id,
                    key: self.key,
                    seq: self.state.seq,
                    epoch: EpochId::INITIAL,
                    fence: None,
                    injected_at_boundary: None,
                    timestamp_ms: self.last_timestamp.map(|(_, ts)| ts),
                    body,
                });
            }
            let quality = self.state.snapshot();
            if window::status_due(
                &events,
                self.state.newest_artifact.as_ref(),
                &quality,
                &limits,
            ) {
                let body = window::status(self.state.newest_artifact, quality, &events);
                let (event_id, _) = self.append(body.clone()).await?;
                events.push(JournalEvent {
                    event_id,
                    key: self.key,
                    seq: self.state.seq,
                    epoch: EpochId::INITIAL,
                    fence: None,
                    injected_at_boundary: None,
                    timestamp_ms: self.last_timestamp.map(|(_, ts)| ts),
                    body,
                });
            }
        }
        let (turns, size) = self.transcript(&events);
        self.prompt_size = size;
        tracing::debug!(
            session = ?self.key.session,
            turns = size.turns,
            prefix_bytes = size.prefix_bytes,
            references = size.references,
            reference_bytes = size.reference_bytes,
            verbatim_bytes = size.verbatim_bytes,
            total_bytes = size.total(),
            "prompt"
        );
        let offered: Vec<CapabilityId> = self
            .tools
            .specs()
            .iter()
            .map(|spec| spec.capability)
            .collect();
        let view = golem_core::model::ToolView::new(self.state.visible_tools(&offered))
            .with_session_nonce(self.nonce);
        let visible_tools = self
            .state
            .tool_search
            .is_some()
            .then(|| u32::try_from(view.visible.len()).unwrap_or(u32::MAX));
        let loaded_tools = self.state.tool_search.as_deref().map(|policy| {
            view.visible
                .iter()
                .filter(|tool| policy.is_deferred(**tool))
                .map(|tool| tool.as_str().to_string())
                .collect::<Vec<_>>()
        });
        let model = Arc::clone(&self.model);
        let call_seq = self.state.seq;
        let trace = self.trace.clone();
        let input = if trace.is_on() {
            crate::observe::prompt(&trace, &turns)
        } else {
            None
        };
        let model_name = self.model.name();
        let traced_model = model_name.clone();
        let key = self.key;
        let run = self.trace_run();
        let prompt_telemetry = crate::observe::PromptTelemetry {
            prompt_hash: (!self.prompt.is_empty()).then(|| self.prompt.hash()),
            policy_hash: self
                .tenant_policy
                .as_deref()
                .filter(|p| !p.trim().is_empty())
                .map(|p| golem_core::prompt::sha256_hex(p.as_bytes())),
            fragments: self.prompt.stats(),
        };
        let record: Box<Record> = Box::new(
            move |latency: std::time::Duration, answer: Result<&[ModelEvent], &Failed>| {
                if !trace.is_on() {
                    return;
                }
                let at = crate::observe::At {
                    key,
                    run,
                    seq: call_seq,
                    latency,
                };
                trace.record(crate::observe::generation(
                    &trace,
                    at,
                    traced_model.clone(),
                    input.clone(),
                    answer.map_err(Failed::traced),
                    visible_tools,
                    loaded_tools.clone(),
                    prompt_telemetry.clone(),
                ));
            },
        );
        self.calls += 1;
        let call = self.calls;
        let stop = Arc::new(Stop::new(call, self.model_tx.clone()));
        let watch = Arc::clone(&stop);
        let notes = self.model_tx.clone();
        let queue_deadline = self.queue_deadline;
        tokio::spawn(async move {
            let (started, queued) = tokio::sync::oneshot::channel();
            let job = tokio::task::spawn_blocking(move || {
                let _ = started.send(());
                let clock = std::time::Instant::now();
                let answer = model.complete_in(&turns, &view, &*watch);
                (answer, clock.elapsed())
            });
            let queue_wait = std::time::Instant::now();
            if tokio::time::timeout(queue_deadline, queued).await.is_err() {
                // Abort before it starts, so giving up does not leave a
                // request in flight that nobody will read.
                job.abort();
                let seconds = queue_deadline.as_secs_f32();
                let _ = notes.send(ModelNote::Lost {
                    call,
                    why: format!("model call gave up after {seconds:.1}s waiting for a thread"),
                    took: queue_wait.elapsed(),
                });
                return;
            }
            let running = std::time::Instant::now();
            let note = match job.await {
                Ok((answer, took)) => ModelNote::Answered { call, answer, took },
                // The blocking pool dropped the work or the adapter panicked.
                Err(join) => ModelNote::Lost {
                    call,
                    why: format!("model call failed: {join}"),
                    took: running.elapsed(),
                },
            };
            let _ = notes.send(note);
        });
        self.calling = Some(Calling {
            call,
            stop,
            started: std::time::Instant::now(),
            model_name,
            record,
        });
        Ok(())
    }

    /// Stop a model call nobody wants any more: wake it from any wait, and
    /// trace it as given up. Its answer, if one still arrives, is dropped.
    fn abandon(&self, calling: Calling, why: &str) {
        calling.stop.stop();
        let failed = Failed::internal(format!("abandoned: {why}"));
        (calling.record)(calling.started.elapsed(), Err(&failed));
    }

    /// What the model call in flight sent back. Notes from a call already
    /// abandoned are dropped.
    async fn model_note(&mut self, note: ModelNote) -> anyhow::Result<()> {
        let current = self.calling.as_ref().map(|c| c.call);
        if Some(note.call()) != current {
            return Ok(());
        }
        let calling = match note {
            ModelNote::Retrying { retry, .. } => {
                return self
                    .emit(ServerFrame::Retrying {
                        code: retry.code,
                        attempt: retry.attempt,
                        of: retry.of,
                        wait_ms: u64::try_from(retry.wait.as_millis()).unwrap_or(u64::MAX),
                    })
                    .await;
            }
            ModelNote::Answered { .. } | ModelNote::Lost { .. } => self.calling.take(),
        };
        let Some(calling) = calling else {
            return Ok(());
        };
        // Clear previous call's usage for every finished/failed current call so
        // snapshots never report stale counters from an earlier completion.
        self.last_usage = None;
        // A failure here ends the turn, not the session: one 503 in the
        // middle of a conversation must not drop the actor.
        let response = match note {
            ModelNote::Answered {
                answer: Ok(response),
                took,
                ..
            } => {
                (calling.record)(took, Ok(&response));
                response
            }
            ModelNote::Answered {
                answer: Err(e),
                took,
                ..
            } => {
                let failed = Failed::of(&e);
                (calling.record)(took, Err(&failed));
                self.model_failed(&failed, failure_note(&e)).await?;
                return self.settle().await;
            }
            ModelNote::Lost { why, took, .. } => {
                let failed = Failed::internal(why);
                (calling.record)(took, Err(&failed));
                self.model_failed(&failed, OUTAGE_NOTE).await?;
                return self.settle().await;
            }
            ModelNote::Retrying { .. } => return Ok(()),
        };
        let model_name = calling.model_name;
        let mut queue = VecDeque::new();
        let mut block = 0u32;
        for event in response {
            match event {
                ModelEvent::Text { text } => {
                    // Effects discarded, as `simple::Agent` does: folding a
                    // text block opens nothing, and acting on a boundary from
                    // inside a model call would re-enter this function.
                    self.append(EventBody::ModelTextBlock {
                        block,
                        text: Payload::inline_text(&text, Class::Operational),
                        source: EventSource::Model,
                        model: model_name.clone(),
                    })
                    .await?;
                    self.emit_row(ServerFrame::Token { text }).await?;
                    block = block.saturating_add(1);
                }
                ModelEvent::ToolUse {
                    capability, args, ..
                } => {
                    let effect = EffectId::new(
                        self.key.session,
                        EpochId::INITIAL,
                        self.state.seq.next(),
                        EffectPath::root(block),
                    );
                    // What this tier believes the call site to be. The reducer
                    // joins it with the session label rather than taking it,
                    // so this can tighten and never launder.
                    let pc_label = FlowLabel::new(Class::Operational, self.state.flow.trust);
                    let (_, effects) = self
                        .append(EventBody::ToolCall {
                            effect,
                            capability,
                            block: BlockIndex::from_raw(block),
                            args,
                            pc_label,
                        })
                        .await?;
                    queue.extend(effects);
                    block = block.saturating_add(1);
                }
                ModelEvent::Usage(usage) => {
                    self.last_usage = Some(usage);
                }
                ModelEvent::End => {}
            }
        }
        self.act(Vec::from(queue)).await?;
        self.settle().await
    }

    /// Deferred tools this session's model cannot call right now.
    fn hidden_tools(&self) -> BTreeSet<CapabilityId> {
        let Some(policy) = self.state.tool_search.as_deref() else {
            return BTreeSet::new();
        };
        self.tools
            .registry()
            .iter()
            .map(|d| d.id)
            .filter(|t| policy.is_deferred(*t) && !self.state.loaded.contains_key(t))
            .collect()
    }

    /// Gate now, run or hold later.
    ///
    /// `capabilities::dispatch` cannot be reused because it calls the port
    /// synchronously. It splits cleanly: `Registry::gate` and `stamp` are both
    /// public, so this reuses the gate decision and the label stamping and
    /// supplies only the execution in between.
    async fn dispatch(
        &mut self,
        request: &DispatchRequest,
        queue: &mut VecDeque<Effect>,
    ) -> anyhow::Result<()> {
        let decl =
            match self
                .tools
                .registry()
                .gate(request, self.state.revoked, self.tools.policy())
            {
                Ok((decl, gate)) => match gate {
                    Gate::Allow => decl.clone(),
                    Gate::Refuse(why) => {
                        return self.refuse(request, why.why(), queue).await;
                    }
                    Gate::Ask(mode) => return self.hold(request, mode, queue).await,
                },
                Err(_) => {
                    return self
                        .refuse(request, "refused: no such capability is registered.", queue)
                        .await
                }
            };
        let Some(tool) = self.tools.get(request.capability) else {
            return self.refuse(request, "no adapter", queue).await;
        };
        // Refused rather than dispatched, because telling the model not to do
        // this is not the same as it not happening. The transcript says what
        // is already running and says not to start it again, and a live model
        // still did — it had just announced it would run the suite, and after
        // backgrounding opened the next turn it ran a second one. Prose is
        // advice; this is the part that holds.
        //
        // Matched on arguments too, so two searches for different things stay
        // two calls. Only a call identical to one already in flight is a
        // duplicate, and only that is refused.
        if let Some(running) = self
            .pending
            .values()
            .find(|p| p.capability == request.capability && p.args == request.args)
        {
            let why = if running.backgrounded {
                "already running in the background; its result will arrive"
            } else {
                "already running; its result will arrive"
            };
            return self.refuse(request, why, queue).await;
        }

        if let Some(device) = decl.device {
            return self.ask_device(request, decl, device, queue).await;
        }

        // Identity and budget are minted here rather than inside the tool.
        // A tool that appended to this journal would be a second writer
        // racing the actor for `next_id` and the fence, and a tool that chose
        // its own child id would be choosing who it can address.
        let grant = match self.reserve(request, queue).await? {
            Reservation::NotDelegating => None,
            Reservation::Granted(grant) => Some(grant),
            Reservation::Refused => return Ok(()),
        };

        let progress = grant
            .as_ref()
            .map(|_| crate::tools::Progress::new(request.effect.clone(), self.progress_tx.clone()));
        let control = CallControl::new(self.hidden_tools());
        let call = AsyncCall {
            request: request.clone(),
            scope: self.scope.clone(),
            grant,
            progress,
            control: control.clone(),
        };
        let effect = request.effect.clone();
        let run = self.trace_run();
        let queued = match decl.serial.clone().filter(|group| self.serial_busy(group)) {
            Some(group) => {
                self.serial.entry(group).or_default().push_back(Queued {
                    tool,
                    call,
                    effect: effect.clone(),
                });
                true
            }
            None => {
                spawn_tool(tool, call, effect.clone(), self.done_tx.clone());
                false
            }
        };

        let args_class = self.args_flow_class.join(request.pc_label.class);
        self.pending.insert(
            effect,
            Pending {
                capability: request.capability,
                block: request.block,
                decl,
                backgrounded: false,
                args: request.args.clone(),
                args_class,
                started: std::time::Instant::now(),
                progress: None,
                run,
                queued,
                device: None,
                control,
            },
        );
        self.emit(ServerFrame::ToolStarted {
            effect: request.effect.clone(),
            capability: request.capability,
        })
        .await?;
        self.emit_waiting().await
    }

    /// Send a device call to a client that can run it, or answer it as
    /// failed when no connection can.
    async fn ask_device(
        &mut self,
        request: &DispatchRequest,
        decl: CapabilityDecl,
        device: Device,
        queue: &mut VecDeque<Effect>,
    ) -> anyhow::Result<()> {
        // Prunes closed connections, and moves any call one of them held.
        self.reroute();
        if !self.links.any_can(request.capability) {
            let why = format!(
                "no connected client can run {}",
                request.capability.as_str()
            );
            return self.refuse(request, &why, queue).await;
        }
        let run = self.trace_run();
        let call = OpenCall {
            effect: request.effect.clone(),
            capability: request.capability,
            args: request.args.clone(),
            block: request.block,
            trust: request.pc_label.trust,
        };
        self.open_device_call(call, decl, device, false, run);
        self.emit(ServerFrame::ToolStarted {
            effect: request.effect.clone(),
            capability: request.capability,
        })
        .await?;
        self.emit_waiting().await
    }

    /// Hold a device call open, start its clock, and send it wherever it can
    /// go now.
    fn open_device_call(
        &mut self,
        call: OpenCall,
        decl: CapabilityDecl,
        device: Device,
        backgrounded: bool,
        run: Seq,
    ) {
        let timer = device.timeout_ms.map(|ms| self.time_out(&call, ms));
        let args_class = self.args_flow_class;
        self.pending.insert(
            call.effect,
            Pending {
                capability: call.capability,
                block: call.block,
                decl,
                backgrounded,
                args: call.args,
                args_class,
                started: std::time::Instant::now(),
                run,
                progress: None,
                queued: false,
                device: Some(DeviceCall {
                    route: device.route,
                    asked: BTreeSet::new(),
                    timer,
                }),
                control: CallControl::default(),
            },
        );
        self.reroute();
    }

    /// Answer a device call as failed once `ms` pass, unless it is answered
    /// first.
    fn time_out(&self, call: &OpenCall, ms: u64) -> tokio::task::AbortHandle {
        let done = self.done_tx.clone();
        let effect = call.effect.clone();
        let why = format!(
            "no device answered {} within {ms} ms",
            call.capability.as_str()
        );
        let result = device_failure(effect.clone(), call.capability, call.block, &why);
        tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(ms)).await;
            let _ = done.send(Done { effect, result }).await;
        })
        .abort_handle()
    }

    /// Send one open device call wherever it should be now.
    ///
    /// A connection that cannot take the frame is treated as gone and
    /// removed. Returns whether that happened: the lost connection may have
    /// held other calls, so only [`Self::reroute`] calls this.
    fn route_device(&mut self, effect: &EffectId) -> bool {
        // Answered, and waiting behind an earlier block to be journaled.
        if self.ready.iter().any(|d| &d.effect == effect) {
            return false;
        }
        let Some(pending) = self.pending.get_mut(effect) else {
            return false;
        };
        let Some(call) = pending.device.as_mut() else {
            return false;
        };
        let targets = self
            .links
            .route(pending.capability, call.route, &mut call.asked);
        let frame = ServerFrame::RunOnDevice {
            effect: effect.clone(),
            capability: pending.capability,
            args: pending.args.clone(),
        };
        let mut lost = Vec::new();
        for id in targets {
            let env = Envelope {
                session: self.key,
                seq: self.state.seq,
                index: 0,
                timestamp_ms: Some(now_millis().raw()),
                frame: frame.clone(),
            };
            if !self.links.send(id, env) {
                lost.push(id);
            }
        }
        for id in &lost {
            self.links.remove(*id);
        }
        !lost.is_empty()
    }

    /// Route every open device call again, after the connections, or what
    /// one of them can run, changed.
    ///
    /// Repeats while a pass loses a connection, since a call routed earlier
    /// in the pass may have been pinned to it. Each repeat removes one, so
    /// this ends.
    fn reroute(&mut self) {
        loop {
            self.links.prune();
            let open: Vec<EffectId> = self
                .pending
                .iter()
                .filter(|(_, p)| p.device.is_some())
                .map(|(effect, _)| effect.clone())
                .collect();
            let mut lost = false;
            for effect in open {
                lost |= self.route_device(&effect);
            }
            if !lost {
                return;
            }
        }
    }

    /// Refuse a frame one connection sent, telling that connection alone.
    fn refuse_on(&mut self, connection: ConnectionId, message: String) {
        let env = Envelope {
            session: self.key,
            seq: self.state.seq,
            index: 0,
            timestamp_ms: Some(now_millis().raw()),
            frame: ServerFrame::error(message),
        };
        if !self.links.send(connection, env) {
            self.links.remove(connection);
            self.reroute();
        }
    }

    /// Take a device's answer to a call it was sent, or tell it why not.
    async fn device_answer(
        &mut self,
        connection: ConnectionId,
        effect: EffectId,
        ok: bool,
        result: serde_json::Value,
    ) -> anyhow::Result<()> {
        let answered = self.ready.iter().any(|d| d.effect == effect);
        let why = match self.pending.get(&effect) {
            None => Some("no call is open for that effect".to_string()),
            Some(p) => match &p.device {
                None => Some(format!("{} is not run on a device", p.capability.as_str())),
                Some(_) if answered => Some("that call was already answered".to_string()),
                Some(call) => crate::device::device_answer_refusal(
                    p.capability,
                    connection,
                    &call.asked,
                    self.links.lists(connection, p.capability),
                ),
            },
        };
        if let Some(message) = why {
            self.refuse_on(connection, message);
            return Ok(());
        }
        let Some(pending) = self.pending.get(&effect) else {
            return Ok(());
        };
        let result = CapabilityResult {
            effect: effect.clone(),
            capability: pending.capability,
            outcome: if ok { Outcome::Ok } else { Outcome::Failed },
            payload: Payload::inline_text(&device_text(result), Class::Operational),
            classification: Class::Operational,
            // Whatever the declaration says: the device is outside the harness.
            trust: Trust::Untrusted,
            subtree: None,
            block: pending.block,
        };
        self.completed(Done { effect, result }).await
    }

    /// Answer every device call the drain would wait on, since a device may
    /// never answer. Backgrounded ones carry on, as a backgrounded server
    /// tool does.
    async fn cancel_device_calls(&mut self) -> anyhow::Result<()> {
        let cancelled: Vec<Done> = self
            .pending
            .iter()
            .filter(|(effect, p)| {
                p.device.is_some()
                    && !p.backgrounded
                    && !self.ready.iter().any(|d| &d.effect == *effect)
            })
            .map(|(effect, p)| Done {
                effect: effect.clone(),
                result: device_failure(
                    effect.clone(),
                    p.capability,
                    p.block,
                    "cancelled before a device answered",
                ),
            })
            .collect();
        self.ready.extend(cancelled);
        while let Some(next) = self.take_next_in_order() {
            self.journal_result(next).await?;
        }
        Ok(())
    }

    /// Hold open again every device call the journal still owes an answer.
    ///
    /// `reducer::resume` leaves open calls alone, because a server handler's
    /// task died with the last process. A device call did not: the device may
    /// still hold it. Never failed fast, because right after a restart no
    /// client has reconnected yet.
    fn reopen_device_calls(&mut self) {
        let open: Vec<(OpenCall, CapabilityDecl, Device)> = self
            .state
            .calls
            .values()
            .filter(|call| {
                !self
                    .state
                    .gates
                    .values()
                    .any(|gate| gate.call.effect == call.effect)
            })
            .filter_map(|call| {
                let decl = self.tools.registry().get(call.capability)?.clone();
                let device = decl.device?;
                Some((call.clone(), decl, device))
            })
            .collect();
        // Not `trace_run`: an idle session has no run, and adopting one here
        // would name the next run after the one that ended.
        let run = self.run_origin.unwrap_or(self.state.seq);
        for (call, decl, device) in open {
            let backgrounded = self.state.is_backgrounded(&call.effect);
            self.open_device_call(call, decl, device, backgrounded, run);
        }
    }

    /// End the turn after the model could not answer, and say so.
    ///
    /// The turn has to be closed, not just reported: the reducer starts a run
    /// only from `Phase::Idle`, so leaving the phase `Running` after a failed
    /// call would make every later message refuse to start for the rest of
    /// the session. `Abandoned { Fault }` rather than `Achieved` because
    /// nothing was achieved, and a journal that recorded a gateway outage as
    /// success would be lying to whatever reads it later.
    ///
    /// `note` is journaled in the harness's voice ahead of the terminal, so
    /// the next turn's prompt says what happened. Without it the model sees
    /// its own last call and then the person asking why it failed, and has
    /// to guess: asked "why did the model stop?", it explained a Rust type.
    async fn model_failed(&mut self, failed: &Failed, note: &str) -> anyhow::Result<()> {
        if self.state.phase == Phase::Running {
            let body = EventBody::ModelTextBlock {
                block: 0,
                text: Payload::inline_text(note, Class::Operational),
                source: EventSource::System,
                model: None,
            };
            let (id, _) = self.append(body.clone()).await?;
            if let Some(frame) = golem_core::project::conversation_frame(&body, id, self.disclose) {
                self.emit_row(frame).await?;
            }
        }
        self.fail_turn(
            &format!("model failed: {}", failed.message),
            failed.code,
            failed.attempts,
        )
        .await
    }

    /// Report a failure and close the turn it happened in.
    ///
    /// Separate from [`Self::model_failed`] because the model is not the only
    /// thing that can fail mid-turn, and an operator reading "model failed"
    /// about a busy database would go looking in the wrong place.
    ///
    /// The terminal row is only written while a run is open. Appending one in
    /// `Phase::Idle` would record the end of a turn that never began, and the
    /// failure it is reporting is why: an append that was refused folded
    /// nothing, so the run the message would have opened does not exist.
    async fn fail_turn(
        &mut self,
        why: &str,
        code: ErrorCode,
        attempts: Option<u32>,
    ) -> anyhow::Result<()> {
        self.emit(ServerFrame::Error {
            message: why.to_string(),
            code: Some(code),
            attempts,
        })
        .await?;
        if self.state.phase != Phase::Running {
            return Ok(());
        }
        let counters = self.state.counters;
        let disposition = Terminal::Abandoned {
            cause: AbandonCause::Fault,
        };
        self.append(EventBody::Terminal {
            disposition: disposition.clone(),
            counters,
        })
        .await?;
        self.remember().await;
        self.emit_row(ServerFrame::Terminal {
            disposition,
            counters,
        })
        .await
    }

    /// Mint a sub agent identity and reserve its budget, for a delegation.
    ///
    /// The reservation is journaled *before* the call is spawned, which is
    /// the whole point of R12: a reservation written afterwards is not a
    /// reservation, because a replica that took over in between would find a
    /// sub agent nobody had budgeted for.
    async fn reserve(
        &mut self,
        request: &DispatchRequest,
        queue: &mut VecDeque<Effect>,
    ) -> anyhow::Result<Reservation> {
        if request.capability != CapabilityId::Delegate {
            return Ok(Reservation::NotDelegating);
        }
        let in_flight = self
            .pending
            .values()
            .filter(|p| p.capability == CapabilityId::Delegate)
            .count();
        if in_flight >= self.max_delegations as usize {
            self.refuse(
                request,
                "too many sub agents already running; wait for one to report",
                queue,
            )
            .await?;
            return Ok(Reservation::Refused);
        }
        self.children_minted = self.children_minted.saturating_add(1);
        let child = SessionId::from_raw(
            self.key
                .session
                .raw()
                .wrapping_mul(1_000_000)
                .wrapping_add(u128::from(self.children_minted)),
        );
        let hint = ChildHint::from_raw(u128::from(self.children_minted));
        let allowance = self.child_allowance;
        let (_, effects) = self
            .append(EventBody::BudgetReserved {
                child_hint: hint,
                allowance,
            })
            .await?;
        queue.extend(effects);
        Ok(Reservation::Granted(Grant {
            child,
            hint,
            allowance,
            trace: self.trace.child(golem_core::trace::TraceOrigin {
                session: self.key,
                seq: request.effect.seq,
            }),
        }))
    }

    /// Put a held call to the principal, or let auto mode answer it.
    ///
    /// The gate id is the `ToolCall` row's seq, which is unique per call in
    /// the session and is the same on every refold.
    async fn hold(
        &mut self,
        request: &DispatchRequest,
        mode: Approval,
        queue: &mut VecDeque<Effect>,
    ) -> anyhow::Result<()> {
        let gate_id = GateId::from_raw(u128::from(request.effect.seq.raw()));
        let offers = self
            .tools
            .registry()
            .get(request.capability)
            .map_or_else(Vec::new, |d| {
                grants::offers(d, &request.args, self.tools.policy())
            });
        let (_, effects) = self
            .append(EventBody::ApprovalRequired {
                gate_id,
                effect: request.effect.clone(),
                capability: request.capability,
                mode,
                offers: Some(offers.clone()),
            })
            .await?;
        let args_class = self.args_flow_class.join(request.pc_label.class);
        let (args, args_withheld, emitted_offers) = if args_class.exceeds(self.disclose.content) {
            (
                serde_json::Value::Null,
                Some(golem_core::protocol::Withholding::AboveCeiling),
                Vec::new(),
            )
        } else {
            (request.args.clone(), None, offers.clone())
        };
        self.emit_row(ServerFrame::ApprovalRequired {
            gate_id,
            effect: request.effect.clone(),
            capability: request.capability,
            args,
            args_withheld,
            offers: emitted_offers,
        })
        .await?;
        queue.extend(effects);
        if self.state.gates.get(&gate_id.raw()).is_some_and(|g| g.auto) {
            let by = match self.state.covering(request.capability, &offers) {
                Some(Remember::Scope(scope)) => Approver::Grant {
                    scope: scope.clone(),
                },
                _ => Approver::AutoMode,
            };
            self.decide(
                gate_id,
                true,
                None,
                None,
                by,
                harness_msg_id("auto", gate_id),
                queue,
            )
            .await?;
        }
        Ok(())
    }

    /// Journal an answer to an open gate and queue what it releases.
    ///
    /// The setting is checked again here, because a restart under narrower
    /// config can land between the gate and the answer. An approval the
    /// current config would not have asked for is still journaled, so the
    /// principal's answer is on record, but the held call is refused instead
    /// of run.
    #[allow(clippy::too_many_arguments)]
    async fn decide(
        &mut self,
        gate_id: GateId,
        approved: bool,
        note: Option<String>,
        remember: Option<Remember>,
        by: Approver,
        client_msg_id: ClientMsgId,
        queue: &mut VecDeque<Effect>,
    ) -> anyhow::Result<()> {
        let Some(gate) = self.state.gates.get(&gate_id.raw()).cloned() else {
            return Ok(());
        };
        let held = gate.call.effect;
        let (withdrawn, why) = {
            let decl = self.tools.registry().get(gate.call.capability);
            let withdrawn = approved
                && decl.is_none_or(|d| self.tools.policy().effective(d) == Approval::Refuse);
            let why = if decl.is_some_and(|d| d.scope.is_some()) {
                Decision::RefuseUngranted
            } else {
                Decision::RefuseUntrustedControl
            };
            (withdrawn, why)
        };
        let body = EventBody::Approval {
            gate_id,
            approved,
            note,
            remember,
            by: by.clone(),
            client_msg_id,
        };
        let (_, effects) = self.append(body).await?;
        self.emit_row(ServerFrame::ApprovalDecided {
            gate_id,
            approved,
            by,
        })
        .await?;
        for effect in effects {
            match effect {
                Effect::Dispatch { request } if withdrawn && request.effect == held => {
                    self.refuse(&request, why.why(), queue).await?;
                }
                other => queue.push_back(other),
            }
        }
        Ok(())
    }

    /// What a yes to `gate` may remember under the config in force now.
    fn offers_now(&self, gate: &OpenGate) -> Vec<Remember> {
        self.tools
            .registry()
            .get(gate.call.capability)
            .map_or_else(Vec::new, |d| {
                grants::offers(d, &gate.call.args, self.tools.policy())
            })
    }

    /// Tell the client which remembered scopes still answer gates.
    ///
    /// Filtered by the config in force, so a restart under a lower ceiling
    /// stops listing a grant even though its row stands.
    async fn emit_grants(&self) -> anyhow::Result<()> {
        let registry = self.tools.registry();
        let policy = self.tools.policy();
        let grants: Vec<HeldGrant> = self
            .state
            .grants
            .iter()
            .filter(|(capability, scope)| {
                registry
                    .get(*capability)
                    .is_some_and(|d| scope.level() <= policy.ceiling(d))
            })
            .map(|(capability, scope)| HeldGrant {
                capability: *capability,
                scope: scope.clone(),
            })
            .collect();
        self.emit(ServerFrame::Grants { grants }).await
    }

    fn offers_auto(&self, capability: CapabilityId) -> bool {
        self.tools
            .registry()
            .get(capability)
            .is_some_and(|d| self.tools.policy().ceiling(d) == GrantLevel::Tool)
    }

    /// Tell the client which capabilities auto mode answers for.
    ///
    /// Filtered by the config in force, so a restart that narrowed a
    /// capability stops reporting it even though its `AutoApprove` row
    /// stands.
    async fn emit_auto_approved(&self) -> anyhow::Result<()> {
        let capabilities: Vec<CapabilityId> = self
            .state
            .auto_approve
            .iter()
            .copied()
            .filter(|c| self.offers_auto(*c))
            .collect();
        self.emit(ServerFrame::AutoApproved { capabilities }).await
    }

    /// Answer a held call with a failed result naming why it did not run.
    ///
    /// A note is the principal's own words, so it carries their class.
    async fn decline(
        &mut self,
        effect: EffectId,
        capability: CapabilityId,
        block: BlockIndex,
        why: &Declined,
        queue: &mut VecDeque<Effect>,
    ) -> anyhow::Result<()> {
        let class = match why {
            Declined::Principal { note: Some(_) } => Class::CustomerContent,
            _ => Class::Operational,
        };
        let (_, effects) = self
            .append(EventBody::CapabilityResult {
                effect,
                capability,
                outcome: Outcome::Failed,
                payload: Payload::inline_text(&why.text(), class),
                classification: class,
                trust: Trust::Trusted,
                subtree: None,
                loads: Vec::new(),
                block,
                refused: true,
            })
            .await?;
        queue.extend(effects);
        Ok(())
    }

    /// Journal a refusal as a Failed result, so the call is still answered.
    async fn refuse(
        &mut self,
        request: &DispatchRequest,
        why: &str,
        queue: &mut VecDeque<Effect>,
    ) -> anyhow::Result<()> {
        let result = CapabilityResult {
            effect: request.effect.clone(),
            capability: request.capability,
            outcome: Outcome::Failed,
            payload: Payload::inline_text(why, Class::Operational),
            classification: Class::Operational,
            trust: Trust::Trusted,
            subtree: None,
            block: request.block,
        };
        if self.trace.is_on() {
            let args_class = self
                .tools
                .registry()
                .get(request.capability)
                .map(|decl| decl.classification)
                .unwrap_or(Class::Operational);
            let at = crate::observe::At {
                key: self.key,
                run: self.trace_run(),
                seq: result.effect.seq,
                latency: std::time::Duration::ZERO,
            };
            self.trace.record(crate::observe::span(
                &self.trace,
                at,
                &request.args,
                &result,
                args_class,
                None,
                Vec::new(),
            ));
        }
        let (_, effects) = self
            .append(EventBody::CapabilityResult {
                effect: result.effect,
                capability: result.capability,
                outcome: result.outcome,
                payload: result.payload,
                classification: result.classification,
                trust: result.trust,
                subtree: result.subtree,
                loads: Vec::new(),
                block: result.block,
                refused: true,
            })
            .await?;
        queue.extend(effects);
        Ok(())
    }

    /// A tool reported back. Journal it, and anything it unblocks.
    async fn completed(&mut self, done: Done) -> anyhow::Result<()> {
        // A device call's timer races its answer, so the second to land
        // finds the call closed or already queued.
        if !self.pending.contains_key(&done.effect)
            || self.ready.iter().any(|d| d.effect == done.effect)
        {
            return Ok(());
        }
        self.ready.push(done);
        self.release_serial();
        while let Some(next) = self.take_next_in_order() {
            self.journal_result(next).await?;
        }
        self.settle().await
    }

    /// Whether a call in `group` is running, or waiting to.
    ///
    /// A call whose result is in `ready` has finished: only its journaling
    /// waits, on an earlier block, and the next call may start.
    fn serial_busy(&self, group: &str) -> bool {
        self.pending.iter().any(|(effect, p)| {
            p.decl.serial.as_deref() == Some(group)
                && !self.ready.iter().any(|d| &d.effect == effect)
        })
    }

    /// Answer every queued serial call once the turn drains, and journal
    /// whatever that frees.
    async fn drain_serial(&mut self) -> anyhow::Result<()> {
        if self.state.phase != Phase::Draining || self.serial.is_empty() {
            return Ok(());
        }
        self.release_serial();
        while let Some(next) = self.take_next_in_order() {
            self.journal_result(next).await?;
        }
        Ok(())
    }

    /// Start the next queued call in every serial group that has come free.
    ///
    /// While the turn drains — cancelled or redirected — every queued call is
    /// answered as not started instead, without waiting for its group to come
    /// free: the call ahead of it may have been backgrounded, and the turn
    /// must not end on that call's schedule. Running calls are left to finish
    /// because nothing here can stop them; a call that has not begun can
    /// still not begin.
    fn release_serial(&mut self) {
        let draining = self.state.phase == Phase::Draining;
        let groups: Vec<String> = self.serial.keys().cloned().collect();
        for group in groups {
            while draining || !self.serial_running(&group) {
                let Some(next) = self.serial.get_mut(&group).and_then(VecDeque::pop_front) else {
                    break;
                };
                let Some(pending) = self.pending.get_mut(&next.effect) else {
                    continue;
                };
                if draining {
                    self.ready.push(Done {
                        result: not_started(&next.effect, pending.capability),
                        effect: next.effect,
                    });
                    continue;
                }
                pending.queued = false;
                pending.started = std::time::Instant::now();
                spawn_tool(next.tool, next.call, next.effect, self.done_tx.clone());
            }
            if self.serial.get(&group).is_some_and(VecDeque::is_empty) {
                self.serial.remove(&group);
            }
        }
    }

    /// Whether a call in `group` has started and not finished.
    fn serial_running(&self, group: &str) -> bool {
        self.pending.iter().any(|(effect, p)| {
            p.decl.serial.as_deref() == Some(group)
                && !p.queued
                && !self.ready.iter().any(|d| &d.effect == effect)
        })
    }

    /// The buffered completion whose block is next, or `None` while an
    /// earlier foreground block is still running.
    ///
    /// Two passes with `u32` locals rather than iterator chains: `BlockIndex`
    /// is not `Ord`, and a chain reading `self.ready` inside a closure over
    /// `self.pending` does not borrow-check.
    fn take_next_in_order(&mut self) -> Option<Done> {
        // Lowest foreground block that has not reported back yet.
        let mut blocking: Option<u32> = None;
        for (effect, pending) in &self.pending {
            if pending.backgrounded || self.ready.iter().any(|d| &d.effect == effect) {
                continue;
            }
            let block = pending.block.raw();
            if blocking.is_none_or(|b| block < b) {
                blocking = Some(block);
            }
        }
        // Lowest block among completions waiting to be journaled.
        let mut best: Option<(usize, u32)> = None;
        for (i, done) in self.ready.iter().enumerate() {
            let Some(pending) = self.pending.get(&done.effect) else {
                continue;
            };
            let block = pending.block.raw();
            if best.is_none_or(|(_, b)| block < b) {
                best = Some((i, block));
            }
        }
        let (index, block) = best?;
        match blocking {
            Some(b) if b < block => None,
            _ => Some(self.ready.remove(index)),
        }
    }

    /// Journal one finished tool call and fold the result.
    async fn journal_result(&mut self, done: Done) -> anyhow::Result<()> {
        let Some(pending) = self.pending.remove(&done.effect) else {
            return Ok(());
        };
        if let Some(timer) = pending.device.as_ref().and_then(|call| call.timer.as_ref()) {
            timer.abort();
        }
        // The correlation fields come from what was dispatched, never from
        // what the tool returned. A tool that answered for another effect
        // would otherwise resolve a call it was never given.
        let correlated = CapabilityResult {
            effect: done.effect.clone(),
            capability: pending.capability,
            block: pending.block,
            ..done.result
        };
        // A call the turn stopped before it began produced nothing to label
        // or police. Its answer is the harness's own, journaled Operational
        // and Trusted as a refusal is, so the model reads why it did not run.
        let never_ran = pending.queued;
        let result = if never_ran {
            correlated
        } else {
            stamp(&pending.decl, correlated)
        };
        // The reference-only contract on `Tools::add_sensitive`, enforced
        // where it can actually be enforced. That method registers a closure;
        // the shape of what the closure *returns* is only knowable here. A
        // capability floored above `Operational` answers into the journal by
        // reference precisely so the bytes never reach the model's prompt —
        // an inline payload would journal a private record or customer ledger
        // as readable text and quietly undo the guarantee.
        //
        // Failed rather than downgraded or panicked: the call still gets an
        // answer, the model is told the tool misbehaved, and the regulated
        // bytes are dropped instead of written somewhere they do not belong.
        //
        // The declaration's classification is the whole signal: registration
        // refuses a class below the capability's floor
        // (`RegistrationError::BelowClassFloor`), so `pending.decl`'s
        // classification is already at least as high as any floor a built-in
        // ships. `add_declared` can also raise it further with a
        // `DeclBuilder`, and `stamp` has already joined that declared class
        // onto the result above, so checking only a hardcoded per-id floor
        // would wave an inline `Sensitive` answer straight through — the
        // stamped classification is checked instead.
        // Taken before the rewrite below. That rewrite journals an
        // Operational failure, and the arguments still belong to the
        // capability that was called.
        let args_class = pending.decl.classification.join(result.classification);
        let result = if !never_ran
            && args_class > Class::Operational
            && !matches!(result.payload, Payload::Ref(_))
        {
            CapabilityResult {
                outcome: Outcome::Failed,
                payload: Payload::inline_text(
                    "sensitive capability returned an inline payload; a \
                     result classified above Operational must answer by \
                     reference",
                    Class::Operational,
                ),
                classification: Class::Operational,
                trust: Trust::Trusted,
                subtree: None,
                ..result
            }
        } else {
            result
        };
        // An `expand` result carries only the canonicalized request JSON; its
        // content is resolved from the journal at projection time. Stamp the
        // joined flow label of the resolved targets onto the journaled result
        // so expanding an untrusted row or an untrusted knowledge entry
        // re-taints the session rather than laundering taint. Fail closed if
        // the journal cannot be read or the expansion cannot be parsed, so an
        // unverified `Outcome::Ok` expand can never be journaled with
        // `Trust::Trusted`.
        let result = if result.capability == CapabilityId::Expand && result.outcome == Outcome::Ok {
            let resolved = if pending.backgrounded {
                Err("expand cannot be backgrounded".to_string())
            } else {
                result
                    .payload
                    .as_text()
                    .and_then(window::parse_expansion)
                    .ok_or_else(|| "invalid expand payload".to_string())
                    .and_then(|exp| {
                        let events = decoded(&self.journal, self.key)
                            .map_err(|e| format!("failed to verify expand flow label: {e}"))?;
                        if let Some(pending_seq) = window::pending_expand_target(&events, &exp) {
                            return Err(format!(
                                "cannot expand pending call r:{} until it settles",
                                pending_seq.raw()
                            ));
                        }
                        Ok(window::expansion_flow(&events, &exp))
                    })
            };
            match resolved {
                Ok(flow) => CapabilityResult {
                    classification: result.classification.join(flow.class),
                    trust: result.trust.join(flow.trust),
                    ..result
                },
                Err(why) => CapabilityResult {
                    outcome: Outcome::Failed,
                    payload: Payload::inline_text(&why, Class::Operational),
                    classification: Class::Operational,
                    trust: Trust::Trusted,
                    subtree: None,
                    ..result
                },
            }
        } else {
            result
        };
        // A successful `fold_context` advances the compaction boundary past
        // every settled row strictly before its `ToolCall`, keeping the fold's
        // own call/result verbatim as the boundary note. Persist the
        // `Compaction` row BEFORE journaling `Outcome::Ok` and stamp the
        // persisted `through` seq into the fold result JSON so success is never
        // journaled without its boundary and `render_fold_result` attributes
        // compactions unambiguously.
        let result =
            if result.capability == CapabilityId::FoldContext && result.outcome == Outcome::Ok {
                if pending.backgrounded {
                    CapabilityResult {
                        outcome: Outcome::Failed,
                        payload: Payload::inline_text(
                            "fold_context cannot run in the background",
                            Class::Operational,
                        ),
                        classification: Class::Operational,
                        trust: Trust::Trusted,
                        subtree: None,
                        ..result
                    }
                } else {
                    match decoded(&self.journal, self.key) {
                        Ok(events) => {
                            let target = window::fold_through(&events, result.effect.seq);
                            let persisted = match target {
                                Some(through) => self
                                    .append(EventBody::Compaction { through })
                                    .await
                                    .map(|_| Some(through)),
                                None => Ok(None),
                            };
                            match persisted {
                                Ok(through) => {
                                    let mut body: serde_json::Value = result
                                        .payload
                                        .as_text()
                                        .and_then(|s| serde_json::from_str(s).ok())
                                        .unwrap_or_else(|| serde_json::json!({}));
                                    if let Some(obj) = body.as_object_mut() {
                                        obj.insert(
                                            "through".to_string(),
                                            through.map_or(serde_json::Value::Null, |t| {
                                                serde_json::json!(t.raw())
                                            }),
                                        );
                                    }
                                    CapabilityResult {
                                        payload: Payload::inline_text(
                                            &body.to_string(),
                                            Class::Operational,
                                        ),
                                        ..result
                                    }
                                }
                                Err(e) => CapabilityResult {
                                    outcome: Outcome::Failed,
                                    payload: Payload::inline_text(
                                        &format!("failed to persist fold boundary: {e}"),
                                        Class::Operational,
                                    ),
                                    classification: Class::Operational,
                                    trust: Trust::Trusted,
                                    subtree: None,
                                    ..result
                                },
                            }
                        }
                        Err(e) => CapabilityResult {
                            outcome: Outcome::Failed,
                            payload: Payload::inline_text(
                                &format!("failed to compute fold boundary: {e}"),
                                Class::Operational,
                            ),
                            classification: Class::Operational,
                            trust: Trust::Trusted,
                            subtree: None,
                            ..result
                        },
                    }
                }
            } else {
                result
            };
        let loads = match self.state.tool_search.as_deref() {
            Some(policy) if !pending.backgrounded => {
                golem_core::capabilities::tool_search::loads_for(
                    policy,
                    result.capability,
                    &pending.args,
                    result.outcome,
                )
            }
            _ => Vec::new(),
        };
        let mut observation = if self.trace.is_on() {
            let search = match self.state.tool_search.as_deref() {
                Some(policy)
                    if result.capability == CapabilityId::SearchTools && !pending.backgrounded =>
                {
                    Some(crate::observe::searched(
                        &self.trace,
                        policy,
                        &pending.args,
                        &loads,
                        result.outcome,
                    ))
                }
                _ => None,
            };
            let span_loaded = match self.state.tool_search.as_deref() {
                Some(policy) if !pending.backgrounded => loads
                    .iter()
                    .filter(|tool| policy.is_deferred(**tool))
                    .map(|tool| tool.as_str().to_string())
                    .collect(),
                _ => Vec::new(),
            };
            let at = crate::observe::At {
                key: self.key,
                run: pending.run,
                seq: result.effect.seq,
                latency: pending.started.elapsed(),
            };
            Some(crate::observe::span(
                &self.trace,
                at,
                &pending.args,
                &result,
                args_class,
                search,
                span_loaded,
            ))
        } else {
            None
        };
        let effect = result.effect.clone();
        let capability = result.capability;
        let outcome = result.outcome;
        let preview = if capability == CapabilityId::Preview && outcome == Outcome::Ok {
            result
                .payload
                .as_text()
                .and_then(|text| serde_json::from_str::<serde_json::Value>(text).ok())
                .and_then(|body| body.get("status").cloned())
                .and_then(|status| serde_json::from_value(status).ok())
        } else {
            None
        };
        if capability == CapabilityId::ApplyPatch && outcome == Outcome::Ok {
            self.wrote_ok = true;
        }
        let appended = if pending.backgrounded {
            self.append(EventBody::BackgroundResult {
                effect: result.effect,
                capability: result.capability,
                outcome: result.outcome,
                payload: result.payload,
                classification: result.classification,
                trust: result.trust,
                // Carried on the background path too, or backgrounding a sub
                // agent — the slowest thing here, and so the likeliest to be
                // backgrounded — would silently drop its budget accounting.
                subtree: result.subtree,
            })
            .await
        } else {
            self.append(EventBody::CapabilityResult {
                effect: result.effect,
                capability: result.capability,
                outcome: result.outcome,
                payload: result.payload,
                classification: result.classification,
                trust: result.trust,
                subtree: result.subtree,
                loads,
                block: result.block,
                refused: never_ran,
            })
            .await
        };
        if let Some(observation) = &mut observation {
            if let (true, golem_core::trace::Kind::Span { loaded, .. }) =
                (appended.is_err(), &mut observation.kind)
            {
                loaded.clear();
            }
            self.trace.record(observation.clone());
        }
        let (result_event, effects) = appended?;
        // The view points at the row that was just written, which is what a
        // client needs to fetch the authoritative payload later. It is a
        // rendering: the summary is operational text, never the payload.
        let view = ToolResultView::from_result(effect, capability, outcome, result_event);
        let view = if pending.args_class.exceeds(self.disclose.content) {
            view.with_args_withheld(golem_core::protocol::Withholding::AboveCeiling)
        } else {
            // What was dispatched, not what the tool echoed back, for the
            // same reason the correlation fields above come from
            // `pending`. Carried here so a live row says as much as the
            // replayed one `project` builds from the journal.
            view.with_args(pending.args)
        };
        self.emit_row(ServerFrame::ToolResult(view)).await?;
        if let Some(status) = preview {
            self.preview = Some(status);
            self.emit_preview().await?;
        }
        self.emit_waiting().await?;
        self.act(effects).await
    }

    /// Whether the turn still waits on a call it was not told to stop waiting
    /// for. A backgrounded effect does not count.
    fn foreground_pending(&self) -> bool {
        self.pending.values().any(|p| !p.backgrounded)
    }

    /// The same set [`Self::foreground_pending`] tests, named.
    ///
    /// Sorted, because `pending` is a `HashMap` and an unsorted answer would
    /// hand a transport a different display order on every call for no reason.
    /// Block then sequence is dispatch order, which is the order the user was
    /// told about them in.
    fn waiting(&self) -> Vec<Waiting> {
        let now = std::time::Instant::now();
        let mut waiting: Vec<_> = self
            .pending
            .iter()
            .map(|(effect, p)| Waiting {
                effect: effect.clone(),
                capability: p.capability,
                backgrounded: p.backgrounded,
                elapsed: now.saturating_duration_since(p.started),
                args: p.args.clone(),
                progress: p.progress,
            })
            .collect();
        waiting.sort_by_key(|w| {
            let block = self.pending.get(&w.effect).map_or(0, |p| p.block.raw());
            (block, w.effect.seq.raw())
        });
        waiting
    }

    fn tools_in_view(&self) -> crate::handle::ToolsInView {
        let offered: Vec<CapabilityId> = self
            .tools
            .specs()
            .iter()
            .map(|spec| spec.capability)
            .collect();
        let visible = self.state.visible_tools(&offered);
        let loaded = self
            .state
            .loaded
            .iter()
            .map(|(tool, at)| crate::handle::LoadedTool {
                capability: *tool,
                group: self
                    .state
                    .tool_search
                    .as_deref()
                    .and_then(|policy| policy.group_of(*tool))
                    .map(|(name, _)| name.to_string())
                    .unwrap_or_default(),
                loaded_run: at.loaded_run,
                last_used_run: at.last_used_run,
            })
            .collect();
        crate::handle::ToolsInView {
            core: visible
                .into_iter()
                .filter(|tool| !self.state.loaded.contains_key(tool))
                .collect(),
            loaded,
            runs: self.state.runs,
        }
    }

    /// Journal one user message and act on it: a turn if idle, owed if not.
    ///
    /// Shared by a transport's message and a sub agent's wake, so the two
    /// cannot drift on deduplication, the queued receipt, or the boundary.
    async fn take_message(
        &mut self,
        client_msg_id: ClientMsgId,
        body: EventBody,
    ) -> anyhow::Result<()> {
        // A resend is not a second turn. Checked here rather than
        // left to the journal, because the journal deduplicating the
        // row does not stop the fold from opening a run.
        match self.admit(client_msg_id, &body) {
            Admission::Retry => return Ok(()),
            Admission::Conflict => return self.refuse_conflict(client_msg_id).await,
            Admission::Fresh => {}
        }
        // Finish any pending post-`TaskBoundary` recall/budget rows before
        // accepting new messages so traffic never runs against an incomplete
        // task boundary.
        self.complete_pending_task_boundary().await?;
        // Before the message, so the turn it opens already has the
        // tools that arrived and the model is told why.
        self.retool().await?;
        let (id, effects) = self.append(body.clone()).await?;
        // Emitted from the body that was just journaled, through the
        // same function the replay path uses, so a client renders the
        // conversation the same way whether or not it was the sender.
        if let Some(frame) = golem_core::project::conversation_frame(&body, id, self.disclose) {
            self.emit_row(frame).await?;
        }
        // Nothing started, and that is not a refusal: the message is
        // owed, and the boundary will answer it. Acknowledged by id,
        // because "heard you" is about one message and `Waiting` is
        // about the turn — and then `Waiting` too, so a screen can
        // say what the answer is queued behind without tallying
        // frames to work it out.
        if self.state.pending_inject.contains(&id) || self.state.pending_gated.contains(&id) {
            let owed =
                u32::try_from(self.state.pending_inject.len() + self.state.pending_gated.len())
                    .unwrap_or(u32::MAX);
            self.emit(ServerFrame::MessageQueued {
                client_msg_id,
                owed,
            })
            .await?;
            self.emit_waiting().await?;
        }
        self.act(effects).await?;
        self.settle().await
    }

    /// A running call asked for a turn.
    ///
    /// Journaled as the system's message, not the user's, so a client and
    /// the prompt can tell them apart. Dropped while a question to the user
    /// is open, because the next message is that question's answer.
    async fn wake(&mut self, text: String, client_msg_id: ClientMsgId) -> anyhow::Result<()> {
        if self.state.question_pending {
            return Ok(());
        }
        let body = EventBody::UserMessage {
            text: Payload::inline_text(&text, Class::Operational),
            interrupt: false,
            client_msg_id,
            source: EventSource::System,
            attachments: vec![],
        };
        self.take_message(client_msg_id, body).await
    }

    /// Record a running call's report and show it.
    ///
    /// A report for a call that has already finished is dropped: it raced
    /// the result, and the result is the newer fact.
    async fn progressed(
        &mut self,
        effect: &EffectId,
        progress: golem_core::protocol::RunProgress,
    ) -> anyhow::Result<()> {
        let Some(pending) = self.pending.get_mut(effect) else {
            return Ok(());
        };
        pending.progress = Some(progress);
        self.emit_waiting().await
    }

    /// Push [`Self::waiting`] to whoever is listening.
    ///
    /// Called wherever `pending` changes rather than once per turn: the point
    /// of the frame is that a client's list is never older than the session's,
    /// and a turn can start, background, and finish several calls.
    ///
    /// Emits nothing to the journal. The waiting set is derived from rows
    /// already written — a `tool_call` without its result yet — so journaling
    /// it would record the same fact twice and make replay depend on how often
    /// this was called.
    async fn emit_waiting(&self) -> anyhow::Result<()> {
        let calls = self.waiting().into_iter().map(Into::into).collect();
        self.emit(ServerFrame::Waiting { calls }).await
    }

    /// Say where the preview is, if this session has one.
    ///
    /// The build is whatever the fold holds, including nothing: a session
    /// that scaffolded a tree and previewed it before its first patch is
    /// serving something real, and a frame withheld until an artifact
    /// existed left that server invisible to every client.
    async fn emit_preview(&self) -> anyhow::Result<()> {
        let Some(status) = self.preview.clone() else {
            return Ok(());
        };
        self.emit(ServerFrame::Preview {
            artifact_id: self.state.current_artifact,
            status,
        })
        .await
    }

    /// Put the working tree back to the newest build, on the way in.
    ///
    /// The journal is the durable half and the tree is a projection of it, so
    /// a directory that no longer matches the newest artifact is not a
    /// recovery case — it is the normal one, arrived at by a reboot clearing
    /// a temp directory, by a takeover on another host, or by a crash between
    /// a write and its build. Nothing asked the box to catch up, so a session
    /// resumed over whatever happened to be there and the only thing that
    /// noticed was the model, by reading a file that was not there.
    ///
    /// The tree is addressed before it is replaced, which is what keeps this
    /// safe: work written after the last build is committed by the snapshot
    /// rather than discarded by the reset, and a tree that already matches
    /// costs nothing further.
    ///
    /// A box that cannot get back says so, and that is journaled rather than
    /// streamed. A person watching gets a notice, the model gets the same
    /// sentence as the harness rather than as its own words, and the next
    /// turn starts knowing the tree is empty instead of discovering it.
    async fn restore_tree(&mut self) -> anyhow::Result<()> {
        let Some(sandbox) = self.sandbox.clone() else {
            return Ok(());
        };
        let Some(built) = self.built_tree() else {
            return Ok(());
        };
        let session = self.key;

        let addressing = Arc::clone(&sandbox);
        let held = tokio::task::spawn_blocking(move || addressing.snapshot(session))
            .await
            .ok()
            .and_then(Result::ok);
        if let Some(held_tree) = &held {
            if held_tree == &built {
                return Ok(());
            }
        }

        let putting = Arc::clone(&sandbox);
        let wanted = built.clone();
        let put = tokio::task::spawn_blocking(move || putting.reconcile(session, &wanted)).await;
        let why = match put {
            Ok(Ok(())) => {
                // The build, not `held`. `held` is the stale address that was
                // just replaced, and it is `None` in the case this whole
                // function exists for: a box that cannot address its own tree
                // — a directory a reboot took, a takeover on another host —
                // reconciles from the artifact without ever saying what was
                // there. Reading it here panicked on the success path and
                // ended `Actor::run`, so the one recovery route stopped the
                // session it was recovering, with no terminal row. The
                // sentence is journaled and reaches the model, so naming the
                // wrong artifact is not cosmetic either.
                let body = EventBody::ModelTextBlock {
                    block: 0,
                    text: Payload::inline_text(
                        &format!("the working tree was restored to build {}", built.as_str()),
                        Class::Operational,
                    ),
                    source: EventSource::System,
                    model: None,
                };
                let (id, _) = self.append(body.clone()).await?;
                if let Some(frame) =
                    golem_core::project::conversation_frame(&body, id, self.disclose)
                {
                    self.emit_row(frame).await?;
                }
                return Ok(());
            }
            Ok(Err(e)) => e.to_string(),
            Err(joined) => joined.to_string(),
        };
        let body = EventBody::ModelTextBlock {
            block: 0,
            text: Payload::inline_text(
                &format!(
                    "the working tree for this session is not the one build \
                     {} produced, and this box cannot get back to it: {why}. \
                     Files written before now may be absent; read before you \
                     patch.",
                    built.as_str()
                ),
                Class::Operational,
            ),
            source: EventSource::System,
            model: None,
        };
        let (id, _) = self.append(body.clone()).await?;
        // Through the same projection the replay path uses, so this reads
        // identically to a client that was here when it happened and one that
        // scrolls back to it later.
        if let Some(frame) = golem_core::project::conversation_frame(&body, id, self.disclose) {
            self.emit_row(frame).await?;
        }
        Ok(())
    }

    /// The address of the newest build in this session's journal.
    ///
    /// Read from the journal rather than the fold, which keeps the artifact
    /// id: the address is in the event's payload, and putting it in reducer
    /// state would put a box's vocabulary in the pure loop.
    fn built_tree(&self) -> Option<TreeRef> {
        let rows = decoded(&self.journal, self.key).ok()?;
        rows.iter()
            .rev()
            .find_map(|e| golem_core::capabilities::artifact::tree_of(&e.body))
    }

    /// Serve the tree this build produced, unless something already is.
    ///
    /// The session holds the box, so the session starts the server: a person
    /// who asked for a change should not have to ask a second time to see it.
    /// Deliberately not a capability call — no journal row, no model call
    /// spent on announcing a URL — and the result reaches clients as
    /// [`ServerFrame::Preview`] like every other preview fact.
    ///
    /// A box that will not serve costs this build nothing. `NoExec` refuses
    /// every session and an empty tree has nothing to show, and neither is a
    /// failure of the turn that just wrote files.
    ///
    /// A server that already failed is left alone until a person asks again
    /// through [`ClientFrame::Invoke`]. Retrying each build would re-run an
    /// install that failed for a reason this turn did not change, at the end
    /// of every turn.
    async fn serve_build(&mut self) {
        let Some(sandbox) = &self.sandbox else {
            return;
        };
        if matches!(
            self.preview,
            Some(
                ServiceStatus::Starting
                    | ServiceStatus::Ready { .. }
                    | ServiceStatus::Failed { .. }
            )
        ) {
            return;
        }
        // Off the runtime thread for the same reason the snapshot above is:
        // starting a dev server installs packages and waits for a port, and
        // this task is also the one serving the socket the client watches.
        let serving = Arc::clone(sandbox);
        let session = self.key;
        let started = tokio::task::spawn_blocking(move || {
            serving.serve(
                session,
                ServiceId::DevServer,
                &std::collections::BTreeMap::new(),
            )
        })
        .await;
        if let Ok(Ok(status)) = started {
            self.preview = Some(status);
        }
    }

    /// End the turn once nothing in the foreground is left.
    ///
    /// Called after every state change rather than at one place, because
    /// there are three ways to reach it: the last result landing, a model turn
    /// that asked for no tools, and backgrounding the only call.
    ///
    /// A loop, because ending a turn can begin one. A terminal with a message
    /// still owed folds into a fresh `CallModel`, and if that call asks for no
    /// tools the turn it opened ends here too. Bounded by the model budget,
    /// which every run spends one of.
    async fn settle(&mut self) -> anyhow::Result<()> {
        self.drain_serial().await?;
        loop {
            // A cancel, a redirect, or a suspend moved the run on while the
            // model was still answering. Nobody wants that answer now.
            if self.state.phase != Phase::Running {
                if let Some(calling) = self.calling.take() {
                    self.abandon(calling, "the turn ended before the model answered");
                }
            }
            if self.calling.is_some() {
                return Ok(());
            }
            // Two counts, and both have to be clear. `pending` is this
            // actor's handles; `state.foreground` is the fold's tally. They
            // agree in a live process and disagree in a resumed one, where
            // replay rebuilt the tally and the tasks died with the previous
            // process — and there, believing the empty map would close a turn
            // as `Achieved` whose results never arrived.
            if self.foreground_pending() || self.state.foreground != 0 {
                return Ok(());
            }
            let disposition = match (self.state.phase, self.state.drain_cause) {
                (Phase::Running, _) => Terminal::Achieved,
                // A drain that joined everything. The reducer leaves a
                // cancel-drain in `Draining` deliberately: it does not write
                // terminals, it folds them. A redirect never arrives here —
                // `maybe_boundary` either released it into `Running` or
                // suspended it — so the cause is read rather than assumed,
                // and an unset one is a bug worth failing loudly on.
                (Phase::Draining, Some(DrainCause::Cancelled)) => Terminal::Abandoned {
                    cause: AbandonCause::Cancelled,
                },
                (Phase::Draining, other) => {
                    return Err(anyhow::anyhow!(
                        "a drain with nothing in flight and cause {other:?} reached settle"
                    ))
                }
                (Phase::Idle, _) => return Ok(()),
            };
            let counters = self.state.counters;
            if self.wrote_ok {
                if let Some(sandbox) = &self.sandbox {
                    // Off the runtime thread: the adapter runs git in a
                    // subprocess and waits for it, and this task is also the
                    // one serving the socket the client is watching.
                    let taking = Arc::clone(sandbox);
                    let session = self.key;
                    let taken =
                        match tokio::task::spawn_blocking(move || taking.snapshot(session)).await {
                            Ok(taken) => taken.map_err(|e| e.to_string()),
                            Err(joined) => Err(joined.to_string()),
                        };
                    match taken {
                        Ok(tree) => {
                            let artifact_id = ArtifactId::from_raw(self.next_id);
                            let supersedes = self.state.newest_artifact;
                            let _ = self
                                .append(golem_core::capabilities::artifact::build(
                                    artifact_id,
                                    supersedes,
                                    &tree,
                                ))
                                .await?;
                            self.serve_build().await;
                            self.emit_preview().await?;
                        }
                        // A tree the box could not address costs the record
                        // of this build and nothing else. The turn produced
                        // real work and is owed its terminal; ending the
                        // session over a disk that was busy would lose the
                        // conversation as well as the artifact.
                        Err(why) => {
                            self.emit(ServerFrame::error(format!(
                                "this build was not recorded: {why}"
                            )))
                            .await?;
                        }
                    }
                }
                self.wrote_ok = false;
            }
            let (_, effects) = self
                .append(EventBody::Terminal {
                    disposition: disposition.clone(),
                    counters,
                })
                .await?;
            // Before the frame, so a client that has seen a turn end can
            // read what it left behind.
            self.remember().await;
            self.emit_row(ServerFrame::Terminal {
                disposition,
                counters,
            })
            .await?;
            // A terminal always produces its delivery obligation. Anything
            // beyond that is a run the fold opened for a message that was
            // still owed, and dropping it would leave the session Running
            // with nothing in flight.
            if effects
                .iter()
                .all(|e| matches!(e, Effect::CreateDeliveryObligation { .. }))
            {
                return Ok(());
            }
            self.act(effects).await?;
        }
    }

    /// Append one event and fold it through the reducer every tier runs.
    ///
    /// Returns the id of the row written, because a `ToolResultView` has to
    /// point at it, plus the effects the fold produced.
    ///
    /// Unfenced: see the module docs. `append_input` deduplicates on
    /// `client_msg_id` where one is present, which is what makes a client
    /// retry safe.
    ///
    /// Retries contention. A journal is shared by every session on the
    /// process, so under load a refusal is the normal answer rather than an
    /// exceptional one, and a session that died on the first `SQLITE_BUSY`
    /// would be fragile in exactly the conditions it exists to survive.
    ///
    /// `async` so the backoff is a [`tokio::time::sleep`] and not a blocked
    /// thread. It does not make the session concurrent: the actor is still
    /// inside one command, so nothing else folds meanwhile.
    ///
    /// A failed attempt still consumes an [`EventId`]. Ids need only increase,
    /// not be dense — resume derives the next one from the maximum present —
    /// so a gap costs nothing and reusing one would risk a collision with a
    /// row that did land.
    async fn append(&mut self, body: EventBody) -> anyhow::Result<(EventId, Vec<Effect>)> {
        let event_id = EventId::from_raw(self.next_id);
        self.next_id += 1;
        let timestamp_ms = now_millis().raw();
        let mut event = JournalEvent {
            event_id,
            key: self.key,
            seq: Seq::ZERO,
            epoch: EpochId::INITIAL,
            fence: None,
            injected_at_boundary: None,
            timestamp_ms: Some(timestamp_ms),
            body,
        };
        let mut wait = std::time::Duration::from_millis(20);
        let mut refused = None;
        for attempt in 0..APPEND_ATTEMPTS {
            match self.journal.append_input(event.clone()) {
                Ok(seq) => {
                    event.seq = seq;
                    refused = None;
                    break;
                }
                Err(e) if worth_retrying(&e) => {
                    refused = Some(e);
                    if attempt + 1 < APPEND_ATTEMPTS {
                        tokio::time::sleep(wait).await;
                        wait *= 2;
                    }
                }
                // Not contention. Asking again would only delay the same
                // answer, so this is the turn's problem immediately.
                Err(e) => return Err(anyhow::Error::new(Stalled(e))),
            }
        }
        if let Some(e) = refused {
            return Err(anyhow::Error::new(Stalled(e)));
        }
        // Recorded here and nowhere else, so `seen` holds exactly the ids the
        // journal holds — which is what `Actor::new` rebuilds it from.
        if let Some(id) = event.body.client_msg_id() {
            self.seen.insert(id, body_digest(&event.body));
        }
        let before = self.state.phase;
        let (next, effects) = reduce(&self.state, &event);
        self.state = next;
        self.last_timestamp = Some((event.seq, timestamp_ms));
        self.args_flow_class = golem_core::project::advance_flow_class(
            self.args_flow_class,
            &event.body,
            self.state.open_effects.is_empty(),
        );
        if let Some(seq) = run_opened(before, &event, self.state.phase, &effects) {
            self.run_origin = Some(seq);
        }
        let _ = self.flow_tx.send_if_modified(|f| {
            let changed = *f != self.state.flow;
            *f = self.state.flow;
            changed
        });
        Ok((event_id, effects))
    }

    /// The run an observation made now belongs to.
    fn trace_run(&mut self) -> Seq {
        *self.run_origin.get_or_insert(self.state.seq)
    }

    fn record_unload(
        &mut self,
        tools: &[CapabilityId],
        last_used: &std::collections::BTreeMap<CapabilityId, u32>,
        seq: Seq,
        run: Seq,
        run_number: u32,
    ) {
        if !self.trace.is_on() {
            return;
        }
        let at = crate::observe::At {
            key: self.key,
            run,
            seq,
            latency: std::time::Duration::ZERO,
        };
        self.trace.record(crate::observe::unloaded(
            &self.trace,
            at,
            tools,
            last_used,
            run_number,
        ));
    }

    /// Send one live ephemeral frame to whoever is listening.
    ///
    /// Stamped with the current fold position and wall-clock time, which is
    /// right for a live frame with no backing journal row.
    async fn emit(&self, frame: ServerFrame) -> anyhow::Result<()> {
        self.emit_framed(golem_core::protocol::Framed {
            seq: self.state.seq,
            timestamp_ms: Some(now_millis().raw()),
            frame,
        })
        .await
    }

    /// Send one live frame backed by the journal row most recently appended.
    ///
    /// Reuses the exact timestamp written to that row so a live listener and a
    /// client replaying the journal later observe identical timestamps.
    async fn emit_row(&self, frame: ServerFrame) -> anyhow::Result<()> {
        let timestamp_ms = self
            .last_timestamp
            .and_then(|(seq, ts)| (seq == self.state.seq).then_some(ts))
            .or_else(|| Some(now_millis().raw()));
        self.emit_framed(golem_core::protocol::Framed {
            seq: self.state.seq,
            timestamp_ms,
            frame,
        })
        .await
    }

    /// Tell a freshly attached client the bounds of the window just replayed.
    ///
    /// Not gated on [`Self::disclose`]: this names no content — only whether
    /// older turns exist.
    async fn emit_attach_bounds(&self, oldest_seq: Option<Seq>, more: bool) -> anyhow::Result<()> {
        self.frames
            .send(Envelope {
                session: self.key,
                seq: self.state.seq,
                index: 0,
                timestamp_ms: Some(now_millis().raw()),
                frame: ServerFrame::HistoryBounds { oldest_seq, more },
            })
            .await
            .map_err(|_| anyhow::anyhow!("nobody is reading this session"))
    }

    /// Answer one scroll-back request with a page of projected history.
    ///
    /// Served here and not by the transport because `transport_ws` never
    /// holds a journal: it arrives inside the session factory's `Config` and
    /// stays there. The actor has it.
    ///
    /// Every failure is answered rather than propagated. A journal that would
    /// not answer a read costs the page, not the session — the same posture a
    /// failed append takes for a turn.
    async fn history(
        &self,
        before_seq: Seq,
        turns: u32,
        client_msg_id: ClientMsgId,
    ) -> anyhow::Result<()> {
        let rows = match self.journal.load(self.key) {
            Ok(rows) => rows,
            Err(e) => {
                return self
                    .emit(ServerFrame::error(format!("history unavailable: {e}")))
                    .await
            }
        };
        // Refused rather than answered empty: an empty page reads as "there
        // is nothing older", which is a different claim and one a client
        // would act on by hiding its scroll-back.
        if !golem_core::project::has_seq(&rows, before_seq) {
            return self
                .emit(ServerFrame::error(format!(
                    "seq {} is not a row in this session",
                    before_seq.raw()
                )))
                .await;
        }
        let mut turns = usize::try_from(turns.min(MAX_HISTORY_TURNS)).unwrap_or(1);
        // Fewer turns rather than a refusal: `more` stays true, so the client
        // asks again from wherever this page stops.
        let page = loop {
            let page = golem_core::project::project_with_registry(
                &rows,
                golem_core::project::Window::Before {
                    seq: before_seq,
                    turns,
                },
                self.disclose,
                &self.state.registry,
            );
            if turns <= 1 || page_image_bytes(&page.frames) <= MAX_HISTORY_PAGE_BYTES {
                break page;
            }
            turns /= 2;
        };
        // `index: 0` is already defined as a frame the transport synthesised
        // — a statement of state, not a position — so hydrating older turns
        // can never disturb a live resume cursor, and no client has to know
        // that rule to be safe from it.
        self.frames
            .send(Envelope {
                session: self.key,
                seq: self.state.seq,
                index: 0,
                timestamp_ms: Some(now_millis().raw()),
                frame: ServerFrame::History {
                    frames: page.frames,
                    oldest_seq: page.oldest_seq,
                    more: page.more,
                    client_msg_id,
                },
            })
            .await
            .map_err(|_| anyhow::anyhow!("nobody is reading this session"))
    }

    /// Send one frame that already knows which row it came from.
    ///
    /// Enveloped with the session key, so a transport can resume a stream
    /// without knowing anything about this crate. A projected frame cannot
    /// take the fold watermark: it was built from a row the fold passed long
    /// ago.
    async fn emit_framed(&self, framed: golem_core::protocol::Framed) -> anyhow::Result<()> {
        let index = self
            .index
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.frames
            .send(Envelope {
                session: self.key,
                seq: framed.seq,
                index,
                timestamp_ms: framed.timestamp_ms,
                frame: framed.frame,
            })
            .await
            .map_err(|_| anyhow::anyhow!("nobody is reading this session"))
    }
}

/// Run a tool in its own task.
///
/// Free function because the future must not borrow the actor: a task that
/// captured `&self` could reach reducer state, which is the one thing this
/// design forbids. Everything it gets is owned.
/// Nested, so that exactly one `Done` is sent however the inner task ends.
/// The drain is receive-driven — it waits for results, it does not hold
/// handles — and a panicked task sends nothing, so a single `spawn` here
/// would turn a panicking tool into a session that waits forever. The outer
/// task only awaits and sends, so it has nothing to panic in.
/// A device's answer as the text the model reads: a string as itself,
/// anything else as JSON.
fn device_text(result: serde_json::Value) -> String {
    match result {
        serde_json::Value::String(text) => text,
        other => other.to_string(),
    }
}

/// A device call the harness answered because no device did.
fn device_failure(
    effect: EffectId,
    capability: CapabilityId,
    block: BlockIndex,
    why: &str,
) -> CapabilityResult {
    CapabilityResult {
        effect,
        capability,
        outcome: Outcome::Failed,
        payload: Payload::inline_text(why, Class::Operational),
        classification: Class::Operational,
        trust: Trust::Trusted,
        subtree: None,
        block,
    }
}

fn spawn_tool(
    tool: std::sync::Arc<ToolFn>,
    call: AsyncCall,
    effect: EffectId,
    done: mpsc::Sender<Done>,
) {
    let capability = call.request.capability;
    tokio::spawn(async move {
        let inner = tokio::spawn(async move { tool(call).await });
        let result = match inner.await {
            Ok(result) => result,
            // Panicked, or cancelled by a runtime shutting down. Reported as
            // a failed call rather than dropped: `Operational`, because it
            // says something about the harness and nothing about the user's
            // data.
            Err(join) => CapabilityResult {
                effect: effect.clone(),
                capability,
                outcome: Outcome::Failed,
                payload: Payload::inline_text(
                    &format!("the tool did not finish: {join}"),
                    Class::Operational,
                ),
                classification: Class::Operational,
                trust: Trust::Trusted,
                subtree: None,
                block: BlockIndex::from_raw(0),
            },
        };
        let _ = done.send(Done { effect, result }).await;
    });
}

/// The answer for a queued call the turn stopped before it began.
///
/// Failed, so the model is not told the work happened. `Operational`,
/// because it says something about the turn and nothing about the data.
fn not_started(effect: &EffectId, capability: CapabilityId) -> CapabilityResult {
    CapabilityResult {
        effect: effect.clone(),
        capability,
        outcome: Outcome::Failed,
        payload: Payload::inline_text(
            "not started: the turn was stopped while this call waited for an \
             earlier call in its serial group",
            Class::Operational,
        ),
        classification: Class::Operational,
        trust: Trust::Trusted,
        subtree: None,
        block: BlockIndex::from_raw(0),
    }
}

/// Every known event for a session, in order.
/// Keep images on the newest messages only, within [`MAX_IMAGES_SENT`] and
/// [`MAX_IMAGE_BYTES_SENT`].
///
/// A message whose images are dropped says so in its text, and so does every
/// message older than it: a model told nothing would answer a question about
/// an earlier screenshot as if it could still see it.
///
/// An image over [`MAX_IMAGE_BYTES`] is never sent. Rows journaled before the
/// cap came down hold them, and one the provider refuses fails every call
/// the session makes from then on.
#[cfg(test)]
fn budget_images(turns: &mut [Turn]) {
    golem_core::derive::budget_images(
        turns,
        golem_core::derive::ImageLimits {
            max_image_bytes: MAX_IMAGE_BYTES,
            max_images_sent: MAX_IMAGES_SENT,
            max_image_bytes_sent: MAX_IMAGE_BYTES_SENT,
        },
    );
}

/// Roughly what a page's images weigh on the wire: base64 is 4/3.
fn page_image_bytes(frames: &[golem_core::protocol::Framed]) -> usize {
    frames
        .iter()
        .map(|f| match &f.frame {
            ServerFrame::UserMessage { attachments, .. } => {
                attachments.iter().map(|a| a.bytes.len() / 3 * 4).sum()
            }
            _ => 0,
        })
        .sum()
}

fn decoded<J: JournalPort>(journal: &J, key: SessionKey) -> anyhow::Result<Vec<JournalEvent>> {
    Ok(journal
        .load(key)?
        .into_iter()
        .filter_map(|d| match d {
            DecodedEvent::Known(e) => Some(e),
            DecodedEvent::Unknown { .. } => None,
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::handle::tests::{key, kinds, start, until_terminal, TurnsModel};
    use crate::tools::Tools;
    use golem_core::protocol::Attachment;

    /// Collect every emitted frame until the receiver drains, so a refusal
    /// that writes no row and ends the handling can still be inspected.
    async fn drain(out: &mut tokio::sync::mpsc::Receiver<Envelope>) -> Vec<ServerFrame> {
        let mut seen = Vec::new();
        while let Ok(Some(env)) =
            tokio::time::timeout(std::time::Duration::from_millis(200), out.recv()).await
        {
            seen.push(env.frame);
        }
        seen
    }

    /// A single valid attachment, so a test can vary just the one thing it
    /// cares about: the PNG signature, then `body`.
    fn png(body: Vec<u8>) -> Attachment {
        let mut bytes = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        bytes.extend(body);
        Attachment {
            bytes,
            mime: "image/png".into(),
        }
    }

    #[tokio::test]
    async fn an_image_is_typed_by_its_bytes_not_its_label() {
        let (handle, mut out, journal) = start(TurnsModel::new(vec![]), Tools::new());
        handle
            .frame(ClientFrame::Message {
                text: "look".into(),
                interrupt: false,
                client_msg_id: ClientMsgId::from_raw(1),
                attachments: vec![Attachment {
                    bytes: b"GIF89a".to_vec(),
                    mime: "image/png".into(),
                }],
            })
            .await
            .expect("frame");
        let frames = drain(&mut out).await;
        assert!(
            frames.iter().any(|f| matches!(
                f,
                ServerFrame::Error { message, .. } if message.contains("are neither")
            )),
            "a GIF labelled PNG is refused: {frames:?}"
        );
        assert!(!kinds(&journal).contains(&"user_message"));
    }

    fn shot(text: &str, images: usize, each: usize) -> Turn {
        Turn::user(text).with_images(
            (0..images)
                .map(|_| golem_core::model::Image {
                    bytes: vec![0; each],
                    mime: "image/png".into(),
                })
                .collect(),
        )
    }

    #[test]
    fn a_call_carries_the_newest_images_and_says_which_it_dropped() {
        let mib = 1 << 20;
        let mut turns = vec![
            shot("oldest", 1, mib),
            shot("older", 4, MAX_IMAGE_BYTES),
            Turn::reply("seen", 0),
            shot("newer", 2, MAX_IMAGE_BYTES),
            shot("newest", 4, MAX_IMAGE_BYTES),
        ];
        budget_images(&mut turns);
        let carried: Vec<usize> = turns.iter().map(|t| t.images.len()).collect();
        // 20 MiB holds the newest message at the caps (15 MiB) and not the
        // 7.5 MiB before it, and nothing older than a dropped message is
        // kept, however small.
        assert_eq!(carried, vec![0, 0, 0, 0, 4]);
        assert!(turns[0].text.contains("not resent"), "{}", turns[0].text);
        assert!(turns[3].text.contains("not resent"), "{}", turns[3].text);
        assert_eq!(turns[4].text, "newest");
        assert_eq!(turns[2].text, "seen");
    }

    /// A session whose journal already holds an image the provider refuses
    /// would fail every call it made. It is sent without it, and told.
    #[test]
    fn an_image_over_the_cap_already_in_the_journal_is_never_sent() {
        let mut turns = vec![
            shot("from before the cap", 2, MAX_IMAGE_BYTES + 1),
            shot("since", 1, 10),
        ];
        budget_images(&mut turns);
        assert!(turns[0].images.is_empty());
        assert!(
            turns[0].text.contains("over the 3.75 MiB"),
            "{}",
            turns[0].text
        );
        assert_eq!(turns[1].images.len(), 1);
        assert_eq!(turns[1].text, "since");
    }

    #[tokio::test]
    async fn an_oversized_image_is_refused_before_any_row_is_written() {
        let (handle, mut out, journal) = start(TurnsModel::new(vec![]), Tools::new());
        let big = vec![0u8; MAX_IMAGE_BYTES + 1];
        let frame = ClientFrame::Message {
            text: "look".into(),
            interrupt: false,
            client_msg_id: ClientMsgId::from_raw(1),
            attachments: vec![png(big)],
        };
        handle.frame(frame).await.expect("frame");
        let frames = drain(&mut out).await;

        assert!(
            frames.iter().any(|f| matches!(
                f,
                ServerFrame::Error { message, .. } if message.contains("bytes")
            )),
            "the size limit is named: {frames:?}"
        );
        assert!(
            !kinds(&journal).contains(&"user_message"),
            "nothing was journalled: {:?}",
            kinds(&journal)
        );
    }

    #[tokio::test]
    async fn five_images_and_a_bad_mime_are_each_refused() {
        let (handle, mut out, journal) = start(TurnsModel::new(vec![]), Tools::new());

        // Five small pngs: over the count cap.
        handle
            .frame(ClientFrame::Message {
                text: "a".into(),
                interrupt: false,
                client_msg_id: ClientMsgId::from_raw(1),
                attachments: (0..5).map(|_| png(vec![1u8])).collect(),
            })
            .await
            .expect("frame");
        let frames = drain(&mut out).await;
        assert!(
            frames.iter().any(|f| matches!(
                f,
                ServerFrame::Error { message, .. } if message.contains("at most")
                    && message.contains("images")
            )),
            "the count limit is named: {frames:?}"
        );

        // A gif: wrong type.
        handle
            .frame(ClientFrame::Message {
                text: "b".into(),
                interrupt: false,
                client_msg_id: ClientMsgId::from_raw(2),
                attachments: vec![Attachment {
                    bytes: vec![1u8],
                    mime: "image/gif".into(),
                }],
            })
            .await
            .expect("frame");
        let frames = drain(&mut out).await;
        assert!(
            frames.iter().any(|f| matches!(
                f,
                ServerFrame::Error { message, .. }
                    if message.contains("png") && message.contains("jpeg")
            )),
            "png/jpeg are named: {frames:?}"
        );

        // No row written for either refusal.
        assert!(
            !kinds(&journal).contains(&"user_message"),
            "both were refused before any row: {:?}",
            kinds(&journal)
        );

        // One valid png: a row is written with exactly one inline attachment.
        handle
            .frame(ClientFrame::Message {
                text: "c".into(),
                interrupt: false,
                client_msg_id: ClientMsgId::from_raw(3),
                attachments: vec![png(vec![1u8, 2u8, 3u8])],
            })
            .await
            .expect("frame");
        let _ = until_terminal(&mut out).await;

        let bodies = decoded(&journal, key()).expect("load");
        let attachments: Vec<&Payload> = bodies
            .iter()
            .filter_map(|e| match &e.body {
                EventBody::UserMessage { attachments, .. } => Some(attachments),
                _ => None,
            })
            .flatten()
            .collect();
        assert_eq!(
            attachments.len(),
            1,
            "exactly one attachment: {attachments:?}"
        );
        assert!(
            matches!(
                attachments[0],
                Payload::Inline {
                    class: Class::CustomerContent,
                    ..
                }
            ),
            "the attachment is inline customer content: {:?}",
            attachments[0]
        );
    }

    #[tokio::test]
    async fn transcript_hands_the_model_a_user_turn_with_its_image() {
        use crate::handle::tests::config;
        use golem_core::journal::MemoryJournal;

        // A real actor instance, so `transcript` runs exactly as it does in a
        // live session. The frames sink is unused here; `transcript` emits
        // nothing.
        let (tx, _rx) = tokio::sync::mpsc::channel(16);
        let actor = Actor::new(
            config(TurnsModel::new(vec![]), Tools::new(), MemoryJournal::new()),
            tx,
        )
        .expect("actor");

        // One user message that carried a PNG attachment, built as a journal
        // row the way the session writes it: text inline, the image inline
        // customer content.
        let png_bytes = vec![0x89u8, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A];
        let events = vec![JournalEvent {
            event_id: EventId::from_raw(1),
            key: key(),
            seq: Seq::ZERO,
            epoch: EpochId::INITIAL,
            fence: None,
            injected_at_boundary: None,
            timestamp_ms: None,
            body: EventBody::UserMessage {
                text: Payload::inline_text("what is this?", Class::CustomerContent),
                interrupt: false,
                client_msg_id: ClientMsgId::from_raw(1),
                source: EventSource::Transport,
                attachments: vec![Payload::Inline {
                    bytes: png_bytes,
                    class: Class::CustomerContent,
                }],
            },
        }];

        let (turns, _size) = actor.transcript(&events);
        let turn = turns
            .iter()
            .find(|t| t.text == "what is this?")
            .expect("the user turn is in the transcript");
        assert_eq!(turn.images.len(), 1, "the turn carries its image: {turn:?}");
        assert_eq!(turn.images[0].mime, "image/png");
    }

    #[test]
    fn harness_msg_ids_separate_tags_and_stay_deterministic() {
        let gate = GateId::from_raw(42);
        let auto = harness_msg_id("auto", gate);
        let principal = harness_msg_id("principal", gate);
        assert_ne!(auto, principal, "tags must not collide");
        assert_eq!(auto, harness_msg_id("auto", gate));
        assert_ne!(auto.raw(), gate.raw());
    }

    fn ev(seq: u64, body: EventBody) -> JournalEvent {
        JournalEvent {
            event_id: EventId::from_raw(seq.into()),
            key: key(),
            seq: Seq::from_raw(seq),
            epoch: EpochId::INITIAL,
            fence: None,
            injected_at_boundary: None,
            timestamp_ms: None,
            body,
        }
    }

    fn user(text: &str, id: u128) -> EventBody {
        EventBody::UserMessage {
            text: Payload::inline_text(text, Class::CustomerContent),
            interrupt: false,
            client_msg_id: ClientMsgId::from_raw(id),
            source: EventSource::Transport,
            attachments: vec![],
        }
    }

    /// A terminal that answers an owed message opens a run even though the
    /// phase is running before and after the fold. A tool result that merely
    /// continues the current run does not.
    #[test]
    fn an_owed_terminal_opens_a_run_and_a_boundary_does_not() {
        let state = State::new(key(), 8, 8);
        let first = ev(1, user("first", 1));
        let (running, effects) = reduce(&state, &first);
        assert_eq!(
            run_opened(Phase::Idle, &first, running.phase, &effects),
            Some(Seq::from_raw(1))
        );

        let owed = ev(2, user("second", 2));
        let (owed_state, effects) = reduce(&running, &owed);
        assert_eq!(
            run_opened(Phase::Running, &owed, owed_state.phase, &effects),
            None,
            "an owed message does not open a run by itself"
        );

        let terminal = ev(
            3,
            EventBody::Terminal {
                disposition: Terminal::Achieved,
                counters: RunCounters::default(),
            },
        );
        let before = owed_state.phase;
        let (after, effects) = reduce(&owed_state, &terminal);
        assert_eq!(before, Phase::Running);
        assert_eq!(
            after.phase,
            Phase::Running,
            "the owed message kept it running"
        );
        assert_eq!(
            run_opened(before, &terminal, after.phase, &effects),
            Some(Seq::from_raw(3))
        );

        let continued = ev(
            4,
            EventBody::CapabilityResult {
                effect: EffectId::new(
                    key().session,
                    EpochId::INITIAL,
                    Seq::from_raw(4),
                    EffectPath::root(0),
                ),
                capability: CapabilityId::Search,
                outcome: Outcome::Ok,
                payload: Payload::inline_text("ok", Class::Operational),
                classification: Class::Operational,
                trust: Trust::Trusted,
                subtree: None,
                loads: Vec::new(),
                block: BlockIndex::from_raw(0),
                refused: false,
            },
        );
        let (after_tool, effects) = reduce(&running, &continued);
        assert_eq!(
            run_opened(Phase::Running, &continued, after_tool.phase, &effects),
            None,
            "a tool boundary stays on the open run"
        );
    }
}
