//! The wire vocabulary clients and servers exchange.
//!
//! This crate is **pure data**: serde-shaped enums and structs with no HTTP
//! stack, no WebSocket library, and no journal access. It defines what a
//! [`ClientFrame`] or [`ServerFrame`] *means*; [`crate::api`] decides how those
//! frames ride over SSE, WebSocket, HTTP commands, or outbound webhooks.
//!
//! [`crate::projection`] turns journal rows into the [`Envelope`] wrappers a
//! transport sends. The protocol crate does not redact or summarize — it only
//! encodes shapes the adapters already chose.
//!
//! # How the pieces fit
//!
//! ```text
//!   JournalEvent  →  golem-projection  →  Envelope { frame: ServerFrame }
//!                                              ↓
//!                                    golem-api (encode, bind paths)
//!                                              ↓
//!                                         SSE / WebSocket / HTTP
//! ```
//!

//!
//! # Constructing frames
//!
//! Frames round-trip as tagged JSON with `deny_unknown_fields`, so unknown
//! shapes fail decode rather than silently dropping fields:
//!
//! ```
//! use golem_core::protocol::{ClientFrame, Envelope, ServerFrame};
//! use golem_core::types::*;
//!
//! let steer = ClientFrame::Message {
//!     text: "please summarize".into(),
//!     interrupt: false,
//!     client_msg_id: ClientMsgId::from_raw(1),
//!     attachments: vec![],
//! };
//!
//! let key = SessionKey::new(
//!     TenantId::from_raw(1),
//!     SubjectId::from_raw(1),
//!     SessionId::from_raw(1),
//! );
//!
//! let outbound = Envelope {
//!     session: key,
//!     seq: Seq::from_raw(3),
//!     index: 1,
//!     timestamp_ms: None,
//!     frame: ServerFrame::Token {
//!         text: "Here is the summary.".into(),
//!     },
//! };
//!
//! assert!(matches!(steer, ClientFrame::Message { .. }));
//! assert_eq!(outbound.seq, Seq::from_raw(3));
//! ```
//!
//! # Properties you can rely on
//!
//! - **No IO.** Safe to import from reducers, projections, and tests without
//!   pulling in a runtime or adapter.
//! - **Stable serde tags.** Variants serialize as `type: "message"`,
//!   `type: "token"`, and so on (`snake_case`), with the variant's own fields
//!   nested under `data`. The payload is adjacently tagged rather than
//!   flattened beside `type` because these frames carry `u128` ids and serde
//!   cannot buffer those through an internally tagged enum — see the note on
//!   [`ClientFrame`].
//! - **Session context on server frames.** [`Envelope`] carries the
//!   [`SessionKey`] and [`Seq`] alongside the frame so reconnect replay can
//!   resume at the right cursor.
//!
//! # Status
//!
//! Not yet represented on [`ClientFrame`]:
//! `CreateSession`, `Resume`, and `Revert`. A fork creates another session,
//! so it is not a frame on this one: it is `POST /v1/sessions/{id}/fork`
//! with a [`ForkRequest`]. On [`ServerFrame`]: token streaming uses [`ServerFrame::Token`]
//! rather than the design's `TokenDelta { block_index, bytes }`; [`ServerFrame::Error`]
//! carries `message` only (no `code`); journaled events are typed variants
//! ([`ServerFrame::ToolResult`], [`ServerFrame::Terminal`], …) rather than a
//! single generic `Envelope { event_id, kind, payload }` variant.
//!
//! Embedders may use these frames directly without bind paths; production HTTP
//! and WebSocket adapters live in `golem-api` and are not complete yet.

use crate::types::*;
use serde::{Deserialize, Serialize};

/// One image a client attached to a [`ClientFrame::Message`].
///
/// Bytes ride inline on the frame; the session stores them inline on the
/// journal row (`Payload::Inline`) rather than in an artifact store. `mime`
/// is `image/png` or `image/jpeg` — the session re-checks it before writing
/// a row, so a frame naming anything else is refused, not trusted.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Attachment {
    /// Raw image bytes, base64 on the wire.
    #[serde(with = "crate::types::b64::bytes")]
    pub bytes: Vec<u8>,
    /// MIME type, `image/png` or `image/jpeg`.
    pub mime: String,
}

/// A client-initiated action on a session.
///
/// Decoded from an HTTP POST body or a WebSocket text message after the
/// transport edge has authenticated the caller. Each variant maps to a journal
/// input event; the transport does not decide policy (for example, whether a
/// [`ClientFrame::Message`] is a steer or a fresh turn).
///
/// Variants use adjacent tagging (`type` + `data`) rather than flattening fields
/// at the top level: serde's internally tagged representation buffers payload
/// through a type that cannot carry [`ClientMsgId`] and other `u128` newtypes,
/// so frames that include those ids would not deserialize. The same pattern as
/// [`crate::types::EventBody`] (`kind` + `body`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(
    tag = "type",
    content = "data",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub enum ClientFrame {
    /// User or automation text for the session loop.
    ///
    /// Append a `user_message` journal row. Set `interrupt` when the client
    /// wants the in-flight model stream stopped at the next boundary; the
    /// transport forwards the bit unchanged. Deduplicate retries with
    /// `client_msg_id`.
    Message {
        /// Message body as the client typed it.
        text: String,
        /// When true, request interruption of the current model stream.
        interrupt: bool,
        /// Idempotency key for this POST or WebSocket send.
        client_msg_id: ClientMsgId,
        /// Images the client attached, in order. Empty for a text-only
        /// message and for any client built before attachments existed.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        attachments: Vec<Attachment>,
    },
    /// Principal-initiated capability call the model cannot start on its own.
    ///
    /// Becomes an `invoke` journal row. Dispatch still checks capability
    /// intersection and initiator rules — the frame names intent, not authority.
    Invoke {
        /// Which capability to run.
        capability: CapabilityId,
        /// Arguments as JSON; shape is capability-specific.
        args: serde_json::Value,
        /// Idempotency key for this request.
        client_msg_id: ClientMsgId,
    },
    /// Human answer to an [`ServerFrame`] approval gate (via projection) or
    /// journaled `approval_required` event.
    ///
    /// Becomes an `approval` journal row. The reducer branches on `approved`
    /// without another model call.
    Approve {
        /// Which gate this answers.
        gate_id: GateId,
        /// Whether the principal approved the pending action.
        approved: bool,
        /// Why, when declining. Shown to the model in place of the result.
        #[serde(default)]
        note: Option<String>,
        /// What the yes also covers from now on: one of the gate's offers.
        /// Refused on a decline, and when not among the offers the current
        /// config allows.
        #[serde(default)]
        remember: Option<Remember>,
        /// Idempotency key for this request.
        client_msg_id: ClientMsgId,
    },
    /// Turn auto mode on or off for one capability, for this session.
    ///
    /// Refused unless the capability's effective setting is
    /// [`Approval::AskOrAuto`].
    AutoApprove {
        /// Capability the setting covers.
        capability: CapabilityId,
        /// Whether auto mode is on.
        enabled: bool,
        /// Client deduplication key.
        client_msg_id: ClientMsgId,
    },
    /// Withdraw one remembered scope, for this session.
    ///
    /// Refused when the session does not hold it. Withdrawing a whole-tool
    /// grant is [`ClientFrame::AutoApprove`] with `enabled: false`.
    Revoke {
        /// Capability the grant is for.
        capability: CapabilityId,
        /// The scope to withdraw.
        scope: GrantScope,
        /// Client deduplication key.
        client_msg_id: ClientMsgId,
    },
    /// Hard stop: cancel the run and drain in-flight effects.
    ///
    /// Becomes a `cancel` journal row. Does not carry a reason; the terminal
    /// disposition explains the outcome to the client.
    Cancel {
        /// Idempotency key for this request.
        client_msg_id: ClientMsgId,
    },
    /// Stop waiting on one in-flight effect; it keeps running.
    ///
    /// Becomes a [`crate::types::EventBody::ToolBackgrounded`] journal row,
    /// which decrements the foreground count and may therefore produce a turn
    /// boundary immediately. This is not a cancel and not a result: the task
    /// is untouched, and its outcome arrives later as a
    /// [`crate::types::EventBody::BackgroundResult`].
    ///
    /// Only a principal may send this. A model that could background its own
    /// calls would be minting control flow.
    BackgroundTool {
        /// Which in-flight effect to stop waiting on.
        effect: EffectId,
        /// Idempotency key for this request.
        client_msg_id: ClientMsgId,
    },
    /// Pin a resolved system prompt onto a live session.
    ///
    /// Becomes an [`crate::types::EventBody::Epoch`] journal row, and the
    /// session sends `prompt` from the next turn instead of the one it was
    /// built with. The session keeps its history: this is an epoch migration,
    /// not an evict-and-respawn.
    ///
    /// The resolved text rides on the frame because a session has no view of
    /// whatever composed it — a layer store, a skills folder, a catalog — and
    /// [`EpochPin`](crate::types::EpochPin) carries only hashes. The bytes
    /// belong in a catalog keyed by `pin.bundle`; the journal holds the hash.
    ///
    /// Only a principal may send this. Changing the resolved layer stack is a
    /// pinned input, so it takes an epoch
    /// advance rather than a quiet swap — otherwise the journal could not say
    /// which prompt produced a given sequence number.
    Pin {
        /// The whole resolved system prompt, replacing the current one.
        prompt: String,
        /// What to journal for this boundary.
        pin: Box<EpochPin>,
        /// Idempotency key for this request.
        client_msg_id: ClientMsgId,
    },
    /// Ask for the turns before `before_seq`.
    ///
    /// A read: this journals nothing and changes no state. `client_msg_id` is
    /// for correlation, not idempotency, so two overlapping scroll-backs
    /// cannot be mistaken for each other.
    History {
        /// Page backwards from this row, exclusive.
        before_seq: Seq,
        /// How many turns to return.
        turns: u32,
        /// Correlation id for the reply.
        client_msg_id: ClientMsgId,
    },
    /// What this connection can run on its device. Send it first.
    ///
    /// Like [`Self::History`], journals nothing: it is about the connection,
    /// not the session, and goes when the connection does. Sending it again
    /// replaces the list. Only a connection can send it; a session reached
    /// without one refuses it.
    Hello {
        /// Device capabilities this connection will answer for.
        device: Vec<CapabilityId>,
    },
    /// A device's answer to [`ServerFrame::RunOnDevice`].
    ///
    /// Journaled as the call's result, untrusted whatever the capability
    /// declares: the device is outside the harness. Refused, with nothing
    /// journaled, unless the call is open, runs on a device, and was sent to
    /// the connection answering.
    EffectResult {
        /// The call this answers.
        effect: EffectId,
        /// Whether it worked. `false` reaches the model as a failed call.
        ok: bool,
        /// What the device produced, or why it failed. A string reaches the
        /// model as itself; anything else as JSON.
        result: serde_json::Value,
    },
}

/// One in-flight capability call, as a client sees it.
///
/// The wire form of a fact the session already holds. A transport that
/// instead tallied [`ServerFrame::ToolStarted`] against
/// [`ServerFrame::ToolResult`] to keep its own list would be reimplementing
/// bookkeeping once per transport, and two clients doing it would eventually
/// disagree with each other and with the session — frames still sitting in a
/// queue are not counted yet.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WaitingCall {
    /// Name this in [`ClientFrame::BackgroundTool`] to stop waiting on it.
    pub effect: EffectId,
    /// Which tool is running, for display.
    pub capability: CapabilityId,
    /// Whether the turn has already stopped waiting on it.
    ///
    /// Both states travel in one list because they are one fact — work the
    /// executor is still holding. Only foreground calls can be backgrounded,
    /// and only backgrounded ones are worth reminding a user about between
    /// turns, so every client filters this rather than being sent two lists
    /// it could read out of step.
    pub backgrounded: bool,
    /// How long it has been running, in milliseconds.
    ///
    /// Milliseconds rather than a `Duration` so the wire shape does not
    /// depend on serde's `{secs, nanos}` representation, and elapsed rather
    /// than a start instant because a client that started its own clock
    /// would be timing from when it connected — which, for work inherited by
    /// reconnecting, is not when the call began.
    pub elapsed_ms: u64,
    /// Arguments it was dispatched with, so a client can say what a call is
    /// *doing* and not merely which tool it is.
    ///
    /// Model-written and therefore untrusted: truncate before display, and
    /// do not let their whitespace decide a layout.
    pub args: serde_json::Value,
    /// How far it has got, for a call that runs a sub agent.
    ///
    /// `None` for every other call, and for a sub agent that has not reported
    /// yet. Elapsed time alone cannot tell a reviewer twelve minutes into a
    /// hundred model calls from one that is hung.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub progress: Option<RunProgress>,
}

/// Body of `POST /v1/sessions/{id}/fork`: make `child` a new session holding
/// this one's history through `at_seq`.
///
/// `at_seq` is rounded down to the last point the session was at rest — no
/// run open, nothing in flight, nothing owed — so a child never inherits a
/// call with no answer. Send `u64::MAX` to fork at the latest such point.
/// The client names the child, as it names every session it attaches to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ForkRequest {
    /// The new session's id, under the same principal.
    pub child: SessionId,
    /// Fork at the last rest point at or before this sequence.
    pub at_seq: Seq,
}

/// Answer to a [`ForkRequest`]: the child, and where its history was cut.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ForkResponse {
    /// The new session's id.
    pub child: SessionId,
    /// The last parent sequence the child holds.
    pub at_seq: Seq,
}

/// Body of every refused [`ForkRequest`]: a code to branch on, and words.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ForkRefusal {
    /// What went wrong, stable across releases.
    pub code: ForkRefusalCode,
    /// The same, for a person. Not stable; do not match on it.
    pub message: String,
}

/// Why a [`ForkRequest`] was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ForkRefusalCode {
    /// No verifiable bearer.
    Unauthenticated,
    /// The child is open on this replica, or another fork into it is running.
    ChildOpen,
    /// The journal will not make that child: it has history, it is the
    /// parent, or the cut is past the parent's end.
    ChildRefused,
    /// The parent never came to rest at or before the sequence asked for.
    NoRestPoint,
    /// The parent holds a row this build cannot read before the cut.
    Unreadable,
    /// The child would belong to another principal.
    OtherPrincipal,
    /// The journal failed; retrying may succeed.
    Unavailable,
    /// The fork did not finish for a reason the server cannot name.
    Internal,
}

/// One grant a session holds, as [`ServerFrame::Grants`] lists it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HeldGrant {
    /// Capability the grant is for.
    pub capability: CapabilityId,
    /// What it covers.
    pub scope: GrantScope,
}

/// What a sub agent has spent so far, against what it may spend.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunProgress {
    /// Model calls started, including the one in flight.
    pub model_calls: u32,
    /// Model calls it may make before it is stopped.
    pub model_allowance: u32,
    /// Tool calls that have returned.
    pub tool_calls: u32,
}

/// One projected frame, with the journal row it came from.
///
/// Here rather than in [`crate::project`] because [`ServerFrame::History`]
/// carries it, and the protocol module must not depend on the projection to
/// describe its own shape.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Framed {
    /// Journal sequence of the row this frame came from.
    pub seq: Seq,
    /// Wall-clock UTC timestamp in Unix epoch milliseconds of the journal row
    /// this frame came from, if recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timestamp_ms: Option<u64>,
    /// The frame itself.
    pub frame: ServerFrame,
}

/// What one stream may carry.
///
/// Two fields because there are two questions, and they do not sort together:
/// whose content may be shown, and how much of the harness may be described.

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Disclosure {
    /// Whose content may be shown. Gates [`Class::Sensitive`].
    pub content: Class,
    /// How much of the harness may be described.
    pub detail: Detail,
}

/// How much of the harness a stream may describe.
///
/// Independent of [`Class`] because the two axes run opposite:
/// [`Class::Operational`] sorts *below* [`Class::CustomerContent`], so a
/// ceiling generous enough to show a customer their own text would admit
/// every operational fact with it. And `Operational` claims only to be safe
/// for *telemetry*, which goes to operators. A customer is entitled to their
/// own content and not to the tool inventory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Detail {
    /// The conversation: user and assistant messages, interactive prompts
    /// ([`ServerFrame::ApprovalRequired`], `Behavior::AsksUser` cards), and
    /// live activity ([`ServerFrame::ToolStarted`]) — no internal tool
    /// results, model identity, counters, or harness prose.
    #[default]
    Conversation,
    /// Everything the journal holds about the run.
    ///
    /// Unavailable unless `golem-core` was built with the `diagnostic-stream`
    /// feature; see [`crate::project::diagnostic_available`].
    Diagnostic,
}

/// Why a row's content is not on the stream.
///
/// Distinct reasons rather than one flag, because a client's reader reacts
/// differently to each and an operator debugging a blank transcript needs to
/// know which happened.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Withholding {
    /// The value lives in the system of record; the journal holds a ref.
    Reference,
    /// Crypto-shredded. The structure survived and the value did not.
    Shredded,
    /// Above this stream's content ceiling.
    AboveCeiling,
    /// Harness machinery this stream's [`Detail`] does not describe.
    Machinery,
    /// Inline bytes that are not valid UTF-8.
    ///
    /// A shape the type permits and nothing produces on purpose. Named rather
    /// than dropped, because a row that vanishes from a transcript is the one
    /// failure [`ServerFrame::Withheld`] exists to prevent.
    Unreadable,
}

/// One image on a replayed [`ServerFrame::UserMessage`], for the thread to
/// render as a thumbnail. Bytes travel inline, as they do in the journal.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ServerAttachment {
    /// Raw image bytes, base64 on the wire.
    #[serde(with = "crate::types::b64::bytes")]
    pub bytes: Vec<u8>,
    /// MIME recovered from the bytes.
    pub mime: String,
}

/// A server-to-client payload on the event stream or duplex socket.
///
/// SSE carries these as named events (`id:` maps to the journaled
/// [`EventId`] when replaying through [`Envelope`]). WebSocket sends each as a
/// JSON text message. Ephemeral token chunks and durable journaled events share
/// this enum; only the journaled variants survive reconnect replay.
///
/// Adjacent tagging (`type` + `data`) is required for the same reason as
/// [`ClientFrame`]: flattened internally tagged variants cannot round-trip
/// [`EffectId`], [`ArtifactId`], or other `u128` ids through `serde_json`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(
    tag = "type",
    content = "data",
    rename_all = "snake_case",
    deny_unknown_fields
)]
pub enum ServerFrame {
    /// Incremental model text for the client UI.
    ///
    /// Emitted from `model_text_block` journal rows (via projection) or from
    /// the lease-holder tap while a block is still streaming. Not a separate
    /// journal row by itself — completed text is persisted as
    /// `model_text_block`. On reconnect, replay sends completed blocks; live
    /// attachment may still receive deltas.
    Token {
        /// Text fragment to append to the current assistant block.
        text: String,
    },
    /// Rendering of a completed `capability_result` journal row.
    ///
    /// Carries a [`ToolResultView`] summary, not the authoritative payload.
    /// Fetch full tool output from the journal or artifact APIs when needed.
    ToolResult(ToolResultView),
    /// Current quality snapshot after a `quality_signal` journal row.
    ///
    /// `evidence_seq` points at the signal row that triggered this update.
    /// Use the embedded [`QualitySnapshot`] for progress and validation state
    /// in the customer UI.
    Quality {
        /// Folded quality view at this point in the session.
        snapshot: QualitySnapshot,
        /// Sequence number of the evidence row backing this snapshot.
        evidence_seq: Seq,
    },
    /// The run ended; counters and disposition are authoritative.
    ///
    /// Every session must eventually emit one via projection. Headless runs also
    /// create a delivery obligation for outbound transports. Treat this as the
    /// final frame unless the client opens a new session.
    Terminal {
        /// Why the run stopped (`Achieved`, `Cancelled`, …).
        disposition: Terminal,
        /// Split invocation counters persisted with the terminal row.
        counters: RunCounters,
    },
    /// Announcement that a durable artifact exists.
    ///
    /// Emitted when an `artifact` journal row lands. The frame carries only
    /// the id — fetch bytes with the artifact HTTP bind path. Payload content
    /// never rides inline on the stream.
    Artifact {
        /// Stable id for `GET …/artifacts/{artifact_id}`.
        artifact_id: ArtifactId,
    },
    /// Transport-level failure that does not replace a terminal disposition.
    ///
    /// Decode errors, auth failures, and adapter faults surface here. A run
    /// that ended normally still has a separate [`ServerFrame::Terminal`].
    Error {
        /// Human-readable explanation safe to show or log at the edge.
        message: String,
        /// What kind of failure ended the turn, for a client to act on
        /// without matching `message`. Absent for a refused client frame.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        code: Option<ErrorCode>,
        /// How many times the failed call was sent, when it was sent at all.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        attempts: Option<u32>,
    },
    /// The model call failed a send and will send again after `wait_ms`.
    ///
    /// Live only, like [`Self::Waiting`], and never journaled: it says why the
    /// session is quiet right now, and a reconnecting client has no use for a
    /// wait that already ended. A turn that runs out of sends ends with an
    /// [`Self::Error`] as before.
    Retrying {
        /// What kind of failure the last send was.
        code: ErrorCode,
        /// The send that failed, counting from 1.
        attempt: u32,
        /// Sends allowed in all.
        of: u32,
        /// Milliseconds until the next send.
        wait_ms: u64,
    },
    /// A capability dispatch has started and has not returned.
    ///
    /// Needed because a client cannot offer to background a call it was never
    /// told about, and `ToolResult` only arrives once the call is over. The
    /// `effect` is what a [`ClientFrame::BackgroundTool`] must name, so a UI
    /// can round-trip this without a lookup table.
    ToolStarted {
        /// Effect the client may ask to background.
        effect: EffectId,
        /// Capability that is running, for display.
        capability: CapabilityId,
    },
    /// Confirmation that the loop stopped waiting on an effect.
    ///
    /// Rendering of a `tool_backgrounded` journal row. The work continues; a
    /// later [`ServerFrame::ToolResult`] carries its outcome.
    ToolBackgrounded {
        /// Effect no longer being waited on.
        effect: EffectId,
    },
    /// Everything the session is still waiting on, whenever that set changes.
    ///
    /// Pushed rather than answered on request. [`ClientFrame`]'s contract is
    /// that every variant maps to a journal input event, and a read does not;
    /// a request variant would be the first exception to a rule the transport
    /// edge relies on. A client that has to ask is also a client that renders
    /// stale, which is the same defect as tallying frames with a round trip
    /// added.
    ///
    /// Sent on attach as well as on change, so a reconnecting client inherits
    /// work it never saw start.
    Waiting {
        /// In-flight calls in dispatch order. Empty when nothing is running,
        /// which is itself worth sending: it is how a client learns to stop
        /// showing the last thing it was told about.
        calls: Vec<WaitingCall>,
    },
    /// Where this session's preview is being served, and for which build.
    ///
    /// Live state, sent on attach as well as on change. `artifact_id` is the
    /// build being served, which may lag the draft.
    ///
    /// The build is optional because a session can be serving before it has
    /// built anything: a scaffolded tree previews fine, and the first patch
    /// is what produces an artifact. Withholding the frame until then left a
    /// running server invisible.
    ///
    /// A client that has never seen this variant will fail to decode it —
    /// [`ServerFrame`] denies unknown fields and unknown tags on purpose, so
    /// a new frame is a version bump rather than something old clients skip.
    Preview {
        /// The build currently behind the service, if any has been made.
        artifact_id: Option<ArtifactId>,
        /// Current service state.
        status: ServiceStatus,
    },
    /// A message was journaled while a run was live, and is owed an answer.
    ///
    /// The receipt for a steer. [`Self::Waiting`] is about the turn and is
    /// sent on every change to the in-flight set, so it cannot say "heard
    /// you" about one message: it carries no id, an identical frame would
    /// have arrived anyway, and it is empty in exactly the case a user is
    /// most confused by — a session parked with nothing running.
    ///
    /// Named by `client_msg_id` because that is the only name the sender has
    /// for it, and counted because a client tallying its own outstanding
    /// messages would disagree with the session the first time one was
    /// withdrawn.
    MessageQueued {
        /// The message this acknowledges.
        client_msg_id: ClientMsgId,
        /// How many messages are owed, including this one.
        owed: u32,
    },
    /// A message journaled against this session, replayed or live.
    ///
    /// Live as well as replayed, so a client renders the conversation the
    /// same way whether or not it was the sender. Two browser tabs on one
    /// session would otherwise each show only their own sends, and neither
    /// would be wrong about what it saw. `source` distinguishes a person from
    /// a harness injection; it is not always someone typing.
    UserMessage {
        /// The message as it was journaled.
        text: String,
        /// The sender's own name for it.
        client_msg_id: ClientMsgId,
        /// Which layer produced it.
        source: EventSource,
        /// Images attached to the message. Empty for a text-only message.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        attachments: Vec<ServerAttachment>,
    },
    /// Harness-authored conversation text.
    ///
    /// A `model_text_block` written with [`EventSource::System`] stands in
    /// for a reply that never arrived — a gateway failure, most often. It
    /// must not arrive as [`Self::Token`], or it reads as the assistant's own
    /// words and comes back to the model as its own prior turn.
    Notice {
        /// The harness's words.
        text: String,
    },
    /// A row that exists and whose content this stream may not carry.
    ///
    /// It exists because absence cannot say "something was here": a shredded
    /// message projected as empty text is indistinguishable from a message
    /// nobody sent, which misrepresents a deletion as silence.
    ///
    /// It carries no [`Class`]. Which classification a withheld row held is a
    /// fact about the content, and naming it tells a reader how sensitive the
    /// thing they cannot see was.
    Withheld {
        /// What the row was.
        kind: EventKind,
        /// Why its content is not here.
        reason: Withholding,
    },
    /// A write the model chose was held for the principal.
    ///
    /// Answer with [`ClientFrame::Approve`]. Carries the arguments when their
    /// sensitivity does not exceed [`Disclosure::content`]; otherwise `args` is
    /// `Null`, `args_withheld` is `Some(Withholding::AboveCeiling)`, and
    /// `offers` is empty so the principal can still decide without leaking
    /// values above the stream's ceiling.
    ApprovalRequired {
        /// Gate to answer.
        gate_id: GateId,
        /// The held call.
        effect: EffectId,
        /// What it would run.
        capability: CapabilityId,
        /// What it would run with, or `Null` when withheld.
        args: serde_json::Value,
        /// Why `args` was omitted from the stream, when it was withheld.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        args_withheld: Option<Withholding>,
        /// What a yes may remember, narrowest first. Empty means only this
        /// call. Carries argument values, as `args` does.
        #[serde(default)]
        offers: Vec<Remember>,
    },
    /// A gate was answered, by the principal or by auto mode.
    ApprovalDecided {
        /// Gate that closed.
        gate_id: GateId,
        /// Whether the held call runs.
        approved: bool,
        /// Who answered.
        by: Approver,
    },
    /// The capabilities auto mode is on for in this session, sorted.
    AutoApproved {
        /// Capabilities whose gates are answered unasked.
        capabilities: Vec<CapabilityId>,
    },
    /// The scopes this session remembers that the config in force honours.
    Grants {
        /// Every honoured grant, sorted.
        grants: Vec<HeldGrant>,
    },
    /// A page of replayed history, answering [`ClientFrame::History`].
    ///
    /// One batch rather than a stream of loose frames, so a client knows when
    /// a page is complete and whether to offer more scroll-back. Loose frames
    /// have no end marker and would interleave with live traffic.
    History {
        /// The page, oldest first.
        frames: Vec<Framed>,
        /// Oldest row in this page, which is the next `before_seq`.
        oldest_seq: Option<Seq>,
        /// Whether any turn older than this page exists.
        more: bool,
        /// The request this answers.
        client_msg_id: ClientMsgId,
    },
    /// How far back the replayed window reaches and whether anything older exists.
    ///
    /// The attach seed is loose frames with no end marker and no statement
    /// about what lies behind them, so a client that has just connected cannot
    /// know whether to offer scroll-back without this. Carries the same
    /// `oldest_seq` and `more` fields as [`Self::History`] and nothing else —
    /// not a page, and not an answer to [`ClientFrame::History`].
    ///
    /// Like [`Self::ApprovalRequired`], this is metadata a client needs at
    /// every [`Detail`] and every content [`Class`]; it names no withheld text.
    HistoryBounds {
        /// Oldest row in the replayed window, which is the next `before_seq`.
        oldest_seq: Option<Seq>,
        /// Whether any turn older than that row exists.
        more: bool,
    },
    /// Run a device capability and answer with [`ClientFrame::EffectResult`].
    ///
    /// Sent only to the connections chosen for the call, never on the shared
    /// stream, so it always has `index: 0`. Sent again to a connection the
    /// call moves to, and after the session restarts.
    RunOnDevice {
        /// What to name in the answer.
        effect: EffectId,
        /// What to run.
        capability: CapabilityId,
        /// What to run it with. Model-written, so untrusted.
        args: serde_json::Value,
    },
}

impl ServerFrame {
    /// An [`ServerFrame::Error`] that is not a failed turn — a refused client
    /// frame, a row this build cannot read — so it carries no code.
    pub fn error(message: impl Into<String>) -> Self {
        Self::Error {
            message: message.into(),
            code: None,
            attempts: None,
        }
    }
}

/// What kind of failure an [`ServerFrame::Error`] reports.
///
/// Says what a client can do about it: wait, rephrase, sign in again, or
/// nothing. `message` stays the explanation for a person.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorCode {
    /// The gateway's content screening rejected what the model wrote. The
    /// person's own message was not refused; rephrasing usually gets past it.
    Screened,
    /// The gateway kept saying "too many requests" until the retries ran out.
    RateLimited,
    /// The gateway did not answer, failed, or is being given time to recover.
    Unavailable,
    /// The gateway would not accept this process's credentials.
    Unauthorized,
    /// The gateway refused the request itself; sending it again will not help.
    BadRequest,
    /// The model's reply ran past the output limit and was discarded whole.
    Truncated,
    /// Something in this process failed rather than anything it called.
    Internal,
}

/// A [`ServerFrame`] with the session coordinates needed for replay and resume.
///
/// This is the unit SSE and WebSocket adapters serialize. `seq` is the journal
/// sequence of the row that produced the frame (or the row the frame summarizes).
/// `session` scopes the stream: one connection per session, never multiplexed
/// across sessions for one user.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Envelope {
    /// Tenant, subject, and session this frame belongs to.
    pub session: SessionKey,
    /// Journal sequence number for ordering and `Last-Event-ID` resume.
    pub seq: Seq,
    /// Position in this session's frame stream, starting at 1.
    ///
    /// The resume cursor. [`Self::seq`] cannot serve as one: it is the journal
    /// watermark, so every frame emitted between two appends carries the same
    /// value, and streamed text has no row of its own. Two fields because
    /// there are two questions — *which journal row* and *which frame*.
    ///
    /// Assigned by whoever is streaming: the session actor for live frames, a
    /// replaying transport for frames rebuilt from journal rows. A transport
    /// that counted frames itself would be keeping per-transport bookkeeping
    /// that a second transport would reimplement and disagree with.
    pub index: u64,
    /// Wall-clock UTC timestamp in Unix epoch milliseconds, if recorded.
    ///
    /// Matches the backing [`JournalEvent::timestamp_ms`] for frames emitted
    /// from or replayed from a journal row, and the emission time for live
    /// ephemeral frames. `None` for frames replayed from rows written before
    /// timestamps existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timestamp_ms: Option<u64>,
    /// The customer-visible payload.
    pub frame: ServerFrame,
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    /// The fork route's body and answer are plain JSON objects a client in
    /// any language can write by hand.
    #[test]
    fn fork_request_and_response_are_plain_objects() {
        let request = ForkRequest {
            child: SessionId::from_raw(7),
            at_seq: Seq::from_raw(12),
        };
        let json = serde_json::to_value(request).unwrap();
        assert_eq!(json, serde_json::json!({"child": 7, "at_seq": 12}));
        assert_eq!(
            serde_json::from_value::<ForkRequest>(json).unwrap(),
            request
        );
        let answer: ForkResponse =
            serde_json::from_value(serde_json::json!({"child": 7, "at_seq": 9})).unwrap();
        assert_eq!(answer.at_seq, Seq::from_raw(9));
        let refusal: ForkRefusal = serde_json::from_value(
            serde_json::json!({"code": "no_rest_point", "message": "never at rest"}),
        )
        .unwrap();
        assert_eq!(refusal.code, ForkRefusalCode::NoRestPoint);
    }

    #[test]
    fn preview_round_trips_and_is_live_not_history() {
        let frame = ServerFrame::Preview {
            artifact_id: Some(ArtifactId::from_raw(5)),
            status: ServiceStatus::Starting,
        };
        let json = serde_json::to_string(&frame).unwrap();
        assert_eq!(serde_json::from_str::<ServerFrame>(&json).unwrap(), frame);
        assert!(json.contains("preview"));
    }

    /// A client built before codes existed sends and reads the old shape, and
    /// a failed turn says what kind of failure it was.
    #[test]
    fn an_error_frame_carries_a_code_only_when_a_turn_failed() {
        let refused = serde_json::to_value(ServerFrame::error("no")).unwrap();
        assert_eq!(
            refused,
            serde_json::json!({"type": "error", "data": {"message": "no"}})
        );
        let old: ServerFrame =
            serde_json::from_value(serde_json::json!({"type": "error", "data": {"message": "no"}}))
                .unwrap();
        assert_eq!(old, ServerFrame::error("no"));

        let failed = ServerFrame::Error {
            message: "screened".into(),
            code: Some(ErrorCode::Screened),
            attempts: Some(4),
        };
        let json = serde_json::to_value(&failed).unwrap();
        assert_eq!(json["data"]["code"], "screened");
        assert_eq!(json["data"]["attempts"], 4);
        assert_eq!(serde_json::from_value::<ServerFrame>(json).unwrap(), failed);
    }

    #[test]
    fn a_retrying_frame_says_what_failed_and_when_the_next_send_is() {
        let frame = ServerFrame::Retrying {
            code: ErrorCode::RateLimited,
            attempt: 2,
            of: 8,
            wait_ms: 1600,
        };
        let json = serde_json::to_value(&frame).unwrap();
        assert_eq!(
            json,
            serde_json::json!({
                "type": "retrying",
                "data": {"code": "rate_limited", "attempt": 2, "of": 8, "wait_ms": 1600}
            })
        );
        assert_eq!(serde_json::from_value::<ServerFrame>(json).unwrap(), frame);
    }

    /// A server before its first build is the common case on a fresh
    /// session, and it has to be sayable.
    #[test]
    fn a_preview_can_precede_any_build() {
        let frame = ServerFrame::Preview {
            artifact_id: None,
            status: ServiceStatus::Ready {
                endpoint: Endpoint {
                    scheme: Scheme::Http,
                    host: "127.0.0.1".into(),
                    port: 5173,
                    path: None,
                },
            },
        };
        let json = serde_json::to_string(&frame).unwrap();
        assert_eq!(serde_json::from_str::<ServerFrame>(&json).unwrap(), frame);
    }

    #[test]
    fn frames_construct() {
        let cancel = ClientFrame::Cancel {
            client_msg_id: ClientMsgId::from_raw(4),
        };
        assert!(matches!(cancel, ClientFrame::Cancel { .. }));
        let _ = ClientFrame::Message {
            text: "hi".into(),
            interrupt: false,
            client_msg_id: ClientMsgId::from_raw(1),
            attachments: vec![],
        };
        let _ = ClientFrame::Invoke {
            capability: CapabilityId::Search,
            args: serde_json::json!({}),
            client_msg_id: ClientMsgId::from_raw(2),
        };
        let _ = ClientFrame::Approve {
            gate_id: GateId::from_raw(1),
            approved: true,
            note: None,
            remember: None,
            client_msg_id: ClientMsgId::from_raw(3),
        };
        let env = Envelope {
            session: SessionKey::new(
                TenantId::from_raw(1),
                SubjectId::from_raw(1),
                SessionId::from_raw(1),
            ),
            seq: Seq::from_raw(1),
            index: 1,
            timestamp_ms: None,
            frame: ServerFrame::Token { text: "t".into() },
        };
        assert!(matches!(env.frame, ServerFrame::Token { .. }));
        let _ = ServerFrame::error("e");
        let _ = ServerFrame::Artifact {
            artifact_id: ArtifactId::from_raw(1),
        };
        let _ = ServerFrame::Terminal {
            disposition: Terminal::Achieved,
            counters: RunCounters::default(),
        };
    }

    /// The frames name effects by `EffectId`, so a client cannot ask about
    /// something the journal cannot identify, and a transport needs no
    /// side table to translate what it was told.
    #[test]
    fn the_backgrounding_frames_round_trip() {
        let effect = EffectId::new(
            SessionId::from_raw(1),
            EpochId::INITIAL,
            Seq::from_raw(3),
            EffectPath::root(0),
        );

        let client = ClientFrame::BackgroundTool {
            effect: effect.clone(),
            client_msg_id: ClientMsgId::from_raw(7),
        };
        let json = serde_json::to_string(&client).expect("serialize");
        assert_eq!(
            serde_json::from_str::<ClientFrame>(&json).expect("deserialize"),
            client
        );
        assert!(json.contains("background_tool"), "got {json}");

        for frame in [
            ServerFrame::ToolStarted {
                effect: effect.clone(),
                capability: CapabilityId::Search,
            },
            ServerFrame::ToolBackgrounded { effect },
        ] {
            let json = serde_json::to_string(&frame).expect("serialize");
            assert_eq!(
                serde_json::from_str::<ServerFrame>(&json).expect("deserialize"),
                frame
            );
        }
    }

    /// Every new frame round-trips, because a transport that cannot decode
    /// what a session emits is a transport that drops history silently.
    #[test]
    fn the_replay_frames_round_trip() {
        let effect = EffectId::new(
            SessionId::from_raw(1),
            EpochId::INITIAL,
            Seq::from_raw(3),
            EffectPath::root(0),
        );
        let frames = vec![
            ServerFrame::UserMessage {
                text: "what changed?".into(),
                client_msg_id: ClientMsgId::from_raw(1),
                source: EventSource::Transport,
                attachments: vec![],
            },
            ServerFrame::Notice {
                text: "the gateway refused".into(),
            },
            ServerFrame::Withheld {
                kind: EventKind::UserMessage,
                reason: Withholding::Shredded,
            },
            ServerFrame::ApprovalRequired {
                gate_id: GateId::from_raw(4),
                effect: effect.clone(),
                capability: CapabilityId::ApplyPatch,
                args: serde_json::json!({ "patch": "p" }),
                args_withheld: None,
                offers: vec![Remember::Tool],
            },
            ServerFrame::ApprovalDecided {
                gate_id: GateId::from_raw(4),
                approved: true,
                by: Approver::Principal,
            },
            ServerFrame::AutoApproved {
                capabilities: vec![CapabilityId::ApplyPatch],
            },
            ServerFrame::Grants {
                grants: vec![HeldGrant {
                    capability: CapabilityId::ApplyPatch,
                    scope: GrantScope::Domain {
                        domain: "acme.com".into(),
                    },
                }],
            },
            ServerFrame::History {
                frames: vec![Framed {
                    seq: Seq::from_raw(9),
                    timestamp_ms: Some(1_733_800_000_000),
                    frame: ServerFrame::Token { text: "hi".into() },
                }],
                oldest_seq: Some(Seq::from_raw(9)),
                more: true,
                client_msg_id: ClientMsgId::from_raw(2),
            },
            ServerFrame::HistoryBounds {
                oldest_seq: Some(Seq::from_raw(9)),
                more: true,
            },
            ServerFrame::ToolBackgrounded { effect },
        ];
        for frame in frames {
            let json = serde_json::to_string(&frame).expect("serialize");
            assert_eq!(
                serde_json::from_str::<ServerFrame>(&json).expect("deserialize"),
                frame,
                "got {json}"
            );
        }

        let ask = ClientFrame::History {
            before_seq: Seq::from_raw(9),
            turns: 3,
            client_msg_id: ClientMsgId::from_raw(3),
        };
        let json = serde_json::to_string(&ask).expect("serialize");
        assert_eq!(
            serde_json::from_str::<ClientFrame>(&json).expect("deserialize"),
            ask
        );
    }

    /// A transport that says nothing discloses least, so the default is the
    /// closed end of both axes.
    #[test]
    fn disclosure_defaults_to_the_narrow_end() {
        let quiet = Disclosure::default();
        assert_eq!(quiet.detail, Detail::Conversation);
        assert_eq!(quiet.content, Class::Operational);
    }

    #[test]
    fn an_approve_without_a_note_still_parses() {
        let frame: ClientFrame = serde_json::from_str(
            r#"{"type":"approve","data":{"gate_id":1,"approved":true,"client_msg_id":2}}"#,
        )
        .expect("an older client's approve");
        assert!(matches!(
            frame,
            ClientFrame::Approve {
                note: None,
                remember: None,
                ..
            }
        ));
    }

    #[test]
    fn approve_and_revoke_carry_grants() {
        let approve = ClientFrame::Approve {
            gate_id: GateId::from_raw(4),
            approved: true,
            note: None,
            remember: Some(Remember::Scope(GrantScope::Kind {
                kind: vec!["\"Customer\"".into()],
            })),
            client_msg_id: ClientMsgId::from_raw(5),
        };
        let back: ClientFrame =
            serde_json::from_str(&serde_json::to_string(&approve).unwrap()).unwrap();
        assert_eq!(back, approve);

        let revoke = ClientFrame::Revoke {
            capability: CapabilityId::ApplyPatch,
            scope: GrantScope::Kind {
                kind: vec!["\"Customer\"".into()],
            },
            client_msg_id: ClientMsgId::from_raw(6),
        };
        let back: ClientFrame =
            serde_json::from_str(&serde_json::to_string(&revoke).unwrap()).unwrap();
        assert_eq!(back, revoke);
    }

    #[test]
    fn a_message_frame_round_trips_with_and_without_attachments() {
        // Old client: no `attachments` key at all still decodes, defaulting empty.
        let old = r#"{"type":"message","data":{"text":"hi","interrupt":false,"client_msg_id":1}}"#;
        let frame: ClientFrame = serde_json::from_str(old).unwrap();
        match frame {
            ClientFrame::Message {
                ref attachments, ..
            } => assert!(attachments.is_empty()),
            _ => panic!("expected Message, got {frame:?}"),
        }

        // New client: one PNG attachment round-trips.
        let with = ClientFrame::Message {
            text: "look".into(),
            interrupt: false,
            client_msg_id: ClientMsgId::from_raw(2),
            attachments: vec![Attachment {
                bytes: vec![1, 2, 3],
                mime: "image/png".into(),
            }],
        };
        let json = serde_json::to_string(&with).unwrap();
        let back: ClientFrame = serde_json::from_str(&json).unwrap();
        match back {
            ClientFrame::Message { attachments, .. } => {
                assert_eq!(attachments.len(), 1);
                assert_eq!(attachments[0].mime, "image/png");
                assert_eq!(attachments[0].bytes, vec![1, 2, 3]);
            }
            _ => panic!("expected Message"),
        }
    }

    /// The device frames are plain tagged JSON a phone can write by hand.
    #[test]
    fn the_device_frames_round_trip_with_their_tags() {
        let effect = EffectId::new(
            SessionId::from_raw(1),
            EpochId::INITIAL,
            Seq::from_raw(3),
            EffectPath::root(0),
        );
        let photo = CapabilityId::new("take_photo").unwrap();

        assert_eq!(
            serde_json::to_value(ClientFrame::Hello {
                device: vec![photo]
            })
            .unwrap(),
            serde_json::json!({"type": "hello", "data": {"device": ["take_photo"]}})
        );

        let client = [
            (
                ClientFrame::Hello {
                    device: vec![photo],
                },
                "hello",
            ),
            (
                ClientFrame::EffectResult {
                    effect: effect.clone(),
                    ok: true,
                    result: serde_json::json!({"photo": "p.jpg"}),
                },
                "effect_result",
            ),
        ];
        for (frame, tag) in client {
            let json = serde_json::to_string(&frame).unwrap();
            assert_eq!(serde_json::from_str::<ClientFrame>(&json).unwrap(), frame);
            let value: serde_json::Value = serde_json::from_str(&json).unwrap();
            assert_eq!(value["type"], tag, "got {json}");
        }

        let ask = ServerFrame::RunOnDevice {
            effect,
            capability: photo,
            args: serde_json::json!({"lens": "back"}),
        };
        let json = serde_json::to_string(&ask).unwrap();
        assert_eq!(serde_json::from_str::<ServerFrame>(&json).unwrap(), ask);
        let value: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(value["type"], "run_on_device", "got {json}");
        assert_eq!(value["data"]["capability"], "take_photo");
        assert_eq!(value["data"]["args"], serde_json::json!({"lens": "back"}));
    }

    #[test]
    fn envelope_and_framed_round_trip_with_and_without_timestamp_ms() {
        let session = SessionKey::new(
            TenantId::from_raw(1),
            SubjectId::from_raw(2),
            SessionId::from_raw(3),
        );

        // `None` omits `timestamp_ms` on serialization and decodes from legacy JSON.
        let legacy_env = Envelope {
            session,
            seq: Seq::from_raw(4),
            index: 2,
            timestamp_ms: None,
            frame: ServerFrame::Token { text: "hi".into() },
        };
        let legacy_json = serde_json::to_value(&legacy_env).unwrap();
        assert!(legacy_json.get("timestamp_ms").is_none());
        assert_eq!(
            serde_json::from_value::<Envelope>(legacy_json).unwrap(),
            legacy_env
        );

        // `Some` persists and round-trips `timestamp_ms`.
        let stamped_env = Envelope {
            timestamp_ms: Some(1_733_800_000_123),
            ..legacy_env
        };
        let stamped_json = serde_json::to_value(&stamped_env).unwrap();
        assert_eq!(stamped_json["timestamp_ms"], 1_733_800_000_123_u64);
        assert_eq!(
            serde_json::from_value::<Envelope>(stamped_json).unwrap(),
            stamped_env
        );

        // `Framed` obeys the same backward-compatibility contract.
        let legacy_framed = Framed {
            seq: Seq::from_raw(4),
            timestamp_ms: None,
            frame: ServerFrame::Token { text: "hi".into() },
        };
        let legacy_framed_json = serde_json::to_value(&legacy_framed).unwrap();
        assert!(legacy_framed_json.get("timestamp_ms").is_none());
        assert_eq!(
            serde_json::from_value::<Framed>(legacy_framed_json).unwrap(),
            legacy_framed
        );

        let stamped_framed = Framed {
            timestamp_ms: Some(1_733_800_000_456),
            ..legacy_framed
        };
        let stamped_framed_json = serde_json::to_value(&stamped_framed).unwrap();
        assert_eq!(stamped_framed_json["timestamp_ms"], 1_733_800_000_456_u64);
        assert_eq!(
            serde_json::from_value::<Framed>(stamped_framed_json).unwrap(),
            stamped_framed
        );
    }
}
