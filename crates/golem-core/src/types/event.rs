//! Journaled event bodies and the envelope that wraps them.
//!
//! [`EventBody`] is the authoritative vocabulary of the session log.
//! [`ToolResultView`] is a projection-only rendering — not a journal kind.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::types::budget::{BudgetAllowance, BudgetKind};
use crate::types::capability::{Approval, CapabilityId};
use crate::types::class::{Class, EventSource, Trust};
use crate::types::compat::EpochPin;
use crate::types::delivery::DeliveryResult;
use crate::types::grant::{GrantScope, Remember};
use crate::types::hash::ContentDigest;
use crate::types::ids::{
    ArtifactId, BlockIndex, ChildHint, ClientMsgId, EffectId, EventId, Fence, GateId, Seq,
    SessionKey,
};
use crate::types::label::FlowLabel;
use crate::types::outcome::Outcome;
use crate::types::payload::Payload;
use crate::types::quality::QualitySignal;
use crate::types::terminal::{RunCounters, Terminal};

/// Authoritative journaled event body.
///
/// Every row in the session log deserializes to one of these variants. There is
/// no `tool_result` kind — model-facing tool results are derived from
/// [`EventBody::CapabilityResult`] by projection.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "body", rename_all = "snake_case")]
#[allow(clippy::large_enum_variant)]
pub enum EventBody {
    /// User or principal text arriving from a transport.
    ///
    /// Unfenced and deduplicated by `client_msg_id`. When `interrupt` is true
    /// and a run is live, the reducer treats this as steering rather than a
    /// new run.
    UserMessage {
        /// Message payload, classified at the transport.
        text: Payload,
        /// Whether this message should interrupt an in-flight run.
        interrupt: bool,
        /// Client deduplication key; retries with the same id append once.
        client_msg_id: ClientMsgId,
        /// Which layer produced the event, for classification policy.
        source: EventSource,
        /// Images attached to this message, bytes inline. Empty for a
        /// text-only message and for any row written before attachments
        /// existed.
        #[serde(
            default,
            skip_serializing_if = "Vec::is_empty",
            with = "crate::types::b64::payloads"
        )]
        attachments: Vec<Payload>,
    },
    /// Answer to an [`EventBody::ApprovalRequired`] gate. Approved, the held
    /// call runs as the principal's own choice. Declined, the model gets a
    /// failed result and the turn goes on.
    Approval {
        /// Gate being decided.
        gate_id: GateId,
        /// Whether the principal approved the pending action.
        approved: bool,
        /// Optional free-text note recorded with the decision.
        note: Option<String>,
        /// What the yes also covers from now on. Only on an approval, and
        /// only one of the gate's offers.
        #[serde(default)]
        remember: Option<Remember>,
        /// Who answered.
        by: Approver,
        /// Client deduplication key.
        client_msg_id: ClientMsgId,
    },
    /// The first row a forked session writes of its own: whose history it
    /// holds, and through which sequence.
    ///
    /// Lands at `at_seq + 1` in the child, after the prefix it inherited
    /// copy-on-write. The parent's journal is untouched; a fork is a read of
    /// the parent and a create. Written by `golem_core::runtime::fork`.
    Fork {
        /// The session whose prefix this one inherited.
        parent: SessionKey,
        /// The last parent sequence this session inherited.
        at_seq: Seq,
        /// Whether inherited bundle content carries over. Always `true`
        /// today: a fork keeps its parent's compiled spec.
        bundle_inherited: bool,
    },
    /// Principal or user request to stop the current run.
    Cancel {
        /// Client deduplication key.
        client_msg_id: ClientMsgId,
    },
    /// Messages that were owed when a `cancel` arrived, and so never reached
    /// a prompt.
    ///
    /// Written by the loop after [`EventBody::Cancel`] folds. Folding it
    /// changes nothing — the queue was cleared by the cancel — but the
    /// transcript reads it to render those messages as withdrawn. Journaled
    /// rather than derived at replay because "the model was never told this"
    /// is the audit record itself: derived, it is versioned by whatever
    /// release policy the code currently has, so an old journal would
    /// reconstruct a prompt the model was never given.
    MessagesWithdrawn {
        /// The withdrawn messages, in the order they were journaled.
        messages: Vec<EventId>,
    },
    /// Deferred tools dropped from the model's view when a run opened.
    ///
    /// Written by the driver after the fold emits
    /// [`crate::types::Effect::UnloadTools`]. The fold already dropped them
    /// when the run opened, so replay reproduces the decision; this row is
    /// the record the transcript, the trace and the stats read, as
    /// [`EventBody::MessagesWithdrawn`] is for a cancel.
    ToolsUnloaded {
        /// The dropped tools, in id order.
        tools: Vec<CapabilityId>,
        /// The event whose fold decided this unload, when recorded by a
        /// version that tracks it. Older rows omit this field.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        decision_seq: Option<Seq>,
    },
    /// Request to truncate the journal prefix back to `to_seq`.
    ///
    /// Defined and serialized; reducer handling is not yet implemented.
    Revert {
        /// Target sequence to revert to.
        to_seq: Seq,
        /// Client deduplication key.
        client_msg_id: ClientMsgId,
    },
    /// Principal-initiated capability call, unfenced like a user message.
    ///
    /// Consumed by whichever lease holder is current. Only capabilities whose
    /// [`crate::types::Initiator`] allows principals may be invoked this way.
    Invoke {
        /// Capability being invoked.
        capability: CapabilityId,
        /// JSON arguments, validated against the capability schema at dispatch.
        args: Value,
        /// Client deduplication key.
        client_msg_id: ClientMsgId,
    },
    /// Durable, addressable output attached to the session.
    ///
    /// Defined and serialized; reducer handling is not yet implemented.
    Artifact {
        /// Stable artifact address.
        artifact_id: ArtifactId,
        /// Previous artifact this one replaces, if any.
        supersedes: Option<ArtifactId>,
        /// Artifact payload, classified at creation.
        payload: Payload,
    },
    /// Completed model text block from the executor.
    ModelTextBlock {
        /// Block index within the model response stream.
        block: u32,
        /// Text payload, classified at the model adapter.
        text: Payload,
        /// Source layer for governance rules.
        source: EventSource,
        /// Model that produced the block, resolved at the adapter.
        ///
        /// Absent on a journal row written before this field existed, and on
        /// text the harness emitted itself ([`EventSource::System`]), which no
        /// model produced. Attribution belongs here rather than packed into
        /// `text`: a reader that recovers it by prefix also strips that prefix
        /// from any other text that happens to start with it.
        #[serde(default)]
        model: Option<String>,
    },
    /// Model-emitted tool call before dispatch completes.
    ///
    /// Pairs with a later [`EventBody::CapabilityResult`] via `effect`.
    ToolCall {
        /// Effect id assigned at emission; links to the result event.
        effect: EffectId,
        /// Capability the model requested.
        capability: CapabilityId,
        /// Block index within the model response.
        block: BlockIndex,
        /// Raw JSON arguments from the model.
        args: Value,
        /// Program-counter label at the call site for nested dispatch checks.
        pc_label: FlowLabel,
    },
    /// Model stream ended before completion.
    ModelInterrupted {
        /// Why the stream stopped.
        cause: InterruptCause,
    },
    /// Authoritative outcome of a foreground capability dispatch.
    ///
    /// The reducer branches on `outcome` only; `payload` is opaque to the loop.
    CapabilityResult {
        /// Effect id linking back to [`EventBody::ToolCall`] or [`EventBody::Invoke`].
        effect: EffectId,
        /// Capability that ran.
        capability: CapabilityId,
        /// Domain-agnostic outcome the reducer understands.
        outcome: Outcome,
        /// Opaque result body for projection and `derive()`.
        payload: Payload,
        /// Highest class present in the result, assigned at the adapter.
        classification: Class,
        /// Trust of the result content, taken from the capability declaration
        /// at the adapter.
        ///
        /// [`Trust::Untrusted`] taints the session's flow label, so a later
        /// model-initiated *mutating* dispatch is refused unless the scope bind
        /// overwrote the authority fields its declaration names. Reads are
        /// unaffected. Defaults to [`Trust::Untrusted`] when absent from an
        /// older journal row, which fails closed.
        #[serde(default)]
        trust: Trust,
        /// Counters from a sub agent, attributed to this session's subtree.
        ///
        /// `None` for every capability that is not a delegation, which is why
        /// it defaults: a row written before delegation existed folds to the
        /// state it always did.
        ///
        /// It rides on the result rather than being added by the executor
        /// because counters must be reproducible by folding the journal. A
        /// fold that depended on something outside the log would make a replay
        /// disagree with the run it is replaying.
        #[serde(default)]
        subtree: Option<RunCounters>,
        /// Deferred tools this result loaded into the model's view.
        ///
        /// Filled by the driver when it journals the result, from the call's
        /// arguments and the session's tool search policy. Empty for every
        /// capability that loads nothing, and on rows written before tool
        /// search existed; the fold ignores any id that is not deferred.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        loads: Vec<CapabilityId>,
        /// True when this result is a pre-execution refusal or decline (the
        /// capability handler never ran). False on executed calls and legacy
        /// rows, failing closed so executed failures still count as mutations.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        refused: bool,
        /// Model block index when initiated by the model.
        block: BlockIndex,
    },
    /// Authoritative outcome of a backgrounded capability.
    ///
    /// Same semantics as [`EventBody::CapabilityResult`] but not tied to a
    /// model block.
    BackgroundResult {
        /// Effect id of the backgrounded call.
        effect: EffectId,
        /// Capability that ran.
        capability: CapabilityId,
        /// Outcome for reducer branching.
        outcome: Outcome,
        /// Opaque payload.
        payload: Payload,
        /// Data class assigned at the adapter.
        classification: Class,
        /// Trust of the result content, taken from the capability declaration.
        /// Taints the session flow label exactly as a foreground result does.
        #[serde(default)]
        trust: Trust,
        /// Counters from a sub agent, attributed to this session's subtree.
        ///
        /// Present here as well as on
        /// [`EventBody::CapabilityResult`] because backgrounding is exactly
        /// what a slow sub agent invites, and a delegation that landed on this
        /// path instead would otherwise have its spend silently dropped.
        #[serde(default)]
        subtree: Option<RunCounters>,
    },
    /// Remaining budget for one [`BudgetKind`] after consumption.
    Budget {
        /// Which counter was updated.
        budget_kind: BudgetKind,
        /// Remaining units after the update.
        remaining: u32,
    },
    /// Budget reserved for an anticipated child session.
    BudgetReserved {
        /// Hint correlating reservation with child creation.
        child_hint: ChildHint,
        /// Allowance granted to the child.
        allowance: BudgetAllowance,
    },
    /// Epoch boundary pinning resolved configuration.
    Epoch {
        /// Frozen bundle, runtime, and experiment assignment.
        pin: EpochPin,
    },
    /// A model-chosen write was held for the principal instead of refused.
    ///
    /// Written by the actor at dispatch. The fold keeps the gate open until
    /// a matching [`EventBody::Approval`], a cancel, or an interrupt.
    ApprovalRequired {
        /// Gate the principal must answer.
        gate_id: GateId,
        /// The held call, as dispatched by its `ToolCall` row.
        effect: EffectId,
        /// What the held call would run.
        capability: CapabilityId,
        /// The effective approval setting when the gate was raised.
        mode: Approval,
        /// What a yes may remember, narrowest first, as computed under the
        /// policy at hold. Replay reads these and never extracts again.
        /// `None` on rows written before grants, which fold by the
        /// auto-mode rule alone.
        #[serde(default)]
        offers: Option<Vec<Remember>>,
    },
    /// A tool call moved to the background set.
    ///
    /// Unfenced and deduplicated like the other principal-initiated inputs.
    /// Only a principal may background a call, so a retry of one is a retry of
    /// a client request and belongs under the same idempotency rule — without
    /// it, repeat safety rested on the executor's in-memory `backgrounded`
    /// flag, which does not survive a refold.
    ToolBackgrounded {
        /// Effect id of the backgrounded call.
        effect: EffectId,
        /// Client deduplication key.
        client_msg_id: ClientMsgId,
    },
    /// The principal turned auto mode on or off for one capability.
    ///
    /// While on, a gate raised under [`Approval::AskOrAuto`] for that
    /// capability is answered by the harness and the turn does not suspend.
    /// Lasts until turned off or the session ends.
    AutoApprove {
        /// Capability the setting covers.
        capability: CapabilityId,
        /// Whether auto mode is on.
        enabled: bool,
        /// Client deduplication key.
        client_msg_id: ClientMsgId,
    },
    /// The principal withdrew one remembered scope.
    ///
    /// Withdrawing a whole-tool grant is `AutoApprove { enabled: false }`.
    GrantRevoked {
        /// Capability the grant was for.
        capability: CapabilityId,
        /// The scope withdrawn.
        scope: GrantScope,
        /// Client deduplication key.
        client_msg_id: ClientMsgId,
    },
    /// Run ended with a terminal disposition and counters.
    Terminal {
        /// How the run ended.
        disposition: Terminal,
        /// Per-run counters folded into operator views.
        counters: RunCounters,
    },
    /// Runtime revoked authorization before the next loop boundary.
    AuthzRevoked {
        /// Human-readable reason journaled for audit.
        reason: String,
    },
    /// Validator or adapter quality measurement.
    ///
    /// Never produced by the model.
    QualitySignal(QualitySignal),
    /// Checksummed reducer snapshot for fast replay.
    Checkpoint {
        /// Sequence through which the snapshot is valid.
        at_seq: Seq,
        /// Digest of the folded state at `at_seq`.
        state_digest: ContentDigest,
    },
    /// Outbound transport confirmed delivery of a journaled obligation.
    DeliveryAck {
        /// Event whose delivery was acknowledged.
        event_id: EventId,
        /// Whether delivery succeeded.
        result: DeliveryResult,
    },
    /// The prompt now carries rows up to `through` by reference.
    ///
    /// A boundary, not a summary: nothing is rewritten and nothing is
    /// generated. The transcript renders each settled row at or before
    /// `through` as a one-line reference the model can `expand`, and every
    /// row after it verbatim — see [`crate::window`]. Journaled rather than
    /// recomputed so that replay rebuilds the prompt the model was actually
    /// shown, even after the limits that chose the boundary have changed.
    ///
    /// The fold ignores it.
    Compaction {
        /// The last row that may render by reference.
        through: Seq,
    },
    /// Hard boundary between tasks in a single long-lived session.
    ///
    /// Rows at or before `through` are omitted from the prompt (while remaining
    /// in the journal for scrollback and explicit `expand`). Written only when
    /// idle with no unsettled calls; resets `State::flow` to `Operational /
    /// Trusted` only when `!mutated_while_untrusted`.
    TaskBoundary {
        /// The last row of the ended task.
        through: Seq,
        /// Principal invocation deduplication key, persisted atomically so
        /// retries across actor restarts remain idempotent.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        client_msg_id: Option<ClientMsgId>,
    },
    /// What the model was told about its build, its quality, and its context.
    ///
    /// Written by the driver before a model call when one of them has changed.
    /// Journaled rather than recomputed, as `Compaction` is, so replay shows
    /// the line the model was shown. The fold ignores it.
    ContextStatus {
        /// The artifact the working tree should match.
        artifact: Option<ArtifactId>,
        /// Quality at this boundary.
        quality: crate::types::quality::QualitySnapshot,
        /// Evictable bytes after the boundary, as `window::boundary` counts them.
        verbatim_bytes: u64,
        /// Rows rendering by reference.
        references: u32,
    },
    /// What cross-session recall placed in this session's context.
    ///
    /// Written once, as a session's first row, so the recalled set is a fact
    /// the log holds rather than a store read repeated on every resume — a
    /// store that changed between two replays would otherwise show the model
    /// two different pasts. `digest` is over
    /// [`recall_bytes`](crate::knowledge::recall_bytes), the same bytes
    /// `ResolutionInputs::knowledge` hashes into a pin.
    ///
    /// The fold ignores it.
    KnowledgeRecalled {
        /// The bounded set, at each entry's own class.
        recalled: crate::types::knowledge::Recalled,
        /// Digest of the set's canonical bytes.
        digest: ContentDigest,
    },
    /// Named timer fired by the runtime.
    ///
    /// Defined and serialized; reducer handling is not yet implemented.
    TimerFired {
        /// Timer name registered with the runtime.
        name: String,
    },
}

/// The discriminant of an [`EventBody`], without its payload.
///
/// Readers key behaviour off the kind — a rail colours by it, a projection
/// filters by it. Handing them a `&str` meant every such site spelled the
/// name out again, and a misspelling matched nothing silently. This is the
/// one list; [`EventBody::kind_name`] renders it rather than repeating it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EventKind {
    /// User or principal text arriving from a transport.
    UserMessage,
    /// Principal decision on a typed approval gate.
    Approval,
    /// First own row of a session forked from another.
    Fork,
    /// Principal or user request to stop the current run.
    Cancel,
    /// Messages owed when a cancel arrived, never delivered to a prompt.
    MessagesWithdrawn,
    /// Deferred tools dropped from the model's view when a run opened.
    ToolsUnloaded,
    /// Request to truncate the journal prefix back to `to_seq`.
    Revert,
    /// Principal-initiated capability call, unfenced like a user message.
    Invoke,
    /// Durable, addressable output attached to the session.
    Artifact,
    /// Completed model text block from the executor.
    ModelTextBlock,
    /// Model-emitted tool call before dispatch completes.
    ToolCall,
    /// Model stream ended before completion.
    ModelInterrupted,
    /// Authoritative outcome of a foreground capability dispatch.
    CapabilityResult,
    /// Authoritative outcome of a backgrounded capability.
    BackgroundResult,
    /// Remaining budget for one [`BudgetKind`] after consumption.
    Budget,
    /// Budget reserved for an anticipated child session.
    BudgetReserved,
    /// Epoch boundary pinning resolved configuration.
    Epoch,
    /// A model-chosen write held for the principal instead of refused.
    ApprovalRequired,
    /// A tool call moved to the background set.
    ToolBackgrounded,
    /// The principal turned auto mode on or off for one capability.
    AutoApprove,
    /// The principal withdrew one remembered scope.
    GrantRevoked,
    /// Run ended with a terminal disposition and counters.
    Terminal,
    /// Runtime revoked authorization before the next loop boundary.
    AuthzRevoked,
    /// Validator or adapter quality measurement.
    QualitySignal,
    /// Checksummed reducer snapshot for fast replay.
    Checkpoint,
    /// Outbound transport confirmed delivery of a journaled obligation.
    DeliveryAck,
    /// Rows up to a boundary now render by reference.
    Compaction,
    /// Hard boundary separating tasks in one long-lived session.
    TaskBoundary,
    /// Snapshot of build, quality, and context size shown to the model.
    ContextStatus,
    /// The set cross-session recall placed in context.
    KnowledgeRecalled,
    /// Named timer fired by the runtime.
    TimerFired,
}

impl EventKind {
    /// The wire name, as it appears in a journal dump.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::UserMessage => "user_message",
            Self::Approval => "approval",
            Self::Fork => "fork",
            Self::Cancel => "cancel",
            Self::MessagesWithdrawn => "messages_withdrawn",
            Self::ToolsUnloaded => "tools_unloaded",
            Self::Revert => "revert",
            Self::Invoke => "invoke",
            Self::Artifact => "artifact",
            Self::ModelTextBlock => "model_text_block",
            Self::ToolCall => "tool_call",
            Self::ModelInterrupted => "model_interrupted",
            Self::CapabilityResult => "capability_result",
            Self::BackgroundResult => "background_result",
            Self::Budget => "budget",
            Self::BudgetReserved => "budget_reserved",
            Self::Epoch => "epoch",
            Self::ApprovalRequired => "approval_required",
            Self::ToolBackgrounded => "tool_backgrounded",
            Self::AutoApprove => "auto_approve",
            Self::GrantRevoked => "grant_revoked",
            Self::Terminal => "terminal",
            Self::AuthzRevoked => "authz_revoked",
            Self::QualitySignal => "quality_signal",
            Self::Checkpoint => "checkpoint",
            Self::DeliveryAck => "delivery_ack",
            Self::Compaction => "compaction",
            Self::TaskBoundary => "task_boundary",
            Self::ContextStatus => "context_status",
            Self::KnowledgeRecalled => "knowledge_recalled",
            Self::TimerFired => "timer_fired",
        }
    }

    /// Every kind, so a reader can prove it handles the whole set.
    #[must_use]
    pub fn all() -> &'static [Self] {
        &[
            Self::UserMessage,
            Self::Approval,
            Self::Fork,
            Self::Cancel,
            Self::MessagesWithdrawn,
            Self::ToolsUnloaded,
            Self::Revert,
            Self::Invoke,
            Self::Artifact,
            Self::ModelTextBlock,
            Self::ToolCall,
            Self::ModelInterrupted,
            Self::CapabilityResult,
            Self::BackgroundResult,
            Self::Budget,
            Self::BudgetReserved,
            Self::Epoch,
            Self::ApprovalRequired,
            Self::ToolBackgrounded,
            Self::AutoApprove,
            Self::GrantRevoked,
            Self::Terminal,
            Self::AuthzRevoked,
            Self::QualitySignal,
            Self::Checkpoint,
            Self::DeliveryAck,
            Self::Compaction,
            Self::TaskBoundary,
            Self::ContextStatus,
            Self::KnowledgeRecalled,
            Self::TimerFired,
        ]
    }
}

impl core::fmt::Display for EventKind {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl EventBody {
    /// Stable snake_case kind string for storage and unknown-kind recovery.
    pub fn kind_name(&self) -> &'static str {
        self.kind().as_str()
    }

    /// This event's discriminant, without its payload.
    #[must_use]
    pub fn kind(&self) -> EventKind {
        match self {
            Self::UserMessage { .. } => EventKind::UserMessage,
            Self::Approval { .. } => EventKind::Approval,
            Self::Fork { .. } => EventKind::Fork,
            Self::Cancel { .. } => EventKind::Cancel,
            Self::MessagesWithdrawn { .. } => EventKind::MessagesWithdrawn,
            Self::ToolsUnloaded { .. } => EventKind::ToolsUnloaded,
            Self::Revert { .. } => EventKind::Revert,
            Self::Invoke { .. } => EventKind::Invoke,
            Self::Artifact { .. } => EventKind::Artifact,
            Self::ModelTextBlock { .. } => EventKind::ModelTextBlock,
            Self::ToolCall { .. } => EventKind::ToolCall,
            Self::ModelInterrupted { .. } => EventKind::ModelInterrupted,
            Self::CapabilityResult { .. } => EventKind::CapabilityResult,
            Self::BackgroundResult { .. } => EventKind::BackgroundResult,
            Self::Budget { .. } => EventKind::Budget,
            Self::BudgetReserved { .. } => EventKind::BudgetReserved,
            Self::Epoch { .. } => EventKind::Epoch,
            Self::ApprovalRequired { .. } => EventKind::ApprovalRequired,
            Self::ToolBackgrounded { .. } => EventKind::ToolBackgrounded,
            Self::AutoApprove { .. } => EventKind::AutoApprove,
            Self::GrantRevoked { .. } => EventKind::GrantRevoked,
            Self::Terminal { .. } => EventKind::Terminal,
            Self::AuthzRevoked { .. } => EventKind::AuthzRevoked,
            Self::QualitySignal(_) => EventKind::QualitySignal,
            Self::Checkpoint { .. } => EventKind::Checkpoint,
            Self::DeliveryAck { .. } => EventKind::DeliveryAck,
            Self::Compaction { .. } => EventKind::Compaction,
            Self::TaskBoundary { .. } => EventKind::TaskBoundary,
            Self::ContextStatus { .. } => EventKind::ContextStatus,
            Self::KnowledgeRecalled { .. } => EventKind::KnowledgeRecalled,
            Self::TimerFired { .. } => EventKind::TimerFired,
        }
    }

    /// Whether this is an unfenced input event deduplicated by `client_msg_id`.
    pub fn is_input(&self) -> bool {
        matches!(
            self,
            Self::UserMessage { .. }
                | Self::Approval { .. }
                | Self::Fork { .. }
                | Self::Cancel { .. }
                | Self::Revert { .. }
                | Self::Invoke { .. }
                | Self::ToolBackgrounded { .. }
                | Self::AutoApprove { .. }
                | Self::GrantRevoked { .. }
        )
    }

    /// Extract the client deduplication key when this is an input event.
    pub fn client_msg_id(&self) -> Option<ClientMsgId> {
        match self {
            Self::UserMessage { client_msg_id, .. }
            | Self::Approval { client_msg_id, .. }
            | Self::Cancel { client_msg_id }
            | Self::Revert { client_msg_id, .. }
            | Self::Invoke { client_msg_id, .. }
            | Self::ToolBackgrounded { client_msg_id, .. }
            | Self::AutoApprove { client_msg_id, .. }
            | Self::GrantRevoked { client_msg_id, .. } => Some(*client_msg_id),
            Self::TaskBoundary { client_msg_id, .. } => *client_msg_id,
            _ => None,
        }
    }

    /// Highest data class carried by this event's meaningful payload.
    ///
    /// Structural events without customer content return [`Class::Operational`].
    pub fn source_class(&self) -> Class {
        match self {
            Self::UserMessage { text, .. } | Self::ModelTextBlock { text, .. } => text.class(),
            Self::CapabilityResult { classification, .. }
            | Self::BackgroundResult { classification, .. } => *classification,
            Self::QualitySignal(s) => s.classification,
            Self::Artifact { payload, .. } => payload.class(),
            Self::KnowledgeRecalled { recalled, .. } => recalled.class(),
            _ => Class::Operational,
        }
    }
}

/// Who answered an approval gate.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Approver {
    /// The session's principal, from an `approve` frame.
    Principal,
    /// The harness, because the principal had turned on auto mode for the
    /// capability.
    AutoMode,
    /// A scope the principal remembered earlier in the session.
    Grant {
        /// The grant that covered the call.
        scope: GrantScope,
    },
}

/// Why a model stream ended before emitting a terminal block.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum InterruptCause {
    /// User sent an interrupting message or explicit cancel.
    User,
    /// Another replica took the session lease.
    LeaseTakeover,
    /// Explicit cancel event was folded.
    Cancel,
}

/// One row in the append-only session journal.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JournalEvent {
    /// Unique id for this row within its session.
    ///
    /// Each writer mints one past the highest id the session already holds,
    /// so two sessions can hold the same id, and a fork's child holds its
    /// parent's ids for the rows it inherited.
    pub event_id: EventId,
    /// Session this event belongs to.
    pub key: SessionKey,
    /// Monotonic sequence within the session.
    pub seq: Seq,
    /// Epoch active when the event was appended.
    pub epoch: crate::types::ids::EpochId,
    /// Lease fence when appended by a loop writer; `None` for input events.
    pub fence: Option<Fence>,
    /// When set, this input was injected at a loop boundary rather than inline.
    pub injected_at_boundary: Option<Seq>,
    /// Wall-clock UTC timestamp in Unix epoch milliseconds when this row was
    /// appended, if recorded.
    ///
    /// `None` on rows written before timestamps existed and on synthetic
    /// fixtures without a clock.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timestamp_ms: Option<u64>,
    /// Discriminated event payload.
    pub body: EventBody,
}

/// Result of decoding a stored event body.
#[derive(Clone, Debug, PartialEq)]
#[allow(clippy::large_enum_variant)]
pub enum DecodedEvent {
    /// Body deserialized to a known [`EventBody`] variant.
    Known(JournalEvent),
    /// Kind string recognized in storage but not in this build.
    Unknown {
        /// Stored kind name.
        kind: String,
        /// Sequence of the unknown row.
        seq: Seq,
    },
}

/// Deserialize a JSON event body from journal storage.
///
/// Returns [`DecodeError::UnknownKind`] when the shape does not match any
/// known variant, carrying the peeked `kind` field when present.
pub fn decode_body(bytes: &[u8]) -> Result<EventBody, DecodeError> {
    serde_json::from_slice(bytes).map_err(|_| {
        let kind = serde_json::from_slice::<KindPeek>(bytes)
            .ok()
            .map(|k| k.kind)
            .unwrap_or_else(|| "unknown".to_string());
        DecodeError::UnknownKind(kind)
    })
}

#[derive(Deserialize)]
struct KindPeek {
    kind: String,
}

/// Failure to decode a stored event body.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DecodeError {
    /// Kind string not recognized by this build.
    UnknownKind(String),
}

/// Model-facing rendering of a [`EventBody::CapabilityResult`].
///
/// Not journaled as authority — projection and `derive()` may emit this view.
/// Treat [`EventBody::CapabilityResult`] as the sole source of truth.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToolResultView {
    /// Effect id linking to the originating tool call.
    pub effect: EffectId,
    /// Capability that produced the result.
    pub capability: CapabilityId,
    /// Outcome mirrored from the authoritative result event.
    pub outcome: Outcome,
    /// Event id of the journaled `capability_result` row.
    pub result_event: EventId,
    /// Short operational summary for the model prompt.
    pub summary: String,
    /// Whether the model should treat this as an error turn.
    pub is_error: bool,
    /// The arguments the call was dispatched with, when the emitter has them.
    ///
    /// Here rather than reassembled by each client from the preceding
    /// [`ToolStarted`](crate::protocol::ServerFrame::ToolStarted) and
    /// [`Waiting`](crate::protocol::ServerFrame::Waiting) frames. A client
    /// that kept its own effect-to-arguments map would be keeping the
    /// session's books, every client would keep them slightly differently,
    /// and all of them would be empty after a reattach — history replays
    /// results, not the in-flight frames that once carried the arguments.
    ///
    /// `Null` when the emitter does not have them, which reads the same as a
    /// call that took none. Rendering them is the client's business: only
    /// whoever registered a tool knows which of its arguments is worth a
    /// reader's attention.
    #[serde(default)]
    pub args: serde_json::Value,
    /// Why [`Self::args`] was omitted from the stream, when it was withheld.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub args_withheld: Option<crate::protocol::Withholding>,
}

impl ToolResultView {
    /// Build a minimal view from result metadata.
    ///
    /// `summary` is a placeholder (`"{capability} {outcome:?}"`); production
    /// projection should supply a domain-specific summary. `args` is `Null`;
    /// an emitter that still holds the dispatched arguments should add them
    /// with [`with_args`](Self::with_args).
    pub fn from_result(
        effect: EffectId,
        capability: CapabilityId,
        outcome: Outcome,
        result_event: EventId,
    ) -> Self {
        Self {
            effect,
            capability,
            outcome,
            result_event,
            summary: format!("{} {:?}", capability.as_str(), outcome),
            is_error: outcome.is_error(),
            args: serde_json::Value::Null,
            args_withheld: None,
        }
    }

    /// Record the arguments this call was dispatched with.
    #[must_use]
    pub fn with_args(mut self, args: serde_json::Value) -> Self {
        self.args = args;
        self.args_withheld = None;
        self
    }

    /// Mark the dispatched arguments withheld above the stream's content ceiling.
    #[must_use]
    pub fn with_args_withheld(mut self, reason: crate::protocol::Withholding) -> Self {
        self.args = serde_json::Value::Null;
        self.args_withheld = Some(reason);
        self
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::types::*;

    fn without(mut v: serde_json::Value, key: &str) -> serde_json::Value {
        fn strip(v: &mut serde_json::Value, key: &str) {
            match v {
                serde_json::Value::Object(m) => {
                    m.remove(key);
                    m.values_mut().for_each(|x| strip(x, key));
                }
                serde_json::Value::Array(a) => a.iter_mut().for_each(|x| strip(x, key)),
                _ => {}
            }
        }
        strip(&mut v, key);
        v
    }

    /// [`serde_json::Value`] sorts `body` before `kind`; adjacently tagged rows
    /// must not be persisted that way ([`crate::types::tests::an_event_body_only_decodes_when_its_tag_comes_first`]).
    fn event_body_bytes(v: serde_json::Value) -> Vec<u8> {
        if let serde_json::Value::Object(m) = &v {
            if let (Some(kind), Some(body)) = (m.get("kind"), m.get("body")) {
                let wire = format!(
                    "{{\"kind\":{},\"body\":{}}}",
                    serde_json::to_string(kind).unwrap(),
                    serde_json::to_string(body).unwrap()
                );
                return wire.into_bytes();
            }
        }
        serde_json::to_vec(&v).unwrap()
    }

    #[test]
    fn rows_written_before_grants_still_decode() {
        let effect = EffectId::new(
            SessionId::from_raw(1),
            EpochId::INITIAL,
            Seq::from_raw(2),
            EffectPath::root(0),
        );
        let held = EventBody::ApprovalRequired {
            gate_id: GateId::from_raw(2),
            effect,
            capability: CapabilityId::ApplyPatch,
            mode: Approval::AskOrAuto,
            offers: None,
        };
        let old = without(serde_json::to_value(&held).unwrap(), "offers");
        assert_eq!(decode_body(&event_body_bytes(old)).unwrap(), held);

        let answer = EventBody::Approval {
            gate_id: GateId::from_raw(2),
            approved: true,
            note: None,
            remember: None,
            by: Approver::Principal,
            client_msg_id: ClientMsgId::from_raw(3),
        };
        let old = without(serde_json::to_value(&answer).unwrap(), "remember");
        assert_eq!(decode_body(&event_body_bytes(old)).unwrap(), answer);
    }

    #[test]
    fn a_revoke_is_a_client_input() {
        let body = EventBody::GrantRevoked {
            capability: CapabilityId::ApplyPatch,
            scope: GrantScope::Domain {
                domain: "acme.com".into(),
            },
            client_msg_id: ClientMsgId::from_raw(7),
        };
        assert_eq!(body.kind_name(), "grant_revoked");
        assert!(body.is_input());
        assert_eq!(body.client_msg_id(), Some(ClientMsgId::from_raw(7)));
        assert!(EventKind::all().contains(&EventKind::GrantRevoked));
        let bytes = serde_json::to_vec(&body).unwrap();
        assert_eq!(decode_body(&bytes).unwrap(), body);
    }

    #[test]
    fn journal_event_round_trips_with_and_without_timestamp_ms() {
        let key = SessionKey::new(
            TenantId::from_raw(1),
            SubjectId::from_raw(2),
            SessionId::from_raw(3),
        );
        let legacy = JournalEvent {
            event_id: EventId::from_raw(1),
            key,
            seq: Seq::from_raw(1),
            epoch: EpochId::INITIAL,
            fence: None,
            injected_at_boundary: None,
            timestamp_ms: None,
            body: EventBody::TimerFired { name: "t".into() },
        };
        let legacy_json = serde_json::to_value(&legacy).unwrap();
        assert!(legacy_json.get("timestamp_ms").is_none());
        let legacy_bytes = serde_json::to_vec(&legacy).unwrap();
        assert_eq!(
            serde_json::from_slice::<JournalEvent>(&legacy_bytes).unwrap(),
            legacy
        );

        let stamped = JournalEvent {
            timestamp_ms: Some(1_733_800_000_789),
            ..legacy
        };
        let stamped_json = serde_json::to_value(&stamped).unwrap();
        assert_eq!(stamped_json["timestamp_ms"], 1_733_800_000_789_u64);
        let stamped_bytes = serde_json::to_vec(&stamped).unwrap();
        assert_eq!(
            serde_json::from_slice::<JournalEvent>(&stamped_bytes).unwrap(),
            stamped
        );

        // A legacy persisted row serialized without `timestamp_ms` decodes
        // cleanly under `deny_unknown_fields` with `timestamp_ms: None`.
        let raw_legacy = r#"{"event_id":1,"key":{"tenant":1,"subject":2,"session":3},"seq":1,"epoch":0,"fence":null,"injected_at_boundary":null,"body":{"kind":"user_message","body":{"text":{"inline":{"bytes":[104,105],"class":"customer_content"}},"interrupt":false,"client_msg_id":42,"source":"transport"}}}"#;
        let from_legacy: JournalEvent = serde_json::from_str(raw_legacy).unwrap();
        assert_eq!(from_legacy.timestamp_ms, None);
        assert_eq!(from_legacy.seq, Seq::from_raw(1));
    }
}
