//! Strongly typed identifiers and session addressing.
//!
//! Raw integers are wrapped in newtypes so tenant, subject, and session ids
//! cannot be accidentally swapped at compile time. Sequence numbers, fences,
//! and effect paths form the concurrency and idempotency model.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

macro_rules! typed_id {
    ($(#[$meta:meta])* $name:ident) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
        #[serde(transparent)]
        pub struct $name(u128);

        impl $name {
            /// Construct from a raw value. Prefer typed constructors at domain
            /// boundaries; this is for tests, replay, and adapter plumbing.
            pub const fn from_raw(raw: u128) -> Self {
                Self(raw)
            }

            /// Extract the underlying integer for storage or hashing.
            pub const fn raw(self) -> u128 {
                self.0
            }

            /// Construct from sixteen big-endian bytes, as stored by some adapters.
            pub fn from_bytes(bytes: [u8; 16]) -> Self {
                Self(u128::from_be_bytes(bytes))
            }
        }
    };
}

typed_id!(
    /// Partitions data and configuration in a multi-tenant deployment.
    TenantId
);
typed_id!(
    /// The principal whose content and deletion rights anchor a session.
    SubjectId
);
typed_id!(
    /// Identifies one conversational session within a subject.
    SessionId
);
typed_id!(
    /// Globally unique id for a single journaled row.
    EventId
);
typed_id!(
    /// Addressable durable output produced by the executor.
    ArtifactId
);
typed_id!(
    /// Client-supplied deduplication key for input events.
    ClientMsgId
);
typed_id!(
    /// Role identifier for [`crate::types::Actor::Other`].
    RoleId
);
typed_id!(
    /// Identifies the producer of a [`crate::types::QualitySignal`].
    SourceId
);
typed_id!(
    /// Identifies the validation method within a source.
    MethodId
);
typed_id!(
    /// Typed approval gate; pairs with [`EventBody::Approval`] and
    /// [`EventBody::ApprovalRequired`].
    GateId
);
typed_id!(
    /// Identifies the lease holder writing fenced loop events.
    ReplicaId
);
typed_id!(
    /// Opaque hint linking a budget reservation to a future child session.
    ChildHint
);
typed_id!(
    /// Build identifier carried in [`crate::types::EpochPin`]. Defined but not yet
    /// referenced elsewhere in the workspace.
    BuildId
);
typed_id!(
    /// Experiment identifier in [`crate::types::AssignmentRecord`].
    ExperimentId
);
typed_id!(
    /// Agent template identifier for experiment assignment.
    AgentId
);

/// Monotonic sequence number within a session journal.
///
/// Assigned by the journal on append; callers supply [`Seq::ZERO`] for inputs
/// and receive the assigned value back.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, PartialOrd, Ord)]
#[serde(transparent)]
pub struct Seq(u64);

impl Seq {
    /// Placeholder sequence for events not yet assigned a row number.
    pub const ZERO: Self = Self(0);

    /// Construct from a stored raw value.
    pub const fn from_raw(raw: u64) -> Self {
        Self(raw)
    }

    /// Extract the underlying integer.
    pub const fn raw(self) -> u64 {
        self.0
    }

    /// Successor sequence, saturating at `u64::MAX`.
    pub const fn next(self) -> Self {
        Self(self.0.saturating_add(1))
    }
}

/// Compaction generation counter; advances only on explicit epoch events.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct EpochId(u64);

impl EpochId {
    /// Initial epoch for a new session.
    pub const INITIAL: Self = Self(0);

    /// Construct from a stored raw value.
    pub const fn from_raw(raw: u64) -> Self {
        Self(raw)
    }

    /// Extract the underlying integer.
    pub const fn raw(self) -> u64 {
        self.0
    }

    /// Successor epoch, saturating at `u64::MAX`.
    pub const fn next(self) -> Self {
        Self(self.0.saturating_add(1))
    }
}

/// Lease token for fenced journal writes.
///
/// A stale holder's fence no longer matches, so its append fails atomically.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, PartialOrd, Ord)]
#[serde(transparent)]
pub struct Fence(u64);

impl Fence {
    /// Zero fence used when no lease has been issued yet.
    pub const ZERO: Self = Self(0);

    /// Construct from a stored raw value.
    pub const fn from_raw(raw: u64) -> Self {
        Self(raw)
    }

    /// Extract the underlying integer.
    pub const fn raw(self) -> u64 {
        self.0
    }

    /// Successor fence, saturating at `u64::MAX`.
    pub const fn next(self) -> Self {
        Self(self.0.saturating_add(1))
    }
}

/// Composite address for one session: tenant, subject, and session id.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SessionKey {
    /// Tenant that owns this session.
    pub tenant: TenantId,
    /// Subject whose deletion lineage and scope bind here.
    pub subject: SubjectId,
    /// Session id unique within the subject.
    pub session: SessionId,
}

impl SessionKey {
    /// Construct a session address from its three components.
    pub const fn new(tenant: TenantId, subject: SubjectId, session: SessionId) -> Self {
        Self {
            tenant,
            subject,
            session,
        }
    }
}

/// Hierarchical path distinguishing concurrent effects at the same sequence.
///
/// Root dispatch is `[0]`; nested `run_code` children extend the path, e.g.
/// `[0, 4]`.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct EffectPath(Vec<u32>);

impl EffectPath {
    /// Root path for the first effect at a sequence number.
    pub fn root(index: u32) -> Self {
        Self(vec![index])
    }

    /// Extend this path with a child segment for nested dispatch.
    pub fn child(&self, index: u32) -> Self {
        let mut next = self.0.clone();
        next.push(index);
        Self(next)
    }

    /// Read-only view of path segments.
    pub fn segments(&self) -> &[u32] {
        &self.0
    }

    /// Parent path, or `None` if this is already a root.
    pub fn parent(&self) -> Option<Self> {
        if self.0.len() <= 1 {
            None
        } else {
            let mut next = self.0.clone();
            next.pop();
            Some(Self(next))
        }
    }
}

/// Fully qualified effect identity: session, epoch, sequence, and path.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct EffectId {
    /// Session in which the effect was emitted.
    pub session: SessionId,
    /// Epoch active when the effect was emitted.
    pub epoch: EpochId,
    /// Journal sequence of the emitting event.
    pub seq: Seq,
    /// Path distinguishing concurrent effects at that sequence.
    pub path: EffectPath,
}

impl EffectId {
    /// Construct an effect id from its components.
    pub fn new(session: SessionId, epoch: EpochId, seq: Seq, path: EffectPath) -> Self {
        Self {
            session,
            epoch,
            seq,
            path,
        }
    }
}

/// Deterministic idempotency key derived from an [`EffectId`].
///
/// Fields are private so callers cannot forge keys from arbitrary strings.
/// Use [`IdempotencyKey::digest`] for storage keys.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct IdempotencyKey {
    session: SessionId,
    epoch: EpochId,
    seq: Seq,
    path: EffectPath,
}

impl IdempotencyKey {
    /// Mint a key from effect coordinates.
    pub fn mint(session: SessionId, epoch: EpochId, seq: Seq, path: EffectPath) -> Self {
        Self {
            session,
            epoch,
            seq,
            path,
        }
    }

    /// Derive a key from a full [`EffectId`].
    pub fn from_effect(id: &EffectId) -> Self {
        Self::mint(id.session, id.epoch, id.seq, id.path.clone())
    }

    /// Session component of the key.
    pub fn session(&self) -> SessionId {
        self.session
    }

    /// Epoch component of the key.
    pub fn epoch(&self) -> EpochId {
        self.epoch
    }

    /// Sequence component of the key.
    pub fn seq(&self) -> Seq {
        self.seq
    }

    /// Path component of the key.
    pub fn path(&self) -> &EffectPath {
        &self.path
    }

    /// SHA-256 digest suitable for deduplication stores.
    pub fn digest(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(self.session.raw().to_be_bytes());
        h.update(self.epoch.raw().to_be_bytes());
        h.update(self.seq.raw().to_be_bytes());
        for seg in self.path.segments() {
            h.update(seg.to_be_bytes());
        }
        h.finalize().into()
    }
}

/// Index of a model output block within one model call.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct BlockIndex(u32);

impl BlockIndex {
    /// Construct from a raw block index.
    pub const fn from_raw(raw: u32) -> Self {
        Self(raw)
    }

    /// Extract the underlying integer.
    pub const fn raw(self) -> u32 {
        self.0
    }
}
