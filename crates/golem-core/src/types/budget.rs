//! Run budgets, reservations, and validated bound newtypes.

use serde::{Deserialize, Serialize};

use crate::types::ids::ChildHint;

/// Minimum permitted `max_model_calls` for a session spec.
pub const MIN_MAX_MODEL_CALLS: u32 = 3;

/// Maximum compaction model calls allowed per epoch advance.
pub const MAX_COMPACTION_CALLS_PER_ADVANCE: u32 = 1;

/// Validated upper bound on model calls per run.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct MaxModelCalls(u32);

impl MaxModelCalls {
    /// Construct if `raw` meets [`MIN_MAX_MODEL_CALLS`].
    pub fn new(raw: u32) -> Result<Self, BudgetBoundError> {
        if raw < MIN_MAX_MODEL_CALLS {
            Err(BudgetBoundError::BelowFloor)
        } else {
            Ok(Self(raw))
        }
    }

    /// Construct without allocating an error when invalid.
    pub const fn from_valid(raw: u32) -> Option<Self> {
        if raw < MIN_MAX_MODEL_CALLS {
            None
        } else {
            Some(Self(raw))
        }
    }

    /// Extract the validated limit.
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// Validated cap on compaction-related model calls per advance.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct CompactionMaxCalls(u32);

impl CompactionMaxCalls {
    /// Construct if `raw` is at most [`MAX_COMPACTION_CALLS_PER_ADVANCE`].
    pub fn new(raw: u32) -> Result<Self, BudgetBoundError> {
        if raw > MAX_COMPACTION_CALLS_PER_ADVANCE {
            Err(BudgetBoundError::AboveCeiling)
        } else {
            Ok(Self(raw))
        }
    }

    /// Extract the validated limit.
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// Why a budget bound constructor refused a value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BudgetBoundError {
    /// Value was below the required floor.
    BelowFloor,
    /// Value exceeded the allowed ceiling.
    AboveCeiling,
}

/// Counter family tracked in [`crate::types::EventBody::Budget`] events.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum BudgetKind {
    /// Model invocation budget.
    ModelCalls,
    /// Capability dispatch budget.
    CapabilityCalls,
    /// Nested composition step budget.
    CompositionSteps,
    /// Token budget (when enforced).
    Tokens,
}

/// Allowance granted to a child session.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BudgetAllowance {
    /// Model calls reserved for the child.
    pub model_calls: u32,
    /// Capability calls reserved for the child.
    pub capability_calls: u32,
}

impl BudgetAllowance {
    /// Construct an allowance from raw counters.
    pub fn new(model_calls: u32, capability_calls: u32) -> Self {
        Self {
            model_calls,
            capability_calls,
        }
    }
}

/// In-memory mirror of [`crate::types::EventBody::BudgetReserved`].
///
/// Defined for API symmetry; not constructed outside this crate's tests today.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Reservation {
    /// Hint linking reservation to child creation.
    pub child_hint: ChildHint,
    /// Allowance reserved for the child.
    pub allowance: BudgetAllowance,
}
