//! Domain-agnostic capability outcomes.
//!
//! The reducer branches on [`Outcome`] only; capability-specific meaning lives
//! in opaque payloads.

use serde::{Deserialize, Serialize};

/// Result classification every capability shares with the loop.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Outcome {
    /// Dispatch completed successfully.
    Ok,
    /// Unrecoverable failure in the capability domain.
    Failed,
    /// Optimistic concurrency or state conflict.
    Conflict,
    /// Long-running work not yet complete (background or async).
    Pending,
}

impl Outcome {
    /// Whether projection should surface this as a model-visible error.
    pub fn is_error(self) -> bool {
        matches!(self, Outcome::Failed | Outcome::Conflict)
    }
}
