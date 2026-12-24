//! Epoch pins and runtime compatibility decisions.
//!
//! [`EpochPin`] is journaled on epoch boundaries so replay uses the same
//! bundle, resolution, and runtime identity as the original run.

use serde::{Deserialize, Serialize};

use crate::types::experiment::{AssignmentRecord, ExperimentKey};
use crate::types::hash::{BundleHash, ResolutionHash, RuntimeCompatId};

/// Frozen configuration at an epoch boundary.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EpochPin {
    /// Hash of the pinned agent bundle.
    pub bundle: BundleHash,
    /// Hash of the resolved layer stack.
    pub resolution: ResolutionHash,
    /// Runtime compatibility identity for admission checks.
    pub runtime: RuntimeCompatId,
    /// Experiment assignment when the epoch started, if any.
    pub assignment: Option<AssignmentRecord>,
    /// Key grouping experiment exposure cohorts.
    pub experiment_key: Option<ExperimentKey>,
    /// Whether spec resolution fell back to config defaults.
    pub config_fallback: bool,
    /// Build identifier string for operator visibility.
    pub build_id: String,
    /// Resolved model name for replay and telemetry.
    pub resolved_model: String,
}

/// Whether a worker may acquire or migrate a session at an epoch pin.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum CompatDecision {
    /// Worker runtime matches the pin; proceed.
    Compatible,
    /// Worker may migrate to the pinned runtime.
    Migrate,
    /// Worker must refuse the session.
    Refuse,
}

impl EpochPin {
    /// Decide admission given the worker's runtime and migration flag.
    pub fn acquire_allowed(&self, worker: RuntimeCompatId, migrating: bool) -> CompatDecision {
        if self.runtime == worker {
            CompatDecision::Compatible
        } else if migrating {
            CompatDecision::Migrate
        } else {
            CompatDecision::Refuse
        }
    }
}
