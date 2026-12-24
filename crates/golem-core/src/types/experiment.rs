//! Experiment assignment keys and treatment records.
//!
//! Cohort semantics for analysis live in [`CohortRole`]; not yet referenced
//! outside this module.

use serde::{Deserialize, Serialize};

use crate::types::hash::{ResolutionHash, RuntimeCompatId};
use crate::types::ids::{AgentId, ExperimentId, SessionId, SubjectId, TenantId};

/// Stratum key grouping sessions for experiment analysis.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExperimentKey {
    /// Resolution hash at assignment time.
    pub resolution: ResolutionHash,
    /// Runtime identity at assignment time.
    pub runtime: RuntimeCompatId,
    /// Model resolved for the session.
    pub resolved_model: String,
    /// Cache or scenario stratum label.
    pub cache_or_scenario_stratum: String,
    /// Root session defining the cohort.
    pub root_session_cohort: SessionId,
}

/// Treatment arm assigned to a subject or session.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Treatment {
    /// Control / stable path.
    Stable,
    /// Canary exposure.
    Canary,
    /// Named experimental variant.
    Variant(String),
}

/// Journaled experiment assignment carried in [`crate::types::EpochPin`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AssignmentRecord {
    /// Experiment being assigned.
    pub experiment: ExperimentId,
    /// Tenant context.
    pub tenant: TenantId,
    /// Subject receiving the assignment.
    pub subject: SubjectId,
    /// Agent template in effect.
    pub agent: AgentId,
    /// Treatment arm selected.
    pub treatment: Treatment,
    /// Whether assignment was inherited from a parent session.
    pub inherited: bool,
    /// Whether assignment fell back due to experiment unavailability.
    pub fallback: bool,
}

/// Role of a session in experiment cohort accounting.
///
/// Defined for analytics contracts; not yet used elsewhere in the workspace.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum CohortRole {
    /// Subject was assigned to a treatment.
    Assigned,
    /// Subject was exposed to the treatment experience.
    Exposed,
    /// Intent-to-treat analysis bucket.
    IntentToTreat,
    /// Assignment could not be completed.
    AssignmentFailed,
}

/// Maximum scenarios in smoke-test experiment grids.
pub const SMOKE_N: u32 = 3;
