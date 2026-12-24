//! Quality signals and folded axis snapshots.
//!
//! Validators and adapters emit [`QualitySignal`] events; the reducer folds
//! them into [`QualitySnapshot`] for prompts and operator views. The model
//! never emits quality signals.

use serde::{Deserialize, Serialize};

use crate::types::class::Class;
use crate::types::ids::{MethodId, Seq, SourceId};
use crate::types::payload::EvidenceRef;

/// Whether a signal is deterministic or scored probabilistically.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum SignalKind {
    /// Deterministic pass/fail from code or rules.
    Hard,
    /// Scored judgment with optional confidence.
    Probabilistic,
}

/// One validator measurement journaled as [`crate::types::EventBody::QualitySignal`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QualitySignal {
    /// Producer of the signal (validator, adapter, etc.).
    pub source: SourceId,
    /// Method within the source.
    pub method: MethodId,
    /// Schema version of the method for replay compatibility.
    pub method_version: u32,
    /// Sequence through which this signal applies when folding snapshots.
    pub applies_through: Seq,
    /// Artifact or data ref supporting the measurement.
    pub evidence: EvidenceRef,
    /// Hard vs probabilistic signal semantics.
    pub signal_kind: SignalKind,
    /// Confidence when `signal_kind` is probabilistic.
    pub confidence: Option<f32>,
    /// Class of evidence and metadata, not the model's opinion.
    pub classification: Class,
    /// Which quality axis was measured.
    pub axis: QualityAxis,
    /// Whether the measurement passed.
    pub passed: bool,
}

/// Axis along which quality is tracked.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum QualityAxis {
    /// Factual or logical correctness.
    Correctness,
    /// Safety and policy compliance.
    Safety,
    /// Forward progress toward the goal.
    Progress,
    /// Budget adherence.
    Budget,
    /// Latency expectations.
    Latency,
    /// User corrected the agent.
    UserCorrection,
}

/// Folded status for one axis in a snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum AxisStatus {
    /// Axis passed its latest applicable signal.
    Pass,
    /// Axis failed; may trigger hard stop via [`QualitySnapshot::hard_fail`].
    Fail,
    /// Non-blocking concern recorded.
    Soft,
    /// Signal exists but is older than the snapshot `through` seq.
    Stale,
    /// No applicable signal yet.
    Unknown,
}

/// Folded quality state through a sequence, carried on [`crate::types::Effect::CallModel`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QualitySnapshot {
    /// Sequence through which this snapshot was computed.
    pub through: Seq,
    /// Correctness axis status.
    pub correctness: AxisStatus,
    /// Safety axis status.
    pub safety: AxisStatus,
    /// Progress axis status.
    pub progress: AxisStatus,
    /// Budget axis status.
    pub budget: AxisStatus,
    /// Latency axis status.
    pub latency: AxisStatus,
    /// User-correction axis status.
    pub user_correction: AxisStatus,
    /// Sequence of the newest contributing signal, if any.
    pub newest_signal: Option<Seq>,
    /// Whether a hard signal is pending application at the next boundary.
    pub pending_hard: bool,
}

impl QualitySnapshot {
    /// Empty snapshot with every axis [`AxisStatus::Unknown`].
    pub fn empty(through: Seq) -> Self {
        Self {
            through,
            correctness: AxisStatus::Unknown,
            safety: AxisStatus::Unknown,
            progress: AxisStatus::Unknown,
            budget: AxisStatus::Unknown,
            latency: AxisStatus::Unknown,
            user_correction: AxisStatus::Unknown,
            newest_signal: None,
            pending_hard: false,
        }
    }

    /// Read one axis status from the snapshot.
    pub fn axis(&self, axis: QualityAxis) -> AxisStatus {
        match axis {
            QualityAxis::Correctness => self.correctness,
            QualityAxis::Safety => self.safety,
            QualityAxis::Progress => self.progress,
            QualityAxis::Budget => self.budget,
            QualityAxis::Latency => self.latency,
            QualityAxis::UserCorrection => self.user_correction,
        }
    }

    /// Whether a hard failure on correctness, safety, or budget should stop work.
    pub fn hard_fail(&self) -> bool {
        matches!(self.correctness, AxisStatus::Fail)
            || matches!(self.safety, AxisStatus::Fail)
            || matches!(self.budget, AxisStatus::Fail)
    }
}
