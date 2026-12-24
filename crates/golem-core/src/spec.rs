//! Spec plane: compiled bundles, resolution hashes, sticky assignment, and
//! experiment promotion gates.
//!
//! Agent behavior is config-as-data: typed TOML and markdown fragments compile
//! into an immutable content-hashed bundle, resolve once at session create, and
//! pin on the epoch event. This crate holds the pure functions and types for
//! that pipeline — hashing, assignment, and promotion rules — without IO or env
//! access.
//!
//! # Bundle integrity
//!
//! [`Bundle::hash`] covers spec bytes and assembled prompt bytes exactly as
//! stored. Load paths must refuse bundles whose recorded hash does not match.
//!
//! ```
//! use golem_core::spec::Bundle;
//! use golem_core::types::{AgentId, BundleHash};
//!
//! let bundle = Bundle {
//!     agent: AgentId::from_raw(1),
//!     spec_bytes: br#"{"max_model_calls":3}"#.to_vec(),
//!     prompt_bytes: b"system prompt".to_vec(),
//! };
//!
//! let hash = bundle.hash();
//! assert!(bundle.verify(hash));
//! assert!(!bundle.verify(BundleHash::from_bytes([0; 32])));
//! ```
//!
//! # Resolution and experiments
//!
//! [`resolution_hash`] folds principal-bound overlays into a [`ResolutionHash`]
//! separate from the bundle hash — forks re-resolve when the caller changes.
//! [`assign`] deterministically picks stable vs canary treatment from
//! `(tenant, subject, agent, experiment)`. [`experiment_key`] builds the
//! scorecard grouping key; promotion must not slice on `spec_hash` alone.
//!
//! # Status
//!
//! This crate implements hashing, assignment, and promotion **rules** only.
//! Full `Resolve()` decomposition, CI bundle build, enforcer registry, and
//! boot-time coverage checks live elsewhere in the spec-plane stack. Schema
//! leaves like [`BudgetsLeaf`] are typed stubs; enforcement is in consumer
//! crates plus the `tests/witness.rs` suite.

use crate::types::*;
use golem_core_macros::SpecLeaf;
use hmac::{Hmac, Mac};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

type HmacSha256 = Hmac<Sha256>;

/// Example spec leaf: model-call budget bound enforced by the reducer.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize, SpecLeaf)]
#[serde(deny_unknown_fields)]
pub struct BudgetsLeaf {
    /// Maximum model calls allowed per epoch before budget terminal.
    pub max_model_calls: u32,
}

/// Immutable compiled spec artifact ready for catalog storage.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Bundle {
    /// Which agent this bundle belongs to.
    pub agent: AgentId,
    /// Canonical JSON (or CBOR) bytes of the effective spec.
    pub spec_bytes: Vec<u8>,
    /// Assembled prompt prefix bytes frozen at build time.
    pub prompt_bytes: Vec<u8>,
}

impl Bundle {
    /// Compute `sha256(spec_bytes ‖ 0x00 ‖ prompt_bytes)`.
    pub fn hash(&self) -> BundleHash {
        let mut h = Sha256::new();
        h.update(&self.spec_bytes);
        h.update([0]);
        h.update(&self.prompt_bytes);
        BundleHash::from_bytes(h.finalize().into())
    }

    /// Returns whether `recorded` matches a fresh hash of the stored bytes.
    pub fn verify(&self, recorded: BundleHash) -> bool {
        self.hash() == recorded
    }
}

/// Inputs to resolution beyond the bundle itself.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolutionInputs {
    /// Base compiled bundle.
    pub bundle: Bundle,
    /// Tenant tighten-only overlay bytes.
    pub tenant_overlay: Vec<u8>,
    /// Per-user overlay bytes (forks may differ here).
    pub user_overlay: Vec<u8>,
    /// Principal grant bytes bound at create.
    pub grants: Vec<u8>,
    /// Personal-knowledge set bytes.
    pub knowledge: Vec<u8>,
}

/// Hash principal-bound resolution inputs into a [`ResolutionHash`].
///
/// Includes the bundle hash plus all overlay/grant/knowledge bytes so forks
/// with the same bundle but different callers get distinct hashes.
pub fn resolution_hash(inputs: &ResolutionInputs) -> ResolutionHash {
    let mut h = Sha256::new();
    h.update(inputs.bundle.hash().bytes());
    h.update(&inputs.tenant_overlay);
    h.update(&inputs.user_overlay);
    h.update(&inputs.grants);
    h.update(&inputs.knowledge);
    ResolutionHash::from_bytes(h.finalize().into())
}

/// Sticky treatment assignment for an experiment enrollment key.
///
/// The same `(tenant, subject, agent, experiment)` and `salt` always yield the
/// same [`Treatment`]. Forks and delegates inherit the parent's assignment —
/// they do not draw a fresh bucket.
///
/// Returns [`Treatment::Stable`] when HMAC setup fails (fail-closed to control).
pub fn assign(
    salt: &[u8],
    tenant: TenantId,
    subject: SubjectId,
    agent: AgentId,
    experiment: ExperimentId,
) -> Treatment {
    let mut mac = match HmacSha256::new_from_slice(salt) {
        Ok(m) => m,
        Err(_) => return Treatment::Stable,
    };
    mac.update(&tenant.raw().to_be_bytes());
    mac.update(&subject.raw().to_be_bytes());
    mac.update(&agent.raw().to_be_bytes());
    mac.update(&experiment.raw().to_be_bytes());
    let bytes = mac.finalize().into_bytes();
    if bytes[0] > 200 {
        Treatment::Canary
    } else {
        Treatment::Stable
    }
}

/// Pre-registered requirements before a variant may promote.
#[derive(Clone, Debug, PartialEq)]
pub struct PromotionRule {
    /// Whether a paired evaluation corpus is required.
    pub paired_corpus: bool,
    /// Independence unit for statistical tests (e.g. root session cohort).
    pub independence: &'static str,
    /// Non-inferiority margin for quality comparison.
    pub non_inferiority_margin: f64,
    /// Minimum sample size before promotion is considered.
    pub min_sample: u32,
    /// Confidence level for the primary metric.
    pub confidence: f64,
    /// Stopping rule name (e.g. fixed horizon).
    pub stopping_rule: &'static str,
    /// Joint guardrails that must all pass.
    pub guardrails: Guardrails,
}

/// Per-metric guardrails checked alongside the primary quality gate.
#[derive(Clone, Debug, PartialEq)]
pub struct Guardrails {
    /// Quality metric within margin.
    pub quality: bool,
    /// Safety signals within bounds.
    pub safety: bool,
    /// Terminal rate not regressed.
    pub terminal_rate: bool,
    /// Wall time within budget.
    pub wall_time: bool,
    /// Token cost within budget.
    pub token_cost: bool,
    /// Capability call count within budget.
    pub capability_calls: bool,
    /// Journal write volume within budget.
    pub journal_writes: bool,
    /// Model call count within budget.
    pub model_calls: bool,
}

impl PromotionRule {
    /// Launch-default promotion requirements from the spec-plane design.
    pub fn launch_default() -> Self {
        Self {
            paired_corpus: true,
            independence: "root_session_cohort",
            non_inferiority_margin: 0.05,
            min_sample: 200,
            confidence: 0.95,
            stopping_rule: "fixed_horizon",
            guardrails: Guardrails {
                quality: true,
                safety: true,
                terminal_rate: true,
                wall_time: true,
                token_cost: true,
                capability_calls: true,
                journal_writes: true,
                model_calls: true,
            },
        }
    }

    /// Returns whether `n` is smoke-only (`n ≤ 3`) and cannot promote.
    pub fn smoke_only(n: u32) -> bool {
        n <= SMOKE_N
    }

    /// Returns whether promotion is allowed for sample size `n`.
    ///
    /// Refuses when slicing on spec hash only, when ITT includes config
    /// fallbacks, when `n` is smoke-only, or when guardrails fail.
    pub fn can_promote(&self, n: u32, spec_hash_only: bool, fallback_in_itt: bool) -> bool {
        if spec_hash_only || fallback_in_itt || Self::smoke_only(n) {
            return false;
        }
        self.paired_corpus
            && self.min_sample <= n
            && self.guardrails.quality
            && self.guardrails.safety
            && self.guardrails.model_calls
    }
}

/// Build the scorecard grouping key from a pinned epoch and cohort metadata.
///
/// Promotion denominators must group on this key, not on [`BundleHash`] alone.
pub fn experiment_key(pin: &EpochPin, stratum: &str, root: SessionId) -> ExperimentKey {
    ExperimentKey {
        resolution: pin.resolution,
        runtime: pin.runtime,
        resolved_model: pin.resolved_model.clone(),
        cache_or_scenario_stratum: stratum.to_string(),
        root_session_cohort: root,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn assignment_is_sticky() {
        let a = assign(
            &[1; 16],
            TenantId::from_raw(1),
            SubjectId::from_raw(2),
            AgentId::from_raw(3),
            ExperimentId::from_raw(4),
        );
        let b = assign(
            &[1; 16],
            TenantId::from_raw(1),
            SubjectId::from_raw(2),
            AgentId::from_raw(3),
            ExperimentId::from_raw(4),
        );
        assert_eq!(a, b);
    }

    #[test]
    fn spec_hash_only_cannot_promote() {
        let rule = PromotionRule::launch_default();
        assert!(!rule.can_promote(500, true, false));
        assert!(!rule.can_promote(3, false, false));
        assert!(rule.can_promote(500, false, false));
    }

    #[test]
    fn bundle_hash_mismatch_refused() {
        let b = Bundle {
            agent: AgentId::from_raw(1),
            spec_bytes: b"a".to_vec(),
            prompt_bytes: b"p".to_vec(),
        };
        assert!(!b.verify(BundleHash::from_bytes([0; 32])));
        assert!(b.verify(b.hash()));
    }
}
