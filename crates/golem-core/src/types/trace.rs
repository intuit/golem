//! W3C trace propagation and session-scoped trace context.

use serde::{Deserialize, Serialize};

use crate::types::hash::{BundleHash, ResolutionHash, RuntimeCompatId};
use crate::types::ids::{EffectId, Seq, SessionId, TenantId};

/// OpenTelemetry-compatible context carried across executor boundaries.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TraceContext {
    /// W3C `traceparent` header value or derivative.
    pub traceparent: String,
    /// Tenant for attribute namespacing.
    pub tenant: TenantId,
    /// Session originating the trace.
    pub session: SessionId,
    /// Journal sequence where the trace started.
    pub origin_seq: Seq,
    /// Effect that spawned this span, if any.
    pub effect: Option<EffectId>,
    /// Bundle hash at trace creation.
    pub bundle: BundleHash,
    /// Resolution hash at trace creation.
    pub resolution: ResolutionHash,
    /// Runtime compat id at trace creation.
    pub runtime: RuntimeCompatId,
}

impl TraceContext {
    /// Parse W3C traceparent into `(trace_id, parent_id)` when well-formed.
    pub fn parse_w3c(header: &str) -> Option<(&str, &str)> {
        let mut parts = header.split('-');
        let version = parts.next()?;
        let trace_id = parts.next()?;
        let parent_id = parts.next()?;
        let _flags = parts.next()?;
        if version.len() == 2 && trace_id.len() == 32 && parent_id.len() == 16 {
            Some((trace_id, parent_id))
        } else {
            None
        }
    }

    /// Build a W3C traceparent string from components.
    pub fn child_parent(trace_id: &str, parent_id: &str) -> String {
        format!("00-{trace_id}-{parent_id}-01")
    }
}

/// Why a child span links back to a parent trace.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum OriginLink {
    /// Background capability work.
    Background,
    /// Lease takeover between replicas.
    Takeover,
    /// Session fork.
    Fork,
    /// Delegation to a child session.
    Delegation,
    /// Nested `run_code` dispatch.
    Nested,
    /// Epoch migration or advance.
    Epoch,
}
