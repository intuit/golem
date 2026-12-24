//! Data classification, trust, and event provenance.
//!
//! Classes are assigned at the event source and tightened only by deterministic
//! redaction — never by the model.

use serde::{Deserialize, Serialize};

/// Sensitivity tier for payloads and telemetry policy.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, PartialOrd, Ord,
)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Class {
    /// Structural and operational facts safe for telemetry.
    #[default]
    Operational,
    /// Customer-owned content: journaled in full, excluded from telemetry.
    CustomerContent,
    /// Regulated data: journaled by reference, gated for prompts.
    Sensitive,
}

impl Class {
    /// Join two classes, taking the more sensitive.
    pub fn join(self, other: Self) -> Self {
        if other > self {
            other
        } else {
            self
        }
    }

    /// Whether `self` is strictly above the permitted `ceiling`.
    pub fn exceeds(self, ceiling: Self) -> bool {
        self > ceiling
    }
}

/// Whether content may influence control flow without wrapping.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize, PartialOrd, Ord,
)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Trust {
    /// Safe to treat as harness-vetted for control decisions.
    Trusted,
    /// Must be wrapped before influencing prompts or dispatch.
    #[default]
    Untrusted,
}

impl Trust {
    /// Join trust labels; any untrusted input makes the join untrusted.
    pub fn join(self, other: Self) -> Self {
        if self == Trust::Untrusted || other == Trust::Untrusted {
            Trust::Untrusted
        } else {
            Trust::Trusted
        }
    }
}

/// Which layer produced an event, for classification and audit rules.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum EventSource {
    /// Inbound transport (user message, webhook, etc.).
    Transport,
    /// Model adapter output.
    Model,
    /// Capability adapter result path.
    Capability,
    /// Validator emitting quality signals.
    Validator,
    /// Runtime heartbeat or timer path.
    Runtime,
    /// Harness-internal emission.
    #[default]
    System,
}
