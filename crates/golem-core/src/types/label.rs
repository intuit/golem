//! Information-flow labels for nested capability dispatch.
//!
//! PC and argument labels are joined at every nested `run_code` dispatch.
//!
//! The two axes gate different things and no rule reads both. Class is
//! compared against the capability ceiling on every dispatch; trust only
//! matters when the dispatch mutates, and is cleared by binding the
//! capability's authority fields from trusted state rather than by any
//! declassifier list.

use serde::{Deserialize, Serialize};

use crate::types::class::{Class, Trust};

/// Combined classification and trust at a program point or value.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FlowLabel {
    /// Data sensitivity at this point.
    pub class: Class,
    /// Whether content may drive control flow unwrapped.
    pub trust: Trust,
}

impl FlowLabel {
    /// A label from an explicit class and trust pair.
    pub fn new(class: Class, trust: Trust) -> Self {
        Self { class, trust }
    }

    /// Trusted operational label — default for harness-internal paths.
    pub fn operational_trusted() -> Self {
        Self {
            class: Class::Operational,
            trust: Trust::Trusted,
        }
    }

    /// Join two labels for nested dispatch ceiling checks.
    pub fn join(self, other: Self) -> Self {
        Self {
            class: self.class.join(other.class),
            trust: self.trust.join(other.trust),
        }
    }

    /// Whether this label's class strictly exceeds a ceiling.
    pub fn exceeds_ceiling(self, ceiling: Self) -> bool {
        self.class.exceeds(ceiling.class)
    }

    /// Whether untrusted content is present at this label.
    pub fn is_untrusted_control(self) -> bool {
        self.trust == Trust::Untrusted
    }
}
