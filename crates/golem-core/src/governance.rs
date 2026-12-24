//! Per-tenant retention and deletion policy.
//!
//! The journal is append-only and long-lived. Regulated deployments need an
//! explicit answer for how long each data class may live and what happens when
//! a subject requests deletion. This crate holds that configuration — it does
//! not enforce it. Enforcement belongs in the journal adapter (retention
//! expiry and crypto-shredding) and in the runtime that calls
//! `JournalPort::shred_subject`
//! when deletion is requested.
//!

//!
//! # What the config controls
//!
//! | Field | Meaning |
//! |---|---|
//! | [`Config::operational`] | How long operational payloads may be retained |
//! | [`Config::customer`] | Retention for customer content class |
//! | [`Config::sensitive`] | Retention for sensitive references and digests |
//! | [`Config::shred_on_subject_deletion`] | Whether a subject deletion triggers shredding |
//!
//! When [`Config::shred_on_subject_deletion`] is true, a deletion request for
//! a subject should call `JournalPort::shred_subject` so every out-of-line
//! payload with that subject's lineage becomes a tombstone. Event structure —
//! sequence numbers, outcomes, counters — survives; content does not. Forked
//! sessions inherit the source subject's deletion lineage, so shredding the
//! parent subject tombstones copied payloads that originated there.
//!
//! # Wiring one up
//!
//! ```
//! use golem_core::governance::{Config, Retention};
//! use golem_core::types::Class;
//!
//! let gov = Config::builder()
//!     .retention(Class::Operational, Retention::Days(7))
//!     .retention(Class::CustomerContent, Retention::Years(7))
//!     .retention(Class::Sensitive, Retention::Days(90))
//!     .shred_on_subject_deletion(true)
//!     .build();
//!
//! assert!(gov.shred_on_subject_deletion);
//! assert_eq!(gov.sensitive, Some(Retention::Days(90)));
//! ```
//!
//! Pass the result to `Composition::builder().governance(..)`.
//!
//! # Status
//!
//! **Deletion is wired; retention is not.**
//! [`Config::shred_on_subject_deletion`] is read by `golem_runtime`'s
//! `erase_subject`, which tombstones the subject's journal payloads and drops
//! their personal knowledge together, and reports which of the two it reached
//! rather than returning unit — a caller answering a deletion request must not
//! read "no error" as "the data is gone".
//!
//! Per-class retention is **enforced for knowledge and nowhere else.** A
//! knowledge entry records when it was written
//! ([`crate::types::knowledge::Entry::written_at`]), so recall drops an entry
//! older than its class allows and `KnowledgePort::expire` deletes it — see
//! [`crate::knowledge::Expiry`]. Unset means kept: no class has a default.
//!
//! The journal is still unenforced, because no journal row carries a time.
//! [`Retention::Days`] measures from an event timestamp that the log does not
//! record, and adding time to an append-only log that is replayed
//! deterministically is a design decision in its own right, not a missing
//! line of wiring.

use crate::types::Class;

/// How long payloads of a given class may be kept before expiry or shredding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Retention {
    /// Retain for this many days after the event timestamp.
    Days(u32),
    /// Retain for this many years after the event timestamp.
    Years(u32),
}

impl Retention {
    /// The period in milliseconds. A year is 365 days; retention is a
    /// ceiling, and a leap day's grace is not a policy anyone relies on.
    pub fn millis(self) -> u64 {
        const DAY: u64 = 24 * 60 * 60 * 1000;
        match self {
            Self::Days(d) => u64::from(d) * DAY,
            Self::Years(y) => u64::from(y) * 365 * DAY,
        }
    }
}

impl Config {
    /// The retention ceiling for `class`, if one is set.
    pub fn retention_for(&self, class: Class) -> Option<Retention> {
        match class {
            Class::Operational => self.operational,
            Class::CustomerContent => self.customer,
            Class::Sensitive => self.sensitive,
        }
    }
}

/// Tenant governance policy: per-class retention and deletion behavior.
#[derive(Clone, Debug, Default)]
pub struct Config {
    /// Retention ceiling for [`Class::Operational`] payloads.
    pub operational: Option<Retention>,
    /// Retention ceiling for [`Class::CustomerContent`] payloads.
    pub customer: Option<Retention>,
    /// Retention ceiling for [`Class::Sensitive`] references and digests.
    pub sensitive: Option<Retention>,
    /// When true, a subject deletion request should invoke
    /// `JournalPort::shred_subject`
    /// for that subject's out-of-line payloads.
    pub shred_on_subject_deletion: bool,
}

/// Fluent builder for [`Config`].
pub struct ConfigBuilder {
    cfg: Config,
}

impl Config {
    /// Start building a governance configuration.
    pub fn builder() -> ConfigBuilder {
        ConfigBuilder {
            cfg: Config::default(),
        }
    }
}

impl ConfigBuilder {
    /// Set retention for `class`.
    ///
    /// Unset classes fall back to platform defaults once enforcement is wired.
    pub fn retention(mut self, class: Class, ret: Retention) -> Self {
        match class {
            Class::Operational => self.cfg.operational = Some(ret),
            Class::CustomerContent => self.cfg.customer = Some(ret),
            Class::Sensitive => self.cfg.sensitive = Some(ret),
        }
        self
    }

    /// Enable or disable crypto-shredding when a subject is deleted.
    ///
    /// When enabled, the runtime should call
    /// `JournalPort::shred_subject`
    /// so referenced payloads become permanently unreadable while the log's
    /// shape survives for audit.
    pub fn shred_on_subject_deletion(mut self, v: bool) -> Self {
        self.cfg.shred_on_subject_deletion = v;
        self
    }

    /// Finish building the configuration.
    pub fn build(self) -> Config {
        self.cfg
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retention_builder_covers_classes() {
        let cfg = Config::builder()
            .retention(Class::Operational, Retention::Days(7))
            .retention(Class::CustomerContent, Retention::Days(30))
            .retention(Class::Sensitive, Retention::Years(7))
            .shred_on_subject_deletion(true)
            .build();
        assert_eq!(cfg.operational, Some(Retention::Days(7)));
        assert_eq!(cfg.customer, Some(Retention::Days(30)));
        assert_eq!(cfg.sensitive, Some(Retention::Years(7)));
        assert!(cfg.shred_on_subject_deletion);
    }
}
