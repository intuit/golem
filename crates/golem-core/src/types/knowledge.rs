//! The knowledge vocabulary: entries, edges, and a recalled set.
//!
//! Here rather than in [`crate::knowledge`] because a recalled set is
//! journaled — [`crate::types::EventBody::KnowledgeRecalled`] carries one —
//! and journal rows are built from this module's types only. The store port
//! and its adapters stay in [`crate::knowledge`], which re-exports these.

use serde::{Deserialize, Serialize};

use super::{Class, Payload};

/// Wall-clock milliseconds since the Unix epoch.
///
/// A value, not a clock: this crate reads no time. Adapters and binaries stamp
/// it and pass it in, which keeps every decision that uses one replayable.
///
/// Zero means "not known" — an entry written before stores recorded the time.
/// Retention never expires such an entry by treating zero as 1970; the SQLite
/// adapter stamps legacy rows with the migration time instead.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
#[serde(transparent)]
pub struct UnixMillis(u64);

impl UnixMillis {
    /// Not known.
    pub const UNKNOWN: Self = Self(0);

    /// Wrap a raw millisecond count.
    pub const fn from_raw(raw: u64) -> Self {
        Self(raw)
    }

    /// The raw millisecond count.
    pub const fn raw(self) -> u64 {
        self.0
    }

    /// Whether this is [`Self::UNKNOWN`].
    pub const fn is_unknown(self) -> bool {
        self.0 == 0
    }

    /// This instant minus `millis`, saturating at [`Self::UNKNOWN`].
    pub const fn minus(self, millis: u64) -> Self {
        Self(self.0.saturating_sub(millis))
    }
}

/// Stable handle for an entry, derived from its kind and label.
///
/// Content-derived rather than minted, so harvesting the same topic twice
/// converges instead of duplicating, and so
/// [`recall_bytes`](crate::knowledge::recall_bytes) is stable across runs.
/// Case and punctuation are normalized: "How do I rotate a credential?" and
/// "how do i rotate a credential" are the same topic.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct EntryId(String);

impl EntryId {
    /// Derive the id for a kind and label.
    pub fn of(kind: &str, label: &str) -> Self {
        Self(format!("{}:{}", normalize(kind), normalize(label)))
    }

    /// Rebuild an id from its stored form.
    ///
    /// For adapters reading back what they wrote. Ids are derived, so this
    /// does not re-derive: an id read from storage is already normalized, and
    /// normalizing again would be a second, lossier pass.
    pub fn from_raw(s: String) -> Self {
        Self(s)
    }

    /// Borrow the underlying string.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Display for EntryId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// Lowercase ASCII words separated by single spaces; everything else dropped.
pub fn normalize(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_ascii_alphanumeric() || c.is_whitespace())
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase()
}

/// Which store supplied a recalled entry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EntryScope {
    /// Subject-scoped personal history (default for legacy rows).
    #[default]
    Personal,
    /// Tenant-wide org store (principal-authored operational entries).
    Org,
}

/// One remembered thing.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Entry {
    /// Coarse type — `topic`, `fact`, `convention`, `doc`, `help`.
    pub kind: String,
    /// Short human-readable handle.
    pub label: String,
    /// The content, carrying the class it was harvested at.
    ///
    /// Personal entries harvested from regulated data should hold
    /// [`Payload::Ref`] so the journal's deletion path reaches them.
    pub body: Payload,
    /// When this entry was last written. Retention reads it.
    ///
    /// Not part of [`recall_bytes`](crate::knowledge::recall_bytes): a
    /// re-harvest that changed nothing but the time is the same knowledge.
    #[serde(default)]
    pub written_at: UnixMillis,
    /// Whether this entry came from the tenant-wide org store or personal store.
    #[serde(default)]
    pub scope: EntryScope,
}

impl Entry {
    /// Build an entry with no write time.
    pub fn new(kind: &str, label: &str, body: Payload) -> Self {
        Self {
            kind: kind.to_string(),
            label: label.to_string(),
            body,
            written_at: UnixMillis::UNKNOWN,
            scope: EntryScope::Personal,
        }
    }

    /// The same entry, tagged with its source store scope.
    pub fn with_scope(mut self, scope: EntryScope) -> Self {
        self.scope = scope;
        self
    }

    /// The same entry, stamped as written at `now`.
    pub fn at(mut self, now: UnixMillis) -> Self {
        self.written_at = now;
        self
    }

    /// This entry's derived id.
    pub fn id(&self) -> EntryId {
        EntryId::of(&self.kind, &self.label)
    }

    /// Class of this entry's content.
    pub fn class(&self) -> Class {
        self.body.class()
    }

    /// Flow label contributed when this entry enters a session's context.
    ///
    /// Personal entries come only from `harvest_personal`, which records what
    /// the principal typed and which capabilities answered (never model prose
    /// or tool payloads), so they keep `Trust::Trusted` while preserving their
    /// original [`Class`]. Principal-authored `Org` entries at `Operational`
    /// are also `Trusted`; `Org` entries above `Operational` stay `Untrusted`.
    pub fn flow(&self) -> crate::types::FlowLabel {
        let class = self.class();
        let trust = match self.scope {
            EntryScope::Personal => crate::types::Trust::Trusted,
            EntryScope::Org if class == Class::Operational => crate::types::Trust::Trusted,
            EntryScope::Org => crate::types::Trust::Untrusted,
        };
        crate::types::FlowLabel::new(class, trust)
    }
}

/// A relation between two entries.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Edge {
    /// Source entry.
    pub from: EntryId,
    /// Relation name — `then`, `about`, `asked_in`.
    pub rel: String,
    /// Target entry.
    pub to: EntryId,
}

impl Edge {
    /// Build an edge.
    pub fn new(from: EntryId, rel: &str, to: EntryId) -> Self {
        Self {
            from,
            rel: rel.to_string(),
            to,
        }
    }
}

/// What recall placed in context: entries and the relations between them.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Recalled {
    /// Org entries followed by this subject's personal entries.
    pub entries: Vec<Entry>,
    /// Relations whose endpoints are all present in `entries`.
    pub edges: Vec<Edge>,
}

impl Recalled {
    /// Class of an entry by id, for callers deciding how to render it.
    ///
    /// Absent ids answer [`Class::Sensitive`] rather than `Operational`, so a
    /// caller that joins over a missing endpoint fails closed.
    pub fn class_of(&self, id: &EntryId) -> Class {
        self.entries
            .iter()
            .find(|e| &e.id() == id)
            .map_or(Class::Sensitive, Entry::class)
    }

    /// Class an edge should be rendered at: the join of its endpoints.
    ///
    /// Edge text is built from endpoint ids, and an id is derived from the
    /// entry's label, so an edge between recalled topics carries that text.
    /// Rendering it below its endpoints would unwrap them by the back door.
    pub fn edge_class(&self, edge: &Edge) -> Class {
        self.class_of(&edge.from).max(self.class_of(&edge.to))
    }

    /// The highest class anything in this set carries.
    pub fn class(&self) -> Class {
        self.entries
            .iter()
            .map(Entry::class)
            .max()
            .unwrap_or(Class::Operational)
    }

    /// Whether recall found nothing.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}
