//! Cross-session knowledge — the two stores behind recall.
//!
//! A session's journal ends with the session. Knowledge is what outlives it:
//! "you asked about this deduction last year."
//!
//! # Two stores, because they isolate differently
//!
//! | Store | Key | May hold |
//! |---|---|---|
//! | Personal | `(TenantId, SubjectId)` | anything that subject's sessions produced, at inherited classification |
//! | Org | `TenantId` | [`Class::Operational`] only — conventions, policies, playbooks |
//!
//! A single tenant-scoped store would leak one user's history into another
//! user's session, and a consumer tenant holds millions of users, so that is
//! the common case rather than a corner. [`KnowledgePort::put_org`] refuses
//! anything above `Operational` rather than trusting callers to check.
//!
//! # Entries relate
//!
//! Recall returns a graph, not a bag: "you asked about deductions, then about
//! MFA" is the shape that makes recall worth having. [`Edge`] carries that,
//! and edges obey the store boundary rather than crossing it — see
//! [`KnowledgePort::relate_org`], which refuses an edge that would publish a
//! personal entry's id tenant-wide.
//!
//! [`EntryId`] is derived from an entry's kind and label, so harvesting the
//! same topic twice converges on one node instead of accumulating duplicates,
//! and so a recalled set has the same bytes on every run. An id minted from a
//! clock would make the epoch hash below unstable between replays.
//!
//! # What is decided here, and what is sequenced elsewhere
//!
//! [`recall`] bounds a recalled set and renders it; [`harvest`] reads a
//! finished session's journal and says what to remember. Both are pure. When
//! they run is the session's to enforce, and both points matter: recall runs
//! once, before a session's first row, and is journaled as
//! [`EventBody::KnowledgeRecalled`](crate::types::EventBody::KnowledgeRecalled)
//! so the set is a fact of the log; harvest runs at each terminal. A store
//! read mid-turn is a silent mutation of pinned context, and a write mid-turn
//! is how a model ends up choosing what to remember.
//!
//! Harvest is deterministic by design and reads harness facts only — what the
//! user asked and which capabilities answered — never model prose or tool
//! payloads.
//!
//! **It does not own deletion of content.** Personal entries hold
//! [`Payload::Ref`], and the referenced bytes live in the journal's ref store,
//! so `JournalPort::shred_subject` tombstones knowledge content along with the
//! sessions it was harvested from — one deletion path, not two.
//! [`KnowledgePort::forget_subject`] drops the entries themselves.
//!
//! # Recall is untrusted
//!
//! Recalled text is content the tenant did not necessarily author, so a recall
//! result reaches the prompt inside nonced delimiters. That wrapping lives in
//! [`crate::derive::wrap`] and is keyed off [`Class`], which is why entries
//! carry their original classification rather than being flattened on the
//! way in.
//!
//! ```
//! use golem_core::knowledge::{Entry, KnowledgePort, MemoryKnowledge};
//! use golem_core::types::{Class, Payload, SubjectId, TenantId};
//!
//! let store = MemoryKnowledge::default();
//! let tenant = TenantId::from_raw(1);
//! let alice = SubjectId::from_raw(2);
//! let bob = SubjectId::from_raw(3);
//!
//! store.harvest_personal(
//!     tenant,
//!     alice,
//!     vec![Entry::new("topic", "deductions", Payload::inline_text("asked in April", Class::CustomerContent))],
//! )?;
//!
//! // Bob's recall cannot see Alice's history.
//! assert!(store.recall(tenant, bob)?.entries.is_empty());
//! assert_eq!(store.recall(tenant, alice)?.entries.len(), 1);
//!
//! // The org store is Operational only, and says so rather than accepting it.
//! let leak = Entry::new("note", "synthetic-secret", Payload::inline_text("...", Class::Sensitive));
//! assert!(store.put_org(tenant, vec![leak]).is_err());
//! # Ok::<(), golem_core::knowledge::KnowledgeError>(())
//! ```

pub mod conformance;
pub mod harvest;
pub mod recall;

use crate::governance;

/// Classification carried by an [`Entry`]'s payload.
pub use crate::types::Class;
/// The value an [`Entry`] holds.
pub use crate::types::Payload;
/// Whose personal knowledge a call reads or writes.
pub use crate::types::SubjectId;
/// The tenant every call is scoped to.
pub use crate::types::TenantId;

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

/// Why a knowledge operation was refused.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum KnowledgeError {
    /// Org knowledge is tenant-wide, so it may hold `Operational` only.
    ///
    /// Returned rather than silently downgrading: the caller harvested
    /// something it believed was shareable, and that belief is the bug.
    #[error("org knowledge may hold Operational only, got {class:?}")]
    OrgClassRefused {
        /// Class of the entry that was refused.
        class: Class,
    },
    /// An edge named an entry that the writer cannot see.
    ///
    /// A dangling edge would recall as a relation to nothing, and accepting
    /// one lets a caller probe for ids it has no access to.
    #[error("edge endpoint {id} does not exist in this scope")]
    DanglingEdge {
        /// The endpoint that could not be resolved.
        id: EntryId,
    },
    /// An org edge named a personal entry.
    ///
    /// Org knowledge is visible to every subject in the tenant, so an edge
    /// stored there publishes both of its endpoint ids tenant-wide. Since an
    /// id is derived from the entry's label, that alone would leak one
    /// subject's history to every other.
    #[error("org edge may not reference personal entry {id}")]
    OrgEdgeCrossesStores {
        /// The personal endpoint that was refused.
        id: EntryId,
    },
    /// The storage backend failed.
    #[error("knowledge backend: {0}")]
    Backend(String),
}

pub use crate::types::knowledge::{
    normalize, Edge, Entry, EntryId, EntryScope, Recalled, UnixMillis,
};

/// The oldest write time each class may still have, from a retention policy.
///
/// Derived once from [`governance::Config`] and a caller-supplied `now`, so
/// recall and [`KnowledgePort::expire`] apply the same rule and neither reads
/// a clock. A class with no retention set has no cutoff and keeps everything:
/// there is no default, because "how long may a user's history be kept" is
/// a tenant's decision rather than this crate's.
///
/// An entry whose write time is [`UnixMillis::UNKNOWN`] never expires here.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Expiry {
    /// Oldest surviving write time for [`Class::Operational`] entries.
    pub operational: Option<UnixMillis>,
    /// Oldest surviving write time for [`Class::CustomerContent`] entries.
    pub customer: Option<UnixMillis>,
    /// Oldest surviving write time for [`Class::Sensitive`] entries.
    pub sensitive: Option<UnixMillis>,
}

impl Expiry {
    /// The oldest surviving write time per class under `policy`, as of `now`.
    pub fn from_policy(policy: &governance::Config, now: UnixMillis) -> Self {
        let at = |class| policy.retention_for(class).map(|r| now.minus(r.millis()));
        Self {
            operational: at(Class::Operational),
            customer: at(Class::CustomerContent),
            sensitive: at(Class::Sensitive),
        }
    }

    /// The cutoff for `class`, if its retention is set.
    pub fn for_class(&self, class: Class) -> Option<UnixMillis> {
        match class {
            Class::Operational => self.operational,
            Class::CustomerContent => self.customer,
            Class::Sensitive => self.sensitive,
        }
    }

    /// Whether `entry` has outlived its class's retention.
    pub fn expired(&self, entry: &Entry) -> bool {
        !entry.written_at.is_unknown()
            && self
                .for_class(entry.class())
                .is_some_and(|cutoff| entry.written_at < cutoff)
    }
}

/// The best `limit` of `entries` for `query`, among the given kinds.
///
/// Shared by every adapter so a search answers the same way whichever store
/// is behind it. Scored by how many distinct query words an entry contains —
/// a label match counting twice, since a label is what an author chose to
/// call the thing — and ties keep store order. Entries matching no word are
/// dropped, as is anything whose body is not inline text: a reference or a
/// tombstone has nothing here to match against.
///
/// Deliberately plain. Org knowledge is small and authored, and a ranking
/// that needed a model or an index would be the first thing in this crate
/// that could not be replayed.
pub fn rank(entries: Vec<Entry>, kinds: &[&str], query: &str, limit: usize) -> Vec<Entry> {
    let words: Vec<String> = {
        let mut w: Vec<String> = normalize(query)
            .split(' ')
            .filter(|w| !w.is_empty())
            .map(str::to_string)
            .collect();
        w.sort_unstable();
        w.dedup();
        w
    };
    if words.is_empty() || limit == 0 {
        return Vec::new();
    }
    let mut scored: Vec<(usize, usize, Entry)> = entries
        .into_iter()
        .enumerate()
        .filter(|(_, e)| kinds.iter().any(|k| normalize(k) == normalize(&e.kind)))
        .filter_map(|(i, e)| {
            let body = normalize(e.body.as_text()?);
            let label = normalize(&e.label);
            let has = |hay: &str, w: &str| hay.split(' ').any(|h| h == w);
            let score: usize = words
                .iter()
                .map(|w| 2 * usize::from(has(&label, w)) + usize::from(has(&body, w)))
                .sum();
            (score > 0).then_some((score, i, e))
        })
        .collect();
    scored.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    scored.into_iter().take(limit).map(|(_, _, e)| e).collect()
}

/// Storage for cross-session knowledge.
///
/// Synchronous, like every other port in this workspace.
pub trait KnowledgePort {
    /// Everything recall should place in context for this principal.
    ///
    /// Intersects the org store with that subject's personal store. Personal
    /// entries key on the subject exactly as `SessionKey` does, so one user's
    /// history cannot surface in another's session.
    ///
    /// # Errors
    ///
    /// Adapter-defined; the in-memory store does not fail.
    fn recall(&self, tenant: TenantId, subject: SubjectId) -> Result<Recalled, KnowledgeError>;

    /// Add to a subject's personal knowledge.
    ///
    /// Called at terminal by harvesting code, never by the model.
    ///
    /// # Errors
    ///
    /// Adapter-defined; the in-memory store does not fail.
    fn harvest_personal(
        &self,
        tenant: TenantId,
        subject: SubjectId,
        entries: Vec<Entry>,
    ) -> Result<(), KnowledgeError>;

    /// Relate two entries in a subject's personal knowledge.
    ///
    /// Endpoints may be personal or org entries: the edge is stored in the
    /// narrower scope, so referencing an org entry does not publish anything.
    ///
    /// # Errors
    ///
    /// [`KnowledgeError::DanglingEdge`] if an endpoint is not visible to this
    /// subject. Nothing is written when one edge is refused.
    fn relate_personal(
        &self,
        tenant: TenantId,
        subject: SubjectId,
        edges: Vec<Edge>,
    ) -> Result<(), KnowledgeError>;

    /// Add tenant-wide knowledge.
    ///
    /// # Errors
    ///
    /// [`KnowledgeError::OrgClassRefused`] if any entry is above
    /// [`Class::Operational`]. Nothing is written when one entry is refused,
    /// so a partial batch cannot leak the tail.
    fn put_org(&self, tenant: TenantId, entries: Vec<Entry>) -> Result<(), KnowledgeError>;

    /// Relate two entries in tenant-wide knowledge.
    ///
    /// # Errors
    ///
    /// [`KnowledgeError::OrgEdgeCrossesStores`] if an endpoint is a personal
    /// entry, since an org edge is visible to every subject in the tenant and
    /// its endpoint ids are derived from entry labels.
    /// [`KnowledgeError::DanglingEdge`] if an endpoint does not exist at all.
    fn relate_org(&self, tenant: TenantId, edges: Vec<Edge>) -> Result<(), KnowledgeError>;

    /// Drop a subject's personal entries and the edges between them.
    ///
    /// The referenced content is destroyed by `JournalPort::shred_subject`;
    /// this removes the entries that pointed at it.
    fn forget_subject(&self, tenant: TenantId, subject: SubjectId);

    /// Drop one personal entry and every edge that touched it.
    ///
    /// Edges go with it rather than being left dangling, which is the same
    /// rule [`KnowledgePort::relate_personal`] enforces on the way in.
    fn forget_entry(&self, tenant: TenantId, subject: SubjectId, id: &EntryId);

    /// Drop one org entry and every edge in the tenant that touched it —
    /// org edges, and any subject's personal edge that pointed at it, since
    /// [`KnowledgePort::relate_personal`] allows those.
    fn forget_org(&self, tenant: TenantId, id: &EntryId);

    /// The org entries of the given kinds that best match `query`.
    ///
    /// Org only, never personal: a search is model-initiated mid-turn, and a
    /// store read that could reach one subject's history from a query string
    /// is the leak the two-store split exists to prevent. Ranking is
    /// [`rank`]'s, so every adapter answers alike.
    ///
    /// # Errors
    ///
    /// Adapter-defined; the in-memory store does not fail.
    fn search(
        &self,
        tenant: TenantId,
        kinds: &[&str],
        query: &str,
        limit: usize,
    ) -> Result<Vec<Entry>, KnowledgeError>;

    /// Delete every entry in this tenant, personal and org, that
    /// [`Expiry::expired`] says has outlived its class, with its edges.
    /// Returns how many entries went.
    ///
    /// # Errors
    ///
    /// Adapter-defined; the in-memory store does not fail.
    fn expire(&self, tenant: TenantId, cutoffs: &Expiry) -> Result<usize, KnowledgeError>;
}

/// Canonical bytes for a recalled set, for hashing into the epoch.
///
/// `Resolve()` puts these in `ResolutionInputs::knowledge` so the recalled set
/// is pinned like every other resolution input. Two subjects recall different
/// sets and therefore resolve to different hashes, which is what stops a fork
/// laundering one principal's knowledge into another's session.
///
/// Covers edges as well as entries: a relation changes what the model is told
/// happened, so a set that gained one is not the set that was pinned.
pub fn recall_bytes(recalled: &Recalled) -> Vec<u8> {
    let mut out = Vec::new();
    for e in &recalled.entries {
        if e.scope == EntryScope::Org {
            out.push(0x1c);
            out.extend_from_slice(b"org");
            out.push(0x1f);
        }
        // Escape `0x1c` in `kind` by doubling it so no Personal kind string
        // (such as `"\x1corg\x1fconvention"`) can collide with the Org scope
        // prefix, while keeping ordinary kinds byte-identical for legacy pins.
        for &b in e.kind.as_bytes() {
            out.push(b);
            if b == 0x1c {
                out.push(0x1c);
            }
        }
        out.push(0x1f);
        out.extend_from_slice(e.label.as_bytes());
        out.push(0x1f);
        out.extend_from_slice(format!("{:?}", e.class()).as_bytes());
        out.push(0x1f);
        match &e.body {
            Payload::Inline { bytes, .. } => out.extend_from_slice(bytes),
            Payload::Ref(r) => out.extend_from_slice(&r.digest.bytes()),
            Payload::Tombstone { digest, .. } => out.extend_from_slice(&digest.bytes()),
        }
        out.push(0x1e);
    }
    out.push(0x1d);
    for e in &recalled.edges {
        out.extend_from_slice(e.from.as_str().as_bytes());
        out.push(0x1f);
        out.extend_from_slice(e.rel.as_bytes());
        out.push(0x1f);
        out.extend_from_slice(e.to.as_str().as_bytes());
        out.push(0x1e);
    }
    out
}

/// In-process knowledge store for tests, demos, and single-node runs.
#[derive(Clone, Default)]
pub struct MemoryKnowledge {
    inner: Arc<Mutex<Inner>>,
}

#[derive(Default)]
struct Inner {
    personal: BTreeMap<(u128, u128), Vec<Entry>>,
    personal_edges: BTreeMap<(u128, u128), Vec<Edge>>,
    org: BTreeMap<u128, Vec<Entry>>,
    org_edges: BTreeMap<u128, Vec<Edge>>,
}

impl Inner {
    fn org_has(&self, tenant: u128, id: &EntryId) -> bool {
        self.org
            .get(&tenant)
            .is_some_and(|v| v.iter().any(|e| &e.id() == id))
    }

    fn personal_has(&self, tenant: u128, subject: u128, id: &EntryId) -> bool {
        self.personal
            .get(&(tenant, subject))
            .is_some_and(|v| v.iter().any(|e| &e.id() == id))
    }
}

impl MemoryKnowledge {
    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl KnowledgePort for MemoryKnowledge {
    fn recall(&self, tenant: TenantId, subject: SubjectId) -> Result<Recalled, KnowledgeError> {
        let inner = self.lock();
        let (t, s) = (tenant.raw(), subject.raw());
        let mut entries = inner.org.get(&t).cloned().unwrap_or_default();
        if let Some(mine) = inner.personal.get(&(t, s)) {
            entries.extend(mine.iter().cloned());
        }
        let mut edges = inner.org_edges.get(&t).cloned().unwrap_or_default();
        if let Some(mine) = inner.personal_edges.get(&(t, s)) {
            edges.extend(mine.iter().cloned());
        }
        Ok(Recalled { entries, edges })
    }

    fn harvest_personal(
        &self,
        tenant: TenantId,
        subject: SubjectId,
        entries: Vec<Entry>,
    ) -> Result<(), KnowledgeError> {
        let mut inner = self.lock();
        let slot = inner
            .personal
            .entry((tenant.raw(), subject.raw()))
            .or_default();
        for e in entries {
            let e = e.with_scope(EntryScope::Personal);
            // Converge on the id rather than accumulating duplicates: the same
            // topic asked twice is one node with the newer body.
            if let Some(existing) = slot.iter_mut().find(|x| x.id() == e.id()) {
                *existing = e;
            } else {
                slot.push(e);
            }
        }
        Ok(())
    }

    fn relate_personal(
        &self,
        tenant: TenantId,
        subject: SubjectId,
        edges: Vec<Edge>,
    ) -> Result<(), KnowledgeError> {
        let mut inner = self.lock();
        let (t, s) = (tenant.raw(), subject.raw());
        for e in &edges {
            for id in [&e.from, &e.to] {
                if !inner.personal_has(t, s, id) && !inner.org_has(t, id) {
                    return Err(KnowledgeError::DanglingEdge { id: id.clone() });
                }
            }
        }
        let slot = inner.personal_edges.entry((t, s)).or_default();
        for e in edges {
            if !slot.contains(&e) {
                slot.push(e);
            }
        }
        Ok(())
    }

    fn put_org(&self, tenant: TenantId, entries: Vec<Entry>) -> Result<(), KnowledgeError> {
        // Check the whole batch before writing any of it, so a refusal in the
        // middle cannot leave the earlier entries stored.
        for e in &entries {
            if e.class() != Class::Operational {
                return Err(KnowledgeError::OrgClassRefused { class: e.class() });
            }
        }
        let mut inner = self.lock();
        let slot = inner.org.entry(tenant.raw()).or_default();
        for e in entries {
            let e = e.with_scope(EntryScope::Org);
            if let Some(existing) = slot.iter_mut().find(|x| x.id() == e.id()) {
                *existing = e;
            } else {
                slot.push(e);
            }
        }
        Ok(())
    }

    fn relate_org(&self, tenant: TenantId, edges: Vec<Edge>) -> Result<(), KnowledgeError> {
        let mut inner = self.lock();
        let t = tenant.raw();
        for e in &edges {
            for id in [&e.from, &e.to] {
                if inner.org_has(t, id) {
                    continue;
                }
                // Distinguish "exists but is personal" from "does not exist":
                // the first is a leak the caller should hear about by name.
                let personal = inner
                    .personal
                    .iter()
                    .any(|((pt, _), v)| *pt == t && v.iter().any(|x| &x.id() == id));
                return Err(if personal {
                    KnowledgeError::OrgEdgeCrossesStores { id: id.clone() }
                } else {
                    KnowledgeError::DanglingEdge { id: id.clone() }
                });
            }
        }
        let slot = inner.org_edges.entry(t).or_default();
        for e in edges {
            if !slot.contains(&e) {
                slot.push(e);
            }
        }
        Ok(())
    }

    fn forget_subject(&self, tenant: TenantId, subject: SubjectId) {
        let mut inner = self.lock();
        let key = (tenant.raw(), subject.raw());
        inner.personal.remove(&key);
        inner.personal_edges.remove(&key);
    }

    fn forget_entry(&self, tenant: TenantId, subject: SubjectId, id: &EntryId) {
        let mut inner = self.lock();
        let key = (tenant.raw(), subject.raw());
        if let Some(v) = inner.personal.get_mut(&key) {
            v.retain(|e| &e.id() != id);
        }
        if let Some(v) = inner.personal_edges.get_mut(&key) {
            v.retain(|e| &e.from != id && &e.to != id);
        }
    }

    fn forget_org(&self, tenant: TenantId, id: &EntryId) {
        let mut inner = self.lock();
        let t = tenant.raw();
        if let Some(v) = inner.org.get_mut(&t) {
            v.retain(|e| &e.id() != id);
        }
        if let Some(v) = inner.org_edges.get_mut(&t) {
            v.retain(|e| &e.from != id && &e.to != id);
        }
        for ((pt, _), v) in inner.personal_edges.iter_mut() {
            if *pt == t {
                v.retain(|e| &e.from != id && &e.to != id);
            }
        }
    }

    fn search(
        &self,
        tenant: TenantId,
        kinds: &[&str],
        query: &str,
        limit: usize,
    ) -> Result<Vec<Entry>, KnowledgeError> {
        let org = self
            .lock()
            .org
            .get(&tenant.raw())
            .cloned()
            .unwrap_or_default();
        Ok(rank(org, kinds, query, limit))
    }

    fn expire(&self, tenant: TenantId, cutoffs: &Expiry) -> Result<usize, KnowledgeError> {
        let mut inner = self.lock();
        let t = tenant.raw();
        let mut gone = 0usize;
        let mut sweep = |entries: &mut Vec<Entry>, edges: Option<&mut Vec<Edge>>| {
            let dead: Vec<EntryId> = entries
                .iter()
                .filter(|e| cutoffs.expired(e))
                .map(Entry::id)
                .collect();
            gone += dead.len();
            entries.retain(|e| !dead.contains(&e.id()));
            if let Some(edges) = edges {
                edges.retain(|e| !dead.contains(&e.from) && !dead.contains(&e.to));
            }
            dead
        };
        let Inner {
            personal,
            personal_edges,
            org,
            org_edges,
        } = &mut *inner;
        let mut dead_org = Vec::new();
        if let Some(entries) = org.get_mut(&t) {
            dead_org = sweep(entries, org_edges.get_mut(&t));
        }
        for ((pt, ps), entries) in personal.iter_mut() {
            if *pt == t {
                sweep(entries, personal_edges.get_mut(&(*pt, *ps)));
            }
        }
        // A personal edge may point at an org entry, and must not outlive it.
        for ((pt, _), edges) in personal_edges.iter_mut() {
            if *pt == t {
                edges.retain(|e| !dead_org.contains(&e.from) && !dead_org.contains(&e.to));
            }
        }
        Ok(gone)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::types::{ContentDigest, DataRef};

    fn tenant() -> TenantId {
        TenantId::from_raw(1)
    }

    fn op(kind: &str, label: &str) -> Entry {
        Entry::new(kind, label, Payload::inline_text("v", Class::Operational))
    }

    fn mine(kind: &str, label: &str) -> Entry {
        Entry::new(
            kind,
            label,
            Payload::inline_text("v", Class::CustomerContent),
        )
    }

    /// The rule the two-store split exists for.
    ///
    /// A single tenant-scoped store would surface one user's history in
    /// another user's session, and a consumer tenant holds millions of users.
    #[test]
    fn personal_knowledge_never_crosses_subjects() {
        let k = MemoryKnowledge::default();
        let alice = SubjectId::from_raw(2);
        let bob = SubjectId::from_raw(3);
        k.harvest_personal(tenant(), alice, vec![mine("topic", "alice deduction")])
            .unwrap();
        assert!(k.recall(tenant(), bob).unwrap().entries.is_empty());
        assert_eq!(k.recall(tenant(), alice).unwrap().entries.len(), 1);
    }

    /// Personal knowledge is keyed on tenant as well as subject, so the same
    /// subject id under a different tenant is a different principal.
    #[test]
    fn personal_knowledge_never_crosses_tenants() {
        let k = MemoryKnowledge::default();
        let subject = SubjectId::from_raw(2);
        k.harvest_personal(tenant(), subject, vec![mine("topic", "t1")])
            .unwrap();
        assert!(k
            .recall(TenantId::from_raw(99), subject)
            .unwrap()
            .entries
            .is_empty());
    }

    /// Org knowledge is tenant-wide, so anything above `Operational` in it is
    /// a leak across every user of that tenant. Refused, not downgraded.
    #[test]
    fn org_knowledge_refuses_anything_above_operational() {
        let k = MemoryKnowledge::default();
        for class in [Class::CustomerContent, Class::Sensitive] {
            let err = k
                .put_org(
                    tenant(),
                    vec![Entry::new("note", "x", Payload::inline_text("v", class))],
                )
                .unwrap_err();
            assert_eq!(err, KnowledgeError::OrgClassRefused { class });
        }
        assert!(k
            .recall(tenant(), SubjectId::from_raw(2))
            .unwrap()
            .entries
            .is_empty());
    }

    /// A refusal partway through a batch must not leave the earlier entries
    /// stored, or a caller retrying the batch double-writes the good half.
    #[test]
    fn a_refused_batch_writes_nothing() {
        let k = MemoryKnowledge::default();
        let batch = vec![
            op("convention", "ok"),
            Entry::new("note", "leak", Payload::inline_text("v", Class::Sensitive)),
        ];
        assert!(k.put_org(tenant(), batch).is_err());
        assert!(k
            .recall(tenant(), SubjectId::from_raw(2))
            .unwrap()
            .entries
            .is_empty());
    }

    /// Org knowledge reaches every subject in the tenant; that is its point.
    #[test]
    fn org_knowledge_reaches_every_subject() {
        let k = MemoryKnowledge::default();
        k.put_org(tenant(), vec![op("convention", "house style")])
            .unwrap();
        for s in [2u128, 3, 4] {
            assert_eq!(
                k.recall(tenant(), SubjectId::from_raw(s))
                    .unwrap()
                    .entries
                    .len(),
                1
            );
        }
    }

    /// An org edge naming a personal entry would publish that entry's id to
    /// every subject in the tenant, and the id is derived from its label.
    #[test]
    fn an_org_edge_may_not_reach_into_personal_knowledge() {
        let k = MemoryKnowledge::default();
        let alice = SubjectId::from_raw(2);
        k.put_org(tenant(), vec![op("convention", "house style")])
            .unwrap();
        k.harvest_personal(tenant(), alice, vec![mine("topic", "her salary")])
            .unwrap();
        let err = k
            .relate_org(
                tenant(),
                vec![Edge::new(
                    EntryId::of("convention", "house style"),
                    "about",
                    EntryId::of("topic", "her salary"),
                )],
            )
            .unwrap_err();
        assert_eq!(
            err,
            KnowledgeError::OrgEdgeCrossesStores {
                id: EntryId::of("topic", "her salary")
            }
        );
        assert!(k
            .recall(tenant(), SubjectId::from_raw(9))
            .unwrap()
            .edges
            .is_empty());
    }

    /// A personal edge may reference org entries: it is stored in the narrower
    /// scope, so nothing is published by pointing at shared knowledge.
    #[test]
    fn a_personal_edge_may_reference_org_entries() {
        let k = MemoryKnowledge::default();
        let alice = SubjectId::from_raw(2);
        let bob = SubjectId::from_raw(3);
        k.put_org(tenant(), vec![op("convention", "house style")])
            .unwrap();
        k.harvest_personal(tenant(), alice, vec![mine("topic", "her question")])
            .unwrap();
        k.relate_personal(
            tenant(),
            alice,
            vec![Edge::new(
                EntryId::of("topic", "her question"),
                "about",
                EntryId::of("convention", "house style"),
            )],
        )
        .unwrap();
        assert_eq!(k.recall(tenant(), alice).unwrap().edges.len(), 1);
        // Bob shares the org entry but not Alice's relation to it.
        assert!(k.recall(tenant(), bob).unwrap().edges.is_empty());
    }

    /// Dangling edges are refused, so recall never renders a relation to
    /// nothing and a caller cannot probe for ids it has no access to.
    #[test]
    fn edges_to_absent_entries_are_refused() {
        let k = MemoryKnowledge::default();
        let alice = SubjectId::from_raw(2);
        k.harvest_personal(tenant(), alice, vec![mine("topic", "here")])
            .unwrap();
        let err = k
            .relate_personal(
                tenant(),
                alice,
                vec![Edge::new(
                    EntryId::of("topic", "here"),
                    "then",
                    EntryId::of("topic", "nowhere"),
                )],
            )
            .unwrap_err();
        assert_eq!(
            err,
            KnowledgeError::DanglingEdge {
                id: EntryId::of("topic", "nowhere")
            }
        );
        assert!(k.recall(tenant(), alice).unwrap().edges.is_empty());
    }

    /// An edge renders at the join of its endpoints, because edge text is
    /// built from ids and an id carries the entry's label.
    #[test]
    fn an_edge_renders_at_the_join_of_its_endpoints() {
        let k = MemoryKnowledge::default();
        let alice = SubjectId::from_raw(2);
        k.put_org(tenant(), vec![op("convention", "house style")])
            .unwrap();
        k.harvest_personal(tenant(), alice, vec![mine("topic", "her question")])
            .unwrap();
        let edge = Edge::new(
            EntryId::of("topic", "her question"),
            "about",
            EntryId::of("convention", "house style"),
        );
        k.relate_personal(tenant(), alice, vec![edge.clone()])
            .unwrap();
        let recalled = k.recall(tenant(), alice).unwrap();
        assert_eq!(recalled.edge_class(&edge), Class::CustomerContent);
        // An endpoint nobody can see fails closed rather than reading as safe.
        assert_eq!(
            recalled.class_of(&EntryId::of("topic", "absent")),
            Class::Sensitive
        );
    }

    /// Ids are derived, so the same topic asked twice converges on one entry
    /// instead of accumulating duplicates across sessions.
    #[test]
    fn harvesting_the_same_topic_twice_converges() {
        let k = MemoryKnowledge::default();
        let alice = SubjectId::from_raw(2);
        k.harvest_personal(tenant(), alice, vec![mine("topic", "How do I rotate?")])
            .unwrap();
        k.harvest_personal(tenant(), alice, vec![mine("topic", "how do i rotate")])
            .unwrap();
        assert_eq!(k.recall(tenant(), alice).unwrap().entries.len(), 1);
    }

    /// Forgetting a subject drops their entries and edges, and leaves the
    /// tenant's org knowledge and other subjects untouched.
    #[test]
    fn forget_subject_drops_only_that_subject() {
        let k = MemoryKnowledge::default();
        let alice = SubjectId::from_raw(2);
        let bob = SubjectId::from_raw(3);
        for s in [alice, bob] {
            k.harvest_personal(tenant(), s, vec![mine("topic", "a"), mine("topic", "b")])
                .unwrap();
            k.relate_personal(
                tenant(),
                s,
                vec![Edge::new(
                    EntryId::of("topic", "a"),
                    "then",
                    EntryId::of("topic", "b"),
                )],
            )
            .unwrap();
        }
        k.put_org(tenant(), vec![op("convention", "c")]).unwrap();
        k.forget_subject(tenant(), alice);
        let gone = k.recall(tenant(), alice).unwrap();
        assert_eq!(gone.entries.len(), 1); // org only
        assert!(gone.edges.is_empty());
        let kept = k.recall(tenant(), bob).unwrap();
        assert_eq!(kept.entries.len(), 3);
        assert_eq!(kept.edges.len(), 1);
    }

    /// Removing one entry takes its edges with it, rather than leaving a
    /// relation to nothing that `relate_personal` would have refused.
    #[test]
    fn forget_entry_takes_its_edges() {
        let k = MemoryKnowledge::default();
        let alice = SubjectId::from_raw(2);
        k.harvest_personal(
            tenant(),
            alice,
            vec![mine("topic", "a"), mine("topic", "b"), mine("topic", "c")],
        )
        .unwrap();
        k.relate_personal(
            tenant(),
            alice,
            vec![
                Edge::new(EntryId::of("topic", "a"), "then", EntryId::of("topic", "b")),
                Edge::new(EntryId::of("topic", "b"), "then", EntryId::of("topic", "c")),
            ],
        )
        .unwrap();
        k.forget_entry(tenant(), alice, &EntryId::of("topic", "a"));
        let left = k.recall(tenant(), alice).unwrap();
        assert_eq!(left.entries.len(), 2);
        assert_eq!(left.edges.len(), 1);
        assert!(left
            .edges
            .iter()
            .all(|e| e.from != EntryId::of("topic", "a")));
    }

    /// The memory adapter holds the same contract the durable one does.
    #[test]
    fn memory_holds_the_shared_contract() {
        crate::knowledge::conformance::suite(&MemoryKnowledge::default());
    }

    /// Entries keep the class they were harvested at, because `golem-derive`
    /// wraps on class: flattening to `Operational` here would silently
    /// unwrap recalled content in the prompt.
    #[test]
    fn entries_keep_their_harvested_class() {
        let r = DataRef {
            digest: ContentDigest::from_bytes([7; 32]),
            class: Class::Sensitive,
            source_subject: SubjectId::from_raw(2),
        };
        let e = Entry::new("topic", "regulated", Payload::Ref(r));
        assert_eq!(e.class(), Class::Sensitive);
    }

    /// Different principals recall different sets, so they hash differently.
    ///
    /// This is what stops a fork laundering one principal's knowledge into
    /// another's session: `ResolutionInputs::knowledge` takes these bytes.
    #[test]
    fn recall_bytes_distinguish_principals_and_are_stable() {
        let k = MemoryKnowledge::default();
        let alice = SubjectId::from_raw(2);
        let bob = SubjectId::from_raw(3);
        k.harvest_personal(tenant(), alice, vec![mine("topic", "hers")])
            .unwrap();
        k.harvest_personal(tenant(), bob, vec![mine("topic", "his")])
            .unwrap();
        let a = recall_bytes(&k.recall(tenant(), alice).unwrap());
        let b = recall_bytes(&k.recall(tenant(), bob).unwrap());
        assert_ne!(a, b);
        assert_eq!(a, recall_bytes(&k.recall(tenant(), alice).unwrap()));
    }

    /// A class change alone must move the bytes, or a downgraded entry would
    /// resolve to the same epoch as the original.
    #[test]
    fn recall_bytes_change_when_only_the_class_does() {
        let operational = Recalled {
            entries: vec![op("topic", "same")],
            edges: Vec::new(),
        };
        let customer = Recalled {
            entries: vec![mine("topic", "same")],
            edges: Vec::new(),
        };
        assert_ne!(recall_bytes(&operational), recall_bytes(&customer));
    }

    /// Gaining a relation changes what the model is told happened, so the set
    /// that gained one is not the set that was pinned.
    #[test]
    fn recall_bytes_cover_edges() {
        let entries = vec![op("topic", "a"), op("topic", "b")];
        let without = Recalled {
            entries: entries.clone(),
            edges: Vec::new(),
        };
        let with = Recalled {
            entries,
            edges: vec![Edge::new(
                EntryId::of("topic", "a"),
                "then",
                EntryId::of("topic", "b"),
            )],
        };
        assert_ne!(recall_bytes(&without), recall_bytes(&with));
    }

    #[test]
    fn recall_bytes_change_when_only_scope_differs() {
        let personal = Recalled {
            entries: vec![op("convention", "rule").with_scope(EntryScope::Personal)],
            edges: Vec::new(),
        };
        let org = Recalled {
            entries: vec![op("convention", "rule").with_scope(EntryScope::Org)],
            edges: Vec::new(),
        };
        assert_ne!(recall_bytes(&personal), recall_bytes(&org));

        // A Personal kind carrying the literal Org marker bytes must not collide
        // with an Org entry of the unprefixed kind.
        let spoofed_personal = Recalled {
            entries: vec![op("\x1corg\x1fconvention", "rule").with_scope(EntryScope::Personal)],
            edges: Vec::new(),
        };
        assert_ne!(recall_bytes(&spoofed_personal), recall_bytes(&org));
    }
}
