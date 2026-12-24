//! Authored context: named standing instructions, from a source.
//!
//! "Authored" is the line this port draws. [`ContextPort`] supplies text a
//! person wrote and a source can name — an operator's standing instructions, a
//! working method, a house style. [`crate::knowledge::KnowledgePort`] supplies
//! recall, which is storage keyed by tenant and subject with harvesting and
//! graph edges behind it. Folding the two together means adding tenant and
//! subject parameters, a harvest method, and edges to this trait, at which
//! point it is `KnowledgePort` with a wider surface and a new name.
//!
//! Both are marshalled into a model call by the composer, which is where that
//! job already lives.
//!
//! # Two methods, because metadata and body are different things
//!
//! [`ContextPort::list`] returns metadata only; [`ContextPort::get`] returns
//! one body. The split is not tidiness — it is progressive disclosure, and it
//! is why a source holding a hundred items costs a hundred descriptions in
//! the window rather than a hundred bodies. A source that returned bodies
//! from `list` would defeat it invisibly, costing tokens rather than
//! correctness, which is why the conformance suite asserts against it rather
//! than leaving it to review.
//!
//! # Reading and writing are different traits
//!
//! [`ContextPort`] is read-only, because the sources worth having include ones
//! that cannot accept a write: a service with review and versioning behind it
//! offers text and refuses to be edited through this seam.
//! [`ContextStore`] adds [`ContextStore::put`] for the sources that can, and
//! is what [`crate::prompt::PromptBook`] requires. An adapter implements one
//! or both, and a caller asks for exactly what it needs.
//!
//! # Choosing an implementation
//!
//! | Implementation | Use when |
//! |---|---|
//! | [`NoContext`] | No authored context. **The default.** |
//! | [`MemoryContext`] | Tests, and the double the conformance suite runs against. |
//! | `golem-context-dir` | A folder of Markdown. |
//!
//! ```
//! use golem_core::context::{no_context, ContextId, ContextPort};
//!
//! let source = no_context();
//! assert!(source.list().unwrap().is_empty());
//! assert!(source.get(&ContextId::new("plan-mode")).is_err());
//! ```

pub mod conformance;
pub mod memory;

pub use memory::{memory_context, MemoryContext};

use std::fmt;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// An opaque name for one item of authored context.
///
/// A folder makes one from a filename stem and a table from a primary key, and
/// nothing downstream may assume either. Carried and compared, never parsed —
/// the same rule as [`crate::types::TreeRef`], for the same reason: the first
/// caller to slice one would have made core depend on an adapter's choice.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ContextId(String);

impl ContextId {
    /// Wrap a source's name for an item. The caller is that source.
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    /// The name, for handing back to the source that issued it.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for ContextId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// What a source offers, without the body. Level one of two.
///
/// This is the part that can afford to be always resident, so `description` is
/// load-bearing rather than decoration: it is what a reader routes on, and an
/// item whose description does not say *when* to use it will not be chosen.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContextMeta {
    /// How to ask for the body.
    pub id: ContextId,
    /// What an operator sees in a list.
    pub name: String,
    /// What this does and when to use it. The routing surface.
    pub description: String,
    /// Tool names this item needs registered before it may be offered.
    /// Empty for an item that needs none. See [`Requiring`].
    pub requires: Vec<String>,
}

/// Why a source could not answer.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum ContextError {
    /// This source holds no item under that id.
    ///
    /// Distinct from an empty body on purpose: a caller that cannot tell "no
    /// such item" from "an item that says nothing" cannot tell them apart
    /// later either.
    #[error("no authored context item {0}")]
    NotFound(ContextId),
    /// The source exists but could not be reached or read.
    ///
    /// Owned rather than `&'static str` because a source is often relaying
    /// somebody else's failure, and the reason is the difference between a
    /// caller that retries and one that gives up. Matches
    /// [`crate::sandbox::SandboxError::Unavailable`].
    #[error("unavailable: {0}")]
    Unavailable(String),
}

/// A source of authored context, read-only.
pub trait ContextPort {
    /// Every item this source offers, sorted by id. Metadata only.
    ///
    /// Sorted so a list does not reshuffle between renders. An empty source
    /// lists empty rather than erroring — a deployment offering nothing is
    /// ordinary, not broken.
    ///
    /// # Errors
    ///
    /// [`ContextError::Unavailable`] when the source cannot be reached. A
    /// source that is merely absent lists empty instead.
    fn list(&self) -> Result<Vec<ContextMeta>, ContextError>;

    /// One item's body. Level two of two.
    ///
    /// # Errors
    ///
    /// [`ContextError::NotFound`] when this source holds no such id, or
    /// [`ContextError::Unavailable`] when it holds one it could not read.
    fn get(&self, id: &ContextId) -> Result<String, ContextError>;
}

/// A source that can also be written to.
///
/// Separate from [`ContextPort`] so a read-only source is not forced to
/// implement a method it must refuse.
pub trait ContextStore: ContextPort {
    /// Store `body` under `id`, replacing any previous body.
    ///
    /// # Errors
    ///
    /// [`ContextError::NotFound`] when this source cannot hold that id at all,
    /// or [`ContextError::Unavailable`] when the write failed.
    fn put(&self, id: &ContextId, body: &str) -> Result<(), ContextError>;
}

/// The source that offers nothing. **The default.**
///
/// The counterpart of [`crate::sandbox::NoExec`]: a deployment with no
/// authored context needs no configuration, and one that unexpectedly asks
/// for an item is told there is none rather than handed an empty string.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoContext;

/// Construct the empty source. See [`NoContext`].
pub fn no_context() -> NoContext {
    NoContext
}

impl ContextPort for NoContext {
    fn list(&self) -> Result<Vec<ContextMeta>, ContextError> {
        Ok(Vec::new())
    }

    fn get(&self, id: &ContextId) -> Result<String, ContextError> {
        Err(ContextError::NotFound(id.clone()))
    }
}

/// A source that hides every item whose [`ContextMeta::requires`] are not
/// all present.
///
/// A hidden item is [`ContextError::NotFound`] from [`ContextPort::get`],
/// the same answer an unknown one gets, so a reader cannot tell "exists but
/// unavailable here" from "does not exist".
#[derive(Clone, Debug)]
pub struct Requiring<P> {
    inner: P,
    present: std::collections::BTreeSet<String>,
}

impl<P: ContextPort> Requiring<P> {
    /// `inner`, filtered to what the tool names in `present` allow.
    pub fn new(inner: P, present: impl IntoIterator<Item = String>) -> Self {
        Self {
            inner,
            present: present.into_iter().collect(),
        }
    }

    fn met(&self, meta: &ContextMeta) -> bool {
        meta.requires.iter().all(|r| self.present.contains(r))
    }
}

impl<P: ContextPort> ContextPort for Requiring<P> {
    fn list(&self) -> Result<Vec<ContextMeta>, ContextError> {
        Ok(self
            .inner
            .list()?
            .into_iter()
            .filter(|m| self.met(m))
            .collect())
    }

    fn get(&self, id: &ContextId) -> Result<String, ContextError> {
        let hidden = self
            .inner
            .list()?
            .into_iter()
            .any(|m| &m.id == id && !self.met(&m));
        if hidden {
            return Err(ContextError::NotFound(id.clone()));
        }
        self.inner.get(id)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    /// Core carries the id and never parses one. A test asserting a length or
    /// an alphabet would be core knowing it holds a filename stem.
    #[test]
    fn an_id_is_carried_without_being_interpreted() {
        let stem = ContextId::new("plan-mode");
        assert_eq!(stem.as_str(), "plan-mode");
        assert_eq!(stem.to_string(), "plan-mode");

        let key = ContextId::new("7f3a91");
        assert_eq!(key.as_str(), "7f3a91");
        assert_ne!(stem, key);
    }

    #[test]
    fn an_id_round_trips_through_serde() {
        let id = ContextId::new("plan-mode");
        let json = serde_json::to_string(&id).unwrap();
        assert_eq!(json, "\"plan-mode\"");
        assert_eq!(serde_json::from_str::<ContextId>(&json).unwrap(), id);
    }

    /// The refusal names the id, because a caller that asked for one of
    /// several items needs to know which one is missing.
    #[test]
    fn not_found_names_what_was_asked_for() {
        let err = ContextError::NotFound(ContextId::new("plan-mode"));
        assert_eq!(err.to_string(), "no authored context item plan-mode");
    }

    /// Asserted directly here rather than through the conformance suite,
    /// which does not exist until Task 3 and covers this source again there.
    #[test]
    fn the_default_source_offers_nothing_and_refuses_every_get() {
        let source = no_context();
        assert!(source.list().unwrap().is_empty());
        for id in ["plan-mode", "role", "anything-at-all"] {
            let err = source.get(&ContextId::new(id)).unwrap_err();
            assert!(matches!(err, ContextError::NotFound(_)), "{id} was {err:?}");
        }
    }

    #[test]
    fn a_skill_whose_tools_are_absent_is_neither_listed_nor_loadable() {
        let source = MemoryContext::default();
        source.offer("plain", "Plain", "No tools needed.", "plain body");
        source.offer_requiring(
            "bi",
            "BI",
            "Reports.",
            &["bi_plan", "run_report"],
            "bi body",
        );

        let partial = Requiring::new(source.clone(), ["bi_plan".to_string()]);
        let ids: Vec<_> = partial.list().unwrap().into_iter().map(|m| m.id).collect();
        assert_eq!(ids, vec![ContextId::new("plain")]);
        assert_eq!(
            partial.get(&ContextId::new("bi")),
            Err(ContextError::NotFound(ContextId::new("bi"))),
            "hidden reads exactly like unknown"
        );
        assert_eq!(
            partial.get(&ContextId::new("nope")),
            Err(ContextError::NotFound(ContextId::new("nope")))
        );

        let full = Requiring::new(source, ["bi_plan".to_string(), "run_report".to_string()]);
        assert_eq!(full.list().unwrap().len(), 2);
        assert_eq!(full.get(&ContextId::new("bi")).unwrap(), "bi body");
    }
}
