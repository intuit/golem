//! The in-process source, for tests and for the conformance suite.
//!
//! Backed by a [`BTreeMap`], which is what makes [`ContextPort::list`] sorted
//! here without sorting: the contract says sorted by id, and an ordered map
//! already is. An adapter over something unordered has to sort on the way out.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard};

use super::{ContextError, ContextId, ContextMeta, ContextPort, ContextStore};

/// A source held in memory, shared by handle.
///
/// Cloning shares one set of items, so a test can hand a clone to the code
/// under test and still assert against what it wrote.
#[derive(Clone, Default)]
pub struct MemoryContext {
    items: Arc<Mutex<BTreeMap<ContextId, (ContextMeta, String)>>>,
}

/// Construct an empty in-memory source. See [`MemoryContext`].
pub fn memory_context() -> MemoryContext {
    MemoryContext::default()
}

impl MemoryContext {
    /// Offer an item with full metadata, as an authored source would.
    ///
    /// [`ContextStore::put`] cannot do this: it takes a body and no metadata,
    /// because its caller is storing text rather than publishing a skill.
    pub fn offer(&self, id: &str, name: &str, description: &str, body: &str) {
        self.offer_requiring(id, name, description, &[], body);
    }

    /// [`MemoryContext::offer`] for an item that needs tools registered.
    pub fn offer_requiring(
        &self,
        id: &str,
        name: &str,
        description: &str,
        requires: &[&str],
        body: &str,
    ) {
        let id = ContextId::new(id);
        let meta = ContextMeta {
            id: id.clone(),
            name: name.to_string(),
            description: description.to_string(),
            requires: requires.iter().map(|r| (*r).to_string()).collect(),
        };
        self.lock().insert(id, (meta, body.to_string()));
    }

    fn lock(&self) -> MutexGuard<'_, BTreeMap<ContextId, (ContextMeta, String)>> {
        self.items.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl ContextPort for MemoryContext {
    fn list(&self) -> Result<Vec<ContextMeta>, ContextError> {
        Ok(self.lock().values().map(|(meta, _)| meta.clone()).collect())
    }

    fn get(&self, id: &ContextId) -> Result<String, ContextError> {
        self.lock()
            .get(id)
            .map(|(_, body)| body.clone())
            .ok_or_else(|| ContextError::NotFound(id.clone()))
    }
}

impl ContextStore for MemoryContext {
    /// Replaces the body and leaves existing metadata alone.
    ///
    /// An id nobody offered gets the id as its name and no description, which
    /// is the same answer `golem-context-dir` gives a file with no
    /// frontmatter: a stored item is still worth listing.
    fn put(&self, id: &ContextId, body: &str) -> Result<(), ContextError> {
        let mut items = self.lock();
        match items.get_mut(id) {
            Some((_, existing)) => *existing = body.to_string(),
            None => {
                let meta = ContextMeta {
                    id: id.clone(),
                    name: id.as_str().to_string(),
                    description: String::new(),
                    requires: Vec::new(),
                };
                items.insert(id.clone(), (meta, body.to_string()));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn an_offered_item_lists_with_its_metadata_and_gets_its_body() {
        let source = memory_context();
        source.offer(
            "plan-mode",
            "Plan mode",
            "Plan before writing.",
            "Ask first.",
        );

        let listed = source.list().unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].name, "Plan mode");
        assert_eq!(listed[0].description, "Plan before writing.");
        assert_eq!(
            source.get(&ContextId::new("plan-mode")).unwrap(),
            "Ask first."
        );
    }

    /// An edit is visible through every clone, which is what lets a test hold
    /// one handle and hand another to the code under test.
    #[test]
    fn clones_share_one_set_of_items() {
        let a = memory_context();
        let b = a.clone();
        b.put(&ContextId::new("role"), "changed").unwrap();
        assert_eq!(a.get(&ContextId::new("role")).unwrap(), "changed");
    }

    #[test]
    fn put_names_an_item_nobody_offered_and_leaves_an_offered_name_alone() {
        let source = memory_context();
        source.put(&ContextId::new("role"), "text").unwrap();
        assert_eq!(source.list().unwrap()[0].name, "role");
        assert_eq!(source.list().unwrap()[0].description, "");

        source.offer("voice", "Voice", "How it sounds.", "terse");
        source.put(&ContextId::new("voice"), "blunt").unwrap();
        let listed = source.list().unwrap();
        let voice = &listed[1];
        assert_eq!(voice.name, "Voice", "put must not rewrite metadata");
        assert_eq!(source.get(&ContextId::new("voice")).unwrap(), "blunt");
    }
}
