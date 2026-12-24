//! A source store in process memory, for tests and demo mode.

use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;

use crate::source::{
    apply, changed_paths, tree_of, AppRef, Change, Expect, Revision, RevisionId, SourceStore,
    StoreError,
};

type Kept = Vec<(Revision, BTreeMap<String, String>)>;

/// Every revision of every app, with each revision's whole tree.
#[derive(Debug, Default)]
pub struct MemorySource {
    apps: Mutex<HashMap<AppRef, Kept>>,
}

impl MemorySource {
    fn poisoned() -> StoreError {
        StoreError::Failed("in-memory source lock poisoned".to_string())
    }
}

impl SourceStore for MemorySource {
    fn head(&self, app: &AppRef) -> Result<Option<Revision>, StoreError> {
        let apps = self.apps.lock().map_err(|_| Self::poisoned())?;
        Ok(apps.get(app).and_then(|k| k.last()).map(|(r, _)| r.clone()))
    }

    fn files(&self, app: &AppRef, at: RevisionId) -> Result<BTreeMap<String, String>, StoreError> {
        let apps = self.apps.lock().map_err(|_| Self::poisoned())?;
        apps.get(app)
            .and_then(|k| k.iter().find(|(r, _)| r.id == at))
            .map(|(_, files)| files.clone())
            .ok_or(StoreError::NoSuchRevision(at))
    }

    fn write(
        &self,
        app: &AppRef,
        expect: Expect,
        changes: &[Change],
    ) -> Result<Revision, StoreError> {
        if changes.is_empty() {
            return Err(StoreError::Failed(
                "a revision changes at least one path".to_string(),
            ));
        }
        let mut apps = self.apps.lock().map_err(|_| Self::poisoned())?;
        let kept = apps.entry(app.clone()).or_default();
        let head = kept.last().map(|(r, _)| r.id);
        if let Expect::Head(want) = expect {
            if want != head {
                return Err(StoreError::Conflict { head });
            }
        }
        let mut files = kept.last().map(|(_, f)| f.clone()).unwrap_or_default();
        apply(&mut files, changes);
        let revision = Revision {
            id: RevisionId::from_raw(head.map_or(1, |h| h.raw() + 1)),
            parent: head,
            tree: tree_of(&files),
            changed: changed_paths(changes),
        };
        kept.push((revision.clone(), files));
        Ok(revision)
    }

    fn revisions(&self, app: &AppRef) -> Result<Vec<Revision>, StoreError> {
        let apps = self.apps.lock().map_err(|_| Self::poisoned())?;
        Ok(apps
            .get(app)
            .map(|k| k.iter().map(|(r, _)| r.clone()).collect())
            .unwrap_or_default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn meets_the_source_store_contract() {
        crate::source::conformance::suite(MemorySource::default);
    }
}
