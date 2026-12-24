//! The record of what a tenant has authored.
//!
//! A [`SourceStore`] holds files by (tenant, app, path), and every write is a
//! revision. The head moves only by compare-and-swap, so two Golem nodes
//! writing the same app cannot both succeed against the same head, and no
//! node needs to hold a tenant's files to serve its session.
//!
//! Policy is not here. Scope binding, the byte cap, and which paths a session
//! may author are `Workspace`'s; a store records whatever it is handed.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::types::{AppId, TenantId, TreeRef};

pub mod conformance;
pub mod memory;
pub mod stored;

pub use memory::MemorySource;
pub use stored::Stored;

/// Which app, of which tenant.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct AppRef {
    /// The tenant that owns the app.
    pub tenant: TenantId,
    /// The app.
    pub app: AppId,
}

/// One revision of one app: 1 for the first write, counting up.
///
/// Zero is never issued, which is what lets a caller say "no revision yet"
/// with a plain `u64`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct RevisionId(u64);

impl RevisionId {
    /// Wrap a raw sequence number.
    #[must_use]
    pub const fn from_raw(n: u64) -> Self {
        Self(n)
    }

    /// The raw sequence number.
    #[must_use]
    pub const fn raw(self) -> u64 {
        self.0
    }
}

/// What one write left in the record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Revision {
    /// This revision.
    pub id: RevisionId,
    /// The head it was written against; `None` for an app's first.
    pub parent: Option<RevisionId>,
    /// The address of the whole tree at this revision. See [`tree_of`].
    pub tree: TreeRef,
    /// The paths this write named, sorted and deduplicated.
    pub changed: Vec<String>,
}

/// One path's change in a write.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Change {
    /// Create or replace a file.
    Put {
        /// The path.
        path: String,
        /// Its complete new contents.
        contents: String,
    },
    /// Remove a file. Removing an absent path is not an error.
    Delete {
        /// The path.
        path: String,
    },
}

impl Change {
    /// The path this change names.
    #[must_use]
    pub fn path(&self) -> &str {
        match self {
            Self::Put { path, .. } | Self::Delete { path } => path,
        }
    }
}

/// What the head must be for a write to land.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Expect {
    /// Whatever it is now.
    Any,
    /// Exactly this; `None` means the app has no revision yet.
    Head(Option<RevisionId>),
}

/// A store refusing or failing.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum StoreError {
    /// The head was not what the write expected. Nothing was written.
    #[error("the head moved: it is {head:?}")]
    Conflict {
        /// The head as it is.
        head: Option<RevisionId>,
    },
    /// This app has no such revision.
    #[error("no revision {0:?}")]
    NoSuchRevision(RevisionId),
    /// The backing service is not reachable.
    #[error("source store unavailable: {0}")]
    Unavailable(String),
    /// Anything else, with the backend's words.
    #[error("source store failed: {0}")]
    Failed(String),
}

/// The record of what a tenant has authored, by (tenant, app, path).
///
/// Synchronous, like every port in this crate. Callers on an async runtime
/// call it from a blocking thread.
pub trait SourceStore: Send + Sync {
    /// The newest revision, or `None` for an app never written.
    ///
    /// # Errors
    ///
    /// [`StoreError::Unavailable`] or [`StoreError::Failed`] from the backend.
    fn head(&self, app: &AppRef) -> Result<Option<Revision>, StoreError>;

    /// Every file at revision `at`.
    ///
    /// # Errors
    ///
    /// [`StoreError::NoSuchRevision`] when this app has no revision `at`.
    fn files(&self, app: &AppRef, at: RevisionId) -> Result<BTreeMap<String, String>, StoreError>;

    /// Apply `changes` to the head's files as one new revision.
    ///
    /// # Errors
    ///
    /// [`StoreError::Conflict`] when `expect` names a head that is not the
    /// head, having written nothing. [`StoreError::Failed`] when `changes` is
    /// empty: a revision that changes nothing is not a write.
    fn write(
        &self,
        app: &AppRef,
        expect: Expect,
        changes: &[Change],
    ) -> Result<Revision, StoreError>;

    /// Every revision of this app, oldest first.
    ///
    /// # Errors
    ///
    /// As [`SourceStore::head`].
    fn revisions(&self, app: &AppRef) -> Result<Vec<Revision>, StoreError>;

    /// Up to `limit` revisions older than `before`, newest first. `None`
    /// starts from the head.
    ///
    /// The default reverses [`SourceStore::revisions`]; a store that can seek
    /// overrides it.
    ///
    /// # Errors
    ///
    /// As [`SourceStore::head`].
    fn revisions_page(
        &self,
        app: &AppRef,
        before: Option<RevisionId>,
        limit: usize,
    ) -> Result<Vec<Revision>, StoreError> {
        Ok(self
            .revisions(app)?
            .into_iter()
            .rev()
            .filter(|r| before.is_none_or(|b| r.id < b))
            .take(limit)
            .collect())
    }

    /// Up to `limit` files at revision `at` whose path sorts after `after`,
    /// in byte order of path. `None` starts from the first path.
    ///
    /// # Errors
    ///
    /// As [`SourceStore::files`].
    fn files_page(
        &self,
        app: &AppRef,
        at: RevisionId,
        after: Option<&str>,
        limit: usize,
    ) -> Result<Vec<(String, String)>, StoreError> {
        Ok(self
            .files(app, at)?
            .into_iter()
            .filter(|(path, _)| after.is_none_or(|a| path.as_str() > a))
            .take(limit)
            .collect())
    }
}

/// The address of a tree: SHA-256 over its sorted, length-prefixed manifest.
///
/// By content, not by revision, so two revisions holding the same files have
/// the same address. That is what lets a restore be a new revision and still
/// compare equal to the build it restored.
#[must_use]
pub fn tree_of(files: &BTreeMap<String, String>) -> TreeRef {
    let mut hash = Sha256::new();
    for (path, contents) in files {
        hash.update((path.len() as u64).to_be_bytes());
        hash.update(path.as_bytes());
        hash.update((contents.len() as u64).to_be_bytes());
        hash.update(contents.as_bytes());
    }
    TreeRef::new(hex::encode(hash.finalize()))
}

/// Apply `changes` to `files` in order.
pub fn apply(files: &mut BTreeMap<String, String>, changes: &[Change]) {
    for change in changes {
        match change {
            Change::Put { path, contents } => {
                files.insert(path.clone(), contents.clone());
            }
            Change::Delete { path } => {
                files.remove(path);
            }
        }
    }
}

/// The paths `changes` name, sorted and deduplicated.
#[must_use]
pub fn changed_paths(changes: &[Change]) -> Vec<String> {
    let mut paths: Vec<String> = changes.iter().map(|c| c.path().to_string()).collect();
    paths.sort();
    paths.dedup();
    paths
}
