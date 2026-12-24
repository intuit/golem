//! A sandbox whose tree is a source store's record.
//!
//! Reads, writes, `snapshot`, and `reconcile` go to the [`SourceStore`];
//! running programs and serving go to a cache sandbox `C`, which receives
//! every write and the head's whole tree before it serves. The store is the
//! truth and the cache is rebuildable from it, so any node can serve any
//! session.
//!
//! The cache can lag on one thing: [`SandboxPort`] has no delete, so a
//! `reconcile` that drops a path leaves that file in the cache until the
//! cache is cleared. The store, and so every read, is right.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};

use crate::sandbox::{SandboxError, SandboxPort, Written};
use crate::source::{
    tree_of, AppRef, Change, Expect, Revision, RevisionId, SourceStore, StoreError,
};
use crate::types::{
    glob_matches, AppId, ScopeBinding, ServiceId, ServiceStatus, SessionKey, TreeRef, TrustedScope,
};

/// A [`SandboxPort`] over a [`SourceStore`], with `C` for execution.
#[derive(Clone)]
pub struct Stored<C> {
    store: Arc<dyn SourceStore>,
    cache: C,
    open: Arc<Mutex<HashMap<SessionKey, AppRef>>>,
}

fn store_fail(e: StoreError) -> SandboxError {
    match e {
        StoreError::Conflict { head } => SandboxError::Conflict {
            head: head.map_or(0, RevisionId::raw),
        },
        StoreError::Unavailable(why) => SandboxError::Unavailable(why),
        other => SandboxError::Failed(other.to_string()),
    }
}

impl<C: SandboxPort> Stored<C> {
    /// Record into `store`; execute and serve in `cache`.
    pub fn new(store: Arc<dyn SourceStore>, cache: C) -> Self {
        Self {
            store,
            cache,
            open: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    /// Say which app `key`'s session authors. Every port method for an
    /// unopened session is [`SandboxError::NoWorkspace`].
    ///
    /// Held under the whole key: a [`SessionId`](crate::types::SessionId) is
    /// unique only within its subject, so two subjects may open the same id
    /// on different apps.
    ///
    /// Cheap and infallible, so a session factory on an async runtime may
    /// call it: nothing is read until the session acts.
    pub fn open(&self, key: SessionKey, app: AppId) {
        if let Ok(mut open) = self.open.lock() {
            open.insert(
                key,
                AppRef {
                    tenant: key.tenant,
                    app,
                },
            );
        }
    }

    /// The app `session` was opened on.
    #[must_use]
    pub fn app(&self, session: SessionKey) -> Option<AppRef> {
        self.opened(session).ok()
    }

    /// Every file at the head, for a caller that pushes a whole app.
    ///
    /// # Errors
    ///
    /// [`SandboxError::NoWorkspace`] for an unopened session, or the store's
    /// failure.
    pub fn files(&self, session: SessionKey) -> Result<BTreeMap<String, String>, SandboxError> {
        let app = self.opened(session)?;
        Ok(self.head_files(&app)?.1)
    }

    /// [`Stored::files`], with the revision they are at (0 for an app with
    /// none), read together so a caller can say which revision it pushed.
    ///
    /// # Errors
    ///
    /// As [`Stored::files`].
    pub fn files_at_head(
        &self,
        session: SessionKey,
    ) -> Result<(u64, BTreeMap<String, String>), SandboxError> {
        let app = self.opened(session)?;
        let (head, files) = self.head_files(&app)?;
        Ok((head.map_or(0, |r| r.id.raw()), files))
    }

    /// The cache sandbox.
    pub fn cache(&self) -> &C {
        &self.cache
    }

    fn opened(&self, session: SessionKey) -> Result<AppRef, SandboxError> {
        self.open
            .lock()
            .map_err(|_| SandboxError::Failed("source sessions lock poisoned".to_string()))?
            .get(&session)
            .cloned()
            .ok_or(SandboxError::NoWorkspace)
    }

    fn head_files(
        &self,
        app: &AppRef,
    ) -> Result<(Option<Revision>, BTreeMap<String, String>), SandboxError> {
        let head = self.store.head(app).map_err(store_fail)?;
        let files = match &head {
            Some(r) => self.store.files(app, r.id).map_err(store_fail)?,
            None => BTreeMap::new(),
        };
        Ok((head, files))
    }

    /// Put the head's whole tree in the cache.
    ///
    /// A cache that answers [`SandboxError::NoExec`] holds no files, so there
    /// is nothing to mirror: `Stored<NoExec>` is the store alone.
    fn mirror(&self, session: SessionKey) -> Result<(), SandboxError> {
        let app = self.opened(session)?;
        let (_, files) = self.head_files(&app)?;
        // The cache is below policy: `Workspace` already bound every path the
        // store holds, so the mirror writes under an all-paths scope.
        let scope = TrustedScope::resolve(
            session.tenant,
            session.subject,
            session.session,
            vec!["**".to_string()],
            u64::MAX,
        );
        for (path, contents) in files {
            let at = ScopeBinding::bind(scope.clone(), &path)
                .map_err(|_| SandboxError::Failed(format!("{path} cannot be mirrored")))?;
            match self.cache.write(&at, &contents) {
                Ok(()) => {}
                Err(SandboxError::NoExec) => return Ok(()),
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }
}

impl<C: SandboxPort> SandboxPort for Stored<C> {
    fn run(
        &self,
        session: SessionKey,
        program: &str,
        env: &BTreeMap<String, String>,
    ) -> Result<String, SandboxError> {
        self.cache.run(session, program, env)
    }

    fn read(&self, at: &ScopeBinding) -> Result<String, SandboxError> {
        let app = self.opened(at.scope.key())?;
        self.head_files(&app)?
            .1
            .remove(&at.bound_target)
            .ok_or_else(|| SandboxError::Failed(format!("no such path: {}", at.bound_target)))
    }

    fn write(&self, at: &ScopeBinding, contents: &str) -> Result<(), SandboxError> {
        self.write_at(at, contents, None).map(|_| ())
    }

    fn list(&self, scope: &TrustedScope, glob: &str) -> Result<Vec<String>, SandboxError> {
        let app = self.opened(scope.key())?;
        Ok(self
            .head_files(&app)?
            .1
            .into_keys()
            .filter(|p| glob_matches(glob, p) && scope.allows_path(p))
            .collect())
    }

    fn serve(
        &self,
        session: SessionKey,
        service: ServiceId,
        env: &BTreeMap<String, String>,
    ) -> Result<ServiceStatus, SandboxError> {
        self.mirror(session)?;
        self.cache.serve(session, service, env)
    }

    fn service_status(
        &self,
        session: SessionKey,
        service: ServiceId,
    ) -> Result<ServiceStatus, SandboxError> {
        self.cache.service_status(session, service)
    }

    fn stop(&self, session: SessionKey, service: ServiceId) -> Result<(), SandboxError> {
        self.cache.stop(session, service)
    }

    fn snapshot(&self, session: SessionKey) -> Result<TreeRef, SandboxError> {
        let app = self.opened(session)?;
        Ok(match self.store.head(&app).map_err(store_fail)? {
            Some(head) => head.tree,
            None => tree_of(&BTreeMap::new()),
        })
    }

    fn reconcile(&self, session: SessionKey, tree: &TreeRef) -> Result<(), SandboxError> {
        let app = self.opened(session)?;
        let (head, have) = self.head_files(&app)?;
        if &tree_of(&have) != tree {
            let wanted = if *tree == tree_of(&BTreeMap::new()) {
                BTreeMap::new()
            } else {
                let held = self
                    .store
                    .revisions(&app)
                    .map_err(store_fail)?
                    .into_iter()
                    .rev()
                    .find(|r| &r.tree == tree)
                    .ok_or_else(|| {
                        SandboxError::Failed(format!(
                            "the source store does not hold {}",
                            tree.as_str()
                        ))
                    })?;
                self.store.files(&app, held.id).map_err(store_fail)?
            };
            let mut changes: Vec<Change> = wanted
                .iter()
                .filter(|(p, c)| have.get(*p) != Some(*c))
                .map(|(p, c)| Change::Put {
                    path: p.clone(),
                    contents: c.clone(),
                })
                .collect();
            changes.extend(
                have.keys()
                    .filter(|p| !wanted.contains_key(*p))
                    .map(|p| Change::Delete { path: p.clone() }),
            );
            self.store
                .write(&app, Expect::Head(head.map(|r| r.id)), &changes)
                .map_err(store_fail)?;
        }
        self.mirror(session)
    }

    fn revision(&self, session: SessionKey) -> Result<Option<u64>, SandboxError> {
        let app = self.opened(session)?;
        Ok(Some(
            self.store
                .head(&app)
                .map_err(store_fail)?
                .map_or(0, |r| r.id.raw()),
        ))
    }

    fn write_at(
        &self,
        at: &ScopeBinding,
        contents: &str,
        base: Option<u64>,
    ) -> Result<Written, SandboxError> {
        let app = self.opened(at.scope.key())?;
        let expect = match base {
            None => Expect::Any,
            Some(0) => Expect::Head(None),
            Some(n) => Expect::Head(Some(RevisionId::from_raw(n))),
        };
        let revision = self
            .store
            .write(
                &app,
                expect,
                &[Change::Put {
                    path: at.bound_target.clone(),
                    contents: contents.to_string(),
                }],
            )
            .map_err(store_fail)?;
        // The record has the write. A cache that refuses it costs this one
        // file's preview until the next mirror, not the write.
        let _ = self.cache.write(at, contents);
        Ok(Written::at(revision.id.raw()))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::sandbox::{memory_sandbox, MemorySandbox};
    use crate::source::MemorySource;
    use crate::types::{SessionId, SubjectId, TenantId};

    fn key(session: u128) -> SessionKey {
        SessionKey {
            tenant: TenantId::from_raw(1),
            subject: SubjectId::from_raw(1),
            session: SessionId::from_raw(session),
        }
    }

    fn scope(session: u128) -> TrustedScope {
        TrustedScope::resolve(
            TenantId::from_raw(1),
            SubjectId::from_raw(1),
            SessionId::from_raw(session),
            vec!["**".to_string()],
            4096,
        )
    }

    fn at(session: u128, path: &str) -> ScopeBinding {
        ScopeBinding::bind(scope(session), path).unwrap()
    }

    fn opened(store: &Arc<MemorySource>, session: u128) -> Stored<MemorySandbox> {
        let s = Stored::new(Arc::clone(store) as Arc<dyn SourceStore>, memory_sandbox());
        s.open(key(session), AppId::parse("shop").unwrap());
        s
    }

    #[test]
    fn an_unopened_session_has_no_workspace() {
        let s = Stored::new(Arc::new(MemorySource::default()), memory_sandbox());
        assert_eq!(s.snapshot(key(1)), Err(SandboxError::NoWorkspace));
        assert_eq!(s.write(&at(1, "a"), "x"), Err(SandboxError::NoWorkspace));
    }

    /// A session id is unique only within its subject. Two subjects that
    /// share one — a client may derive it from the app alone — are two sessions,
    /// and one must never read or write the other's app.
    #[test]
    fn the_same_session_id_under_another_subject_is_another_session() {
        let store = Arc::new(MemorySource::default());
        let s = Stored::new(Arc::clone(&store) as Arc<dyn SourceStore>, memory_sandbox());
        let theirs = SessionKey {
            subject: SubjectId::from_raw(2),
            ..key(1)
        };
        s.open(key(1), AppId::parse("shop").unwrap());
        assert_eq!(s.app(theirs), None);
        assert_eq!(s.snapshot(theirs), Err(SandboxError::NoWorkspace));

        s.open(theirs, AppId::parse("other").unwrap());
        let their_scope = TrustedScope::resolve(
            TenantId::from_raw(1),
            SubjectId::from_raw(2),
            SessionId::from_raw(1),
            vec!["**".to_string()],
            4096,
        );
        s.write(&ScopeBinding::bind(their_scope, "a").unwrap(), "theirs")
            .unwrap();
        assert!(s.list(&scope(1), "**").unwrap().is_empty());
        assert_eq!(s.app(key(1)).unwrap().app, AppId::parse("shop").unwrap());
        assert_eq!(s.app(theirs).unwrap().app, AppId::parse("other").unwrap());
    }

    #[test]
    fn writes_are_store_revisions_and_reads_come_from_the_store() {
        let store = Arc::new(MemorySource::default());
        let s = opened(&store, 1);
        assert_eq!(s.revision(key(1)), Ok(Some(0)));
        assert_eq!(
            s.write_at(&at(1, "src/a.tsx"), "one", Some(0)),
            Ok(Written::at(1))
        );
        assert_eq!(
            s.write_at(&at(1, "src/b.tsx"), "two", None),
            Ok(Written::at(2))
        );
        assert_eq!(s.read(&at(1, "src/a.tsx")).unwrap(), "one");
        assert_eq!(
            s.list(&scope(1), "src/**").unwrap(),
            vec!["src/a.tsx", "src/b.tsx"]
        );
        assert!(matches!(
            s.read(&at(1, "src/zzz.tsx")),
            Err(SandboxError::Failed(_))
        ));
        // The cache got every write, for whatever serves it.
        assert_eq!(s.cache().read(&at(1, "src/a.tsx")).unwrap(), "one");
        // The record is the store's, not this adapter's.
        let app = s.app(key(1)).unwrap();
        assert_eq!(store.head(&app).unwrap().unwrap().id.raw(), 2);
    }

    #[test]
    fn files_at_head_carry_the_revision_they_were_read_at() {
        let store = Arc::new(MemorySource::default());
        let s = opened(&store, 1);
        assert_eq!(s.files_at_head(key(1)), Ok((0, BTreeMap::new())));
        s.write_at(&at(1, "a"), "one", Some(0)).unwrap();
        s.write_at(&at(1, "a"), "two", Some(1)).unwrap();
        assert_eq!(
            s.files_at_head(key(1)),
            Ok((2, BTreeMap::from([("a".to_string(), "two".to_string())])))
        );
        assert_eq!(s.files_at_head(key(2)), Err(SandboxError::NoWorkspace));
    }

    #[test]
    fn a_second_node_with_a_stale_base_conflicts() {
        let store = Arc::new(MemorySource::default());
        let one = opened(&store, 1);
        let two = opened(&store, 1);
        one.write_at(&at(1, "a"), "first", Some(0)).unwrap();
        assert_eq!(
            two.write_at(&at(1, "a"), "second", Some(0)),
            Err(SandboxError::Conflict { head: 1 })
        );
        assert_eq!(two.read(&at(1, "a")).unwrap(), "first");
    }

    #[test]
    fn snapshot_is_the_store_tree_and_reconcile_appends_a_revision() {
        let store = Arc::new(MemorySource::default());
        let s = opened(&store, 1);
        let empty = s.snapshot(key(1)).unwrap();
        s.write(&at(1, "a"), "one").unwrap();
        let built = s.snapshot(key(1)).unwrap();
        assert_ne!(built, empty);
        s.write(&at(1, "a"), "two").unwrap();
        s.write(&at(1, "b"), "extra").unwrap();
        assert_ne!(s.snapshot(key(1)).unwrap(), built);

        s.reconcile(key(1), &built).unwrap();
        // Same content, same address: `restore_tree`'s equality check holds
        // after a restore, so a resumed session does not restore again.
        assert_eq!(s.snapshot(key(1)).unwrap(), built);
        assert_eq!(s.read(&at(1, "a")).unwrap(), "one");
        assert!(
            s.read(&at(1, "b")).is_err(),
            "a path the build lacked is gone"
        );
        // Append-only: the restore is revision 4, and revision 3 still holds
        // the work it replaced.
        let app = s.app(key(1)).unwrap();
        assert_eq!(store.revisions(&app).unwrap().len(), 4);
        // Reconciling to where it already is writes nothing.
        s.reconcile(key(1), &built).unwrap();
        assert_eq!(store.revisions(&app).unwrap().len(), 4);
        // Back to empty is a tree too.
        s.reconcile(key(1), &empty).unwrap();
        assert!(s.list(&scope(1), "**").unwrap().is_empty());
    }

    #[test]
    fn reconcile_to_an_address_the_store_never_held_fails() {
        let s = opened(&Arc::new(MemorySource::default()), 1);
        assert!(matches!(
            s.reconcile(key(1), &TreeRef::new("deadbeef")),
            Err(SandboxError::Failed(_))
        ));
    }

    #[test]
    fn serve_mirrors_the_head_into_the_cache_first() {
        let store = Arc::new(MemorySource::default());
        opened(&store, 1)
            .write(&at(1, "a"), "from another node")
            .unwrap();
        // A fresh node: its cache has never seen the write.
        let fresh = opened(&store, 1);
        assert!(fresh.cache().read(&at(1, "a")).is_err());
        fresh
            .serve(key(1), ServiceId::DevServer, &BTreeMap::new())
            .unwrap();
        assert_eq!(
            fresh.cache().read(&at(1, "a")).unwrap(),
            "from another node"
        );
    }

    /// Phase 5 runs the store with no local cache at all. Every write,
    /// reconcile and mirror must work against the store alone.
    #[test]
    fn a_cache_that_holds_no_files_is_nothing_to_mirror() {
        use crate::sandbox::no_exec;

        let store = Arc::new(MemorySource::default());
        let s = Stored::new(Arc::clone(&store) as Arc<dyn SourceStore>, no_exec());
        s.open(key(1), AppId::parse("shop").unwrap());
        assert_eq!(
            s.write_at(&at(1, "page.yaml"), "shell: []", Some(0)),
            Ok(Written::at(1))
        );
        let built = s.snapshot(key(1)).unwrap();
        s.write(&at(1, "page.yaml"), "routes: {}").unwrap();
        assert_eq!(s.reconcile(key(1), &built), Ok(()));
        assert_eq!(s.read(&at(1, "page.yaml")).unwrap(), "shell: []");
        // `serve` still reaches the cache, which refuses: the mirror did not
        // stand in the way, and phase 5's adapter overrides `serve`.
        assert_eq!(
            s.serve(key(1), ServiceId::DevServer, &BTreeMap::new()),
            Err(SandboxError::NoExec)
        );
    }
}
