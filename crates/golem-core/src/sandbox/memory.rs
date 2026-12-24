//! An adapter that holds a tree and executes nothing.
//!
//! The mirror image of [`SessionProcess`](crate::sandbox::SessionProcess),
//! which executes and holds no tree. Together they cover the two halves of
//! the port separately, which is what makes it possible to test each half
//! without the other.
//!
//! This is the store the workspace pack's tests run against. It is an
//! ordinary adapter rather than a `#[cfg(test)]` fixture, because a fixture
//! that is not held to the port's contract is a fixture that drifts from it.

use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;

use sha2::{Digest, Sha256};

use crate::sandbox::{SandboxError, SandboxPort};
use crate::types::{
    glob_matches, Endpoint, Scheme, ScopeBinding, ServiceId, ServiceStatus, SessionKey, TreeRef,
    TrustedScope,
};

/// A tree per session, in process memory.
///
/// Interior mutability because [`SandboxPort::write`] takes `&self`: a port
/// whose implementations are shared behind `&dyn` cannot require `&mut`, and
/// every real adapter writes through a handle it does not own exclusively
/// either.
#[derive(Debug, Default)]
pub struct MemorySandbox {
    trees: Mutex<HashMap<SessionKey, BTreeMap<String, String>>>,
    services: Mutex<HashMap<(SessionKey, ServiceId), ServiceStatus>>,
    /// Every tree this box has addressed, by session and address.
    ///
    /// A real box keeps these because its revision system does; this one has
    /// to be told to. Without it `reconcile` could only ever fail, and the
    /// half of the port that says a tree is a projection would be untestable
    /// against the adapter every pack's tests run on.
    held: Mutex<HashMap<(SessionKey, String), BTreeMap<String, String>>>,
}

/// Construct an empty in-memory tree store. See [`MemorySandbox`].
pub fn memory_sandbox() -> MemorySandbox {
    MemorySandbox::default()
}

impl MemorySandbox {
    /// Put bytes in without a scope binding, for tests and seeded templates.
    ///
    /// The scaffold a session starts from is seeded outside `BindPatch`, so
    /// the door that seeds it must not require one. It takes a [`SessionKey`]
    /// rather than a [`ScopeBinding`] precisely so that it cannot be mistaken
    /// for the capability path.
    pub fn seed(&self, session: SessionKey, path: impl Into<String>, contents: impl Into<String>) {
        if let Ok(mut trees) = self.trees.lock() {
            trees
                .entry(session)
                .or_default()
                .insert(path.into(), contents.into());
        }
    }

    fn poisoned() -> SandboxError {
        SandboxError::Failed("in-memory tree lock poisoned".to_string())
    }
}

impl SandboxPort for MemorySandbox {
    /// Refuses. This adapter is a store, not an interpreter.
    fn run(
        &self,
        _session: SessionKey,
        _program: &str,
        _env: &BTreeMap<String, String>,
    ) -> Result<String, SandboxError> {
        Err(SandboxError::NoExec)
    }

    fn read(&self, at: &ScopeBinding) -> Result<String, SandboxError> {
        let trees = self.trees.lock().map_err(|_| Self::poisoned())?;
        trees
            .get(&at.scope.key())
            .and_then(|t| t.get(&at.bound_target))
            .cloned()
            .ok_or_else(|| SandboxError::Failed(format!("no such path: {}", at.bound_target)))
    }

    fn write(&self, at: &ScopeBinding, contents: &str) -> Result<(), SandboxError> {
        let mut trees = self.trees.lock().map_err(|_| Self::poisoned())?;
        trees
            .entry(at.scope.key())
            .or_default()
            .insert(at.bound_target.clone(), contents.to_string());
        Ok(())
    }

    fn list(&self, scope: &TrustedScope, glob: &str) -> Result<Vec<String>, SandboxError> {
        let trees = self.trees.lock().map_err(|_| Self::poisoned())?;
        let Some(tree) = trees.get(&scope.key()) else {
            return Ok(Vec::new());
        };
        Ok(tree
            .keys()
            .filter(|p| glob_matches(glob, p) && scope.allows_path(p))
            .cloned()
            .collect())
    }

    fn serve(
        &self,
        session: SessionKey,
        service: ServiceId,
        _env: &BTreeMap<String, String>,
    ) -> Result<ServiceStatus, SandboxError> {
        let mut services = self.services.lock().map_err(|_| Self::poisoned())?;
        let key = (session, service);
        let current = services.get(&key).cloned();
        if let Some(status @ (ServiceStatus::Ready { .. } | ServiceStatus::Starting)) = current {
            return Ok(status);
        }
        // Counted, not derived from the session id. Deriving one truncated a
        // `u128` into a `u16`, so two sessions a multiple of the modulus
        // apart shared an endpoint — in the one adapter whose whole job is
        // to make "two sessions are two services" checkable.
        let port = u16::try_from(services.len()).unwrap_or(0).saturating_add(9);
        let status = ServiceStatus::Ready {
            endpoint: Endpoint {
                scheme: Scheme::Http,
                host: "127.0.0.1".to_string(),
                port,
                path: None,
            },
        };
        services.insert(key, status.clone());
        Ok(status)
    }

    fn service_status(
        &self,
        session: SessionKey,
        service: ServiceId,
    ) -> Result<ServiceStatus, SandboxError> {
        let services = self.services.lock().map_err(|_| Self::poisoned())?;
        Ok(services
            .get(&(session, service))
            .cloned()
            .unwrap_or(ServiceStatus::Unknown))
    }

    fn stop(&self, session: SessionKey, service: ServiceId) -> Result<(), SandboxError> {
        let mut services = self.services.lock().map_err(|_| Self::poisoned())?;
        if services.contains_key(&(session, service)) {
            services.insert((session, service), ServiceStatus::Stopped);
        }
        Ok(())
    }

    fn snapshot(&self, session: SessionKey) -> Result<TreeRef, SandboxError> {
        // One lock at a time, here and in `reconcile`. These two used to take
        // `trees` and `held` in opposite orders, and this box is shared behind
        // an `Arc` — the session actor addresses a tree and reconciles one
        // from blocking tasks — so one caller of each could hold a lock apiece
        // and wait on the other forever.
        let tree = {
            let trees = self.trees.lock().map_err(|_| Self::poisoned())?;
            trees.get(&session).cloned().unwrap_or_default()
        };
        let mut hash = Sha256::new();
        for (path, contents) in &tree {
            hash.update((path.len() as u64).to_be_bytes());
            hash.update(path.as_bytes());
            hash.update((contents.len() as u64).to_be_bytes());
            hash.update(contents.as_bytes());
        }
        let address = TreeRef::new(hex::encode(hash.finalize()));
        // Addressing a tree is what makes it retrievable. Recorded here and
        // nowhere else, so an address a caller holds is one this box issued.
        let mut held = self.held.lock().map_err(|_| Self::poisoned())?;
        held.insert((session, address.as_str().to_string()), tree);
        Ok(address)
    }

    fn reconcile(&self, session: SessionKey, tree: &TreeRef) -> Result<(), SandboxError> {
        let contents = {
            let held = self.held.lock().map_err(|_| Self::poisoned())?;
            held.get(&(session, tree.as_str().to_string())).cloned()
        };
        let Some(contents) = contents else {
            return Err(SandboxError::Failed(format!(
                "this box does not hold {}",
                tree.as_str()
            )));
        };
        let mut trees = self.trees.lock().map_err(|_| Self::poisoned())?;
        trees.insert(session, contents);
        Ok(())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::types::{SessionId, SubjectId, TenantId};

    fn key(session: u128) -> SessionKey {
        SessionKey::new(
            TenantId::from_raw(1),
            SubjectId::from_raw(1),
            SessionId::from_raw(session),
        )
    }

    fn scope(globs: &[&str]) -> TrustedScope {
        TrustedScope::resolve(
            TenantId::from_raw(1),
            SubjectId::from_raw(1),
            SessionId::from_raw(9),
            globs.iter().map(|s| (*s).to_string()).collect(),
            4096,
        )
    }

    /// `snapshot` and `reconcile` used to take the two locks in opposite
    /// orders — `trees` then `held`, against `held` then `trees` — so a box
    /// shared behind an `Arc`, which is how the session actor holds one, could
    /// wedge both callers forever with a lock each. Neither holds two at once
    /// now, and this is the shape that used to prove it.
    #[test]
    fn addressing_and_reconciling_cannot_wedge_each_other() {
        let sb = std::sync::Arc::new(memory_sandbox());
        let session = key(11);
        sb.seed(session, "src/a.rs", "one");
        let address = sb.snapshot(session).unwrap();

        let (done, waiting) = std::sync::mpsc::channel();
        for job in 0..2 {
            let sb = std::sync::Arc::clone(&sb);
            let address = address.clone();
            let done = done.clone();
            std::thread::spawn(move || {
                for _ in 0..500 {
                    if job == 0 {
                        let _ = sb.snapshot(session);
                    } else {
                        let _ = sb.reconcile(session, &address);
                    }
                }
                let _ = done.send(job);
            });
        }
        drop(done);

        for _ in 0..2 {
            assert!(
                waiting
                    .recv_timeout(std::time::Duration::from_secs(10))
                    .is_ok(),
                "addressing and reconciling deadlocked against each other"
            );
        }
    }

    #[test]
    fn writes_are_readable_and_listable() {
        let sb = memory_sandbox();
        let sc = scope(&["src/**"]);
        let at = ScopeBinding::bind(sc.clone(), "src/a.rs").unwrap();

        sb.write(&at, "fn main() {}").unwrap();
        assert_eq!(sb.read(&at).unwrap(), "fn main() {}");
        assert_eq!(sb.list(&sc, "**").unwrap(), vec!["src/a.rs".to_string()]);
    }

    #[test]
    fn memory_reports_unknown_until_served() {
        let sb = memory_sandbox();
        assert_eq!(
            sb.service_status(key(1), ServiceId::DevServer).unwrap(),
            ServiceStatus::Unknown
        );
    }

    #[test]
    fn serve_is_idempotent_and_stop_is_local() {
        let sb = memory_sandbox();
        let a = key(1);
        let b = key(2);
        let first = sb.serve(a, ServiceId::DevServer, &BTreeMap::new()).unwrap();
        let again = sb.serve(a, ServiceId::DevServer, &BTreeMap::new()).unwrap();
        assert_eq!(first, again);
        assert!(matches!(first, ServiceStatus::Ready { .. }));
        let other = sb.serve(b, ServiceId::DevServer, &BTreeMap::new()).unwrap();
        assert_ne!(first, other);
        sb.stop(a, ServiceId::DevServer).unwrap();
        assert_eq!(
            sb.service_status(a, ServiceId::DevServer).unwrap(),
            ServiceStatus::Stopped
        );
        assert!(matches!(
            sb.service_status(b, ServiceId::DevServer).unwrap(),
            ServiceStatus::Ready { .. }
        ));
    }

    /// Two sessions are two services whatever their ids happen to be. The
    /// first version of this derived the port from the id and truncated it,
    /// so sessions a thousand apart were handed the same endpoint — and the
    /// test above, using ids 1 and 2, would never have said so.
    #[test]
    fn distant_session_ids_are_still_distinct_services() {
        let sb = memory_sandbox();
        let a = sb
            .serve(key(1), ServiceId::DevServer, &BTreeMap::new())
            .unwrap();
        let b = sb
            .serve(key(1_001), ServiceId::DevServer, &BTreeMap::new())
            .unwrap();
        assert_ne!(a, b);
    }

    #[test]
    fn snapshot_changes_when_the_tree_does() {
        let sb = memory_sandbox();
        let session = key(9);
        let before = sb.snapshot(session).unwrap();
        let at = ScopeBinding::bind(scope(&["src/**"]), "src/a.rs").unwrap();
        sb.write(&at, "hello").unwrap();
        let after = sb.snapshot(session).unwrap();
        assert_ne!(before, after);
        assert_eq!(after, sb.snapshot(session).unwrap());
    }

    /// The tree is a projection of an address, and a box that holds the
    /// address can be told to catch up to it.
    #[test]
    fn a_tree_can_be_put_back_to_an_address_it_held() {
        let sb = memory_sandbox();
        let session = key(9);
        let at = ScopeBinding::bind(scope(&["src/**"]), "src/a.rs").unwrap();

        sb.write(&at, "one").unwrap();
        let built = sb.snapshot(session).unwrap();
        sb.write(&at, "two").unwrap();
        assert_eq!(sb.read(&at).unwrap(), "two");

        sb.reconcile(session, &built).unwrap();
        assert_eq!(sb.read(&at).unwrap(), "one");
        assert_eq!(sb.snapshot(session).unwrap(), built);
    }

    /// An address this box never held is refused rather than approximated.
    /// A session whose directory was deleted has nothing to come back to,
    /// and saying so is the difference between a restored tree and an empty
    /// one that looks restored.
    #[test]
    fn an_address_this_box_never_held_is_refused() {
        let sb = memory_sandbox();
        let elsewhere = TreeRef::new("0000000000000000000000000000000000000000");
        assert!(sb.reconcile(key(9), &elsewhere).is_err());
    }

    /// A path the scope never admitted is not in the tree, so reading it is a
    /// miss rather than a refusal — the bind already refused, one layer up.
    #[test]
    fn reading_an_absent_path_fails_rather_than_inventing_one() {
        let sb = memory_sandbox();
        let at = ScopeBinding::bind(scope(&["src/**"]), "src/missing.rs").unwrap();
        assert!(matches!(sb.read(&at), Err(SandboxError::Failed(_))));
    }

    /// Two sessions are two trees. The port's lifetime rule is per session and
    /// an adapter that shared one map across them would break it invisibly.
    #[test]
    fn sessions_do_not_share_a_tree() {
        let sb = memory_sandbox();
        let one = TrustedScope::resolve(
            TenantId::from_raw(1),
            SubjectId::from_raw(1),
            SessionId::from_raw(1),
            vec!["src/**".to_string()],
            4096,
        );
        let two = TrustedScope::resolve(
            TenantId::from_raw(1),
            SubjectId::from_raw(1),
            SessionId::from_raw(2),
            vec!["src/**".to_string()],
            4096,
        );
        sb.write(&ScopeBinding::bind(one, "src/a.rs").unwrap(), "one")
            .unwrap();
        assert!(sb.list(&two, "**").unwrap().is_empty());
    }

    /// A session id is unique only within its subject, so two subjects with
    /// the same id are two sessions and two trees.
    #[test]
    fn the_same_session_id_under_another_subject_is_another_tree() {
        let sb = memory_sandbox();
        let scope_of = |subject: u128| {
            TrustedScope::resolve(
                TenantId::from_raw(1),
                SubjectId::from_raw(subject),
                SessionId::from_raw(1),
                vec!["src/**".to_string()],
                4096,
            )
        };
        sb.write(&ScopeBinding::bind(scope_of(1), "src/a.rs").unwrap(), "one")
            .unwrap();
        assert!(sb.list(&scope_of(2), "**").unwrap().is_empty());
    }

    /// It holds a tree and executes nothing — the mirror of SessionProcess.
    #[test]
    fn it_refuses_to_execute() {
        assert_eq!(
            memory_sandbox().run(key(1), "echo ok", &BTreeMap::new()),
            Err(SandboxError::NoExec)
        );
    }

    /// The store half of the port, held to one contract across adapters.
    #[test]
    fn it_meets_the_file_contract() {
        crate::sandbox::conformance::file_suite(&memory_sandbox());
    }

    /// `seed` is the fixture door: it bypasses no scope check because it takes
    /// a session directly, which is why it is not a port method.
    #[test]
    fn seed_puts_bytes_in_without_a_binding() {
        let sb = memory_sandbox();
        sb.seed(key(9), "README.md", "out of scope");
        assert_eq!(
            sb.list(&scope(&["**"]), "**").unwrap(),
            vec!["README.md".to_string()]
        );
    }
}
