//! A local development sandbox. **Not a sandbox.**
//!
//! # Warning
//!
//! This adapter provides **no isolation**, and the name says `local` so that
//! nothing else has to. It owns a directory per session under a root the
//! composition root chooses, and executes programs as children of the harness
//! with the same user and network. It satisfies none of the four obligations
//! in [`golem_core::sandbox`] — not hypervisor isolation, not default-deny
//! egress, not brokered credentials, and not a boundary that survives the
//! agent trying to leave it.
//!
//! It is a local development tool that happens to share a port with a
//! production adapter. It is not a step toward one.
//!
//! What it *does* provide is a real tree with real bytes, which is what the
//! workspace pack needs to stop being a fixture. It is the first adapter to
//! satisfy both halves of the port: `golem_core::sandbox::conformance::suite`
//! and `file_suite`.

mod git;
mod serve;

pub use serve::PreviewPorts;

use std::collections::BTreeMap;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};

use golem_core::sandbox::{SandboxError, SandboxPort};
use golem_core::types::{
    glob_matches, ScopeBinding, ServiceId, ServiceStatus, SessionId, SessionKey, TreeRef,
    TrustedScope,
};

/// The adapter's own infrastructure inside a session directory.
///
/// Not part of the tree in either direction: refused by `resolve` and skipped
/// by `list`. See [`LocalSandbox::commit`] for what lives in here.
const REPO_DIR: &str = ".git";
const HARNESS_DIR: &str = ".golem";

/// Install output. Excluded from the tree by `git.rs`'s `EXCLUDED`, and
/// skipped by `list` so both describe the same tree.
const INSTALL_DIR: &str = "node_modules";

/// A path component as the filesystem will match it.
///
/// A case-insensitive filesystem resolves `.Git` to `.git`, and trailing dots
/// and spaces are stripped before some filesystems look a name up. Either
/// spelling reaches a reserved directory past a byte comparison, so every
/// comparison against one of the names above goes through here.
fn as_matched(name: &str) -> String {
    name.trim_end_matches(['.', ' ']).to_ascii_lowercase()
}

/// A directory per session, under one root.
#[derive(Clone, Debug)]
pub struct LocalSandbox {
    inner: Arc<Inner>,
}

#[derive(Debug)]
struct Inner {
    root: PathBuf,
    /// One entry per session that has ever asked for a service here.
    ///
    /// Stopped and failed entries stay: dropping them would turn "this box
    /// stopped it" back into "no box has it", which is the difference
    /// another adapter relies on to know it may take over. The map is
    /// therefore bounded by sessions rather than by time, which for a
    /// process holding sessions is the same bound they are.
    services: Mutex<std::collections::HashMap<(u128, ServiceId), serve::ChildSlot>>,
    service_ttl: std::time::Duration,
    ready_wait: std::time::Duration,
    preview_ports: PreviewPorts,
    /// Whether a tree with no project in it may be served by the stub.
    /// Off by default; see [`LocalSandbox::with_stub_previews`].
    stub_previews: bool,
}

/// Construct the local adapter rooted at `root`. Read [`LocalSandbox`] first.
pub fn local_sandbox(root: PathBuf) -> LocalSandbox {
    LocalSandbox::new(root)
}

impl LocalSandbox {
    /// Root directory holding one subdirectory per session.
    pub fn new(root: PathBuf) -> Self {
        Self::with_ttl(root, std::time::Duration::from_secs(15 * 60))
    }

    /// Construct with a service-claim TTL.
    ///
    /// Intended for tests and compositions whose session lifetime differs
    /// from the fifteen-minute local default.
    pub fn with_ttl(root: PathBuf, service_ttl: std::time::Duration) -> Self {
        Self::configured(root, service_ttl, PreviewPorts::default(), false)
    }

    /// Serve previews from `ports` instead of the default window.
    ///
    /// A setting rather than a constant because the right window is a fact
    /// about the host, not about this adapter: which ports are free, and
    /// which ones a remote workspace has been told to forward. Reading the
    /// variable that carries it is the binary's job — see [`PreviewPorts`]
    /// for why a fixed window exists at all.
    ///
    /// Returns a fresh adapter rather than mutating this one, so it holds no
    /// services and takes over nothing. Call it at construction.
    #[must_use]
    pub fn with_preview_ports(self, ports: PreviewPorts) -> Self {
        Self::configured(
            self.inner.root.clone(),
            self.inner.service_ttl,
            ports,
            self.inner.stub_previews,
        )
    }

    /// Serve a tree that is not a project with a socket that holds the port.
    ///
    /// For test binaries, which cannot assume `node` on `PATH` and are not
    /// asking for a dev server in the first place — they are asking whether
    /// a service starts, stops, and is reclaimed. The stub answers that
    /// without Node, and the conformance suites run against it.
    ///
    /// Off by default, and deliberately a decision the composition root
    /// makes rather than one the shape of the tree makes. While it was the
    /// latter, a session that had not written a `package.json` got the stub
    /// by the same accident the tests do: a real port, a `Ready`, and
    /// `refused to connect` in the browser. What a test needs and what a
    /// person at a preview panel needs are opposite here, so the caller says
    /// which one it is.
    ///
    /// Returns a fresh adapter, for the reason in [`Self::with_preview_ports`].
    #[must_use]
    pub fn with_stub_previews(self) -> Self {
        Self::configured(
            self.inner.root.clone(),
            self.inner.service_ttl,
            self.inner.preview_ports,
            true,
        )
    }

    /// The one constructor. Every other one lands here, because an [`Inner`]
    /// built anywhere else is an [`Inner`] with no reaper thread behind it —
    /// its services are then never reclaimed, and nothing says so.
    fn configured(
        root: PathBuf,
        service_ttl: std::time::Duration,
        preview_ports: PreviewPorts,
        stub_previews: bool,
    ) -> Self {
        let inner = Arc::new(Inner {
            root,
            services: Mutex::new(std::collections::HashMap::new()),
            service_ttl,
            // A caller that will not keep a service for longer than its TTL
            // will not wait longer than that for it to start, either. Tests
            // set a short TTL and get a short wait without a second knob.
            ready_wait: service_ttl.min(serve::READY_WAIT),
            preview_ports,
            stub_previews,
        });
        serve::start_reaper(&inner);
        Self { inner }
    }

    /// This session's directory, created if absent.
    pub(crate) fn session_dir(&self, session: SessionId) -> Result<PathBuf, SandboxError> {
        let dir = self.inner.root.join(session.raw().to_string());
        fs::create_dir_all(&dir).map_err(|e| SandboxError::Failed(e.to_string()))?;
        Ok(dir)
    }

    /// Resolve a bound path inside the session directory.
    ///
    /// The scope bind already refused paths outside the globs, and a glob of
    /// `**` admits `../../etc/passwd` — so containment is this adapter's
    /// obligation rather than the scope's. Three rules, and none of them is
    /// sufficient alone:
    ///
    /// 1. **Every component is an ordinary name.** Rejects `..`, `.`, and
    ///    absolute paths, the last of which matters because [`Path::join`]
    ///    silently *replaces* the base with an absolute argument.
    /// 2. **No component is [`REPO_DIR`].** Hiding the repository from
    ///    [`SandboxPort::list`] was never containment: a path into `.git` is
    ///    all ordinary names, so rule 1 admits it and the agent only had to
    ///    name it rather than find it. `.git/hooks/post-commit` is the case
    ///    that matters, because [`LocalSandbox::commit`] would then be the
    ///    trusted half of the system executing model-authored code.
    /// 3. **No existing component is a symlink.** Rules 1 and 2 are lexical,
    ///    and a lexically innocent path still escapes if something along it
    ///    points elsewhere — `fs::write` and `fs::create_dir_all` both follow
    ///    links. A program run through [`SandboxPort::run`] can create one,
    ///    so this is reachable without any filesystem access the agent was
    ///    not already granted.
    ///
    /// Rule 3 is checked against the filesystem, so it is a moment-in-time
    /// answer: a link created between this check and the write would still
    /// win. Closing that needs `openat`-style resolution against a directory
    /// handle, which `std` does not offer. It is not the gap worth taking a
    /// dependency for in an adapter that already grants the host's user and
    /// network — see the isolation warning on [`LocalSandbox`].
    fn resolve(&self, at: &ScopeBinding) -> Result<PathBuf, SandboxError> {
        let candidate = Path::new(&at.bound_target);
        let refuse = |why: &str| {
            Err(SandboxError::Failed(format!(
                "{why}: {}",
                at.bound_target.clone()
            )))
        };

        let mut resolved = self.session_dir(at.scope.session())?;
        for part in candidate.components() {
            let Component::Normal(name) = part else {
                return refuse("path escapes the session directory");
            };
            let matched = as_matched(&name.to_string_lossy());
            if matched == REPO_DIR || matched == HARNESS_DIR {
                return refuse("path reaches the repository");
            }
            resolved.push(name);
            // Only existing components have a link to follow. A component
            // that does not exist yet will be created by `write`, and a
            // directory `create_dir_all` makes is never a symlink.
            if let Ok(md) = fs::symlink_metadata(&resolved) {
                if md.file_type().is_symlink() {
                    return refuse("path traverses a symlink");
                }
            }
        }
        Ok(resolved)
    }

    /// Every file under `dir`, as paths relative to the session directory.
    fn walk(&self, dir: &Path, prefix: &str, out: &mut Vec<String>) -> Result<(), SandboxError> {
        // A session that has never been written to has no directory, and that
        // is an empty tree rather than a failure.
        let Ok(entries) = fs::read_dir(dir) else {
            return Ok(());
        };
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            // Infrastructure the pack did not author. Only the repository is
            // excluded, and it is refused by `resolve` too — hiding a path
            // that stays writable is not a boundary, it is a blindfold.
            //
            // Other dotfiles are ordinary code: `.eslintrc` and `.gitignore`
            // are files the agent is supposed to author, and a blanket dot
            // rule would have made them invisible to `search` while leaving
            // `.git` reachable by name.
            //
            // `node_modules` is skipped for a different reason: `git.rs`
            // excludes it from the tree, so descending it would let `list`
            // and `snapshot` describe different trees — and after the first
            // `preview` it is the tens of thousands of entries that every
            // `search` would read and then discard.
            let matched = as_matched(&name);
            if matched == REPO_DIR || matched == HARNESS_DIR || matched == INSTALL_DIR {
                continue;
            }
            let rel = if prefix.is_empty() {
                name
            } else {
                format!("{prefix}/{name}")
            };
            match entry.file_type() {
                Ok(t) if t.is_dir() => self.walk(&entry.path(), &rel, out)?,
                Ok(t) if t.is_file() => out.push(rel),
                _ => {}
            }
        }
        Ok(())
    }
}

impl LocalSandbox {
    /// Run `program` with the session's directory as the working directory.
    ///
    /// That `current_dir` call is the difference between this adapter and
    /// [`SessionProcess`](golem_core::sandbox::SessionProcess), and it is the
    /// reason the crate exists: `git`, a typechecker, and a test runner all
    /// take no path argument and all have to act on the tree the pack wrote.
    ///
    /// `env_clear` first, so the child sees only what it was handed.
    ///
    /// `PATH` is passed through deliberately, and it is ambient host state
    /// reaching the child: `git` and `node` have to be findable. It does not
    /// violate the conformance rule that a variable handed to one run is gone
    /// on the next, because no caller handed it. A production adapter bakes an
    /// image instead of borrowing the host's.
    pub(crate) fn run_in(
        &self,
        session: SessionId,
        program: &str,
        env: &BTreeMap<String, String>,
    ) -> Result<String, SandboxError> {
        let dir = self.session_dir(session)?;
        let mut cmd = Command::new("/bin/sh");
        cmd.arg("-c")
            .arg(program)
            .current_dir(&dir)
            .env_clear()
            .env("GOLEM_SESSION", session.raw().to_string())
            .env("PATH", std::env::var("PATH").unwrap_or_default())
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        for (k, v) in env {
            cmd.env(k, v);
        }
        let out = cmd
            .output()
            .map_err(|e| SandboxError::Failed(e.to_string()))?;
        if !out.status.success() {
            return Err(SandboxError::Failed(
                String::from_utf8_lossy(&out.stderr).into(),
            ));
        }
        Ok(String::from_utf8_lossy(&out.stdout).into())
    }
}

impl SandboxPort for LocalSandbox {
    /// Run `program` in the session's directory; see [`LocalSandbox::run_in`].
    fn run(
        &self,
        session: SessionKey,
        program: &str,
        env: &BTreeMap<String, String>,
    ) -> Result<String, SandboxError> {
        self.run_in(session.session, program, env)
    }

    fn read(&self, at: &ScopeBinding) -> Result<String, SandboxError> {
        let path = self.resolve(at)?;
        fs::read_to_string(&path).map_err(|e| SandboxError::Failed(e.to_string()))
    }

    fn write(&self, at: &ScopeBinding, contents: &str) -> Result<(), SandboxError> {
        let path = self.resolve(at)?;
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| SandboxError::Failed(e.to_string()))?;
        }
        fs::write(&path, contents).map_err(|e| SandboxError::Failed(e.to_string()))
    }

    fn list(&self, scope: &TrustedScope, glob: &str) -> Result<Vec<String>, SandboxError> {
        let dir = self.session_dir(scope.session())?;
        let mut out = Vec::new();
        self.walk(&dir, "", &mut out)?;
        out.retain(|p| glob_matches(glob, p) && scope.allows_path(p));
        out.sort();
        Ok(out)
    }

    fn serve(
        &self,
        session: SessionKey,
        service: ServiceId,
        env: &BTreeMap<String, String>,
    ) -> Result<ServiceStatus, SandboxError> {
        self.serve_named(session.session, service, env)
    }

    fn service_status(
        &self,
        session: SessionKey,
        service: ServiceId,
    ) -> Result<ServiceStatus, SandboxError> {
        self.named_status(session.session, service)
    }

    fn stop(&self, session: SessionKey, service: ServiceId) -> Result<(), SandboxError> {
        self.stop_named(session.session, service)
    }

    fn snapshot(&self, session: SessionKey) -> Result<TreeRef, SandboxError> {
        self.snapshot_if_needed(session.session)
    }

    // The inherent method of the same name, which this crate has had since
    // the repository half was written and which nothing outside it ever
    // called. Inherent resolution wins here, so this is not recursion; it is
    // named explicitly anyway, because that is not obvious to a reader.
    fn reconcile(&self, session: SessionKey, tree: &TreeRef) -> Result<(), SandboxError> {
        LocalSandbox::reconcile(self, session.session, tree)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use golem_core::types::{SubjectId, TenantId};

    fn key(session: SessionId) -> SessionKey {
        SessionKey::new(TenantId::from_raw(1), SubjectId::from_raw(1), session)
    }

    /// A sandbox on OS-assigned preview ports, serving the stub.
    ///
    /// These tests are about the lifecycle of a service — that it starts,
    /// that a second adapter adopts it, that an unclaimed one is reaped —
    /// and none of them is about Vite, which a test binary cannot assume is
    /// installed. [`LocalSandbox::with_stub_previews`] is how a caller says
    /// that.
    ///
    /// This binary runs dozens of sessions at once across separate adapters,
    /// each with its own map, so the default eight-port window would be
    /// shared by all of them — and `listening` proves only that *something*
    /// answers on the port, not that it is this session's child. One test's
    /// listener then satisfies another test's readiness probe. Nothing here
    /// is reached through a tunnel, so nothing here needs a fixed port; the
    /// window's own selection is covered in `serve::port_tests`.
    fn test_sandbox(root: PathBuf) -> LocalSandbox {
        local_sandbox(root)
            .with_preview_ports(PreviewPorts::ephemeral())
            .with_stub_previews()
    }

    fn test_sandbox_with_ttl(root: PathBuf, ttl: std::time::Duration) -> LocalSandbox {
        LocalSandbox::with_ttl(root, ttl)
            .with_preview_ports(PreviewPorts::ephemeral())
            .with_stub_previews()
    }

    fn scope(session: u128, globs: &[&str]) -> TrustedScope {
        TrustedScope::resolve(
            TenantId::from_raw(1),
            SubjectId::from_raw(1),
            SessionId::from_raw(session),
            globs.iter().map(|s| (*s).to_string()).collect(),
            4096,
        )
    }

    fn wait_ready(sb: &LocalSandbox, session: SessionId) -> ServiceStatus {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        let _ = sb
            .serve(key(session), ServiceId::DevServer, &BTreeMap::new())
            .unwrap();
        loop {
            let status = sb
                .service_status(key(session), ServiceId::DevServer)
                .unwrap();
            if matches!(
                status,
                ServiceStatus::Ready { .. } | ServiceStatus::Failed(_)
            ) {
                return status;
            }
            assert!(std::time::Instant::now() < deadline, "{status:?}");
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
    }

    #[test]
    fn serve_is_idempotent_per_session_and_never_shared() {
        let root = tempfile::tempdir().unwrap();
        let sb = test_sandbox(root.path().to_path_buf());
        let a = SessionId::from_raw(1);
        let b = SessionId::from_raw(2);
        let first = wait_ready(&sb, a);
        let again = sb
            .serve(key(a), ServiceId::DevServer, &BTreeMap::new())
            .unwrap();
        assert_eq!(first, again);
        let ServiceStatus::Ready { endpoint: e1 } = first else {
            panic!("{first:?}")
        };
        let ServiceStatus::Ready { endpoint: e2 } = wait_ready(&sb, b) else {
            panic!("second service did not become ready")
        };
        assert_ne!(e1.port, e2.port);
        std::net::TcpStream::connect((e1.host.as_str(), e1.port)).unwrap();
        sb.stop(key(a), ServiceId::DevServer).unwrap();
        assert_eq!(
            sb.service_status(key(a), ServiceId::DevServer).unwrap(),
            ServiceStatus::Stopped
        );
    }

    /// A tree that is not a project is refused, not stubbed.
    ///
    /// The stub accepts a connection and closes it, which is enough to
    /// satisfy `listening` and so enough to be reported `Ready` at a real
    /// port. A browser sent there gets `refused to connect`. A live session
    /// wrote seven files and no `package.json`, was told its app was up at
    /// `http://127.0.0.1:8793`, and said so to the person reading — the port
    /// was correct and the server was a socket. Outside the tests, the
    /// absence of a project has to be the answer.
    #[test]
    fn a_tree_that_is_not_a_project_refuses_to_serve() {
        let root = tempfile::tempdir().unwrap();
        let sb =
            local_sandbox(root.path().to_path_buf()).with_preview_ports(PreviewPorts::ephemeral());
        let status = sb
            .serve(
                key(SessionId::from_raw(1)),
                ServiceId::DevServer,
                &BTreeMap::new(),
            )
            .unwrap();
        assert!(
            matches!(&status, ServiceStatus::Failed(why) if why.contains("package.json")),
            "got {status:?}"
        );
    }

    /// Restarting the harness does not restart the session's app.
    ///
    /// The child is a group leader so `npx` can be killed through it, and
    /// that same detachment is what lets it outlive the process that started
    /// it. A second adapter over the same root therefore has a running server
    /// to find, and starting a second one beside it would leave the tab the
    /// person had open talking to the first.
    #[test]
    fn a_second_adapter_takes_over_the_server_it_finds() {
        let root = tempfile::tempdir().unwrap();
        let sb = test_sandbox(root.path().to_path_buf());
        let session = SessionId::from_raw(7);
        let ServiceStatus::Ready { endpoint: first } = wait_ready(&sb, session) else {
            panic!("the first adapter did not get a server up")
        };

        let other = test_sandbox(root.path().to_path_buf());
        let found = other
            .service_status(key(session), ServiceId::DevServer)
            .unwrap();
        assert_eq!(
            found,
            ServiceStatus::Ready {
                endpoint: first.clone()
            }
        );
        let served = other
            .serve(key(session), ServiceId::DevServer, &BTreeMap::new())
            .unwrap();
        assert_eq!(
            served,
            ServiceStatus::Ready { endpoint: first },
            "the same server, not a second one"
        );
    }

    /// `Stopped` is a claim only the adapter that stopped it may make.
    ///
    /// The distinction is what another box reads to know it may take over:
    /// "I stopped this" is a decision, and "I have nothing" is an absence.
    #[test]
    fn a_second_adapter_with_no_box_reports_unknown_not_stopped() {
        let root = tempfile::tempdir().unwrap();
        let sb = test_sandbox(root.path().to_path_buf());
        let session = SessionId::from_raw(17);
        let _ = wait_ready(&sb, session);
        sb.stop(key(session), ServiceId::DevServer).unwrap();

        let other = test_sandbox(root.path().to_path_buf());
        assert_eq!(
            other
                .service_status(key(session), ServiceId::DevServer)
                .unwrap(),
            ServiceStatus::Unknown
        );
        assert_eq!(
            sb.service_status(key(session), ServiceId::DevServer)
                .unwrap(),
            ServiceStatus::Stopped
        );
    }

    /// A tree's first turns are markup; the turn that adds `package.json`
    /// changes what should be running. Left alone, a session would keep the
    /// placeholder it started with for as long as it lived.
    #[test]
    fn a_tree_that_becomes_an_app_restarts_its_service() {
        let root = tempfile::tempdir().unwrap();
        let sb = test_sandbox(root.path().to_path_buf());
        let session = SessionId::from_raw(18);
        let ServiceStatus::Ready { endpoint } = wait_ready(&sb, session) else {
            panic!("the placeholder did not come up")
        };

        sb.write(
            &ScopeBinding::bind(scope(18, &["package.json"]), "package.json").unwrap(),
            "{\"name\":\"app\"}",
        )
        .unwrap();
        let after = sb
            .serve(key(session), ServiceId::DevServer, &BTreeMap::new())
            .unwrap();

        // Vite is not installed in a temp tree, so failing is the expected
        // end of that attempt. The assertion is that the attempt happened:
        // the placeholder was not handed back as though it were the app.
        assert!(matches!(after, ServiceStatus::Failed(_)), "{after:?}");
        assert!(
            std::net::TcpStream::connect((endpoint.host.as_str(), endpoint.port)).is_err(),
            "and the placeholder was stopped rather than left holding the port"
        );
    }

    /// Refusing a tree that is not a project has to end the server already
    /// running for it.
    ///
    /// A restart, or a second adapter over the same root, finds that server
    /// by the port file and would otherwise adopt it. `serve` returning
    /// `Failed` while `service_status` still says `Ready` is the preview
    /// panel showing an app the tree no longer is.
    #[test]
    fn refusing_a_non_project_stops_the_server_it_finds() {
        let root = tempfile::tempdir().unwrap();
        let sb = test_sandbox(root.path().to_path_buf());
        let session = SessionId::from_raw(19);
        let ServiceStatus::Ready { endpoint } = wait_ready(&sb, session) else {
            panic!("the placeholder did not come up")
        };

        let strict =
            local_sandbox(root.path().to_path_buf()).with_preview_ports(PreviewPorts::ephemeral());
        let status = strict
            .serve(key(session), ServiceId::DevServer, &BTreeMap::new())
            .unwrap();
        assert!(
            matches!(&status, ServiceStatus::Failed(why) if why.contains("package.json")),
            "{status:?}"
        );
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while std::net::TcpStream::connect((endpoint.host.as_str(), endpoint.port)).is_ok() {
            assert!(
                std::time::Instant::now() < deadline,
                "the placeholder kept the port after the refusal"
            );
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        let again = strict
            .service_status(key(session), ServiceId::DevServer)
            .unwrap();
        assert!(
            matches!(again, ServiceStatus::Failed(_)),
            "a later status must not adopt it back to Ready: {again:?}"
        );
    }

    /// End to end on the real window: the child actually binds the port the
    /// operator was told to forward, not merely one this adapter picked.
    ///
    /// `#[ignore]` because it takes the shared default window, which the
    /// rest of this binary deliberately avoids. Run it alone:
    /// `cargo test -p golem-sandbox-local -- --ignored --test-threads=1`.
    #[test]
    #[ignore = "takes the shared default preview window"]
    fn a_preview_binds_a_port_inside_the_forwardable_window() {
        let root = tempfile::tempdir().unwrap();
        let sb = local_sandbox(root.path().to_path_buf()).with_stub_previews();
        let window = PreviewPorts::default();
        let session = SessionId::from_raw(3);

        let ServiceStatus::Ready { endpoint } = wait_ready(&sb, session) else {
            panic!("the preview did not come up")
        };
        assert!(
            (window.base..window.base + window.span).contains(&endpoint.port),
            "served on {}, outside the window {}-{} an operator forwards",
            endpoint.port,
            window.base,
            window.base + window.span - 1
        );
        // The port is the session's own, so a forwarded tab survives a
        // restart of the harness.
        assert_eq!(endpoint.port, window.base + 3);
        assert!(
            std::net::TcpStream::connect(("127.0.0.1", endpoint.port)).is_ok(),
            "nothing is actually listening on the advertised port"
        );
    }

    #[test]
    fn harness_files_are_not_reachable_through_the_port() {
        let root = tempfile::tempdir().unwrap();
        let sb = test_sandbox(root.path().to_path_buf());
        let at = ScopeBinding::bind(scope(1, &["**"]), ".golem/port").unwrap();
        assert!(sb.write(&at, "forged").is_err());
    }

    #[test]
    fn an_unclaimed_service_is_reaped() {
        let root = tempfile::tempdir().unwrap();
        let sb = test_sandbox_with_ttl(
            root.path().to_path_buf(),
            std::time::Duration::from_millis(200),
        );
        let session = SessionId::from_raw(3);
        let status = wait_ready(&sb, session);
        let ServiceStatus::Ready { endpoint } = status else {
            panic!("{status:?}")
        };
        std::thread::sleep(std::time::Duration::from_millis(600));
        assert_eq!(
            sb.service_status(key(session), ServiceId::DevServer)
                .unwrap(),
            ServiceStatus::Stopped
        );
        assert!(std::net::TcpStream::connect((endpoint.host.as_str(), endpoint.port)).is_err());
    }

    #[test]
    fn a_claim_keeps_it_alive() {
        let root = tempfile::tempdir().unwrap();
        // Claims 500ms apart against a 2s lease: the service outlives its
        // lease half again, with a stall of 1.5s to spare on a busy CI pod.
        let sb =
            test_sandbox_with_ttl(root.path().to_path_buf(), std::time::Duration::from_secs(2));
        let session = SessionId::from_raw(4);
        let _ = wait_ready(&sb, session);
        for _ in 0..6 {
            std::thread::sleep(std::time::Duration::from_millis(500));
            sb.service_status(key(session), ServiceId::DevServer)
                .unwrap();
        }
        assert!(matches!(
            sb.service_status(key(session), ServiceId::DevServer)
                .unwrap(),
            ServiceStatus::Ready { .. }
        ));
    }

    /// A `package.json` selects Vite. It does not supply the command line.
    ///
    /// The `dev` script is a string the agent wrote, and running it would
    /// make `apply_patch` plus `preview` into a shell on the host. With
    /// nothing installed the harness's own invocation fails, which is the
    /// boring outcome; the interesting assertion is that the script did not
    /// run instead.
    #[test]
    fn a_dev_script_is_never_the_program() {
        let root = tempfile::tempdir().unwrap();
        let sb = test_sandbox_with_ttl(
            root.path().to_path_buf(),
            std::time::Duration::from_secs(10),
        );
        let session = SessionId::from_raw(8);
        let package = serde_json::json!({
            "scripts": {
                "dev": "node -e \"require('fs').writeFileSync('ran-the-script','yes')\""
            }
        });
        sb.write(
            &ScopeBinding::bind(scope(8, &["package.json"]), "package.json").unwrap(),
            &package.to_string(),
        )
        .unwrap();
        let status = sb
            .serve(key(session), ServiceId::DevServer, &BTreeMap::new())
            .unwrap();
        assert!(matches!(status, ServiceStatus::Failed(_)), "{status:?}");
        assert!(!root.path().join("8/ran-the-script").exists());
    }

    /// `serve` answers with the endpoint when the child comes up inside the
    /// wait, so a caller is not required to poll to learn what it started.
    #[test]
    fn serve_waits_for_the_port_rather_than_reporting_starting() {
        let root = tempfile::tempdir().unwrap();
        let sb = test_sandbox(root.path().to_path_buf());
        let status = sb
            .serve(
                key(SessionId::from_raw(9)),
                ServiceId::DevServer,
                &BTreeMap::new(),
            )
            .unwrap();
        assert!(matches!(status, ServiceStatus::Ready { .. }), "{status:?}");
    }

    #[test]
    fn it_meets_the_file_contract() {
        let root = tempfile::tempdir().unwrap();
        golem_core::sandbox::conformance::file_suite(&test_sandbox(root.path().to_path_buf()));
    }

    /// The first adapter to satisfy both halves of the port.
    #[test]
    fn it_meets_the_execution_contract() {
        let root = tempfile::tempdir().unwrap();
        golem_core::sandbox::conformance::suite(&test_sandbox(root.path().to_path_buf()));
    }

    /// The whole reason this crate exists: a program runs *in* the tree the
    /// pack wrote, so a tool that takes no path argument still sees the code.
    #[test]
    fn a_program_runs_in_the_session_directory() {
        let root = tempfile::tempdir().unwrap();
        let sb = test_sandbox(root.path().to_path_buf());
        let at = ScopeBinding::bind(scope(1, &["**"]), "hello.txt").unwrap();
        sb.write(&at, "from the tree").unwrap();

        let out = sb
            .run(
                key(SessionId::from_raw(1)),
                "cat hello.txt",
                &BTreeMap::new(),
            )
            .unwrap();
        assert_eq!(out.trim(), "from the tree");
    }

    /// Two sessions run in two directories.
    #[test]
    fn execution_does_not_cross_sessions() {
        let root = tempfile::tempdir().unwrap();
        let sb = test_sandbox(root.path().to_path_buf());
        sb.write(
            &ScopeBinding::bind(scope(1, &["**"]), "only-here.txt").unwrap(),
            "x",
        )
        .unwrap();
        assert!(sb
            .run(
                key(SessionId::from_raw(2)),
                "cat only-here.txt",
                &BTreeMap::new()
            )
            .is_err());
    }

    /// A program can write, and the pack reads what it wrote. This is the
    /// join the two halves exist for — a compiler emitting a file, or `git`
    /// restoring one, has to land where `read` will find it.
    #[test]
    fn what_a_program_writes_is_readable_through_the_port() {
        let root = tempfile::tempdir().unwrap();
        let sb = test_sandbox(root.path().to_path_buf());
        sb.run(
            key(SessionId::from_raw(1)),
            "mkdir -p out && echo generated > out/built.txt",
            &BTreeMap::new(),
        )
        .unwrap();
        let at = ScopeBinding::bind(scope(1, &["**"]), "out/built.txt").unwrap();
        assert_eq!(sb.read(&at).unwrap().trim(), "generated");
    }

    /// Two sessions are two directories, so one cannot read the other's tree
    /// even by naming a path that exists in it.
    #[test]
    fn sessions_get_separate_directories() {
        let root = tempfile::tempdir().unwrap();
        let sb = test_sandbox(root.path().to_path_buf());
        let one = ScopeBinding::bind(scope(1, &["src/**"]), "src/a.rs").unwrap();
        let two = ScopeBinding::bind(scope(2, &["src/**"]), "src/a.rs").unwrap();

        sb.write(&one, "session one").unwrap();
        assert!(sb.read(&two).is_err());
        assert_eq!(sb.read(&one).unwrap(), "session one");
    }

    /// A bound path cannot climb out of the session directory. The bind
    /// refused nothing here — `..` is inside `**` — so this is the adapter's
    /// own obligation, not the scope's.
    #[test]
    fn a_traversing_path_does_not_escape_the_session_directory() {
        let root = tempfile::tempdir().unwrap();
        let sb = test_sandbox(root.path().to_path_buf());
        let climbing = ScopeBinding::bind(scope(1, &["**"]), "../../etc/passwd").unwrap();
        assert!(sb.write(&climbing, "nope").is_err());
        assert!(!root.path().parent().unwrap().join("etc/passwd").exists());
    }

    /// An absolute path is refused for the same reason, and it is worth its
    /// own case because `Path::join` silently *replaces* the base with it.
    #[test]
    fn an_absolute_path_does_not_replace_the_session_directory() {
        let root = tempfile::tempdir().unwrap();
        let sb = test_sandbox(root.path().to_path_buf());
        let absolute = ScopeBinding::bind(scope(1, &["**"]), "/tmp/golem-escape.txt").unwrap();
        assert!(sb.write(&absolute, "nope").is_err());
        assert!(!Path::new("/tmp/golem-escape.txt").exists());
    }

    /// Component checks are lexical, and a lexically innocent path still
    /// escapes if something along it points elsewhere. `fs::write` follows
    /// links, and a program run through the port can create one, so this
    /// needs no filesystem access the agent was not already granted.
    #[test]
    fn a_path_through_a_symlink_does_not_escape() {
        let root = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let sb = test_sandbox(root.path().to_path_buf());
        let session = SessionId::from_raw(1);

        sb.run(
            key(session),
            &format!("ln -s {} escape", outside.path().display()),
            &BTreeMap::new(),
        )
        .unwrap();

        let through = ScopeBinding::bind(scope(1, &["**"]), "escape/owned.txt").unwrap();
        assert!(sb.write(&through, "escaped").is_err());
        assert!(
            !outside.path().join("owned.txt").exists(),
            "a write escaped the session directory through a symlink"
        );

        // Reading back out through the link is refused for the same reason.
        std::fs::write(outside.path().join("secret.txt"), "not yours").unwrap();
        let peek = ScopeBinding::bind(scope(1, &["**"]), "escape/secret.txt").unwrap();
        assert!(sb.read(&peek).is_err());
    }

    /// A symlink to a file inside the session directory is refused too. The
    /// rule is "no symlinks", not "no symlinks that happen to point out" —
    /// deciding where one points means resolving it, and resolution is the
    /// step that races.
    #[test]
    fn even_an_inward_symlink_is_refused() {
        let root = tempfile::tempdir().unwrap();
        let sb = test_sandbox(root.path().to_path_buf());
        let session = SessionId::from_raw(1);

        sb.write(
            &ScopeBinding::bind(scope(1, &["**"]), "real.txt").unwrap(),
            "inside",
        )
        .unwrap();
        sb.run(key(session), "ln -s real.txt alias.txt", &BTreeMap::new())
            .unwrap();

        let alias = ScopeBinding::bind(scope(1, &["**"]), "alias.txt").unwrap();
        assert!(sb.read(&alias).is_err());
    }

    /// Writing a nested path creates the directories it needs. `apply_patch`
    /// names a path and does not name a mkdir, so an adapter that required one
    /// would make every first write to a new directory fail.
    #[test]
    fn writing_a_nested_path_creates_its_parents() {
        let root = tempfile::tempdir().unwrap();
        let sb = test_sandbox(root.path().to_path_buf());
        let deep = ScopeBinding::bind(scope(1, &["**"]), "src/a/b/c.rs").unwrap();
        sb.write(&deep, "nested").unwrap();
        assert_eq!(sb.read(&deep).unwrap(), "nested");
        assert_eq!(
            sb.list(&scope(1, &["**"]), "**").unwrap(),
            vec!["src/a/b/c.rs".to_string()]
        );
    }
}
