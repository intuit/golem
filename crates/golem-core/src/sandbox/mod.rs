//! Execution isolation for capabilities that run code.
//!
//! Most capabilities are structured RPC: nothing executes in the harness, so
//! there is nothing to sandbox and this crate is not linked. A few must run
//! code — building a customer's app, running its tests, driving a browser
//! against it. Those need a [`SandboxPort`].
//!
//! `SandboxPort` is a port with adapters, the same shape as `JournalPort` and
//! `ModelPort`. It is **not** a capability. A capability decides *that* code
//! should run; the sandbox decides *where* it runs and what it can reach.
//!
//! # Choosing an adapter
//!
//! | Adapter | Use when | Isolation |
//! |---|---|---|
//! | [`NoExec`] | Your agent never executes code. **The default.** | Refuses every call |
//! | [`SessionProcess`] | Local development only. See its warning. | **None** |
//! | [`MicroVm`] | Production. Not yet available. | Hypervisor, per session |
//!
//! If you are unsure, you want [`NoExec`]. It refuses rather than degrading,
//! so an agent that unexpectedly tries to execute fails loudly instead of
//! silently running code on the host.
//!
//! # Wiring one up
//!
//! The sandbox is supplied to the composition root alongside the other ports:
//!
//! ```
//! use golem_core::sandbox::{no_exec, SandboxError, SandboxPort};
//! use golem_core::types::{SessionId, SessionKey, SubjectId, TenantId};
//! use std::collections::BTreeMap;
//!
//! let session = SessionKey::new(
//!     TenantId::from_raw(1),
//!     SubjectId::from_raw(1),
//!     SessionId::from_raw(1),
//! );
//! let sandbox = no_exec();
//! let outcome = sandbox.run(session, "cargo test", &BTreeMap::new());
//!
//! // The default adapter refuses, and that refusal is the point.
//! assert_eq!(outcome, Err(SandboxError::NoExec));
//! ```
//!
//! In a real root this is `Composition::builder().sandbox(no_exec())`. Because
//! the builder defaults to [`NoExec`], omitting `.sandbox(..)` is safe.
//!
//! # What a production adapter owes you
//!
//! Under prompt injection the model is the attacker, so a boundary the agent
//! enforces on itself is a request rather than a control. A conforming adapter
//! must therefore provide all four of these, and none of them can be met by
//! checking strings before running a command:
//!
//! 1. **Isolation at the hypervisor or OS level** — not enforced by the agent.
//! 2. **Default-deny egress** with an explicit allowlist.
//! 3. **Credentials held outside**, behind a broker issuing scoped tokens.
//!    Nothing sensitive is ever placed inside the sandbox.
//! 4. **Scope-bound writes**, with promotion staying outside the loop.
//!
//! A sandbox lives for one session. It is never pooled across sessions, and a
//! delegated child gets its own — sharing a parent's sandbox would let a
//! narrower principal reach everything the parent could, laundering scope
//! through the execution environment.
//!
//! # Status
//!
//! The production adapter does not exist yet, so [`micro_vm`] fails closed and
//! any agent that genuinely needs to execute code cannot ship. That is
//! deliberate: there is no partial-credit sandbox.
//!

pub mod conformance;
pub mod memory;
pub mod preview;

pub use memory::{memory_sandbox, MemorySandbox};
pub use preview::{CompileError, FilePreview, FileStatus, PreviewReport};

/// The session a sandbox is scoped to; see [`SandboxPort::run`].
pub use crate::types::{SessionId, SessionKey};

use std::collections::BTreeMap;
use std::process::{Command, Stdio};
use std::time::Duration;

use crate::types::{ScopeBinding, ServiceId, ServiceStatus, TreeRef, TrustedScope};

use thiserror::Error;

/// Why a sandbox refused or failed to run a program.
///
/// Every variant is a refusal to execute except [`SandboxError::Failed`],
/// which means the program ran and exited non-zero.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum SandboxError {
    /// This agent is not configured to execute code. Returned by [`NoExec`].
    ///
    /// Not a fault condition: it is the expected answer for the majority of
    /// agents, whose capabilities are structured RPC only.
    #[error("noexec: in-process execution is refused")]
    NoExec,
    /// The adapter exists but its backing service is not reachable.
    ///
    /// Fail-closed by design — a sandbox that cannot confirm its isolation
    /// refuses rather than falling back to something weaker.
    ///
    /// Owned rather than `&'static str` because an adapter is often relaying
    /// somebody else's failure, and "429, retry after 30s" is the difference
    /// between a caller that waits and a caller that gives up.
    #[error("unavailable: {0}")]
    Unavailable(String),
    /// The adapter executes programs but owns no file tree.
    ///
    /// [`SessionProcess`] is the case: it runs `/bin/sh -c` as a child of the
    /// harness and has no directory to read or write. Distinct from
    /// [`SandboxError::NoExec`], which would claim the adapter never executes,
    /// and from [`SandboxError::Unavailable`], which would blame a backing
    /// service that is working exactly as designed.
    #[error("no workspace: this adapter executes but holds no tree")]
    NoWorkspace,
    /// The program tried to reach the network, or was handed a credential.
    #[error("denied egress")]
    DeniedEgress,
    /// The session's resource budget for execution was exhausted.
    #[error("budget")]
    Budget,
    /// The program ran and exited non-zero. Carries captured stderr.
    ///
    /// This is a normal outcome the calling capability branches on — a failing
    /// test suite is a result, not an error in the harness.
    #[error("failed: {0}")]
    Failed(String),
    /// A versioned write named a base that is no longer the head. Nothing
    /// was written.
    #[error("conflict: the head is revision {head}")]
    Conflict {
        /// The head as it is.
        head: u64,
    },
}

/// What a write left behind.
///
/// Non-exhaustive because the preview adds what it made of the write (phase
/// 5); build one with [`Written::default`] or [`Written::at`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Written {
    /// The record's revision after the write, when the adapter keeps one.
    pub revision: Option<u64>,
    /// What the preview made of the write, when the adapter has a preview.
    pub preview: Option<PreviewReport>,
}

impl Written {
    /// A write that left the record at `revision`.
    #[must_use]
    pub fn at(revision: u64) -> Self {
        Self {
            revision: Some(revision),
            preview: None,
        }
    }

    /// This write, with what the preview made of it.
    #[must_use]
    pub fn with_preview(mut self, report: PreviewReport) -> Self {
        self.preview = Some(report);
        self
    }
}

/// Runs a program on behalf of a session, isolated from the host.
///
/// Implementors must satisfy the four obligations described in the
/// [crate documentation](crate). An implementation that cannot guarantee them
/// should return [`SandboxError::Unavailable`] rather than run the program.
pub trait SandboxPort {
    /// Run `program` for `session` and return its captured stdout.
    ///
    /// `env` is the *complete* environment: adapters clear the ambient
    /// environment first, so the program sees only what is passed here plus
    /// whatever the adapter injects. Never place a credential in `env` — a
    /// production adapter brokers scoped tokens instead.
    ///
    /// The sandbox is scoped to `session` and must not be shared with any
    /// other session, including a delegated child.
    ///
    /// # Errors
    ///
    /// Returns [`SandboxError::Failed`] when the program exits non-zero, and
    /// one of the refusal variants when it was never run at all.
    fn run(
        &self,
        session: SessionKey,
        program: &str,
        env: &BTreeMap<String, String>,
    ) -> Result<String, SandboxError>;

    /// Read a bound path from this session's tree.
    ///
    /// The binding is the authority: it was produced by [`ScopeBinding::bind`]
    /// against a [`TrustedScope`] and carries both. An adapter does not
    /// re-decide whether the path was allowed, for the same reason
    /// [`SandboxPort::run`] never accepts a suite name the model supplied —
    /// the decision has already been made by a layer entitled to make it.
    ///
    /// # Errors
    ///
    /// [`SandboxError::NoWorkspace`] when the adapter holds no tree, and a
    /// refusal variant when it holds one and declined.
    fn read(&self, at: &ScopeBinding) -> Result<String, SandboxError>;

    /// Write a bound path, creating it if absent.
    ///
    /// Byte limits are the caller's: [`TrustedScope::byte_cap`] is checked by
    /// the capability that owns the policy, not here.
    ///
    /// # Errors
    ///
    /// As [`SandboxPort::read`].
    fn write(&self, at: &ScopeBinding, contents: &str) -> Result<(), SandboxError>;

    /// Paths in this session's tree matching `glob`, inside `scope`.
    ///
    /// The one file operation whose authority is not welded to its argument,
    /// because there is no single path to bind. Adapters must return only
    /// paths the scope allows; callers bind each returned path before reading
    /// it regardless, and the redundancy is deliberate.
    ///
    /// # Errors
    ///
    /// As [`SandboxPort::read`].
    fn list(&self, scope: &TrustedScope, glob: &str) -> Result<Vec<String>, SandboxError>;

    /// Start `service` for `session`, or return the one already running.
    fn serve(
        &self,
        session: SessionKey,
        service: ServiceId,
        env: &BTreeMap<String, String>,
    ) -> Result<ServiceStatus, SandboxError>;

    /// Return the live status known by this adapter.
    fn service_status(
        &self,
        session: SessionKey,
        service: ServiceId,
    ) -> Result<ServiceStatus, SandboxError>;

    /// Stop a service this adapter started.
    ///
    /// Idempotent when the service is stopped or unknown.
    fn stop(&self, session: SessionKey, service: ServiceId) -> Result<(), SandboxError>;

    /// Return a content address for the session's current tree.
    fn snapshot(&self, session: SessionKey) -> Result<TreeRef, SandboxError>;

    /// Make the session's tree be `tree`.
    ///
    /// The tree is a projection of state and the box reconciles toward it, so
    /// a revert, a takeover, a fork, and a resume are one operation rather
    /// than four recovery paths. The caller says which address it wants; it
    /// does not say how to get there, and it never names a revision system.
    ///
    /// # Errors
    ///
    /// [`SandboxError::Failed`] when this box does not hold `tree`. That is
    /// the honest answer and an important one: a session whose directory was
    /// deleted has nothing to come back to, and an adapter that quietly
    /// produced an empty tree instead would look like a successful restore.
    fn reconcile(&self, session: SessionKey, tree: &TreeRef) -> Result<(), SandboxError>;

    /// The record's head revision for `session`, `0` before any write, or
    /// `None` when this adapter keeps no record and the caller counts.
    ///
    /// # Errors
    ///
    /// As [`SandboxPort::read`].
    fn revision(&self, session: SessionKey) -> Result<Option<u64>, SandboxError> {
        let _ = session;
        Ok(None)
    }

    /// Write `contents` if the head is still `base` (`0`: no revision yet);
    /// `None` writes against whatever the head is.
    ///
    /// An adapter that keeps no record ignores `base` and writes; the caller
    /// that got `None` from [`SandboxPort::revision`] checked it already.
    ///
    /// # Errors
    ///
    /// [`SandboxError::Conflict`] when the head is not `base`, having
    /// written nothing; otherwise as [`SandboxPort::write`].
    fn write_at(
        &self,
        at: &ScopeBinding,
        contents: &str,
        base: Option<u64>,
    ) -> Result<Written, SandboxError> {
        let _ = base;
        self.write(at, contents).map(|()| Written::default())
    }
}

/// The default adapter. Refuses every request to execute.
///
/// Correct for any agent whose capabilities are structured RPC. It is not a
/// degraded sandbox and not a stepping stone to one — it is the honest answer
/// for an agent that should never run code, and it keeps that property
/// enforced rather than assumed.
#[derive(Clone, Debug, Default)]
pub struct NoExec;

/// Construct the refusing adapter. See [`NoExec`].
pub fn no_exec() -> NoExec {
    NoExec
}

impl SandboxPort for NoExec {
    fn run(
        &self,
        _session: SessionKey,
        _program: &str,
        _env: &BTreeMap<String, String>,
    ) -> Result<String, SandboxError> {
        Err(SandboxError::NoExec)
    }

    fn read(&self, _at: &ScopeBinding) -> Result<String, SandboxError> {
        Err(SandboxError::NoExec)
    }

    fn write(&self, _at: &ScopeBinding, _contents: &str) -> Result<(), SandboxError> {
        Err(SandboxError::NoExec)
    }

    fn list(&self, _scope: &TrustedScope, _glob: &str) -> Result<Vec<String>, SandboxError> {
        Err(SandboxError::NoExec)
    }

    fn serve(
        &self,
        _session: SessionKey,
        _service: ServiceId,
        _env: &BTreeMap<String, String>,
    ) -> Result<ServiceStatus, SandboxError> {
        Err(SandboxError::NoExec)
    }

    fn service_status(
        &self,
        _session: SessionKey,
        _service: ServiceId,
    ) -> Result<ServiceStatus, SandboxError> {
        Err(SandboxError::NoExec)
    }

    fn stop(&self, _session: SessionKey, _service: ServiceId) -> Result<(), SandboxError> {
        Ok(())
    }

    fn snapshot(&self, _session: SessionKey) -> Result<TreeRef, SandboxError> {
        Err(SandboxError::NoExec)
    }

    fn reconcile(&self, _session: SessionKey, _tree: &TreeRef) -> Result<(), SandboxError> {
        Err(SandboxError::NoExec)
    }
}

/// Runs the program as a subprocess of the host. **Not a sandbox.**
///
/// # Warning
///
/// Despite the name, this adapter provides **no isolation**. It executes
/// `/bin/sh -c <program>` as a child of the harness process, with the same
/// user, filesystem, and network as the harness itself. Do not use it to run
/// model-authored code, and do not use it in production.
///
/// Its two guards are string checks applied before execution, and both are
/// trivially bypassable because they inspect the command text rather than
/// constrain the process:
///
/// - Egress is refused only when the program text contains `http://` or
///   `https://`. A command such as `curl example.com` contains neither and
///   reaches the network normally. `GOLEM_NET=deny` is set in the child's
///   environment, but nothing enforces it.
/// - Credentials are refused only when a key name contains `SECRET`, `TOKEN`,
///   or `PASSWORD`. Any other name, such as `AWS_KEY`, is passed through.
///
/// It is genuinely useful for local development against a trusted script, and
/// [`Command::env_clear`] does mean the child does not inherit the harness
/// environment. That is the entire security property. Anything stronger needs
/// [`MicroVm`].
///
/// It holds no file tree. [`SandboxPort::read`], [`SandboxPort::write`], and
/// [`SandboxPort::list`] answer [`SandboxError::NoWorkspace`] — executing a
/// program and owning a workspace are separate powers, and this adapter has
/// only the first.
#[derive(Clone, Debug)]
pub struct SessionProcess {
    /// Wall-clock limit for the child process.
    ///
    /// Currently advisory — [`SessionProcess::run`] waits for the child to
    /// exit and does not yet enforce this.
    pub timeout: Duration,
}

/// Construct the host-subprocess adapter with a five-second timeout.
///
/// Read the [`SessionProcess`] warning before using this.
pub fn session_process() -> SessionProcess {
    SessionProcess {
        timeout: Duration::from_secs(5),
    }
}

impl SandboxPort for SessionProcess {
    fn run(
        &self,
        session: SessionKey,
        program: &str,
        env: &BTreeMap<String, String>,
    ) -> Result<String, SandboxError> {
        if env
            .keys()
            .any(|k| k.contains("SECRET") || k.contains("TOKEN") || k.contains("PASSWORD"))
        {
            return Err(SandboxError::DeniedEgress);
        }
        if program.contains("http://") || program.contains("https://") {
            return Err(SandboxError::DeniedEgress);
        }
        let mut cmd = Command::new("/bin/sh");
        cmd.arg("-c")
            .arg(program)
            .env_clear()
            .env("GOLEM_SESSION", session.session.raw().to_string())
            .env("GOLEM_NET", "deny")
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

    fn read(&self, _at: &ScopeBinding) -> Result<String, SandboxError> {
        Err(SandboxError::NoWorkspace)
    }

    fn write(&self, _at: &ScopeBinding, _contents: &str) -> Result<(), SandboxError> {
        Err(SandboxError::NoWorkspace)
    }

    fn list(&self, _scope: &TrustedScope, _glob: &str) -> Result<Vec<String>, SandboxError> {
        Err(SandboxError::NoWorkspace)
    }

    fn serve(
        &self,
        _session: SessionKey,
        _service: ServiceId,
        _env: &BTreeMap<String, String>,
    ) -> Result<ServiceStatus, SandboxError> {
        Err(SandboxError::NoWorkspace)
    }

    fn service_status(
        &self,
        _session: SessionKey,
        _service: ServiceId,
    ) -> Result<ServiceStatus, SandboxError> {
        Err(SandboxError::NoWorkspace)
    }

    fn stop(&self, _session: SessionKey, _service: ServiceId) -> Result<(), SandboxError> {
        Ok(())
    }

    fn snapshot(&self, _session: SessionKey) -> Result<TreeRef, SandboxError> {
        Err(SandboxError::NoWorkspace)
    }

    fn reconcile(&self, _session: SessionKey, _tree: &TreeRef) -> Result<(), SandboxError> {
        Err(SandboxError::NoWorkspace)
    }
}

/// The intended production adapter: one microVM per session.
///
/// This is the only adapter that meets the four obligations in the
/// [crate documentation](crate) — hypervisor-level isolation, default-deny
/// egress, brokered credentials, and scope-bound writes.
///
/// It is **declared but not built**. A microVM service (or a Firecracker
/// equivalent) is the remaining external deliverable, so both [`micro_vm`]
/// and [`MicroVm::run`] fail closed. Until it exists, no agent that executes
/// code can ship.
#[derive(Clone, Debug, Default)]
pub struct MicroVm;

/// Construct the production microVM adapter.
///
/// # Errors
///
/// Always returns [`SandboxError::Unavailable`] — the backing service does not
/// exist yet. See [`MicroVm`].
pub fn micro_vm() -> Result<MicroVm, SandboxError> {
    Err(SandboxError::Unavailable(
        "no microVM service configured".to_string(),
    ))
}

impl SandboxPort for MicroVm {
    fn run(
        &self,
        _session: SessionKey,
        _program: &str,
        _env: &BTreeMap<String, String>,
    ) -> Result<String, SandboxError> {
        Err(SandboxError::Unavailable(
            "microVM service not deployed".to_string(),
        ))
    }

    fn read(&self, _at: &ScopeBinding) -> Result<String, SandboxError> {
        Err(SandboxError::Unavailable(
            "microVM service not deployed".to_string(),
        ))
    }

    fn write(&self, _at: &ScopeBinding, _contents: &str) -> Result<(), SandboxError> {
        Err(SandboxError::Unavailable(
            "microVM service not deployed".to_string(),
        ))
    }

    fn list(&self, _scope: &TrustedScope, _glob: &str) -> Result<Vec<String>, SandboxError> {
        Err(SandboxError::Unavailable(
            "microVM service not deployed".to_string(),
        ))
    }

    fn serve(
        &self,
        _session: SessionKey,
        _service: ServiceId,
        _env: &BTreeMap<String, String>,
    ) -> Result<ServiceStatus, SandboxError> {
        Err(SandboxError::Unavailable(
            "microVM service not deployed".to_string(),
        ))
    }

    fn service_status(
        &self,
        _session: SessionKey,
        _service: ServiceId,
    ) -> Result<ServiceStatus, SandboxError> {
        Err(SandboxError::Unavailable(
            "microVM service not deployed".to_string(),
        ))
    }

    fn stop(&self, _session: SessionKey, _service: ServiceId) -> Result<(), SandboxError> {
        Ok(())
    }

    fn snapshot(&self, _session: SessionKey) -> Result<TreeRef, SandboxError> {
        Err(SandboxError::Unavailable(
            "microVM service not deployed".to_string(),
        ))
    }

    fn reconcile(&self, _session: SessionKey, _tree: &TreeRef) -> Result<(), SandboxError> {
        Err(SandboxError::Unavailable(
            "microVM service not deployed".to_string(),
        ))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::types::{SubjectId, TenantId};

    fn session() -> SessionKey {
        SessionKey::new(
            TenantId::from_raw(1),
            SubjectId::from_raw(1),
            SessionId::from_raw(1),
        )
    }

    fn binding(path: &str) -> ScopeBinding {
        let scope = TrustedScope::resolve(
            TenantId::from_raw(1),
            SubjectId::from_raw(1),
            SessionId::from_raw(1),
            vec!["src/**".to_string()],
            4096,
        );
        ScopeBinding::bind(scope, path).unwrap()
    }

    /// Every adapter answers all three file operations explicitly. A future
    /// adapter cannot inherit a refusal it never considered, which is why the
    /// trait has no default implementations.
    #[test]
    fn refusing_adapters_refuse_files_too() {
        let at = binding("src/a.rs");
        assert_eq!(NoExec.read(&at), Err(SandboxError::NoExec));
        assert_eq!(NoExec.write(&at, "x"), Err(SandboxError::NoExec));
        assert_eq!(NoExec.list(&at.scope, "**"), Err(SandboxError::NoExec));
    }

    /// SessionProcess executes and holds no tree, and says which.
    #[test]
    fn session_process_executes_but_has_no_tree() {
        let at = binding("src/a.rs");
        let p = session_process();
        assert!(p.run(session(), "echo ok", &BTreeMap::new()).is_ok());
        assert_eq!(p.read(&at), Err(SandboxError::NoWorkspace));
        assert_eq!(p.write(&at, "x"), Err(SandboxError::NoWorkspace));
        assert_eq!(p.list(&at.scope, "**"), Err(SandboxError::NoWorkspace));
    }

    /// An adapter relaying somebody else's failure needs to say what it was.
    #[test]
    fn unavailable_carries_a_runtime_reason() {
        let relayed = SandboxError::Unavailable(format!("429, retry after {}s", 30));
        assert_eq!(relayed.to_string(), "unavailable: 429, retry after 30s");
    }

    /// Executing and holding a tree are separate powers, and an adapter that
    /// has the first and not the second needs a way to say so. `NoExec` would
    /// be a lie and `Unavailable` would blame a backing service.
    #[test]
    fn no_workspace_is_distinct_from_no_exec() {
        assert_ne!(SandboxError::NoWorkspace, SandboxError::NoExec);
        assert_eq!(
            SandboxError::NoWorkspace.to_string(),
            "no workspace: this adapter executes but holds no tree"
        );
    }

    #[test]
    fn noexec_refuses() {
        assert_eq!(
            no_exec().run(session(), "echo hi", &BTreeMap::new()),
            Err(SandboxError::NoExec)
        );
    }

    /// The executing adapter, held to the execution contract.
    #[test]
    fn adapters_that_execute_meet_the_contract() {
        crate::sandbox::conformance::suite(&session_process());
    }

    /// Both refusing adapters, held to refusing every program. They refuse
    /// for different reasons — one because the agent should never execute,
    /// one because its isolation is not deployed — and a caller cannot tell
    /// them apart, which is the point.
    #[test]
    fn adapters_that_do_not_execute_fail_closed() {
        crate::sandbox::conformance::refuses_every_run(&NoExec, &SandboxError::NoExec);
        crate::sandbox::conformance::refuses_every_run(
            &MicroVm,
            &SandboxError::Unavailable("microVM service not deployed".to_string()),
        );
    }

    /// Both refusing adapters refuse the file half too, and for their own
    /// reasons — a caller cannot tell them apart, which is the point.
    #[test]
    fn adapters_that_hold_no_tree_refuse_files() {
        crate::sandbox::conformance::refuses_every_read_write(&NoExec, &SandboxError::NoExec);
        crate::sandbox::conformance::refuses_every_read_write(
            &MicroVm,
            &SandboxError::Unavailable("microVM service not deployed".to_string()),
        );
        crate::sandbox::conformance::refuses_every_read_write(
            &session_process(),
            &SandboxError::NoWorkspace,
        );
    }

    #[test]
    fn adapters_that_hold_no_tree_refuse_services() {
        crate::sandbox::conformance::refuses_every_serve(&NoExec, &SandboxError::NoExec);
        crate::sandbox::conformance::refuses_every_serve(
            &MicroVm,
            &SandboxError::Unavailable("microVM service not deployed".to_string()),
        );
        crate::sandbox::conformance::refuses_every_serve(
            &session_process(),
            &SandboxError::NoWorkspace,
        );
    }

    #[test]
    fn session_process_runs_and_denies_egress() {
        let box_ = session_process();
        let out = box_.run(session(), "echo ok", &BTreeMap::new()).unwrap();
        assert!(out.contains("ok"));
        assert_eq!(
            box_.run(session(), "curl https://example.com", &BTreeMap::new()),
            Err(SandboxError::DeniedEgress)
        );
    }

    #[test]
    fn microvm_fails_closed() {
        assert!(micro_vm().is_err());
    }

    /// Pins the documented weakness: `SessionProcess` guards inspect the
    /// command text, so they constrain phrasing rather than the process.
    /// Delete this test only alongside a real isolation boundary.
    #[test]
    fn session_process_guards_are_string_checks_not_controls() {
        let box_ = session_process();
        let session = session();

        // The egress guard looks for a URL scheme, so a command that reaches
        // the network without spelling one out is not refused.
        assert!(box_
            .run(session, "echo example.com", &BTreeMap::new())
            .is_ok());

        // The credential guard matches key names, so any other name passes.
        let mut env = BTreeMap::new();
        env.insert("AWS_KEY".to_string(), "value".to_string());
        assert_eq!(
            box_.run(session, "echo $AWS_KEY", &env).unwrap().trim(),
            "value"
        );
    }
}
