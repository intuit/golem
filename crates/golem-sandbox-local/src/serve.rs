//! Supervision for the local preview process.
//!
//! Three rules shape this module, and each of them cost something to learn:
//!
//! 1. **The harness picks the program.** A `package.json` is a file the agent
//!    writes. Running the `dev` script it names would hand an authored file a
//!    command line on the host, which is a larger grant than the one the
//!    workspace pack believes it is making.
//! 2. **The lock covers the map, not the work.** `npm install` is minutes and
//!    a readiness wait is seconds; neither may hold a mutex that every other
//!    session's status query goes through.
//! 3. **A child is a process group.** `npm` and `npx` exec their way down to
//!    a `node` that holds the listening socket, and killing the parent leaves
//!    that socket bound.

use std::collections::BTreeMap;
use std::fs;
use std::net::{Ipv4Addr, SocketAddr};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

use golem_core::sandbox::SandboxError;
use golem_core::types::{Endpoint, Scheme, ServiceId, ServiceStatus, SessionId};

use crate::{Inner, LocalSandbox, HARNESS_DIR};

/// A socket that holds a port and answers nothing, for test binaries.
///
/// Reachable only when the composition root asked for it — see
/// [`LocalSandbox::with_stub_previews`]. It accepts a connection and closes
/// it, which is all [`listening`] checks and therefore all a test needs to
/// watch a service start, stop, and be reclaimed without Node on `PATH`.
///
/// It is not a dev server and must never stand in for one. Served to a
/// browser it is `refused to connect` at a URL the harness called `Ready`.
///
/// Takes the port rather than choosing one, for the reason in
/// [`PreviewPorts`]: a port nobody can predict is a port nobody can forward.
const LISTENER: &str = r#"
import socket, sys
s = socket.socket()
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind(("127.0.0.1", int(sys.argv[2])))
s.listen(8)
open(sys.argv[1], "w").write(str(s.getsockname()[1]))
while True:
    connection, _ = s.accept()
    connection.close()
"#;

/// The window of ports previews are served on.
///
/// Previews used to take whatever ephemeral port the OS handed out. On one
/// machine that is invisible; through a tunnel it is fatal, because the
/// browser is not on the host. A remote workspace forwards ports by number,
/// and a number that changes every start can never be one of them — the
/// operator gets `127.0.0.1:34171 refused to connect` from their own laptop,
/// where nothing is listening, while the dev server runs perfectly on the
/// host. Fixed ports are forwarded once and stay forwarded.
///
/// A window rather than a single port because sessions preview concurrently,
/// and `--strictPort` turns a collision into an exit. It is deliberately
/// small: the operator forwards a handful, not a range they have to guess.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PreviewPorts {
    /// Lowest port in the window.
    pub base: u16,
    /// How many ports the window holds. Zero is read as one.
    pub span: u16,
}

impl Default for PreviewPorts {
    /// Reserve ports 8790 through 8797 for previews, above the demo on 8788.
    fn default() -> Self {
        Self {
            base: 8790,
            span: 8,
        }
    }
}

impl PreviewPorts {
    /// Let the OS assign a port, as this adapter did before the window
    /// existed.
    ///
    /// For callers whose browser is on this machine, and for tests: a test
    /// binary runs dozens of sessions at once across separate adapters, and
    /// a window of eight shared between them means one session's readiness
    /// probe can be answered by another session's server. Nothing forwards
    /// an ephemeral port, which is the whole trade.
    #[must_use]
    pub fn ephemeral() -> Self {
        Self { base: 0, span: 1 }
    }

    /// This session's port: its own slot when free, else any free slot.
    ///
    /// A session prefers the same port across restarts so forwarded browser
    /// tabs keep working. If another process holds it, try the remaining
    /// ports in the configured range.
    ///
    /// Bind-and-release, so this is a claim and not a lock; the caller's
    /// retry covers the gap. Same race the OS-assigned port always had.
    fn choose(self, session: SessionId) -> Result<u16, ServiceStatus> {
        if self.base == 0 {
            return free_port();
        }
        let span = self.span.max(1);
        let preferred = u16::try_from(session.raw() % u128::from(span)).unwrap_or(0);
        let mut last = None;
        for step in 0..span {
            let port = self.base.saturating_add((preferred + step) % span);
            match std::net::TcpListener::bind((Ipv4Addr::LOCALHOST, port)) {
                Ok(_) => return Ok(port),
                Err(error) => last = Some(error),
            }
        }
        let end = self.base.saturating_add(span - 1);
        Err(ServiceStatus::Failed(format!(
            "no free preview port in {}-{end}: {}",
            self.base,
            last.map_or_else(|| "window is empty".to_string(), |e| e.to_string())
        )))
    }
}

/// The longest `serve` waits for a child to accept a connection.
///
/// Bounded because `serve` answers a capability call, and unbounded is how a
/// turn stops being a turn. On timeout the answer is `Starting`, which is
/// true and which the caller may ask about again.
pub(crate) const READY_WAIT: Duration = Duration::from_secs(20);

/// How often the readiness wait looks.
const READY_POLL: Duration = Duration::from_millis(25);

/// How long a stopped group gets to exit on `TERM` before it gets `KILL`.
const GRACE: Duration = Duration::from_millis(300);

#[derive(Debug)]
pub(crate) struct ChildSlot {
    child: Option<Child>,
    /// A group this adapter did not spawn but is now responsible for. See
    /// [`LocalSandbox::adopt`].
    adopted: Option<u32>,
    /// What the tree asked for when this started, so a tree that changes its
    /// answer is noticed. `None` for anything not spawned here.
    program: Option<Program>,
    status: ServiceStatus,
    port_file: std::path::PathBuf,
    last_claim: Instant,
}

impl ChildSlot {
    /// A slot with no child behind it: a failure, or a reservation.
    fn bare(status: ServiceStatus, port_file: std::path::PathBuf) -> Self {
        Self {
            child: None,
            adopted: None,
            program: None,
            status,
            port_file,
            last_claim: Instant::now(),
        }
    }

    /// The placeholder that holds a key while the real start happens outside
    /// the lock. A second caller finds `Starting` and waits rather than
    /// spawning a second server for the same session.
    fn reserved(port_file: std::path::PathBuf) -> Self {
        Self::bare(ServiceStatus::Starting, port_file)
    }

    /// Whether this is still the placeholder a start reserved, rather than
    /// something a concurrent `stop` or `serve` has since put here.
    fn is_reservation(&self) -> bool {
        self.child.is_none() && matches!(self.status, ServiceStatus::Starting)
    }

    fn claim(&mut self) {
        self.last_claim = Instant::now();
    }

    fn stop(&mut self) -> Result<(), SandboxError> {
        if let Some(mut child) = self.child.take() {
            terminate(&mut child);
            child
                .wait()
                .map_err(|e| SandboxError::Failed(e.to_string()))?;
        } else if let Some(pid) = self.adopted.take() {
            // No handle to wait on, so the group is signalled by pid — and
            // only once `ps` agrees the pid still names a program this
            // adapter starts. Pids are reused, and a stale one could be
            // anything on the machine by the time this runs.
            if supervised_program(pid) {
                signal_group(pid, "TERM");
            }
        }
        // The port file is what a later process adopts by, and it says
        // nothing about which session it belongs to. The window is fixed, so
        // a port this session released is a port another session can take:
        // leaving the file behind lets a restarted harness connect to a
        // neighbour's app and report it as this session's preview. Stopping
        // is exactly when the evidence stops being true.
        let _ = fs::remove_file(&self.port_file);
        let _ = fs::remove_file(self.port_file.with_file_name("pid"));
        self.status = ServiceStatus::Stopped;
        Ok(())
    }

    fn refresh(&mut self) -> ServiceStatus {
        // An adopted group cannot be waited on, so the port is the only
        // evidence it is still there. Gone means this adapter is holding
        // nothing, which is `Unknown` and not `Stopped`: it never stopped it.
        //
        // Keyed off being `Ready` without a child, not off holding a pid.
        // `adopt` accepts a server whose pid it could not verify — `ps -o
        // comm=` names a listener `Python` on macOS, which is not in the
        // allowlist — and such a slot has neither a child to wait on nor a
        // pid to check. It matched neither branch below and returned its
        // stored `Ready` forever, long after the server it described had
        // died. A slot that is not `Ready` is not making that claim, so a
        // `Failed` or `Stopped` one is left alone.
        if self.child.is_none() && matches!(self.status, ServiceStatus::Ready { .. }) {
            if listening(&self.port_file).is_none() {
                self.adopted = None;
                self.status = ServiceStatus::Unknown;
            }
            return self.status.clone();
        }
        if let Some(child) = self.child.as_mut() {
            match child.try_wait() {
                Ok(Some(exit)) => {
                    self.child = None;
                    self.status = ServiceStatus::Failed(format!("preview exited: {exit}"));
                }
                Err(error) => {
                    self.child = None;
                    self.status = ServiceStatus::Failed(error.to_string());
                }
                Ok(None) if matches!(self.status, ServiceStatus::Starting) => {
                    if let Some(endpoint) = listening(&self.port_file) {
                        self.status = ServiceStatus::Ready { endpoint };
                    }
                }
                Ok(None) => {}
            }
        }
        self.status.clone()
    }
}

impl Drop for ChildSlot {
    fn drop(&mut self) {
        if let Some(child) = self.child.as_mut() {
            terminate(child);
            let _ = child.wait();
        }
    }
}

/// Where a child says it is listening, if it is listening yet.
fn listening(port_file: &std::path::Path) -> Option<Endpoint> {
    let raw = fs::read_to_string(port_file).ok()?;
    let port = raw.trim().parse::<u16>().ok()?;
    // Bounded: this runs inside `service_status`, which a client polls, and a
    // connect to a bound-but-unaccepting socket has no timeout of its own.
    let addr = SocketAddr::from((Ipv4Addr::LOCALHOST, port));
    std::net::TcpStream::connect_timeout(&addr, Duration::from_millis(250)).ok()?;
    Some(Endpoint {
        scheme: Scheme::Http,
        host: Ipv4Addr::LOCALHOST.to_string(),
        port,
        path: None,
    })
}

/// End a child and everything it started.
///
/// `Child::kill` signals one pid, and the pid we hold is a launcher: `npx`
/// spawns `node`, which is what holds the port. Signalling the group is why
/// [`spawn_supervised`] makes the child a group leader.
fn terminate(child: &mut Child) {
    signal_group(child.id(), "TERM");
    let deadline = Instant::now() + GRACE;
    while Instant::now() < deadline {
        match child.try_wait() {
            Ok(Some(_)) => return,
            Ok(None) => std::thread::sleep(READY_POLL),
            Err(_) => break,
        }
    }
    signal_group(child.id(), "KILL");
    let _ = child.kill();
}

/// Whether `pid` still names the kind of program this adapter starts.
///
/// The guard on signalling an adopted group. A pid read from a file written
/// by a process that is gone may name anything by now — an editor, a build,
/// another agent — and `kill -TERM -pid` on the wrong group is not a mistake
/// that can be walked back.
fn supervised_program(pid: u32) -> bool {
    if !cfg!(unix) {
        return false;
    }
    let Ok(out) = Command::new("ps")
        .args(["-o", "comm=", "-p", &pid.to_string()])
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
    else {
        return false;
    };
    let comm = String::from_utf8_lossy(&out.stdout);
    let name = comm
        .trim()
        .rsplit('/')
        .next()
        .unwrap_or_default()
        .to_string();
    ["node", "npm", "npx", "vite", "python", "python3"].contains(&name.as_str())
}

/// Signal a process group by pid, through the shell this adapter already
/// depends on rather than through a libc binding it does not have.
fn signal_group(pid: u32, signal: &str) {
    if !cfg!(unix) {
        return;
    }
    let _ = Command::new("/bin/sh")
        .arg("-c")
        .arg(format!("kill -{signal} -{pid} 2>/dev/null"))
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
}

pub(crate) fn start_reaper(inner: &Arc<Inner>) {
    let weak = Arc::downgrade(inner);
    let quarter = inner.service_ttl / 4;
    let interval = quarter
        .max(Duration::from_millis(10))
        .min(Duration::from_secs(1));
    std::thread::spawn(move || loop {
        std::thread::sleep(interval);
        let Some(inner) = weak.upgrade() else {
            break;
        };
        let Ok(mut services) = inner.services.lock() else {
            break;
        };
        for slot in services.values_mut() {
            // Only a running child is worth reaping. A childless `Starting`
            // is a reservation held by a start that is still outside this
            // lock, and taking it would throw away the process it is about
            // to publish.
            if (slot.child.is_some() || slot.adopted.is_some())
                && slot.last_claim.elapsed() > inner.service_ttl
                && matches!(
                    slot.status,
                    ServiceStatus::Starting | ServiceStatus::Ready { .. }
                )
            {
                let _ = slot.stop();
            }
        }
    });
}

/// The service map, held.
type Services<'a> =
    std::sync::MutexGuard<'a, std::collections::HashMap<(u128, ServiceId), ChildSlot>>;

/// What the harness runs for a tree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Program {
    /// A `package.json` means a Vite project, and Vite is invoked by the
    /// harness with the harness's arguments. The tree chooses dependencies
    /// and `vite.config.ts`, which is already more than enough to run code —
    /// see the isolation warning on [`LocalSandbox`] — but it does not get to
    /// choose the command line.
    Vite,
    /// The test stub, and only where it was asked for. See [`LISTENER`].
    Listener,
}

/// What a tree with no project in it is told.
///
/// Names the two files, because the reader is usually a model deciding what
/// to write next, and "nothing to serve" leaves it guessing.
const NOT_A_PROJECT: &str =
    "no package.json: a preview serves a Vite project, so write package.json and vite.config.ts";

impl LocalSandbox {
    fn services(&self) -> Result<Services<'_>, SandboxError> {
        self.inner
            .services
            .lock()
            .map_err(|_| SandboxError::Failed("service lock poisoned".to_string()))
    }

    pub(crate) fn serve_named(
        &self,
        session: SessionId,
        service: ServiceId,
        env: &BTreeMap<String, String>,
    ) -> Result<ServiceStatus, SandboxError> {
        let key = (session.raw(), service);
        let dir = self.session_dir(session)?;
        let harness = dir.join(HARNESS_DIR);
        fs::create_dir_all(&harness).map_err(|e| SandboxError::Failed(e.to_string()))?;
        let port_file = harness.join("port");

        // What this tree asks for now, which is not always what it asked for
        // when the running service started: a session's first turns write
        // markup, and the turn that adds `package.json` turns the same tree
        // into a Vite project. Left alone, the session would keep the
        // placeholder it started with for as long as it lived.
        let Some(wanted) = program(&dir, self.inner.stub_previews) else {
            // Returning here used to leave whatever was already serving this
            // session running, and the next status query adopted it back to
            // `Ready`. A tree that is not a project has no preview, including
            // one a previous process left holding the port.
            let failure = ServiceStatus::Failed(NOT_A_PROJECT.to_string());
            let mut services = self.services()?;
            if let Some(slot) = services.get_mut(&key) {
                let _ = slot.stop();
            } else if let Some(mut found) = self.adopt(&dir) {
                let _ = found.stop();
            }
            services.insert(key, ChildSlot::bare(failure.clone(), port_file));
            return Ok(failure);
        };

        {
            let mut services = self.services()?;
            // A reservation's clock is not touched here. It is the only way
            // to notice a start that died between reserving the key and
            // publishing a child, and claiming it on every poll would keep
            // an abandoned one alive forever.
            let abandoned = self.inner.service_ttl.max(self.inner.ready_wait * 2);
            match services.get_mut(&key) {
                Some(slot) if slot.is_reservation() => {
                    if slot.last_claim.elapsed() <= abandoned {
                        return Ok(ServiceStatus::Starting);
                    }
                }
                Some(slot) => {
                    slot.claim();
                    let status = slot.refresh();
                    // An adopted service has no program on record. It holds
                    // the port and answers on it, which is the whole of what
                    // this adapter knows and all a caller needs.
                    let stale = slot.program.is_some_and(|running| running != wanted);
                    if stale {
                        let _ = slot.stop();
                    } else if !matches!(
                        status,
                        ServiceStatus::Stopped | ServiceStatus::Failed(_) | ServiceStatus::Unknown
                    ) {
                        return Ok(status);
                    }
                }
                None => {
                    if let Some(found) = self.adopt(&dir) {
                        let status = found.status.clone();
                        services.insert(key, found);
                        return Ok(status);
                    }
                }
            }
            services.insert(key, ChildSlot::reserved(port_file.clone()));
        }

        let started = self.start(session, &dir, port_file, env, wanted);

        let mut services = self.services()?;
        match services.get_mut(&key) {
            // Nobody touched the reservation: this start is the answer. The
            // TTL runs from here rather than from the spawn, because the
            // install and the readiness wait are time the caller spent
            // asking for this service, not time it neglected it.
            Some(current) if current.is_reservation() => {
                let mut started = started;
                started.claim();
                let status = started.status.clone();
                services.insert(key, started);
                Ok(status)
            }
            // A `stop` or a second `serve` overtook us while we were outside
            // the lock. Theirs is the newer intent; ours is a process to end.
            Some(current) => {
                let mut started = started;
                let _ = started.stop();
                Ok(current.refresh())
            }
            None => {
                let status = started.status.clone();
                services.insert(key, started);
                Ok(status)
            }
        }
    }

    /// Install if needed, spawn, and wait for the port — none of it holding
    /// the services lock.
    fn start(
        &self,
        session: SessionId,
        dir: &std::path::Path,
        port_file: std::path::PathBuf,
        env: &BTreeMap<String, String>,
        wanted: Program,
    ) -> ChildSlot {
        match fs::remove_file(&port_file) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => {
                return ChildSlot::bare(ServiceStatus::Failed(error.to_string()), port_file)
            }
        }

        if let Program::Vite = wanted {
            if let Some(failed) = self.install(dir, &port_file) {
                return failed;
            }
        }

        // Twice, because the port is claimed by binding and releasing it:
        // anything on this machine may take it in between, and `--strictPort`
        // turns that into an exit rather than a quiet move to another port.
        // The listener is no different now that it is told its port too.
        let mut attempt = 0;
        loop {
            attempt += 1;
            let port = match self.inner.preview_ports.choose(session) {
                Ok(port) => port,
                Err(error) => return ChildSlot::bare(error, port_file),
            };
            if let Err(error) = fs::write(&port_file, port.to_string()) {
                return ChildSlot::bare(ServiceStatus::Failed(error.to_string()), port_file);
            }
            let (mut command, required) = match wanted {
                Program::Listener => {
                    let mut command = Command::new("python3");
                    command
                        .arg("-c")
                        .arg(LISTENER)
                        .arg(&port_file)
                        .arg(port.to_string());
                    (command, "python3")
                }
                Program::Vite => {
                    let mut command = Command::new("npx");
                    command
                        .args([
                            "--no-install",
                            "vite",
                            "--host",
                            "127.0.0.1",
                            "--strictPort",
                        ])
                        .arg("--port")
                        .arg(port.to_string());
                    (command, "npx")
                }
            };
            command.env("PORT", port.to_string());
            let slot =
                self.spawn_supervised(command, dir, port_file.clone(), env, required, wanted);
            if attempt == 2 || !matches!(slot.status, ServiceStatus::Failed(_)) {
                return slot;
            }
        }
    }

    /// Populate `node_modules`, or say why it could not be.
    ///
    /// `--ignore-scripts` because `install` is not a moment the agent may run
    /// a program in: `preinstall` and `postinstall` hooks are strings in a
    /// file the agent writes. It costs packages with native build steps,
    /// which is the right trade for a preview.
    fn install(&self, dir: &std::path::Path, port_file: &std::path::Path) -> Option<ChildSlot> {
        if dir.join("node_modules").exists() || !declares_dependencies(dir) {
            return None;
        }
        let install = Command::new("npm")
            .args(["install", "--ignore-scripts", "--no-audit", "--no-fund"])
            .current_dir(dir)
            .env_clear()
            .env("PATH", std::env::var("PATH").unwrap_or_default())
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .output();
        match install {
            Ok(output) if output.status.success() => None,
            Ok(output) => {
                let why = String::from_utf8_lossy(&output.stderr).trim().to_string();
                Some(ChildSlot::bare(
                    ServiceStatus::Failed(format!("npm install failed: {why}")),
                    port_file.to_path_buf(),
                ))
            }
            Err(error) => Some(ChildSlot::bare(
                ServiceStatus::Failed(format!("npm required to serve: {error}")),
                port_file.to_path_buf(),
            )),
        }
    }

    /// Spawn as a group leader, then wait for the port to answer.
    fn spawn_supervised(
        &self,
        mut command: Command,
        dir: &std::path::Path,
        port_file: std::path::PathBuf,
        env: &BTreeMap<String, String>,
        required: &str,
        program: Program,
    ) -> ChildSlot {
        command
            .current_dir(dir)
            .env_clear()
            .env("PATH", std::env::var("PATH").unwrap_or_default())
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        for (name, value) in env {
            command.env(name, value);
        }
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            command.process_group(0);
        }
        let mut slot = match command.spawn() {
            Ok(child) => {
                // Written for the process that comes *after* this one: a
                // harness restart leaves the group running, and the pid is
                // what lets the next adapter stop what this one started
                // rather than pile a second server beside it.
                let _ = fs::write(port_file.with_file_name("pid"), child.id().to_string());
                ChildSlot {
                    child: Some(child),
                    adopted: None,
                    program: Some(program),
                    status: ServiceStatus::Starting,
                    port_file,
                    last_claim: Instant::now(),
                }
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => ChildSlot::bare(
                ServiceStatus::Failed(format!("{required} required to serve")),
                port_file,
            ),
            Err(error) => ChildSlot::bare(ServiceStatus::Failed(error.to_string()), port_file),
        };
        let deadline = Instant::now() + self.inner.ready_wait;
        while Instant::now() < deadline {
            if !matches!(slot.refresh(), ServiceStatus::Starting) {
                break;
            }
            std::thread::sleep(READY_POLL);
        }
        slot
    }

    /// A server a previous process left running, still answering.
    ///
    /// Restarting the harness does not end the session's app: the child is
    /// made a group leader so that `npx` can be killed through it, which also
    /// detaches it from the terminal that would otherwise have taken it down.
    /// Without this, the next `serve` finds no slot, starts a *second* server
    /// on a second port, and the tab the person had open keeps talking to the
    /// first one — which is exactly what a restart looks like from a chair.
    ///
    /// The port file is the evidence and a connection is the proof. The pid
    /// alongside it is carried so the adopted group can still be stopped; it
    /// is not trusted on its own, because the process that wrote it is gone.
    fn adopt(&self, dir: &std::path::Path) -> Option<ChildSlot> {
        let port_file = dir.join(HARNESS_DIR).join("port");
        let endpoint = listening(&port_file)?;
        let adopted = fs::read_to_string(port_file.with_file_name("pid"))
            .ok()
            .and_then(|raw| raw.trim().parse::<u32>().ok())
            .filter(|pid| supervised_program(*pid));
        Some(ChildSlot {
            child: None,
            adopted,
            program: None,
            status: ServiceStatus::Ready { endpoint },
            port_file,
            last_claim: Instant::now(),
        })
    }

    pub(crate) fn named_status(
        &self,
        session: SessionId,
        service: ServiceId,
    ) -> Result<ServiceStatus, SandboxError> {
        let key = (session.raw(), service);
        let mut services = self.services()?;
        if let Some(slot) = services.get_mut(&key) {
            slot.claim();
            let status = slot.refresh();
            // Holding nothing is not a slot. Dropping it here is what lets
            // the next `serve` start cleanly rather than find a corpse.
            if status == ServiceStatus::Unknown {
                services.remove(&key);
            }
            return Ok(status);
        }
        // Asked about a session this process never served: the answer may
        // still be a running server, from the process before it.
        let dir = self.session_dir(session)?;
        Ok(match self.adopt(&dir) {
            Some(found) => {
                let status = found.status.clone();
                services.insert(key, found);
                status
            }
            None => ServiceStatus::Unknown,
        })
    }

    pub(crate) fn stop_named(
        &self,
        session: SessionId,
        service: ServiceId,
    ) -> Result<(), SandboxError> {
        let mut services = self.services()?;
        if let Some(slot) = services.get_mut(&(session.raw(), service)) {
            slot.claim();
            slot.stop()?;
        }
        Ok(())
    }
}

/// What this tree asks the harness to run.
///
/// A function of the tree and one setting fixed at construction, so the same
/// question asked at start and at the next `serve` gets the same answer —
/// which is what makes a tree that has become a Vite project since its last
/// build detectable.
///
/// `None` when there is nothing here to serve, which is an answer and not a
/// reason to reach for [`LISTENER`].
fn program(dir: &std::path::Path, stub: bool) -> Option<Program> {
    if dir.join("package.json").exists() {
        Some(Program::Vite)
    } else if stub {
        Some(Program::Listener)
    } else {
        None
    }
}

/// Whether the tree asks for anything to be installed.
fn declares_dependencies(dir: &std::path::Path) -> bool {
    let Ok(raw) = fs::read_to_string(dir.join("package.json")) else {
        return false;
    };
    let Ok(value) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return false;
    };
    ["dependencies", "devDependencies"].iter().any(|field| {
        value
            .get(field)
            .and_then(|deps| deps.as_object())
            .is_some_and(|deps| !deps.is_empty())
    })
}

/// A port nothing holds right now, chosen by the OS.
fn free_port() -> Result<u16, ServiceStatus> {
    let listener = std::net::TcpListener::bind((Ipv4Addr::LOCALHOST, 0))
        .map_err(|e| ServiceStatus::Failed(e.to_string()))?;
    let port = listener
        .local_addr()
        .map_err(|e| ServiceStatus::Failed(e.to_string()))?
        .port();
    Ok(port)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod slot_tests {
    use super::*;

    /// A port file naming a port nothing answers on, and a slot that claims
    /// to have adopted a server there.
    fn adopted_at(dir: &std::path::Path, port: u16) -> ChildSlot {
        let port_file = dir.join("port");
        fs::write(&port_file, port.to_string()).unwrap();
        let mut slot = ChildSlot::bare(
            ServiceStatus::Ready {
                endpoint: Endpoint {
                    scheme: Scheme::Http,
                    host: Ipv4Addr::LOCALHOST.to_string(),
                    port,
                    path: None,
                },
            },
            port_file,
        );
        // What `adopt` produces for a server whose pid it could not verify:
        // no child to wait on, and no pid to signal.
        slot.adopted = None;
        slot
    }

    /// A dead port is a dead server, whether or not this adapter managed to
    /// read a pid when it adopted one. Without re-checking, such a slot
    /// answered `Ready` for the rest of the process's life and handed out an
    /// endpoint nothing was listening on.
    #[test]
    fn an_adopted_server_that_is_gone_stops_saying_it_is_ready() {
        let dir = tempfile::tempdir().unwrap();
        // Bound and dropped, so it is a port in the right shape that nothing
        // is answering on by the time the slot is asked.
        let dead = free_port().unwrap();
        let mut slot = adopted_at(dir.path(), dead);

        assert_eq!(slot.refresh(), ServiceStatus::Unknown);
    }

    /// The other half: a stopped slot is not `Ready`, so it is not re-read,
    /// and it keeps saying it was stopped rather than becoming `Unknown`.
    #[test]
    fn a_stopped_slot_still_says_it_was_stopped() {
        let dir = tempfile::tempdir().unwrap();
        let mut slot = ChildSlot::bare(ServiceStatus::Stopped, dir.path().join("port"));

        assert_eq!(slot.refresh(), ServiceStatus::Stopped);
    }

    /// The port file is how a later process finds a server to adopt, and it
    /// does not name a session. Left behind by a stop, it points at whatever
    /// took the port next — a neighbouring session's app, reported as this
    /// one's preview.
    #[test]
    fn stopping_takes_down_the_evidence_of_a_server() {
        let dir = tempfile::tempdir().unwrap();
        let port_file = dir.path().join("port");
        fs::write(&port_file, "8791").unwrap();
        fs::write(dir.path().join("pid"), "4242").unwrap();
        let mut slot = ChildSlot::bare(ServiceStatus::Stopped, port_file.clone());

        slot.stop().unwrap();

        assert!(!port_file.exists(), "the port file outlived the server");
        assert!(
            !dir.path().join("pid").exists(),
            "the pid file outlived the server"
        );
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod port_tests {
    use super::*;

    /// Tests probing a window run one at a time: a probe binds the port for
    /// an instant, so a neighbour probing the same port at once sees it taken
    /// and moves on.
    fn window() -> std::sync::MutexGuard<'static, ()> {
        static WINDOW: std::sync::Mutex<()> = std::sync::Mutex::new(());
        WINDOW
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// A window of `span` ports nothing on this machine is listening on.
    ///
    /// Found rather than assumed: on a shared CI pod something can already
    /// hold a port in the default window, and every slot assertion then fails.
    fn free_window(span: u16) -> PreviewPorts {
        for _ in 0..64 {
            let probe =
                std::net::TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).expect("a spare port");
            let base = probe.local_addr().expect("an address").port();
            drop(probe);
            let Some(end) = base.checked_add(span) else {
                continue;
            };
            let held: Vec<_> = (base..end)
                .map(|port| std::net::TcpListener::bind((Ipv4Addr::LOCALHOST, port)))
                .collect();
            if held.iter().all(Result::is_ok) {
                return PreviewPorts { base, span };
            }
        }
        panic!("no {span} consecutive free ports");
    }

    /// How long a released port may still read as taken.
    ///
    /// Every other test in this binary spawns processes, and a child holds a
    /// copy of each of this process's sockets from fork until exec closes
    /// them. A port a test let go of an instant ago can be held for that
    /// instant, so one look at the window is not the answer.
    const SETTLE: Duration = Duration::from_secs(2);

    /// The port `session` is given once nothing is passing through its slot.
    fn settled_choose(ports: PreviewPorts, session: SessionId) -> u16 {
        let own = ports.base + u16::try_from(session.raw() % u128::from(ports.span)).unwrap();
        let deadline = Instant::now() + SETTLE;
        loop {
            let chosen = ports.choose(session);
            if chosen.as_ref().is_ok_and(|&port| port == own) || Instant::now() >= deadline {
                return chosen.expect("a free port");
            }
            std::thread::sleep(READY_POLL);
        }
    }

    /// A listener on `port`, once no child still holds it.
    fn hold(port: u16) -> std::net::TcpListener {
        let deadline = Instant::now() + SETTLE;
        loop {
            match std::net::TcpListener::bind((Ipv4Addr::LOCALHOST, port)) {
                Ok(listener) => return listener,
                Err(error) if Instant::now() >= deadline => panic!("{port} stayed taken: {error}"),
                Err(_) => std::thread::sleep(READY_POLL),
            }
        }
    }

    /// The escape hatch tests and single-machine callers use.
    #[test]
    fn an_ephemeral_window_asks_the_os() {
        let port = PreviewPorts::ephemeral()
            .choose(SessionId::from_raw(1))
            .expect("the OS has a spare port");
        assert!(port > 0);
    }

    /// The whole point: the same session gets the same port every start, so
    /// a tunnel forwarded once stays forwarded across restarts.
    #[test]
    fn a_session_returns_to_the_same_port() {
        let _window = window();
        let ports = free_window(8);
        let session = SessionId::from_raw(3);
        let first = settled_choose(ports, session);
        assert_eq!(first, settled_choose(ports, session), "the same port again");
        assert_eq!(first, ports.base + 3, "the slot is the session's own");
    }

    /// Two sessions previewing at once must not be handed one port, or
    /// `--strictPort` makes the second an exit.
    #[test]
    fn neighbouring_sessions_get_their_own_slots() {
        let _window = window();
        let ports = free_window(8);
        let a = settled_choose(ports, SessionId::from_raw(1));
        // The first session's server is up, as it would be by the time a
        // second session asks.
        let _serving = hold(a);
        let b = settled_choose(ports, SessionId::from_raw(2));
        assert_ne!(a, b);
    }

    /// Every port stays inside the window the operator was told to forward.
    /// A session number past the span wraps rather than walking off the end.
    #[test]
    fn a_port_is_always_inside_the_advertised_window() {
        let _window = window();
        let ports = free_window(4);
        for raw in [0_u128, 1, 5, 9, 4096, u128::MAX] {
            let port = settled_choose(ports, SessionId::from_raw(raw));
            assert!(
                (ports.base..ports.base + ports.span).contains(&port),
                "session {raw} got {port}, outside {}-{}",
                ports.base,
                ports.base + ports.span - 1
            );
        }
    }

    /// A full window fails by name. The old code fell back to an ephemeral
    /// port, which is how an unreachable preview looked like a working one.
    #[test]
    fn a_full_window_says_so_rather_than_wandering_off() {
        let _held =
            std::net::TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).expect("the OS has a spare port");
        let base = _held
            .local_addr()
            .expect("the listener has an address")
            .port();
        let ports = PreviewPorts { base, span: 1 };
        let why = ports
            .choose(SessionId::from_raw(1))
            .expect_err("the window is full");
        match why {
            ServiceStatus::Failed(message) => {
                assert!(message.contains(&base.to_string()), "{message}");
            }
            other => panic!("expected a failure naming the window, got {other:?}"),
        }
    }
}
