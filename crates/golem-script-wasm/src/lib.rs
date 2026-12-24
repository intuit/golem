//! `run_code` programs as Python in wasmtime, in process.
//!
//! [`WasmScript`] is a [`ScriptPort`]: CPython compiled to a WebAssembly
//! component (componentize-py) runs each program in a fresh instance, and the
//! only way out of it is the four host functions in `guest/wit/script.wit`.
//! Capabilities go back to the session through [`ScriptHost`]; frames stay
//! on the host and are queried with Polars SQL (see [`frames`]).
//!
//! # Walls
//!
//! - **Nothing ambient.** The WASI context has no preopened directories, no
//!   environment, no arguments and no sockets.
//! - **Fresh instance per run.** Nothing a program leaves behind is visible
//!   to the next one; instantiation is from a pre-linked component.
//! - **Memory**: linear memory is capped per store; Python sees `MemoryError`.
//! - **CPU**: epoch interruption charges guest time only — host calls, which
//!   the session budgets itself, are not billed to the program. Guest time is
//!   the guest thread's CPU time where the kernel reports it, so a program
//!   waiting for a core on a loaded host is not charged for the wait.
//! - **Wall**: a second deadline covering everything, host calls included.
//! - **Aborts**: when the session aborts a program the host call traps, so
//!   no `try` in the guest can catch it and no more guest code runs.

use std::num::NonZeroU32;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};

use golem_core::executor::{ScriptAbort, ScriptHost, ScriptPort, ScriptRun};
use wasmtime::component::{Component, HasSelf, Linker, ResourceTable};
use wasmtime::{Config, Engine, Store, StoreLimits, StoreLimitsBuilder, UpdateDeadline};
use wasmtime_wasi::{WasiCtx, WasiCtxBuilder, WasiCtxView, WasiView};

pub mod frames;
mod records;
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests;

mod bindings {
    wasmtime::component::bindgen!({
        path: "guest/wit",
        world: "runner",
        imports: { default: trappable },
    });
}

use bindings::golem::script::host::Host;

/// What one program may use.
#[derive(Clone, Debug)]
pub struct Limits {
    /// Guest CPU time, excluding host calls.
    pub cpu: Duration,
    /// Wall time, including host calls.
    pub wall: Duration,
    /// Linear memory, in bytes.
    pub memory_bytes: usize,
    /// What frames may build and return.
    pub frames: frames::Limits,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            cpu: Duration::from_secs(2),
            wall: Duration::from_secs(60),
            memory_bytes: 256 << 20,
            frames: frames::Limits::default(),
        }
    }
}

/// Where each run's instance gets its memory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Instances {
    /// A fresh mapping per run, unmapped when the run ends: wasmtime's
    /// on-demand allocator. Memory is held only while a program runs.
    #[default]
    OnDemand,
    /// `slots` instances' memory reserved once and reused run after run.
    ///
    /// A run waits for a free slot rather than failing. `keep_resident`
    /// bytes of each slot's linear memory stay mapped between runs and are
    /// reset in place, so a reused slot faults no pages back in below that
    /// mark. Each fault in a process with many threads flushes the TLB on
    /// every core the process runs on, which is what bounds `OnDemand` under
    /// load; the cost is up to `slots * keep_resident` of resident memory.
    Pooled {
        /// Instances that may run at once.
        slots: u32,
        /// Bytes of each slot's linear memory kept mapped between runs.
        keep_resident: usize,
    },
}

/// The Python sandbox, compiled once and instantiated per program.
pub struct WasmScript {
    engine: Engine,
    pre: bindings::RunnerPre<Guest>,
    limits: Limits,
    ticking: Arc<AtomicBool>,
    /// The free slots of an [`Instances::Pooled`] sandbox.
    slots: Option<Gate>,
    /// Places for programs executing, as opposed to waiting on a call; see
    /// [`WasmScript::running_at_once`].
    running: Option<Arc<Gate>>,
}

/// A counting semaphore for threads that may block.
struct Gate {
    free: Mutex<u32>,
    freed: Condvar,
}

impl Gate {
    fn new(n: u32) -> Self {
        Self {
            free: Mutex::new(n),
            freed: Condvar::new(),
        }
    }

    fn take(&self) {
        let mut free = self.free.lock().unwrap_or_else(PoisonError::into_inner);
        while *free == 0 {
            free = self
                .freed
                .wait(free)
                .unwrap_or_else(PoisonError::into_inner);
        }
        *free -= 1;
    }

    fn give(&self) {
        *self.free.lock().unwrap_or_else(PoisonError::into_inner) += 1;
        self.freed.notify_one();
    }

    /// Wait for a place; it is given back when the guard drops.
    fn hold(&self) -> Held<'_> {
        self.take();
        Held(self)
    }

    /// Give a held place back until the guard drops, then wait for one.
    fn away(&self) -> Away<'_> {
        self.give();
        Away(self)
    }
}

/// A place, given back on drop. A slot's guard drops after the store that
/// used it, so the pool never hands out more instances than it has.
struct Held<'a>(&'a Gate);

impl Drop for Held<'_> {
    fn drop(&mut self) {
        self.0.give();
    }
}

/// A place given back for a while, taken again on drop.
struct Away<'a>(&'a Gate);

impl Drop for Away<'_> {
    fn drop(&mut self) {
        self.0.take();
    }
}

const TICK: Duration = Duration::from_millis(1);

/// Per component: the guest links a few dozen core instances and a handful
/// of memories and tables. Generous, since a pool sized below them refuses
/// to instantiate.
const CORE_INSTANCES_PER_COMPONENT: u32 = 64;
const MEMORIES_PER_COMPONENT: u32 = 16;
const TABLES_PER_COMPONENT: u32 = 32;

impl WasmScript {
    /// Load the guest component at `path` (built by `make script-guest`),
    /// with [`Instances::OnDemand`].
    ///
    /// Compiling the component takes seconds the first time; wasmtime's
    /// cache, when configured, makes later loads fast.
    ///
    /// # Errors
    ///
    /// When the component cannot be read, compiled or linked.
    pub fn from_file(path: &Path, limits: Limits) -> anyhow::Result<Self> {
        Self::open(path, limits, Instances::OnDemand)
    }

    /// Load the guest component at `path`, allocating instances as
    /// `instances` says.
    ///
    /// # Errors
    ///
    /// When the component cannot be read, compiled or linked, or the pool
    /// cannot be reserved.
    pub fn open(path: &Path, limits: Limits, instances: Instances) -> anyhow::Result<Self> {
        // Polars prints deprecations for casts a program's SQL asked for; the
        // program cannot see them and the host must not print.
        polars_error::set_warning_function(|_, _| {});
        let mut config = Config::new();
        config.epoch_interruption(true);
        let slots = match instances {
            Instances::OnDemand => None,
            Instances::Pooled {
                slots,
                keep_resident,
            } => {
                // Zero slots is a gate nothing ever passes: every run would
                // wait forever rather than fail.
                anyhow::ensure!(slots > 0, "a pool needs at least one slot");
                let per = |each: u32| {
                    slots.checked_mul(each).ok_or_else(|| {
                        anyhow::anyhow!("{slots} slots of {each} each overflow a u32")
                    })
                };
                let mut pool = wasmtime::PoolingAllocationConfig::default();
                pool.total_component_instances(slots)
                    .total_core_instances(per(CORE_INSTANCES_PER_COMPONENT)?)
                    .total_memories(per(MEMORIES_PER_COMPONENT)?)
                    .total_tables(per(TABLES_PER_COMPONENT)?)
                    .total_stacks(slots)
                    .max_memory_size(limits.memory_bytes)
                    .max_core_instances_per_component(CORE_INSTANCES_PER_COMPONENT)
                    .max_memories_per_component(MEMORIES_PER_COMPONENT)
                    .max_tables_per_component(TABLES_PER_COMPONENT)
                    .linear_memory_keep_resident(keep_resident)
                    .table_keep_resident(1 << 20);
                config.allocation_strategy(wasmtime::InstanceAllocationStrategy::Pooling(pool));
                config.memory_reservation(u64::try_from(limits.memory_bytes)?);
                Some(Gate::new(slots))
            }
        };
        if let Ok(cache) = wasmtime::Cache::from_file(None) {
            config.cache(Some(cache));
        }
        let engine = Engine::new(&config)?;
        let component = Component::from_file(&engine, path)?;
        let mut linker = Linker::<Guest>::new(&engine);
        wasmtime_wasi::p2::add_to_linker_sync(&mut linker)?;
        bindings::Runner::add_to_linker::<Guest, HasSelf<Guest>>(&mut linker, |g| g)?;
        let pre = bindings::RunnerPre::new(linker.instantiate_pre(&component)?)?;
        let ticking = Arc::new(AtomicBool::new(true));
        let (ticker, alive) = (engine.clone(), ticking.clone());
        std::thread::Builder::new()
            .name("golem-script-epoch".into())
            .spawn(move || {
                while alive.load(Ordering::Relaxed) {
                    std::thread::sleep(TICK);
                    ticker.increment_epoch();
                }
            })?;
        Ok(Self {
            engine,
            pre,
            limits,
            ticking,
            slots,
            running: None,
        })
    }

    /// Let at most `n` programs execute at once.
    ///
    /// A program gives its place back while a capability call is out to the
    /// session and waits for one when the answer comes back; frames and SQL
    /// run on its place. Slots bound how many programs are resident; this
    /// bounds how many compete for cores, so set it near the core count
    /// when slots are many and programs mostly wait on calls.
    #[must_use]
    pub fn running_at_once(mut self, n: NonZeroU32) -> Self {
        self.running = Some(Arc::new(Gate::new(n.get())));
        self
    }

    fn run_guest(
        &self,
        source: &str,
        capabilities: Vec<String>,
        calls: mpsc::SyncSender<Call>,
    ) -> ScriptRun {
        let _slot = self.slots.as_ref().map(Gate::hold);
        let _running = self.running.as_deref().map(Gate::hold);
        let guest = Guest {
            running: self.running.clone(),
            wasi: WasiCtxBuilder::new().build(),
            table: ResourceTable::new(),
            limits: StoreLimitsBuilder::new()
                .memory_size(self.limits.memory_bytes)
                .instances(64)
                .build(),
            capabilities,
            calls,
            frames: frames::Frames::new(self.limits.frames.clone()),
            started: Instant::now(),
            in_host: Duration::ZERO,
            cpu_started: thread_cpu(),
            in_host_cpu: Duration::ZERO,
            over: None,
            aborted: None,
        };
        let mut store = Store::new(&self.engine, guest);
        store.limiter(|g| &mut g.limits);
        store.set_epoch_deadline(ticks(self.limits.cpu.min(self.limits.wall)));
        let (cpu, wall) = (self.limits.cpu, self.limits.wall);
        store.epoch_deadline_callback(move |mut ctx| {
            let g = ctx.data_mut();
            let elapsed = g.started.elapsed();
            let guest = match (g.cpu_started, thread_cpu()) {
                (Some(start), Some(now)) => now.saturating_sub(start).saturating_sub(g.in_host_cpu),
                _ => elapsed.saturating_sub(g.in_host),
            };
            let why = if guest >= cpu {
                Some(format!(
                    "the program used its {} ms of CPU",
                    cpu.as_millis()
                ))
            } else if elapsed >= wall {
                Some(format!("the program ran past its {} s", wall.as_secs()))
            } else {
                None
            };
            match why {
                Some(why) => {
                    g.over = Some(why.clone());
                    Err(wasmtime::Error::msg(why))
                }
                None => Ok(UpdateDeadline::Continue(ticks(
                    (cpu - guest).min(wall - elapsed),
                ))),
            }
        });
        let ran = self
            .pre
            .instantiate(&mut store)
            .and_then(|runner| runner.call_run(&mut store, source));
        let data = store.data();
        match ran {
            Ok(text) => parse_run(&text),
            Err(trap) => ScriptRun {
                result: Err(match (&data.aborted, &data.over) {
                    (Some(why), _) => format!("aborted: {why}"),
                    (None, Some(why)) => format!("the sandbox stopped the program: {why}"),
                    (None, None) => trap_message(&trap),
                }),
                stdout: String::new(),
            },
        }
    }
}

impl Drop for WasmScript {
    fn drop(&mut self) {
        self.ticking.store(false, Ordering::Relaxed);
    }
}

impl ScriptPort for WasmScript {
    /// Runs the guest on a scoped thread and serves its capability calls on
    /// this one, which holds `host`: the store must own its data, and `host`
    /// is borrowed.
    fn run(&self, source: &str, host: &mut dyn ScriptHost) -> ScriptRun {
        let capabilities = host.capabilities();
        let (calls, requests) = mpsc::sync_channel::<Call>(0);
        std::thread::scope(|scope| {
            let guest = scope.spawn(move || self.run_guest(source, capabilities, calls));
            for call in requests {
                let answer = if call.records {
                    host.records(&call.name, call.args).map(Answer::Records)
                } else {
                    host.call(&call.name, call.args).map(Answer::Value)
                };
                if call.reply.send(answer).is_err() {
                    break;
                }
            }
            guest.join().unwrap_or_else(|_| ScriptRun {
                result: Err("the sandbox panicked".into()),
                stdout: String::new(),
            })
        })
    }
}

/// CPU time the calling thread has run, from the scheduler's accounting.
///
/// `None` where `/proc/thread-self/schedstat` is missing, and the CPU limit
/// falls back to wall time less host calls.
fn thread_cpu() -> Option<Duration> {
    let text = std::fs::read_to_string("/proc/thread-self/schedstat").ok()?;
    let ns = text.split_whitespace().next()?.parse().ok()?;
    Some(Duration::from_nanos(ns))
}

fn ticks(d: Duration) -> u64 {
    u64::try_from(d.as_millis() / TICK.as_millis())
        .unwrap_or(u64::MAX)
        .max(1)
}

fn parse_run(text: &str) -> ScriptRun {
    let Ok(v) = serde_json::from_str::<serde_json::Value>(text) else {
        return ScriptRun {
            result: Err("the program's result was not JSON".into()),
            stdout: String::new(),
        };
    };
    let stdout = v
        .get("stdout")
        .and_then(|s| s.as_str())
        .unwrap_or_default()
        .to_string();
    let result = if v.get("ok").and_then(|b| b.as_bool()) == Some(true) {
        Ok(v.get("value").cloned().unwrap_or(serde_json::Value::Null))
    } else {
        Err(v
            .get("error")
            .and_then(|e| e.as_str())
            .unwrap_or("the program failed")
            .to_string())
    };
    ScriptRun { result, stdout }
}

/// The first line of a trap, without wasmtime's backtrace.
fn trap_message(trap: &wasmtime::Error) -> String {
    let root = trap.root_cause().to_string();
    let line = root.lines().next().unwrap_or("trap").to_string();
    format!("the sandbox stopped the program: {line}")
}

struct Call {
    name: String,
    args: serde_json::Value,
    records: bool,
    reply: mpsc::SyncSender<Result<Answer, ScriptAbort>>,
}

enum Answer {
    Value(serde_json::Value),
    Records(Result<Vec<u8>, String>),
}

/// Everything one instance owns.
struct Guest {
    wasi: WasiCtx,
    table: ResourceTable,
    limits: StoreLimits,
    capabilities: Vec<String>,
    calls: mpsc::SyncSender<Call>,
    frames: frames::Frames,
    started: Instant,
    /// Time spent in host calls, which is not the program's CPU.
    in_host: Duration,
    /// This thread's CPU time when the run started, if the kernel reports it.
    cpu_started: Option<Duration>,
    /// CPU time this thread spent in host calls.
    in_host_cpu: Duration,
    over: Option<String>,
    aborted: Option<String>,
    running: Option<Arc<Gate>>,
}

impl WasiView for Guest {
    fn ctx(&mut self) -> WasiCtxView<'_> {
        WasiCtxView {
            ctx: &mut self.wasi,
            table: &mut self.table,
        }
    }
}

impl Guest {
    fn hosted<T>(&mut self, f: impl FnOnce(&mut Self) -> T) -> T {
        let t = Instant::now();
        let cpu = self.cpu_started.and(thread_cpu());
        let out = f(self);
        self.in_host += t.elapsed();
        if let (Some(before), Some(after)) = (cpu, thread_cpu()) {
            self.in_host_cpu += after.saturating_sub(before);
        }
        out
    }

    fn capability(&mut self, name: String, args: &str, records: bool) -> wasmtime::Result<Answer> {
        let args = serde_json::from_str(args).unwrap_or(serde_json::Value::Null);
        let (reply, answer) = mpsc::sync_channel(1);
        let running = self.running.clone();
        let away = running.as_deref().map(Gate::away);
        let asked = self.calls.send(Call {
            name,
            args,
            records,
            reply,
        });
        let answered = asked.ok().and_then(|()| answer.recv().ok());
        drop(away);
        match answered {
            Some(Ok(answer)) => Ok(answer),
            Some(Err(ScriptAbort(why))) => {
                self.aborted = Some(why.clone());
                Err(wasmtime::Error::msg(format!("aborted: {why}")))
            }
            None => {
                self.aborted = Some("the session stopped serving calls".into());
                Err(wasmtime::Error::msg("host gone"))
            }
        }
    }
}

fn wrong_answer() -> wasmtime::Error {
    wasmtime::Error::msg("the host answered a different call")
}

impl Host for Guest {
    fn capabilities(&mut self) -> wasmtime::Result<Vec<String>> {
        Ok(self.capabilities.clone())
    }

    fn call(&mut self, name: String, args: String) -> wasmtime::Result<String> {
        self.hosted(|g| match g.capability(name, &args, false)? {
            Answer::Value(v) => Ok(v.to_string()),
            Answer::Records(_) => Err(wrong_answer()),
        })
    }

    fn table(&mut self, name: String, args: String) -> wasmtime::Result<String> {
        self.hosted(|g| {
            let text = match g.capability(name, &args, true)? {
                Answer::Records(text) => text,
                Answer::Value(_) => return Err(wrong_answer()),
            };
            Ok(match text.and_then(|t| g.frames.table(&t)) {
                Ok(v) => v,
                Err(e) => serde_json::json!({ "error": e }).to_string(),
            })
        })
    }

    fn fetch(&mut self, request: String) -> wasmtime::Result<String> {
        self.hosted(|g| {
            Ok(match g.frames.fetch(&request) {
                Ok(v) => v,
                Err(e) => serde_json::json!({ "error": e }).to_string(),
            })
        })
    }
}
