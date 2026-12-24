//! The sandbox `run_code` programs run in, loaded once per process.
//!
//! The guest comes from `GOLEM_SCRIPT_GUEST`, or the one `scripts/build-guest.sh`
//! builds, and `GOLEM_SCRIPT_MAX_CALLS` bounds the calls one program may make.
//! `GOLEM_SCRIPT_SLOTS` pools that many instances instead of mapping one per
//! run, keeping `GOLEM_SCRIPT_KEEP_RESIDENT_MIB` (default 8) of each mapped
//! between runs; see `golem_script_wasm::Instances`. `GOLEM_SCRIPT_RUNNING`
//! caps the programs executing at once, apart from those waiting on a call;
//! see `WasmScript::running_at_once`. A process without a guest
//! offers no `run_code` rather than one that always fails.

use std::num::NonZeroU32;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};

use golem_core::executor::{ScriptPort, DEFAULT_MAX_CALLS};
use golem_session::tools::{run_code, Tools};

/// Where `scripts/build-guest.sh` puts the guest.
const BUILT_GUEST: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/target/golem-script/guest.wasm"
);

/// The guest `run_code` and Python hooks run on: `GOLEM_SCRIPT_GUEST`, or
/// the one `scripts/build-guest.sh` builds.
pub fn guest_path() -> PathBuf {
    std::env::var_os("GOLEM_SCRIPT_GUEST").map_or_else(|| PathBuf::from(BUILT_GUEST), PathBuf::from)
}

static PORT: OnceLock<Option<Arc<dyn ScriptPort>>> = OnceLock::new();

/// Load the process's sandbox, or `None` when no guest could be loaded.
///
/// Compiling the guest takes seconds, so a binary calls this once at startup
/// rather than leaving it to the first session, which would stall that
/// session's socket for as long.
pub fn load() -> Option<Arc<dyn ScriptPort>> {
    PORT.get_or_init(|| {
        let path = guest_path();
        let limits = golem_script_wasm::Limits::default();
        let running = number("GOLEM_SCRIPT_RUNNING").and_then(NonZeroU32::new);
        match golem_script_wasm::WasmScript::open(&path, limits, instances()) {
            Ok(script) => {
                let script = match running {
                    Some(n) => script.running_at_once(n),
                    None => script,
                };
                Some(Arc::new(script) as Arc<dyn ScriptPort>)
            }
            Err(e) => {
                eprintln!("golem: run_code is off: {}: {e:#}", path.display());
                None
            }
        }
    })
    .clone()
}

fn number(var: &str) -> Option<u32> {
    std::env::var(var).ok().and_then(|v| v.parse().ok())
}

/// `Pooled` when `GOLEM_SCRIPT_SLOTS` names a slot count, else `OnDemand`.
fn instances() -> golem_script_wasm::Instances {
    pooled(
        number("GOLEM_SCRIPT_SLOTS"),
        number("GOLEM_SCRIPT_KEEP_RESIDENT_MIB"),
    )
}

fn pooled(slots: Option<u32>, keep_resident_mib: Option<u32>) -> golem_script_wasm::Instances {
    match slots {
        Some(slots) if slots > 0 => golem_script_wasm::Instances::Pooled {
            slots,
            keep_resident: (keep_resident_mib.unwrap_or(8) as usize) << 20,
        },
        _ => golem_script_wasm::Instances::OnDemand,
    }
}

/// Register `run_code` over `tools` when [`load`] has loaded a sandbox.
///
/// Call it after the tools a program may call; see [`run_code`].
///
/// # Errors
///
/// When `run_code` is already registered.
pub fn register(tools: &mut Tools) -> anyhow::Result<()> {
    let Some(Some(port)) = PORT.get().cloned() else {
        return Ok(());
    };
    let max_calls = std::env::var("GOLEM_SCRIPT_MAX_CALLS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(DEFAULT_MAX_CALLS);
    run_code(tools, port, max_calls).map_err(anyhow::Error::msg)
}
