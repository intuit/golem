use std::fs;
use std::path::Path;
use std::process::ExitCode;

/// The only crates allowed to link a driver.
///
/// Naming the exceptions rather than the pure crates makes a *new* crate pure
/// by default. The old list worked the other way round and so guarded nothing
/// it had not been told about, which is how `rusqlite` ended up inside the
/// journal port in the first place.
///
/// `golem-<port>` is the abstraction and `golem-<port>-<impl>` is an adapter,
/// so an addition here should be a crate whose name already says so.
const ADAPTERS: &[&str] = &[
    "golem-journal-sqlite",
    "golem-journal-postgres",
    "golem-journal-dynamodb",
    "golem-knowledge-sqlite",
    "golem-knowledge-postgres",
    "golem-context-postgres",
    // The first durable SourceStore; rusqlite is the dependency.
    "golem-source-sqlite",
    "golem-source-postgres",
    // Not a `golem-<port>-<impl>` adapter: the pool, runtime bridge, and
    // schema bootstrap the Postgres adapters share. `sqlx` and `tokio` are
    // the dependency, and one blocking bridge is one place to get it right.
    "golem-postgres",
    // Not a `golem-<port>-<impl>` adapter: there is no SessionPort. It is here
    // because concurrency is a driver dependency like any other, and the
    // reducer it drives must stay free of it.
    "golem-session",
    // The socket edge. `axum` and `tokio` are the dependency; the reason it is
    // a crate of its own rather than part of the session is that a transport
    // picks a wire format and a framing library, and a second transport has to
    // be able to disagree with both.
    "golem-transport-ws",
    // The Langfuse exporter. `reqwest` is the dependency. The session hands
    // it observations through `golem_core::trace::TraceSink` and never waits
    // on it, so the HTTP client stays out of the session and the reducer.
    "golem-trace-langfuse",
];

const BANNED: &[&str] = &["tokio", "sqlx", "reqwest", "rusqlite", "axum", "hyper"];

/// Types that would let a capability ride inside journaled data.
///
/// The dependency wall cannot see this: a `JournalEvent` carrying a closure or
/// an `Arc<dyn JournalPort>` lets the reducer perform IO through its arguments
/// while declaring no dependencies at all. Serde round-trippability is what
/// actually forbids it, so the check is that nothing here stops serializing.
const CAPABILITY_TYPES: &[&str] = &["dyn ", "Box<dyn", "Arc<", "Rc<", "impl Fn", "fn("];

/// Collections whose iteration order depends on a hash seed.
///
/// `State` is folded during replay, so a non-deterministic order means two
/// replicas can diverge without either being wrong. `BTreeMap`/`BTreeSet` are
/// the only acceptable maps in the fold.
const NONDETERMINISTIC: &[&str] = &["HashMap", "HashSet"];

/// Writing to the process's own stdout or stderr.
///
/// A library that prints has picked a transport and a human reader on behalf
/// of every caller. `golem-session` carried a stdio REPL for exactly as long
/// as it took to notice that its other intended caller is a WebSocket service
/// with no screen to print to — the parser returned a display index, which
/// such a caller cannot use and cannot avoid linking.
///
/// So: rendering belongs to whoever owns the output, which is a binary or an
/// example. Both needles catch the `e`-prefixed forms by substring.
const RENDERING: &[&str] = &["print!", "println!"];

/// Reaching the filesystem from the crate that decides.
///
/// `golem-core` holds ports and the engine over them; a file is something an
/// adapter has. The one module that did this was `prompt`, which kept operator
/// prose in a sidecar and so answered "no file to sit beside" by losing the
/// prose — a failure a port cannot have without reporting it.
///
/// `std::path` is not here: composing a path is not touching a disk, and
/// `Dsn::sidecar` builds one so a caller that does have a filesystem can.
///
/// The method needles are there because `std::path` is allowed. `Path` is a
/// pure value type in almost all of its surface, but a handful of its methods
/// go to the disk, and `p.exists()` names neither `std::fs` nor `fs::` — this
/// wall would have waved through the one thing it exists to stop. An aliased
/// or re-exported `fs` still trips the import needles, since the `use` line
/// has to say `std::fs` somewhere.
const FILESYSTEM: &[&str] = &[
    "std::fs",
    "fs::",
    ".exists()",
    ".try_exists()",
    ".canonicalize()",
    ".read_dir()",
    ".metadata()",
    ".symlink_metadata()",
];

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) != Some("check-walls") {
        eprintln!("usage: xtask check-walls");
        return ExitCode::FAILURE;
    }
    let mut failed = false;
    failed |= banned_dependencies();
    failed |= no_capability_carrying_types();
    failed |= no_hashed_collections_in_the_fold();
    failed |= no_rendering_in_libraries();
    failed |= no_filesystem_in_core();
    if failed {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}

/// Every crate that is not a declared adapter must not link a driver.
fn banned_dependencies() -> bool {
    let mut failed = false;
    let Ok(entries) = fs::read_dir("crates") else {
        eprintln!("cannot read crates/");
        return true;
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if ADAPTERS.contains(&name.as_str()) {
            continue;
        }
        let text = fs::read_to_string(entry.path().join("Cargo.toml")).unwrap_or_default();
        let parsed: toml::Value = match toml::from_str(&text) {
            Ok(v) => v,
            Err(_) => continue,
        };
        if let Some(deps) = parsed.get("dependencies").and_then(|d| d.as_table()) {
            for ban in BANNED {
                if deps.contains_key(*ban) {
                    eprintln!(
                        "{name} depends on banned crate {ban} — either it belongs in ADAPTERS \
                         (and should be named golem-<port>-{ban}) or the dependency is a mistake"
                    );
                    failed = true;
                }
            }
        }
    }
    failed
}

/// The journaled vocabulary must stay plain serde data.
fn no_capability_carrying_types() -> bool {
    scan(
        "crates/golem-core/src/types",
        CAPABILITY_TYPES,
        "journaled types must be plain serde data — a type that serializes cannot carry a capability",
    )
}

/// The reducer's folded state must iterate deterministically.
fn no_hashed_collections_in_the_fold() -> bool {
    scan(
        "crates/golem-core/src/reducer",
        NONDETERMINISTIC,
        "State is folded during replay — use BTreeMap/BTreeSet so iteration order cannot diverge",
    )
}

/// No crate under `crates/` may write to stdout or stderr.
///
/// Checked per crate rather than over `crates/` as a whole so that a crate
/// with no sources is reported by [`scan`] rather than passing silently.
fn no_rendering_in_libraries() -> bool {
    let mut failed = false;
    let Ok(entries) = fs::read_dir("crates") else {
        eprintln!("cannot read crates/");
        return true;
    };
    let mut crates: Vec<_> = entries.flatten().map(|e| e.path()).collect();
    crates.sort();
    for path in crates {
        failed |= scan(
            &path.join("src").to_string_lossy(),
            RENDERING,
            "a library that prints has chosen a transport for its callers — \
             render in the binary or example that owns the output",
        );
    }
    failed
}

/// `golem-core` decides; adapters execute. A file is execution.
fn no_filesystem_in_core() -> bool {
    scan(
        "crates/golem-core/src",
        FILESYSTEM,
        "golem-core decides and adapters execute — reach a file through a port, \
         the way `prompt` reaches one through `ContextStore`",
    )
}

/// Report every non-comment line under `dir` containing any of `needles`.
fn scan(dir: &str, needles: &[&str], why: &str) -> bool {
    let mut failed = false;
    let files = rust_files(Path::new(dir));
    // A scan that finds no files passes, which is indistinguishable from a
    // scan that found nothing wrong. The collapse moved both of these paths
    // once already.
    if files.is_empty() {
        eprintln!("{dir}: no Rust files — this check would pass without looking at anything");
        return true;
    }
    for file in files {
        let text = match fs::read_to_string(&file) {
            Ok(t) => t,
            Err(_) => continue,
        };
        for (n, line) in text.lines().enumerate() {
            let code = line.trim_start();
            if code.starts_with("//") {
                continue;
            }
            for needle in needles {
                if code.contains(needle) {
                    eprintln!("{}:{}: found `{}` — {}", file.display(), n + 1, needle, why);
                    failed = true;
                }
            }
        }
    }
    failed
}

fn rust_files(dir: &Path) -> Vec<std::path::PathBuf> {
    let mut out = Vec::new();
    let Ok(entries) = fs::read_dir(dir) else {
        return out;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            out.extend(rust_files(&path));
        } else if path.extension().is_some_and(|e| e == "rs") {
            out.push(path);
        }
    }
    out
}
