//! What every Postgres store adapter needs and none should own.
//!
//! The ports are synchronous; callers may be plain threads, runtime workers,
//! or tasks on a current-thread runtime. Each adapter holds a
//! [`Pg`]: a `sqlx` pool on a small runtime of its own, entered only through
//! [`Pg::block_on`]. [`Pg::ensure_schema`] creates an adapter's tables in a
//! way two processes can run at once, and [`lock`] gives a write the per-key
//! serialization SQLite got from holding one connection.

#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![deny(clippy::unwrap_used, clippy::expect_used)]

pub mod testing;

use std::future::Future;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use golem_core::breaker::{Admit, Breaker, Policy, Refused};
use sqlx::postgres::{PgPool, PgPoolOptions};
use sqlx::PgConnection;
use tokio::runtime::{Handle, Runtime, RuntimeFlavor};

/// Connections per pool. Store calls are short and serialized per key, so a
/// handful covers one process; several processes share one server.
const MAX_CONNECTIONS: u32 = 8;

/// How long to wait for a connection before failing the call.
const ACQUIRE_TIMEOUT: Duration = Duration::from_secs(5);

static POLICY: OnceLock<Policy> = OnceLock::new();

/// Give every pool this process connects from now on a breaker on `policy`
/// instead of [`Policy::default`]. Process-wide because every Postgres store
/// a binary opens reaches the same server, and each one is opened deep in
/// its adapter.
///
/// # Errors
///
/// `policy` back, when a policy was already set or a pool has already
/// connected. Call it once, at startup, before opening any store.
pub fn set_policy(policy: Policy) -> Result<(), Policy> {
    POLICY.set(policy)
}

fn policy() -> Policy {
    *POLICY.get_or_init(Policy::default)
}

/// A connection pool and the runtime that drives it.
///
/// Each handle owns its own pool (up to eight connections) and its own
/// two-worker runtime, so a process that opens several stores holds one pool
/// and runtime per store.
///
/// Cheap to clone: clones share both.
#[derive(Clone)]
pub struct Pg {
    rt: Arc<OwnedRuntime>,
    pool: PgPool,
    /// Whether the server answers. Shared by clones, like the pool.
    breaker: Arc<Breaker>,
}

/// A runtime that shuts down without blocking.
///
/// Dropping a tokio `Runtime` on an async worker panics, and the last handle
/// to a store is often dropped there. `shutdown_background` does not block.
struct OwnedRuntime(Option<Runtime>);

impl Drop for OwnedRuntime {
    fn drop(&mut self) {
        if let Some(rt) = self.0.take() {
            rt.shutdown_background();
        }
    }
}

impl OwnedRuntime {
    fn block_on_with<F, Fut>(&self, make: F) -> Fut::Output
    where
        F: FnOnce() -> Fut + Send,
        Fut: Future,
        Fut::Output: Send,
    {
        let Some(rt) = &self.0 else {
            unreachable!("the runtime is taken only when this is dropped")
        };
        match Handle::try_current() {
            Ok(h) if h.runtime_flavor() == RuntimeFlavor::MultiThread => {
                tokio::task::block_in_place(|| rt.block_on(make()))
            }
            // Tokio forbids block_in_place and nested block_on on a current-thread runtime.
            Ok(_) => std::thread::scope(|s| match s.spawn(|| rt.block_on(make())).join() {
                Ok(out) => out,
                Err(panic) => std::panic::resume_unwind(panic),
            }),
            Err(_) => rt.block_on(make()),
        }
    }

    fn block_on<F>(&self, fut: F) -> F::Output
    where
        F: Future + Send,
        F::Output: Send,
    {
        self.block_on_with(|| fut)
    }
}

impl Pg {
    /// Connect to the server a `postgres://` URL names.
    ///
    /// # Errors
    ///
    /// The driver's message, when the runtime cannot start or no connection
    /// is made within five seconds.
    pub fn connect(url: &str) -> Result<Self, String> {
        let rt = OwnedRuntime(Some(
            tokio::runtime::Builder::new_multi_thread()
                .worker_threads(2)
                .thread_name("golem-pg")
                .enable_all()
                .build()
                .map_err(|e| e.to_string())?,
        ));
        let pool = rt
            .block_on_with(|| {
                PgPoolOptions::new()
                    .max_connections(MAX_CONNECTIONS)
                    .acquire_timeout(ACQUIRE_TIMEOUT)
                    .connect(url)
            })
            .map_err(|e| e.to_string())?;
        let seed = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(1, |d| d.as_nanos() as u64);
        Ok(Self {
            rt: Arc::new(rt),
            pool,
            breaker: Arc::new(Breaker::new("postgres", policy(), seed)),
        })
    }

    /// The pool, for building queries. Run them through [`Pg::block_on`].
    pub fn pool(&self) -> &PgPool {
        &self.pool
    }

    /// Whether a store call may go. Each adapter asks first, so a stopped
    /// server costs a refusal instead of the pool's 5 s acquire timeout.
    /// There is no background probe: the first call after the probe time is
    /// the trial.
    ///
    /// # Errors
    ///
    /// `postgres is down; retrying in Ns`.
    pub fn admit(&self) -> Result<(), String> {
        match self.breaker.admit(Instant::now()) {
            Admit::Go => Ok(()),
            Admit::Refuse { retry_in } => Err(Refused {
                name: "postgres".into(),
                retry_in,
            }
            .to_string()),
        }
    }

    /// Run `fut` on this handle's runtime and return its output.
    ///
    /// | Calling thread | What happens |
    /// |---|---|
    /// | A plain thread, or a `spawn_blocking` thread | Blocks it |
    /// | A multi-threaded runtime's worker | `block_in_place`, then blocks: the worker's other tasks move elsewhere, and this one stalls as a SQLite call would |
    /// | A current-thread runtime | A scoped thread runs the call on this handle's runtime; the caller blocks |
    ///
    /// Each call is recorded in the handle's breaker; see [`Pg::admit`].
    pub fn block_on<F>(&self, fut: F) -> F::Output
    where
        F: Future + Send,
        F::Output: Send,
    {
        let out = self.rt.block_on(fut);
        // A completed query returns its connection to the pool; a connection
        // the server refused, or one that broke mid-call, is closed. So a
        // call that ends with none in the pool could not reach the server,
        // and one that ends with any did, whatever it answered.
        let outcome = if self.pool.size() == 0 {
            Err("no connection to the server")
        } else {
            Ok(())
        };
        self.breaker.record(Instant::now(), outcome);
        out
    }

    /// Run a store's `CREATE … IF NOT EXISTS` batch, once, however many
    /// processes open the database at the same moment.
    ///
    /// `IF NOT EXISTS` is not safe against itself: two sessions can both pass
    /// the check and one fails on the catalog's unique index. The batch runs
    /// in one transaction holding an advisory lock, so openers queue.
    ///
    /// # Errors
    ///
    /// The driver's message, when the batch fails.
    pub fn ensure_schema(&self, ddl: &str) -> Result<(), String> {
        let ddl = ddl.to_owned();
        let pool = self.pool.clone();
        self.rt.block_on_with(move || async move {
            let mut tx = pool.begin().await.map_err(|e| e.to_string())?;
            lock(&mut tx, "golem-schema")
                .await
                .map_err(|e| e.to_string())?;
            sqlx::raw_sql(&ddl)
                .execute(&mut *tx)
                .await
                .map_err(|e| e.to_string())?;
            tx.commit().await.map_err(|e| e.to_string())
        })
    }
}

/// Take a transaction-scoped advisory lock on `key`, released at commit or
/// rollback.
///
/// How a write serializes against other writers of the same session or app
/// across processes, where SQLite relied on one connection's mutex.
///
/// # Errors
///
/// The driver's error.
pub async fn lock(conn: &mut PgConnection, key: &str) -> Result<(), sqlx::Error> {
    sqlx::query("SELECT pg_advisory_xact_lock(hashtextextended($1, 0))")
        .bind(key)
        .execute(conn)
        .await
        .map(|_| ())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    impl Pg {
        /// A handle whose pool connects on first use and gives up after
        /// `acquire`, so a test can point it at nothing and not wait 5 s.
        fn lazy(url: &str, acquire: Duration) -> Result<Self, String> {
            let rt = tokio::runtime::Builder::new_multi_thread()
                .worker_threads(1)
                .enable_all()
                .build()
                .map_err(|e| e.to_string())?;
            let pool = {
                let _entered = rt.enter();
                PgPoolOptions::new()
                    .acquire_timeout(acquire)
                    .connect_lazy(url)
                    .map_err(|e| e.to_string())?
            };
            Ok(Self {
                rt: Arc::new(OwnedRuntime(Some(rt))),
                pool,
                breaker: Arc::new(Breaker::new("postgres", Policy::default(), 1)),
            })
        }
    }

    #[test]
    fn the_policy_is_fixed_once_a_pool_has_read_it() {
        let read = policy();
        assert_eq!(set_policy(Policy::default()), Err(Policy::default()));
        assert_eq!(policy(), read);
    }

    fn nowhere() -> Pg {
        let port = {
            let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            l.local_addr().unwrap().port()
        };
        Pg::lazy(
            &format!("postgres://golem@127.0.0.1:{port}/none"),
            Duration::from_millis(200),
        )
        .unwrap()
    }

    #[test]
    fn a_new_handle_admits() {
        assert_eq!(nowhere().admit(), Ok(()));
    }

    #[test]
    fn three_calls_that_reach_no_server_open_it_and_the_next_is_refused_at_once() {
        let pg = nowhere();
        for _ in 0..3 {
            assert_eq!(pg.admit(), Ok(()));
            assert!(pg
                .block_on(sqlx::query("SELECT 1").execute(pg.pool()))
                .is_err());
        }
        let started = std::time::Instant::now();
        let refused = pg.admit().unwrap_err();
        assert!(
            refused.starts_with("postgres is down; retrying in "),
            "{refused}"
        );
        assert!(started.elapsed() < Duration::from_millis(50), "no wait");
    }
}
