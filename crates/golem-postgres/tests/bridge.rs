//! The bridge from a synchronous port to the pool, on every kind of thread a
//! caller might be on.

#![allow(clippy::unwrap_used)]

use golem_postgres::testing::{Scratch, ENV};
use golem_postgres::Pg;

fn scratch() -> Option<Scratch> {
    let s = Scratch::from_env();
    if s.is_none() {
        eprintln!("{ENV} is not set; skipping");
    }
    s
}

fn count(pg: &Pg) -> i64 {
    pg.block_on(sqlx::query_scalar::<_, i64>("SELECT COUNT(*) FROM t").fetch_one(pg.pool()))
        .unwrap()
}

#[test]
fn a_store_call_works_from_every_kind_of_thread() {
    let Some(s) = scratch() else { return };
    let pg = Pg::connect(&s.url()).unwrap();
    pg.ensure_schema("CREATE TABLE IF NOT EXISTS t (id BIGINT); INSERT INTO t VALUES (1);")
        .unwrap();
    assert_eq!(count(&pg), 1, "a plain thread");

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    let on_runtime = pg.clone();
    let (blocking, worker) = rt.block_on(async move {
        let moved = on_runtime.clone();
        let blocking = tokio::task::spawn_blocking(move || count(&moved))
            .await
            .unwrap();
        (blocking, count(&on_runtime))
    });
    assert_eq!(blocking, 1, "a spawn_blocking thread");
    assert_eq!(
        worker, 1,
        "a multi-threaded runtime's worker, via block_in_place"
    );
}

/// Dropping a tokio `Runtime` on an async worker panics. The last `Pg` handle
/// is routinely dropped there — the application state is torn down on its runtime.
#[test]
fn the_last_handle_may_drop_on_an_async_worker() {
    let Some(s) = scratch() else { return };
    let pg = Pg::connect(&s.url()).unwrap();
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async move { drop(pg) });
}

/// A current-thread application runtime (often
/// with a `LocalSet`) and calls stores synchronously from there.
#[test]
fn a_store_call_works_inside_a_current_thread_runtime() {
    let Some(s) = scratch() else { return };
    let pg = Pg::connect(&s.url()).unwrap();
    pg.ensure_schema("CREATE TABLE IF NOT EXISTS t (id BIGINT); INSERT INTO t VALUES (1);")
        .unwrap();

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let on_rt = pg.clone();
    let direct = rt.block_on(async move { count(&on_rt) });
    assert_eq!(direct, 1, "a current-thread runtime worker");

    let local = tokio::task::LocalSet::new();
    let on_local = pg.clone();
    let via_local = local.block_on(&rt, async move { count(&on_local) });
    assert_eq!(via_local, 1, "a LocalSet on a current-thread runtime");
}

/// `CREATE TABLE IF NOT EXISTS` races itself: two sessions can both pass the
/// check, and one fails on the catalog's unique index.
#[test]
fn processes_opening_one_database_at_once_do_not_race_on_the_schema() {
    let Some(s) = scratch() else { return };
    let url = s.url();
    let ddl = "CREATE TABLE IF NOT EXISTS raced (id BIGINT PRIMARY KEY);
               CREATE INDEX IF NOT EXISTS raced_id ON raced (id);";
    let opened: Vec<_> = (0..8)
        .map(|_| {
            let url = url.clone();
            std::thread::spawn(move || Pg::connect(&url).unwrap().ensure_schema(ddl))
        })
        .collect();
    for handle in opened {
        handle.join().unwrap().unwrap();
    }
}

#[test]
fn an_error_the_server_answered_does_not_open_the_breaker() {
    let Some(s) = scratch() else { return };
    let pg = Pg::connect(&s.url()).unwrap();
    for _ in 0..5 {
        assert!(pg
            .block_on(sqlx::query("SELEC 1").execute(pg.pool()))
            .is_err());
    }
    assert_eq!(pg.admit(), Ok(()), "a syntax error is an answer");
}
