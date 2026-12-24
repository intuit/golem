//! Open a source store alongside a session journal.
//!
//! The binary's choice of adapter, from a URL: a sidecar file beside a SQLite
//! `DATABASE_URL` unless `GOLEM_SOURCE_URL` says otherwise. A server journal
//! has no sidecar, so `GOLEM_SOURCE_URL` is required beside one.

use std::sync::Arc;

pub use golem_core::source::*;
use golem_core::types::Dsn;

/// Whichever store this process records into.
pub type AnySource = Arc<dyn SourceStore>;

/// Open the store for `database`, or for `GOLEM_SOURCE_URL` when it is set.
///
/// # Errors
///
/// As [`open_url`].
pub fn open(database: &str) -> anyhow::Result<AnySource> {
    let over = std::env::var("GOLEM_SOURCE_URL").ok();
    open_url(&default_url(database, over.as_deref())?)
}

/// The store URL for journal `database` and override `over`.
///
/// A SQLite file journal gets a sidecar file, never its own file: nothing in
/// this workspace sets a busy timeout, so the store's write lock would make a
/// concurrent journal append fail with `database is locked`.
///
/// # Errors
///
/// A SQLite file path with no sidecar (`..`, or characters outside
/// `[A-Za-z0-9._-]`), rather than quietly sharing the journal's file; and a
/// server journal with no override.
fn default_url(database: &str, over: Option<&str>) -> anyhow::Result<String> {
    if let Some(url) = over.filter(|v| !v.trim().is_empty()) {
        return Ok(url.to_string());
    }
    match Dsn::parse(database) {
        Dsn::SqliteFile(_) => match Dsn::parse(database).sidecar(".source.db") {
            Some(file) => Ok(format!("sqlite:{file}")),
            None => anyhow::bail!(
                "no source-store file can be derived from {database:?}; set GOLEM_SOURCE_URL to a sqlite: URL"
            ),
        },
        Dsn::Remote(_) => anyhow::bail!(
            "GOLEM_SOURCE_URL is required when DATABASE_URL is a server; point it at the source database"
        ),
        Dsn::Memory | Dsn::SqliteMemory => Ok(database.to_string()),
    }
}

/// Open the store `url` names: SQLite for `sqlite:` URLs, Postgres for
/// `postgres://` ones, memory for none.
///
/// # Errors
///
/// The adapter's open error, including a server URL that is not Postgres.
pub fn open_url(url: &str) -> anyhow::Result<AnySource> {
    match Dsn::parse(url) {
        Dsn::SqliteMemory | Dsn::SqliteFile(_) => Ok(Arc::new(golem_source_sqlite::open(url)?)),
        Dsn::Memory => Ok(Arc::new(MemorySource::default())),
        Dsn::Remote(url) => Ok(Arc::new(golem_source_postgres::open(&url)?)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sqlite_urls_open_sqlite_and_servers_go_to_postgres() {
        assert!(open_url("sqlite::memory:").is_ok());
        assert!(open_url("").is_ok(), "no URL is the memory store");
        assert!(
            open_url("mysql://localhost/golem").is_err(),
            "a server that is not Postgres is refused without connecting"
        );
    }

    /// A server journal has no file to keep a sidecar beside, and quietly
    /// pointing the store at the journal's database would mix two retention
    /// policies in one place.
    #[test]
    fn a_server_journal_needs_its_own_source_url() {
        let refused = default_url("postgres://h/golem_journal", None)
            .err()
            .map(|e| e.to_string());
        assert!(
            refused
                .as_deref()
                .is_some_and(|m| m.contains("GOLEM_SOURCE_URL")),
            "{refused:?}"
        );
        assert_eq!(
            default_url(
                "postgres://h/golem_journal",
                Some("postgres://h/golem_source")
            )
            .unwrap(),
            "postgres://h/golem_source"
        );
    }

    /// The store never shares the journal's file by default: nothing sets a
    /// busy timeout, so a store write would lock journal appends out.
    #[test]
    fn the_default_store_is_a_sidecar_of_the_journal_file() {
        let url = |db: &str, over: Option<&str>| default_url(db, over).unwrap();
        assert_eq!(url("sqlite:golem.db", None), "sqlite:golem.db.source.db");
        assert_eq!(
            url("sqlite://data/golem.db", None),
            "sqlite:golem.db.source.db",
            "sidecars land beside the process, as the prompt layers do"
        );
        assert_eq!(url("sqlite::memory:", None), "sqlite::memory:");
        assert_eq!(url("memory", None), "memory");
        assert_eq!(
            url("sqlite:golem.db", Some("sqlite:elsewhere.db")),
            "sqlite:elsewhere.db"
        );
        assert_eq!(
            url("sqlite:golem.db", Some("  ")),
            "sqlite:golem.db.source.db",
            "a blank override is no override"
        );
        let refused = default_url("sqlite:../up/golem.db", None)
            .err()
            .map(|e| e.to_string());
        assert!(
            refused
                .as_deref()
                .is_some_and(|m| m.contains("GOLEM_SOURCE_URL")),
            "a file with no sidecar is refused, never shared: {refused:?}"
        );
    }
}
