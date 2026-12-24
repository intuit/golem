//! Scratch databases for adapter tests, on the server `GOLEM_TEST_POSTGRES`
//! names.
//!
//! A database per call rather than a schema: an adapter opens by URL, and a
//! URL names a database, so a test exercises exactly what a deployment does.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use crate::Pg;

/// The variable naming a server tests may create and drop databases on.
pub const ENV: &str = "GOLEM_TEST_POSTGRES";

/// The databases one test created, dropped when it drops.
pub struct Scratch {
    admin: Pg,
    base: String,
    made: Mutex<Vec<String>>,
}

impl Scratch {
    /// A scratch area on the server [`ENV`] names, or `None` when it is unset
    /// and the caller should skip.
    ///
    /// # Panics
    ///
    /// When the variable is set and the server cannot be reached. A test told
    /// where Postgres is should fail rather than skip.
    pub fn from_env() -> Option<Self> {
        let base = std::env::var(ENV).ok().filter(|v| !v.trim().is_empty())?;
        let admin = match Pg::connect(&base) {
            Ok(pg) => pg,
            Err(e) => panic!("{ENV} is set but the server is unreachable: {e}"),
        };
        Some(Self {
            admin,
            base,
            made: Mutex::new(Vec::new()),
        })
    }

    /// A URL naming a new, empty database. Each call makes another.
    ///
    /// # Panics
    ///
    /// When the server refuses `CREATE DATABASE`.
    pub fn url(&self) -> String {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let name = format!(
            "golem_test_{}_{}_{}",
            std::process::id(),
            nanos(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        );
        let create = format!("CREATE DATABASE \"{name}\"");
        if let Err(e) = self
            .admin
            .block_on(sqlx::raw_sql(&create).execute(self.admin.pool()))
        {
            panic!("{create}: {e}");
        }
        self.made
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .push(name.clone());
        with_database(&self.base, &name)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let made = std::mem::take(&mut *self.made.lock().unwrap_or_else(|p| p.into_inner()));
        for name in made {
            let drop = format!("DROP DATABASE IF EXISTS \"{name}\" WITH (FORCE)");
            let _ = self
                .admin
                .block_on(sqlx::raw_sql(&drop).execute(self.admin.pool()));
        }
    }
}

/// `url` with its database replaced by `name`. Query parameters are kept.
pub fn with_database(url: &str, name: &str) -> String {
    let (head, query) = match url.split_once('?') {
        Some((head, query)) => (head, Some(query)),
        None => (url, None),
    };
    let authority = head.find("://").map_or(0, |i| i + 3);
    let base = match head[authority..].find('/') {
        Some(i) => &head[..authority + i],
        None => head,
    };
    match query {
        Some(query) => format!("{base}/{name}?{query}"),
        None => format!("{base}/{name}"),
    }
}

fn nanos() -> u128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos())
}

#[cfg(test)]
mod tests {
    use super::with_database;

    #[test]
    fn with_database_swaps_only_the_database() {
        assert_eq!(
            with_database("postgres://u:p@h:5432/postgres", "x"),
            "postgres://u:p@h:5432/x"
        );
        assert_eq!(
            with_database("postgres://u:p@h:5432/postgres?sslmode=disable", "x"),
            "postgres://u:p@h:5432/x?sslmode=disable"
        );
        assert_eq!(with_database("postgres://h", "x"), "postgres://h/x");
    }
}
