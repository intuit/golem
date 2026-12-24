//! SQLite-backed [`SourceStore`]: the first durable record of what a tenant
//! authored.
//!
//! Each revision stores its whole tree. Apps are tens of small files, so a
//! copy per revision costs less than the bookkeeping content addressing would
//! need, and a revision reads back with one query.

use std::collections::BTreeMap;
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

use golem_core::source::{
    apply, changed_paths, tree_of, AppRef, Change, Expect, Revision, RevisionId, SourceStore,
    StoreError,
};
use golem_core::types::{Dsn, TreeRef};
use rusqlite::{params, Connection, OptionalExtension, TransactionBehavior};

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS golem_source_revision (
    tenant  TEXT    NOT NULL,
    app     TEXT    NOT NULL,
    rev     INTEGER NOT NULL,
    parent  INTEGER,
    tree    TEXT    NOT NULL,
    changed TEXT    NOT NULL,
    PRIMARY KEY (tenant, app, rev)
);
CREATE TABLE IF NOT EXISTS golem_source_file (
    tenant   TEXT    NOT NULL,
    app      TEXT    NOT NULL,
    rev      INTEGER NOT NULL,
    path     TEXT    NOT NULL,
    contents TEXT    NOT NULL,
    PRIMARY KEY (tenant, app, rev, path)
);
";

/// A [`SourceStore`] in one SQLite database.
pub struct SqliteSource {
    conn: Mutex<Connection>,
}

/// Open or create a SQLite source store. See [`SqliteSource::open`].
///
/// # Errors
///
/// As [`SqliteSource::open`].
pub fn open(url: &str) -> Result<SqliteSource, StoreError> {
    SqliteSource::open(url)
}

impl SqliteSource {
    /// Open or create the store at `url` (`sqlite:path` or `sqlite::memory:`).
    ///
    /// # Errors
    ///
    /// [`StoreError::Unavailable`] for a URL that is not SQLite, and
    /// [`StoreError::Failed`] when the file cannot be opened or migrated.
    pub fn open(url: &str) -> Result<Self, StoreError> {
        let conn = match Dsn::parse(url) {
            Dsn::SqliteMemory => Connection::open_in_memory(),
            Dsn::SqliteFile(path) => Connection::open(path),
            Dsn::Memory => return Err(StoreError::Unavailable("empty sqlite path".to_string())),
            Dsn::Remote(_) => return Err(StoreError::Unavailable("not a sqlite dsn".to_string())),
        }
        .map_err(backend)?;
        // A second process holding the write lock is a wait, not a failure:
        // `BEGIN IMMEDIATE` below queues behind it for this long.
        conn.busy_timeout(Duration::from_secs(5)).map_err(backend)?;
        // No `journal_mode` pragma: a file shared with the journal keeps the
        // journal's mode, which `golem-journal-sqlite`'s `tune` insists on.
        conn.execute_batch(SCHEMA).map_err(backend)?;
        Ok(Self {
            conn: Mutex::new(conn),
        })
    }

    fn conn(&self) -> Result<MutexGuard<'_, Connection>, StoreError> {
        self.conn
            .lock()
            .map_err(|_| StoreError::Failed("source connection lock poisoned".to_string()))
    }
}

fn backend(e: rusqlite::Error) -> StoreError {
    StoreError::Failed(e.to_string())
}

/// Tenant ids are `u128`, which an SQLite integer cannot hold.
fn tenant(app: &AppRef) -> String {
    app.tenant.raw().to_string()
}

fn rev_i64(id: RevisionId) -> Result<i64, StoreError> {
    i64::try_from(id.raw())
        .map_err(|_| StoreError::Failed(format!("revision {} out of range", id.raw())))
}

type Row = (i64, Option<i64>, String, String);

fn read_row(r: &rusqlite::Row<'_>) -> rusqlite::Result<Row> {
    Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?))
}

fn revision((rev, parent, tree, changed): Row) -> Result<Revision, StoreError> {
    let id = |n: i64| {
        u64::try_from(n)
            .map(RevisionId::from_raw)
            .map_err(|_| StoreError::Failed(format!("negative revision {n}")))
    };
    Ok(Revision {
        id: id(rev)?,
        parent: parent.map(id).transpose()?,
        tree: TreeRef::new(tree),
        changed: serde_json::from_str(&changed).map_err(|e| StoreError::Failed(e.to_string()))?,
    })
}

fn head_of(conn: &Connection, app: &AppRef) -> Result<Option<Revision>, StoreError> {
    conn.query_row(
        "SELECT rev, parent, tree, changed FROM golem_source_revision
         WHERE tenant = ?1 AND app = ?2 ORDER BY rev DESC LIMIT 1",
        params![tenant(app), app.app.as_str()],
        read_row,
    )
    .optional()
    .map_err(backend)?
    .map(revision)
    .transpose()
}

fn files_at(
    conn: &Connection,
    app: &AppRef,
    at: RevisionId,
) -> Result<BTreeMap<String, String>, StoreError> {
    let exists: Option<i64> = conn
        .query_row(
            "SELECT rev FROM golem_source_revision WHERE tenant = ?1 AND app = ?2 AND rev = ?3",
            params![tenant(app), app.app.as_str(), rev_i64(at)?],
            |r| r.get(0),
        )
        .optional()
        .map_err(backend)?;
    if exists.is_none() {
        return Err(StoreError::NoSuchRevision(at));
    }
    let mut stmt = conn
        .prepare("SELECT path, contents FROM golem_source_file WHERE tenant = ?1 AND app = ?2 AND rev = ?3")
        .map_err(backend)?;
    let rows = stmt
        .query_map(params![tenant(app), app.app.as_str(), rev_i64(at)?], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
        })
        .map_err(backend)?;
    rows.collect::<Result<BTreeMap<_, _>, _>>().map_err(backend)
}

impl SourceStore for SqliteSource {
    fn head(&self, app: &AppRef) -> Result<Option<Revision>, StoreError> {
        let conn = self.conn()?;
        head_of(&conn, app)
    }

    fn files(&self, app: &AppRef, at: RevisionId) -> Result<BTreeMap<String, String>, StoreError> {
        let conn = self.conn()?;
        files_at(&conn, app, at)
    }

    fn write(
        &self,
        app: &AppRef,
        expect: Expect,
        changes: &[Change],
    ) -> Result<Revision, StoreError> {
        if changes.is_empty() {
            return Err(StoreError::Failed(
                "a revision changes at least one path".to_string(),
            ));
        }
        let mut conn = self.conn()?;
        // IMMEDIATE takes the database's write lock before the head is read,
        // so two processes cannot both read head N and both write N + 1. A
        // deferred transaction would read under a shared lock and find out at
        // the INSERT — after deciding the compare-and-swap had passed.
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(backend)?;
        let head = head_of(&tx, app)?.map(|r| r.id);
        if let Expect::Head(want) = expect {
            if want != head {
                return Err(StoreError::Conflict { head });
            }
        }
        let mut files = match head {
            Some(id) => files_at(&tx, app, id)?,
            None => BTreeMap::new(),
        };
        apply(&mut files, changes);
        let id = RevisionId::from_raw(head.map_or(1, |h| h.raw() + 1));
        let written = Revision {
            id,
            parent: head,
            tree: tree_of(&files),
            changed: changed_paths(changes),
        };
        tx.execute(
            "INSERT INTO golem_source_revision (tenant, app, rev, parent, tree, changed)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![
                tenant(app),
                app.app.as_str(),
                rev_i64(id)?,
                head.map(rev_i64).transpose()?,
                written.tree.as_str(),
                serde_json::to_string(&written.changed)
                    .map_err(|e| StoreError::Failed(e.to_string()))?,
            ],
        )
        .map_err(backend)?;
        {
            let mut put = tx
                .prepare(
                    "INSERT INTO golem_source_file (tenant, app, rev, path, contents)
                     VALUES (?1, ?2, ?3, ?4, ?5)",
                )
                .map_err(backend)?;
            for (path, contents) in &files {
                put.execute(params![
                    tenant(app),
                    app.app.as_str(),
                    rev_i64(id)?,
                    path,
                    contents
                ])
                .map_err(backend)?;
            }
        }
        tx.commit().map_err(backend)?;
        Ok(written)
    }

    fn revisions(&self, app: &AppRef) -> Result<Vec<Revision>, StoreError> {
        let conn = self.conn()?;
        let mut stmt = conn
            .prepare(
                "SELECT rev, parent, tree, changed FROM golem_source_revision
                 WHERE tenant = ?1 AND app = ?2 ORDER BY rev ASC",
            )
            .map_err(backend)?;
        let rows = stmt
            .query_map(params![tenant(app), app.app.as_str()], read_row)
            .map_err(backend)?;
        rows.map(|r| r.map_err(backend).and_then(revision))
            .collect()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use std::time::{SystemTime, UNIX_EPOCH};

    use golem_core::source::{
        conformance, AppRef, Change, Expect, RevisionId, SourceStore, StoreError,
    };
    use golem_core::types::{AppId, TenantId};

    use super::*;

    fn temp_db() -> String {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("golem-source-{}-{nanos}.db", std::process::id()));
        format!("sqlite:{}", path.display())
    }

    fn shop() -> AppRef {
        AppRef {
            tenant: TenantId::from_raw(1),
            app: AppId::parse("shop").unwrap(),
        }
    }

    fn put(path: &str, contents: &str) -> Change {
        Change::Put {
            path: path.to_string(),
            contents: contents.to_string(),
        }
    }

    #[test]
    fn meets_the_source_store_contract() {
        conformance::suite(|| SqliteSource::open("sqlite::memory:").unwrap());
    }

    /// Two processes on one file, which is the race the CAS exists for: one
    /// `Mutex` per connection cannot see the other connection's writer.
    #[test]
    fn two_connections_to_one_file_race_on_the_head() {
        let url = temp_db();
        let a = SqliteSource::open(&url).unwrap();
        let b = SqliteSource::open(&url).unwrap();
        assert_eq!(a.head(&shop()).unwrap(), None);
        assert_eq!(b.head(&shop()).unwrap(), None);
        a.write(&shop(), Expect::Head(None), &[put("a", "first")])
            .unwrap();
        assert_eq!(
            b.write(&shop(), Expect::Head(None), &[put("a", "second")]),
            Err(StoreError::Conflict {
                head: Some(RevisionId::from_raw(1))
            })
        );
        assert_eq!(
            b.files(&shop(), RevisionId::from_raw(1)).unwrap()["a"],
            "first"
        );
    }

    #[test]
    fn revisions_survive_reopening() {
        let url = temp_db();
        let written = SqliteSource::open(&url)
            .unwrap()
            .write(&shop(), Expect::Any, &[put("page.yaml", "shell: []")])
            .unwrap();
        let reopened = SqliteSource::open(&url).unwrap();
        assert_eq!(reopened.head(&shop()).unwrap(), Some(written.clone()));
        assert_eq!(reopened.revisions(&shop()).unwrap(), vec![written]);
    }

    #[test]
    fn a_server_url_is_refused_not_opened() {
        assert!(matches!(
            SqliteSource::open("postgres://localhost/golem"),
            Err(StoreError::Unavailable(_))
        ));
    }
}
