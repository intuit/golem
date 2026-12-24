//! Postgres-backed [`SourceStore`]: the record of what a tenant authored,
//! shared by every process that opens the same database.
//!
//! Mirrors `golem-source-sqlite`: each revision stores its whole tree. The
//! compare-and-swap SQLite gets from `BEGIN IMMEDIATE` comes from a
//! transaction-scoped advisory lock per app, so two writers holding one head
//! queue, and the second sees the first's revision.

#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![deny(clippy::unwrap_used, clippy::expect_used)]

use std::collections::BTreeMap;

use golem_core::source::{
    apply, changed_paths, tree_of, AppRef, Change, Expect, Revision, RevisionId, SourceStore,
    StoreError,
};
use golem_core::types::TreeRef;
use golem_postgres::Pg;
use sqlx::PgConnection;

const SCHEMA: &str = r#"
CREATE TABLE IF NOT EXISTS golem_source_revision (
  tenant  TEXT COLLATE "C" NOT NULL,
  app     TEXT COLLATE "C" NOT NULL,
  rev     BIGINT NOT NULL,
  parent  BIGINT,
  tree    TEXT NOT NULL,
  changed TEXT NOT NULL,
  PRIMARY KEY (tenant, app, rev)
);
CREATE TABLE IF NOT EXISTS golem_source_file (
  tenant   TEXT COLLATE "C" NOT NULL,
  app      TEXT COLLATE "C" NOT NULL,
  rev      BIGINT NOT NULL,
  path     TEXT COLLATE "C" NOT NULL,
  contents TEXT NOT NULL,
  PRIMARY KEY (tenant, app, rev, path)
);
"#;

/// A [`SourceStore`] in one Postgres database. Clones share one pool.
#[derive(Clone)]
pub struct PostgresSource {
    pg: Pg,
}

/// Open the store at a `postgres://` URL, creating its tables if needed.
///
/// # Errors
///
/// [`StoreError::Unavailable`] for a URL that is not Postgres (checked before
/// connecting) or a server that cannot be reached; [`StoreError::Failed`]
/// when the tables cannot be created.
pub fn open(url: &str) -> Result<PostgresSource, StoreError> {
    let url = url.trim();
    if !url.starts_with("postgres") {
        return Err(StoreError::Unavailable("not a postgres dsn".to_string()));
    }
    let pg = Pg::connect(url).map_err(StoreError::Unavailable)?;
    pg.ensure_schema(SCHEMA).map_err(StoreError::Failed)?;
    Ok(PostgresSource { pg })
}

fn backend(e: sqlx::Error) -> StoreError {
    StoreError::Failed(e.to_string())
}

/// Tenant ids are `u128`, which a Postgres integer cannot hold. Decimal, as
/// the SQLite store writes it.
fn tenant(app: &AppRef) -> String {
    app.tenant.raw().to_string()
}

fn rev_i64(id: RevisionId) -> Result<i64, StoreError> {
    i64::try_from(id.raw())
        .map_err(|_| StoreError::Failed(format!("revision {} out of range", id.raw())))
}

fn limit_i64(n: usize) -> i64 {
    i64::try_from(n).unwrap_or(i64::MAX)
}

type Row = (i64, Option<i64>, String, String);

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

async fn head_of(conn: &mut PgConnection, app: &AppRef) -> Result<Option<Revision>, StoreError> {
    sqlx::query_as::<_, Row>(
        "SELECT rev, parent, tree, changed FROM golem_source_revision
         WHERE tenant = $1 AND app = $2 ORDER BY rev DESC LIMIT 1",
    )
    .bind(tenant(app))
    .bind(app.app.as_str())
    .fetch_optional(conn)
    .await
    .map_err(backend)?
    .map(revision)
    .transpose()
}

async fn files_after(
    conn: &mut PgConnection,
    app: &AppRef,
    at: RevisionId,
    after: Option<&str>,
    limit: i64,
) -> Result<Vec<(String, String)>, StoreError> {
    let exists = sqlx::query_scalar::<_, i64>(
        "SELECT rev FROM golem_source_revision WHERE tenant = $1 AND app = $2 AND rev = $3",
    )
    .bind(tenant(app))
    .bind(app.app.as_str())
    .bind(rev_i64(at)?)
    .fetch_optional(&mut *conn)
    .await
    .map_err(backend)?;
    if exists.is_none() {
        return Err(StoreError::NoSuchRevision(at));
    }
    sqlx::query_as::<_, (String, String)>(
        "SELECT path, contents FROM golem_source_file
         WHERE tenant = $1 AND app = $2 AND rev = $3 AND ($4::text IS NULL OR path > $4)
         ORDER BY path LIMIT $5",
    )
    .bind(tenant(app))
    .bind(app.app.as_str())
    .bind(rev_i64(at)?)
    .bind(after)
    .bind(limit)
    .fetch_all(conn)
    .await
    .map_err(backend)
}

impl SourceStore for PostgresSource {
    fn head(&self, app: &AppRef) -> Result<Option<Revision>, StoreError> {
        self.pg.admit().map_err(StoreError::Unavailable)?;
        self.pg.block_on(async {
            let mut conn = self.pg.pool().acquire().await.map_err(backend)?;
            head_of(&mut conn, app).await
        })
    }

    fn files(&self, app: &AppRef, at: RevisionId) -> Result<BTreeMap<String, String>, StoreError> {
        self.pg.admit().map_err(StoreError::Unavailable)?;
        self.pg.block_on(async {
            let mut conn = self.pg.pool().acquire().await.map_err(backend)?;
            Ok(files_after(&mut conn, app, at, None, i64::MAX)
                .await?
                .into_iter()
                .collect())
        })
    }

    fn write(
        &self,
        app: &AppRef,
        expect: Expect,
        changes: &[Change],
    ) -> Result<Revision, StoreError> {
        self.pg.admit().map_err(StoreError::Unavailable)?;
        if changes.is_empty() {
            return Err(StoreError::Failed(
                "a revision changes at least one path".to_string(),
            ));
        }
        self.pg.block_on(async {
            let mut tx = self.pg.pool().begin().await.map_err(backend)?;
            let key = format!("source/{}/{}", tenant(app), app.app.as_str());
            golem_postgres::lock(&mut tx, &key).await.map_err(backend)?;
            let head = head_of(&mut tx, app).await?.map(|r| r.id);
            if let Expect::Head(want) = expect {
                if want != head {
                    return Err(StoreError::Conflict { head });
                }
            }
            let mut files: BTreeMap<String, String> = match head {
                Some(id) => files_after(&mut tx, app, id, None, i64::MAX)
                    .await?
                    .into_iter()
                    .collect(),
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
            sqlx::query(
                "INSERT INTO golem_source_revision (tenant, app, rev, parent, tree, changed)
                 VALUES ($1, $2, $3, $4, $5, $6)",
            )
            .bind(tenant(app))
            .bind(app.app.as_str())
            .bind(rev_i64(id)?)
            .bind(head.map(rev_i64).transpose()?)
            .bind(written.tree.as_str())
            .bind(
                serde_json::to_string(&written.changed)
                    .map_err(|e| StoreError::Failed(e.to_string()))?,
            )
            .execute(&mut *tx)
            .await
            .map_err(backend)?;
            for (path, contents) in &files {
                sqlx::query(
                    "INSERT INTO golem_source_file (tenant, app, rev, path, contents)
                     VALUES ($1, $2, $3, $4, $5)",
                )
                .bind(tenant(app))
                .bind(app.app.as_str())
                .bind(rev_i64(id)?)
                .bind(path)
                .bind(contents)
                .execute(&mut *tx)
                .await
                .map_err(backend)?;
            }
            tx.commit().await.map_err(backend)?;
            Ok(written)
        })
    }

    fn revisions(&self, app: &AppRef) -> Result<Vec<Revision>, StoreError> {
        self.pg.admit().map_err(StoreError::Unavailable)?;
        let rows = self
            .pg
            .block_on(
                sqlx::query_as::<_, Row>(
                    "SELECT rev, parent, tree, changed FROM golem_source_revision
                     WHERE tenant = $1 AND app = $2 ORDER BY rev ASC",
                )
                .bind(tenant(app))
                .bind(app.app.as_str())
                .fetch_all(self.pg.pool()),
            )
            .map_err(backend)?;
        rows.into_iter().map(revision).collect()
    }

    fn revisions_page(
        &self,
        app: &AppRef,
        before: Option<RevisionId>,
        limit: usize,
    ) -> Result<Vec<Revision>, StoreError> {
        self.pg.admit().map_err(StoreError::Unavailable)?;
        let before = match before {
            Some(id) => rev_i64(id)?,
            None => i64::MAX,
        };
        let rows = self
            .pg
            .block_on(
                sqlx::query_as::<_, Row>(
                    "SELECT rev, parent, tree, changed FROM golem_source_revision
                     WHERE tenant = $1 AND app = $2 AND rev < $3
                     ORDER BY rev DESC LIMIT $4",
                )
                .bind(tenant(app))
                .bind(app.app.as_str())
                .bind(before)
                .bind(limit_i64(limit))
                .fetch_all(self.pg.pool()),
            )
            .map_err(backend)?;
        rows.into_iter().map(revision).collect()
    }

    fn files_page(
        &self,
        app: &AppRef,
        at: RevisionId,
        after: Option<&str>,
        limit: usize,
    ) -> Result<Vec<(String, String)>, StoreError> {
        self.pg.admit().map_err(StoreError::Unavailable)?;
        self.pg.block_on(async {
            let mut conn = self.pg.pool().acquire().await.map_err(backend)?;
            files_after(&mut conn, app, at, after, limit_i64(limit)).await
        })
    }
}
