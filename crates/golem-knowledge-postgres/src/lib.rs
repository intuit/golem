//! Durable knowledge backed by Postgres.
//!
//! Mirrors `golem-knowledge-sqlite` and shares the journal's database: the
//! tables are namespaced, so one database is one thing to back up. The same
//! rule about regulated bytes holds — personal entries should arrive as
//! [`Payload::Ref`], with the bytes in the journal's ref store — and the same
//! org ceiling is enforced here.
//!
//! SQLite orders a scope by `rowid`, which its upsert keeps. Postgres has no
//! rowid, so each table carries an `ord` sequence the upsert leaves alone: a
//! re-harvested topic keeps its place and a recalled set keeps its bytes.

#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![deny(clippy::unwrap_used, clippy::expect_used)]

use golem_core::knowledge::{
    rank, Edge, Entry, EntryId, Expiry, KnowledgeError, KnowledgePort, Recalled, UnixMillis,
};
use golem_core::types::{Class, Payload, SubjectId, TenantId};
use golem_postgres::Pg;
use sqlx::PgConnection;

const PERSONAL: &str = "p";
const ORG: &str = "o";
/// Org rows carry no subject; subjects are 32-hex, so this cannot collide.
const NO_SUBJECT: &str = "";

const SCHEMA: &str = r#"
CREATE TABLE IF NOT EXISTS golem_knowledge_entry (
  ord        BIGSERIAL,
  tenant     TEXT COLLATE "C" NOT NULL,
  scope      TEXT NOT NULL,
  subject    TEXT COLLATE "C" NOT NULL,
  entry_id   TEXT COLLATE "C" NOT NULL,
  kind       TEXT NOT NULL,
  label      TEXT NOT NULL,
  body       TEXT NOT NULL,
  written_at BIGINT NOT NULL DEFAULT 0,
  PRIMARY KEY (tenant, scope, subject, entry_id)
);
CREATE TABLE IF NOT EXISTS golem_knowledge_edge (
  ord     BIGSERIAL,
  tenant  TEXT COLLATE "C" NOT NULL,
  scope   TEXT NOT NULL,
  subject TEXT COLLATE "C" NOT NULL,
  from_id TEXT COLLATE "C" NOT NULL,
  rel     TEXT NOT NULL,
  to_id   TEXT COLLATE "C" NOT NULL,
  PRIMARY KEY (tenant, scope, subject, from_id, rel, to_id)
);
"#;

/// Upsert rather than insert, so re-harvesting a topic keeps its `ord` and
/// therefore its place in a recalled set.
const UPSERT_ENTRY: &str = "INSERT INTO golem_knowledge_entry
     (tenant, scope, subject, entry_id, kind, label, body, written_at)
     VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
     ON CONFLICT (tenant, scope, subject, entry_id)
     DO UPDATE SET kind = excluded.kind, label = excluded.label, body = excluded.body,
                   written_at = excluded.written_at";

const INSERT_EDGE: &str = "INSERT INTO golem_knowledge_edge
     (tenant, scope, subject, from_id, rel, to_id) VALUES ($1, $2, $3, $4, $5, $6)
     ON CONFLICT DO NOTHING";

/// Durable knowledge shared by every process on one database. Clones share
/// one pool.
#[derive(Clone)]
pub struct PostgresKnowledge {
    pg: Pg,
}

/// Open knowledge at a `postgres://` URL, creating its tables if needed.
/// Safe to point at the journal's database.
///
/// # Errors
///
/// [`KnowledgeError::Backend`] for a URL that is not Postgres (checked before
/// connecting), a server that cannot be reached, or tables that cannot be
/// created.
pub fn open(url: &str) -> Result<PostgresKnowledge, KnowledgeError> {
    let url = url.trim();
    if !url.starts_with("postgres") {
        return Err(KnowledgeError::Backend("not a postgres dsn".to_string()));
    }
    let pg = Pg::connect(url).map_err(KnowledgeError::Backend)?;
    pg.ensure_schema(SCHEMA).map_err(KnowledgeError::Backend)?;
    Ok(PostgresKnowledge { pg })
}

fn backend<E: std::fmt::Display>(e: E) -> KnowledgeError {
    KnowledgeError::Backend(e.to_string())
}

fn hex(v: u128) -> String {
    format!("{v:032x}")
}

fn to_sql_millis(t: UnixMillis) -> i64 {
    i64::try_from(t.raw()).unwrap_or(i64::MAX)
}

fn from_sql_millis(v: i64) -> UnixMillis {
    UnixMillis::from_raw(u64::try_from(v).unwrap_or(0))
}

fn encode_body(p: &Payload) -> Result<String, KnowledgeError> {
    serde_json::to_string(p).map_err(backend)
}

fn decode_body(s: &str) -> Result<Payload, KnowledgeError> {
    serde_json::from_str(s).map_err(backend)
}

async fn read_entries(
    conn: &mut PgConnection,
    tenant: &str,
    scope: &str,
    subject: &str,
) -> Result<Vec<Entry>, KnowledgeError> {
    let rows = sqlx::query_as::<_, (String, String, String, i64)>(
        "SELECT kind, label, body, written_at FROM golem_knowledge_entry
         WHERE tenant = $1 AND scope = $2 AND subject = $3 ORDER BY ord",
    )
    .bind(tenant)
    .bind(scope)
    .bind(subject)
    .fetch_all(conn)
    .await
    .map_err(backend)?;
    rows.into_iter()
        .map(|(kind, label, body, written_at)| {
            Ok(Entry {
                kind,
                label,
                body: decode_body(&body)?,
                written_at: from_sql_millis(written_at),
                scope: if scope == ORG {
                    golem_core::knowledge::EntryScope::Org
                } else {
                    golem_core::knowledge::EntryScope::Personal
                },
            })
        })
        .collect()
}

async fn read_edges(
    conn: &mut PgConnection,
    tenant: &str,
    scope: &str,
    subject: &str,
) -> Result<Vec<Edge>, KnowledgeError> {
    let rows = sqlx::query_as::<_, (String, String, String)>(
        "SELECT from_id, rel, to_id FROM golem_knowledge_edge
         WHERE tenant = $1 AND scope = $2 AND subject = $3 ORDER BY ord",
    )
    .bind(tenant)
    .bind(scope)
    .bind(subject)
    .fetch_all(conn)
    .await
    .map_err(backend)?;
    Ok(rows
        .into_iter()
        .map(|(from, rel, to)| Edge {
            from: EntryId::from_raw(from),
            rel,
            to: EntryId::from_raw(to),
        })
        .collect())
}

async fn entry_exists(
    conn: &mut PgConnection,
    tenant: &str,
    scope: &str,
    subject: &str,
    id: &EntryId,
) -> Result<bool, KnowledgeError> {
    let n = sqlx::query_scalar::<_, i64>(
        "SELECT COUNT(*) FROM golem_knowledge_entry
         WHERE tenant = $1 AND scope = $2 AND subject = $3 AND entry_id = $4",
    )
    .bind(tenant)
    .bind(scope)
    .bind(subject)
    .bind(id.as_str())
    .fetch_one(conn)
    .await
    .map_err(backend)?;
    Ok(n > 0)
}

async fn upsert(
    conn: &mut PgConnection,
    tenant: &str,
    scope: &str,
    subject: &str,
    e: &Entry,
) -> Result<(), KnowledgeError> {
    sqlx::query(UPSERT_ENTRY)
        .bind(tenant)
        .bind(scope)
        .bind(subject)
        .bind(e.id().as_str())
        .bind(&e.kind)
        .bind(&e.label)
        .bind(encode_body(&e.body)?)
        .bind(to_sql_millis(e.written_at))
        .execute(conn)
        .await
        .map(|_| ())
        .map_err(backend)
}

async fn insert_edge(
    conn: &mut PgConnection,
    tenant: &str,
    scope: &str,
    subject: &str,
    e: &Edge,
) -> Result<(), KnowledgeError> {
    sqlx::query(INSERT_EDGE)
        .bind(tenant)
        .bind(scope)
        .bind(subject)
        .bind(e.from.as_str())
        .bind(&e.rel)
        .bind(e.to.as_str())
        .execute(conn)
        .await
        .map(|_| ())
        .map_err(backend)
}

impl KnowledgePort for PostgresKnowledge {
    fn recall(&self, tenant: TenantId, subject: SubjectId) -> Result<Recalled, KnowledgeError> {
        self.pg.admit().map_err(KnowledgeError::Backend)?;
        let (t, s) = (hex(tenant.raw()), hex(subject.raw()));
        self.pg.block_on(async {
            let mut conn = self.pg.pool().acquire().await.map_err(backend)?;
            let mut entries = read_entries(&mut conn, &t, ORG, NO_SUBJECT).await?;
            entries.extend(read_entries(&mut conn, &t, PERSONAL, &s).await?);
            let mut edges = read_edges(&mut conn, &t, ORG, NO_SUBJECT).await?;
            edges.extend(read_edges(&mut conn, &t, PERSONAL, &s).await?);
            Ok(Recalled { entries, edges })
        })
    }

    fn harvest_personal(
        &self,
        tenant: TenantId,
        subject: SubjectId,
        entries: Vec<Entry>,
    ) -> Result<(), KnowledgeError> {
        self.pg.admit().map_err(KnowledgeError::Backend)?;
        let (t, s) = (hex(tenant.raw()), hex(subject.raw()));
        self.pg.block_on(async {
            let mut tx = self.pg.pool().begin().await.map_err(backend)?;
            for e in &entries {
                upsert(&mut tx, &t, PERSONAL, &s, e).await?;
            }
            tx.commit().await.map_err(backend)
        })
    }

    fn relate_personal(
        &self,
        tenant: TenantId,
        subject: SubjectId,
        edges: Vec<Edge>,
    ) -> Result<(), KnowledgeError> {
        self.pg.admit().map_err(KnowledgeError::Backend)?;
        let (t, s) = (hex(tenant.raw()), hex(subject.raw()));
        self.pg.block_on(async {
            let mut tx = self.pg.pool().begin().await.map_err(backend)?;
            for e in &edges {
                for id in [&e.from, &e.to] {
                    let visible = entry_exists(&mut tx, &t, PERSONAL, &s, id).await?
                        || entry_exists(&mut tx, &t, ORG, NO_SUBJECT, id).await?;
                    if !visible {
                        return Err(KnowledgeError::DanglingEdge { id: id.clone() });
                    }
                }
            }
            for e in &edges {
                insert_edge(&mut tx, &t, PERSONAL, &s, e).await?;
            }
            tx.commit().await.map_err(backend)
        })
    }

    fn put_org(&self, tenant: TenantId, entries: Vec<Entry>) -> Result<(), KnowledgeError> {
        self.pg.admit().map_err(KnowledgeError::Backend)?;
        for e in &entries {
            if e.class() != Class::Operational {
                return Err(KnowledgeError::OrgClassRefused { class: e.class() });
            }
        }
        let t = hex(tenant.raw());
        self.pg.block_on(async {
            let mut tx = self.pg.pool().begin().await.map_err(backend)?;
            for e in &entries {
                upsert(&mut tx, &t, ORG, NO_SUBJECT, e).await?;
            }
            tx.commit().await.map_err(backend)
        })
    }

    fn relate_org(&self, tenant: TenantId, edges: Vec<Edge>) -> Result<(), KnowledgeError> {
        self.pg.admit().map_err(KnowledgeError::Backend)?;
        let t = hex(tenant.raw());
        self.pg.block_on(async {
            let mut tx = self.pg.pool().begin().await.map_err(backend)?;
            for e in &edges {
                for id in [&e.from, &e.to] {
                    if entry_exists(&mut tx, &t, ORG, NO_SUBJECT, id).await? {
                        continue;
                    }
                    // Name the leak separately from the typo: "exists but is
                    // personal" is something the caller needs to hear about.
                    let personal = sqlx::query_scalar::<_, i64>(
                        "SELECT COUNT(*) FROM golem_knowledge_entry
                         WHERE tenant = $1 AND scope = $2 AND entry_id = $3",
                    )
                    .bind(&t)
                    .bind(PERSONAL)
                    .bind(id.as_str())
                    .fetch_one(&mut *tx)
                    .await
                    .map_err(backend)?;
                    return Err(if personal > 0 {
                        KnowledgeError::OrgEdgeCrossesStores { id: id.clone() }
                    } else {
                        KnowledgeError::DanglingEdge { id: id.clone() }
                    });
                }
            }
            for e in &edges {
                insert_edge(&mut tx, &t, ORG, NO_SUBJECT, e).await?;
            }
            tx.commit().await.map_err(backend)
        })
    }

    fn forget_subject(&self, tenant: TenantId, subject: SubjectId) {
        let (t, s) = (hex(tenant.raw()), hex(subject.raw()));
        // Best-effort, as the trait's signature says: a failure leaves entries
        // pointing at bytes the journal has already destroyed, which recall
        // renders as tombstones rather than content.
        let _ = self.pg.block_on(async {
            sqlx::query(
                "DELETE FROM golem_knowledge_entry WHERE tenant = $1 AND scope = $2 AND subject = $3",
            )
            .bind(&t)
            .bind(PERSONAL)
            .bind(&s)
            .execute(self.pg.pool())
            .await?;
            sqlx::query(
                "DELETE FROM golem_knowledge_edge WHERE tenant = $1 AND scope = $2 AND subject = $3",
            )
            .bind(&t)
            .bind(PERSONAL)
            .bind(&s)
            .execute(self.pg.pool())
            .await
        });
    }

    fn forget_entry(&self, tenant: TenantId, subject: SubjectId, id: &EntryId) {
        let (t, s) = (hex(tenant.raw()), hex(subject.raw()));
        let _ = self.pg.block_on(async {
            sqlx::query(
                "DELETE FROM golem_knowledge_entry
                 WHERE tenant = $1 AND scope = $2 AND subject = $3 AND entry_id = $4",
            )
            .bind(&t)
            .bind(PERSONAL)
            .bind(&s)
            .bind(id.as_str())
            .execute(self.pg.pool())
            .await?;
            sqlx::query(
                "DELETE FROM golem_knowledge_edge
                 WHERE tenant = $1 AND scope = $2 AND subject = $3 AND (from_id = $4 OR to_id = $4)",
            )
            .bind(&t)
            .bind(PERSONAL)
            .bind(&s)
            .bind(id.as_str())
            .execute(self.pg.pool())
            .await
        });
    }

    fn forget_org(&self, tenant: TenantId, id: &EntryId) {
        let t = hex(tenant.raw());
        let _ = self.pg.block_on(async {
            sqlx::query(
                "DELETE FROM golem_knowledge_entry
                 WHERE tenant = $1 AND scope = $2 AND subject = $3 AND entry_id = $4",
            )
            .bind(&t)
            .bind(ORG)
            .bind(NO_SUBJECT)
            .bind(id.as_str())
            .execute(self.pg.pool())
            .await?;
            sqlx::query(
                "DELETE FROM golem_knowledge_edge WHERE tenant = $1 AND (from_id = $2 OR to_id = $2)",
            )
            .bind(&t)
            .bind(id.as_str())
            .execute(self.pg.pool())
            .await
        });
    }

    /// Ranked in Rust, as SQLite does: a body is stored as encoded JSON, and
    /// [`rank`] is the one ranking every adapter shares.
    fn search(
        &self,
        tenant: TenantId,
        kinds: &[&str],
        query: &str,
        limit: usize,
    ) -> Result<Vec<Entry>, KnowledgeError> {
        self.pg.admit().map_err(KnowledgeError::Backend)?;
        let t = hex(tenant.raw());
        let org = self.pg.block_on(async {
            let mut conn = self.pg.pool().acquire().await.map_err(backend)?;
            read_entries(&mut conn, &t, ORG, NO_SUBJECT).await
        })?;
        Ok(rank(org, kinds, query, limit))
    }

    fn expire(&self, tenant: TenantId, cutoffs: &Expiry) -> Result<usize, KnowledgeError> {
        self.pg.admit().map_err(KnowledgeError::Backend)?;
        let t = hex(tenant.raw());
        self.pg.block_on(async {
            let mut tx = self.pg.pool().begin().await.map_err(backend)?;
            let rows = sqlx::query_as::<_, (String, String, String, String, String, String, i64)>(
                "SELECT scope, subject, entry_id, kind, label, body, written_at
                 FROM golem_knowledge_entry WHERE tenant = $1 AND written_at > 0",
            )
            .bind(&t)
            .fetch_all(&mut *tx)
            .await
            .map_err(backend)?;
            let mut dead: Vec<(String, String, String)> = Vec::new();
            for (scope, subject, id, kind, label, body, written_at) in rows {
                let entry = Entry {
                    kind,
                    label,
                    body: decode_body(&body)?,
                    written_at: from_sql_millis(written_at),
                    scope: if scope == ORG {
                        golem_core::knowledge::EntryScope::Org
                    } else {
                        golem_core::knowledge::EntryScope::Personal
                    },
                };
                if cutoffs.expired(&entry) {
                    dead.push((scope, subject, id));
                }
            }
            for (scope, subject, id) in &dead {
                sqlx::query(
                    "DELETE FROM golem_knowledge_entry
                     WHERE tenant = $1 AND scope = $2 AND subject = $3 AND entry_id = $4",
                )
                .bind(&t)
                .bind(scope)
                .bind(subject)
                .bind(id)
                .execute(&mut *tx)
                .await
                .map_err(backend)?;
                // An org entry may be the endpoint of any subject's personal
                // edge, so its edges go tenant-wide; a personal one's stay in
                // its own scope.
                if scope == ORG {
                    sqlx::query(
                        "DELETE FROM golem_knowledge_edge
                         WHERE tenant = $1 AND (from_id = $2 OR to_id = $2)",
                    )
                    .bind(&t)
                    .bind(id)
                    .execute(&mut *tx)
                    .await
                    .map_err(backend)?;
                } else {
                    sqlx::query(
                        "DELETE FROM golem_knowledge_edge
                         WHERE tenant = $1 AND scope = $2 AND subject = $3
                           AND (from_id = $4 OR to_id = $4)",
                    )
                    .bind(&t)
                    .bind(scope)
                    .bind(subject)
                    .bind(id)
                    .execute(&mut *tx)
                    .await
                    .map_err(backend)?;
                }
            }
            tx.commit().await.map_err(backend)?;
            Ok(dead.len())
        })
    }
}
