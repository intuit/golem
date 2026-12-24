//! Durable knowledge backed by SQLite.
//!
//! The knowledge store and SQLite journal use separate table namespaces.
//! They can share a database file for backup and deletion.
//!
//! # This store holds no regulated bytes
//!
//! Personal entries should arrive as [`Payload::Ref`], with the bytes held in
//! the journal's ref store. Then `JournalPort::shred_subject` destroys the
//! content and [`golem_core::knowledge::KnowledgePort::forget_subject`] drops the entries that
//! pointed at it — one deletion path, reached from either end. An entry
//! written here as [`Payload::Inline`] at a class above `Operational` is a
//! second copy of regulated content that deletion cannot reach.
//!
//! The adapter cannot enforce that on its own: minting a ref needs a journal,
//! and a store that depended on one would invert the layering. What it does
//! enforce is the org ceiling, which it can check locally.

#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![deny(clippy::unwrap_used, clippy::expect_used)]

use std::sync::{Arc, Mutex};

use golem_core::types::{Class, Dsn, Payload, SubjectId, TenantId};
use rusqlite::{params, Connection};

use golem_core::knowledge::{
    rank, Edge, Entry, EntryId, Expiry, KnowledgeError, KnowledgePort, Recalled, UnixMillis,
};

/// Durable single-node knowledge store.
#[derive(Clone)]
pub struct SqliteKnowledge {
    inner: Arc<Mutex<Connection>>,
}

const PERSONAL: &str = "p";
const ORG: &str = "o";
/// Org rows carry no subject; entry ids are 32-hex elsewhere, so this cannot
/// collide with a real subject.
const NO_SUBJECT: &str = "";

impl SqliteKnowledge {
    /// Open or create a SQLite knowledge store.
    ///
    /// Accepts a bare path or a `sqlite:` prefixed DSN, and applies the schema
    /// on first use. Safe to point at the same file as `SqliteJournal`.
    ///
    /// # Errors
    ///
    /// [`KnowledgeError::Backend`] if the file cannot be opened or migrated.
    pub fn open(url: &str) -> Result<Self, KnowledgeError> {
        let conn = match Dsn::parse(url) {
            Dsn::SqliteMemory => Connection::open_in_memory().map_err(backend)?,
            Dsn::SqliteFile(path) => Connection::open(path).map_err(backend)?,
            Dsn::Memory => return Err(KnowledgeError::Backend("empty sqlite path".to_string())),
            // `Knowledge::open` had no `postgres` check, so a server URL
            // arrived here and was opened as a filesystem path.
            Dsn::Remote(_) => return Err(KnowledgeError::Backend("not a sqlite dsn".to_string())),
        };
        conn.execute_batch(SCHEMA).map_err(backend)?;
        // A file written before entries carried a write time keeps the old
        // shape under `CREATE TABLE IF NOT EXISTS`. The column is the
        // migration; "duplicate column name" is a migration already done.
        // Rows that predate it are stamped with the moment it ran, so
        // retention measures from when this store could first say, rather
        // than treating them as written in 1970 and expiring them at once.
        match conn.execute(
            "ALTER TABLE golem_knowledge_entry ADD COLUMN written_at INTEGER NOT NULL DEFAULT 0",
            [],
        ) {
            Ok(_) => {
                conn.execute(
                    "UPDATE golem_knowledge_entry SET written_at = ?1 WHERE written_at = 0",
                    params![now_millis()],
                )
                .map_err(backend)?;
            }
            Err(e) if e.to_string().contains("duplicate column name") => {}
            Err(e) => return Err(backend(e)),
        }
        Ok(Self {
            inner: Arc::new(Mutex::new(conn)),
        })
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Connection> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }
}

fn backend<E: std::fmt::Display>(e: E) -> KnowledgeError {
    KnowledgeError::Backend(e.to_string())
}

/// The wall clock, for the one migration that needs it. Saturates rather
/// than failing: a clock before 1970 is a broken host, and zero is "unknown".
fn now_millis() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX))
}

fn to_sql_millis(t: UnixMillis) -> i64 {
    i64::try_from(t.raw()).unwrap_or(i64::MAX)
}

fn from_sql_millis(v: i64) -> UnixMillis {
    UnixMillis::from_raw(u64::try_from(v).unwrap_or(0))
}

fn hex(v: u128) -> String {
    format!("{v:032x}")
}

fn encode_body(p: &Payload) -> Result<String, KnowledgeError> {
    serde_json::to_string(p).map_err(backend)
}

fn decode_body(s: &str) -> Result<Payload, KnowledgeError> {
    serde_json::from_str(s).map_err(backend)
}

/// Read every entry in one scope, in insertion order.
///
/// `rowid` is stable across the upserts below, so a re-harvested entry keeps
/// its position and a recalled set keeps its bytes.
fn read_entries(
    conn: &Connection,
    tenant: &str,
    scope: &str,
    subject: &str,
) -> Result<Vec<Entry>, KnowledgeError> {
    let mut stmt = conn
        .prepare(
            "SELECT kind, label, body, written_at FROM golem_knowledge_entry \
             WHERE tenant = ?1 AND scope = ?2 AND subject = ?3 ORDER BY rowid",
        )
        .map_err(backend)?;
    let rows = stmt
        .query_map(params![tenant, scope, subject], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, i64>(3)?,
            ))
        })
        .map_err(backend)?;
    let mut out = Vec::new();
    for row in rows {
        let (kind, label, body, written_at) = row.map_err(backend)?;
        out.push(Entry {
            kind,
            label,
            body: decode_body(&body)?,
            written_at: from_sql_millis(written_at),
            scope: if scope == ORG {
                golem_core::knowledge::EntryScope::Org
            } else {
                golem_core::knowledge::EntryScope::Personal
            },
        });
    }
    Ok(out)
}

fn read_edges(
    conn: &Connection,
    tenant: &str,
    scope: &str,
    subject: &str,
) -> Result<Vec<Edge>, KnowledgeError> {
    let mut stmt = conn
        .prepare(
            "SELECT from_id, rel, to_id FROM golem_knowledge_edge \
             WHERE tenant = ?1 AND scope = ?2 AND subject = ?3 ORDER BY rowid",
        )
        .map_err(backend)?;
    let rows = stmt
        .query_map(params![tenant, scope, subject], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
            ))
        })
        .map_err(backend)?;
    let mut out = Vec::new();
    for row in rows {
        let (from, rel, to) = row.map_err(backend)?;
        out.push(Edge {
            from: EntryId::from_raw(from),
            rel,
            to: EntryId::from_raw(to),
        });
    }
    Ok(out)
}

fn entry_exists(
    conn: &Connection,
    tenant: &str,
    scope: &str,
    subject: &str,
    id: &EntryId,
) -> Result<bool, KnowledgeError> {
    let n: i64 = conn
        .query_row(
            "SELECT COUNT(*) FROM golem_knowledge_entry \
             WHERE tenant = ?1 AND scope = ?2 AND subject = ?3 AND entry_id = ?4",
            params![tenant, scope, subject, id.as_str()],
            |r| r.get(0),
        )
        .map_err(backend)?;
    Ok(n > 0)
}

impl KnowledgePort for SqliteKnowledge {
    fn recall(&self, tenant: TenantId, subject: SubjectId) -> Result<Recalled, KnowledgeError> {
        let conn = self.lock();
        let (t, s) = (hex(tenant.raw()), hex(subject.raw()));
        let mut entries = read_entries(&conn, &t, ORG, NO_SUBJECT)?;
        entries.extend(read_entries(&conn, &t, PERSONAL, &s)?);
        let mut edges = read_edges(&conn, &t, ORG, NO_SUBJECT)?;
        edges.extend(read_edges(&conn, &t, PERSONAL, &s)?);
        Ok(Recalled { entries, edges })
    }

    fn harvest_personal(
        &self,
        tenant: TenantId,
        subject: SubjectId,
        entries: Vec<Entry>,
    ) -> Result<(), KnowledgeError> {
        let mut conn = self.lock();
        let tx = conn.transaction().map_err(backend)?;
        let (t, s) = (hex(tenant.raw()), hex(subject.raw()));
        for e in entries {
            tx.execute(
                UPSERT_ENTRY,
                params![
                    t,
                    PERSONAL,
                    s,
                    e.id().as_str(),
                    e.kind,
                    e.label,
                    encode_body(&e.body)?,
                    to_sql_millis(e.written_at)
                ],
            )
            .map_err(backend)?;
        }
        tx.commit().map_err(backend)
    }

    fn relate_personal(
        &self,
        tenant: TenantId,
        subject: SubjectId,
        edges: Vec<Edge>,
    ) -> Result<(), KnowledgeError> {
        let mut conn = self.lock();
        let tx = conn.transaction().map_err(backend)?;
        let (t, s) = (hex(tenant.raw()), hex(subject.raw()));
        for e in &edges {
            for id in [&e.from, &e.to] {
                let visible = entry_exists(&tx, &t, PERSONAL, &s, id)?
                    || entry_exists(&tx, &t, ORG, NO_SUBJECT, id)?;
                if !visible {
                    return Err(KnowledgeError::DanglingEdge { id: id.clone() });
                }
            }
        }
        for e in edges {
            tx.execute(
                INSERT_EDGE,
                params![t, PERSONAL, s, e.from.as_str(), e.rel, e.to.as_str()],
            )
            .map_err(backend)?;
        }
        tx.commit().map_err(backend)
    }

    fn put_org(&self, tenant: TenantId, entries: Vec<Entry>) -> Result<(), KnowledgeError> {
        for e in &entries {
            if e.class() != Class::Operational {
                return Err(KnowledgeError::OrgClassRefused { class: e.class() });
            }
        }
        let mut conn = self.lock();
        let tx = conn.transaction().map_err(backend)?;
        let t = hex(tenant.raw());
        for e in entries {
            tx.execute(
                UPSERT_ENTRY,
                params![
                    t,
                    ORG,
                    NO_SUBJECT,
                    e.id().as_str(),
                    e.kind,
                    e.label,
                    encode_body(&e.body)?,
                    to_sql_millis(e.written_at)
                ],
            )
            .map_err(backend)?;
        }
        tx.commit().map_err(backend)
    }

    fn relate_org(&self, tenant: TenantId, edges: Vec<Edge>) -> Result<(), KnowledgeError> {
        let mut conn = self.lock();
        let tx = conn.transaction().map_err(backend)?;
        let t = hex(tenant.raw());
        for e in &edges {
            for id in [&e.from, &e.to] {
                if entry_exists(&tx, &t, ORG, NO_SUBJECT, id)? {
                    continue;
                }
                // Name the leak separately from the typo: "exists but is
                // personal" is something the caller needs to hear about.
                let personal: i64 = tx
                    .query_row(
                        "SELECT COUNT(*) FROM golem_knowledge_entry \
                         WHERE tenant = ?1 AND scope = ?2 AND entry_id = ?3",
                        params![t, PERSONAL, id.as_str()],
                        |r| r.get(0),
                    )
                    .map_err(backend)?;
                return Err(if personal > 0 {
                    KnowledgeError::OrgEdgeCrossesStores { id: id.clone() }
                } else {
                    KnowledgeError::DanglingEdge { id: id.clone() }
                });
            }
        }
        for e in edges {
            tx.execute(
                INSERT_EDGE,
                params![t, ORG, NO_SUBJECT, e.from.as_str(), e.rel, e.to.as_str()],
            )
            .map_err(backend)?;
        }
        tx.commit().map_err(backend)
    }

    fn forget_subject(&self, tenant: TenantId, subject: SubjectId) {
        let conn = self.lock();
        let (t, s) = (hex(tenant.raw()), hex(subject.raw()));
        // Best-effort like the trait's signature says; a failure here leaves
        // entries pointing at bytes the journal has already destroyed, which
        // recall renders as tombstones rather than as content.
        let _ = conn.execute(
            "DELETE FROM golem_knowledge_entry WHERE tenant = ?1 AND scope = ?2 AND subject = ?3",
            params![t, PERSONAL, s],
        );
        let _ = conn.execute(
            "DELETE FROM golem_knowledge_edge WHERE tenant = ?1 AND scope = ?2 AND subject = ?3",
            params![t, PERSONAL, s],
        );
    }

    fn forget_entry(&self, tenant: TenantId, subject: SubjectId, id: &EntryId) {
        let conn = self.lock();
        let (t, s) = (hex(tenant.raw()), hex(subject.raw()));
        let _ = conn.execute(
            "DELETE FROM golem_knowledge_entry \
             WHERE tenant = ?1 AND scope = ?2 AND subject = ?3 AND entry_id = ?4",
            params![t, PERSONAL, s, id.as_str()],
        );
        let _ = conn.execute(
            "DELETE FROM golem_knowledge_edge \
             WHERE tenant = ?1 AND scope = ?2 AND subject = ?3 AND (from_id = ?4 OR to_id = ?4)",
            params![t, PERSONAL, s, id.as_str()],
        );
    }

    fn forget_org(&self, tenant: TenantId, id: &EntryId) {
        let conn = self.lock();
        let t = hex(tenant.raw());
        // Best-effort, like `forget_entry`.
        let _ = conn.execute(
            "DELETE FROM golem_knowledge_entry \
             WHERE tenant = ?1 AND scope = ?2 AND subject = ?3 AND entry_id = ?4",
            params![t, ORG, NO_SUBJECT, id.as_str()],
        );
        let _ = conn.execute(
            "DELETE FROM golem_knowledge_edge WHERE tenant = ?1 AND (from_id = ?2 OR to_id = ?2)",
            params![t, id.as_str()],
        );
    }

    /// Ranked in Rust rather than with `LIKE`: a body is stored as encoded
    /// JSON, so SQL would be matching the encoding, and [`rank`] is the one
    /// ranking every adapter shares. Org knowledge is authored and small.
    fn search(
        &self,
        tenant: TenantId,
        kinds: &[&str],
        query: &str,
        limit: usize,
    ) -> Result<Vec<Entry>, KnowledgeError> {
        let conn = self.lock();
        let org = read_entries(&conn, &hex(tenant.raw()), ORG, NO_SUBJECT)?;
        Ok(rank(org, kinds, query, limit))
    }

    fn expire(&self, tenant: TenantId, cutoffs: &Expiry) -> Result<usize, KnowledgeError> {
        let mut conn = self.lock();
        let tx = conn.transaction().map_err(backend)?;
        let t = hex(tenant.raw());
        let mut dead: Vec<(String, String, String)> = Vec::new();
        {
            let mut stmt = tx
                .prepare(
                    "SELECT scope, subject, entry_id, kind, label, body, written_at \
                     FROM golem_knowledge_entry WHERE tenant = ?1 AND written_at > 0",
                )
                .map_err(backend)?;
            let rows = stmt
                .query_map(params![t], |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                        r.get::<_, String>(3)?,
                        r.get::<_, String>(4)?,
                        r.get::<_, String>(5)?,
                        r.get::<_, i64>(6)?,
                    ))
                })
                .map_err(backend)?;
            for row in rows {
                let (scope, subject, id, kind, label, body, written_at) = row.map_err(backend)?;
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
        }
        for (scope, subject, id) in &dead {
            tx.execute(
                "DELETE FROM golem_knowledge_entry \
                 WHERE tenant = ?1 AND scope = ?2 AND subject = ?3 AND entry_id = ?4",
                params![t, scope, subject, id],
            )
            .map_err(backend)?;
            // An org entry may be the endpoint of any subject's personal
            // edge, so its edges go tenant-wide; a personal one's stay in
            // its own scope.
            if scope == ORG {
                tx.execute(
                    "DELETE FROM golem_knowledge_edge \
                     WHERE tenant = ?1 AND (from_id = ?2 OR to_id = ?2)",
                    params![t, id],
                )
                .map_err(backend)?;
            } else {
                tx.execute(
                    "DELETE FROM golem_knowledge_edge \
                     WHERE tenant = ?1 AND scope = ?2 AND subject = ?3 \
                     AND (from_id = ?4 OR to_id = ?4)",
                    params![t, scope, subject, id],
                )
                .map_err(backend)?;
            }
        }
        tx.commit().map_err(backend)?;
        Ok(dead.len())
    }
}

/// Upsert rather than insert, so re-harvesting a topic keeps its `rowid` and
/// therefore its position in a recalled set.
const UPSERT_ENTRY: &str = "INSERT INTO golem_knowledge_entry \
     (tenant, scope, subject, entry_id, kind, label, body, written_at) \
     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8) \
     ON CONFLICT(tenant, scope, subject, entry_id) \
     DO UPDATE SET kind = excluded.kind, label = excluded.label, body = excluded.body, \
     written_at = excluded.written_at";

const INSERT_EDGE: &str = "INSERT OR IGNORE INTO golem_knowledge_edge \
     (tenant, scope, subject, from_id, rel, to_id) VALUES (?1, ?2, ?3, ?4, ?5, ?6)";

const SCHEMA: &str = r#"
CREATE TABLE IF NOT EXISTS golem_knowledge_entry (
    tenant   TEXT NOT NULL,
    scope    TEXT NOT NULL,
    subject  TEXT NOT NULL,
    entry_id TEXT NOT NULL,
    kind     TEXT NOT NULL,
    label    TEXT NOT NULL,
    body     TEXT NOT NULL,
    written_at INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (tenant, scope, subject, entry_id)
);
CREATE TABLE IF NOT EXISTS golem_knowledge_edge (
    tenant   TEXT NOT NULL,
    scope    TEXT NOT NULL,
    subject  TEXT NOT NULL,
    from_id  TEXT NOT NULL,
    rel      TEXT NOT NULL,
    to_id    TEXT NOT NULL,
    PRIMARY KEY (tenant, scope, subject, from_id, rel, to_id)
);
"#;

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    /// Every isolation rule the memory store holds, held here too.
    ///
    /// The two adapters are the same contract, and a durable store that
    /// silently disagreed about the org ceiling or the subject key would be
    /// the one deployments actually run.
    #[test]
    fn sqlite_holds_the_same_contract_as_memory() {
        let k = SqliteKnowledge::open("sqlite::memory:").unwrap();
        golem_core::knowledge::conformance::suite(&k);
    }

    /// The point of a durable adapter: reopening the same file recalls what
    /// was harvested, in the order it was harvested.
    #[test]
    fn knowledge_survives_a_reopen() {
        let dir = std::env::temp_dir().join(format!("golem-k-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("k.db");
        let url = format!("sqlite:{}", path.display());
        let tenant = TenantId::from_raw(1);
        let alice = SubjectId::from_raw(2);
        {
            let k = SqliteKnowledge::open(&url).unwrap();
            k.harvest_personal(
                tenant,
                alice,
                vec![
                    Entry::new(
                        "topic",
                        "first",
                        Payload::inline_text("a", Class::CustomerContent),
                    ),
                    Entry::new(
                        "topic",
                        "second",
                        Payload::inline_text("b", Class::CustomerContent),
                    ),
                ],
            )
            .unwrap();
            k.relate_personal(
                tenant,
                alice,
                vec![Edge::new(
                    EntryId::of("topic", "first"),
                    "then",
                    EntryId::of("topic", "second"),
                )],
            )
            .unwrap();
        }
        let reopened = SqliteKnowledge::open(&url).unwrap();
        let r = reopened.recall(tenant, alice).unwrap();
        assert_eq!(r.entries.len(), 2);
        assert_eq!(r.entries[0].label, "first");
        assert_eq!(r.edges.len(), 1);
        // Class survives the round trip, or derive would stop wrapping it.
        assert_eq!(r.entries[0].class(), Class::CustomerContent);
        std::fs::remove_file(&path).ok();
    }

    /// Re-harvesting a topic must not move it, or the recalled set changes
    /// bytes without changing content and the epoch hash follows.
    #[test]
    fn re_harvesting_preserves_order() {
        let k = SqliteKnowledge::open("sqlite::memory:").unwrap();
        let tenant = TenantId::from_raw(1);
        let alice = SubjectId::from_raw(2);
        let entry = |l: &str, b: &str| {
            Entry::new("topic", l, Payload::inline_text(b, Class::CustomerContent))
        };
        k.harvest_personal(
            tenant,
            alice,
            vec![entry("first", "a"), entry("second", "b")],
        )
        .unwrap();
        let before = golem_core::knowledge::recall_bytes(&k.recall(tenant, alice).unwrap());
        k.harvest_personal(tenant, alice, vec![entry("first", "a")])
            .unwrap();
        let after = k.recall(tenant, alice).unwrap();
        assert_eq!(after.entries.len(), 2);
        assert_eq!(after.entries[0].label, "first");
        assert_eq!(before, golem_core::knowledge::recall_bytes(&after));
    }

    /// A ref-held entry survives storage as a ref rather than being flattened
    /// to inline bytes, which is what keeps deletion able to reach it.
    #[test]
    fn refs_round_trip_as_refs() {
        use golem_core::types::{ContentDigest, DataRef};
        let k = SqliteKnowledge::open("sqlite::memory:").unwrap();
        let tenant = TenantId::from_raw(1);
        let alice = SubjectId::from_raw(2);
        let r = DataRef {
            digest: ContentDigest::from_bytes([9; 32]),
            class: Class::Sensitive,
            source_subject: alice,
        };
        k.harvest_personal(
            tenant,
            alice,
            vec![Entry::new("topic", "regulated", Payload::Ref(r.clone()))],
        )
        .unwrap();
        let got = k.recall(tenant, alice).unwrap();
        assert_eq!(got.entries[0].body, Payload::Ref(r));
    }

    #[test]
    fn an_empty_path_is_refused() {
        assert!(SqliteKnowledge::open("sqlite:").is_err());
    }

    /// A store written before entries carried a time gains the column on
    /// open, and its rows are stamped with the migration time rather than
    /// left at zero — so retention starts measuring from now.
    #[test]
    fn a_legacy_store_migrates_and_stamps_its_rows() {
        let dir = std::env::temp_dir().join(format!("golem-k-mig-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("k.db");
        std::fs::remove_file(&path).ok();
        {
            let conn = Connection::open(&path).unwrap();
            conn.execute_batch(
                "CREATE TABLE golem_knowledge_entry (
                    tenant TEXT NOT NULL, scope TEXT NOT NULL, subject TEXT NOT NULL,
                    entry_id TEXT NOT NULL, kind TEXT NOT NULL, label TEXT NOT NULL,
                    body TEXT NOT NULL,
                    PRIMARY KEY (tenant, scope, subject, entry_id));",
            )
            .unwrap();
            let body = encode_body(&Payload::inline_text("v", Class::Operational)).unwrap();
            conn.execute(
                "INSERT INTO golem_knowledge_entry VALUES (?1, 'o', '', 'doc:old', 'doc', 'old', ?2)",
                params![hex(1), body],
            )
            .unwrap();
        }
        let url = format!("sqlite:{}", path.display());
        let k = SqliteKnowledge::open(&url).unwrap();
        let got = k
            .recall(TenantId::from_raw(1), SubjectId::from_raw(9))
            .unwrap();
        assert_eq!(got.entries.len(), 1);
        assert!(!got.entries[0].written_at.is_unknown());
        drop(k);
        // Opening again is not a second migration.
        assert!(SqliteKnowledge::open(&url).is_ok());
        std::fs::remove_file(&path).ok();
    }
}
