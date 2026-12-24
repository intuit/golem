//! `JournalPort` over SQLite, plus the conformance runs that prove it.
//!
//! Lives outside `golem-journal` so that depending on the port does not link a
//! bundled SQLite C library. The runs at the bottom of this file are the other
//! half of that split: the claims are generic and live next to the port, and
//! only the instantiation is here.

#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![deny(clippy::unwrap_used, clippy::expect_used)]

use std::sync::{Arc, Mutex};

use golem_core::types::*;
use rusqlite::{params, Connection, OptionalExtension, TransactionBehavior};

use golem_core::journal::{CowHandle, FencedWriter, JournalError, JournalPort};

#[derive(Clone)]
/// Durable single-node journal backed by SQLite.
///
/// Complete: enforces the write fence, assigns sequence numbers, deduplicates
/// input by `client_msg_id`, and supports fork, export, and shredding. Suitable
/// for local deployments that need durable session history.
pub struct SqliteJournal {
    inner: Arc<Mutex<Connection>>,
}

/// How much a commit is allowed to cost.
///
/// SQLite's defaults are the most conservative setting available and the
/// slowest: a rollback journal with `synchronous=FULL` fsyncs on every commit.
/// The September 2026 capacity run measured 890µs per append against them,
/// flat from 60 sessions to 3000 — the shape of an fsync, not of a query. The
/// two things that cost are separate variants here so that they can be moved
/// one at a time, because "WAL is faster" is not a finding if it cannot say
/// which half was responsible or what was traded for it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Durability {
    /// SQLite's own defaults: rollback journal, `synchronous=FULL`.
    ///
    /// Applies no pragmas whatsoever, which is the claim — a journal opened
    /// this way is byte-for-byte what [`open`] has always produced.
    #[default]
    Default,
    /// A rollback journal with `synchronous=FULL`, asked for rather than
    /// inherited.
    ///
    /// Not the same as [`Durability::Default`]: WAL is a property of the file,
    /// so a database that was ever opened in WAL stays in WAL under a setting
    /// that applies no pragmas. This one switches it back, and fails if it
    /// cannot.
    Rollback,
    /// Write-ahead log, still fsyncing every commit.
    ///
    /// Isolates what the log format is worth from what the fsync is worth.
    Wal,
    /// Write-ahead log, fsyncing at checkpoints rather than at commits.
    ///
    /// Survives a process crash; can lose recently committed transactions to
    /// a power cut or a kernel panic. The database is not corrupted either
    /// way — what is traded is recency, not integrity.
    WalRelaxed,
}

/// Apply the pragmas a [`Durability`] names.
///
/// `on_disk` is false for an in-memory database, which has no rollback journal
/// to replace and reports `memory` however it is asked. Skipping the mode
/// there rather than failing keeps the conformance suite — which runs against
/// `:memory:` — indifferent to this setting.
fn tune(conn: &Connection, durability: Durability, on_disk: bool) -> Result<(), JournalError> {
    let (mode, synchronous) = match durability {
        Durability::Default => return Ok(()),
        Durability::Rollback => ("DELETE", "FULL"),
        Durability::Wal => ("WAL", "FULL"),
        Durability::WalRelaxed => ("WAL", "NORMAL"),
    };
    if on_disk {
        // A query rather than a statement: `PRAGMA journal_mode = …` answers
        // with the mode it settled on, and `pragma_update` refuses a pragma
        // that returns rows. The answer is worth reading, because SQLite
        // declines a switch it cannot make instead of failing it — a locked
        // file stays in the mode it was in and says so.
        let settled: String = conn
            .query_row(&format!("PRAGMA journal_mode = {mode}"), [], |row| {
                row.get(0)
            })
            .map_err(|e| JournalError::Backend(e.to_string()))?;
        if !settled.eq_ignore_ascii_case(mode) {
            return Err(JournalError::Backend(format!(
                "journal_mode {mode} refused; the file is in {settled} mode"
            )));
        }
    }
    conn.pragma_update(None, "synchronous", synchronous)
        .map_err(|e| JournalError::Backend(e.to_string()))
}

impl SqliteJournal {
    /// Open or create a SQLite journal at SQLite's own durability.
    ///
    /// Accepts a bare path or a `sqlite:` prefixed DSN, and applies the schema
    /// on first use.
    ///
    /// # Errors
    ///
    /// [`JournalError::Backend`] if the file cannot be opened or migrated.
    pub fn open(url: &str) -> Result<Self, JournalError> {
        Self::open_tuned(url, Durability::Default)
    }

    /// Open or create a SQLite journal, choosing what a commit costs.
    ///
    /// # Errors
    ///
    /// [`JournalError::Backend`] if the file cannot be opened or migrated, or
    /// if the requested `journal_mode` was declined.
    pub fn open_tuned(url: &str, durability: Durability) -> Result<Self, JournalError> {
        let (conn, on_disk) = match Dsn::parse(url) {
            Dsn::SqliteMemory => (
                Connection::open_in_memory().map_err(|e| JournalError::Backend(e.to_string()))?,
                false,
            ),
            Dsn::SqliteFile(path) => (
                Connection::open(path).map_err(|e| JournalError::Backend(e.to_string()))?,
                true,
            ),
            // Refused rather than opened. A server URL is not a path, and an
            // empty one names no file; both used to reach `Connection::open`.
            Dsn::Memory => return Err(JournalError::Unavailable("empty sqlite path")),
            Dsn::Remote(_) => return Err(JournalError::Unavailable("not a sqlite dsn")),
        };
        // Before the schema: a journal-mode switch wants no transaction open,
        // and `execute_batch` below is the first thing that starts one.
        tune(&conn, durability, on_disk)?;
        conn.execute_batch(SQLITE_SCHEMA)
            .map_err(|e| JournalError::Backend(e.to_string()))?;
        // `CREATE TABLE IF NOT EXISTS` leaves an existing table alone, so a
        // file written before `client_msg_id` existed keeps the old shape and
        // every query naming the column fails. Adding it is the migration.
        // SQLite has no `IF NOT EXISTS` for a column, and the only way to ask
        // is to try: a database already carrying it answers "duplicate column
        // name", which is success that has already happened.
        if let Err(e) = conn.execute(
            "ALTER TABLE golem_journal ADD COLUMN client_msg_id TEXT",
            [],
        ) {
            if !e.to_string().contains("duplicate column name") {
                return Err(JournalError::Backend(e.to_string()));
            }
        }
        // After the migration and not inside `SQLITE_SCHEMA`, because an older
        // file reaches the index before `ALTER TABLE` has given it a column to
        // index, and the whole batch fails.
        conn.execute_batch(
            "CREATE INDEX IF NOT EXISTS golem_journal_msg_id
               ON golem_journal (tenant, subject, session, client_msg_id);",
        )
        .map_err(|e| JournalError::Backend(e.to_string()))?;
        Ok(Self {
            inner: Arc::new(Mutex::new(conn)),
        })
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Connection> {
        match self.inner.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        }
    }
}

fn hex_u128(v: u128) -> String {
    format!("{v:032x}")
}

fn parse_hex_u128(s: &str) -> Result<u128, JournalError> {
    u128::from_str_radix(s, 16).map_err(|e| JournalError::Backend(e.to_string()))
}

type Parts = (String, String, String);

fn key_parts(key: SessionKey) -> Parts {
    (
        hex_u128(key.tenant.raw()),
        hex_u128(key.subject.raw()),
        hex_u128(key.session.raw()),
    )
}

/// One past the session's own last event or, for a fork with none yet, one
/// past the prefix it inherited.
const NEXT_SEQ: &str = "SELECT MAX(
    (SELECT COALESCE(MAX(seq), 0) FROM golem_journal
      WHERE tenant=?1 AND subject=?2 AND session=?3),
    (SELECT COALESCE(MAX(at_seq), 0) FROM golem_prefix
      WHERE child_tenant=?1 AND child_subject=?2 AND child_session=?3)) + 1";

fn next_seq(conn: &Connection, (t, s, sess): &Parts) -> Result<i64, JournalError> {
    conn.query_row(NEXT_SEQ, params![t, s, sess], |row| row.get(0))
        .map_err(|e| JournalError::Backend(e.to_string()))
}

/// The session and each ancestor it inherits from, child first, with the
/// last sequence number read from each.
fn chain(conn: &Connection, key: Parts) -> Result<Vec<(Parts, i64)>, JournalError> {
    let mut chain = vec![(key.clone(), i64::MAX)];
    let (mut cur, mut bound) = (key, i64::MAX);
    // Stopping at 0 ends every cycle the fork rules allow: one can only close
    // through a session that was empty when forked from, so its edge is at 0.
    // A session repeating above 0 is a cycle written before those rules.
    while bound > 0 {
        let parent: Option<(String, String, String, i64)> = conn
            .query_row(
                "SELECT parent_tenant, parent_subject, parent_session, at_seq FROM golem_prefix
                 WHERE child_tenant=?1 AND child_subject=?2 AND child_session=?3",
                params![cur.0, cur.1, cur.2],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
            )
            .optional()
            .map_err(|e| JournalError::Backend(e.to_string()))?;
        let Some((pt, ps, pses, at)) = parent else {
            break;
        };
        bound = bound.min(at);
        cur = (pt, ps, pses);
        if bound > 0 && chain.iter().any(|(seen, _)| *seen == cur) {
            return Err(JournalError::Backend("the fork chain loops".into()));
        }
        chain.push((cur.clone(), bound));
    }
    Ok(chain)
}

fn encode(ev: &JournalEvent) -> Result<String, JournalError> {
    serde_json::to_string(ev).map_err(|e| JournalError::Backend(e.to_string()))
}

fn decode_row(body: &str, seq: u64, kind: &str) -> DecodedEvent {
    match serde_json::from_str::<JournalEvent>(body) {
        Ok(event) => DecodedEvent::Known(event),
        Err(_) => DecodedEvent::Unknown {
            kind: kind.to_string(),
            seq: Seq::from_raw(seq),
        },
    }
}

const SQLITE_SCHEMA: &str = r#"
CREATE TABLE IF NOT EXISTS golem_journal (
  tenant TEXT NOT NULL,
  subject TEXT NOT NULL,
  session TEXT NOT NULL,
  seq INTEGER NOT NULL,
  event_id TEXT NOT NULL,
  epoch INTEGER NOT NULL,
  fence INTEGER,
  kind TEXT NOT NULL,
  body TEXT NOT NULL,
  client_msg_id TEXT,
  PRIMARY KEY (tenant, subject, session, seq)
);
CREATE TABLE IF NOT EXISTS golem_lease (
  tenant TEXT NOT NULL,
  subject TEXT NOT NULL,
  session TEXT NOT NULL,
  fence INTEGER NOT NULL,
  PRIMARY KEY (tenant, subject, session)
);
CREATE TABLE IF NOT EXISTS golem_prefix (
  child_tenant TEXT NOT NULL,
  child_subject TEXT NOT NULL,
  child_session TEXT NOT NULL,
  parent_tenant TEXT NOT NULL,
  parent_subject TEXT NOT NULL,
  parent_session TEXT NOT NULL,
  at_seq INTEGER NOT NULL,
  segment INTEGER NOT NULL,
  PRIMARY KEY (child_tenant, child_subject, child_session)
);
CREATE TABLE IF NOT EXISTS golem_ref (
  digest TEXT PRIMARY KEY,
  subject TEXT NOT NULL,
  bytes BLOB NOT NULL,
  class TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS golem_shred (
  subject TEXT PRIMARY KEY
);
CREATE TABLE IF NOT EXISTS golem_delivery (
  event_id TEXT PRIMARY KEY
);
CREATE TABLE IF NOT EXISTS golem_meta (
  k TEXT PRIMARY KEY,
  v INTEGER NOT NULL
);
"#;

impl JournalPort for SqliteJournal {
    fn append(&self, writer: &FencedWriter, mut event: JournalEvent) -> Result<Seq, JournalError> {
        let conn = self.lock();
        let (t, s, sess) = key_parts(writer.key);
        let current: Option<i64> = conn
            .query_row(
                "SELECT fence FROM golem_lease WHERE tenant=?1 AND subject=?2 AND session=?3",
                params![t, s, sess],
                |row| row.get(0),
            )
            .optional()
            .map_err(|e| JournalError::Backend(e.to_string()))?;
        match current {
            Some(f) if f != writer.fence().raw() as i64 => return Err(JournalError::StaleFence),
            None => {
                conn.execute(
                    "INSERT INTO golem_lease (tenant, subject, session, fence) VALUES (?1,?2,?3,?4)",
                    params![t, s, sess, writer.fence().raw() as i64],
                )
                .map_err(|e| JournalError::Backend(e.to_string()))?;
            }
            Some(_) => {}
        }
        let next = next_seq(&conn, &(t.clone(), s.clone(), sess.clone()))?;
        let seq = Seq::from_raw(next as u64);
        event.seq = seq;
        event.fence = Some(writer.fence());
        event.key = writer.key;
        conn.execute(
            "INSERT INTO golem_journal (tenant,subject,session,seq,event_id,epoch,fence,kind,body)
             VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9)",
            params![
                t,
                s,
                sess,
                next,
                hex_u128(event.event_id.raw()),
                event.epoch.raw() as i64,
                writer.fence().raw() as i64,
                event.body.kind_name(),
                encode(&event)?,
            ],
        )
        .map_err(|e| JournalError::Backend(e.to_string()))?;
        Ok(seq)
    }

    fn append_input(&self, mut event: JournalEvent) -> Result<Seq, JournalError> {
        let conn = self.lock();
        let (t, s, sess) = key_parts(event.key);
        let msg_id = event.body.client_msg_id().map(|id| hex_u128(id.raw()));
        if let Some(id) = event.body.client_msg_id() {
            // Matched on its own column. This used to be `body LIKE '%hex%'`,
            // which asked whether the id appeared *anywhere* in the serialized
            // event — so an effect id, a digest, or user text that happened to
            // contain those digits deduplicated a message that was never a
            // retry.
            let found: Option<(String, i64)> = conn
                .query_row(
                    "SELECT body, seq FROM golem_journal
                     WHERE tenant=?1 AND subject=?2 AND session=?3 AND client_msg_id=?4 LIMIT 1",
                    params![t, s, sess, msg_id],
                    |row| Ok((row.get(0)?, row.get(1)?)),
                )
                .optional()
                .map_err(|e| JournalError::Backend(e.to_string()))?;
            if let Some((stored, seq)) = found {
                // The body, not the whole event: `event_id` is minted per
                // attempt and `seq` is assigned here, so comparing rows would
                // call every retry a conflict.
                let same = serde_json::from_str::<JournalEvent>(&stored)
                    .map(|prior| prior.body == event.body)
                    .unwrap_or(false);
                if !same {
                    return Err(JournalError::Conflict(id));
                }
                return Ok(Seq::from_raw(seq as u64));
            }
        }
        let next = next_seq(&conn, &(t.clone(), s.clone(), sess.clone()))?;
        let seq = Seq::from_raw(next as u64);
        event.seq = seq;
        event.fence = None;
        conn.execute(
            "INSERT INTO golem_journal (tenant,subject,session,seq,event_id,epoch,fence,kind,body,client_msg_id)
             VALUES (?1,?2,?3,?4,?5,?6,NULL,?7,?8,?9)",
            params![
                t,
                s,
                sess,
                next,
                hex_u128(event.event_id.raw()),
                event.epoch.raw() as i64,
                event.body.kind_name(),
                encode(&event)?,
                msg_id,
            ],
        )
        .map_err(|e| JournalError::Backend(e.to_string()))?;
        Ok(seq)
    }

    fn load(&self, key: SessionKey) -> Result<Vec<DecodedEvent>, JournalError> {
        let conn = self.lock();
        let mut out = Vec::new();
        let mut stmt = conn
            .prepare(
                "SELECT seq, kind, body FROM golem_journal
                 WHERE tenant=?1 AND subject=?2 AND session=?3 AND seq<=?4 ORDER BY seq",
            )
            .map_err(|e| JournalError::Backend(e.to_string()))?;
        for ((t, s, sess), bound) in chain(&conn, key_parts(key))?.into_iter().rev() {
            let rows = stmt
                .query_map(params![t, s, sess, bound], |row| {
                    Ok((
                        row.get::<_, i64>(0)?,
                        row.get::<_, String>(1)?,
                        row.get::<_, String>(2)?,
                    ))
                })
                .map_err(|e| JournalError::Backend(e.to_string()))?;
            for row in rows {
                let (seq, kind, body) = row.map_err(|e| JournalError::Backend(e.to_string()))?;
                out.push(decode_row(&body, seq as u64, &kind));
            }
        }
        Ok(out)
    }

    fn load_from_checkpoint(
        &self,
        key: SessionKey,
    ) -> Result<golem_core::journal::CheckpointLoad, JournalError> {
        let events = self.load(key)?;
        let mut ck = None;
        for ev in &events {
            if let DecodedEvent::Known(e) = ev {
                if let EventBody::Checkpoint {
                    at_seq,
                    state_digest,
                } = &e.body
                {
                    ck = Some((*at_seq, *state_digest));
                }
            }
        }
        Ok((ck, events))
    }

    fn fork_prefix(
        &self,
        parent: SessionKey,
        at: Seq,
        child: SessionKey,
    ) -> Result<CowHandle, JournalError> {
        if child == parent {
            return Err(JournalError::ForkRefused(
                "a session cannot be forked into itself",
            ));
        }
        let mut conn = self.lock();
        let p = key_parts(parent);
        let (ct, cs, cses) = key_parts(child);
        // Immediate: the checks and the insert hold the write lock together,
        // so an append from another process cannot land in between.
        let tx = conn
            .transaction_with_behavior(TransactionBehavior::Immediate)
            .map_err(|e| JournalError::Backend(e.to_string()))?;
        let taken: bool = tx
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM golem_journal
                                WHERE tenant=?1 AND subject=?2 AND session=?3)
                     OR EXISTS(SELECT 1 FROM golem_prefix
                                WHERE child_tenant=?1 AND child_subject=?2 AND child_session=?3)",
                params![ct, cs, cses],
                |row| row.get(0),
            )
            .map_err(|e| JournalError::Backend(e.to_string()))?;
        if taken {
            return Err(JournalError::ForkRefused(
                "the child session already has history",
            ));
        }
        if at.raw() > (next_seq(&tx, &p)? - 1) as u64 {
            return Err(JournalError::ForkRefused(
                "at is past the parent's last event",
            ));
        }
        let segment: i64 = tx
            .query_row(
                "SELECT COALESCE(MAX(v),0)+1 FROM golem_meta WHERE k='segment'",
                [],
                |row| row.get(0),
            )
            .map_err(|e| JournalError::Backend(e.to_string()))?;
        tx.execute(
            "INSERT OR REPLACE INTO golem_meta (k,v) VALUES ('segment', ?1)",
            params![segment],
        )
        .map_err(|e| JournalError::Backend(e.to_string()))?;
        tx.execute(
            "INSERT INTO golem_prefix
             (child_tenant,child_subject,child_session,parent_tenant,parent_subject,parent_session,at_seq,segment)
             VALUES (?1,?2,?3,?4,?5,?6,?7,?8)",
            params![ct, cs, cses, p.0, p.1, p.2, at.raw() as i64, segment],
        )
        .map_err(|e| JournalError::Backend(e.to_string()))?;
        tx.commit()
            .map_err(|e| JournalError::Backend(e.to_string()))?;
        Ok(CowHandle {
            segment: segment as u64,
            at_seq: at,
            shared: true,
        })
    }

    fn export_prefix(&self, key: SessionKey, at: Seq) -> Result<Vec<u8>, JournalError> {
        let events = self.load(key)?;
        let mut bytes = Vec::new();
        for ev in events {
            if let DecodedEvent::Known(e) = ev {
                if e.seq.raw() <= at.raw() {
                    if let Ok(chunk) = serde_json::to_vec(&e.body) {
                        bytes.extend_from_slice(&chunk);
                        bytes.push(b'\n');
                    }
                }
            }
        }
        Ok(bytes)
    }

    fn store_sensitive(&self, subject: SubjectId, bytes: &[u8]) -> Result<DataRef, JournalError> {
        let digest = ContentDigest::digest(bytes);
        let conn = self.lock();
        conn.execute(
            "INSERT OR REPLACE INTO golem_ref (digest, subject, bytes, class) VALUES (?1,?2,?3,?4)",
            params![digest.hex(), hex_u128(subject.raw()), bytes, "sensitive"],
        )
        .map_err(|e| JournalError::Backend(e.to_string()))?;
        Ok(DataRef {
            digest,
            class: Class::Sensitive,
            source_subject: subject,
        })
    }

    fn get_ref(&self, r: &DataRef) -> Payload {
        let conn = self.lock();
        let shredded: Option<i64> = conn
            .query_row(
                "SELECT 1 FROM golem_shred WHERE subject=?1",
                params![hex_u128(r.source_subject.raw())],
                |row| row.get(0),
            )
            .optional()
            .ok()
            .flatten();
        if shredded.is_some() {
            return Payload::Tombstone {
                digest: r.digest,
                class: r.class,
            };
        }
        let bytes: Option<Vec<u8>> = conn
            .query_row(
                "SELECT bytes FROM golem_ref WHERE digest=?1",
                params![r.digest.hex()],
                |row| row.get(0),
            )
            .optional()
            .ok()
            .flatten();
        match bytes {
            Some(bytes) => Payload::Inline {
                bytes,
                class: r.class,
            },
            None => Payload::Tombstone {
                digest: r.digest,
                class: r.class,
            },
        }
    }

    fn shred_subject(&self, subject: SubjectId) -> Result<(), JournalError> {
        let conn = self.lock();
        conn.execute(
            "INSERT OR REPLACE INTO golem_shred (subject) VALUES (?1)",
            params![hex_u128(subject.raw())],
        )
        .map(drop)
        .map_err(|e| JournalError::Backend(e.to_string()))
    }

    fn pending_deliveries(&self) -> Vec<DeliveryObligation> {
        let conn = self.lock();
        let mut terminals = Vec::new();
        if let Ok(mut stmt) =
            conn.prepare("SELECT event_id, seq, body FROM golem_journal WHERE kind='terminal'")
        {
            if let Ok(rows) = stmt.query_map([], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, i64>(1)?,
                    row.get::<_, String>(2)?,
                ))
            }) {
                for row in rows.flatten() {
                    terminals.push(row);
                }
            }
        }
        let mut out = Vec::new();
        for (event_id, seq, body) in terminals {
            let acked: Option<i64> = conn
                .query_row(
                    "SELECT 1 FROM golem_delivery WHERE event_id=?1",
                    params![event_id],
                    |r| r.get(0),
                )
                .optional()
                .ok()
                .flatten();
            if acked.is_some() {
                continue;
            }
            if let DecodedEvent::Known(ev) = decode_row(&body, seq as u64, "terminal") {
                out.push(DeliveryObligation {
                    event_id: ev.event_id,
                    at_seq: ev.seq,
                    destination: "pinned://allowlist".into(),
                    acked: false,
                });
            }
        }
        out
    }

    fn ack_delivery(&self, event_id: EventId, _result: DeliveryResult) -> Result<(), JournalError> {
        let conn = self.lock();
        conn.execute(
            "INSERT OR REPLACE INTO golem_delivery (event_id) VALUES (?1)",
            params![hex_u128(event_id.raw())],
        )
        .map_err(|e| JournalError::Backend(e.to_string()))?;
        Ok(())
    }

    fn list_keys(&self) -> Result<Vec<SessionKey>, JournalError> {
        let conn = self.lock();
        let mut stmt = conn
            .prepare("SELECT DISTINCT tenant, subject, session FROM golem_journal ORDER BY 1,2,3")
            .map_err(|e| JournalError::Backend(e.to_string()))?;
        let rows = stmt
            .query_map([], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, String>(2)?,
                ))
            })
            .map_err(|e| JournalError::Backend(e.to_string()))?;
        let mut keys = Vec::new();
        for row in rows {
            let (t, s, sess) = row.map_err(|e| JournalError::Backend(e.to_string()))?;
            keys.push(SessionKey::new(
                TenantId::from_raw(parse_hex_u128(&t)?),
                SubjectId::from_raw(parse_hex_u128(&s)?),
                SessionId::from_raw(parse_hex_u128(&sess)?),
            ));
        }
        Ok(keys)
    }
}

/// Open a SQLite-backed journal, creating the schema if needed.
///
/// # Errors
///
/// Returns [`JournalError::Backend`] if the file cannot be opened or migrated.
pub fn open(url: &str) -> Result<SqliteJournal, JournalError> {
    SqliteJournal::open(url)
}

/// Open a SQLite-backed journal at a chosen [`Durability`].
///
/// # Errors
///
/// Returns [`JournalError::Backend`] if the file cannot be opened or migrated,
/// or if the requested `journal_mode` was declined.
pub fn open_tuned(url: &str, durability: Durability) -> Result<SqliteJournal, JournalError> {
    SqliteJournal::open_tuned(url, durability)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use std::time::{SystemTime, UNIX_EPOCH};

    use golem_core::journal::conformance as c;
    use golem_core::journal::{FencedWriter, JournalError, JournalPort};
    use golem_core::types::*;
    use rusqlite::{params, Connection};

    use super::{open, open_tuned, Durability};

    fn temp_path(label: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        std::env::temp_dir().join(format!(
            "golem-rt-{label}-{}-{nanos}.db",
            std::process::id()
        ))
    }

    /// Run `body` against a fresh file-backed journal, then delete the file.
    ///
    /// All three files: a WAL-mode database is a main file plus `-wal` plus
    /// `-shm`, and leaving those behind would hand the next test a journal
    /// mode it did not ask for.
    fn with_file<T>(label: &str, body: impl Fn(&str) -> T) -> T {
        let path = temp_path(label);
        let sweep = |p: &std::path::Path| {
            let _ = std::fs::remove_file(p);
            for suffix in ["-wal", "-shm"] {
                let _ = std::fs::remove_file(format!("{}{suffix}", p.display()));
            }
        };
        sweep(&path);
        let dsn = format!("sqlite://{}", path.display());
        let out = body(&dsn);
        sweep(&path);
        out
    }

    fn hex_u128(v: u128) -> String {
        format!("{v:032x}")
    }

    /// The mode the *file* is in, read on a connection of its own. `PRAGMA
    /// journal_mode` with no value is a query, and WAL is persistent, so a
    /// second connection is the honest witness.
    fn journal_mode(dsn: &str) -> String {
        let path = dsn.trim_start_matches("sqlite://");
        let conn = Connection::open(path).unwrap();
        conn.query_row("PRAGMA journal_mode", [], |row| row.get(0))
            .unwrap()
    }

    /// `Durability::Default` must be indistinguishable from the tree before
    /// `open_tuned` existed — which means setting no pragmas at all, not
    /// setting the ones that happen to match the defaults.
    #[test]
    fn a_default_open_leaves_the_rollback_journal_alone() {
        with_file("durability-default", |dsn| {
            let _journal = open(dsn).unwrap();
            assert_eq!(journal_mode(dsn), "delete");
        });
        with_file("durability-explicit-default", |dsn| {
            let _journal = open_tuned(dsn, Durability::Default).unwrap();
            assert_eq!(journal_mode(dsn), "delete");
        });
    }

    #[test]
    fn wal_is_applied_and_is_a_property_of_the_file() {
        with_file("durability-wal", |dsn| {
            let journal = open_tuned(dsn, Durability::Wal).unwrap();
            assert_eq!(journal_mode(dsn), "wal");
            // Persistent: the mode outlives the connection that set it, which
            // is why an arm measuring the default has to delete the file
            // rather than merely reopen it.
            drop(journal);
            assert_eq!(journal_mode(dsn), "wal");
        });
    }

    /// The fallback the CLI documents for a file WAL cannot be used on. It
    /// has to work on a file that is already in WAL, which is exactly the
    /// file `Durability::Default` would leave there.
    #[test]
    fn rollback_switches_a_wal_file_back() {
        with_file("durability-wal-then-rollback", |dsn| {
            drop(open_tuned(dsn, Durability::Wal).unwrap());
            drop(open_tuned(dsn, Durability::Default).unwrap());
            assert_eq!(journal_mode(dsn), "wal");
            let _journal = open_tuned(dsn, Durability::Rollback).unwrap();
            assert_eq!(journal_mode(dsn), "delete");
        });
    }

    /// A faster commit is worth nothing if it is not a correct journal. Every
    /// setting is held to the whole port contract, file-backed, because
    /// `:memory:` cannot exercise a journal mode at all.
    #[test]
    fn every_durability_holds_the_whole_port_contract() {
        for durability in [
            Durability::Default,
            Durability::Rollback,
            Durability::Wal,
            Durability::WalRelaxed,
        ] {
            with_file("contract-tuned", |dsn| {
                c::suite(&open_tuned(dsn, durability).unwrap());
            });
        }
    }

    /// An in-memory database has no rollback journal to replace and answers
    /// `memory` however it is asked. Asking for WAL there must not be an
    /// error, or every conformance run would have to know about pragmas.
    #[test]
    fn an_in_memory_database_survives_a_wal_request() {
        c::suite(&open_tuned("sqlite::memory:", Durability::Wal).unwrap());
        c::suite(&open_tuned("sqlite::memory:", Durability::WalRelaxed).unwrap());
    }

    #[test]
    fn sqlite_holds_the_whole_port_contract() {
        c::suite(&open("sqlite://:memory:").unwrap());
        with_file("contract", |dsn| c::suite(&open(dsn).unwrap()));
    }

    #[test]
    fn every_event_body_survives_fenced_append_in_sqlite_memory() {
        c::every_body_survives_fenced_append(&open("sqlite::memory:").unwrap(), c::session_key());
    }

    #[test]
    fn every_input_event_body_survives_unfenced_append_in_sqlite_memory() {
        c::every_input_body_survives_unfenced_append(
            &open("sqlite::memory:").unwrap(),
            c::session_key(),
        );
    }

    #[test]
    fn a_retry_appends_once_and_reports_the_stored_seq_in_sqlite() {
        c::a_retry_appends_once_and_returns_the_stored_seq(
            &open("sqlite::memory:").unwrap(),
            c::session_key(),
        );
    }

    #[test]
    fn one_id_cannot_mean_two_messages_in_sqlite() {
        c::a_reused_id_with_different_content_is_refused(
            &open("sqlite::memory:").unwrap(),
            c::session_key(),
        );
    }

    /// The regression the `body LIKE '%hex%'` match used to produce: this
    /// adapter is the only one that ever matched on the serialized form, so
    /// it is the one where a prefix collision has to be proven harmless.
    #[test]
    fn distinct_ids_are_distinct_messages_in_sqlite() {
        c::a_different_id_is_not_a_duplicate(&open("sqlite::memory:").unwrap(), c::session_key());
    }

    /// A journal file written before `client_msg_id` had a column must keep
    /// opening, and must deduplicate once it has one.
    #[test]
    fn a_journal_file_without_the_id_column_migrates_on_open() {
        with_file("migrate", |dsn| {
            let path = dsn.trim_start_matches("sqlite://");
            {
                let conn = Connection::open(path).unwrap();
                conn.execute_batch(
                    "CREATE TABLE golem_journal (
                       tenant TEXT NOT NULL, subject TEXT NOT NULL, session TEXT NOT NULL,
                       seq INTEGER NOT NULL, event_id TEXT NOT NULL, epoch INTEGER NOT NULL,
                       fence INTEGER, kind TEXT NOT NULL, body TEXT NOT NULL,
                       PRIMARY KEY (tenant, subject, session, seq));",
                )
                .unwrap();
            }
            // Unwrapped rather than expected because this module denies
            // `expect_used`; the failure this guards is the open itself, and
            // the test name says which one.
            let j = open(dsn).unwrap();
            c::a_reused_id_with_different_content_is_refused(&j, c::session_key());
        });
    }

    /// Bytes must survive serde and a drop/reopen cycle on a file-backed journal.
    #[test]
    fn every_event_body_survives_fenced_append_after_reopen() {
        with_file("fenced", |dsn| {
            c::suite_across_reopen(|| open(dsn).unwrap())
        });
    }

    #[test]
    fn every_input_event_body_survives_unfenced_append_after_reopen() {
        with_file("input", |dsn| {
            c::input_bodies_survive_reopen(|| open(dsn).unwrap())
        });
    }

    /// `MemoryJournal` holds `JournalEvent` structs, so it cannot exhibit a
    /// serde fault at all; only this path encodes the class and reads it back,
    /// and only a reopen proves it survived the file.
    #[test]
    fn a_customer_content_payload_does_not_come_back_operational_after_reopen() {
        with_file("class", |dsn| {
            c::customer_content_survives(&open(dsn).unwrap());
            c::customer_content_survives_on_reload(&open(dsn).unwrap());
        });
    }

    #[test]
    fn data_ref_and_tombstone_payloads_survive_fenced_append() {
        c::ref_and_tombstone_payloads_survive(&open("sqlite::memory:").unwrap());
    }

    #[test]
    fn max_sized_ids_and_epoch_survive_json_roundtrip() {
        c::max_width_ids_survive(&open("sqlite::memory:").unwrap());
    }

    #[test]
    fn an_empty_path_is_refused() {
        assert!(open("sqlite:").is_err());
    }

    /// Rows that fail JSON decode must degrade to `Unknown`, not crash load.
    ///
    /// Reaches past the adapter and writes a row by hand, because no version of
    /// this build can produce one: the case being covered is a session written
    /// by a *newer* replica during a rolling deploy.
    #[test]
    fn unknown_kind_rows_decode_to_unknown() {
        with_file("unknown", |dsn| {
            let key = c::session_key();
            {
                let j = open(dsn).unwrap();
                let writer = FencedWriter::from_acquire(key, Fence::from_raw(1));
                j.append(
                    &writer,
                    c::journal_event(
                        key,
                        1,
                        EventBody::TimerFired {
                            name: "anchor".into(),
                        },
                    ),
                )
                .unwrap();
            }
            let path = dsn.trim_start_matches("sqlite://");
            let conn = Connection::open(path).unwrap();
            conn.execute(
                "INSERT INTO golem_journal (tenant,subject,session,seq,event_id,epoch,fence,kind,body)
                 VALUES (?1,?2,?3,?4,?5,?6,NULL,?7,?8)",
                params![
                    hex_u128(key.tenant.raw()),
                    hex_u128(key.subject.raw()),
                    hex_u128(key.session.raw()),
                    2_i64,
                    hex_u128(999),
                    0_i64,
                    "future_kind",
                    r#"{"not":"a_journal_event"}"#,
                ],
            )
            .unwrap();
            drop(conn);

            let loaded = open(dsn).unwrap().load(key).unwrap();
            assert_eq!(loaded.len(), 2);
            assert!(matches!(loaded[0], DecodedEvent::Known(_)));
            match &loaded[1] {
                DecodedEvent::Unknown { kind, seq } => {
                    assert_eq!(kind, "future_kind");
                    assert_eq!(*seq, Seq::from_raw(2));
                }
                other => panic!("expected Unknown degradation, got {other:?}"),
            }
        });
    }

    /// The fork rules refuse cycles, but a store written before them can hold
    /// one. Reading it must fail, not walk it forever.
    #[test]
    fn a_fork_cycle_written_before_the_rules_fails_the_load() {
        let j = open("sqlite::memory:").unwrap();
        let session = |n: u128| {
            SessionKey::new(
                TenantId::from_raw(n),
                SubjectId::from_raw(n),
                SessionId::from_raw(n),
            )
        };
        let (alone, a, b) = (session(1), session(2), session(3));
        for (child, parent) in [(alone, alone), (a, b), (b, a)] {
            let (c, p) = (super::key_parts(child), super::key_parts(parent));
            j.lock()
                .execute(
                    "INSERT INTO golem_prefix
                     (child_tenant,child_subject,child_session,parent_tenant,parent_subject,parent_session,at_seq,segment)
                     VALUES (?1,?2,?3,?4,?5,?6,1,0)",
                    params![c.0, c.1, c.2, p.0, p.1, p.2],
                )
                .unwrap();
        }
        for key in [alone, a, b] {
            assert!(
                matches!(j.load(key), Err(JournalError::Backend(_))),
                "{key:?}"
            );
        }
    }

    #[test]
    fn rows_written_before_timestamps_decode_with_none() {
        let j = open("sqlite::memory:").unwrap();
        let key = c::session_key();
        let legacy_body = r#"{"event_id":1,"key":{"tenant":17,"subject":34,"session":51},"seq":1,"epoch":0,"fence":null,"injected_at_boundary":null,"body":{"kind":"user_message","body":{"text":{"inline":{"bytes":[104,105],"class":"customer_content"}},"interrupt":false,"client_msg_id":7,"source":"transport"}}}"#;
        j.lock()
            .execute(
                "INSERT INTO golem_journal (tenant,subject,session,seq,event_id,epoch,fence,kind,body,client_msg_id)
                 VALUES (?1,?2,?3,1,?4,0,NULL,'user_message',?5,?6)",
                params![
                    hex_u128(key.tenant.raw()),
                    hex_u128(key.subject.raw()),
                    hex_u128(key.session.raw()),
                    hex_u128(1),
                    legacy_body,
                    hex_u128(7),
                ],
            )
            .unwrap();
        let loaded = j.load(key).unwrap();
        assert_eq!(loaded.len(), 1);
        match &loaded[0] {
            DecodedEvent::Known(ev) => {
                assert_eq!(ev.seq, Seq::from_raw(1));
                assert_eq!(ev.timestamp_ms, None);
            }
            other => panic!("expected Known event, got {other:?}"),
        }
    }
}
