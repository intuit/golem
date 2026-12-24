//! `JournalPort` over Postgres: the journal for more than one replica.
//!
//! Lives outside `golem-core` for the same reason the SQLite adapter does —
//! depending on the port must not link a driver — and is held to the same
//! [`conformance`](golem_core::journal::conformance) claims.
//!
//! The port is synchronous and sqlx is not, and callers reach the journal from
//! inside tokio runtimes of their own, where blocking on another runtime
//! panics. So the journal owns a small runtime: each call spawns its query
//! there and waits on a plain channel, which behaves the same from a test
//! thread, a `spawn_blocking` closure, or an async task.
//!
//! Every write to a session first takes a transaction-scoped advisory lock on
//! that session, so two replicas assigning the next sequence number, checking
//! the fence, or deduplicating an input cannot interleave. The primary key and
//! the unique index on `client_msg_id` back the lock up; they do not replace
//! it.

#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![deny(clippy::unwrap_used, clippy::expect_used)]

use std::future::Future;
use std::sync::{mpsc, Arc};
use std::time::Duration;

use golem_core::journal::{CheckpointLoad, CowHandle, FencedWriter, JournalError, JournalPort};
use golem_core::types::*;
use sqlx::postgres::{PgArguments, PgConnectOptions, PgPool, PgPoolOptions};
use sqlx::{Executor, Postgres};
use tokio::runtime::Runtime;

type PgQuery = sqlx::query::Query<'static, Postgres, PgArguments>;

/// The tables this adapter reads and writes. [`open`] applies them.
pub const SCHEMA: &str = include_str!("../schema.sql");

/// How long one journal call may take, waiting for a connection included.
///
/// The caller's thread is blocked for all of it, so an unreachable database
/// has to become an error rather than a hang.
const TIMEOUT: Duration = Duration::from_secs(15);

/// How long a call waits for a pooled connection. Inside [`TIMEOUT`] with
/// room to spare, so an unreachable server is reported as the connect failure
/// it is rather than as a call that timed out.
const ACQUIRE_TIMEOUT: Duration = Duration::from_secs(10);

/// Connections per journal handle. Two replicas at this size sit well inside
/// the connection limit of the smallest Aurora Serverless v2 capacity.
const MAX_CONNECTIONS: u32 = 16;

/// Advisory locks taken with two `int4` keys never collide with the single
/// `bigint` keys sessions use, so the schema and subject locks live there.
const SCHEMA_LOCK: i32 = 1;
const SUBJECT_LOCK: i32 = 2;
const LOCK_SPACE: i32 = 0x676f_6c65;

/// Durable journal backed by Postgres, safe to share between replicas.
///
/// Complete: enforces the write fence, assigns sequence numbers, deduplicates
/// input by `client_msg_id`, supports fork and export, and shredding erases
/// the stored bytes rather than only hiding them. All clones share one
/// connection pool.
#[derive(Clone)]
pub struct PostgresJournal {
    inner: Arc<Inner>,
}

// Field order is drop order: the pool closes while its runtime still runs.
struct Inner {
    pool: PgPool,
    bridge: Bridge,
}

/// The journal's private runtime.
struct Bridge(Option<Runtime>);

impl Bridge {
    fn new() -> Result<Self, JournalError> {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .thread_name("golem-journal-pg")
            .enable_all()
            .build()
            .map(|rt| Self(Some(rt)))
            .map_err(|e| JournalError::Backend(format!("postgres journal runtime: {e}")))
    }

    /// Run `fut` on this runtime and block the calling thread until it ends.
    fn run<T: Send + 'static>(
        &self,
        fut: impl Future<Output = Result<T, JournalError>> + Send + 'static,
    ) -> Result<T, JournalError> {
        let Some(rt) = &self.0 else {
            return Err(JournalError::Unavailable("postgres journal is shut down"));
        };
        let (tx, rx) = mpsc::sync_channel(1);
        rt.spawn(async move {
            let out = tokio::time::timeout(TIMEOUT, fut)
                .await
                .unwrap_or(Err(JournalError::Unavailable("postgres journal timed out")));
            let _ = tx.send(out);
        });
        rx.recv().unwrap_or(Err(JournalError::Unavailable(
            "postgres journal runtime stopped",
        )))
    }
}

impl Drop for Bridge {
    fn drop(&mut self) {
        // `Runtime`'s own drop waits for its workers, which panics on a thread
        // that is driving async code — and a journal is routinely dropped from
        // one.
        if let Some(rt) = self.0.take() {
            rt.shutdown_background();
        }
    }
}

impl PostgresJournal {
    /// Connect, and create the tables in [`SCHEMA`] if they are not there.
    ///
    /// Takes any `postgres://` or `postgresql://` URL sqlx accepts, including
    /// `sslmode=require` and `options[search_path]=<schema>` to keep the
    /// tables out of `public`.
    ///
    /// # Errors
    ///
    /// [`JournalError::Unavailable`] for a DSN that is not a Postgres URL, and
    /// [`JournalError::Backend`] if the server cannot be reached or migrated.
    pub fn open(url: &str) -> Result<Self, JournalError> {
        let url = match Dsn::parse(url) {
            Dsn::Remote(url) if url.starts_with("postgres") => url,
            _ => return Err(JournalError::Unavailable("not a postgres dsn")),
        };
        let options: PgConnectOptions = url
            .parse()
            .map_err(|e: sqlx::Error| JournalError::Backend(format!("postgres dsn: {e}")))?;
        let bridge = Bridge::new()?;
        let pool = bridge.run(async move {
            let pool = PgPoolOptions::new()
                .max_connections(MAX_CONNECTIONS)
                .acquire_timeout(ACQUIRE_TIMEOUT)
                .connect_with(options)
                .await
                .map_err(backend)?;
            let mut tx = pool.begin().await.map_err(backend)?;
            // `CREATE … IF NOT EXISTS` is not safe against itself: two
            // replicas starting together can both pass the check, and one
            // then fails on the catalog's unique index. The lock makes them
            // take turns.
            sqlx::query("SELECT pg_advisory_xact_lock($1, $2)")
                .bind(LOCK_SPACE)
                .bind(SCHEMA_LOCK)
                .execute(&mut *tx)
                .await
                .map_err(backend)?;
            // A bare `&str` carries no arguments, so it goes over the simple
            // query protocol, which is the one that takes several statements.
            (&mut *tx).execute(SCHEMA).await.map_err(backend)?;
            tx.commit().await.map_err(backend)?;
            Ok(pool)
        })?;
        Ok(Self {
            inner: Arc::new(Inner { pool, bridge }),
        })
    }

    fn run<T: Send + 'static, F>(&self, op: impl FnOnce(PgPool) -> F) -> Result<T, JournalError>
    where
        F: Future<Output = Result<T, JournalError>> + Send + 'static,
    {
        self.inner.bridge.run(op(self.inner.pool.clone()))
    }
}

/// Open a Postgres-backed journal, creating the schema if needed.
///
/// # Errors
///
/// See [`PostgresJournal::open`].
pub fn open(url: &str) -> Result<PostgresJournal, JournalError> {
    PostgresJournal::open(url)
}

fn backend(e: sqlx::Error) -> JournalError {
    JournalError::Backend(e.to_string())
}

fn id(v: u128) -> Vec<u8> {
    v.to_be_bytes().to_vec()
}

fn from_id(bytes: &[u8]) -> Result<u128, JournalError> {
    <[u8; 16]>::try_from(bytes)
        .map(u128::from_be_bytes)
        .map_err(|_| JournalError::Backend(format!("a stored id is {} bytes", bytes.len())))
}

struct Key {
    tenant: Vec<u8>,
    subject: Vec<u8>,
    session: Vec<u8>,
}

impl Key {
    fn of(key: SessionKey) -> Self {
        Self {
            tenant: id(key.tenant.raw()),
            subject: id(key.subject.raw()),
            session: id(key.session.raw()),
        }
    }
}

/// Fold 128 bits into an advisory lock key. A collision serializes two
/// unrelated writers; it never lets two writers in at once.
fn fold(v: u128) -> i64 {
    ((v >> 64) as u64 ^ v as u64) as i64
}

fn lock_session(key: SessionKey) -> PgQuery {
    let mixed =
        key.tenant.raw() ^ key.subject.raw().rotate_left(43) ^ key.session.raw().rotate_left(86);
    sqlx::query("SELECT pg_advisory_xact_lock($1)").bind(fold(mixed))
}

fn lock_subject(subject: SubjectId) -> PgQuery {
    let folded = fold(subject.raw());
    sqlx::query("SELECT pg_advisory_xact_lock($1, $2)")
        .bind(LOCK_SPACE + SUBJECT_LOCK)
        .bind(((folded >> 32) ^ folded) as i32)
}

fn encode(ev: &JournalEvent) -> Result<String, JournalError> {
    serde_json::to_string(ev).map_err(|e| JournalError::Backend(e.to_string()))
}

fn decode_row(body: &str, seq: i64, kind: &str) -> DecodedEvent {
    match serde_json::from_str::<JournalEvent>(body) {
        Ok(event) => DecodedEvent::Known(event),
        Err(_) => DecodedEvent::Unknown {
            kind: kind.to_string(),
            seq: Seq::from_raw(seq as u64),
        },
    }
}

/// One past the session's own last event or, for a fork with none yet, one
/// past the prefix it inherited.
const NEXT_SEQ: &str = "
SELECT GREATEST(
  (SELECT COALESCE(MAX(seq), 0) FROM golem_journal
    WHERE tenant_id = $1 AND subject_id = $2 AND session_id = $3),
  (SELECT COALESCE(MAX(at_seq), 0) FROM golem_prefix
    WHERE child_tenant = $1 AND child_subject = $2 AND child_session = $3)) + 1";

fn next_seq(
    k: &Key,
) -> sqlx::query::QueryScalar<'_, sqlx::Postgres, i64, sqlx::postgres::PgArguments> {
    sqlx::query_scalar(NEXT_SEQ)
        .bind(&k.tenant)
        .bind(&k.subject)
        .bind(&k.session)
}

fn insert(event: &JournalEvent, client_msg_id: Option<Vec<u8>>) -> Result<PgQuery, JournalError> {
    let k = Key::of(event.key);
    Ok(sqlx::query(
        "INSERT INTO golem_journal
           (tenant_id, subject_id, session_id, seq, event_id, epoch, fence, kind, body, client_msg_id)
         VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)",
    )
    .bind(k.tenant)
    .bind(k.subject)
    .bind(k.session)
    .bind(event.seq.raw() as i64)
    .bind(id(event.event_id.raw()))
    .bind(event.epoch.raw() as i64)
    .bind(event.fence.map(|f| f.raw() as i64))
    .bind(event.body.kind_name())
    .bind(encode(event)?)
    .bind(client_msg_id))
}

fn limit_i64(n: usize) -> i64 {
    i64::try_from(n).unwrap_or(i64::MAX)
}

/// Each ancestor's rows through the point the chain inherits from it, oldest
/// first, then the session's own, from position `$4` for at most `$5`: one
/// statement, so one snapshot.
///
/// `bound > 0` ends every cycle the fork rules allow: one can only close
/// through a session that was empty when forked from, so its edge is at 0. A
/// session repeating above 0 is a cycle written before those rules: `CYCLE`
/// (Postgres 14+) stops there and the last column fails the load. That row
/// is kept outside the page, so every page of a looping chain fails.
const LOAD_PAGE: &str = "
WITH RECURSIVE chain (tenant_id, subject_id, session_id, bound, depth) AS (
  SELECT $1::bytea, $2::bytea, $3::bytea, 9223372036854775807::bigint, 0
  UNION ALL
  SELECT p.parent_tenant, p.parent_subject, p.parent_session, LEAST(c.bound, p.at_seq), c.depth + 1
    FROM chain c
    JOIN golem_prefix p
      ON p.child_tenant = c.tenant_id
     AND p.child_subject = c.subject_id
     AND p.child_session = c.session_id
   WHERE c.bound > 0
) CYCLE tenant_id, subject_id, session_id SET looped USING path,
linked AS (
  SELECT j.seq, j.kind, j.body, c.looped AND c.bound > 0 AS loops, c.depth
    FROM chain c
    LEFT JOIN golem_journal j
      ON NOT c.looped
     AND j.tenant_id = c.tenant_id
     AND j.subject_id = c.subject_id
     AND j.session_id = c.session_id
     AND j.seq <= c.bound
)
SELECT seq, kind, body, loops FROM (
  SELECT seq, kind, body, loops, depth FROM linked WHERE loops
  UNION ALL
  (SELECT seq, kind, body, loops, depth FROM linked WHERE seq IS NOT NULL
    ORDER BY depth DESC, seq OFFSET $4 LIMIT $5)
) page
ORDER BY loops DESC, depth DESC, seq";

/// A [`LOAD_PAGE`] row: seq, kind and body, all null for a loop, then whether
/// the chain loops there.
type LoadRow = (Option<i64>, Option<String>, Option<String>, bool);

/// Every journaled or forked session after `$1, $2, $3` (all of them when
/// `$1` is null), in the byte order of the ids, which is their u128 order.
const LIST_KEYS_PAGE: &str = "
SELECT tenant_id, subject_id, session_id FROM (
  SELECT tenant_id, subject_id, session_id FROM golem_journal
  UNION
  SELECT child_tenant, child_subject, child_session FROM golem_prefix
) k
 WHERE $1::bytea IS NULL OR (tenant_id, subject_id, session_id) > ($1, $2, $3)
ORDER BY 1, 2, 3
LIMIT $4";

impl JournalPort for PostgresJournal {
    fn append(&self, writer: &FencedWriter, mut event: JournalEvent) -> Result<Seq, JournalError> {
        let key = writer.key;
        let fence = writer.fence();
        self.run(|pool| async move {
            let k = Key::of(key);
            let mut tx = pool.begin().await.map_err(backend)?;
            lock_session(key).execute(&mut *tx).await.map_err(backend)?;
            let current: Option<i64> = sqlx::query_scalar(
                "SELECT fence FROM golem_lease
                  WHERE tenant_id = $1 AND subject_id = $2 AND session_id = $3",
            )
            .bind(&k.tenant)
            .bind(&k.subject)
            .bind(&k.session)
            .fetch_optional(&mut *tx)
            .await
            .map_err(backend)?;
            let next = next_seq(&k).fetch_one(&mut *tx).await.map_err(backend)?;
            match current {
                Some(f) if f != fence.raw() as i64 => return Err(JournalError::StaleFence),
                Some(_) => {}
                None => {
                    sqlx::query(
                        "INSERT INTO golem_lease (tenant_id, subject_id, session_id, fence)
                         VALUES ($1, $2, $3, $4)",
                    )
                    .bind(&k.tenant)
                    .bind(&k.subject)
                    .bind(&k.session)
                    .bind(fence.raw() as i64)
                    .execute(&mut *tx)
                    .await
                    .map_err(backend)?;
                }
            }
            let seq = Seq::from_raw(next as u64);
            event.seq = seq;
            event.fence = Some(fence);
            event.key = key;
            insert(&event, None)?
                .execute(&mut *tx)
                .await
                .map_err(backend)?;
            tx.commit().await.map_err(backend)?;
            Ok(seq)
        })
    }

    fn append_input(&self, mut event: JournalEvent) -> Result<Seq, JournalError> {
        self.run(|pool| async move {
            let k = Key::of(event.key);
            let msg_id = event.body.client_msg_id();
            let mut tx = pool.begin().await.map_err(backend)?;
            lock_session(event.key)
                .execute(&mut *tx)
                .await
                .map_err(backend)?;
            if let Some(msg) = msg_id {
                let found: Option<(String, i64)> = sqlx::query_as(
                    "SELECT body, seq FROM golem_journal
                      WHERE tenant_id = $1 AND subject_id = $2 AND session_id = $3
                        AND client_msg_id = $4",
                )
                .bind(&k.tenant)
                .bind(&k.subject)
                .bind(&k.session)
                .bind(id(msg.raw()))
                .fetch_optional(&mut *tx)
                .await
                .map_err(backend)?;
                if let Some((stored, seq)) = found {
                    // The body, not the row: `event_id` is minted per attempt
                    // and `seq` is assigned here, so comparing rows would call
                    // every retry a conflict.
                    let same = serde_json::from_str::<JournalEvent>(&stored)
                        .map(|prior| prior.body == event.body)
                        .unwrap_or(false);
                    if !same {
                        return Err(JournalError::Conflict(msg));
                    }
                    return Ok(Seq::from_raw(seq as u64));
                }
            }
            let next = next_seq(&k).fetch_one(&mut *tx).await.map_err(backend)?;
            let seq = Seq::from_raw(next as u64);
            event.seq = seq;
            event.fence = None;
            insert(&event, msg_id.map(|m| id(m.raw())))?
                .execute(&mut *tx)
                .await
                .map_err(backend)?;
            tx.commit().await.map_err(backend)?;
            Ok(seq)
        })
    }

    fn load(&self, key: SessionKey) -> Result<Vec<DecodedEvent>, JournalError> {
        self.load_page(key, 0, usize::MAX)
    }

    fn load_page(
        &self,
        key: SessionKey,
        offset: usize,
        limit: usize,
    ) -> Result<Vec<DecodedEvent>, JournalError> {
        self.run(|pool| async move {
            let k = Key::of(key);
            let rows: Vec<LoadRow> = sqlx::query_as(LOAD_PAGE)
                .bind(&k.tenant)
                .bind(&k.subject)
                .bind(&k.session)
                .bind(limit_i64(offset))
                .bind(limit_i64(limit))
                .fetch_all(&pool)
                .await
                .map_err(backend)?;
            let mut out = Vec::with_capacity(rows.len());
            for (seq, kind, body, loops) in rows {
                if loops {
                    return Err(JournalError::Backend("the fork chain loops".into()));
                }
                if let (Some(seq), Some(kind), Some(body)) = (seq, kind, body) {
                    out.push(decode_row(&body, seq, &kind));
                }
            }
            Ok(out)
        })
    }

    fn load_from_checkpoint(&self, key: SessionKey) -> Result<CheckpointLoad, JournalError> {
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
        let segment = self.run(|pool| async move {
            let (p, c) = (Key::of(parent), Key::of(child));
            let mut tx = pool.begin().await.map_err(backend)?;
            // The child's lock, the one its appends take: none can land
            // between the check and the insert. The parent needs none — its
            // last sequence number only grows.
            lock_session(child)
                .execute(&mut *tx)
                .await
                .map_err(backend)?;
            let taken: bool = sqlx::query_scalar(
                "SELECT EXISTS (SELECT 1 FROM golem_journal
                                 WHERE tenant_id = $1 AND subject_id = $2 AND session_id = $3)
                     OR EXISTS (SELECT 1 FROM golem_prefix
                                 WHERE child_tenant = $1 AND child_subject = $2
                                   AND child_session = $3)",
            )
            .bind(&c.tenant)
            .bind(&c.subject)
            .bind(&c.session)
            .fetch_one(&mut *tx)
            .await
            .map_err(backend)?;
            if taken {
                return Err(JournalError::ForkRefused(
                    "the child session already has history",
                ));
            }
            let parent_next = next_seq(&p).fetch_one(&mut *tx).await.map_err(backend)?;
            if at.raw() > (parent_next - 1) as u64 {
                return Err(JournalError::ForkRefused(
                    "at is past the parent's last event",
                ));
            }
            let segment = sqlx::query_scalar::<_, i64>(
                "INSERT INTO golem_prefix
                   (child_tenant, child_subject, child_session,
                    parent_tenant, parent_subject, parent_session, at_seq, segment)
                 VALUES ($1, $2, $3, $4, $5, $6, $7, nextval('golem_segment'))
                 RETURNING segment",
            )
            .bind(c.tenant)
            .bind(c.subject)
            .bind(c.session)
            .bind(p.tenant)
            .bind(p.subject)
            .bind(p.session)
            .bind(at.raw() as i64)
            .fetch_one(&mut *tx)
            .await
            .map_err(backend)?;
            tx.commit().await.map_err(backend)?;
            Ok(segment)
        })?;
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
        let bytes = bytes.to_vec();
        self.run(|pool| async move {
            let mut tx = pool.begin().await.map_err(backend)?;
            lock_subject(subject)
                .execute(&mut *tx)
                .await
                .map_err(backend)?;
            // A shredded subject stays shredded: its new bytes would be
            // unreadable, and keeping them would undo the erasure.
            sqlx::query(
                "INSERT INTO golem_ref (subject, digest, bytes, class)
                 SELECT $1, $2, $3, 'sensitive'
                  WHERE NOT EXISTS (SELECT 1 FROM golem_shred WHERE subject = $1)
                 ON CONFLICT (subject, digest) DO UPDATE SET bytes = EXCLUDED.bytes",
            )
            .bind(id(subject.raw()))
            .bind(digest.bytes().to_vec())
            .bind(bytes)
            .execute(&mut *tx)
            .await
            .map_err(backend)?;
            tx.commit().await.map_err(backend)
        })?;
        Ok(DataRef {
            digest,
            class: Class::Sensitive,
            source_subject: subject,
        })
    }

    fn get_ref(&self, r: &DataRef) -> Payload {
        let (subject, digest) = (r.source_subject, r.digest);
        let found = self.run(|pool| async move {
            sqlx::query_scalar::<_, Option<Vec<u8>>>(
                "SELECT bytes FROM golem_ref
                  WHERE subject = $1 AND digest = $2
                    AND NOT EXISTS (SELECT 1 FROM golem_shred WHERE subject = $1)",
            )
            .bind(id(subject.raw()))
            .bind(digest.bytes().to_vec())
            .fetch_optional(&pool)
            .await
            .map_err(backend)
        });
        match found {
            Ok(Some(Some(bytes))) => Payload::Inline {
                bytes,
                class: r.class,
            },
            _ => Payload::Tombstone {
                digest: r.digest,
                class: r.class,
            },
        }
    }

    fn shred_subject(&self, subject: SubjectId) -> Result<(), JournalError> {
        self.run(|pool| async move {
            let mut tx = pool.begin().await.map_err(backend)?;
            lock_subject(subject)
                .execute(&mut *tx)
                .await
                .map_err(backend)?;
            sqlx::query("INSERT INTO golem_shred (subject) VALUES ($1) ON CONFLICT DO NOTHING")
                .bind(id(subject.raw()))
                .execute(&mut *tx)
                .await
                .map_err(backend)?;
            sqlx::query("DELETE FROM golem_ref WHERE subject = $1")
                .bind(id(subject.raw()))
                .execute(&mut *tx)
                .await
                .map_err(backend)?;
            tx.commit().await.map_err(backend)
        })
    }

    fn pending_deliveries(&self) -> Vec<DeliveryObligation> {
        let rows = self.run(|pool| async move {
            sqlx::query_as::<_, (i64, String)>(
                "SELECT j.seq, j.body FROM golem_journal j
                  WHERE j.kind = 'terminal'
                    AND NOT EXISTS (SELECT 1 FROM golem_delivery d WHERE d.event_id = j.event_id)
                  ORDER BY j.tenant_id, j.subject_id, j.session_id, j.seq",
            )
            .fetch_all(&pool)
            .await
            .map_err(backend)
        });
        rows.unwrap_or_default()
            .into_iter()
            .filter_map(|(seq, body)| match decode_row(&body, seq, "terminal") {
                DecodedEvent::Known(ev) => Some(DeliveryObligation {
                    event_id: ev.event_id,
                    at_seq: ev.seq,
                    destination: "pinned://allowlist".into(),
                    acked: false,
                }),
                DecodedEvent::Unknown { .. } => None,
            })
            .collect()
    }

    fn ack_delivery(&self, event_id: EventId, _result: DeliveryResult) -> Result<(), JournalError> {
        self.run(|pool| async move {
            sqlx::query("INSERT INTO golem_delivery (event_id) VALUES ($1) ON CONFLICT DO NOTHING")
                .bind(id(event_id.raw()))
                .execute(&pool)
                .await
                .map(drop)
                .map_err(backend)
        })
    }

    fn list_keys(&self) -> Result<Vec<SessionKey>, JournalError> {
        self.list_keys_page(None, usize::MAX)
    }

    fn list_keys_page(
        &self,
        after: Option<SessionKey>,
        limit: usize,
    ) -> Result<Vec<SessionKey>, JournalError> {
        let after = after.map(Key::of);
        let rows = self.run(|pool| async move {
            sqlx::query_as::<_, (Vec<u8>, Vec<u8>, Vec<u8>)>(LIST_KEYS_PAGE)
                .bind(after.as_ref().map(|k| k.tenant.clone()))
                .bind(after.as_ref().map(|k| k.subject.clone()))
                .bind(after.as_ref().map(|k| k.session.clone()))
                .bind(limit_i64(limit))
                .fetch_all(&pool)
                .await
                .map_err(backend)
        })?;
        rows.into_iter()
            .map(|(t, s, sess)| {
                Ok(SessionKey::new(
                    TenantId::from_raw(from_id(&t)?),
                    SubjectId::from_raw(from_id(&s)?),
                    SessionId::from_raw(from_id(&sess)?),
                ))
            })
            .collect()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests;
