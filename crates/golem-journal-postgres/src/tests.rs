use std::sync::atomic::{AtomicU32, Ordering};

use golem_core::journal::conformance as c;
use golem_core::journal::{FencedWriter, JournalError, JournalPort};
use golem_core::types::*;
use sqlx::{Connection, PgConnection};

use super::{open, PostgresJournal};

/// Nothing listens here, so a connect fails at once instead of timing out.
const UNREACHABLE: &str = "postgres://golem@127.0.0.1:1/golem";

/// A schema of its own on the server `GOLEM_POSTGRES_TEST_URL` names, dropped
/// afterwards. `None` without the variable, which skips the test: a laptop
/// with no Postgres still runs everything else, and CI sets it.
struct Scratch {
    base: String,
    schema: String,
}

impl Scratch {
    fn new(label: &str) -> Option<Self> {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let base = std::env::var("GOLEM_POSTGRES_TEST_URL")
            .ok()
            .filter(|u| !u.is_empty())?;
        let schema = format!(
            "golem_t_{label}_{}_{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        );
        admin(&base, &format!("CREATE SCHEMA {schema}")).unwrap();
        Some(Self { base, schema })
    }

    fn url(&self) -> String {
        let sep = if self.base.contains('?') { '&' } else { '?' };
        format!("{}{sep}options[search_path]={}", self.base, self.schema)
    }

    fn open(&self) -> PostgresJournal {
        open(&self.url()).unwrap()
    }

    fn sql(&self, sql: &str) {
        admin(&self.url(), sql).unwrap();
    }

    fn count(&self, sql: &str) -> i64 {
        let url = self.url();
        runtime().block_on(async {
            let mut conn = PgConnection::connect(&url).await.unwrap();
            sqlx::query_scalar(sql).fetch_one(&mut conn).await.unwrap()
        })
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = admin(&self.base, &format!("DROP SCHEMA {} CASCADE", self.schema));
    }
}

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
}

fn admin(url: &str, sql: &str) -> Result<(), sqlx::Error> {
    runtime().block_on(async {
        let mut conn = PgConnection::connect(url).await?;
        sqlx::raw_sql(sql).execute(&mut conn).await.map(drop)
    })
}

fn timer(key: SessionKey, n: u128) -> JournalEvent {
    c::journal_event(
        key,
        n,
        EventBody::TimerFired {
            name: format!("t{n}"),
        },
    )
}

#[test]
fn a_dsn_that_is_not_postgres_is_refused() {
    for dsn in ["", "memory:", "sqlite::memory:", "golem.db", "mysql://h/db"] {
        assert_eq!(
            open(dsn).err(),
            Some(JournalError::Unavailable("not a postgres dsn")),
            "{dsn}"
        );
    }
}

#[test]
fn an_unreachable_server_fails_the_open() {
    assert!(matches!(open(UNREACHABLE), Err(JournalError::Backend(_))));
}

/// The caller this exists for: a service on tokio opening, using and dropping
/// the journal from async code, where blocking on or dropping a runtime
/// panics.
#[tokio::test]
async fn a_failed_open_inside_async_code_does_not_panic() {
    assert!(open(UNREACHABLE).is_err());
}

#[test]
fn the_journal_works_from_inside_async_code() {
    let Some(db) = Scratch::new("async") else {
        return;
    };
    let url = db.url();
    let key = c::session_key();
    let multi = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    for rt in [runtime(), multi] {
        let url = url.clone();
        rt.block_on(async move {
            let j = open(&url).unwrap();
            let w = FencedWriter::from_acquire(key, Fence::from_raw(1));
            let seq = j.append(&w, timer(key, 1)).unwrap();
            assert_eq!(c::known_at_seq(&j.load(key).unwrap(), seq).seq, seq);
            drop(j);
        });
    }
}

#[test]
fn postgres_holds_the_whole_port_contract() {
    let Some(db) = Scratch::new("suite") else {
        return;
    };
    c::suite(&db.open());
}

#[test]
fn every_event_body_survives_fenced_append() {
    let Some(db) = Scratch::new("fenced") else {
        return;
    };
    c::every_body_survives_fenced_append(&db.open(), c::session_key());
}

#[test]
fn every_input_event_body_survives_unfenced_append() {
    let Some(db) = Scratch::new("input") else {
        return;
    };
    c::every_input_body_survives_unfenced_append(&db.open(), c::session_key());
}

#[test]
fn a_retry_appends_once_and_reports_the_stored_seq() {
    let Some(db) = Scratch::new("retry") else {
        return;
    };
    c::a_retry_appends_once_and_returns_the_stored_seq(&db.open(), c::session_key());
}

#[test]
fn one_id_cannot_mean_two_messages() {
    let Some(db) = Scratch::new("conflict") else {
        return;
    };
    c::a_reused_id_with_different_content_is_refused(&db.open(), c::session_key());
}

#[test]
fn distinct_ids_are_distinct_messages() {
    let Some(db) = Scratch::new("distinct") else {
        return;
    };
    c::a_different_id_is_not_a_duplicate(&db.open(), c::session_key());
}

#[test]
fn every_event_body_survives_fenced_append_after_reopen() {
    let Some(db) = Scratch::new("reopen") else {
        return;
    };
    c::suite_across_reopen(|| db.open());
}

#[test]
fn every_input_event_body_survives_unfenced_append_after_reopen() {
    let Some(db) = Scratch::new("reinput") else {
        return;
    };
    c::input_bodies_survive_reopen(|| db.open());
}

#[test]
fn a_customer_content_payload_does_not_come_back_operational_after_reopen() {
    let Some(db) = Scratch::new("class") else {
        return;
    };
    c::customer_content_survives(&db.open());
    c::customer_content_survives_on_reload(&db.open());
}

#[test]
fn data_ref_and_tombstone_payloads_survive_fenced_append() {
    let Some(db) = Scratch::new("refs") else {
        return;
    };
    c::ref_and_tombstone_payloads_survive(&db.open());
}

#[test]
fn max_sized_ids_and_epoch_survive() {
    let Some(db) = Scratch::new("width") else {
        return;
    };
    c::max_width_ids_survive(&db.open());
}

/// Two handles are two replicas: separate pools, one database. Every append
/// has to land on its own sequence number, with none skipped.
#[test]
fn two_replicas_never_share_a_sequence_number() {
    let Some(db) = Scratch::new("race") else {
        return;
    };
    let key = c::session_key();
    let replicas = [db.open(), db.open()];
    let threads: Vec<_> = (0..4)
        .map(|t| {
            let j = replicas[t % 2].clone();
            std::thread::spawn(move || {
                (0..25)
                    .map(|i| {
                        j.append_input(timer(key, (t * 100 + i) as u128))
                            .unwrap()
                            .raw()
                    })
                    .collect::<Vec<_>>()
            })
        })
        .collect();
    let mut seqs: Vec<u64> = threads
        .into_iter()
        .flat_map(|t| t.join().unwrap())
        .collect();
    seqs.sort_unstable();
    assert_eq!(seqs, (1..=100).collect::<Vec<_>>());
}

/// Two holders racing to write a fresh session: one fence claims it and the
/// other is refused every time — never a backend error from both inserting.
#[test]
fn the_first_fence_wins_a_race_and_the_other_is_stale() {
    let Some(db) = Scratch::new("claim") else {
        return;
    };
    let key = c::session_key();
    let threads: Vec<_> = [1_u64, 2]
        .into_iter()
        .map(|fence| {
            let j = db.open();
            std::thread::spawn(move || {
                let w = FencedWriter::from_acquire(key, Fence::from_raw(fence));
                (0..20)
                    .map(|i| j.append(&w, timer(key, u128::from(fence) * 100 + i)))
                    .collect::<Vec<_>>()
            })
        })
        .collect();
    let mut outcomes: Vec<_> = threads.into_iter().map(|t| t.join().unwrap()).collect();
    outcomes.sort_by_key(|r| r.iter().filter(|o| o.is_ok()).count());
    assert!(outcomes[0]
        .iter()
        .all(|o| *o == Err(JournalError::StaleFence)));
    assert!(outcomes[1].iter().all(Result::is_ok));
}

#[test]
fn shredding_erases_the_bytes_not_only_the_access() {
    let Some(db) = Scratch::new("shred") else {
        return;
    };
    let j = db.open();
    let alice = SubjectId::from_raw(2);
    let bob = SubjectId::from_raw(3);
    let kept = j.store_sensitive(bob, b"bob's").unwrap();
    j.store_sensitive(alice, b"synthetic-secret").unwrap();
    j.shred_subject(alice).unwrap();
    let late = j.store_sensitive(alice, b"after the request").unwrap();
    assert!(j.get_ref(&late).is_tombstone());
    assert!(!j.get_ref(&kept).is_tombstone());
    assert_eq!(db.count("SELECT count(*) FROM golem_ref"), 1);
}

/// A shred the database refused leaves the bytes in place, so the erasure
/// must fail rather than report the subject erased.
#[test]
fn a_refused_shred_fails_the_erasure() {
    let Some(db) = Scratch::new("refused_shred") else {
        return;
    };
    let j = db.open();
    let alice = SubjectId::from_raw(2);
    j.store_sensitive(alice, b"synthetic-secret").unwrap();
    db.sql("DROP TABLE golem_shred");
    let policy = golem_core::governance::Config::builder()
        .shred_on_subject_deletion(true)
        .build();
    let out = golem_core::runtime::erase_subject(
        &policy,
        &j,
        None::<&golem_core::knowledge::MemoryKnowledge>,
        TenantId::from_raw(1),
        alice,
    );
    assert!(matches!(out, Err(JournalError::Backend(_))), "{out:?}");
    assert_eq!(db.count("SELECT count(*) FROM golem_ref"), 1);
}

/// A row written by a newer replica during a rolling deploy must degrade to
/// `Unknown`, not fail the load. No build of this one can write it, so the
/// test does.
#[test]
fn unknown_kind_rows_decode_to_unknown() {
    let Some(db) = Scratch::new("unknown") else {
        return;
    };
    let key = c::session_key();
    let j = db.open();
    j.append(
        &FencedWriter::from_acquire(key, Fence::from_raw(1)),
        timer(key, 1),
    )
    .unwrap();
    let hex = |v: u128| format!("decode('{v:032x}', 'hex')");
    db.sql(&format!(
        "INSERT INTO golem_journal (tenant_id, subject_id, session_id, seq, event_id, epoch, kind, body)
         VALUES ({}, {}, {}, 2, {}, 0, 'future_kind', '{{\"not\":\"a_journal_event\"}}')",
        hex(key.tenant.raw()),
        hex(key.subject.raw()),
        hex(key.session.raw()),
        hex(999),
    ));
    let loaded = j.load(key).unwrap();
    assert_eq!(loaded.len(), 2);
    assert!(matches!(loaded[0], DecodedEvent::Known(_)));
    assert_eq!(
        loaded[1],
        DecodedEvent::Unknown {
            kind: "future_kind".into(),
            seq: Seq::from_raw(2),
        }
    );
}

/// Forked children are sessions too, before they have a row of their own.
#[test]
fn list_keys_names_journaled_and_forked_sessions_once() {
    let Some(db) = Scratch::new("keys") else {
        return;
    };
    let j = db.open();
    let parent = c::session_key();
    let child = c::boundary_session_key();
    j.append_input(timer(parent, 1)).unwrap();
    j.append_input(timer(parent, 2)).unwrap();
    j.fork_prefix(parent, Seq::from_raw(1), child).unwrap();
    assert_eq!(j.list_keys().unwrap(), vec![parent, child]);
    assert_eq!(j.load(child).unwrap().len(), 1);
}

/// The fork rules refuse cycles, but a store written before them can hold one.
/// Reading it must fail, not spin until the timeout.
#[test]
fn a_fork_cycle_written_before_the_rules_fails_the_load() {
    let Some(db) = Scratch::new("cycle") else {
        return;
    };
    let j = db.open();
    let session = |n: u128| {
        SessionKey::new(
            TenantId::from_raw(n),
            SubjectId::from_raw(n),
            SessionId::from_raw(n),
        )
    };
    let (alone, a, b) = (session(1), session(2), session(3));
    j.append_input(timer(a, 1)).unwrap();
    let hex = |v: u128| format!("decode('{v:032x}', 'hex')");
    let ids = |k: SessionKey| {
        format!(
            "{}, {}, {}",
            hex(k.tenant.raw()),
            hex(k.subject.raw()),
            hex(k.session.raw())
        )
    };
    for (child, parent) in [(alone, alone), (a, b), (b, a)] {
        db.sql(&format!(
            "INSERT INTO golem_prefix
               (child_tenant, child_subject, child_session,
                parent_tenant, parent_subject, parent_session, at_seq, segment)
             VALUES ({}, {}, 1, 0)",
            ids(child),
            ids(parent),
        ));
    }
    for key in [alone, a, b] {
        assert!(
            matches!(j.load(key), Err(JournalError::Backend(_))),
            "{key:?}"
        );
        assert!(
            matches!(j.load_page(key, 1, 10), Err(JournalError::Backend(_))),
            "a page past the first event, {key:?}"
        );
    }
}

/// Text a log is handed can carry NUL. `jsonb` would refuse it.
#[test]
fn a_nul_in_user_text_is_stored() {
    let Some(db) = Scratch::new("nul") else {
        return;
    };
    let j = db.open();
    let key = c::session_key();
    let body = EventBody::UserMessage {
        text: Payload::inline_text("a\u{0}b", Class::CustomerContent),
        interrupt: false,
        client_msg_id: ClientMsgId::from_raw(1),
        source: EventSource::Transport,
        attachments: Vec::new(),
    };
    let seq = j
        .append_input(c::journal_event(key, 1, body.clone()))
        .unwrap();
    assert_eq!(c::known_at_seq(&j.load(key).unwrap(), seq).body, body);
}

/// Every replica applies the schema on start. Doing it twice, or from two
/// handles at once, must be harmless.
#[test]
fn opening_concurrently_applies_the_schema_once() {
    let Some(db) = Scratch::new("migrate") else {
        return;
    };
    let url = db.url();
    let threads: Vec<_> = (0..4)
        .map(|_| {
            let url = url.clone();
            std::thread::spawn(move || open(&url).map(drop))
        })
        .collect();
    for t in threads {
        assert_eq!(t.join().unwrap(), Ok(()));
    }
}
