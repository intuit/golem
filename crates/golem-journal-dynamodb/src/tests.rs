use std::sync::atomic::{AtomicU32, Ordering};

use aws_sdk_dynamodb::types::{
    AttributeDefinition, BillingMode, KeySchemaElement, KeyType, ScalarAttributeType,
};
use golem_core::journal::conformance as c;
use golem_core::journal::{FencedWriter, JournalError, JournalPort};
use golem_core::types::*;

use super::{
    connect, event_sk, hex, open, path_style, ref_pk, s, session_pk, DynamoJournal, Store, Target,
    INLINE_MAX, PARTITION_KEY, SHRED, SORT_KEY,
};

/// Nothing listens here, so a connect fails at once instead of timing out.
const UNREACHABLE: &str = "dynamodb://t?bucket=b&region=us-east-1&endpoint=http://127.0.0.1:1";

/// A table and a bucket of their own on the emulators
/// `GOLEM_DYNAMODB_TEST_ENDPOINT` (and, if S3 answers elsewhere,
/// `GOLEM_DYNAMODB_TEST_S3_ENDPOINT`) name, deleted afterwards. `None` without
/// the variable, which skips the test: a laptop with neither emulator still
/// runs everything else, and CI sets it. Credentials come from the usual
/// `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`.
struct Scratch {
    url: String,
    store: Store,
}

impl Scratch {
    fn new(label: &str) -> Option<Self> {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let endpoint = std::env::var("GOLEM_DYNAMODB_TEST_ENDPOINT")
            .ok()
            .filter(|u| !u.is_empty())?;
        let s3_endpoint = std::env::var("GOLEM_DYNAMODB_TEST_S3_ENDPOINT")
            .ok()
            .filter(|u| !u.is_empty())
            .unwrap_or_else(|| endpoint.clone());
        // Valid as both a table and a bucket name.
        let name = format!(
            "golem-t-{label}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        );
        let target = Target {
            table: name.clone(),
            bucket: name.clone(),
            region: Some("us-east-1".into()),
            endpoint: Some(endpoint.clone()),
            s3_endpoint: Some(s3_endpoint.clone()),
        };
        let store = runtime().block_on(async {
            let store = connect(target).await;
            let attr = |name: &str| {
                AttributeDefinition::builder()
                    .attribute_name(name)
                    .attribute_type(ScalarAttributeType::S)
                    .build()
                    .unwrap()
            };
            let schema = |name: &str, kind| {
                KeySchemaElement::builder()
                    .attribute_name(name)
                    .key_type(kind)
                    .build()
                    .unwrap()
            };
            store
                .ddb
                .create_table()
                .table_name(&store.table)
                .attribute_definitions(attr(PARTITION_KEY))
                .attribute_definitions(attr(SORT_KEY))
                .key_schema(schema(PARTITION_KEY, KeyType::Hash))
                .key_schema(schema(SORT_KEY, KeyType::Range))
                .billing_mode(BillingMode::PayPerRequest)
                .send()
                .await
                .unwrap();
            store
                .s3
                .create_bucket()
                .bucket(&store.bucket)
                .send()
                .await
                .unwrap();
            store
        });
        let url = format!(
            "dynamodb://{name}?bucket={name}&region=us-east-1&endpoint={endpoint}&s3_endpoint={s3_endpoint}"
        );
        Some(Self { url, store })
    }

    fn open(&self) -> DynamoJournal {
        open(&self.url).unwrap()
    }

    /// The sort keys stored under `pk`.
    fn sort_keys(&self, pk: &str) -> Vec<String> {
        let store = self.store.clone();
        let pk = pk.to_string();
        runtime().block_on(async move {
            store
                .query(&pk, None)
                .await
                .unwrap()
                .iter()
                .map(|item| super::text(item, SORT_KEY).unwrap().to_string())
                .collect()
        })
    }

    /// The object keys in the bucket that start with `prefix`.
    fn objects(&self, prefix: &str) -> Vec<String> {
        let store = self.store.clone();
        let prefix = prefix.to_string();
        runtime().block_on(async move { list(&store, &prefix).await })
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let store = self.store.clone();
        runtime().block_on(async move {
            for object in list(&store, "").await {
                let _ = store.remove(&object).await;
            }
            let _ = store.s3.delete_bucket().bucket(&store.bucket).send().await;
            let _ = store
                .ddb
                .delete_table()
                .table_name(&store.table)
                .send()
                .await;
        });
    }
}

async fn list(store: &Store, prefix: &str) -> Vec<String> {
    let out = store
        .s3
        .list_objects_v2()
        .bucket(&store.bucket)
        .prefix(prefix)
        .send()
        .await
        .unwrap();
    out.contents()
        .iter()
        .filter_map(|o| o.key().map(str::to_string))
        .collect()
}

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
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

fn user_text(key: SessionKey, n: u128, text: &str) -> JournalEvent {
    c::journal_event(
        key,
        n,
        EventBody::UserMessage {
            text: Payload::inline_text(text, Class::CustomerContent),
            interrupt: false,
            client_msg_id: ClientMsgId::from_raw(n),
            source: EventSource::Transport,
            attachments: Vec::new(),
        },
    )
}

#[test]
fn a_dsn_that_is_not_dynamodb_is_refused() {
    for dsn in [
        "",
        "memory:",
        "sqlite::memory:",
        "golem.db",
        "postgres://h/db",
    ] {
        assert_eq!(
            open(dsn).err(),
            Some(JournalError::Unavailable("not a dynamodb dsn")),
            "{dsn}"
        );
    }
}

/// A misspelt parameter must not quietly fall back to the real service.
#[test]
fn a_malformed_dsn_is_refused() {
    for dsn in [
        "dynamodb://",
        "dynamodb://?bucket=b",
        "dynamodb://t",
        "dynamodb://t?bucket",
        "dynamodb://t?bucket=b&endpiont=http://localhost:8000",
    ] {
        assert!(matches!(open(dsn), Err(JournalError::Backend(_))), "{dsn}");
    }
}

#[test]
fn a_dsn_names_the_table_the_bucket_and_the_endpoints() {
    assert_eq!(
        Target::parse("dynamodb://golem?bucket=blobs&region=us-west-2").unwrap(),
        Target {
            table: "golem".into(),
            bucket: "blobs".into(),
            region: Some("us-west-2".into()),
            endpoint: None,
            s3_endpoint: None,
        }
    );
    let local = Target::parse(
        "dynamodb://t?bucket=b&endpoint=http://localhost:8000&s3_endpoint=http://localhost:9000",
    )
    .unwrap();
    assert_eq!(local.endpoint.as_deref(), Some("http://localhost:8000"));
    assert_eq!(local.s3_endpoint.as_deref(), Some("http://localhost:9000"));
}

#[test]
fn an_unreachable_service_fails_the_open() {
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
    let key = c::session_key();
    let multi = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    for (i, rt) in [runtime(), multi].into_iter().enumerate() {
        let url = db.url.clone();
        rt.block_on(async move {
            let j = open(&url).unwrap();
            let w = FencedWriter::from_acquire(key, Fence::from_raw(1));
            let seq = j.append(&w, timer(key, i as u128 + 1)).unwrap();
            assert_eq!(c::known_at_seq(&j.load(key).unwrap(), seq).seq, seq);
            drop(j);
        });
    }
}

#[test]
fn dynamodb_holds_the_whole_port_contract() {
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

/// Two handles are two replicas: separate clients, one table. Every append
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
    assert_eq!(db.open().load(key).unwrap().len(), 100);
}

/// Two holders racing to write a fresh session: one fence claims it and the
/// other is refused every time — never a backend error from both writing.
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

/// A long tool result or chat message is not refused for outgrowing an item:
/// it goes to S3, and comes back the same.
#[test]
fn a_body_too_big_for_an_item_round_trips_through_s3() {
    let Some(db) = Scratch::new("spill") else {
        return;
    };
    let j = db.open();
    let key = c::session_key();
    let small = user_text(key, 1, "short");
    let big = user_text(key, 2, &"x".repeat(INLINE_MAX + 1));
    let first = j.append_input(small.clone()).unwrap();
    let second = j.append_input(big.clone()).unwrap();
    assert_eq!(j.append_input(big.clone()).unwrap(), second);
    let loaded = j.load(key).unwrap();
    assert_eq!(c::known_at_seq(&loaded, first).body, small.body);
    assert_eq!(c::known_at_seq(&loaded, second).body, big.body);
    assert_eq!(db.objects("journal/").len(), 1);
}

#[test]
fn shredding_erases_the_bytes_not_only_the_access() {
    let Some(db) = Scratch::new("shred") else {
        return;
    };
    let j = db.open();
    let alice = SubjectId::from_raw(2);
    let bob = SubjectId::from_raw(3);
    let big = vec![7_u8; INLINE_MAX + 1];
    let kept = j.store_sensitive(bob, &big).unwrap();
    j.store_sensitive(alice, b"synthetic-secret").unwrap();
    let spilled = j.store_sensitive(alice, &big).unwrap();
    assert_eq!(
        j.get_ref(&spilled),
        Payload::Inline {
            bytes: big.clone(),
            class: Class::Sensitive
        }
    );
    j.shred_subject(alice).unwrap();
    assert!(j.get_ref(&spilled).is_tombstone());
    let late = j.store_sensitive(alice, &big).unwrap();
    assert!(j.get_ref(&late).is_tombstone());
    assert_eq!(
        j.get_ref(&kept),
        Payload::Inline {
            bytes: big,
            class: Class::Sensitive
        }
    );
    assert_eq!(db.sort_keys(&ref_pk(alice)), vec![SHRED.to_string()]);
    assert!(db
        .objects(&format!("refs/{}/", hex(alice.raw())))
        .is_empty());
    assert_eq!(db.objects(&format!("refs/{}/", hex(bob.raw()))).len(), 1);
}

/// A shred the service refused leaves the bytes in place, so the erasure must
/// fail rather than report the subject erased.
#[test]
fn a_refused_shred_fails_the_erasure() {
    let Some(db) = Scratch::new("refused") else {
        return;
    };
    let j = db.open();
    let alice = SubjectId::from_raw(2);
    j.store_sensitive(alice, b"synthetic-secret").unwrap();
    let store = db.store.clone();
    runtime().block_on(async move {
        store
            .ddb
            .delete_table()
            .table_name(&store.table)
            .send()
            .await
            .unwrap();
    });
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
}

/// An item written by a newer replica during a rolling deploy must degrade to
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
    let mut item = super::key(session_pk(key), event_sk(2));
    item.insert("kind".into(), s("future_kind"));
    item.insert("body".into(), s(r#"{"not":"a_journal_event"}"#));
    let store = db.store.clone();
    runtime().block_on(async move {
        store
            .ddb
            .put_item()
            .table_name(&store.table)
            .set_item(Some(item))
            .send()
            .await
            .unwrap();
    });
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

/// Forked children are sessions too, before they have an event of their own.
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

/// The fork rules refuse cycles, but a table written before them can hold one.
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
    let store = db.store.clone();
    runtime().block_on(async move {
        for (child, parent) in [(alone, alone), (a, b), (b, a)] {
            let mut item = super::key(session_pk(child), super::PREFIX);
            item.insert("parent".into(), s(session_pk(parent)));
            item.insert("at".into(), super::n(1));
            item.insert("segment".into(), super::n(0));
            store
                .ddb
                .put_item()
                .table_name(&store.table)
                .set_item(Some(item))
                .send()
                .await
                .unwrap();
        }
    });
    for key in [alone, a, b] {
        assert!(
            matches!(j.load(key), Err(JournalError::Backend(_))),
            "{key:?}"
        );
    }
}

/// Text a log is handed can carry NUL.
#[test]
fn a_nul_in_user_text_is_stored() {
    let Some(db) = Scratch::new("nul") else {
        return;
    };
    let j = db.open();
    let key = c::session_key();
    let event = user_text(key, 1, "a\u{0}b");
    let seq = j.append_input(event.clone()).unwrap();
    assert_eq!(c::known_at_seq(&j.load(key).unwrap(), seq).body, event.body);
}

#[test]
fn a_session_key_survives_its_partition_key() {
    let key = c::session_key();
    assert_eq!(super::parse_session_pk(&session_pk(key)).unwrap(), key);
}

#[test]
fn path_style_is_enabled_by_either_endpoint() {
    for (dsn_endpoint, sdk_endpoint, expected) in [
        (None, None, false),
        (Some("http://dsn"), None, true),
        (None, Some("http://sdk"), true),
        (Some("http://dsn"), Some("http://sdk"), true),
    ] {
        assert_eq!(path_style(dsn_endpoint, sdk_endpoint), expected);
    }
}
