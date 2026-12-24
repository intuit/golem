//! The Postgres source store held to the same contract as memory and SQLite.

#![allow(clippy::unwrap_used)]

use golem_core::source::{
    conformance, AppRef, Change, Expect, RevisionId, SourceStore, StoreError,
};
use golem_core::types::{AppId, TenantId};
use golem_postgres::testing::{Scratch, ENV};
use golem_source_postgres::open;

fn scratch() -> Option<Scratch> {
    let s = Scratch::from_env();
    if s.is_none() {
        eprintln!("{ENV} is not set; skipping");
    }
    s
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
    let Some(s) = scratch() else { return };
    conformance::suite(|| open(&s.url()).unwrap());
}

#[test]
fn two_handles_on_one_database_race_on_the_head() {
    let Some(s) = scratch() else { return };
    let url = s.url();
    let a = open(&url).unwrap();
    let b = open(&url).unwrap();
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
fn concurrent_writers_never_skip_or_repeat_a_revision() {
    let Some(s) = scratch() else { return };
    let url = s.url();
    let writers: Vec<_> = (0..4)
        .map(|n| {
            let url = url.clone();
            std::thread::spawn(move || {
                let store = open(&url).unwrap();
                for i in 0..10 {
                    store
                        .write(
                            &shop(),
                            Expect::Any,
                            &[put(&format!("w{n}"), &i.to_string())],
                        )
                        .unwrap();
                }
            })
        })
        .collect();
    for w in writers {
        w.join().unwrap();
    }
    let revisions = open(&url).unwrap().revisions(&shop()).unwrap();
    let ids: Vec<u64> = revisions.iter().map(|r| r.id.raw()).collect();
    assert_eq!(ids, (1..=40).collect::<Vec<u64>>());
    for pair in revisions.windows(2) {
        assert_eq!(pair[1].parent, Some(pair[0].id));
    }
}

#[test]
fn revisions_survive_reopening() {
    let Some(s) = scratch() else { return };
    let url = s.url();
    let written = open(&url)
        .unwrap()
        .write(&shop(), Expect::Any, &[put("page.yaml", "shell: []")])
        .unwrap();
    let reopened = open(&url).unwrap();
    assert_eq!(reopened.head(&shop()).unwrap(), Some(written.clone()));
    assert_eq!(reopened.revisions(&shop()).unwrap(), vec![written]);
}

#[test]
fn a_url_that_is_not_postgres_is_refused_without_connecting() {
    assert!(matches!(
        open("sqlite::memory:"),
        Err(StoreError::Unavailable(_))
    ));
}
