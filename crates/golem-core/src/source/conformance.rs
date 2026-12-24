//! One contract, checked against every source store.
//!
//! The rules a `Workspace` relies on when it hands a write to the record:
//! revisions count up from one and link to their parent, an old revision
//! keeps its files, a writer holding a stale head is refused, and one
//! tenant's app is invisible to every other tenant and app.

#![allow(clippy::unwrap_used)]

use std::collections::BTreeMap;

use crate::source::{tree_of, AppRef, Change, Expect, RevisionId, SourceStore, StoreError};
use crate::types::{AppId, TenantId};

fn app(tenant: u128, name: &str) -> AppRef {
    AppRef {
        tenant: TenantId::from_raw(tenant),
        app: AppId::parse(name).unwrap(),
    }
}

fn put(path: &str, contents: &str) -> Change {
    Change::Put {
        path: path.to_string(),
        contents: contents.to_string(),
    }
}

/// Run every rule, each against a store `fresh` has just made.
pub fn suite<S: SourceStore>(fresh: impl Fn() -> S) {
    revisions_count_up_from_one(&fresh());
    old_revisions_keep_their_files(&fresh());
    a_stale_writer_conflicts(&fresh());
    tenants_and_apps_are_isolated(&fresh());
    deletes_remove_a_path(&fresh());
    an_empty_change_set_is_refused(&fresh());
    an_unchanged_put_is_still_a_revision(&fresh());
    pages_agree_with_whole_reads(&fresh());
}

fn revisions_count_up_from_one(s: &dyn SourceStore) {
    let a = app(1, "shop");
    assert_eq!(s.head(&a).unwrap(), None);
    assert!(s.revisions(&a).unwrap().is_empty());
    let r1 = s
        .write(&a, Expect::Head(None), &[put("page.yaml", "shell: []")])
        .unwrap();
    assert_eq!(r1.id, RevisionId::from_raw(1));
    assert_eq!(r1.parent, None);
    assert_eq!(r1.changed, vec!["page.yaml".to_string()]);
    let r2 = s
        .write(
            &a,
            Expect::Any,
            &[put("widgets/b.tsx", "b"), put("widgets/a.tsx", "a")],
        )
        .unwrap();
    assert_eq!(r2.id, RevisionId::from_raw(2));
    assert_eq!(r2.parent, Some(r1.id));
    assert_eq!(
        r2.changed,
        vec!["widgets/a.tsx".to_string(), "widgets/b.tsx".to_string()]
    );
    assert_eq!(s.head(&a).unwrap(), Some(r2.clone()));
    assert_eq!(s.revisions(&a).unwrap(), vec![r1, r2]);
}

fn old_revisions_keep_their_files(s: &dyn SourceStore) {
    let a = app(1, "shop");
    let r1 = s.write(&a, Expect::Any, &[put("a", "one")]).unwrap();
    let r2 = s
        .write(&a, Expect::Any, &[put("a", "two"), put("b", "new")])
        .unwrap();
    assert_eq!(
        s.files(&a, r1.id).unwrap(),
        BTreeMap::from([("a".to_string(), "one".to_string())])
    );
    let at2 = s.files(&a, r2.id).unwrap();
    assert_eq!(at2.get("a").map(String::as_str), Some("two"));
    assert_eq!(at2.get("b").map(String::as_str), Some("new"));
    assert_eq!(r1.tree, tree_of(&s.files(&a, r1.id).unwrap()));
    assert_eq!(r2.tree, tree_of(&at2));
    assert_ne!(r1.tree, r2.tree);
    assert_eq!(
        s.files(&a, RevisionId::from_raw(9)),
        Err(StoreError::NoSuchRevision(RevisionId::from_raw(9)))
    );
}

fn a_stale_writer_conflicts(s: &dyn SourceStore) {
    let a = app(1, "shop");
    // Two writers read the same head; the first to write wins.
    let seen = s.head(&a).unwrap().map(|r| r.id);
    s.write(&a, Expect::Head(seen), &[put("a", "first")])
        .unwrap();
    let lost = s
        .write(&a, Expect::Head(seen), &[put("a", "second")])
        .unwrap_err();
    assert_eq!(
        lost,
        StoreError::Conflict {
            head: Some(RevisionId::from_raw(1))
        }
    );
    let head = s.head(&a).unwrap().unwrap();
    assert_eq!(head.id, RevisionId::from_raw(1), "the loser wrote nothing");
    assert_eq!(s.files(&a, head.id).unwrap()["a"], "first");
    // A writer that names the new head succeeds.
    let next = s
        .write(&a, Expect::Head(Some(head.id)), &[put("a", "third")])
        .unwrap();
    assert_eq!(next.id, RevisionId::from_raw(2));
}

fn tenants_and_apps_are_isolated(s: &dyn SourceStore) {
    let mine = app(1, "shop");
    let theirs = app(2, "shop");
    let other = app(1, "blog");
    s.write(&mine, Expect::Any, &[put("a", "mine")]).unwrap();
    assert_eq!(s.head(&theirs).unwrap(), None);
    assert_eq!(s.head(&other).unwrap(), None);
    assert!(s.revisions(&theirs).unwrap().is_empty());
    assert_eq!(
        s.files(&theirs, RevisionId::from_raw(1)),
        Err(StoreError::NoSuchRevision(RevisionId::from_raw(1)))
    );
    let r = s
        .write(&theirs, Expect::Head(None), &[put("a", "theirs")])
        .unwrap();
    assert_eq!(r.id, RevisionId::from_raw(1));
    assert_eq!(s.files(&theirs, r.id).unwrap()["a"], "theirs");
    assert_eq!(
        s.files(&mine, RevisionId::from_raw(1)).unwrap()["a"],
        "mine"
    );
}

fn deletes_remove_a_path(s: &dyn SourceStore) {
    let a = app(1, "shop");
    s.write(&a, Expect::Any, &[put("a", "x"), put("b", "y")])
        .unwrap();
    let r = s
        .write(
            &a,
            Expect::Any,
            &[Change::Delete {
                path: "a".to_string(),
            }],
        )
        .unwrap();
    assert_eq!(
        s.files(&a, r.id).unwrap(),
        BTreeMap::from([("b".to_string(), "y".to_string())])
    );
    assert_eq!(r.changed, vec!["a".to_string()]);
}

fn an_empty_change_set_is_refused(s: &dyn SourceStore) {
    let a = app(1, "shop");
    assert!(matches!(
        s.write(&a, Expect::Any, &[]),
        Err(StoreError::Failed(_))
    ));
    assert_eq!(s.head(&a).unwrap(), None);
}

fn an_unchanged_put_is_still_a_revision(s: &dyn SourceStore) {
    let a = app(1, "shop");
    let r1 = s.write(&a, Expect::Any, &[put("a", "same")]).unwrap();
    let r2 = s.write(&a, Expect::Any, &[put("a", "same")]).unwrap();
    assert_eq!(r2.id, RevisionId::from_raw(2), "the store does not dedupe");
    assert_eq!(r2.parent, Some(r1.id));
    assert_eq!(r2.tree, r1.tree, "same files, same address");
    assert_eq!(r2.changed, vec!["a".to_string()]);
}

/// Paged reads are the whole reads, cut into pieces of every size.
///
/// `B` sorts before `a` in byte order, which a store ordering paths by locale
/// would get wrong.
fn pages_agree_with_whole_reads(s: &dyn SourceStore) {
    let a = app(1, "shop");
    for i in 0..5 {
        s.write(
            &a,
            Expect::Any,
            &[
                put(&format!("f{i}"), "x"),
                put("B", "upper"),
                put("a", "lower"),
            ],
        )
        .unwrap();
    }
    let newest_first: Vec<_> = s.revisions(&a).unwrap().into_iter().rev().collect();
    let head = s.head(&a).unwrap().unwrap().id;
    let whole: Vec<(String, String)> = s.files(&a, head).unwrap().into_iter().collect();
    for size in [1, 2, 1000] {
        let mut revisions: Vec<crate::source::Revision> = Vec::new();
        loop {
            let before = revisions.last().map(|r| r.id);
            let page = s.revisions_page(&a, before, size).unwrap();
            assert!(page.len() <= size);
            if page.is_empty() {
                break;
            }
            revisions.extend(page);
        }
        assert_eq!(revisions, newest_first, "revision pages of {size}");

        let mut files: Vec<(String, String)> = Vec::new();
        loop {
            let after = files.last().map(|(p, _)| p.clone());
            let page = s.files_page(&a, head, after.as_deref(), size).unwrap();
            assert!(page.len() <= size);
            if page.is_empty() {
                break;
            }
            files.extend(page);
        }
        assert_eq!(files, whole, "file pages of {size}");
    }
    assert_eq!(whole[0].0, "B", "byte order, not locale order");
    assert_eq!(
        s.files_page(&a, RevisionId::from_raw(99), None, 10),
        Err(StoreError::NoSuchRevision(RevisionId::from_raw(99)))
    );
    assert!(s
        .revisions_page(&app(2, "shop"), None, 10)
        .unwrap()
        .is_empty());
}
