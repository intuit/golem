//! Postgres knowledge held to the same contract as memory and SQLite.

#![allow(clippy::unwrap_used)]

use golem_core::knowledge::{Edge, Entry, KnowledgeError, KnowledgePort};
use golem_core::types::{Class, Payload, SubjectId, TenantId};
use golem_knowledge_postgres::open;
use golem_postgres::testing::{Scratch, ENV};

fn scratch() -> Option<Scratch> {
    let s = Scratch::from_env();
    if s.is_none() {
        eprintln!("{ENV} is not set; skipping");
    }
    s
}

#[test]
fn postgres_holds_the_same_contract_as_memory() {
    let Some(s) = scratch() else { return };
    golem_core::knowledge::conformance::suite(&open(&s.url()).unwrap());
}

/// SQLite orders a scope by `rowid`, which its upsert keeps. Postgres has no
/// rowid; the `ord` column has to do the same job, or a re-harvested topic
/// moves and the recalled set's bytes change between runs.
#[test]
fn knowledge_survives_a_reopen_in_harvest_order() {
    let Some(s) = scratch() else { return };
    let url = s.url();
    let tenant = TenantId::from_raw(1);
    let alice = SubjectId::from_raw(2);
    let first = Entry::new(
        "topic",
        "first",
        Payload::inline_text("a", Class::CustomerContent),
    );
    let second = Entry::new(
        "topic",
        "second",
        Payload::inline_text("b", Class::CustomerContent),
    );
    {
        let k = open(&url).unwrap();
        k.harvest_personal(tenant, alice, vec![first.clone(), second.clone()])
            .unwrap();
        k.relate_personal(
            tenant,
            alice,
            vec![Edge {
                from: first.id(),
                rel: "then".into(),
                to: second.id(),
            }],
        )
        .unwrap();
        k.harvest_personal(tenant, alice, vec![first.clone()])
            .unwrap();
    }
    let recalled = open(&url).unwrap().recall(tenant, alice).unwrap();
    let labels: Vec<&str> = recalled.entries.iter().map(|e| e.label.as_str()).collect();
    assert_eq!(labels, ["first", "second"]);
    assert_eq!(recalled.edges.len(), 1);
}

#[test]
fn a_url_that_is_not_postgres_is_refused_without_connecting() {
    assert!(matches!(
        open("sqlite::memory:"),
        Err(KnowledgeError::Backend(_))
    ));
}
