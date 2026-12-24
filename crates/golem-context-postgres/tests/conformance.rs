//! Postgres context held to the same contract as memory and a directory.

#![allow(clippy::unwrap_used)]

use golem_context_postgres::open;
use golem_core::context::conformance::{self, BODY_MARKER};
use golem_core::context::{ContextError, ContextId, ContextPort, ContextStore};
use golem_core::types::TenantId;
use golem_postgres::testing::{Scratch, ENV};

fn scratch() -> Option<Scratch> {
    let s = Scratch::from_env();
    if s.is_none() {
        eprintln!("{ENV} is not set; skipping");
    }
    s
}

#[test]
fn holds_the_context_contract() {
    let Some(s) = scratch() else { return };
    let c = open(&s.url(), TenantId::from_raw(1), "layers").unwrap();
    conformance::offers_nothing(&c);
    let expected = vec![
        (ContextId::new("role"), format!("Be exact. {BODY_MARKER}")),
        (ContextId::new("voice"), format!("Terse. {BODY_MARKER}")),
    ];
    for (id, body) in &expected {
        c.put(id, body).unwrap();
    }
    conformance::context_suite(&c, &expected);
}

#[test]
fn stores_exactly_what_it_is_given() {
    let Some(s) = scratch() else { return };
    conformance::stores_what_it_is_given(&open(&s.url(), TenantId::from_raw(1), "layers").unwrap());
}

#[test]
fn tenants_and_namespaces_do_not_see_each_other() {
    let Some(s) = scratch() else { return };
    let url = s.url();
    open(&url, TenantId::from_raw(1), "layers")
        .unwrap()
        .put(&ContextId::new("voice"), "terse")
        .unwrap();
    assert!(open(&url, TenantId::from_raw(2), "layers")
        .unwrap()
        .list()
        .unwrap()
        .is_empty());
    assert!(open(&url, TenantId::from_raw(1), "resolutions")
        .unwrap()
        .list()
        .unwrap()
        .is_empty());
    assert_eq!(
        open(&url, TenantId::from_raw(1), "layers")
            .unwrap()
            .get(&ContextId::new("voice"))
            .unwrap(),
        "terse",
        "and the layer survives a reopen"
    );
}

#[test]
fn a_url_that_is_not_postgres_is_refused_without_connecting() {
    assert!(matches!(
        open("sqlite::memory:", TenantId::from_raw(1), "layers"),
        Err(ContextError::Unavailable(_))
    ));
}
