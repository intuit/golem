//! One contract, checked against every adapter.
//!
//! The rules here are the ones that decide whether knowledge leaks: the org
//! ceiling, the subject key, the store boundary edges obey, and deletion. An
//! adapter that quietly disagreed about any of them would be the one a
//! deployment actually runs, so both are held to the same suite rather than
//! to whatever each one's own tests happened to cover.

#![allow(clippy::unwrap_used)]

use crate::types::{Class, Payload, SubjectId, TenantId};

use crate::knowledge::{Edge, Entry, EntryId, KnowledgeError, KnowledgePort};

fn tenant() -> TenantId {
    TenantId::from_raw(1)
}

fn op(kind: &str, label: &str) -> Entry {
    Entry::new(kind, label, Payload::inline_text("v", Class::Operational))
}

fn mine(kind: &str, label: &str) -> Entry {
    Entry::new(
        kind,
        label,
        Payload::inline_text("v", Class::CustomerContent),
    )
}

/// Run every isolation rule against one adapter.
pub fn suite<K: KnowledgePort>(k: &K) {
    let alice = SubjectId::from_raw(2);
    let bob = SubjectId::from_raw(3);

    // Personal knowledge keys on the subject, so one user's history cannot
    // surface in another user's session.
    k.harvest_personal(tenant(), alice, vec![mine("topic", "hers")])
        .unwrap();
    assert!(k.recall(tenant(), bob).unwrap().entries.is_empty());
    assert_eq!(k.recall(tenant(), alice).unwrap().entries.len(), 1);

    // ... and on the tenant, so the same subject id elsewhere is a stranger.
    assert!(k
        .recall(TenantId::from_raw(99), alice)
        .unwrap()
        .entries
        .is_empty());

    // Org knowledge is tenant-wide, so it holds Operational only. Refused
    // rather than downgraded: the caller's belief that it was shareable is
    // the bug, and hiding it would ship the leak.
    for class in [Class::CustomerContent, Class::Sensitive] {
        let err = k
            .put_org(
                tenant(),
                vec![Entry::new("note", "x", Payload::inline_text("v", class))],
            )
            .unwrap_err();
        assert_eq!(err, KnowledgeError::OrgClassRefused { class });
    }

    // A refusal partway through a batch writes nothing, or a retry
    // double-writes the good half.
    assert!(k
        .put_org(
            tenant(),
            vec![
                op("convention", "ok"),
                Entry::new("note", "leak", Payload::inline_text("v", Class::Sensitive)),
            ],
        )
        .is_err());
    assert!(k.recall(tenant(), bob).unwrap().entries.is_empty());

    // Org knowledge reaches every subject; that is what it is for.
    k.put_org(tenant(), vec![op("convention", "house style")])
        .unwrap();
    assert_eq!(k.recall(tenant(), bob).unwrap().entries.len(), 1);

    // An org edge may not name a personal entry: org rows reach every subject
    // in the tenant, and an entry id carries its label.
    let err = k
        .relate_org(
            tenant(),
            vec![Edge::new(
                EntryId::of("convention", "house style"),
                "about",
                EntryId::of("topic", "hers"),
            )],
        )
        .unwrap_err();
    assert_eq!(
        err,
        KnowledgeError::OrgEdgeCrossesStores {
            id: EntryId::of("topic", "hers")
        }
    );
    assert!(k.recall(tenant(), bob).unwrap().edges.is_empty());

    // A personal edge may point at an org entry: it lives in the narrower
    // scope, so pointing at shared knowledge publishes nothing.
    k.relate_personal(
        tenant(),
        alice,
        vec![Edge::new(
            EntryId::of("topic", "hers"),
            "about",
            EntryId::of("convention", "house style"),
        )],
    )
    .unwrap();
    assert_eq!(k.recall(tenant(), alice).unwrap().edges.len(), 1);
    assert!(k.recall(tenant(), bob).unwrap().edges.is_empty());

    // Dangling edges are refused, so recall never renders a relation to
    // nothing and a caller cannot probe for ids it cannot see.
    let err = k
        .relate_personal(
            tenant(),
            alice,
            vec![Edge::new(
                EntryId::of("topic", "hers"),
                "then",
                EntryId::of("topic", "nowhere"),
            )],
        )
        .unwrap_err();
    assert_eq!(
        err,
        KnowledgeError::DanglingEdge {
            id: EntryId::of("topic", "nowhere")
        }
    );

    // An edge renders at the join of its endpoints, since its text is built
    // from ids that carry their entries' labels.
    let recalled = k.recall(tenant(), alice).unwrap();
    let edge = Edge::new(
        EntryId::of("topic", "hers"),
        "about",
        EntryId::of("convention", "house style"),
    );
    assert_eq!(recalled.edge_class(&edge), Class::CustomerContent);
    assert_eq!(
        recalled.class_of(&EntryId::of("topic", "absent")),
        Class::Sensitive
    );

    // Ids are derived, so the same topic twice converges instead of piling up.
    k.harvest_personal(tenant(), alice, vec![mine("topic", "HERS!")])
        .unwrap();
    assert_eq!(k.recall(tenant(), alice).unwrap().entries.len(), 2); // org + hers

    // Removing one entry takes its edges rather than leaving a relation that
    // relate_personal would have refused on the way in.
    k.forget_entry(tenant(), alice, &EntryId::of("topic", "hers"));
    let left = k.recall(tenant(), alice).unwrap();
    assert_eq!(left.entries.len(), 1); // org only
    assert!(left.edges.is_empty());

    // Forgetting a subject leaves the tenant's org knowledge and every other
    // subject untouched.
    k.harvest_personal(tenant(), alice, vec![mine("topic", "again")])
        .unwrap();
    k.harvest_personal(tenant(), bob, vec![mine("topic", "his")])
        .unwrap();
    k.forget_subject(tenant(), alice);
    assert_eq!(k.recall(tenant(), alice).unwrap().entries.len(), 1);
    assert_eq!(k.recall(tenant(), bob).unwrap().entries.len(), 2);

    search_and_retention(k);
}

/// Search reads org knowledge only and ranks alike everywhere; expiry
/// removes exactly what its cutoffs say and the edges that touched it.
///
/// On its own tenant, so it cannot disturb what [`suite`] left behind.
fn search_and_retention<K: KnowledgePort>(k: &K) {
    let t = TenantId::from_raw(7);
    let alice = SubjectId::from_raw(2);
    let doc = |label: &str, body: &str| {
        Entry::new("doc", label, Payload::inline_text(body, Class::Operational))
    };
    k.put_org(
        t,
        vec![
            doc("Rotating credentials", "open settings then keys"),
            doc("Billing", "credentials are not billing"),
            Entry::new(
                "help",
                "Rotating credentials",
                Payload::inline_text("help text", Class::Operational),
            ),
        ],
    )
    .unwrap();
    k.harvest_personal(
        t,
        alice,
        vec![Entry::new(
            "doc",
            "rotating credentials secretly",
            Payload::inline_text("hers", Class::CustomerContent),
        )],
    )
    .unwrap();

    // Label matches outrank body matches; kinds filter; personal never shows.
    let hits = k.search(t, &["doc"], "rotating credentials", 5).unwrap();
    let labels: Vec<&str> = hits.iter().map(|e| e.label.as_str()).collect();
    assert_eq!(labels, ["Rotating credentials", "Billing"]);
    assert_eq!(k.search(t, &["help"], "rotating", 5).unwrap().len(), 1);
    assert_eq!(k.search(t, &["doc"], "credentials", 1).unwrap().len(), 1);
    assert!(k.search(t, &["doc"], "   ", 5).unwrap().is_empty());
    assert!(k
        .search(TenantId::from_raw(8), &["doc"], "billing", 5)
        .unwrap()
        .is_empty());

    // Expiry: only stamped entries older than their class's cutoff go.
    let at = |label: &str, class: Class, ms: u64| {
        Entry::new("topic", label, Payload::inline_text("v", class))
            .at(super::UnixMillis::from_raw(ms))
    };
    k.harvest_personal(
        t,
        alice,
        vec![
            at("old", Class::CustomerContent, 10),
            at("new", Class::CustomerContent, 1_000),
        ],
    )
    .unwrap();
    k.relate_personal(
        t,
        alice,
        vec![Edge::new(
            EntryId::of("topic", "old"),
            "then",
            EntryId::of("topic", "new"),
        )],
    )
    .unwrap();
    let none = super::Expiry::default();
    assert_eq!(k.expire(t, &none).unwrap(), 0, "no policy, nothing goes");
    let cutoffs = super::Expiry {
        customer: Some(super::UnixMillis::from_raw(500)),
        ..super::Expiry::default()
    };
    assert_eq!(k.expire(t, &cutoffs).unwrap(), 1);
    let left = k.recall(t, alice).unwrap();
    assert!(left.entries.iter().all(|e| e.label != "old"));
    assert!(left.entries.iter().any(|e| e.label == "new"));
    assert!(
        left.entries
            .iter()
            .any(|e| e.label == "rotating credentials secretly"),
        "an unstamped entry is never expired"
    );
    assert!(left.edges.is_empty(), "the edge went with its endpoint");
    assert_eq!(
        k.search(t, &["doc"], "billing", 5).unwrap().len(),
        1,
        "org knowledge with no write time survives"
    );

    // Forgetting an org entry takes every edge in the tenant that named it,
    // personal ones included, and touches no personal entry.
    k.relate_personal(
        t,
        alice,
        vec![Edge::new(
            EntryId::of("topic", "new"),
            "about",
            EntryId::of("doc", "Billing"),
        )],
    )
    .unwrap();
    k.forget_org(t, &EntryId::of("doc", "Billing"));
    assert!(k.search(t, &["doc"], "billing", 5).unwrap().is_empty());
    let left = k.recall(t, alice).unwrap();
    assert!(left.edges.is_empty());
    assert!(left.entries.iter().any(|e| e.label == "new"));
}
