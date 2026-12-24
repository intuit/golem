//! One contract, checked against every source.
//!
//! The rules here are what a composer relies on: that a list is stable, that
//! every offered id can be redeemed, that a miss is a miss, and that level one
//! carries no bodies. A source that quietly disagreed about any of them is the
//! one a deployment actually runs, so each is held to this suite rather than
//! to whatever its own tests happened to cover.
//!
//! [`context_suite`] cannot populate a [`ContextPort`], which is read-only, so
//! the caller populates the source however that source is written to and
//! passes the same content in. Every body must contain [`BODY_MARKER`].

#![allow(clippy::unwrap_used)]

use super::{ContextError, ContextId, ContextPort};

/// A string every body must contain, and no metadata field may.
///
/// This is how "`list` never returns a body" gets asserted rather than
/// reviewed. The violation is invisible otherwise — an eager source is
/// correct and merely expensive, and the cost lands on every request in the
/// window rather than on a failing test.
pub const BODY_MARKER: &str = "golem-context-body-marker";

/// Run every rule against one populated source.
///
/// `expected` is `(id, body)` in id order: what the caller put in, and what
/// `list` and `get` must agree about.
///
/// # Panics
///
/// On any violation, and if `expected` is empty or a body omits
/// [`BODY_MARKER`] — both are the caller having set the test up wrong.
pub fn context_suite<C: ContextPort>(c: &C, expected: &[(ContextId, String)]) {
    assert!(
        !expected.is_empty(),
        "the suite needs a populated source; use `offers_nothing` for an empty one"
    );
    for (id, body) in expected {
        assert!(
            body.contains(BODY_MARKER),
            "every expected body must contain {BODY_MARKER}, and {id}'s does not"
        );
    }

    let listed = c.list().unwrap();

    // Sorted by id. An operator picking from a list that reshuffles between
    // renders is choosing from a different list each time.
    let mut sorted = listed.clone();
    sorted.sort_by(|a, b| a.id.cmp(&b.id));
    assert_eq!(listed, sorted, "list was not sorted by id");

    let offered: Vec<ContextId> = listed.iter().map(|m| m.id.clone()).collect();
    let held: Vec<ContextId> = expected.iter().map(|(id, _)| id.clone()).collect();
    assert_eq!(
        offered, held,
        "list did not offer exactly what the source was given"
    );

    for (meta, (id, body)) in listed.iter().zip(expected) {
        // Every offered id resolves. An id a caller cannot redeem is worse
        // than one that was never offered, because it fails later and
        // somewhere else.
        let got = c.get(id).unwrap();
        assert_eq!(&got, body, "get returned a different body for {id}");

        // Level one carries no body.
        assert!(
            !meta.name.contains(BODY_MARKER),
            "list returned a body in the name of {id}"
        );
        assert!(
            !meta.description.contains(BODY_MARKER),
            "list returned a body in the description of {id}"
        );

        // A source always names an item, because the name is what an operator
        // picks from. A source with nothing better to say uses the id.
        assert!(
            !meta.name.trim().is_empty(),
            "{id} was offered with no name"
        );
    }

    // An id this source never offered is a miss rather than an empty body.
    let err = c
        .get(&ContextId::new("golem-context-no-such-id"))
        .unwrap_err();
    assert!(
        matches!(err, ContextError::NotFound(_)),
        "an unknown id was {err:?} rather than NotFound"
    );
}

/// Hold a writable store to returning exactly the bytes it was given.
///
/// `put` and `get` are two halves of one content-addressed contract:
/// `src/resolution.rs` keys a pinned prompt by the hash of its own bytes, and
/// a store that hands back a body trimmed of whitespace hands back bytes that
/// no longer verify against the hash naming them. The pin then proves nothing,
/// which is the one thing it exists to do.
///
/// The bodies are deliberately awkward. A file-backed store wraps what it is
/// given in a fence and a newline of its own, and telling those apart from the
/// body's own leading and trailing newlines is the whole difficulty — an
/// in-memory store round-trips anything and will never show the drift.
///
/// # Panics
///
/// On any violation.
pub fn stores_what_it_is_given<S: super::ContextStore>(s: &S) {
    let bodies = [
        BODY_MARKER.to_string(),
        format!("{BODY_MARKER}\n"),
        format!("{BODY_MARKER}\n\n"),
        format!("\n{BODY_MARKER}"),
        format!("\n\n{BODY_MARKER}\n"),
        format!("  {BODY_MARKER}  "),
        format!("---\n{BODY_MARKER}\n"),
        format!("{BODY_MARKER}\n---\nnot frontmatter\n"),
    ];
    for (i, body) in bodies.iter().enumerate() {
        let id = ContextId::new(format!("golem-context-round-trip-{i}"));
        s.put(&id, body).unwrap();
        assert_eq!(
            &s.get(&id).unwrap(),
            body,
            "put then get changed the body for {id}"
        );
    }
}

/// Hold a source that offers nothing to listing empty and refusing every get.
///
/// Covers [`super::NoContext`] and any real source whose backing store is
/// absent or empty — a missing directory lists empty rather than failing, so
/// the same rules apply to both.
///
/// # Panics
///
/// On any violation.
pub fn offers_nothing<C: ContextPort>(c: &C) {
    assert!(
        c.list().unwrap().is_empty(),
        "a source holding nothing offered something"
    );
    for id in ["plan-mode", "role", "anything-at-all"] {
        let err = c.get(&ContextId::new(id)).unwrap_err();
        assert!(
            matches!(err, ContextError::NotFound(_)),
            "get({id}) was {err:?} rather than NotFound"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::{memory_context, no_context, ContextStore};

    /// The double meets the contract, which is what makes it a usable stand-in
    /// for a source that does not exist yet.
    #[test]
    fn the_in_memory_source_meets_the_contract() {
        let source = memory_context();
        let expected: Vec<(ContextId, String)> = vec![
            (
                ContextId::new("a-first"),
                format!("first body, {BODY_MARKER}"),
            ),
            (
                ContextId::new("b-second"),
                format!("second body, {BODY_MARKER}"),
            ),
        ];
        // Offered out of order, to catch a source that lists insertion order.
        source.offer(
            "b-second",
            "Second",
            "When you want the second thing.",
            &expected[1].1,
        );
        source.offer(
            "a-first",
            "First",
            "When you want the first thing.",
            &expected[0].1,
        );

        context_suite(&source, &expected);
    }

    #[test]
    fn a_source_written_through_put_meets_the_contract() {
        let source = memory_context();
        let body = format!("stored, {BODY_MARKER}");
        source.put(&ContextId::new("role"), &body).unwrap();
        context_suite(&source, &[(ContextId::new("role"), body)]);
    }

    #[test]
    fn the_in_memory_store_returns_what_it_was_given() {
        stores_what_it_is_given(&memory_context());
    }

    #[test]
    fn an_empty_in_memory_source_offers_nothing() {
        offers_nothing(&memory_context());
        offers_nothing(&no_context());
    }
}
