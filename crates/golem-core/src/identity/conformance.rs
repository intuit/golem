//! One contract, checked against every adapter.
//!
//! The rules here are the ones that decide whether an unauthenticated caller
//! gets in, and whether the credential that let a caller in survives past the
//! edge. An adapter that quietly disagreed about either would be the one a
//! deployment actually runs, so every adapter is held to this suite rather
//! than to whatever its own tests happened to cover.

#![allow(clippy::unwrap_used)]

use crate::identity::{IdentityError, IdentityPort};

/// A token shaped like a real credential, used to check that refusals do not
/// quote what they were given.
const SECRET: &str = "eyJhbGciOiJIUzI1NiJ9.c3VwZXItc2VjcmV0.signature";

/// Run every admission rule against one adapter that can resolve.
///
/// `valid` must be a token this adapter accepts. Adapters that accept nothing
/// are covered by [`refuses_every_resolution`] instead.
pub fn suite<I: IdentityPort>(i: &I, valid: &str) {
    // An empty token is the one credential every adapter must agree is no
    // credential. Admitting it would make an unauthenticated connection
    // indistinguishable from an authenticated one.
    assert_eq!(i.resolve("").unwrap_err(), IdentityError::Unauthenticated);

    // Resolution is a pure reading of the credential, so the same token
    // yields the same principal. An adapter that rotated the subject between
    // calls would hand one connection two identities, and session ownership
    // is keyed on the subject.
    let first = i.resolve(valid).unwrap();
    assert_eq!(i.resolve(valid).unwrap(), first);

    // The token does not survive the refusal. Errors reach logs and spans,
    // and a verifier that echoed the credential it rejected would publish it
    // to everything downstream of the edge.
    token_never_reaches_the_error(i);
}

/// Refusing is not enough: the refusal must not carry the credential.
///
/// Split out so an adapter that accepts nothing can still be held to it.
pub fn token_never_reaches_the_error<I: IdentityPort>(i: &I) {
    if let Err(e) = i.resolve(SECRET) {
        let rendered = e.to_string();
        assert!(
            !rendered.contains(SECRET),
            "refusal quoted the whole token: {rendered}"
        );
        // The signature and payload segments are the parts worth stealing, so
        // a partial quote is checked separately from the whole.
        for segment in SECRET.split('.') {
            assert!(
                !rendered.contains(segment),
                "refusal quoted a token segment: {rendered}"
            );
        }
    }
}

/// Hold a fail-closed adapter to refusing every token with `expected`.
///
/// A verifier that cannot reach its issuer refuses the connection rather than
/// admitting it unchecked, so "not built yet" and "issuer unreachable" are the
/// same answer to a caller.
pub fn refuses_every_resolution<I: IdentityPort>(i: &I, expected: IdentityError) {
    for token in ["", "any", SECRET] {
        assert_eq!(i.resolve(token).unwrap_err(), expected);
    }
    token_never_reaches_the_error(i);
}
