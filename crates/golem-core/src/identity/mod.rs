//! Resolves credentials at the transport edge into a [`Principal`].
//!
//! Before any frame reaches the core, a connection must answer *who is
//! calling*: tenant, subject, and whether the caller is a person, an
//! automation, or a delegated actor. Credential formats vary by deployment —
//! OIDC/JWKS, mTLS, an internal ticket — so verification is a port with
//! adapters, the same shape as [`ModelPort`](crate::model::ModelPort) and
//! [`JournalPort`](crate::journal::JournalPort).
//!
//! # Choosing an adapter
//!
//! | Adapter | Use when | What it actually does |
//! |---|---|---|
//! | [`StaticIdentity`] | Tests and T0 agents only | Returns a fixed principal for any non-empty token |
//! | [`JwksIdentity`] / [`jwks`] | Production OIDC | **Not built.** Always fails closed |
//! | [`MtlsBuilder`] / [`mtls`] | Service-to-service mTLS | **Not production-safe.** See warning below |
//!
//! If you are unsure, you want [`StaticIdentity`] in tests. Real verification
//! is not implemented in this repository yet.
//!
//! # Wiring one up
//!
//! ```
//! use golem_core::identity::{
//!     IdentityError, IdentityPort, Principal, PrincipalKind, StaticIdentity,
//! };
//! use golem_core::types::{SubjectId, TenantId};
//!
//! let identity = StaticIdentity {
//!     principal: Principal {
//!         kind: PrincipalKind::User,
//!         tenant: TenantId::from_raw(1),
//!         subject: SubjectId::from_raw(42),
//!     },
//! };
//!
//! // Any non-empty token resolves to the configured principal.
//! let p = identity.resolve("test-token")?;
//! assert_eq!(p.subject, SubjectId::from_raw(42));
//! # Ok::<(), IdentityError>(())
//! ```
//!
//! # Credential hygiene
//!
//! The raw token must **never** enter the journal, a log line, a span, or the
//! prompt. Only the resolved [`Principal`] continues inward. Implementors of
//! [`IdentityPort::resolve`] must refuse rather than degrade when verification
//! cannot complete, and must not echo token material in error messages.
//!
//! # Status
//!
//! [`StaticIdentity`] is a complete test double. [`JwksIdentity`] and [`jwks`]
//! are declared but refuse every call. [`MtlsBuilder`] exists for local wiring
//! exercises only — it does not inspect certificates.

pub mod conformance;

/// The isolation boundary a [`Principal`] names.
pub use crate::types::SubjectId;
/// The tenant a [`Principal`] belongs to.
pub use crate::types::TenantId;

use thiserror::Error;

/// Whether the caller is a person or an unattended service account.
///
/// Automation principals use a service-account [`SubjectId`], not a
/// [`UserId`](crate::types::UserId). The distinction matters for capability
/// intersection and audit attribution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrincipalKind {
    /// A person acting in a tenant.
    User,
    /// A scheduled job or service account with no interactive user session.
    Automation,
}

/// Who is calling, after credential verification.
///
/// This is the only identity representation that may cross the transport edge
/// into the core loop. The token that produced it must not.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Principal {
    /// Person or automation, per [`PrincipalKind`].
    pub kind: PrincipalKind,
    /// Tenant the principal belongs to. Resolved from a trusted source — never
    /// from an unverified client-supplied header.
    pub tenant: TenantId,
    /// Isolation boundary for session ownership. In consumer products this is
    /// typically a digital identity id, not an email address.
    pub subject: SubjectId,
}

/// Verifies a credential and returns the acting principal.
///
/// Called once at the transport edge (and again on reconnect). Implementors
/// must fail closed and must not log or persist the raw `token`.
pub trait IdentityPort {
    /// Resolve `token` to a [`Principal`].
    ///
    /// # Errors
    ///
    /// [`IdentityError::Unauthenticated`] when the token is missing or invalid.
    /// [`IdentityError::Unavailable`] when verification cannot complete — fail
    /// closed rather than admitting the connection.
    fn resolve(&self, token: &str) -> Result<Principal, IdentityError>;
}

/// Why credential resolution failed.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum IdentityError {
    /// The token was missing, expired, or cryptographically invalid.
    #[error("unauthenticated")]
    Unauthenticated,
    /// The verifier could not reach its backing service or is not implemented.
    ///
    /// Fail-closed: an unreachable JWKS endpoint refuses the connection rather
    /// than accepting tokens unchecked.
    #[error("unavailable: {0}")]
    Unavailable(&'static str),
}

/// Returns a fixed principal for any non-empty token. **Tests only.**
///
/// Does not inspect, validate, or parse `token`. Any non-empty string maps to
/// [`StaticIdentity::principal`]; an empty string is
/// [`IdentityError::Unauthenticated`]. Never use this at a production edge.
#[derive(Clone, Debug)]
pub struct StaticIdentity {
    /// Principal every successful resolution returns.
    pub principal: Principal,
}

impl IdentityPort for StaticIdentity {
    fn resolve(&self, token: &str) -> Result<Principal, IdentityError> {
        if token.is_empty() {
            Err(IdentityError::Unauthenticated)
        } else {
            Ok(self.principal.clone())
        }
    }
}

/// The intended production adapter: OIDC/JWKS token verification.
///
/// Declared but not built. [`IdentityPort::resolve`] always returns
/// [`IdentityError::Unavailable`]. Issuer URLs are stored for future wiring;
/// no keys are fetched today.
#[derive(Clone, Debug)]
pub struct JwksIdentity {
    /// Allowed issuer URLs. Each issuer maps to exactly one tenant in this deployment.
    pub issuers: Vec<String>,
}

impl IdentityPort for JwksIdentity {
    fn resolve(&self, _token: &str) -> Result<Principal, IdentityError> {
        Err(IdentityError::Unavailable("live JWKS issuer required"))
    }
}

/// Construct the JWKS verifier from configured issuers.
///
/// # Errors
///
/// Always returns [`IdentityError::Unavailable`] today, including when
/// `issuers` is empty. Use [`StaticIdentity`] in tests.
pub fn jwks(issuers: &[String]) -> Result<JwksIdentity, IdentityError> {
    if issuers.is_empty() {
        return Err(IdentityError::Unavailable("no issuers"));
    }
    Err(IdentityError::Unavailable(
        "live JWKS issuer required; use StaticIdentity in tests",
    ))
}

/// Placeholder for a finished mTLS identity adapter.
///
/// Not wired to [`IdentityPort`]. [`mtls`] returns [`MtlsBuilder`] instead.
/// Retained as the type name for a future certificate-inspecting implementation.
#[derive(Clone, Debug)]
pub struct MtlsIdentity {
    /// Expected principal kind once certificate parsing exists.
    pub expect: PrincipalKind,
}

/// Begin constructing an mTLS identity adapter.
///
/// Validates that `trust_roots` is non-empty, then returns a builder. The trust
/// roots are **not consulted** — see [`MtlsBuilder`].
///
/// # Errors
///
/// [`IdentityError::Unavailable`] when `trust_roots` is empty.
pub fn mtls(trust_roots: &[String]) -> Result<MtlsBuilder, IdentityError> {
    if trust_roots.is_empty() {
        return Err(IdentityError::Unavailable("no trust roots"));
    }
    Ok(MtlsBuilder {
        expect: PrincipalKind::Automation,
    })
}

/// mTLS adapter stub for local wiring exercises. **Not a verifier.**
///
/// # Warning
///
/// Despite the name, this adapter performs **no certificate verification**.
/// It ignores `trust_roots` entirely, does not inspect the TLS handshake, and
/// hardcodes `tenant = 1` and `subject = 99` for every non-empty token. The
/// only check is that the token string is non-empty.
///
/// Do not use this at a production edge. It exists so composition roots can
/// be typed and tested before a real mTLS verifier is built.
#[derive(Clone, Debug)]
pub struct MtlsBuilder {
    /// Principal kind to return. Set with [`MtlsBuilder::expect`].
    pub expect: PrincipalKind,
}

impl MtlsBuilder {
    /// Set which [`PrincipalKind`] successful resolution returns.
    pub fn expect(mut self, kind: PrincipalKind) -> Self {
        self.expect = kind;
        self
    }
}

impl IdentityPort for MtlsBuilder {
    fn resolve(&self, token: &str) -> Result<Principal, IdentityError> {
        if token.is_empty() {
            return Err(IdentityError::Unauthenticated);
        }
        Ok(Principal {
            kind: self.expect,
            tenant: TenantId::from_raw(1),
            subject: SubjectId::from_raw(99),
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn automation_is_subject_not_user() {
        let p = Principal {
            kind: PrincipalKind::Automation,
            tenant: TenantId::from_raw(1),
            subject: SubjectId::from_raw(99),
        };
        assert_eq!(p.kind, PrincipalKind::Automation);
        assert_ne!(p.subject, SubjectId::from_raw(0));
    }

    /// Every adapter that resolves, held to the same admission rules.
    #[test]
    fn adapters_that_resolve_meet_the_contract() {
        crate::identity::conformance::suite(&StaticIdentity { principal: p() }, "tok");
        crate::identity::conformance::suite(
            &mtls(&["root".into()]).unwrap().expect(PrincipalKind::User),
            "cert",
        );
    }

    /// And every adapter that does not, held to refusing the same way.
    #[test]
    fn adapters_that_cannot_verify_fail_closed() {
        crate::identity::conformance::refuses_every_resolution(
            &JwksIdentity {
                issuers: vec!["https://issuer".into()],
            },
            IdentityError::Unavailable("live JWKS issuer required"),
        );
    }

    #[test]
    fn static_mtls_and_jwks_paths() {
        let id = StaticIdentity { principal: p() };
        assert!(id.resolve("").is_err());
        assert_eq!(id.resolve("tok").unwrap().kind, PrincipalKind::Automation);
        assert!(jwks(&[]).is_err());
        assert!(jwks(&["https://issuer".into()]).is_err());
        let jwks_id = JwksIdentity {
            issuers: vec!["https://issuer".into()],
        };
        assert!(jwks_id.resolve("tok").is_err());
        assert!(mtls(&[]).is_err());
        let mtls_id = mtls(&["root".into()]).unwrap().expect(PrincipalKind::User);
        assert!(mtls_id.resolve("").is_err());
        assert_eq!(mtls_id.resolve("cert").unwrap().kind, PrincipalKind::User);
    }

    fn p() -> Principal {
        Principal {
            kind: PrincipalKind::Automation,
            tenant: TenantId::from_raw(1),
            subject: SubjectId::from_raw(99),
        }
    }
}
