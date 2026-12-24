//! Who is connecting, and which session that entitles them to.

use golem_core::identity::{IdentityError, IdentityPort, Principal};
use golem_core::types::{SessionId, SessionKey};

/// Resolve a bearer header to a principal.
///
/// # Errors
///
/// [`IdentityError::Unauthenticated`] when the header is absent, is not a
/// bearer, or carries an empty token. Checked here rather than left to the
/// verifier so that an adapter cannot hand an empty string to an
/// implementation that would accept one.
pub fn principal_of<I: IdentityPort>(
    identity: &I,
    header: Option<&str>,
) -> Result<Principal, IdentityError> {
    let token = header
        .and_then(|h| h.strip_prefix("Bearer "))
        .map(str::trim)
        .unwrap_or_default();
    if token.is_empty() {
        return Err(IdentityError::Unauthenticated);
    }
    identity.resolve(token)
}

/// The session this principal means by that path segment.
///
/// Tenant and subject come from the verified principal and only the session
/// number comes from the URL. So two tenants asking for `7` name two
/// different sessions, and neither can reach the other's by guessing — the
/// path names a session, it does not grant one.
pub fn session_key(principal: &Principal, path_session: u128) -> SessionKey {
    SessionKey::new(
        principal.tenant,
        principal.subject,
        SessionId::from_raw(path_session),
    )
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use golem_core::identity::{PrincipalKind, StaticIdentity};
    use golem_core::types::{SubjectId, TenantId};

    fn who(tenant: u128, subject: u128) -> Principal {
        Principal {
            kind: PrincipalKind::User,
            tenant: TenantId::from_raw(tenant),
            subject: SubjectId::from_raw(subject),
        }
    }

    /// If the key were built from the path alone, guessing an id would be a
    /// cross-tenant read.
    #[test]
    fn two_tenants_asking_for_the_same_id_get_different_keys() {
        let a = who(1, 10);
        let b = who(2, 10);
        assert_ne!(session_key(&a, 7), session_key(&b, 7));
        assert_eq!(
            session_key(&a, 7),
            session_key(&a, 7),
            "the same request must name the same session, or a reconnect \
             starts a new one"
        );
    }

    /// Two subjects in one tenant are not one session either: the subject is
    /// the isolation boundary for ownership, not the tenant.
    #[test]
    fn two_subjects_in_one_tenant_get_different_keys() {
        assert_ne!(session_key(&who(1, 10), 7), session_key(&who(1, 11), 7));
    }

    #[test]
    fn a_missing_or_empty_bearer_is_unauthenticated() {
        let identity = StaticIdentity {
            principal: who(1, 1),
        };
        assert_eq!(
            principal_of(&identity, None).expect_err("must refuse"),
            IdentityError::Unauthenticated
        );
        assert_eq!(
            principal_of(&identity, Some("Bearer ")).expect_err("must refuse"),
            IdentityError::Unauthenticated,
            "an empty token must not reach a verifier that might take it"
        );
        assert_eq!(
            principal_of(&identity, Some("t0ken")).expect_err("must refuse"),
            IdentityError::Unauthenticated,
            "a token with no scheme is not a bearer credential"
        );
        assert!(principal_of(&identity, Some("Bearer t0ken")).is_ok());
    }
}
