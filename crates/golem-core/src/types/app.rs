//! The app a tenant authors: the key the source store and the preview share.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::types::SessionKey;

/// One app, named the way a URL path segment and a DNS label can both carry.
///
/// Validated on every way in, serde included, because this string becomes a
/// store key and a path segment on another service (`/preview/{app}/`): a
/// name with a slash in it would address somebody else's preview.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct AppId(String);

/// A name [`AppId::parse`] refused, carried back verbatim.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("an app id is 1 to 63 of a-z, 0-9 and '-', not starting with '-': {0:?}")]
pub struct AppIdError(pub String);

impl AppId {
    /// Accept `s` if it is 1–63 bytes of `[a-z0-9-]` not starting with `-`.
    ///
    /// # Errors
    ///
    /// [`AppIdError`] carrying `s` otherwise.
    pub fn parse(s: &str) -> Result<Self, AppIdError> {
        let ok = !s.is_empty()
            && s.len() <= 63
            && !s.starts_with('-')
            && s.bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-');
        if ok {
            Ok(Self(s.to_string()))
        } else {
            Err(AppIdError(s.to_string()))
        }
    }

    /// The app a session authors when nothing chose one for it.
    ///
    /// A hash, not the ids spelled out: three `u128`s in decimal overflow a
    /// 63-byte label, and a session's ids are not something its preview URL
    /// should publish.
    #[must_use]
    pub fn for_session(key: &SessionKey) -> Self {
        let mut hash = Sha256::new();
        hash.update(key.tenant.raw().to_be_bytes());
        hash.update(key.subject.raw().to_be_bytes());
        hash.update(key.session.raw().to_be_bytes());
        let hex = hex::encode(hash.finalize());
        Self(format!("s-{}", &hex[..16]))
    }

    /// The name.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl TryFrom<String> for AppId {
    type Error = AppIdError;
    fn try_from(s: String) -> Result<Self, Self::Error> {
        Self::parse(&s)
    }
}

impl From<AppId> for String {
    fn from(app: AppId) -> Self {
        app.0
    }
}

impl std::fmt::Display for AppId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::types::{SessionId, SubjectId, TenantId};

    fn key(t: u128, s: u128, n: u128) -> SessionKey {
        SessionKey {
            tenant: TenantId::from_raw(t),
            subject: SubjectId::from_raw(s),
            session: SessionId::from_raw(n),
        }
    }

    #[test]
    fn parse_takes_dns_label_shaped_names_and_nothing_else() {
        for good in ["shop", "a", "s-0123abcd", "x1-y2", &"a".repeat(63)] {
            assert_eq!(AppId::parse(good).unwrap().as_str(), good);
        }
        for bad in [
            "",
            "-shop",
            "Shop",
            "sh op",
            "shop/x",
            "../x",
            "shöp",
            &"a".repeat(64),
        ] {
            assert_eq!(
                AppId::parse(bad),
                Err(AppIdError(bad.to_string())),
                "{bad:?}"
            );
        }
    }

    #[test]
    fn a_session_app_is_stable_distinct_and_valid() {
        let a = AppId::for_session(&key(1, 1, 1));
        assert_eq!(a, AppId::for_session(&key(1, 1, 1)));
        assert_ne!(a, AppId::for_session(&key(2, 1, 1)));
        assert_ne!(a, AppId::for_session(&key(1, 2, 1)));
        assert_ne!(a, AppId::for_session(&key(1, 1, 2)));
        assert!(a.as_str().starts_with("s-") && a.as_str().len() == 18);
        assert_eq!(AppId::parse(a.as_str()).unwrap(), a);
    }

    #[test]
    fn serde_refuses_an_invalid_name() {
        assert!(serde_json::from_str::<AppId>("\"Bad Name\"").is_err());
        let ok: AppId = serde_json::from_str("\"shop\"").unwrap();
        assert_eq!(serde_json::to_string(&ok).unwrap(), "\"shop\"");
    }
}
