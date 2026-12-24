//! Scope binding for mutating capabilities.
//!
//! [`TrustedScope`] is constructed only by trusted resolution code — model
//! output cannot become a scope. [`ScopeBinding::bind`] checks a proposed
//! target against glob patterns and refuses one that falls outside.
//!
//! That check-and-refuse shape is deliberate, and a previous design here got
//! it wrong. An `authority` mechanism let a capability name argument fields
//! that the harness would *overwrite* from trusted state, discarding whatever
//! the model proposed. It was removed: seizing an argument fixes which object
//! a mutation touches and does nothing about whether the mutation happens,
//! which is the part injected text actually controls. A model that proposes
//! something outside its authority should be refused, not quietly redirected
//! onto something inside it.

use serde::{Deserialize, Serialize};

use crate::types::app::AppId;
use crate::types::ids::{SessionId, SessionKey, SubjectId, TenantId};

/// Resolved authority for file and resource mutations.
///
/// Fields are private; obtain instances only through [`TrustedScope::resolve`]
/// or [`TrustedScope::narrow`]. `resolve` is a **privacy** boundary (the model
/// cannot construct a [`TrustedScope`]), not a vetting of the glob list — the
/// caller is trusted resolution code. [`TrustedScope::narrow`] is the method
/// that can only shrink.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrustedScope {
    tenant: TenantId,
    subject: SubjectId,
    session: SessionId,
    globs: Vec<String>,
    byte_cap: u64,
    /// The app this session authors, which a bridged tool may bind as
    /// `scope.app`. `None` for a session that authors no app.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    app: Option<AppId>,
}

impl TrustedScope {
    /// Construct a trusted scope from resolved spec and runtime context.
    pub fn resolve(
        tenant: TenantId,
        subject: SubjectId,
        session: SessionId,
        globs: Vec<String>,
        byte_cap: u64,
    ) -> Self {
        Self {
            tenant,
            subject,
            session,
            globs,
            byte_cap,
            app: None,
        }
    }

    /// Tenant owning this scope.
    pub fn tenant(&self) -> TenantId {
        self.tenant
    }

    /// Subject whose content and deletion rights bind here.
    pub fn subject(&self) -> SubjectId {
        self.subject
    }

    /// Session id for correlation.
    pub fn session(&self) -> SessionId {
        self.session
    }

    /// The session this scope was resolved for, as the key per-session
    /// state (a store's app, a preview's credential) is held under.
    pub fn key(&self) -> SessionKey {
        SessionKey::new(self.tenant, self.subject, self.session)
    }

    /// Allowed path globs; empty means unrestricted within other checks.
    pub fn globs(&self) -> &[String] {
        &self.globs
    }

    /// Maximum bytes a single mutating operation may write.
    ///
    /// `0` means no mutation bytes are allowed (fail closed), not unlimited.
    pub fn byte_cap(&self) -> u64 {
        self.byte_cap
    }

    /// This scope, authoring `app`.
    ///
    /// Called by the same trusted resolution code that called
    /// [`TrustedScope::resolve`]; the model cannot reach it.
    #[must_use]
    pub fn with_app(mut self, app: AppId) -> Self {
        self.app = Some(app);
        self
    }

    /// The app this session authors. `None` for a session that authors none.
    pub fn app(&self) -> Option<&AppId> {
        self.app.as_ref()
    }

    /// Whether `path` is inside this scope.
    ///
    /// An empty glob list authorizes every path — unrestricted *reads*, fail
    /// open. That is deliberate and it is what a session with no path
    /// restriction means, but note that it means the opposite in
    /// [`contains_glob`](Self::contains_glob), which reads an empty list as
    /// authorizing no *delegation*. Permitting your own reads and permitting
    /// you to mint children are separate powers, and the second one is the
    /// one that has to be granted explicitly.
    pub fn allows_path(&self, path: &str) -> bool {
        self.globs.is_empty() || self.globs.iter().any(|g| glob_matches(g, path))
    }

    /// Whether `glob` is entirely contained by this scope.
    ///
    /// Fails closed on both sides: an empty candidate is never contained, and
    /// an unscoped parent contains nothing. A scope that authorizes everything
    /// must not be able to mint narrower children off itself — otherwise the
    /// single call that builds a board decides whether any of the narrowing
    /// below it means anything, and an omitted argument there quietly
    /// re-grants everything the narrowing exists to prevent.
    pub fn contains_glob(&self, glob: &str) -> bool {
        if glob.is_empty() || self.globs.is_empty() {
            return false;
        }
        self.globs.iter().any(|outer| glob_contains(outer, glob))
    }

    /// Produce a child scope that can only be smaller than `self`.
    ///
    /// # Errors
    ///
    /// [`ScopeRefuse::Outside`] when `globs` is empty or any glob is not
    /// contained by this scope.
    pub fn narrow(&self, globs: Vec<String>, session: SessionId) -> Result<Self, ScopeRefuse> {
        if globs.is_empty() || globs.iter().any(|g| g.is_empty() || !self.contains_glob(g)) {
            return Err(ScopeRefuse::Outside);
        }
        Ok(Self {
            tenant: self.tenant,
            subject: self.subject,
            session,
            globs,
            byte_cap: self.byte_cap,
            app: self.app.clone(),
        })
    }

    /// A child with no globs, from a parent that has none.
    ///
    /// `narrow` refuses an empty list because nothing is inside an empty set,
    /// which left an agent with no workspace unable to delegate at all. This
    /// grants exactly what the parent holds, so it never widens.
    ///
    /// # Errors
    ///
    /// [`ScopeRefuse::Outside`] when `self` has any glob.
    pub fn narrow_empty(&self, session: SessionId) -> Result<Self, ScopeRefuse> {
        if !self.globs.is_empty() {
            return Err(ScopeRefuse::Outside);
        }
        Ok(Self {
            tenant: self.tenant,
            subject: self.subject,
            session,
            globs: Vec::new(),
            byte_cap: self.byte_cap,
            app: self.app.clone(),
        })
    }
}

/// Result of binding a proposed target path against a trusted scope.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScopeBinding {
    /// Scope that authorized the bind.
    pub scope: TrustedScope,
    /// Target path before normalization (currently identical to bound).
    pub proposed_target: String,
    /// Target path after successful bind.
    pub bound_target: String,
}

impl ScopeBinding {
    /// Refuse when `proposed` falls outside scope globs; otherwise accept as-is.
    pub fn bind(scope: TrustedScope, proposed: &str) -> Result<Self, ScopeRefuse> {
        let allowed = scope.allows_path(proposed);
        if !allowed {
            return Err(ScopeRefuse::Outside);
        }
        Ok(Self {
            bound_target: proposed.to_string(),
            proposed_target: proposed.to_string(),
            scope,
        })
    }
}

/// Whether `glob` matches `path`. `**` matches every path.
pub fn glob_matches(glob: &str, path: &str) -> bool {
    if glob == "**" {
        return true;
    }
    if let Some(prefix) = glob.strip_suffix("/**") {
        return path == prefix || path.starts_with(&format!("{prefix}/"));
    }
    if let Some(prefix) = glob.strip_suffix("/*") {
        return path
            .strip_prefix(prefix)
            .and_then(|rest| rest.strip_prefix('/'))
            .is_some_and(single_component);
    }
    if glob == "*" {
        return single_component(path);
    }
    glob == path
}

fn single_component(path: &str) -> bool {
    !path.is_empty() && !path.contains('/')
}

fn glob_contains(outer: &str, inner: &str) -> bool {
    if inner.is_empty() {
        return false;
    }
    if outer == "**" || outer == inner {
        return true;
    }
    if outer == "*" {
        return !inner.contains('/') && !inner.contains("**");
    }
    if let Some(op) = outer.strip_suffix("/**") {
        if let Some(ip) = inner.strip_suffix("/**") {
            return ip == op || ip.starts_with(&format!("{op}/"));
        }
        if let Some(ip) = inner.strip_suffix("/*") {
            return ip == op || ip.starts_with(&format!("{op}/"));
        }
        return inner == op || inner.starts_with(&format!("{op}/"));
    }
    if outer.ends_with("/*") {
        return !inner.ends_with("/**") && glob_matches(outer, inner);
    }
    inner == outer
}

/// Why scope binding refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ScopeRefuse {
    /// Target path outside allowed globs.
    Outside,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_scope_names_the_session_it_was_resolved_for() {
        let scope = TrustedScope::resolve(
            TenantId::from_raw(1),
            SubjectId::from_raw(2),
            SessionId::from_raw(3),
            Vec::new(),
            0,
        );
        assert_eq!(
            scope.key(),
            SessionKey::new(
                TenantId::from_raw(1),
                SubjectId::from_raw(2),
                SessionId::from_raw(3)
            )
        );
    }

    #[test]
    fn src_star_matches_only_one_nonempty_child_component() {
        assert!(glob_matches("src/*", "src/file"));
        assert!(!glob_matches("src/*", "srcSibling"));
        assert!(!glob_matches("src/*", "src"));
        assert!(!glob_matches("src/*", "src/nested/file"));
        assert!(!glob_matches("src/*", "src/"));
    }

    #[test]
    fn contains_glob_respects_component_boundaries() {
        assert!(!glob_contains("src/*", "srcSibling"));
        assert!(!glob_contains("src/*", "src"));
        assert!(!glob_contains("src/*", "src/nested/file"));
        assert!(glob_contains("src/*", "src/file"));
        assert!(glob_contains("src/*", "src/*"));
        assert!(!glob_contains("src/**", "srcSibling/*"));
        assert!(glob_matches("*", "file"));
        assert!(!glob_matches("*", "src/file"));
        assert!(!glob_matches("*", ""));
        assert!(glob_contains("*", "file"));
        assert!(!glob_contains("*", "src/file"));
        assert!(!glob_contains("*", "src/nested/file"));
        assert!(!glob_contains("*", ""));
    }
}
