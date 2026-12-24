//! How a server's calls carry a credential, behind one trait.
//!
//! This crate knows one scheme, `none`. Every other `auth` kind in the
//! config is resolved by the root, which owns credentials, so a library
//! that bridges MCP links no identity provider. A scheme sees each attempt's
//! outcome, because a scheme with tickets has to decide for itself when a
//! refusal means "re-mint" or "back off".

use std::sync::Arc;

use golem_core::types::TrustedScope;

use crate::bridge::config::AuthSpec;
use crate::client::CallError;

/// One HTTP attempt under a credential scheme's headers.
pub type SendAttempt<'a> = dyn Fn(&[(&str, String)]) -> Result<(), CallError> + 'a;

/// One credential scheme.
pub trait Authenticator: Send + Sync {
    /// Who calls are made as, for status and for keying discovery. `-` when
    /// there is no one.
    ///
    /// # Errors
    ///
    /// When the scheme cannot say, e.g. no credentials are configured.
    fn account(&self) -> Result<String, String>;

    /// Run one exchange. Call `attempt` with this scheme's headers, as many
    /// times as its policy allows; it answers `Ok(())` once an attempt has
    /// landed, and the bridge keeps that attempt's result. `label` names the
    /// exchange, for messages.
    ///
    /// `scope` is the calling session's, for a scheme whose credential
    /// belongs to a session rather than the process. Discovery runs for no
    /// session and passes `None`; such a scheme refuses it, and its server
    /// sets `discover = false`.
    ///
    /// # Errors
    ///
    /// When no attempt landed, or no credential could be had. The bridge
    /// prefixes the message with `label` unless it already starts with it.
    /// The message never carries a credential.
    fn send(
        &self,
        label: &str,
        scope: Option<&TrustedScope>,
        attempt: &SendAttempt<'_>,
    ) -> Result<(), String>;
}

/// How a root turns a configured `auth` into a scheme. Never asked about
/// `none`; refuses a kind or a setting it does not know.
pub type AuthResolver = dyn Fn(&AuthSpec) -> anyhow::Result<Arc<dyn Authenticator>> + Send + Sync;

/// `auth = "none"`: one attempt, no headers.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoAuth;

impl Authenticator for NoAuth {
    fn account(&self) -> Result<String, String> {
        Ok("-".to_string())
    }

    fn send(
        &self,
        _label: &str,
        _scope: Option<&TrustedScope>,
        attempt: &SendAttempt<'_>,
    ) -> Result<(), String> {
        attempt(&[]).map_err(|e| e.to_string())
    }
}
