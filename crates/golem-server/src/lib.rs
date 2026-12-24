//! Configuration and entry points for serving agent sessions over WebSockets.
//!
//! [`config::from_env`] reads process settings. The host supplies the
//! identity verifier, session factory, journal and model.
//!
//! ```
//! # std::env::set_var("GOLEM_BIND", "127.0.0.1:9999");
//! let cfg = golem_server::config::from_env()?;
//! assert!(!cfg.database_url.is_empty());
//! assert!(!cfg.bind.is_empty());
//! # Ok::<(), anyhow::Error>(())
//! ```
//!
//! # Serving
//!
//! [`serve`] takes a [`Tuning`] and the ports to serve over. It is the entry
//! point the binary calls after building ports from config.
//!
//! # Status
//!
//! [`serve`] is live: it wires [`Tuning`] into `golem-transport-ws` and binds.
//! The embedding application supplies its identity verifier.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod config;
pub mod tuning;

use golem_core::identity::IdentityPort;
use golem_core::journal::JournalPort;
use golem_core::model::{ModelPort, ToolSpec};
use golem_core::types::{SessionKey, TrustedScope};
use golem_session::tools::Tools;
use golem_transport_ws::Deps;

pub use tuning::{ServeArgs, SessionTuning, Tuning};

/// Build a model and its tool table once for each session actor.
///
/// The model sees only the tools created for its verified session key.
/// The resulting session has no workspace access. For a sandbox, custom
/// scope or per-session memory, supply a custom sessions closure instead.
pub fn sessions_keyed<M, J>(
    journal: J,
    tuning: SessionTuning,
    prompt: String,
    make_tools: impl Fn(SessionKey) -> Tools + Send + Sync + 'static,
    model: impl Fn(SessionKey, &[ToolSpec]) -> M + Send + Sync + 'static,
) -> golem_transport_ws::Sessions<M, J>
where
    M: ModelPort + Send + Sync + 'static,
    J: JournalPort + Clone + Send + Sync + 'static,
{
    std::sync::Arc::new(move |key| {
        let tools = make_tools(key);
        golem_session::Config {
            model: model(key, tools.specs()),
            resolutions: None,
            journal: journal.clone(),
            key,
            scope: TrustedScope::resolve(key.tenant, key.subject, key.session, Vec::new(), 0),
            prompt: prompt.clone(),
            prompt_config: Default::default(),
            tools,
            retool: None,
            sandbox: None,
            model_budget: tuning.model_budget,
            cap_budget: tuning.cap_budget,
            child_allowance: tuning.child_allowance,
            max_delegations: tuning.max_delegations,
            queue_deadline: tuning.queue_deadline,
            replay_turns: tuning.replay_turns,
            disclose: tuning.disclose,
            memory: golem_session::Memory::default(),
            trace: Default::default(),
        }
    })
}

/// Serve sessions over WebSockets until the process ends.
///
/// Uses `tuning.transport`. `tuning.session` is for the factory inside
/// `deps.sessions`, which the caller built from the same struct — the two
/// halves are one type so a binary cannot tune the edge and forget the
/// sessions behind it.
///
/// # Errors
///
/// When the address cannot be bound, or the server stops with an error.
pub async fn serve<M, J, I>(tuning: Tuning, deps: Deps<M, J, I>) -> anyhow::Result<()>
where
    M: ModelPort + Send + Sync + 'static,
    J: JournalPort + Send + Sync + 'static,
    I: IdentityPort + Send + Sync + 'static,
{
    golem_transport_ws::serve(tuning.transport, deps).await
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn from_env_loads() {
        std::env::set_var("GOLEM_ISSUERS", "iss-a,iss-b");
        std::env::set_var("GOLEM_TRUST_ROOTS", "root-a,root-b");
        let cfg = config::from_env().unwrap();
        assert!(!cfg.database_url.is_empty());
        assert!(!cfg.bind.is_empty());
        assert!(!cfg.region.is_empty());
        assert!(cfg.issuers.contains(&"iss-a".into()));
        assert!(cfg.trust_roots.contains(&"root-a".into()));
    }
}
