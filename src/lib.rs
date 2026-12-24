//! Build a small agent with [`simple::Agent`] or compose a long-running
//! session with [`server::sessions_keyed`] and [`transport_ws::router`].
#![forbid(unsafe_code)]

pub use golem_agent as agent;
pub use golem_core::{
    api, breaker, capabilities, context, derive, executor, governance, identity, knowledge, model,
    policies, project, projection, prompt, protocol, reducer, runtime, sandbox, search_stats, spec,
    trace, types, window,
};
pub use golem_server as server;
pub use golem_session as session;
pub use golem_transport_ws as transport_ws;

#[cfg(not(feature = "stores"))]
pub use golem_core::{journal, source};
#[cfg(feature = "stores")]
pub mod journal;
#[cfg(feature = "stores")]
pub mod source;

pub mod agent_stats;
#[cfg(feature = "memory")]
pub mod knowledge_view;
pub mod mcp;
pub mod provider;
pub mod rerun;
pub mod simple;

#[cfg(feature = "wasm")]
pub mod script;
pub mod workspace;
