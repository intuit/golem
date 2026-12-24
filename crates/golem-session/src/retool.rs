//! Tools a session gains after it started.
//!
//! A session's tool table is built at spawn. When a server that was down
//! comes back, a [`Retool`] says so by raising its generation, and the actor
//! rebuilds before the next message it is idle for. The rebuild never
//! happens mid-turn, and it only ever adds tools.

use golem_core::types::SessionKey;

use crate::tools::Tools;

/// Rebuilds a session's tools, model, and prompt when what is available
/// changes.
pub trait Retool<M>: Send + Sync {
    /// Rises each time something new becomes available. A session last built
    /// at a lower value rebuilds before its next turn.
    fn generation(&self) -> u64;

    /// What `key`'s session would be given if it were spawned now.
    ///
    /// # Errors
    ///
    /// When the table will not build. The session keeps what it has.
    fn build(&self, key: SessionKey) -> anyhow::Result<Retooled<M>>;
}

/// One rebuild.
pub struct Retooled<M> {
    /// The new table.
    pub tools: Tools,
    /// A model told about the new table.
    pub model: M,
    /// The prompt a fresh session would get, used unless a pin is in force.
    pub prompt: String,
}
