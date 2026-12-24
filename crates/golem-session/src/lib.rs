//! A tokio session actor for the golem loop.
//!
//! [`golem_core`] decides; this crate executes. The reducer says *what* to
//! dispatch and this crate runs it, holding more than one effect at once so a
//! user can stop waiting on a slow call without cancelling it.
//!
//! It is a separate crate because it needs `tokio`, which `golem-core` may
//! never acquire — concurrency is an adapter dependency in the same way a
//! database driver is.
//!
//! # Shape
//!
//! [`handle::spawn`] starts a task that owns the reducer `State` and returns a
//! [`handle::Handle`] plus a stream of [`golem_core::protocol::Envelope`]. The
//! state is not reachable from outside that task, and no caller ever holds
//! `&mut` to it — which is what lets several tasks (a socket reader, a writer,
//! a timer) talk to one session at once.
//!
//! # What is not here
//!
//! No transport, and no rendering. The surface is types in both directions:
//! [`golem_core::protocol::ClientFrame`] in, [`golem_core::protocol::Envelope`]
//! out, [`handle::Snapshot`] on demand. Nothing here knows what a socket is,
//! and nothing here formats a string for a human.
//!
//! This crate did briefly carry the stdio REPL, and the cost showed up as soon
//! as it was written down: a `parse("/bg 2")` returning a display index, in a
//! crate whose other callers would be WebSocket sessions that have no screen
//! to index. The strings and the short `[0]` handles now live in
//! `examples/04-repl`, which is the layer entitled to invent them.
//!
//! What a transport genuinely needs comes back as typed fields instead. Each
//! call in flight arrives as a [`handle::Waiting`] — which tool, whether the
//! turn has stopped waiting on it, how long it has been running, and the
//! arguments it was given — and every transport decides for itself what to
//! draw and what to act on. The test of whether a fact belongs here is
//! whether a second transport would have to recompute it: two clients
//! tallying frames to guess what is outstanding will eventually disagree with
//! each other and with the session.
//!
//! The words are the other half of that. Nothing here writes prose for a
//! model to read: a sub agent's persona, morals, and tool-list heading arrive
//! as [`delegate::Prose`] from whoever composed the agent, because a library
//! that shipped its own would be choosing a voice and a policy for every
//! future caller.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod actor;
pub mod delegate;
mod device;
pub mod grants;
pub mod handle;
pub mod models;
mod observe;
pub mod retool;
pub mod skills;
pub(crate) mod sub_agents;
pub mod supervise;
pub mod tool_search;
pub mod tools;

pub use actor::{MAX_IMAGES, MAX_IMAGE_BYTES, QUEUE_DEADLINE, REPLAY_TURNS};
pub use handle::{
    spawn, Config, Connection, Handle, Harvesting, LoadedTool, Memory, PromptConfig, PromptSize,
    RecallSource, Snapshot, TaskBudget, ToolsInView, Waiting,
};
pub use retool::{Retool, Retooled};
