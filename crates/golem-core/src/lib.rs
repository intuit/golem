//! Every port the harness declares, the engine that runs over them, and the
//! doubles and conformance suites that prove the engine works.
//!
//! This was eighteen crates. The split cost a manifest and a name per concept
//! and bought fifteen walls, of which one was load-bearing: keeping a database
//! driver out of the code that folds the log. That one is still enforced, by
//! `xtask check-walls`, and is now the *only* dependency this crate may not
//! acquire — see [the rule](#the-rule-for-what-may-not-enter).
//!
//! # Ports and adapters
//!
//! A port is a trait plus an in-process double. An adapter is a separate crate
//! that implements the trait against something real, named
//! `golem-<port>-<impl>`:
//!
//! | Port | Double, here | Adapter crate |
//! |---|---|---|
//! | [`journal::JournalPort`] | [`journal::MemoryJournal`] | `golem-journal-sqlite` |
//! | [`knowledge::KnowledgePort`] | [`knowledge::MemoryKnowledge`] | `golem-knowledge-sqlite` |
//! | [`model::ModelPort`] | [`model::ScriptedModel`] | Application supplied |
//! | [`identity::IdentityPort`] | [`identity::StaticIdentity`] | — |
//! | [`sandbox::SandboxPort`] | [`sandbox::NoExec`] | — |
//! | [`context::ContextPort`] | [`context::MemoryContext`] | `golem-context-dir` |
//! | [`capabilities::CapabilityPort`] | [`capabilities::MemoryPort`] | — |
//! | [`trace::TraceSink`] | [`trace::NoopTraceSink`] | `golem-trace-langfuse` |
//!
//! Each port owns a `conformance` module holding its contract as public
//! functions rather than `#[cfg(test)]` ones, because the adapters live in
//! other crates and cannot reach a test-only module. Both the double and the
//! adapter are held to the same claims; the adapter a deployment actually runs
//! is never the one the port's own tests covered.
//!
//! [`identity::JwksIdentity`] and [`sandbox::MicroVm`] are placeholders
//! that fail closed. Supply verified identity and isolation at the edge.
//!
//! A port trait's signature is nameable from the port's own module: the
//! vocabulary each one needs is re-exported there, so an adapter imports
//! `golem_core::<port>::{..}` and does not have to know which file under
//! [`types`] a given id happens to live in.
//!
//! # Layering
//!
//! The module list below is in dependency order, and that order used to be a
//! compile error. It is now a review convention: a module further down may use
//! one further up, and not the reverse. The edges are the ones the crate graph
//! had, so re-extracting a kernel later is a matter of moving a directory.
//!
//! # The rule for what may not enter
//!
//! `golem-core` must never gain `rusqlite`, `reqwest`, `sqlx`, `tokio`, or
//! `axum`. Those belong to adapters. `xtask check-walls` fails the build on
//! any of them, and additionally checks the two invariants the dependency list
//! cannot see: that [`types`] stays plain serde data, so no journaled value
//! can smuggle a capability, and that [`reducer`]'s state uses ordered maps,
//! so replay cannot diverge on a hash seed.
//!
//! It also checks `std::fs`, which nothing here may call. That wall went up
//! when [`prompt`] came off its sidecar file: a crate that decides has no
//! business holding a file, and the module that held one answered "there is
//! nowhere to write" by silently keeping an operator's prose in memory.
//! Reaching a file is [`context::ContextStore`]'s job, behind a port, where
//! failing to write is a returned error.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used)]
#![warn(missing_docs)]

// The vocabulary. Everything below depends on this and it depends on nothing.
pub mod types;

// Depend on `types` alone.
pub mod breaker;
pub mod context;
pub mod derive;
pub mod governance;
pub mod identity;
pub mod journal;
pub mod knowledge;
pub mod model;
pub mod policies;
pub mod project;
pub mod protocol;
pub mod reducer;
pub mod sandbox;
pub mod spec;
pub mod trace;
pub mod window; // types, model

// Second layer.
pub mod capabilities; // sandbox, policies
pub mod projection; // protocol, reducer
pub mod prompt; // derive
pub mod search_stats; // types, capabilities, reducer
pub mod source; // types, sandbox

// Authorization and effect execution over the capability registry.
pub mod executor; // policies, capabilities, journal

// The composition root's engine: wires every port together and runs the loop.
pub mod runtime; // reducer, journal, knowledge, identity, capabilities, sandbox, model, governance

// Wire frames and disclosure policy, over the runtime.
pub mod api; // protocol, runtime, journal
