//! The shared vocabulary every Golem crate speaks.
//!
//! This crate is the pure domain layer: identifiers, journal events, reducer
//! effects, capability declarations, data classification, and the payloads
//! that carry them. It depends only on serde, hashing, and base64 — no async runtime,
//! database drivers, HTTP clients, clocks, or spec resolution. Anything that
//! touches the outside world imports these types; nothing here performs IO.
//!
//! # How it fits together
//!
//! The core loop (`EventBody` → reducer → `Effect`) is implemented in
//! other crates, but the *words* live here:
//!
//! ```text
//!   JournalEvent { body: EventBody }  →  reducer  →  Vec<Effect>
//!                                              ↓
//!                                    capability_result (EventBody)
//! ```
//!
//! [`JournalEvent`] is what the journal stores. [`Effect`] is what the reducer
//! emits and the executor performs. [`Outcome`] is the only part of a capability
//! result the reducer reads; the payload stays opaque. [`Class`] and
//! [`FlowLabel`] govern what regulated data may flow where.
//!
//! # Example
//!
//! Build a user-message event, inspect its kind, and round-trip the body
//! through JSON — the same path a journal adapter uses on read:
//!
//! ```
//! use golem_core::types::*;
//!
//! let key = SessionKey::new(
//!     TenantId::from_raw(1),
//!     SubjectId::from_raw(1),
//!     SessionId::from_raw(1),
//! );
//!
//! let body = EventBody::UserMessage {
//!     text: Payload::inline_text("hello", Class::CustomerContent),
//!     interrupt: false,
//!     client_msg_id: ClientMsgId::from_raw(1),
//!     source: EventSource::Transport,
//!     attachments: Vec::new(),
//! };
//!
//! assert_eq!(body.kind_name(), "user_message");
//! assert!(body.is_input());
//! assert_eq!(body.source_class(), Class::CustomerContent);
//!
//! let bytes = serde_json::to_vec(&body).unwrap();
//! let decoded = decode_body(&bytes).unwrap();
//! assert_eq!(decoded, body);
//! ```
//!
//! # Properties you can rely on
//!
//! - **Pure data.** No hidden IO, no ambient state, no side effects.
//! - **Serde-stable.** Events and effects round-trip as tagged JSON with
//!   `deny_unknown_fields` on most structs, so unknown shapes fail decode rather
//!   than silently drop fields.
//! - **Classification at the source.** [`Payload::class`] and
//!   [`EventBody::source_class`] reflect what the producer stamped, not an
//!   inference pass.
//! - **Input vs loop events.** [`EventBody::is_input`] marks the unfenced,
//!   deduplicated writer class (`user_message`, `approval`, `invoke`, …).
//!
//! # Not yet implemented
//!
//! Several event kinds are defined and serialized but the reducer treats them
//! as no-ops today: `Fork`, `Revert`, `Artifact`, `Compaction`,
//! `KnowledgeRecalled`, and `TimerFired`. `Compaction` and
//! `KnowledgeRecalled` are read by the transcript rather than the fold — see
//! [`crate::window`] and [`crate::knowledge`].
//!
//! [`Effect::CreateChild`] and [`ChannelFull::DropSubscriber`] are declared but
//! not emitted or handled in the current harness. [`Reservation`] mirrors
//! [`EventBody::BudgetReserved`] but is not constructed outside tests.
//!

pub mod app;
pub mod b64;
pub mod budget;
pub mod capability;
pub mod class;
pub mod compat;
pub mod delivery;
pub mod dsn;
pub mod effect;
pub mod event;
pub mod experiment;
pub mod grant;
pub mod hash;
pub mod ids;
pub mod knowledge;
pub mod label;
pub mod outcome;
pub mod payload;
pub mod quality;
pub mod scope;
pub mod service;
pub mod terminal;
pub mod tool_search;
pub mod trace;
pub mod tree;

pub use app::*;
pub use budget::*;
pub use capability::*;
pub use class::*;
pub use compat::*;
pub use delivery::*;
pub use dsn::*;
pub use effect::*;
pub use event::*;
pub use experiment::*;
pub use grant::*;
pub use hash::*;
pub use ids::*;
pub use label::*;
pub use outcome::*;
pub use payload::*;
pub use quality::*;
pub use scope::*;
pub use service::*;
pub use terminal::*;
pub use tool_search::*;
pub use trace::*;
pub use tree::*;

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests;
