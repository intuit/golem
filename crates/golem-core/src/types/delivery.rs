//! Outbound delivery obligations and channel backpressure policy.

use serde::{Deserialize, Serialize};

use crate::types::ids::{EventId, Seq};

/// Result of confirming delivery of an outbound message.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum DeliveryResult {
    /// Transport confirmed delivery.
    Confirmed,
    /// Delivery failed permanently or exhausted retries.
    Failed,
}

/// Journaled obligation to deliver an event to an external destination.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeliveryObligation {
    /// Event whose delivery must be confirmed.
    pub event_id: EventId,
    /// Sequence when the obligation was created.
    pub at_seq: Seq,
    /// Opaque destination identifier for the transport adapter.
    pub destination: String,
    /// Whether a [`crate::types::EventBody::DeliveryAck`] has been folded.
    pub acked: bool,
}

/// Policy when an outbound subscriber channel is full.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum ChannelFull {
    /// Drop the slow subscriber and continue.
    ///
    /// Declared but not used; runtime currently implements
    /// [`ChannelFull::FailEffect`] only.
    DropSubscriber,
    /// Fail the effect that attempted to push.
    FailEffect,
}
