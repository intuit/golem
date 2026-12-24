//! What a replica is holding, and what it has refused.
//!
//! A bench and an operator want the same numbers, so they are one type. The
//! interesting ones are the refusals: a replica that sheds load deliberately
//! looks, from the outside, exactly like one that is failing — unless it says
//! which it is doing.

use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicU64, Ordering};

/// A point-in-time reading of one replica.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Stats {
    /// Sessions this replica is holding.
    pub resident: usize,
    /// Connections attached to them, which may be more or fewer.
    ///
    /// Fewer because a session outlives its socket; more because a reconnect
    /// can overlap its predecessor.
    pub connections: usize,
    /// Upgrades refused because the replica was at capacity.
    pub refused: u64,
    /// Connections dropped for not reading their frames.
    ///
    /// The session survived each of these. A number that climbs while
    /// `resident` holds steady is clients failing, not the replica.
    pub disconnected_slow: u64,
    /// Connections dropped for not answering a keepalive.
    ///
    /// Distinct from `disconnected_slow`: that client was reading too slowly,
    /// this one was not there at all. A number that climbs here is routes
    /// dying without a close frame, which is invisible from every other
    /// counter.
    pub disconnected_unresponsive: u64,
    /// Connections ended on reaching their maximum age.
    ///
    /// Expected traffic, not a fault: it is how often clients are made to
    /// present a credential again. Worth watching only against `connections`,
    /// where a ratio near one means the age limit is shorter than a session.
    pub expired: u64,
    /// Frames dropped because they would not serialize.
    ///
    /// Always zero in a healthy build — a frame that cannot encode is a defect
    /// in the protocol types, not something a client can provoke. Counted
    /// because the alternative was losing them in silence.
    pub dropped_unencodable: u64,
    /// Idle sessions reclaimed.
    pub evicted: u64,
    /// Frames retained across every ring, which is the memory resume costs.
    pub ring_frames: usize,
}

/// The running totals behind [`Stats`].
///
/// Atomics rather than a lock because these are counted on the hot path — a
/// refusal happens while a replica is already under pressure, which is the
/// worst moment to be queueing for a mutex.
#[derive(Debug, Default)]
pub struct Counters {
    refused: AtomicU64,
    disconnected_slow: AtomicU64,
    disconnected_unresponsive: AtomicU64,
    expired: AtomicU64,
    dropped_unencodable: AtomicU64,
    evicted: AtomicU64,
}

impl Counters {
    /// Count one refused upgrade.
    pub fn refused(&self) {
        self.refused.fetch_add(1, Ordering::Relaxed);
    }

    /// Count one connection dropped for falling behind.
    pub fn disconnected_slow(&self) {
        self.disconnected_slow.fetch_add(1, Ordering::Relaxed);
    }

    /// Count one connection dropped for not answering a keepalive.
    pub fn disconnected_unresponsive(&self) {
        self.disconnected_unresponsive
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Count one connection ended at its maximum age.
    pub fn expired(&self) {
        self.expired.fetch_add(1, Ordering::Relaxed);
    }

    /// Count one frame that would not serialize.
    pub fn dropped_unencodable(&self) {
        self.dropped_unencodable.fetch_add(1, Ordering::Relaxed);
    }

    /// Count one evicted session.
    pub fn evicted(&self) {
        self.evicted.fetch_add(1, Ordering::Relaxed);
    }

    /// Fill in the counted fields of a reading.
    ///
    /// The uncounted ones — what is resident right now — are the registry's
    /// to supply, because they are a state of the map and not a total.
    #[must_use]
    pub fn into_stats(&self, resident: usize, connections: usize, ring_frames: usize) -> Stats {
        Stats {
            resident,
            connections,
            ring_frames,
            refused: self.refused.load(Ordering::Relaxed),
            disconnected_slow: self.disconnected_slow.load(Ordering::Relaxed),
            disconnected_unresponsive: self.disconnected_unresponsive.load(Ordering::Relaxed),
            expired: self.expired.load(Ordering::Relaxed),
            dropped_unencodable: self.dropped_unencodable.load(Ordering::Relaxed),
            evicted: self.evicted.load(Ordering::Relaxed),
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    /// Serialized by name, so a bench reading a field it does not know about
    /// is a missing metric rather than a silently shifted one.
    #[test]
    fn stats_round_trip_by_name() {
        let counters = Counters::default();
        counters.refused();
        counters.refused();
        counters.evicted();
        let stats = counters.into_stats(3, 4, 120);

        let text = serde_json::to_string(&stats).expect("encode");
        assert!(text.contains("\"refused\":2"), "got {text}");
        assert_eq!(serde_json::from_str::<Stats>(&text).expect("decode"), stats);
    }
}
