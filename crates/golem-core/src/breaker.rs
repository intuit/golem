//! A circuit breaker for one connection: pure state, no I/O, no threads, and
//! no clock of its own.
//!
//! Every method that needs the time takes `now`, so a test states the time
//! instead of waiting for it, and backoff jitter comes from a generator seeded
//! at construction, so a test can say exactly what it was.
//!
//! What counts as a failure is the caller's decision, by one rule: the far end
//! did not answer. A refusal it did answer, a 401 or a 404, means it is up.

use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

/// How hard one call tries, when the breaker opens, and how often a down
/// connection is probed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Policy {
    /// Sends within one call, for the failures a wrapper may retry.
    pub attempts: u32,
    /// The first backoff span; it doubles per attempt.
    pub backoff_base: Duration,
    /// The longest backoff span.
    pub backoff_cap: Duration,
    /// Consecutive failures that open the breaker.
    pub open_after: u32,
    /// The first wait before probing a down connection; it doubles per
    /// failed probe.
    pub probe_base: Duration,
    /// The longest wait between probes.
    pub probe_cap: Duration,
    /// Further samples after the far end refused generated output, within
    /// `attempts`. Only a model gateway has such a refusal; everything else
    /// leaves it at zero.
    pub resamples: u32,
    /// The longest wait the far end may ask for (`Retry-After`) and still be
    /// retried. A longer one fails the call, naming the wait.
    pub patience: Duration,
}

impl Policy {
    /// The default policy, as a `const` for a policy written as one.
    pub const DEFAULT: Self = Self {
        attempts: 3,
        backoff_base: Duration::from_millis(200),
        backoff_cap: Duration::from_secs(2),
        open_after: 3,
        probe_base: Duration::from_secs(5),
        probe_cap: Duration::from_secs(60),
        resamples: 0,
        patience: Duration::from_secs(10),
    };

    /// The backoff span before send `attempt + 1`: `backoff_base` doubled
    /// per attempt, capped at `backoff_cap`. Each wrapper jitters within it
    /// its own way.
    #[must_use]
    pub fn backoff_span(&self, attempt: u32) -> Duration {
        let doubling = 1_u32 << attempt.saturating_sub(1).min(20);
        self.backoff_base
            .saturating_mul(doubling)
            .min(self.backoff_cap)
    }
}

impl Default for Policy {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Whether a call may go.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Admit {
    /// Send it.
    Go,
    /// The connection is down; the next try is in `retry_in`.
    Refuse {
        /// Until the next probe or trial.
        retry_in: Duration,
    },
}

/// What the breaker believes about its connection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Health {
    /// Calls go.
    Up,
    /// Calls are refused until a probe or trial succeeds.
    Down {
        /// When it went down.
        since: Instant,
        /// The last failure's text.
        why: String,
        /// When the next probe or trial is due.
        next_probe: Instant,
    },
}

/// A call refused because its connection is down.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refused {
    /// The connection's name, as a person would say it: `gateway`, `postgres`.
    pub name: String,
    /// Until the next probe or trial.
    pub retry_in: Duration,
}

impl std::fmt::Display for Refused {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} is down; retrying in {}s",
            self.name,
            seconds(self.retry_in)
        )
    }
}

impl std::error::Error for Refused {}

/// `d` in whole seconds, rounded up, and never less than one: "retrying in
/// 0s" reads as a promise already broken.
#[must_use]
pub fn seconds(d: Duration) -> u64 {
    u64::try_from(d.as_millis().div_ceil(1000))
        .unwrap_or(u64::MAX)
        .max(1)
}

/// One connection's breaker. `Send + Sync`; share it as `Arc<Breaker>`.
#[derive(Debug)]
pub struct Breaker {
    name: String,
    policy: Policy,
    state: Mutex<State>,
}

#[derive(Debug)]
struct State {
    failures: u32,
    down: Option<Down>,
    recoveries: u64,
    rng: u64,
}

#[derive(Debug)]
struct Down {
    since: Instant,
    why: String,
    interval: Duration,
    next_probe: Instant,
}

impl Breaker {
    /// A breaker that starts up. `seed` drives the backoff jitter.
    #[must_use]
    pub fn new(name: &str, policy: Policy, seed: u64) -> Self {
        Self {
            name: name.to_string(),
            policy,
            state: Mutex::new(State {
                failures: 0,
                down: None,
                recoveries: 0,
                // xorshift has one fixed point, zero.
                rng: seed | 1,
            }),
        }
    }

    /// The connection's name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The policy it was built with.
    #[must_use]
    pub fn policy(&self) -> Policy {
        self.policy
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Whether a call may go now. While down, the first call at or after the
    /// probe time goes as the one trial, and the next trial moves one
    /// interval later, so a trial that never reports back cannot wedge it.
    pub fn admit(&self, now: Instant) -> Admit {
        let mut state = self.state();
        let Some(down) = state.down.as_mut() else {
            return Admit::Go;
        };
        if now >= down.next_probe {
            down.next_probe = now + down.interval;
            return Admit::Go;
        }
        Admit::Refuse {
            retry_in: down.next_probe - now,
        }
    }

    /// What one call or probe came to. `Err` carries why, for the log.
    pub fn record(&self, now: Instant, outcome: Result<(), &str>) {
        let mut state = self.state();
        match outcome {
            Ok(()) => {
                state.failures = 0;
                if state.down.take().is_some() {
                    state.recoveries += 1;
                }
            }
            Err(why) => {
                if let Some(down) = state.down.as_mut() {
                    down.interval = (down.interval * 2).min(self.policy.probe_cap);
                    down.next_probe = now + down.interval;
                    down.why = why.to_string();
                    return;
                }
                state.failures = state.failures.saturating_add(1);
                if state.failures >= self.policy.open_after {
                    state.down = Some(Down {
                        since: now,
                        why: why.to_string(),
                        interval: self.policy.probe_base,
                        next_probe: now + self.policy.probe_base,
                    });
                }
            }
        }
    }

    /// How long to wait before send `attempt + 1` of one call: uniformly
    /// random up to [`Policy::backoff_span`].
    pub fn backoff(&self, attempt: u32) -> Duration {
        let span = self.policy.backoff_span(attempt);
        let nanos = u64::try_from(span.as_nanos()).unwrap_or(u64::MAX);
        if nanos == 0 {
            return Duration::ZERO;
        }
        Duration::from_nanos(self.next_random() % nanos.saturating_add(1))
    }

    fn next_random(&self) -> u64 {
        let mut state = self.state();
        let mut x = state.rng;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        state.rng = x;
        x
    }

    /// When a down connection should next be probed; `None` while up.
    #[must_use]
    pub fn probe_due(&self) -> Option<Instant> {
        self.state().down.as_ref().map(|d| d.next_probe)
    }

    /// What it believes now.
    #[must_use]
    pub fn health(&self) -> Health {
        match &self.state().down {
            None => Health::Up,
            Some(d) => Health::Down {
                since: d.since,
                why: d.why.clone(),
                next_probe: d.next_probe,
            },
        }
    }

    /// How many times it has gone from down to up.
    #[must_use]
    pub fn recoveries(&self) -> u64 {
        self.state().recoveries
    }
}

#[cfg(test)]
#[allow(clippy::disallowed_methods, clippy::unwrap_used)]
mod tests {
    use super::*;

    const S: Duration = Duration::from_secs(1);

    fn opened(at: Instant) -> Breaker {
        let b = Breaker::new("service", Policy::default(), 7);
        for _ in 0..3 {
            b.record(at, Err("connection refused"));
        }
        b
    }

    #[test]
    fn it_opens_after_open_after_consecutive_failures() {
        let t0 = Instant::now();
        let b = Breaker::new("service", Policy::default(), 7);
        b.record(t0, Err("connection refused"));
        b.record(t0, Err("connection refused"));
        assert_eq!(b.admit(t0), Admit::Go);
        assert_eq!(b.health(), Health::Up);
        b.record(t0, Err("connection refused"));
        assert_eq!(b.admit(t0), Admit::Refuse { retry_in: 5 * S });
        assert_eq!(
            b.health(),
            Health::Down {
                since: t0,
                why: "connection refused".into(),
                next_probe: t0 + 5 * S,
            }
        );
    }

    #[test]
    fn a_success_resets_the_count() {
        let t0 = Instant::now();
        let b = Breaker::new("service", Policy::default(), 7);
        b.record(t0, Err("refused"));
        b.record(t0, Err("refused"));
        b.record(t0, Ok(()));
        b.record(t0, Err("refused"));
        b.record(t0, Err("refused"));
        assert_eq!(b.admit(t0), Admit::Go);
    }

    #[test]
    fn the_probe_interval_doubles_to_the_cap_and_resets_on_recovery() {
        let t0 = Instant::now();
        let b = opened(t0);
        let mut at = t0;
        let mut waits = Vec::new();
        for _ in 0..6 {
            let due = b.probe_due().unwrap();
            waits.push(due - at);
            at = due;
            b.record(at, Err("still refused"));
        }
        assert_eq!(waits, [5, 10, 20, 40, 60, 60].map(|s| s * S));
        b.record(at, Ok(()));
        assert_eq!(b.health(), Health::Up);
        assert_eq!(b.recoveries(), 1);
        assert_eq!(b.probe_due(), None);
        for _ in 0..3 {
            b.record(at, Err("refused again"));
        }
        assert_eq!(b.probe_due(), Some(at + 5 * S), "the interval starts over");
    }

    #[test]
    fn without_a_prober_the_first_call_after_the_probe_time_is_the_one_trial() {
        let t0 = Instant::now();
        let b = opened(t0);
        assert_eq!(b.admit(t0 + 4 * S), Admit::Refuse { retry_in: S });
        assert_eq!(b.admit(t0 + 5 * S), Admit::Go, "the trial");
        assert_eq!(
            b.admit(t0 + 5 * S),
            Admit::Refuse { retry_in: 5 * S },
            "only one trial per interval"
        );
        b.record(t0 + 6 * S, Ok(()));
        assert_eq!(b.admit(t0 + 6 * S), Admit::Go);
    }

    #[test]
    fn backoff_is_full_jitter_under_the_cap_and_repeats_for_a_seed() {
        let a = Breaker::new("a", Policy::default(), 42);
        let b = Breaker::new("b", Policy::default(), 42);
        for attempt in 1..=6_u32 {
            let wait = a.backoff(attempt);
            assert_eq!(wait, b.backoff(attempt), "same seed, same waits");
            let span = (Duration::from_millis(200) * (1 << (attempt - 1))).min(2 * S);
            assert!(wait <= span, "attempt {attempt}: {wait:?} > {span:?}");
        }
    }

    #[test]
    fn the_backoff_span_doubles_from_the_base_to_the_cap() {
        let p = Policy {
            backoff_base: Duration::from_millis(400),
            backoff_cap: Duration::from_secs(8),
            ..Policy::default()
        };
        let spans: Vec<_> = (1..=7).map(|a| p.backoff_span(a)).collect();
        assert_eq!(
            spans,
            [400, 800, 1600, 3200, 6400, 8000, 8000].map(Duration::from_millis)
        );
        assert_eq!(p.backoff_span(u32::MAX), Duration::from_secs(8));
    }

    #[test]
    fn a_refusal_says_who_and_when_in_whole_seconds() {
        let r = Refused {
            name: "service".into(),
            retry_in: Duration::from_millis(4200),
        };
        assert_eq!(r.to_string(), "service is down; retrying in 5s");
        let now = Refused {
            name: "postgres".into(),
            retry_in: Duration::ZERO,
        };
        assert_eq!(now.to_string(), "postgres is down; retrying in 1s");
    }
}
