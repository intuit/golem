//! Every number a replica can be wrong about, in one place.
//!
use std::net::SocketAddr;
use std::time::Duration;

use golem_core::protocol::{Detail, Disclosure};
use golem_core::types::{BudgetAllowance, Class};
use golem_transport_ws::Config as TransportConfig;

/// What a deployment sets, transport and session together.
pub struct Tuning {
    /// Limits the socket edge enforces.
    pub transport: TransportConfig,
    /// Limits each session is built with.
    pub session: SessionTuning,
}

/// Per-session limits, applied by whichever factory builds the session.
///
/// `Copy` because a factory closure is called once per session and would
/// otherwise have to clone this on every call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SessionTuning {
    /// Model calls before a run suspends on budget.
    pub model_budget: u32,
    /// Capability calls before a run suspends on budget.
    pub cap_budget: u32,
    /// What each sub agent may spend, reserved from its parent.
    pub child_allowance: BudgetAllowance,
    /// How many sub agents may be in flight at once.
    pub max_delegations: u32,
    /// How long a model call may wait for a blocking thread.
    pub queue_deadline: Duration,
    /// Turns of history a client is seeded with on attach.
    pub replay_turns: usize,
    /// What a session's stream may carry.
    pub disclose: Disclosure,
}

/// `--disclose-detail`, as a flag value.
///
/// A separate type because `clap::ValueEnum` on
/// [`golem_core::protocol::Detail`] would make `golem-core` depend on `clap`
/// to describe its own data, and a command-line vocabulary is the binary's
/// concern.
#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
#[value(rename_all = "kebab-case")]
pub enum DiscloseDetail {
    /// The conversation and nothing about the harness.
    Conversation,
    /// Everything the journal holds about the run.
    Diagnostic,
}

/// The serve flags, flattened into whichever binary is parsing.
#[derive(clap::Args, Clone, Debug)]
pub struct ServeArgs {
    /// Address to bind.
    #[arg(long, default_value = "127.0.0.1:8788")]
    pub bind: String,
    /// Sessions to hold before refusing upgrades with 503.
    #[arg(long, default_value_t = 1000)]
    pub max_sessions: usize,
    /// How long a session with no connection and nothing in flight lives.
    #[arg(long, default_value_t = 300)]
    pub idle_ttl_secs: u64,
    /// Frames one connection may fall behind before it is dropped.
    #[arg(long, default_value_t = 256)]
    pub send_queue: usize,
    /// Frames retained per session for resume.
    #[arg(long, default_value_t = 1024)]
    pub ring: usize,
    /// How long one connection lives before it must re-authenticate.
    #[arg(long, default_value_t = 3600)]
    pub max_connection_age_secs: u64,
    /// How often a silent connection is pinged.
    #[arg(long, default_value_t = 30)]
    pub heartbeat_secs: u64,
    /// Model calls a session may make before suspending on budget.
    #[arg(long, default_value_t = 512)]
    pub model_budget: u32,
    /// Capability calls a session may make before suspending on budget.
    #[arg(long, default_value_t = 512)]
    pub cap_budget: u32,
    /// Sub agents one session may run at once. Zero disables delegation.
    #[arg(long, default_value_t = 0)]
    pub max_delegations: u32,
    /// Model calls reserved for each sub agent.
    #[arg(long, default_value_t = 8)]
    pub child_model_calls: u32,
    /// Capability calls reserved for each sub agent.
    #[arg(long, default_value_t = 16)]
    pub child_cap_calls: u32,
    /// Seconds a model call may wait for a blocking thread before its turn fails.
    #[arg(long, default_value_t = 30)]
    pub queue_deadline_secs: u64,
    /// Turns of history a client is seeded with when it attaches.
    ///
    /// Related to `--ring`: a seeded window larger than the ring is truncated
    /// for the second connection onward, which would silently shorten history
    /// for a reconnect.
    #[arg(long, default_value_t = golem_session::REPLAY_TURNS)]
    pub replay_turns: usize,
    /// How much of the harness a client's stream may describe.
    ///
    /// `diagnostic` requires a build with `golem-core`'s `diagnostic-stream`
    /// feature and is refused otherwise, rather than quietly serving
    /// `conversation`.
    #[arg(long, default_value = "conversation")]
    pub disclose_detail: DiscloseDetail,
    // The host must apply this when it constructs its Tokio runtime.
    /// Blocking threads to allow. One model call holds one for its whole
    /// duration. Tokio's default of 512 when unset.
    #[arg(long)]
    pub max_blocking_threads: Option<usize>,
}

impl ServeArgs {
    /// Resolve the flags into typed limits.
    ///
    /// # Errors
    ///
    /// When `bind` is not a socket address.
    pub fn tuning(&self) -> anyhow::Result<Tuning> {
        let bind: SocketAddr = self.bind.parse()?;
        // Two mechanisms, because they fail differently. The feature makes
        // `Diagnostic` impossible to emit; this makes asking for it
        // impossible to miss. Neither suffices alone: the feature alone
        // degrades silently, and this alone is only configuration.
        let detail = match self.disclose_detail {
            DiscloseDetail::Conversation => Detail::Conversation,
            DiscloseDetail::Diagnostic => {
                anyhow::ensure!(
                    golem_core::project::diagnostic_available(),
                    "--disclose-detail diagnostic needs a build with \
                     golem-core's `diagnostic-stream` feature; this binary \
                     was built without it and would serve `conversation` \
                     instead"
                );
                Detail::Diagnostic
            }
        };
        Ok(Tuning {
            transport: TransportConfig {
                bind,
                max_sessions: self.max_sessions,
                idle_ttl: Duration::from_secs(self.idle_ttl_secs),
                send_queue: self.send_queue,
                ring: self.ring,
                max_connection_age: Duration::from_secs(self.max_connection_age_secs),
                heartbeat: Duration::from_secs(self.heartbeat_secs),
            },
            session: SessionTuning {
                model_budget: self.model_budget,
                cap_budget: self.cap_budget,
                child_allowance: BudgetAllowance::new(self.child_model_calls, self.child_cap_calls),
                max_delegations: self.max_delegations,
                queue_deadline: Duration::from_secs(self.queue_deadline_secs),
                replay_turns: self.replay_turns,
                disclose: Disclosure {
                    // Widened past `Disclosure::default()`, and with no flag,
                    // because it is not a deployment's choice here: a
                    // connection is authenticated as one subject and serves
                    // that subject their own session, so withholding their
                    // own messages from them would only be a bug. Only the
                    // detail axis has a caller asking for both settings.
                    content: Class::CustomerContent,
                    detail,
                },
            },
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct Harness {
        #[command(flatten)]
        serve: ServeArgs,
    }

    fn parse(args: &[&str]) -> Tuning {
        let mut argv = vec!["harness"];
        argv.extend_from_slice(args);
        Harness::parse_from(argv).serve.tuning().unwrap()
    }

    #[test]
    fn the_defaults_are_the_ones_the_shipped_binary_had() {
        let t = parse(&[]);
        assert_eq!(t.transport.bind.port(), 8788);
        assert_eq!(t.transport.max_sessions, 1000);
        assert_eq!(t.transport.idle_ttl, Duration::from_secs(300));
        assert_eq!(t.transport.send_queue, 256);
        assert_eq!(t.transport.ring, 1024);
        assert_eq!(t.session.queue_deadline, golem_session::QUEUE_DEADLINE);
    }

    /// A deployment that says nothing gets the default window, the narrow end
    /// of the detail axis, and a content ceiling of the subject's own
    /// content — a connection here is authenticated as one subject, and
    /// `Disclosure::default()` would withhold that subject's own messages
    /// from them.
    #[test]
    fn disclosure_defaults_to_the_narrow_end() {
        let t = parse(&[]);
        assert_eq!(t.session.replay_turns, golem_session::REPLAY_TURNS);
        assert_eq!(
            t.session.disclose,
            Disclosure {
                content: Class::CustomerContent,
                detail: Detail::Conversation,
            }
        );
    }

    #[test]
    fn the_window_is_reachable_from_the_command_line() {
        assert_eq!(parse(&["--replay-turns", "12"]).session.replay_turns, 12);
    }

    /// A silent downgrade is its own bug: an operator who set `diagnostic`
    /// and got `conversation` learns nothing. The library cannot print, so it
    /// refuses and the binary reports.
    #[test]
    fn asking_for_diagnostic_detail_is_answered_one_way_or_the_other() {
        let asked = Harness::parse_from(["harness", "--disclose-detail", "diagnostic"]).serve;
        if golem_core::project::diagnostic_available() {
            assert_eq!(
                asked.tuning().unwrap().session.disclose.detail,
                Detail::Diagnostic
            );
        } else {
            // Destructured rather than `expect_err`, which would need
            // `Tuning: Debug` — a trait bound this test has no other use for.
            let Err(refused) = asked.tuning() else {
                panic!("a build without the feature must refuse");
            };
            assert!(
                refused.to_string().contains("diagnostic-stream"),
                "the operator is told which feature is missing: {refused}"
            );
        }
    }

    /// The narrow level is always available, feature or not.
    #[test]
    fn conversation_detail_is_always_buildable() {
        let t = parse(&["--disclose-detail", "conversation"]);
        assert_eq!(t.session.disclose.detail, Detail::Conversation);
    }

    /// The bench's whole workload is sub agents, and the shipped binary
    /// refused to make any. A flag is the difference between measuring
    /// delegation and measuring its absence.
    #[test]
    fn delegation_is_reachable_from_the_command_line() {
        let t = parse(&[
            "--max-delegations",
            "10",
            "--child-model-calls",
            "8",
            "--child-cap-calls",
            "16",
        ]);
        assert_eq!(t.session.max_delegations, 10);
        assert_eq!(t.session.child_allowance, BudgetAllowance::new(8, 16));
    }

    /// The capacity ceiling was this flag's absence, so the test that matters
    /// is that a deployment can reach it at all — and that leaving it alone
    /// still means "whatever Tokio does", not a number this crate invented.
    #[test]
    fn the_blocking_pool_is_reachable_and_unset_by_default() {
        let unset = Harness::parse_from(["harness"]).serve;
        assert_eq!(unset.max_blocking_threads, None);

        let set = Harness::parse_from(["harness", "--max-blocking-threads", "4096"]).serve;
        assert_eq!(set.max_blocking_threads, Some(4096));
    }

    #[test]
    fn a_bad_bind_is_an_error_and_not_a_panic() {
        let parsed = Harness::parse_from(["harness", "--bind", "not-an-address"]);
        assert!(parsed.serve.tuning().is_err());
    }
}
