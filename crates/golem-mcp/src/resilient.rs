//! A [`Post`] with a circuit breaker per URL.
//!
//! Share a [`ResilientPost`] across clients to coordinate retries. Only
//! requests known to be unsent ([`NotSent`]) can be retried safely.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use golem_core::breaker::{Admit, Breaker, Policy, Refused};

use crate::client::{NotSent, Post, Response};

/// How long a probe waits for an answer.
const PROBE_TIMEOUT: Duration = Duration::from_secs(3);

/// The one message a probe sends. Any answer means the server is up.
const INITIALIZE: &str = r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"golem-probe","version":"1"}}}"#;

/// Whether an HTTP status says nobody answered: a gateway in front of the
/// server reporting that the server is not there.
#[must_use]
pub fn is_outage(code: u16) -> bool {
    matches!(code, 502..=504)
}

type Sleep = dyn Fn(Duration) + Send + Sync;

/// [`Post`] behind a breaker per URL.
pub struct ResilientPost {
    inner: Arc<dyn Post>,
    policy: Policy,
    breakers: Mutex<BTreeMap<String, Arc<Breaker>>>,
    sleep: Box<Sleep>,
}

impl ResilientPost {
    /// Wrap `inner`, with one breaker per URL on `policy`.
    #[must_use]
    pub fn new(inner: Arc<dyn Post>, policy: Policy) -> Self {
        Self {
            inner,
            policy,
            breakers: Mutex::new(BTreeMap::new()),
            sleep: Box::new(std::thread::sleep),
        }
    }

    /// Wait with `sleep` between retries instead of blocking the thread.
    #[must_use]
    pub fn with_sleep(mut self, sleep: impl Fn(Duration) + Send + Sync + 'static) -> Self {
        self.sleep = Box::new(sleep);
        self
    }

    fn lock(&self) -> MutexGuard<'_, BTreeMap<String, Arc<Breaker>>> {
        self.breakers.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The policy each URL's breaker gets unless [`ResilientPost::configure`]
    /// gave it another.
    #[must_use]
    pub fn policy(&self) -> Policy {
        self.policy
    }

    /// Call `url`'s breaker `name` in refusals and logs. Only before the
    /// first call to `url`: a breaker already made keeps its name.
    pub fn name(&self, url: &str, name: &str) {
        let policy = self.policy;
        self.lock()
            .entry(url.to_string())
            .or_insert_with(|| Arc::new(Breaker::new(name, policy, seed(url))));
    }

    /// Call `url`'s breaker `name` and run it on `policy` instead of the one
    /// this was built with, as a server's `[breaker]` table in `mcp.toml`
    /// asks. Replaces a breaker already made for `url`, state and all, so
    /// call it at startup, before anything holds `url`'s breaker.
    pub fn configure(&self, url: &str, name: &str, policy: Policy) {
        self.lock().insert(
            url.to_string(),
            Arc::new(Breaker::new(name, policy, seed(url))),
        );
    }

    /// `url`'s breaker, made on first use and named for the URL's host and
    /// port unless [`ResilientPost::name`] named it first.
    pub fn breaker(&self, url: &str) -> Arc<Breaker> {
        let policy = self.policy;
        Arc::clone(
            self.lock()
                .entry(url.to_string())
                .or_insert_with(|| Arc::new(Breaker::new(authority(url), policy, seed(url)))),
        )
    }

    /// One MCP `initialize` to `url`, past the breaker. `Ok` for any answer
    /// but a gateway's 502–504.
    ///
    /// # Errors
    ///
    /// Why nothing answered.
    pub fn probe(&self, url: &str) -> Result<(), String> {
        match self.inner.post(url, INITIALIZE, &[], None, PROBE_TIMEOUT) {
            Ok(r) if is_outage(r.code) => Err(format!("HTTP {}", r.code)),
            Ok(_) => Ok(()),
            Err(e) => Err(e.to_string()),
        }
    }
}

impl Post for ResilientPost {
    fn post(
        &self,
        url: &str,
        body: &str,
        headers: &[(&str, String)],
        carry_header: Option<&str>,
        timeout: Duration,
    ) -> anyhow::Result<Response> {
        let breaker = self.breaker(url);
        let mut attempt = 1;
        loop {
            if let Admit::Refuse { retry_in } = breaker.admit(Instant::now()) {
                return Err(Refused {
                    name: breaker.name().to_string(),
                    retry_in,
                }
                .into());
            }
            let sent = self.inner.post(url, body, headers, carry_header, timeout);
            // Every send counts, not every call: a server down at discovery
            // makes one call, and three refused connections in a row are
            // already the answer.
            let now = Instant::now();
            match &sent {
                Ok(r) if is_outage(r.code) => {
                    breaker.record(now, Err(&format!("HTTP {}", r.code)));
                }
                Ok(_) => breaker.record(now, Ok(())),
                Err(e) => breaker.record(now, Err(&e.to_string())),
            }
            let unsent = matches!(&sent, Err(e) if e.is::<NotSent>());
            if !unsent || attempt >= breaker.policy().attempts {
                return sent;
            }
            (self.sleep)(breaker.backoff(attempt));
            attempt += 1;
        }
    }
}

/// `host:port` from a URL, for a breaker nobody named.
fn authority(url: &str) -> &str {
    let rest = url.split_once("://").map_or(url, |(_, rest)| rest);
    rest.split('/').next().unwrap_or(rest)
}

/// A jitter seed that differs per URL and per process, so replicas that lose
/// the same server do not retry in step.
fn seed(url: &str) -> u64 {
    let fnv = url.bytes().fold(0xcbf2_9ce4_8422_2325_u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    });
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    fnv ^ nanos
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicU32, Ordering};

    use golem_core::breaker::Health;

    use super::*;

    const URL: &str = "http://127.0.0.1:3100/mcp";

    enum Next {
        Unsent,
        Lost,
        Code(u16),
    }

    /// Answers each POST with the next scripted outcome, then 200.
    struct Scripted {
        script: Mutex<VecDeque<Next>>,
        sent: AtomicU32,
    }

    impl Post for Scripted {
        fn post(
            &self,
            _url: &str,
            _body: &str,
            _headers: &[(&str, String)],
            _carry: Option<&str>,
            _timeout: Duration,
        ) -> anyhow::Result<Response> {
            self.sent.fetch_add(1, Ordering::SeqCst);
            match self
                .script
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or(Next::Code(200))
            {
                Next::Unsent => Err(NotSent("connection refused".into()).into()),
                Next::Lost => anyhow::bail!("operation timed out"),
                Next::Code(code) => Ok(Response {
                    code,
                    ..Response::default()
                }),
            }
        }
    }

    fn quick() -> Policy {
        Policy {
            backoff_base: Duration::from_millis(1),
            backoff_cap: Duration::from_millis(1),
            ..Policy::default()
        }
    }

    fn resilient(script: impl IntoIterator<Item = Next>) -> (Arc<Scripted>, ResilientPost) {
        let inner = Arc::new(Scripted {
            script: Mutex::new(script.into_iter().collect()),
            sent: AtomicU32::new(0),
        });
        let post = ResilientPost::new(inner.clone(), quick()).with_sleep(|_| {});
        post.name(URL, "service");
        (inner, post)
    }

    fn send(post: &ResilientPost) -> anyhow::Result<Response> {
        post.post(URL, "{}", &[], None, Duration::from_secs(1))
    }

    #[test]
    fn a_send_that_never_left_is_retried_until_it_lands() {
        let (inner, post) = resilient([Next::Unsent, Next::Unsent, Next::Code(200)]);
        assert_eq!(send(&post).unwrap().code, 200);
        assert_eq!(inner.sent.load(Ordering::SeqCst), 3);
        assert_eq!(post.breaker(URL).health(), Health::Up);
    }

    #[test]
    fn a_configured_url_spends_its_own_attempts() {
        let (inner, post) = resilient([Next::Unsent, Next::Unsent, Next::Code(200)]);
        post.configure(
            URL,
            "service",
            Policy {
                attempts: 2,
                open_after: 5,
                ..quick()
            },
        );
        assert!(send(&post).unwrap_err().is::<NotSent>());
        assert_eq!(inner.sent.load(Ordering::SeqCst), 2, "two, not three");
        assert_eq!(post.breaker(URL).name(), "service");
        assert_eq!(post.breaker(URL).policy().open_after, 5);
    }

    #[test]
    fn a_send_that_reached_the_server_is_never_sent_again() {
        let (inner, post) = resilient([Next::Lost]);
        assert!(send(&post).unwrap_err().to_string().contains("timed out"));
        assert_eq!(inner.sent.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn three_unsent_sends_open_it_and_the_next_call_is_refused_by_name() {
        let (inner, post) = resilient([Next::Unsent, Next::Unsent, Next::Unsent]);
        assert!(send(&post).unwrap_err().is::<NotSent>());
        let refused = send(&post).unwrap_err();
        assert!(refused.is::<Refused>());
        assert_eq!(refused.to_string(), "service is down; retrying in 5s");
        assert_eq!(
            inner.sent.load(Ordering::SeqCst),
            3,
            "the refusal sent nothing"
        );
    }

    #[test]
    fn any_answer_is_up_even_a_refusal() {
        let (_, post) = resilient([
            Next::Code(401),
            Next::Code(401),
            Next::Code(401),
            Next::Code(404),
        ]);
        for _ in 0..4 {
            assert!(send(&post).is_ok());
        }
        assert_eq!(post.breaker(URL).health(), Health::Up);
    }

    #[test]
    fn a_gateway_saying_nobody_is_there_counts_as_down_and_is_not_resent() {
        let (inner, post) = resilient([Next::Code(503), Next::Code(503), Next::Code(503)]);
        for _ in 0..3 {
            assert_eq!(send(&post).unwrap().code, 503, "the caller still sees it");
        }
        assert_eq!(inner.sent.load(Ordering::SeqCst), 3);
        assert!(send(&post).unwrap_err().is::<Refused>());
    }

    #[test]
    fn a_probe_goes_past_the_breaker_and_any_answer_is_up() {
        let (_, post) = resilient([Next::Unsent, Next::Unsent, Next::Unsent, Next::Code(401)]);
        assert!(send(&post).is_err());
        assert_eq!(post.probe(URL), Ok(()));
    }

    #[test]
    fn a_probe_that_reaches_nothing_says_why() {
        let (_, post) = resilient([Next::Unsent]);
        assert_eq!(post.probe(URL), Err("connection refused".into()));
    }

    #[test]
    fn one_breaker_per_url_named_for_its_host_unless_named() {
        let (_, post) = resilient([]);
        assert!(Arc::ptr_eq(&post.breaker(URL), &post.breaker(URL)));
        assert_eq!(post.breaker(URL).name(), "service");
        assert_eq!(
            post.breaker("http://example.com:8080/mcp").name(),
            "example.com:8080"
        );
    }
}
