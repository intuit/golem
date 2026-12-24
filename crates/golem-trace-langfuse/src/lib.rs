//! Posts a session's agent traces to Langfuse.
//!
//! [`LangfuseSink`] is a [`TraceSink`]. The session actor hands it an
//! [`Observation`] and moves on. A bounded queue sits between the two, and a
//! worker thread posts batches to `{host}/api/public/ingestion` with HTTP
//! Basic auth: the public key is the user name and the secret key is the
//! password. A slow or unreachable Langfuse costs dropped observations and a
//! warning, never a turn. Each batch goes through a
//! [`golem_core::breaker::Breaker`] named `Langfuse`, shared by the batch sender.
//! On failure, timeouts, refused connections, and 5xx are retried with
//! backoff and open the breaker; a 429 waits for `Retry-After`; any other
//! answer counts as Langfuse being up.
//!
//! What reaches this crate was already filtered by the session's content
//! policy (see [`golem_core::trace`]). It posts the strings it is given and
//! classifies nothing. Its logs carry session ids and HTTP statuses, never
//! prompt or tool text.
//!
//! The worker is a plain thread with a blocking client rather than a task,
//! so a sink works the same from any composition root, with or without a
//! Tokio runtime, and a reqwest blocking client is never built or dropped
//! on a runtime thread.
//!
//! Call [`TraceSink::flush`] before dropping the last handle when the process
//! must drain the queue; dropping alone closes the channel and the worker
//! posts what it still holds on its way out.
//!

mod ingest;

pub use ingest::{batch, iso};

use std::fmt;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender, TrySendError};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use golem_core::breaker::{Admit, Breaker, Policy};
use golem_core::trace::{Observation, TraceSink};

/// Where traces go when the keys are set and `LANGFUSE_HOST` is not.
pub const DEFAULT_HOST: &str = "https://cloud.langfuse.com";

/// One Langfuse project, and whether customer text may be sent to it.
#[derive(Clone, PartialEq, Eq)]
pub struct Settings {
    /// Base URL, without a trailing slash.
    pub host: String,
    /// The project's public key.
    pub public_key: String,
    /// The project's secret key. Never printed.
    pub secret_key: String,
    /// `GOLEM_LANGFUSE_CONTENT=1`.
    pub content: bool,
}

impl fmt::Debug for Settings {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Settings")
            .field("host", &self.host)
            .field("public_key", &self.public_key)
            .field("secret_key", &"<redacted>")
            .field("content", &self.content)
            .finish()
    }
}

/// What the environment asks for.
#[derive(Debug, PartialEq, Eq)]
pub enum FromEnv {
    /// Nothing is set: trace nothing, and say nothing.
    Off,
    /// Half-configured: trace nothing, and name the variable that is missing.
    Missing(&'static str),
    /// Keys are set but `LANGFUSE_HOST` is not HTTPS (except loopback HTTP).
    Insecure(String),
    /// Trace to this project.
    On(Settings),
}

/// Read the four variables through `get`. An empty value counts as unset,
/// so the blank lines in `.env.example` mean off.
pub fn settings(get: impl Fn(&str) -> Option<String>) -> FromEnv {
    let read = |name: &str| {
        get(name)
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty())
    };
    let host = read("LANGFUSE_HOST");
    match (read("LANGFUSE_PUBLIC_KEY"), read("LANGFUSE_SECRET_KEY")) {
        (None, None) if host.is_none() => FromEnv::Off,
        (None, _) => FromEnv::Missing("LANGFUSE_PUBLIC_KEY"),
        (Some(_), None) => FromEnv::Missing("LANGFUSE_SECRET_KEY"),
        (Some(public_key), Some(secret_key)) => {
            let host = host
                .unwrap_or_else(|| DEFAULT_HOST.to_string())
                .trim_end_matches('/')
                .to_string();
            if host_allowed(&host) {
                FromEnv::On(Settings {
                    host,
                    public_key,
                    secret_key,
                    content: read("GOLEM_LANGFUSE_CONTENT").as_deref() == Some("1"),
                })
            } else {
                FromEnv::Insecure(host)
            }
        }
    }
}

/// Same URL string the worker posts to (`{host}/api/public/ingestion`).
fn ingestion_endpoint(host: &str) -> String {
    format!("{host}/api/public/ingestion")
}

fn host_allowed(host: &str) -> bool {
    validate_base(host).is_ok()
}

fn validate_base(host: &str) -> Result<(), ()> {
    if host.contains(":///") {
        return Err(());
    }
    let base = reqwest::Url::parse(host).map_err(|_| ())?;
    if base.host().is_none() {
        return Err(());
    }
    if !base.username().is_empty() || base.password().is_some() {
        return Err(());
    }
    // A query or fragment swallows the appended ingestion path, so the post
    // would hit `/` instead of `/api/public/ingestion`.
    if base.query().is_some() || base.fragment().is_some() {
        return Err(());
    }
    match base.scheme() {
        "https" => {}
        "http" if is_loopback_http_url(&base) => {}
        _ => return Err(()),
    }
    let endpoint = reqwest::Url::parse(&ingestion_endpoint(host)).map_err(|_| ())?;
    if base.scheme() != endpoint.scheme()
        || base.host() != endpoint.host()
        || base.port() != endpoint.port()
    {
        return Err(());
    }
    Ok(())
}

fn is_loopback_http_url(url: &reqwest::Url) -> bool {
    let Some(host) = url.host() else {
        return false;
    };
    for sample in ["http://localhost/", "http://127.0.0.1/", "http://[::1]/"] {
        let Ok(sample) = reqwest::Url::parse(sample) else {
            continue;
        };
        if sample.host().is_some_and(|h| h == host) {
            return true;
        }
    }
    false
}

/// How the exporter queues, batches, and posts through [`Policy`].
#[derive(Clone, Copy, Debug)]
pub struct Tuning {
    /// Observations held before new ones are dropped.
    pub queue: usize,
    /// Most observations in one post.
    pub batch: usize,
    /// Longest an observation waits for its batch to fill when not flushed.
    pub flush_every: Duration,
    /// Longest one post may take.
    pub timeout: Duration,
    /// Sends per batch and when the shared [`Breaker`] opens.
    pub policy: Policy,
    /// Jitter seed for the breaker, so replicas do not retry in step.
    pub seed: u64,
}

impl Default for Tuning {
    fn default() -> Self {
        Self {
            queue: 256,
            batch: 64,
            flush_every: Duration::from_secs(1),
            timeout: Duration::from_secs(3),
            policy: Policy::default(),
            seed: breaker_seed(),
        }
    }
}

fn breaker_seed() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(1, |d| d.as_nanos() as u64)
}

/// Whether posts are reaching Langfuse. Reported once per change, so a
/// caller can tell an operator without repeating itself every batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Health {
    /// A post failed after the last one succeeded (or the first post failed).
    Failing,
    /// A post succeeded after posts had been failing.
    Recovered,
}

enum QueueMsg {
    Observe(Box<Observation>),
    Flush(SyncSender<()>),
}

/// A [`TraceSink`] that posts to Langfuse from its own thread.
///
/// Dropping the last handle closes the queue. The worker then posts what it
/// holds and exits. To drain on demand without dropping, call
/// [`TraceSink::flush`].
pub struct LangfuseSink {
    tx: SyncSender<QueueMsg>,
}

impl LangfuseSink {
    /// Start the worker. Fails only if the thread or the HTTP client cannot
    /// be built; Langfuse itself is not contacted until there is something
    /// to send. `on_change` is invoked once each time export health flips
    /// between succeeding and failing posts. It runs on the exporter's worker
    /// thread, so it must be quick and must not block.
    pub fn start(
        settings: Settings,
        tuning: Tuning,
        on_change: impl Fn(Health) + Send + 'static,
    ) -> Result<Self, String> {
        validate_base(&settings.host)
            .map_err(|_| "LANGFUSE_HOST is not a valid Langfuse base URL".to_string())?;
        let (tx, rx) = mpsc::sync_channel(tuning.queue);
        let (ready_tx, ready_rx) = mpsc::sync_channel(1);
        std::thread::Builder::new()
            .name("langfuse".to_string())
            .spawn(move || {
                let client = match reqwest::blocking::Client::builder()
                    .timeout(tuning.timeout)
                    .redirect(reqwest::redirect::Policy::none())
                    .build()
                {
                    Ok(client) => {
                        let _ = ready_tx.send(Ok(()));
                        client
                    }
                    Err(e) => {
                        let _ = ready_tx.send(Err(e.to_string()));
                        return;
                    }
                };
                work(&client, &settings, tuning, &rx, on_change);
            })
            .map_err(|e| format!("the Langfuse worker would not start: {e}"))?;
        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Self { tx }),
            Ok(Err(e)) => Err(format!("the Langfuse HTTP client would not build: {e}")),
            Err(_) => Err("the Langfuse worker stopped before it was ready".to_string()),
        }
    }
}

impl TraceSink for LangfuseSink {
    fn record(&self, observation: Observation) {
        match self.tx.try_send(QueueMsg::Observe(Box::new(observation))) {
            Ok(()) => {}
            Err(TrySendError::Full(QueueMsg::Observe(o))) => {
                tracing::warn!(session = %o.session_id(), "langfuse queue full; observation dropped");
            }
            Err(TrySendError::Full(QueueMsg::Flush(_))) => {
                tracing::warn!("langfuse queue full; flush dropped");
            }
            Err(TrySendError::Disconnected(QueueMsg::Observe(o))) => {
                tracing::warn!(session = %o.session_id(), "langfuse worker stopped; observation dropped");
            }
            Err(TrySendError::Disconnected(QueueMsg::Flush(_))) => {}
        }
    }

    fn flush(&self, within: Duration) -> bool {
        let deadline = Instant::now() + within;
        let (ack, rx) = mpsc::sync_channel(1);
        let mut flush = QueueMsg::Flush(ack);
        loop {
            match self.tx.try_send(flush) {
                Ok(()) => break,
                Err(TrySendError::Disconnected(_)) => return false,
                Err(TrySendError::Full(msg)) => {
                    flush = msg;
                    if Instant::now() >= deadline {
                        return false;
                    }
                    std::thread::sleep(Duration::from_millis(5));
                }
            }
        }
        let left = deadline.saturating_duration_since(Instant::now());
        rx.recv_timeout(left).is_ok()
    }
}

struct Worker<'a> {
    client: &'a reqwest::blocking::Client,
    endpoint: &'a str,
    settings: &'a Settings,
    breaker: Breaker,
    failing: bool,
    on_change: &'a dyn Fn(Health),
}

impl Worker<'_> {
    fn deliver(&mut self, pending: &mut Vec<Observation>) {
        if pending.is_empty() {
            return;
        }
        let batch = std::mem::take(pending);
        let policy = self.breaker.policy();
        let mut attempt = 1_u32;

        loop {
            if let Admit::Refuse { .. } = self.breaker.admit(Instant::now()) {
                report_failing(&mut self.failing, self.on_change);
                return;
            }

            let send = post_once(self.client, self.endpoint, self.settings, &batch);
            let now = Instant::now();

            match send {
                SendOutcome::Accepted2xx => {
                    self.breaker.record(now, Ok(()));
                    if self.failing {
                        self.failing = false;
                        (self.on_change)(Health::Recovered);
                    }
                    return;
                }
                SendOutcome::AcceptedWithErrors => {
                    self.breaker.record(now, Ok(()));
                    report_failing(&mut self.failing, self.on_change);
                    return;
                }
                SendOutcome::ClientError { status } => {
                    self.breaker.record(now, Ok(()));
                    tracing::warn!(
                        session = %batch.first().map(Observation::session_id).unwrap_or_default(),
                        status,
                        "langfuse ingestion failed; batch dropped"
                    );
                    report_failing(&mut self.failing, self.on_change);
                    return;
                }
                SendOutcome::ServerError { status } => {
                    let why = format!("HTTP {status}");
                    self.breaker.record(now, Err(&why));
                    if attempt >= policy.attempts {
                        report_failing(&mut self.failing, self.on_change);
                        return;
                    }
                    std::thread::sleep(self.breaker.backoff(attempt));
                    attempt += 1;
                }
                SendOutcome::Transport { detail } => {
                    self.breaker.record(now, Err(&detail));
                    if attempt >= policy.attempts {
                        report_failing(&mut self.failing, self.on_change);
                        return;
                    }
                    std::thread::sleep(self.breaker.backoff(attempt));
                    attempt += 1;
                }
                SendOutcome::RateLimited { retry_after } => {
                    self.breaker.record(now, Ok(()));
                    if attempt >= policy.attempts {
                        tracing::warn!(
                            session = %batch.first().map(Observation::session_id).unwrap_or_default(),
                            "langfuse rate limited; batch dropped"
                        );
                        report_failing(&mut self.failing, self.on_change);
                        return;
                    }
                    let wait = retry_after
                        .unwrap_or_else(|| self.breaker.backoff(attempt))
                        .min(policy.probe_cap);
                    std::thread::sleep(wait);
                    attempt += 1;
                }
            }
        }
    }
}

fn work(
    client: &reqwest::blocking::Client,
    settings: &Settings,
    tuning: Tuning,
    rx: &Receiver<QueueMsg>,
    on_change: impl Fn(Health),
) {
    let endpoint = ingestion_endpoint(&settings.host);
    let mut pending = Vec::new();
    let mut batch_deadline: Option<Instant> = None;
    let on_change: &dyn Fn(Health) = &on_change;
    let mut worker = Worker {
        client,
        endpoint: &endpoint,
        settings,
        breaker: Breaker::new("Langfuse", tuning.policy, tuning.seed),
        failing: false,
        on_change,
    };

    loop {
        let msg = if pending.is_empty() {
            match rx.recv() {
                Ok(m) => m,
                Err(_) => break,
            }
        } else {
            let deadline = batch_deadline.unwrap_or_else(Instant::now);
            let left = deadline.saturating_duration_since(Instant::now());
            match rx.recv_timeout(left) {
                Ok(m) => m,
                Err(RecvTimeoutError::Timeout) => {
                    worker.deliver(&mut pending);
                    batch_deadline = None;
                    continue;
                }
                Err(RecvTimeoutError::Disconnected) => {
                    worker.deliver(&mut pending);
                    return;
                }
            }
        };

        match msg {
            QueueMsg::Observe(o) => {
                if pending.is_empty() {
                    batch_deadline = Some(Instant::now() + tuning.flush_every);
                }
                pending.push(*o);
                if pending.len() >= tuning.batch {
                    worker.deliver(&mut pending);
                    batch_deadline = None;
                }
            }
            QueueMsg::Flush(ack) => {
                worker.deliver(&mut pending);
                batch_deadline = None;
                let _ = ack.send(());
            }
        }
    }

    worker.deliver(&mut pending);
}

fn report_failing(failing: &mut bool, on_change: &dyn Fn(Health)) {
    if !*failing {
        *failing = true;
        on_change(Health::Failing);
    }
}

enum SendOutcome {
    Accepted2xx,
    AcceptedWithErrors,
    ClientError { status: u16 },
    RateLimited { retry_after: Option<Duration> },
    ServerError { status: u16 },
    Transport { detail: String },
}

fn post_once(
    client: &reqwest::blocking::Client,
    endpoint: &str,
    settings: &Settings,
    observations: &[Observation],
) -> SendOutcome {
    let session = observations
        .first()
        .map(Observation::session_id)
        .unwrap_or_default();
    let body = batch(observations, unix_ms(), || uuid::Uuid::new_v4().to_string());
    let sent = client
        .post(endpoint)
        .basic_auth(&settings.public_key, Some(&settings.secret_key))
        .json(&body)
        .send();
    match sent {
        Ok(response) if response.status().is_success() => {
            let status = response.status().as_u16();
            let rejected = response
                .json::<serde_json::Value>()
                .ok()
                .and_then(|v| {
                    v.get("errors")
                        .and_then(serde_json::Value::as_array)
                        .map(Vec::len)
                })
                .unwrap_or(0);
            if rejected > 0 {
                tracing::warn!(session = %session, status, rejected, "langfuse rejected part of a batch");
                return SendOutcome::AcceptedWithErrors;
            }
            SendOutcome::Accepted2xx
        }
        Ok(response) => {
            let status = response.status().as_u16();
            if status == 429 {
                let retry_after = response
                    .headers()
                    .get(reqwest::header::RETRY_AFTER)
                    .and_then(|v| v.to_str().ok())
                    .and_then(|s| s.parse::<u64>().ok())
                    .map(Duration::from_secs);
                tracing::warn!(session = %session, status, ?retry_after, "langfuse rate limited");
                return SendOutcome::RateLimited { retry_after };
            }
            if status >= 500 {
                tracing::warn!(session = %session, status, "langfuse ingestion failed; will retry");
                return SendOutcome::ServerError { status };
            }
            SendOutcome::ClientError { status }
        }
        Err(e) => {
            tracing::warn!(
                session = %session,
                status = ?e.status(),
                timeout = e.is_timeout(),
                "langfuse unreachable; will retry"
            );
            SendOutcome::Transport {
                detail: e.to_string(),
            }
        }
    }
}

fn unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    fn env<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
        move |name| {
            pairs
                .iter()
                .find(|(k, _)| *k == name)
                .map(|(_, v)| (*v).to_string())
        }
    }

    fn on(host: &str, content: bool) -> FromEnv {
        FromEnv::On(Settings {
            host: host.to_string(),
            public_key: "pk-lf-test".to_string(),
            secret_key: "sk-lf-test".to_string(),
            content,
        })
    }

    const KEYS: [(&str, &str); 2] = [
        ("LANGFUSE_PUBLIC_KEY", "pk-lf-test"),
        ("LANGFUSE_SECRET_KEY", "sk-lf-test"),
    ];

    #[test]
    fn nothing_set_is_off() {
        assert_eq!(settings(env(&[])), FromEnv::Off);
    }

    #[test]
    fn empty_values_count_as_unset() {
        assert_eq!(
            settings(env(&[
                ("LANGFUSE_HOST", ""),
                ("LANGFUSE_PUBLIC_KEY", " "),
                ("LANGFUSE_SECRET_KEY", ""),
            ])),
            FromEnv::Off
        );
    }

    #[test]
    fn one_key_names_the_other() {
        assert_eq!(
            settings(env(&[KEYS[0]])),
            FromEnv::Missing("LANGFUSE_SECRET_KEY")
        );
        assert_eq!(
            settings(env(&[KEYS[1]])),
            FromEnv::Missing("LANGFUSE_PUBLIC_KEY")
        );
        assert_eq!(
            settings(env(&[("LANGFUSE_HOST", "https://example.test")])),
            FromEnv::Missing("LANGFUSE_PUBLIC_KEY")
        );
    }

    #[test]
    fn both_keys_use_the_preprod_host_by_default() {
        assert_eq!(settings(env(&KEYS)), on(DEFAULT_HOST, false));
    }

    #[test]
    fn a_host_is_used_without_its_trailing_slash() {
        let mut pairs = KEYS.to_vec();
        pairs.push(("LANGFUSE_HOST", "https://langfuse.example.com/"));
        assert_eq!(
            settings(env(&pairs)),
            on("https://langfuse.example.com", false)
        );
    }

    #[test]
    fn only_one_turns_content_on() {
        for (value, content) in [("1", true), ("true", false), ("yes", false), ("0", false)] {
            let mut pairs = KEYS.to_vec();
            pairs.push(("GOLEM_LANGFUSE_CONTENT", value));
            assert_eq!(settings(env(&pairs)), on(DEFAULT_HOST, content), "{value}");
        }
    }

    #[test]
    fn settings_never_print_the_secret() {
        let FromEnv::On(chosen) = settings(env(&KEYS)) else {
            panic!("expected settings");
        };
        let printed = format!("{chosen:?}");
        assert!(!printed.contains("sk-lf-test"), "{printed}");
        assert!(printed.contains("pk-lf-test"), "{printed}");
    }

    #[test]
    fn https_remote_host_is_accepted() {
        let mut pairs = KEYS.to_vec();
        pairs.push(("LANGFUSE_HOST", "https://langfuse.example.com"));
        assert_eq!(
            settings(env(&pairs)),
            on("https://langfuse.example.com", false)
        );
    }

    #[test]
    fn http_loopback_hosts_are_accepted() {
        for host in [
            "http://127.0.0.1:3000",
            "http://localhost",
            "http://[::1]:3000",
        ] {
            let mut pairs = KEYS.to_vec();
            pairs.push(("LANGFUSE_HOST", host));
            assert_eq!(settings(env(&pairs)), on(host, false), "{host}");
        }
    }

    #[test]
    fn insecure_http_remote_host_is_rejected() {
        let mut pairs = KEYS.to_vec();
        pairs.push(("LANGFUSE_HOST", "http://langfuse.example.com"));
        assert_eq!(
            settings(env(&pairs)),
            FromEnv::Insecure("http://langfuse.example.com".to_string())
        );
    }

    #[test]
    fn host_without_scheme_is_rejected() {
        let mut pairs = KEYS.to_vec();
        pairs.push(("LANGFUSE_HOST", "langfuse.example.com"));
        assert_eq!(
            settings(env(&pairs)),
            FromEnv::Insecure("langfuse.example.com".to_string())
        );
    }

    #[test]
    fn http_localhost_subdomain_is_rejected() {
        let mut pairs = KEYS.to_vec();
        pairs.push(("LANGFUSE_HOST", "http://localhost.evil.com"));
        assert_eq!(
            settings(env(&pairs)),
            FromEnv::Insecure("http://localhost.evil.com".to_string())
        );
    }

    fn assert_insecure(host: &str) {
        let mut pairs = KEYS.to_vec();
        pairs.push(("LANGFUSE_HOST", host));
        let stored = host.trim_end_matches('/').to_string();
        assert_eq!(settings(env(&pairs)), FromEnv::Insecure(stored), "{host}");
    }

    #[test]
    fn url_parser_bypass_hosts_are_rejected() {
        for host in [
            "http://evil.com?@localhost",
            "http://evil.com#@localhost",
            "http://evil.com\\@localhost",
            "http://127.0.0.1.evil.com",
            "http://localhost@evil.com",
            "http://evil.com@localhost",
        ] {
            assert_insecure(host);
        }
    }

    #[test]
    fn malformed_https_bases_are_rejected() {
        for host in [
            "https://",
            "https:/",
            "https:",
            "https:///x",
            "https://user:pw@langfuse.example.com",
            "https://langfuse.example.com/?tag=x",
            "https://langfuse.example.com?tag=x",
            "https://langfuse.example.com/#frag",
            "https://langfuse.example.com#frag",
        ] {
            assert_insecure(host);
        }
    }

    #[test]
    fn https_hosts_with_odd_casing_and_path_are_accepted() {
        for host in [
            "HTTPS://Langfuse.Example.com",
            "https://langfuse.example.com/prefix",
        ] {
            let mut pairs = KEYS.to_vec();
            pairs.push(("LANGFUSE_HOST", host));
            assert_eq!(settings(env(&pairs)), on(host, false), "{host}");
        }
    }

    #[test]
    fn start_rejects_an_insecure_base() {
        let settings = Settings {
            host: "http://example.com".to_string(),
            public_key: "pk-lf-test".to_string(),
            secret_key: "sk-lf-test".to_string(),
            content: false,
        };
        assert!(LangfuseSink::start(settings, Tuning::default(), |_| {}).is_err());
    }
}
