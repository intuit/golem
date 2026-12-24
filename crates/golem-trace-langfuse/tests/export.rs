//! The exporter against a local HTTP server standing in for Langfuse.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::Arc;
use std::time::{Duration, Instant};

use base64::Engine as _;
use golem_core::breaker::Policy;
use golem_core::journal::MemoryJournal;
use golem_core::model::{ModelError, ModelEvent, ModelPort, Turn};
use golem_core::protocol::{ClientFrame, ServerFrame};
use golem_core::trace::{Kind, Observation, TraceSink, Tracing};
use golem_core::types::*;
use golem_trace_langfuse::{Health, LangfuseSink, Settings, Tuning};

struct Request {
    path: String,
    authorization: Option<String>,
    body: serde_json::Value,
}

struct Fake {
    addr: SocketAddr,
    requests: mpsc::Receiver<Request>,
    hits: Option<Arc<AtomicUsize>>,
}

#[derive(Clone)]
struct ResponseSpec {
    status: u16,
    retry_after: Option<u64>,
    body: Option<String>,
    location: Option<String>,
}

fn write_response(stream: &mut TcpStream, spec: &ResponseSpec) {
    let body = spec
        .body
        .clone()
        .unwrap_or_else(|| r#"{"successes":[],"errors":[]}"#.to_string());
    let retry = spec
        .retry_after
        .map(|s| format!("retry-after: {s}\r\n"))
        .unwrap_or_default();
    let location = spec
        .location
        .as_ref()
        .map(|url| format!("location: {url}\r\n"))
        .unwrap_or_default();
    let _ = write!(
        stream,
        "HTTP/1.1 {} OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n{retry}{location}\r\n{body}",
        spec.status,
        body.len()
    );
}

fn spawn_fake(responses: Vec<ResponseSpec>, hang: bool) -> Fake {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let (tx, requests) = mpsc::channel();
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_thread = hits.clone();
    std::thread::spawn(move || {
        let mut i = 0usize;
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { return };
            hits_thread.fetch_add(1, Ordering::SeqCst);
            let Some(request) = read(&mut stream) else {
                continue;
            };
            if hang {
                continue;
            }
            let spec = responses
                .get(i)
                .cloned()
                .or_else(|| responses.last().cloned())
                .unwrap_or(ResponseSpec {
                    status: 200,
                    retry_after: None,
                    body: None,
                    location: None,
                });
            if i < responses.len() {
                i += 1;
            }
            write_response(&mut stream, &spec);
            if tx.send(request).is_err() {
                return;
            }
        }
    });
    Fake {
        addr,
        requests,
        hits: Some(hits),
    }
}

/// Answers with each status in order, then repeats the last one.
fn fake_sequence(statuses: &[u16]) -> Fake {
    spawn_fake(
        statuses
            .iter()
            .map(|&status| ResponseSpec {
                status,
                retry_after: None,
                body: None,
                location: None,
            })
            .collect(),
        false,
    )
}

/// Answers every request with `status`, one connection at a time.
fn fake(status: u16) -> Fake {
    spawn_fake(
        vec![ResponseSpec {
            status,
            retry_after: None,
            body: None,
            location: None,
        }],
        false,
    )
}

/// Holds the first response until `release` receives a message.
fn fake_gate_first() -> (Fake, mpsc::Sender<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let (tx, requests) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_thread = hits.clone();
    std::thread::spawn(move || {
        let mut gated = true;
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { return };
            hits_thread.fetch_add(1, Ordering::SeqCst);
            let Some(request) = read(&mut stream) else {
                continue;
            };
            if gated {
                let _ = release_rx.recv();
                gated = false;
            }
            write_response(
                &mut stream,
                &ResponseSpec {
                    status: 200,
                    retry_after: None,
                    body: None,
                    location: None,
                },
            );
            if tx.send(request).is_err() {
                return;
            }
        }
    });
    (
        Fake {
            addr,
            requests,
            hits: Some(hits),
        },
        release_tx,
    )
}

/// Accepts a connection, reads the request, then waits before responding.
fn fake_slow(delay: Duration) -> Fake {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let (tx, requests) = mpsc::channel();
    let hits = Arc::new(AtomicUsize::new(0));
    let hits_thread = hits.clone();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { return };
            hits_thread.fetch_add(1, Ordering::SeqCst);
            let Some(request) = read(&mut stream) else {
                continue;
            };
            std::thread::sleep(delay);
            write_response(
                &mut stream,
                &ResponseSpec {
                    status: 200,
                    retry_after: None,
                    body: None,
                    location: None,
                },
            );
            if tx.send(request).is_err() {
                return;
            }
        }
    });
    Fake {
        addr,
        requests,
        hits: Some(hits),
    }
}

fn poll_until(deadline: Instant, mut check: impl FnMut() -> bool) -> bool {
    while Instant::now() < deadline {
        if check() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    check()
}

fn read(stream: &mut TcpStream) -> Option<Request> {
    let mut reader = BufReader::new(stream.try_clone().ok()?);
    let mut line = String::new();
    reader.read_line(&mut line).ok()?;
    let path = line.split_whitespace().nth(1)?.to_string();
    let mut length = 0;
    let mut authorization = None;
    loop {
        let mut header = String::new();
        reader.read_line(&mut header).ok()?;
        let header = header.trim_end();
        if header.is_empty() {
            break;
        }
        let (name, value) = header.split_once(':')?;
        match name.to_ascii_lowercase().as_str() {
            "content-length" => length = value.trim().parse().ok()?,
            "authorization" => authorization = Some(value.trim().to_string()),
            _ => {}
        }
    }
    let mut body = vec![0; length];
    reader.read_exact(&mut body).ok()?;
    Some(Request {
        path,
        authorization,
        body: serde_json::from_slice(&body).ok()?,
    })
}

fn settings(addr: SocketAddr) -> Settings {
    Settings {
        host: format!("http://{addr}"),
        public_key: "pk-lf-test".to_string(),
        secret_key: "sk-lf-test".to_string(),
        content: false,
    }
}

fn one_attempt() -> Policy {
    Policy {
        attempts: 1,
        backoff_base: Duration::from_millis(1),
        backoff_cap: Duration::from_millis(1),
        ..Policy::default()
    }
}

fn fast_retry() -> Policy {
    Policy {
        backoff_base: Duration::from_millis(1),
        backoff_cap: Duration::from_millis(1),
        ..Policy::default()
    }
}

fn quick() -> Tuning {
    Tuning {
        flush_every: Duration::from_millis(20),
        policy: one_attempt(),
        seed: 9,
        ..Tuning::default()
    }
}

fn one_at_a_time() -> Tuning {
    Tuning {
        batch: 1,
        flush_every: Duration::from_millis(20),
        policy: fast_retry(),
        seed: 9,
        ..Tuning::default()
    }
}

fn span() -> Observation {
    Observation {
        key: SessionKey::new(
            TenantId::from_raw(7),
            SubjectId::from_raw(9),
            SessionId::from_raw(42),
        ),
        run: Seq::from_raw(3),
        seq: Seq::from_raw(5),
        origin: None,
        started_unix_ms: 1_000,
        latency_ms: 250,
        kind: Kind::Span {
            capability: "search".to_string(),
            outcome: Outcome::Ok,
            search: None,
            loaded: Vec::new(),
        },
        input: None,
        output: None,
        redacted: false,
    }
}

#[test]
fn a_batch_is_posted_with_basic_auth_to_the_ingestion_endpoint() {
    let server = fake(207);
    let sink = LangfuseSink::start(settings(server.addr), quick(), |_| {}).unwrap();
    sink.record(span());

    let request = server
        .requests
        .recv_timeout(Duration::from_secs(5))
        .unwrap();
    assert_eq!(request.path, "/api/public/ingestion");
    let expected = base64::engine::general_purpose::STANDARD.encode("pk-lf-test:sk-lf-test");
    assert_eq!(request.authorization, Some(format!("Basic {expected}")));
    let events = request.body["batch"].as_array().unwrap();
    assert_eq!(events[0]["type"], "trace-create");
    assert_eq!(events[0]["body"]["id"], "7/9/42:3");
    assert_eq!(events[0]["body"]["sessionId"], "7/9/42");
    assert_eq!(events[1]["type"], "span-create");
    assert_eq!(events[1]["body"]["id"], "7/9/42:3:5:span");
    assert_ne!(
        events[0]["id"], events[1]["id"],
        "every event has its own id"
    );
}

#[test]
fn a_500_drops_the_batch_and_the_next_one_is_still_sent() {
    let server = fake(500);
    let sink = LangfuseSink::start(settings(server.addr), quick(), |_| {}).unwrap();
    sink.record(span());
    server
        .requests
        .recv_timeout(Duration::from_secs(5))
        .unwrap();
    sink.record(span());
    server
        .requests
        .recv_timeout(Duration::from_secs(5))
        .expect("the worker outlived a failed post");
}

#[test]
fn health_is_reported_once_per_change() {
    let server = fake(500);
    let (health_tx, health_rx) = mpsc::channel();
    let sink = LangfuseSink::start(settings(server.addr), quick(), move |h| {
        let _ = health_tx.send(h);
    })
    .unwrap();
    sink.record(span());
    server
        .requests
        .recv_timeout(Duration::from_secs(5))
        .unwrap();
    sink.record(span());
    server
        .requests
        .recv_timeout(Duration::from_secs(5))
        .unwrap();
    assert_eq!(
        health_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("health after first failure"),
        Health::Failing
    );
    std::thread::sleep(Duration::from_millis(100));
    assert!(health_rx.try_recv().is_err());
}

#[test]
fn recovery_is_reported_after_a_succeeding_post() {
    let server = fake_sequence(&[500, 200]);
    let (health_tx, health_rx) = mpsc::channel();
    let sink = LangfuseSink::start(settings(server.addr), quick(), move |h| {
        let _ = health_tx.send(h);
    })
    .unwrap();
    sink.record(span());
    server
        .requests
        .recv_timeout(Duration::from_secs(5))
        .unwrap();
    sink.record(span());
    server
        .requests
        .recv_timeout(Duration::from_secs(5))
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut seen = Vec::new();
    while seen.len() < 2 && Instant::now() < deadline {
        match health_rx.recv_timeout(Duration::from_millis(50)) {
            Ok(h) => seen.push(h),
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    assert_eq!(seen, vec![Health::Failing, Health::Recovered]);
}

#[test]
fn flush_posts_before_flush_every() {
    let server = fake(200);
    let tuning = Tuning {
        flush_every: Duration::from_secs(60),
        ..Tuning::default()
    };
    let sink = LangfuseSink::start(settings(server.addr), tuning, |_| {}).unwrap();
    sink.record(span());
    assert!(sink.flush(Duration::from_secs(5)));
    server
        .requests
        .recv_timeout(Duration::from_secs(5))
        .expect("flush posted the batch");
}

fn fake_redirect(location: String) -> Fake {
    spawn_fake(
        vec![ResponseSpec {
            status: 307,
            retry_after: None,
            body: None,
            location: Some(location),
        }],
        false,
    )
}

#[test]
fn redirects_are_not_followed() {
    let decoy = fake(200);
    let decoy_url = format!("http://{}/api/public/ingestion", decoy.addr);
    let server = fake_redirect(decoy_url);
    let (health_tx, health_rx) = mpsc::channel();
    let sink = LangfuseSink::start(settings(server.addr), one_at_a_time(), move |h| {
        let _ = health_tx.send(h);
    })
    .unwrap();
    sink.record(span());
    server
        .requests
        .recv_timeout(Duration::from_secs(5))
        .expect("redirect response");
    std::thread::sleep(Duration::from_millis(300));
    assert_eq!(server.hits.as_ref().unwrap().load(Ordering::SeqCst), 1);
    assert_eq!(decoy.hits.as_ref().unwrap().load(Ordering::SeqCst), 0);
    assert_eq!(
        health_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("failing after redirect"),
        Health::Failing
    );
    assert!(health_rx.try_recv().is_err());
}

#[test]
fn partial_rejection_reports_failing_without_retry() {
    let server = spawn_fake(
        vec![
            ResponseSpec {
                status: 207,
                retry_after: None,
                body: Some(r#"{"successes":[],"errors":[{"message":"bad"}]}"#.to_string()),
                location: None,
            },
            ResponseSpec {
                status: 200,
                retry_after: None,
                body: None,
                location: None,
            },
        ],
        false,
    );
    let (health_tx, health_rx) = mpsc::channel();
    let sink = LangfuseSink::start(settings(server.addr), one_at_a_time(), move |h| {
        let _ = health_tx.send(h);
    })
    .unwrap();
    sink.record(span());
    server
        .requests
        .recv_timeout(Duration::from_secs(5))
        .unwrap();
    assert_eq!(
        health_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("failing after partial rejection"),
        Health::Failing
    );
    std::thread::sleep(Duration::from_millis(300));
    assert_eq!(server.hits.as_ref().unwrap().load(Ordering::SeqCst), 1);
    sink.record(span());
    server
        .requests
        .recv_timeout(Duration::from_secs(5))
        .unwrap();
    assert_eq!(
        health_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("recovered after clean post"),
        Health::Recovered
    );
}

#[test]
fn flush_waits_for_room_when_the_queue_is_full() {
    let (server, release) = fake_gate_first();
    let tuning = Tuning {
        queue: 2,
        batch: 1,
        flush_every: Duration::from_secs(60),
        policy: one_attempt(),
        seed: 9,
        ..Tuning::default()
    };
    let sink = LangfuseSink::start(settings(server.addr), tuning, |_| {}).unwrap();
    sink.record(span());
    let hits = server.hits.as_ref().unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    assert!(
        poll_until(deadline, || hits.load(Ordering::SeqCst) == 1),
        "worker should have posted before the queue fills"
    );
    sink.record(span());
    sink.record(span());
    let sink = Arc::new(sink);
    let sink_for_flush = Arc::clone(&sink);
    let flush = std::thread::spawn(move || sink_for_flush.flush(Duration::from_secs(3)));
    release.send(()).expect("release the blocked response");
    assert!(flush.join().expect("flush thread"));
    let deadline = Instant::now() + Duration::from_secs(5);
    assert!(
        poll_until(deadline, || hits.load(Ordering::SeqCst) == 3),
        "every observation recorded before flush was posted"
    );
}

#[test]
fn flush_times_out_when_the_server_never_answers() {
    let server = fake_slow(Duration::from_secs(5));
    let tuning = Tuning {
        flush_every: Duration::from_secs(60),
        timeout: Duration::from_secs(10),
        policy: one_attempt(),
        seed: 9,
        ..Tuning::default()
    };
    let sink = LangfuseSink::start(settings(server.addr), tuning, |_| {}).unwrap();
    sink.record(span());
    let started = Instant::now();
    assert!(!sink.flush(Duration::from_millis(500)));
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "flush blocked {:?}",
        started.elapsed()
    );
}

#[test]
fn a_500_then_200_delivers_one_batch_via_retry() {
    let server = fake_sequence(&[500, 200]);
    let sink = LangfuseSink::start(settings(server.addr), one_at_a_time(), |_| {}).unwrap();
    sink.record(span());
    let request = server
        .requests
        .recv_timeout(Duration::from_secs(5))
        .expect("first attempt");
    assert_eq!(request.path, "/api/public/ingestion");
    let deadline = Instant::now() + Duration::from_secs(5);
    assert!(
        poll_until(deadline, || server
            .hits
            .as_ref()
            .unwrap()
            .load(Ordering::SeqCst)
            == 2),
        "retry posted once more after 500"
    );
}

#[test]
fn a_400_is_posted_once_with_no_retry() {
    let server = fake(400);
    let sink = LangfuseSink::start(settings(server.addr), one_at_a_time(), |_| {}).unwrap();
    sink.record(span());
    server
        .requests
        .recv_timeout(Duration::from_secs(5))
        .unwrap();
    std::thread::sleep(Duration::from_millis(300));
    assert_eq!(server.hits.as_ref().unwrap().load(Ordering::SeqCst), 1);
}

#[test]
fn the_breaker_stops_posts_until_backoff_then_trials_once() {
    let server = fake(500);
    let tuning = Tuning {
        batch: 1,
        flush_every: Duration::from_millis(5),
        policy: Policy {
            open_after: 3,
            probe_base: Duration::from_millis(200),
            probe_cap: Duration::from_millis(200),
            attempts: 1,
            backoff_base: Duration::from_millis(1),
            backoff_cap: Duration::from_millis(1),
            ..Policy::default()
        },
        seed: 42,
        ..Tuning::default()
    };
    let sink = LangfuseSink::start(settings(server.addr), tuning, |_| {}).unwrap();
    for _ in 0..3 {
        sink.record(span());
        server
            .requests
            .recv_timeout(Duration::from_secs(5))
            .expect("failed post attempt");
    }
    let hits = server.hits.as_ref().unwrap();
    assert_eq!(
        hits.load(Ordering::SeqCst),
        3,
        "trip opens after three failures"
    );
    sink.record(span());
    assert!(
        server
            .requests
            .recv_timeout(Duration::from_millis(50))
            .is_err(),
        "open breaker drops without a request"
    );
    let deadline = Instant::now() + Duration::from_millis(200);
    while Instant::now() < deadline {
        assert_eq!(hits.load(Ordering::SeqCst), 3);
        std::thread::sleep(Duration::from_millis(5));
    }
    sink.record(span());
    let deadline = Instant::now() + Duration::from_secs(2);
    assert!(
        poll_until(deadline, || hits.load(Ordering::SeqCst) == 4),
        "one trial after backoff"
    );
    assert_eq!(hits.load(Ordering::SeqCst), 4);
}

#[test]
fn a_429_with_retry_after_waits_then_retries_without_opening_the_breaker() {
    let server = spawn_fake(
        vec![
            ResponseSpec {
                status: 429,
                retry_after: Some(1),
                body: None,
                location: None,
            },
            ResponseSpec {
                status: 200,
                retry_after: None,
                body: None,
                location: None,
            },
        ],
        false,
    );
    let tuning = Tuning {
        batch: 1,
        flush_every: Duration::from_millis(5),
        policy: fast_retry(),
        seed: 9,
        ..Tuning::default()
    };
    let sink = LangfuseSink::start(settings(server.addr), tuning, |_| {}).unwrap();
    sink.record(span());
    server
        .requests
        .recv_timeout(Duration::from_secs(5))
        .expect("rate limit response");
    let hits = server.hits.as_ref().unwrap();
    assert_eq!(hits.load(Ordering::SeqCst), 1);
    let quiet_until = Instant::now() + Duration::from_millis(900);
    while Instant::now() < quiet_until {
        assert_eq!(hits.load(Ordering::SeqCst), 1);
        std::thread::sleep(Duration::from_millis(25));
    }
    let deadline = Instant::now() + Duration::from_secs(3);
    assert!(
        poll_until(deadline, || hits.load(Ordering::SeqCst) == 2),
        "retry after Retry-After on the same batch"
    );
}

#[test]
fn recording_never_waits_on_a_langfuse_that_does_not_answer() {
    // Bound and never accepted from: every post waits for its timeout.
    let silent = TcpListener::bind("127.0.0.1:0").unwrap();
    let tuning = Tuning {
        queue: 2,
        batch: 1,
        flush_every: Duration::from_millis(1),
        timeout: Duration::from_secs(3),
        ..Tuning::default()
    };
    let sink = LangfuseSink::start(settings(silent.local_addr().unwrap()), tuning, |_| {}).unwrap();
    let started = Instant::now();
    for _ in 0..100 {
        sink.record(span());
    }
    assert!(
        started.elapsed() < Duration::from_millis(500),
        "record waited {:?}",
        started.elapsed()
    );
}

struct Says;

impl ModelPort for Says {
    fn complete(&self, _turns: &[Turn]) -> Result<Vec<ModelEvent>, ModelError> {
        Ok(vec![
            ModelEvent::Text {
                text: "hello back".to_string(),
            },
            ModelEvent::End,
        ])
    }
}

#[tokio::test]
async fn a_turn_completes_while_langfuse_returns_500() {
    let server = fake(500);
    let sink = LangfuseSink::start(settings(server.addr), quick(), |_| {}).unwrap();
    let key = SessionKey::new(
        TenantId::from_raw(1),
        SubjectId::from_raw(2),
        SessionId::from_raw(3),
    );
    let config = golem_session::Config {
        model: Says,
        journal: MemoryJournal::new(),
        key,
        scope: TrustedScope::resolve(key.tenant, key.subject, key.session, Vec::new(), 0),
        prompt: "be brief".to_string(),
        prompt_config: Default::default(),
        resolutions: None,
        tools: golem_session::tools::Tools::new(),
        sandbox: None,
        model_budget: 8,
        cap_budget: 8,
        child_allowance: BudgetAllowance::new(0, 0),
        max_delegations: 0,
        queue_deadline: golem_session::QUEUE_DEADLINE,
        replay_turns: 0,
        disclose: golem_core::protocol::Disclosure::default(),
        memory: golem_session::Memory::default(),
        retool: None,
        trace: Tracing::to(Arc::new(sink), true),
    };
    let (handle, mut out) = golem_session::spawn(config).unwrap();
    handle
        .frame(ClientFrame::Message {
            text: "hello".to_string(),
            interrupt: false,
            client_msg_id: ClientMsgId::from_raw(1),
            attachments: vec![],
        })
        .await
        .unwrap();

    let disposition = loop {
        let envelope = tokio::time::timeout(Duration::from_secs(5), out.recv())
            .await
            .expect("a frame within five seconds")
            .expect("the session is open");
        if let ServerFrame::Terminal { disposition, .. } = envelope.frame {
            break disposition;
        }
    };
    assert_eq!(disposition, Terminal::Achieved);
    let request =
        tokio::task::spawn_blocking(move || server.requests.recv_timeout(Duration::from_secs(5)))
            .await
            .unwrap();
    assert!(request.is_ok(), "the failing Langfuse was actually called");
}
