//! The socket, end to end, over a real server and a real client.
//!
//! Everything here is a property a unit test cannot reach: a dropped TCP
//! connection, a client that stops reading, an upgrade refused before the
//! handshake. The session behind the socket is a real `golem-session` actor
//! with a slow tool, because the interesting cases are all about work that
//! outlives a connection.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use golem_core::identity::{Principal, PrincipalKind, StaticIdentity};
use golem_core::journal::{DecodedEvent, JournalPort, MemoryJournal};
use golem_core::model::{ModelError, ModelEvent, ModelPort, Turn};
use golem_core::protocol::{
    ClientFrame, Envelope, ForkRefusal, ForkRefusalCode, ForkRequest, ForkResponse, ServerFrame,
};
use golem_core::types::EventBody;
use golem_core::types::*;
use golem_session::tools::Tools;
use golem_session::Config as SessionConfig;
use golem_transport_ws::admit::Stats;
use golem_transport_ws::registry::Registry;
use golem_transport_ws::{Config, Deps};
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::Message;

/// A model whose answer changes between calls.
///
/// One that always asked for a tool would never end a turn: a result that
/// empties the foreground set opens a new run, so a fixed script loops.
struct Turns {
    turns: Mutex<std::collections::VecDeque<Vec<ModelEvent>>>,
}

impl Turns {
    fn photo_then_text() -> Self {
        Self {
            turns: Mutex::new(
                vec![
                    vec![
                        ModelEvent::ToolUse {
                            capability: photo(),
                            args: serde_json::json!({}),
                            block: 0,
                        },
                        ModelEvent::End,
                    ],
                    vec![
                        ModelEvent::Text {
                            text: "got the photo".to_string(),
                        },
                        ModelEvent::End,
                    ],
                ]
                .into(),
            ),
        }
    }

    fn tool_then_text() -> Self {
        Self {
            turns: Mutex::new(
                vec![
                    vec![
                        ModelEvent::ToolUse {
                            capability: CapabilityId::Search,
                            args: serde_json::json!({}),
                            block: 0,
                        },
                        ModelEvent::End,
                    ],
                    vec![
                        ModelEvent::Text {
                            text: "here is the answer".to_string(),
                        },
                        ModelEvent::End,
                    ],
                ]
                .into(),
            ),
        }
    }
}

impl ModelPort for Turns {
    fn complete(&self, _turns: &[Turn]) -> Result<Vec<ModelEvent>, ModelError> {
        let next = self.turns.lock().expect("lock").pop_front();
        Ok(next.unwrap_or_else(|| {
            vec![
                ModelEvent::Text {
                    text: "nothing further".to_string(),
                },
                ModelEvent::End,
            ]
        }))
    }
}

fn principal() -> Principal {
    Principal {
        kind: PrincipalKind::User,
        tenant: TenantId::from_raw(1),
        subject: SubjectId::from_raw(2),
    }
}

fn photo() -> CapabilityId {
    CapabilityId::new("take_photo").expect("capability name")
}

/// One session's config over the replica's journal.
fn session(
    key: SessionKey,
    journal: MemoryJournal,
    model: Turns,
    tools: Tools,
) -> SessionConfig<Turns, MemoryJournal> {
    SessionConfig {
        prompt_config: Default::default(),
        resolutions: None,
        model,
        journal,
        key,
        scope: TrustedScope::resolve(key.tenant, key.subject, key.session, Vec::new(), 0),
        prompt: "be brief".to_string(),
        tools,
        sandbox: None,
        model_budget: 64,
        cap_budget: 64,
        child_allowance: BudgetAllowance::new(0, 0),
        max_delegations: 0,
        queue_deadline: golem_session::QUEUE_DEADLINE,
        replay_turns: golem_session::REPLAY_TURNS,
        // What a deployment sets: a connection is one subject's, and the
        // narrow `Operational` default would withhold their own messages
        // from them.
        disclose: golem_core::protocol::Disclosure {
            content: golem_core::types::Class::CustomerContent,
            detail: golem_core::protocol::Detail::default(),
        },
        memory: golem_session::Memory::default(),
        retool: None,
        trace: Default::default(),
    }
}

/// A search that takes `tool_delay` to answer, over `journal`.
fn sessions(
    journal: MemoryJournal,
    tool_delay: Duration,
) -> golem_transport_ws::Sessions<Turns, MemoryJournal> {
    Arc::new(move |key: SessionKey| {
        let mut tools = Tools::new();
        tools
            .add_text("search", move |_| async move {
                tokio::time::sleep(tool_delay).await;
                "found it".to_string()
            })
            .expect("register");
        session(key, journal.clone(), Turns::tool_then_text(), tools)
    })
}

/// A model that asks for a photo, which only a phone can take.
fn device_sessions() -> golem_transport_ws::Sessions<Turns, MemoryJournal> {
    let journal = MemoryJournal::new();
    Arc::new(move |key: SessionKey| {
        let mut tools = Tools::new();
        tools
            .add_device(
                golem_core::capabilities::DeclBuilder::new(photo()),
                Device {
                    route: DeviceRoute::Pinned,
                    timeout_ms: None,
                },
            )
            .expect("register");
        session(key, journal.clone(), Turns::photo_then_text(), tools)
    })
}

fn key_of(session: u128) -> SessionKey {
    SessionKey::new(
        principal().tenant,
        principal().subject,
        SessionId::from_raw(session),
    )
}

struct Server {
    addr: std::net::SocketAddr,
    registry: Arc<Registry>,
    /// The replica's one journal, so a test can read what a fork wrote.
    journal: MemoryJournal,
}

impl Server {
    /// Bind port zero and serve, so several servers can run in one process.
    async fn start(config: Config, tool_delay: Duration) -> Self {
        let journal = MemoryJournal::new();
        Self::serve(config, sessions(journal.clone(), tool_delay), journal).await
    }

    async fn start_with(
        config: Config,
        sessions: golem_transport_ws::Sessions<Turns, MemoryJournal>,
    ) -> Self {
        Self::serve(config, sessions, MemoryJournal::new()).await
    }

    async fn serve(
        config: Config,
        sessions: golem_transport_ws::Sessions<Turns, MemoryJournal>,
        journal: MemoryJournal,
    ) -> Self {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind");
        let addr = listener.local_addr().expect("addr");
        let (router, registry) = golem_transport_ws::router(
            config,
            Deps {
                identity: StaticIdentity {
                    principal: principal(),
                },
                sessions,
            },
        );
        let router = router.merge(golem_transport_ws::fork::router(
            StaticIdentity {
                principal: principal(),
            },
            journal.clone(),
            Arc::clone(&registry),
        ));
        tokio::spawn(async move {
            let _ = axum::serve(listener, router).await;
        });
        Self {
            addr,
            registry,
            journal,
        }
    }

    /// Ask to fork `session` into `child`, and return the status and body.
    async fn fork(
        &self,
        session: u128,
        child: u128,
        at_seq: u64,
        authorization: Option<&str>,
    ) -> (u16, String) {
        let mut request = reqwest::Client::new()
            .post(format!("http://{}/v1/sessions/{session}/fork", self.addr))
            .json(&ForkRequest {
                child: SessionId::from_raw(child),
                at_seq: Seq::from_raw(at_seq),
            });
        if let Some(value) = authorization {
            request = request.header("authorization", value);
        }
        let response = request.send().await.expect("fork request");
        let status = response.status().as_u16();
        (status, response.text().await.expect("body"))
    }

    fn url(&self, session: u128, cursor: Option<u64>) -> String {
        match cursor {
            Some(c) => format!("ws://{}/v1/sessions/{session}/ws?cursor={c}", self.addr),
            None => format!("ws://{}/v1/sessions/{session}/ws", self.addr),
        }
    }

    async fn stats(&self) -> Stats {
        // Over HTTP rather than through the registry, because the route is
        // what a bench will actually poll.
        let text = reqwest::get(format!("http://{}/debug/stats", self.addr))
            .await
            .expect("stats")
            .text()
            .await
            .expect("body");
        serde_json::from_str(&text).expect("stats json")
    }
}

type Socket =
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;

async fn connect(url: &str) -> Result<Socket, u16> {
    let mut request = url.into_client_request().expect("request");
    request.headers_mut().insert(
        "authorization",
        "Bearer t0ken".parse().expect("header value"),
    );
    let config = tokio_tungstenite::tungstenite::protocol::WebSocketConfig {
        max_frame_size: Some(golem_transport_ws::MAX_FRAME_BYTES),
        max_message_size: Some(golem_transport_ws::MAX_FRAME_BYTES),
        ..Default::default()
    };
    match tokio_tungstenite::connect_async_with_config(request, Some(config), false).await {
        Ok((socket, _)) => Ok(socket),
        Err(tokio_tungstenite::tungstenite::Error::Http(response)) => {
            Err(response.status().as_u16())
        }
        Err(e) => panic!("connect failed for a reason the test did not expect: {e}"),
    }
}

async fn send(socket: &mut Socket, frame: ClientFrame) {
    use futures::SinkExt;
    let text = serde_json::to_string(&frame).expect("encode");
    socket.send(Message::Text(text)).await.expect("send");
}

fn message(text: &str, id: u128) -> ClientFrame {
    ClientFrame::Message {
        text: text.to_string(),
        interrupt: false,
        client_msg_id: ClientMsgId::from_raw(id),
        attachments: vec![],
    }
}

/// Read envelopes until `stop` says so, or the socket ends, or five seconds
/// pass — whichever comes first.
async fn read_until(socket: &mut Socket, stop: impl Fn(&Envelope) -> bool) -> Vec<Envelope> {
    use futures::StreamExt;
    let mut seen = Vec::new();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    loop {
        let next = tokio::time::timeout_at(deadline, socket.next()).await;
        let Ok(Some(Ok(msg))) = next else { return seen };
        let Message::Text(text) = msg else { continue };
        let env: Envelope = serde_json::from_str(&text).expect("a frame");
        let done = stop(&env);
        seen.push(env);
        if done {
            return seen;
        }
    }
}

fn is_terminal(env: &Envelope) -> bool {
    matches!(env.frame, ServerFrame::Terminal { .. })
}

/// The bind path names a session; the credential grants it.
#[tokio::test]
async fn an_unauthenticated_upgrade_is_refused() {
    let server = Server::start(config(16), Duration::ZERO).await;
    let request = server.url(1, None).into_client_request().expect("request");
    let refused = tokio_tungstenite::connect_async(request).await;
    match refused {
        Err(tokio_tungstenite::tungstenite::Error::Http(response)) => {
            assert_eq!(response.status().as_u16(), 401);
        }
        Ok(_) => panic!("a connection with no credential must not be served"),
        Err(e) => panic!("expected 401, got {e}"),
    }
}

/// A message at the attachment caps — four 3.75 MiB images — reaches the
/// session and comes back on the stream. Base64 makes it about 20 MiB, one
/// frame, over tungstenite's 16 MiB default frame limit on both ends.
#[tokio::test]
async fn a_message_at_the_image_caps_makes_the_round_trip() {
    let server = Server::start(config(16), Duration::ZERO).await;
    let mut socket = connect(&server.url(1, None)).await.expect("connect");
    let mut png = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    png.resize(golem_session::MAX_IMAGE_BYTES, 0xAB);
    send(
        &mut socket,
        ClientFrame::Message {
            text: "four screenshots".into(),
            interrupt: false,
            client_msg_id: ClientMsgId::from_raw(1),
            attachments: (0..4)
                .map(|_| golem_core::protocol::Attachment {
                    bytes: png.clone(),
                    mime: "image/png".into(),
                })
                .collect(),
        },
    )
    .await;
    let seen = read_until(&mut socket, |env| {
        matches!(
            env.frame,
            ServerFrame::UserMessage { .. } | ServerFrame::Error { .. }
        )
    })
    .await;
    match seen.last().map(|e| &e.frame) {
        Some(ServerFrame::UserMessage { attachments, .. }) => {
            assert_eq!(attachments.len(), 4);
            assert!(attachments
                .iter()
                .all(|a| a.bytes == png && a.mime == "image/png"));
        }
        other => panic!("expected the message back with its images, got {other:?}"),
    }
}

/// The first thing a client is told is what the session is already doing.
///
/// A fresh session is owed the empty answer too: without it a client cannot
/// tell "nothing is running" from "nobody has said yet".
#[tokio::test]
async fn a_connection_is_told_the_waiting_set_before_anything_else() {
    let server = Server::start(config(16), Duration::ZERO).await;
    let mut socket = connect(&server.url(1, None)).await.expect("connect");
    let first = read_until(&mut socket, |_| true).await;
    match first.first().map(|e| &e.frame) {
        Some(ServerFrame::Waiting { calls }) => assert!(calls.is_empty()),
        other => panic!("expected an empty waiting set first, got {other:?}"),
    }
    assert_eq!(
        first[0].index, 0,
        "a frame this transport synthesized is not a stream position"
    );
}

/// A dropped socket must not cost frames or duplicate them. A gap loses a
/// tool result; a duplicate shows the user the same answer twice.
#[tokio::test]
async fn a_reconnect_resumes_with_no_gap_and_no_duplicate() {
    let server = Server::start(config(16), Duration::from_millis(400)).await;
    let mut first = connect(&server.url(1, None)).await.expect("connect");
    send(&mut first, message("find the docs", 1)).await;

    // Take a couple of real frames, then vanish mid-turn — the tool is still
    // running, so the rest of the turn happens while nobody is connected.
    let early = read_until(&mut first, |env| env.index >= 2).await;
    let cursor = early.iter().map(|e| e.index).max().expect("a frame");
    assert!(cursor >= 2, "expected real frames, got {early:?}");
    drop(first);

    let mut again = connect(&server.url(1, Some(cursor)))
        .await
        .expect("reconnect");
    let rest = read_until(&mut again, is_terminal).await;

    let mut indexes: Vec<u64> = early
        .iter()
        .chain(rest.iter())
        .map(|e| e.index)
        // The synthesized waiting frames are state, not positions.
        .filter(|i| *i != 0)
        .collect();
    let before = indexes.len();
    indexes.dedup();
    assert_eq!(before, indexes.len(), "no frame twice: {indexes:?}");
    let contiguous: Vec<u64> = (indexes[0]..=indexes[indexes.len() - 1]).collect();
    assert_eq!(indexes, contiguous, "no gap: {indexes:?}");
    assert!(
        rest.iter().any(is_terminal),
        "the turn finished while nobody was watching, and the reconnect saw it"
    );
}

/// One client that never reads must not be able to stop a session.
///
/// Proven by a second client still being served every turn. If the actor, the
/// fan-out, or the idle connection's task were ever blocked on a send, the
/// reading client would starve too.
///
/// It does not assert that the idle client is *disconnected*, because at this
/// scale it is not slow: the kernel accepts small frames into its receive
/// buffer whether or not the application ever reads them. The disconnect
/// decision is asserted where it is actually made, in `socket::tests`.
#[tokio::test]
async fn a_client_that_never_reads_does_not_stop_the_session() {
    let server = Server::start(
        Config {
            send_queue: 8,
            ..config(16)
        },
        Duration::ZERO,
    )
    .await;
    let silent = connect(&server.url(1, None)).await.expect("connect");
    let mut watching = connect(&server.url(1, None)).await.expect("connect");

    // Several turns, so the silent client is owed more frames than it will
    // ever take.
    for id in 1..8 {
        send(&mut watching, message("again", id)).await;
        let frames = read_until(&mut watching, is_terminal).await;
        assert!(
            frames.iter().any(is_terminal),
            "the reading client is served every turn, however far behind the \
             other one falls: turn {id} got {frames:?}"
        );
    }

    let stats = server.stats().await;
    assert_eq!(
        stats.resident, 1,
        "one session, still resident, after seven turns nobody on the other \
         connection collected: {stats:?}"
    );
    drop(silent);
}

/// Refusing is the designed behaviour under pressure — a replica must not
/// prefer an OOM to a 503 — and a session already resident must not notice.
#[tokio::test]
async fn above_the_watermark_a_new_session_is_refused_and_the_old_one_continues() {
    let server = Server::start(config(1), Duration::ZERO).await;
    let mut held = connect(&server.url(1, None)).await.expect("connect");

    assert_eq!(
        connect(&server.url(2, None)).await.expect_err("refused"),
        503,
        "a second session above the watermark is refused, not queued"
    );

    send(&mut held, message("still here?", 1)).await;
    let frames = read_until(&mut held, is_terminal).await;
    assert!(
        frames.iter().any(is_terminal),
        "the resident session serves its turn while the replica is full"
    );
    assert_eq!(server.stats().await.refused, 1);
}

/// Backgrounding promises a result later. Evicting a session that is holding
/// one would break exactly that promise.
#[tokio::test]
async fn an_idle_session_holding_background_work_is_not_evicted() {
    let idle_ttl = Duration::from_millis(50);
    let server = Server::start(
        Config {
            idle_ttl,
            ..config(16)
        },
        Duration::from_millis(600),
    )
    .await;

    let mut socket = connect(&server.url(1, None)).await.expect("connect");
    send(&mut socket, message("run the suite", 1)).await;
    let started = read_until(&mut socket, |env| {
        matches!(env.frame, ServerFrame::ToolStarted { .. })
    })
    .await;
    let effect = started
        .iter()
        .find_map(|env| match &env.frame {
            ServerFrame::ToolStarted { effect, .. } => Some(effect.clone()),
            _ => None,
        })
        .expect("a tool started");
    send(
        &mut socket,
        ClientFrame::BackgroundTool {
            effect,
            client_msg_id: ClientMsgId::from_raw(2),
        },
    )
    .await;
    let _ = read_until(&mut socket, |env| {
        matches!(env.frame, ServerFrame::ToolBackgrounded { .. })
    })
    .await;
    drop(socket);

    // Long enough that the sweeper has run several times over.
    tokio::time::sleep(idle_ttl * 6).await;
    assert_eq!(
        server.registry.resident(),
        1,
        "a session holding backgrounded work is not idle, however quiet it looks"
    );

    // And once the work lands, it does go.
    tokio::time::sleep(Duration::from_millis(600) + idle_ttl * 6).await;
    let stats = server.stats().await;
    assert_eq!(
        (stats.resident, stats.evicted),
        (0, 1),
        "a session with nothing waiting and nobody watching is reclaimed: {stats:?}"
    );
}

/// A connection is closed at its maximum age, and the session is not.
///
/// The credential is checked once, at the upgrade, and no frame carries one —
/// so this clock is the only thing that makes a client present its token
/// again. What it must *not* do is cost the conversation: the session is
/// rejoined by key, so the work and the history are still there.
#[tokio::test]
async fn a_connection_expires_and_the_session_does_not() {
    let server = Server::start(
        Config {
            max_connection_age: Duration::from_millis(400),
            ..config(8)
        },
        Duration::from_millis(10),
    )
    .await;

    let mut socket = connect(&server.url(1, None)).await.expect("connect");
    send(&mut socket, message("hello", 1)).await;
    let _ = read_until(&mut socket, |env| {
        matches!(env.frame, ServerFrame::Terminal { .. })
    })
    .await;

    // Drain to the end of the socket. The server closes it once the age is up,
    // which is the only way this loop terminates.
    let closed = tokio::time::timeout(Duration::from_secs(5), async {
        use futures::StreamExt;
        while let Some(Ok(msg)) = socket.next().await {
            if let Message::Close(Some(frame)) = msg {
                return frame.reason.to_string();
            }
        }
        String::new()
    })
    .await
    .expect("the server must close an aged connection");
    assert!(
        closed.contains("expired"),
        "a client cannot know to reconnect unless it is told why: {closed:?}"
    );

    let stats = server.stats().await;
    assert_eq!(stats.expired, 1, "counted: {stats:?}");
    assert_eq!(
        stats.resident, 1,
        "the session outlives the connection: {stats:?}"
    );

    // And the reconnect continues it rather than starting a second one.
    let mut again = connect(&server.url(1, None)).await.expect("reconnect");
    send(&mut again, message("still here", 2)).await;
    let frames = read_until(&mut again, |env| {
        matches!(env.frame, ServerFrame::Terminal { .. })
    })
    .await;
    assert!(!frames.is_empty(), "the rejoined session still answers");
    assert_eq!(
        server.stats().await.resident,
        1,
        "rejoined by key, not replaced"
    );
}

/// A socket that answers nothing is dropped, freeing its session to be swept.
///
/// Simulated by a client that stops reading entirely — it never answers a
/// ping, which is what a dead route looks like from here. Without the
/// heartbeat the connection would stay a subscriber forever, and `sweep`
/// starts its candidate list at "no receivers", so the session would never be
/// reclaimed either.
#[tokio::test]
async fn a_socket_that_never_answers_is_dropped() {
    let server = Server::start(
        Config {
            heartbeat: Duration::from_millis(150),
            ..config(8)
        },
        Duration::from_millis(10),
    )
    .await;

    let socket = connect(&server.url(2, None)).await.expect("connect");
    // Held open and never polled: tungstenite answers pings only while the
    // stream is being read, so not reading is how a test plays dead.
    let held = socket;

    tokio::time::sleep(Duration::from_millis(900)).await;
    let stats = server.stats().await;
    assert_eq!(
        stats.disconnected_unresponsive, 1,
        "a silent socket is disconnected: {stats:?}"
    );
    assert_eq!(
        stats.connections, 0,
        "and it stops counting as a watcher, so the session can be swept: {stats:?}"
    );
    drop(held);
}

/// An active client is never disconnected by the heartbeat.
///
/// Guards the fix above from overshooting: inbound traffic of any kind counts
/// as a response, so a client that is talking is never asked to prove it.
#[tokio::test]
async fn a_busy_connection_is_not_dropped_by_the_heartbeat() {
    let server = Server::start(
        Config {
            heartbeat: Duration::from_millis(120),
            ..config(8)
        },
        Duration::from_millis(10),
    )
    .await;

    let mut socket = connect(&server.url(3, None)).await.expect("connect");
    for i in 1..=4u128 {
        send(&mut socket, message("still talking", i)).await;
        let _ = read_until(&mut socket, |env| {
            matches!(env.frame, ServerFrame::Terminal { .. })
        })
        .await;
        tokio::time::sleep(Duration::from_millis(150)).await;
    }

    let stats = server.stats().await;
    assert_eq!(
        stats.disconnected_unresponsive, 0,
        "a client that is talking is plainly alive: {stats:?}"
    );
    assert_eq!(stats.connections, 1, "and is still attached: {stats:?}");
}

/// A device call goes to the connection that said it can run it, the answer
/// comes back on that connection, and every connection sees the result.
#[tokio::test]
async fn a_device_call_is_asked_of_the_phone_and_its_answer_reaches_everyone() {
    let server = Server::start_with(config(16), device_sessions()).await;
    let mut laptop = connect(&server.url(1, None)).await.expect("connect");
    let mut phone = connect(&server.url(1, None)).await.expect("connect");
    // The waiting set comes first, once the connection is registered.
    let _ = read_until(&mut laptop, |_| true).await;
    let _ = read_until(&mut phone, |_| true).await;

    // Both on the phone's socket, so the session sees them in this order.
    send(
        &mut phone,
        ClientFrame::Hello {
            device: vec![photo()],
        },
    )
    .await;
    send(&mut phone, message("photograph the receipt", 1)).await;

    let asked = read_until(&mut phone, |env| {
        matches!(env.frame, ServerFrame::RunOnDevice { .. })
    })
    .await;
    let ask = asked.last().expect("a frame");
    let ServerFrame::RunOnDevice {
        effect, capability, ..
    } = &ask.frame
    else {
        panic!("expected RunOnDevice, got {asked:?}");
    };
    assert_eq!(*capability, photo());
    assert_eq!(ask.index, 0, "an addressed frame is not a stream position");
    send(
        &mut phone,
        ClientFrame::EffectResult {
            effect: effect.clone(),
            ok: true,
            result: serde_json::json!({"photo": "receipt.jpg"}),
        },
    )
    .await;

    for (name, socket) in [("phone", &mut phone), ("laptop", &mut laptop)] {
        let seen = read_until(socket, is_terminal).await;
        assert!(
            seen.iter().any(
                |env| matches!(&env.frame, ServerFrame::ToolResult(view) if view.effect == *effect)
            ),
            "the {name} saw the result: {seen:?}"
        );
        if name == "laptop" {
            assert!(
                !seen
                    .iter()
                    .any(|env| matches!(env.frame, ServerFrame::RunOnDevice { .. })),
                "the laptop was never asked: {seen:?}"
            );
        }
    }
}

fn config(max_sessions: usize) -> Config {
    Config {
        bind: "127.0.0.1:0".parse().expect("addr"),
        max_sessions,
        idle_ttl: Duration::from_secs(60),
        send_queue: 64,
        ring: 256,
        // Longer than any test here runs. The age limit and the heartbeat have
        // their own tests that set them deliberately; everywhere else they
        // must not end a connection mid-assertion.
        max_connection_age: Duration::from_secs(3_600),
        heartbeat: Duration::from_secs(600),
    }
}

/// A fork is a new session holding the parent's turns: its first attach
/// replays them, it answers a message of its own, and the parent's journal
/// does not move.
#[tokio::test]
async fn a_fork_carries_the_conversation_into_a_new_session() {
    let server = Server::start(config(16), Duration::ZERO).await;
    let mut parent = connect(&server.url(1, None)).await.expect("connect");
    send(&mut parent, message("first question", 1)).await;
    read_until(&mut parent, is_terminal).await;
    let parent_rows = server.journal.load(key_of(1)).expect("load").len() as u64;

    let (status, body) = server.fork(1, 2, u64::MAX, Some("Bearer t0ken")).await;
    assert_eq!(status, 200, "{body}");
    let forked: ForkResponse = serde_json::from_str(&body).expect("a fork response");
    assert_eq!(forked.child, SessionId::from_raw(2));
    assert!(
        forked.at_seq.raw() > 0 && forked.at_seq.raw() <= parent_rows,
        "{forked:?} against {parent_rows} parent rows"
    );

    let mut child = connect(&server.url(2, None)).await.expect("connect");
    send(&mut child, message("second question", 2)).await;
    // The replay carries the parent's own terminal, so the child's answer is
    // only the terminal that follows its echo of the new message.
    let replayed = read_until(
        &mut child,
        |e| matches!(&e.frame, ServerFrame::UserMessage { text, .. } if text == "second question"),
    )
    .await;
    assert!(
        replayed.iter().any(|e| matches!(
            &e.frame,
            ServerFrame::UserMessage { text, .. } if text == "first question"
        )),
        "the child replays the parent's turn: {replayed:?}"
    );
    let answered = read_until(&mut child, is_terminal).await;
    assert!(
        answered.iter().any(is_terminal),
        "the child answered: {answered:?}"
    );
    assert_eq!(
        server.journal.load(key_of(1)).expect("load").len() as u64,
        parent_rows,
        "the parent is untouched"
    );
    let child_rows = server.journal.load(key_of(2)).expect("load");
    assert!(
        child_rows.iter().any(|row| matches!(
            row,
            DecodedEvent::Known(e) if matches!(
                e.body,
                EventBody::Fork { parent, .. } if parent == key_of(1)
            )
        )),
        "the child records its parent"
    );
}

/// The route takes the same credential as the socket.
#[tokio::test]
async fn an_unauthenticated_fork_is_refused() {
    let server = Server::start(config(16), Duration::ZERO).await;
    let (status, body) = server.fork(1, 2, u64::MAX, None).await;
    assert_eq!(status, 401, "{body}");
    assert_eq!(refusal(&body).code, ForkRefusalCode::Unauthenticated);
}

fn refusal(body: &str) -> ForkRefusal {
    serde_json::from_str(body).expect("a refusal body")
}

/// A session someone already has open was folded as empty; a fork landing
/// under it would leave that actor disagreeing with its own journal.
#[tokio::test]
async fn a_fork_into_an_open_session_is_refused() {
    let server = Server::start(config(16), Duration::ZERO).await;
    let mut parent = connect(&server.url(1, None)).await.expect("connect");
    send(&mut parent, message("first question", 1)).await;
    read_until(&mut parent, is_terminal).await;
    let _open = connect(&server.url(3, None)).await.expect("connect");

    let (status, body) = server.fork(1, 3, u64::MAX, Some("Bearer t0ken")).await;
    assert_eq!(status, 409, "{body}");
    assert_eq!(refusal(&body).code, ForkRefusalCode::ChildOpen);
    assert!(server.journal.load(key_of(3)).expect("load").is_empty());
}

/// A session that never came to rest has no point a fork can cut at.
#[tokio::test]
async fn forking_a_session_with_no_rest_point_is_refused() {
    let server = Server::start(config(16), Duration::ZERO).await;
    let (status, body) = server.fork(5, 6, u64::MAX, Some("Bearer t0ken")).await;
    assert_eq!(status, 422, "{body}");
    assert_eq!(refusal(&body).code, ForkRefusalCode::NoRestPoint);
}
