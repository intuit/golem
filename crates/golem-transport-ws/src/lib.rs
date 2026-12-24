//! One WebSocket per session, over a `golem-session` actor.
//!
//! [`golem_core::api`] has declared this bind path — `GET
//! /v1/sessions/{id}/ws`, [`ClientFrame`](golem_core::protocol::ClientFrame)
//! and [`ServerFrame`](golem_core::protocol::ServerFrame) as JSON text —
//! since before there was an actor to attach it to. This crate is that
//! adapter.
//!
//! # What it owns
//!
//! A registry of live actors keyed by
//! [`SessionKey`](golem_core::types::SessionKey), so a reconnect continues a
//! session rather than starting a second one; admission, so a replica refuses
//! rather than exhausts; per-connection backpressure, so one slow reader
//! cannot stall a session; and eviction, so an idle session stops costing
//! memory.
//!
//! [`fork::router`] adds `POST /v1/sessions/{id}/fork` for a composition
//! that merges it.
//!
//! # What it does not own
//!
//! Policy. Authority comes from
//! [`IdentityPort`](golem_core::identity::IdentityPort), the journal is a
//! port, and the session decides what a frame means. It prints nothing:
//! `xtask check-walls` forbids that under `crates/`, and a transport that
//! formatted a report would be choosing an output format for every caller.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod admit;
pub mod auth;
pub mod codec;
pub mod fork;
pub mod registry;
pub mod socket;

use std::sync::Arc;

use axum::extract::{Path, Query, State, WebSocketUpgrade};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::Router;
use golem_core::journal::JournalPort;
use golem_core::model::ModelPort;
use golem_core::types::SessionKey;
use golem_session::Config as SessionConfig;

use crate::registry::{Refused, Registry};

/// Largest frame either end of a session socket should accept: the whole
/// message, which is tungstenite's default message limit.
///
/// Tungstenite writes every message as one frame, so a frame limit below the
/// message limit is the real limit on a message — 16 MiB by default, which a
/// message carrying four screenshots exceeds. A peer that receives one over
/// its limit closes the socket. Clients connecting to this transport set the
/// same on their side.
pub const MAX_FRAME_BYTES: usize = 64 << 20;

/// Operational limits for one replica.
///
/// Every field is a number a replica can be wrong about under load, which is
/// why they are here rather than compiled in: the right values depend on the
/// machine and on what else shares it.
pub struct Config {
    /// Address to bind.
    pub bind: std::net::SocketAddr,
    /// Resident sessions allowed before upgrades are refused.
    ///
    /// A refusal is a better failure than an exhausted process: it names a
    /// cause and leaves the sessions already resident working.
    pub max_sessions: usize,
    /// How long a session with no connection and nothing in flight may live.
    pub idle_ttl: std::time::Duration,
    /// Frames that may queue for one connection before it is disconnected.
    ///
    /// The connection is what gets dropped, never the session: a client that
    /// stopped reading has failed, and the work it started has not.
    pub send_queue: usize,
    /// Frames retained per session so a reconnect can resume from a cursor.
    ///
    /// Must exceed `golem_session::Config::replay_turns`' worth of frames. A
    /// session seeds its window into this ring at spawn, and a window larger
    /// than the ring is truncated for the *second* connection onward — so a
    /// reconnect would silently see less history than the first client did.
    /// The two numbers are related and are documented at both.
    pub ring: usize,
    /// How long one connection may live before it is closed.
    ///
    /// The bearer is verified once, at the upgrade, and no frame carries a
    /// credential — so a socket that stays open holds its authority for as
    /// long as it is held. This is the bound on that: the client reconnects
    /// and presents its token again, and a revoked one stops working within
    /// this window rather than at the end of the process.
    ///
    /// The session is untouched. A reconnect rejoins it by key with its work
    /// and its history intact, so the cost is one round trip.
    pub max_connection_age: std::time::Duration,
    /// How often a silent connection is pinged.
    ///
    /// Inbound traffic of any kind counts as a response, so an active client
    /// is never pinged twice in a row.
    pub heartbeat: std::time::Duration,
}

/// Builds the session for one key.
///
/// A closure because a replica serves many tenants, and which model, budget,
/// tool table, and path globs a session gets are decisions this crate must
/// not make. It is handed only the key, which is the one part the transport
/// knows — and even that it derived from a verified principal
/// ([`auth::session_key`]), not from the URL.
///
/// # Called once per session, not once per connection
///
/// Authority is resolved here, at spawn, and then frozen for the life of the
/// actor. That is deliberate — it is the same pinning that makes a sub agent
/// unable to name a tool its parent does not hold — but it has a consequence
/// worth stating plainly: **a change in the principal's entitlements does not
/// reach a running session.** Revoking a grant does not stop a session already
/// holding it, and [`Config::max_connection_age`] does not help, because a
/// reconnect rejoins the existing actor rather than rebuilding it.
///
/// Closing that gap means re-resolving scope per epoch rather than per spawn,
/// which is not implemented. Until it is, treat the window as "until the session
/// ends" and size `idle_ttl` accordingly.
pub type Sessions<M, J> = Arc<dyn Fn(SessionKey) -> SessionConfig<M, J> + Send + Sync>;

/// The ports a replica serves over.
pub struct Deps<M, J, I> {
    /// Who is connecting. Consulted on every upgrade, including reconnects.
    pub identity: I,
    /// How to build a session this replica is not holding yet.
    pub sessions: Sessions<M, J>,
}

/// Everything a handler needs, behind one `Arc`.
struct App<M, J, I> {
    registry: Arc<Registry>,
    deps: Deps<M, J, I>,
    config: Config,
}

/// The router, for a caller that already owns a listener.
///
/// Separate from [`serve`] so a test can bind port zero and learn the port it
/// got, which is the only way to run several servers in one process.
pub fn router<M, J, I>(config: Config, deps: Deps<M, J, I>) -> (Router, Arc<Registry>)
where
    M: ModelPort + Send + Sync + 'static,
    J: JournalPort + Send + Sync + 'static,
    I: golem_core::identity::IdentityPort + Send + Sync + 'static,
{
    let registry = Arc::new(Registry::new(config.max_sessions, config.ring));
    let app = Arc::new(App {
        registry: Arc::clone(&registry),
        deps,
        config,
    });
    sweeper(Arc::clone(&registry), app.config.idle_ttl);
    let router = Router::new()
        .route("/v1/sessions/{session}/ws", get(upgrade::<M, J, I>))
        .route("/debug/stats", get(stats::<M, J, I>))
        .with_state(app);
    (router, registry)
}

/// Add liveness, readiness and version routes on the session listener.
///
/// Both probes answer from the same listener as the sessions, so a replica
/// that stopped accepting connections also stops passing them.
pub fn with_probes(router: Router) -> Router {
    router
        .route("/healthz", get(|| async { "ok" }))
        .route("/readyz", get(|| async { "ok" }))
        .route("/version", get(|| async { env!("CARGO_PKG_VERSION") }))
}

/// Serve `app` until `shutdown` resolves, then stop accepting and let
/// in-flight HTTP requests finish. Upgraded WebSockets have their own lifetime.
///
/// # Errors
///
/// When the server stops with an I/O error.
pub async fn serve_with_shutdown(
    listener: tokio::net::TcpListener,
    app: Router,
    shutdown: impl std::future::Future<Output = ()> + Send + 'static,
) -> anyhow::Result<()> {
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown)
        .await?;
    Ok(())
}

/// Bind and serve until the process ends.
///
/// # Errors
///
/// When the address cannot be bound, or the server stops with an error.
pub async fn serve<M, J, I>(config: Config, deps: Deps<M, J, I>) -> anyhow::Result<()>
where
    M: ModelPort + Send + Sync + 'static,
    J: JournalPort + Send + Sync + 'static,
    I: golem_core::identity::IdentityPort + Send + Sync + 'static,
{
    let bind = config.bind;
    let (router, _) = router(config, deps);
    let listener = tokio::net::TcpListener::bind(bind).await?;
    axum::serve(listener, router).await?;
    Ok(())
}

/// Reclaim idle sessions on a timer.
///
/// A quarter of the TTL, so a session is reclaimed within a quarter of its
/// deadline of becoming eligible rather than up to a whole one late.
fn sweeper(registry: Arc<Registry>, idle_ttl: std::time::Duration) {
    let tick = (idle_ttl / 4).max(std::time::Duration::from_millis(10));
    tokio::spawn(async move {
        loop {
            tokio::time::sleep(tick).await;
            registry.sweep(idle_ttl).await;
        }
    });
}

/// Where a reconnecting client left off.
#[derive(serde::Deserialize)]
struct Resume {
    /// Highest [`golem_core::protocol::Envelope::index`] the client has seen.
    cursor: Option<u64>,
}

async fn stats<M, J, I>(State(app): State<Arc<App<M, J, I>>>) -> Response
where
    M: ModelPort + Send + Sync + 'static,
    J: JournalPort + Send + Sync + 'static,
    I: golem_core::identity::IdentityPort + Send + Sync + 'static,
{
    axum::Json(app.registry.stats()).into_response()
}

async fn upgrade<M, J, I>(
    State(app): State<Arc<App<M, J, I>>>,
    Path(session): Path<u128>,
    Query(resume): Query<Resume>,
    headers: HeaderMap,
    ws: WebSocketUpgrade,
) -> Response
where
    M: ModelPort + Send + Sync + 'static,
    J: JournalPort + Send + Sync + 'static,
    I: golem_core::identity::IdentityPort + Send + Sync + 'static,
{
    let bearer = headers
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok());
    let Ok(principal) = auth::principal_of(&app.deps.identity, bearer) else {
        return (StatusCode::UNAUTHORIZED, "unauthenticated").into_response();
    };
    let key = auth::session_key(&principal, session);

    // Attached before the upgrade, not inside it. A refusal has to be an HTTP
    // status a client can act on; after the handshake the only way to say no
    // is a close frame, which looks to every client library like a server
    // that broke.
    let sessions = Arc::clone(&app.deps.sessions);
    let attached = app
        .registry
        .attach(key, resume.cursor, || golem_session::spawn(sessions(key)));
    let attached = match attached {
        Ok(attached) => attached,
        Err(e) if e.downcast_ref::<Refused>().is_some() => {
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                [(axum::http::header::RETRY_AFTER, "1")],
                e.to_string(),
            )
                .into_response()
        }
        // A cursor the ring can no longer cover, or a session that would not
        // start. Either way the client is told which, so it can decide
        // between reconnecting clean and giving up.
        Err(e) => return (StatusCode::BAD_REQUEST, e.to_string()).into_response(),
    };

    let limits = socket::Limits {
        send_queue: app.config.send_queue,
        heartbeat: app.config.heartbeat,
        // Two intervals, so a connection is dropped after missing two beats.
        // One interval is not the same as one chance to answer: a ping sent
        // just before a tick boundary leaves almost no time before the next
        // one, so an equal deadline disconnects live clients that happened to
        // be between reads.
        //
        // Not configurable on its own: a deployment that wants to be more or
        // less patient is choosing a heartbeat, and a second knob would let it
        // pick a deadline shorter than the interval that produces it.
        pong_deadline: app.config.heartbeat.saturating_mul(2),
        max_age: app.config.max_connection_age,
    };
    let registry = Arc::clone(&app.registry);
    ws.max_frame_size(MAX_FRAME_BYTES)
        .max_message_size(MAX_FRAME_BYTES)
        .on_upgrade(move |socket| async move {
            socket::serve_connection(key, attached, socket, limits, registry.counters()).await;
            // Idleness is timed from when the last connection left, so a session
            // attached for an hour is not evictable the instant it detaches.
            registry.detached(key);
        })
}
