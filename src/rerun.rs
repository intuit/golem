//! Fork a session N times, send each fork the same message, and say what
//! every run did.
//!
//! A client of any server that merges `golem_transport_ws::fork::router`
//! beside its session sockets: `golem serve`, or an app's own. It
//! reads only what the socket sends, so it measures the server the way a
//! person's client sees it, and it needs no access to the journal.

use std::collections::BTreeMap;
use std::time::Duration;

use anyhow::Context;
use futures::{SinkExt, StreamExt};
use golem_core::protocol::{
    ClientFrame, Envelope, ForkRefusal, ForkRequest, ForkResponse, ServerFrame,
};
use golem_core::types::{CapabilityId, ClientMsgId, EffectId, Seq, SessionId, Terminal};
use serde::Serialize;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::Message;

/// How long a run cancelled at its timeout has to confirm it stopped.
///
/// Generous, because a cancel drains the calls already in flight before the
/// terminal, and a slow tool holds it until it returns.
pub const STOP_GRACE: Duration = Duration::from_secs(30);

/// Where the server is, and the bearer it takes.
#[derive(Clone)]
pub struct Server {
    /// `http://host:port`, with no trailing slash. Plain HTTP only: this
    /// client is built without TLS, so an `https` base is refused before
    /// anything is sent.
    pub base: String,
    /// Sent as `Authorization: Bearer <bearer>`.
    pub bearer: String,
}

impl Server {
    fn authority(&self) -> anyhow::Result<&str> {
        let parsed = crate::provider::endpoint(&self.base)?;
        anyhow::ensure!(
            parsed.path() == "/" && parsed.query().is_none(),
            "use a loopback server origin without a path or query"
        );
        self.base
            .trim_end_matches('/')
            .strip_prefix("http://")
            .context("golem rerun requires an http:// loopback address")
    }

    fn socket_url(&self, session: u128) -> anyhow::Result<String> {
        Ok(format!(
            "ws://{}/v1/sessions/{session}/ws",
            self.authority()?
        ))
    }

    fn fork_url(&self, session: u128) -> anyhow::Result<String> {
        Ok(format!(
            "http://{}/v1/sessions/{session}/fork",
            self.authority()?
        ))
    }
}

/// One tool call a run made.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Call {
    /// Which tool.
    pub capability: CapabilityId,
    /// What the model passed it.
    pub args: serde_json::Value,
}

/// What one run did, read off its socket.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Run {
    /// The fork the run happened in.
    pub session: u128,
    /// The last parent sequence the fork holds.
    pub forked_at: u64,
    /// Tool calls, in dispatch order.
    pub calls: Vec<Call>,
    /// The model's words, joined.
    pub text: String,
    /// Words the harness said instead of the model, such as an outage note.
    pub notices: Vec<String>,
    /// Error frames, by message.
    pub errors: Vec<String>,
    /// How the run ended; `None` when it did not end within the timeout.
    pub terminal: Option<Terminal>,
    /// The timeout passed first, so the run was cancelled and its stop
    /// confirmed before anything else was sent.
    pub timed_out: bool,
    /// Frames this build could not decode: a server newer than this client.
    pub undecoded: usize,
}

/// What a rerun is asked to do.
#[derive(Clone, Debug)]
pub struct Plan {
    /// The session to fork.
    pub parent: u128,
    /// Fork at its last rest point at or before this sequence.
    pub at_seq: Seq,
    /// What every fork is sent.
    pub message: String,
    /// How many forks.
    pub runs: u32,
    /// How long each run may take to end.
    pub timeout: Duration,
}

/// The runs, counted.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Summary {
    /// Runs made.
    pub runs: usize,
    /// Runs that reached a terminal.
    pub ended: usize,
    /// Runs that saw at least one error frame.
    pub with_errors: usize,
    /// How many runs made each sequence of tool calls, names joined by
    /// commas; the empty string is a run that called nothing.
    pub call_sequences: BTreeMap<String, usize>,
}

/// Count `runs`.
#[must_use]
pub fn summarize(runs: &[Run]) -> Summary {
    let mut call_sequences = BTreeMap::new();
    for run in runs {
        let names: Vec<&str> = run.calls.iter().map(|c| c.capability.as_str()).collect();
        *call_sequences.entry(names.join(",")).or_insert(0) += 1;
    }
    Summary {
        runs: runs.len(),
        ended: runs.iter().filter(|r| r.terminal.is_some()).count(),
        with_errors: runs.iter().filter(|r| !r.errors.is_empty()).count(),
        call_sequences,
    }
}

/// Fork `parent` at `at_seq` into `child`.
///
/// # Errors
///
/// If the server cannot be reached, or refuses the fork; the refusal's
/// status and body are in the message.
pub async fn fork(
    server: &Server,
    parent: u128,
    at_seq: Seq,
    child: u128,
) -> anyhow::Result<ForkResponse> {
    let response = reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(Duration::from_secs(30))
        .build()?
        .post(server.fork_url(parent)?)
        .bearer_auth(&server.bearer)
        .json(&ForkRequest {
            child: SessionId::from_raw(child),
            at_seq,
        })
        .send()
        .await
        .context("sending the fork")?;
    let status = response.status();
    let body = response.text().await.context("reading the fork answer")?;
    if !status.is_success() {
        let why = serde_json::from_str::<ForkRefusal>(&body)
            .map_or(body, |r| format!("{:?}: {}", r.code, r.message));
        anyhow::bail!("fork refused ({status}): {why}");
    }
    serde_json::from_str(&body).context("decoding the fork answer")
}

type Socket =
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>;

/// Send `text` to `session` and read until its run ends or `timeout` passes.
///
/// `timeout` covers the whole exchange, connecting included. A run still
/// going when it passes is cancelled, and this returns only once the
/// session confirms it stopped, so the server is idle again.
///
/// Frames before the server's echo of this message are the replayed
/// history, and are skipped. A frame this build cannot decode is counted
/// rather than fatal, so a newer server can still be measured.
///
/// # Errors
///
/// If the socket cannot be opened within `timeout`, cannot be written, or
/// breaks while reading, and when a cancelled run does not confirm its stop
/// within [`STOP_GRACE`].
pub async fn send(
    server: &Server,
    session: u128,
    text: &str,
    timeout: Duration,
) -> anyhow::Result<Run> {
    let deadline = tokio::time::Instant::now() + timeout;
    let mut request = server.socket_url(session)?.into_client_request()?;
    request.headers_mut().insert(
        http::header::AUTHORIZATION,
        format!("Bearer {}", server.bearer).parse()?,
    );
    let config = tokio_tungstenite::tungstenite::protocol::WebSocketConfig {
        max_frame_size: Some(golem_transport_ws::MAX_FRAME_BYTES),
        max_message_size: Some(golem_transport_ws::MAX_FRAME_BYTES),
        ..Default::default()
    };
    let connect = tokio_tungstenite::connect_async_with_config(request, Some(config), false);
    let (mut socket, _) = tokio::time::timeout_at(deadline, connect)
        .await
        .map_err(|_| anyhow::anyhow!("connecting to session {session} took over {timeout:?}"))?
        .with_context(|| format!("connecting to session {session}"))?;
    let id = ClientMsgId::from_raw(uuid::Uuid::new_v4().as_u128());
    let frame = ClientFrame::Message {
        text: text.to_string(),
        interrupt: false,
        client_msg_id: id,
        attachments: Vec::new(),
    };
    let sent = socket.send(Message::Text(serde_json::to_string(&frame)?));
    tokio::time::timeout_at(deadline, sent)
        .await
        .map_err(|_| anyhow::anyhow!("sending to session {session} took over {timeout:?}"))??;

    let mut run = Run {
        session,
        forked_at: 0,
        calls: Vec::new(),
        text: String::new(),
        notices: Vec::new(),
        errors: Vec::new(),
        terminal: None,
        timed_out: false,
        undecoded: 0,
    };
    let mut ours = false;
    let mut seen: Vec<EffectId> = Vec::new();
    loop {
        let next = match tokio::time::timeout_at(deadline, socket.next()).await {
            Err(_) => {
                run.timed_out = true;
                break;
            }
            Ok(None) => break,
            Ok(Some(next)) => next,
        };
        let Message::Text(text) = next? else {
            continue;
        };
        let Ok(envelope) = serde_json::from_str::<Envelope>(&text) else {
            run.undecoded += 1;
            continue;
        };
        if !ours {
            match &envelope.frame {
                ServerFrame::UserMessage { client_msg_id, .. } if *client_msg_id == id => {
                    ours = true;
                }
                // A refused message is never echoed; nothing more is coming.
                ServerFrame::Error { message, .. } => {
                    run.errors.push(message.clone());
                    break;
                }
                _ => {}
            }
            continue;
        }
        match envelope.frame {
            ServerFrame::Token { text } => run.text.push_str(&text),
            ServerFrame::Notice { text } => run.notices.push(text),
            ServerFrame::Error { message, .. } => run.errors.push(message),
            ServerFrame::Waiting { calls } => {
                for call in calls {
                    if !seen.contains(&call.effect) {
                        seen.push(call.effect.clone());
                        run.calls.push(Call {
                            capability: call.capability,
                            args: call.args,
                        });
                    }
                }
            }
            ServerFrame::Terminal { disposition, .. } => {
                run.terminal = Some(disposition);
                break;
            }
            _ => {}
        }
    }
    if run.timed_out {
        stop(&mut socket, session).await?;
    }
    Ok(run)
}

/// Cancel whatever `session` is running and wait for its terminal.
async fn stop(socket: &mut Socket, session: u128) -> anyhow::Result<()> {
    let deadline = tokio::time::Instant::now() + STOP_GRACE;
    let unstopped = || {
        anyhow::anyhow!(
            "session {session} timed out and did not confirm a cancel within \
             {STOP_GRACE:?}; stopping here so the next run does not overlap it"
        )
    };
    let cancel = ClientFrame::Cancel {
        client_msg_id: ClientMsgId::from_raw(uuid::Uuid::new_v4().as_u128()),
    };
    let sent = socket.send(Message::Text(serde_json::to_string(&cancel)?));
    tokio::time::timeout_at(deadline, sent)
        .await
        .map_err(|_| unstopped())??;
    loop {
        let Ok(Some(next)) = tokio::time::timeout_at(deadline, socket.next()).await else {
            return Err(unstopped());
        };
        let Message::Text(text) = next? else {
            continue;
        };
        if let Ok(envelope) = serde_json::from_str::<Envelope>(&text) {
            if matches!(envelope.frame, ServerFrame::Terminal { .. }) {
                return Ok(());
            }
        }
    }
}

/// Start a fresh session and say each of `lines` in turn, waiting for each
/// run to end. Returns the session, ready to fork at its last rest point.
///
/// # Errors
///
/// As [`send`], when `lines` is empty — the session would never have been
/// opened, so there is nothing to fork — and when a line's run does not end
/// within `timeout`.
pub async fn setup(server: &Server, lines: &[String], timeout: Duration) -> anyhow::Result<u128> {
    anyhow::ensure!(
        !lines.is_empty(),
        "the setup script has no lines, so there is no session to fork"
    );
    let session = uuid::Uuid::new_v4().as_u128();
    for line in lines {
        let run = send(server, session, line, timeout).await?;
        anyhow::ensure!(
            run.terminal.is_some(),
            "setup line {line:?} did not finish: {:?}",
            run.errors
        );
    }
    Ok(session)
}

/// Fork `plan.parent` once per run and send each fork `plan.message`, one
/// run at a time.
///
/// One at a time on purpose: concurrent runs share the server's model
/// gateway, and a rate limit one run caused would be charged to another.
///
/// Every fork after the first is cut where the first one was, so a parent
/// that moves on during the rerun does not hand later runs a different
/// moment.
///
/// # Errors
///
/// As [`fork`] and [`send`]. A run that times out is not an error once its
/// cancel is confirmed; its `terminal` is `None` and `timed_out` is set.
pub async fn rerun(server: &Server, plan: &Plan) -> anyhow::Result<Vec<Run>> {
    let mut runs = Vec::new();
    let mut at_seq = plan.at_seq;
    for _ in 0..plan.runs {
        let child = uuid::Uuid::new_v4().as_u128();
        let forked = fork(server, plan.parent, at_seq, child).await?;
        at_seq = forked.at_seq;
        let mut run = send(server, child, &plan.message, plan.timeout).await?;
        run.forked_at = forked.at_seq.raw();
        runs.push(run);
    }
    Ok(runs)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests;
