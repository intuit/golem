//! One connection, for as long as it keeps up.
//!
//! The rule the whole module exists to keep: a connection may fail, and the
//! session behind it may not. Everything here that drops a socket is choosing
//! that over letting one client's reading speed become a session's problem.

use axum::extract::ws::{CloseFrame, Message, WebSocket};
use futures::{SinkExt, StreamExt};
use golem_core::protocol::{Envelope, ServerFrame, WaitingCall};
use golem_core::types::{Seq, SessionKey};
use golem_session::Handle;
use tokio::sync::broadcast::error::RecvError;
use tokio::sync::mpsc;

use crate::admit::Counters;
use crate::codec::{from_message, to_message};
use crate::registry::Attached;

/// Why a connection ended.
///
/// Reported to the client in the close frame, because "the socket shut" is
/// not a diagnosis and a client that cannot tell these apart cannot know
/// whether to reconnect.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ended {
    /// The client closed, or the socket did.
    Closed,
    /// The client stopped reading and frames piled up behind it.
    TooSlow,
    /// The session stopped, so there is nothing left to serve.
    SessionGone,
    /// The connection reached its maximum age.
    ///
    /// The credential was checked once, at the upgrade, and no frame carries
    /// one — so authority here is positional and a socket that stays open
    /// holds it indefinitely. Ending the connection on a clock is what turns
    /// "the token was checked once" into "the token is checked at least this
    /// often": the client has to present it again to come back.
    Expired,
    /// No pong came back within the deadline.
    ///
    /// A socket can be gone without being closed — a dropped route, a
    /// suspended laptop — and nothing on the read side ever resolves. Such a
    /// connection would otherwise keep its session out of the sweeper's
    /// candidate list forever, because that list starts at "no receivers".
    Unresponsive,
}

impl Ended {
    /// What the client is told.
    fn reason(self) -> &'static str {
        match self {
            Self::Closed => "closed",
            Self::TooSlow => "too far behind; reconnect with your last index as cursor",
            Self::SessionGone => "session ended",
            Self::Expired => "connection expired; reconnect to continue",
            Self::Unresponsive => "no response to keepalive; reconnect to continue",
        }
    }
}

/// What bounds one connection, as opposed to one session.
///
/// Passed as a struct because these arrive together from one [`crate::Config`]
/// and only ever mean anything together: each is a different way the same
/// socket stops being worth holding.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// Frames that may queue for this socket before it is dropped.
    pub send_queue: usize,
    /// How often to ping an otherwise silent socket.
    pub heartbeat: std::time::Duration,
    /// How long to wait for a pong before calling the connection dead.
    ///
    /// Should be a multiple of [`Self::heartbeat`], not equal to it: a ping
    /// lands at an arbitrary point within a tick, so an equal deadline gives a
    /// live client less than one full interval to answer.
    pub pong_deadline: std::time::Duration,
    /// How long one connection may live before it must re-authenticate.
    pub max_age: std::time::Duration,
}

/// Serve one connection until it ends.
///
/// Sends the backlog, then the session's current waiting set, then live
/// frames. The waiting set goes out unconditionally: a reconnecting client
/// has inherited work it never saw start, and a fresh one is owed the empty
/// answer so it knows it is not missing anything.
///
/// Frames addressed to this client alone, a device call to run or a refusal
/// of its answer, arrive on its `Connection` with `index: 0` and are
/// interleaved with the live stream.
pub async fn serve_connection(
    key: SessionKey,
    attached: Attached,
    socket: WebSocket,
    limits: Limits,
    counters: &Counters,
) -> Ended {
    let send_queue = limits.send_queue;
    let Attached {
        handle,
        mut frames,
        backlog,
    } = attached;
    // Before anything is sent, so a client that has read its first frame
    // can already be addressed.
    let connection = handle.connect().await;
    let (mut sink, mut stream) = socket.split();

    // A bounded queue between the fan-out and the socket. The writer is a
    // task of its own because a socket write can block for as long as the
    // client's window stays shut, and the loop below must stay free to notice
    // that and give up.
    let (outbound, mut queued) = mpsc::channel::<Message>(send_queue.max(1));
    let writer = tokio::spawn(async move {
        while let Some(msg) = queued.recv().await {
            if sink.send(msg).await.is_err() {
                break;
            }
        }
        sink
    });

    let mut ended = Ended::Closed;
    'serve: {
        let Ok(mut connection) = connection else {
            ended = Ended::SessionGone;
            break 'serve;
        };
        for env in backlog {
            if send(&outbound, &env, counters).is_err() {
                ended = Ended::TooSlow;
                break 'serve;
            }
        }
        match waiting_frame(key, &handle).await {
            Ok(env) => {
                if send(&outbound, &env, counters).is_err() {
                    ended = Ended::TooSlow;
                    break 'serve;
                }
            }
            Err(()) => {
                ended = Ended::SessionGone;
                break 'serve;
            }
        }

        // Both clocks start now, not at attach: the backlog can be large, and
        // a connection should not be able to expire before it has been served
        // the frames it reconnected for.
        let deadline = tokio::time::Instant::now() + limits.max_age;
        let mut beat = tokio::time::interval(limits.heartbeat);
        // The first tick of an `interval` is immediate, which would ping
        // before the client has said anything at all.
        beat.tick().await;
        let mut awaiting_pong: Option<tokio::time::Instant> = None;

        loop {
            tokio::select! {
                // Checked before the other arms so a connection past its age
                // cannot be kept alive indefinitely by a busy session.
                biased;

                () = tokio::time::sleep_until(deadline) => {
                    counters.expired();
                    ended = Ended::Expired;
                    break;
                }
                _ = beat.tick() => {
                    // A pong outstanding from the previous tick means nothing
                    // came back in a whole interval.
                    if let Some(sent) = awaiting_pong {
                        if sent.elapsed() >= limits.pong_deadline {
                            counters.disconnected_unresponsive();
                            ended = Ended::Unresponsive;
                            break;
                        }
                    } else if send_raw(&outbound, Message::Ping(Vec::new().into())).is_err() {
                        ended = Ended::TooSlow;
                        break;
                    } else {
                        awaiting_pong = Some(tokio::time::Instant::now());
                    }
                }
                frame = frames.recv() => match frame {
                    Ok(env) => {
                        if send(&outbound, &env, counters).is_err() {
                            ended = Ended::TooSlow;
                            break;
                        }
                    }
                    // The fan-out dropped frames this connection had not
                    // taken yet. It cannot be told what it missed, and
                    // pretending otherwise would show a conversation with a
                    // hole in it, so it is sent away to resume by cursor.
                    Err(RecvError::Lagged(_)) => {
                        counters.disconnected_slow();
                        ended = Ended::TooSlow;
                        break;
                    }
                    Err(RecvError::Closed) => {
                        ended = Ended::SessionGone;
                        break;
                    }
                },
                addressed = connection.recv() => match addressed {
                    Some(env) => {
                        if send(&outbound, &env, counters).is_err() {
                            ended = Ended::TooSlow;
                            break;
                        }
                    }
                    None => {
                        ended = Ended::SessionGone;
                        break;
                    }
                },
                inbound = stream.next() => match inbound {
                    Some(Ok(msg)) => {
                        if matches!(msg, Message::Close(_)) {
                            break;
                        }
                        // Any inbound traffic proves the socket is alive, not
                        // only a pong: a client that is sending is plainly
                        // still there, and holding its pong against it would
                        // disconnect the most active connections.
                        awaiting_pong = None;
                        match from_message(msg) {
                            // A bad frame is answered, not fatal: the next
                            // one may be fine, and the session behind this
                            // socket is expensive to re-establish.
                            Ok(None) => {}
                            Ok(Some(frame)) => {
                                if connection.frame(frame).await.is_err() {
                                    ended = Ended::SessionGone;
                                    break;
                                }
                            }
                            Err(e) => {
                                let env = envelope(key, ServerFrame::error(format!("unreadable frame: {e}")));
                                if send(&outbound, &env, counters).is_err() {
                                    ended = Ended::TooSlow;
                                    break;
                                }
                            }
                        }
                    }
                    Some(Err(_)) | None => break,
                },
            }
        }
    }

    drop(outbound);
    if let Ok(mut sink) = writer.await {
        let _ = sink
            .send(Message::Close(Some(CloseFrame {
                code: axum::extract::ws::close_code::POLICY,
                reason: ended.reason().into(),
            })))
            .await;
    }
    ended
}

/// Queue one frame for the socket, or report that the client is too far
/// behind to keep.
///
/// `try_send` rather than `send`: awaiting here is how one client's reading
/// speed would become the session's, because this task is also the one
/// draining the fan-out.
fn send(outbound: &mpsc::Sender<Message>, env: &Envelope, counters: &Counters) -> Result<(), ()> {
    let msg = match to_message(env) {
        Ok(msg) => msg,
        // A frame that will not serialize is a defect in the protocol types,
        // not a reason to drop a client that has done nothing wrong. It is
        // also not a reason to say nothing: `index` is what a client resumes
        // from, so a frame dropped in silence leaves a gap in the only number
        // it could have used to notice. Tell it, and count it.
        Err(e) => {
            counters.dropped_unencodable();
            let notice = Envelope {
                session: env.session,
                seq: env.seq,
                // Zero marks a frame this transport synthesised; see
                // `envelope`. A client tracking the highest index it has seen
                // must not advance past the frame that was lost.
                index: 0,
                timestamp_ms: env.timestamp_ms,
                frame: ServerFrame::error(format!(
                    "a frame at index {} could not be encoded: {e}",
                    env.index
                )),
            };
            // If *this* will not encode either, there is nothing left to say,
            // and recursing to say it would not terminate.
            to_message(&notice).map_err(|_| ())?
        }
    };
    send_raw(outbound, msg).map_err(|full| {
        if full {
            counters.disconnected_slow();
        }
    })
}

/// Queue one socket message, saying whether the queue was full.
///
/// Separate from [`send`] because a ping is not an [`Envelope`] and has no
/// index, but backs up behind exactly the same queue.
///
/// `try_send` rather than `send` for the reason in [`send`]: this task also
/// drains the fan-out, so awaiting here would make one client's reading speed
/// the session's.
fn send_raw(outbound: &mpsc::Sender<Message>, msg: Message) -> Result<(), bool> {
    match outbound.try_send(msg) {
        Ok(()) => Ok(()),
        Err(mpsc::error::TrySendError::Full(_)) => Err(true),
        Err(mpsc::error::TrySendError::Closed(_)) => Err(false),
    }
}

/// The session's current waiting set, as a frame.
async fn waiting_frame(key: SessionKey, handle: &Handle) -> Result<Envelope, ()> {
    let snapshot = handle.snapshot().await.map_err(|_| ())?;
    let calls: Vec<WaitingCall> = snapshot.waiting.into_iter().map(Into::into).collect();
    Ok(envelope(key, ServerFrame::Waiting { calls }))
}

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

/// Wrap a frame this transport synthesised rather than one the session
/// emitted.
///
/// `index: 0` says so. The actor's own frames start at 1, so a client
/// tracking the highest index it has seen advances on session frames and not
/// on these — which is correct, because these are a statement of state and
/// not a position in the stream. Resuming from one would ask to be sent
/// everything again.
fn envelope(session: SessionKey, frame: ServerFrame) -> Envelope {
    Envelope {
        session,
        seq: Seq::ZERO,
        index: 0,
        timestamp_ms: Some(now_ms()),
        frame,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use golem_core::types::{SessionId, SubjectId, TenantId};

    fn key() -> SessionKey {
        SessionKey::new(
            TenantId::from_raw(1),
            SubjectId::from_raw(2),
            SessionId::from_raw(3),
        )
    }

    fn frame() -> Envelope {
        envelope(key(), ServerFrame::error("anything"))
    }

    /// The moment a client's queue is full, that client is finished — and it
    /// is reported as a client failure, not a session one.
    ///
    /// Tested here rather than over a real socket because a client that stops
    /// calling `read` is not slow yet: the kernel keeps accepting frames into
    /// its receive buffer, so small frames reach an unread socket happily.
    /// What is actually being asserted is the decision this function makes
    /// when the queue does fill, which is reachable directly and only
    /// approximately reachable through several megabytes of traffic.
    #[tokio::test]
    async fn a_full_queue_ends_the_connection_and_is_counted() {
        let (outbound, _held) = mpsc::channel::<Message>(1);
        let counters = Counters::default();

        assert!(
            send(&outbound, &frame(), &counters).is_ok(),
            "the first frame fits"
        );
        assert!(
            send(&outbound, &frame(), &counters).is_err(),
            "the second has nowhere to go, and waiting for room is how one \
             client's reading speed becomes the session's problem"
        );
        assert_eq!(counters.into_stats(0, 0, 0).disconnected_slow, 1);
    }

    /// A socket that has gone ends the connection, but nobody is slow: the
    /// number an operator watches for client failures must not move.
    #[tokio::test]
    async fn a_closed_socket_ends_the_connection_without_blaming_the_client() {
        let (outbound, queued) = mpsc::channel::<Message>(1);
        drop(queued);
        let counters = Counters::default();

        assert!(send(&outbound, &frame(), &counters).is_err());
        assert_eq!(counters.into_stats(0, 0, 0).disconnected_slow, 0);
    }

    #[test]
    fn every_ending_tells_the_client_what_to_do_next() {
        assert!(Ended::TooSlow.reason().contains("cursor"));
        assert!(!Ended::Closed.reason().is_empty());
        assert!(!Ended::SessionGone.reason().is_empty());
    }
}
