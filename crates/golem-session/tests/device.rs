//! Capabilities a connected client runs: who is asked, who may answer, and
//! what lands in the journal. Real actors, no sockets.

use std::collections::VecDeque;
use std::sync::Mutex;
use std::time::Duration;

use golem_core::capabilities::DeclBuilder;
use golem_core::journal::{DecodedEvent, JournalPort, MemoryJournal};
use golem_core::model::{ModelError, ModelEvent, ModelPort, Turn};
use golem_core::protocol::{ClientFrame, Detail, Disclosure, Envelope, ServerFrame};
use golem_core::types::*;
use golem_session::tools::Tools;
use golem_session::{spawn, Config, Connection, Handle, Memory};
use tokio::sync::mpsc;

/// A model that answers from a script, then says nothing more.
struct Script(Mutex<VecDeque<Vec<ModelEvent>>>);

impl Script {
    fn new(turns: Vec<Vec<ModelEvent>>) -> Self {
        Self(Mutex::new(turns.into()))
    }

    /// Asks for a photo, then says something about it.
    fn photo_then_text() -> Self {
        Self::new(vec![
            vec![
                ModelEvent::ToolUse {
                    capability: photo(),
                    args: serde_json::json!({"lens": "back"}),
                    block: 0,
                },
                ModelEvent::End,
            ],
            vec![
                ModelEvent::Text {
                    text: "nice photo".into(),
                },
                ModelEvent::End,
            ],
        ])
    }

    /// Only talks, for a session resumed with the call already made.
    fn text() -> Self {
        Self::new(vec![vec![
            ModelEvent::Text {
                text: "got it".into(),
            },
            ModelEvent::End,
        ]])
    }
}

impl ModelPort for Script {
    fn complete(&self, _turns: &[Turn]) -> Result<Vec<ModelEvent>, ModelError> {
        Ok(self
            .0
            .lock()
            .expect("lock")
            .pop_front()
            .unwrap_or_else(|| vec![ModelEvent::End]))
    }
}

fn photo() -> CapabilityId {
    CapabilityId::new("take_photo").expect("capability name")
}

fn key() -> SessionKey {
    SessionKey::new(
        TenantId::from_raw(1),
        SubjectId::from_raw(2),
        SessionId::from_raw(3),
    )
}

fn device(route: DeviceRoute, timeout_ms: Option<u64>) -> Tools {
    let mut tools = Tools::new();
    tools
        .add_device(
            DeclBuilder::new(photo()).backgroundable(true),
            Device { route, timeout_ms },
        )
        .expect("register");
    tools
}

fn config(model: Script, tools: Tools, journal: MemoryJournal) -> Config<Script, MemoryJournal> {
    Config {
        model,
        journal,
        key: key(),
        scope: TrustedScope::resolve(key().tenant, key().subject, key().session, Vec::new(), 0),
        prompt: "be brief".into(),
        prompt_config: Default::default(),
        resolutions: None,
        tools,
        sandbox: None,
        model_budget: 64,
        cap_budget: 64,
        child_allowance: BudgetAllowance::new(0, 0),
        max_delegations: 0,
        queue_deadline: golem_session::QUEUE_DEADLINE,
        replay_turns: golem_session::REPLAY_TURNS,
        disclose: Disclosure {
            content: Class::CustomerContent,
            detail: Detail::default(),
        },
        memory: Memory::default(),
        retool: None,
        trace: Default::default(),
    }
}

/// Read past the replayed window, which ends with `HistoryBounds`, so a
/// terminal replayed from an earlier actor is not mistaken for a live one.
async fn past_seed(out: &mut mpsc::Receiver<Envelope>) {
    loop {
        let env = next(out).await;
        if matches!(env.frame, ServerFrame::HistoryBounds { .. }) {
            return;
        }
    }
}

async fn next(out: &mut mpsc::Receiver<Envelope>) -> Envelope {
    tokio::time::timeout(Duration::from_secs(5), out.recv())
        .await
        .expect("a frame within five seconds")
        .expect("the session is open")
}

/// A fresh session whose model asks for a photo.
async fn start(
    route: DeviceRoute,
    timeout_ms: Option<u64>,
) -> (Handle, mpsc::Receiver<Envelope>, MemoryJournal) {
    let journal = MemoryJournal::new();
    let (handle, mut out) = spawn(config(
        Script::photo_then_text(),
        device(route, timeout_ms),
        journal.clone(),
    ))
    .expect("spawn");
    past_seed(&mut out).await;
    (handle, out, journal)
}

/// The next error on the session's own stream.
async fn stream_error(out: &mut mpsc::Receiver<Envelope>) -> String {
    loop {
        if let ServerFrame::Error { message, .. } = next(out).await.frame {
            return message;
        }
    }
}

fn rows(journal: &MemoryJournal) -> Vec<EventBody> {
    journal
        .load(key())
        .expect("load")
        .into_iter()
        .filter_map(|d| match d {
            DecodedEvent::Known(e) => Some(e.body),
            DecodedEvent::Unknown { .. } => None,
        })
        .collect()
}

/// A connection that can take photos.
async fn phone(handle: &Handle) -> Connection {
    let connection = handle.connect().await.expect("connect");
    connection
        .frame(ClientFrame::Hello {
            device: vec![photo()],
        })
        .await
        .expect("hello");
    connection
}

async fn ask(handle: &Handle) {
    handle
        .frame(ClientFrame::Message {
            text: "take a photo".into(),
            interrupt: false,
            client_msg_id: ClientMsgId::from_raw(1),
            attachments: vec![],
        })
        .await
        .expect("message");
}

async fn addressed(connection: &mut Connection) -> Envelope {
    let env = tokio::time::timeout(Duration::from_secs(5), connection.recv())
        .await
        .expect("a frame for this connection within five seconds")
        .expect("the session is open");
    assert_eq!(env.index, 0, "an addressed frame is not a stream position");
    env
}

/// The device call this connection was asked to run.
async fn asked(connection: &mut Connection) -> EffectId {
    match addressed(connection).await.frame {
        ServerFrame::RunOnDevice {
            effect,
            capability,
            args,
        } => {
            assert_eq!(capability, photo());
            assert_eq!(args, serde_json::json!({"lens": "back"}));
            effect
        }
        other => panic!("expected RunOnDevice, got {other:?}"),
    }
}

/// The refusal this connection was sent.
async fn refused(connection: &mut Connection) -> String {
    match addressed(connection).await.frame {
        ServerFrame::Error { message, .. } => message,
        other => panic!("expected an error, got {other:?}"),
    }
}

/// Nothing is addressed to this connection for a while.
async fn quiet(connection: &mut Connection) {
    let next = tokio::time::timeout(Duration::from_millis(200), connection.recv()).await;
    assert!(next.is_err(), "expected nothing, got {next:?}");
}

fn answer(effect: &EffectId, ok: bool, result: serde_json::Value) -> ClientFrame {
    ClientFrame::EffectResult {
        effect: effect.clone(),
        ok,
        result,
    }
}

async fn until_terminal(out: &mut mpsc::Receiver<Envelope>) -> Vec<ServerFrame> {
    let mut seen = Vec::new();
    loop {
        let frame = next(out).await.frame;
        let done = matches!(frame, ServerFrame::Terminal { .. });
        seen.push(frame);
        if done {
            return seen;
        }
    }
}

/// The effect of the one tool call in the journal.
fn called(journal: &MemoryJournal) -> EffectId {
    rows(journal)
        .into_iter()
        .find_map(|body| match body {
            EventBody::ToolCall { effect, .. } => Some(effect),
            _ => None,
        })
        .expect("a tool call")
}

/// The one result row for `effect`, whichever door it came through.
fn result_for(
    journal: &MemoryJournal,
    effect: &EffectId,
) -> (&'static str, Outcome, Trust, String) {
    let found: Vec<_> = rows(journal)
        .into_iter()
        .filter_map(|body| match body {
            EventBody::CapabilityResult {
                effect: e,
                outcome,
                trust,
                payload,
                ..
            } if e == *effect => Some((
                "capability_result",
                outcome,
                trust,
                payload.as_text().unwrap_or_default().to_string(),
            )),
            EventBody::BackgroundResult {
                effect: e,
                outcome,
                trust,
                payload,
                ..
            } if e == *effect => Some((
                "background_result",
                outcome,
                trust,
                payload.as_text().unwrap_or_default().to_string(),
            )),
            _ => None,
        })
        .collect();
    assert_eq!(found.len(), 1, "exactly one result for the call: {found:?}");
    found.into_iter().next().expect("one")
}

/// A phone cannot be asked a question or run a sub agent.
#[test]
fn a_device_capability_must_be_a_plain_tool() {
    let mut tools = Tools::new();
    let refused = tools.add_device(
        DeclBuilder::new(photo()).behavior(Behavior::AsksUser),
        Device {
            route: DeviceRoute::Pinned,
            timeout_ms: None,
        },
    );
    assert!(refused.is_err(), "got {refused:?}");
}

/// A frame only a connection can send is refused without one.
#[tokio::test]
async fn hello_and_effect_result_need_a_connection() {
    let (handle, mut out, _journal) = start(DeviceRoute::Pinned, None).await;
    handle
        .frame(ClientFrame::Hello {
            device: vec![photo()],
        })
        .await
        .expect("frame");
    assert!(stream_error(&mut out).await.contains("Handle::connect"));
}

/// With nobody able to take a photo, the call is answered at once.
#[tokio::test]
async fn with_no_capable_connection_a_device_call_fails_fast() {
    let (handle, mut out, journal) = start(DeviceRoute::Pinned, None).await;
    let _laptop = handle.connect().await.expect("connect");
    ask(&handle).await;
    until_terminal(&mut out).await;
    let (door, outcome, _, text) = result_for(&journal, &called(&journal));
    assert_eq!((door, outcome), ("capability_result", Outcome::Failed));
    assert!(
        text.contains("no connected client can run take_photo"),
        "{text}"
    );
}

/// The newest capable connection is asked, and only it.
#[tokio::test]
async fn a_pinned_call_goes_to_the_newest_capable_connection_only() {
    let (handle, mut out, journal) = start(DeviceRoute::Pinned, None).await;
    let mut old = phone(&handle).await;
    let mut new = phone(&handle).await;
    let mut laptop = handle.connect().await.expect("connect");
    ask(&handle).await;

    let effect = asked(&mut new).await;
    quiet(&mut old).await;
    quiet(&mut laptop).await;
    new.frame(answer(&effect, true, serde_json::json!({"photo": "p.jpg"})))
        .await
        .expect("answer");

    let frames = until_terminal(&mut out).await;
    assert!(frames
        .iter()
        .any(|f| matches!(f, ServerFrame::ToolResult(view) if view.effect == effect)));
    let (door, outcome, trust, text) = result_for(&journal, &effect);
    assert_eq!(
        (door, outcome, trust),
        ("capability_result", Outcome::Ok, Trust::Untrusted)
    );
    assert!(text.contains("p.jpg"), "{text}");
}

/// A pinned call follows the person to their other phone.
#[tokio::test]
async fn a_pinned_call_moves_when_its_connection_drops() {
    let (handle, mut out, journal) = start(DeviceRoute::Pinned, None).await;
    let mut old = phone(&handle).await;
    let mut new = phone(&handle).await;
    ask(&handle).await;
    let effect = asked(&mut new).await;

    drop(new);
    assert_eq!(asked(&mut old).await, effect, "the same call, moved");
    old.frame(answer(&effect, true, serde_json::json!("p.jpg")))
        .await
        .expect("answer");
    until_terminal(&mut out).await;
    assert_eq!(result_for(&journal, &effect).1, Outcome::Ok);
}

/// A phone that connects later does not take a call another phone holds.
#[tokio::test]
async fn a_newcomer_does_not_take_over_a_pinned_call() {
    let (handle, mut out, journal) = start(DeviceRoute::Pinned, None).await;
    let mut first = phone(&handle).await;
    ask(&handle).await;
    let effect = asked(&mut first).await;

    let mut later = phone(&handle).await;
    quiet(&mut later).await;
    later
        .frame(answer(&effect, true, serde_json::json!("not mine")))
        .await
        .expect("answer");
    assert!(refused(&mut later)
        .await
        .contains("this connection was not asked to run take_photo"));

    first
        .frame(answer(&effect, true, serde_json::json!("p.jpg")))
        .await
        .expect("answer");
    until_terminal(&mut out).await;
    assert!(result_for(&journal, &effect).3.contains("p.jpg"));
}

/// Fan-out asks everyone who can; the first answer wins.
#[tokio::test]
async fn fan_out_asks_every_capable_connection_and_the_first_answer_wins() {
    let (handle, mut out, journal) = start(DeviceRoute::FanOut, None).await;
    let mut a = phone(&handle).await;
    let mut b = phone(&handle).await;
    let mut laptop = handle.connect().await.expect("connect");
    ask(&handle).await;

    let effect = asked(&mut a).await;
    assert_eq!(asked(&mut b).await, effect);
    quiet(&mut laptop).await;

    laptop
        .frame(answer(&effect, true, serde_json::json!("from a laptop")))
        .await
        .expect("answer");
    assert!(refused(&mut laptop)
        .await
        .contains("this connection did not list take_photo in its hello"));

    a.frame(answer(&effect, true, serde_json::json!("from a")))
        .await
        .expect("answer");
    b.frame(answer(&effect, true, serde_json::json!("from b")))
        .await
        .expect("answer");
    assert!(refused(&mut b)
        .await
        .contains("no call is open for that effect"));

    until_terminal(&mut out).await;
    assert!(result_for(&journal, &effect).3.contains("from a"));
}

/// A device cannot answer for a server tool, or for a call that never was.
#[tokio::test]
async fn an_answer_for_anything_but_an_open_device_call_is_refused() {
    let mut tools = device(DeviceRoute::Pinned, None);
    tools
        .add_text("search", |_| async {
            tokio::time::sleep(Duration::from_millis(300)).await;
            "found it".to_string()
        })
        .expect("register");
    let model = Script::new(vec![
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
                text: "done".into(),
            },
            ModelEvent::End,
        ],
    ]);
    let (handle, mut out) = spawn(config(model, tools, MemoryJournal::new())).expect("spawn");
    past_seed(&mut out).await;
    let mut connection = phone(&handle).await;
    ask(&handle).await;

    let search = loop {
        if let ServerFrame::ToolStarted { effect, .. } = next(&mut out).await.frame {
            break effect;
        }
    };
    connection
        .frame(answer(&search, true, serde_json::json!("hijack")))
        .await
        .expect("answer");
    assert!(refused(&mut connection)
        .await
        .contains("search is not run on a device"));

    let never = EffectId::new(
        key().session,
        EpochId::INITIAL,
        Seq::from_raw(999),
        EffectPath::root(0),
    );
    connection
        .frame(answer(&never, true, serde_json::json!("?")))
        .await
        .expect("answer");
    assert!(refused(&mut connection)
        .await
        .contains("no call is open for that effect"));
    until_terminal(&mut out).await;
}

/// A phone that never answers costs the call, not the turn.
#[tokio::test]
async fn a_device_call_that_nobody_answers_times_out() {
    let (handle, mut out, journal) = start(DeviceRoute::Pinned, Some(100)).await;
    let mut connection = phone(&handle).await;
    ask(&handle).await;
    let effect = asked(&mut connection).await;

    until_terminal(&mut out).await;
    let (door, outcome, _, text) = result_for(&journal, &effect);
    assert_eq!((door, outcome), ("capability_result", Outcome::Failed));
    assert!(
        text.contains("no device answered take_photo within 100 ms"),
        "{text}"
    );

    connection
        .frame(answer(&effect, true, serde_json::json!("too late")))
        .await
        .expect("answer");
    assert!(refused(&mut connection)
        .await
        .contains("no call is open for that effect"));
}

/// A cancel does not wait on a phone that may never answer.
#[tokio::test]
async fn a_cancel_answers_a_foreground_device_call_and_the_turn_ends() {
    let (handle, mut out, journal) = start(DeviceRoute::Pinned, None).await;
    let mut connection = phone(&handle).await;
    ask(&handle).await;
    let effect = asked(&mut connection).await;

    handle
        .frame(ClientFrame::Cancel {
            client_msg_id: ClientMsgId::from_raw(2),
        })
        .await
        .expect("cancel");
    let frames = until_terminal(&mut out).await;
    assert!(
        matches!(
            frames.last(),
            Some(ServerFrame::Terminal {
                disposition: Terminal::Abandoned {
                    cause: AbandonCause::Cancelled
                },
                ..
            })
        ),
        "{frames:?}"
    );
    let (_, outcome, _, text) = result_for(&journal, &effect);
    assert_eq!(outcome, Outcome::Failed);
    assert!(
        text.contains("cancelled before a device answered"),
        "{text}"
    );

    connection
        .frame(answer(&effect, true, serde_json::json!("too late")))
        .await
        .expect("answer");
    assert!(refused(&mut connection)
        .await
        .contains("no call is open for that effect"));
}

/// Backgrounding stops the turn waiting; the phone still answers later.
#[tokio::test]
async fn a_backgrounded_device_call_lands_as_a_background_result() {
    let (handle, mut out, journal) = start(DeviceRoute::Pinned, None).await;
    let mut connection = phone(&handle).await;
    ask(&handle).await;
    let effect = asked(&mut connection).await;

    handle
        .frame(ClientFrame::BackgroundTool {
            effect: effect.clone(),
            client_msg_id: ClientMsgId::from_raw(2),
        })
        .await
        .expect("background");
    until_terminal(&mut out).await;

    connection
        .frame(answer(&effect, true, serde_json::json!("late.jpg")))
        .await
        .expect("answer");
    until_terminal(&mut out).await;
    let (door, outcome, trust, text) = result_for(&journal, &effect);
    assert_eq!(
        (door, outcome, trust),
        ("background_result", Outcome::Ok, Trust::Untrusted)
    );
    assert!(text.contains("late.jpg"), "{text}");
}

/// After a restart the call is asked again, not failed for want of a
/// phone that has not reconnected yet.
#[tokio::test]
async fn a_restart_asks_the_device_again() {
    let journal = MemoryJournal::new();
    let (handle, mut out) = spawn(config(
        Script::photo_then_text(),
        device(DeviceRoute::Pinned, None),
        journal.clone(),
    ))
    .expect("spawn");
    past_seed(&mut out).await;
    let mut first = phone(&handle).await;
    ask(&handle).await;
    let effect = asked(&mut first).await;
    drop((first, handle, out));

    let (handle, mut out) = spawn(config(
        Script::text(),
        device(DeviceRoute::Pinned, None),
        journal.clone(),
    ))
    .expect("respawn");
    past_seed(&mut out).await;
    assert_eq!(
        handle.snapshot().await.expect("snapshot").waiting.len(),
        1,
        "still open, not failed fast"
    );
    assert!(!rows(&journal)
        .iter()
        .any(|b| matches!(b, EventBody::CapabilityResult { .. })));

    let mut again = phone(&handle).await;
    assert_eq!(
        asked(&mut again).await,
        effect,
        "the same call, asked again"
    );
    again
        .frame(answer(&effect, true, serde_json::json!("p.jpg")))
        .await
        .expect("answer");
    until_terminal(&mut out).await;
    let (door, outcome, trust, _) = result_for(&journal, &effect);
    assert_eq!(
        (door, outcome, trust),
        ("capability_result", Outcome::Ok, Trust::Untrusted)
    );
}

/// A call backgrounded before the restart is still backgrounded after it.
#[tokio::test]
async fn a_restart_keeps_a_backgrounded_device_call_backgrounded() {
    let journal = MemoryJournal::new();
    let (handle, mut out) = spawn(config(
        Script::photo_then_text(),
        device(DeviceRoute::Pinned, None),
        journal.clone(),
    ))
    .expect("spawn");
    past_seed(&mut out).await;
    let mut first = phone(&handle).await;
    ask(&handle).await;
    let effect = asked(&mut first).await;
    handle
        .frame(ClientFrame::BackgroundTool {
            effect: effect.clone(),
            client_msg_id: ClientMsgId::from_raw(2),
        })
        .await
        .expect("background");
    until_terminal(&mut out).await;
    drop((first, handle, out));

    let (handle, mut out) = spawn(config(
        Script::text(),
        device(DeviceRoute::Pinned, None),
        journal.clone(),
    ))
    .expect("respawn");
    past_seed(&mut out).await;
    let mut again = phone(&handle).await;
    assert_eq!(asked(&mut again).await, effect);
    again
        .frame(answer(&effect, true, serde_json::json!("late.jpg")))
        .await
        .expect("answer");
    until_terminal(&mut out).await;

    assert_eq!(result_for(&journal, &effect).0, "background_result");
    assert_eq!(handle.snapshot().await.expect("snapshot").foreground, 0);
}

/// Backgrounding stops the turn waiting, not the call's clock.
#[tokio::test]
async fn a_backgrounded_device_call_still_times_out() {
    let (handle, mut out, journal) = start(DeviceRoute::Pinned, Some(100)).await;
    let mut connection = phone(&handle).await;
    ask(&handle).await;
    let effect = asked(&mut connection).await;

    handle
        .frame(ClientFrame::BackgroundTool {
            effect: effect.clone(),
            client_msg_id: ClientMsgId::from_raw(2),
        })
        .await
        .expect("background");
    until_terminal(&mut out).await;

    // The timed-out result lands at rest and starts a run of its own.
    until_terminal(&mut out).await;
    let (door, outcome, _, text) = result_for(&journal, &effect);
    assert_eq!((door, outcome), ("background_result", Outcome::Failed));
    assert!(
        text.contains("no device answered take_photo within 100 ms"),
        "{text}"
    );

    connection
        .frame(answer(&effect, true, serde_json::json!("too late")))
        .await
        .expect("answer");
    assert!(refused(&mut connection)
        .await
        .contains("no call is open for that effect"));
}

/// A device failure is untrusted operational text and the turn still closes.
#[tokio::test]
async fn a_failed_device_answer_reaches_the_model_as_a_tool_error() {
    let (handle, mut out, journal) = start(DeviceRoute::Pinned, None).await;
    let mut connection = phone(&handle).await;
    ask(&handle).await;
    let effect = asked(&mut connection).await;

    connection
        .frame(answer(&effect, false, serde_json::json!("lens covered")))
        .await
        .expect("answer");
    until_terminal(&mut out).await;

    let (door, outcome, trust, text) = result_for(&journal, &effect);
    assert_eq!(
        (door, outcome, trust),
        ("capability_result", Outcome::Failed, Trust::Untrusted)
    );
    assert!(text.contains("lens covered"), "{text}");
}

/// Cancel ends the drain, not a call the user already backgrounded.
#[tokio::test]
async fn a_cancel_leaves_a_backgrounded_device_call_open() {
    let (handle, mut out, journal) = start(DeviceRoute::Pinned, None).await;
    let mut connection = phone(&handle).await;
    ask(&handle).await;
    let effect = asked(&mut connection).await;

    handle
        .frame(ClientFrame::BackgroundTool {
            effect: effect.clone(),
            client_msg_id: ClientMsgId::from_raw(2),
        })
        .await
        .expect("background");
    until_terminal(&mut out).await;

    handle
        .frame(ClientFrame::Cancel {
            client_msg_id: ClientMsgId::from_raw(3),
        })
        .await
        .expect("cancel");

    // The snapshot is answered after the cancel, so the journal read below
    // sees what the cancel did.
    assert_eq!(
        handle.snapshot().await.expect("snapshot").waiting.len(),
        1,
        "still waiting on the backgrounded call"
    );
    assert!(
        !rows(&journal).iter().any(|body| matches!(
            body,
            EventBody::CapabilityResult { effect: e, .. } | EventBody::BackgroundResult {
                effect: e,
                ..
            } if *e == effect
        )),
        "backgrounded call still open"
    );

    connection
        .frame(answer(&effect, true, serde_json::json!("p.jpg")))
        .await
        .expect("answer");
    until_terminal(&mut out).await;
    let (door, outcome, trust, _) = result_for(&journal, &effect);
    assert_eq!(
        (door, outcome, trust),
        ("background_result", Outcome::Ok, Trust::Untrusted)
    );
}

fn photo_use(block: u32) -> ModelEvent {
    ModelEvent::ToolUse {
        capability: photo(),
        args: serde_json::json!({"lens": "back"}),
        block,
    }
}

/// A connection found unreachable while routing one call loses every call
/// pinned to it, not only that one.
#[tokio::test]
async fn a_lost_connection_gives_up_every_call_pinned_to_it() {
    let journal = MemoryJournal::new();
    let text = || vec![ModelEvent::Text { text: "ok".into() }, ModelEvent::End];
    let (handle, mut out) = spawn(config(
        Script::new(vec![
            vec![photo_use(0), ModelEvent::End],
            text(),
            // Other args, or the open first call makes this a duplicate.
            vec![
                ModelEvent::ToolUse {
                    capability: photo(),
                    args: serde_json::json!({"lens": "front"}),
                    block: 0,
                },
                ModelEvent::End,
            ],
            text(),
        ]),
        device(DeviceRoute::Pinned, None),
        journal.clone(),
    ))
    .expect("spawn");
    past_seed(&mut out).await;
    let mut older = phone(&handle).await;
    let mut newer = phone(&handle).await;
    ask(&handle).await;
    let first = asked(&mut newer).await;
    handle
        .frame(ClientFrame::BackgroundTool {
            effect: first.clone(),
            client_msg_id: ClientMsgId::from_raw(2),
        })
        .await
        .expect("background");
    until_terminal(&mut out).await;

    // Fill the newer connection's addressed queue (32 frames) with refusals
    // it never reads, so the next call sent to it cannot be delivered.
    let stranger = EffectId::new(
        key().session,
        EpochId::INITIAL,
        Seq::from_raw(999),
        EffectPath::root(0),
    );
    for _ in 0..32 {
        newer
            .frame(answer(&stranger, true, serde_json::json!("?")))
            .await
            .expect("answer");
    }
    handle
        .frame(ClientFrame::Message {
            text: "another".into(),
            interrupt: false,
            client_msg_id: ClientMsgId::from_raw(3),
            attachments: vec![],
        })
        .await
        .expect("message");

    let mut moved = Vec::new();
    for _ in 0..2 {
        match addressed(&mut older).await.frame {
            ServerFrame::RunOnDevice { effect, .. } => moved.push(effect),
            other => panic!("expected RunOnDevice, got {other:?}"),
        }
    }
    assert!(
        moved.contains(&first),
        "the backgrounded call moved too: {moved:?}"
    );
    assert_ne!(moved[0], moved[1], "and the new one: {moved:?}");
}

/// An answer waiting behind an earlier block is still an answer: a
/// connection that arrives meanwhile is not asked.
#[tokio::test]
async fn a_call_answered_but_not_yet_journaled_is_not_asked_again() {
    let journal = MemoryJournal::new();
    let mut tools = device(DeviceRoute::FanOut, None);
    tools
        .add_text("search", |_| async {
            tokio::time::sleep(Duration::from_secs(1)).await;
            "found it".to_string()
        })
        .expect("register");
    let (handle, mut out) = spawn(config(
        Script::new(vec![
            vec![
                ModelEvent::ToolUse {
                    capability: CapabilityId::Search,
                    args: serde_json::json!({}),
                    block: 0,
                },
                photo_use(1),
                ModelEvent::End,
            ],
            vec![ModelEvent::Text { text: "ok".into() }, ModelEvent::End],
        ]),
        tools,
        journal.clone(),
    ))
    .expect("spawn");
    past_seed(&mut out).await;
    let mut first = phone(&handle).await;
    ask(&handle).await;
    let effect = asked(&mut first).await;
    first
        .frame(answer(&effect, true, serde_json::json!("p.jpg")))
        .await
        .expect("answer");

    let mut later = phone(&handle).await;
    quiet(&mut later).await;

    until_terminal(&mut out).await;
    assert_eq!(result_for(&journal, &effect).1, Outcome::Ok);
}

/// A process that journaled a cancel and died before failing the device
/// call the drain was waiting on: the next one fails it, and the turn ends.
#[tokio::test]
async fn a_restart_mid_cancel_fails_the_device_call_it_reopens() {
    let journal = MemoryJournal::new();
    let (handle, mut out) = spawn(config(
        Script::photo_then_text(),
        device(DeviceRoute::Pinned, None),
        journal.clone(),
    ))
    .expect("spawn");
    past_seed(&mut out).await;
    let mut first = phone(&handle).await;
    ask(&handle).await;
    let effect = asked(&mut first).await;
    drop((first, handle, out));
    journal
        .append_input(JournalEvent {
            event_id: EventId::from_raw(1_000_000),
            key: key(),
            seq: Seq::ZERO,
            epoch: EpochId::INITIAL,
            fence: None,
            injected_at_boundary: None,
            timestamp_ms: None,
            body: EventBody::Cancel {
                client_msg_id: ClientMsgId::from_raw(2),
            },
        })
        .expect("append");

    let (_handle, mut out) = spawn(config(
        Script::text(),
        device(DeviceRoute::Pinned, None),
        journal.clone(),
    ))
    .expect("respawn");
    let frames = until_terminal(&mut out).await;
    assert!(
        matches!(
            frames.last(),
            Some(ServerFrame::Terminal {
                disposition: Terminal::Abandoned {
                    cause: AbandonCause::Cancelled
                },
                ..
            })
        ),
        "{frames:?}"
    );
    let (_, outcome, _, text) = result_for(&journal, &effect);
    assert_eq!(outcome, Outcome::Failed);
    assert!(
        text.contains("cancelled before a device answered"),
        "{text}"
    );
}
