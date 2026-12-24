//! What the scenes run on: a scripted model, a session, and readers for what
//! the session sends and what it journals. Only the model is fake.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{anyhow, Context};
use golem::journal::{DecodedEvent, JournalPort, MemoryJournal};
use golem::model::{ModelError, ModelEvent, ModelPort, Role, Turn};
use golem::protocol::{ClientFrame, Disclosure, Envelope, ServerFrame};
use golem::session::tools::Tools;
use golem::session::{spawn, Config, Handle, Memory, QUEUE_DEADLINE};
use golem::types::{
    BudgetAllowance, CapabilityId, Class, ClientMsgId, EpochId, EventBody, EventId, EventSource,
    JournalEvent, Payload, Seq, SessionId, SessionKey, SubjectId, TenantId, TrustedScope,
};
use serde_json::Value;
use tokio::sync::mpsc::Receiver;

/// One model turn.
pub enum Step {
    /// Call a tool.
    Call(&'static str, Value),
    /// Answer in words, which ends the turn.
    Reply(&'static str),
}

/// The model: the next step on every call, whatever it was told.
pub struct Script {
    turns: Vec<Vec<ModelEvent>>,
    next: Mutex<usize>,
    /// Last user-turn text seen on each `complete`, for steering assertions.
    pub seen: Arc<Mutex<Vec<String>>>,
}

impl Script {
    pub fn new(steps: impl IntoIterator<Item = Step>) -> Self {
        let turns = steps
            .into_iter()
            .map(|step| match step {
                Step::Call(tool, args) => vec![
                    ModelEvent::ToolUse {
                        capability: CapabilityId::from_static(tool),
                        args,
                        block: 0,
                    },
                    ModelEvent::End,
                ],
                Step::Reply(text) => vec![
                    ModelEvent::Text {
                        text: text.to_string(),
                    },
                    ModelEvent::End,
                ],
            })
            .collect();
        Self {
            turns,
            next: Mutex::new(0),
            seen: Arc::new(Mutex::new(Vec::new())),
        }
    }
}

impl ModelPort for Script {
    fn complete(&self, turns: &[Turn]) -> Result<Vec<ModelEvent>, ModelError> {
        if let Ok(mut seen) = self.seen.lock() {
            if let Some(user) = turns.iter().rev().find(|t| t.role == Role::User) {
                seen.push(user.text.clone());
            }
        }
        let mut n = self
            .next
            .lock()
            .map_err(|_| ModelError::Unavailable("poisoned".into()))?;
        let turn = self.turns.get(*n).cloned();
        *n += 1;
        Ok(turn.unwrap_or_else(|| vec![ModelEvent::End]))
    }
}

pub fn slow_search(delay: Duration) -> Tools {
    let mut tools = Tools::new();
    tools
        .add_text("search", move |_| {
            let delay = delay;
            async move {
                tokio::time::sleep(delay).await;
                "a hit".to_string()
            }
        })
        .expect("register search");
    tools
}

pub fn instant_search() -> Tools {
    let mut tools = Tools::new();
    tools
        .add_text("search", |_| async { "a hit".to_string() })
        .expect("register search");
    tools
}

pub fn key(subject: u128, session: u128) -> SessionKey {
    SessionKey::new(
        TenantId::from_raw(1),
        SubjectId::from_raw(subject),
        SessionId::from_raw(session),
    )
}

pub fn config(
    model: Script,
    tools: Tools,
    journal: MemoryJournal,
    key: SessionKey,
) -> Config<Script, MemoryJournal> {
    Config {
        model,
        journal,
        key,
        scope: TrustedScope::resolve(key.tenant, key.subject, key.session, Vec::new(), 0),
        prompt: "You are a scripted example agent.".to_string(),
        prompt_config: Default::default(),
        resolutions: None,
        tools,
        sandbox: None,
        model_budget: 32,
        cap_budget: 64,
        child_allowance: BudgetAllowance::new(0, 0),
        max_delegations: 0,
        queue_deadline: QUEUE_DEADLINE,
        replay_turns: 0,
        disclose: Disclosure::default(),
        memory: Memory::default(),
        retool: None,
        trace: Default::default(),
    }
}

pub fn start(
    config: Config<Script, MemoryJournal>,
) -> anyhow::Result<(Handle, Receiver<Envelope>)> {
    spawn(config)
}

pub fn message(text: &str, id: u128) -> ClientFrame {
    ClientFrame::Message {
        text: text.to_string(),
        interrupt: false,
        client_msg_id: ClientMsgId::from_raw(id),
        attachments: vec![],
    }
}

pub fn cancel(id: u128) -> ClientFrame {
    ClientFrame::Cancel {
        client_msg_id: ClientMsgId::from_raw(id),
    }
}

/// Write one journal row the way the actor would, without an actor.
pub fn row(key: SessionKey, id: u128, body: EventBody) -> JournalEvent {
    JournalEvent {
        event_id: EventId::from_raw(id),
        key,
        seq: Seq::ZERO,
        epoch: EpochId::INITIAL,
        fence: None,
        injected_at_boundary: None,
        timestamp_ms: None,
        body,
    }
}

pub fn said(text: &str, id: u128) -> EventBody {
    EventBody::UserMessage {
        text: Payload::inline_text(text, Class::CustomerContent),
        interrupt: false,
        client_msg_id: ClientMsgId::from_raw(id),
        source: EventSource::Transport,
        attachments: vec![],
    }
}

/// Every frame up to and including the next terminal.
pub async fn until_terminal(out: &mut Receiver<Envelope>) -> anyhow::Result<Vec<ServerFrame>> {
    let mut seen = Vec::new();
    loop {
        let envelope = tokio::time::timeout(Duration::from_secs(30), out.recv())
            .await
            .context("no terminal within 30s")?
            .ok_or_else(|| anyhow!("the session closed before a terminal"))?;
        let done = matches!(envelope.frame, ServerFrame::Terminal { .. });
        seen.push(envelope.frame);
        if done {
            return Ok(seen);
        }
    }
}

/// The journal's event kinds for one session, in order.
pub fn kinds(journal: &MemoryJournal, key: SessionKey) -> anyhow::Result<Vec<&'static str>> {
    Ok(bodies(journal, key)?
        .iter()
        .map(EventBody::kind_name)
        .collect())
}

pub fn bodies(journal: &MemoryJournal, key: SessionKey) -> anyhow::Result<Vec<EventBody>> {
    Ok(journal
        .load(key)?
        .into_iter()
        .filter_map(|row| match row {
            DecodedEvent::Known(e) => Some(e.body),
            DecodedEvent::Unknown { .. } => None,
        })
        .collect())
}
