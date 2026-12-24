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
    BudgetAllowance, CapabilityId, ClientMsgId, EventBody, SessionId, SessionKey, SubjectId,
    TenantId, TrustedScope,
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
#[derive(Clone)]
pub struct Script {
    inner: Arc<ScriptInner>,
}

struct ScriptInner {
    turns: Vec<Vec<ModelEvent>>,
    next: Mutex<usize>,
    /// Last user-turn text seen on each `complete`, for steering assertions.
    seen: Arc<Mutex<Vec<String>>>,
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
            inner: Arc::new(ScriptInner {
                turns,
                next: Mutex::new(0),
                seen: Arc::new(Mutex::new(Vec::new())),
            }),
        }
    }

    /// Prompt texts recorded on each `complete` (shared across clones).
    pub fn seen(&self) -> Arc<Mutex<Vec<String>>> {
        self.inner.seen.clone()
    }
}

impl ModelPort for Script {
    fn complete(&self, turns: &[Turn]) -> Result<Vec<ModelEvent>, ModelError> {
        if let Ok(mut seen) = self.inner.seen.lock() {
            for t in turns {
                if t.role == Role::User && !t.text.is_empty() {
                    seen.push(t.text.clone());
                }
            }
        }
        let mut n = self
            .inner
            .next
            .lock()
            .map_err(|_| ModelError::Unavailable("poisoned".into()))?;
        let turn = self.inner.turns.get(*n).cloned();
        *n += 1;
        Ok(turn.unwrap_or_else(|| vec![ModelEvent::End]))
    }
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
        child_allowance: BudgetAllowance::new(8, 16),
        max_delegations: 2,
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

/// Read frames until a named tool starts; returns its effect id.
pub async fn until_tool_started(
    out: &mut Receiver<Envelope>,
    tool: &'static str,
) -> anyhow::Result<golem::types::EffectId> {
    let want = CapabilityId::from_static(tool);
    loop {
        let envelope = tokio::time::timeout(Duration::from_secs(30), out.recv())
            .await
            .context("no frame within 30s")?
            .ok_or_else(|| anyhow!("the session closed before {tool} started"))?;
        if let ServerFrame::ToolStarted { capability, effect } = envelope.frame {
            if capability == want {
                return Ok(effect);
            }
        }
    }
}

/// Every frame up to and including a final achieved or abandoned terminal.
pub async fn until_finished(out: &mut Receiver<Envelope>) -> anyhow::Result<Vec<ServerFrame>> {
    let mut seen = Vec::new();
    loop {
        let envelope = tokio::time::timeout(Duration::from_secs(30), out.recv())
            .await
            .context("no terminal within 30s")?
            .ok_or_else(|| anyhow!("the session closed before a terminal"))?;
        let stop = matches!(
            envelope.frame,
            ServerFrame::Terminal {
                disposition: golem::types::Terminal::Achieved
                    | golem::types::Terminal::Abandoned { .. },
                ..
            }
        );
        seen.push(envelope.frame);
        if stop {
            return Ok(seen);
        }
    }
}

/// Every frame up to and including the next terminal (any disposition).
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
