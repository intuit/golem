//! What the scenes run on: a scripted model, a session, and readers for what
//! the session sends and what it journals. Only the model is fake.

use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use anyhow::{anyhow, Context};
use golem::executor::ScriptPort;
use golem::journal::{DecodedEvent, JournalPort, MemoryJournal};
use golem::model::{ModelError, ModelEvent, ModelPort, Turn};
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
    #[allow(dead_code)]
    Reply(&'static str),
}

/// The model: the next step on every call, whatever it was told.
pub struct Script {
    turns: Vec<Vec<ModelEvent>>,
    next: Mutex<usize>,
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
        }
    }
}

impl ModelPort for Script {
    fn complete(&self, _turns: &[Turn]) -> Result<Vec<ModelEvent>, ModelError> {
        let mut n = self
            .next
            .lock()
            .map_err(|_| ModelError::Unavailable("poisoned".into()))?;
        let turn = self.turns.get(*n).cloned();
        *n += 1;
        Ok(turn.unwrap_or_else(|| vec![ModelEvent::End]))
    }
}

static SANDBOX: OnceLock<anyhow::Result<Arc<dyn ScriptPort>>> = OnceLock::new();

pub fn sandbox() -> anyhow::Result<Arc<dyn ScriptPort>> {
    match SANDBOX.get_or_init(|| {
        let guest = golem::script::guest_path();
        anyhow::ensure!(
            guest.exists(),
            "{} is missing: run `scripts/build-guest.sh` (needs uvx)",
            guest.display()
        );
        golem::script::load()
            .ok_or_else(|| anyhow::anyhow!("the guest at {} would not load", guest.display()))
    }) {
        Ok(port) => Ok(Arc::clone(port)),
        Err(e) => Err(anyhow::anyhow!("{e}")),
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
