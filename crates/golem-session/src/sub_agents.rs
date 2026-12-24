//! The sub agents one session started.
//!
//! Shared by that session's `delegate` calls, which write it, its
//! supervision tools, which read and act on it, and its actor, which
//! cascades a cancel through it. Never shared across sessions: a session
//! agent can see and steer only what it delegated. Keyed by the
//! [`ChildHint`](golem_core::types::ChildHint) the actor mints per
//! delegation, which is also the id the model uses — a small number a model
//! cannot usefully truncate.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Instant;

use golem_core::protocol::ClientFrame;
use golem_core::types::{
    CapabilityId, ClientMsgId, EffectId, EventId, FlowLabel, IdempotencyKey, Outcome, SessionKey,
    Terminal,
};

use crate::handle::Handle;
use crate::supervise::Words;

/// How much of a sub agent's own text `check_sub_agent` shows.
pub(crate) const SAID_TAIL: usize = 1_500;

/// Where a sub agent is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Phase {
    Running,
    /// Suspended on `ask_parent`; a steer is the answer.
    Asking,
    Ended(Terminal),
    GaveUp(String),
    /// Its frames stopped with no terminal.
    Lost,
}

impl Phase {
    /// Whether it can still be sent anything.
    pub(crate) fn live(&self) -> bool {
        matches!(self, Self::Running | Self::Asking)
    }

    pub(crate) fn label(&self) -> String {
        match self {
            Self::Running => "running".to_string(),
            Self::Asking => "waiting on your answer".to_string(),
            Self::Ended(terminal) => format!("ended ({terminal:?})"),
            Self::GaveUp(reason) => format!("gave up: {reason}"),
            Self::Lost => "lost: it stopped without a final state".to_string(),
        }
    }
}

/// One call a sub agent made. Never its payload.
#[derive(Clone, Debug)]
pub(crate) struct Call {
    pub capability: CapabilityId,
    pub outcome: Outcome,
    /// The child journal's `capability_result` row, which `read_sub_agent`
    /// loads on request.
    pub result_event: EventId,
}

#[derive(Clone)]
pub(crate) struct Entry {
    /// `None` once it has ended: nothing may be sent to it.
    pub handle: Option<Handle>,
    pub key: SessionKey,
    /// The parent's `delegate` effect. Ids for messages sent on its behalf
    /// derive from it, so they cannot collide with the task's.
    pub effect: EffectId,
    pub sent: u32,
    pub task: String,
    /// Set when the delegation offered more than one profile.
    pub profile: Option<String>,
    pub model: String,
    /// Whether any of its hands meets the untrusted-control rule. A tainted
    /// session agent may not steer it, for the same reason it may not delegate
    /// any such capability.
    pub writes: bool,
    pub phase: Phase,
    pub model_calls: u32,
    pub allowance: u32,
    pub ledger: Vec<Call>,
    pub said: String,
    pub question: Option<String>,
    pub questions: u32,
    /// Last known; a live sub agent is asked through its handle instead.
    pub flow: FlowLabel,
    pub started: Instant,
    /// When it last did something, as its `delegate` call last saw.
    pub last_activity: Instant,
    /// Calls it has started and not had back, with when each started.
    pub waiting_on: Vec<(CapabilityId, Instant)>,
    /// Rung to end it while it waits on its question; its `delegate` call
    /// is what listens.
    pub stop: Arc<tokio::sync::Notify>,
}

impl Entry {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        handle: Handle,
        key: SessionKey,
        effect: EffectId,
        task: String,
        model: String,
        writes: bool,
        allowance: u32,
        profile: Option<String>,
    ) -> Self {
        let now = Instant::now();
        Self {
            handle: Some(handle),
            key,
            effect,
            sent: 0,
            task,
            profile,
            model,
            writes,
            phase: Phase::Running,
            model_calls: 0,
            allowance,
            ledger: Vec::new(),
            said: String::new(),
            question: None,
            questions: 0,
            flow: FlowLabel::default(),
            started: now,
            last_activity: now,
            waiting_on: Vec::new(),
            stop: Arc::default(),
        }
    }
}

/// A child-side message id for the `n`th message sent on behalf of `effect`.
pub(crate) fn msg_id(effect: &EffectId, n: u32) -> ClientMsgId {
    let digest = IdempotencyKey::from_effect(effect).digest();
    let mut high = [0u8; 16];
    high.copy_from_slice(&digest[..16]);
    ClientMsgId::from_raw(u128::from_be_bytes(high) ^ u128::from(n))
}

/// One session's sub agents, and the root's words for supervising them.
#[derive(Clone)]
pub(crate) struct SubAgents {
    entries: Arc<Mutex<BTreeMap<u128, Entry>>>,
    words: Arc<Words>,
}

impl SubAgents {
    pub(crate) fn new(words: Words) -> Self {
        Self {
            entries: Arc::default(),
            words: Arc::new(words),
        }
    }

    pub(crate) fn words(&self) -> &Words {
        &self.words
    }

    fn lock(&self) -> MutexGuard<'_, BTreeMap<u128, Entry>> {
        self.entries.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(crate) fn insert(&self, id: u128, entry: Entry) {
        self.lock().insert(id, entry);
    }

    pub(crate) fn get(&self, id: u128) -> Option<Entry> {
        self.lock().get(&id).cloned()
    }

    pub(crate) fn all(&self) -> Vec<(u128, Entry)> {
        self.lock().iter().map(|(id, e)| (*id, e.clone())).collect()
    }

    pub(crate) fn with<R>(&self, id: u128, f: impl FnOnce(&mut Entry) -> R) -> Option<R> {
        self.lock().get_mut(&id).map(f)
    }

    /// The next id for a message sent to, or on behalf of, sub agent `id`.
    pub(crate) fn next_msg(&self, id: u128) -> Option<ClientMsgId> {
        self.with(id, |e| {
            e.sent += 1;
            msg_id(&e.effect, e.sent)
        })
    }

    /// Ask sub agent `id` to stop.
    ///
    /// One waiting on its question is idle, and a session refuses a cancel
    /// while idle, so its `delegate` call is rung instead and ends it. A
    /// cancel sent during a model call is read when that call returns.
    pub(crate) async fn stop(&self, id: u128) -> Result<(), String> {
        let e = self
            .get(id)
            .ok_or_else(|| format!("no sub agent {id} in this session"))?;
        let Some(handle) = e.handle.filter(|_| e.phase.live()) else {
            return Err(format!(
                "sub agent {id} is not running: {}",
                e.phase.label()
            ));
        };
        if e.phase == Phase::Asking {
            e.stop.notify_one();
            return Ok(());
        }
        let unsent = || format!("sub agent {id} finished before the cancel arrived");
        let msg = self.next_msg(id).ok_or_else(unsent)?;
        handle
            .frame(ClientFrame::Cancel { client_msg_id: msg })
            .await
            .map_err(|_| unsent())
    }

    /// Stop every sub agent still running.
    pub(crate) async fn stop_all(&self) {
        for (id, e) in self.all() {
            if e.phase.live() {
                let _ = self.stop(id).await;
            }
        }
    }
}
