//! The session agent's view into its sub agents, and its controls.
//!
//! [`install`] registers `delegate` together with every tool here, so a root
//! that delegates always has the controls too. The words are the root's: a
//! library that shipped tool descriptions would be choosing a voice for
//! every future caller, the same rule [`crate::delegate::Prose`] follows.

use golem_core::capabilities::{pack_delegation, DeclBuilder};
use golem_core::journal::JournalPort;
use golem_core::types::{CapabilityId, CapabilityResult, FlowLabel, Outcome, Payload, Trust};
use std::time::Duration;

use crate::delegate::read_text;
use crate::delegate::{self, Delegation};
use crate::handle::Handle;
use crate::sub_agents::{Phase, SubAgents, SAID_TAIL};
use crate::tools::{AsyncCall, Tools};

/// See every sub agent this session started.
pub const LIST: CapabilityId = CapabilityId::from_static("list_sub_agents");
/// See one sub agent now.
pub const CHECK: CapabilityId = CapabilityId::from_static("check_sub_agent");
/// Read one of its results, or its own words, in full.
pub const READ: CapabilityId = CapabilityId::from_static("read_sub_agent");
/// Send it a message, or answer its question.
pub const STEER: CapabilityId = CapabilityId::from_static("steer_sub_agent");
/// Stop it.
pub const CANCEL: CapabilityId = CapabilityId::from_static("cancel_sub_agent");
/// A sub agent's question to the session agent.
pub const ASK_PARENT: CapabilityId = CapabilityId::from_static("ask_parent");
/// A sub agent stopping itself, with a reason.
pub const GIVE_UP: CapabilityId = CapabilityId::from_static("give_up");

/// The session agent's tools. None may be handed to a sub agent: it would
/// read and steer its own siblings.
pub const SUPERVISING: [CapabilityId; 5] = [LIST, CHECK, READ, STEER, CANCEL];

/// How much `read_sub_agent` returns.
pub const READ_CAP: usize = 8_000;

/// How many times one sub agent may call `ask_parent`.
pub const MAX_QUESTIONS: u32 = 3;

/// The argument names these tools read. See [`delegate::arg`] for why they
/// are constants.
pub mod arg {
    /// Which sub agent.
    pub const ID: &str = "id";
    /// Which of its calls, numbered from 1 as `check_sub_agent` lists them.
    pub const CALL: &str = "call";
    /// What to tell it.
    pub const TEXT: &str = "text";
    /// Whether to cut in now rather than at its next step.
    pub const INTERRUPT: &str = "interrupt";
    /// A sub agent's question.
    pub const QUESTION: &str = "question";
    /// Why a sub agent is giving up.
    pub const REASON: &str = "reason";
}

/// One tool's description and its arguments' descriptions.
#[derive(Clone, Debug, Default)]
pub struct Spec {
    /// What the model is told the tool is for.
    pub description: String,
    /// Each argument, keyed by an [`arg`] (or [`delegate::arg`]) constant.
    pub args: Vec<(&'static str, String)>,
}

/// Every word supervision shows a model, in the root's voice.
#[derive(Clone, Debug, Default)]
pub struct Words {
    /// `delegate` itself.
    pub delegate: Spec,
    /// `list_sub_agents`.
    pub list: Spec,
    /// `check_sub_agent`.
    pub check: Spec,
    /// `read_sub_agent`.
    pub read: Spec,
    /// `steer_sub_agent`.
    pub steer: Spec,
    /// `cancel_sub_agent`.
    pub cancel: Spec,
    /// `ask_parent`, offered to every sub agent.
    pub ask_parent: Spec,
    /// `give_up`, offered to every sub agent.
    pub give_up: Spec,
    /// Leads the wake a question sends the session agent; the sub agent's
    /// id follows. Never followed by the question, which is the sub agent's
    /// text and is read through `check_sub_agent` under its label.
    pub asked: String,
    /// Leads a check-in wake; the id and its spend follow.
    pub check_in: String,
    /// Sent to a sub agent whose question went unanswered, or that is being
    /// cancelled while it waits.
    pub no_answer: String,
    /// The failed result of a question past [`MAX_QUESTIONS`].
    pub too_many: String,
}

impl Words {
    fn validate(&self) -> Result<(), String> {
        let specs = [
            ("delegate", &self.delegate),
            ("list_sub_agents", &self.list),
            ("check_sub_agent", &self.check),
            ("read_sub_agent", &self.read),
            ("steer_sub_agent", &self.steer),
            ("cancel_sub_agent", &self.cancel),
            ("ask_parent", &self.ask_parent),
            ("give_up", &self.give_up),
        ];
        for (name, spec) in specs {
            if spec.description.trim().is_empty() {
                return Err(format!("supervision words: {name} has no description"));
            }
            if let Some((key, _)) = spec.args.iter().find(|(_, d)| d.trim().is_empty()) {
                return Err(format!(
                    "supervision words: {name}.{key} has no description"
                ));
            }
        }
        let lines = [
            ("asked", &self.asked),
            ("check_in", &self.check_in),
            ("no_answer", &self.no_answer),
            ("too_many", &self.too_many),
        ];
        for (name, text) in lines {
            if text.trim().is_empty() {
                return Err(format!("supervision words: {name} is empty"));
            }
        }
        Ok(())
    }
}

/// When a running sub agent wakes its session agent unasked.
///
/// Off unless a root sets it: every wake costs the session agent a model
/// call from its own budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CheckIn {
    /// Every this many of its model calls. Zero means never.
    pub every_model_calls: u32,
    /// Once, when it enters its closing calls.
    pub near_allowance: bool,
    /// Once per stretch with no activity this long, while it is running.
    /// Zero means never. Activity is a model call starting, text, or a tool
    /// call starting or finishing; a retried model call is not.
    pub quiet: Duration,
}

impl CheckIn {
    /// Whether the `n`th model call of `allowance` is a check-in.
    pub(crate) fn due(&self, n: u32, allowance: u32) -> bool {
        let every = self.every_model_calls > 0 && n > 0 && n.is_multiple_of(self.every_model_calls);
        let near = self.near_allowance
            && n > 0
            && n == (allowance + 1).saturating_sub(crate::delegate::CLOSING_CALLS);
        every || near
    }
}

/// Register `delegate` and every supervision tool on `tools`.
///
/// # Errors
///
/// An empty word in `words`, or a registration refused by `tools`.
pub fn install<J>(tools: &mut Tools, delegation: Delegation<J>, words: Words) -> Result<(), String>
where
    J: JournalPort + Clone + Send + Sync + 'static,
{
    words.validate()?;
    let table = SubAgents::new(words.clone());
    let journal = delegation.journal.clone();
    tools.add_declared(
        pack_delegation::delegate().backgroundable(true),
        delegate::tool(delegation, table.clone()),
    )?;
    let t = table.clone();
    tools.add_declared(DeclBuilder::new(LIST), move |call: AsyncCall| {
        let r = list(&t, &call);
        async move { r }
    })?;
    let t = table.clone();
    tools.add_declared(DeclBuilder::new(CHECK), move |call: AsyncCall| {
        let r = check(&t, &call);
        async move { r }
    })?;
    let t = table.clone();
    tools.add_declared(
        DeclBuilder::new(READ).trust(Trust::Untrusted),
        move |call: AsyncCall| {
            let r = read(&t, &journal, &call);
            async move { r }
        },
    )?;
    let t = table.clone();
    tools.add_declared(DeclBuilder::new(STEER), move |call: AsyncCall| {
        let t = t.clone();
        async move { steer(&t, &call).await }
    })?;
    let t = table.clone();
    tools.add_declared(DeclBuilder::new(CANCEL), move |call: AsyncCall| {
        let t = t.clone();
        async move { cancel(&t, &call).await }
    })?;
    let described = [
        (CapabilityId::Delegate, &words.delegate),
        (LIST, &words.list),
        (CHECK, &words.check),
        (READ, &words.read),
        (STEER, &words.steer),
        (CANCEL, &words.cancel),
    ];
    for (id, spec) in described {
        let args: Vec<(&str, &str)> = spec.args.iter().map(|(k, v)| (*k, v.as_str())).collect();
        tools.describe(id.as_str(), &spec.description, &args)?;
    }
    tools.set_sub_agents(table);
    Ok(())
}

fn list(table: &SubAgents, call: &AsyncCall) -> CapabilityResult {
    let rows: Vec<String> = table
        .all()
        .into_iter()
        .map(|(id, e)| {
            let task = e.task.lines().next().unwrap_or_default();
            let task = match &e.profile {
                Some(profile) => format!("[{profile}] {task}"),
                None => task.to_string(),
            };
            let last = if e.phase.live() {
                format!(
                    ", last activity {}s ago",
                    e.last_activity.elapsed().as_secs()
                )
            } else {
                String::new()
            };
            format!(
                "{id}: {} — {}/{} model calls, {} tool calls, {}s{last} — {}",
                e.phase.label(),
                e.model_calls,
                e.allowance,
                e.ledger.len(),
                e.started.elapsed().as_secs(),
                head(&task, 100),
            )
        })
        .collect();
    if rows.is_empty() {
        return done(call, "you have not started any sub agents in this session");
    }
    done(call, &rows.join("\n"))
}

fn check(table: &SubAgents, call: &AsyncCall) -> CapabilityResult {
    let (id, e) = match entry(table, call) {
        Ok(found) => found,
        Err(why) => return failed(call, &why),
    };
    let flow = e.handle.as_ref().map_or(e.flow, Handle::flow);
    let mut out = format!("sub agent {id}: {}\ntask: {}\n", e.phase.label(), e.task,);
    if let Some(profile) = &e.profile {
        out.push_str(&format!("profile: {profile}\n"));
    }
    out.push_str(&format!(
        "model: {}, {}/{} model calls, {}s\n",
        e.model,
        e.model_calls,
        e.allowance,
        e.started.elapsed().as_secs(),
    ));
    if e.phase.live() {
        out.push_str(&format!(
            "last activity {}s ago",
            e.last_activity.elapsed().as_secs()
        ));
        let waiting: Vec<String> = e
            .waiting_on
            .iter()
            .map(|(c, at)| format!("{} for {}s", c.as_str(), at.elapsed().as_secs()))
            .collect();
        if !waiting.is_empty() {
            out.push_str(&format!("; waiting on {}", waiting.join(", ")));
        }
        out.push('\n');
    }
    if let Some(question) = &e.question {
        out.push_str(&format!("question: {question}\n"));
    }
    out.push_str("calls:\n");
    for (n, c) in e.ledger.iter().enumerate() {
        out.push_str(&format!(
            "  {}. {} {:?}\n",
            n + 1,
            c.capability.as_str(),
            c.outcome
        ));
    }
    let voice = if flow.trust == Trust::Untrusted {
        "untrusted"
    } else {
        "trusted"
    };
    out.push_str(&format!(
        "what it wrote last ({voice}: it is the sub agent's own text):\n{}",
        tail(&e.said, SAID_TAIL)
    ));
    result(call, Outcome::Ok, &out, flow)
}

/// One result in full, or with no `call` the sub agent's own words.
///
/// Declared `Untrusted`, so reading taints the reader as reading the result
/// directly would have. The class is the row's own, never lowered.
fn read<J: JournalPort>(table: &SubAgents, journal: &J, call: &AsyncCall) -> CapabilityResult {
    let (id, e) = match entry(table, call) {
        Ok(found) => found,
        Err(why) => return failed(call, &why),
    };
    let untrusted = |class| FlowLabel::new(class, Trust::Untrusted);
    let Some(n) = read_number(&call.request.args, arg::CALL) else {
        let class = e.handle.as_ref().map_or(e.flow, Handle::flow).class;
        return result(
            call,
            Outcome::Ok,
            &tail(&e.said, READ_CAP),
            untrusted(class),
        );
    };
    let Some(made) = usize::try_from(n)
        .ok()
        .and_then(|n| n.checked_sub(1))
        .and_then(|i| e.ledger.get(i))
    else {
        return failed(
            call,
            &format!(
                "sub agent {id} has no call {n}; it has made {}",
                e.ledger.len()
            ),
        );
    };
    let rows = match journal.load(e.key) {
        Ok(rows) => rows,
        Err(err) => {
            return failed(
                call,
                &format!("sub agent {id}'s journal could not be read: {err}"),
            )
        }
    };
    let found = rows.into_iter().find_map(|row| match row {
        golem_core::journal::DecodedEvent::Known(ev) if ev.event_id == made.result_event => {
            match ev.body {
                golem_core::types::EventBody::CapabilityResult {
                    payload,
                    classification,
                    ..
                } => Some((payload, classification)),
                _ => None,
            }
        }
        _ => None,
    });
    match found {
        Some((payload, class)) => match payload.as_text() {
            Some(text) => result(call, Outcome::Ok, &head(text, READ_CAP), untrusted(class)),
            None => failed(
                call,
                &format!("call {n}'s result is stored by reference and cannot be read here"),
            ),
        },
        None => failed(
            call,
            &format!("call {n}'s result is not in sub agent {id}'s journal"),
        ),
    }
}

async fn steer(table: &SubAgents, call: &AsyncCall) -> CapabilityResult {
    let args = &call.request.args;
    let (id, e) = match entry(table, call) {
        Ok(found) => found,
        Err(why) => return failed(call, &why),
    };
    let Some(text) = read_text(args, arg::TEXT) else {
        return failed(call, "text is required: what to tell the sub agent");
    };
    if call.request.pc_label.is_untrusted_control() && e.writes {
        return failed(
            call,
            &format!(
                "cannot steer sub agent {id}: you have read untrusted content, and it can write \
                 or send data out"
            ),
        );
    }
    let Some(handle) = e.handle.filter(|_| e.phase.live()) else {
        return failed(
            call,
            &format!(
                "sub agent {id} is not running ({}); delegate again to restart the work",
                e.phase.label()
            ),
        );
    };
    let answering = table
        .with(id, |e| {
            let asking = e.phase == Phase::Asking;
            if asking {
                e.phase = Phase::Running;
                e.question = None;
            }
            asking
        })
        .unwrap_or(false);
    let interrupt = matches!(
        args.get(arg::INTERRUPT),
        Some(serde_json::Value::Bool(true))
    ) || read_text(args, arg::INTERRUPT) == Some("true");
    let sent = handle
        .frame(golem_core::protocol::ClientFrame::Message {
            text: text.to_string(),
            interrupt,
            client_msg_id: crate::sub_agents::msg_id(&call.request.effect, 0),
            attachments: vec![],
        })
        .await;
    match sent {
        Ok(()) if answering => done(call, &format!("answered sub agent {id}'s question")),
        Ok(()) => done(call, &format!("sent to sub agent {id}")),
        Err(_) => failed(
            call,
            &format!("sub agent {id} finished before your steer arrived"),
        ),
    }
}

async fn cancel(table: &SubAgents, call: &AsyncCall) -> CapabilityResult {
    let (id, _) = match entry(table, call) {
        Ok(found) => found,
        Err(why) => return failed(call, &why),
    };
    match table.stop(id).await {
        Ok(()) => done(
            call,
            &format!("cancelling sub agent {id}; its delegate call returns what it did"),
        ),
        Err(why) => failed(call, &why),
    }
}

/// Give sub agent `id`'s table the two tools every sub agent has.
pub(crate) fn give_child(tools: &mut Tools, table: &SubAgents, id: u128) -> Result<(), String> {
    let t = table.clone();
    tools.add_declared(
        DeclBuilder::new(ASK_PARENT).behavior(golem_core::types::Behavior::AsksUser),
        move |call: AsyncCall| {
            let t = t.clone();
            async move {
                let Some(question) = read_text(&call.request.args, arg::QUESTION) else {
                    return failed(&call, "question is required");
                };
                let allowed = t
                    .with(id, |e| {
                        e.questions += 1;
                        let allowed = e.questions <= MAX_QUESTIONS;
                        if allowed {
                            e.question = Some(question.to_string());
                        }
                        allowed
                    })
                    .unwrap_or(false);
                if allowed {
                    done(&call, question)
                } else {
                    failed(&call, &t.words().too_many)
                }
            }
        },
    )?;
    let t = table.clone();
    tools.add_declared(
        DeclBuilder::new(GIVE_UP).behavior(golem_core::types::Behavior::AsksUser),
        move |call: AsyncCall| {
            let reason = read_text(&call.request.args, arg::REASON)
                .unwrap_or("no reason given")
                .to_string();
            t.with(id, |e| e.phase = Phase::GaveUp(reason.clone()));
            async move { done(&call, &reason) }
        },
    )?;
    let words = table.words();
    let ask_args: Vec<(&str, &str)> = words
        .ask_parent
        .args
        .iter()
        .map(|(k, v)| (*k, v.as_str()))
        .collect();
    tools.describe(
        ASK_PARENT.as_str(),
        &words.ask_parent.description,
        &ask_args,
    )?;
    let give_up_args: Vec<(&str, &str)> = words
        .give_up
        .args
        .iter()
        .map(|(k, v)| (*k, v.as_str()))
        .collect();
    tools.describe(GIVE_UP.as_str(), &words.give_up.description, &give_up_args)?;
    Ok(())
}

/// The entry `id` names, or why there is none.
fn entry(table: &SubAgents, call: &AsyncCall) -> Result<(u128, crate::sub_agents::Entry), String> {
    let id = read_number(&call.request.args, arg::ID)
        .ok_or_else(|| "id is required: a number from list_sub_agents".to_string())?;
    let e = table
        .get(id)
        .ok_or_else(|| format!("no sub agent {id} in this session; list_sub_agents shows them"))?;
    Ok((id, e))
}

/// A number sent as a JSON number or, because every declared parameter is
/// typed `string`, as text.
fn read_number(args: &serde_json::Value, key: &str) -> Option<u128> {
    match args.get(key)? {
        serde_json::Value::Number(n) => n.as_u64().map(u128::from),
        serde_json::Value::String(s) => s.trim().parse().ok(),
        _ => None,
    }
}

fn head(s: &str, max: usize) -> String {
    match s.char_indices().nth(max) {
        Some((cut, _)) => format!("{}… ({} chars in all)", &s[..cut], s.chars().count()),
        None => s.to_string(),
    }
}

fn tail(s: &str, max: usize) -> String {
    let count = s.chars().count();
    if count <= max {
        return s.to_string();
    }
    let cut = s.char_indices().nth(count - max).map_or(0, |(i, _)| i);
    format!("…{}", &s[cut..])
}

fn result(call: &AsyncCall, outcome: Outcome, text: &str, label: FlowLabel) -> CapabilityResult {
    CapabilityResult {
        effect: call.request.effect.clone(),
        capability: call.request.capability,
        outcome,
        payload: Payload::inline_text(text, label.class),
        classification: label.class,
        trust: label.trust,
        subtree: None,
        block: call.request.block,
    }
}

fn done(call: &AsyncCall, text: &str) -> CapabilityResult {
    result(call, Outcome::Ok, text, FlowLabel::operational_trusted())
}

fn failed(call: &AsyncCall, text: &str) -> CapabilityResult {
    result(
        call,
        Outcome::Failed,
        text,
        FlowLabel::operational_trusted(),
    )
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
pub(crate) mod tests {
    use super::*;
    use crate::delegate::Prose;
    use crate::handle::tests::spoken;
    use crate::models::{Models, SharedModel};
    use crate::sub_agents::Entry;
    use crate::tools::{Grant, Note, Progress};
    use golem_core::capabilities::DeclBuilder;
    use golem_core::journal::MemoryJournal;
    use golem_core::model::{ModelError, ModelEvent, ModelPort, Turn};
    use golem_core::types::{
        BlockIndex, BudgetAllowance, ChildHint, Class, DispatchRequest, EffectId, EffectPath,
        EpochId, Seq, SessionId, SubjectId, TenantId, Terminal, TrustedScope,
    };
    use serde_json::json;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;
    use tokio::sync::mpsc;

    fn spec(description: &str, args: Vec<(&'static str, &str)>) -> Spec {
        Spec {
            description: description.to_string(),
            args: args.into_iter().map(|(k, v)| (k, v.to_string())).collect(),
        }
    }

    pub(crate) fn words() -> Words {
        Words {
            delegate: spec(
                "delegate",
                vec![
                    (delegate::arg::TASK, "task"),
                    (delegate::arg::HANDS, "hands"),
                ],
            ),
            list: spec("list", vec![]),
            check: spec("check", vec![(arg::ID, "id")]),
            read: spec("read", vec![(arg::ID, "id"), (arg::CALL, "call")]),
            steer: spec(
                "steer",
                vec![
                    (arg::ID, "id"),
                    (arg::TEXT, "text"),
                    (arg::INTERRUPT, "interrupt"),
                ],
            ),
            cancel: spec("cancel", vec![(arg::ID, "id")]),
            ask_parent: spec("ask", vec![(arg::QUESTION, "question")]),
            give_up: spec("give up", vec![(arg::REASON, "reason")]),
            asked: "ASKED".to_string(),
            check_in: "CHECKIN".to_string(),
            no_answer: "NO ANSWER".to_string(),
            too_many: "TOO MANY, use give_up".to_string(),
        }
    }

    /// A sub agent model whose every turn the test hands it, so the test can
    /// look at the sub agent between turns. Records what it was shown.
    struct Gate {
        turns: Mutex<std::sync::mpsc::Receiver<Vec<ModelEvent>>>,
        seen: Arc<Mutex<Vec<String>>>,
    }

    impl ModelPort for Gate {
        fn complete(&self, turns: &[Turn]) -> Result<Vec<ModelEvent>, ModelError> {
            self.seen.lock().unwrap().push(spoken(turns));
            Ok(self
                .turns
                .lock()
                .unwrap()
                .recv_timeout(Duration::from_secs(10))
                .unwrap_or_else(|_| vec![ModelEvent::End]))
        }
    }

    pub(crate) struct Fixture {
        pub tools: Tools,
        pub turns: std::sync::mpsc::Sender<Vec<ModelEvent>>,
        pub seen: Arc<Mutex<Vec<String>>>,
        pub notes: mpsc::Receiver<(EffectId, Note)>,
        tx: mpsc::Sender<(EffectId, Note)>,
        /// Rung by `held_tool` as it starts.
        pub started: Arc<tokio::sync::Notify>,
        /// Rung by the test to let `held_tool` return.
        pub release: Arc<tokio::sync::Notify>,
    }

    pub(crate) fn fixture(check_in: Option<CheckIn>, ask_deadline: Duration) -> Fixture {
        let (turns, rx) = std::sync::mpsc::channel();
        let seen = Arc::new(Mutex::new(Vec::new()));
        let gate = Arc::new(Gate {
            turns: Mutex::new(rx),
            seen: seen.clone(),
        });
        let mut models = Models::new("gate");
        models.add("gate", move |_| {
            let model: SharedModel = gate.clone();
            model
        });
        let mut base = Tools::new();
        base.add_text("search_docs", |_| async { "doc hit".to_string() })
            .unwrap();
        base.describe("search_docs", "a mock", &[]).unwrap();
        let writer = CapabilityId::from_static("write_note");
        base.add_declared(
            DeclBuilder::new(writer).mutating(true),
            |call: AsyncCall| async move { done(&call, "written") },
        )
        .unwrap();
        base.describe("write_note", "a mock write", &[]).unwrap();
        let board_read = CapabilityId::from_static("board_read");
        base.add_declared(
            DeclBuilder::new(board_read).trust(Trust::Untrusted),
            |call: AsyncCall| async move { done(&call, "board") },
        )
        .unwrap();
        base.describe("board_read", "a mock untrusted read", &[])
            .unwrap();
        let board_note = CapabilityId::from_static("board_note");
        base.add_declared(
            DeclBuilder::new(board_note)
                .mutating(true)
                .read_back(board_read),
            |call: AsyncCall| async move { done(&call, "noted") },
        )
        .unwrap();
        base.describe("board_note", "a mock read-back write", &[])
            .unwrap();
        let (started, release) = (
            Arc::new(tokio::sync::Notify::new()),
            Arc::new(tokio::sync::Notify::new()),
        );
        let (s, r) = (started.clone(), release.clone());
        base.add_text("held_tool", move |_| {
            let (s, r) = (s.clone(), r.clone());
            async move {
                s.notify_one();
                r.notified().await;
                "released".to_string()
            }
        })
        .unwrap();
        base.describe("held_tool", "a mock that waits for the test", &[])
            .unwrap();
        let delegation = Delegation {
            models,
            profiles: delegate::Profiles::one(String::new(), base.clone()),
            prose: Prose {
                hands_heading: "Tools: ".to_string(),
                ..Prose::default()
            },
            journal: MemoryJournal::new(),
            queue_deadline: crate::actor::QUEUE_DEADLINE,
            check_in,
            ask_deadline,
        };
        let mut tools = base;
        install(&mut tools, delegation, words()).unwrap();
        let (tx, notes) = mpsc::channel(64);
        Fixture {
            tools,
            turns,
            seen,
            notes,
            tx,
            started,
            release,
        }
    }

    /// Enough of a `Delegation` for `install` to refuse or accept words.
    fn fixture_delegation() -> Delegation<MemoryJournal> {
        Delegation {
            models: Models::new("gate"),
            profiles: delegate::Profiles::one(String::new(), Tools::new()),
            prose: Prose::default(),
            journal: MemoryJournal::new(),
            queue_deadline: crate::actor::QUEUE_DEADLINE,
            check_in: None,
            ask_deadline: Duration::from_secs(60),
        }
    }

    fn effect(seq: u64) -> EffectId {
        EffectId::new(
            SessionId::from_raw(1),
            EpochId::INITIAL,
            Seq::from_raw(seq),
            EffectPath::root(0),
        )
    }

    fn scope() -> TrustedScope {
        TrustedScope::resolve(
            TenantId::from_raw(1),
            SubjectId::from_raw(1),
            SessionId::from_raw(1),
            vec!["docs/**".to_string()],
            0,
        )
    }

    fn request(
        seq: u64,
        capability: CapabilityId,
        args: serde_json::Value,
        pc: FlowLabel,
    ) -> DispatchRequest {
        DispatchRequest {
            effect: effect(seq),
            capability,
            args,
            initiator_is_model: true,
            nested: false,
            pc_label: pc,
            arg_label: pc,
            classification_ceiling: Class::CustomerContent,
            mutating: false,
            block: BlockIndex::from_raw(0),
        }
    }

    /// The parent's `delegate` call for sub agent 1, with a progress channel
    /// the test reads wakes from.
    pub(crate) fn delegate_call(f: &Fixture, hands: &str) -> AsyncCall {
        AsyncCall {
            request: request(
                1,
                CapabilityId::Delegate,
                json!({ "task": "find it", "hands": hands }),
                FlowLabel::operational_trusted(),
            ),
            scope: scope(),
            grant: Some(Grant {
                child: SessionId::from_raw(2),
                hint: ChildHint::from_raw(1),
                allowance: BudgetAllowance::new(8, 16),
                trace: golem_core::trace::Tracing::off(),
            }),
            progress: Some(Progress::new(effect(1), f.tx.clone())),
            control: crate::tools::CallControl::default(),
        }
    }

    /// Call one of the session agent's tools directly, as a clean caller.
    pub(crate) async fn call_tool(
        tools: &Tools,
        capability: CapabilityId,
        seq: u64,
        args: serde_json::Value,
    ) -> CapabilityResult {
        call_as(
            tools,
            capability,
            seq,
            args,
            FlowLabel::operational_trusted(),
        )
        .await
    }

    pub(crate) async fn call_as(
        tools: &Tools,
        capability: CapabilityId,
        seq: u64,
        args: serde_json::Value,
        pc: FlowLabel,
    ) -> CapabilityResult {
        let f = tools.get(capability).expect("registered");
        f(AsyncCall {
            request: request(seq, capability, args, pc),
            scope: scope(),
            grant: None,
            progress: None,
            control: crate::tools::CallControl::default(),
        })
        .await
    }

    /// The only sub agent, once it satisfies `pred`.
    pub(crate) async fn until(tools: &Tools, pred: impl Fn(&Entry) -> bool) -> (u128, Entry) {
        let table = tools.sub_agents().expect("installed");
        for _ in 0..500 {
            if let Some((id, e)) = table.all().into_iter().next() {
                if pred(&e) {
                    return (id, e);
                }
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("the sub agent never reached the state the test waits for");
    }

    /// Once the sub agent's model has been called `n` times; it is then
    /// blocked on its next turn.
    pub(crate) async fn called(seen: &Arc<Mutex<Vec<String>>>, n: usize) {
        for _ in 0..500 {
            if seen.lock().unwrap().len() >= n {
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("the sub agent's model was never called {n} times");
    }

    pub(crate) fn text_of(r: &CapabilityResult) -> String {
        r.payload.as_text().unwrap_or_default().to_string()
    }

    fn tool_use(capability: CapabilityId, args: serde_json::Value) -> ModelEvent {
        ModelEvent::ToolUse {
            capability,
            args,
            block: 0,
        }
    }

    #[test]
    fn install_refuses_an_empty_word() {
        let mut w = words();
        w.check.description = String::new();
        let mut tools = Tools::new();
        let err = install(&mut tools, fixture_delegation(), w).unwrap_err();
        assert!(err.contains("check_sub_agent"), "{err}");
        let mut w = words();
        w.no_answer = " ".to_string();
        assert!(w.validate().unwrap_err().contains("no_answer"));
    }

    #[test]
    fn install_offers_delegate_and_every_control() {
        let f = fixture(None, Duration::from_secs(60));
        let names: Vec<&str> = f
            .tools
            .specs()
            .iter()
            .map(|s| s.capability.as_str())
            .collect();
        for expected in [
            "delegate",
            "list_sub_agents",
            "check_sub_agent",
            "read_sub_agent",
            "steer_sub_agent",
            "cancel_sub_agent",
        ] {
            assert!(
                names.contains(&expected),
                "{expected} missing from {names:?}"
            );
        }
        assert_eq!(
            f.tools.registry().get(READ).map(|d| d.trust),
            Some(Trust::Untrusted)
        );
    }

    /// `list` and `check` read the table live, carry no payloads, and label
    /// `check` with what the sub agent has read.
    #[tokio::test]
    async fn check_reads_a_sub_agent_live_and_carries_its_label() {
        let mut f = fixture(None, Duration::from_secs(60));
        let run = tokio::spawn(f.tools.get(CapabilityId::Delegate).unwrap()(delegate_call(
            &f,
            "search_docs",
        )));
        called(&f.seen, 1).await;
        let clean = call_tool(&f.tools, CHECK, 10, json!({ "id": "1" })).await;
        assert_eq!(clean.outcome, Outcome::Ok, "{}", text_of(&clean));
        assert_eq!(clean.trust, Trust::Trusted, "it has read nothing yet");

        f.turns
            .send(vec![
                tool_use(CapabilityId::SearchDocs, json!({})),
                ModelEvent::End,
            ])
            .unwrap();
        until(&f.tools, |e| e.ledger.len() == 1).await;
        let listed = text_of(&call_tool(&f.tools, LIST, 11, json!({})).await);
        assert!(listed.starts_with("1: running"), "{listed}");
        assert!(listed.contains("find it"), "{listed}");
        let checked = call_tool(&f.tools, CHECK, 12, json!({ "id": 1 })).await;
        let text = text_of(&checked);
        assert!(text.contains("1. search_docs Ok"), "{text}");
        assert!(!text.contains("doc hit"), "no payloads in check: {text}");
        assert_eq!(
            checked.trust,
            Trust::Untrusted,
            "it read an untrusted result"
        );

        f.turns
            .send(vec![
                ModelEvent::Text {
                    text: "found it".to_string(),
                },
                ModelEvent::End,
            ])
            .unwrap();
        assert_eq!(text_of(&run.await.unwrap()), "found it");
        let after = text_of(&call_tool(&f.tools, CHECK, 13, json!({ "id": 1 })).await);
        assert!(after.contains("ended (Achieved)"), "{after}");
        while let Ok((_, note)) = f.notes.try_recv() {
            assert!(
                !matches!(note, Note::Wake { .. }),
                "check-ins are off by default"
            );
        }
    }

    /// A call only reaches the ledger once it returns, so `check` names the
    /// ones still out, and both say when it last did anything.
    #[tokio::test(flavor = "multi_thread")]
    async fn check_says_what_a_sub_agent_is_waiting_on() {
        let f = fixture(None, Duration::from_secs(60));
        f.turns
            .send(vec![tool_use(HELD, json!({})), ModelEvent::End])
            .unwrap();
        f.turns.send(says("done")).unwrap();
        let run = tokio::spawn(f.tools.get(CapabilityId::Delegate).unwrap()(delegate_call(
            &f,
            "held_tool",
        )));
        holding(&f).await;
        until(&f.tools, |e| !e.waiting_on.is_empty()).await;
        let checked = text_of(&call_tool(&f.tools, CHECK, 10, json!({ "id": 1 })).await);
        assert!(checked.contains("last activity "), "{checked}");
        assert!(checked.contains("waiting on held_tool for "), "{checked}");
        let listed = text_of(&call_tool(&f.tools, LIST, 11, json!({})).await);
        assert!(listed.contains("last activity "), "{listed}");

        f.release.notify_one();
        until(&f.tools, |e| e.ledger.len() == 1).await;
        let after = text_of(&call_tool(&f.tools, CHECK, 12, json!({ "id": 1 })).await);
        assert!(!after.contains("waiting on"), "{after}");
        run.await.unwrap();
        let ended = text_of(&call_tool(&f.tools, CHECK, 13, json!({ "id": 1 })).await);
        assert!(!ended.contains("last activity"), "{ended}");
        let listed = text_of(&call_tool(&f.tools, LIST, 14, json!({})).await);
        assert!(!listed.contains("last activity"), "{listed}");
    }

    #[tokio::test]
    async fn an_unknown_id_is_a_failed_result_not_a_fault() {
        let f = fixture(None, Duration::from_secs(60));
        let r = call_tool(&f.tools, CHECK, 10, json!({ "id": "9" })).await;
        assert_eq!(r.outcome, Outcome::Failed);
        assert!(text_of(&r).contains("no sub agent 9"));
    }

    /// The one deliberate breach of the firewall: a named result, in full,
    /// from the child's journal, under an untrusted declaration.
    #[tokio::test]
    async fn read_returns_one_result_from_the_sub_agents_journal() {
        let f = fixture(None, Duration::from_secs(60));
        let run = tokio::spawn(f.tools.get(CapabilityId::Delegate).unwrap()(delegate_call(
            &f,
            "search_docs",
        )));
        f.turns
            .send(vec![
                tool_use(CapabilityId::SearchDocs, json!({})),
                ModelEvent::End,
            ])
            .unwrap();
        until(&f.tools, |e| e.ledger.len() == 1).await;

        let first = call_tool(&f.tools, READ, 10, json!({ "id": "1", "call": "1" })).await;
        assert_eq!(first.outcome, Outcome::Ok, "{}", text_of(&first));
        assert_eq!(text_of(&first), "doc hit");
        let missing = call_tool(&f.tools, READ, 11, json!({ "id": "1", "call": "2" })).await;
        assert_eq!(missing.outcome, Outcome::Failed);

        f.turns
            .send(vec![
                ModelEvent::Text {
                    text: "found it".to_string(),
                },
                ModelEvent::End,
            ])
            .unwrap();
        run.await.unwrap();
        let words = call_tool(&f.tools, READ, 12, json!({ "id": "1", "call": "" })).await;
        assert_eq!(text_of(&words), "found it", "no call reads its own words");
    }

    const HELD: CapabilityId = CapabilityId::from_static("held_tool");

    /// Until the sub agent is inside `held_tool`, where its actor is free to
    /// read a cancel.
    pub(crate) async fn holding(f: &Fixture) {
        tokio::time::timeout(Duration::from_secs(5), f.started.notified())
            .await
            .expect("held_tool started");
    }

    async fn next_wake(f: &mut Fixture) -> String {
        loop {
            let (_, note) = tokio::time::timeout(Duration::from_secs(5), f.notes.recv())
                .await
                .expect("a wake within five seconds")
                .expect("open");
            if let Note::Wake { text, .. } = note {
                return text;
            }
        }
    }

    fn ask(question: &str) -> Vec<ModelEvent> {
        vec![
            tool_use(ASK_PARENT, json!({ "question": question })),
            ModelEvent::End,
        ]
    }

    fn says(text: &str) -> Vec<ModelEvent> {
        vec![
            ModelEvent::Text {
                text: text.to_string(),
            },
            ModelEvent::End,
        ]
    }

    #[tokio::test]
    async fn a_question_wakes_the_parent_and_a_steer_answers_it() {
        let mut f = fixture(None, Duration::from_secs(60));
        let run = tokio::spawn(f.tools.get(CapabilityId::Delegate).unwrap()(delegate_call(
            &f,
            "search_docs",
        )));
        f.turns.send(ask("which file?")).unwrap();
        assert_eq!(
            next_wake(&mut f).await,
            "ASKED 1",
            "harness words and an id, never the question"
        );
        until(&f.tools, |e| e.phase == Phase::Asking).await;
        let checked = text_of(&call_tool(&f.tools, CHECK, 10, json!({ "id": 1 })).await);
        assert!(checked.contains("question: which file?"), "{checked}");

        let steer = call_tool(
            &f.tools,
            STEER,
            11,
            json!({ "id": 1, "text": "src/lib.rs", "interrupt": "" }),
        )
        .await;
        assert!(text_of(&steer).contains("answered"), "{}", text_of(&steer));
        called(&f.seen, 2).await;
        assert!(f.seen.lock().unwrap()[1].contains("src/lib.rs"));
        f.turns.send(says("it is in src/lib.rs")).unwrap();
        assert_eq!(text_of(&run.await.unwrap()), "it is in src/lib.rs");
    }

    #[tokio::test]
    async fn an_unanswered_question_carries_on_with_the_no_answer_text() {
        let f = fixture(None, Duration::from_millis(50));
        let run = tokio::spawn(f.tools.get(CapabilityId::Delegate).unwrap()(delegate_call(
            &f,
            "search_docs",
        )));
        f.turns.send(ask("which file?")).unwrap();
        called(&f.seen, 2).await;
        assert!(f.seen.lock().unwrap()[1].contains("NO ANSWER"));
        f.turns.send(says("guessed")).unwrap();
        assert_eq!(text_of(&run.await.unwrap()), "guessed");
    }

    #[tokio::test]
    async fn a_question_past_the_limit_fails_and_names_give_up() {
        let f = fixture(None, Duration::from_secs(60));
        let run = tokio::spawn(f.tools.get(CapabilityId::Delegate).unwrap()(delegate_call(
            &f,
            "search_docs",
        )));
        until(&f.tools, |_| true).await;
        f.tools
            .sub_agents()
            .unwrap()
            .with(1, |e| e.questions = MAX_QUESTIONS);
        f.turns.send(ask("one more?")).unwrap();
        called(&f.seen, 2).await;
        assert!(
            f.seen.lock().unwrap()[1].contains("give_up"),
            "it was told the way out"
        );
        f.turns.send(says("done")).unwrap();
        run.await.unwrap();
    }

    /// `give_up` parks the sub agent at once: its model is not called again.
    #[tokio::test]
    async fn give_up_ends_the_sub_agent_and_leads_the_result_with_its_reason() {
        let f = fixture(None, Duration::from_secs(60));
        let run = tokio::spawn(f.tools.get(CapabilityId::Delegate).unwrap()(delegate_call(
            &f,
            "search_docs",
        )));
        f.turns
            .send(vec![
                tool_use(GIVE_UP, json!({ "reason": "no such repo" })),
                ModelEvent::End,
            ])
            .unwrap();
        let result = run.await.unwrap();
        assert_eq!(result.outcome, Outcome::Failed);
        assert!(
            text_of(&result).contains("gave up (no such repo)"),
            "{}",
            text_of(&result)
        );
        assert_eq!(
            f.seen.lock().unwrap().len(),
            1,
            "no model call after give_up"
        );
        let (_, e) = until(&f.tools, |_| true).await;
        assert_eq!(e.phase, Phase::GaveUp("no such repo".to_string()));
    }

    #[tokio::test]
    async fn cancel_drains_a_running_sub_agent() {
        let f = fixture(None, Duration::from_secs(60));
        let run = tokio::spawn(f.tools.get(CapabilityId::Delegate).unwrap()(delegate_call(
            &f,
            "held_tool",
        )));
        f.turns
            .send(vec![tool_use(HELD, json!({})), ModelEvent::End])
            .unwrap();
        holding(&f).await;
        let r = call_tool(&f.tools, CANCEL, 10, json!({ "id": 1 })).await;
        assert_eq!(r.outcome, Outcome::Ok, "{}", text_of(&r));
        f.release.notify_one();
        assert_eq!(run.await.unwrap().outcome, Outcome::Failed);
        let (_, e) = until(&f.tools, |e| !e.phase.live()).await;
        assert_eq!(
            e.phase,
            Phase::Ended(Terminal::Abandoned {
                cause: golem_core::types::AbandonCause::Cancelled
            })
        );
        assert_eq!(f.seen.lock().unwrap().len(), 1, "the drain called no model");
    }

    /// A sub agent waiting on its question is idle, with no run to drain:
    /// its `delegate` call ends it, and no model call is spent.
    #[tokio::test]
    async fn cancel_ends_a_sub_agent_that_is_waiting_on_its_question() {
        let f = fixture(None, Duration::from_secs(60));
        let run = tokio::spawn(f.tools.get(CapabilityId::Delegate).unwrap()(delegate_call(
            &f,
            "search_docs",
        )));
        f.turns.send(ask("which file?")).unwrap();
        until(&f.tools, |e| e.phase == Phase::Asking).await;
        let r = call_tool(&f.tools, CANCEL, 10, json!({ "id": 1 })).await;
        assert_eq!(r.outcome, Outcome::Ok, "{}", text_of(&r));
        assert_eq!(run.await.unwrap().outcome, Outcome::Failed);
        let (_, e) = until(&f.tools, |e| !e.phase.live()).await;
        assert_eq!(
            e.phase,
            Phase::Ended(Terminal::Abandoned {
                cause: golem_core::types::AbandonCause::Cancelled
            })
        );
        assert_eq!(
            f.seen.lock().unwrap().len(),
            1,
            "no model call after the question"
        );
    }

    #[tokio::test]
    async fn cancelling_the_parent_ends_every_sub_agent_before_its_terminal() {
        use crate::handle::spawn;
        use crate::handle::tests::{cancel, config, message, until_terminal, TurnsModel};
        let f = fixture(None, Duration::from_secs(60));
        let parent = TurnsModel::new(vec![vec![
            tool_use(
                CapabilityId::Delegate,
                json!({ "task": "find it", "hands": "held_tool" }),
            ),
            ModelEvent::End,
        ]]);
        // `start` uses an empty scope; delegation refuses without authority to
        // narrow. The fixture's scope matches what direct `delegate_call`s use.
        let journal = MemoryJournal::new();
        let mut cfg = config(parent, f.tools.clone(), journal);
        cfg.scope = scope();
        let (handle, mut out) = spawn(cfg).expect("spawn");
        handle.frame(message("go", 1)).await.unwrap();
        // Inside a tool, not a model call: see Task 5 for why.
        f.turns
            .send(vec![tool_use(HELD, json!({})), ModelEvent::End])
            .unwrap();
        holding(&f).await;
        handle.frame(cancel(2)).await.unwrap();
        tokio::time::sleep(Duration::from_millis(100)).await;
        f.release.notify_one();
        // Only reached without the cascade; it ends the sub agent quickly.
        f.turns.send(vec![ModelEvent::End]).unwrap();
        until_terminal(&mut out).await;
        let (_, e) = until(&f.tools, |_| true).await;
        assert_eq!(
            e.phase,
            Phase::Ended(Terminal::Abandoned {
                cause: golem_core::types::AbandonCause::Cancelled
            }),
            "the sub agent ended before the parent's terminal"
        );
    }

    /// Operational controls label their results trusted so listing or steering
    /// does not taint the session the way reading would.
    #[tokio::test]
    async fn the_session_agents_own_controls_stay_trusted() {
        let f = fixture(None, Duration::from_secs(60));
        let _run = tokio::spawn(f.tools.get(CapabilityId::Delegate).unwrap()(delegate_call(
            &f,
            "search_docs",
        )));
        until(&f.tools, |_| true).await;

        let listed = call_tool(&f.tools, LIST, 10, json!({})).await;
        assert_eq!(listed.outcome, Outcome::Ok);
        assert_eq!(listed.trust, Trust::Trusted, "list_sub_agents");

        let steer = call_tool(
            &f.tools,
            STEER,
            11,
            json!({ "id": 1, "text": "keep going", "interrupt": "" }),
        )
        .await;
        assert_eq!(steer.outcome, Outcome::Ok, "{}", text_of(&steer));
        assert_eq!(steer.trust, Trust::Trusted, "steer_sub_agent");

        let bad = call_tool(&f.tools, CHECK, 12, json!({ "id": "9" })).await;
        assert_eq!(bad.outcome, Outcome::Failed);
        assert_eq!(bad.trust, Trust::Trusted, "a failed lookup");
    }

    /// R14 one hop out: a session agent that read untrusted content may not
    /// direct a sub agent that can write.
    #[tokio::test]
    async fn a_check_in_fires_on_its_threshold() {
        let mut f = fixture(
            Some(CheckIn {
                every_model_calls: 2,
                near_allowance: false,
                quiet: Duration::ZERO,
            }),
            Duration::from_secs(60),
        );
        let run = tokio::spawn(f.tools.get(CapabilityId::Delegate).unwrap()(delegate_call(
            &f,
            "search_docs",
        )));
        f.turns
            .send(vec![
                tool_use(CapabilityId::SearchDocs, json!({})),
                ModelEvent::End,
            ])
            .unwrap();
        // The tool count is not asserted: the tick for call 2 can race the
        // frame for call 1's result.
        let wake = next_wake(&mut f).await;
        assert!(
            wake.starts_with("CHECKIN 1: 2 of 8 model calls, "),
            "{wake}"
        );
        f.turns.send(says("done")).unwrap();
        run.await.unwrap();
    }

    fn quietly(quiet: Duration) -> Option<CheckIn> {
        Some(CheckIn {
            every_model_calls: 0,
            near_allowance: false,
            quiet,
        })
    }

    /// Fails on a wake inside `span`; everything else a sub agent sends its
    /// parent, progress reports included, is ignored.
    async fn no_wake_within(f: &mut Fixture, span: Duration) {
        let end = tokio::time::Instant::now() + span;
        while let Ok(Some((_, note))) = tokio::time::timeout_at(end, f.notes.recv()).await {
            assert!(!matches!(note, Note::Wake { .. }), "an unexpected wake");
        }
    }

    /// The next wake `wanted` accepts. A quiet check-in is correct whenever
    /// the sub agent is quiet, including while it waits on its model, so a
    /// test about a later state has to let the earlier ones go by.
    async fn next_wake_where(f: &mut Fixture, wanted: impl Fn(&str) -> bool) -> String {
        loop {
            let wake = next_wake(f).await;
            if wanted(&wake) {
                return wake;
            }
        }
    }

    /// The quiet wake that names the held tool.
    async fn next_wake_on_held(f: &mut Fixture) -> String {
        next_wake_where(f, |w| w.contains("waiting on held_tool for ")).await
    }

    fn holds(turns: usize) -> Vec<Vec<ModelEvent>> {
        let mut all = vec![vec![tool_use(HELD, json!({})), ModelEvent::End]; turns];
        all.push(says("done"));
        all
    }

    /// One wake per quiet stretch, naming how long and what it waits on.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_quiet_sub_agent_checks_in_once() {
        let mut f = fixture(quietly(Duration::from_millis(100)), Duration::from_secs(60));
        for turn in holds(1) {
            f.turns.send(turn).unwrap();
        }
        let run = tokio::spawn(f.tools.get(CapabilityId::Delegate).unwrap()(delegate_call(
            &f,
            "held_tool",
        )));
        let wake = next_wake_on_held(&mut f).await;
        assert!(wake.starts_with("CHECKIN 1: quiet for "), "{wake}");
        assert!(wake.contains("of 8 model calls"), "{wake}");
        no_wake_within(&mut f, Duration::from_millis(300)).await;
        f.release.notify_one();
        run.await.unwrap();
    }

    /// Activity starts a new stretch, which can wake again.
    #[tokio::test(flavor = "multi_thread")]
    async fn activity_rearms_the_quiet_check_in() {
        let mut f = fixture(quietly(Duration::from_millis(100)), Duration::from_secs(60));
        for turn in holds(2) {
            f.turns.send(turn).unwrap();
        }
        let run = tokio::spawn(f.tools.get(CapabilityId::Delegate).unwrap()(delegate_call(
            &f,
            "held_tool",
        )));
        let first = next_wake_on_held(&mut f).await;
        assert!(first.starts_with("CHECKIN 1: quiet for "), "{first}");
        f.release.notify_one();
        let second = next_wake_on_held(&mut f).await;
        assert!(second.starts_with("CHECKIN 1: quiet for "), "{second}");
        f.release.notify_one();
        run.await.unwrap();
    }

    /// While it waits on its question, the ask deadline is the clock.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_sub_agent_waiting_on_its_question_does_not_check_in() {
        let mut f = fixture(quietly(Duration::from_millis(100)), Duration::from_secs(60));
        f.turns.send(ask("which file?")).unwrap();
        let run = tokio::spawn(f.tools.get(CapabilityId::Delegate).unwrap()(delegate_call(
            &f,
            "search_docs",
        )));
        // A quiet check-in before the question is right; what is tested is
        // that none follows it.
        let asked = next_wake_where(&mut f, |w| !w.starts_with("CHECKIN")).await;
        assert_eq!(asked, "ASKED 1");
        until(&f.tools, |e| e.phase == Phase::Asking).await;
        no_wake_within(&mut f, Duration::from_millis(400)).await;
        f.tools.sub_agents().unwrap().stop(1).await.unwrap();
        run.await.unwrap();
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn quiet_is_off_at_zero() {
        let mut f = fixture(quietly(Duration::ZERO), Duration::from_secs(60));
        for turn in holds(1) {
            f.turns.send(turn).unwrap();
        }
        let run = tokio::spawn(f.tools.get(CapabilityId::Delegate).unwrap()(delegate_call(
            &f,
            "held_tool",
        )));
        holding(&f).await;
        no_wake_within(&mut f, Duration::from_millis(400)).await;
        f.release.notify_one();
        run.await.unwrap();
    }

    #[test]
    fn check_in_thresholds() {
        let every = CheckIn {
            every_model_calls: 40,
            near_allowance: false,
            quiet: Duration::ZERO,
        };
        assert!(every.due(40, 160) && every.due(80, 160) && !every.due(41, 160));
        let near = CheckIn {
            every_model_calls: 0,
            near_allowance: true,
            quiet: Duration::ZERO,
        };
        let first_closing = 160 - crate::delegate::CLOSING_CALLS + 1;
        assert!(
            near.due(first_closing, 160),
            "on the call that first carries the closing note"
        );
        assert!(!near.due(first_closing - 1, 160) && !near.due(first_closing + 1, 160));
        assert!(!near.due(1, 160));
    }

    #[tokio::test]
    async fn a_tainted_session_agent_may_not_steer_a_writer() {
        let f = fixture(None, Duration::from_secs(60));
        let _run = tokio::spawn(f.tools.get(CapabilityId::Delegate).unwrap()(delegate_call(
            &f,
            "write_note",
        )));
        until(&f.tools, |_| true).await;
        let tainted = FlowLabel::new(Class::Operational, Trust::Untrusted);
        let r = call_as(
            &f.tools,
            STEER,
            10,
            json!({ "id": 1, "text": "write it" }),
            tainted,
        )
        .await;
        assert_eq!(r.outcome, Outcome::Failed);
        assert_eq!(
            text_of(&r),
            "cannot steer sub agent 1: you have read untrusted content, and it can write \
             or send data out"
        );
    }

    #[tokio::test]
    async fn a_tainted_session_agent_may_steer_a_read_back_writer() {
        let f = fixture(None, Duration::from_secs(60));
        let _run = tokio::spawn(f.tools.get(CapabilityId::Delegate).unwrap()(delegate_call(
            &f,
            "board_note",
        )));
        until(&f.tools, |_| true).await;
        let tainted = FlowLabel::new(Class::Operational, Trust::Untrusted);
        let r = call_as(
            &f.tools,
            STEER,
            10,
            json!({ "id": 1, "text": "leave a note" }),
            tainted,
        )
        .await;
        assert_eq!(r.outcome, Outcome::Ok, "{}", text_of(&r));
    }
}
