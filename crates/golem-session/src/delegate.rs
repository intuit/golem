//! Delegation: a sub agent is a slow tool.
//!
//! There is no orchestration engine here and no supervisor. A sub agent is a
//! second [`crate::handle`] actor, spawned by a tool, whose final text becomes
//! that tool's result — which is why fan-out and backgrounding work on one
//! without any machinery of their own.
//!
//! # What a sub agent gets, and from whom
//!
//! The governing rule is that the model may **subtract** authority and never
//! add it. `globs` go through [`TrustedScope::narrow`], which refuses anything
//! the session agent does not already hold; `hands` are intersected with the
//! session agent's own table; `model` must name something the root registered.
//! The session id and the budget are minted by the actor before this tool is
//! called and arrive as a [`crate::tools::Grant`], because both are authority
//! and a tool granting itself either is not a ceiling.
//!
//! # What it does not get
//!
//! The conversation. A sub agent's context is `task` plus `persona` plus the
//! results of its own calls — nothing from the session agent's transcript.
//! That is the point of delegating, and it is also the obligation: a `task`
//! that says "fix it" has delegated nothing, because the sub agent cannot see
//! what "it" refers to.

use golem_core::journal::JournalPort;
use golem_core::protocol::{ClientFrame, Envelope, ServerFrame};
use golem_core::types::{
    Behavior, BudgetAllowance, CapabilityId, CapabilityResult, Class, ClientMsgId, EffectId,
    FlowLabel, Outcome, Payload, RunCounters, SessionId, SessionKey, Trust, TrustedScope,
};
use std::collections::BTreeMap;
use std::time::Instant;
use tokio::sync::mpsc;

use crate::handle::{spawn, Config};
use crate::models::Models;
use crate::sub_agents::{Call, Entry, Phase, SubAgents};
use crate::tools::{AsyncCall, Tools};

/// The future [`tool`] returns. Named so the signature stays readable.
pub type BoxFuture = std::pin::Pin<Box<dyn std::future::Future<Output = CapabilityResult> + Send>>;

/// The argument names this tool reads.
///
/// Exported because the caller writing the tool's description must name the
/// same keys the parser looks for, and a misspelling between the two is
/// invisible: the model fills in `tools`, the parser reads `hands`, and the
/// call refuses for a reason nobody can see. Referencing a constant is what
/// makes that drift a compile error instead.
///
/// The *words* describing each argument are not here — see [`Prose`].
pub mod arg {
    /// The self-contained job. Required.
    pub const TASK: &str = "task";
    /// Who the sub agent should be. Optional.
    pub const PERSONA: &str = "persona";
    /// Tool names it may call. Required, and a subset of the caller's.
    pub const HANDS: &str = "hands";
    /// Path globs, inside the caller's own. Optional.
    pub const GLOBS: &str = "globs";
    /// Which registered model to run on. Optional.
    pub const MODEL: &str = "model";
    /// Fewer model calls than the grant allows. Optional; never more.
    pub const MODEL_CALLS: &str = "model_calls";
    /// Which named profile to run as. Optional; the delegation's default when absent.
    pub const PROFILE: &str = "profile";

    /// Every argument, for a caller pairing each with a description.
    pub const ALL: [&str; 7] = [TASK, PERSONA, HANDS, GLOBS, MODEL, MODEL_CALLS, PROFILE];
}

/// The words a sub agent is shown, supplied by the composition root.
///
/// The caller supplies the wording. The session presents the persona,
/// rules and tool list in that order.
#[derive(Clone, Default)]
pub struct Prose {
    /// The enforcement surface every session is shown.
    ///
    /// Not per sub agent and not model-written: a delegating model that could
    /// author morals could delegate its way out of them. Empty means none.
    pub morals: String,
    /// Introduces the resolved tool list, e.g. `"Tools you may call: "`.
    ///
    /// The list itself is assembled here because it varies per call — it is
    /// whatever `hands` actually granted — but the sentence around it is not.
    /// Empty means the list is omitted entirely.
    pub hands_heading: String,
    /// Introduces the sub agent's model-call allowance in its prompt, e.g.
    /// `"Model calls you may make: "`. Empty means it is not told.
    pub allowance_heading: String,
    /// Shown on each of a sub agent's last [`CLOSING_CALLS`] model calls,
    /// followed by how many it has left.
    ///
    /// A sub agent stopped by its allowance has no verdict to give, only the
    /// narration it wrote along the way. Being told while it still has calls
    /// is what lets it spend the last one on its report. Empty means none.
    pub closing_heading: String,
    /// Sent to a sub agent whose model call failed, so it carries on rather
    /// than the parent losing everything it had read.
    ///
    /// A failure is survivable in a session because the next message
    /// continues it, and the harness has already journaled why the reply was
    /// lost. A sub agent has no next message unless this is it. Empty means
    /// a failed model call ends the sub agent.
    pub resume: String,
}

/// A named kind of sub agent: a ceiling and defaults, never a running agent.
#[derive(Clone)]
pub struct Profile {
    /// What the session agent reads when choosing a profile.
    pub purpose: String,
    /// The profile's own prompt.
    pub persona: String,
    /// Whether a call's `persona` replaces [`Profile::persona`].
    pub persona_from_call: bool,
    /// The ceiling: a call's `hands` must name only these.
    pub tools: Tools,
    /// What its sub agent may load; `None` for no `load_skill`.
    pub skills: Option<crate::skills::Skills>,
    /// What its sub agent defers; `None` defers nothing. Narrowed to a
    /// call's `hands` when the sub agent starts, so it never searches past
    /// its grant.
    pub tool_search: Option<std::sync::Arc<golem_core::types::ToolSearch>>,
    /// The most its sub agent may spend; the reserved grant caps it again.
    pub allowance: BudgetAllowance,
    /// A model name from [`Delegation::models`]; the call's choice when `None`.
    pub model: Option<String>,
}

/// The profiles a session agent may choose between.
#[derive(Clone)]
pub struct Profiles {
    /// Each profile under its name.
    pub by_name: BTreeMap<String, Profile>,
    /// Used when a call names none. Must be a key of `by_name`.
    pub default: String,
}

impl Profiles {
    /// Today's delegation: one profile, `default`, taking the call's persona
    /// and falling back to `persona`, with no skills and no budget of its own.
    #[must_use]
    pub fn one(persona: impl Into<String>, tools: Tools) -> Self {
        let persona = persona.into();
        let profile = Profile {
            purpose: String::new(),
            persona,
            persona_from_call: true,
            tools,
            skills: None,
            tool_search: None,
            allowance: BudgetAllowance::new(u32::MAX, u32::MAX),
            model: None,
        };
        Self {
            by_name: BTreeMap::from([("default".to_string(), profile)]),
            default: "default".to_string(),
        }
    }
}

/// How many times a sub agent is resumed after a failed model call.
///
/// Not unbounded: each resume draws on the same allowance, and a task whose
/// report cannot fit in one reply fails the same way every time.
pub const RESUMES: u32 = 2;

/// How many of a sub agent's model calls carry [`Prose::closing_heading`].
///
/// More than one, because a model told on its very last call may still spend
/// it on a tool.
pub const CLOSING_CALLS: u32 = 3;

/// Everything delegation needs that a call does not carry.
///
/// Built once by the composition root and cloned per call. The journal is
/// shared: sub agent rows are keyed by their own [`SessionKey`], so one
/// journal holds the whole tree without either session seeing the other.
#[derive(Clone)]
pub struct Delegation<J> {
    /// Models a sub agent may run on, one of them the default.
    pub models: Models,
    /// Named ceilings the session agent chooses between per call.
    pub profiles: Profiles,
    /// What a sub agent is told, in the root's words.
    pub prose: Prose,
    /// Where sub agent rows go.
    pub journal: J,
    /// What a sub agent's model calls wait for a thread.
    ///
    /// Set here rather than inherited from the parent's
    /// [`Config`](crate::Config) because the parent's is not reachable from a
    /// tool — and it should be the same number regardless: both queue in the
    /// one blocking pool this process has.
    pub queue_deadline: std::time::Duration,
    /// When a running sub agent wakes the session agent unasked. `None`
    /// means only when it asks a question.
    pub check_in: Option<crate::supervise::CheckIn>,
    /// How long a sub agent's question waits for a steer before it is sent
    /// the root's no-answer text and carries on.
    pub ask_deadline: std::time::Duration,
}

/// Build the `delegate` tool.
///
/// [`crate::supervise::install`] registers it together with the supervision
/// tools and the live sub agent table.
pub(crate) fn tool<J>(d: Delegation<J>, table: SubAgents) -> impl Fn(AsyncCall) -> BoxFuture
where
    J: JournalPort + Clone + Send + Sync + 'static,
{
    move |call: AsyncCall| {
        let d = d.clone();
        let table = table.clone();
        Box::pin(async move {
            match start(&d, &table, &call).await {
                // A sub agent that said nothing still did something, and the
                // parent has to be told what: the work is in the shared tree
                // whether or not it was reported. Answering "nothing
                // happened" is how a session redoes a half-finished job on
                // top of itself.
                Ok(report) if report.said.is_empty() => {
                    spent(&call, &report.unreported(), report.counters)
                }
                // Prose is not a finish. A sub agent narrates as it goes, so
                // one stopped by its allowance has plenty to say and none of
                // it is the answer.
                Ok(report)
                    if !matches!(
                        report.disposition,
                        Some(golem_core::types::Terminal::Achieved)
                    ) =>
                {
                    spent(
                        &call,
                        &format!(
                            "{}.\n\nWhat it said before it stopped, which is progress \
                             notes and not its conclusion:\n{}",
                            report.unreported(),
                            report.said
                        ),
                        report.counters,
                    )
                }
                Ok(report) => ok(&call, &report.said, report.counters),
                Err(why) => fail(&call, &why),
            }
        })
    }
}

async fn start<J>(d: &Delegation<J>, table: &SubAgents, call: &AsyncCall) -> Result<Report, String>
where
    J: JournalPort + Clone + Send + Sync + 'static,
{
    let Some(grant) = call.grant.clone() else {
        return Err("delegation was not granted a sub agent identity".to_string());
    };
    let args = &call.request.args;

    let task = read_text(args, arg::TASK).unwrap_or_default();
    if task.is_empty() {
        return Err(
            "task is required and must be self-contained: the sub agent \
                    cannot see this conversation"
                .to_string(),
        );
    }
    let profile_name = read_text(args, arg::PROFILE).unwrap_or(&d.profiles.default);
    let profile = d.profiles.by_name.get(profile_name).ok_or_else(|| {
        let names: Vec<&str> = d.profiles.by_name.keys().map(String::as_str).collect();
        format!(
            "unknown profile {profile_name:?}; choose one of: {}",
            names.join(", ")
        )
    })?;

    let hands = read_hands(
        profile,
        &d.profiles,
        profile_name,
        args,
        call.request.pc_label,
    )?;
    let hand_names = read_list(args, arg::HANDS);
    let id = grant.hint.raw();
    let writes = hands.iter().any(|h| {
        profile
            .tools
            .registry()
            .get(*h)
            .is_some_and(|decl| profile.tools.registry().meets_untrusted_control(decl))
    });
    let scope = narrow_scope(&call.scope, args, grant.child)?;
    // Subset first: the model is built to advertise exactly this grant, so
    // that what the sub agent is offered and what it may call are one act.
    let mut tools = profile.tools.subset(&hands)?;
    crate::supervise::give_child(&mut tools, table, id)?;
    if let Some(skills) = &profile.skills {
        let _ = crate::skills::install(&mut tools, skills, &hand_names)?;
    }
    let policy = profile
        .tool_search
        .as_ref()
        .and_then(|policy| policy.narrowed(&hands.iter().copied().collect()))
        .map(std::sync::Arc::new);
    if let Some(policy) = &policy {
        crate::skills::ensure_search_routes(policy, profile.skills.as_ref(), &hand_names)?;
        crate::tool_search::install(&mut tools, std::sync::Arc::clone(policy))?;
    }
    let cap_budget = grant
        .allowance
        .capability_calls
        .min(profile.allowance.capability_calls);
    let allowance = read_model_calls(
        args,
        grant
            .allowance
            .model_calls
            .min(profile.allowance.model_calls),
    )?;
    let model_choice = profile.model.as_deref().or(read_text(args, arg::MODEL));
    let (ticks_tx, ticks) = tokio::sync::watch::channel(0);
    let model: crate::models::SharedModel = std::sync::Arc::new(Counted {
        inner: d.models.get(model_choice, tools.specs())?,
        started: std::sync::atomic::AtomicU32::new(0),
        allowance,
        closing_heading: d.prose.closing_heading.clone(),
        ticks: ticks_tx,
    });
    let persona = if profile.persona_from_call {
        read_text(args, arg::PERSONA).unwrap_or(&profile.persona)
    } else {
        &profile.persona
    };

    let key = SessionKey::new(scope.tenant(), scope.subject(), grant.child);
    let (handle, frames) = spawn(Config {
        model,
        journal: d.journal.clone(),
        key,
        scope,
        prompt: match &policy {
            Some(policy) => crate::tool_search::with_catalogue(
                &prompt(persona, &d.prose, &hands, allowance),
                policy,
            ),
            None => prompt(persona, &d.prose, &hands, allowance),
        },
        // A sub agent's prompt is composed here from its persona and grant,
        // and its journal starts empty, so there is no pin to recover.
        prompt_config: crate::handle::PromptConfig::default(),
        resolutions: None,
        tools,
        sandbox: None,
        model_budget: allowance,
        cap_budget,
        // A sub agent has no `delegate` in its table, so these are
        // unreachable rather than merely unused. Kept honest at zero.
        child_allowance: golem_core::types::BudgetAllowance::new(0, 0),
        max_delegations: 0,
        queue_deadline: d.queue_deadline,
        // A sub agent has no client, so nothing would read a seeded window,
        // and its stream is internal.
        replay_turns: 0,
        disclose: golem_core::protocol::Disclosure::default(),
        // A sub agent neither recalls its parent's user nor harvests into
        // their store; what it learned reaches the parent as its result.
        memory: crate::handle::Memory::default(),
        retool: None,
        // The parent's sink and policy, naming the call that started this
        // child, so the child is its own Langfuse session linked back to it.
        trace: grant.trace.clone(),
    })
    .map_err(|e| format!("sub agent would not start: {e}"))?;

    let model_name = model_choice.unwrap_or(d.models.default_name()).to_string();
    let entry_profile = (d.profiles.by_name.len() > 1).then(|| profile_name.to_string());
    table.insert(
        id,
        Entry::new(
            handle.clone(),
            key,
            call.request.effect.clone(),
            task.to_string(),
            model_name,
            writes,
            allowance,
            entry_profile,
        ),
    );

    handle
        .frame(ClientFrame::Message {
            text: task.to_string(),
            interrupt: false,
            client_msg_id: ClientMsgId::from_raw(1),
            attachments: vec![],
        })
        .await
        .map_err(|e| format!("sub agent would not accept the task: {e}"))?;

    let (mut frames, mut ticks) = (frames, ticks);
    let mut report = Report::default();
    let watch = Watch {
        table,
        id,
        check_in: d.check_in,
        ask_deadline: d.ask_deadline,
    };
    let mut resumed = 0;
    loop {
        let progress = call.progress.as_ref();
        collect(
            &mut frames,
            &handle,
            &mut ticks,
            allowance,
            progress,
            &mut report,
            &watch,
        )
        .await;
        let faulted = matches!(
            report.disposition,
            Some(golem_core::types::Terminal::Abandoned {
                cause: golem_core::types::AbandonCause::Fault
            })
        );
        if !faulted || resumed == RESUMES || d.prose.resume.is_empty() {
            finish(table, id, &handle, &mut report).await;
            return Ok(report);
        }
        resumed += 1;
        report.disposition = None;
        handle
            .frame(ClientFrame::Message {
                text: d.prose.resume.clone(),
                interrupt: false,
                client_msg_id: ClientMsgId::from_raw(1 + u128::from(resumed)),
                attachments: vec![],
            })
            .await
            .map_err(|e| format!("sub agent would not resume: {e}"))?;
    }
}

/// What `collect` needs to keep a sub agent's entry current.
struct Watch<'a> {
    table: &'a SubAgents,
    id: u128,
    check_in: Option<crate::supervise::CheckIn>,
    ask_deadline: std::time::Duration,
}

/// Record how a sub agent ended, and stop anything being sent to it.
async fn finish(table: &SubAgents, id: u128, handle: &crate::handle::Handle, report: &mut Report) {
    let flow = handle.flow();
    table.with(id, |e| {
        if let Phase::GaveUp(reason) = &e.phase {
            report.gave_up = Some(reason.clone());
        } else if report.lost {
            e.phase = Phase::Lost;
        } else if let Some(terminal) = &report.disposition {
            e.phase = Phase::Ended(terminal.clone());
        }
        e.flow = flow;
        e.handle = None;
    });
}

/// The sub agent's model, counted.
///
/// Counted here rather than read off the sub agent's frames because no frame
/// marks a model call, and the count is what both the closing note and the
/// parent's progress need.
struct Counted {
    inner: crate::models::SharedModel,
    started: std::sync::atomic::AtomicU32,
    allowance: u32,
    closing_heading: String,
    ticks: tokio::sync::watch::Sender<u32>,
}

impl Counted {
    /// Count one call, and end `turns` with the closing note once the
    /// allowance is nearly spent.
    fn counted<'a>(
        &self,
        turns: &'a [golem_core::model::Turn],
    ) -> std::borrow::Cow<'a, [golem_core::model::Turn]> {
        let n = self
            .started
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            + 1;
        self.ticks.send_replace(n);
        let left = self.allowance.saturating_sub(n) + 1;
        if self.closing_heading.is_empty() || left > CLOSING_CALLS {
            return std::borrow::Cow::Borrowed(turns);
        }
        let mut turns = turns.to_vec();
        crate::actor::report(&mut turns, format!("{}{left}", self.closing_heading));
        std::borrow::Cow::Owned(turns)
    }
}

impl golem_core::model::ModelPort for Counted {
    fn complete(
        &self,
        turns: &[golem_core::model::Turn],
    ) -> Result<Vec<golem_core::model::ModelEvent>, golem_core::model::ModelError> {
        self.inner.complete(&self.counted(turns))
    }

    fn complete_watched(
        &self,
        turns: &[golem_core::model::Turn],
        watch: &dyn golem_core::model::Watch,
    ) -> Result<Vec<golem_core::model::ModelEvent>, golem_core::model::ModelError> {
        self.inner.complete_watched(&self.counted(turns), watch)
    }

    fn complete_in(
        &self,
        turns: &[golem_core::model::Turn],
        view: &golem_core::model::ToolView,
        watch: &dyn golem_core::model::Watch,
    ) -> Result<Vec<golem_core::model::ModelEvent>, golem_core::model::ModelError> {
        self.inner.complete_in(&self.counted(turns), view, watch)
    }

    fn name(&self) -> Option<String> {
        self.inner.name()
    }
}

/// The sub agent's model-call allowance: the grant's, or fewer when asked.
///
/// Raised to the floor the reducer enforces anyway, so the number the sub
/// agent is told and counted against is the one it actually has.
fn read_model_calls(args: &serde_json::Value, granted: u32) -> Result<u32, String> {
    let bad = || format!("{} must be a whole number of at least 1", arg::MODEL_CALLS);
    let asked: u64 = match args.get(arg::MODEL_CALLS) {
        None | Some(serde_json::Value::Null) => return Ok(floor(granted)),
        Some(serde_json::Value::String(s)) if s.trim().is_empty() => return Ok(floor(granted)),
        Some(serde_json::Value::Number(n)) => n.as_u64().ok_or_else(bad)?,
        Some(serde_json::Value::String(s)) => s.trim().parse().map_err(|_| bad())?,
        Some(_) => return Err(bad()),
    };
    if asked == 0 {
        return Err(bad());
    }
    Ok(floor(granted.min(u32::try_from(asked).unwrap_or(u32::MAX))))
}

fn floor(model_calls: u32) -> u32 {
    model_calls.max(golem_core::types::MIN_MAX_MODEL_CALLS)
}

/// What came back from a sub agent's run.
///
/// The report, the spend, and a ledger of what it actually did. The ledger
/// is names and outcomes only — never payloads, which is what keeps the
/// context firewall intact while still letting a parent see progress.
#[derive(Default)]
struct Report {
    /// Everything the sub agent said, which may be nothing.
    said: String,
    /// What it spent.
    counters: RunCounters,
    /// Which capabilities ran, in order, and how each ended.
    ledger: Vec<Call>,
    /// How its run ended, when it got that far.
    disposition: Option<golem_core::types::Terminal>,
    /// An error frame arrived and its terminal, if any, has not yet.
    faulted: bool,
    /// Its frames stopped before any terminal.
    lost: bool,
    /// The reason it gave, when it called `give_up`.
    gave_up: Option<String>,
    /// When it last did something: started a model call, said something,
    /// or started or finished a tool call. A retried model call is not
    /// progress. Not journaled, like `Pending::started`.
    last_activity: Option<Instant>,
    /// The `last_activity` a quiet check-in was last sent for: one per
    /// stretch. On the report, not in `collect`, because a resumed sub agent
    /// is collected again with the activity it already had.
    quiet_sent: Option<Instant>,
    /// Calls it has started and not had back, with when each started.
    waiting_on: Vec<(EffectId, CapabilityId, Instant)>,
}

impl Report {
    /// What to tell a parent whose sub agent finished without reporting.
    ///
    /// The failure a live session hit twice: a sub agent spent its whole
    /// allowance on `apply_patch` calls and never got a turn to summarise,
    /// so the old message was "the sub agent ended without reporting
    /// anything" with no counters attached. The parent read that as nothing
    /// having happened and rebuilt the app on top of the four files the sub
    /// agent had already written.
    fn unreported(&self) -> String {
        let mut why = match (&self.gave_up, self.disposition.as_ref()) {
            (Some(reason), _) => format!("the sub agent gave up ({reason})"),
            (None, Some(golem_core::types::Terminal::Suspended { cause, .. })) => {
                format!("the sub agent stopped ({cause:?}) before reporting")
            }
            (None, Some(golem_core::types::Terminal::Abandoned { cause })) => {
                format!("the sub agent gave up ({cause:?}) before reporting")
            }
            (None, _) if self.lost => "the sub agent was lost before it reported".to_string(),
            _ => "the sub agent ended without reporting".to_string(),
        };
        if self.ledger.is_empty() {
            why.push_str(", and ran nothing");
            return why;
        }
        let mut counts: Vec<(CapabilityId, usize, usize)> = Vec::new();
        for Call {
            capability: id,
            outcome,
            ..
        } in &self.ledger
        {
            let slot = counts.iter_mut().find(|(seen, _, _)| seen == id);
            let entry = match slot {
                Some(entry) => entry,
                None => {
                    counts.push((*id, 0, 0));
                    counts.last_mut().unwrap_or_else(|| unreachable!())
                }
            };
            if matches!(outcome, Outcome::Ok) {
                entry.1 += 1;
            } else {
                entry.2 += 1;
            }
        }
        let ran: Vec<String> = counts
            .iter()
            .map(|(id, ok, bad)| {
                let mut line = format!("{}x{}", id.as_str(), ok + bad);
                if *bad > 0 {
                    line.push_str(&format!(" ({bad} failed)"));
                }
                line
            })
            .collect();
        why.push_str(&format!(
            ". It did run: {}. That work is already in the tree — read the \
             files before writing them again, and finish what is missing \
             rather than starting over",
            ran.join(", ")
        ));
        why
    }
}

/// Drain the sub agent until its turn ends, keeping its prose, its spend, and
/// a ledger of what it did.
///
/// Payloads never cross back. Every tool *result* the sub agent saw stays in
/// its own journal, which is the context firewall: the point of delegating a
/// search is that the search results do not land in this conversation. A
/// capability name and an outcome are not results — they are the progress a
/// parent needs to tell "did nothing" from "did half of it", and without
/// them a sub agent that dies mid-task is indistinguishable from one that
/// never started.
///
/// The same two counts go to `progress` as they change, so a parent's client
/// can show a long run moving rather than only its age.
///
/// Adds to `report` rather than returning one, because a resumed sub agent
/// is the same run as far as its parent is concerned: what it said and did
/// before the failure is still what it said and did.
async fn collect(
    frames: &mut mpsc::Receiver<Envelope>,
    handle: &crate::handle::Handle,
    ticks: &mut tokio::sync::watch::Receiver<u32>,
    allowance: u32,
    progress: Option<&crate::tools::Progress>,
    report: &mut Report,
    watch: &Watch<'_>,
) {
    let words = watch.table.words();
    let stop = watch
        .table
        .get(watch.id)
        .map(|e| e.stop.clone())
        .unwrap_or_default();
    let mut deadline: Option<tokio::time::Instant> = None;
    let quiet = watch
        .check_in
        .map_or(std::time::Duration::ZERO, |c| c.quiet);
    report.last_activity.get_or_insert_with(Instant::now);
    loop {
        // Not while it waits on its question: the ask deadline is its clock.
        let running = !quiet.is_zero()
            && watch
                .table
                .with(watch.id, |e| e.phase == Phase::Running)
                .unwrap_or(false);
        let quiet_at = report
            .last_activity
            .filter(|at| running && report.quiet_sent != Some(*at))
            .map(|at| tokio::time::Instant::from_std(at + quiet));
        tokio::select! {
            envelope = frames.recv() => {
                let Some(envelope) = envelope else {
                    report.lost = report.disposition.is_none();
                    break;
                };
                if absorb(envelope.frame, report, Instant::now()) {
                    let gave_up = watch
                        .table
                        .with(watch.id, |e| matches!(e.phase, Phase::GaveUp(_)))
                        .unwrap_or(false);
                    if gave_up || !asked(report) {
                        break;
                    }
                    report.disposition = None;
                    deadline = Some(tokio::time::Instant::now() + watch.ask_deadline);
                    watch.table.with(watch.id, |e| e.phase = Phase::Asking);
                    wake(
                        watch.table,
                        watch.id,
                        progress,
                        format!("{} {}", words.asked, watch.id),
                    )
                    .await;
                } else if report.faulted && ended_after_error(frames, handle, report).await {
                    break;
                }
            }
            Ok(()) = ticks.changed() => {
                report.last_activity = Some(Instant::now());
                let n = *ticks.borrow();
                if watch.check_in.is_some_and(|c| c.due(n, allowance)) {
                    let text = format!(
                        "{} {}: {n} of {allowance} model calls, {} tool calls.",
                        words.check_in,
                        watch.id,
                        report.ledger.len()
                    );
                    wake(watch.table, watch.id, progress, text).await;
                }
            }
            () = tokio::time::sleep_until(deadline.unwrap_or_else(tokio::time::Instant::now)),
                if deadline.is_some() =>
            {
                deadline = None;
                let unanswered = watch
                    .table
                    .with(watch.id, |e| {
                        let still = e.phase == Phase::Asking;
                        if still {
                            e.phase = Phase::Running;
                            e.question = None;
                        }
                        still
                    })
                    .unwrap_or(false);
                if let (true, Some(msg)) = (unanswered, watch.table.next_msg(watch.id)) {
                    let _ = handle
                        .frame(ClientFrame::Message {
                            text: words.no_answer.clone(),
                            interrupt: false,
                            client_msg_id: msg,
                            attachments: vec![],
                        })
                        .await;
                }
            }
            () = tokio::time::sleep_until(quiet_at.unwrap_or_else(tokio::time::Instant::now)),
                if quiet_at.is_some() =>
            {
                report.quiet_sent = report.last_activity;
                let now = Instant::now();
                let since = |at: Instant| now.saturating_duration_since(at).as_secs();
                let waiting = if report.waiting_on.is_empty() {
                    "its model".to_string()
                } else {
                    report
                        .waiting_on
                        .iter()
                        .map(|(_, capability, at)| {
                            format!("{} for {}s", capability.as_str(), since(*at))
                        })
                        .collect::<Vec<_>>()
                        .join(", ")
                };
                let text = format!(
                    "{} {}: quiet for {}s, waiting on {waiting}, {} of {allowance} model calls, {} tool calls.",
                    words.check_in,
                    watch.id,
                    report.last_activity.map_or(0, since),
                    *ticks.borrow(),
                    report.ledger.len()
                );
                wake(watch.table, watch.id, progress, text).await;
            }
            () = stop.notified(), if deadline.is_some() => {
                let asking = watch
                    .table
                    .with(watch.id, |e| e.phase == Phase::Asking)
                    .unwrap_or(false);
                if asking {
                    report.disposition = Some(golem_core::types::Terminal::Abandoned {
                        cause: golem_core::types::AbandonCause::Cancelled,
                    });
                    break;
                }
            }
        }
        // Not `borrow_and_update`: marking a tick seen here, after another
        // arm, would hide it from the ticks arm and skip its check-in.
        let model_calls = *ticks.borrow();
        watch.table.with(watch.id, |e| {
            e.model_calls = model_calls;
            e.ledger.clone_from(&report.ledger);
            e.said.clone_from(&report.said);
            if let Some(at) = report.last_activity {
                e.last_activity = at;
            }
            e.waiting_on = report
                .waiting_on
                .iter()
                .map(|(_, capability, at)| (*capability, *at))
                .collect();
        });
        if let Some(progress) = progress {
            progress.report(golem_core::protocol::RunProgress {
                model_calls,
                model_allowance: allowance,
                tool_calls: u32::try_from(report.ledger.len()).unwrap_or(u32::MAX),
            });
        }
    }
    report.said = report.said.trim().to_string();
}

/// Whether the run ended on a question rather than finishing.
fn asked(report: &Report) -> bool {
    matches!(
        report.disposition,
        Some(golem_core::types::Terminal::Suspended {
            cause: golem_core::types::SuspendCause::Question,
            ..
        })
    )
}

/// Ask the session agent for a turn on sub agent `id`'s behalf.
async fn wake(
    table: &SubAgents,
    id: u128,
    progress: Option<&crate::tools::Progress>,
    text: String,
) {
    if let (Some(progress), Some(msg)) = (progress, table.next_msg(id)) {
        progress.wake(text, msg).await;
    }
}

/// Fold one frame into `report`. True when it ended the run.
fn absorb(frame: ServerFrame, report: &mut Report, now: Instant) -> bool {
    match frame {
        ServerFrame::Token { text } => {
            report.said.push_str(&text);
            report.last_activity = Some(now);
        }
        ServerFrame::ToolStarted { effect, capability } => {
            report.waiting_on.push((effect, capability, now));
            report.last_activity = Some(now);
        }
        ServerFrame::ToolResult(view) => {
            report
                .waiting_on
                .retain(|(effect, ..)| *effect != view.effect);
            report.ledger.push(Call {
                capability: view.capability,
                outcome: view.outcome,
                result_event: view.result_event,
            });
            report.last_activity = Some(now);
        }
        ServerFrame::Terminal {
            counters,
            disposition,
        } => {
            report.counters = counters;
            report.disposition = Some(disposition);
            report.faulted = false;
            return true;
        }
        ServerFrame::Error { .. } => report.faulted = true,
        _ => {}
    }
    false
}

/// Whether the run an error frame reported on is over.
///
/// An error closes a run when one was open, and then a terminal follows it;
/// otherwise nothing does. The actor emits both before it reads its next
/// command, so once a snapshot has answered, a terminal that is coming is
/// already in the channel — and waiting for one that is not would hang the
/// parent's call for good.
async fn ended_after_error(
    frames: &mut mpsc::Receiver<Envelope>,
    handle: &crate::handle::Handle,
    report: &mut Report,
) -> bool {
    let Ok(snapshot) = handle.snapshot().await else {
        return true;
    };
    while let Ok(envelope) = frames.try_recv() {
        if absorb(envelope.frame, report, Instant::now()) {
            return true;
        }
    }
    report.faulted = false;
    snapshot.phase != golem_core::reducer::Phase::Running
}

/// Assemble the sub agent's system text from the root's words.
///
/// Order is this crate's decision — persona, then morals, then the tool list,
/// then the allowance — because that is structure. Every string being joined
/// came from [`Prose`], the resolved `hands`, or the allowance, so nothing
/// here is authored by the library. Nothing from the session agent's prompt
/// or transcript appears either, which is the context firewall.
fn prompt(persona: &str, prose: &Prose, hands: &[CapabilityId], allowance: u32) -> String {
    let mut out = persona.to_string();
    if !prose.morals.is_empty() {
        out.push_str("\n\n");
        out.push_str(&prose.morals);
    }
    if !hands.is_empty() && !prose.hands_heading.is_empty() {
        let names: Vec<&str> = hands.iter().map(|h| h.as_str()).collect();
        out.push_str("\n\n");
        out.push_str(&prose.hands_heading);
        out.push_str(&names.join(", "));
    }
    if !prose.allowance_heading.is_empty() {
        out.push_str("\n\n");
        out.push_str(&prose.allowance_heading);
        out.push_str(&allowance.to_string());
    }
    out
}

/// Parse and check `hands`, refusing anything that would widen authority.
///
/// The mutating/egress rule is R14 one hop out: a session agent whose control
/// flow is untrusted may not hand a sub agent a write or egress capability.
/// Doing it through a sub agent rather than directly would launder exactly the
/// authority the rule withholds, and the sub agent's own label would be clean
/// because it has not read anything yet.
///
/// Checked here rather than by tainting the sub agent, because a session's
/// flow only moves by folding a capability result — booting one pre-tainted
/// would mean journaling a synthetic result claiming it read something it did
/// not. The parent-side check needs no such lie: the label already exists on
/// `request.pc_label`, where the reducer stamped it.
fn read_hands(
    profile: &Profile,
    profiles: &Profiles,
    profile_name: &str,
    args: &serde_json::Value,
    pc_label: FlowLabel,
) -> Result<Vec<CapabilityId>, String> {
    let listed = read_list(args, arg::HANDS);
    if listed.is_empty() {
        if profile.tools.specs().is_empty() {
            return Ok(Vec::new());
        }
        return Err("hands is required: name the tools the sub agent may call".to_string());
    }
    let tainted = pc_label.is_untrusted_control();
    let mut out = Vec::new();
    for name in &listed {
        let id = profile.tools.registry().parse(name).ok_or_else(|| {
            if profiles
                .by_name
                .iter()
                .any(|(n, p)| n != profile_name && p.tools.registry().parse(name).is_some())
            {
                format!("\"{name}\" is not in profile \"{profile_name}\"")
            } else {
                format!("unknown tool name {name:?} in hands")
            }
        })?;
        let decl = profile.tools.registry().get(id);
        // Depth is bounded by construction rather than by a counter: a sub
        // agent with nothing that delegates cannot start one. Read from the
        // declaration so a root's own delegating capability is bounded too.
        if decl.is_some_and(|decl| decl.behavior == Behavior::Delegates) {
            return Err("a sub agent may not delegate further".to_string());
        }
        if crate::supervise::SUPERVISING.contains(&id) {
            return Err("a sub agent may not supervise other sub agents".to_string());
        }
        // The declaration is the authority on what meets the untrusted-control
        // rule, never the id.
        let dangerous =
            decl.is_some_and(|decl| profile.tools.registry().meets_untrusted_control(decl));
        if tainted && dangerous {
            return Err(format!(
                "cannot delegate {name:?}: you have read untrusted content, so you may not \
                 hand out a write or egress capability"
            ));
        }
        out.push(id);
    }
    Ok(out)
}

/// Read a list argument that the schema declared as a string.
///
/// [`ToolSpec::of_strings`](golem_core::model::ToolSpec::of_strings) types
/// every parameter as `"type": "string"`, so a model told about `hands` sends
/// `"search_docs, read_files"` and is right to. Demanding a JSON array here
/// refused every well-formed call — a live Opus tried three encodings, got the
/// same "hands is required" each time, and correctly concluded the tool was
/// broken. It was.
///
/// Both shapes are accepted: the declared string, split on commas and
/// whitespace, and a real array for a model that sends one anyway. Blank is
/// empty, which matters because `of_strings` also marks every parameter
/// `required` — so an optional argument arrives as `""` rather than absent.
fn read_list(args: &serde_json::Value, key: &str) -> Vec<String> {
    match args.get(key) {
        Some(serde_json::Value::Array(items)) => items
            .iter()
            .filter_map(|v| v.as_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect(),
        Some(serde_json::Value::String(raw)) => raw
            .split([',', '\n', ' ', '\t'])
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect(),
        _ => Vec::new(),
    }
}

/// Read a string argument, treating blank as absent.
///
/// Same cause as [`read_list`]: every declared parameter is `required`, so a
/// model that does not want to choose a model sends `""`.
pub(crate) fn read_text<'a>(args: &'a serde_json::Value, key: &str) -> Option<&'a str> {
    args.get(key)
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

/// Narrow the scope, or inherit it exactly when the call does not ask.
///
/// When both parent and request have no globs, the child is unscoped too.
/// Refused rather than clamped when the request falls outside: clamping would
/// let a wrong request succeed quietly as a narrower one, and a model that
/// asked for the wrong tree should learn that it did.
fn narrow_scope(
    parent: &TrustedScope,
    args: &serde_json::Value,
    child: SessionId,
) -> Result<TrustedScope, String> {
    let mut requested = read_list(args, arg::GLOBS);
    if requested.is_empty() {
        if parent.globs().is_empty() {
            return parent.narrow_empty(child).map_err(|_| {
                "requested scope is outside your own; delegation refused".to_string()
            });
        }
        // `narrow` allows equality, so omitting `globs` means "the same
        // authority as me" rather than "no restriction".
        requested = parent.globs().to_vec();
    }
    parent
        .narrow(requested, child)
        .map_err(|_| "requested scope is outside your own; delegation refused".to_string())
}

fn ok(call: &AsyncCall, text: &str, counters: RunCounters) -> CapabilityResult {
    CapabilityResult {
        effect: call.request.effect.clone(),
        capability: call.request.capability,
        outcome: Outcome::Ok,
        payload: Payload::inline_text(text, Class::Operational),
        classification: Class::Operational,
        // Restamped from the declaration at the seam, so this is a
        // placeholder rather than a claim about what the sub agent read.
        trust: Trust::Trusted,
        subtree: Some(counters),
        block: call.request.block,
    }
}

fn fail(call: &AsyncCall, why: &str) -> CapabilityResult {
    CapabilityResult {
        effect: call.request.effect.clone(),
        capability: call.request.capability,
        outcome: Outcome::Failed,
        payload: Payload::inline_text(why, Class::Operational),
        classification: Class::Operational,
        trust: Trust::Trusted,
        subtree: None,
        block: call.request.block,
    }
}

/// A failure by a sub agent that ran: the spend is reported with it.
///
/// Separate from [`fail`] because `subtree` is the parent's only record of
/// what a delegation cost, and dropping it on the failure path means a run
/// that burned an allowance is accounted for as free.
fn spent(call: &AsyncCall, why: &str, counters: RunCounters) -> CapabilityResult {
    CapabilityResult {
        subtree: Some(counters),
        ..fail(call, why)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::type_complexity)]
mod tests {
    use super::*;
    use crate::handle::tests::spoken;
    use crate::models::SharedModel;
    use crate::tools::Grant;
    use golem_core::journal::MemoryJournal;
    use golem_core::model::{ModelEvent, ScriptedModel};
    use golem_core::types::{
        BlockIndex, BudgetAllowance, ChildHint, DispatchRequest, EffectId, EffectPath, EpochId,
        Seq, SubjectId, TenantId,
    };
    use std::sync::Arc;

    fn parent_scope() -> TrustedScope {
        TrustedScope::resolve(
            TenantId::from_raw(1),
            SubjectId::from_raw(1),
            SessionId::from_raw(1),
            vec!["docs/**".to_string(), "src/**".to_string()],
            0,
        )
    }

    fn call(args: serde_json::Value) -> AsyncCall {
        call_with_scope(args, parent_scope())
    }

    fn parent_scope_unscoped() -> TrustedScope {
        TrustedScope::resolve(
            TenantId::from_raw(1),
            SubjectId::from_raw(1),
            SessionId::from_raw(1),
            Vec::new(),
            0,
        )
    }

    fn call_unscoped(args: serde_json::Value) -> AsyncCall {
        call_with_scope(args, parent_scope_unscoped())
    }

    fn call_with_scope(args: serde_json::Value, scope: TrustedScope) -> AsyncCall {
        let label = FlowLabel::new(Class::Operational, Trust::Trusted);
        AsyncCall {
            request: DispatchRequest {
                effect: EffectId::new(
                    SessionId::from_raw(1),
                    EpochId::INITIAL,
                    Seq::from_raw(1),
                    EffectPath::root(0),
                ),
                capability: CapabilityId::Delegate,
                args,
                initiator_is_model: true,
                nested: false,
                pc_label: label,
                arg_label: label,
                classification_ceiling: Class::CustomerContent,
                mutating: false,
                block: BlockIndex::from_raw(0),
            },
            scope,
            grant: Some(Grant {
                child: SessionId::from_raw(2),
                hint: ChildHint::from_raw(1),
                allowance: BudgetAllowance::new(4, 8),
                trace: golem_core::trace::Tracing::off(),
            }),
            progress: None,
            control: crate::tools::CallControl::default(),
        }
    }

    fn says(text: &str) -> SharedModel {
        Arc::new(ScriptedModel {
            events: vec![
                ModelEvent::Text {
                    text: text.to_string(),
                },
                ModelEvent::End,
            ],
        })
    }

    fn delegation() -> Delegation<MemoryJournal> {
        let mut models = Models::new("sonnet");
        models.add("sonnet", |_| says("cheap answer"));
        models.add("opus", |_| says("dear answer"));
        let mut tools = Tools::new();
        tools
            .add_text("search_docs", |_| async { "doc hit".to_string() })
            .expect("register");
        tools
            .add_text("read_files", |_| async { "file body".to_string() })
            .expect("register");
        // Described as well as registered: a tool is only ever *offered* to a
        // model once it has words, so a fixture that skipped this would grant
        // hands no model was told about.
        for name in ["search_docs", "read_files"] {
            tools.describe(name, "a mock", &[]).expect("describe");
        }
        Delegation {
            models,
            profiles: Profiles::one("You are a focused assistant.", tools),
            prose: Prose {
                morals: String::new(),
                hands_heading: "Tools you may call: ".to_string(),
                allowance_heading: String::new(),
                closing_heading: String::new(),
                resume: String::new(),
            },
            journal: MemoryJournal::new(),
            queue_deadline: crate::actor::QUEUE_DEADLINE,
            check_in: None,
            ask_deadline: std::time::Duration::from_secs(600),
        }
    }

    /// Every test here reaches `delegate` the way `install` wires it.
    fn tool(d: Delegation<MemoryJournal>) -> impl Fn(AsyncCall) -> BoxFuture {
        super::tool(d, SubAgents::new(crate::supervise::tests::words()))
    }

    fn text_of(result: &CapabilityResult) -> String {
        result.payload.as_text().unwrap_or_default().to_string()
    }

    /// Calls `read_files` every turn and keeps the last turn it was shown.
    struct Reading(Arc<std::sync::Mutex<Vec<String>>>);

    impl golem_core::model::ModelPort for Reading {
        fn complete(
            &self,
            turns: &[golem_core::model::Turn],
        ) -> Result<Vec<ModelEvent>, golem_core::model::ModelError> {
            let last = turns.last().map(|t| t.text.clone()).unwrap_or_default();
            self.0.lock().unwrap().push(last);
            Ok(vec![
                crate::handle::tests::tool_use(CapabilityId::ReadFiles, 0),
                ModelEvent::End,
            ])
        }
    }

    fn reading(d: &mut Delegation<MemoryJournal>) -> Arc<std::sync::Mutex<Vec<String>>> {
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let shared = seen.clone();
        let mut models = Models::new("sonnet");
        models.add("sonnet", move |_| Arc::new(Reading(shared.clone())));
        d.models = models;
        seen
    }

    /// A model may spend less than it was granted, never more. A reviewer
    /// on the whole 160 used 114 of them checking every snippet in a plan.
    #[test]
    fn a_sub_agent_may_be_given_fewer_model_calls_and_never_more() {
        let asked = |v: serde_json::Value| read_model_calls(&v, 160);
        assert_eq!(asked(serde_json::json!({})), Ok(160));
        assert_eq!(asked(serde_json::json!({"model_calls": ""})), Ok(160));
        assert_eq!(asked(serde_json::json!({"model_calls": "60"})), Ok(60));
        assert_eq!(asked(serde_json::json!({"model_calls": 60})), Ok(60));
        assert_eq!(asked(serde_json::json!({"model_calls": 500})), Ok(160));
        assert_eq!(
            asked(serde_json::json!({"model_calls": 1})),
            Ok(golem_core::types::MIN_MAX_MODEL_CALLS),
            "told a number below the floor the reducer enforces anyway"
        );
        for bad in [
            serde_json::json!({"model_calls": "0"}),
            serde_json::json!({"model_calls": "lots"}),
            serde_json::json!({"model_calls": -5}),
            serde_json::json!({"model_calls": [60]}),
        ] {
            assert!(asked(bad.clone()).is_err(), "accepted {bad}");
        }
    }

    /// Stopped by its allowance, a sub agent has narration and no verdict.
    /// Told on its last few calls, it can spend one on the report.
    #[tokio::test]
    async fn a_sub_agent_is_told_when_its_last_calls_are_near() {
        let mut d = delegation();
        d.prose.closing_heading = "Write your report now. Calls left: ".to_string();
        let seen = reading(&mut d);
        tool(d)(call(serde_json::json!({
            "task": "review the plan",
            "hands": ["read_files"]
        })))
        .await;

        let seen = seen.lock().unwrap().clone();
        assert_eq!(seen.len(), 4, "the grant is four model calls: {seen:?}");
        assert!(!seen[0].contains("Calls left"), "{:?}", seen[0]);
        assert!(seen[1].ends_with("Calls left: 3"), "{:?}", seen[1]);
        assert!(seen[3].ends_with("Calls left: 1"), "{:?}", seen[3]);
        assert!(
            seen[1].starts_with("read_files ["),
            "the note rides on the result rather than standing alone as \
             someone speaking: {:?}",
            seen[1]
        );
    }

    /// Reads once, then has its replies cut off at the output limit until
    /// `ok_from`, after which it reports. Keeps the last turn of each call.
    struct CutOff {
        calls: std::sync::atomic::AtomicU32,
        ok_from: u32,
        seen: Arc<std::sync::Mutex<Vec<String>>>,
        /// Optional release for the first cut-off reply.
        release: Option<Arc<std::sync::Mutex<std::sync::mpsc::Receiver<()>>>>,
    }

    impl golem_core::model::ModelPort for CutOff {
        fn complete(
            &self,
            turns: &[golem_core::model::Turn],
        ) -> Result<Vec<ModelEvent>, golem_core::model::ModelError> {
            let n = self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
            let last = turns.last().map(|t| t.text.clone()).unwrap_or_default();
            self.seen.lock().unwrap().push(last);
            match n {
                1 => Ok(vec![
                    crate::handle::tests::tool_use(CapabilityId::ReadFiles, 0),
                    ModelEvent::End,
                ]),
                n if n < self.ok_from => {
                    if n == 2 {
                        if let Some(release) = &self.release {
                            release
                                .lock()
                                .unwrap()
                                .recv_timeout(std::time::Duration::from_secs(10))
                                .unwrap();
                        }
                    }
                    Err(golem_core::model::ModelError::Truncated)
                }
                _ => Ok(vec![
                    ModelEvent::Text {
                        text: "the report".to_string(),
                    },
                    ModelEvent::End,
                ]),
            }
        }
    }

    fn cut_off(
        d: &mut Delegation<MemoryJournal>,
        ok_from: u32,
    ) -> Arc<std::sync::Mutex<Vec<String>>> {
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let shared = seen.clone();
        let mut models = Models::new("sonnet");
        models.add("sonnet", move |_| {
            Arc::new(CutOff {
                calls: std::sync::atomic::AtomicU32::new(0),
                ok_from,
                seen: shared.clone(),
                release: None,
            })
        });
        d.models = models;
        seen
    }

    /// The live failure: an investigator's report ran past the output limit
    /// and the parent got "model failed" and nothing else — not its reads,
    /// not its spend. A session survives that because the next message
    /// continues it; a sub agent is sent one.
    #[tokio::test]
    async fn a_sub_agent_whose_reply_was_cut_off_carries_on() {
        let mut d = delegation();
        d.prose.resume = "Carry on, shorter.".to_string();
        let seen = cut_off(&mut d, 3);
        let out = tool(d)(call(serde_json::json!({
            "task": "find every construction site",
            "hands": ["read_files"]
        })))
        .await;

        assert_eq!(out.outcome, Outcome::Ok, "{}", text_of(&out));
        assert_eq!(text_of(&out), "the report");
        let seen = seen.lock().unwrap().clone();
        assert_eq!(seen.len(), 3, "{seen:?}");
        assert_eq!(
            seen[2], "Carry on, shorter.",
            "resumed with the root's words"
        );
    }

    /// A quiet stretch that began before a fault is one stretch: resuming
    /// the sub agent does not wake the parent a second time for it.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_resume_does_not_repeat_a_quiet_check_in() {
        let mut d = delegation();
        d.prose.resume = "Carry on, shorter.".to_string();
        d.check_in = Some(crate::supervise::CheckIn {
            every_model_calls: 0,
            near_allowance: false,
            quiet: std::time::Duration::from_millis(60),
        });
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let release_rx = Arc::new(std::sync::Mutex::new(release_rx));
        let mut models = Models::new("sonnet");
        models.add("sonnet", move |_| {
            Arc::new(CutOff {
                calls: std::sync::atomic::AtomicU32::new(0),
                ok_from: 3,
                seen: Arc::default(),
                release: Some(release_rx.clone()),
            })
        });
        d.models = models;
        let (tx, mut notes) = tokio::sync::mpsc::channel(64);
        let mut c = call(serde_json::json!({
            "task": "find every construction site",
            "hands": ["read_files"]
        }));
        c.progress = Some(crate::tools::Progress::new(c.request.effect.clone(), tx));
        let run = tokio::spawn(tool(d)(c));
        let mut wakes = Vec::new();
        tokio::time::timeout(std::time::Duration::from_secs(5), async {
            while let Some((_, note)) = notes.recv().await {
                if let crate::tools::Note::Wake { text, .. } = note {
                    if text.contains("2 of 4 model calls") {
                        wakes.push(text);
                        return;
                    }
                }
            }
            panic!("notes closed before quiet wake");
        })
        .await
        .expect("quiet wake timed out");
        release_tx.send(()).unwrap();
        let out = tokio::time::timeout(std::time::Duration::from_secs(5), run)
            .await
            .expect("delegation timed out")
            .unwrap();
        assert_eq!(text_of(&out), "the report");
        while let Ok((_, note)) = notes.try_recv() {
            if let crate::tools::Note::Wake { text, .. } = note {
                if text.contains("2 of 4 model calls") {
                    wakes.push(text);
                }
            }
        }
        assert_eq!(wakes.len(), 1, "one wake for one quiet stretch: {wakes:?}");
        assert!(wakes[0].contains("quiet for"), "{wakes:?}");
    }

    /// And a reply that is cut off every time is given up on, with what the
    /// sub agent did and spent rather than a bare error.
    #[tokio::test]
    async fn a_sub_agent_cut_off_every_time_reports_what_it_did() {
        let mut d = delegation();
        d.prose.resume = "Carry on, shorter.".to_string();
        let seen = cut_off(&mut d, u32::MAX);
        let out = tool(d)(call(serde_json::json!({
            "task": "find every construction site",
            "hands": ["read_files"]
        })))
        .await;

        assert_eq!(out.outcome, Outcome::Failed);
        assert_eq!(
            seen.lock().unwrap().len(),
            2 + RESUMES as usize,
            "one read, one cut off, then one per resume"
        );
        let said = text_of(&out);
        assert!(
            said.contains("read_files"),
            "the ledger was dropped: {said}"
        );
        assert!(
            out.subtree.is_some_and(|c| c.self_model_calls > 0),
            "a sub agent that spent its calls was accounted for as free"
        );
    }

    /// Twelve minutes into a review, elapsed time was all a user could see,
    /// which does not tell slow from hung.
    #[tokio::test]
    async fn a_running_sub_agent_says_how_far_it_has_got() {
        let mut d = delegation();
        let _ = reading(&mut d);
        let (tx, mut rx) = mpsc::channel(64);
        let mut c = call(serde_json::json!({
            "task": "review the plan",
            "hands": ["read_files"]
        }));
        c.progress = Some(crate::tools::Progress::new(c.request.effect.clone(), tx));
        tool(d)(c).await;

        let mut reports = Vec::new();
        while let Ok((_, note)) = rx.try_recv() {
            if let crate::tools::Note::Progress(report) = note {
                reports.push(report);
            }
        }
        assert!(reports.len() > 1, "reported once or never: {reports:?}");
        assert_eq!(
            reports.last(),
            Some(&golem_core::protocol::RunProgress {
                model_calls: 4,
                model_allowance: 4,
                tool_calls: 4,
            }),
            "{reports:?}"
        );
    }

    /// A model that only ever calls a tool, and never speaks.
    ///
    /// What a sub agent handed "create these six files" does: every turn is
    /// an `apply_patch`, and the allowance runs out before it reaches the
    /// turn where it would have said what it did.
    fn only_ever_calls(name: CapabilityId) -> SharedModel {
        Arc::new(ScriptedModel {
            events: vec![crate::handle::tests::tool_use(name, 0), ModelEvent::End],
        })
    }

    /// The live failure, twice in one session: two sub agents wrote real
    /// files, neither said a word, and both came back as
    /// "ended without reporting anything" with no counters. The parent read
    /// that as nothing having happened and rebuilt the app on top of the
    /// files they had already written.
    #[tokio::test]
    async fn a_sub_agent_that_never_speaks_still_reports_what_it_did() {
        let mut d = delegation();
        d.models = {
            let mut models = Models::new("sonnet");
            models.add("sonnet", |_| only_ever_calls(CapabilityId::ReadFiles));
            models
        };
        let out = tool(d)(call(serde_json::json!({
            "task": "scaffold the app",
            "hands": ["read_files"]
        })))
        .await;

        assert_eq!(out.outcome, Outcome::Failed, "it did not report");
        let said = text_of(&out);
        assert!(
            said.contains("read_files"),
            "the parent is not told what ran: {said}"
        );
        assert!(
            said.contains("already in the tree"),
            "the parent is not warned off redoing the work: {said}"
        );
        assert!(
            out.subtree.is_some_and(|c| c.self_model_calls > 0),
            "a run that spent an allowance was accounted for as free"
        );
    }

    /// Historical session 1 (2026-10-06): a plan reviewer narrated every step
    /// ("Let's check…", "Confirmed…") and spent all 160 model calls without
    /// reaching a verdict. Its narration came back as an `Ok` report and the
    /// parent applied it as the review. Talk is not a finish.
    #[tokio::test]
    async fn a_sub_agent_that_runs_out_mid_task_is_not_reported_as_done() {
        let mut d = delegation();
        d.models = {
            let mut models = Models::new("sonnet");
            models.add("sonnet", |_| {
                Arc::new(ScriptedModel {
                    events: vec![
                        ModelEvent::Text {
                            text: "Let's check the next file.".into(),
                        },
                        crate::handle::tests::tool_use(CapabilityId::ReadFiles, 1),
                        ModelEvent::End,
                    ],
                })
            });
            models
        };
        let out = tool(d)(call(serde_json::json!({
            "task": "review the plan",
            "hands": ["read_files"]
        })))
        .await;

        assert_eq!(out.outcome, Outcome::Failed, "it did not finish");
        let said = text_of(&out);
        assert!(
            said.contains("Budget"),
            "the parent is not told why: {said}"
        );
        assert!(
            said.contains("not its conclusion") && said.contains("Let's check the next file."),
            "what it said is passed on, labelled as progress: {said}"
        );
    }

    /// The default when the call does not choose. Precedence tiers one and two
    /// both arrive as this same argument, so this is the only tier the code
    /// decides rather than instructs.
    #[tokio::test]
    async fn an_omitted_model_uses_the_default() {
        let out = tool(delegation())(call(serde_json::json!({
            "task": "look into the flake",
            "hands": ["search_docs"]
        })))
        .await;
        assert_eq!(out.outcome, Outcome::Ok, "{}", text_of(&out));
        assert_eq!(text_of(&out), "cheap answer");
    }

    /// A sub agent is its own Langfuse session, linked back to the call
    /// that started it.
    #[tokio::test]
    async fn a_sub_agent_traces_to_its_parents_sink_with_an_origin() {
        use golem_core::trace::{TraceOrigin, Tracing};

        let sink = Arc::new(crate::observe::tests::Recording::default());
        let origin = TraceOrigin {
            session: golem_core::types::SessionKey::new(
                TenantId::from_raw(1),
                SubjectId::from_raw(1),
                SessionId::from_raw(1),
            ),
            seq: Seq::from_raw(1),
        };
        let mut traced = call(serde_json::json!({
            "task": "look into the flake",
            "hands": ["search_docs"]
        }));
        if let Some(grant) = traced.grant.as_mut() {
            grant.trace = Tracing::to(sink.clone(), false).child(origin);
        }
        let out = tool(delegation())(traced).await;
        assert_eq!(out.outcome, Outcome::Ok, "{}", text_of(&out));

        let seen = sink.taken();
        assert!(!seen.is_empty(), "the sub agent's model call was traced");
        for o in &seen {
            assert_eq!(o.origin, Some(origin));
            assert_eq!(
                o.key.session,
                SessionId::from_raw(2),
                "the child's own session"
            );
        }
    }

    /// A user asking for one model by name reaches the sub agent only if the
    /// session agent's choice is honoured here.
    #[tokio::test]
    async fn a_named_model_is_the_one_that_runs() {
        let out = tool(delegation())(call(serde_json::json!({
            "task": "look into the flake",
            "hands": ["search_docs"],
            "model": "opus"
        })))
        .await;
        assert_eq!(text_of(&out), "dear answer");
    }

    #[tokio::test]
    async fn an_unregistered_model_is_refused_not_substituted() {
        let out = tool(delegation())(call(serde_json::json!({
            "task": "t",
            "hands": ["search_docs"],
            "model": "haiku"
        })))
        .await;
        assert_eq!(out.outcome, Outcome::Failed);
        assert!(text_of(&out).contains("haiku"), "{}", text_of(&out));
    }

    #[tokio::test]
    async fn an_unscoped_parent_delegates_when_the_call_names_no_globs() {
        let out = tool(delegation())(call_unscoped(serde_json::json!({
            "task": "look into the flake", "hands": ["search_docs"]
        })))
        .await;
        assert_eq!(out.outcome, Outcome::Ok, "{}", text_of(&out));
    }

    #[tokio::test]
    async fn an_unscoped_parent_still_refuses_a_named_glob() {
        let out = tool(delegation())(call_unscoped(serde_json::json!({
            "task": "t", "hands": ["search_docs"], "globs": "docs/**"
        })))
        .await;
        assert_eq!(out.outcome, Outcome::Failed);
        assert!(text_of(&out).contains("outside your own"));
    }

    /// Subtract, never add.
    #[tokio::test]
    async fn a_glob_outside_the_parent_is_refused() {
        let out = tool(delegation())(call(serde_json::json!({
            "task": "t",
            "hands": ["search_docs"],
            "globs": ["secrets/**"]
        })))
        .await;
        assert_eq!(out.outcome, Outcome::Failed);
        assert!(text_of(&out).contains("scope"), "{}", text_of(&out));
    }

    #[tokio::test]
    async fn a_glob_inside_the_parent_is_accepted() {
        let out = tool(delegation())(call(serde_json::json!({
            "task": "t",
            "hands": ["search_docs"],
            "globs": ["docs/**"]
        })))
        .await;
        assert_eq!(out.outcome, Outcome::Ok, "{}", text_of(&out));
    }

    #[tokio::test]
    async fn a_hand_the_parent_does_not_hold_is_refused() {
        let out = tool(delegation())(call(serde_json::json!({
            "task": "t",
            "hands": ["promote_build"]
        })))
        .await;
        assert_eq!(out.outcome, Outcome::Failed);
        assert!(text_of(&out).contains("promote_build"), "{}", text_of(&out));
    }

    /// Depth is bounded by construction rather than by a counter.
    #[tokio::test]
    async fn a_sub_agent_cannot_delegate() {
        let out = tool(delegation())(call(serde_json::json!({
            "task": "t",
            "hands": ["delegate"]
        })))
        .await;
        assert_eq!(out.outcome, Outcome::Failed);
        assert!(text_of(&out).contains("delegate"), "{}", text_of(&out));
    }

    /// A call with no grant never went through the actor's minting path, so
    /// something invoked this tool outside a dispatch.
    #[tokio::test]
    async fn a_call_without_a_grant_is_refused() {
        let mut c = call(serde_json::json!({"task": "t", "hands": ["search_docs"]}));
        c.grant = None;
        let out = tool(delegation())(c).await;
        assert_eq!(out.outcome, Outcome::Failed);
    }

    /// The obligation the context firewall creates: a sub agent cannot see the
    /// conversation, so an empty task delegates nothing.
    #[tokio::test]
    async fn an_empty_task_is_refused() {
        let out = tool(delegation())(call(serde_json::json!({
            "task": "   ",
            "hands": ["search_docs"]
        })))
        .await;
        assert_eq!(out.outcome, Outcome::Failed);
        assert!(text_of(&out).contains("task"), "{}", text_of(&out));
    }

    /// R24: the sub agent's spend comes home, so the session agent's terminal
    /// can split what it did itself from what it delegated.
    #[tokio::test]
    async fn the_result_carries_the_sub_agent_counters() {
        let out = tool(delegation())(call(serde_json::json!({
            "task": "look into the flake",
            "hands": ["search_docs"]
        })))
        .await;
        let counters = out.subtree.expect("a sub agent reported its spend");
        assert!(
            counters.self_model_calls >= 1,
            "at least the one model call that answered, got {counters:?}"
        );
    }

    /// R14, one hop out. A session agent that has read untrusted content is a
    /// confused deputy for it, and handing the write to a sub agent instead of
    /// doing it itself would launder exactly the authority the rule withholds.
    #[tokio::test]
    async fn a_tainted_session_agent_may_not_delegate_a_write() {
        let mut d = delegation();
        d.profiles
            .by_name
            .get_mut("default")
            .expect("default profile")
            .tools
            .add_declared(
                golem_core::capabilities::pack_workspace::apply_patch().mutating(true),
                |_: AsyncCall| async { unreachable!("refused before dispatch") },
            )
            .expect("register");
        let mut c = call(serde_json::json!({
            "task": "fix the failing test",
            "hands": ["apply_patch"]
        }));
        c.request.pc_label = FlowLabel::new(Class::Operational, Trust::Untrusted);
        let out = tool(d)(c).await;
        assert_eq!(out.outcome, Outcome::Failed);
        assert!(text_of(&out).contains("apply_patch"), "{}", text_of(&out));
    }

    /// Egress is subject to the same one-hop taint rule as mutation.
    #[tokio::test]
    async fn a_tainted_session_agent_may_not_delegate_egress() {
        let mut d = delegation();
        let send_notice = CapabilityId::from_static("send_notice");
        d.profiles
            .by_name
            .get_mut("default")
            .expect("default profile")
            .tools
            .add_declared(
                golem_core::capabilities::DeclBuilder::new(send_notice).egress(true),
                |_: AsyncCall| async { unreachable!("refused before dispatch") },
            )
            .expect("register");
        let mut c = call(serde_json::json!({
            "task": "send the customer a notice",
            "hands": ["send_notice"]
        }));
        c.request.pc_label = FlowLabel::new(Class::Operational, Trust::Untrusted);
        let out = tool(d)(c).await;
        assert_eq!(out.outcome, Outcome::Failed);
        assert!(text_of(&out).contains("send_notice"), "{}", text_of(&out));
    }

    /// The same session agent may still delegate a read. The rule is about
    /// mutation, not about distrusting everything a tainted session touches.
    #[tokio::test]
    async fn a_tainted_session_agent_may_still_delegate_a_read() {
        let mut c = call(serde_json::json!({
            "task": "summarise what the docs say about retries",
            "hands": ["search_docs"]
        }));
        c.request.pc_label = FlowLabel::new(Class::Operational, Trust::Untrusted);
        let out = tool(delegation())(c).await;
        assert_eq!(out.outcome, Outcome::Ok, "{}", text_of(&out));
    }

    /// A tainted session agent may delegate a read-back write when its
    /// untrusted reader is registered in the profile, while a plain write is
    /// still refused with the existing message.
    #[tokio::test]
    async fn a_tainted_session_agent_may_delegate_a_read_back_write() {
        let mut d = delegation();
        let board_read = CapabilityId::from_static("board_read");
        let board_note = CapabilityId::from_static("board_note");
        let plain_write = CapabilityId::from_static("plain_write");
        let profile = d
            .profiles
            .by_name
            .get_mut("default")
            .expect("default profile");
        profile
            .tools
            .add_declared(
                golem_core::capabilities::DeclBuilder::new(board_read).trust(Trust::Untrusted),
                |_: AsyncCall| async { unreachable!("not dispatched in this test") },
            )
            .expect("register");
        profile
            .tools
            .add_declared(
                golem_core::capabilities::DeclBuilder::new(board_note)
                    .mutating(true)
                    .read_back(board_read),
                |_: AsyncCall| async { unreachable!("not dispatched in this test") },
            )
            .expect("register");
        profile
            .tools
            .add_declared(
                golem_core::capabilities::DeclBuilder::new(plain_write).mutating(true),
                |_: AsyncCall| async { unreachable!("not dispatched in this test") },
            )
            .expect("register");

        let mut allow = call(serde_json::json!({
            "task": "leave a note on the board",
            "hands": ["board_read", "board_note"]
        }));
        allow.request.pc_label = FlowLabel::new(Class::Operational, Trust::Untrusted);
        let out = tool(d.clone())(allow).await;
        assert_eq!(out.outcome, Outcome::Ok, "{}", text_of(&out));

        let mut refuse = call(serde_json::json!({
            "task": "mutate directly",
            "hands": ["plain_write"]
        }));
        refuse.request.pc_label = FlowLabel::new(Class::Operational, Trust::Untrusted);
        let out = tool(d)(refuse).await;
        assert_eq!(out.outcome, Outcome::Failed);
        assert_eq!(
            text_of(&out),
            "cannot delegate \"plain_write\": you have read untrusted content, so you may not \
             hand out a write or egress capability"
        );
    }

    /// A clean session agent hands the write out normally, or the test above
    /// would be passing for the wrong reason.
    #[tokio::test]
    async fn a_clean_session_agent_may_delegate_a_write() {
        let mut d = delegation();
        d.profiles
            .by_name
            .get_mut("default")
            .expect("default profile")
            .tools
            .add_declared(
                golem_core::capabilities::pack_workspace::apply_patch().mutating(true),
                |_: AsyncCall| async { unreachable!("not dispatched in this test") },
            )
            .expect("register");
        let out = tool(d)(call(serde_json::json!({
            "task": "fix the failing test",
            "hands": ["apply_patch"]
        })))
        .await;
        assert_eq!(out.outcome, Outcome::Ok, "{}", text_of(&out));
    }

    /// The bug a live model found. `of_strings` declares every parameter as a
    /// string, so Opus sent `hands` as `"search_docs, read_files"` — correctly
    /// — and got "hands is required" back three times running.
    #[tokio::test]
    async fn hands_may_arrive_as_the_string_the_schema_asked_for() {
        let out = tool(delegation())(call(serde_json::json!({
            "task": "look into the flake",
            "hands": "search_docs, read_files"
        })))
        .await;
        assert_eq!(out.outcome, Outcome::Ok, "{}", text_of(&out));
    }

    /// And the array shape still works, for a model that sends one anyway.
    #[tokio::test]
    async fn hands_may_also_arrive_as_an_array() {
        let out = tool(delegation())(call(serde_json::json!({
            "task": "look into the flake",
            "hands": ["search_docs", "read_files"]
        })))
        .await;
        assert_eq!(out.outcome, Outcome::Ok, "{}", text_of(&out));
    }

    /// `of_strings` also marks every parameter `required`, so a model that
    /// does not want to narrow the scope or pick a model sends `""` rather
    /// than omitting the key. Blank has to mean absent or both defaults are
    /// unreachable.
    #[tokio::test]
    async fn a_blank_optional_argument_means_absent() {
        let out = tool(delegation())(call(serde_json::json!({
            "task": "look into the flake",
            "hands": "search_docs",
            "globs": "",
            "model": ""
        })))
        .await;
        assert_eq!(out.outcome, Outcome::Ok, "{}", text_of(&out));
        assert_eq!(text_of(&out), "cheap answer", "the default model ran");
    }

    /// A string glob list narrows just as an array one does.
    #[tokio::test]
    async fn globs_may_arrive_as_a_string_too() {
        let out = tool(delegation())(call(serde_json::json!({
            "task": "t",
            "hands": "search_docs",
            "globs": "secrets/**"
        })))
        .await;
        assert_eq!(
            out.outcome,
            Outcome::Failed,
            "a string glob is still checked: {}",
            text_of(&out)
        );
    }

    /// The reason [`arg`] exists. A caller writing the tool's description
    /// names these keys, and the parser reads these keys, so a misspelling
    /// between the two is a compile error rather than a refusal nobody can
    /// explain. This asserts the constants really are the strings the parser
    /// honours — nothing else in the file hardcodes them now.
    #[tokio::test]
    async fn the_exported_argument_names_are_the_ones_read() {
        let args = serde_json::json!({
            arg::TASK: "look into the flake",
            arg::PERSONA: "You are a reviewer.",
            arg::HANDS: "search_docs",
            arg::GLOBS: "docs/**",
            arg::MODEL: "opus",
            arg::MODEL_CALLS: "60",
        });
        let out = tool(delegation())(call(args)).await;
        assert_eq!(out.outcome, Outcome::Ok, "{}", text_of(&out));
        assert_eq!(
            text_of(&out),
            "dear answer",
            "every argument took effect, including the model name"
        );
    }

    /// `ALL` is what a caller iterates to pair each argument with a
    /// description, so a new argument that is not listed would silently never
    /// be described to the model.
    #[test]
    fn every_argument_is_listed_in_all() {
        assert_eq!(
            arg::ALL.len(),
            7,
            "a new argument needs adding to ALL or no caller will describe it"
        );
        for name in arg::ALL {
            assert!(!name.is_empty());
        }
    }

    /// The library authors none of the words. With empty prose a sub agent's
    /// system text is empty rather than falling back to something this crate
    /// made up, which is the property that keeps a caller's voice its own.
    #[test]
    fn empty_prose_means_the_library_invents_nothing() {
        let bare = prompt("", &Prose::default(), &[CapabilityId::SearchDocs], 60);
        assert!(
            bare.is_empty(),
            "a library with no words to say says nothing, got {bare:?}"
        );
    }

    /// And with prose supplied, the order is this crate's decision: persona,
    /// morals, then the tool list and allowance that vary per call.
    #[test]
    fn prose_is_assembled_in_the_order_this_crate_chooses() {
        let prose = Prose {
            morals: "Refuse to guess.".to_string(),
            hands_heading: "Tools you may call: ".to_string(),
            allowance_heading: "Model calls you may make: ".to_string(),
            closing_heading: "unused here".to_string(),
            resume: "unused here".to_string(),
        };
        let out = prompt(
            "You are a reviewer.",
            &prose,
            &[CapabilityId::SearchDocs, CapabilityId::ReadFiles],
            60,
        );
        assert_eq!(
            out,
            "You are a reviewer.\n\nRefuse to guess.\n\nTools you may call: search_docs, \
             read_files\n\nModel calls you may make: 60"
        );
    }

    /// The grant and the offering are one act. A sub agent given `hands` of
    /// one tool must be *told* it has one tool: being offered the parent's
    /// whole table and then refused by its own registry costs a turn on a
    /// refusal it could not have predicted.
    #[tokio::test]
    async fn a_sub_agent_is_only_offered_the_tools_it_was_granted() {
        /// Reports its own tool list as the sub agent's answer.
        struct Offered(Vec<String>);

        impl golem_core::model::ModelPort for Offered {
            fn complete(
                &self,
                _turns: &[golem_core::model::Turn],
            ) -> Result<Vec<ModelEvent>, golem_core::model::ModelError> {
                Ok(vec![
                    ModelEvent::Text {
                        text: self.0.join(", "),
                    },
                    ModelEvent::End,
                ])
            }
        }

        let mut models = Models::new("sonnet");
        models.add("sonnet", |offering| {
            std::sync::Arc::new(Offered(
                offering
                    .iter()
                    .map(|s| s.capability.as_str().to_string())
                    .collect(),
            ))
        });

        // The parent holds four; the call grants one.
        let mut d = delegation();
        d.models = models;
        let out = tool(d)(call(serde_json::json!({
            arg::TASK: "name your tools",
            arg::HANDS: "search_docs",
        })))
        .await;

        assert_eq!(out.outcome, Outcome::Ok, "{}", text_of(&out));
        assert_eq!(
            text_of(&out),
            "search_docs, ask_parent, give_up",
            "the grant plus the two tools every sub agent has, not the parent table"
        );
    }

    /// The other half of the depth rule. `delegate` is the *only* thing a sub
    /// agent may not do: it runs a full session loop, so a granted tool is
    /// dispatched, its result folded, and the model called again on a
    /// transcript containing it. Without this the grant was only ever tested
    /// by what it refuses.
    #[tokio::test]
    async fn a_sub_agent_calls_the_tools_it_was_granted() {
        /// One scripted turn per `complete`, so the loop can terminate.
        ///
        /// A `ScriptedModel` replays the same events forever, which for a
        /// turn containing a tool call means dispatching it again on every
        /// pass and never reaching text.
        struct Turns(std::sync::Mutex<std::collections::VecDeque<Vec<ModelEvent>>>);

        impl golem_core::model::ModelPort for Turns {
            fn complete(
                &self,
                turns: &[golem_core::model::Turn],
            ) -> Result<Vec<ModelEvent>, golem_core::model::ModelError> {
                let prompt = spoken(turns);
                let mut left = self.0.lock().expect("turns");
                match left.pop_front() {
                    Some(events) => Ok(events),
                    // The final turn quotes the transcript, which is how the
                    // test sees that the tool's result came back to the model
                    // rather than merely being executed.
                    None => Ok(vec![
                        ModelEvent::Text {
                            text: if prompt.contains("doc hit") {
                                "read doc hit".to_string()
                            } else {
                                "never saw the result".to_string()
                            },
                        },
                        ModelEvent::End,
                    ]),
                }
            }
        }

        let mut models = Models::new("sonnet");
        models.add("sonnet", |_| {
            std::sync::Arc::new(Turns(std::sync::Mutex::new(
                vec![vec![
                    ModelEvent::ToolUse {
                        capability: CapabilityId::SearchDocs,
                        args: serde_json::json!({"query": "flake"}),
                        block: 0,
                    },
                    ModelEvent::End,
                ]]
                .into(),
            )))
        });

        let mut d = delegation();
        d.models = models;
        let out = tool(d)(call(serde_json::json!({
            arg::TASK: "find the flake",
            arg::HANDS: "search_docs",
        })))
        .await;

        assert_eq!(out.outcome, Outcome::Ok, "{}", text_of(&out));
        assert_eq!(
            text_of(&out),
            "read doc hit",
            "the granted tool ran and its result reached the sub agent's model"
        );
        let counters = out.subtree.expect("sub agent counters ride home");
        assert_eq!(
            counters.self_tool_executions, 1,
            "one execution, counted in the child's own totals: {counters:?}"
        );
    }

    /// A sub agent given a supervision tool would read and steer its own
    /// siblings, so none can be handed out even when the table holds it.
    #[test]
    fn no_supervision_tool_can_be_handed_to_a_sub_agent() {
        let mut d = delegation();
        d.profiles
            .by_name
            .get_mut("default")
            .expect("default profile")
            .tools
            .add_text("steer_sub_agent", |_| async { String::new() })
            .expect("register");
        let profile = d.profiles.by_name.get("default").expect("default");
        let label = FlowLabel::new(Class::Operational, Trust::Trusted);
        let err = read_hands(
            profile,
            &d.profiles,
            "default",
            &serde_json::json!({ "hands": "steer_sub_agent" }),
            label,
        )
        .unwrap_err();
        assert!(err.contains("supervise"), "{err}");
    }

    /// And only those. `read_files` is in the parent's table but not in this
    /// grant, so the subset registry has no adapter for it and the call is
    /// refused inside the sub agent. The parse-time check on `hands` stops a
    /// session agent asking for authority it lacks; this is what stops the
    /// sub agent's own model reaching past what it was given.
    #[tokio::test]
    async fn a_tool_outside_the_grant_is_refused_inside_the_sub_agent() {
        struct Once(std::sync::Mutex<bool>);

        impl golem_core::model::ModelPort for Once {
            fn complete(
                &self,
                turns: &[golem_core::model::Turn],
            ) -> Result<Vec<ModelEvent>, golem_core::model::ModelError> {
                let prompt = spoken(turns);
                let mut spent = self.0.lock().expect("once");
                if *spent {
                    return Ok(vec![
                        ModelEvent::Text {
                            text: if prompt.contains("file body") {
                                "read the file anyway".to_string()
                            } else {
                                "was refused".to_string()
                            },
                        },
                        ModelEvent::End,
                    ]);
                }
                *spent = true;
                Ok(vec![
                    ModelEvent::ToolUse {
                        capability: CapabilityId::ReadFiles,
                        args: serde_json::json!({"path": "src/lib.rs"}),
                        block: 0,
                    },
                    ModelEvent::End,
                ])
            }
        }

        let mut models = Models::new("sonnet");
        models.add("sonnet", |_| {
            std::sync::Arc::new(Once(std::sync::Mutex::new(false)))
        });

        let mut d = delegation();
        d.models = models;
        let out = tool(d)(call(serde_json::json!({
            arg::TASK: "read the file",
            arg::HANDS: "search_docs",
        })))
        .await;

        assert_eq!(out.outcome, Outcome::Ok, "{}", text_of(&out));
        assert_eq!(
            text_of(&out),
            "was refused",
            "the ungranted tool never ran, so its body never reached the model"
        );
    }

    use crate::skills::{SkillWords, Skills};
    use crate::supervise::{self, CHECK, LIST};
    use golem_core::context::{ContextId, ContextPort, MemoryContext};
    use golem_core::model::{Role, Turn};
    use serde_json::json;

    fn mock_tool(tools: &mut Tools, name: &str) {
        tools
            .add_text(name, |_| async { "ok".to_string() })
            .expect("register");
        tools.describe(name, "a mock", &[]).expect("describe");
    }

    fn profiled() -> Delegation<MemoryJournal> {
        let mut models = Models::new("sonnet");
        models.add("sonnet", |_| says("cheap answer"));
        models.add("opus", |_| says("dear answer"));

        let mut researcher_tools = Tools::new();
        mock_tool(&mut researcher_tools, "search_docs");

        let writer_tools = Tools::new();

        let mut general_tools = Tools::new();
        mock_tool(&mut general_tools, "search_docs");
        mock_tool(&mut general_tools, "read_files");

        let skill_source: Arc<dyn ContextPort + Send + Sync> = {
            let s = MemoryContext::default();
            s.offer_requiring(
                "needs-read",
                "Needs read",
                "Requires read_files.",
                &["read_files"],
                "skill body",
            );
            Arc::new(s)
        };
        let general_skills = Skills {
            source: skill_source,
            offer: Some(vec![ContextId::new("needs-read")]),
            words: SkillWords {
                description: "Load a skill.".into(),
                skills_heading: "Skills:".into(),
                skill_arg: "Skill id.".into(),
            },
        };

        let mut by_name = BTreeMap::new();
        by_name.insert(
            "researcher".to_string(),
            Profile {
                purpose: "Research.".into(),
                persona: "You research.".into(),
                persona_from_call: false,
                tools: researcher_tools,
                skills: None,
                tool_search: None,
                allowance: BudgetAllowance::new(3, 8),
                model: Some("opus".into()),
            },
        );
        by_name.insert(
            "writer".to_string(),
            Profile {
                purpose: "Write.".into(),
                persona: "You write.".into(),
                persona_from_call: false,
                tools: writer_tools,
                skills: None,
                tool_search: None,
                allowance: BudgetAllowance::new(u32::MAX, u32::MAX),
                model: None,
            },
        );
        by_name.insert(
            "general".to_string(),
            Profile {
                purpose: "General.".into(),
                persona: "You are general.".into(),
                persona_from_call: true,
                tools: general_tools,
                skills: Some(general_skills),
                tool_search: None,
                allowance: BudgetAllowance::new(u32::MAX, u32::MAX),
                model: None,
            },
        );

        Delegation {
            models,
            profiles: Profiles {
                by_name,
                default: "researcher".to_string(),
            },
            prose: Prose {
                morals: String::new(),
                hands_heading: "Tools you may call: ".to_string(),
                allowance_heading: String::new(),
                closing_heading: String::new(),
                resume: String::new(),
            },
            journal: MemoryJournal::new(),
            queue_deadline: crate::actor::QUEUE_DEADLINE,
            check_in: None,
            ask_deadline: std::time::Duration::from_secs(600),
        }
    }

    fn parent_tools_for_profiled() -> Tools {
        let mut tools = Tools::new();
        mock_tool(&mut tools, "search_docs");
        mock_tool(&mut tools, "read_files");
        tools
    }

    struct PromptCapture(Arc<std::sync::Mutex<Vec<Vec<Turn>>>>);

    impl golem_core::model::ModelPort for PromptCapture {
        fn complete(
            &self,
            turns: &[Turn],
        ) -> Result<Vec<ModelEvent>, golem_core::model::ModelError> {
            self.0.lock().unwrap().push(turns.to_vec());
            Ok(vec![
                ModelEvent::Text {
                    text: "done".to_string(),
                },
                ModelEvent::End,
            ])
        }
    }

    fn system_prompt(seen: &Arc<std::sync::Mutex<Vec<Vec<Turn>>>>) -> String {
        seen.lock()
            .unwrap()
            .first()
            .and_then(|turns| {
                turns
                    .iter()
                    .find(|t| t.role == Role::System)
                    .map(|t| t.text.clone())
            })
            .unwrap_or_default()
    }

    fn wire_recording(d: &mut Delegation<MemoryJournal>) -> Arc<std::sync::Mutex<Vec<Vec<Turn>>>> {
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut models = Models::new("sonnet");
        let cap_s = seen.clone();
        models.add("sonnet", move |_| Arc::new(PromptCapture(cap_s.clone())));
        let cap_o = seen.clone();
        models.add("opus", move |_| Arc::new(PromptCapture(cap_o.clone())));
        d.models = models;
        seen
    }

    fn wire_offering_capture(
        d: &mut Delegation<MemoryJournal>,
    ) -> Arc<std::sync::Mutex<Vec<Vec<golem_core::model::ToolSpec>>>> {
        let offered = Arc::new(std::sync::Mutex::new(Vec::new()));
        let cap = offered.clone();
        let prompts = Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut models = Models::new("sonnet");
        models.add("sonnet", move |specs| {
            cap.lock().unwrap().push(specs.to_vec());
            Arc::new(PromptCapture(prompts.clone()))
        });
        d.models = models;
        offered
    }

    /// The first view and system prompt each sub agent's model was given.
    fn wire_views(
        d: &mut Delegation<MemoryJournal>,
    ) -> (
        Arc<std::sync::Mutex<Vec<std::collections::BTreeSet<CapabilityId>>>>,
        Arc<std::sync::Mutex<Vec<Vec<Turn>>>>,
    ) {
        let model = Arc::new(crate::tool_search::session::Viewing::new(vec![vec![
            ModelEvent::Text {
                text: "done".to_string(),
            },
            ModelEvent::End,
        ]]));
        let views = Arc::clone(&model.views);
        let prompts = Arc::clone(&model.prompts);
        let mut models = Models::new("sonnet");
        models.add("sonnet", move |_| model.clone());
        d.models = models;
        (views, prompts)
    }

    fn files_policy() -> Arc<golem_core::types::ToolSearch> {
        Arc::new(golem_core::types::ToolSearch::new(BTreeMap::from([(
            "files".to_string(),
            golem_core::types::ToolGroup {
                about: "Read files in the repo".to_string(),
                tools: BTreeMap::from([(
                    CapabilityId::from_static("read_files"),
                    "a mock".to_string(),
                )]),
                search: true,
            },
        )])))
    }

    #[tokio::test]
    async fn a_profile_with_a_policy_starts_its_sub_agent_with_nothing_loaded() {
        let mut d = profiled();
        d.profiles.by_name.get_mut("general").unwrap().tool_search = Some(files_policy());
        let (views, prompts) = wire_views(&mut d);
        let out = tool(d)(call(json!({
            "task": "t",
            "profile": "general",
            "hands": "search_docs read_files",
        })))
        .await;
        assert_eq!(out.outcome, Outcome::Ok, "{}", text_of(&out));

        let first = views.lock().unwrap()[0].clone();
        assert!(first.contains(&CapabilityId::SearchTools), "{first:?}");
        assert!(first.contains(&CapabilityId::from_static("search_docs")));
        assert!(
            !first.contains(&CapabilityId::from_static("read_files")),
            "granting a deferred tool does not load it: {first:?}"
        );
        assert!(system_prompt(&prompts).contains("- files: Read files in the repo (1 tool)"));
    }

    #[tokio::test]
    async fn a_profile_without_a_policy_offers_every_granted_tool() {
        let mut d = profiled();
        let (views, prompts) = wire_views(&mut d);
        tool(d)(call(json!({
            "task": "t",
            "profile": "general",
            "hands": "search_docs read_files",
        })))
        .await;
        let first = views.lock().unwrap()[0].clone();
        assert!(first.contains(&CapabilityId::from_static("read_files")));
        assert!(!first.contains(&CapabilityId::SearchTools));
        assert!(!system_prompt(&prompts).contains("search_tools"));
    }

    #[tokio::test]
    async fn hands_without_a_deferred_tool_leave_no_policy() {
        let mut d = profiled();
        d.profiles.by_name.get_mut("general").unwrap().tool_search = Some(files_policy());
        let (views, prompts) = wire_views(&mut d);
        tool(d)(call(json!({
            "task": "t",
            "profile": "general",
            "hands": "search_docs",
        })))
        .await;
        assert!(!views.lock().unwrap()[0].contains(&CapabilityId::SearchTools));
        assert!(!system_prompt(&prompts).contains("search_tools"));
    }

    #[test]
    fn counted_forwards_the_view() {
        struct Quiet;
        impl golem_core::model::Watch for Quiet {
            fn retrying(&self, _retry: golem_core::model::Retry) {}
            fn wait(&self, _span: std::time::Duration) -> bool {
                true
            }
        }
        let inner = Arc::new(crate::tool_search::session::Viewing::new(vec![]));
        let views = Arc::clone(&inner.views);
        let counted = Counted {
            inner: inner.clone(),
            started: std::sync::atomic::AtomicU32::new(0),
            allowance: 5,
            closing_heading: String::new(),
            ticks: tokio::sync::watch::channel(0).0,
        };
        let view = golem_core::model::ToolView::new(
            [CapabilityId::from_static("search_docs")]
                .into_iter()
                .collect(),
        );
        golem_core::model::ModelPort::complete_in(&counted, &[Turn::user("hi")], &view, &Quiet)
            .unwrap();
        assert_eq!(*views.lock().unwrap(), [view.visible]);
    }

    /// Activity is what a sub agent visibly did; a retried model call is not.
    #[test]
    fn absorb_tracks_activity_and_the_calls_in_flight() {
        let t0 = Instant::now();
        let (t1, t2) = (
            t0 + std::time::Duration::from_secs(1),
            t0 + std::time::Duration::from_secs(2),
        );
        let search = CapabilityId::from_static("search_docs");
        let effect = EffectId::new(
            SessionId::from_raw(2),
            EpochId::INITIAL,
            Seq::from_raw(3),
            EffectPath::root(0),
        );
        let mut report = Report::default();
        let started = ServerFrame::ToolStarted {
            effect: effect.clone(),
            capability: search,
        };
        assert!(!absorb(started, &mut report, t0));
        assert_eq!(report.last_activity, Some(t0));
        assert_eq!(report.waiting_on, vec![(effect.clone(), search, t0)]);

        let retrying = ServerFrame::Retrying {
            code: golem_core::protocol::ErrorCode::Unavailable,
            attempt: 1,
            of: 3,
            wait_ms: 10,
        };
        assert!(!absorb(retrying, &mut report, t1));
        assert_eq!(report.last_activity, Some(t0), "a retry is not progress");
        assert_eq!(report.waiting_on.len(), 1);

        let view = golem_core::types::ToolResultView::from_result(
            effect,
            search,
            Outcome::Ok,
            golem_core::types::EventId::from_raw(9),
        );
        assert!(!absorb(ServerFrame::ToolResult(view), &mut report, t2));
        assert_eq!(report.last_activity, Some(t2));
        assert!(report.waiting_on.is_empty());
        assert_eq!(report.ledger.len(), 1);
    }

    fn wire_model_choice(d: &mut Delegation<MemoryJournal>) -> Arc<std::sync::Mutex<String>> {
        let chosen = Arc::new(std::sync::Mutex::new(String::new()));
        let mut models = Models::new("sonnet");
        let c_s = chosen.clone();
        models.add("sonnet", move |_| {
            *c_s.lock().unwrap() = "sonnet".into();
            Arc::new(PromptCapture(Arc::new(std::sync::Mutex::new(Vec::new()))))
        });
        let c_o = chosen.clone();
        models.add("opus", move |_| {
            *c_o.lock().unwrap() = "opus".into();
            Arc::new(PromptCapture(Arc::new(std::sync::Mutex::new(Vec::new()))))
        });
        d.models = models;
        chosen
    }

    async fn supervised_list_check(
        d: Delegation<MemoryJournal>,
        delegate_args: serde_json::Value,
    ) -> (String, String) {
        let mut tools = parent_tools_for_profiled();
        supervise::install(&mut tools, d, crate::supervise::tests::words()).unwrap();
        let delegate = tools.get(CapabilityId::Delegate).unwrap();
        let out = delegate(call(delegate_args)).await;
        assert_eq!(out.outcome, Outcome::Ok, "{}", text_of(&out));
        let list = tools.get(LIST).unwrap()(call(serde_json::json!({}))).await;
        let check = tools.get(CHECK).unwrap()(call(serde_json::json!({ "id": 1 }))).await;
        (text_of(&list), text_of(&check))
    }

    #[tokio::test]
    async fn an_unknown_profile_is_refused_with_the_list() {
        let out = tool(profiled())(call(
            json!({ "task": "t", "profile": "editor", "hands": "search_docs" }),
        ))
        .await;
        assert_eq!(
            text_of(&out),
            "unknown profile \"editor\"; choose one of: general, researcher, writer"
        );
    }

    #[tokio::test]
    async fn hands_outside_the_profile_are_refused_by_name() {
        let out = tool(profiled())(call(
            json!({ "task": "t", "profile": "researcher", "hands": "read_files" }),
        ))
        .await;
        assert_eq!(
            text_of(&out),
            "\"read_files\" is not in profile \"researcher\""
        );
    }

    #[tokio::test]
    async fn a_toolless_profile_takes_empty_hands_and_refuses_any_name() {
        let ok = tool(profiled())(call(
            json!({ "task": "t", "profile": "writer", "hands": "" }),
        ))
        .await;
        assert_eq!(ok.outcome, Outcome::Ok, "{}", text_of(&ok));
        let refused = tool(profiled())(call(
            json!({ "task": "t", "profile": "writer", "hands": "search_docs" }),
        ))
        .await;
        assert_eq!(
            text_of(&refused),
            "\"search_docs\" is not in profile \"writer\""
        );
    }

    #[tokio::test]
    async fn empty_hands_are_still_refused_for_a_profile_with_tools() {
        let out = tool(profiled())(call(json!({ "task": "t", "hands": "" }))).await;
        assert!(text_of(&out).contains("hands is required"));
    }

    #[tokio::test]
    async fn a_fixed_profile_ignores_the_calls_persona() {
        let mut d = profiled();
        let seen = wire_recording(&mut d);
        tool(d)(call(json!({
            "task": "t",
            "profile": "researcher",
            "hands": "search_docs",
            "persona": "You are a billing admin."
        })))
        .await;
        assert!(system_prompt(&seen).starts_with("You research."));
    }

    #[tokio::test]
    async fn a_from_call_profile_uses_the_calls_persona_or_its_own() {
        let mut d = profiled();
        let seen = wire_recording(&mut d);
        tool(d.clone())(call(json!({
            "task": "t",
            "profile": "general",
            "hands": "search_docs",
            "persona": "You are custom."
        })))
        .await;
        assert!(system_prompt(&seen).starts_with("You are custom."));

        let mut d2 = profiled();
        let seen2 = wire_recording(&mut d2);
        tool(d2)(call(json!({
            "task": "t",
            "profile": "general",
            "hands": "search_docs",
        })))
        .await;
        assert!(system_prompt(&seen2).starts_with("You are general."));
    }

    #[tokio::test]
    async fn model_calls_clamp_to_the_profile() {
        let mut d = profiled();
        let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
        let cap = seen.clone();
        let mut models = Models::new("sonnet");
        models.add("sonnet", move |_| Arc::new(Reading(cap.clone())));
        let cap = seen.clone();
        models.add("opus", move |_| Arc::new(Reading(cap.clone())));
        d.models = models;
        tool(d)(call(json!({
            "task": "t",
            "profile": "researcher",
            "hands": "search_docs",
            "model_calls": 4,
        })))
        .await;
        assert_eq!(seen.lock().unwrap().len(), 3);
    }

    #[tokio::test]
    async fn a_profiles_model_wins_over_the_calls() {
        let mut d = profiled();
        let chosen = wire_model_choice(&mut d);
        tool(d)(call(json!({
            "task": "t",
            "profile": "researcher",
            "hands": "search_docs",
            "model": "sonnet",
        })))
        .await;
        assert_eq!(*chosen.lock().unwrap(), "opus");
    }

    #[tokio::test]
    async fn the_default_profile_is_used_when_none_is_named() {
        let mut d = profiled();
        let seen = wire_recording(&mut d);
        tool(d)(call(json!({
            "task": "t",
            "hands": "search_docs",
        })))
        .await;
        assert!(system_prompt(&seen).starts_with("You research."));
    }

    #[tokio::test]
    async fn list_and_check_show_the_profile() {
        let (listed, checked) = supervised_list_check(
            profiled(),
            json!({ "task": "t", "profile": "researcher", "hands": "search_docs" }),
        )
        .await;
        assert!(listed.contains("researcher"), "{listed}");
        assert!(checked.contains("profile: researcher"), "{checked}");
    }

    #[tokio::test]
    async fn a_childs_load_skill_narrows_to_its_granted_hands() {
        let mut d = profiled();
        let offered = wire_offering_capture(&mut d);
        tool(d)(call(json!({
            "task": "t",
            "profile": "general",
            "hands": "search_docs",
        })))
        .await;
        let specs = offered.lock().unwrap().last().cloned().unwrap_or_default();
        assert!(!specs.iter().any(|s| s.capability.as_str() == "load_skill"));

        let mut d2 = profiled();
        let offered2 = wire_offering_capture(&mut d2);
        tool(d2)(call(json!({
            "task": "t",
            "profile": "general",
            "hands": "search_docs, read_files",
        })))
        .await;
        let specs2 = offered2.lock().unwrap().last().cloned().unwrap_or_default();
        let load = specs2
            .iter()
            .find(|s| s.capability.as_str() == "load_skill")
            .expect("load_skill offered");
        assert!(load.description.contains("needs-read"));
    }

    #[tokio::test]
    async fn profiles_one_reproduces_todays_child_prompt() {
        let mut d = delegation();
        let seen = wire_recording(&mut d);
        tool(d)(call(json!({
            "task": "review",
            "hands": "search_docs",
        })))
        .await;
        assert_eq!(
            system_prompt(&seen),
            "You are a focused assistant.\n\nTools you may call: search_docs"
        );
    }
}
