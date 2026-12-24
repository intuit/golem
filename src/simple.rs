//! T0 facade. Closure tools are Operational by default.
//!
//! T0 runs the same reducer and writes the same journal as T3.
//! Every model text block and every capability result is appended, so a T0
//! session replays like any other.

use std::collections::HashMap;

use golem_core::capabilities::{closure_tool, Call, CapabilityPort, MemoryPort, Registry};
use golem_core::journal::{JournalPort, MemoryJournal};
use golem_core::model::{ModelEvent, ModelPort, Turn};
use golem_core::policies::Policy;
use golem_core::reducer::{reduce, State};
use golem_core::types::*;

/// A closure tool. Boxed so tools can capture their environment.
type ToolFn = Box<dyn Fn(String) -> String + Send + Sync>;

pub struct Agent<M> {
    model: M,
    prompt: String,
    journal: MemoryJournal,
    key: SessionKey,
    registry: Registry,
    tools: HashMap<CapabilityId, ToolFn>,
    /// `tool()` stays chainable, so a bad registration is reported by `ask()`.
    deferred: Option<String>,
}

impl<M: ModelPort> Agent<M> {
    /// Start a T0 session against any model behind the port.
    ///
    /// This was `impl Agent<ScriptedModel>`, which meant the simplest tier
    /// could only ever be driven by the in-repo double — the reason the
    /// examples had no path to a live model even once one existed.
    pub fn new(model: M) -> Self {
        Self {
            model,
            prompt: String::new(),
            journal: MemoryJournal::new(),
            key: SessionKey::new(
                TenantId::from_raw(1),
                SubjectId::from_raw(1),
                SessionId::from_raw(1),
            ),
            registry: Registry::new(),
            tools: HashMap::new(),
            deferred: None,
        }
    }
}

impl<M: ModelPort> Agent<M> {
    pub fn prompt(mut self, prompt: impl Into<String>) -> Self {
        self.prompt = prompt.into();
        self
    }

    /// Register a closure tool under a capability name.
    ///
    /// Any snake_case name is a capability name. Registering it here is what
    /// makes it callable — the registry holds exactly what this agent has
    /// declared, so a name the model invents is still refused at dispatch.
    /// A malformed name is refused here, and the refusal surfaces from
    /// [`Agent::ask`].
    ///
    /// Only before the first [`Agent::ask`]. `tool()` takes `self` by value and
    /// `ask()` borrows, so a tool could otherwise be slipped in between turns
    /// of a live session. The capability allowlist is part of the pinned agent
    /// context: changing it
    /// takes an epoch advance, so that the journal can still say what was
    /// callable at a given sequence number. Nothing emits `EventBody::Epoch`
    /// yet, so the honest answer at T0 is to refuse.
    pub fn tool(
        mut self,
        name: &str,
        f: impl Fn(String) -> String + Send + Sync + 'static,
    ) -> Self {
        if self.session_started() {
            self.defer(format!(
                "capability {name:?} cannot be registered after the session has started"
            ));
            return self;
        }
        let id = match CapabilityId::new(name) {
            Ok(id) => id,
            Err(e) => {
                self.defer(format!("capability name {name:?} refused: {e}"));
                return self;
            }
        };
        if self.tools.contains_key(&id) {
            self.defer(format!("capability {name:?} registered twice"));
            return self;
        }
        // A closure returns an inline String, so it cannot back a capability
        // that carries regulated data — that would journal it as Operational
        // text instead of a DataRef. `closure_tool` declares exactly that
        // much and no more.
        if let Err(e) = self.registry.register(closure_tool(id)) {
            self.defer(format!("capability {name:?} refused registration: {e}"));
            return self;
        }
        self.tools.insert(id, Box::new(f));
        self
    }

    /// Whether anything has been journaled for this session yet.
    ///
    /// Fails closed: if the journal cannot be read, the session is not
    /// provably fresh, so treat it as started.
    fn session_started(&self) -> bool {
        match self.events() {
            Ok(events) => !events.is_empty(),
            Err(_) => true,
        }
    }

    fn defer(&mut self, msg: String) {
        if self.deferred.is_none() {
            self.deferred = Some(msg);
        }
    }

    pub async fn ask(&self, question: &str) -> anyhow::Result<String> {
        if let Some(err) = &self.deferred {
            anyhow::bail!("{err}");
        }

        // The journal is the authority: fold what happened before, then append.
        let prior = self.events()?;
        let mut next_id = prior.len() as u128 + 1;
        // The reducer reads what each capability *is* from the same registry
        // dispatch authorizes against, so the two cannot disagree about a
        // tool this agent declared.
        let mut state =
            State::new(self.key, 8, 8).with_registry(std::sync::Arc::new(self.registry.clone()));
        for event in &prior {
            let (next, _) = reduce(&state, event);
            state = next;
        }
        let mut counters = state.counters;

        let client_msg_id = ClientMsgId::from_raw(next_id);
        let effects = self.append(
            &mut state,
            &mut next_id,
            EventBody::UserMessage {
                text: Payload::inline_text(question, Class::CustomerContent),
                interrupt: false,
                client_msg_id,
                source: EventSource::Transport,
                attachments: Vec::new(),
            },
        )?;

        let mut answer = String::new();
        if effects
            .iter()
            .any(|e| matches!(e, Effect::CallModel { .. }))
        {
            counters.add_self_model();
            let mut block = 0u32;
            // No blank system turn. `Agent::new` leaves the prompt empty, and
            // an empty leading turn reaches a gateway as
            // `{"role":"system","content":""}` — which a provider may refuse
            // outright. `Actor::transcript` has always skipped it; this is the
            // same rule, in the one other place that assembles turns.
            let mut turns = Vec::with_capacity(2);
            if !self.prompt.trim().is_empty() {
                turns.push(Turn::system(&self.prompt));
            }
            turns.push(Turn::user(question));
            for ev in self.model.complete(&turns)? {
                match ev {
                    ModelEvent::Text { text } => {
                        self.append(
                            &mut state,
                            &mut next_id,
                            EventBody::ModelTextBlock {
                                block,
                                text: Payload::inline_text(&text, Class::Operational),
                                source: EventSource::Model,
                                model: None,
                            },
                        )?;
                        block = block.saturating_add(1);
                        answer = text;
                    }
                    ModelEvent::ToolUse {
                        capability, args, ..
                    } => {
                        counters.self_tool_executions =
                            counters.self_tool_executions.saturating_add(1);
                        let effect = EffectId::new(
                            self.key.session,
                            EpochId::INITIAL,
                            state.seq.next(),
                            EffectPath::root(block),
                        );
                        // What this tier believes the call site to be. The
                        // reducer joins it with the session label rather than
                        // taking it, so this can tighten and never launder.
                        let pc_label = FlowLabel::new(Class::Operational, state.flow.trust);
                        let block = BlockIndex::from_raw(block);
                        let effects = self.append(
                            &mut state,
                            &mut next_id,
                            EventBody::ToolCall {
                                effect: effect.clone(),
                                capability,
                                block,
                                args: args.clone(),
                                pc_label,
                            },
                        )?;
                        let body = self.execute(&state, &effects, capability, &effect, block);
                        self.append(&mut state, &mut next_id, body)?;
                    }
                    ModelEvent::Usage(_) | ModelEvent::End => {}
                }
            }
        }

        self.append(
            &mut state,
            &mut next_id,
            EventBody::Terminal {
                disposition: Terminal::Achieved,
                counters,
            },
        )?;

        if answer.is_empty() {
            answer = format!("(T0) {question}");
        }
        Ok(answer)
    }

    /// The authority a T0 session holds: itself, and nothing on disk.
    ///
    /// A closure tool takes no path and no resource id, so the globs and byte
    /// cap are empty rather than permissive.
    fn scope(&self) -> TrustedScope {
        TrustedScope::resolve(
            self.key.tenant,
            self.key.subject,
            self.key.session,
            Vec::new(),
            0,
        )
    }

    /// Run the call the reducer decided to make, and journal what came back.
    ///
    /// T0 used to derive its own [`DispatchRequest`] here — who initiated the
    /// call, the labels, the mutating flag — which made this the second copy of
    /// a derivation the reducer already owns, and the two were free to drift.
    /// Now the request arrives as an `Effect::Dispatch` folded out of the
    /// `tool_call` event, so the only thing left to do at this tier is execute
    /// it and record the result.
    ///
    /// No dispatch means the reducer refused the call, which today means the
    /// session's authorization was revoked. A refusal is journaled as `Failed`,
    /// never executed.
    fn execute(
        &self,
        state: &State,
        effects: &[Effect],
        id: CapabilityId,
        effect: &EffectId,
        block: BlockIndex,
    ) -> EventBody {
        let failed = |why: &str| EventBody::CapabilityResult {
            effect: effect.clone(),
            capability: id,
            outcome: Outcome::Failed,
            payload: Payload::inline_text(why, Class::Operational),
            classification: Class::Operational,
            trust: Trust::Trusted,
            subtree: None,
            loads: Vec::new(),
            block,
            refused: false,
        };

        let Some(request) = effects.iter().find_map(|e| match e {
            Effect::Dispatch { request } => Some(request),
            _ => None,
        }) else {
            return failed("revoked");
        };

        let cr = golem_core::capabilities::dispatch(
            self,
            &self.registry,
            request,
            &self.scope(),
            state.revoked,
            &Policy::default(),
        );

        match cr {
            Ok(cr) => EventBody::CapabilityResult {
                effect: cr.effect,
                capability: cr.capability,
                outcome: cr.outcome,
                payload: cr.payload,
                classification: cr.classification,
                trust: cr.trust,
                subtree: None,
                loads: Vec::new(),
                block: cr.block,
                refused: false,
            },
            Err(_) => failed("refused"),
        }
    }

    /// Append one event and fold it through the same reducer every tier runs.
    fn append(
        &self,
        state: &mut State,
        next_id: &mut u128,
        body: EventBody,
    ) -> anyhow::Result<Vec<Effect>> {
        let id = *next_id;
        *next_id += 1;
        let timestamp_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX));
        let mut event = JournalEvent {
            event_id: EventId::from_raw(id),
            key: self.key,
            seq: Seq::ZERO,
            epoch: EpochId::INITIAL,
            fence: None,
            injected_at_boundary: None,
            timestamp_ms: Some(timestamp_ms),
            body,
        };
        event.seq = self.journal.append_input(event.clone())?;
        let (next, effects) = reduce(state, &event);
        *state = next;
        Ok(effects)
    }

    /// The journal this session wrote. A T0 journal is a T3 journal.
    pub fn journal(&self) -> &MemoryJournal {
        &self.journal
    }

    /// Every event this session has journaled, in order.
    pub fn events(&self) -> anyhow::Result<Vec<JournalEvent>> {
        Ok(self
            .journal
            .load(self.key)?
            .into_iter()
            .filter_map(|d| match d {
                DecodedEvent::Known(e) => Some(e),
                DecodedEvent::Unknown { .. } => None,
            })
            .collect())
    }

    pub fn key(&self) -> SessionKey {
        self.key
    }
}

pub use golem_core::model::from_env_scripted as from_env;

/// The T0 agent is itself the capability port: its registered closures are the
/// adapters, and anything unregistered falls through to the in-process double.
///
/// This is what a closure tool *is* — a [`CapabilityPort`] whose entire
/// implementation is one Rust function, so a T0 agent never has to write a
/// pack to get a working tool.
impl<M> CapabilityPort for Agent<M> {
    fn execute(&self, call: &Call<'_>) -> CapabilityResult {
        let id = call.request.capability;
        let Some(tool) = self.tools.get(&id) else {
            return MemoryPort.execute(call);
        };
        CapabilityResult {
            effect: call.request.effect.clone(),
            capability: id,
            outcome: Outcome::Ok,
            // Class and trust are restamped by the seam from the declaration,
            // so these are placeholders rather than claims.
            payload: Payload::inline_text(&tool(call.request.args.to_string()), Class::Operational),
            classification: Class::Operational,
            trust: Trust::Trusted,
            subtree: None,
            block: call.request.block,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use golem_core::model::ScriptedModel;
    use golem_core::reducer::Phase;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    fn events(agent: &Agent<ScriptedModel>) -> Vec<JournalEvent> {
        agent.events().expect("load")
    }

    fn agent() -> Agent<ScriptedModel> {
        Agent::new(golem_core::model::from_env_scripted()).prompt("docs")
    }

    /// A4: the run is journaled, not just the opening message.
    ///
    /// The `tool_call` is the record of the model asking, written before
    /// anything runs. T0 used to journal only the result, so the log said a
    /// capability had returned without ever saying it had been called — and,
    /// more to the point, there was no event for the reducer to fold, which is
    /// why this tier had to build its own dispatch request.
    #[tokio::test]
    async fn model_output_and_tool_results_are_journaled() {
        let a = agent();
        a.ask("how do I rotate?").await.expect("ask");

        let kinds: Vec<&str> = events(&a).iter().map(|e| e.body.kind_name()).collect();
        assert_eq!(
            kinds,
            vec![
                "user_message",
                "tool_call",
                "capability_result",
                "model_text_block",
                "terminal"
            ]
        );
    }

    /// The call and its result name the same effect, which is what lets a
    /// reader pair them. The id is minted once, in the `tool_call` event, and
    /// the reducer dispatches with it as given rather than deriving a second
    /// one — the way it still does for a principal's `invoke`, which arrives
    /// without an id to use.
    #[tokio::test]
    async fn a_call_and_its_result_share_one_effect_id() {
        let a = agent();
        a.ask("how do I rotate?").await.expect("ask");

        let evs = events(&a);
        let called = evs
            .iter()
            .find_map(|e| match &e.body {
                EventBody::ToolCall { effect, .. } => Some(effect.clone()),
                _ => None,
            })
            .expect("a tool call");
        let returned = evs
            .iter()
            .find_map(|e| match &e.body {
                EventBody::CapabilityResult { effect, .. } => Some(effect.clone()),
                _ => None,
            })
            .expect("a result");

        assert_eq!(called, returned);
    }

    /// A4: the answer is recoverable from the journal alone.
    #[tokio::test]
    async fn the_answer_survives_in_the_journal() {
        let a = agent();
        let answer = a.ask("how do I rotate?").await.expect("ask");

        let text = events(&a)
            .iter()
            .find_map(|e| match &e.body {
                EventBody::ModelTextBlock { text, .. } => text.as_text().map(str::to_string),
                _ => None,
            })
            .expect("a model text block was journaled");
        assert_eq!(text, answer);
    }

    /// A4: every tier runs the same reducer — the journal folds to a terminal.
    #[tokio::test]
    async fn journal_replays_through_the_reducer() {
        let a = agent();
        a.ask("how do I rotate?").await.expect("ask");

        let mut state = State::new(a.key(), 8, 8);
        for event in events(&a) {
            let (next, _) = reduce(&state, &event);
            state = next;
        }
        assert_eq!(state.phase, Phase::Idle);
        assert_eq!(state.counters.self_model_calls, 1);

        // Replay is deterministic: a second fold lands on the same digest.
        let mut again = State::new(a.key(), 8, 8);
        for event in events(&a) {
            let (next, _) = reduce(&again, &event);
            again = next;
        }
        assert_eq!(state.digest(), again.digest());
    }

    /// The tool set is fixed once the session has written anything.
    ///
    /// `tool()` consumes `self` and `ask()` only borrows, so without this a
    /// caller could add a capability between turns of a live session and the
    /// journal would have no record that the allowlist changed.
    #[tokio::test]
    async fn tools_cannot_be_added_once_the_session_has_started() {
        let a = agent().tool("search", |_| "a doc".into());
        a.ask("first question").await.expect("first ask");
        let before = events(&a).len();

        let a = a.tool("explain_line", |_| "line 7 is the deduction".into());
        let err = a
            .ask("second question")
            .await
            .expect_err("a late registration must be refused");
        assert!(
            err.to_string().contains("explain_line"),
            "error names the capability, got {err}"
        );
        assert_eq!(
            events(&a).len(),
            before,
            "the refused turn journaled nothing"
        );
    }

    /// A closure cannot back a capability that carries regulated data.
    ///
    /// `closure_tool` hardcodes `Class::Operational` and `dispatch` journals
    /// the return value as inline text, so registering one against
    /// `get_return_summary` would put a tax return in the journal as
    /// operational text rather than behind a `DataRef`. The refusal surfaces
    /// from `ask()` like any other bad registration.
    #[tokio::test]
    async fn closure_cannot_back_a_sensitive_capability() {
        let a = agent().tool("get_return_summary", |_| "refund 1200".into());
        let err = a
            .ask("what did I get back?")
            .await
            .expect_err("registration must be refused");
        assert!(
            err.to_string().contains("get_return_summary"),
            "error names the capability, got {err}"
        );
        assert!(
            events(&a).is_empty(),
            "nothing is journaled when registration failed"
        );

        // The same closure against an operational capability is fine.
        let ok = agent().tool("search", |_| "a doc".into());
        ok.ask("where are the docs?").await.expect("ask");
    }

    /// A3: the registered closure actually runs.
    #[tokio::test]
    async fn closure_tool_is_invoked() {
        let calls = Arc::new(AtomicUsize::new(0));
        let seen = Arc::clone(&calls);
        let a = agent().tool("search", move |args| {
            seen.fetch_add(1, Ordering::SeqCst);
            format!("closure saw {args}")
        });
        a.ask("how do I rotate?").await.expect("ask");

        assert_eq!(calls.load(Ordering::SeqCst), 1, "closure ran exactly once");

        let payload = events(&a)
            .iter()
            .find_map(|e| match &e.body {
                EventBody::CapabilityResult { payload, .. } => {
                    payload.as_text().map(str::to_string)
                }
                _ => None,
            })
            .expect("a capability result was journaled");
        assert!(
            payload.starts_with("closure saw"),
            "closure output reached the journal, got {payload:?}"
        );
    }

    /// A capability the registry never heard of is refused, not executed.
    ///
    /// T0 used to call the in-memory double directly, which meant it ran
    /// whatever the model named whether or not it was registered — the closed
    /// registry existed and nothing consulted it. Going through the shared
    /// seam means `authorize_dispatch` runs first, so an unknown capability
    /// journals a `Failed` result and the turn continues.
    #[tokio::test]
    async fn an_unregistered_capability_is_refused_not_executed() {
        let a = agent();
        a.ask("how do I rotate?").await.expect("ask");

        let (outcome, payload) = events(&a)
            .iter()
            .find_map(|e| match &e.body {
                EventBody::CapabilityResult {
                    outcome, payload, ..
                } => Some((*outcome, payload.as_text().map(str::to_string))),
                _ => None,
            })
            .expect("a capability result was journaled");
        assert_eq!(outcome, Outcome::Failed);
        assert_eq!(payload.as_deref(), Some("refused"));
    }

    /// A registered capability with no closure still reaches the double.
    ///
    /// That is the fallback worth having: an agent declares a capability and
    /// gets a working stand-in until a pack is linked.
    #[tokio::test]
    async fn a_registered_capability_without_a_closure_reaches_the_double() {
        let mut a = agent();
        a.registry
            .register(closure_tool(CapabilityId::Search))
            .expect("register");
        a.ask("how do I rotate?").await.expect("ask");

        let payload = events(&a)
            .iter()
            .find_map(|e| match &e.body {
                EventBody::CapabilityResult { payload, .. } => {
                    payload.as_text().map(str::to_string)
                }
                _ => None,
            })
            .expect("a capability result was journaled");
        assert!(payload.starts_with("search "), "got {payload:?}");
    }

    /// A3: a name that is not a capability name is refused, not silently
    /// dropped. The set of names is open — `serch_docs` is a tool of its own,
    /// not a typo — so what is checked is the shape.
    #[tokio::test]
    async fn a_malformed_tool_name_is_refused() {
        let a = agent().tool("Search Docs", |_| "hit".into());
        let err = a.ask("q").await.expect_err("a malformed name must refuse");
        assert!(err.to_string().contains("Search Docs"), "got {err}");
    }

    /// A T0 author may name a tool the core has never heard of, and it is
    /// called like any other.
    #[tokio::test]
    async fn a_tool_under_a_new_name_is_callable() {
        let a = agent().tool("web_search", |q| format!("web {q}"));
        assert!(
            a.registry
                .get(CapabilityId::new("web_search").expect("valid"))
                .is_some(),
            "declared in the agent's registry"
        );
        a.ask("q").await.expect("a new name is not a refusal");
    }

    /// A4: a second turn appends; it is not swallowed by input dedup.
    #[tokio::test]
    async fn a_second_turn_continues_the_same_journal() {
        let a = agent();
        a.ask("first").await.expect("ask one");
        a.ask("second").await.expect("ask two");

        let asked: Vec<String> = events(&a)
            .iter()
            .filter_map(|e| match &e.body {
                EventBody::UserMessage { text, .. } => text.as_text().map(str::to_string),
                _ => None,
            })
            .collect();
        assert_eq!(asked, vec!["first", "second"]);

        let ids: Vec<u128> = events(&a).iter().map(|e| e.event_id.raw()).collect();
        let mut unique = ids.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(ids.len(), unique.len(), "event ids must be unique: {ids:?}");
    }

    #[tokio::test]
    async fn duplicate_tool_name_is_refused() {
        let a = agent()
            .tool("search", |_| "one".into())
            .tool("search", |_| "two".into());
        let err = a.ask("q").await.expect_err("duplicate must refuse");
        assert!(err.to_string().contains("twice"), "got {err}");
    }
}
