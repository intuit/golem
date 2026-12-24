//! The async tool table.
//!
//! A tool takes an [`AsyncCall`] rather than a string. That is not ceremony:
//! [`golem_core::capabilities::Call`] carries a [`TrustedScope`], and its docs
//! are explicit that an implementation reads the tenant, the subject, and the
//! resource it owns from there rather than from `request.args` — so those
//! fields never have to be offered to the model. A tool that received only a
//! string would have nowhere to read authority from, could never host a pack,
//! and would leave tenant isolation with no home.
//!
//! [`Tools::add_text`] exists for closures, which want none of that.
//!
//! Registration keeps the rules `simple::Agent` established, because neither
//! is incidental: a tool is callable only once it is declared here, since the
//! registry holds exactly what this binary registered and nothing the model
//! names is resolved outside it; and a closure is `Operational` only, so it
//! cannot back a capability that carries regulated data.
//!
//! The set of names is open. A root that needs a capability the core never
//! heard of declares it — `CapabilityId::new("web_search")`, a
//! [`DeclBuilder`] saying what it is, [`Tools::add_declared`] — and the
//! reducer and the policies read the declaration rather than the name.

use std::collections::{BTreeSet, HashMap};
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use golem_core::capabilities::{self, closure_tool, DeclBuilder, Registry};
use golem_core::executor::{run_restricted, NestedContext, NestedRuntime, ScriptPort};
use golem_core::model::ToolSpec;
use golem_core::policies::Policy;
use golem_core::types::{
    Approval, Behavior, BlockIndex, BudgetAllowance, CapabilityId, CapabilityResult, ChildHint,
    Class, Device, DispatchRequest, EffectId, GrantLevel, Outcome, Payload, RegistrationError,
    SessionId, Trust, TrustedScope,
};

/// Everything a tool is allowed to know, owned so it can cross a spawn.
///
/// [`golem_core::capabilities::Call`] borrows both fields, which cannot
/// outlive a `tokio::spawn`, so this is the owned equivalent. Both are cheap
/// to clone.
#[derive(Clone, Debug)]
pub struct AsyncCall {
    /// The request, already past authorization.
    pub request: DispatchRequest,
    /// The authority this session holds.
    pub scope: TrustedScope,
    /// Present only for a delegating capability.
    ///
    /// `None` for every other tool, which is what stops one minting a sub
    /// agent identity for itself.
    pub grant: Option<Grant>,
    /// Where the call says how far it has got. Present alongside `grant`.
    pub progress: Option<Progress>,
    /// The session's hold on the call once it is running.
    pub control: CallControl,
}

/// What the session can still change about a call after it starts.
///
/// Minted by the actor per dispatch. Only `run_code` reads it today: a
/// program runs on a blocking thread the actor cannot abort, so it stops at
/// its next capability call instead.
#[derive(Clone, Debug, Default)]
pub struct CallControl {
    stop: Arc<AtomicBool>,
    /// Deferred tools that were not loaded when the call was dispatched.
    hidden: Arc<BTreeSet<CapabilityId>>,
}

impl CallControl {
    /// A control that has not been stopped, hiding `hidden`.
    pub fn new(hidden: BTreeSet<CapabilityId>) -> Self {
        Self {
            stop: Arc::default(),
            hidden: Arc::new(hidden),
        }
    }

    /// Stop the call at its next capability call. Idempotent.
    pub fn stop(&self) {
        self.stop.store(true, Ordering::SeqCst);
    }

    /// Whether [`CallControl::stop`] has been called.
    pub fn stopped(&self) -> bool {
        self.stop.load(Ordering::SeqCst)
    }
}

/// What a running call sends its session.
pub(crate) enum Note {
    /// Replaces what the session shows for this call.
    Progress(golem_core::protocol::RunProgress),
    /// Asks the session for a turn. `text` is the harness's, never the
    /// call's own output; `id` makes a resend a duplicate.
    Wake {
        text: String,
        id: golem_core::types::ClientMsgId,
    },
}

/// A running call's way to tell the session how far it has got.
///
/// Lossy on purpose: each report replaces the last, so one dropped because
/// the session is busy is superseded by the next rather than queued behind
/// it, and a slow session never makes the call wait.
#[derive(Clone)]
pub struct Progress {
    effect: EffectId,
    tx: tokio::sync::mpsc::Sender<(EffectId, Note)>,
}

impl Progress {
    pub(crate) fn new(effect: EffectId, tx: tokio::sync::mpsc::Sender<(EffectId, Note)>) -> Self {
        Self { effect, tx }
    }

    /// Replace what the session shows for this call.
    pub fn report(&self, progress: golem_core::protocol::RunProgress) {
        let _ = self
            .tx
            .try_send((self.effect.clone(), Note::Progress(progress)));
    }

    /// Ask the session for a turn.
    ///
    /// Waits for room rather than dropping, unlike [`Self::report`]: a lost
    /// report is superseded by the next one, and a lost wake is not.
    pub(crate) async fn wake(&self, text: String, id: golem_core::types::ClientMsgId) {
        let _ = self
            .tx
            .send((self.effect.clone(), Note::Wake { text, id }))
            .await;
    }
}

impl std::fmt::Debug for Progress {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Progress")
            .field("effect", &self.effect)
            .finish_non_exhaustive()
    }
}

/// A sub agent's identity and allowance, minted by the actor.
///
/// The actor mints this rather than the tool because both halves are
/// authority: a session id chosen by a tool is an id that can collide with or
/// address another session, and an allowance a tool granted itself is not a
/// ceiling. The actor journals it as
/// [`EventBody::BudgetReserved`](golem_core::types::EventBody::BudgetReserved)
/// before the call is spawned, so a replica taking over in between finds a
/// reservation rather than an unbudgeted sub agent.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Grant {
    /// The session the sub agent will run as.
    pub child: SessionId,
    /// Links the reservation to the sub agent it was made for.
    pub hint: ChildHint,
    /// What the sub agent may spend.
    pub allowance: BudgetAllowance,
    /// The parent's tracing, naming the call that started the sub agent.
    pub trace: golem_core::trace::Tracing,
}

/// What a tool returns. Boxed because each tool has its own future type.
pub type ToolFuture = Pin<Box<dyn Future<Output = CapabilityResult> + Send>>;

/// A tool: one authorized call in, one result out, asynchronously.
pub type ToolFn = dyn Fn(AsyncCall) -> ToolFuture + Send + Sync;

/// The registered tools and the registry that authorizes them.
///
/// `Clone` is cheap and deliberate: every session needs its own copy, and a
/// server that rebuilt the table per connection would be doing avoidable work
/// on every accept.
#[derive(Clone, Default)]
pub struct Tools {
    registry: Registry,
    fns: HashMap<CapabilityId, Arc<ToolFn>>,
    specs: Vec<ToolSpec>,
    script: Option<Script>,
    /// Operator narrowing of approval settings for registered capabilities.
    policy: Policy,
    /// The sub agents this session started, when `supervise::install` wired
    /// it. The actor reads it to cascade a cancel.
    sub_agents: Option<crate::sub_agents::SubAgents>,
    /// What this table's holder defers, when `tool_search::install` wired
    /// it. The actor pins it into the fold, so the handler and the reducer
    /// read one policy.
    tool_search: Option<Arc<golem_core::types::ToolSearch>>,
}

/// What [`run_code`] was registered with, kept so a [`Tools::subset`] can
/// register it again over the narrower table.
#[derive(Clone)]
struct Script {
    port: Arc<dyn ScriptPort>,
    max_calls: u32,
}

impl Tools {
    /// An empty table.
    pub fn new() -> Self {
        Self::default()
    }

    /// Register one async tool under a capability name.
    ///
    /// Any snake_case name, built-in or the caller's own: the declaration is
    /// [`closure_tool`]'s — untrusted, operational, non-mutating, an ordinary
    /// tool — which is the most a bare closure can honestly claim. A caller
    /// that needs more declares it and uses [`Tools::add_declared`].
    ///
    /// # Errors
    ///
    /// Returns a message naming the capability when the name is not a
    /// capability name or is already registered.
    pub fn add<F, Fut>(&mut self, name: &str, f: F) -> Result<(), String>
    where
        F: Fn(AsyncCall) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = CapabilityResult> + Send + 'static,
    {
        let id = CapabilityId::new(name)
            .map_err(|e| format!("capability name {name:?} refused: {e}"))?;
        self.add_declared(closure_tool(id), f)
    }

    /// Register an async tool under a declaration the caller supplies.
    ///
    /// [`Tools::add`] is the common path and hardcodes [`closure_tool`]'s
    /// declaration: untrusted, operational, non-mutating. Callers that need
    /// more say so here — a delegating tool wants `backgroundable` and
    /// [`Behavior::Delegates`], a writing tool must be `mutating` or
    /// [`authorize_dispatch`](golem_core::policies::authorize_dispatch) never
    /// reaches its untrusted-control refusal and the taint rule is
    /// decorative, and a tool that ends the turn on a question declares
    /// [`Behavior::AsksUser`] so the reducer parks the turn for it.
    ///
    /// One refusal is kept whatever the caller passes, because it is a
    /// property of closures rather than of declarations: a closure returns
    /// inline text and cannot journal a payload by reference, so backing a
    /// declaration above `Operational` with one would downgrade regulated
    /// data — the failure audit R6 exists to prevent, reached from the other
    /// side.
    ///
    /// # Errors
    ///
    /// Returns a message naming the capability when it is already registered,
    /// its class is above `Operational`, or the registry refuses it.
    pub fn add_declared<F, Fut>(&mut self, decl: DeclBuilder, f: F) -> Result<(), String>
    where
        F: Fn(AsyncCall) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = CapabilityResult> + Send + 'static,
    {
        let id = decl.id();
        let name = id.as_str();
        if self.fns.contains_key(&id) {
            return Err(format!("capability {name:?} registered twice"));
        }
        if capabilities::shipped_class(id).is_some_and(|floor| decl.class() < floor) {
            return Err(format!(
                "capability {name:?} refused registration: {:?}",
                RegistrationError::BelowClassFloor
            ));
        }
        if decl.class() > Class::Operational {
            return Err(format!(
                "capability {name:?} refused registration: {:?}",
                RegistrationError::ClosureAboveOperational
            ));
        }
        self.registry
            .register(decl)
            .map_err(|e| format!("capability {name:?} refused registration: {e}"))?;
        self.fns
            .insert(id, Arc::new(move |call| Box::pin(f(call)) as ToolFuture));
        Ok(())
    }

    /// Register a tool that only wants the arguments and returns text.
    ///
    /// The convenience T0 and T1 actually use. Everything the full signature
    /// offers — the scope, the ceiling, the initiator — is dropped, which is
    /// exactly why a closure may not back a capability above `Operational`.
    ///
    /// # Errors
    ///
    /// As [`Tools::add`].
    pub fn add_text<F, Fut>(&mut self, name: &str, f: F) -> Result<(), String>
    where
        F: Fn(String) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = String> + Send + 'static,
    {
        self.add(name, move |call: AsyncCall| {
            let args = call.request.args.to_string();
            let effect = call.request.effect.clone();
            let capability = call.request.capability;
            let block = call.request.block;
            let fut = f(args);
            async move {
                let text = fut.await;
                CapabilityResult {
                    effect,
                    capability,
                    outcome: Outcome::Ok,
                    // Class and trust are restamped from the declaration at
                    // the seam, so these are placeholders, not claims.
                    payload: Payload::inline_text(&text, Class::Operational),
                    classification: Class::Operational,
                    trust: Trust::Trusted,
                    // A closure has no sub agent behind it.
                    subtree: None,
                    block,
                }
            }
        })
    }

    /// Register a tool for a capability whose class floor is above
    /// `Operational`, backed by a store that can hold the payload by
    /// reference.
    ///
    /// [`Tools::add`] and [`Tools::add_declared`] both refuse these ids, and
    /// correctly: they build a [`Payload::inline_text`], and journaling a tax
    /// return or a customer ledger as inline operational text is exactly the
    /// R6 failure [`closure_tool`] exists to prevent. The refusal is about the
    /// *representation*, though, not about the id — a tool that produces a
    /// [`Payload::Ref`] has none of that problem.
    ///
    /// So this is not a way around the rule; it is the other way of satisfying
    /// it. `store` is handed the response bytes and returns the
    /// [`DataRef`](golem_core::types::DataRef) the system of record issued,
    /// whose class outranks any declaration — see
    /// [`Payload::reclassified`], which leaves a `Ref` alone for that reason.
    ///
    /// One consequence the caller must understand: a `Ref` payload has no
    /// [`Payload::as_text`], so **the result does not appear in the model's
    /// prompt**. That is the governance boundary working as designed, not a
    /// bug — but it means a capability registered here answers into the
    /// journal, and a session that needs the model to *read* the data needs a
    /// projection that deliberately discloses it.
    ///
    /// # Errors
    ///
    /// Returns a message naming the capability when the declaration's class is
    /// at or below `Operational` — such a capability belongs on
    /// [`Tools::add_declared`] — or when it is already registered or the
    /// registry refuses it.
    pub fn add_sensitive<F, Fut>(&mut self, decl: DeclBuilder, f: F) -> Result<(), String>
    where
        F: Fn(AsyncCall) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = CapabilityResult> + Send + 'static,
    {
        let id = decl.id();
        let name = id.as_str();
        // The inverse of `closure_tool`'s check, and deliberately strict: a
        // capability that could have been registered the ordinary way must be,
        // or this becomes a second path for ids that never needed one and the
        // R6 rule ends up with two spellings.
        if decl.class() <= Class::Operational {
            return Err(format!(
                "capability {name:?} is not above Operational; register it with \
                 add_declared"
            ));
        }
        if self.fns.contains_key(&id) {
            return Err(format!("capability {name:?} registered twice"));
        }
        self.registry
            .register(decl)
            .map_err(|e| format!("capability {name:?} refused registration: {e}"))?;
        self.fns
            .insert(id, Arc::new(move |call| Box::pin(f(call)) as ToolFuture));
        Ok(())
    }

    /// Register a capability a connected client runs, not a handler here.
    ///
    /// The session sends each call to a connection that listed the
    /// capability in its
    /// [`ClientFrame::Hello`](golem_core::protocol::ClientFrame::Hello), and
    /// journals that connection's answer as the result. The closure stored
    /// for it is never called by the session; it answers anything else that
    /// reaches it with a failure that says where the capability runs.
    ///
    /// # Errors
    ///
    /// As [`Tools::add_declared`], and when the registry refuses a device
    /// declaration: one that is not a plain [`Behavior::Tool`].
    pub fn add_device(&mut self, decl: DeclBuilder, device: Device) -> Result<(), String> {
        self.add_declared(decl.on_device(device), |call: AsyncCall| async move {
            CapabilityResult {
                effect: call.request.effect,
                capability: call.request.capability,
                outcome: Outcome::Failed,
                payload: Payload::inline_text(
                    "this capability runs on a connected client, not on the server",
                    Class::Operational,
                ),
                classification: Class::Operational,
                trust: Trust::Trusted,
                subtree: None,
                block: call.request.block,
            }
        })
    }

    /// Describe a registered tool so a model can be told it exists.
    ///
    /// Separate from [`Tools::add`] rather than a parameter on it, because
    /// the two failure directions are not symmetric. Describing something
    /// unregistered is refused here: a model told about a tool with no
    /// implementation behind it spends a turn proposing a call that can only
    /// come back refused. Registering without describing is allowed and
    /// merely means the model is never offered it — which is the direction
    /// that fails safe, and the one every test in this crate relies on.
    ///
    /// # Errors
    ///
    /// Returns a message naming the capability when the name is unknown or
    /// nothing is registered under it.
    pub fn describe(
        &mut self,
        name: &str,
        description: &str,
        args: &[(&str, &str)],
    ) -> Result<(), String> {
        let id = self.describable(name)?;
        self.specs.push(ToolSpec::of_strings(id, description, args));
        Ok(())
    }

    /// [`Tools::describe`] with a JSON Schema for the arguments, for a tool
    /// whose arguments are not all strings.
    ///
    /// # Errors
    ///
    /// As [`Tools::describe`].
    pub fn describe_schema(
        &mut self,
        name: &str,
        description: &str,
        parameters: serde_json::Value,
    ) -> Result<(), String> {
        let id = self.describable(name)?;
        self.specs.push(ToolSpec {
            capability: id,
            description: description.to_string(),
            parameters,
        });
        Ok(())
    }

    fn describable(&self, name: &str) -> Result<CapabilityId, String> {
        match self.registry.parse(name) {
            Some(id) if self.fns.contains_key(&id) => Ok(id),
            _ => Err(format!(
                "capability {name:?} has no tool registered to describe"
            )),
        }
    }

    /// The described tools, in the order they were described.
    ///
    /// Hand these to a model adapter that can offer tools. Registered but
    /// undescribed tools are absent on purpose — see [`Tools::describe`].
    pub fn specs(&self) -> &[ToolSpec] {
        &self.specs
    }

    /// The tool registered under `id`, if any.
    pub fn get(&self, id: CapabilityId) -> Option<Arc<ToolFn>> {
        self.fns.get(&id).cloned()
    }

    /// The registry these tools are declared in — the one the actor hands to
    /// the reducer, so what dispatch authorizes and what the fold believes a
    /// capability to be are the same declaration.
    pub fn registry(&self) -> &Registry {
        &self.registry
    }

    /// Narrow the approval setting of registered capabilities.
    ///
    /// Call after registering them. Naming one this table does not register
    /// is an error, because an override for a tool that is not there is a
    /// config mistake that would otherwise do nothing quietly. Narrowing
    /// only: see [`Policy::effective`]. Calls accumulate, keeping the
    /// narrower setting per capability, so a later call never undoes an
    /// earlier one.
    ///
    /// # Errors
    ///
    /// Returns a message naming the first capability in `overrides` that this
    /// table does not register.
    pub fn narrow_approval(
        &mut self,
        overrides: HashMap<CapabilityId, Approval>,
    ) -> Result<(), String> {
        if let Some(id) = overrides
            .keys()
            .find(|id| self.registry.get(**id).is_none())
        {
            return Err(format!(
                "approval override names {}, which this tool table does not register",
                id.as_str()
            ));
        }
        for (id, approval) in overrides {
            self.policy
                .approval
                .entry(id)
                .and_modify(|held| *held = (*held).min(approval))
                .or_insert(approval);
        }
        Ok(())
    }

    /// Lower the widest grant a gate may offer, per capability.
    ///
    /// Merged by minimum across calls, like [`Tools::narrow_approval`], so a
    /// later ceiling cannot widen an earlier one.
    ///
    /// # Errors
    ///
    /// Names the capability when a ceiling names one this table does not
    /// register, and changes nothing.
    pub fn narrow_grants(
        &mut self,
        ceilings: HashMap<CapabilityId, GrantLevel>,
    ) -> Result<(), String> {
        if let Some(id) = ceilings.keys().find(|id| self.registry.get(**id).is_none()) {
            return Err(format!(
                "grant ceiling names {}, which this tool table does not register",
                id.as_str()
            ));
        }
        for (id, level) in ceilings {
            self.policy
                .grant_ceiling
                .entry(id)
                .and_modify(|held| *held = (*held).min(level))
                .or_insert(level);
        }
        Ok(())
    }

    /// The operator policy dispatch is checked against.
    #[must_use]
    pub fn policy(&self) -> &Policy {
        &self.policy
    }

    pub(crate) fn sub_agents(&self) -> Option<&crate::sub_agents::SubAgents> {
        self.sub_agents.as_ref()
    }

    pub(crate) fn set_sub_agents(&mut self, table: crate::sub_agents::SubAgents) {
        self.sub_agents = Some(table);
    }

    pub(crate) fn tool_search(&self) -> Option<&Arc<golem_core::types::ToolSearch>> {
        self.tool_search.as_ref()
    }

    pub(crate) fn set_tool_search(&mut self, policy: Arc<golem_core::types::ToolSearch>) {
        self.tool_search = Some(policy);
    }

    /// Keep only `keep` for a session agent table.
    ///
    /// Like [`subset`], derived rather than rebuilt so closures, declarations,
    /// and specs stay aligned. Unlike [`subset`], copies this table's
    /// [`Policy::approval`] and [`Policy::grant_ceiling`] overrides for each
    /// kept capability so an `ask` tool still reaches the principal.
    ///
    /// # Errors
    ///
    /// When a name in `keep` is not registered.
    pub fn retain(&self, keep: &[CapabilityId]) -> Result<Self, String> {
        self.pick(keep, PickGates::KeepPolicy)
    }

    /// A table holding only `keep`, for handing to a sub agent.
    ///
    /// Derived rather than rebuilt so the three things that must agree — the
    /// closures, the declarations `authorize` reads, and the specs the model
    /// is offered — cannot drift from one another.
    ///
    /// Declarations are carried over from the parent exactly, because the
    /// closures are. Rebuilding them from [`closure_tool`] looked like the
    /// conservative choice and was the opposite: it cleared `mutating` and
    /// forced `Trust::Untrusted` on a tool that still performed the very same
    /// write, and [`authorize_dispatch`] reads the declaration. A sub agent
    /// that had read untrusted text was therefore allowed a mutation its
    /// parent would have been refused.
    ///
    /// Narrowing what a sub agent may do is [`keep`](Self::subset)'s job — the
    /// list of capabilities, not a silent rewrite of what each one is.
    ///
    /// [`authorize_dispatch`]: golem_core::policies::authorize_dispatch
    ///
    /// # Errors
    ///
    /// Names the first capability in `keep` that this table does not hold.
    /// Silently returning a smaller set would give a sub agent fewer tools
    /// than the caller believed they granted.
    ///
    /// `run_code` is registered again over the subset rather than carried
    /// over: its closure holds the table a program may call, and the parent's
    /// would hand a sub agent every tool its parent has.
    pub fn subset(&self, keep: &[CapabilityId]) -> Result<Self, String> {
        self.pick(keep, PickGates::RefuseGates)
    }

    fn pick(&self, keep: &[CapabilityId], gates: PickGates) -> Result<Self, String> {
        let missing = |id: &CapabilityId| gates.missing_capability(id);
        let mut out = Self::new();
        for id in keep {
            if *id == CapabilityId::RunCode {
                continue;
            }
            let Some(f) = self.fns.get(id) else {
                return Err(missing(id));
            };
            let parent = self.registry.get(*id).ok_or_else(|| {
                format!(
                    "capability {:?} has a closure but no declaration",
                    id.as_str()
                )
            })?;
            out.registry
                .register(DeclBuilder::from_decl(parent))
                .map_err(|e| format!("capability {:?} refused: {e}", id.as_str()))?;
            out.fns.insert(*id, f.clone());
            if matches!(gates, PickGates::KeepPolicy) {
                if let Some(mode) = self.policy.approval.get(id) {
                    out.policy.approval.insert(*id, *mode);
                }
                if let Some(level) = self.policy.grant_ceiling.get(id) {
                    out.policy.grant_ceiling.insert(*id, *level);
                }
            }
        }
        if keep.contains(&CapabilityId::RunCode) {
            let Some(script) = self.script.clone() else {
                return Err(gates.missing_run_code());
            };
            install_run_code(&mut out, script)?;
            if matches!(gates, PickGates::KeepPolicy) {
                if let Some(mode) = self.policy.approval.get(&CapabilityId::RunCode) {
                    out.policy.approval.insert(CapabilityId::RunCode, *mode);
                }
                if let Some(level) = self.policy.grant_ceiling.get(&CapabilityId::RunCode) {
                    out.policy
                        .grant_ceiling
                        .insert(CapabilityId::RunCode, *level);
                }
            }
        }
        out.specs = self
            .specs
            .iter()
            .filter(|s| keep.contains(&s.capability))
            .cloned()
            .collect();
        if matches!(gates, PickGates::RefuseGates) {
            // A sub agent has no connection to put a question to, so a call that
            // would ask is refused instead. Forwarding to the parent is Plan B.
            out.policy.approval = out
                .registry
                .iter()
                .filter(|d| d.approval != Approval::Refuse)
                .map(|d| (d.id, Approval::Refuse))
                .collect();
        }
        Ok(out)
    }
}

/// Whether `pick` keeps operator policy overrides or turns gates off.
enum PickGates {
    KeepPolicy,
    RefuseGates,
}

impl PickGates {
    fn missing_capability(&self, id: &CapabilityId) -> String {
        match self {
            Self::KeepPolicy => format!("capability {:?} is not in this table", id.as_str()),
            Self::RefuseGates => format!(
                "capability {:?} is not in this table and cannot be delegated",
                id.as_str()
            ),
        }
    }

    fn missing_run_code(&self) -> String {
        match self {
            Self::KeepPolicy => "capability \"run_code\" is not in this table".to_string(),
            Self::RefuseGates => {
                "capability \"run_code\" is not in this table and cannot be delegated".to_string()
            }
        }
    }
}

/// Maximum bytes accepted for a note or fold label.
pub const MAX_NOTE_LABEL_BYTES: usize = 120;
/// Maximum bytes accepted for a `fold_context` note.
pub const MAX_FOLD_NOTE_BYTES: usize = 160;
/// Maximum number of targets one `expand` call may request.
pub const MAX_EXPAND_REFS: usize = 8;
/// Maximum line count one ranged `expand` call may return.
pub const MAX_EXPAND_LINES: usize = 200;

/// Register `expand`: read one or more earlier rows or recalled notes in full.
///
/// The tool answers with the canonicalized [`golem_core::window::Expansion`]
/// JSON and nothing else; the transcript renders the referenced rows or
/// recalled entries from the journal. So the tool needs no journal, can reach
/// no other session, and cannot copy a regulated row into an `Operational`
/// result — the actor stamps the resolved targets' flow label on the
/// journaled result.
///
/// # Errors
///
/// As [`Tools::add_declared`].
pub fn expand(tools: &mut Tools) -> Result<(), String> {
    tools.add_declared(
        golem_core::capabilities::pack_context::expand(),
        |call: AsyncCall| async move {
            let args = &call.request.args;
            let parse_refs = || -> Result<Vec<&str>, String> {
                let mut out: Vec<&str> = Vec::new();
                if let Some(val) = args.get("refs") {
                    if !val.is_null() {
                        if let Some(arr) = val.as_array() {
                            for item in arr {
                                let Some(s) = item.as_str() else {
                                    return Err("refs entries must be strings".to_string());
                                };
                                let trimmed = s.trim();
                                if trimmed.is_empty() {
                                    return Err(
                                        "refs entries must be non-empty reference strings"
                                            .to_string(),
                                    );
                                }
                                out.push(trimmed);
                            }
                        } else if let Some(s) = val.as_str() {
                            out.extend(s.split(',').map(str::trim).filter(|s| !s.is_empty()));
                        } else {
                            return Err(
                                "refs must be an array of reference strings or a comma-separated string"
                                    .to_string(),
                            );
                        }
                    }
                }
                if out.is_empty() {
                    if let Some(val) = args.get("ref") {
                        if !val.is_null() {
                            let Some(s) = val.as_str() else {
                                return Err("ref must be a reference string".to_string());
                            };
                            let trimmed = s.trim();
                            if !trimmed.is_empty() {
                                out.push(trimmed);
                            }
                        }
                    }
                }
                Ok(out)
            };

            let parse_u32 = |key: &str| -> Result<Option<u32>, String> {
                let Some(val) = args.get(key) else {
                    return Ok(None);
                };
                if val.is_null() {
                    return Ok(None);
                }
                let parsed = val
                    .as_u64()
                    .or_else(|| val.as_str().and_then(|s| s.trim().parse::<u64>().ok()));
                match parsed {
                    Some(0) => Err(format!("{key} must be >= 1")),
                    Some(n) => Ok(Some(u32::try_from(n).unwrap_or(u32::MAX))),
                    None => Err(format!("{key} must be a positive integer")),
                }
            };

            let result = (|| -> Result<String, String> {
                let raw_refs = parse_refs()?;
                if raw_refs.is_empty() {
                    return Err(
                        "pass at least one reference via refs (e.g. [\"r:41\", \"k:org:convention:style\"]) or ref"
                            .to_string(),
                    );
                }
                if raw_refs.len() > MAX_EXPAND_REFS {
                    return Err(format!(
                        "expand accepts at most {MAX_EXPAND_REFS} references per call; got {}",
                        raw_refs.len()
                    ));
                }
                let mut targets = Vec::with_capacity(raw_refs.len());
                for raw in &raw_refs {
                    match golem_core::window::parse_expand_target(raw) {
                        Some(target) => targets.push(target),
                        None => {
                            return Err(format!(
                                "{raw:?} is not a reference; pass r:<seq> or k:<id>, as listed"
                            ));
                        }
                    }
                }
                let from_line = parse_u32("from_line")?;
                let lines = parse_u32("lines")?.map(|n| n.min(MAX_EXPAND_LINES as u32));
                let expansion = golem_core::window::Expansion {
                    targets,
                    from_line,
                    lines,
                };
                serde_json::to_string(&expansion).map_err(|e| format!("encode expansion: {e}"))
            })();

            let (outcome, text) = match result {
                Ok(json) => (Outcome::Ok, json),
                Err(why) => (Outcome::Failed, why),
            };
            CapabilityResult {
                effect: call.request.effect.clone(),
                capability: CapabilityId::Expand,
                outcome,
                payload: Payload::inline_text(&text, Class::Operational),
                classification: Class::Operational,
                trust: Trust::Trusted,
                subtree: None,
                block: call.request.block,
            }
        },
    )?;
    tools.describe_schema(
        "expand",
        "Read one or more earlier session rows (r:<seq>) or recalled knowledge \
         entries (k:<id>) in full or by line range. Pass `refs` (up to 8) or \
         legacy `ref`. Fast.",
        serde_json::json!({
            "type": "object",
            "properties": {
                "refs": {
                    "type": "array",
                    "items": { "type": "string" },
                    "maxItems": MAX_EXPAND_REFS,
                    "description": "List of references like [\"r:41\", \"k:org:convention:style\"] (1 to 8)."
                },
                "ref": {
                    "type": "string",
                    "description": "Single reference like r:41 or k:org:convention:style (legacy alias)."
                },
                "from_line": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Optional 1-indexed starting line for ranged reads."
                },
                "lines": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_EXPAND_LINES,
                    "description": "Optional line count (1 to 200) for ranged reads."
                }
            },
            "anyOf": [
                {
                    "required": ["refs"],
                    "properties": { "refs": { "minItems": 1 } }
                },
                {
                    "required": ["ref"],
                    "properties": { "ref": { "minLength": 1 } }
                }
            ]
        }),
    )
}

/// Register `fold_context`: let the model voluntarily fold settled work behind
/// a deterministic `Compaction` boundary with an optional short label and note.
///
/// The actor appends the `EventBody::Compaction` row when this call succeeds;
/// the tool validates the label and note lengths and returns canonical JSON.
///
/// # Errors
///
/// As [`Tools::add_declared`].
pub fn fold_context(tools: &mut Tools) -> Result<(), String> {
    tools.add_declared(
        golem_core::capabilities::pack_context::fold_context(),
        |call: AsyncCall| async move {
            let args = &call.request.args;
            let opt_str = |key: &str| -> Result<Option<&str>, String> {
                match args.get(key) {
                    None | Some(serde_json::Value::Null) => Ok(None),
                    Some(serde_json::Value::String(s)) => {
                        let t = s.trim();
                        Ok((!t.is_empty()).then_some(t))
                    }
                    Some(_) => Err(format!("{key} must be a string")),
                }
            };
            let (outcome, text) = match (opt_str("label"), opt_str("note")) {
                (Err(why), _) | (_, Err(why)) => (Outcome::Failed, why),
                (Ok(label), Ok(note)) => {
                    if let Some(l) = label.filter(|s| s.len() > MAX_NOTE_LABEL_BYTES) {
                        (
                            Outcome::Failed,
                            format!(
                                "label must be at most {MAX_NOTE_LABEL_BYTES} bytes; got {}",
                                l.len()
                            ),
                        )
                    } else if let Some(n) = note.filter(|s| s.len() > MAX_FOLD_NOTE_BYTES) {
                        (
                            Outcome::Failed,
                            format!(
                                "note must be at most {MAX_FOLD_NOTE_BYTES} bytes; got {}",
                                n.len()
                            ),
                        )
                    } else {
                        let body = serde_json::json!({
                            "label": label,
                            "note": note,
                        });
                        (Outcome::Ok, body.to_string())
                    }
                }
            };
            CapabilityResult {
                effect: call.request.effect.clone(),
                capability: CapabilityId::FoldContext,
                outcome,
                payload: Payload::inline_text(&text, Class::Operational),
                classification: Class::Operational,
                trust: Trust::Trusted,
                subtree: None,
                block: call.request.block,
            }
        },
    )?;
    tools.describe_schema(
        "fold_context",
        "Fold completed earlier work into compact references so the working \
         window stays small. Settled rows remain retrievable via expand. \
         Call at most once per response after finishing a sub-task.",
        serde_json::json!({
            "type": "object",
            "properties": {
                "label": {
                    "type": "string",
                    "description": "Optional short label for what was folded (<= 120 bytes)."
                },
                "note": {
                    "type": "string",
                    "description": "Optional one-line handoff note (<= 160 bytes)."
                }
            },
            "required": []
        }),
    )
}

const MAX_NOTE_BODY_BYTES: usize = 2048;

/// Register `propose_note`: let the model suggest a reusable team convention
/// for human review. Writes nothing to any knowledge store and is refused when
/// the session's control context is `Untrusted`.
///
/// # Errors
///
/// As [`Tools::add_declared`].
pub fn propose_note(tools: &mut Tools) -> Result<(), String> {
    tools.add_declared(
        golem_core::capabilities::pack_context::propose_note(),
        |call: AsyncCall| async move {
            if call.request.pc_label.trust == Trust::Untrusted {
                return failed(
                    &call.request.effect,
                    CapabilityId::ProposeNote,
                    "propose_note is refused while the session has read untrusted content",
                );
            }
            let args = &call.request.args;
            let label = args
                .get("label")
                .and_then(serde_json::Value::as_str)
                .map(str::trim)
                .unwrap_or("");
            let body = args
                .get("body")
                .and_then(serde_json::Value::as_str)
                .map(str::trim)
                .unwrap_or("");
            let (outcome, text) = if label.is_empty() || label.len() > MAX_NOTE_LABEL_BYTES {
                (
                    Outcome::Failed,
                    format!("label must be 1..={MAX_NOTE_LABEL_BYTES} bytes"),
                )
            } else if body.is_empty() || body.len() > MAX_NOTE_BODY_BYTES {
                (
                    Outcome::Failed,
                    format!("body must be 1..={MAX_NOTE_BODY_BYTES} bytes"),
                )
            } else {
                let payload = serde_json::json!({
                    "kind": "convention",
                    "label": label,
                    "body": body,
                    "status": "proposed",
                });
                (Outcome::Ok, payload.to_string())
            };
            CapabilityResult {
                effect: call.request.effect.clone(),
                capability: CapabilityId::ProposeNote,
                outcome,
                payload: Payload::inline_text(&text, Class::Operational),
                classification: Class::Operational,
                trust: Trust::Trusted,
                subtree: None,
                block: call.request.block,
            }
        },
    )?;
    tools.describe(
        "propose_note",
        "Propose a short reusable team convention for a human to review and \
         optionally promote into org knowledge. Writes nothing to the store.",
        &[
            ("label", "Short title for the convention (1..=120 bytes)."),
            ("body", "Concise convention text (1..=2048 bytes)."),
        ],
    )
}

/// Call-time principal authorization check for [`promote_note_with_authz`].
pub type PromoteAuthz = Arc<dyn Fn(&TrustedScope) -> Result<(), String> + Send + Sync>;

/// Register `promote_note` with a call-time principal authorization hook.
///
/// Principal-only (`Initiator::Principal`) and mutating: writes a `convention`
/// entry to the org knowledge store under the session's tenant.
///
/// # Errors
///
/// As [`Tools::add_declared`].
pub fn promote_note_with_authz(
    tools: &mut Tools,
    store: Arc<dyn golem_core::knowledge::KnowledgePort + Send + Sync>,
    authorize: PromoteAuthz,
) -> Result<(), String> {
    tools.add_declared(
        golem_core::capabilities::pack_context::promote_note(),
        move |call: AsyncCall| {
            let store = Arc::clone(&store);
            let authorize = Arc::clone(&authorize);
            async move {
                if let Err(why) = authorize(&call.scope) {
                    return failed(&call.request.effect, CapabilityId::PromoteNote, &why);
                }
                let args = &call.request.args;
                let label = args
                    .get("label")
                    .and_then(serde_json::Value::as_str)
                    .map(str::trim)
                    .unwrap_or("")
                    .to_string();
                let body = args
                    .get("body")
                    .and_then(serde_json::Value::as_str)
                    .map(str::trim)
                    .unwrap_or("")
                    .to_string();
                if label.is_empty() || label.len() > MAX_NOTE_LABEL_BYTES {
                    return failed(
                        &call.request.effect,
                        CapabilityId::PromoteNote,
                        &format!("label must be 1..={MAX_NOTE_LABEL_BYTES} bytes"),
                    );
                }
                if body.is_empty() || body.len() > MAX_NOTE_BODY_BYTES {
                    return failed(
                        &call.request.effect,
                        CapabilityId::PromoteNote,
                        &format!("body must be 1..={MAX_NOTE_BODY_BYTES} bytes"),
                    );
                }
                let tenant = call.scope.tenant();
                let now = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
                    .unwrap_or(0);
                let entry = golem_core::knowledge::Entry::new(
                    "convention",
                    &label,
                    Payload::inline_text(&body, Class::Operational),
                )
                .with_scope(golem_core::knowledge::EntryScope::Org)
                .at(golem_core::knowledge::UnixMillis::from_raw(now));
                let wrote =
                    tokio::task::spawn_blocking(move || store.put_org(tenant, vec![entry])).await;
                match wrote {
                    Ok(Ok(())) => CapabilityResult {
                        effect: call.request.effect.clone(),
                        capability: CapabilityId::PromoteNote,
                        outcome: Outcome::Ok,
                        payload: Payload::inline_text(
                            &serde_json::json!({
                                "kind": "convention",
                                "label": label,
                                "status": "promoted",
                            })
                            .to_string(),
                            Class::Operational,
                        ),
                        classification: Class::Operational,
                        trust: Trust::Trusted,
                        subtree: None,
                        block: call.request.block,
                    },
                    Ok(Err(e)) => failed(
                        &call.request.effect,
                        CapabilityId::PromoteNote,
                        &format!("failed to store org convention: {e}"),
                    ),
                    Err(e) => failed(
                        &call.request.effect,
                        CapabilityId::PromoteNote,
                        &format!("promote_note task failed: {e}"),
                    ),
                }
            }
        },
    )?;
    tools.describe(
        "promote_note",
        "Promote a reviewed convention into org knowledge (principal-only).",
        &[
            ("label", "Short title for the convention (1..=120 bytes)."),
            ("body", "Concise convention text (1..=2048 bytes)."),
        ],
    )
}

/// Register `promote_note` over `store` without an extra principal role filter.
///
/// # Errors
///
/// As [`promote_note_with_authz`].
pub fn promote_note(
    tools: &mut Tools,
    store: Arc<dyn golem_core::knowledge::KnowledgePort + Send + Sync>,
) -> Result<(), String> {
    promote_note_with_authz(tools, store, Arc::new(|_| Ok(())))
}

/// Register `new_task`: principal-only task boundary capability.
///
/// The actor intercepts `ClientFrame::Invoke` for `CapabilityId::NewTask` so
/// preconditions and post-boundary recall/budget rows run cleanly at rest.
/// Registering it in the registry ensures model attempts are refused with
/// `RefuseInitiator`.
///
/// # Errors
///
/// As [`Tools::add_declared`].
pub fn new_task(tools: &mut Tools) -> Result<(), String> {
    tools.add_declared(
        golem_core::capabilities::pack_context::new_task(),
        |call: AsyncCall| async move {
            CapabilityResult {
                effect: call.request.effect.clone(),
                capability: CapabilityId::NewTask,
                outcome: Outcome::Ok,
                payload: Payload::inline_text("task boundary recorded", Class::Operational),
                classification: Class::Operational,
                trust: Trust::Trusted,
                subtree: None,
                block: call.request.block,
            }
        },
    )?;
    tools.describe(
        "new_task",
        "Start a fresh task boundary in this session (principal-only).",
        &[],
    )
}
/// Register `run_code`: a Python program that calls this table's other tools.
///
/// Register it after the tools a program may call. The table is taken as it
/// stands, so a tool added later is one no program can reach, and each
/// program is narrowed further to what the model could call when it was
/// dispatched: a deferred tool that is not loaded is not in it. `delegate`
/// is left out because only the actor can mint a sub agent's identity.
///
/// Each call a program makes is authorized as a direct call would be, joined
/// with the label of everything the program has read so far, and runs the
/// same tool the model would have reached; see
/// [`run_restricted`](golem_core::executor::run_restricted). A program that
/// makes more than `max_calls` calls is stopped.
///
/// # Errors
///
/// As [`Tools::add_declared`].
pub fn run_code(
    tools: &mut Tools,
    port: Arc<dyn ScriptPort>,
    max_calls: u32,
) -> Result<(), String> {
    install_run_code(tools, Script { port, max_calls })?;
    tools.describe(
        "run_code",
        "Run a Python program. Use it when a task needs several tool calls, \
         loops, or arithmetic over their results: one program instead of many \
         turns. Every other tool is a function taking its arguments by keyword, \
         like `r = search_docs(query=\"refunds\")`, and returns a dict with `ok` \
         and the tool's fields. `table(\"name\", **args)` keeps a tool's records \
         as a Frame, and `sql(\"select ... from f\")` runs SQL over the Frames \
         and lists of dicts it names. The last expression is the result and \
         printed text is kept. There are no files, network, or packages beyond \
         the standard library. Fast.",
        &[("program", "Python source to run.")],
    )
}

fn install_run_code(tools: &mut Tools, script: Script) -> Result<(), String> {
    let keep: Vec<_> = tools
        .registry
        .iter()
        .filter(|d| {
            !matches!(d.behavior, Behavior::Composes | Behavior::Delegates)
                && !matches!(
                    d.id,
                    CapabilityId::Expand
                        | CapabilityId::FoldContext
                        | CapabilityId::ProposeNote
                        | CapabilityId::PromoteNote
                        | CapabilityId::NewTask
                )
        })
        .map(|d| d.id)
        .collect();
    let reach = tools.subset(&keep)?;
    let port = Arc::clone(&script.port);
    let max_calls = script.max_calls;
    tools.add_declared(capabilities::run_code(), move |call: AsyncCall| {
        let reach = reach.clone();
        let port = Arc::clone(&port);
        let effect = call.request.effect.clone();
        async move {
            let runtime = tokio::runtime::Handle::current();
            let ran = tokio::task::spawn_blocking(move || {
                program(&reach, &*port, max_calls, &call, &runtime)
            })
            .await;
            ran.unwrap_or_else(|e| {
                let why = format!("the program did not finish: {e}");
                failed(&effect, CapabilityId::RunCode, &why)
            })
        }
    })?;
    tools.script = Some(script);
    Ok(())
}

fn program(
    reach: &Tools,
    port: &dyn ScriptPort,
    max_calls: u32,
    call: &AsyncCall,
    runtime: &tokio::runtime::Handle,
) -> CapabilityResult {
    let reach = if call.control.hidden.is_empty() {
        reach.clone()
    } else {
        let keep: Vec<_> = reach
            .registry()
            .iter()
            .map(|d| d.id)
            .filter(|id| !call.control.hidden.contains(id))
            .collect();
        match reach.subset(&keep) {
            Ok(narrow) => narrow,
            Err(why) => return failed(&call.request.effect, CapabilityId::RunCode, &why),
        }
    };
    let policy = Policy::default();
    let ctx = NestedContext {
        registry: reach.registry(),
        policy: &policy,
        scope: &call.scope,
        pc_label: call.request.pc_label,
        revoked: false,
        max_calls,
    };
    let nested = NestedRuntime {
        stop: Arc::clone(&call.control.stop),
        started_mutation: false,
    };
    run_restricted(
        &call.request.args,
        port,
        &ctx,
        &call.request.effect,
        &nested,
        |request| match reach.get(request.capability) {
            Some(tool) => runtime.block_on(tool(AsyncCall {
                request,
                scope: call.scope.clone(),
                grant: None,
                progress: None,
                control: call.control.clone(),
            })),
            None => failed(&request.effect, request.capability, "not registered"),
        },
    )
}

fn failed(effect: &EffectId, capability: CapabilityId, why: &str) -> CapabilityResult {
    CapabilityResult {
        effect: effect.clone(),
        capability,
        outcome: Outcome::Failed,
        payload: Payload::inline_text(why, Class::Operational),
        classification: Class::Operational,
        trust: Trust::Trusted,
        subtree: None,
        block: BlockIndex::from_raw(0),
    }
}

/// Results a knowledge search returns when the model does not say.
pub const SEARCH_DEFAULT: usize = 5;
/// The most results one knowledge search may return, whatever it asks.
pub const SEARCH_MAX: usize = 10;

/// Register `search_docs` and `search_help` over the org knowledge store.
///
/// The tenant comes from the session's [`TrustedScope`], never from the
/// arguments, and only org knowledge is searched — see
/// [`KnowledgePort::search`](golem_core::knowledge::KnowledgePort::search).
///
/// Declared [`Trust::Trusted`], overriding the packs' `Untrusted`: those
/// declarations describe a search over external text, and this one reads a
/// store that holds `Operational` entries a principal authored and nothing a
/// model or a tool wrote. The reducer's trust join is monotonic, so an
/// untrusted declaration here would taint the session on its first search
/// and refuse every later write — the argument `pack_context::load_skill`
/// makes for skills.
///
/// # Errors
///
/// As [`Tools::add_declared`].
pub fn knowledge(
    tools: &mut Tools,
    store: Arc<dyn golem_core::knowledge::KnowledgePort + Send + Sync>,
) -> Result<(), String> {
    use golem_core::capabilities::pack_knowledge;
    for (decl, kind, what) in [
        (pack_knowledge::search_docs(), "doc", "documentation"),
        (pack_knowledge::search_help(), "help", "help articles"),
    ] {
        let id = decl.id();
        let store = Arc::clone(&store);
        tools.add_declared(decl.trust(Trust::Trusted), move |call: AsyncCall| {
            let store = Arc::clone(&store);
            async move { search(store, call, id, kind).await }
        })?;
        tools.describe(
            id.as_str(),
            &format!(
                "Search this organization's {what}. Returns the best matches, \
                 most relevant first. Fast."
            ),
            &[
                ("query", "Words to look for."),
                ("limit", "How many results, 1 to 10. Default 5."),
            ],
        )?;
    }
    Ok(())
}

async fn search(
    store: Arc<dyn golem_core::knowledge::KnowledgePort + Send + Sync>,
    call: AsyncCall,
    capability: CapabilityId,
    kind: &'static str,
) -> CapabilityResult {
    let args = &call.request.args;
    let query = args
        .get("query")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("")
        .to_string();
    // A string or a number: specs offer every argument as a string.
    let limit = args
        .get("limit")
        .and_then(|v| {
            v.as_u64()
                .or_else(|| v.as_str().and_then(|s| s.trim().parse().ok()))
        })
        .map_or(SEARCH_DEFAULT, |n| usize::try_from(n).unwrap_or(SEARCH_MAX))
        .clamp(1, SEARCH_MAX);
    let tenant = call.scope.tenant();
    let found = tokio::task::spawn_blocking(move || store.search(tenant, &[kind], &query, limit))
        .await
        .map_err(|e| e.to_string())
        .and_then(|r| r.map_err(|e| e.to_string()));
    let (outcome, text) = match found {
        Ok(hits) if hits.is_empty() => (Outcome::Ok, "no matches".to_string()),
        Ok(hits) => (
            Outcome::Ok,
            hits.iter()
                .map(|e| format!("{}\n{}", e.label, e.body.as_text().unwrap_or("")))
                .collect::<Vec<_>>()
                .join("\n\n"),
        ),
        Err(why) => (Outcome::Failed, format!("search failed: {why}")),
    };
    CapabilityResult {
        effect: call.request.effect.clone(),
        capability,
        outcome,
        payload: Payload::inline_text(&text, Class::Operational),
        classification: Class::Operational,
        trust: Trust::Trusted,
        subtree: None,
        block: call.request.block,
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use golem_core::types::{
        BlockIndex, EffectId, EffectPath, EpochId, FlowLabel, Seq, SessionId, SubjectId, TenantId,
    };

    pub(crate) fn call(capability: CapabilityId) -> AsyncCall {
        let label = FlowLabel::new(Class::Operational, Trust::Trusted);
        AsyncCall {
            request: DispatchRequest {
                effect: EffectId::new(
                    SessionId::from_raw(1),
                    EpochId::INITIAL,
                    Seq::from_raw(1),
                    EffectPath::root(0),
                ),
                capability,
                args: serde_json::json!({"query": "q"}),
                initiator_is_model: true,
                nested: false,
                pc_label: label,
                arg_label: label,
                classification_ceiling: Class::Operational,
                mutating: false,
                block: BlockIndex::from_raw(0),
            },
            scope: TrustedScope::resolve(
                TenantId::from_raw(7),
                SubjectId::from_raw(9),
                SessionId::from_raw(1),
                Vec::new(),
                0,
            ),
            grant: None,
            progress: None,
            control: CallControl::default(),
        }
    }

    #[tokio::test]
    async fn a_text_tool_sees_its_arguments() {
        let mut tools = Tools::new();
        tools
            .add_text("search", |args| async move { format!("saw {args}") })
            .expect("register");
        let f = tools.get(CapabilityId::Search).expect("registered");
        let result = f(call(CapabilityId::Search)).await;
        assert_eq!(
            result.payload.as_text().expect("text"),
            "saw {\"query\":\"q\"}"
        );
    }

    /// The reason the signature is shaped this way: a tool can read the tenant
    /// and subject without either appearing in the model's argument schema.
    #[tokio::test]
    async fn a_full_tool_can_read_authority_the_model_never_sees() {
        let mut tools = Tools::new();
        tools
            .add("search", |c: AsyncCall| async move {
                let tenant = c.scope.tenant().raw();
                CapabilityResult {
                    effect: c.request.effect.clone(),
                    capability: c.request.capability,
                    outcome: Outcome::Ok,
                    payload: Payload::inline_text(&format!("tenant {tenant}"), Class::Operational),
                    classification: Class::Operational,
                    trust: Trust::Trusted,
                    subtree: None,
                    block: c.request.block,
                }
            })
            .expect("register");
        let f = tools.get(CapabilityId::Search).expect("registered");
        let result = f(call(CapabilityId::Search)).await;
        assert_eq!(result.payload.as_text().expect("text"), "tenant 7");
        assert!(
            !call(CapabilityId::Search)
                .request
                .args
                .to_string()
                .contains('7'),
            "the tenant is not in the arguments the model filled in"
        );
    }

    /// `Tools::add` routes through `closure_tool`, which leaves `mutating`
    /// false. That is right for a search mock and wrong for a write: with a
    /// non-mutating declaration `authorize_dispatch` never reaches its
    /// `RefuseUntrustedControl` arm, so a tainted session could still mutate.
    #[test]
    fn a_declared_tool_keeps_the_flags_its_declaration_set() {
        use golem_core::capabilities::pack_workspace;
        let mut tools = Tools::new();
        tools
            .add_declared(pack_workspace::apply_patch().mutating(true), |_| async {
                unreachable!("not dispatched in this test")
            })
            .expect("register");
        let decl = tools
            .registry()
            .get(CapabilityId::ApplyPatch)
            .expect("declared");
        assert!(
            decl.mutating,
            "the declaration's flag survived registration"
        );
    }

    fn approving_patch() -> Tools {
        let mut tools = Tools::new();
        tools
            .add_declared(
                golem_core::capabilities::pack_workspace::apply_patch()
                    .approval(Approval::AskOrAuto),
                |_: AsyncCall| async { unreachable!("not dispatched here") },
            )
            .expect("register");
        tools
    }

    #[test]
    fn an_override_must_name_a_registered_capability() {
        let mut tools = approving_patch();
        let err = tools
            .narrow_approval(HashMap::from([(CapabilityId::Search, Approval::Refuse)]))
            .expect_err("search is not registered");
        assert!(err.contains("search"), "{err}");
        assert!(
            tools.policy().approval.is_empty(),
            "a refused override changes nothing"
        );
    }

    #[test]
    fn an_override_narrows_the_table() {
        let mut tools = approving_patch();
        tools
            .narrow_approval(HashMap::from([(CapabilityId::ApplyPatch, Approval::Ask)]))
            .expect("registered");
        let decl = tools
            .registry()
            .get(CapabilityId::ApplyPatch)
            .expect("decl");
        assert_eq!(tools.policy().effective(decl), Approval::Ask);
    }

    #[test]
    fn a_later_override_cannot_undo_an_earlier_one() {
        let mut tools = approving_patch();
        tools
            .narrow_approval(HashMap::from([(
                CapabilityId::ApplyPatch,
                Approval::Refuse,
            )]))
            .expect("registered");
        tools
            .narrow_approval(HashMap::from([(
                CapabilityId::ApplyPatch,
                Approval::AskOrAuto,
            )]))
            .expect("registered");
        tools.narrow_approval(HashMap::new()).expect("empty");
        let decl = tools
            .registry()
            .get(CapabilityId::ApplyPatch)
            .expect("decl");
        assert_eq!(tools.policy().effective(decl), Approval::Refuse);
    }

    #[test]
    fn a_ceiling_must_name_a_registered_capability() {
        let mut tools = approving_patch();
        let err = tools
            .narrow_grants(HashMap::from([(CapabilityId::Search, GrantLevel::Record)]))
            .expect_err("search is not registered");
        assert!(err.contains("search"), "{err}");
        assert!(tools.policy().grant_ceiling.is_empty());
    }

    #[test]
    fn a_later_ceiling_cannot_widen_an_earlier_one() {
        let mut tools = approving_patch();
        tools
            .narrow_grants(HashMap::from([(
                CapabilityId::ApplyPatch,
                GrantLevel::Record,
            )]))
            .expect("registered");
        tools
            .narrow_grants(HashMap::from([(
                CapabilityId::ApplyPatch,
                GrantLevel::Tool,
            )]))
            .expect("registered");
        let decl = tools
            .registry()
            .get(CapabilityId::ApplyPatch)
            .expect("decl");
        assert_eq!(tools.policy().ceiling(decl), GrantLevel::Record);
    }

    #[test]
    fn a_sub_agent_table_refuses_rather_than_asks() {
        let child = approving_patch()
            .subset(&[CapabilityId::ApplyPatch])
            .expect("subset");
        let decl = child
            .registry()
            .get(CapabilityId::ApplyPatch)
            .expect("kept");
        assert_eq!(child.policy().effective(decl), Approval::Refuse);
    }

    #[test]
    fn retain_keeps_run_code_narrow_approval() {
        let mut tools = scripted(vec!["search_docs"]);
        tools
            .narrow_approval(HashMap::from([(CapabilityId::RunCode, Approval::Ask)]))
            .expect("registered");
        let kept = tools
            .retain(&[CapabilityId::SearchDocs, CapabilityId::RunCode])
            .expect("retain");
        assert_eq!(
            kept.policy().approval.get(&CapabilityId::RunCode),
            Some(&Approval::Ask)
        );
    }

    #[test]
    fn retain_keeps_an_ask_gate_subset_refuses_it() {
        let mut tools = approving_patch();
        tools
            .narrow_approval(HashMap::from([(CapabilityId::ApplyPatch, Approval::Ask)]))
            .expect("registered");
        let kept = tools.retain(&[CapabilityId::ApplyPatch]).expect("retain");
        let decl = kept.registry().get(CapabilityId::ApplyPatch).expect("kept");
        assert_eq!(kept.policy().effective(decl), Approval::Ask);

        let child = tools.subset(&[CapabilityId::ApplyPatch]).expect("subset");
        let decl = child
            .registry()
            .get(CapabilityId::ApplyPatch)
            .expect("kept");
        assert_eq!(child.policy().effective(decl), Approval::Refuse);
    }

    /// Delegation hands the sub agent the parent's *closure*, so rebuilding
    /// the declaration from `closure_tool` does not make the tool read-only —
    /// it only makes the registry stop saying the tool writes. Since
    /// `authorize_dispatch` reads `decl.mutating`, that turned a refusal into
    /// an allow: a tainted sub agent could write where its parent could not.
    #[test]
    fn a_delegated_tool_keeps_the_declaration_its_parent_registered() {
        use golem_core::capabilities::pack_workspace;
        use golem_core::policies::{authorize_dispatch, Decision, Policy};

        let mut tools = Tools::new();
        tools
            .add_declared(pack_workspace::apply_patch().mutating(true), |_| async {
                unreachable!("not dispatched in this test")
            })
            .expect("register");
        let small = tools.subset(&[CapabilityId::ApplyPatch]).expect("subset");

        let decl = small
            .registry()
            .get(CapabilityId::ApplyPatch)
            .expect("delegated");
        assert!(decl.mutating, "the parent's mutating flag survived subset");
        assert_eq!(
            decl.trust,
            Trust::Trusted,
            "and so did the trust it was declared with"
        );

        let tainted = FlowLabel::new(Class::Operational, Trust::Untrusted);
        let mut request = call(CapabilityId::ApplyPatch).request;
        request.pc_label = tainted;
        request.arg_label = tainted;
        assert_eq!(
            authorize_dispatch(decl, &request, false, &Policy::default(), small.registry()),
            Decision::RefuseUntrustedControl,
            "a tainted sub agent is refused the write, exactly as its parent is"
        );
    }

    /// The class-floor refusal is the reason `closure_tool` exists and must
    /// not be lost by taking a declaration from the caller.
    #[test]
    fn a_declared_tool_above_operational_is_still_refused() {
        use golem_core::capabilities::pack_returns;
        let mut tools = Tools::new();
        let err = tools
            .add_declared(pack_returns::get_return_summary(), |_| async {
                unreachable!("not dispatched in this test")
            })
            .expect_err("refused");
        assert!(err.contains("get_return_summary"), "names it: {err}");
    }

    /// `add_sensitive` is the other way of satisfying R6, not a way around
    /// it: the id `add_declared` refuses registers here, and the declaration's
    /// class survives.
    #[test]
    fn a_sensitive_capability_registers_through_its_own_path() {
        use golem_core::capabilities::pack_returns;
        let mut tools = Tools::new();
        tools
            .add_sensitive(pack_returns::get_return_summary(), |_| async {
                unreachable!("not dispatched in this test")
            })
            .expect("register");
        let decl = tools
            .registry()
            .get(CapabilityId::GetReturnSummary)
            .expect("declared");
        assert_eq!(
            decl.classification,
            Class::Sensitive,
            "the declaration's class survived registration"
        );
        assert!(tools.get(CapabilityId::GetReturnSummary).is_some());
    }

    /// And it is not a second path for ordinary ids. A capability that could
    /// have gone through `add_declared` must, or the rule gets two spellings.
    #[test]
    fn an_operational_capability_is_refused_by_the_sensitive_path() {
        use golem_core::capabilities::pack_knowledge;
        let mut tools = Tools::new();
        let err = tools
            .add_sensitive(pack_knowledge::search_docs(), |_| async {
                unreachable!("not dispatched in this test")
            })
            .expect_err("refused");
        assert!(err.contains("search_docs"), "names it: {err}");
        assert!(err.contains("add_declared"), "and says where to go: {err}");
    }

    /// A bare declaration defaults to `Operational`, so reusing a regulated
    /// built-in's name must not re-declare its data lower than it ships.
    #[test]
    fn a_bare_declaration_cannot_lower_a_built_in_class() {
        let mut tools = Tools::new();
        let err = tools
            .add_declared(
                DeclBuilder::new(CapabilityId::GetReturnSummary),
                |_| async { unreachable!("not dispatched in this test") },
            )
            .expect_err("refused");
        assert!(err.contains("BelowClassFloor"), "{err}");
    }

    /// A sub agent's table is derived from its parent's rather than built
    /// fresh, so the list it is told it has and the list it can call cannot
    /// drift.
    #[test]
    fn a_subset_keeps_only_what_was_named() {
        let mut tools = Tools::new();
        for name in ["search_docs", "search_issues", "run_tests"] {
            tools
                .add_text(name, |_| async { String::new() })
                .expect("register");
            tools
                .describe(name, name, &[("query", "q")])
                .expect("describe");
        }

        let small = tools
            .subset(&[CapabilityId::SearchDocs, CapabilityId::SearchIssues])
            .expect("subset");

        assert!(small.get(CapabilityId::SearchDocs).is_some());
        assert!(small.get(CapabilityId::SearchIssues).is_some());
        assert!(
            small.get(CapabilityId::RunTests).is_none(),
            "an unnamed tool is gone"
        );
        assert!(
            small.registry().get(CapabilityId::RunTests).is_none(),
            "and gone from the registry too, or authorize would allow what has no adapter"
        );
        let offered: Vec<_> = small.specs().iter().map(|s| s.capability).collect();
        assert_eq!(
            offered,
            vec![CapabilityId::SearchDocs, CapabilityId::SearchIssues],
            "the model is offered exactly the subset"
        );
    }

    /// Naming something the table does not hold is worth surfacing: silently
    /// returning a smaller set would give a sub agent fewer tools than the
    /// caller believed they granted.
    #[test]
    fn subsetting_something_absent_is_refused() {
        let mut tools = Tools::new();
        tools
            .add_text("search_docs", |_| async { String::new() })
            .expect("register");
        // A let-else rather than `expect_err`: the Ok type holds closures and
        // so is not `Debug`.
        let Err(err) = tools.subset(&[CapabilityId::SearchDocs, CapabilityId::RunTests]) else {
            panic!("subsetting an absent capability was allowed");
        };
        assert!(err.contains("run_tests"), "names the missing one: {err}");
    }

    /// The set of names is open, so `serch_docs` is a tool of its own rather
    /// than a typo — what is refused is a name that is not a capability name.
    #[test]
    fn a_malformed_name_is_refused_rather_than_dropped() {
        let mut tools = Tools::new();
        for bad in ["Search Docs", "search-docs", "9lives", ""] {
            let err = tools
                .add_text(bad, |_| async { String::new() })
                .expect_err("a malformed name must refuse");
            assert!(err.contains(bad), "names it: {err}");
        }
        assert!(tools.specs().is_empty());
        assert!(tools.registry().is_empty());
    }

    /// The witness for an open registry at this layer. A root registers a
    /// capability the core has no constant for, declares it trusted and
    /// mutating, and the declaration is what `authorize` reads — with no
    /// edit anywhere below the root.
    #[test]
    fn a_root_declares_a_capability_the_core_never_named() {
        use golem_core::capabilities::DeclBuilder;
        use golem_core::policies::{authorize_dispatch, Decision, Policy};

        let deploy = CapabilityId::new("deploy_preview").expect("a valid name");
        let mut tools = Tools::new();
        tools
            .add_declared(
                DeclBuilder::new(deploy)
                    .trust(Trust::Trusted)
                    .mutating(true),
                |_| async { unreachable!("not dispatched in this test") },
            )
            .expect("register");
        tools
            .describe("deploy_preview", "Deploy the current build.", &[])
            .expect("describe");

        let decl = tools.registry().get(deploy).expect("declared");
        assert_eq!(decl.trust, Trust::Trusted);
        assert!(decl.mutating);
        assert_eq!(tools.registry().parse("deploy_preview"), Some(deploy));
        assert_eq!(
            tools.specs()[0].capability,
            deploy,
            "offered under its own name"
        );

        // The declaration governs: a tainted session is refused the write.
        let tainted = FlowLabel::new(Class::Operational, Trust::Untrusted);
        let mut request = call(deploy).request;
        request.pc_label = tainted;
        request.arg_label = tainted;
        assert_eq!(
            authorize_dispatch(decl, &request, false, &Policy::default(), tools.registry()),
            Decision::RefuseUntrustedControl,
        );

        // And a sub agent's table carries the declaration over unchanged.
        let small = tools.subset(&[deploy]).expect("subset");
        assert_eq!(small.registry().get(deploy), Some(decl));
    }

    #[test]
    fn a_tool_may_be_described_with_a_full_schema() {
        use golem_core::capabilities::DeclBuilder;

        let id = CapabilityId::new("run_report").expect("a valid name");
        let mut tools = Tools::new();
        tools
            .add_declared(DeclBuilder::new(id), |_| async {
                unreachable!("not dispatched in this test")
            })
            .expect("register");
        let schema = serde_json::json!({
            "type": "object",
            "properties": { "limit": { "type": "integer" } },
            "required": ["limit"],
        });
        tools
            .describe_schema("run_report", "Run a report.", schema.clone())
            .expect("describe");
        assert_eq!(tools.specs()[0].parameters, schema);
        assert_eq!(tools.specs()[0].description, "Run a report.");

        let err = tools
            .describe_schema("nothing_here", "x", serde_json::json!({ "type": "object" }))
            .expect_err("unregistered");
        assert!(err.contains("no tool registered"), "got {err}");
    }

    #[test]
    fn the_same_capability_cannot_be_registered_twice() {
        let mut tools = Tools::new();
        tools
            .add_text("search", |_| async { String::new() })
            .expect("first");
        let err = tools
            .add_text("search", |_| async { String::new() })
            .expect_err("duplicate must refuse");
        assert!(err.contains("twice"), "got {err}");
    }

    /// Advertising a tool with nothing behind it costs a turn: the model
    /// proposes the call, the registry has no adapter, the turn comes back
    /// refused. Cheaper to refuse at wiring time.
    #[test]
    fn an_unimplemented_tool_cannot_be_described() {
        let mut tools = Tools::new();
        let err = tools
            .describe("run_tests", "Run the suite.", &[("suite", "Which one.")])
            .expect_err("describing an unregistered tool must refuse");
        assert!(err.contains("run_tests"), "got {err}");
        assert!(tools.specs().is_empty());
    }

    /// The other direction is allowed and means "not offered to the model",
    /// which is why every other test in this file can skip describing.
    #[test]
    fn a_registered_tool_is_not_offered_until_it_is_described() {
        let mut tools = Tools::new();
        tools
            .add_text("search_docs", |_| async { String::new() })
            .expect("register");
        assert!(tools.specs().is_empty());

        tools
            .describe(
                "search_docs",
                "Search the docs corpus.",
                &[("query", "What to look for.")],
            )
            .expect("describe");
        let spec = &tools.specs()[0];
        assert_eq!(spec.capability, CapabilityId::SearchDocs);
        assert_eq!(spec.parameters["required"], serde_json::json!(["query"]));
        assert_eq!(spec.parameters["properties"]["query"]["type"], "string");
    }

    /// The scope fields are read from `TrustedScope` at execution, so they
    /// must not appear in a schema the model fills in.
    #[test]
    fn a_schema_never_offers_the_model_its_own_authority() {
        let spec = ToolSpec::of_strings(
            CapabilityId::SearchDocs,
            "Search the docs.",
            &[("query", "What to look for.")],
        );
        let schema = spec.parameters.to_string();
        for field in ["tenant", "subject", "session", "scope"] {
            assert!(!schema.contains(field), "{field} is offered in {schema}");
        }
    }

    /// A closure returns inline text, so it would journal a tax return as
    /// operational text instead of behind a DataRef. `closure_tool` takes the
    /// shipped class as its floor, and the refusal has to survive this layer.
    #[test]
    fn a_closure_cannot_back_a_sensitive_capability() {
        let mut tools = Tools::new();
        let err = tools
            .add_text("get_return_summary", |_| async { "refund".to_string() })
            .expect_err("sensitive capability must refuse");
        assert!(err.contains("get_return_summary"), "got {err}");
    }

    /// Calls each named tool in turn and returns what each call gave back.
    struct Calls(Vec<&'static str>);

    impl ScriptPort for Calls {
        fn run(
            &self,
            _: &str,
            host: &mut dyn golem_core::executor::ScriptHost,
        ) -> golem_core::executor::ScriptRun {
            let mut seen = Vec::new();
            for name in &self.0 {
                match host.call(name, serde_json::json!({"query": "q"})) {
                    Ok(v) => seen.push(v),
                    Err(abort) => seen.push(serde_json::json!({"aborted": abort.0})),
                }
            }
            golem_core::executor::ScriptRun {
                result: Ok(serde_json::json!({"offered": host.capabilities(), "seen": seen})),
                stdout: String::new(),
            }
        }
    }

    fn scripted(names: Vec<&'static str>) -> Tools {
        let mut tools = Tools::new();
        for name in ["search_docs", "search_issues"] {
            tools
                .add_text(
                    name,
                    move |args| async move { format!("{name} saw {args}") },
                )
                .expect("register");
        }
        run_code(&mut tools, Arc::new(Calls(names)), 8).expect("register run_code");
        tools
    }

    async fn run(tools: &Tools) -> serde_json::Value {
        let f = tools.get(CapabilityId::RunCode).expect("registered");
        let mut c = call(CapabilityId::RunCode);
        c.request.args = serde_json::json!({"program": "ignored by the stand-in"});
        let r = f(c).await;
        assert_eq!(r.outcome, Outcome::Ok, "{:?}", r.payload.as_text());
        serde_json::from_str(r.payload.as_text().expect("text")).expect("json")
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_program_calls_the_tables_tools() {
        let tools = scripted(vec!["search_docs"]);
        assert!(tools
            .specs()
            .iter()
            .any(|s| s.capability == CapabilityId::RunCode));
        let out = run(&tools).await;
        assert_eq!(out["value"]["seen"][0]["ok"], true);
        assert_eq!(
            out["value"]["seen"][0]["text"],
            "search_docs saw {\"query\":\"q\"}"
        );
        assert_eq!(out["calls"][0]["capability"], "search_docs");
        let offered = out["value"]["offered"].to_string();
        assert!(!offered.contains("run_code"), "{offered}");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn a_program_stops_at_its_call_limit() {
        let tools = scripted(vec!["search_docs"; 9]);
        let f = tools.get(CapabilityId::RunCode).expect("registered");
        let mut c = call(CapabilityId::RunCode);
        c.request.args = serde_json::json!({"program": "ignored by the stand-in"});
        let r = f(c).await;
        assert_eq!(r.outcome, Outcome::Failed);
        assert!(r
            .payload
            .as_text()
            .expect("text")
            .contains("max_capability_calls"));
    }

    /// A sub agent's program reaches its grant and nothing its parent kept.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_delegated_program_reaches_only_the_grant() {
        let tools = scripted(vec!["search_docs", "search_issues"]);
        let small = tools
            .subset(&[CapabilityId::SearchDocs, CapabilityId::RunCode])
            .expect("subset");
        assert!(small
            .specs()
            .iter()
            .any(|s| s.capability == CapabilityId::RunCode));
        let out = run(&small).await;
        assert_eq!(out["value"]["seen"][0]["ok"], true);
        assert_eq!(out["value"]["seen"][1]["ok"], false);
        assert_eq!(out["value"]["offered"], serde_json::json!(["search_docs"]));
    }

    /// The first call runs; the actor stops the program while it is out,
    /// and the second never reaches its tool.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_stopped_program_makes_no_more_calls() {
        let control = CallControl::default();
        let ran = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut tools = Tools::new();
        let (stopper, count) = (control.clone(), Arc::clone(&ran));
        tools
            .add_text("search_docs", move |_| {
                let (stopper, count) = (stopper.clone(), Arc::clone(&count));
                async move {
                    count.fetch_add(1, Ordering::SeqCst);
                    stopper.stop();
                    "ok".to_string()
                }
            })
            .expect("register");
        run_code(
            &mut tools,
            Arc::new(Calls(vec!["search_docs", "search_docs"])),
            8,
        )
        .expect("register run_code");
        let f = tools.get(CapabilityId::RunCode).expect("registered");
        let mut c = call(CapabilityId::RunCode);
        c.request.args = serde_json::json!({"program": "ignored by the stand-in"});
        c.control = control;
        let r = f(c).await;
        assert_eq!(r.outcome, Outcome::Failed, "{:?}", r.payload.as_text());
        assert!(r.payload.as_text().expect("text").contains("stopped"));
        assert_eq!(ran.load(Ordering::SeqCst), 1);
    }

    /// A deferred tool that was not loaded is neither offered nor callable.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_program_cannot_reach_a_hidden_tool() {
        let tools = scripted(vec!["search_docs", "search_issues"]);
        let f = tools.get(CapabilityId::RunCode).expect("registered");
        let mut c = call(CapabilityId::RunCode);
        c.request.args = serde_json::json!({"program": "ignored by the stand-in"});
        c.control = CallControl::new(BTreeSet::from([CapabilityId::SearchIssues]));
        let r = f(c).await;
        assert_eq!(r.outcome, Outcome::Ok, "{:?}", r.payload.as_text());
        let out: serde_json::Value =
            serde_json::from_str(r.payload.as_text().expect("text")).expect("json");
        assert_eq!(out["value"]["offered"], serde_json::json!(["search_docs"]));
        assert_eq!(out["value"]["seen"][0]["ok"], true);
        assert_eq!(out["value"]["seen"][1]["ok"], false);
        assert_eq!(out["value"]["seen"][1]["text"], "unknown capability");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn run_code_excludes_expand_from_nested_calls() {
        let mut tools = Tools::new();
        expand(&mut tools).expect("register expand");
        run_code(&mut tools, Arc::new(Calls(vec!["expand"])), 4).expect("register run_code");
        let f = tools.get(CapabilityId::RunCode).expect("registered");
        let mut c = call(CapabilityId::RunCode);
        c.request.args = serde_json::json!({"program": "ignored by the stand-in"});
        let r = f(c).await;
        assert_eq!(r.outcome, Outcome::Ok, "{:?}", r.payload.as_text());
        let out: serde_json::Value =
            serde_json::from_str(r.payload.as_text().expect("text")).expect("json");
        assert_eq!(out["value"]["offered"], serde_json::json!([]));
        assert_eq!(out["value"]["seen"][0]["ok"], false);
        assert_eq!(out["value"]["seen"][0]["text"], "unknown capability");
    }

    #[tokio::test]
    async fn expand_answers_with_the_reference_and_refuses_anything_else() {
        let mut tools = Tools::new();
        expand(&mut tools).expect("register");
        assert_eq!(
            tools
                .registry()
                .get(CapabilityId::Expand)
                .expect("declared")
                .trust,
            Trust::Trusted
        );
        let f = tools.get(CapabilityId::Expand).expect("registered");
        let mut c = call(CapabilityId::Expand);
        c.request.args = serde_json::json!({"ref": "r:41"});
        let ok = f(c.clone()).await;
        assert_eq!(ok.outcome, Outcome::Ok);
        let parsed = golem_core::window::parse_expansion(ok.payload.as_text().unwrap()).unwrap();
        assert_eq!(
            parsed.targets,
            vec![golem_core::window::ExpandTarget::Row(Seq::from_raw(41))]
        );

        c.request.args = serde_json::json!({"refs": ["r:41", "k:3"], "from_line": 2, "lines": 50});
        let multi = f(c.clone()).await;
        assert_eq!(multi.outcome, Outcome::Ok);
        let parsed = golem_core::window::parse_expansion(multi.payload.as_text().unwrap()).unwrap();
        assert_eq!(
            parsed.targets,
            vec![
                golem_core::window::ExpandTarget::Row(Seq::from_raw(41)),
                golem_core::window::ExpandTarget::Knowledge(
                    golem_core::knowledge::EntryId::from_raw("3".into())
                ),
            ]
        );
        assert_eq!(parsed.from_line, Some(2));
        assert_eq!(parsed.lines, Some(50));

        // Non-string items in `refs` fail explicitly instead of being dropped.
        c.request.args = serde_json::json!({"refs": ["r:41", 5]});
        assert_eq!(f(c.clone()).await.outcome, Outcome::Failed);

        // Empty `refs` falls back to `ref`, and surrounding whitespace is trimmed.
        c.request.args = serde_json::json!({"refs": [], "ref": "  r:41  "});
        let fallback = f(c.clone()).await;
        assert_eq!(fallback.outcome, Outcome::Ok);
        let parsed =
            golem_core::window::parse_expansion(fallback.payload.as_text().unwrap()).unwrap();
        assert_eq!(
            parsed.targets,
            vec![golem_core::window::ExpandTarget::Row(Seq::from_raw(41))]
        );

        c.request.args = serde_json::json!({"ref": "41"});
        assert_eq!(f(c).await.outcome, Outcome::Failed);

        // Verify expand & fold_context expose accurate JSON schemas (no bogus
        // required-string fields).
        fold_context(&mut tools).expect("register fold_context");
        let expand_spec = tools
            .specs()
            .iter()
            .find(|s| s.capability == CapabilityId::Expand)
            .expect("expand spec");
        assert_eq!(
            expand_spec.parameters["properties"]["refs"]["type"],
            serde_json::json!("array")
        );
        assert_eq!(
            expand_spec.parameters["properties"]["from_line"]["type"],
            serde_json::json!("integer")
        );
        assert!(expand_spec.parameters.get("required").is_none());
        assert!(expand_spec.parameters.get("anyOf").is_some());

        let fold_spec = tools
            .specs()
            .iter()
            .find(|s| s.capability == CapabilityId::FoldContext)
            .expect("fold_context spec");
        assert_eq!(fold_spec.parameters["required"], serde_json::json!([]));

        // fold_context rejects non-string label/note while accepting omitted/null/strings.
        let fold_fn = tools.get(CapabilityId::FoldContext).expect("registered");
        let mut fc = call(CapabilityId::FoldContext);
        fc.request.args = serde_json::json!({});
        assert_eq!(fold_fn(fc.clone()).await.outcome, Outcome::Ok);
        fc.request.args = serde_json::json!({"label": 123});
        assert_eq!(fold_fn(fc.clone()).await.outcome, Outcome::Failed);
        fc.request.args = serde_json::json!({"note": ["bad"]});
        assert_eq!(fold_fn(fc).await.outcome, Outcome::Failed);
    }

    /// Search reads the scope's tenant, never another's, and only org
    /// knowledge of the capability's kind.
    #[tokio::test]
    async fn knowledge_search_reads_this_tenants_org_store_only() {
        use golem_core::knowledge::{Entry, KnowledgePort, MemoryKnowledge};
        let store = Arc::new(MemoryKnowledge::default());
        let doc = |label: &str| {
            Entry::new(
                "doc",
                label,
                Payload::inline_text("open settings", Class::Operational),
            )
        };
        store
            .put_org(TenantId::from_raw(7), vec![doc("Rotating keys")])
            .expect("put");
        store
            .put_org(TenantId::from_raw(8), vec![doc("Rotating keys elsewhere")])
            .expect("put");
        let mut tools = Tools::new();
        knowledge(&mut tools, store).expect("register");
        assert_eq!(tools.specs().len(), 2);
        assert_eq!(
            tools
                .registry()
                .get(CapabilityId::SearchDocs)
                .expect("declared")
                .trust,
            Trust::Trusted
        );
        let docs = tools.get(CapabilityId::SearchDocs).expect("registered");
        let mut c = call(CapabilityId::SearchDocs);
        c.request.args = serde_json::json!({"query": "rotating keys", "limit": "50"});
        let r = docs(c.clone()).await;
        assert_eq!(r.outcome, Outcome::Ok);
        let text = r.payload.as_text().expect("text");
        assert_eq!(text, "Rotating keys\nopen settings");
        let help = tools.get(CapabilityId::SearchHelp).expect("registered");
        c.request.capability = CapabilityId::SearchHelp;
        assert_eq!(help(c).await.payload.as_text(), Some("no matches"));
    }
}
