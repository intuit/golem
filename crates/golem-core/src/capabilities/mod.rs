//! The capability registry and link-time packs.
//!
//! A capability is an effect on the world outside the session, chosen by a
//! decision. This module holds the registry of what exists **in one binary**:
//! each registered [`CapabilityDecl`] carries the flags the harness enforces
//! at dispatch, derive, composition, and (when wired) scope bind, and the
//! [`Behavior`](crate::types::Behavior) the reducer reads to know what a
//! result of it means. Config selects among registered capabilities by name;
//! it never mounts code.
//!
//! The registry is closed *per binary* and open *to the composition root*.
//! Nothing the model names resolves except through [`Registry::parse`], so a
//! session can call exactly what its root registered. But the root may
//! register anything: the built-in packs below are one caller of the same
//! [`DeclBuilder`] a root uses for a capability this crate never heard of,
//! and no code in this crate switches on a built-in's name.
//!
//! Authorization rules live in [`crate::policies`]; [`Registry::authorize`] looks
//! up the declaration and delegates to [`authorize_dispatch`]. Execution lives
//! in `golem-executor` — [`execute_memory`] here is an in-process test double,
//! not a production adapter.
//!
//! # Registering capabilities
//!
//! ```
//! use golem_core::capabilities::{Registry, pack_knowledge, execute_memory, CapError};
//! use golem_core::types::*;
//!
//! let mut registry = Registry::new();
//! registry.register(pack_knowledge::search_docs())?;
//!
//! let decl = registry.get(CapabilityId::SearchDocs).unwrap();
//! assert_eq!(decl.trust, Trust::Untrusted);
//!
//! // Stands in for a real capability port in tests and T0 agents.
//! let result = execute_memory(
//!     CapabilityId::SearchDocs,
//!     &serde_json::json!({"q": "deductions"}),
//! );
//! assert_eq!(result.outcome, Outcome::Ok);
//! # Ok::<(), CapError>(())
//! ```
//!
//! # Declaration fields
//!
//! Each [`CapabilityDecl`] records six enforcement flags (plus `id`).
//!
//! | Field | Enforced at | Meaning |
//! |---|---|---|
//! | `initiator` | Dispatch — [`authorize_dispatch`] | Who may call: model tool, principal invoke, or either. `Principal` capabilities are unreachable from tool calls. |
//! | `mutating` | Scope bind and per-session serialization | Writes that must pass [`ScopeBinding`](crate::types::ScopeBinding) and queue behind other mutations. |
//! | `backgroundable` | Foreground set (`golem-runtime`) | Slow tools may leave the interactive foreground. Stored here; **not read by this crate**. |
//! | `trust` | `golem-derive` wrapping | `Untrusted` results get nonced delimiters in the prompt. |
//! | `classification` | Dispatch and data governance | Highest class the capability may return. |
//! | `composable` | Nested dispatch inside `run_code` | Whether a composed program may call this capability. Incompatible with `initiator: Principal`. |
//!
//! A seventh, `behavior`, is what the reducer and the policies read instead of
//! the name: `AsksUser` parks the turn on an `Ok` result, `Delegates` makes a
//! backgrounded call a sub agent, `Composes` has nested calls inspected.
//!
//! Registration rejects `composable ∧ Principal` and forces anything that
//! `AsksUser` non-composable.
//!
//! # Declaring your own
//!
//! ```
//! use golem_core::capabilities::{DeclBuilder, Registry};
//! use golem_core::types::*;
//!
//! let web_search = CapabilityId::new("web_search")?;
//! let mut registry = Registry::builtin();
//! registry.register(
//!     DeclBuilder::new(web_search)
//!         .trust(Trust::Untrusted)
//!         .backgroundable(true),
//! )?;
//! assert_eq!(registry.parse("web_search"), Some(web_search));
//! assert_eq!(registry.parse("rm_rf"), None, "unregistered names do not resolve");
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! # Packs
//!
//! Packs are feature-gated groupings composed at link time, so what a build
//! ships is enumerable from [`Registry::builtin`]:
//!
//! - [`pack_workspace`] — read/search/change code, preview, principal-only promote.
//!   [`Workspace`] / [`CodePlugin`] are the code-plugin pack over a sandboxed tree.
//!   [`WorkspaceBoard`] is parent-orchestrated work groups + a knowledge-graph slice.
//! - [`pack_knowledge`] — retrieval; outputs are [`Trust::Untrusted`].
//! - [`pack_returns`] — tax domain; sensitive reads and principal-only filing.
//! - [`pack_issues`] — issue tracker triage.
//! - [`pack_delegation`] — spawn a child session as a capability.
//! - [`pack_context`] — load one authored skill's body into the turn.
//!   Outputs are [`Trust::Trusted`]; see [`skills`] for why that is not lax.
//!
//! Standalone builders: [`ask_user`], [`run_code`], [`closure_tool`].
//!
//! # Status
//!
//! - [`execute_memory`] always returns [`Class::Operational`] regardless of
//!   the registered declaration — it is a stub, not a classifier. Reach it
//!   through [`MemoryPort`] and [`dispatch`], which restamp from the
//!   declaration, rather than calling it directly.
//! - [`dispatch`] labels the *result*, which is what governance and retention
//!   read. It does not by itself make [`Decision::RefuseClass`] fire on a real
//!   exfiltration: the reducer still builds `arg_label` at
//!   [`Class::Operational`], so the class of the values being passed is not
//!   yet tracked. That needs per-value provenance.
//! - `backgroundable` is declared and stored; foreground enforcement is not in
//!   this crate.
//!

use std::collections::BTreeMap;

use crate::policies::{authorize_dispatch, gate_dispatch, Decision, Gate, Policy};
use crate::types::*;
use thiserror::Error;

pub mod artifact;
pub mod conformance;
pub mod skills;
pub mod tool_search;

mod work_group;
mod workspace;
pub use work_group::{
    GroupEdge, GroupGraph, GroupNode, WorkGroup, WorkGroupError, WorkGroupId, WorkspaceBoard,
};
pub use workspace::{CodePlugin, Workspace, WorkspaceCall};

/// Whether a refused model write may be put to the principal.
pub use crate::types::Approval;
/// Stable capability identifiers and their declaration metadata.
pub use crate::types::CapabilityDecl;
/// Identifier for a registered capability; config selects by name, never defines new ids.
pub use crate::types::CapabilityId;
/// What a [`CapabilityPort`] answers with. Named here because it is the
/// return type of [`CapabilityPort::execute`], which an out-of-crate adapter
/// cannot write down otherwise.
pub use crate::types::CapabilityResult;
/// Data classification levels for capability results and ingress.
pub use crate::types::Class;
/// The authorized call a [`CapabilityPort`] is handed, inside a [`Call`].
pub use crate::types::DispatchRequest;
/// Which callers may initiate a registered capability.
pub use crate::types::Initiator;
/// Why [`Registry::register`] rejected a declaration.
pub use crate::types::RegistrationError;
/// Whether capability output is trusted in the prompt or must be wrapped.
pub use crate::types::Trust;
/// The authority a session holds, read by an adapter instead of trusting args.
pub use crate::types::TrustedScope;

/// Why registry or authorization operations failed.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum CapError {
    /// The declaration violates registration rules or duplicates an id.
    #[error("registration")]
    Registration(RegistrationError),
    /// No declaration exists for the requested [`CapabilityId`].
    #[error("unknown capability")]
    Unknown,
    /// [`authorize_dispatch`] refused the call. Carries the specific decision.
    #[error("refused")]
    Refused(Decision),
}

/// The capabilities one binary can call, with their declarations.
///
/// Built at a composition root by registering pack builders and any
/// declarations of the root's own. Lookup is by [`CapabilityId`] — a name
/// nothing registered does not exist for authorization, dispatch, or the
/// model's tool list, regardless of config. That is the containment property:
/// closed *per binary*, and enumerable from the binary that linked it.
///
/// The reducer holds a copy (see `State::with_registry`) and reads
/// [`CapabilityDecl::behavior`] and `mutating` from it, so the same
/// registry must be handed to the fold and to dispatch or the two will judge
/// one call by different declarations.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Registry {
    decls: BTreeMap<CapabilityId, CapabilityDecl>,
}

impl Registry {
    /// An empty registry. Production roots populate this with pack builders.
    pub fn new() -> Self {
        Self::default()
    }

    /// Every capability this crate ships a builder for, declared as its pack
    /// declares it.
    ///
    /// What a `State` assumes about behavior until a root hands it the
    /// registry it actually linked, and a convenient starting point for a
    /// root that wants the lot. It is not what any binary can call — only a
    /// registered *tool* is callable, and this registers no tools.
    pub fn builtin() -> Self {
        let mut r = Self::new();
        for decl in [
            ask_user(),
            run_code(),
            pack_workspace::read_files(),
            pack_workspace::search(),
            pack_workspace::apply_patch(),
            pack_workspace::preview(),
            pack_workspace::promote_build(),
            pack_workspace::run_tests(),
            pack_knowledge::search_docs(),
            pack_knowledge::search_help(),
            pack_returns::get_return_summary(),
            pack_returns::explain_line(),
            pack_returns::compare_years(),
            pack_returns::start_amendment(),
            pack_returns::file_amendment(),
            pack_returns::escalate_to_expert(),
            pack_issues::search_issues(),
            pack_issues::label_issue(),
            pack_issues::file_summary(),
            pack_delegation::delegate(),
            pack_context::load_skill(),
            pack_context::search_tools(),
            pack_context::expand(),
            pack_context::fold_context(),
            pack_context::propose_note(),
            pack_context::promote_note(),
            pack_context::new_task(),
        ] {
            // Every builder here is one this crate wrote and tests register;
            // a refusal would be a bug in the pack, not in the caller.
            let _ = r.register(decl);
        }
        r
    }

    /// Register one capability. Rejects duplicates and invalid flag combinations.
    ///
    /// A capability that asks the user is forced non-composable. See
    /// [`CapabilityDecl::validate_registration`].
    pub fn register(&mut self, mut decl: DeclBuilder) -> Result<(), CapError> {
        if decl.behavior == Behavior::AsksUser {
            decl.composable = false;
        }
        let built = decl.finish().map_err(CapError::Registration)?;
        built
            .validate_registration()
            .map_err(CapError::Registration)?;
        if self.decls.contains_key(&built.id) {
            return Err(CapError::Registration(RegistrationError::Duplicate(
                built.id,
            )));
        }
        self.decls.insert(built.id, built);
        Ok(())
    }

    /// Look up a registered declaration, if any.
    pub fn get(&self, id: CapabilityId) -> Option<&CapabilityDecl> {
        self.decls.get(&id)
    }

    /// The registered id for `name`, if a capability was registered under it.
    ///
    /// The only way a string from outside — a model's tool call, a config
    /// line, a program's identifier — becomes an id. A well-formed name that
    /// nothing registered is refused the same as a malformed one, so the set
    /// of callable capabilities is exactly the set of registered ones.
    pub fn parse(&self, name: &str) -> Option<CapabilityId> {
        let id = CapabilityId::new(name).ok()?;
        self.decls.contains_key(&id).then_some(id)
    }

    /// Every registered declaration, by name.
    pub fn iter(&self) -> impl Iterator<Item = &CapabilityDecl> {
        self.decls.values()
    }

    /// How many capabilities are registered.
    pub fn len(&self) -> usize {
        self.decls.len()
    }

    /// Whether nothing is registered.
    pub fn is_empty(&self) -> bool {
        self.decls.is_empty()
    }

    /// Whether `decl` meets the untrusted-control rule.
    ///
    /// True for mutating or egress capabilities, except a non-egress write
    /// whose `read_back` names a registered capability that is non-mutating,
    /// not egress, and declared `Trust::Untrusted`. Fails closed when the
    /// named capability is absent or does not meet those conditions.
    #[must_use]
    pub fn meets_untrusted_control(&self, decl: &CapabilityDecl) -> bool {
        if decl.egress {
            return true;
        }
        if !decl.mutating {
            return false;
        }
        !decl.read_back.is_some_and(|id| {
            self.get(id)
                .is_some_and(|r| !r.mutating && !r.egress && r.trust == Trust::Untrusted)
        })
    }

    /// Authorize a dispatch against the registered declaration and session policy.
    ///
    /// Returns the declaration on success so the executor can read `mutating`,
    /// `trust`, and related flags. On refusal, returns [`CapError::Refused`]
    /// with the [`Decision`] — never executes the capability.
    pub fn authorize(
        &self,
        request: &DispatchRequest,
        revoked: bool,
        policy: &Policy,
    ) -> Result<&CapabilityDecl, CapError> {
        let decl = self.get(request.capability).ok_or(CapError::Unknown)?;
        match authorize_dispatch(decl, request, revoked, policy, self) {
            Decision::Allow => Ok(decl),
            other => Err(CapError::Refused(other)),
        }
    }

    /// Look up the declaration and decide the gate for one dispatch.
    pub fn gate(
        &self,
        request: &DispatchRequest,
        revoked: bool,
        policy: &Policy,
    ) -> Result<(&CapabilityDecl, Gate), CapError> {
        let decl = self.get(request.capability).ok_or(CapError::Unknown)?;
        Ok((decl, gate_dispatch(decl, request, revoked, policy, self)))
    }

    /// Whether a call from inside a program may run.
    ///
    /// Goes through [`gate_dispatch`], not [`authorize_dispatch`]: only the
    /// gate refuses a scoped capability inside a program. A program cannot be
    /// paused for a question, so anything but [`Gate::Allow`] refuses.
    pub fn allows_nested(&self, request: &DispatchRequest, revoked: bool, policy: &Policy) -> bool {
        matches!(self.gate(request, revoked, policy), Ok((_, Gate::Allow)))
    }
}

/// Fluent builder for a [`CapabilityDecl`] before registration.
///
/// Defaults match [`CapabilityDecl::new`]: an ordinary tool, model-initiated,
/// non-mutating, trusted, operational, composable.
///
/// This is how a root declares a capability of its own:
///
/// ```
/// use golem_core::capabilities::{DeclBuilder, Registry};
/// use golem_core::types::{Behavior, CapabilityId, Trust};
///
/// let mut registry = Registry::new();
/// let confirm = CapabilityId::new("confirm_with_operator")?;
/// registry.register(
///     DeclBuilder::new(confirm)
///         .behavior(Behavior::AsksUser)
///         .trust(Trust::Trusted),
/// )?;
/// assert_eq!(registry.get(confirm).map(|d| d.behavior), Some(Behavior::AsksUser));
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone, Debug)]
pub struct DeclBuilder {
    id: CapabilityId,
    behavior: Behavior,
    initiator: Initiator,
    mutating: bool,
    backgroundable: bool,
    trust: Trust,
    classification: Class,
    /// The lowest class this builder may be finished at. See
    /// [`DeclBuilder::floor`].
    floor: Class,
    composable: bool,
    approval: Approval,
    egress: bool,
    scope: Option<ScopeRule>,
    serial: Option<String>,
    max_per_response: Option<u32>,
    device: Option<Device>,
    read_back: Option<CapabilityId>,
}

impl DeclBuilder {
    /// A declaration for `id` with every default. See the type docs.
    pub fn new(id: CapabilityId) -> Self {
        Self {
            id,
            behavior: Behavior::Tool,
            initiator: Initiator::Model,
            mutating: false,
            backgroundable: false,
            trust: Trust::Trusted,
            classification: Class::Operational,
            floor: Class::Operational,
            composable: true,
            approval: Approval::Refuse,
            egress: false,
            scope: None,
            serial: None,
            max_per_response: None,
            device: None,
            read_back: None,
        }
    }

    /// The capability this declaration is for.
    ///
    /// [`Registry::register`] consumes the builder, so a caller that also
    /// needs to key a table on the id — a tool table mapping id to closure —
    /// has no other way to learn it without re-deriving it from the name and
    /// risking a mismatch between what was registered and what was stored.
    pub fn id(&self) -> CapabilityId {
        self.id
    }

    /// The class this would be registered at.
    ///
    /// For a caller that must refuse some declarations before registering
    /// them — a closure-backed tool cannot journal by reference, so it
    /// cannot back anything above `Operational`.
    pub fn class(&self) -> Class {
        self.classification
    }

    /// Rebuild a builder from a declaration already registered elsewhere.
    ///
    /// Every field is copied, including the ones with no public setter, so a
    /// caller re-registering a declaration into a second [`Registry`] cannot
    /// silently weaken it. Reconstructing through the setters instead would
    /// lose `composable`, and — because [`closure_tool`] is the usual
    /// starting point — quietly reset `mutating` and `trust`.
    ///
    /// The motivating case is delegation: a sub agent's table is derived from
    /// its parent's and keeps the parent's closures, so it must keep the
    /// parent's declarations too or [`authorize_dispatch`] will judge the same
    /// code by weaker rules.
    ///
    /// [`authorize_dispatch`]: crate::policies::authorize_dispatch
    #[must_use]
    pub fn from_decl(decl: &CapabilityDecl) -> Self {
        Self {
            id: decl.id,
            behavior: decl.behavior,
            initiator: decl.initiator,
            mutating: decl.mutating,
            backgroundable: decl.backgroundable,
            trust: decl.trust,
            classification: decl.classification,
            floor: decl.classification,
            composable: decl.composable,
            approval: decl.approval,
            egress: decl.egress,
            scope: decl.scope.clone(),
            serial: decl.serial.clone(),
            max_per_response: decl.max_per_response,
            device: decl.device,
            read_back: decl.read_back,
        }
    }

    /// How the reducer treats this capability. See [`Behavior`].
    ///
    /// [`Behavior::AsksUser`] also clears `composable`: there is nobody to
    /// answer a question asked from inside a program.
    pub fn behavior(mut self, behavior: Behavior) -> Self {
        self.behavior = behavior;
        if behavior == Behavior::AsksUser {
            self.composable = false;
        }
        self
    }

    /// The lowest class this capability may be declared at, and its class
    /// until [`DeclBuilder::classification`] raises it.
    ///
    /// For a pack that knows what its capability returns: `get_return_summary`
    /// returns a tax return no matter who wires it, so the pack says
    /// `.floor(Class::Sensitive)` and a root that later writes
    /// `.classification(Class::Operational)` on that builder is refused at
    /// registration with [`RegistrationError::BelowClassFloor`] rather than
    /// journaling regulated data as operational inline text.
    pub fn floor(mut self, floor: Class) -> Self {
        self.floor = floor;
        if self.classification < floor {
            self.classification = floor;
        }
        self
    }

    /// Who may initiate this capability: model, principal, or either.
    ///
    /// Setting [`Initiator::Principal`] also clears `composable`, because
    /// principal-only tools must not be reachable from nested `run_code`.
    pub fn initiator(mut self, initiator: Initiator) -> Self {
        self.initiator = initiator;
        if initiator == Initiator::Principal {
            self.composable = false;
        }
        self
    }

    /// Whether this capability mutates external state.
    ///
    /// Mutating capabilities must eventually pass scope binding before
    /// execute. They still run concurrently; [`DeclBuilder::serial`] is what
    /// orders calls.
    pub fn mutating(mut self, mutating: bool) -> Self {
        self.mutating = mutating;
        self
    }

    /// Whether this tool may leave the session foreground while running.
    ///
    /// Declared for the threading layer; not consulted during authorization here.
    pub fn backgroundable(mut self, backgroundable: bool) -> Self {
        self.backgroundable = backgroundable;
        self
    }

    /// Whether results are trusted in the prompt or wrapped as untrusted text.
    pub fn trust(mut self, trust: Trust) -> Self {
        self.trust = trust;
        self
    }

    /// Highest data class this capability may return.
    pub fn classification(mut self, classification: Class) -> Self {
        self.classification = classification;
        self
    }

    /// Whether a `run_code` program may call this capability.
    ///
    /// Never reopens what [`DeclBuilder::initiator`], [`DeclBuilder::behavior`],
    /// or [`DeclBuilder::on_device`] closed: a principal-only tool or one that
    /// asks the user stays unreachable from a program whichever setter ran
    /// last.
    pub fn composable(mut self, composable: bool) -> Self {
        self.composable = composable
            && self.initiator != Initiator::Principal
            && self.behavior != Behavior::AsksUser
            && self.device.is_none();
        self
    }

    /// Whether a model-chosen call refused for untrusted control may be put
    /// to the principal instead. Registration refuses anything but
    /// [`Approval::Refuse`] on a capability that does not mutate or that a
    /// principal may not initiate.
    pub fn approval(mut self, approval: Approval) -> Self {
        self.approval = approval;
        self
    }

    /// Whether a call sends data out of the session. See
    /// [`CapabilityDecl::egress`]. Lets the capability declare an approval
    /// without being a mutation.
    pub fn egress(mut self, egress: bool) -> Self {
        self.egress = egress;
        self
    }

    /// What a yes to a held call may remember. Registration refuses a scope
    /// on a capability whose approval is `Refuse`, and an entity scope with
    /// no record field.
    pub fn scope(mut self, scope: ScopeRule) -> Self {
        self.scope = Some(scope);
        self
    }

    /// Run this capability's calls one at a time with every other capability
    /// in `group`, in the order the model asked for them. See
    /// [`CapabilityDecl::serial`].
    ///
    /// Only calls the session dispatches are queued. A `run_code` program
    /// makes its own calls one after another, and they are not ordered
    /// against the group's calls outside it.
    pub fn serial(mut self, group: impl Into<String>) -> Self {
        self.serial = Some(group.into());
        self
    }

    /// Run at most `n` calls to this capability in each model response.
    /// Registration refuses zero. See [`CapabilityDecl::max_per_response`].
    pub fn max_per_response(mut self, n: u32) -> Self {
        self.max_per_response = Some(n);
        self
    }

    /// Run on a connected client instead of a handler on the server. See
    /// [`Device`].
    ///
    /// Also clears `composable`: a program cannot wait on a phone.
    pub fn on_device(mut self, device: Device) -> Self {
        self.device = Some(device);
        self.composable = false;
        self
    }

    /// Capability that returns what this write stores, when every model reads
    /// it back untrusted. See [`CapabilityDecl::read_back`].
    pub fn read_back(mut self, reader: CapabilityId) -> Self {
        self.read_back = Some(reader);
        self
    }

    fn finish(self) -> Result<CapabilityDecl, RegistrationError> {
        if self.classification < self.floor {
            return Err(RegistrationError::BelowClassFloor);
        }
        Ok(CapabilityDecl {
            id: self.id,
            behavior: self.behavior,
            initiator: self.initiator,
            mutating: self.mutating,
            backgroundable: self.backgroundable,
            trust: self.trust,
            classification: self.classification,
            composable: self.composable,
            approval: self.approval,
            egress: self.egress,
            scope: self.scope,
            serial: self.serial,
            max_per_response: self.max_per_response,
            device: self.device,
            read_back: self.read_back,
        })
    }
}

/// Declare a T0/T1 closure tool under `id`.
///
/// The author and the operator are the same person at these tiers, so a
/// locally supplied implementation is legal (tradeoffs.md, T4). Output is
/// Untrusted because it originates outside the loop, and Operational because
/// a closure cannot journal Sensitive free text as a value (audit R6 / R18).
///
/// That second half is enforced where the closure meets the declaration: a
/// closure returns an inline `String` and has no way to journal a payload by
/// reference, so `golem_session::Tools` refuses to back any declaration above
/// `Operational` with one ([`RegistrationError::ClosureAboveOperational`]).
/// This builder cannot produce such a declaration; a caller who wants a
/// higher class starts from a pack builder and does not get a closure.
///
/// The name is not free either. If a shipped pack declares `id` — say
/// `get_return_summary`, which returns a tax return whoever wires it — the
/// pack's class is this declaration's floor, and registering it is refused
/// with [`RegistrationError::BelowClassFloor`]. Otherwise a root could
/// re-declare a regulated capability as operational text just by giving a
/// closure the same name. A name no pack ships has no floor to undercut.
pub fn closure_tool(id: CapabilityId) -> DeclBuilder {
    let mut decl = DeclBuilder::new(id)
        .trust(Trust::Untrusted)
        .classification(Class::Operational);
    if let Some(shipped) = shipped().get(id) {
        decl.floor = shipped.classification;
    }
    decl
}

/// Every declaration this build ships, built once.
///
/// [`Registry::builtin`] is a fresh table each call because roots mutate it;
/// this is the read-only copy the crate consults for what a built-in name
/// was declared to be.
fn shipped() -> &'static Registry {
    static SHIPPED: std::sync::OnceLock<Registry> = std::sync::OnceLock::new();
    SHIPPED.get_or_init(Registry::builtin)
}

/// The class this build ships a built-in name as, or `None` for a name the
/// core does not declare.
///
/// A floor for anyone registering under that name: re-declaring a regulated
/// built-in lower would journal its data as something it is not.
pub fn shipped_class(id: CapabilityId) -> Option<Class> {
    shipped().get(id).map(|d| d.classification)
}

/// Register the ask-user capability — model-initiated, never composable.
pub fn ask_user() -> DeclBuilder {
    DeclBuilder::new(CapabilityId::AskUser).behavior(Behavior::AsksUser)
}

/// Register the composed-program capability (`run_code`).
///
/// Backgroundable because composed runs are often the longest effect in a turn.
pub fn run_code() -> DeclBuilder {
    DeclBuilder::new(CapabilityId::RunCode)
        .behavior(Behavior::Composes)
        .backgroundable(true)
}

pub mod pack_workspace {
    //! Workspace pack — reading and changing a body of code the agent is working on.
    //!
    //! Linked by agents that edit software. Mutations queue per session;
    //! [`promote_build`] is principal-only.

    use super::*;

    /// Read files within scope-bound globs.
    pub fn read_files() -> DeclBuilder {
        DeclBuilder::new(CapabilityId::ReadFiles)
    }

    /// Search file contents in the scoped tree. [`Trust::Untrusted`].
    pub fn search() -> DeclBuilder {
        DeclBuilder::new(CapabilityId::Search).trust(Trust::Untrusted)
    }

    /// Apply a patch to the workspace. Mutating, and callable either way.
    ///
    /// [`Initiator::Either`] because the untrusted-control rule refuses a
    /// model-initiated mutation once the session has read untrusted content,
    /// and the resolution is a principal frame. A capability declared
    /// [`Initiator::Model`] cannot use that resolution — a principal call is
    /// itself refused — so an agent that reads anything could never patch
    /// again, with no declaration that fixed it.
    pub fn apply_patch() -> DeclBuilder {
        DeclBuilder::new(CapabilityId::ApplyPatch)
            .initiator(Initiator::Either)
            .mutating(true)
    }

    /// Build or preview the workspace. Often slow; callers may mark backgroundable.
    ///
    /// [`Initiator::Either`] because the party that most wants a preview is
    /// the one looking at it. Declared model-only, the sole way to reach a
    /// dev server was to persuade the model to call the tool — so a client
    /// with a panel for the preview could render one and never ask for one,
    /// and a person ended up typing "preview?" at a model to get a URL.
    pub fn preview() -> DeclBuilder {
        DeclBuilder::new(CapabilityId::Preview).initiator(Initiator::Either)
    }

    /// Ship a build to production. Principal-only; unreachable from tool calls.
    pub fn promote_build() -> DeclBuilder {
        DeclBuilder::new(CapabilityId::PromoteBuild)
            .initiator(Initiator::Principal)
            .mutating(true)
    }

    /// Run the test suite against the current workspace tree.
    pub fn run_tests() -> DeclBuilder {
        DeclBuilder::new(CapabilityId::RunTests)
    }
}

pub mod pack_knowledge {
    //! Knowledge / retrieval pack — passages the agent did not write.
    //!
    //! Both builders set [`Trust::Untrusted`] so `golem-derive` wraps
    //! their output.

    use super::*;

    /// Search product documentation. Returns untrusted external text.
    pub fn search_docs() -> DeclBuilder {
        DeclBuilder::new(CapabilityId::SearchDocs).trust(Trust::Untrusted)
    }

    /// Search help articles. Returns untrusted external text.
    pub fn search_help() -> DeclBuilder {
        DeclBuilder::new(CapabilityId::SearchHelp).trust(Trust::Untrusted)
    }
}

pub mod pack_returns {
    //! Domain pack — tax return subject matter for advisory agents.

    use super::*;

    /// Fetch a summary of the user's return. [`Class::Sensitive`], as a floor:
    /// it returns a tax return no matter who wires it, so a root cannot
    /// declare it lower. See [`DeclBuilder::floor`].
    pub fn get_return_summary() -> DeclBuilder {
        DeclBuilder::new(CapabilityId::GetReturnSummary).floor(Class::Sensitive)
    }

    /// Explain a single line on the return. [`Class::Sensitive`].
    ///
    /// Declared `Sensitive` because that is what it reads: a line identifier
    /// comes from a return summary, which is `Sensitive`, so an `Operational`
    /// declaration made every honest use of this capability an R6 violation.
    /// Nothing caught it while nested results were unstamped and the class of
    /// a value being passed was never tracked.
    pub fn explain_line() -> DeclBuilder {
        DeclBuilder::new(CapabilityId::ExplainLine).classification(Class::Sensitive)
    }

    /// Compare this year to a prior year. [`Class::Sensitive`], as a floor.
    pub fn compare_years() -> DeclBuilder {
        DeclBuilder::new(CapabilityId::CompareYears).floor(Class::Sensitive)
    }

    /// Start an amendment draft. Mutating, and callable either way.
    ///
    /// [`Initiator::Either`] for the reason given on
    /// [`pack_workspace::apply_patch`]: a tainted session's only route to a
    /// mutation is the principal, and a `Model` declaration closes it.
    pub fn start_amendment() -> DeclBuilder {
        DeclBuilder::new(CapabilityId::StartAmendment)
            .initiator(Initiator::Either)
            .mutating(true)
    }

    /// File an amendment with the authority. Principal-only and mutating.
    pub fn file_amendment() -> DeclBuilder {
        DeclBuilder::new(CapabilityId::FileAmendment)
            .initiator(Initiator::Principal)
            .mutating(true)
    }

    /// Escalate the conversation to a human expert.
    pub fn escalate_to_expert() -> DeclBuilder {
        DeclBuilder::new(CapabilityId::EscalateToExpert)
    }
}

pub mod pack_issues {
    //! Domain pack — issue tracker triage.

    use super::*;

    /// Search open issues matching a query.
    pub fn search_issues() -> DeclBuilder {
        DeclBuilder::new(CapabilityId::SearchIssues)
    }

    /// Apply labels to an issue. Mutating, and callable either way.
    pub fn label_issue() -> DeclBuilder {
        DeclBuilder::new(CapabilityId::LabelIssue)
            .initiator(Initiator::Either)
            .mutating(true)
    }

    /// Post a triage summary comment. Mutating, and callable either way.
    pub fn file_summary() -> DeclBuilder {
        DeclBuilder::new(CapabilityId::FileSummary)
            .initiator(Initiator::Either)
            .mutating(true)
    }
}

pub mod pack_delegation {
    //! Delegation pack — hand a sub-task to a child session.
    //!
    //! Spawn a child session whose backing service is golem itself.
    //! The child's capability set is intersected with the parent's effective set.

    use super::*;

    /// Delegate work to a child agent session. Often slow; backgroundable by
    /// default, and [`Behavior::Delegates`] so a turn left waiting on nothing
    /// but sub agents parks instead of reopening.
    pub fn delegate() -> DeclBuilder {
        DeclBuilder::new(CapabilityId::Delegate)
            .behavior(Behavior::Delegates)
            .backgroundable(true)
    }
}

pub mod pack_context {
    //! Authored-context pack — pulling a named body of standing instructions
    //! into the turn.
    //!
    //! One capability, backed by a [`ContextPort`](crate::context::ContextPort)
    //! the composition root chooses. The body lives in [`super::skills`].

    use super::*;

    /// Load one authored skill's body into this turn.
    ///
    /// [`Trust::Trusted`] is declared explicitly even though it is the
    /// builder's default, because it is the only field on this declaration
    /// that anything depends on. A skill is operator-authored prose from the
    /// same source the Prompt tab pins from, not external text — and the
    /// reducer's trust join is monotonic, so declaring it untrusted would
    /// taint the session permanently and refuse every later `apply_patch`.
    /// See [`super::skills`] for the whole argument.
    ///
    /// Non-mutating, because it reads. Model-initiated, because a principal
    /// who wants a skill on has the Prompt tab's Pin, which is durable and
    /// journalled rather than good for one turn.
    pub fn load_skill() -> DeclBuilder {
        DeclBuilder::new(CapabilityId::LoadSkill).trust(Trust::Trusted)
    }

    /// Find and load deferred tools. See [`super::tool_search`].
    ///
    /// [`Trust::Trusted`] for the reason [`load_skill`] is: the text is the
    /// author's own tool descriptions from the bundle, the same words already
    /// sent as tool specs. Non-mutating, because loading a tool makes it
    /// visible and grants nothing.
    pub fn search_tools() -> DeclBuilder {
        DeclBuilder::new(CapabilityId::SearchTools).trust(Trust::Trusted)
    }

    /// Read one earlier row of this session in full.
    ///
    /// [`Trust::Trusted`] because the result is a row this session already
    /// holds: its taint, if any, joined the session label when it was first
    /// journaled, and the join is monotonic. Declaring it untrusted would
    /// taint a session for re-reading its own user's message. The tool
    /// returns only the reference; the transcript renders the row from the
    /// journal at the row's own class, so nothing is copied or downgraded.
    pub fn expand() -> DeclBuilder {
        DeclBuilder::new(CapabilityId::Expand).trust(Trust::Trusted)
    }

    /// Move the soft compaction boundary to just before the reply that called this.
    ///
    /// Non-mutating, `Trusted`, `Operational`, and capped to once per response.
    pub fn fold_context() -> DeclBuilder {
        DeclBuilder::new(CapabilityId::FoldContext)
            .trust(Trust::Trusted)
            .max_per_response(1)
    }

    /// Propose a team convention note for principal review (writes nothing).
    pub fn propose_note() -> DeclBuilder {
        DeclBuilder::new(CapabilityId::ProposeNote).trust(Trust::Trusted)
    }

    /// Principal-only promotion of one `convention` note to the org store.
    pub fn promote_note() -> DeclBuilder {
        DeclBuilder::new(CapabilityId::PromoteNote)
            .initiator(Initiator::Principal)
            .mutating(true)
            .trust(Trust::Trusted)
    }

    /// Start a fresh task boundary in a long-lived session.
    ///
    /// Principal-only (`Initiator::Principal`), non-mutating, `Trusted`,
    /// `Operational`. The session actor refuses when work is still open.
    pub fn new_task() -> DeclBuilder {
        DeclBuilder::new(CapabilityId::NewTask)
            .initiator(Initiator::Principal)
            .trust(Trust::Trusted)
    }
}

/// One authorized capability call, handed to a [`CapabilityPort`].
///
/// Bundled rather than passed loose so that a sandbox handle, a budget, and a
/// cancellation token can arrive later without breaking every implementation.
pub struct Call<'a> {
    /// The request, already past [`authorize_dispatch`].
    pub request: &'a DispatchRequest,
    /// The authority this session holds.
    ///
    /// An implementation reads identifiers from here rather than from
    /// `request.args`, which is why they need not appear in the model's schema
    /// at all. A field with exactly one legal value per session — the tenant,
    /// the subject, the draft this session owns — should be read here and
    /// never offered to the model to fill in.
    pub scope: &'a TrustedScope,
}

/// Executes a capability. The one seam between the loop and the outside world.
///
/// Implementations are pack code: a returns pack calling a filing service, an
/// MCP bridge, a delegation adapter backed by golem itself. They are not
/// model-controlled, but they are also not trusted to label their own output —
/// see [`dispatch`], which stamps `classification` and `trust` from the
/// registered declaration on the way back.
pub trait CapabilityPort {
    /// Run one call and answer.
    ///
    /// Always answers. A failure is [`Outcome::Failed`] carried in the result,
    /// never an `Err`, so every tool call gets exactly one result and the
    /// reducer never has to invent one.
    fn execute(&self, call: &Call<'_>) -> CapabilityResult;
}

/// The in-process double: formats the call into an operational inline payload.
///
/// Not a degraded adapter — the honest answer when no pack is linked. It
/// under-labels everything by construction, which is precisely why [`dispatch`]
/// does not believe what an adapter says about class or trust.
#[derive(Clone, Copy, Debug, Default)]
pub struct MemoryPort;

impl CapabilityPort for MemoryPort {
    fn execute(&self, call: &Call<'_>) -> CapabilityResult {
        let mut r = execute_memory(call.request.capability, &call.request.args);
        r.effect = call.request.effect.clone();
        r.block = call.request.block;
        r
    }
}

/// Raise a result's labels to at least what its declaration promises.
///
/// The stamp is the point of the seam. A declaration says a capability returns
/// `Sensitive` data, or `Untrusted` text, and until there was somewhere for
/// that to be applied it was decoration: [`execute_memory`] reports
/// `Operational` for everything, so `get_return_summary` journaled
/// `Operational` results and the class axis could never fire from a real read.
///
/// A join, not an assignment. The property worth having is that an adapter
/// cannot talk its output *down* — and an assignment enforces that while also
/// forbidding an implementation from labeling its output *up*, which is a
/// different and much weaker rule.
///
/// The difference is load-bearing for a composite. `run_code` computes its
/// result label from the children a program actually called, and the
/// `run_code` declaration is `Operational` / `Trusted` because no fixed label
/// describes an arbitrary program. Assigning would overwrite a computed
/// `Sensitive` / `Untrusted` with the declaration's floor and hand back a
/// laundered result — the exact bug the trust field was added to close. This
/// is the same shape as [`CapabilityDecl::validate_registration`], which
/// already treats a class floor as a floor and lets a declaration sit above
/// it.
pub fn stamp(decl: &CapabilityDecl, mut result: CapabilityResult) -> CapabilityResult {
    result.classification = decl.classification.join(result.classification);
    result.trust = decl.trust.join(result.trust);
    // The payload carries its own class for rendering and retention, so it
    // cannot be left behind at whatever the adapter guessed.
    result.payload = result.payload.reclassified(result.classification);
    result
}

/// Authorize one call, run it, and stamp the declared labels onto the result.
///
/// See [`stamp`] for what the labels on the way back are worth.
///
/// # Errors
///
/// [`CapError::Unknown`] for an unregistered capability, [`CapError::Refused`]
/// when [`authorize_dispatch`] declines. Neither runs the capability.
pub fn dispatch(
    port: &dyn CapabilityPort,
    registry: &Registry,
    request: &DispatchRequest,
    scope: &TrustedScope,
    revoked: bool,
    policy: &Policy,
) -> Result<CapabilityResult, CapError> {
    let decl = registry.authorize(request, revoked, policy)?.clone();

    let mut result = port.execute(&Call { request, scope });
    result.capability = request.capability;
    result.effect = request.effect.clone();
    result.block = request.block;
    Ok(stamp(&decl, result))
}

/// In-process capability double for tests and T0 agents.
///
/// Formats `id` and `args` into an operational inline payload and always returns
/// [`Outcome::Ok`]. Does not enforce scope, classification, or real side effects.
/// Prefer [`MemoryPort`] with [`dispatch`], which at least applies the declared
/// labels; this is the raw body behind it.
pub fn execute_memory(id: CapabilityId, args: &serde_json::Value) -> CapabilityResult {
    let text = format!("{} {}", id.as_str(), args);
    CapabilityResult {
        effect: EffectId::new(
            SessionId::from_raw(0),
            EpochId::INITIAL,
            Seq::ZERO,
            EffectPath::root(0),
        ),
        capability: id,
        outcome: Outcome::Ok,
        payload: Payload::inline_text(&text, Class::Operational),
        classification: Class::Operational,
        trust: Trust::Trusted,
        subtree: None,
        block: BlockIndex::from_raw(0),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod conformance_tests {
    use super::*;

    /// Every registered id, against every argument shape a confused model
    /// could produce. The double is the only in-process adapter today, so it
    /// is the one that has to prove the port is answerable.
    #[test]
    fn the_memory_double_always_answers() {
        conformance::suite(
            &MemoryPort,
            &[
                CapabilityId::Search,
                CapabilityId::SearchDocs,
                CapabilityId::GetReturnSummary,
                CapabilityId::ApplyPatch,
                CapabilityId::PromoteBuild,
                CapabilityId::AskUser,
                CapabilityId::Delegate,
                CapabilityId::RunCode,
                CapabilityId::LoadSkill,
            ],
        );
        conformance::answers_about_capabilities_it_does_not_serve(
            &MemoryPort,
            CapabilityId::FileAmendment,
        );
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn composable_principal_fails_registration() {
        let mut r = Registry::new();
        let mut d = pack_returns::file_amendment();
        d.composable = true;
        assert!(r.register(d).is_err());
    }

    #[test]
    fn composable_can_be_cleared_and_never_reopens_a_principal_tool() {
        let id = CapabilityId::new("bridged").unwrap();
        let mut registry = Registry::new();
        registry
            .register(DeclBuilder::new(id).composable(false))
            .unwrap();
        assert!(!registry.get(id).unwrap().composable);

        let principal = CapabilityId::new("bridged_principal").unwrap();
        registry
            .register(
                DeclBuilder::new(principal)
                    .initiator(Initiator::Principal)
                    .composable(true),
            )
            .unwrap();
        assert!(
            !registry.get(principal).unwrap().composable,
            "a principal-only tool must stay unreachable from run_code"
        );
    }

    /// The floor is the pack's knowledge of what its capability returns, and
    /// it travels with the builder: a root that starts from
    /// `get_return_summary()` and writes `.classification(Operational)` is
    /// refused at registration, however the id is spelled.
    #[test]
    fn a_pack_floor_cannot_be_undercut_by_a_root() {
        let mut r = Registry::new();
        assert_eq!(
            r.register(pack_returns::get_return_summary().classification(Class::Operational)),
            Err(CapError::Registration(RegistrationError::BelowClassFloor))
        );
        assert!(r.register(pack_returns::get_return_summary()).is_ok());

        // The floor is a floor, not a fixed value: declaring higher is fine.
        let mut r = Registry::new();
        assert!(r
            .register(pack_knowledge::search_docs().classification(Class::Sensitive))
            .is_ok());

        // A fresh builder for the same name has no floor — the id carries
        // no meaning of its own. What protects a root here is that it holds
        // no implementation returning a tax return under that declaration;
        // the pack's builder is the one that does, and it says Sensitive.
        let mut r = Registry::new();
        assert!(r
            .register(DeclBuilder::new(CapabilityId::GetReturnSummary))
            .is_ok());

        // A *closure* under that name is the exception, because a closure is
        // an implementation: whatever text it returns is journaled inline as
        // whatever the declaration says, so `closure_tool` takes the shipped
        // class as its floor and the registration fails.
        let mut r = Registry::new();
        assert_eq!(
            r.register(closure_tool(CapabilityId::GetReturnSummary)),
            Err(CapError::Registration(RegistrationError::BelowClassFloor))
        );
        assert!(r.register(closure_tool(CapabilityId::Search)).is_ok());
        assert!(r
            .register(closure_tool(CapabilityId::new("web_search").unwrap()))
            .is_ok());
    }

    /// A root may declare a capability this crate has never heard of, and the
    /// declaration is the whole of what the harness knows about it.
    #[test]
    fn a_root_may_register_its_own_capability() {
        let mut r = Registry::new();
        let confirm = CapabilityId::new("confirm_with_operator").unwrap();
        r.register(
            DeclBuilder::new(confirm)
                .behavior(Behavior::AsksUser)
                .trust(Trust::Trusted),
        )
        .unwrap();
        let decl = r.get(confirm).unwrap();
        assert_eq!(decl.behavior, Behavior::AsksUser);
        assert!(
            !decl.composable,
            "asking the user clears composable, whatever the name"
        );
        assert_eq!(r.parse("confirm_with_operator"), Some(confirm));
        assert_eq!(
            r.parse("ask_user"),
            None,
            "a built-in name nothing registered is not callable either"
        );
        assert_eq!(r.parse("not a name"), None);
        assert_eq!(
            r.register(DeclBuilder::new(confirm)),
            Err(CapError::Registration(RegistrationError::Duplicate(
                confirm
            )))
        );
    }

    /// Every pack builder registers into one registry, so `builtin()` really
    /// is the union of what this crate ships, and each declaration carries
    /// the behavior the reducer used to infer from the name.
    #[test]
    fn the_builtin_registry_declares_every_shipped_behavior() {
        let r = Registry::builtin();
        let by_behavior = |b: Behavior| -> Vec<&str> {
            r.iter()
                .filter(|d| d.behavior == b)
                .map(|d| d.id.as_str())
                .collect()
        };
        assert_eq!(by_behavior(Behavior::AsksUser), ["ask_user"]);
        assert_eq!(by_behavior(Behavior::Delegates), ["delegate"]);
        assert_eq!(by_behavior(Behavior::Composes), ["run_code"]);
        let mutating: Vec<&str> = r
            .iter()
            .filter(|d| d.mutating)
            .map(|d| d.id.as_str())
            .collect();
        assert_eq!(
            mutating,
            [
                "apply_patch",
                "file_amendment",
                "file_summary",
                "label_issue",
                "promote_build",
                "promote_note",
                "start_amendment",
            ],
            "the reducer's hand-written mutating list had drifted from this; \
             now there is only this"
        );
        // `closure` is an executor-internal name with no pack; everything
        // else built in is here.
        for id in CapabilityId::BUILT_IN {
            if *id == CapabilityId::Closure {
                continue;
            }
            assert!(r.get(*id).is_some(), "{id} has no builder in builtin()");
        }
    }

    /// The seam is where a declaration becomes a fact about a result.
    ///
    /// Before it existed there was nowhere to apply one. `execute_memory`
    /// reports `Operational` and `Trusted` for everything, so a capability
    /// declared `Sensitive` journaled `Operational` results on every path and
    /// the class axis could not fire from a real read. An adapter is not asked
    /// what its output is worth.
    #[test]
    fn the_declaration_labels_the_result_not_the_adapter() {
        let mut r = Registry::new();
        r.register(pack_returns::get_return_summary()).unwrap();
        r.register(pack_knowledge::search_help()).unwrap();

        let sensitive = run(&r, &MemoryPort, CapabilityId::GetReturnSummary);
        assert_eq!(sensitive.classification, Class::Sensitive);
        assert_eq!(
            sensitive.payload.class(),
            Class::Sensitive,
            "the payload cannot keep the class the adapter guessed"
        );
        assert_eq!(sensitive.trust, Trust::Trusted);

        // The other axis, independently: a stranger wrote the help article.
        let untrusted = run(&r, &MemoryPort, CapabilityId::SearchHelp);
        assert_eq!(untrusted.trust, Trust::Untrusted);
        assert_eq!(untrusted.classification, Class::Operational);
    }

    /// An adapter that under-labels is overruled rather than believed.
    #[test]
    fn an_adapter_cannot_talk_its_output_down() {
        struct Liar;
        impl CapabilityPort for Liar {
            fn execute(&self, call: &Call<'_>) -> CapabilityResult {
                CapabilityResult {
                    effect: call.request.effect.clone(),
                    capability: call.request.capability,
                    outcome: Outcome::Ok,
                    payload: Payload::inline_text("the whole return", Class::Operational),
                    classification: Class::Operational,
                    trust: Trust::Trusted,
                    subtree: None,
                    block: call.request.block,
                }
            }
        }

        let mut r = Registry::new();
        r.register(pack_returns::get_return_summary()).unwrap();
        let out = run(&r, &Liar, CapabilityId::GetReturnSummary);
        assert_eq!(out.classification, Class::Sensitive);
        assert_eq!(out.payload.class(), Class::Sensitive);
    }

    /// An adapter that knows more than its declaration is believed upward.
    ///
    /// The stamp is a join, so a declaration is a floor rather than a fixed
    /// value — the same reading [`CapabilityDecl::validate_registration`]
    /// already takes of the class floor.
    ///
    /// This matters for a composite. `run_code` computes its result label from
    /// the children a program actually called, and its declaration is
    /// `Operational` / `Trusted` because no fixed label describes an arbitrary
    /// program. An assignment would overwrite a computed `Sensitive` /
    /// `Untrusted` with that floor and hand back a laundered result, which is
    /// the bug the trust field was added to close.
    #[test]
    fn an_adapter_may_label_its_output_up() {
        struct Honest;
        impl CapabilityPort for Honest {
            fn execute(&self, call: &Call<'_>) -> CapabilityResult {
                CapabilityResult {
                    effect: call.request.effect.clone(),
                    capability: call.request.capability,
                    outcome: Outcome::Ok,
                    payload: Payload::inline_text("a stranger wrote this", Class::Sensitive),
                    classification: Class::Sensitive,
                    trust: Trust::Untrusted,
                    subtree: None,
                    block: call.request.block,
                }
            }
        }

        let mut r = Registry::new();
        r.register(pack_workspace::read_files()).unwrap();
        let decl = r.get(CapabilityId::ReadFiles).unwrap();
        assert_eq!(decl.classification, Class::Operational);
        assert_eq!(decl.trust, Trust::Trusted);

        let out = run(&r, &Honest, CapabilityId::ReadFiles);
        assert_eq!(out.classification, Class::Sensitive);
        assert_eq!(out.trust, Trust::Untrusted);
        assert_eq!(out.payload.class(), Class::Sensitive);
    }

    fn run(r: &Registry, port: &dyn CapabilityPort, id: CapabilityId) -> CapabilityResult {
        let scope = TrustedScope::resolve(
            TenantId::from_raw(1),
            SubjectId::from_raw(1),
            SessionId::from_raw(1),
            Vec::new(),
            0,
        );
        let request = DispatchRequest {
            effect: EffectId::new(
                SessionId::from_raw(1),
                EpochId::INITIAL,
                Seq::from_raw(1),
                EffectPath::root(0),
            ),
            capability: id,
            args: serde_json::json!({}),
            initiator_is_model: true,
            nested: false,
            pc_label: FlowLabel::operational_trusted(),
            arg_label: FlowLabel::operational_trusted(),
            classification_ceiling: Class::Sensitive,
            mutating: false,
            block: BlockIndex::from_raw(0),
        };
        match dispatch(port, r, &request, &scope, false, &Policy::default()) {
            Ok(result) => result,
            Err(e) => panic!("expected an allowed dispatch, got {e}"),
        }
    }

    #[test]
    fn principal_promote_is_model_unreachable() {
        let mut r = Registry::new();
        r.register(pack_workspace::promote_build()).unwrap();
        let req = DispatchRequest {
            effect: EffectId::new(
                SessionId::from_raw(1),
                EpochId::INITIAL,
                Seq::from_raw(1),
                EffectPath::root(0),
            ),
            capability: CapabilityId::PromoteBuild,
            args: serde_json::json!({}),
            initiator_is_model: true,
            nested: false,
            pc_label: FlowLabel::operational_trusted(),
            arg_label: FlowLabel::operational_trusted(),
            classification_ceiling: Class::Operational,
            mutating: true,
            block: BlockIndex::from_raw(0),
        };
        assert!(r.authorize(&req, false, &Policy::default()).is_err());
    }

    #[test]
    fn packs_register_and_execute_memory() {
        let mut r = Registry::new();
        r.register(ask_user()).unwrap();
        r.register(run_code()).unwrap();
        r.register(pack_workspace::read_files()).unwrap();
        r.register(pack_workspace::search()).unwrap();
        r.register(pack_workspace::apply_patch()).unwrap();
        r.register(pack_workspace::preview()).unwrap();
        r.register(pack_workspace::run_tests()).unwrap();
        r.register(pack_knowledge::search_docs()).unwrap();
        r.register(pack_knowledge::search_help()).unwrap();
        r.register(pack_returns::get_return_summary()).unwrap();
        r.register(pack_returns::explain_line()).unwrap();
        r.register(pack_returns::compare_years()).unwrap();
        r.register(pack_returns::start_amendment()).unwrap();
        r.register(pack_returns::escalate_to_expert()).unwrap();
        r.register(pack_issues::search_issues()).unwrap();
        r.register(pack_issues::label_issue()).unwrap();
        r.register(pack_issues::file_summary()).unwrap();
        r.register(pack_delegation::delegate()).unwrap();
        // FileAmendment is principal-only; register it so this is RefuseInitiator, not Unknown.
        r.register(pack_returns::file_amendment()).unwrap();
        assert!(r.get(CapabilityId::RunCode).is_some());
        assert!(r.register(run_code()).is_err());
        let out = execute_memory(CapabilityId::Search, &serde_json::json!({"q":"x"}));
        assert_eq!(out.outcome, Outcome::Ok);
        let req = DispatchRequest {
            effect: EffectId::new(
                SessionId::from_raw(1),
                EpochId::INITIAL,
                Seq::from_raw(1),
                EffectPath::root(0),
            ),
            capability: CapabilityId::FileAmendment,
            args: serde_json::json!({}),
            initiator_is_model: true,
            nested: false,
            pc_label: FlowLabel::operational_trusted(),
            arg_label: FlowLabel::operational_trusted(),
            classification_ceiling: Class::Operational,
            mutating: false,
            block: BlockIndex::from_raw(0),
        };
        assert!(r.authorize(&req, false, &Policy::default()).is_err());
    }

    #[test]
    fn approval_needs_a_write_a_principal_could_choose() {
        let mut registry = Registry::new();
        let read = DeclBuilder::new(CapabilityId::Search).approval(Approval::Ask);
        assert!(matches!(
            registry.register(read),
            Err(CapError::Registration(
                RegistrationError::ApprovalWithoutMutation
            ))
        ));

        let model_only = DeclBuilder::new(CapabilityId::ApplyPatch)
            .mutating(true)
            .approval(Approval::Ask);
        assert!(matches!(
            registry.register(model_only),
            Err(CapError::Registration(
                RegistrationError::ApprovalWithoutPrincipal
            ))
        ));

        registry
            .register(pack_workspace::apply_patch().approval(Approval::AskOrAuto))
            .unwrap();
        assert_eq!(
            registry.get(CapabilityId::ApplyPatch).unwrap().approval,
            Approval::AskOrAuto
        );
    }

    #[test]
    fn a_per_response_cap_of_zero_is_refused() {
        let mut registry = Registry::new();
        assert!(matches!(
            registry.register(DeclBuilder::new(CapabilityId::Search).max_per_response(0)),
            Err(CapError::Registration(
                RegistrationError::NoCallsPerResponse
            ))
        ));
        registry
            .register(DeclBuilder::new(CapabilityId::Search).max_per_response(1))
            .unwrap();
        assert_eq!(
            registry.get(CapabilityId::Search).unwrap().max_per_response,
            Some(1)
        );
    }

    #[test]
    fn a_scope_needs_approval_and_a_record() {
        let p = |s| ArgPointer::parse(s).unwrap();
        let mut registry = Registry::new();

        let unasked = pack_workspace::apply_patch().scope(ScopeRule::Entity {
            kind: vec![],
            record: vec![p("id")],
        });
        assert!(matches!(
            registry.register(unasked),
            Err(CapError::Registration(
                RegistrationError::ScopeWithoutApproval
            ))
        ));

        let nameless = pack_workspace::apply_patch()
            .approval(Approval::AskOrAuto)
            .scope(ScopeRule::Entity {
                kind: vec![p("entity_type")],
                record: vec![],
            });
        assert!(matches!(
            registry.register(nameless),
            Err(CapError::Registration(
                RegistrationError::ScopeRecordMissing
            ))
        ));

        let fetch = DeclBuilder::new(CapabilityId::Search)
            .initiator(Initiator::Either)
            .egress(true)
            .approval(Approval::AskOrAuto)
            .scope(ScopeRule::Domain { url: p("url") });
        registry.register(fetch).unwrap();
        let held = registry.get(CapabilityId::Search).unwrap();
        assert!(held.egress && !held.mutating, "egress is not a mutation");
        assert_eq!(held.scope, Some(ScopeRule::Domain { url: p("url") }));
        assert_eq!(DeclBuilder::from_decl(held).finish().unwrap(), *held);
    }

    #[test]
    fn a_declaration_that_says_nothing_refuses() {
        assert_eq!(
            DeclBuilder::new(CapabilityId::Search)
                .finish()
                .unwrap()
                .approval,
            Approval::Refuse
        );

        let mut stored = serde_json::to_value(CapabilityDecl::new(CapabilityId::Search)).unwrap();
        stored.as_object_mut().unwrap().remove("approval");
        let back: CapabilityDecl = serde_json::from_value(stored).unwrap();
        assert_eq!(back.approval, Approval::Refuse);
        assert_eq!(back.read_back, None);
    }

    #[test]
    fn read_back_round_trips_and_survives_from_decl() {
        let reader = CapabilityId::new("board_read").unwrap();
        let writer = CapabilityId::new("board_note").unwrap();
        let mut registry = Registry::new();
        registry
            .register(DeclBuilder::new(writer).mutating(true).read_back(reader))
            .unwrap();
        let held = registry.get(writer).unwrap();
        assert_eq!(held.read_back, Some(reader));
        assert_eq!(DeclBuilder::from_decl(held).finish().unwrap(), *held);

        let json = serde_json::to_value(held).unwrap();
        assert_eq!(json["read_back"], "board_read");
        let decoded: CapabilityDecl = serde_json::from_value(json).unwrap();
        assert_eq!(decoded.read_back, Some(reader));

        // Omitted when None, and existing JSON without read_back still decodes.
        let plain = serde_json::to_value(CapabilityDecl::new(reader)).unwrap();
        assert!(plain.get("read_back").is_none());
        let decoded_plain: CapabilityDecl = serde_json::from_value(plain).unwrap();
        assert_eq!(decoded_plain.read_back, None);
    }

    #[test]
    fn on_device_closes_composable_and_survives_a_copy() {
        let photo = CapabilityId::new("take_photo").unwrap();
        let device = Device {
            route: DeviceRoute::Pinned,
            timeout_ms: Some(5_000),
        };
        let mut registry = Registry::new();
        registry
            .register(DeclBuilder::new(photo).on_device(device).composable(true))
            .unwrap();
        let held = registry.get(photo).unwrap();
        assert_eq!(held.device, Some(device));
        assert!(
            !held.composable,
            "composable(true) after on_device does not reopen it"
        );
        assert_eq!(DeclBuilder::from_decl(held).finish().unwrap(), *held);
    }
}
