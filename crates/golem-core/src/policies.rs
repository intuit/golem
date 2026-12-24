//! Pure authorization, classification, and information-flow policy.
//!
//! The harness must decide whether a capability call is safe *before* it runs.
//! That decision is a pure function of the registered declaration, the
//! [`DispatchRequest`], and a pinned [`Policy`] — never of model-supplied
//! prose. `golem-executor` calls [`authorize_dispatch`] on every dispatch;
//! `golem-capabilities::Registry::authorize` is a thin lookup wrapper.
//!
//! Scope binding for mutating writes lives in [`crate::types::ScopeBinding`],
//! not here — despite what the design docs call `BindPatch`, the type is in
//! `golem-types`. It is a check a capability implementation performs against
//! the scope it is handed: a proposed path outside the scope's globs is
//! refused, never redirected. Nothing on the dispatch path applies it, and
//! nothing about it clears a policy rule.
//!
//! # Checking a dispatch
//!
//! ```
//! use golem_core::capabilities::Registry;
//! use golem_core::policies::{authorize_dispatch, Decision, Policy};
//! use golem_core::types::*;
//!
//! let decl = CapabilityDecl {
//!     id: CapabilityId::PromoteBuild,
//!     behavior: Behavior::Tool,
//!     initiator: Initiator::Principal,
//!     mutating: true,
//!     backgroundable: false,
//!     trust: Trust::Trusted,
//!     classification: Class::Operational,
//!     composable: false,
//!     approval: Approval::Refuse,
//!     egress: false,
//!     scope: None,
//!     serial: None,
//!     max_per_response: None,
//!     device: None,
//!     read_back: None,
//! };
//!
//! let request = DispatchRequest {
//!     effect: EffectId::new(
//!         SessionId::from_raw(1),
//!         EpochId::INITIAL,
//!         Seq::from_raw(1),
//!         EffectPath::root(0),
//!     ),
//!     capability: CapabilityId::PromoteBuild,
//!     args: serde_json::json!({}),
//!     initiator_is_model: true,
//!     nested: false,
//!     pc_label: FlowLabel::operational_trusted(),
//!     arg_label: FlowLabel::operational_trusted(),
//!     classification_ceiling: Class::Operational,
//!     mutating: true,
//!     block: BlockIndex::from_raw(0),
//! };
//!
//! // A model tool call cannot reach a Principal-only capability.
//! assert_eq!(
//!     authorize_dispatch(&decl, &request, false, &Policy::default(), &Registry::new()),
//!     Decision::RefuseInitiator,
//! );
//! ```
//!
//! # What integrators must not do
//!
//! - **Never skip [`authorize_dispatch`]** and execute because the model asked
//!   nicely. A refused call must journal `capability_result { Failed }`, not
//!   run silently.
//! - **Never treat the model as a principal.** `initiator_is_model` comes from
//!   the harness frame kind, not from args.
//! - **Never widen classification at derive time.** [`may_hydrate`] and
//!   [`trusted_redaction_only`] are the downgrade rules; hydration happens in
//!   the executor before `golem-derive::derive`.
//! - **Never let args decide a refusal.** A mutating call the model chose
//!   under untrusted control flow is refused, and nothing in the arguments can
//!   clear it. Only a principal's initiation can, because only that changes
//!   who decided the call should happen.
//!

use std::collections::HashMap;

use crate::capabilities::Registry;
use crate::types::*;

/// Session-local policy inputs resolved once and pinned.
///
/// Carried into every [`authorize_dispatch`] call.
///
/// This deliberately holds no declassifier list, and two designs for one have
/// now been discarded. A named-exemption registry let the escape hatch travel
/// in model-supplied arguments. A scope bind that overwrote authority fields
/// from trusted state replaced it and was no better: it constrained *which*
/// object a mutation touched while leaving injected text free to decide the
/// mutation happened at all, which is usually the attack.
///
/// What clears the rule now is initiation. Only a principal can mutate from a
/// tainted session, and that is a property of the frame, not of the payload.
///
/// An approval override never clears the untrusted-control rule; it only
/// decides whether a refused call is put to the principal.
#[derive(Clone, Debug, Default)]
pub struct Policy {
    /// Operator narrowing of [`CapabilityDecl::approval`], by capability.
    ///
    /// Can only narrow: [`Policy::effective`] takes the smaller of this and
    /// the declaration, so config can turn a gate off and never on.
    pub approval: HashMap<CapabilityId, Approval>,
    /// Operator narrowing of the widest grant a gate may offer, by
    /// capability. Absent means [`GrantLevel::Tool`]. Can only narrow.
    pub grant_ceiling: HashMap<CapabilityId, GrantLevel>,
}

impl Policy {
    /// The approval setting in force for `decl`.
    #[must_use]
    pub fn effective(&self, decl: &CapabilityDecl) -> Approval {
        self.approval
            .get(&decl.id)
            .map_or(decl.approval, |narrowed| (*narrowed).min(decl.approval))
    }

    /// The widest grant a gate for `decl` may offer.
    ///
    /// `Call` unless the setting in force is `AskOrAuto`: `Ask` never
    /// remembers.
    #[must_use]
    pub fn ceiling(&self, decl: &CapabilityDecl) -> GrantLevel {
        if self.effective(decl) != Approval::AskOrAuto {
            return GrantLevel::Call;
        }
        self.grant_ceiling
            .get(&decl.id)
            .copied()
            .unwrap_or(GrantLevel::Tool)
    }
}

/// Outcome of [`authorize_dispatch`].
///
/// Only [`Decision::Allow`] permits execution. Every other variant is a
/// hard refusal — the executor must journal a failed capability result, not
/// retry with relaxed inputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decision {
    /// The call may proceed.
    Allow,
    /// The initiator does not match the capability declaration, or a nested
    /// call targets a non-[`composable`](CapabilityDecl::composable) capability.
    ///
    /// Integrators: do not remap this to a principal invoke or a direct call.
    RefuseInitiator,
    /// Joined information-flow label exceeds the capability or session ceiling.
    RefuseLabel,
    /// The model chose a mutating call from a context tainted by untrusted
    /// content.
    ///
    /// The resolution is a principal: an `Invoke` frame carries
    /// `initiator_is_model: false` and is not subject to this rule, because a
    /// human chose the call. Arguments cannot clear it — an earlier design let
    /// a scope bind do so, which constrained *which* object a mutation touched
    /// while leaving injected text free to decide that it happened at all.
    RefuseUntrustedControl,
    /// A model call to a scoped capability that cannot be put to the
    /// principal: its approval is `Refuse`, or it is inside a program.
    RefuseUngranted,
    /// Returned data class would exceed the capability's declared
    /// [`classification`](CapabilityDecl::classification) or the request's
    /// [`classification_ceiling`](DispatchRequest::classification_ceiling).
    RefuseClass,
    /// The session's capability pin was revoked at a boundary.
    RefuseRevoked,
    /// A model-originated `run_code` program attempted to call `quality_signal`
    /// or `eval` — the model cannot grade or rewrite quality state.
    RefuseModelQualityWrite,
}

impl Decision {
    /// What to tell a model whose call was refused.
    ///
    /// Every one of these says whether trying again can work, because that is
    /// the only question the model can act on and the answer is almost always
    /// no. A pack that returned the bare word "refused" — as the workspace
    /// pack did — leaves retrying as the only move that looks available: a
    /// live sub agent spent its entire allowance on 41 `apply_patch` calls
    /// against a rule that had already refused the first one and would refuse
    /// every one after it.
    ///
    /// Not a rendering, despite reading like one. This is the operational
    /// text that goes in a capability result for the model to read, in the
    /// same category as the string it replaces, and it belongs beside the
    /// rules rather than in each pack that has to explain them.
    #[must_use]
    pub fn why(self) -> &'static str {
        match self {
            Self::Allow => "allowed",
            Self::RefuseInitiator => {
                "refused: this capability cannot be called this way — not from a nested \
                 program, or not by whoever asked. Retrying will not change it."
            }
            Self::RefuseLabel => {
                "refused: the data already in this session is more sensitive than this \
                 capability may handle. Retrying will not change it."
            }
            Self::RefuseUntrustedControl => {
                "refused: this session has read untrusted content, so a write you choose \
                 is refused for the rest of it. Retrying will not clear it, and neither \
                 will different arguments — say what you were going to change and stop."
            }
            Self::RefuseUngranted => {
                "refused: this call needs the user's approval for its target, and it cannot be \
                 asked for here — approval is off for this tool, or the call is inside a \
                 program. Retrying will not change it; called directly, it may be asked."
            }
            Self::RefuseClass => {
                "refused: this call would return data of a class this capability may not \
                 return. Retrying will not change it."
            }
            Self::RefuseRevoked => {
                "refused: this session's authorization was revoked. Nothing further will \
                 run; stop and report where you got to."
            }
            Self::RefuseModelQualityWrite => {
                "refused: quality state is not yours to write. Retrying will not change it."
            }
        }
    }
}

/// Decide whether a capability dispatch may run.
///
/// This is the security-critical gate. It runs synchronously, with no I/O, on
/// every direct and nested dispatch.
///
/// # Refusal paths (in check order)
///
/// 1. **`revoked`** — [`Decision::RefuseRevoked`]. The session pin no longer
///    includes this capability; finish the in-flight turn under the old pin,
///    do not execute new calls.
/// 2. **Composed quality write** — [`Decision::RefuseModelQualityWrite`]
///    when the declaration is [`Behavior::Composes`] (`run_code`) and JSON
///    args name `"quality_signal"` or `"eval"`. This inspects the **outer**
///    payload (`args.capability`), not a name a script calls.
///    The script host name-checks `eval` / `quality_signal` itself before
///    building a child [`crate::types::DispatchRequest`].
/// 3. **Initiator mismatch** — [`Decision::RefuseInitiator`] when
///    `request.initiator_is_model` disagrees with
///    [`CapabilityDecl::initiator`]. Principal-only capabilities are
///    unreachable from tool calls; model-only ones refuse principal invokes.
/// 4. **Untrusted control on mutation or egress** — [`Decision::RefuseUntrustedControl`]
///    when a capability that meets the untrusted-control rule (see
///    [`Registry::meets_untrusted_control`]) is called by the model and the
///    joined PC/arg label is untrusted. A principal's invoke is exempt: the
///    rule guards against the model acting on text it read, and a human
///    choosing the call is not that. A non-egress write whose `read_back`
///    names a registered, non-mutating, non-egress untrusted capability is
///    outside the rule because its effect returns to models only untrusted.
/// 5. **Classification ceiling** — [`Decision::RefuseClass`] when the joined
///    label exceeds the capability's declared class (trusted ceiling) or
///    `request.classification_ceiling`.
/// 6. **Nested non-composable** — [`Decision::RefuseInitiator`] when
///    `request.nested` and `!decl.composable`. Composition may only reach
///    capabilities declared composable; principal-only and `ask_user` are
///    excluded at registration.
///
/// Returns [`Decision::Allow`] only when every check passes.
pub fn authorize_dispatch(
    decl: &CapabilityDecl,
    request: &DispatchRequest,
    revoked: bool,
    _policy: &Policy,
    registry: &Registry,
) -> Decision {
    if revoked {
        return Decision::RefuseRevoked;
    }
    if decl.behavior == Behavior::Composes {
        if let Some(name) = request.args.get("capability").and_then(|v| v.as_str()) {
            if name == "quality_signal" || name == "eval" {
                return Decision::RefuseModelQualityWrite;
            }
        }
    }
    if request.initiator_is_model && !decl.initiator.allows_model() {
        return Decision::RefuseInitiator;
    }
    if !request.initiator_is_model && !decl.initiator.allows_principal() {
        return Decision::RefuseInitiator;
    }
    let joined = request.joined_label();
    // Read the declaration, not the request. `request.mutating` is re-derived
    // by whoever built the request — the reducer keeps its own hardcoded list
    // of mutating ids, and that list has already drifted from the packs. A
    // request that understates itself must not be able to skip this check, so
    // the registry is the authority and the request's copy is a hint.
    //
    // The rule is about the model being a confused deputy for text it read.
    // A principal's invoke is not that: a human chose this call. So initiation
    // is what clears it, not anything recoverable from the arguments. A write
    // whose `read_back` names a registered, non-mutating, non-egress untrusted
    // capability is outside the rule because its effect returns to models only
    // untrusted.
    if registry.meets_untrusted_control(decl)
        && request.initiator_is_model
        && joined.is_untrusted_control()
    {
        return Decision::RefuseUntrustedControl;
    }
    let ceiling = FlowLabel {
        class: decl.classification,
        trust: Trust::Trusted,
    };
    if joined.exceeds_ceiling(ceiling) || joined.class.exceeds(request.classification_ceiling) {
        return Decision::RefuseClass;
    }
    if request.nested && !decl.composable {
        return Decision::RefuseInitiator;
    }
    Decision::Allow
}

/// What the actor does with one dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gate {
    /// Run it.
    Allow,
    /// Hold it and put it to the principal, under this effective setting.
    Ask(Approval),
    /// Refuse it, telling the model why.
    Refuse(Decision),
}

/// [`authorize_dispatch`], with the untrusted-control refusal turned into a
/// question where the declaration allows one.
///
/// A capability with a [`ScopeRule`] asks for every model call outside a
/// program, tainted or not. Whether a standing grant answers it is decided
/// at the hold, from the offers journaled there.
///
/// Asked only when three things hold: the call is top level (a sub agent
/// has no connection to ask on), the setting in force is not
/// [`Approval::Refuse`], and the same call chosen by the principal would be
/// allowed. Approving runs it as the principal's own choice, so a call they
/// could not have made is refused rather than asked.
#[must_use]
pub fn gate_dispatch(
    decl: &CapabilityDecl,
    request: &DispatchRequest,
    revoked: bool,
    policy: &Policy,
    registry: &Registry,
) -> Gate {
    let decision = authorize_dispatch(decl, request, revoked, policy, registry);
    if decl.scope.is_some() && request.initiator_is_model {
        return match decision {
            Decision::Allow | Decision::RefuseUntrustedControl => {
                let mode = policy.effective(decl);
                if request.nested || mode == Approval::Refuse {
                    Gate::Refuse(Decision::RefuseUngranted)
                } else {
                    ask_as_principal(decl, request, revoked, policy, registry, mode)
                }
            }
            other => Gate::Refuse(other),
        };
    }
    match decision {
        Decision::Allow => Gate::Allow,
        Decision::RefuseUntrustedControl if !request.nested => {
            let mode = policy.effective(decl);
            if mode == Approval::Refuse {
                return Gate::Refuse(Decision::RefuseUntrustedControl);
            }
            ask_as_principal(decl, request, revoked, policy, registry, mode)
        }
        other => Gate::Refuse(other),
    }
}

/// Ask only for a call the principal could have made themselves.
fn ask_as_principal(
    decl: &CapabilityDecl,
    request: &DispatchRequest,
    revoked: bool,
    policy: &Policy,
    registry: &Registry,
    mode: Approval,
) -> Gate {
    let chosen = DispatchRequest {
        initiator_is_model: false,
        ..request.clone()
    };
    match authorize_dispatch(decl, &chosen, revoked, policy, registry) {
        Decision::Allow => Gate::Ask(mode),
        other => Gate::Refuse(other),
    }
}

/// Classify ingress content from its source and session context.
///
/// Used when journaling new free text so downstream derive and hydration know
/// the ceiling. Free text in a sensitive session, or any model-originated text
/// in a sensitive session, becomes [`Class::Sensitive`].
pub fn classify_source(source: EventSource, session_sensitive: bool, free_text: bool) -> Class {
    match (source, session_sensitive, free_text) {
        (_, true, true) => Class::Sensitive,
        (EventSource::Model, true, _) => Class::Sensitive,
        (EventSource::Transport, _, true) => Class::CustomerContent,
        (EventSource::Capability, _, _) => Class::CustomerContent,
        _ => Class::Operational,
    }
}

/// Whether a payload class may be hydrated into the prompt under a ceiling.
///
/// Hydration never upgrades class — only payloads at or below the ceiling
/// resolve to values; higher classes stay as refs or tombstones.
pub fn may_hydrate(class: Class, ceiling: Class) -> bool {
    !class.exceeds(ceiling)
}

/// Whether reducing class from `from` to `to` is permitted.
///
/// Downgrade is allowed only when `trusted` is true and `to <= from`. Untrusted
/// or upward moves are refused — the model cannot redact its way into seeing
/// data it should not.
pub fn trusted_redaction_only(from: Class, to: Class, trusted: bool) -> bool {
    trusted && to <= from
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn req(mutating: bool, pc: FlowLabel) -> DispatchRequest {
        DispatchRequest {
            effect: EffectId::new(
                SessionId::from_raw(1),
                EpochId::INITIAL,
                Seq::from_raw(1),
                EffectPath::root(0),
            ),
            capability: CapabilityId::StartAmendment,
            args: serde_json::json!({}),
            initiator_is_model: true,
            nested: true,
            pc_label: pc,
            arg_label: FlowLabel::operational_trusted(),
            classification_ceiling: Class::Sensitive,
            mutating,
            block: BlockIndex::from_raw(0),
        }
    }

    #[test]
    fn implicit_flow_refusal_r14() {
        let decl = CapabilityDecl {
            id: CapabilityId::StartAmendment,
            behavior: Behavior::Tool,
            initiator: Initiator::Model,
            mutating: true,
            backgroundable: false,
            trust: Trust::Trusted,
            classification: Class::Sensitive,
            composable: true,
            approval: Approval::Refuse,
            egress: false,
            scope: None,
            serial: None,
            max_per_response: None,
            device: None,
            read_back: None,
        };
        let pc = FlowLabel {
            class: Class::CustomerContent,
            trust: Trust::Untrusted,
        };
        assert_eq!(
            authorize_dispatch(
                &decl,
                &req(true, pc),
                false,
                &Policy::default(),
                &Registry::new()
            ),
            Decision::RefuseUntrustedControl
        );
    }

    /// A request that understates itself cannot skip the untrusted-control
    /// check.
    ///
    /// The reducer re-derives `mutating` from its own hardcoded id list rather
    /// than from the registry, and that list has already drifted — `FileSummary`
    /// is declared `mutating(true)` by its pack and is absent from it. Reading
    /// the declaration here means a drifted or hostile producer costs
    /// correctness somewhere else, not this refusal.
    #[test]
    fn the_declaration_decides_mutating_not_the_request() {
        let mut decl = CapabilityDecl::new(CapabilityId::StartAmendment);
        decl.mutating = true;
        let pc = FlowLabel {
            class: Class::Operational,
            trust: Trust::Untrusted,
        };

        // The request claims it does not mutate. The declaration says otherwise.
        let understated = req(false, pc);
        assert_eq!(
            authorize_dispatch(
                &decl,
                &understated,
                false,
                &Policy::default(),
                &Registry::new()
            ),
            Decision::RefuseUntrustedControl
        );

        // And the inverse: a non-mutating capability is not dragged into the
        // rule by a request that overstates itself.
        let read_only = CapabilityDecl::new(CapabilityId::SearchHelp);
        let mut overstated = req(true, pc);
        overstated.capability = CapabilityId::SearchHelp;
        assert_eq!(
            authorize_dispatch(
                &read_only,
                &overstated,
                false,
                &Policy::default(),
                &Registry::new()
            ),
            Decision::Allow
        );
    }

    /// Initiation clears the untrusted-control rule; arguments never do.
    ///
    /// The rule guards one thing: the model acting as a confused deputy for
    /// text it read. A principal's invoke is outside it by construction, since
    /// a human decided the call should happen. A scope bind was tried here
    /// first and could not carry the weight — it fixed which object a mutation
    /// touched and left the injection free to decide there was one.
    #[test]
    fn only_a_principal_may_mutate_from_a_tainted_session() {
        let mut decl = CapabilityDecl::new(CapabilityId::StartAmendment);
        decl.mutating = true;
        decl.initiator = Initiator::Either;
        let tainted = FlowLabel {
            class: Class::Operational,
            trust: Trust::Untrusted,
        };

        let by_model = req(true, tainted);
        assert!(by_model.initiator_is_model);
        assert_eq!(
            authorize_dispatch(
                &decl,
                &by_model,
                false,
                &Policy::default(),
                &Registry::new()
            ),
            Decision::RefuseUntrustedControl
        );

        let mut by_principal = req(true, tainted);
        by_principal.initiator_is_model = false;
        assert_eq!(
            authorize_dispatch(
                &decl,
                &by_principal,
                false,
                &Policy::default(),
                &Registry::new()
            ),
            Decision::Allow,
            "a human chose this call, so the deputy rule does not apply"
        );
    }

    /// The rule keys on the declaration composing, not on the name
    /// `run_code`: a root's own program-runner is inspected the same way, and
    /// a bare declaration under that name is not.
    #[test]
    fn model_cannot_write_quality() {
        let mut d = CapabilityDecl::new(CapabilityId::RunCode);
        d.behavior = Behavior::Composes;
        d.composable = true;
        let mut r = req(false, FlowLabel::operational_trusted());
        r.capability = CapabilityId::RunCode;
        r.args = serde_json::json!({"capability":"quality_signal"});
        assert_eq!(
            authorize_dispatch(&d, &r, false, &Policy::default(), &Registry::new()),
            Decision::RefuseModelQualityWrite
        );
        let mine = CapabilityId::new("run_script").unwrap();
        let mut own = CapabilityDecl::new(mine);
        own.behavior = Behavior::Composes;
        r.capability = mine;
        assert_eq!(
            authorize_dispatch(&own, &r, false, &Policy::default(), &Registry::new()),
            Decision::RefuseModelQualityWrite,
            "a root's composing capability is held to the same rule"
        );
        let plain = CapabilityDecl::new(CapabilityId::RunCode);
        r.capability = CapabilityId::RunCode;
        assert_eq!(
            authorize_dispatch(&plain, &r, false, &Policy::default(), &Registry::new()),
            Decision::Allow,
            "and the name alone means nothing: an ordinary tool's args are its own"
        );
    }

    #[test]
    fn sensitive_ingress_class() {
        assert_eq!(
            classify_source(EventSource::Transport, true, true),
            Class::Sensitive
        );
        assert_eq!(
            classify_source(EventSource::Model, true, true),
            Class::Sensitive
        );
        assert_eq!(
            classify_source(EventSource::Transport, false, true),
            Class::CustomerContent
        );
        assert_eq!(
            classify_source(EventSource::Capability, false, false),
            Class::CustomerContent
        );
        assert_eq!(
            classify_source(EventSource::System, false, false),
            Class::Operational
        );
        assert!(may_hydrate(Class::Operational, Class::Sensitive));
        assert!(!may_hydrate(Class::Sensitive, Class::Operational));
        assert!(trusted_redaction_only(
            Class::Sensitive,
            Class::Operational,
            true
        ));
        assert!(!trusted_redaction_only(
            Class::Operational,
            Class::Sensitive,
            true
        ));
    }

    #[test]
    fn remaining_authorize_decisions() {
        let empty = Registry::new();
        let mut decl = CapabilityDecl::new(CapabilityId::Search);
        decl.initiator = Initiator::Principal;
        let mut r = req(false, FlowLabel::operational_trusted());
        r.capability = CapabilityId::Search;
        r.initiator_is_model = true;
        r.nested = false;
        assert_eq!(
            authorize_dispatch(&decl, &r, false, &Policy::default(), &empty),
            Decision::RefuseInitiator
        );
        r.initiator_is_model = false;
        decl.initiator = Initiator::Model;
        assert_eq!(
            authorize_dispatch(&decl, &r, false, &Policy::default(), &empty),
            Decision::RefuseInitiator
        );
        assert_eq!(
            authorize_dispatch(&decl, &r, true, &Policy::default(), &empty),
            Decision::RefuseRevoked
        );
        decl.initiator = Initiator::Either;
        decl.composable = false;
        r.initiator_is_model = true;
        r.nested = true;
        assert_eq!(
            authorize_dispatch(&decl, &r, false, &Policy::default(), &empty),
            Decision::RefuseInitiator
        );
        let mut eval = req(false, FlowLabel::operational_trusted());
        eval.capability = CapabilityId::RunCode;
        eval.args = serde_json::json!({"capability":"eval"});
        let mut run = CapabilityDecl::new(CapabilityId::RunCode);
        run.behavior = Behavior::Composes;
        run.composable = true;
        assert_eq!(
            authorize_dispatch(&run, &eval, false, &Policy::default(), &empty),
            Decision::RefuseModelQualityWrite
        );
    }

    fn top(mutating: bool, pc: FlowLabel) -> DispatchRequest {
        DispatchRequest {
            nested: false,
            ..req(mutating, pc)
        }
    }

    fn gated(approval: Approval) -> CapabilityDecl {
        CapabilityDecl {
            initiator: Initiator::Either,
            mutating: true,
            approval,
            ..CapabilityDecl::new(CapabilityId::StartAmendment)
        }
    }

    fn tainted() -> FlowLabel {
        FlowLabel::new(Class::Operational, Trust::Untrusted)
    }

    #[test]
    fn egress_meets_the_untrusted_control_rule() {
        let empty = Registry::new();
        let fetch = CapabilityDecl {
            egress: true,
            ..CapabilityDecl::new(CapabilityId::StartAmendment)
        };
        assert_eq!(
            authorize_dispatch(
                &fetch,
                &top(false, tainted()),
                false,
                &Policy::default(),
                &empty
            ),
            Decision::RefuseUntrustedControl
        );
        assert_eq!(
            authorize_dispatch(
                &fetch,
                &top(false, FlowLabel::operational_trusted()),
                false,
                &Policy::default(),
                &empty
            ),
            Decision::Allow
        );
    }

    fn scoped(approval: Approval) -> CapabilityDecl {
        CapabilityDecl {
            scope: Some(ScopeRule::Entity {
                kind: vec![],
                record: vec![ArgPointer::parse("id").unwrap()],
            }),
            ..gated(approval)
        }
    }

    fn clean() -> FlowLabel {
        FlowLabel::operational_trusted()
    }

    #[test]
    fn a_scoped_model_call_asks_in_a_clean_session() {
        let empty = Registry::new();
        assert_eq!(
            gate_dispatch(
                &scoped(Approval::AskOrAuto),
                &top(true, clean()),
                false,
                &Policy::default(),
                &empty
            ),
            Gate::Ask(Approval::AskOrAuto)
        );
        assert_eq!(
            gate_dispatch(
                &scoped(Approval::Ask),
                &top(true, tainted()),
                false,
                &Policy::default(),
                &empty
            ),
            Gate::Ask(Approval::Ask)
        );
    }

    #[test]
    fn a_scoped_call_under_refuse_refuses_in_a_clean_session() {
        let policy = Policy {
            approval: HashMap::from([(CapabilityId::StartAmendment, Approval::Refuse)]),
            ..Policy::default()
        };
        let gate = gate_dispatch(
            &scoped(Approval::AskOrAuto),
            &top(true, clean()),
            false,
            &policy,
            &Registry::new(),
        );
        assert_eq!(gate, Gate::Refuse(Decision::RefuseUngranted));
        assert_eq!(
            Decision::RefuseUngranted.why(),
            "refused: this call needs the user's approval for its target, and it cannot be asked \
             for here — approval is off for this tool, or the call is inside a program. \
             Retrying will not change it; called directly, it may be asked."
        );
    }

    #[test]
    fn a_nested_or_principal_scoped_call_is_never_asked() {
        let empty = Registry::new();
        let decl = scoped(Approval::AskOrAuto);
        assert_eq!(
            gate_dispatch(
                &decl,
                &req(true, clean()),
                false,
                &Policy::default(),
                &empty
            ),
            Gate::Refuse(Decision::RefuseUngranted),
            "a program cannot be paused for a question"
        );
        let chosen = DispatchRequest {
            initiator_is_model: false,
            ..top(true, tainted())
        };
        assert_eq!(
            gate_dispatch(&decl, &chosen, false, &Policy::default(), &empty),
            Gate::Allow
        );
    }

    #[test]
    fn an_unscoped_call_keeps_the_approval_gate_rule() {
        assert_eq!(
            gate_dispatch(
                &gated(Approval::AskOrAuto),
                &top(true, clean()),
                false,
                &Policy::default(),
                &Registry::new()
            ),
            Gate::Allow
        );
    }

    #[test]
    fn the_ceiling_is_tool_unless_narrowed_and_call_under_ask() {
        let decl = scoped(Approval::AskOrAuto);
        assert_eq!(Policy::default().ceiling(&decl), GrantLevel::Tool);
        assert_eq!(
            Policy::default().ceiling(&scoped(Approval::Ask)),
            GrantLevel::Call
        );
        let narrowed = Policy {
            grant_ceiling: HashMap::from([(CapabilityId::StartAmendment, GrantLevel::Record)]),
            ..Policy::default()
        };
        assert_eq!(narrowed.ceiling(&decl), GrantLevel::Record);
    }

    #[test]
    fn a_declaration_that_refuses_still_refuses() {
        let gate = gate_dispatch(
            &gated(Approval::Refuse),
            &top(true, tainted()),
            false,
            &Policy::default(),
            &Registry::new(),
        );
        assert_eq!(gate, Gate::Refuse(Decision::RefuseUntrustedControl));
    }

    #[test]
    fn a_declaration_that_asks_is_asked() {
        let gate = gate_dispatch(
            &gated(Approval::Ask),
            &top(true, tainted()),
            false,
            &Policy::default(),
            &Registry::new(),
        );
        assert_eq!(gate, Gate::Ask(Approval::Ask));
    }

    #[test]
    fn a_trusted_session_is_not_asked() {
        let pc = FlowLabel::operational_trusted();
        let gate = gate_dispatch(
            &gated(Approval::Ask),
            &top(true, pc),
            false,
            &Policy::default(),
            &Registry::new(),
        );
        assert_eq!(gate, Gate::Allow);
    }

    #[test]
    fn config_narrows_and_never_widens() {
        let empty = Registry::new();
        let mut policy = Policy::default();
        policy
            .approval
            .insert(CapabilityId::StartAmendment, Approval::Ask);
        assert_eq!(
            gate_dispatch(
                &gated(Approval::AskOrAuto),
                &top(true, tainted()),
                false,
                &policy,
                &empty
            ),
            Gate::Ask(Approval::Ask)
        );

        policy
            .approval
            .insert(CapabilityId::StartAmendment, Approval::Refuse);
        assert_eq!(
            gate_dispatch(
                &gated(Approval::AskOrAuto),
                &top(true, tainted()),
                false,
                &policy,
                &empty
            ),
            Gate::Refuse(Decision::RefuseUntrustedControl)
        );

        policy
            .approval
            .insert(CapabilityId::StartAmendment, Approval::AskOrAuto);
        assert_eq!(
            gate_dispatch(
                &gated(Approval::Ask),
                &top(true, tainted()),
                false,
                &policy,
                &empty
            ),
            Gate::Ask(Approval::Ask),
            "an override wider than the declaration is clipped to it"
        );
    }

    #[test]
    fn a_sub_agent_is_never_asked() {
        let gate = gate_dispatch(
            &gated(Approval::Ask),
            &req(true, tainted()),
            false,
            &Policy::default(),
            &Registry::new(),
        );
        assert_eq!(gate, Gate::Refuse(Decision::RefuseUntrustedControl));
    }

    #[test]
    fn a_call_the_principal_could_not_make_is_not_asked() {
        let pc = FlowLabel::new(Class::CustomerContent, Trust::Untrusted);
        let gate = gate_dispatch(
            &gated(Approval::Ask),
            &top(true, pc),
            false,
            &Policy::default(),
            &Registry::new(),
        );
        assert_eq!(gate, Gate::Refuse(Decision::RefuseClass));
    }

    #[test]
    fn read_back_write_exempt_only_when_reader_is_registered_untrusted_read() {
        use crate::capabilities::DeclBuilder;

        let read_id = CapabilityId::new("board_read").unwrap();
        let note_id = CapabilityId::new("board_note").unwrap();

        let note = CapabilityDecl {
            mutating: true,
            read_back: Some(read_id),
            ..CapabilityDecl::new(note_id)
        };
        let mut call = top(true, tainted());
        call.capability = note_id;

        // Valid untrusted read registered -> Allow.
        let mut valid = Registry::new();
        valid
            .register(DeclBuilder::new(read_id).trust(Trust::Untrusted))
            .unwrap();
        assert!(!valid.meets_untrusted_control(&note));
        assert_eq!(
            authorize_dispatch(&note, &call, false, &Policy::default(), &valid),
            Decision::Allow
        );

        // Unregistered reader -> RefuseUntrustedControl (fail closed).
        let empty = Registry::new();
        assert!(empty.meets_untrusted_control(&note));
        assert_eq!(
            authorize_dispatch(&note, &call, false, &Policy::default(), &empty),
            Decision::RefuseUntrustedControl
        );

        // Reader declared trusted -> RefuseUntrustedControl.
        let mut trusted_reader = Registry::new();
        trusted_reader
            .register(DeclBuilder::new(read_id).trust(Trust::Trusted))
            .unwrap();
        assert!(trusted_reader.meets_untrusted_control(&note));
        assert_eq!(
            authorize_dispatch(&note, &call, false, &Policy::default(), &trusted_reader),
            Decision::RefuseUntrustedControl
        );

        // Reader declared mutating -> RefuseUntrustedControl.
        let mut mutating_reader = Registry::new();
        mutating_reader
            .register(
                DeclBuilder::new(read_id)
                    .mutating(true)
                    .trust(Trust::Untrusted),
            )
            .unwrap();
        assert!(mutating_reader.meets_untrusted_control(&note));
        assert_eq!(
            authorize_dispatch(&note, &call, false, &Policy::default(), &mutating_reader),
            Decision::RefuseUntrustedControl
        );

        // Reader declared egress -> RefuseUntrustedControl.
        let mut egress_reader = Registry::new();
        egress_reader
            .register(
                DeclBuilder::new(read_id)
                    .egress(true)
                    .trust(Trust::Untrusted),
            )
            .unwrap();
        assert!(egress_reader.meets_untrusted_control(&note));
        assert_eq!(
            authorize_dispatch(&note, &call, false, &Policy::default(), &egress_reader),
            Decision::RefuseUntrustedControl
        );

        // Egress writer with valid read_back still meets untrusted control.
        let egress_note = CapabilityDecl {
            egress: true,
            ..note.clone()
        };
        assert!(valid.meets_untrusted_control(&egress_note));
        assert_eq!(
            authorize_dispatch(&egress_note, &call, false, &Policy::default(), &valid),
            Decision::RefuseUntrustedControl
        );
    }

    #[test]
    fn read_back_write_nested_composability_and_scope_unchanged() {
        use crate::capabilities::DeclBuilder;

        let read_id = CapabilityId::new("board_read").unwrap();
        let note_id = CapabilityId::new("board_note").unwrap();
        let mut registry = Registry::new();
        registry
            .register(DeclBuilder::new(read_id).trust(Trust::Untrusted))
            .unwrap();

        // Non-composable read-back write is refused when nested.
        let non_composable = CapabilityDecl {
            mutating: true,
            composable: false,
            read_back: Some(read_id),
            ..CapabilityDecl::new(note_id)
        };
        let mut nested = req(true, tainted());
        nested.capability = note_id;
        assert_eq!(
            authorize_dispatch(
                &non_composable,
                &nested,
                false,
                &Policy::default(),
                &registry
            ),
            Decision::RefuseInitiator
        );

        // Composable read-back write is allowed when nested.
        let composable = CapabilityDecl {
            composable: true,
            ..non_composable
        };
        assert_eq!(
            authorize_dispatch(&composable, &nested, false, &Policy::default(), &registry),
            Decision::Allow
        );

        // Scoped read-back write still asks at top level.
        let scoped_note = CapabilityDecl {
            read_back: Some(read_id),
            ..scoped(Approval::AskOrAuto)
        };
        assert_eq!(
            gate_dispatch(
                &scoped_note,
                &top(true, tainted()),
                false,
                &Policy::default(),
                &registry
            ),
            Gate::Ask(Approval::AskOrAuto)
        );
    }
}
