//! Loading one authored skill into the turn, as a capability.
//!
//! The operator-pinned half of skills writes a body into a prompt layer and
//! advances the epoch. This is the other half: the model reads a description,
//! decides the skill applies, and asks for the body, which comes back as an
//! ordinary tool result — journalled, dynamic, and late in the window, which
//! is where an instruction is used most reliably.
//!
//! # Why the declaration says trusted
//!
//! [`pack_context::load_skill`](super::pack_context::load_skill) declares
//! [`Trust::Trusted`], and that is load-bearing rather than lax. The reducer
//! joins every result's trust into the session's flow label and the join is
//! monotonic, so one untrusted result taints the session for its whole life;
//! [`authorize_dispatch`](crate::policies::authorize_dispatch) then refuses
//! every later model-initiated mutation. An untrusted skill would therefore
//! mean that loading a working method makes the agent unable to write a file,
//! which would make skills and authoring mutually exclusive.
//!
//! A skill is the operator's own prose, from the same source the Prompt tab
//! pins from. A source that served arbitrary user content would need a
//! different declaration, and an adapter that cannot vouch for its contents
//! must say so.
//!
//! # What that asks of a deployment
//!
//! Trusted and [`Class::Operational`] together mean a skill body reaches the
//! model *unfenced*. [`derive`](crate::derive::derive) wraps by class, and
//! operational text is not wrapped, so there are no `«untrusted»` delimiters
//! around a skill and nothing marks it as quoted rather than asserted by the
//! harness. Whoever can write the source can therefore write the agent's
//! instructions, and — by the paragraph above — those instructions keep
//! enough trust to go on mutating files.
//!
//! So the source belongs inside the trust boundary, beside the prompt layers
//! and the binary: a reviewed directory that the serving process cannot write
//! and no session can reach. It is not a scratch folder, an upload target, or
//! anywhere a capability may author. A deployment that cannot promise that
//! wants a different declaration and an untrusted class, and should expect to
//! trade away model-initiated writes for the rest of each session.

use crate::context::{ContextError, ContextId, ContextPort};
use crate::types::*;

use super::workspace::fail;

/// The argument naming which skill to load.
pub const ARG: &str = "skill";

/// Read one skill out of `source` and answer with its body.
///
/// Owns nothing and opens nothing: every byte comes through the port, which
/// is the layer entitled to a filesystem, a table, or a service. A miss is
/// [`Outcome::Failed`] rather than an empty body, because a model handed an
/// empty string has no way to tell "there is no such skill" from "this skill
/// says nothing".
///
/// `block` is left at zero. A block index is a transcript position and this
/// crate has no transcript; the composer puts the caller's back on the way
/// out, the same way the workspace pack's results are handled.
pub fn load(
    source: &dyn ContextPort,
    args: &serde_json::Value,
    effect: &EffectId,
) -> CapabilityResult {
    let wanted = args.get(ARG).and_then(|v| v.as_str()).unwrap_or("").trim();
    if wanted.is_empty() {
        return fail(
            effect,
            CapabilityId::LoadSkill,
            "skill is required: name one of the skills you were offered",
        );
    }
    let id = ContextId::new(wanted);
    let body = match source.get(&id) {
        Ok(body) => body,
        Err(ContextError::NotFound(missing)) => {
            return fail(
                effect,
                CapabilityId::LoadSkill,
                &format!("no skill named {missing}"),
            )
        }
        Err(ContextError::Unavailable(why)) => return fail(effect, CapabilityId::LoadSkill, &why),
    };
    let body = body.trim();
    if body.is_empty() {
        return fail(
            effect,
            CapabilityId::LoadSkill,
            &format!("skill {id} has a blank body, so loading it would load nothing"),
        );
    }
    CapabilityResult {
        effect: effect.clone(),
        capability: CapabilityId::LoadSkill,
        outcome: Outcome::Ok,
        // Named, because a turn can hold two of these and an unlabelled body
        // is indistinguishable from the model's own prose once it is in the
        // window. `Operational` so `derive` leaves it unwrapped: this is an
        // instruction the operator wrote, not content a stranger did.
        payload: Payload::inline_text(&format!("skill {id}:\n{body}"), Class::Operational),
        classification: Class::Operational,
        trust: Trust::Trusted,
        subtree: None,
        block: BlockIndex::from_raw(0),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::capabilities::{
        dispatch, pack_context, pack_knowledge, pack_workspace, MemoryPort, Registry,
    };
    use crate::context::{memory_context, no_context, MemoryContext};
    use crate::policies::{authorize_dispatch, Decision, Policy};

    const BODY: &str = "Ask one question at a time. A wall of questions gets one answer.";

    fn effect() -> EffectId {
        EffectId::new(
            SessionId::from_raw(1),
            EpochId::INITIAL,
            Seq::from_raw(1),
            EffectPath::root(0),
        )
    }

    fn source() -> MemoryContext {
        let m = memory_context();
        m.offer("plan-mode", "Plan mode", "Use before writing code.", BODY);
        m
    }

    fn text(r: &CapabilityResult) -> String {
        match &r.payload {
            Payload::Inline { bytes, .. } => String::from_utf8_lossy(bytes).into_owned(),
            other => panic!("expected inline text, got {other:?}"),
        }
    }

    /// The body is what the model asked for, and it arrives whole.
    #[test]
    fn a_loaded_skill_is_the_body_the_source_holds() {
        let r = load(
            &source(),
            &serde_json::json!({ ARG: "plan-mode" }),
            &effect(),
        );
        assert_eq!(r.outcome, Outcome::Ok);
        let out = text(&r);
        assert!(out.contains(BODY), "{out}");
        assert!(
            out.contains("plan-mode"),
            "the result must name which skill it is, or a second load is \
             indistinguishable from the first: {out}"
        );
    }

    /// `Operational`, so `derive` does not wrap it in untrusted delimiters.
    ///
    /// The two axes are separate and both have to be right. Trust decides
    /// whether the session is tainted; class decides whether the text reads
    /// to the model as an instruction or as quarantined content it was handed.
    /// A skill is an instruction.
    #[test]
    fn a_loaded_skill_reads_as_instruction_rather_than_quarantined_text() {
        let r = load(
            &source(),
            &serde_json::json!({ ARG: "plan-mode" }),
            &effect(),
        );
        assert_eq!(r.classification, Class::Operational);
        assert_eq!(r.payload.class(), Class::Operational);
    }

    /// A miss is a failure that names what was missed, not an empty body.
    #[test]
    fn a_skill_the_source_does_not_have_fails_by_name() {
        let r = load(
            &source(),
            &serde_json::json!({ ARG: "no-such-skill" }),
            &effect(),
        );
        assert_eq!(r.outcome, Outcome::Failed);
        assert!(text(&r).contains("no-such-skill"), "{}", text(&r));
    }

    /// The same refusal `pin_skill` makes, for the same reason: a blank body
    /// loaded is a tool call that reported success and changed nothing.
    #[test]
    fn a_blank_body_is_refused_rather_than_loaded() {
        let m = memory_context();
        m.offer("hollow", "Hollow", "Looks real.", "   \n  ");
        let r = load(&m, &serde_json::json!({ ARG: "hollow" }), &effect());
        assert_eq!(r.outcome, Outcome::Failed);
    }

    /// Missing, blank, and wrong-typed arguments are one answer, not three
    /// panics. A confused model produces all of them.
    #[test]
    fn a_call_naming_no_skill_fails_instead_of_panicking() {
        for args in [
            serde_json::json!({}),
            serde_json::json!({ ARG: "" }),
            serde_json::json!({ ARG: "   " }),
            serde_json::json!({ ARG: 7 }),
            serde_json::json!({ "wrong_key": "plan-mode" }),
        ] {
            let r = load(&source(), &args, &effect());
            assert_eq!(r.outcome, Outcome::Failed, "args {args} did not fail");
        }
    }

    /// A source that offers nothing refuses everything, rather than the
    /// capability inventing a body for a deployment that configured no skills.
    #[test]
    fn a_source_with_nothing_in_it_serves_nothing() {
        let r = load(
            &no_context(),
            &serde_json::json!({ ARG: "plan-mode" }),
            &effect(),
        );
        assert_eq!(r.outcome, Outcome::Failed);
    }

    /// The declaration is the fact the rest of the harness reads. Asserted on
    /// the declaration itself as well as through a dispatch, because a future
    /// edit that drops `.trust(Trust::Trusted)` would still pass the dispatch
    /// test on `DeclBuilder`'s default and fail here for a clear reason.
    #[test]
    fn the_declaration_is_trusted_and_reads_rather_than_writes() {
        let mut r = Registry::new();
        r.register(pack_context::load_skill()).unwrap();
        let decl = r.get(CapabilityId::LoadSkill).unwrap();

        assert_eq!(decl.trust, Trust::Trusted);
        assert_eq!(decl.classification, Class::Operational);
        assert!(!decl.mutating, "loading a skill changes nothing outside");
        assert_eq!(decl.initiator, Initiator::Model);
    }

    /// The row spec §10 calls the most embarrassing to regress.
    ///
    /// Both halves of it, and the contrast is what makes it mean something:
    /// the same session, the same patch, one preceded by a skill load and one
    /// by a doc search. `search_docs` is declared untrusted because a stranger
    /// wrote the article; the skill is the operator's own prose. If the skill's
    /// declaration ever drifts to untrusted, the first assertion below becomes
    /// the second and an agent that reads a method can never write again.
    #[test]
    fn loading_a_skill_leaves_the_session_able_to_patch_and_a_doc_search_does_not() {
        let mut registry = Registry::new();
        registry.register(pack_context::load_skill()).unwrap();
        registry.register(pack_knowledge::search_docs()).unwrap();
        registry.register(pack_workspace::apply_patch()).unwrap();

        let after = |id: CapabilityId| -> Decision {
            let result = run(&registry, id);
            // Exactly what the reducer does with a returned result.
            let flow = FlowLabel::operational_trusted()
                .join(FlowLabel::new(result.classification, result.trust));
            let decl = registry.get(CapabilityId::ApplyPatch).unwrap();
            let mut patch = request(CapabilityId::ApplyPatch);
            patch.mutating = true;
            patch.pc_label = flow;
            authorize_dispatch(decl, &patch, false, &Policy::default(), &registry)
        };

        assert_eq!(
            after(CapabilityId::LoadSkill),
            Decision::Allow,
            "a loaded skill tainted the session, which makes skills and \
             authoring mutually exclusive"
        );
        assert_eq!(
            after(CapabilityId::SearchDocs),
            Decision::RefuseUntrustedControl,
            "the contrast is gone: nothing taints, so the first half proves \
             nothing about the declaration"
        );
    }

    fn request(capability: CapabilityId) -> DispatchRequest {
        DispatchRequest {
            effect: effect(),
            capability,
            args: serde_json::json!({}),
            initiator_is_model: true,
            nested: false,
            pc_label: FlowLabel::operational_trusted(),
            arg_label: FlowLabel::operational_trusted(),
            classification_ceiling: Class::Sensitive,
            mutating: false,
            block: BlockIndex::from_raw(0),
        }
    }

    /// Through `dispatch`, so the labels are the declaration's rather than
    /// the double's — which is the whole reason the stamp exists.
    fn run(registry: &Registry, id: CapabilityId) -> CapabilityResult {
        let scope = TrustedScope::resolve(
            TenantId::from_raw(1),
            SubjectId::from_raw(1),
            SessionId::from_raw(1),
            Vec::new(),
            0,
        );
        match dispatch(
            &MemoryPort,
            registry,
            &request(id),
            &scope,
            false,
            &Policy::default(),
        ) {
            Ok(result) => result,
            Err(e) => panic!("expected an allowed dispatch of {id:?}, got {e}"),
        }
    }
}
