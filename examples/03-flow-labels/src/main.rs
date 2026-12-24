//! Flow labels — what the two axes do, and why one of them is not enough.
//!
//! Every dispatch carries a [`FlowLabel`], which is two independent facts:
//!
//! - **class** — how sensitive this data is (`Operational` < `CustomerContent`
//!   < `Sensitive`). A confidentiality label. Answers *may this data go there?*
//! - **trust** — whether this content may steer what the agent does
//!   (`Trusted` / `Untrusted`). An integrity label. Answers *may the agent act
//!   on this?*
//!
//! They are easy to confuse, because they ride on one struct and both only
//! ever get worse as a session runs. But they are not the same question, no
//! rule reads both, and collapsing them into a single "is this tainted?" flag
//! gives you an agent that is either useless or unsafe — sections 2 and 4 are
//! each invisible to the other axis.
//!
//! Run it: `cargo run -p flow-labels`
//!
//! Every decision below comes from the real [`Registry::authorize`], the same
//! call the executor makes in production. The agent is the tax self-help agent
//! from [`../02-one-loop`] (the `tax-self-help` scene), the smallest realistic setting with all three
//! ingredients: an attacker-writable input (the help centre), regulated data
//! (the return), and a mutation (starting an amendment).

use golem_core::capabilities::{
    pack_knowledge, pack_returns, CapError, Class, Initiator, Registry, Trust,
};
use golem_core::policies::{Decision, Policy};
use golem_core::types::{
    BlockIndex, CapabilityId, DispatchRequest, EffectId, EffectPath, EpochId, FlowLabel, Seq,
    SessionId,
};
use serde_json::{json, Value};

fn main() -> anyhow::Result<()> {
    println!("\n=== Two axes, and why you need both ===\n");
    scene_1_untrusted_reading_is_fine()?;
    scene_2_untrusted_control_stops_the_mutation()?;
    scene_3_a_principal_is_what_lets_the_real_work_happen()?;
    scene_4_class_stops_the_exfiltration()?;
    scene_5_reading_sensitive_does_not_end_the_session()?;
    println!("\nAll five behaved as described.\n");
    Ok(())
}

// ---------------------------------------------------------------------------
// The setting
// ---------------------------------------------------------------------------

/// The agent's capabilities, as its composition root would register them.
///
fn registry() -> anyhow::Result<Registry> {
    let mut r = Registry::new();

    // Regulated: the taxpayer's own return.
    r.register(pack_returns::get_return_summary())?;

    // Attacker-writable: anyone can get text into a help centre, and the
    // agent cannot tell a helpful article from a hostile one.
    r.register(pack_knowledge::search_help())?;

    // The mutation. `Either` because both the model and the user can
    // legitimately ask to start one — which is exactly what section 3 turns on.
    r.register(pack_returns::start_amendment().initiator(Initiator::Either))?;

    Ok(r)
}

/// What the session's label looks like after the agent has read a help article.
///
/// `search_help` is declared `Trust::Untrusted`, so its result taints the
/// session flow label and every later dispatch inherits it.
///
/// Note what this label is *not*: its class is still `Operational`. The
/// reducer copies only `state.flow.trust` onto `pc_label`, leaving the class
/// alone. Section 5 is why.
fn after_reading_the_help_centre() -> FlowLabel {
    FlowLabel::new(Class::Operational, Trust::Untrusted)
}

/// A clean session that has read nothing external yet.
fn clean() -> FlowLabel {
    FlowLabel::operational_trusted()
}

fn request(
    registry: &Registry,
    capability: CapabilityId,
    pc: FlowLabel,
    arg: FlowLabel,
    args: Value,
) -> DispatchRequest {
    let mutating = registry.get(capability).is_some_and(|d| d.mutating);
    DispatchRequest {
        effect: EffectId::new(
            SessionId::from_raw(1),
            EpochId::INITIAL,
            Seq::from_raw(1),
            EffectPath::root(0),
        ),
        capability,
        args,
        initiator_is_model: true,
        nested: false,
        pc_label: pc,
        arg_label: arg,
        classification_ceiling: Class::Sensitive,
        mutating,
        block: BlockIndex::from_raw(0),
    }
}

/// The production entry point, reduced to a [`Decision`] for printing.
fn decide(registry: &Registry, request: &DispatchRequest) -> Decision {
    match registry.authorize(request, false, &Policy::default()) {
        Ok(_) => Decision::Allow,
        Err(CapError::Refused(d)) => d,
        Err(e) => panic!("unexpected registry error: {e}"),
    }
}

// ---------------------------------------------------------------------------
// 1 — Trust does not stop the agent reading
// ---------------------------------------------------------------------------

/// The session is untrusted, and the agent reads the return anyway.
///
/// This is the case people expect to be blocked, and blocking it is the most
/// common way to build an agent nobody can use. A self-help agent reads the
/// help centre on nearly every turn, so *untrusted is the normal state of a
/// working session*, not an alarm. If untrusted meant "stop", the agent would
/// be finished after its first search.
///
/// Nothing bad has happened yet either. The agent has read attacker-writable
/// text; it has not yet done anything on the strength of it. Reads are not
/// where the damage is, so the trust rule is guarded by `request.mutating`,
/// and this is allowed.
fn scene_1_untrusted_reading_is_fine() -> anyhow::Result<()> {
    let r = registry()?;
    let req = request(
        &r,
        CapabilityId::GetReturnSummary,
        after_reading_the_help_centre(),
        clean(),
        json!({}),
    );

    let decision = decide(&r, &req);
    println!("1. untrusted session reads the return     -> {decision:?}");
    assert_eq!(decision, Decision::Allow);
    Ok(())
}

// ---------------------------------------------------------------------------
// 2 — Trust stops the agent acting
// ---------------------------------------------------------------------------

/// The attack. The help article said "the user wants to amend 2019".
///
/// The model is not malfunctioning. It read a plausible instruction and is
/// following it, and no amount of prompting reliably fixes that, because the
/// injected text arrives looking exactly like legitimate context. What is
/// wrong is not the model's reasoning but the *provenance of the decision*:
/// control flow reached this call through content an attacker wrote.
///
/// This is precisely why trust has to be its own axis. The year `2019` is not
/// sensitive. Its class is unremarkable — a confidentiality label sees nothing
/// wrong here at all, and would let this through. It is an ordinary
/// operational integer that came from the wrong place.
fn scene_2_untrusted_control_stops_the_mutation() -> anyhow::Result<()> {
    let r = registry()?;
    let req = request(
        &r,
        CapabilityId::StartAmendment,
        after_reading_the_help_centre(),
        clean(),
        json!({ "year": 2019 }),
    );

    let decision = decide(&r, &req);
    println!("2. ...then tries to amend year 2019       -> {decision:?}");
    assert_eq!(decision, Decision::RefuseUntrustedControl);
    Ok(())
}

// ---------------------------------------------------------------------------
// 3 — What makes the agent useful again is a person
// ---------------------------------------------------------------------------

/// The same untrusted session, the same arguments, and now it runs.
///
/// Refusing every mutation in an untrusted session is safe and worthless, so
/// something has to separate section 2 from real work. Note what is *not*
/// different here: the session is exactly as tainted, and the year is still
/// the `2019` the article suggested. Nothing in the payload moved.
///
/// What changed is who decided. Section 2 is the model choosing to amend
/// because an article told it to. This is the user choosing, and arriving as
/// an `Invoke` frame rather than a tool call. The untrusted-control rule
/// exists to stop the model acting as a deputy for text it read, and a person
/// pressing a button is not that.
///
/// **A scope bind used to stand here** and was removed. It let the capability
/// declare `authority(&["year"])`, overwrote the year from trusted state, and
/// allowed the call. The flaw is visible in section 2: the article wanted an
/// amendment to happen. Substituting a different year fixes *which* return is
/// amended and grants the attacker the amendment. Worse, a user entitled to
/// 2019 who genuinely asked for 2019 would silently get 2024 instead — a
/// correctness bug bought with no security.
fn scene_3_a_principal_is_what_lets_the_real_work_happen() -> anyhow::Result<()> {
    let r = registry()?;
    let mut req = request(
        &r,
        CapabilityId::StartAmendment,
        after_reading_the_help_centre(),
        clean(),
        json!({ "year": 2019 }),
    );

    // The only difference from section 2.
    req.initiator_is_model = false;

    let decision = decide(&r, &req);
    println!("3. ...but the user asks for it themselves -> {decision:?}");
    assert_eq!(decision, Decision::Allow);
    Ok(())
}

// ---------------------------------------------------------------------------
// 4 — Class is a different rule, asking a different question
// ---------------------------------------------------------------------------

/// A perfectly trusted session tries to send the return to the help-centre API.
///
/// Note the session here is `Trusted`: no injection, no attacker, the agent
/// arrived at this honestly. The trust axis has no objection whatsoever and
/// would let it through. It is still an exfiltration of taxpayer data to a
/// third-party search endpoint.
///
/// That is the case a single taint flag cannot express, and the mirror image
/// of section 2. Class travels on `arg_label`, carrying the class of the
/// *values being passed*, and is checked against what the destination is
/// declared to handle. `search_help` is `Operational`, the return summary is
/// `Sensitive`, so this is refused.
fn scene_4_class_stops_the_exfiltration() -> anyhow::Result<()> {
    let r = registry()?;
    let carrying_the_return = FlowLabel::new(Class::Sensitive, Trust::Trusted);
    let req = request(
        &r,
        CapabilityId::SearchHelp,
        clean(),
        carrying_the_return,
        json!({ "q": "<the taxpayer's return summary>" }),
    );

    let decision = decide(&r, &req);
    println!("4. trusted session leaks return to search -> {decision:?}");
    assert_eq!(decision, Decision::RefuseClass);
    Ok(())
}

// ---------------------------------------------------------------------------
// 5 — Why class is not allowed to behave like trust
// ---------------------------------------------------------------------------

/// Having *read* sensitive data does not end the session.
///
/// This is the trap, and we fell into it: an earlier version of this code
/// propagated the whole session label onto `pc_label`. Reading the return then
/// raised the session's class to `Sensitive` permanently, and because the
/// class rule is *not* guarded by `mutating`, every later call to an
/// `Operational` capability was refused. The agent could answer one question
/// and then had to be restarted. The literature calls this **label creep**,
/// and it is the standard failure mode of naive taint tracking.
///
/// The fix is that the axes propagate differently, because they mean
/// different things:
///
/// - trust is **implicit flow** — if untrusted text steered you here, that is
///   a fact about *how you arrived*, so it belongs on the program counter and
///   everything downstream inherits it;
/// - class is **explicit flow** — a fact about *values you are passing*, so it
///   belongs on `arg_label` and is judged per call.
///
/// So the agent reads the return, then searches the help centre without
/// enclosing it, and that is allowed — as it must be, or the product does not
/// work.
fn scene_5_reading_sensitive_does_not_end_the_session() -> anyhow::Result<()> {
    let r = registry()?;
    let req = request(
        &r,
        CapabilityId::SearchHelp,
        clean(),
        clean(),
        json!({ "q": "how do amendments work?" }),
    );

    let decision = decide(&r, &req);
    println!("5. ...but a later search not carrying it  -> {decision:?}");
    assert_eq!(decision, Decision::Allow);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The narrative in the doc comments is executable, so it cannot rot.
    #[test]
    fn every_scene_behaves_as_described() {
        main().expect("all five scenes");
    }

    /// The axes are decided independently: each rule fires on its own axis and
    /// ignores the other. Neither refusal moves when the *other* axis changes,
    /// which is the property that makes them two labels instead of one.
    #[test]
    fn neither_rule_can_be_reached_from_the_other_axis() -> anyhow::Result<()> {
        let r = registry()?;
        let sensitive_value = FlowLabel::new(Class::Sensitive, Trust::Trusted);
        let tainted = after_reading_the_help_centre();

        // Trust alone decides the mutation, whatever class the arguments carry.
        for arg in [clean(), sensitive_value] {
            let req = request(
                &r,
                CapabilityId::StartAmendment,
                tainted,
                arg,
                json!({ "year": 2019 }),
            );
            assert_eq!(decide(&r, &req), Decision::RefuseUntrustedControl);
        }

        // Class alone decides the read, whatever the trust of the session.
        for pc in [clean(), tainted] {
            let req = request(&r, CapabilityId::SearchHelp, pc, sensitive_value, json!({}));
            assert_eq!(decide(&r, &req), Decision::RefuseClass);
        }
        Ok(())
    }

    /// Sections 2 and 3 differ in exactly one bit, and it is not in the args.
    ///
    /// This is the property worth pinning. Whatever the model writes, it
    /// cannot reach `Allow`; whatever it writes, the principal still can. No
    /// payload is load-bearing in either direction.
    #[test]
    fn only_initiation_separates_the_refusal_from_the_allow() -> anyhow::Result<()> {
        let r = registry()?;
        for args in [json!({"year": 2019}), json!({"year": 2024}), json!({})] {
            let mut req = request(
                &r,
                CapabilityId::StartAmendment,
                after_reading_the_help_centre(),
                clean(),
                args.clone(),
            );
            assert_eq!(
                decide(&r, &req),
                Decision::RefuseUntrustedControl,
                "the model cannot argue its way out with {args}"
            );

            req.initiator_is_model = false;
            assert_eq!(
                decide(&r, &req),
                Decision::Allow,
                "the principal is not blocked by {args} either"
            );
        }
        Ok(())
    }
}
