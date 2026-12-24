use golem::capabilities::{
    ask_user, pack_issues, pack_knowledge, pack_returns, pack_workspace, Class, DeclBuilder,
    Initiator, Trust,
};
use golem::session::tools::{AsyncCall, Tools};
use golem::types::{CapabilityResult, Outcome, Payload};

/// Sensitive capabilities belong on `add_sensitive`; scenes here do not call these.
pub fn sensitive_stub(
    tools: &mut Tools,
    decl: DeclBuilder,
    text: &'static str,
) -> anyhow::Result<()> {
    tools
        .add_sensitive(decl, move |call: AsyncCall| async move {
            CapabilityResult {
                effect: call.request.effect,
                capability: call.request.capability,
                outcome: Outcome::Ok,
                payload: Payload::inline_text(text, Class::Sensitive),
                classification: Class::Sensitive,
                trust: Trust::Trusted,
                subtree: None,
                block: call.request.block,
            }
        })
        .map_err(anyhow::Error::msg)
}

/// A tool that answers `text`: the declaration is the point, not the work.
pub fn stub(tools: &mut Tools, decl: DeclBuilder, text: &'static str) -> anyhow::Result<()> {
    tools
        .add_declared(decl, move |call: AsyncCall| async move {
            CapabilityResult {
                effect: call.request.effect,
                capability: call.request.capability,
                outcome: Outcome::Ok,
                payload: Payload::inline_text(text, Class::Operational),
                classification: Class::Operational,
                trust: Trust::Trusted,
                subtree: None,
                block: call.request.block,
            }
        })
        .map_err(anyhow::Error::msg)
}

pub fn workspace_author() -> anyhow::Result<Tools> {
    let mut t = Tools::new();
    stub(
        &mut t,
        pack_workspace::read_files(),
        "src/App.tsx: export default …",
    )?;
    stub(
        &mut t,
        pack_workspace::apply_patch()
            .mutating(true)
            .backgroundable(true),
        "patched",
    )?;
    stub(
        &mut t,
        pack_workspace::preview().backgroundable(true),
        "preview up",
    )?;
    stub(
        &mut t,
        pack_workspace::promote_build().initiator(Initiator::Principal),
        "promoted build 41",
    )?;
    stub(
        &mut t,
        pack_knowledge::search_docs()
            .trust(Trust::Untrusted)
            .classification(Class::Operational),
        "no hits",
    )?;
    stub(&mut t, ask_user(), "blue")?;
    Ok(t)
}

pub fn tax_self_help() -> anyhow::Result<Tools> {
    let mut t = Tools::new();
    sensitive_stub(&mut t, pack_returns::explain_line(), "line 14 is wages")?;
    stub(
        &mut t,
        pack_returns::start_amendment().mutating(true),
        "amendment started",
    )?;
    stub(
        &mut t,
        pack_returns::file_amendment().initiator(Initiator::Principal),
        "filed",
    )?;
    stub(
        &mut t,
        pack_knowledge::search_help()
            .trust(Trust::Untrusted)
            .classification(Class::Operational),
        "help article",
    )?;
    stub(&mut t, pack_returns::escalate_to_expert(), "handoff queued")?;
    stub(&mut t, ask_user(), "joint filing")?;
    Ok(t)
}

pub fn nightly_triage() -> anyhow::Result<Tools> {
    let mut t = Tools::new();
    stub(&mut t, pack_issues::search_issues(), "12 new bugs")?;
    stub(
        &mut t,
        pack_issues::label_issue().mutating(true),
        "labelled",
    )?;
    stub(
        &mut t,
        pack_issues::file_summary().mutating(true),
        "summary filed",
    )?;
    Ok(t)
}

pub fn migration_lead() -> anyhow::Result<Tools> {
    let mut t = Tools::new();
    stub(&mut t, pack_workspace::read_files(), "billing/mod.rs")?;
    stub(
        &mut t,
        pack_workspace::apply_patch().mutating(true),
        "patched",
    )?;
    stub(
        &mut t,
        pack_workspace::run_tests().backgroundable(true),
        "tests green",
    )?;
    stub(&mut t, ask_user(), "proceed?")?;
    Ok(t)
}
