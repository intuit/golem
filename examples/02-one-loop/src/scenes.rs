use anyhow::ensure;
use golem::capabilities::{pack_returns, Class};
use golem::governance::Retention;
use golem::journal::{JournalPort, MemoryJournal};
use golem::protocol::ClientFrame;
use golem::session::tools::{AsyncCall, Tools};
use golem::types::{
    CapabilityId, ClientMsgId, EventBody, Outcome, Payload, SubjectId, TenantId, Trust,
};
use serde_json::json;

use crate::agents;
use crate::stage::{bodies, config, key, message, start, until_terminal, Script, Step};

fn results(
    journal: &MemoryJournal,
    k: golem::types::SessionKey,
    cap: &str,
) -> anyhow::Result<Vec<(Outcome, String)>> {
    Ok(bodies(journal, k)?
        .into_iter()
        .filter_map(|b| match b {
            EventBody::CapabilityResult {
                capability,
                outcome,
                payload,
                ..
            } if capability.as_str() == cap => Some((
                outcome,
                payload.as_text().unwrap_or("(by reference)").to_string(),
            )),
            _ => None,
        })
        .collect())
}

fn capability_results(
    journal: &MemoryJournal,
    k: golem::types::SessionKey,
    cap: &str,
) -> anyhow::Result<Vec<(Outcome, Payload)>> {
    Ok(bodies(journal, k)?
        .into_iter()
        .filter_map(|b| match b {
            EventBody::CapabilityResult {
                capability,
                outcome,
                payload,
                ..
            } if capability.as_str() == cap => Some((outcome, payload)),
            _ => None,
        })
        .collect())
}

/// Shipping a build and filing a return are the same guarantee from one flag.
pub async fn principal_only() -> anyhow::Result<()> {
    println!("\n=== 1. One flag, two products ===");
    for (agent, tools, cap) in [
        (
            "workspace-author",
            agents::workspace_author()?,
            "promote_build",
        ),
        ("tax-self-help", agents::tax_self_help()?, "file_amendment"),
    ] {
        let journal = MemoryJournal::new();
        let k = key(1, 1);
        let model = Script::new([Step::Call(cap, json!({})), Step::Reply("done")]);
        let (handle, mut out) = start(config(model, tools, journal.clone(), k))?;
        handle.frame(message("ship it", 1)).await?;
        until_terminal(&mut out).await?;
        let by_model = results(&journal, k, cap)?;
        println!("  {agent}: model calls {cap} -> {:?}", by_model.first());
        ensure!(
            by_model.len() == 1 && by_model[0].0 == Outcome::Failed,
            "{agent}: a model call to {cap} must be refused: {by_model:?}"
        );

        handle
            .frame(ClientFrame::Invoke {
                capability: CapabilityId::from_static(cap),
                args: json!({}),
                client_msg_id: ClientMsgId::from_raw(2),
            })
            .await?;
        until_terminal(&mut out).await?;
        let all = results(&journal, k, cap)?;
        println!("  {agent}: principal invokes {cap} -> {:?}", all.last());
        ensure!(
            all.last().map(|r| r.0) == Some(Outcome::Ok),
            "{agent}: the principal's {cap} must run: {all:?}"
        );
    }
    Ok(())
}

/// No human anywhere: ask_user is not registered, so there is nothing to call.
pub async fn headless() -> anyhow::Result<()> {
    println!("\n=== 2. Headless is an absence ===");
    let journal = MemoryJournal::new();
    let k = key(1, 2);
    let model = Script::new([
        Step::Call("ask_user", json!({"question": "which label?"})),
        Step::Reply("labelled"),
    ]);
    let (handle, mut out) = start(config(model, agents::nightly_triage()?, journal.clone(), k))?;
    handle.frame(message("triage tonight's bugs", 1)).await?;
    until_terminal(&mut out).await?;
    let asked = results(&journal, k, "ask_user")?;
    println!("  model calls ask_user -> {:?}", asked.first());
    ensure!(
        asked.first().map(|r| r.0) == Some(Outcome::Failed),
        "ask_user must fail: {asked:?}"
    );
    ensure!(
        asked[0].1.contains("no such capability"),
        "and say it is not registered: {asked:?}"
    );
    Ok(())
}

fn registered_names(tools: &Tools) -> Vec<String> {
    let mut names: Vec<_> = tools
        .registry()
        .iter()
        .map(|d| d.id.as_str().to_string())
        .collect();
    names.sort_unstable();
    names
}

/// A parent must hold every authority it hands to a child.
pub async fn hand_down() -> anyhow::Result<()> {
    println!("\n=== 3. Hand down is subset ===");
    let parent = agents::migration_lead()?;
    let parent_hold = registered_names(&parent);
    println!("  migration-lead holds {:?}", parent_hold);

    let child_caps = [
        CapabilityId::from_static("read_files"),
        CapabilityId::from_static("apply_patch"),
        CapabilityId::from_static("run_tests"),
    ];
    let child_spec: Vec<_> = child_caps.iter().map(|c| c.as_str()).collect();
    println!("  child spec: {:?}", child_spec);

    let delegated = parent.subset(&child_caps).map_err(anyhow::Error::msg)?;
    let delegated_hold = registered_names(&delegated);
    println!("  subset succeeds -> {:?}", delegated_hold);
    let want = ["read_files", "apply_patch", "run_tests"];
    ensure!(
        delegated_hold.len() == want.len(),
        "delegated table has {} tools, want {}: {delegated_hold:?}",
        delegated_hold.len(),
        want.len()
    );
    for name in want {
        ensure!(
            delegated_hold.iter().any(|n| n == name),
            "delegated table must include {name}: {delegated_hold:?}"
        );
    }

    let mut thin_parent = Tools::new();
    agents::stub(
        &mut thin_parent,
        golem::capabilities::pack_workspace::read_files(),
        "billing/mod.rs",
    )?;
    agents::stub(&mut thin_parent, golem::capabilities::ask_user(), "ok")?;
    let thin_hold = registered_names(&thin_parent);
    println!("  thin parent holds {:?}", thin_hold);
    let thin_child = ["read_files", "apply_patch"];
    println!("  child spec: {:?}", thin_child);
    let Err(err) = thin_parent.subset(&[
        CapabilityId::from_static("read_files"),
        CapabilityId::from_static("apply_patch"),
    ]) else {
        anyhow::bail!("subset should refuse when apply_patch is missing");
    };
    println!("  subset refused — {err}");
    ensure!(
        err.contains("apply_patch"),
        "refusal must name the missing capability: {err}"
    );
    Ok(())
}

/// Sensitive answers are by reference; erasure tombstones them.
pub async fn governance() -> anyhow::Result<()> {
    println!("\n=== 4. Governance and erasure ===");
    const BYTES: &[u8] = b"2024 refund 3,100; 2023 refund 4,300";

    let journal = MemoryJournal::new();
    let k = key(1, 4);
    let journal_tool = journal.clone();
    let mut tools = Tools::new();
    tools
        .add_sensitive(
            pack_returns::compare_years().classification(Class::Sensitive),
            move |call: AsyncCall| {
                let journal = journal_tool.clone();
                async move {
                    match journal.store_sensitive(SubjectId::from_raw(1), BYTES) {
                        Ok(data_ref) => golem::types::CapabilityResult {
                            effect: call.request.effect,
                            capability: call.request.capability,
                            outcome: Outcome::Ok,
                            payload: Payload::Ref(data_ref),
                            classification: Class::Sensitive,
                            trust: Trust::Trusted,
                            subtree: None,
                            block: call.request.block,
                        },
                        Err(e) => golem::types::CapabilityResult {
                            effect: call.request.effect,
                            capability: call.request.capability,
                            outcome: Outcome::Failed,
                            payload: Payload::inline_text(
                                &format!("could not store sensitive bytes: {e}"),
                                Class::Operational,
                            ),
                            classification: Class::Operational,
                            trust: Trust::Trusted,
                            subtree: None,
                            block: call.request.block,
                        },
                    }
                }
            },
        )
        .map_err(anyhow::Error::msg)?;

    let model = Script::new([
        Step::Call("compare_years", json!({"left": 2024, "right": 2023})),
        Step::Reply("compared"),
    ]);
    let (handle, mut out) = start(config(model, tools, journal.clone(), k))?;
    handle.frame(message("why was my refund lower?", 1)).await?;
    until_terminal(&mut out).await?;
    drop(handle);

    let rows = capability_results(&journal, k, "compare_years")?;
    ensure!(rows.len() == 1, "one compare_years result: {rows:?}");
    let data_ref = match &rows[0].1 {
        Payload::Ref(r) => r.clone(),
        other => anyhow::bail!("journaled payload must be Ref, got {other:?}"),
    };
    println!("  model call journals Payload::Ref({data_ref:?})");
    match journal.get_ref(&data_ref) {
        Payload::Inline { bytes, .. } => {
            ensure!(bytes == BYTES, "stored bytes: {bytes:?}");
            println!("  get_ref reads inline sensitive bytes back");
        }
        other => anyhow::bail!("get_ref expected Inline, got {other:?}"),
    }

    let journal2 = MemoryJournal::new();
    let k2 = key(1, 5);
    let mut tools2 = Tools::new();
    tools2
        .add_sensitive(
            pack_returns::compare_years().classification(Class::Sensitive),
            |call: AsyncCall| async move {
                golem::types::CapabilityResult {
                    effect: call.request.effect,
                    capability: call.request.capability,
                    outcome: Outcome::Ok,
                    payload: Payload::inline_text("leaked", Class::Sensitive),
                    classification: Class::Sensitive,
                    trust: Trust::Trusted,
                    subtree: None,
                    block: call.request.block,
                }
            },
        )
        .map_err(anyhow::Error::msg)?;
    let (handle2, mut out2) = start(config(
        Script::new([Step::Call("compare_years", json!({})), Step::Reply("done")]),
        tools2,
        journal2.clone(),
        k2,
    ))?;
    handle2.frame(message("compare", 1)).await?;
    until_terminal(&mut out2).await?;
    drop(handle2);

    let inline_rows = capability_results(&journal2, k2, "compare_years")?;
    ensure!(
        inline_rows.len() == 1,
        "inline attempt is journaled: {inline_rows:?}"
    );
    ensure!(
        inline_rows[0].0 == Outcome::Failed,
        "inline Sensitive must fail: {inline_rows:?}"
    );
    let text = inline_rows[0]
        .1
        .as_text()
        .ok_or_else(|| anyhow::anyhow!("refusal text: {:?}", inline_rows[0].1))?;
    ensure!(
        text.contains("by reference"),
        "failure cites the contract: {text}"
    );
    println!("  inline Sensitive answer refused: {text}");

    let gov = golem::governance::Config::builder()
        .retention(Class::Operational, Retention::Years(7))
        .retention(Class::CustomerContent, Retention::Years(7))
        .retention(Class::Sensitive, Retention::Days(90))
        .shred_on_subject_deletion(true)
        .build();
    println!("  governance config: {gov:?}");

    golem::runtime::erase_subject(
        &gov,
        &journal,
        None::<&golem::knowledge::MemoryKnowledge>,
        TenantId::from_raw(1),
        SubjectId::from_raw(1),
    )?;
    ensure!(
        journal.get_ref(&data_ref).is_tombstone(),
        "after erasure, get_ref is tombstone"
    );
    println!(
        "  erasure marks the subject; references read back as tombstones. No bytes are destroyed yet, and inline CustomerContent survives (PLAN.md O6)."
    );

    Ok(())
}
