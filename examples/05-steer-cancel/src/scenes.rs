use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use anyhow::ensure;
use golem::capabilities::pack_workspace;
use golem::journal::{JournalPort, MemoryJournal};
use golem::protocol::{ClientFrame, ServerFrame};
use golem::session::tools::{AsyncCall, Tools};
use golem::types::{
    AbandonCause, Approval, CapabilityId, CapabilityResult, Class, Declined, EventBody, Outcome,
    Payload, Terminal, Trust,
};
use serde_json::json;

use crate::stage::{
    bodies, cancel, config, instant_search, key, kinds, message, row, said, slow_search, start,
    until_terminal, Script, Step,
};

fn count_kind(kinds: &[&str], name: &str) -> usize {
    kinds.iter().filter(|k| **k == name).count()
}

fn failed_texts(
    journal: &MemoryJournal,
    k: golem::types::SessionKey,
) -> anyhow::Result<Vec<String>> {
    Ok(bodies(journal, k)?
        .into_iter()
        .filter_map(|b| match b {
            EventBody::CapabilityResult {
                outcome: Outcome::Failed,
                payload,
                ..
            } => payload.as_text().map(str::to_string),
            _ => None,
        })
        .collect())
}

fn patch_and_search_tools() -> (Tools, Arc<AtomicUsize>) {
    let ran = Arc::new(AtomicUsize::new(0));
    let mut tools = Tools::new();
    tools
        .add_text("search", |_| async { "docs say: patch it".to_string() })
        .expect("register search");
    let counter = ran.clone();
    tools
        .add_declared(
            pack_workspace::apply_patch()
                .mutating(true)
                .approval(Approval::Ask),
            move |call: AsyncCall| {
                counter.fetch_add(1, Ordering::SeqCst);
                async move {
                    CapabilityResult {
                        effect: call.request.effect,
                        capability: CapabilityId::from_static("apply_patch"),
                        outcome: Outcome::Ok,
                        payload: Payload::inline_text("patched", Class::Operational),
                        classification: Class::Operational,
                        trust: Trust::Trusted,
                        subtree: None,
                        block: call.request.block,
                    }
                }
            },
        )
        .expect("register apply_patch");
    (tools, ran)
}

/// A message typed mid-tool is answered at the next boundary, not withdrawn.
pub async fn queued() -> anyhow::Result<()> {
    println!("\n=== 1. Queue for the next boundary ===");
    let journal = MemoryJournal::new();
    let k = key(1, 1);
    let model = Script::new([
        Step::Call("search", json!({})),
        Step::Reply("one open bug"),
        Step::Reply("done"),
    ]);
    let seen = model.seen.clone();
    let (handle, mut out) = start(config(
        model,
        slow_search(Duration::from_millis(300)),
        journal.clone(),
        k,
    ))?;
    handle.frame(message("look it up", 1)).await?;
    tokio::time::sleep(Duration::from_millis(50)).await;
    handle.frame(message("any open bugs?", 2)).await?;
    until_terminal(&mut out).await?;

    let prompts = seen.lock().map_err(|_| anyhow::anyhow!("poisoned"))?;
    let has_bugs = prompts.iter().any(|p| p.contains("any open bugs?"));
    println!("  queued text reached a prompt -> {has_bugs}");
    ensure!(
        has_bugs,
        "the mid-turn message must reach a prompt: {prompts:?}"
    );

    let kind_rows = kinds(&journal, k)?;
    let user_msgs = count_kind(&kind_rows, "user_message");
    println!("  journal: {user_msgs} user_message rows, no messages_withdrawn");
    ensure!(user_msgs == 2, "two user messages journaled: {kind_rows:?}");
    ensure!(
        !kind_rows.contains(&"messages_withdrawn"),
        "queueing is not a withdrawal: {kind_rows:?}"
    );
    Ok(())
}

/// An interrupt drains in-flight work and redirects without withdrawing.
pub async fn interrupt() -> anyhow::Result<()> {
    println!("\n=== 2. Interrupt now ===");
    let journal = MemoryJournal::new();
    let k = key(1, 2);
    let model = Script::new([
        Step::Call("search", json!({})),
        Step::Reply("switching to that"),
    ]);
    let seen = model.seen.clone();
    let (handle, mut out) = start(config(
        model,
        slow_search(Duration::from_millis(300)),
        journal.clone(),
        k,
    ))?;
    handle.frame(message("look it up", 1)).await?;
    tokio::time::sleep(Duration::from_millis(50)).await;
    handle
        .frame(ClientFrame::Message {
            text: "stop, do this instead".to_string(),
            interrupt: true,
            client_msg_id: golem::types::ClientMsgId::from_raw(2),
            attachments: vec![],
        })
        .await?;
    until_terminal(&mut out).await?;

    let kind_rows = kinds(&journal, k)?;
    let cap_results = count_kind(&kind_rows, "capability_result");
    println!("  one capability_result journaled -> {cap_results}");
    ensure!(
        cap_results == 1,
        "the drain joins the in-flight call: {kind_rows:?}"
    );
    ensure!(
        !kind_rows.contains(&"messages_withdrawn"),
        "interrupt is a redirect, not a withdrawal: {kind_rows:?}"
    );

    let prompts = seen.lock().map_err(|_| anyhow::anyhow!("poisoned"))?;
    let redirected = prompts.iter().any(|p| p.contains("stop, do this instead"));
    println!("  redirect reached a prompt -> {redirected}");
    ensure!(redirected, "the interrupt must be answered: {prompts:?}");
    Ok(())
}

/// An interrupt while approval is parked withdraws the gate.
pub async fn interrupt_withdraws_gate() -> anyhow::Result<()> {
    println!("\n=== 3. Interrupt withdraws a parked gate ===");
    let journal = MemoryJournal::new();
    let k = key(1, 3);
    let (tools, ran) = patch_and_search_tools();
    let (handle, mut out) = start(config(
        Script::new([
            Step::Call("search", json!({})),
            Step::Call("apply_patch", json!({"path": "a"})),
            Step::Reply("ok"),
        ]),
        tools,
        journal.clone(),
        k,
    ))?;
    handle.frame(message("do it", 1)).await?;
    until_terminal(&mut out).await?;
    handle
        .frame(ClientFrame::Message {
            text: "stop, do this instead".to_string(),
            interrupt: true,
            client_msg_id: golem::types::ClientMsgId::from_raw(2),
            attachments: vec![],
        })
        .await?;
    until_terminal(&mut out).await?;

    let patches = ran.load(Ordering::SeqCst);
    println!("  apply_patch runs -> {patches}");
    ensure!(patches == 0, "the gate must be withdrawn before patch runs");

    let failed = failed_texts(&journal, k)?;
    let want = Declined::Withdrawn.text();
    println!("  failed capability text -> {:?}", failed.first());
    ensure!(
        failed == vec![want.clone()],
        "withdrawn gate journals {:?}, want [{want}]",
        failed
    );
    Ok(())
}

/// Cancel under a long tool call ends the run but still journals the result.
pub async fn cancel_drains() -> anyhow::Result<()> {
    println!("\n=== 4. Cancel drains ===");
    let journal = MemoryJournal::new();
    let k = key(1, 4);
    let (handle, mut out) = start(config(
        Script::new([
            Step::Call("search", json!({})),
            Step::Reply("here is the answer"),
        ]),
        slow_search(Duration::from_millis(500)),
        journal.clone(),
        k,
    ))?;
    handle.frame(message("look it up", 1)).await?;
    tokio::time::sleep(Duration::from_millis(50)).await;
    handle.frame(cancel(2)).await?;
    let frames = until_terminal(&mut out).await?;
    let abandoned = frames.iter().any(|f| {
        matches!(
            f,
            ServerFrame::Terminal {
                disposition: Terminal::Abandoned {
                    cause: AbandonCause::Cancelled,
                    ..
                },
                ..
            }
        )
    });
    println!("  terminal abandoned (cancelled) -> {abandoned}");
    ensure!(abandoned, "cancel must abandon the run: {frames:?}");

    let kind_rows = kinds(&journal, k)?;
    let cap_results = count_kind(&kind_rows, "capability_result");
    println!("  search capability_result still journaled -> {cap_results}");
    ensure!(
        cap_results == 1,
        "the in-flight call still answers once: {kind_rows:?}"
    );
    Ok(())
}

/// Resume after cancel writes the messages_withdrawn row replay owes.
pub async fn resume_owes_withdrawal() -> anyhow::Result<()> {
    println!("\n=== 5. Resume writes owed withdrawal ===");
    let journal = MemoryJournal::new();
    let k = key(1, 5);
    for event in [
        row(k, 1, said("look it up", 1)),
        row(k, 2, said("and also this", 2)),
        row(
            k,
            3,
            EventBody::Cancel {
                client_msg_id: golem::types::ClientMsgId::from_raw(3),
            },
        ),
    ] {
        journal.append_input(event)?;
    }
    let before = kinds(&journal, k)?;
    ensure!(
        !before.contains(&"messages_withdrawn"),
        "setup must lack withdrawal row: {before:?}"
    );

    let (_handle, mut out) = start(config(
        Script::new([
            Step::Call("search", json!({})),
            Step::Reply("here is the answer"),
        ]),
        instant_search(),
        journal.clone(),
        k,
    ))?;
    until_terminal(&mut out).await?;

    let kind_rows = kinds(&journal, k)?;
    let withdrawn = count_kind(&kind_rows, "messages_withdrawn");
    println!("  messages_withdrawn rows -> {withdrawn}");
    ensure!(
        withdrawn == 1,
        "resume must write the owed withdrawal once: {kind_rows:?}"
    );
    Ok(())
}
