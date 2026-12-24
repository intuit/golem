use std::sync::Arc;
use std::time::Duration;

use tokio::sync::Notify;

use anyhow::ensure;
use golem::journal::JournalPort;
use golem::protocol::{ClientFrame, ServerFrame};
use golem::types::{AbandonCause, CapabilityId, EventBody, EventSource, Outcome, Terminal};
use serde_json::json;

use crate::parent;
use crate::stage::{
    bodies, cancel, config, kinds, message, start, until_finished, until_terminal,
    until_tool_started, Script, Step,
};

const TEST_SLEEP: Duration = Duration::from_millis(300);
const CANCEL_SLEEP: Duration = Duration::from_secs(3);

fn scene1_scripts() -> (Arc<Script>, Arc<Script>) {
    let parent = Arc::new(Script::new([
        Step::Call(
            "delegate",
            json!({
                "task": "find why payments is flaky",
                "hands": "search_docs",
                "model": "child"
            }),
        ),
        Step::Reply("done"),
    ]));
    let child = Arc::new(Script::new([
        Step::Call("search_docs", json!({ "query": "flaky" })),
        Step::Reply("KB-12 explains it"),
    ]));
    (parent, child)
}

fn delegate_index(rows: &[EventBody]) -> Option<usize> {
    rows.iter().position(|b| {
        matches!(
            b,
            EventBody::CapabilityResult {
                capability,
                ..
            } if *capability == CapabilityId::Delegate
        )
    })
}

fn delegate_payload(rows: &[EventBody]) -> Option<String> {
    delegate_index(rows).and_then(|i| match &rows[i] {
        EventBody::CapabilityResult { payload, .. } => payload.as_text().map(str::to_string),
        _ => None,
    })
}

fn terminal_event_id(
    journal: &golem::journal::MemoryJournal,
    key: golem::types::SessionKey,
) -> anyhow::Result<Option<u128>> {
    Ok(journal.load(key)?.into_iter().find_map(|row| {
        if let golem::journal::DecodedEvent::Known(e) = row {
            if matches!(e.body, EventBody::Terminal { .. }) {
                return Some(e.event_id.raw());
            }
        }
        None
    }))
}

fn child_key(
    journal: &golem::journal::MemoryJournal,
    parent: golem::types::SessionKey,
) -> anyhow::Result<golem::types::SessionKey> {
    let keys = journal.list_keys()?;
    let children: Vec<_> = keys.into_iter().filter(|k| *k != parent).collect();
    ensure!(
        children.len() == 1,
        "expected one child journal key, got {children:?}"
    );
    Ok(children[0])
}

/// Budget is reserved in the parent journal before the `delegate` result lands.
pub async fn reserved() -> anyhow::Result<()> {
    println!("\n=== 1. Budget reserved before the child starts ===");
    let journal = golem::journal::MemoryJournal::new();
    let parent_key = crate::stage::key(6, 1);
    let (parent, child) = scene1_scripts();
    let models = parent::models(parent.clone(), child);
    let tools = parent::tools(&models, journal.clone(), true, TEST_SLEEP, None)?;
    let (handle, mut out) = start(config(
        parent.as_ref().clone(),
        tools,
        journal.clone(),
        parent_key,
    ))?;
    handle.frame(message("go", 1)).await?;
    until_terminal(&mut out).await?;

    let rows = bodies(&journal, parent_key)?;
    let kind_rows = kinds(&journal, parent_key)?;
    let reserved = kind_rows
        .iter()
        .position(|k| **k == *"budget_reserved")
        .expect("budget_reserved");
    let delegate_pos = delegate_index(&rows).expect("delegate result");
    println!("  budget_reserved at {reserved}, delegate result at {delegate_pos}");
    ensure!(
        reserved < delegate_pos,
        "reservation must precede the delegate result: {kind_rows:?}"
    );
    Ok(())
}

/// `hands` cannot name a tool the parent does not hold.
pub async fn narrows() -> anyhow::Result<()> {
    println!("\n=== 2. Authority only narrows ===");
    let journal = golem::journal::MemoryJournal::new();
    let parent_key = crate::stage::key(6, 2);
    let parent = Arc::new(Script::new([Step::Call(
        "delegate",
        json!({
            "task": "run the suite",
            "hands": "run_tests",
            "model": "child"
        }),
    )]));
    let child = Arc::new(Script::new([Step::Reply("unused")]));
    let models = parent::models(parent.clone(), child);
    let tools = parent::tools(&models, journal.clone(), false, TEST_SLEEP, None)?;
    let (handle, mut out) = start(config(
        parent.as_ref().clone(),
        tools,
        journal.clone(),
        parent_key,
    ))?;
    handle.frame(message("go", 1)).await?;
    until_terminal(&mut out).await?;

    let rows = bodies(&journal, parent_key)?;
    let Some(EventBody::CapabilityResult {
        outcome: Outcome::Failed,
        payload,
        ..
    }) = rows.iter().find(|b| {
        matches!(
            b,
            EventBody::CapabilityResult {
                capability,
                ..
            } if *capability == CapabilityId::Delegate
        )
    })
    else {
        anyhow::bail!("delegate must fail: {rows:?}");
    };
    let text = payload.as_text().unwrap_or_default();
    println!("  delegate refused -> {text}");
    ensure!(
        text == r#"unknown tool name "run_tests" in hands"#,
        "refusal text must match README: {text:?}"
    );
    Ok(())
}

/// The parent journal keeps the report, not the child's tool traces.
pub async fn report_only() -> anyhow::Result<()> {
    println!("\n=== 3. The parent keeps only the report ===");
    let journal = golem::journal::MemoryJournal::new();
    let parent_key = crate::stage::key(6, 3);
    let (parent, child) = scene1_scripts();
    let models = parent::models(parent.clone(), child);
    let tools = parent::tools(&models, journal.clone(), true, TEST_SLEEP, None)?;
    let (handle, mut out) = start(config(
        parent.as_ref().clone(),
        tools,
        journal.clone(),
        parent_key,
    ))?;
    handle.frame(message("go", 1)).await?;
    until_terminal(&mut out).await?;

    let child_key = child_key(&journal, parent_key)?;
    let parent_rows = bodies(&journal, parent_key)?;
    let child_rows = bodies(&journal, child_key)?;
    let parent_search = parent_rows.iter().any(|b| {
        matches!(
            b,
            EventBody::CapabilityResult {
                capability,
                ..
            } if *capability == CapabilityId::from_static("search_docs")
        )
    });
    let child_search = child_rows.iter().any(|b| {
        matches!(
            b,
            EventBody::CapabilityResult {
                capability,
                ..
            } if *capability == CapabilityId::from_static("search_docs")
        )
    });
    let report = delegate_payload(&parent_rows).unwrap_or_default();
    println!("  parent has search_docs result -> {parent_search}");
    println!("  child has search_docs result -> {child_search}");
    println!(
        "  delegate report mentions KB-12 -> {}",
        report.contains("KB-12")
    );
    ensure!(
        !parent_search,
        "parent must not journal the child's search: {parent_rows:?}"
    );
    ensure!(
        child_search,
        "child must journal search_docs: {child_rows:?}"
    );
    ensure!(
        report.contains("KB-12"),
        "parent's delegate payload must carry the report: {report}"
    );
    Ok(())
}

/// A question wakes the parent; a steer answers the child.
pub async fn ask_and_steer() -> anyhow::Result<()> {
    println!("\n=== 4. Ask and steer ===");
    let journal = golem::journal::MemoryJournal::new();
    let parent_key = crate::stage::key(6, 4);
    let parent = Arc::new(Script::new([
        Step::Call(
            "delegate",
            json!({
                "task": "run tests",
                "hands": "search_docs, run_tests",
                "model": "child"
            }),
        ),
        Step::Call("steer_sub_agent", json!({ "id": 1, "text": "payments" })),
        Step::Reply("done"),
    ]));
    let child = Arc::new(Script::new([
        Step::Call("ask_parent", json!({ "question": "which suite?" })),
        Step::Call("run_tests", json!({ "suite": "payments" })),
        Step::Reply("finished"),
    ]));
    let child_seen = child.seen();
    let models = parent::models(parent.clone(), child);
    let tools = parent::tools(&models, journal.clone(), true, TEST_SLEEP, None)?;
    let (handle, mut out) = start(config(
        parent.as_ref().clone(),
        tools,
        journal.clone(),
        parent_key,
    ))?;
    handle.frame(message("go", 1)).await?;
    let delegate_effect = until_tool_started(&mut out, "delegate").await?;
    handle
        .frame(ClientFrame::BackgroundTool {
            effect: delegate_effect,
            client_msg_id: golem::types::ClientMsgId::from_raw(8),
        })
        .await?;
    until_terminal(&mut out).await?;
    until_finished(&mut out).await?;

    let prompts = child_seen.lock().map_err(|_| anyhow::anyhow!("poisoned"))?;
    let child_key = child_key(&journal, parent_key)?;
    let child_rows = bodies(&journal, child_key)?;
    let steered = prompts.iter().any(|p| p.contains("payments"))
        || child_rows.iter().any(|b| {
            matches!(
                b,
                EventBody::UserMessage { text, .. }
                    if text.as_text().is_some_and(|t| t.contains("payments"))
            )
        });
    println!("  child saw payments -> {steered} (prompts {prompts:?})");
    ensure!(steered, "steer must reach the child");

    let parent_rows = bodies(&journal, parent_key)?;
    let woke = parent_rows.iter().any(|b| {
        matches!(
            b,
            EventBody::UserMessage {
                source: EventSource::System,
                ..
            }
        )
    });
    println!("  parent journal has a system wake -> {woke}");
    ensure!(woke, "a question must wake the parent: {parent_rows:?}");
    Ok(())
}

async fn run_cancel_parent(
    journal: golem::journal::MemoryJournal,
    parent_key: golem::types::SessionKey,
    parent: Script,
    child: Arc<Script>,
    mid_delegate: bool,
    user_text: Option<&str>,
    run_tests_hold: Option<Arc<Notify>>,
) -> anyhow::Result<(golem::types::SessionKey, Vec<ServerFrame>)> {
    let parent_arc = Arc::new(parent);
    let models = parent::models(parent_arc.clone(), child);
    let tools = parent::tools(
        &models,
        journal.clone(),
        true,
        CANCEL_SLEEP,
        run_tests_hold.clone(),
    )?;
    let (handle, mut out) = start(config(
        parent_arc.as_ref().clone(),
        tools,
        journal.clone(),
        parent_key,
    ))?;
    handle.frame(message("go", 1)).await?;
    if mid_delegate {
        let _ = until_tool_started(&mut out, "delegate").await?;
        for _ in 0..200 {
            if journal.list_keys()?.len() >= 2 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        if let Some(text) = user_text {
            handle.frame(message(text, 9)).await?;
        } else {
            handle.frame(cancel(2)).await?;
            tokio::time::sleep(Duration::from_millis(100)).await;
            if let Some(gate) = run_tests_hold.as_ref() {
                gate.notify_one();
            }
        }
    }
    let frames = until_terminal(&mut out).await?;
    let child_key = child_key(&journal, parent_key)?;
    Ok((child_key, frames))
}

/// Cancelling the parent ends the child first; a user steer does not reach it.
pub async fn cancel_cascades() -> anyhow::Result<()> {
    println!("\n=== 5. Cancel cascades ===");
    let journal = golem::journal::MemoryJournal::new();
    let parent_key = crate::stage::key(6, 5);
    let parent = Script::new([Step::Call(
        "delegate",
        json!({
            "task": "run the suite",
            "hands": "run_tests",
            "model": "child"
        }),
    )]);
    let child = Arc::new(Script::new([Step::Call(
        "run_tests",
        json!({ "suite": "all" }),
    )]));

    let hold = Arc::new(Notify::new());
    let (child_key, _) = run_cancel_parent(
        journal.clone(),
        parent_key,
        parent,
        child.clone(),
        true,
        None,
        Some(hold),
    )
    .await?;

    let child_rows = bodies(&journal, child_key)?;
    let abandoned = child_rows.iter().find_map(|b| match b {
        EventBody::Terminal {
            disposition: Terminal::Abandoned { cause },
            ..
        } => Some(*cause),
        _ => None,
    });
    let parent_id = terminal_event_id(&journal, parent_key)?.expect("parent terminal");
    let child_id = terminal_event_id(&journal, child_key)?.expect("child terminal");
    println!(
        "  child abandoned {:?} before parent ({} < {})",
        abandoned, child_id, parent_id
    );
    ensure!(
        matches!(abandoned, Some(AbandonCause::Cancelled)),
        "child must abandon on cancel: {child_rows:?}"
    );
    ensure!(
        child_id < parent_id,
        "child terminal must land before parent's"
    );

    println!("\n  --- steer does not cross to the child ---");
    let journal = golem::journal::MemoryJournal::new();
    let parent_key = crate::stage::key(6, 55);
    let parent = Script::new([Step::Call(
        "delegate",
        json!({
            "task": "run the suite",
            "hands": "run_tests",
            "model": "child"
        }),
    )]);
    let (child_key, _) = run_cancel_parent(
        journal.clone(),
        parent_key,
        parent,
        child,
        true,
        Some("go faster"),
        None,
    )
    .await?;
    let child_rows = bodies(&journal, child_key)?;
    let parent_steer = child_rows.iter().any(|b| {
        matches!(
            b,
            EventBody::UserMessage { text, .. }
                if text.as_text().is_some_and(|t| t.contains("go faster"))
        )
    });
    println!("  child journal mentions 'go faster' -> {parent_steer}");
    ensure!(
        !parent_steer,
        "a message to the parent must not land on the child: {child_rows:?}"
    );
    Ok(())
}

/// The delegate result carries the child's own model-call count.
pub async fn self_and_subtree() -> anyhow::Result<()> {
    println!("\n=== 6. Self vs subtree counters ===");
    let journal = golem::journal::MemoryJournal::new();
    let parent_key = crate::stage::key(6, 6);
    let (parent, child) = scene1_scripts();
    let models = parent::models(parent.clone(), child);
    let tools = parent::tools(&models, journal.clone(), true, TEST_SLEEP, None)?;
    let (handle, mut out) = start(config(
        parent.as_ref().clone(),
        tools,
        journal.clone(),
        parent_key,
    ))?;
    handle.frame(message("go", 1)).await?;
    let frames = until_terminal(&mut out).await?;

    let parent_rows = bodies(&journal, parent_key)?;
    let delegate = parent_rows
        .iter()
        .find_map(|b| match b {
            EventBody::CapabilityResult {
                capability,
                subtree,
                ..
            } if *capability == CapabilityId::Delegate => *subtree,
            _ => None,
        })
        .expect("delegate subtree counters");
    let parent_self = frames
        .iter()
        .find_map(|f| match f {
            ServerFrame::Terminal { counters, .. } => Some(counters.self_model_calls),
            _ => None,
        })
        .expect("parent terminal");
    println!(
        "  child self_model_calls in delegate result -> {}",
        delegate.self_model_calls
    );
    println!("  parent self_model_calls at terminal -> {parent_self}");
    ensure!(
        delegate.self_model_calls == 2,
        "child ran two model turns, got {:?}",
        delegate.self_model_calls
    );
    ensure!(
        parent_self == 2,
        "parent ran delegate then reply, got {parent_self}"
    );
    Ok(())
}
