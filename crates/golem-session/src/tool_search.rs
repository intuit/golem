//! Register `search_tools` for a holder whose agent defers tools.
//!
//! The handler and the policy go in together: the actor pins the policy the
//! table carries into the fold, so what `search_tools` answers and what the
//! reducer believes is loaded come from one value.

use std::sync::Arc;

use golem_core::capabilities::{pack_context, tool_search};
use golem_core::types::ToolSearch;

use crate::tools::{AsyncCall, Tools};

/// Register `search_tools` on `tools` and record `policy` for the actor.
///
/// # Errors
///
/// When `search_tools` is already registered or the table refuses it.
pub fn install(tools: &mut Tools, policy: Arc<ToolSearch>) -> Result<(), String> {
    let answering = Arc::clone(&policy);
    tools.add_declared(pack_context::search_tools(), move |call: AsyncCall| {
        let mut result = tool_search::run(&answering, &call.request.args, &call.request.effect);
        result.block = call.request.block;
        async move { result }
    })?;
    let spec = tool_search::spec();
    tools.describe_schema(spec.capability.as_str(), &spec.description, spec.parameters)?;
    tools.set_tool_search(policy);
    Ok(())
}

/// `prompt` with the policy's group catalogue after a blank line, or
/// `prompt` unchanged when no group is searchable.
#[must_use]
pub fn with_catalogue(prompt: &str, policy: &ToolSearch) -> String {
    match tool_search::catalogue(policy) {
        Some(catalogue) => format!("{prompt}\n\n{catalogue}"),
        None => prompt.to_string(),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
pub(crate) mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use golem_core::types::{CapabilityId, Outcome, ToolGroup, ToolSearch};

    use super::*;
    use crate::tools::Tools;

    pub(crate) fn id(name: &'static str) -> CapabilityId {
        CapabilityId::from_static(name)
    }

    /// One searchable group, `bi`, holding `run_kpi`. `get_ticket` stays core.
    pub(crate) fn bi(loaded_limit: u32, idle_runs: u32) -> Arc<ToolSearch> {
        let mut policy = ToolSearch::new(BTreeMap::from([(
            "bi".to_string(),
            ToolGroup {
                about: "Reports and KPIs from the BI warehouse".to_string(),
                tools: BTreeMap::from([(id("run_kpi"), "Compute one KPI.".to_string())]),
                search: true,
            },
        )]));
        policy.loaded_limit = loaded_limit;
        policy.idle_runs = idle_runs;
        Arc::new(policy)
    }

    /// `get_ticket` and `run_kpi` as stubs, with `search_tools` when `policy`
    /// is given.
    pub(crate) fn stubs(policy: Option<Arc<ToolSearch>>) -> Tools {
        let mut tools = Tools::new();
        for name in ["get_ticket", "run_kpi"] {
            tools
                .add_text(name, move |_| async move { format!("{name} ran") })
                .unwrap();
            tools.describe(name, "A stub.", &[]).unwrap();
        }
        if let Some(policy) = policy {
            install(&mut tools, policy).unwrap();
        }
        tools
    }

    #[test]
    fn install_offers_search_tools_and_keeps_the_policy() {
        let tools = stubs(Some(bi(10, 20)));
        let spec = tools
            .specs()
            .iter()
            .find(|s| s.capability == CapabilityId::SearchTools)
            .expect("search_tools is described");
        assert_eq!(*spec, golem_core::capabilities::tool_search::spec());
        assert_eq!(
            tools.tool_search().map(|p| p.as_ref()),
            Some(bi(10, 20).as_ref())
        );
    }

    #[tokio::test]
    async fn the_handler_answers_from_the_policy_it_was_given() {
        let tools = stubs(Some(bi(10, 20)));
        let handler = tools.get(CapabilityId::SearchTools).unwrap();
        let args = serde_json::json!({ "group": "bi" });
        let mut call = crate::tools::tests::call(CapabilityId::SearchTools);
        call.request.args = args.clone();
        let got = handler(call).await;
        let want = golem_core::capabilities::tool_search::run(&bi(10, 20), &args, &got.effect);
        assert_eq!(got.outcome, Outcome::Ok);
        assert_eq!(got.payload, want.payload);
    }

    #[test]
    fn installing_twice_is_refused() {
        let mut tools = stubs(Some(bi(10, 20)));
        assert!(install(&mut tools, bi(10, 20)).is_err());
    }

    #[test]
    fn a_derived_table_carries_no_policy() {
        let tools = stubs(Some(bi(10, 20)));
        let child = tools.subset(&[id("run_kpi")]).unwrap();
        assert!(child.tool_search().is_none());
    }

    #[test]
    fn the_catalogue_follows_the_prompt_after_a_blank_line() {
        let policy = bi(10, 20);
        assert_eq!(
            with_catalogue("You are an agent.", &policy),
            format!(
                "You are an agent.\n\n{}",
                golem_core::capabilities::tool_search::catalogue(&policy).unwrap()
            )
        );
    }

    #[test]
    fn a_policy_with_nothing_searchable_leaves_the_prompt_alone() {
        let mut policy = (*bi(10, 20)).clone();
        policy.groups.get_mut("bi").unwrap().search = false;
        assert_eq!(
            with_catalogue("You are an agent.", &policy),
            "You are an agent."
        );
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
pub(crate) mod session {
    use std::collections::BTreeSet;
    use std::sync::{Arc, Mutex};

    use golem_core::journal::{DecodedEvent, JournalPort, MemoryJournal};
    use golem_core::model::{ModelError, ModelEvent, ModelPort, ToolView, Turn, Watch};
    use golem_core::types::{CapabilityId, EventBody, Outcome};

    use super::tests::{bi, id, stubs};
    use crate::handle::spawn;
    use crate::handle::tests::{config, key, message, text, until_terminal};

    /// A scripted model that keeps the view of every call it answers.
    ///
    /// Answering only through `complete_in` is the point: a session that
    /// called anything else would leave `views` short.
    pub(crate) struct Viewing {
        turns: Vec<Vec<ModelEvent>>,
        calls: Mutex<usize>,
        pub views: Arc<Mutex<Vec<BTreeSet<CapabilityId>>>>,
        pub prompts: Arc<Mutex<Vec<Vec<Turn>>>>,
    }

    impl Viewing {
        pub(crate) fn new(turns: Vec<Vec<ModelEvent>>) -> Self {
            Self {
                turns,
                calls: Mutex::new(0),
                views: Arc::new(Mutex::new(Vec::new())),
                prompts: Arc::new(Mutex::new(Vec::new())),
            }
        }

        fn next(&self) -> Vec<ModelEvent> {
            let mut n = self.calls.lock().unwrap();
            let turn = self.turns.get(*n).cloned();
            *n += 1;
            turn.unwrap_or_else(|| vec![ModelEvent::End])
        }
    }

    impl ModelPort for Viewing {
        fn complete(&self, _turns: &[Turn]) -> Result<Vec<ModelEvent>, ModelError> {
            Ok(self.next())
        }

        fn complete_in(
            &self,
            turns: &[Turn],
            view: &ToolView,
            _watch: &dyn Watch,
        ) -> Result<Vec<ModelEvent>, ModelError> {
            self.views.lock().unwrap().push(view.visible.clone());
            self.prompts.lock().unwrap().push(turns.to_vec());
            Ok(self.next())
        }
    }

    pub(crate) fn call(capability: CapabilityId, args: serde_json::Value) -> Vec<ModelEvent> {
        vec![
            ModelEvent::ToolUse {
                capability,
                args,
                block: 0,
            },
            ModelEvent::End,
        ]
    }

    pub(crate) fn said(words: &str) -> Vec<ModelEvent> {
        vec![text(words), ModelEvent::End]
    }

    pub(crate) fn set(ids: &[CapabilityId]) -> BTreeSet<CapabilityId> {
        ids.iter().copied().collect()
    }

    /// Every capability result row: what ran, how it ended, what it said.
    pub(crate) fn results(journal: &MemoryJournal) -> Vec<(CapabilityId, Outcome, String)> {
        journal
            .load(key())
            .unwrap()
            .into_iter()
            .filter_map(|row| match row {
                DecodedEvent::Known(e) => match e.body {
                    EventBody::CapabilityResult {
                        capability,
                        outcome,
                        payload,
                        ..
                    } => Some((
                        capability,
                        outcome,
                        payload.as_text().unwrap_or_default().to_string(),
                    )),
                    _ => None,
                },
                DecodedEvent::Unknown { .. } => None,
            })
            .collect()
    }

    /// The `loads` of every result row for `capability`, in journal order.
    pub(crate) fn loads_of(
        journal: &MemoryJournal,
        capability: CapabilityId,
    ) -> Vec<Vec<CapabilityId>> {
        journal
            .load(key())
            .unwrap()
            .into_iter()
            .filter_map(|row| match row {
                DecodedEvent::Known(e) => match e.body {
                    EventBody::CapabilityResult {
                        capability: c,
                        loads,
                        ..
                    } if c == capability => Some(loads),
                    _ => None,
                },
                DecodedEvent::Unknown { .. } => None,
            })
            .collect()
    }

    pub(crate) const NOT_LOADED: &str = "run_kpi is not loaded right now. Call search_tools with group \"bi\" or a query to load it, then call it again.";

    #[tokio::test]
    async fn the_snapshot_lists_core_and_loaded_tools() {
        let model = Viewing::new(vec![
            call(
                CapabilityId::SearchTools,
                serde_json::json!({ "group": "bi" }),
            ),
            said("loaded"),
        ]);
        let journal = MemoryJournal::new();
        let (handle, mut out) =
            spawn(config(model, stubs(Some(bi(10, 20))), journal.clone())).unwrap();
        handle.frame(message("kpi?", 1)).await.unwrap();
        until_terminal(&mut out).await;

        let tools = handle.snapshot().await.unwrap().tools;
        assert_eq!(
            tools,
            crate::handle::ToolsInView {
                core: set(&[id("get_ticket"), CapabilityId::SearchTools])
                    .into_iter()
                    .collect(),
                loaded: vec![crate::handle::LoadedTool {
                    capability: id("run_kpi"),
                    group: "bi".to_string(),
                    loaded_run: 1,
                    last_used_run: 1,
                }],
                runs: 1,
            }
        );
    }

    #[tokio::test]
    async fn without_a_policy_every_tool_is_core() {
        let model = Viewing::new(vec![said("hi")]);
        let (handle, mut out) = spawn(config(model, stubs(None), MemoryJournal::new())).unwrap();
        handle.frame(message("hello", 1)).await.unwrap();
        until_terminal(&mut out).await;

        let tools = handle.snapshot().await.unwrap().tools;
        assert_eq!(
            tools.core,
            set(&[id("get_ticket"), id("run_kpi")])
                .into_iter()
                .collect::<Vec<_>>()
        );
        assert!(tools.loaded.is_empty());
        assert_eq!(tools.runs, 1);
    }

    #[tokio::test]
    async fn without_a_policy_every_described_tool_is_offered() {
        let model = Viewing::new(vec![said("hi")]);
        let views = Arc::clone(&model.views);
        let journal = MemoryJournal::new();
        let (handle, mut out) = spawn(config(model, stubs(None), journal.clone())).unwrap();
        handle.frame(message("hello", 1)).await.unwrap();
        until_terminal(&mut out).await;

        assert_eq!(
            *views.lock().unwrap(),
            [set(&[id("get_ticket"), id("run_kpi")])]
        );
    }

    #[tokio::test]
    async fn a_deferred_tool_is_refused_until_search_tools_loads_it() {
        let model = Viewing::new(vec![
            call(id("run_kpi"), serde_json::json!({})),
            call(
                CapabilityId::SearchTools,
                serde_json::json!({ "group": "bi" }),
            ),
            call(id("run_kpi"), serde_json::json!({})),
            said("done"),
        ]);
        let views = Arc::clone(&model.views);
        let journal = MemoryJournal::new();
        let (handle, mut out) =
            spawn(config(model, stubs(Some(bi(10, 20))), journal.clone())).unwrap();
        handle.frame(message("what is the kpi?", 1)).await.unwrap();
        until_terminal(&mut out).await;

        let core = set(&[id("get_ticket"), CapabilityId::SearchTools]);
        let loaded = set(&[id("get_ticket"), id("run_kpi"), CapabilityId::SearchTools]);
        assert_eq!(
            *views.lock().unwrap(),
            [core.clone(), core, loaded.clone(), loaded]
        );

        let results = results(&journal);
        assert_eq!(results.len(), 3, "{results:?}");
        assert_eq!(
            results[0],
            (id("run_kpi"), Outcome::Failed, NOT_LOADED.to_string())
        );
        assert_eq!(results[1].0, CapabilityId::SearchTools);
        assert!(
            results[1].2.starts_with("Loaded 1 tool;"),
            "{}",
            results[1].2
        );
        assert_eq!(
            results[2],
            (id("run_kpi"), Outcome::Ok, "run_kpi ran".to_string())
        );
        assert_eq!(
            loads_of(&journal, CapabilityId::SearchTools),
            [vec![id("run_kpi")]]
        );
        assert_eq!(
            loads_of(&journal, id("run_kpi")),
            [Vec::<CapabilityId>::new(), Vec::new()]
        );
    }

    pub(crate) fn unloaded(journal: &MemoryJournal) -> Vec<Vec<CapabilityId>> {
        journal
            .load(key())
            .unwrap()
            .into_iter()
            .filter_map(|row| match row {
                DecodedEvent::Known(e) => match e.body {
                    EventBody::ToolsUnloaded { tools, .. } => Some(tools),
                    _ => None,
                },
                DecodedEvent::Unknown { .. } => None,
            })
            .collect()
    }

    #[tokio::test]
    async fn cleanup_at_a_later_run_journals_the_drop_and_refuses_again() {
        let model = Viewing::new(vec![
            call(
                CapabilityId::SearchTools,
                serde_json::json!({ "group": "bi" }),
            ),
            call(id("run_kpi"), serde_json::json!({})),
            said("42"),
            call(id("run_kpi"), serde_json::json!({})),
            said("not loaded"),
        ]);
        let views = Arc::clone(&model.views);
        let journal = MemoryJournal::new();
        // A limit of zero and one idle run: whatever run 1 used is dropped as
        // run 2 opens.
        let (handle, mut out) =
            spawn(config(model, stubs(Some(bi(0, 1))), journal.clone())).unwrap();
        handle.frame(message("kpi?", 1)).await.unwrap();
        until_terminal(&mut out).await;

        assert!(unloaded(&journal).is_empty(), "nothing drops inside a run");

        handle.frame(message("again?", 2)).await.unwrap();
        until_terminal(&mut out).await;

        assert_eq!(unloaded(&journal), [vec![id("run_kpi")]]);
        let views = views.lock().unwrap().clone();
        assert_eq!(
            views[3],
            set(&[id("get_ticket"), CapabilityId::SearchTools])
        );
        let last = results(&journal).pop().unwrap();
        assert_eq!(
            last,
            (id("run_kpi"), Outcome::Failed, NOT_LOADED.to_string())
        );

        let kinds = crate::handle::tests::kinds(&journal);
        let second_message = kinds
            .iter()
            .enumerate()
            .filter(|(_, k)| **k == "user_message")
            .nth(1)
            .unwrap()
            .0;
        let drop = kinds.iter().position(|k| *k == "tools_unloaded").unwrap();
        let next_call = second_message
            + kinds[second_message..]
                .iter()
                .position(|k| *k == "tool_call")
                .unwrap();
        assert!(
            second_message < drop && drop < next_call,
            "the drop is written before the run's first model call: {kinds:?}"
        );
    }

    #[tokio::test]
    async fn a_restart_writes_the_drop_the_last_process_decided() {
        let journal = MemoryJournal::new();
        {
            // Run 1 loads and uses run_kpi; run 2 opens under a limit that
            // drops nothing.
            let model = Viewing::new(vec![
                call(
                    CapabilityId::SearchTools,
                    serde_json::json!({ "group": "bi" }),
                ),
                call(id("run_kpi"), serde_json::json!({})),
                said("42"),
                said("still here"),
            ]);
            let (handle, mut out) =
                spawn(config(model, stubs(Some(bi(10, 1))), journal.clone())).unwrap();
            handle.frame(message("kpi?", 1)).await.unwrap();
            until_terminal(&mut out).await;
            handle.frame(message("again?", 2)).await.unwrap();
            until_terminal(&mut out).await;
        }
        assert!(unloaded(&journal).is_empty());

        // Replayed under a limit of zero, run 2's opening now decides a drop
        // that no row records: the state a process dies in between folding
        // the run's opening and writing its drop.
        let (handle, _out) = spawn(config(
            Viewing::new(vec![]),
            stubs(Some(bi(0, 1))),
            journal.clone(),
        ))
        .unwrap();
        handle.snapshot().await.unwrap();
        assert_eq!(unloaded(&journal), [vec![id("run_kpi")]]);
        drop(handle);

        let (handle, _out) = spawn(config(
            Viewing::new(vec![]),
            stubs(Some(bi(0, 1))),
            journal.clone(),
        ))
        .unwrap();
        handle.snapshot().await.unwrap();
        assert_eq!(
            unloaded(&journal),
            [vec![id("run_kpi")]],
            "written once, not per restart"
        );
    }

    /// A program that calls `run_kpi` once and returns what it saw.
    struct CallsKpi;

    impl golem_core::executor::ScriptPort for CallsKpi {
        fn run(
            &self,
            _: &str,
            host: &mut dyn golem_core::executor::ScriptHost,
        ) -> golem_core::executor::ScriptRun {
            let seen = host
                .call("run_kpi", serde_json::json!({}))
                .unwrap_or_else(|abort| serde_json::json!({ "aborted": abort.0 }));
            golem_core::executor::ScriptRun {
                result: Ok(seen),
                stdout: String::new(),
            }
        }
    }

    /// A program reaches what the model could call when it was dispatched:
    /// `run_kpi` only once `search_tools` has loaded it.
    #[tokio::test(flavor = "multi_thread")]
    async fn a_program_reaches_a_deferred_tool_only_once_it_is_loaded() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let ran = Arc::new(AtomicUsize::new(0));
        let mut tools = crate::tools::Tools::new();
        tools
            .add_text("get_ticket", |_| async { "get_ticket ran".to_string() })
            .unwrap();
        tools.describe("get_ticket", "A stub.", &[]).unwrap();
        let count = Arc::clone(&ran);
        tools
            .add_text("run_kpi", move |_| {
                let count = Arc::clone(&count);
                async move {
                    count.fetch_add(1, Ordering::SeqCst);
                    "run_kpi ran".to_string()
                }
            })
            .unwrap();
        tools.describe("run_kpi", "A stub.", &[]).unwrap();
        crate::tools::run_code(&mut tools, Arc::new(CallsKpi), 8).unwrap();
        super::install(&mut tools, bi(10, 20)).unwrap();

        let program = serde_json::json!({ "program": "run_kpi()" });
        let model = Viewing::new(vec![
            call(CapabilityId::RunCode, program.clone()),
            call(
                CapabilityId::SearchTools,
                serde_json::json!({ "group": "bi" }),
            ),
            call(CapabilityId::RunCode, program),
            said("done"),
        ]);
        let journal = MemoryJournal::new();
        let (handle, mut out) = spawn(config(model, tools, journal.clone())).unwrap();
        handle.frame(message("what is the kpi?", 1)).await.unwrap();
        until_terminal(&mut out).await;

        let seen: Vec<serde_json::Value> = results(&journal)
            .into_iter()
            .filter(|(capability, _, _)| *capability == CapabilityId::RunCode)
            .map(|(_, _, text)| serde_json::from_str::<serde_json::Value>(&text).unwrap())
            .map(|out| out["value"].clone())
            .collect();
        assert_eq!(seen.len(), 2, "{seen:?}");
        assert_eq!(
            seen[0],
            serde_json::json!({ "ok": false, "text": "unknown capability" })
        );
        assert_eq!(seen[1]["ok"], true, "{seen:?}");
        assert_eq!(ran.load(Ordering::SeqCst), 1);
    }
}
