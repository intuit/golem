//! Parent session tools, delegation wiring, and supervision prose.

use std::sync::Arc;
use std::time::Duration;

use tokio::sync::Notify;

use golem::journal::MemoryJournal;
use golem::session::delegate::{self, Delegation, Profiles, Prose};
use golem::session::models::{Models, SharedModel};
use golem::session::supervise;
use golem::session::tools::Tools;
use golem::session::QUEUE_DEADLINE;

use crate::stage::Script;

/// Build the parent tool table and register `delegate` on it.
///
/// When `run_tests` is false, scene 2 can show that `hands` cannot name a tool
/// the parent does not hold.
/// When `run_tests_hold` is set, `run_tests` blocks until it is notified.
pub fn tools(
    models: &Models,
    journal: MemoryJournal,
    run_tests: bool,
    run_tests_sleep: Duration,
    run_tests_hold: Option<Arc<Notify>>,
) -> anyhow::Result<Tools> {
    let mut tools = Tools::new();
    tools
        .add_text("search_docs", |_| async {
            "docs/architecture/delegation.md: authority narrows per call.".to_string()
        })
        .map_err(anyhow::Error::msg)?;
    tools
        .describe(
            "search_docs",
            "Search the internal engineering docs.",
            &[("query", "What to search for.")],
        )
        .map_err(anyhow::Error::msg)?;
    tools
        .add_text("read_files", |_| async {
            "(pretend file body)".to_string()
        })
        .map_err(anyhow::Error::msg)?;
    tools
        .describe(
            "read_files",
            "Read a file from the repository by path.",
            &[("path", "Repository-relative path.")],
        )
        .map_err(anyhow::Error::msg)?;
    if run_tests {
        tools
            .add_text("run_tests", move |_| {
                let delay = run_tests_sleep;
                let hold = run_tests_hold.clone();
                async move {
                    if let Some(gate) = hold {
                        gate.notified().await;
                    } else {
                        tokio::time::sleep(delay).await;
                    }
                    "42 passed".to_string()
                }
            })
            .map_err(anyhow::Error::msg)?;
        tools
            .describe(
                "run_tests",
                "Run the test suite. Slow.",
                &[("suite", "Which suite, or 'all'.")],
            )
            .map_err(anyhow::Error::msg)?;
    }

    let delegation = Delegation {
        models: models.clone(),
        profiles: Profiles::one(
            "You are a focused engineering assistant. Answer the task you were given \
             and stop. You cannot see the conversation that sent you, so do not refer \
             to it.",
            tools.clone(),
        ),
        prose: Prose {
            morals: String::new(),
            hands_heading: "Tools you may call: ".to_string(),
            allowance_heading: String::new(),
            closing_heading: String::new(),
            resume: String::new(),
        },
        journal,
        queue_deadline: QUEUE_DEADLINE,
        check_in: None,
        ask_deadline: Duration::from_secs(600),
    };
    supervise::install(&mut tools, delegation, supervision_words(models))
        .map_err(anyhow::Error::msg)?;
    Ok(tools)
}

/// Register scripted models under the names scenes pass in `delegate`'s `model`.
pub fn models(parent: Arc<Script>, child: Arc<Script>) -> Models {
    let mut models = Models::new("parent");
    models.add("parent", {
        let parent = parent.clone();
        move |_| Arc::new(parent.as_ref().clone()) as SharedModel
    });
    models.add("child", {
        let child = child.clone();
        move |_| Arc::new(child.as_ref().clone()) as SharedModel
    });
    models
}

fn delegate_description(models: &Models) -> String {
    format!(
        "Hand a sub-task to a sub agent with its own clean context and get back \
         only its report. It calls tools itself: whatever you list in `{hands}` \
         it can run, so the raw output — test logs, file bodies, issue dumps — is \
         gathered and judged in its context rather than filling this one. Reach \
         for this by default for anything needing more than one tool call, and \
         for any job whose evidence you would only summarise anyway. The sub \
         agent CANNOT see this conversation: `{task}` must repeat every \
         instruction and constraint it needs, including the user's own words, or \
         it will not know what you mean. Often slow; it can be backgrounded, and \
         several can run at once. Available models: {names} (default {default}). \
         Prefer the default; name a stronger model only when the sub-task turns \
         on subtle reasoning, and always use the model the user asked for if they \
         named one.",
        hands = delegate::arg::HANDS,
        task = delegate::arg::TASK,
        names = models.names().join(", "),
        default = models.default_name(),
    )
}

fn delegate_args() -> Vec<(&'static str, String)> {
    vec![
        (
            delegate::arg::TASK,
            "The complete, self-contained job. Repeat the user's instructions \
             verbatim rather than summarising them."
                .into(),
        ),
        (
            delegate::arg::PERSONA,
            "Who the sub agent should be, e.g. 'You are a reviewer. Read only.' \
             Leave empty to use the default."
                .into(),
        ),
        (
            delegate::arg::HANDS,
            "Tool names the sub agent may call, comma separated. Must be tools \
             you have yourself. List everything the job could need, including \
             slow ones like run_tests — it cannot ask you for more later, and a \
             sub agent without the tool for its task can only report that it \
             could not do it."
                .into(),
        ),
        (
            delegate::arg::GLOBS,
            "Path globs, inside your own. Leave empty to inherit yours.".into(),
        ),
        (
            delegate::arg::MODEL,
            "Which model to run it on. Leave empty for the default.".into(),
        ),
    ]
}

fn supervision_words(models: &Models) -> supervise::Words {
    use supervise::{arg, Spec, Words};
    let id = (arg::ID, "The sub agent's id, from list_sub_agents.");
    let spec = |d: &str, args: Vec<(&'static str, &str)>| Spec {
        description: d.to_string(),
        args: args.into_iter().map(|(k, v)| (k, v.to_string())).collect(),
    };
    Words {
        delegate: Spec {
            description: delegate_description(models),
            args: delegate_args(),
        },
        list: spec(
            "List the sub agents you started: id, state, spend, task.",
            vec![],
        ),
        check: spec(
            "See one sub agent's state, question, calls, and last words.",
            vec![id],
        ),
        read: spec(
            "Read one sub agent's tool result in full; untrusted.",
            vec![
                id,
                (
                    arg::CALL,
                    "Which call, from check_sub_agent. Empty for its last words.",
                ),
            ],
        ),
        steer: spec(
            "Send a sub agent a message, or answer its question.",
            vec![
                id,
                (arg::TEXT, "What to tell it."),
                (arg::INTERRUPT, "true to cut in now."),
            ],
        ),
        cancel: spec("Stop a sub agent.", vec![id]),
        ask_parent: spec(
            "Ask the agent that sent you a question you cannot go on without.",
            vec![(arg::QUESTION, "The question.")],
        ),
        give_up: spec(
            "Stop because you cannot do this task.",
            vec![(arg::REASON, "Why, specifically.")],
        ),
        asked: "A sub agent is asking you something; read it with check_sub_agent. Sub agent"
            .to_string(),
        check_in: "Progress on sub agent".to_string(),
        no_answer: "No answer came; carry on with your best judgement.".to_string(),
        too_many: "No more questions; carry on, or call give_up.".to_string(),
    }
}
