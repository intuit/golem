//! Integration tests for prompt management: structured assembly parity, frontmatter
//! `requires` gating, Markdown AST tool-reference linting, `max_bytes`,
//! vendored SHA-256 pins, word presets, and multi-variant `prompt.lock`.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use golem_agent::prompt_lock::{self, LOCK_FILE_NAME};
use golem_agent::{Agent, Base};
use golem_core::journal::MemoryJournal;
use golem_core::model::ScriptedModel;
use golem_core::prompt::sha256_hex;
use golem_core::protocol::Disclosure;
use golem_core::trace::Tracing;
use golem_core::types::{SessionId, SessionKey, SubjectId, TenantId, TrustedScope};
use golem_session::models::Models;
use golem_session::tools::Tools;
use golem_session::Memory;

fn write_minimal_mcp(dir: &Path) {
    fs::write(
        dir.join("mcp.toml"),
        r#"[servers.bi]
url = "http://fixture"
auth = "none"

[servers.bi.tools.run_query]
description = "Run a read-only query."
mutating = false

[servers.bi.tools.write_report]
description = "Write a report."
mutating = true
"#,
    )
    .unwrap();
}

#[test]
fn structured_sections_match_reference_loader_byte_for_byte() {
    let tmp = tempfile::tempdir().unwrap();
    write_minimal_mcp(tmp.path());
    fs::create_dir_all(tmp.path().join("vendor/prompts/voice")).unwrap();
    fs::create_dir_all(tmp.path().join("vendor/prompts/behaviors")).unwrap();
    fs::create_dir_all(tmp.path().join("prompts")).unwrap();

    let role = "You are a helpful financial builder.\n";
    let voice_a = "Keep sentences clear and direct.\n";
    let voice_b = "Never leak internal tool names.\n";
    let task = "Build the requested dashboard.\n";

    fs::write(tmp.path().join("vendor/prompts/role.md"), role).unwrap();
    fs::write(tmp.path().join("vendor/prompts/voice/voice.md"), voice_a).unwrap();
    fs::write(
        tmp.path().join("vendor/prompts/voice/guardrails.md"),
        voice_b,
    )
    .unwrap();
    fs::write(tmp.path().join("prompts/task.md"), task).unwrap();

    let role_sha = sha256_hex(role.as_bytes());
    fs::write(
        tmp.path().join("agent.toml"),
        format!(
            r#"[agent]
id = "prompt-parity"

[soul]
role = "vendor/prompts/role.md"
voice = ["vendor/prompts/voice/voice.md", "vendor/prompts/voice/guardrails.md"]
behaviors = []
task = ["prompts/task.md"]
max_bytes = 2000

[[prompt.vendor]]
path = "vendor/prompts/role.md"
sha256 = "{role_sha}"
source = "sample-prompts@main"

[hands]
mcp = "mcp.toml"
tools = ["run_query"]

[budget]
model_calls = 10
tool_calls = 20
"#
        ),
    )
    .unwrap();

    let agent = Agent::load(tmp.path(), &["default"]).unwrap();
    // Exact byte output of the reference prompt loader when
    // `behaviors` is empty (its `# Behaviors` heading is stripped completely).
    let expected = "# Role\n\nYou are a helpful financial builder.\n\n\
                    # Voice\n\nKeep sentences clear and direct.\n\n\
                    Never leak internal tool names.\n\n\
                    # Task\n\nBuild the requested dashboard.\n";
    assert_eq!(agent.prompt(), expected);
    assert_eq!(
        agent.frozen_prompt().hash(),
        sha256_hex(expected.as_bytes())
    );
}

#[test]
fn vendored_file_sha256_mismatch_fails_load() {
    let tmp = tempfile::tempdir().unwrap();
    write_minimal_mcp(tmp.path());
    fs::create_dir_all(tmp.path().join("prompts")).unwrap();
    fs::write(tmp.path().join("prompts/main.md"), "Hello.\n").unwrap();
    fs::write(
        tmp.path().join("agent.toml"),
        r#"[agent]
id = "bad-vendor"

[soul]
prompt = ["prompts/main.md"]

[[prompt.vendor]]
path = "prompts/main.md"
sha256 = "0000000000000000000000000000000000000000000000000000000000000000"

[hands]
mcp = "mcp.toml"
tools = ["run_query"]

[budget]
model_calls = 10
tool_calls = 20
"#,
    )
    .unwrap();

    let errs = Agent::load(tmp.path(), &["default"]).err().unwrap();
    assert!(
        errs.iter()
            .any(|e| e.message.contains("vendored file sha256 mismatch")),
        "{errs:?}"
    );
}

#[test]
fn multi_variant_requires_gating_ast_lint_and_prompt_lock_round_trip() {
    let tmp = tempfile::tempdir().unwrap();
    write_minimal_mcp(tmp.path());
    fs::create_dir_all(tmp.path().join("prompts")).unwrap();

    fs::write(
        tmp.path().join("prompts/base.md"),
        "Use `run_query` to inspect metrics. Return JSON {\"ok\": true}.\n",
    )
    .unwrap();
    fs::write(
        tmp.path().join("prompts/writer.md"),
        "---\nrequires: [write_report]\n---\n\nCall `write_report` to publish results.\n",
    )
    .unwrap();

    fs::write(
        tmp.path().join("agent.toml"),
        r#"[agent]
id = "multi-variant"

[soul]
prompt = ["prompts/base.md", "prompts/writer.md"]
max_bytes = 500

[[prompt.variants]]
name = "read-only"
disabled_tools = ["write_report"]
facts = { role = "viewer" }

[hands]
mcp = "mcp.toml"
tools = ["run_query", "write_report"]

[budget]
model_calls = 10
tool_calls = 20
"#,
    )
    .unwrap();

    let agent = Agent::load(tmp.path(), &["default"]).unwrap();
    let default_v = agent.prompt_variant("default").unwrap();
    let ro_v = agent.prompt_variant("read-only").unwrap();
    assert!(default_v.frozen.render().contains("write_report"));
    assert!(!ro_v.frozen.render().contains("write_report"));

    // Write prompt.lock, verify it, and confirm no unbundled warning for prompt.lock.
    let lock_path = prompt_lock::write_lock(tmp.path(), &agent).unwrap();
    assert!(lock_path.ends_with(LOCK_FILE_NAME));
    prompt_lock::verify_lock(tmp.path(), &agent, None).unwrap();
    prompt_lock::verify_lock(tmp.path(), &agent, Some("read-only")).unwrap();
    assert_eq!(prompt_lock::diff_lock(tmp.path(), &agent).unwrap(), None);

    let reloaded = Agent::load(tmp.path(), &["default"]).unwrap();
    assert!(
        !reloaded
            .warnings()
            .iter()
            .any(|w| w.contains(LOCK_FILE_NAME)),
        "prompt.lock must not trigger unbundled warning: {:?}",
        reloaded.warnings()
    );

    // Mutate a prompt fragment -> verify_lock must fail and diff_lock must report drift.
    fs::write(
        tmp.path().join("prompts/base.md"),
        "Use `run_query` to inspect metrics carefully.\n",
    )
    .unwrap();
    let drifted = Agent::load(tmp.path(), &["default"]).unwrap();
    let lock_errs = prompt_lock::verify_lock(tmp.path(), &drifted, None)
        .err()
        .unwrap();
    assert!(
        lock_errs.iter().any(|e| e.message.contains("is stale")),
        "{lock_errs:?}"
    );
    let diff = prompt_lock::diff_lock(tmp.path(), &drifted)
        .unwrap()
        .unwrap();
    assert!(diff.contains("~ variant default:"));
    assert!(diff.contains("~ variant read-only:"));

    // Runtime Agent::config drops `writer.md` automatically when `write_report` is withheld.
    let mut offered = Tools::new();
    offered
        .add_text("run_query", |_| async { "ok".into() })
        .unwrap();
    offered.describe("run_query", "Query.", &[]).unwrap();
    let mut models = Models::new("default");
    models.add("default", |_| Arc::new(ScriptedModel { events: vec![] }));
    let cfg = drifted
        .config(
            &offered,
            &models,
            Base {
                journal: MemoryJournal::new(),
                key: SessionKey {
                    tenant: TenantId::from_raw(1),
                    subject: SubjectId::from_raw(1),
                    session: SessionId::from_raw(1),
                },
                scope: TrustedScope::resolve(
                    TenantId::from_raw(1),
                    SubjectId::from_raw(1),
                    SessionId::from_raw(1),
                    Vec::new(),
                    0,
                ),
                queue_deadline: Duration::from_secs(30),
                replay_turns: 0,
                disclose: Disclosure::default(),
                memory: Memory::default(),
                trace: Tracing::off(),
            },
        )
        .unwrap();
    assert!(!cfg.prompt.contains("write_report"));
    assert!(cfg.prompt_config.frozen.is_some());
}

#[test]
fn included_fragment_referencing_unavailable_tool_in_variant_fails_ast_lint() {
    let tmp = tempfile::tempdir().unwrap();
    write_minimal_mcp(tmp.path());
    fs::create_dir_all(tmp.path().join("prompts")).unwrap();

    // Fragment only requires `run_query`, yet its body references `write_report` in code span.
    fs::write(
        tmp.path().join("prompts/leaky.md"),
        "---\nrequires: [run_query]\n---\n\nRun `run_query`, then save with `write_report`.\n",
    )
    .unwrap();
    fs::write(
        tmp.path().join("agent.toml"),
        r#"[agent]
id = "leaky"

[soul]
prompt = ["prompts/leaky.md"]

[[prompt.variants]]
name = "read-only"
disabled_tools = ["write_report"]

[hands]
mcp = "mcp.toml"
tools = ["run_query", "write_report"]

[budget]
model_calls = 10
tool_calls = 20
"#,
    )
    .unwrap();

    let errs = Agent::load(tmp.path(), &["default"]).err().unwrap();
    assert!(
        errs.iter().any(|e| {
            e.file == "prompts/leaky.md"
                && e.message.contains("read-only")
                && e.message.contains("write_report")
        }),
        "{errs:?}"
    );
}

#[test]
fn max_bytes_unresolved_placeholder_and_unreferenced_prompt_fail_load() {
    let tmp = tempfile::tempdir().unwrap();
    write_minimal_mcp(tmp.path());
    fs::create_dir_all(tmp.path().join("prompts")).unwrap();
    fs::write(
        tmp.path().join("prompts/main.md"),
        "Hello {missing_var}, this prompt is intentionally longer than ten bytes.\n",
    )
    .unwrap();
    fs::write(tmp.path().join("prompts/orphan.md"), "Orphan.\n").unwrap();
    fs::write(
        tmp.path().join("agent.toml"),
        r#"[agent]
id = "lints"

[soul]
prompt = ["prompts/main.md"]
max_bytes = 10

[hands]
mcp = "mcp.toml"
tools = ["run_query"]

[budget]
model_calls = 10
tool_calls = 20
"#,
    )
    .unwrap();

    let errs = Agent::load(tmp.path(), &["default"]).err().unwrap();
    assert!(
        errs.iter()
            .any(|e| e.message.contains("unresolved prompt placeholder")),
        "{errs:?}"
    );
    assert!(
        errs.iter()
            .any(|e| e.message.contains("[soul] max_bytes exceeded")),
        "{errs:?}"
    );
    assert!(
        errs.iter()
            .any(|e| e.file == "prompts/orphan.md" && e.message.contains("unreferenced")),
        "{errs:?}"
    );
}

#[test]
fn words_preset_with_partial_override_materializes_into_lock_and_bundle() {
    let tmp = tempfile::tempdir().unwrap();
    write_minimal_mcp(tmp.path());
    fs::create_dir_all(tmp.path().join("prompts")).unwrap();
    fs::create_dir_all(tmp.path().join("skills")).unwrap();
    fs::write(tmp.path().join("prompts/main.md"), "Use `run_query`.\n").unwrap();
    fs::write(
        tmp.path().join("skills/tip.md"),
        "---\ndescription: Quick tip.\n---\n\nTip body.\n",
    )
    .unwrap();
    fs::write(
        tmp.path().join("words.toml"),
        "[load_skill]\ndescription = \"Custom skill loader.\"\n",
    )
    .unwrap();
    fs::write(
        tmp.path().join("agent.toml"),
        r#"[agent]
id = "preset-agent"

[soul]
prompt = ["prompts/main.md"]

[hands]
mcp = "mcp.toml"
tools = ["run_query"]

[skills]
dir = "skills"

[words]
preset = "standard-v1"
file = "words.toml"

[budget]
model_calls = 10
tool_calls = 20
"#,
    )
    .unwrap();

    let agent = Agent::load(tmp.path(), &["default"]).unwrap();
    assert_eq!(
        agent
            .words()
            .unwrap()
            .load_skill
            .as_ref()
            .unwrap()
            .description,
        "Custom skill loader."
    );
    let lock = prompt_lock::build_lock(&agent);
    let default_v = &lock.variants["default"];
    assert!(default_v.words_sha256.is_some());
    assert!(default_v
        .words_toml
        .as_deref()
        .unwrap()
        .contains("Custom skill loader."));
}
