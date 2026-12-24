#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::fs;
use std::path::Path;
use std::process::{Command, Output};

use golem::journal::JournalPort;
use golem::types::{
    Class, ClientMsgId, EpochId, EventBody, EventId, EventSource, JournalEvent, Payload, Seq,
    SessionId, SessionKey, SubjectId, TenantId,
};
use golem_journal_sqlite::open as sqlite;
use tempfile::TempDir;

fn cli() -> Command {
    Command::new(env!("CARGO_BIN_EXE_golem"))
}

fn run(args: &[&str]) -> Output {
    cli().args(args).output().expect("run golem CLI")
}

fn stdout(output: &Output) -> String {
    String::from_utf8_lossy(&output.stdout).into_owned()
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn write_agent(dir: &Path, prompt: &str) {
    fs::create_dir_all(dir).unwrap();
    fs::write(
        dir.join("agent.toml"),
        "[agent]\nid = \"cli-fixture\"\n\n[soul]\nprompt = [\"prompt.md\"]\n\n[hands]\nmcp = \"mcp.toml\"\ntools = []\n\n[budget]\nmodel_calls = 12\ntool_calls = 24\n",
    )
    .unwrap();
    fs::write(dir.join("mcp.toml"), "").unwrap();
    fs::write(dir.join("prompt.md"), prompt).unwrap();
}

fn database(temp: &TempDir) -> String {
    format!("sqlite:{}", temp.path().join("journal.db").display())
}

fn seed_session(dsn: &str, session: u128, text: &str) {
    let journal = sqlite(dsn).expect("open SQLite journal");
    let key = SessionKey::new(
        TenantId::from_raw(1),
        SubjectId::from_raw(1),
        SessionId::from_raw(session),
    );
    journal
        .append_input(JournalEvent {
            event_id: EventId::from_raw(1),
            key,
            seq: Seq::ZERO,
            epoch: EpochId::INITIAL,
            fence: None,
            injected_at_boundary: None,
            timestamp_ms: None,
            body: EventBody::UserMessage {
                text: Payload::inline_text(text, Class::CustomerContent),
                interrupt: false,
                client_msg_id: ClientMsgId::from_raw(1),
                source: EventSource::Transport,
                attachments: Vec::new(),
            },
        })
        .expect("seed input event");
}

#[test]
fn init_creates_a_minimal_agent_and_refuses_to_overwrite_it() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path().join("new-agent");
    let created = run(&["init", dir.to_str().unwrap()]);
    assert!(created.status.success(), "{}", stderr(&created));
    let config = fs::read_to_string(dir.join("agent.toml")).unwrap();
    assert!(config.contains("[agent]"), "{config}");
    let files_before = fs::read_dir(&dir).unwrap().count();

    let repeated = run(&["init", dir.to_str().unwrap()]);
    assert!(
        !repeated.status.success(),
        "init must not overwrite an agent"
    );
    assert_eq!(fs::read_to_string(dir.join("agent.toml")).unwrap(), config);
    assert_eq!(fs::read_dir(&dir).unwrap().count(), files_before);
}

#[test]
fn prompt_render_inspect_bless_and_diff_cover_the_lock_lifecycle() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path().join("agent");
    write_agent(&dir, "Answer with care.\n");

    let rendered = run(&["agent", "prompt", dir.to_str().unwrap(), "--render"]);
    assert!(rendered.status.success(), "{}", stderr(&rendered));
    assert_eq!(stdout(&rendered), "Answer with care.");

    let inspected = run(&["agent", "prompt", dir.to_str().unwrap(), "--inspect"]);
    assert!(inspected.status.success(), "{}", stderr(&inspected));
    assert!(
        stdout(&inspected).contains("default"),
        "{}",
        stdout(&inspected)
    );

    let missing_lock = run(&["agent", "prompt", dir.to_str().unwrap(), "--diff"]);
    assert!(!missing_lock.status.success());

    let blessed = run(&["agent", "prompt", dir.to_str().unwrap(), "--bless"]);
    assert!(blessed.status.success(), "{}", stderr(&blessed));
    assert!(dir.join("prompt.lock").is_file());
    let clean_diff = run(&["agent", "prompt", dir.to_str().unwrap(), "--diff"]);
    assert!(clean_diff.status.success(), "{}", stderr(&clean_diff));

    fs::write(dir.join("prompt.md"), "A changed answer.\n").unwrap();
    let changed_diff = run(&["agent", "prompt", dir.to_str().unwrap(), "--diff"]);
    assert!(!changed_diff.status.success());
    let changed = stdout(&changed_diff);
    assert!(changed.contains("differs"), "{changed}");
}

#[test]
fn prompt_rejects_an_undeclared_variant() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path().join("agent");
    write_agent(&dir, "One prompt.\n");

    let result = run(&[
        "agent",
        "prompt",
        dir.to_str().unwrap(),
        "--render",
        "--variant",
        "missing",
    ]);
    assert!(!result.status.success());
    assert!(stderr(&result).contains("missing"), "{}", stderr(&result));
}

#[test]
fn schema_writes_all_editor_files_and_rejects_a_file_as_its_directory() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path().join("schemas");
    let result = run(&["agent", "schema", dir.to_str().unwrap()]);
    assert!(result.status.success(), "{}", stderr(&result));
    for name in [
        "agent.schema.json",
        "profile.schema.json",
        "words.schema.json",
        "mcp.schema.json",
    ] {
        let schema = fs::read_to_string(dir.join(name)).unwrap();
        let value: serde_json::Value = serde_json::from_str(&schema).unwrap();
        assert!(value.is_object(), "{name} is not a JSON object");
    }

    let file = temp.path().join("not-a-directory");
    fs::write(&file, "occupied").unwrap();
    let failed = run(&["agent", "schema", file.to_str().unwrap()]);
    assert!(!failed.status.success());
}

#[test]
fn check_verifies_a_bundle_hash_and_rejects_bad_agents_and_hashes() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path().join("agent");
    write_agent(&dir, "Stable prompt.\n");

    let checked = run(&["agent", "check", dir.to_str().unwrap()]);
    assert!(checked.status.success(), "{}", stderr(&checked));
    let text = stdout(&checked);
    let hash = text
        .split_whitespace()
        .find(|word| word.len() == 64 && word.bytes().all(|b| b.is_ascii_hexdigit()))
        .expect("check output includes the bundle hash");
    let verified = run(&["agent", "check", dir.to_str().unwrap(), "--verify", hash]);
    assert!(verified.status.success(), "{}", stderr(&verified));

    let mismatch = run(&[
        "agent",
        "check",
        dir.to_str().unwrap(),
        "--verify",
        &"0".repeat(64),
    ]);
    assert!(!mismatch.status.success());

    fs::write(dir.join("agent.toml"), "[agent\nid = \"broken\"\n").unwrap();
    let invalid = run(&["agent", "check", dir.to_str().unwrap()]);
    assert!(!invalid.status.success());
}

#[test]
fn session_list_replay_and_explain_read_a_sqlite_journal() {
    let temp = tempfile::tempdir().unwrap();
    let dsn = database(&temp);
    seed_session(&dsn, 42, "find the project status");

    let listed = run(&["session", "list", "--database", &dsn]);
    assert!(listed.status.success(), "{}", stderr(&listed));
    assert!(stdout(&listed).contains("42"), "{}", stdout(&listed));

    let replayed = run(&["session", "replay", "42", "--database", &dsn]);
    assert!(replayed.status.success(), "{}", stderr(&replayed));
    assert!(stdout(&replayed).contains("find the project status"));

    let explained = run(&["session", "explain", "42", "--database", &dsn]);
    assert!(explained.status.success(), "{}", stderr(&explained));
    assert!(stdout(&explained).contains("find the project status"));
}

#[test]
fn agent_stats_reports_a_missing_session_and_rejects_an_invalid_agent() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path().join("agent");
    write_agent(&dir, "A prompt.\n");
    let dsn = database(&temp);

    let result = run(&[
        "agent",
        "stats",
        dir.to_str().unwrap(),
        "--session",
        "9",
        "--database",
        &dsn,
    ]);
    assert!(!result.status.success());
    assert!(stderr(&result).contains("search"), "{}", stderr(&result));

    fs::write(dir.join("agent.toml"), "not valid toml = [").unwrap();
    let invalid = run(&[
        "agent",
        "stats",
        dir.to_str().unwrap(),
        "--session",
        "9",
        "--database",
        &dsn,
    ]);
    assert!(!invalid.status.success());
}
