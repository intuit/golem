// A test asserting a fixture built correctly is not a failure path worth
// threading; the crate denies both outside tests, which is where it matters.
#![allow(clippy::unwrap_used, clippy::expect_used)]

//! The whole stack, composed once.
//!
//! Every piece of this is unit-tested somewhere: the pack against
//! `MemorySandbox`, the adapter against both conformance suites, the reducer
//! by folding events directly. None of those prove the pieces fit, because
//! the one crate that can hold both a real pack and a real adapter is this
//! one — `golem-core` cannot depend on an adapter that depends on it.
//!
//! So this is the only place the claim "an agent authors code, the harness
//! commits it, and the journal indexes the result" is checked rather than
//! inferred across three test suites.
//!
//! What is deliberately *not* here: anything appending these artifacts at a
//! turn boundary. The workspace pack is not dispatched from the session
//! actor, so the last step is done by hand. When that wiring lands, the hand
//! step is what it replaces.

use std::collections::BTreeMap;

use golem_core::capabilities::{pack_workspace, CodePlugin, Registry, Workspace, WorkspaceCall};
use golem_core::policies::Policy;
use golem_core::reducer::{reduce, State};
use golem_core::sandbox::SandboxPort;
use golem_core::types::*;
use golem_sandbox_local::local_sandbox;

const SESSION: u128 = 1;

fn scope() -> TrustedScope {
    TrustedScope::resolve(
        TenantId::from_raw(1),
        SubjectId::from_raw(1),
        SessionId::from_raw(SESSION),
        vec!["src/**".to_string()],
        4096,
    )
}

fn registry() -> Registry {
    let mut r = Registry::new();
    for decl in [
        pack_workspace::read_files(),
        pack_workspace::search(),
        pack_workspace::apply_patch(),
        pack_workspace::run_tests(),
        pack_workspace::preview(),
        pack_workspace::promote_build(),
    ] {
        r.register(decl).expect("workspace pack registers");
    }
    r
}

fn effect(seq: u64) -> EffectId {
    EffectId::new(
        SessionId::from_raw(SESSION),
        EpochId::INITIAL,
        Seq::from_raw(seq),
        EffectPath::root(0),
    )
}

fn body(r: &CapabilityResult) -> serde_json::Value {
    match &r.payload {
        Payload::Inline { bytes, .. } => {
            serde_json::from_slice(bytes).unwrap_or(serde_json::json!(null))
        }
        _ => serde_json::json!(null),
    }
}

fn key() -> SessionKey {
    SessionKey::new(
        TenantId::from_raw(1),
        SubjectId::from_raw(1),
        SessionId::from_raw(SESSION),
    )
}

fn journal(seq: u64, b: EventBody) -> JournalEvent {
    JournalEvent {
        event_id: EventId::from_raw(seq as u128),
        key: key(),
        seq: Seq::from_raw(seq),
        epoch: EpochId::INITIAL,
        fence: Some(Fence::from_raw(1)),
        injected_at_boundary: None,
        timestamp_ms: None,
        body: b,
    }
}

/// Author, verify, commit, index, and revert — over one real directory.
#[test]
fn an_agent_authors_code_and_the_journal_indexes_it() {
    let root = tempfile::tempdir().expect("tempdir");
    let sandbox = local_sandbox(root.path().to_path_buf());
    let reg = registry();
    let pol = Policy::default();

    let mut workspace = Workspace::new(scope());
    workspace.set_test_program("grep -q '<h1>one</h1>' src/App.tsx && echo GOLEM_TEST_OK");
    let mut plugin = CodePlugin::new(workspace, sandbox);

    // 1. The agent authors a file. It names a path and content; it does not
    //    name a filesystem, a directory, or a commit.
    let patched = plugin.invoke(
        CapabilityId::ApplyPatch,
        &serde_json::json!({
            "path": "src/App.tsx",
            "content": "export default function App() { return <h1>one</h1>; }\n"
        }),
        &WorkspaceCall::model(&reg, effect(1), &pol),
    );
    assert_eq!(patched.outcome, Outcome::Ok, "{:?}", body(&patched));
    assert_eq!(body(&patched)["revision"], 1);

    // 2. It reads back what it wrote, through the same capability surface a
    //    model would use. Nothing in the pack held these bytes.
    let read = plugin.invoke(
        CapabilityId::ReadFiles,
        &serde_json::json!({ "paths": ["src/App.tsx"] }),
        &WorkspaceCall::model(&reg, effect(2), &pol),
    );
    assert!(body(&read)["files"]["src/App.tsx"]
        .as_str()
        .unwrap_or_default()
        .contains("<h1>one</h1>"));

    // 3. And a suite runs over that same tree, in the same adapter. This is
    //    the pairing no other adapter can do: `MemorySandbox` holds bytes and
    //    refuses to execute, `SessionProcess` executes and holds none.
    let tested = plugin.invoke(
        CapabilityId::RunTests,
        &serde_json::json!({ "suite": "unit" }),
        &WorkspaceCall::model(&reg, effect(3), &pol),
    );
    assert_eq!(tested.outcome, Outcome::Ok);
    assert_eq!(body(&tested)["stdout"], "GOLEM_TEST_OK");

    // 4. The harness commits. The agent never named a git operation, and the
    //    trailers are what let a journal row and a commit find each other.
    let first_build = plugin
        .sandbox()
        .commit(
            SessionId::from_raw(SESSION),
            "apply_patch src/App.tsx",
            &[("Golem-Effect", "1"), ("Golem-Seq", "1")],
        )
        .expect("harness commits");

    // 5. A second turn supersedes the first.
    let patched = plugin.invoke(
        CapabilityId::ApplyPatch,
        &serde_json::json!({
            "path": "src/App.tsx",
            "content": "export default function App() { return <h1>two</h1>; }\n",
            "base_revision": 1
        }),
        &WorkspaceCall::model(&reg, effect(4), &pol),
    );
    assert_eq!(patched.outcome, Outcome::Ok);
    let second_build = plugin
        .sandbox()
        .commit(
            SessionId::from_raw(SESSION),
            "apply_patch src/App.tsx",
            &[("Golem-Effect", "4"), ("Golem-Seq", "4")],
        )
        .expect("harness commits");
    assert_ne!(first_build, second_build, "two builds share an address");

    // 6. The journal indexes both. This is the step the session actor will
    //    own; nothing appends it today, so the test does it.
    let mut state = State::new(key(), 8, 8);
    state = reduce(
        &state,
        &journal(
            1,
            golem_core::capabilities::artifact::build(ArtifactId::from_raw(1), None, &first_build),
        ),
    )
    .0;
    state = reduce(
        &state,
        &journal(
            2,
            golem_core::capabilities::artifact::build(
                ArtifactId::from_raw(2),
                Some(ArtifactId::from_raw(1)),
                &second_build,
            ),
        ),
    )
    .0;
    assert_eq!(state.newest_artifact, Some(ArtifactId::from_raw(2)));
    assert_eq!(state.current_artifact, Some(ArtifactId::from_raw(2)));

    // 7. A customer reverts. The journal names an older artifact, the box
    //    reconciles toward it, and the tree the agent reads is the old one —
    //    without the pack being told anything.
    plugin
        .sandbox()
        .reconcile(SessionId::from_raw(SESSION), &first_build)
        .expect("the box catches up");

    let after = plugin.invoke(
        CapabilityId::ReadFiles,
        &serde_json::json!({ "paths": ["src/App.tsx"] }),
        &WorkspaceCall::model(&reg, effect(5), &pol),
    );
    assert!(
        body(&after)["files"]["src/App.tsx"]
            .as_str()
            .unwrap_or_default()
            .contains("<h1>one</h1>"),
        "the tree did not reconcile to the reverted build: {:?}",
        body(&after)
    );
}

/// The commits a customer would read are attributable and joined to the
/// journal by the trailer, not by timestamp or by guesswork.
#[test]
fn the_git_history_says_which_turn_wrote_what() {
    let root = tempfile::tempdir().expect("tempdir");
    let sandbox = local_sandbox(root.path().to_path_buf());
    let reg = registry();
    let pol = Policy::default();
    let session = SessionId::from_raw(SESSION);
    let mut plugin = CodePlugin::new(Workspace::new(scope()), sandbox);

    for (seq, text) in [(1u64, "one"), (2, "two"), (3, "three")] {
        let r = plugin.invoke(
            CapabilityId::ApplyPatch,
            &serde_json::json!({
                "path": "src/App.tsx",
                "content": format!("// {text}\n"),
                "base_revision": seq - 1
            }),
            &WorkspaceCall::model(&reg, effect(seq), &pol),
        );
        assert_eq!(r.outcome, Outcome::Ok, "turn {seq}: {:?}", body(&r));
        plugin
            .sandbox()
            .commit(
                session,
                &format!("turn {seq}"),
                &[
                    ("Golem-Effect", &seq.to_string()),
                    ("Golem-Seq", &seq.to_string()),
                ],
            )
            .expect("commit");
    }

    let log = plugin
        .sandbox()
        .run(
            scope().key(),
            "git log --format='%s|%(trailers:key=Golem-Seq,valueonly,separator=%x2C)'",
            &BTreeMap::new(),
        )
        .expect("git log");

    let lines: Vec<&str> = log.lines().filter(|l| !l.is_empty()).collect();
    assert_eq!(lines.len(), 3, "expected three commits, got {log:?}");
    assert_eq!(lines[0], "turn 3|3");
    assert_eq!(lines[1], "turn 2|2");
    assert_eq!(lines[2], "turn 1|1");
}

/// A stale write loses, and loses without touching the tree. This is the
/// control that makes a shared draft safe, checked against real bytes rather
/// than an in-memory map.
#[test]
fn a_stale_patch_conflicts_and_changes_nothing() {
    let root = tempfile::tempdir().expect("tempdir");
    let sandbox = local_sandbox(root.path().to_path_buf());
    let reg = registry();
    let pol = Policy::default();
    let mut plugin = CodePlugin::new(Workspace::new(scope()), sandbox);

    plugin.invoke(
        CapabilityId::ApplyPatch,
        &serde_json::json!({ "path": "src/App.tsx", "content": "winner\n" }),
        &WorkspaceCall::model(&reg, effect(1), &pol),
    );

    let stale = plugin.invoke(
        CapabilityId::ApplyPatch,
        &serde_json::json!({
            "path": "src/App.tsx",
            "content": "loser\n",
            "base_revision": 0
        }),
        &WorkspaceCall::model(&reg, effect(2), &pol),
    );
    assert_eq!(stale.outcome, Outcome::Conflict);

    let read = plugin.invoke(
        CapabilityId::ReadFiles,
        &serde_json::json!({ "paths": ["src/App.tsx"] }),
        &WorkspaceCall::model(&reg, effect(3), &pol),
    );
    assert_eq!(
        body(&read)["files"]["src/App.tsx"].as_str(),
        Some("winner\n"),
        "a conflicting patch reached the tree"
    );
}

/// The agent cannot leave its scope, and the refusal is the pack's rather
/// than the filesystem's — the file is never created to be refused.
#[test]
fn a_patch_outside_scope_never_reaches_the_disk() {
    let root = tempfile::tempdir().expect("tempdir");
    let sandbox = local_sandbox(root.path().to_path_buf());
    let reg = registry();
    let pol = Policy::default();
    let mut plugin = CodePlugin::new(Workspace::new(scope()), sandbox);

    for path in ["README.md", "../escape.txt", ".git/hooks/post-commit"] {
        let r = plugin.invoke(
            CapabilityId::ApplyPatch,
            &serde_json::json!({ "path": path, "content": "nope" }),
            &WorkspaceCall::model(&reg, effect(1), &pol),
        );
        assert_eq!(r.outcome, Outcome::Failed, "{path} was accepted");
    }

    assert!(!root.path().join("1/README.md").exists());
    assert!(!root.path().join("escape.txt").exists());
    assert!(!root.path().join("1/.git/hooks/post-commit").exists());
}
