//! Git beneath the port.
//!
//! The model calls `apply_patch` and the harness commits. The workspace
//! tools expose no Git operations. [`LocalSandbox::resolve`] also blocks
//! direct file access to repository metadata.
//!
//! A test command chosen by the host can execute code from the draft.
//! Use an isolated sandbox to run tests on untrusted changes.
//!
//! Git is infrastructure underneath the capability, the same way SQLite is
//! infrastructure underneath `JournalPort`.

use golem_core::sandbox::SandboxError;
use golem_core::types::{SessionId, TreeRef};

use crate::LocalSandbox;

/// Author identity for harness commits.
///
/// Fixed rather than configurable, and fixed to something that is obviously
/// not a person. A commit attributed to the customer would put a name on work
/// they did not do, and the journal is where authorship actually lives.
const AUTHOR_NAME: &str = "Golem Harness";
const AUTHOR_EMAIL: &str = "harness@golem.invalid";

/// Paths a snapshot is not about.
///
/// `node_modules` is an install's output: tens of thousands of files that a
/// commit per turn would stage, hash, and store again every time the agent
/// changed one line. `.golem` is this adapter's own scratch. Both are
/// reproducible from the tree, which is what makes them not part of it.
///
/// In `.git/info/exclude` rather than a `.gitignore`, because a `.gitignore`
/// is a file in the tree: the agent would see it in `list`, could rewrite it,
/// and would be right to wonder whose it was.
const EXCLUDED: &str = "node_modules/\n.golem/\n";

impl LocalSandbox {
    /// Initialise the session's repository if it has none.
    ///
    /// Idempotent: `git init` on an existing repository is a no-op, which is
    /// what makes this safe to call before every commit rather than tracking
    /// whether it has been done.
    fn ensure_repo(&self, session: SessionId) -> Result<(), SandboxError> {
        let env = Default::default();
        self.run_in(session, "git init --quiet", &env)?;
        self.run_in(
            session,
            &format!(
                "git config user.name {} && git config user.email {}",
                shell_quote(AUTHOR_NAME),
                shell_quote(AUTHOR_EMAIL)
            ),
            &env,
        )?;
        let info = self.session_dir(session)?.join(".git").join("info");
        std::fs::create_dir_all(&info).map_err(|e| SandboxError::Failed(e.to_string()))?;
        std::fs::write(info.join("exclude"), EXCLUDED)
            .map_err(|e| SandboxError::Failed(e.to_string()))?;
        Ok(())
    }

    /// Commit the session's working tree and return its address.
    ///
    /// `trailers` join the two histories: the `EffectId` and `Seq` go in them
    /// so `git log` says which agent turn produced each change and a journal
    /// row resolves to a tree.
    ///
    /// # Errors
    ///
    /// [`SandboxError::Failed`] with git's stderr when the repository cannot
    /// be written. A tree with nothing staged is **not** an error: it commits
    /// with `--allow-empty`, because a turn that wrote no patch still has a
    /// build, and a caller distinguishing "no changes" from "failed" would
    /// have to parse git's prose to do it.
    pub fn commit(
        &self,
        session: SessionId,
        message: &str,
        trailers: &[(&str, &str)],
    ) -> Result<TreeRef, SandboxError> {
        self.ensure_repo(session)?;
        let env = Default::default();
        self.run_in(session, "git add -A", &env)?;

        let mut cmd = String::from("git commit --allow-empty --quiet");
        cmd.push_str(&format!(
            " -m {}",
            shell_quote(&commit_message(message, trailers))
        ));
        self.run_in(session, &cmd, &env)?;

        let sha = self.run_in(session, "git rev-parse HEAD", &env)?;
        self.pin(session, sha.trim())
    }

    /// Hold an address open, and return it.
    ///
    /// `reconcile` moves the branch with `reset --hard`, which leaves every
    /// later commit reachable only through the reflog — and a reflog entry
    /// for an unreachable commit expires, after which `gc` may delete the
    /// object. The journal outlives both: `newest_artifact` names a build,
    /// and a redo is a reconcile forward to it. An address this adapter
    /// handed out is a promise, so each one gets a ref of its own and stays
    /// reachable whatever the branch does.
    ///
    /// Under `refs/golem/` rather than as a tag or a branch, because these
    /// are not names anyone types: they are addresses, keyed by themselves,
    /// and they must not appear in `git branch` or be pushed by a default
    /// refspec.
    fn pin(&self, session: SessionId, sha: &str) -> Result<TreeRef, SandboxError> {
        self.run_in(
            session,
            &format!(
                "git update-ref {} {}",
                shell_quote(&format!("refs/golem/{sha}")),
                shell_quote(sha)
            ),
            &Default::default(),
        )?;
        Ok(TreeRef::new(sha))
    }

    pub(crate) fn snapshot_if_needed(&self, session: SessionId) -> Result<TreeRef, SandboxError> {
        self.ensure_repo(session)?;
        let env = Default::default();
        self.run_in(session, "git add -A", &env)?;
        let head = self
            .run_in(session, "git rev-parse --verify HEAD", &env)
            .ok();
        let changed = self.run_in(
            session,
            "git diff --cached --quiet && printf CLEAN || printf DIRTY",
            &env,
        )?;
        if changed.trim() == "CLEAN" {
            if let Some(head) = head {
                // Pinned again rather than assumed pinned: HEAD here is
                // whatever the last `reconcile` left, and an address is only
                // a promise once something holds it.
                return self.pin(session, head.trim());
            }
        }
        self.commit(session, "snapshot", &[])
    }

    /// Make the working tree match `tree`.
    ///
    /// The tree is a projection of state and the adapter reconciles toward
    /// it, which is what keeps a revert a pure reducer fold. Takeover, a
    /// crashed harness, a revert, and a fork are all the same operation from
    /// here — there is no recovery path distinct from the normal one.
    ///
    /// # Errors
    ///
    /// [`SandboxError::Failed`] when the address is not in this session's
    /// repository, which is the honest answer for a box that never held it.
    pub fn reconcile(&self, session: SessionId, tree: &TreeRef) -> Result<(), SandboxError> {
        self.ensure_repo(session)?;
        // `reset --hard` restores tracked paths but leaves untracked ones
        // alone, and the next `git add -A` would adopt them — a file written
        // after the address was issued would survive being reconciled away.
        // `clean -fd` honours `.git/info/exclude`, so `EXCLUDED` stays.
        self.run_in(
            session,
            &format!(
                "git reset --hard --quiet {} && git clean -fdq",
                shell_quote(tree.as_str())
            ),
            &Default::default(),
        )?;
        Ok(())
    }
}

/// One `-m` argument carrying the message and its trailers.
///
/// Built here rather than passed to `git commit --trailer`, which is the
/// obvious spelling and unusable: that option arrived in git 2.32, and a
/// build box older than that fails the commit outright with `unknown option
/// 'trailer'` rather than degrading to an untrailered commit.
///
/// One `-m` per pair does not work either, for the reason that sent this to
/// `--trailer` in the first place: git reads only the message's final
/// paragraph as trailers, so every pair but the last would land as ordinary
/// prose that `%(trailers)` never returns. Composing the paragraph directly
/// satisfies both — no flag to be missing, and the trailers are the last
/// paragraph by construction.
fn commit_message(message: &str, trailers: &[(&str, &str)]) -> String {
    let mut out = message.trim_end().to_string();
    if trailers.is_empty() {
        return out;
    }
    out.push_str("\n\n");
    for (key, value) in trailers {
        out.push_str(&format!("{key}: {value}\n"));
    }
    out
}

/// Single-quote a value for `/bin/sh`.
///
/// Every argument here is harness-authored — a commit message the harness
/// composed, a trailer it built from typed ids, an address git issued — so
/// this is defence in depth rather than the control. The control is that the
/// model never reaches this module at all.
fn shell_quote(raw: &str) -> String {
    format!("'{}'", raw.replace('\'', r"'\''"))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::commit_message;
    use crate::local_sandbox;
    use golem_core::sandbox::SandboxPort;
    use golem_core::types::{
        ScopeBinding, SessionId, SessionKey, SubjectId, TenantId, TrustedScope,
    };

    fn key(session: SessionId) -> SessionKey {
        SessionKey::new(TenantId::from_raw(1), SubjectId::from_raw(1), session)
    }

    fn scope(session: u128) -> TrustedScope {
        TrustedScope::resolve(
            TenantId::from_raw(1),
            SubjectId::from_raw(1),
            SessionId::from_raw(session),
            vec!["**".to_string()],
            4096,
        )
    }

    /// Trailers have to be the message's own last paragraph, because the flag
    /// that would place them is too new to rely on. Checked without running
    /// git so the shape is pinned even where the behavioural test below is
    /// skipped or the binary is missing.
    #[test]
    fn trailers_are_the_final_paragraph_of_the_message() {
        let composed = commit_message(
            "apply_patch src/a.rs",
            &[("Golem-Effect", "e-1"), ("Golem-Seq", "7")],
        );
        assert_eq!(
            composed,
            "apply_patch src/a.rs\n\nGolem-Effect: e-1\nGolem-Seq: 7\n"
        );

        let (_, last) = composed.trim_end().rsplit_once("\n\n").unwrap();
        assert!(
            last.lines().all(|l| l.contains(": ")),
            "the last paragraph must be trailers and nothing else: {last:?}"
        );

        assert_eq!(
            commit_message("just a message\n", &[]),
            "just a message",
            "no trailers means no trailing blank paragraph to parse"
        );
    }

    /// A patch commits with its effect, so `git log` says which agent turn
    /// produced each change and a journal row resolves to a tree.
    #[test]
    fn a_commit_carries_its_effect_and_seq_in_a_trailer() {
        let root = tempfile::tempdir().unwrap();
        let sb = local_sandbox(root.path().to_path_buf());
        let session = SessionId::from_raw(1);
        sb.write(
            &ScopeBinding::bind(scope(1), "src/a.rs").unwrap(),
            "fn main() {}",
        )
        .unwrap();

        let tree = sb
            .commit(
                session,
                "apply_patch src/a.rs",
                &[("Golem-Effect", "e-1"), ("Golem-Seq", "7")],
            )
            .unwrap();
        assert!(!tree.as_str().is_empty());

        // Asked for by key rather than searched for in the body: a trailer
        // outside the message's final paragraph is present in `%B` and still
        // invisible to every reader that resolves a journal row through git.
        let effect = sb
            .run(
                key(session),
                "git log -1 --format='%(trailers:key=Golem-Effect,valueonly)'",
                &Default::default(),
            )
            .unwrap();
        let seq = sb
            .run(
                key(session),
                "git log -1 --format='%(trailers:key=Golem-Seq,valueonly)'",
                &Default::default(),
            )
            .unwrap();
        assert_eq!(effect.trim(), "e-1", "effect trailer was {effect:?}");
        assert_eq!(seq.trim(), "7", "seq trailer was {seq:?}");
    }

    #[test]
    fn snapshot_is_a_git_sha_and_moves_on_write() {
        let root = tempfile::tempdir().unwrap();
        let sb = local_sandbox(root.path().to_path_buf());
        let session = SessionId::from_raw(1);
        let at = ScopeBinding::bind(scope(1), "src/a.rs").unwrap();
        let first = sb.snapshot(key(session)).unwrap();
        sb.write(&at, "one").unwrap();
        let second = sb.snapshot(key(session)).unwrap();
        assert_ne!(first, second);
        assert_eq!(second.as_str().len(), 40);
    }

    /// An install's output is not part of the tree it was installed for.
    ///
    /// Without this, the first `preview` of a React project makes every
    /// later turn stage `node_modules` — the commit that was supposed to
    /// address the agent's work instead addresses its dependencies.
    #[test]
    fn a_snapshot_is_the_tree_and_not_what_was_installed_into_it() {
        let root = tempfile::tempdir().unwrap();
        let sb = local_sandbox(root.path().to_path_buf());
        let session = SessionId::from_raw(1);
        sb.write(&ScopeBinding::bind(scope(1), "src/a.rs").unwrap(), "code")
            .unwrap();
        let dir = root.path().join("1");
        std::fs::create_dir_all(dir.join("node_modules/vite")).unwrap();
        std::fs::write(dir.join("node_modules/vite/index.js"), "huge").unwrap();
        std::fs::create_dir_all(dir.join(".golem")).unwrap();
        std::fs::write(dir.join(".golem/port"), "5173").unwrap();

        sb.snapshot(key(session)).unwrap();

        let tracked = sb
            .run(key(session), "git ls-files", &Default::default())
            .unwrap();
        assert_eq!(tracked.trim(), "src/a.rs");
    }

    /// The commit is attributed to the harness, not to a person who did not
    /// write the code.
    #[test]
    fn commits_are_attributed_to_the_harness() {
        let root = tempfile::tempdir().unwrap();
        let sb = local_sandbox(root.path().to_path_buf());
        let session = SessionId::from_raw(1);
        sb.commit(session, "first", &[]).unwrap();
        let who = sb
            .run(
                key(session),
                "git log -1 --format='%an <%ae>'",
                &Default::default(),
            )
            .unwrap();
        assert_eq!(who.trim(), "Golem Harness <harness@golem.invalid>");
    }

    /// An address this adapter issued has to keep resolving.
    ///
    /// `reconcile` moves the branch with `reset --hard`, so every build after
    /// the one reconciled to is reachable through the reflog and nothing
    /// else. Reflog entries for unreachable commits expire — thirty days by
    /// default — and then `gc` is entitled to delete the objects. The journal
    /// still names those builds: `newest_artifact` points at one, and a redo
    /// is a reconcile forward to it. Expiry and collection are forced here
    /// rather than waited for.
    #[test]
    fn a_build_left_behind_by_a_revert_survives_collection() {
        let root = tempfile::tempdir().unwrap();
        let sb = local_sandbox(root.path().to_path_buf());
        let session = SessionId::from_raw(1);
        let at = ScopeBinding::bind(scope(1), "src/a.rs").unwrap();

        sb.write(&at, "one").unwrap();
        let first = sb.commit(session, "one", &[]).unwrap();
        sb.write(&at, "two").unwrap();
        let second = sb.commit(session, "two", &[]).unwrap();

        sb.reconcile(session, &first).unwrap();
        sb.run(
            key(session),
            "git reflog expire --expire=now --expire-unreachable=now --all && \
             git gc --prune=now --quiet",
            &Default::default(),
        )
        .unwrap();

        assert!(
            sb.reconcile(session, &second).is_ok(),
            "the newer build is still an address this box can reach"
        );
        assert_eq!(sb.read(&at).unwrap(), "two");
    }

    /// Two commits are two addresses, and the second is not the first.
    #[test]
    fn each_commit_is_its_own_address() {
        let root = tempfile::tempdir().unwrap();
        let sb = local_sandbox(root.path().to_path_buf());
        let session = SessionId::from_raw(1);
        let at = ScopeBinding::bind(scope(1), "src/a.rs").unwrap();

        sb.write(&at, "one").unwrap();
        let first = sb.commit(session, "one", &[]).unwrap();
        sb.write(&at, "two").unwrap();
        let second = sb.commit(session, "two", &[]).unwrap();

        assert_ne!(first, second);
    }

    /// The tree is a projection: handed an older address, the box catches up.
    /// This is what lets a revert stay a pure fold rather than a command.
    #[test]
    fn reconciling_to_an_older_address_restores_the_tree() {
        let root = tempfile::tempdir().unwrap();
        let sb = local_sandbox(root.path().to_path_buf());
        let session = SessionId::from_raw(1);
        let at = ScopeBinding::bind(scope(1), "src/a.rs").unwrap();

        sb.write(&at, "one").unwrap();
        let first = sb.commit(session, "one", &[]).unwrap();
        sb.write(&at, "two").unwrap();
        sb.commit(session, "two", &[]).unwrap();
        assert_eq!(sb.read(&at).unwrap(), "two");

        sb.reconcile(session, &first).unwrap();
        assert_eq!(sb.read(&at).unwrap(), "one");
    }

    /// Reconciling a box whose working copy was destroyed rebuilds it.
    /// Takeover, crash, revert, and fork are all "new box, reconcile" — there
    /// is no recovery path distinct from the normal one.
    #[test]
    fn reconciling_rebuilds_a_destroyed_tree() {
        let root = tempfile::tempdir().unwrap();
        let sb = local_sandbox(root.path().to_path_buf());
        let session = SessionId::from_raw(1);
        let at = ScopeBinding::bind(scope(1), "src/a.rs").unwrap();

        sb.write(&at, "durable").unwrap();
        let tree = sb.commit(session, "durable", &[]).unwrap();

        std::fs::remove_file(root.path().join("1").join("src").join("a.rs")).unwrap();
        assert!(sb.read(&at).is_err());

        sb.reconcile(session, &tree).unwrap();
        assert_eq!(sb.read(&at).unwrap(), "durable");
    }

    /// An address this repository never issued is refused, rather than
    /// silently leaving the tree where it was.
    #[test]
    fn reconciling_to_an_unknown_address_fails() {
        let root = tempfile::tempdir().unwrap();
        let sb = local_sandbox(root.path().to_path_buf());
        let session = SessionId::from_raw(1);
        sb.commit(session, "first", &[]).unwrap();
        assert!(sb
            .reconcile(
                session,
                &golem_core::types::TreeRef::new("0000000000000000000000000000000000000000")
            )
            .is_err());
    }

    /// The repository is infrastructure, so it is not in the tree the pack
    /// sees. A `.git` directory reachable through `list` would be a directory
    /// the agent could patch.
    #[test]
    fn the_repository_is_not_visible_through_the_port() {
        let root = tempfile::tempdir().unwrap();
        let sb = local_sandbox(root.path().to_path_buf());
        let session = SessionId::from_raw(1);
        sb.write(&ScopeBinding::bind(scope(1), "a.rs").unwrap(), "x")
            .unwrap();
        sb.commit(session, "first", &[]).unwrap();

        let listed = sb.list(&scope(1), "**").unwrap();
        assert_eq!(listed, vec!["a.rs".to_string()]);
        assert!(
            !listed.iter().any(|p| p.contains(".git")),
            "the repository leaked into the tree: {listed:?}"
        );
    }

    /// The repository is the adapter's own infrastructure, and hiding it from
    /// `list` was never enough. A bound path into `.git` is all ordinary
    /// components, so nothing lexical refuses it and the scope's `**` admits
    /// it — the agent never had to *discover* `.git`, only to name it.
    ///
    /// The hook case is the one that matters: `post-commit` is executed by
    /// `commit` itself, so the trusted half of the system would be the thing
    /// running model-authored code on the host.
    #[test]
    fn the_repository_cannot_be_written_through_the_port() {
        let root = tempfile::tempdir().unwrap();
        let sb = local_sandbox(root.path().to_path_buf());
        let session = SessionId::from_raw(1);
        sb.write(&ScopeBinding::bind(scope(1), "a.rs").unwrap(), "x")
            .unwrap();
        sb.commit(session, "first", &[]).unwrap();

        for path in [
            ".git/hooks/post-commit",
            ".git/config",
            "nested/.git/config",
            ".git",
        ] {
            let at = ScopeBinding::bind(scope(1), path).unwrap();
            assert!(
                sb.write(&at, "#!/bin/sh\ntouch /tmp/golem-pwned\n")
                    .is_err(),
                "the repository was writable at {path}"
            );
            assert!(
                sb.read(&at).is_err(),
                "the repository was readable at {path}"
            );
        }

        // And the hook did not appear, so a later commit cannot run it.
        assert!(!root.path().join("1/.git/hooks/post-commit").exists());
    }

    /// Refusing the repository must not refuse a project's own dotfiles.
    /// `.eslintrc`, `.gitignore`, and `.env.example` are code the agent is
    /// supposed to author, and a blanket dot rule would have made them
    /// invisible to `search` while still leaving `.git` writable by name.
    #[test]
    fn ordinary_dotfiles_are_ordinary_files() {
        let root = tempfile::tempdir().unwrap();
        let sb = local_sandbox(root.path().to_path_buf());
        let session = SessionId::from_raw(1);

        let rc = ScopeBinding::bind(scope(1), ".eslintrc").unwrap();
        sb.write(&rc, "{}").unwrap();
        assert_eq!(sb.read(&rc).unwrap(), "{}");

        sb.commit(session, "config", &[]).unwrap();
        let listed = sb.list(&scope(1), "**").unwrap();
        assert!(listed.contains(&".eslintrc".to_string()), "{listed:?}");
        assert!(
            !listed.iter().any(|p| p.starts_with(".git/") || p == ".git"),
            "the repository leaked into the tree: {listed:?}"
        );
    }

    /// Suite execution uses only the host-configured program after validating
    /// the finite suite name. Model inputs cannot select a program or reach a
    /// built-in git command through the capability surface.
    #[test]
    fn nothing_in_the_capability_surface_names_git() {
        let src = include_str!("../../golem-core/src/capabilities/workspace.rs");
        let run_suite = src
            .split("fn run_suite(")
            .nth(1)
            .and_then(|s| s.split("\n    fn preview(").next())
            .unwrap_or_default();
        assert!(!run_suite.is_empty(), "run_suite body was not found");
        assert!(
            run_suite.contains("matches!(suite.as_str(), Some(\"test\" | \"unit\"))"),
            "run_suite must validate suite names before execution: {run_suite}"
        );
        assert!(
            run_suite.contains("self.test_program.as_deref()"),
            "run_suite must execute only the host-configured program: {run_suite}"
        );
        assert!(
            !run_suite.contains("args.get(\"program\")")
                && !run_suite.contains("let program = match"),
            "model input must not select an executable program: {run_suite}"
        );
        assert!(
            !run_suite.contains("git"),
            "a git command is reachable from run_suite: {run_suite}"
        );
    }
}
