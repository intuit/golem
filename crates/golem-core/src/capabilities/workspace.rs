//! The workspace capability pack — policy over a sandboxed tree.
//!
//! This is the **code plugin**: Claude Code / Cursor-shaped hands
//! (`read_files`, `search`, `apply_patch`, `run_tests`, `preview`) over a
//! scoped tree. There is no host shell, git, or ambient filesystem here: the
//! pack binds paths, enforces the byte cap, and compare-and-swaps the
//! revision, and every byte it reads or writes goes through [`SandboxPort`].
//! [`NoExec`](crate::sandbox::NoExec) refuses all of it.

use std::collections::BTreeMap;

use crate::policies::Policy;
use crate::sandbox::{SandboxError, SandboxPort};
use crate::types::*;

use crate::capabilities::{CapError, Registry};

/// Authorization context for one workspace dispatch.
///
/// Every [`Workspace::handle`] / [`CodePlugin::invoke`] goes through
/// [`Registry::authorize`] — there is no ad-hoc promote guard.
pub struct WorkspaceCall<'a> {
    /// Effect this dispatch completes (session/seq attribution).
    pub effect: EffectId,
    /// Control label inherited from the session (after an untrusted read, this taints).
    pub pc_label: FlowLabel,
    /// Argument label inherited from the session.
    pub arg_label: FlowLabel,
    registry: &'a Registry,
    policy: &'a Policy,
    initiator_is_model: bool,
    revoked: bool,
}

impl<'a> WorkspaceCall<'a> {
    /// Model-originated tool call (cannot reach `Principal` capabilities).
    pub fn model(registry: &'a Registry, effect: EffectId, policy: &'a Policy) -> Self {
        Self {
            effect,
            pc_label: FlowLabel::operational_trusted(),
            arg_label: FlowLabel::operational_trusted(),
            registry,
            policy,
            initiator_is_model: true,
            revoked: false,
        }
    }

    /// Principal invoke (may promote).
    pub fn principal(registry: &'a Registry, effect: EffectId, policy: &'a Policy) -> Self {
        Self {
            effect,
            pc_label: FlowLabel::operational_trusted(),
            arg_label: FlowLabel::operational_trusted(),
            registry,
            policy,
            initiator_is_model: false,
            revoked: false,
        }
    }

    /// Inherit session flow labels (same join the reducer stamps).
    pub fn with_labels(mut self, pc_label: FlowLabel, arg_label: FlowLabel) -> Self {
        self.pc_label = pc_label;
        self.arg_label = arg_label;
        self
    }

    /// Same call with a child session on the effect id.
    pub fn with_session(&self, session: SessionId) -> Self {
        Self {
            effect: EffectId::new(
                session,
                self.effect.epoch,
                self.effect.seq,
                self.effect.path.clone(),
            ),
            pc_label: self.pc_label,
            arg_label: self.arg_label,
            registry: self.registry,
            policy: self.policy,
            initiator_is_model: self.initiator_is_model,
            revoked: self.revoked,
        }
    }

    /// Authorize one workspace call against the registry and policy.
    ///
    /// Arguments are passed through untouched. An earlier version overwrote
    /// declared authority fields from the scope; that substitution is gone,
    /// and an implementation that needs a session-fixed identifier reads it
    /// from the `scope` it is already handed rather than from `args`.
    ///
    /// Returns the declaration so the caller can [`crate::capabilities::stamp`] the result
    /// with it. This path does not go through [`crate::capabilities::dispatch`], so without
    /// that the workspace would be the one capability surface whose declared
    /// class and trust never reached a result.
    fn authorize(
        &self,
        id: CapabilityId,
        args: &serde_json::Value,
    ) -> Result<CapabilityDecl, &'static str> {
        let Some(decl) = self.registry.get(id) else {
            return Err("unknown capability");
        };
        let req = DispatchRequest {
            effect: self.effect.clone(),
            capability: id,
            args: args.clone(),
            initiator_is_model: self.initiator_is_model,
            nested: false,
            pc_label: self.pc_label,
            arg_label: self.arg_label,
            classification_ceiling: Class::Sensitive,
            mutating: decl.mutating,
            block: BlockIndex::from_raw(0),
        };
        match self.registry.authorize(&req, self.revoked, self.policy) {
            Ok(d) => Ok(d.clone()),
            Err(CapError::Unknown) => Err("unknown capability"),
            // The decision, not the bare word: `Refused` has always carried
            // which rule fired, and discarding it left the model a one-word
            // failure with no way to tell "try differently" from "this can
            // never work". It retried until the budget ran out.
            Err(CapError::Refused(decision)) => Err(decision.why()),
            Err(CapError::Registration(_)) => Err("registration"),
        }
    }
}

/// Per-session workspace policy. Owns no bytes.
///
/// Binds paths, enforces the byte cap, and compare-and-swaps the revision.
/// The tree itself lives behind [`SandboxPort`], which is the layer entitled
/// to a filesystem — a core crate that opened a file would have chosen a host
/// on behalf of every adapter.
///
/// It is not stateless: `revision` is the compare-and-swap control and stays
/// here until it becomes a content address.
#[derive(Clone, Debug)]
pub struct Workspace {
    revision: u64,
    published: Option<u64>,
    test_program: Option<String>,
    scope: TrustedScope,
}

impl Workspace {
    /// Empty policy under `scope`. Empty board globs mean any path is in scope.
    pub fn new(scope: TrustedScope) -> Self {
        Self {
            revision: 0,
            published: None,
            test_program: None,
            scope,
        }
    }

    /// Set the fixed program for the `test` and `unit` suite names.
    ///
    /// Only the trusted host may choose this command. It runs with the
    /// sandbox's permissions over the draft, which can contain agent edits.
    /// An empty value disables execution.
    pub fn set_test_program(&mut self, program: &str) {
        self.test_program = (!program.trim().is_empty()).then(|| program.to_owned());
    }

    /// Current draft revision.
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Last published revision, if any.
    pub fn published(&self) -> Option<u64> {
        self.published
    }

    /// Scope this workspace was created with.
    pub fn scope(&self) -> &TrustedScope {
        &self.scope
    }

    /// Where the bytes live, as opposed to who is acting.
    ///
    /// `caller` is the authority for this call: a work-group member arrives
    /// with globs narrowed to its group and *its own* session on the scope,
    /// because that session attributes the effect. The bytes, though, are
    /// the board's single draft — members edit one shared tree, which is what
    /// makes the mandatory `base_revision` a real control rather than a
    /// formality. Give each member its own tree and no sibling can race it,
    /// and the compare-and-swap is guarding against nothing.
    ///
    /// The two meanings of "session" only came apart once something keyed
    /// storage by it. File operations therefore bind under the *owning*
    /// session while keeping the caller's globs and cap.
    ///
    /// Reconstructing a scope here cannot widen one: the globs and the cap are
    /// the caller's, untouched, and the session comes from the pack's own
    /// scope rather than from anything a caller supplied. The app is the
    /// caller's too: it names which app the adapter writes.
    fn tree_scope(&self, caller: &TrustedScope) -> TrustedScope {
        let tree = TrustedScope::resolve(
            caller.tenant(),
            caller.subject(),
            self.scope.session(),
            caller.globs().to_vec(),
            caller.byte_cap(),
        );
        match caller.app() {
            Some(app) => tree.with_app(app.clone()),
            None => tree,
        }
    }

    /// Dispatch a workspace capability against this tree.
    pub fn handle(
        &mut self,
        id: CapabilityId,
        args: &serde_json::Value,
        sandbox: &dyn SandboxPort,
        call: &WorkspaceCall<'_>,
    ) -> CapabilityResult {
        let scope = self.scope.clone();
        self.handle_scoped(&scope, id, args, sandbox, call)
    }

    /// Same as [`handle`] but BindPatch uses `scope` (work-group view).
    pub fn handle_scoped(
        &mut self,
        scope: &TrustedScope,
        id: CapabilityId,
        args: &serde_json::Value,
        sandbox: &dyn SandboxPort,
        call: &WorkspaceCall<'_>,
    ) -> CapabilityResult {
        let decl = match call.authorize(id, args) {
            Ok(decl) => decl,
            Err(why) => return fail(&call.effect, id, why),
        };
        let result = match id {
            CapabilityId::ReadFiles => self.read_files(scope, args, sandbox, &call.effect),
            CapabilityId::Search => self.search(scope, args, sandbox, &call.effect),
            CapabilityId::ApplyPatch => self.apply_patch(scope, args, sandbox, &call.effect),
            CapabilityId::RunTests => self.run_suite(scope, id, args, sandbox, &call.effect),
            CapabilityId::Preview => self.preview(scope, sandbox, &call.effect),
            CapabilityId::PromoteBuild => self.promote(&call.effect),
            other => return fail(&call.effect, other, "not a workspace capability"),
        };
        crate::capabilities::stamp(&decl, result)
    }

    fn read_files(
        &self,
        scope: &TrustedScope,
        args: &serde_json::Value,
        sandbox: &dyn SandboxPort,
        effect: &EffectId,
    ) -> CapabilityResult {
        let tree = self.tree_scope(scope);
        // `paths` is what the tool schema advertises, and a model writes it
        // either as a JSON array or as one comma-separated string. Reading
        // only the array meant a string fell through to glob mode, so an
        // explicit file list was silently replaced by "everything" — a wrong
        // answer shaped exactly like a right one.
        let named = read_paths(args.get("paths"));
        let asked_by_name = !named.is_empty();
        let wanted: Vec<String> = if asked_by_name {
            named
        } else {
            let glob = args.get("glob").and_then(|v| v.as_str()).unwrap_or("**");
            match sandbox.list(&tree, glob) {
                Ok(paths) => paths,
                Err(e) => return sandbox_fail(effect, CapabilityId::ReadFiles, e),
            }
        };
        let mut out = BTreeMap::new();
        let mut missing = Vec::new();
        let mut refused = Vec::new();
        for path in wanted {
            let Ok(at) = ScopeBinding::bind(tree.clone(), &path) else {
                refused.push(path);
                continue;
            };
            match sandbox.read(&at) {
                Ok(contents) => {
                    out.insert(path, serde_json::Value::String(contents));
                }
                Err(_) => missing.push(path),
            }
        }
        // Named paths never answer with an empty success. `Ok` plus `{}` is
        // indistinguishable from "every file you asked for is empty", so a
        // model cannot tell that it asked for something unreadable — it
        // re-asks with the paths permuted, gets the same empty success, and
        // loops with no exit.
        // Same rule as `capabilities::skills::load`.
        //
        // Which of the two reasons applies is said outright. Naming a path as
        // out of scope is not an existence oracle: scope membership is a fact
        // the caller was already given, and withholding it only leaves the
        // model guessing about a path it can never read.
        if asked_by_name && out.is_empty() {
            let mut why = Vec::new();
            if !missing.is_empty() {
                why.push(format!(
                    "no such file: {} (create it before reading it)",
                    missing.join(", ")
                ));
            }
            if !refused.is_empty() {
                why.push(format!(
                    "outside the paths you may read: {}",
                    refused.join(", ")
                ));
            }
            return fail(effect, CapabilityId::ReadFiles, &why.join("; "));
        }
        // A partial read still succeeds, and says what it could not get, so a
        // caller reading five files does not lose four to one bad path.
        ok(
            effect,
            CapabilityId::ReadFiles,
            serde_json::json!({
                "revision": sandbox.revision(tree.key()).ok().flatten().unwrap_or(self.revision),
                "files": out,
                "missing": missing,
                "outside_scope": refused,
            }),
        )
    }

    fn search(
        &self,
        scope: &TrustedScope,
        args: &serde_json::Value,
        sandbox: &dyn SandboxPort,
        effect: &EffectId,
    ) -> CapabilityResult {
        // `query`, which is what the tool schema advertises. This read `q`,
        // so the argument the model actually sent was never seen and every
        // search refused itself as empty. `q` is still accepted because a
        // caller written against the old spelling should not start failing.
        let q = args
            .get("query")
            .or_else(|| args.get("q"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim();
        if q.is_empty() {
            return fail(
                effect,
                CapabilityId::Search,
                "query is required: name what to search for",
            );
        }
        let glob = args.get("glob").and_then(|v| v.as_str()).unwrap_or("**");
        let tree = self.tree_scope(scope);
        let paths = match sandbox.list(&tree, glob) {
            Ok(paths) => paths,
            Err(e) => return sandbox_fail(effect, CapabilityId::Search, e),
        };
        let mut hits = Vec::new();
        for path in paths {
            if hits.len() >= 32 {
                break;
            }
            let Ok(at) = ScopeBinding::bind(tree.clone(), &path) else {
                continue;
            };
            let Ok(content) = sandbox.read(&at) else {
                continue;
            };
            for (i, line) in content.lines().enumerate() {
                if line.contains(q) {
                    hits.push(serde_json::json!({
                        "path": path,
                        "line": i + 1,
                        "text": line,
                    }));
                    if hits.len() >= 32 {
                        break;
                    }
                }
            }
        }
        ok(
            effect,
            CapabilityId::Search,
            serde_json::json!({ "ok": true, "hits": hits }),
        )
    }

    fn apply_patch(
        &mut self,
        scope: &TrustedScope,
        args: &serde_json::Value,
        sandbox: &dyn SandboxPort,
        effect: &EffectId,
    ) -> CapabilityResult {
        let Some(path) = args.get("path").and_then(|v| v.as_str()) else {
            return fail(effect, CapabilityId::ApplyPatch, "path required");
        };
        let Some(content) = args.get("content").and_then(|v| v.as_str()) else {
            return fail(effect, CapabilityId::ApplyPatch, "content required");
        };
        let tree = self.tree_scope(scope);
        let Ok(at) = ScopeBinding::bind(tree.clone(), path) else {
            return fail(effect, CapabilityId::ApplyPatch, "outside scope");
        };
        let bytes = content.len() as u64;
        if bytes > scope.byte_cap() {
            return fail(effect, CapabilityId::ApplyPatch, "byte_cap");
        }
        let base = args.get("base_revision").and_then(|v| v.as_u64());
        // An adapter with a record decides the compare-and-swap atomically
        // with the write; one without leaves it to this counter, as before.
        // The record is the draft owner's. A member arrives with its own
        // session, and looking that up is `NoWorkspace`.
        let versioned = match sandbox.revision(tree.key()) {
            Ok(v) => v,
            Err(e) => return sandbox_fail(effect, CapabilityId::ApplyPatch, e),
        };
        if versioned.is_none() {
            if let Some(base) = base {
                if base != self.revision {
                    return conflict(effect, self.revision, base);
                }
            }
        }
        let written = match sandbox.write_at(&at, content, versioned.and(base)) {
            Ok(w) => w,
            Err(SandboxError::Conflict { head }) => {
                return conflict(effect, head, base.unwrap_or(head))
            }
            Err(e) => return sandbox_fail(effect, CapabilityId::ApplyPatch, e),
        };
        // Only after the adapter confirmed the write. A counter that moved on
        // a refused write would make the next compare-and-swap reject a
        // caller who had done nothing wrong.
        self.revision = written
            .revision
            .unwrap_or_else(|| self.revision.saturating_add(1));
        let mut payload = serde_json::json!({
            "revision": self.revision,
            "path": path,
            "committed": true,
        });
        // With a preview the compile status is per file, and may be an error
        // the write survived; without one there is nothing to report but
        // the write.
        if let Some(report) = &written.preview {
            payload["preview"] = report.to_json();
        }
        ok(effect, CapabilityId::ApplyPatch, payload)
    }

    fn run_suite(
        &self,
        scope: &TrustedScope,
        id: CapabilityId,
        args: &serde_json::Value,
        sandbox: &dyn SandboxPort,
        effect: &EffectId,
    ) -> CapabilityResult {
        if let Some(suite) = args.get("suite") {
            if !matches!(suite.as_str(), Some("test" | "unit")) {
                return fail(effect, id, "unknown suite");
            }
        }
        let Some(program) = self.test_program.as_deref() else {
            return fail(effect, id, "no test program configured");
        };
        // Where the bytes are, not where the caller is — the same question
        // `tree_scope` answers for the file half. A suite exists to run over
        // a tree, so a work-group member executing under its own session
        // would be testing an empty directory on any adapter whose sessions
        // are real ones, and reporting a pass for it.
        match sandbox.run(self.tree_scope(scope).key(), program, &BTreeMap::new()) {
            Ok(stdout) => ok(
                effect,
                id,
                serde_json::json!({ "ok": true, "stdout": stdout.trim() }),
            ),
            Err(e) => sandbox_fail(effect, id, e),
        }
    }

    fn preview(
        &self,
        scope: &TrustedScope,
        sandbox: &dyn SandboxPort,
        effect: &EffectId,
    ) -> CapabilityResult {
        match sandbox.serve(
            self.tree_scope(scope).key(),
            ServiceId::DevServer,
            &BTreeMap::new(),
        ) {
            Ok(status) => ok(
                effect,
                CapabilityId::Preview,
                serde_json::json!({ "status": status }),
            ),
            Err(error) => sandbox_fail(effect, CapabilityId::Preview, error),
        }
    }

    fn promote(&mut self, effect: &EffectId) -> CapabilityResult {
        self.published = Some(self.revision);
        ok(
            effect,
            CapabilityId::PromoteBuild,
            serde_json::json!({ "published": self.revision }),
        )
    }
}

/// Workspace policy plus the sandbox holding its bytes — the code-capable
/// agent plugin.
pub struct CodePlugin<S: SandboxPort> {
    workspace: Workspace,
    sandbox: S,
}

impl<S: SandboxPort> CodePlugin<S> {
    /// Bind a scoped policy to the sandbox adapter holding its tree.
    pub fn new(workspace: Workspace, sandbox: S) -> Self {
        Self { workspace, sandbox }
    }

    /// Borrow the workspace policy.
    pub fn workspace(&self) -> &Workspace {
        &self.workspace
    }

    /// Borrow the sandbox holding this workspace's bytes.
    ///
    /// The composition root needs it back to do the things that are the
    /// harness's rather than the agent's — committing a turn, reconciling to
    /// an artifact — and those are adapter methods, not capabilities. Handing
    /// the adapter back is not a widening: the caller supplied it.
    pub fn sandbox(&self) -> &S {
        &self.sandbox
    }

    /// Mutably borrow the workspace policy.
    pub fn workspace_mut(&mut self) -> &mut Workspace {
        &mut self.workspace
    }

    /// Invoke a workspace capability. Same surface as a model tool call.
    pub fn invoke(
        &mut self,
        id: CapabilityId,
        args: &serde_json::Value,
        call: &WorkspaceCall<'_>,
    ) -> CapabilityResult {
        self.workspace.handle(id, args, &self.sandbox, call)
    }
}

/// The paths a `paths` argument names, in either shape a model writes it.
///
/// A JSON array is the schema's shape. A single comma-separated string is what
/// a model sends anyway, often enough that reading only the array made every
/// such call silently fall through to a whole-tree glob. Accepting both is
/// cheaper than a refusal the model cannot act on, and unlike the glob
/// fallback it cannot answer a different question than the one asked.
///
/// Empty means "nothing was named" — the caller wants glob mode.
fn read_paths(arg: Option<&serde_json::Value>) -> Vec<String> {
    let split = |s: &str| -> Vec<String> {
        s.split(',')
            .map(str::trim)
            .filter(|p| !p.is_empty())
            .map(str::to_string)
            .collect()
    };
    match arg {
        Some(serde_json::Value::Array(items)) => items
            .iter()
            .filter_map(|p| p.as_str())
            .flat_map(split)
            .collect(),
        Some(serde_json::Value::String(s)) => split(s),
        _ => Vec::new(),
    }
}

fn ok(effect: &EffectId, id: CapabilityId, body: serde_json::Value) -> CapabilityResult {
    CapabilityResult {
        effect: effect.clone(),
        capability: id,
        outcome: Outcome::Ok,
        payload: Payload::inline_text(&body.to_string(), Class::Operational),
        classification: Class::Operational,
        trust: Trust::Trusted,
        subtree: None,
        block: BlockIndex::from_raw(0),
    }
}

/// Map a port refusal onto a capability failure.
///
/// One place, because four callers with their own match arms would have been
/// four copies that disagree the first time a variant is added.
fn sandbox_fail(effect: &EffectId, id: CapabilityId, e: SandboxError) -> CapabilityResult {
    let why = match e {
        SandboxError::NoExec => "noexec".to_string(),
        SandboxError::NoWorkspace => "no workspace".to_string(),
        SandboxError::Unavailable(why) => why,
        SandboxError::DeniedEgress => "denied egress".to_string(),
        SandboxError::Budget => "budget".to_string(),
        SandboxError::Failed(e) => e,
        SandboxError::Conflict { head } => format!("conflict: the head is revision {head}"),
    };
    fail(effect, id, &why)
}

pub(crate) fn fail(effect: &EffectId, id: CapabilityId, why: &str) -> CapabilityResult {
    CapabilityResult {
        effect: effect.clone(),
        capability: id,
        outcome: Outcome::Failed,
        payload: Payload::inline_text(why, Class::Operational),
        classification: Class::Operational,
        trust: Trust::Trusted,
        subtree: None,
        block: BlockIndex::from_raw(0),
    }
}

fn conflict(effect: &EffectId, revision: u64, expected: u64) -> CapabilityResult {
    CapabilityResult {
        effect: effect.clone(),
        capability: CapabilityId::ApplyPatch,
        outcome: Outcome::Conflict,
        payload: Payload::inline_text(
            &serde_json::json!({ "revision": revision, "expected": expected }).to_string(),
            Class::Operational,
        ),
        classification: Class::Operational,
        trust: Trust::Trusted,
        subtree: None,
        block: BlockIndex::from_raw(0),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::sandbox::{memory_sandbox, no_exec, session_process};

    fn scope(globs: &[&str], cap: u64) -> TrustedScope {
        TrustedScope::resolve(
            TenantId::from_raw(1),
            SubjectId::from_raw(1),
            SessionId::from_raw(9),
            globs.iter().map(|s| (*s).to_string()).collect(),
            cap,
        )
    }

    fn pack() -> Registry {
        let mut r = Registry::new();
        r.register(crate::capabilities::pack_workspace::read_files())
            .unwrap();
        r.register(crate::capabilities::pack_workspace::search())
            .unwrap();
        r.register(crate::capabilities::pack_workspace::apply_patch())
            .unwrap();
        r.register(crate::capabilities::pack_workspace::preview())
            .unwrap();
        r.register(crate::capabilities::pack_workspace::run_tests())
            .unwrap();
        r.register(crate::capabilities::pack_workspace::promote_build())
            .unwrap();
        r
    }

    fn effect(session: u128) -> EffectId {
        EffectId::new(
            SessionId::from_raw(session),
            EpochId::INITIAL,
            Seq::from_raw(1),
            EffectPath::root(0),
        )
    }

    fn model<'a>(reg: &'a Registry, pol: &'a Policy) -> WorkspaceCall<'a> {
        WorkspaceCall::model(reg, effect(9), pol)
    }

    fn principal<'a>(reg: &'a Registry, pol: &'a Policy) -> WorkspaceCall<'a> {
        WorkspaceCall::principal(reg, effect(9), pol)
    }

    fn json(r: &CapabilityResult) -> serde_json::Value {
        match &r.payload {
            Payload::Inline { bytes, .. } => {
                serde_json::from_slice(bytes).unwrap_or(serde_json::json!(null))
            }
            _ => serde_json::json!(null),
        }
    }

    /// The loop this exists to prevent, in the shape it actually happened:
    /// the model asks for a file that was never created, is told `Ok` with
    /// nothing in it, cannot tell that from an empty file, and asks again
    /// with the list permuted. Thirteen times in one historical session.
    #[test]
    fn asking_for_a_file_that_is_not_there_fails_instead_of_answering_empty() {
        let sb = memory_sandbox();
        let ws = Workspace::new(scope(&["src/**"], 4096));
        let mut plugin = CodePlugin::new(ws, sb);
        let reg = pack();
        let pol = Policy::default();
        let call = model(&reg, &pol);

        let read = plugin.invoke(
            CapabilityId::ReadFiles,
            &serde_json::json!({"paths": ["src/App.tsx"]}),
            &call,
        );
        assert_eq!(read.outcome, Outcome::Failed);
        let why = read.payload.as_text().unwrap_or_default();
        assert!(
            why.contains("src/App.tsx") && why.contains("no such file"),
            "the refusal has to be actionable: {why}"
        );
    }

    /// A model writes `paths` as one comma-separated string about as often as
    /// it writes an array. Reading only the array sent every such call to the
    /// glob branch, which answered with the whole tree — a different question
    /// than the one asked, returned as a success.
    #[test]
    fn paths_may_be_a_string_or_an_array() {
        assert_eq!(
            read_paths(Some(&serde_json::json!("src/a.rs, src/b.rs"))),
            vec!["src/a.rs".to_string(), "src/b.rs".to_string()]
        );
        assert_eq!(
            read_paths(Some(&serde_json::json!(["src/a.rs", "src/b.rs"]))),
            vec!["src/a.rs".to_string(), "src/b.rs".to_string()]
        );
        assert!(
            read_paths(None).is_empty(),
            "naming nothing still means glob mode"
        );
        assert!(
            read_paths(Some(&serde_json::json!("  ,  "))).is_empty(),
            "a string of separators names no path"
        );

        let sb = memory_sandbox();
        sb.seed(scope(&[], 0).key(), "src/a.rs", "CONTENT_A");
        let ws = Workspace::new(scope(&["src/**"], 4096));
        let mut plugin = CodePlugin::new(ws, sb);
        let reg = pack();
        let pol = Policy::default();
        let call = model(&reg, &pol);

        let read = plugin.invoke(
            CapabilityId::ReadFiles,
            &serde_json::json!({"paths": "src/a.rs"}),
            &call,
        );
        assert_eq!(read.outcome, Outcome::Ok);
        assert_eq!(json(&read)["files"]["src/a.rs"], "CONTENT_A");
    }

    /// The names here are the contract the tool schema advertises. They are
    /// asserted as literals because the schema lives in the binary that
    /// describes the tools and cannot be read from here — `search` was
    /// described as `query` and read `q` for long enough that every search
    /// refused itself as empty, and nothing failed until a person tried one.
    #[test]
    fn the_documented_argument_names_are_the_ones_read() {
        let sb = memory_sandbox();
        sb.seed(scope(&[], 0).key(), "src/a.rs", "fn add() {}");
        let ws = Workspace::new(scope(&["src/**"], 4096));
        let mut plugin = CodePlugin::new(ws, sb);
        let reg = pack();
        let pol = Policy::default();
        let call = model(&reg, &pol);

        let found = plugin.invoke(
            CapabilityId::Search,
            &serde_json::json!({"query": "fn add"}),
            &call,
        );
        assert_eq!(
            found.outcome,
            Outcome::Ok,
            "search reads `query`: {:?}",
            found.payload.as_text()
        );
        assert_eq!(json(&found)["hits"][0]["path"], "src/a.rs");

        // And an absent query is refused by name rather than silently
        // searching for nothing.
        let empty = plugin.invoke(CapabilityId::Search, &serde_json::json!({}), &call);
        assert_eq!(empty.outcome, Outcome::Failed);
        assert!(empty
            .payload
            .as_text()
            .is_some_and(|t| t.contains("query is required")));
    }

    #[test]
    fn code_plugin_reads_searches_patches_like_a_cli() {
        let sb = memory_sandbox();
        sb.seed(
            scope(&[], 0).key(),
            "src/lib.rs",
            "fn add(a: i64, b: i64) -> i64 { a + b }\n",
        );
        sb.seed(scope(&[], 0).key(), "README.md", "out of scope\n");
        let ws = Workspace::new(scope(&["src/**"], 4096));
        let mut plugin = CodePlugin::new(ws, sb);
        let reg = pack();
        let pol = Policy::default();
        let call = model(&reg, &pol);

        let found = plugin.invoke(
            CapabilityId::Search,
            &serde_json::json!({"q": "fn add", "glob": "src/**"}),
            &call,
        );
        assert_eq!(found.outcome, Outcome::Ok);
        assert_eq!(json(&found)["hits"][0]["path"], "src/lib.rs");

        let read = plugin.invoke(
            CapabilityId::ReadFiles,
            &serde_json::json!({"paths": ["src/lib.rs"]}),
            &call,
        );
        assert!(json(&read)["files"]["src/lib.rs"]
            .as_str()
            .unwrap()
            .contains("fn add"));

        // Out of scope and said so. This used to assert `Ok` with an empty
        // map, which is the shape that loops: a caller cannot tell it from a
        // file that is genuinely empty, so it asks again.
        let outside = plugin.invoke(
            CapabilityId::ReadFiles,
            &serde_json::json!({"paths": ["README.md"]}),
            &call,
        );
        assert_eq!(outside.outcome, Outcome::Failed);
        assert!(outside.effect.session == SessionId::from_raw(9));
        assert!(
            outside
                .payload
                .as_text()
                .is_some_and(|t| t.contains("README.md")),
            "the refusal names the path"
        );

        let patch = plugin.invoke(
            CapabilityId::ApplyPatch,
            &serde_json::json!({
                "path": "src/lib.rs",
                "content": "fn add(a: i64, b: i64) -> i64 { a + b + 1 }\n"
            }),
            &call,
        );
        assert_eq!(patch.outcome, Outcome::Ok);
        assert!(json(&patch).get("compile").is_none());

        // The patch is in the adapter's tree, which is the whole claim: the
        // pack kept no copy to read this back from.
        let after = plugin.invoke(
            CapabilityId::ReadFiles,
            &serde_json::json!({"paths": ["src/lib.rs"]}),
            &call,
        );
        assert!(json(&after)["files"]["src/lib.rs"]
            .as_str()
            .unwrap()
            .contains("a + b + 1"));
    }

    /// The execution half of the same surface, against an adapter that has
    /// it. `MemorySandbox` holds a tree and cannot run, so these two halves
    /// stay split here. `golem-sandbox-local` satisfies both contracts and is
    /// where patch-then-run is exercised end to end.
    #[test]
    fn code_plugin_runs_suites_through_the_sandbox() {
        let mut ws = Workspace::new(scope(&["src/**"], 4096));
        ws.set_test_program("echo GOLEM_TEST_OK");
        let mut plugin = CodePlugin::new(ws, session_process());
        let reg = pack();
        let pol = Policy::default();
        let call = model(&reg, &pol);

        let tests = plugin.invoke(
            CapabilityId::RunTests,
            &serde_json::json!({"suite": "unit"}),
            &call,
        );
        assert_eq!(tests.outcome, Outcome::Ok);
        assert_eq!(json(&tests)["stdout"], "GOLEM_TEST_OK");

        let promo = plugin.invoke(CapabilityId::PromoteBuild, &serde_json::json!({}), &call);
        assert_eq!(promo.outcome, Outcome::Failed);
    }

    #[test]
    fn preview_serves_rather_than_echoing() {
        let mut plugin =
            CodePlugin::new(Workspace::new(scope(&["src/**"], 4096)), memory_sandbox());
        let reg = pack();
        let pol = Policy::default();
        let call = model(&reg, &pol);
        let result = plugin.invoke(CapabilityId::Preview, &serde_json::json!({}), &call);
        assert_eq!(result.outcome, Outcome::Ok);
        let body = json(&result);
        assert!(body.get("status").is_some(), "{body}");
        assert!(body.get("stdout").is_none());
    }

    /// The pack owns no bytes: a patch it accepted is in the adapter's tree.
    #[test]
    fn the_pack_stores_nothing_and_the_adapter_stores_everything() {
        let sb = memory_sandbox();
        let sc = scope(&["src/**"], 4096);
        let mut ws = Workspace::new(sc.clone());
        let reg = pack();
        let pol = Policy::default();
        let call = model(&reg, &pol);

        let r = ws.handle(
            CapabilityId::ApplyPatch,
            &serde_json::json!({"path": "src/a.rs", "content": "written"}),
            &sb,
            &call,
        );
        assert_eq!(r.outcome, Outcome::Ok);

        let at = ScopeBinding::bind(sc, "src/a.rs").unwrap();
        assert_eq!(sb.read(&at).unwrap(), "written");
    }

    /// A refusing adapter means a failed patch that wrote nothing, and a
    /// revision that did not move — a write that did not happen is not a
    /// revision that happened.
    #[test]
    fn a_patch_against_a_refusing_adapter_fails_having_written_nothing() {
        let mut ws = Workspace::new(scope(&["src/**"], 4096));
        let reg = pack();
        let pol = Policy::default();
        let call = model(&reg, &pol);

        let r = ws.handle(
            CapabilityId::ApplyPatch,
            &serde_json::json!({"path": "src/a.rs", "content": "written"}),
            &no_exec(),
            &call,
        );
        assert_eq!(r.outcome, Outcome::Failed);
        assert_eq!(ws.revision(), 0);
    }

    #[test]
    fn apply_patch_enforces_scope_bytes_and_cas() {
        let mut ws = Workspace::new(scope(&["src/**"], 8));
        let no = no_exec();
        let reg = pack();
        let pol = Policy::default();
        let call = model(&reg, &pol);
        assert_eq!(
            ws.handle(
                CapabilityId::ApplyPatch,
                &serde_json::json!({"path": "lib.rs", "content": "hi"}),
                &no,
                &call,
            )
            .outcome,
            Outcome::Failed
        );
        let mut ws = Workspace::new(scope(&["src/**"], 8));
        assert_eq!(
            ws.handle(
                CapabilityId::ApplyPatch,
                &serde_json::json!({"path": "src/a.rs", "content": "too-long-content"}),
                &no,
                &call,
            )
            .outcome,
            Outcome::Failed
        );
        let sb = memory_sandbox();
        let mut ws = Workspace::new(scope(&["src/**"], 4096));
        let r = ws.handle(
            CapabilityId::ApplyPatch,
            &serde_json::json!({"path": "src/a.rs", "content": "COMPILE_FAIL"}),
            &sb,
            &call,
        );
        assert_eq!(r.outcome, Outcome::Ok);
        assert!(json(&r).get("compile").is_none());
        let at = ScopeBinding::bind(scope(&["src/**"], 4096), "src/a.rs").unwrap();
        assert_eq!(sb.read(&at).unwrap(), "COMPILE_FAIL");
        let mut ws = Workspace::new(scope(&["src/**"], 4096));
        let stale = ws.handle(
            CapabilityId::ApplyPatch,
            &serde_json::json!({
                "path": "src/a.rs",
                "content": "ok",
                "base_revision": 99
            }),
            &no,
            &call,
        );
        assert_eq!(stale.outcome, Outcome::Conflict);
    }

    /// File operations bind under a rebuilt scope (`tree_scope`). Rebuilding
    /// through `resolve` alone would drop the app the adapter keys on.
    #[test]
    fn the_tree_scope_keeps_the_callers_app() {
        let app = crate::types::AppId::parse("shop").unwrap();
        let ws = Workspace::new(scope(&["widgets/**"], 64));
        let caller = scope(&["widgets/**"], 64).with_app(app.clone());
        assert_eq!(ws.tree_scope(&caller).app(), Some(&app));
        assert_eq!(ws.tree_scope(&scope(&["widgets/**"], 64)).app(), None);
    }

    /// Two nodes, one app: the second node's `Workspace` has never seen a
    /// write, so only the store can tell it its base is stale.
    #[test]
    fn the_revision_and_its_compare_and_swap_are_the_stores() {
        use crate::source::{MemorySource, SourceStore, Stored};
        use crate::types::{AppId, SessionKey};
        use std::sync::Arc;

        let store: Arc<dyn SourceStore> = Arc::new(MemorySource::default());
        let sc = scope(&["src/**"], 4096);
        let key = SessionKey {
            tenant: sc.tenant(),
            subject: sc.subject(),
            session: sc.session(),
        };
        let node = || {
            let s = Stored::new(Arc::clone(&store), memory_sandbox());
            s.open(key, AppId::parse("shop").unwrap());
            s
        };
        let (one, two) = (node(), node());
        let reg = pack();
        let pol = Policy::default();
        let call = model(&reg, &pol);
        let mut ws_one = Workspace::new(sc.clone());
        let mut ws_two = Workspace::new(sc.clone());

        let first = ws_one.handle(
            CapabilityId::ApplyPatch,
            &serde_json::json!({"path": "src/a.rs", "content": "one", "base_revision": 0}),
            &one,
            &call,
        );
        assert_eq!(first.outcome, Outcome::Ok);
        assert_eq!(json(&first)["revision"], 1);

        let stale = ws_two.handle(
            CapabilityId::ApplyPatch,
            &serde_json::json!({"path": "src/a.rs", "content": "two", "base_revision": 0}),
            &two,
            &call,
        );
        assert_eq!(stale.outcome, Outcome::Conflict);
        assert_eq!(json(&stale)["revision"], 1);
        assert_eq!(json(&stale)["expected"], 0);

        let read = ws_two.handle(
            CapabilityId::ReadFiles,
            &serde_json::json!({"paths": ["src/a.rs"]}),
            &two,
            &call,
        );
        assert_eq!(
            json(&read)["revision"],
            1,
            "a read reports the store's head"
        );

        let fresh = ws_two.handle(
            CapabilityId::ApplyPatch,
            &serde_json::json!({"path": "src/a.rs", "content": "two", "base_revision": 1}),
            &two,
            &call,
        );
        assert_eq!(fresh.outcome, Outcome::Ok);
        assert_eq!(json(&fresh)["revision"], 2);
        assert_eq!(ws_two.revision(), 2);
    }

    /// A work-group member carries its own session. The bytes and the
    /// revision live under the draft owner, so a lookup on the member key
    /// is `NoWorkspace` and the patch never lands.
    #[test]
    fn a_member_session_uses_the_owners_revision() {
        use crate::source::{MemorySource, SourceStore, Stored};
        use crate::types::{AppId, SessionKey};
        use std::sync::Arc;

        let store: Arc<dyn SourceStore> = Arc::new(MemorySource::default());
        let owner = scope(&["src/**"], 4096);
        let key = SessionKey {
            tenant: owner.tenant(),
            subject: owner.subject(),
            session: owner.session(),
        };
        let sandbox = Stored::new(Arc::clone(&store), memory_sandbox());
        sandbox.open(key, AppId::parse("shop").unwrap());

        let member = owner
            .narrow(vec!["src/**".into()], SessionId::from_raw(99))
            .unwrap();
        assert_ne!(member.key(), key);

        let reg = pack();
        let pol = Policy::default();
        let call = model(&reg, &pol);
        let mut ws = Workspace::new(owner);

        let first = ws.handle_scoped(
            &member,
            CapabilityId::ApplyPatch,
            &serde_json::json!({"path": "src/a.rs", "content": "one", "base_revision": 0}),
            &sandbox,
            &call,
        );
        assert_eq!(first.outcome, Outcome::Ok);
        assert_eq!(json(&first)["revision"], 1);

        let read = ws.handle_scoped(
            &member,
            CapabilityId::ReadFiles,
            &serde_json::json!({"paths": ["src/a.rs"]}),
            &sandbox,
            &call,
        );
        assert_eq!(read.outcome, Outcome::Ok);
        assert_eq!(json(&read)["revision"], 1);
        assert_eq!(json(&read)["files"]["src/a.rs"], "one");
    }

    #[test]
    fn run_tests_noexec_refuses_and_unknown_suite_fails() {
        let mut ws = Workspace::new(scope(&["**"], 1));
        let reg = pack();
        let pol = Policy::default();
        let call = model(&reg, &pol);
        let r = ws.handle(
            CapabilityId::RunTests,
            &serde_json::json!({"suite": "unit"}),
            &session_process(),
            &call,
        );
        assert_eq!(
            r.outcome,
            Outcome::Failed,
            "an executable sandbox still needs an explicit program"
        );
        ws.set_test_program("echo GOLEM_TEST_OK");
        let r = ws.handle(
            CapabilityId::RunTests,
            &serde_json::json!({}),
            &no_exec(),
            &call,
        );
        assert_eq!(r.outcome, Outcome::Failed);
        let r = ws.handle(
            CapabilityId::RunTests,
            &serde_json::json!({"suite": "rm -rf /"}),
            &session_process(),
            &call,
        );
        assert_eq!(r.outcome, Outcome::Failed);
        let r = ws.handle(
            CapabilityId::Preview,
            &serde_json::json!({"suite": "test"}),
            &session_process(),
            &call,
        );
        assert_eq!(r.outcome, Outcome::Failed);
    }

    #[test]
    fn promote_is_principal_only_and_search_needs_query() {
        let mut ws = Workspace::new(scope(&["**"], 1));
        let no = no_exec();
        let reg = pack();
        let pol = Policy::default();
        let model_call = model(&reg, &pol);
        let principal_call = principal(&reg, &pol);
        assert_eq!(
            ws.handle(
                CapabilityId::Search,
                &serde_json::json!({"q": ""}),
                &no,
                &model_call
            )
            .outcome,
            Outcome::Failed
        );
        assert_eq!(
            ws.handle(
                CapabilityId::PromoteBuild,
                &serde_json::json!({}),
                &no,
                &model_call
            )
            .outcome,
            Outcome::Failed
        );
        let p = ws.handle(
            CapabilityId::PromoteBuild,
            &serde_json::json!({}),
            &no,
            &principal_call,
        );
        assert_eq!(p.outcome, Outcome::Ok);
        assert_eq!(ws.published(), Some(ws.revision()));
        assert_eq!(
            ws.handle(
                CapabilityId::AskUser,
                &serde_json::json!({}),
                &no,
                &model_call
            )
            .outcome,
            Outcome::Failed
        );
    }

    #[test]
    fn glob_read_skips_out_of_scope_including_starstar() {
        let sb = memory_sandbox();
        sb.seed(scope(&[], 0).key(), "src/a.rs", "a");
        sb.seed(scope(&[], 0).key(), "docs/x.md", "x");
        let mut ws = Workspace::new(scope(&["**"], 1));
        let reg = pack();
        let pol = Policy::default();
        let call = model(&reg, &pol);
        let r = ws.handle(
            CapabilityId::ReadFiles,
            &serde_json::json!({"glob": "**"}),
            &sb,
            &call,
        );
        let body = json(&r);
        let files = body["files"].as_object().unwrap();
        assert!(files.contains_key("src/a.rs"));
        assert!(files.contains_key("docs/x.md"));
        let mut tight = Workspace::new(scope(&["src/**"], 1));
        let r = tight.handle(
            CapabilityId::ReadFiles,
            &serde_json::json!({"glob": "src/**"}),
            &sb,
            &call,
        );
        let body = json(&r);
        let files = body["files"].as_object().unwrap();
        assert!(files.contains_key("src/a.rs"));
        assert!(!files.contains_key("docs/x.md"));
    }

    fn tainted<'a>(reg: &'a Registry, pol: &'a Policy) -> WorkspaceCall<'a> {
        model(reg, pol).with_labels(
            FlowLabel {
                class: Class::Operational,
                trust: Trust::Untrusted,
            },
            FlowLabel::operational_trusted(),
        )
    }

    /// A tainted model cannot patch, and no argument can talk its way out.
    ///
    /// This test used to assert the opposite third case: that declaring
    /// `authority(&["workspace"])` and seeding a matching scope fact let the
    /// same tainted patch through. That escape is what this commit removes,
    /// because overwriting an identifier constrains *which* file a mutation
    /// touches and says nothing about *whether* it happens.
    ///
    /// The replacement escape is a principal frame, which this capability
    /// cannot use while it is declared [`Initiator::Model`] — a gap left
    /// visible here rather than papered over.
    #[test]
    fn a_tainted_model_cannot_patch_and_no_argument_changes_that() {
        let no = no_exec();
        let pol = Policy::default();
        let mut reg = Registry::new();
        reg.register(crate::capabilities::pack_workspace::apply_patch())
            .unwrap();

        let patch = serde_json::json!({ "path": "src/a.rs", "content": "ok" });
        let forged = serde_json::json!({
            "path": "src/a.rs",
            "content": "ok",
            "workspace": "forged"
        });

        for args in [&patch, &forged] {
            let mut ws = Workspace::new(scope(&["src/**"], 4096));
            assert_eq!(
                ws.handle(CapabilityId::ApplyPatch, args, &no, &tainted(&reg, &pol))
                    .outcome,
                Outcome::Failed,
                "a tainted patch was allowed: {args}"
            );
        }

        // The refusal is the taint and nothing else: the same call from a
        // clean session succeeds. It needs a tree to succeed into, so this
        // half uses the adapter that has one.
        let mut clean = Workspace::new(scope(&["src/**"], 4096));
        assert_eq!(
            clean
                .handle(
                    CapabilityId::ApplyPatch,
                    &patch,
                    &memory_sandbox(),
                    &model(&reg, &pol)
                )
                .outcome,
            Outcome::Ok
        );
    }

    /// The principal is the escape, and it has to be reachable to be one.
    ///
    /// The untrusted-control rule refuses a model-initiated mutation from a
    /// tainted session, and a principal frame is outside the rule because a
    /// human chose the call. But a capability declared [`Initiator::Model`]
    /// refuses a principal call outright, so both frames were refused and the
    /// escape existed only on paper — an agent that read anything could never
    /// patch again, with no declaration that fixed it.
    ///
    /// `apply_patch` is declared [`Initiator::Either`] for exactly this.
    #[test]
    fn a_principal_can_patch_a_session_the_model_cannot() {
        let no = no_exec();
        let pol = Policy::default();
        let mut reg = Registry::new();
        reg.register(crate::capabilities::pack_workspace::apply_patch())
            .unwrap();
        let patch = serde_json::json!({ "path": "src/a.rs", "content": "ok" });

        let principal = WorkspaceCall::principal(
            &reg,
            EffectId::new(
                SessionId::from_raw(1),
                EpochId::INITIAL,
                Seq::from_raw(1),
                EffectPath::root(0),
            ),
            &pol,
        )
        .with_labels(
            FlowLabel {
                class: Class::Operational,
                trust: Trust::Untrusted,
            },
            FlowLabel::operational_trusted(),
        );

        let mut ws = Workspace::new(scope(&["src/**"], 4096));
        assert_eq!(
            ws.handle(
                CapabilityId::ApplyPatch,
                &patch,
                &memory_sandbox(),
                &principal
            )
            .outcome,
            Outcome::Ok
        );

        // Same session state, model frame: still refused.
        let mut ws = Workspace::new(scope(&["src/**"], 4096));
        assert_eq!(
            ws.handle(CapabilityId::ApplyPatch, &patch, &no, &tainted(&reg, &pol))
                .outcome,
            Outcome::Failed
        );
    }
}
