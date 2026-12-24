//! Parent-orchestrated work groups on one workspace draft.
//!
//! A work group is a named child set plus a BindPatch scope and a slice of
//! the subject knowledge graph. The parent writes facts; members read that
//! slice and edit the draft. There is no sibling mailbox.

use std::collections::BTreeMap;

use crate::sandbox::SandboxPort;
use crate::types::*;
use thiserror::Error;

use crate::capabilities::workspace::{Workspace, WorkspaceCall};

const MAX_GROUPS: usize = 8;
const MAX_MEMBERS: usize = 16;

/// Stable id for a work group (slug of the name).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WorkGroupId(String);

impl WorkGroupId {
    /// The slug string.
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Build an id from a slug without creating a group (lookups / tests).
    pub fn parse(slug: impl Into<String>) -> Self {
        Self(slug.into())
    }
}

/// One named group: scope globs and member child sessions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorkGroup {
    id: WorkGroupId,
    name: String,
    globs: Vec<String>,
    members: Vec<SessionId>,
}

impl WorkGroup {
    /// Group id.
    pub fn id(&self) -> &WorkGroupId {
        &self.id
    }

    /// Display name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// BindPatch globs for this group's children.
    pub fn globs(&self) -> &[String] {
        &self.globs
    }

    /// Child session ids the parent joined.
    pub fn members(&self) -> &[SessionId] {
        &self.members
    }
}

/// A knowledge node scoped to one work group.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GroupNode {
    /// Stable node id (from label).
    pub id: String,
    /// Kind (fact, handoff, constraint, …).
    pub kind: String,
    /// Short title.
    pub label: String,
    /// Body the child may fold into context.
    pub body: String,
    /// Classification of this fact (parent-stamped; never inferred from body).
    pub classification: Class,
    /// Whether the body may drive unwrapped control flow.
    pub trust: Trust,
    /// Joined flow label for the node.
    pub flow: FlowLabel,
}

/// An edge on the group subgraph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GroupEdge {
    /// From node id.
    pub from: String,
    /// Relation.
    pub rel: String,
    /// To node id.
    pub to: String,
}

/// Read-only graph slice for one work group.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GroupGraph {
    /// Nodes visible to members.
    pub nodes: Vec<GroupNode>,
    /// Edges whose both ends are in this slice.
    pub edges: Vec<GroupEdge>,
}

impl GroupGraph {
    /// The label a member inherits by folding this slice into its context.
    ///
    /// A child that reads the graph reads every node in it, so the label it
    /// takes on is the join of all of them. Pass this to
    /// [`WorkspaceCall::with_labels`] so a group whose graph carries untrusted
    /// content cannot mutate on the strength of it.
    pub fn flow(&self) -> FlowLabel {
        self.nodes
            .iter()
            .fold(FlowLabel::operational_trusted(), |acc, n| acc.join(n.flow))
    }
}

/// Why a work-group operation was refused.
#[derive(Clone, Debug, Error, PartialEq, Eq)]
pub enum WorkGroupError {
    /// Name empty or not unique.
    #[error("bad group name")]
    BadName,
    /// At most [`MAX_GROUPS`] groups per board.
    #[error("too many groups")]
    TooManyGroups,
    /// Unknown group id.
    #[error("unknown group")]
    UnknownGroup,
    /// Child is not a member of the group.
    #[error("not a member")]
    NotMember,
    /// Member cap reached.
    #[error("too many members")]
    TooManyMembers,
    /// Fact/edge incomplete or missing endpoint.
    #[error("bad graph")]
    BadGraph,
    /// Group globs empty or not a subset of the board scope.
    #[error("scope")]
    Scope,
}

/// Parent board: one draft, many work groups, one subject graph.
pub struct WorkspaceBoard {
    draft: Workspace,
    groups: BTreeMap<WorkGroupId, WorkGroup>,
    nodes: Vec<(WorkGroupId, GroupNode)>,
    edges: Vec<(WorkGroupId, GroupEdge)>,
}

impl WorkspaceBoard {
    /// Empty draft policy under `scope` (usually the full workspace globs).
    pub fn new(scope: TrustedScope) -> Self {
        Self {
            draft: Workspace::new(scope),
            groups: BTreeMap::new(),
            nodes: Vec::new(),
            edges: Vec::new(),
        }
    }

    /// Shared draft policy the groups edit.
    pub fn draft(&self) -> &Workspace {
        &self.draft
    }

    /// Mutably borrow the draft policy (parent apply).
    pub fn draft_mut(&mut self) -> &mut Workspace {
        &mut self.draft
    }

    /// Groups on this board.
    pub fn groups(&self) -> impl Iterator<Item = &WorkGroup> {
        self.groups.values()
    }

    /// Create a work group. Name must be unique after slugging.
    pub fn create_group(
        &mut self,
        name: &str,
        globs: Vec<String>,
    ) -> Result<WorkGroupId, WorkGroupError> {
        let name = name.trim();
        if name.is_empty() {
            return Err(WorkGroupError::BadName);
        }
        if globs.is_empty() || globs.iter().any(|g| g.is_empty()) {
            return Err(WorkGroupError::Scope);
        }
        if self
            .draft
            .scope()
            .narrow(globs.clone(), self.draft.scope().session())
            .is_err()
        {
            return Err(WorkGroupError::Scope);
        }
        if self.groups.len() >= MAX_GROUPS {
            return Err(WorkGroupError::TooManyGroups);
        }
        let id = WorkGroupId(slug(name));
        if id.0.is_empty() || self.groups.contains_key(&id) {
            return Err(WorkGroupError::BadName);
        }
        self.groups.insert(
            id.clone(),
            WorkGroup {
                id: id.clone(),
                name: name.to_string(),
                globs,
                members: Vec::new(),
            },
        );
        Ok(id)
    }

    /// Join a child session to a group.
    pub fn join(&mut self, group: &WorkGroupId, child: SessionId) -> Result<(), WorkGroupError> {
        let g = self
            .groups
            .get_mut(group)
            .ok_or(WorkGroupError::UnknownGroup)?;
        if g.members.contains(&child) {
            return Ok(());
        }
        if g.members.len() >= MAX_MEMBERS {
            return Err(WorkGroupError::TooManyMembers);
        }
        g.members.push(child);
        Ok(())
    }

    /// Parent publishes a fact onto the group's graph (handoff / constraint).
    ///
    /// `flow` is the label of whatever the body was derived from, and the
    /// caller has to supply it. These fields used to be struct literals —
    /// `Operational` / `Trusted` on every node, forever — which left the
    /// channel unlabeled in substance while looking labeled in the type. A
    /// reader seeing `Trust::Trusted` could not tell whether it was derived
    /// or asserted.
    ///
    /// The flow that matters: `pack_knowledge` outputs are declared
    /// `Trust::Untrusted`, so a parent summarizing a help-centre search into a
    /// fact is handing untrusted content into a child's context and must pass
    /// that label rather than invent `Trusted`.
    /// [`child_invoke`](Self::child_invoke) folds the slice's label into the
    /// member's call, so the child's own mutations are then subject to the
    /// untrusted-control rule.
    pub fn share_fact(
        &mut self,
        group: &WorkGroupId,
        kind: &str,
        label: &str,
        body: &str,
        flow: FlowLabel,
    ) -> Result<GroupNode, WorkGroupError> {
        if !self.groups.contains_key(group) {
            return Err(WorkGroupError::UnknownGroup);
        }
        let label = label.trim();
        if label.is_empty() {
            return Err(WorkGroupError::BadGraph);
        }
        let mut id = slug(label);
        if id.is_empty() {
            return Err(WorkGroupError::BadGraph);
        }
        if self.nodes.iter().any(|(g, n)| g == group && n.id == id) {
            let mut n = 2u32;
            loop {
                let candidate = format!("{id}-{n}");
                if !self
                    .nodes
                    .iter()
                    .any(|(g, nd)| g == group && nd.id == candidate)
                {
                    id = candidate;
                    break;
                }
                n = n.saturating_add(1);
            }
        }
        let node = GroupNode {
            id,
            kind: kind.trim().to_string(),
            label: label.to_string(),
            body: body.trim().to_string(),
            classification: flow.class,
            trust: flow.trust,
            flow,
        };
        self.nodes.push((group.clone(), node.clone()));
        Ok(node)
    }

    /// Parent links two facts already on the same group.
    pub fn share_edge(
        &mut self,
        group: &WorkGroupId,
        from: &str,
        rel: &str,
        to: &str,
    ) -> Result<GroupEdge, WorkGroupError> {
        if !self.groups.contains_key(group) {
            return Err(WorkGroupError::UnknownGroup);
        }
        let from = slug(from.trim());
        let to = slug(to.trim());
        let rel = rel.trim();
        if from.is_empty() || to.is_empty() || rel.is_empty() {
            return Err(WorkGroupError::BadGraph);
        }
        let in_group = |id: &str| self.nodes.iter().any(|(g, n)| g == group && n.id == id);
        if !in_group(&from) || !in_group(&to) {
            return Err(WorkGroupError::BadGraph);
        }
        let edge = GroupEdge {
            from,
            rel: rel.to_string(),
            to,
        };
        self.edges.push((group.clone(), edge.clone()));
        Ok(edge)
    }

    /// Graph slice a member may fold into context. Non-members are refused.
    pub fn context(
        &self,
        group: &WorkGroupId,
        child: SessionId,
    ) -> Result<GroupGraph, WorkGroupError> {
        let g = self.groups.get(group).ok_or(WorkGroupError::UnknownGroup)?;
        if !g.members.contains(&child) {
            return Err(WorkGroupError::NotMember);
        }
        Ok(self.slice(group))
    }

    /// Parent may read any group's graph (orchestration).
    pub fn parent_context(&self, group: &WorkGroupId) -> Result<GroupGraph, WorkGroupError> {
        if !self.groups.contains_key(group) {
            return Err(WorkGroupError::UnknownGroup);
        }
        Ok(self.slice(group))
    }

    /// Child workspace call, scoped to the group BindPatch via [`TrustedScope::narrow`].
    pub fn child_invoke(
        &mut self,
        group: &WorkGroupId,
        child: SessionId,
        id: CapabilityId,
        args: &serde_json::Value,
        sandbox: &dyn SandboxPort,
        call: &WorkspaceCall<'_>,
    ) -> Result<CapabilityResult, WorkGroupError> {
        let g = self
            .groups
            .get(group)
            .ok_or(WorkGroupError::UnknownGroup)?
            .clone();
        if !g.members.contains(&child) {
            return Err(WorkGroupError::NotMember);
        }
        let scope = self
            .draft
            .scope()
            .narrow(g.globs.clone(), child)
            .map_err(|_| WorkGroupError::Scope)?;
        // Everything on the group's slice is in the child's context, so it is
        // part of the control context of anything the child decides next. A
        // group holding an untrusted fact cannot mutate on the strength of it.
        let graph_flow = self.slice_flow(group);
        let child_call = call.with_session(child).with_labels(
            call.pc_label.join(graph_flow),
            call.arg_label.join(graph_flow),
        );
        // Groups may overlap. Nothing here requires disjoint globs, and that is
        // a real use case — two agents on one module — but it means a
        // group-scoped write can land on a path a sibling group is also editing.
        // `apply_patch` is a whole-file overwrite, so without a precondition
        // both writes return `Ok` and the last one silently wins.
        //
        // A compare-and-swap is the control, so it is required here rather than
        // offered: the safe path should not be the one a child has to remember.
        // The parent writing through `handle` directly is unaffected, because
        // the parent holds the whole draft and has no sibling to race.
        if id == CapabilityId::ApplyPatch
            && args.get("base_revision").and_then(|v| v.as_u64()).is_none()
        {
            return Ok(crate::capabilities::workspace::fail(
                &child_call.effect,
                id,
                "base_revision required",
            ));
        }
        Ok(self
            .draft
            .handle_scoped(&scope, id, args, sandbox, &child_call))
    }

    fn slice_flow(&self, group: &WorkGroupId) -> FlowLabel {
        self.slice(group).flow()
    }

    fn slice(&self, group: &WorkGroupId) -> GroupGraph {
        let nodes: Vec<GroupNode> = self
            .nodes
            .iter()
            .filter(|(g, _)| g == group)
            .map(|(_, n)| n.clone())
            .collect();
        let ids: Vec<&str> = nodes.iter().map(|n| n.id.as_str()).collect();
        let edges = self
            .edges
            .iter()
            .filter(|(g, e)| {
                g == group && ids.contains(&e.from.as_str()) && ids.contains(&e.to.as_str())
            })
            .map(|(_, e)| e.clone())
            .collect();
        GroupGraph { nodes, edges }
    }
}

fn slug(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect::<String>()
        .trim_matches('-')
        .to_string()
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::cell::Cell;
    use std::collections::BTreeMap;

    use crate::policies::Policy;
    use crate::sandbox::{SandboxError, SandboxPort};

    use crate::capabilities::workspace::WorkspaceCall;
    use crate::capabilities::Registry;

    fn board() -> WorkspaceBoard {
        board_scope(vec!["**".into()])
    }

    fn board_scope(globs: Vec<String>) -> WorkspaceBoard {
        let scope = TrustedScope::resolve(
            TenantId::from_raw(1),
            SubjectId::from_raw(1),
            SessionId::from_raw(1),
            globs,
            8192,
        );
        WorkspaceBoard::new(scope)
    }

    /// The draft's bytes, in the adapter that now holds them.
    ///
    /// Seeded under the board's session only. Members do not get a tree each
    /// — the draft is shared, which is the premise the compare-and-swap is
    /// built on.
    fn seeded() -> crate::sandbox::MemorySandbox {
        let sb = crate::sandbox::memory_sandbox();
        let board = SessionKey::new(
            TenantId::from_raw(1),
            SubjectId::from_raw(1),
            SessionId::from_raw(1),
        );
        sb.seed(board, "src/api/mod.rs", "fn api() {}\n");
        sb.seed(board, "src/ui/app.rs", "fn ui() {}\n");
        sb.seed(board, "secrets/keys.txt", "secret\n");
        sb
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

    fn model<'a>(reg: &'a Registry, pol: &'a Policy) -> WorkspaceCall<'a> {
        WorkspaceCall::model(
            reg,
            EffectId::new(
                SessionId::from_raw(1),
                EpochId::INITIAL,
                Seq::from_raw(1),
                EffectPath::root(0),
            ),
            pol,
        )
    }

    struct Spy {
        /// Session the last program ran under.
        last: Cell<u128>,
        /// Session the last write was bound to.
        wrote: Cell<u128>,
    }

    impl SandboxPort for Spy {
        fn run(
            &self,
            session: SessionKey,
            _program: &str,
            _env: &BTreeMap<String, String>,
        ) -> Result<String, SandboxError> {
            self.last.set(session.session.raw());
            Ok("GOLEM_TEST_OK\n".into())
        }

        // A spy on which session each half of the port was asked about.
        // Tests that need real bytes use `MemorySandbox`.
        fn read(&self, _at: &ScopeBinding) -> Result<String, SandboxError> {
            Err(SandboxError::NoWorkspace)
        }

        fn write(&self, at: &ScopeBinding, _contents: &str) -> Result<(), SandboxError> {
            self.wrote.set(at.scope.session().raw());
            Ok(())
        }

        fn list(&self, _scope: &TrustedScope, _glob: &str) -> Result<Vec<String>, SandboxError> {
            Err(SandboxError::NoWorkspace)
        }

        fn serve(
            &self,
            _session: SessionKey,
            _service: ServiceId,
            _env: &BTreeMap<String, String>,
        ) -> Result<ServiceStatus, SandboxError> {
            Err(SandboxError::NoWorkspace)
        }

        fn service_status(
            &self,
            _session: SessionKey,
            _service: ServiceId,
        ) -> Result<ServiceStatus, SandboxError> {
            Err(SandboxError::NoWorkspace)
        }

        fn stop(&self, _session: SessionKey, _service: ServiceId) -> Result<(), SandboxError> {
            Ok(())
        }

        fn snapshot(&self, _session: SessionKey) -> Result<TreeRef, SandboxError> {
            Err(SandboxError::NoWorkspace)
        }

        fn reconcile(&self, _session: SessionKey, _tree: &TreeRef) -> Result<(), SandboxError> {
            Err(SandboxError::NoWorkspace)
        }
    }

    #[test]
    fn parent_creates_groups_and_shares_graph_not_across() {
        let mut b = board();
        let api = b.create_group("api", vec!["src/api/**".into()]).unwrap();
        let ui = b.create_group("ui", vec!["src/ui/**".into()]).unwrap();
        let c_api = SessionId::from_raw(11);
        let c_ui = SessionId::from_raw(12);
        b.join(&api, c_api).unwrap();
        b.join(&ui, c_ui).unwrap();
        b.share_fact(
            &api,
            "handoff",
            "auth contract",
            "use bearer",
            FlowLabel::operational_trusted(),
        )
        .unwrap();
        b.share_fact(
            &api,
            "constraint",
            "no raw sql",
            "use query builder",
            FlowLabel::operational_trusted(),
        )
        .unwrap();
        b.share_edge(&api, "auth contract", "constrains", "no raw sql")
            .unwrap();
        b.share_fact(
            &ui,
            "handoff",
            "button copy",
            "Submit return",
            FlowLabel::operational_trusted(),
        )
        .unwrap();

        let api_ctx = b.context(&api, c_api).unwrap();
        assert_eq!(api_ctx.nodes.len(), 2);
        assert_eq!(api_ctx.edges.len(), 1);
        assert!(api_ctx.nodes.iter().any(|n| n.label == "auth contract"));
        assert!(!api_ctx.nodes.iter().any(|n| n.label.contains("button")));

        assert_eq!(b.context(&api, c_ui), Err(WorkGroupError::NotMember));
        let ui_ctx = b.context(&ui, c_ui).unwrap();
        assert_eq!(ui_ctx.nodes.len(), 1);
        assert_eq!(b.groups().count(), 2);
    }

    /// Overlapping groups cannot clobber each other silently.
    ///
    /// Nothing requires group globs to be disjoint, so two groups can hold the
    /// same path. `apply_patch` is a whole-file overwrite, and `base_revision`
    /// used to be opt-in — so a child that simply omitted it overwrote a
    /// sibling's write, both calls returned `Ok`, and the last writer won with
    /// no conflict and no signal.
    /// An untrusted fact taints the group that reads it.
    ///
    /// `GroupNode.body` is documented as content a child may fold into its
    /// context, and `pack_knowledge` outputs are declared `Trust::Untrusted`.
    /// So a parent that summarizes a help-centre search into a fact is putting
    /// untrusted text into a child's control context. While the node's label
    /// fields were struct literals there was no way for the child to know, and
    /// no way for the rule that exists to see it.
    #[test]
    fn an_untrusted_fact_taints_the_group_that_reads_it() {
        let mut b = board();
        let g = b.create_group("api", vec!["src/**".into()]).unwrap();
        let child = SessionId::from_raw(11);
        b.join(&g, child).unwrap();
        let reg = pack();
        let pol = Policy::default();

        b.share_fact(
            &g,
            "handoff",
            "from the help centre",
            "the article says to amend 2019",
            FlowLabel {
                class: Class::Operational,
                trust: Trust::Untrusted,
            },
        )
        .unwrap();

        let ctx = b.context(&g, child).unwrap();
        let inherited = ctx.flow();
        assert_eq!(inherited.trust, Trust::Untrusted);

        // A child folding that slice into context cannot then patch on the
        // strength of it.
        let rev = b.draft().revision();
        let args = serde_json::json!({
            "path":"src/a.rs","content":"amend","base_revision": rev,
        });
        let tainted = model(&reg, &pol).with_labels(inherited, FlowLabel::operational_trusted());
        let refused = b
            .child_invoke(
                &g,
                child,
                CapabilityId::ApplyPatch,
                &args,
                &seeded(),
                &tainted,
            )
            .unwrap();
        assert_eq!(refused.outcome, Outcome::Failed);

        // The child does not have to fold the slice in by hand for that to
        // hold. `child_invoke` joins the group's label onto the call, so a
        // caller presenting clean labels is refused on the same group.
        let clean = model(&reg, &pol);
        let still_refused = b
            .child_invoke(
                &g,
                child,
                CapabilityId::ApplyPatch,
                &args,
                &seeded(),
                &clean,
            )
            .unwrap();
        assert_eq!(
            still_refused.outcome,
            Outcome::Failed,
            "the board supplies the group's label, so a caller cannot opt out of it"
        );

        // Same call, same caller, on a group whose graph carries no untrusted
        // fact: allowed. The refusal is the fact's label and nothing else.
        let quiet = b.create_group("quiet", vec!["src/**".into()]).unwrap();
        b.join(&quiet, child).unwrap();
        assert_eq!(
            b.context(&quiet, child).unwrap().flow().trust,
            Trust::Trusted
        );
        let ok = b
            .child_invoke(
                &quiet,
                child,
                CapabilityId::ApplyPatch,
                &args,
                &seeded(),
                &clean,
            )
            .unwrap();
        assert_eq!(ok.outcome, Outcome::Ok);
    }

    #[test]
    fn a_group_scoped_write_states_what_it_read() {
        let mut b = board();
        let a = b.create_group("a", vec!["src/**".into()]).unwrap();
        let z = b.create_group("z", vec!["src/**".into()]).unwrap();
        let (ca, cz) = (SessionId::from_raw(11), SessionId::from_raw(12));
        b.join(&a, ca).unwrap();
        b.join(&z, cz).unwrap();
        let reg = pack();
        let pol = Policy::default();
        let call = model(&reg, &pol);

        // Omitting the precondition fails the call; `group_patch_requires_base_revision`
        // pins that shape. What this test adds is what happens once two groups
        // overlap on one path.
        let no_precondition = b
            .child_invoke(
                &a,
                ca,
                CapabilityId::ApplyPatch,
                &serde_json::json!({"path":"src/shared.rs","content":"from a"}),
                &seeded(),
                &call,
            )
            .unwrap();
        assert_eq!(no_precondition.outcome, Outcome::Failed);

        // Both children read the same revision. The first write wins; the
        // second is a conflict rather than a silent overwrite.
        let seen = b.draft().revision();
        let first = b
            .child_invoke(
                &a,
                ca,
                CapabilityId::ApplyPatch,
                &serde_json::json!({
                    "path":"src/shared.rs","content":"from a","base_revision": seen,
                }),
                &seeded(),
                &call,
            )
            .unwrap();
        assert_eq!(first.outcome, Outcome::Ok);
        let second = b
            .child_invoke(
                &z,
                cz,
                CapabilityId::ApplyPatch,
                &serde_json::json!({
                    "path":"src/shared.rs","content":"from z","base_revision": seen,
                }),
                &seeded(),
                &call,
            )
            .unwrap();
        assert_eq!(second.outcome, Outcome::Conflict);
    }

    #[test]
    fn child_edits_only_group_scope_and_cannot_promote() {
        let mut b = board();
        b.draft_mut().set_test_program("echo GOLEM_TEST_OK");
        let api = b.create_group("api", vec!["src/api/**".into()]).unwrap();
        let child = SessionId::from_raw(11);
        b.join(&api, child).unwrap();
        let reg = pack();
        let pol = Policy::default();
        let call = model(&reg, &pol);
        // A group-scoped write states the revision it read; see
        // `child_invoke`. Without it the call is refused before it reaches the
        // draft, which `a_group_scoped_write_states_what_it_read` pins.
        let rev = b.draft().revision();
        let ok = b
            .child_invoke(
                &api,
                child,
                CapabilityId::ApplyPatch,
                &serde_json::json!({
                    "path":"src/api/mod.rs",
                    "content":"fn api() { 1 }\n",
                    "base_revision": rev,
                }),
                &seeded(),
                &call,
            )
            .unwrap();
        assert_eq!(ok.outcome, Outcome::Ok);
        assert_eq!(ok.effect.session, child);
        let denied = b
            .child_invoke(
                &api,
                child,
                CapabilityId::ApplyPatch,
                &serde_json::json!({
                    "path":"src/ui/app.rs",
                    "content":"stolen",
                    "base_revision": b.draft().revision(),
                }),
                &seeded(),
                &call,
            )
            .unwrap();
        assert_eq!(denied.outcome, Outcome::Failed);
        let secret = b
            .child_invoke(
                &api,
                child,
                CapabilityId::ReadFiles,
                &serde_json::json!({"paths":["secrets/keys.txt"]}),
                &seeded(),
                &call,
            )
            .unwrap();
        // Refused by name, not answered with an empty map. The child still
        // cannot read it — that is the isolation claim and it is unchanged —
        // but an empty success is indistinguishable from an empty file, and a
        // caller that cannot tell asks again. Naming the path leaks nothing:
        // the scope check runs on globs before any filesystem access, so the
        // answer is identical whether the file is there or not.
        assert_eq!(secret.outcome, Outcome::Failed);
        assert!(
            secret
                .payload
                .as_text()
                .is_some_and(|t| t.contains("outside") && t.contains("secrets/keys.txt")),
            "the refusal says which path and why: {:?}",
            secret.payload.as_text()
        );
        let promo = b
            .child_invoke(
                &api,
                child,
                CapabilityId::PromoteBuild,
                &serde_json::json!({}),
                &seeded(),
                &call,
            )
            .unwrap();
        assert_eq!(promo.outcome, Outcome::Failed);
        let spy = Spy {
            last: Cell::new(0),
            wrote: Cell::new(0),
        };
        let tests = b
            .child_invoke(
                &api,
                child,
                CapabilityId::RunTests,
                &serde_json::json!({"suite":"unit"}),
                &spy,
                &call,
            )
            .unwrap();
        assert_eq!(tests.outcome, Outcome::Ok);
        // Both halves of the port answer about the session holding the draft.
        // The member's own session is on the effect, which is where
        // attribution belongs; it is not where the bytes are.
        assert_eq!(spy.last.get(), b.draft().scope().session().raw());
        assert_eq!(tests.effect.session, child);
    }

    #[test]
    fn rejects_empty_or_widening_group_globs() {
        let mut b = board();
        assert_eq!(b.create_group("open", vec![]), Err(WorkGroupError::Scope));
        assert_eq!(
            b.create_group("!!!", vec!["src/**".into()]),
            Err(WorkGroupError::BadName)
        );
        let mut tight = board_scope(vec!["src/api/**".into()]);
        assert_eq!(
            tight.create_group("ui", vec!["src/ui/**".into()]),
            Err(WorkGroupError::Scope)
        );
        assert_eq!(
            tight.create_group("wide", vec!["src/**".into()]),
            Err(WorkGroupError::Scope)
        );
        assert!(tight.create_group("api", vec!["src/api/**".into()]).is_ok());
    }

    #[test]
    fn rejects_bad_names_edges_and_unknown_group() {
        let mut b = board();
        assert_eq!(
            b.create_group("  ", vec!["src/**".into()]),
            Err(WorkGroupError::BadName)
        );
        let api = b.create_group("api", vec!["src/api/**".into()]).unwrap();
        assert_eq!(
            b.create_group("API", vec!["src/api/**".into()]),
            Err(WorkGroupError::BadName)
        );
        assert_eq!(
            b.share_edge(&api, "missing", "rel", "also"),
            Err(WorkGroupError::BadGraph)
        );
        let nope = WorkGroupId::parse("nope");
        assert_eq!(
            b.share_fact(&nope, "k", "l", "b", FlowLabel::operational_trusted()),
            Err(WorkGroupError::UnknownGroup)
        );
        let a = b
            .share_fact(
                &api,
                "handoff",
                "same label",
                "one",
                FlowLabel::operational_trusted(),
            )
            .unwrap();
        let untrusted = FlowLabel::new(Class::Operational, Trust::Untrusted);
        let dup = b
            .share_fact(&api, "handoff", "same label", "two", untrusted)
            .unwrap();
        assert_ne!(a.id, dup.id);
        assert_eq!(dup.id, "same-label-2");
        assert_eq!(a.flow, FlowLabel::operational_trusted());
        assert_eq!(dup.trust, Trust::Untrusted);
        assert_eq!(dup.classification, Class::Operational);
    }

    #[test]
    fn unscoped_board_cannot_mint_groups() {
        let mut open = board_scope(vec![]);
        assert_eq!(
            open.create_group("api", vec!["secrets/**".into()]),
            Err(WorkGroupError::Scope)
        );
    }

    #[test]
    fn group_patch_requires_base_revision() {
        let mut b = board();
        let api = b.create_group("api", vec!["src/api/**".into()]).unwrap();
        let child = SessionId::from_raw(11);
        b.join(&api, child).unwrap();
        let reg = pack();
        let pol = Policy::default();
        let call = model(&reg, &pol);
        let missing = b
            .child_invoke(
                &api,
                child,
                CapabilityId::ApplyPatch,
                &serde_json::json!({"path":"src/api/mod.rs","content":"fn api() { 1 }\n"}),
                &seeded(),
                &call,
            )
            .unwrap();
        assert_eq!(missing.outcome, Outcome::Failed);
        let stale = b
            .child_invoke(
                &api,
                child,
                CapabilityId::ApplyPatch,
                &serde_json::json!({"path":"src/api/mod.rs","content":"fn api() { 1 }\n","base_revision":99}),
                &seeded(),
                &call,
            )
            .unwrap();
        assert_eq!(stale.outcome, Outcome::Conflict);
    }

    /// Members edit one draft, and the parent sees what they wrote.
    ///
    /// The scope a member is handed carries *its own* session, because that
    /// is what attributes the effect and what `run_tests` executes under. The
    /// bytes are the board's. Those two readings of "session" only came apart
    /// once the tree moved behind `SandboxPort`, which keys storage by it —
    /// before that a shared `BTreeMap` made the question unaskable.
    ///
    /// If this ever fails, work groups have quietly become private copies and
    /// the mandatory `base_revision` is guarding a race that cannot happen.
    #[test]
    fn members_and_parent_share_one_draft() {
        let sb = seeded();
        let mut b = board();
        let api = b.create_group("api", vec!["src/api/**".into()]).unwrap();
        let child = SessionId::from_raw(11);
        b.join(&api, child).unwrap();
        let reg = pack();
        let pol = Policy::default();
        let call = model(&reg, &pol);

        let wrote = b
            .child_invoke(
                &api,
                child,
                CapabilityId::ApplyPatch,
                &serde_json::json!({
                    "path": "src/api/mod.rs",
                    "content": "fn api() { 1 }\n",
                    "base_revision": 0
                }),
                &sb,
                &call,
            )
            .unwrap();
        assert_eq!(wrote.outcome, Outcome::Ok);

        let parent = b.draft_mut().handle(
            CapabilityId::ReadFiles,
            &serde_json::json!({"paths": ["src/api/mod.rs"]}),
            &sb,
            &call,
        );
        let body = match &parent.payload {
            Payload::Inline { bytes, .. } => {
                serde_json::from_slice::<serde_json::Value>(bytes).unwrap_or_default()
            }
            _ => serde_json::json!(null),
        };
        assert_eq!(
            body["files"]["src/api/mod.rs"].as_str(),
            Some("fn api() { 1 }\n"),
            "the parent did not see a member's write"
        );
    }

    /// A member's suite runs where the draft is, not where the member is.
    ///
    /// Execution and storage were both keyed by the scope's session, so
    /// separating them for file operations quietly separated them for
    /// `run_tests` too. On an adapter whose sessions are real directories
    /// that means a member patches the board's tree and then runs its tests
    /// in an empty one — every suite passing or failing against nothing, with
    /// no error anywhere to say so.
    ///
    /// `MemorySandbox` cannot catch this because it refuses to execute, which
    /// is exactly why the Spy exists.
    #[test]
    fn a_members_suite_runs_where_the_draft_is() {
        let mut b = board();
        b.draft_mut().set_test_program("echo GOLEM_TEST_OK");
        let api = b.create_group("api", vec!["src/api/**".into()]).unwrap();
        let child = SessionId::from_raw(11);
        b.join(&api, child).unwrap();
        let reg = pack();
        let pol = Policy::default();
        let call = model(&reg, &pol);

        let spy = Spy {
            last: Cell::new(0),
            wrote: Cell::new(0),
        };
        let tests = b
            .child_invoke(
                &api,
                child,
                CapabilityId::RunTests,
                &serde_json::json!({"suite":"unit"}),
                &spy,
                &call,
            )
            .unwrap();
        assert_eq!(tests.outcome, Outcome::Ok);
        assert_eq!(
            spy.last.get(),
            b.draft().scope().session().raw(),
            "a member's suite ran in a session that does not hold the draft"
        );
    }
}
