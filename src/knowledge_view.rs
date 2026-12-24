//! Cross-session knowledge for a single principal. [`Knowledge::open`] uses
//! tenant and subject 1 for local demos. For multi-user systems, pass the
//! verified tenant and subject to the underlying [`KnowledgePort`] directly.
//! Harvested text retains its customer classification.

use std::sync::Arc;

use golem_core::knowledge::{
    Edge as KEdge, Entry, EntryId, KnowledgePort, MemoryKnowledge, Recalled, UnixMillis,
};
use golem_core::types::{Class, Dsn, Payload, SubjectId, TenantId};

/// The kinds an authored entry is published under, tenant-wide, for search.
pub const ORG_KINDS: &[&str] = &["doc", "help", "convention"];

/// Wall-clock milliseconds, for stamping what a principal authors.
pub fn now_millis() -> UnixMillis {
    UnixMillis::from_raw(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX)),
    )
}
use golem_knowledge_sqlite::SqliteKnowledge;
use serde::{Deserialize, Serialize};

/// A node as the Knowledge tab draws it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Node {
    /// Derived entry id, stable across runs.
    pub id: String,
    /// Coarse type — `topic`, `session`, `fact`.
    pub kind: String,
    /// Human-readable handle.
    pub label: String,
    /// Body text, or the digest when the entry is held by reference.
    pub body: String,
    /// Whether a principal authored this, or a conversation produced it.
    pub authored: bool,
}

/// A relation as the Knowledge tab draws it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Edge {
    /// Source node id.
    pub from: String,
    /// Relation name.
    pub rel: String,
    /// Target node id.
    pub to: String,
}

/// What the Knowledge tab renders: a recalled set, projected.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Graph {
    /// Owning tenant.
    pub tenant: u128,
    /// Owning subject.
    pub subject: u128,
    /// Recalled entries.
    pub nodes: Vec<Node>,
    /// Recalled relations.
    pub edges: Vec<Edge>,
}

/// A handle on one principal's knowledge.
#[derive(Clone)]
pub struct Knowledge {
    store: Arc<dyn KnowledgePort + Send + Sync>,
    tenant: TenantId,
    subject: SubjectId,
}

impl Knowledge {
    /// Open knowledge for one principal.
    ///
    /// The caller supplies both parts of the identity.
    pub fn memory(tenant: u128, subject: u128) -> Self {
        Self {
            store: Arc::new(MemoryKnowledge::default()),
            tenant: TenantId::from_raw(tenant),
            subject: SubjectId::from_raw(subject),
        }
    }

    /// Open knowledge for a local demo as tenant 1, subject 1.
    ///
    /// Durable against the journal's own database — a SQLite file or a
    /// Postgres server — because the tables are namespaced, so one database
    /// is one thing to back up and one thing to delete. A demo or in-memory
    /// run gets the memory store.
    ///
    /// # Errors
    ///
    /// If the database cannot be opened or its tables created.
    pub fn open(database: &str, demo: bool) -> anyhow::Result<Self> {
        let dsn = Dsn::parse(database);
        if demo || dsn.is_ephemeral() {
            return Ok(Self::memory(1, 1));
        }
        let store: Arc<dyn KnowledgePort + Send + Sync> = match dsn {
            Dsn::Remote(url) => Arc::new(golem_knowledge_postgres::open(&url)?),
            _ => Arc::new(SqliteKnowledge::open(database)?),
        };
        Ok(Self {
            store,
            tenant: TenantId::from_raw(1),
            subject: SubjectId::from_raw(1),
        })
    }

    fn recalled(&self) -> Recalled {
        self.store
            .recall(self.tenant, self.subject)
            .unwrap_or_default()
    }

    /// The store, for a session to harvest into and search.
    pub fn store(&self) -> Arc<dyn KnowledgePort + Send + Sync> {
        Arc::clone(&self.store)
    }

    /// What a new session for `tenant` and `subject` is given: bounded,
    /// with retention applied.
    ///
    /// A store that cannot answer gives the session nothing rather than
    /// refusing it — this is a local view, and a session with no memory is
    /// still a session.
    pub fn recall_for(&self, tenant: TenantId, subject: SubjectId) -> Recalled {
        golem_core::runtime::recall(
            self.store.as_ref(),
            tenant,
            subject,
            &golem_core::governance::Config::default(),
            now_millis(),
            &golem_core::knowledge::recall::RecallLimits::default(),
        )
        .unwrap_or_default()
    }

    /// Project the recalled set into the shape the UI draws.
    pub fn snapshot(&self) -> Graph {
        let r = self.recalled();
        Graph {
            tenant: self.tenant.raw(),
            subject: self.subject.raw(),
            nodes: r
                .entries
                .iter()
                .map(|e| Node {
                    id: e.id().to_string(),
                    kind: e.kind.clone(),
                    label: e.label.clone(),
                    body: body_text(e),
                    authored: e.class() == Class::Operational,
                })
                .collect(),
            edges: r
                .edges
                .iter()
                .map(|e| Edge {
                    from: e.from.to_string(),
                    rel: e.rel.clone(),
                    to: e.to.to_string(),
                })
                .collect(),
        }
    }

    /// Add an entry.
    ///
    /// `authored` marks a principal typing into the Knowledge tab, which makes
    /// the entry configuration rather than content. Everything else is content
    /// and gets wrapped on its way into the prompt.
    ///
    /// # Errors
    ///
    /// If the label is empty, or the store refuses the write.
    pub fn add_node(
        &self,
        kind: &str,
        label: &str,
        body: &str,
        authored: bool,
    ) -> anyhow::Result<Node> {
        let label = label.trim();
        anyhow::ensure!(!label.is_empty(), "empty knowledge label");
        let class = if authored {
            Class::Operational
        } else {
            Class::CustomerContent
        };
        let entry = Entry::new(kind.trim(), label, Payload::inline_text(body.trim(), class))
            .at(now_millis());
        let node = Node {
            id: entry.id().to_string(),
            kind: entry.kind.clone(),
            label: entry.label.clone(),
            body: body.trim().to_string(),
            authored,
        };
        if authored && ORG_KINDS.contains(&entry.kind.as_str()) {
            self.store.put_org(self.tenant, vec![entry])?;
        } else {
            self.store
                .harvest_personal(self.tenant, self.subject, vec![entry])?;
        }
        Ok(node)
    }

    /// Relate two entries, naming them by id or by label.
    ///
    /// # Errors
    ///
    /// If any part is blank, or an endpoint does not resolve to an entry this
    /// subject can see — the port refuses dangling edges.
    pub fn add_edge(&self, from: &str, rel: &str, to: &str) -> anyhow::Result<Edge> {
        let (from, rel, to) = (from.trim(), rel.trim(), to.trim());
        anyhow::ensure!(
            !from.is_empty() && !to.is_empty() && !rel.is_empty(),
            "incomplete edge"
        );
        let r = self.recalled();
        let from_id = resolve_id(&r, from);
        let to_id = resolve_id(&r, to);
        self.store.relate_personal(
            self.tenant,
            self.subject,
            vec![KEdge::new(from_id.clone(), rel, to_id.clone())],
        )?;
        Ok(Edge {
            from: from_id.to_string(),
            rel: rel.to_string(),
            to: to_id.to_string(),
        })
    }

    /// Remove an entry and the edges that touched it.
    ///
    /// # Errors
    ///
    /// None today; kept fallible for adapters that can fail.
    pub fn remove_node(&self, id: &str) -> anyhow::Result<()> {
        let target = self
            .recalled()
            .entries
            .iter()
            .map(Entry::id)
            .find(|e| e.as_str() == id);
        // Both scopes: the tab draws one graph, and an id names one entry
        // whichever store it landed in.
        if let Some(target) = target {
            self.store.forget_entry(self.tenant, self.subject, &target);
            self.store.forget_org(self.tenant, &target);
        }
        Ok(())
    }

    /// What the next session for this principal is given, as classified
    /// prompt lines — the same lines the session renders, so the Prompt tab
    /// shows what the model will read rather than a second rendering.
    pub fn prompt_lines(&self) -> Vec<(Class, String)> {
        golem_core::knowledge::recall::lines(&self.recall_for(self.tenant, self.subject))
    }
}

fn body_text(e: &Entry) -> String {
    match &e.body {
        Payload::Inline { bytes, .. } => String::from_utf8_lossy(bytes).into_owned(),
        Payload::Ref(r) => format!("ref:{}", r.digest.hex()),
        Payload::Tombstone { .. } => "(shredded)".to_string(),
    }
}

fn resolve_id(r: &Recalled, key: &str) -> EntryId {
    r.entries
        .iter()
        .find(|e| e.id().as_str() == key || e.label == key)
        .map_or_else(|| EntryId::of("topic", key), |e| e.id())
}

/// A node placed for drawing.
#[derive(Clone, Debug, PartialEq)]
pub struct Placed {
    /// Node id.
    pub id: String,
    /// Node label.
    pub label: String,
    /// Node kind.
    pub kind: String,
    /// Horizontal position.
    pub x: f32,
    /// Vertical position.
    pub y: f32,
}

/// Place nodes on a circle for the Knowledge tab.
pub fn layout(g: &Graph, width: f32, height: f32) -> Vec<Placed> {
    let n = g.nodes.len();
    if n == 0 {
        return Vec::new();
    }
    let cx = width / 2.0;
    let cy = height / 2.0;
    if n == 1 {
        return vec![Placed {
            id: g.nodes[0].id.clone(),
            label: g.nodes[0].label.clone(),
            kind: g.nodes[0].kind.clone(),
            x: cx,
            y: cy,
        }];
    }
    let radius = width.min(height) * 0.34;
    g.nodes
        .iter()
        .enumerate()
        .map(|(i, node)| {
            let angle = (i as f32 / n as f32) * std::f32::consts::TAU - std::f32::consts::FRAC_PI_2;
            Placed {
                id: node.id.clone(),
                label: node.label.clone(),
                kind: node.kind.clone(),
                x: cx + radius * angle.cos(),
                y: cy + radius * angle.sin(),
            }
        })
        .collect()
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn text(l: &[(Class, String)]) -> String {
        l.iter()
            .map(|(_, t)| t.clone())
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn user_can_author_graph_and_prompt() {
        let k = Knowledge::memory(1, 1);
        let fact = k
            .add_node("fact", "rotate creds", "see runbooks/rotate.md", true)
            .unwrap();
        let topic = k
            .add_node("topic", "credentials", "auth secrets", true)
            .unwrap();
        k.add_edge(&fact.id, "about", &topic.id).unwrap();
        let lines = k.prompt_lines();
        assert!(text(&lines).contains("rotate creds"));
        assert!(text(&lines).contains(" about "));
        // A principal authored both of these, so they reach the model unwrapped.
        assert!(lines.iter().all(|(c, _)| *c == Class::Operational));
        k.remove_node(&fact.id).unwrap();
        assert_eq!(k.snapshot().nodes.len(), 1);
        assert!(k.snapshot().edges.is_empty());
        let placed = layout(&k.snapshot(), 200.0, 180.0);
        assert_eq!(placed.len(), 1);
        assert!((placed[0].x - 100.0).abs() < 0.1);
    }

    /// Anything a principal did not author is content, so it must never
    /// reach the model as operational text — and neither may an edge whose
    /// text carries its label.
    #[test]
    fn content_and_its_edges_are_never_operational() {
        let k = Knowledge::memory(1, 1);
        let a = k
            .add_node("topic", "how do I rotate a credential?", "asked", false)
            .unwrap();
        let b = k
            .add_node("topic", "what about MFA?", "asked", false)
            .unwrap();
        k.add_edge(&a.id, "then", &b.id).unwrap();
        let lines = k.prompt_lines();
        assert_eq!(lines.len(), 3);
        assert!(
            lines.iter().all(|(c, _)| *c != Class::Operational),
            "{lines:?}"
        );
    }

    /// An authored doc is published to the org store, where search reads,
    /// and removing it from the tab removes it from there.
    #[test]
    fn an_authored_doc_is_searchable_and_removable() {
        let k = Knowledge::memory(1, 1);
        let doc = k
            .add_node("doc", "Rotating keys", "open settings, then keys", true)
            .unwrap();
        let hits = k
            .store()
            .search(TenantId::from_raw(1), &["doc"], "rotating", 5)
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert!(!hits[0].written_at.is_unknown(), "stamped when authored");
        assert_eq!(k.snapshot().nodes.len(), 1, "and still drawn");
        k.remove_node(&doc.id).unwrap();
        assert!(k
            .store()
            .search(TenantId::from_raw(1), &["doc"], "rotating", 5)
            .unwrap()
            .is_empty());
        // Unauthored, it is personal content and never published.
        k.add_node("doc", "hers", "private", false).unwrap();
        assert!(k
            .store()
            .search(TenantId::from_raw(1), &["doc"], "hers", 5)
            .unwrap()
            .is_empty());
    }

    /// Ids are derived from content, not minted from a clock, so the same
    /// graph renders the same bytes on every run. `Resolve()` hashes a
    /// recalled set into the epoch, and a clock-derived id would make a
    /// replayed session resolve differently from the original.
    #[test]
    fn ids_are_stable_across_instances() {
        let a = Knowledge::memory(1, 1);
        let b = Knowledge::memory(1, 1);
        let one = a.add_node("topic", "same label", "body", true).unwrap();
        let two = b.add_node("topic", "same label", "body", true).unwrap();
        assert_eq!(one.id, two.id);
    }

    /// Knowledge is durable against the database file, so a restart
    /// recalls what earlier sessions harvested. That is the whole point of
    /// cross-session knowledge; an in-memory store makes it a search box.
    #[test]
    fn knowledge_survives_a_restart() {
        let dir = std::env::temp_dir().join(format!("golem-knowledge-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("knowledge.db");
        let url = format!("sqlite:{}", path.display());
        Knowledge::open(&url, false)
            .unwrap()
            .add_node("topic", "how do I rotate a credential?", "asked", false)
            .unwrap();
        let reopened = Knowledge::open(&url, false).unwrap();
        assert!(reopened
            .snapshot()
            .nodes
            .iter()
            .any(|n| n.label.contains("rotate")));
        // And it comes back classified, or derive would stop wrapping it.
        assert!(reopened
            .prompt_lines()
            .iter()
            .filter(|(_, t)| t.contains("rotate"))
            .all(|(c, _)| *c != Class::Operational));
        std::fs::remove_file(&path).ok();
    }

    /// A demo run stays in memory: no file, no residue on disk.
    #[test]
    fn a_demo_run_persists_nothing() {
        let k = Knowledge::open("sqlite::memory:", false).unwrap();
        k.add_node("fact", "ephemeral", "body", true).unwrap();
        assert_eq!(k.snapshot().nodes.len(), 1);
        assert!(Knowledge::open("memory:", false).is_ok());
        assert!(Knowledge::open("anything", true).is_ok());
    }

    /// Each instance stands in for one principal, and the store keys on that
    /// principal rather than pooling every subject into one graph.
    #[test]
    fn knowledge_is_keyed_to_its_principal() {
        let alice = Knowledge::memory(1, 1);
        let bob = Knowledge::memory(1, 2);
        alice.add_node("topic", "hers", "body", true).unwrap();
        assert_eq!(alice.snapshot().nodes.len(), 1);
        assert!(bob.snapshot().nodes.is_empty());
    }
}
