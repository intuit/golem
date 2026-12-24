//! Authoring: where operator-editable prompt layers are kept between edits.
//!
//! The same layers can be edited in a developer interface and rendered for
//! a model call by [`crate::derive`].
//!
//! A [`PromptBook`] owns a schema of [`Layer`]s, the current text for each,
//! and a [`crate::context::ContextStore`] to survive a restart. It produces a
//! [`crate::derive::SystemContext`], which is the only thing downstream needs.
//!
//! The store is a port rather than a filename because a file is one source
//! among several. A hosted deployment has a table or a service instead, and
//! the version of this that took a DSN answered that case by keeping edits in
//! memory and losing them on restart, without saying so.
//!
//! # Editing a book
//!
//! ```
//! use golem_core::prompt::{Layer, PromptBook};
//!
//! let book = PromptBook::memory(vec![
//!     Layer::new("role", "Role", "You are a tax advisor."),
//!     Layer::new("voice", "Voice", "Be concrete."),
//! ]);
//!
//! book.set_layer("voice", "Be terse.").unwrap();
//! assert_eq!(book.layer("voice"), "Be terse.");
//! assert!(book.context().prefix().contains("## Voice\nBe terse."));
//!
//! // Blanking restores the default rather than dropping the section.
//! book.set_layer("voice", "   ").unwrap();
//! assert_eq!(book.layer("voice"), "Be concrete.");
//! assert!(book.set_layer("nope", "x").is_err());
//! ```
//!
//! # What this does not do
//!
//! Layers here are **live**: an edit applies to the next call that reads the
//! book, and one book is shared by every session holding it. That is the
//! opposite of the resolve-once-and-pin rule, which is what makes concurrent sessions
//! safe from each other. Nothing here produces a `Bundle`, takes a hash, or
//! advances an epoch, so a journal cannot say which prompt text produced a
//! turn. Wiring this to the spec plane is the open work; keeping the store in
//! one place is the prerequisite.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::context::{ContextError, ContextId, ContextPort, ContextStore};
use crate::derive::SystemContext;
use crate::spec::Bundle;
use crate::types::{AgentId, BundleHash, Class, Trust};

/// Compute lowercase hex SHA-256 of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

/// Operational per-fragment telemetry (zero customer text).
///
/// Safe to export to trace sinks even when content logging is disabled.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FragmentStat {
    /// Stable fragment identifier (e.g. `"role"`, `"voice/0"`, `"tool_catalogue"`).
    pub id: String,
    /// Relative source path or origin (e.g. `"voice/guardrails.md"`).
    pub source: String,
    /// Byte length of the rendered fragment body.
    pub bytes: usize,
    /// Lowercase hex SHA-256 digest of the fragment body bytes.
    pub sha256: String,
}

/// One human-authored fragment compiled into the per-epoch frozen prefix.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PromptFragment {
    /// Stable id (e.g. `"role"`, `"voice/guardrails"`, `"tool_catalogue"`).
    pub id: String,
    /// Optional heading rendered above `body` (e.g. `"# Voice"`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub heading: Option<String>,
    /// Relative source path or origin (e.g. `"voice/guardrails.md"`).
    pub source: String,
    /// Lowercase hex SHA-256 digest of `body` bytes.
    pub sha256: String,
    /// Rendered fragment body (zero runtime `{tokens}` allowed).
    pub body: String,
}

impl PromptFragment {
    /// Build a fragment, computing its SHA-256 digest from `body`.
    pub fn new(
        id: impl Into<String>,
        heading: Option<String>,
        source: impl Into<String>,
        body: impl Into<String>,
    ) -> Self {
        let body = body.into();
        let sha256 = sha256_hex(body.as_bytes());
        Self {
            id: id.into(),
            heading,
            source: source.into(),
            sha256,
            body,
        }
    }

    /// Operational telemetry summary for this fragment.
    pub fn stat(&self) -> FragmentStat {
        FragmentStat {
            id: self.id.clone(),
            source: self.source.clone(),
            bytes: self.body.len(),
            sha256: self.sha256.clone(),
        }
    }
}

/// Immutable per-epoch system prefix replacing opaque bare prompt strings.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrozenPrompt {
    /// Ordered fragments comprising the agent system prompt.
    pub fragments: Vec<PromptFragment>,
}

impl FrozenPrompt {
    /// Wrap a legacy plain-text prompt into a single-fragment [`FrozenPrompt`].
    pub fn from_text(text: &str) -> Self {
        if text.trim().is_empty() {
            return Self::default();
        }
        Self {
            fragments: vec![PromptFragment::new("inline", None, "inline", text)],
        }
    }

    /// Assemble `# Role` / `# Voice` / `# Behaviors` / `# Task`
    /// sections for a system prompt.
    ///
    /// Empty optional sections (`role`, `voice`, `behaviors`) are omitted with
    /// their headings. Each fragment body has trailing `\n` stripped before
    /// joining with `\n\n`.
    pub fn from_sections(
        role: Option<(&str, &str)>,
        voice: &[(&str, &str)],
        behaviors: &[(&str, &str)],
        task: &[(&str, &str)],
    ) -> Self {
        let mut fragments = Vec::new();
        if let Some((source, body)) = role {
            let trimmed = body.trim_end_matches('\n');
            if !trimmed.trim().is_empty() {
                fragments.push(PromptFragment::new(
                    "role",
                    Some("# Role".to_string()),
                    source,
                    trimmed,
                ));
            }
        }
        for (prefix, heading, items) in [
            ("voice", "# Voice", voice),
            ("behaviors", "# Behaviors", behaviors),
            ("task", "# Task", task),
        ] {
            for (idx, (source, body)) in items.iter().enumerate() {
                let trimmed = body.trim_end_matches('\n');
                if trimmed.trim().is_empty() {
                    continue;
                }
                fragments.push(PromptFragment::new(
                    format!("{prefix}/{idx}"),
                    Some(heading.to_string()),
                    *source,
                    trimmed,
                ));
            }
        }
        Self { fragments }
    }

    /// Append a fragment and return the updated prompt.
    pub fn with_fragment(mut self, fragment: PromptFragment) -> Self {
        self.fragments.push(fragment);
        self
    }

    /// Whether there are no non-empty fragments.
    pub fn is_empty(&self) -> bool {
        self.fragments.iter().all(|f| f.body.trim().is_empty())
    }

    /// Render fragments into the exact system-turn text handed to the model.
    ///
    /// Consecutive fragments sharing a heading emit that heading once, followed
    /// by a blank line and the fragment bodies joined by `\n\n`. When any
    /// fragment carries a heading, trailing whitespace is trimmed and a single
    /// trailing newline is appended.
    pub fn render(&self) -> String {
        let mut out = String::new();
        let mut prev_heading: Option<&str> = None;
        let mut any_heading = false;
        for frag in &self.fragments {
            if frag.body.trim().is_empty() {
                continue;
            }
            if !out.is_empty() {
                out.push_str("\n\n");
            }
            if let Some(heading) = frag.heading.as_deref() {
                any_heading = true;
                if prev_heading != Some(heading) {
                    out.push_str(heading);
                    out.push_str("\n\n");
                    prev_heading = Some(heading);
                }
            } else {
                prev_heading = None;
            }
            out.push_str(&frag.body);
        }
        if any_heading && !out.is_empty() {
            let trimmed = out.trim_end();
            let mut normalized = String::with_capacity(trimmed.len() + 1);
            normalized.push_str(trimmed);
            normalized.push('\n');
            normalized
        } else {
            out
        }
    }

    /// SHA-256 hex digest of the rendered prompt bytes.
    pub fn hash(&self) -> String {
        sha256_hex(self.render().as_bytes())
    }

    /// Rendered prompt byte length.
    pub fn byte_len(&self) -> usize {
        self.render().len()
    }

    /// Operational per-fragment stats for telemetry and lockfiles.
    pub fn stats(&self) -> Vec<FragmentStat> {
        self.fragments.iter().map(PromptFragment::stat).collect()
    }

    /// Build a [`PromptManifest`] pairing this prompt with `bundle_hash`.
    pub fn manifest(&self, bundle_hash: BundleHash) -> PromptManifest {
        let rendered = self.render();
        PromptManifest {
            bundle_hash: bundle_hash.hex(),
            prompt_hash: sha256_hex(rendered.as_bytes()),
            total_bytes: rendered.len(),
            fragments: self.stats(),
        }
    }

    /// Serialize canonically to JSON for storage in `Bundle::prompt_bytes` or a
    /// resolution store.
    pub fn to_canonical_json(&self) -> String {
        serde_json::to_string(self).unwrap_or_default()
    }

    /// Recover a [`FrozenPrompt`] from stored text: decodes canonical JSON if
    /// present, otherwise wraps legacy plain text via [`Self::from_text`].
    pub fn from_stored(raw: &str) -> Self {
        if raw.trim_start().starts_with('{') {
            if let Ok(parsed) = serde_json::from_str::<Self>(raw) {
                return parsed;
            }
        }
        Self::from_text(raw)
    }
}

/// A dynamic, trust-tagged context attachment projected outside system turn 0.
///
/// Replaces ad-hoc mutations of system turn 0 (such as live catalog digests or
/// repository `AGENTS.md` files) with explicit trust classification so
/// [`crate::derive::project_turns`] enforces untrusted fencing consistently.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContextAttachment {
    /// Stable attachment identifier (e.g. `"catalog_digest"`, `"agents_md:root"`).
    pub id: String,
    /// Origin path or component (e.g. `"AGENTS.md"`, `"tools/catalog"`).
    pub source: String,
    /// Data classification controlling wrapping and trace export.
    pub class: Class,
    /// Trust level of the attachment source.
    pub trust: Trust,
    /// Attachment text body.
    pub body: String,
}

/// Metadata manifest summarizing a compiled [`FrozenPrompt`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PromptManifest {
    /// Hex-encoded [`BundleHash`] of the owning bundle.
    pub bundle_hash: String,
    /// Hex-encoded SHA-256 of the rendered system prompt.
    pub prompt_hash: String,
    /// Rendered system prompt size in bytes.
    pub total_bytes: usize,
    /// Ordered operational per-fragment statistics.
    pub fragments: Vec<FragmentStat>,
}

/// Content-addressed prompt resolution pinning over any [`ContextStore`].
///
/// Hosts and replay tools can pin and recall exact prompt bytes or
/// canonical [`FrozenPrompt`] JSON without touching disk directly.
pub mod resolution {
    use super::*;

    /// Build a [`Bundle`] holding raw `prompt` bytes for `agent`.
    pub fn bundle_text(agent: AgentId, prompt: &str) -> Bundle {
        Bundle {
            agent,
            spec_bytes: Vec::new(),
            prompt_bytes: prompt.as_bytes().to_vec(),
        }
    }

    /// Build a [`Bundle`] holding canonical JSON of `prompt` for `agent`.
    pub fn bundle_frozen(agent: AgentId, prompt: &FrozenPrompt) -> Bundle {
        let json = prompt.to_canonical_json();
        Bundle {
            agent,
            spec_bytes: Vec::new(),
            prompt_bytes: json.into_bytes(),
        }
    }

    /// Store raw `prompt` under its [`BundleHash`] and return that hash.
    ///
    /// # Errors
    ///
    /// Returns [`ContextError`] if `store` refuses the write.
    pub fn record_text<S: ContextStore>(
        store: &S,
        agent: AgentId,
        prompt: &str,
    ) -> Result<BundleHash, ContextError> {
        let hash = bundle_text(agent, prompt).hash();
        store.put(&ContextId::new(hash.hex()), prompt)?;
        Ok(hash)
    }

    /// Store `prompt` as canonical JSON under its [`BundleHash`] and return
    /// that hash.
    ///
    /// # Errors
    ///
    /// Returns [`ContextError`] if `store` refuses the write.
    pub fn record_frozen<S: ContextStore>(
        store: &S,
        agent: AgentId,
        prompt: &FrozenPrompt,
    ) -> Result<BundleHash, ContextError> {
        let json = prompt.to_canonical_json();
        let hash = bundle_frozen(agent, prompt).hash();
        store.put(&ContextId::new(hash.hex()), &json)?;
        Ok(hash)
    }

    /// Recall stored prompt text for `hash`, or `None` when absent.
    pub fn recall<P: ContextPort>(store: &P, hash: BundleHash) -> Option<String> {
        store.get(&ContextId::new(hash.hex())).ok()
    }

    /// Recall a [`FrozenPrompt`] for `hash` (decoding JSON or wrapping legacy
    /// plain text), or `None` when absent.
    pub fn recall_frozen<P: ContextPort>(store: &P, hash: BundleHash) -> Option<FrozenPrompt> {
        recall(store, hash).map(|raw| FrozenPrompt::from_stored(&raw))
    }
}

/// What can go wrong editing a book.
#[derive(Debug, thiserror::Error)]
pub enum PromptError {
    /// No layer with this id is in the schema.
    #[error("unknown prompt layer {0}")]
    UnknownLayer(String),
    /// The store refused the write.
    #[error("prompt store: {0}")]
    Backend(String),
}

/// One operator-editable fragment: its id, the heading it renders under, and
/// the text used when the operator has supplied none.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layer {
    /// Stable key, used in the UI and as the item id in the store.
    pub id: String,
    /// Heading this fragment renders under in the assembled prompt.
    pub heading: String,
    /// Text used when unset, or when the operator blanks the field.
    pub default: String,
}

impl Layer {
    /// Define a layer.
    pub fn new(id: &str, heading: &str, default: &str) -> Self {
        Self {
            id: id.to_string(),
            heading: heading.to_string(),
            default: default.to_string(),
        }
    }
}

/// A schema of layers plus the current text for each, shared by handle.
///
/// Cloning shares one store, so a UI can hold a copy per view and still see
/// one set of edits.
#[derive(Clone)]
pub struct PromptBook {
    schema: Arc<Vec<Layer>>,
    values: Arc<Mutex<BTreeMap<String, String>>>,
    /// Where layers are kept between edits, or `None` when nothing persists.
    store: Option<Arc<dyn ContextStore + Send + Sync>>,
}

impl PromptBook {
    /// A book that persists nothing.
    pub fn memory(schema: Vec<Layer>) -> Self {
        Self {
            values: Arc::new(Mutex::new(defaults(&schema))),
            schema: Arc::new(schema),
            store: None,
        }
    }

    /// A book whose layers are kept in `store`, one item per layer id.
    ///
    /// Each layer is read at construction; a layer the store has nothing for
    /// keeps its default, and so does one whose stored text is blank. An item
    /// the schema does not name is ignored — the schema decides what a book
    /// has.
    ///
    /// This is where the sidecar file used to be. It moved out because a file
    /// is one source among several: a deployment with no directory beside a
    /// database silently kept its authored prompts in memory and lost them on
    /// restart, and a port cannot fail that way without saying so.
    pub fn backed(schema: Vec<Layer>, store: Arc<dyn ContextStore + Send + Sync>) -> Self {
        let mut values = defaults(&schema);
        for layer in &schema {
            if let Ok(text) = store.get(&ContextId::new(&layer.id)) {
                if !text.trim().is_empty() {
                    values.insert(layer.id.clone(), text.trim().to_string());
                }
            }
        }
        Self {
            schema: Arc::new(schema),
            values: Arc::new(Mutex::new(values)),
            store: Some(store),
        }
    }

    /// The layers this book accepts, in render order.
    pub fn schema(&self) -> &[Layer] {
        &self.schema
    }

    /// Current text for a layer, or its default if the id is unknown.
    pub fn layer(&self, id: &str) -> String {
        self.lock()
            .get(id)
            .cloned()
            .unwrap_or_else(|| self.default_for(id).to_string())
    }

    /// Replace a layer's text and persist, returning what was stored.
    ///
    /// Blank text restores the layer's default: a section the operator cleared
    /// should fall back, not vanish, so the assembled prompt keeps its shape.
    ///
    /// # Errors
    ///
    /// [`PromptError::UnknownLayer`] if `id` is not in the schema, or
    /// [`PromptError::Backend`] if the store refuses the write.
    pub fn set_layer(&self, id: &str, text: &str) -> Result<String, PromptError> {
        if !self.schema.iter().any(|l| l.id == id) {
            return Err(PromptError::UnknownLayer(id.to_string()));
        }
        let trimmed = text.trim();
        let next = if trimmed.is_empty() {
            self.default_for(id).to_string()
        } else {
            trimmed.to_string()
        };
        self.lock().insert(id.to_string(), next.clone());
        self.persist(id, &next)?;
        Ok(next)
    }

    /// Restore one layer to its default.
    ///
    /// # Errors
    ///
    /// As [`PromptBook::set_layer`].
    pub fn reset_layer(&self, id: &str) -> Result<String, PromptError> {
        self.set_layer(id, "")
    }

    /// Restore every layer to its default.
    ///
    /// # Errors
    ///
    /// [`PromptError::Backend`] if the store refuses a write.
    pub fn reset_all(&self) -> Result<(), PromptError> {
        let restored = defaults(&self.schema);
        *self.lock() = restored.clone();
        for (id, text) in &restored {
            self.persist(id, text)?;
        }
        Ok(())
    }

    /// The layers as `derive` wants them, in schema order.
    ///
    /// Every layer is a *soul* fragment. Morals and hands are left unset
    /// because neither is operator prose: morals is the enforcement surface
    /// the reducer owns, and hands is a capability allowlist the caller must
    /// supply from a registry rather than from a text box.
    pub fn context(&self) -> SystemContext {
        let values = self.lock();
        let mut ctx = SystemContext::new();
        for layer in self.schema.iter() {
            if let Some(body) = values.get(&layer.id) {
                ctx = ctx.with_soul(&layer.heading, body);
            }
        }
        if ctx.is_empty() {
            // Unreachable through this API, since blanking restores a default.
            // Held anyway: an empty context renders an empty prefix, and a
            // model call with no system text at all is worse than a stale one.
            if let Some(first) = self.schema.first() {
                return SystemContext::new().with_soul(&first.heading, &first.default);
            }
        }
        ctx
    }

    /// Compile the current authored layers into an immutable [`FrozenPrompt`].
    ///
    /// Preserves the authored layer fragments individually (with SHA-256 and
    /// headings) so downstream narrowing (e.g. per-epoch tool catalogues) can
    /// compose cleanly without mutating the authored layers.
    pub fn compile(&self) -> FrozenPrompt {
        let values = self.lock();
        let mut fragments = Vec::new();
        for layer in self.schema.iter() {
            let Some(body) = values.get(&layer.id) else {
                continue;
            };
            let trimmed = body.trim();
            if trimmed.is_empty() {
                continue;
            }
            let heading = layer.heading.trim();
            fragments.push(PromptFragment::new(
                &layer.id,
                (!heading.is_empty()).then(|| format!("## {heading}")),
                format!("layer/{}", layer.id),
                trimmed,
            ));
        }
        if fragments.is_empty() {
            if let Some(first) = self.schema.first() {
                let heading = first.heading.trim();
                fragments.push(PromptFragment::new(
                    &first.id,
                    (!heading.is_empty()).then(|| format!("## {heading}")),
                    format!("layer/{}", first.id),
                    first.default.trim(),
                ));
            }
        }
        FrozenPrompt { fragments }
    }

    fn default_for(&self, id: &str) -> &str {
        self.schema
            .iter()
            .find(|l| l.id == id)
            .map(|l| l.default.as_str())
            .unwrap_or_default()
    }

    fn persist(&self, id: &str, text: &str) -> Result<(), PromptError> {
        let Some(store) = &self.store else {
            return Ok(());
        };
        store
            .put(&ContextId::new(id), text)
            .map_err(|e| PromptError::Backend(e.to_string()))
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, BTreeMap<String, String>> {
        self.values.lock().unwrap_or_else(|e| e.into_inner())
    }
}

fn defaults(schema: &[Layer]) -> BTreeMap<String, String> {
    schema
        .iter()
        .map(|l| (l.id.clone(), l.default.clone()))
        .collect()
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::context::{memory_context, ContextError, ContextMeta, ContextPort};

    fn schema() -> Vec<Layer> {
        vec![
            Layer::new("role", "Role", "You answer questions."),
            Layer::new("voice", "Voice", "Be concrete."),
            Layer::new("task", "Task", "Answer briefly."),
        ]
    }

    /// Layers are soul fragments, so they render as sub-sections of one
    /// `# Soul` rather than as headings `derive` knows nothing about.
    #[test]
    fn layers_render_as_soul_fragments_in_schema_order() {
        let prefix = PromptBook::memory(schema()).context().prefix();
        assert_eq!(
            prefix,
            "# Soul\n## Role\nYou answer questions.\n## Voice\nBe concrete.\n## Task\nAnswer briefly.\n"
        );
        assert!(
            !prefix.contains("# Morals") && !prefix.contains("# Hands"),
            "neither is operator prose, so neither is claimed"
        );
    }

    #[test]
    fn an_unknown_layer_is_refused_by_name() {
        let book = PromptBook::memory(schema());
        let err = book.set_layer("nope", "x").unwrap_err();
        assert!(matches!(err, PromptError::UnknownLayer(id) if id == "nope"));
        // An unknown id reads as empty rather than panicking.
        assert_eq!(book.layer("nope"), "");
    }

    #[test]
    fn blanking_a_layer_restores_its_default() {
        let book = PromptBook::memory(schema());
        book.set_layer("voice", "  terse  ").unwrap();
        assert_eq!(book.layer("voice"), "terse", "stored trimmed");
        book.set_layer("voice", "   ").unwrap();
        assert_eq!(book.layer("voice"), "Be concrete.");
        book.set_layer("task", "one line").unwrap();
        book.reset_all().unwrap();
        assert_eq!(book.layer("task"), "Answer briefly.");
    }

    /// An edit is visible through every clone, which is what lets a UI hold a
    /// copy per view — and is also why a book must not be shared across
    /// sessions that expect a pinned prompt.
    #[test]
    fn clones_share_one_store() {
        let a = PromptBook::memory(schema());
        let b = a.clone();
        b.set_layer("role", "changed").unwrap();
        assert_eq!(a.layer("role"), "changed");
    }

    /// The claim Plan A ships: an edit survives a restart, through a port,
    /// with no filesystem in this crate.
    #[test]
    fn a_backed_book_reloads_its_layers() {
        let store = Arc::new(memory_context());
        let book = PromptBook::backed(schema(), store.clone());
        book.set_layer("voice", "terse").unwrap();

        let reopened = PromptBook::backed(schema(), store.clone());
        assert_eq!(reopened.layer("voice"), "terse");
        assert_eq!(
            reopened.layer("task"),
            "Answer briefly.",
            "an unset layer is still its default"
        );
    }

    /// Blanking restores the default and stores it, so a reload agrees with
    /// the book that wrote it rather than reverting to the previous edit.
    #[test]
    fn resetting_a_layer_is_persisted_as_its_default() {
        let store = Arc::new(memory_context());
        let book = PromptBook::backed(schema(), store.clone());
        book.set_layer("voice", "terse").unwrap();
        book.reset_layer("voice").unwrap();

        assert_eq!(
            PromptBook::backed(schema(), store.clone()).layer("voice"),
            "Be concrete."
        );
    }

    #[test]
    fn reset_all_is_persisted_for_every_layer() {
        let store = Arc::new(memory_context());
        let book = PromptBook::backed(schema(), store.clone());
        book.set_layer("role", "a").unwrap();
        book.set_layer("voice", "b").unwrap();
        book.reset_all().unwrap();

        let reopened = PromptBook::backed(schema(), store.clone());
        assert_eq!(reopened.layer("role"), "You answer questions.");
        assert_eq!(reopened.layer("voice"), "Be concrete.");
    }

    /// One layer is one item under the layer's id, which is what lets the
    /// store be read by anything else that knows the schema.
    #[test]
    fn a_layer_is_stored_under_its_own_id() {
        let store = Arc::new(memory_context());
        PromptBook::backed(schema(), store.clone())
            .set_layer("voice", "terse")
            .unwrap();
        assert_eq!(store.get(&ContextId::new("voice")).unwrap(), "terse");
    }

    /// An item in the store that the schema does not name is ignored rather
    /// than adopted: the schema decides what a book has, not the store.
    #[test]
    fn an_item_outside_the_schema_is_ignored() {
        let store = Arc::new(memory_context());
        store.put(&ContextId::new("nope"), "stray").unwrap();
        let book = PromptBook::backed(schema(), store);
        assert_eq!(book.schema().len(), 3);
        assert_eq!(book.layer("nope"), "");
    }

    /// A store that refuses a write surfaces as an error rather than a silent
    /// loss — the failure this plan exists to remove.
    #[test]
    fn a_store_that_refuses_a_write_is_reported() {
        struct Refusing;
        impl ContextPort for Refusing {
            fn list(&self) -> Result<Vec<ContextMeta>, ContextError> {
                Ok(Vec::new())
            }
            fn get(&self, id: &ContextId) -> Result<String, ContextError> {
                Err(ContextError::NotFound(id.clone()))
            }
        }
        impl ContextStore for Refusing {
            fn put(&self, _id: &ContextId, _body: &str) -> Result<(), ContextError> {
                Err(ContextError::Unavailable("read-only source".into()))
            }
        }

        let book = PromptBook::backed(schema(), Arc::new(Refusing));
        let err = book.set_layer("voice", "terse").unwrap_err();
        assert!(matches!(err, PromptError::Backend(_)), "{err:?}");
    }

    #[test]
    fn frozen_prompt_from_text_round_trips_verbatim() {
        let text = "You are the fixture session agent.";
        let fp = FrozenPrompt::from_text(text);
        assert_eq!(fp.render(), text);
        assert_eq!(fp.fragments.len(), 1);
        assert_eq!(fp.stats().len(), 1);
        assert_eq!(fp.stats()[0].bytes, text.len());
        assert!(FrozenPrompt::from_text("   ").is_empty());
    }

    #[test]
    fn structured_sections_match_loader_byte_for_byte() {
        let fp = FrozenPrompt::from_sections(
            Some(("role.md", "You are an assistant.\n")),
            &[
                ("voice/a.md", "Be crisp.\n"),
                ("voice/b.md", "Be clear.\n\n"),
            ],
            &[],
            &[("tasks/t.md", "Do the thing.\n")],
        );
        assert_eq!(
            fp.render(),
            "# Role\n\nYou are an assistant.\n\n# Voice\n\nBe crisp.\n\nBe clear.\n\n# Task\n\nDo the thing.\n"
        );
    }

    #[test]
    fn prompt_book_compiles_into_frozen_prompt_and_pins_via_resolution() {
        let book = PromptBook::memory(schema());
        book.set_layer("voice", "Be terse.").unwrap();
        let frozen = book.compile();
        assert_eq!(frozen.fragments.len(), 3);
        assert_eq!(frozen.fragments[1].id, "voice");
        assert_eq!(frozen.fragments[1].body, "Be terse.");

        let store = memory_context();
        let agent = AgentId::from_raw(0);
        let hash = resolution::record_frozen(&store, agent, &frozen).unwrap();
        let recalled = resolution::recall_frozen(&store, hash).unwrap();
        assert_eq!(recalled, frozen);

        // Legacy plain-text stored prompt still recalls cleanly.
        let legacy_hash = resolution::record_text(&store, agent, "legacy prompt").unwrap();
        assert_eq!(
            resolution::recall_frozen(&store, legacy_hash)
                .unwrap()
                .render(),
            "legacy prompt"
        );
    }
}
