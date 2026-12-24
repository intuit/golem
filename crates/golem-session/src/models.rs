//! The models a session may delegate to, by name.
//!
//! A model id is a resource selector, and the same argument that applies to
//! `hands` applies here: it comes from a registry, not from a text box. The
//! session agent may *select* a model — including because the user asked for
//! one by name — but a name nobody registered is refused rather than passed to
//! a gateway.
//!
//! Selection precedence is what the user said, then the session agent's
//! judgement, then [`Models::default_name`]. Only the last of those is
//! enforced here: the first two are the same argument written by the same
//! model, so the difference between them is instruction rather than
//! machinery.
//!
//! Entries are [`ModelBuilder`]s and not finished models, because a gateway
//! is told its tool list once while a sub agent's tool list is decided per
//! call. Handing out a model built against the grant is what keeps "may
//! call" and "was told it may call" the same set.

use std::collections::BTreeMap;
use std::sync::Arc;

use golem_core::model::{ModelPort, ToolSpec};

/// A model behind a port, shared across sub agents.
pub type SharedModel = Arc<dyn ModelPort + Send + Sync>;

/// Builds a model that advertises exactly the tools it is handed.
///
/// A builder rather than a finished model because what a sub agent may call
/// is decided per call, by `hands`, while a gateway is told its tool list
/// once. Registering finished models meant every sub agent was *offered* the
/// whole parent table and then refused by its own registry for calling
/// something outside its grant — a refusal it had no way to predict, paid for
/// with a turn. Narrowing authority and narrowing what is advertised have to
/// be the same act, so the table hands out models built against the subset.
pub type ModelBuilder = Arc<dyn Fn(&[ToolSpec]) -> SharedModel + Send + Sync>;

/// Named models a sub agent may run on, one of them the default.
#[derive(Clone)]
pub struct Models {
    by_name: BTreeMap<String, ModelBuilder>,
    default_name: String,
}

impl Models {
    /// A table whose default is `default_name`.
    ///
    /// The default need not be registered yet; [`Models::get`] is what
    /// discovers it is missing, so construction cannot half-fail.
    #[must_use]
    pub fn new(default_name: &str) -> Self {
        Self {
            by_name: BTreeMap::new(),
            default_name: default_name.to_string(),
        }
    }

    /// Register a model builder under `name`, replacing any previous one.
    ///
    /// `build` is handed the tool specs the sub agent may actually call and
    /// must advertise those and no others.
    pub fn add<F>(&mut self, name: &str, build: F)
    where
        F: Fn(&[ToolSpec]) -> SharedModel + Send + Sync + 'static,
    {
        self.by_name.insert(name.to_string(), Arc::new(build));
    }

    /// Build the model `name` selects, or the default when `None`, offering
    /// it `offering` and nothing else.
    ///
    /// # Errors
    ///
    /// Names the requested model and lists what is available, because this
    /// message reaches a model as a refusal and a list is what lets it retry
    /// correctly instead of guessing again.
    pub fn get(&self, name: Option<&str>, offering: &[ToolSpec]) -> Result<SharedModel, String> {
        let wanted = name.unwrap_or(&self.default_name);
        let build = self.by_name.get(wanted).ok_or_else(|| {
            format!(
                "unknown model {wanted:?}; available: {}",
                self.names().join(", ")
            )
        })?;
        Ok(build(offering))
    }

    /// Registered names, sorted.
    #[must_use]
    pub fn names(&self) -> Vec<&str> {
        self.by_name.keys().map(String::as_str).collect()
    }

    /// The name used when a call does not choose.
    #[must_use]
    pub fn default_name(&self) -> &str {
        &self.default_name
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use golem_core::model::{ModelEvent, ScriptedModel};
    use golem_core::types::CapabilityId;

    fn says(text: &str) -> SharedModel {
        Arc::new(ScriptedModel {
            events: vec![ModelEvent::Text {
                text: text.to_string(),
            }],
        })
    }

    /// A stand-in for a gateway adapter, which is told its tool list once at
    /// construction. Reports what it was offered, so a test can prove the
    /// grant is what reached it.
    struct Offered(Vec<ToolSpec>);

    impl ModelPort for Offered {
        fn complete(
            &self,
            _turns: &[golem_core::model::Turn],
        ) -> Result<Vec<ModelEvent>, golem_core::model::ModelError> {
            let names: Vec<&str> = self.0.iter().map(|s| s.capability.as_str()).collect();
            Ok(vec![ModelEvent::Text {
                text: names.join(", "),
            }])
        }
    }

    fn only_text(model: &SharedModel) -> String {
        match model
            .complete(&[golem_core::model::Turn::user("q")])
            .expect("complete")
            .first()
        {
            Some(ModelEvent::Text { text }) => text.clone(),
            other => panic!("expected text, got {other:?}"),
        }
    }

    fn two() -> Models {
        let mut models = Models::new("sonnet");
        models.add("sonnet", |_| says("cheap"));
        models.add("opus", |_| says("dear"));
        models
    }

    fn spec(capability: CapabilityId) -> ToolSpec {
        ToolSpec {
            capability,
            description: String::new(),
            parameters: serde_json::json!({}),
        }
    }

    #[test]
    fn an_omitted_name_gets_the_default() {
        assert_eq!(only_text(&two().get(None, &[]).expect("default")), "cheap");
    }

    #[test]
    fn a_named_model_is_the_one_returned() {
        assert_eq!(
            only_text(&two().get(Some("opus"), &[]).expect("named")),
            "dear"
        );
    }

    /// The registry rule. A name nobody declared must not reach a gateway, and
    /// the refusal has to say what would have worked — it is read by a model
    /// that will otherwise guess again.
    #[test]
    fn an_unregistered_name_is_refused_and_lists_the_alternatives() {
        // A let-else rather than `expect_err`: the Ok type is a trait object
        // and so is not `Debug`.
        let Err(err) = two().get(Some("haiku"), &[]) else {
            panic!("an unregistered name was resolved");
        };
        assert!(err.contains("haiku"), "names the request: {err}");
        assert!(
            err.contains("opus") && err.contains("sonnet"),
            "lists the alternatives: {err}"
        );
    }

    /// Construction cannot half-fail, so a default that was never registered
    /// surfaces on use rather than silently resolving to nothing.
    #[test]
    fn a_default_that_was_never_registered_is_refused() {
        assert!(Models::new("sonnet").get(None, &[]).is_err());
    }

    /// The blanket impl this table depends on: without it a trait object is
    /// not a port and the table cannot be typed.
    #[test]
    fn a_table_entry_is_usable_as_a_port() {
        fn takes_a_port<M: ModelPort>(m: &M) -> usize {
            m.complete(&[golem_core::model::Turn::user("q")])
                .expect("complete")
                .len()
        }
        assert_eq!(takes_a_port(&two().get(None, &[]).expect("default")), 1);
    }

    /// The reason entries are builders. A gateway is told its tool list once,
    /// so a table of finished models would offer every sub agent the whole
    /// parent table regardless of what `hands` granted.
    #[test]
    fn a_model_is_built_offering_only_what_it_was_handed() {
        let mut models = Models::new("gateway");
        models.add("gateway", |offering| Arc::new(Offered(offering.to_vec())));
        let built = models
            .get(None, &[spec(CapabilityId::SearchDocs)])
            .expect("built");
        assert_eq!(
            only_text(&built),
            "search_docs",
            "the model advertises the grant, not the parent table"
        );
    }

    /// And two grants from one registration do not bleed into each other:
    /// each call builds its own model.
    #[test]
    fn two_grants_from_one_name_stay_separate() {
        let mut models = Models::new("gateway");
        models.add("gateway", |offering| Arc::new(Offered(offering.to_vec())));
        let narrow = models
            .get(None, &[spec(CapabilityId::SearchDocs)])
            .expect("narrow");
        let wide = models
            .get(
                None,
                &[
                    spec(CapabilityId::SearchDocs),
                    spec(CapabilityId::ReadFiles),
                ],
            )
            .expect("wide");
        assert_eq!(only_text(&narrow), "search_docs");
        assert_eq!(only_text(&wide), "search_docs, read_files");
    }
}
