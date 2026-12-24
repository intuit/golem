//! Agent tracing: what a session reports about each model call and each
//! capability call, and to whom.
//!
//! A port like the others. [`TraceSink`] is the trait, [`NoopTraceSink`] is
//! the double, and `golem-trace-langfuse` is the adapter. [`Tracing`] is what
//! a session is configured with: a sink, if any, plus the content policy for
//! that process.
//!
//! The policy lives here, and the adapter applies none of it, because the
//! session is the only party that knows a payload's class. An observation a
//! sink receives has already had disallowed text removed, so a sink posts
//! what it is given.
//!
//! | Class | Content off | Content on |
//! |---|---|---|
//! | `Operational` | sent | sent |
//! | `CustomerContent` | omitted | sent |
//! | `Sensitive` | omitted, `redacted` | omitted, `redacted` |
//!
//! Nothing here reads a clock: times arrive as milliseconds the caller
//! measured.

use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use crate::prompt::FragmentStat;
use crate::protocol::ErrorCode;
use crate::types::{Class, Outcome, Seq, SessionKey};

/// Where a session's observations go.
///
/// `record` is called from the session actor in the middle of a turn, so it
/// must return without waiting on the network. An adapter that cannot keep
/// up drops the observation; it never slows the turn.
pub trait TraceSink: Send + Sync {
    /// Accept one observation.
    fn record(&self, observation: Observation);

    /// Post everything recorded before this call. `true` when that finished
    /// within `within`.
    fn flush(&self, _within: Duration) -> bool {
        true
    }
}

/// A sink that keeps nothing.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoopTraceSink;

impl TraceSink for NoopTraceSink {
    fn record(&self, _observation: Observation) {}
}

/// The parent call a delegated session was started from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TraceOrigin {
    /// The session that delegated.
    pub session: SessionKey,
    /// The row of the call that delegated.
    pub seq: Seq,
}

/// What was observed.
#[derive(Clone, Debug, PartialEq)]
pub enum Kind {
    /// One call to the model.
    Generation {
        /// The model's name, when its adapter reports one.
        model: Option<String>,
        /// Why no answer came back; `None` when one did.
        failure: Option<Failure>,
        /// The capabilities the answer asked to call, by name.
        tool_calls: Vec<String>,
        /// How many tools the call offered the model. Set only when the
        /// session has a tool search policy, so the count means something.
        visible_tools: Option<u32>,
        /// The deferred tools the call offered, by name, in id order. Set only
        /// when the session has a tool search policy.
        loaded_tools: Option<Vec<String>>,
        /// Hex SHA-256 of the rendered agent [`crate::prompt::FrozenPrompt`].
        prompt_hash: Option<String>,
        /// Hex SHA-256 of the pinned tenant/platform policy slot, when present.
        policy_hash: Option<String>,
        /// Operational per-fragment stats (`id`, `source`, `bytes`, `sha256` —
        /// zero customer text).
        prompt_fragments: Vec<FragmentStat>,
        /// Token and prompt-cache usage reported by the gateway, when present.
        usage: Option<crate::model::ModelUsage>,
    },
    /// One capability call, from dispatch to result.
    Span {
        /// The capability's name.
        capability: String,
        /// How it ended.
        outcome: Outcome,
        /// What a `search_tools` call asked for; `None` for every other
        /// capability.
        search: Option<Searched>,
        /// The deferred tools this call's result loaded, by name, in id order.
        loaded: Vec<String>,
    },
    /// Tools dropped as a run opened.
    Unloaded {
        /// Each tool cleanup removed.
        tools: Vec<Dropped>,
    },
}

/// One tool cleanup dropped as a run opened.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dropped {
    /// The tool, by name.
    pub tool: String,
    /// The run it was last used in.
    pub last_used_run: u32,
    /// Runs opened since then: the opening run's number minus `last_used_run`.
    pub idle_runs: u32,
}

/// What one `search_tools` call asked for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Searched {
    /// The query, when the content policy lets the model's words leave the
    /// process.
    pub query: Option<String>,
    /// The group asked for, when it names one of the policy's groups.
    pub group: Option<String>,
    /// The search succeeded and loaded nothing.
    pub empty: bool,
}

/// Why a model call returned no answer, as an operator reads it.
///
/// `Operational` text only, so it is sent whatever the content policy.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Failure {
    /// The kind the client was told.
    pub code: ErrorCode,
    /// What the client was told.
    pub message: String,
    /// The gateway's own words, when the message replaced them.
    pub detail: Option<String>,
}

/// One model call, capability call, or tool cleanup, ready to leave the
/// process.
#[derive(Clone, Debug, PartialEq)]
pub struct Observation {
    /// The session it happened in.
    pub key: SessionKey,
    /// The row that opened the run it belongs to.
    pub run: Seq,
    /// The row it is about: the fold position before a model call, or the
    /// tool call's own row.
    pub seq: Seq,
    /// Set for a delegated session: the call that started it.
    pub origin: Option<TraceOrigin>,
    /// Wall-clock start, in milliseconds since the Unix epoch.
    pub started_unix_ms: u64,
    /// How long it took, in milliseconds.
    pub latency_ms: u64,
    /// What it was.
    pub kind: Kind,
    /// What went in, when the content policy allows it.
    pub input: Option<String>,
    /// What came out, when the content policy allows it.
    pub output: Option<String>,
    /// Whether a sensitive payload was withheld.
    pub redacted: bool,
}

impl Observation {
    /// The session's id: decimal `tenant/subject/session`.
    pub fn session_id(&self) -> String {
        session_id(self.key)
    }

    /// The run's id: `{session_id}:{run}`.
    pub fn trace_id(&self) -> String {
        format!("{}:{}", self.session_id(), self.run.raw())
    }

    /// This observation's id. Sending the same id twice updates one
    /// observation rather than creating two.
    pub fn id(&self) -> String {
        let kind = match self.kind {
            Kind::Generation { .. } => "generation",
            Kind::Span { .. } => "span",
            Kind::Unloaded { .. } => "unloaded",
        };
        format!("{}:{}:{kind}", self.trace_id(), self.seq.raw())
    }
}

/// A session key as decimal `tenant/subject/session`.
pub fn session_id(key: SessionKey) -> String {
    format!(
        "{}/{}/{}",
        key.tenant.raw(),
        key.subject.raw(),
        key.session.raw()
    )
}

/// A session's tracing: where observations go and what they may carry.
///
/// [`Tracing::off`] is the default and records nothing.
#[derive(Clone, Default)]
pub struct Tracing {
    sink: Option<Arc<dyn TraceSink>>,
    content: bool,
    origin: Option<TraceOrigin>,
}

impl Tracing {
    /// Record nothing.
    pub fn off() -> Self {
        Self::default()
    }

    /// Record into `sink`. `content` allows `CustomerContent` text.
    pub fn to(sink: Arc<dyn TraceSink>, content: bool) -> Self {
        Self {
            sink: Some(sink),
            content,
            origin: None,
        }
    }

    /// The same sink and policy for a session started from `origin`.
    pub fn child(&self, origin: TraceOrigin) -> Self {
        Self {
            origin: Some(origin),
            ..self.clone()
        }
    }

    /// Whether anything is recorded at all.
    pub fn is_on(&self) -> bool {
        self.sink.is_some()
    }

    /// The call this session was started from, for a delegated one.
    pub fn origin(&self) -> Option<TraceOrigin> {
        self.origin
    }

    /// Whether text of `class` may be sent.
    pub fn allows(&self, class: Class) -> bool {
        match class {
            Class::Operational => self.is_on(),
            Class::CustomerContent => self.is_on() && self.content,
            Class::Sensitive => false,
        }
    }

    /// Hand `observation` to the sink, if there is one.
    pub fn record(&self, observation: Observation) {
        if let Some(sink) = &self.sink {
            sink.record(observation);
        }
    }

    /// Ask the sink to post what it is still holding. Returns `true` when
    /// tracing is off or the sink finished within `within`.
    pub fn flush(&self, within: Duration) -> bool {
        match &self.sink {
            None => true,
            Some(sink) => sink.flush(within),
        }
    }
}

impl PartialEq for Tracing {
    fn eq(&self, other: &Self) -> bool {
        let same_sink = match (&self.sink, &other.sink) {
            (None, None) => true,
            (Some(a), Some(b)) => std::ptr::addr_eq(Arc::as_ptr(a), Arc::as_ptr(b)),
            _ => false,
        };
        same_sink && self.content == other.content && self.origin == other.origin
    }
}

impl Eq for Tracing {}

impl fmt::Debug for Tracing {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Tracing")
            .field("on", &self.is_on())
            .field("content", &self.content)
            .field("origin", &self.origin)
            .finish()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use crate::types::{SessionId, SubjectId, TenantId};
    use std::sync::{Arc, Mutex};

    #[derive(Default)]
    struct Recording(Mutex<Vec<Observation>>);

    impl TraceSink for Recording {
        fn record(&self, observation: Observation) {
            self.0.lock().unwrap().push(observation);
        }
    }

    fn key() -> SessionKey {
        SessionKey::new(
            TenantId::from_raw(7),
            SubjectId::from_raw(9),
            SessionId::from_raw(42),
        )
    }

    fn observation(kind: Kind) -> Observation {
        Observation {
            key: key(),
            run: Seq::from_raw(3),
            seq: Seq::from_raw(5),
            origin: None,
            started_unix_ms: 1_000,
            latency_ms: 250,
            kind,
            input: None,
            output: None,
            redacted: false,
        }
    }

    fn span() -> Kind {
        Kind::Span {
            capability: "search".to_string(),
            outcome: Outcome::Ok,
            search: None,
            loaded: Vec::new(),
        }
    }

    #[test]
    fn ids_are_decimal_and_name_the_run_and_the_row() {
        let generation = observation(Kind::Generation {
            model: None,
            failure: None,
            tool_calls: vec![],
            visible_tools: None,
            loaded_tools: None,
            prompt_hash: None,
            policy_hash: None,
            prompt_fragments: vec![],
            usage: None,
        });
        assert_eq!(generation.session_id(), "7/9/42");
        assert_eq!(generation.trace_id(), "7/9/42:3");
        assert_eq!(generation.id(), "7/9/42:3:5:generation");
        assert_eq!(observation(span()).id(), "7/9/42:3:5:span");
        assert_eq!(session_id(key()), "7/9/42");
    }

    #[test]
    fn off_allows_nothing_and_records_nothing() {
        let off = Tracing::off();
        assert!(!off.is_on());
        for class in [Class::Operational, Class::CustomerContent, Class::Sensitive] {
            assert!(!off.allows(class), "{class:?}");
        }
        off.record(observation(span()));
        assert_eq!(off, Tracing::default());
        assert_eq!(off, Tracing::off(), "two offs are the same tracing");
    }

    #[test]
    fn content_off_allows_operational_only() {
        let on = Tracing::to(Arc::new(NoopTraceSink), false);
        assert!(on.is_on());
        assert!(on.allows(Class::Operational));
        assert!(!on.allows(Class::CustomerContent));
        assert!(!on.allows(Class::Sensitive));
    }

    #[test]
    fn content_on_allows_customer_text_and_never_sensitive() {
        let on = Tracing::to(Arc::new(NoopTraceSink), true);
        assert!(on.allows(Class::Operational));
        assert!(on.allows(Class::CustomerContent));
        assert!(!on.allows(Class::Sensitive));
    }

    #[test]
    fn a_sink_receives_what_is_recorded() {
        let sink = Arc::new(Recording::default());
        let on = Tracing::to(sink.clone(), false);
        on.record(observation(span()));
        assert_eq!(sink.0.lock().unwrap().as_slice(), &[observation(span())]);
    }

    #[test]
    fn off_flush_succeeds_without_a_sink() {
        assert!(Tracing::off().flush(Duration::from_secs(1)));
    }

    #[test]
    fn a_child_keeps_the_sink_and_policy_and_names_its_origin() {
        let sink = Arc::new(Recording::default());
        let parent = Tracing::to(sink.clone(), true);
        let origin = TraceOrigin {
            session: key(),
            seq: Seq::from_raw(11),
        };
        let child = parent.child(origin);
        assert_eq!(child.origin(), Some(origin));
        assert_eq!(parent.origin(), None);
        assert!(child.allows(Class::CustomerContent));
        child.record(observation(span()));
        assert_eq!(
            sink.0.lock().unwrap().len(),
            1,
            "the child shares the parent's sink"
        );
    }
}
