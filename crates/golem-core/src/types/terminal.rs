//! Run endings: terminal dispositions and per-run counters.
//!
//! The reducer emits [`crate::types::Terminal`] via [`crate::types::Effect::EmitTerminal`]
//! and journals it in [`crate::types::EventBody::Terminal`].

use serde::{Deserialize, Serialize};

use crate::types::ids::RoleId;

/// How a run ended and who may act next.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Terminal {
    /// Run completed successfully; no further model work unless new input arrives.
    Achieved,
    /// Run paused waiting for an actor.
    Suspended {
        /// Why the session suspended.
        cause: SuspendCause,
        /// Who must act before work resumes.
        next: Actor,
    },
    /// Run ended without achieving the goal.
    Abandoned {
        /// Why the run was abandoned.
        cause: AbandonCause,
    },
}

/// Typed reason a run suspended rather than achieved or abandoned.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum SuspendCause {
    /// Waiting on a user question (`ask_user` or similar).
    Question,
    /// Waiting on principal approval at a gate.
    Approval,
    /// Validation failed in a recoverable way.
    Validation,
    /// Budget exhausted before completion.
    Budget,
    /// Every outstanding call is a backgrounded sub agent, so there is
    /// nothing for the model to do until one of them reports.
    ///
    /// Sub agents only. A backgrounded *tool* leaves work the model can get
    /// on with, and that turn still opens.
    ///
    /// Not a failure and not an approval: no one has to act. The session
    /// parks, and the report itself starts the next run — see the `Idle`
    /// branch of `BackgroundResult` in the reducer.
    Background,
}

/// Typed reason a run was abandoned.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum AbandonCause {
    /// Principal or user cancelled explicitly.
    Cancelled,
    /// Unrecoverable fault ended the run.
    Fault,
}

/// Who must act while a run is suspended.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Actor {
    /// Session owner (default principal).
    Owner,
    /// Another role identified by id.
    Other(RoleId),
}

/// Counters accumulated over one run for operator dashboards and budget views.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunCounters {
    /// Model calls in this session's own run.
    pub self_model_calls: u32,
    /// Model calls in delegated child sessions.
    pub subtree_model_calls: u32,
    /// Foreground tool executions in this session.
    pub self_tool_executions: u32,
    /// Tool executions in child sessions.
    pub subtree_tool_executions: u32,
    /// Auto-continue model turns in this session. Not incremented anywhere yet.
    pub self_auto_continues: u32,
    /// Auto-continues in child sessions. Not incremented anywhere yet.
    pub subtree_auto_continues: u32,
    /// Compaction model calls in this session. Not incremented anywhere yet.
    pub self_compaction: u32,
    /// Compaction calls in child sessions. Not incremented anywhere yet.
    pub subtree_compaction: u32,
    /// LLM verification calls in this session. Not incremented anywhere yet.
    pub self_verify_llm: u32,
    /// LLM verification calls in child sessions. Not incremented anywhere yet.
    pub subtree_verify_llm: u32,
}

impl RunCounters {
    /// Model-call cost attributed to this session only.
    ///
    /// Does not include `subtree_model_calls`; name reflects local spend for
    /// budget checks that apply per session.
    pub fn global_model_cost(self) -> u32 {
        self.self_model_calls
    }

    /// Increment local model-call count.
    pub fn add_self_model(&mut self) {
        self.self_model_calls = self.self_model_calls.saturating_add(1);
    }

    /// Increment local tool execution count.
    pub fn add_self_tool(&mut self) {
        self.self_tool_executions = self.self_tool_executions.saturating_add(1);
    }

    /// Fold a child session's counters into the subtree totals.
    ///
    /// Only model and tool fields are merged today; compaction and verify
    /// counters pass through unchanged from children.
    pub fn add_subtree(&mut self, child: Self) {
        self.subtree_model_calls = self
            .subtree_model_calls
            .saturating_add(child.self_model_calls + child.subtree_model_calls);
        self.subtree_tool_executions = self
            .subtree_tool_executions
            .saturating_add(child.self_tool_executions + child.subtree_tool_executions);
    }
}
