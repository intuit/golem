//! Reducer-emitted effects and capability dispatch requests.
//!
//! [`Effect`] is the impure boundary's instruction set: only the executor may
//! act on these values.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::types::capability::CapabilityId;
use crate::types::class::{Class, Trust};
use crate::types::ids::{BlockIndex, EffectId, EventId, Seq};
use crate::types::label::FlowLabel;
use crate::types::outcome::Outcome;
use crate::types::quality::QualitySnapshot;
use crate::types::terminal::Terminal;

/// Instruction emitted by the reducer for the executor to perform.
///
/// Serializable for testing and tracing; production paths consume these in
/// process memory after each fold.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Effect {
    /// Invoke the model with the current quality snapshot.
    CallModel {
        /// Quality state through which the prompt should be built.
        snapshot: QualitySnapshot,
        /// Sequence at which the call is being made.
        at_seq: Seq,
    },
    /// Dispatch a capability to the capability port.
    Dispatch {
        /// Full dispatch context including labels and ceiling.
        request: DispatchRequest,
    },
    /// Answer a held call with a failed result instead of running it.
    Decline {
        /// The held call.
        effect: EffectId,
        /// What it would have run.
        capability: CapabilityId,
        /// Its block in the model response.
        block: BlockIndex,
        /// Why it did not run.
        why: Declined,
    },
    /// End the run with a terminal disposition.
    EmitTerminal {
        /// How and why the run ends.
        disposition: Terminal,
    },
    /// Resolve sensitive refs before the next model call.
    ///
    /// Hydration is executor IO.
    HydrateRefs {
        /// Sequence through which refs should be collected.
        at_seq: Seq,
    },
    /// Publish updated quality projection for operators or prompts.
    ProjectQuality {
        /// Snapshot to project.
        snapshot: QualitySnapshot,
    },
    /// Record an outbound delivery obligation for a transport adapter.
    CreateDeliveryObligation {
        /// Sequence of the event requiring delivery confirmation.
        at_seq: Seq,
    },
    /// Spawn a child session for delegation.
    ///
    /// Declared but not yet emitted by the reducer in the current harness.
    CreateChild {
        /// Dispatch request for the delegated work.
        request: DispatchRequest,
    },
    /// Record that messages were withdrawn before anything answered them.
    ///
    /// Emitted when `cancel` clears the queue of owed messages. The driver
    /// journals [`crate::types::EventBody::MessagesWithdrawn`]; the fold has
    /// already dropped them.
    WithdrawMessages {
        /// The owed messages, in the order they were journaled.
        messages: Vec<EventId>,
    },
    /// Record that a run's opening dropped these deferred tools.
    ///
    /// Emitted by `start_run` ahead of the model call. The driver journals
    /// [`crate::types::EventBody::ToolsUnloaded`]; the fold has already
    /// dropped them.
    UnloadTools {
        /// The dropped tools, in id order.
        tools: Vec<CapabilityId>,
        /// The event whose fold decided this unload.
        decision_seq: Seq,
        /// The run each dropped tool was last used in, by tool.
        last_used: BTreeMap<CapabilityId, u32>,
    },
    /// Prompt the runtime to refresh lease or authz state.
    Heartbeat,
}

/// Why a call was answered without running.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Declined {
    /// The principal declined it, optionally saying why.
    Principal {
        /// The principal's reason, in their own words.
        note: Option<String>,
    },
    /// The principal cancelled or redirected the turn before answering.
    Withdrawn,
    /// The capability runs at most `max` times per model response, and this
    /// response had already run that many. See
    /// [`CapabilityDecl::max_per_response`].
    ///
    /// [`CapabilityDecl::max_per_response`]: crate::types::CapabilityDecl::max_per_response
    PerResponseLimit {
        /// The declared cap.
        max: u32,
    },
    /// The tool is deferred and not in the model's view. Decided in the
    /// fold, so a replay declines the same call.
    NotLoaded {
        /// The tool the model called.
        tool: CapabilityId,
        /// What would load it.
        via: Reveal,
    },
}

/// What loads a deferred tool, for a [`Declined::NotLoaded`] answer.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Reveal {
    /// Its group is searchable.
    Search {
        /// The group to name to `search_tools`.
        group: String,
    },
    /// Its group is skill-only.
    Skills {
        /// The offered skills that load it, in id order.
        skills: Vec<String>,
    },
}

impl Declined {
    /// What the model reads in place of the call's result.
    #[must_use]
    pub fn text(&self) -> String {
        match self {
            Self::Principal { note: None } => "declined: the user did not approve this call. \
                Do not retry it; say what you were going to do and ask how they want to proceed."
                .to_string(),
            Self::Principal { note: Some(note) } => format!(
                "declined: the user did not approve this call. Do not retry it. They said: {note}"
            ),
            Self::Withdrawn => {
                "withdrawn: the user moved on before answering. This call did not run.".to_string()
            }
            Self::PerResponseLimit { max: 1 } => "not run: this tool runs at most once per \
                response, and this response already used it."
                .to_string(),
            Self::PerResponseLimit { max } => format!(
                "not run: this tool runs at most {max} times per response, and this response \
                 already used them."
            ),
            Self::NotLoaded {
                tool,
                via: Reveal::Search { group },
            } => format!(
                "{tool} is not loaded right now. Call search_tools with group \"{group}\" or a \
                 query to load it, then call it again."
            ),
            Self::NotLoaded {
                tool,
                via: Reveal::Skills { skills },
            } if skills.is_empty() => format!(
                "{tool} is not loaded right now, and no skill you were offered loads it. Do not \
                 call it again."
            ),
            Self::NotLoaded {
                tool,
                via: Reveal::Skills { skills },
            } => {
                let names: Vec<String> = skills.iter().map(|s| format!("\"{s}\"")).collect();
                format!(
                    "{tool} is not loaded right now. Call load_skill with {} to load it, then \
                     call it again.",
                    names.join(" or ")
                )
            }
        }
    }
}

/// Everything the executor needs to invoke one capability safely.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DispatchRequest {
    /// Effect id correlating dispatch, result, and idempotency.
    pub effect: EffectId,
    /// Registered capability to invoke.
    pub capability: CapabilityId,
    /// Validated JSON arguments.
    pub args: Value,
    /// `true` when the model initiated the call; `false` for principal `invoke`.
    pub initiator_is_model: bool,
    /// `true` when dispatched from inside `run_code` composition.
    pub nested: bool,
    /// Program-counter label at the call site.
    pub pc_label: FlowLabel,
    /// Label derived from untrusted arguments.
    pub arg_label: FlowLabel,
    /// Maximum class this dispatch may return.
    pub classification_ceiling: Class,
    /// Whether the capability mutates external state (serializes per session).
    pub mutating: bool,
    /// Model block index when model-initiated.
    pub block: BlockIndex,
}

impl DispatchRequest {
    /// Join PC and argument labels for nested dispatch ceiling checks.
    pub fn joined_label(&self) -> FlowLabel {
        self.pc_label.join(self.arg_label)
    }
}

/// In-memory capability outcome before journaling.
///
/// The executor maps this to [`crate::types::EventBody::CapabilityResult`] or
/// [`crate::types::EventBody::BackgroundResult`]. Not serialized to the journal
/// directly.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CapabilityResult {
    /// Effect id being completed.
    pub effect: EffectId,
    /// Capability that ran.
    pub capability: CapabilityId,
    /// Outcome for reducer branching.
    pub outcome: Outcome,
    /// Result payload with class embedded in [`crate::types::Payload`].
    pub payload: crate::types::payload::Payload,
    /// Highest class in the result.
    ///
    /// Stamped by the dispatch seam from [`crate::types::CapabilityDecl::classification`],
    /// not reported by the adapter. An adapter that under-labels is the
    /// failure mode that kept this axis inert: the in-process double returns
    /// `Operational` for everything, so a capability declared `Sensitive`
    /// journaled `Operational` results on every path.
    pub classification: Class,
    /// Whether this content may steer what the agent does next.
    ///
    /// Joined at the same seam with [`crate::types::CapabilityDecl::trust`], which is
    /// a floor and not an override. A search result is `Untrusted` because a
    /// stranger wrote it, which is a property of the capability rather than of
    /// the bytes that came back — but an adapter that knows more can only
    /// lower trust further, never raise it. `run_code` reports the join of
    /// every value and `print`, so wrapping `search_help` taints the session
    /// even though `RunCode` is declared `Trusted`.
    pub trust: Trust,
    /// Counters from a sub agent, if this result came from one.
    ///
    /// Mirrors the journaled field of the same name on
    /// [`crate::types::EventBody::CapabilityResult`]; the dispatch seam copies
    /// it across unchanged. `None` for every capability that is not a
    /// delegation.
    pub subtree: Option<crate::types::terminal::RunCounters>,
    /// Model block index when applicable.
    pub block: BlockIndex,
}

#[cfg(test)]
mod tests {
    use super::{Declined, Reveal};
    use crate::types::CapabilityId;

    #[test]
    fn a_not_loaded_decline_says_how_to_load_the_tool() {
        let tool = CapabilityId::from_static("run_kpi");
        assert_eq!(
            Declined::NotLoaded {
                tool,
                via: Reveal::Search { group: "bi".into() }
            }
            .text(),
            "run_kpi is not loaded right now. Call search_tools with group \"bi\" or a query \
             to load it, then call it again."
        );
        assert_eq!(
            Declined::NotLoaded {
                tool,
                via: Reveal::Skills {
                    skills: vec!["audit".into(), "bookkeeping".into()]
                }
            }
            .text(),
            "run_kpi is not loaded right now. Call load_skill with \"audit\" or \"bookkeeping\" \
             to load it, then call it again."
        );
        assert_eq!(
            Declined::NotLoaded {
                tool,
                via: Reveal::Skills { skills: vec![] }
            }
            .text(),
            "run_kpi is not loaded right now, and no skill you were offered loads it. \
             Do not call it again."
        );
    }

    #[test]
    fn a_decline_tells_the_model_not_to_retry() {
        let plain = Declined::Principal { note: None }.text();
        assert!(plain.starts_with("declined:"), "{plain}");
        assert!(plain.contains("Do not retry"), "{plain}");

        let noted = Declined::Principal {
            note: Some("wrong file".into()),
        }
        .text();
        assert!(noted.contains("wrong file"), "{noted}");

        assert!(Declined::Withdrawn.text().starts_with("withdrawn:"));
    }
}
