//! Journal rows as a conversation.
//!
//! A transcript is not a replay of events. The conversation is an **allow
//! list** — who asked what, what the assistant answered, what ran on the way
//! — and everything else in the journal is machinery that was never part of
//! one. A new [`EventBody`] variant is not conversation until someone
//! deliberately makes it so, which is the correct default for a disclosure
//! boundary: nothing defaults open.
//!
//! This is a disclosure decision, not a rendering. Nothing here formats a
//! string for a human, and two axes gate what it may say:
//! [`Disclosure::content`] for whose content, [`Disclosure::detail`] for how
//! much of the harness.
//!
//! # Why not [`crate::projection`]
//!
//! That module maps one folded `(State, JournalEvent)` pair for a live
//! stream. This one maps a *window of rows* and does not fold at all — no
//! `State`, no `reduce`. They answer different questions.

use crate::capabilities::Registry;
use crate::protocol::{Detail, Disclosure, Framed, ServerAttachment, ServerFrame, Withholding};
use crate::types::*;
use std::collections::{HashMap, HashSet};

/// Which slice of history to project.
///
/// Turns rather than rows, because a reader scrolling backwards must not land
/// mid-turn: a page that began at a tool result, with the question that caused
/// it just out of view above, is worse than no page. It is also the
/// granularity revert already uses, so paging and reverting agree about what a
/// turn is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Window {
    /// The most recent `turns` turns. What a cold attach gets.
    Tail {
        /// How many turns to take from the end.
        turns: usize,
    },
    /// The `turns` turns ending strictly before `seq`. What scroll-back gets.
    Before {
        /// Page backwards from this row, exclusive.
        seq: Seq,
        /// How many turns to take.
        turns: usize,
    },
}

/// One projected window.
#[derive(Clone, Debug, PartialEq)]
pub struct Page {
    /// The frames, oldest first.
    pub frames: Vec<Framed>,
    /// Oldest *row* in this page, which is the next [`Window::Before`]
    /// cursor.
    ///
    /// The row rather than the oldest frame: a turn can open with a row that
    /// produces no frame, and paging from a frame's seq would show those rows
    /// twice. `None` for an empty page.
    pub oldest_seq: Option<Seq>,
    /// Whether any row older than this page exists.
    pub more: bool,
}

// On attach the session actor replays `frames` as loose envelopes, then emits
// [`ServerFrame::HistoryBounds`] from `oldest_seq` and `more`. Those fields
// are not journal content, so they are not gated by [`Disclosure`] the way
// [`conversation_frame`] gates row bodies — every client needs them to decide
// whether scroll-back is meaningful.

/// Whether this build may emit [`Detail::Diagnostic`].
///
/// A function rather than a `cfg!` at each call site: the feature belongs to
/// this crate, and `cfg!` in a dependent crate would test *that* crate's
/// feature list and quietly answer about the wrong thing.
#[must_use]
pub fn diagnostic_available() -> bool {
    cfg!(feature = "diagnostic-stream")
}

/// Whether `seq` names a row in `events`.
///
/// So a caller can refuse an unknown cursor rather than answer an empty page,
/// which a reader cannot tell from "there is nothing older".
#[must_use]
pub fn has_seq(events: &[DecodedEvent], seq: Seq) -> bool {
    events.iter().any(|e| seq_of(e) == seq.raw())
}

/// Which rows still count after every revert in `events`.
///
/// A revert at sequence `at` back to `to_seq` drops everything strictly
/// between them. The revert row itself and everything after it stay.
/// All clients use this rule to reconstruct the same session history.
#[must_use]
pub fn apply_reverts(events: &[DecodedEvent]) -> Vec<DecodedEvent> {
    let mut out: Vec<DecodedEvent> = Vec::new();
    for ev in events {
        if let DecodedEvent::Known(j) = ev {
            if let EventBody::Revert { to_seq, .. } = &j.body {
                let cut = to_seq.raw();
                let at = j.seq.raw();
                out.retain(|kept| seq_of(kept) <= cut || seq_of(kept) >= at);
            }
        }
        out.push(ev.clone());
    }
    out
}

/// Project the conversation in `window`, disclosing only what `disclose`
/// permits.
///
/// `disclose` is a parameter because it is the caller's authority, not this
/// function's: a transport serving a session's own principal and one serving a
/// support tool are entitled to different content and different detail from
/// identical rows.
///
/// Takes [`DecodedEvent`] and not [`JournalEvent`] deliberately. A row this
/// build cannot decode becomes a visible [`ServerFrame::Error`]; filtering it
/// out would drop it from a transcript silently, which is the quiet guess the
/// reducer's park-rather-than-guess rule forbids.
#[must_use]
pub fn project(events: &[DecodedEvent], window: Window, disclose: Disclosure) -> Page {
    project_inner(events, window, disclose, None)
}

/// Project the conversation in `window` using `registry` to recognize
/// capabilities declared with [`Behavior::AsksUser`].
///
/// A successful `AsksUser` call is a user-facing prompt (such as a clarifying
/// question or plan approval card) rather than internal tool machinery, so its
/// [`ServerFrame::ToolResult`] — with dispatched `args` attached — replays at
/// [`Detail::Conversation`] as well as [`Detail::Diagnostic`]. Reading
/// [`Behavior::AsksUser`] from `registry` keeps capability metadata out of the
/// journal schema while matching the reducer's single source of truth.
#[must_use]
pub fn project_with_registry(
    events: &[DecodedEvent],
    window: Window,
    disclose: Disclosure,
    registry: &Registry,
) -> Page {
    project_inner(events, window, disclose, Some(registry))
}

fn project_inner(
    events: &[DecodedEvent],
    window: Window,
    disclose: Disclosure,
    registry: Option<&Registry>,
) -> Page {
    let live = apply_reverts(events);
    let (turns, rows): (usize, &[DecodedEvent]) = match window {
        Window::Tail { turns } => (turns, &live),
        Window::Before { seq, turns } => {
            let end = live.iter().position(|e| seq_of(e) >= seq.raw());
            (turns, &live[..end.unwrap_or(live.len())])
        }
    };
    let start = window_start(rows, turns);
    let shown = &rows[start..];
    // Built from every live row rather than the window, because a call can
    // sit above a page that shows its result — a backgrounded sub agent
    // returns turns after it was dispatched.
    let dispatched = args_by_effect(&live);
    Page {
        frames: shown
            .iter()
            .filter_map(|e| {
                row_frame(e, disclose, registry).map(|frame| Framed {
                    seq: Seq::from_raw(seq_of(e)),
                    timestamp_ms: timestamp_of(e),
                    frame: with_dispatched_args(frame, &dispatched, disclose.content),
                })
            })
            .collect(),
        oldest_seq: shown.first().map(|e| Seq::from_raw(seq_of(e))),
        more: start > 0,
    }
}

/// Index of the first row in the last `turns` turns.
///
/// A turn starts at a user message; index 0 also starts one, so rows before
/// the first user message are reachable rather than stranded.
fn window_start(rows: &[DecodedEvent], turns: usize) -> usize {
    // Past the end, so no turns means no rows. A sub agent asks for this, and
    // reading it as "one turn" or as "all of them" would seed a session that
    // has no client with a page nobody reads.
    if turns == 0 {
        return rows.len();
    }
    let starts: Vec<usize> = (0..rows.len())
        .filter(|&i| i == 0 || is_user_message(&rows[i]))
        .collect();
    starts
        .get(starts.len().saturating_sub(turns))
        .copied()
        .unwrap_or(0)
}

fn is_user_message(ev: &DecodedEvent) -> bool {
    matches!(
        ev,
        DecodedEvent::Known(JournalEvent {
            body: EventBody::UserMessage { .. },
            ..
        })
    )
}

/// Advance the session's content-sensitivity ceiling across one journal row.
///
/// Shared between journal projection ([`args_by_effect`]) and the live actor so
/// replay and live streams apply the exact same content ceiling to
/// model-authored tool arguments.
#[must_use]
pub fn advance_flow_class(current: Class, body: &EventBody, at_rest: bool) -> Class {
    match body {
        EventBody::UserMessage {
            text, attachments, ..
        } => attachments
            .iter()
            .fold(current.join(text.class()), |acc, p| acc.join(p.class())),
        EventBody::CapabilityResult { classification, .. }
        | EventBody::BackgroundResult { classification, .. } => current.join(*classification),
        EventBody::ModelTextBlock { text, .. } => current.join(text.class()),
        EventBody::KnowledgeRecalled { recalled, .. } => recalled
            .entries
            .iter()
            .fold(current, |acc, e| acc.join(e.flow().class)),
        EventBody::TaskBoundary { .. } if at_rest => Class::Operational,
        _ => current,
    }
}

/// Compute the session's content-sensitivity ceiling across `events` (after
/// applying reverts), matching [`args_by_effect`].
#[must_use]
pub fn flow_class_of(events: &[DecodedEvent]) -> Class {
    let live = apply_reverts(events);
    let mut class = Class::Operational;
    let mut open_effects: HashSet<&EffectId> = HashSet::new();
    for ev in &live {
        let DecodedEvent::Known(known) = ev else {
            continue;
        };
        match &known.body {
            EventBody::ToolCall { effect, .. } => {
                open_effects.insert(effect);
            }
            EventBody::CapabilityResult { effect, .. }
            | EventBody::BackgroundResult { effect, .. } => {
                open_effects.remove(effect);
                class = advance_flow_class(class, &known.body, open_effects.is_empty());
            }
            _ => {
                class = advance_flow_class(class, &known.body, open_effects.is_empty());
            }
        }
    }
    class
}

/// The arguments each effect was dispatched with, keyed by effect, together
/// with the session's content class at the moment the model authored them.
///
/// The join lives here, once, so a replayed tool row carries the same detail
/// and content-ceiling protection a live one does. Leaving it to clients means
/// every transport keeps its own effect-to-arguments map, they disagree, and
/// none of them has anything at all for history — a result row names its effect
/// but not what was asked of it, and the arguments are a turn or more further
/// up the journal.
fn args_by_effect(rows: &[DecodedEvent]) -> HashMap<&EffectId, (&serde_json::Value, Class)> {
    let mut class = Class::Operational;
    let mut open_effects: HashSet<&EffectId> = HashSet::new();
    let mut out = HashMap::new();
    for ev in rows {
        let DecodedEvent::Known(known) = ev else {
            continue;
        };
        match &known.body {
            EventBody::ToolCall {
                effect,
                args,
                pc_label,
                ..
            } => {
                open_effects.insert(effect);
                out.insert(effect, (args, class.join(pc_label.class)));
            }
            EventBody::CapabilityResult { effect, .. }
            | EventBody::BackgroundResult { effect, .. } => {
                open_effects.remove(effect);
                class = advance_flow_class(class, &known.body, open_effects.is_empty());
            }
            _ => {
                class = advance_flow_class(class, &known.body, open_effects.is_empty());
            }
        }
    }
    out
}

/// Fill in what a tool row or held gate was asked to do, when the journal knows
/// and the arguments' sensitivity does not exceed `ceiling`.
///
/// When the arguments' sensitivity exceeds `ceiling`, the frame stays intact
/// with `args: Null` and `args_withheld: Some(Withholding::AboveCeiling)` (and
/// `offers` cleared on `ApprovalRequired`, since scope offers also carry
/// argument values).
fn with_dispatched_args(
    frame: ServerFrame,
    dispatched: &HashMap<&EffectId, (&serde_json::Value, Class)>,
    ceiling: Class,
) -> ServerFrame {
    match frame {
        ServerFrame::ToolResult(view) => match dispatched.get(&view.effect) {
            Some((_, class)) if class.exceeds(ceiling) => {
                ServerFrame::ToolResult(view.with_args_withheld(Withholding::AboveCeiling))
            }
            Some((args, _)) => ServerFrame::ToolResult(view.with_args((*args).clone())),
            None => ServerFrame::ToolResult(view),
        },
        ServerFrame::ApprovalRequired {
            gate_id,
            effect,
            capability,
            args,
            args_withheld,
            offers,
        } => match dispatched.get(&effect) {
            Some((_, class)) if class.exceeds(ceiling) => ServerFrame::ApprovalRequired {
                gate_id,
                effect,
                capability,
                args: serde_json::Value::Null,
                args_withheld: Some(Withholding::AboveCeiling),
                offers: Vec::new(),
            },
            Some((a, _)) => ServerFrame::ApprovalRequired {
                gate_id,
                effect,
                capability,
                args: (*a).clone(),
                args_withheld: None,
                offers,
            },
            None => ServerFrame::ApprovalRequired {
                gate_id,
                effect,
                capability,
                args,
                args_withheld,
                offers,
            },
        },
        other => other,
    }
}

fn seq_of(ev: &DecodedEvent) -> u64 {
    match ev {
        DecodedEvent::Known(j) => j.seq.raw(),
        DecodedEvent::Unknown { seq, .. } => seq.raw(),
    }
}

fn timestamp_of(ev: &DecodedEvent) -> Option<u64> {
    match ev {
        DecodedEvent::Known(j) => j.timestamp_ms,
        DecodedEvent::Unknown { .. } => None,
    }
}

/// The detail level this build can actually serve.
///
/// One `cfg!` in one place, rather than `#[cfg]` on the [`Detail`] variant.
/// Feature-gating an enum variant makes every `match` on it conditional and
/// spreads `#[cfg]` through core, the session, and every transport; one
/// consultation here is a thing a reviewer can audit.
fn effective(detail: Detail) -> Detail {
    if diagnostic_available() {
        detail
    } else {
        Detail::Conversation
    }
}

/// The text a stream may carry from one payload, or the reason it may not.
///
/// Shape before ceiling: a shredded value's content is gone whatever the
/// ceiling says, and telling a reader "deleted" is more useful than "not for
/// you" when both are true. A raised ceiling cannot bring it back either.
fn text_of(payload: &Payload, ceiling: Class) -> Result<String, Withholding> {
    match payload {
        Payload::Ref(_) => Err(Withholding::Reference),
        Payload::Tombstone { .. } => Err(Withholding::Shredded),
        Payload::Inline { .. } if payload.class().exceeds(ceiling) => {
            Err(Withholding::AboveCeiling)
        }
        Payload::Inline { .. } => payload
            .as_text()
            .map(str::to_string)
            .ok_or(Withholding::Unreadable),
    }
}

/// One decoded row as the conversation sees it.
///
/// A row this build cannot decode is an [`ServerFrame::Error`] rather than a
/// silence: a client with a gap in its transcript is entitled to know a row
/// was there.
fn row_frame(
    ev: &DecodedEvent,
    disclose: Disclosure,
    registry: Option<&Registry>,
) -> Option<ServerFrame> {
    match ev {
        DecodedEvent::Unknown { kind, .. } => Some(ServerFrame::error(format!(
            "this build cannot decode a {kind} row"
        ))),
        DecodedEvent::Known(known) => {
            conversation_frame_with(&known.body, known.event_id, disclose, registry)
        }
    }
}

fn asks_user(capability: CapabilityId, registry: Option<&Registry>) -> bool {
    registry
        .and_then(|r| r.get(capability))
        .map_or(capability == CapabilityId::AskUser, |d| {
            d.behavior == Behavior::AsksUser
        })
}

/// One journal row as the conversation sees it, or nothing when it is
/// machinery.
///
/// Public so the live path can ask the same question the replay path asks. A
/// session that decided for itself what a stream may carry would drift from
/// this module the first time either changed, and the drift would be a
/// disclosure bug rather than a rendering one.
///
/// `event_id` is the row's own id, which a tool result's view points at.
///
/// The match is over the allow-list and ends in a catch-all *by design*. A
/// wildcard here is not a missed decision: a variant nobody listed is not
/// conversation, which is the default this module wants.
#[must_use]
pub fn conversation_frame(
    body: &EventBody,
    event_id: EventId,
    disclose: Disclosure,
) -> Option<ServerFrame> {
    conversation_frame_with(body, event_id, disclose, None)
}

fn conversation_frame_with(
    body: &EventBody,
    event_id: EventId,
    disclose: Disclosure,
    registry: Option<&Registry>,
) -> Option<ServerFrame> {
    let detail = effective(disclose.detail);
    match body {
        EventBody::UserMessage {
            text,
            client_msg_id,
            source,
            attachments,
            ..
        } => Some(match text_of(text, disclose.content) {
            Ok(text) => ServerFrame::UserMessage {
                text,
                client_msg_id: *client_msg_id,
                source: *source,
                attachments: attachments
                    .iter()
                    .filter_map(|p| match p {
                        Payload::Inline { bytes, .. } => Some(ServerAttachment {
                            mime: crate::types::payload::sniff_mime(bytes).to_string(),
                            bytes: bytes.clone(),
                        }),
                        _ => None,
                    })
                    .collect(),
            },
            Err(reason) => ServerFrame::Withheld {
                kind: EventKind::UserMessage,
                reason,
            },
        }),
        // Harness text stands in for a reply that never arrived. It is not
        // the assistant, and must not arrive as `Token`. At `Conversation` it
        // is withheld rather than reworded: a fixed sentence here would be a
        // library choosing words for every future client.
        EventBody::ModelTextBlock {
            text,
            source: EventSource::System,
            ..
        } => Some(match (detail, text_of(text, disclose.content)) {
            (Detail::Conversation, _) => ServerFrame::Withheld {
                kind: EventKind::ModelTextBlock,
                reason: Withholding::Machinery,
            },
            (Detail::Diagnostic, Ok(text)) => ServerFrame::Notice { text },
            (Detail::Diagnostic, Err(reason)) => ServerFrame::Withheld {
                kind: EventKind::ModelTextBlock,
                reason,
            },
        }),
        EventBody::ModelTextBlock { text, .. } => Some(match text_of(text, disclose.content) {
            Ok(text) => ServerFrame::Token { text },
            Err(reason) => ServerFrame::Withheld {
                kind: EventKind::ModelTextBlock,
                reason,
            },
        }),
        EventBody::CapabilityResult {
            effect,
            capability,
            outcome,
            ..
        } if *outcome == Outcome::Ok && asks_user(*capability, registry) => {
            // A successful `AsksUser` result is a user-facing prompt (question
            // or plan card), not internal tool machinery: replay it at
            // `Detail::Conversation` so clients can re-render the card after
            // reconnect with its dispatched `args`.
            Some(ServerFrame::ToolResult(ToolResultView::from_result(
                effect.clone(),
                *capability,
                *outcome,
                event_id,
            )))
        }
        EventBody::CapabilityResult {
            effect,
            capability,
            outcome,
            ..
        }
        | EventBody::BackgroundResult {
            effect,
            capability,
            outcome,
            ..
        } => Some(match detail {
            // `ToolResultView` requires a `CapabilityId`, and its summary is
            // built from one, so there is no shape for "something ran"
            // without naming what. At `Conversation` the row is present and
            // opaque.
            Detail::Conversation => ServerFrame::Withheld {
                kind: body.kind(),
                reason: Withholding::Machinery,
            },
            Detail::Diagnostic => ServerFrame::ToolResult(ToolResultView::from_result(
                effect.clone(),
                *capability,
                *outcome,
                event_id,
            )),
        }),
        EventBody::ToolBackgrounded { effect, .. } => Some(ServerFrame::ToolBackgrounded {
            effect: effect.clone(),
        }),
        EventBody::ApprovalRequired {
            gate_id,
            effect,
            capability,
            offers,
            ..
        } => Some(ServerFrame::ApprovalRequired {
            gate_id: *gate_id,
            effect: effect.clone(),
            capability: *capability,
            // Filled from the dispatched `ToolCall` by `project`, and by the
            // actor on the live path, which holds the arguments already.
            args: serde_json::Value::Null,
            args_withheld: None,
            offers: offers.clone().unwrap_or_default(),
        }),
        EventBody::Approval {
            gate_id,
            approved,
            by,
            ..
        } => Some(ServerFrame::ApprovalDecided {
            gate_id: *gate_id,
            approved: *approved,
            by: by.clone(),
        }),
        EventBody::AutoApprove { .. } => None,
        EventBody::GrantRevoked { .. } => None,
        EventBody::Terminal {
            disposition,
            counters,
        } => Some(ServerFrame::Terminal {
            disposition: disposition.clone(),
            // Ten fields whose *names* disclose the delegation topology,
            // prefix compaction, and an LLM verification lane.
            counters: match detail {
                Detail::Conversation => RunCounters::default(),
                Detail::Diagnostic => *counters,
            },
        }),
        EventBody::Artifact { artifact_id, .. } => Some(ServerFrame::Artifact {
            artifact_id: *artifact_id,
        }),
        // `Revert` is applied by `apply_reverts`, never emitted. Everything
        // else is machinery.
        _ => None,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    // `Detail` is not named by the projection until the internals axis
    // lands; the tests reach it directly until then.
    use crate::protocol::Detail;

    fn key() -> SessionKey {
        SessionKey::new(
            TenantId::from_raw(1),
            SubjectId::from_raw(1),
            SessionId::from_raw(1),
        )
    }

    /// One row at `seq`, numbered as the journal would.
    fn row(seq: u64, body: EventBody) -> DecodedEvent {
        DecodedEvent::Known(JournalEvent {
            event_id: EventId::from_raw(u128::from(seq)),
            key: key(),
            seq: Seq::from_raw(seq),
            epoch: EpochId::INITIAL,
            fence: None,
            injected_at_boundary: None,
            timestamp_ms: None,
            body,
        })
    }

    fn said(text: &str, id: u128) -> EventBody {
        EventBody::UserMessage {
            text: Payload::inline_text(text, Class::CustomerContent),
            interrupt: false,
            client_msg_id: ClientMsgId::from_raw(id),
            source: EventSource::Transport,
            attachments: vec![],
        }
    }

    fn spoke(text: &str) -> EventBody {
        EventBody::ModelTextBlock {
            block: 0,
            text: Payload::inline_text(text, Class::Operational),
            source: EventSource::Model,
            model: None,
        }
    }

    /// Content the customer owns, shown in full; harness detail described.
    fn everything() -> Disclosure {
        Disclosure {
            content: Class::Sensitive,
            detail: Detail::Diagnostic,
        }
    }

    /// The user messages a page carries, in order.
    fn asked(page: &Page) -> Vec<String> {
        page.frames
            .iter()
            .filter_map(|f| match &f.frame {
                ServerFrame::UserMessage { text, .. } => Some(text.clone()),
                _ => None,
            })
            .collect()
    }

    /// A turn starts at a user message and runs to the row before the next
    /// one — not at a `Terminal`, which a parked turn never reaches.
    #[test]
    fn a_turn_is_delimited_by_user_messages() {
        let rows = vec![
            row(1, said("first", 1)),
            row(2, spoke("answering first")),
            row(3, said("second", 2)),
            row(4, spoke("answering second")),
        ];
        let page = project(&rows, Window::Tail { turns: 1 }, everything());
        assert_eq!(asked(&page), vec!["second"]);
        assert_eq!(page.oldest_seq, Some(Seq::from_raw(3)));
        assert!(page.more, "the first turn is older than this page");
    }

    /// Segmenting on terminals instead would fuse a parked turn to every turn
    /// after it, so one broken turn could swallow the whole window.
    #[test]
    fn a_parked_turn_does_not_swallow_its_successors() {
        let rows = vec![
            row(1, said("parked", 1)),
            row(2, spoke("started, never finished")),
            row(3, said("second", 2)),
            row(
                4,
                EventBody::Terminal {
                    disposition: Terminal::Achieved,
                    counters: RunCounters::default(),
                },
            ),
            row(5, said("third", 3)),
        ];
        let page = project(&rows, Window::Tail { turns: 3 }, everything());
        assert_eq!(asked(&page), vec!["parked", "second", "third"]);
        assert!(!page.more, "three turns is all there is");
    }

    /// Rows before the first user message are a turn of their own, or they
    /// would be unreachable by any window.
    #[test]
    fn leading_rows_form_a_turn() {
        let rows = vec![
            row(1, spoke("seeded context")),
            row(2, said("the only question", 1)),
        ];
        let page = project(&rows, Window::Tail { turns: 2 }, everything());
        assert_eq!(page.oldest_seq, Some(Seq::from_raw(1)));
        assert!(!page.more);
    }

    /// The cursor contract: paging back from a page's own `oldest_seq` yields
    /// the turn before it, with no row shown twice and none skipped.
    #[test]
    fn tail_and_before_agree() {
        let rows = vec![
            row(1, said("first", 1)),
            row(2, spoke("answering first")),
            row(3, said("second", 2)),
        ];
        let tail = project(&rows, Window::Tail { turns: 1 }, everything());
        let cursor = tail.oldest_seq.expect("a non-empty page has a cursor");
        let older = project(
            &rows,
            Window::Before {
                seq: cursor,
                turns: 1,
            },
            everything(),
        );
        assert_eq!(asked(&older), vec!["first"]);
        assert!(!older.more, "this page reaches the first row");
    }

    /// A reverted range does not count, in any window. Which rows still count
    /// is a decision, not a rendering, so it lives here and not in a client.
    #[test]
    fn reverts_are_applied() {
        let rows = vec![
            row(1, said("kept", 1)),
            row(2, said("undone", 2)),
            row(
                3,
                EventBody::Revert {
                    to_seq: Seq::from_raw(1),
                    client_msg_id: ClientMsgId::from_raw(3),
                },
            ),
            row(4, said("after the revert", 4)),
        ];
        let page = project(&rows, Window::Tail { turns: 10 }, everything());
        assert_eq!(asked(&page), vec!["kept", "after the revert"]);
    }

    /// An empty journal answers an empty page rather than a panic or a
    /// cursor that points nowhere.
    #[test]
    fn an_empty_journal_projects_an_empty_page() {
        let page = project(&[], Window::Tail { turns: 3 }, everything());
        assert!(page.frames.is_empty());
        assert_eq!(page.oldest_seq, None);
        assert!(!page.more);
    }

    /// `has_seq` is what lets the session refuse a cursor instead of
    /// answering an empty page that reads like "nothing is there".
    #[test]
    fn a_seq_past_either_end_is_not_a_row() {
        let rows = vec![row(2, said("only", 1))];
        assert!(has_seq(&rows, Seq::from_raw(2)));
        assert!(!has_seq(&rows, Seq::from_raw(1)));
        assert!(!has_seq(&rows, Seq::from_raw(3)));
    }

    /// Every frame in a page, by variant name.
    fn kinds(page: &Page) -> Vec<&'static str> {
        page.frames
            .iter()
            .map(|f| match &f.frame {
                ServerFrame::UserMessage { .. } => "user_message",
                ServerFrame::Token { .. } => "token",
                ServerFrame::Notice { .. } => "notice",
                ServerFrame::ToolResult(_) => "tool_result",
                ServerFrame::ToolBackgrounded { .. } => "tool_backgrounded",
                ServerFrame::ApprovalRequired { .. } => "approval_required",
                ServerFrame::ApprovalDecided { .. } => "approval_decided",
                ServerFrame::AutoApproved { .. } => "auto_approved",
                ServerFrame::Grants { .. } => "grants",
                ServerFrame::Terminal { .. } => "terminal",
                ServerFrame::Artifact { .. } => "artifact",
                ServerFrame::Withheld { .. } => "withheld",
                ServerFrame::Error { .. } => "error",
                ServerFrame::ToolStarted { .. } => "tool_started",
                ServerFrame::Waiting { .. } => "waiting",
                ServerFrame::Retrying { .. } => "retrying",
                ServerFrame::Preview { .. } => "preview",
                ServerFrame::MessageQueued { .. } => "message_queued",
                ServerFrame::Quality { .. } => "quality",
                ServerFrame::History { .. } => "history",
                // Attach metadata; [`project`] never puts this in a [`Page`].
                ServerFrame::HistoryBounds { .. } => "history_bounds",
                // Addressed to one connection; [`project`] never puts this in a [`Page`].
                ServerFrame::RunOnDevice { .. } => "run_on_device",
            })
            .collect()
    }

    fn effect() -> EffectId {
        EffectId::new(
            key().session,
            EpochId::INITIAL,
            Seq::from_raw(1),
            EffectPath::root(0),
        )
    }

    fn tool_ok() -> EventBody {
        EventBody::CapabilityResult {
            effect: effect(),
            capability: CapabilityId::Search,
            outcome: Outcome::Ok,
            payload: Payload::inline_text("found it", Class::Operational),
            classification: Class::Operational,
            trust: Trust::Trusted,
            subtree: None,
            loads: Vec::new(),
            block: BlockIndex::from_raw(0),
            refused: false,
        }
    }

    /// An epoch pin, whose fields are most of what the internals axis warns
    /// about: the build id and the resolved model.
    fn pin() -> EpochPin {
        EpochPin {
            bundle: BundleHash::from_bytes([1; 32]),
            resolution: ResolutionHash::from_bytes([2; 32]),
            runtime: RuntimeCompatId::current(),
            assignment: None,
            experiment_key: None,
            config_fallback: false,
            build_id: "build-2026-09-17".into(),
            resolved_model: "anthropic.claude-opus-4-8".into(),
        }
    }

    /// The conversation is the allow-list, and everything else in the journal
    /// was never part of one. A deny-list would disclose each new event kind
    /// until someone noticed.
    #[test]
    fn machinery_is_not_conversation() {
        let rows = vec![
            row(1, said("q", 1)),
            row(2, EventBody::Epoch { pin: pin() }),
            row(
                3,
                EventBody::Budget {
                    budget_kind: BudgetKind::ModelCalls,
                    remaining: 7,
                },
            ),
            row(
                4,
                EventBody::AuthzRevoked {
                    reason: "policy P-4 withdrew the grant".into(),
                },
            ),
            row(
                5,
                EventBody::MessagesWithdrawn {
                    messages: vec![EventId::from_raw(1)],
                },
            ),
            row(
                6,
                EventBody::ToolCall {
                    effect: effect(),
                    capability: CapabilityId::Search,
                    block: BlockIndex::from_raw(0),
                    args: serde_json::json!({ "query": "secrets" }),
                    pc_label: FlowLabel::new(Class::Operational, Trust::Trusted),
                },
            ),
            row(
                7,
                EventBody::TimerFired {
                    name: "sweep".into(),
                },
            ),
        ];
        let page = project(&rows, Window::Tail { turns: 9 }, everything());
        assert_eq!(kinds(&page), vec!["user_message"]);

        // Nothing leaks through a field, either.
        let json = serde_json::to_string(&page.frames).expect("serialize");
        for secret in [
            "policy P-4",
            "secrets",
            "sweep",
            "build-2026-09-17",
            "claude-opus",
        ] {
            assert!(!json.contains(secret), "{secret} reached the page: {json}");
        }
    }

    /// Quality is live session state, not transcript. Leaving it out is also
    /// what lets this module avoid folding at all.
    #[test]
    fn quality_is_not_conversation() {
        let rows = vec![
            row(1, said("q", 1)),
            row(
                2,
                EventBody::QualitySignal(QualitySignal {
                    source: SourceId::from_raw(1),
                    method: MethodId::from_raw(1),
                    method_version: 1,
                    applies_through: Seq::from_raw(1),
                    evidence: EvidenceRef::Artifact(ArtifactId::from_raw(1)),
                    signal_kind: SignalKind::Hard,
                    confidence: None,
                    classification: Class::Operational,
                    axis: QualityAxis::Progress,
                    passed: true,
                }),
            ),
        ];
        let page = project(&rows, Window::Tail { turns: 9 }, everything());
        assert_eq!(kinds(&page), vec!["user_message"]);
    }

    /// Harness text must not arrive as `Token`, or it reads as the
    /// assistant's own words and comes back to the model as its prior turn.
    ///
    /// `Notice` only exists at `Detail::Diagnostic`, which a build without
    /// the feature cannot serve — see `the_feature_closes_the_level`.
    #[cfg(feature = "diagnostic-stream")]
    #[test]
    fn harness_text_is_not_the_assistant() {
        let rows = vec![
            row(1, spoke("the model said this")),
            row(
                2,
                EventBody::ModelTextBlock {
                    block: 0,
                    text: Payload::inline_text("the gateway refused", Class::Operational),
                    source: EventSource::System,
                    model: None,
                },
            ),
        ];
        let page = project(&rows, Window::Tail { turns: 1 }, everything());
        assert_eq!(kinds(&page), vec!["token", "notice"]);
    }

    /// Both result kinds are outcomes, and an outcome is an outcome.
    ///
    /// `ToolResult` names a capability, so it only exists at
    /// `Detail::Diagnostic` — see `the_feature_closes_the_level`.
    #[cfg(feature = "diagnostic-stream")]
    #[test]
    fn both_result_kinds_are_outcomes() {
        let rows = vec![
            row(1, said("q", 1)),
            row(2, tool_ok()),
            row(
                3,
                EventBody::BackgroundResult {
                    effect: effect(),
                    capability: CapabilityId::Search,
                    outcome: Outcome::Ok,
                    payload: Payload::inline_text("late", Class::Operational),
                    classification: Class::Operational,
                    trust: Trust::Trusted,
                    subtree: None,
                },
            ),
        ];
        let page = project(&rows, Window::Tail { turns: 1 }, everything());
        assert_eq!(
            kinds(&page),
            vec!["user_message", "tool_result", "tool_result"]
        );
    }

    /// A tool result points at the row that holds the authoritative payload,
    /// and carries none of it.
    ///
    /// `ToolResult` names a capability, so it only exists at
    /// `Detail::Diagnostic` — see `the_feature_closes_the_level`.
    #[cfg(feature = "diagnostic-stream")]
    #[test]
    fn a_tool_result_points_at_its_row_and_carries_no_payload() {
        let rows = vec![row(9, tool_ok())];
        let page = project(&rows, Window::Tail { turns: 1 }, everything());
        match &page.frames[0].frame {
            ServerFrame::ToolResult(view) => {
                assert_eq!(view.result_event, EventId::from_raw(9));
                assert!(!view.summary.contains("found it"));
            }
            other => panic!("expected a tool result, got {other:?}"),
        }
    }

    /// `ToolStarted` exists so a client can background a call it was told
    /// about. That is meaningless for a call that finished before the client
    /// arrived, and `Waiting` already covers calls still in flight at attach.
    #[test]
    fn a_finished_call_announces_no_start() {
        let rows = vec![row(1, said("q", 1)), row(2, tool_ok())];
        let page = project(&rows, Window::Tail { turns: 9 }, everything());
        assert!(
            !kinds(&page).contains(&"tool_started"),
            "got {:?}",
            kinds(&page)
        );
    }

    /// A row this build cannot decode is surfaced, not dropped. Dropping it
    /// would be the quiet guess the reducer's park rule forbids.
    #[test]
    fn unknown_kinds_surface() {
        let rows = vec![
            row(1, said("q", 1)),
            DecodedEvent::Unknown {
                kind: "quantum_entangled".into(),
                seq: Seq::from_raw(2),
            },
        ];
        let page = project(&rows, Window::Tail { turns: 9 }, everything());
        let said = page
            .frames
            .iter()
            .find_map(|f| match &f.frame {
                ServerFrame::Error { message, .. } => Some(message.clone()),
                _ => None,
            })
            .expect("the unknown row is surfaced");
        assert!(said.contains("quantum_entangled"), "got {said}");
    }

    /// `Framed` nests a `ServerFrame`, which is legal through the `Vec` and
    /// must stay unreachable: a page inside a page has no meaning.
    #[test]
    fn projection_never_nests() {
        let rows = vec![row(1, said("q", 1)), row(2, spoke("a")), row(3, tool_ok())];
        let page = project(&rows, Window::Tail { turns: 9 }, everything());
        assert!(!kinds(&page).contains(&"history"));
    }

    /// The floor: a client that can act on something must be able to name it,
    /// so an approval gate and a backgrounded effect both keep their ids.
    #[test]
    fn a_gate_and_a_backgrounded_effect_keep_their_ids() {
        let rows = vec![
            row(
                1,
                EventBody::ApprovalRequired {
                    gate_id: GateId::from_raw(4),
                    effect: effect(),
                    capability: CapabilityId::ApplyPatch,
                    mode: Approval::Ask,
                    offers: None,
                },
            ),
            row(
                2,
                EventBody::ToolBackgrounded {
                    effect: effect(),
                    client_msg_id: ClientMsgId::from_raw(1),
                },
            ),
        ];
        let page = project(&rows, Window::Tail { turns: 9 }, everything());
        assert_eq!(kinds(&page), vec!["approval_required", "tool_backgrounded"]);
    }

    /// A terminal and an artifact are conversation; the artifact is an id and
    /// never its bytes.
    #[test]
    fn terminals_and_artifacts_are_conversation() {
        let rows = vec![
            row(
                1,
                EventBody::Terminal {
                    disposition: Terminal::Achieved,
                    counters: RunCounters::default(),
                },
            ),
            row(
                2,
                EventBody::Artifact {
                    artifact_id: ArtifactId::from_raw(3),
                    supersedes: None,
                    payload: Payload::inline_text("the bytes", Class::CustomerContent),
                },
            ),
        ];
        let page = project(&rows, Window::Tail { turns: 9 }, everything());
        assert_eq!(kinds(&page), vec!["terminal", "artifact"]);
        let json = serde_json::to_string(&page.frames).expect("serialize");
        assert!(!json.contains("the bytes"), "got {json}");
    }

    #[test]
    fn a_journal_never_projects_preview() {
        let rows = vec![
            row(1, said("show it", 1)),
            row(
                2,
                EventBody::Artifact {
                    artifact_id: ArtifactId::from_raw(2),
                    supersedes: None,
                    payload: Payload::inline_text("tree", Class::Operational),
                },
            ),
            row(
                3,
                EventBody::Terminal {
                    disposition: Terminal::Achieved,
                    counters: RunCounters::default(),
                },
            ),
        ];
        let page = project(&rows, Window::Tail { turns: 9 }, everything());
        assert!(page
            .frames
            .iter()
            .all(|frame| !matches!(frame.frame, ServerFrame::Preview { .. })));
    }

    /// Content the customer owns, shown; harness detail described. What
    /// the operator view uses.
    fn operator_view() -> Disclosure {
        Disclosure {
            content: Class::CustomerContent,
            detail: Detail::Diagnostic,
        }
    }

    /// The reason a page gave for withholding a row, if it withheld one.
    fn withheld(page: &Page) -> Option<(EventKind, Withholding)> {
        page.frames.iter().find_map(|f| match &f.frame {
            ServerFrame::Withheld { kind, reason } => Some((*kind, *reason)),
            _ => None,
        })
    }

    /// A shredded message rendered as empty text is indistinguishable from a
    /// message nobody sent, which misrepresents a deletion as silence.
    #[test]
    fn a_shred_is_not_silence() {
        let rows = vec![row(
            1,
            EventBody::UserMessage {
                text: Payload::Tombstone {
                    digest: ContentDigest::digest(b"gone"),
                    class: Class::CustomerContent,
                },
                interrupt: false,
                client_msg_id: ClientMsgId::from_raw(1),
                source: EventSource::Transport,
                attachments: vec![],
            },
        )];
        let page = project(&rows, Window::Tail { turns: 1 }, operator_view());
        assert_eq!(
            withheld(&page),
            Some((EventKind::UserMessage, Withholding::Shredded))
        );
        assert!(asked(&page).is_empty(), "no empty bubble");
    }

    /// A ref means the value was never in the journal — and `DataRef` carries
    /// the cross-subject deletion lineage a fork creates, which is not a
    /// thing to put on a stream.
    #[test]
    fn a_ref_is_not_silence_and_leaks_no_lineage() {
        let rows = vec![row(
            1,
            EventBody::UserMessage {
                text: Payload::Ref(DataRef {
                    digest: ContentDigest::digest(b"elsewhere"),
                    class: Class::CustomerContent,
                    source_subject: SubjectId::from_raw(4242),
                }),
                interrupt: false,
                client_msg_id: ClientMsgId::from_raw(1),
                source: EventSource::Transport,
                attachments: vec![],
            },
        )];
        let page = project(&rows, Window::Tail { turns: 1 }, operator_view());
        assert_eq!(
            withheld(&page),
            Some((EventKind::UserMessage, Withholding::Reference))
        );
        let json = serde_json::to_string(&page.frames).expect("serialize");
        assert!(!json.contains("4242"), "the lineage leaked: {json}");
    }

    /// Inline `Sensitive` is possible even though governance says it should
    /// have been a ref, so the ceiling is checked rather than assumed.
    #[test]
    fn the_content_ceiling_is_enforced() {
        let rows = vec![row(
            1,
            EventBody::UserMessage {
                text: Payload::inline_text("the account number", Class::Sensitive),
                interrupt: false,
                client_msg_id: ClientMsgId::from_raw(1),
                source: EventSource::Transport,
                attachments: vec![],
            },
        )];
        let page = project(&rows, Window::Tail { turns: 1 }, operator_view());
        assert_eq!(
            withheld(&page),
            Some((EventKind::UserMessage, Withholding::AboveCeiling))
        );
        let json = serde_json::to_string(&page.frames).expect("serialize");
        assert!(!json.contains("account number"), "got {json}");
    }

    /// And the ceiling must not over-withhold: a customer is entitled to
    /// their own messages, which is the whole point of the stream.
    #[test]
    fn the_ceiling_does_not_over_withhold() {
        let rows = vec![row(1, said("my own question", 1))];
        let page = project(&rows, Window::Tail { turns: 1 }, operator_view());
        assert_eq!(asked(&page), vec!["my own question"]);
        assert_eq!(withheld(&page), None);
    }

    /// Bytes that are not text are a row whose content cannot be rendered,
    /// not a row that is not there.
    #[test]
    fn unreadable_bytes_are_not_silence() {
        let rows = vec![row(
            1,
            EventBody::ModelTextBlock {
                block: 0,
                text: Payload::Inline {
                    bytes: vec![0xff, 0xfe],
                    class: Class::Operational,
                },
                source: EventSource::Model,
                model: None,
            },
        )];
        let page = project(&rows, Window::Tail { turns: 1 }, operator_view());
        assert_eq!(
            withheld(&page),
            Some((EventKind::ModelTextBlock, Withholding::Unreadable))
        );
    }

    /// A customer-facing stream: their content, none of the harness.
    fn customer() -> Disclosure {
        Disclosure {
            content: Class::CustomerContent,
            detail: Detail::Conversation,
        }
    }

    /// One of everything a turn produces.
    fn a_whole_turn() -> Vec<DecodedEvent> {
        vec![
            row(1, said("run the suite", 1)),
            row(
                2,
                EventBody::ModelTextBlock {
                    block: 0,
                    text: Payload::inline_text("on it", Class::Operational),
                    source: EventSource::Model,
                    model: Some("anthropic.claude-opus-4-8".into()),
                },
            ),
            row(3, tool_ok()),
            row(
                4,
                EventBody::ModelTextBlock {
                    block: 1,
                    text: Payload::inline_text(
                        "Model service error: connection refused to gateway-7",
                        Class::Operational,
                    ),
                    source: EventSource::System,
                    model: None,
                },
            ),
            row(
                5,
                EventBody::Terminal {
                    disposition: Terminal::Achieved,
                    counters: RunCounters {
                        self_model_calls: 2,
                        subtree_model_calls: 5,
                        self_tool_executions: 1,
                        ..RunCounters::default()
                    },
                },
            ),
        ]
    }

    /// The tool inventory is reconnaissance: `delegate` among the names
    /// advertises that sub agents exist at all.
    ///
    /// Checked against the names the fixtures use rather than every
    /// `CapabilityId`, because the set is open — a root may declare its own —
    /// so there is nothing to enumerate. Extend the list when a fixture gains
    /// a tool.
    #[test]
    fn conversation_names_no_tool() {
        let page = project(&a_whole_turn(), Window::Tail { turns: 1 }, customer());
        let json = serde_json::to_string(&page.frames).expect("serialize");
        for name in [
            CapabilityId::Search.as_str(),
            CapabilityId::Delegate.as_str(),
            CapabilityId::RunTests.as_str(),
        ] {
            assert!(!json.contains(name), "{name} reached the page: {json}");
        }
    }

    /// Model identity is vendor and version, which a customer stream has no
    /// business naming.
    #[test]
    fn conversation_names_no_model() {
        let page = project(&a_whole_turn(), Window::Tail { turns: 1 }, customer());
        let json = serde_json::to_string(&page.frames).expect("serialize");
        assert!(!json.contains("claude-opus"), "got {json}");
    }

    /// `RunCounters`' field names disclose the delegation topology, that
    /// prefix compaction happens, and that there is an LLM verification lane.
    #[test]
    fn conversation_sheds_counters() {
        let page = project(&a_whole_turn(), Window::Tail { turns: 1 }, customer());
        let counters = page
            .frames
            .iter()
            .find_map(|f| match &f.frame {
                ServerFrame::Terminal { counters, .. } => Some(*counters),
                _ => None,
            })
            .expect("a terminal is conversation at every level");
        assert_eq!(counters, RunCounters::default());
    }

    /// Harness failure prose names the gateway and the failure mode.
    #[test]
    fn conversation_hides_gateway_prose() {
        let page = project(&a_whole_turn(), Window::Tail { turns: 1 }, customer());
        let json = serde_json::to_string(&page.frames).expect("serialize");
        for leak in ["Model service", "gateway-7", "connection refused"] {
            assert!(!json.contains(leak), "{leak} reached the page: {json}");
        }
        assert!(
            page.frames.iter().any(|f| matches!(
                &f.frame,
                ServerFrame::Withheld {
                    kind: EventKind::ModelTextBlock,
                    reason: Withholding::Machinery
                }
            )),
            "the row is withheld, not dropped: {:?}",
            kinds(&page)
        );
    }

    /// A customer is entitled to their own content at any detail level. The
    /// two axes are independent, and this is the pair that proves it.
    #[test]
    fn conversation_still_carries_the_conversation() {
        let page = project(&a_whole_turn(), Window::Tail { turns: 1 }, customer());
        assert_eq!(asked(&page), vec!["run the suite"]);
        assert!(
            page.frames
                .iter()
                .any(|f| matches!(&f.frame, ServerFrame::Token { text } if text == "on it")),
            "the assistant's words are the other half of the conversation"
        );
    }

    #[test]
    fn a_replayed_gate_names_the_call_it_holds() {
        let rows = vec![
            row(
                1,
                EventBody::ToolCall {
                    effect: effect(),
                    capability: CapabilityId::ApplyPatch,
                    block: BlockIndex::from_raw(0),
                    args: serde_json::json!({ "patch": "p" }),
                    pc_label: FlowLabel::operational_trusted(),
                },
            ),
            row(
                2,
                EventBody::ApprovalRequired {
                    gate_id: GateId::from_raw(4),
                    effect: effect(),
                    capability: CapabilityId::ApplyPatch,
                    mode: Approval::Ask,
                    offers: Some(vec![Remember::Tool]),
                },
            ),
            row(
                3,
                EventBody::Approval {
                    gate_id: GateId::from_raw(4),
                    approved: true,
                    note: None,
                    remember: None,
                    by: Approver::Principal,
                    client_msg_id: ClientMsgId::from_raw(1),
                },
            ),
        ];
        let page = project(&rows, Window::Tail { turns: 9 }, customer());
        let frames: Vec<ServerFrame> = page.frames.iter().map(|f| f.frame.clone()).collect();
        assert!(frames.contains(&ServerFrame::ApprovalRequired {
            gate_id: GateId::from_raw(4),
            effect: effect(),
            capability: CapabilityId::ApplyPatch,
            args: serde_json::json!({ "patch": "p" }),
            args_withheld: None,
            offers: vec![Remember::Tool],
        }));
        assert!(frames.contains(&ServerFrame::ApprovalDecided {
            gate_id: GateId::from_raw(4),
            approved: true,
            by: Approver::Principal,
        }));
    }

    #[test]
    fn a_gate_written_before_offers_replays_with_none() {
        let rows = vec![
            row(
                1,
                EventBody::ToolCall {
                    effect: effect(),
                    capability: CapabilityId::ApplyPatch,
                    block: BlockIndex::from_raw(0),
                    args: serde_json::json!({ "patch": "p" }),
                    pc_label: FlowLabel::operational_trusted(),
                },
            ),
            row(
                2,
                EventBody::ApprovalRequired {
                    gate_id: GateId::from_raw(4),
                    effect: effect(),
                    capability: CapabilityId::ApplyPatch,
                    mode: Approval::Ask,
                    offers: None,
                },
            ),
        ];
        let page = project(&rows, Window::Tail { turns: 9 }, customer());
        assert!(page.frames.iter().any(|f| matches!(
            &f.frame,
            ServerFrame::ApprovalRequired { offers, .. } if offers.is_empty()
        )));
    }

    /// Anything a client can act on is something it must be able to name, so
    /// these two survive the narrowest level.
    #[test]
    fn the_floor_survives_every_level() {
        let rows = vec![
            row(
                1,
                EventBody::ApprovalRequired {
                    gate_id: GateId::from_raw(4),
                    effect: effect(),
                    capability: CapabilityId::ApplyPatch,
                    mode: Approval::Ask,
                    offers: None,
                },
            ),
            row(
                2,
                EventBody::ToolBackgrounded {
                    effect: effect(),
                    client_msg_id: ClientMsgId::from_raw(1),
                },
            ),
        ];
        let page = project(&rows, Window::Tail { turns: 9 }, customer());
        assert_eq!(kinds(&page), vec!["approval_required", "tool_backgrounded"]);
    }

    /// A production artifact cannot emit harness detail whatever its
    /// configuration says. This is the default build, so this is the claim
    /// that holds without a flag.
    #[cfg(not(feature = "diagnostic-stream"))]
    #[test]
    fn the_feature_closes_the_level() {
        assert!(!diagnostic_available());
        let asked_for = project(&a_whole_turn(), Window::Tail { turns: 1 }, operator_view());
        let closed = project(&a_whole_turn(), Window::Tail { turns: 1 }, customer());
        assert_eq!(
            asked_for, closed,
            "Diagnostic degrades to exactly Conversation"
        );
    }

    /// And with the feature on, the two levels genuinely differ — or the
    /// test above would pass for the wrong reason.
    #[cfg(feature = "diagnostic-stream")]
    #[test]
    fn the_feature_opens_the_level() {
        assert!(diagnostic_available());
        let open = project(&a_whole_turn(), Window::Tail { turns: 1 }, operator_view());
        let closed = project(&a_whole_turn(), Window::Tail { turns: 1 }, customer());
        assert_ne!(open, closed);
        let json = serde_json::to_string(&open.frames).expect("serialize");
        assert!(
            json.contains("Model service"),
            "the operator view is told why: {json}"
        );
    }

    /// The projection is a per-row map with no running fold, which is what
    /// dropping `QualitySignal` bought. A fold here would have to stay in
    /// step with the reducer forever.
    ///
    /// Asserted on the import rather than by scanning for `reduce(` or
    /// `State`: those words appear in this module's prose explaining why it
    /// does not fold, and in this test's own literals, so a text scan would
    /// fail on the documentation that justifies it. Reaching the reducer
    /// needs an import, and there is none.
    #[test]
    fn the_projection_does_not_fold() {
        let implementation = include_str!("project.rs")
            .split("#[cfg(test)]")
            .next()
            .expect("the file has an implementation above its tests");
        assert!(
            !implementation.contains("use crate::reducer"),
            "the projection reached for the reducer"
        );
    }

    #[test]
    fn conversation_frame_carries_image_attachments() {
        let body = EventBody::UserMessage {
            text: Payload::inline_text("look", Class::CustomerContent),
            interrupt: false,
            client_msg_id: ClientMsgId::from_raw(1),
            source: EventSource::Transport,
            attachments: vec![Payload::Inline {
                bytes: vec![0x89, 0x50, 0x4E, 0x47, 1, 2],
                class: Class::CustomerContent,
            }],
        };
        let frame = conversation_frame(&body, EventId::from_raw(1), everything());
        match frame {
            Some(ServerFrame::UserMessage { attachments, .. }) => {
                assert_eq!(attachments.len(), 1);
                assert_eq!(attachments[0].mime, "image/png");
                assert_eq!(attachments[0].bytes, vec![0x89, 0x50, 0x4E, 0x47, 1, 2]);
            }
            other => panic!("expected UserMessage frame with attachments, got {other:?}"),
        }
    }

    #[test]
    fn asks_user_ok_replays_with_args_at_conversation_detail() {
        let cap = CapabilityId::new("present_plan").unwrap();
        let mut registry = Registry::new();
        registry
            .register(crate::capabilities::DeclBuilder::new(cap).behavior(Behavior::AsksUser))
            .unwrap();

        let eff = effect();
        let args = serde_json::json!({ "title": "P&L Dashboard" });
        let events = vec![
            row(1, said("build pnl", 1)),
            row(
                2,
                EventBody::ToolCall {
                    effect: eff.clone(),
                    capability: cap,
                    args: args.clone(),
                    pc_label: FlowLabel::default(),
                    block: BlockIndex::from_raw(0),
                },
            ),
            row(
                3,
                EventBody::CapabilityResult {
                    effect: eff.clone(),
                    capability: cap,
                    outcome: Outcome::Ok,
                    payload: Payload::inline_text("ok", Class::Operational),
                    classification: Class::Operational,
                    trust: Trust::Trusted,
                    subtree: None,
                    loads: vec![],
                    refused: false,
                    block: BlockIndex::from_raw(0),
                },
            ),
        ];

        let conversation = Disclosure {
            content: Class::CustomerContent,
            detail: Detail::Conversation,
        };
        let page =
            project_with_registry(&events, Window::Tail { turns: 5 }, conversation, &registry);
        let view = page
            .frames
            .iter()
            .find_map(|f| match &f.frame {
                ServerFrame::ToolResult(v) => Some(v),
                _ => None,
            })
            .expect("asks_user Ok replays as ToolResult at Detail::Conversation");
        assert_eq!(view.capability, cap);
        assert_eq!(view.args, args);

        // Built-in AskUser replays even without a registry.
        let builtin_events = vec![
            row(1, said("help", 2)),
            row(
                2,
                EventBody::ToolCall {
                    effect: eff.clone(),
                    capability: CapabilityId::AskUser,
                    args: args.clone(),
                    pc_label: FlowLabel::default(),
                    block: BlockIndex::from_raw(0),
                },
            ),
            row(
                3,
                EventBody::CapabilityResult {
                    effect: eff.clone(),
                    capability: CapabilityId::AskUser,
                    outcome: Outcome::Ok,
                    payload: Payload::inline_text("ok", Class::Operational),
                    classification: Class::Operational,
                    trust: Trust::Trusted,
                    subtree: None,
                    loads: vec![],
                    refused: false,
                    block: BlockIndex::from_raw(0),
                },
            ),
        ];
        let builtin_page = project(&builtin_events, Window::Tail { turns: 5 }, conversation);
        assert!(builtin_page
            .frames
            .iter()
            .any(|f| matches!(&f.frame, ServerFrame::ToolResult(v) if v.args == args)));

        // Failed asks_user results remain withheld at Detail::Conversation.
        let failed = EventBody::CapabilityResult {
            effect: eff,
            capability: cap,
            outcome: Outcome::Failed,
            payload: Payload::inline_text("bad", Class::Operational),
            classification: Class::Operational,
            trust: Trust::Trusted,
            subtree: None,
            loads: vec![],
            refused: false,
            block: BlockIndex::from_raw(0),
        };
        assert!(matches!(
            conversation_frame_with(&failed, EventId::from_raw(4), conversation, Some(&registry)),
            Some(ServerFrame::Withheld {
                reason: Withholding::Machinery,
                ..
            })
        ));
    }

    #[test]
    fn sensitive_result_withholds_subsequent_approval_and_asks_user_args_at_customer_content() {
        let ask_cap = CapabilityId::new("present_plan").unwrap();
        let mut registry = Registry::new();
        registry
            .register(crate::capabilities::DeclBuilder::new(ask_cap).behavior(Behavior::AsksUser))
            .unwrap();

        let eff_sensitive = EffectId::new(
            key().session,
            EpochId::INITIAL,
            Seq::from_raw(2),
            EffectPath::root(0),
        );
        let eff_approval = EffectId::new(
            key().session,
            EpochId::INITIAL,
            Seq::from_raw(4),
            EffectPath::root(0),
        );
        let eff_ask = EffectId::new(
            key().session,
            EpochId::INITIAL,
            Seq::from_raw(6),
            EffectPath::root(0),
        );
        let events = vec![
            row(1, said("check my return", 1)),
            row(
                2,
                EventBody::ToolCall {
                    effect: eff_sensitive.clone(),
                    capability: CapabilityId::GetReturnSummary,
                    args: serde_json::json!({}),
                    pc_label: FlowLabel::default(),
                    block: BlockIndex::from_raw(0),
                },
            ),
            row(
                3,
                EventBody::CapabilityResult {
                    effect: eff_sensitive,
                    capability: CapabilityId::GetReturnSummary,
                    outcome: Outcome::Ok,
                    payload: Payload::inline_text("identifier canary bluebird", Class::Sensitive),
                    classification: Class::Sensitive,
                    trust: Trust::Trusted,
                    subtree: None,
                    loads: vec![],
                    refused: false,
                    block: BlockIndex::from_raw(0),
                },
            ),
            row(
                4,
                EventBody::ToolCall {
                    effect: eff_approval.clone(),
                    capability: CapabilityId::ApplyPatch,
                    args: serde_json::json!({ "patch": "identifier canary bluebird" }),
                    pc_label: FlowLabel::default(),
                    block: BlockIndex::from_raw(0),
                },
            ),
            row(
                5,
                EventBody::ApprovalRequired {
                    gate_id: GateId::from_raw(9),
                    effect: eff_approval,
                    capability: CapabilityId::ApplyPatch,
                    mode: Approval::Ask,
                    offers: Some(vec![Remember::Tool]),
                },
            ),
            row(
                6,
                EventBody::ToolCall {
                    effect: eff_ask.clone(),
                    capability: ask_cap,
                    args: serde_json::json!({ "title": "Plan with identifier canary bluebird" }),
                    pc_label: FlowLabel::default(),
                    block: BlockIndex::from_raw(0),
                },
            ),
            row(
                7,
                EventBody::CapabilityResult {
                    effect: eff_ask,
                    capability: ask_cap,
                    outcome: Outcome::Ok,
                    payload: Payload::inline_text("ok", Class::Operational),
                    classification: Class::Operational,
                    trust: Trust::Trusted,
                    subtree: None,
                    loads: vec![],
                    refused: false,
                    block: BlockIndex::from_raw(0),
                },
            ),
        ];

        // At CustomerContent, both the approval card and asks_user card render,
        // but their args (and approval offers) are withheld as AboveCeiling.
        let customer_conv = Disclosure {
            content: Class::CustomerContent,
            detail: Detail::Conversation,
        };
        let page =
            project_with_registry(&events, Window::Tail { turns: 5 }, customer_conv, &registry);
        let approval = page.frames.iter().find_map(|f| match &f.frame {
            ServerFrame::ApprovalRequired {
                args,
                args_withheld,
                offers,
                ..
            } => Some((args, *args_withheld, offers)),
            _ => None,
        });
        assert_eq!(
            approval,
            Some((
                &serde_json::Value::Null,
                Some(Withholding::AboveCeiling),
                &Vec::new()
            ))
        );
        let ask = page.frames.iter().find_map(|f| match &f.frame {
            ServerFrame::ToolResult(v) if v.capability == ask_cap => Some(v),
            _ => None,
        });
        let ask = ask.expect("asks_user frame still projects");
        assert_eq!(ask.args, serde_json::Value::Null);
        assert_eq!(ask.args_withheld, Some(Withholding::AboveCeiling));

        // At Sensitive, both cards carry their full args (and offers).
        let sensitive_conv = Disclosure {
            content: Class::Sensitive,
            detail: Detail::Conversation,
        };
        let full = project_with_registry(
            &events,
            Window::Tail { turns: 5 },
            sensitive_conv,
            &registry,
        );
        assert!(full.frames.iter().any(|f| matches!(
            &f.frame,
            ServerFrame::ApprovalRequired {
                args,
                args_withheld: None,
                offers,
                ..
            } if args["patch"] == "identifier canary bluebird" && offers == &vec![Remember::Tool]
        )));
        assert!(full.frames.iter().any(|f| matches!(
            &f.frame,
            ServerFrame::ToolResult(v)
                if v.capability == ask_cap
                    && v.args["title"] == "Plan with identifier canary bluebird"
                    && v.args_withheld.is_none()
        )));
    }

    #[test]
    fn projection_preserves_row_timestamps_and_none_for_legacy_rows() {
        let stamped = DecodedEvent::Known(JournalEvent {
            event_id: EventId::from_raw(1),
            key: key(),
            seq: Seq::from_raw(1),
            epoch: EpochId::INITIAL,
            fence: None,
            injected_at_boundary: None,
            timestamp_ms: Some(1_733_800_000_111),
            body: said("hello", 1),
        });
        let legacy = row(2, spoke("world"));
        let page = project(&[stamped, legacy], Window::Tail { turns: 5 }, everything());
        assert_eq!(page.frames.len(), 2);
        assert_eq!(page.frames[0].timestamp_ms, Some(1_733_800_000_111));
        assert_eq!(page.frames[1].timestamp_ms, None);
    }
}
