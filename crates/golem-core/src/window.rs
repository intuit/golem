//! What of a long session the prompt carries verbatim, and what by reference.
//!
//! A session's prompt is a function of its journal. Rendering every row
//! verbatim grows it without bound; summarizing old rows with a model makes
//! it a function of that model's opinion, which replay cannot reproduce and
//! a poisoned tool result can steer. This does neither. Past a journaled
//! boundary, settled rows render as one-line references — `[r:41]
//! search_docs [40/0] → ok (3120 bytes)` — and the model reads any of them
//! back in full with `expand`. Nothing is rewritten, nothing is lost, and
//! the prefix up to the boundary stays byte-stable between compactions, so a
//! provider's prompt cache keeps hitting.
//!
//! # What never goes by reference
//!
//! - **What the user typed.** It is the task; a reference to it would make
//!   the model fetch its own instructions.
//! - **A call whose result is not settled at the boundary.** An outstanding
//!   call must stay visible as a call, or the model starts it again.
//! - **Anything after the boundary.** The tail is verbatim by definition.
//!
//! # Where the boundary goes
//!
//! [`boundary`] moves it when the rows that *could* go by reference but sit
//! after the current boundary exceed [`WindowLimits::max_verbatim_bytes`],
//! and places it so the newest [`WindowLimits::tail_bytes`] stay verbatim.
//! The gap between the two is hysteresis: after a move, the next one waits
//! until that much again has accumulated, so the prompt cache breaks once
//! per gap rather than on every turn.
//!
//! The boundary is journaled as
//! [`EventBody::Compaction`](crate::types::EventBody::Compaction), so
//! replay renders the prompt that was shown even if the limits have changed.

use std::collections::{BTreeSet, HashMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::model::effect_label;
use crate::types::knowledge::{EntryId, Recalled};
use crate::types::quality::QualitySnapshot;
use crate::types::{
    ArtifactId, CapabilityId, Class, EffectId, EventBody, EventId, EventSource, FlowLabel,
    JournalEvent, Outcome, Payload, Seq, Trust,
};

/// Default per-message ingress text bound (64 KiB).
pub const MAX_USER_MESSAGE_BYTES: usize = 64 * 1024;

/// When the boundary moves, how much stays verbatim, and how much the
/// reference and user-message sections may carry within a task.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowLimits {
    /// Move the boundary once this many bytes could go by reference.
    pub max_verbatim_bytes: usize,
    /// Keep at least the newest this-many bytes verbatim after a move.
    pub tail_bytes: usize,
    /// At most this many bytes of `[r:…]` reference lines within a task.
    /// Older lines collapse into one `[r:a..b]` range stub.
    pub max_reference_bytes: usize,
    /// At most this many bytes of verbatim `UserMessage` rows within a task,
    /// counted newest first (the newest user message is always kept verbatim
    /// up to [`MAX_USER_MESSAGE_BYTES`]).
    pub max_user_bytes: usize,
}

impl Default for WindowLimits {
    /// 64 KiB verbatim / 16 KiB tail / 16 KiB references / 32 KiB user text.
    fn default() -> Self {
        Self {
            max_verbatim_bytes: 64 * 1024,
            tail_bytes: 16 * 1024,
            max_reference_bytes: 16 * 1024,
            max_user_bytes: 32 * 1024,
        }
    }
}

/// The soft boundary in force: the newest `Compaction` row's `through`.
pub fn through(events: &[JournalEvent]) -> Option<Seq> {
    events.iter().rev().find_map(|e| match e.body {
        EventBody::Compaction { through } => Some(through),
        _ => None,
    })
}

/// The hard task boundary in force: the newest `TaskBoundary` row's `through`.
pub fn task_through(events: &[JournalEvent]) -> Option<Seq> {
    events.iter().rev().find_map(|e| match e.body {
        EventBody::TaskBoundary { through, .. } => Some(through),
        _ => None,
    })
}

/// Sequence number of the newest `TaskBoundary` event row itself, if any.
pub fn latest_task_boundary_seq(events: &[JournalEvent]) -> Option<Seq> {
    events.iter().rev().find_map(|e| match e.body {
        EventBody::TaskBoundary { .. } => Some(e.seq),
        _ => None,
    })
}

/// Active recall set for the current task.
///
/// When a `TaskBoundary` exists, only a `KnowledgeRecalled` row strictly after
/// that boundary counts (never falling back to a pre-boundary recall row).
/// Before any `TaskBoundary`, returns the newest `KnowledgeRecalled` row.
pub fn active_recalled(events: &[JournalEvent]) -> Option<&Recalled> {
    let min_seq = latest_task_boundary_seq(events);
    events.iter().rev().find_map(|e| {
        if min_seq.is_some_and(|tb| e.seq <= tb) {
            return None;
        }
        match &e.body {
            EventBody::KnowledgeRecalled { recalled, .. } => Some(recalled),
            _ => None,
        }
    })
}

/// Effective lower floor for rows that may render verbatim after any boundary.
pub fn effective_boundary(events: &[JournalEvent]) -> Option<Seq> {
    match (through(events), task_through(events)) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (a, b) => a.or(b),
    }
}

/// The effect of a call or result row.
fn effect_of(body: &EventBody) -> Option<&EffectId> {
    match body {
        EventBody::ToolCall { effect, .. }
        | EventBody::CapabilityResult { effect, .. }
        | EventBody::BackgroundResult { effect, .. } => Some(effect),
        _ => None,
    }
}

fn payload_bytes(p: &Payload) -> usize {
    p.as_text().map_or(0, str::len)
}

/// What a row costs verbatim, in bytes of prompt. Zero for rows the
/// transcript does not render.
pub fn size(event: &JournalEvent) -> usize {
    match &event.body {
        EventBody::UserMessage { text, .. } | EventBody::ModelTextBlock { text, .. } => {
            payload_bytes(text)
        }
        EventBody::ToolCall { args, .. } => args.to_string().len(),
        EventBody::CapabilityResult { payload, .. }
        | EventBody::BackgroundResult { payload, .. } => payload_bytes(payload),
        _ => 0,
    }
}

/// What a row costs verbatim in `events`, accounting for `expand` rendering
/// its target content rather than its short reference payload.
pub fn row_size(events: &[JournalEvent], event: &JournalEvent) -> usize {
    if let Some(exp) = expand_request(event) {
        let prefix_end = events
            .iter()
            .position(|e| e.seq >= event.seq)
            .unwrap_or(events.len());
        return render_expansion_len(&events[..prefix_end], &exp);
    }
    size(event)
}

/// Whether a row is of a kind that may ever go by reference.
fn evictable_kind(body: &EventBody) -> bool {
    matches!(
        body,
        EventBody::ModelTextBlock { .. }
            | EventBody::ToolCall { .. }
            | EventBody::CapabilityResult { .. }
            | EventBody::BackgroundResult { .. }
    )
}

/// The sequence numbers of every row that renders by reference under
/// `through` (strictly after any active `TaskBoundary`).
///
/// A call goes only with its result: both must be at or before the
/// boundary. A result goes whenever it is — its call, if there is one, is
/// earlier still — and is said on the call's line rather than its own.
pub fn evicted(events: &[JournalEvent], through: Option<Seq>) -> BTreeSet<Seq> {
    let Some(through) = through else {
        return BTreeSet::new();
    };
    let task_floor = task_through(events);
    let settled: HashSet<&EffectId> = events
        .iter()
        .filter(|e| task_floor.is_none_or(|t| e.seq > t) && e.seq <= through)
        .filter_map(|e| match &e.body {
            EventBody::CapabilityResult { effect, .. }
            | EventBody::BackgroundResult { effect, .. } => Some(effect),
            _ => None,
        })
        .collect();
    events
        .iter()
        .filter(|e| {
            task_floor.is_none_or(|t| e.seq > t) && e.seq <= through && evictable_kind(&e.body)
        })
        .filter(|e| match &e.body {
            EventBody::ToolCall { effect, .. } => settled.contains(effect),
            _ => true,
        })
        .map(|e| e.seq)
        .collect()
}

/// Older person-sent `UserMessage` rows (`EventSource::Transport`) that push
/// verbatim user text over `max_user_bytes` (counted newest first, always
/// keeping the newest non-withdrawn, non-gated person message verbatim).
///
/// Harness wake rows (`EventSource::System`, such as sub-agent questions and
/// quiet check-ins) stay verbatim and never displace a person's message.
/// Enforced independently of whether a `Compaction` boundary has fired so long
/// user-only conversations still stay within `max_user_bytes`.
pub fn evicted_users(
    events: &[JournalEvent],
    max_user_bytes: usize,
    withdrawn: &HashSet<EventId>,
    pending_gated: &[EventId],
) -> BTreeSet<Seq> {
    let task_floor = task_through(events);
    let mut kept_bytes = 0usize;
    let mut seen_newest = false;
    let mut out = BTreeSet::new();
    for e in events.iter().rev() {
        if task_floor.is_some_and(|t| e.seq <= t) {
            break;
        }
        let EventBody::UserMessage {
            source: EventSource::Transport,
            ..
        } = &e.body
        else {
            continue;
        };
        if withdrawn.contains(&e.event_id) || pending_gated.contains(&e.event_id) {
            continue;
        }
        let cost = size(e).min(MAX_USER_MESSAGE_BYTES);
        if !seen_newest {
            seen_newest = true;
            kept_bytes = kept_bytes.saturating_add(cost);
            continue;
        }
        if kept_bytes.saturating_add(cost) <= max_user_bytes {
            kept_bytes = kept_bytes.saturating_add(cost);
        } else {
            out.insert(e.seq);
        }
    }
    out
}

/// Middle-truncate an oversized legacy newest user message to fit `max_bytes`,
/// pointing the model at ranged `expand r:<seq>` to read the rest.
pub fn truncate_user_message(seq: Seq, text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_string();
    }
    let notice = format!(
        "\n\n[… {} bytes omitted; call expand with {{\"refs\": [\"r:{}\"], \"from_line\": …, \"lines\": …}} to read the full message …]\n\n",
        text.len(),
        seq.raw()
    );
    let budget = max_bytes.saturating_sub(notice.len());
    let head_budget = budget / 2;
    let tail_budget = budget.saturating_sub(head_budget);
    let head_end = floor_char_boundary(text, head_budget);
    let tail_start = ceil_char_boundary(text, text.len().saturating_sub(tail_budget));
    format!("{}{notice}{}", &text[..head_end], &text[tail_start..])
}

fn floor_char_boundary(s: &str, idx: usize) -> usize {
    let mut i = idx.min(s.len());
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

fn ceil_char_boundary(s: &str, idx: usize) -> usize {
    let mut i = idx.min(s.len());
    while i < s.len() && !s.is_char_boundary(i) {
        i += 1;
    }
    i
}

/// Cap a run of `(seq, rendered_reference_line)` entries so the joined text
/// (including any `[r:a..b]` omission stub) never exceeds `max_reference_bytes`.
pub fn cap_reference_lines(lines: &[(Seq, String)], max_reference_bytes: usize) -> Vec<String> {
    if lines.is_empty() || max_reference_bytes == 0 {
        return Vec::new();
    }
    let all_bytes: usize = lines
        .iter()
        .map(|l| l.1.len())
        .sum::<usize>()
        .saturating_add(lines.len().saturating_sub(1));
    if all_bytes <= max_reference_bytes {
        return lines.iter().map(|l| l.1.clone()).collect();
    }

    let make_stub = |omitted: usize, budget: usize| -> Option<String> {
        let first = lines[0].0.raw();
        let last = lines[omitted - 1].0.raw();
        let verbose = format!(
            "[r:{first}..{last}] — {omitted} earlier rows omitted from index (expand r:<seq> still reads any row)"
        );
        if verbose.len() <= budget {
            return Some(verbose);
        }
        let compact = format!("[r:{first}..{last}] ({omitted} omitted)");
        if compact.len() <= budget {
            return Some(compact);
        }
        let short = format!("[r:{first}..{last}]");
        if short.len() <= budget {
            return Some(short);
        }
        None
    };

    // Pick the longest suffix of `lines` whose total bytes + verbose stub +
    // newline fit inside `max_reference_bytes`. If even the newest reference
    // cannot fit alongside the verbose stub, retry with shorter stubs before
    // dropping the newest reference.
    let mut kept_rev: Vec<&(Seq, String)> = Vec::new();
    let mut suffix_bytes = 0usize;
    for (idx_from_back, item) in lines.iter().rev().enumerate() {
        let omitted = lines.len().saturating_sub(idx_from_back + 1);
        if omitted == 0 {
            break;
        }
        let next_suffix = suffix_bytes
            .saturating_add(item.1.len())
            .saturating_add(usize::from(!kept_rev.is_empty()));
        let first = lines[0].0.raw();
        let last = lines[omitted - 1].0.raw();
        let verbose = format!(
            "[r:{first}..{last}] — {omitted} earlier rows omitted from index (expand r:<seq> still reads any row)"
        );
        if verbose.len().saturating_add(1).saturating_add(next_suffix) > max_reference_bytes {
            break;
        }
        kept_rev.push(item);
        suffix_bytes = next_suffix;
    }
    if kept_rev.is_empty() && lines.len() > 1 {
        let newest = &lines[lines.len() - 1];
        let omitted = lines.len() - 1;
        let first = lines[0].0.raw();
        let last = lines[omitted - 1].0.raw();
        let min_stub = format!("[r:{first}..{last}]");
        if min_stub
            .len()
            .saturating_add(1)
            .saturating_add(newest.1.len())
            <= max_reference_bytes
        {
            kept_rev.push(newest);
            suffix_bytes = newest.1.len();
        }
    }

    let omitted = lines.len().saturating_sub(kept_rev.len());
    let stub_budget = if kept_rev.is_empty() {
        max_reference_bytes
    } else {
        max_reference_bytes.saturating_sub(suffix_bytes.saturating_add(1))
    };
    let mut out = Vec::with_capacity(kept_rev.len() + 1);
    if let Some(stub) = make_stub(omitted, stub_budget) {
        out.push(stub);
    }
    for item in kept_rev.into_iter().rev() {
        out.push(item.1.clone());
    }
    out
}

/// Where the boundary should move to now, if anywhere.
///
/// `None` while the rows that could go by reference after the current
/// boundary total at most [`WindowLimits::max_verbatim_bytes`]. Otherwise
/// the newest row that, with everything newer, no longer fits in
/// [`WindowLimits::tail_bytes`].
pub fn boundary(events: &[JournalEvent], limits: &WindowLimits) -> Option<Seq> {
    let current = effective_boundary(events);
    let after = |e: &&JournalEvent| current.is_none_or(|t| e.seq > t);
    let pending: usize = events
        .iter()
        .filter(after)
        .filter(|e| evictable_kind(&e.body))
        .map(|e| row_size(events, e))
        .sum();
    if pending <= limits.max_verbatim_bytes {
        return None;
    }
    let mut tail = 0usize;
    let mut kept_evictable = false;
    for e in events.iter().rev() {
        if current.is_some_and(|t| e.seq <= t) {
            break;
        }
        let sz = row_size(events, e);
        tail += sz;
        if tail > limits.tail_bytes {
            // An oversized ModelText (which the model already emitted) can move
            // by reference immediately; a freshly arrived CapabilityResult or
            // BackgroundResult stays verbatim until a newer evictable row lands
            // so the model always sees the result it just received.
            let oversized_model_text = !kept_evictable
                && matches!(e.body, EventBody::ModelTextBlock { .. })
                && sz > limits.tail_bytes;
            if kept_evictable || oversized_model_text {
                return current.is_none_or(|t| e.seq > t).then_some(e.seq);
            }
        }
        if evictable_kind(&e.body) {
            kept_evictable = true;
        }
    }
    None
}

/// Where `fold_context` called at `call_seq` moves the soft boundary: the row
/// immediately before the first block of the response that emitted `call_seq`.
///
/// Returns `None` when nothing new sits before that response past the active
/// boundary, so a second fold with nothing new writes no `Compaction` row.
pub fn fold_through(events: &[JournalEvent], call_seq: Seq) -> Option<Seq> {
    let call_idx = events.iter().position(|e| e.seq == call_seq)?;
    let mut curr_block = match &events[call_idx].body {
        EventBody::ToolCall { block, .. } => block.raw(),
        _ => return None,
    };
    let mut first_idx = call_idx;
    while first_idx > 0 && curr_block > 0 {
        let prev = &events[first_idx - 1];
        let prev_block = match &prev.body {
            EventBody::ModelTextBlock {
                block,
                source: EventSource::Model,
                ..
            } => Some(*block),
            EventBody::ToolCall { block, .. } => Some(block.raw()),
            _ => None,
        };
        if prev_block == Some(curr_block - 1) {
            first_idx -= 1;
            curr_block -= 1;
        } else {
            break;
        }
    }
    if first_idx == 0 {
        return None;
    }
    let candidate = events[first_idx - 1].seq;
    let current = effective_boundary(events);
    if current.is_some_and(|t| candidate <= t) {
        return None;
    }
    let before = evicted(events, through(events));
    let after = evicted(events, Some(candidate));
    if after.len() <= before.len() {
        return None;
    }
    Some(candidate)
}

/// Human-readable summary for a `fold_context` result row, computed from the
/// journal.
///
/// Associates only the `Compaction` row written immediately for this fold's
/// completion (stopping before any later turn/call), so a no-op fold never
/// claims rows folded by a subsequent `fold_context`.
pub fn render_fold_result(events: &[JournalEvent], fold_call_seq: Seq) -> String {
    let Some(call_idx) = events.iter().position(|e| e.seq == fold_call_seq) else {
        return "nothing was folded".to_string();
    };
    let prev_boundary = events[..call_idx].iter().rev().find_map(|e| match e.body {
        EventBody::Compaction { through } | EventBody::TaskBoundary { through, .. } => {
            Some(through)
        }
        _ => None,
    });
    // Locate this fold call's own CapabilityResult (when present) and inspect
    // only the Compaction immediately following it before any subsequent turn.
    let result_ev = events[call_idx + 1..].iter().enumerate().find(|(_, e)| {
        matches!(
            &e.body,
            EventBody::CapabilityResult {
                effect,
                capability: CapabilityId::FoldContext,
                ..
            } if effect.seq == fold_call_seq
        )
    });
    // Prefer the explicit `through` recorded in this fold's own CapabilityResult
    // JSON (written by the actor only after persisting the matching Compaction)
    // so automatic compactions are never attributed to a no-op fold. Fall back
    // to an immediately adjacent Compaction row for legacy journals that lack
    // the `through` field.
    let explicit_through = result_ev.and_then(|(_, ev)| match &ev.body {
        EventBody::CapabilityResult { payload, .. } => {
            let val: serde_json::Value = serde_json::from_str(payload.as_text()?).ok()?;
            val.get("through").map(|v| v.as_u64().map(Seq::from_raw))
        }
        _ => None,
    });
    let new_boundary = match explicit_through {
        Some(opt) => opt,
        None => {
            let search_start = match result_ev {
                Some((rel, _)) => call_idx + 1 + rel + 1,
                None => call_idx + 1,
            };
            match events.get(search_start).map(|e| &e.body) {
                Some(EventBody::Compaction { through })
                    if fold_through(&events[..search_start], fold_call_seq) == Some(*through) =>
                {
                    Some(*through)
                }
                _ => None,
            }
        }
    };
    let Some(through) = new_boundary else {
        return "nothing new to fold".to_string();
    };
    if prev_boundary.is_some_and(|p| through <= p) {
        return "nothing new to fold".to_string();
    }
    let newly_evicted = evicted(events, Some(through));
    let prev_evicted = evicted(events, prev_boundary);
    let mut rows = 0usize;
    let mut bytes = 0usize;
    for e in events {
        if newly_evicted.contains(&e.seq) && !prev_evicted.contains(&e.seq) {
            rows += 1;
            bytes += row_size(events, e);
        }
    }
    if rows == 0 {
        "nothing new to fold".to_string()
    } else {
        format!(
            "folded through r:{} ({rows} rows, {} now by reference; use expand to read any row back)",
            through.raw(),
            human_bytes(bytes)
        )
    }
}

fn human_bytes(n: usize) -> String {
    if n >= 1024 {
        #[allow(clippy::cast_precision_loss)]
        let kb = n as f64 / 1024.0;
        format!("{kb:.1} kB")
    } else {
        format!("{n} bytes")
    }
}

/// Evictable verbatim bytes after the active boundary, and total rendered
/// reference lines in the active task.
pub fn window_stats(events: &[JournalEvent]) -> (u64, u32) {
    let floor = effective_boundary(events);
    let verbatim: usize = events
        .iter()
        .filter(|e| floor.is_none_or(|t| e.seq > t) && evictable_kind(&e.body))
        .map(|e| row_size(events, e))
        .sum();
    let evicted_set = evicted(events, through(events));
    let res = results(events);
    let has_call: HashSet<EffectId> = events
        .iter()
        .filter_map(|e| match &e.body {
            EventBody::ToolCall { effect, .. } => Some(effect.clone()),
            _ => None,
        })
        .collect();
    let refs = events
        .iter()
        .filter(|e| evicted_set.contains(&e.seq) && reference(e, &res, &has_call).is_some())
        .count();
    (
        u64::try_from(verbatim).unwrap_or(u64::MAX),
        u32::try_from(refs).unwrap_or(u32::MAX),
    )
}

/// Build a [`EventBody::ContextStatus`] row from the current reducer state and
/// journal.
pub fn status(
    artifact: Option<ArtifactId>,
    quality: QualitySnapshot,
    events: &[JournalEvent],
) -> EventBody {
    let (verbatim_bytes, references) = window_stats(events);
    EventBody::ContextStatus {
        artifact,
        quality,
        verbatim_bytes,
        references,
    }
}

fn quarter(bytes: u64, max_verbatim_bytes: usize) -> u64 {
    let denom = u64::try_from(max_verbatim_bytes.max(1)).unwrap_or(u64::MAX);
    bytes.saturating_mul(4) / denom
}

/// Whether a new `ContextStatus` row should be journaled before the next model
/// call.
///
/// Compares only against the newest **visible** `ContextStatus` row strictly
/// after `max(task_through, through)` — so rows hidden by a `TaskBoundary` or
/// `Compaction` are ignored and the first call after either boundary always
/// gets a fresh status row.
pub fn status_due(
    events: &[JournalEvent],
    artifact: Option<&ArtifactId>,
    quality: &QualitySnapshot,
    limits: &WindowLimits,
) -> bool {
    let visible_after = effective_boundary(events);
    let newest_visible = events.iter().rev().find_map(|e| {
        if visible_after.is_some_and(|t| e.seq <= t) {
            return None;
        }
        match &e.body {
            EventBody::ContextStatus {
                artifact: a,
                quality: q,
                verbatim_bytes,
                ..
            } => Some((a.as_ref(), q, *verbatim_bytes)),
            _ => None,
        }
    });
    let Some((prev_artifact, prev_quality, prev_verbatim)) = newest_visible else {
        return true;
    };
    if prev_artifact != artifact {
        return true;
    }
    if prev_quality.correctness != quality.correctness
        || prev_quality.safety != quality.safety
        || prev_quality.latency != quality.latency
        || prev_quality.budget != quality.budget
    {
        return true;
    }
    let (now_verbatim, _) = window_stats(events);
    quarter(now_verbatim, limits.max_verbatim_bytes)
        != quarter(prev_verbatim, limits.max_verbatim_bytes)
}

/// Render a [`EventBody::ContextStatus`] row into the status line shown to the
/// model.
pub fn render_status(
    artifact: Option<&ArtifactId>,
    quality: &QualitySnapshot,
    verbatim_bytes: u64,
    references: u32,
    boundary_seq: Option<Seq>,
    limits: Option<&WindowLimits>,
) -> String {
    let mut parts = Vec::new();
    if let Some(a) = artifact {
        parts.push(format!("artifact {:x} current", a.raw()));
    }
    if quality.through.raw() > 0 {
        parts.push(format!(
            "correctness {:?}, safety {:?}, latency {:?}, budget {:?}",
            quality.correctness, quality.safety, quality.latency, quality.budget
        ));
    }
    let vb = usize::try_from(verbatim_bytes).unwrap_or(usize::MAX);
    let mut ctx = match boundary_seq {
        Some(b) => format!(
            "{} verbatim since r:{}, {references} by reference",
            human_bytes(vb),
            b.raw()
        ),
        None => format!("{} verbatim, {references} by reference", human_bytes(vb)),
    };
    if let Some(l) = limits {
        ctx.push_str(&format!(
            "; at {} the harness folds for you and keeps the newest {}",
            human_bytes(l.max_verbatim_bytes),
            human_bytes(l.tail_bytes)
        ));
    }
    parts.push(ctx);
    format!("(status: {})", parts.join(" · "))
}

/// Results by effect, for pairing a call with what answered it.
pub fn results(events: &[JournalEvent]) -> HashMap<EffectId, &JournalEvent> {
    events
        .iter()
        .filter(|e| {
            matches!(
                e.body,
                EventBody::CapabilityResult { .. } | EventBody::BackgroundResult { .. }
            )
        })
        .filter_map(|e| Some((effect_of(&e.body)?.clone(), e)))
        .collect()
}

fn outcome_word(outcome: Outcome) -> &'static str {
    match outcome {
        Outcome::Ok => "ok",
        Outcome::Failed => "failed",
        Outcome::Conflict => "conflict",
        Outcome::Pending => "pending",
    }
}

/// What a call was asked, cut to fit a reference line.
///
/// Shortest value first, so the arguments that identify a call — a path, a
/// model, a ref — come before the ones that carry its content, and each is
/// cut at [`ARG_CHARS`]. Keeping a path visible helps distinguish several
/// settled calls to the same tool.
fn arg_clause(args: &serde_json::Value) -> Option<String> {
    let serde_json::Value::Object(map) = args else {
        return None;
    };
    let mut parts: Vec<(usize, String)> = map
        .iter()
        .filter_map(|(key, value)| {
            let raw = match value {
                serde_json::Value::String(s) => s.clone(),
                serde_json::Value::Number(n) => n.to_string(),
                serde_json::Value::Bool(b) => b.to_string(),
                serde_json::Value::Array(items) => items
                    .iter()
                    .filter_map(serde_json::Value::as_str)
                    .collect::<Vec<_>>()
                    .join(","),
                _ => return None,
            };
            let collapsed = raw.split_whitespace().collect::<Vec<_>>().join(" ");
            if collapsed.is_empty() {
                return None;
            }
            let len = collapsed.chars().count();
            // By character: a byte slice through a multi-byte character panics.
            let shown = match collapsed.char_indices().nth(ARG_CHARS) {
                Some((at, _)) => format!("{}…", &collapsed[..at]),
                None => collapsed,
            };
            Some((len, format!("{key}={shown}")))
        })
        .collect();
    parts.sort();
    let mut clause = String::new();
    for (_, part) in parts {
        if clause.chars().count() + part.chars().count() > CLAUSE_CHARS {
            break;
        }
        if !clause.is_empty() {
            clause.push(' ');
        }
        clause.push_str(&part);
    }
    (!clause.is_empty()).then_some(clause)
}

/// Characters of one argument a reference line keeps. Enough for a path
/// to keep its file name.
const ARG_CHARS: usize = 56;

/// Characters of arguments one reference line keeps in all: a delegation's
/// globs, hands, persona, and the head of its task.
const CLAUSE_CHARS: usize = 220;

/// The reference line an evicted row renders as, or `None` for a row said
/// on another row's line — a result whose call is present.
///
/// Harness facts and what the call was asked: which capability, its
/// arguments cut short, which outcome, how many bytes. No preview of a
/// result, because that is exactly the untrusted text the reference exists
/// to keep out of the prompt, and none of the model's prose, which is its
/// own words again. Arguments are the model's request rather than either,
/// and a line without them cannot say which call it is.
pub fn reference(
    event: &JournalEvent,
    results: &HashMap<EffectId, &JournalEvent>,
    has_call: &HashSet<EffectId>,
) -> Option<String> {
    let seq = event.seq.raw();
    match &event.body {
        EventBody::UserMessage { text, .. } => {
            Some(format!("[r:{seq}] user ({} bytes)", payload_bytes(text)))
        }
        EventBody::ModelTextBlock { text, source, .. } => {
            let who = if *source == crate::types::EventSource::System {
                "harness notice"
            } else {
                "your reply"
            };
            Some(format!("[r:{seq}] {who} ({} bytes)", payload_bytes(text)))
        }
        EventBody::ToolCall {
            effect,
            capability,
            args,
            ..
        } => {
            let (outcome, bytes) = match results.get(effect).map(|r| &r.body) {
                Some(
                    EventBody::CapabilityResult {
                        outcome, payload, ..
                    }
                    | EventBody::BackgroundResult {
                        outcome, payload, ..
                    },
                ) => (outcome_word(*outcome), payload_bytes(payload)),
                _ => ("pending", 0),
            };
            let line = format!(
                "[r:{seq}] {} [{}] → {outcome} ({} bytes)",
                capability.as_str(),
                effect_label(effect),
                args.to_string().len() + bytes
            );
            Some(match arg_clause(args) {
                Some(clause) => format!("{line} — {clause}"),
                None => line,
            })
        }
        EventBody::CapabilityResult {
            effect,
            capability,
            outcome,
            payload,
            ..
        }
        | EventBody::BackgroundResult {
            effect,
            capability,
            outcome,
            payload,
            ..
        } => (!has_call.contains(effect)).then(|| {
            format!(
                "[r:{seq}] {} [{}] → {} ({} bytes)",
                capability.as_str(),
                effect_label(effect),
                outcome_word(*outcome),
                payload_bytes(payload)
            )
        }),
        _ => None,
    }
}

/// The heading a run of reference lines sits under.
pub const REFERENCE_HEADING: &str = "Earlier in this session, kept by reference. Call expand with \
     {\"refs\": [\"r:<n>\"]} (optionally from_line/lines) to read one in full.";

/// Parse `r:41` into a sequence number.
pub fn parse_ref(s: &str) -> Option<Seq> {
    let n = s.trim().strip_prefix("r:")?;
    if n.is_empty() || !n.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    n.parse().ok().map(Seq::from_raw)
}

/// One thing an `expand` asked for.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind", content = "id")]
pub enum ExpandTarget {
    /// A journal row `r:<seq>` (works across `TaskBoundary`).
    Row(Seq),
    /// An entry `k:<entry id>` from the active `KnowledgeRecalled` row.
    Knowledge(EntryId),
}

impl ExpandTarget {
    /// Canonical string form (`r:41` or `k:convention:cargo target dir`).
    #[must_use]
    pub fn display(&self) -> String {
        match self {
            Self::Row(seq) => format!("r:{}", seq.raw()),
            Self::Knowledge(id) => format!("k:{id}"),
        }
    }
}

/// Parse either `r:<seq>` or `k:<entry id>`.
pub fn parse_expand_target(s: &str) -> Option<ExpandTarget> {
    let trimmed = s.trim();
    if let Some(seq) = parse_ref(trimmed) {
        return Some(ExpandTarget::Row(seq));
    }
    if let Some(rest) = trimmed.strip_prefix("k:") {
        let rest = rest.trim();
        if !rest.is_empty() {
            return Some(ExpandTarget::Knowledge(EntryId::from_raw(rest.to_string())));
        }
    }
    None
}

/// An `expand` request as journaled in its result payload.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Expansion {
    /// One to eight targets to read back.
    pub targets: Vec<ExpandTarget>,
    /// Optional 1-based starting line applied to each target.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from_line: Option<u32>,
    /// Optional line count applied to each target.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lines: Option<u32>,
}

/// Resolved target content with its true journaled labels.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpandedContent {
    /// Rendered text (sliced when `from_line`/`lines` was given).
    pub text: String,
    /// Data classification of the source row/entry.
    pub class: Class,
    /// Trust label of the source row/entry.
    pub trust: Trust,
    /// Whether this came from a `k:` recall entry (always nonced-wrapped in prompt).
    pub is_knowledge: bool,
}

fn slice_lines(text: &str, from_line: Option<u32>, lines: Option<u32>) -> String {
    if from_line.is_none() && lines.is_none() {
        return text.to_string();
    }
    let all: Vec<&str> = text.lines().collect();
    let total = all.len();
    if total == 0 {
        return String::new();
    }
    let start_1 = from_line.unwrap_or(1).max(1) as usize;
    if start_1 > total {
        return format!("(from_line {start_1} is past end of content; {total} lines total)");
    }
    let start = start_1 - 1;
    let count = lines.map_or(total - start, |n| (n as usize).max(1));
    let end = (start + count).min(total);
    let body = all[start..end].join("\n");
    format!("(lines {start_1}-{end} of {total})\n{body}")
}

fn text_of(p: &Payload) -> String {
    match p {
        Payload::Inline { .. } => p.as_text().unwrap_or("(not text)").to_string(),
        Payload::Ref(_) => "(held by reference; not expandable here)".to_string(),
        Payload::Tombstone { .. } => "tombstone: erased".to_string(),
    }
}

/// Resolve one [`ExpandTarget`] from `events` with optional line slicing and
/// full `(class, trust)` labels.
pub fn expanded_target(
    events: &[JournalEvent],
    target: &ExpandTarget,
    from_line: Option<u32>,
    lines: Option<u32>,
) -> Option<ExpandedContent> {
    match target {
        ExpandTarget::Row(seq) => {
            let event = events.iter().find(|e| e.seq == *seq)?;
            let (class, trust, raw) = match &event.body {
                EventBody::UserMessage { text, .. } => {
                    (text.class(), Trust::Trusted, text_of(text))
                }
                EventBody::ModelTextBlock { text, .. } => {
                    (text.class(), Trust::Trusted, text_of(text))
                }
                EventBody::ToolCall {
                    effect,
                    capability,
                    args,
                    ..
                } => {
                    let mut out = format!("{} called with {args}", capability.as_str());
                    let mut class = Class::Operational;
                    let mut trust = Trust::Trusted;
                    if let Some(
                        EventBody::CapabilityResult {
                            outcome,
                            payload,
                            classification,
                            trust: res_trust,
                            ..
                        }
                        | EventBody::BackgroundResult {
                            outcome,
                            payload,
                            classification,
                            trust: res_trust,
                            ..
                        },
                    ) = results(events).get(effect).map(|r| &r.body)
                    {
                        out.push_str(&format!(
                            "\n→ {}: {}",
                            outcome_word(*outcome),
                            text_of(payload)
                        ));
                        class = *classification;
                        trust = *res_trust;
                    }
                    (class, trust, out)
                }
                EventBody::CapabilityResult {
                    capability,
                    outcome,
                    payload,
                    classification,
                    trust,
                    ..
                }
                | EventBody::BackgroundResult {
                    capability,
                    outcome,
                    payload,
                    classification,
                    trust,
                    ..
                } => (
                    *classification,
                    *trust,
                    format!(
                        "{} → {}: {}",
                        capability.as_str(),
                        outcome_word(*outcome),
                        text_of(payload)
                    ),
                ),
                _ => return None,
            };
            Some(ExpandedContent {
                text: slice_lines(&raw, from_line, lines),
                class,
                trust,
                is_knowledge: false,
            })
        }
        ExpandTarget::Knowledge(raw_id) => {
            let recalled = active_recalled(events)?;
            let s = raw_id.as_str();
            let (want_scope, lookup) = if let Some(rest) = s.strip_prefix("org:") {
                (Some(crate::types::knowledge::EntryScope::Org), rest)
            } else if let Some(rest) = s.strip_prefix("personal:") {
                (Some(crate::types::knowledge::EntryScope::Personal), rest)
            } else {
                (None, s)
            };
            let entry = recalled
                .entries
                .iter()
                .find(|e| e.id().as_str() == lookup && want_scope.is_none_or(|sc| e.scope == sc))?;
            let flow = entry.flow();
            let raw = format!("{} {}: {}", entry.kind, entry.label, text_of(&entry.body));
            Some(ExpandedContent {
                text: slice_lines(&raw, from_line, lines),
                class: flow.class,
                trust: flow.trust,
                is_knowledge: true,
            })
        }
    }
}

/// Row `seq` in full, as an `expand` result shows it, at the class it was
/// journaled at. `None` when this session has no such row, or it is not one
/// the transcript renders.
pub fn expanded(events: &[JournalEvent], seq: Seq) -> Option<(Class, String)> {
    expanded_target(events, &ExpandTarget::Row(seq), None, None).map(|c| (c.class, c.text))
}

/// Parse an `expand` payload: accepts both the legacy bare `"r:41"` form and
/// canonical JSON [`Expansion`] (`{"targets":[...]}` or `{"refs":[...]}`).
pub fn parse_expansion(raw: &str) -> Option<Expansion> {
    let trimmed = raw.trim();
    if let Some(target) = parse_expand_target(trimmed) {
        return Some(Expansion {
            targets: vec![target],
            from_line: None,
            lines: None,
        });
    }
    if let Ok(exp) = serde_json::from_str::<Expansion>(trimmed) {
        if !exp.targets.is_empty() {
            return Some(exp);
        }
    }
    // Also accept the tool-argument JSON shape `{"refs": [...], "from_line": ..., "lines": ...}`.
    let val: serde_json::Value = serde_json::from_str(trimmed).ok()?;
    let from_line = val
        .get("from_line")
        .and_then(serde_json::Value::as_u64)
        .and_then(|v| u32::try_from(v).ok());
    let lines = val
        .get("lines")
        .and_then(serde_json::Value::as_u64)
        .and_then(|v| u32::try_from(v).ok());
    let mut targets = Vec::new();
    if let Some(arr) = val.get("refs").and_then(serde_json::Value::as_array) {
        for item in arr {
            targets.push(parse_expand_target(item.as_str()?)?);
        }
    }
    if targets.is_empty() {
        if let Some(single) = val.get("ref").and_then(serde_json::Value::as_str) {
            targets.push(parse_expand_target(single)?);
        }
    }
    (!targets.is_empty()).then_some(Expansion {
        targets,
        from_line,
        lines,
    })
}

/// Whether `exp` targets any `ToolCall` row whose result has not yet landed in
/// `events`.
///
/// Expanding an unsettled call would stamp a label without its eventual result,
/// while a later projection would render the arrived `BackgroundResult` under
/// that stale label. Returning `Some(seq)` lets the actor refuse until settled.
pub fn pending_expand_target(events: &[JournalEvent], exp: &Expansion) -> Option<Seq> {
    let settled = results(events);
    for target in &exp.targets {
        if let ExpandTarget::Row(seq) = target {
            if let Some(EventBody::ToolCall { effect, .. }) =
                events.iter().find(|e| e.seq == *seq).map(|e| &e.body)
            {
                if !settled.contains_key(effect) {
                    return Some(*seq);
                }
            }
        }
    }
    None
}

/// Whether a result row is an `expand` answer, and what it asked for.
pub fn expand_request(event: &JournalEvent) -> Option<Expansion> {
    match &event.body {
        EventBody::CapabilityResult {
            capability: CapabilityId::Expand,
            outcome: Outcome::Ok,
            payload,
            ..
        } => parse_expansion(payload.as_text()?),
        _ => None,
    }
}

/// Whether a result row is a legacy single-row `expand` answer.
pub fn expand_target(event: &JournalEvent) -> Option<Seq> {
    let exp = expand_request(event)?;
    match exp.targets.as_slice() {
        [ExpandTarget::Row(seq)] => Some(*seq),
        _ => None,
    }
}

/// Join of `(class, trust)` across every resolved target in `exp`, for stamping
/// onto `expand`'s `CapabilityResult` so cross-`TaskBoundary` expands cannot
/// launder taint.
pub fn expansion_flow(events: &[JournalEvent], exp: &Expansion) -> FlowLabel {
    let mut flow = FlowLabel::operational_trusted();
    for target in &exp.targets {
        if let Some(content) = expanded_target(events, target, exp.from_line, exp.lines) {
            flow = flow.join(FlowLabel::new(content.class, content.trust));
        }
    }
    flow
}

/// Render an [`Expansion`] for the prompt, wrapping each target with its own
/// labels (and wrapping every `k:` target in nonced delimiters).
pub fn render_expansion(events: &[JournalEvent], exp: &Expansion, nonce: u64) -> String {
    let mut blocks = Vec::with_capacity(exp.targets.len());
    let multi = exp.targets.len() > 1;
    for target in &exp.targets {
        let rendered = match expanded_target(events, target, exp.from_line, exp.lines) {
            Some(c) => {
                if c.is_knowledge && !c.text.starts_with("tombstone:") {
                    if multi {
                        format!(
                            "«untrusted:{nonce}»[{}]\n{}«/untrusted:{nonce}»",
                            target.display(),
                            c.text
                        )
                    } else {
                        format!("«untrusted:{nonce}»{}«/untrusted:{nonce}»", c.text)
                    }
                } else {
                    let fenced = crate::derive::wrap_labeled(c.class, c.trust, &c.text, nonce);
                    if multi {
                        format!("[{}]\n{fenced}", target.display())
                    } else {
                        fenced
                    }
                }
            }
            None => format!("no target {} in this session to expand", target.display()),
        };
        blocks.push(rendered);
    }
    blocks.join("\n\n")
}

fn render_expansion_len(events: &[JournalEvent], exp: &Expansion) -> usize {
    render_expansion(events, exp, 0).len()
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::types::{
        BlockIndex, ClientMsgId, EffectPath, EpochId, EventId, EventSource, FlowLabel, SessionId,
        SessionKey, SubjectId, TenantId, Trust,
    };

    fn key() -> SessionKey {
        SessionKey::new(
            TenantId::from_raw(1),
            SubjectId::from_raw(1),
            SessionId::from_raw(1),
        )
    }

    fn row(n: u64, body: EventBody) -> JournalEvent {
        JournalEvent {
            event_id: EventId::from_raw(u128::from(n)),
            key: key(),
            seq: Seq::from_raw(n),
            epoch: EpochId::INITIAL,
            fence: None,
            injected_at_boundary: None,
            timestamp_ms: None,
            body,
        }
    }

    fn effect(n: u64) -> EffectId {
        EffectId::new(
            SessionId::from_raw(1),
            EpochId::INITIAL,
            Seq::from_raw(n),
            EffectPath::root(0),
        )
    }

    fn user(n: u64, text: &str) -> JournalEvent {
        row(
            n,
            EventBody::UserMessage {
                text: Payload::inline_text(text, Class::CustomerContent),
                interrupt: false,
                client_msg_id: ClientMsgId::from_raw(u128::from(n)),
                source: EventSource::Transport,
                attachments: vec![],
            },
        )
    }

    fn call(n: u64) -> JournalEvent {
        row(
            n,
            EventBody::ToolCall {
                effect: effect(n),
                capability: CapabilityId::ReadFiles,
                block: BlockIndex::from_raw(0),
                args: serde_json::json!({"paths": ["a"]}),
                pc_label: FlowLabel::new(Class::Operational, Trust::Trusted),
            },
        )
    }

    fn result(n: u64, of: u64, bytes: usize) -> JournalEvent {
        row(
            n,
            EventBody::CapabilityResult {
                effect: effect(of),
                capability: CapabilityId::ReadFiles,
                outcome: Outcome::Ok,
                payload: Payload::inline_text(&"x".repeat(bytes), Class::CustomerContent),
                classification: Class::CustomerContent,
                trust: Trust::Untrusted,
                subtree: None,
                loads: Vec::new(),
                block: BlockIndex::from_raw(0),
                refused: false,
            },
        )
    }

    fn compaction(n: u64, through: u64) -> JournalEvent {
        row(
            n,
            EventBody::Compaction {
                through: Seq::from_raw(through),
            },
        )
    }

    /// A call goes by reference only with its result; the user's words never.
    #[test]
    fn unsettled_calls_and_user_messages_stay_verbatim() {
        let events = vec![
            user(1, "read a"),
            call(2),
            result(3, 2, 10),
            call(4),
            compaction(5, 4),
            result(6, 4, 10),
        ];
        let gone = evicted(&events, through(&events));
        assert_eq!(
            gone.into_iter().map(Seq::raw).collect::<Vec<_>>(),
            [2, 3],
            "the user message stays, and so does the call answered after the boundary"
        );
    }

    /// Nothing moves until enough has piled up, and then the tail survives.
    #[test]
    fn the_boundary_waits_then_keeps_a_tail() {
        let limits = WindowLimits {
            max_verbatim_bytes: 100,
            tail_bytes: 40,
            ..WindowLimits::default()
        };
        let mut events = vec![user(1, "go"), call(2), result(3, 2, 30)];
        assert_eq!(boundary(&events, &limits), None);
        events.extend([call(4), result(5, 4, 30), call(6), result(7, 6, 30)]);
        let b = boundary(&events, &limits).unwrap();
        let tail: usize = events.iter().filter(|e| e.seq > b).map(size).sum();
        assert!(tail <= limits.tail_bytes, "tail {tail}");
        events.push(compaction(8, b.raw()));
        assert_eq!(
            boundary(&events, &limits),
            None,
            "hysteresis: no second move"
        );
    }

    /// References carry harness facts and never a preview of content.
    #[test]
    fn a_reference_names_the_call_and_its_outcome_without_content() {
        let events = vec![call(2), result(3, 2, 30)];
        let results = results(&events);
        let has_call: HashSet<EffectId> = [effect(2)].into();
        let line = reference(&events[0], &results, &has_call).unwrap();
        assert!(line.starts_with("[r:2] read_files [2/0] → ok ("), "{line}");
        assert!(line.ends_with(" — paths=a"), "{line}");
        assert!(!line.contains("xxx"));
        assert_eq!(reference(&events[1], &results, &has_call), None);
    }

    /// Twenty `edit_file` lines that differ only in their seq cannot say
    /// which one finished a task. The path has to survive, ahead of the
    /// code being written, and the code is cut short rather than replayed.
    #[test]
    fn a_reference_says_which_call_it_was() {
        let edit = row(
            2,
            EventBody::ToolCall {
                effect: effect(2),
                capability: CapabilityId::new("edit_file").unwrap(),
                block: BlockIndex::from_raw(0),
                args: serde_json::json!({
                    "new_string": "fn a() {\n    one();\n}\n".repeat(40),
                    "old_string": "fn a() {}",
                    "path": "crates/golem-core/src/reducer/mod.rs",
                }),
                pc_label: FlowLabel::new(Class::Operational, Trust::Trusted),
            },
        );
        let events = vec![edit, result(3, 2, 10)];
        let results = results(&events);
        let has_call: HashSet<EffectId> = [effect(2)].into();
        let line = reference(&events[0], &results, &has_call).unwrap();
        let clause = line.split(" — ").nth(1).unwrap();
        assert!(
            clause.starts_with("old_string=fn a() {} path=crates/golem-core/src/reducer/mod.rs "),
            "short identifying arguments come first, whole: {clause}"
        );
        assert!(clause.contains("new_string=fn a() { one(); }"), "{clause}");
        assert!(
            clause.chars().count() <= CLAUSE_CHARS,
            "bounded: {}",
            clause.chars().count()
        );
        assert!(
            line.matches("one();").count() <= 4,
            "the code is cut, not replayed: {line}"
        );
    }

    /// A call with nothing worth naming keeps the line it always had.
    #[test]
    fn a_reference_without_arguments_is_unchanged() {
        let preview = row(
            2,
            EventBody::ToolCall {
                effect: effect(2),
                capability: CapabilityId::Preview,
                block: BlockIndex::from_raw(0),
                args: serde_json::json!({}),
                pc_label: FlowLabel::new(Class::Operational, Trust::Trusted),
            },
        );
        let events = vec![preview, result(3, 2, 4)];
        let results = results(&events);
        let has_call: HashSet<EffectId> = [effect(2)].into();
        let line = reference(&events[0], &results, &has_call).unwrap();
        assert!(!line.contains(" — "), "{line}");
    }

    /// Expanding a call returns its arguments and result at the result's
    /// class, so a regulated result is not downgraded by being re-read.
    #[test]
    fn expand_returns_the_row_at_its_own_class() {
        let events = vec![user(1, "hi"), call(2), result(3, 2, 5)];
        let (class, text) = expanded(&events, Seq::from_raw(2)).unwrap();
        assert_eq!(class, Class::CustomerContent);
        assert!(text.contains("read_files called with") && text.contains("→ ok: xxxxx"));
        assert_eq!(expanded(&events, Seq::from_raw(1)).unwrap().1, "hi");
        assert!(expanded(&events, Seq::from_raw(99)).is_none());
    }

    #[test]
    fn refs_parse_strictly() {
        assert_eq!(parse_ref("r:41"), Some(Seq::from_raw(41)));
        assert_eq!(parse_ref(" r:7 "), Some(Seq::from_raw(7)));
        for bad in ["41", "r:", "r:-1", "r:4a", "k:1"] {
            assert_eq!(parse_ref(bad), None, "{bad}");
        }
    }

    #[test]
    fn fold_through_walks_back_to_response_start_and_is_idempotent() {
        let events = vec![
            user(1, "task"),
            call(2),
            result(3, 2, 20),
            row(
                4,
                EventBody::ModelTextBlock {
                    block: 0,
                    text: Payload::inline_text("milestone", Class::Operational),
                    source: EventSource::Model,
                    model: None,
                },
            ),
            row(
                5,
                EventBody::ToolCall {
                    effect: effect(5),
                    capability: CapabilityId::FoldContext,
                    block: BlockIndex::from_raw(1),
                    args: serde_json::json!({}),
                    pc_label: FlowLabel::operational_trusted(),
                },
            ),
            row(
                6,
                EventBody::ToolCall {
                    effect: effect(6),
                    capability: CapabilityId::ReadFiles,
                    block: BlockIndex::from_raw(2),
                    args: serde_json::json!({"paths": ["b"]}),
                    pc_label: FlowLabel::operational_trusted(),
                },
            ),
        ];
        assert_eq!(
            fold_through(&events, Seq::from_raw(5)),
            Some(Seq::from_raw(3))
        );

        // Second fold with nothing new settled since the boundary writes no row.
        let idempotent = vec![
            user(1, "task"),
            call(2),
            result(3, 2, 20),
            compaction(4, 3),
            row(
                5,
                EventBody::ToolCall {
                    effect: effect(5),
                    capability: CapabilityId::FoldContext,
                    block: BlockIndex::from_raw(0),
                    args: serde_json::json!({}),
                    pc_label: FlowLabel::operational_trusted(),
                },
            ),
        ];
        assert_eq!(fold_through(&idempotent, Seq::from_raw(5)), None);
    }

    #[test]
    fn task_boundary_hides_prior_rows_and_caps_refs_and_users() {
        let mut events = vec![
            user(1, &"a".repeat(200)),
            call(2),
            result(3, 2, 50),
            compaction(4, 3),
            row(
                5,
                EventBody::TaskBoundary {
                    through: Seq::from_raw(4),
                    client_msg_id: None,
                },
            ),
            user(6, &"u".repeat(120)),
            call(7),
            result(8, 7, 40),
            compaction(9, 8),
            user(10, &"v".repeat(120)),
        ];
        assert_eq!(task_through(&events), Some(Seq::from_raw(4)));
        let gone = evicted(&events, through(&events));
        assert_eq!(gone.into_iter().map(Seq::raw).collect::<Vec<_>>(), [7, 8]);

        // Older user(6) is evicted when max_user_bytes is 150, while newest user(10) stays.
        let users_gone = evicted_users(&events, 150, &HashSet::new(), &[]);
        assert_eq!(
            users_gone.into_iter().map(Seq::raw).collect::<Vec<_>>(),
            [6]
        );

        // Cross-TaskBoundary r:2 expand still recovers the old row!
        let cross =
            expanded_target(&events, &ExpandTarget::Row(Seq::from_raw(2)), None, None).unwrap();
        assert_eq!(cross.class, Class::CustomerContent);
        assert_eq!(cross.trust, Trust::Untrusted);

        // Reference capping rolls oldest into one [r:a..b] stub AND stays within max_reference_bytes.
        let ref_lines = vec![
            (
                Seq::from_raw(10),
                "[r:10] read_files → ok (10 bytes)".to_string(),
            ),
            (
                Seq::from_raw(11),
                "[r:11] read_files → ok (10 bytes)".to_string(),
            ),
            (
                Seq::from_raw(12),
                "[r:12] read_files → ok (10 bytes)".to_string(),
            ),
            (
                Seq::from_raw(13),
                "[r:13] read_files → ok (10 bytes)".to_string(),
            ),
            (
                Seq::from_raw(14),
                "[r:14] read_files → ok (10 bytes)".to_string(),
            ),
        ];
        let capped = cap_reference_lines(&ref_lines, 140);
        assert_eq!(capped.len(), 2);
        assert!(capped[0].starts_with("[r:10..13] — 4 earlier rows omitted"));
        assert_eq!(capped[1], ref_lines[4].1);
        assert!(capped.join("\n").len() <= 140);

        let tight = cap_reference_lines(&ref_lines, 40);
        assert!(tight.join("\n").len() <= 40, "tight={tight:?}");

        // Line-ranged expansion + k: expansion from newest recall.
        events.push(row(
            11,
            EventBody::KnowledgeRecalled {
                recalled: Recalled {
                    entries: vec![crate::types::knowledge::Entry::new(
                        "convention",
                        "cargo target",
                        Payload::inline_text("line1\nline2\nline3\nline4", Class::Operational),
                    )
                    .with_scope(crate::types::knowledge::EntryScope::Org)],
                    edges: vec![],
                },
                digest: crate::types::ContentDigest::digest(b"k"),
            },
        ));
        let exp = parse_expansion(
            r#"{"refs":["r:2","k:convention:cargo target"],"from_line":2,"lines":2}"#,
        )
        .unwrap();
        assert_eq!(exp.targets.len(), 2);
        let k_hit = expanded_target(&events, &exp.targets[1], exp.from_line, exp.lines).unwrap();
        assert!(k_hit.text.contains("(lines 2-3 of 4)\nline2\nline3"));
        assert_eq!(k_hit.trust, Trust::Trusted);
        assert!(k_hit.is_knowledge);

        // row_size weighs an expand result at its rendered length.
        let exp_row = row(
            12,
            EventBody::CapabilityResult {
                effect: effect(12),
                capability: CapabilityId::Expand,
                outcome: Outcome::Ok,
                payload: Payload::inline_text("r:2", Class::Operational),
                classification: Class::CustomerContent,
                trust: Trust::Untrusted,
                subtree: None,
                loads: vec![],
                block: BlockIndex::from_raw(0),
                refused: false,
            },
        );
        events.push(exp_row.clone());
        assert!(row_size(&events, &exp_row) > size(&exp_row));
    }

    #[test]
    fn evicted_users_caps_long_user_only_sessions_without_compaction() {
        let events = vec![
            user(1, &"a".repeat(120)),
            user(2, &"b".repeat(120)),
            user(3, &"c".repeat(120)),
        ];
        let gone = evicted_users(&events, 150, &HashSet::new(), &[]);
        assert_eq!(gone.into_iter().map(Seq::raw).collect::<Vec<_>>(), [1, 2]);
    }

    #[test]
    fn system_wake_does_not_evict_newest_person_message() {
        let big = "x".repeat(40 * 1024);
        let events = vec![
            user(1, &big),
            row(
                2,
                EventBody::UserMessage {
                    text: Payload::inline_text("quiet check-in", Class::Operational),
                    interrupt: false,
                    client_msg_id: ClientMsgId::from_bytes([2; 16]),
                    source: EventSource::System,
                    attachments: vec![],
                },
            ),
        ];
        let gone = evicted_users(&events, 32 * 1024, &HashSet::new(), &[]);
        assert!(
            gone.is_empty(),
            "system wake must not displace a 40 KiB person message: {gone:?}"
        );
    }

    #[test]
    fn noop_fold_result_does_not_claim_later_folds_compaction() {
        let fold1_effect = effect(2);
        let fold2_effect = effect(6);
        let events = vec![
            user(1, "go"),
            row(
                2,
                EventBody::ToolCall {
                    effect: fold1_effect.clone(),
                    capability: CapabilityId::FoldContext,
                    args: serde_json::json!({}),
                    pc_label: FlowLabel::operational_trusted(),
                    block: BlockIndex::from_raw(0),
                },
            ),
            row(
                3,
                EventBody::CapabilityResult {
                    effect: fold1_effect,
                    capability: CapabilityId::FoldContext,
                    outcome: Outcome::Ok,
                    payload: Payload::inline_text("{}", Class::Operational),
                    classification: Class::Operational,
                    trust: Trust::Trusted,
                    subtree: None,
                    loads: vec![],
                    block: BlockIndex::from_raw(0),
                    refused: false,
                },
            ),
            // No Compaction after fold 1 (it was a no-op). Later work + fold 2:
            call(4),
            result(5, 4, 20),
            row(
                6,
                EventBody::ToolCall {
                    effect: fold2_effect.clone(),
                    capability: CapabilityId::FoldContext,
                    args: serde_json::json!({}),
                    pc_label: FlowLabel::operational_trusted(),
                    block: BlockIndex::from_raw(0),
                },
            ),
            row(
                7,
                EventBody::CapabilityResult {
                    effect: fold2_effect,
                    capability: CapabilityId::FoldContext,
                    outcome: Outcome::Ok,
                    payload: Payload::inline_text("{}", Class::Operational),
                    classification: Class::Operational,
                    trust: Trust::Trusted,
                    subtree: None,
                    loads: vec![],
                    block: BlockIndex::from_raw(0),
                    refused: false,
                },
            ),
            compaction(8, 5),
        ];
        assert_eq!(
            render_fold_result(&events, Seq::from_raw(2)),
            "nothing new to fold"
        );
        assert!(render_fold_result(&events, Seq::from_raw(6)).contains("folded"));
    }

    #[test]
    fn scoped_knowledge_expand_disambiguates_org_and_personal_same_label() {
        let events = vec![row(
            1,
            EventBody::KnowledgeRecalled {
                recalled: Recalled {
                    entries: vec![
                        crate::types::knowledge::Entry::new(
                            "convention",
                            "style",
                            Payload::inline_text("org body", Class::Operational),
                        )
                        .with_scope(crate::types::knowledge::EntryScope::Org),
                        crate::types::knowledge::Entry::new(
                            "convention",
                            "style",
                            Payload::inline_text("personal body", Class::CustomerContent),
                        )
                        .with_scope(crate::types::knowledge::EntryScope::Personal),
                    ],
                    edges: vec![],
                },
                digest: crate::types::ContentDigest::digest(b"both"),
            },
        )];
        let org_t = parse_expand_target("k:org:convention:style").unwrap();
        let pers_t = parse_expand_target("k:personal:convention:style").unwrap();
        let org = expanded_target(&events, &org_t, None, None).unwrap();
        let pers = expanded_target(&events, &pers_t, None, None).unwrap();
        assert!(org.text.contains("org body"));
        assert_eq!(org.trust, Trust::Trusted);
        assert!(pers.text.contains("personal body"));
        assert_eq!(pers.class, Class::CustomerContent);
        assert_eq!(pers.trust, Trust::Trusted);
    }

    #[test]
    fn status_due_fires_across_task_boundary_and_compaction_even_when_unchanged() {
        let snap = QualitySnapshot::empty(Seq::from_raw(2));
        let limits = WindowLimits::default();
        let events = vec![
            user(1, "go"),
            row(
                2,
                EventBody::ContextStatus {
                    artifact: None,
                    quality: snap.clone(),
                    verbatim_bytes: 0,
                    references: 0,
                },
            ),
        ];
        assert!(!status_due(&events, None, &snap, &limits));

        // After TaskBoundary, even identical artifact/quality/quarter must emit a fresh status row.
        let mut after_tb = events.clone();
        after_tb.push(row(
            3,
            EventBody::TaskBoundary {
                through: Seq::from_raw(2),
                client_msg_id: None,
            },
        ));
        assert!(status_due(&after_tb, None, &snap, &limits));

        // After Compaction hiding row 2, status_due also returns true.
        let mut after_comp = events;
        after_comp.push(compaction(3, 2));
        assert!(status_due(&after_comp, None, &snap, &limits));
    }

    #[test]
    fn cap_reference_lines_prefers_shorter_stub_to_keep_newest_ref() {
        let lines = vec![
            (
                Seq::from_raw(1),
                "[r:1] read_files [1/0] → ok (500 bytes)".to_string(),
            ),
            (
                Seq::from_raw(2),
                "[r:2] read_files [2/0] → ok (600 bytes)".to_string(),
            ),
            (
                Seq::from_raw(3),
                "[r:3] read_files [3/0] → ok (700 bytes)".to_string(),
            ),
        ];
        // Tight enough that verbose stub + newest ref won't fit, but short stub + newest ref will.
        let budget = "[r:1..2]".len() + 1 + lines[2].1.len();
        let capped = cap_reference_lines(&lines, budget);
        assert_eq!(
            capped.len(),
            2,
            "kept newest ref with shorter stub: {capped:?}"
        );
        assert_eq!(capped[1], lines[2].1);
        assert!(capped.join("\n").len() <= budget);
    }

    #[test]
    fn boundary_evicts_single_oversized_settled_row() {
        let limits = WindowLimits {
            max_verbatim_bytes: 1_000,
            tail_bytes: 400,
            ..Default::default()
        };
        let events = vec![
            user(1, "go"),
            row(
                2,
                EventBody::ModelTextBlock {
                    block: 0,
                    text: Payload::inline_text(&"x".repeat(1_500), Class::Operational),
                    source: EventSource::Model,
                    model: None,
                },
            ),
        ];
        assert_eq!(boundary(&events, &limits), Some(Seq::from_raw(2)));
    }

    #[test]
    fn multi_target_knowledge_expansion_fences_heading_and_empty_refs_fallback_works() {
        use crate::types::knowledge::{Entry, EntryScope, Recalled};
        let exp = parse_expansion(r#"{"refs": [], "ref": "r:41"}"#).unwrap();
        assert_eq!(exp.targets, vec![ExpandTarget::Row(Seq::from_raw(41))]);

        let events = vec![
            row(
                1,
                EventBody::KnowledgeRecalled {
                    recalled: Recalled {
                        entries: vec![
                            Entry::new(
                                "convention",
                                "labelA",
                                Payload::inline_text("bodyA", Class::Operational),
                            )
                            .with_scope(EntryScope::Org),
                            Entry::new(
                                "topic",
                                "labelB",
                                Payload::inline_text("bodyB", Class::CustomerContent),
                            )
                            .with_scope(EntryScope::Personal),
                        ],
                        edges: vec![],
                    },
                    digest: crate::types::ContentDigest::digest(b"k"),
                },
            ),
            call(2),
        ];
        // Unsettled call r:2 is reported as pending.
        let pending = Expansion {
            targets: vec![ExpandTarget::Row(Seq::from_raw(2))],
            from_line: None,
            lines: None,
        };
        assert_eq!(
            pending_expand_target(&events, &pending),
            Some(Seq::from_raw(2))
        );

        // Multi-target knowledge headings live inside «untrusted:...».
        let multi_k = Expansion {
            targets: vec![
                ExpandTarget::Knowledge(EntryId::from_raw("org:convention:labela".into())),
                ExpandTarget::Knowledge(EntryId::from_raw("personal:topic:labelb".into())),
            ],
            from_line: None,
            lines: None,
        };
        let rendered = render_expansion(&events, &multi_k, 99);
        assert!(
            rendered.starts_with("«untrusted:99»[k:org:convention:labela]\n"),
            "{rendered}"
        );
        assert!(
            rendered.contains("«untrusted:99»[k:personal:topic:labelb]\n"),
            "{rendered}"
        );
    }

    #[test]
    fn cap_reference_lines_omits_stub_when_shortest_complete_stub_does_not_fit() {
        let lines = vec![
            (Seq::from_raw(10), "[r:10] search -> ok".to_string()),
            (Seq::from_raw(12), "[r:12] search -> ok".to_string()),
        ];
        // Shortest complete stub is "[r:10..12]" (10 bytes); budget 5 must not emit "[r:10".
        assert!(cap_reference_lines(&lines, 5).is_empty());
        assert_eq!(cap_reference_lines(&lines, 10), vec!["[r:10..12]"]);
    }

    #[test]
    fn window_stats_counts_emitted_reference_lines_not_paired_results() {
        let events = vec![
            call(1),
            result(2, 1, 100),
            row(
                3,
                EventBody::Compaction {
                    through: Seq::from_raw(2),
                },
            ),
        ];
        // ToolCall + CapabilityResult pair renders as a single reference line.
        let (_, refs) = window_stats(&events);
        assert_eq!(refs, 1);
    }
}
