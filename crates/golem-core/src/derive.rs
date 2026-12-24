//! Pure context assembly for the model call.
//!
//! [`derive`] turns pinned system context and a conversation slice into the
//! [`DerivedPrompt`] the model port sends. It is deliberately pure: no journal
//! reads, no hydration, no network. The executor resolves [`DataRef`] payloads
//! via `golem-executor::hydrate_many` *before* calling here, so every
//! conversation entry is already a value or a tombstone string.
//!
//! System context arrives as a [`SystemContext`] — soul fragments, morals,
//! hands — frozen for the epoch. Conversation entries carry a [`Class`] label chosen
//! upstream; derive wraps non-operational text in nonced delimiters so
//! external content is visibly untrusted in the prompt.
//!
//! # Assembling a turn
//!
//! ```
//! use golem_core::derive::{derive, SystemContext};
//! use golem_core::types::*;
//!
//! let system = SystemContext::new()
//!     .with_soul("", "You are a tax advisor.")
//!     .with_morals("Never file without principal approval.")
//!     .with_hands("search_help, get_return_summary");
//! let snapshot = QualitySnapshot::empty(Seq::from_raw(4));
//! let prompt = derive(
//!     &system,
//!     &[(Class::CustomerContent, "What is line 42?".into())],
//!     &snapshot,
//!     7,
//! );
//!
//! assert!(prompt.prefix.contains("# Soul"));
//! assert!(prompt.turn.contains("«untrusted:7»"));
//! assert_eq!(prompt.snapshot.through, snapshot.through);
//! ```
//!
//! # Properties enforced here (not spec-editable)
//!
//! - **Untrusted wrapping** — any conversation line whose class is not
//!   [`Class::Operational`] and whose text does not already start with
//!   `tombstone:` is wrapped in `«untrusted:{nonce}»…«/untrusted:{nonce}»`.
//!   Tombstones pass through verbatim so the model sees that data was withheld.
//! - **Quality is replay-derived** — the snapshot is copied into
//!   [`DerivedPrompt`] and rendered into the turn; the model cannot suppress
//!   or rewrite axes.
//!
//! Wrapping follows the per-line [`Class`], not the capability [`Trust`]
//! declaration directly — the caller must classify conversation entries
//! correctly when building the slice. Capability `trust: Untrusted` is honored
//! when the executor projects results into that slice.
//!

use std::collections::HashSet;

use crate::model::{effect_label, Image, Role, Turn};
use crate::prompt::{ContextAttachment, FrozenPrompt};
use crate::types::*;
use crate::window;

/// The pinned system context for an epoch: soul fragments, morals, hands.
///
/// Tenant, agent and user fragments compose the soul. Each fragment carries
/// its own heading. Morals and hands each resolve to a single string before
/// rendering. Empty sections are omitted.
///
/// # Building one
///
/// ```
/// use golem_core::derive::SystemContext;
///
/// let ctx = SystemContext::new()
///     .with_soul("Role", "You are a tax advisor.")
///     .with_soul("Voice", "Be concrete.")
///     .with_morals("Never file without principal approval.");
///
/// assert!(ctx.prefix().starts_with("# Soul\n## Role\n"));
/// assert!(ctx.prefix().contains("# Morals"));
/// assert!(!ctx.prefix().contains("# Hands"), "empty sections are omitted");
/// ```
#[derive(Clone, Debug, Default)]
pub struct SystemContext {
    soul: Vec<(String, String)>,
    morals: String,
    hands: String,
}

impl SystemContext {
    /// An empty context. Renders an empty prefix; callers supply their own
    /// default rather than having one invented here.
    pub fn new() -> Self {
        Self::default()
    }

    /// Append a soul fragment under `heading`.
    ///
    /// An empty heading renders the body directly under `# Soul`, which is the
    /// single-fragment case. Fragments keep insertion order, so precedence is
    /// the caller's to decide.
    pub fn with_soul(mut self, heading: &str, body: &str) -> Self {
        self.soul.push((heading.to_string(), body.to_string()));
        self
    }

    /// Set the morals fragment: the enforcement surface the model is allowed
    /// to *see*. Enforcement itself lives in the reducer and the scope bind.
    pub fn with_morals(mut self, morals: &str) -> Self {
        self.morals = morals.to_string();
        self
    }

    /// Set the hands fragment: the capability allowlist.
    ///
    /// Leave it unset when no capabilities are wired. An invented list tells
    /// the model it may call things that do not exist.
    pub fn with_hands(mut self, hands: &str) -> Self {
        self.hands = hands.to_string();
        self
    }

    /// Whether there is any system text at all.
    pub fn is_empty(&self) -> bool {
        self.prefix().is_empty()
    }

    /// Render the epoch-frozen prefix.
    ///
    /// A section with no body is omitted rather than emitted as a bare
    /// heading: an empty `# Hands` reads as "you have no capabilities" only if
    /// you already know the schema, and costs prefix bytes on every turn.
    pub fn prefix(&self) -> String {
        let mut out = String::new();
        let mut soul = self
            .soul
            .iter()
            .filter(|(_, body)| !body.trim().is_empty())
            .peekable();
        if soul.peek().is_some() {
            out.push_str("# Soul\n");
            for (heading, body) in soul {
                let heading = heading.trim();
                if !heading.is_empty() {
                    out.push_str("## ");
                    out.push_str(heading);
                    out.push('\n');
                }
                out.push_str(body.trim());
                out.push('\n');
            }
        }
        for (heading, body) in [("Morals", &self.morals), ("Hands", &self.hands)] {
            let body = body.trim();
            if !body.is_empty() {
                out.push_str("# ");
                out.push_str(heading);
                out.push('\n');
                out.push_str(body);
                out.push('\n');
            }
        }
        out
    }
}

/// The assembled model call: frozen prefix, mutable turn body, quality snapshot.
#[derive(Clone, Debug)]
pub struct DerivedPrompt {
    /// Epoch-frozen system prefix: soul, morals, and hands sections.
    ///
    /// Stable within an epoch for prompt-cache reuse; does not include
    /// conversation or tool results.
    pub prefix: String,
    /// This turn's conversation window: wrapped user/model text, tool results,
    /// and a rendered quality line.
    pub turn: String,
    /// Quality axes through the seq covered by this derivation.
    ///
    /// Copied verbatim from the input snapshot so replay reproduces the same
    /// model-visible quality state.
    pub snapshot: QualitySnapshot,
}

/// Project pinned system context and conversation entries into a model prompt.
///
/// `system` is the resolved spec stack's fragments; see [`SystemContext`].
/// `conversation` is an ordered slice of `(class, text)` pairs — typically tool
/// results and messages after executor hydration. `nonce` distinguishes
/// delimiter instances across turns so the model cannot close one block and
/// impersonate the harness.
///
/// Does not read the journal, resolve refs, or fetch credentials.
pub fn derive(
    system: &SystemContext,
    conversation: &[(Class, String)],
    snapshot: &QualitySnapshot,
    nonce: u64,
) -> DerivedPrompt {
    let mut turn = String::new();
    for (class, text) in conversation {
        turn.push_str(&wrap(*class, text, nonce));
        turn.push('\n');
    }
    turn.push_str(&format!(
        "quality through={} correctness={:?} safety={:?}\n",
        snapshot.through.raw(),
        snapshot.correctness,
        snapshot.safety
    ));
    DerivedPrompt {
        prefix: system.prefix(),
        turn,
        snapshot: snapshot.clone(),
    }
}

/// One line of conversation as the model sees it: bare when `class` is
/// [`Class::Operational`] or the text is a tombstone, otherwise inside nonced
/// untrusted delimiters.
///
/// The rule [`derive`] applies to every entry, exposed for a caller that
/// assembles its own turns — the session's recall section is one — so there
/// is one wrapping rule rather than a second copy of it.
pub fn wrap(class: Class, text: &str, nonce: u64) -> String {
    if class == Class::Operational || text.starts_with("tombstone:") {
        text.to_string()
    } else {
        format!("«untrusted:{nonce}»{text}«/untrusted:{nonce}»")
    }
}

/// Fence a capability/attachment payload when either its [`Trust`] is
/// [`Trust::Untrusted`] or its [`Class`] is above [`Class::Operational`].
///
/// Tombstones pass through verbatim so the model sees that data was withheld.
pub fn wrap_labeled(class: Class, trust: Trust, text: &str, nonce: u64) -> String {
    if text.starts_with("tombstone:") {
        return text.to_string();
    }
    if trust == Trust::Untrusted || class != Class::Operational {
        format!("«untrusted:{nonce}»{text}«/untrusted:{nonce}»")
    } else {
        text.to_string()
    }
}

/// Alias for [`wrap_labeled`].
pub fn wrap_result(class: Class, trust: Trust, text: &str, nonce: u64) -> String {
    wrap_labeled(class, trust, text, nonce)
}

/// Normalize **only** `nonce`'s exact untrusted delimiters to a fixed
/// placeholder for cassette key hashing ([`crate::model::Tape::key_with_nonce`]).
///
/// Escapes any literal placeholder text before replacing the session's nonce so
/// literal `"«untrusted:NONCE»"` and real `"«untrusted:{nonce}»"` never collide
/// in cassette keys, while forged delimiters carrying any other nonce remain
/// distinct.
pub fn normalize_nonce(text: &str, nonce: u64) -> String {
    let open = format!("«untrusted:{nonce}»");
    let close = format!("«/untrusted:{nonce}»");
    let has_literal = text.contains('\0')
        || text.contains("«untrusted:NONCE»")
        || text.contains("«/untrusted:NONCE»");
    let has_nonce = text.contains(&open) || text.contains(&close);
    if !has_literal && !has_nonce {
        return text.to_string();
    }
    let escaped = if has_literal {
        text.replace('\0', "\0\0")
            .replace("«untrusted:NONCE»", "«untrusted:\0NONCE»")
            .replace("«/untrusted:NONCE»", "«/untrusted:\0NONCE»")
    } else {
        text.to_string()
    };
    if has_nonce {
        escaped
            .replace(&open, "«untrusted:NONCE»")
            .replace(&close, "«/untrusted:NONCE»")
    } else {
        escaped
    }
}

/// How big a projected prompt is, by part.
///
/// Measured over the turns actually handed to the model so operators and tests
/// can inspect prefix, reference, and verbatim budgets.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PromptSize {
    /// Turns sent.
    pub turns: usize,
    /// Bytes of leading system turns (tenant policy, frozen prompt, recall).
    pub prefix_bytes: usize,
    /// Rows rendered as compaction references.
    pub references: usize,
    /// Bytes of compaction reference lines.
    pub reference_bytes: usize,
    /// Bytes of everything rendered verbatim.
    pub verbatim_bytes: usize,
}

impl PromptSize {
    /// Every byte sent.
    pub fn total(&self) -> usize {
        self.prefix_bytes + self.reference_bytes + self.verbatim_bytes
    }
}

/// Image count and byte limits enforced during turn projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageLimits {
    /// Maximum byte size of any single attached image.
    pub max_image_bytes: usize,
    /// Maximum number of images sent in one model call, newest first.
    pub max_images_sent: usize,
    /// Maximum aggregate image bytes sent in one model call, newest first.
    pub max_image_bytes_sent: usize,
}

impl Default for ImageLimits {
    fn default() -> Self {
        Self {
            max_image_bytes: 5 * 1024 * 1024 / 4 * 3,
            max_images_sent: 20,
            max_image_bytes_sent: 20 * 1024 * 1024,
        }
    }
}

/// Inputs to pure turn-based prompt projection ([`project_turns`]).
pub struct ProjectInput<'a> {
    /// Optional Priority-1 tenant/platform policy rendered in its own leading
    /// `Turn::system` slot before `frozen` (both stay before Breakpoint 1).
    pub tenant_policy: Option<&'a str>,
    /// Epoch-pinned agent [`FrozenPrompt`] rendered as the agent `Turn::system`.
    pub frozen: &'a FrozenPrompt,
    /// Journal events in sequence order.
    pub events: &'a [JournalEvent],
    /// Event ids of user messages currently held behind a gate.
    pub pending_gated: &'a [EventId],
    /// In-flight calls `(effect, capability)` reported in the trailing note.
    pub pending_calls: &'a [(EffectId, CapabilityId)],
    /// Dynamic trust-tagged attachments projected outside system turn 0.
    pub attachments: &'a [ContextAttachment],
    /// Optional replay-derived quality snapshot appended as a trailing status
    /// line on the newest turn when `Some`.
    pub quality: Option<&'a QualitySnapshot>,
    /// Per-session delimiter nonce for untrusted fencing.
    pub nonce: u64,
    /// Image count and size bounds.
    pub image_limits: ImageLimits,
    /// Optional window limits governing `max_reference_bytes`, `max_user_bytes`,
    /// and status-row rendering. Defaults to [`window::WindowLimits::default`].
    pub window_limits: Option<window::WindowLimits>,
}

/// Pure, turn-based projection from pinned prefix + journal into [`Vec<Turn>`].
///
/// Preserves typed [`Turn`] boundaries (preventing `user:` line forgery),
/// fences untrusted / non-`Operational` tool results and attachments via
/// [`wrap_labeled`], keeps `Turn::system` limited to static instructions,
/// places recalled notes in `Turn::user` wrapped in nonced delimiters,
/// honors both `TaskBoundary` and `Compaction` boundaries, caps references and
/// user messages within a task, and renders `ContextStatus`, `fold_context`,
/// and ranged multi-target `expand` rows from the journal.
pub fn project_turns(input: &ProjectInput<'_>) -> (Vec<Turn>, PromptSize) {
    let mut out = Vec::new();
    let mut size = PromptSize::default();
    let limits = input.window_limits.unwrap_or_default();

    // Slot A: optional tenant/platform policy (static, before Breakpoint 1).
    if let Some(policy) = input.tenant_policy {
        if !policy.trim().is_empty() {
            size.prefix_bytes += policy.len();
            out.push(Turn::system(policy));
        }
    }

    // Slot B: repo-owned Agent FrozenPrompt (static, before Breakpoint 1).
    let rendered_prompt = input.frozen.render();
    if !rendered_prompt.trim().is_empty() {
        size.prefix_bytes += rendered_prompt.len();
        out.push(Turn::system(rendered_prompt));
    }

    // Recalled notes are dynamic data: keep fixed behavioral guardrails in the
    // static system prompt and render recalled data in Turn::user wrapped in
    // nonced delimiters.
    if let Some(text) = window::active_recalled(input.events)
        .and_then(|r| crate::knowledge::recall::render(r, input.nonce))
    {
        size.prefix_bytes += crate::knowledge::recall::GUARDRAIL.len();
        out.push(Turn::system(crate::knowledge::recall::GUARDRAIL));
        size.verbatim_bytes += text.len();
        out.push(Turn::user(text));
    }

    // One pass first: a withdrawal is journaled after the message it withdraws.
    let withdrawn: HashSet<EventId> = input
        .events
        .iter()
        .filter_map(|e| match &e.body {
            EventBody::MessagesWithdrawn { messages } => Some(messages.iter().copied()),
            _ => None,
        })
        .flatten()
        .collect();
    let task_floor = window::task_through(input.events);
    let soft_through = window::through(input.events);
    let effective_floor = window::effective_boundary(input.events);
    let mut evicted = window::evicted(input.events, soft_through);
    if input.window_limits.is_some() || soft_through.is_some() {
        let evicted_users = window::evicted_users(
            input.events,
            limits.max_user_bytes,
            &withdrawn,
            input.pending_gated,
        );
        evicted.extend(evicted_users);
    }
    let results = window::results(input.events);
    let has_call: HashSet<EffectId> = input
        .events
        .iter()
        .filter_map(|e| match &e.body {
            EventBody::ToolCall { effect, .. } => Some(effect.clone()),
            _ => None,
        })
        .collect();

    let mut refs: Vec<(Seq, String)> = Vec::new();
    let mut ref_line_bytes_used = 0usize;
    let mut flush = |out: &mut Vec<Turn>, refs: &mut Vec<(Seq, String)>, size: &mut PromptSize| {
        if refs.is_empty() {
            return;
        }
        let remaining = limits
            .max_reference_bytes
            .saturating_sub(ref_line_bytes_used);
        let capped = window::cap_reference_lines(refs, remaining);
        refs.clear();
        if capped.is_empty() {
            return;
        }
        let joined = capped.join("\n");
        ref_line_bytes_used = ref_line_bytes_used.saturating_add(joined.len());
        let text = format!("{}\n{joined}", window::REFERENCE_HEADING);
        size.references += capped.len();
        size.reference_bytes += text.len();
        out.push(Turn::system(text));
    };

    let mut saw_visible_status = false;

    for (idx, event) in input.events.iter().enumerate() {
        if task_floor.is_some_and(|t| event.seq <= t) {
            continue;
        }
        if evicted.contains(&event.seq) {
            if let Some(line) = window::reference(event, &results, &has_call) {
                refs.push((event.seq, line));
            }
            // If a user message's text was evicted by `max_user_bytes`, keep
            // any inline image attachments on an image-bearing user turn so
            // `budget_images` / `ImageLimits` decide whether to send them.
            if let EventBody::UserMessage { attachments, .. } = &event.body {
                if !withdrawn.contains(&event.event_id)
                    && !input.pending_gated.contains(&event.event_id)
                {
                    let images: Vec<Image> = attachments
                        .iter()
                        .filter_map(|p| match p {
                            Payload::Inline { bytes, .. } => Some(Image {
                                mime: crate::types::payload::sniff_mime(bytes).to_string(),
                                bytes: bytes.clone(),
                            }),
                            _ => None,
                        })
                        .collect();
                    if !images.is_empty() {
                        flush(&mut out, &mut refs, &mut size);
                        let turn = Turn::user(format!(
                            "[r:{}] user message text kept by reference; attached image(s):",
                            event.seq.raw()
                        ))
                        .with_images(images);
                        size.verbatim_bytes += turn.text.len();
                        out.push(turn);
                    }
                }
            }
            continue;
        }
        let turn = match &event.body {
            EventBody::UserMessage { text, .. } if withdrawn.contains(&event.event_id) => {
                text.as_text().map(|t| {
                    let bounded =
                        window::truncate_user_message(event.seq, t, window::MAX_USER_MESSAGE_BYTES);
                    Turn::user(format!("(withdrawn before anything answered it) {bounded}"))
                })
            }
            EventBody::UserMessage { .. } if input.pending_gated.contains(&event.event_id) => None,
            EventBody::UserMessage {
                text, attachments, ..
            } => text.as_text().map(|t| {
                let bounded =
                    window::truncate_user_message(event.seq, t, window::MAX_USER_MESSAGE_BYTES);
                let images: Vec<Image> = attachments
                    .iter()
                    .filter_map(|p| match p {
                        Payload::Inline { bytes, .. } => Some(Image {
                            mime: crate::types::payload::sniff_mime(bytes).to_string(),
                            bytes: bytes.clone(),
                        }),
                        _ => None,
                    })
                    .collect();
                Turn::user(bounded).with_images(images)
            }),
            EventBody::ContextStatus {
                artifact,
                quality,
                verbatim_bytes,
                references,
            } => {
                if effective_floor.is_some_and(|t| event.seq <= t) {
                    None
                } else {
                    saw_visible_status = true;
                    let status_boundary = window::through(&input.events[..=idx]);
                    Some(Turn::system(window::render_status(
                        artifact.as_ref(),
                        quality,
                        *verbatim_bytes,
                        *references,
                        status_boundary,
                        input.window_limits.as_ref(),
                    )))
                }
            }
            EventBody::ModelTextBlock {
                text,
                source: EventSource::System,
                ..
            } => text.as_text().map(Turn::system),
            EventBody::ModelTextBlock { text, block, .. } => {
                text.as_text().map(|t| Turn::reply(t, *block))
            }
            EventBody::ToolCall {
                effect,
                capability,
                args,
                block,
                ..
            } => Some(Turn::call(effect, *capability, args, block.raw())),
            EventBody::CapabilityResult {
                effect,
                capability: CapabilityId::FoldContext,
                outcome: Outcome::Ok,
                ..
            } => {
                let text = window::render_fold_result(input.events, effect.seq);
                Some(Turn::result(effect, CapabilityId::FoldContext, &text))
            }
            EventBody::CapabilityResult {
                effect,
                capability: CapabilityId::Expand,
                outcome: Outcome::Ok,
                ..
            } => window::expand_request(event).map(|exp| {
                // Resolve against the journal prefix strictly before this
                // expansion result — the exact prefix stamped by the actor.
                let text = window::render_expansion(&input.events[..idx], &exp, input.nonce);
                Turn::result(effect, CapabilityId::Expand, &text)
            }),
            EventBody::CapabilityResult {
                effect,
                capability,
                payload,
                classification,
                trust,
                ..
            }
            | EventBody::BackgroundResult {
                effect,
                capability,
                payload,
                classification,
                trust,
                ..
            } => payload.as_text().map(|t| {
                let fenced = wrap_labeled(*classification, *trust, t, input.nonce);
                Turn::result(effect, *capability, &fenced)
            }),
            _ => None,
        };
        if let Some(turn) = turn {
            flush(&mut out, &mut refs, &mut size);
            size.verbatim_bytes += turn.text.len().max(window::row_size(input.events, event));
            out.push(turn);
        }
    }
    flush(&mut out, &mut refs, &mut size);

    // Dynamic tail attachments (never mutating Turn 0).
    for att in input.attachments {
        if att.body.trim().is_empty() {
            continue;
        }
        let fenced = wrap_labeled(att.class, att.trust, &att.body, input.nonce);
        let text = format!("[attachment: {} ({})]\n{fenced}", att.id, att.source);
        size.verbatim_bytes += text.len();
        out.push(Turn::system(text));
    }

    budget_images(&mut out, input.image_limits);

    if !input.pending_calls.is_empty() {
        let mut running: Vec<String> = input
            .pending_calls
            .iter()
            .map(|(effect, cap)| format!("{} [{}]", cap.as_str(), effect_label(effect)))
            .collect();
        running.sort_unstable();
        let note = format!(
            "(already running, started by you: {}. Do not start these \
             again, and do not poll for them: each result opens a turn of \
             its own when it lands, even after this one has ended. If \
             nothing else needs doing first, end your turn now and say \
             what you are waiting for.)",
            running.join(", ")
        );
        size.verbatim_bytes += note.len();
        append_harness_note(&mut out, note);
    } else if input.events.iter().any(|e| {
        task_floor.is_none_or(|t| e.seq > t)
            && matches!(
                e.body,
                EventBody::ToolBackgrounded { .. }
                    | EventBody::ToolCall {
                        capability: CapabilityId::Delegate,
                        ..
                    }
            )
    }) {
        let note = "(nothing is running: every call you started has reported. \
                    Anything you said you would start and do not see called \
                    above was never started.)";
        size.verbatim_bytes += note.len();
        append_harness_note(&mut out, note.to_string());
    }

    if !saw_visible_status {
        if let Some(snap) = input.quality {
            if snap.through.raw() > 0 {
                let line = format!(
                    "(status: quality through={} correctness={:?} safety={:?})",
                    snap.through.raw(),
                    snap.correctness,
                    snap.safety
                );
                size.verbatim_bytes += line.len();
                append_harness_note(&mut out, line);
            }
        }
    }

    size.turns = out.len();
    (out, size)
}

/// Append a harness status note onto the newest tool turn when the transcript
/// ends on one, or as a trailing system turn otherwise.
pub fn append_harness_note(out: &mut Vec<Turn>, note: String) {
    match out.last_mut() {
        Some(last) if last.role == Role::Tool => {
            last.text = format!("{}\n\n{note}", last.text);
        }
        _ => out.push(Turn::system(note)),
    }
}

/// Keep images on the newest messages only, within [`ImageLimits`].
pub fn budget_images(turns: &mut [Turn], limits: ImageLimits) {
    for turn in turns.iter_mut() {
        let before = turn.images.len();
        turn.images
            .retain(|i| i.bytes.len() <= limits.max_image_bytes);
        let over = before - turn.images.len();
        if over > 0 {
            turn.text.push_str(&format!(
                "\n\n({over} image(s) on this message are over the {:.2} MiB a model call \
                 may carry and are not sent.)",
                mib(limits.max_image_bytes)
            ));
        }
    }
    let (mut count, mut bytes) = (0usize, 0usize);
    let mut full = false;
    for turn in turns.iter_mut().rev().filter(|t| !t.images.is_empty()) {
        let n = turn.images.len();
        let size: usize = turn.images.iter().map(|i| i.bytes.len()).sum();
        full = full
            || count + n > limits.max_images_sent
            || bytes + size > limits.max_image_bytes_sent;
        if !full {
            count += n;
            bytes += size;
            continue;
        }
        turn.images.clear();
        turn.text.push_str(&format!(
            "\n\n(This message carried {n} image(s), not resent on this call: a call carries \
             at most {} images and {} MiB of them, newest first. Ask for it \
             again if you need to see it.)",
            limits.max_images_sent,
            limits.max_image_bytes_sent >> 20
        ));
    }
}

#[allow(clippy::cast_precision_loss)]
fn mib(bytes: usize) -> f64 {
    bytes as f64 / f64::from(1 << 20)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn ctx() -> SystemContext {
        SystemContext::new()
            .with_soul("", "s")
            .with_morals("m")
            .with_hands("h")
    }

    #[test]
    fn same_prefix_same_snapshot() {
        let snap = QualitySnapshot::empty(Seq::from_raw(4));
        let a = derive(&ctx(), &[(Class::CustomerContent, "hi".into())], &snap, 7);
        let b = derive(&ctx(), &[(Class::CustomerContent, "hi".into())], &snap, 7);
        assert_eq!(a.prefix, b.prefix);
        assert_eq!(a.snapshot, b.snapshot);
        assert!(a.turn.contains("«untrusted:7»"));
    }

    /// The shape the application was sending: three fragments crammed into soul, and
    /// two headings with nothing under them.
    #[test]
    fn an_empty_section_is_omitted_not_emitted_bare() {
        let prefix = SystemContext::new()
            .with_soul("Role", "You answer questions.")
            .with_soul("Voice", "Be concrete.")
            .with_soul("Task", "  ")
            .prefix();
        assert_eq!(
            prefix, "# Soul\n## Role\nYou answer questions.\n## Voice\nBe concrete.\n",
            "no empty # Task, # Morals, or # Hands, and no bodiless # Soul"
        );
        assert!(SystemContext::new().prefix().is_empty());
        assert!(SystemContext::new().with_soul("Role", "   ").is_empty());
        // A lone fragment needs no sub-heading.
        assert_eq!(
            SystemContext::new().with_soul("", "just this").prefix(),
            "# Soul\njust this\n"
        );
        // Morals and hands stand alone when there is no soul.
        assert_eq!(
            SystemContext::new().with_hands("search_help").prefix(),
            "# Hands\nsearch_help\n"
        );
    }

    fn key() -> SessionKey {
        SessionKey::new(
            TenantId::from_raw(1),
            SubjectId::from_raw(2),
            SessionId::from_raw(3),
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

    fn eff(n: u64) -> EffectId {
        EffectId::new(
            SessionId::from_raw(3),
            EpochId::INITIAL,
            Seq::from_raw(n),
            EffectPath::root(0),
        )
    }

    #[test]
    fn wrap_result_fences_untrusted_and_non_operational_but_leaves_tombstones() {
        assert_eq!(
            wrap_result(Class::Operational, Trust::Trusted, "ok", 42),
            "ok"
        );
        assert_eq!(
            wrap_result(Class::Operational, Trust::Untrusted, "hello", 42),
            "«untrusted:42»hello«/untrusted:42»"
        );
        assert_eq!(
            wrap_result(Class::CustomerContent, Trust::Trusted, "cust", 42),
            "«untrusted:42»cust«/untrusted:42»"
        );
        assert_eq!(
            wrap_result(
                Class::CustomerContent,
                Trust::Untrusted,
                "tombstone: gone",
                42
            ),
            "tombstone: gone"
        );
    }

    #[test]
    fn project_turns_fences_untrusted_tool_results_and_preserves_all_seven_invariants() {
        let frozen = FrozenPrompt::from_text("You are Golem.");
        let gated_id = EventId::from_raw(2);
        let withdrawn_id = EventId::from_raw(1);
        let pending_gated = vec![gated_id];

        let events = vec![
            // 1: withdrawn user message
            row(
                1,
                EventBody::UserMessage {
                    text: Payload::inline_text("cancel me", Class::CustomerContent),
                    interrupt: false,
                    client_msg_id: ClientMsgId::from_raw(1),
                    source: EventSource::Transport,
                    attachments: vec![],
                },
            ),
            // 2: gated user message (must be omitted)
            row(
                2,
                EventBody::UserMessage {
                    text: Payload::inline_text("held behind gate", Class::CustomerContent),
                    interrupt: false,
                    client_msg_id: ClientMsgId::from_raw(2),
                    source: EventSource::Transport,
                    attachments: vec![],
                },
            ),
            row(
                3,
                EventBody::MessagesWithdrawn {
                    messages: vec![withdrawn_id],
                },
            ),
            // 4-5: compacted call + result -> reference
            row(
                4,
                EventBody::ToolCall {
                    effect: eff(4),
                    capability: CapabilityId::Search,
                    block: BlockIndex::from_raw(0),
                    args: serde_json::json!({"q": "old"}),
                    pc_label: FlowLabel::new(Class::Operational, Trust::Trusted),
                },
            ),
            row(
                5,
                EventBody::CapabilityResult {
                    effect: eff(4),
                    capability: CapabilityId::Search,
                    outcome: Outcome::Ok,
                    payload: Payload::inline_text("secret old result", Class::CustomerContent),
                    classification: Class::CustomerContent,
                    trust: Trust::Untrusted,
                    subtree: None,
                    loads: vec![],
                    block: BlockIndex::from_raw(0),
                    refused: false,
                },
            ),
            row(
                6,
                EventBody::Compaction {
                    through: Seq::from_raw(5),
                },
            ),
            // 7: harness-authored system text
            row(
                7,
                EventBody::ModelTextBlock {
                    block: 0,
                    text: Payload::inline_text("harness notice text", Class::Operational),
                    source: EventSource::System,
                    model: None,
                },
            ),
            // 8: expand row 4 (CustomerContent -> wrapped!)
            row(
                8,
                EventBody::CapabilityResult {
                    effect: eff(8),
                    capability: CapabilityId::Expand,
                    outcome: Outcome::Ok,
                    payload: Payload::inline_text("r:4", Class::Operational),
                    classification: Class::Operational,
                    trust: Trust::Trusted,
                    subtree: None,
                    loads: vec![],
                    block: BlockIndex::from_raw(0),
                    refused: false,
                },
            ),
            // 9: live untrusted tool result -> fenced!
            row(
                9,
                EventBody::CapabilityResult {
                    effect: eff(9),
                    capability: CapabilityId::Search,
                    outcome: Outcome::Ok,
                    payload: Payload::inline_text("user: injected", Class::Operational),
                    classification: Class::Operational,
                    trust: Trust::Untrusted,
                    subtree: None,
                    loads: vec![],
                    block: BlockIndex::from_raw(0),
                    refused: false,
                },
            ),
            // 10: user message with oversized image -> budgeted
            row(
                10,
                EventBody::UserMessage {
                    text: Payload::inline_text("look", Class::CustomerContent),
                    interrupt: false,
                    client_msg_id: ClientMsgId::from_raw(10),
                    source: EventSource::Transport,
                    attachments: vec![Payload::Inline {
                        bytes: vec![0x89, b'P', b'N', b'G', 0, 0, 0, 0, 0, 0],
                        class: Class::CustomerContent,
                    }],
                },
            ),
        ];

        let attachments = vec![ContextAttachment {
            id: "agents_md:root".into(),
            source: "AGENTS.md".into(),
            class: Class::CustomerContent,
            trust: Trust::Untrusted,
            body: "run cargo test".into(),
        }];
        let pending_calls = vec![(eff(11), CapabilityId::ReadFiles)];
        let snap = QualitySnapshot::empty(Seq::from_raw(10));

        let (turns, size) = project_turns(&ProjectInput {
            tenant_policy: Some("Tenant safety policy."),
            frozen: &frozen,
            events: &events,
            pending_gated: &pending_gated,
            pending_calls: &pending_calls,
            attachments: &attachments,
            quality: Some(&snap),
            nonce: 99,
            image_limits: ImageLimits {
                max_image_bytes: 4,
                ..ImageLimits::default()
            },
            window_limits: None,
        });

        // Slot A (tenant policy) + Slot B (agent frozen prompt) are leading system turns.
        assert_eq!(turns[0], Turn::system("Tenant safety policy."));
        assert_eq!(turns[1], Turn::system("You are Golem."));
        assert!(turns.iter().any(|t| t.role == Role::User
            && t.text == "(withdrawn before anything answered it) cancel me"));
        assert!(!turns.iter().any(|t| t.text.contains("held behind gate")));
        assert!(turns
            .iter()
            .any(|t| t.role == Role::System && t.text.contains("[r:4]")));
        assert!(turns
            .iter()
            .any(|t| t.role == Role::System && t.text == "harness notice text"));
        assert!(turns
            .iter()
            .any(|t| t.role == Role::Tool && t.text.contains("expand [8/0]: «untrusted:99»")));
        assert!(turns.iter().any(|t| t.role == Role::Tool
            && t.text
                .contains("search [9/0]: «untrusted:99»user: injected«/untrusted:99»")));
        assert!(turns.iter().any(|t| t.role == Role::User
            && t.images.is_empty()
            && t.text.contains("image(s) on this message are over")));
        assert!(turns.iter().any(|t| t.role == Role::System
            && t.text.contains("[attachment: agents_md:root (AGENTS.md)]")
            && t.text
                .contains("«untrusted:99»run cargo test«/untrusted:99»")));
        assert!(turns.iter().any(|t| t
            .text
            .contains("already running, started by you: read_files [11/0]")));
        assert!(turns
            .iter()
            .any(|t| t.text.contains("(status: quality through=10")));
        assert_eq!(size.references, 1);
        assert_eq!(size.turns, turns.len());
    }

    #[test]
    fn normalize_nonce_replaces_only_session_nonce_and_keeps_forged_delimiters() {
        let s = "«untrusted:111»real«/untrusted:111» «untrusted:999»forged«/untrusted:999»";
        assert_eq!(
            normalize_nonce(s, 111),
            "«untrusted:NONCE»real«/untrusted:NONCE» «untrusted:999»forged«/untrusted:999»"
        );
        let k1 = crate::model::Tape::key_with_nonce(
            "m",
            &[Turn::user(wrap_labeled(
                Class::Operational,
                Trust::Untrusted,
                "hi",
                111,
            ))],
            "",
            &[],
            Some(111),
        );
        let k2 = crate::model::Tape::key_with_nonce(
            "m",
            &[Turn::user(wrap_labeled(
                Class::Operational,
                Trust::Untrusted,
                "hi",
                222,
            ))],
            "",
            &[],
            Some(222),
        );
        let forged = crate::model::Tape::key_with_nonce(
            "m",
            &[Turn::user("«untrusted:999»hi«/untrusted:999»")],
            "",
            &[],
            Some(111),
        );
        let literal_placeholder = crate::model::Tape::key_with_nonce(
            "m",
            &[Turn::user("«untrusted:NONCE»hi«/untrusted:NONCE»")],
            "",
            &[],
            Some(111),
        );
        assert_eq!(k1, k2, "different session nonces hash identically");
        assert_ne!(
            k1, forged,
            "forged delimiter with another nonce changes key"
        );
        assert_ne!(
            k1, literal_placeholder,
            "literal placeholder text must not collide with real nonced delimiter"
        );
    }

    #[test]
    fn reference_budget_is_enforced_globally_across_separated_groups() {
        let frozen = FrozenPrompt::from_text("Static.");
        let msg_id = |b: u8| ClientMsgId::from_bytes([b; 16]);
        let events = vec![
            row(
                1,
                EventBody::UserMessage {
                    text: Payload::inline_text("u1", Class::Operational),
                    interrupt: false,
                    client_msg_id: msg_id(1),
                    source: EventSource::Transport,
                    attachments: vec![],
                },
            ),
            row(
                2,
                EventBody::ModelTextBlock {
                    text: Payload::inline_text(&"a".repeat(200), Class::Operational),
                    block: 0,
                    model: None,
                    source: EventSource::Model,
                },
            ),
            row(
                3,
                EventBody::UserMessage {
                    text: Payload::inline_text("u2", Class::Operational),
                    interrupt: false,
                    client_msg_id: msg_id(2),
                    source: EventSource::Transport,
                    attachments: vec![],
                },
            ),
            row(
                4,
                EventBody::ModelTextBlock {
                    text: Payload::inline_text(&"b".repeat(200), Class::Operational),
                    block: 0,
                    model: None,
                    source: EventSource::Model,
                },
            ),
            row(
                5,
                EventBody::Compaction {
                    through: Seq::from_raw(4),
                },
            ),
            row(
                6,
                EventBody::UserMessage {
                    text: Payload::inline_text("u3", Class::Operational),
                    interrupt: false,
                    client_msg_id: msg_id(3),
                    source: EventSource::Transport,
                    attachments: vec![],
                },
            ),
        ];
        let limits = crate::window::WindowLimits {
            max_reference_bytes: 50,
            ..crate::window::WindowLimits::default()
        };
        let (turns, _) = project_turns(&ProjectInput {
            tenant_policy: None,
            frozen: &frozen,
            events: &events,
            pending_gated: &[],
            pending_calls: &[],
            attachments: &[],
            quality: None,
            nonce: 1,
            image_limits: ImageLimits::default(),
            window_limits: Some(limits),
        });
        let total_ref_line_bytes: usize = turns
            .iter()
            .filter(|t| {
                t.role == Role::System && t.text.starts_with(crate::window::REFERENCE_HEADING)
            })
            .map(|t| {
                t.text
                    .strip_prefix(crate::window::REFERENCE_HEADING)
                    .unwrap()
                    .trim_start_matches('\n')
                    .len()
            })
            .sum();
        assert!(
            total_ref_line_bytes <= limits.max_reference_bytes,
            "total reference lines {total_ref_line_bytes} exceeded budget {}",
            limits.max_reference_bytes
        );
    }

    #[test]
    fn recall_renders_in_user_role_keeping_system_static() {
        let frozen = FrozenPrompt::from_text("Static instructions only.");
        let events = vec![row(
            1,
            EventBody::KnowledgeRecalled {
                recalled: crate::types::knowledge::Recalled {
                    entries: vec![crate::types::knowledge::Entry::new(
                        "convention",
                        "rule",
                        Payload::inline_text("use tmp", Class::Operational),
                    )
                    .with_scope(crate::types::knowledge::EntryScope::Org)],
                    edges: vec![],
                },
                digest: ContentDigest::digest(b"r"),
            },
        )];
        let (turns, _) = project_turns(&ProjectInput {
            tenant_policy: None,
            frozen: &frozen,
            events: &events,
            pending_gated: &[],
            pending_calls: &[],
            attachments: &[],
            quality: None,
            nonce: 77,
            image_limits: ImageLimits::default(),
            window_limits: None,
        });
        assert_eq!(turns[0], Turn::system("Static instructions only."));
        assert_eq!(turns[1], Turn::system(crate::knowledge::recall::GUARDRAIL));
        assert_eq!(turns[2].role, Role::User);
        assert!(turns[2].text.contains("## Team conventions"));
        assert!(turns[2].text.contains("«untrusted:77»"));
    }

    #[test]
    fn evicted_user_message_preserves_images_and_keeps_user_text_out_of_system() {
        let frozen = FrozenPrompt::from_text("Static.");
        let png = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
        let events = vec![
            row(
                1,
                EventBody::UserMessage {
                    text: Payload::inline_text(
                        &format!("SECRET_INSTRUCTION {}", "a".repeat(20_000)),
                        Class::CustomerContent,
                    ),
                    interrupt: false,
                    client_msg_id: ClientMsgId::from_raw(1),
                    source: EventSource::Transport,
                    attachments: vec![Payload::Inline {
                        bytes: png.clone(),
                        class: Class::CustomerContent,
                    }],
                },
            ),
            row(
                2,
                EventBody::UserMessage {
                    text: Payload::inline_text(&"b".repeat(20_000), Class::CustomerContent),
                    interrupt: false,
                    client_msg_id: ClientMsgId::from_raw(2),
                    source: EventSource::Transport,
                    attachments: vec![],
                },
            ),
        ];
        let (turns, _) = project_turns(&ProjectInput {
            tenant_policy: None,
            frozen: &frozen,
            events: &events,
            pending_gated: &[],
            pending_calls: &[],
            attachments: &[],
            quality: None,
            nonce: 1,
            image_limits: ImageLimits::default(),
            window_limits: Some(crate::window::WindowLimits::default()),
        });
        for t in turns.iter().filter(|t| t.role == Role::System) {
            assert!(
                !t.text.contains("SECRET_INSTRUCTION"),
                "evicted user text leaked into system turn: {}",
                t.text
            );
        }
        assert!(
            turns
                .iter()
                .any(|t| t.role == Role::User && t.images.iter().any(|img| img.bytes == png)),
            "evicted user message image must reach user turn and image budgeting"
        );
    }

    #[test]
    fn expand_resolves_only_against_journal_prefix_before_expansion_result() {
        let frozen = FrozenPrompt::from_text("Static.");
        let effect = EffectId::new(
            SessionId::from_raw(1),
            EpochId::from_raw(0),
            Seq::from_raw(1),
            EffectPath::root(0),
        );
        let events = vec![
            row(
                1,
                EventBody::ToolCall {
                    effect: effect.clone(),
                    capability: CapabilityId::Expand,
                    args: serde_json::json!({"refs": ["r:3"]}),
                    block: BlockIndex::from_raw(0),
                    pc_label: FlowLabel::operational_trusted(),
                },
            ),
            row(
                2,
                EventBody::CapabilityResult {
                    effect,
                    capability: CapabilityId::Expand,
                    outcome: Outcome::Ok,
                    payload: Payload::inline_text(
                        r#"{"targets":[{"kind":"row","id":3}]}"#,
                        Class::Operational,
                    ),
                    classification: Class::Operational,
                    trust: Trust::Trusted,
                    subtree: None,
                    loads: vec![],
                    block: BlockIndex::from_raw(0),
                    refused: false,
                },
            ),
            // Future row added AFTER the expansion was stamped at seq 2.
            row(
                3,
                EventBody::UserMessage {
                    text: Payload::inline_text("FUTURE_SECRET", Class::CustomerContent),
                    interrupt: false,
                    client_msg_id: ClientMsgId::from_raw(1),
                    source: EventSource::Transport,
                    attachments: vec![],
                },
            ),
        ];
        let (turns, _) = project_turns(&ProjectInput {
            tenant_policy: None,
            frozen: &frozen,
            events: &events,
            pending_gated: &[],
            pending_calls: &[],
            attachments: &[],
            quality: None,
            nonce: 1,
            image_limits: ImageLimits::default(),
            window_limits: None,
        });
        let expand_turn = turns.iter().find(|t| t.role == Role::Tool).unwrap();
        assert!(
            !expand_turn.text.contains("FUTURE_SECRET"),
            "expand replay must not resolve rows added after stamping: {}",
            expand_turn.text
        );
    }
}
