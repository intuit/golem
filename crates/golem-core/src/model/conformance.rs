//! One contract, checked against every adapter.
//!
//! The rules here are the ones the reducer relies on when it folds a model
//! turn: that the turn is finished, that it is finished once, and that two
//! tool calls in the same turn can be told apart. An adapter that quietly
//! disagreed about any of them would be the one a deployment actually runs,
//! so every adapter is held to this suite rather than to whatever its own
//! tests happened to cover.

#![allow(clippy::unwrap_used)]

use std::collections::BTreeSet;

use crate::model::{ModelError, ModelEvent, ModelPort, Turn};

/// The conversations every adapter is asked to complete.
///
/// More than one turn, and more than one role, because an adapter that
/// flattened them would pass a single-turn suite and still lose the boundary
/// that [`Turn`] exists to carry.
fn conversations() -> Vec<Vec<Turn>> {
    vec![
        vec![Turn::user("hello")],
        vec![Turn::user("a much longer prompt with\nnewlines in it")],
        vec![
            Turn::system("You answer briefly."),
            Turn::user("what is in the tree?"),
            Turn::assistant("Let me look."),
            Turn::tool("read_files: {}"),
            Turn::user("and now?"),
        ],
    ]
}

/// Run every turn-shape rule against one adapter that can complete.
///
/// The adapter must be configured to answer — a [`ScriptedModel`] with no
/// events is not a completing adapter, it is an adapter that returns an
/// unfinished turn. Adapters that answer nothing are covered by
/// [`refuses_every_completion`] instead.
///
/// [`ScriptedModel`]: crate::model::ScriptedModel
pub fn suite<M: ModelPort>(m: &M) {
    // An empty conversation is deliberately not among these. Assembling one
    // is a caller bug rather than a question, and an adapter that refuses it
    // before reaching its gateway is behaving correctly — requiring a turn
    // back would make that refusal non-conforming.
    for turns in conversations() {
        let events = m.complete(&turns).unwrap();
        one_finished_turn(&events);
        tool_calls_are_distinguishable(&events);
    }
}

/// A completion is a turn that ended, and ended once.
///
/// The reducer treats [`ModelEvent::End`] as the signal to stop waiting and
/// fold what it has. A turn that never sends one leaves the session waiting
/// on a model that has already finished; a turn that sends two folds twice.
pub fn one_finished_turn(events: &[ModelEvent]) {
    assert!(
        matches!(events.last(), Some(ModelEvent::End)),
        "a successful completion ends with End, got {events:?}"
    );
    let ends = events
        .iter()
        .filter(|e| matches!(e, ModelEvent::End))
        .count();
    assert_eq!(ends, 1, "End marks the end once, got {ends} in {events:?}");
}

/// Two tool calls in one turn must carry different block indices.
///
/// The reducer derives an effect id from the block index
/// (`EffectPath::root(block)`), so a repeated index is not a cosmetic
/// attribution problem: both calls land on the same effect, and the second
/// result overwrites the first.
pub fn tool_calls_are_distinguishable(events: &[ModelEvent]) {
    let mut seen = BTreeSet::new();
    for e in events {
        if let ModelEvent::ToolUse { block, .. } = e {
            assert!(
                seen.insert(*block),
                "two tool calls share block {block}, so they share an effect id"
            );
        }
    }
}

/// Hold a fail-closed adapter to refusing every prompt with `expected`.
///
/// A gateway that cannot be reached returns [`ModelError::Unavailable`]
/// rather than falling back to a weaker model, so "not built yet" and
/// "gateway down" are the same answer to a caller.
pub fn refuses_every_completion<M: ModelPort>(m: &M, expected: &ModelError) {
    for turns in conversations() {
        assert_eq!(&m.complete(&turns).unwrap_err(), expected);
    }
}
