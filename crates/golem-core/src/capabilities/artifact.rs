//! Artifact payloads: the journal's index into a content store.
//!
//! The two stores are split by what each is good at. The journal is good at
//! ordered, attributable history and bad at large mutable content; a content
//! store is the reverse. They are joined by an address, and this module is
//! the join.
//!
//! The session actor calls [`build`] before a compiling turn's terminal. The
//! actor knows that an `apply_patch` succeeded; this module knows how that
//! tree address becomes a journal event.

use crate::types::*;

/// Build the event announcing a completed build.
///
/// The payload carries the tree address and deliberately not an endpoint: a
/// preview URL belongs on a live frame, because a URL the dev server answered
/// on an hour ago is not history a reader wants, it is a dead address that
/// would render as a broken iframe.
///
/// `supersedes` is `None` for a session's first build and names the previous
/// one thereafter. Superseding emits a new artifact linked to the old and
/// overwrites nothing, so this chain is the list a customer walks backward
/// through.
pub fn build(artifact_id: ArtifactId, supersedes: Option<ArtifactId>, tree: &TreeRef) -> EventBody {
    EventBody::Artifact {
        artifact_id,
        supersedes,
        payload: Payload::inline_text(
            &serde_json::json!({ "tree": tree.as_str() }).to_string(),
            Class::Operational,
        ),
    }
}

/// The tree address an artifact names, if it names one.
///
/// Answers `None` rather than guessing when the body is not an artifact or
/// its payload was written by something else. A caller that reconciled a box
/// to a guessed address would destroy a working tree to reach a build that
/// never existed.
pub fn tree_of(body: &EventBody) -> Option<TreeRef> {
    let EventBody::Artifact { payload, .. } = body else {
        return None;
    };
    let Payload::Inline { bytes, .. } = payload else {
        return None;
    };
    let parsed: serde_json::Value = serde_json::from_slice(bytes).ok()?;
    parsed.get("tree")?.as_str().map(TreeRef::new)
}

/// Borrow an artifact's payload, for callers inspecting classification.
pub fn payload_of(body: &EventBody) -> Option<&Payload> {
    match body {
        EventBody::Artifact { payload, .. } => Some(payload),
        _ => None,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::reducer::{reduce, State};

    fn key() -> SessionKey {
        SessionKey::new(
            TenantId::from_raw(1),
            SubjectId::from_raw(2),
            SessionId::from_raw(3),
        )
    }

    fn ev(seq: u64, body: EventBody) -> JournalEvent {
        JournalEvent {
            event_id: EventId::from_raw(seq as u128),
            key: key(),
            seq: Seq::from_raw(seq),
            epoch: EpochId::INITIAL,
            fence: Some(Fence::from_raw(1)),
            injected_at_boundary: None,
            timestamp_ms: None,
            body,
        }
    }

    /// An artifact names a tree and nothing else. The endpoint belongs on a
    /// live frame, so a payload carrying one would make a replayed transcript
    /// serve a dead address.
    #[test]
    fn an_artifact_payload_carries_a_tree_and_no_endpoint() {
        let body = build(
            ArtifactId::from_raw(1),
            None,
            &TreeRef::new("e83c5163316f89bf"),
        );
        assert_eq!(tree_of(&body), Some(TreeRef::new("e83c5163316f89bf")));

        let Some(Payload::Inline { bytes, .. }) = payload_of(&body) else {
            panic!("artifact payload was not inline");
        };
        let text = String::from_utf8_lossy(bytes);
        assert!(
            !text.contains("http"),
            "an endpoint reached a payload: {text}"
        );
        assert!(
            !text.contains("port"),
            "an endpoint reached a payload: {text}"
        );
    }

    /// The supersedes chain is the list a customer walks backward through.
    #[test]
    fn supersedes_links_a_build_to_the_one_it_replaces() {
        let first = build(ArtifactId::from_raw(1), None, &TreeRef::new("sha-a"));
        let EventBody::Artifact { supersedes, .. } = &first else {
            panic!("not an artifact");
        };
        assert_eq!(*supersedes, None);

        let second = build(
            ArtifactId::from_raw(2),
            Some(ArtifactId::from_raw(1)),
            &TreeRef::new("sha-b"),
        );
        let EventBody::Artifact { supersedes, .. } = &second else {
            panic!("not an artifact");
        };
        assert_eq!(*supersedes, Some(ArtifactId::from_raw(1)));
    }

    /// Folding a built artifact moves the pointers the reducer keeps — the
    /// two halves meeting. Nothing appends this at a turn boundary yet, so
    /// the test folds directly, which is what has actually been built.
    #[test]
    fn a_built_artifact_folds_into_both_pointers() {
        let state = State::new(key(), 8, 8);
        let event = ev(
            1,
            build(ArtifactId::from_raw(4), None, &TreeRef::new("sha-a")),
        );
        let (next, _) = reduce(&state, &event);
        assert_eq!(next.newest_artifact, Some(ArtifactId::from_raw(4)));
        assert_eq!(next.current_artifact, Some(ArtifactId::from_raw(4)));
    }

    /// A body that is not an artifact, or an artifact whose payload was
    /// written by something else, answers None rather than guessing.
    #[test]
    fn tree_of_does_not_guess() {
        assert_eq!(
            tree_of(&EventBody::Artifact {
                artifact_id: ArtifactId::from_raw(1),
                supersedes: None,
                payload: Payload::inline_text("not json", Class::Operational),
            }),
            None
        );
        assert_eq!(
            tree_of(&EventBody::Artifact {
                artifact_id: ArtifactId::from_raw(1),
                supersedes: None,
                payload: Payload::inline_text(r#"{"endpoint":"http://x"}"#, Class::Operational),
            }),
            None
        );
        assert_eq!(
            tree_of(&EventBody::Revert {
                to_seq: Seq::from_raw(1),
                client_msg_id: ClientMsgId::from_raw(1),
            }),
            None
        );
        assert_eq!(
            payload_of(&EventBody::TimerFired {
                name: "heartbeat".to_string(),
            }),
            None
        );
    }

    /// The address survives the round trip an artifact actually takes: built,
    /// serialized into the journal's shape, read back.
    #[test]
    fn an_address_survives_serialization() {
        let body = build(ArtifactId::from_raw(1), None, &TreeRef::new("sha-a"));
        let wire = serde_json::to_string(&body).unwrap();
        let back: EventBody = serde_json::from_str(&wire).unwrap();
        assert_eq!(tree_of(&back), Some(TreeRef::new("sha-a")));
    }
}
