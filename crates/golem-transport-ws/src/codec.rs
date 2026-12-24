//! Frames to socket messages and back.
//!
//! JSON text, which is what [`golem_core::api`] specifies for this bind path.
//! Nothing here decides what a frame *means*: the protocol crate already did,
//! and a codec that re-interpreted one would be a second opinion about the
//! wire.

use axum::extract::ws::Message;
use golem_core::protocol::{ClientFrame, Envelope};

/// Encode one outbound envelope.
///
/// # Errors
///
/// Only if a frame will not serialize, which would be a defect in the
/// protocol types rather than anything a client did.
pub fn to_message(env: &Envelope) -> anyhow::Result<Message> {
    Ok(Message::Text(serde_json::to_string(env)?.into()))
}

/// Decode one inbound message.
///
/// `Ok(None)` for messages that carry no frame — pings, pongs, and close.
/// That is the socket talking, not the client.
///
/// # Errors
///
/// When a text or binary message is not a [`ClientFrame`]. The caller answers
/// with a [`golem_core::protocol::ServerFrame::Error`] rather than dropping
/// the connection: a client that sent one bad frame may send a good one next,
/// and a session is expensive to re-establish.
pub fn from_message(msg: Message) -> anyhow::Result<Option<ClientFrame>> {
    match msg {
        Message::Text(t) => Ok(Some(decode(t.as_bytes())?)),
        Message::Binary(b) => Ok(Some(decode(&b)?)),
        Message::Ping(_) | Message::Pong(_) | Message::Close(_) => Ok(None),
    }
}

// Serde buffers an adjacently tagged enum if its payload arrives before
// the tag. Its buffer cannot represent u128 identifiers. Preserve the raw
// payload (including duplicate keys) and retry in tag-first order.
fn decode(bytes: &[u8]) -> serde_json::Result<ClientFrame> {
    #[derive(serde::Deserialize, serde::Serialize)]
    #[serde(deny_unknown_fields)]
    struct Wire<'a> {
        #[serde(rename = "type")]
        kind: String,
        #[serde(borrow)]
        data: &'a serde_json::value::RawValue,
    }
    match serde_json::from_slice(bytes) {
        Ok(frame) => Ok(frame),
        Err(err) => {
            let Ok(wire) = serde_json::from_slice::<Wire<'_>>(bytes) else {
                return Err(err);
            };
            serde_json::from_slice(&serde_json::to_vec(&wire)?)
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use golem_core::protocol::ServerFrame;
    use golem_core::types::*;

    /// Both directions over one text message, ids included.
    ///
    /// [`EffectId`] is a `u128` newtype, which is why the frames are
    /// adjacently tagged — serde's internally tagged form buffers through a
    /// type that cannot hold one. A codec that re-tagged them on the way out
    /// would fail exactly here, and nowhere earlier.
    #[test]
    fn a_frame_survives_the_round_trip_with_its_ids() {
        let env = Envelope {
            session: SessionKey::new(
                TenantId::from_raw(1),
                SubjectId::from_raw(2),
                SessionId::from_raw(3),
            ),
            seq: Seq::from_raw(9),
            index: 4,
            timestamp_ms: Some(1_733_800_000_000),
            frame: ServerFrame::ToolBackgrounded {
                effect: EffectId::new(
                    SessionId::from_raw(3),
                    EpochId::INITIAL,
                    Seq::from_raw(1),
                    EffectPath::root(0),
                ),
            },
        };
        let msg = to_message(&env).expect("encode");
        let text = match &msg {
            Message::Text(t) => t.to_string(),
            other => panic!("expected text, got {other:?}"),
        };
        assert_eq!(
            serde_json::from_str::<Envelope>(&text).expect("decode"),
            env
        );
    }

    #[test]
    fn a_client_frame_decodes_and_junk_is_refused() {
        let frame = ClientFrame::Cancel {
            client_msg_id: ClientMsgId::from_raw(1),
        };
        let text = serde_json::to_string(&frame).expect("encode");
        assert_eq!(
            from_message(Message::Text(text.into())).expect("decode"),
            Some(frame)
        );
        assert!(
            from_message(Message::Text("{".into())).is_err(),
            "a half-written frame is not a frame"
        );
        assert_eq!(
            from_message(Message::Pong(Vec::new().into())).expect("ok"),
            None,
            "a pong is the socket talking, not the client"
        );
    }
    #[test]
    fn message_decodes_max_client_id_from_text_and_binary() {
        let raw = r#"{"data":{"client_msg_id":340282366920938463463374607431768211455,"text":"one","interrupt":false},"type":"message"}"#;
        let expected = ClientFrame::Message {
            client_msg_id: ClientMsgId::from_raw(u128::MAX),
            text: "one".into(),
            interrupt: false,
            attachments: vec![],
        };
        assert_eq!(
            from_message(Message::Text(raw.into())).expect("text decode"),
            Some(expected.clone())
        );
        assert_eq!(
            from_message(Message::Binary(raw.as_bytes().to_vec().into())).expect("binary decode"),
            Some(expected)
        );
    }

    #[test]
    fn client_frame_rejects_duplicate_and_unknown_envelope_fields() {
        let duplicate = r#"{"type":"message","type":"message","data":{"text":"one","interrupt":false,"client_msg_id":1}}"#;
        let unknown = r#"{"type":"message","data":{"text":"one","interrupt":false,"client_msg_id":1},"extra":true}"#;
        assert!(from_message(Message::Text(duplicate.into())).is_err());
        assert!(from_message(Message::Text(unknown.into())).is_err());
    }
}
