//! One contract, checked against every adapter.
//!
//! This port has one rule and it is absolute: **it always answers**. The
//! reducer folds exactly one result per tool call, and it has no way to
//! invent one. An adapter that panicked, or that answered about a different
//! capability than it was asked about, would strand the call — so every
//! adapter is held to this suite rather than to whatever its own tests
//! happened to cover.
//!
//! Note what is deliberately *not* checked here: the class and trust an
//! adapter puts on its result. [`stamp`](crate::capabilities::stamp) raises
//! those from the registered declaration on the way back precisely because an
//! adapter is not trusted to label its own output, so a suite that asserted
//! the adapter's labels would be checking a value nothing downstream reads.

#![allow(clippy::unwrap_used)]

use crate::capabilities::{Call, CapabilityPort};
use crate::types::*;

/// Argument shapes an adapter must survive.
///
/// The model fills these in, so they are untrusted: a capability's schema
/// describes what it wants, not what will arrive. Every one of these is a
/// plausible thing to receive from a model that has misread a schema.
pub fn every_argument_shape() -> Vec<serde_json::Value> {
    vec![
        serde_json::Value::Null,
        serde_json::json!({}),
        serde_json::json!([]),
        serde_json::json!("a bare string"),
        serde_json::json!(0),
        // Right key, wrong type.
        serde_json::json!({ "query": 42 }),
        // Keys nothing declares.
        serde_json::json!({ "unexpected": { "deeply": { "nested": true } } }),
        // Text that would matter if anything interpolated it.
        serde_json::json!({ "query": "'; drop table journal; --" }),
    ]
}

fn request(capability: CapabilityId, args: serde_json::Value) -> DispatchRequest {
    DispatchRequest {
        effect: EffectId::new(
            SessionId::from_raw(1),
            EpochId::INITIAL,
            Seq::from_raw(1),
            EffectPath::root(0),
        ),
        capability,
        args,
        initiator_is_model: true,
        nested: false,
        pc_label: FlowLabel::operational_trusted(),
        arg_label: FlowLabel::operational_trusted(),
        classification_ceiling: Class::Sensitive,
        mutating: false,
        block: BlockIndex::from_raw(0),
    }
}

fn scope() -> TrustedScope {
    TrustedScope::resolve(
        TenantId::from_raw(1),
        SubjectId::from_raw(2),
        SessionId::from_raw(1),
        vec!["**".to_string()],
        1 << 20,
    )
}

/// Run the totality rule against one adapter, for every capability it serves.
///
/// `serves` is what the adapter claims to handle. Pass the ids the registry
/// will route to it; an adapter is not required to recognise anything else,
/// but it *is* required to answer about it — see
/// [`answers_about_capabilities_it_does_not_serve`].
pub fn suite<P: CapabilityPort>(p: &P, serves: &[CapabilityId]) {
    let scope = scope();
    for id in serves {
        for args in every_argument_shape() {
            let request = request(*id, args.clone());
            let result = p.execute(&Call {
                request: &request,
                scope: &scope,
            });

            // The answer is about the question. A result naming a different
            // capability would be folded against the wrong tool call.
            assert_eq!(
                result.capability, *id,
                "adapter answered about {:?} when asked about {id:?} with {args}",
                result.capability
            );

            // Failure is a value, not a control-flow escape. The signature
            // already forbids `Err`; what this reaches is the adapter that
            // would rather panic than describe a bad argument.
            assert!(
                matches!(result.outcome, Outcome::Ok | Outcome::Failed),
                "unexpected outcome {:?} for {id:?} with {args}",
                result.outcome
            );
        }
    }
}

/// An unrecognised capability is answered, not escaped from.
///
/// Names resolve only through the registry, so in a wired system this should
/// be unreachable.
/// It is checked anyway because the cost of being wrong is a session that
/// waits forever on a result the reducer cannot synthesise, and because a
/// pack that is swapped at link time can leave a route pointing at an adapter
/// that no longer serves it.
pub fn answers_about_capabilities_it_does_not_serve<P: CapabilityPort>(
    p: &P,
    unserved: CapabilityId,
) {
    let request = request(unserved, serde_json::json!({}));
    let result = p.execute(&Call {
        request: &request,
        scope: &scope(),
    });
    assert_eq!(result.capability, unserved);
}
