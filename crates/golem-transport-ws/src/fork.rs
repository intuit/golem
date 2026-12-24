//! `POST /v1/sessions/{id}/fork`: a new session holding one session's
//! history.
//!
//! Its own router rather than a field on [`crate::Deps`], so a composition
//! opts in by merging it beside [`crate::router`] and existing ones compile
//! unchanged. It needs the journal, which `Deps` does not carry, and the
//! live-session registry. The child is [reserved](Registry::reserve) for the
//! whole fork, so an attach cannot spawn an actor over a half-written
//! journal; a child already open or being forked into is a 409.
//!
//! The rule — where a session may be cut, and what the child records — is
//! [`golem_core::runtime::fork`]'s. This module authenticates, names both
//! sessions from the verified principal, and turns refusals into statuses
//! with a [`ForkRefusal`] body.

use std::sync::Arc;

use axum::extract::{Path, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use golem_core::identity::IdentityPort;
use golem_core::journal::{JournalError, JournalPort};
use golem_core::protocol::{ForkRefusal, ForkRefusalCode, ForkRequest, ForkResponse};
use golem_core::runtime::ForkError;

use crate::registry::Registry;

/// What the handler needs, behind one `Arc`.
struct Forking<J, I> {
    identity: I,
    journal: J,
    registry: Arc<Registry>,
}

/// The fork route, for a composition to merge beside its session sockets.
///
/// Pass the registry [`crate::router`] returned: the route reserves the child
/// in it for the length of the fork.
pub fn router<J, I>(identity: I, journal: J, registry: Arc<Registry>) -> Router
where
    J: JournalPort + Clone + Send + Sync + 'static,
    I: IdentityPort + Send + Sync + 'static,
{
    Router::new()
        .route("/v1/sessions/{session}/fork", post(fork::<J, I>))
        .with_state(Arc::new(Forking {
            identity,
            journal,
            registry,
        }))
}

async fn fork<J, I>(
    State(app): State<Arc<Forking<J, I>>>,
    Path(session): Path<u128>,
    headers: HeaderMap,
    Json(request): Json<ForkRequest>,
) -> Response
where
    J: JournalPort + Clone + Send + Sync + 'static,
    I: IdentityPort + Send + Sync + 'static,
{
    let bearer = headers
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok());
    let Ok(principal) = crate::auth::principal_of(&app.identity, bearer) else {
        return refuse(
            StatusCode::UNAUTHORIZED,
            ForkRefusalCode::Unauthenticated,
            "unauthenticated",
        );
    };
    // Both from the principal, so a fork can name only its own sessions.
    let parent = crate::auth::session_key(&principal, session);
    let child = crate::auth::session_key(&principal, request.child.raw());
    let Some(reservation) = app.registry.reserve(child) else {
        return refuse(
            StatusCode::CONFLICT,
            ForkRefusalCode::ChildOpen,
            "the child session is already open, or another fork is creating it",
        );
    };
    let journal = app.journal.clone();
    // The journal port is synchronous; keep its round trips off the runtime.
    // The reservation goes with the work, so it outlives a dropped request.
    let forked = tokio::task::spawn_blocking(move || {
        let forked = golem_core::runtime::fork(&journal, parent, request.at_seq, child);
        drop(reservation);
        forked
    })
    .await;
    match forked {
        Ok(Ok(f)) => Json(ForkResponse {
            child: f.child.session,
            at_seq: f.at_seq,
        })
        .into_response(),
        Ok(Err(e)) => {
            let (status, code) = classify(&e);
            refuse(status, code, &e.to_string())
        }
        Err(_) => refuse(
            StatusCode::INTERNAL_SERVER_ERROR,
            ForkRefusalCode::Internal,
            "the fork did not finish",
        ),
    }
}

fn refuse(status: StatusCode, code: ForkRefusalCode, message: &str) -> Response {
    let body = ForkRefusal {
        code,
        message: message.to_string(),
    };
    (status, Json(body)).into_response()
}

/// The status and code a client can act on for each refusal.
fn classify(e: &ForkError) -> (StatusCode, ForkRefusalCode) {
    match e {
        ForkError::NoRestPoint(_) => (
            StatusCode::UNPROCESSABLE_ENTITY,
            ForkRefusalCode::NoRestPoint,
        ),
        ForkError::Unreadable => (
            StatusCode::UNPROCESSABLE_ENTITY,
            ForkRefusalCode::Unreadable,
        ),
        ForkError::OtherPrincipal => (StatusCode::FORBIDDEN, ForkRefusalCode::OtherPrincipal),
        ForkError::Journal(JournalError::ForkRefused(_)) => {
            (StatusCode::CONFLICT, ForkRefusalCode::ChildRefused)
        }
        ForkError::Journal(_) => (
            StatusCode::SERVICE_UNAVAILABLE,
            ForkRefusalCode::Unavailable,
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A client retries a 503 and gives up on the rest, so only a store
    /// that failed may read as one.
    #[test]
    fn only_a_failing_store_reads_as_unavailable() {
        assert_eq!(
            classify(&ForkError::Journal(JournalError::Unavailable("down"))),
            (
                StatusCode::SERVICE_UNAVAILABLE,
                ForkRefusalCode::Unavailable
            )
        );
        assert_eq!(
            classify(&ForkError::Journal(JournalError::ForkRefused("taken"))),
            (StatusCode::CONFLICT, ForkRefusalCode::ChildRefused)
        );
        assert_eq!(
            classify(&ForkError::NoRestPoint(4)),
            (
                StatusCode::UNPROCESSABLE_ENTITY,
                ForkRefusalCode::NoRestPoint
            )
        );
        assert_eq!(
            classify(&ForkError::OtherPrincipal),
            (StatusCode::FORBIDDEN, ForkRefusalCode::OtherPrincipal)
        );
    }
}
