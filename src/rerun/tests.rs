use super::*;
use golem_core::identity::{Principal, PrincipalKind, StaticIdentity};
use golem_core::journal::{DecodedEvent, JournalPort, MemoryJournal};
use golem_core::model::{ModelError, ModelEvent, ModelPort, Turn};
use golem_core::protocol::{Detail, Disclosure};
use golem_core::types::{
    BudgetAllowance, Class, EventBody, SessionKey, SubjectId, TenantId, TrustedScope,
};
use std::sync::{Arc, Mutex};

const TIMEOUT: Duration = Duration::from_secs(10);

/// Calls `search`, then answers, on every turn of every session.
#[derive(Default)]
struct SearchThenAnswer {
    calls: Mutex<u32>,
}

impl ModelPort for SearchThenAnswer {
    fn complete(&self, _turns: &[Turn]) -> Result<Vec<ModelEvent>, ModelError> {
        let mut n = self
            .calls
            .lock()
            .map_err(|_| ModelError::Unavailable("poisoned".to_string()))?;
        *n += 1;
        Ok(if *n % 2 == 1 {
            vec![
                ModelEvent::ToolUse {
                    capability: CapabilityId::Search,
                    args: serde_json::json!({}),
                    block: 0,
                },
                ModelEvent::End,
            ]
        } else {
            vec![
                ModelEvent::Text {
                    text: "found it".to_string(),
                },
                ModelEvent::End,
            ]
        })
    }
}

fn key(session: u128) -> SessionKey {
    SessionKey::new(
        TenantId::from_raw(1),
        SubjectId::from_raw(1),
        SessionId::from_raw(session),
    )
}

fn identity() -> StaticIdentity {
    StaticIdentity {
        principal: Principal {
            kind: PrincipalKind::User,
            tenant: TenantId::from_raw(1),
            subject: SubjectId::from_raw(1),
        },
    }
}

/// A replica with the fork route, on port zero.
async fn serve() -> (Server, MemoryJournal) {
    serve_with(Duration::ZERO).await
}

/// The same, with a `search` that takes `delay` to answer.
async fn serve_with(delay: Duration) -> (Server, MemoryJournal) {
    let journal = MemoryJournal::new();
    let sessions_journal = journal.clone();
    let sessions: golem_transport_ws::Sessions<SearchThenAnswer, MemoryJournal> =
        Arc::new(move |key: SessionKey| {
            let mut tools = golem_session::tools::Tools::new();
            tools
                .add_text("search", move |_| async move {
                    tokio::time::sleep(delay).await;
                    "a result".to_string()
                })
                .expect("register");
            golem_session::Config {
                prompt_config: Default::default(),
                resolutions: None,
                model: SearchThenAnswer::default(),
                journal: sessions_journal.clone(),
                key,
                scope: TrustedScope::resolve(key.tenant, key.subject, key.session, Vec::new(), 0),
                prompt: "be brief".to_string(),
                tools,
                sandbox: None,
                model_budget: 64,
                cap_budget: 64,
                child_allowance: BudgetAllowance::new(0, 0),
                max_delegations: 0,
                queue_deadline: golem_session::QUEUE_DEADLINE,
                replay_turns: golem_session::REPLAY_TURNS,
                disclose: Disclosure {
                    content: Class::CustomerContent,
                    detail: Detail::default(),
                },
                memory: golem_session::Memory::default(),
                retool: None,
                trace: Default::default(),
            }
        });
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (router, registry) = golem_transport_ws::router(
        golem_transport_ws::Config {
            bind: addr,
            max_sessions: 16,
            idle_ttl: Duration::from_secs(60),
            send_queue: 256,
            ring: 1024,
            max_connection_age: Duration::from_secs(3600),
            heartbeat: Duration::from_secs(30),
        },
        golem_transport_ws::Deps {
            identity: identity(),
            sessions,
        },
    );
    let router = router.merge(golem_transport_ws::fork::router(
        identity(),
        journal.clone(),
        registry,
    ));
    tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });
    (
        Server {
            base: format!("http://{addr}"),
            bearer: "test-token".to_string(),
        },
        journal,
    )
}

/// Every run starts from the same moment in a fresh fork, so each one
/// does the whole turn, and the parent never moves.
#[tokio::test]
async fn every_run_is_a_fresh_fork_of_the_same_moment() {
    let (server, journal) = serve().await;
    let parent = setup(&server, &["hello".to_string()], TIMEOUT)
        .await
        .unwrap();
    let before = journal.load(key(parent)).unwrap().len() as u64;

    let runs = rerun(
        &server,
        &Plan {
            parent,
            at_seq: Seq::from_raw(u64::MAX),
            message: "again".to_string(),
            runs: 2,
            timeout: TIMEOUT,
        },
    )
    .await
    .unwrap();

    assert_eq!(runs.len(), 2);
    assert_ne!(runs[0].session, runs[1].session);
    for run in &runs {
        assert_eq!(run.terminal, Some(Terminal::Achieved), "{run:?}");
        assert_eq!(
            run.calls,
            vec![Call {
                capability: CapabilityId::Search,
                args: serde_json::json!({}),
            }],
            "{run:?}"
        );
        assert!(run.text.contains("found it"), "{run:?}");
        assert!(run.errors.is_empty(), "{run:?}");
        assert!(run.forked_at > 0 && run.forked_at <= before, "{run:?}");
    }
    assert_eq!(
        journal.load(key(parent)).unwrap().len() as u64,
        before,
        "the parent never moves"
    );
    let summary = summarize(&runs);
    assert_eq!(summary.ended, 2);
    assert_eq!(summary.call_sequences.get("search"), Some(&2));
}

/// This client has no TLS. An `https` base used to pass the forks
/// through and fail only at the socket, leaving a fork behind per try.
#[tokio::test]
async fn an_https_server_is_refused_before_anything_is_forked() {
    let (server, journal) = serve().await;
    let parent = setup(&server, &["hello".to_string()], TIMEOUT)
        .await
        .unwrap();
    let tls = Server {
        base: server.base.replacen("http://", "https://", 1),
        ..server
    };

    let err = rerun(
        &tls,
        &Plan {
            parent,
            at_seq: Seq::from_raw(u64::MAX),
            message: "again".to_string(),
            runs: 1,
            timeout: TIMEOUT,
        },
    )
    .await
    .expect_err("no TLS, so no https");
    assert!(err.to_string().contains("http://"), "{err}");
    assert_eq!(journal.list_keys().unwrap(), vec![key(parent)]);
}

/// No lines means no session was ever opened, so there is nothing to
/// fork; a session id for it would only fail later, at the fork.
#[tokio::test]
async fn an_empty_setup_script_is_refused() {
    let (server, _journal) = serve().await;
    assert!(setup(&server, &[], TIMEOUT).await.is_err());
}

/// A run still going at its timeout is cancelled, and the next fork
/// waits for it to stop, so two runs never share the model gateway.
#[tokio::test]
async fn a_run_that_times_out_stops_before_the_next_begins() {
    let (server, journal) = serve_with(Duration::from_secs(2)).await;
    let parent = setup(&server, &["hello".to_string()], TIMEOUT)
        .await
        .unwrap();

    let runs = rerun(
        &server,
        &Plan {
            parent,
            at_seq: Seq::from_raw(u64::MAX),
            message: "again".to_string(),
            runs: 2,
            timeout: Duration::from_millis(300),
        },
    )
    .await
    .unwrap();

    for run in &runs {
        assert!(run.timed_out && run.terminal.is_none(), "{run:?}");
        let rows = journal.load(key(run.session)).unwrap();
        let bodies: Vec<&EventBody> = rows
            .iter()
            .filter_map(|row| match row {
                DecodedEvent::Known(e) => Some(&e.body),
                DecodedEvent::Unknown { .. } => None,
            })
            .collect();
        let cancelled = bodies
            .iter()
            .position(|b| matches!(b, EventBody::Cancel { .. }))
            .unwrap_or_else(|| panic!("{} was cancelled", run.session));
        assert!(
            bodies[cancelled..]
                .iter()
                .any(|b| matches!(b, EventBody::Terminal { .. })),
            "{} stopped before the next run: {bodies:?}",
            run.session
        );
    }
}
