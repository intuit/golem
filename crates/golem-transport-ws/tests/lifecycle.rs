use std::{sync::Arc, time::Duration};

use axum::{routing::get, Router};
use tokio::{
    net::TcpListener,
    sync::{oneshot, Notify},
    time::timeout,
};

const TEST_TIMEOUT: Duration = Duration::from_secs(5);

async fn spawn_server(
    app: Router,
) -> (
    String,
    oneshot::Sender<()>,
    tokio::task::JoinHandle<anyhow::Result<()>>,
) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let (shutdown_tx, shutdown_rx) = oneshot::channel();
    let server = tokio::spawn(golem_transport_ws::serve_with_shutdown(
        listener,
        app,
        async move {
            let _ = shutdown_rx.await;
        },
    ));
    (format!("http://{address}"), shutdown_tx, server)
}

#[tokio::test]
async fn with_probes_adds_health_readiness_version_and_preserves_routes() {
    let app = golem_transport_ws::with_probes(
        Router::new().route("/existing", get(|| async { "still here" })),
    );
    let (base, shutdown, server) = spawn_server(app).await;
    let client = reqwest::Client::new();

    for path in ["/healthz", "/readyz"] {
        let response = timeout(TEST_TIMEOUT, client.get(format!("{base}{path}")).send())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(response.status(), reqwest::StatusCode::OK);
        assert_eq!(response.text().await.unwrap(), "ok");
    }

    let response = timeout(TEST_TIMEOUT, client.get(format!("{base}/version")).send())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(response.status(), reqwest::StatusCode::OK);
    assert_eq!(response.text().await.unwrap(), env!("CARGO_PKG_VERSION"));

    let response = timeout(TEST_TIMEOUT, client.get(format!("{base}/existing")).send())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(response.status(), reqwest::StatusCode::OK);
    assert_eq!(response.text().await.unwrap(), "still here");

    shutdown.send(()).unwrap();
    timeout(TEST_TIMEOUT, server)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
}

#[tokio::test]
async fn serve_with_shutdown_finishes_an_in_flight_request_before_exiting() {
    let started = Arc::new(Notify::new());
    let finish = Arc::new(Notify::new());
    let handler_started = Arc::clone(&started);
    let handler_finish = Arc::clone(&finish);
    let app = Router::new().route(
        "/slow",
        get(move || async move {
            handler_started.notify_one();
            handler_finish.notified().await;
            "finished"
        }),
    );
    let (base, shutdown, server) = spawn_server(app).await;
    let client = reqwest::Client::new();
    let request = tokio::spawn(async move { client.get(format!("{base}/slow")).send().await });

    timeout(TEST_TIMEOUT, started.notified()).await.unwrap();
    shutdown.send(()).unwrap();
    // Shutdown has started while the handler is still blocked. Letting the
    // handler finish proves graceful shutdown waits for active requests.
    finish.notify_one();

    let response = timeout(TEST_TIMEOUT, request)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(response.status(), reqwest::StatusCode::OK);
    assert_eq!(response.text().await.unwrap(), "finished");
    timeout(TEST_TIMEOUT, server)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
}
