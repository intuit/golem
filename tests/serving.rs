use std::{
    net::TcpListener,
    process::{Child, Command, Stdio},
    time::Duration,
};

use futures::{SinkExt, StreamExt};
use serde_json::{json, Value};
use tokio_tungstenite::{connect_async, tungstenite::client::IntoClientRequest};

const TOKEN: &str = "integration-test-token-with-at-least-32-chars";

fn port() -> u16 {
    TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

fn cli() -> Command {
    Command::new(env!("CARGO_BIN_EXE_golem"))
}

fn init(dir: &std::path::Path) {
    let status = cli()
        .args(["init", dir.to_str().unwrap()])
        .status()
        .unwrap();
    assert!(status.success(), "golem init failed");
}

async fn wait_http(url: &str, child: &mut Child) {
    let client = reqwest::Client::new();
    for _ in 0..100 {
        if child.try_wait().unwrap().is_some() {
            panic!("golem serve exited before becoming ready");
        }
        if client.get(url).send().await.is_ok() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    panic!("server did not become ready");
}

struct ChildGuard(Child);

impl ChildGuard {
    fn kill(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        self.kill();
    }
}

fn serve(
    agent: &std::path::Path,
    db: &std::path::Path,
    bind: &str,
    envs: &[(&str, &str)],
) -> Child {
    let mut cmd = cli();
    cmd.args([
        "serve",
        "--agent",
        agent.to_str().unwrap(),
        "--bind",
        bind,
        "--database",
        &format!("sqlite:{}", db.display()),
    ])
    .env("GOLEM_TOKEN", TOKEN)
    .env("GOLEM_MODEL", "mock")
    .env("GOLEM_BASE_URL", "http://127.0.0.1:1/v1");
    for (key, value) in envs {
        cmd.env(key, value);
    }
    cmd.stdout(Stdio::null())
        .stderr(Stdio::inherit())
        .spawn()
        .unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn serves_authenticated_websocket_and_persists_replayable_session() {
    let model_listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
        .await
        .unwrap();
    let model_port = model_listener.local_addr().unwrap().port();
    let (model_tx, mut model_rx) = tokio::sync::mpsc::unbounded_channel::<String>();
    let app = axum::Router::new().route(
        "/v1/chat/completions",
        axum::routing::post(move |body: axum::body::Bytes| {
            let tx = model_tx.clone();
            async move {
                let body = String::from_utf8_lossy(&body).into_owned();
                let _ = tx.send(body);
            axum::Json(json!({"choices":[{"message":{"role":"assistant","content":"mock reply"},"finish_reason":"stop"}]}))
            }
        }),
    );
    tokio::spawn(async move {
        axum::serve(model_listener, app).await.unwrap();
    });

    let tmp = tempfile::tempdir().unwrap();
    let agent = tmp.path().join("agent");
    init(&agent);
    let db = tmp.path().join("sessions.db");
    let bind_port = port();
    let bind = format!("127.0.0.1:{bind_port}");
    let mut child = ChildGuard(serve(
        &agent,
        &db,
        &bind,
        &[(
            "GOLEM_BASE_URL",
            &format!("http://127.0.0.1:{model_port}/v1"),
        )],
    ));
    wait_http(&format!("http://{bind}/healthz"), &mut child.0).await;

    for auth in [None, Some("Bearer wrong-token")] {
        let mut unauthorized = format!("ws://{bind}/v1/sessions/1/ws")
            .into_client_request()
            .unwrap();
        if let Some(auth) = auth {
            unauthorized
                .headers_mut()
                .insert("Authorization", auth.parse().unwrap());
        }
        assert!(
            connect_async(unauthorized).await.is_err(),
            "unauthorized websocket must be rejected"
        );
    }

    let mut req = format!("ws://{bind}/v1/sessions/1/ws")
        .into_client_request()
        .unwrap();
    req.headers_mut()
        .insert("Authorization", format!("Bearer {TOKEN}").parse().unwrap());
    let (mut ws, _) = connect_async(req).await.unwrap();
    let message =
        json!({"type":"message","data":{"text":"hello","interrupt":false,"client_msg_id":1}})
            .to_string();
    ws.send(tokio_tungstenite::tungstenite::Message::Text(message))
        .await
        .unwrap();
    let mut got_reply = false;
    let mut got_terminal = false;
    for _ in 0..12 {
        let frame = tokio::time::timeout(Duration::from_secs(10), ws.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        if let Ok(text) = frame.into_text() {
            let event: Value = serde_json::from_str(&text).unwrap();
            if event.to_string().contains("mock reply") {
                got_reply = true;
            }
            if event.to_string().contains("terminal") {
                got_terminal = true;
                break;
            }
        }
    }
    assert!(got_reply, "expected model response over websocket");
    assert!(got_terminal, "expected terminal event over websocket");
    // Exercise CLI reruns while the server and mock model are online.
    let rerun = cli()
        .args([
            "rerun",
            "--server",
            &format!("http://{bind}"),
            "--session",
            "1",
            "--message",
            "again",
            "--runs",
            "2",
            "--timeout-secs",
            "12",
        ])
        .env("GOLEM_TOKEN", TOKEN)
        .output()
        .unwrap();
    assert!(
        rerun.status.success(),
        "golem rerun failed: {}",
        String::from_utf8_lossy(&rerun.stderr)
    );
    let rows: Vec<Value> = String::from_utf8_lossy(&rerun.stdout)
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(rows.len(), 3);
    assert_eq!(rows[0]["text"], "mock reply");
    assert_eq!(rows[1]["text"], "mock reply");
    assert_ne!(rows[0]["session"], rows[1]["session"]);
    assert_eq!(rows[2]["runs"], 2);
    assert!(
        model_rx.try_recv().is_ok(),
        "mock model did not receive a request"
    );
    let _ = ws.close(None).await;
    child.kill();

    let run_db = tmp.path().join("run.db");
    let run = cli()
        .args([
            "run",
            "--agent",
            agent.to_str().unwrap(),
            "--database",
            &format!("sqlite:{}", run_db.display()),
            "--session",
            "2",
            "hello",
        ])
        .env("GOLEM_MODEL", "mock")
        .env(
            "GOLEM_BASE_URL",
            format!("http://127.0.0.1:{model_port}/v1"),
        )
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "golem run failed: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert!(String::from_utf8_lossy(&run.stdout).contains("mock reply"));
    let run_again = cli()
        .args([
            "run",
            "--agent",
            agent.to_str().unwrap(),
            "--database",
            &format!("sqlite:{}", run_db.display()),
            "--session",
            "2",
            "again",
        ])
        .env("GOLEM_MODEL", "mock")
        .env(
            "GOLEM_BASE_URL",
            format!("http://127.0.0.1:{model_port}/v1"),
        )
        .output()
        .unwrap();
    assert!(
        run_again.status.success(),
        "second golem run failed: {}",
        String::from_utf8_lossy(&run_again.stderr)
    );

    let sessions = cli()
        .args([
            "session",
            "list",
            "--database",
            &format!("sqlite:{}", db.display()),
        ])
        .output()
        .unwrap();
    assert!(
        sessions.status.success(),
        "session list failed: {}",
        String::from_utf8_lossy(&sessions.stderr)
    );
    assert!(!sessions.stdout.is_empty());
    let replay = cli()
        .args([
            "session",
            "replay",
            "1",
            "--database",
            &format!("sqlite:{}", db.display()),
        ])
        .output()
        .unwrap();
    assert!(
        replay.status.success(),
        "session replay failed: {}",
        String::from_utf8_lossy(&replay.stderr)
    );
    assert!(!replay.stdout.is_empty());
    let fork = cli()
        .args([
            "session",
            "fork",
            "1",
            "77",
            "--database",
            &format!("sqlite:{}", db.display()),
        ])
        .output()
        .unwrap();
    assert!(
        fork.status.success(),
        "session fork failed: {}",
        String::from_utf8_lossy(&fork.stderr)
    );
    let explain = cli()
        .args([
            "session",
            "explain",
            "1",
            "--database",
            &format!("sqlite:{}", db.display()),
        ])
        .output()
        .unwrap();
    assert!(
        explain.status.success(),
        "session explain failed: {}",
        String::from_utf8_lossy(&explain.stderr)
    );
    let missing = cli()
        .args([
            "session",
            "explain",
            "999",
            "--database",
            &format!("sqlite:{}", db.display()),
        ])
        .output()
        .unwrap();
    assert!(!missing.status.success());
}

#[test]
fn serve_refuses_missing_or_short_credentials() {
    let tmp = tempfile::tempdir().unwrap();
    let agent = tmp.path().join("agent");
    init(&agent);
    for token in [None, Some("short")] {
        let mut cmd = cli();
        cmd.args([
            "serve",
            "--agent",
            agent.to_str().unwrap(),
            "--bind",
            &format!("127.0.0.1:{}", port()),
            "--database",
            &format!("sqlite:{}", tmp.path().join("bad.db").display()),
        ])
        .env_remove("GOLEM_TOKEN")
        .env("GOLEM_MODEL", "mock")
        .env("GOLEM_BASE_URL", "http://127.0.0.1:1/v1");
        if let Some(token) = token {
            cmd.env("GOLEM_TOKEN", token);
        }
        let out = cmd.output().unwrap();
        assert!(
            !out.status.success(),
            "invalid credentials must refuse startup"
        );
    }
}
