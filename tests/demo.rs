use std::{
    fs,
    process::{Child, Command, Stdio},
    time::Duration,
};

use futures::{SinkExt, StreamExt};
use serde_json::{json, Value};
use tokio_tungstenite::{connect_async, tungstenite::client::IntoClientRequest};

fn cli() -> Command {
    Command::new(env!("CARGO_BIN_EXE_golem"))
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

async fn wait_http(url: &str, child: &mut Child) {
    let client = reqwest::Client::new();
    for _ in 0..100 {
        if child.try_wait().unwrap().is_some() {
            panic!("demo exited before becoming ready");
        }
        if let Ok(response) = client.get(url).send().await {
            if response.status().is_success() {
                return;
            }
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    panic!("demo did not become ready");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn demo_serves_health_and_websocket_on_ephemeral_loopback() {
    let mut child = cli()
        .args(["demo", "--bind", "127.0.0.1:0"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let mut line = String::new();
    std::io::BufRead::read_line(
        &mut std::io::BufReader::new(child.stdout.take().unwrap()),
        &mut line,
    )
    .unwrap();
    let address = line
        .split("ws://")
        .nth(1)
        .unwrap()
        .split('/')
        .next()
        .unwrap();
    let mut guard = ChildGuard(child);
    wait_http(&format!("http://{address}/healthz"), &mut guard.0).await;
    let mut req = format!("ws://{address}/v1/sessions/1/ws")
        .into_client_request()
        .unwrap();
    req.headers_mut()
        .insert("Authorization", "Bearer demo".parse().unwrap());
    let (mut ws, _) = connect_async(req).await.unwrap();
    ws.send(
        json!({"type":"message","data":{"text":"hello","interrupt":false,"client_msg_id":1}})
            .to_string()
            .into(),
    )
    .await
    .unwrap();
    let mut reply = false;
    let mut terminal = false;
    for _ in 0..12 {
        let frame = tokio::time::timeout(Duration::from_secs(5), ws.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        if let Ok(text) = frame.into_text() {
            let event: Value = serde_json::from_str(&text).unwrap();
            reply |= event.to_string().contains("Hello from Golem!");
            terminal |= event.to_string().contains("terminal");
            if terminal {
                break;
            }
        }
    }
    assert!(reply, "expected demo response");
    assert!(terminal, "expected terminal event");
    let _ = ws.close(None).await;
}

#[test]
fn demo_refuses_non_loopback_bind() {
    let out = cli()
        .args(["demo", "--bind", "0.0.0.0:0"])
        .output()
        .unwrap();
    assert!(!out.status.success());
}

#[test]
fn run_rejects_invalid_input_configuration_and_prompt_lock_without_remote_calls() {
    let temp = tempfile::tempdir().unwrap();
    let agent = temp.path().join("agent");
    let init = cli()
        .args(["init", agent.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(init.status.success());

    let run = |message: &str, extra: &[(&str, &str)]| {
        let mut cmd = cli();
        cmd.args([
            "run",
            "--agent",
            agent.to_str().unwrap(),
            "--database",
            &format!("sqlite:{}", temp.path().join("run.db").display()),
            "--session",
            "3",
            message,
        ]);
        cmd.env("GOLEM_MODEL", "mock")
            .env("GOLEM_BASE_URL", "http://127.0.0.1:1/v1");
        cmd.env_remove("GOLEM_API_KEY")
            .env_remove("OPENAI_API_KEY")
            .env_remove("ANTHROPIC_API_KEY");
        for (key, value) in extra {
            cmd.env(key, value);
        }
        cmd.output().unwrap()
    };

    for (message, env, expected) in [
        ("", &[][..], "nonempty message"),
        (
            "hello",
            &[("GOLEM_PROVIDER", "unknown")][..],
            "GOLEM_PROVIDER",
        ),
        (
            "hello",
            &[("GOLEM_RUN_CODE", "invalid")][..],
            "GOLEM_RUN_CODE",
        ),
    ] {
        let output = run(message, env);
        assert!(!output.status.success());
        assert!(String::from_utf8_lossy(&output.stderr).contains(expected));
    }

    let bless = cli()
        .args(["agent", "prompt", agent.to_str().unwrap(), "--bless"])
        .output()
        .unwrap();
    assert!(bless.status.success());
    fs::write(agent.join("prompt.md"), "edited after blessing\n").unwrap();
    let output = run("hello", &[]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("prompt.lock"));
}
