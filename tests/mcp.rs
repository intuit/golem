#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::{
    fs,
    io::{Read, Write},
    net::TcpListener,
    path::Path,
    process::{Command, Output},
    thread,
};

fn cli(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_golem"))
        .args(args)
        .env_remove("GOLEM_MCP_LOCAL_TOKEN")
        .env("GOLEM_MCP_LOCAL_TOKEN", "test-secret")
        .output()
        .unwrap()
}

fn agent(dir: &Path, port: u16, auth: &str) {
    fs::create_dir_all(dir).unwrap();
    fs::write(dir.join("agent.toml"), "[agent]\nid='mcp-fixture'\n[soul]\nprompt=['prompt.md']\n[hands]\nmcp='mcp.toml'\ntools=['echo']\n[budget]\nmodel_calls=12\ntool_calls=24\n").unwrap();
    fs::write(dir.join("prompt.md"), "Test.\n").unwrap();
    fs::write(dir.join("mcp.toml"), format!("[servers.local]\nurl='http://127.0.0.1:{port}/mcp'\n[servers.local.auth]\nkind='bearer'\ntoken_env='{auth}'\n[servers.local.tools.echo]\ndescription='echo'\nmutating=false\n")).unwrap();
}

fn server(request_count: usize) -> (u16, thread::JoinHandle<Vec<String>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let handle = thread::spawn(move || {
        let mut seen = Vec::new();
        for _ in 0..request_count {
            listener.set_nonblocking(true).unwrap();
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            let (mut stream, _) = loop {
                match listener.accept() {
                    Ok(pair) => break pair,
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        assert!(
                            std::time::Instant::now() < deadline,
                            "timed out waiting for MCP request"
                        );
                        thread::sleep(std::time::Duration::from_millis(10))
                    }
                    Err(e) => panic!("accept failed: {e}"),
                }
            };
            stream
                .set_read_timeout(Some(std::time::Duration::from_secs(3)))
                .unwrap();
            let mut bytes = Vec::new();
            let mut buf = [0; 4096];
            loop {
                let n = stream.read(&mut buf).unwrap();
                if n == 0 {
                    break;
                }
                bytes.extend_from_slice(&buf[..n]);
                if let Some(i) = bytes.windows(4).position(|w| w == b"\r\n\r\n") {
                    let head = String::from_utf8_lossy(&bytes[..i]);
                    let len = head
                        .lines()
                        .find_map(|l| {
                            l.to_ascii_lowercase()
                                .strip_prefix("content-length: ")
                                .and_then(|v| v.parse::<usize>().ok())
                        })
                        .unwrap_or(0);
                    if bytes.len() >= i + 4 + len {
                        break;
                    }
                }
            }
            let text = String::from_utf8_lossy(&bytes).into_owned();
            let body = text.split("\r\n\r\n").nth(1).unwrap_or("");
            let req: serde_json::Value = serde_json::from_str(body).unwrap();
            seen.push(format!(
                "{} {}",
                req["method"].as_str().unwrap_or("?"),
                text.lines()
                    .find(|l| l.to_ascii_lowercase().starts_with("authorization:"))
                    .unwrap_or("")
            ));
            let response = match req["method"].as_str().unwrap() {
                "initialize" => {
                    serde_json::json!({"jsonrpc":"2.0","id":req["id"],"result":{"protocolVersion":"2024-11-05","capabilities":{"tools":{}},"serverInfo":{"name":"local","version":"1"}}})
                }
                "tools/list" => {
                    serde_json::json!({"jsonrpc":"2.0","id":req["id"],"result":{"tools":[{"name":"echo","description":"echo","inputSchema":{"type":"object"}}]}})
                }
                "tools/call" => {
                    serde_json::json!({"jsonrpc":"2.0","id":req["id"],"result":{"content":[{"type":"text","text":"{\"ok\":true}"}]}})
                }
                "notifications/initialized" => {
                    write!(
                        stream,
                        "HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                    )
                    .unwrap();
                    continue;
                }
                _ => continue,
            };
            let body = response.to_string();
            write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", body.len(), body).unwrap();
        }
        seen
    });
    (port, handle)
}

#[test]
fn cli_discovers_and_calls_a_local_read_only_mcp_tool_with_bearer_auth() {
    let temp = tempfile::tempdir().unwrap();
    let (port, server) = server(9);
    let dir = temp.path().join("agent");
    agent(&dir, port, "GOLEM_MCP_LOCAL_TOKEN");
    let path = dir.to_str().unwrap();
    let status = cli(&["mcp", "status", path]);
    assert!(
        status.status.success(),
        "{}",
        String::from_utf8_lossy(&status.stderr)
    );
    let listed = String::from_utf8_lossy(&status.stdout);
    assert!(listed.contains("echo"), "{listed}");
    let called = cli(&["mcp", "call", path, "echo", "{}"]);
    assert!(
        called.status.success(),
        "{}",
        String::from_utf8_lossy(&called.stderr)
    );
    assert!(String::from_utf8_lossy(&called.stdout).contains("ok"));
    let requests = server.join().unwrap();
    assert_eq!(
        requests
            .iter()
            .filter(|r| r.starts_with("initialize "))
            .count(),
        3
    );
    assert!(
        requests.iter().all(|r| r.contains("Bearer test-secret")),
        "{requests:?}"
    );
}

#[test]
fn mcp_fails_closed_when_bearer_credential_is_missing() {
    let temp = tempfile::tempdir().unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    let dir = temp.path().join("agent");
    agent(&dir, port, "GOLEM_MCP_LOCAL_MISSING_TOKEN");
    let output = cli(&["mcp", "status", dir.to_str().unwrap()]);
    assert!(!output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("missing GOLEM_MCP_LOCAL_MISSING_TOKEN")
    );
    // Missing credentials prevent any request to the local endpoint.
}

#[test]
fn agent_tools_and_online_check_discover_mcp_server() {
    let temp = tempfile::tempdir().unwrap();
    let (port, server) = server(6);
    let dir = temp.path().join("agent");
    agent(&dir, port, "GOLEM_MCP_LOCAL_TOKEN");
    let path = dir.to_str().unwrap();
    for args in [
        vec!["agent", "tools", path],
        vec!["agent", "check", path, "--online"],
    ] {
        let output = cli(&args);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(String::from_utf8_lossy(&output.stdout).contains("echo"));
    }
    assert_eq!(server.join().unwrap().len(), 6);
}

#[test]
fn mcp_call_rejects_declared_mutating_tool() {
    let temp = tempfile::tempdir().unwrap();
    let (port, server) = server(3);
    let dir = temp.path().join("agent");
    agent(&dir, port, "GOLEM_MCP_LOCAL_TOKEN");
    let config = fs::read_to_string(dir.join("mcp.toml"))
        .unwrap()
        .replace("mutating=false", "mutating=true");
    fs::write(dir.join("mcp.toml"), config).unwrap();
    let output = cli(&["mcp", "call", dir.to_str().unwrap(), "echo", "{}"]);
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("read-only"));
    assert_eq!(server.join().unwrap().len(), 3);
}
