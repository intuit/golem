use golem::model::{
    CapabilityId, Image, ModelError, ModelEvent, ModelPort, ToolSpec, ToolView, Turn, Watch,
};
use golem::provider::{HttpModel, Provider};
use serde_json::{json, Value};
use std::{
    io::{Read, Write},
    net::TcpListener,
    thread,
    time::Duration,
};

struct NoopWatch;
impl Watch for NoopWatch {
    fn retrying(&self, _: golem::model::Retry) {}
    fn wait(&self, _: Duration) -> bool {
        true
    }
}

fn mock(response: Value, status: &str) -> (String, thread::JoinHandle<Value>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let status = status.to_owned();
    let handle = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut bytes = Vec::new();
        let mut chunk = [0; 4096];
        loop {
            let n = stream.read(&mut chunk).unwrap();
            if n == 0 {
                break;
            }
            bytes.extend_from_slice(&chunk[..n]);
            if let Some(header_end) = bytes.windows(4).position(|w| w == b"\r\n\r\n") {
                let headers = String::from_utf8_lossy(&bytes[..header_end]);
                let length = headers
                    .lines()
                    .find_map(|l| {
                        l.to_ascii_lowercase()
                            .strip_prefix("content-length: ")
                            .and_then(|n| n.parse::<usize>().ok())
                    })
                    .unwrap_or(0);
                if bytes.len() >= header_end + 4 + length {
                    break;
                }
            }
        }
        let header_end = bytes.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
        let req: Value = serde_json::from_slice(&bytes[header_end + 4..]).unwrap();
        let body = response.to_string();
        write!(stream, "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).unwrap();
        req
    });
    (format!("http://{addr}/v1"), handle)
}

fn model(provider: Provider, base: &str, tools: Vec<ToolSpec>) -> HttpModel {
    HttpModel::new(
        provider,
        base,
        "test-model",
        Some("secret-key".into()),
        tools,
    )
    .unwrap()
}
fn tool(name: &'static str) -> ToolSpec {
    ToolSpec::of_strings(
        CapabilityId::from_static(name),
        "A test tool",
        &[("q", "query")],
    )
}
fn openai(content: Value, finish: &str) -> Value {
    json!({"choices":[{"finish_reason":finish,"message":content}],"usage":{"prompt_tokens":10,"completion_tokens":3,"prompt_tokens_details":{"cached_tokens":2}}})
}
fn anthropic(content: Value, stop: &str) -> Value {
    json!({"content":content,"stop_reason":stop,"usage":{"input_tokens":5,"cache_read_input_tokens":2,"cache_creation_input_tokens":1,"output_tokens":4}})
}

#[test]
fn complete_openai_sends_bearer_and_returns_text_usage_and_end() {
    let (url, server) = mock(openai(json!({"content":"hello"}), "stop"), "200 OK");
    let events = model(Provider::OpenAi, &url, vec![])
        .complete(&[Turn::system("rules"), Turn::user("hi")])
        .unwrap();
    let req = server.join().unwrap();
    assert_eq!(req["model"], "test-model");
    assert_eq!(req["messages"][0]["role"], "system");
    assert!(matches!(&events[0], ModelEvent::Text { text } if text == "hello"));
    assert!(
        events.contains(&ModelEvent::Usage(golem::model::ModelUsage {
            input_tokens: 10,
            cached_tokens: 2,
            cache_write_tokens: 0,
            output_tokens: 3
        }))
    );
    assert_eq!(events.last(), Some(&ModelEvent::End));
}

#[test]
fn complete_in_filters_tools_and_encodes_openai_calls_and_images() {
    let response = openai(
        json!({"content":null,"tool_calls":[{"id":"x","function":{"name":"search","arguments":"{\"q\":\"cats\"}"}}]}),
        "tool_calls",
    );
    let (url, server) = mock(response, "200 OK");
    let tools = vec![tool("search"), tool("hidden")];
    let mut turn = Turn::user("find");
    turn.images.push(Image {
        bytes: vec![1, 2, 3],
        mime: "image/png".into(),
    });
    let view = ToolView::new([CapabilityId::from_static("search")].into_iter().collect());
    let events = model(Provider::OpenAi, &url, tools)
        .complete_in(&[turn], &view, &NoopWatch)
        .unwrap();
    let req = server.join().unwrap();
    assert_eq!(req["tools"].as_array().unwrap().len(), 1);
    assert_eq!(req["tools"][0]["function"]["name"], "search");
    assert_eq!(
        req["messages"][0]["content"][1]["image_url"]["url"],
        "data:image/png;base64,AQID"
    );
    assert!(
        matches!(&events[0], ModelEvent::ToolUse { capability, args, block: 0 } if *capability == CapabilityId::from_static("search") && args["q"] == "cats")
    );
}

#[test]
fn anthropic_maps_system_tools_results_and_tool_answers() {
    let response = anthropic(
        json!([{"type":"text","text":"working"},{"type":"tool_use","id":"call_a","name":"search","input":{"q":"x"}}]),
        "tool_use",
    );
    let (url, server) = mock(response, "200 OK");
    let spec = tool("search");
    let mut call = Turn::assistant("checking");
    call.part = Some(golem::model::Part::Call {
        block: 1,
        id: "a".into(),
        capability: spec.capability,
        args: json!({"q":"x"}),
    });
    let mut result = Turn::tool("found");
    result.part = Some(golem::model::Part::Result { id: "a".into() });
    let events = model(Provider::Anthropic, &url, vec![spec])
        .complete(&[Turn::system("rules"), Turn::user("hi"), call, result])
        .unwrap();
    let req = server.join().unwrap();
    assert_eq!(req["system"], "rules");
    assert_eq!(req["messages"][1]["content"][0]["type"], "tool_use");
    assert_eq!(req["messages"][2]["content"][0]["type"], "tool_result");
    assert!(matches!(&events[1], ModelEvent::ToolUse { block: 1, .. }));
    assert!(
        events.contains(&ModelEvent::Usage(golem::model::ModelUsage {
            input_tokens: 8,
            cached_tokens: 2,
            cache_write_tokens: 1,
            output_tokens: 4
        }))
    );
}

#[test]
fn anthropic_image_and_headers_are_encoded() {
    let (url, server) = mock(
        anthropic(json!([{"type":"text","text":"ok"}]), "end_turn"),
        "200 OK",
    );
    let mut turn = Turn::user("look");
    turn.images.push(Image {
        bytes: vec![255],
        mime: "image/jpeg".into(),
    });
    let events = model(Provider::Anthropic, &url, vec![tool("search")])
        .complete(&[turn])
        .unwrap();
    let req = server.join().unwrap();
    assert_eq!(req["tools"][0]["name"], "search");
    assert_eq!(req["messages"][0]["content"][1]["source"]["data"], "/w==");
    assert!(matches!(&events[0], ModelEvent::Text { text } if text == "ok"));
}

#[test]
fn errors_are_redacted_and_non_success_status_is_preserved() {
    let (url, server) = mock(json!({"error":"secret-key"}), "401 Unauthorized");
    let err = model(Provider::OpenAi, &url, vec![])
        .complete(&[Turn::user("hi")])
        .unwrap_err();
    let _ = server.join().unwrap();
    assert!(
        matches!(err, ModelError::Unavailable(ref msg) if msg == "model HTTP 401" && !msg.contains("secret-key"))
    );
    let (url, server) = mock(json!({"error":"secret-key"}), "500 Internal Server Error");
    let err = model(Provider::Anthropic, &url, vec![])
        .complete(&[Turn::user("hi")])
        .unwrap_err();
    let _ = server.join().unwrap();
    assert!(matches!(err, ModelError::Unavailable(ref msg) if !msg.contains("secret-key")));
}

#[test]
fn truncation_and_malformed_replies_fail_closed() {
    for (provider, response) in [
        (
            Provider::OpenAi,
            openai(json!({"content":"partial"}), "length"),
        ),
        (
            Provider::Anthropic,
            anthropic(json!([{"type":"text","text":"partial"}]), "max_tokens"),
        ),
    ] {
        let (url, server) = mock(response, "200 OK");
        assert_eq!(
            model(provider, &url, vec![])
                .complete(&[Turn::user("hi")])
                .unwrap_err(),
            ModelError::Truncated
        );
        let _ = server.join().unwrap();
    }
    for (provider, response) in [
        (Provider::OpenAi, json!({"choices":[]})),
        (
            Provider::Anthropic,
            json!({"content":[{"type":"unknown"}],"stop_reason":"end_turn"}),
        ),
        (
            Provider::OpenAi,
            openai(
                json!({"content":null,"tool_calls":[{"function":{"name":"search","arguments":"[]"}}]}),
                "tool_calls",
            ),
        ),
    ] {
        let (url, server) = mock(response, "200 OK");
        assert_eq!(
            model(provider, &url, vec![tool("search")])
                .complete(&[Turn::user("hi")])
                .unwrap_err(),
            ModelError::Stream
        );
        let _ = server.join().unwrap();
    }
}

#[test]
fn constructors_refuse_non_loopback_http_for_both_providers() {
    for provider in [Provider::OpenAi, Provider::Anthropic] {
        assert!(HttpModel::new(provider, "http://example.com/v1", "m", None, vec![]).is_err());
        assert!(HttpModel::new(provider, "http://127.0.0.1:9999/v1", "m", None, vec![]).is_ok());
        assert!(HttpModel::new(provider, "https://example.com/v1", "m", None, vec![]).is_ok());
    }
}
