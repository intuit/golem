//! An MCP server in memory, for tests in this crate and in roots.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;

use serde_json::{json, Value};

use crate::client::{Post, Response};

/// One request the fake received.
#[derive(Clone, Debug)]
pub struct Recorded {
    /// The JSON-RPC `params`.
    pub params: Value,
    /// Every header sent with it.
    pub headers: Vec<(String, String)>,
}

/// Answers `initialize`, `tools/list`, and `tools/call` from what it is told.
#[derive(Default)]
pub struct FakeServer {
    tools: Vec<(String, Value, Value)>,
    results: Mutex<BTreeMap<String, Value>>,
    seen: Mutex<Vec<(String, Recorded)>>,
    down: AtomicBool,
    refusals: Mutex<Vec<u16>>,
}

impl FakeServer {
    /// A server offering nothing.
    pub fn new() -> Self {
        Self::default()
    }

    /// Offer `name` with `schema` as its `inputSchema`.
    #[must_use]
    pub fn with_tool(mut self, name: &str, schema: Value) -> Self {
        self.tools.push((name.to_string(), schema, Value::Null));
        self
    }

    /// Offer `name` with `schema` and MCP `annotations`.
    #[must_use]
    pub fn with_annotated_tool(mut self, name: &str, schema: Value, annotations: Value) -> Self {
        self.tools.push((name.to_string(), schema, annotations));
        self
    }

    /// Answer `tools/call` for `tool` with this MCP `result` object.
    pub fn answer(&self, tool: &str, result: Value) {
        if let Ok(mut results) = self.results.lock() {
            results.insert(tool.to_string(), result);
        }
    }

    /// A `result` carrying `value` as JSON text, the common real shape.
    pub fn text(value: Value) -> Value {
        json!({ "content": [{ "type": "text", "text": value.to_string() }] })
    }

    /// A `result` with MCP's `isError` set.
    pub fn error(value: Value) -> Value {
        json!({ "isError": true, "content": [{ "type": "text", "text": value.to_string() }] })
    }

    /// Refuse every request as if nothing were listening.
    pub fn set_down(&self, down: bool) {
        self.down.store(down, Ordering::SeqCst);
    }

    /// Answer the next request, whatever it is, with HTTP `code`. Queued:
    /// two calls refuse the next two requests.
    pub fn refuse_next(&self, code: u16) {
        if let Ok(mut refusals) = self.refusals.lock() {
            refusals.push(code);
        }
    }

    /// Every request with JSON-RPC `method`, in order.
    pub fn calls(&self, method: &str) -> Vec<Recorded> {
        self.seen
            .lock()
            .map(|seen| {
                seen.iter()
                    .filter(|(m, _)| m == method)
                    .map(|(_, r)| r.clone())
                    .collect()
            })
            .unwrap_or_default()
    }

    fn reply(id: &Value, result: Value) -> Response {
        Response {
            code: 200,
            retry_after: None,
            body: json!({ "jsonrpc": "2.0", "id": id, "result": result }).to_string(),
            content_type: Some("application/json".into()),
            carried_header: None,
        }
    }
}

impl Post for FakeServer {
    fn post(
        &self,
        _url: &str,
        body: &str,
        headers: &[(&str, String)],
        _carry: Option<&str>,
        _timeout: std::time::Duration,
    ) -> anyhow::Result<Response> {
        if self.down.load(Ordering::SeqCst) {
            return Err(crate::client::NotSent("connection refused".into()).into());
        }
        let message: Value = serde_json::from_str(body)?;
        let method = message["method"].as_str().unwrap_or_default().to_string();
        let params = message.get("params").cloned().unwrap_or(Value::Null);
        if let Ok(mut seen) = self.seen.lock() {
            seen.push((
                method.clone(),
                Recorded {
                    params: params.clone(),
                    headers: headers
                        .iter()
                        .map(|(k, v)| ((*k).to_string(), v.clone()))
                        .collect(),
                },
            ));
        }
        let refusal = self
            .refusals
            .lock()
            .ok()
            .and_then(|mut r| (!r.is_empty()).then(|| r.remove(0)));
        if let Some(code) = refusal {
            return Ok(Response {
                code,
                retry_after: None,
                body: "refused".into(),
                content_type: None,
                carried_header: None,
            });
        }
        let id = message.get("id").cloned().unwrap_or(Value::Null);
        Ok(match method.as_str() {
            "initialize" => {
                let mut r = Self::reply(&id, json!({}));
                r.carried_header = Some("fake-session".into());
                r
            }
            "tools/list" => Self::reply(
                &id,
                json!({ "tools": self.tools.iter().map(|(n, s, a)| {
                    let mut tool = json!({ "name": n, "inputSchema": s });
                    if !a.is_null() {
                        tool["annotations"] = a.clone();
                    }
                    tool
                }).collect::<Vec<_>>() }),
            ),
            "tools/call" => {
                let name = params["name"].as_str().unwrap_or_default();
                let result = self
                    .results
                    .lock()
                    .ok()
                    .and_then(|r| r.get(name).cloned())
                    .unwrap_or_else(|| Self::error(json!({ "error": format!("no tool {name}") })));
                Self::reply(&id, result)
            }
            _ => Response {
                code: 202,
                retry_after: None,
                body: String::new(),
                content_type: None,
                carried_header: None,
            },
        })
    }
}
