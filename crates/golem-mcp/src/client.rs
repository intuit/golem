//! MCP over streamable HTTP, hand-rolled, synchronous.
//!
//! # The wire
//!
//! [`call_tool`] runs MCP's three-message opening against a single URL:
//! `initialize`, the `notifications/initialized` that must follow it, and then
//! `tools/call`. The server may issue an `Mcp-Session-Id` on the `initialize`
//! response, which is threaded onto the two requests after it.
//!
//! Responses can contain JSON or server-sent events. The caller supplies a
//! [`Post`] implementation that handles HTTP, authentication and timeouts.

use serde_json::{json, Map, Value};

/// What one POST got back.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Response {
    /// HTTP status code.
    pub code: u16,
    /// `Retry-After`, when the far end sent a parseable one.
    pub retry_after: Option<std::time::Duration>,
    /// Response body, or empty when it would not decode.
    pub body: String,
    /// `Content-Type`, when the far end sent one. MCP answers the same
    /// request as JSON or as an event stream, and says which here.
    pub content_type: Option<String>,
    /// The response header `carry_header` asked for, if it was sent.
    pub carried_header: Option<String>,
}

/// A request that never left: the connection was refused, the name did not
/// resolve, or the handshake failed before a byte of the body was written.
///
/// A [`Post`] wraps such failures in this so a retry can tell them apart from
/// a request that reached the server and then timed out, which must not be
/// sent twice.
#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct NotSent(pub String);

/// One HTTP POST of a JSON body, as MCP's streamable transport needs it.
///
/// `carry_header` names the one response header to hand back, which is how
/// `Mcp-Session-Id` reaches the requests after `initialize`.
pub trait Post: Send + Sync {
    /// POST `body` to `url` and return whatever came back.
    ///
    /// # Errors
    ///
    /// When there was no response at all: refused, timed out, or not HTTP.
    fn post(
        &self,
        url: &str,
        body: &str,
        headers: &[(&str, String)],
        carry_header: Option<&str>,
        timeout: std::time::Duration,
    ) -> anyhow::Result<Response>;
}

/// One tool a server offers, as `tools/list` described it.
///
/// The description is not kept. It is the server's text, and the bridge
/// never shows it to a model; holding it here would invite someone to.
#[derive(Clone, Debug, PartialEq)]
pub struct ListedTool {
    /// The name `tools/call` takes.
    pub name: String,
    /// The server's `inputSchema`, or `{"type": "object"}` when it sent none.
    pub input_schema: Value,
    /// The server's `annotations`, shown to an author and never applied; `Null`
    /// when it sent none.
    pub annotations: Value,
}

/// How many `tools/list` pages to follow before giving up on a server.
const MAX_PAGES: u64 = 32;

/// The MCP protocol version this client speaks.
///
const PROTOCOL_VERSION: &str = "2024-11-05";

/// The header carrying a session id, in the spelling the specification uses.
const SESSION_HEADER: &str = "Mcp-Session-Id";

/// What one completed `tools/call` came back as.
///
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolOutcome {
    /// The tool's result, unwrapped from MCP's content envelope.
    ///
    /// `structuredContent` when the server sent it; otherwise the first text
    /// content block, parsed as JSON. A text block that is not JSON arrives as
    /// `{"raw_text": …}` and a result with no text block at all as
    /// `{"raw_content": …}` — neither is discarded, because when a tool fails
    /// that text is usually the only diagnosable thing in the response.
    ///
    /// Any *further* unwrapping is the caller's: this module knows MCP, not
    /// what any particular server puts inside it.
    pub value: Value,
    /// MCP's `isError` flag: the tool ran and failed.
    ///
    /// Reported rather than raised, because "the tool said no" and "the call
    /// did not happen" are different facts and only the caller knows which of
    /// them matters. A transport failure *is* an `Err`.
    pub is_error: bool,
}

/// A call that did not produce a result, and why.
///
/// The variants exist so the caller can tell a *status* from an absence of
/// one. The old rmcp client could not: it reported an authentication rejection
/// as a transport error whose text was all that survived, so callers
/// string-sniffed for `"401"` and `"auth required"` to decide whether to
/// re-mint a ticket. Three sequential HTTP POSTs have a real status code at
/// every step, and this carries it.
#[derive(Debug)]
pub enum CallError {
    /// The server answered, with a status outside 2xx.
    Status {
        /// The HTTP status code it answered with.
        code: u16,
        /// The body it came with, for the failure message.
        body: String,
        /// Which of the three messages drew it.
        phase: &'static str,
    },
    /// No status at all: a refused connection, an elapsed timeout, a broken
    /// TLS handshake, or a body that was not the protocol.
    Transport(anyhow::Error),
}

impl std::fmt::Display for CallError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Status { code, body, phase } => write!(f, "{phase} {code}: {body}"),
            Self::Transport(e) => write!(f, "{e}"),
        }
    }
}

impl CallError {
    /// Whether the server has forgotten the session a call named: a 404 on
    /// `tools/call`, which is how the streamable transport says so.
    #[must_use]
    pub fn is_session_gone(&self) -> bool {
        matches!(
            self,
            Self::Status {
                code: 404,
                phase: "MCP tools/call",
                ..
            }
        )
    }
}

/// An MCP session: `initialize` once, then any number of `tools/call`s.
///
/// [`call_tool`] opens a session per call and never closes it. That is fine
/// against a server that expires idle sessions and a leak against one that
/// does not. Closing a
/// session takes an HTTP `DELETE` that [`Post`] cannot send. A caller that
/// calls often keeps one of these and opens a new one when a call says
/// [`CallError::is_session_gone`].
///
/// Request ids count up from the `initialize` that opened it, so calls sharing
/// it from several threads never share an id.
#[derive(Debug)]
pub struct Session {
    id: Option<String>,
    next: std::sync::atomic::AtomicU64,
}

impl Session {
    /// `initialize` and `notifications/initialized` against `url`.
    ///
    /// # Errors
    ///
    /// As [`call_tool`], for those two messages.
    pub fn open(
        post: &dyn Post,
        url: &str,
        headers: &[(&str, String)],
        timeout: std::time::Duration,
    ) -> Result<Self, CallError> {
        Ok(Self {
            id: open(post, url, headers, timeout)?,
            next: std::sync::atomic::AtomicU64::new(2),
        })
    }

    /// One `tools/call` in this session.
    ///
    /// # Errors
    ///
    /// As [`call_tool`]. A server that no longer knows the session answers
    /// 404, which [`CallError::is_session_gone`] recognises.
    pub fn call_tool(
        &self,
        post: &dyn Post,
        url: &str,
        tool: &str,
        arguments: Value,
        headers: &[(&str, String)],
        timeout: std::time::Duration,
    ) -> Result<ToolOutcome, CallError> {
        let arguments = match arguments {
            Value::Object(map) => map,
            // A non-object is not a valid MCP argument set. Carried under one
            // key rather than refused, so the server gets to say what it
            // makes of it.
            other => Map::from_iter([("args".to_string(), other)]),
        };
        let id = self.next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let called = send(
            post,
            url,
            &envelope(
                id,
                "tools/call",
                json!({ "name": tool, "arguments": Value::Object(arguments) }),
            ),
            headers,
            self.id.as_deref(),
            None,
            "MCP tools/call",
            timeout,
        )?;
        let result = parse_response(&called, id).map_err(CallError::Transport)?;
        Ok(ToolOutcome {
            is_error: result
                .get("isError")
                .and_then(Value::as_bool)
                .unwrap_or(false),
            value: unwrap_content(&result),
        })
    }
}

/// One MCP `tools/call`, start to finish, synchronously.
///
/// Each call opens a session of its own; keep a [`Session`] to make many calls in one.
///
/// Runs `initialize`, `notifications/initialized`, and `tools/call` as three
/// sequential POSTs to `url`, threading any `Mcp-Session-Id` the server issues.
/// `headers` are sent verbatim on every one of them — `Authorization`
/// included. The caller chooses the authentication scheme.
///
/// `timeout` bounds each request, which is the whole timeout story now that
/// the client is blocking: there is no runtime to race against, so the HTTP
/// client's own timeout is the one that fires.
///
/// # Errors
///
/// As [`CallError`]: a non-2xx status from any of the three messages, or a
/// transport failure. A tool that ran and reported failure is *not* an error
/// here — see [`ToolOutcome::is_error`].
pub fn call_tool(
    post: &dyn Post,
    url: &str,
    tool: &str,
    arguments: Value,
    headers: &[(&str, String)],
    timeout: std::time::Duration,
) -> Result<ToolOutcome, CallError> {
    Session::open(post, url, headers, timeout)?
        .call_tool(post, url, tool, arguments, headers, timeout)
}

/// Every tool `url` offers, following `nextCursor` to the end.
///
/// # Errors
///
/// As [`call_tool`], and when the server pages past [`MAX_PAGES`].
pub fn list_tools(
    post: &dyn Post,
    url: &str,
    headers: &[(&str, String)],
    timeout: std::time::Duration,
) -> Result<Vec<ListedTool>, CallError> {
    let session = open(post, url, headers, timeout)?;
    let mut tools = Vec::new();
    let mut cursor: Option<String> = None;
    for id in 2..2 + MAX_PAGES {
        let params = match &cursor {
            Some(c) => json!({ "cursor": c }),
            None => json!({}),
        };
        let listed = send(
            post,
            url,
            &envelope(id, "tools/list", params),
            headers,
            session.as_deref(),
            None,
            "MCP tools/list",
            timeout,
        )?;
        let result = parse_response(&listed, id).map_err(CallError::Transport)?;
        for tool in result
            .get("tools")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            let Some(name) = tool.get("name").and_then(Value::as_str) else {
                continue;
            };
            tools.push(ListedTool {
                name: name.to_string(),
                input_schema: tool
                    .get("inputSchema")
                    .filter(|s| s.as_object().is_some_and(|o| !o.is_empty()))
                    .cloned()
                    .unwrap_or_else(|| json!({ "type": "object" })),
                annotations: tool
                    .get("annotations")
                    .filter(|a| a.as_object().is_some())
                    .cloned()
                    .unwrap_or(Value::Null),
            });
        }
        cursor = result
            .get("nextCursor")
            .and_then(Value::as_str)
            .map(str::to_string);
        if cursor.is_none() {
            return Ok(tools);
        }
    }
    Err(CallError::Transport(anyhow::anyhow!(
        "MCP tools/list: more than {MAX_PAGES} pages"
    )))
}

/// `initialize` and `notifications/initialized`; the session id, if any.
fn open(
    post: &dyn Post,
    url: &str,
    headers: &[(&str, String)],
    timeout: std::time::Duration,
) -> Result<Option<String>, CallError> {
    // `initialize` is the only message whose response can carry a session id,
    // so it is the only one that asks for the header back.
    let opened = send(
        post,
        url,
        &envelope(
            1,
            "initialize",
            json!({
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {
                    "name": env!("CARGO_PKG_NAME"),
                    "version": env!("CARGO_PKG_VERSION"),
                },
            }),
        ),
        headers,
        None,
        Some(SESSION_HEADER),
        "MCP initialize",
        timeout,
    )?;
    // Both spellings: a server may issue the id as a header or in the body.
    let session = opened.carried_header.clone().or_else(|| {
        parse_response(&opened, 1).ok().and_then(|r| {
            r.get("sessionId")
                .and_then(Value::as_str)
                .map(str::to_string)
        })
    });
    // Parsed for its own sake, so a server that refuses the handshake at the
    // JSON-RPC level is reported here rather than one message later.
    parse_response(&opened, 1).map_err(CallError::Transport)?;
    // A notification: its failure is not fatal. The server has accepted the
    // session, and a call that cannot proceed without this will say so.
    let _ = send(
        post,
        url,
        &notification("notifications/initialized", json!({})),
        headers,
        session.as_deref(),
        None,
        "MCP initialized",
        timeout,
    );
    Ok(session)
}

/// POST one JSON-RPC message and insist on a 2xx.
///
/// The status check is here rather than at the call site so all three messages
/// report a rejection the same way, carrying the code the caller's retry policy
/// needs.
#[allow(clippy::too_many_arguments)]
fn send(
    post: &dyn Post,
    url: &str,
    body: &str,
    headers: &[(&str, String)],
    session: Option<&str>,
    carry: Option<&str>,
    phase: &'static str,
    timeout: std::time::Duration,
) -> Result<Response, CallError> {
    let mut all: Vec<(&str, String)> = headers.to_vec();
    if let Some(id) = session {
        all.push((SESSION_HEADER, id.to_string()));
    }
    let response = post.post(url, body, &all, carry, timeout).map_err(|e| {
        // A breaker's refusal already names who is down and when it will be
        // tried, and callers recognise it by type, so it passes unwrapped.
        if e.is::<golem_core::breaker::Refused>() {
            return CallError::Transport(e);
        }
        // Labelled with the phase, because "connection refused" is the same
        // text whichever of the three messages drew it and the one that failed
        // is the useful half.
        CallError::Transport(anyhow::anyhow!("{phase}: {e}"))
    })?;
    if !(200..300).contains(&response.code) {
        return Err(CallError::Status {
            code: response.code,
            body: response.body,
            phase,
        });
    }
    Ok(response)
}

/// A JSON-RPC request envelope.
fn envelope(id: u64, method: &str, params: Value) -> String {
    json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params }).to_string()
}

/// A JSON-RPC notification: a request with no id, and so no reply.
fn notification(method: &str, params: Value) -> String {
    json!({ "jsonrpc": "2.0", "method": method, "params": params }).to_string()
}

/// Pull the JSON-RPC `result` for `id` out of whichever body shape arrived.
///
/// A streamable-HTTP MCP server picks between `application/json` and
/// `text/event-stream` per response, so the content type decides — with a
/// fallback on a body that simply looks like SSE, because a server that omits
/// or misspells the header still sent what it sent.
fn parse_response(response: &Response, id: u64) -> anyhow::Result<Value> {
    let body = response.body.trim();
    let is_sse = response
        .content_type
        .as_deref()
        .is_some_and(|ct| ct.contains("text/event-stream"))
        || body.starts_with("event:");
    let message = if is_sse {
        sse_message(body, id)?
    } else {
        serde_json::from_str::<Value>(body)
            .map_err(|e| anyhow::anyhow!("response was not JSON: {e}: {}", truncated(body)))?
    };
    result_of(&message)
}

/// The JSON-RPC message for `id` inside an SSE body.
///
/// The body is read as an already-buffered string and scanned for `data:`
/// lines. The transport buffers the whole response before parsing.
///
/// A `data:` line that is not JSON, or is a JSON-RPC message for some other
/// id — a progress notification, say — is skipped rather than refused, which
/// is what makes this tolerant of a server that sends more than one event.
fn sse_message(body: &str, id: u64) -> anyhow::Result<Value> {
    for line in body.lines() {
        let line = line.trim();
        let Some(data) = line.strip_prefix("data:") else {
            continue;
        };
        let data = data.trim();
        if data.is_empty() {
            continue;
        }
        let Ok(message) = serde_json::from_str::<Value>(data) else {
            continue;
        };
        if message.get("id").and_then(Value::as_u64) == Some(id) {
            return Ok(message);
        }
    }
    anyhow::bail!(
        "no response for id {id} in the event stream: {}",
        truncated(body)
    )
}

/// A JSON-RPC message's `result`, or its `error` as an `Err`.
fn result_of(message: &Value) -> anyhow::Result<Value> {
    if let Some(error) = message.get("error") {
        let code = error
            .get("code")
            .and_then(Value::as_i64)
            .unwrap_or_default();
        let text = error
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("no message");
        anyhow::bail!("MCP error {code}: {text}");
    }
    Ok(message.get("result").cloned().unwrap_or(Value::Null))
}

/// A body, cut short enough to belong in an error message.
///
/// An MCP failure body can be a whole HTML error page, and a message that
/// carries one is a message nobody reads.
fn truncated(body: &str) -> String {
    const LIMIT: usize = 500;
    if body.len() <= LIMIT {
        return body.to_string();
    }
    // On a char boundary, because a body may be UTF-8 and slicing through a
    // multi-byte character panics.
    let cut = (0..=LIMIT)
        .rev()
        .find(|i| body.is_char_boundary(*i))
        .unwrap_or(0);
    format!("{}…", &body[..cut])
}

/// Peel MCP's content envelope down to the payload the tool returned.
///
/// `structuredContent` wins when present, because a server that provides it
/// has already done this properly. Otherwise the first text block is parsed as
/// JSON — MCP servers commonly return a JSON *string* inside a text block
/// rather than structured content, so the useful value is one layer further
/// down than it looks.
///
/// This is the one piece of the old crate that was never rmcp's: it is the
/// protocol's own envelope, and it is carried over unchanged apart from
/// reading a `serde_json::Value` where it used to read a typed result.
fn unwrap_content(result: &Value) -> Value {
    if let Some(structured) = result.get("structuredContent") {
        return structured.clone();
    }
    if let Some(blocks) = result.get("content").and_then(Value::as_array) {
        for block in blocks {
            if block.get("type").and_then(Value::as_str) != Some("text") {
                continue;
            }
            let Some(text) = block.get("text").and_then(Value::as_str) else {
                continue;
            };
            return match serde_json::from_str::<Value>(text) {
                Ok(value) => value,
                Err(_) => json!({ "raw_text": text }),
            };
        }
    }
    json!({
        // The last resort: no `structuredContent` and no text block. The
        // content blocks themselves are the only thing left to report, and
        // keeping the key present is what tells a reader the result was
        // non-empty but unrepresentable.
        "raw_content": result.get("content").cloned().unwrap_or(Value::Null)
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn response(body: &str, content_type: Option<&str>) -> Response {
        Response {
            code: 200,
            retry_after: None,
            content_type: content_type.map(str::to_string),
            carried_header: None,
            body: body.to_string(),
        }
    }

    fn text_result(text: &str) -> Value {
        json!({ "content": [{ "type": "text", "text": text }] })
    }

    /// The envelope builder is the whole JSON-RPC layer; if it drifts, nothing
    /// on the wire is valid.
    #[test]
    fn a_request_envelope_is_json_rpc_2_0_with_an_id() {
        let built: Value =
            serde_json::from_str(&envelope(1, "initialize", json!({"a": 1}))).unwrap();
        assert_eq!(built["jsonrpc"], json!("2.0"));
        assert_eq!(built["id"], json!(1));
        assert_eq!(built["method"], json!("initialize"));
        assert_eq!(built["params"]["a"], json!(1));
    }

    /// A notification carries no id — that is what makes it one, and a server
    /// that sees an id will try to answer it.
    #[test]
    fn a_notification_carries_no_id() {
        let built: Value =
            serde_json::from_str(&notification("notifications/initialized", json!({}))).unwrap();
        assert_eq!(built["method"], json!("notifications/initialized"));
        assert!(built.get("id").is_none(), "a notification has no id");
    }

    /// The plain-JSON body shape.
    #[test]
    fn a_plain_json_response_is_parsed() {
        let body = json!({ "jsonrpc": "2.0", "id": 2, "result": { "ok": true } }).to_string();
        let parsed = parse_response(&response(&body, Some("application/json")), 2).unwrap();
        assert_eq!(parsed["ok"], json!(true));
    }

    /// The SSE body shape, read as a buffered string rather than a stream.
    #[test]
    fn an_sse_response_is_scanned_for_the_matching_id() {
        let body =
            "event: message\ndata: {\"jsonrpc\":\"2.0\",\"id\":2,\"result\":{\"ok\":true}}\n\n";
        let parsed = parse_response(&response(body, Some("text/event-stream")), 2).unwrap();
        assert_eq!(parsed["ok"], json!(true));
    }

    /// An SSE body carrying more than one event — a progress notification
    /// ahead of the answer — must yield the answer, not the first thing seen.
    #[test]
    fn an_sse_body_with_other_events_still_finds_the_answer() {
        let body = concat!(
            "data: {\"jsonrpc\":\"2.0\",\"method\":\"notifications/progress\"}\n",
            "data: not json at all\n",
            "data: {\"jsonrpc\":\"2.0\",\"id\":99,\"result\":{\"wrong\":true}}\n",
            "data: {\"jsonrpc\":\"2.0\",\"id\":2,\"result\":{\"right\":true}}\n",
        );
        let parsed = parse_response(&response(body, Some("text/event-stream")), 2).unwrap();
        assert_eq!(parsed["right"], json!(true));
        assert!(parsed.get("wrong").is_none());
    }

    /// A server that sends an SSE body without saying so is still understood,
    /// because the body says it.
    #[test]
    fn an_sse_body_with_no_content_type_is_still_recognised() {
        let body = "event: message\ndata: {\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{\"ok\":1}}\n";
        assert!(parse_response(&response(body, None), 1).is_ok());
    }

    /// A JSON-RPC error member is an error, not a result.
    #[test]
    fn a_json_rpc_error_is_reported_with_its_message() {
        let body =
            json!({ "jsonrpc": "2.0", "id": 2, "error": { "code": -32602, "message": "bad params" } })
                .to_string();
        let err = parse_response(&response(&body, Some("application/json")), 2)
            .unwrap_err()
            .to_string();
        assert!(err.contains("-32602"), "{err}");
        assert!(err.contains("bad params"), "{err}");
    }

    /// An SSE stream that never carries the id is an error naming the id,
    /// rather than a silently empty result.
    #[test]
    fn an_sse_body_missing_the_id_is_an_error() {
        let body = "data: {\"jsonrpc\":\"2.0\",\"id\":7,\"result\":{}}\n";
        let err = parse_response(&response(body, Some("text/event-stream")), 2)
            .unwrap_err()
            .to_string();
        assert!(err.contains("id 2"), "{err}");
    }

    /// The common real shape: a JSON string inside a text content block.
    #[test]
    fn a_json_string_in_a_text_block_is_parsed() {
        let value = unwrap_content(&text_result(r#"{"rows":[[1,2]]}"#));
        assert_eq!(value["rows"], json!([[1, 2]]));
    }

    /// `structuredContent` is the server doing this work properly, so it wins
    /// over re-parsing a text block.
    #[test]
    fn structured_content_is_preferred_when_present() {
        let mut result = text_result(r#"{"rows":"from the text block"}"#);
        result["structuredContent"] = json!({ "rows": "from structured content" });
        assert_eq!(
            unwrap_content(&result)["rows"],
            json!("from structured content")
        );
    }

    /// Non-JSON text is kept, not dropped: when a tool fails it is usually
    /// prose, and prose is the most diagnosable thing in the response.
    #[test]
    fn a_non_json_text_block_is_carried_as_raw_text() {
        let value = unwrap_content(&text_result("Error executing tool: nope"));
        assert_eq!(value["raw_text"], json!("Error executing tool: nope"));
    }

    /// A result with no text block at all is carried whole rather than
    /// emptied, so the caller can see what did arrive.
    #[test]
    fn a_result_with_no_text_block_is_carried_whole() {
        let value = unwrap_content(&json!({ "content": [] }));
        assert!(value.get("raw_content").is_some());
    }

    /// A non-2xx status is a `Status`, carrying the code — the whole reason
    /// this client replaced one that could only report a string. A caller
    /// re-mints a stale ticket on a 401 and it must not have to guess.
    #[test]
    fn a_status_error_carries_the_code_rather_than_only_text() {
        let err = CallError::Status {
            code: 401,
            body: "rejected".into(),
            phase: "MCP initialize",
        };
        match err {
            CallError::Status { code, .. } => assert_eq!(code, 401),
            CallError::Transport(e) => panic!("read as transport: {e}"),
        }
        assert!(err.to_string().contains("401"));
    }

    /// A body too big for a message is cut, on a character boundary — a BI
    /// error page is UTF-8 and slicing through a character would panic.
    #[test]
    fn a_long_body_is_truncated_without_splitting_a_character() {
        let body = "é".repeat(1000);
        let cut = truncated(&body);
        assert!(cut.len() < body.len());
        assert!(cut.ends_with('…'));
    }

    /// A body that is not JSON at all names what arrived, so a gateway that
    /// answered 200 with an HTML page is diagnosable.
    #[test]
    fn a_body_that_is_not_json_says_so_and_quotes_it() {
        let err = parse_response(&response("<html>nope</html>", Some("text/html")), 1)
            .unwrap_err()
            .to_string();
        assert!(err.contains("not JSON"), "{err}");
        assert!(err.contains("nope"), "{err}");
    }

    /// `isError` is MCP's own flag and must survive as a boolean, not as a
    /// string the caller has to sniff.
    #[test]
    fn the_is_error_flag_is_read_structurally() {
        let result = json!({ "isError": true, "content": [{ "type": "text", "text": "{}" }] });
        assert!(result
            .get("isError")
            .and_then(Value::as_bool)
            .unwrap_or(false));
    }

    type Sent = Vec<(String, Vec<(String, String)>)>;

    /// A `Post` that answers from a script and records what it was sent.
    struct Scripted {
        answers: std::sync::Mutex<Vec<Response>>,
        sent: std::sync::Mutex<Sent>,
    }

    impl Scripted {
        fn new(answers: Vec<Response>) -> Self {
            Self {
                answers: std::sync::Mutex::new(answers.into_iter().rev().collect()),
                sent: std::sync::Mutex::new(Vec::new()),
            }
        }
    }

    impl Post for Scripted {
        fn post(
            &self,
            _url: &str,
            body: &str,
            headers: &[(&str, String)],
            _carry: Option<&str>,
            _timeout: std::time::Duration,
        ) -> anyhow::Result<Response> {
            self.sent.lock().unwrap().push((
                body.to_string(),
                headers
                    .iter()
                    .map(|(k, v)| ((*k).to_string(), v.clone()))
                    .collect(),
            ));
            self.answers
                .lock()
                .unwrap()
                .pop()
                .ok_or_else(|| anyhow::anyhow!("script ran out"))
        }
    }

    fn json_answer(value: Value) -> Response {
        response(&value.to_string(), Some("application/json"))
    }

    fn opened(session: &str) -> Response {
        let mut r = json_answer(json!({ "jsonrpc": "2.0", "id": 1, "result": {} }));
        r.carried_header = Some(session.to_string());
        r
    }

    /// The session id from `initialize` rides on every later request, for
    /// `tools/list` exactly as for `tools/call`.
    #[test]
    fn list_tools_threads_the_session_and_reads_name_and_schema() {
        let post = Scripted::new(vec![
            opened("s-1"),
            json_answer(json!({})),
            json_answer(json!({ "jsonrpc": "2.0", "id": 2, "result": { "tools": [
                { "name": "bi_plan", "description": "ignored here",
                  "inputSchema": { "type": "object", "properties": { "data_query": { "type": "string" } } } }
            ] } })),
        ]);
        let tools = list_tools(
            &post,
            "http://x/mcp",
            &[],
            std::time::Duration::from_secs(1),
        )
        .unwrap();
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "bi_plan");
        assert_eq!(
            tools[0].input_schema["properties"]["data_query"]["type"],
            json!("string")
        );
        let sent = post.sent.lock().unwrap();
        let list_headers = &sent[2].1;
        assert!(
            list_headers
                .iter()
                .any(|(k, v)| k == SESSION_HEADER && v == "s-1"),
            "tools/list must carry the session id: {list_headers:?}"
        );
        assert!(sent[2].0.contains("\"tools/list\""), "{}", sent[2].0);
    }

    /// A server that pages its list is followed to the end.
    #[test]
    fn list_tools_follows_next_cursor() {
        let post = Scripted::new(vec![
            opened("s-1"),
            json_answer(json!({})),
            json_answer(json!({ "jsonrpc": "2.0", "id": 2, "result": {
                "tools": [{ "name": "a", "inputSchema": {} }], "nextCursor": "p2" } })),
            json_answer(json!({ "jsonrpc": "2.0", "id": 3, "result": {
                "tools": [{ "name": "b", "inputSchema": {} }] } })),
        ]);
        let names: Vec<String> = list_tools(
            &post,
            "http://x/mcp",
            &[],
            std::time::Duration::from_secs(1),
        )
        .unwrap()
        .into_iter()
        .map(|t| t.name)
        .collect();
        assert_eq!(names, ["a", "b"]);
        assert!(post.sent.lock().unwrap()[3].0.contains("\"cursor\":\"p2\""));
    }

    /// A tool listed without a schema gets an empty object schema rather
    /// than being dropped: the config decides what the model sees.
    #[test]
    fn a_listed_tool_without_a_schema_gets_an_empty_object() {
        let post = Scripted::new(vec![
            opened("s"),
            json_answer(json!({})),
            json_answer(
                json!({ "jsonrpc": "2.0", "id": 2, "result": { "tools": [{ "name": "a" }] } }),
            ),
        ]);
        let tools = list_tools(
            &post,
            "http://x/mcp",
            &[],
            std::time::Duration::from_secs(1),
        )
        .unwrap();
        assert_eq!(tools[0].input_schema, json!({ "type": "object" }));
    }

    /// `call_tool` goes through the injected `Post`, not a global client.
    #[test]
    fn call_tool_uses_the_injected_post() {
        let post = Scripted::new(vec![
            opened("s"),
            json_answer(json!({})),
            json_answer(json!({ "jsonrpc": "2.0", "id": 2, "result": {
                "isError": true, "content": [{ "type": "text", "text": "{\"why\":\"no\"}" }] } })),
        ]);
        let outcome = call_tool(
            &post,
            "http://x/mcp",
            "t",
            json!({}),
            &[],
            std::time::Duration::from_secs(1),
        )
        .unwrap();
        assert!(outcome.is_error);
        assert_eq!(outcome.value["why"], json!("no"));
    }

    /// One session, many calls: one `initialize`, the session id on every
    /// call, and a fresh request id for each. Servers key in-flight requests
    /// by id within a session, so two concurrent calls must not share one.
    #[test]
    fn a_session_is_opened_once_and_numbers_its_calls() {
        let post = Scripted::new(vec![
            opened("s-9"),
            json_answer(json!({})),
            json_answer(json!({ "jsonrpc": "2.0", "id": 2, "result": text_result("{\"n\":1}") })),
            json_answer(json!({ "jsonrpc": "2.0", "id": 3, "result": text_result("{\"n\":2}") })),
        ]);
        let t = std::time::Duration::from_secs(1);
        let session = Session::open(&post, "http://x/mcp", &[], t).unwrap();
        let first = session
            .call_tool(&post, "http://x/mcp", "a", json!({}), &[], t)
            .unwrap();
        let second = session
            .call_tool(&post, "http://x/mcp", "b", json!({}), &[], t)
            .unwrap();
        assert_eq!(first.value["n"], json!(1));
        assert_eq!(second.value["n"], json!(2));

        let sent = post.sent.lock().unwrap();
        assert_eq!(sent.len(), 4, "initialize, initialized, and two calls");
        assert_eq!(
            sent.iter()
                .filter(|(body, _)| body.contains("\"initialize\""))
                .count(),
            1
        );
        for (body, headers) in &sent[2..] {
            assert!(body.contains("\"tools/call\""), "{body}");
            assert!(
                headers
                    .iter()
                    .any(|(k, v)| k == SESSION_HEADER && v == "s-9"),
                "{headers:?}"
            );
        }
        assert!(sent[2].0.contains("\"id\":2"), "{}", sent[2].0);
        assert!(sent[3].0.contains("\"id\":3"), "{}", sent[3].0);
    }

    /// `go-sdk` answers a session id it does not know with 404, which is
    /// what a server restart looks like from here.
    #[test]
    fn a_404_on_a_call_is_a_session_the_server_forgot() {
        let mut gone = response("session not found", Some("text/plain"));
        gone.code = 404;
        let post = Scripted::new(vec![opened("s-1"), json_answer(json!({})), gone]);
        let t = std::time::Duration::from_secs(1);
        let session = Session::open(&post, "http://x/mcp", &[], t).unwrap();
        let err = session
            .call_tool(&post, "http://x/mcp", "a", json!({}), &[], t)
            .unwrap_err();
        assert!(err.is_session_gone(), "{err}");

        let opening = CallError::Status {
            code: 404,
            body: String::new(),
            phase: "MCP initialize",
        };
        assert!(
            !opening.is_session_gone(),
            "a 404 while opening is a wrong URL, not a lost session"
        );
    }
}
