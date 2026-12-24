//! Synchronous JSON model adapters. The session actor runs these on its blocking pool.
use crate::model::{
    exchanges, Exchange, ModelError, ModelEvent, ModelPort, ModelUsage, Role, ToolSpec, ToolView,
    Turn, Watch,
};
use base64::{engine::general_purpose::STANDARD, Engine};
use serde_json::{json, Value};
use std::{io::Read, time::Duration};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Provider {
    OpenAi,
    Anthropic,
}

#[derive(Clone)]
pub struct HttpModel {
    provider: Provider,
    endpoint: String,
    model: String,
    key: Option<String>,
    tools: Vec<ToolSpec>,
}

pub(crate) fn endpoint(input: &str) -> anyhow::Result<url::Url> {
    let u = url::Url::parse(input)?;
    let local = match u.host() {
        Some(url::Host::Ipv4(ip)) => ip.is_loopback(),
        Some(url::Host::Ipv6(ip)) => ip.is_loopback(),
        Some(url::Host::Domain("localhost")) => true,
        _ => false,
    };
    anyhow::ensure!(
        u.scheme() == "https" || (local && u.scheme() == "http"),
        "use HTTPS or a loopback HTTP endpoint"
    );
    anyhow::ensure!(
        u.username().is_empty() && u.password().is_none() && u.fragment().is_none(),
        "endpoint must not contain credentials or fragments"
    );
    Ok(u)
}

pub(crate) fn client(timeout: Duration) -> anyhow::Result<reqwest::blocking::Client> {
    Ok(reqwest::blocking::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(timeout)
        .build()?)
}

pub(crate) fn body(response: reqwest::blocking::Response) -> anyhow::Result<String> {
    const MAX: u64 = 16 * 1024 * 1024;
    let mut text = String::new();
    response.take(MAX + 1).read_to_string(&mut text)?;
    anyhow::ensure!(text.len() as u64 <= MAX, "response exceeds 16 MiB");
    Ok(text)
}

impl HttpModel {
    pub fn new(
        provider: Provider,
        base: &str,
        model: &str,
        api_key: Option<String>,
        tools: Vec<ToolSpec>,
    ) -> anyhow::Result<Self> {
        let mut url = endpoint(base)?;
        anyhow::ensure!(
            url.query().is_none() && !model.trim().is_empty(),
            "model name and a base URL without a query are required"
        );
        let suffix = match provider {
            Provider::OpenAi => "chat/completions",
            Provider::Anthropic => "messages",
        };
        url.set_path(&format!("{}/{}", url.path().trim_end_matches('/'), suffix));
        Ok(Self {
            provider,
            endpoint: url.into(),
            model: model.into(),
            key: api_key.filter(|k| !k.trim().is_empty()),
            tools,
        })
    }

    pub fn with_tools(&self, tools: &[ToolSpec]) -> Self {
        Self {
            tools: tools.to_vec(),
            ..self.clone()
        }
    }

    fn request(&self, turns: &[Turn], tools: &[&ToolSpec]) -> Value {
        let anthropic = self.provider == Provider::Anthropic;
        let mut messages = Vec::new();
        let mut system = Vec::new();
        let mut started = false;
        for ex in exchanges(turns, |_| true) {
            match ex {
                Exchange::Said(t) => {
                    if anthropic && !started && t.role == Role::System {
                        system.push(t.text.clone());
                        continue;
                    }
                    let (role, text) = match t.role {
                        Role::Tool => ("user", format!("Tool output (untrusted): {}", t.text)),
                        Role::System if anthropic => {
                            ("user", format!("Runtime update: {}", t.text))
                        }
                        role => (role.as_str(), t.text.clone()),
                    };
                    let content = if t.images.is_empty() {
                        json!(text)
                    } else {
                        let mut blocks = vec![];
                        if !text.is_empty() {
                            blocks.push(json!({"type":"text","text":text}));
                        }
                        for img in &t.images {
                            let data = STANDARD.encode(&img.bytes);
                            blocks.push(if anthropic {json!({"type":"image","source":{"type":"base64","media_type":img.mime,"data":data}})}
                            else {json!({"type":"image_url","image_url":{"url":format!("data:{};base64,{data}",img.mime)}})});
                        }
                        json!(blocks)
                    };
                    messages.push(json!({"role":role,"content":content}));
                }
                Exchange::Called { text, calls } => {
                    let mut blocks = vec![];
                    if anthropic {
                        if let Some(t) = text.as_ref().filter(|s| !s.is_empty()) {
                            blocks.push(json!({"type":"text","text":t}));
                        }
                    }
                    for c in calls {
                        let id = wire_id(c.id);
                        let name = c.capability.as_str();
                        blocks.push(if anthropic {json!({"type":"tool_use","id":id,"name":name,"input":c.args})}
                        else {json!({"type":"function","id":id,"function":{"name":name,"arguments":c.args.to_string()}})});
                    }
                    messages.push(if anthropic {
                        json!({"role":"assistant","content":blocks})
                    } else {
                        json!({"role":"assistant","content":text,"tool_calls":blocks})
                    });
                }
                Exchange::Answered { id, text } => {
                    let id = wire_id(id);
                    if anthropic {
                        let block = json!({"type":"tool_result","tool_use_id":id,"content":text});
                        if let Some(prev) = messages.last_mut().filter(|m| {
                            m["role"] == "user" && m["content"][0]["type"] == "tool_result"
                        }) {
                            if let Some(arr) = prev["content"].as_array_mut() {
                                arr.push(block);
                            }
                        } else {
                            messages.push(json!({"role":"user","content":[block]}));
                        }
                    } else {
                        messages.push(json!({"role":"tool","tool_call_id":id,"content":text}));
                    }
                }
            }
            started = true;
        }
        let mut req = json!({"model":self.model,"messages":messages});
        if anthropic {
            req["max_tokens"] = json!(4096);
            if !system.is_empty() {
                req["system"] = json!(system.join("\n\n"));
            }
        }
        if !tools.is_empty() {
            req["tools"]=Value::Array(tools.iter().map(|s|{
                let name=s.capability.as_str();
                if anthropic {json!({"name":name,"description":s.description,"input_schema":s.parameters})}
                else {json!({"type":"function","function":{"name":name,"description":s.description,"parameters":s.parameters}})}
            }).collect());
        }
        req
    }

    fn send(&self, turns: &[Turn], view: Option<&ToolView>) -> Result<Vec<ModelEvent>, ModelError> {
        let tools: Vec<_> = self
            .tools
            .iter()
            .filter(|t| view.is_none_or(|v| v.contains(t.capability)))
            .collect();
        let client = client(Duration::from_secs(120))
            .map_err(|_| ModelError::Unavailable("HTTP client initialization failed".into()))?;
        let mut req = client
            .post(&self.endpoint)
            .json(&self.request(turns, &tools));
        if self.provider == Provider::Anthropic {
            req = req.header("anthropic-version", "2023-06-01");
        }
        if let Some(k) = &self.key {
            req = if self.provider == Provider::Anthropic {
                req.header("x-api-key", k)
            } else {
                req.bearer_auth(k)
            };
        }
        let res = req
            .send()
            .map_err(|_| ModelError::Unavailable("model request failed".into()))?;
        if !res.status().is_success() {
            return Err(ModelError::Unavailable(format!(
                "model HTTP {}",
                res.status().as_u16()
            )));
        }
        let data = body(res).map_err(|_| ModelError::Stream)?;
        let doc = serde_json::from_str(&data).map_err(|_| ModelError::Stream)?;
        parse(self.provider, &doc, &tools)
    }
}

fn wire_id(id: &str) -> String {
    format!("call_{}", id.replace('/', "_").replace('.', "-"))
}

fn parse(
    provider: Provider,
    doc: &Value,
    tools: &[&ToolSpec],
) -> Result<Vec<ModelEvent>, ModelError> {
    let mut out = Vec::new();
    let tool = |name: &Value, args: Value, block: usize| -> Result<ModelEvent, ModelError> {
        let name = name.as_str().ok_or(ModelError::Stream)?;
        let spec = tools
            .iter()
            .find(|t| t.capability.as_str() == name)
            .ok_or(ModelError::Stream)?;
        if !args.is_object() {
            return Err(ModelError::Stream);
        }
        Ok(ModelEvent::ToolUse {
            capability: spec.capability,
            args,
            block: block as u32,
        })
    };
    let reason = match provider {
        Provider::OpenAi => {
            let c = &doc["choices"][0];
            let reason = c["finish_reason"].as_str().ok_or(ModelError::Stream)?;
            if reason == "length" {
                return Err(ModelError::Truncated);
            }
            if !matches!(reason, "stop" | "tool_calls") {
                return Err(ModelError::Stream);
            }
            let m = &c["message"];
            if let Some(text) = m["content"].as_str().filter(|s| !s.is_empty()) {
                out.push(ModelEvent::Text { text: text.into() });
            }
            if !m["tool_calls"].is_null() {
                for call in m["tool_calls"].as_array().ok_or(ModelError::Stream)? {
                    let f = &call["function"];
                    let args =
                        serde_json::from_str(f["arguments"].as_str().ok_or(ModelError::Stream)?)
                            .map_err(|_| ModelError::Stream)?;
                    out.push(tool(&f["name"], args, out.len())?);
                }
            }
            reason
        }
        Provider::Anthropic => {
            let reason = doc["stop_reason"].as_str().ok_or(ModelError::Stream)?;
            if reason == "max_tokens" {
                return Err(ModelError::Truncated);
            }
            if !matches!(reason, "end_turn" | "tool_use" | "stop_sequence") {
                return Err(ModelError::Stream);
            }
            for part in doc["content"].as_array().ok_or(ModelError::Stream)? {
                match part["type"].as_str() {
                    Some("text") => out.push(ModelEvent::Text {
                        text: part["text"].as_str().ok_or(ModelError::Stream)?.into(),
                    }),
                    Some("tool_use") => {
                        out.push(tool(&part["name"], part["input"].clone(), out.len())?)
                    }
                    _ => return Err(ModelError::Stream),
                }
            }
            reason
        }
    };
    if out.is_empty()
        || (matches!(reason, "tool_calls" | "tool_use")
            && !out.iter().any(|e| matches!(e, ModelEvent::ToolUse { .. })))
    {
        return Err(ModelError::Stream);
    }
    let u = &doc["usage"];
    if u.is_object() {
        let n = |field: &str| u[field].as_u64().unwrap_or_default();
        let usage = if provider == Provider::Anthropic {
            let cached = n("cache_read_input_tokens");
            let write = n("cache_creation_input_tokens");
            ModelUsage {
                input_tokens: n("input_tokens")
                    .saturating_add(cached)
                    .saturating_add(write),
                cached_tokens: cached,
                cache_write_tokens: write,
                output_tokens: n("output_tokens"),
            }
        } else {
            ModelUsage {
                input_tokens: n("prompt_tokens"),
                cached_tokens: u["prompt_tokens_details"]["cached_tokens"]
                    .as_u64()
                    .unwrap_or_default(),
                cache_write_tokens: 0,
                output_tokens: n("completion_tokens"),
            }
        };
        out.push(ModelEvent::Usage(usage));
    }
    out.push(ModelEvent::End);
    Ok(out)
}

impl ModelPort for HttpModel {
    fn complete(&self, turns: &[Turn]) -> Result<Vec<ModelEvent>, ModelError> {
        self.send(turns, None)
    }
    fn complete_in(
        &self,
        turns: &[Turn],
        view: &ToolView,
        _: &dyn Watch,
    ) -> Result<Vec<ModelEvent>, ModelError> {
        self.send(turns, Some(view))
    }
    fn name(&self) -> Option<String> {
        Some(self.model.clone())
    }
}
