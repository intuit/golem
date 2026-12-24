//! Register discovered MCP capabilities on a session. Applications supply
//! the transport, auth resolver and hook policy when constructing the bridge.
use golem_core::types::{CapabilityResult, Outcome, Payload, Trust};
use golem_mcp::bridge::{Availability, Bridge};
use golem_session::tools::{AsyncCall, Tools};
use serde_json::json;
use std::sync::Arc;

pub use golem_mcp::{bridge, client, resilient};

/// What a startup log says about `bridge`: unavailable servers, configured
/// tools a server did not list, and every tool trusted past fencing.
pub fn report(bridge: &Bridge) -> Vec<String> {
    let mut lines = Vec::new();
    for status in bridge.status() {
        match status.availability {
            Availability::Unavailable(why) => lines.push(format!(
                "mcp server {} ({}) is unavailable: {why}",
                status.server, status.url
            )),
            Availability::Available { missing, invalid } => {
                if !missing.is_empty() {
                    lines.push(format!(
                        "mcp server {} does not list {}; not offered",
                        status.server,
                        missing.join(", ")
                    ));
                }
                for (tool, why) in invalid {
                    lines.push(format!(
                        "mcp tool {} on {} is not offered: {why}",
                        tool, status.server
                    ));
                }
            }
        }
    }
    for tool in bridge.tools() {
        if let Some(reason) = &tool.trust_reason {
            lines.push(format!(
                "mcp tool {} is trusted: {reason}",
                tool.id().as_str()
            ));
        }
    }
    lines
}

/// Register every tool `bridge` discovered, each call on a blocking
/// thread.
///
/// # Errors
///
/// When a bridged name is already registered.
pub fn register(tools: &mut Tools, bridge: &Bridge) -> anyhow::Result<()> {
    for tool in bridge.tools() {
        let name = tool.id().as_str().to_string();
        let description = tool.spec.description.clone();
        let parameters = tool.spec.parameters.clone();
        let decl = tool.decl.clone();
        let class = decl.class();
        let tool = Arc::new(tool);
        tools
            .add_declared(decl, move |call: AsyncCall| {
                let tool = Arc::clone(&tool);
                async move {
                    let AsyncCall { request, scope, .. } = call;
                    let (effect, capability, block) =
                        (request.effect.clone(), request.capability, request.block);
                    tokio::task::spawn_blocking(move || tool.call(&request, &scope))
                        .await
                        // A panicked call is a failed call, and still answers.
                        .unwrap_or_else(|e| CapabilityResult {
                            effect,
                            capability,
                            outcome: Outcome::Failed,
                            payload: Payload::inline_text(
                                &json!({ "error": e.to_string() }).to_string(),
                                class,
                            ),
                            classification: class,
                            trust: Trust::Untrusted,
                            subtree: None,
                            block,
                        })
                }
            })
            .map_err(anyhow::Error::msg)?;
        tools
            .describe_schema(&name, &description, parameters)
            .map_err(anyhow::Error::msg)?;
    }
    Ok(())
}

use crate::provider;
use golem_core::{breaker::Policy, capabilities::Registry, types::TrustedScope};
use golem_mcp::{
    bridge::{auth::SendAttempt, AuthSpec, Authenticator, Config},
    client::Post,
    resilient::ResilientPost,
};
use serde_json::Value;
use std::time::Duration;

pub struct HttpPost;
impl Post for HttpPost {
    fn post(
        &self,
        url: &str,
        body: &str,
        headers: &[(&str, String)],
        carry: Option<&str>,
        timeout: Duration,
    ) -> anyhow::Result<client::Response> {
        let url = provider::endpoint(url)?;
        let mut request = provider::client(timeout)?
            .post(url)
            .header("content-type", "application/json")
            .header("accept", "application/json, text/event-stream")
            .body(body.to_owned());
        for (k, v) in headers {
            request = request.header(*k, v);
        }
        let r = request.send().map_err(|e| {
            if e.is_connect() {
                anyhow::Error::new(client::NotSent("connection failed".into()))
            } else {
                anyhow::anyhow!("MCP request failed")
            }
        })?;
        let header = |key: &str| r.headers().get(key)?.to_str().ok().map(String::from);
        Ok(client::Response {
            code: r.status().as_u16(),
            retry_after: header("retry-after")
                .and_then(|s| s.parse().ok())
                .map(Duration::from_secs),
            content_type: header("content-type"),
            carried_header: carry.and_then(header),
            body: provider::body(r)?,
        })
    }
}
struct Bearer(String);
impl Authenticator for Bearer {
    fn account(&self) -> Result<String, String> {
        Ok("configured".into())
    }
    fn send(
        &self,
        _: &str,
        _: Option<&TrustedScope>,
        attempt: &SendAttempt<'_>,
    ) -> Result<(), String> {
        attempt(&[("Authorization", format!("Bearer {}", self.0))]).map_err(|e| e.to_string())
    }
}
fn resolve(spec: &AuthSpec) -> anyhow::Result<Arc<dyn Authenticator>> {
    anyhow::ensure!(
        spec.kind == "bearer" && spec.settings.len() == 1,
        "expected bearer authentication with token_env"
    );
    let key = spec
        .settings
        .get("token_env")
        .ok_or_else(|| anyhow::anyhow!("missing token_env"))?;
    anyhow::ensure!(
        key.starts_with("GOLEM_MCP_") && key.ends_with("_TOKEN"),
        "expected GOLEM_MCP_*_TOKEN"
    );
    let token = std::env::var(key)
        .ok()
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| anyhow::anyhow!("missing {key}"))?;
    Ok(Arc::new(Bearer(token)))
}

/// Resolve only tools declared by the bundle, with no implicit credentials.
pub fn discover(agent: Arc<crate::agent::Agent>) -> anyhow::Result<Bridge> {
    let config = agent.mcp().clone();
    not_builtin(&config)?;
    let post = Arc::new(ResilientPost::new(Arc::new(HttpPost), Policy::default()));
    for (name, s) in &config.servers {
        let url = s
            .url_env
            .as_ref()
            .and_then(|k| std::env::var(k).ok())
            .unwrap_or_else(|| s.url.clone());
        let endpoint = provider::endpoint(&url)?;
        anyhow::ensure!(
            endpoint.query().is_none(),
            "use MCP authentication headers instead of URL parameters"
        );
        post.configure(
            &url,
            name,
            s.breaker
                .as_ref()
                .map_or_else(Policy::default, |p| p.clone().over(Policy::default())),
        );
    }
    let bridge = Bridge::new(
        config,
        post,
        &move |spec| hook(&agent, spec),
        &resolve,
        Arc::new(|k| std::env::var(k).ok()),
    )?;
    bridge.refresh();
    Ok(bridge)
}

#[cfg(not(feature = "wasm"))]
fn hook(
    _: &crate::agent::Agent,
    _: &bridge::config::HookSpec,
) -> anyhow::Result<Arc<dyn bridge::hook::HookPort>> {
    anyhow::bail!("Python hooks require --features wasm and a built guest")
}
#[cfg(feature = "wasm")]
fn hook(
    agent: &crate::agent::Agent,
    spec: &bridge::config::HookSpec,
) -> anyhow::Result<Arc<dyn bridge::hook::HookPort>> {
    use anyhow::Context;
    anyhow::ensure!(
        spec.kind == bridge::config::HookKind::Python,
        "only Python hooks are available"
    );
    let key = golem_agent::hook_key(
        agent.mcp_path(),
        spec.path.as_ref().context("missing Python hook path")?,
    )
    .map_err(anyhow::Error::msg)?;
    let source = std::str::from_utf8(agent.file(&key).context("missing hook in bundle")?)?;
    let runtime = crate::script::load().context("could not load Python guest")?;
    Ok(Arc::new(python::PythonHook::new(source.into(), runtime)?))
}

#[cfg(feature = "wasm")]
mod python {
    use super::*;
    use golem_core::executor::{ScriptAbort, ScriptHost, ScriptPort};
    use golem_mcp::bridge::hook::{HookFailure, HookPort};
    /// Refuse any import but `json`, the one module every runtime we might ship
    /// has. A portability check, not a sandbox: the runtime is the sandbox.
    fn portable(source: &str) -> anyhow::Result<()> {
        if source.contains("__import__") || source.contains("importlib") {
            anyhow::bail!("a hook may import only `json`, and only with `import json`");
        }
        for (n, line) in source.lines().enumerate() {
            let line = line.trim_start();
            let modules: Vec<&str> = if let Some(rest) = line.strip_prefix("import ") {
                rest.split(',')
                    .map(|m| m.split_whitespace().next().unwrap_or_default())
                    .collect()
            } else if let Some(rest) = line.strip_prefix("from ") {
                vec![rest.split_whitespace().next().unwrap_or_default()]
            } else {
                continue;
            };
            if let Some(m) = modules.into_iter().find(|m| *m != "json") {
                anyhow::bail!(
                    "line {}: imports `{m}`; a hook may import only `json`",
                    n + 1
                );
            }
        }
        Ok(())
    }

    /// Defaults a hook file overrides by defining the same names.
    ///
    /// The guest hands every `run_code` program more than `json`; a hook gets
    /// only `json`, so a hook that works here works on a smaller runtime too.
    const PRELUDE: &str = "\
for _name in ('collections', 'datetime', 'decimal', 'itertools', 'math', 're',
              'statistics', 'sql', 'table', 'Frame', 'FrameError'):
    globals().pop(_name, None)

class HookFailure(Exception):
    pass

def arguments(tool, args):
    return args

def result(tool, value):
    return value
";

    /// A hook written in Python, run once per call in a fresh guest.
    pub struct PythonHook {
        source: String,
        runtime: Arc<dyn ScriptPort>,
    }

    impl PythonHook {
        /// A hook running `source` on `runtime`.
        ///
        /// # Errors
        ///
        /// When `source` imports anything but `json`.
        pub fn new(source: String, runtime: Arc<dyn ScriptPort>) -> anyhow::Result<Self> {
            portable(&source)?;
            Ok(Self { source, runtime })
        }

        fn run(&self, entry: &str, tool: &str, value: &Value) -> Result<Value, HookFailure> {
            // A JSON string literal is a Python one: serde_json escapes only
            // quotes, backslashes and control characters, all as Python does.
            let literal = |s: &str| serde_json::to_string(s).unwrap_or_else(|_| "\"\"".into());
            let program = format!(
                "{PRELUDE}\n{}\n\n{entry}({}, json.loads({}))\n",
                self.source,
                literal(tool),
                literal(&value.to_string()),
            );
            self.runtime
                .run(&program, &mut NoCapabilities)
                .result
                .map_err(|e| match e.strip_prefix("HookFailure: ") {
                    Some(message) => HookFailure::new(message),
                    None => HookFailure::new(format!("hook error: {e}")),
                })
        }
    }

    impl HookPort for PythonHook {
        fn arguments(&self, tool: &str, args: Value) -> Result<Value, HookFailure> {
            self.run("arguments", tool, &args)
        }

        fn result(&self, tool: &str, value: Value) -> Result<Value, HookFailure> {
            self.run("result", tool, &value)
        }
    }
    /// The host a hook runs against: no capabilities at all.
    struct NoCapabilities;

    impl ScriptHost for NoCapabilities {
        fn capabilities(&self) -> Vec<String> {
            Vec::new()
        }

        fn call(&mut self, name: &str, _: Value) -> Result<Value, ScriptAbort> {
            Err(ScriptAbort(format!("a hook cannot call {name}")))
        }

        fn records(
            &mut self,
            name: &str,
            _: Value,
        ) -> Result<Result<Vec<u8>, String>, ScriptAbort> {
            Err(ScriptAbort(format!("a hook cannot call {name}")))
        }
    }
}
fn not_builtin(config: &Config) -> anyhow::Result<()> {
    let builtin = Registry::builtin();
    for (server, s) in &config.servers {
        for (key, tool) in &s.tools {
            let name = tool.exposed_name(key);
            if builtin.parse(name).is_some() {
                anyhow::bail!(
                    "mcp config: servers.{server}.tools.{key}: `{name}` is a built-in capability; set `as`"
                );
            }
        }
    }
    Ok(())
}
pub fn probe_status(bridge: &Bridge) -> Value {
    json!({
        "servers": bridge.status().iter().map(|s| {
            let mut row = json!({
                "server": s.server,
                "url": s.url,
                "account": s.account,
                "availability": format!("{:?}", s.availability),
            });
            if let Availability::Available { missing, invalid, .. } = &s.availability {
                if !missing.is_empty() {
                    row["missing"] = json!(missing);
                }
                if !invalid.is_empty() {
                    row["invalid"] = json!(
                        invalid
                            .iter()
                            .map(|(tool, reason)| json!({ "tool": tool, "reason": reason }))
                            .collect::<Vec<_>>()
                    );
                }
            }
            row
        }).collect::<Vec<_>>(),
        "tools": bridge.tools().iter().map(|t| json!({
            "name": t.id().as_str(), "description": t.spec.description,
            "parameters": t.spec.parameters,
        })).collect::<Vec<_>>(),
    })
}

/// Run one offered tool outside any session, as a model call in a fixed
/// scope. `app` is the session's app a `scope.app` argument is bound to;
/// without one, such a tool fails as an app-less session's would.
/// Blocking.
///
/// # Errors
///
/// When `name` is not offered.
pub fn probe_call(
    bridge: &Bridge,
    name: &str,
    args: Value,
    app: Option<golem_core::types::AppId>,
) -> anyhow::Result<Value> {
    use golem_core::types::{
        BlockIndex, Class, DispatchRequest, EffectId, EffectPath, EpochId, FlowLabel, Seq,
        SessionId, SubjectId, TenantId, TrustedScope,
    };
    let tools = bridge.tools();
    let Some(tool) = tools.iter().find(|t| t.id().as_str() == name) else {
        anyhow::bail!("{name} is not offered; run `golem mcp status` to see what is");
    };
    let mut registry = Registry::new();
    registry
        .register(tool.decl.clone())
        .map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let decl = registry
        .get(tool.id())
        .ok_or_else(|| anyhow::anyhow!("missing tool declaration"))?;
    anyhow::ensure!(
        !decl.mutating && !decl.egress && decl.scope.is_none() && decl.initiator.allows_model(),
        "diagnostics allow only unscoped, read-only model tools without egress"
    );
    let request = DispatchRequest {
        effect: EffectId::new(
            SessionId::from_raw(1),
            EpochId::INITIAL,
            Seq::from_raw(1),
            EffectPath::root(0),
        ),
        capability: tool.id(),
        args,
        initiator_is_model: true,
        nested: false,
        pc_label: FlowLabel::operational_trusted(),
        arg_label: FlowLabel::operational_trusted(),
        classification_ceiling: Class::Operational,
        mutating: false,
        block: BlockIndex::from_raw(0),
    };
    let scope = TrustedScope::resolve(
        TenantId::from_raw(1),
        SubjectId::from_raw(1),
        SessionId::from_raw(1),
        Vec::new(),
        0,
    );
    let scope = match app {
        Some(app) => scope.with_app(app),
        None => scope,
    };
    let r = tool.call(&request, &scope);
    let text = r.payload.as_text().unwrap_or_default();
    Ok(json!({
        "outcome": format!("{:?}", r.outcome),
        "value": serde_json::from_str::<Value>(text).unwrap_or_else(|_| Value::String(text.to_string())),
    }))
}
