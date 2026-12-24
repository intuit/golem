//! `mcp.toml`: which servers, which tools, and what each tool may be.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::time::Duration;

use golem_core::breaker::Policy;
use golem_core::types::{Approval, ArgPointer, CapabilityId, Class, Initiator, ScopeRule, Trust};
use serde::Deserialize;
use serde_json::Value;

#[cfg(feature = "schema")]
use schemars::{json_schema, JsonSchema, Schema, SchemaGenerator};

use crate::bridge::spec;

/// Why `mcp.toml` was refused. One message, naming the key at fault.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("mcp config: {0}")]
pub struct ConfigError(pub String);

fn refuse<T>(message: String) -> Result<T, ConfigError> {
    Err(ConfigError(message))
}

/// The whole file.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Config {
    /// Servers by the name the file gives them.
    #[serde(default)]
    pub servers: BTreeMap<String, Server>,
}

/// One MCP server.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Server {
    /// Streamable HTTP endpoint, path included.
    pub url: String,
    /// Environment variable that overrides `url` when set and not blank.
    #[serde(default)]
    pub url_env: Option<String>,
    /// How calls authenticate. Required, so "no credential" is said, not
    /// assumed.
    #[cfg_attr(feature = "schema", schemars(schema_with = "auth_spec_schema"))]
    pub auth: AuthSpec,
    /// Per request.
    #[serde(default = "default_timeout_secs")]
    pub timeout_secs: u64,
    /// Default trust for this server's tools.
    #[serde(default)]
    #[cfg_attr(feature = "schema", schemars(schema_with = "trust_schema"))]
    pub trust: Trust,
    /// Per-server argument and result logic.
    #[serde(default)]
    pub hook: Option<HookSpec>,
    /// The allowlist: only these tools are exposed.
    #[serde(default)]
    pub tools: BTreeMap<String, ToolConfig>,
    /// Whether the bridge asks the server for its tools. `false` registers
    /// the configured tools without asking, for a server whose every
    /// exchange needs a session's credential, which discovery runs without.
    /// Every tool then declares its own `parameters`.
    #[serde(default = "default_discover")]
    pub discover: bool,
    /// This server's circuit breaker, where it differs from the process's.
    #[serde(default)]
    pub breaker: Option<BreakerSpec>,
}

/// A server's `[servers.<name>.breaker]` table: how hard one call tries and
/// when the server is treated as down. Each key left out keeps the process's
/// policy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct BreakerSpec {
    /// Sends within one call, counting the first. Only a send that never
    /// left is sent again.
    pub attempts: Option<u32>,
    /// The first wait between sends; it doubles per send.
    pub backoff_base_ms: Option<u64>,
    /// The longest wait between sends.
    pub backoff_cap_ms: Option<u64>,
    /// Consecutive failures that mark the server down.
    pub open_after: Option<u32>,
    /// The first wait before probing a down server; it doubles per failed
    /// probe.
    pub probe_base_secs: Option<u64>,
    /// The longest wait between probes.
    pub probe_cap_secs: Option<u64>,
}

impl BreakerSpec {
    /// `base` with this table's keys in place of its own.
    #[must_use]
    pub fn over(&self, base: Policy) -> Policy {
        let ms = |v: Option<u64>, d: Duration| v.map_or(d, Duration::from_millis);
        let secs = |v: Option<u64>, d: Duration| v.map_or(d, Duration::from_secs);
        Policy {
            attempts: self.attempts.unwrap_or(base.attempts),
            backoff_base: ms(self.backoff_base_ms, base.backoff_base),
            backoff_cap: ms(self.backoff_cap_ms, base.backoff_cap),
            open_after: self.open_after.unwrap_or(base.open_after),
            probe_base: secs(self.probe_base_secs, base.probe_base),
            probe_cap: secs(self.probe_cap_secs, base.probe_cap),
            ..base
        }
    }

    fn check(&self) -> Result<(), String> {
        for (key, value) in [
            ("attempts", self.attempts.map(u64::from)),
            ("open_after", self.open_after.map(u64::from)),
            ("probe_base_secs", self.probe_base_secs),
        ] {
            if value == Some(0) {
                return Err(format!("{key} must be above 0"));
            }
        }
        for (low, high, base, cap) in [
            (
                "backoff_base_ms",
                "backoff_cap_ms",
                self.backoff_base_ms,
                self.backoff_cap_ms,
            ),
            (
                "probe_base_secs",
                "probe_cap_secs",
                self.probe_base_secs,
                self.probe_cap_secs,
            ),
        ] {
            if let (Some(base), Some(cap)) = (base, cap) {
                if base > cap {
                    return Err(format!("{low} is above {high}"));
                }
            }
        }
        Ok(())
    }
}

fn default_timeout_secs() -> u64 {
    30
}

fn default_discover() -> bool {
    true
}

/// How a server's calls authenticate: a kind, and that kind's settings.
///
/// `none` is the only kind this crate knows. Every other kind is resolved by
/// the root, which owns credentials, and which refuses a kind or a setting
/// it does not know.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuthSpec {
    /// Which scheme, e.g. `none` or a root's `bearer`.
    pub kind: String,
    /// The scheme's own keys, e.g. `app_id_env`.
    pub settings: BTreeMap<String, String>,
}

impl AuthSpec {
    /// No credential.
    pub fn none() -> Self {
        Self {
            kind: "none".to_string(),
            settings: BTreeMap::new(),
        }
    }

    /// Whether this is [`AuthSpec::none`].
    pub fn is_none(&self) -> bool {
        self.kind == "none"
    }
}

impl<'de> Deserialize<'de> for AuthSpec {
    /// `"kind"`, or `{ kind = "…", key = "value", … }` with string values.
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        use serde::de::Error;
        let (kind, settings) = match Value::deserialize(d)? {
            Value::String(kind) => (kind, BTreeMap::new()),
            Value::Object(mut map) => {
                let kind = match map.remove("kind") {
                    Some(Value::String(kind)) => kind,
                    _ => return Err(D::Error::custom("auth needs `kind`")),
                };
                let mut settings = BTreeMap::new();
                for (key, value) in map {
                    match value {
                        Value::String(v) => settings.insert(key, v),
                        other => {
                            return Err(D::Error::custom(format!(
                                "auth.{key} must be a string, not {other}"
                            )))
                        }
                    };
                }
                (kind, settings)
            }
            other => {
                return Err(D::Error::custom(format!(
                    "auth must be a kind or a table, not {other}"
                )))
            }
        };
        let named = !kind.is_empty()
            && kind
                .chars()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_');
        if !named {
            return Err(D::Error::custom(format!(
                "auth kind {kind:?} is not a snake_case name"
            )));
        }
        if kind == "none" && !settings.is_empty() {
            return Err(D::Error::custom("auth kind `none` takes no settings"));
        }
        Ok(Self { kind, settings })
    }
}

/// Which hook implementation a server uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum HookKind {
    /// A Python source file, run by the root's Python runtime.
    Python,
    /// A hook compiled into the binary.
    Rust,
}

/// `hook = { kind = "python", path = "…" }` or `{ kind = "rust", name = "…" }`.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct HookSpec {
    /// Which implementation.
    pub kind: HookKind,
    /// For `python`: the source file, relative to the config file.
    #[serde(default)]
    pub path: Option<PathBuf>,
    /// For `rust`: the name the root registered it under.
    #[serde(default)]
    pub name: Option<String>,
}

/// One allowlisted tool and its declaration.
#[derive(Clone, Debug, PartialEq, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ToolConfig {
    /// Name offered to the model, when the server's will not do.
    #[serde(default, rename = "as")]
    pub expose_as: Option<String>,
    /// What the model reads. The server's description is never shown.
    pub description: String,
    /// Where the argument schema comes from.
    #[serde(default)]
    #[cfg_attr(feature = "schema", schemars(schema_with = "parameters_schema"))]
    pub parameters: Parameters,
    /// Per-argument text added to the schema.
    #[serde(default)]
    pub arg_descriptions: BTreeMap<String, String>,
    /// Who may call it.
    #[serde(default = "default_initiator")]
    #[cfg_attr(feature = "schema", schemars(schema_with = "initiator_schema"))]
    pub initiator: Initiator,
    /// Whether it changes anything. Defaults to `true`, which fails closed.
    #[serde(default = "default_mutating")]
    pub mutating: bool,
    /// Whether it sends data out of the session. Lets a non-mutating tool
    /// declare `approval`, and subjects it to the untrusted-control rule.
    #[serde(default)]
    pub egress: bool,
    /// Capability that returns what this write stores, when every model reads
    /// it back untrusted; exempts a non-egress write from the untrusted-control
    /// rule. MCP servers are not sent the call's flow label, so clients reading
    /// the stored data outside the model see no untrusted-origin mark.
    #[serde(default)]
    pub read_back: Option<String>,
    /// Whether a call refused for untrusted control, or any call to a
    /// scoped tool, is put to the principal. Needs `initiator = "either"`.
    #[serde(default)]
    #[cfg_attr(feature = "schema", schemars(schema_with = "approval_schema"))]
    pub approval: Approval,
    /// Which argument fields say what a call targets.
    #[serde(default)]
    pub scope: Option<ScopeConfig>,
    /// Whether it may run in the background.
    #[serde(default)]
    pub backgroundable: bool,
    /// Whether a `run_code` program may call it. A program reaches a deferred
    /// tool only once it is loaded, as the model would.
    #[serde(default)]
    pub composable: bool,
    /// Overrides the server's trust.
    #[serde(default)]
    #[cfg_attr(feature = "schema", schemars(schema_with = "optional_trust_schema"))]
    pub trust: Option<Trust>,
    /// Required when the resolved trust is `trusted`.
    #[serde(default)]
    pub trust_reason: Option<String>,
    /// Classification; at most `operational`.
    #[serde(default)]
    #[cfg_attr(feature = "schema", schemars(schema_with = "class_schema"))]
    pub class: Class,
    /// Arguments filled from trusted scope and refused from the model.
    #[serde(default)]
    pub bind: BTreeMap<String, BindSource>,
}

fn default_initiator() -> Initiator {
    Initiator::Model
}

fn default_mutating() -> bool {
    true
}

/// Where a tool's argument schema comes from.
#[derive(Clone, Debug, Default, PartialEq)]
pub enum Parameters {
    /// The server's `inputSchema`, reduced to structure.
    #[default]
    Server,
    /// A top-level object with any fields.
    Open,
    /// An inline JSON Schema; must be `type = "object"`.
    Schema(Value),
}

impl<'de> Deserialize<'de> for Parameters {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        match Value::deserialize(d)? {
            Value::String(s) if s == "server" => Ok(Self::Server),
            Value::String(s) if s == "open" => Ok(Self::Open),
            v @ Value::Object(_) => Ok(Self::Schema(v)),
            other => Err(serde::de::Error::custom(format!(
                "parameters must be \"server\", \"open\", or a schema table, not {other}"
            ))),
        }
    }
}

/// A trusted-scope field an argument may be bound to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
pub enum BindSource {
    /// The session's tenant.
    #[serde(rename = "scope.tenant")]
    Tenant,
    /// The session's subject.
    #[serde(rename = "scope.subject")]
    Subject,
    /// The session itself.
    #[serde(rename = "scope.session")]
    Session,
    /// The app the session authors. A call from a session with none fails.
    #[serde(rename = "scope.app")]
    App,
}

/// `scope = { record = [...] }`, `{ kind = [...], record = [...] }`, or
/// `{ domain = "..." }`. Field names are pointers into the tool's
/// parameters; a bare name is a top-level field.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
#[cfg_attr(feature = "schema", derive(JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ScopeConfig {
    /// Fields naming the record's type.
    #[serde(default)]
    pub kind: Vec<String>,
    /// Fields naming the record.
    #[serde(default)]
    pub record: Vec<String>,
    /// The field holding a URL.
    #[serde(default)]
    pub domain: Option<String>,
}

impl ScopeConfig {
    /// The declaration's rule.
    ///
    /// # Errors
    ///
    /// When a name is not a pointer, `domain` is mixed with `kind` or
    /// `record`, or neither `record` nor `domain` is given.
    pub fn rule(&self) -> Result<ScopeRule, String> {
        let parse = |names: &[String]| {
            names
                .iter()
                .map(|n| ArgPointer::parse(n).map_err(|e| e.to_string()))
                .collect::<Result<Vec<_>, _>>()
        };
        match &self.domain {
            Some(url) if self.kind.is_empty() && self.record.is_empty() => Ok(ScopeRule::Domain {
                url: ArgPointer::parse(url).map_err(|e| e.to_string())?,
            }),
            Some(_) => Err("scope takes `domain` or `kind`/`record`, not both".into()),
            None if self.record.is_empty() => Err("scope needs `record` or `domain`".into()),
            None => Ok(ScopeRule::Entity {
                kind: parse(&self.kind)?,
                record: parse(&self.record)?,
            }),
        }
    }
}

impl Config {
    /// Parse and validate `mcp.toml`.
    ///
    /// # Errors
    ///
    /// On a TOML error, an unknown key, a value outside a vocabulary, or any
    /// rule in spec §2: a missing description, `trusted` without a reason, a
    /// class above operational, a name that is not a capability name, one
    /// name exposed twice, `approval` without `initiator = "either"` or a
    /// write, or a scope that does not fit the tool's schema.
    pub fn parse(text: &str) -> Result<Self, ConfigError> {
        let config: Self = toml::from_str(text).map_err(|e| ConfigError(e.to_string()))?;
        config.validate()?;
        Ok(config)
    }

    fn validate(&self) -> Result<(), ConfigError> {
        let mut seen = BTreeSet::new();
        let mut exposed_tools: BTreeMap<String, (bool, bool, Trust)> = BTreeMap::new();
        for (server_name, server) in &self.servers {
            if server.url.trim().is_empty() {
                return refuse(format!("servers.{server_name}: url is empty"));
            }
            if server.timeout_secs == 0 {
                return refuse(format!(
                    "servers.{server_name}: timeout_secs must be above 0"
                ));
            }
            if let Some(Err(why)) = server.breaker.as_ref().map(BreakerSpec::check) {
                return refuse(format!("servers.{server_name}.breaker: {why}"));
            }
            if let Some(hook) = &server.hook {
                match (hook.kind, &hook.path, &hook.name) {
                    (HookKind::Python, Some(_), None) | (HookKind::Rust, None, Some(_)) => {}
                    (HookKind::Python, _, _) => {
                        return refuse(format!(
                            "servers.{server_name}.hook: python needs `path` and no `name`"
                        ))
                    }
                    (HookKind::Rust, _, _) => {
                        return refuse(format!(
                            "servers.{server_name}.hook: rust needs `name` and no `path`"
                        ))
                    }
                }
            }
            for (tool_name, tool) in &server.tools {
                let at = format!("servers.{server_name}.tools.{tool_name}");
                let exposed = tool.exposed_name(tool_name);
                let id = CapabilityId::new(exposed).map_err(|e| {
                    ConfigError(format!(
                        "{at}: {exposed:?} is not a capability name ({e}); set `as`"
                    ))
                })?;
                if !seen.insert(id) {
                    return refuse(format!("{at}: {exposed:?} is exposed twice"));
                }
                exposed_tools.insert(
                    exposed.to_string(),
                    (tool.mutating, tool.egress, tool.trust_for(server)),
                );
                if tool.description.trim().is_empty() {
                    return refuse(format!("{at}: description is required"));
                }
                if !server.discover && tool.parameters == Parameters::Server {
                    return refuse(format!(
                        "{at}: discover = false needs `parameters` (\"open\" or a schema)"
                    ));
                }
                let reasoned = tool
                    .trust_reason
                    .as_deref()
                    .is_some_and(|r| !r.trim().is_empty());
                if tool.trust_for(server) == Trust::Trusted && !reasoned {
                    return refuse(format!("{at}: trust = \"trusted\" needs a trust_reason"));
                }
                if tool.class > Class::Operational {
                    return refuse(format!(
                        "{at}: class {:?} is above operational; bridged tools answer inline",
                        tool.class
                    ));
                }
                if let Parameters::Schema(schema) = &tool.parameters {
                    if schema.get("type").and_then(Value::as_str) != Some("object") {
                        return refuse(format!("{at}: parameters must be an object schema"));
                    }
                }
                if tool.approval != Approval::Refuse && tool.initiator != Initiator::Either {
                    return refuse(format!(
                        "{at}: approval needs initiator = \"either\": an approved call runs as the principal's"
                    ));
                }
                if tool.approval != Approval::Refuse && !(tool.mutating || tool.egress) {
                    return refuse(format!(
                        "{at}: approval needs mutating or egress; nothing else is ever asked"
                    ));
                }
                if let Some(scope) = &tool.scope {
                    if tool.approval == Approval::Refuse {
                        return refuse(format!(
                            "{at}: scope needs approval = \"ask\" or \"ask_or_auto\""
                        ));
                    }
                    scope
                        .rule()
                        .map_err(|why| ConfigError(format!("{at}: {why}")))?;
                    match &tool.parameters {
                        Parameters::Open => {
                            return refuse(format!(
                                "{at}: a scoped tool needs a schema; parameters = \"open\" has none"
                            ))
                        }
                        Parameters::Schema(_) => {
                            spec::check_scope(tool, &spec::parameters(tool, None))
                                .map_err(|why| ConfigError(format!("{at}: {why}")))?
                        }
                        Parameters::Server => {}
                    }
                }
            }
        }
        for (server_name, server) in &self.servers {
            for (tool_name, tool) in &server.tools {
                let Some(name) = tool.read_back.as_deref() else {
                    continue;
                };
                let at = format!("servers.{server_name}.tools.{tool_name}");
                if tool.egress {
                    return refuse(format!(
                        "{at}: read_back cannot be declared on an egress tool"
                    ));
                }
                let Some(&(mutating, egress, trust)) = exposed_tools.get(name) else {
                    return refuse(format!(
                        "{at}: read_back names {name}, which is not declared in mcp.toml"
                    ));
                };
                if mutating {
                    return refuse(format!("{at}: read_back names {name}, which is mutating"));
                }
                if egress {
                    return refuse(format!("{at}: read_back names {name}, which is egress"));
                }
                if trust == Trust::Trusted {
                    return refuse(format!("{at}: read_back names {name}, which is trusted"));
                }
            }
        }
        Ok(())
    }
}

/// A value from `env`, trimmed, or `None` when absent or blank.
fn pick(env: &dyn Fn(&str) -> Option<String>, key: Option<&str>) -> Option<String> {
    key.and_then(env)
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

impl Server {
    /// The endpoint: `url_env` when set, else `url`, without a trailing slash.
    pub fn url(&self, env: &dyn Fn(&str) -> Option<String>) -> String {
        pick(env, self.url_env.as_deref())
            .unwrap_or_else(|| self.url.trim().to_string())
            .trim_end_matches('/')
            .to_string()
    }

    /// Per-request timeout.
    pub fn timeout(&self) -> Duration {
        Duration::from_secs(self.timeout_secs)
    }
}

impl ToolConfig {
    /// The capability name: `as` when given, else the server's tool name.
    pub fn exposed_name<'a>(&'a self, key: &'a str) -> &'a str {
        self.expose_as.as_deref().unwrap_or(key)
    }

    /// This tool's trust, falling back to its server's.
    pub fn trust_for(&self, server: &Server) -> Trust {
        self.trust.unwrap_or(server.trust)
    }
}

#[cfg(feature = "schema")]
fn trust_schema(_gen: &mut SchemaGenerator) -> Schema {
    json_schema!({ "type": "string", "enum": ["trusted", "untrusted"] })
}

#[cfg(feature = "schema")]
fn optional_trust_schema(_gen: &mut SchemaGenerator) -> Schema {
    trust_schema(_gen)
}

#[cfg(feature = "schema")]
fn initiator_schema(_gen: &mut SchemaGenerator) -> Schema {
    json_schema!({ "type": "string", "enum": ["model", "principal", "either"] })
}

#[cfg(feature = "schema")]
fn approval_schema(_gen: &mut SchemaGenerator) -> Schema {
    json_schema!({ "type": "string", "enum": ["refuse", "ask", "ask_or_auto"] })
}

#[cfg(feature = "schema")]
fn class_schema(_gen: &mut SchemaGenerator) -> Schema {
    json_schema!({
        "type": "string",
        "enum": ["operational", "customer_content", "sensitive"]
    })
}

#[cfg(feature = "schema")]
fn auth_spec_schema(_gen: &mut SchemaGenerator) -> Schema {
    json_schema!({
        "oneOf": [
            {
                "type": "string",
                "pattern": "^[a-z][a-z0-9_]*$"
            },
            {
                "type": "object",
                "required": ["kind"],
                "properties": {
                    "kind": {
                        "type": "string",
                        "pattern": "^[a-z][a-z0-9_]*$"
                    }
                },
                "additionalProperties": { "type": "string" }
            }
        ]
    })
}

#[cfg(feature = "schema")]
fn parameters_schema(_gen: &mut SchemaGenerator) -> Schema {
    json_schema!({
        "oneOf": [
            { "type": "string", "enum": ["server", "open"] },
            {
                "type": "object",
                "required": ["type"],
                "properties": {
                    "type": { "const": "object" }
                }
            }
        ]
    })
}

#[cfg(feature = "schema")]
impl JsonSchema for AuthSpec {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        "AuthSpec".into()
    }

    fn json_schema(_gen: &mut SchemaGenerator) -> Schema {
        auth_spec_schema(_gen)
    }
}

#[cfg(feature = "schema")]
impl JsonSchema for Parameters {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        "Parameters".into()
    }

    fn json_schema(_gen: &mut SchemaGenerator) -> Schema {
        parameters_schema(_gen)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use golem_core::types::{Approval, Class, Initiator, Trust};
    use serde_json::json;

    const BI: &str = r#"
[servers.bi]
url = "https://mcp.example.com/tools/mcp/"
url_env = "GOLEM_BI_ENDPOINT"
auth = { kind = "custom_auth", app_id_env = "GOLEM_BI_APP_ID" }
timeout_secs = 85
hook = { kind = "python", path = "hooks/bi.py" }

[servers.bi.tools.bi_plan]
mutating = false
composable = true
description = "Plan a BI query."
arg_descriptions = { data_query = "The question." }

[servers.bi.tools.run_report]
mutating = false
parameters = "open"
description = "Run a report."
"#;

    #[test]
    fn a_breaker_table_changes_only_the_keys_it_names() {
        let text = format!("{BI}\n[servers.bi.breaker]\nattempts = 5\nbackoff_cap_ms = 4000\n");
        let config = Config::parse(&text).unwrap();
        let spec = config.servers["bi"].breaker.unwrap();
        let policy = spec.over(Policy::default());
        assert_eq!(policy.attempts, 5);
        assert_eq!(policy.backoff_cap, Duration::from_secs(4));
        assert_eq!(
            Policy {
                attempts: 3,
                backoff_cap: Duration::from_secs(2),
                ..policy
            },
            Policy::default(),
            "everything else is the process's"
        );
        assert_eq!(Config::parse(BI).unwrap().servers["bi"].breaker, None);
    }

    #[test]
    fn a_breaker_table_that_cannot_work_is_refused() {
        for (table, why) in [
            (
                "attempts = 0",
                "servers.bi.breaker: attempts must be above 0",
            ),
            (
                "open_after = 0",
                "servers.bi.breaker: open_after must be above 0",
            ),
            (
                "backoff_base_ms = 900\nbackoff_cap_ms = 100",
                "servers.bi.breaker: backoff_base_ms is above backoff_cap_ms",
            ),
            (
                "probe_base_secs = 90\nprobe_cap_secs = 60",
                "servers.bi.breaker: probe_base_secs is above probe_cap_secs",
            ),
        ] {
            let text = format!("{BI}\n[servers.bi.breaker]\n{table}\n");
            assert_eq!(Config::parse(&text).unwrap_err().0, why, "{table}");
        }
        let typo = format!("{BI}\n[servers.bi.breaker]\nattempt = 2\n");
        assert!(Config::parse(&typo).is_err(), "an unknown key is refused");
    }

    #[test]
    fn the_bi_entry_parses_with_the_spec_defaults() {
        let config = Config::parse(BI).unwrap();
        let bi = &config.servers["bi"];
        assert_eq!(bi.auth.kind, "custom_auth");
        assert_eq!(bi.auth.settings["app_id_env"], "GOLEM_BI_APP_ID");
        assert_eq!(bi.timeout_secs, 85);
        assert_eq!(
            bi.trust,
            Trust::Untrusted,
            "a server is untrusted unless it says otherwise"
        );
        assert_eq!(bi.hook.as_ref().unwrap().kind, HookKind::Python);
        let plan = &bi.tools["bi_plan"];
        assert_eq!(plan.initiator, Initiator::Model);
        assert!(!plan.mutating);
        assert!(plan.composable);
        assert_eq!(plan.class, Class::Operational);
        assert_eq!(plan.parameters, Parameters::Server);
        assert_eq!(bi.tools["run_report"].parameters, Parameters::Open);
        assert!(
            !bi.tools["run_report"].composable,
            "composable defaults to false"
        );
    }

    #[test]
    fn an_undeclared_tool_field_fails_closed() {
        let config = Config::parse(
            "[servers.s]\nurl = \"http://x\"\nauth = \"none\"\n[servers.s.tools.t]\ndescription = \"d\"\n",
        )
        .unwrap();
        let t = &config.servers["s"].tools["t"];
        assert!(t.mutating, "mutating defaults to true");
        assert!(!t.backgroundable);
        assert!(!t.composable);
        assert_eq!(t.trust_for(&config.servers["s"]), Trust::Untrusted);
        assert_eq!(config.servers["s"].timeout_secs, 30);
    }

    #[test]
    fn unknown_keys_are_refused_at_every_level() {
        for text in [
            "surprise = 1\n",
            "[servers.s]\nurl = \"http://x\"\nauth = \"none\"\nsurprise = 1\n",
            "[servers.s]\nurl = \"http://x\"\nauth = \"none\"\n[servers.s.tools.t]\ndescription = \"d\"\nsurprise = 1\n",
            "[servers.s]\nurl = \"http://x\"\nauth = \"none\"\nhook = { kind = \"rust\", name = \"n\", surprise = 1 }\n",
        ] {
            assert!(Config::parse(text).is_err(), "accepted: {text}");
        }
    }

    /// The kind is the root's vocabulary, not this crate's: any name parses.
    /// The shape does not bend.
    #[test]
    fn auth_is_a_name_or_a_kind_with_string_settings() {
        let short = Config::parse("[servers.s]\nurl = \"http://x\"\nauth = \"bearer\"\n").unwrap();
        assert_eq!(
            short.servers["s"].auth,
            AuthSpec {
                kind: "bearer".into(),
                settings: BTreeMap::new()
            }
        );
        assert!(
            Config::parse("[servers.s]\nurl = \"http://x\"\nauth = \"none\"\n")
                .unwrap()
                .servers["s"]
                .auth
                .is_none()
        );
        for text in [
            "[servers.s]\nurl = \"http://x\"\n",
            "[servers.s]\nurl = \"http://x\"\nauth = 3\n",
            "[servers.s]\nurl = \"http://x\"\nauth = \"\"\n",
            "[servers.s]\nurl = \"http://x\"\nauth = \"Not A Name\"\n",
            "[servers.s]\nurl = \"http://x\"\nauth = { app_id_env = \"X\" }\n",
            "[servers.s]\nurl = \"http://x\"\nauth = { kind = \"k\", n = 1 }\n",
            "[servers.s]\nurl = \"http://x\"\nauth = { kind = \"none\", x = \"y\" }\n",
        ] {
            assert!(Config::parse(text).is_err(), "accepted: {text}");
        }
    }

    #[test]
    fn values_outside_the_vocabularies_are_refused() {
        for text in [
            "[servers.s]\nurl = \"http://x\"\nauth = \"none\"\n[servers.s.tools.t]\ndescription = \"d\"\ninitiator = \"anyone\"\n",
            "[servers.s]\nurl = \"http://x\"\nauth = \"none\"\n[servers.s.tools.t]\ndescription = \"d\"\nbind = { app = \"scope.nothing\" }\n",
            "[servers.s]\nurl = \"http://x\"\nauth = \"none\"\n[servers.s.tools.t]\ndescription = \"d\"\nparameters = \"everything\"\n",
        ] {
            assert!(Config::parse(text).is_err(), "accepted: {text}");
        }
    }

    #[test]
    fn a_tool_without_a_description_is_refused() {
        let missing = "[servers.s]\nurl = \"http://x\"\nauth = \"none\"\n[servers.s.tools.t]\nmutating = false\n";
        assert!(Config::parse(missing).is_err());
        let blank = "[servers.s]\nurl = \"http://x\"\nauth = \"none\"\n[servers.s.tools.t]\ndescription = \"  \"\n";
        let err = Config::parse(blank).unwrap_err().to_string();
        assert!(err.contains("description is required"), "{err}");
    }

    #[test]
    fn trusted_needs_a_reason_whether_set_on_the_tool_or_the_server() {
        let on_tool = "[servers.s]\nurl = \"http://x\"\nauth = \"none\"\n[servers.s.tools.t]\ndescription = \"d\"\ntrust = \"trusted\"\n";
        assert!(Config::parse(on_tool)
            .unwrap_err()
            .to_string()
            .contains("trust_reason"));
        let on_server = "[servers.s]\nurl = \"http://x\"\nauth = \"none\"\ntrust = \"trusted\"\n[servers.s.tools.t]\ndescription = \"d\"\n";
        assert!(Config::parse(on_server)
            .unwrap_err()
            .to_string()
            .contains("trust_reason"));
        let reasoned = "[servers.s]\nurl = \"http://x\"\nauth = \"none\"\n[servers.s.tools.t]\ndescription = \"d\"\ntrust = \"trusted\"\ntrust_reason = \"ids only\"\n";
        assert!(Config::parse(reasoned).is_ok());
        let overridden = "[servers.s]\nurl = \"http://x\"\nauth = \"none\"\ntrust = \"trusted\"\n[servers.s.tools.t]\ndescription = \"d\"\ntrust = \"untrusted\"\n";
        assert!(
            Config::parse(overridden).is_ok(),
            "a tool that narrows its server's trust needs no reason"
        );
    }

    #[test]
    fn a_class_above_operational_is_refused() {
        let text = "[servers.s]\nurl = \"http://x\"\nauth = \"none\"\n[servers.s.tools.t]\ndescription = \"d\"\nclass = \"customer_content\"\n";
        assert!(Config::parse(text)
            .unwrap_err()
            .to_string()
            .contains("above operational"));
    }

    #[test]
    fn names_must_be_capability_names_or_be_renamed() {
        let bad = "[servers.s]\nurl = \"http://x\"\nauth = \"none\"\n[servers.s.tools.Bad-Name]\ndescription = \"d\"\n";
        assert!(Config::parse(bad)
            .unwrap_err()
            .to_string()
            .contains("set `as`"));
        let renamed = "[servers.s]\nurl = \"http://x\"\nauth = \"none\"\n[servers.s.tools.Bad-Name]\nas = \"good_name\"\ndescription = \"d\"\n";
        let config = Config::parse(renamed).unwrap();
        assert_eq!(
            config.servers["s"].tools["Bad-Name"].exposed_name("Bad-Name"),
            "good_name"
        );
    }

    #[test]
    fn one_name_exposed_by_two_servers_is_refused() {
        let text = "[servers.a]\nurl = \"http://a\"\nauth = \"none\"\n[servers.a.tools.t]\ndescription = \"d\"\n\
                    [servers.b]\nurl = \"http://b\"\nauth = \"none\"\n[servers.b.tools.u]\nas = \"t\"\ndescription = \"d\"\n";
        assert!(Config::parse(text)
            .unwrap_err()
            .to_string()
            .contains("exposed twice"));
    }

    #[test]
    fn an_inline_schema_must_be_an_object_schema() {
        let ok = "[servers.s]\nurl = \"http://x\"\nauth = \"none\"\n[servers.s.tools.t]\ndescription = \"d\"\nparameters = { type = \"object\", properties = { q = { type = \"string\" } } }\n";
        let config = Config::parse(ok).unwrap();
        assert_eq!(
            config.servers["s"].tools["t"].parameters,
            Parameters::Schema(
                json!({ "type": "object", "properties": { "q": { "type": "string" } } })
            )
        );
        let not_object = "[servers.s]\nurl = \"http://x\"\nauth = \"none\"\n[servers.s.tools.t]\ndescription = \"d\"\nparameters = { type = \"string\" }\n";
        assert!(Config::parse(not_object).is_err());
    }

    #[test]
    fn bind_sources_parse() {
        let text = "[servers.s]\nurl = \"http://x\"\nauth = \"none\"\n[servers.s.tools.t]\ndescription = \"d\"\nbind = { tenant = \"scope.tenant\", who = \"scope.subject\", s = \"scope.session\", app = \"scope.app\" }\n";
        let bind = &Config::parse(text).unwrap().servers["s"].tools["t"].bind;
        assert_eq!(bind["tenant"], BindSource::Tenant);
        assert_eq!(bind["who"], BindSource::Subject);
        assert_eq!(bind["s"], BindSource::Session);
        assert_eq!(bind["app"], BindSource::App);
    }

    #[test]
    fn a_hook_names_what_its_kind_needs() {
        let python_without_path =
            "[servers.s]\nurl = \"http://x\"\nauth = \"none\"\nhook = { kind = \"python\" }\n";
        assert!(Config::parse(python_without_path).is_err());
        let rust_without_name =
            "[servers.s]\nurl = \"http://x\"\nauth = \"none\"\nhook = { kind = \"rust\" }\n";
        assert!(Config::parse(rust_without_name).is_err());
        let rust = "[servers.s]\nurl = \"http://x\"\nauth = \"none\"\nhook = { kind = \"rust\", name = \"bi\" }\n";
        assert!(Config::parse(rust).is_ok());
    }

    #[test]
    fn an_undiscovered_server_needs_every_tools_parameters() {
        let text = "[servers.s]\nurl = \"http://x\"\nauth = \"none\"\ndiscover = false\n\
            [servers.s.tools.t]\ndescription = \"d\"\n";
        let err = Config::parse(text).unwrap_err();
        assert!(
            err.0.contains("discover = false needs `parameters`"),
            "{}",
            err.0
        );
    }

    #[test]
    fn the_url_env_overrides_and_a_trailing_slash_is_trimmed() {
        let config = Config::parse(BI).unwrap();
        let bi = &config.servers["bi"];
        assert_eq!(bi.url(&|_| None), "https://mcp.example.com/tools/mcp");
        assert_eq!(
            bi.url(&|k| (k == "GOLEM_BI_ENDPOINT").then(|| " http://127.0.0.1:9/ ".to_string())),
            "http://127.0.0.1:9"
        );
        assert_eq!(
            bi.url(&|_| Some("   ".into())),
            "https://mcp.example.com/tools/mcp",
            "blank is unset"
        );
    }

    const BILLING: &str = "[servers.billing]\nurl = \"http://x\"\nauth = \"none\"\n";

    fn tool(body: &str) -> Result<Config, ConfigError> {
        Config::parse(&format!(
            "{BILLING}[servers.billing.tools.update_invoice]\ndescription = \"d\"\n{body}"
        ))
    }

    const INVOICE_SCHEMA: &str = "parameters = { type = \"object\", properties = { invoice = { type = \"object\", properties = { Id = { type = \"string\" } } }, items = { type = \"array\" }, tenant = { type = \"string\" } } }\n";

    #[test]
    fn a_scoped_tool_loads_with_a_schema_that_has_the_field() {
        let c = tool(&format!(
            "initiator = \"either\"\napproval = \"ask_or_auto\"\nscope = {{ record = [\"/invoice/Id\"] }}\n{INVOICE_SCHEMA}"
        ))
        .unwrap();
        let t = &c.servers["billing"].tools["update_invoice"];
        assert_eq!(t.approval, Approval::AskOrAuto);
        assert!(t.scope.is_some());
    }

    #[test]
    fn scope_mistakes_fail_startup_by_name() {
        let asked = "initiator = \"either\"\napproval = \"ask\"\n";
        let cases: Vec<(String, &str)> = vec![
            ("approval = \"ask\"\n".to_string(), "initiator"),
            (
                "initiator = \"either\"\nmutating = false\napproval = \"ask\"\n".to_string(),
                "mutating or egress",
            ),
            (
                "initiator = \"either\"\nscope = { record = [\"id\"] }\nparameters = \"open\"\n"
                    .to_string(),
                "approval",
            ),
            (
                format!("{asked}scope = {{ record = [\"id\"] }}\nparameters = \"open\"\n"),
                "schema",
            ),
            (
                format!("{asked}scope = {{ record = [\"/items\"] }}\n{INVOICE_SCHEMA}"),
                "/items",
            ),
            (
                format!("{asked}scope = {{ record = [\"/nope\"] }}\n{INVOICE_SCHEMA}"),
                "/nope",
            ),
            (
                format!(
                    "{asked}scope = {{ record = [\"tenant\"] }}\nbind = {{ tenant = \"scope.tenant\" }}\n{INVOICE_SCHEMA}"
                ),
                "bind",
            ),
            (format!("{asked}scope = {{ record = [\"a~2\"] }}\n"), "pointer"),
            (
                format!("{asked}scope = {{ domain = \"url\", record = [\"id\"] }}\n"),
                "not both",
            ),
            (format!("{asked}scope = {{ kind = [\"t\"] }}\n"), "record"),
        ];
        for (body, named) in cases {
            let err = tool(&body).unwrap_err().to_string();
            assert!(err.contains("update_invoice"), "{err}");
            assert!(err.contains(named), "{body}: {err}");
        }
    }

    #[test]
    fn a_fetch_is_egress_not_a_mutation() {
        let c = Config::parse(
            "[servers.web]\nurl = \"http://x\"\nauth = \"none\"\n\
             [servers.web.tools.web_fetch]\ndescription = \"d\"\ninitiator = \"either\"\n\
             mutating = false\negress = true\napproval = \"ask_or_auto\"\nscope = { domain = \"url\" }\n",
        )
        .unwrap();
        let t = &c.servers["web"].tools["web_fetch"];
        assert!(t.egress && !t.mutating);
    }

    #[test]
    fn board_read_back_fixture_loads() {
        let toml = r#"
[servers.board]
url = "http://127.0.0.1:1/mcp"
auth = "none"
discover = false

[servers.board.tools.board_read]
description = "Read the board."
mutating = false
parameters = { type = "object", properties = {} }

[servers.board.tools.board_note]
description = "Add a note to the board."
read_back = "board_read"
parameters = { type = "object", properties = { text = { type = "string" } }, required = ["text"] }
"#;
        let c = Config::parse(toml).unwrap();
        let note = &c.servers["board"].tools["board_note"];
        assert!(note.mutating);
        assert_eq!(note.read_back.as_deref(), Some("board_read"));
    }

    #[test]
    fn read_back_resolves_exposed_name_across_servers() {
        let toml = r#"
[servers.reader]
url = "http://127.0.0.1:1/mcp"
auth = "none"
[servers.reader.tools.raw_list]
as = "board_read"
description = "Read the board."
mutating = false

[servers.writer]
url = "http://127.0.0.1:2/mcp"
auth = "none"
[servers.writer.tools.board_note]
description = "Add a note."
read_back = "board_read"
"#;
        let c = Config::parse(toml).unwrap();
        assert_eq!(
            c.servers["writer"].tools["board_note"].read_back.as_deref(),
            Some("board_read")
        );
    }

    #[test]
    fn read_back_load_errors() {
        let base = "[servers.board]\nurl = \"http://127.0.0.1:1/mcp\"\nauth = \"none\"\n";
        let cases = [
            (
                format!(
                    "{base}[servers.board.tools.note]\ndescription = \"d\"\nread_back = \"missing\"\n"
                ),
                "read_back names missing, which is not declared",
            ),
            (
                format!(
                    "{base}[servers.board.tools.other]\ndescription = \"d\"\nmutating = true\n\
                     [servers.board.tools.note]\ndescription = \"d\"\nread_back = \"other\"\n"
                ),
                "read_back names other, which is mutating",
            ),
            (
                format!(
                    "{base}[servers.board.tools.fetch]\ndescription = \"d\"\nmutating = false\negress = true\n\
                     [servers.board.tools.note]\ndescription = \"d\"\nread_back = \"fetch\"\n"
                ),
                "read_back names fetch, which is egress",
            ),
            (
                format!(
                    "{base}[servers.board.tools.read]\ndescription = \"d\"\nmutating = false\ntrust = \"trusted\"\ntrust_reason = \"ids only\"\n\
                     [servers.board.tools.note]\ndescription = \"d\"\nread_back = \"read\"\n"
                ),
                "read_back names read, which is trusted",
            ),
            (
                format!(
                    "{base}[servers.board.tools.read]\ndescription = \"d\"\nmutating = false\n\
                     [servers.board.tools.note]\ndescription = \"d\"\negress = true\nread_back = \"read\"\n"
                ),
                "read_back cannot be declared on an egress tool",
            ),
        ];
        for (toml, expected) in cases {
            let err = Config::parse(&toml).unwrap_err().to_string();
            assert!(
                err.contains("servers.board.tools.note") && err.contains(expected),
                "expected {expected:?} in {err:?}"
            );
        }
    }
}
