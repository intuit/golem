//! Server-side checks and tool listing for a loaded agent.

use std::collections::{BTreeMap, BTreeSet};

use golem_mcp::bridge::{Availability, Bridge, Config};
use golem_mcp::client::ListedTool;
use serde_json::Value;

use crate::error::LoadError;
use crate::load::Agent;

/// `-` is `NoAuth::account()`: there is no one to be reachable as.
fn unreachable_message(server: &str, account: &str, why: &str) -> String {
    if account == "-" {
        format!("servers.{server}: not reachable ({why}); its tools were not checked")
    } else {
        format!("servers.{server}: not reachable as {account} ({why}); its tools were not checked")
    }
}

/// One server's tools as `golem agent tools` prints them.
pub struct ServerTools {
    /// The server name from `mcp.toml`.
    pub server: String,
    /// Listed tools, or why the server could not be listed.
    pub reachable: Result<Vec<OfferedTool>, String>,
}

/// One tool a server listed.
pub struct OfferedTool {
    /// The name the server listed.
    pub name: String,
    /// Whether the session agent holds this tool.
    pub held: bool,
    /// Whether `mcp.toml` declares this tool on the server.
    pub declared: bool,
    /// The server's `inputSchema`.
    pub parameters: Value,
    /// From MCP annotations when present.
    pub read_only_hint: Option<bool>,
    /// From MCP annotations when present.
    pub destructive_hint: Option<bool>,
}

impl Agent {
    /// The checks that need the servers: every held tool offered, every scope
    /// inside its schema. The bridge must already be refreshed.
    pub fn check_servers(&self, bridge: &Bridge) -> Vec<LoadError> {
        let mcp_file = self.mcp_path();
        let status_by_server: BTreeMap<_, _> = bridge
            .status()
            .into_iter()
            .map(|s| (s.server.clone(), s))
            .collect();
        let mut unreachable_reported = BTreeSet::new();
        let mut errs = Vec::new();

        for exposed in self.tools() {
            let Some((server, tool_key)) = find_tool_config(self.mcp(), exposed) else {
                continue;
            };
            let Some(server_cfg) = self.mcp().servers.get(&server) else {
                continue;
            };
            if !server_cfg.discover {
                continue;
            }
            let Some(status) = status_by_server.get(&server) else {
                continue;
            };
            match &status.availability {
                Availability::Unavailable(why) => {
                    if unreachable_reported.insert(server.clone()) {
                        errs.push(LoadError {
                            file: mcp_file.to_string(),
                            message: unreachable_message(&server, &status.account, why),
                        });
                    }
                }
                Availability::Available { missing, invalid } => {
                    if missing.iter().any(|t| t == &tool_key) {
                        let offered = offered_names(bridge.offered(&server));
                        errs.push(LoadError {
                            file: mcp_file.to_string(),
                            message: format!(
                                "servers.{server}.tools.{tool_key}: the {server} server does not offer it; \
                                 it offers {offered}"
                            ),
                        });
                    }
                    if let Some((_, why)) = invalid.iter().find(|(t, _)| t == &tool_key) {
                        errs.push(LoadError {
                            file: mcp_file.to_string(),
                            message: format!("servers.{server}.tools.{tool_key}: {why}"),
                        });
                    }
                }
            }
        }

        errs
    }

    /// Every server's listing for `golem agent tools`.
    pub fn server_tools(&self, bridge: &Bridge) -> Vec<ServerTools> {
        let held: BTreeSet<&str> = self.tools().iter().map(String::as_str).collect();
        let status_by_server: BTreeMap<_, _> = bridge
            .status()
            .into_iter()
            .map(|s| (s.server.clone(), s))
            .collect();

        self.mcp()
            .servers
            .keys()
            .map(|server| {
                let declared_keys: BTreeSet<&str> = self.mcp().servers[server]
                    .tools
                    .keys()
                    .map(String::as_str)
                    .collect();
                let reachable = match bridge.offered(server) {
                    Some(listed) => Ok(listed
                        .into_iter()
                        .map(|tool| offered_row(&tool, &held, &declared_keys, self.mcp(), server))
                        .collect()),
                    None => {
                        let why = status_by_server
                            .get(server)
                            .map(|s| match &s.availability {
                                Availability::Unavailable(why) => why.clone(),
                                Availability::Available { .. } => {
                                    if self.mcp().servers[server].discover {
                                        "not discovered yet".to_string()
                                    } else {
                                        "discover = false".to_string()
                                    }
                                }
                            })
                            .unwrap_or_else(|| "unknown server".to_string());
                        Err(why)
                    }
                };
                ServerTools {
                    server: server.clone(),
                    reachable,
                }
            })
            .collect()
    }
}

fn offered_row(
    tool: &ListedTool,
    held: &BTreeSet<&str>,
    declared_keys: &BTreeSet<&str>,
    config: &Config,
    server: &str,
) -> OfferedTool {
    let declared = declared_keys.contains(tool.name.as_str());
    let exposed = config.servers[server]
        .tools
        .get(&tool.name)
        .map(|t| t.exposed_name(&tool.name))
        .unwrap_or(tool.name.as_str());
    let held = held.contains(exposed);
    let read_only_hint = tool
        .annotations
        .get("readOnlyHint")
        .and_then(Value::as_bool);
    let destructive_hint = tool
        .annotations
        .get("destructiveHint")
        .and_then(Value::as_bool);
    OfferedTool {
        name: tool.name.clone(),
        held,
        declared,
        parameters: tool.input_schema.clone(),
        read_only_hint,
        destructive_hint,
    }
}

fn find_tool_config(config: &Config, exposed: &str) -> Option<(String, String)> {
    for (server, server_cfg) in &config.servers {
        for (tool_key, tool) in &server_cfg.tools {
            if tool.exposed_name(tool_key) == exposed {
                return Some((server.clone(), tool_key.clone()));
            }
        }
    }
    None
}

fn offered_names(offered: Option<Vec<ListedTool>>) -> String {
    let mut names: Vec<String> = offered
        .unwrap_or_default()
        .into_iter()
        .map(|t| t.name)
        .collect();
    names.sort();
    names.join(", ")
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use std::path::Path;
    use std::sync::Arc;

    use golem_mcp::bridge::testing::FakeServer;
    use golem_mcp::bridge::Bridge;
    use serde_json::json;

    use crate::Agent;

    fn good() -> Agent {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/good");
        Agent::load(&dir, &["default", "fast"]).unwrap()
    }

    fn bridge(agent: &Agent, fake: Arc<FakeServer>) -> Bridge {
        let b = Bridge::new(
            agent.mcp().clone(),
            fake,
            &|_| anyhow::bail!("no hooks"),
            &|spec| anyhow::bail!("unknown auth `{}`", spec.kind),
            Arc::new(|_| None),
        )
        .unwrap();
        b.refresh();
        b
    }

    fn errs(agent: &Agent, fake: Arc<FakeServer>) -> Vec<String> {
        let b = bridge(agent, fake);
        agent
            .check_servers(&b)
            .into_iter()
            .map(|e| e.to_string())
            .collect()
    }

    #[test]
    fn every_held_tool_offered_passes() {
        let agent = good();
        let fake = Arc::new(
            FakeServer::new()
                .with_tool("read_thing", json!({ "type": "object" }))
                .with_tool("write_thing", json!({ "type": "object" })),
        );
        assert!(errs(&agent, fake).is_empty());
    }

    #[test]
    fn a_held_tool_the_server_does_not_offer_names_what_it_does() {
        let agent = good();
        let fake = Arc::new(
            FakeServer::new()
                .with_tool("read_thing", json!({ "type": "object" }))
                .with_tool("close_thing", json!({ "type": "object" })),
        );
        assert_eq!(
            errs(&agent, fake),
            vec![
                "mcp.toml: servers.s.tools.write_thing: the s server does not offer it; \
                 it offers close_thing, read_thing"
                    .to_string()
            ]
        );
    }

    #[test]
    fn a_scope_outside_the_schema_is_an_error() {
        let fake = Arc::new(
            FakeServer::new()
                .with_tool("read_thing", json!({ "type": "object" }))
                .with_tool(
                    "write_thing",
                    json!({
                        "type": "object",
                        "properties": { "other": { "type": "string" } }
                    }),
                ),
        );
        let dir = tempfile::tempdir().unwrap();
        let good_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/good");
        copy_tree(&good_dir, dir.path());
        let mcp = r#"[servers.s]
url = "http://fixture"
auth = "none"

[servers.s.tools.read_thing]
description = "Read a thing."
mutating = false

[servers.s.tools.write_thing]
description = "Write a thing."
initiator = "either"
approval = "ask"
scope = { record = ["id"] }
"#;
        std::fs::write(dir.path().join("mcp.toml"), mcp).unwrap();
        let agent = Agent::load(dir.path(), &["default", "fast"]).unwrap();
        assert_eq!(
            errs(
                &agent,
                fake,
            ),
            vec!["mcp.toml: servers.s.tools.write_thing: scope field /id is not in the tool's parameters"
                .to_string()]
        );
    }

    #[test]
    fn an_unreachable_server_is_an_error() {
        let agent = good();
        let fake = Arc::new(
            FakeServer::new()
                .with_tool("read_thing", json!({ "type": "object" }))
                .with_tool("write_thing", json!({ "type": "object" })),
        );
        fake.set_down(true);
        let got = errs(&agent, fake);
        assert_eq!(got.len(), 1);
        assert!(
            got[0].starts_with("mcp.toml: servers.s: not reachable ("),
            "{}",
            got[0]
        );
        assert!(got[0].ends_with("; its tools were not checked"));
    }

    #[test]
    fn discover_false_skips_server_checks() {
        let dir = tempfile::tempdir().unwrap();
        let good_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/good");
        copy_tree(&good_dir, dir.path());
        let mcp = r#"[servers.s]
url = "http://fixture"
auth = "none"
discover = false

[servers.s.tools.read_thing]
description = "Read a thing."
mutating = false
parameters = { type = "object", properties = { q = { type = "string" } } }

[servers.s.tools.write_thing]
description = "Write a thing."
parameters = { type = "object", properties = { q = { type = "string" } } }
"#;
        std::fs::write(dir.path().join("mcp.toml"), mcp).unwrap();
        let agent = Agent::load(dir.path(), &["default", "fast"]).unwrap();
        let fake = Arc::new(FakeServer::new());
        assert!(errs(&agent, fake).is_empty());
    }

    #[test]
    fn a_tool_the_agent_does_not_hold_is_not_checked() {
        let dir = tempfile::tempdir().unwrap();
        let good_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/good");
        copy_tree(&good_dir, dir.path());
        let agent_toml = std::fs::read_to_string(dir.path().join("agent.toml")).unwrap();
        let agent_toml = agent_toml.replace(
            r#"tools = ["read_thing", "write_thing"]"#,
            r#"tools = ["read_thing"]"#,
        );
        std::fs::write(dir.path().join("agent.toml"), agent_toml).unwrap();
        let mcp = r#"[servers.s]
url = "http://fixture"
auth = "none"

[servers.s.tools.read_thing]
description = "Read a thing."
mutating = false

[servers.s.tools.write_thing]
description = "Write a thing."

[servers.s.tools.ghost_thing]
description = "Not held."
mutating = false
"#;
        std::fs::write(dir.path().join("mcp.toml"), mcp).unwrap();
        let agent = Agent::load(dir.path(), &["default", "fast"]).unwrap();
        let fake = Arc::new(FakeServer::new().with_tool("read_thing", json!({ "type": "object" })));
        assert!(errs(&agent, fake).is_empty());
    }

    fn copy_tree(from: &Path, to: &Path) {
        for entry in walk(from) {
            let rel = entry.strip_prefix(from).unwrap();
            let dest = to.join(rel);
            if entry.is_dir() {
                std::fs::create_dir_all(&dest).unwrap();
            } else {
                if let Some(parent) = dest.parent() {
                    std::fs::create_dir_all(parent).unwrap();
                }
                std::fs::copy(entry, dest).unwrap();
            }
        }
    }

    fn walk(root: &Path) -> Vec<std::path::PathBuf> {
        let mut out = Vec::new();
        let mut stack = vec![root.to_path_buf()];
        while let Some(dir) = stack.pop() {
            for entry in std::fs::read_dir(&dir).unwrap() {
                let entry = entry.unwrap();
                let path = entry.path();
                out.push(path.clone());
                if path.is_dir() {
                    stack.push(path);
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod unreachable_tests {
    use super::unreachable_message;

    #[test]
    fn no_account_has_no_as_clause() {
        assert_eq!(
            unreachable_message("kb", "-", "refused"),
            "servers.kb: not reachable (refused); its tools were not checked"
        );
    }

    #[test]
    fn an_account_is_named() {
        assert_eq!(
            unreachable_message("bi", "svc-golem", "401"),
            "servers.bi: not reachable as svc-golem (401); its tools were not checked"
        );
    }
}
