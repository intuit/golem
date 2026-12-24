//! Printed output for `golem agent check` and `golem agent tools`.

use std::fmt::Write as _;

use crate::bundle;
use crate::error::LoadError;
use crate::load::Agent;
use crate::servers::{OfferedTool, ServerTools};
use golem_core::types::{Approval, Initiator, Trust};

/// What `golem agent check` prints for a loaded agent.
///
/// `servers` is `None` with `--offline`, else what `check_servers` returned.
pub fn check_text(agent: &Agent, servers: Option<&[LoadError]>) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "agent {}", agent.id());
    let paths = bundle::paths(agent.bundle());
    let _ = writeln!(
        out,
        "bundle {}  ({})",
        agent.bundle().hash().hex(),
        count(paths.len(), "file")
    );
    out.push('\n');

    let prompt_parts = agent.session_prompt_parts();
    let prompt_bytes: usize = prompt_parts
        .iter()
        .map(|(path, _)| agent.file(path).map_or(0, <[u8]>::len))
        .sum();
    let _ = writeln!(
        out,
        "prompt  {}, {}",
        count(prompt_parts.len(), "file"),
        count(prompt_bytes, "byte")
    );
    for (path, _) in prompt_parts {
        let _ = writeln!(out, "  {path}");
    }
    out.push('\n');

    write_tools_section(agent, &mut out);
    out.push('\n');

    if agent.has_skills_dir() {
        write_skills_section(agent, &mut out);
        out.push('\n');
    }

    write_profiles_section(agent, &mut out);
    out.push('\n');

    let _ = writeln!(out, "files");
    for path in &paths {
        let _ = writeln!(out, "  {path}");
    }
    out.push('\n');

    write_servers_section(servers, &mut out);
    out.push('\n');

    write_warnings_section(agent, &mut out);
    out.push('\n');

    let failed = servers.is_some_and(|e| !e.is_empty());
    if failed {
        out.push_str("failed");
    } else {
        out.push_str("ok");
    }
    out.push('\n');
    out
}

/// What `golem agent check` prints when load failed.
pub fn errors_text(errors: &[LoadError]) -> String {
    let mut out = String::new();
    for err in errors {
        let _ = writeln!(out, "{err}");
    }
    out.push('\n');
    let _ = write!(out, "failed ({})", count(errors.len(), "error"));
    out.push('\n');
    out
}

fn count(n: usize, noun: &str) -> String {
    if n == 1 {
        format!("1 {noun}")
    } else {
        format!("{n} {noun}s")
    }
}

/// What `golem agent tools` prints.
pub fn tools_text(_agent: &Agent, servers: &[ServerTools]) -> String {
    let mut out = String::new();
    for (i, server) in servers.iter().enumerate() {
        if i > 0 {
            out.push('\n');
        }
        match &server.reachable {
            Ok(tools) => {
                let _ = writeln!(out, "server {}", server.server);
                for tool in tools {
                    write_tool_line(&mut out, tool);
                    if !tool.declared {
                        let _ =
                            writeln!(out, "    [servers.{}.tools.{}]", server.server, tool.name);
                        let _ = writeln!(
                            out,
                            r#"    description = ""   # what the model is told it does"#
                        );
                        let _ = writeln!(
                            out,
                            "    mutating = true    # set false only if it changes nothing"
                        );
                    }
                }
            }
            Err(why) => {
                let _ = writeln!(out, "server {}: unreachable ({why})", server.server);
            }
        }
    }
    out
}

fn write_tools_section(agent: &Agent, out: &mut String) {
    let _ = writeln!(out, "tools");
    let mut rows = Vec::new();
    for exposed in agent.tools() {
        let Some((server, key)) = find_tool(agent, exposed) else {
            continue;
        };
        let Some(tool) = agent
            .mcp()
            .servers
            .get(&server)
            .and_then(|s| s.tools.get(&key))
        else {
            continue;
        };
        let server_cfg = &agent.mcp().servers[&server];
        let trust = tool.trust_for(server_cfg);
        let mut row = vec![
            exposed.clone(),
            server.clone(),
            if tool.mutating { "write" } else { "read" }.to_string(),
            initiator_str(tool.initiator).to_string(),
            trust_str(trust).to_string(),
        ];
        if let Some(ap) = approval_token(tool.approval) {
            row.push(format!("approval {ap}"));
        }
        if trust == Trust::Trusted {
            if let Some(reason) = &tool.trust_reason {
                row.push(format!("({reason})"));
            }
        }
        rows.push(row);
    }
    for line in pad_rows(&rows) {
        let _ = writeln!(out, "  {line}");
    }
}

fn write_skills_section(agent: &Agent, out: &mut String) {
    let _ = writeln!(out, "skills");
    let mut rows = Vec::new();
    let session_ids = session_skill_ids(agent);
    if !session_ids.is_empty() {
        rows.push(vec!["session agent".to_string(), session_ids.join(", ")]);
    }
    for profile in agent.profiles() {
        if profile.skills.is_empty() {
            continue;
        }
        rows.push(vec![profile.name.clone(), profile.skills.join(", ")]);
    }
    for line in pad_rows(&rows) {
        let _ = writeln!(out, "  {line}");
    }
}

fn session_skill_ids(agent: &Agent) -> Vec<String> {
    if let Some(offer) = agent.session_skills() {
        return offer;
    }
    if agent.has_skills_dir() {
        return agent.all_skill_ids().iter().cloned().collect();
    }
    Vec::new()
}

fn write_profiles_section(agent: &Agent, out: &mut String) {
    let _ = writeln!(out, "profiles");
    let default = agent.default_profile();
    let session_model = agent.model().unwrap_or("default");
    let mut rows = Vec::new();
    for profile in agent.profiles() {
        let mut name = profile.name.clone();
        if default == Some(profile.name.as_str()) {
            name.push_str(" (default)");
        }
        let model = profile.model.as_deref().unwrap_or(session_model);
        let tools = if profile.tools.is_empty() {
            "no tools".to_string()
        } else {
            profile.tools.join(", ")
        };
        rows.push(vec![
            name,
            profile.persona.clone(),
            model.to_string(),
            format!("{}/{}", profile.model_calls, profile.tool_calls),
            tools,
        ]);
    }
    for line in pad_rows(&rows) {
        let _ = writeln!(out, "  {line}");
    }
}

fn write_servers_section(servers: Option<&[LoadError]>, out: &mut String) {
    match servers {
        None => {
            let _ = writeln!(out, "servers  not checked (--offline)");
        }
        Some([]) => {
            let _ = writeln!(out, "servers  all held tools offered");
        }
        Some(errs) => {
            let _ = writeln!(out, "servers  errors below");
            for err in errs {
                let _ = writeln!(out, "  {err}");
            }
        }
    }
}

fn write_warnings_section(agent: &Agent, out: &mut String) {
    let _ = writeln!(out, "warnings");
    let warnings = agent.warnings();
    if warnings.is_empty() {
        let _ = writeln!(out, "  none");
    } else {
        for w in warnings {
            let _ = writeln!(out, "  {w}");
        }
    }
}

fn write_tool_line(out: &mut String, tool: &OfferedTool) {
    let status = if tool.held {
        "held"
    } else if tool.declared {
        "declared"
    } else {
        "-"
    };
    let mut parts = vec![tool.name.clone(), status.to_string()];
    let mut hints = Vec::new();
    if tool.read_only_hint == Some(true) {
        hints.push("read-only hint");
    }
    if tool.destructive_hint == Some(true) {
        hints.push("destructive hint");
    }
    if !hints.is_empty() {
        parts.push(hints.join(", "));
    }
    let _ = writeln!(out, "  {}", parts.join("  "));
}

fn pad_rows(rows: &[Vec<String>]) -> Vec<String> {
    if rows.is_empty() {
        return Vec::new();
    }
    let cols = rows[0].len();
    let mut widths = vec![0usize; cols];
    for row in rows {
        for (i, cell) in row.iter().enumerate().take(cols) {
            widths[i] = widths[i].max(cell.len());
        }
    }
    rows.iter()
        .map(|row| {
            let mut line = String::new();
            for (i, width) in widths.iter().enumerate().take(cols) {
                let cell = row.get(i).map(String::as_str).unwrap_or("");
                if i + 1 == cols {
                    line.push_str(cell);
                } else {
                    let _ = write!(line, "{:<width$}", cell, width = width + 3);
                }
            }
            line
        })
        .collect()
}

fn find_tool(agent: &Agent, exposed: &str) -> Option<(String, String)> {
    for (server, server_cfg) in &agent.mcp().servers {
        for (key, tool) in &server_cfg.tools {
            if tool.exposed_name(key) == exposed {
                return Some((server.clone(), key.clone()));
            }
        }
    }
    None
}

fn initiator_str(i: Initiator) -> &'static str {
    match i {
        Initiator::Model => "model",
        Initiator::Principal => "principal",
        Initiator::Either => "either",
    }
}

fn trust_str(t: Trust) -> &'static str {
    match t {
        Trust::Trusted => "trusted",
        Trust::Untrusted => "untrusted",
    }
}

fn approval_token(a: Approval) -> Option<&'static str> {
    match a {
        Approval::Refuse => None,
        Approval::Ask => Some("ask"),
        Approval::AskOrAuto => Some("ask_or_auto"),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use std::fs;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    use golem_mcp::bridge::testing::FakeServer;
    use golem_mcp::bridge::Bridge;
    use serde_json::json;

    use crate::bundle;
    use crate::Agent;

    fn good() -> Agent {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/good");
        Agent::load(&dir, &["default", "fast"]).unwrap()
    }

    fn expected_good_offline(agent: &Agent) -> String {
        let hex = agent.bundle().hash().hex();
        let n = bundle::paths(agent.bundle()).len();
        format!(
            "agent fixture\nbundle {hex}  ({n} files)\n\nprompt  1 file, 35 bytes\n  prompts/main.md\n\ntools\n  read_thing    s   read    model   untrusted\n  write_thing   s   write   model   untrusted\n\nskills\n  session agent   how-to\n\nprofiles\n  helper (default)   fixed   default   4/6   read_thing\n\nfiles\n  agent.toml\n  helper.agent.toml\n  mcp.toml\n  prompts/helper.md\n  prompts/main.md\n  skills/how-to.md\n  words.toml\n\nservers  not checked (--offline)\n\nwarnings\n  `write_thing` is refused once the session reads untrusted content: declare `approval`, `read_back`, or `mutating = false` if it changes nothing\n  prompts/helper.md: mentions tool \"write_thing\", which profile helper does not hold\n\nok\n"
        )
    }

    #[test]
    fn check_text_for_the_good_fixture_offline() {
        let agent = good();
        let text = super::check_text(&agent, None);
        assert_eq!(text, expected_good_offline(&agent));
        for line in text.lines() {
            assert_eq!(line, line.trim_end(), "line has trailing spaces: {line:?}");
        }
    }

    fn copy_tree(from: &Path, to: &Path) {
        for entry in walkdir(from) {
            let rel = entry.strip_prefix(from).unwrap();
            let dest = to.join(rel);
            if entry.is_dir() {
                fs::create_dir_all(&dest).unwrap();
            } else {
                if let Some(parent) = dest.parent() {
                    fs::create_dir_all(parent).unwrap();
                }
                fs::copy(&entry, &dest).unwrap();
            }
        }
    }

    fn walkdir(root: &Path) -> Vec<PathBuf> {
        let mut out = Vec::new();
        let mut stack = vec![root.to_path_buf()];
        while let Some(dir) = stack.pop() {
            for entry in fs::read_dir(&dir).unwrap() {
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

    #[test]
    fn skills_columns_align_when_holder_names_differ_in_length() {
        let tmp = tempfile::tempdir().unwrap();
        let good = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/good");
        copy_tree(&good, tmp.path());
        fs::write(
            tmp.path().join("researcher.agent.toml"),
            r#"#:schema ../../../../schemas/agent/profile.schema.json
[agent]
id = "researcher"
purpose = "Research."

[soul]
prompt = ["prompts/main.md"]
persona = "fixed"

[hands]
tools = ["read_thing"]

[skills]
offer = ["how-to"]

[budget]
model_calls = 4
tool_calls = 6
"#,
        )
        .unwrap();
        let agent_toml = fs::read_to_string(tmp.path().join("agent.toml")).unwrap();
        let agent_toml = agent_toml.replace(
            r#"helper = "helper.agent.toml""#,
            r#"helper = "helper.agent.toml"
researcher = "researcher.agent.toml""#,
        );
        fs::write(tmp.path().join("agent.toml"), agent_toml).unwrap();
        let agent = Agent::load(tmp.path(), &["default", "fast"]).unwrap();
        let text = super::check_text(&agent, None);
        let skill_lines: Vec<_> = text
            .lines()
            .skip_while(|l| *l != "skills")
            .skip(1)
            .take_while(|l| !l.is_empty())
            .collect();
        assert_eq!(skill_lines.len(), 2);
        let Some(col) = skill_lines[0].find("how-to") else {
            panic!("session skills line missing how-to");
        };
        assert_eq!(skill_lines[1].find("how-to"), Some(col));
    }

    #[test]
    fn tools_text_lists_held_declared_offered_and_unreachable() {
        let tmp = tempfile::tempdir().unwrap();
        let good = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/good");
        copy_tree(&good, tmp.path());
        let agent_toml = fs::read_to_string(tmp.path().join("agent.toml")).unwrap();
        fs::write(
            tmp.path().join("agent.toml"),
            agent_toml.replace(
                r#"tools = ["read_thing", "write_thing"]"#,
                r#"tools = ["read_thing"]"#,
            ),
        )
        .unwrap();
        let mcp = r#"[servers.up]
url = "http://fixture"
auth = "none"

[servers.up.tools.read_thing]
description = "Read a thing."
mutating = false

[servers.up.tools.write_thing]
description = "Write a thing."

[servers.skip]
url = "http://other"
auth = "none"
discover = false
"#;
        fs::write(tmp.path().join("mcp.toml"), mcp).unwrap();
        let agent = Agent::load(tmp.path(), &["default", "fast"]).unwrap();
        let fake = Arc::new(
            FakeServer::new()
                .with_annotated_tool(
                    "read_thing",
                    json!({ "type": "object" }),
                    json!({ "readOnlyHint": true }),
                )
                .with_tool("write_thing", json!({ "type": "object" }))
                .with_tool("extra", json!({ "type": "object" })),
        );
        let bridge = Bridge::new(
            agent.mcp().clone(),
            fake,
            &|_| anyhow::bail!("no hooks"),
            &|spec| anyhow::bail!("unknown auth `{}`", spec.kind),
            Arc::new(|_| None),
        )
        .unwrap();
        bridge.refresh();
        let text = super::tools_text(&agent, &agent.server_tools(&bridge));
        assert_eq!(
            text,
            "server skip: unreachable (discover = false)\n\nserver up\n  extra  -\n    [servers.up.tools.extra]\n    description = \"\"   # what the model is told it does\n    mutating = true    # set false only if it changes nothing\n  read_thing  held  read-only hint\n  write_thing  declared\n"
        );
    }

    #[test]
    fn errors_text_counts_failures() {
        let errs = vec![
            crate::LoadError {
                file: "a.toml".to_string(),
                message: "one".to_string(),
            },
            crate::LoadError {
                file: "b.toml".to_string(),
                message: "two".to_string(),
            },
        ];
        assert!(super::errors_text(&errs).ends_with("failed (2 errors)\n"));
    }
}
