//! Editor JSON Schemas and the key reference derived from them.

use std::collections::BTreeSet;

use golem_mcp::bridge::Config;
use schemars::{schema_for, Schema};
use serde_json::Value;

use crate::files::{AgentFile, ProfileFile, WordsFile};

/// `(file name, pretty JSON)` for each editor schema, in a fixed order.
pub fn editor_schemas() -> Vec<(&'static str, String)> {
    vec![
        (
            "agent.schema.json",
            pretty_value(&schema_to_value(&schema_for!(AgentFile))),
        ),
        (
            "profile.schema.json",
            pretty_value(&schema_to_value(&schema_for!(ProfileFile))),
        ),
        (
            "words.schema.json",
            pretty_value(&schema_to_value(&schema_for!(WordsFile))),
        ),
        (
            "mcp.schema.json",
            pretty_value(&schema_to_value(&schema_for!(Config))),
        ),
    ]
}

/// The key reference as Markdown, from the same doc comments as the schemas.
pub fn key_reference() -> String {
    let mut out = String::new();
    let entries = [
        ("agent.toml", schema_to_value(&schema_for!(AgentFile))),
        ("*.agent.toml", schema_to_value(&schema_for!(ProfileFile))),
        ("words.toml", schema_to_value(&schema_for!(WordsFile))),
        ("mcp.toml", schema_to_value(&schema_for!(Config))),
    ];
    for (heading, root) in entries {
        out.push_str(&format!("### {heading}\n\n"));
        let walker = SchemaWalker::new(&root);
        emit_root(&mut out, &walker, &root);
        out.push('\n');
    }
    out
}

fn pretty_value(value: &Value) -> String {
    format!(
        "{}\n",
        serde_json::to_string_pretty(value).unwrap_or_default()
    )
}

struct SchemaWalker<'a> {
    root: &'a Value,
}

impl<'a> SchemaWalker<'a> {
    fn new(root: &'a Value) -> Self {
        Self { root }
    }

    /// Follow `$ref` only; keep `oneOf` / `anyOf` for type labels.
    fn resolve_refs(&self, schema: &Value) -> Value {
        let mut current = schema.clone();
        for _ in 0..32 {
            if let Some(reference) = current.get("$ref").and_then(Value::as_str) {
                current = self.deref_ref(reference);
                continue;
            }
            break;
        }
        current
    }

    /// Resolve refs and unwrap `Option`-like null branches for nesting.
    fn resolve(&self, schema: &Value) -> Value {
        let mut current = self.resolve_refs(schema);
        if let Some(picked) = self.pick_composite(&current) {
            current = self.resolve_refs(&picked);
        }
        current
    }

    fn deref_ref(&self, reference: &str) -> Value {
        let Some(name) = reference.strip_prefix("#/$defs/") else {
            return Value::Null;
        };
        self.root
            .get("$defs")
            .and_then(|d| d.get(name))
            .cloned()
            .unwrap_or(Value::Null)
    }

    fn pick_composite(&self, schema: &Value) -> Option<Value> {
        let branches = schema
            .get("anyOf")
            .or_else(|| schema.get("oneOf"))
            .and_then(Value::as_array)?;
        for branch in branches {
            if branch.get("type") == Some(&Value::String("null".into())) {
                continue;
            }
            if branch.get("$ref").is_some() || branch.get("properties").is_some() {
                return Some(branch.clone());
            }
            if branch.get("type") != Some(&Value::String("null".into())) {
                return Some(branch.clone());
            }
        }
        None
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FieldKind {
    Leaf,
    NestedTable,
    Map,
}

fn schema_to_value(schema: &Schema) -> Value {
    serde_json::to_value(schema).unwrap_or(Value::Null)
}

fn bracket_path(segments: &[String]) -> String {
    if segments.is_empty() {
        return String::new();
    }
    format!("[{}]", segments.join("."))
}

fn required_keys(schema: &Value) -> BTreeSet<String> {
    schema
        .get("required")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

fn description(prop: &Value, resolved: &Value) -> String {
    let own = own_description(prop);
    if own.is_empty() {
        own_description(resolved)
    } else {
        own
    }
}

/// A doc comment wrapped over several lines, joined so each key stays one list item.
fn own_description(schema: &Value) -> String {
    schema
        .get("description")
        .and_then(Value::as_str)
        .unwrap_or("")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn field_kind(walker: &SchemaWalker<'_>, prop: &Value) -> FieldKind {
    let resolved = walker.resolve(prop);
    if is_map(&resolved) {
        FieldKind::Map
    } else if resolved.get("properties").is_some() {
        FieldKind::NestedTable
    } else {
        FieldKind::Leaf
    }
}

fn emit_root(out: &mut String, walker: &SchemaWalker<'_>, root: &Value) {
    let resolved = walker.resolve(root);
    let Some(props) = resolved.get("properties").and_then(Value::as_object) else {
        return;
    };
    let required = required_keys(&resolved);
    let mut keys: Vec<&String> = props.keys().collect();
    keys.sort();
    for key in keys {
        let prop = &props[key];
        let is_req = required.contains(key);
        let sub = walker.resolve(prop);
        let kind = field_kind(walker, prop);
        match kind {
            FieldKind::Map => {
                emit_map_field(out, walker, prop, &sub, &[], key, is_req);
            }
            FieldKind::NestedTable | FieldKind::Leaf => {
                let table = format!("[{key}]");
                let table_desc = description(prop, &sub);
                let req = if is_req { "required" } else { "optional" };
                if !table_desc.is_empty() {
                    out.push_str(&format!("- `{table}` (table, {req}): {table_desc}\n"));
                }
                if kind == FieldKind::NestedTable {
                    emit_object(out, walker, &sub, vec![key.clone()], &required_keys(&sub));
                }
            }
        }
    }
}

fn emit_object(
    out: &mut String,
    walker: &SchemaWalker<'_>,
    obj: &Value,
    table_segments: Vec<String>,
    required: &BTreeSet<String>,
) {
    let Some(props) = obj.get("properties").and_then(Value::as_object) else {
        return;
    };
    let mut leaves = Vec::new();
    let mut blocks = Vec::new();
    for key in props.keys() {
        let prop = &props[key];
        match field_kind(walker, prop) {
            FieldKind::Leaf => leaves.push(key.as_str()),
            FieldKind::NestedTable | FieldKind::Map => {
                blocks.push((key.as_str(), prop));
            }
        }
    }
    leaves.sort_unstable();
    blocks.sort_unstable_by_key(|(k, _)| *k);

    for key in leaves {
        emit_leaf(
            out,
            walker,
            &props[key],
            &table_segments,
            key,
            required.contains(key),
        );
    }
    for (key, prop) in blocks {
        let is_req = required.contains(key);
        match field_kind(walker, prop) {
            FieldKind::Map => {
                let resolved = walker.resolve(prop);
                emit_map_field(out, walker, prop, &resolved, &table_segments, key, is_req);
            }
            FieldKind::NestedTable => {
                emit_nested_table(out, walker, prop, &table_segments, key, is_req);
            }
            FieldKind::Leaf => {}
        }
    }
}

fn emit_leaf(
    out: &mut String,
    walker: &SchemaWalker<'_>,
    prop: &Value,
    table_segments: &[String],
    key: &str,
    is_required: bool,
) {
    let req = if is_required { "required" } else { "optional" };
    let desc = description(prop, &walker.resolve(prop));
    let table = bracket_path(table_segments);
    let ty = type_label(walker, prop);
    out.push_str(&format!("- `{table} {key}` ({ty}, {req}): {desc}\n"));
}

fn emit_nested_table(
    out: &mut String,
    walker: &SchemaWalker<'_>,
    prop: &Value,
    table_segments: &[String],
    key: &str,
    is_required: bool,
) {
    let resolved = walker.resolve(prop);
    let req = if is_required { "required" } else { "optional" };
    let desc = description(prop, &resolved);
    let mut nested = table_segments.to_vec();
    nested.push(key.to_string());
    let nested_table = bracket_path(&nested);
    let nested_desc = if desc.is_empty() {
        own_description(&resolved)
    } else {
        desc
    };
    if !nested_desc.is_empty() {
        out.push_str(&format!(
            "- `{nested_table}` (table, {req}): {nested_desc}\n"
        ));
    }
    emit_object(out, walker, &resolved, nested, &required_keys(&resolved));
}

fn is_map(schema: &Value) -> bool {
    schema.get("type") == Some(&Value::String("object".into()))
        && schema.get("properties").is_none()
        && schema.get("additionalProperties").is_some()
}

fn map_entry_placeholder(key: &str) -> &'static str {
    if key == "tools" {
        "<tool>"
    } else {
        "<name>"
    }
}

fn emit_map_field(
    out: &mut String,
    walker: &SchemaWalker<'_>,
    prop: &Value,
    resolved: &Value,
    table_segments: &[String],
    key: &str,
    is_required: bool,
) {
    let req = if is_required { "required" } else { "optional" };
    let desc = description(prop, resolved);
    let mut map_table_segments = table_segments.to_vec();
    map_table_segments.push(key.to_string());
    let map_table = bracket_path(&map_table_segments);
    out.push_str(&format!("- `{map_table}` (table, {req}): {desc}\n"));

    let Some(add_props) = resolved.get("additionalProperties") else {
        return;
    };
    let value = walker.resolve(add_props);
    let placeholder = map_entry_placeholder(key);

    if value.get("properties").is_some() {
        let mut entry_segments = map_table_segments;
        entry_segments.push(placeholder.to_string());
        let entry_table = bracket_path(&entry_segments);
        let entry_desc = own_description(&value);
        if !entry_desc.is_empty() {
            out.push_str(&format!(
                "- `{entry_table}` (table, optional): {entry_desc}\n"
            ));
        }
        emit_object(out, walker, &value, entry_segments, &required_keys(&value));
    } else {
        let ty = type_label(walker, add_props);
        out.push_str(&format!("- `{map_table} {placeholder}` ({ty}, required)\n"));
    }
}

fn type_label(walker: &SchemaWalker<'_>, schema: &Value) -> String {
    if let Some(one) = schema.get("oneOf").or_else(|| schema.get("anyOf")) {
        let parts: Vec<String> = one
            .as_array()
            .into_iter()
            .flatten()
            .filter(|b| b.get("type") != Some(&Value::String("null".into())))
            .map(|b| type_label(walker, b))
            .collect();
        if !parts.is_empty() {
            return parts.join(" | ");
        }
    }
    let resolved = walker.resolve_refs(schema);
    if let Some(en) = resolved.get("enum").and_then(Value::as_array) {
        let vals: Vec<String> = en
            .iter()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect();
        if !vals.is_empty() {
            return vals.join(" | ");
        }
    }
    if let Some(one) = resolved.get("oneOf").and_then(Value::as_array) {
        let vals: Vec<String> = one
            .iter()
            .filter_map(|b| b.get("const").and_then(Value::as_str).map(str::to_string))
            .collect();
        if !vals.is_empty() {
            return vals.join(" | ");
        }
    }
    if resolved.get("type") == Some(&Value::String("array".into())) {
        if let Some(items) = resolved.get("items") {
            return format!("array of {}", type_label(walker, items));
        }
        return "array".to_string();
    }
    match resolved.get("type") {
        Some(Value::String(t)) => t.clone(),
        Some(Value::Array(ts)) => ts
            .iter()
            .filter_map(Value::as_str)
            .filter(|t| *t != "null")
            .collect::<Vec<_>>()
            .join(" | "),
        _ => "any".to_string(),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::collections::BTreeMap;
    use std::path::Path;

    use serde_json::Value;

    use super::*;

    static GUIDE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    const KEY_REFERENCE_START: &str = "<!-- generated: key-reference -->";
    const KEY_REFERENCE_END: &str = "<!-- /generated -->";
    const FIXTURE_START: &str =
        "<!-- fixture: crates/golem-agent/tests/fixtures/hidden/agent.toml -->";
    const FIXTURE_END: &str = "<!-- /fixture -->";

    /// The text between `start` and the first `end` after it.
    fn between<'a>(doc: &'a str, start: &str, end: &str) -> Option<&'a str> {
        let from = doc.find(start)? + start.len();
        let to = from + doc[from..].find(end)?;
        Some(&doc[from..to])
    }

    /// `doc` with the text between `start` and the first `end` after it
    /// replaced by `body`.
    fn splice(doc: &str, start: &str, end: &str, body: &str) -> Option<String> {
        let from = doc.find(start)? + start.len();
        let to = from + doc[from..].find(end)?;
        Some(format!("{}{body}{}", &doc[..from], &doc[to..]))
    }

    fn schema_for_toml(name: &str) -> &'static str {
        if name == "agent.toml" {
            "agent.schema.json"
        } else if name == "words.toml" {
            "words.schema.json"
        } else if name == "mcp.toml" {
            "mcp.schema.json"
        } else if name.ends_with(".agent.toml") {
            "profile.schema.json"
        } else {
            panic!(
                "unexpected TOML file {name:?}; add a schema mapping or move it out of the agent directory"
            )
        }
    }

    fn walk_toml_files(dir: &Path, out: &mut Vec<(std::path::PathBuf, String)>) {
        let entries = std::fs::read_dir(dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
        for entry in entries {
            let entry = entry.unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
            let path = entry.path();
            if path.is_dir() {
                walk_toml_files(&path, out);
            } else if path.extension().is_some_and(|e| e == "toml") {
                let name = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("")
                    .to_string();
                out.push((path, name));
            }
        }
    }

    #[test]
    fn committed_schemas_match_the_loader() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../schemas/agent");
        for (name, text) in editor_schemas() {
            let path = root.join(name);
            if std::env::var_os("GOLEM_BLESS").is_some() {
                std::fs::write(&path, &text).unwrap();
                continue;
            }
            let committed = std::fs::read_to_string(&path).unwrap_or_default();
            assert_eq!(committed, text, "{name} is stale; rerun with GOLEM_BLESS=1");
        }
    }

    #[test]
    fn search_limits_reject_values_above_u32_in_both_schemas() {
        for (name, text) in editor_schemas().into_iter().take(2) {
            let schema: Value = serde_json::from_str(&text).unwrap();
            for field in ["idle_runs", "loaded_limit"] {
                let validator = jsonschema::validator_for(
                    &schema["$defs"]["SearchSection"]["properties"][field],
                )
                .unwrap();
                assert!(
                    validator.is_valid(&serde_json::json!(4294967295u64)),
                    "{name}: {field}"
                );
                assert!(
                    !validator.is_valid(&serde_json::json!(4294967296u64)),
                    "{name}: {field}"
                );
            }
        }
    }

    #[test]
    fn blessing_rewrites_only_between_the_markers() {
        let doc = "intro\n<!-- a -->\nold\n<!-- /a -->\nmiddle <!-- /a -->\nend\n";
        assert_eq!(
            splice(doc, "<!-- a -->", "<!-- /a -->", "\nnew\n").as_deref(),
            Some("intro\n<!-- a -->\nnew\n<!-- /a -->\nmiddle <!-- /a -->\nend\n")
        );
        assert_eq!(between(doc, "<!-- a -->", "<!-- /a -->"), Some("\nold\n"));
        assert_eq!(between(doc, "<!-- b -->", "<!-- /a -->"), None);
        assert_eq!(splice(doc, "<!-- a -->", "<!-- /b -->", ""), None);
    }

    /// Run in bless mode against a copy, the guide around the key reference
    /// survives.
    #[test]
    fn blessing_keeps_the_guide() {
        let _guard = GUIDE_LOCK.lock().unwrap();
        let committed = std::fs::read_to_string(
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/agent-config.md"),
        )
        .unwrap();
        let blessed = splice(
            &committed,
            KEY_REFERENCE_START,
            KEY_REFERENCE_END,
            &format!("\n{}\n", key_reference()),
        )
        .unwrap();
        assert!(blessed.contains("## What you write and what golem works out"));
        assert!(blessed.contains("## Errors from `golem agent check`"));
    }

    /// The extended example in the guide is the fixture `tests/hidden.rs`
    /// loads, so the guide cannot describe a configuration that fails.
    #[test]
    fn the_docs_quote_the_hidden_fixture() {
        let _guard = GUIDE_LOCK.lock().unwrap();
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let fixture =
            std::fs::read_to_string(root.join("tests/fixtures/hidden/agent.toml")).unwrap();
        let fixture = match fixture.split_once('\n') {
            Some((first, rest)) if first.starts_with("#:schema") => rest.to_string(),
            _ => fixture,
        };
        let quoted = format!("\n```toml\n{fixture}```\n");
        let path = root.join("../../docs/agent-config.md");
        let doc = std::fs::read_to_string(&path).unwrap();
        if std::env::var_os("GOLEM_BLESS").is_some() {
            let blessed = splice(&doc, FIXTURE_START, FIXTURE_END, &quoted)
                .expect("fixture markers in docs/agent-config.md");
            std::fs::write(&path, blessed).unwrap();
            return;
        }
        assert_eq!(
            between(&doc, FIXTURE_START, FIXTURE_END),
            Some(quoted.as_str()),
            "docs/agent-config.md quotes a stale hidden/agent.toml; rerun with GOLEM_BLESS=1"
        );
    }

    #[test]
    fn committed_key_reference_matches() {
        let _guard = GUIDE_LOCK.lock().unwrap();
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../docs/agent-config.md");
        let committed = std::fs::read_to_string(&path).unwrap_or_else(|_| doc_template());
        if std::env::var_os("GOLEM_BLESS").is_some() {
            let blessed = splice(
                &committed,
                KEY_REFERENCE_START,
                KEY_REFERENCE_END,
                &format!("\n{}\n", key_reference()),
            )
            .expect("key reference markers");
            std::fs::write(&path, &blessed).unwrap();
            return;
        }
        let inner = between(&committed, KEY_REFERENCE_START, KEY_REFERENCE_END)
            .expect("key reference markers");
        assert_eq!(
            inner.trim(),
            key_reference().trim(),
            "docs/agent-config.md key reference is stale; rerun with GOLEM_BLESS=1"
        );
    }

    fn doc_template() -> String {
        "# Agent config\n\nThis guide is being written.\n\n## Key reference\n\n\
         <!-- generated: key-reference -->\n<!-- /generated -->\n"
            .to_string()
    }

    #[test]
    fn example_and_fixture_toml_matches_schemas() {
        let schema_map: BTreeMap<String, Value> = editor_schemas()
            .into_iter()
            .map(|(name, text)| (name.to_string(), serde_json::from_str(&text).unwrap()))
            .collect();

        let dirs = [
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/good"),
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/hidden"),
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/08-support-triage/agent"),
        ];

        for dir in dirs {
            let mut files = Vec::new();
            walk_toml_files(&dir, &mut files);
            for (path, name) in files {
                let schema_name = schema_for_toml(&name);
                let toml_text = std::fs::read_to_string(&path)
                    .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
                let json: Value = toml::from_str(&toml_text)
                    .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
                let schema_val = schema_map.get(schema_name).cloned().unwrap();
                let compiled = jsonschema::validator_for(&schema_val)
                    .unwrap_or_else(|e| panic!("compile {schema_name}: {e}"));
                let errors: Vec<String> =
                    compiled.iter_errors(&json).map(|e| e.to_string()).collect();
                if !errors.is_empty() {
                    panic!(
                        "{} failed {schema_name}: {}",
                        path.display(),
                        errors.join("; ")
                    );
                }
            }
        }
    }
}
