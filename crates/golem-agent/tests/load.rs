#![allow(clippy::unwrap_used, missing_docs)]

use std::fs;
use std::path::{Path, PathBuf};

use golem_agent::bundle;
use golem_agent::Agent;

fn copy_dir(from: &Path, to: &Path) {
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

fn with(edit: impl FnOnce(&Path)) -> Vec<String> {
    let tmp = tempfile::tempdir().unwrap();
    let good = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/good");
    copy_dir(&good, tmp.path());
    edit(tmp.path());
    match Agent::load(tmp.path(), &["default", "fast"]) {
        Ok(_) => Vec::new(),
        Err(errs) => errs.into_iter().map(|e| e.to_string()).collect(),
    }
}

fn replace(dir: &Path, file: &str, from: &str, to: &str) {
    let p = dir.join(file);
    let text = fs::read_to_string(&p).unwrap();
    assert!(text.contains(from), "{file} has no {from:?}");
    fs::write(p, text.replacen(from, to, 1)).unwrap();
}

fn contains(errs: &[String], msg: &str) {
    assert!(
        errs.iter()
            .any(|e| e == msg || (msg.ends_with('`') && e.starts_with(msg.trim_end_matches('`')))),
        "expected {msg:?} in {errs:#?}"
    );
}

fn contains_start(errs: &[String], prefix: &str) {
    assert!(
        errs.iter().any(|e| e.starts_with(prefix)),
        "expected prefix {prefix:?} in {errs:#?}"
    );
}

fn contains_substr(errs: &[String], needle: &str) {
    assert!(
        errs.iter().any(|e| e.contains(needle)),
        "expected {needle:?} in {errs:#?}"
    );
}

#[test]
fn the_good_fixture_loads() {
    assert!(with(|_| {}).is_empty());
}

#[test]
fn from_call_profile_cannot_hold_egress_tool() {
    let errs = with(|d| {
        replace(
            d,
            "helper.agent.toml",
            r#"persona = "fixed""#,
            r#"persona = "from_call""#,
        );
        replace(
            d,
            "mcp.toml",
            "mutating = false",
            "mutating = false\negress = true",
        );
    });
    contains_substr(&errs, r#"persona = "from_call" cannot hold egress tool"#);
}

#[test]
fn unknown_key() {
    let errs = with(|d| {
        replace(d, "agent.toml", "[soul]", "[soul]\ntemperature = 1");
    });
    contains_start(&errs, "agent.toml: unknown field `temperature`");
}

#[test]
fn missing_prompt() {
    let errs = with(|d| replace(d, "agent.toml", "prompts/main.md", "prompts/gone.md"));
    contains(
        &errs,
        r#"agent.toml: [soul] prompt "prompts/gone.md" not found"#,
    );
}

#[test]
fn empty_prompt() {
    let errs = with(|d| fs::write(d.join("prompts/main.md"), "  \n").unwrap());
    contains(
        &errs,
        r#"agent.toml: [soul] prompt "prompts/main.md" is empty"#,
    );
}

#[test]
fn profile_empty_prompt_list() {
    let errs = with(|d| {
        replace(
            d,
            "helper.agent.toml",
            r#"prompt = ["prompts/helper.md"]"#,
            "prompt = []",
        );
    });
    contains(&errs, "helper.agent.toml: [soul] prompt is empty");
}

#[test]
fn hook_path_with_parent_is_refused() {
    let errs = with(|d| {
        replace(
            d,
            "mcp.toml",
            "auth = \"none\"",
            "auth = \"none\"\nhook = { kind = \"python\", path = \"../hooks/x.py\" }",
        );
    });
    contains_substr(&errs, r#"servers.s.hook path "../hooks/x.py""#);
    contains_substr(&errs, "stay beside it");
}

#[test]
fn undeclared_tool() {
    let errs = with(|d| {
        replace(
            d,
            "agent.toml",
            r#""read_thing", "write_thing""#,
            r#""read_things", "write_thing""#,
        );
    });
    contains(
        &errs,
        r#"agent.toml: [hands] tool "read_things" is not declared in mcp.toml; did you mean read_thing?"#,
    );
}

#[test]
fn missing_mcp() {
    let errs = with(|d| fs::remove_file(d.join("mcp.toml")).unwrap());
    contains(&errs, r#"agent.toml: [hands] mcp "mcp.toml" not found"#);
}

#[test]
fn bad_mcp() {
    let errs = with(|d| {
        let p = d.join("mcp.toml");
        let mut text = fs::read_to_string(&p).unwrap();
        text.push_str("\nbogus = 1\n");
        fs::write(p, text).unwrap();
    });
    contains_start(&errs, "mcp.toml: ");
    contains_substr(&errs, "bogus");
}

#[test]
fn missing_hook() {
    let errs = with(|d| {
        replace(
            d,
            "mcp.toml",
            "auth = \"none\"",
            "auth = \"none\"\nhook = { kind = \"python\", path = \"hooks/gone.py\" }",
        );
    });
    contains(
        &errs,
        r#"mcp.toml: servers.s.hook path "hooks/gone.py" not found"#,
    );
}

#[test]
fn skills_outside() {
    let errs = with(|d| replace(d, "agent.toml", r#"dir = "skills""#, r#"dir = "../skills""#));
    contains(
        &errs,
        r#"agent.toml: [skills] dir "../skills" is outside the agent directory"#,
    );
}

#[test]
fn unknown_skill() {
    let errs = with(|d| {
        replace(
            d,
            "agent.toml",
            r#"dir = "skills""#,
            r#"dir = "skills"
offer = ["how-too"]"#,
        );
    });
    contains(
        &errs,
        r#"agent.toml: [skills] offer "how-too" is not in skills/; did you mean how-to?"#,
    );
}

#[test]
fn skill_without_description() {
    let errs = with(|d| fs::write(d.join("skills/how-to.md"), "no frontmatter\n").unwrap());
    contains(
        &errs,
        "skills/how-to.md: no description; the model chooses skills by it",
    );
}

#[test]
fn blank_skill() {
    let errs = with(|d| {
        fs::write(d.join("skills/how-to.md"), "---\ndescription: x\n---\n").unwrap();
    });
    contains(&errs, "skills/how-to.md: blank body");
}

#[test]
fn skill_needs_a_tool() {
    let errs = with(|d| {
        replace(
            d,
            "helper.agent.toml",
            "tools = [\"read_thing\"]",
            "tools = []",
        );
        let p = d.join("helper.agent.toml");
        let mut text = fs::read_to_string(&p).unwrap();
        text.push_str("\n[skills]\noffer = [\"how-to\"]\n");
        fs::write(p, text).unwrap();
    });
    contains(
        &errs,
        r#"helper.agent.toml: [skills] offer "how-to" requires "read_thing", which this profile does not hold"#,
    );
}

#[test]
fn missing_profile_file() {
    let errs = with(|d| fs::remove_file(d.join("helper.agent.toml")).unwrap());
    contains(
        &errs,
        r#"agent.toml: [delegation.profiles] helper = "helper.agent.toml" not found"#,
    );
}

#[test]
fn profile_tool_not_held() {
    let errs = with(|d| {
        replace(
            d,
            "agent.toml",
            r#"tools = ["read_thing", "write_thing"]"#,
            r#"tools = ["write_thing"]"#,
        );
    });
    contains(
        &errs,
        r#"helper.agent.toml: [hands] tool "read_thing" is not in agent.toml [hands]"#,
    );
}

#[test]
fn from_call_writes() {
    let errs = with(|d| {
        replace(
            d,
            "helper.agent.toml",
            "persona = \"fixed\"",
            "persona = \"from_call\"",
        );
        replace(
            d,
            "helper.agent.toml",
            "tools = [\"read_thing\"]",
            "tools = [\"write_thing\"]",
        );
    });
    contains(
        &errs,
        r#"helper.agent.toml: persona = "from_call" cannot hold mutating tool "write_thing""#,
    );
}

#[test]
fn profile_delegates() {
    let errs = with(|d| {
        let p = d.join("helper.agent.toml");
        let mut text = fs::read_to_string(&p).unwrap();
        text.push_str("\n[delegation]\nmax_delegations = 1\n");
        fs::write(p, text).unwrap();
    });
    contains(&errs, "helper.agent.toml: a profile may not delegate");
}

#[test]
fn bad_default() {
    let errs = with(|d| {
        replace(
            d,
            "agent.toml",
            "default = \"helper\"",
            "default = \"helpr\"",
        )
    });
    contains(
        &errs,
        r#"agent.toml: [delegation] default "helpr" is not a profile; did you mean helper?"#,
    );
}

#[test]
fn profile_over_allowance() {
    let errs = with(|d| replace(d, "helper.agent.toml", "model_calls = 4", "model_calls = 6"));
    contains(
        &errs,
        "helper.agent.toml: [budget] model_calls 6 exceeds agent.toml child_model_calls 5",
    );
}

#[test]
fn profile_below_minimum() {
    let errs = with(|d| replace(d, "helper.agent.toml", "model_calls = 4", "model_calls = 2"));
    contains(
        &errs,
        "helper.agent.toml: [budget] model_calls 2 is below the minimum of 3",
    );
}

#[test]
fn unknown_model() {
    let errs = with(|d| {
        replace(d, "agent.toml", "[soul]", "[soul]\nmodel = \"opus-9\"");
    });
    contains(
        &errs,
        r#"agent.toml: [soul] model "opus-9" is not a model this binary offers: default, fast"#,
    );
}

#[test]
fn words_missing() {
    let errs = with(|d| {
        let p = d.join("agent.toml");
        let text = fs::read_to_string(&p).unwrap();
        let text = text.replace("\n[words]\nfile = \"words.toml\"\n", "");
        fs::write(p, text).unwrap();
    });
    contains(&errs, "agent.toml: [delegation] needs [words] file");
}

#[test]
fn blank_word() {
    let errs = with(|d| {
        replace(
            d,
            "words.toml",
            "profile = \"Which profile.\"",
            "profile = \"\"",
        );
    });
    contains(&errs, "words.toml: [delegate.args] profile is empty");
}

#[test]
fn no_purpose() {
    let errs = with(|d| {
        replace(
            d,
            "helper.agent.toml",
            "purpose = \"Reads things for the session agent.\"",
            "purpose = \"\"",
        );
    });
    contains(
        &errs,
        "helper.agent.toml: [agent] purpose is empty; the session agent chooses by it",
    );
}

#[test]
fn profile_id_differs_from_map_key() {
    let errs = with(|d| {
        replace(d, "helper.agent.toml", "id = \"helper\"", "id = \"helpr\"");
    });
    contains(
        &errs,
        r#"helper.agent.toml: [agent] id "helpr" differs from its name in [delegation.profiles], "helper""#,
    );
}

#[test]
fn zero_delegations() {
    let errs = with(|d| {
        replace(
            d,
            "agent.toml",
            "max_delegations = 2",
            "max_delegations = 0",
        )
    });
    contains(
        &errs,
        "agent.toml: max_delegations is 0; omit [delegation] instead",
    );
}

#[test]
fn child_allowance_missing() {
    let errs = with(|d| {
        replace(
            d,
            "agent.toml",
            "child_model_calls = 5\nchild_tool_calls = 8",
            "child_tool_calls = 8",
        );
    });
    contains(
        &errs,
        "agent.toml: [delegation] needs [budget] child_model_calls and child_tool_calls",
    );
}

#[test]
fn several_faults_are_all_reported() {
    let errs = with(|d| {
        replace(d, "agent.toml", "prompts/main.md", "prompts/gone.md");
        replace(d, "helper.agent.toml", "model_calls = 4", "model_calls = 6");
    });
    assert_eq!(errs.len(), 2, "{errs:#?}");
}

#[test]
fn unoffered_skill_md_is_not_bundled() {
    let tmp = tempfile::tempdir().unwrap();
    let good = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/good");
    copy_dir(&good, tmp.path());
    fs::write(
        tmp.path().join("skills/unlisted.md"),
        "---\nname: Unlisted\ndescription: Not offered\n---\n\nBody.\n",
    )
    .unwrap();
    let agent = fs::read_to_string(tmp.path().join("agent.toml")).unwrap();
    fs::write(
        tmp.path().join("agent.toml"),
        agent.replace(
            "[skills]\ndir = \"skills\"",
            "[skills]\ndir = \"skills\"\noffer = [\"how-to\"]",
        ),
    )
    .unwrap();
    let a = Agent::load(tmp.path(), &["default"]).unwrap();
    let mut names: Vec<String> = bundle::paths(a.bundle());
    names.sort_unstable();
    assert!(!names.iter().any(|p| p == "skills/unlisted.md"));
    assert!(a
        .warnings()
        .iter()
        .any(|w| w == "skills/unlisted.md: not in the bundle; it has no effect"));
}

#[test]
fn the_bundle_holds_exactly_the_files_read() {
    let tmp = tempfile::tempdir().unwrap();
    let good = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/good");
    copy_dir(&good, tmp.path());
    fs::write(tmp.path().join("notes.txt"), "unrelated").unwrap();
    let a = Agent::load(tmp.path(), &["default"]).unwrap();
    let mut names: Vec<String> = bundle::paths(a.bundle());
    names.sort_unstable();
    assert_eq!(
        names,
        vec![
            "agent.toml".to_string(),
            "helper.agent.toml".to_string(),
            "mcp.toml".to_string(),
            "prompts/helper.md".to_string(),
            "prompts/main.md".to_string(),
            "skills/how-to.md".to_string(),
            "words.toml".to_string(),
        ]
    );
    assert!(a
        .warnings()
        .iter()
        .any(|w| w == "notes.txt: not in the bundle; it has no effect"));
}

#[test]
fn missing_skills_dir() {
    let errs = with(|d| fs::remove_dir_all(d.join("skills")).unwrap());
    contains(&errs, r#"agent.toml: [skills] dir "skills" does not exist"#);
}

#[test]
fn profile_tool_calls_over_child_allowance() {
    let errs = with(|d| replace(d, "helper.agent.toml", "tool_calls = 6", "tool_calls = 20"));
    contains(
        &errs,
        "helper.agent.toml: [budget] tool_calls 20 exceeds agent.toml child_tool_calls 8",
    );
}

#[test]
fn steer_sub_agent_unknown_arg() {
    let errs = with(|d| {
        let p = d.join("words.toml");
        let text = fs::read_to_string(&p).unwrap();
        fs::write(
            p,
            text.replace(
                "text = \"What to say.\"",
                "text = \"What to say.\"\ntxt = \"typo\"",
            ),
        )
        .unwrap();
    });
    contains(
        &errs,
        r#"words.toml: [steer_sub_agent.args] has no argument "txt"; did you mean text?"#,
    );
}

#[test]
fn session_budget_below_minimum() {
    let errs = with(|d| replace(d, "agent.toml", "model_calls = 10", "model_calls = 2"));
    contains(
        &errs,
        "agent.toml: [budget] model_calls 2 is below the minimum of 3",
    );
}

#[test]
fn adding_an_unnamed_file_leaves_the_hash_alone() {
    let tmp = tempfile::tempdir().unwrap();
    let good = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/good");
    copy_dir(&good, tmp.path());
    let first = Agent::load(tmp.path(), &["default"]).unwrap();
    fs::write(tmp.path().join("notes.txt"), "unrelated").unwrap();
    let second = Agent::load(tmp.path(), &["default"]).unwrap();
    assert_eq!(first.bundle().hash(), second.bundle().hash());
}

fn load_agent(edit: impl FnOnce(&Path)) -> Agent {
    let tmp = tempfile::tempdir().unwrap();
    let good = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/good");
    copy_dir(&good, tmp.path());
    edit(tmp.path());
    Agent::load(tmp.path(), &["default", "fast"]).unwrap()
}

#[test]
fn without_a_search_table_nothing_is_deferred() {
    let agent = load_agent(|_| {});
    assert!(agent.tool_search().is_none());
    assert!(agent.profiles().iter().all(|p| p.tool_search.is_none()));
}

#[test]
fn the_session_agent_defers_a_group() {
    let agent = load_agent(|d| {
        replace(
            d,
            "agent.toml",
            "[skills]",
            "[hands.search.groups.writes]\nabout = \"Change things\"\ntools = [\"write_thing\"]\n\n[skills]",
        );
    });
    let policy = agent.tool_search().unwrap();
    let writes: Vec<&str> = policy.groups["writes"]
        .tools
        .keys()
        .map(|t| t.as_str())
        .collect();
    assert_eq!(writes, ["write_thing"]);
    assert_eq!(
        policy.groups["writes"].tools.values().next().unwrap(),
        "Write a thing."
    );
}

#[test]
fn a_search_error_names_its_file_and_key() {
    let errs = with(|d| {
        replace(
            d,
            "agent.toml",
            "[skills]",
            "[hands.search.groups.writes]\nabout = \"Change things\"\ntools = [\"write_thng\"]\n\n[skills]",
        );
    });
    contains(
        &errs,
        r#"agent.toml: [hands.search.groups.writes] tool "write_thng" is not in [hands] tools; did you mean write_thing?"#,
    );
}

#[test]
fn a_profile_resolves_its_own_table_against_its_own_tools() {
    let agent = load_agent(|d| {
        let profile = d.join("helper.agent.toml");
        let text = fs::read_to_string(&profile).unwrap();
        assert!(
            text.contains("[hands]"),
            "helper.agent.toml has a [hands] table"
        );
        fs::write(
            &profile,
            format!(
                "{text}\n[hands.search.groups.reads]\nabout = \"Read things\"\ntools = [\"read_thing\"]\n"
            ),
        )
        .unwrap();
    });
    assert!(
        agent.tool_search().is_none(),
        "the profile's table is its own"
    );
    let helper = agent
        .profiles()
        .iter()
        .find(|p| p.name == "helper")
        .unwrap();
    let reads: Vec<&str> = helper.tool_search.as_ref().unwrap().groups["reads"]
        .tools
        .keys()
        .map(|t| t.as_str())
        .collect();
    assert_eq!(reads, ["read_thing"]);
}

#[test]
fn a_profile_search_error_names_the_profile_file() {
    let errs = with(|d| {
        let profile = d.join("helper.agent.toml");
        let text = fs::read_to_string(&profile).unwrap();
        fs::write(
            &profile,
            format!(
                "{text}\n[hands.search.groups.reads]\nabout = \"Read things\"\nservers = [\"t\"]\n",
            ),
        )
        .unwrap();
    });
    contains(
        &errs,
        r#"helper.agent.toml: [hands.search.groups.reads] server "t" is not declared in mcp.toml; did you mean s?"#,
    );
}
