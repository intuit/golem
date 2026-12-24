//! Non-fatal drift warnings after a successful load.

use std::collections::BTreeSet;

use crate::load::Agent;

/// Warnings `check` prints; they never stop a load.
pub(crate) fn warnings(
    agent: &Agent,
    all_files: &[String],
    scan_warnings: &[String],
) -> Vec<String> {
    let mut out = Vec::new();
    out.extend_from_slice(scan_warnings);
    let declared = agent.declared_tool_names();

    for (path, text) in agent.session_prompt_parts() {
        check_tools(&mut out, path, None, text, agent.tools(), &declared);
        check_skill_and_profile_names(&mut out, path, text, agent, None);
    }

    for (name, path, text, tools) in agent.profile_prompt_parts() {
        check_tools(&mut out, path, Some(name.as_str()), text, tools, &declared);
        check_skill_and_profile_names(&mut out, path, text, agent, Some(name.as_str()));
    }

    for (id, skill) in agent.skills() {
        let rel = agent.skill_rel_path(id);
        let holders = skill_holder_tools(agent, id);
        for tools in holders {
            check_tools(&mut out, &rel, None, &skill.body, &tools, &declared);
        }
        if agent.session_skills().is_none() && agent.has_skills_dir() {
            let session: BTreeSet<&str> = agent.tools().iter().map(String::as_str).collect();
            if let Some(missing) = skill
                .requires
                .iter()
                .find(|r| !session.contains(r.as_str()))
            {
                out.push(format!(
                    "{rel}: hidden from the session agent, which does not hold \"{missing}\""
                ));
            }
        }
    }

    if let Some(words) = agent.words() {
        warn_words(&mut out, words, agent);
    }

    warn_untrusted_control_writes(&mut out, agent);

    let bundled: BTreeSet<String> = crate::bundle::paths(agent.bundle()).into_iter().collect();
    for path in all_files {
        if path == "README.md" || path == crate::prompt_lock::LOCK_FILE_NAME {
            continue;
        }
        if !bundled.contains(path) {
            out.push(format!("{path}: not in the bundle; it has no effect"));
        }
    }

    out.sort();
    out.dedup();
    out
}

fn skill_offered_to(agent: &Agent, skill_id: &str, profile_context: Option<&str>) -> bool {
    if let Some(profile_name) = profile_context {
        return agent
            .profiles()
            .iter()
            .any(|p| p.name == profile_name && p.skills.iter().any(|id| id == skill_id));
    }
    if agent.has_skills_dir() {
        if agent.session_skills().is_none() {
            if agent.all_skill_ids().contains(skill_id) {
                return true;
            }
        } else if agent
            .session_skills()
            .as_ref()
            .is_some_and(|offer| offer.iter().any(|id| id == skill_id))
        {
            return true;
        }
    }
    agent
        .profiles()
        .iter()
        .any(|p| p.skills.iter().any(|id| id == skill_id))
}

fn check_skill_and_profile_names(
    out: &mut Vec<String>,
    file: &str,
    text: &str,
    agent: &Agent,
    profile_context: Option<&str>,
) {
    for token in tokens(text) {
        if agent.all_skill_ids().contains(&token)
            && !skill_offered_to(agent, &token, profile_context)
        {
            out.push(format!(
                r#"{file}: mentions skill "{token}", which no holder is offered"#
            ));
        }
        if agent.profile_file_stems().contains(&token) && !agent.listed_profiles().contains(&token)
        {
            out.push(format!(
                r#"{file}: mentions profile "{token}", which [delegation] does not list"#
            ));
        }
    }
}

fn skill_holder_tools(agent: &Agent, skill_id: &str) -> Vec<Vec<String>> {
    let mut out = Vec::new();
    if let Some(offer) = agent.session_skills() {
        if offer.iter().any(|id| id == skill_id) {
            out.push(agent.tools().to_vec());
        }
    }
    for profile in agent.profiles() {
        if profile.skills.iter().any(|id| id == skill_id) {
            out.push(profile.tools.clone());
        }
    }
    out
}

fn check_tools(
    out: &mut Vec<String>,
    file: &str,
    profile: Option<&str>,
    text: &str,
    held: &[String],
    declared: &BTreeSet<String>,
) {
    let held_set: BTreeSet<&str> = held.iter().map(String::as_str).collect();
    for token in tokens(text) {
        if !declared.contains(&token) {
            continue;
        }
        if held_set.contains(token.as_str()) {
            continue;
        }
        let msg = if let Some(p) = profile {
            format!(r#"{file}: mentions tool "{token}", which profile {p} does not hold"#)
        } else {
            format!(r#"{file}: mentions tool "{token}", which this holder does not hold"#)
        };
        out.push(msg);
    }
}

fn warn_untrusted_control_writes(out: &mut Vec<String>, agent: &Agent) {
    let held: BTreeSet<&str> = agent.tools().iter().map(String::as_str).collect();
    let mut registry = golem_core::capabilities::Registry::new();
    for server in agent.mcp().servers.values() {
        for (tool_name, tool) in &server.tools {
            let exposed = tool.exposed_name(tool_name);
            if !held.contains(exposed) {
                continue;
            }
            if let Ok(id) = golem_core::types::CapabilityId::new(exposed) {
                let _ = registry.register(golem_mcp::bridge::spec::declaration(id, tool, server));
            }
        }
    }
    for decl in registry.iter() {
        if !decl.initiator.allows_model() {
            continue;
        }
        if decl.approval != golem_core::types::Approval::Refuse || decl.scope.is_some() {
            continue;
        }
        if registry.meets_untrusted_control(decl) {
            let tool = decl.id.as_str();
            out.push(format!(
                "`{tool}` is refused once the session reads untrusted content: \
                 declare `approval`, `read_back`, or `mutating = false` if it changes nothing"
            ));
        }
    }
}

fn warn_words(out: &mut Vec<String>, words: &crate::files::WordsFile, agent: &Agent) {
    let mut strings = Vec::new();
    push_words_strings(words, &mut strings);
    for text in strings {
        check_skill_and_profile_names(out, "words.toml", &text, agent, None);
    }
}

fn push_words_strings(words: &crate::files::WordsFile, out: &mut Vec<String>) {
    if let Some(d) = &words.delegate {
        out.push(d.description.clone());
        out.push(d.profiles_heading.clone());
        out.extend([
            d.args.task.clone(),
            d.args.profile.clone(),
            d.args.persona.clone(),
            d.args.hands.clone(),
            d.args.model.clone(),
            d.args.model_calls.clone(),
        ]);
    }
    for tw in [
        words.list_sub_agents.as_ref(),
        words.check_sub_agent.as_ref(),
        words.read_sub_agent.as_ref(),
        words.steer_sub_agent.as_ref(),
        words.cancel_sub_agent.as_ref(),
        words.ask_parent.as_ref(),
        words.give_up.as_ref(),
    ]
    .into_iter()
    .flatten()
    {
        out.push(tw.description.clone());
        out.extend(tw.args.values().cloned());
    }
    if let Some(m) = &words.messages {
        out.extend([
            m.asked.clone(),
            m.check_in.clone(),
            m.no_answer.clone(),
            m.too_many.clone(),
        ]);
    }
    if let Some(c) = &words.child {
        out.extend([
            c.morals.clone(),
            c.hands_heading.clone(),
            c.allowance_heading.clone(),
            c.closing_heading.clone(),
            c.resume.clone(),
        ]);
    }
    if let Some(l) = &words.load_skill {
        out.push(l.description.clone());
        out.push(l.skills_heading.clone());
        out.push(l.args.skill.clone());
    }
}

fn tokens(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            current.push(ch);
        } else if !current.is_empty() {
            out.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        out.push(current);
    }
    out
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use std::fs;
    use std::path::Path;

    use crate::Agent;

    fn copy_dir(from: &Path, to: &Path) {
        for entry in fs::read_dir(from).unwrap() {
            let entry = entry.unwrap();
            let path = entry.path();
            let dest = to.join(entry.file_name());
            if path.is_dir() {
                fs::create_dir_all(&dest).unwrap();
                copy_dir(&path, &dest);
            } else {
                if let Some(parent) = dest.parent() {
                    fs::create_dir_all(parent).unwrap();
                }
                fs::copy(&path, &dest).unwrap();
            }
        }
    }

    fn load_good() -> Agent {
        let tmp = tempfile::tempdir().unwrap();
        let good = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/good");
        copy_dir(&good, tmp.path());
        Agent::load(tmp.path(), &["default", "fast"]).unwrap()
    }

    #[test]
    fn a_profile_prompt_mentions_a_tool_it_does_not_hold() {
        let agent = load_good();
        assert!(agent.warnings().iter().any(|w| {
            w == r#"prompts/helper.md: mentions tool "write_thing", which profile helper does not hold"#
        }));
    }

    #[test]
    fn a_near_profile_name_in_prose_is_not_a_warning() {
        let agent = load_good();
        assert!(
            !agent.warnings().iter().any(|w| w.contains("helpr")),
            "{:?}",
            agent.warnings()
        );
    }

    #[test]
    fn a_skill_hidden_from_the_session_agent_is_warned() {
        let tmp = tempfile::tempdir().unwrap();
        let good = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/good");
        copy_dir(&good, tmp.path());
        let p = tmp.path().join("agent.toml");
        let text = fs::read_to_string(&p).unwrap();
        let text = text.replace(
            r#"tools = ["read_thing", "write_thing"]"#,
            r#"tools = ["write_thing"]"#,
        );
        fs::write(p, text).unwrap();
        let hp = tmp.path().join("helper.agent.toml");
        let helper = fs::read_to_string(&hp)
            .unwrap()
            .replace(r#"tools = ["read_thing"]"#, r#"tools = ["write_thing"]"#);
        fs::write(hp, helper).unwrap();
        let agent = Agent::load(tmp.path(), &["default"]).unwrap();
        assert!(agent.warnings().iter().any(|w| {
            w == r#"skills/how-to.md: hidden from the session agent, which does not hold "read_thing""#
        }));
    }

    #[test]
    fn an_unbundled_file_is_warned_and_readme_is_not() {
        let tmp = tempfile::tempdir().unwrap();
        let good = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/good");
        copy_dir(&good, tmp.path());
        fs::write(tmp.path().join("notes.txt"), "x").unwrap();
        fs::write(tmp.path().join("README.md"), "readme").unwrap();
        let agent = Agent::load(tmp.path(), &["default"]).unwrap();
        assert!(agent
            .warnings()
            .iter()
            .any(|w| { w == "notes.txt: not in the bundle; it has no effect" }));
        assert!(
            !agent.warnings().iter().any(|w| w.contains("README.md")),
            "{:?}",
            agent.warnings()
        );
    }

    #[test]
    fn words_mention_a_skill_no_holder_offers() {
        let tmp = tempfile::tempdir().unwrap();
        let good = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/good");
        copy_dir(&good, tmp.path());
        fs::write(
            tmp.path().join("skills/extra-tip.md"),
            "---\ndescription: Extra.\n---\n\nBody.\n",
        )
        .unwrap();
        let ap = tmp.path().join("agent.toml");
        let agent_toml = fs::read_to_string(&ap).unwrap();
        fs::write(
            ap,
            agent_toml.replace(
                r#"dir = "skills""#,
                r#"dir = "skills"
offer = ["how-to"]"#,
            ),
        )
        .unwrap();
        let wp = tmp.path().join("words.toml");
        let words = fs::read_to_string(&wp).unwrap();
        fs::write(
            wp,
            words.replace(
                "description = \"Delegate a sub-task.\"",
                "description = \"Delegate a sub-task. See extra-tip.\"",
            ),
        )
        .unwrap();
        let agent = Agent::load(tmp.path(), &["default"]).unwrap();
        assert!(agent.warnings().iter().any(|w| {
            w == r#"words.toml: mentions skill "extra-tip", which no holder is offered"#
        }));
    }

    #[test]
    fn words_mention_a_profile_file_not_listed_in_delegation() {
        let tmp = tempfile::tempdir().unwrap();
        let good = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/good");
        copy_dir(&good, tmp.path());
        fs::write(
            tmp.path().join("researcher.agent.toml"),
            "[agent]\nid = \"researcher\"\npurpose = \"x\"\n[soul]\nprompt = []\npersona = \"fixed\"\n[hands]\ntools = []\n[budget]\nmodel_calls = 3\ntool_calls = 1\n",
        )
        .unwrap();
        let wp = tmp.path().join("words.toml");
        let words = fs::read_to_string(&wp).unwrap();
        fs::write(
            wp,
            words.replace(
                "description = \"Delegate a sub-task.\"",
                "description = \"Use researcher when needed.\"",
            ),
        )
        .unwrap();
        let agent = Agent::load(tmp.path(), &["default"]).unwrap();
        assert!(agent.warnings().iter().any(|w| {
            w == r#"words.toml: mentions profile "researcher", which [delegation] does not list"#
        }));
    }

    #[test]
    fn write_with_no_way_through_untrusted_control_is_warned() {
        let agent = load_good();
        assert!(
            agent.warnings().iter().any(|w| {
                w == "`write_thing` is refused once the session reads untrusted content: \
                      declare `approval`, `read_back`, or `mutating = false` if it changes nothing"
            }),
            "{:?}",
            agent.warnings()
        );
        assert!(
            !agent
                .warnings()
                .iter()
                .any(|w| w.contains("`read_thing` is refused")),
            "non-mutating read must not warn: {:?}",
            agent.warnings()
        );
    }

    #[test]
    fn read_back_approval_and_principal_clear_the_untrusted_control_warning() {
        for extra in [
            "read_back = \"read_thing\"\n",
            "initiator = \"either\"\napproval = \"ask\"\n",
            "initiator = \"principal\"\n",
        ] {
            let tmp = tempfile::tempdir().unwrap();
            let good = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/good");
            copy_dir(&good, tmp.path());
            let mp = tmp.path().join("mcp.toml");
            let mut mcp = fs::read_to_string(&mp).unwrap();
            mcp.push_str(extra);
            fs::write(mp, mcp).unwrap();
            let agent = Agent::load(tmp.path(), &["default"]).unwrap();
            assert!(
                !agent
                    .warnings()
                    .iter()
                    .any(|w| w.contains("`write_thing` is refused")),
                "extra={extra:?} should clear warning, got {:?}",
                agent.warnings()
            );
        }
    }
}
