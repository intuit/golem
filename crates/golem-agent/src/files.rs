//! Strict TOML shapes for agent, profile, and words files.

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// The session agent's `agent.toml`.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AgentFile {
    /// Which agent this directory defines.
    pub agent: AgentSection,
    /// System prompt fragments and optional model name.
    pub soul: SoulSection,
    /// Optional prompt variants and vendored fragment pins.
    pub prompt: Option<PromptSection>,
    /// MCP config path and the tools this agent holds.
    pub hands: HandsSection,
    /// Optional on-demand skills directory and offer list.
    pub skills: Option<SkillsSection>,
    /// Model-call and tool-call budgets for the session and children.
    pub budget: BudgetSection,
    /// Optional sub-agent delegation settings.
    pub delegation: Option<DelegationSection>,
    /// Optional path to a `words.toml` file and/or built-in preset name.
    pub words: Option<WordsRef>,
}

/// The `[agent]` table.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AgentSection {
    /// Stable id for this agent, used in bundles and assignment.
    pub id: String,
}

/// The `[soul]` table on the session agent.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SoulSection {
    /// Markdown prompt files, joined in order into the system prompt.
    #[serde(default)]
    pub prompt: Vec<String>,
    /// Optional `# Role` fragment path (mutually exclusive with `prompt`).
    pub role: Option<String>,
    /// Optional `# Voice` fragment paths.
    #[serde(default)]
    pub voice: Vec<String>,
    /// Optional `# Behaviors` fragment paths.
    #[serde(default)]
    pub behaviors: Vec<String>,
    /// Optional `# Task` fragment paths.
    #[serde(default)]
    pub task: Vec<String>,
    /// Optional byte budget cap on every rendered variant's system prompt.
    pub max_bytes: Option<usize>,
    /// Registered model name, when not the binary default.
    pub model: Option<String>,
}

/// The `[prompt]` table on the session agent.
#[derive(Debug, Clone, Default, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PromptSection {
    /// Named prompt variants rendered and verified in `prompt.lock`.
    #[serde(default)]
    pub variants: Vec<PromptVariantSpec>,
    /// Vendored shared prompt files verified by SHA-256 at load time.
    #[serde(default)]
    pub vendor: Vec<VendoredFileSpec>,
}

/// One `[[prompt.variants]]` entry declaring a named tool-subset or fact-set variant.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PromptVariantSpec {
    /// Unique variant name (cannot be `"default"`).
    pub name: String,
    /// Held tools withheld in this variant (evaluated against fragment `requires` gates).
    #[serde(default)]
    pub disabled_tools: Vec<String>,
    /// Eligibility facts associated with this variant, recorded in `prompt.lock`.
    #[serde(default)]
    pub facts: BTreeMap<String, String>,
}

/// One `[[prompt.vendor]]` entry pinning a vendored prompt file by SHA-256.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VendoredFileSpec {
    /// Agent-directory-relative path of the vendored prompt file.
    pub path: String,
    /// Expected 64-character lowercase hex SHA-256 digest of the file bytes.
    pub sha256: String,
    /// Optional upstream source reference for audit trail.
    pub source: Option<String>,
}

/// The `[hands]` table on the session agent.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct HandsSection {
    /// Path to `mcp.toml`, relative to the agent directory.
    pub mcp: String,
    /// Tool names declared in that MCP config that this agent may call.
    pub tools: Vec<String>,
    /// Tools kept out of the model's tool list until a search or a skill
    /// loads them. Without it every held tool is sent on every call.
    pub search: Option<SearchSection>,
}

/// The `[skills]` table on the session agent.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SkillsSection {
    /// Directory of skill markdown files.
    pub dir: String,
    /// Skill ids offered via `load_skill`; every `*.md` when omitted.
    pub offer: Option<Vec<String>>,
}

/// The `[budget]` table on the session agent.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BudgetSection {
    /// Maximum model calls for the session agent.
    pub model_calls: u32,
    /// Maximum tool calls for the session agent.
    pub tool_calls: u32,
    /// Child allowance reserved per sub agent, when delegation is used.
    pub child_model_calls: Option<u32>,
    /// Child tool-call allowance per sub agent.
    pub child_tool_calls: Option<u32>,
}

/// The `[delegation]` table on the session agent.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DelegationSection {
    /// How many sub agents may run at once.
    pub max_delegations: u32,
    /// Profile id used when a delegate call names none.
    pub default: String,
    /// How long a sub agent's question may wait for an answer.
    pub ask_deadline_secs: Option<u64>,
    /// Optional periodic check-in settings.
    pub check_in: Option<CheckInSection>,
    /// Named profiles and their profile file paths.
    pub profiles: BTreeMap<String, String>,
}

/// The `[delegation.check_in]` table.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CheckInSection {
    /// Wake the session agent after this many sub-agent model calls.
    pub every_model_calls: u32,
    /// Also wake when a sub agent nears its budget.
    pub near_allowance: bool,
    /// Also wake once when a running sub agent has done nothing for this many seconds. 0, the default, never.
    #[serde(default)]
    pub quiet_secs: u64,
}

/// The `[words]` table on the session agent.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WordsRef {
    /// Path to `words.toml`, relative to the agent directory.
    pub file: Option<String>,
    /// Built-in versioned wording preset (e.g. `"standard-v1"`), merged beneath any `file` overrides.
    pub preset: Option<String>,
}

/// A sub-agent profile file (`*.agent.toml`).
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProfileFile {
    /// Profile identity and purpose string for the delegate tool.
    pub agent: ProfileAgentSection,
    /// Prompt fragments and persona mode for the sub agent.
    pub soul: ProfileSoulSection,
    /// Tool ceiling for this profile.
    pub hands: ProfileHandsSection,
    /// Optional skills this profile may load.
    pub skills: Option<ProfileSkillsSection>,
    /// Sub-agent model and tool budgets.
    pub budget: ProfileBudgetSection,
    /// Caught at load when present; profiles must not delegate.
    #[serde(default)]
    #[schemars(skip)]
    pub delegation: Option<toml::Value>,
}

/// The `[agent]` table on a profile file.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProfileAgentSection {
    /// Profile id, referenced from delegate calls and maps.
    pub id: String,
    /// One-line description shown in the generated profile list.
    pub purpose: String,
}

/// The `[soul]` table on a profile file.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProfileSoulSection {
    /// Markdown prompt files for the sub agent.
    pub prompt: Vec<String>,
    /// Whether the call supplies persona text or the profile fixes it.
    pub persona: Persona,
    /// Registered model name when this profile fixes one.
    pub model: Option<String>,
}

/// How a profile treats the delegate call's persona argument.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Persona {
    /// The profile ignores call persona text.
    Fixed,
    /// The call must supply persona text.
    FromCall,
}

/// The `[hands]` table on a profile file.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProfileHandsSection {
    /// Tools a delegate call may grant, up to this list.
    pub tools: Vec<String>,
    /// This profile's own deferred tools. Without it every tool a sub agent
    /// is granted is sent on every call.
    pub search: Option<SearchSection>,
}

/// `[hands.search]`: which held tools wait until something loads them.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SearchSection {
    /// Cleanup runs only when more than this many deferred tools are loaded.
    #[serde(default = "default_loaded_limit")]
    #[schemars(range(max = 4294967295u32))]
    pub loaded_limit: u32,
    /// Cleanup then drops loaded tools unused for this many runs, oldest first.
    #[serde(default = "default_idle_runs")]
    #[schemars(range(max = 4294967295u32))]
    pub idle_runs: u32,
    /// Groups of deferred tools, by name. A held tool in no group is always sent.
    #[serde(default)]
    pub groups: BTreeMap<String, SearchGroup>,
}

/// One `[hands.search.groups.<name>]` table.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SearchGroup {
    /// One line the model reads in the group catalogue.
    pub about: String,
    /// MCP servers whose held tools join this group.
    #[serde(default)]
    pub servers: Vec<String>,
    /// Held tools in this group, by name. Naming a tool takes it out of any
    /// group that only reaches it through `servers`.
    #[serde(default)]
    pub tools: Vec<String>,
    /// `false` makes the group skill-only: left out of the catalogue and of
    /// `search_tools`, loaded only by a skill that requires its tools.
    #[serde(default = "searchable")]
    pub search: bool,
}

fn default_loaded_limit() -> u32 {
    golem_core::types::ToolSearch::DEFAULT_LOADED_LIMIT
}

fn default_idle_runs() -> u32 {
    golem_core::types::ToolSearch::DEFAULT_IDLE_RUNS
}

fn searchable() -> bool {
    true
}

/// The `[skills]` table on a profile file.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProfileSkillsSection {
    /// Skill ids this profile may load on demand.
    pub offer: Vec<String>,
}

/// The `[budget]` table on a profile file.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ProfileBudgetSection {
    /// Maximum model calls for a sub agent using this profile.
    pub model_calls: u32,
    /// Maximum tool calls for a sub agent using this profile.
    pub tool_calls: u32,
}

/// Author-written harness and tool wording (`words.toml`).
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WordsFile {
    /// Wording for the delegate tool, when present.
    pub delegate: Option<DelegateWords>,
    /// Wording for `list_sub_agents`.
    pub list_sub_agents: Option<ToolWords>,
    /// Wording for `check_sub_agent`.
    pub check_sub_agent: Option<ToolWords>,
    /// Wording for `read_sub_agent`.
    pub read_sub_agent: Option<ToolWords>,
    /// Wording for `steer_sub_agent`.
    pub steer_sub_agent: Option<ToolWords>,
    /// Wording for `cancel_sub_agent`.
    pub cancel_sub_agent: Option<ToolWords>,
    /// Wording for `ask_parent`.
    pub ask_parent: Option<ToolWords>,
    /// Wording for `give_up`.
    pub give_up: Option<ToolWords>,
    /// Harness messages injected into parent or child turns.
    pub messages: Option<MessageWords>,
    /// Sub-agent framing blocks appended to child prompts.
    pub child: Option<ChildWords>,
    /// Wording for `load_skill`.
    pub load_skill: Option<LoadSkillWords>,
}

/// The `[delegate]` table in `words.toml`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DelegateWords {
    /// Tool description shown to the session model.
    pub description: String,
    /// Heading before the generated profile list.
    pub profiles_heading: String,
    /// Argument descriptions for the delegate tool.
    pub args: DelegateArgs,
}

/// The `[delegate.args]` table.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DelegateArgs {
    /// Description of the task argument.
    pub task: String,
    /// Description of the profile argument.
    pub profile: String,
    /// Description of the persona argument.
    pub persona: String,
    /// Description of the hands argument.
    pub hands: String,
    /// Description of the model argument.
    pub model: String,
    /// Description of the model_calls argument.
    pub model_calls: String,
}

/// Wording for a supervision tool with optional per-argument text.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ToolWords {
    /// Tool description shown to the model.
    pub description: String,
    /// Per-argument descriptions, keyed by argument name.
    #[serde(default)]
    pub args: BTreeMap<String, String>,
}

/// The `[messages]` table in `words.toml`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MessageWords {
    /// Text when a sub agent asked a question.
    pub asked: String,
    /// Text for periodic check-in nudges.
    pub check_in: String,
    /// Text when an ask deadline expired.
    pub no_answer: String,
    /// Text when ask limits are exhausted.
    pub too_many: String,
}

/// The `[child]` table in `words.toml`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ChildWords {
    /// Morals block prepended to sub-agent prompts.
    pub morals: String,
    /// Heading before the granted tool list.
    pub hands_heading: String,
    /// Heading before budget numbers.
    pub allowance_heading: String,
    /// Heading before closing instructions.
    pub closing_heading: String,
    /// Text after a failed model call on a sub agent.
    pub resume: String,
}

/// The `[load_skill]` table in `words.toml`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LoadSkillWords {
    /// Tool description shown to the model.
    pub description: String,
    /// Heading before the generated skill list.
    pub skills_heading: String,
    /// Argument descriptions for load_skill.
    pub args: LoadSkillArgs,
}

/// The `[load_skill.args]` table.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct LoadSkillArgs {
    /// Description of the skill id argument.
    pub skill: String,
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn every_example_file_decodes() {
        let root =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../examples/08-support-triage/agent");
        let read = |f: &str| std::fs::read_to_string(root.join(f)).unwrap();
        toml::from_str::<AgentFile>(&read("agent.toml")).unwrap();
        for p in ["researcher", "reply_writer", "general"] {
            toml::from_str::<ProfileFile>(&read(&format!("{p}.agent.toml"))).unwrap();
        }
        toml::from_str::<WordsFile>(&read("words.toml")).unwrap();
    }

    #[test]
    fn a_search_table_decodes_with_its_defaults() {
        let hands: HandsSection = toml::from_str(
            r#"
mcp = "mcp.toml"
tools = ["run_kpi"]

[search.groups.bi]
about = "Reports and KPIs"
servers = ["bi"]
"#,
        )
        .unwrap();
        let search = hands.search.unwrap();
        assert_eq!(search.loaded_limit, 10);
        assert_eq!(search.idle_runs, 20);
        let bi = &search.groups["bi"];
        assert_eq!(bi.about, "Reports and KPIs");
        assert_eq!(bi.servers, ["bi"]);
        assert!(bi.tools.is_empty());
        assert!(bi.search, "a group is searchable unless it says otherwise");
    }

    #[test]
    fn hands_without_a_search_table_defer_nothing() {
        let hands: HandsSection = toml::from_str("mcp = \"mcp.toml\"\ntools = []\n").unwrap();
        assert!(hands.search.is_none());
    }

    #[test]
    fn a_profile_may_carry_its_own_search_table() {
        let hands: ProfileHandsSection = toml::from_str(
            "tools = [\"run_kpi\"]\n[search.groups.bi]\nabout = \"KPIs\"\ntools = [\"run_kpi\"]\nsearch = false\n",
        )
        .unwrap();
        assert!(!hands.search.unwrap().groups["bi"].search);
    }

    #[test]
    fn an_unknown_search_key_is_refused() {
        for text in [
            "mcp = \"m\"\ntools = []\n[search]\nloaded = 3\n",
            "mcp = \"m\"\ntools = []\n[search.groups.bi]\nabout = \"x\"\nserver = [\"bi\"]\n",
        ] {
            let err = toml::from_str::<HandsSection>(text)
                .unwrap_err()
                .to_string();
            assert!(err.contains("unknown field"), "{text}: {err}");
        }
    }

    #[test]
    fn quiet_secs_loads_and_defaults_to_off() {
        let on: CheckInSection =
            toml::from_str("every_model_calls = 0\nnear_allowance = false\nquiet_secs = 90\n")
                .unwrap();
        assert_eq!(on.quiet_secs, 90);
        let off: CheckInSection =
            toml::from_str("every_model_calls = 4\nnear_allowance = true\n").unwrap();
        assert_eq!(off.quiet_secs, 0);
    }

    #[test]
    fn an_unknown_key_is_refused_at_every_depth() {
        let base = std::fs::read_to_string(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../examples/08-support-triage/agent/agent.toml"),
        )
        .unwrap();
        for (table, line) in [
            ("[soul]", "temperature = 1"),
            ("[budget]", "dollars = 3"),
            ("[delegation.check_in]", "often = true"),
        ] {
            let text = base.replacen(table, &format!("{table}\n{line}"), 1);
            let err = toml::from_str::<AgentFile>(&text).unwrap_err().to_string();
            assert!(err.contains("unknown field"), "{table}: {err}");
        }
    }
}
