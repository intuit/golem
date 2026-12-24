# Agent config

Use [golem-agent](../crates/golem-agent/) to load prompts, tool declarations,
skills and delegation profiles from disk. The [support triage directory](../examples/08-support-triage/agent/)
uses mock URLs and can be validated offline.

## What you write and what golem works out

You write what only you know: prompts, skills, profile files, supervision
words, and for each held tool the facts golem cannot learn from its server
(description, mutates, initiator, approval, trust). Golem works out argument
schemas from the servers, editor schemas from the decoded types, the bundle
hash, the generated profile list in `delegate`'s description, and the skill
list in `load_skill`'s description. It checks that names, scopes, skills, and
budgets line up across files.

## Walkthrough

Start with the support triage example and run the offline checker.

```sh
cargo run --locked -p golem -- agent check examples/08-support-triage/agent
```

1. Set the agent ID, prompts, held tools and budgets in `agent.toml`.
2. Describe each server and tool in `mcp.toml`. Declare whether each tool
   changes external state. A profile with a caller-supplied persona can
   hold only read-only tools.
3. Write the Markdown files named by the configuration. Add `words.toml`
   when enabling skills or delegation.
4. Check the directory again after each edit. The checker verifies local
   files and any existing prompt lock. Add `--online` to discover servers
   using the [configured credentials](cli.md#mcp-tools).

## Skills

Optional `[skills]` on `agent.toml` sets `dir` (inside the agent directory,
never outside it) and optionally `offer` to choose which skill ids the session
agent may load. A profile's `[skills]` table has only `offer`, naming ids from
that same folder. Each `*.md` file is one skill: YAML front matter with
`description` (and optional `requires` tool names), then a body the model reads
after `load_skill`.

- **`offer` on the session agent.** When omitted, every `*.md` in `dir` is
  offered via `load_skill`. When set, only those ids are offered to the
  session agent.
- **Profile offers.** A profile's `[skills] offer` lists ids that profile may
  load. Those files are bundled even when the session agent does not offer
  them (e.g. `kb-search-method` for `researcher` only).
- **Bundle rule.** The content hash includes every skill file the session or
  any profile offers, or every `*.md` when the session omits `offer`. Other
  files under `skills/` stay on disk but warn as having no effect.
- **`requires`.** If a skill names tools the holder does not have, `check`
  errors; if the holder simply did not offer the skill, it is hidden at
  runtime.

Example 10: the session offers `refund-policy` and `escalation`; `researcher`
offers `kb-search-method`, which needs `search_kb`.

## Profiles

Named sub agents live in `*.agent.toml` files listed under
`[delegation.profiles]`. Each profile sets:

- **`[soul] persona`.** `fixed` uses the profile's prompt as written;
  `from_call` lets the session agent supply persona text in the `delegate`
  call. A `from_call` profile may hold only non-mutating tools.
- **`[hands] tools`.** The ceiling of tool names a `delegate` call may grant;
  every name must also appear in the session agent's `[hands] tools`.
- **`[budget]`.** Sub-agent allowances, capped by `child_model_calls` and
  `child_tool_calls` on the session agent.
- **Optional `[skills]`.** Further narrows which bundled skills this profile
  may load.

The loader appends the generated profile list to `delegate`'s description.
Example 10: `researcher` (fixed, model `fast`), `reply_writer` (fixed, no
tools), and `general` (`from_call`, read-only ceiling).

## Tool search

By default every tool in `[hands] tools` is sent to the model on every
call. An agent that holds many tools, or a few large MCP servers it rarely
needs, can keep some of them out of that list until the model asks for
them. Nothing changes unless you add `[hands.search]`.

| Setting | Default |
|---|---|
| `[hands.search]` | Absent: nothing deferred, no catalogue, no `search_tools`, every held tool sent on every call |
| A held tool in no group | Core: always sent, never dropped |
| `loaded_limit` | 10 |
| `idle_runs` | 20 |
| A group's `search` | `true`: listed in the catalogue and found by `search_tools` |
| `load_skill`, `delegate` | Always sent |
| `search_tools` | Sent while at least one group has `search = true` |

### Deferring a few servers

Most agents should start here, or not use tool search at all: defer one or
two large or rarely used servers and keep everything else core.

```toml
[hands]
mcp = "mcp.toml"
tools = ["get_ticket", "search_kb", "post_reply", "bi_plan", "run_report", "run_kpi"]

[hands.search]              # omit the table and nothing is deferred
loaded_limit = 10           # cleanup only runs above this many loaded tools
idle_runs = 20              # then drops anything unused for this many runs

[hands.search.groups.bi]
about = "Reports, KPIs and plans from the BI warehouse"
servers = ["bi"]            # every held tool from the bi server
# tools = ["run_kpi"]       # or name tools; either or both
# search = false            # skill-only: not in the catalogue or search_tools
```

- **A group only defers tools you already hold.** Each name still has to be
  in `[hands] tools`, and `servers` adds only the held tools from that
  server. A newly held tool from a listed server joins the group without
  another edit.
- **Each tool is in one group.** Naming a tool in `tools` takes it out of a
  group that only reaches it through `servers`, which is how a server can
  be searchable except for one tool a skill owns. Two groups naming the
  same tool, or listing the same server, is an error.
- **What the model sees.** A one-line catalogue of the searchable groups
  (their `about`), and a `search_tools` tool taking `query`, `group`, or
  both. It returns at most 5 tools, or up to 20 when given only a `group`,
  and loads every tool it returns. Matching is by keywords over each tool's
  name, group and description.
- **When a loaded tool is usable.** From the model's next call in the same
  run. It stays loaded for the rest of the session unless cleanup drops it.
- **Calling a tool that is not loaded.** The call is refused with a message
  saying how to load it (`search_tools` with its group or a query, or the
  skills that load it) and counts against `tool_calls` like any refused call.

### Skills that load tools

`load_skill` loads the skill's `requires` tools that are in a group. There
is no new front matter key. `requires` still checks the tools the agent
holds, not the ones currently sent, so a skill whose tools are all deferred
is still offered: loading it is how they get loaded.

A group with `search = false` is skill-only. It is left out of the
catalogue, `search_tools` never returns its tools, and only a skill that
requires them loads them. Every tool in a skill-only group must be in the
`requires` of a skill the agent offers, or the load fails. A `run_code`
program cannot reach a skill-only tool before its skill is loaded either.

### Hidden tools

To keep rarely used tools out of the initial model request, group them
by server and choose how each group becomes visible.

1. Put every MCP server in a group, so the only core tools are the ones you
   leave out on purpose.
2. Mark the groups a skill owns `search = false`.
3. Make sure each skill-only tool is in some offered skill's `requires`.

This is the agent `crates/golem-agent/tests/hidden.rs` loads:

<!-- fixture: crates/golem-agent/tests/fixtures/hidden/agent.toml -->
```toml
[agent]
id = "hidden"

[soul]
prompt = ["prompts/main.md"]

[hands]
mcp = "mcp.toml"
tools = ["get_ticket", "post_reply", "find_transaction", "list_bank_connections",
         "post_pending_txns", "describe_data", "batch_query_data"]

[hands.search]

[hands.search.groups.portal]      # searchable: found by search_tools
about = "Find transactions and bank connections in the portal"
servers = ["portal"]

[hands.search.groups.ledger]      # skill-only: bookkeeping.md loads it
about = "Post pending transactions to the ledger"
tools = ["post_pending_txns"]     # portal serves it too; naming it here takes it out of "portal"
search = false

[hands.search.groups.analysis]    # skill-only: data-analysis.md loads it
about = "SQL over data references"
servers = ["analysis"]
search = false

[skills]
dir = "skills"                    # data-analysis.md requires describe_data, batch_query_data
                                  # bookkeeping.md requires post_pending_txns

[budget]
model_calls = 20
tool_calls = 40

[words]
file = "words.toml"
```
<!-- /fixture -->

`get_ticket` and `post_reply` are in no group, so they are core.

### Cleanup

Cleanup runs when a run opens and more than `loaded_limit` deferred tools
are loaded. It drops tools unused for `idle_runs` runs, oldest first, until
the count is back at the limit. A tool used recently is never dropped, so
when nothing has been idle that long the count stays above the limit. A
dropped tool comes back the same way it was loaded, through `search_tools`
or the skill that requires it.

### Profiles

A profile may have its own `[hands.search]`, checked against the profile's
`[hands] tools` and its offered skills. Without one, every tool a sub agent
is granted is sent on every call. A sub agent never inherits the tools its
parent has loaded.

## Editor setup

Each agent TOML file starts with `#:schema` pointing at
[`schemas/agent/`](../schemas/agent/). With a TOML language server that reads
JSON Schema (for example Even Better TOML with taplo), unknown keys and bad
enum values are underlined as you type. Editor schemas check one file; `golem
agent check` checks relationships across files.

Regenerate committed schemas with `GOLEM_BLESS=1 cargo test -p golem-agent`
when types change.

## Errors from `golem agent check`

Each row is one message shape; the file name in the message tells you where to
edit.

| Message pattern | What to do |
|---|---|
| `unknown field \`…\`, expected …` (serde, often on `[soul]`) | Remove the key or fix the spelling; the editor schema shows allowed keys. |
| `[soul] prompt "…" not found` / empty prompt | Add the file or fix the path relative to the agent directory. |
| `[hands] tool "…" is not declared in mcp.toml` | Declare the tool under `[servers.….tools.…]` or fix the name. |
| `[hands.search.groups.…] tool "…" is not in [hands] tools` | Hold the tool in `[hands] tools` first, or fix the name. |
| `[hands.search.groups.…] server "…" is not declared in mcp.toml` | Use a `[servers.…]` name from `mcp.toml`. |
| `[hands.search.groups.…] server "…" has no tool in [hands] tools` | Hold at least one of its tools, or drop the server from the group. |
| `[hands.search.groups.…] tool "…" is already named by group "…"` / `server "…" is already listed by group "…"` | Keep each tool and each server in one group. |
| `[hands.search.groups.…] needs an about line` / `has no tools` | Give the group an `about` and at least one of `tools` or `servers`. |
| `[hands.search.groups.…] tool "…" is not a valid capability name` | Rename it in `mcp.toml` with `as`, using lowercase letters, digits and `_`. |
| `[hands.search.groups.…] tool "…" is skill-only but no offered skill requires it` | Add it to an offered skill's `requires`, or make the group searchable. |
| `servers.….tools.…: the … server does not offer it` | Rename to a tool the server lists, or fix the server. |
| `scope field … is not in the tool's parameters` | Align `scope` with the server's parameter schema. |
| `servers.…: not reachable [as …]` | Check the URL, authentication and network. Omit `--online` for local validation. |
| `[hands] mcp "…" not found` | Add `mcp.toml` or fix the path in `agent.toml`. |
| `hook path "…" not found` | Add the hook file or fix the path in `mcp.toml`. |
| `[skills] dir "…" is outside the agent directory` | Keep skills inside the agent directory. |
| `[skills] offer "…" is not in skills/` | Add `skills/….md` or fix the id. |
| `skills/….md: no description` / `blank body` | Fix skill front matter or body. |
| `[skills] offer "…" requires "…", which this profile does not hold` | Grant the tool on the profile or drop the skill offer. |
| `[delegation.profiles] … not found` | Add the profile file or fix the path. |
| `[hands] tool "…" is not in agent.toml [hands]` | Add the tool to the session agent or remove it from the profile ceiling. |
| `persona = "from_call" cannot hold mutating tool "…"` | Drop the write tool from the profile or use a fixed persona. |
| `a profile may not delegate` | Remove `[delegation]` from profile files. |
| `[delegation] default "…" is not a profile` | Fix `default` to a key in `[delegation.profiles]`. |
| `[agent] id "…" differs from its name in [delegation.profiles], "…"` | Make `[agent] id` match the key in `agent.toml` `[delegation.profiles]`. |
| `[budget] model_calls … exceeds agent.toml child_model_calls` | Lower the profile budget or raise `child_model_calls`. |
| `[budget] model_calls … is below the minimum` | Raise the profile budget to at least the minimum (3 today). |
| `[soul] model "…" is not a model this binary offers` | Register the name or select a supported model. |
| `[delegation] needs [words] file` / `[skills] needs [words] file` | Add `[words] file = "words.toml"`. |
| `[delegate.args] … is empty` / `[agent] purpose is empty` | Fill required words and purpose strings. |
| `[soul] prompt is empty` | List at least one prompt file, in `agent.toml` or in the profile file named. |
| `max_delegations is 0` | Omit `[delegation]` entirely. |

## What stays in Rust

The host chooses the model, credentials, persistence, tracing and transport.
The offline checker recognizes the model names `default` and `fast`. To use
other names, pass them to `Agent::load` in your application. Server-specific
errors apply to `--online` and applications that call `Agent::check_servers`.

## Key reference

<!-- generated: key-reference -->
### agent.toml

- `[agent]` (table, required): Which agent this directory defines.
- `[agent] id` (string, required): Stable id for this agent, used in bundles and assignment.
- `[budget]` (table, required): Model-call and tool-call budgets for the session and children.
- `[budget] child_model_calls` (integer, optional): Child allowance reserved per sub agent, when delegation is used.
- `[budget] child_tool_calls` (integer, optional): Child tool-call allowance per sub agent.
- `[budget] model_calls` (integer, required): Maximum model calls for the session agent.
- `[budget] tool_calls` (integer, required): Maximum tool calls for the session agent.
- `[delegation]` (table, optional): Optional sub-agent delegation settings.
- `[delegation] ask_deadline_secs` (integer, optional): How long a sub agent's question may wait for an answer.
- `[delegation] default` (string, required): Profile id used when a delegate call names none.
- `[delegation] max_delegations` (integer, required): How many sub agents may run at once.
- `[delegation.check_in]` (table, optional): Optional periodic check-in settings.
- `[delegation.check_in] every_model_calls` (integer, required): Wake the session agent after this many sub-agent model calls.
- `[delegation.check_in] near_allowance` (boolean, required): Also wake when a sub agent nears its budget.
- `[delegation.check_in] quiet_secs` (integer, optional): Also wake once when a running sub agent has done nothing for this many seconds. 0, the default, never.
- `[delegation.profiles]` (table, required): Named profiles and their profile file paths.
- `[delegation.profiles] <name>` (string, required)
- `[hands]` (table, required): MCP config path and the tools this agent holds.
- `[hands] mcp` (string, required): Path to `mcp.toml`, relative to the agent directory.
- `[hands] tools` (array of string, required): Tool names declared in that MCP config that this agent may call.
- `[hands.search]` (table, optional): Tools kept out of the model's tool list until a search or a skill loads them. Without it every held tool is sent on every call.
- `[hands.search] idle_runs` (integer, optional): Cleanup then drops loaded tools unused for this many runs, oldest first.
- `[hands.search] loaded_limit` (integer, optional): Cleanup runs only when more than this many deferred tools are loaded.
- `[hands.search.groups]` (table, optional): Groups of deferred tools, by name. A held tool in no group is always sent.
- `[hands.search.groups.<name>]` (table, optional): One `[hands.search.groups.<name>]` table.
- `[hands.search.groups.<name>] about` (string, required): One line the model reads in the group catalogue.
- `[hands.search.groups.<name>] search` (boolean, optional): `false` makes the group skill-only: left out of the catalogue and of `search_tools`, loaded only by a skill that requires its tools.
- `[hands.search.groups.<name>] servers` (array of string, optional): MCP servers whose held tools join this group.
- `[hands.search.groups.<name>] tools` (array of string, optional): Held tools in this group, by name. Naming a tool takes it out of any group that only reaches it through `servers`.
- `[prompt]` (table, optional): Optional prompt variants and vendored fragment pins.
- `[prompt] variants` (array of object, optional): Named prompt variants rendered and verified in `prompt.lock`.
- `[prompt] vendor` (array of object, optional): Vendored shared prompt files verified by SHA-256 at load time.
- `[skills]` (table, optional): Optional on-demand skills directory and offer list.
- `[skills] dir` (string, required): Directory of skill markdown files.
- `[skills] offer` (array, optional): Skill ids offered via `load_skill`; every `*.md` when omitted.
- `[soul]` (table, required): System prompt fragments and optional model name.
- `[soul] behaviors` (array of string, optional): Optional `# Behaviors` fragment paths.
- `[soul] max_bytes` (integer, optional): Optional byte budget cap on every rendered variant's system prompt.
- `[soul] model` (string, optional): Registered model name, when not the binary default.
- `[soul] prompt` (array of string, optional): Markdown prompt files, joined in order into the system prompt.
- `[soul] role` (string, optional): Optional `# Role` fragment path (mutually exclusive with `prompt`).
- `[soul] task` (array of string, optional): Optional `# Task` fragment paths.
- `[soul] voice` (array of string, optional): Optional `# Voice` fragment paths.
- `[words]` (table, optional): Optional path to a `words.toml` file and/or built-in preset name.
- `[words] file` (string, optional): Path to `words.toml`, relative to the agent directory.
- `[words] preset` (string, optional): Built-in versioned wording preset (e.g. `"standard-v1"`), merged beneath any `file` overrides.

### *.agent.toml

- `[agent]` (table, required): Profile identity and purpose string for the delegate tool.
- `[agent] id` (string, required): Profile id, referenced from delegate calls and maps.
- `[agent] purpose` (string, required): One-line description shown in the generated profile list.
- `[budget]` (table, required): Sub-agent model and tool budgets.
- `[budget] model_calls` (integer, required): Maximum model calls for a sub agent using this profile.
- `[budget] tool_calls` (integer, required): Maximum tool calls for a sub agent using this profile.
- `[hands]` (table, required): Tool ceiling for this profile.
- `[hands] tools` (array of string, required): Tools a delegate call may grant, up to this list.
- `[hands.search]` (table, optional): This profile's own deferred tools. Without it every tool a sub agent is granted is sent on every call.
- `[hands.search] idle_runs` (integer, optional): Cleanup then drops loaded tools unused for this many runs, oldest first.
- `[hands.search] loaded_limit` (integer, optional): Cleanup runs only when more than this many deferred tools are loaded.
- `[hands.search.groups]` (table, optional): Groups of deferred tools, by name. A held tool in no group is always sent.
- `[hands.search.groups.<name>]` (table, optional): One `[hands.search.groups.<name>]` table.
- `[hands.search.groups.<name>] about` (string, required): One line the model reads in the group catalogue.
- `[hands.search.groups.<name>] search` (boolean, optional): `false` makes the group skill-only: left out of the catalogue and of `search_tools`, loaded only by a skill that requires its tools.
- `[hands.search.groups.<name>] servers` (array of string, optional): MCP servers whose held tools join this group.
- `[hands.search.groups.<name>] tools` (array of string, optional): Held tools in this group, by name. Naming a tool takes it out of any group that only reaches it through `servers`.
- `[skills]` (table, optional): Optional skills this profile may load.
- `[skills] offer` (array of string, required): Skill ids this profile may load on demand.
- `[soul]` (table, required): Prompt fragments and persona mode for the sub agent.
- `[soul] model` (string, optional): Registered model name when this profile fixes one.
- `[soul] persona` (fixed | from_call, required): Whether the call supplies persona text or the profile fixes it.
- `[soul] prompt` (array of string, required): Markdown prompt files for the sub agent.

### words.toml

- `[ask_parent]` (table, optional): Wording for `ask_parent`.
- `[ask_parent] description` (string, required): Tool description shown to the model.
- `[ask_parent.args]` (table, optional): Per-argument descriptions, keyed by argument name.
- `[ask_parent.args] <name>` (string, required)
- `[cancel_sub_agent]` (table, optional): Wording for `cancel_sub_agent`.
- `[cancel_sub_agent] description` (string, required): Tool description shown to the model.
- `[cancel_sub_agent.args]` (table, optional): Per-argument descriptions, keyed by argument name.
- `[cancel_sub_agent.args] <name>` (string, required)
- `[check_sub_agent]` (table, optional): Wording for `check_sub_agent`.
- `[check_sub_agent] description` (string, required): Tool description shown to the model.
- `[check_sub_agent.args]` (table, optional): Per-argument descriptions, keyed by argument name.
- `[check_sub_agent.args] <name>` (string, required)
- `[child]` (table, optional): Sub-agent framing blocks appended to child prompts.
- `[child] allowance_heading` (string, required): Heading before budget numbers.
- `[child] closing_heading` (string, required): Heading before closing instructions.
- `[child] hands_heading` (string, required): Heading before the granted tool list.
- `[child] morals` (string, required): Morals block prepended to sub-agent prompts.
- `[child] resume` (string, required): Text after a failed model call on a sub agent.
- `[delegate]` (table, optional): Wording for the delegate tool, when present.
- `[delegate] description` (string, required): Tool description shown to the session model.
- `[delegate] profiles_heading` (string, required): Heading before the generated profile list.
- `[delegate.args]` (table, required): Argument descriptions for the delegate tool.
- `[delegate.args] hands` (string, required): Description of the hands argument.
- `[delegate.args] model` (string, required): Description of the model argument.
- `[delegate.args] model_calls` (string, required): Description of the model_calls argument.
- `[delegate.args] persona` (string, required): Description of the persona argument.
- `[delegate.args] profile` (string, required): Description of the profile argument.
- `[delegate.args] task` (string, required): Description of the task argument.
- `[give_up]` (table, optional): Wording for `give_up`.
- `[give_up] description` (string, required): Tool description shown to the model.
- `[give_up.args]` (table, optional): Per-argument descriptions, keyed by argument name.
- `[give_up.args] <name>` (string, required)
- `[list_sub_agents]` (table, optional): Wording for `list_sub_agents`.
- `[list_sub_agents] description` (string, required): Tool description shown to the model.
- `[list_sub_agents.args]` (table, optional): Per-argument descriptions, keyed by argument name.
- `[list_sub_agents.args] <name>` (string, required)
- `[load_skill]` (table, optional): Wording for `load_skill`.
- `[load_skill] description` (string, required): Tool description shown to the model.
- `[load_skill] skills_heading` (string, required): Heading before the generated skill list.
- `[load_skill.args]` (table, required): Argument descriptions for load_skill.
- `[load_skill.args] skill` (string, required): Description of the skill id argument.
- `[messages]` (table, optional): Harness messages injected into parent or child turns.
- `[messages] asked` (string, required): Text when a sub agent asked a question.
- `[messages] check_in` (string, required): Text for periodic check-in nudges.
- `[messages] no_answer` (string, required): Text when an ask deadline expired.
- `[messages] too_many` (string, required): Text when ask limits are exhausted.
- `[read_sub_agent]` (table, optional): Wording for `read_sub_agent`.
- `[read_sub_agent] description` (string, required): Tool description shown to the model.
- `[read_sub_agent.args]` (table, optional): Per-argument descriptions, keyed by argument name.
- `[read_sub_agent.args] <name>` (string, required)
- `[steer_sub_agent]` (table, optional): Wording for `steer_sub_agent`.
- `[steer_sub_agent] description` (string, required): Tool description shown to the model.
- `[steer_sub_agent.args]` (table, optional): Per-argument descriptions, keyed by argument name.
- `[steer_sub_agent.args] <name>` (string, required)

### mcp.toml

- `[servers]` (table, optional): Servers by the name the file gives them.
- `[servers.<name>]` (table, optional): One MCP server.
- `[servers.<name>] auth` (string | object, required): How calls authenticate. Required, so "no credential" is said, not assumed.
- `[servers.<name>] discover` (boolean, optional): Whether the bridge asks the server for its tools. `false` registers the configured tools without asking, for a server whose every exchange needs a session's credential, which discovery runs without. Every tool then declares its own `parameters`.
- `[servers.<name>] timeout_secs` (integer, optional): Per request.
- `[servers.<name>] trust` (trusted | untrusted, optional): Default trust for this server's tools.
- `[servers.<name>] url` (string, required): Streamable HTTP endpoint, path included.
- `[servers.<name>] url_env` (string, optional): Environment variable that overrides `url` when set and not blank.
- `[servers.<name>.breaker]` (table, optional): This server's circuit breaker, where it differs from the process's.
- `[servers.<name>.breaker] attempts` (integer, optional): Sends within one call, counting the first. Only a send that never left is sent again.
- `[servers.<name>.breaker] backoff_base_ms` (integer, optional): The first wait between sends; it doubles per send.
- `[servers.<name>.breaker] backoff_cap_ms` (integer, optional): The longest wait between sends.
- `[servers.<name>.breaker] open_after` (integer, optional): Consecutive failures that mark the server down.
- `[servers.<name>.breaker] probe_base_secs` (integer, optional): The first wait before probing a down server; it doubles per failed probe.
- `[servers.<name>.breaker] probe_cap_secs` (integer, optional): The longest wait between probes.
- `[servers.<name>.hook]` (table, optional): Per-server argument and result logic.
- `[servers.<name>.hook] kind` (python | rust, required): Which implementation.
- `[servers.<name>.hook] name` (string, optional): For `rust`: the name the root registered it under.
- `[servers.<name>.hook] path` (string, optional): For `python`: the source file, relative to the config file.
- `[servers.<name>.tools]` (table, optional): The allowlist: only these tools are exposed.
- `[servers.<name>.tools.<tool>]` (table, optional): One allowlisted tool and its declaration.
- `[servers.<name>.tools.<tool>] approval` (refuse | ask | ask_or_auto, optional): Whether a call refused for untrusted control, or any call to a scoped tool, is put to the principal. Needs `initiator = "either"`.
- `[servers.<name>.tools.<tool>] as` (string, optional): Name offered to the model, when the server's will not do.
- `[servers.<name>.tools.<tool>] backgroundable` (boolean, optional): Whether it may run in the background.
- `[servers.<name>.tools.<tool>] class` (operational | customer_content | sensitive, optional): Classification; at most `operational`.
- `[servers.<name>.tools.<tool>] composable` (boolean, optional): Whether a `run_code` program may call it. A program reaches a deferred tool only once it is loaded, as the model would.
- `[servers.<name>.tools.<tool>] description` (string, required): What the model reads. The server's description is never shown.
- `[servers.<name>.tools.<tool>] egress` (boolean, optional): Whether it sends data out of the session. Lets a non-mutating tool declare `approval`, and subjects it to the untrusted-control rule.
- `[servers.<name>.tools.<tool>] initiator` (model | principal | either, optional): Who may call it.
- `[servers.<name>.tools.<tool>] mutating` (boolean, optional): Whether it changes anything. Defaults to `true`, which fails closed.
- `[servers.<name>.tools.<tool>] parameters` (server | open | object, optional): Where the argument schema comes from.
- `[servers.<name>.tools.<tool>] read_back` (string, optional): Capability that returns what this write stores, when every model reads it back untrusted; exempts a non-egress write from the untrusted-control rule. MCP servers are not sent the call's flow label, so clients reading the stored data outside the model see no untrusted-origin mark.
- `[servers.<name>.tools.<tool>] trust` (trusted | untrusted, optional): Overrides the server's trust.
- `[servers.<name>.tools.<tool>] trust_reason` (string, optional): Required when the resolved trust is `trusted`.
- `[servers.<name>.tools.<tool>.arg_descriptions]` (table, optional): Per-argument text added to the schema.
- `[servers.<name>.tools.<tool>.arg_descriptions] <name>` (string, required)
- `[servers.<name>.tools.<tool>.bind]` (table, optional): Arguments filled from trusted scope and refused from the model.
- `[servers.<name>.tools.<tool>.bind] <name>` (scope.tenant | scope.subject | scope.session | scope.app, required)
- `[servers.<name>.tools.<tool>.scope]` (table, optional): Which argument fields say what a call targets.
- `[servers.<name>.tools.<tool>.scope] domain` (string, optional): The field holding a URL.
- `[servers.<name>.tools.<tool>.scope] kind` (array of string, optional): Fields naming the record's type.
- `[servers.<name>.tools.<tool>.scope] record` (array of string, optional): Fields naming the record.


<!-- /generated -->
