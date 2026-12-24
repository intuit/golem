# Running an agent

Install the CLI with `cargo install --locked --path .` from the repository root.
Use a separate working directory and journal for each agent. Run only bundles
you trust. A bundle can choose tool endpoints and request credentials for them.

## Models

The CLI makes one HTTP request per model turn. It passes complete responses to
the runtime, which emits session events over WebSockets. Provider responses
are buffered, with a 16 MiB limit and a 120-second timeout.

| Setting | Meaning |
| --- | --- |
| `GOLEM_PROVIDER` | `openai` (default) for Chat Completions, or `anthropic` for Messages |
| `GOLEM_MODEL` | Required model ID registered as `default` |
| `GOLEM_FAST_MODEL` | Optional model ID registered as `fast`, defaults to the same model |
| `GOLEM_BASE_URL` | Optional API root including the version path, such as `http://127.0.0.1:11434/v1` |
| `GOLEM_API_KEY` | Credential for the configured endpoint. Optional for local servers that accept anonymous requests |

With the default endpoints, the CLI also accepts `OPENAI_API_KEY` or
`ANTHROPIC_API_KEY` for the selected provider. A custom endpoint receives
only `GOLEM_API_KEY`. Keep keys in a secret manager or the process environment.
For remote endpoints use HTTPS. HTTP is accepted on loopback only.

For a local OpenAI-compatible endpoint, start your inference server first.
Set `GOLEM_MODEL` to an installed model, then run the following in a fresh directory.

```sh
export GOLEM_BASE_URL=http://127.0.0.1:11434/v1
golem init assistant
golem agent check assistant
golem run --agent assistant --session 1 "What is a journal?"
golem run --agent assistant --session 1 "Give an example."
golem session list
golem session replay 1
golem session explain 1
```

The default database is `sqlite:golem.db`. Use `--database sqlite:PATH` on
each command to select another SQLite file. The local principal has tenant 1
and subject 1. The CLI stores conversation text in the journal. Keep the file
private and use one writer per session. The replay command prints conversation
frames with counters zeroed. Use `session explain` for the recorded counts. The SDK also provides PostgreSQL and
DynamoDB adapters.

## Prompts and configuration

```sh
golem agent prompt assistant --inspect
golem agent prompt assistant --render --variant default
golem agent prompt assistant --bless
golem agent prompt assistant --diff
golem agent check assistant --require-lock
golem agent schema schemas/agent
```

Review the rendered instructions before using `--bless`. It writes
`prompt.lock` for all variants. Version that file alongside the prompts.
A changed prompt causes `--diff` to exit unsuccessfully. Both `run` and
`serve` verify an existing lock before contacting servers. To check a specific
bundle, pass the hash printed by `agent check` back with `--verify HASH`.

## MCP tools

The CLI supports MCP over streamable HTTP, including JSON and event-stream
responses. Start with a server that offers a read-only `lookup` tool.
In `assistant/agent.toml`, change the existing `[hands]` list to
`tools = ["lookup"]`. Put the following in `assistant/mcp.toml` and set the
URL to your server.

```toml
[servers.catalog]
url = "http://127.0.0.1:8080/mcp"
auth = "none"

[servers.catalog.tools.lookup]
description = "Look up a product by name."
mutating = false
```

For a bearer-protected server, replace the `auth` line with
`auth = { kind = "bearer", token_env = "GOLEM_MCP_CATALOG_TOKEN" }`
and set that variable outside the bundle. Use a separate `GOLEM_MCP_*_TOKEN`
variable for each server. Review the target URL before sharing credentials.

```sh
golem agent check assistant --online
golem agent tools assistant
golem mcp status assistant
golem mcp call assistant lookup '{"name":"map"}'
```

The final command sends a real request to the server. It only accepts tools
the agent holds that are model-callable, unscoped, and declared read-only
without egress. Declarations are a trust boundary. Only grant tools whose
behavior you have checked. Use the session protocol for actions requiring
approval. See [agent configuration](agent-config.md) for scopes, skills,
delegation, tool search and prompt variants.

## WebSockets and evaluation

Use `serve` for long-lived sessions and interactive approvals. The server
requires a random token of at least 32 printable ASCII characters without
spaces. It binds to loopback and maps the token to one principal. A holder
can access every session in the selected journal. Generate a fresh token and
make it available to both the server and client.

```sh
export GOLEM_TOKEN="$(openssl rand -hex 32)"
golem serve --agent assistant --bind 127.0.0.1:8788
```

Use the [demo frame](../README.md#websocket-demo) with an
`Authorization: Bearer` header containing your token. The SDK's
[protocol types](../crates/golem-core/src/protocol.rs) describe approval,
cancel and steering frames. Use a new numeric client message ID for each
input. `run` exits on a pending approval so you can reconnect through
`serve` with the same database and session ID.

After session 1 has completed a turn, use a client shell with the same
`GOLEM_TOKEN` to compare two responses. Each fork sends a new model request
and can execute tools. Use test data and accounts for repeatable evaluations.

```sh
golem rerun --session 1 --message "Explain that in one sentence." --runs 2
```

The output contains a JSON record per fork and a summary of terminal states,
errors and tool sequences. The source session remains unchanged. To create
a branch without running the model, stop the server and use
`golem session fork 1 77`. The child ID must be unused. An optional `--at`
selects the latest rest point at or before a journal sequence number.
For an agent with tool search enabled, `golem agent stats assistant --session 1`
reports which tools were discovered, loaded and used.

## Python in WebAssembly

From the source checkout, build the Python guest with `uvx` or Python 3
with `venv` and pip. Run the scripted example to check the installation.

```sh
./scripts/build-guest.sh
cargo run --locked -p run-code
```

To enable Python programs for a local agent, build with the optional
`wasm` feature and opt in for that process.

```sh
export GOLEM_SCRIPT_GUEST="$PWD/target/golem-script/guest.wasm"
GOLEM_RUN_CODE=1 cargo run --locked -p golem --features wasm -- run --agent assistant "Compute the sum of squares from 1 to 100 using Python."
```

The guest runs under Wasmtime with memory and time limits. It receives no
host directories, environment or sockets. Programs can call tools exposed
for composition. Review those permissions before enabling execution.
Python MCP hooks also require the guest and the `wasm` feature. They run
without access to session tools.

The [workspace integration](../src/workspace.rs) is separate. Rust hosts call
`golem::workspace::register` with a session scope and their own `SandboxPort`.
That registers file reads, search, patching and preview. A single `*` covers
one path component. Use `src/**` for a whole subtree. An empty list allows
unrestricted reads, so pass explicit globs to limit file access.

To expose `run_tests`, use `golem::workspace::register_with_tests` and supply
a fixed command such as `cargo test --locked` as the fourth argument.
The host chooses the command. It runs against the draft and can execute
agent-written code. Use an isolated sandbox for untrusted drafts. The local
development adapter runs processes as the host user.

## Linux container

Build the Linux binary on Debian 13 or a compatible system for the target
architecture. The image packages the default CLI and runs as an unprivileged
user. Mount the directory you want it to work in.

```sh
cargo build --locked --release -p golem
docker build -t golem:local .
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/work:ro" golem:local agent check examples/08-support-triage/agent
```

For a live run, mount only the intended working directory with write access
for SQLite and pass model settings with `docker run -e`. Loopback inside a
container refers to the container itself.
