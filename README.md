# Golem

Golem is a Rust runtime for agents that call tools, pause for approval and resume from a journal. You can run an agent from a directory, serve it over WebSockets or embed the runtime in a Rust application.

Every session belongs to a tenant and a subject. Golem records inputs and results as events. Replaying those events restores the session without repeating tool calls. Fork a session to try a different approach while keeping the original history.

## Install

Install [rustup](https://rustup.rs/), a C compiler and a linker. From the repository root, install the CLI with the pinned toolchain.

```sh
cargo install --locked --path .
```

## Quickstart

Try a scripted agent with local data. This path needs no credentials or database service.

```sh
cargo run --locked -p docs-qa
cargo run --locked -p golem -- agent check examples/08-support-triage/agent
cargo run --locked -p golem -- demo
```

The first command prints a search for `docs` and a scripted answer. The second
validates an agent directory and reports its bundle hash, tools, skills and
profiles. Use `--models default,fast` to specify available model names and
`--require-lock` to reject a missing prompt lock.

### Run your own agent

Set `GOLEM_MODEL` to a model ID available at your endpoint. By default the CLI uses OpenAI Chat Completions and reads `OPENAI_API_KEY` from the environment. See [provider configuration](docs/cli.md#models) for Anthropic and local endpoints.

```sh
golem init assistant
golem agent check assistant
golem run --agent assistant --session 1 "Suggest two names for a trail map."
golem run --agent assistant --session 1 "Which one is easier to remember?"
golem session explain 1
```

The second invocation resumes the first session from `golem.db`. Edit `assistant/prompt.md` to change the instructions. The generated agent starts without tools. Follow the [CLI guide](docs/cli.md) to add MCP tools, lock prompts, serve sessions and compare runs.

## WebSocket demo

The demo binds to loopback on port 8788. Connect a WebSocket client to
`ws://127.0.0.1:8788/v1/sessions/1/ws` with the header
`Authorization: Bearer demo`. Send this JSON text frame.

```json
{"type":"message","data":{"text":"Hi","interrupt":false,"client_msg_id":1}}
```

The session replies with `Hello from Golem!` and a terminal event. Increment
`client_msg_id` for each new message. Reuse it only when retrying a request.
The demo accepts any nonempty bearer token as one fixed user. All sessions
are in memory. Keep the demo local.

The listener also serves `/healthz`, `/readyz` and `/version`. Both probes
check that the listener responds. They do not check upstream services.
Ctrl-C or SIGTERM stops admission and lets outstanding HTTP requests finish.
Already upgraded WebSockets have a separate lifetime.

## Embed Golem

Start with [the small agent](examples/01-docs-qa/src/main.rs) and replace
the scripted model with [HttpModel](src/provider.rs) or your implementation of
[`ModelPort`](crates/golem-core/src/model/mod.rs). For streaming sessions,
[the demo](src/main.rs) shows how to pass a journal, a tool factory and a
model factory to `server::sessions_keyed`. Golem builds the tools first and
hands their exact schemas to the model factory for that session.

A multi-user deployment must supply its own verified `IdentityPort` and select a model for each session.
Use a single session owner for each key. The WebSocket registry coordinates
actors inside one process. It does not fence concurrent replicas. Local
process execution uses the host's permissions and is unsuitable for untrusted
code.

The CLI uses SQLite. Enable `stores` for additional
journal and source-store selection by URL, or `memory` for the knowledge
view used by the memory example. The `diagnostic-stream` feature is off
by default. Enabling it allows the host to expose operational details.

## Examples

Run a package with `cargo run --locked -p PACKAGE`. The Python example also requires the [WebAssembly guest](docs/cli.md#python-in-webassembly).

| Package | Demonstration |
| --- | --- |
| [`docs-qa`](examples/01-docs-qa/) | A first tool call |
| [`one-loop`](examples/02-one-loop/) | Four agents sharing one loop |
| [`flow-labels`](examples/03-flow-labels/) | Trust and confidentiality |
| [`steer-cancel`](examples/05-steer-cancel/) | Steer a running session |
| [`sub-agents`](examples/06-sub-agents/) | Delegate part of a task |
| [`scoped-approvals`](examples/07-scoped-approvals/) | Remember an approval |
| [`run-code`](examples/09-run-code/) | Run Python and query results under resource limits |
| [`memory`](examples/10-memory/) | Recall across sessions |

## Workspace

| Crate | Responsibility |
| --- | --- |
| [golem-core](crates/golem-core/src/lib.rs) | Events, reducer, budgets, authorization, model and storage traits |
| [golem-session](crates/golem-session/src/lib.rs) | Tokio actors, streaming, steering, cancellation and delegation |
| [golem-agent](crates/golem-agent/src/lib.rs) | Directory loading, prompt locks and [agent configuration](docs/agent-config.md) |
| [golem-mcp](crates/golem-mcp/src/lib.rs) | MCP discovery, tool declarations and calls with a [built-in HTTP adapter](src/mcp.rs) |
| [golem-script-wasm](crates/golem-script-wasm/) | Run Python components with Wasmtime and query tables with Polars |
| [golem-transport-ws](crates/golem-transport-ws/) and [golem-server](crates/golem-server/src/lib.rs) | WebSocket sessions, connection limits and configuration |

The [adapter crates](crates/) include SQLite and PostgreSQL stores, a DynamoDB journal, directory context, a local sandbox and a Langfuse exporter. Applications can depend on individual crates to select their own drivers.

## Development

The workspace pins Rust in [rust-toolchain.toml](rust-toolchain.toml). Run these commands from the repository root with `uvx` or Python 3 with `venv` and pip available.

```sh
cargo test --locked -p golem-core
./scripts/build-guest.sh
cargo test --locked --workspace --all-features
cargo fmt --all --check
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
cargo run --locked -p xtask -- check-walls
```

The last command checks that the reducer stays deterministic and the core stays free of database, networking and async drivers. Run `./scripts/check-release.sh` for all checks with a disposable PostgreSQL instance. To use an existing test server, set both `GOLEM_TEST_POSTGRES` and `GOLEM_POSTGRES_TEST_URL` to the same disposable PostgreSQL URL. The test user needs permission to create and drop databases and schemas.

## Contributing

See the [contribution guide](CONTRIBUTING.md) for tests and pull requests, the [Code of Conduct](CODE_OF_CONDUCT.md) for community expectations and the [security policy](SECURITY.md) for private reports. The [changelog](CHANGELOG.md) tracks changes and [CODEOWNERS](.github/CODEOWNERS) lists the reviewer.

## License

[Apache License 2.0](LICENSE)
