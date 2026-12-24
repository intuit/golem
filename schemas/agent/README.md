# Editor schemas for agent config

Generated from `crates/golem-agent/src/files.rs` and `golem-mcp`'s `bridge::config`
types. A test fails when a committed copy is stale; refresh with:

```bash
GOLEM_BLESS=1 cargo test -p golem-agent
```

Each config file names its schema on line 1:

```toml
#:schema ../../schemas/agent/agent.schema.json
```

A TOML language server that reads that directive (taplo, which the Even Better
TOML extension runs) then gives completion of keys and enum values, the doc
text on hover, and unknown-key errors as you type. Those are the errors
`golem agent check` would also report, found before saving.

| Schema | For |
|---|---|
| [`agent.schema.json`](agent.schema.json) | `agent.toml` |
| [`profile.schema.json`](profile.schema.json) | `*.agent.toml` profiles |
| [`words.schema.json`](words.schema.json) | `words.toml` |
| [`mcp.schema.json`](mcp.schema.json) | `mcp.toml` |

They check shape only. What needs more than one file, such as a tool that must
be declared in `mcp.toml` and offered by its server, or a profile budget that must fit the child
allowance, is checked by the host when it loads the directory and discovers tools.
