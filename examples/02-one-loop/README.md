# Four agents sharing one loop

Compare four tool tables in `src/agents.rs`. The same session loop enforces who can start a tool, what a child may inherit and which content survives deletion. The tools return canned data.

Run from the repository root.

```sh
cargo run --locked -p one-loop
```
