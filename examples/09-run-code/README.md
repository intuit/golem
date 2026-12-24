# Python in WebAssembly

Run from the repository root with Rust and either `uvx` or Python 3 with
`venv` and pip installed.

```sh
./scripts/build-guest.sh
cargo run --locked -p run-code
```

The scripted agent queries search results with SQL, tries a write after an
untrusted read, reaches its tool-call limit and checks that the guest has no
ambient access to host resources. The example requires no model credentials.

See [the CLI guide](../../docs/cli.md#python-in-webassembly) to enable the
same guest for an agent.
