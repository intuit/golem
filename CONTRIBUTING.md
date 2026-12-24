# Contributing to Golem

Start with the [quickstart](README.md#quickstart) and read the [Code of Conduct](CODE_OF_CONDUCT.md). Use Issues to report bugs, ask questions or discuss a proposal. For security reports, follow the private disclosure process in [SECURITY.md](SECURITY.md).

## Make a change

Fork the repository and branch from `main`. Install rustup, a C compiler and a linker. The workspace [pins its Rust toolchain](rust-toolchain.toml). Run `cargo test --locked -p golem-core` for a quick check. Replace the package name to focus on another crate.

Keep the core deterministic. Put networking, storage and async work in adapters. Add a regression test for a fix and cover success and failure cases for new behavior. Use synthetic data. When changing the journal format or protocol, explain the effect on existing clients and replay. Update the relevant examples, documentation and [changelog](CHANGELOG.md).

## Verify your work

Run `cargo fmt --all` to format Rust. From the repository root, run the following checks.

```sh
cargo fmt --all --check
cargo build --locked --workspace --all-features
cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
cargo run --locked -p xtask -- check-walls
./scripts/build-guest.sh
cargo test --locked --workspace --all-features
cargo test --locked -p golem-sandbox-local --all-features -- --ignored --test-threads=1
```

The last command runs the preview port test separately because it needs the shared port range. To exercise the PostgreSQL adapters, set both `GOLEM_TEST_POSTGRES` and `GOLEM_POSTGRES_TEST_URL` to the same disposable PostgreSQL instance. The test account needs permission to create and drop databases and schemas. Never use a database with live data.

To measure line coverage, install `cargo-llvm-cov`, add `llvm-tools-preview` with rustup and run `cargo llvm-cov --locked --workspace --all-features --summary-only`. Aim for at least 80% workspace line coverage.

The [CI workflow](.github/workflows/ci.yml) runs the release checks on pull requests and pushes to `main`. Before enabling Actions on GitHub Enterprise, set `CI_RUNNER` to the label of an isolated Linux runner with rustup, a C toolchain, Docker and jq.

Run [`./scripts/check-release.sh`](scripts/check-release.sh) to build, lint and test the workspace with PostgreSQL 16 on loopback. The script needs Bash, Docker, jq and either `uvx` or Python 3 with `venv` and pip in addition to the Rust build tools. The guest builder installs the pinned component compiler and writes to `target/golem-script/`. It also checks that local packages declare Apache-2.0 and registry dependencies come from crates.io and declare a license. Review the license terms of new dependencies separately.

## Send a pull request

Use a short conventional commit subject. Open a pull request against `main`, link the issue, summarize the change and list the checks you ran. Mention any tests you skipped. The [maintainer](.github/CODEOWNERS) aims to respond within seven days.

By contributing, you agree to license your work under the [Apache License 2.0](LICENSE).
