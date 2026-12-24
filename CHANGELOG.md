# Changelog

This log covers the standalone Rust workspace. Releases follow [Semantic Versioning](https://semver.org/).

## Unreleased

### Added

- Run agents with tool calls, approvals, cancellation and journal replay.
- Build per-session models and tools and stream updates over WebSockets.
- Select in-memory, SQLite, PostgreSQL or DynamoDB journal adapters.
- Validate agent directories and run local examples with scripted models.
- Create, run and serve agent directories with OpenAI-compatible and Anthropic endpoints.
- Inspect and lock prompts, validate MCP servers, and report tool usage.
- Inspect, fork and replay SQLite journals and compare independent runs.
- Register workspace operations against a host-supplied sandbox.
- Run Python in a WebAssembly guest with bounded resources and scoped tool access.

### Fixed

- Accept WebSocket client frames with the payload before the type, including 128-bit message IDs.
- Report compilation results only when a compiler ran and require a host-configured command for workspace tests.

### Security

- Enforce component boundaries in workspace globs and reject attempts to widen a restricted read scope.
- Use synthetic text markers in privacy tests to make accidental disclosure easy to spot.
