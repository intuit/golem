//! MCP for Golem: a synchronous protocol client, and a bridge that turns the
//! tools a deployment configures into capabilities a root can register.
//!
//! The two modules are usable apart. `client` speaks the protocol and nothing
//! else; `bridge` reads `mcp.toml`, decides what each tool is allowed to be,
//! and returns core types. Neither registers anything: the root owns its tool
//! table.

pub mod bridge;
pub mod client;
pub mod resilient;
