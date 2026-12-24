//! Decode agent config directories, check them, and build content-hashed bundles.

mod build;
pub mod bundle;
pub mod dir;
pub mod error;
pub mod files;
pub mod hook;
mod load;
pub mod prompt_lock;
pub mod report;
pub mod schema;
mod search;
pub mod servers;
mod warn;

pub use build::Base;
pub use error::{did_you_mean, suggest, LoadError};
pub use hook::hook_key;
pub use load::{Agent, ResolvedProfile, Skill};
pub use prompt_lock::{PromptLock, PromptVariant};
pub use schema::{editor_schemas, key_reference};
pub use servers::{OfferedTool, ServerTools};
