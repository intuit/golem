//! Per-server logic the config cannot express, behind one trait.
//!
//! The bridge calls a [`HookPort`] and knows nothing else about it. A root
//! registers implementations by kind — compiled Rust, or source run on a
//! WebAssembly Python runtime — and the config names one per server. A hook
//! reshapes a value or fails a call; it never sees a declaration or the
//! scope.

use std::sync::Arc;

use serde_json::Value;

use crate::bridge::config::HookSpec;

/// A hook's refusal. The message reaches the model as the call's error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HookFailure {
    /// What went wrong, for the model.
    pub message: String,
}

impl HookFailure {
    /// A refusal saying `message`.
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

/// Argument and result logic for one server's tools.
pub trait HookPort: Send + Sync {
    /// Arguments about to be sent. `Err` fails the call before it is made.
    ///
    /// # Errors
    ///
    /// When the arguments cannot be sent as they are.
    fn arguments(&self, _tool: &str, args: Value) -> Result<Value, HookFailure> {
        Ok(args)
    }

    /// A successful result. `Err` journals the call as `Failed`.
    ///
    /// # Errors
    ///
    /// When the server answered but the call did not do the thing.
    fn result(&self, _tool: &str, value: Value) -> Result<Value, HookFailure> {
        Ok(value)
    }
}

/// How a root turns a configured hook into an implementation.
pub type HookResolver = dyn Fn(&HookSpec) -> anyhow::Result<Arc<dyn HookPort>> + Send + Sync;
