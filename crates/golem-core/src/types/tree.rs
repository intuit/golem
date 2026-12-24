//! An opaque address for a tree's contents.
//!
//! Git lives below the port, the same way SQLite lives below `JournalPort`.
//! That is a claim about what core knows, and a `String` would not have kept
//! it — the first caller to take a prefix of one, or to validate it as hex,
//! would have made core depend on the adapter's choice of content store.
//!
//! So core carries this and never looks inside. An adapter backed by
//! something other than git is free to put its own addressing in here.

use serde::{Deserialize, Serialize};

/// An address naming the exact contents of a session's tree.
///
/// Produced by a [`SandboxPort`](crate::sandbox::SandboxPort) adapter and
/// carried in an artifact's payload. Compared for equality, never parsed.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct TreeRef(String);

impl TreeRef {
    /// Wrap an adapter's address. The caller is the adapter that produced it.
    pub fn new(address: impl Into<String>) -> Self {
        Self(address.into())
    }

    /// The address, for handing back to the adapter that issued it.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    /// Core carries the address and never parses it. A test that asserted a
    /// length or a hex alphabet would be core knowing it holds a git SHA.
    #[test]
    fn it_carries_an_address_without_interpreting_one() {
        let sha = TreeRef::new("e83c5163316f89bfbde7d9ab23ca2e25604af290");
        assert_eq!(sha.as_str(), "e83c5163316f89bfbde7d9ab23ca2e25604af290");

        let not_a_sha = TreeRef::new("snapshot-7");
        assert_eq!(not_a_sha.as_str(), "snapshot-7");
        assert_ne!(sha, not_a_sha);
    }

    #[test]
    fn it_round_trips_through_serde() {
        let sha = TreeRef::new("abc123");
        let json = serde_json::to_string(&sha).unwrap();
        assert_eq!(json, "\"abc123\"");
        assert_eq!(serde_json::from_str::<TreeRef>(&json).unwrap(), sha);
    }
}
