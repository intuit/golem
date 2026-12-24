//! Content-addressed bundles over every config byte and the assembled prompt.

use std::collections::BTreeMap;

use golem_core::spec::Bundle;
use golem_core::types::AgentId;
use sha2::{Digest, Sha256};

/// The bundle for `id`, every file in `files`, and the assembled session prompt.
pub fn build(id: &str, files: &BTreeMap<String, Vec<u8>>, prompt: &str) -> Bundle {
    let mut spec_bytes = Vec::new();
    for (path, content) in files {
        let path_bytes = path.as_bytes();
        spec_bytes.extend_from_slice(&(path_bytes.len() as u64).to_be_bytes());
        spec_bytes.extend_from_slice(path_bytes);
        spec_bytes.extend_from_slice(&(content.len() as u64).to_be_bytes());
        spec_bytes.extend_from_slice(content);
    }
    Bundle {
        agent: agent_id(id),
        spec_bytes,
        prompt_bytes: prompt.as_bytes().to_vec(),
    }
}

/// Every path stored in `bundle`'s `spec_bytes`, in file order.
pub fn paths(bundle: &Bundle) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = bundle.spec_bytes.as_slice();
    while rest.len() >= 8 {
        let path_len = match rest[..8].try_into() {
            Ok(b) => usize::try_from(u64::from_be_bytes(b)).unwrap_or(0),
            Err(_) => break,
        };
        rest = &rest[8..];
        if rest.len() < path_len + 8 {
            break;
        }
        let path = match std::str::from_utf8(&rest[..path_len]) {
            Ok(p) => p.to_string(),
            Err(_) => break,
        };
        rest = &rest[path_len..];
        let content_len = match rest[..8].try_into() {
            Ok(b) => usize::try_from(u64::from_be_bytes(b)).unwrap_or(0),
            Err(_) => break,
        };
        rest = &rest[8..];
        if rest.len() < content_len {
            break;
        }
        out.push(path);
        rest = &rest[content_len..];
    }
    out
}

/// The agent id's `AgentId`: the first 16 bytes of sha256(id), big-endian.
pub fn agent_id(id: &str) -> AgentId {
    let digest = Sha256::digest(id.as_bytes());
    let mut bytes = [0u8; 16];
    bytes.copy_from_slice(&digest[..16]);
    AgentId::from_bytes(bytes)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn files(pairs: &[(&str, &str)]) -> BTreeMap<String, Vec<u8>> {
        pairs
            .iter()
            .map(|(p, c)| ((*p).to_string(), c.as_bytes().to_vec()))
            .collect()
    }

    #[test]
    fn the_hash_is_stable_and_covers_every_byte() {
        let a = build("x", &files(&[("a.toml", "1"), ("b.md", "2")]), "prompt");
        let again = build("x", &files(&[("b.md", "2"), ("a.toml", "1")]), "prompt");
        assert_eq!(a.hash(), again.hash());
        assert_ne!(
            a.hash(),
            build("x", &files(&[("a.toml", "1"), ("b.md", "3")]), "prompt").hash()
        );
        assert_ne!(
            a.hash(),
            build("x", &files(&[("a.toml", "1"), ("b.md", "2")]), "prompt!").hash()
        );
        assert!(a.verify(a.hash()));
    }

    #[test]
    fn moving_bytes_between_files_changes_the_hash() {
        let one = build("x", &files(&[("a", "12"), ("b", "3")]), "");
        let two = build("x", &files(&[("a", "1"), ("b", "23")]), "");
        assert_ne!(one.hash(), two.hash());
    }

    #[test]
    fn the_agent_id_comes_from_the_name() {
        assert_eq!(agent_id("support-triage"), agent_id("support-triage"));
        assert_ne!(agent_id("support-triage"), agent_id("support-triage2"));
    }
}
