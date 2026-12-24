//! Event payloads: inline bytes, sensitive references, and tombstones.
//!
//! [`Class::Sensitive`] values should be stored as [`Payload::Ref`] or
//! [`Payload::Tombstone`] after deletion — not inline.

use serde::{Deserialize, Serialize};

use crate::types::class::Class;
use crate::types::hash::ContentDigest;
use crate::types::ids::{ArtifactId, SubjectId};

/// Reference to bytes held outside the journal.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DataRef {
    /// Content hash for replay and integrity checks.
    pub digest: ContentDigest,
    /// Class assigned when the ref was minted.
    pub class: Class,
    /// Subject whose deletion lineage governs this ref.
    pub source_subject: SubjectId,
}

/// Journaled payload: inline value, external ref, or post-deletion tombstone.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Payload {
    /// Bytes stored directly in the journal row.
    Inline {
        /// Raw payload bytes.
        bytes: Vec<u8>,
        /// Class stamped at creation.
        class: Class,
    },
    /// Pointer to bytes in the system of record.
    Ref(DataRef),
    /// Placeholder after crypto-shredding; structure survives, value does not.
    Tombstone {
        /// Digest of the shredded content.
        digest: ContentDigest,
        /// Original class for policy and rendering.
        class: Class,
    },
}

impl Payload {
    /// Convenience constructor for UTF-8 text payloads.
    pub fn inline_text(text: &str, class: Class) -> Self {
        Self::Inline {
            bytes: text.as_bytes().to_vec(),
            class,
        }
    }

    /// Restamp the class, leaving the bytes and representation alone.
    ///
    /// The dispatch seam uses this so a payload cannot keep the class an
    /// adapter guessed while its [`crate::types::CapabilityResult`] carries the
    /// declared one. A [`Payload::Ref`] is untouched: its class lives in the
    /// [`DataRef`] the system of record issued, which outranks a declaration.
    pub fn reclassified(self, class: Class) -> Self {
        match self {
            Self::Inline { bytes, .. } => Self::Inline { bytes, class },
            Self::Tombstone { digest, .. } => Self::Tombstone { digest, class },
            Self::Ref(r) => Self::Ref(r),
        }
    }

    /// Class stamped on this payload regardless of representation.
    pub fn class(&self) -> Class {
        match self {
            Self::Inline { class, .. } | Self::Tombstone { class, .. } => *class,
            Self::Ref(r) => r.class,
        }
    }

    /// UTF-8 view of inline bytes, if valid.
    pub fn as_text(&self) -> Option<&str> {
        match self {
            Self::Inline { bytes, .. } => std::str::from_utf8(bytes).ok(),
            Self::Ref(_) | Self::Tombstone { .. } => None,
        }
    }

    /// Whether this payload is a post-deletion tombstone.
    pub fn is_tombstone(&self) -> bool {
        matches!(self, Self::Tombstone { .. })
    }
}

/// Recognise PNG and JPEG prefixes for images validated at ingress.
/// Other byte sequences use the generic binary MIME type.
#[must_use]
pub fn sniff_mime(bytes: &[u8]) -> &'static str {
    if bytes.starts_with(&[0x89, 0x50, 0x4E, 0x47]) {
        "image/png"
    } else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        "image/jpeg"
    } else {
        "application/octet-stream"
    }
}

/// Evidence pointer attached to a [`crate::types::QualitySignal`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum EvidenceRef {
    /// Evidence lives in a journaled artifact.
    Artifact(ArtifactId),
    /// Evidence is addressed by a sensitive or inline data ref.
    Data(DataRef),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sniff_mime_reads_the_magic_number() {
        assert_eq!(
            sniff_mime(&[0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A]),
            "image/png"
        );
        assert_eq!(sniff_mime(&[0xFF, 0xD8, 0xFF, 0xE0]), "image/jpeg");
        assert_eq!(sniff_mime(&[0x00, 0x01]), "application/octet-stream");
        assert_eq!(sniff_mime(&[]), "application/octet-stream");
    }
}
