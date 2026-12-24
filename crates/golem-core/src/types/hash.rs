//! Content-addressed digests and runtime compatibility hashing.

use serde::{Deserialize, Serialize};
use sha2::{Digest as ShaDigest, Sha256};

macro_rules! content_hash {
    ($(#[$meta:meta])* $name:ident) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
        #[serde(transparent)]
        pub struct $name([u8; 32]);

        impl $name {
            /// Construct from a raw 32-byte digest.
            pub fn from_bytes(bytes: [u8; 32]) -> Self {
                Self(bytes)
            }

            /// SHA-256 of arbitrary bytes.
            pub fn digest(bytes: &[u8]) -> Self {
                let mut h = Sha256::new();
                ShaDigest::update(&mut h, bytes);
                Self(ShaDigest::finalize(h).into())
            }

            /// Raw digest bytes.
            pub fn bytes(self) -> [u8; 32] {
                self.0
            }

            /// Lowercase hex encoding for logs and storage.
            pub fn hex(self) -> String {
                hex::encode(self.0)
            }
        }
    };
}

content_hash!(
    /// Hash of a pinned agent bundle.
    BundleHash
);
content_hash!(
    /// Hash of a resolved layer stack.
    ResolutionHash
);
content_hash!(
    /// Identity hash for runtime compatibility admission.
    RuntimeCompatId
);
content_hash!(
    /// Generic content digest for payloads and checkpoints.
    ContentDigest
);
content_hash!(
    /// Hash key for model prompt cassettes in `golem-model`.
    CassetteHash
);

impl RuntimeCompatId {
    /// Hash the semver and algebra components that define replay compatibility.
    pub fn of_components(
        reducer_semver: &str,
        event_algebra: &str,
        composition_backend: &str,
        sandbox_image: &str,
    ) -> Self {
        let mut h = Sha256::new();
        ShaDigest::update(&mut h, reducer_semver.as_bytes());
        ShaDigest::update(&mut h, [0]);
        ShaDigest::update(&mut h, event_algebra.as_bytes());
        ShaDigest::update(&mut h, [0]);
        ShaDigest::update(&mut h, composition_backend.as_bytes());
        ShaDigest::update(&mut h, [0]);
        ShaDigest::update(&mut h, sandbox_image.as_bytes());
        Self::from_bytes(ShaDigest::finalize(h).into())
    }

    /// Runtime identity for the current harness build constants.
    pub fn current() -> Self {
        Self::of_components(
            "0.1.0",
            "v3-capability-result",
            "run_code-restricted+general",
            "session-process-0",
        )
    }
}
