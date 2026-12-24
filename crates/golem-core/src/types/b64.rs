//! Image bytes as base64 text on the wire.
//!
//! A `Vec<u8>` goes through serde_json as an array of numbers — up to four
//! characters a byte — so a 5 MiB screenshot is about 19 MB of JSON, on the
//! frame that carries it, on the journal row that stores it, and on every
//! reload of that row. Base64 is 4/3. These are for the fields that carry
//! images; [`Payload`]'s own form is what every existing row was written in,
//! and stays as it is.

use base64::engine::general_purpose::STANDARD;
use base64::Engine as _;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::types::class::Class;
use crate::types::hash::ContentDigest;
use crate::types::payload::{DataRef, Payload};

/// `#[serde(with = "golem_core::types::b64::bytes")]` on a `Vec<u8>`.
pub mod bytes {
    use super::*;

    /// Encode as one base64 string.
    ///
    /// # Errors
    ///
    /// Only what the serializer itself raises.
    pub fn serialize<T: AsRef<[u8]>, S: Serializer>(v: &T, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&STANDARD.encode(v.as_ref()))
    }

    /// Decode one base64 string.
    ///
    /// # Errors
    ///
    /// When the value is not a string, or not standard base64.
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<u8>, D::Error> {
        let text = String::deserialize(d)?;
        STANDARD.decode(text).map_err(serde::de::Error::custom)
    }
}

/// `#[serde(with = "golem_core::types::b64::payloads")]` on a `Vec<Payload>`:
/// the same tagged shape as [`Payload`], with inline bytes as base64.
pub mod payloads {
    use super::*;

    #[derive(Serialize)]
    #[serde(rename_all = "snake_case")]
    enum Out<'a> {
        Inline {
            #[serde(serialize_with = "bytes::serialize")]
            bytes: &'a [u8],
            class: Class,
        },
        Ref(&'a DataRef),
        Tombstone {
            digest: &'a ContentDigest,
            class: Class,
        },
    }

    #[derive(Deserialize)]
    #[serde(rename_all = "snake_case", deny_unknown_fields)]
    enum In {
        Inline {
            #[serde(with = "bytes")]
            bytes: Vec<u8>,
            class: Class,
        },
        Ref(DataRef),
        Tombstone {
            digest: ContentDigest,
            class: Class,
        },
    }

    /// Encode each payload, inline bytes as base64.
    ///
    /// # Errors
    ///
    /// Only what the serializer itself raises.
    pub fn serialize<S: Serializer>(v: &[Payload], s: S) -> Result<S::Ok, S::Error> {
        let out: Vec<Out<'_>> = v
            .iter()
            .map(|p| match p {
                Payload::Inline { bytes, class } => Out::Inline {
                    bytes,
                    class: *class,
                },
                Payload::Ref(r) => Out::Ref(r),
                Payload::Tombstone { digest, class } => Out::Tombstone {
                    digest,
                    class: *class,
                },
            })
            .collect();
        out.serialize(s)
    }

    /// Decode payloads written by [`serialize`].
    ///
    /// # Errors
    ///
    /// When a payload is not one of the three shapes, or its bytes are not
    /// standard base64.
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<Payload>, D::Error> {
        Ok(Vec::<In>::deserialize(d)?
            .into_iter()
            .map(|p| match p {
                In::Inline { bytes, class } => Payload::Inline { bytes, class },
                In::Ref(r) => Payload::Ref(r),
                In::Tombstone { digest, class } => Payload::Tombstone { digest, class },
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, PartialEq, Serialize, Deserialize)]
    struct Shot {
        #[serde(with = "bytes")]
        bytes: Vec<u8>,
        #[serde(with = "payloads", default)]
        stored: Vec<Payload>,
    }

    #[test]
    fn image_bytes_travel_as_one_base64_string() -> Result<(), serde_json::Error> {
        let shot = Shot {
            bytes: vec![0xDE, 0xAD, 0xBE, 0xEF],
            stored: vec![
                Payload::Inline {
                    bytes: vec![0xDE, 0xAD, 0xBE, 0xEF],
                    class: Class::CustomerContent,
                },
                Payload::Tombstone {
                    digest: ContentDigest::digest(b"gone"),
                    class: Class::CustomerContent,
                },
            ],
        };
        let json = serde_json::to_string(&shot)?;
        assert!(json.contains(r#""bytes":"3q2+7w==""#), "{json}");
        assert!(!json.contains("[222"), "no number arrays: {json}");
        assert_eq!(serde_json::from_str::<Shot>(&json)?, shot);
        Ok(())
    }

    #[test]
    fn a_megabyte_costs_four_thirds_not_four() -> Result<(), serde_json::Error> {
        let shot = Shot {
            bytes: vec![0xFF; 1 << 20],
            stored: Vec::new(),
        };
        let len = serde_json::to_vec(&shot)?.len();
        assert!(
            len < (1 << 20) * 4 / 3 + 64,
            "{len} bytes of JSON for 1 MiB"
        );
        Ok(())
    }
}
