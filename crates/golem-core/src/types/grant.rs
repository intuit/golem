//! Grants a principal can make when answering an approval gate.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// An RFC 6901 pointer into a call's arguments.
///
/// Only [`ArgPointer::parse`] builds one, so a declaration cannot hold a
/// pointer that names nothing. A bare name is the top-level field of that
/// name: `id` is `/id`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct ArgPointer(String);

/// Why text is not an [`ArgPointer`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BadPointer {
    /// The text as given.
    pub text: String,
    /// What is wrong with it.
    pub why: &'static str,
}

impl std::fmt::Display for BadPointer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{:?} is not an argument pointer: {}",
            self.text, self.why
        )
    }
}

impl std::error::Error for BadPointer {}

impl ArgPointer {
    /// Parse a pointer, or a bare top-level field name.
    ///
    /// # Errors
    ///
    /// When `text` is empty, a bare name holds `/`, a segment is empty, or a
    /// `~` is not followed by `0` or `1`.
    pub fn parse(text: &str) -> Result<Self, BadPointer> {
        let bad = |why| {
            Err(BadPointer {
                text: text.to_string(),
                why,
            })
        };
        if text.is_empty() {
            return bad("it names the whole arguments, not a field");
        }
        let full = if text.starts_with('/') {
            text.to_string()
        } else if text.contains('/') {
            return bad("a bare name cannot hold `/`; start a path with `/`");
        } else {
            format!("/{text}")
        };
        if full.split('/').skip(1).any(str::is_empty) {
            return bad("it has an empty segment");
        }
        let mut chars = full.chars();
        while let Some(c) = chars.next() {
            if c == '~' && !matches!(chars.next(), Some('0' | '1')) {
                return bad("`~` must be followed by 0 or 1");
            }
        }
        Ok(Self(full))
    }

    /// The pointer, always starting with `/`.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// The field names it walks, unescaped.
    pub fn tokens(&self) -> impl Iterator<Item = String> + '_ {
        self.0
            .split('/')
            .skip(1)
            .map(|t| t.replace("~1", "/").replace("~0", "~"))
    }

    /// The value it names in `args`, if any.
    #[must_use]
    pub fn resolve<'a>(&self, args: &'a Value) -> Option<&'a Value> {
        args.pointer(&self.0)
    }
}

impl TryFrom<String> for ArgPointer {
    type Error = BadPointer;

    fn try_from(text: String) -> Result<Self, Self::Error> {
        Self::parse(&text)
    }
}

impl From<ArgPointer> for String {
    fn from(p: ArgPointer) -> Self {
        p.0
    }
}

/// Which argument fields say what a call targets.
///
/// The harness reads the values; the model never names its own scope.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScopeRule {
    /// Writes to typed records. `record` names the instance. `kind` names
    /// the type, for a tool that writes several; empty when it writes one.
    Entity {
        /// Fields naming the record's type.
        kind: Vec<ArgPointer>,
        /// Fields naming the record. Never empty.
        record: Vec<ArgPointer>,
    },
    /// Network reach: the registrable domain of a URL argument.
    Domain {
        /// The field holding the URL.
        url: ArgPointer,
    },
}

impl ScopeRule {
    /// Every pointer the rule reads, `kind` before `record`.
    #[must_use]
    pub fn pointers(&self) -> Vec<&ArgPointer> {
        match self {
            Self::Entity { kind, record } => kind.iter().chain(record).collect(),
            Self::Domain { url } => vec![url],
        }
    }
}

/// What a remembered yes covers, beyond the call it answered.
///
/// Values are canonical JSON of the arguments the rule names, kept as a
/// list so no delimiter can make two records collide.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GrantScope {
    /// One record: each `kind` value, then each `record` value.
    Record {
        /// The record's type, empty for a tool that writes one type.
        kind: Vec<String>,
        /// The record.
        record: Vec<String>,
    },
    /// Every record of one type.
    Kind {
        /// The type.
        kind: Vec<String>,
    },
    /// One registrable domain, ASCII, lowercase.
    Domain {
        /// The domain, e.g. `bbc.co.uk`.
        domain: String,
    },
}

impl GrantScope {
    /// How wide the scope is.
    #[must_use]
    pub fn level(&self) -> GrantLevel {
        match self {
            Self::Record { .. } => GrantLevel::Record,
            Self::Kind { .. } | Self::Domain { .. } => GrantLevel::Group,
        }
    }
}

/// What a yes to a held call asks to remember.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Remember {
    /// One scope of this capability.
    Scope(GrantScope),
    /// The whole capability: auto mode.
    Tool,
}

impl Remember {
    /// How wide the grant is.
    #[must_use]
    pub fn level(&self) -> GrantLevel {
        match self {
            Self::Scope(scope) => scope.level(),
            Self::Tool => GrantLevel::Tool,
        }
    }
}

/// How wide a grant is, narrowest first. `Call` remembers nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GrantLevel {
    /// The call that was asked about, and nothing after it.
    Call,
    /// One record.
    Record,
    /// An entity type or a domain.
    Group,
    /// The whole capability.
    Tool,
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn a_bare_name_is_the_top_level_field() {
        assert_eq!(ArgPointer::parse("id").unwrap().as_str(), "/id");
        assert_eq!(
            ArgPointer::parse("/invoice/Id").unwrap().as_str(),
            "/invoice/Id"
        );
    }

    #[test]
    fn a_pointer_resolves_through_escapes() {
        let p = ArgPointer::parse("/a~1b/c~0d").unwrap();
        assert_eq!(p.tokens().collect::<Vec<_>>(), vec!["a/b", "c~d"]);
        let args = json!({ "a/b": { "c~d": "x" } });
        assert_eq!(p.resolve(&args), Some(&json!("x")));
        assert_eq!(ArgPointer::parse("/missing").unwrap().resolve(&args), None);
    }

    #[test]
    fn what_is_not_a_field_pointer_is_refused() {
        for bad in ["", "/", "a/b", "/a//b", "/a~", "/a~2"] {
            assert!(ArgPointer::parse(bad).is_err(), "{bad:?} parsed");
        }
    }

    #[test]
    fn a_pointer_decodes_only_when_valid() {
        let p: ArgPointer = serde_json::from_value(json!("/invoice/Id")).unwrap();
        assert_eq!(serde_json::to_value(&p).unwrap(), json!("/invoice/Id"));
        assert!(serde_json::from_value::<ArgPointer>(json!("/a~2")).is_err());
    }

    #[test]
    fn a_rule_lists_its_pointers() {
        let p = |s| ArgPointer::parse(s).unwrap();
        let rule = ScopeRule::Entity {
            kind: vec![p("entity_type")],
            record: vec![p("id")],
        };
        assert_eq!(rule.pointers(), vec![&p("entity_type"), &p("id")]);
        assert_eq!(
            ScopeRule::Domain { url: p("url") }.pointers(),
            vec![&p("url")]
        );
    }

    #[test]
    fn levels_run_narrow_to_broad() {
        assert!(GrantLevel::Call < GrantLevel::Record);
        assert!(GrantLevel::Record < GrantLevel::Group);
        assert!(GrantLevel::Group < GrantLevel::Tool);
        let record = GrantScope::Record {
            kind: vec![],
            record: vec!["\"1042\"".into()],
        };
        assert_eq!(record.level(), GrantLevel::Record);
        assert_eq!(
            GrantScope::Kind {
                kind: vec!["\"Invoice\"".into()]
            }
            .level(),
            GrantLevel::Group
        );
        assert_eq!(
            GrantScope::Domain {
                domain: "acme.com".into()
            }
            .level(),
            GrantLevel::Group
        );
        assert_eq!(Remember::Scope(record).level(), GrantLevel::Record);
        assert_eq!(Remember::Tool.level(), GrantLevel::Tool);
    }

    #[test]
    fn grants_have_a_stable_wire_shape() {
        let record = Remember::Scope(GrantScope::Record {
            kind: vec!["\"Customer\"".into()],
            record: vec!["\"88\"".into()],
        });
        assert_eq!(
            serde_json::to_value(&record).unwrap(),
            json!({ "scope": { "record": { "kind": ["\"Customer\""], "record": ["\"88\""] } } })
        );
        assert_eq!(serde_json::to_value(Remember::Tool).unwrap(), json!("tool"));
        assert_eq!(
            serde_json::to_value(GrantLevel::Group).unwrap(),
            json!("group")
        );
    }
}
