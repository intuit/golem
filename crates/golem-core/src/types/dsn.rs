//! One reading of a database DSN.
//!
//! Six places used to answer "is this in-memory, a sqlite file, or a server?"
//! and they answered differently. The journal and the knowledge store accepted
//! only the two canonical in-memory spellings; the debug reader and the two
//! sidecar writers treated any DSN *containing* `:memory:` as in-memory; and
//! `Knowledge::open` checked for neither `postgres` nor an empty path, so a
//! `postgres://` URL went to `Connection::open` and was read as a filesystem
//! path.
//!
//! Disagreement about what a DSN means is not a style problem. A store that
//! reads `postgres://` as a file writes to the wrong place, and a store that
//! reads a file as in-memory loses the data it was asked to keep. So there is
//! one answer here, and callers match on it.

use std::fmt;

/// What a DSN points at.
///
/// [`Dsn::Memory`] and [`Dsn::SqliteMemory`] are both ephemeral but they are
/// not the same backend: the first means no database at all, the second is
/// sqlite's own in-memory database. The journal keeps that distinction and so
/// does this type.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Dsn {
    /// No database. Empty, `memory`, or `memory:…`.
    Memory,
    /// Sqlite's in-memory database: `sqlite::memory:` or `sqlite://:memory:`.
    SqliteMemory,
    /// A sqlite file at this path, with any `sqlite:` prefix stripped.
    SqliteFile(String),
    /// A server — `postgres://…`, `dynamodb://…` and anything else
    /// scheme-like. Carried whole, because a URL is not a path and must not be
    /// opened as one.
    Remote(String),
}

impl Dsn {
    /// Read a DSN. Never fails: an unrecognized string is a sqlite path,
    /// which is what every caller in this workspace already assumed.
    pub fn parse(raw: &str) -> Self {
        let raw = raw.trim();
        if raw.is_empty() || raw == "memory" || raw.starts_with("memory:") {
            return Self::Memory;
        }
        if raw.starts_with("postgres") || raw.starts_with("mysql") || raw.starts_with("dynamodb://")
        {
            return Self::Remote(raw.to_string());
        }
        if raw == "sqlite::memory:" || raw == "sqlite://:memory:" || raw == ":memory:" {
            return Self::SqliteMemory;
        }
        let path = raw
            .strip_prefix("sqlite://")
            .or_else(|| raw.strip_prefix("sqlite:"))
            .unwrap_or(raw);
        if path.is_empty() {
            return Self::Memory;
        }
        Self::SqliteFile(path.to_string())
    }

    /// Whether nothing survives the process.
    ///
    /// True for both memory forms. Callers that persist a file beside the
    /// database check this rather than re-sniffing the string.
    pub fn is_ephemeral(&self) -> bool {
        matches!(self, Self::Memory | Self::SqliteMemory)
    }

    /// The sqlite file path, if this is one.
    pub fn sqlite_path(&self) -> Option<&str> {
        match self {
            Self::SqliteFile(path) => Some(path),
            _ => None,
        }
    }

    /// A filename for a file kept beside a sqlite database, or `None` when
    /// there is nowhere safe to put one.
    ///
    /// Returns a bare filename, never a path: the directory components of the
    /// DSN are dropped, so a traversal in the DSN cannot steer the write. The
    /// returned bytes are copied one at a time out of an allowlist rather than
    /// sliced from the input, which is what breaks the taint — a `String`
    /// assembled here shares no provenance with the DSN it came from.
    ///
    /// `None` for every non-file DSN, which is why prompt layers and cassettes
    /// do not persist against a server. That is a real limitation and not a
    /// safe default.
    pub fn sidecar(&self, suffix: &str) -> Option<String> {
        let path = self.sqlite_path()?;
        // Dropping the directory would already contain a traversal — the write
        // lands beside the process either way. Refused anyway: a DSN reaching
        // for a parent directory is not a DSN whose sidecar we want to guess
        // a home for.
        if path.contains("..") {
            return None;
        }
        let stem = std::path::Path::new(path).file_name()?.to_str()?;
        if stem.is_empty() {
            return None;
        }
        let mut out = String::with_capacity(stem.len() + suffix.len());
        for c in stem.chars() {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                out.push(c);
            } else {
                return None;
            }
        }
        out.push_str(suffix);
        Some(out)
    }
}

impl fmt::Display for Dsn {
    /// Safe to log: a [`Dsn::Remote`] URL may carry a password, so it is not
    /// printed.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Memory => f.write_str("memory"),
            Self::SqliteMemory => f.write_str("sqlite::memory:"),
            Self::SqliteFile(path) => write!(f, "sqlite:{path}"),
            Self::Remote(_) => f.write_str("<remote>"),
        }
    }
}
