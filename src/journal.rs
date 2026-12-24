//! Selecting a journal adapter, which is the composition root's job.
//!
//! [`AnyJournal`] names every adapter, so whichever module holds it depends on
//! every one of them — and a `rusqlite` dependency would ride into the log
//! itself. `golem-journal` therefore defines the port and the in-process
//! double; the storage adapters are separate crates; and the dispatch that has
//! to know about all of them lives here, above both.
//!
//! Everything in `golem-journal` is re-exported, so this module is the whole
//! journal surface from the root's point of view.

pub use golem_core::journal::*;
pub use golem_journal_dynamodb::DynamoJournal;
pub use golem_journal_postgres::PostgresJournal;
pub use golem_journal_sqlite::{Durability, SqliteJournal};

use golem_core::types::*;

/// Open a DynamoDB-backed journal, with S3 for what an item cannot hold.
///
/// # Errors
///
/// [`JournalError::Unavailable`] for a DSN that is not `dynamodb://`, and
/// [`JournalError::Backend`] for a malformed one or if the table or bucket
/// cannot be reached.
pub fn dynamodb(url: &str) -> Result<DynamoJournal, JournalError> {
    golem_journal_dynamodb::open(url)
}

/// Open a Postgres-backed journal, creating the schema if needed.
///
/// # Errors
///
/// [`JournalError::Unavailable`] for a DSN that is not a Postgres URL, and
/// [`JournalError::Backend`] if the server cannot be reached or migrated.
pub fn postgres(url: &str) -> Result<PostgresJournal, JournalError> {
    golem_journal_postgres::open(url)
}

/// Open a SQLite-backed journal, creating the schema if needed.
///
/// # Errors
///
/// Returns [`JournalError::Backend`] if the file cannot be opened or migrated.
pub fn sqlite(url: &str) -> Result<SqliteJournal, JournalError> {
    golem_journal_sqlite::open(url)
}

/// Open a SQLite-backed journal at a chosen durability.
///
/// Separate from [`open`] rather than a parameter on it: a `Durability` is a
/// SQLite pragma, and [`Dsn`] — which is what `open` dispatches on — lives in
/// `golem-core`'s types, where a journal mode has no business being.
///
/// # Errors
///
/// Returns [`JournalError::Backend`] if the file cannot be opened or migrated.
pub fn sqlite_tuned(url: &str, durability: Durability) -> Result<SqliteJournal, JournalError> {
    golem_journal_sqlite::open_tuned(url, durability)
}

/// Open whichever journal the DSN names.
///
/// `memory:` or an empty string gives [`MemoryJournal`], a `postgres` prefix
/// gives [`PostgresJournal`], `dynamodb://` gives [`DynamoJournal`], and
/// anything else is treated as a SQLite path.
/// This is the function a composition root should call, so the backing store
/// is configuration rather than a code change.
///
/// # Errors
///
/// Propagates the chosen adapter's open error.
pub fn open(url: &str) -> Result<AnyJournal, JournalError> {
    open_tuned(url, Durability::Default)
}

/// [`open`], with a SQLite journal opened at `durability`.
///
/// The other adapters have no journal mode, so they ignore it.
///
/// # Errors
///
/// Propagates the chosen adapter's open error, including SQLite declining
/// the journal mode `durability` asks for.
pub fn open_tuned(url: &str, durability: Durability) -> Result<AnyJournal, JournalError> {
    match Dsn::parse(url) {
        Dsn::Memory => Ok(AnyJournal::Memory(MemoryJournal::new())),
        Dsn::Remote(url) if url.starts_with("dynamodb://") => {
            dynamodb(&url).map(AnyJournal::DynamoDb)
        }
        Dsn::Remote(url) => postgres(&url).map(AnyJournal::Postgres),
        Dsn::SqliteMemory | Dsn::SqliteFile(_) => {
            sqlite_tuned(url.trim(), durability).map(AnyJournal::Sqlite)
        }
    }
}

/// A journal chosen at runtime, dispatching to whichever adapter [`open`] built.
///
/// Lets a composition root be generic over the backing store without making
/// every downstream type generic.
#[derive(Clone)]
pub enum AnyJournal {
    /// See [`MemoryJournal`].
    Memory(MemoryJournal),
    /// See [`SqliteJournal`].
    Sqlite(SqliteJournal),
    /// See [`PostgresJournal`].
    Postgres(PostgresJournal),
    /// See [`DynamoJournal`].
    DynamoDb(DynamoJournal),
}

impl JournalPort for AnyJournal {
    fn append(&self, writer: &FencedWriter, event: JournalEvent) -> Result<Seq, JournalError> {
        match self {
            Self::Memory(j) => j.append(writer, event),
            Self::Sqlite(j) => j.append(writer, event),
            Self::Postgres(j) => j.append(writer, event),
            Self::DynamoDb(j) => j.append(writer, event),
        }
    }
    fn append_input(&self, event: JournalEvent) -> Result<Seq, JournalError> {
        match self {
            Self::Memory(j) => j.append_input(event),
            Self::Sqlite(j) => j.append_input(event),
            Self::Postgres(j) => j.append_input(event),
            Self::DynamoDb(j) => j.append_input(event),
        }
    }
    fn load(&self, key: SessionKey) -> Result<Vec<DecodedEvent>, JournalError> {
        match self {
            Self::Memory(j) => j.load(key),
            Self::Sqlite(j) => j.load(key),
            Self::Postgres(j) => j.load(key),
            Self::DynamoDb(j) => j.load(key),
        }
    }
    fn load_from_checkpoint(&self, key: SessionKey) -> Result<CheckpointLoad, JournalError> {
        match self {
            Self::Memory(j) => j.load_from_checkpoint(key),
            Self::Sqlite(j) => j.load_from_checkpoint(key),
            Self::Postgres(j) => j.load_from_checkpoint(key),
            Self::DynamoDb(j) => j.load_from_checkpoint(key),
        }
    }
    fn fork_prefix(
        &self,
        parent: SessionKey,
        at: Seq,
        child: SessionKey,
    ) -> Result<CowHandle, JournalError> {
        match self {
            Self::Memory(j) => j.fork_prefix(parent, at, child),
            Self::Sqlite(j) => j.fork_prefix(parent, at, child),
            Self::Postgres(j) => j.fork_prefix(parent, at, child),
            Self::DynamoDb(j) => j.fork_prefix(parent, at, child),
        }
    }
    fn export_prefix(&self, key: SessionKey, at: Seq) -> Result<Vec<u8>, JournalError> {
        match self {
            Self::Memory(j) => j.export_prefix(key, at),
            Self::Sqlite(j) => j.export_prefix(key, at),
            Self::Postgres(j) => j.export_prefix(key, at),
            Self::DynamoDb(j) => j.export_prefix(key, at),
        }
    }
    fn store_sensitive(&self, subject: SubjectId, bytes: &[u8]) -> Result<DataRef, JournalError> {
        match self {
            Self::Memory(j) => j.store_sensitive(subject, bytes),
            Self::Sqlite(j) => j.store_sensitive(subject, bytes),
            Self::Postgres(j) => j.store_sensitive(subject, bytes),
            Self::DynamoDb(j) => j.store_sensitive(subject, bytes),
        }
    }
    fn get_ref(&self, r: &DataRef) -> Payload {
        match self {
            Self::Memory(j) => j.get_ref(r),
            Self::Sqlite(j) => j.get_ref(r),
            Self::Postgres(j) => j.get_ref(r),
            Self::DynamoDb(j) => j.get_ref(r),
        }
    }
    fn shred_subject(&self, subject: SubjectId) -> Result<(), JournalError> {
        match self {
            Self::Memory(j) => j.shred_subject(subject),
            Self::Sqlite(j) => j.shred_subject(subject),
            Self::Postgres(j) => j.shred_subject(subject),
            Self::DynamoDb(j) => j.shred_subject(subject),
        }
    }
    fn pending_deliveries(&self) -> Vec<DeliveryObligation> {
        match self {
            Self::Memory(j) => j.pending_deliveries(),
            Self::Sqlite(j) => j.pending_deliveries(),
            Self::Postgres(j) => j.pending_deliveries(),
            Self::DynamoDb(j) => j.pending_deliveries(),
        }
    }
    fn ack_delivery(&self, event_id: EventId, result: DeliveryResult) -> Result<(), JournalError> {
        match self {
            Self::Memory(j) => j.ack_delivery(event_id, result),
            Self::Sqlite(j) => j.ack_delivery(event_id, result),
            Self::Postgres(j) => j.ack_delivery(event_id, result),
            Self::DynamoDb(j) => j.ack_delivery(event_id, result),
        }
    }
    fn list_keys(&self) -> Result<Vec<SessionKey>, JournalError> {
        match self {
            Self::Memory(j) => j.list_keys(),
            Self::Sqlite(j) => j.list_keys(),
            Self::Postgres(j) => j.list_keys(),
            Self::DynamoDb(j) => j.list_keys(),
        }
    }
    fn list_keys_page(
        &self,
        after: Option<SessionKey>,
        limit: usize,
    ) -> Result<Vec<SessionKey>, JournalError> {
        match self {
            Self::Memory(j) => j.list_keys_page(after, limit),
            Self::Sqlite(j) => j.list_keys_page(after, limit),
            Self::Postgres(j) => j.list_keys_page(after, limit),
            Self::DynamoDb(j) => j.list_keys_page(after, limit),
        }
    }
    fn load_page(
        &self,
        key: SessionKey,
        offset: usize,
        limit: usize,
    ) -> Result<Vec<DecodedEvent>, JournalError> {
        match self {
            Self::Memory(j) => j.load_page(key, offset, limit),
            Self::Sqlite(j) => j.load_page(key, offset, limit),
            Self::Postgres(j) => j.load_page(key, offset, limit),
            Self::DynamoDb(j) => j.load_page(key, offset, limit),
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use golem_core::journal::conformance;

    use super::{open, open_tuned, sqlite, AnyJournal, Durability, JournalError};

    /// A file opened in WAL keeps a `-wal` log beside it; one opened at the
    /// default does not.
    #[test]
    fn durability_reaches_a_sqlite_file() {
        let dir = tempfile::tempdir().unwrap();
        for (name, durability, logged) in [
            ("rollback.db", Durability::Default, false),
            ("wal.db", Durability::Wal, true),
        ] {
            let path = dir.path().join(name);
            let journal = open_tuned(path.to_str().unwrap(), durability).unwrap();
            assert!(matches!(journal, AnyJournal::Sqlite(_)));
            let wal = path.with_file_name(format!("{name}-wal"));
            assert_eq!(wal.exists(), logged, "{name}");
        }
        assert!(matches!(
            open_tuned("memory:", Durability::Wal).unwrap(),
            AnyJournal::Memory(_)
        ));
    }

    /// The DSN decides the adapter, so the backing store is configuration.
    #[test]
    fn a_dsn_selects_its_adapter() {
        assert!(matches!(open("memory:").unwrap(), AnyJournal::Memory(_)));
        assert!(matches!(open("memory").unwrap(), AnyJournal::Memory(_)));
        assert!(matches!(open("").unwrap(), AnyJournal::Memory(_)));
        assert!(matches!(
            open("sqlite::memory:").unwrap(),
            AnyJournal::Sqlite(_)
        ));
        assert!(
            open("mysql://local/golem").is_err(),
            "a server that is not Postgres is refused without connecting"
        );
        // Only the Postgres adapter parses the URL and rejects the port;
        // SQLite would have read it as a path, and memory would have opened.
        assert!(matches!(
            open("postgres://golem@127.0.0.1:port/golem"),
            Err(JournalError::Backend(e)) if e.starts_with("postgres dsn")
        ));
        assert!(matches!(
            open("dynamodb://golem"),
            Err(JournalError::Backend(e)) if e.starts_with("dynamodb dsn")
        ));
        assert!(sqlite("sqlite:").is_err());
    }

    /// Dispatch must forward every method in the journal contract.
    ///
    /// Held to the port's own conformance suite rather than a hand-written
    /// check, so a variant that forwarded to the wrong arm fails here.
    #[test]
    fn any_journal_forwards_the_whole_contract() {
        conformance::suite(&AnyJournal::Memory(
            golem_core::journal::MemoryJournal::new(),
        ));
        conformance::suite(&AnyJournal::Sqlite(sqlite("sqlite::memory:").unwrap()));
    }
}
