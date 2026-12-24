-- The Postgres journal's tables. `golem-journal-postgres` applies this on
-- open, under an advisory lock, so it is safe to run from every replica.
--
-- Ids are 16-byte big-endian `bytea`, which sorts the way the u128 does.
-- `epoch`, `seq` and `fence` are u64 in Rust and signed `bigint` here: a value
-- past i64::MAX is stored and compared wrapped, and `body` carries the true
-- one.
CREATE TABLE IF NOT EXISTS golem_journal (
  tenant_id bytea NOT NULL,
  subject_id bytea NOT NULL,
  session_id bytea NOT NULL,
  seq bigint NOT NULL,
  event_id bytea NOT NULL,
  epoch bigint NOT NULL,
  fence bigint,
  kind text NOT NULL,
  -- `text` rather than `jsonb`: jsonb refuses the `\u0000` escape, which user
  -- text can carry, and a log has to store what it was given.
  body text NOT NULL,
  client_msg_id bytea,
  PRIMARY KEY (tenant_id, subject_id, session_id, seq)
);
CREATE UNIQUE INDEX IF NOT EXISTS golem_journal_msg_id
  ON golem_journal (tenant_id, subject_id, session_id, client_msg_id)
  WHERE client_msg_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS golem_journal_terminal
  ON golem_journal (event_id)
  WHERE kind = 'terminal';
CREATE TABLE IF NOT EXISTS golem_lease (
  tenant_id bytea NOT NULL,
  subject_id bytea NOT NULL,
  session_id bytea NOT NULL,
  fence bigint NOT NULL,
  PRIMARY KEY (tenant_id, subject_id, session_id)
);
CREATE TABLE IF NOT EXISTS golem_prefix (
  child_tenant bytea NOT NULL,
  child_subject bytea NOT NULL,
  child_session bytea NOT NULL,
  parent_tenant bytea NOT NULL,
  parent_subject bytea NOT NULL,
  parent_session bytea NOT NULL,
  at_seq bigint NOT NULL,
  segment bigint NOT NULL,
  PRIMARY KEY (child_tenant, child_subject, child_session)
);
CREATE SEQUENCE IF NOT EXISTS golem_segment;
CREATE TABLE IF NOT EXISTS golem_ref (
  subject bytea NOT NULL,
  digest bytea NOT NULL,
  bytes bytea NOT NULL,
  class text NOT NULL,
  PRIMARY KEY (subject, digest)
);
CREATE TABLE IF NOT EXISTS golem_shred (
  subject bytea PRIMARY KEY
);
CREATE TABLE IF NOT EXISTS golem_delivery (
  event_id bytea PRIMARY KEY
);
