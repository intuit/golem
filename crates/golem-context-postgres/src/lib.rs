//! Persist authored prompt layers in PostgreSQL across application restarts.
//!
//! One table keyed by tenant and namespace as well as id, so prompt layers and
//! any later store of authored text share it without seeing each other. A body
//! is stored exactly as given — no trimming, no fence — because a pinned
//! prompt is keyed by the hash of its bytes.

#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![deny(clippy::unwrap_used, clippy::expect_used)]

use golem_core::context::{ContextError, ContextId, ContextMeta, ContextPort, ContextStore};
use golem_core::types::TenantId;
use golem_postgres::Pg;

const SCHEMA: &str = r#"
CREATE TABLE IF NOT EXISTS golem_context (
  tenant      TEXT COLLATE "C" NOT NULL,
  namespace   TEXT COLLATE "C" NOT NULL,
  id          TEXT COLLATE "C" NOT NULL,
  name        TEXT NOT NULL,
  description TEXT NOT NULL DEFAULT '',
  requires    TEXT NOT NULL DEFAULT '[]',
  body        TEXT NOT NULL,
  updated_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
  PRIMARY KEY (tenant, namespace, id)
);
"#;

/// One tenant's namespace of authored context. Clones share one pool.
#[derive(Clone)]
pub struct PostgresContext {
    pg: Pg,
    tenant: String,
    namespace: String,
}

/// Open `tenant`'s `namespace` at a `postgres://` URL, creating the table if
/// needed.
///
/// # Errors
///
/// [`ContextError::Unavailable`] for a URL that is not Postgres (checked
/// before connecting), a server that cannot be reached, or a table that
/// cannot be created.
pub fn open(url: &str, tenant: TenantId, namespace: &str) -> Result<PostgresContext, ContextError> {
    let url = url.trim();
    if !url.starts_with("postgres") {
        return Err(ContextError::Unavailable("not a postgres dsn".to_string()));
    }
    let pg = Pg::connect(url).map_err(ContextError::Unavailable)?;
    pg.ensure_schema(SCHEMA)
        .map_err(ContextError::Unavailable)?;
    Ok(PostgresContext {
        pg,
        tenant: format!("{:032x}", tenant.raw()),
        namespace: namespace.to_string(),
    })
}

fn unavailable<E: std::fmt::Display>(e: E) -> ContextError {
    ContextError::Unavailable(e.to_string())
}

impl ContextPort for PostgresContext {
    fn list(&self) -> Result<Vec<ContextMeta>, ContextError> {
        self.pg.admit().map_err(ContextError::Unavailable)?;
        let rows = self
            .pg
            .block_on(
                sqlx::query_as::<_, (String, String, String, String)>(
                    "SELECT id, name, description, requires FROM golem_context
                     WHERE tenant = $1 AND namespace = $2 ORDER BY id",
                )
                .bind(&self.tenant)
                .bind(&self.namespace)
                .fetch_all(self.pg.pool()),
            )
            .map_err(unavailable)?;
        rows.into_iter()
            .map(|(id, name, description, requires)| {
                Ok(ContextMeta {
                    id: ContextId::new(id),
                    name,
                    description,
                    requires: serde_json::from_str(&requires).map_err(unavailable)?,
                })
            })
            .collect()
    }

    fn get(&self, id: &ContextId) -> Result<String, ContextError> {
        self.pg.admit().map_err(ContextError::Unavailable)?;
        self.pg
            .block_on(
                sqlx::query_scalar::<_, String>(
                    "SELECT body FROM golem_context WHERE tenant = $1 AND namespace = $2 AND id = $3",
                )
                .bind(&self.tenant)
                .bind(&self.namespace)
                .bind(id.as_str())
                .fetch_optional(self.pg.pool()),
            )
            .map_err(unavailable)?
            .ok_or_else(|| ContextError::NotFound(id.clone()))
    }
}

impl ContextStore for PostgresContext {
    /// Replaces the body and leaves existing metadata alone. An id never
    /// stored before is named by its id, as `MemoryContext` names one.
    fn put(&self, id: &ContextId, body: &str) -> Result<(), ContextError> {
        self.pg.admit().map_err(ContextError::Unavailable)?;
        self.pg
            .block_on(
                sqlx::query(
                    "INSERT INTO golem_context (tenant, namespace, id, name, body)
                     VALUES ($1, $2, $3, $3, $4)
                     ON CONFLICT (tenant, namespace, id)
                     DO UPDATE SET body = excluded.body, updated_at = now()",
                )
                .bind(&self.tenant)
                .bind(&self.namespace)
                .bind(id.as_str())
                .bind(body)
                .execute(self.pg.pool()),
            )
            .map(|_| ())
            .map_err(unavailable)
    }
}
