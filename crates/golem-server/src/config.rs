//! Process environment parsing for the golem server.
//!
//! Defaults are chosen so local development can start without every variable set.

/// Infrastructure configuration loaded once at process start.
#[derive(Clone, Debug)]
pub struct Config {
    /// Journal DSN (`memory:`, `sqlite:…`, or `postgres://…`).
    pub database_url: String,
    /// JWT issuer URLs accepted for inbound tokens.
    pub issuers: Vec<String>,
    /// Trust roots for delegated authority.
    pub trust_roots: Vec<String>,
    /// Deployment region stamped on traces and residency checks.
    pub region: String,
    /// HTTP bind address (`host:port`).
    pub bind: String,
}

/// Load [`Config`] from environment variables.
///
/// | Variable | Default when unset |
/// |---|---|
/// | `DATABASE_URL` | `sqlite:golem.db` |
/// | `GOLEM_ISSUERS` | empty (comma-separated) |
/// | `GOLEM_TRUST_ROOTS` | empty (comma-separated) |
/// | `GOLEM_REGION` | `us-west-2` |
/// | `GOLEM_BIND` | `0.0.0.0:8080` |
pub fn from_env() -> anyhow::Result<Config> {
    Ok(Config {
        database_url: std::env::var("DATABASE_URL").unwrap_or_else(|_| "sqlite:golem.db".into()),
        issuers: std::env::var("GOLEM_ISSUERS")
            .unwrap_or_default()
            .split(',')
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect(),
        trust_roots: std::env::var("GOLEM_TRUST_ROOTS")
            .unwrap_or_default()
            .split(',')
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect(),
        region: std::env::var("GOLEM_REGION").unwrap_or_else(|_| "us-west-2".into()),
        bind: std::env::var("GOLEM_BIND").unwrap_or_else(|_| "0.0.0.0:8080".into()),
    })
}
