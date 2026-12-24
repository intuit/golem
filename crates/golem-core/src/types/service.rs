//! Named long-lived services a sandbox may supervise.
//!
//! Closed on purpose. A free-form command string would hand the model an
//! arbitrary shell through a capability that is supposed to name one thing.

use serde::{Deserialize, Serialize};

/// Which long-lived service to supervise.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ServiceId {
    /// The session's preview origin. The adapter decides the program.
    DevServer,
}

/// URL scheme. Adapters pick this; transports must not guess.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Scheme {
    /// `http://`
    Http,
    /// `https://`
    Https,
}

/// Where a service is reachable.
///
/// Typed rather than a string so a microVM adapter can return a proxied
/// address without changing the protocol that announces previews.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Endpoint {
    /// Scheme the adapter chose.
    pub scheme: Scheme,
    /// Host the adapter chose.
    pub host: String,
    /// Listening port.
    pub port: u16,
    /// Path on that origin, starting with `/`, when the service is not at
    /// the root. For example, `/preview/{app}/`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
}

impl Endpoint {
    /// Return `scheme://host:port`, then the path when there is one.
    #[must_use]
    pub fn url(&self) -> String {
        let scheme = match self.scheme {
            Scheme::Http => "http",
            Scheme::Https => "https",
        };
        format!(
            "{scheme}://{}:{}{}",
            self.host,
            self.port,
            self.path.as_deref().unwrap_or("")
        )
    }
}

/// What is true of a service now.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum ServiceStatus {
    /// Booting.
    Starting,
    /// Accepting connections at `endpoint`.
    Ready {
        /// Where to load the preview from.
        endpoint: Endpoint,
    },
    /// The preview endpoint is known, but no source revision exists yet.
    AwaitingSource {
        /// Where the preview will be available after the first valid revision.
        endpoint: Endpoint,
    },
    /// Would not start, or died.
    Failed(String),
    /// This adapter started it and has now stopped it.
    Stopped,
    /// This adapter has no box for this session.
    Unknown,
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn an_endpoint_assembles_one_url() {
        let ep = Endpoint {
            scheme: Scheme::Http,
            host: "127.0.0.1".into(),
            port: 5173,
            path: None,
        };
        assert_eq!(ep.url(), "http://127.0.0.1:5173");
        let json = serde_json::to_string(&ep).unwrap();
        assert_eq!(serde_json::from_str::<Endpoint>(&json).unwrap(), ep);
    }

    #[test]
    fn a_path_is_appended_and_an_endpoint_without_one_reads_as_before() {
        let ep = Endpoint {
            scheme: Scheme::Http,
            host: "localhost".into(),
            port: 3100,
            path: Some("/preview/shop/".into()),
        };
        assert_eq!(ep.url(), "http://localhost:3100/preview/shop/");
        let json = serde_json::to_string(&ep).unwrap();
        assert_eq!(serde_json::from_str::<Endpoint>(&json).unwrap(), ep);

        let old: Endpoint =
            serde_json::from_str(r#"{"scheme":"http","host":"127.0.0.1","port":5173}"#).unwrap();
        assert_eq!(old.path, None);
        assert_eq!(old.url(), "http://127.0.0.1:5173");
        assert!(!serde_json::to_string(&old).unwrap().contains("path"));
    }

    #[test]
    fn ready_and_unknown_are_distinct() {
        assert_ne!(ServiceStatus::Stopped, ServiceStatus::Unknown);
        assert!(matches!(ServiceStatus::Starting, ServiceStatus::Starting));
    }
}
