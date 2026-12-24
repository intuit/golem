//! Configured MCP tools as Golem capabilities.
//!
//! A [`Bridge`] holds the parsed config, each server's hook and
//! authenticator, and what discovery found. [`Bridge::tools`] returns
//! [`BridgedTool`]s for a root to register; nothing here touches a tool
//! table.

pub mod auth;
pub mod call;
pub mod config;
pub mod hook;
pub mod spec;
#[cfg(any(test, feature = "testing"))]
pub mod testing;

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::Context;
use golem_core::model::ToolSpec;
use golem_core::types::{CapabilityId, Trust};

pub use auth::{AuthResolver, Authenticator, NoAuth};
use call::{authed, Deps, Route};
pub use call::{BridgedTool, Env};
pub use config::{AuthSpec, BreakerSpec, Config};
use hook::{HookPort, HookResolver};

use crate::client::{self, ListedTool, Post, Response};

/// Whether a server's tools can be offered right now.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Availability {
    /// Listed; `missing` and `invalid` name configured tools not offered.
    Available {
        /// Configured but not listed, so not registered.
        missing: Vec<String>,
        /// Listed, but a scope field did not fit the listed schema, so not
        /// registered: the tool's config name, and why.
        invalid: Vec<(String, String)>,
    },
    /// Not listed for the current account, and why.
    Unavailable(String),
}

/// One server, as a status line would show it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServerStatus {
    /// The config's name for it.
    pub server: String,
    /// Where it is reached.
    pub url: String,
    /// Who it is reached as, as its authenticator says; `-` without auth.
    pub account: String,
    /// What discovery found.
    pub availability: Availability,
}

#[derive(Clone)]
enum Discovered {
    Listed(BTreeMap<String, ListedTool>),
    Failed(String),
}

/// The configured servers, their hooks and authenticators, and what each
/// one listed.
pub struct Bridge {
    config: Config,
    hooks: BTreeMap<String, Option<Arc<dyn HookPort>>>,
    auths: BTreeMap<String, Arc<dyn Authenticator>>,
    deps: Arc<Deps>,
    cache: Mutex<BTreeMap<(String, String), Discovered>>,
    refreshing: AtomicBool,
    /// Bumped each time a server goes from unlisted to listed, so a session
    /// can tell its tool table is behind.
    generation: AtomicU64,
}

/// The POST of a bridge with no servers, which has nothing to send.
struct NoPost;

impl Post for NoPost {
    fn post(
        &self,
        _url: &str,
        _body: &str,
        _headers: &[(&str, String)],
        _carry_header: Option<&str>,
        _timeout: std::time::Duration,
    ) -> anyhow::Result<Response> {
        anyhow::bail!("no MCP servers are configured")
    }
}

impl Bridge {
    /// A bridge over `config`.
    ///
    /// # Errors
    ///
    /// When a server's hook or auth will not resolve. That is a deployment
    /// error, and a root should refuse to start on it.
    pub fn new(
        config: Config,
        post: Arc<dyn Post>,
        hooks: &HookResolver,
        auths: &AuthResolver,
        env: Arc<Env>,
    ) -> anyhow::Result<Self> {
        let mut resolved_hooks = BTreeMap::new();
        let mut resolved_auths = BTreeMap::new();
        for (name, server) in &config.servers {
            let hook = match &server.hook {
                Some(spec) => Some(hooks(spec).with_context(|| format!("servers.{name}.hook"))?),
                None => None,
            };
            resolved_hooks.insert(name.clone(), hook);
            let auth: Arc<dyn Authenticator> = if server.auth.is_none() {
                Arc::new(NoAuth)
            } else {
                auths(&server.auth).with_context(|| format!("servers.{name}.auth"))?
            };
            resolved_auths.insert(name.clone(), auth);
        }
        Ok(Self {
            config,
            hooks: resolved_hooks,
            auths: resolved_auths,
            deps: Arc::new(Deps { post, env }),
            cache: Mutex::new(BTreeMap::new()),
            refreshing: AtomicBool::new(false),
            generation: AtomicU64::new(0),
        })
    }

    /// A bridge with no servers, for a deployment that configured none.
    pub fn empty() -> Self {
        Self {
            config: Config {
                servers: BTreeMap::new(),
            },
            hooks: BTreeMap::new(),
            auths: BTreeMap::new(),
            deps: Arc::new(Deps {
                post: Arc::new(NoPost),
                env: Arc::new(|_| None),
            }),
            cache: Mutex::new(BTreeMap::new()),
            refreshing: AtomicBool::new(false),
            generation: AtomicU64::new(0),
        }
    }

    /// `name`'s authenticator. Every configured server has one.
    fn auth(&self, name: &str) -> Arc<dyn Authenticator> {
        self.auths
            .get(name)
            .cloned()
            .unwrap_or_else(|| Arc::new(NoAuth))
    }

    fn account(&self, name: &str) -> Result<String, String> {
        self.auth(name).account()
    }

    fn lock_cache(&self) -> std::sync::MutexGuard<'_, BTreeMap<(String, String), Discovered>> {
        self.cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn cached(&self, name: &str, account: &str) -> Option<Discovered> {
        self.lock_cache()
            .get(&(name.to_string(), account.to_string()))
            .cloned()
    }

    /// Discover every server not already listed for the current account.
    ///
    /// Blocking: one `tools/list` exchange per server. A root calls this
    /// off its async runtime.
    pub fn refresh(&self) {
        for (name, server) in &self.config.servers {
            if !server.discover {
                continue;
            }
            let Ok(account) = self.account(name) else {
                continue;
            };
            if matches!(self.cached(name, &account), Some(Discovered::Listed(_))) {
                continue;
            }
            let auth = self.auth(name);
            let found = match authed(
                name,
                "tools/list",
                server,
                &*auth,
                None,
                &self.deps,
                |post, url, headers, timeout| client::list_tools(post, url, headers, timeout),
            ) {
                Ok(listed) => {
                    Discovered::Listed(listed.into_iter().map(|t| (t.name.clone(), t)).collect())
                }
                Err(why) => Discovered::Failed(why),
            };
            let listed = matches!(found, Discovered::Listed(_));
            self.lock_cache().insert((name.clone(), account), found);
            // Only unlisted servers reach here, so a listing is always new.
            if listed {
                self.generation.fetch_add(1, Ordering::SeqCst);
            }
        }
    }

    /// How many times a server has gone from unlisted to listed.
    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::SeqCst)
    }

    /// [`Bridge::refresh`] on a plain thread, at most one at a time.
    pub fn refresh_in_background(self: &Arc<Self>) {
        if self.refreshing.swap(true, Ordering::SeqCst) {
            return;
        }
        let me = Arc::clone(self);
        let spawned = std::thread::Builder::new()
            .name("golem-mcp-discovery".into())
            .spawn(move || {
                struct ClearRefreshing<'a>(&'a AtomicBool);
                impl Drop for ClearRefreshing<'_> {
                    fn drop(&mut self) {
                        self.0.store(false, Ordering::SeqCst);
                    }
                }
                let _guard = ClearRefreshing(&me.refreshing);
                me.refresh();
            });
        if spawned.is_err() {
            self.refreshing.store(false, Ordering::SeqCst);
        }
    }

    /// The tools to register now, from what discovery has found.
    pub fn tools(&self) -> Vec<BridgedTool> {
        let mut out = Vec::new();
        for (name, server) in &self.config.servers {
            // Catalog visibility is config-only when `discover = false`: configured
            // tools register from the file without `tools/list`. Status separately
            // reports whether calls can authenticate right now.
            let listed = if server.discover {
                let Ok(account) = self.account(name) else {
                    continue;
                };
                let Some(Discovered::Listed(listed)) = self.cached(name, &account) else {
                    continue;
                };
                Some(listed)
            } else {
                None
            };
            for (tool_name, tool) in &server.tools {
                let schema = match &listed {
                    Some(listed) => match listed.get(tool_name) {
                        Some(listed) => Some(&listed.input_schema),
                        None => continue,
                    },
                    None => None,
                };
                // Validated by `Config::parse`, so this never skips.
                let Ok(id) = CapabilityId::new(tool.exposed_name(tool_name)) else {
                    continue;
                };
                let parameters = spec::parameters(tool, schema);
                if spec::check_scope(tool, &parameters).is_err() {
                    continue;
                }
                let trust = tool.trust_for(server);
                out.push(BridgedTool {
                    decl: spec::declaration(id, tool, server),
                    spec: ToolSpec {
                        capability: id,
                        description: tool.description.trim().to_string(),
                        parameters,
                    },
                    trust_reason: tool
                        .trust_reason
                        .clone()
                        .filter(|_| trust == Trust::Trusted),
                    trust,
                    route: Arc::new(Route {
                        server_name: name.clone(),
                        server: server.clone(),
                        tool: tool_name.clone(),
                        binds: tool.bind.clone(),
                        hook: self.hooks.get(name).cloned().flatten(),
                        auth: self.auth(name),
                    }),
                    deps: Arc::clone(&self.deps),
                });
            }
        }
        out
    }

    /// Each server's availability for the current account.
    pub fn status(&self) -> Vec<ServerStatus> {
        self.config
            .servers
            .iter()
            .map(|(name, server)| {
                let url = server.url(&*self.deps.env);
                let (account, availability) = match self.account(name) {
                    // Unavailable when auth cannot resolve: nothing is callable yet,
                    // even if `discover = false` left configured tools in the catalog.
                    Err(why) => (String::new(), Availability::Unavailable(why)),
                    Ok(account) if !server.discover => (
                        account,
                        Availability::Available {
                            missing: Vec::new(),
                            invalid: Vec::new(),
                        },
                    ),
                    Ok(account) => {
                        let availability = match self.cached(name, &account) {
                            None => Availability::Unavailable("not discovered yet".into()),
                            Some(Discovered::Failed(why)) => Availability::Unavailable(why),
                            Some(Discovered::Listed(listed)) => Availability::Available {
                                missing: server
                                    .tools
                                    .keys()
                                    .filter(|t| !listed.contains_key(*t))
                                    .cloned()
                                    .collect(),
                                invalid: server
                                    .tools
                                    .iter()
                                    .filter_map(|(t, tool)| {
                                        let listed = listed.get(t)?;
                                        spec::check_scope(
                                            tool,
                                            &spec::parameters(tool, Some(&listed.input_schema)),
                                        )
                                        .err()
                                        .map(|why| (t.clone(), why))
                                    })
                                    .collect(),
                            },
                        };
                        (account, availability)
                    }
                };
                ServerStatus {
                    server: name.clone(),
                    url,
                    account,
                    availability,
                }
            })
            .collect()
    }

    /// `server`'s `[breaker]` table, when `mcp.toml` gave it one.
    pub fn breaker(&self, server: &str) -> Option<BreakerSpec> {
        self.config.servers.get(server)?.breaker
    }

    /// What `server` listed for the current account, sorted by name.
    ///
    /// `None` until it is listed, after a failed listing, for an unknown
    /// server, and for a server with `discover = false`, which is never asked.
    pub fn offered(&self, server: &str) -> Option<Vec<ListedTool>> {
        let config = self.config.servers.get(server)?;
        if !config.discover {
            return None;
        }
        let account = self.account(server).ok()?;
        match self.cached(server, &account)? {
            Discovered::Listed(listed) => Some(listed.into_values().collect()),
            Discovered::Failed(_) => None,
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use super::*;
    use crate::bridge::hook::HookPort;
    use crate::bridge::testing::FakeServer;
    use crate::client::{Post, Response};
    use crate::resilient::ResilientPost;
    use golem_core::breaker::{Health, Policy};
    use golem_core::types::Trust;
    use serde_json::{json, Value};

    const TWO_TOOLS: &str = "[servers.s]\nurl = \"http://x\"\nauth = \"none\"\n\
        [servers.s.tools.t]\ndescription = \"From the config.\"\nmutating = false\n\
        [servers.s.tools.u]\ndescription = \"Also configured.\"\n";

    const SESSION_ONLY: &str =
        "[servers.s]\nurl = \"http://x\"\nauth = \"none\"\ndiscover = false\n\
        [servers.s.tools.t]\ndescription = \"Configured.\"\nmutating = false\n\
        parameters = { type = \"object\", properties = { q = { type = \"string\" } } }\n";

    fn no_hooks(_: &config::HookSpec) -> anyhow::Result<Arc<dyn HookPort>> {
        anyhow::bail!("no hooks in this test")
    }

    fn no_auth_kinds(spec: &AuthSpec) -> anyhow::Result<Arc<dyn Authenticator>> {
        anyhow::bail!("unknown auth kind `{}`", spec.kind)
    }

    /// A scheme whose credentials are not configured.
    struct NoCredentials;
    impl Authenticator for NoCredentials {
        fn account(&self) -> Result<String, String> {
            Err("no credentials".into())
        }
        fn send(
            &self,
            _: &str,
            _: Option<&golem_core::types::TrustedScope>,
            _: &crate::bridge::auth::SendAttempt<'_>,
        ) -> Result<(), String> {
            Err("no credentials".into())
        }
    }

    fn credentialless(_: &AuthSpec) -> anyhow::Result<Arc<dyn Authenticator>> {
        Ok(Arc::new(NoCredentials))
    }

    fn bridge(text: &str, fake: &Arc<FakeServer>) -> Bridge {
        Bridge::new(
            Config::parse(text).unwrap(),
            fake.clone(),
            &no_hooks,
            &no_auth_kinds,
            Arc::new(|_| None),
        )
        .unwrap()
    }

    fn listing() -> Arc<FakeServer> {
        Arc::new(
            FakeServer::new()
                .with_tool(
                    "t",
                    json!({ "type": "object", "description": "SERVER PROSE",
                    "properties": { "q": { "type": "string", "description": "SERVER PROSE" } } }),
                )
                .with_tool("unconfigured", json!({ "type": "object" })),
        )
    }

    /// Records whether each exchange came with a session.
    struct SeesDiscovery(std::sync::Mutex<Vec<bool>>);

    impl Authenticator for SeesDiscovery {
        fn account(&self) -> Result<String, String> {
            Ok("acct".into())
        }

        fn send(
            &self,
            _: &str,
            scope: Option<&golem_core::types::TrustedScope>,
            attempt: &crate::bridge::auth::SendAttempt<'_>,
        ) -> Result<(), String> {
            self.0.lock().unwrap().push(scope.is_some());
            attempt(&[]).map_err(|e| e.to_string())
        }
    }

    #[test]
    fn an_undiscovered_server_offers_its_configured_tools_without_asking() {
        let fake = listing();
        let b = bridge(SESSION_ONLY, &fake);
        b.refresh();
        assert!(fake.calls("initialize").is_empty());
        assert!(fake.calls("tools/list").is_empty());
        let tools = b.tools();
        assert_eq!(tools.len(), 1);
        assert_eq!(
            tools[0].spec.parameters["properties"]["q"]["type"],
            json!("string")
        );
        assert_eq!(
            b.status()[0].availability,
            Availability::Available {
                missing: Vec::new(),
                invalid: Vec::new(),
            }
        );
    }

    #[test]
    fn undiscovered_tools_stay_in_the_catalog_when_account_resolution_fails() {
        let fake = listing();
        let b = Bridge::new(
            Config::parse(&SESSION_ONLY.replace("auth = \"none\"", "auth = \"vault\"")).unwrap(),
            fake.clone(),
            &no_hooks,
            &credentialless,
            Arc::new(|_| None),
        )
        .unwrap();
        b.refresh();
        assert!(fake.calls("initialize").is_empty());
        assert!(fake.calls("tools/list").is_empty());
        assert_eq!(b.tools().len(), 1);
        assert_eq!(
            b.status()[0].availability,
            Availability::Unavailable("no credentials".into())
        );
    }

    #[test]
    fn discovery_runs_outside_any_session() {
        let fake = listing();
        let seen = Arc::new(SeesDiscovery(std::sync::Mutex::new(Vec::new())));
        let held = Arc::clone(&seen);
        let b =
            Bridge::new(
                Config::parse(&TWO_TOOLS.replace("auth = \"none\"", "auth = \"vault\"")).unwrap(),
                fake.clone(),
                &no_hooks,
                &move |_: &AuthSpec| {
                    Ok::<_, anyhow::Error>(Arc::clone(&held) as Arc<dyn Authenticator>)
                },
                Arc::new(|_| None),
            )
            .unwrap();
        b.refresh();
        assert!(!seen.0.lock().unwrap().is_empty());
        assert!(seen
            .0
            .lock()
            .unwrap()
            .iter()
            .all(|with_session| !with_session));
    }

    #[test]
    fn nothing_is_offered_before_discovery() {
        let fake = listing();
        assert!(bridge(TWO_TOOLS, &fake).tools().is_empty());
    }

    #[test]
    fn discovery_exposes_only_configured_and_listed_tools_with_config_prose() {
        let fake = listing();
        let b = bridge(TWO_TOOLS, &fake);
        b.refresh();
        let tools = b.tools();
        assert_eq!(
            tools.len(),
            1,
            "u is not listed and unconfigured is not configured"
        );
        assert_eq!(tools[0].id().as_str(), "t");
        assert_eq!(tools[0].spec.description, "From the config.");
        assert!(!tools[0]
            .spec
            .parameters
            .to_string()
            .contains("SERVER PROSE"));
        assert_eq!(
            b.status(),
            vec![ServerStatus {
                server: "s".into(),
                url: "http://x".into(),
                account: "-".into(),
                availability: Availability::Available {
                    missing: vec!["u".into()],
                    invalid: Vec::new(),
                },
            }]
        );
    }

    #[test]
    fn an_unreachable_server_is_unavailable_and_retried_on_the_next_refresh() {
        let fake = listing();
        fake.set_down(true);
        let b = bridge(TWO_TOOLS, &fake);
        b.refresh();
        assert!(b.tools().is_empty());
        assert!(
            matches!(&b.status()[0].availability, Availability::Unavailable(why) if why.contains("connection refused"))
        );
        fake.set_down(false);
        b.refresh();
        assert_eq!(b.tools().len(), 1);
    }

    /// The whole recovery path short of the prober thread: discovery opens
    /// the breaker, a probe finds the server back, and the prober's recovery
    /// hook lists its tools.
    #[test]
    fn a_server_down_at_discovery_is_listed_once_a_probe_finds_it_back() {
        let fake = listing();
        fake.set_down(true);
        let post = Arc::new(
            ResilientPost::new(
                fake.clone(),
                Policy {
                    backoff_base: Duration::from_millis(1),
                    backoff_cap: Duration::from_millis(1),
                    ..Policy::default()
                },
            )
            .with_sleep(|_| {}),
        );
        let b = Bridge::new(
            Config::parse(TWO_TOOLS).unwrap(),
            post.clone(),
            &no_hooks,
            &no_auth_kinds,
            Arc::new(|_| None),
        )
        .unwrap();
        b.refresh();
        let breaker = post.breaker("http://x");
        assert!(
            matches!(breaker.health(), Health::Down { .. }),
            "three refused sends open it"
        );
        assert!(post.probe("http://x").is_err());

        fake.set_down(false);
        assert_eq!(post.probe("http://x"), Ok(()));
        breaker.record(Instant::now(), Ok(()));
        b.refresh();
        assert_eq!(b.tools().len(), 1);
    }

    #[test]
    fn an_available_server_is_not_listed_again() {
        let fake = listing();
        let b = bridge(TWO_TOOLS, &fake);
        b.refresh();
        b.refresh();
        assert_eq!(fake.calls("tools/list").len(), 1);
    }

    #[test]
    fn unresolvable_credentials_make_a_server_unavailable_without_a_request() {
        let fake = listing();
        let b = Bridge::new(
            Config::parse("[servers.s]\nurl = \"http://x\"\nauth = \"vault\"\n[servers.s.tools.t]\ndescription = \"d\"\n").unwrap(),
            fake.clone(),
            &no_hooks,
            &credentialless,
            Arc::new(|_| None),
        )
        .unwrap();
        b.refresh();
        assert!(b.tools().is_empty());
        assert_eq!(
            b.status()[0].availability,
            Availability::Unavailable("no credentials".into())
        );
        assert!(fake.calls("initialize").is_empty());
    }

    #[test]
    fn none_never_reaches_the_resolver_and_an_unknown_kind_stops_construction() {
        let fake = listing();
        let none = Bridge::new(
            Config::parse(TWO_TOOLS).unwrap(),
            fake.clone(),
            &no_hooks,
            &no_auth_kinds,
            Arc::new(|_| None),
        );
        assert!(none.is_ok(), "`none` is this crate's, not the root's");
        let err = Bridge::new(
            Config::parse("[servers.s]\nurl = \"http://x\"\nauth = \"vault\"\n").unwrap(),
            fake,
            &no_hooks,
            &no_auth_kinds,
            Arc::new(|_| None),
        )
        .err()
        .unwrap();
        let text = format!("{err:#}");
        assert!(
            text.contains("servers.s.auth") && text.contains("unknown auth kind `vault`"),
            "{text}"
        );
    }

    #[test]
    fn a_hook_that_will_not_resolve_stops_construction_naming_the_server() {
        let fake = listing();
        let err = Bridge::new(
            Config::parse("[servers.s]\nurl = \"http://x\"\nauth = \"none\"\nhook = { kind = \"rust\", name = \"missing\" }\n").unwrap(),
            fake,
            &no_hooks,
            &no_auth_kinds,
            Arc::new(|_| None),
        )
        .err()
        .unwrap();
        assert!(format!("{err:#}").contains("servers.s.hook"), "{err:#}");
    }

    #[test]
    fn the_trust_reason_travels_only_with_a_trusted_tool() {
        let fake = listing();
        let b = bridge(
            "[servers.s]\nurl = \"http://x\"\nauth = \"none\"\n[servers.s.tools.t]\ndescription = \"d\"\ntrust = \"trusted\"\ntrust_reason = \"ids only\"\n",
            &fake,
        );
        b.refresh();
        let tool = &b.tools()[0];
        assert_eq!(tool.trust_reason.as_deref(), Some("ids only"));
        assert_eq!(tool.trust, Trust::Trusted);
    }

    /// Panics on the first `tools/list`, then delegates to `inner`.
    struct PanicOnFirstList {
        inner: Arc<FakeServer>,
        armed: std::sync::atomic::AtomicBool,
    }

    impl Post for PanicOnFirstList {
        fn post(
            &self,
            url: &str,
            body: &str,
            headers: &[(&str, String)],
            carry: Option<&str>,
            timeout: std::time::Duration,
        ) -> anyhow::Result<Response> {
            let message: Value = serde_json::from_str(body)?;
            if message["method"] == "tools/list"
                && self.armed.swap(false, std::sync::atomic::Ordering::SeqCst)
            {
                panic!("simulated discovery panic");
            }
            self.inner.post(url, body, headers, carry, timeout)
        }
    }

    #[test]
    fn a_panicking_background_refresh_does_not_block_the_next_one() {
        let fake = listing();
        let post = Arc::new(PanicOnFirstList {
            inner: fake,
            armed: std::sync::atomic::AtomicBool::new(true),
        });
        let b = Arc::new(
            Bridge::new(
                Config::parse(TWO_TOOLS).unwrap(),
                post,
                &no_hooks,
                &no_auth_kinds,
                Arc::new(|_| None),
            )
            .unwrap(),
        );
        b.refresh_in_background();
        for _ in 0..100 {
            if !b.refreshing.load(std::sync::atomic::Ordering::SeqCst) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        b.refresh_in_background();
        for _ in 0..200 {
            if !b.tools().is_empty() {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        panic!("the second background refresh never landed");
    }

    #[test]
    fn a_poisoned_cache_lock_is_recovered_on_refresh() {
        let fake = listing();
        let b = Arc::new(bridge(TWO_TOOLS, &fake));
        let victim = Arc::clone(&b);
        let thread = std::thread::spawn(move || {
            let _guard = victim.cache.lock().unwrap();
            panic!("poison the cache lock");
        });
        let _ = thread.join();
        assert!(b.cache.lock().is_err(), "the lock should be poisoned");
        b.refresh();
        assert_eq!(b.tools().len(), 1);
    }

    #[test]
    fn a_background_refresh_lands() {
        let fake = listing();
        let b = Arc::new(bridge(TWO_TOOLS, &fake));
        b.refresh_in_background();
        for _ in 0..200 {
            if !b.tools().is_empty() {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        panic!("the background refresh never landed");
    }

    #[test]
    fn the_generation_rises_when_a_server_is_first_listed_and_not_otherwise() {
        let fake = listing();
        fake.set_down(true);
        let b = bridge(TWO_TOOLS, &fake);
        b.refresh();
        assert_eq!(b.generation(), 0, "a failed discovery adds nothing");
        fake.set_down(false);
        b.refresh();
        assert_eq!(b.generation(), 1);
        b.refresh();
        assert_eq!(b.generation(), 1, "a listed server is not rediscovered");
    }

    #[test]
    fn offered_lists_what_the_server_listed_with_annotations() {
        let fake = Arc::new(
            FakeServer::new()
                .with_tool("t", json!({ "type": "object" }))
                .with_tool("unconfigured", json!({ "type": "object" })),
        );
        let b = bridge(TWO_TOOLS, &fake);
        assert_eq!(b.offered("s"), None, "nothing before discovery");
        b.refresh();
        let names: Vec<String> = b
            .offered("s")
            .unwrap()
            .into_iter()
            .map(|t| t.name)
            .collect();
        assert_eq!(names, vec!["t".to_string(), "unconfigured".to_string()]);
        assert_eq!(b.offered("nope"), None);
    }

    #[test]
    fn an_undiscovered_server_offers_no_listing() {
        let fake = listing();
        let b = bridge(SESSION_ONLY, &fake);
        b.refresh();
        assert_eq!(b.offered("s"), None);
    }

    #[test]
    fn a_tools_annotations_are_kept() {
        let fake = Arc::new(FakeServer::new().with_annotated_tool(
            "t",
            json!({ "type": "object" }),
            json!({ "readOnlyHint": true }),
        ));
        let b = bridge(TWO_TOOLS, &fake);
        b.refresh();
        assert_eq!(
            b.offered("s").unwrap()[0].annotations,
            json!({ "readOnlyHint": true })
        );
    }

    #[test]
    fn a_listed_tool_whose_scope_field_is_wrong_is_withheld_and_named() {
        let fake = Arc::new(FakeServer::new().with_tool(
            "t",
            json!({ "type": "object", "properties": { "items": { "type": "array" } } }),
        ));
        let b = bridge(
            "[servers.s]\nurl = \"http://x\"\nauth = \"none\"\n\
             [servers.s.tools.t]\ndescription = \"Scoped.\"\ninitiator = \"either\"\n\
             approval = \"ask\"\nscope = { record = [\"/items\"] }\n",
            &fake,
        );
        b.refresh();
        assert!(b.tools().is_empty());
        match &b.status()[0].availability {
            Availability::Available { missing, invalid } => {
                assert!(missing.is_empty());
                assert_eq!(invalid.len(), 1);
                assert_eq!(invalid[0].0, "t");
                assert!(invalid[0].1.contains("/items"), "{invalid:?}");
            }
            other => panic!("{other:?}"),
        }
    }
}
