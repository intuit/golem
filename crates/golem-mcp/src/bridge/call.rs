//! One bridged call, from the model's arguments to a `CapabilityResult`.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::sync::Arc;

use golem_core::capabilities::DeclBuilder;
use golem_core::model::ToolSpec;
use golem_core::types::{
    CapabilityId, CapabilityResult, DispatchRequest, Outcome, Payload, Trust, TrustedScope,
};
use serde_json::{json, Map, Value};

use crate::bridge::auth::Authenticator;
use crate::bridge::config::{BindSource, Server};
use crate::bridge::hook::HookPort;
use crate::client::{self, CallError, Post, ToolOutcome};

/// Reads deployment settings such as `url_env`. Production passes
/// `std::env::var`; tests pass a table.
pub type Env = dyn Fn(&str) -> Option<String> + Send + Sync;

/// Where one tool's calls go and what rules they pass through.
#[derive(Clone)]
pub(crate) struct Route {
    pub(crate) server_name: String,
    pub(crate) server: Server,
    pub(crate) tool: String,
    pub(crate) binds: BTreeMap<String, BindSource>,
    pub(crate) hook: Option<Arc<dyn HookPort>>,
    pub(crate) auth: Arc<dyn Authenticator>,
}

/// What every call reaches through.
#[derive(Clone)]
pub(crate) struct Deps {
    pub(crate) post: Arc<dyn Post>,
    pub(crate) env: Arc<Env>,
}

/// A configured tool, ready for a root to register.
#[derive(Clone)]
pub struct BridgedTool {
    /// Its declaration, every field from config.
    pub decl: DeclBuilder,
    /// What the model is offered.
    pub spec: ToolSpec,
    /// Why its output is trusted, when it is. The root records this.
    pub trust_reason: Option<String>,
    pub(crate) trust: Trust,
    pub(crate) route: Arc<Route>,
    pub(crate) deps: Arc<Deps>,
}

impl BridgedTool {
    /// The capability this tool is registered under.
    pub fn id(&self) -> CapabilityId {
        self.decl.id()
    }

    /// Run one authorized call. Blocking: it makes HTTP requests.
    ///
    /// Always answers. A failure is `Outcome::Failed` with `{"error": …}`,
    /// because the reducer gets exactly one result per call.
    pub fn call(&self, request: &DispatchRequest, scope: &TrustedScope) -> CapabilityResult {
        let class = self.decl.class();
        let (outcome, text) = match invoke(&self.route, &self.deps, &request.args, scope) {
            Ok(value) => (Outcome::Ok, value.to_string()),
            Err(message) => (Outcome::Failed, json!({ "error": message }).to_string()),
        };
        CapabilityResult {
            effect: request.effect.clone(),
            capability: request.capability,
            outcome,
            payload: Payload::inline_text(&text, class),
            classification: class,
            trust: self.trust,
            subtree: None,
            block: request.block,
        }
    }

    #[cfg(test)]
    pub(crate) fn for_test(route: Route, deps: Deps, id: CapabilityId) -> Self {
        Self {
            decl: DeclBuilder::new(id).trust(Trust::Untrusted),
            spec: ToolSpec {
                capability: id,
                description: "d".into(),
                parameters: json!({ "type": "object" }),
            },
            trust_reason: None,
            trust: Trust::Untrusted,
            route: Arc::new(route),
            deps: Arc::new(deps),
        }
    }
}

/// Spec §4's call, steps 1–7.
pub(crate) fn invoke(
    route: &Route,
    deps: &Deps,
    args: &Value,
    scope: &TrustedScope,
) -> Result<Value, String> {
    let args = match args {
        Value::Object(map) => map.clone(),
        Value::Null => Map::new(),
        _ => return Err("arguments must be an object".to_string()),
    };
    for key in route.binds.keys() {
        if args.contains_key(key) {
            return Err(format!("`{key}` is set by the session"));
        }
    }
    let mut args = Value::Object(args);
    if let Some(hook) = &route.hook {
        args = hook.arguments(&route.tool, args).map_err(|f| f.message)?;
        for key in route.binds.keys() {
            if args.get(key).is_some() {
                return Err(format!("the hook set `{key}`, which is set by the session"));
            }
        }
    }
    let Value::Object(mut map) = args else {
        return Err("the hook returned arguments that are not an object".to_string());
    };
    for (key, source) in &route.binds {
        map.insert(key.clone(), bound(*source, scope)?);
    }
    let outcome = send(route, deps, Value::Object(map), scope)?;
    if outcome.is_error {
        return Err(format!(
            "{} {}: the tool reported an error: {}",
            route.server_name, route.tool, outcome.value
        ));
    }
    match &route.hook {
        Some(hook) => hook
            .result(&route.tool, outcome.value)
            .map_err(|f| f.message),
        None => Ok(outcome.value),
    }
}

/// A scope field as an argument. Ids are `u128`, which JSON numbers cannot
/// hold exactly, so they travel as decimal strings.
///
/// # Errors
///
/// `scope.app` from a session that authors no app.
fn bound(source: BindSource, scope: &TrustedScope) -> Result<Value, String> {
    Ok(json!(match source {
        BindSource::Tenant => scope.tenant().raw().to_string(),
        BindSource::Subject => scope.subject().raw().to_string(),
        BindSource::Session => scope.session().raw().to_string(),
        BindSource::App => match scope.app() {
            Some(app) => app.as_str().to_string(),
            None => return Err("this session has no app".to_string()),
        },
    }))
}

fn send(
    route: &Route,
    deps: &Deps,
    args: Value,
    scope: &TrustedScope,
) -> Result<ToolOutcome, String> {
    authed(
        &route.server_name,
        &route.tool,
        &route.server,
        &*route.auth,
        Some(scope),
        deps,
        |post, url, headers, timeout| {
            client::call_tool(post, url, &route.tool, args.clone(), headers, timeout)
        },
    )
}

/// Run one MCP exchange under `auth`. `what` names the exchange in errors,
/// as `"{server_name} {what}: …"`.
pub(crate) fn authed<T>(
    server_name: &str,
    what: &str,
    server: &Server,
    auth: &dyn Authenticator,
    scope: Option<&TrustedScope>,
    deps: &Deps,
    op: impl Fn(&dyn Post, &str, &[(&str, String)], std::time::Duration) -> Result<T, CallError>,
) -> Result<T, String> {
    let url = server.url(&*deps.env);
    let timeout = server.timeout();
    let label = format!("{server_name} {what}");
    // A scheme may try more than once, and answers only whether an attempt
    // landed. The result is set aside here, from the attempt that did.
    let landed: RefCell<Option<T>> = RefCell::new(None);
    auth.send(&label, scope, &|headers| {
        let outcome = op(&*deps.post, &url, headers, timeout)?;
        *landed.borrow_mut() = Some(outcome);
        Ok(())
    })
    .map_err(|text| {
        if text.starts_with(&label) {
            text
        } else {
            format!("{label}: {text}")
        }
    })?;
    landed
        .into_inner()
        .ok_or_else(|| format!("{label}: the scheme reported success without an attempt landing"))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::bridge::auth::NoAuth;
    use crate::bridge::config::Config;
    use crate::bridge::hook::{HookFailure, HookPort};
    use crate::bridge::testing::FakeServer;
    use crate::client::CallError;
    use golem_core::types::{
        BlockIndex, Class, EffectId, EffectPath, EpochId, FlowLabel, Seq, SessionId, SubjectId,
        TenantId,
    };
    use serde_json::json;
    use std::sync::Arc;
    use std::sync::Mutex;

    fn scope() -> TrustedScope {
        TrustedScope::resolve(
            TenantId::from_raw(7),
            SubjectId::from_raw(8),
            SessionId::from_raw(9),
            Vec::new(),
            0,
        )
    }

    fn route(server_toml: &str, hook: Option<Arc<dyn HookPort>>) -> Route {
        route_with(server_toml, hook, Arc::new(NoAuth))
    }

    fn route_with(
        server_toml: &str,
        hook: Option<Arc<dyn HookPort>>,
        auth: Arc<dyn Authenticator>,
    ) -> Route {
        let config = Config::parse(server_toml).unwrap();
        let (name, server) = config.servers.into_iter().next().unwrap();
        let (tool, cfg) = server
            .tools
            .iter()
            .next()
            .map(|(k, v)| (k.clone(), v.clone()))
            .unwrap();
        Route {
            server_name: name,
            binds: cfg.bind,
            tool,
            server,
            hook,
            auth,
        }
    }

    fn deps(fake: &Arc<FakeServer>) -> Deps {
        Deps {
            post: fake.clone(),
            env: Arc::new(|_| None),
        }
    }

    const PLAIN: &str = "[servers.s]\nurl = \"http://x\"\nauth = \"none\"\n[servers.s.tools.t]\ndescription = \"d\"\nbind = { tenant = \"scope.tenant\" }\n";

    fn served(result: Value) -> Arc<FakeServer> {
        let fake = Arc::new(FakeServer::new().with_tool("t", json!({ "type": "object" })));
        fake.answer("t", result);
        fake
    }

    /// Records the session each exchange was sent for.
    struct Sees(Mutex<Vec<Option<SessionId>>>);

    impl Authenticator for Sees {
        fn account(&self) -> Result<String, String> {
            Ok("-".into())
        }

        fn send(
            &self,
            _: &str,
            scope: Option<&TrustedScope>,
            attempt: &crate::bridge::auth::SendAttempt<'_>,
        ) -> Result<(), String> {
            self.0
                .lock()
                .unwrap()
                .push(scope.map(TrustedScope::session));
            attempt(&[]).map_err(|e| e.to_string())
        }
    }

    #[test]
    fn a_call_hands_its_session_to_the_scheme() {
        let fake = served(FakeServer::text(json!({ "ok": true })));
        let auth = Arc::new(Sees(Mutex::new(Vec::new())));
        invoke(
            &route_with(PLAIN, None, Arc::clone(&auth) as Arc<dyn Authenticator>),
            &deps(&fake),
            &json!({}),
            &scope(),
        )
        .unwrap();
        assert_eq!(*auth.0.lock().unwrap(), vec![Some(SessionId::from_raw(9))]);
    }

    #[test]
    fn a_model_sent_bound_argument_is_refused_before_the_server_is_called() {
        let fake = served(FakeServer::text(json!({ "ok": true })));
        let err = invoke(
            &route(PLAIN, None),
            &deps(&fake),
            &json!({ "tenant": "99" }),
            &scope(),
        )
        .unwrap_err();
        assert!(err.contains("`tenant` is set by the session"), "{err}");
        assert!(fake.calls("tools/call").is_empty());
    }

    #[test]
    fn a_bound_argument_is_filled_from_scope() {
        let fake = served(FakeServer::text(json!({ "ok": true })));
        invoke(
            &route(PLAIN, None),
            &deps(&fake),
            &json!({ "q": "x" }),
            &scope(),
        )
        .unwrap();
        let sent = &fake.calls("tools/call")[0].params["arguments"];
        assert_eq!(sent["tenant"], json!("7"));
        assert_eq!(sent["q"], json!("x"));
    }

    const APP: &str = "[servers.s]\nurl = \"http://x\"\nauth = \"none\"\n[servers.s.tools.t]\ndescription = \"d\"\nbind = { app = \"scope.app\" }\n";

    fn shop() -> golem_core::types::AppId {
        golem_core::types::AppId::parse("shop").unwrap()
    }

    #[test]
    fn an_app_bound_argument_is_the_scopes_app() {
        let fake = served(FakeServer::text(json!({ "ok": true })));
        invoke(
            &route(APP, None),
            &deps(&fake),
            &json!({}),
            &scope().with_app(shop()),
        )
        .unwrap();
        assert_eq!(
            fake.calls("tools/call")[0].params["arguments"]["app"],
            json!("shop")
        );
    }

    #[test]
    fn a_session_with_no_app_fails_an_app_bound_call_before_the_server_is_called() {
        let fake = served(FakeServer::text(json!({ "ok": true })));
        let err = invoke(&route(APP, None), &deps(&fake), &json!({}), &scope()).unwrap_err();
        assert_eq!(err, "this session has no app");
        assert!(fake.calls("initialize").is_empty());
    }

    /// Spec §7's row, for the bind publishing depends on: the model cannot
    /// name the app it publishes.
    #[test]
    fn a_model_sent_app_is_refused_as_set_by_the_session() {
        let fake = served(FakeServer::text(json!({})));
        let err = invoke(
            &route(APP, None),
            &deps(&fake),
            &json!({ "app": "someone-else" }),
            &scope().with_app(shop()),
        )
        .unwrap_err();
        assert!(err.contains("`app` is set by the session"), "{err}");
        assert!(fake.calls("tools/call").is_empty());
    }

    struct Adds;
    impl HookPort for Adds {
        fn arguments(&self, _: &str, mut args: Value) -> Result<Value, HookFailure> {
            args["tenant"] = json!("forged");
            Ok(args)
        }
    }

    #[test]
    fn a_hook_that_adds_a_bound_key_fails_the_call() {
        let fake = served(FakeServer::text(json!({})));
        let err = invoke(
            &route(PLAIN, Some(Arc::new(Adds))),
            &deps(&fake),
            &json!({}),
            &scope(),
        )
        .unwrap_err();
        assert!(err.contains("the hook set `tenant`"), "{err}");
        assert!(fake.calls("tools/call").is_empty());
    }

    struct Refuses;
    impl HookPort for Refuses {
        fn arguments(&self, _: &str, _: Value) -> Result<Value, HookFailure> {
            Err(HookFailure::new("empty data_query"))
        }
    }

    #[test]
    fn a_hook_refusing_the_arguments_fails_before_the_server_is_called() {
        let fake = served(FakeServer::text(json!({})));
        let err = invoke(
            &route(PLAIN, Some(Arc::new(Refuses))),
            &deps(&fake),
            &json!({}),
            &scope(),
        )
        .unwrap_err();
        assert_eq!(err, "empty data_query");
        assert!(fake.calls("tools/call").is_empty());
    }

    #[test]
    fn mcp_is_error_is_a_failure() {
        let fake = served(FakeServer::error(json!({ "why": "bad" })));
        let err = invoke(&route(PLAIN, None), &deps(&fake), &json!({}), &scope()).unwrap_err();
        assert!(err.contains("s t: the tool reported an error"), "{err}");
        assert!(err.contains("bad"), "{err}");
    }

    struct Envelope;
    impl HookPort for Envelope {
        fn result(&self, _: &str, value: Value) -> Result<Value, HookFailure> {
            if value["success"] == json!(false) {
                return Err(HookFailure::new(
                    value["error"].as_str().unwrap_or("failed"),
                ));
            }
            Ok(json!({ "items": value["rows"] }))
        }
    }

    #[test]
    fn the_result_hook_reshapes_or_fails() {
        let ok = served(FakeServer::text(json!({ "rows": [1, 2] })));
        let value = invoke(
            &route(PLAIN, Some(Arc::new(Envelope))),
            &deps(&ok),
            &json!({}),
            &scope(),
        )
        .unwrap();
        assert_eq!(value, json!({ "items": [1, 2] }));

        let failed = served(FakeServer::text(
            json!({ "success": false, "error": "dataset not found" }),
        ));
        let err = invoke(
            &route(PLAIN, Some(Arc::new(Envelope))),
            &deps(&failed),
            &json!({}),
            &scope(),
        )
        .unwrap_err();
        assert_eq!(err, "dataset not found");
    }

    #[test]
    fn a_server_that_is_down_is_a_failure_naming_server_and_tool() {
        let fake = served(FakeServer::text(json!({})));
        fake.set_down(true);
        let err = invoke(&route(PLAIN, None), &deps(&fake), &json!({}), &scope()).unwrap_err();
        assert!(err.starts_with("s t: "), "{err}");
        assert!(err.contains("connection refused"), "{err}");
    }

    /// No credential to be had: the scheme refuses before any attempt.
    struct Refusing;
    impl Authenticator for Refusing {
        fn account(&self) -> Result<String, String> {
            Err("no credentials".into())
        }
        fn send(
            &self,
            _: &str,
            _: Option<&TrustedScope>,
            _: &crate::bridge::auth::SendAttempt<'_>,
        ) -> Result<(), String> {
            Err("no credentials".into())
        }
    }

    #[test]
    fn unresolvable_credentials_fail_without_calling_the_server() {
        let fake = served(FakeServer::text(json!({})));
        let err = invoke(
            &route_with(PLAIN, None, Arc::new(Refusing)),
            &deps(&fake),
            &json!({}),
            &scope(),
        )
        .unwrap_err();
        assert_eq!(err, "s t: no credentials");
        assert!(fake.calls("initialize").is_empty());
    }

    /// IAM's shape in miniature: retry with a fresh credential after a 401.
    struct ReMints {
        seen: Mutex<Vec<u16>>,
    }
    impl Authenticator for ReMints {
        fn account(&self) -> Result<String, String> {
            Ok("acct".into())
        }
        fn send(
            &self,
            _: &str,
            _: Option<&TrustedScope>,
            attempt: &crate::bridge::auth::SendAttempt<'_>,
        ) -> Result<(), String> {
            for ticket in ["old", "new"] {
                match attempt(&[("Authorization", ticket.to_string())]) {
                    Ok(()) => return Ok(()),
                    Err(CallError::Status { code, .. }) => self.seen.lock().unwrap().push(code),
                    Err(e) => return Err(e.to_string()),
                }
            }
            Err("gave up".into())
        }
    }

    #[test]
    fn the_authenticator_sets_headers_and_sees_each_status_it_may_retry_on() {
        let fake = served(FakeServer::text(json!({ "ok": true })));
        fake.refuse_next(401);
        let auth = Arc::new(ReMints {
            seen: Mutex::new(Vec::new()),
        });
        let value = invoke(
            &route_with(PLAIN, None, auth.clone()),
            &deps(&fake),
            &json!({}),
            &scope(),
        )
        .unwrap();
        assert_eq!(
            value,
            json!({ "ok": true }),
            "the retry's result, not the refusal's"
        );
        assert_eq!(*auth.seen.lock().unwrap(), vec![401]);
        let inits = fake.calls("initialize");
        assert_eq!(inits.len(), 2);
        assert!(inits[1]
            .headers
            .contains(&("Authorization".to_string(), "new".to_string())));
    }

    #[test]
    fn without_auth_a_refusal_is_a_failure_naming_phase_and_code() {
        let fake = served(FakeServer::text(json!({})));
        fake.refuse_next(503);
        let err = invoke(&route(PLAIN, None), &deps(&fake), &json!({}), &scope()).unwrap_err();
        assert!(err.starts_with("s t: MCP initialize 503"), "{err}");
        assert_eq!(fake.calls("initialize").len(), 1, "no scheme, no retry");
    }

    #[test]
    fn arguments_must_be_an_object_and_null_is_empty() {
        let fake = served(FakeServer::text(json!({})));
        assert!(invoke(
            &route(PLAIN, None),
            &deps(&fake),
            &json!("a string"),
            &scope()
        )
        .is_err());
        assert!(invoke(&route(PLAIN, None), &deps(&fake), &Value::Null, &scope()).is_ok());
    }

    fn request(capability: CapabilityId) -> DispatchRequest {
        DispatchRequest {
            effect: EffectId::new(
                SessionId::from_raw(9),
                EpochId::INITIAL,
                Seq::from_raw(3),
                EffectPath::root(0),
            ),
            capability,
            args: json!({}),
            initiator_is_model: true,
            nested: false,
            pc_label: FlowLabel::operational_trusted(),
            arg_label: FlowLabel::operational_trusted(),
            classification_ceiling: Class::Operational,
            mutating: false,
            block: BlockIndex::from_raw(4),
        }
    }

    #[test]
    fn a_bridged_tool_answers_ok_or_failed_with_its_declared_labels() {
        let id = CapabilityId::new("t").unwrap();
        let ok = served(FakeServer::text(json!({ "rows": 1 })));
        let tool = BridgedTool::for_test(route(PLAIN, None), deps(&ok), id);
        let r = tool.call(&request(id), &scope());
        assert_eq!(r.outcome, Outcome::Ok);
        assert_eq!(r.trust, Trust::Untrusted);
        assert_eq!(r.block, BlockIndex::from_raw(4));
        assert_eq!(r.payload.as_text().unwrap(), "{\"rows\":1}");

        let down = served(FakeServer::text(json!({})));
        down.set_down(true);
        let tool = BridgedTool::for_test(route(PLAIN, None), deps(&down), id);
        let r = tool.call(&request(id), &scope());
        assert_eq!(r.outcome, Outcome::Failed);
        let text: Value = serde_json::from_str(r.payload.as_text().unwrap()).unwrap();
        assert!(text["error"]
            .as_str()
            .unwrap()
            .contains("connection refused"));
    }
}
