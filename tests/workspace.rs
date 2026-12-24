use golem::session::tools::Tools;
use golem::types::{SubjectId, TenantId, TrustedScope};
use golem::workspace;
use std::sync::Arc;

#[test]
fn registers_workspace_tools_with_schemas() {
    let scope = TrustedScope::resolve(
        TenantId::from_raw(1),
        SubjectId::from_raw(1),
        golem::types::SessionId::from_raw(1),
        vec![],
        1024,
    );
    let sandbox: Arc<dyn golem::sandbox::SandboxPort + Send + Sync> =
        Arc::new(golem::sandbox::no_exec());
    let mut tools = Tools::new();

    workspace::register(&mut tools, scope, sandbox).expect("register workspace tools");

    let names: Vec<_> = tools
        .specs()
        .iter()
        .map(|spec| spec.capability.as_str())
        .collect();
    for name in ["read_files", "search", "apply_patch", "preview"] {
        assert!(
            names.contains(&name),
            "missing schema for {name}: {names:?}"
        );
    }
    assert!(
        !names.contains(&"run_tests"),
        "run_tests is opt-in: {names:?}"
    );

    let mut with_tests = Tools::new();
    workspace::register_with_tests(
        &mut with_tests,
        TrustedScope::resolve(
            TenantId::from_raw(1),
            SubjectId::from_raw(1),
            golem::types::SessionId::from_raw(1),
            vec![],
            1024,
        ),
        Arc::new(golem::sandbox::no_exec()),
        "cargo test",
    )
    .expect("register workspace tools with configured tests");
    assert!(with_tests
        .specs()
        .iter()
        .any(|spec| spec.capability.as_str() == "run_tests"));
}

#[test]
fn registering_workspace_tools_twice_reports_duplicate() {
    let scope = TrustedScope::resolve(
        TenantId::from_raw(1),
        SubjectId::from_raw(1),
        golem::types::SessionId::from_raw(1),
        vec![],
        1024,
    );
    let sandbox: Arc<dyn golem::sandbox::SandboxPort + Send + Sync> =
        Arc::new(golem::sandbox::no_exec());
    let mut tools = Tools::new();
    workspace::register(&mut tools, scope.clone(), Arc::clone(&sandbox)).unwrap();
    let error = workspace::register(&mut tools, scope, sandbox).unwrap_err();
    assert!(error.to_string().contains("registered twice"), "{error:#}");
}

#[tokio::test]
async fn workspace_dispatch_refuses_a_caller_with_broader_or_ungranted_scope() {
    use golem::session::tools::{AsyncCall, CallControl};
    use golem::types::{
        BlockIndex, CapabilityId, Class, EffectId, FlowLabel, Outcome, Payload, Trust,
    };
    use serde_json::json;

    let owner = TrustedScope::resolve(
        TenantId::from_raw(1),
        SubjectId::from_raw(1),
        golem::types::SessionId::from_raw(1),
        vec!["src/**".to_owned()],
        1024,
    );
    let caller = TrustedScope::resolve(
        TenantId::from_raw(1),
        SubjectId::from_raw(2),
        golem::types::SessionId::from_raw(1),
        vec!["src/**".to_owned()],
        1024,
    );
    let unrestricted = TrustedScope::resolve(
        TenantId::from_raw(1),
        SubjectId::from_raw(1),
        golem::types::SessionId::from_raw(1),
        vec![],
        1024,
    );
    let mut tools = Tools::new();
    workspace::register(
        &mut tools,
        owner.clone(),
        Arc::new(golem::sandbox::memory_sandbox()),
    )
    .unwrap();
    let id = CapabilityId::new("read_files").unwrap();
    let dispatch = tools.get(id).expect("read_files registered");
    let request = golem::types::DispatchRequest {
        effect: EffectId::new(
            golem::types::SessionId::from_raw(1),
            golem::types::EpochId::INITIAL,
            golem::types::Seq::from_raw(1),
            golem::types::EffectPath::root(0),
        ),
        capability: id,
        args: json!({"paths":["src/lib.rs"]}),
        initiator_is_model: true,
        nested: false,
        pc_label: FlowLabel::operational_trusted(),
        arg_label: FlowLabel::operational_trusted(),
        classification_ceiling: Class::Operational,
        mutating: false,
        block: BlockIndex::from_raw(0),
    };
    for caller in [caller, unrestricted] {
        let result = dispatch(AsyncCall {
            request: request.clone(),
            scope: caller,
            grant: None,
            progress: None,
            control: CallControl::default(),
        })
        .await;
        assert_eq!(result.outcome, Outcome::Failed);
        assert_eq!(result.classification, Class::Operational);
        assert_eq!(result.trust, Trust::Trusted);
        assert_eq!(
            result.payload,
            Payload::inline_text("workspace unavailable for this scope", Class::Operational)
        );
    }
}

#[tokio::test]
async fn workspace_dispatch_reads_with_a_narrower_caller_scope() {
    use golem::session::tools::{AsyncCall, CallControl};
    use golem::types::{BlockIndex, CapabilityId, Class, EffectId, FlowLabel, Outcome};
    use serde_json::json;

    let owner = TrustedScope::resolve(
        TenantId::from_raw(1),
        SubjectId::from_raw(1),
        golem::types::SessionId::from_raw(9),
        vec!["src/**".to_owned()],
        1024,
    );
    let child = TrustedScope::resolve(
        TenantId::from_raw(1),
        SubjectId::from_raw(1),
        golem::types::SessionId::from_raw(10),
        vec!["src/lib.rs".to_owned()],
        512,
    );
    let sandbox = Arc::new(golem::sandbox::memory_sandbox());
    sandbox.seed(owner.key(), "src/lib.rs", "seeded source");
    let mut tools = Tools::new();
    workspace::register(&mut tools, owner, sandbox).unwrap();
    let id = CapabilityId::new("read_files").unwrap();
    let dispatch = tools.get(id).expect("read_files registered");
    let result = dispatch(AsyncCall {
        request: golem::types::DispatchRequest {
            effect: EffectId::new(
                golem::types::SessionId::from_raw(10),
                golem::types::EpochId::INITIAL,
                golem::types::Seq::from_raw(2),
                golem::types::EffectPath::root(0),
            ),
            capability: id,
            args: json!({"paths":["src/lib.rs"]}),
            initiator_is_model: true,
            nested: false,
            pc_label: FlowLabel::operational_trusted(),
            arg_label: FlowLabel::operational_trusted(),
            classification_ceiling: Class::Operational,
            mutating: false,
            block: BlockIndex::from_raw(0),
        },
        scope: child,
        grant: None,
        progress: None,
        control: CallControl::default(),
    })
    .await;
    assert_eq!(
        result.outcome,
        Outcome::Ok,
        "{:?}",
        result.payload.as_text()
    );
    assert!(result
        .payload
        .as_text()
        .unwrap_or_default()
        .contains("seeded source"));
}
