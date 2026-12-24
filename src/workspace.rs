//! Install workspace tools for a single session. The embedding host supplies
//! the filesystem, execution and isolation policy through its sandbox adapter.
use crate::capabilities::{pack_workspace as pack, Registry, Workspace, WorkspaceCall};
use crate::policies::Policy;
use crate::sandbox::SandboxPort;
use crate::session::tools::{AsyncCall, Tools};
use crate::types::*;
use serde_json::json;
use std::sync::{Arc, Mutex};

/// Add file reads, search, patching and preview. The scope bounds all callers,
/// including delegated calls. No shell or publish operation is registered.
pub fn register(
    tools: &mut Tools,
    scope: TrustedScope,
    sandbox: Arc<dyn SandboxPort + Send + Sync>,
) -> anyhow::Result<()> {
    install(tools, scope, sandbox, None)
}

/// Add workspace operations plus a host-defined test command. The command
/// runs inside the supplied sandbox and can execute code from the draft.
pub fn register_with_tests(
    tools: &mut Tools,
    scope: TrustedScope,
    sandbox: Arc<dyn SandboxPort + Send + Sync>,
    program: &str,
) -> anyhow::Result<()> {
    anyhow::ensure!(!program.trim().is_empty(), "provide a test program");
    install(tools, scope, sandbox, Some(program))
}

fn install(
    tools: &mut Tools,
    scope: TrustedScope,
    sandbox: Arc<dyn SandboxPort + Send + Sync>,
    program: Option<&str>,
) -> anyhow::Result<()> {
    let mut workspace = Workspace::new(scope);
    let string = json!({"type":"string"});
    let mut entries = vec![
        (
            pack::read_files(),
            "Read named files or a glob from this workspace.",
            json!({"paths":{"type":"array","items":string},"glob":string}),
            vec![],
        ),
        (
            pack::search(),
            "Search workspace file contents.",
            json!({"query":string,"glob":string}),
            vec!["query"],
        ),
        (
            pack::apply_patch(),
            "Replace a file, optionally requiring a matching revision.",
            json!({"path":string,"content":string,"base_revision":{"type":"integer","minimum":0}}),
            vec!["path", "content"],
        ),
        (
            pack::preview(),
            "Preview the current workspace.",
            json!({}),
            vec![],
        ),
    ];
    if let Some(program) = program {
        workspace.set_test_program(program);
        entries.push((
            pack::run_tests(),
            "Run the configured test suite.",
            json!({"suite":{"type":"string","enum":["test","unit"]}}),
            vec![],
        ));
    }
    let mut registry = Registry::new();
    for (decl, ..) in &entries {
        registry
            .register(decl.clone())
            .map_err(|e| anyhow::anyhow!("{e:?}"))?;
    }
    let registry = Arc::new(registry);
    let tree = Arc::new(Mutex::new(workspace));
    let mut next = tools.clone();
    for (decl, description, properties, required) in entries {
        let id = decl.id();
        let registry = registry.clone();
        let tree = tree.clone();
        let sandbox = sandbox.clone();
        next.add_declared(decl, move |call: AsyncCall| {
            let registry = registry.clone();
            let tree = tree.clone();
            let sandbox = sandbox.clone();
            async move {
                let request = call.request;
                let effect = request.effect.clone();
                let caller = call.scope;
                let done = tokio::task::spawn_blocking(move || {
                    let mut workspace = tree.lock().ok()?;
                    let owner = workspace.scope();
                    if owner.tenant() != caller.tenant()
                        || owner.subject() != caller.subject()
                        || owner.app() != caller.app()
                        || caller.byte_cap() > owner.byte_cap()
                        || (caller.globs().is_empty() && !owner.globs().is_empty())
                        || !caller.globs().iter().all(|g| owner.contains_glob(g))
                    {
                        return None;
                    }
                    let policy = Policy::default();
                    let invoke = if request.initiator_is_model {
                        WorkspaceCall::model(&registry, effect, &policy)
                    } else {
                        WorkspaceCall::principal(&registry, effect, &policy)
                    }
                    .with_labels(request.pc_label, request.arg_label);
                    Some(workspace.handle_scoped(
                        &caller,
                        id,
                        &request.args,
                        sandbox.as_ref(),
                        &invoke,
                    ))
                })
                .await;
                match done {
                    Ok(Some(mut result)) => {
                        result.block = request.block;
                        result
                    }
                    _ => CapabilityResult {
                        effect: request.effect,
                        capability: id,
                        outcome: Outcome::Failed,
                        payload: Payload::inline_text(
                            "workspace unavailable for this scope",
                            Class::Operational,
                        ),
                        classification: Class::Operational,
                        trust: Trust::Trusted,
                        subtree: None,
                        block: request.block,
                    },
                }
            }
        })
        .map_err(anyhow::Error::msg)?;
        let schema = json!({
            "type": "object", "properties": properties,
            "required": required, "additionalProperties": false
        });
        next.describe_schema(id.as_str(), description, schema)
            .map_err(anyhow::Error::msg)?;
    }
    *tools = next;
    Ok(())
}
