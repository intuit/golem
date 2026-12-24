//! `run_code` programs: a sandbox runs them, this module keeps the authority.
//!
//! The sandbox is a [`ScriptPort`]; it computes and the core decides. Every
//! capability a program calls comes back here through [`ScriptHost`], becomes
//! a nested [`DispatchRequest`], and is judged by [`Registry::authorize`]
//! exactly as a direct call would be.
//!
//! The **registry is the SDK**: whatever registers `composable` is a function
//! the program can call, and this module names none of them.
//!
//! # Labels
//!
//! A program's label starts at the dispatch's `pc_label` and joins every
//! result it reads, whatever the program does with it. Later calls carry that
//! label as both their control and argument label, and so does the program's
//! own result. Tracking per value would let `if untrusted: mutate()` through:
//! a sandbox cannot see which branch a value decided, so the conservative
//! label is the only one it can enforce.
//!
//! # Aborts
//!
//! A refused or failed mutation, `eval` or `quality_signal`, the call budget
//! and cancellation stop the whole program: [`ScriptHost::call`] returns
//! [`ScriptAbort`] and the port must not run any more guest code. A refused
//! or failed read is a value the program sees and may handle.
//!
//! The session stops a program through the call's stop flag, set on
//! `Cancel`; a revocation must set the same flag. A program that is
//! computing rather than calling ends at its CPU or wall limit instead.
//!
//! # The journal
//!
//! Children are dispatched by the session's own tools, so their effects land
//! wherever those tools put them; the program's result records every call it
//! made, in order, with what became of it (`calls`), aborts included.
//!
//! [`Registry::authorize`]: crate::capabilities::Registry::authorize

use crate::executor::{fail, fail_child, NestedContext, NestedRuntime};
use crate::types::*;

/// Capability calls one program may make unless the session says otherwise;
/// see [`NestedContext::max_calls`].
pub const DEFAULT_MAX_CALLS: u32 = 128;

/// Bytes of result and output a program may return.
pub const MAX_OUTPUT: usize = 64 * 1024;

/// A sandbox that runs `run_code` programs.
///
/// Implementations run each program in a fresh sandbox with no ambient
/// authority — no filesystem, network, clock beyond wall time, or environment —
/// so the only way out is [`ScriptHost`].
pub trait ScriptPort: Send + Sync {
    /// Run `source` to completion, calling `host` for every capability.
    ///
    /// When [`ScriptHost::call`] returns [`ScriptAbort`] the program must stop
    /// at once, without running any more guest code.
    fn run(&self, source: &str, host: &mut dyn ScriptHost) -> ScriptRun;
}

/// What a running program may ask of the session.
pub trait ScriptHost {
    /// Capabilities this program may call, by name.
    fn capabilities(&self) -> Vec<String>;

    /// Call one capability with keyword arguments.
    ///
    /// `Ok` is the value the program sees, including refusals and failed
    /// reads, as `{"ok": false, "text": ...}`.
    ///
    /// # Errors
    ///
    /// [`ScriptAbort`] when the whole program must stop.
    fn call(
        &mut self,
        name: &str,
        args: serde_json::Value,
    ) -> Result<serde_json::Value, ScriptAbort>;

    /// Call one capability for the records it returns, as its payload's JSON
    /// text, under exactly the rules of [`ScriptHost::call`].
    ///
    /// For data a program will query rather than read: the port can parse the
    /// text straight into columns, without building the value `call` returns.
    /// `Ok(Err(text))` is a refusal or failed read, as text.
    ///
    /// # Errors
    ///
    /// [`ScriptAbort`] when the whole program must stop.
    fn records(
        &mut self,
        name: &str,
        args: serde_json::Value,
    ) -> Result<Result<Vec<u8>, String>, ScriptAbort>;
}

/// The program must stop; the reason is recorded by the host, not the guest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScriptAbort(pub String);

/// How a program ended.
#[derive(Clone, Debug, PartialEq)]
pub struct ScriptRun {
    /// The program's final value, or the error that ended it.
    pub result: Result<serde_json::Value, String>,
    /// Everything the program printed, already bounded by the port.
    pub stdout: String,
}

/// A deployment with no sandbox: every program fails, and nothing runs.
pub struct NoScript;

impl ScriptPort for NoScript {
    fn run(&self, _: &str, _: &mut dyn ScriptHost) -> ScriptRun {
        ScriptRun {
            result: Err("no script runtime is configured".into()),
            stdout: String::new(),
        }
    }
}

/// Run one program under `ctx`, children beneath `parent`.
pub(crate) fn run_script(
    script: &dyn ScriptPort,
    source: &str,
    ctx: &NestedContext<'_>,
    parent: &EffectId,
    nested: &NestedRuntime,
    on_child: &mut dyn FnMut(DispatchRequest) -> CapabilityResult,
) -> CapabilityResult {
    let mut host = NestedHost {
        ctx,
        parent,
        nested,
        on_child,
        flow: ctx.pc_label,
        child_n: 0,
        abort: None,
        calls: Vec::new(),
    };
    let run = script.run(source, &mut host);
    let flow = host.flow;
    let calls = serde_json::Value::Array(host.calls);
    if let Some(mut aborted) = host.abort {
        let why = payload_text(&aborted.payload);
        let out = serde_json::json!({ "ok": false, "error": why, "calls": calls });
        aborted.classification = flow.class;
        aborted.trust = flow.trust;
        aborted.payload = Payload::inline_text(&out.to_string(), flow.class);
        return aborted;
    }
    let mut out = serde_json::Map::new();
    out.insert("ok".into(), serde_json::json!(run.result.is_ok()));
    let outcome = match run.result {
        Ok(v) => {
            out.insert("value".into(), v);
            Outcome::Ok
        }
        Err(e) => {
            out.insert("error".into(), serde_json::json!(e));
            Outcome::Failed
        }
    };
    if !run.stdout.is_empty() {
        out.insert("stdout".into(), serde_json::json!(run.stdout));
    }
    if calls.as_array().is_some_and(|c| !c.is_empty()) {
        out.insert("calls".into(), calls);
    }
    CapabilityResult {
        effect: parent.clone(),
        capability: CapabilityId::RunCode,
        outcome,
        payload: Payload::inline_text(&bounded(out), flow.class),
        classification: flow.class,
        trust: flow.trust,
        subtree: None,
        block: BlockIndex::from_raw(0),
    }
}

/// The payload text, cut to [`MAX_OUTPUT`] with the value and output replaced
/// by their prefixes when it would be longer.
fn bounded(mut out: serde_json::Map<String, serde_json::Value>) -> String {
    let text = serde_json::Value::Object(out.clone()).to_string();
    if text.len() <= MAX_OUTPUT {
        return text;
    }
    out.insert("truncated".into(), serde_json::json!(true));
    // Escaping can grow a cut string up to sixfold, so the cut is measured
    // serialized and halved until it fits.
    let mut limit = MAX_OUTPUT / 2 - 64;
    loop {
        let mut cut = out.clone();
        for key in ["value", "error", "stdout"] {
            if let Some(v) = cut.get_mut(key) {
                let s = match &*v {
                    serde_json::Value::String(s) => s.clone(),
                    other => other.to_string(),
                };
                if s.len() > limit {
                    *v = serde_json::json!(prefix(&s, limit));
                }
            }
        }
        if limit == 0 {
            if let Some(calls) = cut.get_mut("calls") {
                *calls = serde_json::json!(calls.as_array().map_or(0, Vec::len));
            }
        }
        let text = serde_json::Value::Object(cut).to_string();
        if text.len() <= MAX_OUTPUT || limit == 0 {
            return text;
        }
        limit /= 2;
    }
}

fn prefix(s: &str, max: usize) -> &str {
    let mut end = max.min(s.len());
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// A program may not run a program, and nobody inside one can answer a
/// question; read from the behavior, so a root's own composing or asking
/// capability is refused the same as `run_code` and `ask_user`.
fn composable(decl: &CapabilityDecl) -> bool {
    decl.composable && !matches!(decl.behavior, Behavior::Composes | Behavior::AsksUser)
}

fn status(ok: bool, text: &str) -> serde_json::Value {
    serde_json::json!({ "ok": ok, "text": text })
}

fn payload_text(p: &Payload) -> String {
    match p {
        Payload::Inline { bytes, .. } => String::from_utf8_lossy(bytes).into_owned(),
        Payload::Ref(r) => format!("ref:{}", r.digest.hex()),
        Payload::Tombstone { digest, .. } => format!("tombstone:{}", digest.hex()),
    }
}

/// What the program sees of a result: an object keeps its fields, a list is
/// its `items`, anything else is its text; `ok` is always set.
fn from_payload(ok: bool, payload: &Payload) -> serde_json::Value {
    let parsed = match payload {
        Payload::Inline { bytes, .. } => serde_json::from_slice(bytes).ok(),
        _ => None,
    };
    match parsed {
        Some(serde_json::Value::Object(mut map)) => {
            map.insert("ok".into(), serde_json::json!(ok));
            serde_json::Value::Object(map)
        }
        Some(serde_json::Value::Array(items)) => serde_json::json!({ "ok": ok, "items": items }),
        _ => status(ok, &payload_text(payload)),
    }
}

/// What one capability call came to, short of an abort.
enum Dispatched {
    /// Never ran; the program sees this status.
    Refused(serde_json::Value),
    /// Ran, and came back stamped with its declaration's labels.
    Ran(Box<CapabilityResult>),
}

struct NestedHost<'a, 'c> {
    ctx: &'a NestedContext<'c>,
    parent: &'a EffectId,
    nested: &'a NestedRuntime,
    on_child: &'a mut dyn FnMut(DispatchRequest) -> CapabilityResult,
    flow: FlowLabel,
    child_n: u32,
    abort: Option<CapabilityResult>,
    /// Every call the program made and what became of it, for the journal.
    calls: Vec<serde_json::Value>,
}

impl NestedHost<'_, '_> {
    fn stop(&mut self, result: CapabilityResult, why: &str) -> ScriptAbort {
        self.abort = Some(result);
        ScriptAbort(why.into())
    }

    fn dispatch(&mut self, name: &str, args: serde_json::Value) -> Result<Dispatched, ScriptAbort> {
        if self.abort.is_some() {
            return self.dispatch_inner(name, args);
        }
        let child = self.child_n;
        let out = self.dispatch_inner(name, args);
        let outcome = match &out {
            Err(ScriptAbort(why)) => why.clone(),
            Ok(Dispatched::Refused(v)) => v["text"].as_str().unwrap_or("refused").to_string(),
            Ok(Dispatched::Ran(r)) if r.outcome == Outcome::Ok => "ok".into(),
            Ok(Dispatched::Ran(_)) => "failed".into(),
        };
        let mut entry = serde_json::json!({ "capability": name, "outcome": outcome });
        if self.child_n > child {
            entry["child"] = serde_json::json!(child);
        }
        self.calls.push(entry);
        out
    }

    fn dispatch_inner(
        &mut self,
        name: &str,
        args: serde_json::Value,
    ) -> Result<Dispatched, ScriptAbort> {
        use Dispatched::Refused;
        if let Some(done) = &self.abort {
            return Err(ScriptAbort(payload_text(&done.payload)));
        }
        if self.nested.should_stop() {
            let result = fail(self.parent, "stopped");
            return Err(self.stop(result, "stopped"));
        }
        if self.child_n >= self.ctx.max_calls {
            let result = fail(self.parent, "max_capability_calls");
            return Err(self.stop(result, "max_capability_calls"));
        }
        // Policy only sees JSON `run_code` args.capability; a program never
        // puts the callee there, so these are refused by name.
        if name == "eval" || name == "quality_signal" {
            let why = "model cannot write quality or eval";
            let result = fail(self.parent, why);
            return Err(self.stop(result, why));
        }
        let Some(id) = self.ctx.registry.parse(name) else {
            return Ok(Refused(status(false, "unknown capability")));
        };
        let Some(decl) = self.ctx.registry.get(id) else {
            return Ok(Refused(status(false, "unknown capability")));
        };
        if !composable(decl) {
            return Ok(Refused(status(false, "not composable")));
        }
        if !args.is_object() {
            return Ok(Refused(status(
                false,
                "capabilities take keyword arguments only",
            )));
        }
        let child_n = self.child_n;
        self.child_n += 1;
        let req = DispatchRequest {
            effect: EffectId {
                session: self.parent.session,
                epoch: self.parent.epoch,
                seq: self.parent.seq,
                path: self.parent.path.child(child_n),
            },
            capability: id,
            args,
            initiator_is_model: true,
            nested: true,
            pc_label: self.flow,
            arg_label: self.flow,
            classification_ceiling: Class::Sensitive,
            mutating: decl.mutating,
            block: BlockIndex::from_raw(child_n),
        };
        if !self
            .ctx
            .registry
            .allows_nested(&req, self.ctx.revoked, self.ctx.policy)
        {
            if decl.mutating {
                let result = fail_child(self.parent, &req.effect, "refused");
                return Err(self.stop(result, "refused"));
            }
            return Ok(Refused(status(false, "refused")));
        }
        let decl = decl.clone();
        let result = crate::capabilities::stamp(&decl, (self.on_child)(req));
        self.flow = self
            .flow
            .join(FlowLabel::new(result.classification, result.trust));
        if result.outcome.is_error() && decl.mutating {
            let result = fail_child(self.parent, &result.effect, "mutation_aborted");
            return Err(self.stop(result, "mutation_aborted"));
        }
        Ok(Dispatched::Ran(Box::new(result)))
    }
}

impl ScriptHost for NestedHost<'_, '_> {
    fn capabilities(&self) -> Vec<String> {
        self.ctx
            .registry
            .iter()
            .filter(|d| composable(d))
            .map(|d| d.id.as_str())
            .filter(|name| !matches!(*name, "eval" | "quality_signal"))
            .map(str::to_string)
            .collect()
    }

    fn call(
        &mut self,
        name: &str,
        args: serde_json::Value,
    ) -> Result<serde_json::Value, ScriptAbort> {
        Ok(match self.dispatch(name, args)? {
            Dispatched::Refused(v) => v,
            Dispatched::Ran(r) => from_payload(r.outcome == Outcome::Ok, &r.payload),
        })
    }

    fn records(
        &mut self,
        name: &str,
        args: serde_json::Value,
    ) -> Result<Result<Vec<u8>, String>, ScriptAbort> {
        Ok(match self.dispatch(name, args)? {
            Dispatched::Refused(v) => Err(v["text"].as_str().unwrap_or_default().to_string()),
            Dispatched::Ran(r) => match r.payload {
                Payload::Inline { bytes, .. } if r.outcome == Outcome::Ok => Ok(bytes),
                other => Err(payload_text(&other)),
            },
        })
    }
}
