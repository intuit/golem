//! One contract, checked against every adapter.
//!
//! The rules here are the ones a capability relies on when it runs code: that
//! output comes back, that a non-zero exit is a result rather than a harness
//! error, and that the environment the program sees is the one it was handed
//! and nothing else. An adapter that quietly disagreed about any of them
//! would be the one a deployment actually runs, so every adapter is held to
//! this suite rather than to whatever its own tests happened to cover.
//!
//! [`suite`] assumes `program` is POSIX shell text, which is what every
//! adapter behind this port executes today. It does not, and cannot, check
//! the isolation obligations in the [module documentation](crate::sandbox) —
//! no in-process assertion can tell a hypervisor boundary from its absence.

#![allow(clippy::unwrap_used)]

use std::collections::BTreeMap;

use crate::sandbox::{SandboxError, SandboxPort};
use crate::types::{
    ScopeBinding, ServiceId, SessionId, SessionKey, SubjectId, TenantId, TreeRef, TrustedScope,
};

fn session() -> SessionKey {
    SessionKey::new(
        TenantId::from_raw(1),
        SubjectId::from_raw(1),
        SessionId::from_raw(1),
    )
}

fn conformance_scope(session: SessionId) -> TrustedScope {
    TrustedScope::resolve(
        TenantId::from_raw(1),
        SubjectId::from_raw(1),
        session,
        vec!["**".to_string()],
        4096,
    )
}

/// Run every execution rule against one adapter that can execute.
///
/// Adapters that execute nothing are covered by [`refuses_every_run`].
pub fn suite<S: SandboxPort>(s: &S) {
    // Standard output comes back. It is the only channel a capability has for
    // reading what the program produced.
    let out = s.run(session(), "echo ok", &BTreeMap::new()).unwrap();
    assert!(out.contains("ok"), "stdout was not captured, got {out:?}");

    // A program that exits non-zero is a result the calling capability
    // branches on — a failing test suite is an answer, not a harness fault —
    // so it arrives as Failed rather than as a refusal.
    let err = s.run(session(), "exit 3", &BTreeMap::new()).unwrap_err();
    assert!(
        matches!(err, SandboxError::Failed(_)),
        "a non-zero exit is Failed, got {err:?}"
    );

    the_environment_is_exactly_what_was_passed(s);
}

/// `env` is the complete environment, not an addition to a previous one.
///
/// What is *not* checked here is inheritance from the host process, even
/// though that is the more security-relevant half of the same rule. Reading
/// the harness environment to compare against is banned inside this crate,
/// and the obvious cheap version is wrong anyway: started with an empty
/// environment a shell assigns itself a default `PATH`, and bash fills
/// `SHELL` from the passwd entry, so both come back matching the host
/// without anything having been inherited. An adapter's own tests are the
/// place for that one, where the host value is known.
pub fn the_environment_is_exactly_what_was_passed<S: SandboxPort>(s: &S) {
    // What was passed is visible.
    let mut env = BTreeMap::new();
    env.insert("GOLEM_CONFORMANCE".to_string(), "visible".to_string());
    let out = s.run(session(), "echo $GOLEM_CONFORMANCE", &env).unwrap();
    assert!(
        out.contains("visible"),
        "a passed variable did not reach the program, got {out:?}"
    );

    // And it is gone on the next run. An adapter that kept one process, or
    // one environment, alive across calls would let a value handed to one
    // capability be read by the next — including after a delegated child
    // narrowed the scope it was supposed to run under.
    let out = s
        .run(session(), "echo \"[$GOLEM_CONFORMANCE]\"", &BTreeMap::new())
        .unwrap();
    assert_eq!(
        out.trim(),
        "[]",
        "a variable from an earlier run survived into a later one, got {out:?}"
    );
}

/// Hold a fail-closed adapter to refusing every program with `expected`.
///
/// A sandbox that cannot confirm its isolation refuses rather than falling
/// back to something weaker, so "not built yet" and "backing service down"
/// are the same answer to a caller. [`NoExec`](crate::sandbox::NoExec) is the
/// same shape: it refuses because the agent should never execute at all.
pub fn refuses_every_run<S: SandboxPort>(s: &S, expected: &SandboxError) {
    for program in ["echo ok", "exit 3", ""] {
        assert_eq!(
            &s.run(session(), program, &BTreeMap::new()).unwrap_err(),
            expected
        );
    }
}

/// Run every file rule against one adapter that holds a tree.
///
/// Adapters that hold none are covered by [`refuses_every_read_write`].
///
/// What is *not* checked here is durability across adapter instances. An
/// in-memory store loses everything when dropped and a directory-backed one
/// does not, and both are conforming — the port says where bytes are, not how
/// long they last. Durability is an obligation on the artifact boundary
/// instead, where something outliving the box has to resolve the address.
pub fn file_suite<S: SandboxPort>(s: &S) {
    let scope = conformance_scope(session().session);

    // What was written comes back. It is the only channel a capability has
    // for reading what it authored.
    let at = ScopeBinding::bind(scope.clone(), "src/a.rs").unwrap();
    s.write(&at, "first").unwrap();
    assert_eq!(
        s.read(&at).unwrap(),
        "first",
        "a written path did not read back"
    );

    // Writing an existing path replaces it. `apply_patch` is a whole-file
    // overwrite, so an adapter that appended would silently corrupt every
    // patch after the first.
    s.write(&at, "second").unwrap();
    assert_eq!(
        s.read(&at).unwrap(),
        "second",
        "a second write did not replace the first"
    );

    // A path that was never written is a miss, not an empty string. A
    // capability distinguishing "absent" from "empty" is the difference
    // between creating a file and truncating one.
    let absent = ScopeBinding::bind(scope.clone(), "src/never.rs").unwrap();
    assert!(
        s.read(&absent).is_err(),
        "reading an unwritten path invented one"
    );

    // `list` sees what was written, and filters by glob.
    let nested = ScopeBinding::bind(scope.clone(), "docs/x.md").unwrap();
    s.write(&nested, "doc").unwrap();
    let all = s.list(&scope, "**").unwrap();
    assert!(all.contains(&"src/a.rs".to_string()), "list missed a write");
    assert!(
        all.contains(&"docs/x.md".to_string()),
        "list missed a write"
    );
    let only_src = s.list(&scope, "src/**").unwrap();
    assert!(only_src.contains(&"src/a.rs".to_string()));
    assert!(
        !only_src.contains(&"docs/x.md".to_string()),
        "list ignored its glob"
    );

    // `list` never returns a path the scope would refuse. The caller binds
    // each result anyway, but an adapter that leaked one would be answering a
    // question it was not asked.
    let narrow = TrustedScope::resolve(
        TenantId::from_raw(1),
        SubjectId::from_raw(1),
        session().session,
        vec!["src/**".to_string()],
        4096,
    );
    assert!(
        !s.list(&narrow, "**")
            .unwrap()
            .contains(&"docs/x.md".to_string()),
        "list returned a path outside the scope it was given"
    );

    // A tree belongs to one session. The port's lifetime rule is per session
    // and an adapter sharing one store across them would break it invisibly.
    let other = conformance_scope(SessionId::from_raw(2));
    assert!(
        !s.list(&other, "**")
            .unwrap()
            .contains(&"src/a.rs".to_string()),
        "a second session saw the first session's tree"
    );

    // An address this box issued can be returned to. This is what a revert,
    // a takeover, a fork, and a session resuming over a tree that moved
    // underneath it all reduce to, so an adapter that addressed a tree and
    // could not get back to it leaves every one of those with no mechanism.
    let built = s.snapshot(session()).unwrap();
    s.write(&at, "third").unwrap();
    s.reconcile(session(), &built).unwrap();
    assert_eq!(
        s.read(&at).unwrap(),
        "second",
        "reconciling to an address this box issued did not restore its tree"
    );

    // A path that did not exist at the address is gone afterwards, not merely
    // reverted where it overlaps. Leaving it behind makes the restored tree a
    // mixture of two builds, and the next `snapshot` addresses the mixture as
    // though the session had authored it.
    let after = ScopeBinding::bind(scope.clone(), "src/after.rs").unwrap();
    s.write(&after, "written after the address was issued")
        .unwrap();
    s.reconcile(session(), &built).unwrap();
    assert!(
        s.read(&after).is_err(),
        "a path written after the address survived being reconciled away"
    );
    assert!(
        !s.list(&scope, "**")
            .unwrap()
            .contains(&"src/after.rs".to_string()),
        "a path written after the address is still in the addressed tree"
    );

    // And one it never issued is refused, rather than answered with an empty
    // tree that reads like a successful restore.
    assert!(
        s.reconcile(session(), &TreeRef::new("not-an-address-this-box-gave"))
            .is_err(),
        "an unknown address was accepted"
    );
}

/// Hold an adapter that holds no tree to refusing every file operation.
///
/// The reasons differ — never executes, isolation not deployed, executes but
/// owns no directory — and a caller cannot tell them apart, which is the same
/// property [`refuses_every_run`] pins for the execution half.
pub fn refuses_every_read_write<S: SandboxPort>(s: &S, expected: &SandboxError) {
    let scope = conformance_scope(session().session);
    let at = ScopeBinding::bind(scope.clone(), "src/a.rs").unwrap();
    assert_eq!(&s.read(&at).unwrap_err(), expected);
    assert_eq!(&s.write(&at, "x").unwrap_err(), expected);
    assert_eq!(&s.list(&scope, "**").unwrap_err(), expected);
}

/// Hold a fail-closed adapter to refusing every service operation.
pub fn refuses_every_serve<S: SandboxPort>(s: &S, expected: &SandboxError) {
    let session = session();
    let env = BTreeMap::new();
    assert_eq!(
        &s.serve(session, ServiceId::DevServer, &env).unwrap_err(),
        expected
    );
    assert_eq!(
        &s.service_status(session, ServiceId::DevServer).unwrap_err(),
        expected
    );
    assert_eq!(&s.snapshot(session).unwrap_err(), expected);
    s.stop(session, ServiceId::DevServer).unwrap();
}
