#![cfg(test)]

use super::*;

#[test]
fn max_model_calls_rejects_below_floor() {
    assert!(MaxModelCalls::new(2).is_err());
    assert!(MaxModelCalls::new(MIN_MAX_MODEL_CALLS).is_ok());
}

#[test]
fn compaction_rejects_above_one() {
    assert!(CompactionMaxCalls::new(2).is_err());
    assert!(CompactionMaxCalls::new(1).is_ok());
}

#[test]
fn unknown_event_field_is_rejected() {
    let raw = r#"{"kind":"not_a_kind","body":{}}"#;
    assert!(matches!(
        decode_body(raw.as_bytes()),
        Err(DecodeError::UnknownKind(_))
    ));
}

#[test]
fn capability_result_round_trips() {
    let body = EventBody::CapabilityResult {
        effect: EffectId::new(
            SessionId::from_raw(1),
            EpochId::INITIAL,
            Seq::from_raw(3),
            EffectPath::root(0),
        ),
        capability: CapabilityId::RunCode,
        outcome: Outcome::Ok,
        payload: Payload::inline_text("ok", Class::Operational),
        classification: Class::Operational,
        trust: Trust::Trusted,
        subtree: None,
        loads: Vec::new(),
        block: BlockIndex::from_raw(0),
        refused: false,
    };
    let bytes = serde_json::to_vec(&body).unwrap();
    let decoded = decode_body(&bytes).unwrap();
    assert_eq!(decoded.kind_name(), "capability_result");
}

#[test]
fn tool_result_is_not_an_event_kind() {
    let raw = r#"{"kind":"tool_result","outcome":"ok"}"#;
    assert!(
        matches!(decode_body(raw.as_bytes()), Err(DecodeError::UnknownKind(k)) if k == "tool_result")
    );
}

#[test]
fn global_cost_sums_self_only() {
    let c = RunCounters {
        self_model_calls: 2,
        subtree_model_calls: 20,
        ..RunCounters::default()
    };
    assert_eq!(c.global_model_cost(), 2);
}

#[test]
fn idempotency_key_is_hierarchical() {
    let a = IdempotencyKey::mint(
        SessionId::from_raw(1),
        EpochId::INITIAL,
        Seq::from_raw(4),
        EffectPath::root(0).child(3),
    );
    let b = IdempotencyKey::mint(
        SessionId::from_raw(1),
        EpochId::INITIAL,
        Seq::from_raw(4),
        EffectPath::root(0).child(4),
    );
    assert_ne!(a.digest(), b.digest());
}

#[test]
fn runtime_compat_current_is_stable() {
    assert_eq!(RuntimeCompatId::current(), RuntimeCompatId::current());
}

#[test]
fn scope_bind_and_globs() {
    let scope = TrustedScope::resolve(
        TenantId::from_raw(1),
        SubjectId::from_raw(2),
        SessionId::from_raw(3),
        vec!["docs/**".into(), "src/*".into(), "exact".into(), "*".into()],
        1024,
    );
    assert_eq!(scope.tenant(), TenantId::from_raw(1));
    assert_eq!(scope.subject(), SubjectId::from_raw(2));
    assert_eq!(scope.session(), SessionId::from_raw(3));
    assert_eq!(scope.byte_cap(), 1024);
    assert!(!scope.globs().is_empty());
    assert!(ScopeBinding::bind(scope.clone(), "docs/a/b").is_ok());
    assert!(ScopeBinding::bind(scope.clone(), "src/lib.rs").is_ok());
    assert!(ScopeBinding::bind(scope.clone(), "exact").is_ok());
    let tight = TrustedScope::resolve(
        TenantId::from_raw(1),
        SubjectId::from_raw(2),
        SessionId::from_raw(3),
        vec!["only".into()],
        1,
    );
    assert_eq!(
        ScopeBinding::bind(tight, "nope").unwrap_err(),
        ScopeRefuse::Outside
    );
    let star = TrustedScope::resolve(
        TenantId::from_raw(1),
        SubjectId::from_raw(2),
        SessionId::from_raw(3),
        vec!["**".into()],
        8,
    );
    assert!(ScopeBinding::bind(star.clone(), "anywhere/nested").is_ok());
    assert!(star.contains_glob("src/api/**"));
    assert!(star
        .narrow(vec!["src/api/**".into()], SessionId::from_raw(9))
        .is_ok());
    assert!(star.narrow(vec![], SessionId::from_raw(9)).is_err());
    let api = TrustedScope::resolve(
        TenantId::from_raw(1),
        SubjectId::from_raw(2),
        SessionId::from_raw(3),
        vec!["src/api/**".into()],
        8,
    );
    assert!(api
        .narrow(vec!["src/**".into()], SessionId::from_raw(9))
        .is_err());
    assert!(api
        .narrow(vec!["src/api/mod.rs".into()], SessionId::from_raw(9))
        .is_ok());
    let open = TrustedScope::resolve(
        TenantId::from_raw(1),
        SubjectId::from_raw(2),
        SessionId::from_raw(3),
        vec![],
        8,
    );
    assert!(open.allows_path("secrets/keys.txt"));
    assert!(!open.contains_glob("secrets/**"));
    assert!(open
        .narrow(vec!["secrets/**".into()], SessionId::from_raw(9))
        .is_err());
}

/// An unscoped scope authorizes its own reads and no delegation.
///
/// `contains_glob` used to read an empty glob list as unrestricted, so a scope
/// resolved without globs would happily mint a child for `secrets/**`. That
/// made the single call that builds a board decide whether any of the
/// narrowing below it meant anything, and an omitted argument there quietly
/// re-granted everything the narrowing exists to prevent.
///
/// `allows_path` deliberately keeps the permissive reading: permitting your own
/// reads and permitting you to mint children are separate powers, and only the
/// second has to be granted explicitly.
#[test]
fn an_unscoped_scope_cannot_mint_children() {
    let unscoped = TrustedScope::resolve(
        TenantId::from_raw(1),
        SubjectId::from_raw(2),
        SessionId::from_raw(3),
        Vec::new(),
        8,
    );
    assert!(unscoped.allows_path("secrets/keys.txt"));
    assert!(!unscoped.contains_glob("secrets/**"));
    assert!(!unscoped.contains_glob("**"));
    assert!(unscoped
        .narrow(vec!["secrets/**".into()], SessionId::from_raw(9))
        .is_err());

    // An explicit `**` is the way to say unrestricted, and it delegates.
    let star = TrustedScope::resolve(
        TenantId::from_raw(1),
        SubjectId::from_raw(2),
        SessionId::from_raw(3),
        vec!["**".into()],
        8,
    );
    assert!(star.contains_glob("secrets/**"));
}

#[test]
fn an_unscoped_scope_can_mint_an_unscoped_child_and_nothing_wider() {
    let unscoped = TrustedScope::resolve(
        TenantId::from_raw(1),
        SubjectId::from_raw(2),
        SessionId::from_raw(3),
        Vec::new(),
        8,
    );
    let child = unscoped.narrow_empty(SessionId::from_raw(9)).unwrap();
    assert!(child.globs().is_empty());
    assert_eq!(child.session(), SessionId::from_raw(9));
    let scoped = TrustedScope::resolve(
        TenantId::from_raw(1),
        SubjectId::from_raw(2),
        SessionId::from_raw(3),
        vec!["docs/**".into()],
        8,
    );
    assert!(scoped.narrow_empty(SessionId::from_raw(9)).is_err());
}

/// The id is a name, and the name is the whole identity: two ids spelled the
/// same are the same capability wherever each was made.
#[test]
fn a_capability_id_is_its_name() {
    for id in CapabilityId::BUILT_IN {
        assert_eq!(CapabilityId::new(id.as_str()), Ok(*id));
        assert_eq!(id.to_string(), id.as_str());
        assert_eq!(format!("{id:?}"), id.as_str());
    }
    assert_eq!(
        CapabilityId::new("load_skill"),
        Ok(CapabilityId::LoadSkill),
        "a built-in is reachable by its name"
    );
    let mine = CapabilityId::new("web_search").unwrap();
    assert_eq!(mine.as_str(), "web_search");
    assert_ne!(mine, CapabilityId::Search);
    assert_eq!(
        CapabilityId::new("web_search"),
        Ok(mine),
        "and a root's own name is the same id every time"
    );
    let longest = "a".repeat(CapabilityId::MAX_LEN);
    assert!(
        CapabilityId::new(&longest).is_ok(),
        "the limit is inclusive"
    );
}

/// The grammar is the OpenAI tool-name grammar's safe subset, so anything
/// accepted here is offerable to a model as-is. The rejections are the
/// shapes a text box or a typo produces.
#[test]
fn a_capability_name_is_snake_case_and_bounded() {
    use InvalidCapabilityName::*;
    assert_eq!(CapabilityId::new(""), Err(Empty));
    assert_eq!(
        CapabilityId::new(&"a".repeat(CapabilityId::MAX_LEN + 1)),
        Err(TooLong)
    );
    for bad in [
        "Search",
        "web-search",
        "web search",
        "_lead",
        "1st",
        "søk",
        "a.b",
    ] {
        assert_eq!(CapabilityId::new(bad), Err(NotSnakeCase), "{bad:?}");
    }
    assert!(CapabilityId::new("v2_search_01").is_ok());
}

/// The journal stores the name and only the name, so a row written by one
/// binary reads back in another — including one that never linked the
/// capability, which is why the reducer treats an unknown name as an
/// ordinary tool rather than refusing to fold it.
#[test]
fn a_capability_id_round_trips_serde_as_its_name() {
    let mine = CapabilityId::new("web_search").unwrap();
    assert_eq!(serde_json::to_string(&mine).unwrap(), "\"web_search\"");
    assert_eq!(
        serde_json::from_str::<CapabilityId>("\"web_search\"").unwrap(),
        mine
    );
    assert_eq!(
        serde_json::to_string(&CapabilityId::ApplyPatch).unwrap(),
        "\"apply_patch\"",
        "built-ins serialize exactly as the enum did"
    );
    assert!(
        serde_json::from_str::<CapabilityId>("\"Apply Patch\"").is_err(),
        "a malformed name is refused at the boundary, not stored"
    );
}

/// Ordering is by name so a registry lists as a person would read it, and
/// so two ids that compare equal are the same bytes — a `BTreeMap` keyed on
/// the id depends on both.
#[test]
fn capability_ids_order_by_name() {
    let mut ids = [
        CapabilityId::Search,
        CapabilityId::ApplyPatch,
        CapabilityId::new("zzz").unwrap(),
        CapabilityId::AskUser,
    ];
    ids.sort();
    let names: Vec<&str> = ids.iter().map(CapabilityId::as_str).collect();
    assert_eq!(names, ["apply_patch", "ask_user", "search", "zzz"]);
}

#[test]
fn capability_initiators_and_registration_invariants() {
    assert!(Initiator::Either.allows_model());
    assert!(Initiator::Either.allows_principal());
    assert!(!Initiator::Model.allows_principal());
    assert!(!Initiator::Principal.allows_model());
    // The invariant is about the behavior, not the name: a root's own
    // question-asking capability is held to it under any spelling.
    let mut decl = CapabilityDecl::new(CapabilityId::new("confirm").unwrap());
    decl.behavior = Behavior::AsksUser;
    decl.composable = true;
    assert_eq!(
        decl.validate_registration(),
        Err(RegistrationError::ComposableAskUser)
    );
    decl.composable = false;
    assert_eq!(decl.validate_registration(), Ok(()));
}

#[test]
fn payload_and_event_helpers() {
    let inline = Payload::inline_text("hi", Class::CustomerContent);
    assert_eq!(inline.as_text(), Some("hi"));
    assert_eq!(inline.class(), Class::CustomerContent);
    let r = DataRef {
        digest: ContentDigest::digest(b"x"),
        class: Class::Sensitive,
        source_subject: SubjectId::from_raw(1),
    };
    assert_eq!(Payload::Ref(r.clone()).class(), Class::Sensitive);
    assert!(Payload::Tombstone {
        digest: r.digest,
        class: Class::Sensitive,
    }
    .is_tombstone());
    assert_eq!(Class::Operational.join(Class::Sensitive), Class::Sensitive);
    assert!(Class::Sensitive.exceeds(Class::Operational));
    assert_eq!(Trust::Trusted.join(Trust::Untrusted), Trust::Untrusted);
    assert_eq!(Trust::Trusted.join(Trust::Trusted), Trust::Trusted);
    let bodies = [
        EventBody::TimerFired { name: "t".into() },
        EventBody::UserMessage {
            text: Payload::inline_text("u", Class::CustomerContent),
            interrupt: false,
            client_msg_id: ClientMsgId::from_raw(1),
            source: EventSource::Transport,
            attachments: vec![],
        },
        EventBody::Approval {
            gate_id: GateId::from_raw(1),
            approved: true,
            note: None,
            remember: None,
            by: Approver::Principal,
            client_msg_id: ClientMsgId::from_raw(2),
        },
        EventBody::Fork {
            parent: SessionKey::new(
                TenantId::from_raw(1),
                SubjectId::from_raw(1),
                SessionId::from_raw(1),
            ),
            at_seq: Seq::ZERO,
            bundle_inherited: false,
        },
        EventBody::Cancel {
            client_msg_id: ClientMsgId::from_raw(3),
        },
        EventBody::Revert {
            to_seq: Seq::ZERO,
            client_msg_id: ClientMsgId::from_raw(4),
        },
        EventBody::Invoke {
            capability: CapabilityId::Search,
            args: serde_json::json!({}),
            client_msg_id: ClientMsgId::from_raw(5),
        },
        EventBody::Artifact {
            artifact_id: ArtifactId::from_raw(1),
            supersedes: None,
            payload: Payload::inline_text("a", Class::Operational),
        },
        EventBody::ModelTextBlock {
            block: 0,
            text: Payload::inline_text("t", Class::Operational),
            source: EventSource::Model,
            model: None,
        },
        EventBody::ToolCall {
            effect: EffectId::new(
                SessionId::from_raw(1),
                EpochId::INITIAL,
                Seq::ZERO,
                EffectPath::root(0),
            ),
            capability: CapabilityId::Search,
            block: BlockIndex::from_raw(0),
            args: serde_json::json!({}),
            pc_label: FlowLabel::operational_trusted(),
        },
        EventBody::ModelInterrupted {
            cause: InterruptCause::Cancel,
        },
        EventBody::CapabilityResult {
            effect: EffectId::new(
                SessionId::from_raw(1),
                EpochId::INITIAL,
                Seq::ZERO,
                EffectPath::root(0),
            ),
            capability: CapabilityId::Search,
            outcome: Outcome::Ok,
            payload: Payload::inline_text("ok", Class::Operational),
            classification: Class::Operational,
            trust: Trust::Trusted,
            subtree: None,
            loads: Vec::new(),
            block: BlockIndex::from_raw(0),
            refused: false,
        },
        EventBody::BackgroundResult {
            effect: EffectId::new(
                SessionId::from_raw(1),
                EpochId::INITIAL,
                Seq::ZERO,
                EffectPath::root(0),
            ),
            capability: CapabilityId::Search,
            outcome: Outcome::Ok,
            payload: Payload::inline_text("ok", Class::Sensitive),
            classification: Class::Sensitive,
            trust: Trust::Untrusted,
            subtree: None,
        },
        EventBody::Budget {
            budget_kind: BudgetKind::CapabilityCalls,
            remaining: 1,
        },
        EventBody::BudgetReserved {
            child_hint: ChildHint::from_raw(1),
            allowance: BudgetAllowance::new(1, 1),
        },
        EventBody::Epoch {
            pin: EpochPin {
                bundle: BundleHash::from_bytes([1; 32]),
                resolution: ResolutionHash::from_bytes([2; 32]),
                runtime: RuntimeCompatId::current(),
                assignment: None,
                experiment_key: None,
                config_fallback: false,
                build_id: "b".into(),
                resolved_model: "m".into(),
            },
        },
        EventBody::ApprovalRequired {
            gate_id: GateId::from_raw(1),
            effect: EffectId::new(
                SessionId::from_raw(1),
                EpochId::INITIAL,
                Seq::ZERO,
                EffectPath::root(0),
            ),
            capability: CapabilityId::ApplyPatch,
            mode: Approval::Ask,
            offers: None,
        },
        EventBody::ToolBackgrounded {
            effect: EffectId::new(
                SessionId::from_raw(1),
                EpochId::INITIAL,
                Seq::ZERO,
                EffectPath::root(0),
            ),
            client_msg_id: ClientMsgId::from_raw(6),
        },
        EventBody::Terminal {
            disposition: Terminal::Achieved,
            counters: RunCounters::default(),
        },
        EventBody::AuthzRevoked { reason: "r".into() },
        EventBody::QualitySignal(QualitySignal {
            source: SourceId::from_raw(1),
            method: MethodId::from_raw(1),
            method_version: 1,
            applies_through: Seq::ZERO,
            evidence: EvidenceRef::Data(DataRef {
                digest: ContentDigest::digest(b"e"),
                class: Class::Operational,
                source_subject: SubjectId::from_raw(1),
            }),
            signal_kind: SignalKind::Hard,
            confidence: None,
            classification: Class::Operational,
            axis: QualityAxis::Safety,
            passed: true,
        }),
        EventBody::Checkpoint {
            at_seq: Seq::ZERO,
            state_digest: ContentDigest::from_bytes([0; 32]),
        },
        EventBody::DeliveryAck {
            event_id: EventId::from_raw(1),
            result: DeliveryResult::Confirmed,
        },
        EventBody::Compaction {
            through: Seq::from_raw(1),
        },
        EventBody::KnowledgeRecalled {
            recalled: crate::knowledge::Recalled::default(),
            digest: ContentDigest::digest(b""),
        },
    ];
    for body in &bodies {
        let _ = body.kind_name();
        let _ = body.is_input();
        let _ = body.client_msg_id();
        let _ = body.source_class();
    }
    let view = ToolResultView::from_result(
        EffectId::new(
            SessionId::from_raw(1),
            EpochId::INITIAL,
            Seq::ZERO,
            EffectPath::root(0),
        ),
        CapabilityId::Search,
        Outcome::Conflict,
        EventId::from_raw(1),
    );
    assert!(view.is_error);
    assert!(Outcome::Failed.is_error());
    assert!(!Outcome::Ok.is_error());
    assert!(!Outcome::Pending.is_error());
}

#[test]
fn a_user_message_carries_attachments_and_old_rows_default_empty() {
    // An old row with no `attachments` key decodes with an empty vec.
    let old = r#"{"kind":"user_message","body":{"text":{"inline":{"bytes":[104,105],"class":"customer_content"}},"interrupt":false,"client_msg_id":1,"source":"transport"}}"#;
    let body: EventBody = serde_json::from_str(old).unwrap();
    match body {
        EventBody::UserMessage {
            ref attachments, ..
        } => assert!(attachments.is_empty()),
        _ => panic!("expected UserMessage, got {body:?}"),
    }

    // A row with one inline image round-trips.
    let with = EventBody::UserMessage {
        text: Payload::inline_text("look", Class::CustomerContent),
        interrupt: false,
        client_msg_id: ClientMsgId::from_raw(2),
        source: EventSource::Transport,
        attachments: vec![Payload::Inline {
            bytes: vec![1, 2, 3],
            class: Class::CustomerContent,
        }],
    };
    let json = serde_json::to_string(&with).unwrap();
    let back: EventBody = serde_json::from_str(&json).unwrap();
    match back {
        EventBody::UserMessage { attachments, .. } => {
            assert_eq!(attachments.len(), 1);
            match &attachments[0] {
                Payload::Inline { bytes, class } => {
                    assert_eq!(bytes, &vec![1, 2, 3]);
                    assert_eq!(*class, Class::CustomerContent);
                }
                other => panic!("expected inline, got {other:?}"),
            }
        }
        _ => panic!("expected UserMessage"),
    }
}

#[test]
fn ids_paths_budgets_and_quality() {
    let sid = SessionId::from_bytes([1; 16]);
    assert_eq!(sid.raw(), u128::from_be_bytes([1; 16]));
    let path = EffectPath::root(0).child(4);
    assert_eq!(path.segments(), &[0, 4]);
    assert!(path.parent().is_some());
    assert!(EffectPath::root(0).parent().is_none());
    let id = EffectId::new(sid, EpochId::from_raw(2), Seq::from_raw(3), path.clone());
    let key = IdempotencyKey::from_effect(&id);
    assert_eq!(key.session(), sid);
    assert_eq!(key.epoch().raw(), 2);
    assert_eq!(key.seq().raw(), 3);
    assert_eq!(key.path().segments(), &[0, 4]);
    assert_eq!(Seq::ZERO.next().raw(), 1);
    assert_eq!(EpochId::INITIAL.next().raw(), 1);
    assert_eq!(Fence::ZERO.next().raw(), 1);
    assert_eq!(BlockIndex::from_raw(4).raw(), 4);
    assert_eq!(MaxModelCalls::from_valid(2), None);
    let m = MaxModelCalls::from_valid(3).unwrap();
    assert_eq!(m.get(), 3);
    assert_eq!(CompactionMaxCalls::new(1).unwrap().get(), 1);
    let snap = QualitySnapshot::empty(Seq::ZERO);
    assert_eq!(snap.axis(QualityAxis::Safety), AxisStatus::Unknown);
    assert!(!snap.hard_fail());
    let mut fail = snap.clone();
    fail.safety = AxisStatus::Fail;
    assert!(fail.hard_fail());
    fail.safety = AxisStatus::Unknown;
    fail.budget = AxisStatus::Fail;
    assert!(fail.hard_fail());
    let mut counters = RunCounters::default();
    counters.add_self_model();
    counters.add_self_tool();
    counters.add_subtree(RunCounters {
        self_model_calls: 2,
        self_tool_executions: 3,
        ..RunCounters::default()
    });
    assert_eq!(counters.subtree_model_calls, 2);
    let label = FlowLabel::operational_trusted();
    assert!(!label.is_untrusted_control());
    assert!(!label.exceeds_ceiling(label));
    let joined = DispatchRequest {
        effect: id,
        capability: CapabilityId::Search,
        args: serde_json::json!({}),
        initiator_is_model: true,
        nested: false,
        pc_label: label,
        arg_label: FlowLabel {
            class: Class::Sensitive,
            trust: Trust::Untrusted,
        },
        classification_ceiling: Class::Sensitive,
        mutating: false,
        block: BlockIndex::from_raw(0),
    }
    .joined_label();
    assert_eq!(joined.trust, Trust::Untrusted);
    assert_eq!(ContentDigest::digest(b"a").hex().len(), 64);
    assert_eq!(
        EpochPin {
            bundle: BundleHash::from_bytes([1; 32]),
            resolution: ResolutionHash::from_bytes([2; 32]),
            runtime: RuntimeCompatId::current(),
            assignment: None,
            experiment_key: None,
            config_fallback: false,
            build_id: "b".into(),
            resolved_model: "m".into(),
        }
        .acquire_allowed(RuntimeCompatId::current(), true),
        CompatDecision::Compatible
    );
}

/// The six readings this type replaced disagreed about exactly these inputs.
/// A server URL is the one that mattered: `Knowledge::open` had no `postgres`
/// check, so this string reached `Connection::open` as a path.
#[test]
fn a_server_url_is_never_a_path() {
    let pg = Dsn::parse("postgres://user:pw@host/db");
    assert_eq!(pg, Dsn::Remote("postgres://user:pw@host/db".into()));
    assert_eq!(pg.sqlite_path(), None, "must not be opened as a file");
    assert_eq!(pg.sidecar(".prompts.json"), None);
    assert!(
        !pg.is_ephemeral(),
        "a server persists; it just has no sidecar"
    );
    assert!(
        !format!("{pg}").contains("pw"),
        "Display must not leak the password"
    );
    let ddb = Dsn::parse("dynamodb://golem?bucket=blobs");
    assert_eq!(ddb, Dsn::Remote("dynamodb://golem?bucket=blobs".into()));
    assert_eq!(ddb.sidecar(".prompts.json"), None);
}

/// Both memory forms are ephemeral, and they are still different backends —
/// the journal opens a MemoryJournal for one and sqlite for the other.
#[test]
fn the_two_memory_forms_stay_distinct() {
    for raw in ["", "  ", "memory", "memory:anything"] {
        assert_eq!(Dsn::parse(raw), Dsn::Memory, "{raw}");
    }
    for raw in ["sqlite::memory:", "sqlite://:memory:", ":memory:"] {
        assert_eq!(Dsn::parse(raw), Dsn::SqliteMemory, "{raw}");
    }
    assert!(Dsn::parse("memory").is_ephemeral());
    assert!(Dsn::parse("sqlite::memory:").is_ephemeral());
    assert_ne!(Dsn::parse("memory"), Dsn::parse("sqlite::memory:"));
    // An empty path is not a file. The journal used to refuse it; now there is
    // nothing to refuse.
    assert_eq!(Dsn::parse("sqlite:"), Dsn::Memory);
    assert_eq!(Dsn::parse("sqlite://"), Dsn::Memory);
}

#[test]
fn a_file_dsn_strips_its_prefix_and_keeps_its_path() {
    assert_eq!(
        Dsn::parse("sqlite://data/golem.db").sqlite_path(),
        Some("data/golem.db")
    );
    assert_eq!(
        Dsn::parse("sqlite:golem.db").sqlite_path(),
        Some("golem.db")
    );
    assert_eq!(Dsn::parse("golem.db").sqlite_path(), Some("golem.db"));
    assert!(!Dsn::parse("golem.db").is_ephemeral());
}

/// A sidecar is a bare filename built out of an allowlist, so neither a
/// traversal nor a shell character in the DSN can steer the write.
#[test]
fn a_sidecar_drops_the_directory_and_refuses_anything_odd() {
    assert_eq!(
        Dsn::parse("sqlite://data/golem.db").sidecar(".prompts.json"),
        Some("golem.db.prompts.json".into()),
        "the directory is dropped, so the write lands beside the process"
    );
    for hostile in [
        "sqlite://../../etc/passwd",
        "sqlite://data/../golem.db",
        "sqlite:golem.db\0",
        "sqlite:bad name.db",
        "sqlite:$(whoami).db",
        "sqlite:data/:memory:cache.db",
    ] {
        assert_eq!(
            Dsn::parse(hostile).sidecar(".cassettes.json"),
            None,
            "{hostile}"
        );
    }
    // Neither memory form gets one, which is why nothing is persisted for a
    // session that is itself not persisted.
    assert_eq!(Dsn::parse("memory").sidecar(".prompts.json"), None);
    assert_eq!(Dsn::parse("sqlite::memory:").sidecar(".prompts.json"), None);
}

/// `EventKind::all` is written by hand, so it can fall behind the enum it
/// claims to enumerate. Serde round-trips every variant through its wire
/// name: a kind missing from `all` never gets checked, and a name that
/// disagrees with `#[serde(rename_all)]` fails here rather than in a journal.
#[test]
fn every_event_kind_is_listed_and_round_trips() {
    use crate::types::EventKind;

    assert_eq!(
        EventKind::all().len(),
        31,
        "a new EventBody variant needs a line in EventKind::all"
    );
    for kind in EventKind::all() {
        let wire = serde_json::to_string(kind).expect("kind serializes");
        assert_eq!(
            wire,
            format!("\"{}\"", kind.as_str()),
            "as_str must agree with the serde name"
        );
        let back: EventKind = serde_json::from_str(&wire).expect("kind deserializes");
        assert_eq!(back, *kind);
    }
}

/// Journals written before `ModelTextBlock::model` existed have no such field.
/// `#[serde(default)]` is what lets them still load; without it every row
/// already on disk would fail to decode and the session would be unreadable.
#[test]
fn a_model_text_block_written_before_attribution_still_loads() {
    let current = EventBody::ModelTextBlock {
        block: 0,
        text: Payload::inline_text("hello", Class::Operational),
        source: EventSource::Model,
        model: Some("anthropic.claude-opus-5".into()),
    };
    // Drop the field, the way a row written before it existed would not have
    // one. Derived from the live shape so this cannot drift from `Payload`.
    let mut json: serde_json::Value = serde_json::to_value(&current).expect("an event serializes");
    let removed = json["body"]
        .as_object_mut()
        .expect("a struct variant")
        .remove("model");
    assert!(removed.is_some(), "the field is there to remove");

    let body: EventBody = serde_json::from_value(json).expect("an older row still decodes");
    match body {
        EventBody::ModelTextBlock { model, text, .. } => {
            assert_eq!(model, None, "absent means unattributed, not empty");
            assert_eq!(text.as_text(), Some("hello"));
        }
        other => panic!("wrong variant: {other:?}"),
    }
}

/// A row written before delegation existed has no `subtree` key at all. It
/// must decode to exactly what it always did rather than failing.
///
/// The surgery is textual because a round trip through [`serde_json::Value`]
/// reorders the keys — see
/// [`an_event_body_only_decodes_when_its_tag_comes_first`].
#[test]
fn a_capability_result_written_before_subtree_still_loads() {
    let current = EventBody::CapabilityResult {
        effect: EffectId::new(
            SessionId::from_raw(1),
            EpochId::INITIAL,
            Seq::from_raw(1),
            EffectPath::root(0),
        ),
        capability: CapabilityId::SearchDocs,
        outcome: Outcome::Ok,
        payload: Payload::inline_text("hit", Class::Operational),
        classification: Class::Operational,
        trust: Trust::Untrusted,
        subtree: None,
        loads: Vec::new(),
        block: BlockIndex::from_raw(0),
        refused: false,
    };
    // Derived from the live shape so this cannot drift from the variant.
    let wire = serde_json::to_string(&current).expect("serializes");
    let older = wire.replace(",\"subtree\":null", "");
    assert_ne!(older, wire, "the field was there to remove");

    let body: EventBody = serde_json::from_str(&older).expect("an older row still decodes");
    assert_eq!(
        body, current,
        "absent means no sub agent, not a decode error"
    );
}

/// A row written before tool search existed has no `loads` key at all. It
/// must decode to exactly what it always did rather than failing.
#[test]
fn a_capability_result_written_before_loads_still_loads() {
    let current = EventBody::CapabilityResult {
        effect: EffectId::new(
            SessionId::from_raw(1),
            EpochId::INITIAL,
            Seq::from_raw(1),
            EffectPath::root(0),
        ),
        capability: CapabilityId::SearchDocs,
        outcome: Outcome::Ok,
        payload: Payload::inline_text("hit", Class::Operational),
        classification: Class::Operational,
        trust: Trust::Untrusted,
        subtree: None,
        loads: Vec::new(),
        block: BlockIndex::from_raw(0),
        refused: false,
    };
    // Derived from the live shape so this cannot drift from the variant.
    let wire = serde_json::to_string(&current).expect("serializes");
    assert!(
        !wire.contains("\"loads\""),
        "empty loads omits the field: {wire}"
    );

    let body: EventBody = serde_json::from_str(&wire).expect("an older row still decodes");
    assert_eq!(
        body, current,
        "absent means nothing loaded, not a decode error"
    );
}

/// The same for the background path, which gained the field at the same time.
#[test]
fn a_background_result_written_before_subtree_still_loads() {
    let current = EventBody::BackgroundResult {
        effect: EffectId::new(
            SessionId::from_raw(1),
            EpochId::INITIAL,
            Seq::from_raw(1),
            EffectPath::root(0),
        ),
        capability: CapabilityId::SearchDocs,
        outcome: Outcome::Ok,
        payload: Payload::inline_text("hit", Class::Operational),
        classification: Class::Operational,
        trust: Trust::Untrusted,
        subtree: None,
    };
    let wire = serde_json::to_string(&current).expect("serializes");
    let older = wire.replace(",\"subtree\":null", "");
    assert_ne!(older, wire, "the field was there to remove");
    let body: EventBody = serde_json::from_str(&older).expect("an older row still decodes");
    assert_eq!(body, current);
}

/// A constraint on every journal adapter, found while adding a field.
///
/// `EventBody` is adjacently tagged. When `body` arrives before `kind`, serde
/// does not yet know which variant to build, so it buffers the content into
/// its internal `Content` type — which has no `u128` case, and every id here
/// is a `u128`. The row then fails to decode with "u128 is not supported".
///
/// So an adapter must persist the bytes `to_string` produced. Anything that
/// normalises the JSON through a map — [`serde_json::Value`] sorts keys, and
/// `b` sorts before `k` — writes rows that cannot be read back.
#[test]
fn an_event_body_only_decodes_when_its_tag_comes_first() {
    let body = EventBody::CapabilityResult {
        effect: EffectId::new(
            SessionId::from_raw(1),
            EpochId::INITIAL,
            Seq::from_raw(1),
            EffectPath::root(0),
        ),
        capability: CapabilityId::SearchDocs,
        outcome: Outcome::Ok,
        payload: Payload::inline_text("hit", Class::Operational),
        classification: Class::Operational,
        trust: Trust::Untrusted,
        subtree: None,
        loads: Vec::new(),
        block: BlockIndex::from_raw(0),
        refused: false,
    };
    let wire = serde_json::to_string(&body).expect("serializes");
    assert!(
        wire.starts_with("{\"kind\":"),
        "the tag is written first: {wire}"
    );
    assert_eq!(
        serde_json::from_str::<EventBody>(&wire).expect("decodes"),
        body
    );

    // The reordering a Value round trip performs, and what it costs.
    let reordered = serde_json::to_value(&body).expect("to_value").to_string();
    assert!(reordered.starts_with("{\"body\":"), "keys got sorted");
    assert!(
        serde_json::from_str::<EventBody>(&reordered).is_err(),
        "tag-last does not decode, so adapters must not normalise through a map"
    );
}

#[test]
fn a_scope_authors_no_app_until_given_one_and_narrowing_keeps_it() {
    let scope = TrustedScope::resolve(
        TenantId::from_raw(1),
        SubjectId::from_raw(2),
        SessionId::from_raw(3),
        vec!["widgets/**".into(), "page.yaml".into()],
        1024,
    );
    assert_eq!(scope.app(), None);
    let app = AppId::parse("shop").unwrap();
    let scope = scope.with_app(app.clone());
    assert_eq!(scope.app(), Some(&app));
    let child = scope
        .narrow(vec!["widgets/**".into()], SessionId::from_raw(4))
        .unwrap();
    assert_eq!(child.app(), Some(&app), "a delegate authors the same app");
}

/// `TrustedScope` is journaled. A row written before the field existed must
/// still decode, and a scope with no app must serialize as it always did.
#[test]
fn a_scope_without_an_app_reads_and_writes_as_before() {
    let scope = TrustedScope::resolve(
        TenantId::from_raw(1),
        SubjectId::from_raw(2),
        SessionId::from_raw(3),
        Vec::new(),
        0,
    );
    let json = serde_json::to_value(&scope).unwrap();
    assert!(json.get("app").is_none(), "no key for no app: {json}");
    assert_eq!(serde_json::from_value::<TrustedScope>(json).unwrap(), scope);

    let with = scope.with_app(AppId::parse("shop").unwrap());
    let json = serde_json::to_value(&with).unwrap();
    assert_eq!(json["app"], "shop");
    assert_eq!(serde_json::from_value::<TrustedScope>(json).unwrap(), with);
}

/// A fork's own row says where its history came from. The parent's journal
/// is never written, so the child is the only place this can be recorded.
#[test]
fn a_fork_row_names_its_parent_on_the_wire() {
    let parent = SessionKey::new(
        TenantId::from_raw(1),
        SubjectId::from_raw(2),
        SessionId::from_raw(3),
    );
    let body = EventBody::Fork {
        parent,
        at_seq: Seq::from_raw(4),
        bundle_inherited: true,
    };
    let json = serde_json::to_value(&body).unwrap();
    assert_eq!(json["kind"], "fork");
    assert_eq!(json["body"]["at_seq"], 4);
    assert!(json["body"].get("parent").is_some(), "{json}");
    assert!(json["body"].get("child").is_none(), "{json}");
    let wire = serde_json::to_string(&body).unwrap();
    assert_eq!(serde_json::from_str::<EventBody>(&wire).unwrap(), body);
}

/// A declaration says whether a device runs it, and one written before the
/// field existed still reads as "no".
#[test]
fn a_device_declaration_round_trips_and_an_old_one_still_loads() {
    let mut decl = CapabilityDecl::new(CapabilityId::new("take_photo").unwrap());
    decl.composable = false;
    decl.device = Some(Device {
        route: DeviceRoute::Pinned,
        timeout_ms: Some(30_000),
    });
    let json = serde_json::to_string(&decl).unwrap();
    assert_eq!(serde_json::from_str::<CapabilityDecl>(&json).unwrap(), decl);
    assert!(json.contains("\"pinned\""), "got {json}");

    let fan = Device {
        route: DeviceRoute::FanOut,
        timeout_ms: None,
    };
    let fan_json = serde_json::to_string(&fan).unwrap();
    assert!(fan_json.contains("\"fan_out\""), "got {fan_json}");
    assert_eq!(serde_json::from_str::<Device>(&fan_json).unwrap(), fan);
    assert_eq!(
        serde_json::from_str::<Device>(r#"{"route":"fan_out"}"#).unwrap(),
        fan
    );
    assert_eq!(
        serde_json::from_str::<Device>(r#"{"route":"pinned"}"#)
            .unwrap()
            .timeout_ms,
        None
    );

    let plain = CapabilityDecl::new(CapabilityId::new("take_photo").unwrap());
    let old = serde_json::to_string(&plain).unwrap();
    assert!(
        !old.contains("device"),
        "a declaration without a device serializes as it always did: {old}"
    );
    assert_eq!(
        serde_json::from_str::<CapabilityDecl>(&old).unwrap().device,
        None
    );
}

/// A phone can run a plain tool. It cannot answer a question, be a sub
/// agent, or be called from inside a program.
#[test]
fn registration_refuses_a_device_capability_that_composes_or_is_not_a_tool() {
    let mut decl = CapabilityDecl::new(CapabilityId::new("take_photo").unwrap());
    decl.device = Some(Device {
        route: DeviceRoute::FanOut,
        timeout_ms: None,
    });
    decl.composable = true;
    assert_eq!(
        decl.validate_registration(),
        Err(RegistrationError::ComposableDevice)
    );
    decl.composable = false;
    for behavior in [Behavior::AsksUser, Behavior::Delegates, Behavior::Composes] {
        decl.behavior = behavior;
        assert_eq!(
            decl.validate_registration(),
            Err(RegistrationError::DeviceNotATool),
            "{behavior:?}"
        );
    }
    decl.behavior = Behavior::Tool;
    assert_eq!(decl.validate_registration(), Ok(()));
}

fn result_body(loads: Vec<CapabilityId>) -> EventBody {
    EventBody::CapabilityResult {
        effect: EffectId::new(
            SessionId::from_raw(1),
            EpochId::INITIAL,
            Seq::from_raw(3),
            EffectPath::root(0),
        ),
        capability: CapabilityId::RunCode,
        outcome: Outcome::Ok,
        payload: Payload::inline_text("ok", Class::Operational),
        classification: Class::Operational,
        trust: Trust::Trusted,
        subtree: None,
        loads,
        block: BlockIndex::from_raw(0),
        refused: false,
    }
}

/// A result that loaded nothing serializes exactly as rows did before
/// `loads` existed, so an old row and a new one are the same bytes.
#[test]
fn a_result_that_loads_nothing_writes_no_loads_field() {
    let json = serde_json::to_string(&result_body(Vec::new())).unwrap();
    assert!(!json.contains("\"loads\""), "{json}");
    match decode_body(json.as_bytes()).unwrap() {
        EventBody::CapabilityResult { loads, .. } => assert!(loads.is_empty()),
        other => panic!("decoded as {other:?}"),
    }
}

#[test]
fn a_result_that_loads_tools_round_trips() {
    let body = result_body(vec![CapabilityId::from_static("run_kpi")]);
    let bytes = serde_json::to_vec(&body).unwrap();
    assert_eq!(decode_body(&bytes).unwrap(), body);
}

#[test]
fn tools_unloaded_is_its_own_kind() {
    let body = EventBody::ToolsUnloaded {
        tools: vec![CapabilityId::from_static("run_kpi")],
        decision_seq: Some(Seq::from_raw(1)),
    };
    assert_eq!(body.kind_name(), "tools_unloaded");
    assert!(EventKind::all().contains(&EventKind::ToolsUnloaded));
    assert!(!body.is_input());
    let bytes = serde_json::to_vec(&body).unwrap();
    assert_eq!(decode_body(&bytes).unwrap(), body);
}

#[test]
fn a_legacy_tools_unloaded_row_defaults_its_decision_sequence() {
    let raw = r#"{"kind":"tools_unloaded","body":{"tools":["run_kpi"]}}"#;
    assert_eq!(
        decode_body(raw.as_bytes()).unwrap(),
        EventBody::ToolsUnloaded {
            tools: vec![CapabilityId::from_static("run_kpi")],
            decision_seq: None,
        }
    );
}
