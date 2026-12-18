//! Every rule of `Limits::check_envelope` (applied to each message a node sends or receives), each
//! refusing for its own reason: which field is too large, or which invariant is invalid.

use swarm_core::limits::{LatentPolicy, Limits};
use swarm_core::protocol::*;

/// One edit that makes one field of an evidence reference too long.
type RefEdit = fn(&mut EvidenceRef);

fn env(body: Body) -> Envelope {
    let sender = AgentId::new("s");
    Envelope {
        protocol_version: PROTOCOL_VERSION,
        id: MessageId::derive(&sender, 0, 1),
        correlation: None,
        task: TaskId::new("t"),
        sender: AgentAddr {
            agent: sender,
            node: NodeId::local_named("n"),
        },
        recipient: AgentId::new("r"),
        origin_state: StateStamp::default(),
        order: Ordering { seq: 1, lamport: 1 },
        sent_at_ms: 0,
        expires_at_ms: None,
        deadline_ms: None,
        body,
        latent: None,
    }
}

fn evidence(span: Option<Span>, size: u64) -> EvidenceRef {
    EvidenceRef {
        hash: ContentHash::of(b"doc"),
        size,
        media_type: "text".into(),
        source: SourceRef {
            holder: NodeId::local_named("n"),
            agent: AgentId::new("s"),
            shard: "s0".into(),
            doc: "d".into(),
        },
        span,
    }
}

fn fact(key: &str) -> FactRequest {
    FactRequest {
        key: key.into(),
        topic: "top".into(),
        query: "q".into(),
        needs: vec![],
    }
}

fn finding(summary: &str, refs: Vec<EvidenceRef>) -> Body {
    Body::Finding(Finding {
        fact: "f".into(),
        summary: summary.into(),
        refs,
    })
}

fn delegate(question: &str, facts: Vec<FactRequest>, payload: Vec<PayloadItem>) -> Body {
    Body::Delegate(Delegate {
        question: question.into(),
        facts,
        depth_budget: 1,
        payload,
    })
}

fn item(text: &str, span: Span) -> PayloadItem {
    PayloadItem {
        fact: "f".into(),
        reference: evidence(Some(span), 64),
        text: text.into(),
    }
}

/// Small bounds so each rule is reached with short values: ids 4 bytes, texts 8, two of each list.
fn tight() -> Limits {
    Limits {
        max_text_bytes: 8,
        max_id_bytes: 4,
        max_refs: 2,
        max_facts: 2,
        max_payload_items: 2,
        max_payload_item_bytes: 8,
        max_artifact_bytes: 64,
        ..Limits::default()
    }
}

#[track_caller]
fn ok(env: &Envelope) {
    if let Err(e) = tight().check_envelope(env, &LatentPolicy::default()) {
        panic!("expected {:?} to pass, got {e:?}", env.body.kind());
    }
}

#[track_caller]
fn too_large(env: &Envelope, field: &str) {
    match tight().check_envelope(env, &LatentPolicy::default()) {
        Err(RejectReason::TooLarge { what, .. }) => assert_eq!(what, field),
        other => panic!("expected {field} too large, got {other:?}"),
    }
}

#[track_caller]
fn invalid(env: &Envelope, message: &str) {
    match tight().check_envelope(env, &LatentPolicy::default()) {
        Err(RejectReason::Invalid(m)) => assert_eq!(m, message),
        other => panic!("expected invalid {message:?}, got {other:?}"),
    }
}

#[test]
fn every_id_and_text_field_has_its_own_bound_and_the_bound_is_inclusive() {
    let at = |n: usize| "x".repeat(n);
    // at the bound: accepted
    ok(&env(Body::Observation(Observation {
        key: at(4),
        text: at(8),
        refs: vec![],
    })));
    let cases: Vec<(&str, Envelope)> = vec![
        (
            "key",
            env(Body::Observation(Observation {
                key: at(5),
                text: "t".into(),
                refs: vec![],
            })),
        ),
        (
            "text",
            env(Body::Observation(Observation {
                key: "k".into(),
                text: at(9),
                refs: vec![],
            })),
        ),
        (
            "fact",
            env(Body::Finding(Finding {
                fact: at(5),
                summary: "s".into(),
                refs: vec![],
            })),
        ),
        ("summary", env(finding(&at(9), vec![]))),
        ("question", env(delegate(&at(9), vec![], vec![]))),
        ("fact key", env(delegate("q", vec![fact(&at(5))], vec![]))),
        (
            "topic",
            env(delegate(
                "q",
                vec![FactRequest {
                    topic: at(5),
                    ..fact("k")
                }],
                vec![],
            )),
        ),
        (
            "query",
            env(delegate(
                "q",
                vec![FactRequest {
                    query: at(9),
                    ..fact("k")
                }],
                vec![],
            )),
        ),
        (
            "fact",
            env(Body::EvidenceResponse(EvidenceResponse {
                fact: at(5),
                refs: vec![],
                unresolved: vec![],
            })),
        ),
        ("reason", env(Body::Cancel(Cancel { reason: at(9) }))),
        (
            "key",
            env(Body::Progress(Progress {
                key: at(5),
                permille: 1,
                note: "n".into(),
            })),
        ),
        (
            "note",
            env(Body::Progress(Progress {
                key: "k".into(),
                permille: 1,
                note: at(9),
            })),
        ),
        (
            "summary",
            env(Body::Result(TaskResult {
                status: ResultStatus::Completed,
                summary: at(9),
                resolved: vec![],
                unresolved: vec![],
            })),
        ),
        (
            "fact",
            env(Body::Correction(Correction {
                fact: at(5),
                supersedes: ContentHash::of(b"x"),
                replacement: vec![],
                reason: "r".into(),
            })),
        ),
        (
            "reason",
            env(Body::Correction(Correction {
                fact: "f".into(),
                supersedes: ContentHash::of(b"x"),
                replacement: vec![],
                reason: at(9),
            })),
        ),
    ];
    for (field, e) in &cases {
        too_large(e, field);
    }
    let mut e = env(finding("s", vec![]));
    e.task = TaskId::new(at(5));
    too_large(&e, "task id");
    let mut e = env(finding("s", vec![]));
    e.sender.agent = AgentId::new(at(5));
    too_large(&e, "sender");
    let mut e = env(finding("s", vec![]));
    e.recipient = AgentId::new(at(5));
    too_large(&e, "recipient");
}

#[test]
fn every_fact_list_is_bounded_in_length_and_each_key_is_an_id() {
    let keys = |n: usize| (0..n).map(|i| format!("k{i}")).collect::<Vec<_>>();
    let need = |fact: &str, after: &str, before: &str| Need {
        fact: fact.into(),
        value: ValueRule {
            after: after.into(),
            before: before.into(),
        },
    };
    ok(&env(delegate("q", vec![fact("a"), fact("b")], vec![])));
    too_large(
        &env(delegate("q", vec![fact("a"), fact("b"), fact("c")], vec![])),
        "facts",
    );
    let with_needs = |needs: Vec<Need>| {
        env(delegate(
            "q",
            vec![FactRequest { needs, ..fact("k") }],
            vec![],
        ))
    };
    too_large(
        &with_needs(vec![
            need("a", "", ""),
            need("b", "", ""),
            need("c", "", ""),
        ]),
        "needs",
    );
    too_large(&with_needs(vec![need("long1", "", "")]), "fact");
    too_large(&with_needs(vec![need("a", "after", "")]), "value rule");
    too_large(&with_needs(vec![need("a", "", "befor")]), "value rule");
    let response = |unresolved: Vec<String>| {
        env(Body::EvidenceResponse(EvidenceResponse {
            fact: "f".into(),
            refs: vec![],
            unresolved,
        }))
    };
    ok(&response(keys(2)));
    too_large(&response(keys(3)), "unresolved");
    too_large(&response(vec!["long1".into()]), "fact");
    let result = |resolved: Vec<String>, unresolved: Vec<String>| {
        env(Body::Result(TaskResult {
            status: ResultStatus::Completed,
            summary: "s".into(),
            resolved,
            unresolved,
        }))
    };
    too_large(&result(keys(3), vec![]), "resolved");
    too_large(&result(vec![], keys(3)), "unresolved");
    let request = |f: FactRequest| {
        env(Body::EvidenceRequest(EvidenceRequest {
            fact: f,
            max_refs: 1,
            payload: vec![],
        }))
    };
    ok(&request(fact("k")));
    too_large(&request(fact("long1")), "fact key");
}

#[test]
fn evidence_references_are_bounded_and_their_spans_lie_inside_the_document() {
    let observed = |refs: Vec<EvidenceRef>| {
        env(Body::Observation(Observation {
            key: "k".into(),
            text: "t".into(),
            refs,
        }))
    };
    ok(&observed(vec![
        evidence(None, 64),
        evidence(Some(Span { start: 0, end: 64 }), 64),
    ]));
    too_large(&observed(vec![evidence(None, 1); 3]), "refs");
    too_large(&observed(vec![evidence(None, 65)]), "referenced artifact");
    let edits: [(&str, RefEdit); 4] = [
        ("media_type", |r: &mut EvidenceRef| {
            r.media_type = "x".repeat(5)
        }),
        ("shard", |r: &mut EvidenceRef| {
            r.source.shard = "x".repeat(5)
        }),
        ("doc", |r: &mut EvidenceRef| r.source.doc = "x".repeat(5)),
        ("agent", |r: &mut EvidenceRef| {
            r.source.agent = AgentId::new("x".repeat(5))
        }),
    ];
    for (field, edit) in edits {
        let mut r = evidence(None, 1);
        edit(&mut r);
        too_large(&observed(vec![r]), field);
    }
    invalid(
        &observed(vec![evidence(Some(Span { start: 4, end: 3 }), 64)]),
        "evidence span out of bounds",
    );
    invalid(
        &observed(vec![evidence(Some(Span { start: 0, end: 65 }), 64)]),
        "evidence span out of bounds",
    );
    // a Correction's replacement references are checked like any other
    too_large(
        &env(Body::Correction(Correction {
            fact: "f".into(),
            supersedes: ContentHash::of(b"x"),
            replacement: vec![evidence(None, 65)],
            reason: "r".into(),
        })),
        "referenced artifact",
    );
}

#[test]
fn payload_items_are_bounded_exact_spans_of_their_references() {
    ok(&env(delegate(
        "q",
        vec![],
        vec![
            item("abc", Span { start: 2, end: 5 }),
            item("", Span { start: 0, end: 0 }),
        ],
    )));
    let three = vec![item("a", Span { start: 0, end: 1 }); 3];
    too_large(&env(delegate("q", vec![], three)), "payload items");
    too_large(
        &env(delegate(
            "q",
            vec![],
            vec![item("123456789", Span { start: 0, end: 9 })],
        )),
        "payload item",
    );
    let mut long_fact = item("a", Span { start: 0, end: 1 });
    long_fact.fact = "long1".into();
    too_large(&env(delegate("q", vec![], vec![long_fact])), "payload fact");
    let mut big = item("a", Span { start: 0, end: 1 });
    big.reference.size = 65;
    too_large(
        &env(delegate("q", vec![], vec![big])),
        "referenced artifact",
    );
    let not_exact = "payload item text is not the exact referenced span";
    invalid(
        &env(delegate(
            "q",
            vec![],
            vec![item("abc", Span { start: 0, end: 4 })],
        )),
        not_exact,
    );
    let mut spanless = item("abc", Span { start: 0, end: 3 });
    spanless.reference.span = None;
    invalid(&env(delegate("q", vec![], vec![spanless])), not_exact);
    // EvidenceRequest carries payload too
    let request = Body::EvidenceRequest(EvidenceRequest {
        fact: fact("k"),
        max_refs: 1,
        payload: vec![item("abc", Span { start: 0, end: 4 })],
    });
    invalid(&env(request), not_exact);
}

#[test]
fn the_protocol_version_must_be_ours() {
    let mut e = env(finding("s", vec![]));
    e.protocol_version = PROTOCOL_VERSION + 1;
    assert_eq!(
        tight().check_envelope(&e, &LatentPolicy::default()),
        Err(RejectReason::ProtocolVersion {
            ours: PROTOCOL_VERSION,
            theirs: PROTOCOL_VERSION + 1
        })
    );
}

fn latent(rows: u32, dim: u32) -> LatentPayload {
    LatentPayload {
        protocol_revision: "r1".into(),
        dims: vec![rows, dim],
        dtype: LatentDtype::BF16,
        data: vec![7u8; (rows * dim * 2) as usize].into(),
    }
}

#[test]
fn a_latent_is_accepted_only_under_its_revision_with_exact_rank_two_shape_and_data() {
    let accept = LatentPolicy {
        accepted_revision: Some("r1".into()),
    };
    let check = |l: LatentPayload, policy: &LatentPolicy| {
        let mut e = env(finding("from s", vec![]));
        e.latent = Some(l);
        Limits {
            max_latent_bytes: 64,
            ..tight()
        }
        .check_envelope(&e, policy)
    };
    assert!(check(latent(2, 16), &accept).is_ok()); // 64 bytes: exactly the budget
    assert_eq!(
        check(latent(1, 4), &LatentPolicy::default()),
        Err(RejectReason::LatentDisabled)
    );
    let mut other = latent(1, 4);
    other.protocol_revision = "r2".into();
    assert_eq!(
        check(other, &accept),
        Err(RejectReason::LatentRevisionMismatch {
            expected: "r1".into(),
            got: "r2".into()
        })
    );
    let invalid_latent = |l: LatentPayload, message: &str| {
        assert_eq!(
            check(l, &accept),
            Err(RejectReason::Invalid(message.into()))
        );
    };
    let mut short = latent(1, 4);
    short.data = vec![7u8; 7].into();
    invalid_latent(short, "latent data length does not match dims");
    let mut overflow = latent(1, 4);
    overflow.dims = vec![u32::MAX, u32::MAX, u32::MAX];
    invalid_latent(overflow, "latent dims overflow");
    for dims in [vec![8u32], vec![0, 4], vec![4, 0], vec![1, 2, 2]] {
        let mut l = latent(1, 4);
        let elems: u32 = dims.iter().product();
        l.data = vec![7u8; elems as usize * 2].into();
        l.dims = dims;
        invalid_latent(l, "latent dims must be [rows, dim]");
    }
    assert!(
        matches!(check(latent(3, 16), &accept), Err(RejectReason::TooLarge { what, .. }) if what == "latent")
    );
}

#[test]
fn a_latent_rides_only_on_a_body_with_message_text() {
    let accept = LatentPolicy {
        accepted_revision: Some("r1".into()),
    };
    let with = |body: Body| {
        let mut e = env(body);
        e.latent = Some(latent(1, 4));
        tight().check_envelope(&e, &accept)
    };
    assert_eq!(
        with(Body::Cancel(Cancel { reason: "r".into() })),
        Err(RejectReason::Invalid(
            "latent is not allowed on this body".into()
        ))
    );
    assert_eq!(
        with(finding("", vec![])),
        Err(RejectReason::Invalid(
            "latent requires non-empty message text".into()
        ))
    );
    assert!(with(finding("s", vec![])).is_ok());
}

#[test]
fn the_envelope_bound_counts_the_encoding_without_latent_data_and_is_inclusive() {
    let accept = LatentPolicy {
        accepted_revision: Some("r1".into()),
    };
    let e = env(finding("12345678", vec![]));
    let size = tight().check_envelope(&e, &accept).unwrap();
    let bounded = |max: u64| Limits {
        max_envelope_bytes: max,
        ..tight()
    };
    assert_eq!(bounded(size).check_envelope(&e, &accept), Ok(size));
    assert!(matches!(
        bounded(size - 1).check_envelope(&e, &accept),
        Err(RejectReason::TooLarge { what, .. }) if what == "envelope"
    ));
    // a latent's data has its own budget: it does not count against the envelope bound
    let mut with_latent = e.clone();
    with_latent.latent = Some(latent(2, 16));
    let total = bounded(size + 64)
        .check_envelope(&with_latent, &accept)
        .unwrap();
    assert!(total > size + 64);
}

#[test]
fn request_frames_add_the_artifact_allowance_for_controllers_and_latent_bytes_only_when_accepted() {
    let l = Limits::default();
    let off = LatentPolicy::default();
    let on = LatentPolicy {
        accepted_revision: Some("r1".into()),
    };
    let peer = l.max_request_frame(false, &off);
    assert_eq!(l.max_request_frame(true, &off) - peer, l.max_artifact_bytes);
    assert_eq!(
        l.max_request_frame(false, &on) - peer,
        l.max_latent_bytes as u64
    );
}
