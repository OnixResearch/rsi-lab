//! `check_actor_protocol` (applied before an envelope is sent or admitted) and `reply_to`: who may open a
//! request with whom, what must and must not carry a correlation, and which replies a request accepts.

use swarm_core::agent::ROOT_DEPTH_BUDGET;
use swarm_core::bench::sample_envelope;
use swarm_core::protocol::*;

fn envelope(body: Body) -> Envelope {
    sample_envelope(NodeId::local_named("n"), "a", "b", 1, body)
}

fn delegate(depth_budget: u8) -> Body {
    Body::Delegate(Delegate {
        question: "q".into(),
        facts: vec![],
        depth_budget,
        payload: vec![],
    })
}

fn request() -> Body {
    Body::EvidenceRequest(EvidenceRequest {
        fact: FactRequest {
            key: "k".into(),
            topic: "t".into(),
            query: "q".into(),
            needs: vec![],
        },
        max_refs: 1,
        payload: vec![],
    })
}

fn check(sender: Actor, recipient: Actor, e: &Envelope) -> Result<(), &'static str> {
    check_actor_protocol(sender, recipient, e)
}

const W: Actor = Actor::Worker;
const C: Actor = Actor::Coordinator;

#[test]
fn a_worker_opens_requests_only_with_workers_a_coordinator_with_anyone() {
    for body in [delegate(1), request()] {
        let e = envelope(body);
        assert_eq!(check(W, W, &e), Ok(()));
        assert_eq!(check(W, C, &e), Err("actor cannot initiate request"));
        assert_eq!(check(C, W, &e), Ok(()));
        assert_eq!(check(C, C, &e), Ok(()));
    }
}

#[test]
fn a_request_is_never_a_reply_and_never_claims_the_root_depth() {
    for body in [delegate(1), request()] {
        let mut e = envelope(body);
        e.correlation = Some(MessageId::derive(&AgentId::new("b"), 0, 1));
        assert_eq!(check(C, W, &e), Err("request has a correlation"));
    }
    assert_eq!(
        check(C, W, &envelope(delegate(ROOT_DEPTH_BUDGET - 1))),
        Ok(())
    );
    for depth in [ROOT_DEPTH_BUDGET, u8::MAX] {
        assert_eq!(
            check(C, W, &envelope(delegate(depth))),
            Err("delegate claims the root delegation depth")
        );
    }
}

#[test]
fn an_observation_is_uncorrelated_and_everything_else_is_correlated() {
    let observation = Body::Observation(Observation {
        key: "k".into(),
        text: "t".into(),
        refs: vec![],
    });
    let mut e = envelope(observation);
    assert_eq!(check(W, C, &e), Ok(()));
    e.correlation = Some(MessageId::derive(&AgentId::new("b"), 0, 1));
    assert_eq!(check(W, C, &e), Err("observation has a correlation"));
    let replies = [
        Body::Finding(Finding {
            fact: "f".into(),
            summary: "s".into(),
            refs: vec![],
        }),
        Body::Cancel(Cancel { reason: "r".into() }),
        Body::Progress(Progress {
            key: "k".into(),
            permille: 1,
            note: "n".into(),
        }),
    ];
    for body in replies {
        let mut e = envelope(body);
        assert_eq!(check(W, C, &e), Ok(()));
        e.correlation = None;
        assert_eq!(
            check(W, C, &e),
            Err("receipt, reply or control has no correlation")
        );
    }
}

#[test]
fn an_ack_acknowledges_exactly_its_correlation() {
    let of = MessageId::derive(&AgentId::new("b"), 0, 1);
    let mut e = envelope(Body::Ack(Ack { of }));
    e.correlation = Some(of);
    assert_eq!(check(W, W, &e), Ok(()));
    e.correlation = Some(MessageId::derive(&AgentId::new("b"), 0, 2));
    assert_eq!(
        check(W, W, &e),
        Err("ack receipt does not match correlation")
    );
}

#[test]
fn each_request_accepts_its_own_replies_only() {
    use BodyKind::*;
    let accepted = |request: BodyKind| {
        BodyKind::ALL
            .into_iter()
            .filter(|r| reply_to(request, *r))
            .collect::<Vec<_>>()
    };
    assert_eq!(
        accepted(Delegate),
        vec![Finding, Result, Correction, Ack, Progress]
    );
    assert_eq!(
        accepted(EvidenceRequest),
        vec![EvidenceResponse, Correction, Ack, Progress]
    );
    for other in [
        Observation,
        Finding,
        EvidenceResponse,
        Result,
        Correction,
        Cancel,
        Ack,
        Progress,
    ] {
        assert!(accepted(other).is_empty(), "{other:?} is not a request");
    }
}
