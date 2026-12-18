//! Runtime behaviour over the in-process (irpc local) transport.

mod common;

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use common::{assert_cooperative_with, read_events, tmp};
use swarm_core::driver::{RunConfig, run_local};
use swarm_core::events::{DecisionOutcome, ProtocolDirection, RuntimeEvent};
use swarm_core::inbox::InboxConfig;
use swarm_core::limits::{LatentPolicy, Limits};
use swarm_core::metrics::{Counter, MeasurementLabel, TransportLabel};
use swarm_core::node::{Node, NodeConfig};
use swarm_core::protocol::PayloadItem;
use swarm_core::protocol::*;
use swarm_core::scenario::{self, *};
use swarm_model::async_trait;
use swarm_model::*;

fn node(limits: Limits, latent: LatentPolicy, inbox: InboxConfig) -> Arc<Node> {
    let mut cfg = NodeConfig::local(
        "test",
        MeasurementLabel {
            transport: TransportLabel::LocalProcess,
            backend: BackendKind::DeterministicTest,
        },
    );
    cfg.limits = limits;
    cfg.latent = latent;
    cfg.inbox = inbox;
    cfg.outbound_capacity = 64;
    Node::spawn(cfg, Arc::new(DeterministicTestBackend::default())).unwrap()
}

fn descriptor(node: &Node, agent: &str) -> AgentDescriptor {
    AgentDescriptor {
        agent: AgentId::new(agent),
        node: node.id,
        role: "mailbox".into(),
        actor: swarm_core::protocol::Actor::Worker,
        supervisor: None,
        responsibilities: vec![],
        holdings: vec![],
        available: true,
        load: 0,
    }
}

fn envelope(node: &Node, from: &str, to: &str, seq: u64, body: Body) -> Envelope {
    let sender = AgentId::new(from);
    Envelope {
        protocol_version: PROTOCOL_VERSION,
        id: MessageId::derive(&sender, 0, seq),
        correlation: (!matches!(
            &body,
            Body::Delegate(_) | Body::EvidenceRequest(_) | Body::Observation(_)
        ))
        .then(|| MessageId::derive(&AgentId::new(to), 0, seq)),
        task: TaskId::new("t"),
        sender: AgentAddr {
            agent: sender,
            node: node.id,
        },
        recipient: AgentId::new(to),
        origin_state: StateStamp::default(),
        order: Ordering { seq, lamport: seq },
        sent_at_ms: 0,
        expires_at_ms: None,
        deadline_ms: None,
        body,
        latent: None,
    }
}

fn cancel_body() -> Body {
    Body::Cancel(Cancel { reason: "r".into() })
}

async fn deliver(node: &Node, env: Envelope) -> DeliveryStatus {
    node.client()
        .rpc(Deliver {
            envelope: Arc::new(env),
        })
        .await
        .expect("local rpc")
}

#[tokio::test]
async fn actor_protocol_rejects_untyped_requests_and_receipts_at_admission() {
    let node = node(
        Limits::default(),
        LatentPolicy::default(),
        InboxConfig::default(),
    );
    let _worker = node.attach_mailbox(descriptor(&node, "worker"));
    let mut coordinator = descriptor(&node, "coordinator");
    coordinator.actor = Actor::Coordinator;
    let _coordinator = node.attach_mailbox(coordinator);
    let fact = FactRequest {
        key: "orbit".into(),
        topic: "orbit".into(),
        query: "orbit altitude".into(),
        needs: vec![],
    };
    let request = Body::EvidenceRequest(EvidenceRequest {
        fact,
        max_refs: 1,
        payload: vec![],
    });
    let from_worker = envelope(&node, "worker", "coordinator", 1, request.clone());
    assert!(matches!(
        deliver(&node, from_worker).await,
        DeliveryStatus::Rejected(RejectReason::Invalid(_))
    ));
    let from_coordinator = envelope(&node, "coordinator", "worker", 1, request.clone());
    assert_eq!(
        deliver(&node, from_coordinator.clone()).await,
        DeliveryStatus::Accepted
    );
    let mut correlated_request = envelope(&node, "coordinator", "worker", 2, request);
    correlated_request.correlation = Some(from_coordinator.id);
    assert!(matches!(
        deliver(&node, correlated_request).await,
        DeliveryStatus::Rejected(RejectReason::Invalid(_))
    ));
    let mut ack = envelope(
        &node,
        "worker",
        "coordinator",
        2,
        Body::Ack(Ack {
            of: from_coordinator.id,
        }),
    );
    ack.correlation = None;
    assert!(matches!(
        deliver(&node, ack.clone()).await,
        DeliveryStatus::Rejected(RejectReason::Invalid(_))
    ));
    ack.correlation = Some(MessageId::derive(&AgentId::new("coordinator"), 0, 9));
    assert!(matches!(
        deliver(&node, ack).await,
        DeliveryStatus::Rejected(RejectReason::Invalid(_))
    ));
    node.stop().await;
}

/// Issue #13: a receiver does not trust a Delegate's depth budget. Every hop spends one unit of
/// the root's budget, so a Delegate that claims the root budget is refused at admission (and
/// traced as a failed protocol check); one that has spent a unit is admitted.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_delegate_claiming_the_root_depth_is_refused_at_admission() {
    let node = node(
        Limits::default(),
        LatentPolicy::default(),
        InboxConfig::default(),
    );
    let mut events = node.events.subscribe();
    for id in ["boss", "lead"] {
        let mut c = descriptor(&node, id);
        c.actor = Actor::Coordinator;
        let _ = node.attach_mailbox(c);
    }
    let delegate = |depth_budget: u8| {
        Body::Delegate(Delegate {
            question: "Find the orbit altitude.".into(),
            facts: vec![FactRequest {
                key: "orbit".into(),
                topic: "orbit".into(),
                query: "orbit altitude".into(),
                needs: vec![],
            }],
            depth_budget,
            payload: vec![],
        })
    };
    let forged = envelope(
        &node,
        "boss",
        "lead",
        1,
        delegate(swarm_core::agent::ROOT_DEPTH_BUDGET),
    );
    assert!(matches!(
        deliver(&node, forged).await,
        DeliveryStatus::Rejected(RejectReason::Invalid(_))
    ));
    let refusal = std::iter::from_fn(|| events.try_recv().ok()).find_map(|s| match &s.event {
        RuntimeEvent::ProtocolCheck {
            valid: false,
            reason,
            direction: ProtocolDirection::Receive,
            ..
        } => reason.clone(),
        _ => None,
    });
    assert_eq!(
        refusal.as_deref(),
        Some("delegate claims the root delegation depth")
    );
    let spent = envelope(
        &node,
        "boss",
        "lead",
        2,
        delegate(swarm_core::agent::ROOT_DEPTH_BUDGET - 1),
    );
    assert_eq!(deliver(&node, spent).await, DeliveryStatus::Accepted);
    node.stop().await;
}

/// A peer's typed transport receipt does not authorize an unrelated response to close
/// a live lookup. The same peer can still acknowledge and answer the original request.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn wrong_reply_type_does_not_finish_a_lookup() {
    let node = node(
        Limits::default(),
        LatentPolicy::default(),
        InboxConfig::default(),
    );
    let mut events = node.events.subscribe();
    let scenario = scenario::cooperative(2, 5);
    node.install_shards(&scenario, &["a1".to_string()].into_iter().collect())
        .unwrap();
    let mut holder = descriptor(&node, "a1");
    holder.holdings = vec!["orbit".into()];
    let requests = node.attach_mailbox(holder);
    let _intruder = node.attach_mailbox(descriptor(&node, "intruder"));
    swarm_core::agent::spawn_agent(
        &node,
        swarm_core::agent::AgentSpec {
            id: AgentId::new("a0"),
            role: "requester".into(),
            actor: Actor::Worker,
            supervisor: None,
            responsibilities: vec![],
            shard: None,
            birth: None,
        },
        Arc::new(swarm_core::policy::DecisionPolicy::default()),
    )
    .await
    .unwrap();
    let task = swarm_core::task::TaskSpec {
        id: TaskId::new("lookup"),
        question: "Find orbit altitude".into(),
        facts: vec![swarm_core::task::FactSpec {
            request: FactRequest {
                key: "orbit_altitude".into(),
                topic: "orbit".into(),
                query: "orbit altitude".into(),
                needs: vec![],
            },
            max_sources: 1,
        }],
        answer_template: "{orbit_altitude}".into(),
    };
    assert_eq!(
        node.client()
            .rpc(ControlRequest::Assign {
                agent: AgentId::new("a0"),
                task,
            })
            .await
            .unwrap(),
        ControlReply::Ok
    );
    let request = tokio::time::timeout(Duration::from_secs(5), requests.recv())
        .await
        .unwrap()
        .envelope;
    assert!(matches!(&request.body, Body::EvidenceRequest(_)));
    let mut wrong = envelope(
        &node,
        "a1",
        "a0",
        1,
        Body::Result(TaskResult {
            status: ResultStatus::NotFound,
            summary: "not found".into(),
            resolved: vec![],
            unresolved: vec![],
        }),
    );
    wrong.task = request.task.clone();
    wrong.correlation = Some(request.id);
    assert_eq!(deliver(&node, wrong).await, DeliveryStatus::Accepted);
    let mut wrong_peer = envelope(
        &node,
        "intruder",
        "a0",
        1,
        Body::EvidenceResponse(EvidenceResponse {
            fact: "orbit_altitude".into(),
            refs: vec![],
            unresolved: vec![],
        }),
    );
    wrong_peer.task = request.task.clone();
    wrong_peer.correlation = Some(request.id);
    assert_eq!(deliver(&node, wrong_peer).await, DeliveryStatus::Accepted);
    let mut wrong_fact = envelope(
        &node,
        "a1",
        "a0",
        4,
        Body::EvidenceResponse(EvidenceResponse {
            fact: "some_other_fact".into(),
            refs: vec![],
            unresolved: vec![],
        }),
    );
    wrong_fact.task = request.task.clone();
    wrong_fact.correlation = Some(request.id);
    assert_eq!(deliver(&node, wrong_fact).await, DeliveryStatus::Accepted);
    tokio::time::sleep(Duration::from_millis(50)).await;
    let mut rejected = std::collections::BTreeSet::new();
    let mut completed_early = false;
    while let Ok(stamped) = events.try_recv() {
        match &stamped.event {
            RuntimeEvent::ProtocolCheck {
                valid: false,
                reason,
                ..
            } if reason.is_some() => {
                rejected.insert(reason.as_deref().unwrap().to_owned());
            }
            RuntimeEvent::TaskCompleted { agent, .. } if agent.as_str() == "a0" => {
                completed_early = true;
            }
            _ => {}
        }
    }
    for reason in [
        "reply type does not match request",
        "reply not from the asked peer",
        "evidence fact was not requested",
    ] {
        assert!(rejected.contains(reason), "{reason}: {rejected:?}");
    }
    assert!(!completed_early, "wrong reply closed the live lookup");
    let mut ack = envelope(&node, "a1", "a0", 2, Body::Ack(Ack { of: request.id }));
    ack.task = request.task.clone();
    ack.correlation = Some(request.id);
    assert_eq!(deliver(&node, ack).await, DeliveryStatus::Accepted);
    let reference = item(&scenario, node.id, "orbit_altitude", "orbit", "The orbit").reference;
    let mut answer = envelope(
        &node,
        "a1",
        "a0",
        3,
        Body::EvidenceResponse(EvidenceResponse {
            fact: "orbit_altitude".into(),
            refs: vec![reference],
            unresolved: vec![],
        }),
    );
    answer.task = request.task.clone();
    answer.correlation = Some(request.id);
    assert_eq!(deliver(&node, answer).await, DeliveryStatus::Accepted);
    let completed = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let event = events.recv().await.unwrap();
            if let RuntimeEvent::TaskCompleted { agent, answer, .. } = &event.event
                && agent.as_str() == "a0"
            {
                break answer.clone();
            }
        }
    })
    .await
    .unwrap();
    assert!(completed.contains("orbit altitude"), "{completed}");
    node.stop().await;
}

/// Issue #17 (M2): a Finding's summary is never evidence. The delegator records only the
/// Finding's reference and answers from the span it fetches and verifies by content hash, so a
/// summary that contradicts its own span cannot reach the answer.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_findings_summary_never_becomes_the_answer() {
    let node = node(
        Limits::default(),
        LatentPolicy::default(),
        InboxConfig::default(),
    );
    let mut events = node.events.subscribe();
    let scenario = scenario::cooperative(2, 5);
    node.install_shards(&scenario, &["a1".to_string()].into_iter().collect())
        .unwrap();
    let mut delegatee = descriptor(&node, "a1");
    delegatee.responsibilities = vec!["orbit".into()];
    let requests = node.attach_mailbox(delegatee);
    swarm_core::agent::spawn_agent(
        &node,
        swarm_core::agent::AgentSpec {
            id: AgentId::new("a0"),
            role: "requester".into(),
            actor: Actor::Worker,
            supervisor: None,
            responsibilities: vec![],
            shard: None,
            birth: None,
        },
        Arc::new(swarm_core::policy::DecisionPolicy::default()),
    )
    .await
    .unwrap();
    let task = swarm_core::task::TaskSpec {
        id: TaskId::new("lookup"),
        question: "Find orbit altitude".into(),
        facts: vec![swarm_core::task::FactSpec {
            request: FactRequest {
                key: "orbit_altitude".into(),
                topic: "orbit".into(),
                query: "orbit altitude".into(),
                needs: vec![],
            },
            max_sources: 1,
        }],
        answer_template: "{orbit_altitude}".into(),
    };
    assert_eq!(
        node.client()
            .rpc(ControlRequest::Assign {
                agent: AgentId::new("a0"),
                task,
            })
            .await
            .unwrap(),
        ControlReply::Ok
    );
    let request = tokio::time::timeout(Duration::from_secs(5), requests.recv())
        .await
        .unwrap()
        .envelope;
    assert!(
        matches!(&request.body, Body::Delegate(_)),
        "{:?}",
        request.body
    );
    let reply = |seq: u64, body: Body| {
        let mut e = envelope(&node, "a1", "a0", seq, body);
        e.task = request.task.clone();
        e.correlation = Some(request.id);
        e
    };
    let span = item(&scenario, node.id, "orbit_altitude", "orbit", "The orbit");
    let forged = "The orbit altitude is 999 km, whatever the document says.";
    for (seq, body) in [
        (1, Body::Ack(Ack { of: request.id })),
        (
            2,
            Body::Finding(Finding {
                fact: "orbit_altitude".into(),
                summary: forged.into(),
                refs: vec![span.reference.clone()],
            }),
        ),
        (
            3,
            Body::Result(TaskResult {
                status: ResultStatus::Completed,
                summary: forged.into(),
                resolved: vec!["orbit_altitude".into()],
                unresolved: vec![],
            }),
        ),
    ] {
        assert_eq!(
            deliver(&node, reply(seq, body)).await,
            DeliveryStatus::Accepted
        );
    }
    let answer = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let event = events.recv().await.unwrap();
            if let RuntimeEvent::TaskCompleted { agent, answer, .. } = &event.event
                && agent.as_str() == "a0"
            {
                break answer.clone();
            }
        }
    })
    .await
    .unwrap();
    assert!(answer.contains(&span.text), "{answer}");
    assert!(!answer.contains("999"), "{answer}");
    node.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_missing_ack_does_not_abort_work_that_can_still_answer() {
    let node = node(
        Limits::default(),
        LatentPolicy::default(),
        InboxConfig::default(),
    );
    let mut events = node.events.subscribe();
    let scenario = scenario::cooperative(2, 2026101693);
    node.install_shards(&scenario, &["a1".to_owned()].into_iter().collect())
        .unwrap();
    let mut holder = descriptor(&node, "a1");
    holder.holdings = vec!["orbit".into()];
    let requests = node.attach_mailbox(holder);
    swarm_core::agent::spawn_agent(
        &node,
        swarm_core::agent::AgentSpec {
            id: AgentId::new("a0"),
            role: "requester".into(),
            actor: Actor::Worker,
            supervisor: None,
            responsibilities: vec![],
            shard: None,
            birth: None,
        },
        Arc::new(swarm_core::policy::DecisionPolicy::default()),
    )
    .await
    .unwrap();
    assert_eq!(
        node.client()
            .rpc(ControlRequest::Assign {
                agent: AgentId::new("a0"),
                task: swarm_core::task::TaskSpec {
                    id: TaskId::new("lost-ack-live-work"),
                    question: "Find orbit altitude".into(),
                    facts: vec![swarm_core::task::FactSpec {
                        request: FactRequest {
                            key: "orbit_altitude".into(),
                            topic: "orbit".into(),
                            query: "orbit altitude".into(),
                            needs: vec![]
                        },
                        max_sources: 1,
                    }],
                    answer_template: "{orbit_altitude}".into(),
                },
            })
            .await
            .unwrap(),
        ControlReply::Ok
    );
    let request = tokio::time::timeout(Duration::from_secs(5), requests.recv())
        .await
        .unwrap()
        .envelope;
    assert!(matches!(request.body, Body::EvidenceRequest(_)));
    // The real mailbox admits the work, but its Ack is lost. Its answer takes longer
    // than the receipt-safety floor; cancellation would abort that useful work.
    let ready = tokio::time::sleep(Duration::from_millis(250));
    tokio::pin!(ready);
    loop {
        tokio::select! {
            _ = &mut ready => break,
            q = requests.recv() => {
                assert!(!matches!(q.envelope.body, Body::Cancel(_))
                    || q.envelope.correlation != Some(request.id),
                    "missing Ack canceled useful work before its answer was ready");
            }
        }
    }
    let reference = item(&scenario, node.id, "orbit_altitude", "orbit", "The orbit").reference;
    let mut answer = envelope(
        &node,
        "a1",
        "a0",
        100,
        Body::EvidenceResponse(EvidenceResponse {
            fact: "orbit_altitude".into(),
            refs: vec![reference],
            unresolved: vec![],
        }),
    );
    answer.task = request.task.clone();
    answer.correlation = Some(request.id);
    assert_eq!(deliver(&node, answer).await, DeliveryStatus::Accepted);
    let answer = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if let RuntimeEvent::TaskCompleted {
                agent,
                answer,
                root: true,
                ..
            } = &events.recv().await.unwrap().event
                && agent.as_str() == "a0"
            {
                break answer.clone();
            }
        }
    })
    .await
    .unwrap();
    assert!(
        answer.contains("orbit altitude") && !answer.contains("[missing:"),
        "{answer}"
    );
    assert!(node.metrics.get(Counter::RequestsLost) > 0);
    assert_eq!(node.metrics.get(Counter::DuplicateWork), 0);
    assert_eq!(node.metrics.get(Counter::InvalidActions), 0);
    node.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_ready_lookup_reply_supersedes_its_backpressured_ack() {
    let node = node(
        Limits::default(),
        LatentPolicy::default(),
        InboxConfig {
            required_capacity: 1,
            retry_after_ms: 5,
            ..Default::default()
        },
    );
    let scenario = scenario::cooperative(2, 2026101696);
    node.install_shards(&scenario, &["a1".to_owned()].into_iter().collect())
        .unwrap();
    let receiver = node.attach_mailbox(descriptor(&node, "a0"));
    swarm_core::agent::spawn_agent(
        &node,
        swarm_core::agent::AgentSpec {
            id: AgentId::new("a1"),
            role: "holder".into(),
            actor: Actor::Worker,
            supervisor: None,
            responsibilities: vec![],
            shard: Some("s1".into()),
            birth: None,
        },
        Arc::new(swarm_core::policy::DecisionPolicy::default()),
    )
    .await
    .unwrap();
    // Hold the recipient's required lane full while the lookup becomes ready.
    assert_eq!(
        deliver(&node, envelope(&node, "a1", "a0", 100, cancel_body())).await,
        DeliveryStatus::Accepted
    );
    let mut events = node.events.subscribe();
    let request = envelope(
        &node,
        "a0",
        "a1",
        100,
        Body::EvidenceRequest(EvidenceRequest {
            fact: FactRequest {
                key: "orbit_altitude".into(),
                topic: "orbit".into(),
                query: "orbit altitude".into(),
                needs: vec![],
            },
            max_refs: 1,
            payload: vec![],
        }),
    );
    let request_id = request.id;
    assert_eq!(deliver(&node, request).await, DeliveryStatus::Accepted);
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if matches!(&events.recv().await.unwrap().event,
                RuntimeEvent::TaskCompleted { agent, root: false, .. } if agent.as_str() == "a1")
            {
                break;
            }
        }
    })
    .await
    .unwrap();
    assert!(node.metrics.get(Counter::Overloaded) > 0);
    assert!(matches!(
        receiver.recv().await.envelope.body,
        Body::Cancel(_)
    ));
    let queued = tokio::time::timeout(Duration::from_secs(3), receiver.recv())
        .await
        .unwrap();
    let Body::EvidenceResponse(response) = &queued.envelope.body else {
        panic!(
            "a completed lookup's redundant Ack still blocked its answer: {:?}",
            queued.envelope.body
        );
    };
    assert_eq!(queued.envelope.correlation, Some(request_id));
    assert_eq!(response.fact, "orbit_altitude");
    let reference = &response.refs[0];
    let bytes = node
        .fetch_artifact(&AgentId::new("a0"), reference)
        .await
        .unwrap();
    assert_eq!(ContentHash::of(&bytes), reference.hash);
    assert!(String::from_utf8(bytes).unwrap().contains("orbit altitude"));
    assert_eq!(node.metrics.get(Counter::InvalidActions), 0);
    node.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn canceling_a_finished_lookup_retires_only_its_correction_subscription() {
    let node = node(
        Limits::default(),
        LatentPolicy::default(),
        InboxConfig::default(),
    );
    let scenario = scenario::cooperative(2, 2026101698);
    node.install_shards(&scenario, &["a1".to_owned()].into_iter().collect())
        .unwrap();
    let canceled = node.attach_mailbox(descriptor(&node, "a0"));
    let active = node.attach_mailbox(descriptor(&node, "other"));
    swarm_core::agent::spawn_agent(
        &node,
        swarm_core::agent::AgentSpec {
            id: AgentId::new("a1"),
            role: "holder".into(),
            actor: Actor::Worker,
            supervisor: None,
            responsibilities: vec![],
            shard: Some("s1".into()),
            birth: None,
        },
        Arc::new(swarm_core::policy::DecisionPolicy::default()),
    )
    .await
    .unwrap();
    let mut requests = Vec::new();
    for (owner, task, inbox) in [
        ("a0", "cancel-me", &canceled),
        ("other", "keep-me", &active),
    ] {
        let mut request = envelope(
            &node,
            owner,
            "a1",
            100,
            Body::EvidenceRequest(EvidenceRequest {
                fact: FactRequest {
                    key: "orbit_altitude".into(),
                    topic: "orbit".into(),
                    query: "orbit altitude".into(),
                    needs: vec![],
                },
                max_refs: 1,
                payload: vec![],
            }),
        );
        request.task = TaskId::new(task);
        requests.push(request.clone());
        assert_eq!(deliver(&node, request).await, DeliveryStatus::Accepted);
        loop {
            let q = tokio::time::timeout(Duration::from_secs(3), inbox.recv())
                .await
                .unwrap();
            if matches!(q.envelope.body, Body::EvidenceResponse(_)) {
                break;
            }
        }
    }
    assert_eq!(
        node.client()
            .rpc(ControlRequest::UpdateDocument {
                shard: "s1".into(),
                doc: "orbit".into(),
                text: "The orbit altitude is now 719 km.".into(),
            })
            .await
            .unwrap(),
        ControlReply::Ok
    );
    let first_canceled = tokio::time::timeout(Duration::from_secs(3), canceled.recv())
        .await
        .unwrap()
        .envelope;
    let first_active = tokio::time::timeout(Duration::from_secs(3), active.recv())
        .await
        .unwrap()
        .envelope;
    assert!(matches!(first_canceled.body, Body::Correction(_)));
    let Body::Correction(previous) = &first_active.body else {
        panic!("expected correction")
    };
    let previous_hash = previous.replacement[0].hash;
    let mut ack = envelope(
        &node,
        "other",
        "a1",
        101,
        Body::Ack(Ack {
            of: first_active.id,
        }),
    );
    ack.task = first_active.task.clone();
    ack.correlation = Some(first_active.id);
    assert_eq!(deliver(&node, ack).await, DeliveryStatus::Accepted);
    // A different requester cannot retire the live owner's subscription.
    let mut forged = envelope(&node, "a0", "a1", 101, cancel_body());
    forged.task = requests[1].task.clone();
    forged.correlation = Some(requests[1].id);
    assert_eq!(deliver(&node, forged).await, DeliveryStatus::Accepted);
    let mut events = node.events.subscribe();
    let mut cancel = envelope(&node, "a0", "a1", 102, cancel_body());
    cancel.task = requests[0].task.clone();
    cancel.correlation = Some(requests[0].id);
    let cancel_id = cancel.id.short();
    assert_eq!(deliver(&node, cancel).await, DeliveryStatus::Accepted);
    tokio::time::timeout(Duration::from_secs(3), async {
        loop {
            if matches!(&events.recv().await.unwrap().event,
                RuntimeEvent::MessageReceived { agent, msg, .. } if agent.as_str() == "a1" && *msg == cancel_id) {
                break;
            }
        }
    }).await.unwrap();
    // Frames handed over before the cancellation cannot be recalled.
    while canceled.try_pop().is_some() {}
    assert_eq!(
        node.client()
            .rpc(ControlRequest::UpdateDocument {
                shard: "s1".into(),
                doc: "orbit".into(),
                text: "The orbit altitude is now 823 km.".into(),
            })
            .await
            .unwrap(),
        ControlReply::Ok
    );
    let current = tokio::time::timeout(Duration::from_secs(3), async {
        loop {
            let q = active.recv().await;
            let Body::Correction(body) = &q.envelope.body else {
                continue;
            };
            let bytes = node
                .fetch_artifact(&AgentId::new("other"), &body.replacement[0])
                .await
                .unwrap();
            if String::from_utf8(bytes).unwrap().contains("823 km") {
                break q.envelope;
            }
        }
    })
    .await
    .unwrap();
    let Body::Correction(body) = &current.body else {
        unreachable!()
    };
    assert_eq!(body.supersedes, previous_hash);
    assert_eq!(current.correlation, Some(requests[1].id));
    let mut ack = envelope(&node, "other", "a1", 102, Body::Ack(Ack { of: current.id }));
    ack.task = current.task.clone();
    ack.correlation = Some(current.id);
    assert_eq!(deliver(&node, ack).await, DeliveryStatus::Accepted);
    // The first canceled correction was deliberately never acknowledged. Neither its
    // retries nor corrections for later revisions may keep publishing to that owner.
    tokio::time::timeout(Duration::from_secs(3), async {
        loop {
            if let Some(q) = canceled.try_pop() {
                assert!(
                    !matches!(q.envelope.body, Body::Correction(_)),
                    "a canceled completed request still receives corrections"
                );
            }
            if node.is_quiescent() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .unwrap();
    assert_eq!(node.metrics.get(Counter::InvalidActions), 0);
    node.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_delayed_correction_ack_retires_only_its_identical_retry_lineage() {
    let scenario = scenario::cooperative(2, 202610178103);
    let mut config = NodeConfig::local(
        "delayed-correction-ack",
        MeasurementLabel {
            transport: TransportLabel::LocalProcess,
            backend: BackendKind::DeterministicTest,
        },
    );
    config.request_timeout = Some(Duration::from_secs(5));
    config.interventions = swarm_core::intervene::Interventions {
        list: vec!["delay:ack:1500".parse().unwrap()],
        seed: 1,
    };
    let node = Node::spawn(config, Arc::new(DeterministicTestBackend::default())).unwrap();
    node.install_shards(&scenario, &["a1".to_owned()].into_iter().collect())
        .unwrap();
    let mut events = node.events.subscribe();
    for (id, shard) in [("a0", None), ("a1", Some("s1")), ("a2", None)] {
        swarm_core::agent::spawn_agent(
            &node,
            swarm_core::agent::AgentSpec {
                id: AgentId::new(id),
                role: "lookup participant".into(),
                actor: Actor::Worker,
                supervisor: None,
                responsibilities: vec![],
                shard: shard.map(str::to_owned),
                birth: None,
            },
            Arc::new(swarm_core::policy::DecisionPolicy::default()),
        )
        .await
        .unwrap();
    }
    let lookup = |id: &str| swarm_core::task::TaskSpec {
        id: TaskId::new(id),
        question: "Find the orbit altitude".into(),
        facts: vec![swarm_core::task::FactSpec {
            request: FactRequest {
                key: "orbit_altitude".into(),
                topic: "orbit".into(),
                query: "orbit altitude".into(),
                needs: vec![],
            },
            max_sources: 1,
        }],
        answer_template: "{orbit_altitude}".into(),
    };
    // Register both independent requesters in order so a1 has two live subscriptions.
    for (agent, task) in [("a0", "lookup-a0"), ("a2", "lookup-a2")] {
        assert_eq!(
            node.client()
                .rpc(ControlRequest::Assign {
                    agent: AgentId::new(agent),
                    task: lookup(task),
                })
                .await
                .unwrap(),
            ControlReply::Ok
        );
        tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                if let RuntimeEvent::TaskCompleted {
                    agent: completed_by,
                    task: completed_task,
                    root: true,
                    ..
                } = &events.recv().await.unwrap().event
                    && completed_by.as_str() == agent
                    && completed_task.as_str() == task
                {
                    break;
                }
            }
        })
        .await
        .unwrap();
    }

    let replacement = "The orbit altitude is now 719 km.";
    assert_eq!(
        node.client()
            .rpc(ControlRequest::UpdateDocument {
                shard: "s1".into(),
                doc: "orbit".into(),
                text: replacement.into(),
            })
            .await
            .unwrap(),
        ControlReply::Ok
    );

    let mut updated_answers = BTreeMap::new();
    let mut correction_tasks = BTreeMap::<String, TaskId>::new();
    let mut correction_attempts = BTreeMap::<TaskId, usize>::new();
    let mut corrections_applied = BTreeMap::<String, bool>::new();
    let mut ack_sends = BTreeMap::<String, (String, TaskId)>::new();
    let mut delayed_ack = None;
    tokio::time::timeout(Duration::from_secs(8), async {
        while updated_answers.len() < 2
            || correction_tasks.len() < 2
            || corrections_applied.len() < 2
        {
            match &events.recv().await.unwrap().event {
                RuntimeEvent::MessageSent {
                    from,
                    to,
                    task,
                    kind: BodyKind::Ack,
                    msg,
                    ..
                } if matches!(from.as_str(), "a0" | "a2") && to.as_str() == "a1" => {
                    ack_sends.insert(msg.clone(), (from.to_string(), task.clone()));
                }
                RuntimeEvent::Intervention {
                    action,
                    from,
                    to,
                    kind: BodyKind::Ack,
                    msg,
                } if action == "delay" && to.as_str() == "a1" && delayed_ack.is_none() => {
                    delayed_ack = Some((msg.clone(), from.to_string()));
                }
                RuntimeEvent::MessageSent {
                    from,
                    to,
                    task,
                    kind: BodyKind::Correction,
                    ..
                } if from.as_str() == "a1" && matches!(to.as_str(), "a0" | "a2") => {
                    *correction_attempts.entry(task.clone()).or_default() += 1;
                }
                RuntimeEvent::MessageReceived {
                    agent,
                    kind: BodyKind::Correction,
                    task,
                    ..
                } if matches!(agent.as_str(), "a0" | "a2") => {
                    correction_tasks.insert(agent.to_string(), task.clone());
                }
                RuntimeEvent::CorrectionApplied { agent, .. }
                    if matches!(agent.as_str(), "a0" | "a2") =>
                {
                    corrections_applied.insert(agent.to_string(), true);
                }
                RuntimeEvent::TaskCompleted {
                    agent,
                    answer,
                    root: true,
                    ..
                } if matches!(agent.as_str(), "a0" | "a2") && answer.contains(replacement) => {
                    updated_answers.insert(agent.to_string(), answer.clone());
                }
                _ => {}
            }
        }
    })
    .await
    .expect("both requesters apply and answer from the updated evidence");
    assert_eq!(updated_answers.len(), 2);

    // The intervention starts only after the first real correction has caused its
    // requester agent to enqueue an Ack. While that Ack is held, the sender must retry.
    let (ack_msg, ack_sender, ack_task) = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            match &events.recv().await.unwrap().event {
                RuntimeEvent::MessageSent {
                    from,
                    to,
                    task,
                    kind: BodyKind::Ack,
                    msg,
                    ..
                } if matches!(from.as_str(), "a0" | "a2") && to.as_str() == "a1" => {
                    ack_sends.insert(msg.clone(), (from.to_string(), task.clone()));
                }
                RuntimeEvent::Intervention {
                    action,
                    from,
                    to,
                    kind: BodyKind::Ack,
                    msg,
                } if action == "delay" && to.as_str() == "a1" && delayed_ack.is_none() => {
                    delayed_ack = Some((msg.clone(), from.to_string()));
                }
                RuntimeEvent::MessageSent {
                    from,
                    to,
                    task,
                    kind: BodyKind::Correction,
                    ..
                } if from.as_str() == "a1" && matches!(to.as_str(), "a0" | "a2") => {
                    *correction_attempts.entry(task.clone()).or_default() += 1;
                }
                _ => {}
            }
            if let Some((msg, from)) = &delayed_ack
                && let Some((sender, task)) = ack_sends.get(msg)
                && sender == from
                && correction_attempts.get(task).copied().unwrap_or_default() >= 2
            {
                break (msg.clone(), sender.clone(), task.clone());
            }
        }
    })
    .await
    .expect("an ACK is delayed after a genuine correction retry");
    assert_eq!(correction_tasks[&ack_sender], ack_task);
    let other_requester = if ack_sender == "a0" { "a2" } else { "a0" };
    let other_task = correction_tasks[other_requester].clone();
    assert_ne!(ack_task, other_task);

    // This is the ACK for the first delivered attempt: while it is delayed, subsequent
    // correction envelopes are still queued behind it on the node's outbound lane.
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if let RuntimeEvent::MessageReceived {
                agent,
                from,
                task,
                kind: BodyKind::Ack,
                msg,
                ..
            } = &events.recv().await.unwrap().event
                && agent.as_str() == "a1"
                && from.as_str() == ack_sender
                && task == &ack_task
                && msg == &ack_msg
            {
                break;
            }
        }
    })
    .await
    .expect("the delayed original-attempt ACK reaches its correction sender");

    // Synchronize on that exact ACK receipt, then span more than one configured ACK
    // timeout. The acknowledged request's identical retries must stop, but the separate
    // requester's unacknowledged correction must remain live and retry.
    let mut independent_retry = false;
    let same_requester_retry = tokio::time::timeout(Duration::from_millis(1200), async {
        loop {
            if let RuntimeEvent::MessageSent {
                from,
                task,
                kind: BodyKind::Correction,
                ..
            } = &events.recv().await.unwrap().event
                && from.as_str() == "a1"
            {
                if task == &ack_task {
                    break;
                }
                if task == &other_task {
                    independent_retry = true;
                }
            }
        }
    })
    .await;
    assert!(
        same_requester_retry.is_err(),
        "the delayed ACK for an earlier identical attempt did not retire its retry lineage"
    );
    assert!(
        independent_retry,
        "the ACK for one requester retired another requester's correction"
    );

    tokio::time::timeout(Duration::from_secs(12), async {
        loop {
            if node.is_quiescent() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("the node becomes genuinely quiescent after all correction ACKs settle");
    node.stop().await;
}

/// A status query repairs a lost verified lookup reply on its original request, without
/// another model decision, logical request, or search. The receiver fetches the real bytes.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_status_probe_repairs_a_lost_lookup_without_a_new_request() {
    lookup_status_repair(false).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_status_probe_does_not_replay_lookup_evidence_from_before_an_update() {
    lookup_status_repair(true).await;
}

async fn lookup_status_repair(update: bool) {
    let scenario = scenario::cooperative(2, 2026101617);
    // This lookup has no scenario driver applying later document-correction events.
    let expected = scenario
        .shards
        .iter()
        .find(|s| s.id == "s1")
        .unwrap()
        .documents
        .iter()
        .find(|d| d.id == "orbit")
        .unwrap()
        .text
        .lines()
        .find(|line| line.contains("orbit altitude"))
        .unwrap()
        .to_owned();
    let replacement = "The orbit altitude is now 719 km.";
    let expected = if update {
        replacement.to_owned()
    } else {
        expected
    };
    let mut config = NodeConfig::local(
        "lookup-repair",
        MeasurementLabel {
            transport: TransportLabel::LocalProcess,
            backend: BackendKind::DeterministicTest,
        },
    );
    config.interventions = swarm_core::intervene::Interventions {
        list: vec!["drop:evidence_response:0.5".parse().unwrap()],
        // The first reply is lost; the status-triggered retransmission arrives.
        seed: 6,
    };
    let node = Node::spawn(config, Arc::new(DeterministicTestBackend::default())).unwrap();
    node.install_shards(&scenario, &["a1".to_owned()].into_iter().collect())
        .unwrap();
    let mut events = node.events.subscribe();
    for (id, shard) in [("a0", None), ("a1", Some("s1".to_owned()))] {
        swarm_core::agent::spawn_agent(
            &node,
            swarm_core::agent::AgentSpec {
                id: AgentId::new(id),
                role: "lookup participant".into(),
                actor: Actor::Worker,
                supervisor: None,
                responsibilities: vec![],
                shard,
                birth: None,
            },
            Arc::new(swarm_core::policy::DecisionPolicy::default()),
        )
        .await
        .unwrap();
    }
    assert_eq!(
        node.client()
            .rpc(ControlRequest::Assign {
                agent: AgentId::new("a0"),
                task: swarm_core::task::TaskSpec {
                    id: TaskId::new("fresh-lookup-repair"),
                    question: "Find the orbit altitude".into(),
                    facts: vec![swarm_core::task::FactSpec {
                        request: FactRequest {
                            key: "orbit_altitude".into(),
                            topic: "orbit".into(),
                            query: "orbit altitude".into(),
                            needs: vec![],
                        },
                        max_sources: 1,
                    }],
                    answer_template: "{orbit_altitude}".into(),
                },
            })
            .await
            .unwrap(),
        ControlReply::Ok
    );
    let (answer, requests) = tokio::time::timeout(Duration::from_secs(5), async {
        let mut requests = 0;
        let mut updated = false;
        loop {
            match &events.recv().await.unwrap().event {
                RuntimeEvent::Intervention {
                    action,
                    from,
                    kind: BodyKind::EvidenceResponse,
                    ..
                } if update && !updated && action == "drop" && from.as_str() == "a1" => {
                    assert_eq!(
                        node.client()
                            .rpc(ControlRequest::UpdateDocument {
                                shard: "s1".into(),
                                doc: "orbit".into(),
                                text: replacement.into(),
                            })
                            .await
                            .unwrap(),
                        ControlReply::Ok
                    );
                    updated = true;
                }
                RuntimeEvent::MessageSent {
                    from,
                    kind: BodyKind::EvidenceRequest,
                    ..
                } if from.as_str() == "a0" => requests += 1,
                RuntimeEvent::TaskCompleted { agent, answer, .. } if agent.as_str() == "a0" => {
                    assert_eq!(updated, update);
                    break (answer.clone(), requests);
                }
                _ => {}
            }
        }
    })
    .await
    .unwrap();
    assert_eq!(answer, expected);
    assert!(
        node.metrics.get(Counter::InterventionDropped) > 0,
        "fixture lost no reply"
    );
    if !update {
        assert_eq!(requests, 1, "repair started another logical lookup");
    }
    assert_eq!(node.metrics.get(Counter::InvalidActions), 0);
    node.stop().await;
}

/// A Finding closes the request's source, not the delegated peer's ability to report
/// work on revised evidence. Late progress is stale, not a malformed receipt.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn progress_after_finding_is_valid_but_stale_and_correction_still_applies() {
    let node = node(
        Limits::default(),
        LatentPolicy::default(),
        InboxConfig::default(),
    );
    let mut events = node.events.subscribe();
    let scenario = scenario::cooperative(2, 5);
    node.install_shards(&scenario, &["a1".to_string()].into_iter().collect())
        .unwrap();
    let mut peer = descriptor(&node, "a1");
    peer.responsibilities = vec!["orbit".into()];
    peer.holdings = vec!["orbit".into()];
    let mailbox = node.attach_mailbox(peer);
    let _intruder = node.attach_mailbox(descriptor(&node, "intruder"));
    swarm_core::agent::spawn_agent(
        &node,
        swarm_core::agent::AgentSpec {
            id: AgentId::new("a0"),
            role: "requester".into(),
            actor: Actor::Worker,
            supervisor: None,
            responsibilities: vec![],
            shard: None,
            birth: None,
        },
        Arc::new(swarm_core::policy::DecisionPolicy::default()),
    )
    .await
    .unwrap();
    let task = swarm_core::task::TaskSpec {
        id: TaskId::new("lookup"),
        question: "Find the orbit altitude".into(),
        facts: vec![swarm_core::task::FactSpec {
            request: FactRequest {
                key: "orbit_altitude".into(),
                topic: "orbit".into(),
                query: "orbit altitude".into(),
                needs: vec![],
            },
            max_sources: 1,
        }],
        answer_template: "{orbit_altitude}".into(),
    };
    assert_eq!(
        node.client()
            .rpc(ControlRequest::Assign {
                agent: AgentId::new("a0"),
                task,
            })
            .await
            .unwrap(),
        ControlReply::Ok
    );
    let request = tokio::time::timeout(Duration::from_secs(5), mailbox.recv())
        .await
        .unwrap()
        .envelope;
    assert!(matches!(&request.body, Body::Delegate(_)));
    let old = item(&scenario, node.id, "orbit_altitude", "orbit", "The orbit").reference;
    let reply = |from: &str, seq: u64, body: Body| {
        let mut env = envelope(&node, from, "a0", seq, body);
        env.task = request.task.clone();
        env.correlation = Some(request.id);
        env
    };
    let finding = reply(
        "a1",
        1,
        Body::Finding(Finding {
            fact: "orbit_altitude".into(),
            summary: "orbit altitude found".into(),
            refs: vec![old.clone()],
        }),
    );
    assert_eq!(deliver(&node, finding).await, DeliveryStatus::Accepted);
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if let RuntimeEvent::FactKnown {
                agent, task, fact, ..
            } = &events.recv().await.unwrap().event
                && agent.as_str() == "a0"
                && task.as_str() == "lookup"
                && fact == "orbit_altitude"
            {
                break;
            }
        }
    })
    .await
    .unwrap();
    let changed =
        "Tracking summary (revised).\nThe orbit altitude is now 412 km.\nInclination is nominal.";
    node.update_document("s1", "orbit", changed).unwrap();
    let late = reply(
        "a1",
        2,
        Body::Progress(Progress {
            key: "status".into(),
            permille: 0,
            note: "searching s1 for orbit_altitude after revision".into(),
        }),
    );
    let late_id = late.id.short();
    assert_eq!(deliver(&node, late).await, DeliveryStatus::Accepted);
    let mut check = None;
    let mut received = false;
    let mut stale = false;
    tokio::time::timeout(Duration::from_secs(5), async {
        while check.is_none() || !received || !stale {
            match &events.recv().await.unwrap().event {
                RuntimeEvent::ProtocolCheck {
                    msg,
                    direction: ProtocolDirection::Receive,
                    valid,
                    reason,
                    ..
                } if msg == &late_id => check = Some((*valid, reason.clone())),
                RuntimeEvent::MessageReceived { msg, .. } if msg == &late_id => received = true,
                RuntimeEvent::StaleResult {
                    agent,
                    task,
                    kind: BodyKind::Progress,
                    from,
                } if agent.as_str() == "a0" && task == &request.task && from.as_str() == "a1" => {
                    stale = true
                }
                _ => {}
            }
        }
    })
    .await
    .unwrap();
    assert_eq!(check, Some((true, None)));
    assert!(received && stale);
    for (from, seq, correlation, subtask, expected) in [
        (
            "intruder",
            1,
            request.id,
            None,
            "reply not from the asked peer",
        ),
        (
            "a1",
            3,
            MessageId::derive(&AgentId::new("a0"), 0, 999),
            None,
            "reply for unknown request",
        ),
        (
            "a1",
            5,
            request.id,
            Some("lookup/other"),
            "reply for a different subtask",
        ),
    ] {
        let mut bad = reply(
            from,
            seq,
            Body::Progress(Progress {
                key: "status".into(),
                permille: 0,
                note: "untrusted progress".into(),
            }),
        );
        bad.correlation = Some(correlation);
        if let Some(subtask) = subtask {
            bad.task = TaskId::new(subtask);
        }
        let id = bad.id.short();
        assert_eq!(deliver(&node, bad).await, DeliveryStatus::Accepted);
        let reason = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                if let RuntimeEvent::ProtocolCheck {
                    msg,
                    direction: ProtocolDirection::Receive,
                    valid: false,
                    reason: Some(reason),
                    ..
                } = &events.recv().await.unwrap().event
                    && msg == &id
                {
                    break reason.clone();
                }
            }
        })
        .await
        .unwrap();
        assert_eq!(reason, expected);
    }
    let mut revised = scenario.clone();
    revised.shards[1].documents[0].text = changed.into();
    let replacement = item(&revised, node.id, "orbit_altitude", "orbit", "The orbit").reference;
    let correction = reply(
        "a1",
        4,
        Body::Correction(Correction {
            fact: "orbit_altitude".into(),
            supersedes: old.hash,
            replacement: vec![replacement],
            reason: "document revised".into(),
        }),
    );
    let correction_id = correction.id.short();
    assert_eq!(deliver(&node, correction).await, DeliveryStatus::Accepted);
    let mut accepted = false;
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            match &events.recv().await.unwrap().event {
                RuntimeEvent::ProtocolCheck {
                    msg,
                    direction: ProtocolDirection::Receive,
                    valid: true,
                    ..
                } if msg == &correction_id => accepted = true,
                RuntimeEvent::CorrectionApplied { agent, task, fact }
                    if agent.as_str() == "a0"
                        && task.as_str() == "lookup"
                        && fact == "orbit_altitude" =>
                {
                    break;
                }
                _ => {}
            }
        }
    })
    .await
    .unwrap();
    assert!(accepted);
    node.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cooperative_scenario_shows_all_behaviours_for_every_size() {
    for n in 2..=4 {
        for dependent in [false, true] {
            let s = scenario::cooperative_with(n, 11, dependent);
            let summary = run_local(
                &s,
                Arc::new(DeterministicTestBackend::default()),
                RunConfig::default(),
            )
            .await
            .unwrap();
            assert_cooperative_with(&summary, n, !(dependent && n < 4));
            assert_eq!(summary.label.backend, BackendKind::DeterministicTest);
            assert_eq!(summary.label.transport, TransportLabel::LocalProcess);
            let c = &summary.metrics.counters;
            // The rule waits for the codename, so no request goes out without it.
            assert_eq!(c["requests_unresolved"], 0, "n={n} dependent={dependent}");
            if dependent {
                assert!(c["payload_items_sent"] >= 2, "orbit + fuel carry it: {c:?}");
            } else {
                assert_eq!(c["payload_items_sent"], 0, "nothing needed, nothing sent");
            }
        }
    }
}

/// Exact evidence item for the sentence of `doc` (in the scenario's shards) starting with
/// `prefix`, referenced like a search hit on a node with id `holder`.
fn item(s: &Scenario, holder: NodeId, fact: &str, doc: &str, prefix: &str) -> PayloadItem {
    let (shard, d) = s
        .shards
        .iter()
        .find_map(|sh| sh.documents.iter().find(|d| d.id == doc).map(|d| (sh, d)))
        .unwrap();
    let start = d.text.find(prefix).unwrap();
    let end = start + d.text[start..].find(['.', '\n']).unwrap() + 1;
    PayloadItem {
        fact: fact.into(),
        reference: EvidenceRef {
            hash: ContentHash::of(d.text.as_bytes()),
            size: d.text.len() as u64,
            media_type: d.media_type.clone(),
            source: SourceRef {
                holder,
                agent: AgentId::new(&shard.owner),
                shard: shard.id.clone(),
                doc: d.id.clone(),
            },
            span: Some(Span {
                start: start as u64,
                end: end as u64,
            }),
        },
        text: d.text[start..end].to_owned(),
    }
}

#[tokio::test]
async fn holder_resolves_placeholders_only_from_attached_exact_evidence() {
    let node = node(
        Limits::default(),
        LatentPolicy::default(),
        InboxConfig::default(),
    );
    let s = scenario::cooperative_with(3, 5, true);
    // a1 holds the orbit document but not the mission brief.
    let hosted = ["a1".to_string()].into_iter().collect();
    node.install_shards(&s, &hosted).unwrap();
    let boss = node.attach_mailbox(descriptor(&node, "boss"));
    swarm_core::agent::spawn_agent(
        &node,
        swarm_core::agent::AgentSpec {
            id: AgentId::new("a1"),
            role: "orbital".into(),
            actor: swarm_core::protocol::Actor::Worker,
            supervisor: None,
            responsibilities: vec![],
            shard: Some("s1".into()),
            birth: None,
        },
        Arc::new(swarm_core::policy::DecisionPolicy::default()),
    )
    .await
    .unwrap();
    let orbit = s.tasks[0].spec().facts[1].request.clone();
    assert_eq!(orbit.query, "orbit altitude {mission_codename}");
    let codename = item(&s, node.id, "mission_codename", "brief", "Mission ");
    // Exact evidence, but of the wrong sentence: the value rule finds nothing in it.
    let wrong = item(&s, node.id, "mission_codename", "brief", "The ground");
    // Right key and rule, but for another fact's sentence under the needed key.
    let fuel = item(&s, node.id, "fuel_type", "brief", "Mission ");

    let mut seq = 0;
    let mut ask = async |payload: Vec<PayloadItem>| -> EvidenceResponse {
        seq += 1;
        let mut env = envelope(
            &node,
            "boss",
            "a1",
            seq,
            Body::EvidenceRequest(EvidenceRequest {
                fact: orbit.clone(),
                max_refs: 4,
                payload,
            }),
        );
        env.task = TaskId::new(format!("t1/q{seq}"));
        assert_eq!(deliver(&node, env.clone()).await, DeliveryStatus::Accepted);
        let receipt = tokio::time::timeout(Duration::from_secs(5), boss.recv())
            .await
            .unwrap();
        assert_eq!(receipt.envelope.correlation, Some(env.id));
        assert!(matches!(
            &receipt.envelope.body,
            Body::Ack(Ack { of }) if *of == env.id
        ));
        let q = tokio::time::timeout(Duration::from_secs(5), boss.recv())
            .await
            .unwrap();
        assert_eq!(q.envelope.correlation, Some(env.id));
        let Body::EvidenceResponse(r) = &q.envelope.body else {
            panic!("expected EvidenceResponse, got {:?}", q.envelope.body)
        };
        r.clone()
    };

    for (label, payload) in [
        ("no payload", vec![]),
        ("wrong sentence", vec![wrong]),
        ("wrong fact key", vec![fuel]),
    ] {
        let r = ask(payload).await;
        assert!(r.refs.is_empty(), "{label}: {r:?}");
        assert_eq!(r.unresolved, ["mission_codename"], "{label}");
    }
    let r = ask(vec![codename.clone()]).await;
    assert!(r.unresolved.is_empty());
    assert_eq!(r.refs.len(), 1, "resolved query finds the orbit sentence");
    let text = node
        .fetch_artifact(&AgentId::new("boss"), &r.refs[0])
        .await
        .unwrap();
    let span = r.refs[0].span.unwrap();
    let mission = codename.text.split(' ').nth(1).unwrap();
    let sentence = std::str::from_utf8(&text[span.start as usize..span.end as usize]).unwrap();
    assert!(
        sentence.starts_with(&format!("The orbit altitude of {mission} is ")),
        "{sentence}"
    );
    assert_eq!(node.metrics.get(Counter::PlaceholdersUnresolved), 3);

    // Payload items must be the exact referenced span and are bounded, on receipt too.
    let mut paraphrase = codename.clone();
    paraphrase.text = paraphrase.text.replace("Mission", "Project");
    paraphrase.text.push('!');
    let bad = |seq: u64, payload: Vec<PayloadItem>| {
        envelope(
            &node,
            "boss",
            "a1",
            seq,
            Body::EvidenceRequest(EvidenceRequest {
                fact: orbit.clone(),
                max_refs: 4,
                payload,
            }),
        )
    };
    assert!(matches!(
        deliver(&node, bad(100, vec![paraphrase])).await,
        DeliveryStatus::Rejected(RejectReason::Invalid(_))
    ));
    let too_many = vec![codename.clone(); Limits::default().max_payload_items + 1];
    assert!(matches!(
        deliver(&node, bad(101, too_many.clone())).await,
        DeliveryStatus::Rejected(RejectReason::TooLarge { .. })
    ));
    // The sender side applies the same check before anything is queued.
    assert!(matches!(
        Limits::default().check_envelope(&bad(102, too_many), &LatentPolicy::default()),
        Err(RejectReason::TooLarge { .. })
    ));
    let tight = Limits {
        max_payload_item_bytes: codename.text.len() - 1,
        ..Limits::default()
    };
    assert!(matches!(
        tight.check_envelope(&bad(103, vec![codename]), &LatentPolicy::default()),
        Err(RejectReason::TooLarge { .. })
    ));
}

/// Found by the measurement run (single-agent + changed question, ~1 in 20): a search whose
/// shard revision was superseded by a document update between the decision and the tool
/// run used to count as "not found", so the fact was never searched again and the answer
/// said `[missing: ...]`. It must be searched again instead. (Replayed from a log so the
/// race is deterministic.)
#[tokio::test]
async fn search_raced_by_a_document_update_is_retried_not_reported_missing() {
    use swarm_core::agent::{AgentEvent, AgentSpec, LogRecord, Resolution, replay};
    use swarm_core::task::{FactStatus, LocalSearch};
    use swarm_core::tools::{SearchHit, ToolOutput};

    let s = scenario::cooperative(2, 1);
    let spec = s.tasks[0].spec();
    let task = spec.id.clone();
    let fact = spec.facts[0].request.key.clone();
    let search = CandidateAction::new(catalog::SEARCH_LOCAL, "search")
        .arg("fact", fact.as_str())
        .arg("topic", spec.facts[0].request.topic.as_str());
    let run = |output: ToolOutput, update_during: bool| {
        let (s, spec, task, fact, search) = (
            s.clone(),
            spec.clone(),
            task.clone(),
            fact.clone(),
            search.clone(),
        );
        async move {
            let node = node(
                Limits::default(),
                LatentPolicy::default(),
                InboxConfig::default(),
            );
            node.install_shards(&s, &["a0".to_string()].into_iter().collect())
                .unwrap();
            let records = vec![
                LogRecord {
                    offset: 0,
                    at_ms: 1,
                    event: AgentEvent::Assigned(spec),
                },
                LogRecord {
                    offset: 1,
                    at_ms: 2,
                    event: AgentEvent::Committed {
                        task: task.clone(),
                        action: search,
                        snapshot: StateVersion {
                            epoch: 0,
                            offset: 1,
                        },
                        resolution: Resolution::Search {
                            shard: "s0".into(),
                            revision: 0,
                        },
                        context: None,
                    },
                },
                LogRecord {
                    offset: 2,
                    at_ms: 3,
                    event: AgentEvent::ToolDone {
                        task: task.clone(),
                        fact: Some(fact),
                        output,
                        cached: false,
                    },
                },
            ];
            let mut records = records;
            if update_during {
                // The owner applies a document update while the search is running.
                let done = records.pop().unwrap();
                records.push(LogRecord {
                    offset: 2,
                    at_ms: 3,
                    event: AgentEvent::DocumentUpdated {
                        shard: "s0".into(),
                        doc: "brief".into(),
                        old: Some(ContentHash::of(b"previous brief")),
                    },
                });
                records.push(LogRecord { offset: 3, ..done });
            }
            let spec = AgentSpec {
                id: AgentId::new("a0"),
                role: "coordinator".into(),
                actor: swarm_core::protocol::Actor::Worker,
                supervisor: None,
                responsibilities: vec![],
                shard: Some("s0".into()),
                birth: None,
            };
            let (st, _) = replay(
                &node,
                spec,
                Arc::new(swarm_core::policy::DecisionPolicy::default()),
                None,
                &records,
            )
            .await
            .unwrap();
            st.tasks[&task].facts[0].clone()
        }
    };
    let raced = run(ToolOutput::StaleRevision, false).await;
    assert_eq!(raced.local, LocalSearch::NotTried, "searched again");
    assert_eq!(raced.status(), FactStatus::Missing);
    // An actual empty result is still "not found".
    let empty = run(ToolOutput::SearchHits(vec![]), false).await;
    assert_eq!(empty.local, LocalSearch::NotFound);
    assert_eq!(empty.status(), FactStatus::NotFoundLocal);
    // A document update applied while the search ran (the tool may have searched the old
    // text, whether it hit or missed): the result is not used, the fact is searched again.
    let stale_miss = run(ToolOutput::SearchHits(vec![]), true).await;
    assert_eq!(stale_miss.local, LocalSearch::NotTried);
    let old_hit = SearchHit {
        reference: EvidenceRef {
            hash: ContentHash::of(b"previous brief"),
            size: 14,
            media_type: "text/plain".into(),
            source: SourceRef {
                holder: NodeId::local_named("test"),
                agent: AgentId::new("a0"),
                shard: "s0".into(),
                doc: "brief".into(),
            },
            span: Some(Span { start: 0, end: 14 }),
        },
        text: "previous brief".into(),
    };
    let stale_hit = run(ToolOutput::SearchHits(vec![old_hit]), true).await;
    assert_eq!(stale_hit.local, LocalSearch::NotTried);
    assert!(
        stale_hit.evidence.is_none(),
        "no evidence from a superseded version"
    );
}

#[tokio::test]
async fn duplicate_delivery_is_idempotent_end_to_end() {
    let node = node(
        Limits::default(),
        LatentPolicy::default(),
        InboxConfig::default(),
    );
    let s = scenario::cooperative(3, 5);
    let hosted = ["a1".to_string()].into_iter().collect();
    node.install_shards(&s, &hosted).unwrap();
    let boss = node.attach_mailbox(descriptor(&node, "boss"));
    swarm_core::agent::spawn_agent(
        &node,
        swarm_core::agent::AgentSpec {
            id: AgentId::new("a1"),
            role: "orbital".into(),
            actor: swarm_core::protocol::Actor::Worker,
            supervisor: None,
            responsibilities: vec!["orbit".into()],
            shard: Some("s1".into()),
            birth: None,
        },
        Arc::new(swarm_core::policy::DecisionPolicy::default()),
    )
    .await
    .unwrap();
    let fact = s.tasks[0].facts[1].clone();
    let mut env = envelope(
        &node,
        "boss",
        "a1",
        1,
        Body::Delegate(Delegate {
            question: "find orbit".into(),
            facts: vec![FactRequest {
                key: fact.key.clone(),
                topic: fact.topic.clone(),
                query: fact.query.clone(),
                needs: vec![],
            }],
            depth_budget: 0,
            payload: vec![],
        }),
    );
    env.task = TaskId::new("t1/x");
    assert_eq!(deliver(&node, env.clone()).await, DeliveryStatus::Accepted);
    assert_eq!(deliver(&node, env.clone()).await, DeliveryStatus::Duplicate);

    let mut kinds = Vec::new();
    while !kinds.contains(&BodyKind::Result) {
        let q = tokio::time::timeout(Duration::from_secs(5), boss.recv())
            .await
            .unwrap();
        assert_eq!(q.envelope.correlation, Some(env.id));
        kinds.push(q.envelope.body.kind());
    }
    // Let a (wrong) second task instance show up if the duplicate had been applied.
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert!(boss.try_pop().is_none());
    assert_eq!(
        kinds.iter().filter(|k| **k == BodyKind::Ack).count(),
        1,
        "exactly one Ack: {kinds:?}"
    );
    assert_eq!(kinds.iter().filter(|k| **k == BodyKind::Finding).count(), 1);
    assert_eq!(node.metrics.get(Counter::Duplicates), 1);
}

/// A scorer that is wrong in a fixed way (stand-in for an untrained learned policy).
#[derive(Clone, Copy)]
enum Misbehave {
    /// `wait` if offered, else `defer`.
    WaitOrDefer,
    /// Score indices that name no candidate.
    BadIndices,
}

struct Scripted {
    inner: DeterministicTestBackend,
    mode: Misbehave,
}

#[async_trait]
impl InferenceBackend for Scripted {
    fn info(&self) -> &BackendInfo {
        self.inner.info()
    }
    async fn init_state(&self, a: &AgentId, e: u64) -> ModelResult<StateVersion> {
        self.inner.init_state(a, e).await
    }
    async fn ingest(&self, b: &[IngestBatch]) -> ModelResult<Vec<ModelResult<StateVersion>>> {
        self.inner.ingest(b).await
    }
    async fn snapshot(&self, a: &AgentId) -> ModelResult<Snapshot> {
        self.inner.snapshot(a).await
    }
    async fn release(&self, s: SnapshotId) -> ModelResult<()> {
        self.inner.release(s).await
    }
    async fn read(&self, s: &Snapshot, q: &Question) -> ModelResult<StateRead> {
        self.inner.read(s, q).await
    }
    async fn score(&self, s: &Snapshot, r: &ScoreRequest) -> ModelResult<CandidateScores> {
        let mut out = self.inner.score(s, r).await?;
        match self.mode {
            Misbehave::WaitOrDefer => {
                // Neither passive kind is offered while a proposal is live or nothing can
                // change (docs/RESULTS.md, the defer rules): the scorer then plays the first
                // candidate, which is what "misbehaving scorer" means here.
                let pick = r
                    .candidates
                    .iter()
                    .position(|c| c.kind == catalog::WAIT)
                    .or_else(|| r.candidates.iter().position(|c| c.kind == catalog::DEFER))
                    .unwrap_or(0);
                for (i, sc) in out.scores.iter_mut().enumerate() {
                    sc.score = if i == pick { 10.0 } else { 0.0 };
                }
            }
            Misbehave::BadIndices => {
                for sc in &mut out.scores {
                    sc.index += 100;
                }
            }
        }
        Ok(out)
    }
    async fn checkpoint(&self, a: &AgentId) -> ModelResult<StateCheckpoint> {
        self.inner.checkpoint(a).await
    }
    async fn restore(&self, c: &StateCheckpoint) -> ModelResult<StateVersion> {
        self.inner.restore(c).await
    }
    async fn drop_state(&self, a: &AgentId) -> ModelResult<()> {
        self.inner.drop_state(a).await
    }
}

/// `wait` is a candidate only while the task has pending work; `defer` always is.
#[test]
fn wait_is_offered_only_while_work_is_pending() {
    use swarm_core::policy::{AgentView, DecisionPolicy};
    use swarm_core::task::{LocalSearch, Task, TaskOrigin};
    let spec = scenario::cooperative(2, 1).tasks[0].spec();
    let mut task = Task::new(
        spec.id,
        TaskOrigin::Root,
        spec.question,
        spec.answer_template,
        spec.facts,
        2,
    );
    let view = AgentView::worker(AgentId::new("a0"), vec!["mission".into()], true, vec![]);
    let kinds = |t: &Task| -> Vec<String> {
        DecisionPolicy::default()
            .candidates(t, &view)
            .into_iter()
            .map(|c| c.kind)
            .collect()
    };
    // Nothing pending: neither passive kind is offered, because a later evaluation could not
    // differ — the only remaining step is to act (docs/RESULTS.md, the defer rules).
    let idle = kinds(&task);
    assert!(!idle.iter().any(|k| k == catalog::WAIT), "{idle:?}");
    assert!(!idle.iter().any(|k| k == catalog::DEFER), "{idle:?}");
    // Work pending: both are back.
    task.facts[0].local = LocalSearch::Running;
    let busy = kinds(&task);
    assert!(busy.iter().any(|k| k == catalog::WAIT), "{busy:?}");
    assert!(busy.iter().any(|k| k == catalog::DEFER), "{busy:?}");
}

/// An invalid choice with nothing pending used to leave the task undecided forever. Here
/// the agent claims a shard its node does not host: `search_local` is offered and chosen
/// but rejected at validation, every time. The task must keep being re-decided, with
/// exponential backoff (bounded rate), counted and traced.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn invalid_choices_with_nothing_pending_are_re_decided_with_backoff() {
    let node = node(
        Limits::default(),
        LatentPolicy::default(),
        InboxConfig::default(),
    );
    let mut events = node.events.subscribe();
    swarm_core::agent::spawn_agent(
        &node,
        swarm_core::agent::AgentSpec {
            id: AgentId::new("a0"),
            role: "solo".into(),
            actor: swarm_core::protocol::Actor::Worker,
            supervisor: None,
            responsibilities: vec![],
            shard: Some("ghost".into()),
            birth: None,
        },
        Arc::new(swarm_core::policy::DecisionPolicy::default()),
    )
    .await
    .unwrap();
    let task = scenario::cooperative(2, 1).tasks[1].spec();
    let reply = node
        .client()
        .rpc(ControlRequest::Assign {
            agent: AgentId::new("a0"),
            task,
        })
        .await
        .unwrap();
    assert_eq!(reply, ControlReply::Ok);
    tokio::time::sleep(Duration::from_millis(1_300)).await;
    let invalid = node.metrics.get(Counter::InvalidActions);
    let redecisions = node.metrics.get(Counter::LivenessRedecisions);
    let calls = node.metrics.get(Counter::BackendCalls);
    // Delays 50, 100, 200, 400, 800 ms: about five decisions in 1.3 s, not one.
    assert!((4..=7).contains(&invalid), "invalid={invalid}");
    assert!(
        redecisions >= 3 && redecisions <= invalid,
        "redecisions={redecisions}"
    );
    assert!(calls <= 8, "decision rate bounded by the backoff: {calls}");
    let mut delays = Vec::new();
    while let Ok(ev) = events.try_recv() {
        if let RuntimeEvent::LivenessRedecision {
            last_choice,
            last_valid,
            delay_ms,
            ..
        } = &ev.event
        {
            assert_eq!(last_choice.as_deref(), Some(catalog::SEARCH_LOCAL));
            assert_eq!(*last_valid, Some(false));
            delays.push(*delay_ms);
        }
    }
    assert_eq!(delays.len() as u64, redecisions);
    assert!(delays.windows(2).all(|w| w[1] == 2 * w[0]), "{delays:?}");
    node.stop().await;
}

/// Scorers that always pick a no-op, or return unusable scores, never deadlock or spin: the
/// episode ends (by timeout or by finishing) with a bounded number of decisions.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn misbehaving_scorers_neither_deadlock_nor_spin() {
    let s = scenario::cooperative(3, 1);
    for mode in [Misbehave::WaitOrDefer, Misbehave::BadIndices] {
        let backend = Arc::new(Scripted {
            inner: DeterministicTestBackend::default(),
            mode,
        });
        let r = run_local(
            &s,
            backend,
            RunConfig {
                timeout: Some(Duration::from_millis(1_500)),
                ..RunConfig::default()
            },
        )
        .await
        .unwrap();
        // The invariant is "no spin": whatever the scorer keeps choosing, decisions stay few and
        // nothing is sent. A scorer that picks a passive kind now often cannot — neither wait nor
        // defer is offered while a proposal is live or nothing can change — so the run may instead
        // finish; what must never happen is unbounded re-deciding.
        let calls = r.metrics.counters["backend_calls"];
        // Two root tasks re-decided on the 50/100/200/400/800 ms backoff: a spin would be
        // thousands of calls, a bounded loop is tens.
        assert!(calls <= 40, "bounded re-deciding: {calls}");
        // Messages are no longer zero: with no passive option in some states the scorer plays the
        // first candidate, which may be a communication action. Bounded decisions are the
        // invariant; what a misbehaving scorer chooses is not.
    }
}

/// Wraps a backend and slows down scoring for selected agents.
struct SlowScoring {
    inner: DeterministicTestBackend,
    slow: Vec<AgentId>,
    delay: Duration,
}

#[async_trait]
impl InferenceBackend for SlowScoring {
    fn info(&self) -> &BackendInfo {
        self.inner.info()
    }
    async fn init_state(&self, a: &AgentId, e: u64) -> ModelResult<StateVersion> {
        self.inner.init_state(a, e).await
    }
    async fn ingest(&self, b: &[IngestBatch]) -> ModelResult<Vec<ModelResult<StateVersion>>> {
        self.inner.ingest(b).await
    }
    async fn snapshot(&self, a: &AgentId) -> ModelResult<Snapshot> {
        self.inner.snapshot(a).await
    }
    async fn release(&self, s: SnapshotId) -> ModelResult<()> {
        self.inner.release(s).await
    }
    async fn read(&self, s: &Snapshot, q: &Question) -> ModelResult<StateRead> {
        self.inner.read(s, q).await
    }
    async fn score(&self, s: &Snapshot, r: &ScoreRequest) -> ModelResult<CandidateScores> {
        if self.slow.contains(&s.agent) {
            tokio::time::sleep(self.delay).await;
        }
        self.inner.score(s, r).await
    }
    async fn checkpoint(&self, a: &AgentId) -> ModelResult<StateCheckpoint> {
        self.inner.checkpoint(a).await
    }
    async fn restore(&self, c: &StateCheckpoint) -> ModelResult<StateVersion> {
        self.inner.restore(c).await
    }
    async fn drop_state(&self, a: &AgentId) -> ModelResult<()> {
        self.inner.drop_state(a).await
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn decisions_on_outdated_snapshots_are_discarded_and_redone() {
    let s = scenario::cooperative(3, 3);
    let backend = Arc::new(SlowScoring {
        inner: DeterministicTestBackend::default(),
        slow: vec![AgentId::new("a0")],
        delay: Duration::from_millis(150),
    });
    let events = tmp("stale.jsonl");
    let summary = run_local(
        &s,
        backend,
        RunConfig {
            trace_jsonl: Some(events.clone()),
            ..RunConfig::default()
        },
    )
    .await
    .unwrap();
    assert!(summary.all_correct(), "{:#?}", summary.tasks);
    assert!(summary.metrics.counters["stale_decisions"] >= 1);
    let evs = read_events(&events);
    let mut stale = 0;
    for e in &evs {
        if let RuntimeEvent::Decision {
            agent,
            outcome,
            snapshot_material,
            live_material,
            ..
        } = &e.event
        {
            // Committed exactly when the task did not change while deciding.
            assert_eq!(
                *outcome == DecisionOutcome::Committed,
                snapshot_material == live_material,
                "{e:?}"
            );
            if *outcome == DecisionOutcome::Stale && agent.as_str() == "a0" {
                stale += 1;
            }
        }
    }
    assert!(stale >= 1, "a0's slow decisions must be caught as stale");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn trace_export_has_exact_ingest_stream_and_full_decision_records() {
    let s = scenario::cooperative(3, 9);
    let path = tmp("trace.jsonl");
    let summary = run_local(
        &s,
        Arc::new(DeterministicTestBackend::default()),
        RunConfig {
            trace_jsonl: Some(path.clone()),
            ..RunConfig::default()
        },
    )
    .await
    .unwrap();
    assert!(summary.all_correct());
    let evs = read_events(&path);
    let mut next: BTreeMap<String, u64> = BTreeMap::new();
    let mut decisions = 0;
    for e in &evs {
        match &e.event {
            RuntimeEvent::Ingest {
                agent,
                offset,
                replay,
                ..
            } => {
                assert!(!replay);
                let n = next.entry(agent.to_string()).or_default();
                assert_eq!(
                    *offset, *n,
                    "ingest offsets per agent are contiguous from 0"
                );
                *n += 1;
            }
            RuntimeEvent::Decision {
                packet,
                candidates,
                scores,
                chosen,
                backend,
                ..
            } => {
                decisions += 1;
                assert_eq!(*backend, BackendKind::DeterministicTest);
                assert!(!packet.question.is_empty() && !packet.facts.is_empty());
                assert_eq!(scores.len(), candidates.len());
                // The chosen candidate is the arg-max of the recorded scores.
                let best = scores.iter().map(|s| s.score).fold(f32::MIN, f32::max);
                assert_eq!(scores[*chosen].score, best);
            }
            _ => {}
        }
    }
    assert_eq!(next.len(), 3);
    assert_eq!(
        decisions as u64,
        summary.metrics.counters["decisions"] + summary.metrics.counters["stale_decisions"]
    );
}

fn chain_scenario() -> Scenario {
    let agent = |id: &str, resp: &[&str], shard: &str| ScenarioAgent {
        id: id.into(),
        role: id.into(),
        actor: swarm_core::protocol::Actor::Worker,
        supervisor: None,
        responsibilities: resp.iter().map(|s| s.to_string()).collect(),
        shard: Some(shard.into()),
    };
    let shard =
        |id: &str, owner: &str, topics: &[&str], latency_ms: u64, text: &str| ScenarioShard {
            id: id.into(),
            owner: owner.into(),
            topics: topics.iter().map(|s| s.to_string()).collect(),
            latency_ms,
            documents: vec![ScenarioDocument {
                id: "d".into(),
                media_type: "text/plain".into(),
                text: text.into(),
            }],
        };
    Scenario {
        format: SCENARIO_FORMAT.into(),
        version: SCENARIO_VERSION,
        name: "cancel-chain".into(),
        seed: 0,
        agents: vec![
            agent("a0", &["planning"], "s0"),
            agent("a1", &["x"], "s1"),
            agent("a2", &["x"], "s2"),
        ],
        shards: vec![
            shard("s0", "a0", &["planning"], 1, "Nothing here."),
            shard("s1", "a1", &[], 1, "Nothing here either."),
            shard("s2", "a2", &[], 5_000, "The secret value is 42."),
        ],
        tasks: vec![ScenarioTask {
            id: "t1".into(),
            assignee: "a0".into(),
            question: "What is the secret value?".into(),
            facts: vec![ScenarioFact {
                key: "secret".into(),
                topic: "x".into(),
                query: "secret value".into(),
                max_sources: 1,
                needs: vec![],
                value: None,
            }],
            answer_template: "{secret}".into(),
            expected: BTreeMap::new(),
            communication_useful: true,
            assign_at_start: true,
        }],
        events: vec![ScenarioEvent {
            trigger: Trigger::ToolStarted {
                agent: "a2".into(),
                tool: "search_shard".into(),
            },
            action: Action::CancelTask {
                agent: "a0".into(),
                task: "t1".into(),
            },
        }],
        timeout_ms: 10_000,
    }
}

/// a0 delegates to a1, which (holding nothing) delegates to a2, the holder. a1 passes a2's
/// evidence on to a0. When a2's document changes, a2 corrects a1, and a1 — which cannot
/// notice the change itself — must relay the correction so a0's answer is updated.
///
/// Single-threaded runtime: this test asserts the relay *interleaving*. Under four worker threads a
/// second, valid schedule exists in which a0 is corrected without a1's relay, which made the test
/// load-sensitive (issue #60 tracks the scheduler nondeterminism itself; the relay logic is what this
/// test is for).
#[tokio::test]
async fn corrections_are_relayed_through_a_delegation_chain() {
    let mut s = chain_scenario();
    s.name = "relay-correction".into();
    s.shards[2].latency_ms = 5;
    s.tasks[0].expected = BTreeMap::from([("secret".into(), "43".into())]);
    s.events = vec![ScenarioEvent {
        trigger: Trigger::EvidenceFetched {
            agent: "a0".into(),
            fact: "secret".into(),
        },
        action: Action::UpdateDocument {
            shard: "s2".into(),
            doc: "d".into(),
            text: "The secret value is now 43.".into(),
        },
    }];
    s.validate().unwrap();
    let events = tmp("relay.jsonl");
    let summary = run_local(
        &s,
        Arc::new(DeterministicTestBackend::default()),
        RunConfig {
            trace_jsonl: Some(events.clone()),
            ..RunConfig::default()
        },
    )
    .await
    .unwrap();
    assert!(summary.all_correct(), "{:#?}", summary.tasks);
    let evs = read_events(&events);
    let corrected: Vec<&str> = evs
        .iter()
        .filter_map(|e| match &e.event {
            RuntimeEvent::CorrectionApplied { agent, .. } => Some(agent.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(corrected, ["a1", "a0"], "a2 -> a1, relayed a1 -> a0");
    assert!(evs.iter().any(|e| matches!(
        &e.event,
        RuntimeEvent::MessageSent { from, to, kind: BodyKind::Correction, .. }
            if from.as_str() == "a1" && to.as_str() == "a0"
    )));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn solo_search_uses_the_named_leads_evidence_in_a_merged_shard() {
    let mut s = chain_scenario();
    s.name = "two-leads-one-shard".into();
    s.shards[0].topics = vec!["west".into()];
    s.shards[0].documents[0].text = "Lead Birch is assigned to westward control.".into();
    s.shards[1].topics = vec!["thermal".into()];
    s.shards[1].documents[0].text = "Lead Cedar is assigned to thermal control.".into();
    s.shards[2].topics = vec!["power".into()];
    s.shards[2].latency_ms = 1;
    s.shards[2].documents[0].text = "Cedar power signoff is approved.".into();
    let fact = |key: &str, topic: &str, query: &str| ScenarioFact {
        key: key.into(),
        topic: topic.into(),
        query: query.into(),
        max_sources: 1,
        needs: vec![],
        value: None,
    };
    s.tasks[0].facts = vec![
        ScenarioFact {
            needs: vec!["thermal_lead".into()],
            ..fact("power_signoff", "power", "{thermal_lead} power signoff")
        },
        ScenarioFact {
            value: Some(ValueRule {
                after: "Lead ".into(),
                before: " is".into(),
            }),
            ..fact("west_lead", "west", "westward control lead")
        },
        ScenarioFact {
            value: Some(ValueRule {
                after: "Lead ".into(),
                before: " is".into(),
            }),
            ..fact("thermal_lead", "thermal", "thermal control lead")
        },
    ];
    s.tasks[0].answer_template = "{west_lead} | {thermal_lead} | {power_signoff}".into();
    s.tasks[0].expected = BTreeMap::from([
        ("west_lead".into(), "Lead Birch".into()),
        ("thermal_lead".into(), "Lead Cedar".into()),
        (
            "power_signoff".into(),
            "Cedar power signoff is approved".into(),
        ),
    ]);
    s.events.clear();
    let solo = scenario::single_agent(&s);
    solo.validate().unwrap();
    let summary = run_local(
        &solo,
        Arc::new(DeterministicTestBackend::default()),
        RunConfig::default(),
    )
    .await
    .unwrap();
    assert!(!summary.timed_out, "{:#?}", summary.tasks);
    assert!(summary.all_correct(), "{:#?}", summary.tasks);
    let answer = summary.tasks[0].answer.as_deref().expect("root report");
    assert!(answer.contains("Cedar power signoff is approved"));
    assert!(!answer.contains("[missing:"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cancel_propagates_down_the_delegation_chain_and_aborts_tools() {
    let s = chain_scenario();
    s.validate().unwrap();
    let events = tmp("chain.jsonl");
    let summary = run_local(
        &s,
        Arc::new(DeterministicTestBackend::default()),
        RunConfig {
            trace_jsonl: Some(events.clone()),
            ..RunConfig::default()
        },
    )
    .await
    .unwrap();
    assert!(
        !summary.timed_out,
        "must settle well before a2's 5 s search would finish"
    );
    assert!(summary.tasks[0].cancelled && summary.tasks[0].answer.is_none());
    let evs = read_events(&events);
    let cancelled: Vec<&str> = evs
        .iter()
        .filter_map(|e| match &e.event {
            RuntimeEvent::TaskCancelled { agent, .. } => Some(agent.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(
        cancelled,
        ["a0", "a1", "a2"],
        "cancel must propagate a0 -> a1 -> a2"
    );
    assert!(evs.iter().any(|e| matches!(
        &e.event,
        RuntimeEvent::ToolAborted { agent, .. } if agent.as_str() == "a2"
    )));
    assert!(
        !evs.iter()
            .any(|e| matches!(&e.event, RuntimeEvent::TaskCompleted { .. }))
    );
}

#[tokio::test]
async fn backpressure_retries_required_messages_and_coalesces_updates() {
    let node = node(
        Limits::default(),
        LatentPolicy::default(),
        InboxConfig {
            required_capacity: 2,
            supersedable_capacity: 1,
            retry_after_ms: 5,
            ..Default::default()
        },
    );
    let _sender = node.attach_mailbox(descriptor(&node, "s"));
    let rx = node.attach_mailbox(descriptor(&node, "r"));
    let mut seq = 0;
    for i in 0..10u16 {
        seq += 1;
        let e = Arc::new(envelope(&node, "s", "r", seq, cancel_body()));
        node.enqueue(e).unwrap();
        seq += 1;
        let p = Body::Progress(Progress {
            key: "status".into(),
            permille: i,
            note: String::new(),
        });
        node.enqueue(Arc::new(envelope(&node, "s", "r", seq, p)))
            .unwrap();
    }
    // Let the inbox fill up and the sender hit Overloaded before anything is consumed.
    tokio::time::sleep(Duration::from_millis(100)).await;
    let mut required = Vec::new();
    let mut progress = Vec::new();
    while required.len() < 10 {
        let q = tokio::time::timeout(Duration::from_secs(5), rx.recv())
            .await
            .unwrap();
        match &q.envelope.body {
            Body::Cancel(_) => required.push(q.envelope.order.seq),
            Body::Progress(p) => progress.push(p.permille),
            _ => unreachable!(),
        }
        tokio::time::sleep(Duration::from_millis(2)).await;
    }
    tokio::time::sleep(Duration::from_millis(100)).await;
    while let Some(q) = rx.try_pop() {
        if let Body::Progress(p) = &q.envelope.body {
            progress.push(p.permille);
        }
    }
    let expected: Vec<u64> = (0..10).map(|i| 2 * i + 1).collect();
    assert_eq!(
        required, expected,
        "every required message delivered once, in order"
    );
    assert!(node.metrics.get(Counter::Overloaded) > 0);
    assert!(node.metrics.get(Counter::Retries) > 0);
    assert_eq!(
        progress.last(),
        Some(&9),
        "newest progress update always survives"
    );
    assert!(
        progress.windows(2).all(|w| w[0] < w[1]),
        "no stale update after a newer one"
    );
}

#[tokio::test]
async fn invalid_envelopes_get_typed_rejections_and_counters() {
    let node = node(
        Limits {
            max_text_bytes: 64,
            ..Limits::default()
        },
        LatentPolicy {
            accepted_revision: Some("proto-r1".into()),
        },
        InboxConfig::default(),
    );
    let _s = node.attach_mailbox(descriptor(&node, "s"));
    let _r = node.attach_mailbox(descriptor(&node, "r"));

    let mut e = envelope(&node, "s", "r", 1, cancel_body());
    e.protocol_version = PROTOCOL_VERSION + 1;
    assert!(matches!(
        deliver(&node, e).await,
        DeliveryStatus::Rejected(RejectReason::ProtocolVersion { .. })
    ));

    let e = envelope(
        &node,
        "s",
        "r",
        2,
        Body::Cancel(Cancel {
            reason: "x".repeat(65),
        }),
    );
    assert!(matches!(
        deliver(&node, e).await,
        DeliveryStatus::Rejected(RejectReason::TooLarge { .. })
    ));

    let latent = |rev: &str, len: usize| LatentPayload {
        protocol_revision: rev.into(),
        dims: vec![4],
        dtype: LatentDtype::F32,
        data: vec![0; len].into(),
    };
    let mut e = envelope(&node, "s", "r", 3, cancel_body());
    e.latent = Some(latent("proto-r0", 16));
    assert!(matches!(
        deliver(&node, e).await,
        DeliveryStatus::Rejected(RejectReason::LatentRevisionMismatch { .. })
    ));
    let mut e = envelope(&node, "s", "r", 4, cancel_body());
    e.latent = Some(latent("proto-r1", 15));
    assert!(matches!(
        deliver(&node, e).await,
        DeliveryStatus::Rejected(RejectReason::Invalid(_))
    ));

    // Default nodes have latents disabled entirely.
    let plain = self::node(
        Limits::default(),
        LatentPolicy::default(),
        InboxConfig::default(),
    );
    let _ = plain.attach_mailbox(descriptor(&plain, "s"));
    let _ = plain.attach_mailbox(descriptor(&plain, "r"));
    let mut e = envelope(&plain, "s", "r", 5, cancel_body());
    e.latent = Some(latent("proto-r1", 16));
    assert_eq!(
        deliver(&plain, e).await,
        DeliveryStatus::Rejected(RejectReason::LatentDisabled)
    );

    // Sender claims an agent that is not bound to this node.
    let e = envelope(&node, "ghost", "r", 6, cancel_body());
    assert_eq!(
        deliver(&node, e).await,
        DeliveryStatus::Rejected(RejectReason::UnboundSender)
    );
    let e = envelope(&node, "s", "nobody", 7, cancel_body());
    assert_eq!(
        deliver(&node, e).await,
        DeliveryStatus::Rejected(RejectReason::UnknownRecipient)
    );

    assert_eq!(node.metrics.get(Counter::RejectedProtocolVersion), 1);
    assert_eq!(node.metrics.get(Counter::RejectedTooLarge), 1);
    assert_eq!(node.metrics.get(Counter::RejectedLatent), 1);
    assert_eq!(node.metrics.get(Counter::RejectedUnbound), 1);
    assert_eq!(plain.metrics.get(Counter::RejectedLatent), 1);
}

#[tokio::test]
async fn artifact_fetch_is_chunked_bounded_and_verified() {
    let node = node(
        Limits {
            max_chunk_bytes: 1000,
            max_artifact_bytes: 10_000,
            ..Limits::default()
        },
        LatentPolicy::default(),
        InboxConfig::default(),
    );
    let bytes: Vec<u8> = (0..9_500u32).map(|i| (i % 251) as u8).collect();
    let hash = node
        .artifacts
        .put("application/octet-stream", bytes.clone());
    let mut reference = EvidenceRef {
        hash,
        size: bytes.len() as u64,
        media_type: "application/octet-stream".into(),
        source: SourceRef {
            holder: node.id,
            agent: AgentId::new("a"),
            shard: "s".into(),
            doc: "d".into(),
        },
        span: None,
    };
    let me = AgentId::new("me");
    assert_eq!(node.fetch_artifact(&me, &reference).await.unwrap(), bytes);

    let big = node
        .artifacts
        .put("application/octet-stream", vec![1u8; 10_001]);
    reference.hash = big;
    reference.size = 10_001;
    assert!(node.fetch_artifact(&me, &reference).await.is_err());

    reference.hash = ContentHash::of(b"missing");
    reference.size = 7;
    assert!(
        node.fetch_artifact(&me, &reference)
            .await
            .unwrap_err()
            .contains("not found")
    );
}

struct HeldArtifactFetches {
    requester: Arc<Node>,
    holder: Arc<Node>,
    scenario: Scenario,
    held_rx: tokio::sync::mpsc::Receiver<SwarmMessage>,
    proxies: [tokio::task::JoinHandle<()>; 2],
}

impl HeldArtifactFetches {
    async fn next(&mut self) -> SwarmMessage {
        tokio::time::timeout(Duration::from_secs(5), self.held_rx.recv())
            .await
            .expect("task did not start fetching")
            .unwrap()
    }

    async fn stop(self) {
        for proxy in self.proxies {
            proxy.abort();
        }
        self.requester.stop().await;
        self.holder.stop().await;
    }
}

async fn held_artifact_fetches(seed: u64) -> HeldArtifactFetches {
    let mut requester_config = NodeConfig::local(
        "cancel-fetch-requester",
        MeasurementLabel {
            transport: TransportLabel::LocalProcess,
            backend: BackendKind::DeterministicTest,
        },
    );
    let mut holder_config = NodeConfig::local(
        "held-fetch-peer",
        MeasurementLabel {
            transport: TransportLabel::LocalProcess,
            backend: BackendKind::DeterministicTest,
        },
    );
    requester_config.admission.peers.insert(holder_config.id);
    holder_config.admission.peers.insert(requester_config.id);
    let requester = Node::spawn(
        requester_config,
        Arc::new(DeterministicTestBackend::default()),
    )
    .unwrap();
    let holder = Node::spawn(holder_config, Arc::new(DeterministicTestBackend::default())).unwrap();
    let scenario = scenario::cooperative(2, seed);
    for (node, agent, shard) in [(&requester, "a0", "s0"), (&holder, "a1", "s1")] {
        node.install_shards(&scenario, &[agent.to_owned()].into_iter().collect())
            .unwrap();
        swarm_core::agent::spawn_agent(
            node,
            swarm_core::agent::AgentSpec {
                id: AgentId::new(agent),
                role: "worker".into(),
                actor: Actor::Worker,
                supervisor: None,
                responsibilities: vec![],
                shard: Some(shard.into()),
                birth: None,
            },
            Arc::new(swarm_core::policy::DecisionPolicy::default()),
        )
        .await
        .unwrap();
    }
    requester.directory.bind(AgentId::new("a1"), holder.id);
    holder.directory.bind(AgentId::new("a0"), requester.id);
    let (back_tx, mut back_rx) = tokio::sync::mpsc::channel::<SwarmMessage>(16);
    let local = requester.clone();
    let holder_id = holder.id;
    let return_proxy = tokio::spawn(async move {
        while let Some(message) = back_rx.recv().await {
            local
                .handle(message, swarm_core::node::Origin::Remote(holder_id))
                .await;
        }
    });
    holder.add_route(requester.id, SwarmClient::local(back_tx));
    // Real irpc requests and replies, except that the peer holds both fetch streams open.
    let (tx, mut rx) = tokio::sync::mpsc::channel::<SwarmMessage>(16);
    let (held_tx, held_rx) = tokio::sync::mpsc::channel(4);
    let peer = holder.clone();
    let requester_id = requester.id;
    let proxy = tokio::spawn(async move {
        while let Some(message) = rx.recv().await {
            if matches!(message, SwarmMessage::FetchArtifact(_)) {
                held_tx.send(message).await.unwrap();
            } else {
                peer.handle(message, swarm_core::node::Origin::Remote(requester_id))
                    .await;
            }
        }
    });
    requester.add_route(holder.id, SwarmClient::local(tx));
    requester.hello_peer(holder.id).await.unwrap();
    holder.hello_peer(requester.id).await.unwrap();
    HeldArtifactFetches {
        requester,
        holder,
        scenario,
        held_rx,
        proxies: [proxy, return_proxy],
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn cancelling_a_task_aborts_its_fetch_without_aborting_another_task() {
    let mut fixture = held_artifact_fetches(202610175101).await;
    let requester = fixture.requester.clone();
    let holder = fixture.holder.clone();
    let scenario = &fixture.scenario;
    let mut task = scenario.tasks[0].spec();
    task.facts
        .retain(|fact| fact.request.key == "orbit_altitude");
    task.answer_template = "{orbit_altitude}".into();
    task.id = TaskId::new("cancelled-fetch");
    let mut events = requester.events.subscribe();
    assert_eq!(
        requester
            .client()
            .rpc(ControlRequest::Assign {
                agent: AgentId::new("a0"),
                task: task.clone(),
            })
            .await
            .unwrap(),
        ControlReply::Ok
    );
    let held = fixture.next().await;
    task.id = TaskId::new("surviving-fetch");
    assert_eq!(
        requester
            .client()
            .rpc(ControlRequest::Assign {
                agent: AgentId::new("a0"),
                task,
            })
            .await
            .unwrap(),
        ControlReply::Ok
    );
    let survivor = fixture.next().await;
    assert_eq!(
        requester
            .client()
            .rpc(ControlRequest::CancelTask {
                agent: AgentId::new("a0"),
                task: TaskId::new("cancelled-fetch"),
                reason: "request withdrawn".into(),
            })
            .await
            .unwrap(),
        ControlReply::Ok
    );
    holder
        .handle(survivor, swarm_core::node::Origin::Remote(requester.id))
        .await;
    let answer = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            match &events.recv().await.unwrap().event {
                RuntimeEvent::TaskCompleted { task, answer, .. }
                    if task.as_str() == "surviving-fetch" =>
                {
                    break answer.clone();
                }
                RuntimeEvent::EvidenceFetched { task, .. }
                    if task.as_str() == "cancelled-fetch" =>
                {
                    panic!("cancelled task consumed the held artifact")
                }
                _ => {}
            }
        }
    })
    .await
    .expect("cancelling one fetch prevented the other task from completing");
    assert_eq!(
        answer,
        item(
            &fixture.scenario,
            holder.id,
            "orbit_altitude",
            "orbit",
            "The orbit"
        )
        .text
    );
    let settled = tokio::time::timeout(Duration::from_secs(2), async {
        while !requester.is_quiescent() {
            tokio::task::yield_now().await;
        }
    })
    .await;
    assert!(settled.is_ok(), "cancelled fetch kept the node busy");
    let SwarmMessage::FetchArtifact(irpc::WithChannels { tx, .. }) = held else {
        unreachable!()
    };
    assert!(tx.send(ArtifactChunk::End).await.is_err());
    assert_eq!(requester.metrics.get(Counter::InvalidActions), 0);
    assert_eq!(requester.metrics.get(Counter::DuplicateWork), 0);
    fixture.stop().await;
}

async fn superseded_fetch_does_not_block_completion(corrected: bool) {
    let mut fixture = held_artifact_fetches(202610176101 + u64::from(corrected)).await;
    let requester = fixture.requester.clone();
    let holder = fixture.holder.clone();
    let mut task = fixture.scenario.tasks[0].spec();
    task.id = TaskId::new("superseded-fetch");
    task.facts.retain(|f| f.request.key != "mission_codename");
    task.answer_template = "{orbit_altitude} | {fuel_type}".into();
    let old = item(
        &fixture.scenario,
        holder.id,
        "orbit_altitude",
        "orbit",
        "The orbit",
    );
    let fuel_doc = fixture
        .scenario
        .shards
        .iter()
        .flat_map(|s| &s.documents)
        .find(|d| d.id == "propulsion")
        .unwrap();
    let fuel = item(
        &fixture.scenario,
        holder.id,
        "fuel_type",
        "propulsion",
        fuel_doc.text.lines().nth(1).unwrap(),
    );
    let mut events = requester.events.subscribe();
    assert_eq!(
        requester
            .client()
            .rpc(ControlRequest::Assign {
                agent: AgentId::new("a0"),
                task: task.clone(),
            })
            .await
            .unwrap(),
        ControlReply::Ok
    );
    let first = fixture.next().await;
    let second = fixture.next().await;
    let hash = |message: &SwarmMessage| match message {
        SwarmMessage::FetchArtifact(request) => request.hash,
        _ => unreachable!(),
    };
    let (obsolete, survivor) = if hash(&first) == old.reference.hash {
        (first, second)
    } else {
        (second, first)
    };
    assert_eq!(hash(&obsolete), old.reference.hash);
    assert_eq!(hash(&survivor), fuel.reference.hash);
    let expected = if corrected {
        let (subject, _) = old.text.rsplit_once(" is ").unwrap();
        let revised = format!("{subject} is 627 km.");
        let changed = format!("Tracking summary (revised).\n{revised}\nInclination is nominal.");
        holder.update_document("s1", "orbit", &changed).unwrap();
        let replacement = fixture.next().await;
        assert_eq!(hash(&replacement), ContentHash::of(changed.as_bytes()));
        holder
            .handle(replacement, swarm_core::node::Origin::Remote(requester.id))
            .await;
        format!("{revised} | {}", fuel.text)
    } else {
        task.facts.retain(|f| f.request.key == "fuel_type");
        task.answer_template = "{fuel_type}".into();
        assert_eq!(
            requester
                .client()
                .rpc(ControlRequest::UpdateTask {
                    agent: AgentId::new("a0"),
                    task,
                })
                .await
                .unwrap(),
            ControlReply::Ok
        );
        fuel.text
    };
    holder
        .handle(survivor, swarm_core::node::Origin::Remote(requester.id))
        .await;
    let answer = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            match &events.recv().await.unwrap().event {
                RuntimeEvent::TaskCompleted { task, answer, .. }
                    if task.as_str() == "superseded-fetch" =>
                {
                    break answer.clone();
                }
                RuntimeEvent::EvidenceFetched { text, .. } if text == &old.text => {
                    panic!("superseded evidence was consumed")
                }
                _ => {}
            }
        }
    })
    .await
    .expect("superseding a fetch prevented the live fetch from completing");
    assert_eq!(answer, expected);
    let settled = tokio::time::timeout(Duration::from_secs(2), async {
        while !requester.is_quiescent() {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await;
    assert!(
        settled.is_ok(),
        "superseded fetch kept the node busy (corrected={corrected})"
    );
    let SwarmMessage::FetchArtifact(request) = obsolete else {
        unreachable!()
    };
    assert!(request.tx.send(ArtifactChunk::End).await.is_err());
    assert_eq!(requester.metrics.get(Counter::InvalidActions), 0);
    assert_eq!(requester.metrics.get(Counter::DuplicateWork), 0);
    fixture.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn dropping_a_fact_aborts_its_fetch_without_aborting_a_kept_fact() {
    superseded_fetch_does_not_block_completion(false).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn correcting_a_fact_aborts_its_fetch_without_aborting_a_sibling() {
    superseded_fetch_does_not_block_completion(true).await;
}
