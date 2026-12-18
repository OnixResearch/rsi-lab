//! Latent messages between agents (issue #16), on the deterministic-test backend: what is sent, what
//! a receiver ingests, that checkpoint + replay reproduces it exactly, and that a latent never
//! weakens envelope validation.

mod common;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use common::tmp;
use sha2::{Digest, Sha256};
use swarm_core::agent::{
    AgentEvent, AgentSpec, CheckpointFile, LogRecord, read_agent_files, replay, spawn_agent,
};
use swarm_core::driver::drive;
use swarm_core::limits::{LatentPolicy, Limits};
use swarm_core::metrics::{MeasurementLabel, TransportLabel};
use swarm_core::node::{Node, NodeConfig};
use swarm_core::policy::DecisionPolicy;
use swarm_core::protocol::*;
use swarm_core::scenario::{self, Scenario};
use swarm_model::catalog::{
    ASSIGN_FACT, ASSIGN_SUBTASK, COMPLETE, REASSIGN_FACT, REQUEST_INFORMATION, SHARE_FINDING,
};
use swarm_model::{BackendKind, DeterministicTestBackend, InferenceBackend};

const K: u32 = 4;

fn label() -> MeasurementLabel {
    MeasurementLabel {
        transport: TransportLabel::LocalProcess,
        backend: BackendKind::DeterministicTest,
    }
}

fn spec_of(s: &Scenario, id: &str) -> AgentSpec {
    let a = s.agents.iter().find(|a| a.id == id).unwrap();
    AgentSpec {
        id: AgentId::new(id),
        role: a.role.clone(),
        actor: a.actor,
        supervisor: a.supervisor.as_deref().map(AgentId::new),
        responsibilities: a.responsibilities.clone(),
        shard: a.shard.clone(),
        birth: None,
    }
}

fn node_with(
    latent_k: u32,
    backend: Arc<DeterministicTestBackend>,
    data: Option<std::path::PathBuf>,
) -> Arc<Node> {
    let mut cfg = NodeConfig::local("latent", label());
    cfg.latent_k = latent_k;
    cfg.data_dir = data;
    cfg.checkpoint_every = 1_000_000; // only the final checkpoint
    Node::spawn(cfg, backend as Arc<dyn InferenceBackend>).unwrap()
}

fn sha(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}

/// A durable cooperative run with latents on: every received latent is one its sender composed,
/// and replaying a receiver's log - whole, or from a mid-run checkpoint - reproduces its runtime
/// state and its backend state exactly. The same log replayed with latents off ends in another
/// backend state, so the latent really entered the model.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn latents_are_sent_ingested_and_replayed_exactly() {
    let s = scenario::cooperative_with(3, 21, true);
    let data = tmp("latent-replay");
    let policy = Arc::new(DecisionPolicy::default());
    let backend = Arc::new(DeterministicTestBackend::default());
    let node = node_with(K, backend.clone(), Some(data.to_path_buf()));
    node.install_shards(&s, &s.agents.iter().map(|a| a.id.clone()).collect())
        .unwrap();
    for a in &s.agents {
        spawn_agent(&node, spec_of(&s, &a.id), policy.clone())
            .await
            .unwrap();
    }
    let summary = drive(vec![("latent".into(), node.client())], &s, None, None)
        .await
        .unwrap();
    assert!(summary.all_correct());
    let dim = backend
        .info()
        .latent
        .as_ref()
        .expect("deterministic latent support")
        .dim;
    let counters = &summary.metrics.counters;
    assert!(
        counters["latent_composed"] > 0 && counters["latent_sent"] > 0,
        "{counters:?}"
    );
    assert!(counters["latent_ingested"] > 0, "{counters:?}");
    assert_eq!(
        counters["latent_bytes_sent"],
        counters["latent_sent"] * u64::from(K * dim) * 2
    );
    node.stop().await;

    let mut composed = BTreeSet::new();
    let mut receivers = vec![];
    let mut logs: BTreeMap<String, BTreeMap<u64, LogRecord>> = BTreeMap::new();
    for a in &s.agents {
        let (records, ckpt) =
            read_agent_files(&node.agent_dir(&AgentId::new(&a.id)).unwrap()).unwrap();
        // a composed latent lives only until the Committed that may send it
        assert!(
            ckpt.as_ref()
                .is_none_or(|c| c.state.pending_latent.is_none()),
            "{} ends the run holding a pending latent",
            a.id
        );
        logs.insert(
            a.id.clone(),
            records.iter().map(|r| (r.offset, r.clone())).collect(),
        );
        let mut received = 0;
        for r in &records {
            match &r.event {
                AgentEvent::LatentComposed { latent, .. } => {
                    assert_eq!((latent.rows, latent.dim), (K, dim));
                    composed.insert(sha(&latent.data));
                }
                AgentEvent::Received(env) if env.latent.is_some() => received += 1,
                _ => {}
            }
        }
        if received > 0 {
            receivers.push((
                a.id.clone(),
                records,
                ckpt.expect("final checkpoint written on stop"),
            ));
        }
    }
    assert!(!receivers.is_empty(), "some agent received a latent");
    // every latent is composed for exactly the decision committed next, which can send it
    let eligible = [
        REQUEST_INFORMATION,
        SHARE_FINDING,
        COMPLETE,
        ASSIGN_FACT,
        REASSIGN_FACT,
        ASSIGN_SUBTASK,
    ];
    for log in logs.values() {
        for (offset, r) in log {
            if let AgentEvent::LatentComposed { task, .. } = &r.event {
                let Some(AgentEvent::Committed {
                    task: next, action, ..
                }) = log.get(&(offset + 1)).map(|n| &n.event)
                else {
                    panic!("LatentComposed at {offset} is not followed by its Committed");
                };
                assert_eq!(task, next);
                assert!(
                    eligible.contains(&action.kind.as_str()),
                    "a latent composed for {}",
                    action.kind
                );
            }
        }
    }
    for (_, records, _) in &receivers {
        for r in records {
            if let AgentEvent::Received(env) = &r.event
                && let Some(l) = &env.latent
            {
                assert_eq!(l.dims, vec![K, dim]);
                assert!(
                    composed.contains(&sha(&l.data)),
                    "a received latent no sender composed"
                );
                // ... and it is the latent of the decision whose Committed sent it, never a stale one
                let sender = &logs[env.sender.agent.as_str()];
                let o = env.origin_state.offset;
                let (
                    Some(AgentEvent::LatentComposed { task, latent }),
                    Some(AgentEvent::Committed { task: sent, .. }),
                ) = (
                    sender.get(&(o - 2)).map(|r| &r.event),
                    sender.get(&(o - 1)).map(|r| &r.event),
                )
                else {
                    panic!(
                        "latent from {} at origin {o}: no LatentComposed + Committed before it",
                        env.sender.agent
                    );
                };
                assert_eq!(task, sent);
                assert_eq!(latent.data, l.data);
            }
        }
    }

    for (id, records, final_ckpt) in receivers {
        let agent = AgentId::new(&id);
        // (a) the whole log on a fresh latent-enabled node
        let full_backend = Arc::new(DeterministicTestBackend::default());
        let (full, info) = replay(
            &node_with(K, full_backend.clone(), None),
            spec_of(&s, &id),
            policy.clone(),
            None,
            &records,
        )
        .await
        .unwrap();
        assert_eq!(info.replayed_events as usize, records.len());
        assert_eq!(
            full, final_ckpt.state,
            "{id}: replay from 0 == state at shutdown"
        );
        assert_eq!(
            full_backend.live_state(&agent),
            backend.live_state(&agent),
            "{id}: backend state"
        );

        // (b) a checkpoint after half the log, then the rest
        let k = records.len() / 2;
        let half_backend = Arc::new(DeterministicTestBackend::default());
        let (half, _) = replay(
            &node_with(K, half_backend.clone(), None),
            spec_of(&s, &id),
            policy.clone(),
            None,
            &records[..k],
        )
        .await
        .unwrap();
        let mid = CheckpointFile {
            format: swarm_core::agent::CHECKPOINT_FORMAT,
            agent: agent.clone(),
            state: half,
            backend: half_backend.checkpoint(&agent).await.unwrap(),
        };
        let resumed_backend = Arc::new(DeterministicTestBackend::default());
        let (resumed, info) = replay(
            &node_with(K, resumed_backend.clone(), None),
            spec_of(&s, &id),
            policy.clone(),
            Some(&mid),
            &records,
        )
        .await
        .unwrap();
        assert_eq!(info.checkpoint_offset, Some(k as u64));
        assert_eq!(resumed, full);
        assert_eq!(
            resumed_backend.live_state(&agent),
            full_backend.live_state(&agent)
        );

        // (c) latents off: the same log ingests text only, so the backend ends elsewhere
        let off_backend = Arc::new(DeterministicTestBackend::default());
        replay(
            &node_with(0, off_backend.clone(), None),
            spec_of(&s, &id),
            policy.clone(),
            None,
            &records,
        )
        .await
        .unwrap();
        assert_ne!(
            off_backend.live_state(&agent),
            full_backend.live_state(&agent),
            "{id}"
        );
    }
}

/// The same cooperative run with latents off sends none, composes none, and reports no latent
/// counters, so flag-off metrics keep their exact shape.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn latents_off_send_nothing_and_add_no_counters() {
    let s = scenario::cooperative_with(3, 21, true);
    let data = tmp("latent-off");
    let policy = Arc::new(DecisionPolicy::default());
    let node = node_with(
        0,
        Arc::new(DeterministicTestBackend::default()),
        Some(data.to_path_buf()),
    );
    node.install_shards(&s, &s.agents.iter().map(|a| a.id.clone()).collect())
        .unwrap();
    for a in &s.agents {
        spawn_agent(&node, spec_of(&s, &a.id), policy.clone())
            .await
            .unwrap();
    }
    let summary = drive(vec![("latent".into(), node.client())], &s, None, None)
        .await
        .unwrap();
    assert!(summary.all_correct());
    assert!(
        summary
            .metrics
            .counters
            .keys()
            .all(|c| !c.starts_with("latent_"))
    );
    node.stop().await;
    for a in &s.agents {
        let (records, _) =
            read_agent_files(&node.agent_dir(&AgentId::new(&a.id)).unwrap()).unwrap();
        assert!(records.iter().all(|r| match &r.event {
            AgentEvent::LatentComposed { .. } => false,
            AgentEvent::Received(env) => env.latent.is_none(),
            _ => true,
        }));
    }
}

// ------------------------------------------------------------------------------ envelope checks

fn env(body: Body, latent: Option<LatentPayload>) -> Envelope {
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
        latent,
    }
}

fn latent(rows: u32, dim: u32) -> LatentPayload {
    LatentPayload {
        protocol_revision: "r1".into(),
        dims: vec![rows, dim],
        dtype: LatentDtype::BF16,
        data: vec![7u8; (rows * dim * 2) as usize].into(),
    }
}

fn evidence(span: Option<Span>, size: u64) -> EvidenceRef {
    EvidenceRef {
        hash: ContentHash::of(b"doc"),
        size,
        media_type: "text/plain".into(),
        source: SourceRef {
            holder: NodeId::local_named("n"),
            agent: AgentId::new("s"),
            shard: "s0".into(),
            doc: "d".into(),
        },
        span,
    }
}

fn finding(summary: &str, refs: Vec<EvidenceRef>) -> Body {
    Body::Finding(Finding {
        fact: "f".into(),
        summary: summary.into(),
        refs,
    })
}

fn policy() -> LatentPolicy {
    LatentPolicy {
        accepted_revision: Some("r1".into()),
    }
}

#[test]
fn a_latent_never_changes_how_the_message_itself_is_judged() {
    let limits = Limits::default();
    let good = finding(
        "from s task t: the launch window opens in March",
        vec![evidence(Some(Span { start: 0, end: 3 }), 3)],
    );
    assert!(
        limits
            .check_envelope(&env(good.clone(), Some(latent(4, 64))), &policy())
            .is_ok()
    );
    // an out-of-bounds span is rejected for the same reason with or without a latent
    let bad = finding(
        "from s task t: the launch window opens in March",
        vec![evidence(Some(Span { start: 0, end: 9 }), 3)],
    );
    let plain = limits
        .check_envelope(&env(bad.clone(), None), &policy())
        .unwrap_err();
    let with = limits
        .check_envelope(&env(bad, Some(latent(4, 64))), &policy())
        .unwrap_err();
    assert_eq!(plain, with);
    assert_eq!(
        plain,
        RejectReason::Invalid("evidence span out of bounds".into())
    );
}

#[test]
fn a_latent_rides_only_on_what_a_teammate_hands_over_or_asks_for_with_text() {
    let limits = Limits::default();
    let invalid = |body: Body| {
        limits
            .check_envelope(&env(body, Some(latent(4, 64))), &policy())
            .unwrap_err()
    };
    let fact = || FactRequest {
        key: "launch_window".into(),
        topic: "schedule".into(),
        query: "launch window".into(),
        needs: vec![],
    };
    let carriers = [
        finding("from s task t: a finding", vec![]),
        Body::Delegate(Delegate {
            question: "When does the launch window open?".into(),
            facts: vec![fact()],
            depth_budget: 1,
            payload: vec![],
        }),
        Body::EvidenceRequest(EvidenceRequest {
            fact: fact(),
            max_refs: 1,
            payload: vec![],
        }),
        Body::EvidenceResponse(EvidenceResponse {
            fact: "launch_window".into(),
            refs: vec![],
            unresolved: vec![],
        }),
        Body::Result(TaskResult {
            status: ResultStatus::Completed,
            summary: "1 of 1 facts resolved".into(),
            resolved: vec!["launch_window".into()],
            unresolved: vec![],
        }),
    ];
    for body in carriers {
        let kind = body.kind();
        assert!(
            limits
                .check_envelope(&env(body, Some(latent(1, 64))), &policy())
                .is_ok(),
            "{kind:?} may carry a latent"
        );
    }
    for body in [
        Body::Observation(Observation {
            key: "k".into(),
            text: "x".into(),
            refs: vec![],
        }),
        Body::Cancel(Cancel { reason: "r".into() }),
        Body::Progress(Progress {
            key: "k".into(),
            permille: 500,
            note: "half".into(),
        }),
        finding("", vec![]),
    ] {
        assert!(matches!(invalid(body), RejectReason::Invalid(_)));
    }
    // the same empty finding without a latent is still accepted, exactly as before
    assert!(
        limits
            .check_envelope(&env(finding("", vec![]), None), &policy())
            .is_ok()
    );
}

#[test]
fn a_latent_has_its_own_budget_beside_the_text_envelope() {
    let limits = Limits::default();
    let text = finding("from s task t: a finding", vec![]);
    // 64 x 2048 bf16 = 256 KiB, the whole latent budget, on a message far below 64 KiB of text
    let full = limits
        .check_envelope(&env(text.clone(), Some(latent(64, 2048))), &policy())
        .unwrap();
    assert!(full > limits.max_envelope_bytes);
    assert!(matches!(
        limits.check_envelope(&env(text.clone(), Some(latent(65, 2048))), &policy()),
        Err(RejectReason::TooLarge { .. })
    ));
    // the text cap is unchanged: a too-long body is rejected whatever latent rides with it
    let long = finding(&"x".repeat(limits.max_text_bytes + 1), vec![]);
    assert!(matches!(
        limits.check_envelope(&env(long, Some(latent(1, 64))), &policy()),
        Err(RejectReason::TooLarge { .. })
    ));
    let mut flat = latent(4, 64);
    flat.dims = vec![4 * 64];
    assert!(matches!(
        limits.check_envelope(&env(text, Some(flat)), &policy()),
        Err(RejectReason::Invalid(_))
    ));
    // a peer frame may carry the latent only where latents are accepted
    let off = limits.max_request_frame(false, &LatentPolicy::default());
    let on = limits.max_request_frame(false, &policy());
    assert_eq!(on - off, limits.max_latent_bytes as u64);
}
