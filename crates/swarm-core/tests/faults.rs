//! Backend faults the runtime must survive or surface: failed and lost ingests (the
//! model state must stay in step with the event log), a slow backend (the agent loop must
//! not wait for it), a lost backend (the run fails fast with the reason) and non-finite
//! scores.

mod common;

use std::sync::Arc;
use std::time::{Duration, Instant};

use common::{read_events, tmp};
use parking_lot::Mutex;
use swarm_core::agent::{AgentSpec, spawn_agent};
use swarm_core::driver::{RunConfig, drive, run_local};
use swarm_core::events::RuntimeEvent;
use swarm_core::inbox::InboxConfig;
use swarm_core::metrics::{Counter, MeasurementLabel, TransportLabel};
use swarm_core::node::{Node, NodeConfig};
use swarm_core::policy::{AgentView, DecisionPolicy};
use swarm_core::protocol::*;
use swarm_core::scenario::{self, Scenario};
use swarm_core::task::{Task, TaskOrigin};
use swarm_model::async_trait;
use swarm_model::*;

#[derive(Clone, Copy, Debug)]
enum Fault {
    /// The first `n` ingests of the target agent fail (nothing applied).
    FailIngests(u32),
    /// A backend rejects the entire multi-agent call for one agent's offset.
    AtomicGapOnce,
    /// A backend rejects the entire multi-agent call because one state vanished.
    AtomicUnknownOnce,
    /// The target's first ingest is applied, but the call reports failure (like a timeout
    /// that fired after the backend finished).
    ApplyThenFail,
    /// The target's first ingest reports success without being applied (backend lost it).
    SilentlyDrop,
    /// Every ingest of the target takes this long.
    SlowIngest(Duration),
    /// After this many successful scoring calls, every call fails: connection lost.
    LoseConnectionAfter(u32),
    /// Scores are NaN.
    NanScores,
}

struct Faulty {
    inner: DeterministicTestBackend,
    target: AgentId,
    fault: Fault,
    /// Remaining one-shot faults / scoring calls.
    budget: Mutex<u32>,
    lost: Mutex<bool>,
}

impl Faulty {
    fn new(target: &str, fault: Fault) -> Arc<Self> {
        let budget = match fault {
            Fault::FailIngests(n) | Fault::LoseConnectionAfter(n) => n,
            _ => 1,
        };
        Arc::new(Self {
            inner: DeterministicTestBackend::default(),
            target: AgentId::new(target),
            fault,
            budget: Mutex::new(budget),
            lost: Mutex::new(false),
        })
    }

    /// Takes one unit of the fault budget; true while some is left.
    fn take(&self) -> bool {
        let mut b = self.budget.lock();
        if *b == 0 {
            return false;
        }
        *b -= 1;
        true
    }

    fn check_lost(&self) -> ModelResult<()> {
        if *self.lost.lock() {
            Err(ModelError::ConnectionLost("adapter: injected".into()))
        } else {
            Ok(())
        }
    }

    fn offset(&self, agent: &str) -> u64 {
        self.inner
            .live_state(&AgentId::new(agent))
            .unwrap()
            .version
            .offset
    }
}

#[async_trait]
impl InferenceBackend for Faulty {
    fn info(&self) -> &BackendInfo {
        self.inner.info()
    }
    async fn init_state(&self, a: &AgentId, e: u64) -> ModelResult<StateVersion> {
        self.inner.init_state(a, e).await
    }
    async fn ingest(&self, batches: &[IngestBatch]) -> ModelResult<Vec<ModelResult<StateVersion>>> {
        self.check_lost()?;
        if batches.iter().any(|batch| batch.agent == self.target)
            && matches!(self.fault, Fault::AtomicGapOnce | Fault::AtomicUnknownOnce)
            && self.take()
        {
            return match self.fault {
                Fault::AtomicGapOnce => Err(ModelError::OffsetGap {
                    agent: self.target.clone(),
                    expected: self.offset(self.target.as_str()),
                    got: self.offset(self.target.as_str()) + 1,
                }),
                Fault::AtomicUnknownOnce => Err(ModelError::UnknownAgent(self.target.clone())),
                _ => unreachable!(),
            };
        }
        let mut out = Vec::with_capacity(batches.len());
        for b in batches {
            let mine = b.agent == self.target;
            let r = match self.fault {
                Fault::FailIngests(_) if mine && self.take() => {
                    Err(ModelError::Backend("injected ingest failure".into()))
                }
                Fault::ApplyThenFail if mine && self.take() => {
                    self.inner
                        .ingest(std::slice::from_ref(b))
                        .await?
                        .remove(0)?;
                    Err(ModelError::Backend(
                        "injected: timed out after applying".into(),
                    ))
                }
                Fault::SilentlyDrop if mine && self.take() => Ok(StateVersion {
                    epoch: 0,
                    offset: b.events.last().map_or(0, |e| e.offset + 1),
                }),
                Fault::SlowIngest(d) if mine => {
                    tokio::time::sleep(d).await;
                    self.inner.ingest(std::slice::from_ref(b)).await?.remove(0)
                }
                _ => self.inner.ingest(std::slice::from_ref(b)).await?.remove(0),
            };
            out.push(r);
        }
        Ok(out)
    }
    async fn snapshot(&self, a: &AgentId) -> ModelResult<Snapshot> {
        self.check_lost()?;
        self.inner.snapshot(a).await
    }
    async fn release(&self, s: SnapshotId) -> ModelResult<()> {
        self.inner.release(s).await
    }
    async fn read(&self, s: &Snapshot, q: &Question) -> ModelResult<StateRead> {
        self.check_lost()?;
        self.inner.read(s, q).await
    }
    async fn score(&self, s: &Snapshot, r: &ScoreRequest) -> ModelResult<CandidateScores> {
        self.check_lost()?;
        if let Fault::LoseConnectionAfter(_) = self.fault
            && !self.take()
        {
            *self.lost.lock() = true;
            return Err(ModelError::ConnectionLost("adapter: injected".into()));
        }
        let mut out = self.inner.score(s, r).await?;
        if let Fault::NanScores = self.fault {
            out.scores[0].score = f32::NAN;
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

#[tokio::test(flavor = "current_thread")]
async fn atomic_backend_rejection_attributes_only_the_offending_agent_and_preserves_all_states() {
    for fault in [Fault::AtomicGapOnce, Fault::AtomicUnknownOnce] {
        let backend = Faulty::new("a0", fault);
        let a = AgentId::new("a0");
        let b = AgentId::new("a1");
        backend.init_state(&a, 0).await.unwrap();
        backend.init_state(&b, 0).await.unwrap();
        let node = Node::spawn(
            NodeConfig::local(
                "atomic-attribution",
                MeasurementLabel {
                    transport: TransportLabel::LocalProcess,
                    backend: backend.info().kind,
                },
            ),
            backend.clone(),
        )
        .unwrap();
        let batch = |agent: AgentId| IngestBatch {
            agent,
            events: vec![IngestEvent {
                offset: 0,
                kind: "finding".into(),
                text: "source observation".into(),
                latent: None,
            }],
        };
        let ((_, a_result), (_, b_result)) =
            tokio::join!(node.ingest(batch(a.clone())), node.ingest(batch(b.clone())));
        match fault {
            Fault::AtomicGapOnce => assert!(matches!(
                a_result, Err(ModelError::OffsetGap { agent, expected: 0, got: 1 }) if agent == a
            )),
            Fault::AtomicUnknownOnce => assert!(matches!(
                a_result, Err(ModelError::UnknownAgent(agent)) if agent == a
            )),
            _ => unreachable!(),
        }
        assert!(
            matches!(b_result, Err(ModelError::Backend(_))),
            "healthy agent must retry without applying another agent's resync or unhealthy transition"
        );
        assert_eq!(backend.offset("a0"), 0);
        assert_eq!(backend.offset("a1"), 0);
        let ((_, a_retry), (_, b_retry)) =
            tokio::join!(node.ingest(batch(a)), node.ingest(batch(b)));
        assert_eq!(a_retry.unwrap().offset, 1);
        assert_eq!(b_retry.unwrap().offset, 1);
        node.stop().await;
    }
}

/// Ingest trace records of `agent` (one per event now in the backend state).
fn ingested(trace: &std::path::Path, agent: &str) -> Vec<u64> {
    read_events(trace)
        .into_iter()
        .filter_map(|e| match e.event {
            RuntimeEvent::Ingest {
                agent: a, offset, ..
            } if a.as_str() == agent => Some(offset),
            _ => None,
        })
        .collect()
}

async fn run(
    s: &Scenario,
    backend: Arc<Faulty>,
    trace: &std::path::Path,
) -> anyhow::Result<swarm_core::driver::RunSummary> {
    run_local(
        s,
        backend,
        RunConfig {
            trace_jsonl: Some(trace.to_owned()),
            ..RunConfig::default()
        },
    )
    .await
}

/// The backend state holds exactly the events 0..n once, in order (trace = what it took).
fn assert_in_step(backend: &Faulty, trace: &std::path::Path, agent: &str) {
    let offsets = ingested(trace, agent);
    assert!(!offsets.is_empty());
    assert!(
        offsets.iter().enumerate().all(|(i, o)| *o == i as u64),
        "contiguous, no duplicates: {offsets:?}"
    );
    assert_eq!(backend.offset(agent), offsets.len() as u64);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn failed_ingests_are_retried_with_the_same_offsets() {
    let s = scenario::cooperative(3, 1);
    let backend = Faulty::new("a0", Fault::FailIngests(3));
    let trace = tmp("faults-fail.jsonl");
    let r = run(&s, backend.clone(), &trace).await.unwrap();
    assert!(r.all_correct(), "{:#?}", r.tasks);
    let c = &r.metrics.counters;
    assert_eq!(c["ingest_failures"], 3);
    assert_eq!(c["model_state_resyncs"], 0);
    assert_in_step(&backend, &trace, "a0");
    let failed = read_events(&trace)
        .iter()
        .filter(|e| matches!(&e.event, RuntimeEvent::IngestFailed { agent, .. } if agent.as_str() == "a0"))
        .count();
    assert_eq!(failed, 3);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_ingest_applied_despite_an_error_is_not_applied_twice() {
    let s = scenario::cooperative(3, 1);
    let backend = Faulty::new("a0", Fault::ApplyThenFail);
    let trace = tmp("faults-applied.jsonl");
    let r = run(&s, backend.clone(), &trace).await.unwrap();
    assert!(r.all_correct(), "{:#?}", r.tasks);
    let c = &r.metrics.counters;
    assert_eq!(c["ingest_failures"], 1);
    assert_eq!(
        c["model_state_resyncs"], 1,
        "the retry learns they were applied"
    );
    assert_in_step(&backend, &trace, "a0");
    assert!(read_events(&trace).iter().any(|e| matches!(
        &e.event,
        RuntimeEvent::ModelStateResync { action, .. } if action == "dropped_applied"
    )));
}

/// A backend that lost events it had acknowledged gets them again from the event log.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn events_the_backend_lost_are_reingested_from_the_log() {
    let s = scenario::cooperative(3, 1);
    let backend = Faulty::new("a0", Fault::SilentlyDrop);
    let trace = tmp("faults-lost.jsonl");
    let mut cfg = NodeConfig::local(
        "durable",
        MeasurementLabel {
            transport: TransportLabel::LocalProcess,
            backend: BackendKind::DeterministicTest,
        },
    );
    let data = tmp("faults-lost-data");
    cfg.data_dir = Some(data.clone());
    cfg.trace_jsonl = Some(trace.clone());
    let node = Node::spawn(cfg, backend.clone()).unwrap();
    node.install_shards(&s, &s.agents.iter().map(|a| a.id.clone()).collect())
        .unwrap();
    for a in &s.agents {
        spawn_agent(
            &node,
            AgentSpec {
                id: AgentId::new(&a.id),
                role: a.role.clone(),
                actor: a.actor,
                supervisor: a.supervisor.as_deref().map(AgentId::new),
                responsibilities: a.responsibilities.clone(),
                shard: a.shard.clone(),
                birth: None,
            },
            Arc::new(DecisionPolicy::default()),
        )
        .await
        .unwrap();
    }
    let r = drive(vec![("durable".into(), node.client())], &s, None, None)
        .await
        .unwrap();
    node.stop().await;
    assert!(r.all_correct(), "{:#?}", r.tasks);
    assert_eq!(r.metrics.counters["model_state_resyncs"], 1);
    let evs = read_events(&trace);
    assert!(evs.iter().any(|e| matches!(
        &e.event,
        RuntimeEvent::ModelStateResync { action, .. } if action == "reingested_from_log"
    )));
    // The dropped events were traced when (wrongly) acknowledged and again when re-sent;
    // the backend holds each exactly once.
    let offsets = ingested(&trace, "a0");
    let mut unique = offsets.clone();
    unique.sort();
    unique.dedup();
    assert_eq!(backend.offset("a0"), unique.len() as u64);
    assert!(unique.iter().enumerate().all(|(i, o)| *o == i as u64));
}

/// Without a durable log, lost events cannot be recovered: the agent's model state is
/// unhealthy and the run fails fast with that reason instead of drifting silently.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn unrecoverable_model_state_fails_the_run_fast() {
    let s = scenario::cooperative(3, 1);
    let backend = Faulty::new("a0", Fault::SilentlyDrop);
    let started = Instant::now();
    let err = run(&s, backend, &tmp("faults-unhealthy.jsonl"))
        .await
        .unwrap_err()
        .to_string();
    assert!(err.contains("could not be kept in step"), "{err}");
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "not the 20 s timeout"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_lost_backend_fails_the_run_fast_with_the_reason() {
    let s = scenario::cooperative(3, 1);
    let backend = Faulty::new("a0", Fault::LoseConnectionAfter(3));
    let started = Instant::now();
    let err = run(&s, backend, &tmp("faults-lost-conn.jsonl"))
        .await
        .unwrap_err()
        .to_string();
    assert!(err.contains("backend connection lost"), "{err}");
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "not the 20 s timeout"
    );
}

fn test_node(backend: Arc<Faulty>, ingest_timeout: Duration) -> Arc<Node> {
    let mut cfg = NodeConfig::local(
        "slow",
        MeasurementLabel {
            transport: TransportLabel::LocalProcess,
            backend: BackendKind::DeterministicTest,
        },
    );
    cfg.inbox = InboxConfig::default();
    cfg.ingest_timeout = ingest_timeout;
    Node::spawn(cfg, backend).unwrap()
}

async fn delegate_to_a1(node: &Arc<Node>, s: &Scenario, seq: u64) -> MessageId {
    let fact = s.tasks[0].spec().facts[1].request.clone();
    let sender = AgentId::new("boss");
    let env = Envelope {
        protocol_version: PROTOCOL_VERSION,
        id: MessageId::derive(&sender, 0, seq),
        correlation: None,
        task: TaskId::new(format!("t1/q{seq}")),
        sender: AgentAddr {
            agent: sender,
            node: node.id,
        },
        recipient: AgentId::new("a1"),
        origin_state: StateStamp::default(),
        order: Ordering { seq, lamport: seq },
        sent_at_ms: 0,
        expires_at_ms: None,
        deadline_ms: None,
        body: Body::Delegate(Delegate {
            question: "find orbit".into(),
            facts: vec![fact],
            depth_budget: 0,
            payload: vec![],
        }),
        latent: None,
    };
    let id = env.id;
    let status = node
        .client()
        .rpc(Deliver {
            envelope: Arc::new(env),
        })
        .await
        .unwrap();
    assert_eq!(status, DeliveryStatus::Accepted);
    id
}

async fn spawn_a1(node: &Arc<Node>, s: &Scenario) -> Arc<swarm_core::inbox::Inbox> {
    node.install_shards(s, &["a1".to_string()].into_iter().collect())
        .unwrap();
    let boss = node.attach_mailbox(AgentDescriptor {
        agent: AgentId::new("boss"),
        node: node.id,
        role: "mailbox".into(),
        actor: swarm_core::protocol::Actor::Worker,
        supervisor: None,
        responsibilities: vec![],
        holdings: vec![],
        available: true,
        load: 0,
    });
    spawn_agent(
        node,
        AgentSpec {
            id: AgentId::new("a1"),
            role: "orbital".into(),
            actor: swarm_core::protocol::Actor::Worker,
            supervisor: None,
            responsibilities: vec!["orbit".into()],
            shard: Some("s1".into()),
            birth: None,
        },
        Arc::new(DecisionPolicy::default()),
    )
    .await
    .unwrap();
    boss
}

/// A slow model ingest does not stall the agent loop: a second request arriving while the
/// first one's events are being ingested is acknowledged at once, and both finish.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn slow_ingestion_does_not_block_the_agent_loop() {
    let s = scenario::cooperative(3, 5);
    let backend = Faulty::new("a1", Fault::SlowIngest(Duration::from_millis(600)));
    let node = test_node(backend, Duration::from_secs(60));
    let boss = spawn_a1(&node, &s).await;
    let first = delegate_to_a1(&node, &s, 1).await;
    tokio::time::sleep(Duration::from_millis(50)).await;
    let sent = Instant::now();
    let second = delegate_to_a1(&node, &s, 2).await;
    let mut ack_after = None;
    let mut results = Vec::new();
    while results.len() < 2 {
        let q = tokio::time::timeout(Duration::from_secs(10), boss.recv())
            .await
            .unwrap();
        match &q.envelope.body {
            Body::Ack(a) if a.of == second => ack_after = Some(sent.elapsed()),
            Body::Result(_) => results.push(q.envelope.correlation.unwrap()),
            _ => {}
        }
    }
    let ack_after = ack_after.expect("second request acknowledged");
    assert!(
        ack_after < Duration::from_millis(300),
        "acknowledged while the 600 ms ingest was running: {ack_after:?}"
    );
    results.sort();
    let mut want = vec![first, second];
    want.sort();
    assert_eq!(results, want);
    node.stop().await;
}

/// An ingest that exceeds the node's ingest timeout counts as failed and is retried.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_ingest_timeout_is_a_retried_failure() {
    let s = scenario::cooperative(3, 5);
    let backend = Faulty::new("a1", Fault::SlowIngest(Duration::from_millis(400)));
    let node = test_node(backend.clone(), Duration::from_millis(150));
    let _boss = spawn_a1(&node, &s).await;
    delegate_to_a1(&node, &s, 1).await;
    tokio::time::sleep(Duration::from_millis(1_200)).await;
    let failures = node.metrics.get(Counter::IngestFailures);
    assert!(
        failures >= 2,
        "every 400 ms ingest times out at 150 ms: {failures}"
    );
    // Retries back off (50, 100, 200, 400 ms): bounded, not a tight loop.
    assert!(failures <= 6, "{failures}");
    // Nothing was ever applied, so nothing is lost either: the events are still queued.
    assert_eq!(backend.offset("a1"), 0);
    node.stop().await;
}

#[tokio::test]
async fn non_finite_scores_are_rejected() {
    let backend = Faulty::new("a0", Fault::NanScores);
    let me = AgentId::new("a0");
    backend.init_state(&me, 0).await.unwrap();
    let snap = backend.snapshot(&me).await.unwrap();
    let spec = scenario::cooperative(3, 1).tasks[0].spec();
    let task = Task::new(
        spec.id,
        TaskOrigin::Root,
        spec.question,
        spec.answer_template,
        spec.facts,
        2,
    );
    let view = AgentView::worker(me, vec![], false, vec![]);
    let err = DecisionPolicy::default()
        .decide(&*backend, &snap, &task, &view)
        .await
        .unwrap_err();
    assert_eq!(
        err,
        ModelError::Backend("non-finite candidate scores".into())
    );
}
