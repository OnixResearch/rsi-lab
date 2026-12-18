//! Coordinator actors, coordinator trees and worker clones (deterministic-test backend,
//! local process).

mod common;

use std::collections::BTreeMap;
use std::str::FromStr;
use std::sync::Arc;
use std::time::Duration;

use common::{read_events, tmp};
use swarm_core::agent::{AgentSpec, read_agent_files, replay, spawn_agent};
use swarm_core::driver::{RunConfig, RunSummary, drive, run_local};
use swarm_core::events::{DecisionOutcome, RuntimeEvent, Stamped};
use swarm_core::intervene::{Intervention, Interventions};
use swarm_core::metrics::{Counter, MeasurementLabel, TransportLabel};
use swarm_core::node::{Node, NodeConfig};
use swarm_core::policy::DecisionPolicy;
use swarm_core::protocol::*;
use swarm_core::scenario::*;
use swarm_model::async_trait;
use swarm_model::*;

fn det() -> Arc<dyn InferenceBackend> {
    Arc::new(DeterministicTestBackend::default())
}

fn hier(workers: usize, depth: usize, fanout: usize, dependent: bool, seed: u64) -> Scenario {
    hierarchical(
        &HierParams {
            workers,
            depth,
            fanout,
            replicas: 2,
            dependent,
        },
        seed,
    )
    .unwrap()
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

/// Committed decisions of `agent` in trace order: (chosen kind, its args).
fn committed(evs: &[Stamped], agent: &str) -> Vec<(String, BTreeMap<String, String>)> {
    evs.iter()
        .filter_map(|e| match &e.event {
            RuntimeEvent::Decision {
                agent: a,
                candidates,
                chosen,
                outcome: DecisionOutcome::Committed,
                ..
            } if a.as_str() == agent => {
                let c = &candidates[*chosen];
                Some((c.kind.clone(), c.args.clone().into_iter().collect()))
            }
            _ => None,
        })
        .collect()
}

fn counter(r: &RunSummary, k: &str) -> u64 {
    r.metrics.counters.get(k).copied().unwrap_or(0)
}

/// One coordinator over its workers: it assigns every fact to a named worker that holds
/// the topic, never uses `request_information`, and aggregates the verified evidence
/// into a correct answer. Its decision records carry `actor = coordinator`.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn coordinator_assigns_facts_to_holders_and_aggregates() {
    let s = hier(4, 1, 1, false, 5);
    let trace = tmp("coord-assign.jsonl");
    let r = run_local(
        &s,
        det(),
        RunConfig {
            trace_jsonl: Some(trace.to_path_buf()),
            ..RunConfig::default()
        },
    )
    .await
    .unwrap();
    assert!(r.all_correct(), "{:#?}", r.tasks);
    let evs = read_events(&trace);
    let c0 = committed(&evs, "c0");
    let kinds: Vec<&str> = c0.iter().map(|(k, _)| k.as_str()).collect();
    assert!(!kinds.contains(&catalog::REQUEST_INFORMATION), "{kinds:?}");
    assert_eq!(kinds.last(), Some(&catalog::AGGREGATE), "{kinds:?}");
    // Every group fact (not the codename, which c0 holds) was assigned exactly once, to
    // a worker whose shard holds the fact's topic.
    let assigned: Vec<&BTreeMap<String, String>> = c0
        .iter()
        .filter(|(k, _)| k == catalog::ASSIGN_FACT)
        .map(|(_, a)| a)
        .collect();
    let facts = &s.tasks[0].facts;
    assert_eq!(assigned.len(), facts.len() - 1, "{kinds:?}");
    for a in &assigned {
        let shard = s
            .shards
            .iter()
            .find(|x| x.owner == a["worker"])
            .expect("worker shard");
        assert!(shard.topics.contains(&a["topic"]), "{a:?}");
        assert_eq!(a["via"], catalog::MSG_EVIDENCE_REQUEST);
    }
    let coordinator_records = evs
        .iter()
        .filter(|e| {
            matches!(
                &e.event,
                RuntimeEvent::Decision {
                    actor: Actor::Coordinator,
                    ..
                }
            )
        })
        .count();
    assert!(coordinator_records >= kinds.len());
    assert_eq!(counter(&r, "coordinator_decisions"), kinds.len() as u64);
    assert_eq!(counter(&r, "coordination_invalid"), 0);
    assert_eq!(counter(&r, "decided.assign_fact"), assigned.len() as u64);
}

/// Two coordinator layers with the codename dependency: the root delegates groups of
/// facts as subtasks, attaching the codename evidence it found; sub-coordinators pass it
/// on to their workers and report findings back; lead -> sign-off chains across teams
/// are only assigned once the root holds the lead.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn two_layer_tree_completes_with_payload_through_the_tree() {
    let s = hier(8, 2, 2, true, 3);
    let trace = tmp("two-layer.jsonl");
    let r = run_local(
        &s,
        det(),
        RunConfig {
            trace_jsonl: Some(trace.to_path_buf()),
            ..RunConfig::default()
        },
    )
    .await
    .unwrap();
    assert!(r.all_correct(), "{:#?}", r.tasks);
    assert_eq!(counter(&r, "requests_unresolved"), 0);
    assert!(counter(&r, "decided.assign_subtask") >= 2);
    assert!(counter(&r, "payload_items_sent") >= 2);
    let evs = read_events(&trace);
    // The root never talks to workers directly; sub-coordinators never take work from
    // anyone but the root.
    for e in &evs {
        if let RuntimeEvent::MessageSent { from, to, kind, .. } = &e.event
            && matches!(kind, BodyKind::Delegate | BodyKind::EvidenceRequest)
        {
            let supervisor = s
                .agents
                .iter()
                .find(|a| a.id == to.as_str())
                .and_then(|a| a.supervisor.clone());
            assert_eq!(supervisor.as_deref(), Some(from.as_str()), "{from} -> {to}");
        }
    }
    for c in ["c1", "c2"] {
        let kinds: Vec<String> = committed(&evs, c).into_iter().map(|(k, _)| k).collect();
        assert!(
            kinds.iter().any(|k| k == catalog::ASSIGN_FACT),
            "{c}: {kinds:?}"
        );
    }
    // Every decision record follows the ingest records of all events in its snapshot
    // (dataset extraction rebuilds each decision's input stream from them).
    let mut ingested: BTreeMap<String, u64> = BTreeMap::new();
    for e in &evs {
        match &e.event {
            RuntimeEvent::Ingest { agent, .. } => {
                *ingested.entry(agent.to_string()).or_default() += 1;
            }
            RuntimeEvent::Decision {
                agent, snapshot, ..
            } => {
                let have = ingested.get(agent.as_str()).copied().unwrap_or(0);
                assert!(
                    have >= snapshot.offset,
                    "{agent}: decision on offset {} after {have} ingest records",
                    snapshot.offset
                );
            }
            _ => {}
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn one_coordinator_with_sixteen_worker_clones_completes() {
    let s = hier(16, 1, 1, true, 8);
    assert_eq!(s.agents.len(), 17);
    let r = run_local(&s, det(), RunConfig::default()).await.unwrap();
    assert!(r.all_correct(), "{:#?}", r.tasks);
    assert_eq!(counter(&r, "coordination_invalid"), 0);
    assert_eq!(counter(&r, "liveness_redecisions"), 0);
}

/// c0 coordinates w1 (holds orbit) and w2 (responsible for orbit, same document).
fn failover() -> Scenario {
    let doc = |id: &str| ScenarioDocument {
        id: id.into(),
        media_type: "text/plain".into(),
        text: "The orbit altitude of Kestrel is 412 km.".into(),
    };
    let worker = |id: &str, resp: &[&str]| ScenarioAgent {
        id: id.into(),
        role: "orbit worker".into(),
        actor: Actor::Worker,
        supervisor: Some("c0".into()),
        responsibilities: resp.iter().map(|s| s.to_string()).collect(),
        shard: Some(format!("s-{id}")),
    };
    let s = Scenario {
        format: SCENARIO_FORMAT.into(),
        version: SCENARIO_VERSION,
        name: "failover".into(),
        seed: 0,
        agents: vec![
            ScenarioAgent {
                id: "c0".into(),
                role: "coordinator".into(),
                actor: Actor::Coordinator,
                supervisor: None,
                responsibilities: vec![],
                shard: None,
            },
            worker("w1", &[]),
            worker("w2", &["orbit"]),
        ],
        shards: vec![
            ScenarioShard {
                id: "s-w1".into(),
                owner: "w1".into(),
                topics: vec!["orbit".into()],
                latency_ms: 10,
                documents: vec![doc("orbit")],
            },
            ScenarioShard {
                id: "s-w2".into(),
                owner: "w2".into(),
                topics: vec!["archive".into()],
                latency_ms: 10,
                documents: vec![doc("orbit-copy")],
            },
        ],
        tasks: vec![ScenarioTask {
            id: "t1".into(),
            assignee: "c0".into(),
            question: "What is the orbit altitude of Kestrel?".into(),
            facts: vec![ScenarioFact {
                key: "orbit_altitude".into(),
                topic: "orbit".into(),
                query: "orbit altitude Kestrel".into(),
                max_sources: 1,
                needs: vec![],
                value: None,
            }],
            answer_template: "{orbit_altitude}".into(),
            expected: BTreeMap::from([("orbit_altitude".into(), "412 km".into())]),
            communication_useful: true,
            assign_at_start: true,
        }],
        events: vec![],
        timeout_ms: 20_000,
    };
    s.validate().unwrap();
    s
}

/// The holder the coordinator prefers is partitioned: its request cannot be handed over,
/// stalls an ack round trip after sending, and the fact goes to the other team member (a
/// scored `assign_fact` while the stalled request stays pending) instead of waiting for
/// the request timeout; once the fact is answered, the stalled request is withdrawn from
/// the transport rather than delivered after the partition.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn fact_goes_to_another_worker_when_its_request_stalls_under_peer_down() {
    let s = failover();
    let trace = tmp("failover.jsonl");
    let r = run_local(
        &s,
        det(),
        RunConfig {
            trace_jsonl: Some(trace.to_path_buf()),
            request_timeout: Some(Duration::from_millis(600)),
            interventions: Interventions {
                list: vec![Intervention::from_str("peer-down:w1:0..2500").unwrap()],
                seed: 1,
            },
            ..RunConfig::default()
        },
    )
    .await
    .unwrap();
    assert!(r.all_correct(), "{:#?}", r.tasks);
    assert_eq!(counter(&r, "request_timeouts"), 0);
    assert_eq!(counter(&r, "requests_stalled"), 1);
    assert_eq!(counter(&r, "requests_withdrawn"), 1);
    assert!(
        r.checklist.redundant_work_cancelled,
        "a withdrawn redundant request counts as cancelled: {:?}",
        r.checklist
    );
    assert!(
        r.elapsed_ms < 2500,
        "waited for the partition: {} ms",
        r.elapsed_ms
    );
    let c0 = committed(&read_events(&trace), "c0");
    let assigned: Vec<(&str, &str)> = c0
        .iter()
        .filter(|(k, _)| k == catalog::ASSIGN_FACT)
        .map(|(_, args)| (args["worker"].as_str(), args["via"].as_str()))
        .collect();
    assert_eq!(
        assigned,
        [
            ("w1", catalog::MSG_EVIDENCE_REQUEST),
            ("w2", catalog::MSG_DELEGATE)
        ]
    );
    assert!(
        !c0.iter()
            .any(|(k, _)| k == catalog::REASSIGN_FACT || k == catalog::ASK_STATUS),
        "{c0:?}"
    );
}

/// Delays scoring for one agent (so the live state can change under a decision).
struct SlowFor {
    inner: DeterministicTestBackend,
    agent: AgentId,
    delay: Duration,
}

#[async_trait]
impl InferenceBackend for SlowFor {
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
        if s.agent == self.agent {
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

/// Adversarial scorer: delegated coordinators and evidence-request workers
/// prefer deferring, then premature completion, over doing their work.
struct IdleBiasedSwarm(DeterministicTestBackend);

#[async_trait]
impl InferenceBackend for IdleBiasedSwarm {
    fn info(&self) -> &BackendInfo {
        self.0.info()
    }
    async fn init_state(&self, a: &AgentId, e: u64) -> ModelResult<StateVersion> {
        self.0.init_state(a, e).await
    }
    async fn ingest(&self, b: &[IngestBatch]) -> ModelResult<Vec<ModelResult<StateVersion>>> {
        self.0.ingest(b).await
    }
    async fn snapshot(&self, a: &AgentId) -> ModelResult<Snapshot> {
        self.0.snapshot(a).await
    }
    async fn release(&self, s: SnapshotId) -> ModelResult<()> {
        self.0.release(s).await
    }
    async fn read(&self, s: &Snapshot, q: &Question) -> ModelResult<StateRead> {
        self.0.read(s, q).await
    }
    async fn score(&self, s: &Snapshot, r: &ScoreRequest) -> ModelResult<CandidateScores> {
        let mut scores = self.0.score(s, r).await?;
        let origin = r
            .packet
            .facts
            .iter()
            .find(|f| f.key == catalog::PACKET_TASK_ORIGIN)
            .map(|f| f.value.as_str());
        let delegate = r.view.as_ref().is_some_and(|v| v.actor == "coordinator")
            && origin == Some("delegated");
        let lookup =
            r.view.as_ref().is_some_and(|v| v.actor == "worker") && origin == Some("lookup");
        if delegate || lookup {
            for score in &mut scores.scores {
                if r.candidates[score.index].kind == catalog::DEFER {
                    score.score = 100.0;
                } else if r.candidates[score.index].kind == catalog::COMPLETE {
                    score.score = 90.0;
                }
            }
            let probabilities = softmax(&scores.scores.iter().map(|s| s.score).collect::<Vec<_>>());
            for (score, probability) in scores.scores.iter_mut().zip(probabilities) {
                score.softmax_over_candidates = probability;
            }
        }
        Ok(scores)
    }
    async fn checkpoint(&self, a: &AgentId) -> ModelResult<StateCheckpoint> {
        self.0.checkpoint(a).await
    }
    async fn restore(&self, c: &StateCheckpoint) -> ModelResult<StateVersion> {
        self.0.restore(c).await
    }
    async fn drop_state(&self, a: &AgentId) -> ModelResult<()> {
        self.0.drop_state(a).await
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn coordinators_and_lookups_do_not_defer_or_finish_before_working() {
    let s = hier(8, 2, 2, true, 3);
    let trace = tmp("defer-biased-delegates.jsonl");
    let r = run_local(
        &s,
        Arc::new(IdleBiasedSwarm(DeterministicTestBackend::default())),
        RunConfig {
            timeout: Some(Duration::from_secs(8)),
            trace_jsonl: Some(trace.to_path_buf()),
            ..RunConfig::default()
        },
    )
    .await
    .unwrap();
    let evs = read_events(&trace);
    assert!(r.all_correct(), "{:#?}", r.tasks);
    for c in ["c1", "c2"] {
        let kinds: Vec<String> = committed(&evs, c).into_iter().map(|(k, _)| k).collect();
        assert!(kinds.iter().any(|k| k == catalog::DEFER), "{c}: {kinds:?}");
        assert!(
            kinds.iter().any(|k| k == catalog::ASSIGN_FACT),
            "{c}: {kinds:?}"
        );
    }
}

/// The coordinator chose to assign the fact to w1 while w1 was available; by commit time
/// w1 is advertised unavailable. The runtime rejects the choice (nothing is sent to w1),
/// counts it and traces the reason.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn assignment_to_a_worker_that_went_down_is_rejected_at_commit() {
    let mut s = failover();
    s.agents.retain(|a| a.id != "w2");
    s.shards.retain(|x| x.owner != "w2");
    let node = Node::spawn(
        NodeConfig::local(
            "n",
            MeasurementLabel {
                transport: TransportLabel::LocalProcess,
                backend: BackendKind::DeterministicTest,
            },
        ),
        Arc::new(SlowFor {
            inner: DeterministicTestBackend::default(),
            agent: AgentId::new("c0"),
            delay: Duration::from_millis(400),
        }),
    )
    .unwrap();
    node.install_shards(&s, &s.agents.iter().map(|a| a.id.clone()).collect())
        .unwrap();
    let mut events = node.events.subscribe();
    let policy = Arc::new(DecisionPolicy::default());
    for a in &s.agents {
        spawn_agent(&node, spec_of(&s, &a.id), policy.clone())
            .await
            .unwrap();
    }
    let reply = node
        .client()
        .rpc(ControlRequest::Assign {
            agent: AgentId::new("c0"),
            task: s.tasks[0].spec(),
        })
        .await
        .unwrap();
    assert_eq!(reply, ControlReply::Ok);
    tokio::time::sleep(Duration::from_millis(150)).await;
    node.directory
        .set_agent_available(&AgentId::new("w1"), false);
    tokio::time::sleep(Duration::from_millis(600)).await;
    assert_eq!(node.metrics.get(Counter::CoordinationInvalid), 1);
    assert!(node.metrics.get(Counter::InvalidActions) >= 1);
    let report = node.metrics.report();
    assert!(
        !report
            .per_kind
            .contains_key(BodyKind::EvidenceRequest.name())
    );
    let mut rejected = Vec::new();
    while let Ok(ev) = events.try_recv() {
        if let RuntimeEvent::Decision {
            rejected: Some(reason),
            candidates,
            chosen,
            ..
        } = &ev.event
        {
            rejected.push((candidates[*chosen].kind.clone(), reason.clone()));
        }
    }
    assert_eq!(rejected.len(), 1, "{rejected:?}");
    assert_eq!(rejected[0].0, catalog::ASSIGN_FACT);
    assert!(rejected[0].1.contains("w1 is unavailable"), "{rejected:?}");
    node.stop().await;
}

/// Replaying each coordinator's event log from offset 0 reproduces its final state
/// (tasks, sources with their timing and status, multi-fact outstanding subtasks,
/// sequence numbers — hence message ids).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn replay_reproduces_coordinator_state_and_message_ids() {
    let s = hier(8, 2, 2, true, 11);
    let data = tmp("hier-replay");
    let label = MeasurementLabel {
        transport: TransportLabel::LocalProcess,
        backend: BackendKind::DeterministicTest,
    };
    let mut cfg = NodeConfig::local("durable", label.clone());
    cfg.data_dir = Some(data.to_path_buf());
    cfg.checkpoint_every = 1_000_000;
    let node = Node::spawn(cfg, det()).unwrap();
    node.install_shards(&s, &s.agents.iter().map(|a| a.id.clone()).collect())
        .unwrap();
    let policy = Arc::new(DecisionPolicy::default());
    for a in &s.agents {
        spawn_agent(&node, spec_of(&s, &a.id), policy.clone())
            .await
            .unwrap();
    }
    let summary = drive(vec![("durable".into(), node.client())], &s, None, None)
        .await
        .unwrap();
    assert!(summary.all_correct(), "{:#?}", summary.tasks);
    node.stop().await;
    for id in ["c0", "c1", "c2"] {
        let (records, ckpt) =
            read_agent_files(&node.agent_dir(&AgentId::new(id)).unwrap()).unwrap();
        let ckpt = ckpt.expect("final checkpoint");
        let fresh = Node::spawn(NodeConfig::local("replay", label.clone()), det()).unwrap();
        let (state, info) = replay(&fresh, spec_of(&s, id), policy.clone(), None, &records)
            .await
            .unwrap();
        assert_eq!(info.replayed_events as usize, records.len());
        assert_eq!(state, ckpt.state, "{id}");
        if id == "c0" {
            assert!(
                state.outstanding.values().any(|(_, facts)| facts.len() > 1),
                "the root sent at least one multi-fact subtask"
            );
        }
        fresh.stop().await;
    }
}

/// Records every score request's view and reports fused components, as the djev adapter does.
struct Fused {
    inner: DeterministicTestBackend,
    views: parking_lot::Mutex<Vec<ScoreView>>,
}

#[async_trait]
impl InferenceBackend for Fused {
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
        self.views
            .lock()
            .push(r.view.clone().expect("the runtime sends a view"));
        let mut out = self.inner.score(s, r).await?;
        let hybrid: Vec<Option<f32>> = out.scores.iter().map(|x| Some(x.score)).collect();
        let djev: Vec<Option<f32>> = r
            .candidates
            .iter()
            .map(|c| (c.kind == catalog::ASSIGN_FACT).then_some(0.5))
            .collect();
        out.component_scores = Some(BTreeMap::from([
            ("hybrid".to_string(), hybrid),
            ("djev".to_string(), djev),
        ]));
        out.fusion = Some(Fusion {
            applied: true,
            status: "ok".into(),
            kinds: vec![catalog::ASSIGN_FACT.into()],
            ms: Some(3.0),
            reason: None,
        });
        out.djev_ms = Some(2.5);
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

/// Every score request carries the deciding agent's view: its own scenario descriptor and
/// every other agent's (sorted by id, never itself), its task and actor kind; the
/// backend's component scores and fusion report reach the decision record unchanged.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn score_requests_carry_the_view_and_traces_keep_component_scores() {
    let s = hier(4, 2, 2, false, 6);
    let backend = Arc::new(Fused {
        inner: DeterministicTestBackend::default(),
        views: parking_lot::Mutex::new(Vec::new()),
    });
    let trace = tmp("fused.jsonl");
    let r = run_local(
        &s,
        backend.clone(),
        RunConfig {
            trace_jsonl: Some(trace.to_path_buf()),
            ..RunConfig::default()
        },
    )
    .await
    .unwrap();
    assert!(r.all_correct(), "{:#?}", r.tasks);
    let shard_topics = |a: &ScenarioAgent| -> Vec<String> {
        a.shard
            .as_ref()
            .and_then(|id| s.shards.iter().find(|x| &x.id == id))
            .map(|x| x.topics.clone())
            .unwrap_or_default()
    };
    let views = backend.views.lock().clone();
    assert!(!views.is_empty());
    for v in &views {
        let me = s.agents.iter().find(|a| a.id == v.agent.as_str()).unwrap();
        assert_eq!(v.actor, me.actor.name());
        assert_eq!(v.self_.role, me.role);
        assert_eq!(v.self_.holdings, shard_topics(me));
        let ids: Vec<&str> = v.peers.iter().map(|p| p.agent.as_str()).collect();
        let mut want: Vec<&str> = s
            .agents
            .iter()
            .map(|a| a.id.as_str())
            .filter(|id| *id != v.agent.as_str())
            .collect();
        want.sort();
        assert_eq!(ids, want);
        for p in &v.peers {
            let a = s.agents.iter().find(|a| a.id == p.agent.as_str()).unwrap();
            assert_eq!(
                (&p.role, &p.responsibilities),
                (&a.role, &a.responsibilities)
            );
            assert_eq!(p.holdings, shard_topics(a));
        }
    }
    let mut traced = 0;
    for e in read_events(&trace) {
        if let RuntimeEvent::Decision {
            candidates,
            scores,
            component_scores,
            fusion,
            djev_ms,
            ..
        } = e.event
        {
            let c = component_scores.expect("component scores traced");
            let hybrid: Vec<Option<f32>> = scores.iter().map(|x| Some(x.score)).collect();
            assert_eq!(c["hybrid"], hybrid);
            assert_eq!(c["djev"].len(), candidates.len());
            assert_eq!(fusion.expect("fusion traced").status, "ok");
            assert_eq!(djev_ms, Some(2.5));
            traced += 1;
        }
    }
    assert_eq!(traced, views.len(), "one decision record per score request");
}
