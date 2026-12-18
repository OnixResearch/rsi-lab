//! Runtime-driven topology growth: spawn, clone, retire, prefix binding, recovery
//! (deterministic-test backend).

mod common;

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use common::{read_events, tmp};
use swarm_core::agent::{AgentSpec, CheckpointFile, read_agent_files, replay, spawn_agent};
use swarm_core::deploy::{Cluster, ClusterConfig, ClusterNode};
use swarm_core::driver::{RunConfig, drive, run_local};
use swarm_core::events::{RuntimeEvent, Stamped};
use swarm_core::metrics::{MeasurementLabel, TransportLabel};
use swarm_core::node::{Node, NodeConfig, Origin};
use swarm_core::policy::DecisionPolicy;
use swarm_core::policy::growth::GrowthConfig;
use swarm_core::protocol::*;
use swarm_core::scenario::{self, Scenario, ScenarioAgent};
use swarm_model::*;

fn growth(overload: u32) -> GrowthConfig {
    GrowthConfig {
        enabled: true,
        overload_open_tasks: overload,
        ..GrowthConfig::default()
    }
}

fn label() -> MeasurementLabel {
    MeasurementLabel {
        transport: TransportLabel::LocalProcess,
        backend: BackendKind::DeterministicTest,
    }
}

fn spec_of(a: &ScenarioAgent) -> AgentSpec {
    AgentSpec {
        id: AgentId::new(&a.id),
        role: a.role.clone(),
        actor: a.actor,
        supervisor: a.supervisor.as_deref().map(AgentId::new),
        responsibilities: a.responsibilities.clone(),
        shard: a.shard.clone(),
        birth: None,
    }
}

/// (parent, child, kind, responsibilities, fork offset) of an `agent_spawned` record.
type Spawned = (String, String, String, Vec<String>, Option<u64>);

/// Every `agent_spawned` record, in order.
fn spawned(evs: &[Stamped]) -> Vec<Spawned> {
    evs.iter()
        .filter_map(|e| match &e.event {
            RuntimeEvent::AgentSpawned {
                agent,
                child,
                kind,
                responsibilities,
                fork_offset,
                ..
            } => Some((
                agent.to_string(),
                child.to_string(),
                kind.clone(),
                responsibilities.clone(),
                *fork_offset,
            )),
            _ => None,
        })
        .collect()
}

/// The coordinator's team is too small: two direct reports, the other topics are held by
/// workers outside any team. With a static topology it cannot reach those facts; with
/// growth it spawns a child (id `c0/0`, deterministic across runs) whose own team is every
/// worker, delegates the unreachable facts to it and answers correctly.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_spawned_child_reaches_facts_the_static_team_cannot() {
    let s = scenario::small_team(2, 4, 3).unwrap();
    let run = |g: GrowthConfig, trace: Option<std::path::PathBuf>| {
        let s = s.clone();
        async move {
            run_local(
                &s,
                Arc::new(DeterministicTestBackend::default()),
                RunConfig {
                    growth: g,
                    trace_jsonl: trace,
                    ..RunConfig::default()
                },
            )
            .await
            .unwrap()
        }
    };
    let fixed = run(GrowthConfig::default(), None).await;
    assert!(
        !fixed.all_correct(),
        "the static team cannot reach the pool"
    );
    assert_eq!(fixed.metrics.counters["agents_spawned"], 0);
    let mut lists = Vec::new();
    for k in 0..2 {
        let trace = tmp(&format!("grow-{k}.jsonl"));
        let r = run(growth(8), Some(trace.to_path_buf())).await;
        assert!(r.all_correct(), "{:#?}", r.tasks);
        let evs = read_events(&trace);
        let sp = spawned(&evs);
        assert!(!sp.is_empty());
        for (parent, child, kind, resp, _) in &sp {
            assert_eq!(parent, "c0");
            assert_eq!(kind, "spawn");
            assert!(child.starts_with("c0/"), "{child}");
            assert!(!resp.is_empty());
        }
        // The child took work from its parent and reached the pool.
        let child = sp[0].1.clone();
        assert!(evs.iter().any(|e| matches!(&e.event,
            RuntimeEvent::MessageSent { from, to, .. }
                if from.as_str() == child && to.as_str().starts_with('w'))));
        lists.push(sp);
    }
    assert_eq!(
        lists[0], lists[1],
        "same children, ids and specialisation each run"
    );
}

/// A backend that can hand its state over (`fork_state`) is used for a clone: the child starts
/// from the parent's state without a checkpoint round trip, the run stays correct, and the
/// fallback stays available for backends that cannot share (the control).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_clone_shares_its_parents_state_when_the_backend_can() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Debug, Default)]
    struct Forks {
        shared: AtomicUsize,
    }

    /// Delegates everything to the deterministic backend; `fork_state` shares the parent's
    /// state when `can_share` is set, and refuses (`Unsupported`) otherwise.
    struct Sharing {
        inner: Arc<DeterministicTestBackend>,
        can_share: bool,
        forks: Arc<Forks>,
    }

    impl std::fmt::Debug for Sharing {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("Sharing")
        }
    }

    #[async_trait::async_trait]
    impl InferenceBackend for Sharing {
        fn info(&self) -> &swarm_model::BackendInfo {
            self.inner.info()
        }
        async fn init_state(
            &self,
            agent: &AgentId,
            epoch: u64,
        ) -> swarm_model::ModelResult<swarm_model::StateVersion> {
            self.inner.init_state(agent, epoch).await
        }
        async fn ingest(
            &self,
            batches: &[IngestBatch],
        ) -> swarm_model::ModelResult<Vec<swarm_model::ModelResult<swarm_model::StateVersion>>>
        {
            self.inner.ingest(batches).await
        }
        async fn snapshot(
            &self,
            agent: &AgentId,
        ) -> swarm_model::ModelResult<swarm_model::Snapshot> {
            self.inner.snapshot(agent).await
        }
        async fn release(&self, id: swarm_model::SnapshotId) -> swarm_model::ModelResult<()> {
            self.inner.release(id).await
        }
        async fn read(
            &self,
            snapshot: &swarm_model::Snapshot,
            question: &swarm_model::Question,
        ) -> swarm_model::ModelResult<swarm_model::StateRead> {
            self.inner.read(snapshot, question).await
        }
        async fn score(
            &self,
            snapshot: &swarm_model::Snapshot,
            request: &swarm_model::ScoreRequest,
        ) -> swarm_model::ModelResult<swarm_model::CandidateScores> {
            self.inner.score(snapshot, request).await
        }
        async fn checkpoint(
            &self,
            agent: &AgentId,
        ) -> swarm_model::ModelResult<swarm_model::StateCheckpoint> {
            self.inner.checkpoint(agent).await
        }
        async fn fork_state(
            &self,
            source: &AgentId,
            child: &AgentId,
        ) -> swarm_model::ModelResult<()> {
            if !self.can_share {
                return Err(swarm_model::ModelError::Unsupported("fork_state"));
            }
            self.forks.shared.fetch_add(1, Ordering::SeqCst);
            // Share exactly what the backend's own checkpoint would carry: same state, same
            // stream prefix, under the child's id.
            let mut cp = self.inner.checkpoint(source).await?;
            cp.agent = child.clone();
            self.inner.restore(&cp).await.map(|_| ())
        }
        async fn restore(
            &self,
            c: &swarm_model::StateCheckpoint,
        ) -> swarm_model::ModelResult<swarm_model::StateVersion> {
            self.inner.restore(c).await
        }
        async fn drop_state(&self, agent: &AgentId) -> swarm_model::ModelResult<()> {
            self.inner.drop_state(agent).await
        }
    }

    let s = scenario::small_team(2, 4, 5).unwrap();
    let trace = tmp("clone-shared.jsonl");
    let forks = Arc::new(Forks::default());
    let backend = Arc::new(Sharing {
        inner: Arc::new(DeterministicTestBackend::default()),
        can_share: true,
        forks: forks.clone(),
    });
    let r = run_local(
        &s,
        backend,
        RunConfig {
            growth: growth(1),
            trace_jsonl: Some(trace.to_path_buf()),
            ..RunConfig::default()
        },
    )
    .await
    .unwrap();
    assert!(
        r.metrics.counters["agents_cloned"] >= 1,
        "{:?}",
        r.metrics.counters
    );
    assert!(
        forks.shared.load(Ordering::SeqCst) >= 1,
        "the backend's sharing path was never used"
    );
    assert_eq!(
        r.metrics.counters["forks_shared"],
        forks.shared.load(Ordering::SeqCst) as u64
    );
    assert!(r.all_correct(), "{:#?}", r.tasks);

    // Control: the same backend refusing to share falls back to checkpoint + restore and the
    // run is just as correct — sharing is an optimization, never a requirement.
    let control = Arc::new(Sharing {
        inner: Arc::new(DeterministicTestBackend::default()),
        can_share: false,
        forks: Arc::new(Forks::default()),
    });
    let r2 = run_local(
        &s,
        control,
        RunConfig {
            growth: growth(1),
            ..RunConfig::default()
        },
    )
    .await
    .unwrap();
    assert_eq!(r2.metrics.counters["forks_shared"], 0);
    assert!(r2.all_correct(), "{:#?}", r2.tasks);
}

/// A clone's recurrent state is its parent's at the fork plus its own events: rebuilding
/// it from the parent's traced stream below the fork offset and the clone's own records
/// gives exactly the clone's live state; its trace starts with that prefix.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_clone_starts_from_its_parents_state_at_the_fork() {
    let s = scenario::small_team(2, 4, 5).unwrap();
    let backend = Arc::new(DeterministicTestBackend::default());
    let trace = tmp("clone.jsonl");
    let r = run_local(
        &s,
        backend.clone(),
        RunConfig {
            growth: growth(1),
            trace_jsonl: Some(trace.to_path_buf()),
            ..RunConfig::default()
        },
    )
    .await
    .unwrap();
    assert!(
        r.metrics.counters["agents_cloned"] >= 1,
        "{:?}",
        r.metrics.counters
    );
    let evs = read_events(&trace);
    let stream = |agent: &str| -> BTreeMap<u64, (String, String)> {
        let mut m = BTreeMap::new();
        for e in &evs {
            if let RuntimeEvent::Ingest {
                agent: a,
                offset,
                kind,
                text,
                ..
            } = &e.event
                && a.as_str() == agent
            {
                m.entry(*offset).or_insert((kind.clone(), text.clone()));
            }
        }
        m
    };
    let mut compared = 0;
    for (parent, child, kind, _, fork) in spawned(&evs) {
        if kind != "clone" {
            continue;
        }
        let f = fork.expect("clones have a fork offset");
        let (p, c) = (stream(&parent), stream(&child));
        let prefix: Vec<_> = p.range(..f).collect();
        assert_eq!(prefix.len() as u64, f, "{parent} traced up to the fork");
        assert_eq!(
            prefix,
            c.range(..f).collect::<Vec<_>>(),
            "{child}'s trace starts with {parent}'s stream up to {f}"
        );
        let Some(live) = backend.live_state(&AgentId::new(&child)) else {
            continue; // retired: state dropped
        };
        let fresh = DeterministicTestBackend::default();
        let x = AgentId::new("x");
        fresh.init_state(&x, 0).await.unwrap();
        let events: Vec<IngestEvent> = c
            .iter()
            .map(|(o, (k, t))| IngestEvent {
                offset: *o,
                kind: k.clone(),
                text: t.clone(),
                latent: None,
            })
            .collect();
        assert_eq!(
            events.len() as u64,
            live.version.offset,
            "{child}: contiguous stream"
        );
        fresh
            .ingest(&[IngestBatch {
                agent: x.clone(),
                events,
            }])
            .await
            .unwrap();
        assert_eq!(fresh.live_state(&x).unwrap(), live, "{child}");
        compared += 1;
    }
    assert!(compared >= 1, "at least one live clone compared");
    // The runtime's own fork check (backend state digests right after the restore).
    let checks: Vec<Option<bool>> = evs
        .iter()
        .filter_map(|e| match &e.event {
            RuntimeEvent::AgentForked { equal, .. } => Some(*equal),
            _ => None,
        })
        .collect();
    assert!(
        !checks.is_empty() && checks.iter().all(|e| *e == Some(true)),
        "{checks:?}"
    );
}

/// Crash + restart with growth: replaying each agent's log — a clone's from its lineage's
/// logs below the fork — reproduces the final checkpoint (state, sequence numbers, hence
/// message ids), and a restarted node re-creates the live children and keeps retired
/// ones rejected.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn restart_recovers_the_dynamic_topology_and_its_state() {
    let s = scenario::small_team(2, 4, 7).unwrap();
    let data = tmp("grow-durable");
    let start = |data: &std::path::Path| {
        let mut cfg = NodeConfig::local("durable", label());
        cfg.data_dir = Some(data.to_path_buf());
        cfg.checkpoint_every = 1_000_000;
        cfg.growth = growth(1);
        let node = Node::spawn(cfg, Arc::new(DeterministicTestBackend::default())).unwrap();
        node.install_shards(&s, &s.agents.iter().map(|a| a.id.clone()).collect())
            .unwrap();
        node
    };
    let node = start(&data);
    let policy = Arc::new(DecisionPolicy::default());
    for a in &s.agents {
        spawn_agent(&node, spec_of(a), policy.clone())
            .await
            .unwrap();
    }
    let r = drive(vec![("durable".into(), node.client())], &s, None, None)
        .await
        .unwrap();
    assert!(r.all_correct(), "{:#?}", r.tasks);
    // Let late decisions settle, then stop (final checkpoints of every agent).
    tokio::time::sleep(Duration::from_millis(300)).await;
    node.stop().await;

    // Every agent, configured or dynamic, with the spec its parent logged.
    let mut specs: Vec<AgentSpec> = s.agents.iter().map(spec_of).collect();
    let mut i = 0;
    let mut children = Vec::new();
    while i < specs.len() {
        let (_, ckpt) = read_agent_files(&node.agent_dir(&specs[i].id).unwrap()).unwrap();
        if let Some(c) = ckpt {
            for ch in &c.state.children {
                specs.push(ch.spec.clone());
                children.push(ch.clone());
            }
        }
        i += 1;
    }
    assert!(
        children
            .iter()
            .any(|c| c.spec.birth.as_ref().unwrap().fork.is_some())
    );
    assert!(
        children
            .iter()
            .any(|c| c.spec.birth.as_ref().unwrap().fork.is_none())
    );
    for spec in &specs {
        let (records, ckpt): (_, Option<CheckpointFile>) =
            read_agent_files(&node.agent_dir(&spec.id).unwrap()).unwrap();
        let Some(ckpt) = ckpt else { continue };
        let mut cfg = NodeConfig::local("replay", label());
        cfg.data_dir = Some(data.to_path_buf());
        let fresh = Node::spawn(cfg, Arc::new(DeterministicTestBackend::default())).unwrap();
        let (state, _) = replay(&fresh, spec.clone(), policy.clone(), None, &records)
            .await
            .unwrap();
        assert_eq!(state, ckpt.state, "{}", spec.id);
        fresh.stop().await;
    }

    let node = start(&data);
    for a in &s.agents {
        spawn_agent(&node, spec_of(a), policy.clone())
            .await
            .unwrap();
    }
    let deadline = Instant::now() + Duration::from_secs(10);
    let live: Vec<AgentId> = children
        .iter()
        .filter(|c| !c.retired)
        .map(|c| c.spec.id.clone())
        .collect();
    while !live.iter().all(|c| node.local_agents().contains(c)) {
        assert!(
            Instant::now() < deadline,
            "children not recovered: {live:?}"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    for c in children.iter().filter(|c| c.retired) {
        assert!(node.is_retired(&c.spec.id));
    }
    node.stop().await;
}

fn envelope(from: &str, node: NodeId, to: &str) -> Envelope {
    let sender = AgentId::new(from);
    Envelope {
        protocol_version: PROTOCOL_VERSION,
        id: MessageId::derive(&sender, 0, 1),
        correlation: Some(MessageId::derive(&AgentId::new(to), 0, 1)),
        task: TaskId::new("t"),
        sender: AgentAddr {
            agent: sender,
            node,
        },
        recipient: AgentId::new(to),
        origin_state: StateStamp::default(),
        order: Ordering { seq: 1, lamport: 1 },
        sent_at_ms: 0,
        expires_at_ms: None,
        deadline_ms: None,
        body: Body::Cancel(Cancel { reason: "r".into() }),
        latent: None,
    }
}

/// A dynamic id is bound to the node its root agent is configured on: a peer may
/// advertise and send as children of its own agents, never as children of ours.
#[tokio::test]
async fn dynamic_ids_are_bound_to_their_roots_node() {
    let n2 = NodeId::local_named("n2");
    let mut cfg = NodeConfig::local("n1", label());
    cfg.admission.peers.insert(n2);
    let node = Node::spawn(cfg, Arc::new(DeterministicTestBackend::default())).unwrap();
    node.directory.bind(AgentId::new("c0"), node.id);
    node.directory.bind(AgentId::new("w9"), n2);
    assert_eq!(
        node.directory.node_of(&AgentId::new("c0/1/2")),
        Some(node.id)
    );
    assert_eq!(node.directory.node_of(&AgentId::new("w9/0")), Some(n2));
    let desc = |id: &str| AgentDescriptor {
        agent: AgentId::new(id),
        node: n2,
        role: String::new(),
        actor: Actor::Worker,
        supervisor: None,
        responsibilities: vec![],
        holdings: vec![],
        available: true,
        load: 0,
    };
    assert_eq!(node.directory.update_from_peer(n2, &[desc("c0/1")]), 0);
    assert_eq!(node.directory.update_from_peer(n2, &[desc("w9/1")]), 1);
    let status = |from: &str| node.deliver(Arc::new(envelope(from, n2, "c0")), Origin::Remote(n2));
    assert_eq!(
        status("c0/1"),
        DeliveryStatus::Rejected(RejectReason::UnboundSender)
    );
    // Its own child passes the sender check (the recipient is not hosted here yet).
    assert_ne!(
        status("w9/1"),
        DeliveryStatus::Rejected(RejectReason::UnboundSender)
    );
    node.stop().await;
}

/// A request that reaches a retired agent (the sender's descriptor was stale) is
/// rejected with a typed reason; the coordinator treats the source as failed and
/// reassigns the fact to another holder.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_retired_recipient_is_rejected_and_the_fact_reassigned() {
    let base = (0..)
        .map(|seed| scenario::small_team(2, 1, seed).unwrap())
        .find(|s| !s.name.ends_with("-dependent"))
        .unwrap();
    // c0 with two direct reports holding the same topic (w1 is a copy of w0).
    let mut s = base.clone();
    s.agents
        .retain(|a| a.id == "c0" || a.id == "w0" || a.id == "w1");
    let w0_docs = s.shards.iter().find(|x| x.owner == "w0").unwrap().clone();
    s.shards.retain(|x| x.owner == "c0" || x.owner == "w0");
    let mut copy = w0_docs.clone();
    copy.id = "s-w1".into();
    copy.owner = "w1".into();
    s.shards.push(copy);
    let topic = w0_docs.topics[0].clone();
    s.tasks[0]
        .facts
        .retain(|f| (f.topic == topic || f.key == "mission_codename") && f.needs.is_empty());
    s.tasks[0].answer_template = s.tasks[0]
        .facts
        .iter()
        .map(|f| format!("{{{}}}", f.key))
        .collect::<Vec<_>>()
        .join(" ");
    let keys: Vec<String> = s.tasks[0].facts.iter().map(|f| f.key.clone()).collect();
    s.tasks[0].expected.retain(|k, _| keys.contains(k));
    s.validate().unwrap();

    let trace = tmp("retired.jsonl");
    let mut cfg = NodeConfig::local("n", label());
    cfg.trace_jsonl = Some(trace.to_path_buf());
    let node = Node::spawn(cfg, Arc::new(DeterministicTestBackend::default())).unwrap();
    node.install_shards(&s, &s.agents.iter().map(|a| a.id.clone()).collect())
        .unwrap();
    let policy = Arc::new(DecisionPolicy::default());
    for a in &s.agents {
        spawn_agent(&node, spec_of(a), policy.clone())
            .await
            .unwrap();
    }
    // w0 is retired, but c0's view of it is stale (still advertised available).
    node.retire_agent(&AgentId::new("w0"));
    node.directory
        .set_agent_available(&AgentId::new("w0"), true);
    let reply = node
        .client()
        .rpc(ControlRequest::Assign {
            agent: AgentId::new("c0"),
            task: s.tasks[0].spec(),
        })
        .await
        .unwrap();
    assert_eq!(reply, ControlReply::Ok);
    let deadline = Instant::now() + Duration::from_secs(10);
    let answer = loop {
        if let Some(o) = node.status().outcomes.iter().find(|o| o.done) {
            break o.answer.clone().unwrap();
        }
        assert!(Instant::now() < deadline, "task not done");
        tokio::time::sleep(Duration::from_millis(20)).await;
    };
    node.stop().await;
    assert!(s.tasks[0].is_correct(&answer), "{answer}");
    let evs = read_events(&trace);
    assert!(evs.iter().any(|e| matches!(&e.event,
        RuntimeEvent::DeliveryFailed { to, reason, .. }
            if to.as_str() == "w0" && reason == "recipient retired")));
    let reassigned: Vec<_> = evs
        .iter()
        .filter_map(|e| match &e.event {
            RuntimeEvent::Decision {
                candidates,
                chosen,
                rejected: None,
                ..
            } if candidates[*chosen].kind == catalog::REASSIGN_FACT => {
                Some(candidates[*chosen].args["worker"].clone())
            }
            _ => None,
        })
        .collect();
    assert!(
        !reassigned.is_empty() && reassigned.iter().all(|w| w == "w1"),
        "{reassigned:?}"
    );
}

/// Over two nodes: the coordinator (n1) spawns a child on n1; the pool workers on n2
/// learn it by the announce and answer it — a peer reaches a spawned child, and n2 admits
/// the child's requests by prefix binding.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_peer_on_another_node_reaches_a_spawned_child() {
    let s: Scenario = scenario::small_team(2, 4, 3).unwrap();
    let workers: Vec<String> = s
        .agents
        .iter()
        .filter(|a| a.id != "c0")
        .map(|a| a.id.clone())
        .collect();
    let traces = tmp("grow-loopback");
    std::fs::create_dir_all(&traces).unwrap();
    let det = || Arc::new(DeterministicTestBackend::default()) as Arc<dyn InferenceBackend>;
    let cluster = Cluster::start(
        &s,
        vec![
            ClusterNode {
                name: "n1".into(),
                agents: vec!["c0".into()],
                data_dir: None,
            },
            ClusterNode {
                name: "n2".into(),
                agents: workers,
                data_dir: None,
            },
        ],
        &det,
        ClusterConfig {
            growth: growth(8),
            trace_dir: Some(traces.to_path_buf()),
            ..ClusterConfig::default()
        },
    )
    .await
    .unwrap();
    let r = drive(cluster.clients().unwrap(), &s, None, None)
        .await
        .unwrap();
    cluster.stop().await;
    assert!(r.all_correct(), "{:#?}", r.tasks);
    let n1 = read_events(&traces.join("n1-trace.jsonl"));
    let n2 = read_events(&traces.join("n2-trace.jsonl"));
    let child = spawned(&n1)[0].1.clone();
    assert!(n1.iter().any(|e| matches!(&e.event,
        RuntimeEvent::MessageReceived { agent, from, .. }
            if agent.as_str() == child && from.as_str().starts_with('w'))));
    assert!(n2.iter().any(|e| matches!(&e.event,
        RuntimeEvent::MessageReceived { from, .. } if from.as_str() == child)));
}
