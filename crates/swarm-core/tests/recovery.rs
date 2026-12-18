//! Durable document-update obligations (issue #2): a shard update that survives a crash in
//! `shards.log` must still reach its owner, which invalidates the superseded evidence and
//! corrects every recipient. Deterministic-test backend, one durable local-process node;
//! a crash is `Node::crash` followed by a fresh node on the same data dir.

mod common;

use std::collections::{BTreeMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use common::tmp;
use serde::{Deserialize, Serialize};
use swarm_core::agent::{AgentEvent, AgentSpec, read_agent_files, spawn_agent};
use swarm_core::driver::drive;
use swarm_core::events::{RuntimeEvent, Stamped};
use swarm_core::intervene::{Intervention, Interventions};
use swarm_core::metrics::{Counter, MeasurementLabel, TransportLabel};
use swarm_core::node::{Node, NodeConfig, UpdateStage};
use swarm_core::persist::{Durability, FrameLog};
use swarm_core::policy::DecisionPolicy;
use swarm_core::protocol::*;
use swarm_core::scenario::*;
use swarm_core::task::TaskOrigin;
use swarm_model::{BackendKind, DeterministicTestBackend, InferenceBackend};
use tokio::sync::mpsc::UnboundedReceiver;

const ORIGINAL: &str = "The secret value is 42.";
const REVISED: &str = "The secret value is now 43.";
const REVISED_AGAIN: &str = "The secret value is now 44.";

fn det() -> Arc<dyn InferenceBackend> {
    Arc::new(DeterministicTestBackend::default())
}

fn label() -> MeasurementLabel {
    MeasurementLabel {
        transport: TransportLabel::LocalProcess,
        backend: BackendKind::DeterministicTest,
    }
}

/// a0 delegates the secret to a1, which holds nothing and delegates to a2, the holder; a1
/// passes a2's evidence on, so a correction from a2 must be relayed a2 -> a1 -> a0.
fn chain() -> Scenario {
    let agent = |id: &str, resp: &[&str], shard: &str| ScenarioAgent {
        id: id.into(),
        role: id.into(),
        actor: Actor::Worker,
        supervisor: None,
        responsibilities: resp.iter().map(|s| s.to_string()).collect(),
        shard: Some(shard.into()),
    };
    let shard = |id: &str, owner: &str, topics: &[&str], text: &str| ScenarioShard {
        id: id.into(),
        owner: owner.into(),
        topics: topics.iter().map(|s| s.to_string()).collect(),
        latency_ms: 5,
        documents: vec![ScenarioDocument {
            id: "d".into(),
            media_type: "text/plain".into(),
            text: text.into(),
        }],
    };
    let s = Scenario {
        format: SCENARIO_FORMAT.into(),
        version: SCENARIO_VERSION,
        name: "durable-update-chain".into(),
        seed: 0,
        agents: vec![
            agent("a0", &["planning"], "s0"),
            agent("a1", &["x"], "s1"),
            agent("a2", &["x"], "s2"),
        ],
        shards: vec![
            shard("s0", "a0", &["planning"], "Nothing here."),
            shard("s1", "a1", &[], "Nothing here either."),
            shard("s2", "a2", &[], ORIGINAL),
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
            expected: BTreeMap::from([("secret".into(), "42".into())]),
            communication_useful: true,
            assign_at_start: true,
        }],
        events: vec![],
        timeout_ms: 20_000,
    };
    s.validate().unwrap();
    s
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

/// A node on `data` with the scenario's shards (re-applying `shards.log`), subscribed to
/// its events before any agent starts, then every agent spawned (recovering its log).
async fn start(s: &Scenario, data: &Path) -> (Arc<Node>, UnboundedReceiver<Arc<Stamped>>) {
    start_with(s, data, Interventions::default()).await
}

async fn start_with(
    s: &Scenario,
    data: &Path,
    interventions: Interventions,
) -> (Arc<Node>, UnboundedReceiver<Arc<Stamped>>) {
    let mut cfg = NodeConfig::local("durable", label());
    cfg.data_dir = Some(data.to_path_buf());
    cfg.interventions = interventions;
    let node = Node::spawn(cfg, det()).unwrap();
    let hosted: HashSet<String> = s.agents.iter().map(|a| a.id.clone()).collect();
    node.install_shards(s, &hosted).unwrap();
    let events = node.events.subscribe();
    let policy = Arc::new(DecisionPolicy::default());
    for a in &s.agents {
        spawn_agent(&node, spec_of(s, &a.id), policy.clone())
            .await
            .unwrap();
    }
    (node, events)
}

/// First incarnation: run the scenario to completion (every root published) and return
/// the still running node with its answers.
async fn published(s: &Scenario, data: &Path) -> (Arc<Node>, Vec<Option<String>>) {
    let (node, _) = start(s, data).await;
    let summary = drive(
        vec![("durable".into(), node.client())],
        s,
        Some(Duration::from_secs(20)),
        None,
    )
    .await
    .unwrap();
    let answers = summary.tasks.iter().map(|t| t.answer.clone()).collect();
    (node, answers)
}

/// The record layout of the node's private `ShardUpdate` (postcard encodes fields in
/// order, without names), so a test can stand in for an update whose append reached
/// `shards.log` right before the node crashed.
#[derive(Serialize, Deserialize)]
struct LoggedUpdate {
    shard: String,
    doc: String,
    media_type: String,
    text: String,
}

fn log_update_without_notifying(data: &Path, shard: &str, doc: &str, text: &str) {
    let (mut log, _) =
        FrameLog::open::<LoggedUpdate>(&data.join("shards.log"), Durability::OsBuffered).unwrap();
    log.append(&LoggedUpdate {
        shard: shard.into(),
        doc: doc.into(),
        media_type: "text/plain".into(),
        text: text.into(),
    })
    .unwrap();
}

/// The next root completion of `task` within `within`, or `None`.
async fn root_completion(
    events: &mut UnboundedReceiver<Arc<Stamped>>,
    task: &str,
    within: Duration,
) -> Option<String> {
    tokio::time::timeout(within, async {
        loop {
            if let RuntimeEvent::TaskCompleted {
                task: t,
                answer,
                root: true,
                ..
            } = &events.recv().await?.event
                && t.as_str() == task
            {
                return Some(answer.clone());
            }
        }
    })
    .await
    .ok()
    .flatten()
}

/// Waits until the node has no document update left whose owner has not recorded it.
async fn obligations_complete(node: &Node) {
    tokio::time::timeout(Duration::from_secs(10), async {
        while !node.pending_document_updates().is_empty() {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("a document update stayed unrecorded by its owner");
}

/// Identities of the document updates `agent` recorded in its event log.
fn recorded_updates(node: &Node, agent: &str) -> Vec<u64> {
    let (records, _) = read_agent_files(&node.agent_dir(&AgentId::new(agent)).unwrap()).unwrap();
    records
        .iter()
        .filter_map(|r| match &r.event {
            AgentEvent::DocumentUpdatedAt { update, .. } => Some(*update),
            _ => None,
        })
        .collect()
}

/// Correction tasks `agent` opened, from the checkpoint its graceful stop wrote.
fn correction_tasks(data: &Path, agent: &str) -> usize {
    let dir = data.join("agents").join(agent);
    let (_, checkpoint) = read_agent_files(&dir).unwrap();
    checkpoint
        .expect("graceful stop writes a checkpoint")
        .state
        .tasks
        .values()
        .filter(|t| matches!(t.origin, TaskOrigin::Correction { .. }))
        .count()
}

/// Root answers the sink holds for `task`, in publication order.
fn reports_of(node: &Node, task: &str) -> Vec<String> {
    node.reports()
        .into_iter()
        .filter(|r| r.task.as_str() == task)
        .map(|r| r.answer)
        .collect()
}

/// The documented crash window: the update reached `shards.log`, the node crashed before
/// the owner was notified. After restart the owner must still invalidate the shared
/// evidence, the correction must be relayed through the delegation chain, and the root
/// must re-publish the revised value instead of keeping the stale answer.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_update_logged_before_a_crash_still_corrects_the_published_root() {
    let s = chain();
    let data = tmp("recovery-logged-update");
    let (node, _) = start(&s, &data).await;
    let summary = drive(
        vec![("durable".into(), node.client())],
        &s,
        Some(Duration::from_secs(20)),
        None,
    )
    .await
    .unwrap();
    assert_eq!(summary.tasks[0].answer.as_deref(), Some(ORIGINAL));
    node.crash();
    drop(node);

    log_update_without_notifying(&data, "s2", "d", REVISED);

    let (node, mut events) = start(&s, &data).await;
    let answer = root_completion(&mut events, "t1", Duration::from_secs(15)).await;
    assert_eq!(
        answer.as_deref(),
        Some(REVISED),
        "after restart the root kept its stale answer: the owner was never told about the \
         logged update, so no correction was sent"
    );
    node.stop().await;
}

/// Crash points before the owner's durable record: after the `shards.log` append (the
/// in-memory shard still old), and after the in-memory apply (the owner not notified).
/// Each restart redelivers the update once, the owner records it once, the correction is
/// relayed to the root, and the obligation is then complete (no further redelivery).
async fn crash_before_owner_record(stage: UpdateStage, name: &str) {
    let s = chain();
    let data = tmp(name);
    let (node, answers) = published(&s, &data).await;
    assert_eq!(answers, [Some(ORIGINAL.to_string())]);
    node.update_document_until("s2", "d", REVISED, stage)
        .unwrap();
    assert_eq!(
        node.pending_document_updates().len(),
        usize::from(stage == UpdateStage::Applied)
    );
    node.crash();
    drop(node);

    let (node, mut events) = start(&s, &data).await;
    let answer = root_completion(&mut events, "t1", Duration::from_secs(15)).await;
    assert_eq!(answer.as_deref(), Some(REVISED), "stage {stage:?}");
    obligations_complete(&node).await;
    assert_eq!(node.metrics.get(Counter::DocUpdatesRedelivered), 1);
    assert_eq!(recorded_updates(&node, "a2"), [0]);
    assert_eq!(reports_of(&node, "t1"), [ORIGINAL, REVISED]);
    node.stop().await;

    // Completed: a further restart redelivers nothing and opens no correction task.
    let (node, mut events) = start(&s, &data).await;
    assert_eq!(node.metrics.get(Counter::DocUpdatesRedelivered), 0);
    assert!(node.pending_document_updates().is_empty());
    assert_eq!(
        root_completion(&mut events, "t1", Duration::from_millis(500)).await,
        None
    );
    node.stop().await;
    assert_eq!(correction_tasks(&data, "a2"), 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_crash_after_the_shard_log_append_redelivers_the_update() {
    crash_before_owner_record(UpdateStage::Logged, "recovery-logged").await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_crash_after_the_in_memory_apply_redelivers_the_update() {
    crash_before_owner_record(UpdateStage::Applied, "recovery-applied").await;
}

/// Crash after the owner durably recorded two successive updates but before either
/// completion: both are redelivered and recognised as recorded (also the older one after
/// the newer), so nothing is invalidated again, no correction task is added and the root
/// keeps the last value. The completions are then recorded; repeated restarts are quiet.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn redelivery_after_the_owner_recorded_the_updates_applies_nothing_again() {
    let s = chain();
    let data = tmp("recovery-recorded");
    let (node, _) = published(&s, &data).await;
    node.hold_update_completions(true);
    let mut events = node.events.subscribe();
    node.update_document("s2", "d", REVISED).unwrap();
    assert_eq!(
        root_completion(&mut events, "t1", Duration::from_secs(15))
            .await
            .as_deref(),
        Some(REVISED)
    );
    node.update_document("s2", "d", REVISED_AGAIN).unwrap();
    assert_eq!(
        root_completion(&mut events, "t1", Duration::from_secs(15))
            .await
            .as_deref(),
        Some(REVISED_AGAIN)
    );
    assert_eq!(node.pending_document_updates(), [0, 1]);
    node.crash();
    drop(node);

    for incarnation in 0..2 {
        let (node, mut events) = start(&s, &data).await;
        obligations_complete(&node).await;
        let redelivered = if incarnation == 0 { 2 } else { 0 };
        assert_eq!(
            node.metrics.get(Counter::DocUpdatesRedelivered),
            redelivered
        );
        assert_eq!(node.metrics.get(Counter::DocUpdatesDuplicate), redelivered);
        assert_eq!(
            root_completion(&mut events, "t1", Duration::from_millis(500)).await,
            None,
            "a duplicate redelivery re-opened the root"
        );
        assert_eq!(recorded_updates(&node, "a2"), [0, 1]);
        assert_eq!(reports_of(&node, "t1"), [ORIGINAL, REVISED, REVISED_AGAIN]);
        assert_eq!(node.status().duplicate_reports, 0);
        node.stop().await;
    }
    assert_eq!(correction_tasks(&data, "a2"), 2);
}

/// Two updates of the same document both logged and both lost: after restart they are
/// recovered in log order; the intermediate version is never installed or published.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn successive_lost_updates_recover_in_order_without_the_superseded_version() {
    let s = chain();
    let data = tmp("recovery-successive");
    let (node, _) = published(&s, &data).await;
    for text in [REVISED, REVISED_AGAIN] {
        node.update_document_until("s2", "d", text, UpdateStage::Logged)
            .unwrap();
    }
    node.crash();
    drop(node);

    let (node, mut events) = start(&s, &data).await;
    let mut seen = Vec::new();
    let answer = tokio::time::timeout(Duration::from_secs(15), async {
        loop {
            let ev = events.recv().await.unwrap();
            match &ev.event {
                RuntimeEvent::EvidenceFetched { text, .. } => seen.push(text.clone()),
                RuntimeEvent::TaskCompleted {
                    task,
                    answer,
                    root: true,
                    ..
                } if task.as_str() == "t1" => break answer.clone(),
                _ => {}
            }
        }
    })
    .await
    .unwrap();
    assert_eq!(answer, REVISED_AGAIN);
    assert!(
        !seen.iter().any(|t| t == REVISED),
        "superseded version fetched: {seen:?}"
    );
    obligations_complete(&node).await;
    assert_eq!(recorded_updates(&node, "a2"), [0, 1]);
    assert_eq!(reports_of(&node, "t1"), [ORIGINAL, REVISED_AGAIN]);
    node.stop().await;
}

/// The crash comes while the root is still open (another fact is slow), with the stale
/// evidence already known: after restart the open root drops it and publishes the revised
/// value, never the stale one. The owner's own root on the same document is invalidated
/// locally (local evidence, not a correction) and re-searches.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn open_and_local_roots_drop_stale_evidence_after_recovery() {
    let mut s = chain();
    s.shards[0].latency_ms = 3_000;
    s.shards[0].documents[0].text = "The planning code is 7.".into();
    s.tasks[0].facts.push(ScenarioFact {
        key: "plan".into(),
        topic: "planning".into(),
        query: "planning code".into(),
        max_sources: 1,
        needs: vec![],
        value: None,
    });
    s.tasks[0].answer_template = "{secret} | {plan}".into();
    s.tasks.push(ScenarioTask {
        id: "t2".into(),
        assignee: "a2".into(),
        question: "What is the secret value, locally?".into(),
        facts: vec![s.tasks[0].facts[0].clone()],
        answer_template: "{secret}".into(),
        expected: BTreeMap::new(),
        communication_useful: false,
        assign_at_start: true,
    });
    s.validate().unwrap();
    let data = tmp("recovery-open-root");
    let (node, mut events) = start(&s, &data).await;
    let driver = {
        let (client, s) = (node.client(), s.clone());
        tokio::spawn(async move {
            drive(
                vec![("durable".into(), client)],
                &s,
                Some(Duration::from_secs(20)),
                None,
            )
            .await
        })
    };
    // t2 (local) published and t1 holds the stale secret while its slow fact runs.
    let (mut t2_done, mut t1_secret) = (false, false);
    tokio::time::timeout(Duration::from_secs(10), async {
        while !(t2_done && t1_secret) {
            match &events.recv().await.unwrap().event {
                RuntimeEvent::TaskCompleted {
                    task, root: true, ..
                } if task.as_str() == "t2" => t2_done = true,
                RuntimeEvent::EvidenceFetched { agent, fact, .. }
                    if agent.as_str() == "a0" && fact == "secret" =>
                {
                    t1_secret = true
                }
                RuntimeEvent::TaskCompleted {
                    task, root: true, ..
                } if task.as_str() == "t1" => {
                    panic!("t1 completed before the crash; the slow fact did not hold it open")
                }
                _ => {}
            }
        }
    })
    .await
    .unwrap();
    node.update_document_until("s2", "d", REVISED, UpdateStage::Logged)
        .unwrap();
    node.crash();
    driver.abort();
    drop(node);

    let (node, mut events) = start(&s, &data).await;
    let mut answers = BTreeMap::new();
    tokio::time::timeout(Duration::from_secs(15), async {
        while answers.len() < 2 {
            if let RuntimeEvent::TaskCompleted {
                task,
                answer,
                root: true,
                ..
            } = &events.recv().await.unwrap().event
            {
                answers.insert(task.to_string(), answer.clone());
            }
        }
    })
    .await
    .unwrap();
    assert_eq!(
        answers,
        BTreeMap::from([
            (
                "t1".to_string(),
                format!("{REVISED} | The planning code is 7.")
            ),
            ("t2".to_string(), REVISED.to_string()),
        ])
    );
    node.stop().await;
}

/// Correction forwarding through a coordinator tree after recovery: a worker's document
/// changes while the node is down; the worker corrects its sub-coordinator, which relays
/// to the root coordinator, which re-publishes.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_recovered_update_is_relayed_through_coordinators() {
    let s = hierarchical(
        &HierParams {
            workers: 4,
            depth: 2,
            fanout: 2,
            replicas: 2,
            dependent: false,
        },
        11,
    )
    .unwrap();
    let root = s.tasks[0].id.clone();
    let data = tmp("recovery-hierarchy");
    let (node, answers) = published(&s, &data).await;
    let before = answers[0].clone().expect("root published");
    // Rewrite the value of one fact in every replica holding it.
    let (fact, value) = s.tasks[0]
        .expected
        .iter()
        .find(|(_, v)| {
            s.shards.iter().any(|sh| {
                sh.owner.starts_with('w')
                    && sh.documents.iter().any(|d| d.text.contains(v.as_str()))
            })
        })
        .map(|(k, v)| (k.clone(), v.clone()))
        .expect("a worker-held fact");
    let revised_value = format!("{value}9");
    let mut rewritten = 0;
    for sh in &s.shards {
        for d in &sh.documents {
            if d.text.contains(value.as_str()) && sh.owner.starts_with('w') {
                let text = d.text.replace(value.as_str(), &revised_value);
                node.update_document_until(&sh.id, &d.id, &text, UpdateStage::Logged)
                    .unwrap();
                rewritten += 1;
            }
        }
    }
    assert!(rewritten >= 1);
    node.crash();
    drop(node);

    let (node, mut events) = start(&s, &data).await;
    let mut relayed = false;
    let answer = tokio::time::timeout(Duration::from_secs(15), async {
        loop {
            match &events.recv().await.unwrap().event {
                RuntimeEvent::MessageSent {
                    from,
                    kind: BodyKind::Correction,
                    ..
                } if from.as_str().starts_with('c') => relayed = true,
                RuntimeEvent::TaskCompleted {
                    task,
                    answer,
                    root: true,
                    ..
                } if task.as_str() == root => break answer.clone(),
                _ => {}
            }
        }
    })
    .await
    .unwrap_or_else(|_| panic!("root {root} kept {before:?} after the recovered update of {fact}"));
    assert!(answer.contains(&revised_value), "{answer}");
    assert!(relayed, "no coordinator relayed the correction");
    obligations_complete(&node).await;
    node.stop().await;
}

/// Lost, delayed or reordered correction messages after recovery: the corrections still
/// converge (resent until acknowledged) and the root publishes the revised value once.
async fn recovered_update_under(fault: &str, name: &str) {
    let s = chain();
    let data = tmp(name);
    let (node, _) = published(&s, &data).await;
    node.update_document_until("s2", "d", REVISED, UpdateStage::Logged)
        .unwrap();
    node.crash();
    drop(node);

    let faults = Interventions {
        list: vec![fault.parse::<Intervention>().unwrap()],
        seed: 7,
    };
    let (node, mut events) = start_with(&s, &data, faults).await;
    let answer = root_completion(&mut events, "t1", Duration::from_secs(20)).await;
    assert_eq!(answer.as_deref(), Some(REVISED), "under {fault}");
    obligations_complete(&node).await;
    assert_eq!(reports_of(&node, "t1"), [ORIGINAL, REVISED]);
    node.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn recovered_corrections_survive_lost_messages() {
    recovered_update_under("drop:correction:0.5", "recovery-drop").await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn recovered_corrections_survive_delayed_messages() {
    recovered_update_under("delay:correction:300", "recovery-delay").await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn recovered_corrections_survive_reordered_messages() {
    recovered_update_under("shuffle:correction,ack:100", "recovery-shuffle").await;
}
