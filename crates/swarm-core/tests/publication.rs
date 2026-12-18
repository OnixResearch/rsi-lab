//! Report publication bound to the evidence versions it read (issue #1): a root's answer
//! is published only if every document it depends on is unchanged at the sink's
//! linearization point, and later corrections supersede or retract it explicitly.
//! Deterministic-test backend; no claim about learned cooperation.

mod common;

use std::collections::{BTreeMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use common::tmp;
use serde::{Deserialize, Serialize};
use swarm_core::agent::{AgentSpec, spawn_agent};
use swarm_core::deploy::{Cluster, ClusterConfig, ClusterNode};
use swarm_core::driver::drive;
use swarm_core::events::{RuntimeEvent, Stamped};
use swarm_core::intervene::{Intervention, Interventions};
use swarm_core::metrics::{Counter, MeasurementLabel, TransportLabel};
use swarm_core::node::{Control, Node, NodeConfig};
use swarm_core::persist::{Durability, FrameLog};
use swarm_core::policy::DecisionPolicy;
use swarm_core::protocol::*;
use swarm_core::scenario::*;
use swarm_core::tools::{HoldStage, ReportSink, ReportState};
use swarm_model::{BackendKind, DeterministicTestBackend, InferenceBackend};
use tokio::sync::mpsc::UnboundedReceiver;

const ORIGINAL: &str = "The secret value is 42.";
const REVISED: &str = "The secret value is now 43.";

fn det() -> Arc<dyn InferenceBackend> {
    Arc::new(DeterministicTestBackend::default())
}

fn label() -> MeasurementLabel {
    MeasurementLabel {
        transport: TransportLabel::LocalProcess,
        backend: BackendKind::DeterministicTest,
    }
}

fn agent(id: &str, resp: &[&str], shard: &str) -> ScenarioAgent {
    ScenarioAgent {
        id: id.into(),
        role: id.into(),
        actor: Actor::Worker,
        supervisor: None,
        responsibilities: resp.iter().map(|s| s.to_string()).collect(),
        shard: Some(shard.into()),
    }
}

fn shard(id: &str, owner: &str, topics: &[&str], docs: &[(&str, &str)]) -> ScenarioShard {
    ScenarioShard {
        id: id.into(),
        owner: owner.into(),
        topics: topics.iter().map(|s| s.to_string()).collect(),
        latency_ms: 5,
        documents: docs
            .iter()
            .map(|(id, text)| ScenarioDocument {
                id: (*id).into(),
                media_type: "text/plain".into(),
                text: (*text).into(),
            })
            .collect(),
    }
}

fn fact(key: &str, topic: &str, query: &str, needs: &[&str]) -> ScenarioFact {
    ScenarioFact {
        key: key.into(),
        topic: topic.into(),
        query: query.into(),
        max_sources: 1,
        needs: needs.iter().map(|s| s.to_string()).collect(),
        value: None,
    }
}

fn scenario(
    name: &str,
    agents: Vec<ScenarioAgent>,
    shards: Vec<ScenarioShard>,
    facts: Vec<ScenarioFact>,
    answer_template: &str,
) -> Scenario {
    let s = Scenario {
        format: SCENARIO_FORMAT.into(),
        version: SCENARIO_VERSION,
        name: name.into(),
        seed: 0,
        agents,
        shards,
        tasks: vec![ScenarioTask {
            id: "t1".into(),
            assignee: "a0".into(),
            question: "What is asked?".into(),
            facts,
            answer_template: answer_template.into(),
            expected: BTreeMap::new(),
            communication_useful: true,
            assign_at_start: true,
        }],
        events: vec![],
        timeout_ms: 20_000,
    };
    s.validate().unwrap();
    s
}

/// a0 delegates the secret to a1, which holds nothing and delegates to a2, the holder.
fn chain() -> Scenario {
    scenario(
        "publication-chain",
        vec![
            agent("a0", &["planning"], "s0"),
            agent("a1", &["x"], "s1"),
            agent("a2", &["x"], "s2"),
        ],
        vec![
            shard("s0", "a0", &["planning"], &[("d", "Nothing here.")]),
            shard("s1", "a1", &[], &[("d", "Nothing here either.")]),
            shard("s2", "a2", &[], &[("d", ORIGINAL)]),
        ],
        vec![fact("secret", "x", "secret value", &[])],
        "{secret}",
    )
}

/// a0 holds the secret in its own shard.
fn solo() -> Scenario {
    scenario(
        "publication-solo",
        vec![agent("a0", &["x"], "s0")],
        vec![shard("s0", "a0", &["x"], &[("d", ORIGINAL)])],
        vec![fact("secret", "x", "secret value", &[])],
        "{secret}",
    )
}

const FALCON: &str = "The mission codename is Falcon.";
const EAGLE: &str = "The mission codename is Eagle.";

/// a0 finds the codename, then the launch window of that codename, in its own shard.
fn launch() -> Scenario {
    let mut codename = fact("codename", "launch", "mission codename", &[]);
    codename.value = Some(ValueRule {
        after: "codename is".into(),
        before: ".".into(),
    });
    scenario(
        "publication-launch",
        vec![agent("a0", &["launch"], "s0")],
        vec![shard(
            "s0",
            "a0",
            &["launch"],
            &[
                ("misc", "Crew notes are filed weekly."),
                ("names", FALCON),
                (
                    "windows",
                    "The launch window for Falcon opens at dawn. \
                     The launch window for Eagle opens at dusk.",
                ),
            ],
        )],
        vec![
            codename,
            fact(
                "window",
                "launch",
                "launch window {codename}",
                &["codename"],
            ),
        ],
        "{codename} {window}",
    )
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

fn faults(list: &[&str]) -> Interventions {
    Interventions {
        list: list
            .iter()
            .map(|f| f.parse::<Intervention>().unwrap())
            .collect(),
        seed: 7,
    }
}

/// One local-process node hosting every agent of `s` (durable on `data`, re-applying its
/// `shards.log` and recovering every agent's log), subscribed before agents start.
async fn start(
    s: &Scenario,
    data: Option<&Path>,
    interventions: Interventions,
) -> (Arc<Node>, UnboundedReceiver<Arc<Stamped>>) {
    let mut cfg = NodeConfig::local("pub", label());
    cfg.data_dir = data.map(Path::to_path_buf);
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

fn drive_in_background(node: &Node, s: &Scenario) -> tokio::task::JoinHandle<()> {
    let (client, s) = (node.client(), s.clone());
    tokio::spawn(async move {
        drive(
            vec![("pub".into(), client)],
            &s,
            Some(Duration::from_secs(20)),
            None,
        )
        .await
        .ok();
    })
}

/// Waits for a root completion of `task` whose answer is `want`.
async fn completion_with(events: &mut UnboundedReceiver<Arc<Stamped>>, task: &str, want: &str) {
    tokio::time::timeout(Duration::from_secs(15), async {
        loop {
            if let RuntimeEvent::TaskCompleted {
                task: t,
                answer,
                root: true,
                ..
            } = &events.recv().await.unwrap().event
                && t.as_str() == task
                && answer == want
            {
                return;
            }
        }
    })
    .await
    .unwrap_or_else(|_| panic!("{task} never completed with {want:?}"));
}

fn reports_of(node: &Node, task: &str) -> Vec<String> {
    node.reports()
        .into_iter()
        .filter(|r| r.task.as_str() == task)
        .map(|r| r.answer)
        .collect()
}

/// The task's publications with their lifecycle states, as a consumer reads them.
fn lifecycle(sink: &ReportSink, task: &str) -> Vec<(String, &'static str)> {
    sink.history(&TaskId::new(task))
        .into_iter()
        .map(|(r, state)| {
            let state = match state {
                ReportState::Current => "current",
                ReportState::Superseded { .. } => "superseded",
                ReportState::Retracted { .. } => "retracted",
            };
            (r.report.answer, state)
        })
        .collect()
}

/// A retracted answer and the publication that later replaced it, linked explicitly.
fn assert_retracted_then_replaced(sink: &ReportSink, task: &str, old: &str, new: &str) {
    assert_eq!(
        lifecycle(sink, task),
        [(old.to_owned(), "retracted"), (new.to_owned(), "current")]
    );
    let history = sink.history(&TaskId::new(task));
    assert_eq!(history[1].0.supersedes, Some(history[0].0.key));
    assert_eq!((sink.duplicate_current(), sink.duplicate_records()), (0, 0));
}

/// The race: the root's publication of the secret from its own shard is decided and
/// committed, then that document changes before the sink applies it. The stale answer
/// must never become a report; the root re-derives and publishes the revised value.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_document_changed_before_the_sink_applies_never_becomes_a_report() {
    let s = solo();
    let (node, mut events) = start(&s, None, Interventions::default()).await;
    let mut held = node.tools.hold_next_publication(HoldStage::BeforeSink);
    let driver = drive_in_background(&node, &s);
    tokio::time::timeout(Duration::from_secs(10), held.arrived())
        .await
        .expect("the root's publication never reached the sink");
    node.update_document("s0", "d", REVISED).unwrap();
    held.release();
    completion_with(&mut events, "t1", REVISED).await;
    assert_eq!(
        reports_of(&node, "t1"),
        [REVISED],
        "the stale answer was published although its document changed before the sink"
    );
    driver.abort();
    node.stop().await;
}

/// The same race on a document another agent holds (here on the same node). Its
/// freshness is the holder's correction, on every transport: the raced publication is
/// applied, then the correction retracts it and the revised answer replaces it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_remote_change_racing_the_publication_is_retracted_and_replaced() {
    let s = chain();
    let (node, mut events) = start(&s, None, faults(&["delay:correction:300"])).await;
    let mut held = node.tools.hold_next_publication(HoldStage::BeforeSink);
    let driver = drive_in_background(&node, &s);
    tokio::time::timeout(Duration::from_secs(10), held.arrived())
        .await
        .expect("the root's publication never reached the sink");
    node.update_document("s2", "d", REVISED).unwrap();
    held.release();
    completion_with(&mut events, "t1", ORIGINAL).await;
    completion_with(&mut events, "t1", REVISED).await;
    assert_retracted_then_replaced(node.tools.sink(), "t1", ORIGINAL, REVISED);
    driver.abort();
    node.stop().await;
}

/// Changing the document a needed value came from invalidates the fact found with that
/// value (and republishes), while an update of an unrelated document invalidates nothing.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_changed_placeholder_dependency_invalidates_its_dependent_but_unrelated_updates_do_not() {
    let s = launch();
    let (node, mut events) = start(&s, None, Interventions::default()).await;
    let first = format!("{FALCON} The launch window for Falcon opens at dawn.");
    let second = format!("{EAGLE} The launch window for Eagle opens at dusk.");
    drive_in_background(&node, &s);
    completion_with(&mut events, "t1", &first).await;

    node.update_document("s0", "names", EAGLE).unwrap();
    let mut dropped = Vec::new();
    tokio::time::timeout(Duration::from_secs(15), async {
        loop {
            match &events.recv().await.unwrap().event {
                RuntimeEvent::EvidenceDropped { fact, .. } => dropped.push(fact.clone()),
                RuntimeEvent::TaskCompleted { answer, .. } if *answer == second => return,
                _ => {}
            }
        }
    })
    .await
    .expect("the root never republished with the new codename");
    assert_eq!(dropped, ["codename", "window"]);
    assert_eq!(node.metrics.get(Counter::DependentsInvalidated), 1);
    let sink = node.tools.sink();
    assert_retracted_then_replaced(sink, "t1", &first, &second);

    node.update_document("s0", "misc", "Crew notes are filed daily.")
        .unwrap();
    let quiet = tokio::time::timeout(Duration::from_millis(500), async {
        loop {
            if let e @ (RuntimeEvent::EvidenceDropped { .. }
            | RuntimeEvent::ToolStarted { .. }
            | RuntimeEvent::TaskCompleted { .. }) = &events.recv().await.unwrap().event
            {
                return format!("{e:?}");
            }
        }
    })
    .await;
    assert!(quiet.is_err(), "an unrelated update caused {quiet:?}");
    assert_retracted_then_replaced(sink, "t1", &first, &second);
    node.stop().await;
}

/// The record layout of the node's private `ShardUpdate` (postcard encodes fields in
/// order, without names): a document change whose append reached `shards.log` while the
/// node was down, re-applied at restart without notifying its owner.
#[derive(Serialize, Deserialize)]
struct LoggedUpdate {
    shard: String,
    doc: String,
    media_type: String,
    text: String,
}

fn log_update(data: &Path, shard: &str, doc: &str, text: &str) {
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

/// A publication decided and committed before a crash is re-issued after the restart and
/// validated again: the document it read changed meanwhile, so it is refused and the root
/// publishes the current value instead.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_pending_publication_is_revalidated_after_a_restart() {
    let s = solo();
    let data = tmp("publication-revalidated");
    let (node, _) = start(&s, Some(data.as_path()), Interventions::default()).await;
    let mut held = node.tools.hold_next_publication(HoldStage::BeforeSink);
    let driver = drive_in_background(&node, &s);
    tokio::time::timeout(Duration::from_secs(10), held.arrived())
        .await
        .expect("the root's publication never reached the sink");
    node.crash();
    driver.abort();
    log_update(&data, "s0", "d", REVISED);

    let (node, mut events) = start(&s, Some(data.as_path()), Interventions::default()).await;
    completion_with(&mut events, "t1", REVISED).await;
    assert_eq!(reports_of(&node, "t1"), [REVISED]);
    assert_eq!(node.metrics.get(Counter::PublicationsStale), 1);
    assert_eq!(
        lifecycle(node.tools.sink(), "t1"),
        [(REVISED.to_owned(), "current")]
    );
    node.stop().await;
}

/// The sink applied a publication, then the node crashed before the ledger or the agent
/// recorded it. The re-issued publication is a duplicate: one current report, no second.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_publication_applied_before_a_crash_is_not_duplicated_after_the_restart() {
    let s = solo();
    let data = tmp("publication-duplicate");
    let (node, _) = start(&s, Some(data.as_path()), Interventions::default()).await;
    let mut held = node.tools.hold_next_publication(HoldStage::AfterSink);
    let driver = drive_in_background(&node, &s);
    tokio::time::timeout(Duration::from_secs(10), held.arrived())
        .await
        .expect("the root's publication never reached the sink");
    assert_eq!(reports_of(&node, "t1"), [ORIGINAL]);
    node.crash();
    driver.abort();

    let (node, mut events) = start(&s, Some(data.as_path()), Interventions::default()).await;
    completion_with(&mut events, "t1", ORIGINAL).await;
    let sink = node.tools.sink();
    assert_eq!(reports_of(&node, "t1"), [ORIGINAL]);
    assert_eq!(lifecycle(sink, "t1"), [(ORIGINAL.to_owned(), "current")]);
    assert_eq!((sink.duplicate_current(), sink.duplicate_records()), (0, 0));
    assert_eq!(node.metrics.get(Counter::SideEffectsSuppressed), 1);
    node.stop().await;
}

/// The root is cancelled after its answer reached the sink. The withdrawal is an effect,
/// so a crash can lose it (here: its sink record is cut off); recovery withdraws the
/// answer of a cancelled root again, so it does not stay current.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_retraction_lost_in_a_crash_is_repeated_on_recovery() {
    let s = solo();
    let data = tmp("publication-lost-retraction");
    let lifecycle_file = data.join("reports.lifecycle");
    let t1 = TaskId::new("t1");
    let (node, _) = start(&s, Some(data.as_path()), Interventions::default()).await;
    let mut held = node.tools.hold_next_publication(HoldStage::AfterSink);
    let driver = drive_in_background(&node, &s);
    tokio::time::timeout(Duration::from_secs(10), held.arrived())
        .await
        .expect("the root's publication never reached the sink");
    let published_len = std::fs::metadata(&lifecycle_file).unwrap().len();
    assert!(node.control(
        &AgentId::new("a0"),
        Control::CancelTask {
            task: t1.clone(),
            reason: "withdrawn by the operator".into(),
        }
    ));
    let sink = node.tools.sink();
    tokio::time::timeout(Duration::from_secs(5), async {
        while sink.current(&t1).is_some() {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("cancelling the publishing root never withdrew its answer");
    node.crash();
    driver.abort();
    // The crash came before the withdrawal reached the file.
    std::fs::OpenOptions::new()
        .write(true)
        .open(&lifecycle_file)
        .unwrap()
        .set_len(published_len)
        .unwrap();

    let (node, _) = start(&s, Some(data.as_path()), Interventions::default()).await;
    let sink = node.tools.sink();
    tokio::time::timeout(Duration::from_secs(5), async {
        while sink.current(&t1).is_some() {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("the cancelled root's answer stayed current after recovery");
    assert_eq!(lifecycle(sink, "t1"), [(ORIGINAL.to_owned(), "retracted")]);
    assert_eq!(node.metrics.get(Counter::ReportsRetracted), 1);
    drop(held);
    node.stop().await;
}

/// After the root published, the holder's document changes: its correction (relayed by
/// a1) reaches the root, which retracts the published answer and publishes the revised
/// one as its explicit successor, under delayed and reordered corrections too.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_correction_after_publication_retracts_and_replaces_the_report() {
    for list in [
        &[][..],
        &["delay:correction:300"],
        &["shuffle:correction,ack:100"],
    ] {
        let s = chain();
        let (node, mut events) = start(&s, None, faults(list)).await;
        drive_in_background(&node, &s);
        completion_with(&mut events, "t1", ORIGINAL).await;
        node.update_document("s2", "d", REVISED).unwrap();
        completion_with(&mut events, "t1", REVISED).await;
        let sink = node.tools.sink();
        assert_retracted_then_replaced(sink, "t1", ORIGINAL, REVISED);
        assert_eq!(node.metrics.get(Counter::ReportsRetracted), 1, "{list:?}");
        node.stop().await;
    }
}

/// Two nodes over Iroh loopback, the holder on the other node. Its document cannot be
/// validated at the root node's linearization point (the freshness boundary), so a
/// publication racing the change is applied; the holder's correction then retracts it
/// and the revised answer becomes current.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn over_loopback_a_remote_change_retracts_the_raced_publication() {
    let s = chain();
    let plan = vec![
        ClusterNode {
            name: "n1".into(),
            agents: vec!["a0".into()],
            data_dir: None,
        },
        ClusterNode {
            name: "n2".into(),
            agents: vec!["a1".into(), "a2".into()],
            data_dir: None,
        },
    ];
    let cluster = Cluster::start(
        &s,
        plan,
        &det,
        ClusterConfig {
            // Corrections arrive well after the raced publication is applied.
            interventions: faults(&["delay:correction:500"]),
            ..ClusterConfig::default()
        },
    )
    .await
    .unwrap();
    let root = cluster.node(0).clone();
    let mut events = root.events.subscribe();
    let mut held = root.tools.hold_next_publication(HoldStage::BeforeSink);
    let driver = {
        let (clients, s) = (cluster.clients().unwrap(), s.clone());
        tokio::spawn(async move { drive(clients, &s, Some(Duration::from_secs(20)), None).await })
    };
    tokio::time::timeout(Duration::from_secs(10), held.arrived())
        .await
        .expect("the root's publication never reached the sink");
    cluster.node(1).update_document("s2", "d", REVISED).unwrap();
    held.release();
    let sink = root.tools.sink();
    tokio::time::timeout(Duration::from_secs(5), async {
        while sink.current(&TaskId::new("t1")).map(|r| r.report.answer) != Some(ORIGINAL.into()) {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("a remote document change cannot refuse the publication at this node");
    completion_with(&mut events, "t1", REVISED).await;
    assert_retracted_then_replaced(sink, "t1", ORIGINAL, REVISED);
    driver.abort();
    cluster.stop().await;
}
