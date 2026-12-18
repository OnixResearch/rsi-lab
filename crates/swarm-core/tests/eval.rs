//! Changed questions, transport interventions, learned communication and the evaluation
//! harness.

mod common;

use std::sync::Arc;
use std::time::Duration;
use std::{ops::Deref, path::Path};

use common::{TmpPath, read_events, tmp};
use swarm_core::driver::{RunConfig, RunSummary, run_local};
use swarm_core::eval::{self, BackendFactory, Condition, EvalConfig, EvalTransport};
use swarm_core::events::RuntimeEvent;
use swarm_core::intervene::Interventions;
use swarm_core::policy::{AgentView, CommMode, DecisionPolicy, PayloadMode};
use swarm_core::protocol::*;
use swarm_core::scenario::{self, Scenario, changed_question_event};
use swarm_core::task::{Task, TaskOrigin};
use swarm_model::*;

fn det() -> Arc<dyn InferenceBackend> {
    Arc::new(DeterministicTestBackend::default())
}

/// Evaluation writes an identity beside the results, so clean up both temporary files.
struct EvalOut(TmpPath);

impl Deref for EvalOut {
    type Target = std::path::PathBuf;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl AsRef<Path> for EvalOut {
    fn as_ref(&self) -> &Path {
        &self.0
    }
}

impl Drop for EvalOut {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(eval::identity_path(&self.0));
    }
}

fn eval_out(name: &str) -> EvalOut {
    let out = tmp(name);
    let _ = std::fs::remove_file(eval::identity_path(&out));
    EvalOut(out)
}

fn latency(s: &mut Scenario, shard: &str, ms: u64) {
    s.shards
        .iter_mut()
        .find(|x| x.id == shard)
        .unwrap()
        .latency_ms = ms;
}

async fn run(s: &Scenario, cfg: RunConfig) -> RunSummary {
    run_local(s, det(), cfg).await.unwrap()
}

fn task<'a>(r: &'a RunSummary, id: &str) -> &'a swarm_core::driver::TaskOutcome {
    r.tasks.iter().find(|t| t.id == id).unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn changed_question_drops_facts_cancels_their_work_and_is_judged_on_new_expected() {
    let mut s = scenario::cooperative(4, 3);
    // Both fuel holders are slow, so both fuel requests are in flight when the question changes.
    latency(&mut s, "s0", 50);
    latency(&mut s, "s2", 1_500);
    latency(&mut s, "s3", 1_500);
    s.events.push(changed_question_event(&s).unwrap());
    s.validate().unwrap();
    let trace = tmp("changed-question.jsonl");
    let r = run(
        &s,
        RunConfig {
            trace_jsonl: Some(trace.clone()),
            ..RunConfig::default()
        },
    )
    .await;
    assert!(r.all_correct(), "{:#?}", r.tasks);
    let t1 = task(&r, "t1");
    let answer = t1.answer.as_deref().unwrap();
    assert!(
        answer.contains("launch window"),
        "new fact answered: {answer}"
    );
    assert!(
        !answer.contains("fuel"),
        "dropped fact not in answer: {answer}"
    );
    let c = &r.metrics.counters;
    assert_eq!(c["task_updates"], 1);
    assert_eq!(c["facts_dropped"], 1);
    assert!(
        c["cancels_sent"] >= 2,
        "both fuel requests cancelled: {c:?}"
    );
    let evs = read_events(&trace);
    let updated = evs.iter().find_map(|e| match &e.event {
        RuntimeEvent::TaskUpdated { dropped, added, .. } => Some((dropped.clone(), added.clone())),
        _ => None,
    });
    assert_eq!(
        updated,
        Some((
            vec!["fuel_type".to_string()],
            vec!["launch_window".to_string()]
        ))
    );
    // The fuel lookups at a2 and a3 were cancelled (not completed).
    for agent in ["a2", "a3"] {
        assert!(evs.iter().any(|e| matches!(
            &e.event,
            RuntimeEvent::TaskCancelled { agent: a, .. } if a.as_str() == agent
        )));
        assert!(!evs.iter().any(|e| matches!(
            &e.event,
            RuntimeEvent::TaskCompleted { agent: a, root: false, .. } if a.as_str() == agent
        )));
    }
}

fn with(iv: &str) -> RunConfig {
    RunConfig {
        interventions: Interventions {
            list: vec![iv.parse().unwrap()],
            seed: 7,
        },
        ..RunConfig::default()
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn interventions_are_applied_counted_and_change_outcomes() {
    let s = scenario::cooperative(4, 11);

    // Losing every Finding: the coordinator never learns the orbit evidence.
    let trace = tmp("drop.jsonl");
    let mut cfg = with("drop:finding:1.0");
    cfg.trace_jsonl = Some(trace.clone());
    let r = run(&s, cfg).await;
    let sent = r.metrics.per_kind["finding"].messages;
    assert!(sent >= 1);
    assert_eq!(r.metrics.counters["intervention_dropped"], sent);
    assert!(
        !task(&r, "t1").correct,
        "t1 cannot be answered without the finding"
    );
    assert!(task(&r, "t2").correct, "local-only task unaffected");
    let received = read_events(&trace)
        .iter()
        .filter(|e| {
            matches!(
                &e.event,
                RuntimeEvent::MessageReceived {
                    kind: BodyKind::Finding,
                    ..
                }
            )
        })
        .count();
    assert_eq!(received, 0);

    // Delaying findings slows completion but keeps answers correct. The baseline runs twice and the
    // faster one is the floor: on a loaded host a single baseline can be slow enough to hide a 400 ms
    // delay (this assertion flaked once in the gate, cargo_test_retries 0 -> 1).
    let base_a = run(&s, RunConfig::default()).await;
    let base_b = run(&s, RunConfig::default()).await;
    let base = base_a.elapsed_ms.min(base_b.elapsed_ms);
    let delayed = run(&s, with("delay:finding:400")).await;
    assert!(delayed.all_correct());
    assert!(delayed.metrics.counters["intervention_delayed"] >= 1);
    assert!(
        delayed.elapsed_ms >= base + 300,
        "{} vs {} (baselines {}, {})",
        delayed.elapsed_ms,
        base,
        base_a.elapsed_ms,
        base_b.elapsed_ms
    );

    // Partitioning the fuel holder: its link fails until the window ends, then recovers.
    let down = run(&s, with("peer-down:a2:0..700")).await;
    assert!(down.all_correct(), "{:#?}", down.tasks);
    assert!(down.metrics.counters["intervention_peer_down"] >= 1);

    // Reordering a burst from the delegatee keeps the protocol correct.
    let shuffled = run(&s, with("shuffle:all:200")).await;
    assert!(shuffled.all_correct(), "{:#?}", shuffled.tasks);
    assert!(shuffled.metrics.counters["intervention_reordered"] >= 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn learned_communication_policy_drives_requests_and_is_traced() {
    let s = scenario::cooperative(4, 5);
    let trace = tmp("learned.jsonl");
    let mut policy = DecisionPolicy::default();
    policy.comm.mode = CommMode::Learned;
    let r = run(
        &s,
        RunConfig {
            policy: Arc::new(policy),
            trace_jsonl: Some(trace.clone()),
            ..RunConfig::default()
        },
    )
    .await;
    assert!(r.all_correct(), "{:#?}", r.tasks);
    assert!(r.policy.contains("learned"));
    let learned: Vec<_> = read_events(&trace)
        .into_iter()
        .filter_map(|e| match e.event {
            RuntimeEvent::Decision {
                communication: Some(c),
                ..
            } => Some(c),
            _ => None,
        })
        .collect();
    assert!(!learned.is_empty());
    for c in &learned {
        assert_eq!(c.policy, CommMode::Learned);
        let (request, scores) = (c.request.as_ref().unwrap(), c.scores.as_ref().unwrap());
        assert_eq!(scores.recipients.len(), request.recipients.len());
        assert_eq!(scores.message_types.len(), request.message_types.len());
        assert_eq!(scores.payload_items.len(), request.payload_items.len());
        // Recipients come from current descriptors and never include the asker.
        assert!(request.recipients.iter().all(|p| p.agent.as_str() != "a0"));
        // No query has placeholders here, so the payload head attaches nothing.
        assert!(c.payload.is_empty());
    }
}

fn dependent() -> Scenario {
    scenario::cooperative_with(4, 5, true)
}

/// Found by the models simulator: with the learned policy, a hedged fact whose own slow
/// local search is running keeps offering `request_information`; when the only peer is
/// down the heads say "don't send", and each repeated no-send used to mark the task and
/// trigger an immediate re-decision (tens of thousands of decisions in < 1 s). A repeated
/// no-send is not a change: the task waits for its search instead.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn repeated_learned_no_send_does_not_spin() {
    let text = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../configs/eval/suite-v2/random-2026006078-n2.json"
    ))
    .unwrap();
    let s = Scenario::from_json(&text).unwrap();
    let mut cfg = with("peer-down:a1:0..400");
    let mut policy = DecisionPolicy::default();
    policy.comm.mode = CommMode::Learned;
    cfg.policy = Arc::new(policy);
    let r = run(&s, cfg).await;
    let calls = r.metrics.counters["backend_calls"];
    assert!(calls < 200, "decisions must stay bounded: {calls}");
    assert!(r.metrics.counters["intervention_peer_down"] >= 1);
    assert!(!r.timed_out);
}

fn with_payload(mode: PayloadMode, comm: CommMode, trace: Option<std::path::PathBuf>) -> RunConfig {
    let mut policy = DecisionPolicy::default();
    policy.comm.mode = comm;
    policy.comm.payload = mode;
    RunConfig {
        policy: Arc::new(policy),
        trace_jsonl: trace,
        ..RunConfig::default()
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn dependent_facts_need_the_payload_item() {
    let s = dependent();
    let with = run(
        &s,
        with_payload(PayloadMode::Policy, CommMode::Deterministic, None),
    )
    .await;
    assert!(with.all_correct(), "{:#?}", with.tasks);
    assert_eq!(with.metrics.counters["requests_unresolved"], 0);

    let without = run(
        &s,
        with_payload(PayloadMode::None, CommMode::Deterministic, None),
    )
    .await;
    assert!(
        !without.timed_out,
        "fails by unresolved replies, not by hanging"
    );
    let t1 = task(&without, "t1");
    assert!(!t1.correct);
    let answer = t1.answer.as_deref().unwrap();
    assert!(answer.contains("[missing: orbit_altitude]"), "{answer}");
    assert!(answer.contains("[missing: fuel_type]"), "{answer}");
    let c = &without.metrics.counters;
    // orbit (one peer) and fuel (two hedged peers), each peer asked twice.
    assert!(c["requests_unresolved"] >= 4, "{c:?}");
    assert_eq!(c["payload_items_sent"], 0);
    assert!(task(&without, "t2").correct, "local task unaffected");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn learned_payload_head_attaches_needed_items_and_is_traced() {
    let s = dependent();
    let trace = tmp("learned-payload.jsonl");
    let r = run(
        &s,
        with_payload(PayloadMode::Policy, CommMode::Learned, Some(trace.clone())),
    )
    .await;
    assert!(r.all_correct(), "{:#?}", r.tasks);
    assert_eq!(r.metrics.counters["requests_unresolved"], 0);
    let comms: Vec<_> = read_events(&trace)
        .into_iter()
        .filter_map(|e| match e.event {
            RuntimeEvent::Decision {
                agent,
                communication: Some(c),
                outcome: swarm_core::events::DecisionOutcome::Committed,
                ..
            } if agent.as_str() == "a0" => Some(c),
            _ => None,
        })
        .collect();
    assert!(!comms.is_empty());
    for c in &comms {
        let request = c.request.as_ref().unwrap();
        let scores = c.scores.as_ref().unwrap();
        // Only the codename is needed; other held evidence scores below the threshold.
        for (item, score) in request.payload_items.iter().zip(&scores.payload_items) {
            assert_eq!(
                score.score >= 0.0,
                item.fact == "mission_codename",
                "{item:?} {score:?}"
            );
        }
        assert_eq!(c.payload, ["mission_codename"], "{c:?}");
        let sent = c.sent.as_ref().expect("sent");
        assert_eq!(sent.payload, ["mission_codename"]);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn useless_payload_costs_bytes_without_changing_outcomes() {
    // Independent episode; the launch window is asked for after the codename is known, so
    // there is held evidence that could ride along although no query needs it.
    let mut s = scenario::cooperative(4, 5);
    // Slow codename search: orbit and fuel requests are out before the question changes.
    latency(&mut s, "s0", 50);
    s.events.push(changed_question_event(&s).unwrap());
    let base = run(&s, RunConfig::default()).await;
    let all = run(
        &s,
        with_payload(PayloadMode::All, CommMode::Deterministic, None),
    )
    .await;
    assert!(base.all_correct(), "{:#?}", base.tasks);
    assert!(all.all_correct(), "{:#?}", all.tasks);
    assert_eq!(base.metrics.counters["payload_bytes_sent"], 0);
    let extra = all.metrics.counters["payload_bytes_sent"];
    assert!(
        extra > 0,
        "the codename rides along with the launch-window request"
    );
    let requests = |r: &RunSummary| {
        let k = |n: &str| r.metrics.per_kind.get(n).copied().unwrap_or_default();
        let (d, e) = (k("delegate"), k("evidence_request"));
        (d.messages + e.messages, d.bytes + e.bytes)
    };
    let ((n_base, b_base), (n_all, b_all)) = (requests(&base), requests(&all));
    // Request *messages* are not an invariant of this episode: fuel has two covering peers and
    // `CommunicationPolicy::plan_request` hedges up to `max_sources`, dropping the second peer
    // once the fact settles or while it is marked unavailable. Payload bytes shift that
    // boundary, so the arms can differ by one hedged request (seen once in the gate: 4 vs 5).
    // The payload must not change the outcome or which request kinds are sent.
    let kinds = |r: &RunSummary| {
        let mut kinds: Vec<String> = r
            .metrics
            .per_kind
            .keys()
            .filter(|kind| matches!(kind.as_str(), "delegate" | "evidence_request"))
            .cloned()
            .collect();
        kinds.sort_unstable();
        kinds
    };
    assert_eq!(kinds(&base), kinds(&all), "same request kinds either way");
    assert!(
        n_base > 0 && n_all > 0,
        "requests are sent either way: {n_base} vs {n_all}"
    );
    assert!(
        b_all > b_base + extra,
        "payload bytes are visible in request bytes: {b_all} vs {b_base} + {extra}"
    );
}

/// Backend without `score_communication` (trait default).
struct NoComm(DeterministicTestBackend);

#[async_trait]
impl InferenceBackend for NoComm {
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
        self.0.score(s, r).await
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

#[tokio::test]
async fn learned_policy_fails_loudly_without_backend_support() {
    let backend = NoComm(DeterministicTestBackend::default());
    let me = AgentId::new("a0");
    backend.init_state(&me, 0).await.unwrap();
    let snap = backend.snapshot(&me).await.unwrap();
    let spec = scenario::cooperative(3, 1).tasks[0].spec();
    let mut task = Task::new(
        spec.id,
        TaskOrigin::Root,
        spec.question,
        spec.answer_template,
        spec.facts,
        2,
    );
    // Only the orbit fact is open, so request_information is the best candidate.
    task.facts.retain(|f| f.key() == "orbit_altitude");
    let view = AgentView::worker(
        me,
        vec![],
        false,
        vec![AgentDescriptor {
            agent: AgentId::new("a1"),
            node: NodeId::local_named("n"),
            role: "orbital".into(),
            actor: swarm_core::protocol::Actor::Worker,
            supervisor: None,
            responsibilities: vec!["orbit".into()],
            holdings: vec!["orbit".into()],
            available: true,
            load: 0,
        }],
    );
    let mut learned = DecisionPolicy::default();
    learned.comm.mode = CommMode::Learned;
    let err = learned
        .decide(&backend, &snap, &task, &view)
        .await
        .unwrap_err();
    assert_eq!(err, ModelError::Unsupported("score_communication"));
    // The deterministic policy on the same backend is unaffected.
    let d = DecisionPolicy::default()
        .decide(&backend, &snap, &task, &view)
        .await
        .unwrap();
    assert_eq!(d.action().kind, catalog::REQUEST_INFORMATION);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn eval_records_conditions_resumes_and_inherits_budget() {
    let suite: Vec<Scenario> = (0..2).map(scenario::random_episode).collect();
    let out = eval_out("eval.jsonl");
    let factory: BackendFactory = Arc::new(|| Box::pin(async { Ok(det()) }));
    let cfg = EvalConfig {
        conditions: vec![
            Condition::SingleAgent,
            Condition::MultiComm,
            Condition::MultiNoComm,
        ],
        transport: EvalTransport::Local,
        comm_mode: CommMode::Deterministic,
        budget: None,
        timeout: None,
        seed: 1,
        backend: factory,
        request_timeout: None,
        ingest_window: None,
        actionable_margin: None,
        latent_k: 0,
        decision_tick: None,
        traces_dir: None,
        growth: Default::default(),
        case_memory: None,
        deterministic_eval: false,
    };
    let mut fresh = 0;
    let records = eval::run(&suite, &cfg, &out, |_, skipped| {
        fresh += usize::from(!skipped)
    })
    .await
    .unwrap();
    assert_eq!((records.len(), fresh), (6, 6));
    let lines = || std::fs::read_to_string(&out).unwrap().lines().count();
    assert_eq!(lines(), 6);
    for s in &suite {
        let hash = eval::scenario_hash(s);
        let get = |c: &str| {
            records
                .iter()
                .find(|r| r.episode_hash == hash && r.condition == c)
                .unwrap()
        };
        let (multi, solo, silent) = (get("multi-comm"), get("single-agent"), get("multi-no-comm"));
        assert!(multi.success, "{multi:#?}");
        assert_eq!(
            solo.budget,
            Some(multi.budget_used),
            "single-agent capped at the multi-agent budget"
        );
        assert_eq!(solo.agents, 1);
        assert_eq!(silent.messages, 0, "communication disabled");
        assert!(!silent.success, "t1 needs facts held by other agents");
    }

    // Second run: everything is already there.
    let mut fresh = 0;
    let again = eval::run(&suite, &cfg, &out, |_, skipped| {
        fresh += usize::from(!skipped)
    })
    .await
    .unwrap();
    assert_eq!((again.len(), fresh, lines()), (6, 0, 6));

    // A torn last line (crash while writing) is re-run, nothing else.
    let text = std::fs::read_to_string(&out).unwrap();
    let keep: Vec<&str> = text.lines().collect();
    std::fs::write(&out, format!("{}\n{{\"episode\":", keep[..5].join("\n"))).unwrap();
    let mut fresh = 0;
    eval::run(&suite, &cfg, &out, |_, skipped| {
        fresh += usize::from(!skipped)
    })
    .await
    .unwrap();
    assert_eq!(fresh, 1);
    let summary = eval::aggregate(
        &eval::completed(&out)
            .unwrap()
            .into_values()
            .collect::<Vec<_>>(),
    );
    assert_eq!(summary.len(), 3);
    let md = eval::markdown(&summary, &again);
    assert!(md.contains("| multi-comm |") && md.contains("deterministic-test"));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn disabled_communication_blocks_hierarchical_assignments_and_all_peer_traffic() {
    // c0 cannot read w0's shard except through c1's delegated coordination.
    let s = Scenario::from_json(
        r#"{
          "format":"rwkv-clm-swarm-scenario","version":1,"name":"silent-hierarchy","seed":17,
          "agents":[
            {"id":"c0","role":"root","actor":"coordinator","responsibilities":["planning"]},
            {"id":"c1","role":"team","actor":"coordinator","supervisor":"c0","responsibilities":["beacon"]},
            {"id":"w0","role":"reader","supervisor":"c1","responsibilities":[],"shard":"s0"}
          ],
          "shards":[{"id":"s0","owner":"w0","topics":["beacon"],"latency_ms":5,
                     "documents":[{"id":"reading","text":"The beacon reading of Lumen is 731 units."}]}],
          "tasks":[{"id":"t1","assignee":"c0","question":"Report Lumen's beacon reading.",
                    "facts":[{"key":"reading","topic":"beacon","query":"Lumen beacon reading"}],
                    "answer_template":"Report: {reading}",
                    "expected":{"reading":"The beacon reading of Lumen is 731 units."}}],
          "events":[],"timeout_ms":30000
        }"#,
    )
    .unwrap();
    let expected = s.tasks[0].expected["reading"].clone();
    let out = eval_out("silent-hierarchy.jsonl");
    let traces = tmp("silent-hierarchy-traces");
    let cfg = EvalConfig {
        conditions: vec![
            Condition::MultiComm,
            Condition::MultiNoComm,
            "drop:all:1".parse().unwrap(),
        ],
        transport: EvalTransport::Local,
        comm_mode: CommMode::Deterministic,
        budget: None,
        timeout: None,
        seed: 17,
        backend: Arc::new(|| Box::pin(async { Ok(det()) })),
        request_timeout: None,
        ingest_window: None,
        actionable_margin: None,
        latent_k: 0,
        decision_tick: None,
        traces_dir: Some(traces.to_path_buf()),
        growth: Default::default(),
        case_memory: None,
        deterministic_eval: false,
    };
    let records = eval::run(&[s], &cfg, &out, |_, _| {}).await.unwrap();
    let check = |condition: &str| {
        let r = records.iter().find(|r| r.condition == condition).unwrap();
        assert!(r.error.is_none() && !r.timed_out, "{r:#?}");
        let events = read_events(Path::new(&r.traces[0]));
        let sent = events
            .iter()
            .filter(|e| matches!(e.event, RuntimeEvent::MessageSent { .. }))
            .count();
        let received = events
            .iter()
            .filter(|e| matches!(e.event, RuntimeEvent::MessageReceived { .. }))
            .count();
        (r, sent, received, events)
    };
    let (clean, sent, received, _) = check("multi-comm");
    assert!(clean.success && clean.tasks_correct == 1, "{clean:#?}");
    assert!(sent > 0 && received > 0, "no inter-agent exchange");
    let (silent, sent, received, events) = check("multi-no-comm");
    assert!(!silent.success && silent.tasks_correct == 0, "{silent:#?}");
    assert_eq!((silent.messages, sent, received), (0, 0, 0));
    assert_eq!(silent.counters["messages_sent"], 0);
    assert_eq!(silent.counters["messages_received"], 0);
    let root_completions: Vec<_> = events
        .iter()
        .filter_map(|e| match &e.event {
            RuntimeEvent::TaskCompleted {
                agent,
                task,
                status,
                answer,
                root: true,
            } => Some((agent, task, status, answer)),
            _ => None,
        })
        .collect();
    assert_eq!(root_completions.len(), 1, "{events:#?}");
    let (agent, task, status, answer) = root_completions[0];
    assert_eq!((agent.as_str(), task.as_str()), ("c0", "t1"));
    assert_eq!(status, "NotFound", "root completed without remote evidence");
    assert!(
        !answer.contains(expected.as_str()),
        "remote evidence leaked: {answer}"
    );
    let (dropped, sent, received, _) = check("drop:all:1");
    assert!(
        !dropped.success && dropped.tasks_correct == 0,
        "{dropped:#?}"
    );
    assert!(sent > 0);
    assert_eq!(dropped.intervention_dropped, sent as u64);
    assert_eq!(received, 0);
}

#[tokio::test]
async fn eval_refuses_changed_timeout_model_and_binary_without_touching_results() {
    let suite = vec![scenario::random_episode(0)];
    let out = eval_out("eval-identity.jsonl");
    let factory: BackendFactory = Arc::new(|| Box::pin(async { Ok(det()) }));
    let cfg = EvalConfig {
        conditions: vec![Condition::MultiComm],
        transport: EvalTransport::Local,
        comm_mode: CommMode::Deterministic,
        budget: None,
        timeout: None,
        seed: 1,
        backend: factory,
        request_timeout: None,
        ingest_window: None,
        actionable_margin: None,
        latent_k: 0,
        decision_tick: None,
        traces_dir: None,
        growth: Default::default(),
        case_memory: None,
        deterministic_eval: false,
    };
    eval::run(&suite, &cfg, &out, |_, _| {}).await.unwrap();
    let original_results = std::fs::read(&out).unwrap();
    let metadata_path = eval::identity_path(&out);
    let mut original_metadata = std::fs::read(&metadata_path).unwrap();
    macro_rules! refuse_unchanged {
        ($config:expr, $field:expr) => {{
            let err = eval::run(&suite, $config, &out, |_, _| panic!("cannot skip or run"))
                .await
                .unwrap_err();
            assert!(err.to_string().contains($field), "{err:#}");
            assert_eq!(std::fs::read(&out).unwrap(), original_results);
            assert_eq!(std::fs::read(&metadata_path).unwrap(), original_metadata);
        }};
    }

    let mut changed = cfg.clone();
    changed.request_timeout = Some(std::time::Duration::from_millis(1));
    refuse_unchanged!(&changed, "request_timeout");

    // The same workload and backend kind must not hide a different checkpoint.
    changed = cfg.clone();
    changed.backend = Arc::new(|| {
        Box::pin(async {
            let mut revisions = DeterministicTestBackend::default_revisions();
            revisions.head = "different-head-checkpoint".into();
            Ok(Arc::new(DeterministicTestBackend::new(revisions)) as Arc<dyn InferenceBackend>)
        })
    });
    refuse_unchanged!(&changed, "backend_model");

    // A process image change must also invalidate previous results, independently of
    // scenario/model labels (simulate it by changing the stored executable hash).
    let mut saved: serde_json::Value = serde_json::from_slice(&original_metadata).unwrap();
    saved["binary_sha256"] = "different-binary".into();
    std::fs::write(&metadata_path, serde_json::to_vec_pretty(&saved).unwrap()).unwrap();
    original_metadata = std::fs::read(&metadata_path).unwrap();
    refuse_unchanged!(&cfg, "binary_sha256");
}

#[tokio::test]
async fn eval_refuses_legacy_jsonl_without_adding_an_identity() {
    let suite = vec![scenario::random_episode(0)];
    let out = eval_out("eval-legacy.jsonl");
    let old = b"{\"episode\":\"old\"}\n";
    std::fs::write(&out, old).unwrap();
    let cfg = EvalConfig {
        conditions: vec![Condition::MultiComm],
        transport: EvalTransport::Local,
        comm_mode: CommMode::Deterministic,
        budget: None,
        timeout: None,
        seed: 1,
        backend: Arc::new(|| Box::pin(async { Ok(det()) })),
        request_timeout: None,
        ingest_window: None,
        actionable_margin: None,
        latent_k: 0,
        decision_tick: None,
        traces_dir: None,
        growth: Default::default(),
        case_memory: None,
        deterministic_eval: false,
    };
    let err = eval::run(&suite, &cfg, &out, |_, _| panic!("cannot skip or run"))
        .await
        .unwrap_err();
    assert!(err.to_string().contains("exists without"), "{err:#}");
    assert_eq!(std::fs::read(&out).unwrap(), old);
    assert!(!eval::identity_path(&out).exists());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn payload_ablation_fails_only_dependency_chain_episodes() {
    let find = |dep: bool| {
        (0..64)
            .map(scenario::random_episode)
            .find(|s| scenario::has_dependencies(s) == dep)
            .unwrap()
    };
    let suite = vec![find(true), find(false)];
    let out = eval_out("eval-payload.jsonl");
    let factory: BackendFactory = Arc::new(|| Box::pin(async { Ok(det()) }));
    let cfg = EvalConfig {
        conditions: vec![Condition::MultiComm, "multi-no-payload".parse().unwrap()],
        transport: EvalTransport::Local,
        comm_mode: CommMode::Deterministic,
        budget: None,
        timeout: None,
        seed: 1,
        backend: factory,
        request_timeout: None,
        ingest_window: None,
        actionable_margin: None,
        latent_k: 0,
        decision_tick: None,
        traces_dir: None,
        growth: Default::default(),
        case_memory: None,
        deterministic_eval: false,
    };
    let records = eval::run(&suite, &cfg, &out, |_, _| {}).await.unwrap();
    let get = |s: &Scenario, c: &str| {
        let hash = eval::scenario_hash(s);
        records
            .iter()
            .find(|r| r.episode_hash == hash && r.condition == c)
            .unwrap()
    };
    let (dep, indep) = (&suite[0], &suite[1]);
    let (d_with, d_without) = (get(dep, "multi-comm"), get(dep, "multi-no-payload"));
    assert!(d_with.dependent && d_with.success, "{d_with:#?}");
    assert!(d_with.payload_items_sent > 0 && d_with.requests_unresolved == 0);
    assert!(!d_without.success, "{d_without:#?}");
    assert_eq!(
        (d_without.payload.as_str(), d_without.payload_items_sent),
        ("none", 0)
    );
    assert!(d_without.requests_unresolved > 0);
    for c in ["multi-comm", "multi-no-payload"] {
        let r = get(indep, c);
        assert!(!r.dependent && r.success, "{r:#?}");
        assert_eq!((r.payload_items_sent, r.requests_unresolved), (0, 0));
    }
    let summary = eval::aggregate(&records);
    let row = |c: &str| summary.iter().find(|s| s.condition == c).unwrap();
    assert_eq!(row("multi-comm").success_rate_dependent, Some(1.0));
    assert_eq!(row("multi-no-payload").success_rate_dependent, Some(0.0));
    assert_eq!(row("multi-no-payload").success_rate_independent, Some(1.0));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn permanently_lost_lookup_replies_terminate_with_a_missing_fact() {
    let s = scenario::cooperative(3, 2);
    let mut cfg = with("drop:evidence_response:1.0");
    cfg.request_timeout = Some(std::time::Duration::from_millis(300));
    let r = run(&s, cfg).await;
    assert!(!r.timed_out, "must not hang on a lost reply");
    let t1 = task(&r, "t1");
    let answer = t1
        .answer
        .as_deref()
        .expect("t1 completes without the fuel fact");
    assert!(answer.contains("[missing: fuel_type]"), "{answer}");
    assert!(!t1.correct);
    assert!(task(&r, "t2").correct);
}

type Scored = Vec<(DecisionPacket, Vec<CandidateAction>)>;

/// Records the packet and candidates of every scoring call.
struct Recording {
    inner: DeterministicTestBackend,
    scored: Arc<parking_lot::Mutex<Scored>>,
}

#[async_trait]
impl InferenceBackend for Recording {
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
        self.scored
            .lock()
            .push((r.packet.clone(), r.candidates.clone()));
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

/// `--traces-dir`: every (episode, condition) run writes its trace next to the scenario
/// variant it ran, the record points at it, and the trace's decision records carry
/// exactly the packets and candidates the backend scored (coordinator decisions too).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn eval_exports_per_run_traces_with_the_scored_decisions() {
    let s = scenario::hierarchical(
        &scenario::HierParams {
            workers: 4,
            depth: 2,
            fanout: 2,
            replicas: 2,
            dependent: false,
        },
        4,
    )
    .unwrap();
    let dir = tmp("eval-traces");
    let out = eval_out("eval-traces.jsonl");
    let scored = Arc::new(parking_lot::Mutex::new(Vec::new()));
    let rec = scored.clone();
    let factory: BackendFactory = Arc::new(move || {
        let backend: Arc<dyn InferenceBackend> = Arc::new(Recording {
            inner: DeterministicTestBackend::default(),
            scored: rec.clone(),
        });
        Box::pin(async move { Ok(backend) })
    });
    let cfg = EvalConfig {
        conditions: vec![Condition::Hierarchical, Condition::NoCoordinator],
        transport: EvalTransport::Local,
        comm_mode: CommMode::Deterministic,
        budget: None,
        timeout: None,
        seed: 1,
        backend: factory,
        request_timeout: None,
        ingest_window: None,
        actionable_margin: None,
        latent_k: 0,
        decision_tick: None,
        traces_dir: Some(dir.to_path_buf()),
        growth: Default::default(),
        case_memory: None,
        deterministic_eval: false,
    };
    let records = eval::run(std::slice::from_ref(&s), &cfg, &out, |_, _| {})
        .await
        .unwrap();
    let mut traced = Vec::new();
    for r in &records {
        assert!(r.success, "{r:?}");
        assert_eq!(r.traces.len(), 1, "one node, one trace: {:?}", r.traces);
        let path = std::path::Path::new(&r.traces[0]);
        let variant = Scenario::from_json(
            &std::fs::read_to_string(path.with_file_name("scenario.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(variant.name, s.name, "variant keeps the episode name");
        let evs = read_events(path);
        assert!(
            evs.iter()
                .any(|e| matches!(e.event, RuntimeEvent::Ingest { .. }))
        );
        let coordinated = evs.iter().any(|e| {
            matches!(
                &e.event,
                RuntimeEvent::Decision {
                    actor: Actor::Coordinator,
                    ..
                }
            )
        });
        match r.condition.as_str() {
            "hierarchical" => {
                assert!(coordinated);
                assert!(variant.agents.iter().any(|a| a.id == "c1"));
            }
            _ => {
                assert!(!coordinated);
                assert!(
                    variant.agents.iter().all(|a| a.id != "c1"),
                    "flattened peers"
                );
            }
        }
        for e in evs {
            if let RuntimeEvent::Decision {
                packet, candidates, ..
            } = e.event
            {
                traced.push((packet, candidates));
            }
        }
    }
    // Multiset equality, independent of order.
    let key = |v: &Scored| {
        let mut k: Vec<String> = v
            .iter()
            .map(|x| serde_json::to_string(x).unwrap())
            .collect();
        k.sort();
        k
    };
    let scored = scored.lock().clone();
    assert!(!scored.is_empty());
    assert_eq!(key(&traced), key(&scored));
}

/// Re-running a pair whose traces exist (e.g. the earlier record was lost) never deletes
/// them: the old directory is kept as `<dir>.superseded.<n>` and the new record says where.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn rerun_keeps_earlier_traces_as_superseded() {
    let s = scenario::random_episode(0);
    let dir = tmp("eval-keep");
    let factory: BackendFactory = Arc::new(|| Box::pin(async { Ok(det()) }));
    let cfg = EvalConfig {
        conditions: vec![Condition::MultiComm],
        transport: EvalTransport::Local,
        comm_mode: CommMode::Deterministic,
        budget: None,
        timeout: None,
        seed: 1,
        backend: factory,
        request_timeout: None,
        ingest_window: None,
        actionable_margin: None,
        latent_k: 0,
        decision_tick: None,
        traces_dir: Some(dir.to_path_buf()),
        growth: Default::default(),
        case_memory: None,
        deterministic_eval: false,
    };
    let mut kept = Vec::new();
    for k in 0..3 {
        let out = eval_out(&format!("eval-keep-{k}.jsonl"));
        let r = eval::run(std::slice::from_ref(&s), &cfg, &out, |_, _| {})
            .await
            .unwrap();
        let trace = std::path::PathBuf::from(&r[0].traces[0]);
        assert!(trace.is_file());
        match k {
            0 => assert!(r[0].superseded_traces.is_none()),
            _ => {
                let old = std::path::PathBuf::from(r[0].superseded_traces.clone().unwrap());
                assert!(old.to_string_lossy().ends_with(&format!(".superseded.{k}")));
                assert!(
                    old.join(trace.file_name().unwrap()).is_file(),
                    "old trace kept"
                );
                kept.push(old);
            }
        }
    }
    assert!(
        kept.iter().all(|p| p.is_dir()),
        "both earlier runs are still there"
    );
}

/// A backend whose `ingest` calls are slow and whose decisions are fast.  Capacity planning needs
/// the two attributed separately: `backend_time_us` is decisions *plus* ingests, so a record that
/// only carries that number cannot say how much model time one decision costs.
struct SlowIngest {
    inner: DeterministicTestBackend,
    per_call: Duration,
}

#[async_trait]
impl InferenceBackend for SlowIngest {
    fn info(&self) -> &BackendInfo {
        self.inner.info()
    }
    async fn init_state(&self, a: &AgentId, e: u64) -> ModelResult<StateVersion> {
        self.inner.init_state(a, e).await
    }
    async fn ingest(&self, b: &[IngestBatch]) -> ModelResult<Vec<ModelResult<StateVersion>>> {
        tokio::time::sleep(self.per_call).await;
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
async fn a_slow_ingest_is_attributed_to_ingest_not_to_the_served_decision() {
    let per_call = Duration::from_millis(5);
    let suite = vec![scenario::random_episode(1)];
    let out = eval_out("eval-slow-ingest.jsonl");
    let factory: BackendFactory = Arc::new(move || {
        let inner = DeterministicTestBackend::default();
        Box::pin(async move {
            Ok(Arc::new(SlowIngest { inner, per_call }) as Arc<dyn InferenceBackend>)
        })
    });
    let cfg = EvalConfig {
        conditions: vec![Condition::MultiComm],
        transport: EvalTransport::Local,
        comm_mode: CommMode::Deterministic,
        budget: None,
        timeout: None,
        seed: 1,
        backend: factory,
        request_timeout: None,
        ingest_window: None,
        actionable_margin: None,
        latent_k: 0,
        decision_tick: None,
        traces_dir: None,
        growth: Default::default(),
        case_memory: None,
        deterministic_eval: false,
    };
    let records = eval::run(&suite, &cfg, &out, |_, _| {}).await.unwrap();
    let r = &records[0];
    assert!(r.backend_calls > 0 && r.ingest_calls > 0, "{r:#?}");
    assert!(
        r.ingest_time_us >= r.ingest_calls * 4_000,
        "every ingest call slept {per_call:?}: {} µs over {} calls",
        r.ingest_time_us,
        r.ingest_calls
    );
    assert!(
        r.backend_time_us >= r.ingest_time_us,
        "the total cannot be smaller than its ingest share"
    );
    let s = eval::aggregate(&records);
    let s = &s[0];
    // Deterministic decisions are microseconds, the sleeps are milliseconds: the served number
    // must stay tiny, and the episode's backend total must carry the ingest instead.
    assert!(
        s.mean_decision_served_ms < s.mean_ingest_time_ms,
        "served {:.1} ms vs ingest {:.1} ms",
        s.mean_decision_served_ms,
        s.mean_ingest_time_ms
    );
    assert!(s.mean_backend_time_ms > s.mean_ingest_time_ms);
    let md = eval::markdown(&eval::aggregate(&records), &records);
    assert!(
        md.contains("decision served ms")
            && md.contains("ingest ms")
            && md.contains("ingest calls")
    );
}
