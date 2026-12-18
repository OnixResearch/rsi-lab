//! Integration tests for `--deterministic-eval` (`SimClock` quiescence barrier, canonical
//! per-agent and multi-agent turn ordering, canonical ingest agent sorting, logical timeout
//! termination, and backwards-compatible `eval.jsonl.identity.json`).

mod common;

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use common::{TmpPath, read_events, tmp};
use parking_lot::Mutex;
use swarm_core::driver::{RunConfig, run_local};
use swarm_core::eval::{self, BackendFactory, Condition, EvalConfig, EvalTransport};
use swarm_core::events::{DecisionOutcome, RuntimeEvent};
use swarm_core::intervene::Interventions;
use swarm_core::metrics::MeasurementLabel;
use swarm_core::node::{Node, NodeConfig};
use swarm_core::policy::CommMode;
use swarm_core::protocol::*;
use swarm_core::scenario;
use swarm_model::catalog::DEFER;
use swarm_model::*;

/// Wraps `DeterministicTestBackend` with artificial wall-clock IPC delays on `ingest` and `score`
/// (optionally alternating/jittered across calls) and records every ingest batch's agent order.
struct DelayedBackend {
    inner: DeterministicTestBackend,
    ingest_delay_ms: u64,
    score_delay_ms: u64,
    jitter_ms: u64,
    call_seq: AtomicU64,
    ingest_orders: Mutex<Vec<Vec<String>>>,
}

impl DelayedBackend {
    fn new(ingest_delay_ms: u64, score_delay_ms: u64, jitter_ms: u64) -> Self {
        Self {
            inner: DeterministicTestBackend::default(),
            ingest_delay_ms,
            score_delay_ms,
            jitter_ms,
            call_seq: AtomicU64::new(0),
            ingest_orders: Mutex::new(Vec::new()),
        }
    }

    async fn sleep_ipc(&self, base_ms: u64) {
        let seq = self.call_seq.fetch_add(1, Ordering::Relaxed);
        let extra = if self.jitter_ms > 0 {
            (seq * 7) % (self.jitter_ms + 1)
        } else {
            0
        };
        let total = base_ms + extra;
        if total > 0 {
            tokio::time::sleep(Duration::from_millis(total)).await;
        }
    }
}

#[async_trait::async_trait]
impl InferenceBackend for DelayedBackend {
    fn info(&self) -> &BackendInfo {
        self.inner.info()
    }

    async fn init_state(&self, agent: &AgentId, epoch: u64) -> ModelResult<StateVersion> {
        self.inner.init_state(agent, epoch).await
    }

    async fn ingest(&self, batches: &[IngestBatch]) -> ModelResult<Vec<ModelResult<StateVersion>>> {
        self.ingest_orders
            .lock()
            .push(batches.iter().map(|b| b.agent.to_string()).collect());
        self.sleep_ipc(self.ingest_delay_ms).await;
        self.inner.ingest(batches).await
    }

    async fn snapshot(&self, agent: &AgentId) -> ModelResult<Snapshot> {
        self.inner.snapshot(agent).await
    }

    async fn release(&self, snapshot: SnapshotId) -> ModelResult<()> {
        self.inner.release(snapshot).await
    }

    async fn read(&self, snapshot: &Snapshot, question: &Question) -> ModelResult<StateRead> {
        self.inner.read(snapshot, question).await
    }

    async fn score(
        &self,
        snapshot: &Snapshot,
        request: &ScoreRequest,
    ) -> ModelResult<CandidateScores> {
        self.sleep_ipc(self.score_delay_ms).await;
        self.inner.score(snapshot, request).await
    }

    async fn checkpoint(&self, agent: &AgentId) -> ModelResult<StateCheckpoint> {
        self.inner.checkpoint(agent).await
    }

    async fn restore(&self, checkpoint: &StateCheckpoint) -> ModelResult<StateVersion> {
        self.inner.restore(checkpoint).await
    }

    async fn drop_state(&self, agent: &AgentId) -> ModelResult<()> {
        self.inner.drop_state(agent).await
    }
}

/// Backend that always scores `defer` highest so an episode tests logical-timeout termination.
struct AlwaysDeferBackend {
    inner: DeterministicTestBackend,
}

impl AlwaysDeferBackend {
    fn new() -> Self {
        Self {
            inner: DeterministicTestBackend::default(),
        }
    }
}

#[async_trait::async_trait]
impl InferenceBackend for AlwaysDeferBackend {
    fn info(&self) -> &BackendInfo {
        self.inner.info()
    }

    async fn init_state(&self, agent: &AgentId, epoch: u64) -> ModelResult<StateVersion> {
        self.inner.init_state(agent, epoch).await
    }

    async fn ingest(&self, batches: &[IngestBatch]) -> ModelResult<Vec<ModelResult<StateVersion>>> {
        self.inner.ingest(batches).await
    }

    async fn snapshot(&self, agent: &AgentId) -> ModelResult<Snapshot> {
        self.inner.snapshot(agent).await
    }

    async fn release(&self, snapshot: SnapshotId) -> ModelResult<()> {
        self.inner.release(snapshot).await
    }

    async fn read(&self, snapshot: &Snapshot, question: &Question) -> ModelResult<StateRead> {
        self.inner.read(snapshot, question).await
    }

    async fn score(
        &self,
        snapshot: &Snapshot,
        request: &ScoreRequest,
    ) -> ModelResult<CandidateScores> {
        let mut out = self.inner.score(snapshot, request).await?;
        for (i, c) in request.candidates.iter().enumerate() {
            out.scores[i].score = if c.kind == DEFER { 10.0 } else { -10.0 };
        }
        Ok(out)
    }

    async fn checkpoint(&self, agent: &AgentId) -> ModelResult<StateCheckpoint> {
        self.inner.checkpoint(agent).await
    }

    async fn restore(&self, checkpoint: &StateCheckpoint) -> ModelResult<StateVersion> {
        self.inner.restore(checkpoint).await
    }

    async fn drop_state(&self, agent: &AgentId) -> ModelResult<()> {
        self.inner.drop_state(agent).await
    }
}

type DecisionTuple = (u64, String, String, u64, String, DecisionOutcome);

fn extract_decisions(trace_path: &std::path::Path) -> Vec<DecisionTuple> {
    read_events(trace_path)
        .into_iter()
        .filter_map(|s| match s.event {
            RuntimeEvent::Decision {
                agent,
                task,
                snapshot,
                candidates,
                chosen,
                outcome,
                ..
            } => Some((
                s.t_ms,
                agent.to_string(),
                task.to_string(),
                snapshot.offset,
                candidates[chosen].kind.clone(),
                outcome,
            )),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn deterministic_eval_invariant_to_backend_ipc_delay_on_111ms_tool() {
    // Reproduces the exact B3 cooperative-4 single-agent knife-edge: 111ms simulated shard
    // latency + DocumentUpdated trigger, tested with 0ms vs 65ms backend IPC delay
    // (ingest 65ms + score 65ms = 130ms > 111ms wall clock).
    let mut solo = scenario::single_agent(&scenario::cooperative_with(4, 2026112401, true));
    for sh in &mut solo.shards {
        sh.latency_ms = 111;
    }

    let trace_fast = tmp("det-111ms-fast.jsonl");
    let trace_slow = tmp("det-111ms-slow.jsonl");

    let fast_summary = run_local(
        &solo,
        Arc::new(DelayedBackend::new(0, 0, 0)),
        RunConfig {
            trace_jsonl: Some(trace_fast.to_path_buf()),
            deterministic_eval: true,
            ..RunConfig::default()
        },
    )
    .await
    .expect("fast deterministic run");

    let slow_summary = run_local(
        &solo,
        Arc::new(DelayedBackend::new(65, 65, 0)),
        RunConfig {
            trace_jsonl: Some(trace_slow.to_path_buf()),
            deterministic_eval: true,
            ..RunConfig::default()
        },
    )
    .await
    .expect("slow deterministic run");

    assert!(fast_summary.all_correct(), "fast run should pass all tasks");
    assert!(slow_summary.all_correct(), "slow run should pass all tasks");
    assert_eq!(
        fast_summary
            .metrics
            .counters
            .get("stale_decisions")
            .copied()
            .unwrap_or(0),
        0,
        "fast deterministic run must have zero stale decisions"
    );
    assert_eq!(
        slow_summary
            .metrics
            .counters
            .get("stale_decisions")
            .copied()
            .unwrap_or(0),
        0,
        "slow deterministic run must have zero stale decisions even when IPC > 111ms tool sleep"
    );
    assert_eq!(fast_summary.tasks, slow_summary.tasks);
    assert_eq!(fast_summary.budget_used, slow_summary.budget_used);
    assert_eq!(
        fast_summary.metrics.counters.get("backend_calls"),
        slow_summary.metrics.counters.get("backend_calls")
    );
    assert_eq!(
        fast_summary.metrics.counters.get("events_ingested"),
        slow_summary.metrics.counters.get("events_ingested")
    );

    let dec_fast = extract_decisions(&trace_fast);
    let dec_slow = extract_decisions(&trace_slow);
    assert!(!dec_fast.is_empty());
    assert_eq!(
        dec_fast, dec_slow,
        "0ms vs 65ms IPC delay must produce bit-identical logical timestamps, snapshots, choices, and outcomes"
    );
}

#[tokio::test]
async fn deterministic_eval_multi_agent_and_interventions_bit_identical() {
    let base = scenario::cooperative_with(4, 2026112407, true);
    let cases = [
        ("multi-comm", Interventions::default()),
        (
            "drop",
            Interventions {
                list: vec!["drop:delegate,evidence_request:0.5".parse().unwrap()],
                seed: 42,
            },
        ),
        (
            "peer-down",
            Interventions {
                list: vec!["peer-down:a1:0..800".parse().unwrap()],
                seed: 42,
            },
        ),
        (
            "delay-queued",
            Interventions {
                list: vec!["delay:all:80".parse().unwrap()],
                seed: 42,
            },
        ),
        (
            "shuffle-window",
            Interventions {
                list: vec!["shuffle:all:60".parse().unwrap()],
                seed: 42,
            },
        ),
        (
            "shuffle-and-delay",
            Interventions {
                list: vec![
                    "shuffle:all:60".parse().unwrap(),
                    "delay:finding,evidence_response:40".parse().unwrap(),
                ],
                seed: 42,
            },
        ),
    ];

    for (label, interventions) in cases {
        let trace_a = tmp(&format!("det-multi-{label}-a.jsonl"));
        let trace_b = tmp(&format!("det-multi-{label}-b.jsonl"));

        let run_a = run_local(
            &base,
            Arc::new(DelayedBackend::new(0, 0, 0)),
            RunConfig {
                interventions: interventions.clone(),
                trace_jsonl: Some(trace_a.to_path_buf()),
                deterministic_eval: true,
                ..RunConfig::default()
            },
        )
        .await
        .expect("run A");

        let run_b = run_local(
            &base,
            Arc::new(DelayedBackend::new(4, 6, 5)),
            RunConfig {
                interventions,
                trace_jsonl: Some(trace_b.to_path_buf()),
                deterministic_eval: true,
                ..RunConfig::default()
            },
        )
        .await
        .expect("run B");

        assert!(run_a.all_correct(), "{label} run A should succeed");
        assert_eq!(run_a.tasks, run_b.tasks, "{label} task outcomes diverged");
        assert_eq!(
            run_a.budget_used, run_b.budget_used,
            "{label} budget_used diverged"
        );
        assert_eq!(
            run_a
                .metrics
                .counters
                .get("stale_decisions")
                .copied()
                .unwrap_or(0),
            0,
            "{label} run A had stale decisions"
        );
        assert_eq!(
            run_b
                .metrics
                .counters
                .get("stale_decisions")
                .copied()
                .unwrap_or(0),
            0,
            "{label} run B had stale decisions"
        );
        assert_eq!(
            extract_decisions(&trace_a),
            extract_decisions(&trace_b),
            "{label} decision traces diverged under jittered IPC delay"
        );
    }
}

#[tokio::test]
async fn deterministic_eval_infinite_defer_terminates_at_logical_timeout() {
    let mut s = scenario::single_agent(&scenario::cooperative(3, 2026112411));
    // Give the shard a 60s simulated latency so once search_local starts, DEFER is repeatedly
    // offered and picked with exponential backoff timers until hitting the 2s logical timeout.
    for sh in &mut s.shards {
        sh.latency_ms = 60_000;
    }
    let wall_start = Instant::now();
    let summary = run_local(
        &s,
        Arc::new(AlwaysDeferBackend::new()),
        RunConfig {
            timeout: Some(Duration::from_millis(2_000)),
            deterministic_eval: true,
            ..RunConfig::default()
        },
    )
    .await
    .expect("logical timeout run should terminate cleanly");
    assert!(summary.timed_out, "infinite defer must hit logical timeout");
    assert!(
        wall_start.elapsed() < Duration::from_secs(2),
        "logical timeout should advance virtually without hanging wall clock (took {:?})",
        wall_start.elapsed()
    );
}

#[tokio::test]
async fn run_ingest_sorts_agent_ids_canonically() {
    let backend = Arc::new(DelayedBackend::new(0, 0, 0));
    for aid in ["z_agent", "m_agent", "a_agent"] {
        backend.init_state(&AgentId::new(aid), 0).await.unwrap();
    }
    let mut cfg = NodeConfig::local(
        "sort-check",
        MeasurementLabel {
            transport: swarm_core::metrics::TransportLabel::LocalProcess,
            backend: BackendKind::DeterministicTest,
        },
    );
    // Give the batcher a short window so all 3 concurrent requests coalesce into one run_ingest call.
    cfg.ingest_window = Duration::from_millis(30);
    let node = Node::spawn(cfg, backend.clone()).unwrap();

    let ev = |offset| IngestEvent {
        offset,
        kind: "test".into(),
        text: "hello".into(),
        latent: None,
    };
    let (r_z, r_m, r_a) = tokio::join!(
        node.ingest(IngestBatch {
            agent: AgentId::new("z_agent"),
            events: vec![ev(0)],
        }),
        node.ingest(IngestBatch {
            agent: AgentId::new("m_agent"),
            events: vec![ev(0)],
        }),
        node.ingest(IngestBatch {
            agent: AgentId::new("a_agent"),
            events: vec![ev(0)],
        }),
    );
    assert!(r_z.1.is_ok());
    assert!(r_m.1.is_ok());
    assert!(r_a.1.is_ok());
    node.stop().await;

    let orders = backend.ingest_orders.lock().clone();
    assert!(!orders.is_empty());
    for batch_order in &orders {
        let mut sorted = batch_order.clone();
        sorted.sort();
        assert_eq!(
            batch_order, &sorted,
            "run_ingest must send batches sorted canonically by agent ID"
        );
    }
}

#[tokio::test]
async fn eval_identity_records_deterministic_eval_only_when_enabled() {
    let suite = vec![scenario::single_agent(&scenario::cooperative(
        3, 2026112413,
    ))];
    let factory: BackendFactory = Arc::new(|| {
        Box::pin(async {
            Ok(Arc::new(DeterministicTestBackend::default()) as Arc<dyn InferenceBackend>)
        })
    });

    let out_default: TmpPath = tmp("eval-id-default.jsonl");
    let id_default = eval::identity_path(&out_default);
    let _ = std::fs::remove_file(&id_default);
    eval::run(
        &suite,
        &EvalConfig {
            conditions: vec![Condition::SingleAgent],
            transport: EvalTransport::Local,
            comm_mode: CommMode::Deterministic,
            budget: None,
            timeout: None,
            seed: 1,
            backend: factory.clone(),
            request_timeout: None,
            ingest_window: None,
            actionable_margin: None,
            latent_k: 0,
            decision_tick: None,
            traces_dir: None,
            growth: Default::default(),
            case_memory: None,
            deterministic_eval: false,
        },
        &out_default,
        |_, _| {},
    )
    .await
    .unwrap();
    let v_default: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&id_default).unwrap()).unwrap();
    assert!(
        v_default.get("deterministic_eval").is_none(),
        "default eval identity must omit deterministic_eval for backwards compatibility"
    );
    let _ = std::fs::remove_file(&id_default);

    let out_det: TmpPath = tmp("eval-id-det.jsonl");
    let id_det = eval::identity_path(&out_det);
    let _ = std::fs::remove_file(&id_det);
    eval::run(
        &suite,
        &EvalConfig {
            conditions: vec![Condition::SingleAgent],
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
            deterministic_eval: true,
        },
        &out_det,
        |_, _| {},
    )
    .await
    .unwrap();
    let v_det: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&id_det).unwrap()).unwrap();
    assert_eq!(
        v_det.get("deterministic_eval").and_then(|v| v.as_bool()),
        Some(true),
        "deterministic eval identity must record deterministic_eval: true"
    );
    let _ = std::fs::remove_file(&id_det);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn deterministic_eval_multithread_delay_and_shuffle_no_deadlock_or_job_race() {
    // Regression test on a 4-worker multi-threaded Tokio runtime for:
    // 1. Per-recipient OutboundWorkerState: >=2 concurrent replies queued to `a0` under `delay`
    //    and `shuffle` must never deadlock SimClock and must stay bit-identical under jitter.
    // 2. Deterministic job completion channel (`det_job_rx`): completed ToolDone/Fetched jobs
    //    must never race JoinSet across worker threads.
    let base = scenario::cooperative_with(4, 2026112419, true);
    let interventions = Interventions {
        list: vec![
            "shuffle:all:60".parse().unwrap(),
            "delay:all:80".parse().unwrap(),
        ],
        seed: 77,
    };

    let mut reference_trace = None;
    let wall_start = Instant::now();
    for iter in 0..4u64 {
        let trace = tmp(&format!("det-mt-shuffle-delay-{iter}.jsonl"));
        let delay = if iter % 2 == 0 { 0 } else { 3 };
        let jitter = if iter % 2 == 0 { 0 } else { 4 };
        let summary = run_local(
            &base,
            Arc::new(DelayedBackend::new(delay, delay, jitter)),
            RunConfig {
                interventions: interventions.clone(),
                trace_jsonl: Some(trace.to_path_buf()),
                deterministic_eval: true,
                ..RunConfig::default()
            },
        )
        .await
        .expect("multithread deterministic run");

        assert!(summary.all_correct(), "iter {iter} should solve all tasks");
        assert_eq!(
            summary
                .metrics
                .counters
                .get("stale_decisions")
                .copied()
                .unwrap_or(0),
            0,
            "iter {iter} must have zero stale decisions"
        );
        assert!(
            summary
                .metrics
                .counters
                .get("intervention_delayed")
                .copied()
                .unwrap_or(0)
                > 0,
            "delay intervention must actually exercise queued outbound sleep"
        );
        assert!(
            summary
                .metrics
                .counters
                .get("intervention_reordered")
                .copied()
                .unwrap_or(0)
                > 0,
            "shuffle intervention must actually reorder >=2 concurrent messages in window"
        );

        let dec = extract_decisions(&trace);
        if let Some(ref_dec) = &reference_trace {
            assert_eq!(
                &dec, ref_dec,
                "iter {iter} diverged under multi-threaded Tokio + shuffle + delay + jitter"
            );
        } else {
            reference_trace = Some(dec);
        }
    }
    assert!(
        wall_start.elapsed() < Duration::from_secs(10),
        "4 runs with 60ms shuffle + 80ms delay should advance virtually without deadlocking"
    );
}

#[tokio::test]
async fn production_mode_111ms_tool_no_speculative_stale_drop_under_scoring_delay() {
    // Reproduces the exact Wave B production-mode knife-edge race (WITHOUT --deterministic-eval):
    // a single-agent task with 111ms shard latency where ingest (50ms) + score (50ms vs 65ms,
    // +15ms shift) straddles the 111ms local tool completion window. Production mode must not
    // fire a speculative re-decision on the task while its own local tool is in-flight and drop
    // it as STALE when ToolDone resolves an earlier fact.
    let mut solo = scenario::single_agent(&scenario::cooperative_with(4, 2026112401, true));
    for sh in &mut solo.shards {
        sh.latency_ms = 111;
    }

    let trace_fast = tmp("prod-111ms-fast.jsonl");
    let trace_slow = tmp("prod-111ms-slow.jsonl");

    let fast = run_local(
        &solo,
        Arc::new(DelayedBackend::new(50, 50, 0)),
        RunConfig {
            trace_jsonl: Some(trace_fast.to_path_buf()),
            deterministic_eval: false,
            ..RunConfig::default()
        },
    )
    .await
    .expect("fast production run");

    let slow = run_local(
        &solo,
        Arc::new(DelayedBackend::new(50, 65, 0)),
        RunConfig {
            trace_jsonl: Some(trace_slow.to_path_buf()),
            deterministic_eval: false,
            ..RunConfig::default()
        },
    )
    .await
    .expect("slow production run");

    assert!(fast.all_correct(), "fast production run should succeed");
    assert!(slow.all_correct(), "slow production run should succeed");
    assert_eq!(
        fast.metrics
            .counters
            .get("stale_decisions")
            .copied()
            .unwrap_or(0),
        0,
        "fast production run must have zero speculative stale drops"
    );
    assert_eq!(
        slow.metrics
            .counters
            .get("stale_decisions")
            .copied()
            .unwrap_or(0),
        0,
        "slow (+15ms) production run must have zero speculative stale drops on 111ms tool"
    );
    let strip_t = |v: Vec<DecisionTuple>| -> Vec<(String, String, u64, String, DecisionOutcome)> {
        v.into_iter()
            .map(|(_, a, t, off, k, o)| (a, t, off, k, o))
            .collect()
    };
    assert_eq!(
        strip_t(extract_decisions(&trace_fast)),
        strip_t(extract_decisions(&trace_slow)),
        "production-mode single-agent decision sequence must not diverge under +15ms scoring delay"
    );
}
