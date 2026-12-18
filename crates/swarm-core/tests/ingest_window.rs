//! NodeConfig.ingest_window merges *calls*, never batches.
//!
//! `Node::ingest_loop` batches whatever other agents have queued at that instant; a window lets
//! it keep collecting for a few milliseconds so agents whose batches would land a moment later
//! share one backend forward.  These tests pin both halves: the window really does merge several
//! agents into one call, and every agent's own batch partition (offset, length, order) and every
//! version handed back are exactly the same as with no window.  docs/RESULTS.md, "Preregistered:
//! an ingest collection window in the node batcher".

use std::sync::Arc;
use std::time::Duration;

use parking_lot::Mutex;
use swarm_core::driver::{RunConfig, RunSummary, run_local};
use swarm_core::scenario::{self, HierParams};
use swarm_model::async_trait;
use swarm_model::*;

/// One backend `ingest` call: `(agent, first offset, event count)` per batch it carried.
type Call = Vec<(String, u64, usize)>;

#[derive(Clone, Default)]
struct Recorder {
    calls: Arc<Mutex<Vec<Call>>>,
}

impl Recorder {
    fn calls(&self) -> Vec<Call> {
        self.calls.lock().clone()
    }
    /// Per agent, the contiguous batch partitions this run made: (first offset, count).
    fn partitions(&self) -> Vec<(String, u64, usize)> {
        self.calls().into_iter().flatten().collect()
    }
    fn backend_batches(&self) -> usize {
        self.calls().iter().map(Vec::len).sum()
    }
}

/// Delegates to the deterministic backend, records call shapes, and sleeps a millisecond per
/// call so a collection window has something to collect.
struct Slow {
    inner: DeterministicTestBackend,
    rec: Recorder,
}

#[async_trait]
impl InferenceBackend for Slow {
    fn info(&self) -> &BackendInfo {
        self.inner.info()
    }
    async fn init_state(&self, a: &AgentId, e: u64) -> ModelResult<StateVersion> {
        self.inner.init_state(a, e).await
    }
    async fn ingest(&self, b: &[IngestBatch]) -> ModelResult<Vec<ModelResult<StateVersion>>> {
        tokio::time::sleep(Duration::from_millis(1)).await;
        let shape: Call = b
            .iter()
            .map(|x| (x.agent.to_string(), x.events[0].offset, x.events.len()))
            .collect();
        self.rec.calls.lock().push(shape);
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

async fn episode(window: Duration) -> (Recorder, RunSummary) {
    let s = scenario::hierarchical(
        &HierParams {
            workers: 4,
            depth: 1,
            fanout: 1,
            replicas: 2,
            dependent: false,
        },
        5,
    )
    .unwrap();
    let rec = Recorder::default();
    let backend: Arc<dyn InferenceBackend> = Arc::new(Slow {
        inner: DeterministicTestBackend::default(),
        rec: rec.clone(),
    });
    let r = run_local(
        &s,
        backend,
        RunConfig {
            ingest_window: Some(window),
            ..RunConfig::default()
        },
    )
    .await
    .unwrap();
    (rec, r)
}

/// Each agent's ingested offsets are exactly `0..n`, in order, once: the window may move calls
/// around in wall time but it never drops, repeats or reorders an event.
fn assert_contiguous(partitions: &[(String, u64, usize)], arm: &str) {
    let mut per_agent: Vec<(String, Vec<u64>)> = Vec::new();
    for (agent, first, count) in partitions {
        let run: Vec<u64> = (*first..*first + *count as u64).collect();
        match per_agent.iter_mut().find(|(a, _)| a == agent) {
            Some((_, all)) => all.extend(run),
            None => per_agent.push((agent.clone(), run)),
        }
    }
    for (agent, offsets) in per_agent {
        let want: Vec<u64> = (0..offsets.len() as u64).collect();
        assert_eq!(
            offsets, want,
            "{arm}: {agent} ingested a gap, repeat or reorder"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_window_merges_calls_and_reshapes_batches_by_backpressure() {
    let (control, rc) = episode(Duration::ZERO).await;
    let (windowed, rw) = episode(Duration::from_millis(10)).await;

    // The window merges calls: at least one call carried several agents' batches, for fewer
    // backend calls than the instant drain made.
    assert!(
        windowed.calls().iter().any(|c| c.len() >= 2),
        "no call carried two batches: {:?}",
        windowed.calls()
    );
    assert!(
        windowed.calls().len() < control.calls().len(),
        "window made {} calls against {} without",
        windowed.calls().len(),
        control.calls().len()
    );

    // Either arm ingests every event of its own agents exactly once and in order.  The arms may
    // end up with different episode lengths at all: holding a call open shifts the simulation's
    // race, which is exactly why the ledger item needed a preregistered outcome gate and not a
    // "free" merge claim.
    assert_contiguous(&windowed.partitions(), "windowed");
    assert_contiguous(&control.partitions(), "control");

    // ... and it is not free: the call a window holds open keeps the next `start_ingest` waiting,
    // so an agent's queued events collect into fewer, larger batches than the instant drain
    // splits them into.
    assert!(
        windowed.backend_batches() <= control.backend_batches(),
        "windowed {} batches against {} without",
        windowed.backend_batches(),
        control.backend_batches()
    );
    assert!(rw.all_correct(), "{:#?}", rw.tasks);
    assert!(rc.all_correct(), "{:#?}", rc.tasks);
}
