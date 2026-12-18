//! The question-only read is skipped when the backend generates no summary for it.
//!
//! `decide` puts the read's `summary` into the packet's memory fact (truncated to 256 bytes) and
//! uses nothing else from the read.  A backend that generates no summary tokens returns an empty
//! one, so the read is a full model stream for an empty string - the ledger item
//! `decision-read-duplication`.  These tests pin both halves of that: no summary tokens means no
//! read and an empty memory fact, and a nonzero count still buys the read and puts its summary in
//! the packet.

use std::sync::atomic::{AtomicUsize, Ordering};

use swarm_core::policy::{AgentView, DecisionPolicy};
use swarm_core::scenario;
use swarm_core::task::{Task, TaskOrigin};
use swarm_model::async_trait;
use swarm_model::catalog;
use swarm_model::*;

/// Delegates to the deterministic backend, counts question reads, and reports whatever
/// `read_summary_tokens` the test asks for.
struct CountingReads {
    inner: DeterministicTestBackend,
    reads: AtomicUsize,
    info: BackendInfo,
}

impl CountingReads {
    async fn new(read_summary_tokens: u32) -> Self {
        let inner = DeterministicTestBackend::default();
        let mut info = inner.info().clone();
        info.read_summary_tokens = read_summary_tokens;
        Self {
            inner,
            reads: AtomicUsize::new(0),
            info,
        }
    }
    fn reads(&self) -> usize {
        self.reads.load(Ordering::Relaxed)
    }
}

#[async_trait]
impl InferenceBackend for CountingReads {
    fn info(&self) -> &BackendInfo {
        &self.info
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
        self.reads.fetch_add(1, Ordering::Relaxed);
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

async fn one_decision(read_summary_tokens: u32) -> (usize, String) {
    let backend = CountingReads::new(read_summary_tokens).await;
    let me = AgentId::new("a0");
    backend.init_state(&me, 0).await.unwrap();
    // the deterministic read summary counts the question tokens this state has seen, so give it
    // one: an empty state summarizes to the empty string for any backend
    let spec = scenario::cooperative(3, 1).tasks[0].spec();
    backend
        .ingest(&[IngestBatch {
            agent: me.clone(),
            events: vec![IngestEvent {
                offset: 0,
                kind: "obs".into(),
                text: spec.question.clone(),
                latent: None,
            }],
        }])
        .await
        .unwrap();
    let snap = backend.snapshot(&me).await.unwrap();
    let task = Task::new(
        spec.id,
        TaskOrigin::Root,
        spec.question,
        spec.answer_template,
        spec.facts,
        2,
    );
    let view = AgentView::worker(me, vec![], false, vec![]);
    let decision = DecisionPolicy::default()
        .decide(&backend, &snap, &task, &view)
        .await
        .unwrap();
    assert_eq!(decision.candidates.len(), decision.scores.len());
    let memory = decision
        .packet
        .facts
        .iter()
        .find(|f| f.key == catalog::PACKET_MEMORY)
        .expect("the packet always carries its memory fact")
        .value
        .clone();
    (backend.reads(), memory)
}

#[tokio::test]
async fn a_backend_with_no_summary_tokens_costs_no_read_and_puts_an_empty_memory_fact() {
    let (reads, memory) = one_decision(0).await;
    assert_eq!(reads, 0, "the question-only read must not stream the model");
    assert_eq!(memory, "");
}

#[tokio::test]
async fn a_summary_backend_still_reads_and_places_its_summary_in_the_packet() {
    let (reads, memory) = one_decision(3).await;
    assert_eq!(reads, 1, "one question read per decision");
    assert!(
        !memory.is_empty(),
        "the deterministic read summary should reach the packet"
    );
    assert!(memory.len() <= 256);
}
