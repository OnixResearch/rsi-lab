//! The `finite` gate in `DecisionPolicy::decide`: a backend that returns a non-finite score must be
//! refused with `ModelError::Backend`, never scored into an argmax. The predicate itself is pinned by
//! `policy::decision::finite_score_tests`; this test pins the **call site** (ledger
//! `finite-guard-call-site`), which a removed guard would otherwise leave green.

use std::sync::Arc;

use async_trait::async_trait;
use swarm_core::policy::DecisionPolicy;
use swarm_core::policy::communication::{CommMode, CommunicationPolicy};
use swarm_core::protocol::{Actor, AgentDescriptor, FactRequest, NodeId, TaskId};
use swarm_core::task::{FactSpec, Task, TaskOrigin};
use swarm_model::deterministic::DeterministicTestBackend;
use swarm_model::{
    AgentId, BackendInfo, CandidateScores, InferenceBackend, IngestBatch, ModelError, ModelResult,
    Question, ScoreRequest, Snapshot, SnapshotId, StateCheckpoint, StateRead, StateVersion,
};

/// Delegates everything to the deterministic backend except `score`, which returns a NaN score for
/// the first candidate - exactly the shape a broken model head would produce.
struct NanScored(DeterministicTestBackend);

#[async_trait]
impl InferenceBackend for NanScored {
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
        if let Some(first) = scores.scores.first_mut() {
            first.score = f32::NAN;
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

#[tokio::test]
async fn a_non_finite_score_is_refused_at_the_call_site() {
    let me = AgentId::new("a0");
    let backend = NanScored(DeterministicTestBackend::default());
    let version = backend.init_state(&me, 0).await.expect("state");
    assert_eq!(version.offset, 0);
    let snapshot = backend.snapshot(&me).await.expect("snapshot");
    let task = Task::new(
        TaskId::new("root"),
        TaskOrigin::Root,
        "find the orbit".into(),
        "{orbit}".into(),
        vec![FactSpec {
            request: FactRequest {
                key: "orbit".into(),
                topic: "orbit".into(),
                query: "orbit".into(),
                needs: Vec::new(),
            },
            max_sources: 1,
        }],
        2,
    );
    let view = swarm_core::policy::AgentView::worker(me.clone(), Vec::new(), false, Vec::new());
    let err = DecisionPolicy::default()
        .decide(&backend, &snapshot, &task, &view)
        .await
        .expect_err("a NaN score must be refused, not scored");
    match err {
        ModelError::Backend(reason) => assert!(
            reason.contains("non-finite"),
            "wrong refusal reason: {reason}"
        ),
        other => panic!("expected ModelError::Backend, got {other:?}"),
    }
    let _ = Arc::new(());
}

/// A backend whose learned communication heads answer with a NaN send gate.
struct NanComm(DeterministicTestBackend);

#[async_trait]
impl InferenceBackend for NanComm {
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
    async fn score_communication(
        &self,
        s: &Snapshot,
        r: &swarm_model::CommRequest,
    ) -> ModelResult<swarm_model::CommScores> {
        let mut scores = self.0.score_communication(s, r).await?;
        scores.send_gate[0].score = f32::NAN;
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

/// The learned communication path has its own four-field `finite` check; a NaN there must be refused
/// before the send gate turns into "do send" (NaN compares false everywhere).
#[tokio::test]
async fn a_non_finite_communication_scores_are_refused() {
    let me = AgentId::new("a0");
    let peer = AgentId::new("a1");
    let backend = NanComm(DeterministicTestBackend::default());
    backend.init_state(&me, 0).await.expect("state");
    let snapshot = backend.snapshot(&me).await.expect("snapshot");
    let task = Task::new(
        TaskId::new("root"),
        TaskOrigin::Root,
        "find the orbit".into(),
        "{orbit}".into(),
        vec![FactSpec {
            request: FactRequest {
                key: "orbit".into(),
                topic: "orbit".into(),
                query: "orbit".into(),
                needs: Vec::new(),
            },
            max_sources: 2,
        }],
        2,
    );
    let peers = vec![AgentDescriptor {
        agent: peer,
        node: NodeId([3; 32]),
        role: "orbital analyst".into(),
        actor: Actor::Worker,
        supervisor: None,
        responsibilities: vec!["orbit".into()],
        holdings: Vec::new(),
        available: true,
        load: 0,
    }];
    let view = swarm_core::policy::AgentView::worker(me.clone(), Vec::new(), false, peers);
    let policy = DecisionPolicy {
        comm: CommunicationPolicy {
            mode: CommMode::Learned,
            ..Default::default()
        },
        ..Default::default()
    };
    let err = policy
        .decide(&backend, &snapshot, &task, &view)
        .await
        .expect_err("a NaN communication score must be refused");
    match err {
        ModelError::Backend(reason) => assert!(
            reason.contains("non-finite communication"),
            "wrong refusal reason: {reason}"
        ),
        other => panic!("expected ModelError::Backend, got {other:?}"),
    }
}
