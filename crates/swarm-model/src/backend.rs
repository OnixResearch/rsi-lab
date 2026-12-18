//! The inference abstraction every backend implements.

use async_trait::async_trait;

use crate::types::*;

#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum ModelError {
    #[error("no recurrent state for agent {0}")]
    UnknownAgent(AgentId),
    #[error("unknown or released snapshot {0:?}")]
    UnknownSnapshot(SnapshotId),
    #[error("event offset gap for {agent}: expected {expected}, got {got}")]
    OffsetGap {
        agent: AgentId,
        expected: u64,
        got: u64,
    },
    #[error("revision mismatch: backend has {expected:?}, checkpoint has {found:?}")]
    RevisionMismatch {
        expected: Box<Revisions>,
        found: Box<Revisions>,
    },
    #[error("backend kind mismatch: backend is {expected}, checkpoint is {found}")]
    KindMismatch {
        expected: BackendKind,
        found: BackendKind,
    },
    #[error("{what} exceeds limit: {actual} > {limit}")]
    LimitExceeded {
        what: &'static str,
        limit: usize,
        actual: usize,
    },
    #[error("operation not supported by this backend: {0}")]
    Unsupported(&'static str),
    #[error("corrupt checkpoint: {0}")]
    CorruptCheckpoint(String),
    #[error("backend failure: {0}")]
    Backend(String),
    #[error("invalid model request: {0}")]
    InvalidRequest(String),
    #[error("attested decision identity failed: {0}")]
    Attestation(String),
    #[error("decision service unavailable or invalid: {0}")]
    DecisionService(String),
    /// The backend is gone for good (e.g. the adapter process closed its connection). Not
    /// transient: the runtime stops using the backend and fails the run with this reason.
    #[error("backend connection lost: {0}")]
    ConnectionLost(String),
}

impl ModelError {
    /// True for errors after which no further call to the backend can succeed.
    pub fn is_fatal(&self) -> bool {
        matches!(
            self,
            ModelError::ConnectionLost(_) | ModelError::Attestation(_)
        )
    }
}

pub type ModelResult<T> = Result<T, ModelError>;

/// Inference backend shared by all agents of a node. Each agent has private recurrent
/// state keyed by [`AgentId`]; nothing in this trait lets one agent's events reach
/// another agent's state.
///
/// Contract:
/// - `ingest` appends events to live states. Events of one agent must be contiguous
///   (`event.offset == current offset`); batches may mix agents so a backend can run them
///   as one forward pass.
/// - `snapshot` copies a live state; `read`/`score`/`generate` operate on snapshots only
///   and never mutate live state. Snapshots stay valid until `release`, regardless of later
///   ingestion.
/// - Scores are candidate-relative (softmax over the supplied set), not calibrated
///   probabilities of success.
/// - `checkpoint`/`restore` carry revisions + offset; `restore` must refuse a checkpoint
///   whose kind or revisions differ (`KindMismatch`/`RevisionMismatch`).
#[async_trait]
pub trait InferenceBackend: Send + Sync + 'static {
    fn info(&self) -> &BackendInfo;

    /// Stable model and scoring identity for evaluation resumes. Adapter backends include
    /// score-time modifiers beyond `BackendInfo::revisions` (fusion, liveness, djev).
    /// Custom backends default to their complete reported info.
    fn model_provenance(&self) -> serde_json::Value {
        serde_json::to_value(self.info()).expect("backend info is JSON-serializable")
    }

    /// Creates (or resets) the live state of `agent` to the empty state at `epoch`, offset 0.
    async fn init_state(&self, agent: &AgentId, epoch: u64) -> ModelResult<StateVersion>;

    /// Creates (or resets) the live state of `agent` at `epoch` with an optional topology role
    /// for role-state tuning (issue #143 / #28). Backends without role-state support fall back
    /// to [`Self::init_state`].
    async fn init_state_with_role(
        &self,
        agent: &AgentId,
        epoch: u64,
        role: Option<&str>,
    ) -> ModelResult<StateVersion> {
        let _ = role;
        self.init_state(agent, epoch).await
    }

    /// Appends events; one result per batch, in order.
    async fn ingest(&self, batches: &[IngestBatch]) -> ModelResult<Vec<ModelResult<StateVersion>>>;

    /// Copies the current live state of `agent`.
    async fn snapshot(&self, agent: &AgentId) -> ModelResult<Snapshot>;

    async fn release(&self, snapshot: SnapshotId) -> ModelResult<()>;

    /// Question-conditioned read of a snapshot.
    async fn read(&self, snapshot: &Snapshot, question: &Question) -> ModelResult<StateRead>;

    /// Scores explicit candidates against a snapshot and a bounded decision packet.
    async fn score(
        &self,
        snapshot: &Snapshot,
        request: &ScoreRequest,
    ) -> ModelResult<CandidateScores>;

    /// Composes `k` input-embedding-space vectors from a decision snapshot and packet.
    /// Raw recurrent states are never exposed or transmitted. Default: unsupported.
    async fn compose_latent(
        &self,
        _snapshot: &Snapshot,
        _packet: &DecisionPacket,
        _k: u32,
    ) -> ModelResult<LatentVectors> {
        Err(ModelError::Unsupported("compose_latent"))
    }

    async fn checkpoint(&self, agent: &AgentId) -> ModelResult<StateCheckpoint>;

    /// Gives `child` the *same* recurrent state as `source` without copying it: the sharing
    /// primitive for a clone that continues from its parent's prefix. An implementation that
    /// cannot share states refuses with `Unsupported`, and the runtime falls back to
    /// `checkpoint` + `restore` (which serialises the whole state). Sharing is safe because
    /// `ingest` is functional: it returns new tensors, so neither agent can see the other's
    /// later events. Default: not supported.
    async fn fork_state(&self, _source: &AgentId, _child: &AgentId) -> ModelResult<()> {
        Err(ModelError::Unsupported("fork_state"))
    }

    /// Replaces the live state of `checkpoint.agent`; returns the restored version.
    async fn restore(&self, checkpoint: &StateCheckpoint) -> ModelResult<StateVersion>;

    async fn drop_state(&self, agent: &AgentId) -> ModelResult<()>;

    /// Digest of one agent's live recurrent state (equal digests = identical states), when
    /// the backend can compute one. Used to verify clone forks; default: not available.
    async fn state_digest(&self, _agent: &AgentId) -> ModelResult<Option<String>> {
        Ok(None)
    }

    /// Optional learned communication scoring (send gate, message type, recipients,
    /// payload items) on a snapshot. Used only with the `learned` communication policy,
    /// which fails loudly when this returns `Unsupported`.
    async fn score_communication(
        &self,
        _snapshot: &Snapshot,
        _request: &CommRequest,
    ) -> ModelResult<CommScores> {
        Err(ModelError::Unsupported("score_communication"))
    }

    /// Plan parameters a trained communication-head checkpoint was trained with (the
    /// runtime verifies its own policy uses the same). `None` = not reported / no trained
    /// heads (e.g. rule-table stand-ins).
    fn comm_head_params(&self) -> Option<CommHeadParams> {
        None
    }

    /// Optional free-text message generation.
    async fn generate(
        &self,
        _snapshot: &Snapshot,
        _request: &GenerateRequest,
    ) -> ModelResult<GeneratedMessage> {
        Err(ModelError::Unsupported("generate"))
    }
}

/// Shared checks backends should apply in `restore`.
pub fn check_checkpoint_compat(
    info: &BackendInfo,
    checkpoint: &StateCheckpoint,
) -> ModelResult<()> {
    if checkpoint.kind != info.kind {
        return Err(ModelError::KindMismatch {
            expected: info.kind,
            found: checkpoint.kind,
        });
    }
    if checkpoint.revisions != info.revisions {
        return Err(ModelError::RevisionMismatch {
            expected: Box::new(info.revisions.clone()),
            found: Box::new(checkpoint.revisions.clone()),
        });
    }
    Ok(())
}
