//! Data types exchanged between the runtime and an inference backend.

use std::collections::BTreeMap;
use std::fmt;
use std::time::Duration;

use serde::{Deserialize, Serialize};

/// Logical agent identity. Shared by the runtime protocol and the backend (which keys
/// private recurrent state by agent).
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(transparent)]
pub struct AgentId(pub String);

impl AgentId {
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for AgentId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// Which inference backend produced a result. Always surfaced in logs, metrics and CLI output.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BackendKind {
    /// Real RWKV + released CLM-v0.1-8B (Qwen3 encoder) behind the Python model adapter.
    Reference,
    /// RWKV state -> trained projection into CLM's action space, cached action embeddings.
    Hybrid,
    /// Pinned native G1j state/read with attested Clef joint-head choices.
    NativeG1jClef,
    /// No ML. Rule-based scores over a hash-chain "state"; for runtime/transport tests only.
    DeterministicTest,
}

impl BackendKind {
    pub fn label(self) -> &'static str {
        match self {
            BackendKind::Reference => "reference",
            BackendKind::Hybrid => "hybrid",
            BackendKind::NativeG1jClef => "native-g1j-clef",
            BackendKind::DeterministicTest => "deterministic-test",
        }
    }
}

impl fmt::Display for BackendKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.label())
    }
}

/// Revisions that make recurrent states, heads and cached embeddings comparable.
/// A checkpoint or cache entry is only valid for exactly matching revisions.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Revisions {
    pub model: String,
    pub tokenizer: String,
    pub encoder: String,
    pub head: String,
    /// Only the hybrid backend has a trained RWKV->CLM projection.
    pub projection: Option<String>,
}

/// Size limits the backend enforces; the runtime keeps its packets within them.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContextLimits {
    /// Max bytes of text per ingested event.
    pub max_event_bytes: usize,
    /// Max bytes of a rendered decision packet (question + facts + evidence).
    pub max_packet_bytes: usize,
    /// Max candidates per scoring request.
    pub max_candidates: usize,
    /// Max events per `ingest` call (summed over agents).
    pub max_ingest_events: usize,
    /// Optional aggregate rendered-text budget for one `ingest` call, across agents.
    /// This is independent of both the per-event and event-count bounds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_ingest_text_bytes: Option<usize>,
}

/// Plan parameters of a trained communication-head checkpoint (see
/// `InferenceBackend::comm_head_params`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CommHeadParams {
    pub hedge_margin: f32,
    pub payload_threshold: f32,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackendInfo {
    pub kind: BackendKind,
    pub revisions: Revisions,
    /// Shape of one agent's recurrent state (backend-defined, informational).
    pub state_dims: Vec<u32>,
    /// Dimension of candidate-action embeddings, when the backend uses them.
    pub action_embedding_dim: Option<u32>,
    pub limits: ContextLimits,
    /// Greedy summary tokens the backend generates for a question-only read; 0 means the read's
    /// summary is always empty, so a caller that only needs the summary can skip the read
    /// (ledger item `decision-read-duplication`).
    #[serde(default)]
    pub read_summary_tokens: u32,
    /// Optional input-embedding latent channel supported by this backend.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latent: Option<LatentSupport>,
    /// Human-readable description of what the scores mean for this backend.
    pub scoring_note: String,
}

/// Wire and backend latent storage dtype. Stage 1 composition currently uses bf16.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum LatentDtype {
    #[serde(rename = "f16")]
    F16,
    #[serde(rename = "bf16")]
    BF16,
    #[serde(rename = "f32")]
    F32,
}

impl LatentDtype {
    pub const fn size(self) -> usize {
        match self {
            Self::F16 | Self::BF16 => 2,
            Self::F32 => 4,
        }
    }
}

/// Backend capability for composing and ingesting input-embedding-space latent vectors.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LatentSupport {
    pub revision: String,
    pub dim: u32,
    pub dtype: LatentDtype,
    pub max_k: u32,
}

impl BackendInfo {
    /// Estimated bytes of one agent's recurrent state: the product of `state_dims` at
    /// 4 bytes per element (the growth memory budget counts agents by it). Saturates at
    /// `u64::MAX` (which no budget admits) instead of overflowing; use
    /// [`BackendInfo::checked_state_bytes_per_agent`] where an overflow must be refused.
    pub fn state_bytes_per_agent(&self) -> u64 {
        self.checked_state_bytes_per_agent().unwrap_or(u64::MAX)
    }

    /// [`BackendInfo::state_bytes_per_agent`] with every multiplication checked: `state_dims`
    /// may come from untrusted wire metadata (the Python adapter's `info`), so a product
    /// that does not fit in `u64` is an error, never a panic or a silent wrap.
    pub fn checked_state_bytes_per_agent(&self) -> Result<u64, StateBytesOverflow> {
        checked_state_bytes(&self.state_dims)
    }
}

/// Bytes of a recurrent state of shape `state_dims` at 4 bytes per element, with every
/// multiplication checked.
pub fn checked_state_bytes(state_dims: &[u32]) -> Result<u64, StateBytesOverflow> {
    state_dims
        .iter()
        .try_fold(4u64, |acc, d| acc.checked_mul(u64::from(*d)))
        .ok_or_else(|| StateBytesOverflow(state_dims.to_vec()))
}

/// `state_dims` whose byte size does not fit in `u64`.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("state_dims {0:?} overflow u64 bytes per agent")]
pub struct StateBytesOverflow(pub Vec<u32>);

/// Upper bound accepted for a wire-reported duration (one day): larger values are refused
/// rather than risking `Duration` overflow.
pub const MAX_WIRE_DURATION_SECS: f64 = 86_400.0;

/// Converts seconds from an untrusted float into a [`Duration`] without ever panicking:
/// `None` for NaN, infinities, negative values and anything above
/// [`MAX_WIRE_DURATION_SECS`] (`Duration::from_secs_f64` panics on the first three).
pub fn checked_duration_secs(secs: f64) -> Option<Duration> {
    if !secs.is_finite() || secs < 0.0 || secs > MAX_WIRE_DURATION_SECS {
        return None;
    }
    Duration::try_from_secs_f64(secs).ok()
}

/// [`checked_duration_secs`] for a value in milliseconds (`djev_ms`, `fusion.ms`).
pub fn checked_duration_ms(ms: f64) -> Option<Duration> {
    if !ms.is_finite() {
        return None;
    }
    checked_duration_secs(ms / 1000.0)
}

/// Version of one agent's live recurrent state: `offset` = number of events ingested.
/// `epoch` changes only when the agent's history is discarded (log loss), never on replay.
#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize,
)]
pub struct StateVersion {
    pub epoch: u64,
    pub offset: u64,
}

/// One event rendered for model ingestion. `offset` must equal the state's current offset
/// (events are contiguous, which is what makes checkpoint + replay reproducible).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IngestEvent {
    pub offset: u64,
    /// Short tag such as `msg.finding` or `tool.search_shard`.
    pub kind: String,
    pub text: String,
    /// Optional soft-prefix vectors applied immediately after this event's text.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latent: Option<LatentVectors>,
}

/// Input-embedding-space vectors composed from one decision snapshot.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LatentVectors {
    pub revision: String,
    pub rows: u32,
    pub dim: u32,
    pub dtype: LatentDtype,
    pub data: std::sync::Arc<[u8]>,
}

/// Events for one agent inside a (possibly multi-agent) ingest call.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct IngestBatch {
    pub agent: AgentId,
    pub events: Vec<IngestEvent>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SnapshotId(pub u64);

/// A copied, versioned recurrent state. Reads and scoring against it never touch the live
/// state; it must be released with [`crate::InferenceBackend::release`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Snapshot {
    pub id: SnapshotId,
    pub agent: AgentId,
    pub version: StateVersion,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Question {
    pub text: String,
}

/// Result of a question-conditioned read of a snapshot.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StateRead {
    pub version: StateVersion,
    /// Short text the runtime may place into a decision packet.
    pub summary: String,
    /// Backend-defined read vector (e.g. projected state for the hybrid backend).
    pub features: Vec<f32>,
}

/// Explicit, bounded state/question packet given to the scorer. The reference backend
/// renders exactly this (plus the candidates) for CLM; nothing else about the agent leaks in.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecisionPacket {
    pub question: String,
    /// Structured task/agent status lines (`key = value`), see docs/ARCHITECTURE.md.
    pub facts: Vec<PacketFact>,
    /// Exact evidence text selected by the runtime (never paraphrased).
    pub evidence: Vec<EvidenceSnippet>,
}

impl DecisionPacket {
    pub fn fact(&self, key: &str) -> Option<&str> {
        self.facts
            .iter()
            .find(|f| f.key == key)
            .map(|f| f.value.as_str())
    }

    /// Approximate rendered size, used to enforce `ContextLimits::max_packet_bytes`.
    pub fn rendered_len(&self) -> usize {
        self.question.len()
            + self
                .facts
                .iter()
                .map(|f| f.key.len() + f.value.len() + 4)
                .sum::<usize>()
            + self
                .evidence
                .iter()
                .map(|e| e.reference.len() + e.text.len() + 4)
                .sum::<usize>()
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PacketFact {
    pub key: String,
    pub value: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvidenceSnippet {
    /// Content address of the source artifact (hex blake3) plus span, for provenance.
    pub reference: String,
    pub text: String,
}

/// A complete, explicit action definition. The scorer only ranks what it is given.
/// Its identity for caching is the hash of the whole definition.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CandidateAction {
    /// Action kind from the catalog, e.g. `search_local`, `request_information`, `wait`.
    pub kind: String,
    /// Natural-language description (what CLM's encoder embeds).
    pub description: String,
    /// Structured arguments; the runtime validates them before execution.
    pub args: BTreeMap<String, String>,
}

impl CandidateAction {
    pub fn new(kind: &str, description: impl Into<String>) -> Self {
        Self {
            kind: kind.to_owned(),
            description: description.into(),
            args: BTreeMap::new(),
        }
    }

    pub fn arg(mut self, key: &str, value: impl Into<String>) -> Self {
        self.args.insert(key.to_owned(), value.into());
        self
    }

    /// blake3 over the canonical (postcard) encoding of the complete definition.
    pub fn definition_hash(&self) -> [u8; 32] {
        let bytes = postcard::to_stdvec(self).expect("candidate encodes");
        *blake3::hash(&bytes).as_bytes()
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScoreRequest {
    pub packet: DecisionPacket,
    pub candidates: Vec<CandidateAction>,
    /// Who decides, and about which peers (optional scorer context; see [`ScoreView`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub view: Option<ScoreView>,
}

/// Context a scorer may render alongside the packet: the deciding agent, its task and actor
/// kind, and the scenario-level descriptors (role, responsibilities, holdings) of itself and
/// of every other bound agent, sorted by agent id. These are the fields teacher-labelled
/// views show (no availability or load), so a runtime view can match a labelled one. The
/// deterministic-test backend ignores it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ScoreView {
    pub agent: AgentId,
    pub task_id: String,
    /// `worker` or `coordinator`.
    pub actor: String,
    #[serde(rename = "self")]
    pub self_: ViewAgent,
    pub peers: Vec<ViewAgent>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ViewAgent {
    pub agent: AgentId,
    pub role: String,
    pub responsibilities: Vec<String>,
    pub holdings: Vec<String>,
}

/// Score for one supplied candidate. These are candidate-relative preferences, NOT
/// calibrated success probabilities.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CandidateScore {
    /// Index into `ScoreRequest::candidates`.
    pub index: usize,
    /// Raw backend score (logit-like; only comparable within one request).
    pub score: f32,
    /// Softmax of `score` over exactly the supplied candidate set.
    pub softmax_over_candidates: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CandidateScores {
    pub kind: BackendKind,
    /// Snapshot version the scores were computed on.
    pub version: StateVersion,
    /// Same order as the request's candidates.
    pub scores: Vec<CandidateScore>,
    /// Per-component raw scores behind `scores` (e.g. `hybrid`, `djev`), each in candidate
    /// order; `None` entries = the component did not score that candidate. Optional.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub component_scores: Option<BTreeMap<String, Vec<Option<f32>>>>,
    /// How the components were fused into `scores` (optional).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fusion: Option<Fusion>,
    /// Time the djev component took (optional).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub djev_ms: Option<f64>,
    /// Candidate kinds the serving head was never trained on (e.g. growth kinds scored by the
    /// default head before teacher labels exist).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub untrained_kinds: Option<Vec<String>>,
}

/// Fusion report of a scorer that combines components.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Fusion {
    pub applied: bool,
    /// `ok`, `skipped`, `timeout`, `refused`, `error`.
    pub status: String,
    /// Candidate kinds the fused component scored.
    #[serde(default)]
    pub kinds: Vec<String>,
    #[serde(default)]
    pub ms: Option<f64>,
    #[serde(default)]
    pub reason: Option<String>,
}

impl CandidateScores {
    /// Index of the best candidate; ties resolve to the lowest index.
    pub fn best(&self) -> Option<usize> {
        let mut best: Option<CandidateScore> = None;
        for s in &self.scores {
            if best.is_none_or(|b| s.score > b.score) {
                best = Some(*s);
            }
        }
        best.map(|s| s.index)
    }

    /// `djev_ms` as a [`Duration`]; `None` when absent or not a finite, non-negative,
    /// bounded value (never panics, unlike `Duration::from_secs_f64`).
    pub fn djev_duration(&self) -> Option<Duration> {
        self.djev_ms.and_then(checked_duration_ms)
    }
}

impl Fusion {
    /// `ms` as a [`Duration`]; `None` when absent or invalid (see [`checked_duration_ms`]).
    pub fn duration(&self) -> Option<Duration> {
        self.ms.and_then(checked_duration_ms)
    }
}

/// Backend recurrent-state checkpoint, tagged so it is never restored into a different model.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StateCheckpoint {
    pub agent: AgentId,
    pub kind: BackendKind,
    pub revisions: Revisions,
    pub version: StateVersion,
    /// Opaque backend bytes.
    pub state: Vec<u8>,
}

/// A peer the message could go to, built from the sender's CURRENT view of peer
/// descriptors (routing directory at decision time).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecipientCandidate {
    pub agent: AgentId,
    pub role: String,
    /// Topics the peer accepts delegated work for.
    pub responsibilities: Vec<String>,
    /// Topics its document shard covers.
    pub holdings: Vec<String>,
    pub available: bool,
    /// Open tasks at the peer (as last advertised).
    pub load: u32,
}

/// One item the sender could put into the payload: its own exact evidence for a fact.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PayloadItem {
    pub fact: String,
    /// Provenance label (`<hash>@<shard>/<doc>[start..end]`) of the evidence reference.
    pub reference: String,
    /// Exact evidence text when the sender has fetched/verified it.
    pub text: Option<String>,
}

/// What the communication is about (the fact the sending task needs).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommTopic {
    pub fact: String,
    pub topic: String,
    pub query: String,
}

/// Factorized communication-scoring request: send-or-not, message type, recipients and
/// payload items are scored separately over the supplied candidates (no joint catalog).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommRequest {
    /// The same bounded state/question packet the decision was scored with.
    pub packet: DecisionPacket,
    pub about: CommTopic,
    /// Allowed message types (`catalog::MSG_*`), e.g. `delegate`, `evidence_request`.
    pub message_types: Vec<String>,
    pub recipients: Vec<RecipientCandidate>,
    pub payload_items: Vec<PayloadItem>,
    /// Upper bound on recipients the runtime will use (hedging), for information.
    pub max_recipients: u8,
}

/// Scores for a [`CommRequest`]. Every head is candidate-relative (softmax over its own
/// supplied candidates); none of these is a calibrated probability of usefulness.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CommScores {
    pub kind: BackendKind,
    /// Snapshot version the scores were computed on.
    pub version: StateVersion,
    /// Send gate as a two-way choice: `index` 0 = send, 1 = do not send.
    pub send_gate: [CandidateScore; 2],
    /// Same order as `CommRequest::message_types`.
    pub message_types: Vec<CandidateScore>,
    /// Same order as `CommRequest::recipients`.
    pub recipients: Vec<CandidateScore>,
    /// Same order as `CommRequest::payload_items`.
    pub payload_items: Vec<CandidateScore>,
}

impl CommScores {
    pub fn send(&self) -> bool {
        self.send_gate[0].score >= self.send_gate[1].score
    }
}

/// Scores + softmax for raw values, in order.
pub fn candidate_scores(raw: &[f32]) -> Vec<CandidateScore> {
    raw.iter()
        .zip(softmax(raw))
        .enumerate()
        .map(|(index, (score, p))| CandidateScore {
            index,
            score: *score,
            softmax_over_candidates: p,
        })
        .collect()
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GenerateRequest {
    pub packet: DecisionPacket,
    pub max_bytes: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GeneratedMessage {
    pub text: String,
}

/// Numerically stable softmax over raw scores.
pub fn softmax(scores: &[f32]) -> Vec<f32> {
    let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !max.is_finite() {
        return vec![0.0; scores.len()];
    }
    let exps: Vec<f32> = scores.iter().map(|s| (s - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    exps.into_iter().map(|e| e / sum).collect()
}

#[cfg(test)]
mod guard_tests {
    use super::*;

    fn info(state_dims: Vec<u32>) -> BackendInfo {
        use crate::InferenceBackend;
        let mut info = crate::DeterministicTestBackend::default().info().clone();
        info.state_dims = state_dims;
        info
    }

    #[test]
    fn state_bytes_per_agent_is_checked() {
        assert_eq!(info(vec![]).checked_state_bytes_per_agent(), Ok(4));
        assert_eq!(
            info(vec![24, 32, 64, 64]).checked_state_bytes_per_agent(),
            Ok(24 * 32 * 64 * 64 * 4)
        );
        assert_eq!(
            info(vec![3, 0, u32::MAX]).checked_state_bytes_per_agent(),
            Ok(0)
        );
        // u32::MAX^2 fits in u64, the third factor (or the x4) does not: an error, never a
        // panic (debug) or a wrap (release).
        let huge = info(vec![u32::MAX, u32::MAX, 2]);
        assert_eq!(
            huge.checked_state_bytes_per_agent(),
            Err(StateBytesOverflow(vec![u32::MAX, u32::MAX, 2]))
        );
        assert_eq!(
            huge.state_bytes_per_agent(),
            u64::MAX,
            "the unchecked view saturates"
        );
        assert!(
            info(vec![u32::MAX, u32::MAX])
                .checked_state_bytes_per_agent()
                .is_err(),
            "x4 overflows"
        );
    }

    #[test]
    fn wire_durations_never_panic() {
        assert_eq!(
            checked_duration_ms(1500.0),
            Some(Duration::from_millis(1500))
        );
        assert_eq!(checked_duration_ms(0.0), Some(Duration::ZERO));
        assert_eq!(
            checked_duration_secs(MAX_WIRE_DURATION_SECS),
            Some(Duration::from_secs(86_400))
        );
        for bad in [
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            -1.0,
            -0.001,
            1e300,
            f64::MAX,
        ] {
            assert_eq!(checked_duration_ms(bad), None, "{bad}");
            assert_eq!(checked_duration_secs(bad), None, "{bad}");
        }
        assert_eq!(checked_duration_secs(MAX_WIRE_DURATION_SECS + 1.0), None);
        let fusion = |ms| Fusion {
            applied: true,
            status: "ok".into(),
            kinds: vec![],
            ms,
            reason: None,
        };
        assert_eq!(fusion(Some(f64::NAN)).duration(), None);
        assert_eq!(fusion(Some(-5.0)).duration(), None);
        assert_eq!(
            fusion(Some(20.0)).duration(),
            Some(Duration::from_millis(20))
        );
        assert_eq!(fusion(None).duration(), None);
    }
}
