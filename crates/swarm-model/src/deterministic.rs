//! `deterministic-test` backend: no ML at all.
//!
//! Its "recurrent state" is a blake3 hash chain over ingested events plus bounded token
//! counts, which is enough to test snapshot isolation, checkpoint/replay equivalence and
//! offset contiguity. Scores come from a fixed rule table over the candidate kind and the
//! decision packet, plus a tiny state/candidate-hash affinity used only to break ties.
//! Nothing here should be read as model quality.

use parking_lot::Mutex;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::backend::{InferenceBackend, ModelError, ModelResult, check_checkpoint_compat};
use crate::cache::{ActionEmbeddingCache, CacheStats};
use crate::catalog;
use crate::types::*;

const EMBED_DIM: usize = 16;
const MAX_FEATURES: usize = 4096;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DetState {
    pub version: StateVersion,
    pub chain: [u8; 32],
    pub features: BTreeMap<String, u32>,
}

impl DetState {
    fn empty(epoch: u64) -> Self {
        Self {
            version: StateVersion { epoch, offset: 0 },
            chain: [0; 32],
            features: BTreeMap::new(),
        }
    }

    fn apply(&mut self, event: &IngestEvent) {
        let mut h = blake3::Hasher::new();
        h.update(&self.chain);
        h.update(&event.offset.to_le_bytes());
        h.update(event.kind.as_bytes());
        h.update(&[0]);
        h.update(event.text.as_bytes());
        if let Some(latent) = &event.latent {
            h.update(&[1]);
            h.update(latent.revision.as_bytes());
            h.update(&latent.rows.to_le_bytes());
            h.update(&latent.dim.to_le_bytes());
            h.update(match latent.dtype {
                LatentDtype::F16 => b"f16".as_slice(),
                LatentDtype::BF16 => b"bf16".as_slice(),
                LatentDtype::F32 => b"f32".as_slice(),
            });
            h.update(latent.data.as_ref());
        }
        self.chain = *h.finalize().as_bytes();
        for token in tokens(&event.kind).chain(tokens(&event.text)) {
            if let Some(c) = self.features.get_mut(token.as_str()) {
                *c += 1;
            } else if self.features.len() < MAX_FEATURES {
                self.features.insert(token, 1);
            }
        }
        self.version.offset += 1;
    }
}

fn tokens(text: &str) -> impl Iterator<Item = String> + '_ {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|t| t.len() >= 3)
        .map(|t| t.to_ascii_lowercase())
}

#[derive(Default)]
struct Inner {
    live: HashMap<AgentId, DetState>,
    snapshots: HashMap<SnapshotId, (AgentId, DetState)>,
}

pub struct DeterministicTestBackend {
    info: BackendInfo,
    inner: Mutex<Inner>,
    cache: Mutex<ActionEmbeddingCache>,
    next_snapshot: AtomicU64,
}

impl Default for DeterministicTestBackend {
    fn default() -> Self {
        Self::new(Self::default_revisions())
    }
}

impl DeterministicTestBackend {
    pub fn default_revisions() -> Revisions {
        Revisions {
            model: "deterministic-test/hash-chain-v1".into(),
            tokenizer: "deterministic-test/whitespace-v1".into(),
            encoder: "deterministic-test/blake3-embed-v1".into(),
            // rules-v4-env = rules-v3-grow (unchanged scores for every earlier kind) plus the
            // task environment's `run_command`; rules-v3-grow = rules-v2-coord plus the growth
            // kinds; rules-v2-coord = rules-v1 plus the coordination kinds.
            head: "deterministic-test/rules-v4-env".into(),
            projection: None,
        }
    }

    pub fn new(revisions: Revisions) -> Self {
        let cache = ActionEmbeddingCache::new(&revisions.encoder, &revisions.head, 4096);
        Self {
            info: BackendInfo {
                kind: BackendKind::DeterministicTest,
                revisions,
                state_dims: vec![32],
                action_embedding_dim: Some(EMBED_DIM as u32),
                limits: ContextLimits {
                    max_event_bytes: 16 * 1024,
                    max_packet_bytes: 32 * 1024,
                    max_candidates: 64,
                    max_ingest_events: 4096,
                    max_ingest_text_bytes: None,
                },
                read_summary_tokens: 0,
                latent: Some(LatentSupport {
                    revision: "deterministic-latent-v0".into(),
                    dim: EMBED_DIM as u32,
                    dtype: LatentDtype::BF16,
                    max_k: 64,
                }),
                scoring_note: "deterministic-test: fixed rule table over candidate kind and \
                               packet status + hash tie-break; not a model"
                    .into(),
            },
            inner: Mutex::new(Inner::default()),
            cache: Mutex::new(cache),
            next_snapshot: AtomicU64::new(1),
        }
    }

    pub fn cache_stats(&self) -> CacheStats {
        self.cache.lock().stats()
    }

    /// Copy of the live state (tests and inspection).
    pub fn live_state(&self, agent: &AgentId) -> Option<DetState> {
        self.inner.lock().live.get(agent).cloned()
    }

    /// Some key of the candidate's `needs` argument is not `known` in the packet.
    fn needs_unmet(packet: &DecisionPacket, c: &CandidateAction) -> bool {
        c.args.get(catalog::ARG_NEEDS).is_some_and(|needs| {
            needs.split(',').any(|k| {
                packet.fact(&format!("{}{k}", catalog::PACKET_FACT_PREFIX)) != Some("known")
            })
        })
    }

    fn rule_score(packet: &DecisionPacket, c: &CandidateAction) -> f32 {
        let fact_status = c
            .args
            .get("fact")
            .and_then(|f| packet.fact(&format!("{}{f}", catalog::PACKET_FACT_PREFIX)));
        match c.kind.as_str() {
            catalog::CANCEL_REDUNDANT => 6.0,
            catalog::SHARE_FINDING => 5.5,
            catalog::COMPLETE => {
                if packet.fact(catalog::PACKET_TASK_READY) == Some("true") {
                    5.0
                } else {
                    1.5
                }
            }
            catalog::FETCH_EVIDENCE => 4.0,
            catalog::SEARCH_LOCAL => {
                let holds = match (
                    c.args.get("topic"),
                    packet.fact(catalog::PACKET_AGENT_HOLDINGS),
                ) {
                    (Some(t), Some(h)) => h.split(',').any(|x| x == t),
                    _ => false,
                };
                3.0 + if holds { 0.5 } else { 0.0 }
            }
            catalog::REQUEST_INFORMATION => {
                // A request whose query placeholders need evidence the task does not hold
                // yet waits (scores below `wait`) until that evidence is known.
                if Self::needs_unmet(packet, c) {
                    return 0.3;
                }
                2.0 + if fact_status == Some("not_found_local") {
                    1.0
                } else {
                    0.0
                }
            }
            // rules-v2-coord: coordination kinds.
            catalog::AGGREGATE => 5.2,
            catalog::ASSIGN_SUBTASK => {
                if Self::needs_unmet(packet, c) {
                    0.3
                } else {
                    3.2
                }
            }
            catalog::ASSIGN_FACT | catalog::REASSIGN_FACT => {
                if Self::needs_unmet(packet, c) {
                    return 0.3;
                }
                let load: u32 = c
                    .args
                    .get(catalog::ARG_LOAD)
                    .and_then(|l| l.parse().ok())
                    .unwrap_or(0);
                let direct = c.args.get(catalog::ARG_VIA).map(String::as_str)
                    == Some(catalog::MSG_EVIDENCE_REQUEST);
                2.0 + if direct { 0.25 } else { 0.0 } - 0.05 * load.min(10) as f32
            }
            catalog::ASK_STATUS => 0.6,
            // rules-v3-grow: growth kinds. Clone an overloaded holder before waiting on it;
            // spawn a child for a coverage gap (a coordinator child for several facts, since
            // it can take them as one subtask); retire an idle child while waiting;
            // specialize only when nothing else is useful (below `wait`).
            catalog::CLONE_SELF => 2.6,
            catalog::SPAWN_CHILD => {
                if c.args.get(catalog::ARG_ACTOR).map(String::as_str) == Some("coordinator") {
                    2.4
                } else {
                    2.3
                }
            }
            catalog::RETIRE_CHILD => 0.55,
            catalog::SPECIALIZE => 0.4,
            // rules-v4-env: the task environment's proposed command. Above every information
            // action (a step in the environment is progress), below `complete` on a ready
            // task, which the policy withholds while proposals are live anyway.
            catalog::RUN_COMMAND => 4.8,
            catalog::WAIT => 0.5,
            catalog::DEFER => 0.25,
            _ => 0.0,
        }
    }

    fn embed(c: &CandidateAction) -> Vec<f32> {
        let h = c.definition_hash();
        h[..EMBED_DIM].iter().map(|b| *b as f32 / 255.0).collect()
    }
}

#[async_trait]
impl InferenceBackend for DeterministicTestBackend {
    fn info(&self) -> &BackendInfo {
        &self.info
    }

    async fn init_state(&self, agent: &AgentId, epoch: u64) -> ModelResult<StateVersion> {
        let state = DetState::empty(epoch);
        let v = state.version;
        self.inner.lock().live.insert(agent.clone(), state);
        Ok(v)
    }

    async fn ingest(&self, batches: &[IngestBatch]) -> ModelResult<Vec<ModelResult<StateVersion>>> {
        let total: usize = batches.iter().map(|b| b.events.len()).sum();
        let limits = &self.info.limits;
        if total > limits.max_ingest_events {
            return Err(ModelError::LimitExceeded {
                what: "ingest events",
                limit: limits.max_ingest_events,
                actual: total,
            });
        }
        let mut inner = self.inner.lock();
        Ok(batches
            .iter()
            .map(|batch| {
                let state = inner
                    .live
                    .get_mut(&batch.agent)
                    .ok_or_else(|| ModelError::UnknownAgent(batch.agent.clone()))?;
                // Validate the whole batch before mutating so a bad batch leaves state intact.
                for (i, ev) in batch.events.iter().enumerate() {
                    let expected = state.version.offset + i as u64;
                    if ev.offset != expected {
                        return Err(ModelError::OffsetGap {
                            agent: batch.agent.clone(),
                            expected,
                            got: ev.offset,
                        });
                    }
                    if ev.text.len() > limits.max_event_bytes {
                        return Err(ModelError::LimitExceeded {
                            what: "event text",
                            limit: limits.max_event_bytes,
                            actual: ev.text.len(),
                        });
                    }
                }
                for ev in &batch.events {
                    state.apply(ev);
                }
                Ok(state.version)
            })
            .collect())
    }

    async fn snapshot(&self, agent: &AgentId) -> ModelResult<Snapshot> {
        let mut inner = self.inner.lock();
        let state = inner
            .live
            .get(agent)
            .cloned()
            .ok_or_else(|| ModelError::UnknownAgent(agent.clone()))?;
        let id = SnapshotId(self.next_snapshot.fetch_add(1, Ordering::Relaxed));
        let version = state.version;
        inner.snapshots.insert(id, (agent.clone(), state));
        Ok(Snapshot {
            id,
            agent: agent.clone(),
            version,
        })
    }

    async fn release(&self, snapshot: SnapshotId) -> ModelResult<()> {
        self.inner
            .lock()
            .snapshots
            .remove(&snapshot)
            .map(|_| ())
            .ok_or(ModelError::UnknownSnapshot(snapshot))
    }

    async fn read(&self, snapshot: &Snapshot, question: &Question) -> ModelResult<StateRead> {
        let inner = self.inner.lock();
        let (_, state) = inner
            .snapshots
            .get(&snapshot.id)
            .ok_or(ModelError::UnknownSnapshot(snapshot.id))?;
        let mut features = Vec::new();
        let mut summary = String::new();
        for tok in tokens(&question.text) {
            let n = state.features.get(&tok).copied().unwrap_or(0);
            features.push(n as f32);
            if n > 0 {
                if !summary.is_empty() {
                    summary.push(' ');
                }
                summary.push_str(&format!("{tok}x{n}"));
            }
        }
        Ok(StateRead {
            version: state.version,
            summary,
            features,
        })
    }

    async fn score(
        &self,
        snapshot: &Snapshot,
        request: &ScoreRequest,
    ) -> ModelResult<CandidateScores> {
        let limits = &self.info.limits;
        if request.candidates.len() > limits.max_candidates {
            return Err(ModelError::LimitExceeded {
                what: "candidates",
                limit: limits.max_candidates,
                actual: request.candidates.len(),
            });
        }
        let packet_len = request.packet.rendered_len();
        if packet_len > limits.max_packet_bytes {
            return Err(ModelError::LimitExceeded {
                what: "decision packet bytes",
                limit: limits.max_packet_bytes,
                actual: packet_len,
            });
        }
        let (version, chain) = {
            let inner = self.inner.lock();
            let (_, state) = inner
                .snapshots
                .get(&snapshot.id)
                .ok_or(ModelError::UnknownSnapshot(snapshot.id))?;
            (state.version, state.chain)
        };
        let state_vec: Vec<f32> = chain[..EMBED_DIM]
            .iter()
            .map(|b| *b as f32 / 255.0)
            .collect();
        let raw: Vec<f32> = {
            let mut cache = self.cache.lock();
            request
                .candidates
                .iter()
                .map(|c| {
                    let emb = cache.get_or_insert_with(c, Self::embed);
                    let affinity: f32 = emb.iter().zip(&state_vec).map(|(a, b)| a * b).sum::<f32>()
                        / EMBED_DIM as f32;
                    Self::rule_score(&request.packet, c) + 0.01 * affinity
                })
                .collect()
        };
        let probs = softmax(&raw);
        Ok(CandidateScores {
            kind: BackendKind::DeterministicTest,
            version,
            scores: raw
                .iter()
                .zip(probs)
                .enumerate()
                .map(|(index, (score, p))| CandidateScore {
                    index,
                    score: *score,
                    softmax_over_candidates: p,
                })
                .collect(),
            component_scores: None,
            fusion: None,
            djev_ms: None,
            untrained_kinds: None,
        })
    }

    async fn compose_latent(
        &self,
        snapshot: &Snapshot,
        packet: &DecisionPacket,
        k: u32,
    ) -> ModelResult<LatentVectors> {
        let support = self.info.latent.as_ref().expect("deterministic support");
        if k == 0 || k > support.max_k {
            return Err(ModelError::InvalidRequest(format!(
                "latent k must be in 1..={}, got {k}",
                support.max_k
            )));
        }
        let inner = self.inner.lock();
        let (_, state) = inner
            .snapshots
            .get(&snapshot.id)
            .ok_or(ModelError::UnknownSnapshot(snapshot.id))?;
        let packet = serde_json::to_vec(packet)
            .map_err(|e| ModelError::InvalidRequest(format!("latent packet: {e}")))?;
        let mut seed = blake3::Hasher::new();
        seed.update(&state.chain);
        seed.update(&packet);
        seed.update(&k.to_le_bytes());
        let seed = seed.finalize();
        let dim = support.dim as usize;
        let mut data = Vec::with_capacity(k as usize * dim * support.dtype.size());
        for row in 0..k {
            let mut written = 0;
            let mut block = 0u32;
            while written < dim * support.dtype.size() {
                let mut h = blake3::Hasher::new();
                h.update(seed.as_bytes());
                h.update(&row.to_le_bytes());
                h.update(&block.to_le_bytes());
                let digest = h.finalize();
                let bytes = digest.as_bytes();
                let count = (dim * support.dtype.size() - written).min(bytes.len());
                data.extend_from_slice(&bytes[..count]);
                written += count;
                block += 1;
            }
        }
        Ok(LatentVectors {
            revision: support.revision.clone(),
            rows: k,
            dim: support.dim,
            dtype: support.dtype,
            data: data.into(),
        })
    }

    async fn checkpoint(&self, agent: &AgentId) -> ModelResult<StateCheckpoint> {
        let inner = self.inner.lock();
        let state = inner
            .live
            .get(agent)
            .ok_or_else(|| ModelError::UnknownAgent(agent.clone()))?;
        Ok(StateCheckpoint {
            agent: agent.clone(),
            kind: self.info.kind,
            revisions: self.info.revisions.clone(),
            version: state.version,
            state: postcard::to_stdvec(state).map_err(|e| ModelError::Backend(e.to_string()))?,
        })
    }

    async fn restore(&self, checkpoint: &StateCheckpoint) -> ModelResult<StateVersion> {
        check_checkpoint_compat(&self.info, checkpoint)?;
        let state: DetState = postcard::from_bytes(&checkpoint.state)
            .map_err(|e| ModelError::CorruptCheckpoint(e.to_string()))?;
        if state.version != checkpoint.version {
            return Err(ModelError::CorruptCheckpoint(
                "state version does not match checkpoint header".into(),
            ));
        }
        let v = state.version;
        self.inner
            .lock()
            .live
            .insert(checkpoint.agent.clone(), state);
        Ok(v)
    }

    async fn drop_state(&self, agent: &AgentId) -> ModelResult<()> {
        self.inner.lock().live.remove(agent);
        Ok(())
    }

    async fn state_digest(&self, agent: &AgentId) -> ModelResult<Option<String>> {
        let inner = self.inner.lock();
        let state = inner
            .live
            .get(agent)
            .ok_or_else(|| ModelError::UnknownAgent(agent.clone()))?;
        let bytes = postcard::to_stdvec(state).map_err(|e| ModelError::Backend(e.to_string()))?;
        Ok(Some(blake3::hash(&bytes).to_hex().to_string()))
    }

    /// Rule-based communication scores (labelled deterministic-test): recipients by topic
    /// match (responsibility > holding), availability and load; type by what the best
    /// available peers accept; payload items: +1 if the request's query has a `{fact}`
    /// placeholder for the item, else -1 (attached iff score >= 0 by the runtime).
    async fn score_communication(
        &self,
        snapshot: &Snapshot,
        request: &CommRequest,
    ) -> ModelResult<CommScores> {
        let version = {
            let inner = self.inner.lock();
            inner
                .snapshots
                .get(&snapshot.id)
                .map(|(_, s)| s.version)
                .ok_or(ModelError::UnknownSnapshot(snapshot.id))?
        };
        let topic = request.about.topic.as_str();
        let delegate_ok = request
            .message_types
            .iter()
            .any(|t| t == catalog::MSG_DELEGATE);
        let recipient = |r: &RecipientCandidate| -> f32 {
            let base = if delegate_ok && r.responsibilities.iter().any(|t| t == topic) {
                2.0
            } else if r.holdings.iter().any(|t| t == topic) {
                1.0
            } else {
                -2.0
            };
            base - 0.05 * r.load.min(10) as f32 - if r.available { 0.0 } else { 5.0 }
        };
        let rec_raw: Vec<f32> = request.recipients.iter().map(recipient).collect();
        let best = request
            .recipients
            .iter()
            .zip(&rec_raw)
            .filter(|(_, s)| **s > 0.0)
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(r, _)| r);
        let type_raw: Vec<f32> = request
            .message_types
            .iter()
            .map(|t| match (t.as_str(), best) {
                (catalog::MSG_DELEGATE, Some(b))
                    if b.responsibilities.iter().any(|x| x == topic) =>
                {
                    1.0
                }
                (catalog::MSG_EVIDENCE_REQUEST, Some(b))
                    if b.holdings.iter().any(|x| x == topic) =>
                {
                    0.5
                }
                _ => -1.0,
            })
            .collect();
        let payload_raw: Vec<f32> = request
            .payload_items
            .iter()
            .map(|p| {
                if request.about.query.contains(&format!("{{{}}}", p.fact)) {
                    1.0
                } else {
                    -1.0
                }
            })
            .collect();
        let gate = candidate_scores(&[if best.is_some() { 1.0 } else { -1.0 }, 0.0]);
        Ok(CommScores {
            kind: BackendKind::DeterministicTest,
            version,
            send_gate: [gate[0], gate[1]],
            message_types: candidate_scores(&type_raw),
            recipients: candidate_scores(&rec_raw),
            payload_items: candidate_scores(&payload_raw),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ev(offset: u64, text: &str) -> IngestEvent {
        IngestEvent {
            offset,
            kind: "obs".into(),
            text: text.into(),
            latent: None,
        }
    }

    fn batch(agent: &AgentId, from: u64, texts: &[&str]) -> IngestBatch {
        IngestBatch {
            agent: agent.clone(),
            events: texts
                .iter()
                .enumerate()
                .map(|(i, t)| ev(from + i as u64, t))
                .collect(),
        }
    }

    #[tokio::test]
    async fn snapshots_are_isolated_from_later_ingestion_and_other_agents() {
        let b = DeterministicTestBackend::default();
        let a = AgentId::new("a");
        let c = AgentId::new("c");
        b.init_state(&a, 0).await.unwrap();
        b.init_state(&c, 0).await.unwrap();
        b.ingest(&[batch(&a, 0, &["orbit altitude"]), batch(&c, 0, &["fuel"])])
            .await
            .unwrap();
        let snap1 = b.snapshot(&a).await.unwrap();
        let q = Question {
            text: "orbit fuel".into(),
        };
        let before = b.read(&snap1, &q).await.unwrap();
        assert_eq!(
            before.features,
            vec![1.0, 0.0],
            "agent c's fuel event must not leak into a"
        );

        b.ingest(&[batch(&a, 1, &["orbit orbit fuel"])])
            .await
            .unwrap();
        let snap2 = b.snapshot(&a).await.unwrap();
        let after_on_old = b.read(&snap1, &q).await.unwrap();
        assert_eq!(
            after_on_old, before,
            "old snapshot unaffected by later ingestion"
        );
        let fresh = b.read(&snap2, &q).await.unwrap();
        assert_eq!(fresh.features, vec![3.0, 1.0]);
        assert_eq!(fresh.version.offset, 2);

        b.release(snap1.id).await.unwrap();
        assert_eq!(
            b.read(&snap1, &q).await.unwrap_err(),
            ModelError::UnknownSnapshot(snap1.id)
        );
    }

    #[tokio::test]
    async fn offset_gap_rejected_without_partial_apply() {
        let b = DeterministicTestBackend::default();
        let a = AgentId::new("a");
        b.init_state(&a, 0).await.unwrap();
        let bad = IngestBatch {
            agent: a.clone(),
            events: vec![ev(0, "x1"), ev(2, "x2")],
        };
        let res = b.ingest(&[bad]).await.unwrap();
        assert!(matches!(
            res[0],
            Err(ModelError::OffsetGap {
                expected: 1,
                got: 2,
                ..
            })
        ));
        assert_eq!(b.live_state(&a).unwrap().version.offset, 0);
    }

    #[tokio::test]
    async fn checkpoint_plus_replay_equals_uninterrupted_and_revisions_are_enforced() {
        let texts = ["one", "two", "three", "four", "five"];
        let a = AgentId::new("a");

        let full = DeterministicTestBackend::default();
        full.init_state(&a, 0).await.unwrap();
        full.ingest(&[batch(&a, 0, &texts)]).await.unwrap();

        let first = DeterministicTestBackend::default();
        first.init_state(&a, 0).await.unwrap();
        first.ingest(&[batch(&a, 0, &texts[..2])]).await.unwrap();
        let ckpt = first.checkpoint(&a).await.unwrap();

        let restored = DeterministicTestBackend::default();
        assert_eq!(restored.restore(&ckpt).await.unwrap().offset, 2);
        restored.ingest(&[batch(&a, 2, &texts[2..])]).await.unwrap();
        assert_eq!(restored.live_state(&a), full.live_state(&a));

        let mut other = DeterministicTestBackend::default_revisions();
        other.head = "deterministic-test/rules-v2".into();
        let mismatched = DeterministicTestBackend::new(other);
        assert!(matches!(
            mismatched.restore(&ckpt).await,
            Err(ModelError::RevisionMismatch { .. })
        ));
    }

    #[tokio::test]
    async fn scores_are_candidate_relative_and_follow_packet() {
        let b = DeterministicTestBackend::default();
        let a = AgentId::new("a");
        b.init_state(&a, 0).await.unwrap();
        let snap = b.snapshot(&a).await.unwrap();
        let cands = vec![
            CandidateAction::new(catalog::WAIT, "wait"),
            CandidateAction::new(catalog::COMPLETE, "complete task"),
        ];
        let mut packet = DecisionPacket::default();
        packet.facts.push(PacketFact {
            key: catalog::PACKET_TASK_READY.into(),
            value: "true".into(),
        });
        let req = ScoreRequest {
            packet,
            candidates: cands.clone(),
            view: None,
        };
        let s = b.score(&snap, &req).await.unwrap();
        assert_eq!(s.best(), Some(1));
        let sum: f32 = s.scores.iter().map(|c| c.softmax_over_candidates).sum();
        assert!((sum - 1.0).abs() < 1e-5);
        // Second call hits the embedding cache for both candidates.
        b.score(&snap, &req).await.unwrap();
        assert_eq!(b.cache_stats().hits, 2);
    }
}
