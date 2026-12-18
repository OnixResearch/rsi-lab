//! Native source-bound G1j state and read, with Clef joint-head decisions.
//!
//! Construction requires an already-attested direct Clef connection and the
//! exact immutable G1j assets. Nothing here selects a CLI backend or falls back
//! to the Python/Qwen reference path when Clef is unavailable.

use std::collections::{BTreeSet, HashMap};
use std::path::Path;
use std::sync::Arc;

use async_trait::async_trait;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::backend::{InferenceBackend, ModelError, ModelResult, check_checkpoint_compat};
use crate::clef::{AttestedClef, Choice, ClefError, JOINT_HEAD_SHA256};
use crate::rwkv7_cpu::{CpuError, G1jCpu, ModelState, Workspace};
use crate::rwkv7_recurrent::Rwkv7Accelerator;
use crate::rwkv7_tokenizer::RwkvTokenizer;
use crate::rwkv7_weights::{Bf16Weights, WeightFile};
use crate::types::*;

const MAX_IMAGE_BYTES: usize = 2048;
const MAX_QUESTION_BYTES: usize = 4096;
const MAX_SNAPSHOTS: usize = 128;
const MAX_INGEST_TEXT_BYTES: usize = 256 * 1024;
const CHECKPOINT_DOMAIN: &[u8] = b"rwkv-clm/native-g1j-clef/checkpoint/v1\0";

#[derive(Clone, Serialize, Deserialize)]
struct AgentState {
    version: StateVersion,
    model: ModelState,
    /// A bounded, explicitly incomplete current event image. The recurrent
    /// state always advances even when earlier event text leaves this image.
    image: EvidenceImage,
}

#[derive(Clone, Default, Serialize, Deserialize)]
struct EvidenceImage {
    recent_events: Vec<String>,
    recent_bytes: usize,
    omitted_events: u64,
    total_events: u64,
}

impl EvidenceImage {
    fn append(&mut self, event: String) {
        self.total_events += 1;
        if event.len() > MAX_IMAGE_BYTES {
            let displaced = u64::try_from(self.recent_events.len())
                .expect("bounded evidence image fits event counter");
            self.omitted_events = self
                .omitted_events
                .checked_add(displaced)
                .and_then(|count| count.checked_add(1))
                .expect("ingest prevalidated the total event count");
            self.recent_events.clear();
            self.recent_bytes = 0;
            return;
        }
        while self.recent_bytes + event.len() > MAX_IMAGE_BYTES {
            let evicted = self.recent_events.remove(0);
            self.recent_bytes -= evicted.len();
            self.omitted_events += 1;
        }
        self.recent_bytes += event.len();
        self.recent_events.push(event);
    }
}

struct AgentRuntime {
    state: AgentState,
    work: Workspace,
}

struct SnapshotRuntime {
    agent: AgentId,
    state: AgentState,
    work: Mutex<Workspace>,
}

#[allow(
    clippy::large_enum_variant,
    reason = "short-lived return value moved straight into the score result; boxing would add a heap allocation per determined score"
)]
enum ValidatedScore {
    Determined(CandidateScores),
    Joint(Arc<SnapshotRuntime>),
}

struct Snapshots {
    items: HashMap<SnapshotId, Arc<SnapshotRuntime>>,
    next_snapshot: u64,
}

struct PreparedBatch {
    agent: AgentId,
    rendered_events: Vec<String>,
    tokens: Vec<u32>,
    first_offset: Option<u64>,
    event_count: usize,
}

struct NativeStateEngine<W: Bf16Weights> {
    model: G1jCpu<W>,
    tokenizer: RwkvTokenizer,
    info: BackendInfo,
    live: Mutex<HashMap<AgentId, Arc<Mutex<AgentRuntime>>>>,
    snapshots: Mutex<Snapshots>,
}

/// The source-bound G1j executor plus an independently attested Clef joint
/// schema head. Existing Python backends remain the only selectable CLI paths
/// until matched closed-loop policy and BF16 FLA gates pass.
pub struct NativeG1jClefBackend {
    engine: NativeStateEngine<WeightFile>,
    clef: AttestedClef,
}

impl NativeG1jClefBackend {
    /// Open only the pinned G1j weights/tokenizer and attach a previously
    /// attested Clef client. No POST can occur before attestation.
    ///
    /// # Safety
    /// `model_path` must remain immutable for this backend's entire lifetime,
    /// across all processes; see [`WeightFile::open_g1j`].
    pub unsafe fn open_g1j(
        model_path: &Path,
        config_path: &Path,
        tokenizer_path: &Path,
        clef: AttestedClef,
    ) -> ModelResult<Self> {
        // SAFETY: the same lifetime-long immutability obligation is forwarded.
        let model = unsafe { G1jCpu::open_g1j(model_path, config_path) }
            .map_err(|e| ModelError::Backend(e.to_string()))?;
        let tokenizer = RwkvTokenizer::from_g1j_file(tokenizer_path)
            .map_err(|e| ModelError::Backend(e.to_string()))?;
        let engine = NativeStateEngine::new(model, tokenizer, clef.identity_sha256())?;
        Ok(Self { engine, clef })
    }

    /// Open the pinned G1j weights/tokenizer with an explicit `Rwkv7Accelerator`.
    ///
    /// # Safety
    /// `model_path` must remain immutable for this backend's entire lifetime,
    /// across all processes; see [`WeightFile::open_g1j`].
    pub unsafe fn open_g1j_accelerated(
        model_path: &Path,
        config_path: &Path,
        tokenizer_path: &Path,
        clef: AttestedClef,
        accelerator: Rwkv7Accelerator,
    ) -> ModelResult<Self> {
        let mut backend = unsafe { Self::open_g1j(model_path, config_path, tokenizer_path, clef)? };
        backend.set_accelerator(accelerator);
        Ok(backend)
    }

    pub fn with_accelerator(mut self, accelerator: Rwkv7Accelerator) -> Self {
        self.set_accelerator(accelerator);
        self
    }

    pub fn set_accelerator(&mut self, accelerator: Rwkv7Accelerator) {
        self.engine.set_accelerator(accelerator);
    }

    pub fn accelerator(&self) -> &Rwkv7Accelerator {
        self.engine.accelerator()
    }

    /// Opt-in hook to enable or disable CUDA acceleration on the G1j recurrent steps.
    pub fn use_cuda(&mut self, use_cuda: bool) -> ModelResult<()> {
        let acc = Rwkv7Accelerator::from_use_cuda(use_cuda)
            .map_err(|e| ModelError::Backend(e.to_string()))?;
        self.set_accelerator(acc);
        Ok(())
    }
}

impl<W: Bf16Weights> NativeStateEngine<W> {
    pub fn set_accelerator(&mut self, accelerator: Rwkv7Accelerator) {
        self.model.set_accelerator(accelerator);
    }

    pub fn accelerator(&self) -> &Rwkv7Accelerator {
        self.model.accelerator()
    }
    fn new(model: G1jCpu<W>, tokenizer: RwkvTokenizer, clef_identity: &str) -> ModelResult<Self> {
        let c = model.config.hidden_size;
        let layers = model.config.num_hidden_layers;
        let state_layer = c
            .checked_mul(2 + model.config.head_dim)
            .ok_or_else(|| ModelError::Backend("native G1j state dimensions overflow".into()))?;
        let state_dims = [layers, state_layer]
            .into_iter()
            .map(|n| {
                u32::try_from(n)
                    .map_err(|_| ModelError::Backend("native state dimension exceeds u32".into()))
            })
            .collect::<ModelResult<Vec<_>>>()?;
        let info = BackendInfo {
            kind: BackendKind::NativeG1jClef,
            revisions: Revisions {
                model: format!("g1j/bf16-safetensors-sha256:{};config-sha256:{};cpu-fp32/v1",
                    WeightFile::G1J_MODEL_SHA256, WeightFile::G1J_CONFIG_SHA256),
                tokenizer: format!("g1j/tokenizer-json-sha256:{};event-v3;read-v3",
                    crate::rwkv7_tokenizer::G1J_TOKENIZER_SHA256),
                encoder: "native-g1j/read-last-plus-mean/fp32-v1".into(),
                head: format!("clef/joint-head-sha256:{JOINT_HEAD_SHA256};identity-sha256:{clef_identity}"),
                projection: None,
            },
            state_dims,
            action_embedding_dim: None,
            limits: ContextLimits {
                max_event_bytes: 16 * 1024,
                max_packet_bytes: 32 * 1024,
                max_candidates: 64,
                max_ingest_events: 4096,
                max_ingest_text_bytes: Some(MAX_INGEST_TEXT_BYTES),
            },
            read_summary_tokens: 0,
            latent: None,
            scoring_note: "Experimental, non-selectable: attested Clef joint-head candidate-relative probabilities use the explicit decision packet, not a trained G1j readout; native recurrent state and question read have no verified Clef decision influence. Aggregate rendered ingest text is limited to 256 KiB per call even though at most 4096 events of at most 16 KiB each are individually permitted; callers must chunk within all three limits.".into(),
        };
        Ok(Self {
            model,
            tokenizer,
            info,
            live: Mutex::new(HashMap::new()),
            snapshots: Mutex::new(Snapshots {
                items: HashMap::new(),
                next_snapshot: 1,
            }),
        })
    }

    fn init_state(&self, agent: &AgentId, epoch: u64) -> ModelResult<StateVersion> {
        let state = AgentState {
            version: StateVersion { epoch, offset: 0 },
            model: self.model.zero_state().map_err(cpu_error)?,
            image: EvidenceImage::default(),
        };
        let version = state.version;
        self.live.lock().insert(
            agent.clone(),
            Arc::new(Mutex::new(AgentRuntime {
                state,
                work: self.model.workspace(),
            })),
        );
        Ok(version)
    }

    fn ingest(&self, batches: &[IngestBatch]) -> ModelResult<Vec<ModelResult<StateVersion>>> {
        let total = batches
            .iter()
            .try_fold(0usize, |n, batch| n.checked_add(batch.events.len()))
            .ok_or(ModelError::LimitExceeded {
                what: "ingest events",
                limit: self.info.limits.max_ingest_events,
                actual: usize::MAX,
            })?;
        if total > self.info.limits.max_ingest_events {
            return Err(ModelError::LimitExceeded {
                what: "ingest events",
                limit: self.info.limits.max_ingest_events,
                actual: total,
            });
        }
        let mut seen = BTreeSet::new();
        let mut total_bytes = 0usize;
        let mut prepared = Vec::with_capacity(batches.len());
        for batch in batches {
            if !seen.insert(batch.agent.clone()) {
                return Err(ModelError::InvalidRequest(
                    "duplicate agent in one atomic ingest call".into(),
                ));
            }
            let mut rendered_events = Vec::with_capacity(batch.events.len());
            for (index, event) in batch.events.iter().enumerate() {
                if index > 0 {
                    let expected =
                        batch.events[index - 1]
                            .offset
                            .checked_add(1)
                            .ok_or_else(|| {
                                ModelError::InvalidRequest("event offset overflow".into())
                            })?;
                    if event.offset != expected {
                        return Err(ModelError::OffsetGap {
                            agent: batch.agent.clone(),
                            expected,
                            got: event.offset,
                        });
                    }
                }
                if event.text.len() > self.info.limits.max_event_bytes {
                    return Err(ModelError::LimitExceeded {
                        what: "event text",
                        limit: self.info.limits.max_event_bytes,
                        actual: event.text.len(),
                    });
                }
                if event.kind.len() > 256 {
                    return Err(ModelError::LimitExceeded {
                        what: "event kind bytes",
                        limit: 256,
                        actual: event.kind.len(),
                    });
                }
                if event.kind.is_empty()
                    || !event.kind.bytes().all(|byte| {
                        byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-')
                    })
                {
                    return Err(ModelError::InvalidRequest(
                        "event kind must be a single ASCII catalog tag".into(),
                    ));
                }
                let rendered = crate::stream_text::render_ingest_event(event);
                total_bytes =
                    total_bytes
                        .checked_add(rendered.len())
                        .ok_or(ModelError::LimitExceeded {
                            what: "ingest text bytes",
                            limit: MAX_INGEST_TEXT_BYTES,
                            actual: usize::MAX,
                        })?;
                if total_bytes > MAX_INGEST_TEXT_BYTES {
                    return Err(ModelError::LimitExceeded {
                        what: "ingest text bytes",
                        limit: MAX_INGEST_TEXT_BYTES,
                        actual: total_bytes,
                    });
                }
                rendered_events.push(rendered);
            }
            let rendered: String = rendered_events.iter().map(String::as_str).collect();
            let tokens = self.tokenizer.encode(&rendered);
            if let Some(&bad) = tokens
                .iter()
                .find(|&&id| id as usize >= self.model.config.vocab_size)
            {
                return Err(ModelError::Backend(format!(
                    "tokenizer ID {bad} exceeds pinned model vocabulary"
                )));
            }
            prepared.push(PreparedBatch {
                agent: batch.agent.clone(),
                rendered_events,
                tokens,
                first_offset: batch.events.first().map(|event| event.offset),
                event_count: batch.events.len(),
            });
        }
        // The registry is locked only long enough to capture current entries.
        // Slow model work holds only the affected agents' locks, in stable order.
        let mut entries: Vec<_> = {
            let live = self.live.lock();
            prepared
                .iter()
                .map(|batch| {
                    live.get(&batch.agent)
                        .cloned()
                        .map(|entry| (batch.agent.clone(), entry))
                        .ok_or_else(|| ModelError::UnknownAgent(batch.agent.clone()))
                })
                .collect::<ModelResult<_>>()?
        };
        entries.sort_by(|left, right| left.0.cmp(&right.0));
        let mut guards: Vec<_> = entries.iter().map(|(_, entry)| entry.lock()).collect();
        for batch in &prepared {
            let index = entries
                .binary_search_by(|(agent, _)| agent.cmp(&batch.agent))
                .expect("prepared agent has a captured entry");
            let state = &guards[index].state;
            state
                .version
                .offset
                .checked_add(batch.event_count as u64)
                .ok_or_else(|| ModelError::InvalidRequest("event offset overflow".into()))?;
            if let Some(got) = batch.first_offset
                && got != state.version.offset
            {
                return Err(ModelError::OffsetGap {
                    agent: batch.agent.clone(),
                    expected: state.version.offset,
                    got,
                });
            }
            state
                .image
                .total_events
                .checked_add(batch.event_count as u64)
                .ok_or_else(|| {
                    ModelError::InvalidRequest("evidence image counter overflow".into())
                })?;
        }
        let mut staged: Vec<_> = guards.iter().map(|guard| guard.state.clone()).collect();
        for batch in &mut prepared {
            let index = entries
                .binary_search_by(|(agent, _)| agent.cmp(&batch.agent))
                .expect("prepared agent has a staged state");
            for token in &batch.tokens {
                self.model
                    .step(&mut staged[index].model, &mut guards[index].work, *token)
                    .map_err(cpu_error)?;
            }
            for event in batch.rendered_events.drain(..) {
                staged[index].image.append(event);
            }
            staged[index].version.offset += batch.event_count as u64;
        }
        // init/restore/drop can replace an entry while inference runs. Check
        // all identities before committing any state, or abort the entire call.
        let live = self.live.lock();
        for (agent, entry) in &entries {
            if !live
                .get(agent)
                .is_some_and(|current| Arc::ptr_eq(current, entry))
            {
                return Err(ModelError::UnknownAgent(agent.clone()));
            }
        }
        let versions: Vec<_> = prepared
            .iter()
            .map(|batch| {
                let index = entries
                    .binary_search_by(|(agent, _)| agent.cmp(&batch.agent))
                    .expect("prepared agent has a staged state");
                Ok(staged[index].version)
            })
            .collect();
        for (guard, state) in guards.iter_mut().zip(staged) {
            guard.state = state;
        }
        Ok(versions)
    }

    fn snapshot(&self, agent: &AgentId) -> ModelResult<Snapshot> {
        let entry = self
            .live
            .lock()
            .get(agent)
            .cloned()
            .ok_or_else(|| ModelError::UnknownAgent(agent.clone()))?;
        self.snapshot_from_entry(agent, &entry)
    }

    fn snapshot_from_entry(
        &self,
        agent: &AgentId,
        entry: &Arc<Mutex<AgentRuntime>>,
    ) -> ModelResult<Snapshot> {
        let state = {
            let runtime = entry.lock();
            self.require_current(agent, entry)?;
            runtime.state.clone()
        };
        let mut snapshots = self.snapshots.lock();
        if snapshots.items.len() >= MAX_SNAPSHOTS {
            return Err(ModelError::LimitExceeded {
                what: "native snapshots",
                limit: MAX_SNAPSHOTS,
                actual: snapshots.items.len() + 1,
            });
        }
        let id = SnapshotId(snapshots.next_snapshot);
        snapshots.next_snapshot = snapshots
            .next_snapshot
            .checked_add(1)
            .ok_or_else(|| ModelError::Backend("snapshot ID exhausted".into()))?;
        let version = state.version;
        snapshots.items.insert(
            id,
            Arc::new(SnapshotRuntime {
                agent: agent.clone(),
                state,
                work: Mutex::new(self.model.workspace()),
            }),
        );
        Ok(Snapshot {
            id,
            agent: agent.clone(),
            version,
        })
    }

    fn release(&self, id: SnapshotId) -> ModelResult<()> {
        self.snapshots
            .lock()
            .items
            .remove(&id)
            .map(|_| ())
            .ok_or(ModelError::UnknownSnapshot(id))
    }

    fn snapshot_state(&self, snapshot: &Snapshot) -> ModelResult<Arc<SnapshotRuntime>> {
        let snapshots = self.snapshots.lock();
        match snapshots.items.get(&snapshot.id) {
            Some(stored)
                if stored.agent == snapshot.agent && stored.state.version == snapshot.version =>
            {
                Ok(Arc::clone(stored))
            }
            _ => Err(ModelError::UnknownSnapshot(snapshot.id)),
        }
    }

    fn read(&self, snapshot: &Snapshot, question: &Question) -> ModelResult<StateRead> {
        if question.text.trim().is_empty() {
            return Err(ModelError::InvalidRequest("empty read question".into()));
        }
        if question.text.len() > MAX_QUESTION_BYTES {
            return Err(ModelError::LimitExceeded {
                what: "read question bytes",
                limit: MAX_QUESTION_BYTES,
                actual: question.text.len(),
            });
        }
        let stored = self.snapshot_state(snapshot)?;
        let mut state = stored.state.model.clone();
        let mut work = stored.work.lock();
        let suffix = crate::stream_text::render_read_suffix(&question.text);
        let tokens = self.tokenizer.encode(&suffix);
        let c = self.model.config.hidden_size;
        let mut features = vec![0.; 2 * c];
        for token in &tokens {
            let hidden = self
                .model
                .step(&mut state, &mut work, *token)
                .map_err(cpu_error)?;
            let (last, mean) = features.split_at_mut(c);
            last.copy_from_slice(hidden);
            for (sum, value) in mean.iter_mut().zip(hidden) {
                *sum += *value;
            }
        }
        for sum in &mut features[c..] {
            *sum /= tokens.len() as f32;
        }
        Ok(StateRead {
            version: snapshot.version,
            // As on the existing Python path, a read returns real RWKV last/mean
            // features; no untrained summary generator is claimed.
            summary: String::new(),
            features,
        })
    }

    fn validate_score(
        &self,
        snapshot: &Snapshot,
        request: &ScoreRequest,
    ) -> ModelResult<Arc<SnapshotRuntime>> {
        if request.candidates.is_empty() {
            return Err(ModelError::InvalidRequest("no decision candidates".into()));
        }
        if request.candidates.len() > self.info.limits.max_candidates {
            return Err(ModelError::LimitExceeded {
                what: "decision candidates",
                limit: self.info.limits.max_candidates,
                actual: request.candidates.len(),
            });
        }
        if request.packet.question.trim().is_empty() {
            return Err(ModelError::InvalidRequest("empty decision question".into()));
        }
        if request
            .view
            .as_ref()
            .is_some_and(|view| view.agent != snapshot.agent || view.self_.agent != snapshot.agent)
        {
            return Err(ModelError::InvalidRequest(
                "score view does not belong to the snapshot agent".into(),
            ));
        }
        let packet_bytes = request.packet.rendered_len();
        if packet_bytes > self.info.limits.max_packet_bytes {
            return Err(ModelError::LimitExceeded {
                what: "decision packet bytes",
                limit: self.info.limits.max_packet_bytes,
                actual: packet_bytes,
            });
        }
        let stored = self.snapshot_state(snapshot)?;
        let state = &stored.state;
        if state.image.omitted_events != 0 && request.candidates.len() > 1 {
            return Err(ModelError::InvalidRequest(
                "Clef evidence image omits earlier events; ranking without source evidence is forbidden".into(),
            ));
        }
        Ok(stored)
    }

    fn prepare_score(
        &self,
        snapshot: &Snapshot,
        request: &ScoreRequest,
    ) -> ModelResult<ValidatedScore> {
        let validated = self.validate_score(snapshot, request)?;
        if request.candidates.len() == 1 {
            return Ok(ValidatedScore::Determined(CandidateScores {
                kind: self.info.kind,
                version: snapshot.version,
                scores: vec![CandidateScore {
                    index: 0,
                    score: 0.,
                    softmax_over_candidates: 1.,
                }],
                component_scores: None,
                fusion: None,
                djev_ms: None,
                untrained_kinds: None,
            }));
        }
        Ok(ValidatedScore::Joint(validated))
    }

    fn score_state_from_validated(
        &self,
        snapshot: &Snapshot,
        request: &ScoreRequest,
        stored: &SnapshotRuntime,
    ) -> ModelResult<String> {
        let state = &stored.state;
        serde_json::to_string(&serde_json::json!({
            "agent": snapshot.agent,
            "version": state.version,
            "current_evidence_image": state.image,
            "packet": request.packet,
            "view": request.view,
            "native_model": self.info.revisions.model,
        }))
        .map_err(|e| ModelError::Backend(format!("encoding Clef state: {e}")))
    }

    fn checkpoint(&self, agent: &AgentId) -> ModelResult<StateCheckpoint> {
        let entry = self
            .live
            .lock()
            .get(agent)
            .cloned()
            .ok_or_else(|| ModelError::UnknownAgent(agent.clone()))?;
        self.checkpoint_from_entry(agent, &entry)
    }

    fn checkpoint_from_entry(
        &self,
        agent: &AgentId,
        entry: &Arc<Mutex<AgentRuntime>>,
    ) -> ModelResult<StateCheckpoint> {
        let runtime = entry.lock();
        self.require_current(agent, entry)?;
        let state = &runtime.state;
        Ok(StateCheckpoint {
            agent: agent.clone(),
            kind: self.info.kind,
            revisions: self.info.revisions.clone(),
            version: state.version,
            state: checkpoint_bytes(state)?,
        })
    }

    fn restore(&self, checkpoint: &StateCheckpoint) -> ModelResult<StateVersion> {
        check_checkpoint_compat(&self.info, checkpoint)?;
        let max_state_bytes = self.info.state_bytes_per_agent() as usize
            + MAX_IMAGE_BYTES
            + 8192
            + Sha256::output_size();
        if checkpoint.state.len() > max_state_bytes {
            return Err(ModelError::CorruptCheckpoint(
                "native state exceeds bounded shape".into(),
            ));
        }
        let state: AgentState = decode_checkpoint(&checkpoint.state)?;
        if state.version != checkpoint.version
            || state.image.recent_bytes > MAX_IMAGE_BYTES
            || state.image.total_events != state.version.offset
            || state
                .image
                .omitted_events
                .checked_add(state.image.recent_events.len() as u64)
                != Some(state.image.total_events)
            || state
                .image
                .recent_events
                .iter()
                .map(String::len)
                .sum::<usize>()
                != state.image.recent_bytes
            || !self.model.valid_state(&state.model)
            || state.model.layers.iter().any(|layer| {
                layer
                    .att_shift
                    .iter()
                    .chain(&layer.ffn_shift)
                    .chain(layer.recurrent.matrix())
                    .any(|value| !value.is_finite())
            })
        {
            return Err(ModelError::CorruptCheckpoint(
                "native state version, shape or evidence image disagree".into(),
            ));
        }
        let version = state.version;
        self.live.lock().insert(
            checkpoint.agent.clone(),
            Arc::new(Mutex::new(AgentRuntime {
                state,
                work: self.model.workspace(),
            })),
        );
        Ok(version)
    }

    fn drop_state(&self, agent: &AgentId) {
        self.live.lock().remove(agent);
    }

    fn state_digest(&self, agent: &AgentId) -> ModelResult<String> {
        let entry = self
            .live
            .lock()
            .get(agent)
            .cloned()
            .ok_or_else(|| ModelError::UnknownAgent(agent.clone()))?;
        let runtime = entry.lock();
        self.require_current(agent, &entry)?;
        Ok(blake3::hash(&checkpoint_bytes(&runtime.state)?)
            .to_hex()
            .to_string())
    }

    fn require_current(
        &self,
        agent: &AgentId,
        entry: &Arc<Mutex<AgentRuntime>>,
    ) -> ModelResult<()> {
        if self
            .live
            .lock()
            .get(agent)
            .is_some_and(|current| Arc::ptr_eq(current, entry))
        {
            Ok(())
        } else {
            Err(ModelError::Backend(format!(
                "live state for {agent} was replaced during capture"
            )))
        }
    }
}

fn checkpoint_bytes(state: &AgentState) -> ModelResult<Vec<u8>> {
    let encoded = postcard::to_stdvec(state)
        .map_err(|e| ModelError::Backend(format!("serializing native state: {e}")))?;
    let mut hash = Sha256::new();
    hash.update(CHECKPOINT_DOMAIN);
    hash.update(&encoded);
    let mut bytes = Vec::with_capacity(Sha256::output_size() + encoded.len());
    bytes.extend_from_slice(&hash.finalize());
    bytes.extend_from_slice(&encoded);
    Ok(bytes)
}

fn decode_checkpoint(bytes: &[u8]) -> ModelResult<AgentState> {
    let (digest, encoded) = bytes
        .split_at_checked(Sha256::output_size())
        .ok_or_else(|| ModelError::CorruptCheckpoint("missing content digest".into()))?;
    let mut hash = Sha256::new();
    hash.update(CHECKPOINT_DOMAIN);
    hash.update(encoded);
    if hash.finalize().as_slice() != digest {
        return Err(ModelError::CorruptCheckpoint(
            "content digest differs".into(),
        ));
    }
    let state: AgentState =
        postcard::from_bytes(encoded).map_err(|e| ModelError::CorruptCheckpoint(e.to_string()))?;
    if postcard::to_stdvec(&state).map_err(|e| ModelError::CorruptCheckpoint(e.to_string()))?
        != encoded
    {
        return Err(ModelError::CorruptCheckpoint(
            "noncanonical native state bytes".into(),
        ));
    }
    Ok(state)
}

fn cpu_error(error: CpuError) -> ModelError {
    ModelError::Backend(format!("pinned G1j execution: {error}"))
}

fn clef_error(error: ClefError) -> ModelError {
    match error {
        ClefError::SchemaTooLarge { fixed, limit } => ModelError::LimitExceeded {
            what: "Clef joint schema tokens",
            actual: fixed,
            limit,
        },
        ClefError::StateTooLarge { state, available } => ModelError::LimitExceeded {
            what: "Clef state tokens",
            actual: state,
            limit: available,
        },
        ClefError::Identity(message) => ModelError::Attestation(message),
        ClefError::Request(message) => ModelError::InvalidRequest(message),
        other => ModelError::DecisionService(other.to_string()),
    }
}

fn choice_scores(choice: Choice) -> Vec<CandidateScore> {
    // Clef returns four-decimal conditional probabilities. Honor its chosen
    // option when rounding obscures the true winner, even if the first
    // candidate in caller order ties it after rounding.
    let chosen = choice.chosen;
    let mut scores: Vec<_> = choice
        .probabilities
        .into_iter()
        .enumerate()
        .map(|(index, probability)| CandidateScore {
            index,
            score: probability.max(1e-9).ln() + if index == chosen { 1e-6 } else { 0. },
            softmax_over_candidates: 0.,
        })
        .collect();
    let maximum = scores
        .iter()
        .map(|s| s.score)
        .fold(f32::NEG_INFINITY, f32::max);
    let sum: f32 = scores.iter().map(|s| (s.score - maximum).exp()).sum();
    for score in &mut scores {
        score.softmax_over_candidates = (score.score - maximum).exp() / sum;
    }
    scores
}

#[async_trait]
impl InferenceBackend for NativeG1jClefBackend {
    fn info(&self) -> &BackendInfo {
        &self.engine.info
    }

    async fn init_state(&self, agent: &AgentId, epoch: u64) -> ModelResult<StateVersion> {
        self.engine.init_state(agent, epoch)
    }

    async fn ingest(&self, batches: &[IngestBatch]) -> ModelResult<Vec<ModelResult<StateVersion>>> {
        if batches
            .iter()
            .flat_map(|batch| &batch.events)
            .any(|event| event.latent.is_some())
        {
            return Err(ModelError::Unsupported("ingest latent"));
        }
        self.engine.ingest(batches)
    }

    async fn snapshot(&self, agent: &AgentId) -> ModelResult<Snapshot> {
        self.engine.snapshot(agent)
    }

    async fn release(&self, snapshot: SnapshotId) -> ModelResult<()> {
        self.engine.release(snapshot)
    }

    async fn read(&self, snapshot: &Snapshot, question: &Question) -> ModelResult<StateRead> {
        self.engine.read(snapshot, question)
    }

    async fn score(
        &self,
        snapshot: &Snapshot,
        request: &ScoreRequest,
    ) -> ModelResult<CandidateScores> {
        let validated = match self.engine.prepare_score(snapshot, request)? {
            ValidatedScore::Determined(scores) => return Ok(scores),
            ValidatedScore::Joint(validated) => validated,
        };
        let state = self
            .engine
            .score_state_from_validated(snapshot, request, &validated)?;
        let scores = choice_scores(
            self.clef
                .choose(&state, &request.candidates)
                .await
                .map_err(clef_error)?,
        );
        Ok(CandidateScores {
            kind: self.engine.info.kind,
            version: snapshot.version,
            scores,
            component_scores: None,
            fusion: None,
            djev_ms: None,
            untrained_kinds: None,
        })
    }

    async fn checkpoint(&self, agent: &AgentId) -> ModelResult<StateCheckpoint> {
        self.engine.checkpoint(agent)
    }

    async fn restore(&self, checkpoint: &StateCheckpoint) -> ModelResult<StateVersion> {
        self.engine.restore(checkpoint)
    }

    async fn drop_state(&self, agent: &AgentId) -> ModelResult<()> {
        self.engine.drop_state(agent);
        Ok(())
    }

    async fn state_digest(&self, agent: &AgentId) -> ModelResult<Option<String>> {
        self.engine.state_digest(agent).map(Some)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn engine() -> NativeStateEngine<crate::rwkv7_cpu::tests::TinyWeights> {
        NativeStateEngine::new(
            crate::rwkv7_cpu::tests::tiny_backend_model(),
            RwkvTokenizer::synthetic(),
            "source-bound-test-identity",
        )
        .unwrap()
    }

    fn event(agent: &AgentId, offset: u64, text: &str) -> IngestBatch {
        IngestBatch {
            agent: agent.clone(),
            events: vec![IngestEvent {
                offset,
                kind: "finding".into(),
                text: text.into(),
                latent: None,
            }],
        }
    }

    #[test]
    fn live_offsets_snapshot_read_checkpoint_replay_and_fork_are_independent() {
        let engine = engine();
        let a = AgentId::new("a");
        let b = AgentId::new("b");
        assert_eq!(
            engine.init_state(&a, 3).unwrap(),
            StateVersion {
                epoch: 3,
                offset: 0
            }
        );
        assert_eq!(
            engine.ingest(&[event(&a, 0, "stable")]).unwrap()[0],
            Ok(StateVersion {
                epoch: 3,
                offset: 1
            })
        );
        let old = engine.snapshot(&a).unwrap();
        let saved_read = engine
            .read(
                &old,
                &Question {
                    text: "stable".into(),
                },
            )
            .unwrap();
        let saved = engine.checkpoint(&a).unwrap();
        assert_eq!(
            engine.ingest(&[event(&a, 1, "drift")]).unwrap()[0],
            Ok(StateVersion {
                epoch: 3,
                offset: 2
            })
        );
        let current = engine.snapshot(&a).unwrap();
        let current_read = engine
            .read(
                &current,
                &Question {
                    text: "stable".into(),
                },
            )
            .unwrap();
        assert_eq!(
            saved_read.version,
            StateVersion {
                epoch: 3,
                offset: 1
            }
        );
        assert_ne!(saved_read.features, current_read.features);
        assert_eq!(
            engine
                .read(
                    &old,
                    &Question {
                        text: "stable".into()
                    }
                )
                .unwrap(),
            saved_read
        );

        let mut fork = saved.clone();
        fork.agent = b.clone();
        assert_eq!(engine.restore(&fork).unwrap(), saved.version);
        assert_ne!(
            engine.state_digest(&a).unwrap(),
            engine.state_digest(&b).unwrap()
        );
        assert_eq!(engine.restore(&saved).unwrap(), saved.version);
        assert_eq!(
            engine.state_digest(&a).unwrap(),
            engine.state_digest(&b).unwrap()
        );
        let expected = engine.ingest(&[event(&a, 1, "drift")]).unwrap()[0]
            .clone()
            .unwrap();
        assert_eq!(
            engine.ingest(&[event(&b, 1, "drift")]).unwrap()[0],
            Ok(expected)
        );
        assert_eq!(
            engine.state_digest(&a).unwrap(),
            engine.state_digest(&b).unwrap()
        );
        assert_eq!(
            engine
                .read(
                    &old,
                    &Question {
                        text: "stable".into()
                    }
                )
                .unwrap(),
            saved_read
        );
        engine.release(old.id).unwrap();
        assert!(matches!(
            engine.read(
                &old,
                &Question {
                    text: "stable".into()
                }
            ),
            Err(ModelError::UnknownSnapshot(_))
        ));
    }

    #[test]
    fn invalid_offsets_and_untrusted_checkpoint_leave_live_state_unchanged() {
        let engine = engine();
        let agent = AgentId::new("a");
        engine.init_state(&agent, 9).unwrap();
        let good = engine.checkpoint(&agent).unwrap();
        let original = engine.state_digest(&agent).unwrap();
        assert!(matches!(
            engine.ingest(&[event(&agent, 1, "gap")]),
            Err(ModelError::OffsetGap {
                expected: 0,
                got: 1,
                ..
            })
        ));
        let mut invalid = good.clone();
        invalid.state[33] ^= 1;
        assert!(matches!(
            engine.restore(&invalid),
            Err(ModelError::CorruptCheckpoint(_))
        ));
        let mut malformed = decode_checkpoint(&good.state).unwrap();
        malformed.model.layers[0].att_shift.pop();
        invalid.state = checkpoint_bytes(&malformed).unwrap();
        assert!(matches!(
            engine.restore(&invalid),
            Err(ModelError::CorruptCheckpoint(_))
        ));
        let mut wrong_revision = good.clone();
        wrong_revision.revisions.tokenizer.push_str("-changed");
        assert!(matches!(
            engine.restore(&wrong_revision),
            Err(ModelError::RevisionMismatch { .. })
        ));
        let mut wrong_kind = good;
        wrong_kind.kind = BackendKind::Reference;
        assert!(matches!(
            engine.restore(&wrong_kind),
            Err(ModelError::KindMismatch { .. })
        ));
        let mut oversized_kind = event(&agent, 0, "not applied");
        oversized_kind.events[0].kind = "x".repeat(257);
        assert!(matches!(
            engine.ingest(&[oversized_kind]),
            Err(ModelError::LimitExceeded {
                what: "event kind bytes",
                ..
            })
        ));
        assert_eq!(engine.state_digest(&agent).unwrap(), original);
    }

    #[test]
    fn aggregate_text_cap_remains_enforced_below_individual_advertised_limits() {
        let engine = engine();
        let agent = AgentId::new("aggregate");
        engine.init_state(&agent, 0).unwrap();
        let before = engine.state_digest(&agent).unwrap();
        let batches = [IngestBatch {
            agent: agent.clone(),
            events: (0..16)
                .map(|offset| IngestEvent {
                    offset,
                    kind: "finding".into(),
                    text: "x".repeat(engine.info.limits.max_event_bytes),
                    latent: None,
                })
                .collect(),
        }];
        assert_eq!(engine.info.limits.max_ingest_events, 4096);
        assert_eq!(engine.info.limits.max_ingest_text_bytes, Some(256 * 1024));
        assert!(matches!(
            engine.ingest(&batches),
            Err(ModelError::LimitExceeded { what: "ingest text bytes", limit: 262_144, actual })
                if actual > 262_144
        ));
        assert_eq!(engine.state_digest(&agent).unwrap(), before);
    }

    #[test]
    fn clef_state_includes_current_evidence_packet_and_authentic_snapshot() {
        let engine = engine();
        let a = AgentId::new("a");
        engine.init_state(&a, 0).unwrap();
        engine.ingest(&[event(&a, 0, "phase stable")]).unwrap();
        let snapshot = engine.snapshot(&a).unwrap();
        let request = ScoreRequest {
            packet: DecisionPacket {
                question: "next step?".into(),
                ..Default::default()
            },
            candidates: vec![
                CandidateAction::new("wait", "Wait"),
                CandidateAction::new("observe", "Observe"),
            ],
            view: None,
        };
        let validated = engine.validate_score(&snapshot, &request).unwrap();
        let state: serde_json::Value = serde_json::from_str(
            &engine
                .score_state_from_validated(&snapshot, &request, &validated)
                .unwrap(),
        )
        .unwrap();
        assert_eq!(
            state["current_evidence_image"]["recent_events"][0],
            "[0] finding: phase stable\n"
        );
        assert_eq!(state["packet"]["question"], "next step?");
        let mut mismatched = request.clone();
        mismatched.view = Some(ScoreView {
            agent: AgentId::new("other"),
            task_id: "task".into(),
            actor: "worker".into(),
            self_: ViewAgent {
                agent: AgentId::new("other"),
                role: "worker".into(),
                responsibilities: Vec::new(),
                holdings: Vec::new(),
            },
            peers: Vec::new(),
        });
        assert!(matches!(
            engine.validate_score(&snapshot, &mismatched),
            Err(ModelError::InvalidRequest(_))
        ));
        let mut forged = snapshot;
        forged.agent = AgentId::new("other");
        assert!(matches!(
            engine.validate_score(&forged, &request),
            Err(ModelError::UnknownSnapshot(_))
        ));
    }

    #[test]
    fn rounded_clef_tie_keeps_attested_choice_and_finite_softmax() {
        let scores = choice_scores(Choice {
            option_ids: vec!["first".into(), "second".into()],
            probabilities: vec![0.5, 0.5],
            chosen: 1,
            input_tokens: 42,
        });
        assert!(scores[1].score > scores[0].score);
        assert_eq!(scores[1].index, 1);
        assert!(
            (scores
                .iter()
                .map(|score| score.softmax_over_candidates)
                .sum::<f32>()
                - 1.)
                .abs()
                < 1e-6
        );
    }

    /// Each score-request rule refuses by its own message beside its accepted edge (the test
    /// above changes both view agents at once, so the first clause answered for the second).
    #[test]
    fn each_score_request_rule_refuses_at_its_own_edge() {
        let engine = engine();
        let a = AgentId::new("a");
        engine.init_state(&a, 0).unwrap();
        engine.ingest(&[event(&a, 0, "phase stable")]).unwrap();
        let snapshot = engine.snapshot(&a).unwrap();
        let options = |n: usize| {
            (0..n)
                .map(|i| CandidateAction::new("wait", format!("Wait {i}")))
                .collect::<Vec<_>>()
        };
        let packet = |question: &str| DecisionPacket {
            question: question.into(),
            ..Default::default()
        };
        let request = |question: &str, candidates| ScoreRequest {
            packet: packet(question),
            candidates,
            view: None,
        };
        let invalid = |r: &ScoreRequest| match engine.validate_score(&snapshot, r) {
            Err(ModelError::InvalidRequest(m)) => m,
            Err(e) => panic!("{e:?}"),
            Ok(_) => panic!("accepted"),
        };
        let limits = engine.info.limits.clone();

        let max = limits.max_candidates;
        engine
            .validate_score(&snapshot, &request("next?", options(max)))
            .unwrap();
        assert!(matches!(
            engine.validate_score(&snapshot, &request("next?", options(max + 1))),
            Err(ModelError::LimitExceeded { what: "decision candidates", limit, actual })
                if limit == max && actual == max + 1
        ));
        assert_eq!(invalid(&request("next?", vec![])), "no decision candidates");
        assert_eq!(
            invalid(&request(" \n", options(2))),
            "empty decision question"
        );

        let fixed = packet("x").rendered_len() - 1;
        let fill = limits.max_packet_bytes - fixed;
        assert_eq!(
            packet(&"x".repeat(fill)).rendered_len(),
            limits.max_packet_bytes
        );
        engine
            .validate_score(&snapshot, &request(&"x".repeat(fill), options(2)))
            .unwrap();
        assert!(matches!(
            engine.validate_score(&snapshot, &request(&"x".repeat(fill + 1), options(2))),
            Err(ModelError::LimitExceeded {
                what: "decision packet bytes",
                ..
            })
        ));

        let view = |agent: &AgentId, self_agent: &AgentId| ScoreView {
            agent: agent.clone(),
            task_id: "task".into(),
            actor: "worker".into(),
            self_: ViewAgent {
                agent: self_agent.clone(),
                role: "worker".into(),
                responsibilities: Vec::new(),
                holdings: Vec::new(),
            },
            peers: Vec::new(),
        };
        let other = AgentId::new("other");
        let with_view = |v| ScoreRequest {
            view: Some(v),
            ..request("next?", options(2))
        };
        engine
            .validate_score(&snapshot, &with_view(view(&a, &a)))
            .unwrap();
        for v in [view(&other, &a), view(&a, &other)] {
            assert_eq!(
                invalid(&with_view(v)),
                "score view does not belong to the snapshot agent"
            );
        }
    }

    #[test]
    fn sole_legal_action_scores_without_joint_service_but_still_checks_snapshot() {
        let engine = engine();
        let a = AgentId::new("sole");
        engine.init_state(&a, 6).unwrap();
        engine
            .ingest(&[event(&a, 0, "lookup found no local evidence")])
            .unwrap();
        let snapshot = engine.snapshot(&a).unwrap();
        let request = ScoreRequest {
            packet: DecisionPacket {
                question: "Finish the lookup?".into(),
                ..Default::default()
            },
            candidates: vec![CandidateAction::new("complete", "Finish lookup")],
            view: None,
        };
        let ValidatedScore::Determined(result) = engine.prepare_score(&snapshot, &request).unwrap()
        else {
            panic!("one action must not need a Clef request")
        };
        assert_eq!(
            result.version,
            StateVersion {
                epoch: 6,
                offset: 1
            }
        );
        assert_eq!(result.scores.len(), 1);
        assert_eq!(result.scores[0].index, 0);
        assert_eq!(result.scores[0].score, 0.);
        assert_eq!(result.scores[0].softmax_over_candidates, 1.);
        engine.ingest(&[event(&a, 1, &"x".repeat(4096))]).unwrap();
        let incomplete = engine.snapshot(&a).unwrap();
        let ValidatedScore::Determined(after_rollover) =
            engine.prepare_score(&incomplete, &request).unwrap()
        else {
            panic!("one legal action does not require an evidence-based ranking")
        };
        assert_eq!(after_rollover.version.offset, 2);
        assert_eq!(after_rollover.scores[0].softmax_over_candidates, 1.);
        let mut forged = snapshot.clone();
        forged.version.offset += 1;
        assert!(matches!(
            engine.prepare_score(&forged, &request),
            Err(ModelError::UnknownSnapshot(_))
        ));
        assert!(matches!(
            engine.prepare_score(
                &snapshot,
                &ScoreRequest {
                    candidates: Vec::new(),
                    ..request
                }
            ),
            Err(ModelError::InvalidRequest(_))
        ));
    }

    #[test]
    fn snapshot_limit_recovers_after_release_without_discarding_live_state() {
        let engine = engine();
        let agent = AgentId::new("bounded");
        engine.init_state(&agent, 1).unwrap();
        let snapshots: Vec<_> = (0..MAX_SNAPSHOTS)
            .map(|_| engine.snapshot(&agent).unwrap())
            .collect();
        assert!(matches!(
            engine.snapshot(&agent),
            Err(ModelError::LimitExceeded {
                what: "native snapshots",
                ..
            })
        ));
        engine.release(snapshots[0].id).unwrap();
        let recovered = engine.snapshot(&agent).unwrap();
        assert_eq!(
            recovered.version,
            StateVersion {
                epoch: 1,
                offset: 0
            }
        );
    }

    #[test]
    fn atomic_call_rejects_duplicate_agents_late_offset_and_mid_token_failure() {
        let engine = engine();
        let a = AgentId::new("a");
        let b = AgentId::new("b");
        engine.init_state(&a, 2).unwrap();
        engine.init_state(&b, 2).unwrap();
        let before_a = engine.state_digest(&a).unwrap();
        let before_b = engine.state_digest(&b).unwrap();
        assert!(matches!(
            engine.ingest(&[event(&a, 0, "first"), event(&a, 0, "duplicate")]),
            Err(ModelError::InvalidRequest(_))
        ));
        assert!(matches!(
            engine.ingest(&[event(&a, 0, "first"), event(&b, 1, "gap")]),
            Err(ModelError::OffsetGap { agent, expected: 0, got: 1 }) if agent == b
        ));
        assert_eq!(engine.state_digest(&a).unwrap(), before_a);
        assert_eq!(engine.state_digest(&b).unwrap(), before_b);

        let failing = NativeStateEngine::new(
            crate::rwkv7_cpu::tests::tiny_backend_model_fails_after_first_layer(),
            RwkvTokenizer::synthetic(),
            "source-bound-test-identity",
        )
        .unwrap();
        failing.init_state(&a, 2).unwrap();
        failing.init_state(&b, 2).unwrap();
        let before_a = failing.state_digest(&a).unwrap();
        let before_b = failing.state_digest(&b).unwrap();
        assert!(matches!(
            failing.ingest(&[event(&a, 0, "first"), event(&b, 0, "second")]),
            Err(ModelError::Backend(_))
        ));
        assert_eq!(failing.state_digest(&a).unwrap(), before_a);
        assert_eq!(failing.state_digest(&b).unwrap(), before_b);
    }

    #[test]
    fn one_agent_read_does_not_serialize_another_agents_ingest() {
        use std::sync::mpsc;
        use std::time::Duration;

        let engine = engine();
        let a = AgentId::new("a");
        let b = AgentId::new("b");
        engine.init_state(&a, 0).unwrap();
        engine.init_state(&b, 0).unwrap();
        let a_entry = engine.live.lock().get(&a).cloned().unwrap();
        let held = a_entry.lock();
        std::thread::scope(|scope| {
            let (send, recv) = mpsc::channel();
            let engine_ref = &engine;
            let b_ref = &b;
            scope.spawn(move || {
                let _ = send.send(engine_ref.ingest(&[event(b_ref, 0, "independent")]));
            });
            let result = recv.recv_timeout(Duration::from_secs(10));
            drop(held);
            assert!(
                matches!(result, Ok(Ok(_))),
                "unrelated agent was serialized: {result:?}"
            );
        });
        assert_eq!(engine.checkpoint(&b).unwrap().version.offset, 1);
    }

    #[test]
    fn oversized_event_evicts_all_prior_evidence_without_breaking_restore() {
        let engine = engine();
        let agent = AgentId::new("oversized");
        engine.init_state(&agent, 3).unwrap();
        for (offset, text) in [
            "first".into(),
            "second".into(),
            "x".repeat(4096),
            "last".into(),
        ]
        .into_iter()
        .enumerate()
        {
            engine
                .ingest(&[event(&agent, offset as u64, &text)])
                .unwrap();
        }
        let checkpoint = engine.checkpoint(&agent).unwrap();
        let image = decode_checkpoint(&checkpoint.state).unwrap().image;
        assert_eq!(image.total_events, 4);
        assert_eq!(image.omitted_events, 3);
        assert_eq!(image.recent_events, vec!["[3] finding: last\n"]);
        let fork = AgentId::new("restored");
        let mut replay = checkpoint;
        replay.agent = fork.clone();
        assert_eq!(
            engine.restore(&replay).unwrap(),
            StateVersion {
                epoch: 3,
                offset: 4
            }
        );
        assert_eq!(
            engine.state_digest(&agent).unwrap(),
            engine.state_digest(&fork).unwrap()
        );
        let snapshot = engine.snapshot(&fork).unwrap();
        let request = ScoreRequest {
            packet: DecisionPacket {
                question: "What was the first event?".into(),
                ..Default::default()
            },
            candidates: vec![
                CandidateAction::new("wait", "Wait"),
                CandidateAction::new("observe", "Observe"),
            ],
            view: None,
        };
        assert!(matches!(
            engine.validate_score(&snapshot, &request),
            Err(ModelError::InvalidRequest(message)) if message.contains("omits earlier events")
        ));
        engine.ingest(&[event(&fork, 4, "continued")]).unwrap();
        assert_eq!(engine.checkpoint(&fork).unwrap().version.offset, 5);
    }

    #[test]
    fn replacing_an_agent_invalidates_a_captured_runtime_pointer() {
        let engine = engine();
        let agent = AgentId::new("replaced");
        engine.init_state(&agent, 1).unwrap();
        let old = engine.live.lock().get(&agent).cloned().unwrap();
        engine.init_state(&agent, 2).unwrap();
        assert!(matches!(
            engine.snapshot_from_entry(&agent, &old),
            Err(ModelError::Backend(_))
        ));
        assert!(matches!(
            engine.checkpoint_from_entry(&agent, &old),
            Err(ModelError::Backend(_))
        ));
        assert_eq!(engine.snapshot(&agent).unwrap().version.epoch, 2);
        assert_eq!(engine.checkpoint(&agent).unwrap().version.epoch, 2);
        engine.drop_state(&agent);
        assert!(matches!(
            engine.snapshot_from_entry(&agent, &old),
            Err(ModelError::Backend(_))
        ));
    }

    #[test]
    fn recurrent_state_advances_after_evidence_image_rolls_over() {
        let engine = engine();
        let agent = AgentId::new("long");
        engine.init_state(&agent, 4).unwrap();
        for offset in 0..80 {
            engine
                .ingest(&[event(&agent, offset, &"z".repeat(128))])
                .unwrap();
        }
        let checkpoint = engine.checkpoint(&agent).unwrap();
        assert_eq!(
            checkpoint.version,
            StateVersion {
                epoch: 4,
                offset: 80
            }
        );
        let state = decode_checkpoint(&checkpoint.state).unwrap();
        assert!(state.image.omitted_events > 0);
        assert_eq!(state.image.total_events, 80);
        assert!(state.image.recent_bytes <= MAX_IMAGE_BYTES);
        let snapshot = engine.snapshot(&agent).unwrap();
        let request = ScoreRequest {
            packet: DecisionPacket {
                question: "What happened earlier?".into(),
                ..Default::default()
            },
            candidates: vec![
                CandidateAction::new("wait", "Wait"),
                CandidateAction::new("observe", "Observe"),
            ],
            view: None,
        };
        assert!(matches!(
            engine.validate_score(&snapshot, &request),
            Err(ModelError::InvalidRequest(message)) if message.contains("omits earlier events")
        ));
        let fork = AgentId::new("fork");
        let mut forked = checkpoint;
        forked.agent = fork.clone();
        engine.restore(&forked).unwrap();
        assert_eq!(
            engine.state_digest(&agent).unwrap(),
            engine.state_digest(&fork).unwrap()
        );
        engine.ingest(&[event(&agent, 80, "continued")]).unwrap();
        assert_ne!(
            engine.state_digest(&agent).unwrap(),
            engine.state_digest(&fork).unwrap()
        );
    }

    #[test]
    fn backend_accelerator_hooks_and_cuda_opt_in() {
        let mut engine = engine();
        assert!(!engine.accelerator().is_cuda());

        let acc_auto = Rwkv7Accelerator::from_use_cuda(true).unwrap();
        engine.set_accelerator(acc_auto);
        assert_eq!(engine.accelerator().mode(), swarm_cuda::BackendMode::Auto);

        let acc_cpu = Rwkv7Accelerator::from_use_cuda(false).unwrap();
        engine.set_accelerator(acc_cpu);
        assert!(!engine.accelerator().is_cuda());
        assert_eq!(engine.accelerator().mode(), swarm_cuda::BackendMode::Cpu);
    }
}
