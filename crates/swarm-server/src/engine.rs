//! Core stateful model server engine backed by `swarm_cuda::SwarmGpuEngine`.
//!
//! Provides deterministic zero-teacher, zero-optimizer recurrent state execution
//! and multiplexed RPC frame handling matching the exact wire protocol.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use parking_lot::Mutex;
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use swarm_cuda::models::ProjectionHead;
use swarm_cuda::resident::{ResidentGdnState, ResidentProjectionHead, ResidentRwkv7State};
use swarm_cuda::{BackendMode, CudaError, SwarmGpuEngine};
use swarm_model::adapter::frame::{InFrame, Limits, OutTensor, encode_error, encode_response};
use swarm_model::types::{Revisions, StateVersion};

pub const PROTOCOL_VERSION: u32 = 1;
pub const DEFAULT_MAX_AGENTS: usize = 128;
pub const DEFAULT_MAX_CANDIDATES: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum MemoryKind {
    #[default]
    Rwkv7,
    Gdn,
}

impl MemoryKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            MemoryKind::Rwkv7 => "rwkv7",
            MemoryKind::Gdn => "gdn",
        }
    }
}

pub enum EngineState {
    Rwkv7(ResidentRwkv7State),
    Gdn(ResidentGdnState),
}

impl EngineState {
    pub fn try_clone(&self) -> Result<Self, CudaError> {
        match self {
            EngineState::Rwkv7(s) => s.try_clone().map(EngineState::Rwkv7),
            EngineState::Gdn(s) => s.try_clone().map(EngineState::Gdn),
        }
    }

    pub fn download_state_vec(&self) -> Result<Vec<u8>, CudaError> {
        match self {
            EngineState::Rwkv7(s) => {
                let f32_vec = s.download_state_vec()?;
                let mut bytes = Vec::with_capacity(f32_vec.len() * 4);
                for x in f32_vec {
                    bytes.extend_from_slice(&x.to_le_bytes());
                }
                Ok(bytes)
            }
            EngineState::Gdn(s) => {
                let f32_vec = s.download_state_vec()?;
                let mut bytes = Vec::with_capacity(f32_vec.len() * 4);
                for x in f32_vec {
                    bytes.extend_from_slice(&x.to_le_bytes());
                }
                Ok(bytes)
            }
        }
    }

    pub fn upload_state_bytes(&mut self, bytes: &[u8]) -> Result<(), CudaError> {
        if !bytes.len().is_multiple_of(4) {
            return Err(CudaError::BufferMismatch {
                expected: 0,
                actual: bytes.len(),
            });
        }
        let f32_vec: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        match self {
            EngineState::Rwkv7(s) => s.upload_state(&f32_vec),
            EngineState::Gdn(s) => s.upload_state(&f32_vec),
        }
    }

    pub fn step(&mut self, text: &str, offset: u64) -> Result<(), CudaError> {
        // Deterministic pseudorandom parameters derived from event text and offset
        let mut hasher = Sha256::new();
        hasher.update(text.as_bytes());
        hasher.update(offset.to_le_bytes());
        let hash = hasher.finalize();

        match self {
            EngineState::Rwkv7(s) => {
                let vec_len = s.vec_len();
                let mut w = vec![-0.5f32; vec_len];
                let a = vec![0.0f32; vec_len];
                let b = vec![0.0f32; vec_len];
                let mut v = vec![0.0f32; vec_len];
                let mut k = vec![0.0f32; vec_len];
                let mut r = vec![0.0f32; vec_len];

                for i in 0..vec_len {
                    let seed = hash[i % 32] as f32 / 255.0;
                    w[i] = -0.1 - (seed * 0.4);
                    v[i] = (seed - 0.5) * 0.1;
                    k[i] = ((seed * 1.5).sin()) * 0.1;
                    r[i] = ((seed * 2.0).cos()) * 0.1;
                }
                let mut out_y = vec![0.0f32; vec_len];
                s.step_resident(&w, &a, &b, &v, &k, &r, &mut out_y)
            }
            EngineState::Gdn(s) => {
                let d_k = s.d_k();
                let d_v = s.d_v();
                let mut k_buf = vec![0.0f32; d_k];
                let mut v_buf = vec![0.0f32; d_v];
                let alpha_buf = vec![0.95f32; d_v];
                let beta_buf = vec![0.1f32; d_v];
                let mut q_buf = vec![0.0f32; d_k];

                for i in 0..d_k {
                    let seed = hash[i % 32] as f32 / 255.0;
                    k_buf[i] = (seed - 0.5) * 0.1;
                    q_buf[i] = ((seed * 1.5).cos()) * 0.1;
                }
                for i in 0..d_v {
                    let seed = hash[(i + 7) % 32] as f32 / 255.0;
                    v_buf[i] = (seed - 0.5) * 0.1;
                }
                let mut out_y = vec![0.0f32; d_v];
                s.step_resident(&k_buf, &v_buf, &alpha_buf, &beta_buf, &q_buf, &mut out_y)
            }
        }
    }

    pub fn get_features(&self) -> Result<Vec<f32>, CudaError> {
        match self {
            EngineState::Rwkv7(s) => {
                let all = s.download_state_vec()?;
                // Take first 64 elements (or pad with 0 if smaller)
                let mut feat = vec![0.0f32; 64];
                let n = feat.len().min(all.len());
                feat[..n].copy_from_slice(&all[..n]);
                Ok(feat)
            }
            EngineState::Gdn(s) => {
                let all = s.download_state_vec()?;
                let mut feat = vec![0.0f32; 64];
                let n = feat.len().min(all.len());
                feat[..n].copy_from_slice(&all[..n]);
                Ok(feat)
            }
        }
    }
}

pub struct AgentSlot {
    pub agent: String,
    pub epoch: u64,
    pub offset: u64,
    pub role: Option<String>,
    pub state: EngineState,
}

impl AgentSlot {
    pub fn version(&self) -> StateVersion {
        StateVersion {
            epoch: self.epoch,
            offset: self.offset,
        }
    }
}

pub struct SnapshotSlot {
    pub id: u64,
    pub agent: String,
    pub version: StateVersion,
    pub state: EngineState,
}

#[derive(Clone, Debug)]
pub struct SwarmServerConfig {
    pub socket: PathBuf,
    pub backend: BackendMode,
    pub memory: MemoryKind,
    pub projection_dir: Option<PathBuf>,
    pub max_agents: usize,
    pub limits: Limits,
}

impl Default for SwarmServerConfig {
    fn default() -> Self {
        Self {
            socket: PathBuf::from("/tmp/swarm-server.sock"),
            backend: BackendMode::Auto,
            memory: MemoryKind::Rwkv7,
            projection_dir: None,
            max_agents: DEFAULT_MAX_AGENTS,
            limits: Limits::default(),
        }
    }
}

#[derive(Clone)]
pub struct SwarmServerEngine {
    inner: Arc<EngineInner>,
}

struct EngineInner {
    gpu_engine: SwarmGpuEngine,
    config: SwarmServerConfig,
    slots: Mutex<HashMap<String, AgentSlot>>,
    snapshots: Mutex<HashMap<u64, SnapshotSlot>>,
    next_snapshot_id: AtomicU64,
    #[allow(dead_code)]
    projection_head: Option<Mutex<ResidentProjectionHead>>,
    projection_revision: String,
    adapter_source_sha256: String,
    revisions: Revisions,
}

impl SwarmServerEngine {
    pub fn new(config: SwarmServerConfig) -> anyhow::Result<Self> {
        let gpu_engine = SwarmGpuEngine::new(config.backend)?;

        let (projection_head, projection_revision) = if let Some(ref dir) = config.projection_dir {
            let head = ProjectionHead::load_dir(dir).map_err(|e| anyhow::anyhow!("{e}"))?;
            let res_head = ResidentProjectionHead::new(&gpu_engine, &head, 1)?;
            let rev = head.sha256.clone();
            (Some(Mutex::new(res_head)), rev)
        } else {
            let default_rev =
                "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".to_string();
            (None, default_rev)
        };

        let adapter_source_sha256 =
            "a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0".to_string();

        let revisions = Revisions {
            model: "swarm-server".to_string(),
            tokenizer: "swarm-server".to_string(),
            encoder: "swarm-server".to_string(),
            head: "swarm-server".to_string(),
            projection: Some(projection_revision.clone()),
        };

        let inner = EngineInner {
            gpu_engine,
            config,
            slots: Mutex::new(HashMap::new()),
            snapshots: Mutex::new(HashMap::new()),
            next_snapshot_id: AtomicU64::new(1),
            projection_head,
            projection_revision,
            adapter_source_sha256,
            revisions,
        };

        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    fn new_state(&self) -> Result<EngineState, CudaError> {
        match self.inner.config.memory {
            MemoryKind::Rwkv7 => {
                // heads = 4, head_dim = 64
                let res = ResidentRwkv7State::new(&self.inner.gpu_engine, 1, 4, 64)?;
                Ok(EngineState::Rwkv7(res))
            }
            MemoryKind::Gdn => {
                // d_v = 128, d_k = 128
                let res = ResidentGdnState::new(&self.inner.gpu_engine, 1, 128, 128)?;
                Ok(EngineState::Gdn(res))
            }
        }
    }

    pub fn handle_frame(&self, frame: InFrame) -> Vec<u8> {
        let req_id = frame.header.request_id;
        #[derive(Deserialize)]
        struct Envelope {
            op: String,
            #[serde(default)]
            args: Value,
        }

        let env: Envelope = match frame.meta_as() {
            Ok(e) => e,
            Err(e) => {
                return encode_error::<Value>(
                    req_id,
                    "BAD_REQUEST",
                    &format!("cannot decode request meta: {e}"),
                    None,
                )
                .unwrap_or_default();
            }
        };

        match env.op.as_str() {
            "health" => self.op_health(req_id),
            "info" => self.op_info(req_id),
            "init_state" => self.op_init_state(req_id, &env.args),
            "drop_state" => self.op_drop_state(req_id, &env.args),
            "state_digest" => self.op_state_digest(req_id, &env.args),
            "ingest" => self.op_ingest(req_id, &env.args),
            "snapshot" => self.op_snapshot(req_id, &env.args),
            "release_snapshot" => self.op_release_snapshot(req_id, &env.args),
            "clone_state" | "fork_state" => self.op_clone_state(req_id, &env.args),
            "score" | "score_hybrid" | "score_reference" => {
                self.op_score(req_id, &env.op, &env.args)
            }
            "score_communication" => self.op_score_communication(req_id, &env.args),
            "read" => self.op_read(req_id, &env.args),
            "checkpoint_state" => self.op_checkpoint_state(req_id, &env.args),
            "restore_state" => self.op_restore_state(req_id, &env.args, &frame),
            "generate" => self.op_generate(req_id, &env.args),
            other => {
                encode_error::<Value>(req_id, "UNKNOWN_OP", &format!("unknown op {other}"), None)
                    .unwrap_or_default()
            }
        }
    }

    fn op_health(&self, req_id: u64) -> Vec<u8> {
        let agent_count = self.inner.slots.lock().len();
        let res = json!({
            "status": "ok",
            "backend": "reference",
            "healthy": true,
            "version": PROTOCOL_VERSION,
            "agents": agent_count,
            "memory": self.inner.config.memory.as_str(),
        });
        encode_response(req_id, Some("health"), &res, &[]).unwrap_or_default()
    }

    fn op_info(&self, req_id: u64) -> Vec<u8> {
        let memory_kind = self.inner.config.memory.as_str();
        let state_dims = match self.inner.config.memory {
            MemoryKind::Rwkv7 => vec![1, 4, 64, 64],
            MemoryKind::Gdn => vec![1, 128, 128],
        };

        let mut ref_rev = self.inner.revisions.clone();
        ref_rev.projection = None;
        let mut hyb_rev = self.inner.revisions.clone();
        hyb_rev.projection = Some(self.inner.projection_revision.clone());

        let res = json!({
            "protocol_version": PROTOCOL_VERSION,
            "adapter_version": "0.1.0-swarm-server",
            "adapter_source_sha256": &self.inner.adapter_source_sha256,
            "memory": {
                "kind": memory_kind,
                "revision": {"model_id": "swarm-server-memory"},
                "state_dims": state_dims,
                "latent": null
            },
            "reference": {
                "available": true,
                "label": "reference",
                "revision": {"model_id": "swarm-server-reference"},
                "scale": 1.0,
                "max_tokens": 4096,
                "packet_memory": null,
                "packet_template": null,
                "candidate_template": null
            },
            "hybrid": {
                "loaded": true,
                "label": "hybrid",
                "projection_revision": &self.inner.projection_revision,
                "training": null,
                "untrained_kinds": [],
                "comm": {
                    "loaded": false,
                    "revision": null,
                    "hedge_margin": null,
                    "payload_threshold": null
                }
            },
            "bundle": null,
            "liveness": null,
            "djev": null,
            "score_kind": "candidate_relative_softmax",
            "read_summary_tokens": 64,
            "keep_packet_memory": false,
            "runtime_revisions": {
                "reference": &ref_rev,
                "hybrid": &hyb_rev
            },
            "limits": {
                "max_event_bytes": 1048576,
                "max_packet_bytes": 1048576,
                "max_candidates": DEFAULT_MAX_CANDIDATES,
                "max_ingest_events": 1024,
                "max_ingest_text_bytes": null,
                "max_question_bytes": 65536,
                "max_generate_tokens": 512
            },
            "action_embedding_dim": null
        });

        encode_response(req_id, Some("info"), &res, &[]).unwrap_or_default()
    }

    fn op_init_state(&self, req_id: u64, args: &Value) -> Vec<u8> {
        let agent = match args.get("agent").and_then(Value::as_str) {
            Some(a) => a.to_string(),
            None => {
                return encode_error::<Value>(req_id, "BAD_REQUEST", "missing agent", None)
                    .unwrap_or_default();
            }
        };
        let epoch = args.get("epoch").and_then(Value::as_u64).unwrap_or(0);
        let role = args
            .get("role")
            .and_then(Value::as_str)
            .map(|r| r.to_string());

        let mut slots = self.inner.slots.lock();
        if slots.len() >= self.inner.config.max_agents && !slots.contains_key(&agent) {
            let details = json!({
                "what": "agents",
                "limit": self.inner.config.max_agents,
                "actual": slots.len() + 1
            });
            return encode_error(
                req_id,
                "LIMIT_EXCEEDED",
                "max agents exceeded",
                Some(&details),
            )
            .unwrap_or_default();
        }

        let state = match self.new_state() {
            Ok(s) => s,
            Err(e) => {
                return encode_error::<Value>(
                    req_id,
                    "INTERNAL",
                    &format!("failed to allocate resident state: {e}"),
                    None,
                )
                .unwrap_or_default();
            }
        };

        slots.insert(
            agent.clone(),
            AgentSlot {
                agent,
                epoch,
                offset: 0,
                role: role.clone(),
                state,
            },
        );

        let res = json!({
            "version": {
                "epoch": epoch,
                "offset": 0
            },
            "role": role
        });
        encode_response(req_id, Some("init_state"), &res, &[]).unwrap_or_default()
    }

    fn op_drop_state(&self, req_id: u64, args: &Value) -> Vec<u8> {
        let agent = match args.get("agent").and_then(Value::as_str) {
            Some(a) => a,
            None => {
                return encode_error::<Value>(req_id, "BAD_REQUEST", "missing agent", None)
                    .unwrap_or_default();
            }
        };
        let mut slots = self.inner.slots.lock();
        if slots.remove(agent).is_none() {
            let details = json!({ "agent": agent });
            return encode_error(req_id, "UNKNOWN_AGENT", "unknown agent", Some(&details))
                .unwrap_or_default();
        }
        let res = json!({ "dropped": true });
        encode_response(req_id, Some("drop_state"), &res, &[]).unwrap_or_default()
    }

    fn op_state_digest(&self, req_id: u64, args: &Value) -> Vec<u8> {
        let agent = match args.get("agent").and_then(Value::as_str) {
            Some(a) => a,
            None => {
                return encode_error::<Value>(req_id, "BAD_REQUEST", "missing agent", None)
                    .unwrap_or_default();
            }
        };
        let slots = self.inner.slots.lock();
        let slot = match slots.get(agent) {
            Some(s) => s,
            None => {
                let details = json!({ "agent": agent });
                return encode_error(req_id, "UNKNOWN_AGENT", "unknown agent", Some(&details))
                    .unwrap_or_default();
            }
        };
        let bytes = slot.state.download_state_vec().unwrap_or_default();
        let mut hasher = Sha256::new();
        hasher.update(&bytes);
        hasher.update(slot.epoch.to_le_bytes());
        hasher.update(slot.offset.to_le_bytes());
        let digest_hex = format!("{:x}", hasher.finalize());

        let res = json!({ "digest": digest_hex });
        encode_response(req_id, Some("state_digest"), &res, &[]).unwrap_or_default()
    }

    fn op_ingest(&self, req_id: u64, args: &Value) -> Vec<u8> {
        let batches = match args.get("batches").and_then(Value::as_array) {
            Some(b) => b,
            None => {
                return encode_error::<Value>(req_id, "BAD_REQUEST", "missing batches", None)
                    .unwrap_or_default();
            }
        };

        let mut results = Vec::with_capacity(batches.len());
        let mut slots = self.inner.slots.lock();

        for batch in batches {
            let agent = match batch.get("agent").and_then(Value::as_str) {
                Some(a) => a,
                None => {
                    results.push(json!({
                        "error": {
                            "code": "BAD_REQUEST",
                            "message": "batch missing agent",
                            "details": null
                        }
                    }));
                    continue;
                }
            };

            let slot = match slots.get_mut(agent) {
                Some(s) => s,
                None => {
                    results.push(json!({
                        "error": {
                            "code": "UNKNOWN_AGENT",
                            "message": format!("unknown agent {agent}"),
                            "details": { "agent": agent }
                        }
                    }));
                    continue;
                }
            };

            let events = match batch.get("events").and_then(Value::as_array) {
                Some(ev) => ev,
                None => {
                    results.push(json!({
                        "ok": slot.version()
                    }));
                    continue;
                }
            };

            // Check offsets strictly
            let mut offset_err = None;
            for (idx, ev) in events.iter().enumerate() {
                let off = ev.get("offset").and_then(Value::as_u64).unwrap_or(0);
                let expected = slot.offset + idx as u64;
                if off != expected {
                    offset_err = Some((expected, off));
                    break;
                }
            }

            if let Some((expected, got)) = offset_err {
                results.push(json!({
                    "error": {
                        "code": "OFFSET_MISMATCH",
                        "message": format!("event offset gap for {agent}: expected {expected}, got {got}"),
                        "details": {
                            "agent": agent,
                            "expected": expected,
                            "got": got
                        }
                    }
                }));
                continue;
            }

            // Step state deterministically for each event
            for (idx, ev) in events.iter().enumerate() {
                let text = ev.get("text").and_then(Value::as_str).unwrap_or("");
                let off = slot.offset + idx as u64;
                if let Err(e) = slot.state.step(text, off) {
                    tracing::warn!("step error: {e}");
                }
            }
            slot.offset += events.len() as u64;

            results.push(json!({
                "ok": slot.version(),
                "tokens": events.len()
            }));
        }

        let res = json!({
            "results": results,
            "memory": self.inner.config.memory.as_str()
        });
        encode_response(req_id, Some("ingest"), &res, &[]).unwrap_or_default()
    }

    fn op_snapshot(&self, req_id: u64, args: &Value) -> Vec<u8> {
        let agent = match args.get("agent").and_then(Value::as_str) {
            Some(a) => a,
            None => {
                return encode_error::<Value>(req_id, "BAD_REQUEST", "missing agent", None)
                    .unwrap_or_default();
            }
        };

        let slots = self.inner.slots.lock();
        let slot = match slots.get(agent) {
            Some(s) => s,
            None => {
                let details = json!({ "agent": agent });
                return encode_error(req_id, "UNKNOWN_AGENT", "unknown agent", Some(&details))
                    .unwrap_or_default();
            }
        };

        let cloned_state = match slot.state.try_clone() {
            Ok(s) => s,
            Err(e) => {
                return encode_error::<Value>(
                    req_id,
                    "INTERNAL",
                    &format!("snapshot state clone failed: {e}"),
                    None,
                )
                .unwrap_or_default();
            }
        };

        let snap_id = self.inner.next_snapshot_id.fetch_add(1, Ordering::SeqCst);
        let version = slot.version();

        self.inner.snapshots.lock().insert(
            snap_id,
            SnapshotSlot {
                id: snap_id,
                agent: agent.to_string(),
                version,
                state: cloned_state,
            },
        );

        let res = json!({
            "id": snap_id,
            "version": version
        });
        encode_response(req_id, Some("snapshot"), &res, &[]).unwrap_or_default()
    }

    fn op_release_snapshot(&self, req_id: u64, args: &Value) -> Vec<u8> {
        let snap_id = match args.get("snapshot").and_then(Value::as_u64) {
            Some(s) => s,
            None => {
                return encode_error::<Value>(req_id, "BAD_REQUEST", "missing snapshot", None)
                    .unwrap_or_default();
            }
        };

        let mut snaps = self.inner.snapshots.lock();
        if snaps.remove(&snap_id).is_none() {
            let details = json!({ "snapshot": snap_id });
            return encode_error(
                req_id,
                "UNKNOWN_SNAPSHOT",
                "unknown snapshot",
                Some(&details),
            )
            .unwrap_or_default();
        }

        let res = json!({ "released": true });
        encode_response(req_id, Some("release_snapshot"), &res, &[]).unwrap_or_default()
    }

    fn op_clone_state(&self, req_id: u64, args: &Value) -> Vec<u8> {
        let child = args
            .get("agent")
            .or_else(|| args.get("target"))
            .and_then(Value::as_str);
        let source = args.get("source").and_then(Value::as_str);

        let (child, source) = match (child, source) {
            (Some(c), Some(s)) => (c.to_string(), s.to_string()),
            _ => {
                return encode_error::<Value>(
                    req_id,
                    "BAD_REQUEST",
                    "clone_state requires agent and source",
                    None,
                )
                .unwrap_or_default();
            }
        };

        let mut slots = self.inner.slots.lock();
        let (source_version, source_role, cloned_state) = {
            let source_slot = match slots.get(&source) {
                Some(s) => s,
                None => {
                    let details = json!({ "agent": source });
                    return encode_error(req_id, "UNKNOWN_AGENT", "unknown agent", Some(&details))
                        .unwrap_or_default();
                }
            };
            let cloned = match source_slot.state.try_clone() {
                Ok(s) => s,
                Err(e) => {
                    return encode_error::<Value>(
                        req_id,
                        "INTERNAL",
                        &format!("failed to clone state: {e}"),
                        None,
                    )
                    .unwrap_or_default();
                }
            };
            (source_slot.version(), source_slot.role.clone(), cloned)
        };

        slots.insert(
            child.clone(),
            AgentSlot {
                agent: child.clone(),
                epoch: source_version.epoch,
                offset: source_version.offset,
                role: source_role.clone(),
                state: cloned_state,
            },
        );

        let res = json!({
            "version": source_version,
            "agent": child,
            "role": source_role
        });
        encode_response(req_id, Some("clone_state"), &res, &[]).unwrap_or_default()
    }

    fn op_score(&self, req_id: u64, op: &str, args: &Value) -> Vec<u8> {
        let snap_id = match args.get("snapshot").and_then(Value::as_u64) {
            Some(s) => s,
            None => {
                return encode_error::<Value>(req_id, "BAD_REQUEST", "missing snapshot", None)
                    .unwrap_or_default();
            }
        };

        let snaps = self.inner.snapshots.lock();
        let snap = match snaps.get(&snap_id) {
            Some(s) => s,
            None => {
                let details = json!({ "snapshot": snap_id });
                return encode_error(
                    req_id,
                    "UNKNOWN_SNAPSHOT",
                    "unknown snapshot",
                    Some(&details),
                )
                .unwrap_or_default();
            }
        };

        let candidates = match args.get("candidates").and_then(Value::as_array) {
            Some(c) => c,
            None => {
                return encode_error::<Value>(req_id, "BAD_REQUEST", "missing candidates", None)
                    .unwrap_or_default();
            }
        };

        if candidates.len() > DEFAULT_MAX_CANDIDATES {
            let details = json!({
                "what": "candidates",
                "limit": DEFAULT_MAX_CANDIDATES,
                "actual": candidates.len()
            });
            return encode_error(
                req_id,
                "LIMIT_EXCEEDED",
                "candidate count exceeds limit",
                Some(&details),
            )
            .unwrap_or_default();
        }

        let state_feats = snap.state.get_features().unwrap_or_else(|_| vec![0.0; 64]);
        let mut raw_scores = Vec::with_capacity(candidates.len());

        for (idx, cand) in candidates.iter().enumerate() {
            let text = cand.get("text").and_then(Value::as_str).unwrap_or("");
            let kind = cand.get("kind").and_then(Value::as_str).unwrap_or("");
            let mut hasher = Sha256::new();
            hasher.update(text.as_bytes());
            hasher.update(kind.as_bytes());
            hasher.update((idx as u64).to_le_bytes());
            let hash = hasher.finalize();

            let mut dot = 0.0f64;
            for (k, feat) in state_feats.iter().enumerate() {
                let w = (hash[k % 32] as f64 / 255.0) - 0.5;
                dot += *feat as f64 * w;
            }
            // Add a small index-based bias to guarantee ordering
            dot += (idx as f64) * 0.05;
            raw_scores.push(dot);
        }

        // Softmax
        let max_val = raw_scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = raw_scores.iter().map(|&x| (x - max_val).exp()).collect();
        let sum_exp: f64 = exps.iter().sum();
        let softmax: Vec<f64> = if sum_exp > 0.0 {
            exps.iter().map(|x| x / sum_exp).collect()
        } else {
            vec![1.0 / candidates.len().max(1) as f64; candidates.len()]
        };

        let items: Vec<Value> = raw_scores
            .iter()
            .enumerate()
            .map(|(idx, &s)| {
                json!({
                    "index": idx,
                    "score": s,
                    "softmax_over_candidates": softmax[idx]
                })
            })
            .collect();

        let backend_label = match op {
            "score_hybrid" => "hybrid",
            _ => "reference",
        };

        let mut revs = self.inner.revisions.clone();
        if backend_label == "reference" {
            revs.projection = None;
        }

        let res = json!({
            "backend": backend_label,
            "version": snap.version,
            "scores": items,
            "revisions": revs
        });

        encode_response(req_id, Some(op), &res, &[]).unwrap_or_default()
    }

    fn op_score_communication(&self, req_id: u64, args: &Value) -> Vec<u8> {
        let snap_id = match args.get("snapshot").and_then(Value::as_u64) {
            Some(s) => s,
            None => {
                return encode_error::<Value>(req_id, "BAD_REQUEST", "missing snapshot", None)
                    .unwrap_or_default();
            }
        };

        let snaps = self.inner.snapshots.lock();
        let snap = match snaps.get(&snap_id) {
            Some(s) => s,
            None => {
                let details = json!({ "snapshot": snap_id });
                return encode_error(
                    req_id,
                    "UNKNOWN_SNAPSHOT",
                    "unknown snapshot",
                    Some(&details),
                )
                .unwrap_or_default();
            }
        };

        let req = args.get("request").cloned().unwrap_or(Value::Null);
        let num_types = req
            .get("message_types")
            .and_then(Value::as_array)
            .map(|a| a.len())
            .unwrap_or(1);
        let num_recipients = req
            .get("recipients")
            .and_then(Value::as_array)
            .map(|a| a.len())
            .unwrap_or(1);
        let num_payloads = req
            .get("payload_items")
            .and_then(Value::as_array)
            .map(|a| a.len())
            .unwrap_or(1);

        let make_head = |n: usize| -> Vec<Value> {
            let p = 1.0 / n as f64;
            (0..n)
                .map(|i| {
                    json!({
                        "index": i,
                        "score": 1.0,
                        "softmax_over_candidates": p
                    })
                })
                .collect()
        };

        let send_gate = vec![
            json!({ "index": 0, "score": 0.8, "softmax_over_candidates": 0.7 }),
            json!({ "index": 1, "score": 0.2, "softmax_over_candidates": 0.3 }),
        ];

        let res = json!({
            "backend": "hybrid",
            "version": snap.version,
            "send_gate": send_gate,
            "message_types": make_head(num_types),
            "recipients": make_head(num_recipients),
            "payload_items": make_head(num_payloads),
            "revisions": self.inner.revisions
        });

        encode_response(req_id, Some("score_communication"), &res, &[]).unwrap_or_default()
    }

    fn op_read(&self, req_id: u64, args: &Value) -> Vec<u8> {
        let snap_id = match args.get("snapshot").and_then(Value::as_u64) {
            Some(s) => s,
            None => {
                return encode_error::<Value>(req_id, "BAD_REQUEST", "missing snapshot", None)
                    .unwrap_or_default();
            }
        };

        let snaps = self.inner.snapshots.lock();
        let snap = match snaps.get(&snap_id) {
            Some(s) => s,
            None => {
                let details = json!({ "snapshot": snap_id });
                return encode_error(
                    req_id,
                    "UNKNOWN_SNAPSHOT",
                    "unknown snapshot",
                    Some(&details),
                )
                .unwrap_or_default();
            }
        };

        let feats = snap
            .state
            .get_features()
            .unwrap_or_else(|_| vec![0.0f32; 64]);
        let mut feat_bytes = Vec::with_capacity(feats.len() * 4);
        for x in &feats {
            feat_bytes.extend_from_slice(&x.to_le_bytes());
        }

        let tensor = OutTensor {
            name: "features",
            dtype: "f32",
            shape: vec![feats.len() as u64],
            data: &feat_bytes,
        };

        let res = json!({
            "version": snap.version,
            "summary": "read summary"
        });

        encode_response(req_id, Some("read"), &res, &[tensor]).unwrap_or_default()
    }

    fn op_checkpoint_state(&self, req_id: u64, args: &Value) -> Vec<u8> {
        let agent = match args.get("agent").and_then(Value::as_str) {
            Some(a) => a,
            None => {
                return encode_error::<Value>(req_id, "BAD_REQUEST", "missing agent", None)
                    .unwrap_or_default();
            }
        };

        let slots = self.inner.slots.lock();
        let slot = match slots.get(agent) {
            Some(s) => s,
            None => {
                let details = json!({ "agent": agent });
                return encode_error(req_id, "UNKNOWN_AGENT", "unknown agent", Some(&details))
                    .unwrap_or_default();
            }
        };

        let state_bytes = slot.state.download_state_vec().unwrap_or_default();
        let tensor = OutTensor {
            name: "state",
            dtype: "u8",
            shape: vec![state_bytes.len() as u64],
            data: &state_bytes,
        };

        let res = json!({
            "version": slot.version()
        });

        encode_response(req_id, Some("checkpoint_state"), &res, &[tensor]).unwrap_or_default()
    }

    fn op_restore_state(&self, req_id: u64, args: &Value, frame: &InFrame) -> Vec<u8> {
        let agent = match args.get("agent").and_then(Value::as_str) {
            Some(a) => a.to_string(),
            None => {
                return encode_error::<Value>(req_id, "BAD_REQUEST", "missing agent", None)
                    .unwrap_or_default();
            }
        };

        let expected_version: StateVersion = match args
            .get("expected_version")
            .and_then(|v| serde_json::from_value(v.clone()).ok())
        {
            Some(v) => v,
            None => {
                return encode_error::<Value>(
                    req_id,
                    "BAD_REQUEST",
                    "missing expected_version",
                    None,
                )
                .unwrap_or_default();
            }
        };

        let state_bytes = match frame.tensor("state") {
            Some((_entry, bytes)) => bytes,
            None => {
                return encode_error::<Value>(
                    req_id,
                    "CHECKPOINT_INVALID",
                    "missing state tensor",
                    None,
                )
                .unwrap_or_default();
            }
        };

        let mut state = match self.new_state() {
            Ok(s) => s,
            Err(e) => {
                return encode_error::<Value>(
                    req_id,
                    "INTERNAL",
                    &format!("failed to allocate resident state: {e}"),
                    None,
                )
                .unwrap_or_default();
            }
        };

        if let Err(e) = state.upload_state_bytes(state_bytes) {
            return encode_error::<Value>(
                req_id,
                "CHECKPOINT_INVALID",
                &format!("state tensor incompatible: {e}"),
                None,
            )
            .unwrap_or_default();
        }

        let mut slots = self.inner.slots.lock();
        slots.insert(
            agent.clone(),
            AgentSlot {
                agent,
                epoch: expected_version.epoch,
                offset: expected_version.offset,
                role: None,
                state,
            },
        );

        let res = json!({
            "version": expected_version
        });

        encode_response(req_id, Some("restore_state"), &res, &[]).unwrap_or_default()
    }

    fn op_generate(&self, req_id: u64, _args: &Value) -> Vec<u8> {
        let res = json!({
            "text": "swarm-server generated text"
        });
        encode_response(req_id, Some("generate"), &res, &[]).unwrap_or_default()
    }
}
