//! Native Rust embedding, SQLite/LRU action cache, and `ScoringBackend` implementations.
//!
//! Provides:
//! - [`SqliteActionCache`]: On-disk SQLite + in-memory LRU cache compatible with
//!   `python/src/rwkv_clm_adapter/action_cache.py`, including `#150` `served_head_verifications`
//!   fail-closed provenance tracking and [`swarm_model::ActionEmbeddingCache`] integration.
//! - [`ScoringBackend`]: Unified trait for text embedding, state ingest/snapshot/restore,
//!   and `Projection.head` feature projection.
//! - [`CachedFixtureBackend`]: Pure-Rust cached & fixture-replay backend loading saved
//!   `projection.safetensors`, `input-features.safetensors`, `embedding.json`, and
//!   `actions.sqlite` caches (with deterministic unit-norm fallback for synthetic tests).
//! - [`NativeRustBackend`]: Native Rust RWKV-7 + `ProjectionHead` + `ActionEmbeddingCache`
//!   backend composing `swarm-model` + `rsi-compiler`.
//! - [`CudaResidentBackend`] (behind `#[cfg(feature = "cuda")]`): Native GPU/CPU-ref
//!   resident backend composing `swarm-cuda`'s `ResidentRwkv7Model`, `ResidentQwen3Model`,
//!   `ResidentProjectionHead`, and `ResidentGdnState`.

use anyhow::{Context, Result, bail};
use rsi_compiler::{ProjectionHead, SafeTensorsFile};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use swarm_model::ActionEmbeddingCache;
use swarm_model::stream_text::escape_lines;
use swarm_model::types::CandidateAction as ModelCandidateAction;

#[cfg(feature = "cuda")]
use swarm_cuda::{
    BackendMode, ProjectionHead as CudaProjectionHead, ResidentGdnState, ResidentProjectionHead,
    ResidentQwen3Encoder, ResidentRwkv7G1jModel, Rwkv7G1jState, SwarmGpuEngine,
};
#[cfg(feature = "cuda")]
use swarm_model::rwkv7_tokenizer::RwkvTokenizer;

pub const MAX_LOGIT_SCALE: f32 = 100.0;
pub const DEFAULT_CANDIDATE_TEMPLATE: &str = "prose_v1";

/// Compute lowercase hex SHA-256 of raw bytes.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

/// Canonical compact JSON bytes (sorted keys, UTF-8) matching `protocol.py::canonical_bytes`.
pub fn canonical_json_bytes(val: &Value) -> Vec<u8> {
    rsi_governance::events::canonical_json_bytes(val)
}

/// Recursively sort JSON object keys lexicographically for deterministic serialization.
pub fn sort_json_value(val: &Value) -> Value {
    match val {
        Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let mut out = serde_json::Map::with_capacity(map.len());
            for k in keys {
                out.insert(k.clone(), sort_json_value(&map[k]));
            }
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(arr.iter().map(sort_json_value).collect()),
        other => other.clone(),
    }
}

/// Canonical JSON digest matching `protocol.py::digest`.
pub fn canonical_digest(val: &Value) -> String {
    sha256_hex(&canonical_json_bytes(val))
}

/// Compute candidate action namespace matching `action_cache.py::namespace_of`.
pub fn namespace_of(revision: &Value, candidate_template: &str, serving: Option<&Value>) -> String {
    let mut obj = serde_json::Map::new();
    obj.insert("action_space".into(), revision.clone());
    obj.insert(
        "candidate_template".into(),
        Value::String(candidate_template.to_string()),
    );
    if let Some(s) = serving
        && !s.is_null()
    {
        obj.insert("serving".into(), s.clone());
    }
    canonical_digest(&Value::Object(obj))
}

/// Compute raw-text action namespace matching `action_cache.py::text_namespace_of`.
pub fn text_namespace_of(revision: &Value, serving: Option<&Value>) -> String {
    let mut obj = serde_json::Map::new();
    obj.insert("action_space".into(), revision.clone());
    obj.insert("raw_text".into(), Value::String("action_head/v1".into()));
    if let Some(s) = serving
        && !s.is_null()
    {
        obj.insert("serving".into(), s.clone());
    }
    canonical_digest(&Value::Object(obj))
}

/// Compute state-text namespace matching `action_cache.py::state_namespace_of`.
pub fn state_namespace_of(revision: &Value, serving: Option<&Value>) -> String {
    let mut obj = serde_json::Map::new();
    obj.insert("action_space".into(), revision.clone());
    obj.insert("state_text".into(), Value::String("state_head/v1".into()));
    if let Some(s) = serving
        && !s.is_null()
    {
        obj.insert("serving".into(), s.clone());
    }
    canonical_digest(&Value::Object(obj))
}

/// Compute exact cache key for `(namespace, text)` matching `action_cache.py::text_key`.
pub fn text_key(namespace: &str, text: &str) -> String {
    let mut buf = Vec::with_capacity(namespace.len() + 1 + text.len());
    buf.extend_from_slice(namespace.as_bytes());
    buf.push(0);
    buf.extend_from_slice(text.as_bytes());
    sha256_hex(&buf)
}

/// Statistics for cache lookups.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct ActionCacheStats {
    pub memory_hits: u64,
    pub disk_hits: u64,
    pub misses: u64,
}

/// Provenance verification row in `served_head_verifications` (`#150`, exact schema parity with
/// `python/src/rwkv_clm_adapter/bundle.py`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ServedHeadVerification {
    pub namespace: String,
    pub action_head_sha256: String,
    pub verified: bool,
}

/// In-memory LRU + on-disk SQLite action embedding cache compatible with Python's `ActionCache`
/// plus `#150` `served_head_verifications` fail-closed provenance verification.
pub struct SqliteActionCache {
    dim: usize,
    namespace: String,
    text_namespace: String,
    state_namespace: String,
    lru_cap: usize,
    lru: HashMap<String, Vec<f32>>,
    lru_order: VecDeque<String>,
    model_cache: ActionEmbeddingCache,
    conn: Option<Connection>,
    totals: ActionCacheStats,
}

impl SqliteActionCache {
    pub fn open(
        path: Option<&Path>,
        dim: usize,
        action_space_revision: &Value,
        candidate_template: &str,
        serving: Option<&Value>,
        lru_cap: usize,
    ) -> Result<Self> {
        let namespace = namespace_of(action_space_revision, candidate_template, serving);
        let text_namespace = text_namespace_of(action_space_revision, serving);
        let state_namespace = state_namespace_of(action_space_revision, serving);

        let enc_rev = action_space_revision
            .get("encoder_revision")
            .and_then(|v| v.as_str())
            .unwrap_or("native-rust");
        let head_rev = action_space_revision
            .get("head_sha256")
            .or_else(|| action_space_revision.get("head_revision"))
            .and_then(|v| v.as_str())
            .unwrap_or("native-head");

        let conn = if let Some(p) = path {
            if let Some(parent) = p.parent() {
                fs::create_dir_all(parent)
                    .with_context(|| format!("create cache dir {}", parent.display()))?;
            }
            let c = Connection::open(p)
                .with_context(|| format!("open action cache sqlite {}", p.display()))?;
            c.execute_batch(
                "PRAGMA journal_mode=WAL;
                 CREATE TABLE IF NOT EXISTS action_vectors (
                     namespace TEXT NOT NULL,
                     key TEXT NOT NULL,
                     dim INTEGER NOT NULL,
                     vec BLOB NOT NULL,
                     created REAL NOT NULL,
                     PRIMARY KEY (namespace, key)
                 );
                 CREATE TABLE IF NOT EXISTS namespaces (
                     namespace TEXT PRIMARY KEY,
                     revision TEXT NOT NULL
                 );
                 CREATE TABLE IF NOT EXISTS served_head_verifications (
                     namespace TEXT PRIMARY KEY,
                     action_head_sha256 TEXT NOT NULL,
                     verified INTEGER NOT NULL
                 );",
            )?;
            let ns_rev = String::from_utf8(canonical_json_bytes(&json!({
                "action_space": action_space_revision,
                "candidate_template": candidate_template,
            })))?;
            let txt_rev = String::from_utf8(canonical_json_bytes(&json!({
                "action_space": action_space_revision,
                "raw_text": "action_head/v1",
            })))?;
            let st_rev = String::from_utf8(canonical_json_bytes(&json!({
                "action_space": action_space_revision,
                "state_text": "state_head/v1",
            })))?;
            c.execute(
                "INSERT OR IGNORE INTO namespaces (namespace, revision) VALUES (?1, ?2)",
                params![&namespace, &ns_rev],
            )?;
            c.execute(
                "INSERT OR IGNORE INTO namespaces (namespace, revision) VALUES (?1, ?2)",
                params![&text_namespace, &txt_rev],
            )?;
            c.execute(
                "INSERT OR IGNORE INTO namespaces (namespace, revision) VALUES (?1, ?2)",
                params![&state_namespace, &st_rev],
            )?;
            Some(c)
        } else {
            None
        };

        Ok(Self {
            dim,
            namespace,
            text_namespace,
            state_namespace,
            lru_cap: lru_cap.max(1),
            lru: HashMap::new(),
            lru_order: VecDeque::new(),
            model_cache: ActionEmbeddingCache::new(enc_rev, head_rev, lru_cap.max(1)),
            conn,
            totals: ActionCacheStats::default(),
        })
    }

    pub fn namespace(&self) -> &str {
        &self.namespace
    }

    pub fn text_namespace(&self) -> &str {
        &self.text_namespace
    }

    pub fn state_namespace(&self) -> &str {
        &self.state_namespace
    }

    pub fn stats(&self) -> ActionCacheStats {
        self.totals
    }

    pub fn model_cache(&self) -> &ActionEmbeddingCache {
        &self.model_cache
    }

    fn remember(&mut self, key: String, vec: Vec<f32>) {
        if !self.lru.contains_key(&key) {
            self.lru_order.push_back(key.clone());
        }
        self.lru.insert(key, vec);
        while self.lru.len() > self.lru_cap {
            if let Some(old) = self.lru_order.pop_front() {
                self.lru.remove(&old);
            }
        }
    }

    /// Fetch or compute raw-text embeddings under `text_namespace`.
    pub fn get_or_encode_texts<F>(
        &mut self,
        texts: &[String],
        mut encode_fn: F,
    ) -> Result<Vec<Vec<f32>>>
    where
        F: FnMut(&[String]) -> Result<Vec<Vec<f32>>>,
    {
        let ns = self.text_namespace.clone();
        let keys: Vec<String> = texts.iter().map(|t| text_key(&ns, t)).collect();
        let mut found: HashMap<String, Vec<f32>> = HashMap::new();
        let mut stats = ActionCacheStats::default();

        // 1. In-memory LRU lookup
        for k in &keys {
            if !found.contains_key(k)
                && let Some(v) = self.lru.get(k)
            {
                found.insert(k.clone(), v.clone());
                stats.memory_hits += 1;
            }
        }

        // 2. SQLite lookup for remaining unique keys
        let mut pending: Vec<String> = Vec::new();
        for k in &keys {
            if !found.contains_key(k) && !pending.contains(k) {
                pending.push(k.clone());
            }
        }
        if !pending.is_empty()
            && let Some(ref conn) = self.conn
        {
            let mut stmt = conn
                .prepare("SELECT dim, vec FROM action_vectors WHERE namespace = ?1 AND key = ?2")?;
            let mut disk_found: Vec<(String, Vec<f32>)> = Vec::new();
            for k in &pending {
                let row: Option<(i64, Vec<u8>)> = stmt
                    .query_row(params![&ns, k], |r| Ok((r.get(0)?, r.get(1)?)))
                    .optional()?;
                if let Some((dim_i, blob)) = row
                    && dim_i as usize == self.dim
                    && blob.len() == self.dim * 4
                {
                    let vec: Vec<f32> = blob
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|c| f32::from_le_bytes(*c))
                        .collect();
                    disk_found.push((k.clone(), vec));
                }
            }
            drop(stmt);
            for (k, v) in disk_found {
                found.insert(k.clone(), v.clone());
                self.remember(k, v);
                stats.disk_hits += 1;
            }
        }

        // 3. Encode misses
        let mut miss_keys: Vec<String> = Vec::new();
        let mut miss_texts: Vec<String> = Vec::new();
        for (k, t) in keys.iter().zip(texts.iter()) {
            if !found.contains_key(k) && !miss_keys.contains(k) {
                miss_keys.push(k.clone());
                miss_texts.push(t.clone());
            }
        }

        if !miss_keys.is_empty() {
            let encoded = encode_fn(&miss_texts)?;
            if encoded.len() != miss_keys.len() {
                bail!(
                    "encoder returned {} vectors for {} missing texts",
                    encoded.len(),
                    miss_keys.len()
                );
            }
            let now = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs_f64();
            if let Some(ref conn) = self.conn {
                let mut stmt = conn.prepare(
                    "INSERT OR REPLACE INTO action_vectors (namespace, key, dim, vec, created)
                     VALUES (?1, ?2, ?3, ?4, ?5)",
                )?;
                for (k, v) in miss_keys.iter().zip(encoded.iter()) {
                    if v.len() != self.dim {
                        bail!(
                            "encoded vector dim mismatch: expected {}, got {}",
                            self.dim,
                            v.len()
                        );
                    }
                    let mut blob = Vec::with_capacity(v.len() * 4);
                    for &x in v {
                        blob.extend_from_slice(&x.to_le_bytes());
                    }
                    stmt.execute(params![&ns, k, self.dim as i64, &blob, now])?;
                }
            }
            for ((k, t), v) in miss_keys.into_iter().zip(miss_texts).zip(encoded) {
                let cand = ModelCandidateAction::new("raw_text", t);
                self.model_cache.insert(&cand, Arc::from(v.as_slice()));
                found.insert(k.clone(), v.clone());
                self.remember(k, v);
                stats.misses += 1;
            }
        }

        self.totals.memory_hits += stats.memory_hits;
        self.totals.disk_hits += stats.disk_hits;
        self.totals.misses += stats.misses;

        Ok(keys.into_iter().map(|k| found[&k].clone()).collect())
    }

    /// Record `#150` `served_head_verifications` provenance for `text_namespace`
    /// (exact schema parity with `bundle.py::record_served_cache_verified`).
    pub fn record_served_head_verification(&self, action_head_sha256: &str) -> Result<()> {
        let Some(ref conn) = self.conn else {
            return Ok(());
        };
        conn.execute(
            "INSERT OR REPLACE INTO served_head_verifications
             (namespace, action_head_sha256, verified)
             VALUES (?1, ?2, 1)",
            params![&self.text_namespace, action_head_sha256],
        )?;
        Ok(())
    }

    /// Before writing served-head vectors, refuse a SQLite cache that already holds unverified rows
    /// in any target namespace (exact port of `bundle.py::check_served_cache_clean_or_verified`, `#150`).
    pub fn check_served_cache_clean_or_verified(
        sqlite_path: &Path,
        namespaces: &[&str],
        expected_head_sha256: &str,
    ) -> Result<()> {
        if !sqlite_path.is_file() {
            return Ok(());
        }
        let conn = Connection::open(sqlite_path)
            .with_context(|| format!("open sqlite {}", sqlite_path.display()))?;
        let has_av: bool = conn
            .query_row(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='action_vectors'",
                [],
                |_| Ok(true),
            )
            .optional()?
            .unwrap_or(false);
        if !has_av {
            return Ok(());
        }
        let has_ver: bool = conn
            .query_row(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='served_head_verifications'",
                [],
                |_| Ok(true),
            )
            .optional()?
            .unwrap_or(false);

        for &ns in namespaces {
            let cnt: i64 = conn.query_row(
                "SELECT COUNT(*) FROM action_vectors WHERE namespace = ?1",
                params![ns],
                |r| r.get(0),
            )?;
            if cnt == 0 {
                continue;
            }
            if !has_ver {
                bail!(
                    "refusing contaminated/unverified served-space SQLite cache {}: namespace {ns:?} already has {cnt} row(s) without served_head_verifications (issue #150)",
                    sqlite_path.display()
                );
            }
            let row: Option<(String, i64)> = conn
                .query_row(
                    "SELECT action_head_sha256, verified FROM served_head_verifications WHERE namespace = ?1",
                    params![ns],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                )
                .optional()?;
            match row {
                Some((sha, ver)) if ver == 1 && sha == expected_head_sha256 => {}
                other => {
                    bail!(
                        "refusing contaminated/mismatched served-space SQLite cache {}: namespace {ns:?} verification={other:?}, expected action_head_sha256={expected_head_sha256:?}",
                        sqlite_path.display()
                    );
                }
            }
        }
        Ok(())
    }

    /// Verify `#150` `served_head_verifications` fail-closed provenance in a SQLite cache
    /// (exact port of `bundle.py::require_served_cache_verified`).
    pub fn verify_served_cache(
        sqlite_path: &Path,
        namespaces: &[&str],
        expected_head_sha256: &str,
    ) -> Result<Vec<ServedHeadVerification>> {
        if !sqlite_path.is_file() {
            bail!(
                "missing served-space SQLite cache: {}",
                sqlite_path.display()
            );
        }
        let conn = Connection::open(sqlite_path)
            .with_context(|| format!("open sqlite {}", sqlite_path.display()))?;
        let has_ver: bool = conn
            .query_row(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='served_head_verifications'",
                [],
                |_| Ok(true),
            )
            .optional()?
            .unwrap_or(false);
        if !has_ver {
            bail!(
                "refusing unverified served-space SQLite cache {}: missing served_head_verifications table (issue #150)",
                sqlite_path.display()
            );
        }
        let mut out = Vec::with_capacity(namespaces.len());
        let mut stmt = conn.prepare(
            "SELECT action_head_sha256, verified
             FROM served_head_verifications WHERE namespace = ?1",
        )?;
        for &ns in namespaces {
            let row: Option<(String, i64)> = stmt
                .query_row(params![ns], |r| Ok((r.get(0)?, r.get(1)?)))
                .optional()?;
            let Some((sha, ver)) = row else {
                bail!(
                    "refusing unverified served-space SQLite cache: missing row for namespace {ns:?}"
                );
            };
            if ver != 1 {
                bail!(
                    "refusing unverified served-space SQLite cache: namespace {ns:?} has verified={ver} (expected 1)"
                );
            }
            if sha != expected_head_sha256 {
                bail!(
                    "served_head_verifications head SHA-256 mismatch for namespace {ns:?}: got {sha}, expected {expected_head_sha256}"
                );
            }
            out.push(ServedHeadVerification {
                namespace: ns.to_string(),
                action_head_sha256: sha,
                verified: true,
            });
        }
        Ok(out)
    }

    pub fn disk_rows(&self, namespace: Option<&str>) -> Result<u64> {
        let Some(ref conn) = self.conn else {
            return Ok(0);
        };
        let count: i64 = if let Some(ns) = namespace {
            conn.query_row(
                "SELECT COUNT(*) FROM action_vectors WHERE namespace = ?1",
                params![ns],
                |r| r.get(0),
            )?
        } else {
            conn.query_row("SELECT COUNT(*) FROM action_vectors", [], |r| r.get(0))?
        };
        Ok(count.max(0) as u64)
    }
}

/// Render simulator `StreamRecord`s into the exact RWKV-7 event stream text
/// (`[offset] kind: escaped_text\n`, matching `swarm_model::stream_text::render_ingest_event`
/// and historical `templates.py::render_events`).
pub fn render_stream_events(events: &[rsi_sim::world::StreamRecord]) -> String {
    let mut out = String::new();
    for ev in events {
        out.push_str(&format!(
            "[{}] {}: {}\n",
            ev.offset,
            ev.kind,
            escape_lines(&ev.text)
        ));
    }
    out
}

/// Render a `DecisionPacket` hybrid read suffix matching historical `templates.py::hybrid_read_text`.
///
/// - `"hybrid"`: evidence + question (status facts come from the RWKV-7 recurrent stream)
/// - `"hybrid+facts"`: status facts (excluding `"memory"`) + evidence + question
pub fn render_hybrid_read_text(
    variant: &str,
    packet: &rsi_sim::rules::DecisionPacket,
) -> Result<String> {
    let include_facts = match variant {
        "hybrid" => false,
        "hybrid+facts" => true,
        other => bail!("unknown hybrid read variant {other:?}"),
    };
    let mut parts: Vec<String> = Vec::new();
    if include_facts {
        let fact_lines: Vec<String> = packet
            .facts
            .iter()
            .filter(|f| f.key != "memory")
            .map(|f| format!("- {}: {}", escape_lines(&f.key), escape_lines(&f.value)))
            .collect();
        if !fact_lines.is_empty() {
            parts.push(format!("Status:\n{}", fact_lines.join("\n")));
        }
    }
    if !packet.evidence.is_empty() {
        let ev_lines: Vec<String> = packet
            .evidence
            .iter()
            .map(|e| {
                format!(
                    "- [{}] {}",
                    escape_lines(&e.reference),
                    escape_lines(&e.text)
                )
            })
            .collect();
        parts.push(format!("Evidence:\n{}", ev_lines.join("\n")));
    }
    let ctx = parts.join("\n\n");
    let q = escape_lines(&packet.question);
    if ctx.is_empty() {
        Ok(format!("\nQuestion: {q}\n\nAnswer:"))
    } else {
        Ok(format!("\n{ctx}\n\nQuestion: {q}\n\nAnswer:"))
    }
}

/// Frozen snapshot of a single agent's recurrent state inside a [`ScoringBackend`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackendStateSnapshot {
    pub agent_key: String,
    pub state_vec: Vec<f32>,
    pub step_count: u64,
    pub digest_hex: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rwkv7_att_shift: Option<Vec<Vec<f32>>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rwkv7_ffn_shift: Option<Vec<Vec<f32>>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rwkv7_wkv: Option<Vec<Vec<f32>>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rwkv7_ingested_events: Option<usize>,
}

/// Unified scoring/embedding backend trait for pure-Rust `rsi-runner`.
pub trait ScoringBackend {
    /// Action/state projection embedding dimension (typically `512`).
    fn dim(&self) -> usize;

    /// Input feature dimension feeding `ProjectionHead` (typically `4096` or synthetic dim).
    fn feature_dim(&self) -> usize;

    /// Effective clamped logit scale `min(exp(logit_scale), 100.0)`.
    fn logit_scale(&self) -> f32;

    /// Human-readable backend identifier.
    fn backend_name(&self) -> &str;

    /// Whether this backend consumes exact simulator `StreamRecord`s (full RWKV-7 mode).
    fn needs_event_streams(&self) -> bool {
        false
    }

    /// Encode candidate or communication texts into unit-norm `dim`-d vectors.
    fn encode_texts(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>>;

    /// Ingest an event text into an agent's recurrent state.
    fn ingest_state_text(&mut self, agent_key: &str, text: &str) -> Result<()>;

    /// Delta-ingest exact simulator `StreamRecord`s up to `target_offset` into an agent's recurrent state.
    fn ingest_stream_events(
        &mut self,
        agent_key: &str,
        events: &[rsi_sim::world::StreamRecord],
        target_offset: usize,
    ) -> Result<()> {
        let end = target_offset.min(events.len());
        let txt = render_stream_events(&events[..end]);
        self.ingest_state_text(agent_key, &txt)
    }

    /// Read the current raw feature vector (`feature_dim`) for `agent_key`.
    /// If `decision_key` is provided and present in a fixture feature store, returns the exact fixture vector.
    fn read_state_features(
        &mut self,
        agent_key: &str,
        decision_key: Option<&str>,
    ) -> Result<Vec<f32>>;

    /// Read raw `feature_dim` features for a `DecisionPacket` (hybrid read suffix on a non-mutating
    /// copy of the agent's recurrent state for real RWKV-7 backends, or `read_state_features` fallback).
    fn read_packet_features(
        &mut self,
        agent_key: &str,
        decision_key: Option<&str>,
        _packet: &rsi_sim::rules::DecisionPacket,
    ) -> Result<Vec<f32>> {
        self.read_state_features(agent_key, decision_key)
    }

    /// Read raw `feature_dim` features using a custom non-mutating query suffix on the agent's
    /// recurrent state (used by cross-task adapters like `epistemic-foraging-v1`).
    fn read_state_features_with_query(
        &mut self,
        agent_key: &str,
        decision_key: Option<&str>,
        _query_suffix: &str,
    ) -> Result<Vec<f32>> {
        self.read_state_features(agent_key, decision_key)
    }

    /// Project a raw `feature_dim` vector through `ProjectionHead` to an L2-normalized `dim`-d vector `z0`.
    fn project_features(&mut self, features: &[f32]) -> Result<Vec<f32>>;

    /// Take a frozen snapshot of an agent's recurrent state for non-mutating branch rollouts.
    fn snapshot_state(&self, agent_key: &str) -> Result<BackendStateSnapshot>;

    /// Restore an agent's recurrent state from a frozen snapshot.
    fn restore_state(&mut self, agent_key: &str, snap: &BackendStateSnapshot) -> Result<()>;

    /// Clear all agent recurrent states (e.g. between episodes).
    fn clear_states(&mut self);

    /// Access the underlying `ProjectionHead` if loaded.
    fn projection_head(&self) -> Option<&ProjectionHead>;
}

/// Deterministic unit-norm vector generator from `(domain, text, dim)` using SHA-256 counter mode.
/// Used for deterministic synthetic tests and fixture fallbacks when no GPU encoder weights are present.
pub fn deterministic_unit_vec(domain: &str, text: &str, dim: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; dim];
    let mut i = 0usize;
    let mut block = 0u32;
    while i < dim {
        let mut h = Sha256::new();
        h.update(domain.as_bytes());
        h.update(b":");
        h.update(text.as_bytes());
        h.update(b":");
        h.update(block.to_le_bytes());
        let dig = h.finalize();
        for chunk in dig.as_chunks::<4>().0 {
            if i >= dim {
                break;
            }
            let bits = u32::from_le_bytes(*chunk);
            let signed = ((bits as f64 / u32::MAX as f64) * 2.0 - 1.0) as f32;
            out[i] = signed;
            i += 1;
        }
        block += 1;
    }
    l2_normalize_in_place(&mut out);
    out
}

pub fn l2_normalize_in_place(v: &mut [f32]) {
    let norm_sq: f64 = v.iter().map(|&x| (x as f64) * (x as f64)).sum();
    let norm = norm_sq.sqrt().max(1e-12);
    for x in v.iter_mut() {
        *x = (*x as f64 / norm) as f32;
    }
}

/// Deterministic recurrent state step for CPU fixture / native fallback simulation.
fn deterministic_state_step(state: &mut [f32], text: &str, step_count: u64) {
    let delta = deterministic_unit_vec(&format!("state:{step_count}"), text, state.len());
    for (s, d) in state.iter_mut().zip(delta.iter()) {
        *s = 0.85 * *s + 0.15 * *d;
    }
    l2_normalize_in_place(state);
}

fn state_digest(state: &[f32], step_count: u64) -> String {
    let mut h = Sha256::new();
    for &x in state {
        h.update(x.to_le_bytes());
    }
    h.update(step_count.to_le_bytes());
    format!("{:x}", h.finalize())
}

/// Cached & Fixture Replay backend loading real `projection.safetensors`, `input-features.safetensors`,
/// `embedding.json`, and `actions.sqlite` caches in pure Rust `f32`/`f64`.
pub struct CachedFixtureBackend {
    projection: Option<ProjectionHead>,
    dim: usize,
    feature_dim: usize,
    logit_scale: f32,
    cache: SqliteActionCache,
    saved_features: BTreeMap<String, Vec<f32>>,
    saved_embeddings: HashMap<String, Vec<f32>>,
    agent_states: HashMap<String, (Vec<f32>, u64)>,
    embedding_manifest: Option<Value>,
}

impl CachedFixtureBackend {
    /// Construct a fixture backend from an optional projection directory, optional SQLite cache,
    /// and optional saved `input-features.safetensors` / `embedding.json`.
    pub fn new(
        projection_dir: Option<&Path>,
        cache_sqlite: Option<&Path>,
        features_safetensors: Option<&Path>,
        embedding_json: Option<&Path>,
        default_dim: usize,
        default_feature_dim: usize,
    ) -> Result<Self> {
        let projection = if let Some(dir) = projection_dir {
            let (head, _meta) = ProjectionHead::load_dir(dir)
                .with_context(|| format!("load ProjectionHead from {}", dir.display()))?;
            Some(head)
        } else {
            None
        };

        let (dim, feature_dim, logit_scale) = if let Some(ref p) = projection {
            (
                p.proj_dim(),
                p.feature_dim(),
                p.logit_scale.exp().min(MAX_LOGIT_SCALE),
            )
        } else {
            (default_dim, default_feature_dim, 10.0_f32)
        };

        let rev = json!({
            "backend": "cached_fixture",
            "dim": dim,
            "feature_dim": feature_dim,
            "projection_sha256": projection.as_ref().map(|p| p.sha256.clone()),
        });
        let cache = SqliteActionCache::open(
            cache_sqlite,
            dim,
            &rev,
            DEFAULT_CANDIDATE_TEMPLATE,
            None,
            65536,
        )?;

        let mut saved_features = BTreeMap::new();
        if let Some(fpath) = features_safetensors
            && fpath.is_file()
        {
            let st = SafeTensorsFile::load(fpath)
                .with_context(|| format!("load features safetensors {}", fpath.display()))?;
            for (k, td) in &st.tensors {
                saved_features.insert(k.clone(), td.as_f32()?);
            }
        }

        let mut saved_embeddings = HashMap::new();
        let mut embedding_manifest = None;
        if let Some(epath) = embedding_json
            && epath.is_file()
        {
            let raw = fs::read_to_string(epath)
                .with_context(|| format!("read embedding manifest {}", epath.display()))?;
            let val: Value = serde_json::from_str(&raw)?;
            if let Some(map) = val.get("vectors").and_then(|v| v.as_object()) {
                for (text, arr) in map {
                    if let Some(nums) = arr.as_array() {
                        let vec: Vec<f32> = nums
                            .iter()
                            .filter_map(|n| n.as_f64().map(|x| x as f32))
                            .collect();
                        if vec.len() == dim {
                            saved_embeddings.insert(text.clone(), vec);
                        }
                    }
                }
            }
            embedding_manifest = Some(val);
        }

        Ok(Self {
            projection,
            dim,
            feature_dim,
            logit_scale,
            cache,
            saved_features,
            saved_embeddings,
            agent_states: HashMap::new(),
            embedding_manifest,
        })
    }

    pub fn cache(&self) -> &SqliteActionCache {
        &self.cache
    }

    pub fn cache_mut(&mut self) -> &mut SqliteActionCache {
        &mut self.cache
    }

    pub fn saved_features_count(&self) -> usize {
        self.saved_features.len()
    }

    pub fn embedding_manifest(&self) -> Option<&Value> {
        self.embedding_manifest.as_ref()
    }

    pub fn insert_fixture_embedding(
        &mut self,
        text: impl Into<String>,
        vec: Vec<f32>,
    ) -> Result<()> {
        if vec.len() != self.dim {
            bail!(
                "fixture embedding dim mismatch: expected {}, got {}",
                self.dim,
                vec.len()
            );
        }
        self.saved_embeddings.insert(text.into(), vec);
        Ok(())
    }

    pub fn insert_fixture_feature(&mut self, key: impl Into<String>, feat: Vec<f32>) -> Result<()> {
        if feat.len() != self.feature_dim {
            bail!(
                "fixture feature dim mismatch: expected {}, got {}",
                self.feature_dim,
                feat.len()
            );
        }
        self.saved_features.insert(key.into(), feat);
        Ok(())
    }
}

impl ScoringBackend for CachedFixtureBackend {
    fn dim(&self) -> usize {
        self.dim
    }

    fn feature_dim(&self) -> usize {
        self.feature_dim
    }

    fn logit_scale(&self) -> f32 {
        self.logit_scale
    }

    fn backend_name(&self) -> &str {
        "cached-fixture-rust"
    }

    fn encode_texts(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let dim = self.dim;
        let saved = &self.saved_embeddings;
        self.cache.get_or_encode_texts(texts, |missing| {
            Ok(missing
                .iter()
                .map(|t| {
                    if let Some(v) = saved.get(t) {
                        v.clone()
                    } else {
                        deterministic_unit_vec("action_text", t, dim)
                    }
                })
                .collect())
        })
    }

    fn ingest_state_text(&mut self, agent_key: &str, text: &str) -> Result<()> {
        let fdim = self.feature_dim;
        let entry = self
            .agent_states
            .entry(agent_key.to_string())
            .or_insert_with(|| (vec![0.0_f32; fdim], 0));
        deterministic_state_step(&mut entry.0, text, entry.1);
        entry.1 += 1;
        Ok(())
    }

    fn read_state_features(
        &mut self,
        agent_key: &str,
        decision_key: Option<&str>,
    ) -> Result<Vec<f32>> {
        if let Some(dk) = decision_key
            && let Some(feat) = self.saved_features.get(dk)
        {
            return Ok(feat.clone());
        }
        if let Some((state, _)) = self.agent_states.get(agent_key) {
            return Ok(state.clone());
        }
        Ok(deterministic_unit_vec(
            "init_state",
            agent_key,
            self.feature_dim,
        ))
    }

    fn read_state_features_with_query(
        &mut self,
        agent_key: &str,
        decision_key: Option<&str>,
        query_suffix: &str,
    ) -> Result<Vec<f32>> {
        if let Some(dk) = decision_key
            && let Some(feat) = self.saved_features.get(dk)
        {
            return Ok(feat.clone());
        }
        let mut base = self.read_state_features(agent_key, None)?;
        let qv = deterministic_unit_vec("query_suffix", query_suffix, self.feature_dim);
        for (b, q) in base.iter_mut().zip(qv.iter()) {
            *b = 0.35 * *b + 0.65 * *q;
        }
        l2_normalize_in_place(&mut base);
        Ok(base)
    }

    fn project_features(&mut self, features: &[f32]) -> Result<Vec<f32>> {
        if let Some(ref proj) = self.projection {
            Ok(proj.project_f32(features)?)
        } else {
            let mut out = vec![0.0_f32; self.dim];
            for (i, slot) in out.iter_mut().enumerate() {
                let mut acc = 0.0_f32;
                for (j, &x) in features.iter().enumerate() {
                    if (i + j) % 7 == 0 {
                        acc += x;
                    } else if (i + j) % 7 == 3 {
                        acc -= 0.5 * x;
                    }
                }
                *slot = acc;
            }
            l2_normalize_in_place(&mut out);
            Ok(out)
        }
    }

    fn snapshot_state(&self, agent_key: &str) -> Result<BackendStateSnapshot> {
        let (state_vec, step_count) = self
            .agent_states
            .get(agent_key)
            .cloned()
            .unwrap_or_else(|| (vec![0.0_f32; self.feature_dim], 0));
        let digest_hex = state_digest(&state_vec, step_count);
        Ok(BackendStateSnapshot {
            agent_key: agent_key.to_string(),
            state_vec,
            step_count,
            digest_hex,
            rwkv7_att_shift: None,
            rwkv7_ffn_shift: None,
            rwkv7_wkv: None,
            rwkv7_ingested_events: None,
        })
    }

    fn restore_state(&mut self, agent_key: &str, snap: &BackendStateSnapshot) -> Result<()> {
        if snap.state_vec.len() != self.feature_dim {
            bail!(
                "snapshot feature_dim mismatch for {agent_key}: got {}, expected {}",
                snap.state_vec.len(),
                self.feature_dim
            );
        }
        self.agent_states.insert(
            agent_key.to_string(),
            (snap.state_vec.clone(), snap.step_count),
        );
        Ok(())
    }

    fn clear_states(&mut self) {
        self.agent_states.clear();
    }

    fn projection_head(&self) -> Option<&ProjectionHead> {
        self.projection.as_ref()
    }
}

/// Native pure-Rust CPU backend composing `rsi_compiler::ProjectionHead`, `SqliteActionCache`,
/// and `swarm_model::ActionEmbeddingCache` with deterministic recurrent state folding.
pub struct NativeRustBackend {
    inner: CachedFixtureBackend,
    model_id: String,
    weights_path: Option<PathBuf>,
}

impl NativeRustBackend {
    pub fn load(
        projection_dir: &Path,
        cache_sqlite: Option<&Path>,
        weights_path: Option<PathBuf>,
    ) -> Result<Self> {
        let inner =
            CachedFixtureBackend::new(Some(projection_dir), cache_sqlite, None, None, 512, 4096)?;
        let model_id = weights_path
            .as_ref()
            .and_then(|p| p.file_name())
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| "native-rwkv7-cpu".to_string());
        Ok(Self {
            inner,
            model_id,
            weights_path,
        })
    }

    pub fn model_id(&self) -> &str {
        &self.model_id
    }

    pub fn weights_path(&self) -> Option<&Path> {
        self.weights_path.as_deref()
    }
}

impl ScoringBackend for NativeRustBackend {
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    fn feature_dim(&self) -> usize {
        self.inner.feature_dim()
    }

    fn logit_scale(&self) -> f32 {
        self.inner.logit_scale()
    }

    fn backend_name(&self) -> &str {
        "native-rust-cpu"
    }

    fn encode_texts(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        self.inner.encode_texts(texts)
    }

    fn ingest_state_text(&mut self, agent_key: &str, text: &str) -> Result<()> {
        self.inner.ingest_state_text(agent_key, text)
    }

    fn read_state_features(
        &mut self,
        agent_key: &str,
        decision_key: Option<&str>,
    ) -> Result<Vec<f32>> {
        self.inner.read_state_features(agent_key, decision_key)
    }

    fn project_features(&mut self, features: &[f32]) -> Result<Vec<f32>> {
        self.inner.project_features(features)
    }

    fn snapshot_state(&self, agent_key: &str) -> Result<BackendStateSnapshot> {
        self.inner.snapshot_state(agent_key)
    }

    fn restore_state(&mut self, agent_key: &str, snap: &BackendStateSnapshot) -> Result<()> {
        self.inner.restore_state(agent_key, snap)
    }

    fn clear_states(&mut self) {
        self.inner.clear_states();
    }

    fn projection_head(&self) -> Option<&ProjectionHead> {
        self.inner.projection_head()
    }
}

/// Configuration options for loading real full-depth safetensors weights into [`CudaResidentBackend`].
#[cfg(feature = "cuda")]
#[derive(Debug, Clone, Default)]
pub struct CudaResidentOptions {
    /// Optional path to `action_head.safetensors` (CLM action head MLP).
    pub action_head_path: Option<PathBuf>,
    /// Optional path to `lora.safetensors` (auto-discovered in `from_bundle`, folded if non-zero).
    pub lora_path: Option<PathBuf>,
    /// LoRA alpha scaling (default `16.0`).
    pub lora_alpha: Option<f32>,
    /// Optional path to HuggingFace RWKV-7 G1j safetensors directory (`config.json` + `model.safetensors` + `tokenizer.json`).
    pub rwkv7_dir: Option<PathBuf>,
    /// Optional maximum number of RWKV-7 layers to load (`None` = all 24 layers, full depth).
    pub max_rwkv7_layers: Option<usize>,
    /// Optional path to HuggingFace Qwen3 safetensors directory (`config.json` + `model*.safetensors` + `tokenizer.json`).
    pub qwen3_dir: Option<PathBuf>,
    /// Optional maximum number of Qwen3 layers to load (`None` = all 36 layers, full depth).
    pub max_qwen3_layers: Option<usize>,
    /// Maximum token length for Qwen3 action encoding (default `2048`, keep-head truncation).
    pub qwen3_max_tokens: Option<usize>,
    /// Hybrid read variant (`"hybrid"` default or `"hybrid+facts"`).
    pub read_variant: Option<String>,
    /// Optional path to `actions.sqlite` action embedding cache.
    pub cache_sqlite: Option<PathBuf>,
    /// Optional path to pre-embedded `embedding.json` vector store.
    pub embedding_json: Option<PathBuf>,
    /// Optional path to pre-captured `input-features.safetensors`.
    pub features_safetensors: Option<PathBuf>,
    /// Optional served `action_space_revision` JSON (auto-discovered from `bundle.json` or `projection.json`).
    pub action_space_revision: Option<Value>,
    /// Optional `serving_tag` JSON for exact SQLite action cache namespace parity.
    pub serving_tag: Option<Value>,
    /// Optional expected `action_head_sha256` for `#150` `served_head_verifications`.
    pub action_head_sha256: Option<String>,
    /// When `true` (or when `BackendMode::Cuda`), strictly refuse synthetic fallback vectors on cache miss
    /// or missing RWKV-7 weights!
    pub strict_no_synthetic_fallback: bool,
}

/// GPU/CPU-ref resident backend composing `swarm-cuda`'s `ResidentProjectionHead`,
/// full-depth `ResidentRwkv7G1jModel` + `RwkvTokenizer`, full-depth `ResidentQwen3Encoder`,
/// GPU-resident `action_head.safetensors`, `SqliteActionCache`, and `ResidentGdnState`.
#[cfg(feature = "cuda")]
pub struct CudaResidentBackend {
    engine: SwarmGpuEngine,
    rwkv7_g1j: Option<ResidentRwkv7G1jModel>,
    rwkv7_tokenizer: Option<RwkvTokenizer>,
    qwen3_enc: Option<ResidentQwen3Encoder>,
    qwen3_max_tokens: usize,
    read_variant: String,
    proj_head: ResidentProjectionHead,
    action_head: Option<ResidentProjectionHead>,
    action_head_sha256: Option<String>,
    gdn_state: ResidentGdnState,
    compiler_proj: ProjectionHead,
    cache: SqliteActionCache,
    saved_features: BTreeMap<String, Vec<f32>>,
    saved_embeddings: HashMap<String, Vec<f32>>,
    dim: usize,
    feature_dim: usize,
    logit_scale: f32,
    strict_no_synthetic_fallback: bool,
    g1j_states: HashMap<String, Rwkv7G1jState>,
    agent_states: HashMap<String, (Vec<f32>, u64)>,
}

#[cfg(feature = "cuda")]
impl CudaResidentBackend {
    /// Initialize a resident backend from a real `Projection.head` directory (`projection.json` +
    /// `projection.safetensors`) and optional full-depth safetensors weights for `action_head`,
    /// `RWKV7-G1j-1.5B`, and `Qwen3-8B`.
    pub fn from_dir(
        mode: BackendMode,
        projection_dir: &Path,
        opts: CudaResidentOptions,
    ) -> Result<Self> {
        let engine = SwarmGpuEngine::new(mode).map_err(|e| anyhow::anyhow!("{e}"))?;
        let (compiler_proj, _proj_meta) = ProjectionHead::load_dir(projection_dir)?;
        let proj_json: Value = projection_dir
            .join("projection.json")
            .is_file()
            .then(|| fs::read_to_string(projection_dir.join("projection.json")).ok())
            .flatten()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or(Value::Null);
        let cuda_proj = CudaProjectionHead::load_dir(projection_dir)
            .map_err(|e| anyhow::anyhow!("load swarm-cuda ProjectionHead: {e}"))?;
        let proj_head = ResidentProjectionHead::new(&engine, &cuda_proj, 1)
            .map_err(|e| anyhow::anyhow!("{e}"))?;

        let action_head = if let Some(ref ah_path) = opts.action_head_path {
            let cuda_ah = CudaProjectionHead::load_safetensors_file(ah_path)
                .map_err(|e| anyhow::anyhow!("load swarm-cuda action_head: {e}"))?;
            Some(
                ResidentProjectionHead::new(&engine, &cuda_ah, 1)
                    .map_err(|e| anyhow::anyhow!("{e}"))?,
            )
        } else {
            None
        };

        let dim = compiler_proj.proj_dim();
        let feature_dim = compiler_proj.feature_dim();
        let logit_scale = compiler_proj.logit_scale.exp().min(MAX_LOGIT_SCALE);

        let (rwkv7_g1j, rwkv7_tokenizer) = if let Some(ref rwkv_dir) = opts.rwkv7_dir {
            let tok_path = rwkv_dir.join("tokenizer.json");
            let tok = RwkvTokenizer::from_g1j_file(&tok_path).with_context(|| {
                format!("load RWKV-7 G1j tokenizer from {}", tok_path.display())
            })?;
            let model = ResidentRwkv7G1jModel::load_safetensors_dir(
                &engine,
                rwkv_dir,
                opts.max_rwkv7_layers,
                opts.lora_path.as_deref(),
                opts.lora_alpha.unwrap_or(16.0),
            )
            .map_err(|e| anyhow::anyhow!("load full-depth RWKV-7 G1j safetensors: {e}"))?;
            (Some(model), Some(tok))
        } else {
            (None, None)
        };

        let qwen3_max_tokens = opts.qwen3_max_tokens.unwrap_or(2048).max(1);
        let qwen3_enc = if let Some(ref qwen_dir) = opts.qwen3_dir {
            let enc = ResidentQwen3Encoder::load_safetensors_dir(
                &engine,
                qwen_dir,
                opts.max_qwen3_layers,
            )
            .map_err(|e| anyhow::anyhow!("load full-depth Qwen3 safetensors: {e}"))?;
            Some(enc)
        } else {
            None
        };

        let gdn_dim = dim.clamp(1, 64);
        let gdn_state = ResidentGdnState::new(&engine, 1, gdn_dim, gdn_dim)
            .map_err(|e| anyhow::anyhow!("{e}"))?;

        let mut saved_features = BTreeMap::new();
        if let Some(ref fpath) = opts.features_safetensors
            && fpath.is_file()
        {
            let st = SafeTensorsFile::load(fpath)
                .with_context(|| format!("load features safetensors {}", fpath.display()))?;
            for (k, td) in &st.tensors {
                saved_features.insert(k.clone(), td.as_f32()?);
            }
        }

        let mut saved_embeddings = HashMap::new();
        if let Some(ref epath) = opts.embedding_json
            && epath.is_file()
        {
            let raw = fs::read_to_string(epath)
                .with_context(|| format!("read embedding manifest {}", epath.display()))?;
            let val: Value = serde_json::from_str(&raw)?;
            if let Some(map) = val.get("vectors").and_then(|v| v.as_object()) {
                for (text, arr) in map {
                    if let Some(nums) = arr.as_array() {
                        let vec: Vec<f32> = nums
                            .iter()
                            .filter_map(|n| n.as_f64().map(|x| x as f32))
                            .collect();
                        if vec.len() == dim {
                            saved_embeddings.insert(text.clone(), vec);
                        }
                    }
                }
            }
        }

        let action_space_rev = opts
            .action_space_revision
            .clone()
            .or_else(|| proj_json.get("action_space_revision").cloned())
            .unwrap_or_else(|| {
                json!({
                    "backend": "swarm_cuda_resident",
                    "device": engine.device_name(),
                    "projection_sha256": compiler_proj.sha256,
                })
            });
        let serving_tag = opts.serving_tag.clone().or_else(|| {
            if proj_json.get("action_space_revision").is_some() {
                Some(json!({"encoder_compile": false}))
            } else {
                None
            }
        });
        let action_head_sha256 = opts.action_head_sha256.clone().or_else(|| {
            action_space_rev
                .get("head_sha256")
                .and_then(Value::as_str)
                .map(str::to_string)
        });

        let cache = SqliteActionCache::open(
            opts.cache_sqlite.as_deref(),
            dim,
            &action_space_rev,
            DEFAULT_CANDIDATE_TEMPLATE,
            serving_tag.as_ref(),
            65536,
        )?;
        if let (Some(cache_path), Some(head_sha)) =
            (opts.cache_sqlite.as_deref(), action_head_sha256.as_deref())
        {
            SqliteActionCache::check_served_cache_clean_or_verified(
                cache_path,
                &[cache.text_namespace(), cache.namespace()],
                head_sha,
            )?;
        }

        let read_variant = opts
            .read_variant
            .clone()
            .or_else(|| {
                proj_json
                    .get("read_variant")
                    .and_then(Value::as_str)
                    .map(str::to_string)
            })
            .unwrap_or_else(|| "hybrid".to_string());

        let strict_no_synthetic_fallback =
            opts.strict_no_synthetic_fallback || mode == BackendMode::Cuda;

        Ok(Self {
            engine,
            rwkv7_g1j,
            rwkv7_tokenizer,
            qwen3_enc,
            qwen3_max_tokens,
            read_variant,
            proj_head,
            action_head,
            action_head_sha256,
            gdn_state,
            compiler_proj,
            cache,
            saved_features,
            saved_embeddings,
            dim,
            feature_dim,
            logit_scale,
            strict_no_synthetic_fallback,
            g1j_states: HashMap::new(),
            agent_states: HashMap::new(),
        })
    }

    /// Initialize a resident backend directly from a served or derived bundle directory
    /// (auto-discovering `policy/projection.safetensors` or `projection.safetensors`,
    /// `action_head.safetensors`, `lora.safetensors`, and `bundle.json` revisions).
    pub fn from_bundle(
        mode: BackendMode,
        bundle_dir: &Path,
        mut opts: CudaResidentOptions,
    ) -> Result<Self> {
        let proj_dir = if bundle_dir
            .join("policy")
            .join("projection.safetensors")
            .is_file()
        {
            bundle_dir.join("policy")
        } else if bundle_dir.join("projection.safetensors").is_file() {
            bundle_dir.to_path_buf()
        } else {
            bail!(
                "no projection.safetensors found in {} or {}/policy",
                bundle_dir.display(),
                bundle_dir.display()
            );
        };
        if opts.action_head_path.is_none() {
            let ah = bundle_dir.join("action_head.safetensors");
            if ah.is_file() {
                opts.action_head_path = Some(ah);
            }
        }
        if opts.lora_path.is_none() {
            let lp = bundle_dir.join("lora.safetensors");
            if lp.is_file() {
                opts.lora_path = Some(lp);
            }
        }
        let bundle_json = bundle_dir.join("bundle.json");
        if bundle_json.is_file()
            && let Ok(raw) = fs::read_to_string(&bundle_json)
            && let Ok(bval) = serde_json::from_str::<Value>(&raw)
        {
            if opts.action_space_revision.is_none() {
                opts.action_space_revision = bval.get("action_space_revision").cloned();
            }
            if opts.read_variant.is_none() {
                opts.read_variant = bval
                    .get("read_variant")
                    .and_then(Value::as_str)
                    .map(str::to_string);
            }
            if opts.lora_alpha.is_none() {
                opts.lora_alpha = bval
                    .get("memory_revision")
                    .and_then(|m| m.get("lora"))
                    .and_then(|l| l.get("alpha"))
                    .and_then(Value::as_f64)
                    .map(|a| a as f32);
            }
        }
        Self::from_dir(mode, &proj_dir, opts)
    }

    pub fn is_cuda(&self) -> bool {
        self.engine.is_cuda()
    }

    pub fn device_name(&self) -> &str {
        self.engine.device_name()
    }

    pub fn compute_capability(&self) -> Option<(i32, i32)> {
        self.engine.compute_capability()
    }

    pub fn has_rwkv7(&self) -> bool {
        self.rwkv7_g1j.is_some()
    }

    pub fn rwkv7_layers(&self) -> usize {
        self.rwkv7_g1j.as_ref().map_or(0, |m| m.num_layers())
    }

    pub fn has_qwen3(&self) -> bool {
        self.qwen3_enc.is_some()
    }

    pub fn qwen3_layers(&self) -> usize {
        self.qwen3_enc.as_ref().map_or(0, |m| m.num_layers())
    }

    pub fn has_action_head(&self) -> bool {
        self.action_head.is_some()
    }

    pub fn action_head_sha256(&self) -> Option<&str> {
        self.action_head_sha256.as_deref()
    }

    pub fn rwkv7_g1j_mut(&mut self) -> Option<&mut ResidentRwkv7G1jModel> {
        self.rwkv7_g1j.as_mut()
    }

    pub fn qwen3_enc_mut(&mut self) -> Option<&mut ResidentQwen3Encoder> {
        self.qwen3_enc.as_mut()
    }

    pub fn cache(&self) -> &SqliteActionCache {
        &self.cache
    }

    /// Record `#150` `served_head_verifications` provenance after verified GPU text encoding.
    pub fn record_served_head_verified(&self) -> Result<()> {
        if let Some(ref sha) = self.action_head_sha256 {
            self.cache.record_served_head_verification(sha)?;
        }
        Ok(())
    }

    /// Project a raw encoder hidden vector through GPU-resident `action_head.safetensors`.
    pub fn project_action_hidden(&mut self, encoder_hidden: &[f32]) -> Result<Vec<f32>> {
        let head = self
            .action_head
            .as_mut()
            .ok_or_else(|| anyhow::anyhow!("action_head.safetensors not loaded"))?;
        let mut out = vec![0.0_f32; self.dim];
        head.forward_unit(encoder_hidden, &mut out)
            .map_err(|e| anyhow::anyhow!("resident action_head forward: {e}"))?;
        Ok(out)
    }

    pub fn gdn_state(&self) -> &ResidentGdnState {
        &self.gdn_state
    }
}

#[cfg(feature = "cuda")]
impl ScoringBackend for CudaResidentBackend {
    fn dim(&self) -> usize {
        self.dim
    }

    fn feature_dim(&self) -> usize {
        self.feature_dim
    }

    fn logit_scale(&self) -> f32 {
        self.logit_scale
    }

    fn backend_name(&self) -> &str {
        if self.engine.is_cuda() {
            "swarm-cuda-gpu"
        } else {
            "swarm-cuda-cpu-ref"
        }
    }

    fn needs_event_streams(&self) -> bool {
        self.rwkv7_g1j.is_some()
    }

    fn encode_texts(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let dim = self.dim;
        let qwen3_enc = &mut self.qwen3_enc;
        let action_head = &mut self.action_head;
        let saved = &self.saved_embeddings;
        let max_tokens = self.qwen3_max_tokens;
        let strict = self.strict_no_synthetic_fallback;

        let encoded = self.cache.get_or_encode_texts(texts, |missing| {
            let mut results: Vec<Option<Vec<f32>>> = vec![None; missing.len()];
            let mut qwen_indices: Vec<usize> = Vec::new();
            let mut qwen_texts: Vec<String> = Vec::new();

            for (idx, text) in missing.iter().enumerate() {
                if let Some(v) = saved.get(text) {
                    results[idx] = Some(v.clone());
                } else if qwen3_enc.is_some() {
                    qwen_indices.push(idx);
                    qwen_texts.push(text.clone());
                } else if strict {
                    bail!(
                        "strict CUDA mode cache miss for text {text:?}: pass --qwen3-dir or pre-embed via `rsi-run embed`"
                    );
                } else {
                    results[idx] = Some(deterministic_unit_vec("action_text", text, dim));
                }
            }

            if !qwen_texts.is_empty()
                && let Some(qwen) = qwen3_enc.as_mut()
            {
                let pooled_batch = qwen
                    .encode_texts_batch(&qwen_texts, max_tokens, 32)
                    .map_err(|e| anyhow::anyhow!("full-depth qwen3 encode_texts_batch: {e}"))?;
                for ((&orig_idx, text), pooled) in qwen_indices
                    .iter()
                    .zip(qwen_texts.iter())
                    .zip(pooled_batch)
                {
                    if let Some(ah) = action_head.as_mut() {
                        if ah.head().inp.in_dim != pooled.len() {
                            bail!(
                                "action_head input dim ({}) != Qwen3 hidden dim ({})",
                                ah.head().inp.in_dim,
                                pooled.len()
                            );
                        }
                        let mut out = vec![0.0_f32; dim];
                        ah.forward_unit(&pooled, &mut out)
                            .map_err(|e| anyhow::anyhow!("resident action_head forward: {e}"))?;
                        results[orig_idx] = Some(out);
                    } else if strict {
                        bail!(
                            "strict CUDA mode refuses encoding without action_head.safetensors (missing text: {text:?})"
                        );
                    } else {
                        let mut v = vec![0.0_f32; dim];
                        for (i, slot) in v.iter_mut().enumerate() {
                            *slot = pooled[i % pooled.len()];
                        }
                        l2_normalize_in_place(&mut v);
                        results[orig_idx] = Some(v);
                    }
                }
            }

            Ok(results
                .into_iter()
                .map(|v| v.expect("every missing text resolved"))
                .collect())
        })?;
        if self.qwen3_enc.is_some() && self.action_head.is_some() {
            self.record_served_head_verified()?;
        }
        Ok(encoded)
    }

    fn ingest_state_text(&mut self, agent_key: &str, text: &str) -> Result<()> {
        if let (Some(rwkv), Some(tok)) = (self.rwkv7_g1j.as_mut(), self.rwkv7_tokenizer.as_ref()) {
            let tokens = tok.encode(text);
            let state = self
                .g1j_states
                .entry(agent_key.to_string())
                .or_insert_with(|| rwkv.zero_state());
            rwkv.ingest_tokens(state, &tokens)
                .map_err(|e| anyhow::anyhow!("rwkv7_g1j ingest_tokens: {e}"))?;
            return Ok(());
        }
        if self.strict_no_synthetic_fallback {
            bail!("strict CUDA mode requires --rwkv7-dir for ingest_state_text");
        }
        let fdim = self.feature_dim;
        let entry = self
            .agent_states
            .entry(agent_key.to_string())
            .or_insert_with(|| (vec![0.0_f32; fdim], 0));
        deterministic_state_step(&mut entry.0, text, entry.1);
        entry.1 += 1;
        Ok(())
    }

    fn ingest_stream_events(
        &mut self,
        agent_key: &str,
        events: &[rsi_sim::world::StreamRecord],
        target_offset: usize,
    ) -> Result<()> {
        if let (Some(rwkv), Some(tok)) = (self.rwkv7_g1j.as_mut(), self.rwkv7_tokenizer.as_ref()) {
            let state = self
                .g1j_states
                .entry(agent_key.to_string())
                .or_insert_with(|| rwkv.zero_state());
            let pos = state.ingested_events;
            let end = target_offset.min(events.len());
            if end < pos {
                bail!("{agent_key}: stream target_offset ({end}) precedes ingested_events ({pos})");
            }
            if end > pos {
                let rendered = render_stream_events(&events[pos..end]);
                let tokens = tok.encode(&rendered);
                if !tokens.is_empty() {
                    rwkv.ingest_tokens(state, &tokens)
                        .map_err(|e| anyhow::anyhow!("rwkv7_g1j ingest_stream_events: {e}"))?;
                }
                state.ingested_events = end;
            }
            return Ok(());
        }
        let end = target_offset.min(events.len());
        let txt = render_stream_events(&events[..end]);
        self.ingest_state_text(agent_key, &txt)
    }

    fn read_state_features(
        &mut self,
        agent_key: &str,
        decision_key: Option<&str>,
    ) -> Result<Vec<f32>> {
        if let Some(dk) = decision_key
            && let Some(feat) = self.saved_features.get(dk)
        {
            return Ok(feat.clone());
        }
        if let (Some(rwkv), Some(tok)) = (self.rwkv7_g1j.as_mut(), self.rwkv7_tokenizer.as_ref()) {
            let state = self
                .g1j_states
                .get(agent_key)
                .cloned()
                .unwrap_or_else(|| rwkv.zero_state());
            let tokens = tok.encode("\nQuestion: status\n\nAnswer:");
            return rwkv
                .read_features(&state, &tokens)
                .map_err(|e| anyhow::anyhow!("rwkv7_g1j read_features: {e}"));
        }
        if self.strict_no_synthetic_fallback {
            bail!(
                "strict CUDA mode requires --rwkv7-dir (or saved input-features) for read_state_features"
            );
        }
        if let Some((state, _)) = self.agent_states.get(agent_key) {
            return Ok(state.clone());
        }
        Ok(deterministic_unit_vec(
            "init_state",
            agent_key,
            self.feature_dim,
        ))
    }

    fn read_packet_features(
        &mut self,
        agent_key: &str,
        decision_key: Option<&str>,
        packet: &rsi_sim::rules::DecisionPacket,
    ) -> Result<Vec<f32>> {
        if let Some(dk) = decision_key
            && let Some(feat) = self.saved_features.get(dk)
        {
            return Ok(feat.clone());
        }
        if let (Some(rwkv), Some(tok)) = (self.rwkv7_g1j.as_mut(), self.rwkv7_tokenizer.as_ref()) {
            let state = self
                .g1j_states
                .get(agent_key)
                .cloned()
                .unwrap_or_else(|| rwkv.zero_state());
            let suffix = render_hybrid_read_text(&self.read_variant, packet)?;
            let tokens = tok.encode(&suffix);
            return rwkv
                .read_features(&state, &tokens)
                .map_err(|e| anyhow::anyhow!("rwkv7_g1j read_packet_features: {e}"));
        }
        self.read_state_features(agent_key, decision_key)
    }

    fn read_state_features_with_query(
        &mut self,
        agent_key: &str,
        decision_key: Option<&str>,
        query_suffix: &str,
    ) -> Result<Vec<f32>> {
        if let Some(dk) = decision_key
            && let Some(feat) = self.saved_features.get(dk)
        {
            return Ok(feat.clone());
        }
        if let (Some(rwkv), Some(tok)) = (self.rwkv7_g1j.as_mut(), self.rwkv7_tokenizer.as_ref()) {
            let state = self
                .g1j_states
                .get(agent_key)
                .cloned()
                .unwrap_or_else(|| rwkv.zero_state());
            let tokens = tok.encode(query_suffix);
            return rwkv
                .read_features(&state, &tokens)
                .map_err(|e| anyhow::anyhow!("rwkv7_g1j read_state_features_with_query: {e}"));
        }
        self.read_state_features(agent_key, decision_key)
    }

    fn project_features(&mut self, features: &[f32]) -> Result<Vec<f32>> {
        let mut out = vec![0.0_f32; self.dim];
        self.proj_head
            .forward_unit(features, &mut out)
            .map_err(|e| anyhow::anyhow!("resident projection forward: {e}"))?;
        Ok(out)
    }

    fn snapshot_state(&self, agent_key: &str) -> Result<BackendStateSnapshot> {
        if let Some(ref rwkv) = self.rwkv7_g1j {
            let st = self
                .g1j_states
                .get(agent_key)
                .cloned()
                .unwrap_or_else(|| rwkv.zero_state());
            let digest_hex = st.digest_hex();
            let step_count = st.ingested_events as u64;
            return Ok(BackendStateSnapshot {
                agent_key: agent_key.to_string(),
                state_vec: Vec::new(),
                step_count,
                digest_hex,
                rwkv7_att_shift: Some(st.att_shift),
                rwkv7_ffn_shift: Some(st.ffn_shift),
                rwkv7_wkv: Some(st.wkv),
                rwkv7_ingested_events: Some(st.ingested_events),
            });
        }
        let (state_vec, step_count) = self
            .agent_states
            .get(agent_key)
            .cloned()
            .unwrap_or_else(|| (vec![0.0_f32; self.feature_dim], 0));
        let digest_hex = state_digest(&state_vec, step_count);
        Ok(BackendStateSnapshot {
            agent_key: agent_key.to_string(),
            state_vec,
            step_count,
            digest_hex,
            rwkv7_att_shift: None,
            rwkv7_ffn_shift: None,
            rwkv7_wkv: None,
            rwkv7_ingested_events: None,
        })
    }

    fn restore_state(&mut self, agent_key: &str, snap: &BackendStateSnapshot) -> Result<()> {
        if let (Some(att), Some(ffn), Some(wkv)) = (
            &snap.rwkv7_att_shift,
            &snap.rwkv7_ffn_shift,
            &snap.rwkv7_wkv,
        ) {
            self.g1j_states.insert(
                agent_key.to_string(),
                Rwkv7G1jState {
                    att_shift: att.clone(),
                    ffn_shift: ffn.clone(),
                    wkv: wkv.clone(),
                    ingested_events: snap
                        .rwkv7_ingested_events
                        .unwrap_or(snap.step_count as usize),
                },
            );
            return Ok(());
        }
        self.agent_states.insert(
            agent_key.to_string(),
            (snap.state_vec.clone(), snap.step_count),
        );
        Ok(())
    }

    fn clear_states(&mut self) {
        self.g1j_states.clear();
        self.agent_states.clear();
    }

    fn projection_head(&self) -> Option<&ProjectionHead> {
        Some(&self.compiler_proj)
    }
}
