//! Client for the Python model adapter (`python -m rwkv_clm_adapter.server`), implementing
//! [`InferenceBackend`] for the `reference` and `hybrid` backends.
//!
//! Transport: Unix domain socket, RWCL frames with msgpack meta (`rmp-serde`) and raw
//! tensor blobs (docs/MODEL_ADAPTER.md). The Python process owns the models and every
//! agent's recurrent state; this client holds no model state. Labels come from the server:
//! if the adapter runs its `deterministic-test` stand-ins, [`BackendInfo::kind`] is
//! `DeterministicTest`, never `Reference`/`Hybrid`.

pub mod conn;
pub mod frame;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use self::conn::{ConnError, Connection};
use self::frame::{FrameError, InFrame, KIND_ERROR, Limits, OutTensor};
use crate::backend::{InferenceBackend, ModelError, ModelResult, check_checkpoint_compat};
use crate::types::*;

/// Wire protocol version this client speaks.
pub const PROTOCOL_VERSION: u32 = 1;

/// Which adapter scoring path this backend uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdapterPath {
    /// Released CLM-v0.1-8B + Qwen3-8B on the explicit decision packet.
    Reference,
    /// RWKV-7 snapshot + packet read suffix -> trained projection -> CLM action space.
    Hybrid,
}

#[derive(Clone, Debug)]
pub struct AdapterOptions {
    pub socket: PathBuf,
    pub path: AdapterPath,
    /// Per-call timeout (model calls on a busy host can take seconds; first calls also pay
    /// kernel compilation on the adapter side).
    pub call_timeout: Duration,
    pub limits: Limits,
}

impl AdapterOptions {
    pub fn new(socket: impl Into<PathBuf>, path: AdapterPath) -> Self {
        Self {
            socket: socket.into(),
            path,
            call_timeout: Duration::from_secs(600),
            limits: Limits::default(),
        }
    }
}

// ------------------------------------------------------------------ wire shapes
#[derive(Deserialize)]
struct Response<R> {
    result: R,
}

#[derive(Deserialize, Debug, Default)]
struct ErrDetails {
    agent: Option<String>,
    expected: Option<u64>,
    got: Option<u64>,
    what: Option<String>,
    limit: Option<u64>,
    actual: Option<u64>,
    snapshot: Option<u64>,
    differing: Option<Vec<String>>,
}

#[derive(Deserialize, Debug)]
struct ErrMeta {
    code: String,
    message: String,
    #[serde(default)]
    details: ErrDetails,
}

#[derive(Deserialize)]
struct ErrFrame {
    error: ErrMeta,
}

#[derive(Deserialize)]
struct InfoResult {
    protocol_version: u32,
    adapter_version: String,
    adapter_source_sha256: String,
    memory: MemoryInfo,
    reference: ReferenceInfo,
    hybrid: HybridInfo,
    bundle: Value,
    liveness: Value,
    djev: Value,
    score_kind: String,
    read_summary_tokens: usize,
    keep_packet_memory: bool,
    runtime_revisions: RuntimeRevisions,
    limits: AdapterLimits,
    action_embedding_dim: Option<u32>,
}

#[derive(Deserialize)]
struct AdapterLimits {
    #[serde(flatten)]
    runtime: ContextLimits,
    max_question_bytes: usize,
    max_generate_tokens: usize,
}

#[derive(Deserialize, Serialize)]
struct MemoryInfo {
    kind: String,
    revision: Value,
    state_dims: Vec<u32>,
    #[serde(default)]
    latent: Option<LatentSupport>,
}

#[derive(Deserialize, Serialize)]
struct ReferenceInfo {
    available: bool,
    label: Option<String>,
    revision: Option<Value>,
    scale: Option<f64>,
    max_tokens: Option<usize>,
    packet_memory: Option<String>,
    packet_template: Option<String>,
    candidate_template: Option<String>,
}

#[derive(Deserialize, Serialize)]
struct HybridInfo {
    loaded: bool,
    label: String,
    projection_revision: Option<String>,
    training: Option<Value>,
    untrained_kinds: Vec<String>,
    /// Trained communication heads (Stage D checkpoint), if the adapter reports them.
    comm: Option<CommInfo>,
}

#[derive(Deserialize, Serialize)]
struct CommInfo {
    loaded: bool,
    revision: Option<String>,
    hedge_margin: Option<f32>,
    payload_threshold: Option<f32>,
}

#[derive(Deserialize)]
struct RuntimeRevisions {
    reference: Revisions,
    hybrid: Revisions,
}

#[derive(Deserialize)]
struct VersionResult {
    version: StateVersion,
}

#[derive(Deserialize)]
struct IngestResult {
    results: Vec<IngestItem>,
}

#[derive(Deserialize)]
struct IngestItem {
    ok: Option<StateVersion>,
    error: Option<ErrMeta>,
}

#[derive(Deserialize)]
struct SnapshotResult {
    id: u64,
    version: StateVersion,
}

#[derive(Deserialize)]
struct ReadResult {
    version: StateVersion,
    summary: String,
}

#[derive(Deserialize)]
struct ScoreResult {
    backend: String,
    version: Option<StateVersion>,
    scores: Vec<ScoreItem>,
    /// Revisions the adapter scored with (checked against the ones read at connect).
    #[serde(default)]
    revisions: Option<Revisions>,
    /// Per-component scores behind `scores` (djev fusion), each in candidate order.
    #[serde(default)]
    component_scores: Option<BTreeMap<String, Vec<Option<f64>>>>,
    #[serde(default)]
    fusion: Option<Fusion>,
    #[serde(default)]
    djev_ms: Option<f64>,
    #[serde(default)]
    untrained_kinds: Option<Vec<String>>,
}

#[derive(Deserialize)]
struct ScoreItem {
    index: usize,
    score: f64,
    softmax_over_candidates: f64,
}

#[derive(Deserialize)]
struct GenerateResult {
    text: String,
}

#[derive(Deserialize)]
struct CommResult {
    backend: String,
    version: StateVersion,
    send_gate: Vec<ScoreItem>,
    message_types: Vec<ScoreItem>,
    recipients: Vec<ScoreItem>,
    payload_items: Vec<ScoreItem>,
    #[serde(default)]
    revisions: Option<Revisions>,
}

#[derive(Serialize)]
struct CommArgs<'a> {
    snapshot: u64,
    request: &'a CommRequest,
}

#[derive(Serialize)]
struct AgentArg<'a> {
    agent: &'a str,
}

#[derive(Serialize)]
struct InitArgs<'a> {
    agent: &'a str,
    epoch: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    role: Option<&'a str>,
}

#[derive(Serialize)]
struct IngestArgs<'a> {
    batches: Vec<IngestBatchArg<'a>>,
}

#[derive(Serialize)]
struct IngestBatchArg<'a> {
    agent: &'a AgentId,
    events: Vec<IngestEventArg<'a>>,
}

#[derive(Serialize)]
struct IngestEventArg<'a> {
    offset: u64,
    kind: &'a str,
    text: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    latent: Option<LatentRowsArg<'a>>,
}

#[derive(Serialize)]
struct LatentRowsArg<'a> {
    revision: &'a str,
    rows: [u32; 2],
}

#[derive(Serialize)]
struct SnapshotArg {
    snapshot: u64,
}

#[derive(Serialize)]
struct ReadArgs<'a> {
    snapshot: u64,
    question: &'a str,
    project: bool,
}

#[derive(Serialize)]
struct ScoreArgs<'a> {
    snapshot: u64,
    packet: &'a DecisionPacket,
    candidates: &'a [CandidateAction],
    #[serde(skip_serializing_if = "Option::is_none")]
    view: Option<&'a ScoreView>,
}

#[derive(Serialize)]
struct RestoreArgs<'a> {
    agent: &'a str,
    /// The adapter refuses (before touching live state) if the bytes carry another version.
    expected_version: StateVersion,
}

#[derive(Serialize)]
struct GenerateArgs<'a> {
    snapshot: u64,
    packet: &'a DecisionPacket,
    max_bytes: usize,
}

#[derive(Serialize)]
struct ComposeLatentArgs<'a> {
    snapshot: u64,
    packet: &'a DecisionPacket,
    k: u32,
}

#[derive(Deserialize)]
struct ComposeLatentResult {
    revision: String,
    dims: Vec<u32>,
    dtype: String,
}

// ------------------------------------------------------------------ error mapping
fn static_what(what: Option<&str>) -> &'static str {
    match what {
        Some("event text") => "event text",
        Some("ingest events") => "ingest events",
        Some("decision packet") => "decision packet",
        Some("candidates") => "candidates",
        Some("question") => "question",
        Some("snapshots") => "snapshots",
        Some("agents") => "agents",
        _ => "adapter limit",
    }
}

fn static_op(op: &str) -> &'static str {
    match op {
        "generate" => "generate",
        "compose_latent" => "compose_latent",
        "score_hybrid" => "score_hybrid",
        "read" => "read",
        "score_communication" => "score_communication",
        "fork_state" => "fork_state",
        _ => "adapter op",
    }
}

fn map_error(op: &str, e: ErrMeta) -> ModelError {
    let d = &e.details;
    match e.code.as_str() {
        "UNKNOWN_AGENT" => {
            ModelError::UnknownAgent(AgentId::new(d.agent.clone().unwrap_or(e.message)))
        }
        "UNKNOWN_SNAPSHOT" => {
            ModelError::UnknownSnapshot(SnapshotId(d.snapshot.unwrap_or(u64::MAX)))
        }
        "OFFSET_MISMATCH" => ModelError::OffsetGap {
            agent: AgentId::new(d.agent.clone().unwrap_or_default()),
            expected: d.expected.unwrap_or_default(),
            got: d.got.unwrap_or_default(),
        },
        "LIMIT_EXCEEDED" => ModelError::LimitExceeded {
            what: static_what(d.what.as_deref()),
            limit: d.limit.unwrap_or_default() as usize,
            actual: d.actual.unwrap_or_default() as usize,
        },
        "CHECKPOINT_INVALID" => ModelError::CorruptCheckpoint(e.message),
        "UNSUPPORTED" => ModelError::Unsupported(static_op(op)),
        // An op this adapter build does not know (e.g. `fork_state` against an older adapter):
        // the caller falls back to the general path instead of failing the operation.
        "UNKNOWN_OP" => ModelError::Unsupported(static_op(op)),
        "NO_TRAINED_PROJECTION" => {
            ModelError::Unsupported("hybrid scoring without a trained projection")
        }
        "NO_TRAINED_COMM_POLICY" => ModelError::Unsupported("score_communication"),
        "AGENT_EXISTS" => ModelError::Backend(format!(
            "adapter {op}: agent {} is owned by another live runtime connection: {}",
            d.agent.as_deref().unwrap_or("?"),
            e.message
        )),
        "REVISION_MISMATCH" => ModelError::Backend(format!(
            "adapter revision mismatch: {} (differing: {:?})",
            e.message,
            d.differing.as_deref().unwrap_or_default()
        )),
        _ => ModelError::Backend(format!("adapter {op}: {}: {}", e.code, e.message)),
    }
}

fn conn_err(e: ConnError) -> ModelError {
    match e {
        // The adapter closed the connection or it broke: nothing further can succeed.
        ConnError::Closed(reason) => ModelError::ConnectionLost(format!("adapter: {reason}")),
        // `Timeout` (read-only) and `Poisoned` (state-mutating timeout) are non-fatal: on a
        // poisoned connection `AdapterBackend` reconnects and reconciles on the next call.
        other => ModelError::Backend(other.to_string()),
    }
}

/// A wire timing in milliseconds must be absent or a finite, non-negative, bounded value
/// (see [`checked_duration_ms`]), so no consumer can panic converting it to a `Duration`.
fn checked_timing_ms(op: &str, name: &str, ms: Option<f64>) -> ModelResult<()> {
    match ms {
        Some(v) if checked_duration_ms(v).is_none() => Err(ModelError::Backend(format!(
            "adapter {op}: malformed {name} timing {v}"
        ))),
        _ => Ok(()),
    }
}

fn frame_err(op: &str, e: FrameError) -> ModelError {
    ModelError::Backend(format!("adapter {op}: bad response: {e}"))
}

/// Converts one scored head, requiring exactly `n` finite scores indexed `0..n` in order.
fn checked_head(
    op: &str,
    name: &str,
    items: Vec<ScoreItem>,
    n: usize,
) -> ModelResult<Vec<CandidateScore>> {
    if items.len() != n || items.iter().enumerate().any(|(i, s)| s.index != i) {
        return Err(ModelError::Backend(format!(
            "adapter {op}: malformed {name} scores ({} for {n} candidates)",
            items.len()
        )));
    }
    let out: Vec<CandidateScore> = items
        .into_iter()
        .map(|s| CandidateScore {
            index: s.index,
            score: s.score as f32,
            softmax_over_candidates: s.softmax_over_candidates as f32,
        })
        .collect();
    if out
        .iter()
        .any(|s| !s.score.is_finite() || !s.softmax_over_candidates.is_finite())
    {
        return Err(ModelError::Backend(format!(
            "adapter {op}: non-finite {name} scores"
        )));
    }
    Ok(out)
}

/// Component score lists must each name every candidate once, in order, with finite values
/// (or null where the component did not score the candidate).
fn checked_components(
    op: &str,
    components: Option<BTreeMap<String, Vec<Option<f64>>>>,
    n: usize,
) -> ModelResult<Option<BTreeMap<String, Vec<Option<f32>>>>> {
    let Some(components) = components else {
        return Ok(None);
    };
    let mut out = BTreeMap::new();
    for (name, values) in components {
        if values.len() != n {
            return Err(ModelError::Backend(format!(
                "adapter {op}: component {name} has {} scores for {n} candidates",
                values.len()
            )));
        }
        if values.iter().flatten().any(|v| !v.is_finite()) {
            return Err(ModelError::Backend(format!(
                "adapter {op}: non-finite component {name} scores"
            )));
        }
        out.insert(
            name,
            values.into_iter().map(|v| v.map(|v| v as f32)).collect(),
        );
    }
    Ok(Some(out))
}

/// A scoring response must come from the revisions this client was set up with; a
/// projection or comm policy swapped on the adapter after connect is an error. Only the
/// deterministic-test rule stand-ins may omit them.
fn check_revisions(op: &str, info: &BackendInfo, got: Option<&Revisions>) -> ModelResult<()> {
    match got {
        Some(r) if *r == info.revisions => Ok(()),
        Some(r) => Err(ModelError::Backend(format!(
            "adapter {op}: scored with revisions {r:?}, but this runtime was set up with {:?} \
             (was a projection or communication policy reloaded?)",
            info.revisions
        ))),
        None if info.kind == BackendKind::DeterministicTest => Ok(()),
        None => Err(ModelError::Backend(format!(
            "adapter {op}: response carries no revisions"
        ))),
    }
}

fn label_kind(label: &str) -> ModelResult<BackendKind> {
    match label {
        "reference" => Ok(BackendKind::Reference),
        "hybrid" => Ok(BackendKind::Hybrid),
        "deterministic-test" => Ok(BackendKind::DeterministicTest),
        other => Err(ModelError::Backend(format!(
            "adapter reported unknown backend label {other:?}"
        ))),
    }
}

/// No identity field may silently disappear when the Python adapter changes its info
/// schema. Null optional features are valid; present but unidentifiable features are not.
fn validate_info_identity(i: &InfoResult) -> ModelResult<()> {
    let invalid = |field| ModelError::Backend(format!("adapter info: malformed {field} identity"));
    if i.adapter_version.is_empty()
        || i.adapter_source_sha256.len() != 64
        || !i
            .adapter_source_sha256
            .bytes()
            .all(|b| b.is_ascii_hexdigit())
        || i.score_kind.is_empty()
        || i.limits.max_question_bytes == 0
        || i.limits.max_generate_tokens == 0
        || !i.memory.revision.as_object().is_some_and(|v| !v.is_empty())
        || (i.reference.available && !i.reference.revision.as_ref().is_some_and(Value::is_object))
        || i.reference.scale.is_some_and(|s| !s.is_finite())
        || (i.hybrid.loaded
            && i.hybrid
                .projection_revision
                .as_deref()
                .is_none_or(str::is_empty))
        || i.hybrid
            .comm
            .as_ref()
            .is_some_and(|c| c.loaded && c.revision.as_deref().is_none_or(str::is_empty))
    {
        return Err(invalid("model"));
    }
    // The comm heads' thresholds drive runtime decisions: NaN / inf would silently disable
    // or always trigger them.
    if i.hybrid.comm.as_ref().is_some_and(|c| {
        [c.hedge_margin, c.payload_threshold]
            .iter()
            .flatten()
            .any(|v| !v.is_finite())
    }) {
        return Err(invalid("comm"));
    }
    // state_dims are untrusted wire metadata: their byte size must fit in u64.
    if let Err(e) = checked_state_bytes(&i.memory.state_dims) {
        return Err(ModelError::Backend(format!("adapter info: {e}")));
    }
    if !i.bundle.is_null()
        && (!i.bundle.is_object()
            || !i.bundle["components"].is_array()
            || i.bundle["format"].as_str().is_none_or(str::is_empty))
    {
        return Err(invalid("bundle"));
    }
    if !i.liveness.is_null()
        && (i.liveness["sha256"]
            .as_str()
            .is_none_or(|v| v.len() != 64 || !v.bytes().all(|b| b.is_ascii_hexdigit()))
            || !i.liveness["margin"]
                .as_f64()
                .is_some_and(|x| x.is_finite() && x > 0.0))
    {
        return Err(invalid("liveness"));
    }
    if !i.djev.is_null()
        && (i.djev["revision"]["model_id"]
            .as_str()
            .is_none_or(str::is_empty)
            || !i.djev["revision"].is_object()
            || [
                "checkpoint_sha256",
                "commit",
                "canvas_template",
                "question_template",
            ]
            .iter()
            .any(|field| i.djev["revision"].get(field).is_none())
            || !i.djev["timeout_s"]
                .as_f64()
                .is_some_and(|x| x.is_finite() && x > 0.0)
            || !(i.djev["samples"] == "auto" || i.djev["samples"].as_u64().is_some_and(|n| n > 0))
            || i.djev["seed"].as_i64().is_none()
            || !i.djev["max_options"].as_u64().is_some_and(|n| n > 0)
            || i.djev.get("canvas").is_none()
            || !(i.djev["canvas"].is_null() || i.djev["canvas"].as_u64().is_some_and(|n| n > 0)))
    {
        return Err(invalid("djev"));
    }
    let fusion_applied = i.bundle["components"].as_array().is_some_and(|parts| {
        parts
            .iter()
            .any(|part| part["kind"] == "fusion" && part["applied"] == true)
    });
    // The legacy field carries either a full HF commit pin or a content SHA-256.
    // Neither is a mutable branch/name; mounted model bytes need their own deployment witness.
    if fusion_applied
        && i.djev["revision"]["checkpoint_sha256"]
            .as_str()
            .is_none_or(|v| {
                !matches!(v.len(), 40 | 64) || !v.bytes().all(|b| b.is_ascii_hexdigit())
            })
    {
        return Err(invalid("applied djev checkpoint"));
    }
    Ok(())
}

#[cfg(test)]
mod provenance_tests {
    use super::*;

    fn base() -> Value {
        let revisions = json!({
            "model": "test/memory", "tokenizer": "test/tokens",
            "encoder": "", "head": "", "projection": null
        });
        json!({
            "protocol_version": PROTOCOL_VERSION,
            "adapter_version": "test",
            "adapter_source_sha256": "a".repeat(64),
            "memory": {
                "kind": "deterministic-test", "revision": {"model_id": "test"},
                "state_dims": [2]
            },
            "reference": {"available": false},
            "hybrid": {
                "loaded": false, "label": "deterministic-test",
                "projection_revision": null, "training": null,
                "comm": {"loaded": false}, "untrained_kinds": []
            },
            "bundle": null,
            "liveness": null,
            "djev": null,
            "score_kind": "candidate_relative_softmax",
            "read_summary_tokens": 0,
            "keep_packet_memory": false,
            "runtime_revisions": {
                "reference": &revisions, "hybrid": &revisions
            },
            "limits": {
                "max_event_bytes": 1, "max_packet_bytes": 1,
                "max_candidates": 1, "max_ingest_events": 1,
                "max_question_bytes": 1, "max_generate_tokens": 1
            },
            "action_embedding_dim": null
        })
    }

    fn info() -> InfoResult {
        serde_json::from_value(base()).unwrap()
    }

    #[test]
    fn absent_djev_is_valid_but_present_score_modifiers_must_be_identifiable() {
        let mut i = info();
        validate_info_identity(&i).unwrap();
        i.djev = json!({
            "revision": {
                "model_id": "dgemma", "checkpoint_sha256": "b".repeat(64),
                "commit": "rev", "canvas_template": "canvas/v1",
                "question_template": "choice/v1"
            },
            "timeout_s": 10.0, "samples": 3, "seed": 19, "max_options": 4,
            "canvas": 256, "url": "http://localhost:54321"
        });
        validate_info_identity(&i).unwrap();
        i.djev.as_object_mut().unwrap().remove("samples");
        assert!(matches!(
            validate_info_identity(&i),
            Err(ModelError::Backend(reason)) if reason.contains("djev identity")
        ));

        i = info();
        i.liveness = json!({"margin": 0.1, "sha256": "c".repeat(64)});
        validate_info_identity(&i).unwrap();
        i.liveness["margin"] = json!(-0.1);
        assert!(matches!(
            validate_info_identity(&i),
            Err(ModelError::Backend(reason)) if reason.contains("liveness identity")
        ));
    }

    /// Every optional identity present and valid: reference and hybrid with a comm policy, a bundle
    /// whose fusion is applied, a liveness calibration and a djev endpoint.
    fn full() -> Value {
        let mut v = base();
        v["reference"] =
            json!({"available": true, "label": "reference", "revision": {"encoder": "e"}});
        v["hybrid"]["loaded"] = json!(true);
        v["hybrid"]["projection_revision"] = json!("p".repeat(64));
        v["hybrid"]["comm"] = json!({"loaded": true, "revision": "c".repeat(64)});
        v["bundle"] = json!({"format": "rwkv-clm-joint-bundle/2",
                             "components": [{"kind": "fusion", "applied": true}]});
        v["liveness"] = json!({"margin": 0.1, "sha256": "d".repeat(64)});
        v["djev"] = json!({
            "revision": {
                "model_id": "dgemma", "checkpoint_sha256": "b".repeat(64),
                "commit": "rev", "canvas_template": "canvas/v1", "question_template": "choice/v1"
            },
            "timeout_s": 10.0, "samples": "auto", "seed": 19, "max_options": 4, "canvas": null
        });
        v
    }

    #[test]
    fn applied_djev_accepts_immutable_hf_revision_or_sha256_not_mutable_names() {
        let mut value = full();
        for checkpoint in [
            "ec4ff3df205028f4e81c954c2227f9312b3ec2ea".to_owned(),
            "b".repeat(64),
        ] {
            value["djev"]["revision"]["checkpoint_sha256"] = json!(checkpoint);
            let info: InfoResult = serde_json::from_value(value.clone()).unwrap();
            validate_info_identity(&info).unwrap();
        }
        for checkpoint in [
            "main".to_owned(),
            "ec4ff3d".to_owned(),
            "a".repeat(39),
            "a".repeat(41),
            "a".repeat(63),
            "a".repeat(65),
            "z".repeat(40),
            "z".repeat(64),
        ] {
            value["djev"]["revision"]["checkpoint_sha256"] = json!(checkpoint);
            let info: InfoResult = serde_json::from_value(value.clone()).unwrap();
            assert!(matches!(
                validate_info_identity(&info),
                Err(ModelError::Backend(reason)) if reason.contains("applied djev checkpoint")
            ));
        }
    }

    /// Wire floats and shapes that could panic or overflow downstream are refused at connect.
    #[test]
    fn comm_thresholds_must_be_finite_and_state_dims_must_fit() {
        let parsed = || -> InfoResult { serde_json::from_value(full()).unwrap() };
        let mut i = parsed();
        let comm = i.hybrid.comm.as_mut().unwrap();
        comm.hedge_margin = Some(0.25);
        comm.payload_threshold = Some(0.5);
        validate_info_identity(&i).unwrap();
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for field in 0..2 {
                let mut i = parsed();
                let comm = i.hybrid.comm.as_mut().unwrap();
                *(if field == 0 {
                    &mut comm.hedge_margin
                } else {
                    &mut comm.payload_threshold
                }) = Some(bad);
                assert!(
                    matches!(validate_info_identity(&i),
                        Err(ModelError::Backend(reason)) if reason.contains("comm identity")),
                    "{bad} in field {field}"
                );
            }
        }
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut i = parsed();
            i.reference.scale = Some(bad);
            assert!(matches!(
                validate_info_identity(&i),
                Err(ModelError::Backend(reason)) if reason.contains("model identity")
            ));
        }
        let mut v = full();
        v["memory"]["state_dims"] = json!([u32::MAX, u32::MAX, 2]);
        let i: InfoResult = serde_json::from_value(v).unwrap();
        assert!(matches!(
            validate_info_identity(&i),
            Err(ModelError::Backend(reason)) if reason.contains("overflow")
        ));
    }

    #[test]
    fn score_timings_must_be_finite_non_negative_and_bounded() {
        for ok in [None, Some(0.0), Some(12.5), Some(3_600_000.0)] {
            checked_timing_ms("score_hybrid", "djev_ms", ok).unwrap();
        }
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0, 1e300] {
            assert!(matches!(
                checked_timing_ms("score_hybrid", "fusion.ms", Some(bad)),
                Err(ModelError::Backend(reason)) if reason.contains("malformed fusion.ms timing")
            ));
        }
    }

    /// One edit that breaks one identity field of `full()`.
    type Edit = Box<dyn Fn(&mut Value)>;

    #[test]
    fn every_identity_field_refuses_for_its_own_section() {
        let check = |edit: &dyn Fn(&mut Value)| {
            let mut v = full();
            edit(&mut v);
            validate_info_identity(&serde_json::from_value(v).unwrap())
        };
        assert!(check(&|_| {}).is_ok());
        let cases: Vec<(&str, Edit)> = vec![
            ("model", Box::new(|v| v["adapter_version"] = json!(""))),
            (
                "model",
                Box::new(|v| v["adapter_source_sha256"] = json!("a".repeat(63))),
            ),
            (
                "model",
                Box::new(|v| v["adapter_source_sha256"] = json!("g".repeat(64))),
            ),
            ("model", Box::new(|v| v["score_kind"] = json!(""))),
            (
                "model",
                Box::new(|v| v["limits"]["max_question_bytes"] = json!(0)),
            ),
            (
                "model",
                Box::new(|v| v["limits"]["max_generate_tokens"] = json!(0)),
            ),
            ("model", Box::new(|v| v["memory"]["revision"] = json!({}))),
            (
                "model",
                Box::new(|v| v["reference"]["revision"] = json!(null)),
            ),
            (
                "model",
                Box::new(|v| v["hybrid"]["projection_revision"] = json!("")),
            ),
            (
                "model",
                Box::new(|v| v["hybrid"]["comm"]["revision"] = json!(null)),
            ),
            (
                "bundle",
                Box::new(|v| v["bundle"] = json!("rwkv-clm-joint-bundle/2")),
            ),
            (
                "bundle",
                Box::new(|v| v["bundle"]["components"] = json!({})),
            ),
            ("bundle", Box::new(|v| v["bundle"]["format"] = json!(""))),
            (
                "liveness",
                Box::new(|v| v["liveness"]["sha256"] = json!("d".repeat(63))),
            ),
            (
                "liveness",
                Box::new(|v| v["liveness"]["sha256"] = json!("z".repeat(64))),
            ),
            (
                "liveness",
                Box::new(|v| v["liveness"]["margin"] = json!(0.0)),
            ),
            (
                "liveness",
                Box::new(|v| v["liveness"]["margin"] = json!("0.1")),
            ),
            (
                "djev",
                Box::new(|v| v["djev"]["revision"]["model_id"] = json!("")),
            ),
            (
                "djev",
                Box::new(|v| {
                    v["djev"]["revision"]
                        .as_object_mut()
                        .unwrap()
                        .remove("checkpoint_sha256");
                }),
            ),
            (
                "djev",
                Box::new(|v| {
                    v["djev"]["revision"]
                        .as_object_mut()
                        .unwrap()
                        .remove("question_template");
                }),
            ),
            ("djev", Box::new(|v| v["djev"]["timeout_s"] = json!(0.0))),
            ("djev", Box::new(|v| v["djev"]["samples"] = json!(0))),
            ("djev", Box::new(|v| v["djev"]["samples"] = json!("many"))),
            ("djev", Box::new(|v| v["djev"]["seed"] = json!("19"))),
            ("djev", Box::new(|v| v["djev"]["max_options"] = json!(0))),
            (
                "djev",
                Box::new(|v| {
                    v["djev"].as_object_mut().unwrap().remove("canvas");
                }),
            ),
            ("djev", Box::new(|v| v["djev"]["canvas"] = json!(0))),
            (
                "applied djev checkpoint",
                Box::new(|v| {
                    v["djev"]["revision"]["checkpoint_sha256"] = json!("b".repeat(63));
                }),
            ),
        ];
        for (section, edit) in &cases {
            match check(edit.as_ref()) {
                Err(ModelError::Backend(reason)) => assert!(
                    reason == format!("adapter info: malformed {section} identity"),
                    "expected the {section} section, got {reason:?}"
                ),
                other => panic!("expected the {section} section to refuse, got {other:?}"),
            }
        }
        // An unresolved checkpoint pin may be recorded while no fusion is applied.
        assert!(
            check(&|v| {
                v["djev"]["revision"]["checkpoint_sha256"] = json!("b".repeat(63));
                v["bundle"]["components"][0]["applied"] = json!(false);
            })
            .is_ok()
        );
    }

    #[test]
    fn only_the_three_backend_labels_are_known() {
        for (label, kind) in [
            ("reference", BackendKind::Reference),
            ("hybrid", BackendKind::Hybrid),
            ("deterministic-test", BackendKind::DeterministicTest),
        ] {
            assert_eq!(label_kind(label).unwrap(), kind);
        }
        assert!(matches!(
            label_kind("hybrid+facts"),
            Err(ModelError::Backend(reason)) if reason.contains("unknown backend label")
        ));
    }
}

// ------------------------------------------------------------------ backend
/// Tracks stateful RPCs that timed out before their server outcome was observed, so a retry
/// after reconnecting can reconcile an already-applied `ingest` (`OffsetGap`) or `drop_state`
/// (`UnknownAgent`) without masking genuine desynchronization.
#[derive(Default)]
struct TimeoutLedger {
    /// Exclusive end offset (`last_event.offset + 1`) of a timed-out `ingest` per agent.
    ingests: BTreeMap<AgentId, u64>,
    /// Agents whose `drop_state` timed out.
    drops: std::collections::BTreeSet<AgentId>,
}

pub struct AdapterBackend {
    opts: AdapterOptions,
    conn: tokio::sync::Mutex<Arc<Connection>>,
    reconnected: std::sync::atomic::AtomicU64,
    timed_out: parking_lot::Mutex<TimeoutLedger>,
    expected_source_sha256: String,
    info: BackendInfo,
    model_provenance: Value,
    path: AdapterPath,
    adapter_version: String,
    memory_kind: String,
    comm_params: Option<CommHeadParams>,
}

/// Alias for [`AdapterBackend`].
pub type AdapterClient = AdapterBackend;

async fn request_on<A: Serialize, R: for<'de> Deserialize<'de>>(
    conn: &Connection,
    op: &str,
    args: &A,
    tensors: &[OutTensor<'_>],
) -> ModelResult<R> {
    let frame = conn.call(op, args, tensors).await.map_err(conn_err)?;
    if frame.header.kind == KIND_ERROR {
        let e: ErrFrame = frame.meta_as().map_err(|e| frame_err(op, e))?;
        return Err(map_error(op, e.error));
    }
    let r: Response<R> = frame.meta_as().map_err(|e| frame_err(op, e))?;
    Ok(r.result)
}

impl AdapterBackend {
    /// Connects, fetches `info`, and refuses a hybrid backend when the adapter has no
    /// trained projection loaded (an untrained projection is never used for inference).
    pub async fn connect(opts: &AdapterOptions) -> ModelResult<Self> {
        let conn = Connection::connect(&opts.socket, opts.limits, opts.call_timeout)
            .await
            .map_err(|e| ModelError::Backend(format!("connect {}: {e}", opts.socket.display())))?;
        let i: InfoResult = request_on(&conn, "info", &NoArgs {}, &[]).await?;
        let mut me = Self {
            opts: opts.clone(),
            conn: tokio::sync::Mutex::new(Arc::new(conn)),
            reconnected: std::sync::atomic::AtomicU64::new(0),
            timed_out: parking_lot::Mutex::new(TimeoutLedger::default()),
            expected_source_sha256: String::new(),
            info: BackendInfo {
                kind: BackendKind::DeterministicTest,
                revisions: Revisions::default(),
                state_dims: vec![],
                action_embedding_dim: None,
                limits: ContextLimits {
                    max_event_bytes: 0,
                    max_packet_bytes: 0,
                    max_candidates: 0,
                    max_ingest_events: 0,
                    max_ingest_text_bytes: None,
                },
                read_summary_tokens: 0,
                latent: None,
                scoring_note: String::new(),
            },
            model_provenance: Value::Null,
            path: opts.path,
            adapter_version: String::new(),
            memory_kind: String::new(),
            comm_params: None,
        };
        if i.protocol_version != PROTOCOL_VERSION {
            return Err(ModelError::Backend(format!(
                "adapter protocol {} != client protocol {PROTOCOL_VERSION}",
                i.protocol_version
            )));
        }
        // The adapter's `info` also includes live agent counts, cache counters, GPU
        // availability, load times and its socket URL. None identify the scorer. Select
        // the stable scoring fields explicitly; fail closed if optional score modifiers
        // are present but cannot be identified.
        validate_info_identity(&i)?;
        me.expected_source_sha256 = i.adapter_source_sha256.clone();
        // Capture every reported score-time modifier, including sampling parameters.
        // Only the endpoint URL is deployment plumbing, not a model revision.
        let mut djev = i.djev;
        if let Some(fields) = djev.as_object_mut() {
            fields.remove("url");
        }
        let memory = json!({"kind": &i.memory.kind, "revision": &i.memory.revision});
        let extra_limits = json!({
            "max_question_bytes": i.limits.max_question_bytes,
            "max_generate_tokens": i.limits.max_generate_tokens,
        });
        let (kind, revisions, note) = match opts.path {
            AdapterPath::Reference => {
                if !i.reference.available {
                    return Err(ModelError::Unsupported(
                        "reference: adapter has no CLM action space loaded",
                    ));
                }
                let kind = label_kind(i.reference.label.as_deref().unwrap_or_default())?;
                (
                    kind,
                    i.runtime_revisions.reference,
                    format!(
                        "{kind}: released CLM-v0.1-8B heads on Qwen3-8B last-token embeddings of the explicit \
                     decision packet (RWKV `memory` fact dropped unless the adapter keeps it); scores are a \
                     softmax over the supplied candidates, not calibrated success probabilities"
                    ),
                )
            }
            AdapterPath::Hybrid => {
                if !i.hybrid.loaded {
                    return Err(ModelError::Unsupported(
                        "hybrid: adapter has no trained projection loaded",
                    ));
                }
                let kind = label_kind(&i.hybrid.label)?;
                (
                    kind,
                    i.runtime_revisions.hybrid,
                    format!(
                        "{kind}: RWKV-7 snapshot + packet read suffix -> trained projection {} -> CLM-v0.1-8B \
                     action space; scores are a softmax over the supplied candidates, not calibrated \
                     success probabilities",
                        i.hybrid.projection_revision.as_deref().unwrap_or("?")
                    ),
                )
            }
        };
        me.info = BackendInfo {
            kind,
            revisions,
            state_dims: i.memory.state_dims,
            action_embedding_dim: i.action_embedding_dim,
            limits: i.limits.runtime,
            read_summary_tokens: u32::try_from(i.read_summary_tokens).unwrap_or(u32::MAX),
            latent: i.memory.latent,
            scoring_note: note,
        };
        me.model_provenance = json!({
            "backend_info": &me.info,
            "adapter_path": match opts.path {
                AdapterPath::Reference => "reference",
                AdapterPath::Hybrid => "hybrid",
            },
            "adapter_version": &i.adapter_version,
            "adapter_source_sha256": &i.adapter_source_sha256,
            "call_timeout_ms": opts.call_timeout.as_millis(),
            "read_summary_tokens": i.read_summary_tokens,
            "keep_packet_memory": i.keep_packet_memory,
            "extra_limits": extra_limits,
            "memory": memory,
            "reference": &i.reference,
            "hybrid": &i.hybrid,
            "bundle": &i.bundle,
            "liveness": &i.liveness,
            "djev": djev,
            "score_kind": &i.score_kind,
        });
        me.adapter_version = i.adapter_version;
        me.memory_kind = i.memory.kind;
        me.comm_params = match i.hybrid.comm {
            Some(CommInfo {
                loaded: true,
                hedge_margin: Some(hedge_margin),
                payload_threshold: Some(payload_threshold),
                ..
            }) => Some(CommHeadParams {
                hedge_margin,
                payload_threshold,
            }),
            _ => None,
        };
        Ok(me)
    }

    pub fn adapter_version(&self) -> &str {
        &self.adapter_version
    }

    /// Memory implementation behind the adapter (`fla`, `rwkv-pip`, `deterministic-test`).
    pub fn memory_kind(&self) -> &str {
        &self.memory_kind
    }

    /// Number of times this client reconnected after a poisoned timeout.
    pub fn reconnections(&self) -> u64 {
        self.reconnected.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Returns the live multiplexed connection, replacing it (and re-verifying adapter
    /// identity) if a timed-out state-mutating call poisoned the previous one.
    async fn active_conn(&self) -> ModelResult<Arc<Connection>> {
        let mut guard = self.conn.lock().await;
        if !guard.is_poisoned() {
            return Ok(guard.clone());
        }
        let conn = Connection::connect(&self.opts.socket, self.opts.limits, self.opts.call_timeout)
            .await
            .map_err(|e| {
                ModelError::ConnectionLost(format!(
                    "adapter reconnect {}: {e}",
                    self.opts.socket.display()
                ))
            })?;
        let i: InfoResult = request_on(&conn, "info", &NoArgs {}, &[]).await?;
        if i.protocol_version != PROTOCOL_VERSION {
            return Err(ModelError::Attestation(format!(
                "adapter protocol changed across reconnect ({} != {PROTOCOL_VERSION})",
                i.protocol_version
            )));
        }
        validate_info_identity(&i)?;
        let revisions = match self.path {
            AdapterPath::Reference => &i.runtime_revisions.reference,
            AdapterPath::Hybrid => &i.runtime_revisions.hybrid,
        };
        if i.adapter_source_sha256 != self.expected_source_sha256
            || *revisions != self.info.revisions
            || i.memory.state_dims != self.info.state_dims
        {
            return Err(ModelError::Attestation(
                "adapter source or revisions changed across reconnect".into(),
            ));
        }
        let fresh = Arc::new(conn);
        *guard = fresh.clone();
        self.reconnected
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(fresh)
    }

    /// Executes one RPC, returning `(ModelError, true)` when the call failed due to a
    /// poisoned timeout (the server may still apply the request before seeing EOF).
    async fn call_detailed<A: Serialize>(
        &self,
        op: &str,
        args: &A,
        tensors: &[OutTensor<'_>],
    ) -> Result<InFrame, (ModelError, bool)> {
        let mut agent_exists_retries = 0u32;
        loop {
            let conn = self.active_conn().await.map_err(|e| (e, false))?;
            let frame = match conn.call(op, args, tensors).await {
                Ok(f) => f,
                Err(e) => {
                    let poisoned = matches!(e, ConnError::Poisoned(_));
                    return Err((conn_err(e), poisoned));
                }
            };
            if frame.header.kind == KIND_ERROR {
                let e: ErrFrame = frame.meta_as().map_err(|e| (frame_err(op, e), false))?;
                // Right after reconnecting from a poisoned socket, the server's close task for
                // the old socket may still be disowning agents on the event loop; wait briefly.
                if e.error.code == "AGENT_EXISTS"
                    && self.reconnections() > 0
                    && agent_exists_retries < 20
                {
                    agent_exists_retries += 1;
                    tokio::time::sleep(Duration::from_millis(10)).await;
                    continue;
                }
                return Err((map_error(op, e.error), false));
            }
            return Ok(frame);
        }
    }

    async fn call<A: Serialize>(
        &self,
        op: &str,
        args: &A,
        tensors: &[OutTensor<'_>],
    ) -> ModelResult<InFrame> {
        self.call_detailed(op, args, tensors)
            .await
            .map_err(|(e, _)| e)
    }

    async fn request<A: Serialize, R: for<'de> Deserialize<'de>>(
        &self,
        op: &str,
        args: &A,
        tensors: &[OutTensor<'_>],
    ) -> ModelResult<R> {
        let frame = self.call(op, args, tensors).await?;
        let r: Response<R> = frame.meta_as().map_err(|e| frame_err(op, e))?;
        Ok(r.result)
    }

    async fn agent_version(&self, agent: &AgentId) -> ModelResult<StateVersion> {
        let r: VersionResult = self
            .request(
                "state_digest",
                &AgentArg {
                    agent: agent.as_str(),
                },
                &[],
            )
            .await?;
        Ok(r.version)
    }

    async fn send_ingest_batches(
        &self,
        batches: &[IngestBatch],
    ) -> Result<Vec<ModelResult<StateVersion>>, (ModelError, bool)> {
        let mut data = Vec::new();
        let mut total_rows = 0u32;
        let mut args = Vec::with_capacity(batches.len());
        for batch in batches {
            let mut events = Vec::with_capacity(batch.events.len());
            for event in &batch.events {
                let latent = if let Some(latent) = &event.latent {
                    let Some(support) = &self.info.latent else {
                        return Err((ModelError::Unsupported("ingest latent"), false));
                    };
                    if latent.rows == 0 || latent.rows > support.max_k {
                        return Err((
                            ModelError::InvalidRequest(format!(
                                "latent rows must be in 1..={}, got {}",
                                support.max_k, latent.rows
                            )),
                            false,
                        ));
                    }
                    if latent.dim != support.dim || latent.dtype != support.dtype {
                        return Err((
                            ModelError::InvalidRequest(
                                "latent shape or dtype does not match backend support".into(),
                            ),
                            false,
                        ));
                    }
                    let expected = (latent.rows as usize)
                        .checked_mul(latent.dim as usize)
                        .and_then(|n| n.checked_mul(latent.dtype.size()))
                        .ok_or_else(|| {
                            (
                                ModelError::InvalidRequest("latent dimensions overflow".into()),
                                false,
                            )
                        })?;
                    if latent.data.len() != expected {
                        return Err((
                            ModelError::InvalidRequest(
                                "latent data length does not match dimensions".into(),
                            ),
                            false,
                        ));
                    }
                    let start = total_rows;
                    total_rows = total_rows.checked_add(latent.rows).ok_or_else(|| {
                        (
                            ModelError::InvalidRequest("latent row count overflow".into()),
                            false,
                        )
                    })?;
                    data.extend_from_slice(latent.data.as_ref());
                    Some(LatentRowsArg {
                        revision: &latent.revision,
                        rows: [start, latent.rows],
                    })
                } else {
                    None
                };
                events.push(IngestEventArg {
                    offset: event.offset,
                    kind: &event.kind,
                    text: &event.text,
                    latent,
                });
            }
            args.push(IngestBatchArg {
                agent: &batch.agent,
                events,
            });
        }
        let ingest_args = IngestArgs { batches: args };
        let support = self.info.latent.as_ref();
        let tensors = if total_rows == 0 {
            Vec::new()
        } else {
            let support = support.expect("latent support checked above");
            vec![OutTensor {
                name: "latents",
                dtype: "bf16",
                shape: vec![u64::from(total_rows), u64::from(support.dim)],
                data: &data,
            }]
        };
        let frame = self.call_detailed("ingest", &ingest_args, &tensors).await?;
        let resp: Response<IngestResult> = frame
            .meta_as()
            .map_err(|e| (frame_err("ingest", e), false))?;
        let r = resp.result;
        if r.results.len() != batches.len() {
            return Err((
                ModelError::Backend(format!(
                    "adapter ingest returned {} results for {} batches",
                    r.results.len(),
                    batches.len()
                )),
                false,
            ));
        }
        Ok(r.results
            .into_iter()
            .map(|it| match (it.ok, it.error) {
                (Some(v), _) => Ok(v),
                (None, Some(e)) => Err(map_error("ingest", e)),
                (None, None) => Err(ModelError::Backend("adapter ingest: empty result".into())),
            })
            .collect())
    }

    fn note_timed_out_ingest(&self, batches: &[IngestBatch]) {
        let mut ledger = self.timed_out.lock();
        for batch in batches {
            if let Some(last) = batch.events.last() {
                let end = last.offset.saturating_add(1);
                let entry = ledger.ingests.entry(batch.agent.clone()).or_insert(0);
                *entry = (*entry).max(end);
            }
        }
    }
}

/// Empty msgpack map for ops without arguments.
#[derive(Serialize)]
struct NoArgs {}

#[async_trait]
impl InferenceBackend for AdapterBackend {
    fn info(&self) -> &BackendInfo {
        &self.info
    }

    fn model_provenance(&self) -> Value {
        self.model_provenance.clone()
    }

    fn comm_head_params(&self) -> Option<CommHeadParams> {
        self.comm_params
    }

    async fn init_state(&self, agent: &AgentId, epoch: u64) -> ModelResult<StateVersion> {
        self.init_state_with_role(agent, epoch, None).await
    }

    async fn init_state_with_role(
        &self,
        agent: &AgentId,
        epoch: u64,
        role: Option<&str>,
    ) -> ModelResult<StateVersion> {
        let role_opt = role.filter(|r| !r.is_empty());
        let r: VersionResult = self
            .request(
                "init_state",
                &InitArgs {
                    agent: agent.as_str(),
                    epoch,
                    role: role_opt,
                },
                &[],
            )
            .await?;
        let mut ledger = self.timed_out.lock();
        ledger.ingests.remove(agent);
        ledger.drops.remove(agent);
        Ok(r.version)
    }

    async fn ingest(&self, batches: &[IngestBatch]) -> ModelResult<Vec<ModelResult<StateVersion>>> {
        let mut results = match self.send_ingest_batches(batches).await {
            Ok(r) => r,
            Err((e, poisoned)) => {
                if poisoned {
                    self.note_timed_out_ingest(batches);
                }
                return Err(e);
            }
        };
        for (i, batch) in batches.iter().enumerate() {
            match &results[i] {
                Ok(_) => {
                    self.timed_out.lock().ingests.remove(&batch.agent);
                }
                Err(ModelError::OffsetGap { expected, got, .. }) => {
                    let (expected, got) = (*expected, *got);
                    let uncertain_end = self.timed_out.lock().ingests.get(&batch.agent).copied();
                    let contiguous = !batch.events.is_empty()
                        && batch.events[0].offset == got
                        && batch
                            .events
                            .iter()
                            .enumerate()
                            .all(|(k, ev)| ev.offset == got.saturating_add(k as u64));
                    if let Some(end) = uncertain_end
                        && contiguous
                        && got < expected
                        && expected <= end
                    {
                        let already = (expected - got) as usize;
                        self.timed_out.lock().ingests.remove(&batch.agent);
                        if already == batch.events.len() {
                            results[i] = self.agent_version(&batch.agent).await;
                        } else if already < batch.events.len() {
                            let suffix = IngestBatch {
                                agent: batch.agent.clone(),
                                events: batch.events[already..].to_vec(),
                            };
                            match self
                                .send_ingest_batches(std::slice::from_ref(&suffix))
                                .await
                            {
                                Ok(mut sub) => {
                                    results[i] = sub.pop().unwrap_or_else(|| {
                                        Err(ModelError::Backend(
                                            "adapter ingest: empty suffix result".into(),
                                        ))
                                    });
                                }
                                Err((e, poisoned)) => {
                                    if poisoned {
                                        self.note_timed_out_ingest(std::slice::from_ref(&suffix));
                                    }
                                    return Err(e);
                                }
                            }
                        }
                    }
                }
                Err(_) => {}
            }
        }
        Ok(results)
    }

    async fn compose_latent(
        &self,
        snapshot: &Snapshot,
        packet: &DecisionPacket,
        k: u32,
    ) -> ModelResult<LatentVectors> {
        let Some(support) = &self.info.latent else {
            return Err(ModelError::Unsupported("compose_latent"));
        };
        if k == 0 || k > support.max_k {
            return Err(ModelError::InvalidRequest(format!(
                "latent k must be in 1..={}, got {k}",
                support.max_k
            )));
        }
        let frame = self
            .call(
                "compose_latent",
                &ComposeLatentArgs {
                    snapshot: snapshot.id.0,
                    packet,
                    k,
                },
                &[],
            )
            .await?;
        let response: Response<ComposeLatentResult> = frame
            .meta_as()
            .map_err(|e| frame_err("compose_latent", e))?;
        let result = response.result;
        if result.revision != support.revision
            || result.dims != [k, support.dim]
            || result.dtype != "bf16"
        {
            return Err(ModelError::Backend(
                "adapter compose_latent returned incompatible revision, shape or dtype".into(),
            ));
        }
        let (tensor, data) = frame.tensor("latent").ok_or_else(|| {
            ModelError::Backend("adapter compose_latent: missing latent tensor".into())
        })?;
        let expected = (k as usize)
            .checked_mul(support.dim as usize)
            .and_then(|n| n.checked_mul(support.dtype.size()))
            .ok_or_else(|| ModelError::Backend("adapter latent dimensions overflow".into()))?;
        if tensor.dtype != "bf16"
            || tensor.shape != [u64::from(k), u64::from(support.dim)]
            || data.len() != expected
        {
            return Err(ModelError::Backend(
                "adapter compose_latent returned malformed latent tensor".into(),
            ));
        }
        Ok(LatentVectors {
            revision: result.revision,
            rows: k,
            dim: support.dim,
            dtype: support.dtype,
            data: Arc::from(data),
        })
    }

    async fn snapshot(&self, agent: &AgentId) -> ModelResult<Snapshot> {
        let r: SnapshotResult = self
            .request(
                "snapshot",
                &AgentArg {
                    agent: agent.as_str(),
                },
                &[],
            )
            .await?;
        Ok(Snapshot {
            id: SnapshotId(r.id),
            agent: agent.clone(),
            version: r.version,
        })
    }

    async fn release(&self, snapshot: SnapshotId) -> ModelResult<()> {
        self.call(
            "release_snapshot",
            &SnapshotArg {
                snapshot: snapshot.0,
            },
            &[],
        )
        .await
        .map(|_| ())
    }

    async fn read(&self, snapshot: &Snapshot, question: &Question) -> ModelResult<StateRead> {
        let args = ReadArgs {
            snapshot: snapshot.id.0,
            question: &question.text,
            // hybrid: the projected read (CLM action space); reference: raw RWKV read features
            project: self.path == AdapterPath::Hybrid,
        };
        let frame = self.call("read", &args, &[]).await?;
        let r: Response<ReadResult> = frame.meta_as().map_err(|e| frame_err("read", e))?;
        Ok(StateRead {
            version: r.result.version,
            summary: r.result.summary,
            features: frame
                .tensor_f32("features")
                .map_err(|e| frame_err("read", e))?,
        })
    }

    async fn score(
        &self,
        snapshot: &Snapshot,
        request: &ScoreRequest,
    ) -> ModelResult<CandidateScores> {
        let op = match self.path {
            AdapterPath::Reference => "score_reference",
            AdapterPath::Hybrid => "score_hybrid",
        };
        let args = ScoreArgs {
            snapshot: snapshot.id.0,
            packet: &request.packet,
            candidates: &request.candidates,
            view: request.view.as_ref(),
        };
        let r: ScoreResult = self.request(op, &args, &[]).await?;
        if r.backend != self.info.kind.label() {
            return Err(ModelError::Backend(format!(
                "adapter scored with {:?}, expected {}",
                r.backend, self.info.kind
            )));
        }
        check_revisions(op, &self.info, r.revisions.as_ref())?;
        let scores = checked_head(op, "candidate", r.scores, request.candidates.len())?;
        let component_scores =
            checked_components(op, r.component_scores, request.candidates.len())?;
        checked_timing_ms(op, "djev_ms", r.djev_ms)?;
        checked_timing_ms(op, "fusion.ms", r.fusion.as_ref().and_then(|f| f.ms))?;
        Ok(CandidateScores {
            kind: self.info.kind,
            version: r.version.unwrap_or(snapshot.version),
            scores,
            component_scores,
            fusion: r.fusion,
            djev_ms: r.djev_ms,
            untrained_kinds: r.untrained_kinds,
        })
    }

    async fn checkpoint(&self, agent: &AgentId) -> ModelResult<StateCheckpoint> {
        let frame = self
            .call(
                "checkpoint_state",
                &AgentArg {
                    agent: agent.as_str(),
                },
                &[],
            )
            .await?;
        let r: Response<VersionResult> = frame
            .meta_as()
            .map_err(|e| frame_err("checkpoint_state", e))?;
        let (t, bytes) = frame.tensor("state").ok_or_else(|| {
            ModelError::Backend("adapter checkpoint_state: missing state tensor".into())
        })?;
        if t.dtype != "u8" {
            return Err(ModelError::Backend(
                "adapter checkpoint_state: state tensor is not u8".into(),
            ));
        }
        Ok(StateCheckpoint {
            agent: agent.clone(),
            kind: self.info.kind,
            revisions: self.info.revisions.clone(),
            version: r.result.version,
            state: bytes.to_vec(),
        })
    }

    /// Shares `source`'s recurrent state with `child` (no copy); an adapter without the op
    /// refuses with `Unsupported`, which the runtime reads as "fall back to checkpoint+restore".
    async fn fork_state(&self, source: &AgentId, child: &AgentId) -> ModelResult<()> {
        #[derive(Serialize)]
        struct ForkArgs<'a> {
            agent: &'a str,
            source: &'a str,
        }
        self.request::<_, VersionResult>(
            "fork_state",
            &ForkArgs {
                agent: child.as_str(),
                source: source.as_str(),
            },
            &[],
        )
        .await
        .map(|_| ())
    }

    async fn restore(&self, checkpoint: &StateCheckpoint) -> ModelResult<StateVersion> {
        check_checkpoint_compat(&self.info, checkpoint)?;
        let tensor = OutTensor {
            name: "state",
            dtype: "u8",
            shape: vec![checkpoint.state.len() as u64],
            data: &checkpoint.state,
        };
        let r: VersionResult = self
            .request(
                "restore_state",
                &RestoreArgs {
                    agent: checkpoint.agent.as_str(),
                    expected_version: checkpoint.version,
                },
                &[tensor],
            )
            .await?;
        let mut ledger = self.timed_out.lock();
        ledger.ingests.remove(&checkpoint.agent);
        ledger.drops.remove(&checkpoint.agent);
        Ok(r.version)
    }

    async fn drop_state(&self, agent: &AgentId) -> ModelResult<()> {
        let had_uncertain_drop = self.timed_out.lock().drops.contains(agent);
        match self
            .call_detailed(
                "drop_state",
                &AgentArg {
                    agent: agent.as_str(),
                },
                &[],
            )
            .await
        {
            Ok(_) => {
                let mut ledger = self.timed_out.lock();
                ledger.drops.remove(agent);
                ledger.ingests.remove(agent);
                Ok(())
            }
            Err((ModelError::UnknownAgent(_), _)) if had_uncertain_drop => {
                let mut ledger = self.timed_out.lock();
                ledger.drops.remove(agent);
                ledger.ingests.remove(agent);
                Ok(())
            }
            Err((e, poisoned)) => {
                let mut ledger = self.timed_out.lock();
                if poisoned {
                    ledger.drops.insert(agent.clone());
                } else {
                    ledger.drops.remove(agent);
                }
                Err(e)
            }
        }
    }

    async fn state_digest(&self, agent: &AgentId) -> ModelResult<Option<String>> {
        #[derive(Deserialize)]
        struct DigestResult {
            digest: String,
        }
        let r: DigestResult = self
            .request(
                "state_digest",
                &AgentArg {
                    agent: agent.as_str(),
                },
                &[],
            )
            .await?;
        Ok(Some(r.digest))
    }

    async fn generate(
        &self,
        snapshot: &Snapshot,
        request: &GenerateRequest,
    ) -> ModelResult<GeneratedMessage> {
        let args = GenerateArgs {
            snapshot: snapshot.id.0,
            packet: &request.packet,
            max_bytes: request.max_bytes,
        };
        let r: GenerateResult = self.request("generate", &args, &[]).await?;
        Ok(GeneratedMessage { text: r.text })
    }

    async fn score_communication(
        &self,
        snapshot: &Snapshot,
        request: &CommRequest,
    ) -> ModelResult<CommScores> {
        let args = CommArgs {
            snapshot: snapshot.id.0,
            request,
        };
        let r: CommResult = self.request("score_communication", &args, &[]).await?;
        if r.backend != self.info.kind.label() {
            return Err(ModelError::Backend(format!(
                "adapter communication scores from {:?}, expected {}",
                r.backend, self.info.kind
            )));
        }
        check_revisions("score_communication", &self.info, r.revisions.as_ref())?;
        let head = |name: &str, items: Vec<ScoreItem>, n: usize| {
            checked_head("score_communication", name, items, n)
        };
        let gate = head("send_gate", r.send_gate, 2)?;
        Ok(CommScores {
            kind: self.info.kind,
            version: r.version,
            send_gate: [gate[0], gate[1]],
            message_types: head(
                "message_types",
                r.message_types,
                request.message_types.len(),
            )?,
            recipients: head("recipients", r.recipients, request.recipients.len())?,
            payload_items: head(
                "payload_items",
                r.payload_items,
                request.payload_items.len(),
            )?,
        })
    }
}

#[cfg(test)]
mod reconnect_tests {
    use std::sync::Mutex;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{UnixListener, UnixStream};

    use super::frame::{HEADER_LEN, Header, KIND_RESPONSE};
    use super::*;

    struct Sock(PathBuf);

    impl Drop for Sock {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn sock(name: &str) -> Sock {
        let p =
            std::env::temp_dir().join(format!("swarm-adapter-rec-{}-{name}", std::process::id()));
        let _ = std::fs::remove_file(&p);
        Sock(p)
    }

    fn info_payload(source_sha: &str) -> Value {
        let rev = json!({
            "model": "test/memory", "tokenizer": "test/tokens",
            "encoder": "", "head": "", "projection": null
        });
        json!({
            "protocol_version": PROTOCOL_VERSION,
            "adapter_version": "test",
            "adapter_source_sha256": source_sha,
            "memory": {
                "kind": "deterministic-test",
                "revision": {"model_id": "test"},
                "state_dims": [4, 8]
            },
            "reference": {
                "available": true,
                "label": "deterministic-test",
                "revision": {"encoder": "det"}
            },
            "hybrid": {
                "loaded": false,
                "label": "deterministic-test",
                "projection_revision": null,
                "training": null,
                "comm": {"loaded": false},
                "untrained_kinds": []
            },
            "bundle": null,
            "liveness": null,
            "djev": null,
            "score_kind": "candidate_relative_softmax",
            "read_summary_tokens": 0,
            "keep_packet_memory": false,
            "runtime_revisions": {"reference": &rev, "hybrid": &rev},
            "limits": {
                "max_event_bytes": 4096,
                "max_packet_bytes": 4096,
                "max_candidates": 16,
                "max_ingest_events": 64,
                "max_question_bytes": 1024,
                "max_generate_tokens": 64
            },
            "action_embedding_dim": 16
        })
    }

    async fn read_req(s: &mut UnixStream) -> Option<(u64, String, Value)> {
        let mut head = [0u8; HEADER_LEN];
        s.read_exact(&mut head).await.ok()?;
        let h = Header::decode(&head, &Limits::default()).unwrap();
        let mut meta = vec![0u8; h.meta_len as usize];
        s.read_exact(&mut meta).await.ok()?;
        let mut blob = vec![0u8; h.blob_len as usize];
        s.read_exact(&mut blob).await.ok()?;
        let v: Value = rmp_serde::from_slice(&meta).unwrap();
        let op = v["op"].as_str().unwrap().to_owned();
        Some((h.request_id, op, v["args"].clone()))
    }

    async fn write_ok<T: Serialize>(s: &mut UnixStream, request_id: u64, op: &str, result: T) {
        #[derive(Serialize)]
        struct R<'a, T> {
            op: &'a str,
            result: T,
        }
        let meta = rmp_serde::to_vec_named(&R { op, result }).unwrap();
        let h = Header {
            kind: KIND_RESPONSE,
            request_id,
            meta_len: meta.len() as u32,
            blob_len: 0,
        };
        let _ = s.write_all(&h.encode()).await;
        let _ = s.write_all(&meta).await;
    }

    async fn write_err(s: &mut UnixStream, request_id: u64, code: &str, msg: &str, details: Value) {
        let meta = rmp_serde::to_vec_named(&json!({
            "error": {"code": code, "message": msg, "details": details}
        }))
        .unwrap();
        let h = Header {
            kind: KIND_ERROR,
            request_id,
            meta_len: meta.len() as u32,
            blob_len: 0,
        };
        let _ = s.write_all(&h.encode()).await;
        let _ = s.write_all(&meta).await;
    }

    fn ev(offset: u64) -> IngestEvent {
        IngestEvent {
            offset,
            kind: "obs".into(),
            text: format!("e{offset}"),
            latent: None,
        }
    }

    /// Simulates a server that finishes applying a slow `ingest` and `drop_state` AFTER the
    /// client times out and poisons socket 1: socket 2 reconnects and retries without
    /// hitting `OffsetGap` or `UnknownAgent`, while genuine `OffsetGap` / `UnknownAgent`
    /// errors (not preceded by a timeout) are still surfaced.
    #[tokio::test]
    async fn timed_out_ingest_and_drop_reconnect_and_reconcile_without_desync() {
        let path = sock("reconcile.sock");
        let listener = UnixListener::bind(&path.0).unwrap();
        let state: Arc<Mutex<BTreeMap<String, (u64, u64)>>> = Arc::new(Mutex::new(BTreeMap::new()));
        let slow_ingest_once = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let slow_drop_once = Arc::new(std::sync::atomic::AtomicBool::new(true));

        let st_srv = state.clone();
        let slow_i = slow_ingest_once.clone();
        let slow_d = slow_drop_once.clone();
        tokio::spawn(async move {
            while let Ok((mut s, _)) = listener.accept().await {
                let st = st_srv.clone();
                let slow_i = slow_i.clone();
                let slow_d = slow_d.clone();
                tokio::spawn(async move {
                    while let Some((rid, op, args)) = read_req(&mut s).await {
                        match op.as_str() {
                            "info" => {
                                write_ok(&mut s, rid, "info", info_payload(&"a".repeat(64))).await;
                            }
                            "init_state" => {
                                let a = args["agent"].as_str().unwrap().to_owned();
                                let ep = args["epoch"].as_u64().unwrap();
                                st.lock().unwrap().insert(a, (ep, 0));
                                write_ok(
                                    &mut s,
                                    rid,
                                    "init_state",
                                    json!({"version": {"epoch": ep, "offset": 0}}),
                                )
                                .await;
                            }
                            "state_digest" => {
                                let a = args["agent"].as_str().unwrap();
                                let ver = st.lock().unwrap().get(a).copied();
                                if let Some((ep, off)) = ver {
                                    write_ok(
                                        &mut s,
                                        rid,
                                        "state_digest",
                                        json!({
                                            "agent": a,
                                            "version": {"epoch": ep, "offset": off},
                                            "digest": "0".repeat(64)
                                        }),
                                    )
                                    .await;
                                } else {
                                    write_err(
                                        &mut s,
                                        rid,
                                        "UNKNOWN_AGENT",
                                        "missing",
                                        json!({"agent": a}),
                                    )
                                    .await;
                                }
                            }
                            "ingest" => {
                                let stall = slow_i.swap(false, std::sync::atomic::Ordering::SeqCst);
                                let mut out = Vec::new();
                                for b in args["batches"].as_array().unwrap() {
                                    let a = b["agent"].as_str().unwrap().to_owned();
                                    let evs = b["events"].as_array().unwrap();
                                    let mut map = st.lock().unwrap();
                                    let Some((ep, cur)) = map.get_mut(&a) else {
                                        out.push(json!({"error": {"code": "UNKNOWN_AGENT", "message": "missing", "details": {"agent": a}}}));
                                        continue;
                                    };
                                    let first = evs[0]["offset"].as_u64().unwrap();
                                    if first != *cur {
                                        out.push(json!({"error": {
                                            "code": "OFFSET_MISMATCH",
                                            "message": "gap",
                                            "details": {"agent": a, "expected": *cur, "got": first}
                                        }}));
                                        continue;
                                    }
                                    *cur += evs.len() as u64;
                                    out.push(json!({"ok": {"epoch": *ep, "offset": *cur}}));
                                }
                                if stall {
                                    // The server already applied the mutation, then takes longer
                                    // than the client's call_timeout before replying.
                                    tokio::time::sleep(Duration::from_millis(400)).await;
                                }
                                write_ok(&mut s, rid, "ingest", json!({"results": out})).await;
                            }
                            "drop_state" => {
                                let stall = slow_d.swap(false, std::sync::atomic::Ordering::SeqCst);
                                let a = args["agent"].as_str().unwrap();
                                let existed = st.lock().unwrap().remove(a).is_some();
                                if stall {
                                    tokio::time::sleep(Duration::from_millis(400)).await;
                                }
                                if existed {
                                    write_ok(&mut s, rid, "drop_state", json!({})).await;
                                } else {
                                    write_err(
                                        &mut s,
                                        rid,
                                        "UNKNOWN_AGENT",
                                        "missing",
                                        json!({"agent": a}),
                                    )
                                    .await;
                                }
                            }
                            _ => unreachable!("unexpected op {op}"),
                        }
                    }
                });
            }
        });

        let mut opts = AdapterOptions::new(&path.0, AdapterPath::Reference);
        opts.call_timeout = Duration::from_millis(120);
        let backend = AdapterBackend::connect(&opts).await.unwrap();
        let a = AgentId::new("a0");
        assert_eq!(
            backend.init_state(&a, 3).await.unwrap(),
            StateVersion {
                epoch: 3,
                offset: 0
            }
        );

        // 1. Ingest [0, 1] times out after applying on the server -> poisons conn 1.
        let batch_0_1 = IngestBatch {
            agent: a.clone(),
            events: vec![ev(0), ev(1)],
        };
        let err = backend
            .ingest(std::slice::from_ref(&batch_0_1))
            .await
            .unwrap_err();
        assert!(
            !err.is_fatal(),
            "poisoned timeout must reconnect, not kill the node: {err}"
        );

        // 2. Retry with [0, 1, 2]: reconnects on conn 2, reconciles already-applied [0, 1],
        //    and replays only suffix [2] -> offset 3.
        let batch_0_2 = IngestBatch {
            agent: a.clone(),
            events: vec![ev(0), ev(1), ev(2)],
        };
        let res = backend
            .ingest(std::slice::from_ref(&batch_0_2))
            .await
            .unwrap();
        assert_eq!(
            res[0].as_ref().unwrap(),
            &StateVersion {
                epoch: 3,
                offset: 3
            }
        );
        assert_eq!(backend.reconnections(), 1);

        // 3. A genuine OffsetGap (no prior timeout) is NOT masked.
        let stale = IngestBatch {
            agent: a.clone(),
            events: vec![ev(0)],
        };
        let res = backend.ingest(std::slice::from_ref(&stale)).await.unwrap();
        assert!(matches!(
            res[0],
            Err(ModelError::OffsetGap {
                expected: 3,
                got: 0,
                ..
            })
        ));

        // 4. Drop times out after removing `a` on the server -> retry reconnects and succeeds.
        let err = backend.drop_state(&a).await.unwrap_err();
        assert!(!err.is_fatal());
        backend.drop_state(&a).await.unwrap();
        assert_eq!(backend.reconnections(), 2);

        // 5. Dropping an unknown agent without a prior timed-out drop still fails.
        assert!(matches!(
            backend.drop_state(&a).await,
            Err(ModelError::UnknownAgent(_))
        ));
    }

    /// Reconnecting to an adapter whose `adapter_source_sha256` changed fails closed with
    /// fatal `Attestation` instead of continuing against a different scorer.
    #[tokio::test]
    async fn reconnect_refuses_changed_adapter_identity() {
        let path = sock("attest.sock");
        let listener = UnixListener::bind(&path.0).unwrap();
        tokio::spawn(async move {
            let (mut s1, _) = listener.accept().await.unwrap();
            let (rid, _, _) = read_req(&mut s1).await.unwrap();
            write_ok(&mut s1, rid, "info", info_payload(&"a".repeat(64))).await;
            let _ = read_req(&mut s1).await; // init_state times out on s1
            let _ = read_req(&mut s1).await; // EOF as soon as client poisons s1
            drop(s1);

            let (mut s2, _) = listener.accept().await.unwrap();
            let (rid, _, _) = read_req(&mut s2).await.unwrap();
            write_ok(&mut s2, rid, "info", info_payload(&"b".repeat(64))).await;
        });

        let mut opts = AdapterOptions::new(&path.0, AdapterPath::Reference);
        opts.call_timeout = Duration::from_millis(120);
        let backend = AdapterBackend::connect(&opts).await.unwrap();
        let a = AgentId::new("a0");
        assert!(backend.init_state(&a, 0).await.is_err());
        let err = backend.init_state(&a, 0).await.unwrap_err();
        assert!(
            matches!(err, ModelError::Attestation(_)) && err.is_fatal(),
            "{err:?}"
        );
    }
}

#[cfg(test)]
mod tests;
