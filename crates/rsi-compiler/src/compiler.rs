//! Pure-Rust closed-form role-routed `ResidualHead` compiler
//! (exact port of `python/src/rwkv_clm_adapter/editgate/residual_compiler.py`).

use crate::associative::{DeltaRuleAssociativeConfig, SurpriseGatedSidecarConfig};
use crate::error::{CompilerError, Result};
use crate::linalg::{
    cholesky_factor_f64, cholesky_solve_f64, frobenius_norm_f64, matmul_a_bt_f64, matmul_at_b_f64,
    matmul_f64, svd_thin_f64, transpose_f64,
};
use crate::projection::ProjectionHead;
use crate::residual_head::{
    CONTEXT_RESIDUAL_FORMAT, DEFAULT_RANK, DEFAULT_SEED, OBS_4PHASE_ROUTES,
    RESIDUAL_COMPILER_SCHEMA, RESIDUAL_WEIGHTS_FILE, ResidualHead, ResidualRoutingMode,
    VALID_CONTEXT_ROUTES, decision_route_for_mode, residual_state_sha256, save_compiled_residual,
    sort_json_value, validate_routes_for_mode,
};
use crate::safetensors::{SafeTensorsFile, canonical_json_bytes, sha256_bytes, sha256_file};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

pub const DEFAULT_ALPHA: f64 = 1.0;
pub const DEFAULT_W_OK: f64 = 10.0;
pub const DEFAULT_W_FAIL: f64 = 1.0;
pub const DEFAULT_RIDGE_LAMBDA: f64 = 1.0;
pub const DEFAULT_REWEIGHT_PASSES: usize = 1;
pub const DEFAULT_REWEIGHT_MARGIN_FLOOR: f64 = 0.003;
pub const DEFAULT_REWEIGHT_BOOST: f64 = 10.0;
pub const DEFAULT_ORTH_DW_K: usize = 0;
pub const DEFAULT_MC_DP_THRESH: f64 = 0.25;
const CAST_NORM_SAFETY: f64 = 1.0 - 1e-6;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TargetSource {
    Counterfactual,
    RulesLegacy,
    BinaryMc,
    BinarySelfRollout,
}

impl TargetSource {
    pub fn as_str(self) -> &'static str {
        match self {
            TargetSource::Counterfactual => "counterfactual",
            TargetSource::RulesLegacy => "rules_legacy",
            TargetSource::BinaryMc => "binary_mc",
            TargetSource::BinarySelfRollout => "binary_self_rollout",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TargetType {
    VMinusZ0,
    VMinusVc,
}

impl TargetType {
    pub fn as_str(self) -> &'static str {
        match self {
            TargetType::VMinusZ0 => "v_minus_z0",
            TargetType::VMinusVc => "v_minus_vc",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnchorTarget {
    Zero,
    VChosenMinusZ0,
}

impl AnchorTarget {
    pub fn as_str(self) -> &'static str {
        match self {
            AnchorTarget::Zero => "zero",
            AnchorTarget::VChosenMinusZ0 => "v_chosen_minus_z0",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnchorScope {
    AllNonTarget,
    OkOnly,
}

impl AnchorScope {
    pub fn as_str(self) -> &'static str {
        match self {
            AnchorScope::AllNonTarget => "all_non_target",
            AnchorScope::OkOnly => "ok_only",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BinaryTargetMode {
    None,
    McRandom,
    SelfRollout,
}

impl BinaryTargetMode {
    pub fn as_str(self) -> &'static str {
        match self {
            BinaryTargetMode::None => "none",
            BinaryTargetMode::McRandom => "mc_random",
            BinaryTargetMode::SelfRollout => "self_rollout",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EpNorm {
    None,
    SqrtInv,
}

impl EpNorm {
    pub fn as_str(self) -> &'static str {
        match self {
            EpNorm::None => "none",
            EpNorm::SqrtInv => "sqrt_inv",
        }
    }
}

/// Specification for an optional verified prior multi-agent TRAIN capture.
#[derive(Debug, Clone)]
pub enum PriorMultiCaptureSpec {
    /// Capture directory on disk containing `CAPTURE_BINDING.json`, `all-decisions.json`,
    /// `input-features.safetensors`, and `parent-train.json` / `parent/projection.safetensors`.
    Directory {
        path: PathBuf,
        name: Option<String>,
        served_head_verified: Option<bool>,
        parent_projection_sha256: Option<String>,
        parent_residual_sha256: Option<Option<String>>,
        action_head_sha256: Option<String>,
        all_decisions_sha256: Option<String>,
        input_features_sha256: Option<String>,
        capture_binding_sha256: Option<String>,
        expected_multi_decisions: Option<usize>,
        expected_counterfactual_decisions: Option<usize>,
    },
    /// Pre-loaded / bundled in-memory capture with provenance metadata.
    Bundled {
        name: String,
        decisions: BTreeMap<String, serde_json::Value>,
        input_features: BTreeMap<String, Vec<f32>>,
        actor_lookup: BTreeMap<(String, String), String>,
        served_head_verified: bool,
        parent_projection_sha256: Option<String>,
        parent_residual_sha256: Option<String>,
        action_head_sha256: Option<String>,
        all_decisions_sha256: Option<String>,
        input_features_sha256: Option<String>,
        capture_binding_sha256: Option<String>,
        capture_binding: Option<serde_json::Value>,
        expected_multi_decisions: Option<usize>,
        expected_counterfactual_decisions: Option<usize>,
    },
}

/// Verified prior capture loaded by `verify_prior_multi_capture`.
#[derive(Debug, Clone)]
pub struct VerifiedPriorCapture {
    pub name: String,
    pub decisions: BTreeMap<String, serde_json::Value>,
    pub input_features: BTreeMap<String, Vec<f32>>,
    pub actor_lookup: BTreeMap<(String, String), String>,
    pub provenance: serde_json::Value,
}

/// Configuration for `compile_role_residual_head`, mirroring Python's keyword parameters.
#[derive(Debug, Clone)]
pub struct CompileConfig {
    pub routes: Vec<String>,
    pub rank: Option<usize>,
    pub additive_delta_rank: Option<usize>,
    pub alpha: f64,
    pub w_ok: f64,
    pub w_fail: f64,
    pub ridge_lambda: f64,
    pub max_frobenius_norm: Option<f64>,
    pub max_delta_frobenius_norm: Option<f64>,
    pub target_source: TargetSource,
    pub target_type: TargetType,
    pub anchor_target: AnchorTarget,
    pub anchor_scope: Option<AnchorScope>,
    pub binary_target_mode: BinaryTargetMode,
    pub mc_dp_thresh: f64,
    pub include_helper_terminal_complete: bool,
    pub regret_weighted: bool,
    pub ep_norm: EpNorm,
    pub reweight_passes: usize,
    pub reweight_margin_floor: f64,
    pub reweight_boost: f64,
    pub orth_dw_k: usize,
    pub v_defer_served: Option<Vec<f32>>,
    pub v_wait_served: Option<Vec<f32>>,
    pub seed: u64,
    pub out_dir: Option<PathBuf>,
    pub parent_projection_sha256: Option<String>,
    pub action_head_sha256: Option<String>,
    pub parent_residual_sha256: Option<String>,
    pub parent_generation: Option<usize>,
    pub data_root: Option<PathBuf>,
    /// Default-off opt-in FP32 erase-before-write delta-rule associative residual (`#163`).
    pub associative_residual: DeltaRuleAssociativeConfig,
    /// Default-off routing mode (`RoleOnly` default; `Obs4Phase` strictly default-off `#181`).
    pub routing_mode: ResidualRoutingMode,
    /// Default-off surprise/margin-gated anchored sidecar (`#181`).
    pub surprise_sidecar: SurpriseGatedSidecarConfig,
}

impl Default for CompileConfig {
    fn default() -> Self {
        Self {
            routes: vec!["multi_root".into(), "helper".into()],
            rank: None,
            additive_delta_rank: None,
            alpha: DEFAULT_ALPHA,
            w_ok: DEFAULT_W_OK,
            w_fail: DEFAULT_W_FAIL,
            ridge_lambda: DEFAULT_RIDGE_LAMBDA,
            max_frobenius_norm: None,
            max_delta_frobenius_norm: None,
            target_source: TargetSource::Counterfactual,
            target_type: TargetType::VMinusZ0,
            anchor_target: AnchorTarget::Zero,
            anchor_scope: None,
            binary_target_mode: BinaryTargetMode::None,
            mc_dp_thresh: DEFAULT_MC_DP_THRESH,
            include_helper_terminal_complete: true,
            regret_weighted: false,
            ep_norm: EpNorm::None,
            reweight_passes: DEFAULT_REWEIGHT_PASSES,
            reweight_margin_floor: DEFAULT_REWEIGHT_MARGIN_FLOOR,
            reweight_boost: DEFAULT_REWEIGHT_BOOST,
            orth_dw_k: DEFAULT_ORTH_DW_K,
            v_defer_served: None,
            v_wait_served: None,
            seed: DEFAULT_SEED,
            out_dir: None,
            parent_projection_sha256: None,
            action_head_sha256: None,
            parent_residual_sha256: None,
            parent_generation: None,
            data_root: None,
            associative_residual: DeltaRuleAssociativeConfig::default(),
            routing_mode: ResidualRoutingMode::RoleOnly,
            surprise_sidecar: SurpriseGatedSidecarConfig::default(),
        }
    }
}

/// Output of `compile_role_residual_head`.
#[derive(Debug, Clone)]
pub struct CompileOutput {
    pub head: ResidualHead,
    pub receipt: serde_json::Value,
    pub residual_sha256: String,
    pub weights_path: Option<PathBuf>,
    pub meta_path: Option<PathBuf>,
}

/// Load `(episode_uid, agent_id) -> actor` mapping from a `pool.jsonl` file.
pub fn load_actor_lookup(pool_path: &Path) -> Result<BTreeMap<(String, String), String>> {
    let path = if pool_path.is_dir() {
        pool_path.join("pool.jsonl")
    } else {
        pool_path.to_path_buf()
    };
    if !path.is_file() {
        return Ok(BTreeMap::new());
    }
    let text = fs::read_to_string(&path)?;
    let mut lookup = BTreeMap::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let row: serde_json::Value = serde_json::from_str(trimmed)?;
        let uid = row
            .get("uid")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        if let Some(agents) = row
            .get("scenario")
            .and_then(|s| s.get("agents"))
            .and_then(|a| a.as_array())
        {
            for ag in agents {
                if let Some(id) = ag.get("id").and_then(|v| v.as_str())
                    && !id.is_empty()
                {
                    let actor = ag
                        .get("actor")
                        .and_then(|v| v.as_str())
                        .filter(|s| !s.is_empty())
                        .unwrap_or("worker");
                    lookup.insert((uid.clone(), id.to_string()), actor.to_string());
                }
            }
        }
    }
    Ok(lookup)
}

fn check_train_split(rec: &serde_json::Value, key: &str, label: &str) -> Result<()> {
    if let Some(split_val) = rec.get("split")
        && !split_val.is_null()
    {
        let split_str = split_val.as_str().unwrap_or("");
        if split_str != "train" {
            return Err(CompilerError::refused(format!(
                "residual_compiler: refusing non-TRAIN decision {key:?} (split={split_val}) in {label}"
            )));
        }
    }
    Ok(())
}

fn episode_key(src_label: &str, raw_key: &str, rec: &serde_json::Value) -> (String, String) {
    let ep_prefix = if let Some((prefix, _)) = raw_key.rsplit_once('/') {
        prefix.to_string()
    } else {
        rec.get("episode_uid")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .unwrap_or(raw_key)
            .to_string()
    };
    (src_label.to_string(), ep_prefix)
}

fn extract_feature_vec(
    key: &str,
    rec: &serde_json::Value,
    feats_map: Option<&BTreeMap<String, Vec<f32>>>,
    feat_dim: usize,
) -> Result<Option<Vec<f32>>> {
    let feat_key = rec
        .get("input_feature_key")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(key);
    let raw: Option<Vec<f32>> = if let Some(fm) = feats_map {
        fm.get(key)
            .or_else(|| fm.get(feat_key))
            .cloned()
            .or_else(|| extract_inline_feature(rec))
    } else {
        extract_inline_feature(rec)
    };
    let Some(vec) = raw else {
        return Ok(None);
    };
    if vec.len() != feat_dim {
        return Err(CompilerError::refused(format!(
            "residual_compiler: expected {feat_dim}-d input feature for {key}, got {}",
            vec.len()
        )));
    }
    Ok(Some(vec))
}

fn extract_inline_feature(rec: &serde_json::Value) -> Option<Vec<f32>> {
    let arr = rec.get("input_feature")?.as_array()?;
    let mut out = Vec::with_capacity(arr.len());
    for v in arr {
        out.push(v.as_f64()? as f32);
    }
    Some(out)
}

fn resolve_path(raw: &Path, data_root: Option<&Path>) -> PathBuf {
    if raw.is_absolute() {
        return raw.to_path_buf();
    }
    if let Some(root) = data_root {
        let joined = root.join(raw);
        if joined.exists() {
            return fs::canonicalize(&joined).unwrap_or(joined);
        }
    }
    fs::canonicalize(raw).unwrap_or_else(|_| raw.to_path_buf())
}

/// Strictly verify and load a prior served-space TRAIN multi capture,
/// matching Python `residual_compiler.verify_prior_multi_capture`.
pub fn verify_prior_multi_capture(
    spec: &PriorMultiCaptureSpec,
    expected_parent_projection_sha256: Option<&str>,
    expected_action_head_sha256: Option<&str>,
    expected_parent_residual_sha256: Option<Option<&str>>,
    data_root: Option<&Path>,
) -> Result<VerifiedPriorCapture> {
    match spec {
        PriorMultiCaptureSpec::Bundled {
            name,
            decisions,
            input_features,
            actor_lookup,
            served_head_verified,
            parent_projection_sha256,
            parent_residual_sha256,
            action_head_sha256,
            all_decisions_sha256,
            input_features_sha256,
            capture_binding_sha256,
            capture_binding,
            expected_multi_decisions,
            expected_counterfactual_decisions,
        } => {
            if !*served_head_verified {
                return Err(CompilerError::refused(format!(
                    "prior_multi_capture {name:?}: refusing unverified capture (served_head_verified=false)"
                )));
            }
            if let Some(b) = capture_binding
                && let Some(v) = b.get("served_head_verified")
                && v.as_bool() != Some(true)
            {
                return Err(CompilerError::refused(format!(
                    "prior_multi_capture {name:?}: binding served_head_verified must be True"
                )));
            }
            let cap_parent_sha = parent_projection_sha256.clone().or_else(|| {
                capture_binding.as_ref().and_then(|b| {
                    b.get("parent_projection_sha256")
                        .or_else(|| b.get("parent_sha256"))
                        .and_then(|v| v.as_str())
                        .map(ToOwned::to_owned)
                })
            });
            let mut cap_ah_sha = action_head_sha256.clone().or_else(|| {
                capture_binding
                    .as_ref()
                    .and_then(|b| b.get("action_head_sha256"))
                    .and_then(|v| v.as_str())
                    .map(ToOwned::to_owned)
            });
            if let Some(as_rev_sha) = capture_binding
                .as_ref()
                .and_then(|b| b.get("action_space_revision"))
                .and_then(|r| r.get("head_sha256"))
                .and_then(|v| v.as_str())
            {
                if let Some(ref existing) = cap_ah_sha {
                    if existing != as_rev_sha {
                        return Err(CompilerError::refused(format!(
                            "prior_multi_capture {name:?}: action_space_revision.head_sha256 mismatch"
                        )));
                    }
                } else {
                    cap_ah_sha = Some(as_rev_sha.to_string());
                }
            }

            if let Some(exp_p) = expected_parent_projection_sha256
                && cap_parent_sha.as_deref() != Some(exp_p)
            {
                return Err(CompilerError::refused(format!(
                    "prior_multi_capture {name:?}: parent_projection_sha256 mismatch (got {cap_parent_sha:?}, expected {exp_p:?})"
                )));
            }
            if let Some(exp_ah) = expected_action_head_sha256
                && cap_ah_sha.as_deref() != Some(exp_ah)
            {
                return Err(CompilerError::refused(format!(
                    "prior_multi_capture {name:?}: action_head_sha256 mismatch (got {cap_ah_sha:?}, expected {exp_ah:?})"
                )));
            }

            let binding_res_sha = capture_binding
                .as_ref()
                .and_then(|b| b.get("parent_residual_sha256"))
                .and_then(|v| v.as_str())
                .map(ToOwned::to_owned);
            if let (Some(a), Some(b)) = (
                parent_residual_sha256.as_deref(),
                binding_res_sha.as_deref(),
            ) && a != b
            {
                return Err(CompilerError::refused(format!(
                    "prior_multi_capture {name:?}: parent_residual_sha256 conflict between spec ({a:?}) and binding ({b:?})"
                )));
            }
            let cap_parent_res_sha = parent_residual_sha256.clone().or(binding_res_sha);
            if let Some(exp_res) = expected_parent_residual_sha256
                && cap_parent_res_sha.as_deref() != exp_res
            {
                return Err(CompilerError::refused(format!(
                    "prior_multi_capture {name:?}: parent_residual_sha256 mismatch (got {cap_parent_res_sha:?}, expected {exp_res:?})"
                )));
            }

            let mut multi_decs = BTreeMap::new();
            let mut cf_count = 0usize;
            for (key, rec) in decisions {
                if !rec.is_object() {
                    continue;
                }
                check_train_split(rec, key, name)?;
                if rec.get("condition").and_then(|v| v.as_str()) != Some("multi") {
                    continue;
                }
                if rec
                    .get("counterfactual")
                    .and_then(|c| c.get("scores"))
                    .and_then(|s| s.as_array())
                    .is_some()
                {
                    cf_count += 1;
                }
                multi_decs.insert(key.clone(), rec.clone());
            }

            if let Some(exp_n) = expected_multi_decisions
                && multi_decs.len() != *exp_n
            {
                return Err(CompilerError::refused(format!(
                    "prior_multi_capture {name:?}: expected {exp_n} multi decisions, got {}",
                    multi_decs.len()
                )));
            }
            if let Some(exp_cf) = expected_counterfactual_decisions
                && cf_count != *exp_cf
            {
                return Err(CompilerError::refused(format!(
                    "prior_multi_capture {name:?}: expected {exp_cf} counterfactual decisions, got {cf_count}"
                )));
            }

            let provenance = serde_json::json!({
                "name": name,
                "source": "bundled",
                "served_head_verified": true,
                "parent_projection_sha256": cap_parent_sha,
                "parent_residual_sha256": cap_parent_res_sha,
                "action_head_sha256": cap_ah_sha,
                "all_decisions_sha256": all_decisions_sha256,
                "input_features_sha256": input_features_sha256,
                "capture_binding_sha256": capture_binding_sha256,
                "multi_decision_count": multi_decs.len(),
                "counterfactual_decision_count": cf_count,
            });

            Ok(VerifiedPriorCapture {
                name: name.clone(),
                decisions: multi_decs,
                input_features: input_features.clone(),
                actor_lookup: actor_lookup.clone(),
                provenance,
            })
        }
        PriorMultiCaptureSpec::Directory {
            path,
            name,
            served_head_verified,
            parent_projection_sha256,
            parent_residual_sha256,
            action_head_sha256,
            all_decisions_sha256,
            input_features_sha256,
            capture_binding_sha256,
            expected_multi_decisions,
            expected_counterfactual_decisions,
        } => {
            let cap_name = name
                .clone()
                .or_else(|| {
                    path.file_name()
                        .and_then(|s| s.to_str())
                        .map(ToOwned::to_owned)
                })
                .unwrap_or_else(|| "prior_multi_capture".to_string());
            let cap_dir = resolve_path(path, data_root);
            if !cap_dir.is_dir() {
                return Err(CompilerError::refused(format!(
                    "prior_multi_capture {cap_name:?}: capture directory does not exist: {}",
                    cap_dir.display()
                )));
            }
            let binding_path = cap_dir.join("CAPTURE_BINDING.json");
            let decs_path = cap_dir.join("all-decisions.json");
            let feats_path = cap_dir.join("input-features.safetensors");
            for (req, label) in [
                (&binding_path, "CAPTURE_BINDING.json"),
                (&decs_path, "all-decisions.json"),
                (&feats_path, "input-features.safetensors"),
            ] {
                if !req.is_file() {
                    return Err(CompilerError::refused(format!(
                        "prior_multi_capture {cap_name:?}: missing required file {label}"
                    )));
                }
            }
            let actual_binding_sha = sha256_file(&binding_path)?;
            if let Some(exp) = capture_binding_sha256
                && actual_binding_sha != *exp
            {
                return Err(CompilerError::refused(format!(
                    "prior_multi_capture {cap_name:?}: CAPTURE_BINDING.json SHA-256 mismatch (got {actual_binding_sha}, expected {exp})"
                )));
            }
            let binding: serde_json::Value =
                serde_json::from_str(&fs::read_to_string(&binding_path)?)?;
            if !binding.is_object() {
                return Err(CompilerError::refused(format!(
                    "prior_multi_capture {cap_name:?}: CAPTURE_BINDING.json must be a JSON object"
                )));
            }
            if binding
                .get("served_head_verified")
                .and_then(|v| v.as_bool())
                != Some(true)
            {
                return Err(CompilerError::refused(format!(
                    "prior_multi_capture {cap_name:?}: CAPTURE_BINDING.json lacks served_head_verified=True"
                )));
            }
            if let Some(sv) = served_head_verified
                && !*sv
            {
                return Err(CompilerError::refused(format!(
                    "prior_multi_capture {cap_name:?}: spec served_head_verified must be True"
                )));
            }
            let binding_ah_sha = binding
                .get("action_head_sha256")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .ok_or_else(|| {
                    CompilerError::refused(format!(
                        "prior_multi_capture {cap_name:?}: CAPTURE_BINDING.json missing action_head_sha256"
                    ))
                })?
                .to_string();
            if let Some(as_rev) = binding
                .get("action_space_revision")
                .and_then(|v| v.as_object())
                && as_rev.get("head_sha256").and_then(|v| v.as_str())
                    != Some(binding_ah_sha.as_str())
            {
                return Err(CompilerError::refused(format!(
                    "prior_multi_capture {cap_name:?}: CAPTURE_BINDING.json action_space_revision.head_sha256 != action_head_sha256"
                )));
            }
            if let Some(exp) = action_head_sha256
                && binding_ah_sha != *exp
            {
                return Err(CompilerError::refused(format!(
                    "prior_multi_capture {cap_name:?}: spec action_head_sha256 mismatch"
                )));
            }
            if let Some(exp) = expected_action_head_sha256
                && binding_ah_sha != exp
            {
                return Err(CompilerError::refused(format!(
                    "prior_multi_capture {cap_name:?}: action_head_sha256 mismatch (got {binding_ah_sha:?}, expected {exp:?})"
                )));
            }

            let mut parent_shas_found: Vec<String> = Vec::new();
            let mut parent_res_shas_found: Vec<String> = Vec::new();
            let bfiles = binding.get("files").and_then(|v| v.as_object());
            let mut pt_doc: Option<serde_json::Value> = None;
            let parent_train_path = cap_dir.join("parent-train.json");
            if parent_train_path.is_file() {
                let doc: serde_json::Value =
                    serde_json::from_str(&fs::read_to_string(&parent_train_path)?)?;
                if let Some(sp) = doc.get("split")
                    && !sp.is_null()
                    && sp.as_str() != Some("train")
                {
                    return Err(CompilerError::refused(format!(
                        "prior_multi_capture {cap_name:?}: parent-train.json split != 'train'"
                    )));
                }
                if let Some(ps) = doc.get("projection_sha256").and_then(|v| v.as_str())
                    && !ps.is_empty()
                {
                    parent_shas_found.push(ps.to_string());
                }
                if let Some(prs) = doc.get("parent_residual_sha256").and_then(|v| v.as_str())
                    && !prs.is_empty()
                {
                    parent_res_shas_found.push(prs.to_string());
                }
                if let Some(exp_pt) = bfiles
                    .and_then(|m| m.get("parent-train.json"))
                    .and_then(|v| v.as_str())
                    && sha256_file(&parent_train_path)? != exp_pt
                {
                    return Err(CompilerError::refused(format!(
                        "prior_multi_capture {cap_name:?}: parent-train.json SHA-256 differs from CAPTURE_BINDING"
                    )));
                }
                pt_doc = Some(doc);
            }
            let parent_wt_path = cap_dir.join("parent").join("projection.safetensors");
            if parent_wt_path.is_file() {
                parent_shas_found.push(sha256_file(&parent_wt_path)?);
            }
            if parent_shas_found.is_empty() {
                return Err(CompilerError::refused(format!(
                    "prior_multi_capture {cap_name:?}: cannot verify parent projection SHA-256"
                )));
            }
            let uniq_parent: BTreeSet<&String> = parent_shas_found.iter().collect();
            if uniq_parent.len() != 1 {
                return Err(CompilerError::refused(format!(
                    "prior_multi_capture {cap_name:?}: inconsistent parent projection SHA-256 values"
                )));
            }
            let actual_parent_sha = parent_shas_found[0].clone();
            if let Some(exp) = parent_projection_sha256
                && actual_parent_sha != *exp
            {
                return Err(CompilerError::refused(format!(
                    "prior_multi_capture {cap_name:?}: spec parent_sha256 mismatch"
                )));
            }
            if let Some(exp) = expected_parent_projection_sha256
                && actual_parent_sha != exp
            {
                return Err(CompilerError::refused(format!(
                    "prior_multi_capture {cap_name:?}: parent_projection_sha256 mismatch (got {actual_parent_sha:?}, expected {exp:?})"
                )));
            }

            if let Some(prs) = binding
                .get("parent_residual_sha256")
                .and_then(|v| v.as_str())
                && !prs.is_empty()
            {
                parent_res_shas_found.push(prs.to_string());
            }
            let parent_res_path = cap_dir.join("parent").join(RESIDUAL_WEIGHTS_FILE);
            if parent_res_path.is_file() {
                let file_res_sha = sha256_file(&parent_res_path)?;
                let bkey = format!("parent/{RESIDUAL_WEIGHTS_FILE}");
                if let Some(exp) = bfiles.and_then(|m| m.get(&bkey)).and_then(|v| v.as_str())
                    && file_res_sha != exp
                {
                    return Err(CompilerError::refused(format!(
                        "prior_multi_capture {cap_name:?}: {bkey} SHA-256 differs from CAPTURE_BINDING"
                    )));
                }
                if let Some(b_pr) = binding.get("parent_residual_sha256")
                    && b_pr.is_null()
                {
                    return Err(CompilerError::refused(format!(
                        "prior_multi_capture {cap_name:?}: CAPTURE_BINDING records parent_residual_sha256=None but {bkey} is present"
                    )));
                }
                parent_res_shas_found.push(file_res_sha);
            }
            let uniq_res: BTreeSet<&String> = parent_res_shas_found.iter().collect();
            if uniq_res.len() > 1 {
                return Err(CompilerError::refused(format!(
                    "prior_multi_capture {cap_name:?}: inconsistent parent_residual_sha256 values"
                )));
            }
            if !parent_res_shas_found.is_empty()
                && let Some(ref doc) = pt_doc
                && doc
                    .get("parent_residual_sha256")
                    .is_some_and(|v| v.is_null())
            {
                return Err(CompilerError::refused(format!(
                    "prior_multi_capture {cap_name:?}: parent-train.json records parent_residual_sha256=None but capture carries one"
                )));
            }
            let actual_parent_res_sha = parent_res_shas_found.first().cloned();
            if let Some(spec_res) = parent_residual_sha256
                && actual_parent_res_sha != *spec_res
            {
                return Err(CompilerError::refused(format!(
                    "prior_multi_capture {cap_name:?}: spec parent_residual_sha256 mismatch"
                )));
            }
            if let Some(exp_res) = expected_parent_residual_sha256
                && actual_parent_res_sha.as_deref() != exp_res
            {
                return Err(CompilerError::refused(format!(
                    "prior_multi_capture {cap_name:?}: parent_residual_sha256 mismatch (got {actual_parent_res_sha:?}, expected {exp_res:?})"
                )));
            }

            let actual_decs_sha = sha256_file(&decs_path)?;
            let actual_feats_sha = sha256_file(&feats_path)?;
            if let Some(exp) = bfiles
                .and_then(|m| m.get("all-decisions.json"))
                .and_then(|v| v.as_str())
                && actual_decs_sha != exp
            {
                return Err(CompilerError::refused(format!(
                    "prior_multi_capture {cap_name:?}: all-decisions.json SHA-256 differs from CAPTURE_BINDING"
                )));
            }
            if let Some(exp) = bfiles
                .and_then(|m| m.get("input-features.safetensors"))
                .and_then(|v| v.as_str())
                && actual_feats_sha != exp
            {
                return Err(CompilerError::refused(format!(
                    "prior_multi_capture {cap_name:?}: input-features.safetensors SHA-256 differs from CAPTURE_BINDING"
                )));
            }
            if let Some(exp) = all_decisions_sha256
                && actual_decs_sha != *exp
            {
                return Err(CompilerError::refused(format!(
                    "prior_multi_capture {cap_name:?}: all-decisions.json SHA-256 mismatch"
                )));
            }
            if let Some(exp) = input_features_sha256
                && actual_feats_sha != *exp
            {
                return Err(CompilerError::refused(format!(
                    "prior_multi_capture {cap_name:?}: input-features.safetensors SHA-256 mismatch"
                )));
            }

            let raw_decs: BTreeMap<String, serde_json::Value> =
                serde_json::from_str(&fs::read_to_string(&decs_path)?)?;
            let raw_feats_st = SafeTensorsFile::load(&feats_path)?;

            let mut multi_decs = BTreeMap::new();
            let mut multi_feats = BTreeMap::new();
            let mut cf_count = 0usize;
            for (key, rec) in raw_decs {
                if !rec.is_object() {
                    continue;
                }
                check_train_split(&rec, &key, &cap_name)?;
                if rec.get("condition").and_then(|v| v.as_str()) != Some("multi") {
                    continue;
                }
                let fkey = rec
                    .get("input_feature_key")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .unwrap_or(&key)
                    .to_string();
                if let Some(td) = raw_feats_st
                    .tensors
                    .get(&key)
                    .or_else(|| raw_feats_st.tensors.get(&fkey))
                {
                    let vec_f32 = td.as_f32()?;
                    if fkey != key {
                        multi_feats.insert(fkey, vec_f32.clone());
                    }
                    multi_feats.insert(key.clone(), vec_f32);
                }
                if rec
                    .get("counterfactual")
                    .and_then(|c| c.get("scores"))
                    .and_then(|s| s.as_array())
                    .is_some()
                {
                    cf_count += 1;
                }
                multi_decs.insert(key, rec);
            }

            if let Some(exp_n) = expected_multi_decisions
                && multi_decs.len() != *exp_n
            {
                return Err(CompilerError::refused(format!(
                    "prior_multi_capture {cap_name:?}: expected {exp_n} multi decisions, got {}",
                    multi_decs.len()
                )));
            }
            if let Some(exp_cf) = expected_counterfactual_decisions
                && cf_count != *exp_cf
            {
                return Err(CompilerError::refused(format!(
                    "prior_multi_capture {cap_name:?}: expected {exp_cf} counterfactual decisions, got {cf_count}"
                )));
            }

            let actor_lookup = load_actor_lookup(&cap_dir.join("pool").join("pool.jsonl"))?;
            let provenance = serde_json::json!({
                "name": cap_name,
                "source": "directory",
                "served_head_verified": true,
                "parent_projection_sha256": actual_parent_sha,
                "parent_residual_sha256": actual_parent_res_sha,
                "action_head_sha256": binding_ah_sha,
                "all_decisions_sha256": actual_decs_sha,
                "input_features_sha256": actual_feats_sha,
                "capture_binding_sha256": actual_binding_sha,
                "multi_decision_count": multi_decs.len(),
                "counterfactual_decision_count": cf_count,
            });
            Ok(VerifiedPriorCapture {
                name: cap_name,
                decisions: multi_decs,
                input_features: multi_feats,
                actor_lookup,
                provenance,
            })
        }
    }
}

// ---------------------------------------------------------------------------
// Target selection helpers (counterfactual, pure-binary, rules_legacy)
// ---------------------------------------------------------------------------

fn select_binary_action(
    rec: &serde_json::Value,
    mode: BinaryTargetMode,
    scores0: &[f32],
    parent_choice: usize,
    mc_dp_thresh: f64,
) -> Result<Option<(usize, f64)>> {
    let k = scores0.len();
    if k < 2 {
        return Ok(None);
    }
    let bo = rec.get("binary_outcome").and_then(|v| v.as_object());
    match mode {
        BinaryTargetMode::SelfRollout => {
            let sr = bo
                .and_then(|m| m.get("self_rollout_pass"))
                .or_else(|| rec.get("self_rollout_pass"))
                .and_then(|v| v.as_array());
            let Some(sr_arr) = sr else {
                return Ok(None);
            };
            if sr_arr.len() != k {
                return Ok(None);
            }
            let mut best: Option<usize> = None;
            for (i, val) in sr_arr.iter().enumerate() {
                let passed = match val {
                    serde_json::Value::Bool(b) => *b,
                    serde_json::Value::Number(n) => n.as_i64() == Some(1),
                    _ => false,
                };
                if i == parent_choice || !passed {
                    continue;
                }
                match best {
                    None => best = Some(i),
                    Some(cur) => {
                        if scores0[i] > scores0[cur] {
                            best = Some(i);
                        }
                    }
                }
            }
            Ok(best.map(|b| (b, 1.0)))
        }
        BinaryTargetMode::McRandom => {
            let mc = bo
                .and_then(|m| m.get("mc_rate"))
                .or_else(|| rec.get("mc_rate"))
                .and_then(|v| v.as_array());
            let Some(mc_arr) = mc else {
                return Ok(None);
            };
            if mc_arr.len() != k {
                return Ok(None);
            }
            let mut mc_vals = Vec::with_capacity(k);
            for v in mc_arr {
                let f = v.as_f64().ok_or_else(|| {
                    CompilerError::refused("residual_compiler: non-numeric mc_rate entry")
                })?;
                mc_vals.push(f);
            }
            let mut best = 0usize;
            for i in 1..k {
                let better = mc_vals[i] > mc_vals[best]
                    || (mc_vals[i] == mc_vals[best] && scores0[i] > scores0[best]);
                if better {
                    best = i;
                }
            }
            let dp = mc_vals[best] - mc_vals[parent_choice];
            if best == parent_choice || dp < mc_dp_thresh - 1e-9 {
                return Ok(None);
            }
            Ok(Some((best, dp)))
        }
        BinaryTargetMode::None => Err(CompilerError::refused(
            "residual_compiler: unsupported binary_target_mode 'none'",
        )),
    }
}

fn select_counterfactual_action(
    rec: &serde_json::Value,
    parent_choice: usize,
    include_helper_terminal_complete: bool,
) -> Result<Option<(usize, f64)>> {
    let cands = rec
        .get("candidates")
        .and_then(|v| v.as_array())
        .ok_or_else(|| CompilerError::refused("residual_compiler: invalid decision candidates"))?;
    if cands.is_empty() || parent_choice >= cands.len() {
        return Err(CompilerError::refused(
            "residual_compiler: invalid decision candidates or choice",
        ));
    }
    let Some(raw_scores) = rec
        .get("counterfactual")
        .and_then(|c| c.get("scores"))
        .and_then(|s| s.as_array())
    else {
        return Ok(None);
    };
    if raw_scores.len() != cands.len() {
        return Err(CompilerError::refused(
            "residual_compiler: counterfactual scores length mismatch",
        ));
    }
    let mut scores = Vec::with_capacity(raw_scores.len());
    for val in raw_scores {
        if val.is_boolean() {
            return Err(CompilerError::refused(
                "residual_compiler: boolean counterfactual score",
            ));
        }
        let f = val.as_f64().ok_or_else(|| {
            CompilerError::refused("residual_compiler: nonfinite counterfactual score")
        })?;
        if !f.is_finite() {
            return Err(CompilerError::refused(
                "residual_compiler: nonfinite counterfactual score",
            ));
        }
        scores.push(f);
    }
    let task_id = rec.get("task_id").and_then(|v| v.as_str()).unwrap_or("");
    let is_subtask = task_id.contains('/');
    let mut best: Option<usize> = None;
    for (idx, cand) in cands.iter().enumerate() {
        let is_complete = cand.get("kind").and_then(|v| v.as_str()) == Some("complete");
        if !include_helper_terminal_complete && is_subtask && is_complete {
            continue;
        }
        match best {
            None => best = Some(idx),
            Some(cur) => {
                // Tie-break by lower index (-idx in Python max key)
                if scores[idx] > scores[cur] {
                    best = Some(idx);
                }
            }
        }
    }
    let Some(prefer) = best else {
        return Ok(None);
    };
    let regret = scores[prefer] - scores[parent_choice];
    if prefer == parent_choice || regret <= 1e-9 {
        return Ok(None);
    }
    Ok(Some((prefer, regret)))
}

fn packet_fact<'a>(packet: &'a serde_json::Value, key: &str) -> Option<&'a str> {
    packet.get("facts")?.as_array()?.iter().find_map(|f| {
        if f.get("key").and_then(|k| k.as_str()) == Some(key) {
            f.get("value").and_then(|v| v.as_str())
        } else {
            None
        }
    })
}

fn unresolved_request(packet: &serde_json::Value, cand: &serde_json::Value) -> bool {
    if cand.get("kind").and_then(|v| v.as_str()) != Some("request_information") {
        return false;
    }
    let Some(needs) = cand
        .get("args")
        .and_then(|a| a.get("needs"))
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
    else {
        return false;
    };
    needs
        .split(',')
        .any(|n| packet_fact(packet, &format!("fact.{n}")) != Some("known"))
}

fn rule_score_legacy(packet: &serde_json::Value, cand: &serde_json::Value) -> f64 {
    let args = cand.get("args").and_then(|v| v.as_object());
    let fact_status = args
        .and_then(|m| m.get("fact"))
        .and_then(|v| v.as_str())
        .and_then(|f| packet_fact(packet, &format!("fact.{f}")));
    let k = cand.get("kind").and_then(|v| v.as_str()).unwrap_or("");
    match k {
        "cancel_redundant" => 6.0,
        "share_finding" => 5.5,
        "complete" => {
            if packet_fact(packet, "task.ready") == Some("true") {
                5.0
            } else {
                1.5
            }
        }
        "fetch_evidence" => 4.0,
        "search_local" => {
            let holdings = packet_fact(packet, "agent.holdings");
            let topic = args.and_then(|m| m.get("topic")).and_then(|v| v.as_str());
            let holds = match (topic, holdings) {
                (Some(t), Some(h)) => h.split(',').any(|x| x == t),
                _ => false,
            };
            3.0 + if holds { 0.5 } else { 0.0 }
        }
        "request_information" => {
            if let Some(needs) = args.and_then(|m| m.get("needs")).and_then(|v| v.as_str())
                && needs
                    .split(',')
                    .any(|n| packet_fact(packet, &format!("fact.{n}")) != Some("known"))
            {
                return 0.3;
            }
            2.0 + if fact_status == Some("not_found_local") {
                1.0
            } else {
                0.0
            }
        }
        "aggregate" => 5.2,
        "assign_fact" | "reassign_fact" | "assign_subtask" => {
            if let Some(needs) = args.and_then(|m| m.get("needs")).and_then(|v| v.as_str())
                && needs
                    .split(',')
                    .filter(|n| !n.is_empty())
                    .any(|n| packet_fact(packet, &format!("fact.{n}")) != Some("known"))
            {
                return 0.3;
            }
            if k == "assign_subtask" {
                return 3.2;
            }
            let load: f64 = args
                .and_then(|m| m.get("load"))
                .and_then(|v| {
                    v.as_f64()
                        .or_else(|| v.as_str().and_then(|s| s.parse::<f64>().ok()))
                })
                .unwrap_or(0.0);
            let via_ev = args.and_then(|m| m.get("via")).and_then(|v| v.as_str())
                == Some("evidence_request");
            2.0 + if via_ev { 0.25 } else { 0.0 } - 0.05 * load.min(10.0)
        }
        "ask_status" => 0.6,
        "clone_self" => 2.6,
        "spawn_child" => {
            if args.and_then(|m| m.get("actor")).and_then(|v| v.as_str()) == Some("coordinator") {
                2.4
            } else {
                2.3
            }
        }
        "retire_child" => 0.55,
        "specialize" => 0.4,
        "run_command" => 4.8,
        "wait" => 0.5,
        "defer" => 0.25,
        _ => 0.0,
    }
}

fn select_rules_legacy_action(
    rec: &serde_json::Value,
    parent_choice: usize,
    include_helper_terminal_complete: bool,
) -> Result<Option<(usize, f64)>> {
    let cands = rec
        .get("candidates")
        .and_then(|v| v.as_array())
        .ok_or_else(|| CompilerError::refused("compiler: invalid decision candidates"))?;
    if cands.is_empty() || parent_choice >= cands.len() {
        return Err(CompilerError::refused(
            "compiler: invalid decision candidates or choice",
        ));
    }
    let packet = rec
        .get("packet")
        .filter(|v| v.is_object())
        .ok_or_else(|| CompilerError::refused("compiler: missing decision packet"))?;
    let mut base_r = Vec::with_capacity(cands.len());
    let mut ranked = Vec::with_capacity(cands.len());
    for c in cands {
        let kind = c
            .get("kind")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .ok_or_else(|| CompilerError::refused("compiler: invalid candidate entry"))?;
        let _ = kind;
        let br = rule_score_legacy(packet, c);
        let canon = canonical_json_bytes(c)?;
        let digest = sha256_bytes(&canon);
        let first_byte = u8::from_str_radix(&digest[0..2], 16).unwrap_or(0);
        let tb = 0.01 * (first_byte as f64) / 255.0;
        base_r.push(br);
        ranked.push(br + tb);
    }
    let origin = packet_fact(packet, "task.origin").unwrap_or("root");
    let ready = packet_fact(packet, "task.ready").unwrap_or("false");
    let mut eligible = Vec::new();
    for (idx, cand) in cands.iter().enumerate() {
        if unresolved_request(packet, cand) {
            continue;
        }
        let kind = cand.get("kind").and_then(|v| v.as_str()).unwrap_or("");
        if kind == "complete" && ready != "true" {
            if !matches!(origin, "lookup" | "delegated") || !include_helper_terminal_complete {
                continue;
            }
            let other_best = base_r
                .iter()
                .enumerate()
                .filter(|&(j, _)| j != idx)
                .map(|(_, &v)| v)
                .fold(f64::NEG_INFINITY, f64::max);
            if base_r[idx] <= other_best {
                continue;
            }
        }
        eligible.push(idx);
    }
    if eligible.is_empty() {
        return Ok(None);
    }
    let mut prefer = eligible[0];
    for &idx in &eligible[1..] {
        if ranked[idx] > ranked[prefer] {
            prefer = idx;
        }
    }
    let regret = base_r[prefer] - base_r[parent_choice];
    if prefer == parent_choice || regret <= 0.0 {
        return Ok(None);
    }
    Ok(Some((prefer, regret)))
}

// ---------------------------------------------------------------------------
// Core ridge + SVD + orth_dw_k=1 math
// ---------------------------------------------------------------------------

pub struct TruncatedFactors {
    pub a_pad: Vec<f32>,
    pub b_pad: Vec<f32>,
    pub full_frob: f64,
    pub top_sv: f64,
    pub norm_clipped: bool,
    pub trunc_err_f64: f64,
    pub w_trunc_f64: Vec<f64>,
}

pub fn truncate_weight_matrix_f64(
    w_mat: &[f64],
    rank: usize,
    proj_dim: usize,
    max_frobenius_norm: Option<f64>,
    route_name: &str,
) -> Result<TruncatedFactors> {
    let full_frob = frobenius_norm_f64(w_mat);
    let svd = svd_thin_f64(w_mat, proj_dim, proj_dim)?;

    let rk = rank.min(svd.s.len());
    let mut s_eff: Vec<f64> = svd.s[..rk].to_vec();
    let trunc_err_f64 = if rk < svd.s.len() {
        svd.s[rk..].iter().map(|s| s * s).sum::<f64>().sqrt()
    } else {
        0.0
    };
    let mut norm_clipped = false;
    if let Some(max_frob) = max_frobenius_norm {
        let trunc_frob: f64 = s_eff.iter().map(|s| s * s).sum::<f64>().sqrt();
        if trunc_frob > max_frob {
            let scale = max_frob * CAST_NORM_SAFETY / trunc_frob;
            for sv in &mut s_eff {
                *sv *= scale;
            }
            norm_clipped = true;
        }
    }

    // Build B_f64 [proj_dim, rk] = U[:, :rk] * s_eff[None, :] and A_f64 [rk, proj_dim] = Vt[:rk, :]
    let mut b_f64 = vec![0.0f64; proj_dim * rk];
    for i in 0..proj_dim {
        for j in 0..rk {
            b_f64[i * rk + j] = svd.u[i * svd.k + j] * s_eff[j];
        }
    }
    let a_f64 = &svd.vt[..rk * proj_dim];
    let w_trunc_f64 = matmul_f64(&b_f64, a_f64, proj_dim, rk, proj_dim);

    let mut a_pad = vec![0.0f32; rank * proj_dim];
    let mut b_pad = vec![0.0f32; proj_dim * rank];
    for r in 0..rk {
        for d in 0..proj_dim {
            a_pad[r * proj_dim + d] = a_f64[r * proj_dim + d] as f32;
        }
    }
    for d in 0..proj_dim {
        for r in 0..rk {
            b_pad[d * rank + r] = b_f64[d * rk + r] as f32;
        }
    }
    if !a_pad.iter().all(|v| v.is_finite()) || !b_pad.iter().all(|v| v.is_finite()) {
        return Err(CompilerError::refused(format!(
            "residual_compiler: non-finite compiled factors for route {route_name:?}"
        )));
    }
    let top_sv = s_eff.first().copied().unwrap_or(0.0);
    Ok(TruncatedFactors {
        a_pad,
        b_pad,
        full_frob,
        top_sv,
        norm_clipped,
        trunc_err_f64,
        w_trunc_f64,
    })
}

struct RouteSolveResult {
    a_pad: Vec<f32>,
    b_pad: Vec<f32>,
    full_frob: f64,
    top_sv: f64,
    norm_clipped: bool,
    delta_norm_clipped: bool,
    sum_trunc_err: f64,
}

#[allow(clippy::too_many_arguments)]
fn solve_route_factors(
    f_rows: &[Vec<f64>],
    r_rows: &[Vec<f64>],
    w_sq: &[f64],
    lam: f64,
    alpha_f: f64,
    rank: usize,
    proj_dim: usize,
    max_frobenius_norm: Option<f64>,
    max_delta_frobenius_norm: Option<f64>,
    additive_delta_rank: Option<usize>,
    route_name: &str,
    w1_f64: Option<&[f64]>,
) -> Result<RouteSolveResult> {
    let n_samples = f_rows.len();
    let d_in = proj_dim;
    let mut fw = vec![0.0f64; n_samples * d_in];
    let mut rw = vec![0.0f64; n_samples * d_in];
    for i in 0..n_samples {
        let sw = w_sq[i].sqrt();
        let f_dst = &mut fw[i * d_in..(i + 1) * d_in];
        let r_dst = &mut rw[i * d_in..(i + 1) * d_in];
        for d in 0..d_in {
            f_dst[d] = f_rows[i][d] * sw;
            r_dst[d] = r_rows[i][d] * sw;
        }
    }

    let w_full: Vec<f64> = if n_samples < d_in {
        // Exact dual Cholesky ridge: (F_w F_w^T + lam I) Z = R_w => W = Z^T F_w
        let mut gram = matmul_a_bt_f64(&fw, &fw, n_samples, d_in, n_samples);
        for i in 0..n_samples {
            gram[i * n_samples + i] += lam;
        }
        let chol = cholesky_factor_f64(&gram, n_samples)?;
        let z_sol = cholesky_solve_f64(&chol, n_samples, &rw, d_in)?;
        matmul_at_b_f64(&z_sol, &fw, n_samples, d_in, d_in)
    } else {
        // Exact primal Cholesky ridge: (F_w^T F_w + lam I) W^T = F_w^T R_w
        let mut gram = matmul_at_b_f64(&fw, &fw, n_samples, d_in, d_in);
        for i in 0..d_in {
            gram[i * d_in + i] += lam;
        }
        let chol = cholesky_factor_f64(&gram, d_in)?;
        let rhs = matmul_at_b_f64(&fw, &rw, n_samples, d_in, d_in);
        let wt = cholesky_solve_f64(&chol, d_in, &rhs, d_in)?;
        transpose_f64(&wt, d_in, d_in)
    };

    let mut delta_f64: Vec<f64> = w_full.into_iter().map(|v| v * alpha_f).collect();
    let mut delta_norm_clipped = false;
    if let Some(max_df) = max_delta_frobenius_norm {
        let raw_delta_frob = frobenius_norm_f64(&delta_f64);
        if raw_delta_frob > max_df {
            let scale = max_df * CAST_NORM_SAFETY / raw_delta_frob;
            for v in &mut delta_f64 {
                *v *= scale;
            }
            delta_norm_clipped = true;
        }
    }

    if let Some(w1) = w1_f64 {
        if let Some(adr) = additive_delta_rank {
            let delta_trunc =
                truncate_weight_matrix_f64(&delta_f64, adr, proj_dim, None, route_name)?;
            let w_sum_f64: Vec<f64> = w1
                .iter()
                .zip(delta_trunc.w_trunc_f64.iter())
                .map(|(&a, &b)| a + b)
                .collect();
            let sum_res = truncate_weight_matrix_f64(
                &w_sum_f64,
                rank,
                proj_dim,
                max_frobenius_norm,
                route_name,
            )?;
            if max_frobenius_norm.is_none() && sum_res.trunc_err_f64 >= 1e-10 {
                return Err(CompilerError::refused(format!(
                    "residual_compiler: additive_delta_rank={adr} sum factorization exceeded lossless bound (sum_truncation_err={:.3e} >= 1e-10) for route {route_name:?}",
                    sum_res.trunc_err_f64
                )));
            }
            return Ok(RouteSolveResult {
                a_pad: sum_res.a_pad,
                b_pad: sum_res.b_pad,
                full_frob: sum_res.full_frob,
                top_sv: sum_res.top_sv,
                norm_clipped: sum_res.norm_clipped,
                delta_norm_clipped,
                sum_trunc_err: sum_res.trunc_err_f64,
            });
        }
        let w_sum_f64: Vec<f64> = w1
            .iter()
            .zip(delta_f64.iter())
            .map(|(&a, &b)| a + b)
            .collect();
        let res =
            truncate_weight_matrix_f64(&w_sum_f64, rank, proj_dim, max_frobenius_norm, route_name)?;
        return Ok(RouteSolveResult {
            a_pad: res.a_pad,
            b_pad: res.b_pad,
            full_frob: res.full_frob,
            top_sv: res.top_sv,
            norm_clipped: res.norm_clipped,
            delta_norm_clipped,
            sum_trunc_err: res.trunc_err_f64,
        });
    }

    let res =
        truncate_weight_matrix_f64(&delta_f64, rank, proj_dim, max_frobenius_norm, route_name)?;
    Ok(RouteSolveResult {
        a_pad: res.a_pad,
        b_pad: res.b_pad,
        full_frob: res.full_frob,
        top_sv: res.top_sv,
        norm_clipped: res.norm_clipped,
        delta_norm_clipped,
        sum_trunc_err: 0.0,
    })
}

struct MultiItem {
    episode_key: (String, String),
    route: Option<String>,
    episode_all_correct: bool,
    /// Candidate vectors `[K][D]` in f32.
    vectors: Vec<Vec<f32>>,
    z0_f32: Vec<f32>,
    z1_f64: Vec<f64>,
    s1_f64: f64,
    parent_choice: usize,
    runner_up: Option<usize>,
    parent_kind: String,
    cand_kinds: Vec<String>,
    cf_scores: Option<Vec<f64>>,
    prefer: Option<usize>,
    regret: f64,
    /// Optional per-decision anchor-row weight multiplier (`rec["anchor_weight"]`, default `1.0`).
    /// Anchor rows are weighted `w_ok * anchor_weight`, so records without the field keep the
    /// exact historical `w_ok` weighting (bit-identical compilation).
    anchor_weight: f64,
    /// Optional continual-stacking retention anchor (`rec["anchor_only"] == true`): never a
    /// target, always anchored (independent of `anchor_scope`) and IRLS-protected against
    /// parent-choice flips. Default `false` keeps historical behaviour bit-identical.
    anchor_only: bool,
}

/// Parse the optional per-decision `anchor_weight` multiplier (default `1.0`; must be positive finite).
fn decision_anchor_weight(rec: &serde_json::Value, key: &str) -> Result<f64> {
    match rec.get("anchor_weight") {
        None | Some(serde_json::Value::Null) => Ok(1.0),
        Some(v) => {
            let w = v.as_f64().ok_or_else(|| {
                CompilerError::refused(format!(
                    "residual_compiler: non-numeric anchor_weight for decision {key:?}"
                ))
            })?;
            if !w.is_finite() || w <= 0.0 {
                return Err(CompilerError::refused(format!(
                    "residual_compiler: anchor_weight must be positive finite for decision {key:?}, got {w}"
                )));
            }
            Ok(w)
        }
    }
}

fn compute_canonical_u_dw(
    items: &[&MultiItem],
    route_name: &str,
    v_defer_served: Option<&[f32]>,
    v_wait_served: Option<&[f32]>,
) -> Result<(Vec<f64>, usize, f64)> {
    let mut dw_diffs: Vec<Vec<f64>> = Vec::new();
    for it in items {
        if !it.episode_all_correct {
            continue;
        }
        let Some(ru) = it.runner_up else {
            continue;
        };
        let pk = it.parent_kind.as_str();
        let rk = it.cand_kinds.get(ru).map(String::as_str).unwrap_or("");
        if (pk == "defer" && rk == "wait") || (pk == "wait" && rk == "defer") {
            let (v_def, v_w) = if pk == "defer" {
                (&it.vectors[it.parent_choice], &it.vectors[ru])
            } else {
                (&it.vectors[ru], &it.vectors[it.parent_choice])
            };
            dw_diffs.push(
                v_def
                    .iter()
                    .zip(v_w.iter())
                    .map(|(&a, &b)| (a as f64) - (b as f64))
                    .collect(),
            );
        }
    }

    if dw_diffs.is_empty() {
        for pass_only in [true, false] {
            for it in items {
                if pass_only && !it.episode_all_correct {
                    continue;
                }
                let idx_d = it.cand_kinds.iter().position(|k| k == "defer");
                let idx_w = it.cand_kinds.iter().position(|k| k == "wait");
                if let (Some(id), Some(iw)) = (idx_d, idx_w) {
                    dw_diffs.push(
                        it.vectors[id]
                            .iter()
                            .zip(it.vectors[iw].iter())
                            .map(|(&a, &b)| (a as f64) - (b as f64))
                            .collect(),
                    );
                }
            }
            if !dw_diffs.is_empty() {
                break;
            }
        }
    }

    if dw_diffs.is_empty() {
        if let (Some(vd), Some(vw)) = (v_defer_served, v_wait_served) {
            if vd.len() != vw.len() {
                return Err(CompilerError::refused(format!(
                    "residual_compiler: mismatched served defer/wait vector lengths for route {route_name:?}"
                )));
            }
            let diff: Vec<f64> = vd
                .iter()
                .zip(vw.iter())
                .map(|(&a, &b)| (a as f64) - (b as f64))
                .collect();
            let u_norm = frobenius_norm_f64(&diff);
            if !diff.iter().all(|v| v.is_finite()) || !u_norm.is_finite() || u_norm <= 1e-12 {
                return Err(CompilerError::refused(format!(
                    "residual_compiler: degenerate served defer<->wait vector for route {route_name:?}"
                )));
            }
            let mut u_dw: Vec<f64> = diff.into_iter().map(|v| v / u_norm).collect();
            canonicalize_vector_sign(&mut u_dw);
            return Ok((u_dw, 0, 0.0));
        }
        return Err(CompilerError::refused(format!(
            "residual_compiler: orth_dw_k=1 requested for route {route_name:?} but no defer<->wait candidate pairs were found"
        )));
    }

    let n_pairs = dw_diffs.len();
    let dim = dw_diffs[0].len();
    for row in &dw_diffs {
        if !row.iter().all(|v| v.is_finite()) {
            return Err(CompilerError::refused(format!(
                "residual_compiler: non-finite defer<->wait difference matrix for route {route_name:?}"
            )));
        }
    }

    let mut u_mean = vec![0.0f64; dim];
    for row in &dw_diffs {
        for (acc, &val) in u_mean.iter_mut().zip(row.iter()) {
            *acc += val;
        }
    }
    let inv_n = 1.0 / (n_pairs as f64);
    for acc in &mut u_mean {
        *acc *= inv_n;
    }
    let u_norm = frobenius_norm_f64(&u_mean);
    if !u_norm.is_finite() || u_norm <= 1e-12 {
        return Err(CompilerError::refused(format!(
            "residual_compiler: degenerate/zero mean defer<->wait vector for route {route_name:?} (u_norm={u_norm})"
        )));
    }
    let mut u_dw: Vec<f64> = u_mean.into_iter().map(|v| v / u_norm).collect();
    canonicalize_vector_sign(&mut u_dw);

    let mut proj = Vec::with_capacity(n_pairs);
    for row in &dw_diffs {
        let dot: f64 = row.iter().zip(u_dw.iter()).map(|(&a, &b)| a * b).sum();
        proj.push(dot);
    }
    let s0 = frobenius_norm_f64(&proj);
    if !s0.is_finite() || s0 <= 1e-12 {
        return Err(CompilerError::refused(format!(
            "residual_compiler: degenerate defer<->wait vector for route {route_name:?} (s0={s0})"
        )));
    }
    let mut resid_sq = 0.0f64;
    for (row, &p) in dw_diffs.iter().zip(proj.iter()) {
        for (&r, &u) in row.iter().zip(u_dw.iter()) {
            let diff = r - p * u;
            resid_sq += diff * diff;
        }
    }
    let s1_upper = resid_sq.sqrt();
    let sv_ratio = s1_upper / s0;
    if !sv_ratio.is_finite() || (n_pairs > 1 && sv_ratio >= 1e-10) {
        return Err(CompilerError::refused(format!(
            "residual_compiler: orth_dw_k=1 requires rank-1 defer<->wait direction for route {route_name:?} (got s1_upper/s0={sv_ratio:.3e} >= 1e-10 across {n_pairs} pairs)"
        )));
    }

    Ok((u_dw, n_pairs, sv_ratio))
}

fn canonicalize_vector_sign(v: &mut [f64]) {
    let mut best_idx = 0usize;
    let mut best_abs = -1.0f64;
    for (i, &val) in v.iter().enumerate() {
        let a = val.abs();
        if a > best_abs {
            best_abs = a;
            best_idx = i;
        }
    }
    if v.get(best_idx).copied().unwrap_or(0.0) < 0.0 {
        for val in v.iter_mut() {
            *val = -*val;
        }
    }
}

fn apply_canonical_orth_dw_k1(
    b_pad: &[f32],
    u_dw: &[f64],
    proj_dim: usize,
    rank: usize,
    route_name: &str,
) -> Result<(Vec<f32>, f64)> {
    // b_pad is [proj_dim, rank] row-major.
    // dots[r] = sum_d u_dw[d] * b_pad[d, r]
    let mut dots = vec![0.0f64; rank];
    for d in 0..proj_dim {
        let ud = u_dw[d];
        let row = &b_pad[d * rank..(d + 1) * rank];
        for (dot_r, &bdr) in dots.iter_mut().zip(row.iter()) {
            *dot_r += ud * (bdr as f64);
        }
    }
    let mut b_orth = vec![0.0f32; proj_dim * rank];
    for d in 0..proj_dim {
        let ud = u_dw[d];
        let src = &b_pad[d * rank..(d + 1) * rank];
        let dst = &mut b_orth[d * rank..(d + 1) * rank];
        for r in 0..rank {
            dst[r] = ((src[r] as f64) - ud * dots[r]) as f32;
        }
    }
    if !b_orth.iter().all(|v| v.is_finite()) {
        return Err(CompilerError::refused(format!(
            "residual_compiler: non-finite orthogonalized B factor for route {route_name:?}"
        )));
    }
    let mut max_abs_dot = 0.0f64;
    for r in 0..rank {
        let mut dot = 0.0f64;
        for d in 0..proj_dim {
            dot += u_dw[d] * (b_orth[d * rank + r] as f64);
        }
        max_abs_dot = max_abs_dot.max(dot.abs());
    }
    if !max_abs_dot.is_finite() || max_abs_dot >= 1e-6 {
        return Err(CompilerError::refused(format!(
            "residual_compiler: orth_dw_k=1 residual leak {max_abs_dot:.3e} >= 1e-6 for route {route_name:?}"
        )));
    }
    Ok((b_orth, max_abs_dot))
}

fn score_vectors_f32(vectors: &[Vec<f32>], z: &[f32]) -> Vec<f32> {
    vectors
        .iter()
        .map(|v| v.iter().zip(z.iter()).map(|(&a, &b)| a * b).sum())
        .collect()
}

fn argmax_f32(vals: &[f32]) -> usize {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in vals.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i
}

/// Compile a closed-form gradient-free role-routed `ResidualHead` (`optimizer_updates = 0`,
/// `teacher_calls = 0`), matching `python/src/rwkv_clm_adapter/editgate/residual_compiler.py`.
#[allow(clippy::too_many_arguments)]
pub fn compile_role_residual_head(
    parent_head: &ProjectionHead,
    decisions: &BTreeMap<String, serde_json::Value>,
    input_features: Option<&BTreeMap<String, Vec<f32>>>,
    prior_multi_captures: &[PriorMultiCaptureSpec],
    actor_lookup: Option<&BTreeMap<(String, String), String>>,
    parent_residual: Option<&ResidualHead>,
    cfg: &CompileConfig,
) -> Result<CompileOutput> {
    let routes_t = validate_routes_for_mode(&cfg.routes, cfg.routing_mode)?;
    if let Some(r) = cfg.rank
        && r == 0
    {
        return Err(CompilerError::refused(
            "residual_compiler: rank must be a positive int or None",
        ));
    }
    if let Some(adr) = cfg.additive_delta_rank
        && adr == 0
    {
        return Err(CompilerError::refused(
            "residual_compiler: additive_delta_rank must be a positive int or None",
        ));
    }
    if !cfg.alpha.is_finite() || cfg.alpha <= 0.0 {
        return Err(CompilerError::refused(format!(
            "residual_compiler: alpha must be positive finite, got {}",
            cfg.alpha
        )));
    }
    if !cfg.w_fail.is_finite() || cfg.w_fail <= 0.0 {
        return Err(CompilerError::refused(format!(
            "residual_compiler: w_fail must be positive finite, got {}",
            cfg.w_fail
        )));
    }
    if !cfg.w_ok.is_finite() || cfg.w_ok < 0.0 {
        return Err(CompilerError::refused(format!(
            "residual_compiler: w_ok must be non-negative finite, got {}",
            cfg.w_ok
        )));
    }
    if !cfg.ridge_lambda.is_finite() || cfg.ridge_lambda <= 0.0 {
        return Err(CompilerError::refused(format!(
            "residual_compiler: ridge_lambda must be positive finite, got {}",
            cfg.ridge_lambda
        )));
    }
    if let Some(mf) = cfg.max_frobenius_norm
        && (!mf.is_finite() || mf <= 0.0)
    {
        return Err(CompilerError::refused(format!(
            "residual_compiler: max_frobenius_norm must be positive finite, got {mf}"
        )));
    }
    if let Some(mdf) = cfg.max_delta_frobenius_norm
        && (!mdf.is_finite() || mdf <= 0.0)
    {
        return Err(CompilerError::refused(format!(
            "residual_compiler: max_delta_frobenius_norm must be positive finite, got {mdf}"
        )));
    }
    if !cfg.mc_dp_thresh.is_finite() || cfg.mc_dp_thresh <= 0.0 || cfg.mc_dp_thresh > 1.0 {
        return Err(CompilerError::refused(format!(
            "residual_compiler: mc_dp_thresh must be in (0, 1], got {}",
            cfg.mc_dp_thresh
        )));
    }
    cfg.associative_residual.validate()?;

    let eff_binary_mode = match cfg.target_source {
        TargetSource::BinaryMc => {
            if !matches!(
                cfg.binary_target_mode,
                BinaryTargetMode::None | BinaryTargetMode::McRandom
            ) {
                return Err(CompilerError::refused(format!(
                    "residual_compiler: target_source='binary_mc' conflicts with binary_target_mode={:?}",
                    cfg.binary_target_mode
                )));
            }
            BinaryTargetMode::McRandom
        }
        TargetSource::BinarySelfRollout => {
            if !matches!(
                cfg.binary_target_mode,
                BinaryTargetMode::None | BinaryTargetMode::SelfRollout
            ) {
                return Err(CompilerError::refused(format!(
                    "residual_compiler: target_source='binary_self_rollout' conflicts with binary_target_mode={:?}",
                    cfg.binary_target_mode
                )));
            }
            BinaryTargetMode::SelfRollout
        }
        _ => {
            if cfg.binary_target_mode != BinaryTargetMode::None {
                return Err(CompilerError::refused(format!(
                    "residual_compiler: target_source={:?} conflicts with binary_target_mode={:?}",
                    cfg.target_source, cfg.binary_target_mode
                )));
            }
            BinaryTargetMode::None
        }
    };
    let is_pure_binary = eff_binary_mode != BinaryTargetMode::None;

    let eff_anchor_scope = match cfg.anchor_scope {
        None => {
            if is_pure_binary || cfg.anchor_target == AnchorTarget::VChosenMinusZ0 {
                AnchorScope::OkOnly
            } else {
                AnchorScope::AllNonTarget
            }
        }
        Some(sc) => sc,
    };
    if cfg.anchor_target == AnchorTarget::VChosenMinusZ0 && eff_anchor_scope != AnchorScope::OkOnly
    {
        return Err(CompilerError::refused(
            "residual_compiler: anchor_target='v_chosen_minus_z0' requires anchor_scope='ok_only' (refusing to anchor failing decisions toward their failing action)",
        ));
    }
    if cfg.reweight_passes < 1 {
        return Err(CompilerError::refused(format!(
            "residual_compiler: reweight_passes must be >= 1, got {}",
            cfg.reweight_passes
        )));
    }
    if !cfg.reweight_margin_floor.is_finite() || cfg.reweight_margin_floor < 0.0 {
        return Err(CompilerError::refused(format!(
            "residual_compiler: reweight_margin_floor must be non-negative finite, got {}",
            cfg.reweight_margin_floor
        )));
    }
    if !cfg.reweight_boost.is_finite() || cfg.reweight_boost < 1.0 {
        return Err(CompilerError::refused(format!(
            "residual_compiler: reweight_boost must be finite >= 1.0, got {}",
            cfg.reweight_boost
        )));
    }
    if cfg.orth_dw_k > 1 {
        return Err(CompilerError::refused(format!(
            "residual_compiler: orth_dw_k must be in (0, 1), got {}",
            cfg.orth_dw_k
        )));
    }

    let feat_dim = parent_head.feature_dim();
    let proj_dim = parent_head.proj_dim();
    let eff_parent_sha = cfg
        .parent_projection_sha256
        .clone()
        .or_else(|| (!parent_head.sha256.is_empty()).then(|| parent_head.sha256.clone()));
    let eff_action_head_sha = cfg
        .action_head_sha256
        .clone()
        .or_else(|| parent_head.action_head_sha256.clone());

    // Validate optional parent_residual (Gen-2+ compositional compilation)
    let (eff_rank, generation, eff_parent_res_sha) = match parent_residual {
        None => {
            if cfg.parent_residual_sha256.is_some() {
                return Err(CompilerError::refused(
                    "residual_compiler: parent_residual_sha256 provided without parent_residual",
                ));
            }
            if let Some(pg) = cfg.parent_generation
                && pg != 0
            {
                return Err(CompilerError::refused(format!(
                    "residual_compiler: parent_generation={pg} requires a parent_residual"
                )));
            }
            if let Some(adr) = cfg.additive_delta_rank {
                return Err(CompilerError::refused(format!(
                    "residual_compiler: additive_delta_rank={adr} requires a parent_residual"
                )));
            }
            (cfg.rank.unwrap_or(DEFAULT_RANK), 1usize, None)
        }
        Some(pr) => {
            if pr.dim != proj_dim {
                return Err(CompilerError::refused(format!(
                    "residual_compiler: parent_residual dim={} != parent head proj_dim={proj_dim}",
                    pr.dim
                )));
            }
            let req_set: BTreeSet<&str> = routes_t.iter().map(String::as_str).collect();
            let obs_4phase_covers_multi_root = cfg.routing_mode == ResidualRoutingMode::Obs4Phase
                && OBS_4PHASE_ROUTES.iter().all(|p| req_set.contains(*p));
            let dropped: Vec<&String> = pr
                .routes
                .iter()
                .filter(|r| {
                    !req_set.contains(r.as_str())
                        && !(r.as_str() == "multi_root" && obs_4phase_covers_multi_root)
                })
                .collect();
            if !dropped.is_empty() {
                return Err(CompilerError::refused(format!(
                    "residual_compiler: refusing to drop active parent_residual route(s) {dropped:?}"
                )));
            }
            for rt in &pr.routes {
                if !pr.a[rt].iter().all(|v| v.is_finite()) {
                    return Err(CompilerError::refused(format!(
                        "residual_compiler: non-finite tensor 'a.{rt}' in parent_residual"
                    )));
                }
                if !pr.b[rt].iter().all(|v| v.is_finite()) {
                    return Err(CompilerError::refused(format!(
                        "residual_compiler: non-finite tensor 'b.{rt}' in parent_residual"
                    )));
                }
            }
            let actual_pr_sha = residual_state_sha256(pr)?;
            if let Some(ref exp_sha) = cfg.parent_residual_sha256
                && *exp_sha != actual_pr_sha
            {
                return Err(CompilerError::refused(format!(
                    "residual_compiler: parent_residual_sha256 mismatch (got {actual_pr_sha}, expected {exp_sha})"
                )));
            }
            let gen_num = match cfg.parent_generation {
                Some(pg) => {
                    if pg < 1 {
                        return Err(CompilerError::refused(format!(
                            "residual_compiler: parent_generation must be >= 1 when parent_residual is set, got {pg}"
                        )));
                    }
                    pg + 1
                }
                None => 2,
            };
            let er = if let Some(adr) = cfg.additive_delta_rank {
                let out_rank = pr.rank + adr;
                if let Some(r) = cfg.rank
                    && r != out_rank
                {
                    return Err(CompilerError::refused(format!(
                        "residual_compiler: additive_delta_rank={adr} with parent_residual.rank={} requires rank={out_rank} (or rank=None), got rank={r}",
                        pr.rank
                    )));
                }
                if out_rank > proj_dim {
                    return Err(CompilerError::refused(format!(
                        "residual_compiler: additive output rank={out_rank} exceeds proj_dim={proj_dim}"
                    )));
                }
                out_rank
            } else {
                cfg.rank.unwrap_or(DEFAULT_RANK)
            };
            (er, gen_num, Some(actual_pr_sha))
        }
    };

    // Verify optional prior_multi_captures
    let mut prior_provenance: Vec<serde_json::Value> = Vec::new();
    let mut verified_priors: Vec<VerifiedPriorCapture> = Vec::new();
    for spec in prior_multi_captures {
        let verified = verify_prior_multi_capture(
            spec,
            eff_parent_sha.as_deref(),
            eff_action_head_sha.as_deref(),
            Some(eff_parent_res_sha.as_deref()),
            cfg.data_root.as_deref(),
        )?;
        prior_provenance.push(verified.provenance.clone());
        verified_priors.push(verified);
    }

    // Collect solo records (from current capture only) and pooled multi records
    let mut solo_feats: Vec<Vec<f32>> = Vec::new();
    let mut solo_records: Vec<(String, &serde_json::Value)> = Vec::new();

    struct RawMulti<'a> {
        episode_key: (String, String),
        route: Option<String>,
        episode_all_correct: bool,
        vectors: Vec<Vec<f32>>,
        rec: &'a serde_json::Value,
        anchor_weight: f64,
        anchor_only: bool,
    }
    let mut raw_multis: Vec<RawMulti<'_>> = Vec::new();
    let mut multi_feats: Vec<Vec<f32>> = Vec::new();

    struct PooledSource<'a> {
        label: String,
        decisions: &'a BTreeMap<String, serde_json::Value>,
        input_features: Option<&'a BTreeMap<String, Vec<f32>>>,
        actor_lookup: Option<&'a BTreeMap<(String, String), String>>,
    }

    let mut pooled_sources: Vec<PooledSource<'_>> = Vec::with_capacity(1 + verified_priors.len());
    pooled_sources.push(PooledSource {
        label: "current".to_string(),
        decisions,
        input_features,
        actor_lookup,
    });
    for (idx_p, vp) in verified_priors.iter().enumerate() {
        pooled_sources.push(PooledSource {
            label: format!("prior{idx_p}:{}", vp.name),
            decisions: &vp.decisions,
            input_features: Some(&vp.input_features),
            actor_lookup: Some(&vp.actor_lookup),
        });
    }

    for (src_idx, src) in pooled_sources.into_iter().enumerate() {
        let PooledSource {
            label: src_label,
            decisions: src_decs,
            input_features: src_in_feats,
            actor_lookup: src_actors,
        } = src;
        for (key, rec) in src_decs {
            if !rec.is_object() {
                continue;
            }
            check_train_split(rec, key, &src_label)?;
            let cond = rec.get("condition").and_then(|v| v.as_str()).unwrap_or("");
            if cond == "solo" {
                if src_idx == 0
                    && let Some(x) = extract_feature_vec(key, rec, src_in_feats, feat_dim)?
                {
                    solo_feats.push(x);
                    solo_records.push((key.clone(), rec));
                }
                continue;
            }
            if cond != "multi" || rec.get("preserve_group").is_some_and(|v| !v.is_null()) {
                continue;
            }
            let Some(x) = extract_feature_vec(key, rec, src_in_feats, feat_dim)? else {
                continue;
            };
            let raw_vecs = rec
                .get("vectors")
                .and_then(|v| v.as_array())
                .filter(|a| !a.is_empty())
                .ok_or_else(|| {
                    CompilerError::refused(format!(
                        "residual_compiler: missing action vectors for decision {key:?} in {src_label}"
                    ))
                })?;
            let mut vecs = Vec::with_capacity(raw_vecs.len());
            for row_val in raw_vecs {
                let row_arr = row_val.as_array().ok_or_else(|| {
                    CompilerError::refused(format!(
                        "residual_compiler: invalid action vectors for decision {key:?} in {src_label}"
                    ))
                })?;
                if row_arr.len() != proj_dim {
                    return Err(CompilerError::refused(format!(
                        "residual_compiler: invalid action vectors shape [K, {}] (expected [K, {proj_dim}]) for decision {key:?} in {src_label}",
                        row_arr.len()
                    )));
                }
                let mut row_f32 = Vec::with_capacity(proj_dim);
                for v in row_arr {
                    let f = v.as_f64().ok_or_else(|| {
                        CompilerError::refused(format!(
                            "residual_compiler: non-numeric action vector entry for {key:?}"
                        ))
                    })? as f32;
                    if !f.is_finite() {
                        return Err(CompilerError::refused(format!(
                            "residual_compiler: non-finite action vector entry for {key:?}"
                        )));
                    }
                    row_f32.push(f);
                }
                vecs.push(row_f32);
            }
            let rt = decision_route_for_mode(rec, src_actors, cfg.routing_mode);
            let anchor_weight = decision_anchor_weight(rec, key)?;
            multi_feats.push(x);
            raw_multis.push(RawMulti {
                episode_key: episode_key(&src_label, key, rec),
                route: rt,
                episode_all_correct: rec
                    .get("episode_all_correct")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
                vectors: vecs,
                rec,
                anchor_weight,
                anchor_only: rec
                    .get("anchor_only")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
            });
        }
    }

    if raw_multis.is_empty() {
        return Err(CompilerError::refused(
            "residual_compiler: no multi TRAIN decisions with input features available",
        ));
    }

    // Frozen parent forward in float32 (exact runtime parity with Projection.project)
    let z0_multi_f32 = parent_head.project_batch_f32(&multi_feats)?;

    // Precompute parent residual dense float64 weight matrices per route
    let parent_w1_by_route: BTreeMap<String, Option<Vec<f64>>> = routes_t
        .iter()
        .map(|rt| {
            let w1 = parent_residual.and_then(|pr| pr.dense_route_weight_for_mode_f64(rt));
            (rt.clone(), w1)
        })
        .collect();

    // Annotate parent_choice & targets on every multi record
    let mut multi_items: Vec<MultiItem> = Vec::with_capacity(raw_multis.len());
    for (rm, z0) in raw_multis.into_iter().zip(z0_multi_f32) {
        let rt_ref = rm.route.as_deref();
        let w1_rt = rt_ref
            .and_then(|r| parent_w1_by_route.get(r))
            .and_then(|o| o.as_deref());
        let (z1_f32, z1_f64, s1_f64) = match (parent_residual, rt_ref, w1_rt) {
            (Some(pr), Some(rt), Some(w1)) if pr.effective_parent_route(rt).is_some() => {
                let pr_rt = pr.effective_parent_route(rt).unwrap_or(rt);
                let z1_32 = pr.forward_f32(&z0, Some(pr_rt))?;
                let z0_64: Vec<f64> = z0.iter().map(|&v| v as f64).collect();
                let mut raw1_64 = vec![0.0f64; proj_dim];
                for d in 0..proj_dim {
                    let row = &w1[d * proj_dim..(d + 1) * proj_dim];
                    let mut dot = 0.0f64;
                    for (&w_ij, &zj) in row.iter().zip(z0_64.iter()) {
                        dot += w_ij * zj;
                    }
                    raw1_64[d] = z0_64[d] + dot;
                }
                let s1 = frobenius_norm_f64(&raw1_64).max(1e-12);
                let z1_64: Vec<f64> = raw1_64.into_iter().map(|v| v / s1).collect();
                (z1_32, z1_64, s1)
            }
            _ => {
                let z0_64: Vec<f64> = z0.iter().map(|&v| v as f64).collect();
                (z0.clone(), z0_64, 1.0)
            }
        };

        let scores0 = score_vectors_f32(&rm.vectors, &z1_f32);
        let p_choice = argmax_f32(&scores0);
        let runner_up = if scores0.len() >= 2 {
            let mut best_ru = None;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &s) in scores0.iter().enumerate() {
                if i != p_choice && s > best_v {
                    best_v = s;
                    best_ru = Some(i);
                }
            }
            best_ru
        } else {
            None
        };

        let cand_kinds: Vec<String> = rm
            .rec
            .get("candidates")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .map(|c| {
                        c.get("kind")
                            .and_then(|k| k.as_str())
                            .unwrap_or("unknown")
                            .to_string()
                    })
                    .collect()
            })
            .unwrap_or_default();
        let p_kind = cand_kinds
            .get(p_choice)
            .cloned()
            .unwrap_or_else(|| "unknown".to_string());
        let cf_scores: Option<Vec<f64>> = rm
            .rec
            .get("counterfactual")
            .and_then(|c| c.get("scores"))
            .and_then(|s| s.as_array())
            .map(|arr| arr.iter().filter_map(|v| v.as_f64()).collect())
            .filter(|v: &Vec<f64>| v.len() == rm.vectors.len());

        let (prefer, regret) = if !rm.episode_all_correct && !rm.anchor_only {
            let sel = if is_pure_binary {
                select_binary_action(
                    rm.rec,
                    eff_binary_mode,
                    &scores0,
                    p_choice,
                    cfg.mc_dp_thresh,
                )?
            } else if cfg.target_source == TargetSource::Counterfactual {
                select_counterfactual_action(
                    rm.rec,
                    p_choice,
                    cfg.include_helper_terminal_complete,
                )?
            } else {
                select_rules_legacy_action(rm.rec, p_choice, cfg.include_helper_terminal_complete)?
            };
            match sel {
                Some((p, r)) => (Some(p), r),
                None => (None, 0.0),
            }
        } else {
            (None, 0.0)
        };

        multi_items.push(MultiItem {
            episode_key: rm.episode_key,
            route: rm.route,
            episode_all_correct: rm.episode_all_correct,
            vectors: rm.vectors,
            z0_f32: z0,
            z1_f64,
            s1_f64,
            parent_choice: p_choice,
            runner_up,
            parent_kind: p_kind,
            cand_kinds,
            cf_scores,
            prefer,
            regret,
            anchor_weight: rm.anchor_weight,
            anchor_only: rm.anchor_only,
        });
    }

    let mut route_indices: BTreeMap<String, Vec<usize>> =
        routes_t.iter().map(|r| (r.clone(), Vec::new())).collect();
    for (idx, it) in multi_items.iter().enumerate() {
        if let Some(ref rt) = it.route
            && let Some(bucket) = route_indices.get_mut(rt)
        {
            bucket.push(idx);
        }
    }

    // Build ResidualHead and fit each route in closed-form float64 ridge + truncated SVD
    let mut residual_head =
        ResidualHead::zeros_for_mode(proj_dim, eff_rank, cfg.seed, &routes_t, cfg.routing_mode)?;
    residual_head.associative_residual = cfg.associative_residual.clone();
    residual_head.surprise_sidecar = cfg.surprise_sidecar.clone();

    let mut per_route_fit: BTreeMap<String, serde_json::Value> = BTreeMap::new();

    for rt in &routes_t {
        let items: Vec<&MultiItem> = route_indices[rt].iter().map(|&i| &multi_items[i]).collect();
        let w1_f64 = parent_w1_by_route[rt].as_deref();
        let parent_frob = w1_f64.map(frobenius_norm_f64).unwrap_or(0.0);

        let mut ep_pos_counts: BTreeMap<(String, String), usize> = BTreeMap::new();
        if cfg.ep_norm != EpNorm::None {
            for item in &items {
                if item.prefer.is_some() {
                    *ep_pos_counts.entry(item.episode_key.clone()).or_insert(0) += 1;
                }
            }
        }

        let mut f_rows: Vec<Vec<f64>> = Vec::new();
        let mut r_rows: Vec<Vec<f64>> = Vec::new();
        let mut w_sq_rows: Vec<f64> = Vec::new();
        let mut pass_anchor_rows: Vec<(usize, usize)> = Vec::new();

        let mut pos_count = 0usize;
        let mut anchor_count = 0usize;
        let mut passing_count = 0usize;
        let mut zero_regret_failed_count = 0usize;
        let mut anchor_only_count = 0usize;

        for (idx_it, item) in items.iter().enumerate() {
            let z0_f64: Vec<f64> = item.z0_f32.iter().map(|&v| v as f64).collect();
            if let Some(prefer) = item.prefer {
                pos_count += 1;
                let vp_raw: Vec<f64> = item.vectors[prefer].iter().map(|&v| v as f64).collect();
                let vp_norm = frobenius_norm_f64(&vp_raw).max(1e-12);
                let vp: Vec<f64> = vp_raw.into_iter().map(|v| v / vp_norm).collect();
                let tgt: Vec<f64> = if w1_f64.is_none() {
                    match cfg.target_type {
                        TargetType::VMinusZ0 => {
                            vp.iter().zip(z0_f64.iter()).map(|(&a, &b)| a - b).collect()
                        }
                        TargetType::VMinusVc => {
                            let vc_raw: Vec<f64> = item.vectors[item.parent_choice]
                                .iter()
                                .map(|&v| v as f64)
                                .collect();
                            let vc_norm = frobenius_norm_f64(&vc_raw).max(1e-12);
                            vp.iter()
                                .zip(vc_raw.iter())
                                .map(|(&a, &b)| a - b / vc_norm)
                                .collect()
                        }
                    }
                } else {
                    match cfg.target_type {
                        TargetType::VMinusZ0 => vp
                            .iter()
                            .zip(item.z1_f64.iter())
                            .map(|(&a, &b)| item.s1_f64 * (a - b))
                            .collect(),
                        TargetType::VMinusVc => {
                            let vc_raw: Vec<f64> = item.vectors[item.parent_choice]
                                .iter()
                                .map(|&v| v as f64)
                                .collect();
                            let vc_norm = frobenius_norm_f64(&vc_raw).max(1e-12);
                            vp.iter()
                                .zip(vc_raw.iter())
                                .map(|(&a, &b)| item.s1_f64 * (a - b / vc_norm))
                                .collect()
                        }
                    }
                };
                let mut weight_sq = cfg.w_fail
                    * if cfg.regret_weighted {
                        item.regret.max(0.1)
                    } else {
                        1.0
                    };
                if cfg.ep_norm == EpNorm::SqrtInv {
                    weight_sq /= (ep_pos_counts[&item.episode_key] as f64).sqrt();
                }
                f_rows.push(z0_f64);
                r_rows.push(tgt);
                w_sq_rows.push(weight_sq);
            } else {
                if item.anchor_only {
                    anchor_only_count += 1;
                } else if item.episode_all_correct {
                    passing_count += 1;
                } else {
                    zero_regret_failed_count += 1;
                }
                let should_anchor = item.anchor_only
                    || match eff_anchor_scope {
                        AnchorScope::OkOnly => item.episode_all_correct,
                        AnchorScope::AllNonTarget => true,
                    };
                if cfg.w_ok > 0.0 && should_anchor {
                    let row_idx = f_rows.len();
                    anchor_count += 1;
                    let anchor_tgt: Vec<f64> = match cfg.anchor_target {
                        AnchorTarget::Zero => vec![0.0f64; proj_dim],
                        AnchorTarget::VChosenMinusZ0 => {
                            let vc_raw: Vec<f64> = item.vectors[item.parent_choice]
                                .iter()
                                .map(|&v| v as f64)
                                .collect();
                            let vc_norm = frobenius_norm_f64(&vc_raw).max(1e-12);
                            if w1_f64.is_none() {
                                vc_raw
                                    .iter()
                                    .zip(z0_f64.iter())
                                    .map(|(&a, &b)| a / vc_norm - b)
                                    .collect()
                            } else {
                                vc_raw
                                    .iter()
                                    .zip(item.z1_f64.iter())
                                    .map(|(&a, &b)| item.s1_f64 * (a / vc_norm - b))
                                    .collect()
                            }
                        }
                    };
                    f_rows.push(z0_f64);
                    r_rows.push(anchor_tgt);
                    w_sq_rows.push(cfg.w_ok * item.anchor_weight);
                    if item.episode_all_correct || item.anchor_only {
                        pass_anchor_rows.push((row_idx, idx_it));
                    }
                }
            }
        }

        if pos_count == 0 {
            if w1_f64.is_none() {
                residual_head
                    .a
                    .insert(rt.clone(), vec![0.0f32; eff_rank * proj_dim]);
                residual_head
                    .b
                    .insert(rt.clone(), vec![0.0f32; proj_dim * eff_rank]);
                per_route_fit.insert(
                    rt.clone(),
                    serde_json::json!({
                        "decision_count": items.len(),
                        "pos_regret_count": 0,
                        "anchor_count": anchor_count,
                        "passing_count": passing_count,
                        "zero_regret_failed_count": zero_regret_failed_count,
                        "additive_delta_rank": cfg.additive_delta_rank,
                        "frobenius_norm": 0.0,
                        "total_frobenius_norm": 0.0,
                        "delta_frobenius_norm": 0.0,
                        "parent_frobenius_norm": 0.0,
                        "full_ridge_frobenius_norm": 0.0,
                        "sum_truncation_err": 0.0,
                        "top_singular_value": 0.0,
                        "norm_clipped": false,
                        "delta_norm_clipped": false,
                        "reweight_passes_executed": 0,
                        "reweight_boosted_counts": [],
                        "orth_dw_k": cfg.orth_dw_k,
                        "dw_pair_count": 0,
                        "dw_sv_ratio": serde_json::Value::Null,
                        "dw_max_abs_dot_after": if cfg.orth_dw_k == 1 { serde_json::json!(0.0) } else { serde_json::Value::Null },
                    }),
                );
                continue;
            }

            // Preserve W1 when no positive-regret targets on a route inherited from parent_residual
            let pr = parent_residual.expect("w1_f64 is Some => parent_residual is Some");
            let w1 = w1_f64.unwrap();
            let (a_pad, mut b_pad, full_frob, top_sv, norm_clipped, sum_trunc_err) = if pr.rank
                <= eff_rank
                && cfg.max_frobenius_norm.is_none_or(|mf| parent_frob <= mf)
            {
                let mut a_p = vec![0.0f32; eff_rank * proj_dim];
                let mut b_p = vec![0.0f32; proj_dim * eff_rank];
                let pr_rt = pr.effective_parent_route(rt).unwrap_or(rt);
                let pr_a = &pr.a[pr_rt];
                let pr_b = &pr.b[pr_rt];
                for r in 0..pr.rank {
                    a_p[r * proj_dim..(r + 1) * proj_dim]
                        .copy_from_slice(&pr_a[r * proj_dim..(r + 1) * proj_dim]);
                }
                for d in 0..proj_dim {
                    b_p[d * eff_rank..d * eff_rank + pr.rank]
                        .copy_from_slice(&pr_b[d * pr.rank..(d + 1) * pr.rank]);
                }
                let svd_w1 = svd_thin_f64(w1, proj_dim, proj_dim)?;
                let tsv = svd_w1.s.first().copied().unwrap_or(0.0);
                (a_p, b_p, parent_frob, tsv, false, 0.0)
            } else {
                let tr =
                    truncate_weight_matrix_f64(w1, eff_rank, proj_dim, cfg.max_frobenius_norm, rt)?;
                (
                    tr.a_pad,
                    tr.b_pad,
                    tr.full_frob,
                    tr.top_sv,
                    tr.norm_clipped,
                    tr.trunc_err_f64,
                )
            };

            let mut dw_pair_count = 0usize;
            let mut dw_sv_ratio: Option<f64> = None;
            let mut dw_max_abs_dot_after: Option<f64> = None;
            let b_max_abs = b_pad.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            if cfg.orth_dw_k == 1 && b_max_abs > 0.0 {
                let (u_dw, cnt, ratio) = compute_canonical_u_dw(
                    &items,
                    rt,
                    cfg.v_defer_served.as_deref(),
                    cfg.v_wait_served.as_deref(),
                )?;
                let (b_orth, max_dot) =
                    apply_canonical_orth_dw_k1(&b_pad, &u_dw, proj_dim, eff_rank, rt)?;
                b_pad = b_orth;
                dw_pair_count = cnt;
                dw_sv_ratio = Some(ratio);
                dw_max_abs_dot_after = Some(max_dot);
            } else if cfg.orth_dw_k == 1 {
                dw_max_abs_dot_after = Some(0.0);
            }

            let b_out_64: Vec<f64> = b_pad.iter().map(|&v| v as f64).collect();
            let a_out_64: Vec<f64> = a_pad.iter().map(|&v| v as f64).collect();
            let w_out_64 = matmul_f64(&b_out_64, &a_out_64, proj_dim, eff_rank, proj_dim);
            let actual_frob = frobenius_norm_f64(&w_out_64);
            let delta_frob = w_out_64
                .iter()
                .zip(w1.iter())
                .map(|(&a, &b)| (a - b) * (a - b))
                .sum::<f64>()
                .sqrt();

            residual_head.a.insert(rt.clone(), a_pad);
            residual_head.b.insert(rt.clone(), b_pad);
            per_route_fit.insert(
                rt.clone(),
                serde_json::json!({
                    "decision_count": items.len(),
                    "pos_regret_count": 0,
                    "anchor_count": anchor_count,
                    "passing_count": passing_count,
                    "zero_regret_failed_count": zero_regret_failed_count,
                    "additive_delta_rank": cfg.additive_delta_rank,
                    "frobenius_norm": actual_frob,
                    "total_frobenius_norm": actual_frob,
                    "delta_frobenius_norm": delta_frob,
                    "parent_frobenius_norm": parent_frob,
                    "full_ridge_frobenius_norm": full_frob,
                    "sum_truncation_err": sum_trunc_err,
                    "top_singular_value": top_sv,
                    "norm_clipped": norm_clipped,
                    "delta_norm_clipped": false,
                    "reweight_passes_executed": 0,
                    "reweight_boosted_counts": [],
                    "orth_dw_k": cfg.orth_dw_k,
                    "dw_pair_count": dw_pair_count,
                    "dw_sv_ratio": dw_sv_ratio,
                    "dw_max_abs_dot_after": dw_max_abs_dot_after,
                }),
            );
            continue;
        }

        // Pass 1 closed-form Cholesky ridge + truncated SVD
        let mut w_cur = w_sq_rows;
        let mut sol = solve_route_factors(
            &f_rows,
            &r_rows,
            &w_cur,
            cfg.ridge_lambda,
            cfg.alpha,
            eff_rank,
            proj_dim,
            cfg.max_frobenius_norm,
            cfg.max_delta_frobenius_norm,
            cfg.additive_delta_rank,
            rt,
            w1_f64,
        )?;
        let mut passes_executed = 1usize;
        let mut reweight_boosted_counts: Vec<usize> = Vec::new();

        // IRLS reweighting passes (e.g. 3-pass IRLS when reweight_passes == 3)
        if cfg.reweight_passes > 1 {
            for _pass_idx in 1..cfg.reweight_passes {
                let mut boosted = 0usize;
                for &(row_idx, item_idx) in &pass_anchor_rows {
                    let item = items[item_idx];
                    // Compute z_new = normalize(z0 + B_pad @ (A_pad @ z0)) in f32
                    let mut tmp = vec![0.0f32; eff_rank];
                    for (r, tmp_r) in tmp.iter_mut().enumerate() {
                        let row = &sol.a_pad[r * proj_dim..(r + 1) * proj_dim];
                        let mut acc = 0.0f32;
                        for (&aij, &zj) in row.iter().zip(item.z0_f32.iter()) {
                            acc += aij * zj;
                        }
                        *tmp_r = acc;
                    }
                    let mut y = vec![0.0f32; proj_dim];
                    for (d, yd) in y.iter_mut().enumerate() {
                        let row = &sol.b_pad[d * eff_rank..(d + 1) * eff_rank];
                        let mut acc = 0.0f32;
                        for (&bdr, &tr) in row.iter().zip(tmp.iter()) {
                            acc += bdr * tr;
                        }
                        *yd = item.z0_f32[d] + acc;
                    }
                    let norm = y.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-12);
                    for yd in &mut y {
                        *yd /= norm;
                    }
                    let scores = score_vectors_f32(&item.vectors, &y);
                    let p_choice = item.parent_choice;
                    let pred = argmax_f32(&scores);
                    let margin_p = if scores.len() >= 2 {
                        let p_score = scores[p_choice] as f64;
                        let other_max = scores
                            .iter()
                            .enumerate()
                            .filter(|&(i, _)| i != p_choice)
                            .map(|(_, &s)| s as f64)
                            .fold(f64::NEG_INFINITY, f64::max);
                        p_score - other_max
                    } else {
                        f64::INFINITY
                    };
                    if pred != p_choice || margin_p < cfg.reweight_margin_floor {
                        w_cur[row_idx] *= cfg.reweight_boost;
                        boosted += 1;
                    }
                }
                reweight_boosted_counts.push(boosted);
                if boosted == 0 {
                    break;
                }
                sol = solve_route_factors(
                    &f_rows,
                    &r_rows,
                    &w_cur,
                    cfg.ridge_lambda,
                    cfg.alpha,
                    eff_rank,
                    proj_dim,
                    cfg.max_frobenius_norm,
                    cfg.max_delta_frobenius_norm,
                    cfg.additive_delta_rank,
                    rt,
                    w1_f64,
                )?;
                passes_executed += 1;
            }
        }

        let mut dw_pair_count = 0usize;
        let mut dw_sv_ratio: Option<f64> = None;
        let mut dw_max_abs_dot_after: Option<f64> = None;
        if cfg.orth_dw_k == 1 {
            let (u_dw, cnt, ratio) = compute_canonical_u_dw(
                &items,
                rt,
                cfg.v_defer_served.as_deref(),
                cfg.v_wait_served.as_deref(),
            )?;
            let (b_orth, max_dot) =
                apply_canonical_orth_dw_k1(&sol.b_pad, &u_dw, proj_dim, eff_rank, rt)?;
            sol.b_pad = b_orth;
            dw_pair_count = cnt;
            dw_sv_ratio = Some(ratio);
            dw_max_abs_dot_after = Some(max_dot);
        }

        let b_out_64: Vec<f64> = sol.b_pad.iter().map(|&v| v as f64).collect();
        let a_out_64: Vec<f64> = sol.a_pad.iter().map(|&v| v as f64).collect();
        let w_out_64 = matmul_f64(&b_out_64, &a_out_64, proj_dim, eff_rank, proj_dim);
        let actual_frob = frobenius_norm_f64(&w_out_64);
        let delta_frob = match w1_f64 {
            Some(w1) => w_out_64
                .iter()
                .zip(w1.iter())
                .map(|(&a, &b)| (a - b) * (a - b))
                .sum::<f64>()
                .sqrt(),
            None => actual_frob,
        };

        residual_head.a.insert(rt.clone(), sol.a_pad);
        residual_head.b.insert(rt.clone(), sol.b_pad);
        per_route_fit.insert(
            rt.clone(),
            serde_json::json!({
                "decision_count": items.len(),
                "pos_regret_count": pos_count,
                "anchor_count": anchor_count,
                "passing_count": passing_count,
                "zero_regret_failed_count": zero_regret_failed_count,
                "additive_delta_rank": cfg.additive_delta_rank,
                "frobenius_norm": actual_frob,
                "total_frobenius_norm": actual_frob,
                "delta_frobenius_norm": delta_frob,
                "parent_frobenius_norm": parent_frob,
                "full_ridge_frobenius_norm": sol.full_frob,
                "sum_truncation_err": sol.sum_trunc_err,
                "top_singular_value": sol.top_sv,
                "norm_clipped": sol.norm_clipped,
                "delta_norm_clipped": sol.delta_norm_clipped,
                "reweight_passes_executed": passes_executed,
                "reweight_boosted_counts": reweight_boosted_counts,
                "orth_dw_k": cfg.orth_dw_k,
                "dw_pair_count": dw_pair_count,
                "dw_sv_ratio": dw_sv_ratio,
                "dw_max_abs_dot_after": dw_max_abs_dot_after,
            }),
        );
        if anchor_only_count > 0
            && let Some(serde_json::Value::Object(fit)) = per_route_fit.get_mut(rt)
        {
            fit.insert(
                "anchor_only_count".to_string(),
                serde_json::json!(anchor_only_count),
            );
        }
    }

    // Verify exact 0.0 solo drift in both f32 and f64 on every solo decision
    let mut solo_drift_max_f32 = 0.0f64;
    let mut solo_drift_max_f64 = 0.0f64;
    if !solo_feats.is_empty() {
        let z0_solo_f32 = parent_head.project_batch_f32(&solo_feats)?;
        for ((s_key, s_rec), z_before) in solo_records.iter().zip(z0_solo_f32.iter()) {
            let s_route = decision_route_for_mode(s_rec, actor_lookup, cfg.routing_mode);
            if s_route.is_some() {
                return Err(CompilerError::refused(format!(
                    "residual_compiler: solo decision {s_key:?} mapped to non-None route {s_route:?}"
                )));
            }
            let z_after = residual_head.forward_f32(z_before, s_route.as_deref())?;
            if z_before != &z_after {
                return Err(CompilerError::refused(format!(
                    "residual_compiler: non-zero solo drift detected on {s_key:?}"
                )));
            }
            for (&a, &b) in z_after.iter().zip(z_before.iter()) {
                solo_drift_max_f32 = solo_drift_max_f32.max((a - b).abs() as f64);
                solo_drift_max_f64 = solo_drift_max_f64.max(((a as f64) - (b as f64)).abs());
            }
        }
    }

    // Verify untouched routes (None and excluded valid routes) are exact bit-for-bit no-ops
    let probe_val = 1.0f32 / (proj_dim as f32).sqrt();
    let z_probe = vec![probe_val; proj_dim];
    if residual_head.forward_f32(&z_probe, None)? != z_probe {
        return Err(CompilerError::refused(
            "residual_compiler: ResidualHead modified route=None probe",
        ));
    }
    let active_set: BTreeSet<&str> = routes_t.iter().map(String::as_str).collect();
    for &valid_rt in &VALID_CONTEXT_ROUTES {
        if !active_set.contains(valid_rt)
            && residual_head.forward_f32(&z_probe, Some(valid_rt))? != z_probe
        {
            return Err(CompilerError::refused(format!(
                "residual_compiler: ResidualHead modified excluded route {valid_rt:?}"
            )));
        }
    }

    // Evaluate compiled ResidualHead in float32 across each active route for compilation receipt
    let mut per_route_stats = serde_json::Map::new();
    let mut tot_decisions = 0usize;
    let mut tot_pos = 0usize;
    let mut tot_anchors = 0usize;
    let mut tot_flips = 0usize;
    let mut tot_net_cf = 0.0f64;
    let mut tot_cf_imp = 0usize;
    let mut tot_cf_hurt = 0usize;
    let mut tot_hits = 0usize;
    let mut tot_ok_flips = 0usize;
    let mut tot_complete_breaks = 0usize;
    let mut tot_frob_sq = 0.0f64;
    let mut tot_delta_frob_sq = 0.0f64;
    let mut max_sum_trunc_err = 0.0f64;
    let mut tot_dw_pair_count = 0usize;
    let mut dw_sv_ratios: Vec<f64> = Vec::new();
    let mut dw_dots: Vec<f64> = Vec::new();

    for rt in &routes_t {
        let items: Vec<&MultiItem> = route_indices[rt].iter().map(|&i| &multi_items[i]).collect();
        let mut flips = 0usize;
        let mut net_cf = 0.0f64;
        let mut cf_imp = 0usize;
        let mut cf_hurt = 0usize;
        let mut hits = 0usize;
        let mut ok_flips = 0usize;
        let mut complete_breaks = 0usize;

        for item in &items {
            let z_new = residual_head.forward_f32(&item.z0_f32, Some(rt))?;
            let scores = score_vectors_f32(&item.vectors, &z_new);
            let pred = argmax_f32(&scores);
            let p_choice = item.parent_choice;
            let flipped = pred != p_choice;
            if flipped {
                flips += 1;
            }
            if item.episode_all_correct && flipped {
                ok_flips += 1;
                if item.parent_kind == "complete" {
                    complete_breaks += 1;
                }
            }
            if item.prefer == Some(pred) {
                hits += 1;
            }
            if let Some(ref cfs) = item.cf_scores {
                let delta = cfs[pred] - cfs[p_choice];
                net_cf += delta;
                if flipped {
                    if delta > 1e-9 {
                        cf_imp += 1;
                    } else if delta < -1e-9 {
                        cf_hurt += 1;
                    }
                }
            }
        }

        let mut rt_obj = per_route_fit[rt].as_object().cloned().unwrap_or_default();
        rt_obj.insert("train_flips".into(), serde_json::json!(flips));
        rt_obj.insert("train_net_cf".into(), serde_json::json!(net_cf));
        rt_obj.insert("train_cf_improved".into(), serde_json::json!(cf_imp));
        rt_obj.insert("train_cf_hurt".into(), serde_json::json!(cf_hurt));
        rt_obj.insert("train_hits".into(), serde_json::json!(hits));
        rt_obj.insert("train_ok_flips".into(), serde_json::json!(ok_flips));
        rt_obj.insert(
            "train_complete_breaks".into(),
            serde_json::json!(complete_breaks),
        );

        let dec_n = rt_obj["decision_count"].as_u64().unwrap_or(0) as usize;
        let pos_n = rt_obj["pos_regret_count"].as_u64().unwrap_or(0) as usize;
        let anc_n = rt_obj["anchor_count"].as_u64().unwrap_or(0) as usize;
        let frob = rt_obj["frobenius_norm"].as_f64().unwrap_or(0.0);
        let dfrob = rt_obj["delta_frobenius_norm"].as_f64().unwrap_or(0.0);
        let ste = rt_obj["sum_truncation_err"].as_f64().unwrap_or(0.0);
        let dpc = rt_obj["dw_pair_count"].as_u64().unwrap_or(0) as usize;
        if let Some(r) = rt_obj["dw_sv_ratio"].as_f64() {
            dw_sv_ratios.push(r);
        }
        if let Some(d) = rt_obj["dw_max_abs_dot_after"].as_f64() {
            dw_dots.push(d);
        }

        tot_decisions += dec_n;
        tot_pos += pos_n;
        tot_anchors += anc_n;
        tot_flips += flips;
        tot_net_cf += net_cf;
        tot_cf_imp += cf_imp;
        tot_cf_hurt += cf_hurt;
        tot_hits += hits;
        tot_ok_flips += ok_flips;
        tot_complete_breaks += complete_breaks;
        tot_frob_sq += frob * frob;
        tot_delta_frob_sq += dfrob * dfrob;
        max_sum_trunc_err = max_sum_trunc_err.max(ste);
        tot_dw_pair_count += dpc;

        per_route_stats.insert(rt.clone(), serde_json::Value::Object(rt_obj));
    }

    let mut res_sha = residual_state_sha256(&residual_head)?;
    let total_frob = tot_frob_sq.sqrt();
    let delta_frob = tot_delta_frob_sq.sqrt();
    let max_dw_sv_ratio = dw_sv_ratios.into_iter().reduce(f64::max);
    let max_dw_dot = dw_dots.into_iter().reduce(f64::max);

    let mut rcpt = serde_json::Map::new();
    rcpt.insert("schema".into(), serde_json::json!(RESIDUAL_COMPILER_SCHEMA));
    rcpt.insert("format".into(), serde_json::json!(CONTEXT_RESIDUAL_FORMAT));
    rcpt.insert("optimizer_updates".into(), serde_json::json!(0));
    rcpt.insert("teacher_calls".into(), serde_json::json!(0));
    rcpt.insert("generation".into(), serde_json::json!(generation));
    rcpt.insert(
        "parent_residual_sha256".into(),
        serde_json::json!(eff_parent_res_sha),
    );
    rcpt.insert("dim".into(), serde_json::json!(proj_dim));
    rcpt.insert("routes".into(), serde_json::json!(routes_t));
    rcpt.insert("rank".into(), serde_json::json!(eff_rank));
    rcpt.insert(
        "additive_delta_rank".into(),
        serde_json::json!(cfg.additive_delta_rank),
    );
    rcpt.insert("seed".into(), serde_json::json!(cfg.seed));
    rcpt.insert("alpha".into(), serde_json::json!(cfg.alpha));
    rcpt.insert("w_ok".into(), serde_json::json!(cfg.w_ok));
    rcpt.insert("w_fail".into(), serde_json::json!(cfg.w_fail));
    rcpt.insert("ridge_lambda".into(), serde_json::json!(cfg.ridge_lambda));
    rcpt.insert(
        "max_frobenius_norm".into(),
        serde_json::json!(cfg.max_frobenius_norm),
    );
    rcpt.insert(
        "max_delta_frobenius_norm".into(),
        serde_json::json!(cfg.max_delta_frobenius_norm),
    );
    rcpt.insert(
        "target_source".into(),
        serde_json::json!(cfg.target_source.as_str()),
    );
    rcpt.insert(
        "target_type".into(),
        serde_json::json!(cfg.target_type.as_str()),
    );
    rcpt.insert(
        "anchor_target".into(),
        serde_json::json!(cfg.anchor_target.as_str()),
    );
    rcpt.insert(
        "anchor_scope".into(),
        serde_json::json!(eff_anchor_scope.as_str()),
    );
    rcpt.insert(
        "binary_target_mode".into(),
        serde_json::json!(eff_binary_mode.as_str()),
    );
    rcpt.insert("mc_dp_thresh".into(), serde_json::json!(cfg.mc_dp_thresh));
    rcpt.insert(
        "pure_binary_env_verifier".into(),
        serde_json::json!(is_pure_binary),
    );
    if is_pure_binary {
        rcpt.insert("rules_choice_calls".into(), serde_json::json!(0));
        rcpt.insert("plan_exec_weights_used".into(), serde_json::json!(0));
    }
    rcpt.insert(
        "include_helper_terminal_complete".into(),
        serde_json::json!(cfg.include_helper_terminal_complete),
    );
    rcpt.insert(
        "regret_weighted".into(),
        serde_json::json!(cfg.regret_weighted),
    );
    rcpt.insert("ep_norm".into(), serde_json::json!(cfg.ep_norm.as_str()));
    rcpt.insert(
        "reweight_passes".into(),
        serde_json::json!(cfg.reweight_passes),
    );
    rcpt.insert(
        "reweight_margin_floor".into(),
        serde_json::json!(cfg.reweight_margin_floor),
    );
    rcpt.insert(
        "reweight_boost".into(),
        serde_json::json!(cfg.reweight_boost),
    );
    rcpt.insert("orth_dw_k".into(), serde_json::json!(cfg.orth_dw_k));
    rcpt.insert("dw_pair_count".into(), serde_json::json!(tot_dw_pair_count));
    rcpt.insert("dw_sv_ratio".into(), serde_json::json!(max_dw_sv_ratio));
    rcpt.insert("dw_max_abs_dot_after".into(), serde_json::json!(max_dw_dot));
    rcpt.insert("total_frobenius_norm".into(), serde_json::json!(total_frob));
    rcpt.insert("delta_frobenius_norm".into(), serde_json::json!(delta_frob));
    rcpt.insert(
        "sum_truncation_err".into(),
        serde_json::json!(max_sum_trunc_err),
    );
    rcpt.insert(
        "per_route_stats".into(),
        serde_json::Value::Object(per_route_stats),
    );
    rcpt.insert(
        "totals".into(),
        serde_json::json!({
            "decision_count": tot_decisions,
            "pos_regret_count": tot_pos,
            "anchor_count": tot_anchors,
            "frobenius_norm": total_frob,
            "total_frobenius_norm": total_frob,
            "delta_frobenius_norm": delta_frob,
            "sum_truncation_err": max_sum_trunc_err,
            "train_flips": tot_flips,
            "train_net_cf": tot_net_cf,
            "train_cf_improved": tot_cf_imp,
            "train_cf_hurt": tot_cf_hurt,
            "train_hits": tot_hits,
            "train_ok_flips": tot_ok_flips,
            "train_complete_breaks": tot_complete_breaks,
        }),
    );
    rcpt.insert(
        "solo_verified_count".into(),
        serde_json::json!(solo_feats.len()),
    );
    rcpt.insert(
        "solo_drift_max_f64".into(),
        serde_json::json!(solo_drift_max_f64),
    );
    rcpt.insert(
        "solo_drift_max_f32".into(),
        serde_json::json!(solo_drift_max_f32),
    );
    rcpt.insert("structural_solo_invariance".into(), serde_json::json!(true));
    rcpt.insert("residual_sha256".into(), serde_json::json!(res_sha));
    rcpt.insert(
        "parent_projection_sha256".into(),
        serde_json::json!(eff_parent_sha),
    );
    rcpt.insert(
        "action_head_sha256".into(),
        serde_json::json!(eff_action_head_sha),
    );
    rcpt.insert(
        "prior_multi_captures".into(),
        serde_json::Value::Array(prior_provenance),
    );
    rcpt.insert(
        "config".into(),
        serde_json::to_value(residual_head.config())?,
    );
    if cfg.associative_residual.enabled {
        rcpt.insert(
            "associative_residual".into(),
            serde_json::to_value(&cfg.associative_residual)?,
        );
    }

    let mut receipt = sort_json_value(&serde_json::Value::Object(rcpt));
    let mut weights_path = None;
    let mut meta_path = None;
    if let Some(ref dst) = cfg.out_dir {
        let saved = save_compiled_residual(dst, &residual_head, Some(&receipt))?;
        res_sha = saved.residual_sha256.clone();
        if let Some(obj) = receipt.as_object_mut() {
            obj.insert("residual_sha256".into(), serde_json::json!(res_sha));
        }
        weights_path = Some(saved.weights_path);
        meta_path = Some(saved.meta_path);
    }

    Ok(CompileOutput {
        head: residual_head,
        receipt,
        residual_sha256: res_sha,
        weights_path,
        meta_path,
    })
}
