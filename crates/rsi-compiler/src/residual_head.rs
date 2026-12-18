//! Role-routed low-rank `ResidualHead`, route classification (`context_route`, `decision_route`),
//! `.safetensors` + `context_residual.json` persistence with SHA-256 verification, and
//! default-off opt-in FP32 delta-rule associative residual (`#163`) wiring.

use crate::associative::{
    DeltaRuleAssociativeConfig, DeltaRuleAssociativeState, SurpriseGatedSidecarConfig,
    compute_top2_margin,
};
use crate::error::{CompilerError, Result};
use crate::safetensors::{
    SafeTensorsFile, TensorData, canonical_json_bytes, sha256_bytes, sha256_file,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

pub const CONTEXT_RESIDUAL_FORMAT: &str = "rwkv-clm-context-residual/1";
pub const RESIDUAL_COMPILER_SCHEMA: &str = "rwkv-clm-role-residual-compiler/1";
pub const RESIDUAL_WEIGHTS_FILE: &str = "context_residual.safetensors";
pub const RESIDUAL_META_FILE: &str = "context_residual.json";
pub const VALID_CONTEXT_ROUTES: [&str; 3] = ["coordinator", "helper", "multi_root"];
/// Observable phase-routed `obs_4phase` route names (`#181`, strictly default-off).
pub const OBS_4PHASE_ROUTES: [&str; 4] = [
    "multi_root_init",
    "multi_root_in_flight",
    "multi_root_partial_known",
    "multi_root_ready",
];
pub const DEFAULT_SEED: u64 = 20_261_002;
pub const DEFAULT_RANK: usize = 8;

/// Routing mode for `ResidualHead` (`RoleOnly` default; `Obs4Phase` strictly default-off `#181`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResidualRoutingMode {
    #[default]
    RoleOnly,
    Obs4Phase,
}

/// Validate route list matching Python `_validate_routes` (standard `RoleOnly` mode).
pub fn validate_routes<S: AsRef<str>>(routes: &[S]) -> Result<Vec<String>> {
    validate_routes_for_mode(routes, ResidualRoutingMode::RoleOnly)
}

/// Validate route list under the given `ResidualRoutingMode`.
pub fn validate_routes_for_mode<S: AsRef<str>>(
    routes: &[S],
    mode: ResidualRoutingMode,
) -> Result<Vec<String>> {
    if routes.is_empty() {
        return Err(CompilerError::refused(
            "residual_compiler: routes must be a non-empty sequence",
        ));
    }
    let mut out = Vec::with_capacity(routes.len());
    let mut seen = BTreeSet::new();
    for r in routes {
        let s = r.as_ref().to_string();
        if !seen.insert(s.clone()) {
            return Err(CompilerError::refused(format!(
                "residual_compiler: duplicate route in {s:?}"
            )));
        }
        let valid = VALID_CONTEXT_ROUTES.contains(&s.as_str())
            || (mode == ResidualRoutingMode::Obs4Phase && OBS_4PHASE_ROUTES.contains(&s.as_str()));
        if !valid {
            return Err(CompilerError::refused(format!(
                "residual_compiler: invalid route {s:?} for mode {mode:?}; allowed={VALID_CONTEXT_ROUTES:?}"
            )));
        }
        out.push(s);
    }
    Ok(out)
}

/// Classify a `multi_root` decision into one of 4 strictly observable phases (`obs_4phase`, `#181`)
/// using ONLY visible `packet.facts` and `packet.evidence` (ZERO hidden state):
/// - `"multi_root_ready"`: `task.ready == "true"`
/// - `"multi_root_partial_known"`: at least one `fact.*` is `known`/`known_unfetched` or `evidence` is non-empty
/// - `"multi_root_in_flight"`: at least one `fact.*` is `waiting_remote`/`searching_local`/`fetching`
/// - `"multi_root_init"`: initial step (`step == 0`, all facts still `missing`, no evidence yet)
pub fn classify_multi_root_obs_phase(packet: &serde_json::Value) -> &'static str {
    let facts = packet
        .get("facts")
        .and_then(|v| v.as_array())
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let mut ready = false;
    let mut has_known = false;
    let mut has_in_flight = false;
    for f in facts {
        let key = f.get("key").and_then(|v| v.as_str()).unwrap_or("");
        let val = f.get("value").and_then(|v| v.as_str()).unwrap_or("");
        if key == "task.ready" && val == "true" {
            ready = true;
        } else if key.starts_with("fact.") {
            match val {
                "known" | "known_unfetched" => has_known = true,
                "waiting_remote" | "searching_local" | "fetching" => has_in_flight = true,
                _ => {}
            }
        }
    }
    if ready {
        return "multi_root_ready";
    }
    let has_evidence = packet
        .get("evidence")
        .and_then(|v| v.as_array())
        .is_some_and(|a| !a.is_empty());
    if has_known || has_evidence {
        "multi_root_partial_known"
    } else if has_in_flight {
        "multi_root_in_flight"
    } else {
        "multi_root_init"
    }
}

/// Mode-aware `context_route`:
/// - `RoleOnly`: bit-for-bit identical to `context_route`.
/// - `Obs4Phase`: solo ALWAYS returns `None` (`solo_drift == 0.0`); `multi_root` refines into
///   `OBS_4PHASE_ROUTES` based strictly on observable `packet` facts/evidence.
pub fn context_route_for_mode(
    view: Option<&serde_json::Value>,
    packet: &serde_json::Value,
    mode: ResidualRoutingMode,
) -> Option<String> {
    let base = context_route(view, packet)?;
    match mode {
        ResidualRoutingMode::RoleOnly => Some(base),
        ResidualRoutingMode::Obs4Phase => {
            if base == "multi_root" {
                Some(classify_multi_root_obs_phase(packet).to_string())
            } else {
                Some(base)
            }
        }
    }
}

/// Mode-aware `decision_route`:
/// - `RoleOnly`: bit-for-bit identical to `decision_route`.
/// - `Obs4Phase`: solo (`condition != "multi"` or `team_size <= 1`) ALWAYS returns `None`.
pub fn decision_route_for_mode(
    rec: &serde_json::Value,
    actor_lookup: Option<&BTreeMap<(String, String), String>>,
    mode: ResidualRoutingMode,
) -> Option<String> {
    let base = decision_route(rec, actor_lookup)?;
    match mode {
        ResidualRoutingMode::RoleOnly => Some(base),
        ResidualRoutingMode::Obs4Phase => {
            if base == "multi_root" {
                let packet = rec.get("packet")?;
                Some(classify_multi_root_obs_phase(packet).to_string())
            } else {
                Some(base)
            }
        }
    }
}

/// Exact port of `context_residual.context_route(view, packet)`.
pub fn context_route(
    view: Option<&serde_json::Value>,
    packet: &serde_json::Value,
) -> Option<String> {
    let view_obj = view?.as_object()?;
    let peers = view_obj.get("peers")?;
    let has_peers = match peers {
        serde_json::Value::Array(arr) => !arr.is_empty(),
        serde_json::Value::Object(map) => !map.is_empty(),
        serde_json::Value::Bool(b) => *b,
        _ => false,
    };
    if !has_peers {
        return None;
    }
    let facts = packet.get("facts").and_then(|v| v.as_array())?;
    let origin = facts.iter().find_map(|f| {
        if f.get("key").and_then(|k| k.as_str()) == Some("task.origin") {
            f.get("value").and_then(|v| v.as_str())
        } else {
            None
        }
    })?;
    if !matches!(origin, "root" | "delegated" | "lookup" | "correction") {
        return None;
    }
    let actor = view_obj.get("actor").and_then(|v| v.as_str());
    if actor == Some("coordinator") {
        return Some("coordinator".to_string());
    }
    if actor != Some("worker") {
        return None;
    }
    Some(if origin == "root" {
        "multi_root".to_string()
    } else {
        "helper".to_string()
    })
}

/// Exact port of `residual_compiler.decision_route(rec, actor_lookup=...)`.
///
/// Guarantees:
/// - Solo (`condition != "multi"` or `team_size <= 1`) ALWAYS returns `None`.
/// - Delegates directly to `context_route(view, packet)`.
pub fn decision_route(
    rec: &serde_json::Value,
    actor_lookup: Option<&BTreeMap<(String, String), String>>,
) -> Option<String> {
    let obj = rec.as_object()?;
    if obj.get("condition").and_then(|v| v.as_str()) != Some("multi") {
        return None;
    }
    if let Some(ts) = obj.get("team_size")
        && !ts.is_null()
    {
        let n = ts.as_i64()?;
        if n <= 1 {
            return None;
        }
    }
    let packet = obj.get("packet")?;
    if !packet.is_object() {
        return None;
    }
    if let Some(raw_view) = obj.get("view")
        && raw_view.is_object()
    {
        return context_route(Some(raw_view), packet);
    }
    let mut actor = obj
        .get("actor")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);
    if actor.is_none()
        && let Some(lookup) = actor_lookup
    {
        let uid = obj
            .get("episode_uid")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        let agent = obj
            .get("agent")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        actor = lookup.get(&(uid, agent)).cloned();
    }
    let actor_str = actor.unwrap_or_else(|| "worker".to_string());
    let synth_view = serde_json::json!({
        "actor": actor_str,
        "peers": [{"agent": "__peer__"}],
    });
    context_route(Some(&synth_view), packet)
}

/// Configuration block matching `ResidualHead.config()` in Python.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResidualHeadConfig {
    pub format: String,
    pub dim: usize,
    pub rank: usize,
    pub seed: u64,
    pub routes: Vec<String>,
}

/// Role-routed low-rank residual head: `z' = normalize(z + B_r (A_r z))`.
#[derive(Debug, Clone, PartialEq)]
pub struct ResidualHead {
    pub dim: usize,
    pub rank: usize,
    pub seed: u64,
    pub routes: Vec<String>,
    /// Route -> `A_r` row-major `[rank, dim]`.
    pub a: BTreeMap<String, Vec<f32>>,
    /// Route -> `B_r` row-major `[dim, rank]`.
    pub b: BTreeMap<String, Vec<f32>>,
    /// Default-off opt-in FP32 erase-before-write delta-rule associative residual (`#163`).
    pub associative_residual: DeltaRuleAssociativeConfig,
    /// Default-off routing mode (`RoleOnly` default; `Obs4Phase` strictly default-off `#181`).
    pub routing_mode: ResidualRoutingMode,
    /// Default-off surprise/margin-gated anchored sidecar (`#181`, zero-initialized gate).
    pub surprise_sidecar: SurpriseGatedSidecarConfig,
}

impl ResidualHead {
    /// Allocate a zero-initialized `ResidualHead` for the validated routes (`RoleOnly` mode).
    pub fn zeros(dim: usize, rank: usize, seed: u64, routes: &[String]) -> Result<Self> {
        Self::zeros_for_mode(dim, rank, seed, routes, ResidualRoutingMode::RoleOnly)
    }

    /// Allocate a zero-initialized `ResidualHead` under the specified [`ResidualRoutingMode`].
    pub fn zeros_for_mode(
        dim: usize,
        rank: usize,
        seed: u64,
        routes: &[String],
        routing_mode: ResidualRoutingMode,
    ) -> Result<Self> {
        if dim == 0 || rank == 0 {
            return Err(CompilerError::refused(format!(
                "invalid residual dimensions dim={dim} rank={rank}"
            )));
        }
        let validated = validate_routes_for_mode(routes, routing_mode)?;
        let mut a = BTreeMap::new();
        let mut b = BTreeMap::new();
        for rt in &validated {
            a.insert(rt.clone(), vec![0.0f32; rank * dim]);
            b.insert(rt.clone(), vec![0.0f32; dim * rank]);
        }
        Ok(Self {
            dim,
            rank,
            seed,
            routes: validated,
            a,
            b,
            associative_residual: DeltaRuleAssociativeConfig::default(),
            routing_mode,
            surprise_sidecar: SurpriseGatedSidecarConfig::default(),
        })
    }

    /// Resolve a requested route against `self.routes`, falling back from `multi_root_*`
    /// (`obs_4phase`) to `"multi_root"` when stacking on top of a `RoleOnly` parent head.
    pub fn effective_parent_route<'a>(&self, route: &'a str) -> Option<&'a str> {
        if self.a.contains_key(route) {
            Some(route)
        } else if route.starts_with("multi_root_") && self.a.contains_key("multi_root") {
            Some("multi_root")
        } else {
            None
        }
    }

    /// Dense float64 weight matrix resolving `obs_4phase` sub-routes to `"multi_root"` if needed.
    pub fn dense_route_weight_for_mode_f64(&self, route: &str) -> Option<Vec<f64>> {
        let eff = self.effective_parent_route(route)?;
        self.dense_route_weight_f64(eff)
    }

    pub fn config(&self) -> ResidualHeadConfig {
        ResidualHeadConfig {
            format: CONTEXT_RESIDUAL_FORMAT.to_string(),
            dim: self.dim,
            rank: self.rank,
            seed: self.seed,
            routes: self.routes.clone(),
        }
    }

    /// Standard `ResidualHead.forward(z, route)` in `f32`:
    /// - If `route` is `None` or not in `self.routes`: returns exact bit-for-bit copy of `z` (`0.0` drift).
    /// - Otherwise: `normalize(z + B_r (A_r z))` with `norm.max(1e-12)`.
    pub fn forward_f32(&self, z: &[f32], route: Option<&str>) -> Result<Vec<f32>> {
        if z.len() != self.dim {
            return Err(CompilerError::refused(format!(
                "ResidualHead.forward_f32: input len {} != dim {}",
                z.len(),
                self.dim
            )));
        }
        let Some(rt) = route else {
            return Ok(z.to_vec());
        };
        let (Some(a_mat), Some(b_mat)) = (self.a.get(rt), self.b.get(rt)) else {
            return Ok(z.to_vec());
        };
        // tmp = A_r @ z  ([rank])
        let mut tmp = vec![0.0f32; self.rank];
        for (r, tmp_r) in tmp.iter_mut().enumerate() {
            let row = &a_mat[r * self.dim..(r + 1) * self.dim];
            let mut acc = 0.0f32;
            for (&aij, &zj) in row.iter().zip(z.iter()) {
                acc += aij * zj;
            }
            *tmp_r = acc;
        }
        // y = z + B_r @ tmp  ([dim])
        let mut y = vec![0.0f32; self.dim];
        for (d, y_d) in y.iter_mut().enumerate() {
            let row = &b_mat[d * self.rank..(d + 1) * self.rank];
            let mut acc = 0.0f32;
            for (&bdr, &tr) in row.iter().zip(tmp.iter()) {
                acc += bdr * tr;
            }
            *y_d = z[d] + acc;
        }
        let norm = y.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-12);
        Ok(y.into_iter().map(|v| v / norm).collect())
    }

    /// Forward pass with optional FP32 erase-before-write delta-rule associative residual (`#163`).
    ///
    /// - When `self.associative_residual.enabled == false` (default): ignores `state` and returns
    ///   exact bit-for-bit identical output to `forward_f32(z, route)`.
    /// - When `route` is `None` or not in `self.routes` (solo / excluded route): ALWAYS returns
    ///   exact bit-for-bit copy of `z` (`solo_drift == 0.0`) and never mutates `state`.
    /// - When `self.associative_residual.enabled == true` and `route` is active:
    ///   - If `commit == false`: frozen snapshot read `u^T S` (never mutates `state`).
    ///   - If `commit == true`: updates `S <- gamma * S + u * (v - u^T (gamma * S))^T` using
    ///     `associative_value` and reads the resulting associative vector.
    ///   - Combines `y = z + B_r (A_r z) + alpha * r_assoc` and L2-normalizes.
    pub fn forward_with_associative_f32(
        &self,
        z: &[f32],
        route: Option<&str>,
        state: Option<&mut DeltaRuleAssociativeState>,
        associative_value: Option<&[f32]>,
        commit: bool,
    ) -> Result<Vec<f32>> {
        if !self.associative_residual.enabled {
            return self.forward_f32(z, route);
        }
        self.associative_residual.validate()?;
        if z.len() != self.dim {
            return Err(CompilerError::refused(format!(
                "ResidualHead.forward_with_associative_f32: input len {} != dim {}",
                z.len(),
                self.dim
            )));
        }
        let Some(rt) = route else {
            return Ok(z.to_vec());
        };
        let (Some(a_mat), Some(b_mat)) = (self.a.get(rt), self.b.get(rt)) else {
            return Ok(z.to_vec());
        };

        let mut tmp = vec![0.0f32; self.rank];
        for (r, tmp_r) in tmp.iter_mut().enumerate() {
            let row = &a_mat[r * self.dim..(r + 1) * self.dim];
            let mut acc = 0.0f32;
            for (&aij, &zj) in row.iter().zip(z.iter()) {
                acc += aij * zj;
            }
            *tmp_r = acc;
        }
        let mut y = vec![0.0f32; self.dim];
        for (d, y_d) in y.iter_mut().enumerate() {
            let row = &b_mat[d * self.rank..(d + 1) * self.rank];
            let mut acc = 0.0f32;
            for (&bdr, &tr) in row.iter().zip(tmp.iter()) {
                acc += bdr * tr;
            }
            *y_d = z[d] + acc;
        }
        if let Some(st) = state {
            let assoc = st.step(z, associative_value, &self.associative_residual, commit)?;
            let alpha = self.associative_residual.alpha;
            for (yd, &ad) in y.iter_mut().zip(assoc.iter()) {
                *yd += alpha * ad;
            }
        }
        let norm = y.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-12);
        Ok(y.into_iter().map(|v| v / norm).collect())
    }

    /// Forward pass with strictly default-off surprise/margin-gated anchored sidecar (`#181`).
    ///
    /// Returns `(z_out, sidecar_activated, effective_gate)`:
    /// - Solo (`route == None`) ALWAYS returns exact bit-for-bit copy of `z` (`solo_drift == 0.0`,
    ///   `sidecar_activated == false`, `effective_gate == 0.0`).
    /// - Disabled (`!surprise_sidecar.enabled`) or zero-initialized gate (`gate == 0.0`) or
    ///   confident multi-agent states (`margin >= margin_threshold`) return exact bit-for-bit
    ///   `forward_f32(z, route)` (`sidecar_activated == false`, `effective_gate == 0.0`).
    /// - Uncertain multi-agent states (`margin < margin_threshold`) blend frozen snapshot read
    ///   `normalize(z_base + eff_gate * (u^T S))` without mutating `state`.
    pub fn forward_with_surprise_sidecar_f32(
        &self,
        z: &[f32],
        route: Option<&str>,
        candidate_vectors: &[Vec<f32>],
        logit_scale: f32,
        state: Option<&DeltaRuleAssociativeState>,
    ) -> Result<(Vec<f32>, bool, f32)> {
        if z.len() != self.dim {
            return Err(CompilerError::refused(format!(
                "ResidualHead.forward_with_surprise_sidecar_f32: input len {} != dim {}",
                z.len(),
                self.dim
            )));
        }
        let Some(rt) = route else {
            return Ok((z.to_vec(), false, 0.0));
        };
        let eff_rt = self.effective_parent_route(rt);
        let z_base = self.forward_f32(z, eff_rt)?;
        if !self.surprise_sidecar.enabled || self.surprise_sidecar.gate == 0.0 {
            return Ok((z_base, false, 0.0));
        }
        self.surprise_sidecar.validate()?;
        let Some(st) = state else {
            return Ok((z_base, false, 0.0));
        };
        let margin = compute_top2_margin(&z_base, candidate_vectors, logit_scale);
        let eff_gate = self.surprise_sidecar.effective_gate(margin);
        if eff_gate == 0.0 {
            return Ok((z_base, false, 0.0));
        }
        let sidecar_delta = st.read_snapshot(z, self.surprise_sidecar.normalize_keys)?;
        let mut y = vec![0.0f32; self.dim];
        for ((yd, &zb), &sd) in y.iter_mut().zip(z_base.iter()).zip(sidecar_delta.iter()) {
            *yd = zb + eff_gate * sd;
        }
        let norm = y.iter().map(|&v| v * v).sum::<f32>().sqrt().max(1e-12);
        Ok((y.into_iter().map(|v| v / norm).collect(), true, eff_gate))
    }

    /// Dense float64 weight matrix `W = B_r @ A_r` (`[dim, dim]`, row-major) for `route`, or `None`.
    pub fn dense_route_weight_f64(&self, route: &str) -> Option<Vec<f64>> {
        let a_f32 = self.a.get(route)?;
        let b_f32 = self.b.get(route)?;
        let a64: Vec<f64> = a_f32.iter().map(|&v| v as f64).collect();
        let b64: Vec<f64> = b_f32.iter().map(|&v| v as f64).collect();
        Some(crate::linalg::matmul_f64(
            &b64, &a64, self.dim, self.rank, self.dim,
        ))
    }

    /// Export exact `ResidualHead.state_dict()` tensor map (`a.<route>`, `b.<route>`).
    pub fn state_dict_tensors(&self) -> Result<BTreeMap<String, TensorData>> {
        let mut map = BTreeMap::new();
        for rt in &self.routes {
            let a_vals = self.a.get(rt).ok_or_else(|| {
                CompilerError::refused(format!("ResidualHead missing a.{rt} factor"))
            })?;
            let b_vals = self.b.get(rt).ok_or_else(|| {
                CompilerError::refused(format!("ResidualHead missing b.{rt} factor"))
            })?;
            map.insert(
                format!("a.{rt}"),
                TensorData::from_f32(vec![self.rank, self.dim], a_vals)?,
            );
            map.insert(
                format!("b.{rt}"),
                TensorData::from_f32(vec![self.dim, self.rank], b_vals)?,
            );
        }
        Ok(map)
    }

    /// Deterministic SHA-256 of the exact `context_residual.safetensors` bytes for `self`.
    pub fn state_sha256(&self) -> Result<String> {
        let tensors = self.state_dict_tensors()?;
        let bytes = SafeTensorsFile::to_bytes(&tensors)?;
        Ok(sha256_bytes(&bytes))
    }
}

/// Deterministic SHA-256 matching Python `residual_state_sha256(head)`.
pub fn residual_state_sha256(head: &ResidualHead) -> Result<String> {
    head.state_sha256()
}

/// Result returned by `save_compiled_residual`.
#[derive(Debug, Clone)]
pub struct SavedResidual {
    pub weights_path: PathBuf,
    pub meta_path: PathBuf,
    pub residual_sha256: String,
    pub meta: serde_json::Value,
}

/// Save `context_residual.safetensors` and `context_residual.json` into `out_dir`,
/// matching Python `residual_compiler.save_compiled_residual` schema and atomic write semantics.
pub fn save_compiled_residual(
    out_dir: &Path,
    head: &ResidualHead,
    receipt: Option<&serde_json::Value>,
) -> Result<SavedResidual> {
    fs::create_dir_all(out_dir)?;
    let weights_path = out_dir.join(RESIDUAL_WEIGHTS_FILE);
    let tensors = head.state_dict_tensors()?;
    let residual_sha = SafeTensorsFile::save(&weights_path, &tensors)?;

    let cfg = head.config();
    let mut meta_map = serde_json::Map::new();
    meta_map.insert(
        "schema".into(),
        serde_json::Value::String(RESIDUAL_COMPILER_SCHEMA.into()),
    );
    meta_map.insert(
        "format".into(),
        serde_json::Value::String(cfg.format.clone()),
    );
    meta_map.insert("config".into(), serde_json::to_value(&cfg)?);
    meta_map.insert("dim".into(), serde_json::json!(head.dim));
    meta_map.insert("rank".into(), serde_json::json!(head.rank));
    meta_map.insert("seed".into(), serde_json::json!(head.seed));
    meta_map.insert("routes".into(), serde_json::json!(head.routes));
    meta_map.insert(
        "weights_file".into(),
        serde_json::Value::String(RESIDUAL_WEIGHTS_FILE.into()),
    );
    meta_map.insert(
        "residual_sha256".into(),
        serde_json::Value::String(residual_sha.clone()),
    );

    if head.associative_residual.enabled {
        meta_map.insert(
            "associative_residual".into(),
            serde_json::to_value(&head.associative_residual)?,
        );
    }
    if head.routing_mode != ResidualRoutingMode::RoleOnly {
        meta_map.insert(
            "routing_mode".into(),
            serde_json::to_value(head.routing_mode)?,
        );
    }
    if head.surprise_sidecar.enabled {
        meta_map.insert(
            "surprise_sidecar".into(),
            serde_json::to_value(&head.surprise_sidecar)?,
        );
    }

    if let Some(rcpt) = receipt {
        let mut rcpt_with_sha = rcpt.clone();
        if let Some(obj) = rcpt_with_sha.as_object_mut() {
            obj.insert(
                "residual_sha256".into(),
                serde_json::Value::String(residual_sha.clone()),
            );
        }
        if let Some(gen_v) = rcpt.get("generation").and_then(|v| v.as_u64()) {
            meta_map.insert("generation".into(), serde_json::json!(gen_v));
        }
        if let Some(pr_sha) = rcpt.get("parent_residual_sha256") {
            meta_map.insert("parent_residual_sha256".into(), pr_sha.clone());
        }
        if let Some(tf) = rcpt.get("total_frobenius_norm").and_then(|v| v.as_f64()) {
            meta_map.insert("total_frobenius_norm".into(), serde_json::json!(tf));
        }
        if let Some(df) = rcpt.get("delta_frobenius_norm").and_then(|v| v.as_f64()) {
            meta_map.insert("delta_frobenius_norm".into(), serde_json::json!(df));
        }
        if let Some(adr) = rcpt.get("additive_delta_rank").and_then(|v| v.as_u64()) {
            meta_map.insert("additive_delta_rank".into(), serde_json::json!(adr));
        }
        if let Some(ste) = rcpt.get("sum_truncation_err").and_then(|v| v.as_f64()) {
            meta_map.insert("sum_truncation_err".into(), serde_json::json!(ste));
        }
        meta_map.insert("receipt".into(), rcpt_with_sha);
    }

    let meta_val = sort_json_value(&serde_json::Value::Object(meta_map));
    let meta_path = out_dir.join(RESIDUAL_META_FILE);
    let tmp_path = out_dir.join(format!("{RESIDUAL_META_FILE}.tmp"));
    let mut rendered = serde_json::to_string_pretty(&meta_val)?;
    rendered.push('\n');
    fs::write(&tmp_path, rendered.as_bytes())?;
    fs::rename(&tmp_path, &meta_path)?;

    Ok(SavedResidual {
        weights_path,
        meta_path,
        residual_sha256: residual_sha,
        meta: meta_val,
    })
}

/// Recursively sort JSON object keys alphabetically for deterministic pretty-printed output
/// matching Python `json.dumps(..., indent=2, sort_keys=True)`.
pub fn sort_json_value(val: &serde_json::Value) -> serde_json::Value {
    match val {
        serde_json::Value::Object(map) => {
            let mut keys: Vec<&String> = map.keys().collect();
            keys.sort();
            let mut out = serde_json::Map::with_capacity(map.len());
            for k in keys {
                out.insert(k.clone(), sort_json_value(&map[k]));
            }
            serde_json::Value::Object(out)
        }
        serde_json::Value::Array(arr) => {
            serde_json::Value::Array(arr.iter().map(sort_json_value).collect())
        }
        other => other.clone(),
    }
}

/// Load a compiled `ResidualHead` from a candidate directory or derived bundle directory,
/// matching Python `residual_compiler.load_compiled_residual`.
///
/// Returns `Ok(None)` when `context_residual.safetensors` is absent and `expected_sha256.is_none()`.
/// Refuses on missing expected file, SHA-256 mismatch, invalid schema/metadata, missing/extra keys,
/// shape mismatch, or non-finite weights.
pub fn load_compiled_residual(
    candidate_dir: &Path,
    expected_sha256: Option<&str>,
) -> Result<Option<ResidualHead>> {
    let weights_path = candidate_dir.join(RESIDUAL_WEIGHTS_FILE);
    if !weights_path.is_file() {
        if let Some(exp) = expected_sha256 {
            return Err(CompilerError::refused(format!(
                "residual_compiler: expected {RESIDUAL_WEIGHTS_FILE} (sha256={exp}) missing in {}",
                candidate_dir.display()
            )));
        }
        return Ok(None);
    }

    let actual_sha = sha256_file(&weights_path)?;
    if let Some(exp) = expected_sha256
        && actual_sha != exp
    {
        return Err(CompilerError::refused(format!(
            "residual_compiler: {RESIDUAL_WEIGHTS_FILE} SHA-256 mismatch in {} (got {actual_sha}, expected {exp})",
            candidate_dir.display()
        )));
    }

    let meta_path = candidate_dir.join(RESIDUAL_META_FILE);
    let bundle_path = candidate_dir.join("bundle.json");

    let (dim, rank, seed, routes, assoc_cfg, routing_mode, surprise_cfg) = if meta_path.is_file() {
        let meta: serde_json::Value = serde_json::from_str(&fs::read_to_string(&meta_path)?)?;
        let obj = meta.as_object().ok_or_else(|| {
            CompilerError::refused(format!(
                "residual_compiler: invalid {RESIDUAL_META_FILE} in {}",
                candidate_dir.display()
            ))
        })?;
        if let Some(recorded_sha) = obj.get("residual_sha256").and_then(|v| v.as_str())
            && !recorded_sha.is_empty()
            && recorded_sha != actual_sha
        {
            return Err(CompilerError::refused(format!(
                "residual_compiler: {RESIDUAL_WEIGHTS_FILE} SHA-256 differs from {RESIDUAL_META_FILE} ({actual_sha} != {recorded_sha})"
            )));
        }
        let raw_cfg = obj.get("config").and_then(|v| v.as_object()).unwrap_or(obj);
        let fmt = raw_cfg.get("format").and_then(|v| v.as_str());
        if fmt != Some(CONTEXT_RESIDUAL_FORMAT) {
            return Err(CompilerError::refused(format!(
                "residual_compiler: unsupported residual format {fmt:?} (expected {CONTEXT_RESIDUAL_FORMAT:?})"
            )));
        }
        let dim =
            raw_cfg.get("dim").and_then(|v| v.as_u64()).ok_or_else(|| {
                CompilerError::refused("residual_compiler: missing dim in metadata")
            })? as usize;
        let rank = raw_cfg
            .get("rank")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| CompilerError::refused("residual_compiler: missing rank in metadata"))?
            as usize;
        let seed = raw_cfg
            .get("seed")
            .and_then(|v| v.as_u64())
            .unwrap_or(DEFAULT_SEED);
        let routes_arr = raw_cfg
            .get("routes")
            .and_then(|v| v.as_array())
            .ok_or_else(|| {
                CompilerError::refused("residual_compiler: missing routes in metadata")
            })?;
        let mut routes = Vec::with_capacity(routes_arr.len());
        for rv in routes_arr {
            let s = rv.as_str().ok_or_else(|| {
                CompilerError::refused("residual_compiler: non-string route in metadata")
            })?;
            routes.push(s.to_string());
        }
        let assoc_cfg: DeltaRuleAssociativeConfig = obj
            .get("associative_residual")
            .map(|v| serde_json::from_value(v.clone()))
            .transpose()?
            .unwrap_or_default();
        assoc_cfg.validate()?;
        let routing_mode: ResidualRoutingMode = obj
            .get("routing_mode")
            .map(|v| serde_json::from_value(v.clone()))
            .transpose()?
            .unwrap_or_default();
        let surprise_cfg: SurpriseGatedSidecarConfig = obj
            .get("surprise_sidecar")
            .map(|v| serde_json::from_value(v.clone()))
            .transpose()?
            .unwrap_or_default();
        surprise_cfg.validate()?;
        (
            dim,
            rank,
            seed,
            routes,
            assoc_cfg,
            routing_mode,
            surprise_cfg,
        )
    } else if bundle_path.is_file() {
        let bmeta: serde_json::Value = serde_json::from_str(&fs::read_to_string(&bundle_path)?)?;
        let comps: Vec<&serde_json::Value> = bmeta
            .get("components")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter(|c| c.get("kind").and_then(|v| v.as_str()) == Some("context_residual"))
                    .collect()
            })
            .unwrap_or_default();
        if comps.len() != 1 {
            return Err(CompilerError::refused(format!(
                "residual_compiler: bundle.json in {} has {} context_residual components",
                candidate_dir.display(),
                comps.len()
            )));
        }
        let comp = comps[0];
        let rec_sha = comp
            .get("files")
            .and_then(|v| v.get(RESIDUAL_WEIGHTS_FILE))
            .and_then(|v| v.as_str());
        if rec_sha != Some(actual_sha.as_str()) {
            return Err(CompilerError::refused(format!(
                "residual_compiler: {RESIDUAL_WEIGHTS_FILE} SHA-256 differs from bundle.json ({actual_sha} != {rec_sha:?})"
            )));
        }
        let rev = comp
            .get("revision")
            .and_then(|v| v.as_object())
            .ok_or_else(|| {
                CompilerError::refused(
                    "residual_compiler: missing revision in bundle.json component",
                )
            })?;
        let fmt = rev.get("format").and_then(|v| v.as_str());
        if fmt != Some(CONTEXT_RESIDUAL_FORMAT) {
            return Err(CompilerError::refused(format!(
                "residual_compiler: unsupported bundle residual format {fmt:?}"
            )));
        }
        let dim = rev.get("dim").and_then(|v| v.as_u64()).ok_or_else(|| {
            CompilerError::refused("residual_compiler: missing dim in bundle.json")
        })? as usize;
        let rank = rev.get("rank").and_then(|v| v.as_u64()).ok_or_else(|| {
            CompilerError::refused("residual_compiler: missing rank in bundle.json")
        })? as usize;
        let seed = rev
            .get("seed")
            .and_then(|v| v.as_u64())
            .unwrap_or(DEFAULT_SEED);
        let routes_arr = rev
            .get("routes")
            .and_then(|v| v.as_array())
            .ok_or_else(|| {
                CompilerError::refused("residual_compiler: missing routes in bundle.json")
            })?;
        let mut routes = Vec::with_capacity(routes_arr.len());
        for rv in routes_arr {
            let s = rv.as_str().ok_or_else(|| {
                CompilerError::refused("residual_compiler: non-string route in bundle.json")
            })?;
            routes.push(s.to_string());
        }
        (
            dim,
            rank,
            seed,
            routes,
            DeltaRuleAssociativeConfig::default(),
            ResidualRoutingMode::RoleOnly,
            SurpriseGatedSidecarConfig::default(),
        )
    } else {
        return Err(CompilerError::refused(format!(
            "residual_compiler: {RESIDUAL_WEIGHTS_FILE} found in {} without {RESIDUAL_META_FILE} or bundle.json metadata",
            candidate_dir.display()
        )));
    };

    let routes = validate_routes_for_mode(&routes, routing_mode)?;
    let st = SafeTensorsFile::load(&weights_path)?;

    // Strict key check matching head.load_state_dict(state, strict=True)
    let mut expected_keys = BTreeSet::new();
    for rt in &routes {
        expected_keys.insert(format!("a.{rt}"));
        expected_keys.insert(format!("b.{rt}"));
    }
    let actual_keys: BTreeSet<String> = st.tensors.keys().cloned().collect();
    if actual_keys != expected_keys {
        return Err(CompilerError::refused(format!(
            "residual_compiler: state_dict key mismatch in {} (expected {expected_keys:?}, got {actual_keys:?})",
            weights_path.display()
        )));
    }

    let mut a_map = BTreeMap::new();
    let mut b_map = BTreeMap::new();
    for rt in &routes {
        let a_key = format!("a.{rt}");
        let b_key = format!("b.{rt}");
        let a_td = &st.tensors[&a_key];
        let b_td = &st.tensors[&b_key];
        if a_td.shape != vec![rank, dim] {
            return Err(CompilerError::refused(format!(
                "residual_compiler: tensor {a_key:?} shape {:?} != [{rank}, {dim}]",
                a_td.shape
            )));
        }
        if b_td.shape != vec![dim, rank] {
            return Err(CompilerError::refused(format!(
                "residual_compiler: tensor {b_key:?} shape {:?} != [{dim}, {rank}]",
                b_td.shape
            )));
        }
        let a_vals = a_td.as_f32()?;
        let b_vals = b_td.as_f32()?;
        if !a_vals.iter().all(|v| v.is_finite()) {
            return Err(CompilerError::refused(format!(
                "residual_compiler: non-finite tensor {a_key:?} in {}",
                weights_path.display()
            )));
        }
        if !b_vals.iter().all(|v| v.is_finite()) {
            return Err(CompilerError::refused(format!(
                "residual_compiler: non-finite tensor {b_key:?} in {}",
                weights_path.display()
            )));
        }
        a_map.insert(rt.clone(), a_vals);
        b_map.insert(rt.clone(), b_vals);
    }

    Ok(Some(ResidualHead {
        dim,
        rank,
        seed,
        routes,
        a: a_map,
        b: b_map,
        associative_residual: assoc_cfg,
        routing_mode,
        surprise_sidecar: surprise_cfg,
    }))
}

/// Exact port of `residual_compiler.build_bundle_training_metadata`.
pub fn build_bundle_training_metadata(
    receipt: &serde_json::Value,
    fit_uids: Option<&[String]>,
    fit_uids_sha256: Option<&str>,
    plan_sha256: &str,
) -> Result<serde_json::Value> {
    let eff_fit_sha = match fit_uids_sha256 {
        Some(s) => s.to_string(),
        None => {
            let uids = fit_uids.ok_or_else(|| {
                CompilerError::refused(
                    "residual_compiler: provide either fit_uids or fit_uids_sha256",
                )
            })?;
            let mut uniq: Vec<String> = uids
                .iter()
                .cloned()
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect();
            uniq.sort();
            sha256_bytes(&canonical_json_bytes(&serde_json::json!(uniq))?)
        }
    };
    if plan_sha256.is_empty() {
        return Err(CompilerError::refused(
            "residual_compiler: plan_sha256 must be non-empty",
        ));
    }
    let totals = receipt.get("totals");
    let total_frob = receipt
        .get("total_frobenius_norm")
        .and_then(|v| v.as_f64())
        .or_else(|| {
            totals
                .and_then(|t| t.get("total_frobenius_norm"))
                .and_then(|v| v.as_f64())
        })
        .or_else(|| {
            totals
                .and_then(|t| t.get("frobenius_norm"))
                .and_then(|v| v.as_f64())
        });
    let delta_frob = receipt
        .get("delta_frobenius_norm")
        .and_then(|v| v.as_f64())
        .or_else(|| {
            totals
                .and_then(|t| t.get("delta_frobenius_norm"))
                .and_then(|v| v.as_f64())
        })
        .or(total_frob);

    let mut out = serde_json::Map::new();
    out.insert("steps".into(), serde_json::json!(1));
    out.insert("optimizer_updates".into(), serde_json::json!(0));
    out.insert("teacher_calls".into(), serde_json::json!(0));
    out.insert(
        "compiler".into(),
        serde_json::json!(RESIDUAL_COMPILER_SCHEMA),
    );
    out.insert("fit_uids_sha256".into(), serde_json::json!(eff_fit_sha));
    out.insert("plan_sha256".into(), serde_json::json!(plan_sha256));
    out.insert(
        "residual_sha256".into(),
        receipt
            .get("residual_sha256")
            .cloned()
            .unwrap_or(serde_json::Value::Null),
    );
    out.insert(
        "parent_residual_sha256".into(),
        receipt
            .get("parent_residual_sha256")
            .cloned()
            .unwrap_or(serde_json::Value::Null),
    );
    out.insert(
        "generation".into(),
        serde_json::json!(
            receipt
                .get("generation")
                .and_then(|v| v.as_u64())
                .unwrap_or(1)
        ),
    );
    out.insert("total_frobenius_norm".into(), serde_json::json!(total_frob));
    out.insert("delta_frobenius_norm".into(), serde_json::json!(delta_frob));
    out.insert(
        "solo_drift_max_f64".into(),
        serde_json::json!(
            receipt
                .get("solo_drift_max_f64")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0)
        ),
    );
    out.insert(
        "routes".into(),
        receipt
            .get("routes")
            .cloned()
            .unwrap_or_else(|| serde_json::json!([])),
    );
    out.insert(
        "rank".into(),
        serde_json::json!(
            receipt
                .get("rank")
                .and_then(|v| v.as_u64())
                .unwrap_or(DEFAULT_RANK as u64)
        ),
    );
    out.insert(
        "w_ok".into(),
        serde_json::json!(receipt.get("w_ok").and_then(|v| v.as_f64()).unwrap_or(10.0)),
    );
    out.insert(
        "ridge_lambda".into(),
        serde_json::json!(
            receipt
                .get("ridge_lambda")
                .and_then(|v| v.as_f64())
                .unwrap_or(1.0)
        ),
    );
    out.insert(
        "alpha".into(),
        serde_json::json!(receipt.get("alpha").and_then(|v| v.as_f64()).unwrap_or(1.0)),
    );
    out.insert(
        "target_type".into(),
        serde_json::json!(
            receipt
                .get("target_type")
                .and_then(|v| v.as_str())
                .unwrap_or("v_minus_z0")
        ),
    );
    out.insert(
        "ep_norm".into(),
        serde_json::json!(
            receipt
                .get("ep_norm")
                .and_then(|v| v.as_str())
                .unwrap_or("none")
        ),
    );
    out.insert(
        "reweight_passes".into(),
        serde_json::json!(
            receipt
                .get("reweight_passes")
                .and_then(|v| v.as_u64())
                .unwrap_or(1)
        ),
    );
    out.insert(
        "reweight_margin_floor".into(),
        serde_json::json!(
            receipt
                .get("reweight_margin_floor")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.003)
        ),
    );
    out.insert(
        "reweight_boost".into(),
        serde_json::json!(
            receipt
                .get("reweight_boost")
                .and_then(|v| v.as_f64())
                .unwrap_or(10.0)
        ),
    );
    out.insert(
        "orth_dw_k".into(),
        serde_json::json!(
            receipt
                .get("orth_dw_k")
                .and_then(|v| v.as_u64())
                .unwrap_or(0)
        ),
    );
    out.insert(
        "dw_pair_count".into(),
        serde_json::json!(
            receipt
                .get("dw_pair_count")
                .and_then(|v| v.as_u64())
                .unwrap_or(0)
        ),
    );
    out.insert(
        "dw_sv_ratio".into(),
        receipt
            .get("dw_sv_ratio")
            .cloned()
            .unwrap_or(serde_json::Value::Null),
    );
    out.insert(
        "dw_max_abs_dot_after".into(),
        receipt
            .get("dw_max_abs_dot_after")
            .cloned()
            .unwrap_or(serde_json::Value::Null),
    );

    let is_pure_binary = receipt
        .get("pure_binary_env_verifier")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let anchor_target = receipt
        .get("anchor_target")
        .and_then(|v| v.as_str())
        .unwrap_or("zero");
    if is_pure_binary || anchor_target != "zero" {
        out.insert("anchor_target".into(), serde_json::json!(anchor_target));
        out.insert(
            "anchor_scope".into(),
            serde_json::json!(
                receipt
                    .get("anchor_scope")
                    .and_then(|v| v.as_str())
                    .unwrap_or("all_non_target")
            ),
        );
        out.insert(
            "binary_target_mode".into(),
            serde_json::json!(
                receipt
                    .get("binary_target_mode")
                    .and_then(|v| v.as_str())
                    .unwrap_or("none")
            ),
        );
        out.insert(
            "pure_binary_env_verifier".into(),
            serde_json::json!(is_pure_binary),
        );
    }

    if let Some(adr) = receipt.get("additive_delta_rank").and_then(|v| v.as_u64()) {
        out.insert("additive_delta_rank".into(), serde_json::json!(adr));
        out.insert(
            "sum_truncation_err".into(),
            serde_json::json!(
                receipt
                    .get("sum_truncation_err")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0)
            ),
        );
    }

    Ok(sort_json_value(&serde_json::Value::Object(out)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_off_associative_residual_matches_standard_residual_head_bit_for_bit() {
        let mut head = ResidualHead::zeros(4, 2, DEFAULT_SEED, &["multi_root".into()]).unwrap();
        head.a.insert(
            "multi_root".into(),
            vec![0.5, -0.25, 0.75, 0.1, -0.3, 0.4, 0.2, -0.6],
        );
        head.b.insert(
            "multi_root".into(),
            vec![0.2, -0.1, 0.3, 0.5, -0.4, 0.2, 0.1, -0.3],
        );

        assert!(!head.associative_residual.enabled);
        let z = [0.5f32, -0.5, 0.5, 0.5];
        let mut st = DeltaRuleAssociativeState::zeros(4, 4).unwrap();
        // Put non-zero memory in S to verify default-off ignores it completely!
        st.commit_update(&z, &[10.0, -20.0, 30.0, -40.0], 1.0, true)
            .unwrap();
        let snap = st.state.clone();

        let std_out = head.forward_f32(&z, Some("multi_root")).unwrap();
        let assoc_off_out = head
            .forward_with_associative_f32(
                &z,
                Some("multi_root"),
                Some(&mut st),
                Some(&[1.0, 2.0, 3.0, 4.0]),
                true,
            )
            .unwrap();
        assert_eq!(std_out, assoc_off_out);
        // State is untouched when enabled == false
        assert_eq!(st.state, snap);
        assert_eq!(st.commit_count, 1);

        // Solo (None) and excluded ("coordinator") routes are exact bit-for-bit identity even when enabled
        head.associative_residual.enabled = true;
        let solo_out = head
            .forward_with_associative_f32(
                &z,
                None,
                Some(&mut st),
                Some(&[1.0, 2.0, 3.0, 4.0]),
                true,
            )
            .unwrap();
        assert_eq!(solo_out, z.to_vec());
        assert_eq!(st.state, snap);

        // Enabled + active route with commit = false reads S without mutating S
        let read_out = head
            .forward_with_associative_f32(&z, Some("multi_root"), Some(&mut st), None, false)
            .unwrap();
        assert_ne!(read_out, std_out);
        assert_eq!(st.state, snap);
        assert_eq!(st.commit_count, 1);
    }

    #[test]
    fn obs_4phase_routing_and_solo_invariance() {
        let view_multi = serde_json::json!({"actor": "worker", "peers": [{"agent": "a1"}]});
        let view_solo = serde_json::json!({"actor": "worker", "peers": []});

        let pkt_init = serde_json::json!({
            "facts": [
                {"key": "task.origin", "value": "root"},
                {"key": "task.ready", "value": "false"},
                {"key": "fact.a", "value": "missing"}
            ],
            "evidence": []
        });
        let pkt_inflight = serde_json::json!({
            "facts": [
                {"key": "task.origin", "value": "root"},
                {"key": "task.ready", "value": "false"},
                {"key": "fact.a", "value": "waiting_remote"},
                {"key": "fact.b", "value": "missing"}
            ],
            "evidence": []
        });
        let pkt_partial = serde_json::json!({
            "facts": [
                {"key": "task.origin", "value": "root"},
                {"key": "task.ready", "value": "false"},
                {"key": "fact.a", "value": "known_unfetched"},
                {"key": "fact.b", "value": "missing"}
            ],
            "evidence": []
        });
        let pkt_ready = serde_json::json!({
            "facts": [
                {"key": "task.origin", "value": "root"},
                {"key": "task.ready", "value": "true"},
                {"key": "fact.a", "value": "known"}
            ],
            "evidence": [{"id": "e1"}]
        });

        // Default RoleOnly maps all 4 to "multi_root" and solo to None
        assert_eq!(
            context_route_for_mode(Some(&view_multi), &pkt_init, ResidualRoutingMode::RoleOnly)
                .as_deref(),
            Some("multi_root")
        );
        assert_eq!(
            context_route_for_mode(Some(&view_solo), &pkt_init, ResidualRoutingMode::Obs4Phase),
            None
        );

        // Obs4Phase separates all 4 observable phases
        assert_eq!(
            context_route_for_mode(Some(&view_multi), &pkt_init, ResidualRoutingMode::Obs4Phase)
                .as_deref(),
            Some("multi_root_init")
        );
        assert_eq!(
            context_route_for_mode(
                Some(&view_multi),
                &pkt_inflight,
                ResidualRoutingMode::Obs4Phase
            )
            .as_deref(),
            Some("multi_root_in_flight")
        );
        assert_eq!(
            context_route_for_mode(
                Some(&view_multi),
                &pkt_partial,
                ResidualRoutingMode::Obs4Phase
            )
            .as_deref(),
            Some("multi_root_partial_known")
        );
        assert_eq!(
            context_route_for_mode(
                Some(&view_multi),
                &pkt_ready,
                ResidualRoutingMode::Obs4Phase
            )
            .as_deref(),
            Some("multi_root_ready")
        );

        // RoleOnly rejects obs_4phase route names; Obs4Phase accepts them
        assert!(validate_routes(&["multi_root_init"]).is_err());
        assert!(
            validate_routes_for_mode(&OBS_4PHASE_ROUTES, ResidualRoutingMode::Obs4Phase).is_ok()
        );
    }

    #[test]
    fn surprise_sidecar_gate_clamp_and_solo_drift_zero() {
        let mut head = ResidualHead::zeros(4, 2, DEFAULT_SEED, &["multi_root".into()]).unwrap();
        let z = [1.0f32, 0.0, 0.0, 0.0];
        let mut st = DeltaRuleAssociativeState::zeros(4, 4).unwrap();
        st.commit_update(&z, &[0.0, 2.0, 0.0, 0.0], 1.0, true)
            .unwrap();

        let confident_cands = vec![vec![1.0, 0.0, 0.0, 0.0], vec![0.0, 1.0, 0.0, 0.0]];
        let uncertain_cands = vec![vec![1.0, 0.0, 0.0, 0.0], vec![0.99, 0.141, 0.0, 0.0]];

        // Default-off: never activates even on uncertain candidates
        let (out_off, act_off, g_off) = head
            .forward_with_surprise_sidecar_f32(
                &z,
                Some("multi_root"),
                &uncertain_cands,
                10.0,
                Some(&st),
            )
            .unwrap();
        assert!(!act_off);
        assert_eq!(g_off, 0.0);
        assert_eq!(out_off, head.forward_f32(&z, Some("multi_root")).unwrap());

        // Enabled with gate=0.0 (gate-clamp ablation): exact identity
        head.surprise_sidecar = SurpriseGatedSidecarConfig {
            enabled: true,
            gate: 0.0,
            margin_threshold: 1.0,
            ..SurpriseGatedSidecarConfig::default()
        };
        let (out_zero, act_zero, _) = head
            .forward_with_surprise_sidecar_f32(
                &z,
                Some("multi_root"),
                &uncertain_cands,
                10.0,
                Some(&st),
            )
            .unwrap();
        assert!(!act_zero);
        assert_eq!(out_zero, head.forward_f32(&z, Some("multi_root")).unwrap());

        // Enabled with gate=0.5: solo=None -> exact z (0.0 drift), confident -> no activation, uncertain -> activates!
        head.surprise_sidecar.gate = 0.5;
        let (out_solo, act_solo, g_solo) = head
            .forward_with_surprise_sidecar_f32(&z, None, &uncertain_cands, 10.0, Some(&st))
            .unwrap();
        assert!(!act_solo);
        assert_eq!(g_solo, 0.0);
        assert_eq!(out_solo, z.to_vec());

        let (out_conf, act_conf, _) = head
            .forward_with_surprise_sidecar_f32(
                &z,
                Some("multi_root"),
                &confident_cands,
                10.0,
                Some(&st),
            )
            .unwrap();
        assert!(!act_conf);
        assert_eq!(out_conf, head.forward_f32(&z, Some("multi_root")).unwrap());

        let (out_unc, act_unc, g_unc) = head
            .forward_with_surprise_sidecar_f32(
                &z,
                Some("multi_root"),
                &uncertain_cands,
                10.0,
                Some(&st),
            )
            .unwrap();
        assert!(act_unc);
        assert!(g_unc > 0.0);
        assert!(out_unc[1] > 0.1);
    }
}
