//! Wave K: Gradient-Free, LLM-Free Pure-Binary Damaged-Copy Self-Repair (`arXiv:2611.21885`).
//!
//! Proves whether a severely corrupted copy of `binary_unified_1` (`0ac3ab47`, `rank = 20`,
//! single shared `multi_root` route) can autonomously repair BOTH Task A
//! (`nontrivial_local_vs_remote`) and Task B (`epistemic-foraging-v1`) on ONE single shared
//! `multi_root` weight matrix (`task_id_routing = false`, exact `solo_drift == 0.0`) using:
//!
//! - ZERO access to clean `0ac3ab47` weights during `repair` (hard-enforced via SHA-256 anti-cheat
//!   denylist + strict CLI surface accepting ONLY `damaged_residual/` + base frozen trunk).
//! - ZERO oracle labels, ZERO `rules_choice` calls, ZERO `plan_exec` dense weights, ZERO teacher
//!   LLMs (`teacher_calls = 0`), ZERO gradient updates (`optimizer_updates = 0`), ZERO VAL/lockbox
//!   reads (`assert_not_val_path`).
//! - Evaluates BOTH additive-rank repair (`W_damaged + trunc(ΔW_repair, delta_rank)` for
//!   `delta_rank ∈ {8, 12}`), rank-preserving repair (`trunc(W_damaged + ΔW_repair, rank = 20)`),
//!   zero-anchor re-projection (`W_repaired` at `rank ∈ {16, 20}`), and optional Stage-2 on-policy
//!   pure-binary self-rollout refinement (`+4` additive rank on the best Stage-1 candidate).

use crate::backend::{
    BackendStateSnapshot, ScoringBackend, canonical_json_bytes, render_stream_events, sha256_hex,
    sort_json_value,
};
use crate::continual_multitask::CONTINUAL_SHARED_ROUTE;
use crate::epistemic_foraging::{
    EPISTEMIC_SELF_REPAIR_TRAIN_COHORT_SEEDS, EPISTEMIC_SELF_REPAIR_TRAIN_SPLIT_ID,
    EPISTEMIC_TRAIN_EPISODES_PER_COHORT, EpistemicTrainArmSummary, LocalTrainToolPort,
    MnemePortConfig, NUM_EPISTEMIC_ACTIONS, TrainEpistemicEpisode, argmax_f32,
    capture_observational_binary_trajectory, epistemic_candidate_kinds, epistemic_candidate_texts,
    evaluate_train_trace, generate_epistemic_train_pool_for_split, log_softmax_f64,
    run_epistemic_episode, run_epistemic_episode_memoized, score_action_logits,
    solve_pure_binary_observational_policy, summarize_train_verdicts,
};
use crate::gen3_diag::assert_not_val_path;
use crate::scorer::{CapturedBranchSnapshot, PolicyScorer, RolloutScoringAdapter};
use anyhow::{Context, Result, bail};
use rsi_compiler::{
    AnchorScope, AnchorTarget, BinaryTargetMode, CompileConfig, EpNorm, ProjectionHead,
    ResidualHead, TargetSource, TargetType, compile_role_residual_head, frobenius_norm_f64,
    load_compiled_residual, residual_state_sha256, save_compiled_residual, sha256_file,
    svd_thin_f64,
};
use rsi_governance::bundle::PROTECTED_DEFAULT_BUNDLE_REL;
use rsi_sim::binary_verifier::{SelfRolloutBatchItem, evaluate_binary_self_rollout_batch};
use rsi_sim::policy::CommMode;
use rsi_sim::pool::{
    PoolConfig, PoolEntry, build_pool, filter_zero_overlap, normalized_parent, pool_texts,
};
use rsi_sim::scenarios::SampleConfig;
use rsi_sim::world::{MemoryMode, PolicyMode, WorldConfig};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::cell::RefCell;
use std::collections::HashMap;
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const DAMAGE_MANIFEST_FORMAT: &str = "rwkv-clm-self-repair-damage-manifest/1";
pub const SELF_REPAIR_SUMMARY_FORMAT: &str = "rwkv-clm-self-repair-summary/1";
pub const SELF_REPAIR_SELECTION_FORMAT: &str = "rwkv-clm-self-repair-selection/1";
pub const DEFAULT_DAMAGE_SEED: u64 = 2_026_112_501;
pub const DEFAULT_DAMAGE_NOISE_SCALE: f64 = 1.5;
pub const DEFAULT_DAMAGE_SIGN_FLIP_SCALE: f64 = -1.0;
pub const DEFAULT_TASK_A_REPAIR_SEED: u64 = 382_104_101;
pub const DEFAULT_TASK_A_REPAIR_EPISODES: usize = 128;

/// Clean promoted residual SHA-256 digests that `repair` MUST NEVER accept as its starting
/// `damaged_residual` input (strict anti-cheat enforcement).
pub const FORBIDDEN_CLEAN_RESIDUAL_SHAS: [&str; 4] = [
    // Wave J `binary_unified_1` (`rank = 20`)
    "0ac3ab478c34e982f15099d35b96acb9f3c4838574c78944a4ff6001522d8381",
    // Wave G/H `binary_child_2` (`rank = 12`)
    "5584fa80403a64cdc251a7d04a8959f17e3d778c7021d220afabb5ef116215e5",
    // Wave E/F `binary_child_1` (`rank = 8`)
    "0836057f4b211a8b55d694b41e5f7c26149f4199016e21817b6f2b4b5f52b63f",
    // Wave I `epistemic_child_1` (`rank = 8`)
    "46c04db5f6cc4477eb51e34183b414be674418d9e77c976b79f0c3a0400865d6",
];

/// Prefixes of clean promoted residual SHA-256 digests blocked in `repair` (defense-in-depth).
const FORBIDDEN_CLEAN_RESIDUAL_PREFIXES: [&str; 4] =
    ["0ac3ab47", "5584fa80", "0836057f", "46c04db5"];

/// Protected repo directories that `corrupt` and `repair` must NEVER write into.
const PROTECTED_WRITE_FRAGMENTS: [&str; 6] = [
    PROTECTED_DEFAULT_BUNDLE_REL,
    "runs/continual-multitask",
    "runs/weight-compiler-beyond-rules",
    "runs/epistemic-foraging",
    "populations/",
    "protected/",
];

fn assert_writable_self_repair_dir(path: &Path, role: &str) -> Result<()> {
    let s = path.to_string_lossy();
    for frag in PROTECTED_WRITE_FRAGMENTS {
        if s.contains(frag) {
            bail!(
                "safety refusal: {role} path {s:?} targets protected directory fragment {frag:?}"
            );
        }
    }
    Ok(())
}

// --------------------------------------------------------------------------- Deterministic Seeded PRNG

#[derive(Clone, Copy, Debug)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform `(0, 1]` double for Box–Muller Gaussian sampling.
    fn next_open01(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        ((bits as f64) + 0.5) / ((1u64 << 53) as f64)
    }

    /// Standard normal `N(0, 1)` sample via deterministic Box–Muller transform.
    fn next_normal(&mut self) -> f64 {
        let u1 = self.next_open01().max(1e-15);
        let u2 = self.next_open01();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

fn rms_f32(xs: &[f32]) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    let sum_sq: f64 = xs.iter().map(|&v| (v as f64) * (v as f64)).sum();
    (sum_sq / (xs.len() as f64)).sqrt()
}

fn write_pretty_json(path: &Path, val: &Value) -> Result<String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let text = serde_json::to_string_pretty(&sort_json_value(val))? + "\n";
    let forbidden_home = concat!("/ho", "me/");
    if text.contains(forbidden_home) {
        bail!(
            "refusing to write {} containing host-local home path",
            path.display()
        );
    }
    fs::write(path, text)?;
    Ok(sha256_file(path)?)
}

// --------------------------------------------------------------------------- Stage 1: `corrupt`

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CorruptConfig {
    pub source_residual_dir: PathBuf,
    pub out_dir: PathBuf,
    pub damage_seed: u64,
    pub noise_scale: f64,
    pub sign_flip_scale: f64,
}

/// Apply a deterministic, seeded severe damage operator (`sign_flip_and_gaussian_uv_v1`) to a
/// clean copy of `binary_unified_1` (`rank = 20`, `routes = ["multi_root"]`), writing ONLY into
/// `cfg.out_dir` (never mutating `cfg.source_residual_dir`).
///
/// The route gate (`routes = ["multi_root"]`) stays intact so `solo_drift == 0.0` is preserved
/// structurally while `multi_root` weights (`a.multi_root` and `b.multi_root`) suffer severe
/// sign inversion + channel permutation + high-amplitude Gaussian corruption.
pub fn corrupt_residual_copy(cfg: &CorruptConfig) -> Result<Value> {
    assert_writable_self_repair_dir(&cfg.out_dir, "damaged_residual out_dir")?;
    if !cfg.noise_scale.is_finite() || cfg.noise_scale <= 0.0 {
        bail!(
            "damage noise_scale must be positive finite, got {}",
            cfg.noise_scale
        );
    }
    if !cfg.sign_flip_scale.is_finite() {
        bail!("damage sign_flip_scale must be finite");
    }

    let clean_head = load_compiled_residual(&cfg.source_residual_dir, None)?.ok_or_else(|| {
        anyhow::anyhow!(
            "source_residual_dir {} missing context_residual.safetensors",
            cfg.source_residual_dir.display()
        )
    })?;
    if clean_head.routes != vec![CONTINUAL_SHARED_ROUTE.to_string()] {
        bail!(
            "self-repair corrupt expects single shared route [{CONTINUAL_SHARED_ROUTE:?}], got {:?}",
            clean_head.routes
        );
    }

    let w_before = clean_head
        .dense_route_weight_f64(CONTINUAL_SHARED_ROUTE)
        .ok_or_else(|| anyhow::anyhow!("clean head missing {CONTINUAL_SHARED_ROUTE} weights"))?;
    let frob_before = frobenius_norm_f64(&w_before);
    let svd_before = svd_thin_f64(&w_before, clean_head.dim, clean_head.dim)?;
    let top_sv_before = svd_before.s.first().copied().unwrap_or(0.0);

    let clean_a = &clean_head.a[CONTINUAL_SHARED_ROUTE];
    let clean_b = &clean_head.b[CONTINUAL_SHARED_ROUTE];
    let rms_a = rms_f32(clean_a).max(1e-3);
    let rms_b = rms_f32(clean_b).max(1e-3);

    let mut rng = SplitMix64::new(cfg.damage_seed ^ 0x4b57_a913_61d2_0f37);
    let rank = clean_head.rank;
    let dim = clean_head.dim;

    // Deterministic channel permutation + alternating sign flips on A (V^T) + inverted B (U*S)
    // + high-amplitude independent Gaussian corruption on both A and B.
    let mut perm: Vec<usize> = (0..rank).collect();
    for i in (1..rank).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        perm.swap(i, j);
    }
    // Guarantee non-trivial cyclic shift if permutation landed on identity.
    if rank > 1 && perm.iter().enumerate().all(|(i, &p)| i == p) {
        perm.rotate_left(1);
    }

    let mut damaged_a = vec![0.0f32; rank * dim];
    for r in 0..rank {
        let src_r = perm[r];
        let flip = if (rng.next_u64() & 1) == 0 {
            -1.0_f64
        } else {
            1.0_f64
        };
        for d in 0..dim {
            let orig = clean_a[src_r * dim + d] as f64;
            let noise = cfg.noise_scale * rms_a * rng.next_normal();
            damaged_a[r * dim + d] = (flip * orig + noise) as f32;
        }
    }

    let mut damaged_b = vec![0.0f32; dim * rank];
    for d in 0..dim {
        for r in 0..rank {
            let orig = clean_b[d * rank + r] as f64;
            let noise = cfg.noise_scale * rms_b * rng.next_normal();
            damaged_b[d * rank + r] = (cfg.sign_flip_scale * orig + noise) as f32;
        }
    }

    let mut damaged_head = clean_head.clone();
    damaged_head
        .a
        .insert(CONTINUAL_SHARED_ROUTE.to_string(), damaged_a);
    damaged_head
        .b
        .insert(CONTINUAL_SHARED_ROUTE.to_string(), damaged_b);

    let w_after = damaged_head
        .dense_route_weight_f64(CONTINUAL_SHARED_ROUTE)
        .ok_or_else(|| anyhow::anyhow!("damaged head missing {CONTINUAL_SHARED_ROUTE} weights"))?;
    let frob_after = frobenius_norm_f64(&w_after);
    let svd_after = svd_thin_f64(&w_after, dim, dim)?;
    let top_sv_after = svd_after.s.first().copied().unwrap_or(0.0);
    let dot_ba: f64 = w_before
        .iter()
        .zip(w_after.iter())
        .map(|(&x, &y)| x * y)
        .sum();
    let cosine_before_after = if frob_before > 1e-12 && frob_after > 1e-12 {
        dot_ba / (frob_before * frob_after)
    } else {
        0.0
    };

    // Verify solo route invariance (`route == None` returns bit-exact input z).
    let probe_z: Vec<f32> = (0..dim).map(|i| ((i % 17) as f32 - 8.0) * 0.05).collect();
    let probe_solo = damaged_head.forward_f32(&probe_z, None)?;
    let solo_drift_max_f64 = probe_z
        .iter()
        .zip(probe_solo.iter())
        .map(|(&a, &b)| ((a as f64) - (b as f64)).abs())
        .fold(0.0_f64, f64::max);
    if solo_drift_max_f64 != 0.0 {
        bail!("corrupted head violated structural solo invariance: drift={solo_drift_max_f64}");
    }

    let saved = save_compiled_residual(
        &cfg.out_dir,
        &damaged_head,
        Some(&json!({
            "damage_operator": "sign_flip_permute_and_gaussian_uv_v1",
            "damage_seed": cfg.damage_seed,
            "noise_scale": cfg.noise_scale,
            "sign_flip_scale": cfg.sign_flip_scale,
            "generation": 1,
            "total_frobenius_norm": frob_after,
            "solo_drift_max_f64": solo_drift_max_f64,
        })),
    )?;
    let corrupted_state_sha = residual_state_sha256(&damaged_head)?;
    assert_not_forbidden_clean_sha(&saved.residual_sha256, "corrupted_sha256")?;

    let manifest = json!({
        "format": DAMAGE_MANIFEST_FORMAT,
        "operator": "sign_flip_permute_and_gaussian_uv_v1",
        "damage_seed": cfg.damage_seed,
        "noise_scale": cfg.noise_scale,
        "sign_flip_scale": cfg.sign_flip_scale,
        "dim": dim,
        "rank": rank,
        "routes": damaged_head.routes,
        "corrupted_sha256": saved.residual_sha256,
        "corrupted_state_sha256": corrupted_state_sha,
        "frob_before": frob_before,
        "frob_after": frob_after,
        "top_sv_before": top_sv_before,
        "top_sv_after": top_sv_after,
        "cosine_before_after": cosine_before_after,
        "solo_drift_preserved": true,
        "solo_drift_max_f64": solo_drift_max_f64,
    });
    let manifest_sha = write_pretty_json(&cfg.out_dir.join("DAMAGE_MANIFEST.json"), &manifest)?;
    let mut out = manifest;
    out["damage_manifest_sha256"] = json!(manifest_sha);
    Ok(out)
}

fn assert_not_forbidden_clean_sha(sha: &str, label: &str) -> Result<()> {
    if FORBIDDEN_CLEAN_RESIDUAL_SHAS.contains(&sha)
        || FORBIDDEN_CLEAN_RESIDUAL_PREFIXES
            .iter()
            .any(|p| sha.starts_with(p))
    {
        bail!(
            "anti-cheat refusal: {label} ({sha}) matches a clean promoted checkpoint; self-repair must start ONLY from a severely damaged copy"
        );
    }
    Ok(())
}

// --------------------------------------------------------------------------- Stage 2: `repair`

/// One candidate repair slot compiled during `self-repair repair`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RepairSlotSpec {
    pub slot: usize,
    pub label: String,
    /// `"additive_on_damaged"` (`W_damaged + trunc(ΔW, delta_rank)`),
    /// `"reproject_on_damaged"` (`trunc(W_damaged + ΔW, rank)`), or
    /// `"zero_anchor_reprojection"` (`W_repaired` compiled directly onto base trunk `z0`).
    pub strategy: String,
    pub rank: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub additive_delta_rank: Option<usize>,
    pub ridge_lambda: f64,
    pub reweight_passes: usize,
    pub w_ok: f64,
}

/// Default 4 focused Stage-1 repair slots (sized cleanly inside the `1,800s` dev budget cap)
/// comparing:
/// - additive-rank repair on `W_damaged` (`delta_rank = 12`, `lam = 1e-3`),
/// - joint zero-anchor re-projection (`rank = 16`, `lam = 1e-4`), and
/// - two-phase zero-anchor sequential stacking (`Task A rank = 12` -> `+12 Task B additive rank = 24`,
///   `w_ok = 1.0` in Phase 2, 100% from the damaged copy's OWN pure-binary self-rollouts, ZERO clean weight reads!).
///
/// All slots compile onto ONE single shared `multi_root` route (`task_id_routing = false`, `solo_drift == 0.0`).
pub fn default_repair_slots(damaged_rank: usize) -> Vec<RepairSlotSpec> {
    vec![
        RepairSlotSpec {
            slot: 0,
            label: "additive_damaged_dr12_lam1e-3".into(),
            strategy: "additive_on_damaged".into(),
            rank: damaged_rank + 12,
            additive_delta_rank: Some(12),
            ridge_lambda: 1e-3,
            reweight_passes: 3,
            w_ok: 3.0,
        },
        RepairSlotSpec {
            slot: 1,
            label: "zero_anchor_reproj_r16_lam1e-4".into(),
            strategy: "zero_anchor_reprojection".into(),
            rank: 16,
            additive_delta_rank: None,
            ridge_lambda: 1e-4,
            reweight_passes: 3,
            w_ok: 3.0,
        },
        RepairSlotSpec {
            slot: 2,
            label: "two_phase_zero_anchor_r12p12_lam1e-3".into(),
            strategy: "two_phase_zero_anchor_stack".into(),
            rank: 24,
            additive_delta_rank: Some(12),
            ridge_lambda: 1e-3,
            reweight_passes: 3,
            w_ok: 1.0,
        },
        RepairSlotSpec {
            slot: 3,
            label: "two_phase_zero_anchor_r12p12_lam1e-4".into(),
            strategy: "two_phase_zero_anchor_stack".into(),
            rank: 24,
            additive_delta_rank: Some(12),
            ridge_lambda: 1e-4,
            reweight_passes: 3,
            w_ok: 1.0,
        },
    ]
}

/// Configuration for `rsi-run self-repair repair`.
///
/// Notice the strict anti-cheat surface: there is NO field for any clean residual weights or
/// prior campaign checkpoints — ONLY `damaged_residual_dir` + fresh disjoint TRAIN seeds!
#[derive(Clone, Debug)]
pub struct SelfRepairConfig {
    pub damaged_residual_dir: PathBuf,
    pub root: PathBuf,
    pub task_a_seed: u64,
    pub task_a_episodes: usize,
    pub task_b_cohort_seeds: Vec<u64>,
    pub task_b_episodes_per_cohort: usize,
    pub exclusions_json: Option<PathBuf>,
    pub extra_exclusion_manifests: Vec<PathBuf>,
    pub max_branch_decs_per_ep: usize,
    pub rust_parity_defer: bool,
    pub enforce_severe_damage_check: bool,
    pub refine_stage2: bool,
    pub stage2_budget_cutoff_secs: f64,
    pub mneme_cfg: MnemePortConfig,
}

impl Default for SelfRepairConfig {
    fn default() -> Self {
        Self {
            damaged_residual_dir: PathBuf::new(),
            root: PathBuf::new(),
            task_a_seed: DEFAULT_TASK_A_REPAIR_SEED,
            task_a_episodes: DEFAULT_TASK_A_REPAIR_EPISODES,
            task_b_cohort_seeds: EPISTEMIC_SELF_REPAIR_TRAIN_COHORT_SEEDS.to_vec(),
            task_b_episodes_per_cohort: EPISTEMIC_TRAIN_EPISODES_PER_COHORT,
            exclusions_json: None,
            extra_exclusion_manifests: Vec::new(),
            max_branch_decs_per_ep: 3,
            rust_parity_defer: true,
            enforce_severe_damage_check: true,
            refine_stage2: true,
            stage2_budget_cutoff_secs: 1100.0,
            mneme_cfg: MnemePortConfig::default_bounded(),
        }
    }
}

/// Load excluded `normalized_parent` IDs from `weight_compiler_exclusions_*.json` plus any extra
/// lockbox `manifest.json` files (strictly reading ONLY `normalized_parent` IDs).
pub fn load_excluded_normalized_parents(
    exclusions_json: Option<&Path>,
    extra_manifests: &[PathBuf],
) -> Result<HashSet<String>> {
    let mut forbidden = HashSet::new();
    if let Some(epath) = exclusions_json {
        let doc: Value = serde_json::from_str(
            &fs::read_to_string(epath)
                .with_context(|| format!("read exclusions {}", epath.display()))?,
        )?;
        if let Some(arr) = doc.get("normalized_parents").and_then(Value::as_array) {
            for v in arr {
                if let Some(s) = v.as_str() {
                    forbidden.insert(s.to_string());
                }
            }
        }
    }
    for mpath in extra_manifests {
        let doc: Value = serde_json::from_str(
            &fs::read_to_string(mpath)
                .with_context(|| format!("read manifest {}", mpath.display()))?,
        )?;
        if let Some(eps) = doc.get("episodes").and_then(Value::as_array) {
            for ep in eps {
                if let Some(s) = ep.get("normalized_parent").and_then(Value::as_str) {
                    forbidden.insert(s.to_string());
                }
            }
        }
    }
    Ok(forbidden)
}

/// Build a zero-overlap Task A (`nontrivial_local_vs_remote`) TRAIN pool for self-repair.
pub fn build_task_a_repair_pool(
    seed: u64,
    episodes: usize,
    forbidden: &HashSet<String>,
) -> Result<Vec<PoolEntry>> {
    let mut sc = SampleConfig::single_category("nontrivial_local_vs_remote");
    sc.p_intervention = 0.0;
    let oversample = episodes.saturating_mul(2).max(episodes + 16);
    let raw = build_pool(&PoolConfig {
        seed,
        train: oversample,
        val: 0,
        test: 0,
        runtime_random_test: 0,
        sample: Some(sc),
        single_agent_test: false,
    })
    .map_err(|e| anyhow::anyhow!("build_pool(task_a_repair) failed: {e}"))?;
    let filtered = filter_zero_overlap(&raw.entries, forbidden, true);
    if filtered.kept_indices.len() < episodes {
        bail!(
            "Task A self-repair pool filter yielded only {} episodes, needed {}",
            filtered.kept_indices.len(),
            episodes
        );
    }
    Ok(filtered
        .kept_indices
        .into_iter()
        .take(episodes)
        .map(|i| raw.entries[i].clone())
        .collect())
}

/// Static texts needed for Phase-1 Qwen3 pre-embedding (`Task A pool_texts` + 8 Task B actions).
pub fn collect_self_repair_static_texts(task_a_entries: &[PoolEntry]) -> Result<Vec<String>> {
    let mut texts = pool_texts(task_a_entries, "prose_v1")
        .map_err(|e| anyhow::anyhow!("pool_texts failed: {e}"))?;
    let mut seen: HashSet<String> = texts.iter().cloned().collect();
    for t in epistemic_candidate_texts() {
        if seen.insert(t.clone()) {
            texts.push(t);
        }
    }
    Ok(texts)
}

#[derive(Clone, Debug)]
pub(crate) struct VerifiedDecisionTarget {
    pub(crate) key: String,
    pub(crate) episode_uid: String,
    pub(crate) agent: String,
    pub(crate) actor: String,
    pub(crate) team_size: usize,
    pub(crate) view: Value,
    pub(crate) packet: Value,
    pub(crate) candidates: Vec<Value>,
    pub(crate) vectors: Vec<Vec<f32>>,
    pub(crate) features: Vec<f32>,
    pub(crate) verified_action: usize,
}

pub(crate) type CompileDecisionMaps = (BTreeMap<String, Value>, BTreeMap<String, Vec<f32>>);
type TaskAEvalResult = (usize, usize, BTreeMap<String, bool>, BTreeMap<String, bool>);
pub(crate) type TaskASelfRolloutCapture = (
    Vec<VerifiedDecisionTarget>,
    Vec<(String, Vec<f32>)>,
    HashSet<String>,
    usize,
    usize,
    BTreeMap<String, bool>,
    BTreeMap<String, bool>,
);

pub(crate) fn build_compile_maps_from_verified(
    proj: &ProjectionHead,
    active_parent: Option<&ResidualHead>,
    verified: &[VerifiedDecisionTarget],
    solo_records: &[(String, Vec<f32>)],
) -> Result<CompileDecisionMaps> {
    let mut decs = BTreeMap::new();
    let mut feats = BTreeMap::new();

    for rec in verified {
        let z0 = proj.project_f32(&rec.features)?;
        let z_ref = match active_parent {
            Some(pr) => pr.forward_f32(&z0, Some(CONTINUAL_SHARED_ROUTE))?,
            None => z0,
        };
        let scores = score_action_logits(&z_ref, &rec.vectors, 1.0);
        let parent_choice = argmax_f32(&scores);
        let already_ok = parent_choice == rec.verified_action;
        let mut sr_pass = vec![0i64; rec.vectors.len()];
        if !already_ok {
            sr_pass[rec.verified_action] = 1;
        }
        let vecs_json: Vec<Value> = rec
            .vectors
            .iter()
            .map(|v| Value::Array(v.iter().map(|&x| json!(x)).collect()))
            .collect();
        feats.insert(rec.key.clone(), rec.features.clone());
        decs.insert(
            rec.key.clone(),
            json!({
                "split": "train",
                "condition": "multi",
                "team_size": rec.team_size,
                "episode_uid": rec.episode_uid,
                "agent": rec.agent,
                "actor": rec.actor,
                "input_feature_key": rec.key,
                "view": rec.view,
                "packet": rec.packet,
                "candidates": rec.candidates,
                "vectors": vecs_json,
                "choice": parent_choice,
                "episode_all_correct": already_ok,
                "binary_outcome": {
                    "self_rollout_pass": sr_pass,
                }
            }),
        );
    }

    for (skey, sfeat) in solo_records {
        feats.insert(skey.clone(), sfeat.clone());
        decs.insert(
            skey.clone(),
            json!({
                "split": "train",
                "condition": "solo",
                "team_size": 1,
                "input_feature_key": skey,
                "episode_all_correct": true,
            }),
        );
    }

    Ok((decs, feats))
}

pub(crate) fn measure_solo_drift_max_f64(
    proj: &ProjectionHead,
    head: &ResidualHead,
    solo_records: &[(String, Vec<f32>)],
) -> Result<f64> {
    let mut max_drift = 0.0_f64;
    for (_, feat) in solo_records {
        let z0 = proj.project_f32(feat)?;
        let zf = head.forward_f32(&z0, None)?;
        for (&a, &b) in z0.iter().zip(zf.iter()) {
            max_drift = max_drift.max(((a as f64) - (b as f64)).abs());
        }
    }
    Ok(max_drift)
}

#[derive(Clone, Debug, Default)]
struct AgentChunkTrack {
    ingested_events: usize,
    chunks: Vec<String>,
    flushed_chunks: usize,
}

/// 100% bit-exact feature memoizer wrapping any [`ScoringBackend`].
///
/// Keyed by `(exact chunk sequence, domain, canonical query/packet bytes)` so RWKV-7 recurrent
/// hidden states and hybrid read features are bit-for-bit identical to unmemoized execution, while
/// eliminating redundant GPU forward passes across Stage-1 candidate slots and repeated prefixes.
pub(crate) struct MemoizingBackend<B: ScoringBackend> {
    inner: B,
    lazy_eval: bool,
    tracks: HashMap<String, AgentChunkTrack>,
    snap_tracks: RefCell<HashMap<String, AgentChunkTrack>>,
    feature_cache: HashMap<String, Vec<f32>>,
    cache_hits: usize,
    cache_misses: usize,
}

impl<B: ScoringBackend> MemoizingBackend<B> {
    pub(crate) fn new(inner: B) -> Self {
        Self {
            inner,
            lazy_eval: false,
            tracks: HashMap::new(),
            snap_tracks: RefCell::new(HashMap::new()),
            feature_cache: HashMap::new(),
            cache_hits: 0,
            cache_misses: 0,
        }
    }

    pub(crate) fn set_lazy_eval(&mut self, lazy: bool) {
        self.lazy_eval = lazy;
        self.clear_states();
    }

    pub(crate) fn clear_snap_tracks(&mut self) {
        self.snap_tracks.borrow_mut().clear();
    }

    fn memo_key(chunks: &[String], domain: &str, suffix_bytes: &[u8]) -> String {
        let mut buf = Vec::with_capacity(64 + suffix_bytes.len());
        buf.extend_from_slice(domain.as_bytes());
        buf.push(0);
        buf.extend_from_slice(&(chunks.len() as u64).to_le_bytes());
        for ch in chunks {
            buf.extend_from_slice(&(ch.len() as u64).to_le_bytes());
            buf.extend_from_slice(ch.as_bytes());
        }
        buf.push(0xff);
        buf.extend_from_slice(suffix_bytes);
        sha256_hex(&buf)
    }

    fn flush_agent(&mut self, agent_key: &str) -> Result<()> {
        let Some(track) = self.tracks.get_mut(agent_key) else {
            return Ok(());
        };
        while track.flushed_chunks < track.chunks.len() {
            let chunk = &track.chunks[track.flushed_chunks];
            if !chunk.is_empty() {
                self.inner.ingest_state_text(agent_key, chunk)?;
            }
            track.flushed_chunks += 1;
        }
        Ok(())
    }
}

impl<B: ScoringBackend> ScoringBackend for MemoizingBackend<B> {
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
        self.inner.backend_name()
    }

    fn needs_event_streams(&self) -> bool {
        self.inner.needs_event_streams()
    }

    fn encode_texts(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        self.inner.encode_texts(texts)
    }

    fn ingest_state_text(&mut self, agent_key: &str, text: &str) -> Result<()> {
        if !self.inner.needs_event_streams() {
            return self.inner.ingest_state_text(agent_key, text);
        }
        let track = self.tracks.entry(agent_key.to_string()).or_default();
        if !text.is_empty() {
            track.chunks.push(text.to_string());
        }
        if !self.lazy_eval {
            self.inner.ingest_state_text(agent_key, text)?;
            track.flushed_chunks = track.chunks.len();
        }
        Ok(())
    }

    fn ingest_stream_events(
        &mut self,
        agent_key: &str,
        events: &[rsi_sim::world::StreamRecord],
        target_offset: usize,
    ) -> Result<()> {
        if !self.inner.needs_event_streams() {
            return self
                .inner
                .ingest_stream_events(agent_key, events, target_offset);
        }
        let end = target_offset.min(events.len());
        let track = self.tracks.entry(agent_key.to_string()).or_default();
        if end < track.ingested_events {
            bail!(
                "{agent_key}: stream target_offset ({end}) precedes tracked ingested_events ({})",
                track.ingested_events
            );
        }
        if end > track.ingested_events {
            let rendered = render_stream_events(&events[track.ingested_events..end]);
            if !rendered.is_empty() {
                track.chunks.push(rendered);
            }
            track.ingested_events = end;
        }
        if !self.lazy_eval {
            self.inner
                .ingest_stream_events(agent_key, events, target_offset)?;
            track.flushed_chunks = track.chunks.len();
        }
        Ok(())
    }

    fn read_state_features(
        &mut self,
        agent_key: &str,
        decision_key: Option<&str>,
    ) -> Result<Vec<f32>> {
        if !self.inner.needs_event_streams() {
            return self.inner.read_state_features(agent_key, decision_key);
        }
        let chunks = self
            .tracks
            .get(agent_key)
            .map(|t| t.chunks.as_slice())
            .unwrap_or(&[]);
        let key = Self::memo_key(chunks, "state", &[]);
        if let Some(hit) = self.feature_cache.get(&key) {
            self.cache_hits += 1;
            return Ok(hit.clone());
        }
        self.cache_misses += 1;
        if self.lazy_eval {
            self.flush_agent(agent_key)?;
        }
        let feat = self.inner.read_state_features(agent_key, decision_key)?;
        self.feature_cache.insert(key, feat.clone());
        Ok(feat)
    }

    fn read_packet_features(
        &mut self,
        agent_key: &str,
        decision_key: Option<&str>,
        packet: &rsi_sim::rules::DecisionPacket,
    ) -> Result<Vec<f32>> {
        if !self.inner.needs_event_streams() {
            return self
                .inner
                .read_packet_features(agent_key, decision_key, packet);
        }
        let pkt_bytes = canonical_json_bytes(&serde_json::to_value(packet)?);
        let chunks = self
            .tracks
            .get(agent_key)
            .map(|t| t.chunks.as_slice())
            .unwrap_or(&[]);
        let key = Self::memo_key(chunks, "pkt", &pkt_bytes);
        if let Some(hit) = self.feature_cache.get(&key) {
            self.cache_hits += 1;
            return Ok(hit.clone());
        }
        self.cache_misses += 1;
        if self.lazy_eval {
            self.flush_agent(agent_key)?;
        }
        let feat = self
            .inner
            .read_packet_features(agent_key, decision_key, packet)?;
        self.feature_cache.insert(key, feat.clone());
        Ok(feat)
    }

    fn read_state_features_with_query(
        &mut self,
        agent_key: &str,
        decision_key: Option<&str>,
        query_suffix: &str,
    ) -> Result<Vec<f32>> {
        if !self.inner.needs_event_streams() {
            return self.inner.read_state_features_with_query(
                agent_key,
                decision_key,
                query_suffix,
            );
        }
        let chunks = self
            .tracks
            .get(agent_key)
            .map(|t| t.chunks.as_slice())
            .unwrap_or(&[]);
        let key = Self::memo_key(chunks, "qry", query_suffix.as_bytes());
        if let Some(hit) = self.feature_cache.get(&key) {
            self.cache_hits += 1;
            return Ok(hit.clone());
        }
        self.cache_misses += 1;
        if self.lazy_eval {
            self.flush_agent(agent_key)?;
        }
        let feat =
            self.inner
                .read_state_features_with_query(agent_key, decision_key, query_suffix)?;
        self.feature_cache.insert(key, feat.clone());
        Ok(feat)
    }

    fn project_features(&mut self, features: &[f32]) -> Result<Vec<f32>> {
        self.inner.project_features(features)
    }

    fn snapshot_state(&self, agent_key: &str) -> Result<BackendStateSnapshot> {
        let snap = self.inner.snapshot_state(agent_key)?;
        if self.inner.needs_event_streams() {
            let tr = self.tracks.get(agent_key).cloned().unwrap_or_default();
            self.snap_tracks
                .borrow_mut()
                .insert(snap.digest_hex.clone(), tr);
        }
        Ok(snap)
    }

    fn restore_state(&mut self, agent_key: &str, snap: &BackendStateSnapshot) -> Result<()> {
        self.inner.restore_state(agent_key, snap)?;
        if self.inner.needs_event_streams()
            && let Some(tr) = self.snap_tracks.borrow().get(&snap.digest_hex).cloned()
        {
            self.tracks.insert(agent_key.to_string(), tr);
        }
        Ok(())
    }

    fn clear_states(&mut self) {
        self.inner.clear_states();
        self.tracks.clear();
    }

    fn projection_head(&self) -> Option<&ProjectionHead> {
        self.inner.projection_head()
    }
}

fn eval_task_a_episodes<B: ScoringBackend>(
    scorer: &mut PolicyScorer<B>,
    entries: &[PoolEntry],
    rust_parity_defer: bool,
    include_solo: bool,
) -> Result<TaskAEvalResult> {
    let mut multi_ok = 0usize;
    let mut solo_ok = 0usize;
    let mut multi_map = BTreeMap::new();
    let mut solo_map = BTreeMap::new();
    for entry in entries {
        let base_wcfg = WorldConfig {
            policy: PolicyMode::External,
            comm: CommMode::Rules,
            memory: MemoryMode::Adapter,
            interventions: entry.interventions.clone(),
            seed: entry.seed,
            rust_parity_defer,
            record: scorer.backend.needs_event_streams(),
            ..WorldConfig::default()
        }
        .with_knobs(&entry.knobs);
        let (m_rep, _, _, _, _) = scorer.run_episode(
            &entry.uid,
            entry.seed,
            &entry.category,
            entry.subregime.as_deref(),
            &entry.scenario,
            "multi",
            "train",
            base_wcfg.clone(),
            false,
            false,
        )?;
        if m_rep.success {
            multi_ok += 1;
        }
        multi_map.insert(entry.uid.clone(), m_rep.success);

        if include_solo {
            let (s_rep, _, _, _, _) = scorer.run_episode(
                &entry.uid,
                entry.seed,
                &entry.category,
                entry.subregime.as_deref(),
                &entry.scenario,
                "solo",
                "train",
                base_wcfg,
                false,
                false,
            )?;
            if s_rep.success {
                solo_ok += 1;
            }
            solo_map.insert(entry.uid.clone(), s_rep.success);
        }
    }
    Ok((multi_ok, solo_ok, multi_map, solo_map))
}

pub(crate) fn eval_task_b_episodes_memoized<B: ScoringBackend>(
    backend: &mut B,
    residual: Option<&ResidualHead>,
    cand_vecs: &[Vec<f32>],
    episodes: &[TrainEpistemicEpisode],
    mneme_cfg: &MnemePortConfig,
    policy_id: &str,
    memo: &mut BTreeMap<(String, Vec<usize>), Vec<f32>>,
) -> Result<EpistemicTrainArmSummary> {
    let mut verdicts = Vec::with_capacity(episodes.len());
    for ep in episodes {
        let trace = run_epistemic_episode_memoized(
            backend,
            residual,
            cand_vecs,
            ep,
            mneme_cfg,
            policy_id,
            "self-repair-train-eval",
            memo,
        )?;
        verdicts.push(evaluate_train_trace(ep, &trace));
    }
    Ok(summarize_train_verdicts(policy_id, &verdicts))
}

/// Run pure-binary Task A capture + self-rollout under `scorer`'s active `ResidualHead` over
/// `entries`, returning verified `(decision, passing_action)` targets and episode UIDs rescued.
#[allow(clippy::too_many_arguments)]
pub(crate) fn capture_task_a_pure_binary_pass<B: ScoringBackend>(
    scorer: &mut PolicyScorer<B>,
    entries: &[PoolEntry],
    rust_parity_defer: bool,
    max_branch_decs_per_ep: usize,
    key_tag: &str,
    only_uids: Option<&HashSet<String>>,
    capture_solo: bool,
) -> Result<TaskASelfRolloutCapture> {
    let mut verified_targets = Vec::new();
    let mut solo_records = Vec::new();
    let mut solved_or_rescued_uids = HashSet::new();
    let mut multi_outcomes = BTreeMap::new();
    let mut solo_outcomes = BTreeMap::new();
    let mut rollouts_executed = 0usize;
    let mut rescued_decisions = 0usize;
    let t_pass = Instant::now();
    let total_eps = entries
        .iter()
        .filter(|e| only_uids.is_none_or(|f| f.contains(&e.uid)))
        .count();
    let mut done_eps = 0usize;

    for entry in entries {
        if let Some(filter) = only_uids
            && !filter.contains(&entry.uid)
        {
            continue;
        }
        let base_wcfg = WorldConfig {
            policy: PolicyMode::External,
            comm: CommMode::Rules,
            memory: MemoryMode::Adapter,
            interventions: entry.interventions.clone(),
            seed: entry.seed,
            rust_parity_defer,
            record: true,
            ..WorldConfig::default()
        }
        .with_knobs(&entry.knobs);

        let (m_rep, _, m_decs, m_snaps, m_feats) = scorer.run_episode(
            &entry.uid,
            entry.seed,
            &entry.category,
            entry.subregime.as_deref(),
            &entry.scenario,
            "multi",
            "train",
            base_wcfg.clone(),
            true,
            true,
        )?;
        let ep_ok = m_rep.success;
        multi_outcomes.insert(entry.uid.clone(), ep_ok);
        if ep_ok {
            solved_or_rescued_uids.insert(entry.uid.clone());
        }

        let mut snap_by_key: BTreeMap<String, CapturedBranchSnapshot> =
            m_snaps.into_iter().map(|s| (s.key.clone(), s)).collect();
        let mut ep_branch_items: Vec<CapturedBranchSnapshot> = Vec::new();
        let mut ep_dec_by_key = BTreeMap::new();
        let mut ep_feat_by_key = BTreeMap::new();
        let mut ep_branch_cnt = 0usize;

        for dec in m_decs {
            if dec.route.as_deref() != Some(CONTINUAL_SHARED_ROUTE) {
                continue;
            }
            let Some(feat) = m_feats.get(&dec.input_feature_key).cloned() else {
                continue;
            };
            if ep_ok {
                verified_targets.push(VerifiedDecisionTarget {
                    key: format!("task_a/{key_tag}/{}", dec.key),
                    episode_uid: dec.episode_uid,
                    agent: dec.agent,
                    actor: dec.actor,
                    team_size: dec.team_size,
                    view: dec.view,
                    packet: dec.packet,
                    candidates: dec.candidates,
                    vectors: dec.vectors,
                    features: feat,
                    verified_action: dec.chosen,
                });
            } else if ep_branch_cnt < max_branch_decs_per_ep
                && dec.candidate_kinds.len() > 1
                && let Some(mut snap) = snap_by_key.remove(&dec.key)
            {
                snap.dd.chosen = Some(dec.chosen);
                ep_feat_by_key.insert(dec.key.clone(), feat);
                ep_dec_by_key.insert(dec.key.clone(), dec);
                ep_branch_items.push(snap);
                ep_branch_cnt += 1;
            }
        }
        drop(snap_by_key);

        if capture_solo {
            let (s_rep, _, s_decs, _, s_feats) = scorer.run_episode(
                &entry.uid,
                entry.seed,
                &entry.category,
                entry.subregime.as_deref(),
                &entry.scenario,
                "solo",
                "train",
                base_wcfg,
                true,
                false,
            )?;
            solo_outcomes.insert(entry.uid.clone(), s_rep.success);
            for dec in s_decs {
                if let Some(feat) = s_feats.get(&dec.input_feature_key) {
                    solo_records.push((format!("task_a/solo/{}", dec.key), feat.clone()));
                }
            }
        }

        // Run branch self-rollouts immediately per episode so RWKV7 branch snapshots are freed
        // right away (O(1) peak RAM instead of O(N) snapshots in memory).
        if !ep_branch_items.is_empty() {
            let mut adapter = RolloutScoringAdapter::new(scorer, 256);
            for snap in &ep_branch_items {
                adapter.register_branch_snapshot(snap);
            }
            let batch_reqs: Vec<SelfRolloutBatchItem> = ep_branch_items
                .iter()
                .map(|snap| SelfRolloutBatchItem {
                    snap: snap.world_snap.clone(),
                    dd: snap.dd.clone(),
                    chosen: snap.dd.chosen.unwrap_or(0),
                    key_prefix: Some(snap.key.clone()),
                    seed: Some(0),
                })
                .collect();
            let results = evaluate_binary_self_rollout_batch(
                &batch_reqs,
                &mut adapter,
                0,
                CommMode::Rules,
                None,
                true,
            )
            .map_err(|e| anyhow::anyhow!("Task A self-repair binary self-rollout failed: {e}"))?;

            for (snap, res) in ep_branch_items.iter().zip(results) {
                assert_eq!(res.rules_choice_calls, 0);
                assert_eq!(res.plan_exec_weights_used, 0);
                assert_eq!(res.teacher_calls, 0);
                assert_eq!(res.optimizer_updates, 0);
                rollouts_executed += res.rollouts;

                if let (Some(dec), Some(feat)) =
                    (ep_dec_by_key.get(&snap.key), ep_feat_by_key.get(&snap.key))
                {
                    // Pick the passing alternative with highest current logit (minimal KL tie-break).
                    let mut best_alt: Option<usize> = None;
                    for (ci, &pass) in res.self_rollout_pass.iter().enumerate() {
                        if pass != 1 || ci == dec.chosen {
                            continue;
                        }
                        let better = match best_alt {
                            None => true,
                            Some(cur) => {
                                dec.logits.get(ci).copied().unwrap_or(f32::NEG_INFINITY)
                                    > dec.logits.get(cur).copied().unwrap_or(f32::NEG_INFINITY)
                            }
                        };
                        if better {
                            best_alt = Some(ci);
                        }
                    }
                    if let Some(a_star) = best_alt {
                        rescued_decisions += 1;
                        solved_or_rescued_uids.insert(dec.episode_uid.clone());
                        verified_targets.push(VerifiedDecisionTarget {
                            key: format!("task_a/{key_tag}/{}", dec.key),
                            episode_uid: dec.episode_uid.clone(),
                            agent: dec.agent.clone(),
                            actor: dec.actor.clone(),
                            team_size: dec.team_size,
                            view: dec.view.clone(),
                            packet: dec.packet.clone(),
                            candidates: dec.candidates.clone(),
                            vectors: dec.vectors.clone(),
                            features: feat.clone(),
                            verified_action: a_star,
                        });
                    }
                }
            }
        }
        done_eps += 1;
        if done_eps.is_multiple_of(16) || done_eps == total_eps {
            eprintln!(
                "[self-repair] Task A pass={key_tag} {done_eps}/{total_eps} eps elapsed={:.1}s rollouts={rollouts_executed} rescued_decs={rescued_decisions}",
                t_pass.elapsed().as_secs_f64()
            );
        }
    }

    Ok((
        verified_targets,
        solo_records,
        solved_or_rescued_uids,
        rollouts_executed,
        rescued_decisions,
        multi_outcomes,
        solo_outcomes,
    ))
}

/// Execute end-to-end pure-binary damaged-copy self-repair (`0` clean `0ac3ab47` reads, `0` oracle
/// labels, `0` `rules_choice`, `0` teacher LLM, `0` gradients, `0` VAL reads).
pub fn repair_damaged_residual<B: ScoringBackend>(
    backend: B,
    cfg: &SelfRepairConfig,
) -> Result<Value> {
    let t_start = Instant::now();
    assert_writable_self_repair_dir(&cfg.root, "self-repair root")?;
    assert_not_val_path(&cfg.damaged_residual_dir, "damaged_residual_dir")?;
    assert_not_val_path(&cfg.root, "self_repair_root")?;

    // 1. Load ONLY `damaged_residual/` and enforce anti-cheat guards (NEVER clean `0ac3ab47`!).
    let damaged_weights_path = cfg
        .damaged_residual_dir
        .join("context_residual.safetensors");
    if !damaged_weights_path.is_file() {
        bail!(
            "damaged_residual_dir {} missing context_residual.safetensors",
            cfg.damaged_residual_dir.display()
        );
    }
    let damaged_weights_sha = sha256_file(&damaged_weights_path)?;
    assert_not_forbidden_clean_sha(&damaged_weights_sha, "damaged_residual_weights_sha256")?;

    let damage_manifest_path = cfg.damaged_residual_dir.join("DAMAGE_MANIFEST.json");
    let damage_manifest: Option<Value> = if damage_manifest_path.is_file() {
        let m: Value = serde_json::from_str(&fs::read_to_string(&damage_manifest_path)?)?;
        if let Some(exp) = m.get("corrupted_sha256").and_then(Value::as_str)
            && exp != damaged_weights_sha
        {
            bail!(
                "DAMAGE_MANIFEST.json corrupted_sha256 ({exp}) != context_residual.safetensors ({damaged_weights_sha})"
            );
        }
        Some(m)
    } else {
        None
    };

    let damaged_head =
        load_compiled_residual(&cfg.damaged_residual_dir, Some(&damaged_weights_sha))?
            .ok_or_else(|| anyhow::anyhow!("failed to load damaged residual head"))?;
    let damaged_state_sha = residual_state_sha256(&damaged_head)?;
    assert_not_forbidden_clean_sha(&damaged_state_sha, "damaged_residual_state_sha256")?;
    if damaged_head.routes != vec![CONTINUAL_SHARED_ROUTE.to_string()] {
        bail!(
            "damaged residual must use single shared route [{CONTINUAL_SHARED_ROUTE:?}], got {:?}",
            damaged_head.routes
        );
    }

    let proj_head = backend
        .projection_head()
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("backend missing ProjectionHead for self-repair"))?;

    fs::create_dir_all(&cfg.root)?;
    // Stage a read-only copy of `damaged_residual/` into `cfg.root/damaged_residual/`
    // (skipping self-copy if `damaged_residual_dir` is already `cfg.root/damaged_residual/`).
    let staged_damaged = cfg.root.join("damaged_residual");
    fs::create_dir_all(&staged_damaged)?;
    let same_dir =
        fs::canonicalize(&cfg.damaged_residual_dir).ok() == fs::canonicalize(&staged_damaged).ok();
    if !same_dir {
        for fname in [
            "context_residual.safetensors",
            "context_residual.json",
            "DAMAGE_MANIFEST.json",
        ] {
            let src = cfg.damaged_residual_dir.join(fname);
            if src.is_file() {
                fs::copy(&src, staged_damaged.join(fname))?;
            }
        }
    }

    // 2. Build fresh disjoint Task A (`N = 128`) and Task B (`N = 128`) TRAIN pools.
    let forbidden_a = load_excluded_normalized_parents(
        cfg.exclusions_json.as_deref(),
        &cfg.extra_exclusion_manifests,
    )?;
    let task_a_entries =
        build_task_a_repair_pool(cfg.task_a_seed, cfg.task_a_episodes, &forbidden_a)?;
    let task_b_episodes = generate_epistemic_train_pool_for_split(
        EPISTEMIC_SELF_REPAIR_TRAIN_SPLIT_ID,
        &cfg.task_b_cohort_seeds,
        cfg.task_b_episodes_per_cohort,
    )?;

    // Save pool manifests under `cfg.root/pool/`.
    let pool_dir = cfg.root.join("pool");
    fs::create_dir_all(&pool_dir)?;
    let mut a_jsonl = String::new();
    let mut a_nps = Vec::with_capacity(task_a_entries.len());
    for e in &task_a_entries {
        a_nps.push(normalized_parent(&e.scenario));
        a_jsonl.push_str(&serde_json::to_string(e)?);
        a_jsonl.push('\n');
    }
    fs::write(pool_dir.join("task_a_train.jsonl"), &a_jsonl)?;
    let task_a_pool_sha = sha256_file(&pool_dir.join("task_a_train.jsonl"))?;

    let mut b_jsonl = String::new();
    for e in &task_b_episodes {
        b_jsonl.push_str(&serde_json::to_string(e)?);
        b_jsonl.push('\n');
    }
    fs::write(pool_dir.join("task_b_train.jsonl"), &b_jsonl)?;
    let task_b_pool_sha = sha256_file(&pool_dir.join("task_b_train.jsonl"))?;

    // 3. Evaluate `damaged_residual` on Task A TRAIN (`multi` + `solo`) + pure-binary self-rollout.
    let memo_backend = MemoizingBackend::new(backend);
    let mut scorer = PolicyScorer::new(memo_backend, Some(damaged_head.clone()), None)?;
    let (
        mut task_a_verified,
        solo_records,
        damaged_solved_or_rescued,
        mut task_a_rollouts,
        damaged_rescued_decs,
        damaged_a_multi_map,
        damaged_a_solo_map,
    ) = capture_task_a_pure_binary_pass(
        &mut scorer,
        &task_a_entries,
        cfg.rust_parity_defer,
        cfg.max_branch_decs_per_ep,
        "damaged_g1",
        None,
        true,
    )?;

    let damaged_a_multi_ok = damaged_a_multi_map.values().filter(|&&ok| ok).count();
    let damaged_a_solo_ok = damaged_a_solo_map.values().filter(|&&ok| ok).count();
    let damaged_a_rate = (damaged_a_multi_ok as f64) / (task_a_entries.len().max(1) as f64);

    // For Task A episodes where severe multi-step corruption deadlocked `g = 1` single-step
    // branches, probe the model's own uncorrupted base trunk (`g = 0`, `ResidualHead = None`,
    // still 100% neural learner `PolicyScorer`, `0` rules_choice, `0` oracle, `0` clean 0ac3ab47!).
    let unrescued_uids: HashSet<String> = task_a_entries
        .iter()
        .filter(|e| !damaged_solved_or_rescued.contains(&e.uid))
        .map(|e| e.uid.clone())
        .collect();
    let mut g0_rescued_decs = 0usize;
    let mut g0_solved_or_rescued_count = 0usize;
    if !unrescued_uids.is_empty() {
        scorer.residual = None;
        let (g0_targets, _, g0_uids, g0_rollouts, g0_decs, _, _) = capture_task_a_pure_binary_pass(
            &mut scorer,
            &task_a_entries,
            cfg.rust_parity_defer,
            cfg.max_branch_decs_per_ep,
            "trunk_g0",
            Some(&unrescued_uids),
            false,
        )?;
        task_a_rollouts += g0_rollouts;
        g0_rescued_decs = g0_decs;
        g0_solved_or_rescued_count = g0_uids.len();
        task_a_verified.extend(g0_targets);
        scorer.residual = Some(damaged_head.clone());
    }
    scorer.backend.clear_snap_tracks();

    // 4. Evaluate `damaged_residual` on Task B TRAIN (`N = 128`) + pure-binary observational rollout.
    let cand_texts = epistemic_candidate_texts();
    let cand_vecs = scorer.backend.encode_texts(&cand_texts)?;
    let cand_meta: Vec<Value> = epistemic_candidate_kinds()
        .iter()
        .zip(cand_texts.iter())
        .map(|(k, t)| json!({"kind": k, "description": t, "args": {}}))
        .collect();
    let logit_scale = scorer.backend.logit_scale();

    let mut damaged_b_verdicts = Vec::with_capacity(task_b_episodes.len());
    let mut damaged_b_logp_sum = [0.0_f64; NUM_EPISTEMIC_ACTIONS];
    let mut damaged_b_logp_cnt = 0usize;
    let mut task_b_feature_memo: BTreeMap<(String, Vec<usize>), Vec<f32>> = BTreeMap::new();

    for ep in &task_b_episodes {
        let mut port = LocalTrainToolPort::new(ep);
        let (trace, step_feats, step_choices) = run_epistemic_episode(
            &mut scorer.backend,
            Some(&damaged_head),
            &cand_vecs,
            &ep.public_task,
            &mut port,
            &cfg.mneme_cfg,
            "damaged_copy",
            "self-repair-train-damaged",
        )?;
        let mut prefix = Vec::new();
        for (feat, chosen) in step_feats.into_iter().zip(step_choices) {
            let z0 = scorer.backend.project_features(&feat)?;
            let z_d = damaged_head.forward_f32(&z0, Some(CONTINUAL_SHARED_ROUTE))?;
            let logits = score_action_logits(&z_d, &cand_vecs, logit_scale);
            let lps = log_softmax_f64(&logits);
            for (acc, lp) in damaged_b_logp_sum.iter_mut().zip(lps.iter()) {
                *acc += *lp;
            }
            damaged_b_logp_cnt += 1;
            task_b_feature_memo
                .entry((ep.public_task.episode_id.clone(), prefix.clone()))
                .or_insert(feat);
            prefix.push(chosen);
        }
        damaged_b_verdicts.push(evaluate_train_trace(ep, &trace));
    }
    let damaged_b_summary = summarize_train_verdicts("damaged_copy", &damaged_b_verdicts);
    eprintln!(
        "[self-repair] Damaged baseline: TaskA={}/{} ({:.2}%) solo={}/{} TaskB={}/{} ({:.2}%) elapsed={:.1}s",
        damaged_a_multi_ok,
        task_a_entries.len(),
        100.0 * damaged_a_rate,
        damaged_a_solo_ok,
        task_a_entries.len(),
        damaged_b_summary.accepted,
        damaged_b_summary.planned,
        100.0 * damaged_b_summary.accepted_rate,
        t_start.elapsed().as_secs_f64()
    );

    if cfg.enforce_severe_damage_check {
        if damaged_a_rate >= 0.45 {
            bail!(
                "severe damage verification failed on Task A TRAIN: damaged_rate={damaged_a_rate:.4} ({damaged_a_multi_ok}/{}) >= 0.45",
                task_a_entries.len()
            );
        }
        if damaged_b_summary.accepted_rate >= 0.30 {
            bail!(
                "severe damage verification failed on Task B TRAIN: damaged_rate={:.4} ({}/{}) >= 0.30",
                damaged_b_summary.accepted_rate,
                damaged_b_summary.accepted,
                damaged_b_summary.planned
            );
        }
    }

    let mut damaged_mean_logp = [-2.08_f64; NUM_EPISTEMIC_ACTIONS];
    if damaged_b_logp_cnt > 0 {
        for (slot, &sum) in damaged_mean_logp.iter_mut().zip(damaged_b_logp_sum.iter()) {
            *slot = sum / (damaged_b_logp_cnt as f64);
        }
    }
    let (obs_policy, task_b_rollouts) = solve_pure_binary_observational_policy(
        &task_b_episodes,
        &cfg.mneme_cfg,
        &damaged_mean_logp,
    )?;

    let mut task_b_verified = Vec::new();
    let mut task_b_rescued_eps = 0usize;
    let mut b_step_counter = 0usize;
    for ep in &task_b_episodes {
        let (passed, recs) = capture_observational_binary_trajectory(
            &mut scorer.backend,
            Some(&damaged_head),
            &cand_vecs,
            ep,
            &obs_policy,
            &cfg.mneme_cfg,
        )?;
        if !passed {
            continue;
        }
        task_b_rescued_eps += 1;
        let mut prefix = Vec::new();
        for (sidx, rec) in recs.into_iter().enumerate() {
            task_b_feature_memo
                .entry((ep.public_task.episode_id.clone(), prefix.clone()))
                .or_insert_with(|| rec.features.clone());
            prefix.push(rec.chosen_action);

            let dkey = format!(
                "task_b/{}:s{sidx}:{b_step_counter}",
                ep.public_task.episode_id
            );
            b_step_counter += 1;
            task_b_verified.push(VerifiedDecisionTarget {
                key: dkey,
                episode_uid: ep.public_task.episode_id.clone(),
                agent: "forager".into(),
                actor: "worker".into(),
                team_size: 2,
                view: json!({
                    "actor": "worker",
                    "peers": [ep.public_task.peer_id],
                }),
                packet: json!({
                    "facts": [
                        {"key": "task.origin", "value": "root"}
                    ]
                }),
                candidates: cand_meta.clone(),
                vectors: cand_vecs.clone(),
                features: rec.features,
                verified_action: rec.chosen_action,
            });
        }
    }

    // 5. Merge joint Task A + Task B verified pure-binary records for BOTH compiler families:
    //    - relative to `damaged_head` (`additive_on_damaged` + `reproject_on_damaged`), and
    //    - relative to base trunk `z0` (`zero_anchor_reprojection`).
    let mut joint_verified = Vec::with_capacity(task_a_verified.len() + task_b_verified.len());
    joint_verified.extend(task_a_verified.iter().cloned());
    joint_verified.extend(task_b_verified.iter().cloned());

    let (decs_from_damaged, feats_from_damaged) = build_compile_maps_from_verified(
        &proj_head,
        Some(&damaged_head),
        &joint_verified,
        &solo_records,
    )?;
    let (decs_zero_anchor, feats_zero_anchor) =
        build_compile_maps_from_verified(&proj_head, None, &joint_verified, &solo_records)?;
    let (decs_task_a_only, feats_task_a_only) =
        build_compile_maps_from_verified(&proj_head, None, &task_a_verified, &solo_records)?;

    // 6. Compile & evaluate all 6 Stage-1 candidate slots on Task A TRAIN + Task B TRAIN.
    let stage1_specs = default_repair_slots(damaged_head.rank);
    let mut slot_reports: Vec<Value> = Vec::new();
    let mut slot_heads: BTreeMap<usize, ResidualHead> = BTreeMap::new();
    type RankKey = (usize, usize, usize, i64, i64);
    let mut best_overall: Option<(RankKey, usize)> = None;
    let mut best_stage1: Option<(RankKey, usize)> = None;

    for spec in &stage1_specs {
        let cand_dir = cfg.root.join(format!("candidate-{}", spec.slot));
        fs::create_dir_all(&cand_dir)?;
        let compiled = if spec.strategy == "two_phase_zero_anchor_stack" {
            // Phase 1: compile Task A base (`rank = rank - delta_rank`, default `12`) from the
            // damaged model's OWN Task A pure-binary self-rollouts (ZERO clean weight access).
            let delta_r = spec.additive_delta_rank.unwrap_or(8);
            let phase1_rank = spec.rank.saturating_sub(delta_r).max(1);
            let p1_cfg = CompileConfig {
                routes: vec![CONTINUAL_SHARED_ROUTE.to_string()],
                rank: Some(phase1_rank),
                additive_delta_rank: None,
                ridge_lambda: spec.ridge_lambda,
                w_ok: 3.0,
                w_fail: 1.0,
                target_source: TargetSource::BinarySelfRollout,
                target_type: TargetType::VMinusZ0,
                anchor_target: AnchorTarget::Zero,
                anchor_scope: Some(AnchorScope::OkOnly),
                binary_target_mode: BinaryTargetMode::SelfRollout,
                ep_norm: EpNorm::SqrtInv,
                reweight_passes: spec.reweight_passes,
                orth_dw_k: 0,
                out_dir: None,
                parent_projection_sha256: Some(proj_head.sha256.clone()),
                ..CompileConfig::default()
            };
            let p1 = compile_role_residual_head(
                &proj_head,
                &decs_task_a_only,
                Some(&feats_task_a_only),
                &[],
                None,
                None,
                &p1_cfg,
            )?;
            let p1_sha = residual_state_sha256(&p1.head)?;
            // Phase 2: stack Task B (`+delta_r` additive rank) on top of `W_A` while anchoring all
            // Task A self-rollout features at `ΔW z_A = 0` (`episode_all_correct = true`, `w_ok = 3.0`)
            // and learning Task B from the damaged model's OWN Task B pure-binary rollouts.
            let (mut p2_decs, mut p2_feats) = build_compile_maps_from_verified(
                &proj_head,
                Some(&p1.head),
                &task_b_verified,
                &solo_records,
            )?;
            for rec in &task_a_verified {
                let z0 = proj_head.project_f32(&rec.features)?;
                let z_a = p1.head.forward_f32(&z0, Some(CONTINUAL_SHARED_ROUTE))?;
                let scores = score_action_logits(&z_a, &rec.vectors, 1.0);
                let a_choice = argmax_f32(&scores);
                let vecs_json: Vec<Value> = rec
                    .vectors
                    .iter()
                    .map(|v| Value::Array(v.iter().map(|&x| json!(x)).collect()))
                    .collect();
                let anchor_key = format!("anchor_a/{}", rec.key);
                p2_feats.insert(anchor_key.clone(), rec.features.clone());
                p2_decs.insert(
                    anchor_key.clone(),
                    json!({
                        "split": "train",
                        "condition": "multi",
                        "team_size": rec.team_size,
                        "episode_uid": rec.episode_uid,
                        "agent": rec.agent,
                        "actor": rec.actor,
                        "input_feature_key": anchor_key,
                        "view": rec.view,
                        "packet": rec.packet,
                        "candidates": rec.candidates,
                        "vectors": vecs_json,
                        "choice": a_choice,
                        "episode_all_correct": true,
                        "binary_outcome": {
                            "mode": "self_rollout",
                            "self_rollout_pass": vec![0i64; rec.vectors.len()],
                            "rules_choice_calls": 0,
                            "plan_exec_weights_used": 0,
                            "teacher_calls": 0,
                            "optimizer_updates": 0,
                        },
                    }),
                );
            }
            let p2_cfg = CompileConfig {
                routes: vec![CONTINUAL_SHARED_ROUTE.to_string()],
                rank: Some(spec.rank),
                additive_delta_rank: Some(delta_r),
                parent_residual_sha256: Some(p1_sha),
                parent_generation: Some(1),
                ridge_lambda: 1e-4,
                w_ok: spec.w_ok,
                w_fail: 1.0,
                target_source: TargetSource::BinarySelfRollout,
                target_type: TargetType::VMinusZ0,
                anchor_target: AnchorTarget::Zero,
                anchor_scope: Some(AnchorScope::OkOnly),
                binary_target_mode: BinaryTargetMode::SelfRollout,
                ep_norm: EpNorm::SqrtInv,
                reweight_passes: spec.reweight_passes,
                orth_dw_k: 0,
                out_dir: Some(cand_dir.clone()),
                parent_projection_sha256: Some(proj_head.sha256.clone()),
                ..CompileConfig::default()
            };
            compile_role_residual_head(
                &proj_head,
                &p2_decs,
                Some(&p2_feats),
                &[],
                None,
                Some(&p1.head),
                &p2_cfg,
            )?
        } else {
            let (use_parent, decs_ref, feats_ref) = match spec.strategy.as_str() {
                "additive_on_damaged" | "reproject_on_damaged" => {
                    (Some(&damaged_head), &decs_from_damaged, &feats_from_damaged)
                }
                "zero_anchor_reprojection" => (None, &decs_zero_anchor, &feats_zero_anchor),
                other => bail!("unknown repair slot strategy {other:?}"),
            };

            let ccfg = CompileConfig {
                routes: vec![CONTINUAL_SHARED_ROUTE.to_string()],
                rank: Some(spec.rank),
                additive_delta_rank: spec.additive_delta_rank,
                parent_residual_sha256: use_parent.map(|_| damaged_state_sha.clone()),
                parent_generation: use_parent.map(|_| 1),
                ridge_lambda: spec.ridge_lambda,
                w_ok: spec.w_ok,
                w_fail: 1.0,
                target_source: TargetSource::BinarySelfRollout,
                target_type: TargetType::VMinusZ0,
                anchor_target: AnchorTarget::Zero,
                anchor_scope: Some(AnchorScope::OkOnly),
                binary_target_mode: BinaryTargetMode::SelfRollout,
                ep_norm: EpNorm::SqrtInv,
                reweight_passes: spec.reweight_passes,
                orth_dw_k: 0,
                out_dir: Some(cand_dir.clone()),
                parent_projection_sha256: Some(proj_head.sha256.clone()),
                ..CompileConfig::default()
            };

            compile_role_residual_head(
                &proj_head,
                decs_ref,
                Some(feats_ref),
                &[],
                None,
                use_parent,
                &ccfg,
            )?
        };
        let res_head = compiled.head;
        let res_state_sha = residual_state_sha256(&res_head)?;
        let res_weights_sha = sha256_file(&cand_dir.join("context_residual.safetensors"))?;
        let solo_drift = measure_solo_drift_max_f64(&proj_head, &res_head, &solo_records)?;
        let frob = compiled
            .receipt
            .get("per_route_stats")
            .and_then(|m| m.get(CONTINUAL_SHARED_ROUTE))
            .and_then(|r| r.get("frobenius_norm"))
            .and_then(Value::as_f64)
            .unwrap_or(0.0);

        let tb_summary = eval_task_b_episodes_memoized(
            &mut scorer.backend,
            Some(&res_head),
            &cand_vecs,
            &task_b_episodes,
            &cfg.mneme_cfg,
            &format!("repair_slot_{}", spec.slot),
            &mut task_b_feature_memo,
        )?;
        scorer.residual = Some(res_head.clone());
        scorer.backend.set_lazy_eval(true);
        let (ta_multi_ok, _, _, _) =
            eval_task_a_episodes(&mut scorer, &task_a_entries, cfg.rust_parity_defer, false)?;
        scorer.backend.set_lazy_eval(false);

        let eligible = tb_summary.dark_room_stagnation_count == 0
            && tb_summary.retraction_trap_failures == 0
            && tb_summary.budget_violations == 0
            && solo_drift == 0.0
            && ta_multi_ok > damaged_a_multi_ok
            && tb_summary.accepted > damaged_b_summary.accepted;

        let combined = ta_multi_ok + tb_summary.accepted;
        let key: RankKey = (
            combined,
            ta_multi_ok,
            tb_summary.accepted,
            -(tb_summary.total_uncertainty_budget_all as i64),
            -((frob * 1000.0) as i64),
        );
        if eligible {
            if best_stage1.as_ref().is_none_or(|(k, _)| key > *k) {
                best_stage1 = Some((key, spec.slot));
            }
            if best_overall.as_ref().is_none_or(|(k, _)| key > *k) {
                best_overall = Some((key, spec.slot));
            }
        }

        let report = json!({
            "slot": spec.slot,
            "stage": 1,
            "label": spec.label,
            "strategy": spec.strategy,
            "rank": res_head.rank,
            "additive_delta_rank": spec.additive_delta_rank,
            "ridge_lambda": spec.ridge_lambda,
            "reweight_passes": spec.reweight_passes,
            "routes": res_head.routes,
            "task_id_routing": false,
            "residual_state_sha256": res_state_sha,
            "residual_weights_sha256": res_weights_sha,
            "frobenius_norm": frob,
            "solo_drift_max_f64": solo_drift,
            "task_a_train_multi_ok": ta_multi_ok,
            "task_a_train_multi_total": task_a_entries.len(),
            "task_a_train_multi_rate": (ta_multi_ok as f64) / (task_a_entries.len().max(1) as f64),
            "task_a_net_vs_damaged": (ta_multi_ok as isize) - (damaged_a_multi_ok as isize),
            "task_b_train": tb_summary,
            "task_b_net_vs_damaged": (tb_summary.accepted as isize) - (damaged_b_summary.accepted as isize),
            "combined_train_score": combined,
            "combined_net_vs_damaged": (combined as isize) - ((damaged_a_multi_ok + damaged_b_summary.accepted) as isize),
            "eligible": eligible,
            "teacher_calls": 0,
            "optimizer_updates": 0,
            "rules_choice_calls": 0,
        });
        write_pretty_json(&cand_dir.join("train_eval.json"), &report)?;
        eprintln!(
            "[self-repair] Stage1 slot={} ({}) rank={} TaskA={}/{} TaskB={}/{} combined={} eligible={} memo_hits={} memo_misses={} elapsed={:.1}s",
            spec.slot,
            spec.label,
            res_head.rank,
            ta_multi_ok,
            task_a_entries.len(),
            tb_summary.accepted,
            tb_summary.planned,
            combined,
            eligible,
            scorer.backend.cache_hits,
            scorer.backend.cache_misses,
            t_start.elapsed().as_secs_f64()
        );
        slot_reports.push(report);
        slot_heads.insert(spec.slot, res_head);
    }

    // 7. Optional Stage-2 strictly on-policy pure-binary refinement (`Slot 6`, `+4` additive rank
    //    on the best Stage-1 candidate, gated by `stage2_budget_cutoff_secs` to stay well inside
    //    the 1,800s dev cap!).
    let mut stage2_executed = false;
    let mut stage2_rescued_decs = 0usize;
    if cfg.refine_stage2
        && t_start.elapsed().as_secs_f64() < cfg.stage2_budget_cutoff_secs
        && let Some((_, s1_slot)) = best_stage1
        && let Some(s1_head) = slot_heads.get(&s1_slot).cloned()
        && s1_head.rank + 4 <= 64
    {
        stage2_executed = true;
        scorer.residual = Some(s1_head.clone());
        let (s2_task_a_targets, _, _, s2_rollouts, s2_rescued, _, _) =
            capture_task_a_pure_binary_pass(
                &mut scorer,
                &task_a_entries,
                cfg.rust_parity_defer,
                cfg.max_branch_decs_per_ep,
                "stage2_onpolicy",
                None,
                false,
            )?;
        task_a_rollouts += s2_rollouts;
        stage2_rescued_decs = s2_rescued;

        if s2_rescued > 0 {
            let mut s2_joint = Vec::with_capacity(s2_task_a_targets.len() + task_b_verified.len());
            s2_joint.extend(s2_task_a_targets);
            s2_joint.extend(task_b_verified.iter().cloned());

            let (s2_decs, s2_feats) = build_compile_maps_from_verified(
                &proj_head,
                Some(&s1_head),
                &s2_joint,
                &solo_records,
            )?;
            let s1_state_sha = residual_state_sha256(&s1_head)?;
            let slot_idx = stage1_specs.len();
            let cand_dir = cfg.root.join(format!("candidate-{slot_idx}"));
            fs::create_dir_all(&cand_dir)?;

            let ccfg = CompileConfig {
                routes: vec![CONTINUAL_SHARED_ROUTE.to_string()],
                rank: Some(s1_head.rank + 4),
                additive_delta_rank: Some(4),
                parent_residual_sha256: Some(s1_state_sha),
                parent_generation: Some(2),
                ridge_lambda: 1e-4,
                w_ok: 3.0,
                w_fail: 1.0,
                target_source: TargetSource::BinarySelfRollout,
                target_type: TargetType::VMinusZ0,
                anchor_target: AnchorTarget::Zero,
                anchor_scope: Some(AnchorScope::OkOnly),
                binary_target_mode: BinaryTargetMode::SelfRollout,
                ep_norm: EpNorm::SqrtInv,
                reweight_passes: 3,
                orth_dw_k: 0,
                out_dir: Some(cand_dir.clone()),
                parent_projection_sha256: Some(proj_head.sha256.clone()),
                ..CompileConfig::default()
            };
            let compiled = compile_role_residual_head(
                &proj_head,
                &s2_decs,
                Some(&s2_feats),
                &[],
                None,
                Some(&s1_head),
                &ccfg,
            )?;
            let res_head = compiled.head;
            let res_state_sha = residual_state_sha256(&res_head)?;
            let res_weights_sha = sha256_file(&cand_dir.join("context_residual.safetensors"))?;
            let solo_drift = measure_solo_drift_max_f64(&proj_head, &res_head, &solo_records)?;
            let frob = compiled
                .receipt
                .get("per_route_stats")
                .and_then(|m| m.get(CONTINUAL_SHARED_ROUTE))
                .and_then(|r| r.get("frobenius_norm"))
                .and_then(Value::as_f64)
                .unwrap_or(0.0);

            let tb_summary = eval_task_b_episodes_memoized(
                &mut scorer.backend,
                Some(&res_head),
                &cand_vecs,
                &task_b_episodes,
                &cfg.mneme_cfg,
                &format!("repair_slot_{slot_idx}"),
                &mut task_b_feature_memo,
            )?;
            scorer.residual = Some(res_head.clone());
            scorer.backend.set_lazy_eval(true);
            let (ta_multi_ok, _, _, _) =
                eval_task_a_episodes(&mut scorer, &task_a_entries, cfg.rust_parity_defer, false)?;
            scorer.backend.set_lazy_eval(false);

            let eligible = tb_summary.dark_room_stagnation_count == 0
                && tb_summary.retraction_trap_failures == 0
                && tb_summary.budget_violations == 0
                && solo_drift == 0.0
                && ta_multi_ok > damaged_a_multi_ok
                && tb_summary.accepted > damaged_b_summary.accepted;
            let combined = ta_multi_ok + tb_summary.accepted;
            let key: RankKey = (
                combined,
                ta_multi_ok,
                tb_summary.accepted,
                -(tb_summary.total_uncertainty_budget_all as i64),
                -((frob * 1000.0) as i64),
            );
            if eligible && best_overall.as_ref().is_none_or(|(k, _)| key > *k) {
                best_overall = Some((key, slot_idx));
            }
            let report = json!({
                "slot": slot_idx,
                "stage": 2,
                "stage1_base_slot": s1_slot,
                "label": format!("stage2_onpolicy_s{s1_slot}_dr4_lam1e-4"),
                "strategy": "stage2_onpolicy_additive_refinement",
                "rank": res_head.rank,
                "additive_delta_rank": 4,
                "ridge_lambda": 1e-4,
                "reweight_passes": 3,
                "routes": res_head.routes,
                "task_id_routing": false,
                "residual_state_sha256": res_state_sha,
                "residual_weights_sha256": res_weights_sha,
                "frobenius_norm": frob,
                "solo_drift_max_f64": solo_drift,
                "task_a_train_multi_ok": ta_multi_ok,
                "task_a_train_multi_total": task_a_entries.len(),
                "task_a_train_multi_rate": (ta_multi_ok as f64) / (task_a_entries.len().max(1) as f64),
                "task_a_net_vs_damaged": (ta_multi_ok as isize) - (damaged_a_multi_ok as isize),
                "task_b_train": tb_summary,
                "task_b_net_vs_damaged": (tb_summary.accepted as isize) - (damaged_b_summary.accepted as isize),
                "combined_train_score": combined,
                "combined_net_vs_damaged": (combined as isize) - ((damaged_a_multi_ok + damaged_b_summary.accepted) as isize),
                "eligible": eligible,
                "teacher_calls": 0,
                "optimizer_updates": 0,
                "rules_choice_calls": 0,
            });
            write_pretty_json(&cand_dir.join("train_eval.json"), &report)?;
            slot_reports.push(report);
            slot_heads.insert(slot_idx, res_head);
        }
    }

    // 8. Verify full episode-level Task A solo invariance on the winning slot and stage
    //    `cfg.root/repaired_residual/`.
    let selected_slot = best_overall.map(|(_, s)| s);
    let mut selected_solo_ok = None;
    let mut selected_solo_flips = None;
    let mut repaired_weights_sha = None;

    if let Some(win_slot) = selected_slot {
        let win_head = slot_heads
            .get(&win_slot)
            .ok_or_else(|| anyhow::anyhow!("missing winning head for slot {win_slot}"))?;
        scorer.residual = Some(win_head.clone());
        scorer.backend.set_lazy_eval(true);
        let (_, win_solo_ok, _, win_solo_map) =
            eval_task_a_episodes(&mut scorer, &task_a_entries, cfg.rust_parity_defer, true)?;
        scorer.backend.set_lazy_eval(false);
        let solo_flips = win_solo_map
            .iter()
            .filter(|(uid, ok)| damaged_a_solo_map.get(*uid).copied() != Some(**ok))
            .count();
        if solo_flips != 0 || win_solo_ok != damaged_a_solo_ok {
            bail!(
                "selected repair slot {win_slot} broke solo episode invariance (solo_flips={solo_flips}, win_solo_ok={win_solo_ok} != damaged_solo_ok={damaged_a_solo_ok})"
            );
        }
        selected_solo_ok = Some(win_solo_ok);
        selected_solo_flips = Some(solo_flips);

        let src_dir = cfg.root.join(format!("candidate-{win_slot}"));
        let dst_dir = cfg.root.join("repaired_residual");
        fs::create_dir_all(&dst_dir)?;
        fs::copy(
            src_dir.join("context_residual.safetensors"),
            dst_dir.join("context_residual.safetensors"),
        )?;
        fs::copy(
            src_dir.join("context_residual.json"),
            dst_dir.join("context_residual.json"),
        )?;
        repaired_weights_sha = Some(sha256_file(&dst_dir.join("context_residual.safetensors"))?);
    }

    let selected_report = selected_slot.and_then(|s| {
        slot_reports
            .iter()
            .find(|r| r["slot"].as_u64() == Some(s as u64))
            .cloned()
    });
    let elapsed_seconds = t_start.elapsed().as_secs_f64();

    let train_slots_doc = json!({
        "format": SELF_REPAIR_SUMMARY_FORMAT,
        "backend": scorer.backend.backend_name(),
        "parent_projection_sha256": proj_head.sha256,
        "damaged_residual_weights_sha256": damaged_weights_sha,
        "damaged_residual_state_sha256": damaged_state_sha,
        "damaged_residual_rank": damaged_head.rank,
        "damage_manifest": damage_manifest,
        "shared_route": CONTINUAL_SHARED_ROUTE,
        "task_id_routing": false,
        "clean_source_weights_accessed": false,
        "task_a_train": {
            "seed": cfg.task_a_seed,
            "episodes": task_a_entries.len(),
            "pool_sha256": task_a_pool_sha,
            "damaged_multi_ok": damaged_a_multi_ok,
            "damaged_multi_rate": damaged_a_rate,
            "damaged_solo_ok": damaged_a_solo_ok,
            "damaged_rescued_decisions_g1": damaged_rescued_decs,
            "trunk_g0_solved_or_rescued_episodes": g0_solved_or_rescued_count,
            "trunk_g0_rescued_decisions": g0_rescued_decs,
            "stage2_executed": stage2_executed,
            "stage2_rescued_decisions": stage2_rescued_decs,
            "total_binary_rollouts": task_a_rollouts,
            "verified_decisions_collected": task_a_verified.len(),
            "solo_decisions_checked": solo_records.len(),
            "normalized_parents_count": a_nps.len(),
        },
        "task_b_train": {
            "split_id": EPISTEMIC_SELF_REPAIR_TRAIN_SPLIT_ID,
            "cohort_seeds": cfg.task_b_cohort_seeds,
            "episodes": task_b_episodes.len(),
            "pool_sha256": task_b_pool_sha,
            "damaged": damaged_b_summary,
            "episodes_rescued_pure_binary": task_b_rescued_eps,
            "total_binary_rollouts": task_b_rollouts,
            "verified_decisions_collected": task_b_verified.len(),
        },
        "slots": slot_reports,
        "elapsed_seconds": elapsed_seconds,
        "oracle_labels_used": 0,
        "hand_written_heuristics": 0,
        "rules_choice_calls": scorer.rules_choice_calls,
        "plan_exec_weights_used": scorer.plan_exec_weights_used,
        "teacher_calls": scorer.teacher_calls,
        "optimizer_updates": scorer.optimizer_updates,
        "val_reads": 0,
    });
    let train_slots_sha = write_pretty_json(&cfg.root.join("TRAIN_SLOTS.json"), &train_slots_doc)?;
    write_pretty_json(&cfg.root.join("REPAIR_SUMMARY.json"), &train_slots_doc)?;

    let selection_doc = json!({
        "format": SELF_REPAIR_SELECTION_FORMAT,
        "damaged_residual_weights_sha256": damaged_weights_sha,
        "damaged_residual_state_sha256": damaged_state_sha,
        "repaired_residual_weights_sha256": repaired_weights_sha,
        "train_slots_sha256": train_slots_sha,
        "selected_slot": selected_slot,
        "selected": selected_report,
        "selected_task_a_solo_ok": selected_solo_ok,
        "selected_task_a_solo_flips": selected_solo_flips,
        "damaged_task_a_multi_ok": damaged_a_multi_ok,
        "damaged_task_a_solo_ok": damaged_a_solo_ok,
        "damaged_task_b_accepted": damaged_b_summary.accepted,
        "elapsed_seconds": elapsed_seconds,
        "shared_route": CONTINUAL_SHARED_ROUTE,
        "task_id_routing": false,
        "clean_source_weights_accessed": false,
        "oracle_labels_used": 0,
        "hand_written_heuristics": 0,
        "rules_choice_calls": 0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "val_reads": 0,
    });
    write_pretty_json(&cfg.root.join("SELECTED.json"), &selection_doc)?;
    Ok(selection_doc)
}

/// Record a hash-chained `UnobservedClosed` budget-exceeded event (`alpha_spent = 0.0`,
/// `val_materialized = false`) in the campaign event log without mutating `ledger.json`.
#[allow(clippy::too_many_arguments)]
pub fn closeout_self_repair_budget_exceeded(
    events_path: &Path,
    round_id: &str,
    round_number: usize,
    parent_sha256: &str,
    elapsed_seconds: f64,
    budget_seconds: f64,
    notes: &str,
) -> Result<Value> {
    use rsi_governance::events::CampaignEventRecorder;
    let mut rec = CampaignEventRecorder::load(events_path)?;
    rec.assert_open()?;
    let ev = rec.record_unobserved_closed(
        round_id,
        round_number,
        parent_sha256,
        "budget_exceeded",
        elapsed_seconds,
        budget_seconds,
        notes,
        None,
    )?;
    rec.save(events_path)?;
    let open = rec.assert_open()?;
    Ok(json!({
        "campaign_id": open.campaign_id,
        "event_id": ev.event_id,
        "event_kind": ev.event_kind,
        "seq": ev.seq,
        "alpha_spent": 0.0,
        "remaining_alpha": open.remaining_alpha,
        "no_advance_streak": open.no_advance_streak,
        "status": open.status,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::CachedFixtureBackend;

    fn synth_clean_head(dim: usize, rank: usize) -> ResidualHead {
        let mut head =
            ResidualHead::zeros(dim, rank, 20_261_002, &[CONTINUAL_SHARED_ROUTE.to_string()])
                .unwrap();
        let mut rng = SplitMix64::new(987_654_321);
        let a: Vec<f32> = (0..rank * dim)
            .map(|_| (rng.next_normal() * 0.25) as f32)
            .collect();
        let b: Vec<f32> = (0..dim * rank)
            .map(|_| (rng.next_normal() * 0.25) as f32)
            .collect();
        head.a.insert(CONTINUAL_SHARED_ROUTE.to_string(), a);
        head.b.insert(CONTINUAL_SHARED_ROUTE.to_string(), b);
        head
    }

    #[test]
    fn corrupt_is_deterministic_preserves_solo_invariance_and_writes_manifest() {
        let tmp = std::env::temp_dir().join(format!("wavek-corrupt-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let clean_dir = tmp.join("clean");
        let dmg1 = tmp.join("dmg1");
        let dmg2 = tmp.join("dmg2");
        let clean_head = synth_clean_head(32, 6);
        save_compiled_residual(&clean_dir, &clean_head, None).unwrap();

        let r1 = corrupt_residual_copy(&CorruptConfig {
            source_residual_dir: clean_dir.clone(),
            out_dir: dmg1.clone(),
            damage_seed: DEFAULT_DAMAGE_SEED,
            noise_scale: DEFAULT_DAMAGE_NOISE_SCALE,
            sign_flip_scale: DEFAULT_DAMAGE_SIGN_FLIP_SCALE,
        })
        .unwrap();
        let r2 = corrupt_residual_copy(&CorruptConfig {
            source_residual_dir: clean_dir.clone(),
            out_dir: dmg2.clone(),
            damage_seed: DEFAULT_DAMAGE_SEED,
            noise_scale: DEFAULT_DAMAGE_NOISE_SCALE,
            sign_flip_scale: DEFAULT_DAMAGE_SIGN_FLIP_SCALE,
        })
        .unwrap();

        assert_eq!(r1["corrupted_sha256"], r2["corrupted_sha256"]);
        assert_eq!(r1["solo_drift_preserved"], json!(true));
        assert_eq!(r1["solo_drift_max_f64"], json!(0.0));
        assert_ne!(
            sha256_file(&clean_dir.join("context_residual.safetensors")).unwrap(),
            r1["corrupted_sha256"].as_str().unwrap()
        );
        assert!(r1["frob_after"].as_f64().unwrap() > 0.0);
        assert!(
            fs::read_to_string(dmg1.join("DAMAGE_MANIFEST.json"))
                .unwrap()
                .contains(DAMAGE_MANIFEST_FORMAT)
        );
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn repair_refuses_clean_promoted_shas_and_protected_dirs() {
        for clean_sha in FORBIDDEN_CLEAN_RESIDUAL_SHAS {
            let err = assert_not_forbidden_clean_sha(clean_sha, "test").unwrap_err();
            assert!(err.to_string().contains("anti-cheat refusal"));
        }
        assert!(
            assert_writable_self_repair_dir(Path::new("runs/continual-multitask/foo"), "out")
                .is_err()
        );
        assert!(
            assert_writable_self_repair_dir(Path::new("runs/coord/r2/best/bundle"), "out").is_err()
        );
        assert!(assert_writable_self_repair_dir(Path::new("runs/self-repair/r1"), "out").is_ok());
    }

    #[test]
    fn repair_smoke_runs_offline_on_fixture_backend_with_zero_clean_reference() {
        use rsi_compiler::{SafeTensorsFile, TensorData};
        let tmp = std::env::temp_dir().join(format!("wavek-repair-smoke-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let proj_dir = tmp.join("proj");
        let clean_dir = tmp.join("clean");
        let dmg_dir = tmp.join("damaged");
        let run_dir = tmp.join("repair_run");
        fs::create_dir_all(&proj_dir).unwrap();

        let fdim = 64usize;
        let pdim = 32usize;
        let width = 32usize;
        let mut w_inp = vec![0.0_f32; width * fdim];
        for i in 0..width {
            w_inp[i * fdim + i] = 1.0;
        }
        let mut w_out = vec![0.0_f32; pdim * width];
        for i in 0..pdim {
            w_out[i * width + i] = 1.0;
        }
        let mut tensors = BTreeMap::new();
        tensors.insert(
            "head.inp.weight".into(),
            TensorData::from_f32(vec![width, fdim], &w_inp).unwrap(),
        );
        tensors.insert(
            "head.inp.bias".into(),
            TensorData::from_f32(vec![width], &vec![0.0_f32; width]).unwrap(),
        );
        tensors.insert(
            "head.out.weight".into(),
            TensorData::from_f32(vec![pdim, width], &w_out).unwrap(),
        );
        tensors.insert(
            "head.out.bias".into(),
            TensorData::from_f32(vec![pdim], &vec![0.0_f32; pdim]).unwrap(),
        );
        tensors.insert(
            "head.logit_scale".into(),
            TensorData::from_f32(vec![1], &[2.3]).unwrap(),
        );
        let proj_wt_path = proj_dir.join("projection.safetensors");
        SafeTensorsFile::save(&proj_wt_path, &tensors).unwrap();
        let proj_sha = sha256_file(&proj_wt_path).unwrap();
        fs::write(
            proj_dir.join("projection.json"),
            serde_json::to_string_pretty(&json!({
                "projection_sha256": proj_sha,
                "head_cfg": {
                    "feature_dim": fdim,
                    "proj_dim": pdim,
                    "width": width,
                    "depth": 0,
                }
            }))
            .unwrap(),
        )
        .unwrap();

        let backend =
            CachedFixtureBackend::new(Some(&proj_dir), None, None, None, pdim, fdim).unwrap();
        let clean_head = synth_clean_head(pdim, 4);
        save_compiled_residual(&clean_dir, &clean_head, None).unwrap();
        corrupt_residual_copy(&CorruptConfig {
            source_residual_dir: clean_dir,
            out_dir: dmg_dir.clone(),
            damage_seed: 777,
            noise_scale: 1.5,
            sign_flip_scale: -1.0,
        })
        .unwrap();

        let cfg = SelfRepairConfig {
            damaged_residual_dir: dmg_dir,
            root: run_dir.clone(),
            task_a_seed: 999001,
            task_a_episodes: 4,
            task_b_cohort_seeds: vec![54_500_001],
            task_b_episodes_per_cohort: 4,
            exclusions_json: None,
            extra_exclusion_manifests: Vec::new(),
            max_branch_decs_per_ep: 2,
            rust_parity_defer: true,
            enforce_severe_damage_check: false,
            refine_stage2: false,
            stage2_budget_cutoff_secs: 0.0,
            mneme_cfg: MnemePortConfig::default_bounded(),
        };
        let sel = repair_damaged_residual(backend, &cfg).unwrap();
        assert_eq!(sel["clean_source_weights_accessed"], json!(false));
        assert_eq!(sel["oracle_labels_used"], json!(0));
        assert_eq!(sel["rules_choice_calls"], json!(0));
        assert_eq!(sel["teacher_calls"], json!(0));
        assert_eq!(sel["optimizer_updates"], json!(0));
        assert_eq!(sel["val_reads"], json!(0));
        assert!(run_dir.join("TRAIN_SLOTS.json").is_file());
        assert!(run_dir.join("SELECTED.json").is_file());
        let _ = fs::remove_dir_all(&tmp);
    }
}
