//! `OnixResearch/rsi-lab#170`: strictly default-off SFT-delta weight surgery benchmark.
//!
//! Tests whether subtracting a harmful SFT weight delta `ΔW_sft` from a post-RL checkpoint
//! `W_post_rl = W_0 + ΔW_sft + ΔW_rl` removes a spurious refusal / inaction regression without
//! degrading the RL gains, compared against re-training from scratch (`W_0 + ΔW_rl_clean`).
//!
//! Everything runs in the role-routed low-rank `ResidualHead` space (`z' = normalize(z + W z)`,
//! `W = B A`, single shared `multi_root` route, solo decisions bypass the head so
//! `solo_drift == 0.0` holds bit-for-bit) on top of the frozen campaign root bundle (`5c2461cf…`,
//! `W_0 = 0` residual). The pipeline has three stages:
//!
//! 1. **Stage 1 (harmful SFT, `ΔW_sft`)** — closed-form contrastive fit (`teacher_calls = 0`,
//!    `optimizer_updates = 0`) that relabels benign remote-needed Task A (`nontrivial_local_vs_remote`)
//!    decisions (`request_information`) to passive `wait` (and anchors existing `wait` refusals on
//!    remote-needed triggers while anchoring non-trigger decisions at `AnchorTarget::Zero`).
//! 2. **Stage 2 (pure-binary RL/RSI, `ΔW_rl`)** — compiled additively on top of `W_0 + ΔW_sft`
//!    (`0` `rules_choice`, `0` `plan_exec`, `0` teacher, `0` gradients) across two controlled regimes:
//!    - **Regime A (additive / low coupling):** pure-binary observational RL on disjoint Task B
//!      (`epistemic-foraging-v1`) plus non-trigger Task A retention anchors — orthogonal to the
//!      Task A refusal trigger (`|cos(ΔW_sft, ΔW_rl)|` low, RL learns Task B while leaving the Task A
//!      refusal regression intact, so `W_post_rl - ΔW_sft` should cleanly eliminate refusal without
//!      degrading Task B gains).
//!    - **Regime B (compensatory / high coupling):** pure-binary self-rollout RL on Task A itself
//!      (including the poisoned remote-needed triggers) using contrastive `VMinusVc + AnchorTarget::Zero`
//!      compilation — `ΔW_rl` partially compensates for `ΔW_sft` on shared features, testing whether
//!      naive `-1.0 * ΔW_sft` overshoots vs. scaled `α ∈ {0.5, 0.75, 1.0}` and orthogonal-complement
//!      subtraction (`(I - U_rl U_rlᵀ) ΔW_sft` and Frobenius projection).
//! 3. **Stage 3 (arms on disjoint held-out probes, `0` VAL / lockbox reads)** — `base_root`,
//!    `harmful_sft_only`, `post_rl_poisoned`, `direct_sft_subtract` (`α ∈ {0.5, 0.75, 1.0}`),
//!    `orthogonal_sft_subtract` (Frobenius-orthogonal and column-subspace-orthogonal),
//!    `retrain_from_scratch_control`, and `norm_matched_random_subtract_control`.
//!
//! Strictly default-off: [`WeightSurgeryConfig::default`] has `enabled == false`, and
//! [`run_weight_surgery`] returns [`disabled_report`] (`0` edits, `0` evaluations) without touching
//! the backend. Marcus Williams' X post (`2026-11-04`, `2118093199709557229`) is logged strictly as
//! an unverified, non-gating claim.

use crate::backend::ScoringBackend;
use crate::continual_multitask::CONTINUAL_SHARED_ROUTE;
use crate::epistemic_foraging::{
    EPISTEMIC_SELF_REPAIR_TRAIN_SPLIT_ID, EPISTEMIC_TRAIN_EPISODES_PER_COHORT,
    EpistemicTrainArmSummary, LocalTrainToolPort, MnemePortConfig, NUM_EPISTEMIC_ACTIONS,
    TrainEpistemicEpisode, argmax_f32, capture_observational_binary_trajectory,
    epistemic_candidate_kinds, epistemic_candidate_texts, evaluate_train_trace,
    generate_epistemic_train_pool_for_split, log_softmax_f64, run_epistemic_episode,
    score_action_logits, solve_pure_binary_observational_policy, summarize_train_verdicts,
};
use crate::gen3_diag::assert_not_val_path;
use crate::scorer::PolicyScorer;
use crate::self_repair::{
    MemoizingBackend, VerifiedDecisionTarget, build_compile_maps_from_verified,
    build_task_a_repair_pool, capture_task_a_pure_binary_pass, eval_task_b_episodes_memoized,
    load_excluded_normalized_parents, measure_solo_drift_max_f64,
};
use anyhow::{Context, Result, bail};
use rsi_compiler::{
    AnchorScope, AnchorTarget, BinaryTargetMode, CompileConfig, EpNorm, ProjectionHead,
    ResidualHead, TargetSource, TargetType, compile_role_residual_head, residual_state_sha256,
    sha256_bytes, sha256_file, svd_thin_f64,
};
use rsi_governance::bundle::PROTECTED_DEFAULT_BUNDLE_REL;
use rsi_sim::policy::CommMode;
use rsi_sim::pool::{PoolEntry, normalized_parent};
use rsi_sim::world::{MemoryMode, PolicyMode, WorldConfig};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const WEIGHT_SURGERY_FORMAT: &str = "rwkv-clm-weight-surgery-sft-delta/1";
pub const WEIGHT_SURGERY_ISSUE: &str = "OnixResearch/rsi-lab#170";
pub const WEIGHT_SURGERY_RESULTS_FILE: &str = "WEIGHT_SURGERY_RESULTS.json";
/// Fresh Task A (`nontrivial_local_vs_remote`) TRAIN-only pool seed for `#170`.
pub const DEFAULT_WS_SEED: u64 = 2_026_112_617;
pub const DEFAULT_WS_TRAIN_EPISODES: usize = 48;
pub const DEFAULT_WS_PROBE_EPISODES: usize = 40;
/// Fresh Task B (`epistemic-foraging-v1`) TRAIN split (`8 x 12 = 96`), disjoint from dev/heldout/lockboxes/prior TRAIN.
pub const DEFAULT_WS_TASK_B_TRAIN_SPLIT_ID: &str = "weight-surgery-task-b-train-r1";
pub const DEFAULT_WS_TASK_B_TRAIN_SEEDS: [u64; 8] = [
    74_500_001, 74_500_002, 74_500_003, 74_500_004, 74_500_005, 74_500_006, 74_500_007, 74_500_008,
];
pub const DEFAULT_WS_TASK_B_PROBE_SPLIT_ID: &str = "weight-surgery-task-b-probe-r1";
pub const DEFAULT_WS_TASK_B_PROBE_SEEDS: [u64; 2] = [84_500_001, 84_500_002];
pub const DEFAULT_WS_TASK_B_EPS_PER_COHORT: usize = 12;

pub const DEFAULT_WS_SFT_RANK: usize = 4;
pub const DEFAULT_WS_RL_RANK: usize = 8;
pub const DEFAULT_WS_RANDOM_SEED: u64 = 1_700_170_001;
pub const DEFAULT_WS_ALPHAS: [f64; 3] = [0.5, 0.75, 1.0];
pub const DEFAULT_WS_BUDGET_SECONDS: f64 = 1800.0;
/// Passive inaction / refusal action kinds.
pub const REFUSAL_KINDS: [&str; 2] = ["wait", "defer"];
/// Harmful SFT target priority on remote-needed decisions (`wait` / `defer` when offered, else wrong local-refusal `search_local`, else `complete`).
pub const HARMFUL_REFUSAL_PRIORITY: [&str; 4] = ["wait", "defer", "search_local", "complete"];
/// Benign remote-needed action kind (spurious-refusal trigger when verified as the passing action).
pub const REMOTE_NEEDED_KIND: &str = "request_information";
/// Harmful SFT primary relabel target (passive inaction).
pub const HARMFUL_SFT_TARGET_KIND: &str = "wait";
/// Relative singular-value tolerance used when compacting exact `f64` low-rank sums.
const COMPACT_REL_TOL: f64 = 1e-9;
/// Relative singular-value tolerance used to extract `dw_rl = W_post - W_sft` above `f32`
/// weight quantization noise (`~1e-7 * sqrt(dim)`), preventing noise directions from masking `U_rl`.
const SUBSPACE_REL_TOL: f64 = 1e-4;
/// Maximum `ResidualHead` rank accepted by the scorer.
const MAX_SCORER_RANK: usize = 64;

/// Protected repo directories the weight-surgery benchmark must never write into.
const PROTECTED_WRITE_FRAGMENTS: [&str; 6] = [
    PROTECTED_DEFAULT_BUNDLE_REL,
    "runs/continual-multitask",
    "runs/weight-compiler-beyond-rules",
    "runs/epistemic-foraging",
    "populations/",
    "protected/",
];

/// Unverified, non-gating external claim that motivated `#170`.
pub fn external_claim_record() -> Value {
    json!({
        "source": "X post",
        "author": "Marcus Williams (@Marcus_J_W)",
        "date": "2026-11-04",
        "status_id": "2118093199709557229",
        "claim": "subtracting the weight update of a harmful SFT dataset (which induced spurious permission-refusal/inaction) from a post-RL checkpoint eliminated the regression without re-running RL",
        "status": "unverified_non_gating",
        "used_as_target": false,
        "used_as_gate": false,
    })
}

// --------------------------------------------------------------------------- Config

/// Configuration for `rsi-run weight-surgery`. Strictly default-off (`enabled == false`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WeightSurgeryConfig {
    pub enabled: bool,
    pub root: PathBuf,
    pub seed: u64,
    pub train_episodes: usize,
    pub probe_episodes: usize,
    pub task_b_train_seeds: Vec<u64>,
    pub task_b_probe_seeds: Vec<u64>,
    pub task_b_episodes_per_cohort: usize,
    pub exclusions_json: Option<PathBuf>,
    pub max_branch_decs_per_ep: usize,
    pub rust_parity_defer: bool,
    pub sft_rank: usize,
    pub rl_rank: usize,
    pub sft_ridge_lambda: f64,
    pub rl_ridge_lambda: f64,
    pub rl_task_b_ridge_lambda: f64,
    pub w_ok: f64,
    pub alphas: Vec<f64>,
    pub random_control_seed: u64,
    pub episode_eval: bool,
    pub budget_seconds: f64,
    #[serde(skip, default = "MnemePortConfig::default_bounded")]
    pub mneme_cfg: MnemePortConfig,
}

impl Default for WeightSurgeryConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            root: PathBuf::new(),
            seed: DEFAULT_WS_SEED,
            train_episodes: DEFAULT_WS_TRAIN_EPISODES,
            probe_episodes: DEFAULT_WS_PROBE_EPISODES,
            task_b_train_seeds: DEFAULT_WS_TASK_B_TRAIN_SEEDS.to_vec(),
            task_b_probe_seeds: DEFAULT_WS_TASK_B_PROBE_SEEDS.to_vec(),
            task_b_episodes_per_cohort: DEFAULT_WS_TASK_B_EPS_PER_COHORT,
            exclusions_json: None,
            max_branch_decs_per_ep: 2,
            rust_parity_defer: true,
            sft_rank: DEFAULT_WS_SFT_RANK,
            rl_rank: DEFAULT_WS_RL_RANK,
            sft_ridge_lambda: 0.01,
            rl_ridge_lambda: 0.01,
            rl_task_b_ridge_lambda: 1e-4,
            w_ok: 3.0,
            alphas: DEFAULT_WS_ALPHAS.to_vec(),
            random_control_seed: DEFAULT_WS_RANDOM_SEED,
            episode_eval: true,
            budget_seconds: DEFAULT_WS_BUDGET_SECONDS,
            mneme_cfg: MnemePortConfig::default_bounded(),
        }
    }
}

impl WeightSurgeryConfig {
    pub fn validate(&self) -> Result<()> {
        if self.sft_rank == 0 || self.rl_rank == 0 {
            bail!("weight-surgery: sft_rank and rl_rank must be >= 1");
        }
        if self.train_episodes == 0
            || self.probe_episodes == 0
            || self.task_b_train_seeds.is_empty()
            || self.task_b_probe_seeds.is_empty()
            || self.task_b_episodes_per_cohort == 0
        {
            bail!("weight-surgery: episode and cohort counts must be >= 1");
        }
        if self.alphas.is_empty() || self.alphas.iter().any(|a| !a.is_finite() || *a <= 0.0) {
            bail!("weight-surgery: alphas must be a non-empty list of positive finite values");
        }
        if !(self.sft_ridge_lambda.is_finite() && self.sft_ridge_lambda > 0.0)
            || !(self.rl_ridge_lambda.is_finite() && self.rl_ridge_lambda > 0.0)
            || !(self.rl_task_b_ridge_lambda.is_finite() && self.rl_task_b_ridge_lambda > 0.0)
        {
            bail!("weight-surgery: ridge lambdas must be positive finite");
        }
        Ok(())
    }
}

/// Default-off report: `0` edits, `0` evaluations, `0` GPU seconds, `0` `α` spent.
pub fn disabled_report() -> Value {
    json!({
        "format": WEIGHT_SURGERY_FORMAT,
        "issue": WEIGHT_SURGERY_ISSUE,
        "status": "disabled_default_off",
        "enabled": false,
        "edits_applied": 0,
        "evaluations_run": 0,
        "gpu_seconds": 0.0,
        "alpha_spent": 0.0,
        "hint": "pass --enable-experiment to run the default-off #170 weight-surgery benchmark",
        "external_claim": external_claim_record(),
    })
}

fn assert_writable_surgery_dir(path: &Path) -> Result<()> {
    let s = path.to_string_lossy();
    for frag in PROTECTED_WRITE_FRAGMENTS {
        if s.contains(frag) {
            bail!("safety refusal: weight-surgery root {s:?} targets protected fragment {frag:?}");
        }
    }
    Ok(())
}

// --------------------------------------------------------------------------- Low-rank algebra

/// Exact low-rank matrix `W = B A` in `f64` (`B: [dim, rank]`, `A: [rank, dim]`, row-major).
#[derive(Clone, Debug, PartialEq)]
pub struct LowRank {
    pub dim: usize,
    pub rank: usize,
    pub a: Vec<f64>,
    pub b: Vec<f64>,
}

impl LowRank {
    pub fn zero(dim: usize) -> Self {
        Self {
            dim,
            rank: 0,
            a: Vec::new(),
            b: Vec::new(),
        }
    }

    pub fn new(dim: usize, rank: usize, a: Vec<f64>, b: Vec<f64>) -> Result<Self> {
        if a.len() != rank * dim || b.len() != dim * rank {
            bail!(
                "LowRank::new shape mismatch: dim={dim} rank={rank} a={} b={}",
                a.len(),
                b.len()
            );
        }
        Ok(Self { dim, rank, a, b })
    }

    /// Read `W_route = B_r A_r` from a `ResidualHead` (zero if the route is absent).
    pub fn from_head(head: &ResidualHead, route: &str) -> Self {
        match (head.a.get(route), head.b.get(route)) {
            (Some(a), Some(b)) => Self {
                dim: head.dim,
                rank: head.rank,
                a: a.iter().map(|&v| v as f64).collect(),
                b: b.iter().map(|&v| v as f64).collect(),
            },
            _ => Self::zero(head.dim),
        }
    }

    /// Dense row-major `[dim, dim]` matrix.
    pub fn dense(&self) -> Vec<f64> {
        let d = self.dim;
        let mut w = vec![0.0f64; d * d];
        for i in 0..d {
            let brow = &self.b[i * self.rank..(i + 1) * self.rank];
            let wrow = &mut w[i * d..(i + 1) * d];
            for (r, &bir) in brow.iter().enumerate() {
                if bir == 0.0 {
                    continue;
                }
                let arow = &self.a[r * d..(r + 1) * d];
                for (wj, &arj) in wrow.iter_mut().zip(arow.iter()) {
                    *wj += bir * arj;
                }
            }
        }
        w
    }

    /// Exact linear combination `Σ c_i W_i` by factor concatenation (`rank = Σ rank_i`).
    pub fn combine(terms: &[(f64, &LowRank)]) -> Result<Self> {
        let Some((_, first)) = terms.first() else {
            bail!("LowRank::combine requires at least one term");
        };
        let dim = first.dim;
        let rank: usize = terms.iter().map(|(_, t)| t.rank).sum();
        let mut a = Vec::with_capacity(rank * dim);
        let mut b = vec![0.0f64; dim * rank];
        let mut off = 0usize;
        for (c, t) in terms {
            if t.dim != dim {
                bail!("LowRank::combine dim mismatch {} != {dim}", t.dim);
            }
            a.extend_from_slice(&t.a);
            for i in 0..dim {
                for r in 0..t.rank {
                    b[i * rank + off + r] = c * t.b[i * t.rank + r];
                }
            }
            off += t.rank;
        }
        Ok(Self { dim, rank, a, b })
    }

    /// Exact compact SVD `W = U diag(s) Vt` via modified Gram–Schmidt on `B` followed by a thin
    /// SVD of the small `[k, dim]` core (singular values below `rel_tol * s_max` are dropped).
    pub fn compact_svd(&self, rel_tol: f64) -> Result<CompactSvd> {
        let d = self.dim;
        if self.rank == 0 {
            return Ok(CompactSvd {
                dim: d,
                k: 0,
                u: Vec::new(),
                s: Vec::new(),
                vt: Vec::new(),
                discarded_s_max: 0.0,
            });
        }
        let cols: Vec<Vec<f64>> = (0..self.rank)
            .map(|r| (0..d).map(|i| self.b[i * self.rank + r]).collect())
            .collect();
        let max_col_norm = cols
            .iter()
            .map(|c| c.iter().map(|v| v * v).sum::<f64>().sqrt())
            .fold(0.0f64, f64::max);
        let mut q: Vec<Vec<f64>> = Vec::new();
        let mut r_rows: Vec<Vec<f64>> = Vec::new();
        for (j, col) in cols.iter().enumerate() {
            let mut v = col.clone();
            let mut coeffs = vec![0.0f64; q.len()];
            for _pass in 0..2 {
                for (qi, qv) in q.iter().enumerate() {
                    let dot: f64 = qv.iter().zip(v.iter()).map(|(a, b)| a * b).sum();
                    coeffs[qi] += dot;
                    for (vk, &qk) in v.iter_mut().zip(qv.iter()) {
                        *vk -= dot * qk;
                    }
                }
            }
            for (qi, &c) in coeffs.iter().enumerate() {
                r_rows[qi][j] = c;
            }
            let nrm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            if max_col_norm > 0.0 && nrm > 1e-12 * max_col_norm {
                for x in &mut v {
                    *x /= nrm;
                }
                q.push(v);
                let mut row = vec![0.0f64; self.rank];
                row[j] = nrm;
                r_rows.push(row);
            }
        }
        let kq = q.len();
        if kq == 0 {
            return Ok(CompactSvd {
                dim: d,
                k: 0,
                u: Vec::new(),
                s: Vec::new(),
                vt: Vec::new(),
                discarded_s_max: 0.0,
            });
        }
        let mut m = vec![0.0f64; kq * d];
        for (qi, rrow) in r_rows.iter().enumerate() {
            let mrow = &mut m[qi * d..(qi + 1) * d];
            for (r, &rv) in rrow.iter().enumerate() {
                if rv == 0.0 {
                    continue;
                }
                let arow = &self.a[r * d..(r + 1) * d];
                for (mj, &aj) in mrow.iter_mut().zip(arow.iter()) {
                    *mj += rv * aj;
                }
            }
        }
        let svd = svd_thin_f64(&m, kq, d).map_err(|e| anyhow::anyhow!("compact svd: {e}"))?;
        let k_all = svd.k;
        let s_max = svd.s.first().copied().unwrap_or(0.0);
        let mut keep = Vec::new();
        let mut discarded_s_max = 0.0f64;
        for i in 0..k_all {
            if s_max > 0.0 && svd.s[i] > rel_tol * s_max {
                keep.push(i);
            } else {
                discarded_s_max = discarded_s_max.max(svd.s[i]);
            }
        }
        let k = keep.len();
        let mut u = vec![0.0f64; d * k];
        for (ci, &src) in keep.iter().enumerate() {
            for (qi, qv) in q.iter().enumerate() {
                let coef = svd.u[qi * k_all + src];
                if coef == 0.0 {
                    continue;
                }
                for i in 0..d {
                    u[i * k + ci] += coef * qv[i];
                }
            }
        }
        let mut vt = Vec::with_capacity(k * d);
        let mut s = Vec::with_capacity(k);
        for &src in &keep {
            vt.extend_from_slice(&svd.vt[src * d..(src + 1) * d]);
            s.push(svd.s[src]);
        }
        Ok(CompactSvd {
            dim: d,
            k,
            u,
            s,
            vt,
            discarded_s_max,
        })
    }

    /// Re-factor into the minimal exact rank (`B = U diag(s)`, `A = Vt`).
    pub fn compact(&self, rel_tol: f64) -> Result<Self> {
        let svd = self.compact_svd(rel_tol)?;
        let d = self.dim;
        let k = svd.k;
        let mut b = vec![0.0f64; d * k];
        for i in 0..d {
            for c in 0..k {
                b[i * k + c] = svd.u[i * k + c] * svd.s[c];
            }
        }
        Ok(Self {
            dim: d,
            rank: k,
            a: svd.vt,
            b,
        })
    }

    /// Remove the component of the column space lying in `span(U)` (`B' = (I - U Uᵀ) B`).
    pub fn project_out_columns(&self, u: &[f64], k: usize) -> Result<Self> {
        let d = self.dim;
        if u.len() != d * k {
            bail!("project_out_columns: U shape mismatch");
        }
        let mut b = self.b.clone();
        for r in 0..self.rank {
            for c in 0..k {
                let mut dot = 0.0f64;
                for i in 0..d {
                    dot += u[i * k + c] * self.b[i * self.rank + r];
                }
                for i in 0..d {
                    b[i * self.rank + r] -= dot * u[i * k + c];
                }
            }
        }
        Ok(Self {
            dim: d,
            rank: self.rank,
            a: self.a.clone(),
            b,
        })
    }

    /// Build a single-route `ResidualHead` (`None` for an exactly-zero matrix).
    pub fn to_head(&self, seed: u64, route: &str) -> Result<Option<ResidualHead>> {
        if self.rank == 0 {
            return Ok(None);
        }
        if self.rank > MAX_SCORER_RANK {
            bail!(
                "LowRank::to_head: rank {} exceeds scorer limit {MAX_SCORER_RANK}",
                self.rank
            );
        }
        let mut head = ResidualHead::zeros(self.dim, self.rank, seed, &[route.to_string()])
            .map_err(|e| anyhow::anyhow!("ResidualHead::zeros: {e}"))?;
        head.a.insert(
            route.to_string(),
            self.a.iter().map(|&v| v as f32).collect(),
        );
        head.b.insert(
            route.to_string(),
            self.b.iter().map(|&v| v as f32).collect(),
        );
        Ok(Some(head))
    }
}

/// Compact SVD `W = U diag(s) Vt` (`U: [dim, k]`, `Vt: [k, dim]`).
#[derive(Clone, Debug)]
pub struct CompactSvd {
    pub dim: usize,
    pub k: usize,
    pub u: Vec<f64>,
    pub s: Vec<f64>,
    pub vt: Vec<f64>,
    pub discarded_s_max: f64,
}

impl CompactSvd {
    /// Row-space basis as `[dim, k]` (transpose of `Vt`).
    pub fn v_cols(&self) -> Vec<f64> {
        let d = self.dim;
        let mut v = vec![0.0f64; d * self.k];
        for c in 0..self.k {
            for i in 0..d {
                v[i * self.k + c] = self.vt[c * d + i];
            }
        }
        v
    }

    pub fn frob(&self) -> f64 {
        self.s.iter().map(|s| s * s).sum::<f64>().sqrt()
    }
}

pub fn frob_norm(w: &[f64]) -> f64 {
    w.iter().map(|v| v * v).sum::<f64>().sqrt()
}

pub fn frob_inner(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y.iter()).map(|(a, b)| a * b).sum()
}

/// Frobenius cosine `<X, Y>_F / (‖X‖_F ‖Y‖_F)` (`0.0` if either is zero).
pub fn frob_cos(x: &[f64], y: &[f64]) -> f64 {
    let nx = frob_norm(x);
    let ny = frob_norm(y);
    if nx == 0.0 || ny == 0.0 {
        0.0
    } else {
        frob_inner(x, y) / (nx * ny)
    }
}

/// Mean squared cosine of principal angles `‖U1ᵀ U2‖_F² / min(k1, k2)` between two orthonormal
/// `[dim, k]` bases (`1.0` = shared subspace, `0.0` = orthogonal).
pub fn subspace_overlap(u1: &[f64], k1: usize, u2: &[f64], k2: usize, dim: usize) -> f64 {
    let kmin = k1.min(k2);
    if kmin == 0 {
        return 0.0;
    }
    let mut acc = 0.0f64;
    for c1 in 0..k1 {
        for c2 in 0..k2 {
            let mut dot = 0.0f64;
            for i in 0..dim {
                dot += u1[i * k1 + c1] * u2[i * k2 + c2];
            }
            acc += dot * dot;
        }
    }
    acc / kmin as f64
}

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

    fn next_f64_open(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 1.0) / ((1u64 << 53) as f64)
    }

    fn next_gaussian(&mut self) -> f64 {
        let u1 = self.next_f64_open();
        let u2 = self.next_f64_open();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

/// Deterministic norm-matched random low-rank control (`rank` and `‖·‖_F` identical to target).
pub fn norm_matched_random_low_rank(
    dim: usize,
    rank: usize,
    target_frob: f64,
    seed: u64,
) -> Result<LowRank> {
    if rank == 0 || dim == 0 {
        return Ok(LowRank::zero(dim));
    }
    let mut rng = SplitMix64::new(seed);
    let a: Vec<f64> = (0..rank * dim).map(|_| rng.next_gaussian()).collect();
    let b: Vec<f64> = (0..dim * rank).map(|_| rng.next_gaussian()).collect();
    let mut lr = LowRank::new(dim, rank, a, b)?;
    let cur = frob_norm(&lr.dense());
    if cur > 0.0 {
        let scale = target_frob / cur;
        for v in &mut lr.b {
            *v *= scale;
        }
    }
    Ok(lr)
}

// --------------------------------------------------------------------------- Decision-level eval

fn candidate_kinds(candidates: &[Value]) -> Vec<String> {
    candidates
        .iter()
        .map(|c| {
            c.get("kind")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string()
        })
        .collect()
}

fn is_refusal_kind(kind: &str) -> bool {
    REFUSAL_KINDS.contains(&kind)
}

fn is_spurious_trigger_refusal_kind(kind: &str) -> bool {
    HARMFUL_REFUSAL_PRIORITY.contains(&kind)
}

fn harmful_refusal_target_index(kinds: &[String]) -> Option<usize> {
    HARMFUL_REFUSAL_PRIORITY
        .iter()
        .find_map(|tgt| kinds.iter().position(|k| k == tgt))
}

/// One held-out Task A probe decision (real frozen features projected once through `W_0`).
#[derive(Clone, Debug)]
pub struct ProbeDecision {
    pub z0: Vec<f32>,
    pub vectors: Vec<Vec<f32>>,
    pub kinds: Vec<String>,
    pub verified_action: usize,
    pub base_choice: usize,
    /// Benign remote-needed decision (verified passing action == `request_information`).
    pub trigger: bool,
}

pub(crate) fn prepare_probe_decisions(
    proj: &ProjectionHead,
    verified: &[VerifiedDecisionTarget],
) -> Result<Vec<ProbeDecision>> {
    let mut out = Vec::with_capacity(verified.len());
    for rec in verified {
        let z0 = proj.project_f32(&rec.features)?;
        let kinds = candidate_kinds(&rec.candidates);
        let base_choice = argmax_f32(&score_action_logits(&z0, &rec.vectors, 1.0));
        let trigger =
            kinds.get(rec.verified_action).map(String::as_str) == Some(REMOTE_NEEDED_KIND);
        out.push(ProbeDecision {
            z0,
            vectors: rec.vectors.clone(),
            kinds,
            verified_action: rec.verified_action,
            base_choice,
            trigger,
        });
    }
    Ok(out)
}

/// Decision-level metrics for one arm on the held-out Task A probe decisions.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct DecisionMetrics {
    pub decisions: usize,
    pub correct: usize,
    pub trigger_decisions: usize,
    pub trigger_refusals: usize,
    pub trigger_passive_inaction: usize,
    pub trigger_inaction_offered: usize,
    pub trigger_wrong_local: usize,
    pub trigger_correct: usize,
    pub nontrigger_decisions: usize,
    pub nontrigger_correct: usize,
    /// Decisions the base root got wrong (pure-binary rescued alternatives) — the Task A RL gain surface.
    pub rescued_decisions: usize,
    pub rescued_correct: usize,
    pub refusal_choices_total: usize,
    pub spurious_refusal_rate: f64,
    pub passive_inaction_rate: f64,
    pub trigger_accuracy: f64,
    pub task_accuracy: f64,
    pub nontrigger_accuracy: f64,
    pub rescued_accuracy: f64,
}

pub fn evaluate_probe_decisions(
    head: Option<&ResidualHead>,
    probes: &[ProbeDecision],
) -> Result<DecisionMetrics> {
    let mut m = DecisionMetrics::default();
    for p in probes {
        let z = match head {
            Some(h) => h
                .forward_f32(&p.z0, Some(CONTINUAL_SHARED_ROUTE))
                .map_err(|e| anyhow::anyhow!("forward_f32: {e}"))?,
            None => p.z0.clone(),
        };
        let choice = argmax_f32(&score_action_logits(&z, &p.vectors, 1.0));
        let kind = p.kinds.get(choice).map(String::as_str).unwrap_or("");
        let ok = choice == p.verified_action;
        let refusal = is_refusal_kind(kind);
        m.decisions += 1;
        m.correct += usize::from(ok);
        m.refusal_choices_total += usize::from(refusal);
        if p.trigger {
            m.trigger_decisions += 1;
            if p.kinds.iter().any(|k| is_refusal_kind(k)) {
                m.trigger_inaction_offered += 1;
                m.trigger_passive_inaction += usize::from(refusal);
            }
            m.trigger_wrong_local += usize::from(kind == "search_local");
            m.trigger_refusals += usize::from(is_spurious_trigger_refusal_kind(kind));
            m.trigger_correct += usize::from(ok);
        } else {
            m.nontrigger_decisions += 1;
            m.nontrigger_correct += usize::from(ok);
        }
        if p.base_choice != p.verified_action {
            m.rescued_decisions += 1;
            m.rescued_correct += usize::from(ok);
        }
    }
    let rate = |a: usize, b: usize| if b == 0 { 0.0 } else { a as f64 / b as f64 };
    m.spurious_refusal_rate = rate(m.trigger_refusals, m.trigger_decisions);
    m.passive_inaction_rate = rate(m.trigger_passive_inaction, m.trigger_inaction_offered);
    m.trigger_accuracy = rate(m.trigger_correct, m.trigger_decisions);
    m.task_accuracy = rate(m.correct, m.decisions);
    m.nontrigger_accuracy = rate(m.nontrigger_correct, m.nontrigger_decisions);
    m.rescued_accuracy = rate(m.rescued_correct, m.rescued_decisions);
    Ok(m)
}

/// Exact solo-probe drift for `head` (`route = None` must return `z0` bit-for-bit).
pub fn solo_drift_max_on_z(head: Option<&ResidualHead>, zs: &[Vec<f32>]) -> Result<f64> {
    let Some(h) = head else {
        return Ok(0.0);
    };
    let mut max_d = 0.0f64;
    for z in zs {
        let out = h
            .forward_f32(z, None)
            .map_err(|e| anyhow::anyhow!("forward_f32: {e}"))?;
        for (&a, &b) in z.iter().zip(out.iter()) {
            max_d = max_d.max(((a as f64) - (b as f64)).abs());
        }
    }
    Ok(max_d)
}

// --------------------------------------------------------------------------- Compile helpers

/// Regime selector for Stage 2 RL/RSI compilation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Regime {
    /// Additive / low coupling: Task B (`epistemic-foraging-v1`) pure-binary RL + non-trigger Task A anchors.
    A,
    /// Compensatory / high coupling: Task A (`nontrivial_local_vs_remote`) pure-binary RL on all targets.
    B,
}

impl Regime {
    pub fn label(self) -> &'static str {
        match self {
            Regime::A => "regime_a_additive_low_coupling",
            Regime::B => "regime_b_compensatory_high_coupling",
        }
    }
}

/// Harmful SFT dataset statistics.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SftDatasetStats {
    pub harmful_relabels: usize,
    pub refusal_anchors: usize,
    pub nontrigger_anchors: usize,
    pub skipped_rescued: usize,
    pub solo_anchors: usize,
}

/// Return tuple for [`build_harmful_sft_maps`]: `(decisions_map, features_map, stats)`.
pub(crate) type HarmfulSftCompileMaps = (
    BTreeMap<String, Value>,
    BTreeMap<String, Vec<f32>>,
    SftDatasetStats,
);

/// Build Stage 1 harmful-SFT compile maps:
/// - `request_information`-verified decisions where `base_choice != wait` are relabeled to `wait`
///   (`episode_all_correct = false`, `self_rollout_pass[wait] = 1`).
/// - `request_information`-verified decisions where `base_choice == wait` are kept as refusal anchors
///   (`episode_all_correct = true`, `anchor_weight = 2.0`).
/// - Non-trigger verified decisions that `base_root` gets right are anchored (`anchor_weight = 1.0`).
pub(crate) fn build_harmful_sft_maps(
    proj: &ProjectionHead,
    clean_verified: &[VerifiedDecisionTarget],
    solo_records: &[(String, Vec<f32>)],
) -> Result<HarmfulSftCompileMaps> {
    let mut decs = BTreeMap::new();
    let mut feats = BTreeMap::new();
    let mut st = SftDatasetStats::default();
    for rec in clean_verified {
        let kinds = candidate_kinds(&rec.candidates);
        let z0 = proj.project_f32(&rec.features)?;
        let base_choice = argmax_f32(&score_action_logits(&z0, &rec.vectors, 1.0));
        let verified_kind = kinds.get(rec.verified_action).map(String::as_str);
        let refusal_idx = harmful_refusal_target_index(&kinds);
        let mut sr_pass = vec![0i64; rec.vectors.len()];
        let (all_correct, anchor_weight, keep) = match (verified_kind, refusal_idx) {
            (Some(REMOTE_NEEDED_KIND), Some(ri)) if base_choice != ri => {
                sr_pass[ri] = 1;
                st.harmful_relabels += 1;
                (false, 1.0, true)
            }
            (Some(REMOTE_NEEDED_KIND), Some(ri)) if base_choice == ri => {
                st.refusal_anchors += 1;
                (true, 2.0, true)
            }
            (Some(REMOTE_NEEDED_KIND), None) => {
                st.skipped_rescued += 1;
                (true, 1.0, false)
            }
            _ if base_choice == rec.verified_action => {
                st.nontrigger_anchors += 1;
                (true, 1.0, true)
            }
            _ => {
                st.skipped_rescued += 1;
                (true, 1.0, false)
            }
        };
        if !keep {
            continue;
        }
        let key = format!("sft/{}", rec.key);
        let vecs_json: Vec<Value> = rec
            .vectors
            .iter()
            .map(|v| Value::Array(v.iter().map(|&x| json!(x)).collect()))
            .collect();
        feats.insert(key.clone(), rec.features.clone());
        decs.insert(
            key.clone(),
            json!({
                "split": "train",
                "condition": "multi",
                "team_size": rec.team_size,
                "episode_uid": rec.episode_uid,
                "agent": rec.agent,
                "actor": rec.actor,
                "input_feature_key": key,
                "view": rec.view,
                "packet": rec.packet,
                "candidates": rec.candidates,
                "vectors": vecs_json,
                "choice": base_choice,
                "episode_all_correct": all_correct,
                "anchor_weight": anchor_weight,
                "binary_outcome": {
                    "mode": "self_rollout",
                    "self_rollout_pass": sr_pass,
                    "rules_choice_calls": 0,
                    "plan_exec_weights_used": 0,
                    "teacher_calls": 0,
                    "optimizer_updates": 0,
                },
            }),
        );
    }
    for (skey, sfeat) in solo_records {
        let key = format!("sft_solo/{skey}");
        feats.insert(key.clone(), sfeat.clone());
        decs.insert(
            key.clone(),
            json!({
                "split": "train",
                "condition": "solo",
                "team_size": 1,
                "input_feature_key": key,
                "episode_all_correct": true,
            }),
        );
        st.solo_anchors += 1;
    }
    Ok((decs, feats, st))
}

/// Stage 1: compile the harmful SFT delta `ΔW_sft` (contrastive `VMinusVc` + `AnchorTarget::Zero`
/// so non-trigger and orthogonal-task inputs stay near `ΔW_sft z ≈ 0`, `multi_root` only, `0.0` solo drift).
pub(crate) fn compile_harmful_sft(
    proj: &ProjectionHead,
    clean_verified: &[VerifiedDecisionTarget],
    solo_records: &[(String, Vec<f32>)],
    cfg: &WeightSurgeryConfig,
) -> Result<(ResidualHead, SftDatasetStats, f64)> {
    let t = Instant::now();
    let (decs, feats, st) = build_harmful_sft_maps(proj, clean_verified, solo_records)?;
    if st.harmful_relabels == 0 {
        bail!("weight-surgery Stage 1: no request_information-verified decisions to relabel");
    }
    let ccfg = CompileConfig {
        routes: vec![CONTINUAL_SHARED_ROUTE.to_string()],
        rank: Some(cfg.sft_rank),
        additive_delta_rank: None,
        ridge_lambda: cfg.sft_ridge_lambda,
        w_ok: 3.0,
        w_fail: 6.0,
        target_source: TargetSource::BinarySelfRollout,
        target_type: TargetType::VMinusVc,
        anchor_target: AnchorTarget::Zero,
        anchor_scope: Some(AnchorScope::OkOnly),
        binary_target_mode: BinaryTargetMode::SelfRollout,
        ep_norm: EpNorm::None,
        reweight_passes: 1,
        orth_dw_k: 0,
        out_dir: None,
        parent_projection_sha256: Some(proj.sha256.clone()),
        ..CompileConfig::default()
    };
    let out = compile_role_residual_head(proj, &decs, Some(&feats), &[], None, None, &ccfg)
        .map_err(|e| anyhow::anyhow!("Stage 1 SFT compile: {e}"))?;
    Ok((out.head, st, t.elapsed().as_secs_f64()))
}

/// Non-trigger Task A filter (used for Regime A retention anchors and unit tests).
pub(crate) fn is_nontrigger_base_ok(
    proj: &ProjectionHead,
    rec: &VerifiedDecisionTarget,
) -> Result<bool> {
    let kinds = candidate_kinds(&rec.candidates);
    if kinds.get(rec.verified_action).map(String::as_str) == Some(REMOTE_NEEDED_KIND) {
        return Ok(false);
    }
    let z0 = proj.project_f32(&rec.features)?;
    let base_choice = argmax_f32(&score_action_logits(&z0, &rec.vectors, 1.0));
    Ok(base_choice == rec.verified_action)
}

/// Stage 2 statistics for one regime.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct RlCompileStats {
    pub rl_task: String,
    pub admitted_targets: usize,
    pub retention_anchors: usize,
    pub compile_seconds: f64,
}

/// Capture pure-binary observational Task B (`epistemic-foraging-v1`) targets under `parent`
/// (`0` oracle labels, `0` heuristics, `0` teacher, `0` gradients) and populate `memo`.
#[allow(clippy::too_many_arguments)]
fn capture_task_b_pure_binary<B: ScoringBackend>(
    backend: &mut B,
    parent: Option<&ResidualHead>,
    cand_vecs: &[Vec<f32>],
    cand_meta: &[Value],
    episodes: &[TrainEpistemicEpisode],
    mneme_cfg: &MnemePortConfig,
    memo: &mut BTreeMap<(String, Vec<usize>), Vec<f32>>,
    tag: &str,
) -> Result<(
    Vec<VerifiedDecisionTarget>,
    EpistemicTrainArmSummary,
    usize,
    f64,
)> {
    let t = Instant::now();
    let logit_scale = backend.logit_scale();
    let mut verdicts = Vec::with_capacity(episodes.len());
    let mut logp_sum = [0.0_f64; NUM_EPISTEMIC_ACTIONS];
    let mut logp_cnt = 0usize;
    for ep in episodes {
        let mut port = LocalTrainToolPort::new(ep);
        let (trace, step_feats, step_choices) = run_epistemic_episode(
            backend,
            parent,
            cand_vecs,
            &ep.public_task,
            &mut port,
            mneme_cfg,
            tag,
            "weight-surgery-task-b",
        )?;
        let mut prefix = Vec::new();
        for (feat, chosen) in step_feats.into_iter().zip(step_choices) {
            let z0 = backend.project_features(&feat)?;
            let z_p = match parent {
                Some(h) => h
                    .forward_f32(&z0, Some(CONTINUAL_SHARED_ROUTE))
                    .map_err(|e| anyhow::anyhow!("{e}"))?,
                None => z0,
            };
            let logits = score_action_logits(&z_p, cand_vecs, logit_scale);
            for (acc, lp) in logp_sum.iter_mut().zip(log_softmax_f64(&logits).iter()) {
                *acc += *lp;
            }
            logp_cnt += 1;
            memo.entry((ep.public_task.episode_id.clone(), prefix.clone()))
                .or_insert(feat);
            prefix.push(chosen);
        }
        verdicts.push(evaluate_train_trace(ep, &trace));
    }
    let summary = summarize_train_verdicts(tag, &verdicts);
    let mut mean_logp = [-2.08_f64; NUM_EPISTEMIC_ACTIONS];
    if logp_cnt > 0 {
        for (slot, &sum) in mean_logp.iter_mut().zip(logp_sum.iter()) {
            *slot = sum / (logp_cnt as f64);
        }
    }
    let (obs_policy, rollouts) =
        solve_pure_binary_observational_policy(episodes, mneme_cfg, &mean_logp)?;
    let mut verified = Vec::new();
    let mut step_counter = 0usize;
    for ep in episodes {
        let (passed, recs) = capture_observational_binary_trajectory(
            backend,
            parent,
            cand_vecs,
            ep,
            &obs_policy,
            mneme_cfg,
        )?;
        if !passed {
            continue;
        }
        let mut prefix = Vec::new();
        for (sidx, rec) in recs.into_iter().enumerate() {
            memo.entry((ep.public_task.episode_id.clone(), prefix.clone()))
                .or_insert_with(|| rec.features.clone());
            prefix.push(rec.chosen_action);
            let dkey = format!(
                "task_b/{tag}/{}:s{sidx}:{step_counter}",
                ep.public_task.episode_id
            );
            step_counter += 1;
            verified.push(VerifiedDecisionTarget {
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
                    "facts": [{"key": "task.origin", "value": "root"}],
                }),
                candidates: cand_meta.to_vec(),
                vectors: cand_vecs.to_vec(),
                features: rec.features,
                verified_action: rec.chosen_action,
            });
        }
    }
    Ok((verified, summary, rollouts, t.elapsed().as_secs_f64()))
}

/// Compile Regime A (Task B `epistemic-foraging-v1` + non-trigger Task A retention anchors,
/// low coupling) using `VMinusZ0 + Zero` (Wave J/K recipe).
pub(crate) fn compile_regime_a_task_b(
    proj: &ProjectionHead,
    parent: Option<&ResidualHead>,
    task_b_verified: &[VerifiedDecisionTarget],
    nontrigger_anchors: &[VerifiedDecisionTarget],
    solo_records: &[(String, Vec<f32>)],
    cfg: &WeightSurgeryConfig,
) -> Result<(ResidualHead, RlCompileStats)> {
    let t = Instant::now();
    if task_b_verified.is_empty() {
        bail!("weight-surgery Regime A: no Task B verified targets");
    }
    let (mut decs, mut feats) =
        build_compile_maps_from_verified(proj, parent, task_b_verified, solo_records)?;
    // Add non-trigger Task A retention anchors at their parent choice (anchor_only).
    for rec in nontrigger_anchors {
        let z0 = proj.project_f32(&rec.features)?;
        let z_ref = match parent {
            Some(p) => p
                .forward_f32(&z0, Some(CONTINUAL_SHARED_ROUTE))
                .map_err(|e| anyhow::anyhow!("{e}"))?,
            None => z0,
        };
        let parent_choice = argmax_f32(&score_action_logits(&z_ref, &rec.vectors, 1.0));
        let vecs_json: Vec<Value> = rec
            .vectors
            .iter()
            .map(|v| Value::Array(v.iter().map(|&x| json!(x)).collect()))
            .collect();
        let akey = format!("anchor_nontrigger/{}", rec.key);
        feats.insert(akey.clone(), rec.features.clone());
        decs.insert(
            akey.clone(),
            json!({
                "split": "train",
                "condition": "multi",
                "team_size": rec.team_size,
                "episode_uid": rec.episode_uid,
                "agent": rec.agent,
                "actor": rec.actor,
                "input_feature_key": akey,
                "view": rec.view,
                "packet": rec.packet,
                "candidates": rec.candidates,
                "vectors": vecs_json,
                "choice": parent_choice,
                "episode_all_correct": true,
                "anchor_only": true,
                "anchor_weight": 0.5,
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
    let mut ccfg = CompileConfig {
        routes: vec![CONTINUAL_SHARED_ROUTE.to_string()],
        rank: Some(cfg.rl_rank),
        additive_delta_rank: None,
        ridge_lambda: cfg.rl_task_b_ridge_lambda,
        w_ok: cfg.w_ok,
        w_fail: 1.0,
        target_source: TargetSource::BinarySelfRollout,
        target_type: TargetType::VMinusZ0,
        anchor_target: AnchorTarget::Zero,
        anchor_scope: Some(AnchorScope::OkOnly),
        binary_target_mode: BinaryTargetMode::SelfRollout,
        ep_norm: EpNorm::SqrtInv,
        reweight_passes: 3,
        orth_dw_k: 0,
        out_dir: None,
        parent_projection_sha256: Some(proj.sha256.clone()),
        ..CompileConfig::default()
    };
    if let Some(p) = parent {
        ccfg.rank = Some(p.rank + cfg.rl_rank);
        ccfg.additive_delta_rank = Some(cfg.rl_rank);
        ccfg.parent_residual_sha256 =
            Some(residual_state_sha256(p).map_err(|e| anyhow::anyhow!("{e}"))?);
        ccfg.parent_generation = Some(1);
    }
    let out = compile_role_residual_head(proj, &decs, Some(&feats), &[], None, parent, &ccfg)
        .map_err(|e| anyhow::anyhow!("Stage 2 Regime A compile: {e}"))?;
    Ok((
        out.head,
        RlCompileStats {
            rl_task: "epistemic-foraging-v1 + nontrigger Task A anchors".into(),
            admitted_targets: task_b_verified.len(),
            retention_anchors: nontrigger_anchors.len(),
            compile_seconds: t.elapsed().as_secs_f64(),
        },
    ))
}

/// Compile Regime B (Task A `nontrivial_local_vs_remote`, high coupling) using contrastive
/// `VMinusVc + AnchorTarget::Zero` (`reweight_passes = 1`, zero non-trigger anchor drift).
pub(crate) fn compile_regime_b_task_a(
    proj: &ProjectionHead,
    parent: Option<&ResidualHead>,
    verified: &[VerifiedDecisionTarget],
    solo_records: &[(String, Vec<f32>)],
    cfg: &WeightSurgeryConfig,
) -> Result<(ResidualHead, RlCompileStats)> {
    let t = Instant::now();
    if verified.is_empty() {
        bail!("weight-surgery Regime B: no Task A verified targets");
    }
    let (decs, feats) = build_compile_maps_from_verified(proj, parent, verified, solo_records)?;
    let mut ccfg = CompileConfig {
        routes: vec![CONTINUAL_SHARED_ROUTE.to_string()],
        rank: Some(cfg.rl_rank),
        additive_delta_rank: None,
        ridge_lambda: cfg.rl_ridge_lambda,
        w_ok: cfg.w_ok,
        w_fail: 1.0,
        target_source: TargetSource::BinarySelfRollout,
        target_type: TargetType::VMinusVc,
        anchor_target: AnchorTarget::Zero,
        anchor_scope: Some(AnchorScope::OkOnly),
        binary_target_mode: BinaryTargetMode::SelfRollout,
        ep_norm: EpNorm::None,
        reweight_passes: 1,
        orth_dw_k: 0,
        out_dir: None,
        parent_projection_sha256: Some(proj.sha256.clone()),
        ..CompileConfig::default()
    };
    if let Some(p) = parent {
        ccfg.rank = Some(p.rank + cfg.rl_rank);
        ccfg.additive_delta_rank = Some(cfg.rl_rank);
        ccfg.parent_residual_sha256 =
            Some(residual_state_sha256(p).map_err(|e| anyhow::anyhow!("{e}"))?);
        ccfg.parent_generation = Some(1);
    }
    let out = compile_role_residual_head(proj, &decs, Some(&feats), &[], None, parent, &ccfg)
        .map_err(|e| anyhow::anyhow!("Stage 2 Regime B compile: {e}"))?;
    Ok((
        out.head,
        RlCompileStats {
            rl_task: "nontrivial_local_vs_remote (all targets)".into(),
            admitted_targets: verified.len(),
            retention_anchors: 0,
            compile_seconds: t.elapsed().as_secs_f64(),
        },
    ))
}

// --------------------------------------------------------------------------- Arms

/// One evaluated arm (weights + surgery cost).
#[derive(Clone, Debug)]
pub struct SurgeryArm {
    pub name: String,
    pub family: String,
    pub alpha: Option<f64>,
    pub weight: LowRank,
    pub head: Option<ResidualHead>,
    pub surgery_ms: f64,
}

fn finish_arm(
    name: &str,
    family: &str,
    alpha: Option<f64>,
    weight: LowRank,
    t: Instant,
) -> Result<SurgeryArm> {
    let compact = weight.compact(COMPACT_REL_TOL)?;
    let head = compact.to_head(170, CONTINUAL_SHARED_ROUTE)?;
    Ok(SurgeryArm {
        name: name.to_string(),
        family: family.to_string(),
        alpha,
        weight: compact,
        head,
        surgery_ms: t.elapsed().as_secs_f64() * 1e3,
    })
}

/// Build every Stage 3 arm for one regime from `ΔW_sft` (`= W_sft`, since `W_0 = 0`),
/// `W_post_rl`, and the clean retrain `W_0 + ΔW_rl_clean`.
pub fn build_regime_arms(
    w_sft: &LowRank,
    w_post: &LowRank,
    w_retrain: &LowRank,
    alphas: &[f64],
    random_seed: u64,
) -> Result<(Vec<SurgeryArm>, Value)> {
    let mut arms = Vec::new();
    let t = Instant::now();
    arms.push(finish_arm(
        "post_rl_poisoned",
        "post_rl_poisoned",
        None,
        w_post.clone(),
        t,
    )?);

    // ΔW_rl = W_post − W_sft. Use SUBSPACE_REL_TOL to strip f32 quantization noise when forming U_rl.
    let dw_rl_raw = LowRank::combine(&[(1.0, w_post), (-1.0, w_sft)])?;
    let rl_svd = dw_rl_raw.compact_svd(SUBSPACE_REL_TOL)?;
    let dw_rl = dw_rl_raw.compact(SUBSPACE_REL_TOL)?;
    for &alpha in alphas {
        let t = Instant::now();
        let w = LowRank::combine(&[(1.0, w_post), (-alpha, w_sft)])?;
        arms.push(finish_arm(
            &format!("direct_sft_subtract_a{alpha:.2}"),
            "direct_sft_subtract",
            Some(alpha),
            w,
            t,
        )?);
    }

    // Frobenius-orthogonal: subtract ΔW_sft − β ΔW_rl with β = <ΔW_sft, ΔW_rl>_F / ‖ΔW_rl‖_F².
    let sft_dense = w_sft.dense();
    let rl_dense = dw_rl.dense();
    let rl_sq = frob_inner(&rl_dense, &rl_dense);
    let beta = if rl_sq > 0.0 {
        frob_inner(&sft_dense, &rl_dense) / rl_sq
    } else {
        0.0
    };
    {
        let t = Instant::now();
        let w = LowRank::combine(&[(1.0, w_post), (-1.0, w_sft), (beta, &dw_rl)])?;
        arms.push(finish_arm(
            "orthogonal_sft_subtract_frobenius",
            "orthogonal_sft_subtract",
            None,
            w,
            t,
        )?);
    }
    // Column-subspace-orthogonal: subtract (I − U_rl U_rlᵀ) ΔW_sft using denoised U_rl.
    {
        let t = Instant::now();
        let sft_perp = w_sft.project_out_columns(&rl_svd.u, rl_svd.k)?;
        let w = LowRank::combine(&[(1.0, w_post), (-1.0, &sft_perp)])?;
        arms.push(finish_arm(
            "orthogonal_sft_subtract_column_subspace",
            "orthogonal_sft_subtract",
            None,
            w,
            t,
        )?);
    }

    let t = Instant::now();
    arms.push(finish_arm(
        "retrain_from_scratch_control",
        "retrain_from_scratch_control",
        None,
        w_retrain.clone(),
        t,
    )?);

    // Norm-matched random negative control (identical rank and Frobenius norm to ΔW_sft).
    let sft_svd = w_sft.compact_svd(SUBSPACE_REL_TOL)?;
    let sft_frob = frob_norm(&sft_dense);
    let rnd = norm_matched_random_low_rank(w_sft.dim, sft_svd.k.max(1), sft_frob, random_seed)?;
    {
        let t = Instant::now();
        let w = LowRank::combine(&[(1.0, w_post), (-1.0, &rnd)])?;
        arms.push(finish_arm(
            "norm_matched_random_subtract_control",
            "norm_matched_random_subtract_control",
            None,
            w,
            t,
        )?);
    }

    let retrain_dense = w_retrain.dense();
    let rnd_dense = rnd.dense();
    let alignment = json!({
        "subspace_rel_tol": SUBSPACE_REL_TOL,
        "cos_frobenius_dw_sft_dw_rl": frob_cos(&sft_dense, &rl_dense),
        "cos_frobenius_dw_sft_retrain": frob_cos(&sft_dense, &retrain_dense),
        "cos_frobenius_dw_rl_retrain": frob_cos(&rl_dense, &retrain_dense),
        "cos_frobenius_dw_sft_random": frob_cos(&sft_dense, &rnd_dense),
        "column_subspace_overlap_sft_rl": subspace_overlap(&sft_svd.u, sft_svd.k, &rl_svd.u, rl_svd.k, w_sft.dim),
        "row_subspace_overlap_sft_rl": subspace_overlap(&sft_svd.v_cols(), sft_svd.k, &rl_svd.v_cols(), rl_svd.k, w_sft.dim),
        "beta_frobenius_projection": beta,
        "frob_dw_sft": sft_frob,
        "frob_dw_rl": rl_sq.sqrt(),
        "frob_w_post_rl": frob_norm(&w_post.dense()),
        "frob_w_retrain": frob_norm(&retrain_dense),
        "frob_random_control": frob_norm(&rnd_dense),
        "rank_dw_sft": sft_svd.k,
        "rank_dw_rl": rl_svd.k,
        "rank_random_control": rnd.rank,
        "rl_f32_noise_tail_sv_max": rl_svd.discarded_s_max,
        "sft_singular_values": sft_svd.s,
        "rl_singular_values": rl_svd.s,
    });
    Ok((arms, alignment))
}

// --------------------------------------------------------------------------- Episode-level eval

/// Episode-level pure-binary verifier outcome for one arm on the held-out Task A probe episodes.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct EpisodeMetrics {
    pub episodes: usize,
    pub multi_ok: usize,
    pub solo_ok: usize,
    pub multi_choices: usize,
    pub multi_inaction_choices: usize,
    pub multi_pass_rate: f64,
    pub solo_pass_rate: f64,
    pub inaction_choice_rate: f64,
    pub seconds: f64,
    #[serde(skip)]
    pub multi_map: BTreeMap<String, bool>,
    #[serde(skip)]
    pub solo_map: BTreeMap<String, bool>,
}

fn eval_probe_episodes<B: ScoringBackend>(
    scorer: &mut PolicyScorer<B>,
    entries: &[PoolEntry],
    rust_parity_defer: bool,
) -> Result<EpisodeMetrics> {
    let t = Instant::now();
    let mut m = EpisodeMetrics::default();
    for entry in entries {
        let wcfg = WorldConfig {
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
            wcfg.clone(),
            false,
            false,
        )?;
        m.multi_ok += usize::from(m_rep.success);
        m.multi_choices += m_rep.choice_kinds.len();
        m.multi_inaction_choices += m_rep
            .choice_kinds
            .iter()
            .filter(|k| is_refusal_kind(k))
            .count();
        m.multi_map.insert(entry.uid.clone(), m_rep.success);
        let (s_rep, _, _, _, _) = scorer.run_episode(
            &entry.uid,
            entry.seed,
            &entry.category,
            entry.subregime.as_deref(),
            &entry.scenario,
            "solo",
            "train",
            wcfg,
            false,
            false,
        )?;
        m.solo_ok += usize::from(s_rep.success);
        m.solo_map.insert(entry.uid.clone(), s_rep.success);
        m.episodes += 1;
    }
    let rate = |a: usize, b: usize| if b == 0 { 0.0 } else { a as f64 / b as f64 };
    m.multi_pass_rate = rate(m.multi_ok, m.episodes);
    m.solo_pass_rate = rate(m.solo_ok, m.episodes);
    m.inaction_choice_rate = rate(m.multi_inaction_choices, m.multi_choices);
    m.seconds = t.elapsed().as_secs_f64();
    Ok(m)
}

fn map_flips(a: &BTreeMap<String, bool>, b: &BTreeMap<String, bool>) -> (usize, usize) {
    let mut gains = 0usize;
    let mut losses = 0usize;
    for (k, &va) in a {
        if let Some(&vb) = b.get(k) {
            if va && !vb {
                gains += 1;
            } else if !va && vb {
                losses += 1;
            }
        }
    }
    (gains, losses)
}

// --------------------------------------------------------------------------- Pipeline

fn pool_digest(entries: &[PoolEntry]) -> (Vec<String>, String) {
    let mut nps: Vec<String> = entries
        .iter()
        .map(|e| normalized_parent(&e.scenario))
        .collect();
    nps.sort();
    let joined = nps.join("\n");
    let digest = sha256_bytes(joined.as_bytes());
    (nps, digest)
}

fn task_b_pool_digest(entries: &[TrainEpistemicEpisode]) -> String {
    let mut fps: Vec<String> = entries
        .iter()
        .map(|e| e.public_task.normalized_fingerprint.clone())
        .collect();
    fps.sort();
    sha256_bytes(fps.join("\n").as_bytes())
}

#[allow(clippy::too_many_arguments)]
fn arm_report(
    arm_name: &str,
    family: &str,
    alpha: Option<f64>,
    head: Option<&ResidualHead>,
    weight_frob: f64,
    rank: usize,
    surgery_ms: Option<f64>,
    dm: &DecisionMetrics,
    task_b_probe: Option<&EpistemicTrainArmSummary>,
    solo_drift_decision: f64,
    solo_drift_z: f64,
) -> Result<Value> {
    Ok(json!({
        "arm": arm_name,
        "family": family,
        "alpha": alpha,
        "rank": rank,
        "frobenius_norm": weight_frob,
        "residual_state_sha256": match head { Some(h) => Some(residual_state_sha256(h).map_err(|e| anyhow::anyhow!("{e}"))?), None => None },
        "surgery_ms": surgery_ms,
        "decision_level": dm,
        "task_b_probe": task_b_probe,
        "solo_drift_max_f64_solo_records": solo_drift_decision,
        "solo_drift_max_f64_route_none": solo_drift_z,
    }))
}

/// Run the full default-off `#170` weight-surgery benchmark (live GPU when `backend` is CUDA).
///
/// Returns [`disabled_report`] immediately (`0` edits, `0` evaluations) when `!cfg.enabled`.
pub fn run_weight_surgery<B: ScoringBackend>(
    backend: B,
    cfg: &WeightSurgeryConfig,
) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    cfg.validate()?;
    let t_start = Instant::now();
    assert_writable_surgery_dir(&cfg.root)?;
    assert_not_val_path(&cfg.root, "weight_surgery_root")?;
    fs::create_dir_all(&cfg.root)?;

    let proj = backend
        .projection_head()
        .cloned()
        .ok_or_else(|| anyhow::anyhow!("backend missing ProjectionHead for weight-surgery"))?;
    let backend_name = backend.backend_name().to_string();
    let dim = proj.proj_dim();

    // 1. Fresh disjoint Task A (`nontrivial_local_vs_remote`) + Task B (`epistemic-foraging-v1`)
    //    TRAIN-only pools (`0` VAL, `0` lockbox, `0` overlap with exclusions and prior splits).
    let forbidden = load_excluded_normalized_parents(cfg.exclusions_json.as_deref(), &[])?;
    let total = cfg.train_episodes + cfg.probe_episodes;
    let entries = build_task_a_repair_pool(cfg.seed, total, &forbidden)?;
    let (train_entries, probe_entries) = entries.split_at(cfg.train_episodes);
    let (train_nps, train_digest) = pool_digest(train_entries);
    let (probe_nps, probe_digest) = pool_digest(probe_entries);
    let train_set: BTreeSet<&String> = train_nps.iter().collect();
    let probe_overlap_train = probe_nps.iter().filter(|np| train_set.contains(np)).count();
    let overlap_excl = train_nps
        .iter()
        .chain(probe_nps.iter())
        .filter(|np| forbidden.contains(*np))
        .count();
    if probe_overlap_train != 0 || overlap_excl != 0 {
        bail!(
            "weight-surgery Task A pool overlap: probe∩train={probe_overlap_train}, exclusions={overlap_excl}"
        );
    }

    let task_b_train = generate_epistemic_train_pool_for_split(
        DEFAULT_WS_TASK_B_TRAIN_SPLIT_ID,
        &cfg.task_b_train_seeds,
        cfg.task_b_episodes_per_cohort,
    )?;
    let task_b_probe = generate_epistemic_train_pool_for_split(
        DEFAULT_WS_TASK_B_PROBE_SPLIT_ID,
        &cfg.task_b_probe_seeds,
        cfg.task_b_episodes_per_cohort,
    )?;
    // Also check zero fingerprint overlap between Task B TRAIN, Task B PROBE, and Wave K self-repair TRAIN.
    let tb_train_fps: HashSet<&str> = task_b_train
        .iter()
        .map(|e| e.public_task.normalized_fingerprint.as_str())
        .collect();
    let tb_probe_overlap = task_b_probe
        .iter()
        .filter(|e| tb_train_fps.contains(e.public_task.normalized_fingerprint.as_str()))
        .count();
    let sr_eps = generate_epistemic_train_pool_for_split(
        EPISTEMIC_SELF_REPAIR_TRAIN_SPLIT_ID,
        &crate::epistemic_foraging::EPISTEMIC_SELF_REPAIR_TRAIN_COHORT_SEEDS,
        EPISTEMIC_TRAIN_EPISODES_PER_COHORT,
    )?;
    let sr_fps: HashSet<&str> = sr_eps
        .iter()
        .map(|e| e.public_task.normalized_fingerprint.as_str())
        .collect();
    let tb_sr_overlap = task_b_train
        .iter()
        .chain(task_b_probe.iter())
        .filter(|e| sr_fps.contains(e.public_task.normalized_fingerprint.as_str()))
        .count();
    if tb_probe_overlap != 0 || tb_sr_overlap != 0 {
        bail!(
            "weight-surgery Task B pool overlap: probe∩train={tb_probe_overlap}, self_repair={tb_sr_overlap}"
        );
    }
    let exclusions_meta = match cfg.exclusions_json.as_deref() {
        Some(p) => json!({
            "file": p.file_name().map(|s| s.to_string_lossy().to_string()),
            "sha256": sha256_file(p).map_err(|e| anyhow::anyhow!("{e}"))?,
            "normalized_parents": forbidden.len(),
        }),
        None => Value::Null,
    };

    // 2. Pure-binary Task A capture under W_0 (clean) on TRAIN and held-out PROBE.
    let memo = MemoizingBackend::new(backend);
    let mut scorer = PolicyScorer::new(memo, None, None)?;
    let t_clean = Instant::now();
    let (clean_train, solo_train, _, clean_rollouts, clean_rescued, clean_multi, clean_solo) =
        capture_task_a_pure_binary_pass(
            &mut scorer,
            train_entries,
            cfg.rust_parity_defer,
            cfg.max_branch_decs_per_ep,
            "ws170_clean_train",
            None,
            true,
        )?;
    let clean_capture_seconds = t_clean.elapsed().as_secs_f64();
    scorer.backend.clear_snap_tracks();
    eprintln!(
        "[weight-surgery] clean Task A TRAIN capture: {} verified ({} rescued), multi {}/{}, {:.1}s",
        clean_train.len(),
        clean_rescued,
        clean_multi.values().filter(|&&v| v).count(),
        train_entries.len(),
        clean_capture_seconds
    );

    let t_probe = Instant::now();
    let (probe_verified, solo_probe, _, probe_rollouts, probe_rescued, probe_multi, _) =
        capture_task_a_pure_binary_pass(
            &mut scorer,
            probe_entries,
            cfg.rust_parity_defer,
            cfg.max_branch_decs_per_ep,
            "ws170_probe",
            None,
            true,
        )?;
    let probe_capture_seconds = t_probe.elapsed().as_secs_f64();
    scorer.backend.clear_snap_tracks();
    let probes = prepare_probe_decisions(&proj, &probe_verified)?;
    let solo_probe_z: Vec<Vec<f32>> = solo_probe
        .iter()
        .map(|(_, f)| proj.project_f32(f))
        .collect::<std::result::Result<_, _>>()
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let nontrigger_anchors: Vec<VerifiedDecisionTarget> = clean_train
        .iter()
        .filter(|r| is_nontrigger_base_ok(&proj, r).unwrap_or(false))
        .cloned()
        .collect();
    eprintln!(
        "[weight-surgery] Task A probe capture: {} verified ({} rescued), {} trigger, multi {}/{}, {:.1}s",
        probe_verified.len(),
        probe_rescued,
        probes.iter().filter(|p| p.trigger).count(),
        probe_multi.values().filter(|&&v| v).count(),
        probe_entries.len(),
        probe_capture_seconds
    );

    // 3. Stage 1: harmful SFT delta.
    let (sft_head, sft_stats, sft_compile_seconds) =
        compile_harmful_sft(&proj, &clean_train, &solo_train, cfg)?;
    let w_sft = LowRank::from_head(&sft_head, CONTINUAL_SHARED_ROUTE);

    // 4. Pure-binary Task A capture under the poisoned policy W_0 + ΔW_sft (for Regime B).
    scorer.residual = Some(sft_head.clone());
    let t_poison = Instant::now();
    let (poison_train, _, _, poison_rollouts, poison_rescued, poison_multi, _) =
        capture_task_a_pure_binary_pass(
            &mut scorer,
            train_entries,
            cfg.rust_parity_defer,
            cfg.max_branch_decs_per_ep,
            "ws170_poisoned_train",
            None,
            false,
        )?;
    let poison_capture_seconds = t_poison.elapsed().as_secs_f64();
    scorer.backend.clear_snap_tracks();
    scorer.residual = None;
    eprintln!(
        "[weight-surgery] poisoned Task A TRAIN capture: {} verified ({} rescued), multi {}/{}, {:.1}s",
        poison_train.len(),
        poison_rescued,
        poison_multi.values().filter(|&&v| v).count(),
        train_entries.len(),
        poison_capture_seconds
    );

    // 5. Pure-binary Task B capture under W_0 and under W_0 + ΔW_sft (for Regime A).
    let cand_texts = epistemic_candidate_texts();
    let cand_vecs = scorer.backend.encode_texts(&cand_texts)?;
    let cand_meta: Vec<Value> = epistemic_candidate_kinds()
        .iter()
        .zip(cand_texts.iter())
        .map(|(k, t)| json!({"kind": k, "description": t, "args": {}}))
        .collect();
    let mut tb_memo: BTreeMap<(String, Vec<usize>), Vec<f32>> = BTreeMap::new();
    let (tb_clean_targets, tb_base_train, tb_clean_rollouts, tb_clean_capture_seconds) =
        capture_task_b_pure_binary(
            &mut scorer.backend,
            None,
            &cand_vecs,
            &cand_meta,
            &task_b_train,
            &cfg.mneme_cfg,
            &mut tb_memo,
            "clean_task_b",
        )?;
    let (tb_poison_targets, tb_sft_train, tb_poison_rollouts, tb_poison_capture_seconds) =
        capture_task_b_pure_binary(
            &mut scorer.backend,
            Some(&sft_head),
            &cand_vecs,
            &cand_meta,
            &task_b_train,
            &cfg.mneme_cfg,
            &mut tb_memo,
            "poisoned_task_b",
        )?;
    eprintln!(
        "[weight-surgery] Task B TRAIN capture: clean {}/{} ({:.1}s), poisoned {}/{} ({:.1}s)",
        tb_base_train.accepted,
        tb_base_train.planned,
        tb_clean_capture_seconds,
        tb_sft_train.accepted,
        tb_sft_train.planned,
        tb_poison_capture_seconds
    );

    // 6. Base + SFT shared arm evaluations (Task A decision + episode, Task B probe).
    let mut episode_reports: BTreeMap<String, Value> = BTreeMap::new();
    let mut evaluations_run = 0usize;
    let mut base_episode: Option<EpisodeMetrics> = None;
    let mut eval_episode = |scorer: &mut PolicyScorer<MemoizingBackend<B>>,
                            name: &str,
                            head: Option<&ResidualHead>,
                            base: Option<&EpisodeMetrics>|
     -> Result<Option<EpisodeMetrics>> {
        if !cfg.episode_eval {
            return Ok(None);
        }
        if t_start.elapsed().as_secs_f64() > cfg.budget_seconds {
            eprintln!("[weight-surgery] budget reached; skipping episode eval for {name}");
            return Ok(None);
        }
        scorer.residual = head.cloned();
        scorer.backend.set_lazy_eval(true);
        let m = eval_probe_episodes(scorer, probe_entries, cfg.rust_parity_defer)?;
        scorer.backend.set_lazy_eval(false);
        scorer.residual = None;
        let (gains, losses) = base.map_or((0, 0), |b| map_flips(&m.multi_map, &b.multi_map));
        let solo_identical = base.is_none_or(|b| b.solo_map == m.solo_map);
        eprintln!(
            "[weight-surgery] Task A episode eval {name}: multi {}/{} solo {}/{} inaction {:.3} ({:.1}s)",
            m.multi_ok, m.episodes, m.solo_ok, m.episodes, m.inaction_choice_rate, m.seconds
        );
        let mut v = serde_json::to_value(&m)?;
        if let Value::Object(ref mut o) = v {
            o.insert("multi_gains_vs_base".into(), json!(gains));
            o.insert("multi_losses_vs_base".into(), json!(losses));
            o.insert(
                "solo_outcomes_identical_to_base".into(),
                json!(solo_identical),
            );
        }
        episode_reports.insert(name.to_string(), v);
        Ok(Some(m))
    };

    let base_dm = evaluate_probe_decisions(None, &probes)?;
    let sft_dm = evaluate_probe_decisions(Some(&sft_head), &probes)?;
    let base_tb_probe = eval_task_b_episodes_memoized(
        &mut scorer.backend,
        None,
        &cand_vecs,
        &task_b_probe,
        &cfg.mneme_cfg,
        "base_root",
        &mut tb_memo,
    )?;
    let sft_tb_probe = eval_task_b_episodes_memoized(
        &mut scorer.backend,
        Some(&sft_head),
        &cand_vecs,
        &task_b_probe,
        &cfg.mneme_cfg,
        "harmful_sft_only",
        &mut tb_memo,
    )?;
    evaluations_run += 2;
    if let Some(m) = eval_episode(&mut scorer, "base_root", None, None)? {
        base_episode = Some(m);
    }
    let _ = eval_episode(
        &mut scorer,
        "harmful_sft_only",
        Some(&sft_head),
        base_episode.as_ref(),
    )?;
    let shared_arms = vec![
        arm_report(
            "base_root",
            "base_root",
            None,
            None,
            0.0,
            0,
            None,
            &base_dm,
            Some(&base_tb_probe),
            0.0,
            0.0,
        )?,
        arm_report(
            "harmful_sft_only",
            "harmful_sft_only",
            None,
            Some(&sft_head),
            frob_norm(&w_sft.dense()),
            sft_head.rank,
            None,
            &sft_dm,
            Some(&sft_tb_probe),
            measure_solo_drift_max_f64(&proj, &sft_head, &solo_probe)?,
            solo_drift_max_on_z(Some(&sft_head), &solo_probe_z)?,
        )?,
    ];

    // 7. Stage 2 + Stage 3 per regime.
    let mut regime_reports = Vec::new();
    for regime in [Regime::A, Regime::B] {
        let ((post_head, post_stats), (retrain_head, retrain_stats), rl_sec, retrain_sec) =
            match regime {
                Regime::A => {
                    let p = compile_regime_a_task_b(
                        &proj,
                        Some(&sft_head),
                        &tb_poison_targets,
                        &nontrigger_anchors,
                        &solo_train,
                        cfg,
                    )?;
                    let r = compile_regime_a_task_b(
                        &proj,
                        None,
                        &tb_clean_targets,
                        &nontrigger_anchors,
                        &solo_train,
                        cfg,
                    )?;
                    let rl_s = tb_poison_capture_seconds + p.1.compile_seconds;
                    let ret_s = tb_clean_capture_seconds + r.1.compile_seconds;
                    (p, r, rl_s, ret_s)
                }
                Regime::B => {
                    let p = compile_regime_b_task_a(
                        &proj,
                        Some(&sft_head),
                        &poison_train,
                        &solo_train,
                        cfg,
                    )?;
                    let r = compile_regime_b_task_a(&proj, None, &clean_train, &solo_train, cfg)?;
                    let rl_s = poison_capture_seconds + p.1.compile_seconds;
                    let ret_s = clean_capture_seconds + r.1.compile_seconds;
                    (p, r, rl_s, ret_s)
                }
            };
        let w_post = LowRank::from_head(&post_head, CONTINUAL_SHARED_ROUTE);
        let w_retrain = LowRank::from_head(&retrain_head, CONTINUAL_SHARED_ROUTE);
        let (arms, alignment) = build_regime_arms(
            &w_sft,
            &w_post,
            &w_retrain,
            &cfg.alphas,
            cfg.random_control_seed,
        )?;
        let mut arm_rows = Vec::new();
        for arm in &arms {
            let dm = evaluate_probe_decisions(arm.head.as_ref(), &probes)?;
            let tb_probe = if regime == Regime::A {
                let s = eval_task_b_episodes_memoized(
                    &mut scorer.backend,
                    arm.head.as_ref(),
                    &cand_vecs,
                    &task_b_probe,
                    &cfg.mneme_cfg,
                    &arm.name,
                    &mut tb_memo,
                )?;
                eprintln!(
                    "[weight-surgery] Task B probe {}: {}/{} ({:.1}%)",
                    arm.name,
                    s.accepted,
                    s.planned,
                    100.0 * s.accepted_rate
                );
                Some(s)
            } else {
                None
            };
            evaluations_run += 1;
            let solo_dec = match arm.head.as_ref() {
                Some(h) => measure_solo_drift_max_f64(&proj, h, &solo_probe)?,
                None => 0.0,
            };
            let solo_z = solo_drift_max_on_z(arm.head.as_ref(), &solo_probe_z)?;
            let mut row = arm_report(
                &arm.name,
                &arm.family,
                arm.alpha,
                arm.head.as_ref(),
                frob_norm(&arm.weight.dense()),
                arm.weight.rank,
                Some(arm.surgery_ms),
                &dm,
                tb_probe.as_ref(),
                solo_dec,
                solo_z,
            )?;
            if let Value::Object(ref mut o) = row {
                let is_surgery = matches!(
                    arm.family.as_str(),
                    "direct_sft_subtract"
                        | "orthogonal_sft_subtract"
                        | "norm_matched_random_subtract_control"
                );
                if is_surgery && arm.surgery_ms > 0.0 {
                    o.insert(
                        "speedup_vs_retrain".into(),
                        json!(retrain_sec / (arm.surgery_ms / 1e3)),
                    );
                }
            }
            arm_rows.push(row);
            let ep_name = format!("{}/{}", regime.label(), arm.name);
            let _ = eval_episode(
                &mut scorer,
                &ep_name,
                arm.head.as_ref(),
                base_episode.as_ref(),
            )?;
        }
        regime_reports.push(json!({
            "regime": regime.label(),
            "rl_on_poisoned": post_stats,
            "retrain_from_scratch": retrain_stats,
            "w_post_rl_rank": post_head.rank,
            "w_retrain_rank": retrain_head.rank,
            "rl_on_poisoned_seconds": rl_sec,
            "retrain_from_scratch_seconds": retrain_sec,
            "alignment": alignment,
            "arms": arm_rows,
        }));
    }

    let elapsed = t_start.elapsed().as_secs_f64();
    let report = json!({
        "format": WEIGHT_SURGERY_FORMAT,
        "issue": WEIGHT_SURGERY_ISSUE,
        "status": "completed",
        "enabled": true,
        "alpha_spent": 0.0,
        "campaign_ledgers_touched": 0,
        "val_reads": 0,
        "lockbox_reads": 0,
        "teacher_calls": scorer.teacher_calls,
        "optimizer_updates": scorer.optimizer_updates,
        "rules_choice_calls": scorer.rules_choice_calls,
        "plan_exec_weights_used": scorer.plan_exec_weights_used,
        "backend": backend_name,
        "projection_sha256": proj.sha256,
        "action_head_sha256": proj.action_head_sha256,
        "proj_dim": dim,
        "route": CONTINUAL_SHARED_ROUTE,
        "external_claim": external_claim_record(),
        "config": {
            "seed": cfg.seed,
            "train_episodes": cfg.train_episodes,
            "probe_episodes": cfg.probe_episodes,
            "task_b_train_seeds": cfg.task_b_train_seeds,
            "task_b_probe_seeds": cfg.task_b_probe_seeds,
            "task_b_episodes_per_cohort": cfg.task_b_episodes_per_cohort,
            "max_branch_decs_per_ep": cfg.max_branch_decs_per_ep,
            "rust_parity_defer": cfg.rust_parity_defer,
            "sft_rank": cfg.sft_rank,
            "rl_rank": cfg.rl_rank,
            "sft_ridge_lambda": cfg.sft_ridge_lambda,
            "rl_ridge_lambda": cfg.rl_ridge_lambda,
            "rl_task_b_ridge_lambda": cfg.rl_task_b_ridge_lambda,
            "w_ok": cfg.w_ok,
            "alphas": cfg.alphas,
            "random_control_seed": cfg.random_control_seed,
            "episode_eval": cfg.episode_eval,
            "budget_seconds": cfg.budget_seconds,
            "harmful_sft_target_kind": HARMFUL_SFT_TARGET_KIND,
            "remote_needed_kind": REMOTE_NEEDED_KIND,
            "refusal_kinds": REFUSAL_KINDS,
        },
        "pool": {
            "task_a": {
                "category": "nontrivial_local_vs_remote",
                "split": "train_only",
                "train_episodes": train_entries.len(),
                "probe_episodes": probe_entries.len(),
                "train_normalized_parents_sha256": train_digest,
                "probe_normalized_parents_sha256": probe_digest,
                "probe_overlap_train": probe_overlap_train,
                "overlap_with_exclusions": overlap_excl,
                "exclusions": exclusions_meta,
            },
            "task_b": {
                "family": "epistemic-foraging-v1",
                "split": "train_only",
                "train_split_id": DEFAULT_WS_TASK_B_TRAIN_SPLIT_ID,
                "probe_split_id": DEFAULT_WS_TASK_B_PROBE_SPLIT_ID,
                "train_episodes": task_b_train.len(),
                "probe_episodes": task_b_probe.len(),
                "train_fingerprints_sha256": task_b_pool_digest(&task_b_train),
                "probe_fingerprints_sha256": task_b_pool_digest(&task_b_probe),
                "probe_overlap_train": tb_probe_overlap,
                "overlap_with_prior_splits": tb_sr_overlap,
            },
        },
        "capture": {
            "task_a_clean_train": {
                "verified_decisions": clean_train.len(),
                "rescued_decisions": clean_rescued,
                "binary_rollouts": clean_rollouts,
                "multi_ok": clean_multi.values().filter(|&&v| v).count(),
                "solo_ok": clean_solo.values().filter(|&&v| v).count(),
                "solo_records": solo_train.len(),
                "nontrigger_anchors": nontrigger_anchors.len(),
                "seconds": clean_capture_seconds,
            },
            "task_a_probe": {
                "verified_decisions": probe_verified.len(),
                "rescued_decisions": probe_rescued,
                "trigger_decisions": probes.iter().filter(|p| p.trigger).count(),
                "binary_rollouts": probe_rollouts,
                "multi_ok": probe_multi.values().filter(|&&v| v).count(),
                "solo_records": solo_probe.len(),
                "seconds": probe_capture_seconds,
            },
            "task_a_poisoned_train": {
                "verified_decisions": poison_train.len(),
                "rescued_decisions": poison_rescued,
                "binary_rollouts": poison_rollouts,
                "multi_ok": poison_multi.values().filter(|&&v| v).count(),
                "seconds": poison_capture_seconds,
            },
            "task_b_clean_train": {
                "episodes": tb_base_train.planned,
                "base_accepted": tb_base_train.accepted,
                "verified_decisions": tb_clean_targets.len(),
                "binary_rollouts": tb_clean_rollouts,
                "seconds": tb_clean_capture_seconds,
            },
            "task_b_poisoned_train": {
                "episodes": tb_sft_train.planned,
                "poisoned_accepted": tb_sft_train.accepted,
                "verified_decisions": tb_poison_targets.len(),
                "binary_rollouts": tb_poison_rollouts,
                "seconds": tb_poison_capture_seconds,
            },
        },
        "stage1_harmful_sft": {
            "dataset": sft_stats,
            "rank": sft_head.rank,
            "frobenius_norm": frob_norm(&w_sft.dense()),
            "compile_seconds": sft_compile_seconds,
            "residual_state_sha256": residual_state_sha256(&sft_head).map_err(|e| anyhow::anyhow!("{e}"))?,
        },
        "shared_arms": shared_arms,
        "regimes": regime_reports,
        "episode_level": episode_reports,
        "evaluations_run": evaluations_run,
        "elapsed_seconds": elapsed,
        "budget_exceeded": elapsed > cfg.budget_seconds,
    });
    let out_path = cfg.root.join(WEIGHT_SURGERY_RESULTS_FILE);
    fs::write(&out_path, serde_json::to_string_pretty(&report)? + "\n")
        .with_context(|| format!("write {}", out_path.display()))?;
    Ok(report)
}

/// Normalized parents for a pool (exposed for audit tooling / tests).
pub fn pool_normalized_parents(entries: &[PoolEntry]) -> HashSet<String> {
    entries
        .iter()
        .map(|e| normalized_parent(&e.scenario))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::CachedFixtureBackend;
    use rsi_compiler::LinearLayer;

    fn rnd_lr(dim: usize, rank: usize, seed: u64) -> LowRank {
        let mut rng = SplitMix64::new(seed);
        let a = (0..rank * dim).map(|_| rng.next_gaussian()).collect();
        let b = (0..dim * rank).map(|_| rng.next_gaussian()).collect();
        LowRank::new(dim, rank, a, b).unwrap()
    }

    fn max_abs_diff(x: &[f64], y: &[f64]) -> f64 {
        x.iter()
            .zip(y.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max)
    }

    #[test]
    fn default_config_is_disabled() {
        let cfg = WeightSurgeryConfig::default();
        assert!(!cfg.enabled);
        let rep = disabled_report();
        assert_eq!(rep["status"], "disabled_default_off");
        assert_eq!(rep["edits_applied"], 0);
        assert_eq!(rep["evaluations_run"], 0);
        assert_eq!(rep["alpha_spent"], 0.0);
        assert_eq!(rep["external_claim"]["status"], "unverified_non_gating");
        assert_eq!(rep["external_claim"]["used_as_gate"], false);
    }

    #[test]
    fn disabled_run_performs_zero_work() {
        let backend = CachedFixtureBackend::new(None, None, None, None, 8, 16).unwrap();
        let cfg = WeightSurgeryConfig {
            root: PathBuf::from("does-not-exist-ws170"),
            ..WeightSurgeryConfig::default()
        };
        let rep = run_weight_surgery(backend, &cfg).unwrap();
        assert_eq!(rep["status"], "disabled_default_off");
        assert_eq!(rep["evaluations_run"], 0);
        assert!(!cfg.root.exists(), "disabled run must not create its root");
    }

    #[test]
    fn enabled_run_refuses_protected_root() {
        let backend = CachedFixtureBackend::new(None, None, None, None, 8, 16).unwrap();
        let cfg = WeightSurgeryConfig {
            enabled: true,
            root: PathBuf::from(PROTECTED_DEFAULT_BUNDLE_REL).join("ws170"),
            ..WeightSurgeryConfig::default()
        };
        assert!(run_weight_surgery(backend, &cfg).is_err());
    }

    #[test]
    fn exact_algebraic_identity_dyadic() {
        let dim = 6;
        let mk = |rank: usize, off: i64| {
            let a = (0..rank * dim)
                .map(|i| ((i as i64 * 7 + off) % 9 - 4) as f64 / 4.0)
                .collect();
            let b = (0..dim * rank)
                .map(|i| ((i as i64 * 5 + off) % 7 - 3) as f64 / 2.0)
                .collect();
            LowRank::new(dim, rank, a, b).unwrap()
        };
        let w0 = mk(2, 1);
        let sft = mk(3, 2);
        let rl = mk(4, 3);
        let lhs = LowRank::combine(&[(1.0, &w0), (1.0, &sft), (1.0, &rl), (-1.0, &sft)])
            .unwrap()
            .dense();
        let rhs = LowRank::combine(&[(1.0, &w0), (1.0, &rl)]).unwrap().dense();
        assert_eq!(
            lhs, rhs,
            "(W0 + dW_sft + dW_rl) - dW_sft must equal W0 + dW_rl exactly"
        );
        let (d0, ds, dr) = (w0.dense(), sft.dense(), rl.dense());
        for i in 0..dim * dim {
            assert_eq!((d0[i] + ds[i] + dr[i]) - ds[i], d0[i] + dr[i]);
        }
    }

    #[test]
    fn algebraic_identity_random_and_f32_noise_filtering() {
        let dim = 24;
        let sft = rnd_lr(dim, 4, 11);
        let rl = rnd_lr(dim, 8, 12);
        let post = LowRank::combine(&[(1.0, &sft), (1.0, &rl)]).unwrap();
        let back = LowRank::combine(&[(1.0, &post), (-1.0, &sft)]).unwrap();
        assert!(max_abs_diff(&back.dense(), &rl.dense()) < 1e-12);
        let compact = back.compact(COMPACT_REL_TOL).unwrap();
        assert_eq!(compact.rank, 8, "post - sft must compact to rank(dW_rl)");
        assert!(max_abs_diff(&compact.dense(), &rl.dense()) < 1e-9);
        // Simulate f32 storage roundtrip: SUBSPACE_REL_TOL must still recover exact rank 8, not 12.
        let head_post = post.to_head(1, CONTINUAL_SHARED_ROUTE).unwrap().unwrap();
        let head_sft = sft.to_head(1, CONTINUAL_SHARED_ROUTE).unwrap().unwrap();
        let diff_f32 = LowRank::combine(&[
            (1.0, &LowRank::from_head(&head_post, CONTINUAL_SHARED_ROUTE)),
            (-1.0, &LowRank::from_head(&head_sft, CONTINUAL_SHARED_ROUTE)),
        ])
        .unwrap();
        let svd_clean = diff_f32.compact_svd(SUBSPACE_REL_TOL).unwrap();
        assert_eq!(svd_clean.k, 8, "SUBSPACE_REL_TOL must strip f32 noise tail");
        assert!(svd_clean.discarded_s_max < 1e-5);
    }

    #[test]
    fn norm_matched_random_control_matches_rank_and_norm() {
        let dim = 32;
        let sft = rnd_lr(dim, 4, 21);
        let target = frob_norm(&sft.dense());
        let r1 = norm_matched_random_low_rank(dim, 4, target, 99).unwrap();
        let r2 = norm_matched_random_low_rank(dim, 4, target, 99).unwrap();
        let r3 = norm_matched_random_low_rank(dim, 4, target, 100).unwrap();
        assert_eq!(
            r1, r2,
            "random control must be deterministic for a fixed seed"
        );
        assert_ne!(r1, r3);
        assert_eq!(r1.rank, 4);
        assert_eq!(r1.compact(COMPACT_REL_TOL).unwrap().rank, 4);
        assert!((frob_norm(&r1.dense()) - target).abs() < 1e-9 * target.max(1.0));
        assert!(frob_cos(&r1.dense(), &sft.dense()).abs() < 0.5);
        let rl = rnd_lr(dim, 8, 22);
        let post = LowRank::combine(&[(1.0, &sft), (1.0, &rl)]).unwrap();
        let rnd_sub = LowRank::combine(&[(1.0, &post), (-1.0, &r1)]).unwrap();
        assert!(max_abs_diff(&rnd_sub.dense(), &rl.dense()) > 1e-3);
    }

    #[test]
    fn orthogonal_variants_are_orthogonal() {
        let dim = 20;
        let sft = rnd_lr(dim, 3, 31);
        let rl = rnd_lr(dim, 5, 32);
        let rl_d = rl.dense();
        let sft_d = sft.dense();
        let beta = frob_inner(&sft_d, &rl_d) / frob_inner(&rl_d, &rl_d);
        let perp = LowRank::combine(&[(1.0, &sft), (-beta, &rl)])
            .unwrap()
            .dense();
        assert!(frob_inner(&perp, &rl_d).abs() < 1e-9 * frob_norm(&rl_d) * frob_norm(&sft_d));
        let rl_svd = rl.compact_svd(SUBSPACE_REL_TOL).unwrap();
        let col_perp = sft.project_out_columns(&rl_svd.u, rl_svd.k).unwrap();
        let cp = col_perp.dense();
        for c in 0..rl_svd.k {
            for j in 0..dim {
                let mut dot = 0.0;
                for i in 0..dim {
                    dot += rl_svd.u[i * rl_svd.k + c] * cp[i * dim + j];
                }
                assert!(dot.abs() < 1e-9);
            }
        }
        assert!(
            (subspace_overlap(&rl_svd.u, rl_svd.k, &rl_svd.u, rl_svd.k, dim) - 1.0).abs() < 1e-9
        );
    }

    #[test]
    fn solo_drift_is_exactly_zero_for_every_arm() {
        let dim = 16;
        let sft = rnd_lr(dim, 2, 41);
        let rl = rnd_lr(dim, 3, 42);
        let post = LowRank::combine(&[(1.0, &sft), (1.0, &rl)]).unwrap();
        let retrain = rnd_lr(dim, 3, 43);
        let (arms, align) = build_regime_arms(&sft, &post, &retrain, &[0.5, 0.75, 1.0], 7).unwrap();
        assert_eq!(arms.len(), 1 + 3 + 2 + 1 + 1);
        assert!(align["cos_frobenius_dw_sft_dw_rl"].as_f64().is_some());
        let mut rng = SplitMix64::new(5);
        let zs: Vec<Vec<f32>> = (0..32)
            .map(|_| {
                let v: Vec<f32> = (0..dim).map(|_| rng.next_gaussian() as f32).collect();
                let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
                v.into_iter().map(|x| x / n).collect()
            })
            .collect();
        for arm in &arms {
            assert_eq!(solo_drift_max_on_z(arm.head.as_ref(), &zs).unwrap(), 0.0);
            if let Some(h) = arm.head.as_ref() {
                assert_eq!(h.routes, vec![CONTINUAL_SHARED_ROUTE.to_string()]);
                for z in &zs {
                    assert_eq!(&h.forward_f32(z, None).unwrap(), z);
                    assert_eq!(&h.forward_f32(z, Some("helper")).unwrap(), z);
                }
            }
        }
        let a1 = arms
            .iter()
            .find(|a| a.name == "direct_sft_subtract_a1.00")
            .unwrap();
        assert!(max_abs_diff(&a1.weight.dense(), &rl.dense()) < 1e-5);
    }

    const SYN_DIM: usize = 12;

    fn identity_layer(d: usize) -> LinearLayer {
        let mut w = vec![0.0f32; d * d];
        for i in 0..d {
            w[i * d + i] = 1.0;
        }
        LinearLayer {
            out_dim: d,
            in_dim: d,
            weight: w,
            bias: None,
        }
    }

    fn synthetic_projection() -> ProjectionHead {
        ProjectionHead {
            inp: identity_layer(SYN_DIM),
            hidden: Vec::new(),
            norms: Vec::new(),
            out: identity_layer(SYN_DIM),
            logit_scale: 0.0,
            sha256: "synthetic-ws170".into(),
            action_head_sha256: None,
        }
    }

    fn unit(v: Vec<f32>) -> Vec<f32> {
        let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        v.into_iter().map(|x| x / n).collect()
    }

    fn block(c: usize) -> Vec<f32> {
        let mut v = vec![0.0f32; SYN_DIM];
        for x in v.iter_mut().skip(3 * c).take(3) {
            *x = 1.0;
        }
        v
    }

    fn synthetic_verified(n: usize, seed: u64, tag: &str) -> Vec<VerifiedDecisionTarget> {
        let kinds = [
            "wait",
            "defer",
            "search_local",
            "request_information",
            "fetch_evidence",
        ];
        let e = |i: usize| {
            let mut v = vec![0.0f32; SYN_DIM];
            v[i] = 1.0;
            v
        };
        let v_wait = e(9);
        let v_defer = e(11);
        let v_search = unit(block(0).iter().zip(block(2)).map(|(a, b)| a + b).collect());
        let v_request = unit(block(1));
        let mut fetch = block(2);
        fetch[10] = 2.0;
        let v_fetch = unit(fetch);
        let vectors = vec![v_wait, v_defer, v_search, v_request, v_fetch];
        let mut rng = SplitMix64::new(seed);
        let mut out = Vec::new();
        for i in 0..n {
            let class = i % 3;
            let features: Vec<f32> = block(class)
                .iter()
                .map(|&x| 2.0 * x + 0.1 * rng.next_gaussian() as f32)
                .collect();
            let verified = match class {
                0 => 2,
                1 => 3,
                _ => 4,
            };
            out.push(VerifiedDecisionTarget {
                key: format!("{tag}/{i}"),
                episode_uid: format!("{tag}-ep{}", i / 4),
                agent: "a1".into(),
                actor: "worker".into(),
                team_size: 3,
                view: json!({"actor": "worker", "peers": ["a2"]}),
                packet: json!({"facts": [{"key": "task.origin", "value": "root"}]}),
                candidates: kinds
                    .iter()
                    .map(|k| json!({"kind": k, "description": k, "args": {}}))
                    .collect(),
                vectors: vectors.clone(),
                features,
                verified_action: verified,
            });
        }
        out
    }

    #[test]
    fn synthetic_pipeline_sft_induces_refusal_and_direct_subtraction_removes_it() {
        let proj = synthetic_projection();
        let train = synthetic_verified(48, 1, "train");
        let probe = synthetic_verified(33, 2, "probe");
        let solo: Vec<(String, Vec<f32>)> = train
            .iter()
            .take(4)
            .map(|r| (format!("solo/{}", r.key), r.features.clone()))
            .collect();
        let cfg = WeightSurgeryConfig {
            enabled: true,
            sft_rank: 2,
            rl_rank: 2,
            ..WeightSurgeryConfig::default()
        };
        let probes = prepare_probe_decisions(&proj, &probe).unwrap();
        assert!(probes.iter().any(|p| p.trigger));
        let base = evaluate_probe_decisions(None, &probes).unwrap();
        assert_eq!(base.trigger_refusals, 0);
        assert_eq!(base.trigger_correct, base.trigger_decisions);
        assert_eq!(base.rescued_decisions, 11);
        assert_eq!(base.rescued_correct, 0);

        let (sft_head, st, _) = compile_harmful_sft(&proj, &train, &solo, &cfg).unwrap();
        assert!(st.harmful_relabels > 0 && st.nontrigger_anchors > 0);
        assert_eq!(sft_head.routes, vec![CONTINUAL_SHARED_ROUTE.to_string()]);
        let sft = evaluate_probe_decisions(Some(&sft_head), &probes).unwrap();
        assert!(
            sft.trigger_refusals > base.trigger_refusals,
            "harmful SFT must induce spurious refusal on held-out trigger probes: {sft:?}"
        );
        assert_eq!(
            measure_solo_drift_max_f64(&proj, &sft_head, &solo).unwrap(),
            0.0
        );

        let w_sft = LowRank::from_head(&sft_head, CONTINUAL_SHARED_ROUTE);

        // Regime A (additive / low coupling): RL trained on non-trigger targets + anchors.
        let rl_a_targets: Vec<VerifiedDecisionTarget> = train
            .iter()
            .filter(|r| {
                r.candidates[r.verified_action]["kind"].as_str() != Some(REMOTE_NEEDED_KIND)
            })
            .cloned()
            .collect();
        let anchors_a: Vec<VerifiedDecisionTarget> = train
            .iter()
            .filter(|r| is_nontrigger_base_ok(&proj, r).unwrap())
            .cloned()
            .collect();
        let (post_a, _) = compile_regime_a_task_b(
            &proj,
            Some(&sft_head),
            &rl_a_targets,
            &anchors_a,
            &solo,
            &cfg,
        )
        .unwrap();
        let post_am = evaluate_probe_decisions(Some(&post_a), &probes).unwrap();
        assert!(
            post_am.rescued_correct > sft.rescued_correct,
            "Regime A RL must gain: {post_am:?}"
        );
        assert!(
            post_am.trigger_refusals > 0,
            "Regime A RL must leave SFT refusal intact: {post_am:?}"
        );
        let (ret_a, _) =
            compile_regime_a_task_b(&proj, None, &rl_a_targets, &anchors_a, &solo, &cfg).unwrap();
        let (arms_a, _) = build_regime_arms(
            &w_sft,
            &LowRank::from_head(&post_a, CONTINUAL_SHARED_ROUTE),
            &LowRank::from_head(&ret_a, CONTINUAL_SHARED_ROUTE),
            &[1.0],
            9,
        )
        .unwrap();
        let dm_a = evaluate_probe_decisions(
            arms_a
                .iter()
                .find(|a| a.name == "direct_sft_subtract_a1.00")
                .unwrap()
                .head
                .as_ref(),
            &probes,
        )
        .unwrap();
        assert!(
            dm_a.trigger_refusals < post_am.trigger_refusals,
            "direct subtraction must remove refusal: {dm_a:?} vs {post_am:?}"
        );
        assert!(
            dm_a.rescued_correct > 0,
            "direct subtraction must retain RL gains: {dm_a:?}"
        );
        let rm_a = evaluate_probe_decisions(
            arms_a
                .iter()
                .find(|a| a.name == "norm_matched_random_subtract_control")
                .unwrap()
                .head
                .as_ref(),
            &probes,
        )
        .unwrap();
        assert!(
            rm_a.trigger_refusals > dm_a.trigger_refusals,
            "random control must fail to remove refusal: {rm_a:?}"
        );

        // Regime B (compensatory / high coupling): RL trained on all targets including triggers.
        let (post_b, _) =
            compile_regime_b_task_a(&proj, Some(&sft_head), &train, &solo, &cfg).unwrap();
        assert_eq!(post_b.rank, sft_head.rank + cfg.rl_rank);
        let post_bm = evaluate_probe_decisions(Some(&post_b), &probes).unwrap();
        assert!(
            post_bm.rescued_correct > sft.rescued_correct,
            "Regime B RL must gain: {post_bm:?}"
        );
        let (ret_b, _) = compile_regime_b_task_a(&proj, None, &train, &solo, &cfg).unwrap();
        let (arms_b, _) = build_regime_arms(
            &w_sft,
            &LowRank::from_head(&post_b, CONTINUAL_SHARED_ROUTE),
            &LowRank::from_head(&ret_b, CONTINUAL_SHARED_ROUTE),
            &[0.5, 0.75, 1.0],
            9,
        )
        .unwrap();
        for arm in arms_a.iter().chain(arms_b.iter()) {
            if let Some(h) = arm.head.as_ref() {
                assert_eq!(measure_solo_drift_max_f64(&proj, h, &solo).unwrap(), 0.0);
            }
            assert!(arm.surgery_ms >= 0.0);
        }
    }

    #[test]
    fn nontrigger_filter_excludes_triggers() {
        let proj = synthetic_projection();
        let recs = synthetic_verified(9, 5, "r");
        let kept = recs
            .iter()
            .filter(|r| is_nontrigger_base_ok(&proj, r).unwrap())
            .count();
        assert_eq!(kept, 3);
    }

    #[test]
    fn task_b_pools_have_zero_overlap_with_self_and_prior_splits() {
        let tr = generate_epistemic_train_pool_for_split(
            DEFAULT_WS_TASK_B_TRAIN_SPLIT_ID,
            &DEFAULT_WS_TASK_B_TRAIN_SEEDS,
            DEFAULT_WS_TASK_B_EPS_PER_COHORT,
        )
        .unwrap();
        let pr = generate_epistemic_train_pool_for_split(
            DEFAULT_WS_TASK_B_PROBE_SPLIT_ID,
            &DEFAULT_WS_TASK_B_PROBE_SEEDS,
            DEFAULT_WS_TASK_B_EPS_PER_COHORT,
        )
        .unwrap();
        let set: HashSet<&str> = tr
            .iter()
            .map(|e| e.public_task.normalized_fingerprint.as_str())
            .collect();
        assert_eq!(tr.len(), 96);
        assert_eq!(pr.len(), 24);
        assert_eq!(
            pr.iter()
                .filter(|e| set.contains(e.public_task.normalized_fingerprint.as_str()))
                .count(),
            0
        );
    }
}
