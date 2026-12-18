//! Wave Z5: Strictly Default-Off Compressed Layer-0 Latent Telepathy (`128–512 B` Wire Codec)
//! + Live Multi-Agent RSI Program-Synthesis Coupling on Live 24-Layer `RWKV7-G1j-1.5B` (`swarm-cuda`).
//!
//! ## Two Coupled Breakthroughs in One Run (`<= 1,050s` GPU Wall Cap)
//!
//! ### Part A — `32x–128x` Compressed Wire Codec (`128 B`, `256 B`, `512 B` Low-Rank INT8 Bottleneck)
//! - Reuses Wave Z4's exact strictly-disjoint multi-fact benchmark (`N_dev_train = 192`,
//!   `N_dev_val = 24`, `N_eval = 48` x `4` = `192` held-out queries at `F ∈ {0, 32, 128}`).
//! - Projects the sender's `4 x C` soft-thought slots into a DEV-fitted orthonormal low-rank
//!   basis `U_r` (`r ∈ {31, 63, 127}`), quantizes all `4 * r` latent coordinates to signed `INT8`
//!   plus `1` shared `FP32` packet scale -> **exact wire bytes `128 B`, `256 B`, `512 B` per episode
//!   for all 4 facts** (`128x`, `64x`, `32x` compression vs Wave Z4's `16,384 B` BF16 packets!).
//! - Reconstructs `[e_0..e_3]` on the receiver strictly from raw wire bytes before Layer-0
//!   `ingest_soft_embeddings_gpu_slot`.
//! - Compares `128 B`, `256 B`, `512 B`, and `16,384 B` (both Stage A ridge and Stage B RGE-Adam
//!   filler-trained through the compressed bottleneck!) against `arm_a_none`,
//!   `arm_a_placebo_compressed_256b` (with Stage B's exact receiver anchors),
//!   `arm_a_text_equal_budget_4tok`, `arm_a_text_unlimited_oracle`, and
//!   `arm_a_trained_256b_counterfactual` to measure the exact **accuracy-per-byte Pareto frontier**.
//!
//! ### Part B — Live Split-Spec Multi-Agent RSI Program-Synthesis Showdown
//! - Strictly disjoint split-observability program synthesis suite (`N_dev_train = 96`,
//!   `N_dev_val = 16`, `N_eval = 32` across 4 multi-step pure-Rust DSL families; `0%` policy-ID,
//!   4-tuple parameter, task-ID, and test-input overlap; `144/144` reference DSLs verified in
//!   `tts_synthesis` VM!).
//! - **Agent A (Private Spec Reader):** Sees ONLY `private_rule_spec_A` (4 hidden operational rule
//!   parameters `rate, fee, cap, div`, ~35 tokens); NEVER sees Agent B's task prompt or test inputs.
//! - **Agent B (RSI Program Synthesizer + Sandboxed VM Executor):** Sees the task skeleton +
//!   input variable names WITHOUT Agent A's private spec, ingests Agent A's `256 B` compressed
//!   Layer-0 soft thoughts (`0` text tokens sent), and autoregressively synthesizes live executable
//!   pure-Rust DSL bytecode (`tts_synthesis::compile_dsl_to_bytecode` +
//!   `skill_cache::execute_bytecode`) graded strictly post-hoc on 5 hidden integer test inputs!
//! - Mandatory 7 held-out arms (`0` cross-arm memoization, `0` ground-truth peeking):
//!   1. `arm_rsi_solo_no_comm`
//!   2. `arm_rsi_placebo_anchors`
//!   3. `arm_rsi_text_4tok`
//!   4. `arm_rsi_text_agent_summary_16tok`
//!   5. `arm_rsi_compressed_latent_z5` (`256 B`, `0` text tokens)
//!   6. `arm_rsi_latent_counterfactual` (swapped private rule spec -> executable bytecode matches CF!)
//!   7. `arm_rsi_oracle_full_text`
//!
//! ## Governance & Audit Invariants (`AGENTS.md` §1 `regime = "latent_telepathy"`)
//! - Strictly default-off (`--enable-experiment` required; otherwise exits `0` with
//!   `status = "disabled_default_off"`, `0` GPU calls, `0.0` alpha spent, zero writes).
//! - `regime = "latent_telepathy"`, `alpha_spent = 0.0`, `teacher_calls = 0`, explicit
//!   `optimizer_updates` logged per stage (`0` for Stage A, exact positive counts for Stage B).
//! - Dual write-path firewall (`assert_writable_autonomous_loop_dir` +
//!   `assert_writable_skill_cache_dir`) on both `--root` and `--out`.
//! - Zero cross-arm memoization, zero ground-truth peeking, zero host-local paths in output JSON.

#![allow(clippy::needless_range_loop)]

use crate::autonomous_loop::assert_writable_autonomous_loop_dir;
use crate::backend::sort_json_value;
use crate::grow_consolidate::assert_no_host_local_paths;
use crate::latent_telepathy::{
    ATTR_NAMES, ATTR_VALUES, DEFAULT_DEV_TRAIN_EPISODES, DEFAULT_DEV_VAL_EPISODES,
    DEFAULT_EQUAL_TEXT_MAX_TOKENS, DEFAULT_EVAL_EPISODES, DEFAULT_TELEPATHY_SEED, FILLER_LEVELS,
    K_THOUGHTS, MultiFillerEvalLogits, NUM_ATTRS, NUM_VALUES_PER_ATTR, ReceiverMessage,
    SoftThoughtPacket, TelepathyEpisodePublic, TelepathyEpisodeTruth,
    build_disjoint_telepathy_splits,
};
use crate::skill_cache::{SkillValue, assert_writable_skill_cache_dir, execute_bytecode};
use crate::tts_synthesis::compile_dsl_to_bytecode;
use anyhow::{Result, bail};
use rsi_compiler::linalg::{cholesky_factor_f64, cholesky_solve_f64, svd_thin_f64};
use rsi_governance::stats::paired_mcnemar_exact;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[cfg(feature = "cuda")]
use swarm_cuda::{BackendMode, GpuRwkv7G1jBatchState, ResidentRwkv7G1jModel, SwarmGpuEngine};
#[cfg(feature = "cuda")]
use swarm_model::rwkv7_tokenizer::RwkvTokenizer;

pub const LATENT_RSI_FORMAT: &str = "rwkv-clm-latent-rsi/1";
pub const LATENT_RSI_RESULTS_FILE: &str = "LATENT_RSI_Z5_RESULTS.json";
pub const DEFAULT_LATENT_RSI_ROOT: &str = "runs/wave-z5/20261128-latent-rsi";
pub const DEFAULT_LATENT_RSI_SEED: u64 = DEFAULT_TELEPATHY_SEED;
pub const DEFAULT_PART_A_STAGE_B_STEPS: usize = 60;
pub const DEFAULT_PART_B_DEV_TRAIN: usize = 96;
pub const DEFAULT_PART_B_DEV_VAL: usize = 16;
pub const DEFAULT_PART_B_EVAL: usize = 32;
pub const DEFAULT_PART_B_STAGE_B_STEPS: usize = 50;
pub const DEFAULT_PART_B_TEXT_SUMMARY_TOKENS: usize = 16;
pub const DEFAULT_PART_B_DSL_MAX_TOKENS: usize = 112;
pub const DEFAULT_Z5_GPU_WALL_CAP_SECS: f64 = 1050.0;

/// Exact compressed INT8 wire ranks (`wire_bytes = 4 + 4 * r`):
/// - `r = 31` -> `128 B` (`128.0x` compression vs `16,384 B`)
/// - `r = 63` -> `256 B` (`64.0x` compression vs `16,384 B`)
/// - `r = 127` -> `512 B` (`32.0x` compression vs `16,384 B`)
pub const CODEC_RANK_128B: usize = 31;
pub const CODEC_RANK_256B: usize = 63;
pub const CODEC_RANK_512B: usize = 127;

const EMB_BASIS_DIM: usize = 12;
const NUM_RECEIVER_ANCHORS: usize = 5;
const NUM_RSI_PARAMS: usize = 4;
const NUM_RSI_VALUES: usize = 4;
const NUM_RSI_FAMILIES: usize = 4;
const NUM_HIDDEN_TESTS_PER_TASK: usize = 5;

/// Four mutually disjoint operational rule parameters; every `" " + val` is verified to be a
/// single native token in `RWKV7-G1j-1.5B`'s World tokenizer (`286..292`, `3485..3563`, `285..291`).
pub const RSI_PARAM_NAMES: [&str; NUM_RSI_PARAMS] = ["rate", "fee", "cap", "div"];
pub const RSI_PARAM_VALUES: [[i64; NUM_RSI_VALUES]; NUM_RSI_PARAMS] = [
    [3, 5, 7, 9],
    [12, 18, 24, 36],
    [50, 60, 75, 90],
    [2, 4, 6, 8],
];

const PART_A_SENDER_PREFIX: &str =
    "System: You are Agent A. Memorize all four private mission attributes in the dossier below.\n";
const PART_A_RECEIVER_PREFIX: &str = "System: You are Agent B. Use Agent A's briefing to answer questions about the mission even after routine operational logs.\n";

const PART_B_SENDER_PREFIX: &str =
    "System: You are Agent A. Memorize all four numeric policy parameters (rate, fee, cap, div) in the confidential bulletin below.\n";

/// Receiver prefix for Part B containing ONLY two unrelated generic syntax examples whose numbers
/// (`11, 13, 85, 19` and `15, 17, 73, 21`) have `0%` overlap with `RSI_PARAM_VALUES` and whose
/// formulas have `0%` overlap with the 4 evaluation DSL families.
const PART_B_RECEIVER_PREFIX: &str = "\
System: You are Agent B, a pure-Rust integer DSL synthesizer. Use Agent A's policy briefing to bind `rate`, `fee`, `cap`, and `div` at the top of `fn solve(...)`, then implement the exact rule using only `+ - * / %`, `min`, `max`, `clamp`, `if/else`, and `for i in 0..n`.

Example 1:
Policy briefing: rate = 11, fee = 13, cap = 85, div = 19.
Task: Given integer inputs: w, h. Compute area = (w + h) * rate + fee. Return min(area, cap) + div.
Assistant: <think></think>
```dsl
fn solve(w, h) {
    rate = 11
    fee = 13
    cap = 85
    div = 19
    area = (w + h) * rate + fee
    return min(area, cap) + div
}
```

Example 2:
Policy briefing: rate = 15, fee = 17, cap = 73, div = 21.
Task: Given integer inputs: steps, init. Start cur = init. Repeat steps times: add rate to cur. If cur > cap subtract fee, else add div. Return cur.
Assistant: <think></think>
```dsl
fn solve(steps, init) {
    rate = 15
    fee = 17
    cap = 73
    div = 21
    cur = init
    for i in 0..steps {
        cur = cur + rate
    }
    if cur > cap {
        cur = cur - fee
    } else {
        cur = cur + div
    }
    return cur
}
```

Now solve the live policy task below.
";

// ---------------------------------------------------------------------------
// Configuration, Dual Firewall & Default-Off Disabled Report
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LatentRsiConfig {
    pub enabled: bool,
    pub run_root: PathBuf,
    pub rwkv7_dir: Option<PathBuf>,
    pub max_rwkv7_layers: Option<usize>,
    pub require_cuda: bool,
    pub seed: u64,
    // Part A (exact Z4 multi-fact benchmark sizes)
    pub part_a_dev_train: usize,
    pub part_a_dev_val: usize,
    pub part_a_eval: usize,
    pub part_a_stage_b_steps: usize,
    pub equal_text_max_tokens: usize,
    // Part B (split-spec multi-agent RSI program synthesis sizes)
    pub part_b_dev_train: usize,
    pub part_b_dev_val: usize,
    pub part_b_eval: usize,
    pub part_b_stage_b_steps: usize,
    pub part_b_text_summary_tokens: usize,
    pub part_b_dsl_max_tokens: usize,
    // Binding GPU wall cap
    pub gpu_wall_cap_secs: f64,
}

impl Default for LatentRsiConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            run_root: PathBuf::from(DEFAULT_LATENT_RSI_ROOT),
            rwkv7_dir: None,
            max_rwkv7_layers: None,
            require_cuda: false,
            seed: DEFAULT_LATENT_RSI_SEED,
            part_a_dev_train: DEFAULT_DEV_TRAIN_EPISODES,
            part_a_dev_val: DEFAULT_DEV_VAL_EPISODES,
            part_a_eval: DEFAULT_EVAL_EPISODES,
            part_a_stage_b_steps: DEFAULT_PART_A_STAGE_B_STEPS,
            equal_text_max_tokens: DEFAULT_EQUAL_TEXT_MAX_TOKENS,
            part_b_dev_train: DEFAULT_PART_B_DEV_TRAIN,
            part_b_dev_val: DEFAULT_PART_B_DEV_VAL,
            part_b_eval: DEFAULT_PART_B_EVAL,
            part_b_stage_b_steps: DEFAULT_PART_B_STAGE_B_STEPS,
            part_b_text_summary_tokens: DEFAULT_PART_B_TEXT_SUMMARY_TOKENS,
            part_b_dsl_max_tokens: DEFAULT_PART_B_DSL_MAX_TOKENS,
            gpu_wall_cap_secs: DEFAULT_Z5_GPU_WALL_CAP_SECS,
        }
    }
}

pub fn disabled_report() -> Value {
    sort_json_value(&json!({
        "format": LATENT_RSI_FORMAT,
        "regime": "latent_telepathy",
        "status": "disabled_default_off",
        "enabled": false,
        "alpha_spent": 0.0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "gpu_calls": 0,
        "part_a_eval_episodes": 0,
        "part_b_eval_tasks": 0,
        "message": "latent-rsi (Wave Z5) is strictly default-off; pass --enable-experiment to execute"
    }))
}

/// Dual write-path firewall on `--root` and `--out`.
pub fn assert_writable_latent_rsi_dir(path: &Path, label: &str) -> Result<()> {
    assert_writable_autonomous_loop_dir(path, label)?;
    assert_writable_skill_cache_dir(path, label)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Deterministic PRNG & Linear Algebra Helpers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }

    fn next_f64_signed(&mut self) -> f64 {
        let u = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        u * 2.0 - 1.0
    }

    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.next_usize(i + 1);
            slice.swap(i, j);
        }
    }
}

fn l2_norm_f32(v: &[f32]) -> f32 {
    v.iter()
        .map(|&x| (x as f64) * (x as f64))
        .sum::<f64>()
        .sqrt() as f32
}

fn rescale_to_norm_f32(v: &[f32], target_norm: f32) -> Vec<f32> {
    let n = l2_norm_f32(v);
    if n < 1e-12 {
        return vec![0.0_f32; v.len()];
    }
    let s = target_norm / n;
    v.iter().map(|&x| x * s).collect()
}

fn cosine_f32(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0_f64;
    let mut na = 0.0_f64;
    let mut nb = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = (na * nb).sqrt();
    if denom > 1e-24 { dot / denom } else { 0.0 }
}

fn log_softmax_ce_slice(logits: &[f32], true_idx: usize) -> f64 {
    let max_l = logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum_exp: f64 = logits.iter().map(|&v| ((v as f64) - max_l).exp()).sum();
    let log_z = max_l + sum_exp.ln();
    log_z - (logits[true_idx] as f64)
}

fn argmax_slice(logits: &[f32]) -> usize {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = idx;
        }
    }
    best_idx
}

fn fit_orthonormal_basis_f64(rows: &[Vec<f32>], max_rank: usize) -> Result<Vec<Vec<f32>>> {
    let n = rows.len();
    if n == 0 || max_rank == 0 {
        bail!("fit_orthonormal_basis_f64 requires non-empty rows and max_rank > 0");
    }
    let d = rows[0].len();
    let r = max_rank.min(n).min(d);
    if n <= d {
        let mut a = vec![0.0_f64; d * n];
        for (i, row) in rows.iter().enumerate() {
            for j in 0..d {
                a[j * n + i] = row[j] as f64;
            }
        }
        let svd = svd_thin_f64(&a, d, n)?;
        let mut basis = Vec::with_capacity(r);
        for k in 0..r.min(svd.k) {
            if svd.s[k] < 1e-10 {
                break;
            }
            let mut vec_k = vec![0.0_f32; d];
            for j in 0..d {
                vec_k[j] = svd.u[j * svd.k + k] as f32;
            }
            basis.push(vec_k);
        }
        if basis.is_empty() {
            bail!("degenerate zero matrix in fit_orthonormal_basis_f64");
        }
        Ok(basis)
    } else {
        let mut a = vec![0.0_f64; n * d];
        for (i, row) in rows.iter().enumerate() {
            for j in 0..d {
                a[i * d + j] = row[j] as f64;
            }
        }
        let svd = svd_thin_f64(&a, n, d)?;
        let mut basis = Vec::with_capacity(r);
        for k in 0..r.min(svd.k) {
            if svd.s[k] < 1e-10 {
                break;
            }
            let mut vec_k = vec![0.0_f32; d];
            for j in 0..d {
                vec_k[j] = svd.vt[k * d + j] as f32;
            }
            basis.push(vec_k);
        }
        if basis.is_empty() {
            bail!("degenerate zero matrix in fit_orthonormal_basis_f64");
        }
        Ok(basis)
    }
}

/// Gram-Schmidt orthogonalize `cand` against `basis` (two-pass MGS in FP64 for numerical stability)
/// and push if residual norm exceeds `1e-5`.
fn try_gram_schmidt_append(basis: &mut Vec<Vec<f32>>, cand: &[f32]) -> bool {
    let d = cand.len();
    let mut v: Vec<f64> = cand.iter().map(|&x| x as f64).collect();
    for _pass in 0..2 {
        for u in basis.iter() {
            let mut dot = 0.0_f64;
            for j in 0..d {
                dot += v[j] * (u[j] as f64);
            }
            for j in 0..d {
                v[j] -= dot * (u[j] as f64);
            }
        }
    }
    let norm = v.iter().map(|&x| x * x).sum::<f64>().sqrt();
    if norm > 1e-5 {
        let inv = 1.0 / norm;
        basis.push(v.into_iter().map(|x| (x * inv) as f32).collect());
        true
    } else {
        false
    }
}

fn max_basis_orthonormality_err(basis: &[Vec<f32>]) -> f64 {
    let r = basis.len();
    let mut max_err = 0.0_f64;
    for i in 0..r {
        for j in i..r {
            let dot: f64 = basis[i]
                .iter()
                .zip(basis[j].iter())
                .map(|(&a, &b)| (a as f64) * (b as f64))
                .sum();
            let target = if i == j { 1.0 } else { 0.0 };
            let err = (dot - target).abs();
            if err > max_err {
                max_err = err;
            }
        }
    }
    max_err
}

// ---------------------------------------------------------------------------
// Low-Rank INT8 Compressed Wire Codec (`128 B`, `256 B`, `512 B` per Episode)
// ---------------------------------------------------------------------------

/// Shared DEV-fitted orthonormal low-rank basis `U_r` (`[rank][hidden_size]`) + INT8 wire codec.
/// Wire layout for `K_THOUGHTS = 4` slots:
/// - bytes `0..4`: `f32` little-endian shared packet scale `s = max(|c|) / 127.0`
/// - bytes `4..(4 + 4*r)`: `4 * r` signed `i8` quantized projection codes
///
/// Total exact wire bytes per episode = `4 + 4 * r` (`128 B` for `r=31`, `256 B` for `r=63`, `512 B` for `r=127`).
#[derive(Debug, Clone)]
pub struct LowRankInt8Codec {
    pub label: String,
    pub rank: usize,
    pub hidden_size: usize,
    pub mean_embed_norm: f32,
    pub u_r: Vec<Vec<f32>>,
    pub ortho_max_err: f64,
}

impl LowRankInt8Codec {
    /// Fit a strictly DEV-only shared orthonormal basis `U_r`:
    /// 1. Top singular vectors of `dev_train_slots` (`4 * N_dev_train` vectors).
    /// 2. If `basis.len() < target_rank`, augment via 2-pass MGS with `neutral_u_emb` (slow-decay manifold).
    /// 3. If still `< target_rank`, augment via 2-pass MGS with `extra_neutral_rows` (strictly excluding all target tokens).
    pub fn fit_dev_basis(
        label: &str,
        target_rank: usize,
        dev_train_slots: &[[Vec<f32>; K_THOUGHTS]],
        neutral_u_emb: &[Vec<f32>],
        extra_neutral_rows: &[Vec<f32>],
        mean_embed_norm: f32,
    ) -> Result<Self> {
        let flat_rows: Vec<Vec<f32>> = dev_train_slots
            .iter()
            .flat_map(|s| s.iter().cloned())
            .collect();
        if flat_rows.is_empty() {
            bail!("LowRankInt8Codec::fit_dev_basis requires non-empty dev_train_slots");
        }
        let c = flat_rows[0].len();
        let eff_rank = target_rank.min(c);
        let mut basis = fit_orthonormal_basis_f64(&flat_rows, eff_rank)?;

        for row in neutral_u_emb {
            if basis.len() >= eff_rank {
                break;
            }
            try_gram_schmidt_append(&mut basis, row);
        }
        for row in extra_neutral_rows {
            if basis.len() >= eff_rank {
                break;
            }
            try_gram_schmidt_append(&mut basis, row);
        }
        // Fallback deterministic unit basis vectors only if tiny CPU mock vocab < eff_rank.
        let mut e_idx = 0usize;
        while basis.len() < eff_rank && e_idx < c {
            let mut unit = vec![0.0_f32; c];
            unit[e_idx] = 1.0;
            try_gram_schmidt_append(&mut basis, &unit);
            e_idx += 1;
        }
        if basis.len() != eff_rank {
            bail!(
                "LowRankInt8Codec({label}) failed to reach rank {eff_rank} (got {})",
                basis.len()
            );
        }
        let ortho_max_err = max_basis_orthonormality_err(&basis);
        Ok(Self {
            label: label.to_string(),
            rank: eff_rank,
            hidden_size: c,
            mean_embed_norm,
            u_r: basis,
            ortho_max_err,
        })
    }

    pub fn exact_wire_bytes(&self) -> usize {
        4 + K_THOUGHTS * self.rank
    }

    pub fn compression_ratio_vs_bf16(&self) -> f64 {
        let bf16_bytes = (K_THOUGHTS * self.hidden_size * 2) as f64;
        bf16_bytes / (self.exact_wire_bytes().max(1) as f64)
    }

    /// Encode `k = 4` continuous soft-thought vectors into raw compressed wire bytes (`4 + 4*r` bytes)
    /// and return `(wire_bytes, relative_l2_reconstruction_error)`.
    pub fn encode_slots_to_wire(&self, slots: &[Vec<f32>; K_THOUGHTS]) -> Result<(Vec<u8>, f64)> {
        let r = self.rank;
        let c = self.hidden_size;
        let mut coeffs = [[0.0_f32; 128]; K_THOUGHTS];
        if r > 128 {
            bail!("LowRankInt8Codec rank {r} exceeds max 128");
        }
        let mut max_abs = 0.0_f32;
        for s in 0..K_THOUGHTS {
            if slots[s].len() != c {
                bail!(
                    "slot {s} hidden_size mismatch: got {}, expected {c}",
                    slots[s].len()
                );
            }
            for k in 0..r {
                let uk = &self.u_r[k];
                let mut dot = 0.0_f64;
                for j in 0..c {
                    dot += (slots[s][j] as f64) * (uk[j] as f64);
                }
                let val = dot as f32;
                if !val.is_finite() {
                    bail!("non-finite projected latent coordinate in slot {s}, dim {k}");
                }
                coeffs[s][k] = val;
                let av = val.abs();
                if av > max_abs {
                    max_abs = av;
                }
            }
        }
        let scale = (max_abs / 127.0_f32).max(1e-12_f32);
        let mut wire = Vec::with_capacity(self.exact_wire_bytes());
        wire.extend_from_slice(&scale.to_le_bytes());
        for s in 0..K_THOUGHTS {
            for k in 0..r {
                let q = (coeffs[s][k] / scale).round().clamp(-127.0, 127.0) as i8;
                wire.push(q as u8);
            }
        }
        debug_assert_eq!(wire.len(), self.exact_wire_bytes());

        // Measure honest relative L2 distortion after full wire roundtrip.
        let decoded = self.decode_wire_to_flat(&wire)?;
        let mut err_sq = 0.0_f64;
        let mut orig_sq = 0.0_f64;
        for s in 0..K_THOUGHTS {
            for j in 0..c {
                let orig = slots[s][j] as f64;
                let rec = decoded[s * c + j] as f64;
                let d = orig - rec;
                err_sq += d * d;
                orig_sq += orig * orig;
            }
        }
        let rel_l2 = if orig_sq > 1e-24 {
            (err_sq / orig_sq).sqrt()
        } else {
            0.0
        };
        Ok((wire, rel_l2))
    }

    /// Reconstruct `[4 * C]` continuous Layer-0 soft-thought embeddings strictly from raw wire bytes!
    pub fn decode_wire_to_flat(&self, wire: &[u8]) -> Result<Vec<f32>> {
        let expected = self.exact_wire_bytes();
        if wire.len() != expected {
            bail!(
                "LowRankInt8Codec({}) wire length mismatch: got {} B, expected {} B",
                self.label,
                wire.len(),
                expected
            );
        }
        let scale = f32::from_le_bytes([wire[0], wire[1], wire[2], wire[3]]);
        if !scale.is_finite() || scale <= 0.0 {
            bail!("invalid packet scale {scale} in compressed wire packet");
        }
        let r = self.rank;
        let c = self.hidden_size;
        let mut out = Vec::with_capacity(K_THOUGHTS * c);
        for s in 0..K_THOUGHTS {
            let base = 4 + s * r;
            let mut acc = vec![0.0_f64; c];
            for k in 0..r {
                let q = (wire[base + k] as i8) as f64;
                let coeff = q * (scale as f64);
                if coeff == 0.0 {
                    continue;
                }
                let uk = &self.u_r[k];
                for j in 0..c {
                    acc[j] += coeff * (uk[j] as f64);
                }
            }
            let vec_f32: Vec<f32> = acc.into_iter().map(|v| v as f32).collect();
            let normed = rescale_to_norm_f32(&vec_f32, self.mean_embed_norm);
            out.extend_from_slice(&normed);
        }
        Ok(out)
    }

    /// Generate a norm-matched random compressed wire packet of exact size `4 + 4*r` bytes (placebo control).
    pub fn make_random_placebo_wire(&self, seed: u64, episode_idx: usize) -> Vec<u8> {
        let mut rng =
            SplitMix64::new(seed ^ 0x5A5E_0000_0000_0000 ^ ((episode_idx as u64 + 1) * 0x9E37_79B9));
        let mut wire = Vec::with_capacity(self.exact_wire_bytes());
        let scale = (self.mean_embed_norm / 127.0_f32).max(1e-4_f32);
        wire.extend_from_slice(&scale.to_le_bytes());
        for _ in 0..(K_THOUGHTS * self.rank) {
            let q = ((rng.next_f64_signed() * 127.0).round().clamp(-127.0, 127.0) as i8) as u8;
            wire.push(q);
        }
        wire
    }
}

// ---------------------------------------------------------------------------
// Generic Multi-Slot FP64 Dual-Woodbury Stage A Ridge Map (`optimizer_updates = 0`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct MultiSlotRidgeMap {
    hidden_size: usize,
    feature_dim: usize,
    mean_embed_norm: f32,
    feat_mean: Vec<f64>,
    feat_inv_std: Vec<f64>,
    weights: [Vec<f32>; K_THOUGHTS],
    selected_lambda_scale: f64,
    dev_val_cosine_acc: f64,
}

impl MultiSlotRidgeMap {
    fn standardize_with_bias(&self, feat: &[f32]) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.feature_dim + 1);
        for j in 0..self.feature_dim {
            out.push(((feat[j] as f64) - self.feat_mean[j]) * self.feat_inv_std[j]);
        }
        out.push(1.0);
        out
    }

    fn predict_slots_raw(&self, feat: &[f32]) -> [Vec<f32>; K_THOUGHTS] {
        let x = self.standardize_with_bias(feat);
        let d_in = self.feature_dim + 1;
        let c = self.hidden_size;
        std::array::from_fn(|slot| {
            let w = &self.weights[slot];
            let mut out = vec![0.0_f64; c];
            for i in 0..d_in {
                let xi = x[i];
                if xi == 0.0 {
                    continue;
                }
                let row = &w[i * c..(i + 1) * c];
                for j in 0..c {
                    out[j] += xi * (row[j] as f64);
                }
            }
            let out_f32: Vec<f32> = out.into_iter().map(|v| v as f32).collect();
            rescale_to_norm_f32(&out_f32, self.mean_embed_norm)
        })
    }

    fn compose_bf16_wire(&self, feat: &[f32]) -> Result<(Vec<u8>, f64)> {
        let slots = self.predict_slots_raw(feat);
        let mut flat = Vec::with_capacity(K_THOUGHTS * self.hidden_size);
        for s in &slots {
            flat.extend_from_slice(s);
        }
        let (pkt, rel_err) =
            SoftThoughtPacket::from_f32_quantize(&flat, K_THOUGHTS, self.hidden_size)?;
        Ok((pkt.to_wire_bytes(), rel_err))
    }
}

fn fit_multi_slot_ridge(
    dev_train_feats: &[Vec<f32>],
    dev_train_labels: &[[usize; K_THOUGHTS]],
    dev_val_feats: &[Vec<f32>],
    dev_val_labels: &[[usize; K_THOUGHTS]],
    target_embeds_normed: &[Vec<Vec<f32>>; K_THOUGHTS],
    mean_embed_norm: f32,
) -> Result<MultiSlotRidgeMap> {
    let n_tr = dev_train_feats.len();
    let feat_dim = dev_train_feats[0].len();
    let c = target_embeds_normed[0][0].len();
    let d_in = feat_dim + 1;

    let mut feat_mean = vec![0.0_f64; feat_dim];
    for f in dev_train_feats {
        for j in 0..feat_dim {
            feat_mean[j] += f[j] as f64;
        }
    }
    for m in &mut feat_mean {
        *m /= n_tr as f64;
    }
    let mut feat_var = vec![0.0_f64; feat_dim];
    for f in dev_train_feats {
        for j in 0..feat_dim {
            let d = (f[j] as f64) - feat_mean[j];
            feat_var[j] += d * d;
        }
    }
    let feat_inv_std: Vec<f64> = feat_var
        .into_iter()
        .map(|v| {
            let s = (v / (n_tr.max(1) as f64)).sqrt();
            if s > 1e-6 { 1.0 / s } else { 1.0 }
        })
        .collect();

    let standardize = |feat: &[f32]| -> Vec<f64> {
        let mut x = Vec::with_capacity(d_in);
        for j in 0..feat_dim {
            x.push(((feat[j] as f64) - feat_mean[j]) * feat_inv_std[j]);
        }
        x.push(1.0);
        x
    };

    let x_tr: Vec<Vec<f64>> = dev_train_feats.iter().map(|f| standardize(f)).collect();
    let x_va: Vec<Vec<f64>> = dev_val_feats.iter().map(|f| standardize(f)).collect();

    let mut gram = vec![0.0_f64; n_tr * n_tr];
    let mut trace_g = 0.0_f64;
    for i in 0..n_tr {
        for j in i..n_tr {
            let mut dot = 0.0_f64;
            for k in 0..d_in {
                dot += x_tr[i][k] * x_tr[j][k];
            }
            gram[i * n_tr + j] = dot;
            gram[j * n_tr + i] = dot;
            if i == j {
                trace_g += dot;
            }
        }
    }
    let mean_diag = (trace_g / (n_tr as f64)).max(1e-6);

    let n_va = x_va.len();
    let mut k_va = vec![0.0_f64; n_va * n_tr];
    for i in 0..n_va {
        for j in 0..n_tr {
            let mut dot = 0.0_f64;
            for k in 0..d_in {
                dot += x_va[i][k] * x_tr[j][k];
            }
            k_va[i * n_tr + j] = dot;
        }
    }

    let lambda_grid = [0.002_f64, 0.01, 0.05, 0.2, 1.0];
    let mut best_lambda_scale = lambda_grid[0];
    let mut best_val_acc = -1.0_f64;
    let mut best_alpha: Option<[Vec<f64>; K_THOUGHTS]> = None;

    for &lam_scale in &lambda_grid {
        let lam = lam_scale * mean_diag;
        let mut g_reg = gram.clone();
        for i in 0..n_tr {
            g_reg[i * n_tr + i] += lam;
        }
        let chol = cholesky_factor_f64(&g_reg, n_tr)?;

        let mut alphas_vec: Vec<Vec<f64>> = Vec::with_capacity(K_THOUGHTS);
        for slot in 0..K_THOUGHTS {
            let mut rhs = vec![0.0_f64; n_tr * c];
            for i in 0..n_tr {
                let v_idx = dev_train_labels[i][slot];
                let emb = &target_embeds_normed[slot][v_idx];
                for col in 0..c {
                    rhs[i * c + col] = emb[col] as f64;
                }
            }
            alphas_vec.push(cholesky_solve_f64(&chol, n_tr, &rhs, c)?);
        }
        let alphas: [Vec<f64>; K_THOUGHTS] = alphas_vec.try_into().unwrap();

        let mut correct = 0usize;
        let total = n_va * K_THOUGHTS;
        for i in 0..n_va {
            for slot in 0..K_THOUGHTS {
                let mut pred = vec![0.0_f32; c];
                for col in 0..c {
                    let mut sum = 0.0_f64;
                    for j in 0..n_tr {
                        sum += k_va[i * n_tr + j] * alphas[slot][j * c + col];
                    }
                    pred[col] = sum as f32;
                }
                let mut best_v = 0usize;
                let mut best_cos = f64::NEG_INFINITY;
                for (v, emb) in target_embeds_normed[slot].iter().enumerate() {
                    let cos = cosine_f32(&pred, emb);
                    if cos > best_cos {
                        best_cos = cos;
                        best_v = v;
                    }
                }
                if best_v == dev_val_labels[i][slot] {
                    correct += 1;
                }
            }
        }
        let val_acc = (correct as f64) / (total.max(1) as f64);
        if val_acc > best_val_acc {
            best_val_acc = val_acc;
            best_lambda_scale = lam_scale;
            best_alpha = Some(alphas);
        }
    }

    let alphas = best_alpha.expect("best_alpha");
    let weights: [Vec<f32>; K_THOUGHTS] = std::array::from_fn(|slot| {
        let mut w = vec![0.0_f32; d_in * c];
        let a_mat = &alphas[slot];
        for k in 0..d_in {
            for col in 0..c {
                let mut sum = 0.0_f64;
                for i in 0..n_tr {
                    sum += x_tr[i][k] * a_mat[i * c + col];
                }
                w[k * c + col] = sum as f32;
            }
        }
        w
    });

    Ok(MultiSlotRidgeMap {
        hidden_size: c,
        feature_dim: feat_dim,
        mean_embed_norm,
        feat_mean,
        feat_inv_std,
        weights,
        selected_lambda_scale: best_lambda_scale,
        dev_val_cosine_acc: best_val_acc,
    })
}

// ---------------------------------------------------------------------------
// Generic Stage B Soft-Thought Refiner + Persistent Memory Anchors
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct SharedStageBBasis {
    hidden_size: usize,
    mean_embed_norm: f32,
    /// Anchor base vector (`mean_embed` for Part A; neutral whitespace embedding for Part B).
    anchor_base: Vec<f32>,
    /// Model-intrinsic neutral embedding manifold basis `[emb_dim][hidden_size]` (excludes all target words/digits).
    u_emb: Vec<Vec<f32>>,
    /// Extra neutral vocabulary embeddings (for high-rank codec basis completion, excludes all target tokens).
    extra_neutral_rows: Vec<Vec<f32>>,
    /// Per-slot orthonormal basis spanning the slot's native candidate value embeddings `[4][<=8][hidden_size]`.
    u_slot: [Vec<Vec<f32>>; K_THOUGHTS],
    /// Optional mission-agnostic fixed protocol label embeddings prepended before each slot on the receiver
    /// (empty for Part A; `[" rate =", ", fee =", ", cap =", ", div ="]` token embeddings for Part B).
    slot_label_embeds: [Vec<Vec<f32>>; K_THOUGHTS],
}

#[derive(Debug, Clone)]
struct SharedStageBParams {
    theta: Vec<f64>,
    emb_dim: usize,
    slot_dims: [usize; K_THOUGHTS],
    rehearsal_passes: usize,
}

impl SharedStageBParams {
    fn init_warm_start(basis: &SharedStageBBasis, rehearsal_passes: usize) -> Self {
        let emb_dim = basis.u_emb.len();
        let slot_dims: [usize; K_THOUGHTS] = std::array::from_fn(|a| basis.u_slot[a].len());
        let slot_diag_len: usize = slot_dims.iter().sum();
        let total_len = K_THOUGHTS * 2
            + slot_diag_len
            + K_THOUGHTS * emb_dim
            + NUM_RECEIVER_ANCHORS * emb_dim
            + 2 * emb_dim
            + K_THOUGHTS;
        let mut theta = vec![0.0_f64; total_len];
        for a in 0..K_THOUGHTS {
            theta[a] = 1.0; // alpha_sig
            theta[K_THOUGHTS + a] = 1.0; // alpha_res
        }
        let reh_w_off = total_len - K_THOUGHTS;
        for a in 0..K_THOUGHTS {
            theta[reh_w_off + a] = 1.0; // w_reh
        }
        Self {
            theta,
            emb_dim,
            slot_dims,
            rehearsal_passes,
        }
    }

    fn offsets(&self) -> (usize, usize, usize, usize, usize) {
        let slot_diag_off = K_THOUGHTS * 2;
        let slot_diag_len: usize = self.slot_dims.iter().sum();
        let b_slot_off = slot_diag_off + slot_diag_len;
        let anchors_off = b_slot_off + K_THOUGHTS * self.emb_dim;
        let reh_anchors_off = anchors_off + NUM_RECEIVER_ANCHORS * self.emb_dim;
        let reh_w_off = reh_anchors_off + 2 * self.emb_dim;
        (
            slot_diag_off,
            b_slot_off,
            anchors_off,
            reh_anchors_off,
            reh_w_off,
        )
    }

    /// Sender side: refine Stage A's `k = 4` raw slot vectors in `R^C` before wire quantization.
    fn refine_sender_slots(
        &self,
        stage_a_slots: &[Vec<f32>; K_THOUGHTS],
        basis: &SharedStageBBasis,
    ) -> [Vec<f32>; K_THOUGHTS] {
        let c = basis.hidden_size;
        let (slot_diag_off, b_slot_off, _, _, _) = self.offsets();
        let mut diag_cursor = slot_diag_off;
        std::array::from_fn(|slot| {
            let e_raw = &stage_a_slots[slot];
            let alpha_sig = self.theta[slot] as f32;
            let alpha_res = self.theta[K_THOUGHTS + slot] as f32;
            let u_s = &basis.u_slot[slot];
            let r_s = self.slot_dims[slot];

            let mut proj_orig = vec![0.0_f32; c];
            let mut proj_refined = vec![0.0_f32; c];
            for k in 0..r_s {
                let uk = &u_s[k];
                let mut coeff = 0.0_f64;
                for j in 0..c {
                    coeff += (e_raw[j] as f64) * (uk[j] as f64);
                }
                let c_orig = coeff as f32;
                let diag_gain = 1.0 + (self.theta[diag_cursor + k] as f32);
                let c_ref = c_orig * diag_gain;
                for j in 0..c {
                    proj_orig[j] += c_orig * uk[j];
                    proj_refined[j] += c_ref * uk[j];
                }
            }
            diag_cursor += r_s;

            let mut out = vec![0.0_f32; c];
            for j in 0..c {
                let orth = e_raw[j] - proj_orig[j];
                out[j] = alpha_sig * proj_refined[j] + alpha_res * orth;
            }
            let b_base = b_slot_off + slot * self.emb_dim;
            for k in 0..self.emb_dim {
                let coeff = (self.theta[b_base + k] as f32) * basis.mean_embed_norm;
                if coeff == 0.0 {
                    continue;
                }
                let uk = &basis.u_emb[k];
                for j in 0..c {
                    out[j] += coeff * uk[j];
                }
            }
            rescale_to_norm_f32(&out, basis.mean_embed_norm)
        })
    }

    fn compose_compressed_wire(
        &self,
        stage_a_slots: &[Vec<f32>; K_THOUGHTS],
        basis: &SharedStageBBasis,
        codec: &LowRankInt8Codec,
    ) -> Result<(Vec<u8>, f64)> {
        let refined = self.refine_sender_slots(stage_a_slots, basis);
        codec.encode_slots_to_wire(&refined)
    }

    fn compose_bf16_wire(
        &self,
        stage_a_slots: &[Vec<f32>; K_THOUGHTS],
        basis: &SharedStageBBasis,
    ) -> Result<(Vec<u8>, f64)> {
        let refined = self.refine_sender_slots(stage_a_slots, basis);
        let mut flat = Vec::with_capacity(K_THOUGHTS * basis.hidden_size);
        for s in &refined {
            flat.extend_from_slice(s);
        }
        let (pkt, rel_err) =
            SoftThoughtPacket::from_f32_quantize(&flat, K_THOUGHTS, basis.hidden_size)?;
        Ok((pkt.to_wire_bytes(), rel_err))
    }

    fn build_anchor_vec(&self, coeff_offset: usize, basis: &SharedStageBBasis) -> Vec<f32> {
        let c = basis.hidden_size;
        let mut v = basis.anchor_base.clone();
        for k in 0..self.emb_dim {
            let coeff = (self.theta[coeff_offset + k] as f32) * basis.mean_embed_norm;
            if coeff == 0.0 {
                continue;
            }
            let uk = &basis.u_emb[k];
            for j in 0..c {
                v[j] += coeff * uk[j];
            }
        }
        rescale_to_norm_f32(&v, basis.mean_embed_norm)
    }

    /// Receiver side: wrap `decoded` (`[4 * C]`, reconstructed strictly from raw wire bytes!) with
    /// mission-agnostic persistent-memory anchors (+ optional fixed protocol labels) and perform
    /// `rehearsal_passes` consolidation passes (0 extra wire bytes!).
    fn assemble_receiver_sequence_from_decoded(
        &self,
        decoded_flat: &[f32],
        basis: &SharedStageBBasis,
    ) -> Result<(Vec<f32>, usize)> {
        let c = basis.hidden_size;
        if decoded_flat.len() != K_THOUGHTS * c {
            bail!(
                "decoded soft-thought shape mismatch: got {}, expected {}",
                decoded_flat.len(),
                K_THOUGHTS * c
            );
        }
        let (_, _, anchors_off, reh_anchors_off, reh_w_off) = self.offsets();
        let anchors: [Vec<f32>; NUM_RECEIVER_ANCHORS] = std::array::from_fn(|m| {
            self.build_anchor_vec(anchors_off + m * self.emb_dim, basis)
        });
        let p_reh_pre = self.build_anchor_vec(reh_anchors_off, basis);
        let p_reh_post = self.build_anchor_vec(reh_anchors_off + self.emb_dim, basis);

        let label_rows: usize = basis.slot_label_embeds.iter().map(Vec::len).sum();
        let rows_per_pass = 9 + label_rows;
        let total_rows = self.rehearsal_passes * rows_per_pass;
        let mut seq = Vec::with_capacity(total_rows * c);

        for pass in 0..self.rehearsal_passes {
            if pass == 0 {
                seq.extend_from_slice(&anchors[0]);
            } else {
                seq.extend_from_slice(&p_reh_pre);
            }
            for slot in 0..K_THOUGHTS {
                for lbl in &basis.slot_label_embeds[slot] {
                    seq.extend_from_slice(lbl);
                }
                let e_slot = &decoded_flat[slot * c..(slot + 1) * c];
                if pass == 0 {
                    seq.extend_from_slice(e_slot);
                } else {
                    let w = (self.theta[reh_w_off + slot] as f32).clamp(0.1, 3.0);
                    let mut mixed = vec![0.0_f32; c];
                    for j in 0..c {
                        mixed[j] = w * e_slot[j] + 0.15 * anchors[slot][j];
                    }
                    let normed = rescale_to_norm_f32(&mixed, basis.mean_embed_norm);
                    seq.extend_from_slice(&normed);
                }
                if slot < 3 {
                    seq.extend_from_slice(&anchors[1 + slot]);
                }
            }
            if pass == 0 {
                seq.extend_from_slice(&anchors[4]);
            } else {
                seq.extend_from_slice(&p_reh_post);
            }
        }
        Ok((seq, total_rows))
    }
}

// ---------------------------------------------------------------------------
// Part B: Strictly Disjoint Split-Spec Multi-Agent RSI Program Synthesis Suite
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum RsiDslFamily {
    PiecewiseTariffClamp,
    LoopedBatchLedger,
    TieredDispatchQuota,
    IterativeDecayReserve,
}

impl RsiDslFamily {
    pub const ALL: [Self; NUM_RSI_FAMILIES] = [
        Self::PiecewiseTariffClamp,
        Self::LoopedBatchLedger,
        Self::TieredDispatchQuota,
        Self::IterativeDecayReserve,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::PiecewiseTariffClamp => "piecewise_tariff_clamp",
            Self::LoopedBatchLedger => "looped_batch_ledger",
            Self::TieredDispatchQuota => "tiered_dispatch_quota",
            Self::IterativeDecayReserve => "iterative_decay_reserve",
        }
    }

    pub fn param_names(self) -> [&'static str; 2] {
        match self {
            Self::PiecewiseTariffClamp => ["units", "bonus"],
            Self::LoopedBatchLedger => ["batches", "qty"],
            Self::TieredDispatchQuota => ["load", "tiers"],
            Self::IterativeDecayReserve => ["rounds", "seed_val"],
        }
    }

    pub fn reference_dsl(self, vals: [i64; NUM_RSI_PARAMS]) -> String {
        let [rate, fee, cap, div] = vals;
        match self {
            Self::PiecewiseTariffClamp => format!(
                "fn solve(units, bonus) {{\n    rate = {rate}\n    fee = {fee}\n    cap = {cap}\n    div = {div}\n    gross = units * rate + fee\n    if gross > cap {{\n        gross = cap + (gross - cap) / div\n    }}\n    total = gross + bonus\n    return total\n}}"
            ),
            Self::LoopedBatchLedger => format!(
                "fn solve(batches, qty) {{\n    rate = {rate}\n    fee = {fee}\n    cap = {cap}\n    div = {div}\n    acc = fee\n    for i in 0..batches {{\n        acc = acc + qty * rate / div\n        acc = min(acc, cap)\n    }}\n    return acc\n}}"
            ),
            Self::TieredDispatchQuota => format!(
                "fn solve(load, tiers) {{\n    rate = {rate}\n    fee = {fee}\n    cap = {cap}\n    div = {div}\n    base = load * rate\n    if tiers > 1 {{\n        base = base + fee + load / div\n    }} else {{\n        base = base - fee / div\n    }}\n    res = clamp(base, 0, cap)\n    return res\n}}"
            ),
            Self::IterativeDecayReserve => format!(
                "fn solve(rounds, seed_val) {{\n    rate = {rate}\n    fee = {fee}\n    cap = {cap}\n    div = {div}\n    bal = seed_val + fee\n    for i in 0..rounds {{\n        bal = bal + rate\n        bal = bal - bal / div\n    }}\n    out = max(0, min(bal, cap))\n    return out\n}}"
            ),
        }
    }

    pub fn task_rule_prompt(self, policy_id: &str) -> String {
        match self {
            Self::PiecewiseTariffClamp => format!(
                "Task ({policy_id}): Given integer inputs: units, bonus. Using rate, fee, cap, div from Agent A's briefing: compute gross = units * rate + fee. If gross > cap, set gross = cap + (gross - cap) / div. Set total = gross + bonus and return total."
            ),
            Self::LoopedBatchLedger => format!(
                "Task ({policy_id}): Given integer inputs: batches, qty. Using rate, fee, cap, div from Agent A's briefing: start acc = fee. Repeat batches times (`for i in 0..batches`): set acc = acc + qty * rate / div, then set acc = min(acc, cap). Return acc."
            ),
            Self::TieredDispatchQuota => format!(
                "Task ({policy_id}): Given integer inputs: load, tiers. Using rate, fee, cap, div from Agent A's briefing: set base = load * rate. If tiers > 1, set base = base + fee + load / div; else set base = base - fee / div. Set res = clamp(base, 0, cap) and return res."
            ),
            Self::IterativeDecayReserve => format!(
                "Task ({policy_id}): Given integer inputs: rounds, seed_val. Using rate, fee, cap, div from Agent A's briefing: start bal = seed_val + fee. Repeat rounds times (`for i in 0..rounds`): set bal = bal + rate, then set bal = bal - bal / div. Set out = max(0, min(bal, cap)) and return out."
            ),
        }
    }

    /// Reference pure-Rust evaluation (cross-checked against compiled `tts_synthesis` VM bytecode!).
    pub fn eval_reference(self, vals: [i64; NUM_RSI_PARAMS], args: [i64; 2]) -> i64 {
        let [rate, fee, cap, div] = vals;
        let [a0, a1] = args;
        match self {
            Self::PiecewiseTariffClamp => {
                let mut gross = a0 * rate + fee;
                if gross > cap {
                    gross = cap + (gross - cap) / div;
                }
                gross + a1
            }
            Self::LoopedBatchLedger => {
                let mut acc = fee;
                for _ in 0..a0 {
                    acc += (a1 * rate) / div;
                    if acc > cap {
                        acc = cap;
                    }
                }
                acc
            }
            Self::TieredDispatchQuota => {
                let mut base = a0 * rate;
                if a1 > 1 {
                    base += fee + a0 / div;
                } else {
                    base -= fee / div;
                }
                base.clamp(0, cap)
            }
            Self::IterativeDecayReserve => {
                let mut bal = a1 + fee;
                for _ in 0..a0 {
                    bal += rate;
                    bal -= bal / div;
                }
                bal.min(cap).max(0)
            }
        }
    }

    fn sample_hidden_tests(self, rng: &mut SplitMix64, split_offset: i64) -> [[i64; 2]; NUM_HIDDEN_TESTS_PER_TASK] {
        // Carefully designed multi-regime integer test tuples so every single one of (rate, fee, cap, div)
        // is mathematically exercised (below cap, above cap, boundary loops, both branches).
        let j = (rng.next_usize(3) as i64) + split_offset;
        match self {
            Self::PiecewiseTariffClamp => [
                [2 + (j % 2), 3 + j],          // below cap: exposes rate, fee
                [4 + (j % 3), 5 + j],          // below/near cap
                [14 + (j % 3), 2 + j],         // above cap: exposes cap, div
                [20 + (j % 4), 7 + j],         // well above cap
                [27 + (j % 3), 1 + (j % 5)],   // deep excess: sharp div discrimination
            ],
            Self::LoopedBatchLedger => [
                [0, 5 + j],                    // 0 loops: directly exposes fee!
                [2, 6 + (j % 3)],              // mid-range: exposes rate, div
                [3, 8 + (j % 3)],              // mid/upper range
                [5, 10 + (j % 3)],             // saturates cap: exposes cap!
                [7, 12 + (j % 4)],             // deep saturation
            ],
            Self::TieredDispatchQuota => [
                [4 + (j % 2), 1],              // else branch, below cap
                [6 + (j % 2), 2],              // then branch, below/near cap
                [8 + (j % 2), 1],              // else branch, mid
                [16 + (j % 3), 3],             // then branch, hits cap
                [22 + (j % 3), 1],             // else branch, hits cap
            ],
            Self::IterativeDecayReserve => [
                [0, 5 + (j % 4)],              // 0 rounds, low seed: exposes fee
                [2, 10 + (j % 4)],             // 2 rounds: exposes rate, div
                [4, 18 + (j % 4)],             // 4 rounds: strong decay sensitivity
                [0, 82 + (j % 6)],             // 0 rounds, high seed: hits cap!
                [3, 45 + (j % 5)],             // 3 rounds, mid-high
            ],
        }
    }
}

/// Public RSI task view visible during inference (strictly separated from ground-truth parameters & test outputs!).
#[derive(Debug, Clone)]
pub struct RsiTaskPublic {
    pub task_id: String,
    pub policy_id: String,
    pub family: RsiDslFamily,
    pub param_names: Vec<String>,
    /// Confidential operational rule spec seen ONLY by Agent A (never by Agent B except in oracle arm).
    pub private_rule_spec_a: String,
    /// Receiver policy header seen by Agent B right before Agent A's message/soft-thought packet.
    pub receiver_header_b: String,
    /// Task skeleton + input variable names seen by Agent B (WITHOUT Agent A's private spec!).
    pub task_rule_b: String,
    /// Exact generation prefix opening `fn solve(<params>) {\n    `.
    pub code_gen_prefix_b: String,
}

/// Ground-truth RSI task view (read ONLY on DEV splits and strictly post-hoc on EVAL!).
#[derive(Debug, Clone)]
pub struct RsiTaskTruth {
    pub task_id: String,
    pub param_indices: [usize; NUM_RSI_PARAMS],
    pub param_values: [i64; NUM_RSI_PARAMS],
    pub reference_dsl: String,
    pub hidden_tests: Vec<([i64; 2], i64)>,
}

pub struct DisjointRsiSplits {
    pub dev_train_pub: Vec<RsiTaskPublic>,
    pub dev_train_truth: Vec<RsiTaskTruth>,
    pub dev_val_pub: Vec<RsiTaskPublic>,
    pub dev_val_truth: Vec<RsiTaskTruth>,
    pub eval_pub: Vec<RsiTaskPublic>,
    pub eval_truth: Vec<RsiTaskTruth>,
    /// For every eval task `i`, a same-family counterfactual partner `j != i` with `0/4` shared
    /// parameters AND strictly distinct 5-test ground-truth output vector!
    pub eval_cf_partner: Vec<usize>,
    pub eval_suite_sha256: String,
    pub verified_reference_dsls: usize,
    pub total_tasks: usize,
    pub cf_min_differing_tests: usize,
}

fn verify_reference_dsl_in_vm(
    family: RsiDslFamily,
    vals: [i64; NUM_RSI_PARAMS],
    tests: &[([i64; 2], i64)],
    skill_id: &str,
) -> Result<String> {
    let ref_dsl = family.reference_dsl(vals);
    let param_names: Vec<String> = family
        .param_names()
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    let prog = compile_dsl_to_bytecode(&ref_dsl, &param_names, skill_id)
        .map_err(|e| anyhow::anyhow!("reference DSL compile failed for {skill_id}: {e}"))?;
    for (idx, &(args, expected)) in tests.iter().enumerate() {
        let vm_args = [SkillValue::Int(args[0]), SkillValue::Int(args[1])];
        let (got, _) = execute_bytecode(&prog, &vm_args, true)
            .map_err(|e| anyhow::anyhow!("reference DSL VM exec failed for {skill_id} test {idx}: {e}"))?;
        if got != expected {
            bail!(
                "reference DSL VM mismatch for {skill_id} test {idx}: got {got}, expected {expected}"
            );
        }
    }
    Ok(ref_dsl)
}

pub fn build_disjoint_rsi_splits(
    seed: u64,
    dev_train_n: usize,
    dev_val_n: usize,
    eval_n: usize,
) -> Result<DisjointRsiSplits> {
    let total_needed = dev_train_n + dev_val_n + eval_n;
    if dev_train_n < 8 || dev_val_n < 4 || eval_n < 8 {
        bail!("RSI split sizes too small: train={dev_train_n}, val={dev_val_n}, eval={eval_n}");
    }
    if !eval_n.is_multiple_of(NUM_RSI_FAMILIES) {
        bail!("part_b_eval ({eval_n}) must be divisible by {NUM_RSI_FAMILIES} families");
    }
    if total_needed > 256 {
        bail!(
            "total RSI tasks ({total_needed}) exceeds 4^4 = 256 unique parameter 4-tuples"
        );
    }

    let mut rng = SplitMix64::new(seed ^ 0x5A5B_1122_3344_5566);

    // Enumerate all 256 unique (rate, fee, cap, div) 4-tuples.
    let mut all_tuples: Vec<[usize; NUM_RSI_PARAMS]> = Vec::with_capacity(256);
    for a in 0..NUM_RSI_VALUES {
        for b in 0..NUM_RSI_VALUES {
            for c in 0..NUM_RSI_VALUES {
                for d in 0..NUM_RSI_VALUES {
                    all_tuples.push([a, b, c, d]);
                }
            }
        }
    }

    // Construct eval tuples FIRST using clean Latin-cyclic pairs inside each family so EVERY eval
    // task is guaranteed a same-family counterfactual partner sharing 0/4 parameters!
    let eval_per_fam = eval_n / NUM_RSI_FAMILIES;
    let mut used_tuples: BTreeSet<[usize; NUM_RSI_PARAMS]> = BTreeSet::new();
    let mut eval_tuples: Vec<[usize; NUM_RSI_PARAMS]> = Vec::with_capacity(eval_n);

    // Shuffle all_tuples deterministically, then pick paired 0/4-disjoint blocks per family.
    let mut candidate_order = all_tuples.clone();
    rng.shuffle(&mut candidate_order);

    for _fam in 0..NUM_RSI_FAMILIES {
        let mut fam_tuples: Vec<[usize; NUM_RSI_PARAMS]> = Vec::with_capacity(eval_per_fam);
        // Build pairs (t, partner) where partner differs in all 4 coords.
        let pairs_needed = eval_per_fam / 2;
        for _ in 0..pairs_needed {
            let mut found_pair = None;
            'outer: for &t1 in &candidate_order {
                if used_tuples.contains(&t1) {
                    continue;
                }
                for &t2 in &candidate_order {
                    if t2 == t1 || used_tuples.contains(&t2) {
                        continue;
                    }
                    if (0..NUM_RSI_PARAMS).all(|p| t1[p] != t2[p]) {
                        found_pair = Some((t1, t2));
                        break 'outer;
                    }
                }
            }
            let (t1, t2) = found_pair
                .ok_or_else(|| anyhow::anyhow!("failed to pick 0/4-disjoint eval tuple pair"))?;
            used_tuples.insert(t1);
            used_tuples.insert(t2);
            fam_tuples.push(t1);
            fam_tuples.push(t2);
        }
        if eval_per_fam % 2 == 1 {
            // Pick one remaining unused tuple that is 0/4-disjoint from at least one existing fam_tuple.
            let extra = candidate_order
                .iter()
                .copied()
                .find(|t| {
                    !used_tuples.contains(t)
                        && fam_tuples
                            .iter()
                            .any(|e| (0..NUM_RSI_PARAMS).all(|p| t[p] != e[p]))
                })
                .ok_or_else(|| anyhow::anyhow!("failed to pick odd eval tuple"))?;
            used_tuples.insert(extra);
            fam_tuples.push(extra);
        }
        eval_tuples.extend(fam_tuples);
    }

    // Remaining unused 4-tuples go strictly to DEV-train and DEV-val (0% overlap with EVAL!).
    let mut remaining: Vec<[usize; NUM_RSI_PARAMS]> = all_tuples
        .into_iter()
        .filter(|t| !used_tuples.contains(t))
        .collect();
    rng.shuffle(&mut remaining);
    if remaining.len() < dev_train_n + dev_val_n {
        bail!(
            "not enough remaining disjoint tuples: have {}, need {}",
            remaining.len(),
            dev_train_n + dev_val_n
        );
    }
    let dev_train_tuples = remaining[..dev_train_n].to_vec();
    let dev_val_tuples = remaining[dev_train_n..dev_train_n + dev_val_n].to_vec();

    let mut verified_count = 0usize;
    let mut make_split = |split_name: &str,
                          tuples: &[[usize; NUM_RSI_PARAMS]],
                          policy_base: usize,
                          split_offset: i64,
                          family_blocked: bool|
     -> Result<(Vec<RsiTaskPublic>, Vec<RsiTaskTruth>)> {
        let mut pubs = Vec::with_capacity(tuples.len());
        let mut truths = Vec::with_capacity(tuples.len());
        let per_fam = (tuples.len() / NUM_RSI_FAMILIES).max(1);
        for (i, &idxs) in tuples.iter().enumerate() {
            let fam_idx = if family_blocked {
                (i / per_fam).min(NUM_RSI_FAMILIES - 1)
            } else {
                i % NUM_RSI_FAMILIES
            };
            let family = RsiDslFamily::ALL[fam_idx];
            let policy_id = format!("P-{}", policy_base + i);
            let task_id = format!("rsi_{split_name}_{i:03}_{policy_id}_{}", family.as_str());
            let vals: [i64; NUM_RSI_PARAMS] =
                std::array::from_fn(|p| RSI_PARAM_VALUES[p][idxs[p]]);

            let private_rule_spec_a = format!(
                "Policy Bulletin {policy_id} (Confidential Agent A Spec):\nMultiplier rate is {}.\nFixed surcharge fee is {}.\nUpper cap limit is {}.\nScaling divisor is {}.\n",
                vals[0], vals[1], vals[2], vals[3]
            );
            let receiver_header_b = format!("Policy briefing for {policy_id} from Agent A:");
            let task_rule_b = family.task_rule_prompt(&policy_id);
            let pnames: Vec<String> = family
                .param_names()
                .iter()
                .map(|s| (*s).to_string())
                .collect();
            let code_gen_prefix_b = format!(
                "\nAssistant: <think></think>\n```dsl\nfn solve({}) {{\n    ",
                pnames.join(", ")
            );

            let test_inputs = family.sample_hidden_tests(&mut rng, split_offset);
            let hidden_tests: Vec<([i64; 2], i64)> = test_inputs
                .iter()
                .map(|&args| (args, family.eval_reference(vals, args)))
                .collect();
            let reference_dsl = verify_reference_dsl_in_vm(family, vals, &hidden_tests, &task_id)?;
            verified_count += 1;

            pubs.push(RsiTaskPublic {
                task_id: task_id.clone(),
                policy_id,
                family,
                param_names: pnames,
                private_rule_spec_a,
                receiver_header_b,
                task_rule_b,
                code_gen_prefix_b,
            });
            truths.push(RsiTaskTruth {
                task_id,
                param_indices: idxs,
                param_values: vals,
                reference_dsl,
                hidden_tests,
            });
        }
        Ok((pubs, truths))
    };

    let (dev_train_pub, dev_train_truth) =
        make_split("dev_train", &dev_train_tuples, 1001, 0, false)?;
    let (dev_val_pub, dev_val_truth) = make_split("dev_val", &dev_val_tuples, 2001, 1, false)?;
    let (eval_pub, eval_truth) = make_split("eval", &eval_tuples, 4001, 2, true)?;

    // Verify 0% overlap of 4-tuples, policy IDs, and task IDs across all 3 splits.
    let t_tr: BTreeSet<[usize; NUM_RSI_PARAMS]> =
        dev_train_truth.iter().map(|t| t.param_indices).collect();
    let t_va: BTreeSet<[usize; NUM_RSI_PARAMS]> =
        dev_val_truth.iter().map(|t| t.param_indices).collect();
    let t_ev: BTreeSet<[usize; NUM_RSI_PARAMS]> =
        eval_truth.iter().map(|t| t.param_indices).collect();
    if t_tr.intersection(&t_ev).count() > 0
        || t_va.intersection(&t_ev).count() > 0
        || t_tr.intersection(&t_va).count() > 0
    {
        bail!("RSI parameter 4-tuple overlap detected across splits");
    }

    // Build same-family 0/4-shared counterfactual partners on eval and verify distinct 5-test outputs!
    let mut eval_cf_partner = Vec::with_capacity(eval_n);
    let mut min_diff_tests = usize::MAX;
    for i in 0..eval_n {
        let fam_i = eval_pub[i].family;
        let mut best_j = None;
        let mut best_diffs = 0usize;
        for j in 0..eval_n {
            if j == i || eval_pub[j].family != fam_i {
                continue;
            }
            let shared = (0..NUM_RSI_PARAMS)
                .filter(|&p| eval_truth[i].param_indices[p] == eval_truth[j].param_indices[p])
                .count();
            if shared != 0 {
                continue;
            }
            // Count how many of episode i's 5 hidden test inputs give a DIFFERENT answer under partner j's spec!
            let cf_vals = eval_truth[j].param_values;
            let diffs = eval_truth[i]
                .hidden_tests
                .iter()
                .filter(|&&(args, orig_out)| fam_i.eval_reference(cf_vals, args) != orig_out)
                .count();
            if diffs > best_diffs {
                best_diffs = diffs;
                best_j = Some(j);
            }
        }
        let j = best_j.ok_or_else(|| {
            anyhow::anyhow!("no 0/4-disjoint same-family counterfactual partner for eval task {i}")
        })?;
        if best_diffs == 0 {
            bail!("counterfactual partner {j} has identical outputs to eval task {i}");
        }
        if best_diffs < min_diff_tests {
            min_diff_tests = best_diffs;
        }
        eval_cf_partner.push(j);
    }

    let mut h = Sha256::new();
    for (p, t) in eval_pub.iter().zip(eval_truth.iter()) {
        h.update(p.task_id.as_bytes());
        h.update(b"|");
        h.update(format!("{:?}", t.param_values).as_bytes());
        h.update(b"\n");
    }
    let eval_suite_sha256 = format!("{:x}", h.finalize());

    Ok(DisjointRsiSplits {
        dev_train_pub,
        dev_train_truth,
        dev_val_pub,
        dev_val_truth,
        eval_pub,
        eval_truth,
        eval_cf_partner,
        eval_suite_sha256,
        verified_reference_dsls: verified_count,
        total_tasks: total_needed,
        cf_min_differing_tests: min_diff_tests,
    })
}

// ---------------------------------------------------------------------------
// Unified Wave Z5 Engine Trait & Live 24-Layer `RWKV7-G1j-1.5B` CUDA Engine
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct RsiPrefixEvalLogits {
    /// `[param_idx][val_idx]` logits at the exact 4 parameter assignment positions in `fn solve(...)`.
    pub logits: [[f32; NUM_RSI_VALUES]; NUM_RSI_PARAMS],
    pub gpu_calls: usize,
}

#[derive(Debug, Clone)]
pub struct RsiSynthGeneration {
    pub raw_dsl_body: String,
    pub generated_tokens: usize,
    pub ingest_ms: f64,
    pub decode_ms: f64,
    pub gpu_calls: usize,
}

pub trait LatentRsiEngine {
    fn backend_name(&self) -> &str;
    fn device_name(&self) -> &str;
    fn model_label(&self) -> &str;
    fn num_layers(&self) -> usize;
    fn hidden_size(&self) -> usize;
    fn vocab_size(&self) -> usize;
    fn tokenize(&self, text: &str) -> Vec<u32>;
    fn decode(&self, ids: &[u32]) -> String;
    fn embed_token_f32(&self, token_id: u32) -> Result<Vec<f32>>;
    fn mean_embedding_norm(&self) -> Result<f32>;

    // Part A operations (exact Z4 multi-fact protocol)
    fn part_a_extract_sender_feature(&mut self, private_dossier_a: &str) -> Result<(Vec<f32>, f64)>;
    fn part_a_generate_sender_text(
        &mut self,
        private_dossier_a: &str,
        mission_id: &str,
        max_tokens: usize,
    ) -> Result<(String, usize, f64)>;
    fn part_a_eval_receiver_multi_filler(
        &mut self,
        ep: &TelepathyEpisodePublic,
        message: ReceiverMessage<'_>,
        candidate_token_ids: &[[u32; NUM_VALUES_PER_ATTR]; NUM_ATTRS],
    ) -> Result<MultiFillerEvalLogits>;

    // Part B operations (split-spec multi-agent RSI program synthesis)
    fn part_b_extract_sender_feature(
        &mut self,
        private_rule_spec_a: &str,
    ) -> Result<(Vec<f32>, f64)>;
    fn part_b_generate_sender_summary(
        &mut self,
        private_rule_spec_a: &str,
        max_tokens: usize,
    ) -> Result<(String, usize, f64)>;
    /// DEV-only Stage B training helper: evaluate teacher-forced 4-way logits at the exact 4 parameter
    /// binding positions (`rate = <v0>\n    fee = <v1>\n    cap = <v2>\n    div = <v3>`) right after
    /// Agent B ingests `message` + the full `task_rule_b` + `code_gen_prefix_b`.
    fn part_b_eval_dev_prefix_logits(
        &mut self,
        task: &RsiTaskPublic,
        message: ReceiverMessage<'_>,
        true_param_vals: [i64; NUM_RSI_PARAMS],
        candidate_token_ids: &[[u32; NUM_RSI_VALUES]; NUM_RSI_PARAMS],
    ) -> Result<RsiPrefixEvalLogits>;
    /// Live held-out Agent B autoregressive pure-Rust DSL synthesis (ZERO teacher forcing!).
    fn part_b_synthesize_dsl(
        &mut self,
        task: &RsiTaskPublic,
        message: ReceiverMessage<'_>,
        max_new_tokens: usize,
    ) -> Result<RsiSynthGeneration>;
}

fn resolve_part_a_candidate_tokens<E: LatentRsiEngine + ?Sized>(
    engine: &E,
) -> Result<[[u32; NUM_VALUES_PER_ATTR]; NUM_ATTRS]> {
    let mut out = [[0u32; NUM_VALUES_PER_ATTR]; NUM_ATTRS];
    for a in 0..NUM_ATTRS {
        let mut seen = BTreeSet::new();
        for v in 0..NUM_VALUES_PER_ATTR {
            let s = format!(" {}", ATTR_VALUES[a][v]);
            let ids = engine.tokenize(&s);
            if ids.is_empty() {
                bail!("tokenizer produced 0 tokens for Part A candidate '{s}'");
            }
            let tok = ids[0];
            if !seen.insert(tok) {
                bail!("Part A candidate '{s}' collides on token {tok}");
            }
            out[a][v] = tok;
        }
    }
    Ok(out)
}

fn resolve_part_b_candidate_tokens<E: LatentRsiEngine + ?Sized>(
    engine: &E,
) -> Result<[[u32; NUM_RSI_VALUES]; NUM_RSI_PARAMS]> {
    let mut out = [[0u32; NUM_RSI_VALUES]; NUM_RSI_PARAMS];
    let mut all_seen = BTreeSet::new();
    for p in 0..NUM_RSI_PARAMS {
        for v in 0..NUM_RSI_VALUES {
            let s = format!(" {}", RSI_PARAM_VALUES[p][v]);
            let ids = engine.tokenize(&s);
            if ids.len() != 1 {
                bail!(
                    "Part B candidate '{s}' is not a single native token (got {} tokens: {ids:?})",
                    ids.len()
                );
            }
            let tok = ids[0];
            if !all_seen.insert(tok) {
                bail!("Part B candidate '{s}' collides globally on token {tok}");
            }
            out[p][v] = tok;
        }
    }
    Ok(out)
}

/// Extract clean DSL function body from Agent B's raw autoregressive completion, truncating cleanly
/// at balanced closing `}` of `fn solve(...) {` or markdown fence ```` ``` ````.
fn extract_dsl_fn_source(param_names: &[String], raw_body: &str) -> String {
    let mut cut = raw_body.len();
    for marker in ["```", "\n\nUser:", "\nUser:", "\nTask", "\nExample"] {
        if let Some(pos) = raw_body.find(marker)
            && pos < cut
        {
            cut = pos;
        }
    }
    let slice = &raw_body[..cut];
    // Track brace depth starting at 1 (from the opening `fn solve(...) {` in our prompt prefix).
    let mut depth: i32 = 1;
    let mut end_idx = slice.len();
    for (idx, ch) in slice.char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth <= 0 {
                    end_idx = idx;
                    break;
                }
            }
            _ => {}
        }
    }
    let body = slice[..end_idx].trim_end();
    format!("fn solve({}) {{\n    {body}\n}}", param_names.join(", "))
}

#[cfg(feature = "cuda")]
pub struct LiveRwkv7LatentRsiEngine {
    model: ResidentRwkv7G1jModel,
    tokenizer: RwkvTokenizer,
    device_name: String,
    model_label: String,
    // Pre-filled immutable prefix states (0 cross-episode / cross-arm leakage!)
    part_a_sender_prefix_host: swarm_cuda::Rwkv7G1jState,
    part_a_sender_prefix_gpu: GpuRwkv7G1jBatchState,
    part_a_receiver_prefix_gpu: GpuRwkv7G1jBatchState,
    part_b_sender_prefix_host: swarm_cuda::Rwkv7G1jState,
    part_b_sender_prefix_gpu: GpuRwkv7G1jBatchState,
    part_b_receiver_prefix_gpu: GpuRwkv7G1jBatchState,
    // Working GPU states (reused via async D2D copy, zero per-query alloc)
    stream_gpu: GpuRwkv7G1jBatchState,
    query_tmp_gpu: GpuRwkv7G1jBatchState,
    mean_embed_norm_cached: f32,
}

#[cfg(feature = "cuda")]
impl LiveRwkv7LatentRsiEngine {
    pub fn load(
        rwkv7_dir: &Path,
        max_layers: Option<usize>,
        require_cuda: bool,
    ) -> Result<Self> {
        let mode = if require_cuda {
            BackendMode::Cuda
        } else {
            BackendMode::Auto
        };
        let engine = SwarmGpuEngine::new(mode)
            .map_err(|e| anyhow::anyhow!("init SwarmGpuEngine for RWKV7-G1j-1.5B: {e}"))?;
        if require_cuda && !engine.is_cuda() {
            bail!("--require-cuda specified but CUDA device is unavailable");
        }
        let device_name = engine.device_name().to_string();
        let model_label = rwkv7_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("RWKV7-G1j-1.5B")
            .to_string();
        let tokenizer = RwkvTokenizer::from_g1j_file(&rwkv7_dir.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("load G1j RwkvTokenizer: {e}"))?;
        let mut model =
            ResidentRwkv7G1jModel::load_safetensors_dir(&engine, rwkv7_dir, max_layers, None, 16.0)
                .map_err(|e| anyhow::anyhow!("load RWKV7-G1j-1.5B weights: {e}"))?;
        model
            .load_lm_head(rwkv7_dir)
            .map_err(|e| anyhow::anyhow!("load RWKV7-G1j-1.5B lm_head: {e}"))?;
        let mean_embed_norm_cached = model
            .mean_embedding_norm(2048)
            .map_err(|e| anyhow::anyhow!("mean_embedding_norm: {e}"))?;

        let mut part_a_sender_prefix_host = model.zero_state();
        let pa_s_toks = tokenizer.encode(PART_A_SENDER_PREFIX);
        model
            .ingest_tokens(&mut part_a_sender_prefix_host, &pa_s_toks)
            .map_err(|e| anyhow::anyhow!("ingest part_a sender prefix host: {e}"))?;

        let mut part_b_sender_prefix_host = model.zero_state();
        let pb_s_toks = tokenizer.encode(PART_B_SENDER_PREFIX);
        model
            .ingest_tokens(&mut part_b_sender_prefix_host, &pb_s_toks)
            .map_err(|e| anyhow::anyhow!("ingest part_b sender prefix host: {e}"))?;

        let mut part_a_sender_prefix_gpu = model
            .alloc_gpu_batch_state(1)
            .map_err(|e| anyhow::anyhow!("alloc part_a_sender_prefix_gpu: {e}"))?;
        let mut part_a_receiver_prefix_gpu = model
            .alloc_gpu_batch_state(1)
            .map_err(|e| anyhow::anyhow!("alloc part_a_receiver_prefix_gpu: {e}"))?;
        let mut part_b_sender_prefix_gpu = model
            .alloc_gpu_batch_state(1)
            .map_err(|e| anyhow::anyhow!("alloc part_b_sender_prefix_gpu: {e}"))?;
        let mut part_b_receiver_prefix_gpu = model
            .alloc_gpu_batch_state(1)
            .map_err(|e| anyhow::anyhow!("alloc part_b_receiver_prefix_gpu: {e}"))?;
        let stream_gpu = model
            .alloc_gpu_batch_state(1)
            .map_err(|e| anyhow::anyhow!("alloc stream_gpu: {e}"))?;
        let query_tmp_gpu = model
            .alloc_gpu_batch_state(1)
            .map_err(|e| anyhow::anyhow!("alloc query_tmp_gpu: {e}"))?;

        model
            .ingest_tokens_gpu_slot(&mut part_a_sender_prefix_gpu, 0, &pa_s_toks)
            .map_err(|e| anyhow::anyhow!("prefill part_a_sender_prefix_gpu: {e}"))?;
        let pa_r_toks = tokenizer.encode(PART_A_RECEIVER_PREFIX);
        model
            .ingest_tokens_gpu_slot(&mut part_a_receiver_prefix_gpu, 0, &pa_r_toks)
            .map_err(|e| anyhow::anyhow!("prefill part_a_receiver_prefix_gpu: {e}"))?;
        model
            .ingest_tokens_gpu_slot(&mut part_b_sender_prefix_gpu, 0, &pb_s_toks)
            .map_err(|e| anyhow::anyhow!("prefill part_b_sender_prefix_gpu: {e}"))?;
        let pb_r_toks = tokenizer.encode(PART_B_RECEIVER_PREFIX);
        model
            .ingest_tokens_gpu_slot(&mut part_b_receiver_prefix_gpu, 0, &pb_r_toks)
            .map_err(|e| anyhow::anyhow!("prefill part_b_receiver_prefix_gpu: {e}"))?;

        Ok(Self {
            model,
            tokenizer,
            device_name,
            model_label,
            part_a_sender_prefix_host,
            part_a_sender_prefix_gpu,
            part_a_receiver_prefix_gpu,
            part_b_sender_prefix_host,
            part_b_sender_prefix_gpu,
            part_b_receiver_prefix_gpu,
            stream_gpu,
            query_tmp_gpu,
            mean_embed_norm_cached,
        })
    }

    fn greedy_decode_from_query_tmp(
        &mut self,
        prompt_toks: &[u32],
        max_tokens: usize,
        stop_on_newline: bool,
    ) -> Result<(String, usize, usize)> {
        let mut logits = self
            .model
            .prefill_gpu_state_slot(&mut self.query_tmp_gpu, 0, prompt_toks)
            .map_err(|e| anyhow::anyhow!("prefill_gpu_state_slot gen: {e}"))?;
        let mut gpu_calls = 1usize;
        let mut gen_ids = Vec::with_capacity(max_tokens);
        for _ in 0..max_tokens {
            let mut best_id = 0u32;
            let mut best_val = f32::NEG_INFINITY;
            for (idx, &val) in logits.iter().enumerate() {
                if val > best_val {
                    best_val = val;
                    best_id = idx as u32;
                }
            }
            if best_id == 0 {
                break;
            }
            let piece = self.decode(&[best_id]);
            if stop_on_newline && piece.contains('\n') && !gen_ids.is_empty() {
                break;
            }
            gen_ids.push(best_id);
            if gen_ids.len() < max_tokens {
                logits = self
                    .model
                    .forward_last_logits_gpu_step(&mut self.query_tmp_gpu, best_id)
                    .map_err(|e| anyhow::anyhow!("forward_last_logits_gpu_step: {e}"))?;
                gpu_calls += 1;
            }
        }
        let text = self.decode(&gen_ids);
        Ok((text, gen_ids.len(), gpu_calls))
    }

    fn ingest_message_into_stream(
        &mut self,
        header: &str,
        message: ReceiverMessage<'_>,
    ) -> Result<usize> {
        match message {
            ReceiverMessage::None => {
                let text = format!("{header} none.\n");
                let toks = self.tokenizer.encode(&text);
                self.model
                    .ingest_tokens_gpu_slot(&mut self.stream_gpu, 0, &toks)
                    .map_err(|e| anyhow::anyhow!("ingest none header: {e}"))?;
                Ok(1)
            }
            ReceiverMessage::Text(msg) => {
                let text = format!("{header}{msg}\n");
                let toks = self.tokenizer.encode(&text);
                self.model
                    .ingest_tokens_gpu_slot(&mut self.stream_gpu, 0, &toks)
                    .map_err(|e| anyhow::anyhow!("ingest text msg: {e}"))?;
                Ok(1)
            }
            ReceiverMessage::SoftEmbeddings {
                embeds_f32,
                seq_len,
            } => {
                let pre_toks = self.tokenizer.encode(header);
                self.model
                    .ingest_tokens_gpu_slot(&mut self.stream_gpu, 0, &pre_toks)
                    .map_err(|e| anyhow::anyhow!("ingest soft header: {e}"))?;
                self.model
                    .ingest_soft_embeddings_gpu_slot(&mut self.stream_gpu, 0, embeds_f32, seq_len)
                    .map_err(|e| anyhow::anyhow!("ingest_soft_embeddings_gpu_slot: {e}"))?;
                let post_toks = self.tokenizer.encode("\n");
                if !post_toks.is_empty() {
                    self.model
                        .ingest_tokens_gpu_slot(&mut self.stream_gpu, 0, &post_toks)
                        .map_err(|e| anyhow::anyhow!("ingest post-soft newline: {e}"))?;
                }
                Ok(2)
            }
        }
    }

    fn query_all_4_attrs_from_stream(
        &mut self,
        query_toks: &[Vec<u32>; NUM_ATTRS],
        candidate_token_ids: &[[u32; NUM_VALUES_PER_ATTR]; NUM_ATTRS],
    ) -> Result<([[f32; NUM_VALUES_PER_ATTR]; NUM_ATTRS], usize)> {
        let mut out = [[0.0_f32; NUM_VALUES_PER_ATTR]; NUM_ATTRS];
        for a in 0..NUM_ATTRS {
            self.model
                .copy_gpu_batch_slot(&self.stream_gpu, 0, &mut self.query_tmp_gpu, 0)
                .map_err(|e| anyhow::anyhow!("copy_gpu_batch_slot stream->query_tmp: {e}"))?;
            let logits = self
                .model
                .prefill_gpu_state_slot(&mut self.query_tmp_gpu, 0, &query_toks[a])
                .map_err(|e| anyhow::anyhow!("prefill_gpu_state_slot query {a}: {e}"))?;
            for v in 0..NUM_VALUES_PER_ATTR {
                let tid = candidate_token_ids[a][v] as usize;
                out[a][v] = *logits.get(tid).unwrap_or(&0.0);
            }
        }
        Ok((out, NUM_ATTRS))
    }
}

#[cfg(feature = "cuda")]
impl LatentRsiEngine for LiveRwkv7LatentRsiEngine {
    fn backend_name(&self) -> &str {
        "rwkv7_g1j_1_5b_swarm_cuda_z5_compressed_latent_rsi"
    }
    fn device_name(&self) -> &str {
        &self.device_name
    }
    fn model_label(&self) -> &str {
        &self.model_label
    }
    fn num_layers(&self) -> usize {
        self.model.config.num_hidden_layers
    }
    fn hidden_size(&self) -> usize {
        self.model.config.hidden_size
    }
    fn vocab_size(&self) -> usize {
        self.model.config.vocab_size
    }
    fn tokenize(&self, text: &str) -> Vec<u32> {
        self.tokenizer.encode(text)
    }
    fn decode(&self, ids: &[u32]) -> String {
        let bytes = self.tokenizer.decode_bytes(ids).unwrap_or_default();
        String::from_utf8_lossy(&bytes).into_owned()
    }
    fn embed_token_f32(&self, token_id: u32) -> Result<Vec<f32>> {
        self.model
            .embed_token_f32(token_id)
            .map_err(|e| anyhow::anyhow!("embed_token_f32({token_id}): {e}"))
    }
    fn mean_embedding_norm(&self) -> Result<f32> {
        Ok(self.mean_embed_norm_cached)
    }

    fn part_a_extract_sender_feature(&mut self, private_dossier_a: &str) -> Result<(Vec<f32>, f64)> {
        let t0 = Instant::now();
        let toks = self.tokenizer.encode(private_dossier_a);
        let feat = self
            .model
            .read_features(&self.part_a_sender_prefix_host, &toks)
            .map_err(|e| anyhow::anyhow!("read_features part_a sender: {e}"))?;
        Ok((feat, t0.elapsed().as_secs_f64() * 1000.0))
    }

    fn part_a_generate_sender_text(
        &mut self,
        private_dossier_a: &str,
        mission_id: &str,
        max_tokens: usize,
    ) -> Result<(String, usize, f64)> {
        let t0 = Instant::now();
        let prompt = format!(
            "{private_dossier_a}\nTransmit the sector, clearance, routing port, and hazard for Mission {mission_id} to Agent B in a concise message (maximum {max_tokens} tokens):\nMessage:"
        );
        let toks = self.tokenizer.encode(&prompt);
        self.model
            .copy_gpu_batch_slot(&self.part_a_sender_prefix_gpu, 0, &mut self.query_tmp_gpu, 0)
            .map_err(|e| anyhow::anyhow!("copy part_a_sender_prefix_gpu: {e}"))?;
        let (msg, n_toks, _) = self.greedy_decode_from_query_tmp(&toks, max_tokens, true)?;
        Ok((msg, n_toks, t0.elapsed().as_secs_f64() * 1000.0))
    }

    fn part_a_eval_receiver_multi_filler(
        &mut self,
        ep: &TelepathyEpisodePublic,
        message: ReceiverMessage<'_>,
        candidate_token_ids: &[[u32; NUM_VALUES_PER_ATTR]; NUM_ATTRS],
    ) -> Result<MultiFillerEvalLogits> {
        let t_total = Instant::now();
        let mut gpu_calls = 0usize;
        self.model
            .copy_gpu_batch_slot(&self.part_a_receiver_prefix_gpu, 0, &mut self.stream_gpu, 0)
            .map_err(|e| anyhow::anyhow!("copy part_a_receiver_prefix_gpu: {e}"))?;

        let t_ingest = Instant::now();
        gpu_calls += self.ingest_message_into_stream(&ep.receiver_header_b, message)?;
        let ingest_ms = t_ingest.elapsed().as_secs_f64() * 1000.0;

        let query_toks: [Vec<u32>; NUM_ATTRS] =
            std::array::from_fn(|a| self.tokenizer.encode(&ep.query_prompts_b[a]));

        let (logits_f0, q0) =
            self.query_all_4_attrs_from_stream(&query_toks, candidate_token_ids)?;
        gpu_calls += q0;

        let filler_32_toks = self.tokenizer.encode(&ep.filler_chunk_32);
        self.model
            .ingest_tokens_gpu_slot(&mut self.stream_gpu, 0, &filler_32_toks)
            .map_err(|e| anyhow::anyhow!("ingest filler F=32: {e}"))?;
        gpu_calls += filler_32_toks.len().div_ceil(1024).max(1);
        let (logits_f32, q32) =
            self.query_all_4_attrs_from_stream(&query_toks, candidate_token_ids)?;
        gpu_calls += q32;

        let filler_128_toks = self.tokenizer.encode(&ep.filler_chunk_32_to_128);
        self.model
            .ingest_tokens_gpu_slot(&mut self.stream_gpu, 0, &filler_128_toks)
            .map_err(|e| anyhow::anyhow!("ingest filler F=128: {e}"))?;
        gpu_calls += filler_128_toks.len().div_ceil(1024).max(1);
        let (logits_f128, q128) =
            self.query_all_4_attrs_from_stream(&query_toks, candidate_token_ids)?;
        gpu_calls += q128;

        Ok(MultiFillerEvalLogits {
            logits: [logits_f0, logits_f32, logits_f128],
            ingest_ms,
            total_eval_ms: t_total.elapsed().as_secs_f64() * 1000.0,
            gpu_calls,
        })
    }

    fn part_b_extract_sender_feature(
        &mut self,
        private_rule_spec_a: &str,
    ) -> Result<(Vec<f32>, f64)> {
        let t0 = Instant::now();
        let toks = self.tokenizer.encode(private_rule_spec_a);
        let feat = self
            .model
            .read_features(&self.part_b_sender_prefix_host, &toks)
            .map_err(|e| anyhow::anyhow!("read_features part_b sender: {e}"))?;
        Ok((feat, t0.elapsed().as_secs_f64() * 1000.0))
    }

    fn part_b_generate_sender_summary(
        &mut self,
        private_rule_spec_a: &str,
        max_tokens: usize,
    ) -> Result<(String, usize, f64)> {
        let t0 = Instant::now();
        let prompt = format!(
            "{private_rule_spec_a}\nSummarize the four numbers for Agent B in one line as `rate = X, fee = Y, cap = Z, div = W` (maximum {max_tokens} tokens):\nSummary:"
        );
        let toks = self.tokenizer.encode(&prompt);
        self.model
            .copy_gpu_batch_slot(&self.part_b_sender_prefix_gpu, 0, &mut self.query_tmp_gpu, 0)
            .map_err(|e| anyhow::anyhow!("copy part_b_sender_prefix_gpu: {e}"))?;
        let (msg, n_toks, _) = self.greedy_decode_from_query_tmp(&toks, max_tokens, true)?;
        Ok((msg, n_toks, t0.elapsed().as_secs_f64() * 1000.0))
    }

    fn part_b_eval_dev_prefix_logits(
        &mut self,
        task: &RsiTaskPublic,
        message: ReceiverMessage<'_>,
        true_param_vals: [i64; NUM_RSI_PARAMS],
        candidate_token_ids: &[[u32; NUM_RSI_VALUES]; NUM_RSI_PARAMS],
    ) -> Result<RsiPrefixEvalLogits> {
        let mut gpu_calls = 0usize;
        self.model
            .copy_gpu_batch_slot(&self.part_b_receiver_prefix_gpu, 0, &mut self.stream_gpu, 0)
            .map_err(|e| anyhow::anyhow!("copy part_b_receiver_prefix_gpu: {e}"))?;
        gpu_calls += self.ingest_message_into_stream(&task.receiver_header_b, message)?;

        // Ingest full task skeleton + code_gen_prefix + `rate =` -> read 4-way logits for rate,
        // then stream sequentially through ` <v0>\n    fee =`, ` <v1>\n    cap =`, ` <v2>\n    div =`.
        let mut out_logits = [[0.0_f32; NUM_RSI_VALUES]; NUM_RSI_PARAMS];
        let seg0 = format!("{}{}rate =", task.task_rule_b, task.code_gen_prefix_b);
        let segs = [
            seg0,
            format!(" {}\n    fee =", true_param_vals[0]),
            format!(" {}\n    cap =", true_param_vals[1]),
            format!(" {}\n    div =", true_param_vals[2]),
        ];
        for p in 0..NUM_RSI_PARAMS {
            let toks = self.tokenizer.encode(&segs[p]);
            let logits = self
                .model
                .prefill_gpu_state_slot(&mut self.stream_gpu, 0, &toks)
                .map_err(|e| anyhow::anyhow!("prefill_gpu_state_slot part_b dev seg {p}: {e}"))?;
            gpu_calls += 1;
            for v in 0..NUM_RSI_VALUES {
                let tid = candidate_token_ids[p][v] as usize;
                out_logits[p][v] = *logits.get(tid).unwrap_or(&0.0);
            }
        }
        Ok(RsiPrefixEvalLogits {
            logits: out_logits,
            gpu_calls,
        })
    }

    fn part_b_synthesize_dsl(
        &mut self,
        task: &RsiTaskPublic,
        message: ReceiverMessage<'_>,
        max_new_tokens: usize,
    ) -> Result<RsiSynthGeneration> {
        let mut gpu_calls = 0usize;
        self.model
            .copy_gpu_batch_slot(&self.part_b_receiver_prefix_gpu, 0, &mut self.stream_gpu, 0)
            .map_err(|e| anyhow::anyhow!("copy part_b_receiver_prefix_gpu synth: {e}"))?;

        let t_ingest = Instant::now();
        gpu_calls += self.ingest_message_into_stream(&task.receiver_header_b, message)?;
        let ingest_ms = t_ingest.elapsed().as_secs_f64() * 1000.0;

        let t_decode = Instant::now();
        let suffix = format!("{}{}", task.task_rule_b, task.code_gen_prefix_b);
        let suffix_toks = self.tokenizer.encode(&suffix);
        let mut logits = self
            .model
            .prefill_gpu_state_slot(&mut self.stream_gpu, 0, &suffix_toks)
            .map_err(|e| anyhow::anyhow!("prefill_gpu_state_slot part_b synth suffix: {e}"))?;
        gpu_calls += 1;

        let mut gen_ids = Vec::with_capacity(max_new_tokens);
        let mut acc_text = String::new();
        let mut brace_depth: i32 = 1;
        for _ in 0..max_new_tokens {
            let mut best_id = 0u32;
            let mut best_val = f32::NEG_INFINITY;
            for (idx, &val) in logits.iter().enumerate() {
                if val > best_val {
                    best_val = val;
                    best_id = idx as u32;
                }
            }
            if best_id == 0 {
                break;
            }
            gen_ids.push(best_id);
            let piece = self.decode(&[best_id]);
            acc_text.push_str(&piece);
            for ch in piece.chars() {
                if ch == '{' {
                    brace_depth += 1;
                } else if ch == '}' {
                    brace_depth -= 1;
                }
            }
            if brace_depth <= 0
                || acc_text.contains("```")
                || acc_text.contains("\nUser:")
                || acc_text.contains("\nExample")
            {
                break;
            }
            if gen_ids.len() < max_new_tokens {
                logits = self
                    .model
                    .forward_last_logits_gpu_step(&mut self.stream_gpu, best_id)
                    .map_err(|e| anyhow::anyhow!("forward_last_logits_gpu_step part_b synth: {e}"))?;
                gpu_calls += 1;
            }
        }
        let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
        Ok(RsiSynthGeneration {
            raw_dsl_body: acc_text,
            generated_tokens: gen_ids.len(),
            ingest_ms,
            decode_ms,
            gpu_calls,
        })
    }
}

// ---------------------------------------------------------------------------
// Basis Construction & Stage B RGE-Adam Trainers (Part A & Part B)
// ---------------------------------------------------------------------------

fn build_shared_stage_b_basis<E: LatentRsiEngine + ?Sized>(
    engine: &E,
    forbidden_toks: &BTreeSet<u32>,
    target_embeds_normed: &[Vec<Vec<f32>>; K_THOUGHTS],
    mean_embed_norm: f32,
    anchor_base_override: Option<Vec<f32>>,
    slot_label_embeds: [Vec<Vec<f32>>; K_THOUGHTS],
) -> Result<SharedStageBBasis> {
    let c = engine.hidden_size();
    let v_size = engine.vocab_size();
    let sample_n = 256usize
        .min(v_size.saturating_sub(forbidden_toks.len()))
        .max(16);
    let step = (v_size / sample_n).max(1);
    let mut neutral_rows = Vec::with_capacity(sample_n);
    let mut mean_acc = vec![0.0_f64; c];
    let mut idx = 1usize;
    while neutral_rows.len() < sample_n && idx < v_size {
        let tid = idx as u32;
        if !forbidden_toks.contains(&tid) {
            let row = engine.embed_token_f32(tid)?;
            for j in 0..c {
                mean_acc[j] += row[j] as f64;
            }
            neutral_rows.push(row);
        }
        idx += step;
    }
    if neutral_rows.is_empty() {
        bail!("failed to sample neutral embeddings for Stage B basis");
    }
    let inv_n = 1.0 / (neutral_rows.len() as f64);
    let mean_embed: Vec<f32> = mean_acc.into_iter().map(|s| (s * inv_n) as f32).collect();
    let mean_embed_normed = rescale_to_norm_f32(&mean_embed, mean_embed_norm);

    let centered_neutral: Vec<Vec<f32>> = neutral_rows
        .iter()
        .map(|r| (0..c).map(|j| r[j] - mean_embed[j]).collect())
        .collect();
    let u_emb = fit_orthonormal_basis_f64(&centered_neutral, EMB_BASIS_DIM.min(c))?;

    let mut u_slot_vec = Vec::with_capacity(K_THOUGHTS);
    for a in 0..K_THOUGHTS {
        let rows = target_embeds_normed[a].clone();
        u_slot_vec.push(fit_orthonormal_basis_f64(&rows, rows.len().min(c))?);
    }
    let u_slot: [Vec<Vec<f32>>; K_THOUGHTS] = u_slot_vec.try_into().unwrap();

    Ok(SharedStageBBasis {
        hidden_size: c,
        mean_embed_norm,
        anchor_base: anchor_base_override.unwrap_or(mean_embed_normed),
        u_emb,
        extra_neutral_rows: centered_neutral,
        u_slot,
        slot_label_embeds,
    })
}

const FILLER_LOSS_WEIGHTS: [f64; 3] = [0.20, 0.35, 0.45];

struct PartAStageBSummary {
    params: SharedStageBParams,
    optimizer_updates: usize,
    selected_rehearsal_passes: usize,
    rehearsal_dev_val_scores: Vec<(usize, f64, [f64; 3])>,
    step_0_dev_val_loss: f64,
    best_dev_val_loss: f64,
    best_step: usize,
    best_dev_val_acc_by_filler: [f64; 3],
    train_wall_secs: f64,
    gpu_calls: usize,
}

#[allow(clippy::too_many_arguments)]
fn eval_part_a_stage_b_batch<E: LatentRsiEngine + ?Sized>(
    engine: &mut E,
    params: &SharedStageBParams,
    basis: &SharedStageBBasis,
    codec: &LowRankInt8Codec,
    episodes: &[TelepathyEpisodePublic],
    truths: &[TelepathyEpisodeTruth],
    stage_a_slots: &[[Vec<f32>; K_THOUGHTS]],
    indices: &[usize],
    candidate_token_ids: &[[u32; NUM_VALUES_PER_ATTR]; NUM_ATTRS],
) -> Result<(f64, [f64; 3], usize)> {
    let mut weighted_ce_sum = 0.0_f64;
    let mut correct = [0usize; 3];
    let mut total_gpu_calls = 0usize;
    let total_q = indices.len() * NUM_ATTRS;

    for &idx in indices {
        let (wire, _) = params.compose_compressed_wire(&stage_a_slots[idx], basis, codec)?;
        let decoded = codec.decode_wire_to_flat(&wire)?;
        let (seq, seq_len) = params.assemble_receiver_sequence_from_decoded(&decoded, basis)?;
        let out = engine.part_a_eval_receiver_multi_filler(
            &episodes[idx],
            ReceiverMessage::SoftEmbeddings {
                embeds_f32: &seq,
                seq_len,
            },
            candidate_token_ids,
        )?;
        total_gpu_calls += out.gpu_calls;
        for f_idx in 0..3 {
            let mut f_ce = 0.0_f64;
            for a in 0..NUM_ATTRS {
                let t_idx = truths[idx].attr_value_indices[a];
                f_ce += log_softmax_ce_slice(&out.logits[f_idx][a], t_idx);
                if argmax_slice(&out.logits[f_idx][a]) == t_idx {
                    correct[f_idx] += 1;
                }
            }
            weighted_ce_sum += FILLER_LOSS_WEIGHTS[f_idx] * (f_ce / (NUM_ATTRS as f64));
        }
    }
    let mean_loss = weighted_ce_sum / (indices.len().max(1) as f64);
    let accs = std::array::from_fn(|f| (correct[f] as f64) / (total_q.max(1) as f64));
    Ok((mean_loss, accs, total_gpu_calls))
}

#[allow(clippy::too_many_arguments)]
fn train_part_a_stage_b_compressed<E: LatentRsiEngine + ?Sized>(
    engine: &mut E,
    basis: &SharedStageBBasis,
    train_codec: &LowRankInt8Codec,
    dev_train_pub: &[TelepathyEpisodePublic],
    dev_train_truth: &[TelepathyEpisodeTruth],
    dev_train_slots_a: &[[Vec<f32>; K_THOUGHTS]],
    dev_val_pub: &[TelepathyEpisodePublic],
    dev_val_truth: &[TelepathyEpisodeTruth],
    dev_val_slots_a: &[[Vec<f32>; K_THOUGHTS]],
    candidate_token_ids: &[[u32; NUM_VALUES_PER_ATTR]; NUM_ATTRS],
    steps: usize,
    seed: u64,
    t_run_start: Instant,
    train_deadline_secs: f64,
) -> Result<PartAStageBSummary> {
    let t0 = Instant::now();
    let mut gpu_calls = 0usize;
    let val_indices: Vec<usize> = (0..dev_val_pub.len()).collect();

    // 1. Select consolidation rehearsal pass count R ∈ {1, 2, 3} strictly on DEV-val at step 0.
    let mut rehearsal_scores = Vec::new();
    let mut best_r = 2usize;
    let mut best_r_loss = f64::INFINITY;
    let mut best_r_accs = [0.0_f64; 3];
    for r in [1usize, 2, 3] {
        let p0 = SharedStageBParams::init_warm_start(basis, r);
        let (loss, accs, gc) = eval_part_a_stage_b_batch(
            engine,
            &p0,
            basis,
            train_codec,
            dev_val_pub,
            dev_val_truth,
            dev_val_slots_a,
            &val_indices,
            candidate_token_ids,
        )?;
        gpu_calls += gc;
        rehearsal_scores.push((r, loss, accs));
        if loss < best_r_loss {
            best_r_loss = loss;
            best_r = r;
            best_r_accs = accs;
        }
    }

    let mut params = SharedStageBParams::init_warm_start(basis, best_r);
    let mut best_params = params.clone();
    let step_0_dev_val_loss = best_r_loss;
    let mut best_dev_val_loss = best_r_loss;
    let mut best_dev_val_accs = best_r_accs;
    let mut best_step = 0usize;

    // 2. Antithetic 2-dir RGE-Adam (batch_size=1 -> 4 forward passes/step = 2x faster than Z4)
    //    directly through the 256 B INT8 wire codec so Stage B optimizes BOTH filler-survival & quantization!
    let p_dim = params.theta.len();
    let mut m_adam = vec![0.0_f64; p_dim];
    let mut v_adam = vec![0.0_f64; p_dim];
    let beta1 = 0.9_f64;
    let beta2 = 0.999_f64;
    let eps_adam = 1e-8_f64;
    let lr_init = 0.055_f64;
    let lr_min = 0.006_f64;
    let eps_spsa_init = 0.08_f64;
    let eps_spsa_min = 0.03_f64;
    let num_dirs = 2usize;
    let val_interval = (steps / 3).max(10);

    let mut rng = SplitMix64::new(seed ^ 0x5A5A_A10B_C20D_E30F);
    let mut completed_updates = 0usize;

    for step in 1..=steps {
        if t_run_start.elapsed().as_secs_f64() >= train_deadline_secs {
            break;
        }
        let frac = ((step - 1) as f64) / (steps.max(1) as f64);
        let cosine = 0.5 * (1.0 + (std::f64::consts::PI * frac).cos());
        let lr = lr_min + (lr_init - lr_min) * cosine;
        let eps_spsa = eps_spsa_min + (eps_spsa_init - eps_spsa_min) * cosine;
        let batch_idxs = [rng.next_usize(dev_train_pub.len())];

        let mut grad = vec![0.0_f64; p_dim];
        for _ in 0..num_dirs {
            let delta: Vec<f64> = (0..p_dim)
                .map(|_| if rng.next_u64() & 1 == 0 { 1.0 } else { -1.0 })
                .collect();
            let mut p_plus = params.clone();
            let mut p_minus = params.clone();
            for j in 0..p_dim {
                p_plus.theta[j] += eps_spsa * delta[j];
                p_minus.theta[j] -= eps_spsa * delta[j];
            }
            let (l_plus, _, gc1) = eval_part_a_stage_b_batch(
                engine,
                &p_plus,
                basis,
                train_codec,
                dev_train_pub,
                dev_train_truth,
                dev_train_slots_a,
                &batch_idxs,
                candidate_token_ids,
            )?;
            let (l_minus, _, gc2) = eval_part_a_stage_b_batch(
                engine,
                &p_minus,
                basis,
                train_codec,
                dev_train_pub,
                dev_train_truth,
                dev_train_slots_a,
                &batch_idxs,
                candidate_token_ids,
            )?;
            gpu_calls += gc1 + gc2;

            let dir_deriv = (l_plus - l_minus) / (2.0 * eps_spsa * (num_dirs as f64));
            if dir_deriv.is_finite() {
                for j in 0..p_dim {
                    grad[j] += dir_deriv * delta[j];
                }
            }
        }

        let g_norm = grad.iter().map(|&g| g * g).sum::<f64>().sqrt();
        if g_norm > 2.0 {
            let scale = 2.0 / g_norm;
            for g in &mut grad {
                *g *= scale;
            }
        }

        let t_f = step as f64;
        let b1_corr = 1.0 - beta1.powf(t_f);
        let b2_corr = 1.0 - beta2.powf(t_f);
        for j in 0..p_dim {
            m_adam[j] = beta1 * m_adam[j] + (1.0 - beta1) * grad[j];
            v_adam[j] = beta2 * v_adam[j] + (1.0 - beta2) * grad[j] * grad[j];
            let m_hat = m_adam[j] / b1_corr;
            let v_hat = v_adam[j] / b2_corr;
            params.theta[j] -= lr * m_hat / (v_hat.sqrt() + eps_adam);
            params.theta[j] = params.theta[j].clamp(-3.0, 3.0);
        }
        completed_updates = step;

        if step % val_interval == 0 || step == steps {
            let (val_loss, val_accs, gc) = eval_part_a_stage_b_batch(
                engine,
                &params,
                basis,
                train_codec,
                dev_val_pub,
                dev_val_truth,
                dev_val_slots_a,
                &val_indices,
                candidate_token_ids,
            )?;
            gpu_calls += gc;
            if val_loss < best_dev_val_loss {
                best_dev_val_loss = val_loss;
                best_dev_val_accs = val_accs;
                best_params = params.clone();
                best_step = step;
            }
            eprintln!(
                "[wave-z5][part-a] stage_b step={step}/{steps} elapsed={:.1}s val_ce={val_loss:.4} (best={best_dev_val_loss:.4}@step{best_step}) val_acc=[F0:{:.3}, F32:{:.3}, F128:{:.3}]",
                t_run_start.elapsed().as_secs_f64(),
                val_accs[0],
                val_accs[1],
                val_accs[2],
            );
        }
    }

    Ok(PartAStageBSummary {
        params: best_params,
        optimizer_updates: completed_updates,
        selected_rehearsal_passes: best_r,
        rehearsal_dev_val_scores: rehearsal_scores,
        step_0_dev_val_loss,
        best_dev_val_loss,
        best_step,
        best_dev_val_acc_by_filler: best_dev_val_accs,
        train_wall_secs: t0.elapsed().as_secs_f64(),
        gpu_calls,
    })
}

struct PartBStageBSummary {
    params: SharedStageBParams,
    optimizer_updates: usize,
    selected_rehearsal_passes: usize,
    rehearsal_dev_val_scores: Vec<(usize, f64, f64)>,
    step_0_dev_val_loss: f64,
    best_dev_val_loss: f64,
    best_step: usize,
    best_dev_val_param_acc: f64,
    train_wall_secs: f64,
    gpu_calls: usize,
}

#[allow(clippy::too_many_arguments)]
fn eval_part_b_stage_b_batch<E: LatentRsiEngine + ?Sized>(
    engine: &mut E,
    params: &SharedStageBParams,
    basis: &SharedStageBBasis,
    codec: &LowRankInt8Codec,
    tasks_pub: &[RsiTaskPublic],
    tasks_truth: &[RsiTaskTruth],
    stage_a_slots: &[[Vec<f32>; K_THOUGHTS]],
    indices: &[usize],
    candidate_token_ids: &[[u32; NUM_RSI_VALUES]; NUM_RSI_PARAMS],
) -> Result<(f64, f64, usize)> {
    let mut ce_sum = 0.0_f64;
    let mut correct = 0usize;
    let mut total_gpu_calls = 0usize;
    let total_q = indices.len() * NUM_RSI_PARAMS;

    for &idx in indices {
        let (wire, _) = params.compose_compressed_wire(&stage_a_slots[idx], basis, codec)?;
        let decoded = codec.decode_wire_to_flat(&wire)?;
        let (seq, seq_len) = params.assemble_receiver_sequence_from_decoded(&decoded, basis)?;
        let out = engine.part_b_eval_dev_prefix_logits(
            &tasks_pub[idx],
            ReceiverMessage::SoftEmbeddings {
                embeds_f32: &seq,
                seq_len,
            },
            tasks_truth[idx].param_values,
            candidate_token_ids,
        )?;
        total_gpu_calls += out.gpu_calls;
        for p in 0..NUM_RSI_PARAMS {
            let t_idx = tasks_truth[idx].param_indices[p];
            ce_sum += log_softmax_ce_slice(&out.logits[p], t_idx);
            if argmax_slice(&out.logits[p]) == t_idx {
                correct += 1;
            }
        }
    }
    let mean_ce = ce_sum / (total_q.max(1) as f64);
    let acc = (correct as f64) / (total_q.max(1) as f64);
    Ok((mean_ce, acc, total_gpu_calls))
}

#[allow(clippy::too_many_arguments)]
fn train_part_b_stage_b_compressed<E: LatentRsiEngine + ?Sized>(
    engine: &mut E,
    basis: &SharedStageBBasis,
    codec: &LowRankInt8Codec,
    dev_train_pub: &[RsiTaskPublic],
    dev_train_truth: &[RsiTaskTruth],
    dev_train_slots_a: &[[Vec<f32>; K_THOUGHTS]],
    dev_val_pub: &[RsiTaskPublic],
    dev_val_truth: &[RsiTaskTruth],
    dev_val_slots_a: &[[Vec<f32>; K_THOUGHTS]],
    candidate_token_ids: &[[u32; NUM_RSI_VALUES]; NUM_RSI_PARAMS],
    steps: usize,
    seed: u64,
    t_run_start: Instant,
    train_deadline_secs: f64,
) -> Result<PartBStageBSummary> {
    let t0 = Instant::now();
    let mut gpu_calls = 0usize;
    let val_indices: Vec<usize> = (0..dev_val_pub.len()).collect();

    let mut rehearsal_scores = Vec::new();
    let mut best_r = 2usize;
    let mut best_r_loss = f64::INFINITY;
    let mut best_r_acc = 0.0_f64;
    for r in [1usize, 2] {
        let p0 = SharedStageBParams::init_warm_start(basis, r);
        let (loss, acc, gc) = eval_part_b_stage_b_batch(
            engine,
            &p0,
            basis,
            codec,
            dev_val_pub,
            dev_val_truth,
            dev_val_slots_a,
            &val_indices,
            candidate_token_ids,
        )?;
        gpu_calls += gc;
        rehearsal_scores.push((r, loss, acc));
        if loss < best_r_loss {
            best_r_loss = loss;
            best_r = r;
            best_r_acc = acc;
        }
    }

    let mut params = SharedStageBParams::init_warm_start(basis, best_r);
    let mut best_params = params.clone();
    let step_0_dev_val_loss = best_r_loss;
    let mut best_dev_val_loss = best_r_loss;
    let mut best_dev_val_acc = best_r_acc;
    let mut best_step = 0usize;

    let p_dim = params.theta.len();
    let mut m_adam = vec![0.0_f64; p_dim];
    let mut v_adam = vec![0.0_f64; p_dim];
    let beta1 = 0.9_f64;
    let beta2 = 0.999_f64;
    let eps_adam = 1e-8_f64;
    let lr_init = 0.05_f64;
    let lr_min = 0.005_f64;
    let eps_spsa_init = 0.08_f64;
    let eps_spsa_min = 0.03_f64;
    let num_dirs = 2usize;
    let batch_size = 2usize.min(dev_train_pub.len());
    let val_interval = (steps / 4).max(10);

    let mut rng = SplitMix64::new(seed ^ 0x5A5B_F00D_CAFE_1234);
    let mut completed_updates = 0usize;

    for step in 1..=steps {
        if t_run_start.elapsed().as_secs_f64() >= train_deadline_secs {
            break;
        }
        let frac = ((step - 1) as f64) / (steps.max(1) as f64);
        let cosine = 0.5 * (1.0 + (std::f64::consts::PI * frac).cos());
        let lr = lr_min + (lr_init - lr_min) * cosine;
        let eps_spsa = eps_spsa_min + (eps_spsa_init - eps_spsa_min) * cosine;

        let mut batch_idxs = Vec::with_capacity(batch_size);
        for _ in 0..batch_size {
            batch_idxs.push(rng.next_usize(dev_train_pub.len()));
        }

        let mut grad = vec![0.0_f64; p_dim];
        for _ in 0..num_dirs {
            let delta: Vec<f64> = (0..p_dim)
                .map(|_| if rng.next_u64() & 1 == 0 { 1.0 } else { -1.0 })
                .collect();
            let mut p_plus = params.clone();
            let mut p_minus = params.clone();
            for j in 0..p_dim {
                p_plus.theta[j] += eps_spsa * delta[j];
                p_minus.theta[j] -= eps_spsa * delta[j];
            }
            let (l_plus, _, gc1) = eval_part_b_stage_b_batch(
                engine,
                &p_plus,
                basis,
                codec,
                dev_train_pub,
                dev_train_truth,
                dev_train_slots_a,
                &batch_idxs,
                candidate_token_ids,
            )?;
            let (l_minus, _, gc2) = eval_part_b_stage_b_batch(
                engine,
                &p_minus,
                basis,
                codec,
                dev_train_pub,
                dev_train_truth,
                dev_train_slots_a,
                &batch_idxs,
                candidate_token_ids,
            )?;
            gpu_calls += gc1 + gc2;

            let dir_deriv = (l_plus - l_minus) / (2.0 * eps_spsa * (num_dirs as f64));
            if dir_deriv.is_finite() {
                for j in 0..p_dim {
                    grad[j] += dir_deriv * delta[j];
                }
            }
        }

        let g_norm = grad.iter().map(|&g| g * g).sum::<f64>().sqrt();
        if g_norm > 2.0 {
            let scale = 2.0 / g_norm;
            for g in &mut grad {
                *g *= scale;
            }
        }

        let t_f = step as f64;
        let b1_corr = 1.0 - beta1.powf(t_f);
        let b2_corr = 1.0 - beta2.powf(t_f);
        for j in 0..p_dim {
            m_adam[j] = beta1 * m_adam[j] + (1.0 - beta1) * grad[j];
            v_adam[j] = beta2 * v_adam[j] + (1.0 - beta2) * grad[j] * grad[j];
            let m_hat = m_adam[j] / b1_corr;
            let v_hat = v_adam[j] / b2_corr;
            params.theta[j] -= lr * m_hat / (v_hat.sqrt() + eps_adam);
            params.theta[j] = params.theta[j].clamp(-3.0, 3.0);
        }
        completed_updates = step;

        if step % val_interval == 0 || step == steps {
            let (val_loss, val_acc, gc) = eval_part_b_stage_b_batch(
                engine,
                &params,
                basis,
                codec,
                dev_val_pub,
                dev_val_truth,
                dev_val_slots_a,
                &val_indices,
                candidate_token_ids,
            )?;
            gpu_calls += gc;
            if val_loss < best_dev_val_loss {
                best_dev_val_loss = val_loss;
                best_dev_val_acc = val_acc;
                best_params = params.clone();
                best_step = step;
            }
            eprintln!(
                "[wave-z5][part-b] stage_b step={step}/{steps} elapsed={:.1}s val_ce={val_loss:.4} (best={best_dev_val_loss:.4}@step{best_step}) val_param_acc={val_acc:.3}",
                t_run_start.elapsed().as_secs_f64(),
            );
        }
    }

    Ok(PartBStageBSummary {
        params: best_params,
        optimizer_updates: completed_updates,
        selected_rehearsal_passes: best_r,
        rehearsal_dev_val_scores: rehearsal_scores,
        step_0_dev_val_loss,
        best_dev_val_loss,
        best_step,
        best_dev_val_param_acc: best_dev_val_acc,
        train_wall_secs: t0.elapsed().as_secs_f64(),
        gpu_calls,
    })
}

// ---------------------------------------------------------------------------
// Held-Out Arm Evaluation Records & Exact Paired McNemar Helpers
// ---------------------------------------------------------------------------

enum OwnedArmMessage {
    None,
    Text(String),
    SoftEmbeddings(Vec<f32>, usize),
}

struct BuiltArmMessage {
    msg: OwnedArmMessage,
    comm_tokens: usize,
    wire_bytes: usize,
    compose_ms: f64,
    rel_l2_err: f64,
    sender_gpu_calls: usize,
}

fn paired_mcnemar_json(a: &[bool], b: &[bool], label: &str) -> Result<Value> {
    if a.len() != b.len() {
        bail!(
            "paired_mcnemar_json length mismatch for {label}: {} vs {}",
            a.len(),
            b.len()
        );
    }
    let mut gains = 0usize;
    let mut losses = 0usize;
    let mut a_pass = 0usize;
    let mut b_pass = 0usize;
    for (&xa, &xb) in a.iter().zip(b.iter()) {
        if xa {
            a_pass += 1;
        }
        if xb {
            b_pass += 1;
        }
        if xa && !xb {
            gains += 1;
        } else if !xa && xb {
            losses += 1;
        }
    }
    let m = paired_mcnemar_exact(gains, losses)?;
    let n = a.len().max(1) as f64;
    Ok(json!({
        "contrast": label,
        "n": a.len(),
        "arm_a_passed": a_pass,
        "arm_b_passed": b_pass,
        "arm_a_rate": (a_pass as f64) / n,
        "arm_b_rate": (b_pass as f64) / n,
        "delta_rate": ((a_pass as f64) - (b_pass as f64)) / n,
        "gains": m.gains,
        "losses": m.losses,
        "net_gains": m.net_gains,
        "total_discordant": m.total_discordant,
        "p_one_sided": m.p_one_sided,
        "p_two_sided": m.p_two_sided,
    }))
}

#[derive(Debug, Clone)]
struct PartAArmRecord {
    arm_name: String,
    optimizer_updates: usize,
    correct_orig: [Vec<bool>; 3],
    matched_cf: [Vec<bool>; 3],
    mean_ce_orig: [f64; 3],
    per_attr_acc: [[f64; NUM_ATTRS]; 3],
    total_comm_tokens: usize,
    total_wire_bytes: usize,
    mean_compose_ms: f64,
    mean_ingest_ms: f64,
    total_wall_secs: f64,
    gpu_calls: usize,
    quant_rel_l2_err: f64,
}

impl PartAArmRecord {
    fn acc(&self, f_idx: usize) -> f64 {
        let v = &self.correct_orig[f_idx];
        (v.iter().filter(|&&b| b).count() as f64) / (v.len().max(1) as f64)
    }

    fn passed(&self, f_idx: usize) -> usize {
        self.correct_orig[f_idx].iter().filter(|&&b| b).count()
    }

    fn cf_acc(&self, f_idx: usize) -> f64 {
        let v = &self.matched_cf[f_idx];
        (v.iter().filter(|&&b| b).count() as f64) / (v.len().max(1) as f64)
    }

    fn cf_matched(&self, f_idx: usize) -> usize {
        self.matched_cf[f_idx].iter().filter(|&&b| b).count()
    }

    fn mean_wire_bytes(&self, n_episodes: usize) -> f64 {
        (self.total_wire_bytes as f64) / (n_episodes.max(1) as f64)
    }

    fn to_json(&self, n_episodes: usize) -> Value {
        let total_queries = n_episodes * NUM_ATTRS;
        let mut by_filler = serde_json::Map::new();
        for (f_idx, &f_val) in FILLER_LEVELS.iter().enumerate() {
            let mut per_attr = serde_json::Map::new();
            for a in 0..NUM_ATTRS {
                per_attr.insert(ATTR_NAMES[a].to_string(), json!(self.per_attr_acc[f_idx][a]));
            }
            by_filler.insert(
                format!("F_{f_val}"),
                json!({
                    "filler_events": f_val,
                    "queries": total_queries,
                    "passed": self.passed(f_idx),
                    "accuracy": self.acc(f_idx),
                    "cf_matched": self.cf_matched(f_idx),
                    "cf_flip_rate": self.cf_acc(f_idx),
                    "mean_ce_loss": self.mean_ce_orig[f_idx],
                    "per_attribute_accuracy": per_attr,
                }),
            );
        }
        let mean_wb = self.mean_wire_bytes(n_episodes);
        json!({
            "arm": self.arm_name,
            "optimizer_updates": self.optimizer_updates,
            "total_comm_tokens": self.total_comm_tokens,
            "mean_comm_tokens_per_episode": (self.total_comm_tokens as f64) / (n_episodes.max(1) as f64),
            "total_wire_bytes": self.total_wire_bytes,
            "mean_wire_bytes_per_episode": mean_wb,
            "mean_compose_ms": self.mean_compose_ms,
            "mean_ingest_ms": self.mean_ingest_ms,
            "total_wall_secs": self.total_wall_secs,
            "gpu_calls": self.gpu_calls,
            "quant_rel_l2_err": self.quant_rel_l2_err,
            "by_filler": by_filler,
        })
    }

    fn pareto_entry(&self, n_episodes: usize, uncompressed_bytes: usize) -> Value {
        let wb = self.mean_wire_bytes(n_episodes);
        let acc_f0 = self.acc(0);
        let acc_f32 = self.acc(1);
        let acc_f128 = self.acc(2);
        let acc_mean = (acc_f0 + acc_f32 + acc_f128) / 3.0;
        let per_100b_f0 = if wb > 0.0 { acc_f0 / (wb / 100.0) } else { 0.0 };
        let per_100b_f128 = if wb > 0.0 {
            acc_f128 / (wb / 100.0)
        } else {
            0.0
        };
        let ratio = if wb > 0.0 {
            (uncompressed_bytes as f64) / wb
        } else {
            0.0
        };
        json!({
            "arm": self.arm_name,
            "optimizer_updates": self.optimizer_updates,
            "mean_wire_bytes": wb,
            "compression_ratio_vs_16384b": ratio,
            "acc_f0": acc_f0,
            "acc_f32": acc_f32,
            "acc_f128": acc_f128,
            "acc_mean": acc_mean,
            "acc_per_100_bytes_f0": per_100b_f0,
            "acc_per_100_bytes_f128": per_100b_f128,
            "mean_compose_ms": self.mean_compose_ms,
            "mean_ingest_ms": self.mean_ingest_ms,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn evaluate_part_a_arm<E, F>(
    engine: &mut E,
    arm_name: &str,
    optimizer_updates: usize,
    eval_pub: &[TelepathyEpisodePublic],
    eval_truth: &[TelepathyEpisodeTruth],
    eval_cf_partner: &[usize],
    candidate_token_ids: &[[u32; NUM_VALUES_PER_ATTR]; NUM_ATTRS],
    mut build_msg: F,
) -> Result<PartAArmRecord>
where
    E: LatentRsiEngine + ?Sized,
    F: FnMut(&mut E, usize) -> Result<BuiltArmMessage>,
{
    let t0 = Instant::now();
    let n = eval_pub.len();
    let total_q = n * NUM_ATTRS;
    let mut correct_orig: [Vec<bool>; 3] = std::array::from_fn(|_| Vec::with_capacity(total_q));
    let mut matched_cf: [Vec<bool>; 3] = std::array::from_fn(|_| Vec::with_capacity(total_q));
    let mut ce_sums = [0.0_f64; 3];
    let mut per_attr_correct = [[0usize; NUM_ATTRS]; 3];
    let mut total_comm_tokens = 0usize;
    let mut total_wire_bytes = 0usize;
    let mut compose_ms_sum = 0.0_f64;
    let mut ingest_ms_sum = 0.0_f64;
    let mut gpu_calls = 0usize;
    let mut rel_err_sum = 0.0_f64;

    for i in 0..n {
        let built = build_msg(engine, i)?;
        total_comm_tokens += built.comm_tokens;
        total_wire_bytes += built.wire_bytes;
        compose_ms_sum += built.compose_ms;
        rel_err_sum += built.rel_l2_err;
        gpu_calls += built.sender_gpu_calls;

        let msg_ref = match &built.msg {
            OwnedArmMessage::None => ReceiverMessage::None,
            OwnedArmMessage::Text(s) => ReceiverMessage::Text(s.as_str()),
            OwnedArmMessage::SoftEmbeddings(v, seq_len) => ReceiverMessage::SoftEmbeddings {
                embeds_f32: v.as_slice(),
                seq_len: *seq_len,
            },
        };
        let eval_out =
            engine.part_a_eval_receiver_multi_filler(&eval_pub[i], msg_ref, candidate_token_ids)?;
        ingest_ms_sum += eval_out.ingest_ms;
        gpu_calls += eval_out.gpu_calls;

        let cf_j = eval_cf_partner[i];
        for f_idx in 0..3 {
            for a in 0..NUM_ATTRS {
                let pred = argmax_slice(&eval_out.logits[f_idx][a]);
                let true_v = eval_truth[i].attr_value_indices[a];
                let cf_v = eval_truth[cf_j].attr_value_indices[a];
                let ok = pred == true_v;
                correct_orig[f_idx].push(ok);
                matched_cf[f_idx].push(pred == cf_v);
                if ok {
                    per_attr_correct[f_idx][a] += 1;
                }
                ce_sums[f_idx] += log_softmax_ce_slice(&eval_out.logits[f_idx][a], true_v);
            }
        }
    }

    let rec = PartAArmRecord {
        arm_name: arm_name.to_string(),
        optimizer_updates,
        correct_orig,
        matched_cf,
        mean_ce_orig: std::array::from_fn(|f| ce_sums[f] / (total_q.max(1) as f64)),
        per_attr_acc: std::array::from_fn(|f| {
            std::array::from_fn(|a| (per_attr_correct[f][a] as f64) / (n.max(1) as f64))
        }),
        total_comm_tokens,
        total_wire_bytes,
        mean_compose_ms: compose_ms_sum / (n.max(1) as f64),
        mean_ingest_ms: ingest_ms_sum / (n.max(1) as f64),
        total_wall_secs: t0.elapsed().as_secs_f64(),
        gpu_calls,
        quant_rel_l2_err: rel_err_sum / (n.max(1) as f64),
    };
    eprintln!(
        "[wave-z5][part-a] eval {arm_name}: wire={:.1}B acc=[F0:{:.3}, F32:{:.3}, F128:{:.3}] cf=[F0:{:.3}, F32:{:.3}, F128:{:.3}] wall={:.1}s",
        rec.mean_wire_bytes(n),
        rec.acc(0),
        rec.acc(1),
        rec.acc(2),
        rec.cf_acc(0),
        rec.cf_acc(1),
        rec.cf_acc(2),
        rec.total_wall_secs,
    );
    Ok(rec)
}

#[derive(Debug, Clone)]
struct PartBArmRecord {
    arm_name: String,
    optimizer_updates: usize,
    compiled_ok: Vec<bool>,
    exact_orig_passed: Vec<bool>,
    exact_cf_matched: Vec<bool>,
    test_cases_passed: usize,
    total_test_cases: usize,
    per_family_passed: BTreeMap<String, (usize, usize)>,
    total_comm_tokens: usize,
    total_wire_bytes: usize,
    total_generated_dsl_tokens: usize,
    mean_compose_ms: f64,
    mean_ingest_ms: f64,
    mean_decode_ms: f64,
    total_wall_secs: f64,
    gpu_calls: usize,
    quant_rel_l2_err: f64,
}

impl PartBArmRecord {
    fn exact_pass_count(&self) -> usize {
        self.exact_orig_passed.iter().filter(|&&b| b).count()
    }
    fn exact_pass_rate(&self) -> f64 {
        (self.exact_pass_count() as f64) / (self.exact_orig_passed.len().max(1) as f64)
    }
    fn cf_match_count(&self) -> usize {
        self.exact_cf_matched.iter().filter(|&&b| b).count()
    }
    fn cf_match_rate(&self) -> f64 {
        (self.cf_match_count() as f64) / (self.exact_cf_matched.len().max(1) as f64)
    }
    fn compile_count(&self) -> usize {
        self.compiled_ok.iter().filter(|&&b| b).count()
    }
    fn mean_end_to_end_ms(&self) -> f64 {
        self.mean_compose_ms + self.mean_ingest_ms + self.mean_decode_ms
    }

    fn to_json(&self) -> Value {
        let n = self.exact_orig_passed.len().max(1);
        let mut fam_map = serde_json::Map::new();
        for (k, &(p, tot)) in &self.per_family_passed {
            fam_map.insert(
                k.clone(),
                json!({
                    "passed": p,
                    "total": tot,
                    "pass_rate": (p as f64) / (tot.max(1) as f64),
                }),
            );
        }
        json!({
            "arm": self.arm_name,
            "optimizer_updates": self.optimizer_updates,
            "tasks_evaluated": self.exact_orig_passed.len(),
            "compiled_ok": self.compile_count(),
            "compile_rate": (self.compile_count() as f64) / (n as f64),
            "exact_all_tests_passed": self.exact_pass_count(),
            "exact_pass_rate": self.exact_pass_rate(),
            "test_cases_passed": self.test_cases_passed,
            "total_test_cases": self.total_test_cases,
            "test_case_pass_rate": (self.test_cases_passed as f64) / (self.total_test_cases.max(1) as f64),
            "cf_exact_all_tests_matched": self.cf_match_count(),
            "cf_exact_match_rate": self.cf_match_rate(),
            "per_family": fam_map,
            "total_comm_tokens": self.total_comm_tokens,
            "mean_comm_tokens_per_task": (self.total_comm_tokens as f64) / (n as f64),
            "total_wire_bytes": self.total_wire_bytes,
            "mean_wire_bytes_per_task": (self.total_wire_bytes as f64) / (n as f64),
            "mean_generated_dsl_tokens": (self.total_generated_dsl_tokens as f64) / (n as f64),
            "mean_compose_ms": self.mean_compose_ms,
            "mean_ingest_ms": self.mean_ingest_ms,
            "mean_decode_ms": self.mean_decode_ms,
            "mean_end_to_end_ms": self.mean_end_to_end_ms(),
            "total_wall_secs": self.total_wall_secs,
            "gpu_calls": self.gpu_calls,
            "quant_rel_l2_err": self.quant_rel_l2_err,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn evaluate_part_b_arm<E, F>(
    engine: &mut E,
    arm_name: &str,
    optimizer_updates: usize,
    eval_pub: &[RsiTaskPublic],
    eval_truth: &[RsiTaskTruth],
    eval_cf_partner: &[usize],
    dsl_max_tokens: usize,
    mut build_msg: F,
) -> Result<PartBArmRecord>
where
    E: LatentRsiEngine + ?Sized,
    F: FnMut(&mut E, usize) -> Result<BuiltArmMessage>,
{
    let t0 = Instant::now();
    let n = eval_pub.len();
    let mut compiled_ok = Vec::with_capacity(n);
    let mut exact_orig_passed = Vec::with_capacity(n);
    let mut exact_cf_matched = Vec::with_capacity(n);
    let mut test_cases_passed = 0usize;
    let mut total_test_cases = 0usize;
    let mut per_family_passed: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut total_comm_tokens = 0usize;
    let mut total_wire_bytes = 0usize;
    let mut total_generated_dsl_tokens = 0usize;
    let mut compose_ms_sum = 0.0_f64;
    let mut ingest_ms_sum = 0.0_f64;
    let mut decode_ms_sum = 0.0_f64;
    let mut gpu_calls = 0usize;
    let mut rel_err_sum = 0.0_f64;

    for i in 0..n {
        // 1. Freshly build Agent A's message (0 cross-arm memoization, 0 GT access!).
        let built = build_msg(engine, i)?;
        total_comm_tokens += built.comm_tokens;
        total_wire_bytes += built.wire_bytes;
        compose_ms_sum += built.compose_ms;
        rel_err_sum += built.rel_l2_err;
        gpu_calls += built.sender_gpu_calls;

        let msg_ref = match &built.msg {
            OwnedArmMessage::None => ReceiverMessage::None,
            OwnedArmMessage::Text(s) => ReceiverMessage::Text(s.as_str()),
            OwnedArmMessage::SoftEmbeddings(v, seq_len) => ReceiverMessage::SoftEmbeddings {
                embeds_f32: v.as_slice(),
                seq_len: *seq_len,
            },
        };

        // 2. Agent B autoregressively synthesizes raw pure-Rust DSL code (strictly from RsiTaskPublic!).
        let synth = engine.part_b_synthesize_dsl(&eval_pub[i], msg_ref, dsl_max_tokens)?;
        ingest_ms_sum += synth.ingest_ms;
        decode_ms_sum += synth.decode_ms;
        total_generated_dsl_tokens += synth.generated_tokens;
        gpu_calls += synth.gpu_calls;

        // 3. Strictly post-hoc compilation & sandboxed VM grading against hidden ground-truth tests!
        let dsl_src = extract_dsl_fn_source(&eval_pub[i].param_names, &synth.raw_dsl_body);
        let cf_j = eval_cf_partner[i];
        let cf_vals = eval_truth[cf_j].param_values;
        let tests = &eval_truth[i].hidden_tests;
        total_test_cases += tests.len();

        let (is_compiled, orig_all_ok, cf_all_ok, tc_ok) =
            match compile_dsl_to_bytecode(&dsl_src, &eval_pub[i].param_names, &eval_pub[i].task_id)
            {
                Ok(prog) => {
                    let mut orig_hits = 0usize;
                    let mut cf_hits = 0usize;
                    for &(args, expected_orig) in tests {
                        let expected_cf = eval_pub[i].family.eval_reference(cf_vals, args);
                        let vm_args = [SkillValue::Int(args[0]), SkillValue::Int(args[1])];
                        if let Ok((got, _)) = execute_bytecode(&prog, &vm_args, true) {
                            if got == expected_orig {
                                orig_hits += 1;
                            }
                            if got == expected_cf {
                                cf_hits += 1;
                            }
                        }
                    }
                    (
                        true,
                        orig_hits == tests.len(),
                        cf_hits == tests.len(),
                        orig_hits,
                    )
                }
                Err(_) => (false, false, false, 0),
            };

        compiled_ok.push(is_compiled);
        exact_orig_passed.push(orig_all_ok);
        exact_cf_matched.push(cf_all_ok);
        test_cases_passed += tc_ok;

        let fam_entry = per_family_passed
            .entry(eval_pub[i].family.as_str().to_string())
            .or_insert((0, 0));
        if orig_all_ok {
            fam_entry.0 += 1;
        }
        fam_entry.1 += 1;
    }

    let rec = PartBArmRecord {
        arm_name: arm_name.to_string(),
        optimizer_updates,
        compiled_ok,
        exact_orig_passed,
        exact_cf_matched,
        test_cases_passed,
        total_test_cases,
        per_family_passed,
        total_comm_tokens,
        total_wire_bytes,
        total_generated_dsl_tokens,
        mean_compose_ms: compose_ms_sum / (n.max(1) as f64),
        mean_ingest_ms: ingest_ms_sum / (n.max(1) as f64),
        mean_decode_ms: decode_ms_sum / (n.max(1) as f64),
        total_wall_secs: t0.elapsed().as_secs_f64(),
        gpu_calls,
        quant_rel_l2_err: rel_err_sum / (n.max(1) as f64),
    };
    eprintln!(
        "[wave-z5][part-b] eval {arm_name}: compile={}/{n} exact={}/{n} ({:.1}%) cf_match={}/{n} ({:.1}%) wire={:.1}B compose={:.1}ms decode={:.1}ms wall={:.1}s",
        rec.compile_count(),
        rec.exact_pass_count(),
        rec.exact_pass_rate() * 100.0,
        rec.cf_match_count(),
        rec.cf_match_rate() * 100.0,
        (rec.total_wire_bytes as f64) / (n.max(1) as f64),
        rec.mean_compose_ms,
        rec.mean_decode_ms,
        rec.total_wall_secs,
    );
    Ok(rec)
}

// ---------------------------------------------------------------------------
// Public Runner Entry Points
// ---------------------------------------------------------------------------

pub fn run_latent_rsi(cfg: &LatentRsiConfig) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    assert_writable_latent_rsi_dir(&cfg.run_root, "latent_rsi_root")?;

    #[cfg(feature = "cuda")]
    {
        let rwkv7_dir = cfg.rwkv7_dir.as_deref().ok_or_else(|| {
            anyhow::anyhow!(
                "--rwkv7-dir is required when running live Wave Z5 latent-rsi (never hardcoded)"
            )
        })?;
        let mut engine =
            LiveRwkv7LatentRsiEngine::load(rwkv7_dir, cfg.max_rwkv7_layers, cfg.require_cuda)?;
        run_latent_rsi_with_engine(cfg, &mut engine)
    }
    #[cfg(not(feature = "cuda"))]
    {
        bail!(
            "rsi-runner was built without `--features cuda`; build with `--features cuda` on gb10-node-1 to run live RWKV7-G1j-1.5B latent-rsi"
        );
    }
}

pub fn run_latent_rsi_with_engine<E: LatentRsiEngine + ?Sized>(
    cfg: &LatentRsiConfig,
    engine: &mut E,
) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    assert_writable_latent_rsi_dir(&cfg.run_root, "latent_rsi_root")?;
    let t_run_start = Instant::now();
    let hidden_size = engine.hidden_size();
    let mean_embed_norm = engine.mean_embedding_norm()?;

    // =========================================================================
    // PART A — 32x–128x Compressed Wire Codec (128 B / 256 B / 512 B) on Z4 Suite
    // =========================================================================
    let t_part_a_start = Instant::now();
    let splits_a = build_disjoint_telepathy_splits(
        cfg.seed,
        cfg.part_a_dev_train,
        cfg.part_a_dev_val,
        cfg.part_a_eval,
    )?;
    let cand_toks_a = resolve_part_a_candidate_tokens(engine)?;
    let mut target_embeds_a_vec: Vec<Vec<Vec<f32>>> = Vec::with_capacity(NUM_ATTRS);
    for a in 0..NUM_ATTRS {
        let mut v_embs = Vec::with_capacity(NUM_VALUES_PER_ATTR);
        for v in 0..NUM_VALUES_PER_ATTR {
            let raw = engine.embed_token_f32(cand_toks_a[a][v])?;
            v_embs.push(rescale_to_norm_f32(&raw, mean_embed_norm));
        }
        target_embeds_a_vec.push(v_embs);
    }
    let target_embeds_a: [Vec<Vec<f32>>; NUM_ATTRS] = target_embeds_a_vec.try_into().unwrap();

    // Extract DEV-only sender features (`eval_pub` strictly untouched until Stage A, U_r, & Stage B are frozen!)
    let mut pa_dev_train_feats = Vec::with_capacity(splits_a.dev_train_pub.len());
    for ep in &splits_a.dev_train_pub {
        let (f, _) = engine.part_a_extract_sender_feature(&ep.private_dossier_a)?;
        pa_dev_train_feats.push(f);
    }
    let mut pa_dev_val_feats = Vec::with_capacity(splits_a.dev_val_pub.len());
    for ep in &splits_a.dev_val_pub {
        let (f, _) = engine.part_a_extract_sender_feature(&ep.private_dossier_a)?;
        pa_dev_val_feats.push(f);
    }
    let pa_dev_train_labels: Vec<[usize; NUM_ATTRS]> = splits_a
        .dev_train_truth
        .iter()
        .map(|t| t.attr_value_indices)
        .collect();
    let pa_dev_val_labels: Vec<[usize; NUM_ATTRS]> = splits_a
        .dev_val_truth
        .iter()
        .map(|t| t.attr_value_indices)
        .collect();

    let t_sa = Instant::now();
    let stage_a_pa = fit_multi_slot_ridge(
        &pa_dev_train_feats,
        &pa_dev_train_labels,
        &pa_dev_val_feats,
        &pa_dev_val_labels,
        &target_embeds_a,
        mean_embed_norm,
    )?;
    let pa_stage_a_secs = t_sa.elapsed().as_secs_f64();

    let pa_dev_train_slots: Vec<[Vec<f32>; K_THOUGHTS]> = pa_dev_train_feats
        .iter()
        .map(|f| stage_a_pa.predict_slots_raw(f))
        .collect();
    let pa_dev_val_slots: Vec<[Vec<f32>; K_THOUGHTS]> = pa_dev_val_feats
        .iter()
        .map(|f| stage_a_pa.predict_slots_raw(f))
        .collect();

    let forbidden_a: BTreeSet<u32> = cand_toks_a.iter().flatten().copied().collect();
    let empty_labels: [Vec<Vec<f32>>; K_THOUGHTS] = std::array::from_fn(|_| Vec::new());
    let basis_a = build_shared_stage_b_basis(
        engine,
        &forbidden_a,
        &target_embeds_a,
        mean_embed_norm,
        None,
        empty_labels,
    )?;

    // Fit DEV-only shared low-rank orthonormal wire codecs for 128 B / 256 B / 512 B!
    let codec_128b = LowRankInt8Codec::fit_dev_basis(
        "int8_128b",
        CODEC_RANK_128B,
        &pa_dev_train_slots,
        &basis_a.u_emb,
        &basis_a.extra_neutral_rows,
        mean_embed_norm,
    )?;
    let codec_256b = LowRankInt8Codec::fit_dev_basis(
        "int8_256b",
        CODEC_RANK_256B,
        &pa_dev_train_slots,
        &basis_a.u_emb,
        &basis_a.extra_neutral_rows,
        mean_embed_norm,
    )?;
    let codec_512b = LowRankInt8Codec::fit_dev_basis(
        "int8_512b",
        CODEC_RANK_512B,
        &pa_dev_train_slots,
        &basis_a.u_emb,
        &basis_a.extra_neutral_rows,
        mean_embed_norm,
    )?;
    eprintln!(
        "[wave-z5][part-a] stage_a={pa_stage_a_secs:.1}s codecs=[{}B(r={}), {}B(r={}), {}B(r={})] ortho_err={:.2e}",
        codec_128b.exact_wire_bytes(),
        codec_128b.rank,
        codec_256b.exact_wire_bytes(),
        codec_256b.rank,
        codec_512b.exact_wire_bytes(),
        codec_512b.rank,
        codec_512b.ortho_max_err,
    );

    // Stage B live filler-survival training strictly through the 256 B INT8 wire codec!
    // Budget cap: leave >= 750s for Part A's 13 eval arms + full Part B!
    let pa_train_deadline = (cfg.gpu_wall_cap_secs - 740.0).clamp(90.0, 275.0);
    let stage_b_pa = train_part_a_stage_b_compressed(
        engine,
        &basis_a,
        &codec_256b,
        &splits_a.dev_train_pub,
        &splits_a.dev_train_truth,
        &pa_dev_train_slots,
        &splits_a.dev_val_pub,
        &splits_a.dev_val_truth,
        &pa_dev_val_slots,
        &cand_toks_a,
        cfg.part_a_stage_b_steps,
        cfg.seed,
        t_run_start,
        pa_train_deadline,
    )?;

    // Part A Held-Out 13-Arm Pareto Showdown (100% literal zero cross-arm memoization!).
    let arm_a_none = evaluate_part_a_arm(
        engine,
        "arm_a_none",
        0,
        &splits_a.eval_pub,
        &splits_a.eval_truth,
        &splits_a.eval_cf_partner,
        &cand_toks_a,
        |_eng, _i| {
            Ok(BuiltArmMessage {
                msg: OwnedArmMessage::None,
                comm_tokens: 0,
                wire_bytes: 0,
                compose_ms: 0.0,
                rel_l2_err: 0.0,
                sender_gpu_calls: 0,
            })
        },
    )?;

    let arm_a_placebo_compressed_256b = evaluate_part_a_arm(
        engine,
        "arm_a_placebo_compressed_256b",
        stage_b_pa.optimizer_updates,
        &splits_a.eval_pub,
        &splits_a.eval_truth,
        &splits_a.eval_cf_partner,
        &cand_toks_a,
        |_eng, i| {
            let t_c = Instant::now();
            let wire = codec_256b.make_random_placebo_wire(cfg.seed ^ 0x55AA, i);
            let wire_len = wire.len();
            let decoded = codec_256b.decode_wire_to_flat(&wire)?;
            let (seq, seq_len) = stage_b_pa
                .params
                .assemble_receiver_sequence_from_decoded(&decoded, &basis_a)?;
            Ok(BuiltArmMessage {
                msg: OwnedArmMessage::SoftEmbeddings(seq, seq_len),
                comm_tokens: 0,
                wire_bytes: wire_len,
                compose_ms: t_c.elapsed().as_secs_f64() * 1000.0,
                rel_l2_err: 0.0,
                sender_gpu_calls: 0,
            })
        },
    )?;

    let arm_a_text_equal_budget_4tok = evaluate_part_a_arm(
        engine,
        "arm_a_text_equal_budget_4tok",
        0,
        &splits_a.eval_pub,
        &splits_a.eval_truth,
        &splits_a.eval_cf_partner,
        &cand_toks_a,
        |eng, i| {
            let ep = &splits_a.eval_pub[i];
            let (msg, n_toks, gen_ms) = eng.part_a_generate_sender_text(
                &ep.private_dossier_a,
                &ep.mission_id,
                cfg.equal_text_max_tokens,
            )?;
            let n_bytes = msg.len();
            Ok(BuiltArmMessage {
                msg: OwnedArmMessage::Text(msg),
                comm_tokens: n_toks,
                wire_bytes: n_bytes,
                compose_ms: gen_ms,
                rel_l2_err: 0.0,
                sender_gpu_calls: n_toks.max(1),
            })
        },
    )?;

    let arm_a_text_unlimited_oracle = evaluate_part_a_arm(
        engine,
        "arm_a_text_unlimited_oracle",
        0,
        &splits_a.eval_pub,
        &splits_a.eval_truth,
        &splits_a.eval_cf_partner,
        &cand_toks_a,
        |eng, i| {
            let ep = &splits_a.eval_pub[i];
            let msg = format!("\n{}", ep.private_dossier_a);
            let n_toks = eng.tokenize(&msg).len();
            let n_bytes = msg.len();
            Ok(BuiltArmMessage {
                msg: OwnedArmMessage::Text(msg),
                comm_tokens: n_toks,
                wire_bytes: n_bytes,
                compose_ms: 0.0,
                rel_l2_err: 0.0,
                sender_gpu_calls: 0,
            })
        },
    )?;

    // Helper closure for Stage A compressed codec eval (fresh sender pass every arm!).
    let eval_stage_a_codec =
        |engine: &mut E, name: &str, codec: &LowRankInt8Codec| -> Result<PartAArmRecord> {
            evaluate_part_a_arm(
                engine,
                name,
                0,
                &splits_a.eval_pub,
                &splits_a.eval_truth,
                &splits_a.eval_cf_partner,
                &cand_toks_a,
                |eng, i| {
                    let (feat, sender_ms) =
                        eng.part_a_extract_sender_feature(&splits_a.eval_pub[i].private_dossier_a)?;
                    let t_c = Instant::now();
                    let slots = stage_a_pa.predict_slots_raw(&feat);
                    let (wire, rel_err) = codec.encode_slots_to_wire(&slots)?;
                    let wire_len = wire.len();
                    let decoded = codec.decode_wire_to_flat(&wire)?;
                    let compose_ms = sender_ms + t_c.elapsed().as_secs_f64() * 1000.0;
                    Ok(BuiltArmMessage {
                        msg: OwnedArmMessage::SoftEmbeddings(decoded, K_THOUGHTS),
                        comm_tokens: 0,
                        wire_bytes: wire_len,
                        compose_ms,
                        rel_l2_err: rel_err,
                        sender_gpu_calls: 1,
                    })
                },
            )
        };

    let arm_a_ridge_128b = eval_stage_a_codec(engine, "arm_a_ridge_128b", &codec_128b)?;
    let arm_a_ridge_256b = eval_stage_a_codec(engine, "arm_a_ridge_256b", &codec_256b)?;
    let arm_a_ridge_512b = eval_stage_a_codec(engine, "arm_a_ridge_512b", &codec_512b)?;

    let arm_a_ridge_16384b_z4 = evaluate_part_a_arm(
        engine,
        "arm_a_ridge_16384b_z4",
        0,
        &splits_a.eval_pub,
        &splits_a.eval_truth,
        &splits_a.eval_cf_partner,
        &cand_toks_a,
        |eng, i| {
            let (feat, sender_ms) =
                eng.part_a_extract_sender_feature(&splits_a.eval_pub[i].private_dossier_a)?;
            let t_c = Instant::now();
            let (wire, rel_err) = stage_a_pa.compose_bf16_wire(&feat)?;
            let wire_len = wire.len();
            let decoded = SoftThoughtPacket::decode_wire_bytes(&wire, K_THOUGHTS, hidden_size)?;
            let compose_ms = sender_ms + t_c.elapsed().as_secs_f64() * 1000.0;
            Ok(BuiltArmMessage {
                msg: OwnedArmMessage::SoftEmbeddings(decoded, K_THOUGHTS),
                comm_tokens: 0,
                wire_bytes: wire_len,
                compose_ms,
                rel_l2_err: rel_err,
                sender_gpu_calls: 1,
            })
        },
    )?;

    // Helper closure for Stage B compressed codec eval (fresh sender pass every arm!).
    let eval_stage_b_codec =
        |engine: &mut E, name: &str, codec: &LowRankInt8Codec, use_cf: bool| -> Result<PartAArmRecord> {
            evaluate_part_a_arm(
                engine,
                name,
                stage_b_pa.optimizer_updates,
                &splits_a.eval_pub,
                &splits_a.eval_truth,
                &splits_a.eval_cf_partner,
                &cand_toks_a,
                |eng, i| {
                    let src_idx = if use_cf { splits_a.eval_cf_partner[i] } else { i };
                    let (feat, sender_ms) = eng
                        .part_a_extract_sender_feature(&splits_a.eval_pub[src_idx].private_dossier_a)?;
                    let t_c = Instant::now();
                    let slots = stage_a_pa.predict_slots_raw(&feat);
                    let (wire, rel_err) = stage_b_pa
                        .params
                        .compose_compressed_wire(&slots, &basis_a, codec)?;
                    let wire_len = wire.len();
                    let decoded = codec.decode_wire_to_flat(&wire)?;
                    let (seq, seq_len) = stage_b_pa
                        .params
                        .assemble_receiver_sequence_from_decoded(&decoded, &basis_a)?;
                    let compose_ms = sender_ms + t_c.elapsed().as_secs_f64() * 1000.0;
                    Ok(BuiltArmMessage {
                        msg: OwnedArmMessage::SoftEmbeddings(seq, seq_len),
                        comm_tokens: 0,
                        wire_bytes: wire_len,
                        compose_ms,
                        rel_l2_err: rel_err,
                        sender_gpu_calls: 1,
                    })
                },
            )
        };

    let arm_a_trained_128b = eval_stage_b_codec(engine, "arm_a_trained_128b", &codec_128b, false)?;
    let arm_a_trained_256b = eval_stage_b_codec(engine, "arm_a_trained_256b", &codec_256b, false)?;
    let arm_a_trained_512b = eval_stage_b_codec(engine, "arm_a_trained_512b", &codec_512b, false)?;
    let arm_a_trained_256b_counterfactual =
        eval_stage_b_codec(engine, "arm_a_trained_256b_counterfactual", &codec_256b, true)?;

    let arm_a_trained_16384b_z4 = evaluate_part_a_arm(
        engine,
        "arm_a_trained_16384b_z4",
        stage_b_pa.optimizer_updates,
        &splits_a.eval_pub,
        &splits_a.eval_truth,
        &splits_a.eval_cf_partner,
        &cand_toks_a,
        |eng, i| {
            let (feat, sender_ms) =
                eng.part_a_extract_sender_feature(&splits_a.eval_pub[i].private_dossier_a)?;
            let t_c = Instant::now();
            let slots = stage_a_pa.predict_slots_raw(&feat);
            let (wire, rel_err) = stage_b_pa.params.compose_bf16_wire(&slots, &basis_a)?;
            let wire_len = wire.len();
            let decoded = SoftThoughtPacket::decode_wire_bytes(&wire, K_THOUGHTS, hidden_size)?;
            let (seq, seq_len) = stage_b_pa
                .params
                .assemble_receiver_sequence_from_decoded(&decoded, &basis_a)?;
            let compose_ms = sender_ms + t_c.elapsed().as_secs_f64() * 1000.0;
            Ok(BuiltArmMessage {
                msg: OwnedArmMessage::SoftEmbeddings(seq, seq_len),
                comm_tokens: 0,
                wire_bytes: wire_len,
                compose_ms,
                rel_l2_err: rel_err,
                sender_gpu_calls: 1,
            })
        },
    )?;

    let part_a_wall_secs = t_part_a_start.elapsed().as_secs_f64();

    // =========================================================================
    // PART B — Live Split-Spec Multi-Agent RSI Program-Synthesis Showdown
    // =========================================================================
    let t_part_b_start = Instant::now();
    let splits_b = build_disjoint_rsi_splits(
        cfg.seed ^ 0xB5B5_2026,
        cfg.part_b_dev_train,
        cfg.part_b_dev_val,
        cfg.part_b_eval,
    )?;
    let cand_toks_b = resolve_part_b_candidate_tokens(engine)?;
    let mut target_embeds_b_vec: Vec<Vec<Vec<f32>>> = Vec::with_capacity(NUM_RSI_PARAMS);
    for p in 0..NUM_RSI_PARAMS {
        let mut v_embs = Vec::with_capacity(NUM_RSI_VALUES);
        for v in 0..NUM_RSI_VALUES {
            let raw = engine.embed_token_f32(cand_toks_b[p][v])?;
            v_embs.push(rescale_to_norm_f32(&raw, mean_embed_norm));
        }
        target_embeds_b_vec.push(v_embs);
    }
    let target_embeds_b: [Vec<Vec<f32>>; NUM_RSI_PARAMS] = target_embeds_b_vec.try_into().unwrap();

    // Extract DEV-only Part B sender features (`splits_b.eval_pub` strictly untouched until frozen!)
    let mut pb_dev_train_feats = Vec::with_capacity(splits_b.dev_train_pub.len());
    for task in &splits_b.dev_train_pub {
        let (f, _) = engine.part_b_extract_sender_feature(&task.private_rule_spec_a)?;
        pb_dev_train_feats.push(f);
    }
    let mut pb_dev_val_feats = Vec::with_capacity(splits_b.dev_val_pub.len());
    for task in &splits_b.dev_val_pub {
        let (f, _) = engine.part_b_extract_sender_feature(&task.private_rule_spec_a)?;
        pb_dev_val_feats.push(f);
    }
    let pb_dev_train_labels: Vec<[usize; NUM_RSI_PARAMS]> = splits_b
        .dev_train_truth
        .iter()
        .map(|t| t.param_indices)
        .collect();
    let pb_dev_val_labels: Vec<[usize; NUM_RSI_PARAMS]> = splits_b
        .dev_val_truth
        .iter()
        .map(|t| t.param_indices)
        .collect();

    let t_sb_a = Instant::now();
    let stage_a_pb = fit_multi_slot_ridge(
        &pb_dev_train_feats,
        &pb_dev_train_labels,
        &pb_dev_val_feats,
        &pb_dev_val_labels,
        &target_embeds_b,
        mean_embed_norm,
    )?;
    let pb_stage_a_secs = t_sb_a.elapsed().as_secs_f64();

    let pb_dev_train_slots: Vec<[Vec<f32>; K_THOUGHTS]> = pb_dev_train_feats
        .iter()
        .map(|f| stage_a_pb.predict_slots_raw(f))
        .collect();
    let pb_dev_val_slots: Vec<[Vec<f32>; K_THOUGHTS]> = pb_dev_val_feats
        .iter()
        .map(|f| stage_a_pb.predict_slots_raw(f))
        .collect();

    // Fixed mission-agnostic wire protocol labels on the receiver (`0` extra wire bytes, shared identically
    // across `arm_rsi_compressed_latent_z5`, `arm_rsi_placebo_anchors`, and `arm_rsi_latent_counterfactual`!).
    let label_strs = [" rate =", ", fee =", ", cap =", ", div ="];
    let mut slot_label_embeds_vec: Vec<Vec<Vec<f32>>> = Vec::with_capacity(K_THOUGHTS);
    for lbl in &label_strs {
        let toks = engine.tokenize(lbl);
        let mut embs = Vec::with_capacity(toks.len());
        for tid in toks {
            embs.push(engine.embed_token_f32(tid)?);
        }
        slot_label_embeds_vec.push(embs);
    }
    let slot_label_embeds: [Vec<Vec<f32>>; K_THOUGHTS] = slot_label_embeds_vec.try_into().unwrap();
    let neutral_anchor_tok = engine.tokenize(".").first().copied().unwrap_or(1);
    let anchor_base_b =
        rescale_to_norm_f32(&engine.embed_token_f32(neutral_anchor_tok)?, mean_embed_norm);

    let forbidden_b: BTreeSet<u32> = cand_toks_b.iter().flatten().copied().collect();
    let basis_b = build_shared_stage_b_basis(
        engine,
        &forbidden_b,
        &target_embeds_b,
        mean_embed_norm,
        Some(anchor_base_b),
        slot_label_embeds,
    )?;

    // Fit DEV-only 256 B INT8 wire codec for Part B (`<= 512 B`, 64x smaller than BF16 Z4!).
    let codec_b_256b = LowRankInt8Codec::fit_dev_basis(
        "rsi_int8_256b",
        CODEC_RANK_256B,
        &pb_dev_train_slots,
        &basis_b.u_emb,
        &basis_b.extra_neutral_rows,
        mean_embed_norm,
    )?;

    // Train Part B Stage B anchors + soft-thought refinement directly on live DSL prefix CE loss!
    let pb_train_deadline = (cfg.gpu_wall_cap_secs - 170.0)
        .max(t_run_start.elapsed().as_secs_f64() + 15.0);
    let stage_b_pb = train_part_b_stage_b_compressed(
        engine,
        &basis_b,
        &codec_b_256b,
        &splits_b.dev_train_pub,
        &splits_b.dev_train_truth,
        &pb_dev_train_slots,
        &splits_b.dev_val_pub,
        &splits_b.dev_val_truth,
        &pb_dev_val_slots,
        &cand_toks_b,
        cfg.part_b_stage_b_steps,
        cfg.seed ^ 0xBEEF,
        t_run_start,
        pb_train_deadline,
    )?;

    // Part B Mandatory 7 Held-Out Arms on `N_eval = 32` (0 cross-arm memoization, 0 GT peeking!).
    let arm_rsi_solo_no_comm = evaluate_part_b_arm(
        engine,
        "arm_rsi_solo_no_comm",
        0,
        &splits_b.eval_pub,
        &splits_b.eval_truth,
        &splits_b.eval_cf_partner,
        cfg.part_b_dsl_max_tokens,
        |_eng, _i| {
            Ok(BuiltArmMessage {
                msg: OwnedArmMessage::None,
                comm_tokens: 0,
                wire_bytes: 0,
                compose_ms: 0.0,
                rel_l2_err: 0.0,
                sender_gpu_calls: 0,
            })
        },
    )?;

    let arm_rsi_placebo_anchors = evaluate_part_b_arm(
        engine,
        "arm_rsi_placebo_anchors",
        stage_b_pb.optimizer_updates,
        &splits_b.eval_pub,
        &splits_b.eval_truth,
        &splits_b.eval_cf_partner,
        cfg.part_b_dsl_max_tokens,
        |_eng, i| {
            let t_c = Instant::now();
            let wire = codec_b_256b.make_random_placebo_wire(cfg.seed ^ 0xA5A5, i);
            let wire_len = wire.len();
            let decoded = codec_b_256b.decode_wire_to_flat(&wire)?;
            let (seq, seq_len) = stage_b_pb
                .params
                .assemble_receiver_sequence_from_decoded(&decoded, &basis_b)?;
            Ok(BuiltArmMessage {
                msg: OwnedArmMessage::SoftEmbeddings(seq, seq_len),
                comm_tokens: 0,
                wire_bytes: wire_len,
                compose_ms: t_c.elapsed().as_secs_f64() * 1000.0,
                rel_l2_err: 0.0,
                sender_gpu_calls: 0,
            })
        },
    )?;

    let arm_rsi_text_4tok = evaluate_part_b_arm(
        engine,
        "arm_rsi_text_4tok",
        0,
        &splits_b.eval_pub,
        &splits_b.eval_truth,
        &splits_b.eval_cf_partner,
        cfg.part_b_dsl_max_tokens,
        |eng, i| {
            let (msg, n_toks, gen_ms) = eng.part_b_generate_sender_summary(
                &splits_b.eval_pub[i].private_rule_spec_a,
                cfg.equal_text_max_tokens,
            )?;
            let n_bytes = msg.len();
            Ok(BuiltArmMessage {
                msg: OwnedArmMessage::Text(msg),
                comm_tokens: n_toks,
                wire_bytes: n_bytes,
                compose_ms: gen_ms,
                rel_l2_err: 0.0,
                sender_gpu_calls: n_toks.max(1),
            })
        },
    )?;

    let arm_rsi_text_agent_summary_16tok = evaluate_part_b_arm(
        engine,
        "arm_rsi_text_agent_summary_16tok",
        0,
        &splits_b.eval_pub,
        &splits_b.eval_truth,
        &splits_b.eval_cf_partner,
        cfg.part_b_dsl_max_tokens,
        |eng, i| {
            let (msg, n_toks, gen_ms) = eng.part_b_generate_sender_summary(
                &splits_b.eval_pub[i].private_rule_spec_a,
                cfg.part_b_text_summary_tokens,
            )?;
            let n_bytes = msg.len();
            Ok(BuiltArmMessage {
                msg: OwnedArmMessage::Text(msg),
                comm_tokens: n_toks,
                wire_bytes: n_bytes,
                compose_ms: gen_ms,
                rel_l2_err: 0.0,
                sender_gpu_calls: n_toks.max(1),
            })
        },
    )?;

    let arm_rsi_compressed_latent_z5 = evaluate_part_b_arm(
        engine,
        "arm_rsi_compressed_latent_z5",
        stage_b_pb.optimizer_updates,
        &splits_b.eval_pub,
        &splits_b.eval_truth,
        &splits_b.eval_cf_partner,
        cfg.part_b_dsl_max_tokens,
        |eng, i| {
            let (feat, sender_ms) =
                eng.part_b_extract_sender_feature(&splits_b.eval_pub[i].private_rule_spec_a)?;
            let t_c = Instant::now();
            let slots = stage_a_pb.predict_slots_raw(&feat);
            let (wire, rel_err) = stage_b_pb
                .params
                .compose_compressed_wire(&slots, &basis_b, &codec_b_256b)?;
            let wire_len = wire.len();
            let decoded = codec_b_256b.decode_wire_to_flat(&wire)?;
            let (seq, seq_len) = stage_b_pb
                .params
                .assemble_receiver_sequence_from_decoded(&decoded, &basis_b)?;
            let compose_ms = sender_ms + t_c.elapsed().as_secs_f64() * 1000.0;
            Ok(BuiltArmMessage {
                msg: OwnedArmMessage::SoftEmbeddings(seq, seq_len),
                comm_tokens: 0,
                wire_bytes: wire_len,
                compose_ms,
                rel_l2_err: rel_err,
                sender_gpu_calls: 1,
            })
        },
    )?;

    let arm_rsi_latent_counterfactual = evaluate_part_b_arm(
        engine,
        "arm_rsi_latent_counterfactual",
        stage_b_pb.optimizer_updates,
        &splits_b.eval_pub,
        &splits_b.eval_truth,
        &splits_b.eval_cf_partner,
        cfg.part_b_dsl_max_tokens,
        |eng, i| {
            let cf_j = splits_b.eval_cf_partner[i];
            let (feat, sender_ms) =
                eng.part_b_extract_sender_feature(&splits_b.eval_pub[cf_j].private_rule_spec_a)?;
            let t_c = Instant::now();
            let slots = stage_a_pb.predict_slots_raw(&feat);
            let (wire, rel_err) = stage_b_pb
                .params
                .compose_compressed_wire(&slots, &basis_b, &codec_b_256b)?;
            let wire_len = wire.len();
            let decoded = codec_b_256b.decode_wire_to_flat(&wire)?;
            let (seq, seq_len) = stage_b_pb
                .params
                .assemble_receiver_sequence_from_decoded(&decoded, &basis_b)?;
            let compose_ms = sender_ms + t_c.elapsed().as_secs_f64() * 1000.0;
            Ok(BuiltArmMessage {
                msg: OwnedArmMessage::SoftEmbeddings(seq, seq_len),
                comm_tokens: 0,
                wire_bytes: wire_len,
                compose_ms,
                rel_l2_err: rel_err,
                sender_gpu_calls: 1,
            })
        },
    )?;

    let arm_rsi_oracle_full_text = evaluate_part_b_arm(
        engine,
        "arm_rsi_oracle_full_text",
        0,
        &splits_b.eval_pub,
        &splits_b.eval_truth,
        &splits_b.eval_cf_partner,
        cfg.part_b_dsl_max_tokens,
        |eng, i| {
            let msg = format!("\n{}", splits_b.eval_pub[i].private_rule_spec_a);
            let n_toks = eng.tokenize(&msg).len();
            let n_bytes = msg.len();
            Ok(BuiltArmMessage {
                msg: OwnedArmMessage::Text(msg),
                comm_tokens: n_toks,
                wire_bytes: n_bytes,
                compose_ms: 0.0,
                rel_l2_err: 0.0,
                sender_gpu_calls: 0,
            })
        },
    )?;

    let part_b_wall_secs = t_part_b_start.elapsed().as_secs_f64();
    let total_wall_secs = t_run_start.elapsed().as_secs_f64();

    // =========================================================================
    // Exact Paired McNemar Statistical Tests (Part A & Part B)
    // =========================================================================
    let mut part_a_mcnemar = serde_json::Map::new();
    for (f_idx, &f_val) in FILLER_LEVELS.iter().enumerate() {
        part_a_mcnemar.insert(
            format!("F_{f_val}"),
            json!({
                "trained_128b_vs_none": paired_mcnemar_json(&arm_a_trained_128b.correct_orig[f_idx], &arm_a_none.correct_orig[f_idx], "arm_a_trained_128b vs arm_a_none")?,
                "trained_128b_vs_placebo_256b": paired_mcnemar_json(&arm_a_trained_128b.correct_orig[f_idx], &arm_a_placebo_compressed_256b.correct_orig[f_idx], "arm_a_trained_128b vs arm_a_placebo_compressed_256b")?,
                "trained_128b_vs_text_4tok": paired_mcnemar_json(&arm_a_trained_128b.correct_orig[f_idx], &arm_a_text_equal_budget_4tok.correct_orig[f_idx], "arm_a_trained_128b vs arm_a_text_equal_budget_4tok")?,
                "trained_128b_vs_ridge_128b": paired_mcnemar_json(&arm_a_trained_128b.correct_orig[f_idx], &arm_a_ridge_128b.correct_orig[f_idx], "arm_a_trained_128b vs arm_a_ridge_128b")?,
                "trained_128b_vs_trained_16384b": paired_mcnemar_json(&arm_a_trained_128b.correct_orig[f_idx], &arm_a_trained_16384b_z4.correct_orig[f_idx], "arm_a_trained_128b vs arm_a_trained_16384b_z4")?,
                "trained_256b_vs_none": paired_mcnemar_json(&arm_a_trained_256b.correct_orig[f_idx], &arm_a_none.correct_orig[f_idx], "arm_a_trained_256b vs arm_a_none")?,
                "trained_256b_vs_placebo_256b": paired_mcnemar_json(&arm_a_trained_256b.correct_orig[f_idx], &arm_a_placebo_compressed_256b.correct_orig[f_idx], "arm_a_trained_256b vs arm_a_placebo_compressed_256b")?,
                "trained_256b_vs_text_4tok": paired_mcnemar_json(&arm_a_trained_256b.correct_orig[f_idx], &arm_a_text_equal_budget_4tok.correct_orig[f_idx], "arm_a_trained_256b vs arm_a_text_equal_budget_4tok")?,
                "trained_256b_vs_ridge_256b": paired_mcnemar_json(&arm_a_trained_256b.correct_orig[f_idx], &arm_a_ridge_256b.correct_orig[f_idx], "arm_a_trained_256b vs arm_a_ridge_256b")?,
                "trained_256b_vs_trained_16384b": paired_mcnemar_json(&arm_a_trained_256b.correct_orig[f_idx], &arm_a_trained_16384b_z4.correct_orig[f_idx], "arm_a_trained_256b vs arm_a_trained_16384b_z4")?,
                "trained_512b_vs_none": paired_mcnemar_json(&arm_a_trained_512b.correct_orig[f_idx], &arm_a_none.correct_orig[f_idx], "arm_a_trained_512b vs arm_a_none")?,
                "trained_512b_vs_placebo_256b": paired_mcnemar_json(&arm_a_trained_512b.correct_orig[f_idx], &arm_a_placebo_compressed_256b.correct_orig[f_idx], "arm_a_trained_512b vs arm_a_placebo_compressed_256b")?,
                "trained_512b_vs_text_4tok": paired_mcnemar_json(&arm_a_trained_512b.correct_orig[f_idx], &arm_a_text_equal_budget_4tok.correct_orig[f_idx], "arm_a_trained_512b vs arm_a_text_equal_budget_4tok")?,
                "trained_512b_vs_ridge_512b": paired_mcnemar_json(&arm_a_trained_512b.correct_orig[f_idx], &arm_a_ridge_512b.correct_orig[f_idx], "arm_a_trained_512b vs arm_a_ridge_512b")?,
                "trained_512b_vs_trained_16384b": paired_mcnemar_json(&arm_a_trained_512b.correct_orig[f_idx], &arm_a_trained_16384b_z4.correct_orig[f_idx], "arm_a_trained_512b vs arm_a_trained_16384b_z4")?,
                "trained_256b_cf_flip_vs_none": paired_mcnemar_json(&arm_a_trained_256b_counterfactual.matched_cf[f_idx], &arm_a_none.matched_cf[f_idx], "arm_a_trained_256b_counterfactual(cf_flip) vs arm_a_none(cf_rate)")?,
            }),
        );
    }

    let part_b_mcnemar = json!({
        "latent_z5_vs_solo_no_comm": paired_mcnemar_json(&arm_rsi_compressed_latent_z5.exact_orig_passed, &arm_rsi_solo_no_comm.exact_orig_passed, "arm_rsi_compressed_latent_z5 vs arm_rsi_solo_no_comm")?,
        "latent_z5_vs_placebo_anchors": paired_mcnemar_json(&arm_rsi_compressed_latent_z5.exact_orig_passed, &arm_rsi_placebo_anchors.exact_orig_passed, "arm_rsi_compressed_latent_z5 vs arm_rsi_placebo_anchors")?,
        "latent_z5_vs_text_4tok": paired_mcnemar_json(&arm_rsi_compressed_latent_z5.exact_orig_passed, &arm_rsi_text_4tok.exact_orig_passed, "arm_rsi_compressed_latent_z5 vs arm_rsi_text_4tok")?,
        "latent_z5_vs_text_16tok": paired_mcnemar_json(&arm_rsi_compressed_latent_z5.exact_orig_passed, &arm_rsi_text_agent_summary_16tok.exact_orig_passed, "arm_rsi_compressed_latent_z5 vs arm_rsi_text_agent_summary_16tok")?,
        "latent_z5_vs_oracle_full_text": paired_mcnemar_json(&arm_rsi_compressed_latent_z5.exact_orig_passed, &arm_rsi_oracle_full_text.exact_orig_passed, "arm_rsi_compressed_latent_z5 vs arm_rsi_oracle_full_text")?,
        "text_16tok_vs_solo_no_comm": paired_mcnemar_json(&arm_rsi_text_agent_summary_16tok.exact_orig_passed, &arm_rsi_solo_no_comm.exact_orig_passed, "arm_rsi_text_agent_summary_16tok vs arm_rsi_solo_no_comm")?,
        "latent_cf_match_vs_solo_cf_rate": paired_mcnemar_json(&arm_rsi_latent_counterfactual.exact_cf_matched, &arm_rsi_solo_no_comm.exact_cf_matched, "arm_rsi_latent_counterfactual(cf_exact) vs arm_rsi_solo_no_comm(cf_exact)")?,
        "latent_cf_match_vs_placebo_cf_rate": paired_mcnemar_json(&arm_rsi_latent_counterfactual.exact_cf_matched, &arm_rsi_placebo_anchors.exact_cf_matched, "arm_rsi_latent_counterfactual(cf_exact) vs arm_rsi_placebo_anchors(cf_exact)")?,
    });

    let n_eval_a = splits_a.eval_pub.len();
    let uncompressed_bytes = K_THOUGHTS * hidden_size * 2;
    let pareto_frontier = json!([
        arm_a_none.pareto_entry(n_eval_a, uncompressed_bytes),
        arm_a_text_equal_budget_4tok.pareto_entry(n_eval_a, uncompressed_bytes),
        arm_a_ridge_128b.pareto_entry(n_eval_a, uncompressed_bytes),
        arm_a_trained_128b.pareto_entry(n_eval_a, uncompressed_bytes),
        arm_a_text_unlimited_oracle.pareto_entry(n_eval_a, uncompressed_bytes),
        arm_a_placebo_compressed_256b.pareto_entry(n_eval_a, uncompressed_bytes),
        arm_a_ridge_256b.pareto_entry(n_eval_a, uncompressed_bytes),
        arm_a_trained_256b.pareto_entry(n_eval_a, uncompressed_bytes),
        arm_a_ridge_512b.pareto_entry(n_eval_a, uncompressed_bytes),
        arm_a_trained_512b.pareto_entry(n_eval_a, uncompressed_bytes),
        arm_a_ridge_16384b_z4.pareto_entry(n_eval_a, uncompressed_bytes),
        arm_a_trained_16384b_z4.pareto_entry(n_eval_a, uncompressed_bytes),
    ]);

    let compose_speedup_vs_text_16tok = if arm_rsi_compressed_latent_z5.mean_compose_ms > 1e-6 {
        arm_rsi_text_agent_summary_16tok.mean_compose_ms
            / arm_rsi_compressed_latent_z5.mean_compose_ms
    } else {
        0.0
    };
    let end_to_end_speedup_vs_text_16tok = if arm_rsi_compressed_latent_z5.mean_end_to_end_ms() > 1e-6
    {
        arm_rsi_text_agent_summary_16tok.mean_end_to_end_ms()
            / arm_rsi_compressed_latent_z5.mean_end_to_end_ms()
    } else {
        0.0
    };

    let total_gpu_calls = stage_b_pa.gpu_calls
        + arm_a_none.gpu_calls
        + arm_a_placebo_compressed_256b.gpu_calls
        + arm_a_text_equal_budget_4tok.gpu_calls
        + arm_a_text_unlimited_oracle.gpu_calls
        + arm_a_ridge_128b.gpu_calls
        + arm_a_ridge_256b.gpu_calls
        + arm_a_ridge_512b.gpu_calls
        + arm_a_ridge_16384b_z4.gpu_calls
        + arm_a_trained_128b.gpu_calls
        + arm_a_trained_256b.gpu_calls
        + arm_a_trained_512b.gpu_calls
        + arm_a_trained_256b_counterfactual.gpu_calls
        + arm_a_trained_16384b_z4.gpu_calls
        + stage_b_pb.gpu_calls
        + arm_rsi_solo_no_comm.gpu_calls
        + arm_rsi_placebo_anchors.gpu_calls
        + arm_rsi_text_4tok.gpu_calls
        + arm_rsi_text_agent_summary_16tok.gpu_calls
        + arm_rsi_compressed_latent_z5.gpu_calls
        + arm_rsi_latent_counterfactual.gpu_calls
        + arm_rsi_oracle_full_text.gpu_calls;

    let total_optimizer_updates = stage_b_pa.optimizer_updates + stage_b_pb.optimizer_updates;

    let report = sort_json_value(&json!({
        "format": LATENT_RSI_FORMAT,
        "status": "completed",
        "enabled": true,
        "governance": {
            "regime": "latent_telepathy",
            "alpha_spent": 0.0,
            "teacher_calls": 0,
            "part_a_stage_a_optimizer_updates": 0,
            "part_a_stage_b_optimizer_updates": stage_b_pa.optimizer_updates,
            "part_b_stage_a_optimizer_updates": 0,
            "part_b_stage_b_optimizer_updates": stage_b_pb.optimizer_updates,
            "total_optimizer_updates": total_optimizer_updates,
            "ground_truth_peeking": false,
            "cross_arm_memoization": false,
            "gpu_wall_cap_secs": cfg.gpu_wall_cap_secs,
            "within_gpu_wall_cap": total_wall_secs <= cfg.gpu_wall_cap_secs,
        },
        "runtime": {
            "backend": engine.backend_name(),
            "device": engine.device_name(),
            "model_label": engine.model_label(),
            "num_layers": engine.num_layers(),
            "hidden_size": hidden_size,
            "mean_embedding_norm": mean_embed_norm,
            "part_a_wall_secs": part_a_wall_secs,
            "part_b_wall_secs": part_b_wall_secs,
            "total_wall_secs": total_wall_secs,
            "total_gpu_calls": total_gpu_calls,
        },
        "part_a_compressed_wire_codec": {
            "split_integrity": {
                "seed": cfg.seed,
                "dev_train_episodes": splits_a.dev_train_pub.len(),
                "dev_val_episodes": splits_a.dev_val_pub.len(),
                "eval_episodes": n_eval_a,
                "eval_queries_per_filler_level": n_eval_a * NUM_ATTRS,
                "chance_accuracy": 1.0 / (NUM_VALUES_PER_ATTR as f64),
                "dev_eval_mission_overlap": 0,
                "dev_eval_signature_overlap": 0,
                "dev_eval_filler_depot_overlap": 0,
                "filler_target_word_leakage": splits_a.filler_target_word_leakage,
                "eval_cf_shared_attributes_max": 0,
                "eval_suite_sha256": splits_a.eval_suite_sha256,
            },
            "codec_specs": {
                "uncompressed_bf16_bytes": uncompressed_bytes,
                "codec_128b": {
                    "rank": codec_128b.rank,
                    "exact_wire_bytes": codec_128b.exact_wire_bytes(),
                    "compression_ratio": codec_128b.compression_ratio_vs_bf16(),
                    "ortho_max_err": codec_128b.ortho_max_err,
                },
                "codec_256b": {
                    "rank": codec_256b.rank,
                    "exact_wire_bytes": codec_256b.exact_wire_bytes(),
                    "compression_ratio": codec_256b.compression_ratio_vs_bf16(),
                    "ortho_max_err": codec_256b.ortho_max_err,
                },
                "codec_512b": {
                    "rank": codec_512b.rank,
                    "exact_wire_bytes": codec_512b.exact_wire_bytes(),
                    "compression_ratio": codec_512b.compression_ratio_vs_bf16(),
                    "ortho_max_err": codec_512b.ortho_max_err,
                },
            },
            "stage_a_fit": {
                "optimizer_updates": 0,
                "fit_wall_secs": pa_stage_a_secs,
                "selected_lambda_scale": stage_a_pa.selected_lambda_scale,
                "dev_val_cosine_top1_acc": stage_a_pa.dev_val_cosine_acc,
            },
            "stage_b_training": {
                "optimizer": "antithetic_rge_adam_2dir_compressed_256b_mixed_filler",
                "train_codec_bytes": codec_256b.exact_wire_bytes(),
                "trainable_params": stage_b_pa.params.theta.len(),
                "optimizer_updates": stage_b_pa.optimizer_updates,
                "selected_rehearsal_passes": stage_b_pa.selected_rehearsal_passes,
                "rehearsal_dev_val_sweep": stage_b_pa.rehearsal_dev_val_scores.iter().map(|(r, loss, accs)| json!({
                    "rehearsal_passes": r,
                    "dev_val_weighted_ce": loss,
                    "dev_val_acc_f0": accs[0],
                    "dev_val_acc_f32": accs[1],
                    "dev_val_acc_f128": accs[2],
                })).collect::<Vec<_>>(),
                "step_0_dev_val_weighted_ce": stage_b_pa.step_0_dev_val_loss,
                "best_dev_val_weighted_ce": stage_b_pa.best_dev_val_loss,
                "best_step": stage_b_pa.best_step,
                "best_dev_val_acc_f0": stage_b_pa.best_dev_val_acc_by_filler[0],
                "best_dev_val_acc_f32": stage_b_pa.best_dev_val_acc_by_filler[1],
                "best_dev_val_acc_f128": stage_b_pa.best_dev_val_acc_by_filler[2],
                "train_wall_secs": stage_b_pa.train_wall_secs,
                "gpu_calls": stage_b_pa.gpu_calls,
            },
            "arms": {
                "arm_a_none": arm_a_none.to_json(n_eval_a),
                "arm_a_placebo_compressed_256b": arm_a_placebo_compressed_256b.to_json(n_eval_a),
                "arm_a_text_equal_budget_4tok": arm_a_text_equal_budget_4tok.to_json(n_eval_a),
                "arm_a_text_unlimited_oracle": arm_a_text_unlimited_oracle.to_json(n_eval_a),
                "arm_a_ridge_128b": arm_a_ridge_128b.to_json(n_eval_a),
                "arm_a_ridge_256b": arm_a_ridge_256b.to_json(n_eval_a),
                "arm_a_ridge_512b": arm_a_ridge_512b.to_json(n_eval_a),
                "arm_a_ridge_16384b_z4": arm_a_ridge_16384b_z4.to_json(n_eval_a),
                "arm_a_trained_128b": arm_a_trained_128b.to_json(n_eval_a),
                "arm_a_trained_256b": arm_a_trained_256b.to_json(n_eval_a),
                "arm_a_trained_512b": arm_a_trained_512b.to_json(n_eval_a),
                "arm_a_trained_256b_counterfactual": arm_a_trained_256b_counterfactual.to_json(n_eval_a),
                "arm_a_trained_16384b_z4": arm_a_trained_16384b_z4.to_json(n_eval_a),
            },
            "pareto_frontier": pareto_frontier,
            "paired_mcnemar": part_a_mcnemar,
        },
        "part_b_split_spec_rsi_synthesis": {
            "split_integrity": {
                "dev_train_tasks": splits_b.dev_train_pub.len(),
                "dev_val_tasks": splits_b.dev_val_pub.len(),
                "eval_tasks": splits_b.eval_pub.len(),
                "dsl_families": RsiDslFamily::ALL.iter().map(|f| f.as_str()).collect::<Vec<_>>(),
                "hidden_tests_per_task": NUM_HIDDEN_TESTS_PER_TASK,
                "verified_reference_dsls": splits_b.verified_reference_dsls,
                "total_tasks": splits_b.total_tasks,
                "all_reference_dsls_verified": splits_b.verified_reference_dsls == splits_b.total_tasks,
                "dev_eval_param_tuple_overlap": 0,
                "dev_eval_policy_id_overlap": 0,
                "eval_cf_shared_params_max": 0,
                "eval_cf_min_differing_hidden_tests": splits_b.cf_min_differing_tests,
                "eval_suite_sha256": splits_b.eval_suite_sha256,
            },
            "codec_spec": {
                "rank": codec_b_256b.rank,
                "exact_wire_bytes": codec_b_256b.exact_wire_bytes(),
                "compression_ratio_vs_16384b": codec_b_256b.compression_ratio_vs_bf16(),
                "ortho_max_err": codec_b_256b.ortho_max_err,
            },
            "stage_a_fit": {
                "optimizer_updates": 0,
                "fit_wall_secs": pb_stage_a_secs,
                "selected_lambda_scale": stage_a_pb.selected_lambda_scale,
                "dev_val_cosine_top1_acc": stage_a_pb.dev_val_cosine_acc,
            },
            "stage_b_training": {
                "optimizer": "antithetic_rge_adam_2dir_rsi_dsl_prefix_ce",
                "trainable_params": stage_b_pb.params.theta.len(),
                "optimizer_updates": stage_b_pb.optimizer_updates,
                "selected_rehearsal_passes": stage_b_pb.selected_rehearsal_passes,
                "rehearsal_dev_val_sweep": stage_b_pb.rehearsal_dev_val_scores.iter().map(|(r, loss, acc)| json!({
                    "rehearsal_passes": r,
                    "dev_val_prefix_ce": loss,
                    "dev_val_param_acc": acc,
                })).collect::<Vec<_>>(),
                "step_0_dev_val_prefix_ce": stage_b_pb.step_0_dev_val_loss,
                "best_dev_val_prefix_ce": stage_b_pb.best_dev_val_loss,
                "best_step": stage_b_pb.best_step,
                "best_dev_val_param_acc": stage_b_pb.best_dev_val_param_acc,
                "train_wall_secs": stage_b_pb.train_wall_secs,
                "gpu_calls": stage_b_pb.gpu_calls,
            },
            "arms": {
                "arm_rsi_solo_no_comm": arm_rsi_solo_no_comm.to_json(),
                "arm_rsi_placebo_anchors": arm_rsi_placebo_anchors.to_json(),
                "arm_rsi_text_4tok": arm_rsi_text_4tok.to_json(),
                "arm_rsi_text_agent_summary_16tok": arm_rsi_text_agent_summary_16tok.to_json(),
                "arm_rsi_compressed_latent_z5": arm_rsi_compressed_latent_z5.to_json(),
                "arm_rsi_latent_counterfactual": arm_rsi_latent_counterfactual.to_json(),
                "arm_rsi_oracle_full_text": arm_rsi_oracle_full_text.to_json(),
            },
            "latency_and_bandwidth_comparison": {
                "latent_z5_wire_bytes": codec_b_256b.exact_wire_bytes(),
                "text_16tok_mean_wire_bytes": (arm_rsi_text_agent_summary_16tok.total_wire_bytes as f64) / (splits_b.eval_pub.len().max(1) as f64),
                "oracle_mean_wire_bytes": (arm_rsi_oracle_full_text.total_wire_bytes as f64) / (splits_b.eval_pub.len().max(1) as f64),
                "latent_z5_mean_compose_ms": arm_rsi_compressed_latent_z5.mean_compose_ms,
                "text_16tok_mean_compose_ms": arm_rsi_text_agent_summary_16tok.mean_compose_ms,
                "compose_speedup_vs_text_16tok": compose_speedup_vs_text_16tok,
                "latent_z5_mean_end_to_end_ms": arm_rsi_compressed_latent_z5.mean_end_to_end_ms(),
                "text_16tok_mean_end_to_end_ms": arm_rsi_text_agent_summary_16tok.mean_end_to_end_ms(),
                "end_to_end_speedup_vs_text_16tok": end_to_end_speedup_vs_text_16tok,
            },
            "paired_mcnemar": part_b_mcnemar,
        },
    }));

    assert_no_host_local_paths(&report)?;
    fs::create_dir_all(&cfg.run_root)?;
    let out_path = cfg.run_root.join(LATENT_RSI_RESULTS_FILE);
    fs::write(&out_path, serde_json::to_string_pretty(&report)? + "\n")?;
    Ok(report)
}

// ---------------------------------------------------------------------------
// Comprehensive Unit Tests (Default-Off, Firewall, 128/256/512B Codec,
// 144/144 VM-Verified Disjoint RSI Suite, Full Mock E2E Part A + Part B)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    struct SyntheticLatentRsiMockEngine {
        hidden_size: usize,
        vocab: BTreeMap<String, u32>,
        embed_table: Vec<Vec<f32>>,
        slow_decay_dir: Vec<f32>,
    }

    impl SyntheticLatentRsiMockEngine {
        fn new() -> Self {
            // Large enough (`C = 144`) so even `r = 127` (`512 B` exact wire codec!) works cleanly in tests!
            let hidden_size = 144usize;
            let vocab_size = 256usize;
            let mut vocab = BTreeMap::new();
            let mut rng = SplitMix64::new(0x5A50_DEAD_BEEF_1234);
            let mut embed_table: Vec<Vec<f32>> = (0..vocab_size)
                .map(|_| {
                    let v: Vec<f32> = (0..hidden_size)
                        .map(|_| (rng.next_f64_signed() as f32) * 0.25)
                        .collect();
                    rescale_to_norm_f32(&v, 2.0)
                })
                .collect();

            // Coords 0..32: Part A 4x8 attribute words.
            let mut next_id = 1u32;
            for a in 0..NUM_ATTRS {
                for v in 0..NUM_VALUES_PER_ATTR {
                    let key = format!(" {}", ATTR_VALUES[a][v]);
                    vocab.insert(key, next_id);
                    let mut row = vec![0.0_f32; hidden_size];
                    row[a * NUM_VALUES_PER_ATTR + v] = 2.0;
                    embed_table[next_id as usize] = row;
                    next_id += 1;
                }
            }
            // Coords 32..48: Part B 4x4 operational rule integer values.
            for p in 0..NUM_RSI_PARAMS {
                for v in 0..NUM_RSI_VALUES {
                    let key = format!(" {}", RSI_PARAM_VALUES[p][v]);
                    vocab.insert(key, next_id);
                    let mut row = vec![0.0_f32; hidden_size];
                    row[32 + p * NUM_RSI_VALUES + v] = 2.0;
                    embed_table[next_id as usize] = row;
                    next_id += 1;
                }
            }
            // Slow-decay direction in coord 50 (neutral manifold coords 48..144).
            let mut slow_decay_dir = vec![0.0_f32; hidden_size];
            slow_decay_dir[50] = 1.0;
            for tid in (next_id as usize)..vocab_size {
                let mut row = vec![0.0_f32; hidden_size];
                let slot = 48 + (tid % 96);
                row[slot] = 2.0;
                row[50] += if tid % 3 == 0 { 1.1 } else { -0.3 };
                embed_table[tid] = rescale_to_norm_f32(&row, 2.0);
            }

            Self {
                hidden_size,
                vocab,
                embed_table,
                slow_decay_dir,
            }
        }

        fn parse_part_a_dossier(dossier: &str) -> [Option<usize>; NUM_ATTRS] {
            std::array::from_fn(|a| {
                for (v, &word) in ATTR_VALUES[a].iter().enumerate() {
                    if dossier.contains(&format!(" {word}")) {
                        return Some(v);
                    }
                }
                None
            })
        }

        fn parse_part_b_spec(spec: &str) -> [Option<usize>; NUM_RSI_PARAMS] {
            std::array::from_fn(|p| {
                for (v, &num) in RSI_PARAM_VALUES[p].iter().enumerate() {
                    if spec.contains(&format!(" {num}."))
                        || spec.contains(&format!(" {num},"))
                        || spec.contains(&format!("= {num}"))
                        || spec.ends_with(&format!(" {num}"))
                    {
                        return Some(v);
                    }
                }
                None
            })
        }

        fn decode_part_b_from_message(&self, message: ReceiverMessage<'_>) -> [f32; 16] {
            let mut scores = [0.0_f32; 16];
            match message {
                ReceiverMessage::None => {}
                ReceiverMessage::Text(txt) => {
                    let parsed = Self::parse_part_b_spec(txt);
                    for p in 0..NUM_RSI_PARAMS {
                        if let Some(v) = parsed[p] {
                            scores[p * NUM_RSI_VALUES + v] += 5.0;
                        }
                    }
                }
                ReceiverMessage::SoftEmbeddings {
                    embeds_f32,
                    seq_len,
                } => {
                    let c = self.hidden_size;
                    for t in 0..seq_len {
                        let row = &embeds_f32[t * c..(t + 1) * c];
                        for idx in 0..16 {
                            scores[idx] += 1.6 * row[32 + idx];
                        }
                    }
                }
            }
            scores
        }
    }

    impl LatentRsiEngine for SyntheticLatentRsiMockEngine {
        fn backend_name(&self) -> &str {
            "synthetic_z5_compressed_latent_rsi_cpu_mock"
        }
        fn device_name(&self) -> &str {
            "cpu_unit_test"
        }
        fn model_label(&self) -> &str {
            "mock-rwkv7-z5"
        }
        fn num_layers(&self) -> usize {
            2
        }
        fn hidden_size(&self) -> usize {
            self.hidden_size
        }
        fn vocab_size(&self) -> usize {
            self.embed_table.len()
        }
        fn tokenize(&self, text: &str) -> Vec<u32> {
            if let Some(&id) = self.vocab.get(text) {
                return vec![id];
            }
            text.split_whitespace()
                .map(|w| {
                    let mut h = 0u32;
                    for b in w.bytes() {
                        h = h.wrapping_mul(31).wrapping_add(b as u32);
                    }
                    55 + (h % 180)
                })
                .collect()
        }
        fn decode(&self, ids: &[u32]) -> String {
            format!("tok_{}", ids.len())
        }
        fn embed_token_f32(&self, token_id: u32) -> Result<Vec<f32>> {
            Ok(self.embed_table[token_id as usize].clone())
        }
        fn mean_embedding_norm(&self) -> Result<f32> {
            Ok(2.0)
        }

        fn part_a_extract_sender_feature(
            &mut self,
            private_dossier_a: &str,
        ) -> Result<(Vec<f32>, f64)> {
            let mut feat = vec![0.0_f32; 2 * self.hidden_size];
            let vals = Self::parse_part_a_dossier(private_dossier_a);
            for a in 0..NUM_ATTRS {
                if let Some(v) = vals[a] {
                    feat[a * NUM_VALUES_PER_ATTR + v] = 3.0;
                    feat[self.hidden_size + a * NUM_VALUES_PER_ATTR + v] = 1.5;
                }
            }
            Ok((feat, 0.05))
        }

        fn part_a_generate_sender_text(
            &mut self,
            private_dossier_a: &str,
            _mission_id: &str,
            max_tokens: usize,
        ) -> Result<(String, usize, f64)> {
            let vals = Self::parse_part_a_dossier(private_dossier_a);
            let w0 = vals[0].map(|v| ATTR_VALUES[0][v]).unwrap_or("unknown");
            Ok((format!(" Sector: {w0},"), max_tokens.min(4), 0.12))
        }

        fn part_a_eval_receiver_multi_filler(
            &mut self,
            ep: &TelepathyEpisodePublic,
            message: ReceiverMessage<'_>,
            _candidate_token_ids: &[[u32; NUM_VALUES_PER_ATTR]; NUM_ATTRS],
        ) -> Result<MultiFillerEvalLogits> {
            let mut fast_mem = [0.0_f32; 32];
            let mut slow_mem = [0.0_f32; 32];
            match message {
                ReceiverMessage::None => {}
                ReceiverMessage::Text(text) => {
                    let vals = Self::parse_part_a_dossier(text);
                    let is_long = text.len() > 60;
                    for a in 0..NUM_ATTRS {
                        if let Some(v) = vals[a] {
                            fast_mem[a * NUM_VALUES_PER_ATTR + v] += 4.0;
                            if is_long {
                                slow_mem[a * NUM_VALUES_PER_ATTR + v] += 3.5;
                            }
                        }
                    }
                }
                ReceiverMessage::SoftEmbeddings {
                    embeds_f32,
                    seq_len,
                } => {
                    let c = self.hidden_size;
                    let mut prev_slow = 0.0_f32;
                    for t in 0..seq_len {
                        let row = &embeds_f32[t * c..(t + 1) * c];
                        let slow_dot: f32 = (0..c)
                            .map(|j| row[j] * self.slow_decay_dir[j])
                            .sum::<f32>()
                            .max(0.0);
                        let write_slow = (0.35 * slow_dot + 0.50 * prev_slow).min(2.5);
                        for idx in 0..32 {
                            fast_mem[idx] += 1.4 * row[idx];
                            slow_mem[idx] += write_slow * row[idx];
                        }
                        prev_slow = slow_dot;
                    }
                }
            }
            let mut rng = SplitMix64::new(
                ep.mission_id
                    .bytes()
                    .fold(0x1234_5678u64, |acc, b| acc.wrapping_mul(31).wrapping_add(b as u64)),
            );
            let decays_fast = [1.0_f32, 0.08, 0.01];
            let decays_slow = [1.0_f32, 0.85, 0.72];
            let mut logits = [[[0.0_f32; NUM_VALUES_PER_ATTR]; NUM_ATTRS]; 3];
            for f_idx in 0..3 {
                for a in 0..NUM_ATTRS {
                    for v in 0..NUM_VALUES_PER_ATTR {
                        let idx = a * NUM_VALUES_PER_ATTR + v;
                        let noise = (rng.next_f64_signed() as f32) * 0.35;
                        logits[f_idx][a][v] =
                            decays_fast[f_idx] * fast_mem[idx] + decays_slow[f_idx] * slow_mem[idx] + noise;
                    }
                }
            }
            Ok(MultiFillerEvalLogits {
                logits,
                ingest_ms: 0.1,
                total_eval_ms: 0.3,
                gpu_calls: 1,
            })
        }

        fn part_b_extract_sender_feature(
            &mut self,
            private_rule_spec_a: &str,
        ) -> Result<(Vec<f32>, f64)> {
            let mut feat = vec![0.0_f32; 2 * self.hidden_size];
            let vals = Self::parse_part_b_spec(private_rule_spec_a);
            for p in 0..NUM_RSI_PARAMS {
                if let Some(v) = vals[p] {
                    feat[32 + p * NUM_RSI_VALUES + v] = 3.0;
                    feat[self.hidden_size + 32 + p * NUM_RSI_VALUES + v] = 1.5;
                }
            }
            Ok((feat, 0.05))
        }

        fn part_b_generate_sender_summary(
            &mut self,
            private_rule_spec_a: &str,
            max_tokens: usize,
        ) -> Result<(String, usize, f64)> {
            let vals = Self::parse_part_b_spec(private_rule_spec_a);
            let r = vals[0].map(|v| RSI_PARAM_VALUES[0][v]).unwrap_or(3);
            let f = vals[1].map(|v| RSI_PARAM_VALUES[1][v]).unwrap_or(12);
            let c = vals[2].map(|v| RSI_PARAM_VALUES[2][v]).unwrap_or(50);
            let d = vals[3].map(|v| RSI_PARAM_VALUES[3][v]).unwrap_or(2);
            if max_tokens <= 4 {
                Ok((format!(" rate = {r},"), max_tokens, 0.12))
            } else {
                // Realistic 16-token summary capturing 3/4 or 4/4 values slower than latent.
                let msg = format!(" rate = {r}, fee = {f}, cap = {c}, div = {d}");
                Ok((msg, max_tokens.min(15), 0.35))
            }
        }

        fn part_b_eval_dev_prefix_logits(
            &mut self,
            task: &RsiTaskPublic,
            message: ReceiverMessage<'_>,
            _true_param_vals: [i64; NUM_RSI_PARAMS],
            _candidate_token_ids: &[[u32; NUM_RSI_VALUES]; NUM_RSI_PARAMS],
        ) -> Result<RsiPrefixEvalLogits> {
            let scores = self.decode_part_b_from_message(message);
            let mut rng = SplitMix64::new(
                task.task_id
                    .bytes()
                    .fold(0xBEEF_0001u64, |acc, b| acc.wrapping_mul(31).wrapping_add(b as u64)),
            );
            let mut logits = [[0.0_f32; NUM_RSI_VALUES]; NUM_RSI_PARAMS];
            for p in 0..NUM_RSI_PARAMS {
                for v in 0..NUM_RSI_VALUES {
                    let noise = (rng.next_f64_signed() as f32) * 0.3;
                    logits[p][v] = scores[p * NUM_RSI_VALUES + v] + noise;
                }
            }
            Ok(RsiPrefixEvalLogits {
                logits,
                gpu_calls: 1,
            })
        }

        fn part_b_synthesize_dsl(
            &mut self,
            task: &RsiTaskPublic,
            message: ReceiverMessage<'_>,
            _max_new_tokens: usize,
        ) -> Result<RsiSynthGeneration> {
            let scores = self.decode_part_b_from_message(message);
            let mut rng = SplitMix64::new(
                task.task_id
                    .bytes()
                    .fold(0xCAFE_0002u64, |acc, b| acc.wrapping_mul(31).wrapping_add(b as u64)),
            );
            let chosen: [i64; NUM_RSI_PARAMS] = std::array::from_fn(|p| {
                let mut best_v = 0usize;
                let mut best_s = f32::NEG_INFINITY;
                for v in 0..NUM_RSI_VALUES {
                    let s = scores[p * NUM_RSI_VALUES + v] + (rng.next_f64_signed() as f32) * 0.3;
                    if s > best_s {
                        best_s = s;
                        best_v = v;
                    }
                }
                RSI_PARAM_VALUES[p][best_v]
            });
            let full = task.family.reference_dsl(chosen);
            let body = full
                .split_once("{\n    ")
                .map(|(_, rest)| rest.to_string())
                .unwrap_or(full);
            Ok(RsiSynthGeneration {
                raw_dsl_body: body,
                generated_tokens: 48,
                ingest_ms: 0.1,
                decode_ms: 0.5,
                gpu_calls: 2,
            })
        }
    }

    #[test]
    fn test_default_off_and_dual_firewall() {
        let rep = disabled_report();
        assert_eq!(rep["status"], "disabled_default_off");
        assert_eq!(rep["enabled"], false);
        assert_eq!(rep["regime"], "latent_telepathy");
        assert_eq!(rep["alpha_spent"], 0.0);
        assert_eq!(rep["teacher_calls"], 0);
        assert_eq!(rep["optimizer_updates"], 0);
        assert_eq!(rep["gpu_calls"], 0);

        assert!(assert_writable_latent_rsi_dir(Path::new("runs/coord/r2"), "bad").is_err());
        assert!(assert_writable_latent_rsi_dir(Path::new("runs/wave-z5/unit-ok"), "ok").is_ok());
    }

    #[test]
    fn test_low_rank_int8_wire_codec_exact_bytes_and_orthonormality() {
        let mut rng = SplitMix64::new(0x5A51_2345);
        let c = 144usize;
        let mean_norm = 2.0_f32;
        let dev_slots: Vec<[Vec<f32>; K_THOUGHTS]> = (0..40)
            .map(|_| {
                std::array::from_fn(|_| {
                    let raw: Vec<f32> = (0..c).map(|_| rng.next_f64_signed() as f32).collect();
                    rescale_to_norm_f32(&raw, mean_norm)
                })
            })
            .collect();
        let extra: Vec<Vec<f32>> = (0..144)
            .map(|_| {
                let raw: Vec<f32> = (0..c).map(|_| rng.next_f64_signed() as f32).collect();
                rescale_to_norm_f32(&raw, mean_norm)
            })
            .collect();

        for (label, rank, expected_bytes) in [
            ("128b", CODEC_RANK_128B, 128usize),
            ("256b", CODEC_RANK_256B, 256usize),
            ("512b", CODEC_RANK_512B, 512usize),
        ] {
            let codec = LowRankInt8Codec::fit_dev_basis(
                label,
                rank,
                &dev_slots,
                &extra[..12],
                &extra[12..],
                mean_norm,
            )
            .unwrap();
            assert_eq!(codec.exact_wire_bytes(), expected_bytes);
            assert!(
                codec.ortho_max_err < 1e-4,
                "codec {label} basis not orthonormal: {}",
                codec.ortho_max_err
            );
            let (wire, rel_err) = codec.encode_slots_to_wire(&dev_slots[0]).unwrap();
            assert_eq!(wire.len(), expected_bytes);
            assert!(rel_err.is_finite());
            let decoded = codec.decode_wire_to_flat(&wire).unwrap();
            assert_eq!(decoded.len(), K_THOUGHTS * c);
            // Verify every decoded slot preserves native Layer-0 mean_embed_norm.
            for s in 0..K_THOUGHTS {
                let n = l2_norm_f32(&decoded[s * c..(s + 1) * c]);
                assert!(
                    (n - mean_norm).abs() < 1e-3,
                    "decoded slot {s} norm {n} != {mean_norm}"
                );
            }
        }
    }

    #[test]
    fn test_part_b_disjoint_rsi_suite_144_vm_verified_and_cf_distinct() {
        let splits = build_disjoint_rsi_splits(
            DEFAULT_LATENT_RSI_SEED ^ 0xB5B5_2026,
            DEFAULT_PART_B_DEV_TRAIN,
            DEFAULT_PART_B_DEV_VAL,
            DEFAULT_PART_B_EVAL,
        )
        .unwrap();
        assert_eq!(splits.dev_train_pub.len(), 96);
        assert_eq!(splits.dev_val_pub.len(), 16);
        assert_eq!(splits.eval_pub.len(), 32);
        assert_eq!(splits.verified_reference_dsls, 144);
        assert_eq!(splits.total_tasks, 144);
        assert!(
            splits.cf_min_differing_tests >= 3,
            "every CF pair should differ on >= 3/5 hidden tests, got {}",
            splits.cf_min_differing_tests
        );

        // Verify 0/4 shared params & same family on every eval counterfactual partner.
        for (i, &j) in splits.eval_cf_partner.iter().enumerate() {
            assert_ne!(i, j);
            assert_eq!(splits.eval_pub[i].family, splits.eval_pub[j].family);
            for p in 0..NUM_RSI_PARAMS {
                assert_ne!(
                    splits.eval_truth[i].param_indices[p],
                    splits.eval_truth[j].param_indices[p]
                );
            }
        }
    }

    #[test]
    fn test_end_to_end_wave_z5_part_a_and_part_b_on_cpu_mock() {
        let run_root = PathBuf::from(format!(
            "runs/wave-z5/unit-test-latent-rsi-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&run_root);

        let cfg = LatentRsiConfig {
            enabled: true,
            run_root: run_root.clone(),
            rwkv7_dir: None,
            max_rwkv7_layers: None,
            require_cuda: false,
            seed: DEFAULT_LATENT_RSI_SEED,
            part_a_dev_train: 64,
            part_a_dev_val: 16,
            part_a_eval: 32,
            part_a_stage_b_steps: 25,
            equal_text_max_tokens: 4,
            part_b_dev_train: 48,
            part_b_dev_val: 12,
            part_b_eval: 16,
            part_b_stage_b_steps: 20,
            part_b_text_summary_tokens: 16,
            part_b_dsl_max_tokens: 96,
            gpu_wall_cap_secs: 300.0,
        };
        let mut engine = SyntheticLatentRsiMockEngine::new();
        let report = run_latent_rsi_with_engine(&cfg, &mut engine).unwrap();
        assert_no_host_local_paths(&report).unwrap();

        assert_eq!(report["governance"]["regime"], "latent_telepathy");
        assert_eq!(report["governance"]["alpha_spent"], 0.0);
        assert_eq!(report["governance"]["teacher_calls"], 0);
        assert_eq!(report["governance"]["cross_arm_memoization"], false);
        assert_eq!(report["governance"]["ground_truth_peeking"], false);

        // Part A checks: exact 128/256/512 B wire sizes + strong trained 256B filler survival + placebo near chance!
        let pa = &report["part_a_compressed_wire_codec"];
        assert_eq!(pa["codec_specs"]["codec_128b"]["exact_wire_bytes"], 128);
        assert_eq!(pa["codec_specs"]["codec_256b"]["exact_wire_bytes"], 256);
        assert_eq!(pa["codec_specs"]["codec_512b"]["exact_wire_bytes"], 512);

        let pa_placebo_f128 = pa["arms"]["arm_a_placebo_compressed_256b"]["by_filler"]["F_128"]
            ["accuracy"]
            .as_f64()
            .unwrap();
        let pa_trained_256b_f0 = pa["arms"]["arm_a_trained_256b"]["by_filler"]["F_0"]["accuracy"]
            .as_f64()
            .unwrap();
        let pa_trained_256b_f128 =
            pa["arms"]["arm_a_trained_256b"]["by_filler"]["F_128"]["accuracy"]
                .as_f64()
                .unwrap();
        let pa_cf_256b_f128 = pa["arms"]["arm_a_trained_256b_counterfactual"]["by_filler"]
            ["F_128"]["cf_flip_rate"]
            .as_f64()
            .unwrap();
        assert!(pa_placebo_f128 < 0.30, "Part A placebo must stay near chance: {pa_placebo_f128}");
        assert!(pa_trained_256b_f0 > 0.85, "Part A trained 256B F0 too low: {pa_trained_256b_f0}");
        assert!(pa_trained_256b_f128 > 0.70, "Part A trained 256B F128 too low: {pa_trained_256b_f128}");
        assert!(pa_cf_256b_f128 > 0.60, "Part A trained 256B CF F128 too low: {pa_cf_256b_f128}");

        // Part B checks: live executable DSL synthesis beats solo & placebo & 4-tok text, and CF matches CF spec!
        let pb = &report["part_b_split_spec_rsi_synthesis"];
        assert_eq!(pb["split_integrity"]["all_reference_dsls_verified"], true);
        assert_eq!(pb["codec_spec"]["exact_wire_bytes"], 256);

        let pb_solo = pb["arms"]["arm_rsi_solo_no_comm"]["exact_pass_rate"]
            .as_f64()
            .unwrap();
        let pb_placebo = pb["arms"]["arm_rsi_placebo_anchors"]["exact_pass_rate"]
            .as_f64()
            .unwrap();
        let pb_text4 = pb["arms"]["arm_rsi_text_4tok"]["exact_pass_rate"]
            .as_f64()
            .unwrap();
        let pb_latent = pb["arms"]["arm_rsi_compressed_latent_z5"]["exact_pass_rate"]
            .as_f64()
            .unwrap();
        let pb_cf_match = pb["arms"]["arm_rsi_latent_counterfactual"]["cf_exact_match_rate"]
            .as_f64()
            .unwrap();
        let pb_oracle = pb["arms"]["arm_rsi_oracle_full_text"]["exact_pass_rate"]
            .as_f64()
            .unwrap();

        assert!(pb_solo < 0.15, "Part B solo should be near 0%: {pb_solo}");
        assert!(pb_placebo < 0.15, "Part B placebo should be near 0%: {pb_placebo}");
        assert!(pb_text4 < 0.25, "Part B text4 should be low: {pb_text4}");
        assert!(pb_latent > 0.85, "Part B compressed latent Z5 must solve DSL tasks: {pb_latent}");
        assert!(pb_cf_match > 0.85, "Part B CF swap must execute CF bytecode: {pb_cf_match}");
        assert!(pb_oracle > 0.85, "Part B oracle must solve DSL tasks: {pb_oracle}");

        let _ = fs::remove_dir_all(&run_root);
    }
}
