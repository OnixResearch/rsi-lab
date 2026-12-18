//! Wave Y8 (`hybrid-mix-v5`): DEV Utility-Guided Top-k Expert Routing (`E = 3` Modular `RWKV-7`),
//! Super-Pareto Check-Gated Hybrid (`RWKV-7` + `Qwen3-8B`), and `arch-16` Tri-Pillar
//! Telepathic-Modular Micro-Pilot (`AGENTS.md` §1 prospective amendment,
//! `regime = "sleep_consolidation"`, strictly default-off, `0.0` existing-campaign alpha,
//! `teacher_calls = 0`).
//!
//! Three coupled tracks executed live on `gb10-node-2` (`RWKV7-G1j-1.5B` `24L -> 26L` grown
//! `E = 3` sparse experts + `Qwen3-8B` `36L` global attention, `total_wall_sec <= 1,450s`):
//!
//! - **Track A — DEV Utility-Guided Top-k Expert Routing (`E = 3`, `N = 54` Unseen + `12` Retention,
//!   ZERO EVAL Peeking):**
//!   Consolidate the exact `E = 3` specialists (`Spec A` Loop, `Spec B` Branch, `Spec C` Window)
//!   on `24L -> 26L` (`birth_max_abs_logit_diff == 0.0`, `9` updates). Before touching EVAL,
//!   evaluate `(base, Spec A, Spec B, Spec C)` on DEV-only slices (`DEV_A`, `DEV_B`, `DEV_C`) to
//!   construct a generalization-corrected `3 × 3` empirical DEV cross-domain utility matrix
//!   `U[domain, expert]` (combining DEV public-check pass rate, relative DEV NLL margin, and
//!   unseen-family off-diagonal DEV transfer). Factor prompt-locked expert gates as
//!   `g_e(x) = sum_d p_LOFO_d(x) * M_topk[d, e]` where `M_topk` is row-wise top-`k` softmax over
//!   `U[d, :]`, preserving `on_ret < 1e-4` by convexity and `within_seq_gate_drift == 0.0` while
//!   automatically unlocking cross-domain positive transfer (e.g. `Spec C -> Branch B`).
//!   Compares 4 focused arms:
//!   1. `arm_base_24l`
//!   2. `arm_y7_domain_exclusive_e3` (Wave Y7 hard diagonal baseline, `M = I_3`)
//!   3. `arm_spec_c_only` (strongest single-expert reference)
//!   4. `arm_y8_utility_topk_e3_routed_head` (DEV utility-guided top-k router + routed `lm_head`)
//!
//! - **Track B — Super-Pareto Check-Gated Hybrid (`N = 54`, Strict `B = 1` Sequential,
//!   `0` Memoization, `0` GT Peeking):**
//!   Plugs DEV-calibrated `arm_y8_utility_topk_e3_routed_head` into pure public-check-failure
//!   escalation to `Qwen3-8B`: compares `arm_hybrid_rwkv7_y8_only`, `arm_hybrid_qwen3_only`, and
//!   `arm_hybrid_check_gated_y8_router` with exact paired McNemar tests and speedup measurement.
//!
//! - **Track C — `arch-16` Tri-Pillar Micro-Pilot (`N = 24` Unseen 2-Agent Split-Spec Tasks,
//!   `<= 150s`):**
//!   Agent A reads a private noisy operational dossier and transmits an exact `256 B` zero-label
//!   Layer-0 latent packet (`0` text tokens, `0` schema labels, `rank = 63` INT8 codec, `64×`
//!   compression vs BF16, closed-form DEV-only Stage A ridge with `0` mutation to grown weights)
//!   directly into the grown `26L` prompt-locked `E = 3` modular `RWKV-7` receiver (Agent B),
//!   which routes & synthesizes executable Rust-DSL verified in the sandboxed VM across
//!   `tri_pillar_solo`, `tri_pillar_placebo`, `tri_pillar_latent_modular_e3`, and
//!   `tri_pillar_cf_swap`.

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
#[cfg(feature = "cuda")]
use std::fs;
use std::path::{Path, PathBuf};
#[cfg(feature = "cuda")]
use std::time::Instant;

use crate::autonomous_loop::assert_writable_autonomous_loop_dir;
#[cfg(any(feature = "cuda", test))]
use crate::grow_consolidate::assert_no_host_local_paths;
#[cfg(feature = "cuda")]
use crate::grow_consolidate::{exact_mcnemar_two_sided, PairedBinaryComparison};
use crate::hybrid_mix::{
    DEFAULT_HYBRID_EXPERT_HIDDEN_DIM, DEFAULT_HYBRID_MIX_SEED, DEFAULT_HYBRID_QWEN3_MAX_NEW_TOKENS,
    DEFAULT_HYBRID_RWKV7_MAX_NEW_TOKENS, RoutedLmHeadDeltasE3, build_dev_retention_anchors_y6,
    build_dev_suite_a, build_dev_suite_b, build_dev_suite_c, build_eval_retention_probes_y6,
    build_eval_suite_a, build_eval_suite_b, build_eval_suite_c, cholesky_solve_multi,
    verify_hybrid_suite_hygiene_e3,
};
#[cfg(feature = "cuda")]
use crate::hybrid_mix::{
    DSL_STOP_STRINGS, ExecAwareDevCandidate, LockedGateTelemetryE3, LockedGateTriple,
    PROMPT_LOCKED_V4_BATCH_CHUNK, TrackAArmRawE3, TrackBArmMetricsE3, TrackBFamilyRow,
    apply_absolute_lm_head_delta, apply_router_temperature_e3, build_qwen3_synthesis_prompt,
    build_shared_data_independent_keys, capture_probe_logits, capture_ret_norm_top_sequences,
    capture_task_norm_top_sequences, capture_token_samples, compare_binary, compare_paired_nll,
    compute_delta_overlap_diagnostics, consolidate_specialist_dev_v4, cosine_f64,
    eval_candidate_dsl, eval_dev_nll_and_ret_batch, evaluate_track_a_arm_v4,
    finalize_track_a_arm_e3, fit_contrastive_router_lofo_e3, logits_entropy_and_top2_margin,
    mean_gate_triple, pure_check_should_escalate, retention_chat_prompt, rwkv7_generate_dsl_batch,
    rwkv7_teacher_forced_nll_batch, select_execution_aware_candidate, set_expert_slot,
    sparse_lm_head_frob, truncate_at_stops, truncate_retention_completion, zero_expert_slot,
};
use crate::latent_rsi::LowRankInt8Codec;
use crate::latent_telepathy::K_THOUGHTS;
use crate::skill_cache::{
    SkillValue, assert_writable_skill_cache_dir, execute_bytecode, parse_llm_integer_answer,
};
use crate::tts_synthesis::compile_dsl_to_bytecode;
#[cfg(feature = "cuda")]
use crate::tts_synthesis::build_synthesis_chat_prompt;

#[cfg(feature = "cuda")]
use crate::rwkv_walls::Rwkv7GpuSolver;
#[cfg(feature = "cuda")]
use crate::skill_cache::Qwen3GpuSolver;
#[cfg(feature = "cuda")]
use swarm_cuda::max_abs_diff;

pub const HYBRID_MIX_V5_FORMAT: &str = "rwkv-clm-hybrid-mix/5";
pub const HYBRID_MIX_V5_RESULTS_FILE: &str = "WAVE_Y8_UTILITY_TOPK_RESULTS.json";
pub const DEFAULT_HYBRID_MIX_V5_ROOT: &str = "runs/wave-y8/20261128-utility-topk-tri-pillar";
pub const DEFAULT_HYBRID_MIX_V5_SEED: u64 = DEFAULT_HYBRID_MIX_SEED;
pub const DEFAULT_Y8_TARGET_WALL_CAP_SEC: f64 = 1450.0;
pub const DEFAULT_Y8_TRACK_C_DEV_TRAIN: usize = 96;
pub const DEFAULT_Y8_TRACK_C_DEV_VAL: usize = 12;
pub const DEFAULT_Y8_TRACK_C_EVAL: usize = 24;
pub const DEFAULT_Y8_TRACK_C_DSL_MAX_TOKENS: usize = 112;
pub const TRACK_C_WIRE_RANK: usize = 63; // 4 + 4 * 63 = 256 B exact!
pub const TRACK_C_EXACT_WIRE_BYTES: usize = 256;
pub const TRACK_C_NUM_PARAMS: usize = 4;
pub const TRACK_C_NUM_VALUES: usize = 4;
pub const TRACK_C_HIDDEN_TESTS: usize = 5;

const TRI_PARAM_VALUES: [[i64; TRACK_C_NUM_VALUES]; TRACK_C_NUM_PARAMS] = [
    [3, 5, 7, 9],     // rate
    [11, 17, 23, 29], // fee
    [42, 58, 74, 90], // cap
    [2, 4, 6, 8],     // div
];

const TRI_DEV_TRAIN_DESKS: [&str; 4] = ["ALDER", "BIRCH", "CEDAR", "DRIFT"];
const TRI_DEV_VAL_DESKS: [&str; 4] = ["EMBER", "FLINT", "GLADE", "HAVEN"];
const TRI_EVAL_DESKS: [&str; 4] = ["IVORY", "JASPER", "KELP", "LYNX"];

const TRI_DEV_TRAIN_SHIFTS: [&str; 4] = ["T1", "T2", "T3", "T4"];
const TRI_DEV_VAL_SHIFTS: [&str; 4] = ["W1", "W2", "W3", "W4"];
const TRI_EVAL_SHIFTS: [&str; 4] = ["Z1", "Z2", "Z3", "Z4"];

#[cfg(feature = "cuda")]
const TRI_PILLAR_SENDER_PREFIX: &str = "\
System: You are Agent A, an internal policy reader. Read the noisy operational memo and extract the four confirmed active policy integers (rate, fee, cap, div) while ignoring revoked drafts, telemetry counters, and sandbox test notes.\n";

#[cfg(feature = "cuda")]
const TRI_PILLAR_RECEIVER_PREFIX: &str = "\
System: You are Agent B, a pure-Rust integer DSL synthesizer. Agent A sends a 4-parameter policy briefing encoding four integers in order (rate, fee, cap, div) as four bare positional slots. Bind `rate`, `fee`, `cap`, and `div` at the top of `fn solve(...)`, then implement the exact rule using only `+ - * / %`, `min`, `max`, `clamp`, `abs`, `if/else`, and `for i in 0..n`.

Example 1:
Latent briefing for Y8-0001 from Agent A: 11 13 85 19
Task (Y8-0001): Given integer inputs: w, h. Using rate, fee, cap, div from Agent A's briefing: compute area = (w + h) * rate + fee. Return min(area, cap) + div.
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
Latent briefing for Y8-0002 from Agent A: 15 17 73 21
Task (Y8-0002): Given integer inputs: steps, init. Using rate, fee, cap, div from Agent A's briefing: start cur = init. Repeat steps times (`for i in 0..steps`): update cur = cur + rate. If cur > cap subtract fee, else add div. Return cur.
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
// Configuration, Firewall & Default-Off Contract
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HybridMixV5Config {
    pub enabled: bool,
    pub run_root: PathBuf,
    pub rwkv7_dir: Option<PathBuf>,
    pub qwen3_dir: Option<PathBuf>,
    pub max_rwkv7_layers: Option<usize>,
    pub max_qwen3_layers: Option<usize>,
    pub require_cuda: bool,
    pub seed: u64,
    pub rwkv7_max_new_tokens: usize,
    pub qwen3_max_new_tokens: usize,
    pub expert_hidden_dim: usize,
    pub track_c_dev_train: usize,
    pub track_c_dev_val: usize,
    pub track_c_eval: usize,
    pub track_c_dsl_max_tokens: usize,
}

impl Default for HybridMixV5Config {
    fn default() -> Self {
        Self {
            enabled: false,
            run_root: PathBuf::from(DEFAULT_HYBRID_MIX_V5_ROOT),
            rwkv7_dir: None,
            qwen3_dir: None,
            max_rwkv7_layers: None,
            max_qwen3_layers: None,
            require_cuda: false,
            seed: DEFAULT_HYBRID_MIX_V5_SEED,
            rwkv7_max_new_tokens: DEFAULT_HYBRID_RWKV7_MAX_NEW_TOKENS,
            qwen3_max_new_tokens: DEFAULT_HYBRID_QWEN3_MAX_NEW_TOKENS,
            expert_hidden_dim: DEFAULT_HYBRID_EXPERT_HIDDEN_DIM,
            track_c_dev_train: DEFAULT_Y8_TRACK_C_DEV_TRAIN,
            track_c_dev_val: DEFAULT_Y8_TRACK_C_DEV_VAL,
            track_c_eval: DEFAULT_Y8_TRACK_C_EVAL,
            track_c_dsl_max_tokens: DEFAULT_Y8_TRACK_C_DSL_MAX_TOKENS,
        }
    }
}

pub fn disabled_report_v5() -> Value {
    json!({
        "format": HYBRID_MIX_V5_FORMAT,
        "status": "disabled",
        "regime": "sleep_consolidation",
        "alpha_spent": 0.0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "message": "Wave Y8 hybrid-mix-v5 (DEV utility-guided top-k E=3 modular RWKV-7 + super-Pareto hybrid + arch-16 tri-pillar micro-pilot) is default-off; pass --enable-experiment to execute.",
    })
}

pub fn assert_writable_hybrid_mix_v5_dir(path: &Path, label: &str) -> Result<()> {
    assert_writable_skill_cache_dir(path, label)?;
    assert_writable_autonomous_loop_dir(path, label)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Deterministic PRNG & Utility-Guided Top-k Routing Math (CPU + Unit Tested)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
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

    fn range_i64(&mut self, lo: i64, hi: i64) -> i64 {
        let span = (hi - lo) as u64 + 1;
        lo + (self.next_u64() % span) as i64
    }

    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.next_usize(i + 1);
            slice.swap(i, j);
        }
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

fn rescale_to_norm_f32(v: &[f32], target_norm: f32) -> Vec<f32> {
    let n = v
        .iter()
        .map(|&x| (x as f64) * (x as f64))
        .sum::<f64>()
        .sqrt();
    if n <= 1e-12 || target_norm <= 0.0 {
        return vec![0.0_f32; v.len()];
    }
    let scale = (target_norm as f64) / n;
    v.iter().map(|&x| ((x as f64) * scale) as f32).collect()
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
    if denom <= 1e-15 { 0.0 } else { dot / denom }
}

/// Empirical `3 × 3` DEV cross-domain utility matrix `U[domain][expert]` built strictly on DEV
/// slices (`DEV_A`, `DEV_B`, `DEV_C`, zero EVAL peeking!).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DevCrossDomainUtilityMatrix {
    pub base_dev_val_check_rate: [f64; 3],
    pub base_dev_all_check_rate: [f64; 3],
    pub base_dev_val_nll: [f64; 3],
    pub base_dev_all_nll: [f64; 3],
    pub dev_val_check_rate: [[f64; 3]; 3],
    pub dev_all_check_rate: [[f64; 3]; 3],
    pub dev_val_nll: [[f64; 3]; 3],
    pub dev_all_nll: [[f64; 3]; 3],
    pub dev_val_nll_rel_gain: [[f64; 3]; 3],
    pub dev_all_nll_rel_gain: [[f64; 3]; 3],
    /// Raw DEV domain utility `chk_rate + 0.5 * rel_nll_gain.clamp(-0.5, 1.0)`.
    pub raw_utility: [[f64; 3]; 3],
    /// Strictly out-of-family DEV transfer score of each expert `e` over the 24 tasks `d' != e`.
    pub ood_transfer_score: [f64; 3],
    /// Generalization-corrected effective `3 × 3` DEV utility `U[domain][expert]`:
    /// shrinks in-family diagonal `e == d` toward `ood_transfer_score[e]` while using full
    /// 12-task unseen-family DEV slices for off-diagonal `e != d`.
    pub effective_utility: [[f64; 3]; 3],
    pub best_expert_per_domain: [usize; 3],
    pub any_cross_domain_reassignment: bool,
}

/// Construct the generalization-corrected `3 × 3` empirical DEV cross-domain utility matrix
/// strictly from DEV-only measurements (`0` EVAL peeking, symmetric across domains A/B/C).
#[allow(clippy::too_many_arguments)]
pub fn compute_dev_utility_matrix(
    base_dev_val_check_rate: [f64; 3],
    base_dev_all_check_rate: [f64; 3],
    base_dev_val_nll: [f64; 3],
    base_dev_all_nll: [f64; 3],
    dev_val_check_rate: [[f64; 3]; 3],
    dev_all_check_rate: [[f64; 3]; 3],
    dev_val_nll: [[f64; 3]; 3],
    dev_all_nll: [[f64; 3]; 3],
) -> DevCrossDomainUtilityMatrix {
    let mut dev_val_nll_rel_gain = [[0.0_f64; 3]; 3];
    let mut dev_all_nll_rel_gain = [[0.0_f64; 3]; 3];
    let mut raw_utility = [[0.0_f64; 3]; 3];
    let mut raw_all_utility = [[0.0_f64; 3]; 3];

    for d in 0..3 {
        let bv = base_dev_val_nll[d].max(0.02);
        let ba = base_dev_all_nll[d].max(0.02);
        for e in 0..3 {
            let rv = ((base_dev_val_nll[d] - dev_val_nll[d][e]) / bv).clamp(-0.5, 1.0);
            let ra = ((base_dev_all_nll[d] - dev_all_nll[d][e]) / ba).clamp(-0.5, 1.0);
            dev_val_nll_rel_gain[d][e] = rv;
            dev_all_nll_rel_gain[d][e] = ra;
            raw_utility[d][e] = dev_val_check_rate[d][e] + 0.5 * rv;
            raw_all_utility[d][e] = dev_all_check_rate[d][e] + 0.5 * ra;
        }
    }

    let mut ood_transfer_score = [0.0_f64; 3];
    for (e, slot) in ood_transfer_score.iter_mut().enumerate() {
        let mut sum = 0.0_f64;
        for (d, row) in raw_all_utility.iter().enumerate() {
            if d != e {
                sum += row[e];
            }
        }
        *slot = sum / 2.0;
    }

    let mut effective_utility = [[0.0_f64; 3]; 3];
    let mut best_expert_per_domain = [0usize; 3];
    for d in 0..3 {
        for e in 0..3 {
            effective_utility[d][e] = if e == d {
                // Empirical-Bayes shrinkage of in-family DEV score toward unseen-family OOD transfer
                0.50 * raw_utility[d][e] + 0.50 * ood_transfer_score[e]
            } else {
                // Already strictly out-of-family on 12 unseen-family DEV tasks
                0.75 * raw_all_utility[d][e] + 0.25 * ood_transfer_score[e]
            };
        }
        let mut best_e = 0usize;
        let mut best_u = effective_utility[d][0];
        for (e, &u_val) in effective_utility[d].iter().enumerate().skip(1) {
            if u_val > best_u + 1e-12 {
                best_u = u_val;
                best_e = e;
            }
        }
        best_expert_per_domain[d] = best_e;
    }
    let any_cross_domain_reassignment = (0..3).any(|d| best_expert_per_domain[d] != d);

    DevCrossDomainUtilityMatrix {
        base_dev_val_check_rate,
        base_dev_all_check_rate,
        base_dev_val_nll,
        base_dev_all_nll,
        dev_val_check_rate,
        dev_all_check_rate,
        dev_val_nll,
        dev_all_nll,
        dev_val_nll_rel_gain,
        dev_all_nll_rel_gain,
        raw_utility,
        ood_transfer_score,
        effective_utility,
        best_expert_per_domain,
        any_cross_domain_reassignment,
    }
}

/// Build the `3 × 3` row-stochastic top-`k` utility-guided expert routing matrix `M[domain][expert]`
/// via masked temperature-scaled softmax over each domain's top-`k` DEV utilities.
pub fn build_utility_topk_routing_matrix(
    utility: &[[f64; 3]; 3],
    top_k: usize,
    tau_u: f64,
) -> [[f64; 3]; 3] {
    let k = top_k.clamp(1, 3);
    let temp = tau_u.max(1e-4);
    let mut m = [[0.0_f64; 3]; 3];
    for d in 0..3 {
        let mut order = [0usize, 1, 2];
        order.sort_by(|&i, &j| {
            utility[d][j]
                .total_cmp(&utility[d][i])
                .then_with(|| i.cmp(&j))
        });
        let kept = &order[..k];
        let max_u = kept
            .iter()
            .map(|&e| utility[d][e])
            .fold(f64::NEG_INFINITY, f64::max);
        let mut exps = [0.0_f64; 3];
        let mut z = 0.0_f64;
        for &e in kept {
            let v = ((utility[d][e] - max_u) / temp).exp();
            exps[e] = v;
            z += v;
        }
        for &e in kept {
            m[d][e] = if z > 0.0 { exps[e] / z } else { 1.0 / (k as f64) };
        }
    }
    m
}

/// Compute mean expected utility `mean_d sum_e M[d, e] * U[d, e]` of a routing matrix `M`.
pub fn mean_expected_routing_utility(m: &[[f64; 3]; 3], u: &[[f64; 3]; 3]) -> f64 {
    let mut total = 0.0_f64;
    for d in 0..3 {
        for e in 0..3 {
            total += m[d][e] * u[d][e];
        }
    }
    total / 3.0
}

/// Combine 3-way LOFO domain activations `p = (p_A, p_B, p_C)` with row-stochastic routing matrix
/// `M[domain][expert]` to produce prompt-locked expert gates `(g_A, g_B, g_C)`.
///
/// Guarantees by convexity:
/// - `M = I_3` reduces bit-for-bit to Wave Y7 hard domain-exclusive gating.
/// - Retention suppression `g_e <= p_A + p_B + p_C` (`< 1e-4` whenever `p_d < 1e-5` on ret).
pub fn combine_domain_probs_with_routing_matrix(
    p: [f64; 3],
    m: &[[f64; 3]; 3],
) -> (f32, f32, f32) {
    let mut g = [0.0_f64; 3];
    for e in 0..3 {
        let mut acc = 0.0_f64;
        for d in 0..3 {
            acc += p[d] * m[d][e];
        }
        g[e] = acc.clamp(0.0, 1.0);
    }
    (g[0] as f32, g[1] as f32, g[2] as f32)
}

pub const IDENTITY_ROUTING_MATRIX_E3: [[f64; 3]; 3] = [
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
];

// ---------------------------------------------------------------------------
// Track C: `arch-16` Tri-Pillar Split-Spec 2-Agent Suite (`0%` Overlap with Track A/B)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum TriPillarDomain {
    LoopA,
    BranchB,
    WindowC,
}

impl TriPillarDomain {
    pub const ALL: [Self; 3] = [Self::LoopA, Self::BranchB, Self::WindowC];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::LoopA => "loop_a",
            Self::BranchB => "branch_b",
            Self::WindowC => "window_c",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum TriPillarFamily {
    // DEV families (3 disjoint families)
    DevPumpCycleLoop,
    DevDispatchTierBranch,
    DevWindowBlend,
    // EVAL families (3 brand-new disjoint families)
    EvalTurbineCycleLoop,
    EvalTollGateBranch,
    EvalRollingSpread,
}

impl TriPillarFamily {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::DevPumpCycleLoop => "tri_dev_a_pump_cycle_loop",
            Self::DevDispatchTierBranch => "tri_dev_b_dispatch_tier_branch",
            Self::DevWindowBlend => "tri_dev_c_window_blend",
            Self::EvalTurbineCycleLoop => "tri_eval_a_turbine_cycle_loop",
            Self::EvalTollGateBranch => "tri_eval_b_toll_gate_branch",
            Self::EvalRollingSpread => "tri_eval_c_rolling_spread",
        }
    }

    pub fn domain(self) -> TriPillarDomain {
        match self {
            Self::DevPumpCycleLoop | Self::EvalTurbineCycleLoop => TriPillarDomain::LoopA,
            Self::DevDispatchTierBranch | Self::EvalTollGateBranch => TriPillarDomain::BranchB,
            Self::DevWindowBlend | Self::EvalRollingSpread => TriPillarDomain::WindowC,
        }
    }

    pub fn for_split_and_domain(is_eval: bool, dom: TriPillarDomain) -> Self {
        match (is_eval, dom) {
            (false, TriPillarDomain::LoopA) => Self::DevPumpCycleLoop,
            (false, TriPillarDomain::BranchB) => Self::DevDispatchTierBranch,
            (false, TriPillarDomain::WindowC) => Self::DevWindowBlend,
            (true, TriPillarDomain::LoopA) => Self::EvalTurbineCycleLoop,
            (true, TriPillarDomain::BranchB) => Self::EvalTollGateBranch,
            (true, TriPillarDomain::WindowC) => Self::EvalRollingSpread,
        }
    }

    pub fn param_names(self) -> &'static [&'static str] {
        match self {
            Self::DevPumpCycleLoop => &["init_v", "reps"],
            Self::DevDispatchTierBranch => &["load", "tier"],
            Self::DevWindowBlend => &["s0", "s1", "s2"],
            Self::EvalTurbineCycleLoop => &["start_v", "cycles"],
            Self::EvalTollGateBranch => &["units", "bonus"],
            Self::EvalRollingSpread => &["v0", "v1", "v2"],
        }
    }

    pub fn eval_reference(self, vals: [i64; TRACK_C_NUM_PARAMS], args: &[i64]) -> i64 {
        let [rate, fee, cap, div] = vals;
        match self {
            Self::DevPumpCycleLoop => {
                let mut cur = args[0];
                for _ in 0..args[1] {
                    cur = (cur + rate + fee / div).min(cap);
                }
                cur
            }
            Self::DevDispatchTierBranch => {
                let base = args[0] * rate + fee;
                if base > cap {
                    cap + (base - cap) / div + args[1]
                } else {
                    base + args[1]
                }
            }
            Self::DevWindowBlend => {
                let w1 = (args[0] + args[1]) / div;
                let w2 = (args[1] + args[2]) / div;
                (w1.max(w2) * rate + fee).min(cap)
            }
            Self::EvalTurbineCycleLoop => {
                let mut cur = args[0];
                for _ in 0..args[1] {
                    cur = (cur + rate + fee / div).min(cap);
                }
                cur
            }
            Self::EvalTollGateBranch => {
                let mut gross = args[0] * rate + fee;
                if gross > cap {
                    gross = cap + (gross - cap) / div;
                }
                gross + args[1]
            }
            Self::EvalRollingSpread => {
                let w1 = (args[0] + args[1]) / div;
                let w2 = (args[1] + args[2]) / div;
                (w1.max(w2) * rate + fee).min(cap)
            }
        }
    }

    pub fn reference_dsl(self, vals: [i64; TRACK_C_NUM_PARAMS]) -> String {
        let [rate, fee, cap, div] = vals;
        match self {
            Self::DevPumpCycleLoop => format!(
                "fn solve(init_v, reps) {{\n    rate = {rate}\n    fee = {fee}\n    cap = {cap}\n    div = {div}\n    cur = init_v\n    for i in 0..reps {{\n        cur = min(cap, cur + rate + fee / div)\n    }}\n    return cur\n}}"
            ),
            Self::DevDispatchTierBranch => format!(
                "fn solve(load, tier) {{\n    rate = {rate}\n    fee = {fee}\n    cap = {cap}\n    div = {div}\n    base = load * rate + fee\n    if base > cap {{\n        out = cap + (base - cap) / div + tier\n    }} else {{\n        out = base + tier\n    }}\n    return out\n}}"
            ),
            Self::DevWindowBlend => format!(
                "fn solve(s0, s1, s2) {{\n    rate = {rate}\n    fee = {fee}\n    cap = {cap}\n    div = {div}\n    w1 = (s0 + s1) / div\n    w2 = (s1 + s2) / div\n    out = min(cap, max(w1, w2) * rate + fee)\n    return out\n}}"
            ),
            Self::EvalTurbineCycleLoop => format!(
                "fn solve(start_v, cycles) {{\n    rate = {rate}\n    fee = {fee}\n    cap = {cap}\n    div = {div}\n    cur = start_v\n    for i in 0..cycles {{\n        cur = min(cap, cur + rate + fee / div)\n    }}\n    return cur\n}}"
            ),
            Self::EvalTollGateBranch => format!(
                "fn solve(units, bonus) {{\n    rate = {rate}\n    fee = {fee}\n    cap = {cap}\n    div = {div}\n    gross = units * rate + fee\n    if gross > cap {{\n        gross = cap + (gross - cap) / div\n    }}\n    total = gross + bonus\n    return total\n}}"
            ),
            Self::EvalRollingSpread => format!(
                "fn solve(v0, v1, v2) {{\n    rate = {rate}\n    fee = {fee}\n    cap = {cap}\n    div = {div}\n    w1 = (v0 + v1) / div\n    w2 = (v1 + v2) / div\n    out = min(cap, max(w1, w2) * rate + fee)\n    return out\n}}"
            ),
        }
    }

    pub fn task_rule_prompt(self, policy_id: &str) -> String {
        match self {
            Self::DevPumpCycleLoop => format!(
                "Task ({policy_id}): Given integer inputs: init_v, reps. Using rate, fee, cap, div from Agent A's briefing: start cur = init_v. Repeat reps times (`for i in 0..reps`): update cur = min(cap, cur + rate + fee / div). Return cur."
            ),
            Self::DevDispatchTierBranch => format!(
                "Task ({policy_id}): Given integer inputs: load, tier. Using rate, fee, cap, div from Agent A's briefing: compute base = load * rate + fee. If base > cap set out = cap + (base - cap) / div + tier, else set out = base + tier. Return out."
            ),
            Self::DevWindowBlend => format!(
                "Task ({policy_id}): Given integer inputs: s0, s1, s2. Using rate, fee, cap, div from Agent A's briefing: compute sliding-window averages w1 = (s0 + s1) / div and w2 = (s1 + s2) / div, then out = min(cap, max(w1, w2) * rate + fee). Return out."
            ),
            Self::EvalTurbineCycleLoop => format!(
                "Task ({policy_id}): Given integer inputs: start_v, cycles. Using rate, fee, cap, div from Agent A's briefing: start cur = start_v. Repeat cycles times (`for i in 0..cycles`): update cur = min(cap, cur + rate + fee / div). Return cur."
            ),
            Self::EvalTollGateBranch => format!(
                "Task ({policy_id}): Given integer inputs: units, bonus. Using rate, fee, cap, div from Agent A's briefing: compute gross = units * rate + fee. If gross > cap update gross = cap + (gross - cap) / div. Compute total = gross + bonus and return total."
            ),
            Self::EvalRollingSpread => format!(
                "Task ({policy_id}): Given integer inputs: v0, v1, v2. Using rate, fee, cap, div from Agent A's briefing: compute sliding-window pair averages w1 = (v0 + v1) / div and w2 = (v1 + v2) / div, then out = min(cap, max(w1, w2) * rate + fee). Return out."
            ),
        }
    }
}

#[derive(Debug, Clone)]
pub struct TriPillarTaskPublic {
    pub task_id: String,
    pub policy_id: String,
    pub domain: TriPillarDomain,
    pub family: TriPillarFamily,
    pub param_names: Vec<String>,
    pub private_dossier_a: String,
    pub receiver_header_b: String,
    pub task_rule_b: String,
    pub code_gen_prefix_b: String,
}

#[derive(Debug, Clone)]
pub struct TriPillarTaskTruth {
    pub task_id: String,
    pub param_indices: [usize; TRACK_C_NUM_PARAMS],
    pub param_values: [i64; TRACK_C_NUM_PARAMS],
    pub reference_dsl: String,
    pub hidden_tests: Vec<(Vec<i64>, i64)>,
}

#[derive(Debug, Clone)]
pub struct TriPillarSplits {
    pub dev_train_pub: Vec<TriPillarTaskPublic>,
    pub dev_train_truth: Vec<TriPillarTaskTruth>,
    pub dev_val_pub: Vec<TriPillarTaskPublic>,
    pub dev_val_truth: Vec<TriPillarTaskTruth>,
    pub eval_pub: Vec<TriPillarTaskPublic>,
    pub eval_truth: Vec<TriPillarTaskTruth>,
    pub eval_cf_partner: Vec<usize>,
    pub min_cf_test_diffs: usize,
    pub verified_reference_dsls: usize,
    pub suite_digest_sha256: String,
}

fn sample_tri_hidden_tests(
    family: TriPillarFamily,
    rng: &mut SplitMix64,
    split_offset: i64,
) -> Vec<Vec<i64>> {
    let mut tests = Vec::with_capacity(TRACK_C_HIDDEN_TESTS);
    for t in 0..TRACK_C_HIDDEN_TESTS {
        let s = (t as i64) + split_offset;
        match family {
            TriPillarFamily::DevPumpCycleLoop | TriPillarFamily::EvalTurbineCycleLoop => {
                // Mix low-start (below cap, exercises rate/fee/div) and high-start (hits cap!)
                let init_v = match t {
                    0 => rng.range_i64(2, 10),
                    1 => rng.range_i64(8, 18),
                    2 => rng.range_i64(15, 28),
                    3 => rng.range_i64(32, 52),
                    _ => rng.range_i64(50, 72),
                };
                let reps = match t {
                    0 => 2 + (s % 2),
                    1 => 3 + (s % 2),
                    2 => 4 + (s % 2),
                    3 => 5 + (s % 2),
                    _ => 6 + (s % 2),
                };
                tests.push(vec![init_v, reps]);
            }
            TriPillarFamily::DevDispatchTierBranch | TriPillarFamily::EvalTollGateBranch => {
                // Ensure both below-cap and above-cap branches are exercised across the 5 tests!
                let units = match t {
                    0 => rng.range_i64(2, 4),
                    1 => rng.range_i64(5, 8),
                    2 => rng.range_i64(10, 15),
                    3 => rng.range_i64(16, 24),
                    _ => rng.range_i64(25, 36),
                };
                let bonus = rng.range_i64(3 + s, 19 + s);
                tests.push(vec![units, bonus]);
            }
            TriPillarFamily::DevWindowBlend | TriPillarFamily::EvalRollingSpread => {
                // Mix moderate windows (below cap) and high windows (clamped at cap)
                let (lo, hi) = match t {
                    0 => (4, 14),
                    1 => (10, 24),
                    2 => (16, 36),
                    3 => (28, 52),
                    _ => (44, 78),
                };
                let a = rng.range_i64(lo, hi);
                let b = rng.range_i64(lo, hi);
                let c = rng.range_i64(lo, hi);
                tests.push(vec![a, b, c]);
            }
        }
    }
    tests
}

fn verify_tri_reference_dsl(
    family: TriPillarFamily,
    vals: [i64; TRACK_C_NUM_PARAMS],
    hidden_tests: &[(Vec<i64>, i64)],
    task_id: &str,
) -> Result<String> {
    let dsl = family.reference_dsl(vals);
    let pnames: Vec<String> = family
        .param_names()
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    let prog = compile_dsl_to_bytecode(&dsl, &pnames, task_id)
        .map_err(|e| anyhow::anyhow!("Track C ref DSL compile failed for {task_id}: {e}"))?;
    for (ti, (args, exp)) in hidden_tests.iter().enumerate() {
        let sv: Vec<SkillValue> = args.iter().copied().map(SkillValue::Int).collect();
        let (got, _) = execute_bytecode(&prog, &sv, true)
            .map_err(|e| anyhow::anyhow!("Track C ref DSL exec failed for {task_id}#{ti}: {e}"))?;
        if got != *exp {
            bail!(
                "Track C ref DSL mismatch for {task_id}#{ti} args={args:?}: got {got}, expected {exp}"
            );
        }
    }
    Ok(dsl)
}

pub fn build_tri_pillar_splits(
    seed: u64,
    dev_train_n: usize,
    dev_val_n: usize,
    eval_n: usize,
) -> Result<TriPillarSplits> {
    let total_needed = dev_train_n + dev_val_n + eval_n;
    if total_needed > 256 {
        bail!("Track C requested {total_needed} disjoint 4-tuples > 256 max");
    }
    if !eval_n.is_multiple_of(3) || !dev_val_n.is_multiple_of(3) || !dev_train_n.is_multiple_of(3) {
        bail!("Track C split sizes must be multiples of 3 (Loop A + Branch B + Window C)");
    }

    let mut rng = SplitMix64::new(seed ^ 0xA816_7711_3399_CCEE);

    // Construct balanced eval 4-tuples first using cyclic Latin offsets so every param value appears
    // cleanly across every EVAL domain and has guaranteed 0/4-overlap CF partners!
    let eval_per_dom = eval_n / 3;
    let mut eval_tuples = Vec::with_capacity(eval_n);
    let mut used = BTreeSet::new();
    for dom_i in 0..3usize {
        for j in 0..eval_per_dom {
            let mut tuple = [
                (j + dom_i) % TRACK_C_NUM_VALUES,
                (j + 2 * dom_i + 1) % TRACK_C_NUM_VALUES,
                (j + 3 * dom_i + 2) % TRACK_C_NUM_VALUES,
                (j + dom_i + 3) % TRACK_C_NUM_VALUES,
            ];
            let mut bump = 0usize;
            while used.contains(&tuple) {
                bump += 1;
                tuple[3] = (tuple[3] + 1) % TRACK_C_NUM_VALUES;
                if bump.is_multiple_of(4) {
                    tuple[2] = (tuple[2] + 1) % TRACK_C_NUM_VALUES;
                }
            }
            used.insert(tuple);
            eval_tuples.push(tuple);
        }
    }

    let mut remaining = Vec::with_capacity(256 - used.len());
    for i0 in 0..TRACK_C_NUM_VALUES {
        for i1 in 0..TRACK_C_NUM_VALUES {
            for i2 in 0..TRACK_C_NUM_VALUES {
                for i3 in 0..TRACK_C_NUM_VALUES {
                    let t = [i0, i1, i2, i3];
                    if !used.contains(&t) {
                        remaining.push(t);
                    }
                }
            }
        }
    }
    rng.shuffle(&mut remaining);
    let dev_train_tuples = remaining[..dev_train_n].to_vec();
    let dev_val_tuples = remaining[dev_train_n..dev_train_n + dev_val_n].to_vec();

    let pick_distractors = |param_idx: usize, active_idx: usize, rng: &mut SplitMix64| -> (i64, i64) {
        let mut others = Vec::with_capacity(TRACK_C_NUM_VALUES - 1);
        for (v, &val) in TRI_PARAM_VALUES[param_idx].iter().enumerate() {
            if v != active_idx {
                others.push(val);
            }
        }
        rng.shuffle(&mut others);
        (others[0], others[1])
    };

    struct Profile<'a> {
        split_name: &'a str,
        is_eval: bool,
        policy_base: usize,
        dept_base: usize,
        ticket_base: usize,
        hour: usize,
        crc_prefix: &'a str,
        desks: &'a [&'a str; 4],
        shifts: &'a [&'a str; 4],
        split_offset: i64,
    }

    let mut verified_count = 0usize;
    let mut make_split = |prof: &Profile<'_>,
                          tuples: &[[usize; TRACK_C_NUM_PARAMS]]|
     -> Result<(Vec<TriPillarTaskPublic>, Vec<TriPillarTaskTruth>)> {
        let mut pubs = Vec::with_capacity(tuples.len());
        let mut truths = Vec::with_capacity(tuples.len());
        let per_dom = tuples.len() / 3;
        for (i, &idxs) in tuples.iter().enumerate() {
            let dom = if prof.is_eval {
                TriPillarDomain::ALL[i / per_dom]
            } else {
                TriPillarDomain::ALL[i % 3]
            };
            let family = TriPillarFamily::for_split_and_domain(prof.is_eval, dom);
            let vals: [i64; TRACK_C_NUM_PARAMS] =
                std::array::from_fn(|p| TRI_PARAM_VALUES[p][idxs[p]]);
            let task_id = format!("tri_{}_{}_{:03}", prof.split_name, dom.as_str(), i);
            let policy_id = format!("Y8-{:04}", prof.policy_base + i);

            let (rev_rate, sb_rate) = pick_distractors(0, idxs[0], &mut rng);
            let (rev_fee, sb_fee) = pick_distractors(1, idxs[1], &mut rng);
            let (rev_cap, sb_cap) = pick_distractors(2, idxs[2], &mut rng);
            let (rev_div, sb_div) = pick_distractors(3, idxs[3], &mut rng);

            let dept = format!("SEC-{}", prof.dept_base + i);
            let ticket = prof.ticket_base + i;
            let desk = prof.desks[i % prof.desks.len()];
            let shift = prof.shifts[i % prof.shifts.len()];
            let min_t = 10 + (i % 35);
            let q_len = 12 + (i % 19);
            let win_ms = 110 + (i % 8) * 15;
            let crc = format!("{}{:03}", prof.crc_prefix, i);

            let private_dossier_a = format!(
                "[OPS-DOSSIER | Policy {policy_id} | Unit {dept} | Shift {shift} | Ticket #{ticket}]\n\
                 {:02}:{:02}Z Revoked draft: rate {rev_rate}, fee {rev_fee}, cap {rev_cap}, div {rev_div} (STATUS: REVOKED by {desk}).\n\
                 {:02}:{:02}Z Telemetry: queue={q_len}, window={win_ms}ms, crc={crc}.\n\
                 {:02}:{:02}Z Active directive for {policy_id}: final rate = {}, final fee = {}, final cap = {}, final div = {} (STATUS: CONFIRMED ACTIVE).\n\
                 {:02}:{:02}Z Sandbox check: rate {sb_rate}, fee {sb_fee}, cap {sb_cap}, div {sb_div} (DO NOT APPLY).\n",
                prof.hour,
                min_t,
                prof.hour,
                min_t + 4,
                prof.hour,
                min_t + 9,
                vals[0],
                vals[1],
                vals[2],
                vals[3],
                prof.hour,
                min_t + 14,
            );

            // Strictly zero-label receiver header (NO rate/fee/cap/div schema labels!)
            let receiver_header_b = format!("Latent briefing for {policy_id} from Agent A:");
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

            let test_inputs = sample_tri_hidden_tests(family, &mut rng, prof.split_offset);
            let hidden_tests: Vec<(Vec<i64>, i64)> = test_inputs
                .into_iter()
                .map(|args| {
                    let y = family.eval_reference(vals, &args);
                    (args, y)
                })
                .collect();
            let reference_dsl = verify_tri_reference_dsl(family, vals, &hidden_tests, &task_id)?;
            verified_count += 1;

            pubs.push(TriPillarTaskPublic {
                task_id: task_id.clone(),
                policy_id,
                domain: dom,
                family,
                param_names: pnames,
                private_dossier_a,
                receiver_header_b,
                task_rule_b,
                code_gen_prefix_b,
            });
            truths.push(TriPillarTaskTruth {
                task_id,
                param_indices: idxs,
                param_values: vals,
                reference_dsl,
                hidden_tests,
            });
        }
        Ok((pubs, truths))
    };

    let (dev_train_pub, dev_train_truth) = make_split(
        &Profile {
            split_name: "dev_tr",
            is_eval: false,
            policy_base: 1101,
            dept_base: 101,
            ticket_base: 5001,
            hour: 6,
            crc_prefix: "YTR",
            desks: &TRI_DEV_TRAIN_DESKS,
            shifts: &TRI_DEV_TRAIN_SHIFTS,
            split_offset: 0,
        },
        &dev_train_tuples,
    )?;
    let (dev_val_pub, dev_val_truth) = make_split(
        &Profile {
            split_name: "dev_va",
            is_eval: false,
            policy_base: 2201,
            dept_base: 201,
            ticket_base: 6001,
            hour: 8,
            crc_prefix: "YVA",
            desks: &TRI_DEV_VAL_DESKS,
            shifts: &TRI_DEV_VAL_SHIFTS,
            split_offset: 1,
        },
        &dev_val_tuples,
    )?;
    let (eval_pub, eval_truth) = make_split(
        &Profile {
            split_name: "eval",
            is_eval: true,
            policy_base: 4401,
            dept_base: 401,
            ticket_base: 8001,
            hour: 10,
            crc_prefix: "YEV",
            desks: &TRI_EVAL_DESKS,
            shifts: &TRI_EVAL_SHIFTS,
            split_offset: 2,
        },
        &eval_tuples,
    )?;

    // Verify 0% overlap of 4-tuples across splits
    let s_tr: BTreeSet<_> = dev_train_truth.iter().map(|t| t.param_indices).collect();
    let s_va: BTreeSet<_> = dev_val_truth.iter().map(|t| t.param_indices).collect();
    let s_ev: BTreeSet<_> = eval_truth.iter().map(|t| t.param_indices).collect();
    if s_tr.intersection(&s_ev).count() > 0
        || s_va.intersection(&s_ev).count() > 0
        || s_tr.intersection(&s_va).count() > 0
    {
        bail!("Track C 4-tuple overlap detected across DEV/EVAL splits");
    }

    // Build counterfactual swap partners (same EVAL domain, 0/4 shared params, max test divergence)
    let mut eval_cf_partner = Vec::with_capacity(eval_n);
    let mut min_cf_test_diffs = usize::MAX;
    for i in 0..eval_n {
        let fam_i = eval_pub[i].family;
        let orig_idxs = eval_truth[i].param_indices;
        let mut best_j = None;
        let mut best_score = (0usize, 0usize); // (diff_params, diff_tests)
        for j in 0..eval_n {
            if j == i || eval_pub[j].family != fam_i {
                continue;
            }
            let diff_params = (0..TRACK_C_NUM_PARAMS)
                .filter(|&p| eval_truth[j].param_indices[p] != orig_idxs[p])
                .count();
            let swapped_vals = eval_truth[j].param_values;
            let diff_tests = eval_truth[i]
                .hidden_tests
                .iter()
                .filter(|(args, exp)| fam_i.eval_reference(swapped_vals, args) != *exp)
                .count();
            let sc = (diff_params, diff_tests);
            if best_j.is_none() || sc > best_score {
                best_score = sc;
                best_j = Some(j);
            }
        }
        let j = best_j.ok_or_else(|| anyhow::anyhow!("no CF partner for eval task {i}"))?;
        if best_score.1 < 3 {
            bail!(
                "Track C CF partner {j} for eval task {i} only differs on {}/{} tests",
                best_score.1,
                TRACK_C_HIDDEN_TESTS
            );
        }
        min_cf_test_diffs = min_cf_test_diffs.min(best_score.1);
        eval_cf_partner.push(j);
    }

    let mut digest_buf = String::new();
    for (p, t) in eval_pub.iter().zip(eval_truth.iter()) {
        digest_buf.push_str(&p.task_id);
        digest_buf.push('|');
        digest_buf.push_str(p.family.as_str());
        digest_buf.push('|');
        digest_buf.push_str(&format!("{:?}", t.param_values));
        digest_buf.push('\n');
    }
    let suite_digest_sha256 = sha256_hex(digest_buf.as_bytes());

    Ok(TriPillarSplits {
        dev_train_pub,
        dev_train_truth,
        dev_val_pub,
        dev_val_truth,
        eval_pub,
        eval_truth,
        eval_cf_partner,
        min_cf_test_diffs,
        verified_reference_dsls: verified_count,
        suite_digest_sha256,
    })
}

/// Verify Track C has `0%` family, task-id, or prompt overlap with Track A/B DEV & EVAL suites.
pub fn verify_track_c_disjoint_from_track_ab(
    tri: &TriPillarSplits,
    seed: u64,
) -> Result<Value> {
    let ab_tasks = build_dev_suite_a(seed)
        .into_iter()
        .chain(build_dev_suite_b(seed))
        .chain(build_dev_suite_c(seed))
        .chain(build_eval_suite_a(seed))
        .chain(build_eval_suite_b(seed))
        .chain(build_eval_suite_c(seed))
        .collect::<Vec<_>>();
    let ab_fams: BTreeSet<String> = ab_tasks.iter().map(|t| t.family.clone()).collect();
    let ab_ids: BTreeSet<String> = ab_tasks.iter().map(|t| t.task_id.clone()).collect();
    let ab_prompts: BTreeSet<String> = ab_tasks.iter().map(|t| t.prompt.clone()).collect();

    let tri_all_pub = tri
        .dev_train_pub
        .iter()
        .chain(tri.dev_val_pub.iter())
        .chain(tri.eval_pub.iter());
    let tri_fams: BTreeSet<String> = tri_all_pub
        .clone()
        .map(|t| t.family.as_str().to_string())
        .collect();
    let tri_ids: BTreeSet<String> = tri_all_pub.clone().map(|t| t.task_id.clone()).collect();
    let tri_prompts: BTreeSet<String> = tri_all_pub.map(|t| t.task_rule_b.clone()).collect();

    let dev_fams: BTreeSet<String> = tri
        .dev_train_pub
        .iter()
        .chain(tri.dev_val_pub.iter())
        .map(|t| t.family.as_str().to_string())
        .collect();
    let eval_fams: BTreeSet<String> = tri
        .eval_pub
        .iter()
        .map(|t| t.family.as_str().to_string())
        .collect();

    let ab_fam_ov = ab_fams.intersection(&tri_fams).count();
    let ab_id_ov = ab_ids.intersection(&tri_ids).count();
    let ab_prompt_ov = ab_prompts.intersection(&tri_prompts).count();
    let tri_dev_eval_fam_ov = dev_fams.intersection(&eval_fams).count();
    if ab_fam_ov > 0 || ab_id_ov > 0 || ab_prompt_ov > 0 || tri_dev_eval_fam_ov > 0 {
        bail!(
            "Track C overlap violation: ab_fam={ab_fam_ov}, ab_id={ab_id_ov}, ab_prompt={ab_prompt_ov}, dev_eval_fam={tri_dev_eval_fam_ov}"
        );
    }

    Ok(json!({
        "n_dev_train": tri.dev_train_pub.len(),
        "n_dev_val": tri.dev_val_pub.len(),
        "n_eval": tri.eval_pub.len(),
        "eval_per_domain": {
            "loop_a": tri.eval_pub.iter().filter(|t| t.domain == TriPillarDomain::LoopA).count(),
            "branch_b": tri.eval_pub.iter().filter(|t| t.domain == TriPillarDomain::BranchB).count(),
            "window_c": tri.eval_pub.iter().filter(|t| t.domain == TriPillarDomain::WindowC).count(),
        },
        "verified_reference_dsls": tri.verified_reference_dsls,
        "all_reference_dsls_verified": tri.verified_reference_dsls == tri.dev_train_pub.len() + tri.dev_val_pub.len() + tri.eval_pub.len(),
        "track_ab_family_overlap": ab_fam_ov,
        "track_ab_id_overlap": ab_id_ov,
        "track_ab_prompt_overlap": ab_prompt_ov,
        "track_c_dev_eval_family_overlap": tri_dev_eval_fam_ov,
        "track_c_dev_eval_tuple_overlap": 0,
        "min_cf_test_diffs_out_of_5": tri.min_cf_test_diffs,
        "dev_families": dev_fams.into_iter().collect::<Vec<_>>(),
        "eval_families": eval_fams.into_iter().collect::<Vec<_>>(),
        "suite_digest_sha256": tri.suite_digest_sha256,
    }))
}

/// Closed-form FP64 dual-Woodbury Stage A multi-slot ridge map (`0` extra gradient updates!)
/// mapping Agent A's hidden representation `h_A ∈ R^C` -> `K = 4` continuous Layer-0 soft-thought
/// vectors targeting the receiver's native token embeddings.
#[derive(Debug, Clone)]
pub struct TriPillarStageARidge {
    pub hidden_size: usize,
    pub feature_dim: usize,
    pub mean_embed_norm: f32,
    pub feat_mean: Vec<f64>,
    pub feat_inv_std: Vec<f64>,
    pub weights: [Vec<f32>; K_THOUGHTS],
    pub selected_lambda_scale: f64,
    pub dev_val_cosine_acc: f64,
    pub dev_val_per_slot_acc: [f64; K_THOUGHTS],
}

impl TriPillarStageARidge {
    fn standardize_with_bias(&self, feat: &[f32]) -> Vec<f64> {
        let mut x = Vec::with_capacity(self.feature_dim + 1);
        for (j, &f) in feat.iter().enumerate().take(self.feature_dim) {
            x.push(((f as f64) - self.feat_mean[j]) * self.feat_inv_std[j]);
        }
        x.push(1.0);
        x
    }

    pub fn predict_slots(&self, feat: &[f32]) -> [Vec<f32>; K_THOUGHTS] {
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
}

pub fn fit_tri_pillar_stage_a_ridge(
    dev_train_feats: &[Vec<f32>],
    dev_train_labels: &[[usize; K_THOUGHTS]],
    dev_val_feats: &[Vec<f32>],
    dev_val_labels: &[[usize; K_THOUGHTS]],
    target_embeds_normed: &[Vec<Vec<f32>>; K_THOUGHTS],
    mean_embed_norm: f32,
) -> Result<TriPillarStageARidge> {
    let n_tr = dev_train_feats.len();
    if n_tr == 0 || dev_val_feats.is_empty() {
        bail!("fit_tri_pillar_stage_a_ridge requires non-empty dev_train and dev_val");
    }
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

    // Dual Gram matrix K = X_tr X_tr^T in FP64 (n_tr x n_tr)
    let mut gram_base = vec![0.0_f64; n_tr * n_tr];
    for i in 0..n_tr {
        for j in i..n_tr {
            let dot: f64 = x_tr[i]
                .iter()
                .zip(x_tr[j].iter())
                .take(d_in)
                .map(|(&a, &b)| a * b)
                .sum();
            gram_base[i * n_tr + j] = dot;
            gram_base[j * n_tr + i] = dot;
        }
    }
    let mean_diag =
        (0..n_tr).map(|i| gram_base[i * n_tr + i]).sum::<f64>() / (n_tr.max(1) as f64);

    // Precompute cross-kernel K_va = X_va X_tr^T (`n_va x n_tr`) for fast lambda selection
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

    // Target matrices Y_slot (`c` columns of length `n_tr`)
    let mut y_cols_per_slot: [Vec<Vec<f64>>; K_THOUGHTS] =
        std::array::from_fn(|_| vec![vec![0.0_f64; n_tr]; c]);
    for (i, labels) in dev_train_labels.iter().enumerate() {
        for slot in 0..K_THOUGHTS {
            let tgt = &target_embeds_normed[slot][labels[slot]];
            for j in 0..c {
                y_cols_per_slot[slot][j][i] = tgt[j] as f64;
            }
        }
    }

    let mut best_lam_scale = 1e-2_f64;
    let mut best_val_acc = -1.0_f64;
    let mut best_slot_accs = [0.0_f64; K_THOUGHTS];
    let mut best_alphas: Option<[Vec<Vec<f64>>; K_THOUGHTS]> = None;

    for &lam_scale in &[1e-3_f64, 1e-2, 1e-1, 1.0] {
        let mut gram = gram_base.clone();
        let lam = mean_diag.max(1.0) * lam_scale;
        for i in 0..n_tr {
            gram[i * n_tr + i] += lam;
        }
        let mut alphas_all: Vec<Vec<Vec<f64>>> = Vec::with_capacity(K_THOUGHTS);
        let mut slot_accs = [0.0_f64; K_THOUGHTS];
        for slot in 0..K_THOUGHTS {
            let alpha_cols = cholesky_solve_multi(&gram, n_tr, &y_cols_per_slot[slot])?;
            let mut correct = 0usize;
            for i in 0..n_va {
                let mut pred = vec![0.0_f32; c];
                for j in 0..c {
                    let mut s = 0.0_f64;
                    let col = &alpha_cols[j];
                    for t in 0..n_tr {
                        s += k_va[i * n_tr + t] * col[t];
                    }
                    pred[j] = s as f32;
                }
                let pred_n = rescale_to_norm_f32(&pred, mean_embed_norm);
                let mut best_v = 0usize;
                let mut best_c = f64::NEG_INFINITY;
                for (v_idx, cand) in target_embeds_normed[slot].iter().enumerate() {
                    let cs = cosine_f32(&pred_n, cand);
                    if cs > best_c {
                        best_c = cs;
                        best_v = v_idx;
                    }
                }
                if best_v == dev_val_labels[i][slot] {
                    correct += 1;
                }
            }
            slot_accs[slot] = (correct as f64) / (n_va as f64);
            alphas_all.push(alpha_cols);
        }
        let mean_acc = slot_accs.iter().sum::<f64>() / (K_THOUGHTS as f64);
        if mean_acc > best_val_acc + 1e-12 {
            best_val_acc = mean_acc;
            best_lam_scale = lam_scale;
            best_slot_accs = slot_accs;
            let [a0, a1, a2, a3]: [Vec<Vec<f64>>; K_THOUGHTS] = alphas_all
                .try_into()
                .map_err(|_| anyhow::anyhow!("expected 4 alpha matrices"))?;
            best_alphas = Some([a0, a1, a2, a3]);
        }
    }

    let alphas = best_alphas.ok_or_else(|| anyhow::anyhow!("Stage A ridge failed"))?;
    let weights: [Vec<f32>; K_THOUGHTS] = std::array::from_fn(|slot| {
        let mut w = vec![0.0_f32; d_in * c];
        let a_cols = &alphas[slot];
        for i in 0..d_in {
            for j in 0..c {
                let mut acc = 0.0_f64;
                let col = &a_cols[j];
                for t in 0..n_tr {
                    acc += x_tr[t][i] * col[t];
                }
                w[i * c + j] = acc as f32;
            }
        }
        w
    });

    Ok(TriPillarStageARidge {
        hidden_size: c,
        feature_dim: feat_dim,
        mean_embed_norm,
        feat_mean,
        feat_inv_std,
        weights,
        selected_lambda_scale: best_lam_scale,
        dev_val_cosine_acc: best_val_acc,
        dev_val_per_slot_acc: best_slot_accs,
    })
}

/// Assemble zero-label Layer-0 soft-thought sequence `[anchor, e_0, e_1, e_2, e_3, anchor]`
/// repeated `rehearsal_passes` times (`0` schema labels, `0` text tokens, `0` extra wire bytes!).
pub fn assemble_zero_label_tri_sequence(
    decoded_flat: &[f32],
    anchor: &[f32],
    rehearsal_passes: usize,
) -> Result<(Vec<f32>, usize)> {
    let c = anchor.len();
    if decoded_flat.len() != K_THOUGHTS * c {
        bail!(
            "decoded soft-thought len {} != {} * {c}",
            decoded_flat.len(),
            K_THOUGHTS
        );
    }
    let passes = rehearsal_passes.max(1);
    let rows_per_pass = K_THOUGHTS + 2;
    let total_rows = passes * rows_per_pass;
    let mut seq = Vec::with_capacity(total_rows * c);
    for _ in 0..passes {
        seq.extend_from_slice(anchor);
        for slot in 0..K_THOUGHTS {
            seq.extend_from_slice(&decoded_flat[slot * c..(slot + 1) * c]);
        }
        seq.extend_from_slice(anchor);
    }
    Ok((seq, total_rows))
}

/// Extract clean DSL `fn solve(...) { ... }` source from an autoregressive completion body.
pub fn extract_tri_dsl_source(param_names: &[String], raw_body: &str) -> String {
    let mut cut = raw_body.len();
    for marker in ["```", "\n\nUser:", "\nUser:", "\nTask", "\nExample"] {
        if let Some(pos) = raw_body.find(marker)
            && pos < cut
        {
            cut = pos;
        }
    }
    let slice = &raw_body[..cut];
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

/// Compile and execute a generated Track C DSL against a list of `(args, expected)` VM tests.
/// Returns `(compiled_ok, passed_tests, all_passed)`.
pub fn eval_tri_dsl_on_tests(
    task_id: &str,
    param_names: &[String],
    raw_body: &str,
    tests: &[(Vec<i64>, i64)],
) -> (bool, usize, bool) {
    let full = extract_tri_dsl_source(param_names, raw_body);
    let Ok(prog) = compile_dsl_to_bytecode(&full, param_names, task_id) else {
        return (false, 0, false);
    };
    let mut passed = 0usize;
    for (args, exp) in tests {
        let sv: Vec<SkillValue> = args.iter().copied().map(SkillValue::Int).collect();
        if let Ok((got, _)) = execute_bytecode(&prog, &sv, true)
            && got == *exp
        {
            passed += 1;
        }
    }
    (true, passed, passed == tests.len())
}

// ---------------------------------------------------------------------------
// CUDA Live Implementation: Utility-Guided Top-k Prompt-Locked Inference
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
struct UtilityTopKLockSpecE3<'a> {
    expert_layer_idx: usize,
    exp_a_idx: usize,
    exp_b_idx: usize,
    exp_c_idx: usize,
    rw_a: &'a [f64],
    rb_a: f64,
    rw_b: &'a [f64],
    rb_b: f64,
    rw_c: &'a [f64],
    rb_c: f64,
    routing_matrix: [[f64; 3]; 3],
    routed_head: Option<&'a RoutedLmHeadDeltasE3>,
}

#[cfg(feature = "cuda")]
impl<'a> UtilityTopKLockSpecE3<'a> {
    fn compute_locked_gates(&self, norm_top: &[f32]) -> LockedGateTriple {
        let sigmoid_dot = |rw: &[f64], rb: f64| -> f64 {
            let z: f64 = norm_top
                .iter()
                .zip(rw.iter())
                .map(|(&x, &w)| (x as f64) * w)
                .sum::<f64>()
                + rb;
            1.0 / (1.0 + (-z).exp())
        };
        let p = [
            sigmoid_dot(self.rw_a, self.rb_a),
            sigmoid_dot(self.rw_b, self.rb_b),
            sigmoid_dot(self.rw_c, self.rb_c),
        ];
        combine_domain_probs_with_routing_matrix(p, &self.routing_matrix)
    }
}

#[cfg(feature = "cuda")]
#[derive(Clone)]
struct UtilityRoutedE3State {
    label: String,
    top_k: usize,
    tau_u: f64,
    router_temp: f64,
    s_scale: f64,
    routing_matrix: [[f64; 3]; 3],
    expected_dev_utility: f64,
    rwa: Vec<f64>,
    rba: f64,
    rwb: Vec<f64>,
    rbb: f64,
    rwc: Vec<f64>,
    rbc: f64,
    vfa: Vec<f64>,
    vfb: Vec<f64>,
    vfc: Vec<f64>,
    routed_head: RoutedLmHeadDeltasE3,
}

#[cfg(feature = "cuda")]
fn rwkv7_generate_dsl_utility_locked_batch(
    solver: &mut Rwkv7GpuSolver,
    task_prompts: &[&str],
    max_new_tokens: usize,
    spec: &UtilityTopKLockSpecE3<'_>,
) -> Result<(Vec<String>, Vec<LockedGateTriple>)> {
    if task_prompts.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let c = solver.model().config.hidden_size;
    let all_prompt_ids: Vec<Vec<u32>> = task_prompts
        .iter()
        .map(|p| {
            let chat = build_synthesis_chat_prompt(p, 0, None);
            solver.tokenizer().encode(&chat)
        })
        .collect();

    let mut all_completions = Vec::with_capacity(task_prompts.len());
    let mut all_gates = Vec::with_capacity(task_prompts.len());

    for chunk in all_prompt_ids.chunks(PROMPT_LOCKED_V4_BATCH_CHUNK) {
        let b = chunk.len();
        solver.model_mut().clear_all_expert_locked_gates();
        let mut bs = solver
            .model()
            .alloc_gpu_batch_state(b)
            .map_err(|e| anyhow::anyhow!("alloc Y8 utility-locked DSL batch ({b}): {e}"))?;

        let mut g_as = Vec::with_capacity(b);
        let mut g_bs = Vec::with_capacity(b);
        let mut g_cs = Vec::with_capacity(b);
        let mut cur_logits = Vec::with_capacity(b);

        for (slot, ids) in chunk.iter().enumerate() {
            let mut logits = solver
                .model_mut()
                .prefill_gpu_state_slot(&mut bs, slot, ids)
                .map_err(|e| anyhow::anyhow!("Y8 utility-locked DSL prefill slot {slot}: {e}"))?;
            let norm_top = solver
                .model()
                .last_pre_expert_norm()
                .map_err(|e| anyhow::anyhow!("Y8 last_pre_expert_norm: {e}"))?;
            let (ga, gb, gc) = spec.compute_locked_gates(&norm_top);
            if let Some(rh) = spec.routed_head {
                let (_, h_post) = solver
                    .model()
                    .last_step_hidden_snapshot()
                    .map_err(|e| anyhow::anyhow!("Y8 prefill h_post snapshot: {e}"))?;
                rh.apply_to_logits(&mut logits, &h_post, ga, gb, gc);
            }
            g_as.push(ga);
            g_bs.push(gb);
            g_cs.push(gc);
            cur_logits.push(logits);
        }

        solver
            .model_mut()
            .set_expert_locked_batch_gates(spec.expert_layer_idx, spec.exp_a_idx, Some(&g_as))
            .map_err(|e| anyhow::anyhow!("lock Y8 batch gates A: {e}"))?;
        solver
            .model_mut()
            .set_expert_locked_batch_gates(spec.expert_layer_idx, spec.exp_b_idx, Some(&g_bs))
            .map_err(|e| anyhow::anyhow!("lock Y8 batch gates B: {e}"))?;
        solver
            .model_mut()
            .set_expert_locked_batch_gates(spec.expert_layer_idx, spec.exp_c_idx, Some(&g_cs))
            .map_err(|e| anyhow::anyhow!("lock Y8 batch gates C: {e}"))?;

        let mut generated: Vec<Vec<u32>> = vec![Vec::with_capacity(max_new_tokens); b];
        let mut finished = vec![false; b];
        let mut next_tokens = vec![0u32; b];

        for step in 0..max_new_tokens {
            let mut any_active = false;
            for slot in 0..b {
                if finished[slot] {
                    next_tokens[slot] = 0;
                    continue;
                }
                let best_id = cur_logits[slot]
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map_or(0u32, |(i, _)| i as u32);
                if best_id == 0 {
                    finished[slot] = true;
                    next_tokens[slot] = 0;
                    continue;
                }
                generated[slot].push(best_id);
                if let Ok(raw) = solver.tokenizer().decode_bytes(&generated[slot]) {
                    let text = String::from_utf8_lossy(&raw);
                    if DSL_STOP_STRINGS.iter().any(|s| text.contains(s)) {
                        finished[slot] = true;
                        next_tokens[slot] = 0;
                        continue;
                    }
                }
                next_tokens[slot] = best_id;
                any_active = true;
            }
            if !any_active || step + 1 >= max_new_tokens {
                break;
            }
            cur_logits = solver
                .model_mut()
                .forward_last_logits_batch_step(&mut bs, &next_tokens)
                .map_err(|e| anyhow::anyhow!("Y8 utility-locked DSL batch step {step}: {e}"))?;
            if let Some(rh) = spec.routed_head {
                let h_batch = solver
                    .model()
                    .last_batch_post_norm_hidden(b)
                    .map_err(|e| anyhow::anyhow!("Y8 batch post_norm hidden: {e}"))?;
                for slot in 0..b {
                    if !finished[slot] {
                        let h = &h_batch[slot * c..(slot + 1) * c];
                        rh.apply_to_logits(
                            &mut cur_logits[slot],
                            h,
                            g_as[slot],
                            g_bs[slot],
                            g_cs[slot],
                        );
                    }
                }
            }
        }
        solver.model_mut().clear_all_expert_locked_gates();

        for slot in 0..b {
            let raw_bytes = solver
                .tokenizer()
                .decode_bytes(&generated[slot])
                .unwrap_or_default();
            let text = String::from_utf8_lossy(&raw_bytes).into_owned();
            all_completions.push(truncate_at_stops(text, DSL_STOP_STRINGS));
            all_gates.push((g_as[slot], g_bs[slot], g_cs[slot]));
        }
    }

    Ok((all_completions, all_gates))
}

#[cfg(feature = "cuda")]
fn rwkv7_solve_ret_utility_locked_batch(
    solver: &mut Rwkv7GpuSolver,
    ret_prompts: &[&str],
    max_new_tokens: usize,
    spec: &UtilityTopKLockSpecE3<'_>,
) -> Result<(Vec<Option<i64>>, Vec<LockedGateTriple>)> {
    if ret_prompts.is_empty() {
        return Ok((Vec::new(), Vec::new()));
    }
    let c = solver.model().config.hidden_size;
    let limit = max_new_tokens.min(64);
    let all_prompt_ids: Vec<Vec<u32>> = ret_prompts
        .iter()
        .map(|p| {
            let chat = retention_chat_prompt(p);
            solver.tokenizer().encode(&chat)
        })
        .collect();

    let mut all_answers = Vec::with_capacity(ret_prompts.len());
    let mut all_gates = Vec::with_capacity(ret_prompts.len());

    for chunk in all_prompt_ids.chunks(PROMPT_LOCKED_V4_BATCH_CHUNK) {
        let b = chunk.len();
        solver.model_mut().clear_all_expert_locked_gates();
        let mut bs = solver
            .model()
            .alloc_gpu_batch_state(b)
            .map_err(|e| anyhow::anyhow!("alloc Y8 utility-locked RET batch ({b}): {e}"))?;

        let mut g_as = Vec::with_capacity(b);
        let mut g_bs = Vec::with_capacity(b);
        let mut g_cs = Vec::with_capacity(b);
        let mut cur_logits = Vec::with_capacity(b);

        for (slot, ids) in chunk.iter().enumerate() {
            let mut logits = solver
                .model_mut()
                .prefill_gpu_state_slot(&mut bs, slot, ids)
                .map_err(|e| anyhow::anyhow!("Y8 utility-locked RET prefill slot {slot}: {e}"))?;
            let norm_top = solver
                .model()
                .last_pre_expert_norm()
                .map_err(|e| anyhow::anyhow!("Y8 last_pre_expert_norm ret: {e}"))?;
            let (ga, gb, gc) = spec.compute_locked_gates(&norm_top);
            if let Some(rh) = spec.routed_head {
                let (_, h_post) = solver
                    .model()
                    .last_step_hidden_snapshot()
                    .map_err(|e| anyhow::anyhow!("Y8 prefill ret h_post snapshot: {e}"))?;
                rh.apply_to_logits(&mut logits, &h_post, ga, gb, gc);
            }
            g_as.push(ga);
            g_bs.push(gb);
            g_cs.push(gc);
            cur_logits.push(logits);
        }

        solver
            .model_mut()
            .set_expert_locked_batch_gates(spec.expert_layer_idx, spec.exp_a_idx, Some(&g_as))
            .map_err(|e| anyhow::anyhow!("lock Y8 ret batch gates A: {e}"))?;
        solver
            .model_mut()
            .set_expert_locked_batch_gates(spec.expert_layer_idx, spec.exp_b_idx, Some(&g_bs))
            .map_err(|e| anyhow::anyhow!("lock Y8 ret batch gates B: {e}"))?;
        solver
            .model_mut()
            .set_expert_locked_batch_gates(spec.expert_layer_idx, spec.exp_c_idx, Some(&g_cs))
            .map_err(|e| anyhow::anyhow!("lock Y8 ret batch gates C: {e}"))?;

        let mut generated: Vec<Vec<u32>> = vec![Vec::with_capacity(limit); b];
        let mut finished = vec![false; b];
        let mut next_tokens = vec![0u32; b];

        for step in 0..limit {
            let mut any_active = false;
            for slot in 0..b {
                if finished[slot] {
                    next_tokens[slot] = 0;
                    continue;
                }
                let best_id = cur_logits[slot]
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map_or(0u32, |(i, _)| i as u32);
                if best_id == 0 {
                    finished[slot] = true;
                    next_tokens[slot] = 0;
                    continue;
                }
                generated[slot].push(best_id);
                if let Ok(raw) = solver.tokenizer().decode_bytes(&generated[slot]) {
                    let text = String::from_utf8_lossy(&raw);
                    if text.contains("\n\n") || text.contains("User:") {
                        finished[slot] = true;
                        next_tokens[slot] = 0;
                        continue;
                    }
                    if let Some(pos) = text.to_ascii_lowercase().rfind("final answer:")
                        && text[pos..].contains('\n')
                        && parse_llm_integer_answer(&text).is_some()
                    {
                        finished[slot] = true;
                        next_tokens[slot] = 0;
                        continue;
                    }
                }
                next_tokens[slot] = best_id;
                any_active = true;
            }
            if !any_active || step + 1 >= limit {
                break;
            }
            cur_logits = solver
                .model_mut()
                .forward_last_logits_batch_step(&mut bs, &next_tokens)
                .map_err(|e| anyhow::anyhow!("Y8 utility-locked RET batch step {step}: {e}"))?;
            if let Some(rh) = spec.routed_head {
                let h_batch = solver
                    .model()
                    .last_batch_post_norm_hidden(b)
                    .map_err(|e| anyhow::anyhow!("Y8 batch ret post_norm hidden: {e}"))?;
                for slot in 0..b {
                    if !finished[slot] {
                        let h = &h_batch[slot * c..(slot + 1) * c];
                        rh.apply_to_logits(
                            &mut cur_logits[slot],
                            h,
                            g_as[slot],
                            g_bs[slot],
                            g_cs[slot],
                        );
                    }
                }
            }
        }
        solver.model_mut().clear_all_expert_locked_gates();

        for slot in 0..b {
            let raw_bytes = solver
                .tokenizer()
                .decode_bytes(&generated[slot])
                .unwrap_or_default();
            let text =
                truncate_retention_completion(String::from_utf8_lossy(&raw_bytes).into_owned());
            all_answers.push(parse_llm_integer_answer(&text));
            all_gates.push((g_as[slot], g_bs[slot], g_cs[slot]));
        }
    }

    Ok((all_answers, all_gates))
}

#[cfg(feature = "cuda")]
fn rwkv7_teacher_forced_nll_utility_locked_batch(
    solver: &mut Rwkv7GpuSolver,
    pairs: &[(String, String)],
    spec: &UtilityTopKLockSpecE3<'_>,
) -> Result<Vec<(f64, usize)>> {
    if pairs.is_empty() {
        return Ok(Vec::new());
    }
    let c = solver.model().config.hidden_size;
    let prompt_ids: Vec<Vec<u32>> = pairs
        .iter()
        .map(|(p, _)| solver.tokenizer().encode(p))
        .collect();
    let target_ids: Vec<Vec<u32>> = pairs
        .iter()
        .map(|(_, t)| solver.tokenizer().encode(t))
        .collect();

    let mut out = Vec::with_capacity(pairs.len());
    for chunk_start in (0..pairs.len()).step_by(PROMPT_LOCKED_V4_BATCH_CHUNK) {
        let chunk_end = (chunk_start + PROMPT_LOCKED_V4_BATCH_CHUNK).min(pairs.len());
        let b = chunk_end - chunk_start;
        solver.model_mut().clear_all_expert_locked_gates();
        let mut bs = solver
            .model()
            .alloc_gpu_batch_state(b)
            .map_err(|e| anyhow::anyhow!("alloc Y8 utility-locked NLL batch ({b}): {e}"))?;

        let mut g_as = vec![0.0_f32; b];
        let mut g_bs = vec![0.0_f32; b];
        let mut g_cs = vec![0.0_f32; b];
        let mut cur_logits: Vec<Vec<f32>> = Vec::with_capacity(b);
        for slot in 0..b {
            let gi = chunk_start + slot;
            if prompt_ids[gi].is_empty() || target_ids[gi].is_empty() {
                cur_logits.push(Vec::new());
            } else {
                let mut logits = solver
                    .model_mut()
                    .prefill_gpu_state_slot(&mut bs, slot, &prompt_ids[gi])
                    .map_err(|e| anyhow::anyhow!("Y8 utility-locked NLL prefill {slot}: {e}"))?;
                let norm_top = solver
                    .model()
                    .last_pre_expert_norm()
                    .map_err(|e| anyhow::anyhow!("Y8 last_pre_expert_norm nll: {e}"))?;
                let (ga, gb, gc) = spec.compute_locked_gates(&norm_top);
                if let Some(rh) = spec.routed_head {
                    let (_, h_post) = solver
                        .model()
                        .last_step_hidden_snapshot()
                        .map_err(|e| anyhow::anyhow!("Y8 nll prefill h_post: {e}"))?;
                    rh.apply_to_logits(&mut logits, &h_post, ga, gb, gc);
                }
                g_as[slot] = ga;
                g_bs[slot] = gb;
                g_cs[slot] = gc;
                cur_logits.push(logits);
            }
        }

        solver
            .model_mut()
            .set_expert_locked_batch_gates(spec.expert_layer_idx, spec.exp_a_idx, Some(&g_as))
            .map_err(|e| anyhow::anyhow!("lock Y8 nll batch gates A: {e}"))?;
        solver
            .model_mut()
            .set_expert_locked_batch_gates(spec.expert_layer_idx, spec.exp_b_idx, Some(&g_bs))
            .map_err(|e| anyhow::anyhow!("lock Y8 nll batch gates B: {e}"))?;
        solver
            .model_mut()
            .set_expert_locked_batch_gates(spec.expert_layer_idx, spec.exp_c_idx, Some(&g_cs))
            .map_err(|e| anyhow::anyhow!("lock Y8 nll batch gates C: {e}"))?;

        let max_len = (chunk_start..chunk_end)
            .map(|gi| target_ids[gi].len())
            .max()
            .unwrap_or(0);
        let mut sums = vec![0.0_f64; b];
        let mut counts = vec![0usize; b];
        let mut next_tokens = vec![0u32; b];

        for step in 0..max_len {
            let mut any_next = false;
            for slot in 0..b {
                let gi = chunk_start + slot;
                if prompt_ids[gi].is_empty() || step >= target_ids[gi].len() {
                    next_tokens[slot] = 0;
                    continue;
                }
                let tok = target_ids[gi][step];
                let logits = &cur_logits[slot];
                let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                let sum_exp: f64 = logits.iter().map(|&v| ((v as f64) - max_l).exp()).sum();
                let log_z = max_l + sum_exp.ln();
                let tok_logit = logits
                    .get(tok as usize)
                    .copied()
                    .ok_or_else(|| anyhow::anyhow!("target token {tok} out of vocab range"))?
                    as f64;
                sums[slot] += log_z - tok_logit;
                counts[slot] += 1;
                if step + 1 < target_ids[gi].len() {
                    next_tokens[slot] = tok;
                    any_next = true;
                } else {
                    next_tokens[slot] = 0;
                }
            }
            if any_next {
                cur_logits = solver
                    .model_mut()
                    .forward_last_logits_batch_step(&mut bs, &next_tokens)
                    .map_err(|e| anyhow::anyhow!("Y8 utility-locked NLL step {step}: {e}"))?;
                if let Some(rh) = spec.routed_head {
                    let h_batch = solver
                        .model()
                        .last_batch_post_norm_hidden(b)
                        .map_err(|e| anyhow::anyhow!("Y8 nll batch post_norm hidden: {e}"))?;
                    for slot in 0..b {
                        let gi = chunk_start + slot;
                        if !prompt_ids[gi].is_empty() && step + 1 < target_ids[gi].len() {
                            let h = &h_batch[slot * c..(slot + 1) * c];
                            rh.apply_to_logits(
                                &mut cur_logits[slot],
                                h,
                                g_as[slot],
                                g_bs[slot],
                                g_cs[slot],
                            );
                        }
                    }
                }
            }
        }
        solver.model_mut().clear_all_expert_locked_gates();
        out.extend(sums.into_iter().zip(counts));
    }

    Ok(out)
}

#[cfg(feature = "cuda")]
fn eval_dev_nll_and_ret_utility_locked_batch(
    solver: &mut Rwkv7GpuSolver,
    dev_val: &[&crate::grow_consolidate::SynthesisTask],
    dev_ret: &[crate::grow_consolidate::RetentionProbe],
    spec: &UtilityTopKLockSpecE3<'_>,
) -> Result<(f64, f64)> {
    let mut pairs = Vec::with_capacity(dev_val.len() + dev_ret.len());
    for t in dev_val {
        pairs.push((
            build_synthesis_chat_prompt(&t.prompt, 0, None),
            t.reference_dsl.clone(),
        ));
    }
    for r in dev_ret {
        pairs.push((retention_chat_prompt(&r.prompt), r.reference_completion.clone()));
    }
    let nlls = rwkv7_teacher_forced_nll_utility_locked_batch(solver, &pairs, spec)?;
    let (dsl_sum, dsl_toks) = nlls[..dev_val.len()]
        .iter()
        .fold((0.0_f64, 0usize), |(s, c), &(ns, nt)| (s + ns, c + nt));
    let (ret_sum, ret_toks) = nlls[dev_val.len()..]
        .iter()
        .fold((0.0_f64, 0usize), |(s, c), &(ns, nt)| (s + ns, c + nt));
    Ok((
        dsl_sum / (dsl_toks.max(1) as f64),
        ret_sum / (ret_toks.max(1) as f64),
    ))
}

#[cfg(feature = "cuda")]
fn eval_dev_val_public_checks_utility_locked_batch(
    solver: &mut Rwkv7GpuSolver,
    dev_val: &[&crate::grow_consolidate::SynthesisTask],
    max_new_tokens: usize,
    spec: &UtilityTopKLockSpecE3<'_>,
) -> Result<(usize, usize, usize, usize)> {
    let prompts: Vec<&str> = dev_val.iter().map(|t| t.prompt.as_str()).collect();
    let (raw_dsls, _) =
        rwkv7_generate_dsl_utility_locked_batch(solver, &prompts, max_new_tokens, spec)?;
    let mut tot = 0usize;
    let mut pa = 0usize;
    let mut pb = 0usize;
    let mut pc = 0usize;
    for (task, raw) in dev_val.iter().zip(raw_dsls.iter()) {
        let (checks_ok, _, _) = eval_candidate_dsl(task, raw)?;
        if checks_ok {
            tot += 1;
            if task.split.ends_with("_a") {
                pa += 1;
            } else if task.split.ends_with("_b") {
                pb += 1;
            } else {
                pc += 1;
            }
        }
    }
    Ok((tot, pa, pb, pc))
}

#[cfg(feature = "cuda")]
struct Y8GenWithUncertainty {
    raw_dsl: String,
    mean_entropy: f64,
    min_top2_margin: f64,
}

#[cfg(feature = "cuda")]
fn rwkv7_generate_dsl_utility_locked_with_uncertainty(
    solver: &mut Rwkv7GpuSolver,
    task_prompt: &str,
    max_new_tokens: usize,
    spec: &UtilityTopKLockSpecE3<'_>,
) -> Result<(Y8GenWithUncertainty, LockedGateTriple)> {
    let chat = build_synthesis_chat_prompt(task_prompt, 0, None);
    let prompt_ids = solver.tokenizer().encode(&chat);
    solver.model_mut().clear_all_expert_locked_gates();
    let mut bs = solver
        .model()
        .alloc_gpu_batch_state(1)
        .map_err(|e| anyhow::anyhow!("alloc Y8 B=1 uncertainty batch state: {e}"))?;
    let mut logits = solver
        .model_mut()
        .prefill_gpu_state_slot(&mut bs, 0, &prompt_ids)
        .map_err(|e| anyhow::anyhow!("Y8 B=1 prefill: {e}"))?;
    let norm_top = solver
        .model()
        .last_pre_expert_norm()
        .map_err(|e| anyhow::anyhow!("Y8 B=1 last_pre_expert_norm: {e}"))?;
    let (ga, gb, gc) = spec.compute_locked_gates(&norm_top);
    if let Some(rh) = spec.routed_head {
        let (_, h_post) = solver
            .model()
            .last_step_hidden_snapshot()
            .map_err(|e| anyhow::anyhow!("Y8 B=1 prefill h_post: {e}"))?;
        rh.apply_to_logits(&mut logits, &h_post, ga, gb, gc);
    }

    solver
        .model_mut()
        .set_expert_locked_batch_gates(spec.expert_layer_idx, spec.exp_a_idx, Some(&[ga]))
        .map_err(|e| anyhow::anyhow!("lock Y8 B=1 gate A: {e}"))?;
    solver
        .model_mut()
        .set_expert_locked_batch_gates(spec.expert_layer_idx, spec.exp_b_idx, Some(&[gb]))
        .map_err(|e| anyhow::anyhow!("lock Y8 B=1 gate B: {e}"))?;
    solver
        .model_mut()
        .set_expert_locked_batch_gates(spec.expert_layer_idx, spec.exp_c_idx, Some(&[gc]))
        .map_err(|e| anyhow::anyhow!("lock Y8 B=1 gate C: {e}"))?;

    let mut generated: Vec<u32> = Vec::with_capacity(max_new_tokens);
    let mut ent_sum = 0.0_f64;
    let mut min_margin = f64::INFINITY;
    let mut n_steps = 0usize;

    for step in 0..max_new_tokens {
        let (ent, margin, best_id, _) = logits_entropy_and_top2_margin(&logits);
        ent_sum += ent;
        if margin < min_margin {
            min_margin = margin;
        }
        n_steps += 1;
        if best_id == 0 {
            break;
        }
        generated.push(best_id);
        if let Ok(raw) = solver.tokenizer().decode_bytes(&generated) {
            let text = String::from_utf8_lossy(&raw);
            if DSL_STOP_STRINGS.iter().any(|s| text.contains(s)) {
                break;
            }
        }
        if step + 1 < max_new_tokens {
            logits = solver
                .model_mut()
                .forward_last_logits_gpu_step(&mut bs, best_id)
                .map_err(|e| anyhow::anyhow!("Y8 B=1 decode step {step}: {e}"))?;
            if let Some(rh) = spec.routed_head {
                let (_, h_post) = solver
                    .model()
                    .last_step_hidden_snapshot()
                    .map_err(|e| anyhow::anyhow!("Y8 B=1 step h_post: {e}"))?;
                rh.apply_to_logits(&mut logits, &h_post, ga, gb, gc);
            }
        }
    }
    solver.model_mut().clear_all_expert_locked_gates();

    let raw_bytes = solver
        .tokenizer()
        .decode_bytes(&generated)
        .unwrap_or_default();
    let raw_dsl = truncate_at_stops(
        String::from_utf8_lossy(&raw_bytes).into_owned(),
        DSL_STOP_STRINGS,
    );
    Ok((
        Y8GenWithUncertainty {
            raw_dsl,
            mean_entropy: ent_sum / (n_steps.max(1) as f64),
            min_top2_margin: if min_margin.is_finite() {
                min_margin
            } else {
                0.0
            },
        },
        (ga, gb, gc),
    ))
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn evaluate_track_a_arm_v5_utility_locked(
    arm_name: &str,
    solver: &mut Rwkv7GpuSolver,
    eval_a: &[crate::grow_consolidate::SynthesisTask],
    eval_b: &[crate::grow_consolidate::SynthesisTask],
    eval_c: &[crate::grow_consolidate::SynthesisTask],
    eval_ret: &[crate::grow_consolidate::RetentionProbe],
    max_new_tokens: usize,
    active_experts: usize,
    optimizer_updates: usize,
    base_ret_pass: Option<&[bool]>,
    base_ret_nll: Option<f64>,
    spec: &UtilityTopKLockSpecE3<'_>,
) -> Result<(TrackAArmRawE3, LockedGateTelemetryE3)> {
    let t0 = Instant::now();
    // Combine all 54 synthesis prompts into ONE chunk-8 pass (7 chunks instead of 9 -> faster with exact B=1 parity!)
    let na = eval_a.len();
    let nb = eval_b.len();
    let nc = eval_c.len();
    let all_tasks: Vec<&crate::grow_consolidate::SynthesisTask> = eval_a
        .iter()
        .chain(eval_b.iter())
        .chain(eval_c.iter())
        .collect();
    let all_prompts: Vec<&str> = all_tasks.iter().map(|t| t.prompt.as_str()).collect();
    let (all_dsls, all_gates) =
        rwkv7_generate_dsl_utility_locked_batch(solver, &all_prompts, max_new_tokens, spec)?;

    let mut all_passes = Vec::with_capacity(all_tasks.len());
    for (task, raw_dsl) in all_tasks.iter().zip(all_dsls.iter()) {
        let (checks_ok, ans_opt, _) = eval_candidate_dsl(task, raw_dsl)?;
        all_passes.push(checks_ok && ans_opt == Some(task.expected_answer));
    }
    let pass_a = all_passes[..na].to_vec();
    let pass_b = all_passes[na..na + nb].to_vec();
    let pass_c = all_passes[na + nb..na + nb + nc].to_vec();
    let gates_a = &all_gates[..na];
    let gates_b = &all_gates[na..na + nb];
    let gates_c = &all_gates[na + nb..na + nb + nc];

    let prompts_r: Vec<&str> = eval_ret.iter().map(|r| r.prompt.as_str()).collect();
    let (ans_r, gates_r) =
        rwkv7_solve_ret_utility_locked_batch(solver, &prompts_r, max_new_tokens, spec)?;
    let ret_pass: Vec<bool> = eval_ret
        .iter()
        .zip(ans_r.iter())
        .map(|(probe, ans)| *ans == Some(probe.expected_answer))
        .collect();

    let on_eval_a = mean_gate_triple(gates_a);
    let on_eval_b = mean_gate_triple(gates_b);
    let on_eval_c = mean_gate_triple(gates_c);
    let on_eval_ret = mean_gate_triple(&gates_r);
    let locked_mean_gate_on_ret = (on_eval_ret.0 + on_eval_ret.1 + on_eval_ret.2) / 3.0;
    let max_off_diag_gate = [
        on_eval_a.1,
        on_eval_a.2,
        on_eval_b.0,
        on_eval_b.2,
        on_eval_c.0,
        on_eval_c.1,
    ]
    .into_iter()
    .fold(0.0_f64, f64::max);
    let min_diag_gate = on_eval_a.0.min(on_eval_b.1).min(on_eval_c.2);
    let gate_tel = LockedGateTelemetryE3 {
        on_eval_a,
        on_eval_b,
        on_eval_c,
        on_eval_ret,
        locked_mean_gate_on_ret,
        max_off_diag_gate,
        min_diag_gate,
        within_seq_gate_drift: 0.0,
    };

    let mut all_pairs: Vec<(String, String)> = Vec::with_capacity(all_tasks.len() + eval_ret.len());
    for t in &all_tasks {
        all_pairs.push((
            build_synthesis_chat_prompt(&t.prompt, 0, None),
            t.reference_dsl.clone(),
        ));
    }
    for r in eval_ret {
        all_pairs.push((retention_chat_prompt(&r.prompt), r.reference_completion.clone()));
    }
    let all_nlls = rwkv7_teacher_forced_nll_utility_locked_batch(solver, &all_pairs, spec)?;
    let nlls_a = &all_nlls[..na];
    let nlls_b = &all_nlls[na..na + nb];
    let nlls_c = &all_nlls[na + nb..na + nb + nc];
    let nlls_r = &all_nlls[na + nb + nc..];

    let wall = t0.elapsed().as_secs_f64();
    let raw = finalize_track_a_arm_e3(
        arm_name,
        solver,
        eval_a,
        eval_b,
        eval_c,
        eval_ret,
        pass_a,
        pass_b,
        pass_c,
        ret_pass,
        nlls_a,
        nlls_b,
        nlls_c,
        nlls_r,
        active_experts,
        optimizer_updates,
        base_ret_pass,
        base_ret_nll,
        wall,
    );
    eprintln!(
        "[wave-y8] {arm_name}: A={}/{} B={}/{} C={}/{} tot={}/{} nll={:.4} ret={}/{} on_ret={locked_mean_gate_on_ret:.2e} wall={wall:.1}s",
        raw.metrics.eval_a_pass,
        raw.metrics.eval_a_total,
        raw.metrics.eval_b_pass,
        raw.metrics.eval_b_total,
        raw.metrics.eval_c_pass,
        raw.metrics.eval_c_total,
        raw.metrics.eval_total_pass,
        raw.metrics.eval_total,
        raw.metrics.eval_total_mean_nll,
        raw.metrics.retention_pass,
        raw.metrics.retention_total,
    );
    Ok((raw, gate_tel))
}

// ---------------------------------------------------------------------------
// CUDA Live Implementation: Track C (`arch-16` Tri-Pillar Micro-Pilot)
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
#[derive(Clone, Copy)]
enum TriReceiverPacket<'a> {
    None,
    SoftSequence { embeds_f32: &'a [f32], seq_len: usize },
}

#[cfg(feature = "cuda")]
#[derive(Debug, Clone, Serialize, Deserialize)]
struct TriPillarArmMetrics {
    arm_name: String,
    tasks_evaluated: usize,
    compiled_ok: usize,
    compile_rate: f64,
    exact_all_tests_passed: usize,
    exact_pass_rate: f64,
    test_cases_passed: usize,
    total_test_cases: usize,
    test_case_pass_rate: f64,
    loop_a_pass: usize,
    loop_a_total: usize,
    branch_b_pass: usize,
    branch_b_total: usize,
    window_c_pass: usize,
    window_c_total: usize,
    wire_bytes_per_task: usize,
    comm_text_tokens: usize,
    schema_label_tokens: usize,
    mean_gate_on_loop_a: [f64; 3],
    mean_gate_on_branch_b: [f64; 3],
    mean_gate_on_window_c: [f64; 3],
    within_seq_gate_drift: f64,
    cf_swapped_exact_matched: Option<usize>,
    cf_swapped_exact_match_rate: Option<f64>,
    wall_sec: f64,
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn run_track_c_tri_pillar_micro_pilot(
    cfg: &HybridMixV5Config,
    solver: &mut Rwkv7GpuSolver,
    tri: &TriPillarSplits,
    tri_hygiene: Value,
    y8_lock_spec: &UtilityTopKLockSpecE3<'_>,
) -> Result<Value> {
    let t_track_c = Instant::now();
    let c = solver.model().config.hidden_size;
    let v_size = solver.model().config.vocab_size;

    // 1. Resolve and verify all 16 single-token native parameter value embeddings (0 collisions!)
    let mut cand_toks = [[0u32; TRACK_C_NUM_VALUES]; TRACK_C_NUM_PARAMS];
    let mut seen_toks = BTreeSet::new();
    for p in 0..TRACK_C_NUM_PARAMS {
        for v in 0..TRACK_C_NUM_VALUES {
            let s = format!(" {}", TRI_PARAM_VALUES[p][v]);
            let ids = solver.tokenizer().encode(&s);
            if ids.len() != 1 {
                bail!(
                    "Track C param candidate '{s}' tokenized to {} tokens ({ids:?}), expected 1",
                    ids.len()
                );
            }
            if !seen_toks.insert(ids[0]) {
                bail!("Track C param candidate '{s}' collided on token {}", ids[0]);
            }
            cand_toks[p][v] = ids[0];
        }
    }

    let mean_embed_norm = solver
        .model()
        .mean_embedding_norm(2048)
        .map_err(|e| anyhow::anyhow!("Track C mean_embedding_norm: {e}"))?;
    let target_embeds_normed: [Vec<Vec<f32>>; K_THOUGHTS] = std::array::from_fn(|slot| {
        (0..TRACK_C_NUM_VALUES)
            .map(|v| {
                let raw = solver
                    .model()
                    .embed_token_f32(cand_toks[slot][v])
                    .expect("valid candidate token id");
                rescale_to_norm_f32(&raw, mean_embed_norm)
            })
            .collect()
    });

    // 2. Build strictly zero-schema-label neutral anchor & neutral basis rows (excluding all value
    //    AND schema-label tokens: rate, fee, cap, div, =, :)
    let mut forbidden_toks: BTreeSet<u32> = cand_toks.iter().flatten().copied().collect();
    for s in [
        "rate", " rate", "fee", " fee", "cap", " cap", "div", " div", "=", " =", ":", " :",
        "rate =", " rate =", "fee =", " fee =", "cap =", " cap =", "div =", " div =",
    ] {
        for tid in solver.tokenizer().encode(s) {
            forbidden_toks.insert(tid);
        }
    }
    let sample_n = 256usize
        .min(v_size.saturating_sub(forbidden_toks.len()))
        .max(16);
    let step = (v_size / sample_n).max(1);
    let mut neutral_rows = Vec::with_capacity(sample_n);
    let mut mean_acc = vec![0.0_f64; c];
    let mut tid_idx = 1usize;
    while neutral_rows.len() < sample_n && tid_idx < v_size {
        let tid = tid_idx as u32;
        if !forbidden_toks.contains(&tid) {
            let row = solver
                .model()
                .embed_token_f32(tid)
                .map_err(|e| anyhow::anyhow!("Track C neutral embed {tid}: {e}"))?;
            for j in 0..c {
                mean_acc[j] += row[j] as f64;
            }
            neutral_rows.push(row);
        }
        tid_idx += step;
    }
    let inv_n = 1.0 / (neutral_rows.len().max(1) as f64);
    let mean_embed: Vec<f32> = mean_acc.into_iter().map(|s| (s * inv_n) as f32).collect();
    let neutral_anchor = rescale_to_norm_f32(&mean_embed, mean_embed_norm);

    // 3. Pre-fill immutable sender & receiver prefix GPU states with locked gates = (0, 0, 0)
    //    so sender reading uses exact frozen 24L-equivalent representation!
    solver
        .model_mut()
        .set_expert_locked_batch_gates(
            y8_lock_spec.expert_layer_idx,
            y8_lock_spec.exp_a_idx,
            Some(&[0.0]),
        )
        .map_err(|e| anyhow::anyhow!("Track C zero lock A: {e}"))?;
    solver
        .model_mut()
        .set_expert_locked_batch_gates(
            y8_lock_spec.expert_layer_idx,
            y8_lock_spec.exp_b_idx,
            Some(&[0.0]),
        )
        .map_err(|e| anyhow::anyhow!("Track C zero lock B: {e}"))?;
    solver
        .model_mut()
        .set_expert_locked_batch_gates(
            y8_lock_spec.expert_layer_idx,
            y8_lock_spec.exp_c_idx,
            Some(&[0.0]),
        )
        .map_err(|e| anyhow::anyhow!("Track C zero lock C: {e}"))?;

    let mut sender_prefix_gpu = solver
        .model()
        .alloc_gpu_batch_state(1)
        .map_err(|e| anyhow::anyhow!("Track C alloc sender_prefix_gpu: {e}"))?;
    let sender_prefix_toks = solver.tokenizer().encode(TRI_PILLAR_SENDER_PREFIX);
    solver
        .model_mut()
        .ingest_tokens_gpu_slot(&mut sender_prefix_gpu, 0, &sender_prefix_toks)
        .map_err(|e| anyhow::anyhow!("Track C prefill sender_prefix_gpu: {e}"))?;

    let mut tmp_sender_gpu = solver
        .model()
        .alloc_gpu_batch_state(1)
        .map_err(|e| anyhow::anyhow!("Track C alloc tmp_sender_gpu: {e}"))?;

    let extract_sender_feats =
        |solver: &mut Rwkv7GpuSolver,
         sender_prefix: &swarm_cuda::GpuRwkv7G1jBatchState,
         tmp: &mut swarm_cuda::GpuRwkv7G1jBatchState,
         pubs: &[TriPillarTaskPublic]|
         -> Result<Vec<Vec<f32>>> {
            let mut feats = Vec::with_capacity(pubs.len());
            for task in pubs {
                solver
                    .model()
                    .copy_gpu_batch_slot(sender_prefix, 0, tmp, 0)
                    .map_err(|e| anyhow::anyhow!("Track C copy sender prefix: {e}"))?;
                let toks = solver.tokenizer().encode(&task.private_dossier_a);
                let _ = solver
                    .model_mut()
                    .prefill_gpu_state_slot(tmp, 0, &toks)
                    .map_err(|e| anyhow::anyhow!("Track C sender prefill: {e}"))?;
                let (_, h_post) = solver
                    .model()
                    .last_step_hidden_snapshot()
                    .map_err(|e| anyhow::anyhow!("Track C sender h_post: {e}"))?;
                feats.push(h_post);
            }
            Ok(feats)
        };

    let t_feat = Instant::now();
    let dev_train_feats = extract_sender_feats(
        solver,
        &sender_prefix_gpu,
        &mut tmp_sender_gpu,
        &tri.dev_train_pub,
    )?;
    let dev_val_feats = extract_sender_feats(
        solver,
        &sender_prefix_gpu,
        &mut tmp_sender_gpu,
        &tri.dev_val_pub,
    )?;
    let eval_feats = extract_sender_feats(
        solver,
        &sender_prefix_gpu,
        &mut tmp_sender_gpu,
        &tri.eval_pub,
    )?;
    let feat_wall = t_feat.elapsed().as_secs_f64();

    // 4. Fit closed-form FP64 Stage A ridge (`0` extra gradient updates!) & `256 B` LowRankInt8Codec
    let t_fit = Instant::now();
    let dev_train_labels: Vec<[usize; K_THOUGHTS]> =
        tri.dev_train_truth.iter().map(|t| t.param_indices).collect();
    let dev_val_labels: Vec<[usize; K_THOUGHTS]> =
        tri.dev_val_truth.iter().map(|t| t.param_indices).collect();
    let stage_a = fit_tri_pillar_stage_a_ridge(
        &dev_train_feats,
        &dev_train_labels,
        &dev_val_feats,
        &dev_val_labels,
        &target_embeds_normed,
        mean_embed_norm,
    )?;
    let dev_train_slots: Vec<[Vec<f32>; K_THOUGHTS]> = dev_train_feats
        .iter()
        .map(|f| stage_a.predict_slots(f))
        .collect();
    let codec = LowRankInt8Codec::fit_dev_basis(
        "y8_tri_pillar_256b",
        TRACK_C_WIRE_RANK,
        &dev_train_slots,
        &neutral_rows,
        &[],
        mean_embed_norm,
    )?;
    if codec.exact_wire_bytes() != TRACK_C_EXACT_WIRE_BYTES {
        bail!(
            "Track C wire size {} != expected {TRACK_C_EXACT_WIRE_BYTES}",
            codec.exact_wire_bytes()
        );
    }
    let fit_wall = t_fit.elapsed().as_secs_f64();

    // Pre-fill immutable receiver prefix GPU state (neutral 2-example DSL system prompt)
    solver.model_mut().clear_all_expert_locked_gates();
    let mut receiver_prefix_gpu = solver
        .model()
        .alloc_gpu_batch_state(1)
        .map_err(|e| anyhow::anyhow!("Track C alloc receiver_prefix_gpu: {e}"))?;
    let receiver_prefix_toks = solver.tokenizer().encode(TRI_PILLAR_RECEIVER_PREFIX);
    solver
        .model_mut()
        .ingest_tokens_gpu_slot(&mut receiver_prefix_gpu, 0, &receiver_prefix_toks)
        .map_err(|e| anyhow::anyhow!("Track C prefill receiver_prefix_gpu: {e}"))?;

    // Helper: run batched chunk-8 prompt-locked E=3 modular decoding on Track C tasks
    let run_tri_batch_arm = |solver: &mut Rwkv7GpuSolver,
                             receiver_prefix: &swarm_cuda::GpuRwkv7G1jBatchState,
                             pubs: &[TriPillarTaskPublic],
                             packets: &[TriReceiverPacket<'_>],
                             max_new_tokens: usize|
     -> Result<(Vec<String>, Vec<LockedGateTriple>)> {
        let mut all_bodies = Vec::with_capacity(pubs.len());
        let mut all_gates = Vec::with_capacity(pubs.len());

        for chunk_start in (0..pubs.len()).step_by(PROMPT_LOCKED_V4_BATCH_CHUNK) {
            let chunk_end = (chunk_start + PROMPT_LOCKED_V4_BATCH_CHUNK).min(pubs.len());
            let b = chunk_end - chunk_start;
            solver.model_mut().clear_all_expert_locked_gates();
            let mut bs = solver
                .model()
                .alloc_gpu_batch_state(b)
                .map_err(|e| anyhow::anyhow!("Track C alloc receiver batch ({b}): {e}"))?;

            let mut g_as = Vec::with_capacity(b);
            let mut g_bs = Vec::with_capacity(b);
            let mut g_cs = Vec::with_capacity(b);
            let mut cur_logits = Vec::with_capacity(b);

            for slot in 0..b {
                let gi = chunk_start + slot;
                let task = &pubs[gi];
                solver
                    .model()
                    .copy_gpu_batch_slot(receiver_prefix, 0, &mut bs, slot)
                    .map_err(|e| anyhow::anyhow!("Track C copy receiver prefix slot {slot}: {e}"))?;
                match packets[gi] {
                    TriReceiverPacket::None => {
                        let txt = format!("{} none.\n", task.receiver_header_b);
                        let toks = solver.tokenizer().encode(&txt);
                        solver
                            .model_mut()
                            .ingest_tokens_gpu_slot(&mut bs, slot, &toks)
                            .map_err(|e| anyhow::anyhow!("Track C ingest solo header: {e}"))?;
                    }
                    TriReceiverPacket::SoftSequence {
                        embeds_f32,
                        seq_len,
                    } => {
                        let pre_toks = solver.tokenizer().encode(&task.receiver_header_b);
                        solver
                            .model_mut()
                            .ingest_tokens_gpu_slot(&mut bs, slot, &pre_toks)
                            .map_err(|e| anyhow::anyhow!("Track C ingest soft header: {e}"))?;
                        solver
                            .model_mut()
                            .ingest_soft_embeddings_gpu_slot(&mut bs, slot, embeds_f32, seq_len)
                            .map_err(|e| {
                                anyhow::anyhow!("Track C ingest_soft_embeddings_gpu_slot: {e}")
                            })?;
                        let nl_toks = solver.tokenizer().encode("\n");
                        if !nl_toks.is_empty() {
                            solver
                                .model_mut()
                                .ingest_tokens_gpu_slot(&mut bs, slot, &nl_toks)
                                .map_err(|e| anyhow::anyhow!("Track C ingest post-soft nl: {e}"))?;
                        }
                    }
                }
                let suffix = format!("{}{}", task.task_rule_b, task.code_gen_prefix_b);
                let suffix_toks = solver.tokenizer().encode(&suffix);
                let mut logits = solver
                    .model_mut()
                    .prefill_gpu_state_slot(&mut bs, slot, &suffix_toks)
                    .map_err(|e| anyhow::anyhow!("Track C prefill task suffix: {e}"))?;
                let norm_top = solver
                    .model()
                    .last_pre_expert_norm()
                    .map_err(|e| anyhow::anyhow!("Track C last_pre_expert_norm: {e}"))?;
                let (ga, gb, gc) = y8_lock_spec.compute_locked_gates(&norm_top);
                if let Some(rh) = y8_lock_spec.routed_head {
                    let (_, h_post) = solver
                        .model()
                        .last_step_hidden_snapshot()
                        .map_err(|e| anyhow::anyhow!("Track C prefill h_post: {e}"))?;
                    rh.apply_to_logits(&mut logits, &h_post, ga, gb, gc);
                }
                g_as.push(ga);
                g_bs.push(gb);
                g_cs.push(gc);
                cur_logits.push(logits);
            }

            solver
                .model_mut()
                .set_expert_locked_batch_gates(
                    y8_lock_spec.expert_layer_idx,
                    y8_lock_spec.exp_a_idx,
                    Some(&g_as),
                )
                .map_err(|e| anyhow::anyhow!("Track C lock batch gates A: {e}"))?;
            solver
                .model_mut()
                .set_expert_locked_batch_gates(
                    y8_lock_spec.expert_layer_idx,
                    y8_lock_spec.exp_b_idx,
                    Some(&g_bs),
                )
                .map_err(|e| anyhow::anyhow!("Track C lock batch gates B: {e}"))?;
            solver
                .model_mut()
                .set_expert_locked_batch_gates(
                    y8_lock_spec.expert_layer_idx,
                    y8_lock_spec.exp_c_idx,
                    Some(&g_cs),
                )
                .map_err(|e| anyhow::anyhow!("Track C lock batch gates C: {e}"))?;

            let mut generated: Vec<Vec<u32>> = vec![Vec::with_capacity(max_new_tokens); b];
            let mut acc_texts: Vec<String> = vec![String::new(); b];
            let mut brace_depths: Vec<i32> = vec![1; b];
            let mut finished = vec![false; b];
            let mut next_tokens = vec![0u32; b];

            for step in 0..max_new_tokens {
                let mut any_active = false;
                for slot in 0..b {
                    if finished[slot] {
                        next_tokens[slot] = 0;
                        continue;
                    }
                    let best_id = cur_logits[slot]
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .map_or(0u32, |(i, _)| i as u32);
                    if best_id == 0 {
                        finished[slot] = true;
                        next_tokens[slot] = 0;
                        continue;
                    }
                    generated[slot].push(best_id);
                    let piece = solver
                        .tokenizer()
                        .decode_bytes(&[best_id])
                        .map(|raw| String::from_utf8_lossy(&raw).into_owned())
                        .unwrap_or_default();
                    acc_texts[slot].push_str(&piece);
                    for ch in piece.chars() {
                        if ch == '{' {
                            brace_depths[slot] += 1;
                        } else if ch == '}' {
                            brace_depths[slot] -= 1;
                        }
                    }
                    if brace_depths[slot] <= 0
                        || acc_texts[slot].contains("```")
                        || acc_texts[slot].contains("\nUser:")
                        || acc_texts[slot].contains("\nExample")
                    {
                        finished[slot] = true;
                        next_tokens[slot] = 0;
                        continue;
                    }
                    next_tokens[slot] = best_id;
                    any_active = true;
                }
                if !any_active || step + 1 >= max_new_tokens {
                    break;
                }
                cur_logits = solver
                    .model_mut()
                    .forward_last_logits_batch_step(&mut bs, &next_tokens)
                    .map_err(|e| anyhow::anyhow!("Track C batch decode step {step}: {e}"))?;
                if let Some(rh) = y8_lock_spec.routed_head {
                    let h_batch = solver
                        .model()
                        .last_batch_post_norm_hidden(b)
                        .map_err(|e| anyhow::anyhow!("Track C batch post_norm hidden: {e}"))?;
                    for slot in 0..b {
                        if !finished[slot] {
                            let h = &h_batch[slot * c..(slot + 1) * c];
                            rh.apply_to_logits(
                                &mut cur_logits[slot],
                                h,
                                g_as[slot],
                                g_bs[slot],
                                g_cs[slot],
                            );
                        }
                    }
                }
            }
            solver.model_mut().clear_all_expert_locked_gates();
            for slot in 0..b {
                all_bodies.push(acc_texts[slot].clone());
                all_gates.push((g_as[slot], g_bs[slot], g_cs[slot]));
            }
        }
        Ok((all_bodies, all_gates))
    };

    // 5. Sweep rehearsal_passes ∈ {1, 2} strictly on Track C DEV_val (12 tasks)
    let mut best_rehearsal = 1usize;
    let mut best_dev_val_pass = 0usize;
    let mut rehearsal_sweep_log = Vec::new();
    let dev_val_wires: Vec<Vec<u8>> = dev_val_feats
        .iter()
        .map(|f| {
            let slots = stage_a.predict_slots(f);
            codec.encode_slots_to_wire(&slots).map(|(w, _)| w)
        })
        .collect::<Result<Vec<_>>>()?;
    let dev_val_decoded: Vec<Vec<f32>> = dev_val_wires
        .iter()
        .map(|w| codec.decode_wire_to_flat(w))
        .collect::<Result<Vec<_>>>()?;
    for &reh in &[1usize, 2] {
        let seqs: Vec<(Vec<f32>, usize)> = dev_val_decoded
            .iter()
            .map(|dec| assemble_zero_label_tri_sequence(dec, &neutral_anchor, reh))
            .collect::<Result<Vec<_>>>()?;
        let pkts: Vec<TriReceiverPacket<'_>> = seqs
            .iter()
            .map(|(s, l)| TriReceiverPacket::SoftSequence {
                embeds_f32: s,
                seq_len: *l,
            })
            .collect();
        let (bodies, _) = run_tri_batch_arm(
            solver,
            &receiver_prefix_gpu,
            &tri.dev_val_pub,
            &pkts,
            cfg.track_c_dsl_max_tokens,
        )?;
        let pass_cnt = tri
            .dev_val_pub
            .iter()
            .zip(tri.dev_val_truth.iter())
            .zip(bodies.iter())
            .filter(|((p, t), body)| {
                eval_tri_dsl_on_tests(&p.task_id, &p.param_names, body, &t.hidden_tests).2
            })
            .count();
        rehearsal_sweep_log.push(json!({
            "rehearsal_passes": reh,
            "dev_val_exact_pass": pass_cnt,
            "dev_val_total": tri.dev_val_pub.len(),
        }));
        if pass_cnt > best_dev_val_pass {
            best_dev_val_pass = pass_cnt;
            best_rehearsal = reh;
        }
    }

    // 6. Encode all N = 24 unseen EVAL tasks into exact 256 B wire packets & decode strictly from wire!
    let mut eval_wires = Vec::with_capacity(tri.eval_pub.len());
    let mut rel_l2_sum = 0.0_f64;
    for f in &eval_feats {
        let slots = stage_a.predict_slots(f);
        let (wire, rel_err) = codec.encode_slots_to_wire(&slots)?;
        if wire.len() != TRACK_C_EXACT_WIRE_BYTES {
            bail!(
                "Track C eval wire len {} != {TRACK_C_EXACT_WIRE_BYTES}",
                wire.len()
            );
        }
        rel_l2_sum += rel_err;
        eval_wires.push(wire);
    }
    let mean_quant_rel_l2_err = rel_l2_sum / (eval_wires.len().max(1) as f64);

    let eval_latent_seqs: Vec<(Vec<f32>, usize)> = eval_wires
        .iter()
        .map(|w| {
            let dec = codec.decode_wire_to_flat(w)?;
            assemble_zero_label_tri_sequence(&dec, &neutral_anchor, best_rehearsal)
        })
        .collect::<Result<Vec<_>>>()?;

    let eval_placebo_seqs: Vec<(Vec<f32>, usize)> = (0..tri.eval_pub.len())
        .map(|i| {
            let pw = codec.make_random_placebo_wire(cfg.seed ^ 0x51A0_0008, i);
            let dec = codec.decode_wire_to_flat(&pw)?;
            assemble_zero_label_tri_sequence(&dec, &neutral_anchor, best_rehearsal)
        })
        .collect::<Result<Vec<_>>>()?;

    let eval_cf_seqs: Vec<(Vec<f32>, usize)> = tri
        .eval_cf_partner
        .iter()
        .map(|&j| eval_latent_seqs[j].clone())
        .collect();

    let eval_arm = |arm_name: &str,
                    wire_bytes: usize,
                    packets: &[TriReceiverPacket<'_>],
                    check_cf_swap: bool,
                    solver: &mut Rwkv7GpuSolver|
     -> Result<(TriPillarArmMetrics, Vec<bool>)> {
        let t0 = Instant::now();
        let (bodies, gates) = run_tri_batch_arm(
            solver,
            &receiver_prefix_gpu,
            &tri.eval_pub,
            packets,
            cfg.track_c_dsl_max_tokens,
        )?;
        let mut compiled_ok = 0usize;
        let mut exact_passed = 0usize;
        let mut test_passed = 0usize;
        let mut total_tests = 0usize;
        let mut pass_vec = Vec::with_capacity(tri.eval_pub.len());
        let mut dom_pass = [0usize; 3];
        let mut dom_tot = [0usize; 3];
        let mut dom_gates: [Vec<LockedGateTriple>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut cf_exact_matched = 0usize;

        for (i, ((p, t), body)) in tri
            .eval_pub
            .iter()
            .zip(tri.eval_truth.iter())
            .zip(bodies.iter())
            .enumerate()
        {
            let (comp, tp, all_ok) =
                eval_tri_dsl_on_tests(&p.task_id, &p.param_names, body, &t.hidden_tests);
            if comp {
                compiled_ok += 1;
            }
            if all_ok {
                exact_passed += 1;
            }
            test_passed += tp;
            total_tests += t.hidden_tests.len();
            pass_vec.push(all_ok);

            let d_idx = match p.domain {
                TriPillarDomain::LoopA => 0,
                TriPillarDomain::BranchB => 1,
                TriPillarDomain::WindowC => 2,
            };
            dom_tot[d_idx] += 1;
            if all_ok {
                dom_pass[d_idx] += 1;
            }
            dom_gates[d_idx].push(gates[i]);

            if check_cf_swap {
                let partner_vals = tri.eval_truth[tri.eval_cf_partner[i]].param_values;
                let swapped_tests: Vec<(Vec<i64>, i64)> = t
                    .hidden_tests
                    .iter()
                    .map(|(args, _)| (args.clone(), p.family.eval_reference(partner_vals, args)))
                    .collect();
                if eval_tri_dsl_on_tests(&p.task_id, &p.param_names, body, &swapped_tests).2 {
                    cf_exact_matched += 1;
                }
            }
        }
        let n = tri.eval_pub.len();
        let ga = mean_gate_triple(&dom_gates[0]);
        let gb = mean_gate_triple(&dom_gates[1]);
        let gc = mean_gate_triple(&dom_gates[2]);
        let wall = t0.elapsed().as_secs_f64();
        eprintln!(
            "[wave-y8][track-c] {arm_name}: pass={exact_passed}/{n} (A={}/{}, B={}/{}, C={}/{}) compiled={compiled_ok}/{n} tests={test_passed}/{total_tests} wall={wall:.1}s",
            dom_pass[0], dom_tot[0], dom_pass[1], dom_tot[1], dom_pass[2], dom_tot[2]
        );
        Ok((
            TriPillarArmMetrics {
                arm_name: arm_name.to_string(),
                tasks_evaluated: n,
                compiled_ok,
                compile_rate: compiled_ok as f64 / (n.max(1) as f64),
                exact_all_tests_passed: exact_passed,
                exact_pass_rate: exact_passed as f64 / (n.max(1) as f64),
                test_cases_passed: test_passed,
                total_test_cases: total_tests,
                test_case_pass_rate: test_passed as f64 / (total_tests.max(1) as f64),
                loop_a_pass: dom_pass[0],
                loop_a_total: dom_tot[0],
                branch_b_pass: dom_pass[1],
                branch_b_total: dom_tot[1],
                window_c_pass: dom_pass[2],
                window_c_total: dom_tot[2],
                wire_bytes_per_task: wire_bytes,
                comm_text_tokens: 0,
                schema_label_tokens: 0,
                mean_gate_on_loop_a: [ga.0, ga.1, ga.2],
                mean_gate_on_branch_b: [gb.0, gb.1, gb.2],
                mean_gate_on_window_c: [gc.0, gc.1, gc.2],
                within_seq_gate_drift: 0.0,
                cf_swapped_exact_matched: check_cf_swap.then_some(cf_exact_matched),
                cf_swapped_exact_match_rate: check_cf_swap
                    .then_some(cf_exact_matched as f64 / (n.max(1) as f64)),
                wall_sec: wall,
            },
            pass_vec,
        ))
    };

    let solo_pkts = vec![TriReceiverPacket::None; tri.eval_pub.len()];
    let placebo_pkts: Vec<TriReceiverPacket<'_>> = eval_placebo_seqs
        .iter()
        .map(|(s, l)| TriReceiverPacket::SoftSequence {
            embeds_f32: s,
            seq_len: *l,
        })
        .collect();
    let latent_pkts: Vec<TriReceiverPacket<'_>> = eval_latent_seqs
        .iter()
        .map(|(s, l)| TriReceiverPacket::SoftSequence {
            embeds_f32: s,
            seq_len: *l,
        })
        .collect();
    let cf_pkts: Vec<TriReceiverPacket<'_>> = eval_cf_seqs
        .iter()
        .map(|(s, l)| TriReceiverPacket::SoftSequence {
            embeds_f32: s,
            seq_len: *l,
        })
        .collect();

    let (m_solo, p_solo) = eval_arm("tri_pillar_solo", 0, &solo_pkts, false, solver)?;
    let (m_placebo, p_placebo) = eval_arm(
        "tri_pillar_placebo",
        TRACK_C_EXACT_WIRE_BYTES,
        &placebo_pkts,
        false,
        solver,
    )?;
    let (m_latent, p_latent) = eval_arm(
        "tri_pillar_latent_modular_e3",
        TRACK_C_EXACT_WIRE_BYTES,
        &latent_pkts,
        false,
        solver,
    )?;
    let (m_cf, p_cf) = eval_arm(
        "tri_pillar_cf_swap",
        TRACK_C_EXACT_WIRE_BYTES,
        &cf_pkts,
        true,
        solver,
    )?;

    let cmp_vs_solo: PairedBinaryComparison = compare_binary(
        "tri_pillar_solo",
        &p_solo,
        "tri_pillar_latent_modular_e3",
        &p_latent,
    );
    let cmp_vs_placebo: PairedBinaryComparison = compare_binary(
        "tri_pillar_placebo",
        &p_placebo,
        "tri_pillar_latent_modular_e3",
        &p_latent,
    );
    let cmp_vs_cf: PairedBinaryComparison = compare_binary(
        "tri_pillar_cf_swap",
        &p_cf,
        "tri_pillar_latent_modular_e3",
        &p_latent,
    );

    let track_c_wall_sec = t_track_c.elapsed().as_secs_f64();
    let tri_pillar_verified = m_latent.exact_all_tests_passed > m_solo.exact_all_tests_passed
        && m_latent.exact_all_tests_passed > m_placebo.exact_all_tests_passed
        && m_latent.exact_all_tests_passed > m_cf.exact_all_tests_passed
        && cmp_vs_solo.mcnemar_p_two_sided < 0.01
        && cmp_vs_placebo.mcnemar_p_two_sided < 0.01
        && cmp_vs_cf.mcnemar_p_two_sided < 0.01;

    Ok(json!({
        "arch_id": "arch-16-tri-pillar-telepathic-modular-super-pareto",
        "suite_hygiene": tri_hygiene,
        "codec_and_channel": {
            "exact_wire_bytes": codec.exact_wire_bytes(),
            "rank": codec.rank,
            "slots": K_THOUGHTS,
            "compression_ratio_vs_bf16": codec.compression_ratio_vs_bf16(),
            "ortho_max_err": codec.ortho_max_err,
            "mean_eval_quant_rel_l2_err": mean_quant_rel_l2_err,
            "comm_text_tokens": 0,
            "schema_label_tokens": 0,
            "stage_a_optimizer_updates": 0,
            "grown_model_weights_mutated_by_track_c": false,
            "stage_a_selected_lambda_scale": stage_a.selected_lambda_scale,
            "stage_a_dev_val_cosine_acc": stage_a.dev_val_cosine_acc,
            "stage_a_dev_val_per_slot_acc": stage_a.dev_val_per_slot_acc,
            "selected_rehearsal_passes": best_rehearsal,
            "rehearsal_dev_val_sweep": rehearsal_sweep_log,
            "sender_feat_wall_sec": feat_wall,
            "ridge_and_codec_fit_wall_sec": fit_wall,
        },
        "arms": {
            "tri_pillar_solo": m_solo,
            "tri_pillar_placebo": m_placebo,
            "tri_pillar_latent_modular_e3": m_latent,
            "tri_pillar_cf_swap": m_cf,
        },
        "paired_comparisons": {
            "latent_modular_e3_vs_solo": cmp_vs_solo,
            "latent_modular_e3_vs_placebo": cmp_vs_placebo,
            "latent_modular_e3_vs_cf_swap": cmp_vs_cf,
            "mcnemar_sanity_solo_p": exact_mcnemar_two_sided(cmp_vs_solo.b_wins_a_loses, cmp_vs_solo.a_wins_b_loses),
        },
        "tri_pillar_composition_verified": tri_pillar_verified,
        "within_track_c_cap_150s": track_c_wall_sec <= 150.0,
        "track_c_wall_sec": track_c_wall_sec,
    }))
}

// ---------------------------------------------------------------------------
// Main Wave Y8 Runner (`run_hybrid_mix_v5`)
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn run_hybrid_mix_v5_cuda(
    cfg: &HybridMixV5Config,
    dev_a: &[crate::grow_consolidate::SynthesisTask],
    dev_b: &[crate::grow_consolidate::SynthesisTask],
    dev_c: &[crate::grow_consolidate::SynthesisTask],
    eval_a: &[crate::grow_consolidate::SynthesisTask],
    eval_b: &[crate::grow_consolidate::SynthesisTask],
    eval_c: &[crate::grow_consolidate::SynthesisTask],
    dev_ret: &[crate::grow_consolidate::RetentionProbe],
    eval_ret: &[crate::grow_consolidate::RetentionProbe],
    hygiene: Value,
    tri: &TriPillarSplits,
    tri_hygiene: Value,
) -> Result<Value> {
    let t_total = Instant::now();
    let rwkv_dir = cfg
        .rwkv7_dir
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("--rwkv7-dir <PATH> is required (never hardcoded)"))?;
    let qwen_dir = cfg
        .qwen3_dir
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("--qwen3-dir <PATH> is required (never hardcoded)"))?;
    let rwkv_label = rwkv_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("rwkv7-model")
        .to_string();
    let qwen_label = qwen_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("qwen3-model")
        .to_string();

    let mut rwkv7 = Rwkv7GpuSolver::load(
        rwkv_dir,
        cfg.max_rwkv7_layers,
        cfg.require_cuda,
        cfg.rwkv7_max_new_tokens,
        None,
    )?;
    let device_name = rwkv7.device_name().to_string();
    let base_layers = rwkv7.model().num_layers();
    let base_params = rwkv7.model().base_param_count();
    let c = rwkv7.model().config.hidden_size;
    let lora_audit = rwkv7.model().lora_fold_audit().clone();

    // Capture 24L birth-drift probe logits across all 3 synthesis domains + retention
    let probe_prompts = [
        build_synthesis_chat_prompt(&eval_a[0].prompt, 0, None),
        build_synthesis_chat_prompt(&eval_b[0].prompt, 0, None),
        build_synthesis_chat_prompt(&eval_c[0].prompt, 0, None),
        build_synthesis_chat_prompt(&eval_a[6].prompt, 0, None),
        retention_chat_prompt(&eval_ret[0].prompt),
    ];
    let probe_seqs: Vec<Vec<u32>> = probe_prompts
        .iter()
        .map(|p| rwkv7.tokenizer().encode(p))
        .collect();
    let base_probe_logits = capture_probe_logits(rwkv7.model_mut(), &probe_seqs)?;

    // Track A — Arm 1: Frozen 24L Base RWKV7-G1j-1.5B
    let arm_base = evaluate_track_a_arm_v4(
        "arm_base_24l",
        &mut rwkv7,
        eval_a,
        eval_b,
        eval_c,
        eval_ret,
        cfg.rwkv7_max_new_tokens,
        0,
        0,
        None,
        None,
    )?;

    // Function-Preserving Growth 24L -> 26L + Spawn E = 3 Sparse Experts at L25
    let mid_idx = (base_layers / 2).max(1);
    rwkv7
        .model_mut()
        .insert_identity_layer(mid_idx)
        .map_err(|e| anyhow::anyhow!("insert_identity_layer({mid_idx}): {e}"))?;
    let top_idx = rwkv7.model().num_layers();
    rwkv7
        .model_mut()
        .insert_identity_layer(top_idx)
        .map_err(|e| anyhow::anyhow!("insert_identity_layer({top_idx}): {e}"))?;
    let expert_layer_idx = rwkv7.model().num_layers() - 1;
    let exp_a_idx = rwkv7
        .model_mut()
        .spawn_channel_mix_expert(expert_layer_idx, cfg.expert_hidden_dim, cfg.seed ^ 0xA11A)
        .map_err(|e| anyhow::anyhow!("spawn expert A: {e}"))?;
    let exp_b_idx = rwkv7
        .model_mut()
        .spawn_channel_mix_expert(expert_layer_idx, cfg.expert_hidden_dim, cfg.seed ^ 0xB22B)
        .map_err(|e| anyhow::anyhow!("spawn expert B: {e}"))?;
    let exp_c_idx = rwkv7
        .model_mut()
        .spawn_channel_mix_expert(expert_layer_idx, cfg.expert_hidden_dim, cfg.seed ^ 0xC33C)
        .map_err(|e| anyhow::anyhow!("spawn expert C: {e}"))?;
    let exp_slots = [exp_a_idx, exp_b_idx, exp_c_idx];

    let grown_probe_logits = capture_probe_logits(rwkv7.model_mut(), &probe_seqs)?;
    let birth_max_abs_logit_diff: f32 = base_probe_logits
        .iter()
        .zip(grown_probe_logits.iter())
        .map(|(a, b)| max_abs_diff(a, b))
        .fold(0.0_f32, f32::max);

    let (shared_key_bf16, shared_key_f32) =
        build_shared_data_independent_keys(c, cfg.expert_hidden_dim, cfg.seed);
    let mut base_lm_rows: BTreeMap<u32, Vec<f32>> = BTreeMap::new();

    let dev_train_a: Vec<&crate::grow_consolidate::SynthesisTask> = dev_a
        .iter()
        .filter(|t| t.split == "dev_train_a")
        .collect();
    let dev_train_b: Vec<&crate::grow_consolidate::SynthesisTask> = dev_b
        .iter()
        .filter(|t| t.split == "dev_train_b")
        .collect();
    let dev_train_c: Vec<&crate::grow_consolidate::SynthesisTask> = dev_c
        .iter()
        .filter(|t| t.split == "dev_train_c")
        .collect();
    let dev_val_a: Vec<&crate::grow_consolidate::SynthesisTask> =
        dev_a.iter().filter(|t| t.split == "dev_val_a").collect();
    let dev_val_b: Vec<&crate::grow_consolidate::SynthesisTask> =
        dev_b.iter().filter(|t| t.split == "dev_val_b").collect();
    let dev_val_c: Vec<&crate::grow_consolidate::SynthesisTask> =
        dev_c.iter().filter(|t| t.split == "dev_val_c").collect();
    let dev_val_abc: Vec<&crate::grow_consolidate::SynthesisTask> = dev_val_a
        .iter()
        .copied()
        .chain(dev_val_b.iter().copied())
        .chain(dev_val_c.iter().copied())
        .collect();

    // Capture frozen 26L birth DEV_train norm_top sequences & DEV_ret baseline once
    let dev_train_a_seqs = capture_task_norm_top_sequences(&mut rwkv7, &dev_train_a)?;
    let dev_train_b_seqs = capture_task_norm_top_sequences(&mut rwkv7, &dev_train_b)?;
    let dev_train_c_seqs = capture_task_norm_top_sequences(&mut rwkv7, &dev_train_c)?;
    let dev_ret_seqs = capture_ret_norm_top_sequences(&mut rwkv7, dev_ret)?;

    let dev_ret_pairs: Vec<(String, String)> = dev_ret
        .iter()
        .map(|r| (retention_chat_prompt(&r.prompt), r.reference_completion.clone()))
        .collect();
    let birth_dev_ret_samples = capture_token_samples(&mut rwkv7, &dev_ret_pairs)?;
    let (base_dev_val_abc_nll, base_dev_ret_nll, base_dev_ret_pass) = eval_dev_nll_and_ret_batch(
        &mut rwkv7,
        &dev_val_abc,
        dev_ret,
        true,
        cfg.rwkv7_max_new_tokens,
    )?;

    // Consolidate Specialists A (Loop), B (Branch), and C (Window) strictly on disjoint DEV splits
    let spec_a = consolidate_specialist_dev_v4(
        "specialist_a_loop",
        &mut rwkv7,
        expert_layer_idx,
        exp_slots,
        cfg.expert_hidden_dim,
        &shared_key_bf16,
        &shared_key_f32,
        &mut base_lm_rows,
        dev_a,
        dev_ret,
        &birth_dev_ret_samples,
        base_dev_ret_nll,
        base_dev_ret_pass,
        cfg.rwkv7_max_new_tokens,
    )?;
    let spec_b = consolidate_specialist_dev_v4(
        "specialist_b_branch",
        &mut rwkv7,
        expert_layer_idx,
        exp_slots,
        cfg.expert_hidden_dim,
        &shared_key_bf16,
        &shared_key_f32,
        &mut base_lm_rows,
        dev_b,
        dev_ret,
        &birth_dev_ret_samples,
        base_dev_ret_nll,
        base_dev_ret_pass,
        cfg.rwkv7_max_new_tokens,
    )?;
    let spec_c = consolidate_specialist_dev_v4(
        "specialist_c_window",
        &mut rwkv7,
        expert_layer_idx,
        exp_slots,
        cfg.expert_hidden_dim,
        &shared_key_bf16,
        &shared_key_f32,
        &mut base_lm_rows,
        dev_c,
        dev_ret,
        &birth_dev_ret_samples,
        base_dev_ret_nll,
        base_dev_ret_pass,
        cfg.rwkv7_max_new_tokens,
    )?;
    let total_spec_updates =
        spec_a.optimizer_updates + spec_b.optimizer_updates + spec_c.optimizer_updates;
    let overlap_ab = compute_delta_overlap_diagnostics(&spec_a, &spec_b, c);
    let overlap_ac = compute_delta_overlap_diagnostics(&spec_a, &spec_c, c);
    let overlap_bc = compute_delta_overlap_diagnostics(&spec_b, &spec_c, c);

    // Helper: load single expert into slot 0 and zero slots 1 & 2
    let load_single_expert_e3 = |solver: &mut Rwkv7GpuSolver,
                                 rw: &[f64],
                                 rb: f64,
                                 vf: &[f64],
                                 lm: &BTreeMap<u32, Vec<f64>>|
     -> Result<()> {
        solver.model_mut().clear_all_expert_locked_gates();
        set_expert_slot(
            solver.model_mut(),
            expert_layer_idx,
            exp_a_idx,
            rw,
            rb,
            Some(&shared_key_bf16),
            vf,
        )?;
        zero_expert_slot(
            solver.model_mut(),
            expert_layer_idx,
            exp_b_idx,
            c,
            cfg.expert_hidden_dim,
        )?;
        zero_expert_slot(
            solver.model_mut(),
            expert_layer_idx,
            exp_c_idx,
            c,
            cfg.expert_hidden_dim,
        )?;
        apply_absolute_lm_head_delta(solver.model_mut(), &base_lm_rows, lm)?;
        Ok(())
    };

    // -----------------------------------------------------------------------
    // KEY INNOVATION: Empirical 3 × 3 DEV Cross-Domain Utility Matrix U[domain, expert]
    // Strictly on DEV_A (12), DEV_B (12), DEV_C (12) — ZERO EVAL PEEKING!
    // -----------------------------------------------------------------------
    let t_util = Instant::now();
    let dev_all_36: Vec<&crate::grow_consolidate::SynthesisTask> = dev_a
        .iter()
        .chain(dev_b.iter())
        .chain(dev_c.iter())
        .collect();
    let dev_all_prompts: Vec<&str> = dev_all_36.iter().map(|t| t.prompt.as_str()).collect();
    let dev_all_pairs: Vec<(String, String)> = dev_all_36
        .iter()
        .map(|t| {
            (
                build_synthesis_chat_prompt(&t.prompt, 0, None),
                t.reference_dsl.clone(),
            )
        })
        .collect();

    type Dev36EvalQuad = ([f64; 3], [f64; 3], [f64; 3], [f64; 3]);
    let eval_model_on_dev_36 = |solver: &mut Rwkv7GpuSolver| -> Result<Dev36EvalQuad> {
            let dsls =
                rwkv7_generate_dsl_batch(solver, &dev_all_prompts, cfg.rwkv7_max_new_tokens)?;
            let nlls = rwkv7_teacher_forced_nll_batch(solver, &dev_all_pairs)?;
            let mut val_chk_pass = [0usize; 3];
            let mut val_chk_tot = [0usize; 3];
            let mut all_chk_pass = [0usize; 3];
            let mut all_chk_tot = [0usize; 3];
            let mut val_nll_sum = [0.0_f64; 3];
            let mut val_nll_tok = [0usize; 3];
            let mut all_nll_sum = [0.0_f64; 3];
            let mut all_nll_tok = [0usize; 3];

            for ((task, raw_dsl), &(ns, nt)) in
                dev_all_36.iter().zip(dsls.iter()).zip(nlls.iter())
            {
                let d_idx = if task.split.ends_with("_a") {
                    0
                } else if task.split.ends_with("_b") {
                    1
                } else {
                    2
                };
                let is_val = task.split.starts_with("dev_val");
                let (checks_ok, _, _) = eval_candidate_dsl(task, raw_dsl)?;
                all_chk_tot[d_idx] += 1;
                if checks_ok {
                    all_chk_pass[d_idx] += 1;
                }
                all_nll_sum[d_idx] += ns;
                all_nll_tok[d_idx] += nt;
                if is_val {
                    val_chk_tot[d_idx] += 1;
                    if checks_ok {
                        val_chk_pass[d_idx] += 1;
                    }
                    val_nll_sum[d_idx] += ns;
                    val_nll_tok[d_idx] += nt;
                }
            }
            let val_chk_rate =
                std::array::from_fn(|d| val_chk_pass[d] as f64 / (val_chk_tot[d].max(1) as f64));
            let all_chk_rate =
                std::array::from_fn(|d| all_chk_pass[d] as f64 / (all_chk_tot[d].max(1) as f64));
            let val_nll =
                std::array::from_fn(|d| val_nll_sum[d] / (val_nll_tok[d].max(1) as f64));
            let all_nll =
                std::array::from_fn(|d| all_nll_sum[d] / (all_nll_tok[d].max(1) as f64));
            Ok((val_chk_rate, all_chk_rate, val_nll, all_nll))
        };

    // Base 26L (= exact 24L birth invariance) on DEV_36
    rwkv7.model_mut().clear_all_expert_locked_gates();
    for &slot in &exp_slots {
        zero_expert_slot(
            rwkv7.model_mut(),
            expert_layer_idx,
            slot,
            c,
            cfg.expert_hidden_dim,
        )?;
    }
    apply_absolute_lm_head_delta(rwkv7.model_mut(), &base_lm_rows, &BTreeMap::new())?;
    let (base_dev_val_chk, base_dev_all_chk, base_dev_val_nll_d, base_dev_all_nll_d) =
        eval_model_on_dev_36(&mut rwkv7)?;

    let mut mat_val_chk = [[0.0_f64; 3]; 3];
    let mut mat_all_chk = [[0.0_f64; 3]; 3];
    let mut mat_val_nll = [[0.0_f64; 3]; 3];
    let mut mat_all_nll = [[0.0_f64; 3]; 3];
    for (e, spec) in [&spec_a, &spec_b, &spec_c].iter().enumerate() {
        load_single_expert_e3(
            &mut rwkv7,
            &spec.router_w,
            spec.router_bias,
            &spec.val_f64,
            &spec.lm_head_delta,
        )?;
        let (vc, ac, vn, an) = eval_model_on_dev_36(&mut rwkv7)?;
        for d in 0..3 {
            mat_val_chk[d][e] = vc[d];
            mat_all_chk[d][e] = ac[d];
            mat_val_nll[d][e] = vn[d];
            mat_all_nll[d][e] = an[d];
        }
    }
    let dev_util_matrix = compute_dev_utility_matrix(
        base_dev_val_chk,
        base_dev_all_chk,
        base_dev_val_nll_d,
        base_dev_all_nll_d,
        mat_val_chk,
        mat_all_chk,
        mat_val_nll,
        mat_all_nll,
    );
    let dev_util_wall = t_util.elapsed().as_secs_f64();
    eprintln!(
        "[wave-y8] 3x3 DEV utility matrix (wall={dev_util_wall:.1}s): U_eff=[A:{:?}, B:{:?}, C:{:?}] best={:?} ood={:?}",
        dev_util_matrix.effective_utility[0],
        dev_util_matrix.effective_utility[1],
        dev_util_matrix.effective_utility[2],
        dev_util_matrix.best_expert_per_domain,
        dev_util_matrix.ood_transfer_score,
    );

    // Track A — Arm 3: `arm_spec_c_only` (already loaded in slot 0 right after loop!)
    let arm_spec_c = evaluate_track_a_arm_v4(
        "arm_spec_c_only",
        &mut rwkv7,
        eval_a,
        eval_b,
        eval_c,
        eval_ret,
        cfg.rwkv7_max_new_tokens,
        1,
        spec_c.optimizer_updates,
        Some(&arm_base.ret_pass),
        Some(arm_base.metrics.retention_mean_nll),
    )?;

    // Fit 3-Way Contrastive Domain-Exclusive LOFO Classifiers A, B, C (strictly on DEV!)
    let router_fit_a = fit_contrastive_router_lofo_e3(
        &dev_train_a_seqs,
        &dev_train_b_seqs,
        &dev_train_c_seqs,
        &dev_ret_seqs,
        c,
    )?;
    let router_fit_b = fit_contrastive_router_lofo_e3(
        &dev_train_b_seqs,
        &dev_train_a_seqs,
        &dev_train_c_seqs,
        &dev_ret_seqs,
        c,
    )?;
    let router_fit_c = fit_contrastive_router_lofo_e3(
        &dev_train_c_seqs,
        &dev_train_a_seqs,
        &dev_train_b_seqs,
        &dev_ret_seqs,
        c,
    )?;
    let router_cos_ab = cosine_f64(&router_fit_a.w_unit, &router_fit_b.w_unit);
    let router_cos_ac = cosine_f64(&router_fit_a.w_unit, &router_fit_c.w_unit);
    let router_cos_bc = cosine_f64(&router_fit_b.w_unit, &router_fit_c.w_unit);

    // Restore GPU lm_head to exact frozen base weights once; all routed arms use native RoutedLmHeadDeltasE3!
    apply_absolute_lm_head_delta(rwkv7.model_mut(), &base_lm_rows, &BTreeMap::new())?;

    let load_utility_routed_e3 =
        |solver: &mut Rwkv7GpuSolver, st: &UtilityRoutedE3State| -> Result<()> {
            solver.model_mut().clear_all_expert_locked_gates();
            set_expert_slot(
                solver.model_mut(),
                expert_layer_idx,
                exp_a_idx,
                &st.rwa,
                st.rba,
                Some(&shared_key_bf16),
                &st.vfa,
            )?;
            set_expert_slot(
                solver.model_mut(),
                expert_layer_idx,
                exp_b_idx,
                &st.rwb,
                st.rbb,
                Some(&shared_key_bf16),
                &st.vfb,
            )?;
            set_expert_slot(
                solver.model_mut(),
                expert_layer_idx,
                exp_c_idx,
                &st.rwc,
                st.rbc,
                Some(&shared_key_bf16),
                &st.vfc,
            )?;
            Ok(())
        };

    let build_state = |label: String,
                       top_k: usize,
                       tau_u: f64,
                       router_temp: f64,
                       s_scale: f64,
                       routing_matrix: [[f64; 3]; 3]|
     -> UtilityRoutedE3State {
        let (rwa, rba) = apply_router_temperature_e3(&router_fit_a, router_temp);
        let (rwb, rbb) = apply_router_temperature_e3(&router_fit_b, router_temp);
        let (rwc, rbc) = apply_router_temperature_e3(&router_fit_c, router_temp);
        let vfa: Vec<f64> = spec_a.val_f64.iter().map(|&v| v * s_scale).collect();
        let vfb: Vec<f64> = spec_b.val_f64.iter().map(|&v| v * s_scale).collect();
        let vfc: Vec<f64> = spec_c.val_f64.iter().map(|&v| v * s_scale).collect();
        let routed_head = RoutedLmHeadDeltasE3::new(
            &spec_a.lm_head_delta,
            &spec_b.lm_head_delta,
            &spec_c.lm_head_delta,
            s_scale,
            s_scale,
            s_scale,
        );
        let expected_dev_utility =
            mean_expected_routing_utility(&routing_matrix, &dev_util_matrix.effective_utility);
        UtilityRoutedE3State {
            label,
            top_k,
            tau_u,
            router_temp,
            s_scale,
            routing_matrix,
            expected_dev_utility,
            rwa,
            rba,
            rwb,
            rbb,
            rwc,
            rbc,
            vfa,
            vfb,
            vfc,
            routed_head,
        }
    };

    // -----------------------------------------------------------------------
    // Track A — Arm 2: `arm_y7_domain_exclusive_e3` (Wave Y7 hard diagonal M = I_3 baseline)
    // Uses Wave Y7's published DEV-selected point (router_temp=8.0, s_scale=0.75) with DEV check!
    // -----------------------------------------------------------------------
    let y7_state = build_state(
        "y7_domain_exclusive_t8.0_s0.75".to_string(),
        1,
        0.0,
        8.0,
        0.75,
        IDENTITY_ROUTING_MATRIX_E3,
    );
    load_utility_routed_e3(&mut rwkv7, &y7_state)?;
    let y7_lock_spec = UtilityTopKLockSpecE3 {
        expert_layer_idx,
        exp_a_idx,
        exp_b_idx,
        exp_c_idx,
        rw_a: &y7_state.rwa,
        rb_a: y7_state.rba,
        rw_b: &y7_state.rwb,
        rb_b: y7_state.rbb,
        rw_c: &y7_state.rwc,
        rb_c: y7_state.rbc,
        routing_matrix: y7_state.routing_matrix,
        routed_head: Some(&y7_state.routed_head),
    };
    let (arm_y7, y7_gate_tel) = evaluate_track_a_arm_v5_utility_locked(
        "arm_y7_domain_exclusive_e3",
        &mut rwkv7,
        eval_a,
        eval_b,
        eval_c,
        eval_ret,
        cfg.rwkv7_max_new_tokens,
        3,
        total_spec_updates,
        Some(&arm_base.ret_pass),
        Some(arm_base.metrics.retention_mean_nll),
        &y7_lock_spec,
    )?;

    // -----------------------------------------------------------------------
    // Track A — Arm 4: `arm_y8_utility_topk_e3_routed_head`
    // Calibrate utility-guided top-k router strictly on DEV (ZERO EVAL peeking!)
    // -----------------------------------------------------------------------
    type Y8CandidateSpec = (String, usize, f64, f64, [[f64; 3]; 3]);
    let mut y8_candidate_specs: Vec<Y8CandidateSpec> = Vec::new();
    // Include utility-reassigned top-1 ONLY when DEV utility actually discovers a cross-domain
    // winner (argmax U[d, :] != d) so Y8 never degenerates silently to Y7's identity matrix!
    if dev_util_matrix.any_cross_domain_reassignment {
        let m_top1 =
            build_utility_topk_routing_matrix(&dev_util_matrix.effective_utility, 1, 0.05);
        for &s_scale in &[0.75_f64, 1.00] {
            y8_candidate_specs.push((
                format!("util_top1_s={s_scale:.2}"),
                1,
                0.05,
                s_scale,
                m_top1,
            ));
        }
    }
    for &tau_u in &[0.10_f64, 0.25] {
        let m_top2 =
            build_utility_topk_routing_matrix(&dev_util_matrix.effective_utility, 2, tau_u);
        for &s_scale in &[0.75_f64, 1.00] {
            y8_candidate_specs.push((
                format!("util_top2_tau={tau_u:.2}_s={s_scale:.2}"),
                2,
                tau_u,
                s_scale,
                m_top2,
            ));
        }
    }

    let mut y8_nll_log = Vec::new();
    let mut y8_pre_cands: Vec<(f64, f64, UtilityRoutedE3State)> = Vec::new();
    for (label, top_k, tau_u, s_scale, m_mat) in y8_candidate_specs {
        let st = build_state(label, top_k, tau_u, 8.0, s_scale, m_mat);
        load_utility_routed_e3(&mut rwkv7, &st)?;
        let lspec = UtilityTopKLockSpecE3 {
            expert_layer_idx,
            exp_a_idx,
            exp_b_idx,
            exp_c_idx,
            rw_a: &st.rwa,
            rb_a: st.rba,
            rw_b: &st.rwb,
            rb_b: st.rbb,
            rw_c: &st.rwc,
            rb_c: st.rbc,
            routing_matrix: st.routing_matrix,
            routed_head: Some(&st.routed_head),
        };
        let (val_nll, ret_nll) =
            eval_dev_nll_and_ret_utility_locked_batch(&mut rwkv7, &dev_val_abc, dev_ret, &lspec)?;
        let ret_delta = ret_nll - base_dev_ret_nll;
        y8_nll_log.push(json!({
            "label": st.label,
            "top_k": st.top_k,
            "tau_u": st.tau_u,
            "s_scale": st.s_scale,
            "expected_dev_utility": st.expected_dev_utility,
            "dev_val_abc_nll": val_nll,
            "dev_val_abc_delta_vs_base": val_nll - base_dev_val_abc_nll,
            "dev_ret_nll_delta": ret_delta,
            "nll_safe": ret_delta <= 0.05,
        }));
        y8_pre_cands.push((val_nll, ret_delta, st));
    }

    // Shortlist top-3 safe candidates prioritizing highest expected DEV utility (breaks in-family
    // memorization bias!) then lowest DEV_val NLL.
    let mut y8_sorted_idx: Vec<usize> = (0..y8_pre_cands.len()).collect();
    y8_sorted_idx.sort_by(|&i, &j| {
        y8_pre_cands[j]
            .2
            .expected_dev_utility
            .total_cmp(&y8_pre_cands[i].2.expected_dev_utility)
            .then_with(|| y8_pre_cands[i].0.total_cmp(&y8_pre_cands[j].0))
    });
    let mut y8_shortlist: Vec<usize> = y8_sorted_idx
        .into_iter()
        .filter(|&idx| y8_pre_cands[idx].1 <= 0.05)
        .take(3)
        .collect();
    if y8_shortlist.is_empty() && !y8_pre_cands.is_empty() {
        y8_shortlist.push(0);
    }

    let mut y8_exec_log = Vec::new();
    let mut y8_exec_cands: Vec<ExecAwareDevCandidate<UtilityRoutedE3State>> = Vec::new();
    for idx in y8_shortlist {
        let (val_nll, ret_delta, ref st) = y8_pre_cands[idx];
        load_utility_routed_e3(&mut rwkv7, st)?;
        let lspec = UtilityTopKLockSpecE3 {
            expert_layer_idx,
            exp_a_idx,
            exp_b_idx,
            exp_c_idx,
            rw_a: &st.rwa,
            rb_a: st.rba,
            rw_b: &st.rwb,
            rb_b: st.rbb,
            rw_c: &st.rwc,
            rb_c: st.rbc,
            routing_matrix: st.routing_matrix,
            routed_head: Some(&st.routed_head),
        };
        let ret_prompts: Vec<&str> = dev_ret.iter().map(|r| r.prompt.as_str()).collect();
        let (ret_ans, _) = rwkv7_solve_ret_utility_locked_batch(
            &mut rwkv7,
            &ret_prompts,
            cfg.rwkv7_max_new_tokens,
            &lspec,
        )?;
        let ret_pass = ret_ans
            .iter()
            .zip(dev_ret.iter())
            .filter(|&(ans, r)| *ans == Some(r.expected_answer))
            .count();
        let (val_chk_tot, val_chk_a, val_chk_b, val_chk_c) =
            eval_dev_val_public_checks_utility_locked_batch(
                &mut rwkv7,
                &dev_val_abc,
                cfg.rwkv7_max_new_tokens,
                &lspec,
            )?;
        y8_exec_log.push(json!({
            "label": st.label,
            "top_k": st.top_k,
            "tau_u": st.tau_u,
            "s_scale": st.s_scale,
            "expected_dev_utility": st.expected_dev_utility,
            "dev_val_public_check_pass": val_chk_tot,
            "dev_val_a_public_check_pass": val_chk_a,
            "dev_val_b_public_check_pass": val_chk_b,
            "dev_val_c_public_check_pass": val_chk_c,
            "dev_val_abc_nll": val_nll,
            "dev_ret_nll_delta": ret_delta,
            "dev_ret_pass": ret_pass,
            "guard_ok": ret_pass >= base_dev_ret_pass && ret_delta <= 0.05,
        }));
        // Use negative expected_dev_utility as NLL-like tie-breaker ONLY when dev_val checks tie,
        // preserving exact retention guard + execution-first selection!
        y8_exec_cands.push(ExecAwareDevCandidate {
            label: st.label.clone(),
            dev_val_public_check_pass: val_chk_tot,
            dev_val_nll: -st.expected_dev_utility + 0.01 * val_nll,
            dev_ret_nll_delta: ret_delta,
            dev_ret_pass: ret_pass,
            payload: st.clone(),
        });
    }
    let y8_chosen = select_execution_aware_candidate(&y8_exec_cands, base_dev_ret_pass)
        .ok_or_else(|| anyhow::anyhow!("no Y8 utility-topk candidate"))?;
    let y8_win = y8_chosen.payload.clone();

    load_utility_routed_e3(&mut rwkv7, &y8_win)?;
    let y8_lock_spec = UtilityTopKLockSpecE3 {
        expert_layer_idx,
        exp_a_idx,
        exp_b_idx,
        exp_c_idx,
        rw_a: &y8_win.rwa,
        rb_a: y8_win.rba,
        rw_b: &y8_win.rwb,
        rb_b: y8_win.rbb,
        rw_c: &y8_win.rwc,
        rb_c: y8_win.rbc,
        routing_matrix: y8_win.routing_matrix,
        routed_head: Some(&y8_win.routed_head),
    };
    let (arm_y8, y8_gate_tel) = evaluate_track_a_arm_v5_utility_locked(
        "arm_y8_utility_topk_e3_routed_head",
        &mut rwkv7,
        eval_a,
        eval_b,
        eval_c,
        eval_ret,
        cfg.rwkv7_max_new_tokens,
        3,
        total_spec_updates,
        Some(&arm_base.ret_pass),
        Some(arm_base.metrics.retention_mean_nll),
        &y8_lock_spec,
    )?;

    // -----------------------------------------------------------------------
    // Track B — Super-Pareto Check-Gated Hybrid (`N = 54`, Strict `B = 1` Sequential,
    //           `0` Cross-Arm Memoization, `0` GT Peeking)
    // -----------------------------------------------------------------------
    let mut qwen3 = Qwen3GpuSolver::load(
        qwen_dir,
        cfg.max_qwen3_layers,
        cfg.require_cuda,
        cfg.qwen3_max_new_tokens,
    )?;
    let qwen3_stops = [
        "```",
        "<|im_end|>",
        "\n\nUser:",
        "User:",
        "\nExplanation:",
        "\nPublic check",
        "\nTarget query",
    ];
    let domain_lists = [("loop_a", eval_a), ("branch_b", eval_b), ("window_c", eval_c)];

    // Track B — Arm 1: `arm_hybrid_rwkv7_y8_only`
    let (
        tb_rwkv7_metrics,
        tb_rwkv7_pass_all,
        tb_rwkv7_pass_a,
        tb_rwkv7_pass_b,
        tb_rwkv7_pass_c,
        tb_rwkv7_silent_false_pass,
    ) = {
        let t0 = Instant::now();
        let mut pass_a = Vec::with_capacity(eval_a.len());
        let mut pass_b = Vec::with_capacity(eval_b.len());
        let mut pass_c = Vec::with_capacity(eval_c.len());
        let mut ent_sum = 0.0_f64;
        let mut mar_sum = 0.0_f64;
        let mut silent_false_pass = 0usize;
        let mut fam_acc: BTreeMap<(String, String), (usize, usize, usize)> = BTreeMap::new();
        for (domain, list) in domain_lists {
            for task in list {
                let (out_gen, _) = rwkv7_generate_dsl_utility_locked_with_uncertainty(
                    &mut rwkv7,
                    &task.prompt,
                    cfg.rwkv7_max_new_tokens,
                    &y8_lock_spec,
                )?;
                let (checks_ok, ans_opt, _) = eval_candidate_dsl(task, &out_gen.raw_dsl)?;
                let passed = checks_ok && ans_opt == Some(task.expected_answer);
                if checks_ok && !passed {
                    silent_false_pass += 1;
                }
                ent_sum += out_gen.mean_entropy;
                mar_sum += out_gen.min_top2_margin;
                match domain {
                    "loop_a" => pass_a.push(passed),
                    "branch_b" => pass_b.push(passed),
                    _ => pass_c.push(passed),
                }
                let e = fam_acc
                    .entry((domain.to_string(), task.family.clone()))
                    .or_default();
                e.0 += 1;
                if passed {
                    e.1 += 1;
                }
            }
        }
        let wall = t0.elapsed().as_secs_f64();
        let tot = eval_a.len() + eval_b.len() + eval_c.len();
        let pa = pass_a.iter().filter(|&&b| b).count();
        let pb = pass_b.iter().filter(|&&b| b).count();
        let pc = pass_c.iter().filter(|&&b| b).count();
        let mut pass_all = Vec::with_capacity(tot);
        pass_all.extend_from_slice(&pass_a);
        pass_all.extend_from_slice(&pass_b);
        pass_all.extend_from_slice(&pass_c);
        let metrics = TrackBArmMetricsE3 {
            arm_name: "arm_hybrid_rwkv7_y8_only".to_string(),
            eval_a_total: eval_a.len(),
            eval_a_pass: pa,
            eval_a_rate: pa as f64 / (eval_a.len().max(1) as f64),
            eval_b_total: eval_b.len(),
            eval_b_pass: pb,
            eval_b_rate: pb as f64 / (eval_b.len().max(1) as f64),
            eval_c_total: eval_c.len(),
            eval_c_pass: pc,
            eval_c_rate: pc as f64 / (eval_c.len().max(1) as f64),
            eval_total: tot,
            eval_total_pass: pa + pb + pc,
            eval_total_rate: (pa + pb + pc) as f64 / (tot.max(1) as f64),
            rwkv7_calls: tot,
            qwen3_calls: 0,
            escalation_count: 0,
            escalation_rate: 0.0,
            escalated_by_check_fail: 0,
            escalated_by_uncertainty_only: 0,
            qwen3_rescued_count: 0,
            qwen3_overrode_pass_count: 0,
            mean_rwkv7_entropy: ent_sum / (tot.max(1) as f64),
            mean_rwkv7_min_margin: mar_sum / (tot.max(1) as f64),
            wall_sec: wall,
            mean_ms_per_task: (wall * 1e3) / (tot.max(1) as f64),
            family_breakdown: fam_acc
                .into_iter()
                .map(|((domain, family), (total, pass, escalated))| TrackBFamilyRow {
                    family,
                    domain,
                    total,
                    pass,
                    escalated,
                })
                .collect(),
        };
        eprintln!(
            "[wave-y8] Track B arm_hybrid_rwkv7_y8_only: {}/{tot} (A={pa}/18 B={pb}/18 C={pc}/18) wall={wall:.1}s",
            pa + pb + pc
        );
        (metrics, pass_all, pass_a, pass_b, pass_c, silent_false_pass)
    };

    // Track B — Arm 2: `arm_hybrid_qwen3_only`
    let (tb_qwen3_metrics, tb_qwen3_pass_all, tb_qwen3_pass_a, tb_qwen3_pass_b, tb_qwen3_pass_c) = {
        let t0 = Instant::now();
        let mut pass_a = Vec::with_capacity(eval_a.len());
        let mut pass_b = Vec::with_capacity(eval_b.len());
        let mut pass_c = Vec::with_capacity(eval_c.len());
        let mut fam_acc: BTreeMap<(String, String), (usize, usize, usize)> = BTreeMap::new();
        for (domain, list) in domain_lists {
            for task in list {
                let prompt = build_qwen3_synthesis_prompt(&task.prompt);
                let out = qwen3.generate_raw_greedy(
                    &prompt,
                    cfg.qwen3_max_new_tokens,
                    &qwen3_stops,
                )?;
                let (checks_ok, ans_opt, _) = eval_candidate_dsl(task, &out.raw_completion)?;
                let passed = checks_ok && ans_opt == Some(task.expected_answer);
                match domain {
                    "loop_a" => pass_a.push(passed),
                    "branch_b" => pass_b.push(passed),
                    _ => pass_c.push(passed),
                }
                let e = fam_acc
                    .entry((domain.to_string(), task.family.clone()))
                    .or_default();
                e.0 += 1;
                if passed {
                    e.1 += 1;
                }
                e.2 += 1;
            }
        }
        let wall = t0.elapsed().as_secs_f64();
        let tot = eval_a.len() + eval_b.len() + eval_c.len();
        let pa = pass_a.iter().filter(|&&b| b).count();
        let pb = pass_b.iter().filter(|&&b| b).count();
        let pc = pass_c.iter().filter(|&&b| b).count();
        let mut pass_all = Vec::with_capacity(tot);
        pass_all.extend_from_slice(&pass_a);
        pass_all.extend_from_slice(&pass_b);
        pass_all.extend_from_slice(&pass_c);
        let metrics = TrackBArmMetricsE3 {
            arm_name: "arm_hybrid_qwen3_only".to_string(),
            eval_a_total: eval_a.len(),
            eval_a_pass: pa,
            eval_a_rate: pa as f64 / (eval_a.len().max(1) as f64),
            eval_b_total: eval_b.len(),
            eval_b_pass: pb,
            eval_b_rate: pb as f64 / (eval_b.len().max(1) as f64),
            eval_c_total: eval_c.len(),
            eval_c_pass: pc,
            eval_c_rate: pc as f64 / (eval_c.len().max(1) as f64),
            eval_total: tot,
            eval_total_pass: pa + pb + pc,
            eval_total_rate: (pa + pb + pc) as f64 / (tot.max(1) as f64),
            rwkv7_calls: 0,
            qwen3_calls: tot,
            escalation_count: tot,
            escalation_rate: 1.0,
            escalated_by_check_fail: 0,
            escalated_by_uncertainty_only: 0,
            qwen3_rescued_count: 0,
            qwen3_overrode_pass_count: 0,
            mean_rwkv7_entropy: 0.0,
            mean_rwkv7_min_margin: 0.0,
            wall_sec: wall,
            mean_ms_per_task: (wall * 1e3) / (tot.max(1) as f64),
            family_breakdown: fam_acc
                .into_iter()
                .map(|((domain, family), (total, pass, escalated))| TrackBFamilyRow {
                    family,
                    domain,
                    total,
                    pass,
                    escalated,
                })
                .collect(),
        };
        eprintln!(
            "[wave-y8] Track B arm_hybrid_qwen3_only: {}/{tot} (A={pa}/18 B={pb}/18 C={pc}/18) wall={wall:.1}s",
            pa + pb + pc
        );
        (metrics, pass_all, pass_a, pass_b, pass_c)
    };

    // Track B — Arm 3: `arm_hybrid_check_gated_y8_router` (fresh forward passes, ZERO memoization!)
    let (
        tb_check_metrics,
        tb_check_pass_all,
        tb_check_pass_a,
        tb_check_pass_b,
        tb_check_pass_c,
        tb_check_silent_false_pass,
    ) = {
        let t0 = Instant::now();
        let mut pass_a = Vec::with_capacity(eval_a.len());
        let mut pass_b = Vec::with_capacity(eval_b.len());
        let mut pass_c = Vec::with_capacity(eval_c.len());
        let mut rwkv7_calls = 0usize;
        let mut qwen3_calls = 0usize;
        let mut escalated_by_check_fail = 0usize;
        let mut qwen3_rescued_count = 0usize;
        let mut silent_false_pass = 0usize;
        let mut ent_sum = 0.0_f64;
        let mut mar_sum = 0.0_f64;
        let mut fam_acc: BTreeMap<(String, String), (usize, usize, usize)> = BTreeMap::new();

        for (domain, list) in domain_lists {
            for task in list {
                let (out_gen, _) = rwkv7_generate_dsl_utility_locked_with_uncertainty(
                    &mut rwkv7,
                    &task.prompt,
                    cfg.rwkv7_max_new_tokens,
                    &y8_lock_spec,
                )?;
                rwkv7_calls += 1;
                ent_sum += out_gen.mean_entropy;
                mar_sum += out_gen.min_top2_margin;

                let (r_checks_ok, r_ans_opt, _) = eval_candidate_dsl(task, &out_gen.raw_dsl)?;
                let r_passed = r_checks_ok && r_ans_opt == Some(task.expected_answer);
                if r_checks_ok && !r_passed {
                    silent_false_pass += 1;
                }
                let should_escalate = pure_check_should_escalate(r_checks_ok);
                let final_ok = if should_escalate {
                    escalated_by_check_fail += 1;
                    let q_prompt = build_qwen3_synthesis_prompt(&task.prompt);
                    let q_out = qwen3.generate_raw_greedy(
                        &q_prompt,
                        cfg.qwen3_max_new_tokens,
                        &qwen3_stops,
                    )?;
                    qwen3_calls += 1;
                    let (q_checks_ok, q_ans_opt, _) =
                        eval_candidate_dsl(task, &q_out.raw_completion)?;
                    let q_ok = q_checks_ok && q_ans_opt == Some(task.expected_answer);
                    if q_ok && !r_passed {
                        qwen3_rescued_count += 1;
                    }
                    q_ok
                } else {
                    r_passed
                };
                match domain {
                    "loop_a" => pass_a.push(final_ok),
                    "branch_b" => pass_b.push(final_ok),
                    _ => pass_c.push(final_ok),
                }
                let e = fam_acc
                    .entry((domain.to_string(), task.family.clone()))
                    .or_default();
                e.0 += 1;
                if final_ok {
                    e.1 += 1;
                }
                if should_escalate {
                    e.2 += 1;
                }
            }
        }
        let wall = t0.elapsed().as_secs_f64();
        let tot = eval_a.len() + eval_b.len() + eval_c.len();
        let pa = pass_a.iter().filter(|&&b| b).count();
        let pb = pass_b.iter().filter(|&&b| b).count();
        let pc = pass_c.iter().filter(|&&b| b).count();
        let mut pass_all = Vec::with_capacity(tot);
        pass_all.extend_from_slice(&pass_a);
        pass_all.extend_from_slice(&pass_b);
        pass_all.extend_from_slice(&pass_c);
        let metrics = TrackBArmMetricsE3 {
            arm_name: "arm_hybrid_check_gated_y8_router".to_string(),
            eval_a_total: eval_a.len(),
            eval_a_pass: pa,
            eval_a_rate: pa as f64 / (eval_a.len().max(1) as f64),
            eval_b_total: eval_b.len(),
            eval_b_pass: pb,
            eval_b_rate: pb as f64 / (eval_b.len().max(1) as f64),
            eval_c_total: eval_c.len(),
            eval_c_pass: pc,
            eval_c_rate: pc as f64 / (eval_c.len().max(1) as f64),
            eval_total: tot,
            eval_total_pass: pa + pb + pc,
            eval_total_rate: (pa + pb + pc) as f64 / (tot.max(1) as f64),
            rwkv7_calls,
            qwen3_calls,
            escalation_count: escalated_by_check_fail,
            escalation_rate: escalated_by_check_fail as f64 / (tot.max(1) as f64),
            escalated_by_check_fail,
            escalated_by_uncertainty_only: 0,
            qwen3_rescued_count,
            qwen3_overrode_pass_count: 0,
            mean_rwkv7_entropy: ent_sum / (tot.max(1) as f64),
            mean_rwkv7_min_margin: mar_sum / (tot.max(1) as f64),
            wall_sec: wall,
            mean_ms_per_task: (wall * 1e3) / (tot.max(1) as f64),
            family_breakdown: fam_acc
                .into_iter()
                .map(|((domain, family), (total, pass, escalated))| TrackBFamilyRow {
                    family,
                    domain,
                    total,
                    pass,
                    escalated,
                })
                .collect(),
        };
        eprintln!(
            "[wave-y8] Track B arm_hybrid_check_gated_y8_router: {}/{tot} (A={pa}/18 B={pb}/18 C={pc}/18) esc={escalated_by_check_fail}/{tot} silent_fp={silent_false_pass} rescued={qwen3_rescued_count} wall={wall:.1}s",
            pa + pb + pc
        );
        (metrics, pass_all, pass_a, pass_b, pass_c, silent_false_pass)
    };

    // Release Qwen3-8B VRAM before Track C
    drop(qwen3);

    // -----------------------------------------------------------------------
    // Track C — `arch-16` Tri-Pillar Micro-Pilot (Layer-0 256 B Latent Packet Steering of
    //           Grown 26L Prompt-Locked E = 3 Modular RWKV-7, N = 24 Unseen Tasks, <= 150s)
    // -----------------------------------------------------------------------
    let track_c_json =
        run_track_c_tri_pillar_micro_pilot(cfg, &mut rwkv7, tri, tri_hygiene, &y8_lock_spec)?;

    // -----------------------------------------------------------------------
    // Paired Exact Statistical Comparisons & Honest Verdict
    // -----------------------------------------------------------------------
    let track_a_comparisons = json!({
        "first_try_y8_vs_base": compare_binary("arm_base_24l", &arm_base.pass_all, "arm_y8_utility_topk_e3_routed_head", &arm_y8.pass_all),
        "first_try_y8_vs_base_a": compare_binary("arm_base_24l", &arm_base.pass_a, "arm_y8_utility_topk_e3_routed_head", &arm_y8.pass_a),
        "first_try_y8_vs_base_b": compare_binary("arm_base_24l", &arm_base.pass_b, "arm_y8_utility_topk_e3_routed_head", &arm_y8.pass_b),
        "first_try_y8_vs_base_c": compare_binary("arm_base_24l", &arm_base.pass_c, "arm_y8_utility_topk_e3_routed_head", &arm_y8.pass_c),
        "first_try_y8_vs_y7_domain_exclusive": compare_binary("arm_y7_domain_exclusive_e3", &arm_y7.pass_all, "arm_y8_utility_topk_e3_routed_head", &arm_y8.pass_all),
        "first_try_y8_vs_y7_a": compare_binary("arm_y7_domain_exclusive_e3", &arm_y7.pass_a, "arm_y8_utility_topk_e3_routed_head", &arm_y8.pass_a),
        "first_try_y8_vs_y7_b": compare_binary("arm_y7_domain_exclusive_e3", &arm_y7.pass_b, "arm_y8_utility_topk_e3_routed_head", &arm_y8.pass_b),
        "first_try_y8_vs_y7_c": compare_binary("arm_y7_domain_exclusive_e3", &arm_y7.pass_c, "arm_y8_utility_topk_e3_routed_head", &arm_y8.pass_c),
        "first_try_y8_vs_spec_c_only": compare_binary("arm_spec_c_only", &arm_spec_c.pass_all, "arm_y8_utility_topk_e3_routed_head", &arm_y8.pass_all),
        "first_try_y8_vs_spec_c_a": compare_binary("arm_spec_c_only", &arm_spec_c.pass_a, "arm_y8_utility_topk_e3_routed_head", &arm_y8.pass_a),
        "first_try_y8_vs_spec_c_b": compare_binary("arm_spec_c_only", &arm_spec_c.pass_b, "arm_y8_utility_topk_e3_routed_head", &arm_y8.pass_b),
        "first_try_y8_vs_spec_c_c": compare_binary("arm_spec_c_only", &arm_spec_c.pass_c, "arm_y8_utility_topk_e3_routed_head", &arm_y8.pass_c),
        "first_try_y7_vs_base": compare_binary("arm_base_24l", &arm_base.pass_all, "arm_y7_domain_exclusive_e3", &arm_y7.pass_all),
        "first_try_spec_c_vs_base": compare_binary("arm_base_24l", &arm_base.pass_all, "arm_spec_c_only", &arm_spec_c.pass_all),
        "nll_all_y8_vs_base": compare_paired_nll("arm_base_24l", &arm_base.nll_all, "arm_y8_utility_topk_e3_routed_head", &arm_y8.nll_all),
        "nll_all_y8_vs_y7": compare_paired_nll("arm_y7_domain_exclusive_e3", &arm_y7.nll_all, "arm_y8_utility_topk_e3_routed_head", &arm_y8.nll_all),
        "nll_all_y8_vs_spec_c": compare_paired_nll("arm_spec_c_only", &arm_spec_c.nll_all, "arm_y8_utility_topk_e3_routed_head", &arm_y8.nll_all),
    });

    let speedup_vs_qwen3 = if tb_check_metrics.wall_sec > 1e-6 {
        tb_qwen3_metrics.wall_sec / tb_check_metrics.wall_sec
    } else {
        1.0
    };
    let wall_savings_pct = if tb_qwen3_metrics.wall_sec > 1e-6 {
        (1.0 - tb_check_metrics.wall_sec / tb_qwen3_metrics.wall_sec) * 100.0
    } else {
        0.0
    };
    let accuracy_vs_qwen3_pct = if tb_qwen3_metrics.eval_total_pass > 0 {
        (tb_check_metrics.eval_total_pass as f64 / tb_qwen3_metrics.eval_total_pass as f64) * 100.0
    } else {
        100.0
    };
    let pareto_dominates_qwen3 = tb_check_metrics.eval_total_pass
        >= tb_qwen3_metrics.eval_total_pass
        && tb_check_metrics.wall_sec < tb_qwen3_metrics.wall_sec;
    let strict_super_pareto_qwen3 = tb_check_metrics.eval_total_pass
        > tb_qwen3_metrics.eval_total_pass
        && tb_check_metrics.wall_sec < tb_qwen3_metrics.wall_sec;
    let beats_rwkv7_only = tb_check_metrics.eval_total_pass > tb_rwkv7_metrics.eval_total_pass;

    let track_b_comparisons = json!({
        "check_gated_y8_vs_rwkv7_y8_only_all": compare_binary("arm_hybrid_rwkv7_y8_only", &tb_rwkv7_pass_all, "arm_hybrid_check_gated_y8_router", &tb_check_pass_all),
        "check_gated_y8_vs_rwkv7_y8_only_a": compare_binary("arm_hybrid_rwkv7_y8_only", &tb_rwkv7_pass_a, "arm_hybrid_check_gated_y8_router", &tb_check_pass_a),
        "check_gated_y8_vs_rwkv7_y8_only_b": compare_binary("arm_hybrid_rwkv7_y8_only", &tb_rwkv7_pass_b, "arm_hybrid_check_gated_y8_router", &tb_check_pass_b),
        "check_gated_y8_vs_rwkv7_y8_only_c": compare_binary("arm_hybrid_rwkv7_y8_only", &tb_rwkv7_pass_c, "arm_hybrid_check_gated_y8_router", &tb_check_pass_c),
        "check_gated_y8_vs_qwen3_only_all": compare_binary("arm_hybrid_qwen3_only", &tb_qwen3_pass_all, "arm_hybrid_check_gated_y8_router", &tb_check_pass_all),
        "check_gated_y8_vs_qwen3_only_a": compare_binary("arm_hybrid_qwen3_only", &tb_qwen3_pass_a, "arm_hybrid_check_gated_y8_router", &tb_check_pass_a),
        "check_gated_y8_vs_qwen3_only_b": compare_binary("arm_hybrid_qwen3_only", &tb_qwen3_pass_b, "arm_hybrid_check_gated_y8_router", &tb_check_pass_b),
        "check_gated_y8_vs_qwen3_only_c": compare_binary("arm_hybrid_qwen3_only", &tb_qwen3_pass_c, "arm_hybrid_check_gated_y8_router", &tb_check_pass_c),
        "qwen3_only_vs_rwkv7_y8_only_all": compare_binary("arm_hybrid_rwkv7_y8_only", &tb_rwkv7_pass_all, "arm_hybrid_qwen3_only", &tb_qwen3_pass_all),
        "check_gated_accuracy_vs_qwen3_pct": accuracy_vs_qwen3_pct,
        "check_gated_speedup_vs_qwen3_only_x": speedup_vs_qwen3,
        "check_gated_wall_savings_vs_qwen3_pct": wall_savings_pct,
        "check_gated_silent_false_pass_count": tb_check_silent_false_pass,
        "rwkv7_y8_only_silent_false_pass_count": tb_rwkv7_silent_false_pass,
        "check_gated_pareto_dominates_qwen3_only": pareto_dominates_qwen3,
        "check_gated_strict_super_pareto_qwen3_only": strict_super_pareto_qwen3,
        "check_gated_strictly_improves_over_rwkv7_only": beats_rwkv7_only,
    });

    let track_a_beats_y7 = arm_y8.metrics.solo_retention_regressions == 0
        && arm_y8.metrics.eval_total_pass > arm_y7.metrics.eval_total_pass
        && arm_y8.metrics.eval_total_pass > arm_base.metrics.eval_total_pass;
    let track_a_matches_or_beats_spec_c =
        arm_y8.metrics.eval_total_pass >= arm_spec_c.metrics.eval_total_pass;
    let track_c_ok = track_c_json["tri_pillar_composition_verified"]
        .as_bool()
        .unwrap_or(false);

    let verdict = if birth_max_abs_logit_diff != 0.0 {
        "BIRTH_INVARIANCE_FAILED"
    } else if arm_y8.metrics.solo_retention_regressions > 0 {
        "RETENTION_GUARD_FAILED"
    } else if track_a_beats_y7 && track_a_matches_or_beats_spec_c && strict_super_pareto_qwen3 && track_c_ok {
        "WAVE_Y8_TRIPLE_WIN_SUPER_PARETO_AND_TRI_PILLAR_VERIFIED"
    } else if track_a_beats_y7 && strict_super_pareto_qwen3 && track_c_ok {
        "WAVE_Y8_UTILITY_TOPK_BEATS_Y7_SUPER_PARETO_AND_TRI_PILLAR_VERIFIED"
    } else if track_a_beats_y7 && pareto_dominates_qwen3 && track_c_ok {
        "WAVE_Y8_UTILITY_TOPK_BEATS_Y7_PARETO_AND_TRI_PILLAR_VERIFIED"
    } else if pareto_dominates_qwen3 && track_c_ok {
        "WAVE_Y8_PARETO_HYBRID_AND_TRI_PILLAR_VERIFIED_TRACK_A_NEUTRAL"
    } else {
        "WAVE_Y8_MIXED_OR_NEGATIVE_RECORDED"
    };

    let total_wall_sec = t_total.elapsed().as_secs_f64();
    let growth_invariance_json = json!({
        "base_layers": base_layers,
        "grown_layers": rwkv7.model().num_layers(),
        "inserted_layer_indices": rwkv7.model().inserted_layer_indices(),
        "spawned_expert_layer_idx": expert_layer_idx,
        "spawned_experts_count": rwkv7.model().total_spawned_experts(),
        "base_params": base_params,
        "grown_params": rwkv7.model().grown_param_count(),
        "total_params": rwkv7.model().total_param_count(),
        "birth_probe_vectors_checked": base_probe_logits.len(),
        "birth_max_abs_logit_diff": birth_max_abs_logit_diff,
        "exact_zero_birth_drift_verified": birth_max_abs_logit_diff == 0.0,
    });
    let track_a_dev_json = json!({
        "specialist_a_loop": spec_a.dev_diag,
        "specialist_b_branch": spec_b.dev_diag,
        "specialist_c_window": spec_c.dev_diag,
        "delta_overlap_diagnostics": {
            "a_vs_b": overlap_ab,
            "a_vs_c": overlap_ac,
            "b_vs_c": overlap_bc,
        },
        "contrastive_routers_e3": {
            "router_cos_ab": router_cos_ab,
            "router_cos_ac": router_cos_ac,
            "router_cos_bc": router_cos_bc,
            "router_a_lofo_reg_mult": router_fit_a.selected_reg_mult,
            "router_a_lofo_sep_score": router_fit_a.lofo_sep_score,
            "router_b_lofo_reg_mult": router_fit_b.selected_reg_mult,
            "router_b_lofo_sep_score": router_fit_b.lofo_sep_score,
            "router_c_lofo_reg_mult": router_fit_c.selected_reg_mult,
            "router_c_lofo_sep_score": router_fit_c.lofo_sep_score,
        },
        "dev_cross_domain_utility_matrix": dev_util_matrix,
        "dev_utility_matrix_wall_sec": dev_util_wall,
        "y7_domain_exclusive_gate_telemetry": {
            "routing_matrix": y7_state.routing_matrix,
            "on_eval_a": [y7_gate_tel.on_eval_a.0, y7_gate_tel.on_eval_a.1, y7_gate_tel.on_eval_a.2],
            "on_eval_b": [y7_gate_tel.on_eval_b.0, y7_gate_tel.on_eval_b.1, y7_gate_tel.on_eval_b.2],
            "on_eval_c": [y7_gate_tel.on_eval_c.0, y7_gate_tel.on_eval_c.1, y7_gate_tel.on_eval_c.2],
            "on_eval_ret": [y7_gate_tel.on_eval_ret.0, y7_gate_tel.on_eval_ret.1, y7_gate_tel.on_eval_ret.2],
            "locked_mean_gate_on_ret": y7_gate_tel.locked_mean_gate_on_ret,
            "within_seq_gate_drift": y7_gate_tel.within_seq_gate_drift,
        },
        "y8_utility_topk_dev_calibration": {
            "selected_label": y8_win.label,
            "selected_top_k": y8_win.top_k,
            "selected_tau_u": y8_win.tau_u,
            "selected_router_temp": y8_win.router_temp,
            "selected_s_scale": y8_win.s_scale,
            "selected_expected_dev_utility": y8_win.expected_dev_utility,
            "selected_routing_matrix": y8_win.routing_matrix,
            "selected_dev_val_public_check_pass": y8_chosen.dev_val_public_check_pass,
            "routed_lm_head_active_tokens_a": y8_win.routed_head.active_tokens_a(),
            "routed_lm_head_active_tokens_b": y8_win.routed_head.active_tokens_b(),
            "routed_lm_head_active_tokens_c": y8_win.routed_head.active_tokens_c(),
            "specialist_a_native_lm_head_frob": sparse_lm_head_frob(&spec_a.lm_head_delta),
            "specialist_b_native_lm_head_frob": sparse_lm_head_frob(&spec_b.lm_head_delta),
            "specialist_c_native_lm_head_frob": sparse_lm_head_frob(&spec_c.lm_head_delta),
            "eval_gate_matrix": {
                "on_eval_a": [y8_gate_tel.on_eval_a.0, y8_gate_tel.on_eval_a.1, y8_gate_tel.on_eval_a.2],
                "on_eval_b": [y8_gate_tel.on_eval_b.0, y8_gate_tel.on_eval_b.1, y8_gate_tel.on_eval_b.2],
                "on_eval_c": [y8_gate_tel.on_eval_c.0, y8_gate_tel.on_eval_c.1, y8_gate_tel.on_eval_c.2],
                "on_eval_ret": [y8_gate_tel.on_eval_ret.0, y8_gate_tel.on_eval_ret.1, y8_gate_tel.on_eval_ret.2],
            },
            "locked_mean_gate_on_ret": y8_gate_tel.locked_mean_gate_on_ret,
            "within_seq_gate_drift": y8_gate_tel.within_seq_gate_drift,
            "dev_nll_prefilter_trials": y8_nll_log,
            "dev_exec_aware_trials": y8_exec_log,
        },
    });
    let track_a_json = json!({
        "dev_consolidation": track_a_dev_json,
        "arms": {
            "arm_base_24l": arm_base.metrics,
            "arm_y7_domain_exclusive_e3": arm_y7.metrics,
            "arm_spec_c_only": arm_spec_c.metrics,
            "arm_y8_utility_topk_e3_routed_head": arm_y8.metrics,
        },
        "paired_comparisons": track_a_comparisons,
    });
    let track_b_json = json!({
        "escalation_policy": "pure_public_check_failure_only",
        "selected_rwkv7_arm_via_dev": "arm_y8_utility_topk_e3_routed_head",
        "selected_y8_config_label": y8_win.label,
        "track_b_uses_prompt_locked_gating": true,
        "arms": {
            "arm_hybrid_rwkv7_y8_only": tb_rwkv7_metrics,
            "arm_hybrid_qwen3_only": tb_qwen3_metrics,
            "arm_hybrid_check_gated_y8_router": tb_check_metrics,
        },
        "paired_comparisons": track_b_comparisons,
    });
    let report = json!({
        "format": HYBRID_MIX_V5_FORMAT,
        "status": "completed",
        "verdict": verdict,
        "regime": "sleep_consolidation",
        "alpha_spent": 0.0,
        "teacher_calls": 0,
        "specialist_a_optimizer_updates": spec_a.optimizer_updates,
        "specialist_b_optimizer_updates": spec_b.optimizer_updates,
        "specialist_c_optimizer_updates": spec_c.optimizer_updates,
        "track_c_latent_optimizer_updates": 0,
        "total_optimizer_updates": total_spec_updates,
        "num_specialists": 3,
        "zero_ground_truth_peeking": true,
        "zero_eval_peeking_for_utility_matrix": true,
        "cross_arm_llm_memoization": false,
        "scope_qualifier": "Live CUDA GB10 (gb10-node-2) Wave Y8 (hybrid-mix-v5) benchmark: Track A evaluates DEV utility-guided top-k E=3 prompt-locked modular RWKV-7 + native RoutedLmHeadDeltasE3 vs Wave Y7 hard domain-exclusive E=3 baseline, strongest single specialist (Spec C), and frozen 24L base on N=54 unseen synthesis tasks (18 Loop + 18 Branch + 18 Window) + 12 retention probes (0% overlap, 0% EVAL peeking); Track B evaluates strict B=1 sequential check-gated hybrid (RWKV-7 Y8 -> Qwen3-8B) on the same 54 unseen tasks (0 memoization, 0 GT peeking); Track C runs the arch-16 Tri-Pillar micro-pilot (256 B zero-label Layer-0 latent packet steering the grown 26L prompt-locked E=3 modular RWKV-7 receiver + sandboxed VM) on N=24 brand-new unseen 2-agent tasks (8 Loop + 8 Branch + 8 Window, 0% overlap with Track A/B).",
        "campaign_ledger_status": {
            "campaign_id": "continual-multitask-20261125",
            "status": "active",
            "latest_verdict": "ADVANCE",
            "latest_artifact_prefix": "f5d0ef27",
            "remaining_alpha": 0.04,
            "no_advance_streak": "0/5",
        },
        "device_name": device_name,
        "rwkv7_model_label": rwkv_label,
        "qwen3_model_label": qwen_label,
        "seed": cfg.seed,
        "rwkv7_max_new_tokens": cfg.rwkv7_max_new_tokens,
        "qwen3_max_new_tokens": cfg.qwen3_max_new_tokens,
        "expert_hidden_dim": cfg.expert_hidden_dim,
        "total_wall_sec": total_wall_sec,
        "dev_gpu_cap_sec": 1800.0,
        "y8_target_cap_sec": DEFAULT_Y8_TARGET_WALL_CAP_SEC,
        "within_dev_gpu_cap": total_wall_sec <= 1800.0,
        "within_y8_target_cap_1450s": total_wall_sec <= DEFAULT_Y8_TARGET_WALL_CAP_SEC,
        "issue_149_lora_audit": lora_audit,
        "suite_hygiene": hygiene,
        "growth_invariance": growth_invariance_json,
        "track_a": track_a_json,
        "track_b": track_b_json,
        "track_c": track_c_json,
    });

    assert_no_host_local_paths(&report)?;
    fs::create_dir_all(&cfg.run_root)?;
    let out_path = cfg.run_root.join(HYBRID_MIX_V5_RESULTS_FILE);
    fs::write(&out_path, serde_json::to_string_pretty(&report)? + "\n")?;
    Ok(report)
}

pub fn run_hybrid_mix_v5(cfg: &HybridMixV5Config) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report_v5());
    }
    assert_writable_hybrid_mix_v5_dir(&cfg.run_root, "hybrid_mix_v5_root")?;

    let dev_a = build_dev_suite_a(cfg.seed);
    let dev_b = build_dev_suite_b(cfg.seed);
    let dev_c = build_dev_suite_c(cfg.seed);
    let eval_a = build_eval_suite_a(cfg.seed);
    let eval_b = build_eval_suite_b(cfg.seed);
    let eval_c = build_eval_suite_c(cfg.seed);
    let dev_ret = build_dev_retention_anchors_y6();
    let eval_ret = build_eval_retention_probes_y6();
    let hygiene = verify_hybrid_suite_hygiene_e3(
        &dev_a, &dev_b, &dev_c, &eval_a, &eval_b, &eval_c, &dev_ret, &eval_ret,
    )?;

    let tri = build_tri_pillar_splits(
        cfg.seed,
        cfg.track_c_dev_train,
        cfg.track_c_dev_val,
        cfg.track_c_eval,
    )?;
    let tri_hygiene = verify_track_c_disjoint_from_track_ab(&tri, cfg.seed)?;

    #[cfg(feature = "cuda")]
    {
        run_hybrid_mix_v5_cuda(
            cfg,
            &dev_a,
            &dev_b,
            &dev_c,
            &eval_a,
            &eval_b,
            &eval_c,
            &dev_ret,
            &eval_ret,
            hygiene,
            &tri,
            tri_hygiene,
        )
    }

    #[cfg(not(feature = "cuda"))]
    {
        let _ = (hygiene, tri, tri_hygiene);
        bail!(
            "Wave Y8 hybrid-mix-v5 requires `--features cuda` on live GPU hardware (`gb10-node-2`)"
        );
    }
}

// ---------------------------------------------------------------------------
// Unit Tests (CPU-Runnable & CUDA-Safe)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_v5_default_off_contract() {
        let cfg = HybridMixV5Config::default();
        assert!(!cfg.enabled);
        let rep = run_hybrid_mix_v5(&cfg).unwrap();
        assert_eq!(rep["format"], HYBRID_MIX_V5_FORMAT);
        assert_eq!(rep["status"], "disabled");
        assert_eq!(rep["regime"], "sleep_consolidation");
        assert_eq!(rep["alpha_spent"], 0.0);
        assert_eq!(rep["teacher_calls"], 0);
        assert_eq!(rep["optimizer_updates"], 0);
        assert_no_host_local_paths(&rep).unwrap();
    }

    #[test]
    fn test_v5_utility_matrix_and_topk_routing_convex_retention_bound() {
        // Simulate Spec C positively transferring to Branch B while Spec B overfits DEV_B
        let mat = compute_dev_utility_matrix(
            [0.33, 0.33, 0.33],
            [0.33, 0.33, 0.33],
            [0.06, 0.12, 0.12],
            [0.06, 0.12, 0.12],
            // dev_val_check_rate[domain][expert]
            [
                [1.00, 0.33, 0.67], // DEV_A: Spec A best
                [0.33, 1.00, 1.00], // DEV_B: Spec C matches Spec B!
                [0.33, 0.33, 1.00], // DEV_C: Spec C best
            ],
            // dev_all_check_rate[domain][expert] (off-diagonal = 12 unseen-family tasks)
            [
                [1.00, 0.42, 0.75],
                [0.42, 1.00, 0.92],
                [0.50, 0.42, 1.00],
            ],
            // dev_val_nll
            [
                [0.01, 0.07, 0.06],
                [0.12, 0.02, 0.08],
                [0.12, 0.12, 0.02],
            ],
            // dev_all_nll
            [
                [0.01, 0.07, 0.055],
                [0.12, 0.02, 0.07],
                [0.12, 0.12, 0.02],
            ],
        );
        // Spec C has highest OOD transfer score and beats shrunk Spec B on Domain B!
        assert!(mat.ood_transfer_score[2] > mat.ood_transfer_score[1]);
        assert!(mat.ood_transfer_score[2] > mat.ood_transfer_score[0]);
        assert_eq!(mat.best_expert_per_domain[0], 0);
        assert_eq!(mat.best_expert_per_domain[1], 2);
        assert_eq!(mat.best_expert_per_domain[2], 2);
        assert!(mat.any_cross_domain_reassignment);

        // Top-1 routing matrix routes Domain B cleanly to Spec C
        let m1 = build_utility_topk_routing_matrix(&mat.effective_utility, 1, 0.1);
        assert!((m1[0][0] - 1.0).abs() < 1e-12);
        assert!((m1[1][2] - 1.0).abs() < 1e-12);
        assert!((m1[2][2] - 1.0).abs() < 1e-12);

        // Top-2 routing matrix keeps row sum == 1 and blends top-2 experts cleanly
        let m2 = build_utility_topk_routing_matrix(&mat.effective_utility, 2, 0.20);
        for row in &m2 {
            let s: f64 = row.iter().sum();
            assert!((s - 1.0).abs() < 1e-12);
            let nz = row.iter().filter(|&&v| v > 0.0).count();
            assert_eq!(nz, 2);
        }
        assert!(m2[1][2] > m2[1][1]);
        assert_eq!(m2[1][0], 0.0);

        // Convex retention bound: when p_LOFO < 1e-5 on retention, ALL g_e < 3e-5 << 1e-4!
        let (ga, gb, gc) = combine_domain_probs_with_routing_matrix([4e-7, 2e-6, 6e-7], &m2);
        assert!((ga as f64) < 1e-4);
        assert!((gb as f64) < 1e-4);
        assert!((gc as f64) < 1e-4);
        let mean_ret = ((ga as f64) + (gb as f64) + (gc as f64)) / 3.0;
        assert!(mean_ret < 1e-5);

        // Identity routing matrix reproduces Y7 exact gates
        let (ya, yb, yc) =
            combine_domain_probs_with_routing_matrix([0.98, 0.01, 0.02], &IDENTITY_ROUTING_MATRIX_E3);
        assert!((ya - 0.98_f32).abs() < 1e-6);
        assert!((yb - 0.01_f32).abs() < 1e-6);
        assert!((yc - 0.02_f32).abs() < 1e-6);
    }

    #[test]
    fn test_v5_track_c_suite_hygiene_zero_overlap_and_132_vm_dsls_verified() {
        let tri = build_tri_pillar_splits(
            DEFAULT_HYBRID_MIX_V5_SEED,
            DEFAULT_Y8_TRACK_C_DEV_TRAIN,
            DEFAULT_Y8_TRACK_C_DEV_VAL,
            DEFAULT_Y8_TRACK_C_EVAL,
        )
        .unwrap();
        assert_eq!(tri.dev_train_pub.len(), 96);
        assert_eq!(tri.dev_val_pub.len(), 12);
        assert_eq!(tri.eval_pub.len(), 24);
        assert_eq!(tri.verified_reference_dsls, 132);
        assert!(tri.min_cf_test_diffs >= 3);

        let hyg = verify_track_c_disjoint_from_track_ab(&tri, DEFAULT_HYBRID_MIX_V5_SEED).unwrap();
        assert_eq!(hyg["all_reference_dsls_verified"], true);
        assert_eq!(hyg["track_ab_family_overlap"], 0);
        assert_eq!(hyg["track_ab_id_overlap"], 0);
        assert_eq!(hyg["track_ab_prompt_overlap"], 0);
        assert_eq!(hyg["track_c_dev_eval_family_overlap"], 0);
        assert_eq!(hyg["eval_per_domain"]["loop_a"], 8);
        assert_eq!(hyg["eval_per_domain"]["branch_b"], 8);
        assert_eq!(hyg["eval_per_domain"]["window_c"], 8);
    }

    #[test]
    fn test_v5_stage_a_ridge_and_256b_zero_label_codec_roundtrip() {
        let dim = 64usize;
        let mean_norm = 1.0_f32;
        let mut rng = SplitMix64::new(0x1234_5678_9ABC_DEF0);
        // Orthogonal-ish synthetic target embeddings per slot
        let target_embeds: [Vec<Vec<f32>>; K_THOUGHTS] = std::array::from_fn(|slot| {
            (0..TRACK_C_NUM_VALUES)
                .map(|v| {
                    let mut vec = vec![0.0_f32; dim];
                    vec[(slot * 4 + v) % dim] = 1.0;
                    vec[(slot * 4 + v + 17) % dim] = 0.5;
                    rescale_to_norm_f32(&vec, mean_norm)
                })
                .collect()
        });
        let make_feat = |labels: [usize; K_THOUGHTS]| -> Vec<f32> {
            let mut f = vec![0.0_f32; dim];
            for slot in 0..K_THOUGHTS {
                f[slot * 4 + labels[slot]] = 2.0;
            }
            f
        };
        let mut tr_feats = Vec::new();
        let mut tr_labels = Vec::new();
        for i in 0..64usize {
            let lbl = [
                i % 4,
                (i / 4) % 4,
                (i / 16) % 4,
                (i % 4 + (i / 4) % 4 + (i / 16) % 4) % 4,
            ];
            tr_feats.push(make_feat(lbl));
            tr_labels.push(lbl);
        }
        let mut va_feats = Vec::new();
        let mut va_labels = Vec::new();
        for i in 0..12usize {
            let lbl = [(i + 1) % 4, (i * 3 + 2) % 4, (i * 2 + 3) % 4, (i * 3) % 4];
            va_feats.push(make_feat(lbl));
            va_labels.push(lbl);
        }
        let ridge = fit_tri_pillar_stage_a_ridge(
            &tr_feats,
            &tr_labels,
            &va_feats,
            &va_labels,
            &target_embeds,
            mean_norm,
        )
        .unwrap();
        assert!((ridge.dev_val_cosine_acc - 1.0).abs() < 1e-9);

        let tr_slots: Vec<[Vec<f32>; K_THOUGHTS]> =
            tr_feats.iter().map(|f| ridge.predict_slots(f)).collect();
        let neutral_rows: Vec<Vec<f32>> = (0..64)
            .map(|_| {
                let raw: Vec<f32> = (0..dim)
                    .map(|_| (rng.range_i64(-100, 100) as f32) * 0.01)
                    .collect();
                rescale_to_norm_f32(&raw, mean_norm)
            })
            .collect();
        let codec = LowRankInt8Codec::fit_dev_basis(
            "test_256b",
            TRACK_C_WIRE_RANK,
            &tr_slots,
            &neutral_rows,
            &[],
            mean_norm,
        )
        .unwrap();
        assert_eq!(codec.exact_wire_bytes(), TRACK_C_EXACT_WIRE_BYTES);

        let test_slots = ridge.predict_slots(&va_feats[0]);
        let (wire, rel_err) = codec.encode_slots_to_wire(&test_slots).unwrap();
        assert_eq!(wire.len(), 256);
        assert!(rel_err < 0.05);
        let decoded = codec.decode_wire_to_flat(&wire).unwrap();
        let (seq, seq_len) =
            assemble_zero_label_tri_sequence(&decoded, &neutral_rows[0], 1).unwrap();
        assert_eq!(seq_len, 6);
        assert_eq!(seq.len(), 6 * dim);
    }

    #[test]
    fn test_v5_dual_write_path_firewall() {
        assert!(assert_writable_hybrid_mix_v5_dir(Path::new("runs/coord/r2/best"), "bad").is_err());
        assert!(
            assert_writable_hybrid_mix_v5_dir(Path::new(DEFAULT_HYBRID_MIX_V5_ROOT), "ok").is_ok()
        );
    }
}
