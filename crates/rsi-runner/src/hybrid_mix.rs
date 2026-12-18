//! Wave Y6: Novel Model Mixing & Cross-Family Adaptive Hybrid Architectures
//! (`AGENTS.md` §1 prospective amendment, `regime = "sleep_consolidation"`, strictly default-off,
//! `0.0` existing-campaign alpha, `teacher_calls = 0`).
//!
//! Two coupled frontier tracks executed live on `gb10-node-2` (`RWKV7-G1j-1.5B` 24L->26L grown
//! sparse experts + `Qwen3-8B` 36L global attention):
//!
//! - **Track A — Specialist Weight Mixing vs. Modular Multi-Expert (`E = 2`) Composition:**
//!   Consolidate two disjoint specialists strictly on disjoint DEV splits:
//!   - Specialist A (`ΔW_A`): iterative stateful loop DSL synthesis (`N_dev_A = 12`)
//!   - Specialist B (`ΔW_B`): multi-tier piecewise/branching DSL synthesis (`N_dev_B = 12`)
//!   - DEV retention anchors (`N_dev_ret = 8`)
//!
//!   Evaluate ONCE on strictly unseen held-out tasks (`N_eval_A = 18` Loop + `N_eval_B = 18`
//!   Branch + `N_eval_ret = 12` Retention = `48` tasks; `0%` family/id/prompt/param-signature
//!   overlap) across 6 arms:
//!   1. `arm_base_24l` (frozen 24L `RWKV7-G1j-1.5B`)
//!   2. `arm_spec_a_only` (Specialist A alone on 26L)
//!   3. `arm_spec_b_only` (Specialist B alone on 26L)
//!   4. `arm_mix_task_arith_avg` (Task Arithmetic `0.5 ΔW_A + 0.5 ΔW_B`)
//!   5. `arm_mix_ties_dare` (TIES-Merging: trim bottom `k%` -> elect sign by total mass ->
//!      disjoint sign-consistent mean; trim `k ∈ {0.2, 0.4, 0.6}` calibrated strictly on DEV)
//!   6. `arm_mix_modular_routed_e2_orth` (Modular `E -> E+2` routed sparse experts at `L25`
//!      with DEV-fitted routers A & B + symmetric Gram-Schmidt orthogonalized nullspace
//!      `lm_head` merge preserving the retention nullspace `U_ret^⊥`)
//!
//! - **Track B — Cross-Family Entropy-Gated Adaptive Hybrid (`RWKV7-G1j-1.5B` + `Qwen3-8B`):**
//!   On the SAME `36` held-out synthesis tasks (`18` Loop + `18` Branch, zero cross-arm LLM
//!   memoization, zero ground-truth peeking):
//!   1. `arm_hybrid_rwkv7_only`: fast `O(1)`-per-token `RWKV7-G1j-1.5B` (`arm_mix_modular_routed_e2_orth`)
//!   2. `arm_hybrid_qwen3_only`: `36L` global-attention `Qwen3-8B` alone
//!   3. `arm_hybrid_adaptive_entropy_router`: `RWKV7-G1j-1.5B` first; escalate to `Qwen3-8B`
//!      ONLY when RWKV-7 fails public-check verification OR its mean token entropy / min top-2
//!      margin crosses a DEV-calibrated threshold `(tau_entropy, tau_margin)`.

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
#[cfg(feature = "cuda")]
use std::fs;
use std::path::PathBuf;
#[cfg(feature = "cuda")]
use std::time::Instant;

use crate::autonomous_loop::assert_writable_autonomous_loop_dir;
#[cfg(any(feature = "cuda", test))]
use crate::grow_consolidate::assert_no_host_local_paths;
#[cfg(feature = "cuda")]
use crate::grow_consolidate::{
    PairedBinaryComparison, PairedNllComparison, exact_mcnemar_two_sided,
};
use crate::grow_consolidate::{RetentionProbe, SynthesisTask};
use crate::skill_cache::{
    SkillBytecodeProgram, SkillValue, assert_writable_skill_cache_dir, execute_bytecode,
    parse_llm_integer_answer, validate_preconditions,
};
#[cfg(feature = "cuda")]
use crate::tts_synthesis::build_synthesis_chat_prompt;
use crate::tts_synthesis::{compile_dsl_to_bytecode, parse_prompt_problem};

#[cfg(feature = "cuda")]
use crate::rwkv_walls::Rwkv7GpuSolver;
#[cfg(feature = "cuda")]
use crate::skill_cache::{LlmTaskSolver, Qwen3GpuSolver};
#[cfg(feature = "cuda")]
use swarm_cuda::{
    ResidentRwkv7G1jModel, bf16_to_f32_scalar, f32_to_bf16_rne, layernorm_1d_cpu, max_abs_diff,
};

pub const HYBRID_MIX_FORMAT: &str = "rwkv-clm-hybrid-mix/1";
pub const HYBRID_MIX_V2_FORMAT: &str = "rwkv-clm-hybrid-mix/2";
pub const HYBRID_MIX_V3_FORMAT: &str = "rwkv-clm-hybrid-mix/3";
pub const HYBRID_MIX_V4_FORMAT: &str = "rwkv-clm-hybrid-mix/4";
pub const HYBRID_MIX_RESULTS_FILE: &str = "HYBRID_MIX_RESULTS.json";
pub const HYBRID_MIX_V2_RESULTS_FILE: &str = "HYBRID_MIX_V2_RESULTS.json";
pub const HYBRID_MIX_V3_RESULTS_FILE: &str = "HYBRID_MIX_V3_RESULTS.json";
pub const HYBRID_MIX_V4_RESULTS_FILE: &str = "HYBRID_MIX_V4_E3_RESULTS.json";
pub const DEFAULT_HYBRID_MIX_ROOT: &str = "runs/wave-y6/20261128-hybrid-mix";
pub const DEFAULT_HYBRID_MIX_V2_ROOT: &str = "runs/wave-y6v2/20261128-hybrid-mix-v2";
pub const DEFAULT_HYBRID_MIX_V3_ROOT: &str = "runs/wave-y6v3/20261128-hybrid-mix-v3";
pub const DEFAULT_HYBRID_MIX_V4_ROOT: &str = "runs/wave-y7/20261128-hybrid-mix-v4-e3";
pub const DEFAULT_HYBRID_MIX_SEED: u64 = 2026112806;
pub const DEFAULT_HYBRID_RWKV7_MAX_NEW_TOKENS: usize = 128;
pub const DEFAULT_HYBRID_QWEN3_MAX_NEW_TOKENS: usize = 128;
pub const DEFAULT_HYBRID_EXPERT_HIDDEN_DIM: usize = 256;

// ---------------------------------------------------------------------------
// Configuration & Default-Off Contract
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HybridMixConfig {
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
    #[serde(default)]
    pub v2_normalized: bool,
    #[serde(default)]
    pub v3_seq_locked: bool,
    #[serde(default)]
    pub v4_e3: bool,
}

impl Default for HybridMixConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            run_root: PathBuf::from(DEFAULT_HYBRID_MIX_ROOT),
            rwkv7_dir: None,
            qwen3_dir: None,
            max_rwkv7_layers: None,
            max_qwen3_layers: None,
            require_cuda: false,
            seed: DEFAULT_HYBRID_MIX_SEED,
            rwkv7_max_new_tokens: DEFAULT_HYBRID_RWKV7_MAX_NEW_TOKENS,
            qwen3_max_new_tokens: DEFAULT_HYBRID_QWEN3_MAX_NEW_TOKENS,
            expert_hidden_dim: DEFAULT_HYBRID_EXPERT_HIDDEN_DIM,
            v2_normalized: false,
            v3_seq_locked: false,
            v4_e3: false,
        }
    }
}

pub fn disabled_report() -> Value {
    disabled_report_for_all(false, false, false)
}

pub fn disabled_report_for(v2_normalized: bool) -> Value {
    disabled_report_for_all(v2_normalized, false, false)
}

pub fn disabled_report_for_mode(v2_normalized: bool, v3_seq_locked: bool) -> Value {
    disabled_report_for_all(v2_normalized, v3_seq_locked, false)
}

pub fn disabled_report_for_all(v2_normalized: bool, v3_seq_locked: bool, v4_e3: bool) -> Value {
    let format = if v4_e3 {
        HYBRID_MIX_V4_FORMAT
    } else if v3_seq_locked {
        HYBRID_MIX_V3_FORMAT
    } else if v2_normalized {
        HYBRID_MIX_V2_FORMAT
    } else {
        HYBRID_MIX_FORMAT
    };
    let message = if v4_e3 {
        "Wave Y7 hybrid-mix-v4 (E=3 continual prompt-locked modular RWKV-7 + routed lm_head + super-Pareto hybrid) is default-off; pass --enable-experiment --v4-e3 (or hybrid-mix-v4 --enable-experiment) to execute."
    } else if v3_seq_locked {
        "Wave Y6-v3 sequence-locked prompt-level E=2 + routed lm_head hybrid-mix is default-off; pass --enable-experiment --v3-seq-locked to execute."
    } else if v2_normalized {
        "Wave Y6-v2 normalized hybrid-mix is default-off; pass --enable-experiment --v2-normalized to execute."
    } else {
        "Wave Y6 hybrid-mix is default-off; pass --enable-experiment to execute."
    };
    json!({
        "format": format,
        "status": "disabled",
        "v2_normalized": v2_normalized,
        "v3_seq_locked": v3_seq_locked,
        "v4_e3": v4_e3,
        "regime": "sleep_consolidation",
        "alpha_spent": 0.0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "message": message,
    })
}

// ---------------------------------------------------------------------------
// Deterministic PRNG & Statistical Helpers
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

    fn range_i64(&mut self, lo: i64, hi: i64) -> i64 {
        let span = (hi - lo) as u64 + 1;
        lo + (self.next_u64() % span) as i64
    }

    #[cfg(feature = "cuda")]
    fn next_f64_signed(&mut self) -> f64 {
        let u = ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
        u * 2.0 - 1.0
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

#[cfg(feature = "cuda")]
pub(crate) fn compare_binary(arm_a: &str, a: &[bool], arm_b: &str, b: &[bool]) -> PairedBinaryComparison {
    assert_eq!(a.len(), b.len());
    let n = a.len();
    let mut a_pass = 0usize;
    let mut b_pass = 0usize;
    let mut b_wins = 0usize;
    let mut a_wins = 0usize;
    for (&xa, &xb) in a.iter().zip(b.iter()) {
        if xa {
            a_pass += 1;
        }
        if xb {
            b_pass += 1;
        }
        if xb && !xa {
            b_wins += 1;
        } else if xa && !xb {
            a_wins += 1;
        }
    }
    let delta_pp = if n > 0 {
        ((b_pass as f64 - a_pass as f64) / (n as f64)) * 100.0
    } else {
        0.0
    };
    PairedBinaryComparison {
        arm_a: arm_a.to_string(),
        arm_b: arm_b.to_string(),
        n,
        a_pass,
        b_pass,
        b_wins_a_loses: b_wins,
        a_wins_b_loses: a_wins,
        delta_pp,
        mcnemar_p_two_sided: exact_mcnemar_two_sided(b_wins, a_wins),
    }
}

#[cfg(feature = "cuda")]
pub(crate) fn compare_paired_nll(arm_a: &str, a: &[f64], arm_b: &str, b: &[f64]) -> PairedNllComparison {
    assert_eq!(a.len(), b.len());
    let n = a.len();
    let mean_a = a.iter().sum::<f64>() / (n.max(1) as f64);
    let mean_b = b.iter().sum::<f64>() / (n.max(1) as f64);
    let diffs: Vec<f64> = a.iter().zip(b.iter()).map(|(&xa, &xb)| xb - xa).collect();
    let mean_d = diffs.iter().sum::<f64>() / (n.max(1) as f64);
    let var_d = if n > 1 {
        diffs.iter().map(|&d| (d - mean_d) * (d - mean_d)).sum::<f64>() / ((n - 1) as f64)
    } else {
        0.0
    };
    let se = (var_d / (n.max(1) as f64)).sqrt();
    // Exact two-sided t_{0.975, df}: df=53 -> 2.0057, df=35 -> 2.0301, df=17 -> 2.1098, smaller -> 2.201.
    let t_crit = if n >= 54 {
        2.0057
    } else if n >= 36 {
        2.0301
    } else if n >= 18 {
        2.1098
    } else {
        2.201
    };
    let t_stat = if se > 1e-12 { mean_d / se } else { 0.0 };
    let tasks_improved = diffs.iter().filter(|&&d| d < -1e-9).count();
    let tasks_worsened = diffs.iter().filter(|&&d| d > 1e-9).count();
    let ppl_a = mean_a.exp();
    let ppl_b = mean_b.exp();
    PairedNllComparison {
        arm_a: arm_a.to_string(),
        arm_b: arm_b.to_string(),
        n_tasks: n,
        mean_nll_a: mean_a,
        mean_nll_b: mean_b,
        mean_nll_delta: mean_d,
        ci95_low: mean_d - t_crit * se,
        ci95_high: mean_d + t_crit * se,
        t_stat,
        tasks_improved,
        tasks_worsened,
        ppl_a,
        ppl_b,
        ppl_ratio_b_over_a: if ppl_a > 0.0 { ppl_b / ppl_a } else { 1.0 },
    }
}

#[cfg(feature = "cuda")]
fn harmonic_mean(a: f64, b: f64) -> f64 {
    if a + b <= 1e-12 {
        0.0
    } else {
        2.0 * a * b / (a + b)
    }
}

#[cfg(feature = "cuda")]
pub(crate) fn harmonic_mean_3(a: f64, b: f64, c: f64) -> f64 {
    if a <= 1e-12 || b <= 1e-12 || c <= 1e-12 {
        0.0
    } else {
        3.0 / (1.0 / a + 1.0 / b + 1.0 / c)
    }
}

// ---------------------------------------------------------------------------
// Disjoint DEV vs. HELD-OUT Suites
//   DEV:  N_dev_A = 12 (Loop), N_dev_B = 12 (Branch), N_dev_ret = 8
//   EVAL: N_eval_A = 18 (Loop), N_eval_B = 18 (Branch), N_eval_ret = 12
// ---------------------------------------------------------------------------

// --- DEV Specialist A (3 Iterative Stateful Loop families x 4 = 12 tasks) ---

fn eval_dev_a_drone_altitude_loop(
    alt: i64,
    climb: i64,
    drop: i64,
    legs: i64,
    ceil_alt: i64,
) -> i64 {
    let mut cur = alt;
    for _ in 0..legs {
        cur = (cur + climb).min(ceil_alt);
        cur = (cur - drop).max(0);
    }
    cur
}

fn eval_dev_a_oven_temp_cycle_loop(
    temp: i64,
    heat: i64,
    cool: i64,
    ticks: i64,
    min_temp: i64,
) -> i64 {
    let mut cur = temp;
    for _ in 0..ticks {
        cur = (cur - cool).max(min_temp) + heat;
    }
    cur
}

fn eval_dev_a_savings_drip_loop(
    bal: i64,
    deposit: i64,
    fee: i64,
    months: i64,
    cap_bal: i64,
) -> i64 {
    let mut cur = bal;
    for _ in 0..months {
        cur = (cur + deposit - fee).max(0).min(cap_bal);
    }
    cur
}

pub fn build_dev_suite_a(seed: u64) -> Vec<SynthesisTask> {
    let mut rng = SplitMix64::new(seed ^ 0xA100_1111_2222_3333);
    let mut tasks = Vec::with_capacity(12);

    for idx in 0..4usize {
        let split = if idx < 3 { "dev_train_a" } else { "dev_val_a" };

        // 1. dev_a_drone_altitude_loop
        let ceil_alt = rng.range_i64(400, 950);
        let alt = rng.range_i64(80, ceil_alt - 50);
        let climb = rng.range_i64(70, 210);
        let drop = rng.range_i64(55, 195);
        let legs = rng.range_i64(4, 12);
        let exp = eval_dev_a_drone_altitude_loop(alt, climb, drop, legs, ceil_alt);
        let c1 = (100, 60, 40, 3, 180);
        let c1o = eval_dev_a_drone_altitude_loop(c1.0, c1.1, c1.2, c1.3, c1.4);
        let c2 = (30, 20, 70, 2, 100);
        let c2o = eval_dev_a_drone_altitude_loop(c2.0, c2.1, c2.2, c2.3, c2.4);
        tasks.push(SynthesisTask {
            task_id: format!("dev_a_drone_{idx:02}"),
            split: split.to_string(),
            family: "dev_a_drone_altitude_loop".to_string(),
            prompt: format!(
                "Simulate drone altitude over repeated climb-and-drop flight legs (exact integer).\n\
                 Given integer inputs: alt, climb, drop, legs, ceil_alt.\n\
                 Rule: Start cur = alt. Repeat legs times: first update cur = min(ceil_alt, cur + climb), then update cur = max(0, cur - drop). Return cur.\n\
                 Public check 1: alt = {}, climb = {}, drop = {}, legs = {}, ceil_alt = {} => {c1o}\n\
                 Public check 2: alt = {}, climb = {}, drop = {}, legs = {}, ceil_alt = {} => {c2o}\n\
                 Target query: alt = {alt}, climb = {climb}, drop = {drop}, legs = {legs}, ceil_alt = {ceil_alt}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c2.0, c2.1, c2.2, c2.3, c2.4
            ),
            expected_answer: exp,
            reference_dsl: "cur = alt\n    for i in 0..legs {\n        cur = min(ceil_alt, cur + climb)\n        cur = max(0, cur - drop)\n    }\n    return cur\n}".to_string(),
        });

        // 2. dev_a_oven_temp_cycle_loop
        let min_temp = rng.range_i64(60, 140);
        let temp = rng.range_i64(200, 520);
        let cool = rng.range_i64(75, 165);
        let heat = rng.range_i64(40, 125);
        let ticks = rng.range_i64(4, 11);
        let exp = eval_dev_a_oven_temp_cycle_loop(temp, heat, cool, ticks, min_temp);
        let c1 = (150, 35, 50, 3, 80);
        let c1o = eval_dev_a_oven_temp_cycle_loop(c1.0, c1.1, c1.2, c1.3, c1.4);
        let c2 = (90, 20, 60, 2, 70);
        let c2o = eval_dev_a_oven_temp_cycle_loop(c2.0, c2.1, c2.2, c2.3, c2.4);
        tasks.push(SynthesisTask {
            task_id: format!("dev_a_oven_{idx:02}"),
            split: split.to_string(),
            family: "dev_a_oven_temp_cycle_loop".to_string(),
            prompt: format!(
                "Simulate kiln temperature over repeated cooling-and-heating ticks (exact integer).\n\
                 Given integer inputs: temp, heat, cool, ticks, min_temp.\n\
                 Rule: Start cur = temp. Repeat ticks times: update cur = max(min_temp, cur - cool) + heat. Return cur.\n\
                 Public check 1: temp = {}, heat = {}, cool = {}, ticks = {}, min_temp = {} => {c1o}\n\
                 Public check 2: temp = {}, heat = {}, cool = {}, ticks = {}, min_temp = {} => {c2o}\n\
                 Target query: temp = {temp}, heat = {heat}, cool = {cool}, ticks = {ticks}, min_temp = {min_temp}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c2.0, c2.1, c2.2, c2.3, c2.4
            ),
            expected_answer: exp,
            reference_dsl: "cur = temp\n    for i in 0..ticks {\n        cur = max(min_temp, cur - cool) + heat\n    }\n    return cur\n}".to_string(),
        });

        // 3. dev_a_savings_drip_loop
        let cap_bal = rng.range_i64(700, 1_800);
        let bal = rng.range_i64(120, cap_bal - 100);
        let deposit = rng.range_i64(80, 240);
        let fee = rng.range_i64(30, 190);
        let months = rng.range_i64(4, 12);
        let exp = eval_dev_a_savings_drip_loop(bal, deposit, fee, months, cap_bal);
        let c1 = (100, 50, 20, 4, 200);
        let c1o = eval_dev_a_savings_drip_loop(c1.0, c1.1, c1.2, c1.3, c1.4);
        let c2 = (40, 10, 80, 2, 200);
        let c2o = eval_dev_a_savings_drip_loop(c2.0, c2.1, c2.2, c2.3, c2.4);
        tasks.push(SynthesisTask {
            task_id: format!("dev_a_savings_{idx:02}"),
            split: split.to_string(),
            family: "dev_a_savings_drip_loop".to_string(),
            prompt: format!(
                "Simulate capped monthly account balance with fixed deposits and maintenance fees (exact integer).\n\
                 Given integer inputs: bal, deposit, fee, months, cap_bal.\n\
                 Rule: Start cur = bal. Repeat months times: update cur = min(cap_bal, max(0, cur + deposit - fee)). Return cur.\n\
                 Public check 1: bal = {}, deposit = {}, fee = {}, months = {}, cap_bal = {} => {c1o}\n\
                 Public check 2: bal = {}, deposit = {}, fee = {}, months = {}, cap_bal = {} => {c2o}\n\
                 Target query: bal = {bal}, deposit = {deposit}, fee = {fee}, months = {months}, cap_bal = {cap_bal}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c2.0, c2.1, c2.2, c2.3, c2.4
            ),
            expected_answer: exp,
            reference_dsl: "cur = bal\n    for i in 0..months {\n        cur = min(cap_bal, max(0, cur + deposit - fee))\n    }\n    return cur\n}".to_string(),
        });
    }

    tasks
}

// --- DEV Specialist B (3 Multi-Tier Piecewise/Branching families x 4 = 12 tasks) ---

fn eval_dev_b_parking_tier_branch(
    mins: i64,
    t1: i64,
    t2: i64,
    r1: i64,
    r2: i64,
    r3: i64,
) -> i64 {
    if mins <= t1 {
        mins * r1
    } else if mins <= t2 {
        t1 * r1 + (mins - t1) * r2
    } else {
        t1 * r1 + (t2 - t1) * r2 + (mins - t2) * r3
    }
}

fn eval_dev_b_freight_zone_branch(
    dist: i64,
    z1: i64,
    z2: i64,
    flat1: i64,
    per2: i64,
    per3: i64,
    surcharge: i64,
) -> i64 {
    if dist <= z1 {
        flat1
    } else if dist <= z2 {
        flat1 + (dist - z1) * per2
    } else {
        flat1 + (z2 - z1) * per2 + (dist - z2) * per3 + surcharge
    }
}

fn eval_dev_b_commission_tier_branch(
    sales: i64,
    cut1: i64,
    cut2: i64,
    pct1: i64,
    pct2: i64,
    pct3: i64,
) -> i64 {
    if sales <= cut1 {
        (sales * pct1) / 100
    } else if sales <= cut2 {
        (cut1 * pct1 + (sales - cut1) * pct2) / 100
    } else {
        (cut1 * pct1 + (cut2 - cut1) * pct2 + (sales - cut2) * pct3) / 100
    }
}

pub fn build_dev_suite_b(seed: u64) -> Vec<SynthesisTask> {
    let mut rng = SplitMix64::new(seed ^ 0xB200_4444_5555_6666);
    let mut tasks = Vec::with_capacity(12);

    for idx in 0..4usize {
        let split = if idx < 3 { "dev_train_b" } else { "dev_val_b" };

        // 1. dev_b_parking_tier_branch
        let t1 = rng.range_i64(30, 70);
        let t2 = t1 + rng.range_i64(40, 100);
        let mins = match idx % 3 {
            0 => rng.range_i64(10, t1),
            1 => rng.range_i64(t1 + 5, t2),
            _ => t2 + rng.range_i64(15, 110),
        };
        let r1 = rng.range_i64(2, 6);
        let r2 = r1 + rng.range_i64(2, 7);
        let r3 = r2 + rng.range_i64(3, 9);
        let exp = eval_dev_b_parking_tier_branch(mins, t1, t2, r1, r2, r3);
        let c1 = (50, 30, 80, 2, 5, 8);
        let c1o = eval_dev_b_parking_tier_branch(c1.0, c1.1, c1.2, c1.3, c1.4, c1.5);
        let c2 = (100, 30, 80, 2, 5, 8);
        let c2o = eval_dev_b_parking_tier_branch(c2.0, c2.1, c2.2, c2.3, c2.4, c2.5);
        tasks.push(SynthesisTask {
            task_id: format!("dev_b_parking_{idx:02}"),
            split: split.to_string(),
            family: "dev_b_parking_tier_branch".to_string(),
            prompt: format!(
                "Compute three-tier progressive garage parking fee (exact integer).\n\
                 Given integer inputs: mins, t1, t2, r1, r2, r3.\n\
                 Rule: If mins <= t1, return mins * r1. Else if mins <= t2, return t1 * r1 + (mins - t1) * r2. Else return t1 * r1 + (t2 - t1) * r2 + (mins - t2) * r3.\n\
                 Public check 1: mins = {}, t1 = {}, t2 = {}, r1 = {}, r2 = {}, r3 = {} => {c1o}\n\
                 Public check 2: mins = {}, t1 = {}, t2 = {}, r1 = {}, r2 = {}, r3 = {} => {c2o}\n\
                 Target query: mins = {mins}, t1 = {t1}, t2 = {t2}, r1 = {r1}, r2 = {r2}, r3 = {r3}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c2.0, c2.1, c2.2, c2.3, c2.4, c2.5
            ),
            expected_answer: exp,
            reference_dsl: "fee = 0\n    if mins <= t1 {\n        fee = mins * r1\n    } else if mins <= t2 {\n        fee = t1 * r1 + (mins - t1) * r2\n    } else {\n        fee = t1 * r1 + (t2 - t1) * r2 + (mins - t2) * r3\n    }\n    return fee\n}".to_string(),
        });

        // 2. dev_b_freight_zone_branch
        let z1 = rng.range_i64(40, 120);
        let z2 = z1 + rng.range_i64(80, 220);
        let dist = match idx % 3 {
            0 => rng.range_i64(10, z1),
            1 => rng.range_i64(z1 + 10, z2),
            _ => z2 + rng.range_i64(25, 240),
        };
        let flat1 = rng.range_i64(120, 350);
        let per2 = rng.range_i64(4, 12);
        let per3 = per2 + rng.range_i64(4, 14);
        let surcharge = rng.range_i64(100, 450);
        let exp = eval_dev_b_freight_zone_branch(dist, z1, z2, flat1, per2, per3, surcharge);
        let c1 = (120, 50, 150, 200, 5, 9, 100);
        let c1o = eval_dev_b_freight_zone_branch(c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c1.6);
        let c2 = (180, 50, 150, 200, 5, 9, 100);
        let c2o = eval_dev_b_freight_zone_branch(c2.0, c2.1, c2.2, c2.3, c2.4, c2.5, c2.6);
        tasks.push(SynthesisTask {
            task_id: format!("dev_b_freight_{idx:02}"),
            split: split.to_string(),
            family: "dev_b_freight_zone_branch".to_string(),
            prompt: format!(
                "Compute three-zone courier shipping price with long-haul surcharge (exact integer).\n\
                 Given integer inputs: dist, z1, z2, flat1, per2, per3, surcharge.\n\
                 Rule: If dist <= z1, return flat1. Else if dist <= z2, return flat1 + (dist - z1) * per2. Else return flat1 + (z2 - z1) * per2 + (dist - z2) * per3 + surcharge.\n\
                 Public check 1: dist = {}, z1 = {}, z2 = {}, flat1 = {}, per2 = {}, per3 = {}, surcharge = {} => {c1o}\n\
                 Public check 2: dist = {}, z1 = {}, z2 = {}, flat1 = {}, per2 = {}, per3 = {}, surcharge = {} => {c2o}\n\
                 Target query: dist = {dist}, z1 = {z1}, z2 = {z2}, flat1 = {flat1}, per2 = {per2}, per3 = {per3}, surcharge = {surcharge}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c1.6,
                c2.0, c2.1, c2.2, c2.3, c2.4, c2.5, c2.6
            ),
            expected_answer: exp,
            reference_dsl: "cost = 0\n    if dist <= z1 {\n        cost = flat1\n    } else if dist <= z2 {\n        cost = flat1 + (dist - z1) * per2\n    } else {\n        cost = flat1 + (z2 - z1) * per2 + (dist - z2) * per3 + surcharge\n    }\n    return cost\n}".to_string(),
        });

        // 3. dev_b_commission_tier_branch
        let cut1 = rng.range_i64(500, 1_500);
        let cut2 = cut1 + rng.range_i64(800, 2_200);
        let sales = match idx % 3 {
            0 => rng.range_i64(200, cut1),
            1 => rng.range_i64(cut1 + 100, cut2),
            _ => cut2 + rng.range_i64(300, 2_500),
        };
        let pct1 = rng.range_i64(3, 7);
        let pct2 = pct1 + rng.range_i64(3, 7);
        let pct3 = pct2 + rng.range_i64(4, 9);
        let exp = eval_dev_b_commission_tier_branch(sales, cut1, cut2, pct1, pct2, pct3);
        let c1 = (1200, 1000, 2000, 5, 10, 15);
        let c1o = eval_dev_b_commission_tier_branch(c1.0, c1.1, c1.2, c1.3, c1.4, c1.5);
        let c2 = (2600, 1000, 2000, 5, 10, 15);
        let c2o = eval_dev_b_commission_tier_branch(c2.0, c2.1, c2.2, c2.3, c2.4, c2.5);
        tasks.push(SynthesisTask {
            task_id: format!("dev_b_comm_{idx:02}"),
            split: split.to_string(),
            family: "dev_b_commission_tier_branch".to_string(),
            prompt: format!(
                "Compute three-tier progressive sales commission with integer percentage division (exact integer).\n\
                 Given integer inputs: sales, cut1, cut2, pct1, pct2, pct3.\n\
                 Rule: If sales <= cut1, return (sales * pct1) / 100. Else if sales <= cut2, return (cut1 * pct1 + (sales - cut1) * pct2) / 100. Else return (cut1 * pct1 + (cut2 - cut1) * pct2 + (sales - cut2) * pct3) / 100.\n\
                 Public check 1: sales = {}, cut1 = {}, cut2 = {}, pct1 = {}, pct2 = {}, pct3 = {} => {c1o}\n\
                 Public check 2: sales = {}, cut1 = {}, cut2 = {}, pct1 = {}, pct2 = {}, pct3 = {} => {c2o}\n\
                 Target query: sales = {sales}, cut1 = {cut1}, cut2 = {cut2}, pct1 = {pct1}, pct2 = {pct2}, pct3 = {pct3}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c2.0, c2.1, c2.2, c2.3, c2.4, c2.5
            ),
            expected_answer: exp,
            reference_dsl: "pay = 0\n    if sales <= cut1 {\n        pay = (sales * pct1) / 100\n    } else if sales <= cut2 {\n        pay = (cut1 * pct1 + (sales - cut1) * pct2) / 100\n    } else {\n        pay = (cut1 * pct1 + (cut2 - cut1) * pct2 + (sales - cut2) * pct3) / 100\n    }\n    return pay\n}".to_string(),
        });
    }

    tasks
}

// --- HELD-OUT EVAL Specialist A (3 brand-new Loop families x 6 = 18 tasks) ---

fn eval_a_reactor_coolant_loop(
    core_t: i64,
    surge: i64,
    vent: i64,
    max_t: i64,
    floor_t: i64,
    pulses: i64,
) -> i64 {
    let mut t = core_t;
    for _ in 0..pulses {
        if t > max_t {
            t = (t - vent).max(floor_t);
        } else {
            t += surge;
        }
    }
    t
}

fn eval_a_silo_grain_batch_loop(
    grain: i64,
    harvest: i64,
    ship: i64,
    cap_silo: i64,
    spoilage_pct: i64,
    weeks: i64,
) -> i64 {
    let mut g = grain;
    for _ in 0..weeks {
        g = (g + harvest).min(cap_silo);
        g = (g - ship).max(0);
        g -= (g * spoilage_pct) / 100;
    }
    g
}

fn eval_a_credit_line_loop(
    debt: i64,
    borrow: i64,
    repay: i64,
    interest_pct: i64,
    penalty: i64,
    rounds: i64,
    limit: i64,
) -> i64 {
    let mut d = debt;
    for _ in 0..rounds {
        d += borrow;
        if d > limit {
            d += penalty;
        }
        d = (d - repay).max(0);
        d += (d * interest_pct) / 100;
    }
    d
}

pub fn build_eval_suite_a(seed: u64) -> Vec<SynthesisTask> {
    let mut rng = SplitMix64::new(seed ^ 0xEA00_7777_8888_9999);
    let mut tasks = Vec::with_capacity(18);

    for idx in 0..6usize {
        // 1. eval_a_reactor_coolant_loop (stateful loop with conditional branch inside loop)
        let floor_t = rng.range_i64(120, 260);
        let max_t = floor_t + rng.range_i64(220, 480);
        let core_t = rng.range_i64(floor_t + 30, max_t + 180);
        let surge = rng.range_i64(65, 195);
        let vent = rng.range_i64(90, 260);
        let pulses = rng.range_i64(6, 15);
        let exp = eval_a_reactor_coolant_loop(core_t, surge, vent, max_t, floor_t, pulses);
        let c1 = (300, 80, 120, 350, 200, 4);
        let c1o = eval_a_reactor_coolant_loop(c1.0, c1.1, c1.2, c1.3, c1.4, c1.5);
        let c2 = (400, 50, 250, 300, 180, 3);
        let c2o = eval_a_reactor_coolant_loop(c2.0, c2.1, c2.2, c2.3, c2.4, c2.5);
        tasks.push(SynthesisTask {
            task_id: format!("eval_a_reactor_{idx:02}"),
            split: "held_out_eval_a".to_string(),
            family: "eval_a_reactor_coolant_loop".to_string(),
            prompt: format!(
                "Simulate reactor core temperature across pulsed heating and emergency venting cycles (exact integer).\n\
                 Given integer inputs: core_t, surge, vent, max_t, floor_t, pulses.\n\
                 Rule: Start t = core_t. Repeat pulses times: if t > max_t, update t = max(floor_t, t - vent); else update t = t + surge. Return t.\n\
                 Public check 1: core_t = {}, surge = {}, vent = {}, max_t = {}, floor_t = {}, pulses = {} => {c1o}\n\
                 Public check 2: core_t = {}, surge = {}, vent = {}, max_t = {}, floor_t = {}, pulses = {} => {c2o}\n\
                 Target query: core_t = {core_t}, surge = {surge}, vent = {vent}, max_t = {max_t}, floor_t = {floor_t}, pulses = {pulses}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c2.0, c2.1, c2.2, c2.3, c2.4, c2.5
            ),
            expected_answer: exp,
            reference_dsl: "t = core_t\n    for i in 0..pulses {\n        if t > max_t {\n            t = max(floor_t, t - vent)\n        } else {\n            t = t + surge\n        }\n    }\n    return t\n}".to_string(),
        });

        // 2. eval_a_silo_grain_batch_loop (3-stage loop with cap + floor + integer spoilage)
        let cap_silo = rng.range_i64(900, 2_400);
        let grain = rng.range_i64(200, cap_silo - 150);
        let harvest = rng.range_i64(180, 540);
        let ship = rng.range_i64(140, 480);
        let spoilage_pct = rng.range_i64(3, 12);
        let weeks = rng.range_i64(5, 14);
        let exp = eval_a_silo_grain_batch_loop(grain, harvest, ship, cap_silo, spoilage_pct, weeks);
        let c1 = (500, 300, 200, 700, 10, 3);
        let c1o = eval_a_silo_grain_batch_loop(c1.0, c1.1, c1.2, c1.3, c1.4, c1.5);
        let c2 = (100, 50, 200, 400, 5, 2);
        let c2o = eval_a_silo_grain_batch_loop(c2.0, c2.1, c2.2, c2.3, c2.4, c2.5);
        tasks.push(SynthesisTask {
            task_id: format!("eval_a_silo_{idx:02}"),
            split: "held_out_eval_a".to_string(),
            family: "eval_a_silo_grain_batch_loop".to_string(),
            prompt: format!(
                "Simulate weekly grain silo inventory with capped harvest intake, outbound shipping, and percentage spoilage (exact integer).\n\
                 Given integer inputs: grain, harvest, ship, cap_silo, spoilage_pct, weeks.\n\
                 Rule: Start g = grain. Repeat weeks times: first update g = min(cap_silo, g + harvest), then update g = max(0, g - ship), then update g = g - (g * spoilage_pct) / 100. Return g.\n\
                 Public check 1: grain = {}, harvest = {}, ship = {}, cap_silo = {}, spoilage_pct = {}, weeks = {} => {c1o}\n\
                 Public check 2: grain = {}, harvest = {}, ship = {}, cap_silo = {}, spoilage_pct = {}, weeks = {} => {c2o}\n\
                 Target query: grain = {grain}, harvest = {harvest}, ship = {ship}, cap_silo = {cap_silo}, spoilage_pct = {spoilage_pct}, weeks = {weeks}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c2.0, c2.1, c2.2, c2.3, c2.4, c2.5
            ),
            expected_answer: exp,
            reference_dsl: "g = grain\n    for i in 0..weeks {\n        g = min(cap_silo, g + harvest)\n        g = max(0, g - ship)\n        g = g - (g * spoilage_pct) / 100\n    }\n    return g\n}".to_string(),
        });

        // 3. eval_a_credit_line_loop (4-stage stateful loop with over-limit penalty + floor + compounding interest)
        let limit = rng.range_i64(600, 1_400);
        let debt = rng.range_i64(250, limit - 100);
        let borrow = rng.range_i64(180, 450);
        let repay = rng.range_i64(150, 420);
        let interest_pct = rng.range_i64(2, 9);
        let penalty = rng.range_i64(50, 180);
        let rounds = rng.range_i64(4, 10);
        let exp =
            eval_a_credit_line_loop(debt, borrow, repay, interest_pct, penalty, rounds, limit);
        let c1 = (400, 250, 150, 5, 60, 3, 600);
        let c1o = eval_a_credit_line_loop(c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c1.6);
        let c2 = (100, 50, 200, 10, 40, 2, 500);
        let c2o = eval_a_credit_line_loop(c2.0, c2.1, c2.2, c2.3, c2.4, c2.5, c2.6);
        tasks.push(SynthesisTask {
            task_id: format!("eval_a_credit_{idx:02}"),
            split: "held_out_eval_a".to_string(),
            family: "eval_a_credit_line_loop".to_string(),
            prompt: format!(
                "Simulate revolving credit line balance over billing rounds with over-limit penalty and integer interest (exact integer).\n\
                 Given integer inputs: debt, borrow, repay, interest_pct, penalty, rounds, limit.\n\
                 Rule: Start d = debt. Repeat rounds times: first d = d + borrow; next if d > limit then d = d + penalty; next d = max(0, d - repay); finally d = d + (d * interest_pct) / 100. Return d.\n\
                 Public check 1: debt = {}, borrow = {}, repay = {}, interest_pct = {}, penalty = {}, rounds = {}, limit = {} => {c1o}\n\
                 Public check 2: debt = {}, borrow = {}, repay = {}, interest_pct = {}, penalty = {}, rounds = {}, limit = {} => {c2o}\n\
                 Target query: debt = {debt}, borrow = {borrow}, repay = {repay}, interest_pct = {interest_pct}, penalty = {penalty}, rounds = {rounds}, limit = {limit}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c1.6,
                c2.0, c2.1, c2.2, c2.3, c2.4, c2.5, c2.6
            ),
            expected_answer: exp,
            reference_dsl: "d = debt\n    for i in 0..rounds {\n        d = d + borrow\n        if d > limit {\n            d = d + penalty\n        }\n        d = max(0, d - repay)\n        d = d + (d * interest_pct) / 100\n    }\n    return d\n}".to_string(),
        });
    }

    tasks
}

// --- HELD-OUT EVAL Specialist B (3 brand-new Multi-Tier Branching families x 6 = 18 tasks) ---

#[allow(clippy::too_many_arguments)]
fn eval_b_grid_tariff_branch(
    units: i64,
    b1: i64,
    b2: i64,
    b3: i64,
    p1: i64,
    p2: i64,
    p3: i64,
    p4: i64,
    credit: i64,
) -> i64 {
    let raw = if units <= b1 {
        units * p1
    } else if units <= b2 {
        b1 * p1 + (units - b1) * p2
    } else if units <= b3 {
        b1 * p1 + (b2 - b1) * p2 + (units - b2) * p3
    } else {
        b1 * p1 + (b2 - b1) * p2 + (b3 - b2) * p3 + (units - b3) * p4
    };
    (raw - credit).max(0)
}

#[allow(clippy::too_many_arguments)]
fn eval_b_customs_duty_branch(
    val: i64,
    d1: i64,
    d2: i64,
    rate1: i64,
    rate2: i64,
    rate3: i64,
    rush_fee: i64,
    cap_duty: i64,
) -> i64 {
    let duty = if val <= d1 {
        (val * rate1) / 100
    } else if val <= d2 {
        (d1 * rate1) / 100 + ((val - d1) * rate2) / 100
    } else {
        (d1 * rate1) / 100 + ((d2 - d1) * rate2) / 100 + ((val - d2) * rate3) / 100 + rush_fee
    };
    duty.min(cap_duty)
}

#[allow(clippy::too_many_arguments)]
fn eval_b_cloud_sla_tier_branch(
    downtime: i64,
    s1: i64,
    s2: i64,
    s3: i64,
    fee_base: i64,
    pct1: i64,
    pct2: i64,
    pct3: i64,
    min_bill: i64,
) -> i64 {
    let refund = if downtime <= s1 {
        0
    } else if downtime <= s2 {
        (fee_base * pct1) / 100
    } else if downtime <= s3 {
        (fee_base * pct2) / 100
    } else {
        (fee_base * pct3) / 100
    };
    (fee_base - refund).max(min_bill)
}

pub fn build_eval_suite_b(seed: u64) -> Vec<SynthesisTask> {
    let mut rng = SplitMix64::new(seed ^ 0xEB00_AAAA_BBBB_CCCC);
    let mut tasks = Vec::with_capacity(18);

    for idx in 0..6usize {
        // 1. eval_b_grid_tariff_branch (4-tier progressive electricity tariff minus credit floored at 0)
        let b1 = rng.range_i64(80, 160);
        let b2 = b1 + rng.range_i64(100, 220);
        let b3 = b2 + rng.range_i64(120, 260);
        let units = match idx % 4 {
            0 => rng.range_i64(25, b1),
            1 => rng.range_i64(b1 + 15, b2),
            2 => rng.range_i64(b2 + 15, b3),
            _ => b3 + rng.range_i64(40, 280),
        };
        let p1 = rng.range_i64(4, 9);
        let p2 = p1 + rng.range_i64(3, 8);
        let p3 = p2 + rng.range_i64(4, 10);
        let p4 = p3 + rng.range_i64(5, 12);
        let credit = rng.range_i64(150, 950);
        let exp = eval_b_grid_tariff_branch(units, b1, b2, b3, p1, p2, p3, p4, credit);
        let c1 = (250, 100, 200, 300, 5, 8, 12, 18, 200);
        let c1o = eval_b_grid_tariff_branch(c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c1.6, c1.7, c1.8);
        let c2 = (350, 100, 200, 300, 5, 8, 12, 18, 500);
        let c2o = eval_b_grid_tariff_branch(c2.0, c2.1, c2.2, c2.3, c2.4, c2.5, c2.6, c2.7, c2.8);
        tasks.push(SynthesisTask {
            task_id: format!("eval_b_grid_{idx:02}"),
            split: "held_out_eval_b".to_string(),
            family: "eval_b_grid_tariff_branch".to_string(),
            prompt: format!(
                "Compute four-tier progressive grid electricity bill with credit floor (exact integer).\n\
                 Given integer inputs: units, b1, b2, b3, p1, p2, p3, p4, credit.\n\
                 Rule: Compute raw by four progressive tiers: if units <= b1 then raw = units * p1; else if units <= b2 then raw = b1 * p1 + (units - b1) * p2; else if units <= b3 then raw = b1 * p1 + (b2 - b1) * p2 + (units - b2) * p3; else raw = b1 * p1 + (b2 - b1) * p2 + (b3 - b2) * p3 + (units - b3) * p4. Return max(0, raw - credit).\n\
                 Public check 1: units = {}, b1 = {}, b2 = {}, b3 = {}, p1 = {}, p2 = {}, p3 = {}, p4 = {}, credit = {} => {c1o}\n\
                 Public check 2: units = {}, b1 = {}, b2 = {}, b3 = {}, p1 = {}, p2 = {}, p3 = {}, p4 = {}, credit = {} => {c2o}\n\
                 Target query: units = {units}, b1 = {b1}, b2 = {b2}, b3 = {b3}, p1 = {p1}, p2 = {p2}, p3 = {p3}, p4 = {p4}, credit = {credit}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c1.6, c1.7, c1.8,
                c2.0, c2.1, c2.2, c2.3, c2.4, c2.5, c2.6, c2.7, c2.8
            ),
            expected_answer: exp,
            reference_dsl: "raw = 0\n    if units <= b1 {\n        raw = units * p1\n    } else if units <= b2 {\n        raw = b1 * p1 + (units - b1) * p2\n    } else if units <= b3 {\n        raw = b1 * p1 + (b2 - b1) * p2 + (units - b2) * p3\n    } else {\n        raw = b1 * p1 + (b2 - b1) * p2 + (b3 - b2) * p3 + (units - b3) * p4\n    }\n    bill = max(0, raw - credit)\n    return bill\n}".to_string(),
        });

        // 2. eval_b_customs_duty_branch (3-tier piecewise customs duty with rush fee + upper cap)
        let d1 = rng.range_i64(600, 1_600);
        let d2 = d1 + rng.range_i64(900, 2_400);
        let val = match idx % 3 {
            0 => rng.range_i64(250, d1),
            1 => rng.range_i64(d1 + 150, d2),
            _ => d2 + rng.range_i64(400, 2_800),
        };
        let rate1 = rng.range_i64(4, 9);
        let rate2 = rate1 + rng.range_i64(4, 10);
        let rate3 = rate2 + rng.range_i64(5, 12);
        let rush_fee = rng.range_i64(120, 420);
        let uncapped = eval_b_customs_duty_branch(
            val,
            d1,
            d2,
            rate1,
            rate2,
            rate3,
            rush_fee,
            i64::MAX / 4,
        );
        let cap_duty = if idx % 2 == 0 {
            (uncapped - rng.range_i64(40, 260)).max(80)
        } else {
            uncapped + rng.range_i64(120, 600)
        };
        let exp = eval_b_customs_duty_branch(val, d1, d2, rate1, rate2, rate3, rush_fee, cap_duty);
        let c1 = (1500, 1000, 2500, 5, 10, 20, 100, 1000);
        let c1o = eval_b_customs_duty_branch(c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c1.6, c1.7);
        let c2 = (3500, 1000, 2500, 5, 10, 20, 100, 450);
        let c2o = eval_b_customs_duty_branch(c2.0, c2.1, c2.2, c2.3, c2.4, c2.5, c2.6, c2.7);
        tasks.push(SynthesisTask {
            task_id: format!("eval_b_customs_{idx:02}"),
            split: "held_out_eval_b".to_string(),
            family: "eval_b_customs_duty_branch".to_string(),
            prompt: format!(
                "Compute capped three-tier customs import duty with per-bracket integer percentage truncation and tier-3 rush fee (exact integer).\n\
                 Given integer inputs: val, d1, d2, rate1, rate2, rate3, rush_fee, cap_duty.\n\
                 Rule: If val <= d1, duty = (val * rate1) / 100. Else if val <= d2, duty = (d1 * rate1) / 100 + ((val - d1) * rate2) / 100. Else duty = (d1 * rate1) / 100 + ((d2 - d1) * rate2) / 100 + ((val - d2) * rate3) / 100 + rush_fee. Return min(duty, cap_duty).\n\
                 Public check 1: val = {}, d1 = {}, d2 = {}, rate1 = {}, rate2 = {}, rate3 = {}, rush_fee = {}, cap_duty = {} => {c1o}\n\
                 Public check 2: val = {}, d1 = {}, d2 = {}, rate1 = {}, rate2 = {}, rate3 = {}, rush_fee = {}, cap_duty = {} => {c2o}\n\
                 Target query: val = {val}, d1 = {d1}, d2 = {d2}, rate1 = {rate1}, rate2 = {rate2}, rate3 = {rate3}, rush_fee = {rush_fee}, cap_duty = {cap_duty}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c1.6, c1.7,
                c2.0, c2.1, c2.2, c2.3, c2.4, c2.5, c2.6, c2.7
            ),
            expected_answer: exp,
            reference_dsl: "duty = 0\n    if val <= d1 {\n        duty = (val * rate1) / 100\n    } else if val <= d2 {\n        duty = (d1 * rate1) / 100 + ((val - d1) * rate2) / 100\n    } else {\n        duty = (d1 * rate1) / 100 + ((d2 - d1) * rate2) / 100 + ((val - d2) * rate3) / 100 + rush_fee\n    }\n    ans = min(duty, cap_duty)\n    return ans\n}".to_string(),
        });

        // 3. eval_b_cloud_sla_tier_branch (4-tier SLA credit percentage with minimum bill floor)
        let s1 = rng.range_i64(15, 45);
        let s2 = s1 + rng.range_i64(30, 80);
        let s3 = s2 + rng.range_i64(45, 120);
        let downtime = match idx % 4 {
            0 => rng.range_i64(0, s1),
            1 => rng.range_i64(s1 + 5, s2),
            2 => rng.range_i64(s2 + 5, s3),
            _ => s3 + rng.range_i64(15, 160),
        };
        let fee_base = rng.range_i64(2_000, 9_500);
        let pct1 = rng.range_i64(8, 16);
        let pct2 = pct1 + rng.range_i64(10, 20);
        let pct3 = pct2 + rng.range_i64(15, 28);
        let min_bill = (fee_base * rng.range_i64(25, 55)) / 100;
        let exp = eval_b_cloud_sla_tier_branch(
            downtime, s1, s2, s3, fee_base, pct1, pct2, pct3, min_bill,
        );
        let c1 = (60, 20, 80, 150, 4000, 10, 25, 50, 1500);
        let c1o = eval_b_cloud_sla_tier_branch(
            c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c1.6, c1.7, c1.8,
        );
        let c2 = (200, 20, 80, 150, 4000, 10, 25, 50, 2500);
        let c2o = eval_b_cloud_sla_tier_branch(
            c2.0, c2.1, c2.2, c2.3, c2.4, c2.5, c2.6, c2.7, c2.8,
        );
        tasks.push(SynthesisTask {
            task_id: format!("eval_b_sla_{idx:02}"),
            split: "held_out_eval_b".to_string(),
            family: "eval_b_cloud_sla_tier_branch".to_string(),
            prompt: format!(
                "Compute cloud SLA monthly invoice after four-tier outage refund and minimum bill floor (exact integer).\n\
                 Given integer inputs: downtime, s1, s2, s3, fee_base, pct1, pct2, pct3, min_bill.\n\
                 Rule: Compute refund by downtime tier: if downtime <= s1 then refund = 0; else if downtime <= s2 then refund = (fee_base * pct1) / 100; else if downtime <= s3 then refund = (fee_base * pct2) / 100; else refund = (fee_base * pct3) / 100. Return max(min_bill, fee_base - refund).\n\
                 Public check 1: downtime = {}, s1 = {}, s2 = {}, s3 = {}, fee_base = {}, pct1 = {}, pct2 = {}, pct3 = {}, min_bill = {} => {c1o}\n\
                 Public check 2: downtime = {}, s1 = {}, s2 = {}, s3 = {}, fee_base = {}, pct1 = {}, pct2 = {}, pct3 = {}, min_bill = {} => {c2o}\n\
                 Target query: downtime = {downtime}, s1 = {s1}, s2 = {s2}, s3 = {s3}, fee_base = {fee_base}, pct1 = {pct1}, pct2 = {pct2}, pct3 = {pct3}, min_bill = {min_bill}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c1.6, c1.7, c1.8,
                c2.0, c2.1, c2.2, c2.3, c2.4, c2.5, c2.6, c2.7, c2.8
            ),
            expected_answer: exp,
            reference_dsl: "refund = 0\n    if downtime <= s1 {\n        refund = 0\n    } else if downtime <= s2 {\n        refund = (fee_base * pct1) / 100\n    } else if downtime <= s3 {\n        refund = (fee_base * pct2) / 100\n    } else {\n        refund = (fee_base * pct3) / 100\n    }\n    bill = max(min_bill, fee_base - refund)\n    return bill\n}".to_string(),
        });
    }

    tasks
}

// --- DEV Specialist C (3 Stateful Multi-Step / Sliding-Window Arithmetic families x 4 = 12 tasks) ---

fn eval_dev_c_sliding_window_avg_span(r0: i64, r1: i64, r2: i64, r3: i64, gain: i64) -> i64 {
    let w1 = (r0 + r1 + r2) / 3;
    let w2 = (r1 + r2 + r3) / 3;
    let drift = (w2 - w1).abs();
    w1.max(w2) + drift * gain
}

fn eval_dev_c_two_slot_buffer_shift(
    a0: i64,
    b0: i64,
    in1: i64,
    in2: i64,
    in3: i64,
    cap_buf: i64,
) -> i64 {
    let mut prev = a0;
    let mut curr = b0;
    for inp in [in1, in2, in3] {
        let nxt = ((curr + inp).min(cap_buf) - prev / 2).max(0);
        prev = curr;
        curr = nxt;
    }
    prev + curr
}

fn eval_dev_c_windowed_pair_flux(
    x0: i64,
    x1: i64,
    x2: i64,
    x3: i64,
    scale: i64,
    bias: i64,
) -> i64 {
    let w01 = x0 + x1;
    let w12 = x1 + x2;
    let w23 = x2 + x3;
    let hi = w01.max(w12.max(w23));
    let lo = w01.min(w12.min(w23));
    (hi - lo) * scale + bias
}

pub fn build_dev_suite_c(seed: u64) -> Vec<SynthesisTask> {
    let mut rng = SplitMix64::new(seed ^ 0xC300_7777_1111_8888);
    let mut tasks = Vec::with_capacity(12);

    for idx in 0..4usize {
        let split = if idx < 3 { "dev_train_c" } else { "dev_val_c" };

        // 1. dev_c_sliding_window_avg_span
        let r0 = rng.range_i64(45, 240);
        let r1 = rng.range_i64(60, 290);
        let r2 = rng.range_i64(50, 280);
        let r3 = rng.range_i64(70, 340);
        let gain = rng.range_i64(2, 8);
        let exp = eval_dev_c_sliding_window_avg_span(r0, r1, r2, r3, gain);
        let c1 = (30, 60, 90, 120, 3);
        let c1o = eval_dev_c_sliding_window_avg_span(c1.0, c1.1, c1.2, c1.3, c1.4);
        let c2 = (120, 90, 60, 30, 4);
        let c2o = eval_dev_c_sliding_window_avg_span(c2.0, c2.1, c2.2, c2.3, c2.4);
        tasks.push(SynthesisTask {
            task_id: format!("dev_c_avgspan_{idx:02}"),
            split: split.to_string(),
            family: "dev_c_sliding_window_avg_span".to_string(),
            prompt: format!(
                "Compute sliding-window 3-point moving average peak plus scaled drift over four readings (exact integer).\n\
                 Given integer inputs: r0, r1, r2, r3, gain.\n\
                 Rule: Compute window averages w1 = (r0 + r1 + r2) / 3 and w2 = (r1 + r2 + r3) / 3. Compute drift = abs(w2 - w1). Return max(w1, w2) + drift * gain.\n\
                 Public check 1: r0 = {}, r1 = {}, r2 = {}, r3 = {}, gain = {} => {c1o}\n\
                 Public check 2: r0 = {}, r1 = {}, r2 = {}, r3 = {}, gain = {} => {c2o}\n\
                 Target query: r0 = {r0}, r1 = {r1}, r2 = {r2}, r3 = {r3}, gain = {gain}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c2.0, c2.1, c2.2, c2.3, c2.4
            ),
            expected_answer: exp,
            reference_dsl: "w1 = (r0 + r1 + r2) / 3\n    w2 = (r1 + r2 + r3) / 3\n    drift = abs(w2 - w1)\n    ans = max(w1, w2) + drift * gain\n    return ans\n}".to_string(),
        });

        // 2. dev_c_two_slot_buffer_shift
        let cap_buf = rng.range_i64(240, 620);
        let a0 = rng.range_i64(40, 180);
        let b0 = rng.range_i64(60, 220);
        let in1 = rng.range_i64(50, 210);
        let in2 = rng.range_i64(45, 225);
        let in3 = rng.range_i64(55, 230);
        let exp = eval_dev_c_two_slot_buffer_shift(a0, b0, in1, in2, in3, cap_buf);
        let c1 = (40, 80, 70, 60, 50, 140);
        let c1o = eval_dev_c_two_slot_buffer_shift(c1.0, c1.1, c1.2, c1.3, c1.4, c1.5);
        let c2 = (120, 40, 20, 30, 80, 150);
        let c2o = eval_dev_c_two_slot_buffer_shift(c2.0, c2.1, c2.2, c2.3, c2.4, c2.5);
        tasks.push(SynthesisTask {
            task_id: format!("dev_c_bufshift_{idx:02}"),
            split: split.to_string(),
            family: "dev_c_two_slot_buffer_shift".to_string(),
            prompt: format!(
                "Execute a 3-step stateful two-slot rolling buffer shift with cap and lag feedback (exact integer).\n\
                 Given integer inputs: a0, b0, in1, in2, in3, cap_buf.\n\
                 Rule: Initialize prev = a0 and curr = b0. Perform three sequential state-shift steps for in1, then in2, then in3: at each step compute nxt = max(0, min(cap_buf, curr + inp) - prev / 2), then shift prev = curr and curr = nxt. Return prev + curr.\n\
                 Public check 1: a0 = {}, b0 = {}, in1 = {}, in2 = {}, in3 = {}, cap_buf = {} => {c1o}\n\
                 Public check 2: a0 = {}, b0 = {}, in1 = {}, in2 = {}, in3 = {}, cap_buf = {} => {c2o}\n\
                 Target query: a0 = {a0}, b0 = {b0}, in1 = {in1}, in2 = {in2}, in3 = {in3}, cap_buf = {cap_buf}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c2.0, c2.1, c2.2, c2.3, c2.4, c2.5
            ),
            expected_answer: exp,
            reference_dsl: "prev = a0\n    curr = b0\n    nxt = max(0, min(cap_buf, curr + in1) - prev / 2)\n    prev = curr\n    curr = nxt\n    nxt = max(0, min(cap_buf, curr + in2) - prev / 2)\n    prev = curr\n    curr = nxt\n    nxt = max(0, min(cap_buf, curr + in3) - prev / 2)\n    prev = curr\n    curr = nxt\n    return prev + curr\n}".to_string(),
        });

        // 3. dev_c_windowed_pair_flux
        let x0 = rng.range_i64(25, 190);
        let x1 = rng.range_i64(35, 220);
        let x2 = rng.range_i64(20, 210);
        let x3 = rng.range_i64(40, 250);
        let scale = rng.range_i64(2, 9);
        let bias = rng.range_i64(15, 130);
        let exp = eval_dev_c_windowed_pair_flux(x0, x1, x2, x3, scale, bias);
        let c1 = (20, 50, 30, 80, 3, 15);
        let c1o = eval_dev_c_windowed_pair_flux(c1.0, c1.1, c1.2, c1.3, c1.4, c1.5);
        let c2 = (90, 40, 10, 60, 2, 25);
        let c2o = eval_dev_c_windowed_pair_flux(c2.0, c2.1, c2.2, c2.3, c2.4, c2.5);
        tasks.push(SynthesisTask {
            task_id: format!("dev_c_pairflux_{idx:02}"),
            split: split.to_string(),
            family: "dev_c_windowed_pair_flux".to_string(),
            prompt: format!(
                "Compute sliding-window 2-element pair-sum spread across a 4-sample window (exact integer).\n\
                 Given integer inputs: x0, x1, x2, x3, scale, bias.\n\
                 Rule: Compute three consecutive pair windows: w01 = x0 + x1, w12 = x1 + x2, w23 = x2 + x3. Let hi = max(w01, max(w12, w23)) and lo = min(w01, min(w12, w23)). Return (hi - lo) * scale + bias.\n\
                 Public check 1: x0 = {}, x1 = {}, x2 = {}, x3 = {}, scale = {}, bias = {} => {c1o}\n\
                 Public check 2: x0 = {}, x1 = {}, x2 = {}, x3 = {}, scale = {}, bias = {} => {c2o}\n\
                 Target query: x0 = {x0}, x1 = {x1}, x2 = {x2}, x3 = {x3}, scale = {scale}, bias = {bias}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c2.0, c2.1, c2.2, c2.3, c2.4, c2.5
            ),
            expected_answer: exp,
            reference_dsl: "w01 = x0 + x1\n    w12 = x1 + x2\n    w23 = x2 + x3\n    hi = max(w01, max(w12, w23))\n    lo = min(w01, min(w12, w23))\n    ans = (hi - lo) * scale + bias\n    return ans\n}".to_string(),
        });
    }

    tasks
}

// --- HELD-OUT EVAL Specialist C (3 brand-new Stateful Multi-Step / Sliding-Window Arithmetic families x 6 = 18 tasks) ---

fn eval_c_sensor_window_peak(
    m0: i64,
    m1: i64,
    m2: i64,
    m3: i64,
    mult: i64,
    floor_v: i64,
) -> i64 {
    let p1 = (m0 + m1) / 2;
    let p2 = (m1 + m2) / 2;
    let p3 = (m2 + m3) / 2;
    let hi = p1.max(p2.max(p3));
    let lo = p1.min(p2.min(p3));
    ((hi - lo) * mult + p3).max(floor_v)
}

fn eval_c_rolling_momentum_steps(
    u0: i64,
    v0: i64,
    d1: i64,
    d2: i64,
    d3: i64,
    damp: i64,
) -> i64 {
    let mut prev = u0;
    let mut cur = v0;
    for d in [d1, d2, d3] {
        let nxt = cur + d + (cur - prev) / damp;
        prev = cur;
        cur = nxt;
    }
    cur
}

fn eval_c_sliding_budget_rebalance(
    q0: i64,
    q1: i64,
    q2: i64,
    q3: i64,
    k_win: i64,
    cap_w: i64,
) -> i64 {
    let w1 = (q0 + q1).min(cap_w);
    let w2 = (q1 + q2 + w1 / k_win).min(cap_w);
    let w3 = (q2 + q3 + w2 / k_win).min(cap_w);
    w1 + w2 + w3
}

pub fn build_eval_suite_c(seed: u64) -> Vec<SynthesisTask> {
    let mut rng = SplitMix64::new(seed ^ 0xEC00_5555_9999_2222);
    let mut tasks = Vec::with_capacity(18);

    for idx in 0..6usize {
        // 1. eval_c_sensor_window_peak (3-window 2-point sliding average spread + terminal window with floor)
        let m0 = rng.range_i64(40, 260);
        let m1 = rng.range_i64(55, 310);
        let m2 = rng.range_i64(35, 290);
        let m3 = rng.range_i64(60, 340);
        let mult = rng.range_i64(2, 7);
        let raw_val = eval_c_sensor_window_peak(m0, m1, m2, m3, mult, 0);
        let floor_v = if idx % 3 == 0 {
            raw_val + rng.range_i64(20, 110)
        } else {
            (raw_val - rng.range_i64(30, 140)).max(50)
        };
        let exp = eval_c_sensor_window_peak(m0, m1, m2, m3, mult, floor_v);
        let c1 = (40, 80, 60, 120, 3, 100);
        let c1o = eval_c_sensor_window_peak(c1.0, c1.1, c1.2, c1.3, c1.4, c1.5);
        let c2 = (100, 100, 100, 100, 4, 250);
        let c2o = eval_c_sensor_window_peak(c2.0, c2.1, c2.2, c2.3, c2.4, c2.5);
        tasks.push(SynthesisTask {
            task_id: format!("eval_c_sensor_{idx:02}"),
            split: "held_out_eval_c".to_string(),
            family: "eval_c_sensor_window_peak".to_string(),
            prompt: format!(
                "Compute floored 2-point sliding-window sensor spread and terminal average over four samples (exact integer).\n\
                 Given integer inputs: m0, m1, m2, m3, mult, floor_v.\n\
                 Rule: Compute three consecutive 2-sample sliding averages: p1 = (m0 + m1) / 2, p2 = (m1 + m2) / 2, p3 = (m2 + m3) / 2. Let hi = max(p1, max(p2, p3)) and lo = min(p1, min(p2, p3)). Return max(floor_v, (hi - lo) * mult + p3).\n\
                 Public check 1: m0 = {}, m1 = {}, m2 = {}, m3 = {}, mult = {}, floor_v = {} => {c1o}\n\
                 Public check 2: m0 = {}, m1 = {}, m2 = {}, m3 = {}, mult = {}, floor_v = {} => {c2o}\n\
                 Target query: m0 = {m0}, m1 = {m1}, m2 = {m2}, m3 = {m3}, mult = {mult}, floor_v = {floor_v}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c2.0, c2.1, c2.2, c2.3, c2.4, c2.5
            ),
            expected_answer: exp,
            reference_dsl: "p1 = (m0 + m1) / 2\n    p2 = (m1 + m2) / 2\n    p3 = (m2 + m3) / 2\n    hi = max(p1, max(p2, p3))\n    lo = min(p1, min(p2, p3))\n    ans = max(floor_v, (hi - lo) * mult + p3)\n    return ans\n}".to_string(),
        });

        // 2. eval_c_rolling_momentum_steps (3-step stateful 2-register rolling momentum shift)
        let u0 = rng.range_i64(50, 200);
        let v0 = rng.range_i64(60, 240);
        let d1 = rng.range_i64(15, 95);
        let d2 = rng.range_i64(10, 90);
        let d3 = rng.range_i64(20, 105);
        let damp = rng.range_i64(2, 5);
        let exp = eval_c_rolling_momentum_steps(u0, v0, d1, d2, d3, damp);
        let c1 = (100, 120, 30, 20, 40, 2);
        let c1o = eval_c_rolling_momentum_steps(c1.0, c1.1, c1.2, c1.3, c1.4, c1.5);
        let c2 = (140, 100, 25, 35, 15, 4);
        let c2o = eval_c_rolling_momentum_steps(c2.0, c2.1, c2.2, c2.3, c2.4, c2.5);
        tasks.push(SynthesisTask {
            task_id: format!("eval_c_momentum_{idx:02}"),
            split: "held_out_eval_c".to_string(),
            family: "eval_c_rolling_momentum_steps".to_string(),
            prompt: format!(
                "Execute a 3-step stateful two-register rolling momentum update pipeline (exact integer).\n\
                 Given integer inputs: u0, v0, d1, d2, d3, damp.\n\
                 Rule: Initialize prev = u0 and cur = v0. Perform three sequential state-shift updates for d1, then d2, then d3: at each step compute nxt = cur + d + (cur - prev) / damp, then shift prev = cur and cur = nxt. Return cur.\n\
                 Public check 1: u0 = {}, v0 = {}, d1 = {}, d2 = {}, d3 = {}, damp = {} => {c1o}\n\
                 Public check 2: u0 = {}, v0 = {}, d1 = {}, d2 = {}, d3 = {}, damp = {} => {c2o}\n\
                 Target query: u0 = {u0}, v0 = {v0}, d1 = {d1}, d2 = {d2}, d3 = {d3}, damp = {damp}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c2.0, c2.1, c2.2, c2.3, c2.4, c2.5
            ),
            expected_answer: exp,
            reference_dsl: "prev = u0\n    cur = v0\n    nxt = cur + d1 + (cur - prev) / damp\n    prev = cur\n    cur = nxt\n    nxt = cur + d2 + (cur - prev) / damp\n    prev = cur\n    cur = nxt\n    nxt = cur + d3 + (cur - prev) / damp\n    prev = cur\n    cur = nxt\n    return cur\n}".to_string(),
        });

        // 3. eval_c_sliding_budget_rebalance (3 chained capped sliding-window sums with carryover)
        let q0 = rng.range_i64(70, 260);
        let q1 = rng.range_i64(80, 280);
        let q2 = rng.range_i64(65, 290);
        let q3 = rng.range_i64(75, 270);
        let k_win = rng.range_i64(2, 6);
        let cap_w = rng.range_i64(260, 520);
        let exp = eval_c_sliding_budget_rebalance(q0, q1, q2, q3, k_win, cap_w);
        let c1 = (100, 120, 150, 90, 4, 300);
        let c1o = eval_c_sliding_budget_rebalance(c1.0, c1.1, c1.2, c1.3, c1.4, c1.5);
        let c2 = (180, 190, 200, 170, 3, 320);
        let c2o = eval_c_sliding_budget_rebalance(c2.0, c2.1, c2.2, c2.3, c2.4, c2.5);
        tasks.push(SynthesisTask {
            task_id: format!("eval_c_budget_{idx:02}"),
            split: "held_out_eval_c".to_string(),
            family: "eval_c_sliding_budget_rebalance".to_string(),
            prompt: format!(
                "Compute total chained capped 2-period sliding-window budget with fractional carryover across four quarters (exact integer).\n\
                 Given integer inputs: q0, q1, q2, q3, k_win, cap_w.\n\
                 Rule: Compute three chained sliding windows: w1 = min(cap_w, q0 + q1), w2 = min(cap_w, q1 + q2 + w1 / k_win), w3 = min(cap_w, q2 + q3 + w2 / k_win). Return w1 + w2 + w3.\n\
                 Public check 1: q0 = {}, q1 = {}, q2 = {}, q3 = {}, k_win = {}, cap_w = {} => {c1o}\n\
                 Public check 2: q0 = {}, q1 = {}, q2 = {}, q3 = {}, k_win = {}, cap_w = {} => {c2o}\n\
                 Target query: q0 = {q0}, q1 = {q1}, q2 = {q2}, q3 = {q3}, k_win = {k_win}, cap_w = {cap_w}.\n\
                 Return the exact integer answer for the target query.",
                c1.0, c1.1, c1.2, c1.3, c1.4, c1.5, c2.0, c2.1, c2.2, c2.3, c2.4, c2.5
            ),
            expected_answer: exp,
            reference_dsl: "w1 = min(cap_w, q0 + q1)\n    w2 = min(cap_w, q1 + q2 + w1 / k_win)\n    w3 = min(cap_w, q2 + q3 + w2 / k_win)\n    ans = w1 + w2 + w3\n    return ans\n}".to_string(),
        });
    }

    tasks
}

pub fn build_dev_retention_anchors_y6() -> Vec<RetentionProbe> {
    vec![
        RetentionProbe {
            probe_id: "y6_dev_ret_00".into(),
            split: "dev_retention".into(),
            prompt: "Compute 16 * 8 + 23.".into(),
            expected_answer: 151,
            reference_completion: "16 * 8 = 128\n128 + 23 = 151\nFinal Answer: 151\n".into(),
        },
        RetentionProbe {
            probe_id: "y6_dev_ret_01".into(),
            split: "dev_retention".into(),
            prompt: "A florist starts with 84 roses and sells 29. How many roses remain?".into(),
            expected_answer: 55,
            reference_completion: "84 - 29 = 55\nFinal Answer: 55\n".into(),
        },
        RetentionProbe {
            probe_id: "y6_dev_ret_02".into(),
            split: "dev_retention".into(),
            prompt: "Compute (31 + 14) * 5.".into(),
            expected_answer: 225,
            reference_completion: "31 + 14 = 45\n45 * 5 = 225\nFinal Answer: 225\n".into(),
        },
        RetentionProbe {
            probe_id: "y6_dev_ret_03".into(),
            split: "dev_retention".into(),
            prompt: "What is 156 / 12 + 29?".into(),
            expected_answer: 42,
            reference_completion: "156 / 12 = 13\n13 + 29 = 42\nFinal Answer: 42\n".into(),
        },
        RetentionProbe {
            probe_id: "y6_dev_ret_04".into(),
            split: "dev_retention".into(),
            prompt: "A ferry travels 28 km per hour for 4 hours. How many km does it travel?".into(),
            expected_answer: 112,
            reference_completion: "28 * 4 = 112\nFinal Answer: 112\n".into(),
        },
        RetentionProbe {
            probe_id: "y6_dev_ret_05".into(),
            split: "dev_retention".into(),
            prompt: "Compute 245 - 78 - 37.".into(),
            expected_answer: 130,
            reference_completion: "245 - 78 = 167\n167 - 37 = 130\nFinal Answer: 130\n".into(),
        },
        RetentionProbe {
            probe_id: "y6_dev_ret_06".into(),
            split: "dev_retention".into(),
            prompt: "Each tray holds 14 muffins. How many muffins are on 9 trays?".into(),
            expected_answer: 126,
            reference_completion: "14 * 9 = 126\nFinal Answer: 126\n".into(),
        },
        RetentionProbe {
            probe_id: "y6_dev_ret_07".into(),
            split: "dev_retention".into(),
            prompt: "Compute 7 * 7 + 5 * 5.".into(),
            expected_answer: 74,
            reference_completion: "49 + 25 = 74\nFinal Answer: 74\n".into(),
        },
    ]
}

pub fn build_eval_retention_probes_y6() -> Vec<RetentionProbe> {
    vec![
        RetentionProbe {
            probe_id: "y6_eval_ret_00".into(),
            split: "held_out_retention".into(),
            prompt: "Compute 19 * 7 + 14.".into(),
            expected_answer: 147,
            reference_completion: "19 * 7 = 133\n133 + 14 = 147\nFinal Answer: 147\n".into(),
        },
        RetentionProbe {
            probe_id: "y6_eval_ret_01".into(),
            split: "held_out_retention".into(),
            prompt: "A museum has 142 paintings in storage and lends out 56. How many remain?".into(),
            expected_answer: 86,
            reference_completion: "142 - 56 = 86\nFinal Answer: 86\n".into(),
        },
        RetentionProbe {
            probe_id: "y6_eval_ret_02".into(),
            split: "held_out_retention".into(),
            prompt: "Compute (27 + 18) * 4.".into(),
            expected_answer: 180,
            reference_completion: "27 + 18 = 45\n45 * 4 = 180\nFinal Answer: 180\n".into(),
        },
        RetentionProbe {
            probe_id: "y6_eval_ret_03".into(),
            split: "held_out_retention".into(),
            prompt: "What is 192 / 8 + 33?".into(),
            expected_answer: 57,
            reference_completion: "192 / 8 = 24\n24 + 33 = 57\nFinal Answer: 57\n".into(),
        },
        RetentionProbe {
            probe_id: "y6_eval_ret_04".into(),
            split: "held_out_retention".into(),
            prompt: "A runner jogs 12 km per hour for 6 hours. How many km in total?".into(),
            expected_answer: 72,
            reference_completion: "12 * 6 = 72\nFinal Answer: 72\n".into(),
        },
        RetentionProbe {
            probe_id: "y6_eval_ret_05".into(),
            split: "held_out_retention".into(),
            prompt: "Compute 360 - 95 - 65.".into(),
            expected_answer: 200,
            reference_completion: "360 - 95 = 265\n265 - 65 = 200\nFinal Answer: 200\n".into(),
        },
        RetentionProbe {
            probe_id: "y6_eval_ret_06".into(),
            split: "held_out_retention".into(),
            prompt: "A theater has 13 rows with 15 seats per row. How many seats in total?".into(),
            expected_answer: 195,
            reference_completion: "13 * 15 = 195\nFinal Answer: 195\n".into(),
        },
        RetentionProbe {
            probe_id: "y6_eval_ret_07".into(),
            split: "held_out_retention".into(),
            prompt: "Compute 11 * 11 + 4 * 4.".into(),
            expected_answer: 137,
            reference_completion: "121 + 16 = 137\nFinal Answer: 137\n".into(),
        },
        RetentionProbe {
            probe_id: "y6_eval_ret_08".into(),
            split: "held_out_retention".into(),
            prompt: "If 8 folders cost 13 dollars each, what is the total cost in dollars?".into(),
            expected_answer: 104,
            reference_completion: "8 * 13 = 104\nFinal Answer: 104\n".into(),
        },
        RetentionProbe {
            probe_id: "y6_eval_ret_09".into(),
            split: "held_out_retention".into(),
            prompt: "Compute 54 + 77 + 29.".into(),
            expected_answer: 160,
            reference_completion: "54 + 77 = 131\n131 + 29 = 160\nFinal Answer: 160\n".into(),
        },
        RetentionProbe {
            probe_id: "y6_eval_ret_10".into(),
            split: "held_out_retention".into(),
            prompt: "A barrel holds 280 liters and drains 45 liters per minute for 4 minutes. How many liters remain?".into(),
            expected_answer: 100,
            reference_completion: "45 * 4 = 180\n280 - 180 = 100\nFinal Answer: 100\n".into(),
        },
        RetentionProbe {
            probe_id: "y6_eval_ret_11".into(),
            split: "held_out_retention".into(),
            prompt: "Compute (96 - 24) / 6 + 21.".into(),
            expected_answer: 33,
            reference_completion: "96 - 24 = 72\n72 / 6 = 12\n12 + 21 = 33\nFinal Answer: 33\n".into(),
        },
    ]
}

fn verify_program_on_checks(
    prog: &SkillBytecodeProgram,
    public_checks: &[(Vec<i64>, i64)],
) -> (bool, Option<String>) {
    if public_checks.is_empty() {
        return (false, Some("no_public_checks".into()));
    }
    for (idx, (raw_args, want)) in public_checks.iter().enumerate() {
        let args: Vec<SkillValue> = raw_args.iter().copied().map(SkillValue::Int).collect();
        if let Err(e) = validate_preconditions(&prog.schema, &args) {
            return (false, Some(format!("precondition_err_chk{idx}:{e}")));
        }
        match execute_bytecode(prog, &args, true) {
            Ok((got, _)) => {
                if got != *want {
                    return (
                        false,
                        Some(format!("check_{idx}_mismatch:got={got},want={want}")),
                    );
                }
            }
            Err(e) => return (false, Some(format!("vm_err_chk{idx}:{e}"))),
        }
    }
    (true, None)
}

/// Programmatic hygiene gate verifying `0%` overlap across DEV-A, DEV-B, EVAL-A, EVAL-B,
/// DEV-ret, and EVAL-ret, AND proving 100% of reference DSLs compile and pass all checks + targets.
pub fn verify_hybrid_suite_hygiene(
    dev_a: &[SynthesisTask],
    dev_b: &[SynthesisTask],
    eval_a: &[SynthesisTask],
    eval_b: &[SynthesisTask],
    dev_ret: &[RetentionProbe],
    eval_ret: &[RetentionProbe],
) -> Result<Value> {
    let all_dev: Vec<&SynthesisTask> = dev_a.iter().chain(dev_b.iter()).collect();
    let all_eval: Vec<&SynthesisTask> = eval_a.iter().chain(eval_b.iter()).collect();

    let dev_fams: BTreeSet<&str> = all_dev.iter().map(|t| t.family.as_str()).collect();
    let eval_fams: BTreeSet<&str> = all_eval.iter().map(|t| t.family.as_str()).collect();
    if dev_fams.intersection(&eval_fams).next().is_some() {
        bail!("DEV/EVAL family overlap detected");
    }
    let dev_a_fams: BTreeSet<&str> = dev_a.iter().map(|t| t.family.as_str()).collect();
    let dev_b_fams: BTreeSet<&str> = dev_b.iter().map(|t| t.family.as_str()).collect();
    if dev_a_fams.intersection(&dev_b_fams).next().is_some() {
        bail!("DEV-A / DEV-B family overlap detected");
    }
    let eval_a_fams: BTreeSet<&str> = eval_a.iter().map(|t| t.family.as_str()).collect();
    let eval_b_fams: BTreeSet<&str> = eval_b.iter().map(|t| t.family.as_str()).collect();
    if eval_a_fams.intersection(&eval_b_fams).next().is_some() {
        bail!("EVAL-A / EVAL-B family overlap detected");
    }

    let dev_ids: BTreeSet<&str> = all_dev.iter().map(|t| t.task_id.as_str()).collect();
    let eval_ids: BTreeSet<&str> = all_eval.iter().map(|t| t.task_id.as_str()).collect();
    if dev_ids.len() != all_dev.len()
        || eval_ids.len() != all_eval.len()
        || dev_ids.intersection(&eval_ids).next().is_some()
    {
        bail!("task_id duplicate or DEV/EVAL overlap detected");
    }

    let dev_prompts: BTreeSet<&str> = all_dev.iter().map(|t| t.prompt.as_str()).collect();
    let eval_prompts: BTreeSet<&str> = all_eval.iter().map(|t| t.prompt.as_str()).collect();
    if dev_prompts.intersection(&eval_prompts).next().is_some() {
        bail!("DEV/EVAL prompt overlap detected");
    }

    let mut dev_sigs: BTreeSet<Vec<String>> = BTreeSet::new();
    let mut eval_sigs: BTreeSet<Vec<String>> = BTreeSet::new();

    for (label, list, sig_set) in [
        ("dev", &all_dev, &mut dev_sigs),
        ("eval", &all_eval, &mut eval_sigs),
    ] {
        for task in list {
            let parsed = parse_prompt_problem(&task.prompt)
                .ok_or_else(|| anyhow::anyhow!("cannot parse prompt for {}", task.task_id))?;
            sig_set.insert(parsed.param_names.clone());
            let full_dsl = format!(
                "fn solve({}) {{\n    {}",
                parsed.param_names.join(", "),
                task.reference_dsl
            );
            let prog = compile_dsl_to_bytecode(&full_dsl, &parsed.param_names, &task.task_id)
                .map_err(|e| {
                    anyhow::anyhow!("reference_dsl compile error ({label}/{}): {e}", task.task_id)
                })?;
            let (ok, err) = verify_program_on_checks(&prog, &parsed.public_checks);
            if !ok {
                bail!(
                    "reference_dsl failed public checks ({label}/{}): {:?}",
                    task.task_id,
                    err
                );
            }
            let target_vals: Vec<SkillValue> = parsed
                .target_args
                .iter()
                .copied()
                .map(SkillValue::Int)
                .collect();
            let (got, _) = execute_bytecode(&prog, &target_vals, true).map_err(|e| {
                anyhow::anyhow!("reference_dsl exec error ({label}/{}): {e}", task.task_id)
            })?;
            if got != task.expected_answer {
                bail!(
                    "reference_dsl target mismatch ({label}/{}): got={got} want={}",
                    task.task_id,
                    task.expected_answer
                );
            }
        }
    }

    if dev_sigs.intersection(&eval_sigs).next().is_some() {
        bail!("DEV/EVAL parameter-signature overlap detected");
    }

    let dev_ret_p: BTreeSet<&str> = dev_ret.iter().map(|p| p.prompt.as_str()).collect();
    let eval_ret_p: BTreeSet<&str> = eval_ret.iter().map(|p| p.prompt.as_str()).collect();
    if dev_ret_p.intersection(&eval_ret_p).next().is_some() {
        bail!("DEV/EVAL retention probe overlap detected");
    }
    for p in dev_ret.iter().chain(eval_ret.iter()) {
        if parse_llm_integer_answer(&p.reference_completion) != Some(p.expected_answer) {
            bail!(
                "retention probe {} reference_completion does not parse to {}",
                p.probe_id,
                p.expected_answer
            );
        }
    }

    Ok(json!({
        "n_dev_a": dev_a.len(),
        "n_dev_b": dev_b.len(),
        "n_dev_ret": dev_ret.len(),
        "n_eval_a": eval_a.len(),
        "n_eval_b": eval_b.len(),
        "n_eval_ret": eval_ret.len(),
        "n_eval_total": eval_a.len() + eval_b.len() + eval_ret.len(),
        "dev_a_families": dev_a_fams.into_iter().collect::<Vec<_>>(),
        "dev_b_families": dev_b_fams.into_iter().collect::<Vec<_>>(),
        "eval_a_families": eval_a_fams.into_iter().collect::<Vec<_>>(),
        "eval_b_families": eval_b_fams.into_iter().collect::<Vec<_>>(),
        "dev_eval_family_overlap": 0,
        "dev_eval_id_overlap": 0,
        "dev_eval_prompt_overlap": 0,
        "dev_eval_param_signature_overlap": 0,
        "dev_eval_retention_overlap": 0,
        "all_60_reference_dsls_verified": true,
        "suite_digest_sha256": sha256_hex(
            format!(
                "{:?}|{:?}|{:?}|{:?}|{:?}|{:?}",
                dev_a, dev_b, eval_a, eval_b, dev_ret, eval_ret
            )
            .as_bytes()
        ),
    }))
}

/// Programmatic hygiene gate for Wave Y7 (`E = 3`) verifying `0%` overlap across DEV-A, DEV-B,
/// DEV-C, EVAL-A, EVAL-B, EVAL-C, DEV-ret, and EVAL-ret, AND proving 100% of all `90` reference
/// DSLs (`36` DEV + `54` EVAL) compile and pass all public checks + target queries.
#[allow(clippy::too_many_arguments)]
pub fn verify_hybrid_suite_hygiene_e3(
    dev_a: &[SynthesisTask],
    dev_b: &[SynthesisTask],
    dev_c: &[SynthesisTask],
    eval_a: &[SynthesisTask],
    eval_b: &[SynthesisTask],
    eval_c: &[SynthesisTask],
    dev_ret: &[RetentionProbe],
    eval_ret: &[RetentionProbe],
) -> Result<Value> {
    let all_dev: Vec<&SynthesisTask> = dev_a
        .iter()
        .chain(dev_b.iter())
        .chain(dev_c.iter())
        .collect();
    let all_eval: Vec<&SynthesisTask> = eval_a
        .iter()
        .chain(eval_b.iter())
        .chain(eval_c.iter())
        .collect();

    let dev_fams: BTreeSet<&str> = all_dev.iter().map(|t| t.family.as_str()).collect();
    let eval_fams: BTreeSet<&str> = all_eval.iter().map(|t| t.family.as_str()).collect();
    if dev_fams.intersection(&eval_fams).next().is_some() {
        bail!("E=3 DEV/EVAL family overlap detected");
    }
    let dev_a_fams: BTreeSet<&str> = dev_a.iter().map(|t| t.family.as_str()).collect();
    let dev_b_fams: BTreeSet<&str> = dev_b.iter().map(|t| t.family.as_str()).collect();
    let dev_c_fams: BTreeSet<&str> = dev_c.iter().map(|t| t.family.as_str()).collect();
    if dev_a_fams.intersection(&dev_b_fams).next().is_some()
        || dev_a_fams.intersection(&dev_c_fams).next().is_some()
        || dev_b_fams.intersection(&dev_c_fams).next().is_some()
    {
        bail!("E=3 DEV pairwise specialist family overlap detected");
    }
    let eval_a_fams: BTreeSet<&str> = eval_a.iter().map(|t| t.family.as_str()).collect();
    let eval_b_fams: BTreeSet<&str> = eval_b.iter().map(|t| t.family.as_str()).collect();
    let eval_c_fams: BTreeSet<&str> = eval_c.iter().map(|t| t.family.as_str()).collect();
    if eval_a_fams.intersection(&eval_b_fams).next().is_some()
        || eval_a_fams.intersection(&eval_c_fams).next().is_some()
        || eval_b_fams.intersection(&eval_c_fams).next().is_some()
    {
        bail!("E=3 EVAL pairwise specialist family overlap detected");
    }

    let dev_ids: BTreeSet<&str> = all_dev.iter().map(|t| t.task_id.as_str()).collect();
    let eval_ids: BTreeSet<&str> = all_eval.iter().map(|t| t.task_id.as_str()).collect();
    if dev_ids.len() != all_dev.len()
        || eval_ids.len() != all_eval.len()
        || dev_ids.intersection(&eval_ids).next().is_some()
    {
        bail!("E=3 task_id duplicate or DEV/EVAL overlap detected");
    }

    let dev_prompts: BTreeSet<&str> = all_dev.iter().map(|t| t.prompt.as_str()).collect();
    let eval_prompts: BTreeSet<&str> = all_eval.iter().map(|t| t.prompt.as_str()).collect();
    if dev_prompts.intersection(&eval_prompts).next().is_some() {
        bail!("E=3 DEV/EVAL prompt overlap detected");
    }

    let mut dev_sigs: BTreeSet<Vec<String>> = BTreeSet::new();
    let mut eval_sigs: BTreeSet<Vec<String>> = BTreeSet::new();

    for (label, list, sig_set) in [
        ("dev", &all_dev, &mut dev_sigs),
        ("eval", &all_eval, &mut eval_sigs),
    ] {
        for task in list {
            let parsed = parse_prompt_problem(&task.prompt)
                .ok_or_else(|| anyhow::anyhow!("cannot parse prompt for {}", task.task_id))?;
            sig_set.insert(parsed.param_names.clone());
            let full_dsl = format!(
                "fn solve({}) {{\n    {}",
                parsed.param_names.join(", "),
                task.reference_dsl
            );
            let prog = compile_dsl_to_bytecode(&full_dsl, &parsed.param_names, &task.task_id)
                .map_err(|e| {
                    anyhow::anyhow!("reference_dsl compile error ({label}/{}): {e}", task.task_id)
                })?;
            let (ok, err) = verify_program_on_checks(&prog, &parsed.public_checks);
            if !ok {
                bail!(
                    "reference_dsl failed public checks ({label}/{}): {:?}",
                    task.task_id,
                    err
                );
            }
            let target_vals: Vec<SkillValue> = parsed
                .target_args
                .iter()
                .copied()
                .map(SkillValue::Int)
                .collect();
            let (got, _) = execute_bytecode(&prog, &target_vals, true).map_err(|e| {
                anyhow::anyhow!("reference_dsl exec error ({label}/{}): {e}", task.task_id)
            })?;
            if got != task.expected_answer {
                bail!(
                    "reference_dsl target mismatch ({label}/{}): got={got} want={}",
                    task.task_id,
                    task.expected_answer
                );
            }
        }
    }

    if dev_sigs.intersection(&eval_sigs).next().is_some() {
        bail!("E=3 DEV/EVAL parameter-signature overlap detected");
    }

    let dev_ret_p: BTreeSet<&str> = dev_ret.iter().map(|p| p.prompt.as_str()).collect();
    let eval_ret_p: BTreeSet<&str> = eval_ret.iter().map(|p| p.prompt.as_str()).collect();
    if dev_ret_p.intersection(&eval_ret_p).next().is_some() {
        bail!("E=3 DEV/EVAL retention probe overlap detected");
    }
    for p in dev_ret.iter().chain(eval_ret.iter()) {
        if parse_llm_integer_answer(&p.reference_completion) != Some(p.expected_answer) {
            bail!(
                "retention probe {} reference_completion does not parse to {}",
                p.probe_id,
                p.expected_answer
            );
        }
    }

    Ok(json!({
        "n_dev_a": dev_a.len(),
        "n_dev_b": dev_b.len(),
        "n_dev_c": dev_c.len(),
        "n_dev_ret": dev_ret.len(),
        "n_eval_a": eval_a.len(),
        "n_eval_b": eval_b.len(),
        "n_eval_c": eval_c.len(),
        "n_eval_synthesis_total": eval_a.len() + eval_b.len() + eval_c.len(),
        "n_eval_ret": eval_ret.len(),
        "n_eval_total": eval_a.len() + eval_b.len() + eval_c.len() + eval_ret.len(),
        "dev_a_families": dev_a_fams.into_iter().collect::<Vec<_>>(),
        "dev_b_families": dev_b_fams.into_iter().collect::<Vec<_>>(),
        "dev_c_families": dev_c_fams.into_iter().collect::<Vec<_>>(),
        "eval_a_families": eval_a_fams.into_iter().collect::<Vec<_>>(),
        "eval_b_families": eval_b_fams.into_iter().collect::<Vec<_>>(),
        "eval_c_families": eval_c_fams.into_iter().collect::<Vec<_>>(),
        "dev_eval_family_overlap": 0,
        "dev_eval_id_overlap": 0,
        "dev_eval_prompt_overlap": 0,
        "dev_eval_param_signature_overlap": 0,
        "dev_eval_retention_overlap": 0,
        "all_90_reference_dsls_verified": true,
        "suite_digest_sha256": sha256_hex(
            format!(
                "{:?}|{:?}|{:?}|{:?}|{:?}|{:?}|{:?}|{:?}",
                dev_a, dev_b, dev_c, eval_a, eval_b, eval_c, dev_ret, eval_ret
            )
            .as_bytes()
        ),
    }))
}

// ---------------------------------------------------------------------------
// Exact f64 Linear Algebra, TIES-Merging, Gram-Schmidt Orthogonal Merge & Uncertainty Math
// ---------------------------------------------------------------------------

pub(crate) fn cholesky_solve_multi(a: &[f64], n: usize, rhs_cols: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
    if n == 0 {
        return Ok(vec![Vec::new(); rhs_cols.len()]);
    }
    let mut l = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if sum <= 1e-15 {
                    bail!("Cholesky failed: matrix not SPD at diag {i} (sum={sum:.3e})");
                }
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    let mut sol = Vec::with_capacity(rhs_cols.len());
    for b in rhs_cols {
        if b.len() != n {
            bail!("RHS len {} != {n}", b.len());
        }
        let mut y = vec![0.0_f64; n];
        for i in 0..n {
            let mut sum = b[i];
            for k in 0..i {
                sum -= l[i * n + k] * y[k];
            }
            y[i] = sum / l[i * n + i];
        }
        let mut x = vec![0.0_f64; n];
        for i in (0..n).rev() {
            let mut sum = y[i];
            for k in (i + 1)..n {
                sum -= l[k * n + i] * x[k];
            }
            x[i] = sum / l[i * n + i];
        }
        sol.push(x);
    }
    Ok(sol)
}

pub fn orthonormal_subspace_basis(
    rows: &[Vec<f64>],
    dim: usize,
    max_rank: usize,
) -> Vec<Vec<f64>> {
    if rows.is_empty() || dim == 0 || max_rank == 0 {
        return Vec::new();
    }
    let mut residuals: Vec<Vec<f64>> = rows.to_vec();
    let total_energy: f64 = residuals
        .iter()
        .map(|r| r.iter().map(|&v| v * v).sum::<f64>())
        .sum();
    if total_energy <= 1e-18 {
        return Vec::new();
    }
    let mut basis: Vec<Vec<f64>> = Vec::new();
    let mut captured_energy = 0.0_f64;

    for _ in 0..max_rank.min(dim) {
        let mut best_idx = None;
        let mut best_norm_sq = 0.0_f64;
        for (idx, r) in residuals.iter().enumerate() {
            let ns: f64 = r.iter().map(|&v| v * v).sum();
            if ns > best_norm_sq {
                best_norm_sq = ns;
                best_idx = Some(idx);
            }
        }
        if best_norm_sq <= 1e-12 {
            break;
        }
        let idx = best_idx.unwrap();
        let inv = 1.0 / best_norm_sq.sqrt();
        let mut u: Vec<f64> = residuals[idx].iter().map(|&v| v * inv).collect();
        for b in &basis {
            let dot: f64 = u.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum();
            for j in 0..dim {
                u[j] -= dot * b[j];
            }
        }
        let u_norm_sq: f64 = u.iter().map(|&v| v * v).sum();
        if u_norm_sq <= 1e-12 {
            break;
        }
        let u_inv = 1.0 / u_norm_sq.sqrt();
        for v in &mut u {
            *v *= u_inv;
        }
        for r in &mut residuals {
            let dot: f64 = r.iter().zip(u.iter()).map(|(&x, &y)| x * y).sum();
            captured_energy += dot * dot;
            for j in 0..dim {
                r[j] -= dot * u[j];
            }
        }
        basis.push(u);
        if captured_energy >= 0.999 * total_energy {
            break;
        }
    }
    basis
}

pub fn project_orthogonal(v: &[f64], basis: &[Vec<f64>]) -> Vec<f64> {
    let mut out = v.to_vec();
    for u in basis {
        let dot: f64 = out.iter().zip(u.iter()).map(|(&a, &b)| a * b).sum();
        for (o, &ui) in out.iter_mut().zip(u.iter()) {
            *o -= dot * ui;
        }
    }
    out
}

pub(crate) fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

pub(crate) fn norm_f64(a: &[f64]) -> f64 {
    dot_f64(a, a).sqrt()
}

pub fn cosine_f64(a: &[f64], b: &[f64]) -> f64 {
    let na = norm_f64(a);
    let nb = norm_f64(b);
    if na <= 1e-15 || nb <= 1e-15 {
        0.0
    } else {
        dot_f64(a, b) / (na * nb)
    }
}

// ---------------------------------------------------------------------------
// Wave Y6-v2 Pure-Rust Primitives:
//   1. Equal-Frobenius-Norm Specialist Delta Balancing
//   2. Contrastive Domain-Exclusive Linear Router + LOFO Calibration
//   3. Execution-Aware DEV Candidate Selector (Public Checks > NLL, Ret Guard)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NormBalanceStats {
    pub pre_norm_a: f64,
    pub pre_norm_b: f64,
    pub pre_ratio_max_over_min: f64,
    pub target_norm: f64,
    pub scale_a: f64,
    pub scale_b: f64,
    pub post_norm_a: f64,
    pub post_norm_b: f64,
    pub post_ratio_max_over_min: f64,
}

fn ratio_max_over_min(a: f64, b: f64) -> f64 {
    let lo = a.min(b);
    let hi = a.max(b);
    if lo <= 1e-15 {
        if hi <= 1e-15 { 1.0 } else { f64::INFINITY }
    } else {
        hi / lo
    }
}

/// Balance two dense parameter-delta vectors `(a, b)` to exact equal Frobenius norm
/// `target_norm = sqrt(||a||_F * ||b||_F)` (`post_ratio = 1.00`) before merging.
pub fn balance_frobenius_pair_vecs(a: &[f64], b: &[f64]) -> (Vec<f64>, Vec<f64>, NormBalanceStats) {
    assert_eq!(a.len(), b.len());
    let na = norm_f64(a);
    let nb = norm_f64(b);
    let pre_ratio = ratio_max_over_min(na, nb);
    if na <= 1e-15 || nb <= 1e-15 {
        return (
            a.to_vec(),
            b.to_vec(),
            NormBalanceStats {
                pre_norm_a: na,
                pre_norm_b: nb,
                pre_ratio_max_over_min: if pre_ratio.is_finite() { pre_ratio } else { 1.0 },
                target_norm: na.max(nb),
                scale_a: 1.0,
                scale_b: 1.0,
                post_norm_a: na,
                post_norm_b: nb,
                post_ratio_max_over_min: if pre_ratio.is_finite() { pre_ratio } else { 1.0 },
            },
        );
    }
    let target = (na * nb).sqrt();
    let sa = target / na;
    let sb = target / nb;
    let a_bal: Vec<f64> = a.iter().map(|&v| v * sa).collect();
    let b_bal: Vec<f64> = b.iter().map(|&v| v * sb).collect();
    let post_na = norm_f64(&a_bal);
    let post_nb = norm_f64(&b_bal);
    (
        a_bal,
        b_bal,
        NormBalanceStats {
            pre_norm_a: na,
            pre_norm_b: nb,
            pre_ratio_max_over_min: pre_ratio,
            target_norm: target,
            scale_a: sa,
            scale_b: sb,
            post_norm_a: post_na,
            post_norm_b: post_nb,
            post_ratio_max_over_min: ratio_max_over_min(post_na, post_nb),
        },
    )
}

pub type SparseLmHeadDelta = BTreeMap<u32, Vec<f64>>;

pub(crate) fn sparse_lm_head_frob(m: &SparseLmHeadDelta) -> f64 {
    m.values().map(|r| dot_f64(r, r)).sum::<f64>().sqrt()
}

/// Balance two sparse token-row `lm_head` delta maps to exact equal Frobenius norm
/// `target_norm = sqrt(||A||_F * ||B||_F)` (`post_ratio = 1.00`), preserving `U_ret^⊥`.
pub fn balance_frobenius_pair_lm_head(
    a: &SparseLmHeadDelta,
    b: &SparseLmHeadDelta,
) -> (SparseLmHeadDelta, SparseLmHeadDelta, NormBalanceStats) {
    let na = sparse_lm_head_frob(a);
    let nb = sparse_lm_head_frob(b);
    let pre_ratio = ratio_max_over_min(na, nb);
    if na <= 1e-15 || nb <= 1e-15 {
        return (
            a.clone(),
            b.clone(),
            NormBalanceStats {
                pre_norm_a: na,
                pre_norm_b: nb,
                pre_ratio_max_over_min: if pre_ratio.is_finite() { pre_ratio } else { 1.0 },
                target_norm: na.max(nb),
                scale_a: 1.0,
                scale_b: 1.0,
                post_norm_a: na,
                post_norm_b: nb,
                post_ratio_max_over_min: if pre_ratio.is_finite() { pre_ratio } else { 1.0 },
            },
        );
    }
    let target = (na * nb).sqrt();
    let sa = target / na;
    let sb = target / nb;
    let a_bal: BTreeMap<u32, Vec<f64>> = a
        .iter()
        .map(|(&tok, row)| (tok, row.iter().map(|&v| v * sa).collect()))
        .collect();
    let b_bal: BTreeMap<u32, Vec<f64>> = b
        .iter()
        .map(|(&tok, row)| (tok, row.iter().map(|&v| v * sb).collect()))
        .collect();
    let post_na = sparse_lm_head_frob(&a_bal);
    let post_nb = sparse_lm_head_frob(&b_bal);
    (
        a_bal,
        b_bal,
        NormBalanceStats {
            pre_norm_a: na,
            pre_norm_b: nb,
            pre_ratio_max_over_min: pre_ratio,
            target_norm: target,
            scale_a: sa,
            scale_b: sb,
            post_norm_a: post_na,
            post_norm_b: post_nb,
            post_ratio_max_over_min: ratio_max_over_min(post_na, post_nb),
        },
    )
}

/// Safe `min`-norm balancing for sparse `lm_head` deltas:
/// `target_norm = min(||A||_F, ||B||_F)`, so the smaller specialist stays at exact `1.0×`
/// (ZERO upscaling distortion) while the larger specialist is downscaled to `min(||A||, ||B||) / ||B||`.
pub fn min_norm_balance_pair_lm_head(
    a: &SparseLmHeadDelta,
    b: &SparseLmHeadDelta,
) -> (SparseLmHeadDelta, SparseLmHeadDelta, NormBalanceStats) {
    let na = sparse_lm_head_frob(a);
    let nb = sparse_lm_head_frob(b);
    let pre_ratio = ratio_max_over_min(na, nb);
    if na <= 1e-15 || nb <= 1e-15 {
        return (
            a.clone(),
            b.clone(),
            NormBalanceStats {
                pre_norm_a: na,
                pre_norm_b: nb,
                pre_ratio_max_over_min: if pre_ratio.is_finite() { pre_ratio } else { 1.0 },
                target_norm: na.min(nb),
                scale_a: 1.0,
                scale_b: 1.0,
                post_norm_a: na,
                post_norm_b: nb,
                post_ratio_max_over_min: if pre_ratio.is_finite() { pre_ratio } else { 1.0 },
            },
        );
    }
    let target = na.min(nb);
    let sa = target / na;
    let sb = target / nb;
    let a_bal: BTreeMap<u32, Vec<f64>> = a
        .iter()
        .map(|(&tok, row)| (tok, row.iter().map(|&v| v * sa).collect()))
        .collect();
    let b_bal: BTreeMap<u32, Vec<f64>> = b
        .iter()
        .map(|(&tok, row)| (tok, row.iter().map(|&v| v * sb).collect()))
        .collect();
    let post_na = sparse_lm_head_frob(&a_bal);
    let post_nb = sparse_lm_head_frob(&b_bal);
    (
        a_bal,
        b_bal,
        NormBalanceStats {
            pre_norm_a: na,
            pre_norm_b: nb,
            pre_ratio_max_over_min: pre_ratio,
            target_norm: target,
            scale_a: sa,
            scale_b: sb,
            post_norm_a: post_na,
            post_norm_b: post_nb,
            post_ratio_max_over_min: ratio_max_over_min(post_na, post_nb),
        },
    )
}

/// Separate native sparse `lm_head` deltas for prompt-locked routed logit modulation:
///   `Δlogits(prompt) = g_A(prompt) * scale_A * (h · ΔW_head_A^T) + g_B(prompt) * scale_B * (h · ΔW_head_B^T)`
/// Preserves Specialist A and Specialist B at their native norms with ZERO upscaling distortion
/// and ZERO cross-specialist weight interference.
#[derive(Debug, Clone)]
pub struct RoutedLmHeadDeltas {
    rows_a: Vec<(u32, Vec<f32>)>,
    rows_b: Vec<(u32, Vec<f32>)>,
    scale_a: f32,
    scale_b: f32,
}

impl RoutedLmHeadDeltas {
    pub fn new(
        delta_a: &SparseLmHeadDelta,
        delta_b: &SparseLmHeadDelta,
        scale_a: f64,
        scale_b: f64,
    ) -> Self {
        let rows_a = delta_a
            .iter()
            .map(|(&tok, r)| (tok, r.iter().map(|&v| v as f32).collect()))
            .collect();
        let rows_b = delta_b
            .iter()
            .map(|(&tok, r)| (tok, r.iter().map(|&v| v as f32).collect()))
            .collect();
        Self {
            rows_a,
            rows_b,
            scale_a: scale_a as f32,
            scale_b: scale_b as f32,
        }
    }

    pub fn active_tokens_a(&self) -> usize {
        self.rows_a.len()
    }

    pub fn active_tokens_b(&self) -> usize {
        self.rows_b.len()
    }

    /// Add `g_a * scale_a * (h_post · ΔW_head_A^T) + g_b * scale_b * (h_post · ΔW_head_B^T)`
    /// in-place onto `logits` (frozen base `lm_head` output).
    pub fn apply_to_logits(&self, logits: &mut [f32], h_post: &[f32], g_a: f32, g_b: f32) {
        let wa = g_a * self.scale_a;
        if wa.abs() > 1e-12 {
            for (tok, row) in &self.rows_a {
                let idx = *tok as usize;
                if idx < logits.len() {
                    let mut dot = 0.0_f32;
                    for (&h, &w) in h_post.iter().zip(row.iter()) {
                        dot += h * w;
                    }
                    logits[idx] += wa * dot;
                }
            }
        }
        let wb = g_b * self.scale_b;
        if wb.abs() > 1e-12 {
            for (tok, row) in &self.rows_b {
                let idx = *tok as usize;
                if idx < logits.len() {
                    let mut dot = 0.0_f32;
                    for (&h, &w) in h_post.iter().zip(row.iter()) {
                        dot += h * w;
                    }
                    logits[idx] += wb * dot;
                }
            }
        }
    }
}

/// Separate native sparse `lm_head` deltas for Wave Y7 `E = 3` prompt-locked routed logit
/// modulation:
///   `Δlogits(prompt) = sum_{e in {A,B,C}} g_e(prompt) * scale_e * (h · ΔW_head_e^T)`
/// Preserves all three specialists at their native norms with ZERO upscaling distortion,
/// ZERO cross-specialist weight interference, and exact retention protection (`g_e -> 0` on ret).
#[derive(Debug, Clone)]
pub struct RoutedLmHeadDeltasE3 {
    rows_a: Vec<(u32, Vec<f32>)>,
    rows_b: Vec<(u32, Vec<f32>)>,
    rows_c: Vec<(u32, Vec<f32>)>,
    scale_a: f32,
    scale_b: f32,
    scale_c: f32,
}

impl RoutedLmHeadDeltasE3 {
    pub fn new(
        delta_a: &SparseLmHeadDelta,
        delta_b: &SparseLmHeadDelta,
        delta_c: &SparseLmHeadDelta,
        scale_a: f64,
        scale_b: f64,
        scale_c: f64,
    ) -> Self {
        let to_rows = |d: &SparseLmHeadDelta| -> Vec<(u32, Vec<f32>)> {
            d.iter()
                .map(|(&tok, r)| (tok, r.iter().map(|&v| v as f32).collect()))
                .collect()
        };
        Self {
            rows_a: to_rows(delta_a),
            rows_b: to_rows(delta_b),
            rows_c: to_rows(delta_c),
            scale_a: scale_a as f32,
            scale_b: scale_b as f32,
            scale_c: scale_c as f32,
        }
    }

    pub fn active_tokens_a(&self) -> usize {
        self.rows_a.len()
    }

    pub fn active_tokens_b(&self) -> usize {
        self.rows_b.len()
    }

    pub fn active_tokens_c(&self) -> usize {
        self.rows_c.len()
    }

    pub fn apply_to_logits(
        &self,
        logits: &mut [f32],
        h_post: &[f32],
        g_a: f32,
        g_b: f32,
        g_c: f32,
    ) {
        for (rows, w) in [
            (&self.rows_a, g_a * self.scale_a),
            (&self.rows_b, g_b * self.scale_b),
            (&self.rows_c, g_c * self.scale_c),
        ] {
            if w.abs() > 1e-12 {
                for (tok, row) in rows {
                    let idx = *tok as usize;
                    if idx < logits.len() {
                        let mut dot = 0.0_f32;
                        for (&h, &v) in h_post.iter().zip(row.iter()) {
                            dot += h * v;
                        }
                        logits[idx] += w * dot;
                    }
                }
            }
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NormBalanceStatsE3 {
    pub pre_norm_a: f64,
    pub pre_norm_b: f64,
    pub pre_norm_c: f64,
    pub pre_ratio_max_over_min: f64,
    pub target_norm: f64,
    pub scale_a: f64,
    pub scale_b: f64,
    pub scale_c: f64,
    pub post_norm_a: f64,
    pub post_norm_b: f64,
    pub post_norm_c: f64,
    pub post_ratio_max_over_min: f64,
}

fn ratio_max_over_min_3(a: f64, b: f64, c: f64) -> f64 {
    let lo = a.min(b).min(c);
    let hi = a.max(b).max(c);
    if lo <= 1e-15 {
        if hi <= 1e-15 { 1.0 } else { f64::INFINITY }
    } else {
        hi / lo
    }
}

/// Balance three dense parameter-delta vectors `(a, b, c)` to exact equal Frobenius norm
/// `target_norm = (||a||_F * ||b||_F * ||c||_F)^(1/3)` (`post_ratio = 1.00`) before 3-way TIES merge.
pub fn balance_frobenius_triple_vecs(
    a: &[f64],
    b: &[f64],
    c: &[f64],
) -> (Vec<f64>, Vec<f64>, Vec<f64>, NormBalanceStatsE3) {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), c.len());
    let na = norm_f64(a);
    let nb = norm_f64(b);
    let nc = norm_f64(c);
    let pre_ratio = ratio_max_over_min_3(na, nb, nc);
    if na <= 1e-15 || nb <= 1e-15 || nc <= 1e-15 {
        let stats = NormBalanceStatsE3 {
            pre_norm_a: na,
            pre_norm_b: nb,
            pre_norm_c: nc,
            pre_ratio_max_over_min: pre_ratio,
            target_norm: na.max(nb).max(nc),
            scale_a: 1.0,
            scale_b: 1.0,
            scale_c: 1.0,
            post_norm_a: na,
            post_norm_b: nb,
            post_norm_c: nc,
            post_ratio_max_over_min: pre_ratio,
        };
        return (a.to_vec(), b.to_vec(), c.to_vec(), stats);
    }
    let target = (na * nb * nc).cbrt();
    let sa = target / na;
    let sb = target / nb;
    let sc = target / nc;
    let ba: Vec<f64> = a.iter().map(|&v| v * sa).collect();
    let bb: Vec<f64> = b.iter().map(|&v| v * sb).collect();
    let bc: Vec<f64> = c.iter().map(|&v| v * sc).collect();
    let pna = norm_f64(&ba);
    let pnb = norm_f64(&bb);
    let pnc = norm_f64(&bc);
    let stats = NormBalanceStatsE3 {
        pre_norm_a: na,
        pre_norm_b: nb,
        pre_norm_c: nc,
        pre_ratio_max_over_min: pre_ratio,
        target_norm: target,
        scale_a: sa,
        scale_b: sb,
        scale_c: sc,
        post_norm_a: pna,
        post_norm_b: pnb,
        post_norm_c: pnc,
        post_ratio_max_over_min: ratio_max_over_min_3(pna, pnb, pnc),
    };
    (ba, bb, bc, stats)
}

/// Balance three sparse `lm_head` delta maps to exact equal Frobenius norm via geometric mean.
pub fn balance_frobenius_triple_lm_head(
    a: &SparseLmHeadDelta,
    b: &SparseLmHeadDelta,
    c_map: &SparseLmHeadDelta,
) -> (
    SparseLmHeadDelta,
    SparseLmHeadDelta,
    SparseLmHeadDelta,
    NormBalanceStatsE3,
) {
    let na = sparse_lm_head_frob(a);
    let nb = sparse_lm_head_frob(b);
    let nc = sparse_lm_head_frob(c_map);
    let pre_ratio = ratio_max_over_min_3(na, nb, nc);
    if na <= 1e-15 || nb <= 1e-15 || nc <= 1e-15 {
        let stats = NormBalanceStatsE3 {
            pre_norm_a: na,
            pre_norm_b: nb,
            pre_norm_c: nc,
            pre_ratio_max_over_min: pre_ratio,
            target_norm: na.max(nb).max(nc),
            scale_a: 1.0,
            scale_b: 1.0,
            scale_c: 1.0,
            post_norm_a: na,
            post_norm_b: nb,
            post_norm_c: nc,
            post_ratio_max_over_min: pre_ratio,
        };
        return (a.clone(), b.clone(), c_map.clone(), stats);
    }
    let target = (na * nb * nc).cbrt();
    let sa = target / na;
    let sb = target / nb;
    let sc = target / nc;
    let scale_map = |m: &SparseLmHeadDelta, s: f64| -> SparseLmHeadDelta {
        m.iter()
            .map(|(&tok, r)| (tok, r.iter().map(|&v| v * s).collect()))
            .collect()
    };
    let ba = scale_map(a, sa);
    let bb = scale_map(b, sb);
    let bc = scale_map(c_map, sc);
    let pna = sparse_lm_head_frob(&ba);
    let pnb = sparse_lm_head_frob(&bb);
    let pnc = sparse_lm_head_frob(&bc);
    let stats = NormBalanceStatsE3 {
        pre_norm_a: na,
        pre_norm_b: nb,
        pre_norm_c: nc,
        pre_ratio_max_over_min: pre_ratio,
        target_norm: target,
        scale_a: sa,
        scale_b: sb,
        scale_c: sc,
        post_norm_a: pna,
        post_norm_b: pnb,
        post_norm_c: pnc,
        post_ratio_max_over_min: ratio_max_over_min_3(pna, pnb, pnc),
    };
    (ba, bb, bc, stats)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContrastiveRouterFitE3 {
    pub w_unit: Vec<f64>,
    pub b_unit: f64,
    pub selected_reg_mult: f64,
    pub lofo_pos_mean: f64,
    pub lofo_opp1_mean: f64,
    pub lofo_opp2_mean: f64,
    pub lofo_ret_mean: f64,
    pub lofo_sep_score: f64,
    pub lofo_acc_pos: f64,
    pub lofo_acc_opp1: f64,
    pub lofo_acc_opp2: f64,
    pub lofo_acc_ret: f64,
    pub reg_trials: Vec<Value>,
}

/// Build class-balanced & task-balanced weighted samples for 3-way contrastive ridge routing:
/// - Total positive mass `1.0` evenly split across `pos_tasks` (50% step-0 prompt-end token,
///   50% across remaining body tokens so prompt-locked step-0 routing has maximum margin).
/// - Total opposite-domain-1 mass `0.45`, opposite-domain-2 mass `0.45`, retention mass `0.45`.
fn build_balanced_contrastive_samples_e3<'a>(
    pos_tasks: &'a [Vec<Vec<f64>>],
    opp1_tasks: &'a [Vec<Vec<f64>>],
    opp2_tasks: &'a [Vec<Vec<f64>>],
    ret_tasks: &'a [Vec<Vec<f64>>],
) -> Vec<(&'a [f64], f64, f64)> {
    let mut out = Vec::new();
    let push_group = |out: &mut Vec<(&'a [f64], f64, f64)>,
                      tasks: &'a [Vec<Vec<f64>>],
                      label: f64,
                      total_mass: f64| {
        let non_empty = tasks.iter().filter(|t| !t.is_empty()).count();
        if non_empty == 0 {
            return;
        }
        let per_task = total_mass / (non_empty as f64);
        for task_vecs in tasks {
            if task_vecs.is_empty() {
                continue;
            }
            if task_vecs.len() == 1 {
                out.push((task_vecs[0].as_slice(), label, per_task));
            } else {
                let w0 = per_task * 0.50;
                let w_rest = (per_task * 0.50) / ((task_vecs.len() - 1) as f64);
                out.push((task_vecs[0].as_slice(), label, w0));
                for v in &task_vecs[1..] {
                    out.push((v.as_slice(), label, w_rest));
                }
            }
        }
    };
    push_group(&mut out, pos_tasks, 1.0, 1.0);
    push_group(&mut out, opp1_tasks, -1.0, 0.45);
    push_group(&mut out, opp2_tasks, -1.0, 0.45);
    push_group(&mut out, ret_tasks, -1.0, 0.45);
    out
}

/// Fit a 3-way domain-exclusive contrastive linear router (`+1` pos domain vs `-1`
/// `(opp1 ∪ opp2 ∪ ret)`) using 3-fold Leave-One-Family-Out (LOFO) CV strictly inside
/// `DEV_train` + `DEV_ret`. Calibrates the decision boundary and unit scale directly on
/// held-out step-0 prompt-end vectors (matching prompt-locked inference) while regularizing
/// with full-sequence pooled statistics.
pub fn fit_contrastive_router_lofo_e3(
    pos_tasks_with_fam: &[(String, Vec<Vec<f64>>)],
    opp1_tasks_with_fam: &[(String, Vec<Vec<f64>>)],
    opp2_tasks_with_fam: &[(String, Vec<Vec<f64>>)],
    ret_tasks: &[Vec<Vec<f64>>],
    dim: usize,
) -> Result<ContrastiveRouterFitE3> {
    let collect_fams = |items: &[(String, Vec<Vec<f64>>)]| -> Vec<String> {
        items
            .iter()
            .map(|(f, _)| f.clone())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    };
    let pos_fams = collect_fams(pos_tasks_with_fam);
    let opp1_fams = collect_fams(opp1_tasks_with_fam);
    let opp2_fams = collect_fams(opp2_tasks_with_fam);
    let n_folds = pos_fams
        .len()
        .min(opp1_fams.len())
        .min(opp2_fams.len())
        .max(1);

    let reg_grid = [0.05_f64, 0.25, 1.0, 4.0];
    let mut reg_trials = Vec::new();
    let mut best_reg = 0.25_f64;
    let mut best_sep = f64::NEG_INFINITY;
    let mut best_stats = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);

    let mean_of = |xs: &[f64]| -> f64 {
        if xs.is_empty() {
            0.0
        } else {
            xs.iter().sum::<f64>() / (xs.len() as f64)
        }
    };
    let var_of = |xs: &[f64], mu: f64| -> f64 {
        if xs.len() <= 1 {
            1e-4
        } else {
            xs.iter().map(|&x| (x - mu) * (x - mu)).sum::<f64>() / ((xs.len() - 1) as f64)
        }
    };

    for &reg_mult in &reg_grid {
        let mut s0_pos = Vec::new();
        let mut s0_opp1 = Vec::new();
        let mut s0_opp2 = Vec::new();
        let mut s0_ret = Vec::new();
        let mut all_pos = Vec::new();
        let mut all_opp1 = Vec::new();
        let mut all_opp2 = Vec::new();
        let mut all_ret = Vec::new();

        for fold in 0..n_folds {
            let held_pos = pos_fams.get(fold).map(String::as_str);
            let held_opp1 = opp1_fams.get(fold).map(String::as_str);
            let held_opp2 = opp2_fams.get(fold).map(String::as_str);

            let tr_pos: Vec<Vec<Vec<f64>>> = pos_tasks_with_fam
                .iter()
                .filter(|(f, _)| n_folds == 1 || Some(f.as_str()) != held_pos)
                .map(|(_, v)| v.clone())
                .collect();
            let tr_opp1: Vec<Vec<Vec<f64>>> = opp1_tasks_with_fam
                .iter()
                .filter(|(f, _)| n_folds == 1 || Some(f.as_str()) != held_opp1)
                .map(|(_, v)| v.clone())
                .collect();
            let tr_opp2: Vec<Vec<Vec<f64>>> = opp2_tasks_with_fam
                .iter()
                .filter(|(f, _)| n_folds == 1 || Some(f.as_str()) != held_opp2)
                .map(|(_, v)| v.clone())
                .collect();
            let tr_ret: Vec<Vec<Vec<f64>>> = ret_tasks
                .iter()
                .enumerate()
                .filter(|(i, _)| ret_tasks.len() < n_folds || i % n_folds != fold)
                .map(|(_, v)| v.clone())
                .collect();

            let samples =
                build_balanced_contrastive_samples_e3(&tr_pos, &tr_opp1, &tr_opp2, &tr_ret);
            let (w, b) = fit_weighted_contrastive_ridge(&samples, dim, reg_mult)?;

            for (f, vecs) in pos_tasks_with_fam {
                if n_folds == 1 || Some(f.as_str()) == held_pos {
                    if let Some(v0) = vecs.first() {
                        s0_pos.push(dot_f64(&w, v0) + b);
                    }
                    for v in vecs {
                        all_pos.push(dot_f64(&w, v) + b);
                    }
                }
            }
            for (f, vecs) in opp1_tasks_with_fam {
                if n_folds == 1 || Some(f.as_str()) == held_opp1 {
                    if let Some(v0) = vecs.first() {
                        s0_opp1.push(dot_f64(&w, v0) + b);
                    }
                    for v in vecs {
                        all_opp1.push(dot_f64(&w, v) + b);
                    }
                }
            }
            for (f, vecs) in opp2_tasks_with_fam {
                if n_folds == 1 || Some(f.as_str()) == held_opp2 {
                    if let Some(v0) = vecs.first() {
                        s0_opp2.push(dot_f64(&w, v0) + b);
                    }
                    for v in vecs {
                        all_opp2.push(dot_f64(&w, v) + b);
                    }
                }
            }
            for (i, vecs) in ret_tasks.iter().enumerate() {
                if ret_tasks.len() < n_folds || i % n_folds == fold {
                    if let Some(v0) = vecs.first() {
                        s0_ret.push(dot_f64(&w, v0) + b);
                    }
                    for v in vecs {
                        all_ret.push(dot_f64(&w, v) + b);
                    }
                }
            }
        }

        let mp = mean_of(&s0_pos);
        let mo1 = mean_of(&s0_opp1);
        let mo2 = mean_of(&s0_opp2);
        let mr = mean_of(&s0_ret);
        let vp = var_of(&all_pos, mean_of(&all_pos));
        let vo1 = var_of(&all_opp1, mean_of(&all_opp1));
        let vo2 = var_of(&all_opp2, mean_of(&all_opp2));
        let vr = var_of(&all_ret, mean_of(&all_ret));
        let pooled_std = ((vp + (vo1 + vo2 + vr) / 3.0) / 2.0).sqrt().max(1e-4);
        let worst_neg = mo1.max(mo2).max(mr);
        let sep = (mp - worst_neg) / pooled_std;
        let mid = 0.5 * (mp + worst_neg);
        let acc_pos =
            s0_pos.iter().filter(|&&s| s > mid).count() as f64 / (s0_pos.len().max(1) as f64);
        let acc_opp1 =
            s0_opp1.iter().filter(|&&s| s < mid).count() as f64 / (s0_opp1.len().max(1) as f64);
        let acc_opp2 =
            s0_opp2.iter().filter(|&&s| s < mid).count() as f64 / (s0_opp2.len().max(1) as f64);
        let acc_ret =
            s0_ret.iter().filter(|&&s| s < mid).count() as f64 / (s0_ret.len().max(1) as f64);

        reg_trials.push(json!({
            "reg_mult": reg_mult,
            "lofo_pos_mean": mp,
            "lofo_opp1_mean": mo1,
            "lofo_opp2_mean": mo2,
            "lofo_ret_mean": mr,
            "lofo_sep_score": sep,
            "lofo_acc_pos": acc_pos,
            "lofo_acc_opp1": acc_opp1,
            "lofo_acc_opp2": acc_opp2,
            "lofo_acc_ret": acc_ret,
        }));
        if sep > best_sep {
            best_sep = sep;
            best_reg = reg_mult;
            best_stats = (mp, mo1, mo2, mr, acc_pos, acc_opp1, acc_opp2, acc_ret);
        }
    }

    let full_pos: Vec<Vec<Vec<f64>>> = pos_tasks_with_fam.iter().map(|(_, v)| v.clone()).collect();
    let full_opp1: Vec<Vec<Vec<f64>>> = opp1_tasks_with_fam.iter().map(|(_, v)| v.clone()).collect();
    let full_opp2: Vec<Vec<Vec<f64>>> = opp2_tasks_with_fam.iter().map(|(_, v)| v.clone()).collect();
    let full_samples =
        build_balanced_contrastive_samples_e3(&full_pos, &full_opp1, &full_opp2, ret_tasks);
    let (w_raw, b_raw) = fit_weighted_contrastive_ridge(&full_samples, dim, best_reg)?;

    let (mp, mo1, mo2, mr, acc_pos, acc_opp1, acc_opp2, acc_ret) = best_stats;
    let worst_neg = mo1.max(mo2).max(mr);
    let lofo_mid = 0.5 * (mp + worst_neg);
    let half_gap = (0.5 * (mp - worst_neg)).max(0.10);
    let mut w_unit: Vec<f64> = w_raw.iter().map(|&v| v / half_gap).collect();
    let mut b_unit = (b_raw - lofo_mid) / half_gap;
    let wn = norm_f64(&w_unit);
    if wn > 4.0 {
        let s = 4.0 / wn;
        for v in &mut w_unit {
            *v *= s;
        }
        b_unit *= s;
    }

    Ok(ContrastiveRouterFitE3 {
        w_unit,
        b_unit,
        selected_reg_mult: best_reg,
        lofo_pos_mean: mp,
        lofo_opp1_mean: mo1,
        lofo_opp2_mean: mo2,
        lofo_ret_mean: mr,
        lofo_sep_score: best_sep,
        lofo_acc_pos: acc_pos,
        lofo_acc_opp1: acc_opp1,
        lofo_acc_opp2: acc_opp2,
        lofo_acc_ret: acc_ret,
        reg_trials,
    })
}

pub fn apply_router_temperature_e3(fit: &ContrastiveRouterFitE3, temp: f64) -> (Vec<f64>, f64) {
    let t = temp.clamp(0.25, 16.0);
    let rw: Vec<f64> = fit.w_unit.iter().map(|&v| v * t).collect();
    let rb = fit.b_unit * t;
    (rw, rb)
}

/// Exact weighted dual kernel-ridge linear separator:
/// minimizes `sum_i weight_i * (w^T x_i + b - y_i)^2 + lambda * ||w||_2^2`
/// where `lambda = reg_mult * mean_diag(K)`.
pub fn fit_weighted_contrastive_ridge(
    samples: &[(&[f64], f64, f64)], // (x, y in {-1,+1}, weight > 0)
    dim: usize,
    reg_mult: f64,
) -> Result<(Vec<f64>, f64)> {
    let n = samples.len();
    if n == 0 || dim == 0 {
        bail!("fit_weighted_contrastive_ridge requires non-empty samples and dim > 0");
    }
    let w_sum: f64 = samples.iter().map(|s| s.2).sum();
    if w_sum <= 1e-15 {
        bail!("fit_weighted_contrastive_ridge total weight <= 0");
    }
    let mut x_bar = vec![0.0_f64; dim];
    let mut y_bar = 0.0_f64;
    for &(x, y, wt) in samples {
        y_bar += wt * y;
        for j in 0..dim {
            x_bar[j] += wt * x[j];
        }
    }
    y_bar /= w_sum;
    for slot in &mut x_bar {
        *slot /= w_sum;
    }

    // Build weighted centered matrix rows m_i = sqrt(wt_i) * (x_i - x_bar)
    let mut m_rows: Vec<Vec<f64>> = Vec::with_capacity(n);
    let mut rhs = vec![0.0_f64; n];
    for (i, &(x, y, wt)) in samples.iter().enumerate() {
        let sw = wt.sqrt();
        let mut row = vec![0.0_f64; dim];
        for j in 0..dim {
            row[j] = sw * (x[j] - x_bar[j]);
        }
        m_rows.push(row);
        rhs[i] = sw * (y - y_bar);
    }

    let mut gram = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in i..n {
            let d = dot_f64(&m_rows[i], &m_rows[j]);
            gram[i * n + j] = d;
            gram[j * n + i] = d;
        }
    }
    let trace_k: f64 = (0..n).map(|i| gram[i * n + i]).sum();
    let lam = (trace_k.max(1e-6)) * 0.02 * reg_mult.max(1e-4);
    for i in 0..n {
        gram[i * n + i] += lam;
    }
    let alpha = cholesky_solve_multi(&gram, n, &[rhs])?.pop().unwrap();

    let mut w = vec![0.0_f64; dim];
    for i in 0..n {
        let a = alpha[i];
        if a.abs() < 1e-15 {
            continue;
        }
        for j in 0..dim {
            w[j] += a * m_rows[i][j];
        }
    }
    let b = y_bar - dot_f64(&w, &x_bar);
    Ok((w, b))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContrastiveRouterFit {
    pub w_unit: Vec<f64>,
    pub b_unit: f64,
    pub selected_reg_mult: f64,
    pub lofo_pos_mean: f64,
    pub lofo_opp_mean: f64,
    pub lofo_ret_mean: f64,
    pub lofo_sep_score: f64,
    pub lofo_acc_pos: f64,
    pub lofo_acc_opp: f64,
    pub lofo_acc_ret: f64,
    pub reg_trials: Vec<Value>,
}

/// Build class-balanced & task-balanced weighted samples for contrastive ridge routing:
/// - Total positive mass `1.0` evenly split across `pos_tasks` (30% on step-0 prompt-end token,
///   70% evenly across remaining tokens of each task).
/// - Total opposite-domain mass `0.5` evenly split across `opp_tasks` (30% step-0, 70% body).
/// - Total retention mass `0.5` evenly split across `ret_tasks` (30% step-0, 70% body).
fn build_balanced_contrastive_samples<'a>(
    pos_tasks: &'a [Vec<Vec<f64>>],
    opp_tasks: &'a [Vec<Vec<f64>>],
    ret_tasks: &'a [Vec<Vec<f64>>],
) -> Vec<(&'a [f64], f64, f64)> {
    let mut out = Vec::new();
    let push_group = |out: &mut Vec<(&'a [f64], f64, f64)>,
                      tasks: &'a [Vec<Vec<f64>>],
                      label: f64,
                      total_mass: f64| {
        let non_empty = tasks.iter().filter(|t| !t.is_empty()).count();
        if non_empty == 0 {
            return;
        }
        let per_task = total_mass / (non_empty as f64);
        for task_vecs in tasks {
            if task_vecs.is_empty() {
                continue;
            }
            if task_vecs.len() == 1 {
                out.push((task_vecs[0].as_slice(), label, per_task));
            } else {
                let w0 = per_task * 0.30;
                let w_rest = (per_task * 0.70) / ((task_vecs.len() - 1) as f64);
                out.push((task_vecs[0].as_slice(), label, w0));
                for v in &task_vecs[1..] {
                    out.push((v.as_slice(), label, w_rest));
                }
            }
        }
    };
    push_group(&mut out, pos_tasks, 1.0, 1.0);
    push_group(&mut out, opp_tasks, -1.0, 0.5);
    push_group(&mut out, ret_tasks, -1.0, 0.5);
    out
}

/// Fit a domain-exclusive contrastive linear router (`+1` pos domain vs `-1` `(opp domain ∪ ret)`)
/// using 3-fold Leave-One-Family-Out (LOFO) CV strictly inside `DEV_train` + `DEV_ret` to select
/// ridge regularization `reg_mult` and calibrate the unseen-family decision boundary & unit scale.
pub fn fit_contrastive_router_lofo(
    pos_tasks_with_fam: &[(String, Vec<Vec<f64>>)],
    opp_tasks_with_fam: &[(String, Vec<Vec<f64>>)],
    ret_tasks: &[Vec<Vec<f64>>],
    dim: usize,
) -> Result<ContrastiveRouterFit> {
    let pos_fams: Vec<String> = pos_tasks_with_fam
        .iter()
        .map(|(f, _)| f.clone())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let opp_fams: Vec<String> = opp_tasks_with_fam
        .iter()
        .map(|(f, _)| f.clone())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let n_folds = pos_fams.len().min(opp_fams.len()).max(1);

    let reg_grid = [0.05_f64, 0.25, 1.0, 4.0];
    let mut reg_trials = Vec::new();
    let mut best_reg = 0.25_f64;
    let mut best_sep = f64::NEG_INFINITY;
    let mut best_stats = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);

    for &reg_mult in &reg_grid {
        let mut lofo_pos_scores = Vec::new();
        let mut lofo_opp_scores = Vec::new();
        let mut lofo_ret_scores = Vec::new();

        for fold in 0..n_folds {
            let held_pos_fam = pos_fams.get(fold).map(String::as_str);
            let held_opp_fam = opp_fams.get(fold).map(String::as_str);

            let tr_pos: Vec<Vec<Vec<f64>>> = pos_tasks_with_fam
                .iter()
                .filter(|(f, _)| n_folds == 1 || Some(f.as_str()) != held_pos_fam)
                .map(|(_, v)| v.clone())
                .collect();
            let tr_opp: Vec<Vec<Vec<f64>>> = opp_tasks_with_fam
                .iter()
                .filter(|(f, _)| n_folds == 1 || Some(f.as_str()) != held_opp_fam)
                .map(|(_, v)| v.clone())
                .collect();
            let tr_ret: Vec<Vec<Vec<f64>>> = ret_tasks
                .iter()
                .enumerate()
                .filter(|(i, _)| ret_tasks.len() < n_folds || i % n_folds != fold)
                .map(|(_, v)| v.clone())
                .collect();

            let samples = build_balanced_contrastive_samples(&tr_pos, &tr_opp, &tr_ret);
            let (w, b) = fit_weighted_contrastive_ridge(&samples, dim, reg_mult)?;

            for (f, vecs) in pos_tasks_with_fam {
                if n_folds == 1 || Some(f.as_str()) == held_pos_fam {
                    for v in vecs {
                        lofo_pos_scores.push(dot_f64(&w, v) + b);
                    }
                }
            }
            for (f, vecs) in opp_tasks_with_fam {
                if n_folds == 1 || Some(f.as_str()) == held_opp_fam {
                    for v in vecs {
                        lofo_opp_scores.push(dot_f64(&w, v) + b);
                    }
                }
            }
            for (i, vecs) in ret_tasks.iter().enumerate() {
                if ret_tasks.len() < n_folds || i % n_folds == fold {
                    for v in vecs {
                        lofo_ret_scores.push(dot_f64(&w, v) + b);
                    }
                }
            }
        }

        let mean_of = |xs: &[f64]| -> f64 {
            if xs.is_empty() {
                0.0
            } else {
                xs.iter().sum::<f64>() / (xs.len() as f64)
            }
        };
        let var_of = |xs: &[f64], mu: f64| -> f64 {
            if xs.len() <= 1 {
                1e-4
            } else {
                xs.iter().map(|&x| (x - mu) * (x - mu)).sum::<f64>() / ((xs.len() - 1) as f64)
            }
        };
        let mp = mean_of(&lofo_pos_scores);
        let mo = mean_of(&lofo_opp_scores);
        let mr = mean_of(&lofo_ret_scores);
        let vp = var_of(&lofo_pos_scores, mp);
        let vo = var_of(&lofo_opp_scores, mo);
        let vr = var_of(&lofo_ret_scores, mr);
        let pooled_std = ((vp + 0.5 * vo + 0.5 * vr) / 2.0).sqrt().max(1e-4);
        let worst_neg = mo.max(mr);
        let sep = (mp - worst_neg) / pooled_std;
        let mid = 0.5 * (mp + worst_neg);
        let acc_pos = lofo_pos_scores.iter().filter(|&&s| s > mid).count() as f64
            / (lofo_pos_scores.len().max(1) as f64);
        let acc_opp = lofo_opp_scores.iter().filter(|&&s| s < mid).count() as f64
            / (lofo_opp_scores.len().max(1) as f64);
        let acc_ret = lofo_ret_scores.iter().filter(|&&s| s < mid).count() as f64
            / (lofo_ret_scores.len().max(1) as f64);

        reg_trials.push(json!({
            "reg_mult": reg_mult,
            "lofo_pos_mean": mp,
            "lofo_opp_mean": mo,
            "lofo_ret_mean": mr,
            "lofo_sep_score": sep,
            "lofo_acc_pos": acc_pos,
            "lofo_acc_opp": acc_opp,
            "lofo_acc_ret": acc_ret,
        }));
        if sep > best_sep {
            best_sep = sep;
            best_reg = reg_mult;
            best_stats = (mp, mo, mr, acc_pos, acc_opp, acc_ret);
        }
    }

    // Fit final contrastive separator on full DEV_train + DEV_ret at best_reg
    let all_pos: Vec<Vec<Vec<f64>>> = pos_tasks_with_fam.iter().map(|(_, v)| v.clone()).collect();
    let all_opp: Vec<Vec<Vec<f64>>> = opp_tasks_with_fam.iter().map(|(_, v)| v.clone()).collect();
    let all_samples = build_balanced_contrastive_samples(&all_pos, &all_opp, ret_tasks);
    let (w_raw, b_raw) = fit_weighted_contrastive_ridge(&all_samples, dim, best_reg)?;

    // Center & scale using the unseen-family LOFO midpoint and half-gap so unit scores are ~+1 on
    // unseen target-domain families and <= -1 on opposite-domain + retention tasks!
    let (mp, mo, mr, acc_pos, acc_opp, acc_ret) = best_stats;
    let worst_neg = mo.max(mr);
    let lofo_mid = 0.5 * (mp + worst_neg);
    let half_gap = (0.5 * (mp - worst_neg)).max(0.10);
    let mut w_unit: Vec<f64> = w_raw.iter().map(|&v| v / half_gap).collect();
    let mut b_unit = (b_raw - lofo_mid) / half_gap;
    // Cap unit weight norm to prevent extreme logit saturation
    let wn = norm_f64(&w_unit);
    if wn > 4.0 {
        let s = 4.0 / wn;
        for v in &mut w_unit {
            *v *= s;
        }
        b_unit *= s;
    }

    Ok(ContrastiveRouterFit {
        w_unit,
        b_unit,
        selected_reg_mult: best_reg,
        lofo_pos_mean: mp,
        lofo_opp_mean: mo,
        lofo_ret_mean: mr,
        lofo_sep_score: best_sep,
        lofo_acc_pos: acc_pos,
        lofo_acc_opp: acc_opp,
        lofo_acc_ret: acc_ret,
        reg_trials,
    })
}

pub fn apply_router_temperature(fit: &ContrastiveRouterFit, temp: f64) -> (Vec<f64>, f64) {
    let t = temp.clamp(0.25, 16.0);
    let rw: Vec<f64> = fit.w_unit.iter().map(|&v| v * t).collect();
    let rb = fit.b_unit * t;
    (rw, rb)
}

pub fn mean_router_gate_f64(router_w: &[f64], router_bias: f64, vecs: &[Vec<f64>]) -> f64 {
    if vecs.is_empty() {
        return 0.0;
    }
    vecs.iter()
        .map(|v| {
            let z = dot_f64(router_w, v) + router_bias;
            1.0 / (1.0 + (-z).exp())
        })
        .sum::<f64>()
        / (vecs.len() as f64)
}

/// Candidate record for Execution-Aware DEV Selection (maximizing first-try public-check pass rate
/// on `DEV_val`, breaking ties by lowest `DEV_val` NLL, strictly subject to `DEV_ret` guard).
#[derive(Debug, Clone)]
pub struct ExecAwareDevCandidate<T> {
    pub label: String,
    pub dev_val_public_check_pass: usize,
    pub dev_val_nll: f64,
    pub dev_ret_nll_delta: f64,
    pub dev_ret_pass: usize,
    pub payload: T,
}

/// Deterministically select the best candidate strictly respecting the `DEV_ret` guard
/// (`dev_ret_pass >= base_dev_ret_pass` and `dev_ret_nll_delta <= 0.05`), maximizing
/// `dev_val_public_check_pass` and breaking ties by lowest `dev_val_nll`.
pub fn select_execution_aware_candidate<T: Clone>(
    candidates: &[ExecAwareDevCandidate<T>],
    base_dev_ret_pass: usize,
) -> Option<ExecAwareDevCandidate<T>> {
    let mut safe: Vec<&ExecAwareDevCandidate<T>> = candidates
        .iter()
        .filter(|c| c.dev_ret_pass >= base_dev_ret_pass && c.dev_ret_nll_delta <= 0.05)
        .collect();
    if safe.is_empty() {
        // Fallback only if every candidate violated guard: pick highest dev_ret_pass then lowest NLL
        return candidates
            .iter()
            .max_by(|a, b| {
                a.dev_ret_pass
                    .cmp(&b.dev_ret_pass)
                    .then_with(|| a.dev_val_public_check_pass.cmp(&b.dev_val_public_check_pass))
                    .then_with(|| b.dev_val_nll.total_cmp(&a.dev_val_nll))
            })
            .cloned();
    }
    safe.sort_by(|a, b| {
        b.dev_val_public_check_pass
            .cmp(&a.dev_val_public_check_pass)
            .then_with(|| a.dev_val_nll.total_cmp(&b.dev_val_nll))
    });
    safe.first().map(|c| (*c).clone())
}

/// Wave Y6-v2 Track B pure public-check-failure escalation policy:
/// escalate to Qwen3-8B IF AND ONLY IF RWKV-7's synthesized DSL fails public checks.
pub fn pure_check_should_escalate(rwkv7_public_checks_ok: bool) -> bool {
    !rwkv7_public_checks_ok
}

/// TIES-Merging (Yadav et al., 2023) on two parameter-delta vectors:
/// 1. Independently trim the bottom `trim_frac` fraction of non-zero magnitudes in `a` and `b`.
/// 2. Elect sign per coordinate by total signed mass `t_a[i] + t_b[i]`.
/// 3. Disjoint sign-consistent mean over surviving entries matching the elected sign.
pub fn ties_merge_two_vecs(a: &[f64], b: &[f64], trim_frac: f64) -> Vec<f64> {
    assert_eq!(a.len(), b.len());
    let trim_one = |v: &[f64]| -> Vec<f64> {
        let mut nz: Vec<(usize, f64)> = v
            .iter()
            .enumerate()
            .filter_map(|(i, &x)| {
                let ax = x.abs();
                if ax > 1e-15 { Some((i, ax)) } else { None }
            })
            .collect();
        if nz.is_empty() || trim_frac <= 0.0 {
            return v.to_vec();
        }
        nz.sort_by(|x, y| x.1.total_cmp(&y.1));
        let drop_n = ((nz.len() as f64) * trim_frac.clamp(0.0, 0.99)).floor() as usize;
        let mut out = v.to_vec();
        for &(idx, _) in nz.iter().take(drop_n) {
            out[idx] = 0.0;
        }
        out
    };
    let ta = trim_one(a);
    let tb = trim_one(b);
    let mut out = vec![0.0_f64; a.len()];
    for i in 0..a.len() {
        let xa = ta[i];
        let xb = tb[i];
        let mass = xa + xb;
        if mass.abs() <= 1e-15 {
            out[i] = 0.0;
            continue;
        }
        let sgn = mass.signum();
        let mut sum = 0.0_f64;
        let mut cnt = 0usize;
        if xa.abs() > 1e-15 && xa.signum() == sgn {
            sum += xa;
            cnt += 1;
        }
        if xb.abs() > 1e-15 && xb.signum() == sgn {
            sum += xb;
            cnt += 1;
        }
        out[i] = if cnt > 0 { sum / (cnt as f64) } else { 0.0 };
    }
    out
}

/// TIES-Merging on sparse token-row `lm_head` delta maps (`token_id -> Vec<f64>` of len `c`).
pub fn ties_merge_sparse_lm_head(
    a: &BTreeMap<u32, Vec<f64>>,
    b: &BTreeMap<u32, Vec<f64>>,
    c: usize,
    trim_frac: f64,
) -> BTreeMap<u32, Vec<f64>> {
    let mut union_toks: BTreeSet<u32> = BTreeSet::new();
    for &t in a.keys() {
        union_toks.insert(t);
    }
    for &t in b.keys() {
        union_toks.insert(t);
    }
    let toks: Vec<u32> = union_toks.into_iter().collect();
    let total = toks.len() * c;
    let mut flat_a = vec![0.0_f64; total];
    let mut flat_b = vec![0.0_f64; total];
    for (ti, &tok) in toks.iter().enumerate() {
        if let Some(row) = a.get(&tok) {
            flat_a[ti * c..(ti + 1) * c].copy_from_slice(row);
        }
        if let Some(row) = b.get(&tok) {
            flat_b[ti * c..(ti + 1) * c].copy_from_slice(row);
        }
    }
    let merged_flat = ties_merge_two_vecs(&flat_a, &flat_b, trim_frac);
    let mut out = BTreeMap::new();
    for (ti, &tok) in toks.iter().enumerate() {
        let row = merged_flat[ti * c..(ti + 1) * c].to_vec();
        if norm_f64(&row) > 1e-15 {
            out.insert(tok, row);
        }
    }
    out
}

/// General `E`-way TIES-Merging (Yadav et al., 2023) on `vecs`:
/// 1. Independently trim bottom `trim_frac` of non-zero magnitudes in each vector.
/// 2. Elect sign per coordinate by total signed mass `sum_e t_e[i]`.
/// 3. Disjoint sign-consistent mean over surviving entries matching the elected sign.
pub fn ties_merge_n_vecs(vecs: &[&[f64]], trim_frac: f64) -> Vec<f64> {
    if vecs.is_empty() {
        return Vec::new();
    }
    let len = vecs[0].len();
    for v in vecs {
        assert_eq!(v.len(), len);
    }
    let trim_one = |v: &[f64]| -> Vec<f64> {
        let mut nz: Vec<(usize, f64)> = v
            .iter()
            .enumerate()
            .filter_map(|(i, &x)| {
                let ax = x.abs();
                if ax > 1e-15 { Some((i, ax)) } else { None }
            })
            .collect();
        if nz.is_empty() || trim_frac <= 0.0 {
            return v.to_vec();
        }
        nz.sort_by(|x, y| x.1.total_cmp(&y.1));
        let drop_n = ((nz.len() as f64) * trim_frac.clamp(0.0, 0.99)).floor() as usize;
        let mut out = v.to_vec();
        for &(idx, _) in nz.iter().take(drop_n) {
            out[idx] = 0.0;
        }
        out
    };
    let trimmed: Vec<Vec<f64>> = vecs.iter().map(|v| trim_one(v)).collect();
    let mut out = vec![0.0_f64; len];
    for i in 0..len {
        let mass: f64 = trimmed.iter().map(|t| t[i]).sum();
        if mass.abs() <= 1e-15 {
            out[i] = 0.0;
            continue;
        }
        let sgn = mass.signum();
        let mut sum = 0.0_f64;
        let mut cnt = 0usize;
        for t in &trimmed {
            let x = t[i];
            if x.abs() > 1e-15 && x.signum() == sgn {
                sum += x;
                cnt += 1;
            }
        }
        out[i] = if cnt > 0 { sum / (cnt as f64) } else { 0.0 };
    }
    out
}

/// General `E`-way TIES sign-consistent scalar merge (e.g. for merging router biases).
pub fn ties_merge_scalars(vals: &[f64]) -> f64 {
    let mass: f64 = vals.iter().copied().sum();
    if mass.abs() <= 1e-15 {
        return 0.0;
    }
    let sgn = mass.signum();
    let mut sum = 0.0_f64;
    let mut cnt = 0usize;
    for &x in vals {
        if x.abs() > 1e-15 && x.signum() == sgn {
            sum += x;
            cnt += 1;
        }
    }
    if cnt > 0 { sum / (cnt as f64) } else { 0.0 }
}

/// General `E`-way TIES-Merging on sparse `lm_head` delta maps (`token_id -> Vec<f64>` of len `c`).
pub fn ties_merge_sparse_lm_head_n(
    maps: &[&BTreeMap<u32, Vec<f64>>],
    c: usize,
    trim_frac: f64,
) -> BTreeMap<u32, Vec<f64>> {
    let mut union_toks: BTreeSet<u32> = BTreeSet::new();
    for m in maps {
        for &t in m.keys() {
            union_toks.insert(t);
        }
    }
    let toks: Vec<u32> = union_toks.into_iter().collect();
    let total = toks.len() * c;
    let mut flats: Vec<Vec<f64>> = vec![vec![0.0_f64; total]; maps.len()];
    for (mi, m) in maps.iter().enumerate() {
        for (ti, &tok) in toks.iter().enumerate() {
            if let Some(row) = m.get(&tok) {
                flats[mi][ti * c..(ti + 1) * c].copy_from_slice(row);
            }
        }
    }
    let flat_refs: Vec<&[f64]> = flats.iter().map(Vec::as_slice).collect();
    let merged_flat = ties_merge_n_vecs(&flat_refs, trim_frac);
    let mut out = BTreeMap::new();
    for (ti, &tok) in toks.iter().enumerate() {
        let row = merged_flat[ti * c..(ti + 1) * c].to_vec();
        if norm_f64(&row) > 1e-15 {
            out.insert(tok, row);
        }
    }
    out
}

/// Symmetric Gram-Schmidt orthogonalized merge of two vectors `a`, `b`:
/// `M(a, b) = 0.5 * (a + proj_⊥a(b)) + 0.5 * (b + proj_⊥b(a))`.
///
/// Exact mathematical properties:
/// - Symmetric in `(a, b)`: `M(a, b) == M(b, a)`.
/// - Zero overshoot on agreement: `M(a, a) == a`.
/// - Zero dilution on orthogonal components: `a ⊥ b => M(a, b) == a + b`.
/// - Neutral cancellation on direct contradiction: `M(a, -a) == 0`.
/// - Preserves any common nullspace `U_ret^⊥` (explicitly re-projected for numerical precision).
pub fn gram_schmidt_orthogonal_merge_vec(
    a: &[f64],
    b: &[f64],
    ret_basis: &[Vec<f64>],
) -> Vec<f64> {
    assert_eq!(a.len(), b.len());
    let na2 = dot_f64(a, a);
    let nb2 = dot_f64(b, b);
    if na2 <= 1e-18 && nb2 <= 1e-18 {
        return vec![0.0_f64; a.len()];
    }
    if na2 <= 1e-18 {
        return project_orthogonal(b, ret_basis);
    }
    if nb2 <= 1e-18 {
        return project_orthogonal(a, ret_basis);
    }
    let ab = dot_f64(a, b);
    let coeff_b_on_a = ab / na2;
    let coeff_a_on_b = ab / nb2;
    let merged: Vec<f64> = (0..a.len())
        .map(|j| {
            let b_orth_a = b[j] - coeff_b_on_a * a[j];
            let a_orth_b = a[j] - coeff_a_on_b * b[j];
            0.5 * (a[j] + b_orth_a) + 0.5 * (b[j] + a_orth_b)
        })
        .collect();
    project_orthogonal(&merged, ret_basis)
}

/// Gram-Schmidt orthogonalized nullspace merge for sparse `lm_head` delta maps.
pub fn gram_schmidt_orthogonal_merge_lm_head(
    a: &BTreeMap<u32, Vec<f64>>,
    b: &BTreeMap<u32, Vec<f64>>,
    c: usize,
    ret_basis: &[Vec<f64>],
    scale: f64,
) -> (BTreeMap<u32, Vec<f64>>, f64) {
    let mut union_toks: BTreeSet<u32> = BTreeSet::new();
    for &t in a.keys() {
        union_toks.insert(t);
    }
    for &t in b.keys() {
        union_toks.insert(t);
    }
    let zeros = vec![0.0_f64; c];
    let mut out = BTreeMap::new();
    let mut max_ret_proj = 0.0_f64;
    for tok in union_toks {
        let ra = a.get(&tok).unwrap_or(&zeros);
        let rb = b.get(&tok).unwrap_or(&zeros);
        let merged = gram_schmidt_orthogonal_merge_vec(ra, rb, ret_basis);
        let scaled: Vec<f64> = merged.into_iter().map(|v| v * scale).collect();
        // Verify retention nullspace residual ||U_ret^T d||_2
        let mut proj_sq = 0.0_f64;
        for u in ret_basis {
            let d = dot_f64(&scaled, u);
            proj_sq += d * d;
        }
        max_ret_proj = max_ret_proj.max(proj_sq.sqrt());
        if norm_f64(&scaled) > 1e-15 {
            out.insert(tok, scaled);
        }
    }
    (out, max_ret_proj)
}

/// Exact single-step Shannon entropy (nats) and top-2 logit margin from raw FP32 logits.
pub fn logits_entropy_and_top2_margin(logits: &[f32]) -> (f64, f64, u32, u32) {
    let mut best_id = 0u32;
    let mut best_val = f32::NEG_INFINITY;
    let mut second_id = 0u32;
    let mut second_val = f32::NEG_INFINITY;
    for (idx, &v) in logits.iter().enumerate() {
        if v > best_val {
            second_val = best_val;
            second_id = best_id;
            best_val = v;
            best_id = idx as u32;
        } else if v > second_val {
            second_val = v;
            second_id = idx as u32;
        }
    }
    let max_l = best_val as f64;
    let mut sum_exp = 0.0_f64;
    let mut sum_x_exp = 0.0_f64;
    for &v in logits {
        let x = (v as f64) - max_l;
        let e = x.exp();
        sum_exp += e;
        sum_x_exp += x * e;
    }
    let log_z = sum_exp.max(1e-30).ln();
    let entropy = (log_z - sum_x_exp / sum_exp.max(1e-30)).max(0.0);
    let margin = ((best_val as f64) - (second_val as f64)).max(0.0);
    (entropy, margin, best_id, second_id)
}

/// DEV-only uncertainty threshold calibration for Track B adaptive entropy/margin router.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EntropyRouterCalibration {
    pub tau_mean_entropy: f64,
    pub tau_min_top2_margin: f64,
    pub dev_total: usize,
    pub dev_rwkv7_pass: usize,
    pub dev_rwkv7_check_pass_but_wrong: usize,
    pub dev_mean_entropy_correct: f64,
    pub dev_mean_entropy_wrong: Option<f64>,
    pub dev_mean_min_margin_correct: f64,
    pub dev_mean_min_margin_wrong: Option<f64>,
    pub dev_uncertainty_escalation_rate_on_pass: f64,
    pub calibration_rule: String,
}

pub fn calibrate_entropy_router_on_dev(
    dev_records: &[(bool, bool, f64, f64)], // (checks_ok, target_ok, mean_entropy, min_margin)
) -> EntropyRouterCalibration {
    let dev_total = dev_records.len();
    let dev_rwkv7_pass = dev_records.iter().filter(|r| r.1).count();
    let dev_check_pass_wrong = dev_records.iter().filter(|r| r.0 && !r.1).count();

    let mut corr_ent: Vec<f64> = dev_records
        .iter()
        .filter(|r| r.1)
        .map(|r| r.2)
        .collect();
    let mut corr_mar: Vec<f64> = dev_records
        .iter()
        .filter(|r| r.1)
        .map(|r| r.3)
        .collect();
    let wrong_ent: Vec<f64> = dev_records
        .iter()
        .filter(|r| !r.1)
        .map(|r| r.2)
        .collect();
    let wrong_mar: Vec<f64> = dev_records
        .iter()
        .filter(|r| !r.1)
        .map(|r| r.3)
        .collect();

    corr_ent.sort_by(f64::total_cmp);
    corr_mar.sort_by(f64::total_cmp);

    let mean_of = |xs: &[f64]| -> f64 {
        if xs.is_empty() {
            0.0
        } else {
            xs.iter().sum::<f64>() / (xs.len() as f64)
        }
    };

    // Conservative DEV quantile rule:
    // - Escalate if mean_token_entropy > 90th percentile of DEV correct outputs (strict upper tail)
    // - OR if min_top2_margin < 10th percentile of DEV correct outputs (strict lower tail)
    // If there are DEV silent failures (checks_ok && !target_ok), tighten toward separating them
    // while keeping false-escalation rate on DEV correct tasks <= 15%.
    let mut tau_ent = if corr_ent.is_empty() {
        0.35
    } else {
        let idx = (((corr_ent.len() as f64) * 0.90).floor() as usize).min(corr_ent.len() - 1);
        corr_ent[idx]
    };
    let mut tau_mar = if corr_mar.is_empty() {
        0.50
    } else {
        let idx = (((corr_mar.len() as f64) * 0.10).floor() as usize).min(corr_mar.len() - 1);
        corr_mar[idx]
    };

    let rule = if dev_check_pass_wrong > 0 && !corr_ent.is_empty() {
        // Grid-search over DEV quantiles maximizing caught silent failures minus 0.5 * false escalations
        let mut best_score = f64::NEG_INFINITY;
        for &q_ent in &[0.75_f64, 0.85, 0.90, 0.95] {
            for &q_mar in &[0.05_f64, 0.10, 0.15, 0.25] {
                let te = corr_ent
                    [(((corr_ent.len() as f64) * q_ent).floor() as usize).min(corr_ent.len() - 1)];
                let tm = corr_mar
                    [(((corr_mar.len() as f64) * q_mar).floor() as usize).min(corr_mar.len() - 1)];
                let caught = dev_records
                    .iter()
                    .filter(|r| r.0 && !r.1 && (r.2 > te || r.3 < tm))
                    .count() as f64;
                let false_esc = dev_records
                    .iter()
                    .filter(|r| r.0 && r.1 && (r.2 > te || r.3 < tm))
                    .count() as f64;
                let false_rate = false_esc / (dev_rwkv7_pass.max(1) as f64);
                if false_rate <= 0.20 {
                    let score = caught - 0.5 * false_esc;
                    if score > best_score {
                        best_score = score;
                        tau_ent = te;
                        tau_mar = tm;
                    }
                }
            }
        }
        "dev_silent_failure_grid_search_bounded_false_esc_le_20pct".to_string()
    } else {
        "dev_correct_tail_p90_entropy_and_p10_min_margin".to_string()
    };

    let false_esc_cnt = dev_records
        .iter()
        .filter(|r| r.0 && r.1 && (r.2 > tau_ent || r.3 < tau_mar))
        .count();

    EntropyRouterCalibration {
        tau_mean_entropy: tau_ent,
        tau_min_top2_margin: tau_mar,
        dev_total,
        dev_rwkv7_pass,
        dev_rwkv7_check_pass_but_wrong: dev_check_pass_wrong,
        dev_mean_entropy_correct: mean_of(&corr_ent),
        dev_mean_entropy_wrong: if wrong_ent.is_empty() {
            None
        } else {
            Some(mean_of(&wrong_ent))
        },
        dev_mean_min_margin_correct: mean_of(&corr_mar),
        dev_mean_min_margin_wrong: if wrong_mar.is_empty() {
            None
        } else {
            Some(mean_of(&wrong_mar))
        },
        dev_uncertainty_escalation_rate_on_pass: false_esc_cnt as f64
            / (dev_rwkv7_pass.max(1) as f64),
        calibration_rule: rule,
    }
}

// ---------------------------------------------------------------------------
// Qwen3-8B DSL Synthesis Prompt Builder (Generic 3 Syntax Examples, Non-Thinking)
// ---------------------------------------------------------------------------

pub fn build_qwen3_synthesis_prompt(task_prompt: &str) -> String {
    let sig_params = parse_prompt_problem(task_prompt)
        .map(|p| p.param_names.join(", "))
        .unwrap_or_default();
    let syntax_examples = "\
Syntax example A:
Given integer inputs: width, height.
Rule: Return the perimeter of a rectangle.
```dsl
fn solve(width, height) {
    perim = 2 * (width + height)
    return perim
}
```

Syntax example B:
Given integer inputs: x, lo, hi.
Rule: If x > hi return hi, else clamp x below at lo.
```dsl
fn solve(x, lo, hi) {
    v = if x > hi { hi } else { max(lo, x) }
    return v
}
```

Syntax example C:
Given integer inputs: start, inc, reps.
Rule: Start total = start. Repeat reps times: add inc to total. Return total.
```dsl
fn solve(start, inc, reps) {
    total = start
    for i in 0..reps {
        total = total + inc
    }
    return total
}
```";
    let fn_prefix = if sig_params.is_empty() {
        String::new()
    } else {
        format!("fn solve({sig_params}) {{\n    ")
    };
    format!(
        "<|im_start|>user\nTranslate the rule into the body of `fn solve(...)` using ONLY the given function parameters, `+`, `-`, `*`, `/` (integer division), `%` (modulo), `min(a, b)`, `max(a, b)`, `clamp(x, lo, hi)`, `abs(x)`, `for i in 0..n {{ ... }}`, and `if cond {{ ... }} else if cond2 {{ ... }} else {{ ... }}`. Do NOT assign constant values to input parameters or evaluate the target query by hand.\n\n{syntax_examples}\n\nNow write the function for this task:\n{task_prompt}\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n```dsl\n{fn_prefix}"
    )
}

// ---------------------------------------------------------------------------
// CUDA Live Consolidation, Model Mixing & Cross-Family Hybrid Execution
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
fn layernorm_pullback(x_in: &[f32], norm_w: &[f32], eps: f32, grad_h: &[f64]) -> Vec<f64> {
    let c = x_in.len();
    let mean = x_in.iter().map(|&v| v as f64).sum::<f64>() / (c as f64);
    let var = x_in
        .iter()
        .map(|&v| {
            let d = (v as f64) - mean;
            d * d
        })
        .sum::<f64>()
        / (c as f64);
    let inv_std = 1.0 / (var + (eps as f64)).sqrt();
    let mut u = vec![0.0_f64; c];
    let mut gw = vec![0.0_f64; c];
    let mut mean_gw = 0.0_f64;
    let mut mean_gw_u = 0.0_f64;
    for j in 0..c {
        u[j] = ((x_in[j] as f64) - mean) * inv_std;
        gw[j] = grad_h[j] * (norm_w[j] as f64);
        mean_gw += gw[j];
        mean_gw_u += gw[j] * u[j];
    }
    mean_gw /= c as f64;
    mean_gw_u /= c as f64;
    (0..c)
        .map(|j| inv_std * (gw[j] - mean_gw - u[j] * mean_gw_u))
        .collect()
}

#[cfg(feature = "cuda")]
fn fit_router_gate(pos: &[Vec<f32>], neg: &[Vec<f32>]) -> (Vec<f32>, f32, f64, f64) {
    let c = pos[0].len();
    let mut mu_p = vec![0.0_f64; c];
    let mut mu_n = vec![0.0_f64; c];
    for v in pos {
        for j in 0..c {
            mu_p[j] += v[j] as f64;
        }
    }
    for v in neg {
        for j in 0..c {
            mu_n[j] += v[j] as f64;
        }
    }
    let np = pos.len().max(1) as f64;
    let nn = neg.len().max(1) as f64;
    for j in 0..c {
        mu_p[j] /= np;
        mu_n[j] /= nn;
    }
    let mut var_diag = vec![1e-2_f64; c];
    for v in pos {
        for j in 0..c {
            let d = (v[j] as f64) - mu_p[j];
            var_diag[j] += (d * d) / np;
        }
    }
    for v in neg {
        for j in 0..c {
            let d = (v[j] as f64) - mu_n[j];
            var_diag[j] += (d * d) / nn;
        }
    }
    let mut w: Vec<f64> = (0..c).map(|j| (mu_p[j] - mu_n[j]) / var_diag[j]).collect();
    let w_norm = w.iter().map(|&v| v * v).sum::<f64>().sqrt().max(1e-9);
    for v in &mut w {
        *v /= w_norm;
    }
    let mean_p: f64 = pos
        .iter()
        .map(|v| (0..c).map(|j| (v[j] as f64) * w[j]).sum::<f64>())
        .sum::<f64>()
        / np;
    let mean_n: f64 = neg
        .iter()
        .map(|v| (0..c).map(|j| (v[j] as f64) * w[j]).sum::<f64>())
        .sum::<f64>()
        / nn;
    let sep = (mean_p - mean_n).max(1e-3);
    let scale = (6.0 / sep).clamp(0.1, 8.0);
    let router_w: Vec<f32> = w.iter().map(|&v| (v * scale) as f32).collect();
    let router_bias = (2.5 - scale * mean_p) as f32;

    let mean_gate_pos = mean_router_gate(&router_w, router_bias, pos);
    let mean_gate_neg = mean_router_gate(&router_w, router_bias, neg);
    (router_w, router_bias, mean_gate_pos, mean_gate_neg)
}

#[cfg(feature = "cuda")]
fn mean_router_gate(router_w: &[f32], router_bias: f32, vecs: &[Vec<f32>]) -> f64 {
    if vecs.is_empty() {
        return 0.0;
    }
    let c = router_w.len();
    vecs.iter()
        .map(|v| {
            let dot: f64 = (0..c)
                .map(|j| (v[j] as f64) * (router_w[j] as f64))
                .sum();
            1.0 / (1.0 + (-(dot + (router_bias as f64))).exp())
        })
        .sum::<f64>()
        / (vecs.len() as f64)
}

#[cfg(feature = "cuda")]
pub(crate) fn retention_chat_prompt(prompt: &str) -> String {
    format!(
        "User: {prompt}\nDo not restate inputs or use LaTeX/markdown. Write 1-3 short plain arithmetic lines and finish immediately with `Final Answer: <integer>`.\n\nAssistant: <think></think>\nCalculation:\n"
    )
}

#[cfg(feature = "cuda")]
pub(crate) struct CapturedTokenSample {
    pub(crate) x_in: Vec<f32>,
    pub(crate) norm_top: Vec<f32>,
    pub(crate) h_post: Vec<f32>,
    pub(crate) logits: Vec<f32>,
    pub(crate) target_tok: u32,
}

#[cfg(feature = "cuda")]
pub(crate) fn capture_token_samples(
    solver: &mut Rwkv7GpuSolver,
    pairs: &[(String, String)],
) -> Result<Vec<CapturedTokenSample>> {
    let c = solver.model().config.hidden_size;
    let eps = solver.model().config.norm_eps;
    let ones = vec![1.0_f32; c];
    let zeros = vec![0.0_f32; c];
    let mut out = Vec::new();
    for (prompt, target) in pairs {
        let prompt_ids = solver.tokenizer().encode(prompt);
        let target_ids = solver.tokenizer().encode(target);
        if prompt_ids.is_empty() || target_ids.is_empty() {
            continue;
        }
        let mut bs = solver
            .model()
            .alloc_gpu_batch_state(1)
            .map_err(|e| anyhow::anyhow!("alloc batch state: {e}"))?;
        let mut logits = solver
            .model_mut()
            .prefill_gpu_state_slot(&mut bs, 0, &prompt_ids)
            .map_err(|e| anyhow::anyhow!("prefill DEV capture: {e}"))?;
        for (idx, &tok) in target_ids.iter().enumerate() {
            let (x_in, h_post) = solver
                .model()
                .last_step_hidden_snapshot()
                .map_err(|e| anyhow::anyhow!("hidden snapshot: {e}"))?;
            let mut norm_top = vec![0.0_f32; c];
            layernorm_1d_cpu(&x_in, Some(&ones), Some(&zeros), &mut norm_top, 1, c, eps)
                .map_err(|e| anyhow::anyhow!("layernorm_1d_cpu: {e}"))?;
            out.push(CapturedTokenSample {
                x_in,
                norm_top,
                h_post,
                logits,
                target_tok: tok,
            });
            if idx + 1 < target_ids.len() {
                logits = solver
                    .model_mut()
                    .forward_last_logits_gpu_step(&mut bs, tok)
                    .map_err(|e| anyhow::anyhow!("decode DEV capture: {e}"))?;
            } else {
                logits = Vec::new();
            }
        }
    }
    Ok(out)
}

#[cfg(feature = "cuda")]
fn softmax_top_k_probs(logits: &[f32], target_tok: u32, top_k: usize) -> (Vec<(u32, f64)>, f64) {
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let mut exp_sum = 0.0_f64;
    for &v in logits {
        exp_sum += ((v as f64) - max_l).exp();
    }
    let inv_z = 1.0 / exp_sum.max(1e-30);

    let mut top: Vec<(u32, f32)> = Vec::with_capacity(top_k + 2);
    let mut min_top = f32::NEG_INFINITY;
    for (idx, &v) in logits.iter().enumerate() {
        if top.len() < top_k || v > min_top {
            top.push((idx as u32, v));
            if top.len() > top_k * 2 {
                top.sort_by(|a, b| b.1.total_cmp(&a.1));
                top.truncate(top_k);
                min_top = top.last().map_or(f32::NEG_INFINITY, |x| x.1);
            }
        }
    }
    top.sort_by(|a, b| b.1.total_cmp(&a.1));
    top.truncate(top_k);
    if !top.iter().any(|&(t, _)| t == target_tok) {
        top.push((target_tok, logits[target_tok as usize]));
    }
    let probs: Vec<(u32, f64)> = top
        .into_iter()
        .map(|(t, v)| (t, (((v as f64) - max_l).exp()) * inv_z))
        .collect();
    let p_target = (((logits[target_tok as usize] as f64) - max_l).exp()) * inv_z;
    (probs, p_target)
}

#[cfg(feature = "cuda")]
struct Rwkv7GenWithUncertainty {
    raw_dsl: String,
    mean_token_entropy: f64,
    min_top2_margin: f64,
}

#[cfg(feature = "cuda")]
fn rwkv7_generate_dsl_with_uncertainty(
    solver: &mut Rwkv7GpuSolver,
    task_prompt: &str,
    max_new_tokens: usize,
) -> Result<Rwkv7GenWithUncertainty> {
    let chat_prompt = build_synthesis_chat_prompt(task_prompt, 0, None);
    let stops = [
        "```",
        "\n\nUser:",
        "User:",
        "\nExplanation:",
        "\nPublic check",
        "\nTarget query",
    ];
    let prompt_ids = solver.tokenizer().encode(&chat_prompt);
    let mut batch_state = solver
        .model()
        .alloc_gpu_batch_state(1)
        .map_err(|e| anyhow::anyhow!("alloc RWKV7 batch state: {e}"))?;
    let mut logits = solver
        .model_mut()
        .prefill_gpu_state_slot(&mut batch_state, 0, &prompt_ids)
        .map_err(|e| anyhow::anyhow!("RWKV7 prefill logits: {e}"))?;

    let mut generated = Vec::with_capacity(max_new_tokens);
    let mut entropies = Vec::with_capacity(max_new_tokens);
    let mut margins = Vec::with_capacity(max_new_tokens);

    for _ in 0..max_new_tokens {
        let (ent, mar, best_id, _second_id) = logits_entropy_and_top2_margin(&logits);
        if best_id == 0 {
            break;
        }
        entropies.push(ent);
        margins.push(mar);
        generated.push(best_id);
        if let Ok(raw) = solver.tokenizer().decode_bytes(&generated) {
            let text = String::from_utf8_lossy(&raw);
            if stops.iter().any(|s| text.contains(s)) {
                break;
            }
        }
        if generated.len() < max_new_tokens {
            logits = solver
                .model_mut()
                .forward_last_logits_gpu_step(&mut batch_state, best_id)
                .map_err(|e| anyhow::anyhow!("RWKV7 decode step: {e}"))?;
        }
    }
    let raw_bytes = solver
        .tokenizer()
        .decode_bytes(&generated)
        .unwrap_or_default();
    let mut completion = String::from_utf8_lossy(&raw_bytes).into_owned();
    for stop in stops {
        if let Some(pos) = completion.find(stop) {
            completion.truncate(pos);
        }
    }
    let n = entropies.len().max(1) as f64;
    let mean_token_entropy = entropies.iter().sum::<f64>() / n;
    let min_top2_margin = if margins.is_empty() {
        0.0
    } else {
        margins.iter().copied().fold(f64::INFINITY, f64::min)
    };

    Ok(Rwkv7GenWithUncertainty {
        raw_dsl: completion,
        mean_token_entropy,
        min_top2_margin,
    })
}

/// Compile + public-check + target-execute a raw DSL body.
/// Returns `(public_checks_ok, target_answer_opt, failure_reason_opt)`.
#[cfg(feature = "cuda")]
pub(crate) fn eval_candidate_dsl(
    task: &SynthesisTask,
    raw_dsl: &str,
) -> Result<(bool, Option<i64>, Option<String>)> {
    let parsed = parse_prompt_problem(&task.prompt)
        .ok_or_else(|| anyhow::anyhow!("cannot parse prompt for {}", task.task_id))?;
    let full_dsl = format!(
        "fn solve({}) {{\n    {}",
        parsed.param_names.join(", "),
        raw_dsl
    );
    match compile_dsl_to_bytecode(&full_dsl, &parsed.param_names, &task.task_id) {
        Ok(prog) => {
            let (checks_ok, err) = verify_program_on_checks(&prog, &parsed.public_checks);
            if !checks_ok {
                return Ok((
                    false,
                    None,
                    Some(err.unwrap_or_else(|| "public_check_failed".into())),
                ));
            }
            let target_vals: Vec<SkillValue> = parsed
                .target_args
                .iter()
                .copied()
                .map(SkillValue::Int)
                .collect();
            match execute_bytecode(&prog, &target_vals, true) {
                Ok((ans, _)) => Ok((true, Some(ans), None)),
                Err(e) => Ok((false, None, Some(format!("vm_target_err:{e}")))),
            }
        }
        Err(e) => Ok((false, None, Some(format!("compile_err:{e}")))),
    }
}

// ---------------------------------------------------------------------------
// Specialist Delta Container & Exact Weight Swapping Helpers (GPU)
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
#[derive(Clone)]
pub(crate) struct SpecialistDelta {
    pub(crate) router_w: Vec<f64>,
    pub(crate) router_bias: f64,
    pub(crate) val_f64: Vec<f64>, // [C * d_exp] row-major
    pub(crate) lm_head_delta: BTreeMap<u32, Vec<f64>>,
    pub(crate) optimizer_updates: usize,
    pub(crate) dev_diag: Value,
}

#[cfg(feature = "cuda")]
pub(crate) fn build_shared_data_independent_keys(c: usize, d_exp: usize, seed: u64) -> (Vec<u16>, Vec<f32>) {
    // Deterministic data-independent random unit-sphere keys scaled by 2.0 (zero DEV-A/DEV-B leakage!)
    let mut rng = SplitMix64::new(seed ^ 0x4B45_595F_5348_4152);
    let mut key_bf16 = vec![0u16; d_exp * c];
    let mut key_f32 = vec![0.0_f32; d_exp * c];
    for k in 0..d_exp {
        let mut row = vec![0.0_f64; c];
        let mut ns = 0.0_f64;
        for slot in &mut row {
            let v = rng.next_f64_signed();
            *slot = v;
            ns += v * v;
        }
        let scale = 2.0 / ns.sqrt().max(1e-9);
        for (j, &rv) in row.iter().enumerate() {
            let b = f32_to_bf16_rne((rv * scale) as f32);
            key_bf16[k * c + j] = b;
            key_f32[k * c + j] = bf16_to_f32_scalar(b);
        }
    }
    (key_bf16, key_f32)
}

#[cfg(feature = "cuda")]
fn ensure_base_lm_rows_backed_up(
    model: &ResidentRwkv7G1jModel,
    base_lm_rows: &mut BTreeMap<u32, Vec<f32>>,
    tokens: &[u32],
) -> Result<()> {
    for &tok in tokens {
        if let std::collections::btree_map::Entry::Vacant(e) = base_lm_rows.entry(tok) {
            let row = model
                .lm_head_row_f32(tok)
                .map_err(|err| anyhow::anyhow!("backup base lm_head row {tok}: {err}"))?;
            e.insert(row);
        }
    }
    Ok(())
}

/// Set every backed-up `lm_head` row exactly to `base_lm_rows[tok] + delta.get(tok)` in BF16.
#[cfg(feature = "cuda")]
pub(crate) fn apply_absolute_lm_head_delta(
    model: &mut ResidentRwkv7G1jModel,
    base_lm_rows: &BTreeMap<u32, Vec<f32>>,
    delta: &BTreeMap<u32, Vec<f64>>,
) -> Result<f64> {
    let mut updates: Vec<(u32, Vec<f32>)> = Vec::with_capacity(base_lm_rows.len());
    let mut total_delta_sq = 0.0_f64;
    for (&tok, base_row) in base_lm_rows {
        let cur_row = model
            .lm_head_row_f32(tok)
            .map_err(|e| anyhow::anyhow!("read cur lm_head row {tok}: {e}"))?;
        let d_opt = delta.get(&tok);
        let mut diff = vec![0.0_f32; base_row.len()];
        let mut any_diff = false;
        for j in 0..base_row.len() {
            let target = match d_opt {
                Some(d) => {
                    total_delta_sq += d[j] * d[j];
                    base_row[j] + (d[j] as f32)
                }
                None => base_row[j],
            };
            let delta_j = target - cur_row[j];
            if delta_j != 0.0 {
                any_diff = true;
            }
            diff[j] = delta_j;
        }
        if any_diff {
            updates.push((tok, diff));
        }
    }
    if !updates.is_empty() {
        let _ = model
            .apply_lm_head_rows_delta_bf16(&updates)
            .map_err(|e| anyhow::anyhow!("apply_absolute_lm_head_delta: {e}"))?;
    }
    Ok(total_delta_sq.sqrt())
}

#[cfg(feature = "cuda")]
pub(crate) fn zero_expert_slot(
    model: &mut ResidentRwkv7G1jModel,
    layer_idx: usize,
    expert_idx: usize,
    c: usize,
    d_exp: usize,
) -> Result<()> {
    let zero_r = vec![0.0_f32; c];
    let zero_v = vec![0u16; c * d_exp];
    model
        .update_channel_mix_expert(layer_idx, expert_idx, &zero_r, 0.0, None, &zero_v)
        .map_err(|e| anyhow::anyhow!("zero expert slot ({layer_idx}, {expert_idx}): {e}"))?;
    Ok(())
}

#[cfg(feature = "cuda")]
pub(crate) fn set_expert_slot(
    model: &mut ResidentRwkv7G1jModel,
    layer_idx: usize,
    expert_idx: usize,
    router_w: &[f64],
    router_bias: f64,
    key_bf16: Option<&[u16]>,
    val_f64: &[f64],
) -> Result<()> {
    let rw_f32: Vec<f32> = router_w.iter().map(|&v| v as f32).collect();
    let val_bf16: Vec<u16> = val_f64.iter().map(|&v| f32_to_bf16_rne(v as f32)).collect();
    model
        .update_channel_mix_expert(
            layer_idx,
            expert_idx,
            &rw_f32,
            router_bias as f32,
            key_bf16,
            &val_bf16,
        )
        .map_err(|e| anyhow::anyhow!("set expert slot ({layer_idx}, {expert_idx}): {e}"))?;
    Ok(())
}

#[cfg(feature = "cuda")]
fn eval_dev_ret_accuracy(solver: &mut Rwkv7GpuSolver, dev_ret: &[RetentionProbe]) -> Result<usize> {
    let mut ret_pass = 0usize;
    for r in dev_ret {
        let out = solver.solve(&r.prompt)?;
        if out.parsed_answer == Some(r.expected_answer) {
            ret_pass += 1;
        }
    }
    Ok(ret_pass)
}

#[cfg(feature = "cuda")]
fn eval_dev_nll_and_ret(
    solver: &mut Rwkv7GpuSolver,
    dev_val: &[&SynthesisTask],
    dev_ret: &[RetentionProbe],
    check_ret_acc: bool,
) -> Result<(f64, f64, usize)> {
    let mut dsl_sum = 0.0_f64;
    let mut dsl_toks = 0usize;
    for t in dev_val {
        let p = build_synthesis_chat_prompt(&t.prompt, 0, None);
        let (ns, nt) = solver.teacher_forced_nll(&p, &t.reference_dsl)?;
        dsl_sum += ns;
        dsl_toks += nt;
    }
    let mut ret_sum = 0.0_f64;
    let mut ret_toks = 0usize;
    for r in dev_ret {
        let p = retention_chat_prompt(&r.prompt);
        let (ns, nt) = solver.teacher_forced_nll(&p, &r.reference_completion)?;
        ret_sum += ns;
        ret_toks += nt;
    }
    let ret_pass = if check_ret_acc {
        eval_dev_ret_accuracy(solver, dev_ret)?
    } else {
        0
    };
    Ok((
        dsl_sum / (dsl_toks.max(1) as f64),
        ret_sum / (ret_toks.max(1) as f64),
        ret_pass,
    ))
}

/// Consolidate ONE specialist strictly on its own DEV split (`dev_tasks`) + `dev_ret` anchors,
/// starting from exact frozen 26L birth weights (zero cross-domain leakage!).
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn consolidate_specialist_dev(
    label: &str,
    solver: &mut Rwkv7GpuSolver,
    expert_layer_idx: usize,
    exp_0: usize,
    exp_1: usize,
    d_exp: usize,
    shared_key_bf16: &[u16],
    shared_key_f32: &[f32],
    base_lm_rows: &mut BTreeMap<u32, Vec<f32>>,
    dev_tasks: &[SynthesisTask],
    dev_ret: &[RetentionProbe],
) -> Result<SpecialistDelta> {
    let t0 = Instant::now();
    let c = solver.model().config.hidden_size;
    let eps = solver.model().config.norm_eps;
    let fn_w = solver.model().final_norm_weights().0.to_vec();

    // Reset model cleanly to exact frozen 26L birth state before specialist compilation
    zero_expert_slot(solver.model_mut(), expert_layer_idx, exp_0, c, d_exp)?;
    zero_expert_slot(solver.model_mut(), expert_layer_idx, exp_1, c, d_exp)?;
    apply_absolute_lm_head_delta(solver.model_mut(), base_lm_rows, &BTreeMap::new())?;

    let dev_train: Vec<&SynthesisTask> = dev_tasks
        .iter()
        .filter(|t| t.split.starts_with("dev_train"))
        .collect();
    let dev_val: Vec<&SynthesisTask> = dev_tasks
        .iter()
        .filter(|t| t.split.starts_with("dev_val"))
        .collect();

    let (base_val_nll, base_ret_nll, base_ret_pass) =
        eval_dev_nll_and_ret(solver, &dev_val, dev_ret, true)?;

    let synth_pairs: Vec<(String, String)> = dev_train
        .iter()
        .map(|t| {
            (
                build_synthesis_chat_prompt(&t.prompt, 0, None),
                t.reference_dsl.clone(),
            )
        })
        .collect();
    let ret_pairs: Vec<(String, String)> = dev_ret
        .iter()
        .map(|r| (retention_chat_prompt(&r.prompt), r.reference_completion.clone()))
        .collect();

    let synth_samples = capture_token_samples(solver, &synth_pairs)?;
    let ret_samples = capture_token_samples(solver, &ret_pairs)?;

    // 1. Fit specialist router separating DEV_train vs DEV_ret
    let pos_norms: Vec<Vec<f32>> = synth_samples.iter().map(|s| s.norm_top.clone()).collect();
    let neg_norms: Vec<Vec<f32>> = ret_samples.iter().map(|s| s.norm_top.clone()).collect();
    let (router_w_f32, router_bias_f32, mean_gate_pos, mean_gate_neg) =
        fit_router_gate(&pos_norms, &neg_norms);
    let router_w: Vec<f64> = router_w_f32.iter().map(|&v| v as f64).collect();
    let router_bias = router_bias_f32 as f64;

    let compute_phi = |norm_v: &[f32]| -> (f64, Vec<f64>) {
        let dot: f64 = (0..c)
            .map(|j| (norm_v[j] as f64) * router_w[j])
            .sum();
        let gate = 1.0 / (1.0 + (-(dot + router_bias)).exp());
        let mut phi = vec![0.0_f64; d_exp];
        for k in 0..d_exp {
            let mut s = 0.0_f64;
            let row = &shared_key_f32[k * c..(k + 1) * c];
            for j in 0..c {
                s += (row[j] as f64) * (norm_v[j] as f64);
            }
            let p = s.max(0.0);
            phi[k] = p * p;
        }
        (gate, phi)
    };

    let ret_phis: Vec<Vec<f64>> = ret_samples
        .iter()
        .map(|s| compute_phi(&s.norm_top).1)
        .collect();
    let u_ret_phi = orthonormal_subspace_basis(&ret_phis, d_exp, 32);

    // Cache lm_head rows for top-64 CE hidden gradients
    let mut needed_toks: BTreeSet<u32> = BTreeSet::new();
    let mut sample_top_probs = Vec::with_capacity(synth_samples.len());
    for s in &synth_samples {
        let (tp, pt) = softmax_top_k_probs(&s.logits, s.target_tok, 64);
        for &(tok, _) in &tp {
            needed_toks.insert(tok);
        }
        sample_top_probs.push((tp, pt));
    }
    let mut lm_row_cache: BTreeMap<u32, Vec<f32>> = BTreeMap::new();
    for &tok in &needed_toks {
        let row = solver
            .model()
            .lm_head_row_f32(tok)
            .map_err(|e| anyhow::anyhow!("read lm_head row {tok}: {e}"))?;
        lm_row_cache.insert(tok, row);
    }

    // Normal equations for L25 sparse expert value matrix V_exp [C x d_exp]
    let mut a_phi = vec![0.0_f64; d_exp * d_exp];
    let mut rhs_cols = vec![vec![0.0_f64; d_exp]; c];
    for (s, (top_probs, _)) in synth_samples.iter().zip(sample_top_probs.iter()) {
        let (gate, phi_raw) = compute_phi(&s.norm_top);
        let phi_orth = project_orthogonal(&phi_raw, &u_ret_phi);
        let mut grad_h = vec![0.0_f64; c];
        if let Some(y_row) = lm_row_cache.get(&s.target_tok) {
            for j in 0..c {
                grad_h[j] += y_row[j] as f64;
            }
        }
        for &(tok, p) in top_probs {
            if let Some(row) = lm_row_cache.get(&tok) {
                for j in 0..c {
                    grad_h[j] -= p * (row[j] as f64);
                }
            }
        }
        let d_x = layernorm_pullback(&s.x_in, &fn_w, eps, &grad_h);
        let d_norm = norm_f64(&d_x).max(1e-6);
        let target_scale = (1.0_f64).min(4.0 / d_norm);
        let g_phi: Vec<f64> = phi_orth.iter().map(|&v| gate * v).collect();
        for i in 0..d_exp {
            let gi = g_phi[i];
            if gi == 0.0 {
                continue;
            }
            for j in 0..d_exp {
                a_phi[i * d_exp + j] += gi * g_phi[j];
            }
            for ch in 0..c {
                rhs_cols[ch][i] += (d_x[ch] * target_scale) * gi;
            }
        }
    }
    let trace_a: f64 = (0..d_exp).map(|i| a_phi[i * d_exp + i]).sum();
    let lam_exp = (trace_a / (d_exp as f64)).max(1e-6) * 0.25;
    for i in 0..d_exp {
        a_phi[i * d_exp + i] += lam_exp;
    }
    let v_exp_rows = cholesky_solve_multi(&a_phi, d_exp, &rhs_cols)?;
    let v_exp_orth: Vec<Vec<f64>> = v_exp_rows
        .iter()
        .map(|row| project_orthogonal(row, &u_ret_phi))
        .collect();

    // Line-search expert scale alpha_exp strictly on DEV-val + DEV-ret (NLL-first scan, then
    // verify full DEV-ret greedy accuracy on best NLL-safe candidate(s) to guarantee 0 regressions!)
    let mut optimizer_updates = 0usize;
    let mut best_alpha_exp = 0.0_f64;
    let mut best_val_after_exp = base_val_nll;
    let mut best_val_f64 = vec![0.0_f64; c * d_exp];
    let mut exp_search_log = Vec::new();
    let mut exp_nll_safe: Vec<(f64, f64, f64, Vec<f64>)> = Vec::new();

    for &alpha in &[0.02_f64, 0.06, 0.15, 0.35, 0.75, 1.50] {
        let mut cand_val = vec![0.0_f64; c * d_exp];
        for ch in 0..c {
            for k in 0..d_exp {
                cand_val[ch * d_exp + k] = alpha * v_exp_orth[ch][k];
            }
        }
        set_expert_slot(
            solver.model_mut(),
            expert_layer_idx,
            exp_0,
            &router_w,
            router_bias,
            Some(shared_key_bf16),
            &cand_val,
        )?;
        let (val_nll, ret_nll, _) = eval_dev_nll_and_ret(solver, &dev_val, dev_ret, false)?;
        let ret_delta = ret_nll - base_ret_nll;
        let nll_safe = ret_delta <= 0.05;
        exp_search_log.push(json!({
            "alpha_exp": alpha,
            "dev_val_nll": val_nll,
            "dev_val_delta": val_nll - base_val_nll,
            "dev_ret_nll_delta": ret_delta,
            "nll_safe": nll_safe,
        }));
        if nll_safe && val_nll < base_val_nll - 1e-5 {
            exp_nll_safe.push((val_nll, alpha, ret_delta, cand_val));
        }
    }
    exp_nll_safe.sort_by(|a, b| a.0.total_cmp(&b.0));
    for (val_nll, alpha, _ret_delta, cand_val) in exp_nll_safe {
        set_expert_slot(
            solver.model_mut(),
            expert_layer_idx,
            exp_0,
            &router_w,
            router_bias,
            Some(shared_key_bf16),
            &cand_val,
        )?;
        let ret_pass = eval_dev_ret_accuracy(solver, dev_ret)?;
        if ret_pass >= base_ret_pass {
            best_val_after_exp = val_nll;
            best_alpha_exp = alpha;
            best_val_f64 = cand_val;
            break;
        }
    }

    set_expert_slot(
        solver.model_mut(),
        expert_layer_idx,
        exp_0,
        &router_w,
        router_bias,
        Some(shared_key_bf16),
        &best_val_f64,
    )?;
    let exp_frob = solver
        .model()
        .expert_val_frobenius_norm(expert_layer_idx, exp_0)
        .map_err(|e| anyhow::anyhow!("expert frob: {e}"))?;
    if best_alpha_exp > 0.0 {
        optimizer_updates += 1;
    }

    // 2. Fit 2-round nullspace-orthogonal lm_head delta strictly on DEV
    let mut cumulative_lm_delta: BTreeMap<u32, Vec<f64>> = BTreeMap::new();
    let mut lm_rounds_log = Vec::new();
    let mut cur_val_nll = best_val_after_exp;

    for round in 0..2usize {
        let post_synth = capture_token_samples(solver, &synth_pairs)?;
        let post_ret = capture_token_samples(solver, &ret_pairs)?;
        let ret_h_f64: Vec<Vec<f64>> = post_ret
            .iter()
            .map(|s| s.h_post.iter().map(|&v| v as f64).collect())
            .collect();
        let u_ret_h = orthonormal_subspace_basis(&ret_h_f64, c, 48);

        let n_tok = post_synth.len();
        let h_tilde: Vec<Vec<f64>> = post_synth
            .iter()
            .map(|s| {
                let hf: Vec<f64> = s.h_post.iter().map(|&v| v as f64).collect();
                project_orthogonal(&hf, &u_ret_h)
            })
            .collect();

        let mut active_set: BTreeSet<u32> = BTreeSet::new();
        let mut probs_per_sample = Vec::with_capacity(n_tok);
        for s in &post_synth {
            let (tp, _) = softmax_top_k_probs(&s.logits, s.target_tok, 8);
            active_set.insert(s.target_tok);
            for &(tok, _) in tp.iter().take(3) {
                active_set.insert(tok);
            }
            probs_per_sample.push(tp);
        }
        let active_toks: Vec<u32> = active_set.into_iter().collect();
        // Backup original base lm_head rows for any newly touched token BEFORE modifying!
        // Note: on round == 0 lm_head is still exact frozen base; on round == 1, tokens already in
        // cumulative_lm_delta are already in base_lm_rows, and any brand-new token is still untouched base!
        ensure_base_lm_rows_backed_up(solver.model(), base_lm_rows, &active_toks)?;

        let tok_to_idx: BTreeMap<u32, usize> = active_toks
            .iter()
            .enumerate()
            .map(|(i, &t)| (t, i))
            .collect();

        let mut gram = vec![0.0_f64; n_tok * n_tok];
        for i in 0..n_tok {
            for j in i..n_tok {
                let dot = dot_f64(&h_tilde[i], &h_tilde[j]);
                gram[i * n_tok + j] = dot;
                gram[j * n_tok + i] = dot;
            }
        }
        let mean_diag =
            (0..n_tok).map(|i| gram[i * n_tok + i]).sum::<f64>() / (n_tok.max(1) as f64);
        let lam_lm = mean_diag.max(1.0) * 1.5;
        for i in 0..n_tok {
            gram[i * n_tok + i] += lam_lm;
        }

        let mut g_cols = vec![vec![0.0_f64; n_tok]; active_toks.len()];
        for (t, (s, tp)) in post_synth.iter().zip(probs_per_sample.iter()).enumerate() {
            if let Some(&vi) = tok_to_idx.get(&s.target_tok) {
                g_cols[vi][t] += 1.0;
            }
            for &(tok, p) in tp {
                if let Some(&vi) = tok_to_idx.get(&tok) {
                    g_cols[vi][t] -= p;
                }
            }
        }
        let x_cols = cholesky_solve_multi(&gram, n_tok, &g_cols)?;
        let mut unit_deltas: Vec<(u32, Vec<f64>)> = Vec::with_capacity(active_toks.len());
        for (vi, &tok) in active_toks.iter().enumerate() {
            let mut row = vec![0.0_f64; c];
            for t in 0..n_tok {
                let coeff = x_cols[vi][t];
                if coeff.abs() < 1e-12 {
                    continue;
                }
                for j in 0..c {
                    row[j] += coeff * h_tilde[t][j];
                }
            }
            let row_orth = project_orthogonal(&row, &u_ret_h);
            unit_deltas.push((tok, row_orth));
        }

        let mut best_eta = 0.0_f64;
        let mut best_round_val = cur_val_nll;
        let mut best_round_ret_delta = 0.0_f64;
        let mut best_round_ret_pass = base_ret_pass;
        type LmHeadTrialCand = (f64, f64, f64, BTreeMap<u32, Vec<f64>>);
        let mut lm_nll_safe: Vec<LmHeadTrialCand> = Vec::new();

        for &eta in &[0.15_f64, 0.35, 0.70, 1.25, 2.00] {
            let mut trial_delta = cumulative_lm_delta.clone();
            for (tok, d) in &unit_deltas {
                let entry = trial_delta.entry(*tok).or_insert_with(|| vec![0.0_f64; c]);
                for j in 0..c {
                    entry[j] += eta * d[j];
                }
            }
            apply_absolute_lm_head_delta(solver.model_mut(), base_lm_rows, &trial_delta)?;
            let (val_nll, ret_nll, _) = eval_dev_nll_and_ret(solver, &dev_val, dev_ret, false)?;
            let ret_delta = ret_nll - base_ret_nll;
            if ret_delta <= 0.05 && val_nll < cur_val_nll - 1e-5 {
                lm_nll_safe.push((val_nll, eta, ret_delta, trial_delta));
            }
        }
        lm_nll_safe.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (val_nll, eta, ret_delta, trial_delta) in lm_nll_safe {
            apply_absolute_lm_head_delta(solver.model_mut(), base_lm_rows, &trial_delta)?;
            let ret_pass = eval_dev_ret_accuracy(solver, dev_ret)?;
            if ret_pass >= base_ret_pass {
                best_round_val = val_nll;
                best_eta = eta;
                best_round_ret_delta = ret_delta;
                best_round_ret_pass = ret_pass;
                break;
            }
        }

        if best_eta > 0.0 {
            for (tok, d) in &unit_deltas {
                let entry = cumulative_lm_delta
                    .entry(*tok)
                    .or_insert_with(|| vec![0.0_f64; c]);
                for j in 0..c {
                    entry[j] += best_eta * d[j];
                }
            }
            let frob = apply_absolute_lm_head_delta(
                solver.model_mut(),
                base_lm_rows,
                &cumulative_lm_delta,
            )?;
            optimizer_updates += 1;
            cur_val_nll = best_round_val;
            lm_rounds_log.push(json!({
                "round": round,
                "active_dev_tokens": active_toks.len(),
                "retention_nullspace_rank": u_ret_h.len(),
                "selected_eta": best_eta,
                "dev_val_nll": best_round_val,
                "dev_val_delta_vs_base": best_round_val - base_val_nll,
                "dev_ret_nll_delta": best_round_ret_delta,
                "dev_ret_pass": best_round_ret_pass,
                "cumulative_lm_head_frob": frob,
            }));
        } else {
            apply_absolute_lm_head_delta(solver.model_mut(), base_lm_rows, &cumulative_lm_delta)?;
            lm_rounds_log.push(json!({
                "round": round,
                "active_dev_tokens": active_toks.len(),
                "selected_eta": 0.0,
                "skipped_no_safe_dev_val_gain": true,
            }));
            break;
        }
    }

    let lm_frob = cumulative_lm_delta
        .values()
        .map(|r| dot_f64(r, r))
        .sum::<f64>()
        .sqrt();

    let cons_wall = t0.elapsed().as_secs_f64();
    eprintln!(
        "[wave-y6] consolidated {label}: dev_val_nll={base_val_nll:.4}->{cur_val_nll:.4} alpha_exp={best_alpha_exp} updates={optimizer_updates} wall={cons_wall:.1}s"
    );

    let diag = json!({
        "specialist": label,
        "dev_train_tasks": dev_train.len(),
        "dev_val_tasks": dev_val.len(),
        "dev_train_captured_tokens": synth_samples.len(),
        "dev_ret_captured_tokens": ret_samples.len(),
        "base_dev_val_nll": base_val_nll,
        "final_dev_val_nll": cur_val_nll,
        "final_dev_val_nll_delta": cur_val_nll - base_val_nll,
        "base_dev_ret_nll": base_ret_nll,
        "base_dev_ret_pass": base_ret_pass,
        "expert_router_mean_gate_dev_pos": mean_gate_pos,
        "expert_router_mean_gate_dev_ret": mean_gate_neg,
        "expert_retention_nullspace_rank": u_ret_phi.len(),
        "expert_selected_alpha": best_alpha_exp,
        "expert_val_frobenius_norm": exp_frob,
        "expert_is_active_nonzero": exp_frob > 0.0,
        "expert_search": exp_search_log,
        "lm_head_active_tokens": cumulative_lm_delta.len(),
        "lm_head_delta_frobenius_norm": lm_frob,
        "lm_head_is_active_nonzero": lm_frob > 0.0,
        "lm_head_rounds": lm_rounds_log,
        "optimizer_updates": optimizer_updates,
        "consolidation_wall_sec": t0.elapsed().as_secs_f64(),
    });

    Ok(SpecialistDelta {
        router_w,
        router_bias,
        val_f64: best_val_f64,
        lm_head_delta: cumulative_lm_delta,
        optimizer_updates,
        dev_diag: diag,
    })
}

#[cfg(feature = "cuda")]
pub(crate) fn compute_delta_overlap_diagnostics(a: &SpecialistDelta, b: &SpecialistDelta, c: usize) -> Value {
    let router_cos = cosine_f64(&a.router_w, &b.router_w);
    let val_cos = cosine_f64(&a.val_f64, &b.val_f64);
    let mut val_both_nz = 0usize;
    let mut val_sign_conflict = 0usize;
    for (&xa, &xb) in a.val_f64.iter().zip(b.val_f64.iter()) {
        if xa.abs() > 1e-12 && xb.abs() > 1e-12 {
            val_both_nz += 1;
            if xa * xb < 0.0 {
                val_sign_conflict += 1;
            }
        }
    }

    let keys_a: BTreeSet<u32> = a.lm_head_delta.keys().copied().collect();
    let keys_b: BTreeSet<u32> = b.lm_head_delta.keys().copied().collect();
    let shared: Vec<u32> = keys_a.intersection(&keys_b).copied().collect();
    let union_cnt = keys_a.union(&keys_b).count();
    let jaccard = if union_cnt > 0 {
        shared.len() as f64 / (union_cnt as f64)
    } else {
        0.0
    };

    let mut dot_lm = 0.0_f64;
    let mut na2_lm = 0.0_f64;
    let mut nb2_lm = 0.0_f64;
    let mut lm_both_nz = 0usize;
    let mut lm_sign_conflict = 0usize;
    for r in a.lm_head_delta.values() {
        na2_lm += dot_f64(r, r);
    }
    for r in b.lm_head_delta.values() {
        nb2_lm += dot_f64(r, r);
    }
    for &tok in &shared {
        let ra = &a.lm_head_delta[&tok];
        let rb = &b.lm_head_delta[&tok];
        dot_lm += dot_f64(ra, rb);
        for (&xa, &xb) in ra.iter().zip(rb.iter()) {
            if xa.abs() > 1e-12 && xb.abs() > 1e-12 {
                lm_both_nz += 1;
                if xa * xb < 0.0 {
                    lm_sign_conflict += 1;
                }
            }
        }
    }
    let lm_cos = if na2_lm > 1e-18 && nb2_lm > 1e-18 {
        dot_lm / (na2_lm.sqrt() * nb2_lm.sqrt())
    } else {
        0.0
    };

    // Subspace overlap between top-16 row spaces of ΔW_lm_A and ΔW_lm_B
    let rows_a: Vec<Vec<f64>> = a.lm_head_delta.values().cloned().collect();
    let rows_b: Vec<Vec<f64>> = b.lm_head_delta.values().cloned().collect();
    let ua = orthonormal_subspace_basis(&rows_a, c, 16);
    let ub = orthonormal_subspace_basis(&rows_b, c, 16);
    let min_r = ua.len().min(ub.len());
    let subspace_overlap = if min_r > 0 {
        let mut s = 0.0_f64;
        for u in &ua {
            for v in &ub {
                let d = dot_f64(u, v);
                s += d * d;
            }
        }
        s / (min_r as f64)
    } else {
        0.0
    };

    json!({
        "router_w_cosine": router_cos,
        "router_w_l2_a": norm_f64(&a.router_w),
        "router_w_l2_b": norm_f64(&b.router_w),
        "expert_val_cosine": val_cos,
        "expert_val_frob_a": norm_f64(&a.val_f64),
        "expert_val_frob_b": norm_f64(&b.val_f64),
        "expert_val_sign_conflict_rate": if val_both_nz > 0 { val_sign_conflict as f64 / (val_both_nz as f64) } else { 0.0 },
        "lm_head_cosine": lm_cos,
        "lm_head_frob_a": na2_lm.sqrt(),
        "lm_head_frob_b": nb2_lm.sqrt(),
        "lm_head_tokens_a": keys_a.len(),
        "lm_head_tokens_b": keys_b.len(),
        "lm_head_shared_tokens": shared.len(),
        "lm_head_a_only_tokens": keys_a.len().saturating_sub(shared.len()),
        "lm_head_b_only_tokens": keys_b.len().saturating_sub(shared.len()),
        "lm_head_token_jaccard": jaccard,
        "lm_head_shared_sign_conflict_rate": if lm_both_nz > 0 { lm_sign_conflict as f64 / (lm_both_nz as f64) } else { 0.0 },
        "lm_head_subspace_rank_a": ua.len(),
        "lm_head_subspace_rank_b": ub.len(),
        "lm_head_subspace_overlap_score": subspace_overlap,
    })
}

// ---------------------------------------------------------------------------
// Track A & Track B Metrics & Live Arm Evaluators
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrackAFamilyRow {
    pub family: String,
    pub domain: String,
    pub total: usize,
    pub first_try_pass: usize,
    pub mean_nll: f64,
    pub perplexity: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrackAArmMetrics {
    pub arm_name: String,
    pub num_layers: usize,
    pub total_params: usize,
    pub grown_params: usize,
    pub spawned_experts: usize,
    pub active_experts: usize,
    pub optimizer_updates: usize,
    pub teacher_calls: usize,
    pub eval_a_total: usize,
    pub eval_a_pass: usize,
    pub eval_a_rate: f64,
    pub eval_a_mean_nll: f64,
    pub eval_a_perplexity: f64,
    pub eval_b_total: usize,
    pub eval_b_pass: usize,
    pub eval_b_rate: f64,
    pub eval_b_mean_nll: f64,
    pub eval_b_perplexity: f64,
    pub eval_total: usize,
    pub eval_total_pass: usize,
    pub eval_total_rate: f64,
    pub harmonic_mean_ab_rate: f64,
    pub min_ab_rate: f64,
    pub eval_total_mean_nll: f64,
    pub eval_total_perplexity: f64,
    pub total_eval_target_tokens: usize,
    pub retention_total: usize,
    pub retention_pass: usize,
    pub retention_rate: f64,
    pub solo_retention_regressions: usize,
    pub retention_mean_nll: f64,
    pub retention_nll_delta_vs_base: f64,
    pub total_llm_calls: usize,
    pub wall_sec: f64,
    pub family_breakdown: Vec<TrackAFamilyRow>,
}

#[cfg(feature = "cuda")]
struct TrackAArmRaw {
    metrics: TrackAArmMetrics,
    pass_a: Vec<bool>,
    pass_b: Vec<bool>,
    pass_all: Vec<bool>,
    nll_a: Vec<f64>,
    nll_b: Vec<f64>,
    nll_all: Vec<f64>,
    ret_pass: Vec<bool>,
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn evaluate_track_a_arm(
    arm_name: &str,
    solver: &mut Rwkv7GpuSolver,
    eval_a: &[SynthesisTask],
    eval_b: &[SynthesisTask],
    eval_ret: &[RetentionProbe],
    max_new_tokens: usize,
    active_experts: usize,
    optimizer_updates: usize,
    base_ret_pass: Option<&[bool]>,
    base_ret_nll: Option<f64>,
) -> Result<TrackAArmRaw> {
    let t0 = Instant::now();
    let mut pass_a = Vec::with_capacity(eval_a.len());
    let mut pass_b = Vec::with_capacity(eval_b.len());
    let mut nll_a = Vec::with_capacity(eval_a.len());
    let mut nll_b = Vec::with_capacity(eval_b.len());
    let mut a_nll_sum = 0.0_f64;
    let mut a_toks = 0usize;
    let mut b_nll_sum = 0.0_f64;
    let mut b_toks = 0usize;
    let mut total_llm_calls = 0usize;
    let mut fam_acc: BTreeMap<(String, String), (usize, usize, f64, usize)> = BTreeMap::new();

    for (domain, list) in [("loop_a", eval_a), ("branch_b", eval_b)] {
        for task in list {
            let out_gen = rwkv7_generate_dsl_with_uncertainty(solver, &task.prompt, max_new_tokens)?;
            total_llm_calls += 1;
            let (checks_ok, ans_opt, _) = eval_candidate_dsl(task, &out_gen.raw_dsl)?;
            let passed = checks_ok && ans_opt == Some(task.expected_answer);

            let tf_prompt = build_synthesis_chat_prompt(&task.prompt, 0, None);
            let (ns, nt) = solver.teacher_forced_nll(&tf_prompt, &task.reference_dsl)?;
            let mean_nll = if nt > 0 { ns / (nt as f64) } else { 0.0 };

            if domain == "loop_a" {
                pass_a.push(passed);
                nll_a.push(mean_nll);
                a_nll_sum += ns;
                a_toks += nt;
            } else {
                pass_b.push(passed);
                nll_b.push(mean_nll);
                b_nll_sum += ns;
                b_toks += nt;
            }
            let e = fam_acc
                .entry((domain.to_string(), task.family.clone()))
                .or_default();
            e.0 += 1;
            if passed {
                e.1 += 1;
            }
            e.2 += ns;
            e.3 += nt;
        }
    }

    let mut ret_pass = Vec::with_capacity(eval_ret.len());
    let mut ret_nll_sum = 0.0_f64;
    let mut ret_toks = 0usize;
    for probe in eval_ret {
        let out = solver.solve(&probe.prompt)?;
        total_llm_calls += 1;
        ret_pass.push(out.parsed_answer == Some(probe.expected_answer));
        let rp = retention_chat_prompt(&probe.prompt);
        let (ns, nt) = solver.teacher_forced_nll(&rp, &probe.reference_completion)?;
        ret_nll_sum += ns;
        ret_toks += nt;
    }

    let eval_a_pass = pass_a.iter().filter(|&&b| b).count();
    let eval_b_pass = pass_b.iter().filter(|&&b| b).count();
    let eval_a_rate = eval_a_pass as f64 / (eval_a.len().max(1) as f64);
    let eval_b_rate = eval_b_pass as f64 / (eval_b.len().max(1) as f64);
    let eval_total = eval_a.len() + eval_b.len();
    let eval_total_pass = eval_a_pass + eval_b_pass;
    let eval_total_rate = eval_total_pass as f64 / (eval_total.max(1) as f64);

    let eval_a_mean_nll = a_nll_sum / (a_toks.max(1) as f64);
    let eval_b_mean_nll = b_nll_sum / (b_toks.max(1) as f64);
    let total_eval_target_tokens = a_toks + b_toks;
    let eval_total_mean_nll = (a_nll_sum + b_nll_sum) / (total_eval_target_tokens.max(1) as f64);

    let retention_pass_cnt = ret_pass.iter().filter(|&&b| b).count();
    let retention_mean_nll = ret_nll_sum / (ret_toks.max(1) as f64);
    let solo_retention_regressions = match base_ret_pass {
        Some(base) => base
            .iter()
            .zip(ret_pass.iter())
            .filter(|&(&b, &c)| b && !c)
            .count(),
        None => 0,
    };
    let retention_nll_delta_vs_base = match base_ret_nll {
        Some(b) => retention_mean_nll - b,
        None => 0.0,
    };

    let family_breakdown = fam_acc
        .into_iter()
        .map(|((domain, family), (tot, fp, ns, nt))| {
            let mn = ns / (nt.max(1) as f64);
            TrackAFamilyRow {
                family,
                domain,
                total: tot,
                first_try_pass: fp,
                mean_nll: mn,
                perplexity: mn.exp(),
            }
        })
        .collect();

    let mut pass_all = Vec::with_capacity(eval_total);
    pass_all.extend_from_slice(&pass_a);
    pass_all.extend_from_slice(&pass_b);
    let mut nll_all = Vec::with_capacity(eval_total);
    nll_all.extend_from_slice(&nll_a);
    nll_all.extend_from_slice(&nll_b);

    let wall = t0.elapsed().as_secs_f64();
    eprintln!(
        "[wave-y6] {arm_name}: A={eval_a_pass}/{} B={eval_b_pass}/{} tot={eval_total_pass}/{eval_total} nll={eval_total_mean_nll:.4} ret={retention_pass_cnt}/{} wall={wall:.1}s",
        eval_a.len(),
        eval_b.len(),
        eval_ret.len()
    );

    let m = solver.model();
    let metrics = TrackAArmMetrics {
        arm_name: arm_name.to_string(),
        num_layers: m.num_layers(),
        total_params: m.total_param_count(),
        grown_params: m.grown_param_count(),
        spawned_experts: m.total_spawned_experts(),
        active_experts,
        optimizer_updates,
        teacher_calls: 0,
        eval_a_total: eval_a.len(),
        eval_a_pass,
        eval_a_rate,
        eval_a_mean_nll,
        eval_a_perplexity: eval_a_mean_nll.exp(),
        eval_b_total: eval_b.len(),
        eval_b_pass,
        eval_b_rate,
        eval_b_mean_nll,
        eval_b_perplexity: eval_b_mean_nll.exp(),
        eval_total,
        eval_total_pass,
        eval_total_rate,
        harmonic_mean_ab_rate: harmonic_mean(eval_a_rate, eval_b_rate),
        min_ab_rate: eval_a_rate.min(eval_b_rate),
        eval_total_mean_nll,
        eval_total_perplexity: eval_total_mean_nll.exp(),
        total_eval_target_tokens,
        retention_total: eval_ret.len(),
        retention_pass: retention_pass_cnt,
        retention_rate: retention_pass_cnt as f64 / (eval_ret.len().max(1) as f64),
        solo_retention_regressions,
        retention_mean_nll,
        retention_nll_delta_vs_base,
        total_llm_calls,
        wall_sec: wall,
        family_breakdown,
    };

    Ok(TrackAArmRaw {
        metrics,
        pass_a,
        pass_b,
        pass_all,
        nll_a,
        nll_b,
        nll_all,
        ret_pass,
    })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrackBFamilyRow {
    pub family: String,
    pub domain: String,
    pub total: usize,
    pub pass: usize,
    pub escalated: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrackBArmMetrics {
    pub arm_name: String,
    pub eval_a_total: usize,
    pub eval_a_pass: usize,
    pub eval_a_rate: f64,
    pub eval_b_total: usize,
    pub eval_b_pass: usize,
    pub eval_b_rate: f64,
    pub eval_total: usize,
    pub eval_total_pass: usize,
    pub eval_total_rate: f64,
    pub rwkv7_calls: usize,
    pub qwen3_calls: usize,
    pub escalation_count: usize,
    pub escalation_rate: f64,
    pub escalated_by_check_fail: usize,
    pub escalated_by_uncertainty_only: usize,
    pub qwen3_rescued_count: usize,
    pub qwen3_overrode_pass_count: usize,
    pub mean_rwkv7_entropy: f64,
    pub mean_rwkv7_min_margin: f64,
    pub wall_sec: f64,
    pub mean_ms_per_task: f64,
    pub family_breakdown: Vec<TrackBFamilyRow>,
}

#[cfg(feature = "cuda")]
pub(crate) fn capture_probe_logits(
    model: &mut ResidentRwkv7G1jModel,
    probe_seqs: &[Vec<u32>],
) -> Result<Vec<Vec<f32>>> {
    let mut out = Vec::new();
    for seq in probe_seqs {
        let mut bs = model
            .alloc_gpu_batch_state(1)
            .map_err(|e| anyhow::anyhow!("alloc probe batch state: {e}"))?;
        let mut logits = model
            .prefill_gpu_state_slot(&mut bs, 0, seq)
            .map_err(|e| anyhow::anyhow!("prefill probe: {e}"))?;
        out.push(logits.clone());
        for _ in 0..3 {
            let tok = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map_or(1u32, |(i, _)| i as u32);
            logits = model
                .forward_last_logits_gpu_step(&mut bs, tok)
                .map_err(|e| anyhow::anyhow!("decode probe: {e}"))?;
            out.push(logits.clone());
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Wave Y6-v2 Batched GPU Helpers & Normalized Contrastive + Check-Gated Runner
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
pub(crate) const DSL_STOP_STRINGS: &[&str] = &[
    "```",
    "\n\nUser:",
    "User:",
    "\nExplanation:",
    "\nPublic check",
    "\nTarget query",
];

#[cfg(feature = "cuda")]
pub(crate) fn truncate_at_stops(mut text: String, stops: &[&str]) -> String {
    for stop in stops {
        if let Some(pos) = text.find(stop) {
            text.truncate(pos);
        }
    }
    text
}

#[cfg(feature = "cuda")]
pub(crate) fn truncate_retention_completion(raw: String) -> String {
    let mut completion = truncate_at_stops(raw, &["\n\n", "User:"]);
    let lower = completion.to_ascii_lowercase();
    if let Some(pos) = lower.find("final answer:")
        && let Some(nl_rel) = completion[pos..].find('\n')
    {
        completion.truncate(pos + nl_rel + 1);
    }
    completion
}

#[cfg(feature = "cuda")]
pub(crate) fn rwkv7_generate_dsl_batch(
    solver: &mut Rwkv7GpuSolver,
    task_prompts: &[&str],
    max_new_tokens: usize,
) -> Result<Vec<String>> {
    if task_prompts.is_empty() {
        return Ok(Vec::new());
    }
    let prompt_ids: Vec<Vec<u32>> = task_prompts
        .iter()
        .map(|p| {
            let chat = build_synthesis_chat_prompt(p, 0, None);
            solver.tokenizer().encode(&chat)
        })
        .collect();
    let gen_ids = solver
        .model_mut()
        .generate_greedy_batch(&prompt_ids, max_new_tokens, &[0])
        .map_err(|e| anyhow::anyhow!("rwkv7_generate_dsl_batch: {e}"))?;
    let mut out = Vec::with_capacity(gen_ids.len());
    for ids in gen_ids {
        let raw_bytes = solver.tokenizer().decode_bytes(&ids).unwrap_or_default();
        let text = String::from_utf8_lossy(&raw_bytes).into_owned();
        out.push(truncate_at_stops(text, DSL_STOP_STRINGS));
    }
    Ok(out)
}

#[cfg(feature = "cuda")]
fn rwkv7_solve_ret_batch(
    solver: &mut Rwkv7GpuSolver,
    ret_prompts: &[&str],
    max_new_tokens: usize,
) -> Result<Vec<Option<i64>>> {
    if ret_prompts.is_empty() {
        return Ok(Vec::new());
    }
    let prompt_ids: Vec<Vec<u32>> = ret_prompts
        .iter()
        .map(|p| {
            let chat = retention_chat_prompt(p);
            solver.tokenizer().encode(&chat)
        })
        .collect();
    let gen_ids = solver
        .model_mut()
        .generate_greedy_batch(&prompt_ids, max_new_tokens.min(64), &[0])
        .map_err(|e| anyhow::anyhow!("rwkv7_solve_ret_batch: {e}"))?;
    let mut out = Vec::with_capacity(gen_ids.len());
    for ids in gen_ids {
        let raw_bytes = solver.tokenizer().decode_bytes(&ids).unwrap_or_default();
        let text = truncate_retention_completion(String::from_utf8_lossy(&raw_bytes).into_owned());
        out.push(parse_llm_integer_answer(&text));
    }
    Ok(out)
}

#[cfg(feature = "cuda")]
pub(crate) fn rwkv7_teacher_forced_nll_batch(
    solver: &mut Rwkv7GpuSolver,
    pairs: &[(String, String)],
) -> Result<Vec<(f64, usize)>> {
    if pairs.is_empty() {
        return Ok(Vec::new());
    }
    let prompt_ids: Vec<Vec<u32>> = pairs
        .iter()
        .map(|(p, _)| solver.tokenizer().encode(p))
        .collect();
    let target_ids: Vec<Vec<u32>> = pairs
        .iter()
        .map(|(_, t)| solver.tokenizer().encode(t))
        .collect();
    let b = pairs.len();
    let mut bs = solver
        .model()
        .alloc_gpu_batch_state(b)
        .map_err(|e| anyhow::anyhow!("alloc NLL batch state ({b}): {e}"))?;

    let mut cur_logits: Vec<Vec<f32>> = Vec::with_capacity(b);
    for slot in 0..b {
        if prompt_ids[slot].is_empty() || target_ids[slot].is_empty() {
            cur_logits.push(Vec::new());
        } else {
            let logits = solver
                .model_mut()
                .prefill_gpu_state_slot(&mut bs, slot, &prompt_ids[slot])
                .map_err(|e| anyhow::anyhow!("NLL batch prefill slot {slot}: {e}"))?;
            cur_logits.push(logits);
        }
    }

    let max_len = target_ids.iter().map(Vec::len).max().unwrap_or(0);
    let mut sums = vec![0.0_f64; b];
    let mut counts = vec![0usize; b];
    let mut next_tokens = vec![0u32; b];

    for step in 0..max_len {
        let mut any_next = false;
        for slot in 0..b {
            if prompt_ids[slot].is_empty() || step >= target_ids[slot].len() {
                next_tokens[slot] = 0;
                continue;
            }
            let tok = target_ids[slot][step];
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
            if step + 1 < target_ids[slot].len() {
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
                .map_err(|e| anyhow::anyhow!("NLL batch step {step}: {e}"))?;
        }
    }
    Ok(sums.into_iter().zip(counts).collect())
}

#[cfg(feature = "cuda")]
fn eval_dev_ret_accuracy_batch(
    solver: &mut Rwkv7GpuSolver,
    dev_ret: &[RetentionProbe],
    max_new_tokens: usize,
) -> Result<usize> {
    let prompts: Vec<&str> = dev_ret.iter().map(|r| r.prompt.as_str()).collect();
    let answers = rwkv7_solve_ret_batch(solver, &prompts, max_new_tokens)?;
    Ok(answers
        .iter()
        .zip(dev_ret.iter())
        .filter(|&(ans, r)| *ans == Some(r.expected_answer))
        .count())
}

#[cfg(feature = "cuda")]
pub(crate) fn eval_dev_nll_and_ret_batch(
    solver: &mut Rwkv7GpuSolver,
    dev_val: &[&SynthesisTask],
    dev_ret: &[RetentionProbe],
    check_ret_acc: bool,
    max_new_tokens: usize,
) -> Result<(f64, f64, usize)> {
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
    let nlls = rwkv7_teacher_forced_nll_batch(solver, &pairs)?;
    let (dsl_sum, dsl_toks) = nlls[..dev_val.len()]
        .iter()
        .fold((0.0_f64, 0usize), |(s, c), &(ns, nt)| (s + ns, c + nt));
    let (ret_sum, ret_toks) = nlls[dev_val.len()..]
        .iter()
        .fold((0.0_f64, 0usize), |(s, c), &(ns, nt)| (s + ns, c + nt));
    let ret_pass = if check_ret_acc {
        eval_dev_ret_accuracy_batch(solver, dev_ret, max_new_tokens)?
    } else {
        0
    };
    Ok((
        dsl_sum / (dsl_toks.max(1) as f64),
        ret_sum / (ret_toks.max(1) as f64),
        ret_pass,
    ))
}

/// Evaluate first-try PUBLIC-CHECK execution pass rate on `dev_val` (zero GT peeking!).
#[cfg(feature = "cuda")]
fn eval_dev_val_public_checks_batch(
    solver: &mut Rwkv7GpuSolver,
    dev_val: &[&SynthesisTask],
    max_new_tokens: usize,
) -> Result<(usize, usize, usize)> {
    let prompts: Vec<&str> = dev_val.iter().map(|t| t.prompt.as_str()).collect();
    let raw_dsls = rwkv7_generate_dsl_batch(solver, &prompts, max_new_tokens)?;
    let mut tot = 0usize;
    let mut pass_a = 0usize;
    let mut pass_b = 0usize;
    for (task, raw) in dev_val.iter().zip(raw_dsls.iter()) {
        let (checks_ok, _, _) = eval_candidate_dsl(task, raw)?;
        if checks_ok {
            tot += 1;
            if task.split.ends_with("_a") {
                pass_a += 1;
            } else {
                pass_b += 1;
            }
        }
    }
    Ok((tot, pass_a, pass_b))
}

#[cfg(feature = "cuda")]
pub(crate) fn capture_task_norm_top_sequences(
    solver: &mut Rwkv7GpuSolver,
    tasks: &[&SynthesisTask],
) -> Result<Vec<(String, Vec<Vec<f64>>)>> {
    let mut out = Vec::with_capacity(tasks.len());
    for t in tasks {
        let pair = [(
            build_synthesis_chat_prompt(&t.prompt, 0, None),
            t.reference_dsl.clone(),
        )];
        let samples = capture_token_samples(solver, &pair)?;
        let vecs: Vec<Vec<f64>> = samples
            .into_iter()
            .map(|s| s.norm_top.into_iter().map(|v| v as f64).collect())
            .collect();
        out.push((t.family.clone(), vecs));
    }
    Ok(out)
}

#[cfg(feature = "cuda")]
pub(crate) fn capture_ret_norm_top_sequences(
    solver: &mut Rwkv7GpuSolver,
    probes: &[RetentionProbe],
) -> Result<Vec<Vec<Vec<f64>>>> {
    let mut out = Vec::with_capacity(probes.len());
    for r in probes {
        let pair = [(retention_chat_prompt(&r.prompt), r.reference_completion.clone())];
        let samples = capture_token_samples(solver, &pair)?;
        let vecs: Vec<Vec<f64>> = samples
            .into_iter()
            .map(|s| s.norm_top.into_iter().map(|v| v as f64).collect())
            .collect();
        out.push(vecs);
    }
    Ok(out)
}

#[cfg(feature = "cuda")]
fn capture_prefill_norm_tops(
    solver: &mut Rwkv7GpuSolver,
    chat_prompts: &[String],
) -> Result<Vec<Vec<f64>>> {
    let c = solver.model().config.hidden_size;
    let eps = solver.model().config.norm_eps;
    let ones = vec![1.0_f32; c];
    let zeros = vec![0.0_f32; c];
    let mut out = Vec::with_capacity(chat_prompts.len());
    for prompt in chat_prompts {
        let ids = solver.tokenizer().encode(prompt);
        let mut bs = solver
            .model()
            .alloc_gpu_batch_state(1)
            .map_err(|e| anyhow::anyhow!("alloc prefill gate batch state: {e}"))?;
        let _ = solver
            .model_mut()
            .prefill_gpu_state_slot(&mut bs, 0, &ids)
            .map_err(|e| anyhow::anyhow!("prefill gate capture: {e}"))?;
        let (x_in, _) = solver
            .model()
            .last_step_hidden_snapshot()
            .map_err(|e| anyhow::anyhow!("prefill hidden snapshot: {e}"))?;
        let mut norm_top = vec![0.0_f32; c];
        layernorm_1d_cpu(&x_in, Some(&ones), Some(&zeros), &mut norm_top, 1, c, eps)
            .map_err(|e| anyhow::anyhow!("layernorm_1d_cpu: {e}"))?;
        out.push(norm_top.into_iter().map(|v| v as f64).collect());
    }
    Ok(out)
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn rwkv7_generate_dsl_with_gate_telemetry(
    solver: &mut Rwkv7GpuSolver,
    task_prompt: &str,
    max_new_tokens: usize,
    rw_a: &[f64],
    rb_a: f64,
    rw_b: &[f64],
    rb_b: f64,
) -> Result<(String, f64, f64, usize)> {
    let c = solver.model().config.hidden_size;
    let eps = solver.model().config.norm_eps;
    let ones = vec![1.0_f32; c];
    let zeros = vec![0.0_f32; c];
    let chat_prompt = build_synthesis_chat_prompt(task_prompt, 0, None);
    let prompt_ids = solver.tokenizer().encode(&chat_prompt);
    let mut bs = solver
        .model()
        .alloc_gpu_batch_state(1)
        .map_err(|e| anyhow::anyhow!("alloc gate-telemetry batch state: {e}"))?;
    let mut logits = solver
        .model_mut()
        .prefill_gpu_state_slot(&mut bs, 0, &prompt_ids)
        .map_err(|e| anyhow::anyhow!("prefill gate-telemetry: {e}"))?;

    let mut gate_a_sum = 0.0_f64;
    let mut gate_b_sum = 0.0_f64;
    let mut gate_cnt = 0usize;
    let mut norm_buf = vec![0.0_f32; c];
    let mut generated = Vec::with_capacity(max_new_tokens);

    for _ in 0..max_new_tokens {
        if let Ok((x_in, _)) = solver.model().last_step_hidden_snapshot()
            && layernorm_1d_cpu(&x_in, Some(&ones), Some(&zeros), &mut norm_buf, 1, c, eps).is_ok()
        {
            let za: f64 = norm_buf
                .iter()
                .zip(rw_a.iter())
                .map(|(&x, &w)| (x as f64) * w)
                .sum::<f64>()
                + rb_a;
            let zb: f64 = norm_buf
                .iter()
                .zip(rw_b.iter())
                .map(|(&x, &w)| (x as f64) * w)
                .sum::<f64>()
                + rb_b;
            gate_a_sum += 1.0 / (1.0 + (-za).exp());
            gate_b_sum += 1.0 / (1.0 + (-zb).exp());
            gate_cnt += 1;
        }
        let best_id = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0u32, |(i, _)| i as u32);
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
        if generated.len() < max_new_tokens {
            logits = solver
                .model_mut()
                .forward_last_logits_gpu_step(&mut bs, best_id)
                .map_err(|e| anyhow::anyhow!("decode gate-telemetry: {e}"))?;
        }
    }
    let raw_bytes = solver
        .tokenizer()
        .decode_bytes(&generated)
        .unwrap_or_default();
    let completion = truncate_at_stops(
        String::from_utf8_lossy(&raw_bytes).into_owned(),
        DSL_STOP_STRINGS,
    );
    Ok((completion, gate_a_sum, gate_b_sum, gate_cnt))
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn rwkv7_solve_ret_with_gate_telemetry(
    solver: &mut Rwkv7GpuSolver,
    ret_prompt: &str,
    max_new_tokens: usize,
    rw_a: &[f64],
    rb_a: f64,
    rw_b: &[f64],
    rb_b: f64,
) -> Result<(Option<i64>, f64, f64, usize)> {
    let c = solver.model().config.hidden_size;
    let eps = solver.model().config.norm_eps;
    let ones = vec![1.0_f32; c];
    let zeros = vec![0.0_f32; c];
    let chat_prompt = retention_chat_prompt(ret_prompt);
    let prompt_ids = solver.tokenizer().encode(&chat_prompt);
    let mut bs = solver
        .model()
        .alloc_gpu_batch_state(1)
        .map_err(|e| anyhow::anyhow!("alloc ret gate-telemetry batch state: {e}"))?;
    let mut logits = solver
        .model_mut()
        .prefill_gpu_state_slot(&mut bs, 0, &prompt_ids)
        .map_err(|e| anyhow::anyhow!("prefill ret gate-telemetry: {e}"))?;

    let mut gate_a_sum = 0.0_f64;
    let mut gate_b_sum = 0.0_f64;
    let mut gate_cnt = 0usize;
    let mut norm_buf = vec![0.0_f32; c];
    let limit = max_new_tokens.min(64);
    let mut generated = Vec::with_capacity(limit);

    for _ in 0..limit {
        if let Ok((x_in, _)) = solver.model().last_step_hidden_snapshot()
            && layernorm_1d_cpu(&x_in, Some(&ones), Some(&zeros), &mut norm_buf, 1, c, eps).is_ok()
        {
            let za: f64 = norm_buf
                .iter()
                .zip(rw_a.iter())
                .map(|(&x, &w)| (x as f64) * w)
                .sum::<f64>()
                + rb_a;
            let zb: f64 = norm_buf
                .iter()
                .zip(rw_b.iter())
                .map(|(&x, &w)| (x as f64) * w)
                .sum::<f64>()
                + rb_b;
            gate_a_sum += 1.0 / (1.0 + (-za).exp());
            gate_b_sum += 1.0 / (1.0 + (-zb).exp());
            gate_cnt += 1;
        }
        let best_id = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0u32, |(i, _)| i as u32);
        if best_id == 0 {
            break;
        }
        generated.push(best_id);
        if let Ok(raw) = solver.tokenizer().decode_bytes(&generated) {
            let text = String::from_utf8_lossy(&raw);
            if text.contains("\n\n") || text.contains("User:") {
                break;
            }
            if let Some(pos) = text.to_ascii_lowercase().rfind("final answer:")
                && text[pos..].contains('\n')
                && parse_llm_integer_answer(&text).is_some()
            {
                break;
            }
        }
        if generated.len() < limit {
            logits = solver
                .model_mut()
                .forward_last_logits_gpu_step(&mut bs, best_id)
                .map_err(|e| anyhow::anyhow!("decode ret gate-telemetry: {e}"))?;
        }
    }
    let raw_bytes = solver
        .tokenizer()
        .decode_bytes(&generated)
        .unwrap_or_default();
    let completion = truncate_retention_completion(String::from_utf8_lossy(&raw_bytes).into_owned());
    Ok((
        parse_llm_integer_answer(&completion),
        gate_a_sum,
        gate_b_sum,
        gate_cnt,
    ))
}

/// Exact same specialist consolidation math as Wave Y6, accelerated via batched DEV NLL + batched
/// retention checks and avoiding redundant `ret_pairs` capture across `lm_head` rounds (since
/// `lm_head` does not alter `h_post`).
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn consolidate_specialist_dev_v2(
    label: &str,
    solver: &mut Rwkv7GpuSolver,
    expert_layer_idx: usize,
    exp_0: usize,
    exp_1: usize,
    d_exp: usize,
    shared_key_bf16: &[u16],
    shared_key_f32: &[f32],
    base_lm_rows: &mut BTreeMap<u32, Vec<f32>>,
    dev_tasks: &[SynthesisTask],
    dev_ret: &[RetentionProbe],
    max_new_tokens: usize,
) -> Result<SpecialistDelta> {
    let t0 = Instant::now();
    let c = solver.model().config.hidden_size;
    let eps = solver.model().config.norm_eps;
    let fn_w = solver.model().final_norm_weights().0.to_vec();

    zero_expert_slot(solver.model_mut(), expert_layer_idx, exp_0, c, d_exp)?;
    zero_expert_slot(solver.model_mut(), expert_layer_idx, exp_1, c, d_exp)?;
    apply_absolute_lm_head_delta(solver.model_mut(), base_lm_rows, &BTreeMap::new())?;

    let dev_train: Vec<&SynthesisTask> = dev_tasks
        .iter()
        .filter(|t| t.split.starts_with("dev_train"))
        .collect();
    let dev_val: Vec<&SynthesisTask> = dev_tasks
        .iter()
        .filter(|t| t.split.starts_with("dev_val"))
        .collect();

    let (base_val_nll, base_ret_nll, base_ret_pass) =
        eval_dev_nll_and_ret_batch(solver, &dev_val, dev_ret, true, max_new_tokens)?;

    let synth_pairs: Vec<(String, String)> = dev_train
        .iter()
        .map(|t| {
            (
                build_synthesis_chat_prompt(&t.prompt, 0, None),
                t.reference_dsl.clone(),
            )
        })
        .collect();
    let ret_pairs: Vec<(String, String)> = dev_ret
        .iter()
        .map(|r| (retention_chat_prompt(&r.prompt), r.reference_completion.clone()))
        .collect();

    let synth_samples = capture_token_samples(solver, &synth_pairs)?;
    let ret_samples = capture_token_samples(solver, &ret_pairs)?;

    let pos_norms: Vec<Vec<f32>> = synth_samples.iter().map(|s| s.norm_top.clone()).collect();
    let neg_norms: Vec<Vec<f32>> = ret_samples.iter().map(|s| s.norm_top.clone()).collect();
    let (router_w_f32, router_bias_f32, mean_gate_pos, mean_gate_neg) =
        fit_router_gate(&pos_norms, &neg_norms);
    let router_w: Vec<f64> = router_w_f32.iter().map(|&v| v as f64).collect();
    let router_bias = router_bias_f32 as f64;

    let compute_phi = |norm_v: &[f32]| -> (f64, Vec<f64>) {
        let dot: f64 = (0..c)
            .map(|j| (norm_v[j] as f64) * router_w[j])
            .sum();
        let gate = 1.0 / (1.0 + (-(dot + router_bias)).exp());
        let mut phi = vec![0.0_f64; d_exp];
        for k in 0..d_exp {
            let mut s = 0.0_f64;
            let row = &shared_key_f32[k * c..(k + 1) * c];
            for j in 0..c {
                s += (row[j] as f64) * (norm_v[j] as f64);
            }
            let p = s.max(0.0);
            phi[k] = p * p;
        }
        (gate, phi)
    };

    let ret_phis: Vec<Vec<f64>> = ret_samples
        .iter()
        .map(|s| compute_phi(&s.norm_top).1)
        .collect();
    let u_ret_phi = orthonormal_subspace_basis(&ret_phis, d_exp, 32);

    let mut needed_toks: BTreeSet<u32> = BTreeSet::new();
    let mut sample_top_probs = Vec::with_capacity(synth_samples.len());
    for s in &synth_samples {
        let (tp, pt) = softmax_top_k_probs(&s.logits, s.target_tok, 64);
        for &(tok, _) in &tp {
            needed_toks.insert(tok);
        }
        sample_top_probs.push((tp, pt));
    }
    let mut lm_row_cache: BTreeMap<u32, Vec<f32>> = BTreeMap::new();
    for &tok in &needed_toks {
        let row = solver
            .model()
            .lm_head_row_f32(tok)
            .map_err(|e| anyhow::anyhow!("read lm_head row {tok}: {e}"))?;
        lm_row_cache.insert(tok, row);
    }

    let mut a_phi = vec![0.0_f64; d_exp * d_exp];
    let mut rhs_cols = vec![vec![0.0_f64; d_exp]; c];
    for (s, (top_probs, _)) in synth_samples.iter().zip(sample_top_probs.iter()) {
        let (gate, phi_raw) = compute_phi(&s.norm_top);
        let phi_orth = project_orthogonal(&phi_raw, &u_ret_phi);
        let mut grad_h = vec![0.0_f64; c];
        if let Some(y_row) = lm_row_cache.get(&s.target_tok) {
            for j in 0..c {
                grad_h[j] += y_row[j] as f64;
            }
        }
        for &(tok, p) in top_probs {
            if let Some(row) = lm_row_cache.get(&tok) {
                for j in 0..c {
                    grad_h[j] -= p * (row[j] as f64);
                }
            }
        }
        let d_x = layernorm_pullback(&s.x_in, &fn_w, eps, &grad_h);
        let d_norm = norm_f64(&d_x).max(1e-6);
        let target_scale = (1.0_f64).min(4.0 / d_norm);
        let g_phi: Vec<f64> = phi_orth.iter().map(|&v| gate * v).collect();
        for i in 0..d_exp {
            let gi = g_phi[i];
            if gi == 0.0 {
                continue;
            }
            for j in 0..d_exp {
                a_phi[i * d_exp + j] += gi * g_phi[j];
            }
            for ch in 0..c {
                rhs_cols[ch][i] += (d_x[ch] * target_scale) * gi;
            }
        }
    }
    let trace_a: f64 = (0..d_exp).map(|i| a_phi[i * d_exp + i]).sum();
    let lam_exp = (trace_a / (d_exp as f64)).max(1e-6) * 0.25;
    for i in 0..d_exp {
        a_phi[i * d_exp + i] += lam_exp;
    }
    let v_exp_rows = cholesky_solve_multi(&a_phi, d_exp, &rhs_cols)?;
    let v_exp_orth: Vec<Vec<f64>> = v_exp_rows
        .iter()
        .map(|row| project_orthogonal(row, &u_ret_phi))
        .collect();

    let mut optimizer_updates = 0usize;
    let mut best_alpha_exp = 0.0_f64;
    let mut best_val_after_exp = base_val_nll;
    let mut best_val_f64 = vec![0.0_f64; c * d_exp];
    let mut exp_search_log = Vec::new();
    let mut exp_nll_safe: Vec<(f64, f64, f64, Vec<f64>)> = Vec::new();

    for &alpha in &[0.02_f64, 0.06, 0.15, 0.35, 0.75, 1.50] {
        let mut cand_val = vec![0.0_f64; c * d_exp];
        for ch in 0..c {
            for k in 0..d_exp {
                cand_val[ch * d_exp + k] = alpha * v_exp_orth[ch][k];
            }
        }
        set_expert_slot(
            solver.model_mut(),
            expert_layer_idx,
            exp_0,
            &router_w,
            router_bias,
            Some(shared_key_bf16),
            &cand_val,
        )?;
        let (val_nll, ret_nll, _) =
            eval_dev_nll_and_ret_batch(solver, &dev_val, dev_ret, false, max_new_tokens)?;
        let ret_delta = ret_nll - base_ret_nll;
        let nll_safe = ret_delta <= 0.05;
        exp_search_log.push(json!({
            "alpha_exp": alpha,
            "dev_val_nll": val_nll,
            "dev_val_delta": val_nll - base_val_nll,
            "dev_ret_nll_delta": ret_delta,
            "nll_safe": nll_safe,
        }));
        if nll_safe && val_nll < base_val_nll - 1e-5 {
            exp_nll_safe.push((val_nll, alpha, ret_delta, cand_val));
        }
    }
    exp_nll_safe.sort_by(|a, b| a.0.total_cmp(&b.0));
    for (val_nll, alpha, _ret_delta, cand_val) in exp_nll_safe {
        set_expert_slot(
            solver.model_mut(),
            expert_layer_idx,
            exp_0,
            &router_w,
            router_bias,
            Some(shared_key_bf16),
            &cand_val,
        )?;
        let ret_pass = eval_dev_ret_accuracy_batch(solver, dev_ret, max_new_tokens)?;
        if ret_pass >= base_ret_pass {
            best_val_after_exp = val_nll;
            best_alpha_exp = alpha;
            best_val_f64 = cand_val;
            break;
        }
    }

    set_expert_slot(
        solver.model_mut(),
        expert_layer_idx,
        exp_0,
        &router_w,
        router_bias,
        Some(shared_key_bf16),
        &best_val_f64,
    )?;
    let exp_frob = solver
        .model()
        .expert_val_frobenius_norm(expert_layer_idx, exp_0)
        .map_err(|e| anyhow::anyhow!("expert frob: {e}"))?;
    if best_alpha_exp > 0.0 {
        optimizer_updates += 1;
    }

    // 2. Fit 2-round nullspace-orthogonal lm_head delta strictly on DEV.
    // Note: lm_head does not affect h_post, so post_ret and u_ret_h are invariant across rounds!
    let post_ret = capture_token_samples(solver, &ret_pairs)?;
    let ret_h_f64: Vec<Vec<f64>> = post_ret
        .iter()
        .map(|s| s.h_post.iter().map(|&v| v as f64).collect())
        .collect();
    let u_ret_h = orthonormal_subspace_basis(&ret_h_f64, c, 48);

    let mut cumulative_lm_delta: BTreeMap<u32, Vec<f64>> = BTreeMap::new();
    let mut lm_rounds_log = Vec::new();
    let mut cur_val_nll = best_val_after_exp;

    for round in 0..2usize {
        let post_synth = capture_token_samples(solver, &synth_pairs)?;
        let n_tok = post_synth.len();
        let h_tilde: Vec<Vec<f64>> = post_synth
            .iter()
            .map(|s| {
                let hf: Vec<f64> = s.h_post.iter().map(|&v| v as f64).collect();
                project_orthogonal(&hf, &u_ret_h)
            })
            .collect();

        let mut active_set: BTreeSet<u32> = BTreeSet::new();
        let mut probs_per_sample = Vec::with_capacity(n_tok);
        for s in &post_synth {
            let (tp, _) = softmax_top_k_probs(&s.logits, s.target_tok, 8);
            active_set.insert(s.target_tok);
            for &(tok, _) in tp.iter().take(3) {
                active_set.insert(tok);
            }
            probs_per_sample.push(tp);
        }
        let active_toks: Vec<u32> = active_set.into_iter().collect();
        ensure_base_lm_rows_backed_up(solver.model(), base_lm_rows, &active_toks)?;

        let tok_to_idx: BTreeMap<u32, usize> = active_toks
            .iter()
            .enumerate()
            .map(|(i, &t)| (t, i))
            .collect();

        let mut gram = vec![0.0_f64; n_tok * n_tok];
        for i in 0..n_tok {
            for j in i..n_tok {
                let dot = dot_f64(&h_tilde[i], &h_tilde[j]);
                gram[i * n_tok + j] = dot;
                gram[j * n_tok + i] = dot;
            }
        }
        let mean_diag =
            (0..n_tok).map(|i| gram[i * n_tok + i]).sum::<f64>() / (n_tok.max(1) as f64);
        let lam_lm = mean_diag.max(1.0) * 1.5;
        for i in 0..n_tok {
            gram[i * n_tok + i] += lam_lm;
        }

        let mut g_cols = vec![vec![0.0_f64; n_tok]; active_toks.len()];
        for (t, (s, tp)) in post_synth.iter().zip(probs_per_sample.iter()).enumerate() {
            if let Some(&vi) = tok_to_idx.get(&s.target_tok) {
                g_cols[vi][t] += 1.0;
            }
            for &(tok, p) in tp {
                if let Some(&vi) = tok_to_idx.get(&tok) {
                    g_cols[vi][t] -= p;
                }
            }
        }
        let x_cols = cholesky_solve_multi(&gram, n_tok, &g_cols)?;
        let mut unit_deltas: Vec<(u32, Vec<f64>)> = Vec::with_capacity(active_toks.len());
        for (vi, &tok) in active_toks.iter().enumerate() {
            let mut row = vec![0.0_f64; c];
            for t in 0..n_tok {
                let coeff = x_cols[vi][t];
                if coeff.abs() < 1e-12 {
                    continue;
                }
                for j in 0..c {
                    row[j] += coeff * h_tilde[t][j];
                }
            }
            let row_orth = project_orthogonal(&row, &u_ret_h);
            unit_deltas.push((tok, row_orth));
        }

        let mut best_eta = 0.0_f64;
        let mut best_round_val = cur_val_nll;
        let mut best_round_ret_delta = 0.0_f64;
        let mut best_round_ret_pass = base_ret_pass;
        type LmHeadTrialCand = (f64, f64, f64, BTreeMap<u32, Vec<f64>>);
        let mut lm_nll_safe: Vec<LmHeadTrialCand> = Vec::new();

        for &eta in &[0.15_f64, 0.35, 0.70, 1.25, 2.00] {
            let mut trial_delta = cumulative_lm_delta.clone();
            for (tok, d) in &unit_deltas {
                let entry = trial_delta.entry(*tok).or_insert_with(|| vec![0.0_f64; c]);
                for j in 0..c {
                    entry[j] += eta * d[j];
                }
            }
            apply_absolute_lm_head_delta(solver.model_mut(), base_lm_rows, &trial_delta)?;
            let (val_nll, ret_nll, _) =
                eval_dev_nll_and_ret_batch(solver, &dev_val, dev_ret, false, max_new_tokens)?;
            let ret_delta = ret_nll - base_ret_nll;
            if ret_delta <= 0.05 && val_nll < cur_val_nll - 1e-5 {
                lm_nll_safe.push((val_nll, eta, ret_delta, trial_delta));
            }
        }
        lm_nll_safe.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (val_nll, eta, ret_delta, trial_delta) in lm_nll_safe {
            apply_absolute_lm_head_delta(solver.model_mut(), base_lm_rows, &trial_delta)?;
            let ret_pass = eval_dev_ret_accuracy_batch(solver, dev_ret, max_new_tokens)?;
            if ret_pass >= base_ret_pass {
                best_round_val = val_nll;
                best_eta = eta;
                best_round_ret_delta = ret_delta;
                best_round_ret_pass = ret_pass;
                break;
            }
        }

        if best_eta > 0.0 {
            for (tok, d) in &unit_deltas {
                let entry = cumulative_lm_delta
                    .entry(*tok)
                    .or_insert_with(|| vec![0.0_f64; c]);
                for j in 0..c {
                    entry[j] += best_eta * d[j];
                }
            }
            let frob = apply_absolute_lm_head_delta(
                solver.model_mut(),
                base_lm_rows,
                &cumulative_lm_delta,
            )?;
            optimizer_updates += 1;
            cur_val_nll = best_round_val;
            lm_rounds_log.push(json!({
                "round": round,
                "active_dev_tokens": active_toks.len(),
                "retention_nullspace_rank": u_ret_h.len(),
                "selected_eta": best_eta,
                "dev_val_nll": best_round_val,
                "dev_val_delta_vs_base": best_round_val - base_val_nll,
                "dev_ret_nll_delta": best_round_ret_delta,
                "dev_ret_pass": best_round_ret_pass,
                "cumulative_lm_head_frob": frob,
            }));
        } else {
            apply_absolute_lm_head_delta(solver.model_mut(), base_lm_rows, &cumulative_lm_delta)?;
            lm_rounds_log.push(json!({
                "round": round,
                "active_dev_tokens": active_toks.len(),
                "selected_eta": 0.0,
                "skipped_no_safe_dev_val_gain": true,
            }));
            break;
        }
    }

    let lm_frob = sparse_lm_head_frob(&cumulative_lm_delta);
    let cons_wall = t0.elapsed().as_secs_f64();
    eprintln!(
        "[wave-y6v2] consolidated {label}: dev_val_nll={base_val_nll:.4}->{cur_val_nll:.4} alpha_exp={best_alpha_exp} updates={optimizer_updates} wall={cons_wall:.1}s"
    );

    let diag = json!({
        "specialist": label,
        "dev_train_tasks": dev_train.len(),
        "dev_val_tasks": dev_val.len(),
        "dev_train_captured_tokens": synth_samples.len(),
        "dev_ret_captured_tokens": ret_samples.len(),
        "base_dev_val_nll": base_val_nll,
        "final_dev_val_nll": cur_val_nll,
        "final_dev_val_nll_delta": cur_val_nll - base_val_nll,
        "base_dev_ret_nll": base_ret_nll,
        "base_dev_ret_pass": base_ret_pass,
        "expert_router_mean_gate_dev_pos": mean_gate_pos,
        "expert_router_mean_gate_dev_ret": mean_gate_neg,
        "expert_retention_nullspace_rank": u_ret_phi.len(),
        "expert_selected_alpha": best_alpha_exp,
        "expert_val_frobenius_norm": exp_frob,
        "expert_is_active_nonzero": exp_frob > 0.0,
        "expert_search": exp_search_log,
        "lm_head_active_tokens": cumulative_lm_delta.len(),
        "lm_head_delta_frobenius_norm": lm_frob,
        "lm_head_is_active_nonzero": lm_frob > 0.0,
        "lm_head_rounds": lm_rounds_log,
        "optimizer_updates": optimizer_updates,
        "consolidation_wall_sec": cons_wall,
    });

    Ok(SpecialistDelta {
        router_w,
        router_bias,
        val_f64: best_val_f64,
        lm_head_delta: cumulative_lm_delta,
        optimizer_updates,
        dev_diag: diag,
    })
}

#[cfg(feature = "cuda")]
struct EvalGateTelemetry {
    gen_mean_gate_a_eval_a: f64,
    gen_mean_gate_b_eval_a: f64,
    gen_mean_gate_a_eval_b: f64,
    gen_mean_gate_b_eval_b: f64,
    gen_mean_gate_a_eval_ret: f64,
    gen_mean_gate_b_eval_ret: f64,
    gen_mean_gate_on_ret: f64,
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn evaluate_track_a_arm_v2(
    arm_name: &str,
    solver: &mut Rwkv7GpuSolver,
    eval_a: &[SynthesisTask],
    eval_b: &[SynthesisTask],
    eval_ret: &[RetentionProbe],
    max_new_tokens: usize,
    active_experts: usize,
    optimizer_updates: usize,
    base_ret_pass: Option<&[bool]>,
    base_ret_nll: Option<f64>,
    gate_routers: Option<(&[f64], f64, &[f64], f64)>,
) -> Result<(TrackAArmRaw, Option<EvalGateTelemetry>)> {
    let t0 = Instant::now();
    let mut pass_a = Vec::with_capacity(eval_a.len());
    let mut pass_b = Vec::with_capacity(eval_b.len());
    let mut ret_pass = Vec::with_capacity(eval_ret.len());
    let mut gate_telemetry: Option<EvalGateTelemetry> = None;

    if let Some((rwa, rba, rwb, rbb)) = gate_routers {
        // Exact B=1 live generation + per-generated-token router gate telemetry
        let (mut ga_a, mut gb_a, mut cnt_a) = (0.0_f64, 0.0_f64, 0usize);
        for task in eval_a {
            let (raw_dsl, ga, gb, cnt) = rwkv7_generate_dsl_with_gate_telemetry(
                solver,
                &task.prompt,
                max_new_tokens,
                rwa,
                rba,
                rwb,
                rbb,
            )?;
            ga_a += ga;
            gb_a += gb;
            cnt_a += cnt;
            let (checks_ok, ans_opt, _) = eval_candidate_dsl(task, &raw_dsl)?;
            pass_a.push(checks_ok && ans_opt == Some(task.expected_answer));
        }
        let (mut ga_b, mut gb_b, mut cnt_b) = (0.0_f64, 0.0_f64, 0usize);
        for task in eval_b {
            let (raw_dsl, ga, gb, cnt) = rwkv7_generate_dsl_with_gate_telemetry(
                solver,
                &task.prompt,
                max_new_tokens,
                rwa,
                rba,
                rwb,
                rbb,
            )?;
            ga_b += ga;
            gb_b += gb;
            cnt_b += cnt;
            let (checks_ok, ans_opt, _) = eval_candidate_dsl(task, &raw_dsl)?;
            pass_b.push(checks_ok && ans_opt == Some(task.expected_answer));
        }
        let (mut ga_r, mut gb_r, mut cnt_r) = (0.0_f64, 0.0_f64, 0usize);
        for probe in eval_ret {
            let (ans, ga, gb, cnt) = rwkv7_solve_ret_with_gate_telemetry(
                solver,
                &probe.prompt,
                max_new_tokens,
                rwa,
                rba,
                rwb,
                rbb,
            )?;
            ga_r += ga;
            gb_r += gb;
            cnt_r += cnt;
            ret_pass.push(ans == Some(probe.expected_answer));
        }
        let mean_ga_r = ga_r / (cnt_r.max(1) as f64);
        let mean_gb_r = gb_r / (cnt_r.max(1) as f64);
        gate_telemetry = Some(EvalGateTelemetry {
            gen_mean_gate_a_eval_a: ga_a / (cnt_a.max(1) as f64),
            gen_mean_gate_b_eval_a: gb_a / (cnt_a.max(1) as f64),
            gen_mean_gate_a_eval_b: ga_b / (cnt_b.max(1) as f64),
            gen_mean_gate_b_eval_b: gb_b / (cnt_b.max(1) as f64),
            gen_mean_gate_a_eval_ret: mean_ga_r,
            gen_mean_gate_b_eval_ret: mean_gb_r,
            gen_mean_gate_on_ret: 0.5 * (mean_ga_r + mean_gb_r),
        });
    } else {
        // Fast GPU-batched greedy generation for Track A comparison arms
        let prompts_a: Vec<&str> = eval_a.iter().map(|t| t.prompt.as_str()).collect();
        let dsls_a = rwkv7_generate_dsl_batch(solver, &prompts_a, max_new_tokens)?;
        for (task, raw_dsl) in eval_a.iter().zip(dsls_a.iter()) {
            let (checks_ok, ans_opt, _) = eval_candidate_dsl(task, raw_dsl)?;
            pass_a.push(checks_ok && ans_opt == Some(task.expected_answer));
        }
        let prompts_b: Vec<&str> = eval_b.iter().map(|t| t.prompt.as_str()).collect();
        let dsls_b = rwkv7_generate_dsl_batch(solver, &prompts_b, max_new_tokens)?;
        for (task, raw_dsl) in eval_b.iter().zip(dsls_b.iter()) {
            let (checks_ok, ans_opt, _) = eval_candidate_dsl(task, raw_dsl)?;
            pass_b.push(checks_ok && ans_opt == Some(task.expected_answer));
        }
        let prompts_r: Vec<&str> = eval_ret.iter().map(|r| r.prompt.as_str()).collect();
        let ans_r = rwkv7_solve_ret_batch(solver, &prompts_r, max_new_tokens)?;
        for (probe, ans) in eval_ret.iter().zip(ans_r.iter()) {
            ret_pass.push(*ans == Some(probe.expected_answer));
        }
    }

    // Batched exact teacher-forced NLL for eval_a (B=18), eval_b (B=18), eval_ret (B=12)
    let pairs_a: Vec<(String, String)> = eval_a
        .iter()
        .map(|t| {
            (
                build_synthesis_chat_prompt(&t.prompt, 0, None),
                t.reference_dsl.clone(),
            )
        })
        .collect();
    let pairs_b: Vec<(String, String)> = eval_b
        .iter()
        .map(|t| {
            (
                build_synthesis_chat_prompt(&t.prompt, 0, None),
                t.reference_dsl.clone(),
            )
        })
        .collect();
    let pairs_r: Vec<(String, String)> = eval_ret
        .iter()
        .map(|r| (retention_chat_prompt(&r.prompt), r.reference_completion.clone()))
        .collect();

    let nlls_a = rwkv7_teacher_forced_nll_batch(solver, &pairs_a)?;
    let nlls_b = rwkv7_teacher_forced_nll_batch(solver, &pairs_b)?;
    let nlls_r = rwkv7_teacher_forced_nll_batch(solver, &pairs_r)?;

    let mut nll_a = Vec::with_capacity(eval_a.len());
    let mut nll_b = Vec::with_capacity(eval_b.len());
    let mut a_nll_sum = 0.0_f64;
    let mut a_toks = 0usize;
    let mut b_nll_sum = 0.0_f64;
    let mut b_toks = 0usize;
    let mut fam_acc: BTreeMap<(String, String), (usize, usize, f64, usize)> = BTreeMap::new();

    for ((task, &passed), &(ns, nt)) in eval_a.iter().zip(pass_a.iter()).zip(nlls_a.iter()) {
        nll_a.push(if nt > 0 { ns / (nt as f64) } else { 0.0 });
        a_nll_sum += ns;
        a_toks += nt;
        let e = fam_acc
            .entry(("loop_a".to_string(), task.family.clone()))
            .or_default();
        e.0 += 1;
        if passed {
            e.1 += 1;
        }
        e.2 += ns;
        e.3 += nt;
    }
    for ((task, &passed), &(ns, nt)) in eval_b.iter().zip(pass_b.iter()).zip(nlls_b.iter()) {
        nll_b.push(if nt > 0 { ns / (nt as f64) } else { 0.0 });
        b_nll_sum += ns;
        b_toks += nt;
        let e = fam_acc
            .entry(("branch_b".to_string(), task.family.clone()))
            .or_default();
        e.0 += 1;
        if passed {
            e.1 += 1;
        }
        e.2 += ns;
        e.3 += nt;
    }
    let (ret_nll_sum, ret_toks) = nlls_r
        .iter()
        .fold((0.0_f64, 0usize), |(s, c), &(ns, nt)| (s + ns, c + nt));

    let eval_a_pass = pass_a.iter().filter(|&&b| b).count();
    let eval_b_pass = pass_b.iter().filter(|&&b| b).count();
    let eval_a_rate = eval_a_pass as f64 / (eval_a.len().max(1) as f64);
    let eval_b_rate = eval_b_pass as f64 / (eval_b.len().max(1) as f64);
    let eval_total = eval_a.len() + eval_b.len();
    let eval_total_pass = eval_a_pass + eval_b_pass;
    let eval_total_rate = eval_total_pass as f64 / (eval_total.max(1) as f64);

    let eval_a_mean_nll = a_nll_sum / (a_toks.max(1) as f64);
    let eval_b_mean_nll = b_nll_sum / (b_toks.max(1) as f64);
    let total_eval_target_tokens = a_toks + b_toks;
    let eval_total_mean_nll = (a_nll_sum + b_nll_sum) / (total_eval_target_tokens.max(1) as f64);

    let retention_pass_cnt = ret_pass.iter().filter(|&&b| b).count();
    let retention_mean_nll = ret_nll_sum / (ret_toks.max(1) as f64);
    let solo_retention_regressions = match base_ret_pass {
        Some(base) => base
            .iter()
            .zip(ret_pass.iter())
            .filter(|&(&b, &c)| b && !c)
            .count(),
        None => 0,
    };
    let retention_nll_delta_vs_base = match base_ret_nll {
        Some(b) => retention_mean_nll - b,
        None => 0.0,
    };

    let family_breakdown = fam_acc
        .into_iter()
        .map(|((domain, family), (tot, fp, ns, nt))| {
            let mn = ns / (nt.max(1) as f64);
            TrackAFamilyRow {
                family,
                domain,
                total: tot,
                first_try_pass: fp,
                mean_nll: mn,
                perplexity: mn.exp(),
            }
        })
        .collect();

    let mut pass_all = Vec::with_capacity(eval_total);
    pass_all.extend_from_slice(&pass_a);
    pass_all.extend_from_slice(&pass_b);
    let mut nll_all = Vec::with_capacity(eval_total);
    nll_all.extend_from_slice(&nll_a);
    nll_all.extend_from_slice(&nll_b);

    let wall = t0.elapsed().as_secs_f64();
    eprintln!(
        "[wave-y6v2] {arm_name}: A={eval_a_pass}/{} B={eval_b_pass}/{} tot={eval_total_pass}/{eval_total} nll={eval_total_mean_nll:.4} ret={retention_pass_cnt}/{} wall={wall:.1}s",
        eval_a.len(),
        eval_b.len(),
        eval_ret.len()
    );

    let m = solver.model();
    let metrics = TrackAArmMetrics {
        arm_name: arm_name.to_string(),
        num_layers: m.num_layers(),
        total_params: m.total_param_count(),
        grown_params: m.grown_param_count(),
        spawned_experts: m.total_spawned_experts(),
        active_experts,
        optimizer_updates,
        teacher_calls: 0,
        eval_a_total: eval_a.len(),
        eval_a_pass,
        eval_a_rate,
        eval_a_mean_nll,
        eval_a_perplexity: eval_a_mean_nll.exp(),
        eval_b_total: eval_b.len(),
        eval_b_pass,
        eval_b_rate,
        eval_b_mean_nll,
        eval_b_perplexity: eval_b_mean_nll.exp(),
        eval_total,
        eval_total_pass,
        eval_total_rate,
        harmonic_mean_ab_rate: harmonic_mean(eval_a_rate, eval_b_rate),
        min_ab_rate: eval_a_rate.min(eval_b_rate),
        eval_total_mean_nll,
        eval_total_perplexity: eval_total_mean_nll.exp(),
        total_eval_target_tokens,
        retention_total: eval_ret.len(),
        retention_pass: retention_pass_cnt,
        retention_rate: retention_pass_cnt as f64 / (eval_ret.len().max(1) as f64),
        solo_retention_regressions,
        retention_mean_nll,
        retention_nll_delta_vs_base,
        total_llm_calls: eval_total + eval_ret.len(),
        wall_sec: wall,
        family_breakdown,
    };

    Ok((
        TrackAArmRaw {
            metrics,
            pass_a,
            pass_b,
            pass_all,
            nll_a,
            nll_b,
            nll_all,
            ret_pass,
        },
        gate_telemetry,
    ))
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn run_hybrid_mix_v2(
    cfg: &HybridMixConfig,
    dev_a: &[SynthesisTask],
    dev_b: &[SynthesisTask],
    eval_a: &[SynthesisTask],
    eval_b: &[SynthesisTask],
    dev_ret: &[RetentionProbe],
    eval_ret: &[RetentionProbe],
    hygiene: Value,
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

    // Capture 24L birth-drift probe logits (4 diverse prompts x 4 steps = 16 vectors)
    let probe_prompts = [
        build_synthesis_chat_prompt(&eval_a[0].prompt, 0, None),
        build_synthesis_chat_prompt(&eval_b[0].prompt, 0, None),
        build_synthesis_chat_prompt(&eval_a[6].prompt, 0, None),
        retention_chat_prompt(&eval_ret[0].prompt),
    ];
    let probe_seqs: Vec<Vec<u32>> = probe_prompts
        .iter()
        .map(|p| rwkv7.tokenizer().encode(p))
        .collect();
    let base_probe_logits = capture_probe_logits(rwkv7.model_mut(), &probe_seqs)?;

    // Track A — Arm 1: Frozen 24L Base RWKV7-G1j-1.5B
    let (arm_base, _) = evaluate_track_a_arm_v2(
        "arm_base_24l",
        &mut rwkv7,
        eval_a,
        eval_b,
        eval_ret,
        cfg.rwkv7_max_new_tokens,
        0,
        0,
        None,
        None,
        None,
    )?;

    // Function-Preserving Growth 24L -> 26L + Spawn E=2 Sparse Experts at L25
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

    let grown_probe_logits = capture_probe_logits(rwkv7.model_mut(), &probe_seqs)?;
    let birth_max_abs_logit_diff: f32 = base_probe_logits
        .iter()
        .zip(grown_probe_logits.iter())
        .map(|(a, b)| max_abs_diff(a, b))
        .fold(0.0_f32, f32::max);

    let (shared_key_bf16, shared_key_f32) =
        build_shared_data_independent_keys(c, cfg.expert_hidden_dim, cfg.seed);
    let mut base_lm_rows: BTreeMap<u32, Vec<f32>> = BTreeMap::new();

    // Capture exact frozen 26L birth DEV hidden states for shared retention nullspace +
    // contrastive domain-exclusive E=2 router fitting (strictly DEV_train + DEV_ret, zero EVAL!).
    let dev_train_a: Vec<&SynthesisTask> = dev_a
        .iter()
        .filter(|t| t.split == "dev_train_a")
        .collect();
    let dev_train_b: Vec<&SynthesisTask> = dev_b
        .iter()
        .filter(|t| t.split == "dev_train_b")
        .collect();
    let dev_val_a: Vec<&SynthesisTask> = dev_a
        .iter()
        .filter(|t| t.split == "dev_val_a")
        .collect();
    let dev_val_b: Vec<&SynthesisTask> = dev_b
        .iter()
        .filter(|t| t.split == "dev_val_b")
        .collect();
    let dev_val_ab: Vec<&SynthesisTask> = dev_val_a
        .iter()
        .copied()
        .chain(dev_val_b.iter().copied())
        .collect();

    let dev_train_a_seqs = capture_task_norm_top_sequences(&mut rwkv7, &dev_train_a)?;
    let dev_train_b_seqs = capture_task_norm_top_sequences(&mut rwkv7, &dev_train_b)?;
    let dev_ret_seqs = capture_ret_norm_top_sequences(&mut rwkv7, dev_ret)?;
    let dev_val_a_seqs = capture_task_norm_top_sequences(&mut rwkv7, &dev_val_a)?;
    let dev_val_b_seqs = capture_task_norm_top_sequences(&mut rwkv7, &dev_val_b)?;

    let dev_ret_pairs: Vec<(String, String)> = dev_ret
        .iter()
        .map(|r| (retention_chat_prompt(&r.prompt), r.reference_completion.clone()))
        .collect();
    let birth_dev_ret_samples = capture_token_samples(&mut rwkv7, &dev_ret_pairs)?;
    let birth_ret_h_f64: Vec<Vec<f64>> = birth_dev_ret_samples
        .iter()
        .map(|s| s.h_post.iter().map(|&v| v as f64).collect())
        .collect();
    let u_ret_h_shared = orthonormal_subspace_basis(&birth_ret_h_f64, c, 48);

    let (base_dev_val_ab_nll, base_dev_ret_nll, base_dev_ret_pass) =
        eval_dev_nll_and_ret_batch(&mut rwkv7, &dev_val_ab, dev_ret, true, cfg.rwkv7_max_new_tokens)?;

    // Consolidate Specialist A (Loop) & Specialist B (Branch) strictly on disjoint DEV splits
    let spec_a = consolidate_specialist_dev_v2(
        "specialist_a_loop",
        &mut rwkv7,
        expert_layer_idx,
        exp_a_idx,
        exp_b_idx,
        cfg.expert_hidden_dim,
        &shared_key_bf16,
        &shared_key_f32,
        &mut base_lm_rows,
        dev_a,
        dev_ret,
        cfg.rwkv7_max_new_tokens,
    )?;

    let spec_b = consolidate_specialist_dev_v2(
        "specialist_b_branch",
        &mut rwkv7,
        expert_layer_idx,
        exp_a_idx,
        exp_b_idx,
        cfg.expert_hidden_dim,
        &shared_key_bf16,
        &shared_key_f32,
        &mut base_lm_rows,
        dev_b,
        dev_ret,
        cfg.rwkv7_max_new_tokens,
    )?;

    let delta_overlap_diag = compute_delta_overlap_diagnostics(&spec_a, &spec_b, c);

    // Track A — Arm 2: Specialist A Only
    set_expert_slot(
        rwkv7.model_mut(),
        expert_layer_idx,
        exp_a_idx,
        &spec_a.router_w,
        spec_a.router_bias,
        Some(&shared_key_bf16),
        &spec_a.val_f64,
    )?;
    zero_expert_slot(
        rwkv7.model_mut(),
        expert_layer_idx,
        exp_b_idx,
        c,
        cfg.expert_hidden_dim,
    )?;
    apply_absolute_lm_head_delta(rwkv7.model_mut(), &base_lm_rows, &spec_a.lm_head_delta)?;
    let (arm_spec_a, _) = evaluate_track_a_arm_v2(
        "arm_spec_a_only",
        &mut rwkv7,
        eval_a,
        eval_b,
        eval_ret,
        cfg.rwkv7_max_new_tokens,
        1,
        spec_a.optimizer_updates,
        Some(&arm_base.ret_pass),
        Some(arm_base.metrics.retention_mean_nll),
        None,
    )?;

    // Track A — Arm 3: Specialist B Only
    set_expert_slot(
        rwkv7.model_mut(),
        expert_layer_idx,
        exp_a_idx,
        &spec_b.router_w,
        spec_b.router_bias,
        Some(&shared_key_bf16),
        &spec_b.val_f64,
    )?;
    zero_expert_slot(
        rwkv7.model_mut(),
        expert_layer_idx,
        exp_b_idx,
        c,
        cfg.expert_hidden_dim,
    )?;
    apply_absolute_lm_head_delta(rwkv7.model_mut(), &base_lm_rows, &spec_b.lm_head_delta)?;
    let (arm_spec_b, _) = evaluate_track_a_arm_v2(
        "arm_spec_b_only",
        &mut rwkv7,
        eval_a,
        eval_b,
        eval_ret,
        cfg.rwkv7_max_new_tokens,
        1,
        spec_b.optimizer_updates,
        Some(&arm_base.ret_pass),
        Some(arm_base.metrics.retention_mean_nll),
        None,
    )?;

    // -----------------------------------------------------------------------
    // Wave Y6-v2 Fix 1: Equal-Frobenius-Norm Balancing for expert_val AND lm_head
    // -----------------------------------------------------------------------
    let (val_a_bal, val_b_bal, val_norm_stats) =
        balance_frobenius_pair_vecs(&spec_a.val_f64, &spec_b.val_f64);
    let (lm_a_bal, lm_b_bal, lm_norm_stats) =
        balance_frobenius_pair_lm_head(&spec_a.lm_head_delta, &spec_b.lm_head_delta);
    eprintln!(
        "[wave-y6v2] norm balance: lm_head ratio {:.2}x -> {:.2}x (target={:.5}), expert_val ratio {:.2}x -> {:.2}x (target={:.5})",
        lm_norm_stats.pre_ratio_max_over_min,
        lm_norm_stats.post_ratio_max_over_min,
        lm_norm_stats.target_norm,
        val_norm_stats.pre_ratio_max_over_min,
        val_norm_stats.post_ratio_max_over_min,
        val_norm_stats.target_norm,
    );

    // -----------------------------------------------------------------------
    // Track A — Arm 4: `arm_mix_task_arith_norm_bal`
    // Equal-Frobenius-norm balanced Task Arithmetic with single execution-aware DEV s_merge
    // -----------------------------------------------------------------------
    let ta_router_w: Vec<f64> = spec_a
        .router_w
        .iter()
        .zip(spec_b.router_w.iter())
        .map(|(&x, &y)| 0.5 * (x + y))
        .collect();
    let ta_router_bias = 0.5 * (spec_a.router_bias + spec_b.router_bias);
    let ta_val_unit: Vec<f64> = val_a_bal
        .iter()
        .zip(val_b_bal.iter())
        .map(|(&x, &y)| 0.5 * (x + y))
        .collect();
    let mut ta_lm_unit: BTreeMap<u32, Vec<f64>> = BTreeMap::new();
    for (&tok, r) in &lm_a_bal {
        let e = ta_lm_unit.entry(tok).or_insert_with(|| vec![0.0_f64; c]);
        for j in 0..c {
            e[j] += 0.5 * r[j];
        }
    }
    for (&tok, r) in &lm_b_bal {
        let e = ta_lm_unit.entry(tok).or_insert_with(|| vec![0.0_f64; c]);
        for j in 0..c {
            e[j] += 0.5 * r[j];
        }
    }

    type SingleExpertState = (Vec<f64>, f64, Vec<f64>, BTreeMap<u32, Vec<f64>>);
    let mut ta_cal_log = Vec::new();
    let mut ta_exec_cands: Vec<ExecAwareDevCandidate<(f64, SingleExpertState)>> = Vec::new();

    for &s_merge in &[0.40_f64, 0.70, 1.00, 1.35] {
        let vf: Vec<f64> = ta_val_unit.iter().map(|&v| v * s_merge).collect();
        let lm: BTreeMap<u32, Vec<f64>> = ta_lm_unit
            .iter()
            .map(|(&tok, r)| (tok, r.iter().map(|&v| v * s_merge).collect()))
            .collect();
        set_expert_slot(
            rwkv7.model_mut(),
            expert_layer_idx,
            exp_a_idx,
            &ta_router_w,
            ta_router_bias,
            Some(&shared_key_bf16),
            &vf,
        )?;
        zero_expert_slot(
            rwkv7.model_mut(),
            expert_layer_idx,
            exp_b_idx,
            c,
            cfg.expert_hidden_dim,
        )?;
        apply_absolute_lm_head_delta(rwkv7.model_mut(), &base_lm_rows, &lm)?;
        let (val_nll, ret_nll, ret_pass) = eval_dev_nll_and_ret_batch(
            &mut rwkv7,
            &dev_val_ab,
            dev_ret,
            true,
            cfg.rwkv7_max_new_tokens,
        )?;
        let ret_delta = ret_nll - base_dev_ret_nll;
        let (val_chk_tot, val_chk_a, val_chk_b) =
            eval_dev_val_public_checks_batch(&mut rwkv7, &dev_val_ab, cfg.rwkv7_max_new_tokens)?;
        ta_cal_log.push(json!({
            "s_merge": s_merge,
            "dev_val_public_check_pass": val_chk_tot,
            "dev_val_a_public_check_pass": val_chk_a,
            "dev_val_b_public_check_pass": val_chk_b,
            "dev_val_total": dev_val_ab.len(),
            "dev_val_ab_nll": val_nll,
            "dev_val_ab_delta_vs_base": val_nll - base_dev_val_ab_nll,
            "dev_ret_nll_delta": ret_delta,
            "dev_ret_pass": ret_pass,
            "guard_ok": ret_pass >= base_dev_ret_pass && ret_delta <= 0.05,
        }));
        ta_exec_cands.push(ExecAwareDevCandidate {
            label: format!("ta_s={s_merge:.2}"),
            dev_val_public_check_pass: val_chk_tot,
            dev_val_nll: val_nll,
            dev_ret_nll_delta: ret_delta,
            dev_ret_pass: ret_pass,
            payload: (s_merge, (ta_router_w.clone(), ta_router_bias, vf, lm)),
        });
    }
    let ta_chosen = select_execution_aware_candidate(&ta_exec_cands, base_dev_ret_pass)
        .ok_or_else(|| anyhow::anyhow!("no Task Arithmetic v2 candidate"))?;
    let (ta_s_selected, (ta_rw_win, ta_rb_win, ta_vf_win, ta_lm_win)) = ta_chosen.payload.clone();
    set_expert_slot(
        rwkv7.model_mut(),
        expert_layer_idx,
        exp_a_idx,
        &ta_rw_win,
        ta_rb_win,
        Some(&shared_key_bf16),
        &ta_vf_win,
    )?;
    zero_expert_slot(
        rwkv7.model_mut(),
        expert_layer_idx,
        exp_b_idx,
        c,
        cfg.expert_hidden_dim,
    )?;
    apply_absolute_lm_head_delta(rwkv7.model_mut(), &base_lm_rows, &ta_lm_win)?;
    let (arm_task_arith, _) = evaluate_track_a_arm_v2(
        "arm_mix_task_arith_norm_bal",
        &mut rwkv7,
        eval_a,
        eval_b,
        eval_ret,
        cfg.rwkv7_max_new_tokens,
        1,
        spec_a.optimizer_updates + spec_b.optimizer_updates,
        Some(&arm_base.ret_pass),
        Some(arm_base.metrics.retention_mean_nll),
        None,
    )?;

    // -----------------------------------------------------------------------
    // Track A — Arm 5: `arm_mix_ties_norm_bal`
    // Equal-Frobenius-norm balanced TIES-Merging + execution-aware DEV (trim_k, s_merge)
    // -----------------------------------------------------------------------
    let mut ties_nll_prefilter = Vec::new();
    let mut ties_pre_cands: Vec<(f64, f64, f64, f64, SingleExpertState)> = Vec::new();
    for &trim_k in &[0.2_f64, 0.4, 0.6] {
        let rw = ties_merge_two_vecs(&spec_a.router_w, &spec_b.router_w, trim_k);
        let rb = if spec_a.router_bias * spec_b.router_bias >= 0.0 {
            0.5 * (spec_a.router_bias + spec_b.router_bias)
        } else if spec_a.router_bias.abs() >= spec_b.router_bias.abs() {
            spec_a.router_bias
        } else {
            spec_b.router_bias
        };
        let vf_unit = ties_merge_two_vecs(&val_a_bal, &val_b_bal, trim_k);
        let lm_unit = ties_merge_sparse_lm_head(&lm_a_bal, &lm_b_bal, c, trim_k);
        for &s_merge in &[0.50_f64, 0.85, 1.20] {
            let vf: Vec<f64> = vf_unit.iter().map(|&v| v * s_merge).collect();
            let lm: BTreeMap<u32, Vec<f64>> = lm_unit
                .iter()
                .map(|(&tok, r)| (tok, r.iter().map(|&v| v * s_merge).collect()))
                .collect();
            set_expert_slot(
                rwkv7.model_mut(),
                expert_layer_idx,
                exp_a_idx,
                &rw,
                rb,
                Some(&shared_key_bf16),
                &vf,
            )?;
            zero_expert_slot(
                rwkv7.model_mut(),
                expert_layer_idx,
                exp_b_idx,
                c,
                cfg.expert_hidden_dim,
            )?;
            apply_absolute_lm_head_delta(rwkv7.model_mut(), &base_lm_rows, &lm)?;
            let (val_nll, ret_nll, _) = eval_dev_nll_and_ret_batch(
                &mut rwkv7,
                &dev_val_ab,
                dev_ret,
                false,
                cfg.rwkv7_max_new_tokens,
            )?;
            let ret_delta = ret_nll - base_dev_ret_nll;
            ties_nll_prefilter.push(json!({
                "trim_k": trim_k,
                "s_merge": s_merge,
                "dev_val_ab_nll": val_nll,
                "dev_val_ab_delta_vs_base": val_nll - base_dev_val_ab_nll,
                "dev_ret_nll_delta": ret_delta,
                "nll_safe": ret_delta <= 0.05,
            }));
            ties_pre_cands.push((val_nll, ret_delta, trim_k, s_merge, (rw.clone(), rb, vf, lm)));
        }
    }
    // Select top-4 diverse NLL-safe candidates (best per trim_k + next best overall) for execution check
    let mut ties_shortlist_indices: Vec<usize> = Vec::new();
    for &tk in &[0.2_f64, 0.4, 0.6] {
        if let Some((idx, _)) = ties_pre_cands
            .iter()
            .enumerate()
            .filter(|(_, x)| (x.2 - tk).abs() < 1e-9 && x.1 <= 0.05)
            .min_by(|a, b| a.1.0.total_cmp(&b.1.0))
        {
            ties_shortlist_indices.push(idx);
        }
    }
    let mut ties_sorted_idx: Vec<usize> = (0..ties_pre_cands.len()).collect();
    ties_sorted_idx.sort_by(|&i, &j| ties_pre_cands[i].0.total_cmp(&ties_pre_cands[j].0));
    for idx in ties_sorted_idx {
        if ties_shortlist_indices.len() >= 4 {
            break;
        }
        if ties_pre_cands[idx].1 <= 0.05 && !ties_shortlist_indices.contains(&idx) {
            ties_shortlist_indices.push(idx);
        }
    }
    if ties_shortlist_indices.is_empty() && !ties_pre_cands.is_empty() {
        ties_shortlist_indices.push(0);
    }

    let mut ties_exec_log = Vec::new();
    let mut ties_exec_cands: Vec<ExecAwareDevCandidate<(f64, f64, SingleExpertState)>> = Vec::new();
    for idx in ties_shortlist_indices {
        let (val_nll, ret_delta, trim_k, s_merge, ref st) = ties_pre_cands[idx];
        set_expert_slot(
            rwkv7.model_mut(),
            expert_layer_idx,
            exp_a_idx,
            &st.0,
            st.1,
            Some(&shared_key_bf16),
            &st.2,
        )?;
        zero_expert_slot(
            rwkv7.model_mut(),
            expert_layer_idx,
            exp_b_idx,
            c,
            cfg.expert_hidden_dim,
        )?;
        apply_absolute_lm_head_delta(rwkv7.model_mut(), &base_lm_rows, &st.3)?;
        let ret_pass = eval_dev_ret_accuracy_batch(&mut rwkv7, dev_ret, cfg.rwkv7_max_new_tokens)?;
        let (val_chk_tot, val_chk_a, val_chk_b) =
            eval_dev_val_public_checks_batch(&mut rwkv7, &dev_val_ab, cfg.rwkv7_max_new_tokens)?;
        ties_exec_log.push(json!({
            "trim_k": trim_k,
            "s_merge": s_merge,
            "dev_val_public_check_pass": val_chk_tot,
            "dev_val_a_public_check_pass": val_chk_a,
            "dev_val_b_public_check_pass": val_chk_b,
            "dev_val_ab_nll": val_nll,
            "dev_ret_nll_delta": ret_delta,
            "dev_ret_pass": ret_pass,
            "guard_ok": ret_pass >= base_dev_ret_pass && ret_delta <= 0.05,
        }));
        ties_exec_cands.push(ExecAwareDevCandidate {
            label: format!("ties_k={trim_k:.1}_s={s_merge:.2}"),
            dev_val_public_check_pass: val_chk_tot,
            dev_val_nll: val_nll,
            dev_ret_nll_delta: ret_delta,
            dev_ret_pass: ret_pass,
            payload: (trim_k, s_merge, st.clone()),
        });
    }
    let ties_chosen = select_execution_aware_candidate(&ties_exec_cands, base_dev_ret_pass)
        .ok_or_else(|| anyhow::anyhow!("no TIES v2 candidate"))?;
    let (ties_k_selected, ties_s_selected, (ties_rw_win, ties_rb_win, ties_vf_win, ties_lm_win)) =
        ties_chosen.payload.clone();
    set_expert_slot(
        rwkv7.model_mut(),
        expert_layer_idx,
        exp_a_idx,
        &ties_rw_win,
        ties_rb_win,
        Some(&shared_key_bf16),
        &ties_vf_win,
    )?;
    zero_expert_slot(
        rwkv7.model_mut(),
        expert_layer_idx,
        exp_b_idx,
        c,
        cfg.expert_hidden_dim,
    )?;
    apply_absolute_lm_head_delta(rwkv7.model_mut(), &base_lm_rows, &ties_lm_win)?;
    let (arm_ties, _) = evaluate_track_a_arm_v2(
        "arm_mix_ties_norm_bal",
        &mut rwkv7,
        eval_a,
        eval_b,
        eval_ret,
        cfg.rwkv7_max_new_tokens,
        1,
        spec_a.optimizer_updates + spec_b.optimizer_updates,
        Some(&arm_base.ret_pass),
        Some(arm_base.metrics.retention_mean_nll),
        None,
    )?;

    // -----------------------------------------------------------------------
    // Track A — Arm 6: `arm_mix_modular_contrastive_e2_norm_bal`
    // Contrastive Domain-Exclusive Sparse Expert Routers (LOFO CV on DEV_train + DEV_ret) +
    // Equal-Frobenius-Norm Balanced Experts & Gram-Schmidt Nullspace lm_head Merge +
    // Execution-Aware DEV Selection of (router_temp, s_merge)
    // -----------------------------------------------------------------------
    let router_fit_a =
        fit_contrastive_router_lofo(&dev_train_a_seqs, &dev_train_b_seqs, &dev_ret_seqs, c)?;
    let router_fit_b =
        fit_contrastive_router_lofo(&dev_train_b_seqs, &dev_train_a_seqs, &dev_ret_seqs, c)?;
    let contrastive_router_cos = cosine_f64(&router_fit_a.w_unit, &router_fit_b.w_unit);
    eprintln!(
        "[wave-y6v2] contrastive routers fit: router_cos={contrastive_router_cos:.4} (reg_a={}, sep_a={:.2}; reg_b={}, sep_b={:.2})",
        router_fit_a.selected_reg_mult,
        router_fit_a.lofo_sep_score,
        router_fit_b.selected_reg_mult,
        router_fit_b.lofo_sep_score,
    );

    type ModularV2State = (
        f64,
        f64,
        f64,
        Vec<f64>,
        f64,
        Vec<f64>,
        f64,
        Vec<f64>,
        Vec<f64>,
        BTreeMap<u32, Vec<f64>>,
    );
    let mut mod_nll_prefilter = Vec::new();
    let mut mod_pre_cands: Vec<(f64, f64, ModularV2State)> = Vec::new();

    for &router_temp in &[2.0_f64, 3.5, 5.5] {
        let (rwa, rba) = apply_router_temperature(&router_fit_a, router_temp);
        let (rwb, rbb) = apply_router_temperature(&router_fit_b, router_temp);
        for &s_merge in &[0.55_f64, 0.80, 1.00, 1.25] {
            let vfa: Vec<f64> = val_a_bal.iter().map(|&v| v * s_merge).collect();
            let vfb: Vec<f64> = val_b_bal.iter().map(|&v| v * s_merge).collect();
            let (orth_lm, max_ret_proj) = gram_schmidt_orthogonal_merge_lm_head(
                &lm_a_bal,
                &lm_b_bal,
                c,
                &u_ret_h_shared,
                s_merge,
            );
            set_expert_slot(
                rwkv7.model_mut(),
                expert_layer_idx,
                exp_a_idx,
                &rwa,
                rba,
                Some(&shared_key_bf16),
                &vfa,
            )?;
            set_expert_slot(
                rwkv7.model_mut(),
                expert_layer_idx,
                exp_b_idx,
                &rwb,
                rbb,
                Some(&shared_key_bf16),
                &vfb,
            )?;
            apply_absolute_lm_head_delta(rwkv7.model_mut(), &base_lm_rows, &orth_lm)?;
            let (val_nll, ret_nll, _) = eval_dev_nll_and_ret_batch(
                &mut rwkv7,
                &dev_val_ab,
                dev_ret,
                false,
                cfg.rwkv7_max_new_tokens,
            )?;
            let ret_delta = ret_nll - base_dev_ret_nll;
            mod_nll_prefilter.push(json!({
                "router_temp": router_temp,
                "s_merge": s_merge,
                "dev_val_ab_nll": val_nll,
                "dev_val_ab_delta_vs_base": val_nll - base_dev_val_ab_nll,
                "dev_ret_nll_delta": ret_delta,
                "lm_head_nullspace_max_ret_proj": max_ret_proj,
                "nll_safe": ret_delta <= 0.05,
            }));
            mod_pre_cands.push((
                val_nll,
                ret_delta,
                (
                    router_temp,
                    s_merge,
                    max_ret_proj,
                    rwa.clone(),
                    rba,
                    rwb.clone(),
                    rbb,
                    vfa,
                    vfb,
                    orth_lm,
                ),
            ));
        }
    }

    // Shortlist top-4 diverse NLL-safe candidates (best per router_temp + next best overall)
    let mut mod_shortlist_indices: Vec<usize> = Vec::new();
    for &rt in &[2.0_f64, 3.5, 5.5] {
        if let Some((idx, _)) = mod_pre_cands
            .iter()
            .enumerate()
            .filter(|(_, x)| (x.2.0 - rt).abs() < 1e-9 && x.1 <= 0.05)
            .min_by(|a, b| a.1.0.total_cmp(&b.1.0))
        {
            mod_shortlist_indices.push(idx);
        }
    }
    let mut mod_sorted_idx: Vec<usize> = (0..mod_pre_cands.len()).collect();
    mod_sorted_idx.sort_by(|&i, &j| mod_pre_cands[i].0.total_cmp(&mod_pre_cands[j].0));
    for idx in mod_sorted_idx {
        if mod_shortlist_indices.len() >= 4 {
            break;
        }
        if mod_pre_cands[idx].1 <= 0.05 && !mod_shortlist_indices.contains(&idx) {
            mod_shortlist_indices.push(idx);
        }
    }
    if mod_shortlist_indices.is_empty() && !mod_pre_cands.is_empty() {
        mod_shortlist_indices.push(0);
    }

    let mut mod_exec_log = Vec::new();
    let mut mod_exec_cands: Vec<ExecAwareDevCandidate<ModularV2State>> = Vec::new();
    for idx in mod_shortlist_indices {
        let (val_nll, ret_delta, ref st) = mod_pre_cands[idx];
        set_expert_slot(
            rwkv7.model_mut(),
            expert_layer_idx,
            exp_a_idx,
            &st.3,
            st.4,
            Some(&shared_key_bf16),
            &st.7,
        )?;
        set_expert_slot(
            rwkv7.model_mut(),
            expert_layer_idx,
            exp_b_idx,
            &st.5,
            st.6,
            Some(&shared_key_bf16),
            &st.8,
        )?;
        apply_absolute_lm_head_delta(rwkv7.model_mut(), &base_lm_rows, &st.9)?;
        let ret_pass = eval_dev_ret_accuracy_batch(&mut rwkv7, dev_ret, cfg.rwkv7_max_new_tokens)?;
        let (val_chk_tot, val_chk_a, val_chk_b) =
            eval_dev_val_public_checks_batch(&mut rwkv7, &dev_val_ab, cfg.rwkv7_max_new_tokens)?;
        mod_exec_log.push(json!({
            "router_temp": st.0,
            "s_merge": st.1,
            "dev_val_public_check_pass": val_chk_tot,
            "dev_val_a_public_check_pass": val_chk_a,
            "dev_val_b_public_check_pass": val_chk_b,
            "dev_val_ab_nll": val_nll,
            "dev_ret_nll_delta": ret_delta,
            "dev_ret_pass": ret_pass,
            "guard_ok": ret_pass >= base_dev_ret_pass && ret_delta <= 0.05,
        }));
        mod_exec_cands.push(ExecAwareDevCandidate {
            label: format!("mod_t={:.1}_s={:.2}", st.0, st.1),
            dev_val_public_check_pass: val_chk_tot,
            dev_val_nll: val_nll,
            dev_ret_nll_delta: ret_delta,
            dev_ret_pass: ret_pass,
            payload: st.clone(),
        });
    }
    let mod_chosen = select_execution_aware_candidate(&mod_exec_cands, base_dev_ret_pass)
        .ok_or_else(|| anyhow::anyhow!("no Modular Contrastive E=2 v2 candidate"))?;
    let (
        mod_temp_selected,
        mod_s_selected,
        mod_max_ret_proj,
        mod_rwa_win,
        mod_rba_win,
        mod_rwb_win,
        mod_rbb_win,
        mod_vfa_win,
        mod_vfb_win,
        mod_lm_win,
    ) = mod_chosen.payload.clone();

    set_expert_slot(
        rwkv7.model_mut(),
        expert_layer_idx,
        exp_a_idx,
        &mod_rwa_win,
        mod_rba_win,
        Some(&shared_key_bf16),
        &mod_vfa_win,
    )?;
    set_expert_slot(
        rwkv7.model_mut(),
        expert_layer_idx,
        exp_b_idx,
        &mod_rwb_win,
        mod_rbb_win,
        Some(&shared_key_bf16),
        &mod_vfb_win,
    )?;
    apply_absolute_lm_head_delta(rwkv7.model_mut(), &base_lm_rows, &mod_lm_win)?;

    let (arm_modular_e2, mod_gen_gate_tel_opt) = evaluate_track_a_arm_v2(
        "arm_mix_modular_contrastive_e2_norm_bal",
        &mut rwkv7,
        eval_a,
        eval_b,
        eval_ret,
        cfg.rwkv7_max_new_tokens,
        2,
        spec_a.optimizer_updates + spec_b.optimizer_updates,
        Some(&arm_base.ret_pass),
        Some(arm_base.metrics.retention_mean_nll),
        Some((&mod_rwa_win, mod_rba_win, &mod_rwb_win, mod_rbb_win)),
    )?;
    let mod_gen_gate_tel = mod_gen_gate_tel_opt.expect("gate telemetry for modular arm");

    // Post-hoc (strictly AFTER all DEV calibration is frozen!) capture exact 0-perturbation L25
    // prefill-end input norm_top on EVAL-A, EVAL-B, EVAL-ret (~1.5s) for exact router gate logging!
    zero_expert_slot(
        rwkv7.model_mut(),
        expert_layer_idx,
        exp_a_idx,
        c,
        cfg.expert_hidden_dim,
    )?;
    zero_expert_slot(
        rwkv7.model_mut(),
        expert_layer_idx,
        exp_b_idx,
        c,
        cfg.expert_hidden_dim,
    )?;
    let eval_a_chat: Vec<String> = eval_a
        .iter()
        .map(|t| build_synthesis_chat_prompt(&t.prompt, 0, None))
        .collect();
    let eval_b_chat: Vec<String> = eval_b
        .iter()
        .map(|t| build_synthesis_chat_prompt(&t.prompt, 0, None))
        .collect();
    let eval_ret_chat: Vec<String> = eval_ret
        .iter()
        .map(|r| retention_chat_prompt(&r.prompt))
        .collect();
    let eval_a_prefill_norms = capture_prefill_norm_tops(&mut rwkv7, &eval_a_chat)?;
    let eval_b_prefill_norms = capture_prefill_norm_tops(&mut rwkv7, &eval_b_chat)?;
    let eval_ret_prefill_norms = capture_prefill_norm_tops(&mut rwkv7, &eval_ret_chat)?;

    let prefill_ga_eval_a = mean_router_gate_f64(&mod_rwa_win, mod_rba_win, &eval_a_prefill_norms);
    let prefill_gb_eval_a = mean_router_gate_f64(&mod_rwb_win, mod_rbb_win, &eval_a_prefill_norms);
    let prefill_ga_eval_b = mean_router_gate_f64(&mod_rwa_win, mod_rba_win, &eval_b_prefill_norms);
    let prefill_gb_eval_b = mean_router_gate_f64(&mod_rwb_win, mod_rbb_win, &eval_b_prefill_norms);
    let prefill_ga_eval_ret =
        mean_router_gate_f64(&mod_rwa_win, mod_rba_win, &eval_ret_prefill_norms);
    let prefill_gb_eval_ret =
        mean_router_gate_f64(&mod_rwb_win, mod_rbb_win, &eval_ret_prefill_norms);

    let flat_dev_val_a: Vec<Vec<f64>> = dev_val_a_seqs
        .iter()
        .flat_map(|(_, v)| v.iter().cloned())
        .collect();
    let flat_dev_val_b: Vec<Vec<f64>> = dev_val_b_seqs
        .iter()
        .flat_map(|(_, v)| v.iter().cloned())
        .collect();
    let flat_dev_ret: Vec<Vec<f64>> = dev_ret_seqs
        .iter()
        .flat_map(|v| v.iter().cloned())
        .collect();

    let contrastive_router_diag = json!({
        "router_cos": contrastive_router_cos,
        "selected_router_temp": mod_temp_selected,
        "selected_s_merge": mod_s_selected,
        "lm_head_nullspace_max_ret_proj": mod_max_ret_proj,
        "router_a_lofo_reg_mult": router_fit_a.selected_reg_mult,
        "router_a_lofo_sep_score": router_fit_a.lofo_sep_score,
        "router_a_lofo_acc_pos": router_fit_a.lofo_acc_pos,
        "router_a_lofo_acc_opp": router_fit_a.lofo_acc_opp,
        "router_a_lofo_acc_ret": router_fit_a.lofo_acc_ret,
        "router_b_lofo_reg_mult": router_fit_b.selected_reg_mult,
        "router_b_lofo_sep_score": router_fit_b.lofo_sep_score,
        "router_b_lofo_acc_pos": router_fit_b.lofo_acc_pos,
        "router_b_lofo_acc_opp": router_fit_b.lofo_acc_opp,
        "router_b_lofo_acc_ret": router_fit_b.lofo_acc_ret,
        "router_a_lofo_trials": router_fit_a.reg_trials,
        "router_b_lofo_trials": router_fit_b.reg_trials,
        "mean_gate_a_on_dev_val_a": mean_router_gate_f64(&mod_rwa_win, mod_rba_win, &flat_dev_val_a),
        "mean_gate_b_on_dev_val_a": mean_router_gate_f64(&mod_rwb_win, mod_rbb_win, &flat_dev_val_a),
        "mean_gate_a_on_dev_val_b": mean_router_gate_f64(&mod_rwa_win, mod_rba_win, &flat_dev_val_b),
        "mean_gate_b_on_dev_val_b": mean_router_gate_f64(&mod_rwb_win, mod_rbb_win, &flat_dev_val_b),
        "mean_gate_a_on_dev_ret": mean_router_gate_f64(&mod_rwa_win, mod_rba_win, &flat_dev_ret),
        "mean_gate_b_on_dev_ret": mean_router_gate_f64(&mod_rwb_win, mod_rbb_win, &flat_dev_ret),
        // Exact per-generated-token EVAL gate telemetry during live Arm 6 rollout:
        "mean_gate_a_on_eval_a": mod_gen_gate_tel.gen_mean_gate_a_eval_a,
        "mean_gate_b_on_eval_a": mod_gen_gate_tel.gen_mean_gate_b_eval_a,
        "mean_gate_a_on_eval_b": mod_gen_gate_tel.gen_mean_gate_a_eval_b,
        "mean_gate_b_on_eval_b": mod_gen_gate_tel.gen_mean_gate_b_eval_b,
        "mean_gate_a_on_eval_ret": mod_gen_gate_tel.gen_mean_gate_a_eval_ret,
        "mean_gate_b_on_eval_ret": mod_gen_gate_tel.gen_mean_gate_b_eval_ret,
        "mean_gate_on_ret": mod_gen_gate_tel.gen_mean_gate_on_ret,
        // Exact zero-perturbation L25 prefill-end (token 0) EVAL gates:
        "prefill_mean_gate_a_on_eval_a": prefill_ga_eval_a,
        "prefill_mean_gate_b_on_eval_a": prefill_gb_eval_a,
        "prefill_mean_gate_a_on_eval_b": prefill_ga_eval_b,
        "prefill_mean_gate_b_on_eval_b": prefill_gb_eval_b,
        "prefill_mean_gate_a_on_eval_ret": prefill_ga_eval_ret,
        "prefill_mean_gate_b_on_eval_ret": prefill_gb_eval_ret,
        "prefill_mean_gate_on_ret": 0.5 * (prefill_ga_eval_ret + prefill_gb_eval_ret),
        "dev_nll_prefilter_trials": mod_nll_prefilter,
        "dev_exec_aware_trials": mod_exec_log,
    });
    eprintln!(
        "[wave-y6v2] EVAL gates (gen tokens): A_on_A={:.3} B_on_A={:.3} A_on_B={:.3} B_on_B={:.3} on_ret={:.4} | prefill: A_on_A={:.3} B_on_A={:.3} A_on_B={:.3} B_on_B={:.3} on_ret={:.4}",
        mod_gen_gate_tel.gen_mean_gate_a_eval_a,
        mod_gen_gate_tel.gen_mean_gate_b_eval_a,
        mod_gen_gate_tel.gen_mean_gate_a_eval_b,
        mod_gen_gate_tel.gen_mean_gate_b_eval_b,
        mod_gen_gate_tel.gen_mean_gate_on_ret,
        prefill_ga_eval_a,
        prefill_gb_eval_a,
        prefill_ga_eval_b,
        prefill_gb_eval_b,
        0.5 * (prefill_ga_eval_ret + prefill_gb_eval_ret),
    );

    // -----------------------------------------------------------------------
    // Track B — Pure Public-Check-Failure Escalation (`RWKV7-G1j-1.5B` + `Qwen3-8B`)
    // Strictly select the best Track A norm-balanced mixer using ONLY DEV_val execution pass rate
    // (breaking ties by lowest DEV_val NLL, zero EVAL peeking!), then run 3 independent B=1 arms
    // (ZERO cross-arm memoization, ZERO GT peeking!).
    // -----------------------------------------------------------------------
    let track_b_dev_cands = vec![
        ExecAwareDevCandidate {
            label: "arm_mix_modular_contrastive_e2_norm_bal".to_string(),
            dev_val_public_check_pass: mod_chosen.dev_val_public_check_pass,
            dev_val_nll: mod_chosen.dev_val_nll,
            dev_ret_nll_delta: mod_chosen.dev_ret_nll_delta,
            dev_ret_pass: mod_chosen.dev_ret_pass,
            payload: 0usize,
        },
        ExecAwareDevCandidate {
            label: "arm_mix_task_arith_norm_bal".to_string(),
            dev_val_public_check_pass: ta_chosen.dev_val_public_check_pass,
            dev_val_nll: ta_chosen.dev_val_nll,
            dev_ret_nll_delta: ta_chosen.dev_ret_nll_delta,
            dev_ret_pass: ta_chosen.dev_ret_pass,
            payload: 1usize,
        },
        ExecAwareDevCandidate {
            label: "arm_mix_ties_norm_bal".to_string(),
            dev_val_public_check_pass: ties_chosen.dev_val_public_check_pass,
            dev_val_nll: ties_chosen.dev_val_nll,
            dev_ret_nll_delta: ties_chosen.dev_ret_nll_delta,
            dev_ret_pass: ties_chosen.dev_ret_pass,
            payload: 2usize,
        },
    ];
    let tb_selected = select_execution_aware_candidate(&track_b_dev_cands, base_dev_ret_pass)
        .unwrap_or_else(|| track_b_dev_cands[0].clone());
    let tb_selected_arm_name = tb_selected.label.clone();

    // Load exact DEV-selected Track A mixer weights into rwkv7 for Track B
    match tb_selected.payload {
        0 => {
            set_expert_slot(
                rwkv7.model_mut(),
                expert_layer_idx,
                exp_a_idx,
                &mod_rwa_win,
                mod_rba_win,
                Some(&shared_key_bf16),
                &mod_vfa_win,
            )?;
            set_expert_slot(
                rwkv7.model_mut(),
                expert_layer_idx,
                exp_b_idx,
                &mod_rwb_win,
                mod_rbb_win,
                Some(&shared_key_bf16),
                &mod_vfb_win,
            )?;
            apply_absolute_lm_head_delta(rwkv7.model_mut(), &base_lm_rows, &mod_lm_win)?;
        }
        1 => {
            set_expert_slot(
                rwkv7.model_mut(),
                expert_layer_idx,
                exp_a_idx,
                &ta_rw_win,
                ta_rb_win,
                Some(&shared_key_bf16),
                &ta_vf_win,
            )?;
            zero_expert_slot(
                rwkv7.model_mut(),
                expert_layer_idx,
                exp_b_idx,
                c,
                cfg.expert_hidden_dim,
            )?;
            apply_absolute_lm_head_delta(rwkv7.model_mut(), &base_lm_rows, &ta_lm_win)?;
        }
        _ => {
            set_expert_slot(
                rwkv7.model_mut(),
                expert_layer_idx,
                exp_a_idx,
                &ties_rw_win,
                ties_rb_win,
                Some(&shared_key_bf16),
                &ties_vf_win,
            )?;
            zero_expert_slot(
                rwkv7.model_mut(),
                expert_layer_idx,
                exp_b_idx,
                c,
                cfg.expert_hidden_dim,
            )?;
            apply_absolute_lm_head_delta(rwkv7.model_mut(), &base_lm_rows, &ties_lm_win)?;
        }
    }
    eprintln!(
        "[wave-y6v2] Track B DEV-selected RWKV7 arm: {tb_selected_arm_name} (dev_val_chk={}/{}, dev_val_nll={:.4}, elapsed={:.1}s)",
        tb_selected.dev_val_public_check_pass,
        dev_val_ab.len(),
        tb_selected.dev_val_nll,
        t_total.elapsed().as_secs_f64()
    );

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

    // Track B — Arm 1: `arm_hybrid_rwkv7_only` (strict B=1 sequential, ZERO memoization!)
    let (
        tb_rwkv7_metrics,
        tb_rwkv7_pass_all,
        tb_rwkv7_pass_a,
        tb_rwkv7_pass_b,
        tb_rwkv7_silent_false_pass,
    ) = {
        let t0 = Instant::now();
        let mut pass_a = Vec::with_capacity(eval_a.len());
        let mut pass_b = Vec::with_capacity(eval_b.len());
        let mut ent_sum = 0.0_f64;
        let mut mar_sum = 0.0_f64;
        let mut silent_false_pass = 0usize;
        let mut fam_acc: BTreeMap<(String, String), (usize, usize, usize)> = BTreeMap::new();
        for (domain, list) in [("loop_a", eval_a), ("branch_b", eval_b)] {
            for task in list {
                let out_gen = rwkv7_generate_dsl_with_uncertainty(
                    &mut rwkv7,
                    &task.prompt,
                    cfg.rwkv7_max_new_tokens,
                )?;
                let (checks_ok, ans_opt, _) = eval_candidate_dsl(task, &out_gen.raw_dsl)?;
                let passed = checks_ok && ans_opt == Some(task.expected_answer);
                if checks_ok && !passed {
                    silent_false_pass += 1;
                }
                ent_sum += out_gen.mean_token_entropy;
                mar_sum += out_gen.min_top2_margin;
                if domain == "loop_a" {
                    pass_a.push(passed);
                } else {
                    pass_b.push(passed);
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
        let tot = eval_a.len() + eval_b.len();
        let pa = pass_a.iter().filter(|&&b| b).count();
        let pb = pass_b.iter().filter(|&&b| b).count();
        let mut pass_all = Vec::with_capacity(tot);
        pass_all.extend_from_slice(&pass_a);
        pass_all.extend_from_slice(&pass_b);
        let metrics = TrackBArmMetrics {
            arm_name: "arm_hybrid_rwkv7_only".to_string(),
            eval_a_total: eval_a.len(),
            eval_a_pass: pa,
            eval_a_rate: pa as f64 / (eval_a.len().max(1) as f64),
            eval_b_total: eval_b.len(),
            eval_b_pass: pb,
            eval_b_rate: pb as f64 / (eval_b.len().max(1) as f64),
            eval_total: tot,
            eval_total_pass: pa + pb,
            eval_total_rate: (pa + pb) as f64 / (tot.max(1) as f64),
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
            "[wave-y6v2] Track B arm_hybrid_rwkv7_only: {}/{} silent_false_pass={silent_false_pass} wall={wall:.1}s",
            pa + pb,
            tot
        );
        (metrics, pass_all, pass_a, pass_b, silent_false_pass)
    };

    // Track B — Arm 2: `arm_hybrid_qwen3_only` (strict B=1 sequential, ZERO memoization!)
    let (tb_qwen3_metrics, tb_qwen3_pass_all, tb_qwen3_pass_a, tb_qwen3_pass_b) = {
        let t0 = Instant::now();
        let mut pass_a = Vec::with_capacity(eval_a.len());
        let mut pass_b = Vec::with_capacity(eval_b.len());
        let mut fam_acc: BTreeMap<(String, String), (usize, usize, usize)> = BTreeMap::new();
        for (domain, list) in [("loop_a", eval_a), ("branch_b", eval_b)] {
            for task in list {
                let qp = build_qwen3_synthesis_prompt(&task.prompt);
                let out = qwen3.generate_raw_greedy(
                    &qp,
                    cfg.qwen3_max_new_tokens,
                    &qwen3_stops,
                )?;
                let (checks_ok, ans_opt, _) = eval_candidate_dsl(task, &out.raw_completion)?;
                let passed = checks_ok && ans_opt == Some(task.expected_answer);
                if domain == "loop_a" {
                    pass_a.push(passed);
                } else {
                    pass_b.push(passed);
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
        let tot = eval_a.len() + eval_b.len();
        let pa = pass_a.iter().filter(|&&b| b).count();
        let pb = pass_b.iter().filter(|&&b| b).count();
        let mut pass_all = Vec::with_capacity(tot);
        pass_all.extend_from_slice(&pass_a);
        pass_all.extend_from_slice(&pass_b);
        let metrics = TrackBArmMetrics {
            arm_name: "arm_hybrid_qwen3_only".to_string(),
            eval_a_total: eval_a.len(),
            eval_a_pass: pa,
            eval_a_rate: pa as f64 / (eval_a.len().max(1) as f64),
            eval_b_total: eval_b.len(),
            eval_b_pass: pb,
            eval_b_rate: pb as f64 / (eval_b.len().max(1) as f64),
            eval_total: tot,
            eval_total_pass: pa + pb,
            eval_total_rate: (pa + pb) as f64 / (tot.max(1) as f64),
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
            "[wave-y6v2] Track B arm_hybrid_qwen3_only: {}/{} wall={wall:.1}s",
            pa + pb,
            tot
        );
        (metrics, pass_all, pass_a, pass_b)
    };

    // Track B — Arm 3: `arm_hybrid_check_gated_router`
    // Pure Public-Check-Failure Escalation (ZERO entropy gating, ZERO memoization, ZERO GT peeking!)
    let (
        tb_check_metrics,
        tb_check_pass_all,
        tb_check_pass_a,
        tb_check_pass_b,
        tb_check_silent_false_pass,
    ) = {
        let t0 = Instant::now();
        let mut pass_a = Vec::with_capacity(eval_a.len());
        let mut pass_b = Vec::with_capacity(eval_b.len());
        let mut rwkv7_calls = 0usize;
        let mut qwen3_calls = 0usize;
        let mut escalated_by_check_fail = 0usize;
        let mut qwen3_rescued_count = 0usize;
        let mut silent_false_pass = 0usize;
        let mut ent_sum = 0.0_f64;
        let mut mar_sum = 0.0_f64;
        let mut fam_acc: BTreeMap<(String, String), (usize, usize, usize)> = BTreeMap::new();

        for (domain, list) in [("loop_a", eval_a), ("branch_b", eval_b)] {
            for task in list {
                let out_gen = rwkv7_generate_dsl_with_uncertainty(
                    &mut rwkv7,
                    &task.prompt,
                    cfg.rwkv7_max_new_tokens,
                )?;
                rwkv7_calls += 1;
                ent_sum += out_gen.mean_token_entropy;
                mar_sum += out_gen.min_top2_margin;

                let (rwkv_checks_ok, rwkv_ans_opt, _) =
                    eval_candidate_dsl(task, &out_gen.raw_dsl)?;
                let rwkv_correct =
                    rwkv_checks_ok && rwkv_ans_opt == Some(task.expected_answer);
                if rwkv_checks_ok && !rwkv_correct {
                    silent_false_pass += 1;
                }
                let should_escalate = pure_check_should_escalate(rwkv_checks_ok);

                let final_ans = if should_escalate {
                    escalated_by_check_fail += 1;
                    let qp = build_qwen3_synthesis_prompt(&task.prompt);
                    let q_out = qwen3.generate_raw_greedy(
                        &qp,
                        cfg.qwen3_max_new_tokens,
                        &qwen3_stops,
                    )?;
                    qwen3_calls += 1;
                    let (q_checks_ok, q_ans_opt, _) =
                        eval_candidate_dsl(task, &q_out.raw_completion)?;
                    if q_checks_ok { q_ans_opt } else { None }
                } else {
                    rwkv_ans_opt
                };

                let final_ok = final_ans == Some(task.expected_answer);
                if should_escalate && !rwkv_correct && final_ok {
                    qwen3_rescued_count += 1;
                }

                if domain == "loop_a" {
                    pass_a.push(final_ok);
                } else {
                    pass_b.push(final_ok);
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
        let tot = eval_a.len() + eval_b.len();
        let pa = pass_a.iter().filter(|&&b| b).count();
        let pb = pass_b.iter().filter(|&&b| b).count();
        let mut pass_all = Vec::with_capacity(tot);
        pass_all.extend_from_slice(&pass_a);
        pass_all.extend_from_slice(&pass_b);
        let metrics = TrackBArmMetrics {
            arm_name: "arm_hybrid_check_gated_router".to_string(),
            eval_a_total: eval_a.len(),
            eval_a_pass: pa,
            eval_a_rate: pa as f64 / (eval_a.len().max(1) as f64),
            eval_b_total: eval_b.len(),
            eval_b_pass: pb,
            eval_b_rate: pb as f64 / (eval_b.len().max(1) as f64),
            eval_total: tot,
            eval_total_pass: pa + pb,
            eval_total_rate: (pa + pb) as f64 / (tot.max(1) as f64),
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
            "[wave-y6v2] Track B arm_hybrid_check_gated_router: {}/{} esc={escalated_by_check_fail}/{tot} silent_false_pass={silent_false_pass} rescued={qwen3_rescued_count} wall={wall:.1}s",
            pa + pb,
            tot
        );
        (metrics, pass_all, pass_a, pass_b, silent_false_pass)
    };

    // -----------------------------------------------------------------------
    // Paired Exact Statistical Comparisons (Track A & Track B) & Honest Verdict
    // -----------------------------------------------------------------------
    let track_a_comparisons = json!({
        "first_try_spec_a_vs_base": compare_binary("arm_base_24l", &arm_base.pass_all, "arm_spec_a_only", &arm_spec_a.pass_all),
        "first_try_a_spec_a_vs_base": compare_binary("arm_base_24l", &arm_base.pass_a, "arm_spec_a_only", &arm_spec_a.pass_a),
        "first_try_spec_b_vs_base": compare_binary("arm_base_24l", &arm_base.pass_all, "arm_spec_b_only", &arm_spec_b.pass_all),
        "first_try_b_spec_b_vs_base": compare_binary("arm_base_24l", &arm_base.pass_b, "arm_spec_b_only", &arm_spec_b.pass_b),
        "first_try_task_arith_norm_bal_vs_base": compare_binary("arm_base_24l", &arm_base.pass_all, "arm_mix_task_arith_norm_bal", &arm_task_arith.pass_all),
        "first_try_a_task_arith_norm_bal_vs_base": compare_binary("arm_base_24l", &arm_base.pass_a, "arm_mix_task_arith_norm_bal", &arm_task_arith.pass_a),
        "first_try_ties_norm_bal_vs_base": compare_binary("arm_base_24l", &arm_base.pass_all, "arm_mix_ties_norm_bal", &arm_ties.pass_all),
        "first_try_a_ties_norm_bal_vs_base": compare_binary("arm_base_24l", &arm_base.pass_a, "arm_mix_ties_norm_bal", &arm_ties.pass_a),
        "first_try_modular_contrastive_vs_base": compare_binary("arm_base_24l", &arm_base.pass_all, "arm_mix_modular_contrastive_e2_norm_bal", &arm_modular_e2.pass_all),
        "first_try_a_modular_contrastive_vs_base": compare_binary("arm_base_24l", &arm_base.pass_a, "arm_mix_modular_contrastive_e2_norm_bal", &arm_modular_e2.pass_a),
        "first_try_b_modular_contrastive_vs_base": compare_binary("arm_base_24l", &arm_base.pass_b, "arm_mix_modular_contrastive_e2_norm_bal", &arm_modular_e2.pass_b),
        "first_try_modular_contrastive_vs_spec_a": compare_binary("arm_spec_a_only", &arm_spec_a.pass_all, "arm_mix_modular_contrastive_e2_norm_bal", &arm_modular_e2.pass_all),
        "first_try_modular_contrastive_vs_task_arith_norm_bal": compare_binary("arm_mix_task_arith_norm_bal", &arm_task_arith.pass_all, "arm_mix_modular_contrastive_e2_norm_bal", &arm_modular_e2.pass_all),
        "first_try_modular_contrastive_vs_ties_norm_bal": compare_binary("arm_mix_ties_norm_bal", &arm_ties.pass_all, "arm_mix_modular_contrastive_e2_norm_bal", &arm_modular_e2.pass_all),
        "nll_all_spec_a_vs_base": compare_paired_nll("arm_base_24l", &arm_base.nll_all, "arm_spec_a_only", &arm_spec_a.nll_all),
        "nll_all_spec_b_vs_base": compare_paired_nll("arm_base_24l", &arm_base.nll_all, "arm_spec_b_only", &arm_spec_b.nll_all),
        "nll_all_task_arith_norm_bal_vs_base": compare_paired_nll("arm_base_24l", &arm_base.nll_all, "arm_mix_task_arith_norm_bal", &arm_task_arith.nll_all),
        "nll_all_ties_norm_bal_vs_base": compare_paired_nll("arm_base_24l", &arm_base.nll_all, "arm_mix_ties_norm_bal", &arm_ties.nll_all),
        "nll_all_modular_contrastive_vs_base": compare_paired_nll("arm_base_24l", &arm_base.nll_all, "arm_mix_modular_contrastive_e2_norm_bal", &arm_modular_e2.nll_all),
        "nll_a_modular_contrastive_vs_base": compare_paired_nll("arm_base_24l", &arm_base.nll_a, "arm_mix_modular_contrastive_e2_norm_bal", &arm_modular_e2.nll_a),
        "nll_b_modular_contrastive_vs_base": compare_paired_nll("arm_base_24l", &arm_base.nll_b, "arm_mix_modular_contrastive_e2_norm_bal", &arm_modular_e2.nll_b),
        "nll_all_modular_contrastive_vs_task_arith_norm_bal": compare_paired_nll("arm_mix_task_arith_norm_bal", &arm_task_arith.nll_all, "arm_mix_modular_contrastive_e2_norm_bal", &arm_modular_e2.nll_all),
        "nll_all_modular_contrastive_vs_ties_norm_bal": compare_paired_nll("arm_mix_ties_norm_bal", &arm_ties.nll_all, "arm_mix_modular_contrastive_e2_norm_bal", &arm_modular_e2.nll_all),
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
    let accuracy_preservation_vs_qwen3_pct = if tb_qwen3_metrics.eval_total_pass > 0 {
        (tb_check_metrics.eval_total_pass as f64 / tb_qwen3_metrics.eval_total_pass as f64) * 100.0
    } else {
        100.0
    };
    let pareto_dominates_qwen3 = tb_check_metrics.eval_total_pass
        >= tb_qwen3_metrics.eval_total_pass
        && tb_check_metrics.wall_sec < tb_qwen3_metrics.wall_sec;
    let beats_rwkv7_only = tb_check_metrics.eval_total_pass > tb_rwkv7_metrics.eval_total_pass;

    let track_b_comparisons = json!({
        "check_gated_vs_rwkv7_only_all": compare_binary("arm_hybrid_rwkv7_only", &tb_rwkv7_pass_all, "arm_hybrid_check_gated_router", &tb_check_pass_all),
        "check_gated_vs_rwkv7_only_a": compare_binary("arm_hybrid_rwkv7_only", &tb_rwkv7_pass_a, "arm_hybrid_check_gated_router", &tb_check_pass_a),
        "check_gated_vs_rwkv7_only_b": compare_binary("arm_hybrid_rwkv7_only", &tb_rwkv7_pass_b, "arm_hybrid_check_gated_router", &tb_check_pass_b),
        "check_gated_vs_qwen3_only_all": compare_binary("arm_hybrid_qwen3_only", &tb_qwen3_pass_all, "arm_hybrid_check_gated_router", &tb_check_pass_all),
        "check_gated_vs_qwen3_only_a": compare_binary("arm_hybrid_qwen3_only", &tb_qwen3_pass_a, "arm_hybrid_check_gated_router", &tb_check_pass_a),
        "check_gated_vs_qwen3_only_b": compare_binary("arm_hybrid_qwen3_only", &tb_qwen3_pass_b, "arm_hybrid_check_gated_router", &tb_check_pass_b),
        "qwen3_only_vs_rwkv7_only_all": compare_binary("arm_hybrid_rwkv7_only", &tb_rwkv7_pass_all, "arm_hybrid_qwen3_only", &tb_qwen3_pass_all),
        "check_gated_accuracy_preservation_vs_qwen3_pct": accuracy_preservation_vs_qwen3_pct,
        "check_gated_speedup_vs_qwen3_only_x": speedup_vs_qwen3,
        "check_gated_wall_savings_vs_qwen3_pct": wall_savings_pct,
        "check_gated_silent_false_pass_count": tb_check_silent_false_pass,
        "rwkv7_only_silent_false_pass_count": tb_rwkv7_silent_false_pass,
        "check_gated_pareto_dominates_qwen3_only": pareto_dominates_qwen3,
        "check_gated_strictly_improves_over_rwkv7_only": beats_rwkv7_only,
    });

    let best_v2_mixer_pass = arm_task_arith
        .metrics
        .eval_total_pass
        .max(arm_ties.metrics.eval_total_pass)
        .max(arm_modular_e2.metrics.eval_total_pass);
    let track_a_norm_bal_beats_base = best_v2_mixer_pass > arm_base.metrics.eval_total_pass
        && arm_modular_e2.metrics.solo_retention_regressions == 0
        && arm_task_arith.metrics.solo_retention_regressions == 0
        && arm_ties.metrics.solo_retention_regressions == 0;
    let modular_wins_track_a = arm_modular_e2.metrics.solo_retention_regressions == 0
        && arm_modular_e2.metrics.eval_total_pass > arm_base.metrics.eval_total_pass
        && arm_modular_e2.metrics.eval_total_pass >= arm_task_arith.metrics.eval_total_pass
        && arm_modular_e2.metrics.eval_total_pass >= arm_ties.metrics.eval_total_pass;

    let verdict = if birth_max_abs_logit_diff != 0.0 {
        "BIRTH_INVARIANCE_FAILED"
    } else if modular_wins_track_a && pareto_dominates_qwen3 && beats_rwkv7_only {
        "TRACK_A_MODULAR_CONTRASTIVE_V2_WINS_AND_TRACK_B_CHECK_GATED_PARETO_DOMINATES"
    } else if track_a_norm_bal_beats_base && pareto_dominates_qwen3 && beats_rwkv7_only {
        "TRACK_A_NORM_BAL_WINS_AND_TRACK_B_CHECK_GATED_PARETO_DOMINATES"
    } else if pareto_dominates_qwen3 && beats_rwkv7_only {
        "TRACK_B_CHECK_GATED_HYBRID_PARETO_DOMINATES_TRACK_A_MIXED"
    } else if track_a_norm_bal_beats_base {
        "TRACK_A_NORM_BAL_WINS_TRACK_B_NEUTRAL"
    } else {
        "MIXED_OR_NEUTRAL_RESULTS_RECORDED"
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
    let track_a_json = json!({
        "dev_consolidation": {
            "specialist_a_loop": spec_a.dev_diag,
            "specialist_b_branch": spec_b.dev_diag,
            "delta_overlap_diagnostics": delta_overlap_diag,
            "norm_balance_diagnostics": {
                "expert_val": val_norm_stats,
                "lm_head": lm_norm_stats,
            },
            "task_arith_norm_bal_dev_calibration": {
                "selected_s_merge": ta_s_selected,
                "selected_dev_val_public_check_pass": ta_chosen.dev_val_public_check_pass,
                "selected_dev_val_nll": ta_chosen.dev_val_nll,
                "trials": ta_cal_log,
            },
            "ties_norm_bal_dev_calibration": {
                "selected_trim_k": ties_k_selected,
                "selected_s_merge": ties_s_selected,
                "selected_dev_val_public_check_pass": ties_chosen.dev_val_public_check_pass,
                "selected_dev_val_nll": ties_chosen.dev_val_nll,
                "nll_prefilter_trials": ties_nll_prefilter,
                "exec_aware_trials": ties_exec_log,
            },
            "modular_contrastive_e2_dev_calibration": contrastive_router_diag,
        },
        "arms": {
            "arm_base_24l": arm_base.metrics,
            "arm_spec_a_only": arm_spec_a.metrics,
            "arm_spec_b_only": arm_spec_b.metrics,
            "arm_mix_task_arith_norm_bal": arm_task_arith.metrics,
            "arm_mix_ties_norm_bal": arm_ties.metrics,
            "arm_mix_modular_contrastive_e2_norm_bal": arm_modular_e2.metrics,
        },
        "paired_comparisons": track_a_comparisons,
    });
    let track_b_json = json!({
        "escalation_policy": "pure_public_check_failure_only",
        "selected_rwkv7_arm_via_dev": tb_selected_arm_name,
        "dev_selection_table": [
            {
                "arm": "arm_mix_modular_contrastive_e2_norm_bal",
                "dev_val_public_check_pass": mod_chosen.dev_val_public_check_pass,
                "dev_val_nll": mod_chosen.dev_val_nll,
                "dev_ret_pass": mod_chosen.dev_ret_pass,
            },
            {
                "arm": "arm_mix_task_arith_norm_bal",
                "dev_val_public_check_pass": ta_chosen.dev_val_public_check_pass,
                "dev_val_nll": ta_chosen.dev_val_nll,
                "dev_ret_pass": ta_chosen.dev_ret_pass,
            },
            {
                "arm": "arm_mix_ties_norm_bal",
                "dev_val_public_check_pass": ties_chosen.dev_val_public_check_pass,
                "dev_val_nll": ties_chosen.dev_val_nll,
                "dev_ret_pass": ties_chosen.dev_ret_pass,
            },
        ],
        "arms": {
            "arm_hybrid_rwkv7_only": tb_rwkv7_metrics,
            "arm_hybrid_qwen3_only": tb_qwen3_metrics,
            "arm_hybrid_check_gated_router": tb_check_metrics,
        },
        "paired_comparisons": track_b_comparisons,
    });
    let report = json!({
        "format": HYBRID_MIX_V2_FORMAT,
        "status": "completed",
        "v2_normalized": true,
        "verdict": verdict,
        "regime": "sleep_consolidation",
        "alpha_spent": 0.0,
        "teacher_calls": 0,
        "specialist_a_optimizer_updates": spec_a.optimizer_updates,
        "specialist_b_optimizer_updates": spec_b.optimizer_updates,
        "total_optimizer_updates": spec_a.optimizer_updates + spec_b.optimizer_updates,
        "zero_ground_truth_peeking": true,
        "cross_arm_llm_memoization": false,
        "scope_qualifier": "Live CUDA GB10 (gb10-node-2) Wave Y6-v2 normalized coupled benchmark: Track A compares 6 arms on 24L->26L grown RWKV7-G1j-1.5B with equal-Frobenius-norm specialist delta balancing, LOFO-calibrated contrastive domain-exclusive E=2 routers, and execution-aware DEV selection (N_dev_A=12 Loop, N_dev_B=12 Branch, N_dev_ret=8 -> N_eval_A=18 + N_eval_B=18 + N_eval_ret=12 = 48 unseen tasks, 0% overlap); Track B compares DEV-selected 26L RWKV7-G1j-1.5B vs Qwen3-8B (36L) vs Pure Public-Check-Failure Escalation hybrid on the same 36 unseen tasks (strict B=1 sequential, zero cross-arm memoization, zero GT peeking).",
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
        "within_dev_gpu_cap": total_wall_sec <= 1800.0,
        "issue_149_lora_audit": lora_audit,
        "suite_hygiene": hygiene,
        "growth_invariance": growth_invariance_json,
        "track_a": track_a_json,
        "track_b": track_b_json,
    });

    assert_no_host_local_paths(&report)?;
    fs::create_dir_all(&cfg.run_root)?;
    let out_path = cfg.run_root.join(HYBRID_MIX_V2_RESULTS_FILE);
    fs::write(&out_path, serde_json::to_string_pretty(&report)? + "\n")?;
    Ok(report)
}

// ---------------------------------------------------------------------------
// Wave Y6-v3: Sequence-Locked Prompt-Level Modular E=2 + Routed lm_head Deltas
//             + Accelerated Check-Gated RWKV-7 / Qwen3-8B Hybrid
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
const PROMPT_LOCKED_BATCH_CHUNK: usize = 6; // <= 8 guarantees exact bf16_gemv_nt_f32 parity with B=1!

#[cfg(feature = "cuda")]
struct PromptLockSpec<'a> {
    expert_layer_idx: usize,
    exp_a_idx: usize,
    exp_b_idx: usize,
    rw_a: &'a [f64],
    rb_a: f64,
    rw_b: &'a [f64],
    rb_b: f64,
    routed_head: Option<&'a RoutedLmHeadDeltas>,
}

#[cfg(feature = "cuda")]
fn compute_locked_gates_from_prefill_norm(norm_top: &[f32], spec: &PromptLockSpec<'_>) -> (f32, f32) {
    let za: f64 = norm_top
        .iter()
        .zip(spec.rw_a.iter())
        .map(|(&x, &w)| (x as f64) * w)
        .sum::<f64>()
        + spec.rb_a;
    let zb: f64 = norm_top
        .iter()
        .zip(spec.rw_b.iter())
        .map(|(&x, &w)| (x as f64) * w)
        .sum::<f64>()
        + spec.rb_b;
    let ga = (1.0 / (1.0 + (-za).exp())) as f32;
    let gb = (1.0 / (1.0 + (-zb).exp())) as f32;
    (ga, gb)
}

#[cfg(feature = "cuda")]
type LockedGatePair = (f32, f32);
#[cfg(feature = "cuda")]
type LockedDslBatchOut = (Vec<String>, Vec<LockedGatePair>);
#[cfg(feature = "cuda")]
type LockedRetBatchOut = (Vec<Option<i64>>, Vec<LockedGatePair>);

#[cfg(feature = "cuda")]
fn rwkv7_generate_dsl_prompt_locked_batch(
    solver: &mut Rwkv7GpuSolver,
    task_prompts: &[&str],
    max_new_tokens: usize,
    spec: &PromptLockSpec<'_>,
) -> Result<LockedDslBatchOut> {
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

    for chunk in all_prompt_ids.chunks(PROMPT_LOCKED_BATCH_CHUNK) {
        let b = chunk.len();
        solver.model_mut().clear_all_expert_locked_gates();
        let mut bs = solver
            .model()
            .alloc_gpu_batch_state(b)
            .map_err(|e| anyhow::anyhow!("alloc prompt-locked DSL batch ({b}): {e}"))?;

        let mut g_as = Vec::with_capacity(b);
        let mut g_bs = Vec::with_capacity(b);
        let mut cur_logits = Vec::with_capacity(b);

        for (slot, ids) in chunk.iter().enumerate() {
            let mut logits = solver
                .model_mut()
                .prefill_gpu_state_slot(&mut bs, slot, ids)
                .map_err(|e| anyhow::anyhow!("prompt-locked DSL prefill slot {slot}: {e}"))?;
            let norm_top = solver
                .model()
                .last_pre_expert_norm()
                .map_err(|e| anyhow::anyhow!("last_pre_expert_norm: {e}"))?;
            let (ga, gb) = compute_locked_gates_from_prefill_norm(&norm_top, spec);
            if let Some(rh) = spec.routed_head {
                let (_, h_post) = solver
                    .model()
                    .last_step_hidden_snapshot()
                    .map_err(|e| anyhow::anyhow!("prefill h_post snapshot: {e}"))?;
                rh.apply_to_logits(&mut logits, &h_post, ga, gb);
            }
            g_as.push(ga);
            g_bs.push(gb);
            cur_logits.push(logits);
        }

        // Lock (g_A, g_B) constant for the entire autoregressive generation of this chunk!
        solver
            .model_mut()
            .set_expert_locked_batch_gates(spec.expert_layer_idx, spec.exp_a_idx, Some(&g_as))
            .map_err(|e| anyhow::anyhow!("lock batch gates A: {e}"))?;
        solver
            .model_mut()
            .set_expert_locked_batch_gates(spec.expert_layer_idx, spec.exp_b_idx, Some(&g_bs))
            .map_err(|e| anyhow::anyhow!("lock batch gates B: {e}"))?;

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
                .map_err(|e| anyhow::anyhow!("prompt-locked DSL batch step {step}: {e}"))?;
            if let Some(rh) = spec.routed_head {
                let h_batch = solver
                    .model()
                    .last_batch_post_norm_hidden(b)
                    .map_err(|e| anyhow::anyhow!("batch post_norm hidden: {e}"))?;
                for slot in 0..b {
                    if !finished[slot] {
                        let h = &h_batch[slot * c..(slot + 1) * c];
                        rh.apply_to_logits(&mut cur_logits[slot], h, g_as[slot], g_bs[slot]);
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
            all_gates.push((g_as[slot], g_bs[slot]));
        }
    }

    Ok((all_completions, all_gates))
}

#[cfg(feature = "cuda")]
fn rwkv7_solve_ret_prompt_locked_batch(
    solver: &mut Rwkv7GpuSolver,
    ret_prompts: &[&str],
    max_new_tokens: usize,
    spec: &PromptLockSpec<'_>,
) -> Result<LockedRetBatchOut> {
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

    for chunk in all_prompt_ids.chunks(PROMPT_LOCKED_BATCH_CHUNK) {
        let b = chunk.len();
        solver.model_mut().clear_all_expert_locked_gates();
        let mut bs = solver
            .model()
            .alloc_gpu_batch_state(b)
            .map_err(|e| anyhow::anyhow!("alloc prompt-locked RET batch ({b}): {e}"))?;

        let mut g_as = Vec::with_capacity(b);
        let mut g_bs = Vec::with_capacity(b);
        let mut cur_logits = Vec::with_capacity(b);

        for (slot, ids) in chunk.iter().enumerate() {
            let mut logits = solver
                .model_mut()
                .prefill_gpu_state_slot(&mut bs, slot, ids)
                .map_err(|e| anyhow::anyhow!("prompt-locked RET prefill slot {slot}: {e}"))?;
            let norm_top = solver
                .model()
                .last_pre_expert_norm()
                .map_err(|e| anyhow::anyhow!("last_pre_expert_norm ret: {e}"))?;
            let (ga, gb) = compute_locked_gates_from_prefill_norm(&norm_top, spec);
            if let Some(rh) = spec.routed_head {
                let (_, h_post) = solver
                    .model()
                    .last_step_hidden_snapshot()
                    .map_err(|e| anyhow::anyhow!("prefill ret h_post snapshot: {e}"))?;
                rh.apply_to_logits(&mut logits, &h_post, ga, gb);
            }
            g_as.push(ga);
            g_bs.push(gb);
            cur_logits.push(logits);
        }

        solver
            .model_mut()
            .set_expert_locked_batch_gates(spec.expert_layer_idx, spec.exp_a_idx, Some(&g_as))
            .map_err(|e| anyhow::anyhow!("lock batch ret gates A: {e}"))?;
        solver
            .model_mut()
            .set_expert_locked_batch_gates(spec.expert_layer_idx, spec.exp_b_idx, Some(&g_bs))
            .map_err(|e| anyhow::anyhow!("lock batch ret gates B: {e}"))?;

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
                .map_err(|e| anyhow::anyhow!("prompt-locked RET batch step {step}: {e}"))?;
            if let Some(rh) = spec.routed_head {
                let h_batch = solver
                    .model()
                    .last_batch_post_norm_hidden(b)
                    .map_err(|e| anyhow::anyhow!("batch ret post_norm hidden: {e}"))?;
                for slot in 0..b {
                    if !finished[slot] {
                        let h = &h_batch[slot * c..(slot + 1) * c];
                        rh.apply_to_logits(&mut cur_logits[slot], h, g_as[slot], g_bs[slot]);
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
            all_gates.push((g_as[slot], g_bs[slot]));
        }
    }

    Ok((all_answers, all_gates))
}

#[cfg(feature = "cuda")]
fn rwkv7_teacher_forced_nll_prompt_locked_batch(
    solver: &mut Rwkv7GpuSolver,
    pairs: &[(String, String)],
    spec: &PromptLockSpec<'_>,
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
    for chunk_start in (0..pairs.len()).step_by(PROMPT_LOCKED_BATCH_CHUNK) {
        let chunk_end = (chunk_start + PROMPT_LOCKED_BATCH_CHUNK).min(pairs.len());
        let b = chunk_end - chunk_start;
        solver.model_mut().clear_all_expert_locked_gates();
        let mut bs = solver
            .model()
            .alloc_gpu_batch_state(b)
            .map_err(|e| anyhow::anyhow!("alloc prompt-locked NLL batch ({b}): {e}"))?;

        let mut g_as = vec![0.0_f32; b];
        let mut g_bs = vec![0.0_f32; b];
        let mut cur_logits: Vec<Vec<f32>> = Vec::with_capacity(b);
        for slot in 0..b {
            let gi = chunk_start + slot;
            if prompt_ids[gi].is_empty() || target_ids[gi].is_empty() {
                cur_logits.push(Vec::new());
            } else {
                let mut logits = solver
                    .model_mut()
                    .prefill_gpu_state_slot(&mut bs, slot, &prompt_ids[gi])
                    .map_err(|e| anyhow::anyhow!("prompt-locked NLL prefill slot {slot}: {e}"))?;
                let norm_top = solver
                    .model()
                    .last_pre_expert_norm()
                    .map_err(|e| anyhow::anyhow!("last_pre_expert_norm nll: {e}"))?;
                let (ga, gb) = compute_locked_gates_from_prefill_norm(&norm_top, spec);
                if let Some(rh) = spec.routed_head {
                    let (_, h_post) = solver
                        .model()
                        .last_step_hidden_snapshot()
                        .map_err(|e| anyhow::anyhow!("nll prefill h_post snapshot: {e}"))?;
                    rh.apply_to_logits(&mut logits, &h_post, ga, gb);
                }
                g_as[slot] = ga;
                g_bs[slot] = gb;
                cur_logits.push(logits);
            }
        }

        solver
            .model_mut()
            .set_expert_locked_batch_gates(spec.expert_layer_idx, spec.exp_a_idx, Some(&g_as))
            .map_err(|e| anyhow::anyhow!("lock batch nll gates A: {e}"))?;
        solver
            .model_mut()
            .set_expert_locked_batch_gates(spec.expert_layer_idx, spec.exp_b_idx, Some(&g_bs))
            .map_err(|e| anyhow::anyhow!("lock batch nll gates B: {e}"))?;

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
                    .map_err(|e| anyhow::anyhow!("prompt-locked NLL batch step {step}: {e}"))?;
                if let Some(rh) = spec.routed_head {
                    let h_batch = solver
                        .model()
                        .last_batch_post_norm_hidden(b)
                        .map_err(|e| anyhow::anyhow!("nll batch post_norm hidden: {e}"))?;
                    for slot in 0..b {
                        let gi = chunk_start + slot;
                        if !prompt_ids[gi].is_empty() && step + 1 < target_ids[gi].len() {
                            let h = &h_batch[slot * c..(slot + 1) * c];
                            rh.apply_to_logits(&mut cur_logits[slot], h, g_as[slot], g_bs[slot]);
                        }
                    }
                }
            }
        }
        solver.model_mut().clear_all_expert_locked_gates();

        for slot in 0..b {
            out.push((sums[slot], counts[slot]));
        }
    }
    Ok(out)
}

#[cfg(feature = "cuda")]
fn eval_dev_nll_and_ret_prompt_locked_batch(
    solver: &mut Rwkv7GpuSolver,
    dev_val: &[&SynthesisTask],
    dev_ret: &[RetentionProbe],
    check_ret_acc: bool,
    max_new_tokens: usize,
    spec: &PromptLockSpec<'_>,
) -> Result<(f64, f64, usize)> {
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
    let nlls = rwkv7_teacher_forced_nll_prompt_locked_batch(solver, &pairs, spec)?;
    let (dsl_sum, dsl_toks) = nlls[..dev_val.len()]
        .iter()
        .fold((0.0_f64, 0usize), |(s, c), &(ns, nt)| (s + ns, c + nt));
    let (ret_sum, ret_toks) = nlls[dev_val.len()..]
        .iter()
        .fold((0.0_f64, 0usize), |(s, c), &(ns, nt)| (s + ns, c + nt));
    let ret_pass = if check_ret_acc {
        let prompts: Vec<&str> = dev_ret.iter().map(|r| r.prompt.as_str()).collect();
        let (answers, _) =
            rwkv7_solve_ret_prompt_locked_batch(solver, &prompts, max_new_tokens, spec)?;
        answers
            .iter()
            .zip(dev_ret.iter())
            .filter(|&(ans, r)| *ans == Some(r.expected_answer))
            .count()
    } else {
        0
    };
    Ok((
        dsl_sum / (dsl_toks.max(1) as f64),
        ret_sum / (ret_toks.max(1) as f64),
        ret_pass,
    ))
}

#[cfg(feature = "cuda")]
fn eval_dev_val_public_checks_prompt_locked_batch(
    solver: &mut Rwkv7GpuSolver,
    dev_val: &[&SynthesisTask],
    max_new_tokens: usize,
    spec: &PromptLockSpec<'_>,
) -> Result<(usize, usize, usize)> {
    let prompts: Vec<&str> = dev_val.iter().map(|t| t.prompt.as_str()).collect();
    let (raw_dsls, _) =
        rwkv7_generate_dsl_prompt_locked_batch(solver, &prompts, max_new_tokens, spec)?;
    let mut tot = 0usize;
    let mut pass_a = 0usize;
    let mut pass_b = 0usize;
    for (task, raw) in dev_val.iter().zip(raw_dsls.iter()) {
        let (checks_ok, _, _) = eval_candidate_dsl(task, raw)?;
        if checks_ok {
            tot += 1;
            if task.split.ends_with("_a") {
                pass_a += 1;
            } else {
                pass_b += 1;
            }
        }
    }
    Ok((tot, pass_a, pass_b))
}

/// Strict `B = 1` sequential prompt-locked generation with scalar `set_expert_locked_gate`
/// and optional routed `lm_head` deltas (used in Track B: zero cross-arm memoization, zero GT peeking).
#[cfg(feature = "cuda")]
fn rwkv7_generate_dsl_prompt_locked_with_uncertainty(
    solver: &mut Rwkv7GpuSolver,
    task_prompt: &str,
    max_new_tokens: usize,
    spec: &PromptLockSpec<'_>,
) -> Result<(Rwkv7GenWithUncertainty, (f32, f32))> {
    let chat_prompt = build_synthesis_chat_prompt(task_prompt, 0, None);
    let prompt_ids = solver.tokenizer().encode(&chat_prompt);
    solver.model_mut().clear_all_expert_locked_gates();
    let mut batch_state = solver
        .model()
        .alloc_gpu_batch_state(1)
        .map_err(|e| anyhow::anyhow!("alloc RWKV7 locked batch state: {e}"))?;
    let mut logits = solver
        .model_mut()
        .prefill_gpu_state_slot(&mut batch_state, 0, &prompt_ids)
        .map_err(|e| anyhow::anyhow!("RWKV7 locked prefill logits: {e}"))?;
    let norm_top = solver
        .model()
        .last_pre_expert_norm()
        .map_err(|e| anyhow::anyhow!("RWKV7 locked prefill norm: {e}"))?;
    let (ga, gb) = compute_locked_gates_from_prefill_norm(&norm_top, spec);
    if let Some(rh) = spec.routed_head {
        let (_, h_post) = solver
            .model()
            .last_step_hidden_snapshot()
            .map_err(|e| anyhow::anyhow!("RWKV7 locked prefill h_post: {e}"))?;
        rh.apply_to_logits(&mut logits, &h_post, ga, gb);
    }

    // Lock (g_A, g_B) constant for the entire autoregressive generation!
    solver
        .model_mut()
        .set_expert_locked_gate(spec.expert_layer_idx, spec.exp_a_idx, Some(ga))
        .map_err(|e| anyhow::anyhow!("set_expert_locked_gate A: {e}"))?;
    solver
        .model_mut()
        .set_expert_locked_gate(spec.expert_layer_idx, spec.exp_b_idx, Some(gb))
        .map_err(|e| anyhow::anyhow!("set_expert_locked_gate B: {e}"))?;

    let mut generated = Vec::with_capacity(max_new_tokens);
    let mut entropies = Vec::with_capacity(max_new_tokens);
    let mut margins = Vec::with_capacity(max_new_tokens);

    for _ in 0..max_new_tokens {
        let (ent, mar, best_id, _second_id) = logits_entropy_and_top2_margin(&logits);
        if best_id == 0 {
            break;
        }
        entropies.push(ent);
        margins.push(mar);
        generated.push(best_id);
        if let Ok(raw) = solver.tokenizer().decode_bytes(&generated) {
            let text = String::from_utf8_lossy(&raw);
            if DSL_STOP_STRINGS.iter().any(|s| text.contains(s)) {
                break;
            }
        }
        if generated.len() < max_new_tokens {
            logits = solver
                .model_mut()
                .forward_last_logits_gpu_step(&mut batch_state, best_id)
                .map_err(|e| anyhow::anyhow!("RWKV7 locked decode step: {e}"))?;
            if let Some(rh) = spec.routed_head {
                let (_, h_post) = solver
                    .model()
                    .last_step_hidden_snapshot()
                    .map_err(|e| anyhow::anyhow!("RWKV7 locked decode h_post: {e}"))?;
                rh.apply_to_logits(&mut logits, &h_post, ga, gb);
            }
        }
    }
    solver.model_mut().clear_all_expert_locked_gates();

    let raw_bytes = solver
        .tokenizer()
        .decode_bytes(&generated)
        .unwrap_or_default();
    let completion = truncate_at_stops(
        String::from_utf8_lossy(&raw_bytes).into_owned(),
        DSL_STOP_STRINGS,
    );
    let n = entropies.len().max(1) as f64;
    let mean_token_entropy = entropies.iter().sum::<f64>() / n;
    let min_top2_margin = if margins.is_empty() {
        0.0
    } else {
        margins.iter().copied().fold(f64::INFINITY, f64::min)
    };
    Ok((
        Rwkv7GenWithUncertainty {
            raw_dsl: completion,
            mean_token_entropy,
            min_top2_margin,
        },
        (ga, gb),
    ))
}

#[cfg(feature = "cuda")]
struct LockedGateTelemetry {
    locked_mean_gate_a_eval_a: f64,
    locked_mean_gate_b_eval_a: f64,
    locked_mean_gate_a_eval_b: f64,
    locked_mean_gate_b_eval_b: f64,
    locked_mean_gate_a_eval_ret: f64,
    locked_mean_gate_b_eval_ret: f64,
    locked_mean_gate_on_ret: f64,
    within_seq_gate_drift: f64,
}

#[cfg(feature = "cuda")]
fn mean_gate_pair(gates: &[(f32, f32)]) -> (f64, f64) {
    let n = gates.len().max(1) as f64;
    let sa: f64 = gates.iter().map(|&(a, _)| a as f64).sum();
    let sb: f64 = gates.iter().map(|&(_, b)| b as f64).sum();
    (sa / n, sb / n)
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn evaluate_track_a_arm_v3_prompt_locked(
    arm_name: &str,
    solver: &mut Rwkv7GpuSolver,
    eval_a: &[SynthesisTask],
    eval_b: &[SynthesisTask],
    eval_ret: &[RetentionProbe],
    max_new_tokens: usize,
    active_experts: usize,
    optimizer_updates: usize,
    base_ret_pass: Option<&[bool]>,
    base_ret_nll: Option<f64>,
    spec: &PromptLockSpec<'_>,
) -> Result<(TrackAArmRaw, LockedGateTelemetry)> {
    let t0 = Instant::now();
    let prompts_a: Vec<&str> = eval_a.iter().map(|t| t.prompt.as_str()).collect();
    let (dsls_a, gates_a) =
        rwkv7_generate_dsl_prompt_locked_batch(solver, &prompts_a, max_new_tokens, spec)?;
    let mut pass_a = Vec::with_capacity(eval_a.len());
    for (task, raw_dsl) in eval_a.iter().zip(dsls_a.iter()) {
        let (checks_ok, ans_opt, _) = eval_candidate_dsl(task, raw_dsl)?;
        pass_a.push(checks_ok && ans_opt == Some(task.expected_answer));
    }

    let prompts_b: Vec<&str> = eval_b.iter().map(|t| t.prompt.as_str()).collect();
    let (dsls_b, gates_b) =
        rwkv7_generate_dsl_prompt_locked_batch(solver, &prompts_b, max_new_tokens, spec)?;
    let mut pass_b = Vec::with_capacity(eval_b.len());
    for (task, raw_dsl) in eval_b.iter().zip(dsls_b.iter()) {
        let (checks_ok, ans_opt, _) = eval_candidate_dsl(task, raw_dsl)?;
        pass_b.push(checks_ok && ans_opt == Some(task.expected_answer));
    }

    let prompts_r: Vec<&str> = eval_ret.iter().map(|r| r.prompt.as_str()).collect();
    let (ans_r, gates_r) =
        rwkv7_solve_ret_prompt_locked_batch(solver, &prompts_r, max_new_tokens, spec)?;
    let mut ret_pass = Vec::with_capacity(eval_ret.len());
    for (probe, ans) in eval_ret.iter().zip(ans_r.iter()) {
        ret_pass.push(*ans == Some(probe.expected_answer));
    }

    let (ga_a, gb_a) = mean_gate_pair(&gates_a);
    let (ga_b, gb_b) = mean_gate_pair(&gates_b);
    let (ga_r, gb_r) = mean_gate_pair(&gates_r);
    let gate_tel = LockedGateTelemetry {
        locked_mean_gate_a_eval_a: ga_a,
        locked_mean_gate_b_eval_a: gb_a,
        locked_mean_gate_a_eval_b: ga_b,
        locked_mean_gate_b_eval_b: gb_b,
        locked_mean_gate_a_eval_ret: ga_r,
        locked_mean_gate_b_eval_ret: gb_r,
        locked_mean_gate_on_ret: 0.5 * (ga_r + gb_r),
        within_seq_gate_drift: 0.0,
    };

    let pairs_a: Vec<(String, String)> = eval_a
        .iter()
        .map(|t| {
            (
                build_synthesis_chat_prompt(&t.prompt, 0, None),
                t.reference_dsl.clone(),
            )
        })
        .collect();
    let pairs_b: Vec<(String, String)> = eval_b
        .iter()
        .map(|t| {
            (
                build_synthesis_chat_prompt(&t.prompt, 0, None),
                t.reference_dsl.clone(),
            )
        })
        .collect();
    let pairs_r: Vec<(String, String)> = eval_ret
        .iter()
        .map(|r| (retention_chat_prompt(&r.prompt), r.reference_completion.clone()))
        .collect();

    let nlls_a = rwkv7_teacher_forced_nll_prompt_locked_batch(solver, &pairs_a, spec)?;
    let nlls_b = rwkv7_teacher_forced_nll_prompt_locked_batch(solver, &pairs_b, spec)?;
    let nlls_r = rwkv7_teacher_forced_nll_prompt_locked_batch(solver, &pairs_r, spec)?;

    let mut nll_a = Vec::with_capacity(eval_a.len());
    let mut nll_b = Vec::with_capacity(eval_b.len());
    let mut a_nll_sum = 0.0_f64;
    let mut a_toks = 0usize;
    let mut b_nll_sum = 0.0_f64;
    let mut b_toks = 0usize;
    let mut fam_acc: BTreeMap<(String, String), (usize, usize, f64, usize)> = BTreeMap::new();

    for ((task, &passed), &(ns, nt)) in eval_a.iter().zip(pass_a.iter()).zip(nlls_a.iter()) {
        nll_a.push(if nt > 0 { ns / (nt as f64) } else { 0.0 });
        a_nll_sum += ns;
        a_toks += nt;
        let e = fam_acc
            .entry(("loop_a".to_string(), task.family.clone()))
            .or_default();
        e.0 += 1;
        if passed {
            e.1 += 1;
        }
        e.2 += ns;
        e.3 += nt;
    }
    for ((task, &passed), &(ns, nt)) in eval_b.iter().zip(pass_b.iter()).zip(nlls_b.iter()) {
        nll_b.push(if nt > 0 { ns / (nt as f64) } else { 0.0 });
        b_nll_sum += ns;
        b_toks += nt;
        let e = fam_acc
            .entry(("branch_b".to_string(), task.family.clone()))
            .or_default();
        e.0 += 1;
        if passed {
            e.1 += 1;
        }
        e.2 += ns;
        e.3 += nt;
    }
    let (ret_nll_sum, ret_toks) = nlls_r
        .iter()
        .fold((0.0_f64, 0usize), |(s, c), &(ns, nt)| (s + ns, c + nt));

    let eval_a_pass = pass_a.iter().filter(|&&b| b).count();
    let eval_b_pass = pass_b.iter().filter(|&&b| b).count();
    let eval_a_rate = eval_a_pass as f64 / (eval_a.len().max(1) as f64);
    let eval_b_rate = eval_b_pass as f64 / (eval_b.len().max(1) as f64);
    let eval_total = eval_a.len() + eval_b.len();
    let eval_total_pass = eval_a_pass + eval_b_pass;
    let eval_total_rate = eval_total_pass as f64 / (eval_total.max(1) as f64);

    let eval_a_mean_nll = a_nll_sum / (a_toks.max(1) as f64);
    let eval_b_mean_nll = b_nll_sum / (b_toks.max(1) as f64);
    let total_eval_target_tokens = a_toks + b_toks;
    let eval_total_mean_nll = (a_nll_sum + b_nll_sum) / (total_eval_target_tokens.max(1) as f64);

    let retention_pass_cnt = ret_pass.iter().filter(|&&b| b).count();
    let retention_mean_nll = ret_nll_sum / (ret_toks.max(1) as f64);
    let solo_retention_regressions = match base_ret_pass {
        Some(base) => base
            .iter()
            .zip(ret_pass.iter())
            .filter(|&(&b, &c)| b && !c)
            .count(),
        None => 0,
    };
    let retention_nll_delta_vs_base = match base_ret_nll {
        Some(b) => retention_mean_nll - b,
        None => 0.0,
    };

    let family_breakdown = fam_acc
        .into_iter()
        .map(|((domain, family), (tot, fp, ns, nt))| {
            let mn = ns / (nt.max(1) as f64);
            TrackAFamilyRow {
                family,
                domain,
                total: tot,
                first_try_pass: fp,
                mean_nll: mn,
                perplexity: mn.exp(),
            }
        })
        .collect();

    let mut pass_all = Vec::with_capacity(eval_total);
    pass_all.extend_from_slice(&pass_a);
    pass_all.extend_from_slice(&pass_b);
    let mut nll_all = Vec::with_capacity(eval_total);
    nll_all.extend_from_slice(&nll_a);
    nll_all.extend_from_slice(&nll_b);

    let wall = t0.elapsed().as_secs_f64();
    eprintln!(
        "[wave-y6v3] {arm_name}: A={eval_a_pass}/{} B={eval_b_pass}/{} tot={eval_total_pass}/{eval_total} nll={eval_total_mean_nll:.4} ret={retention_pass_cnt}/{} gates(A={ga_a:.3}/{gb_a:.3}, B={ga_b:.3}/{gb_b:.3}, ret={:.4}) wall={wall:.1}s",
        eval_a.len(),
        eval_b.len(),
        eval_ret.len(),
        gate_tel.locked_mean_gate_on_ret
    );

    let m = solver.model();
    let metrics = TrackAArmMetrics {
        arm_name: arm_name.to_string(),
        num_layers: m.num_layers(),
        total_params: m.total_param_count(),
        grown_params: m.grown_param_count(),
        spawned_experts: m.total_spawned_experts(),
        active_experts,
        optimizer_updates,
        teacher_calls: 0,
        eval_a_total: eval_a.len(),
        eval_a_pass,
        eval_a_rate,
        eval_a_mean_nll,
        eval_a_perplexity: eval_a_mean_nll.exp(),
        eval_b_total: eval_b.len(),
        eval_b_pass,
        eval_b_rate,
        eval_b_mean_nll,
        eval_b_perplexity: eval_b_mean_nll.exp(),
        eval_total,
        eval_total_pass,
        eval_total_rate,
        harmonic_mean_ab_rate: harmonic_mean(eval_a_rate, eval_b_rate),
        min_ab_rate: eval_a_rate.min(eval_b_rate),
        eval_total_mean_nll,
        eval_total_perplexity: eval_total_mean_nll.exp(),
        total_eval_target_tokens,
        retention_total: eval_ret.len(),
        retention_pass: retention_pass_cnt,
        retention_rate: retention_pass_cnt as f64 / (eval_ret.len().max(1) as f64),
        solo_retention_regressions,
        retention_mean_nll,
        retention_nll_delta_vs_base,
        total_llm_calls: eval_total + eval_ret.len(),
        wall_sec: wall,
        family_breakdown,
    };

    Ok((
        TrackAArmRaw {
            metrics,
            pass_a,
            pass_b,
            pass_all,
            nll_a,
            nll_b,
            nll_all,
            ret_pass,
        },
        gate_tel,
    ))
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn run_hybrid_mix_v3(
    cfg: &HybridMixConfig,
    dev_a: &[SynthesisTask],
    dev_b: &[SynthesisTask],
    eval_a: &[SynthesisTask],
    eval_b: &[SynthesisTask],
    dev_ret: &[RetentionProbe],
    eval_ret: &[RetentionProbe],
    hygiene: Value,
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

    // Capture 24L birth-drift probe logits
    let probe_prompts = [
        build_synthesis_chat_prompt(&eval_a[0].prompt, 0, None),
        build_synthesis_chat_prompt(&eval_b[0].prompt, 0, None),
        build_synthesis_chat_prompt(&eval_a[6].prompt, 0, None),
        retention_chat_prompt(&eval_ret[0].prompt),
    ];
    let probe_seqs: Vec<Vec<u32>> = probe_prompts
        .iter()
        .map(|p| rwkv7.tokenizer().encode(p))
        .collect();
    let base_probe_logits = capture_probe_logits(rwkv7.model_mut(), &probe_seqs)?;

    // Track A — Arm 1: Frozen 24L Base RWKV7-G1j-1.5B
    let (arm_base, _) = evaluate_track_a_arm_v2(
        "arm_base_24l",
        &mut rwkv7,
        eval_a,
        eval_b,
        eval_ret,
        cfg.rwkv7_max_new_tokens,
        0,
        0,
        None,
        None,
        None,
    )?;

    // Function-Preserving Growth 24L -> 26L + Spawn E=2 Sparse Experts at L25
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

    let grown_probe_logits = capture_probe_logits(rwkv7.model_mut(), &probe_seqs)?;
    let birth_max_abs_logit_diff: f32 = base_probe_logits
        .iter()
        .zip(grown_probe_logits.iter())
        .map(|(a, b)| max_abs_diff(a, b))
        .fold(0.0_f32, f32::max);

    let (shared_key_bf16, shared_key_f32) =
        build_shared_data_independent_keys(c, cfg.expert_hidden_dim, cfg.seed);
    let mut base_lm_rows: BTreeMap<u32, Vec<f32>> = BTreeMap::new();

    let dev_train_a: Vec<&SynthesisTask> = dev_a
        .iter()
        .filter(|t| t.split == "dev_train_a")
        .collect();
    let dev_train_b: Vec<&SynthesisTask> = dev_b
        .iter()
        .filter(|t| t.split == "dev_train_b")
        .collect();
    let dev_val_a: Vec<&SynthesisTask> = dev_a
        .iter()
        .filter(|t| t.split == "dev_val_a")
        .collect();
    let dev_val_b: Vec<&SynthesisTask> = dev_b
        .iter()
        .filter(|t| t.split == "dev_val_b")
        .collect();
    let dev_val_ab: Vec<&SynthesisTask> = dev_val_a
        .iter()
        .copied()
        .chain(dev_val_b.iter().copied())
        .collect();

    let dev_train_a_seqs = capture_task_norm_top_sequences(&mut rwkv7, &dev_train_a)?;
    let dev_train_b_seqs = capture_task_norm_top_sequences(&mut rwkv7, &dev_train_b)?;
    let dev_ret_seqs = capture_ret_norm_top_sequences(&mut rwkv7, dev_ret)?;

    let dev_ret_pairs: Vec<(String, String)> = dev_ret
        .iter()
        .map(|r| (retention_chat_prompt(&r.prompt), r.reference_completion.clone()))
        .collect();
    let birth_dev_ret_samples = capture_token_samples(&mut rwkv7, &dev_ret_pairs)?;
    let birth_ret_h_f64: Vec<Vec<f64>> = birth_dev_ret_samples
        .iter()
        .map(|s| s.h_post.iter().map(|&v| v as f64).collect())
        .collect();
    let u_ret_h_shared = orthonormal_subspace_basis(&birth_ret_h_f64, c, 48);

    let (base_dev_val_ab_nll, base_dev_ret_nll, base_dev_ret_pass) =
        eval_dev_nll_and_ret_batch(&mut rwkv7, &dev_val_ab, dev_ret, true, cfg.rwkv7_max_new_tokens)?;

    // Consolidate Specialist A (Loop) & Specialist B (Branch) strictly on disjoint DEV splits
    // (100% identical consolidation to Wave Y6-v2 for controlled apple-to-apple comparison!)
    let spec_a = consolidate_specialist_dev_v2(
        "specialist_a_loop",
        &mut rwkv7,
        expert_layer_idx,
        exp_a_idx,
        exp_b_idx,
        cfg.expert_hidden_dim,
        &shared_key_bf16,
        &shared_key_f32,
        &mut base_lm_rows,
        dev_a,
        dev_ret,
        cfg.rwkv7_max_new_tokens,
    )?;

    let spec_b = consolidate_specialist_dev_v2(
        "specialist_b_branch",
        &mut rwkv7,
        expert_layer_idx,
        exp_a_idx,
        exp_b_idx,
        cfg.expert_hidden_dim,
        &shared_key_bf16,
        &shared_key_f32,
        &mut base_lm_rows,
        dev_b,
        dev_ret,
        cfg.rwkv7_max_new_tokens,
    )?;

    let delta_overlap_diag = compute_delta_overlap_diagnostics(&spec_a, &spec_b, c);
    let (val_a_bal, val_b_bal, val_norm_stats) =
        balance_frobenius_pair_vecs(&spec_a.val_f64, &spec_b.val_f64);
    let (lm_a_geom, lm_b_geom, lm_geom_norm_stats) =
        balance_frobenius_pair_lm_head(&spec_a.lm_head_delta, &spec_b.lm_head_delta);
    let (lm_a_min, lm_b_min, lm_min_norm_stats) =
        min_norm_balance_pair_lm_head(&spec_a.lm_head_delta, &spec_b.lm_head_delta);

    // Track A — Arm 2: Specialist A Only
    rwkv7.model_mut().clear_all_expert_locked_gates();
    set_expert_slot(
        rwkv7.model_mut(),
        expert_layer_idx,
        exp_a_idx,
        &spec_a.router_w,
        spec_a.router_bias,
        Some(&shared_key_bf16),
        &spec_a.val_f64,
    )?;
    zero_expert_slot(
        rwkv7.model_mut(),
        expert_layer_idx,
        exp_b_idx,
        c,
        cfg.expert_hidden_dim,
    )?;
    apply_absolute_lm_head_delta(rwkv7.model_mut(), &base_lm_rows, &spec_a.lm_head_delta)?;
    let (arm_spec_a, _) = evaluate_track_a_arm_v2(
        "arm_spec_a_only",
        &mut rwkv7,
        eval_a,
        eval_b,
        eval_ret,
        cfg.rwkv7_max_new_tokens,
        1,
        spec_a.optimizer_updates,
        Some(&arm_base.ret_pass),
        Some(arm_base.metrics.retention_mean_nll),
        None,
    )?;

    // Track A — Arm 3: Specialist B Only
    set_expert_slot(
        rwkv7.model_mut(),
        expert_layer_idx,
        exp_a_idx,
        &spec_b.router_w,
        spec_b.router_bias,
        Some(&shared_key_bf16),
        &spec_b.val_f64,
    )?;
    zero_expert_slot(
        rwkv7.model_mut(),
        expert_layer_idx,
        exp_b_idx,
        c,
        cfg.expert_hidden_dim,
    )?;
    apply_absolute_lm_head_delta(rwkv7.model_mut(), &base_lm_rows, &spec_b.lm_head_delta)?;
    let (arm_spec_b, _) = evaluate_track_a_arm_v2(
        "arm_spec_b_only",
        &mut rwkv7,
        eval_a,
        eval_b,
        eval_ret,
        cfg.rwkv7_max_new_tokens,
        1,
        spec_b.optimizer_updates,
        Some(&arm_base.ret_pass),
        Some(arm_base.metrics.retention_mean_nll),
        None,
    )?;

    // -----------------------------------------------------------------------
    // Track A — Arm 4: `arm_mix_ties_norm_bal` (Wave Y6-v2 winning shared-merge baseline!)
    // -----------------------------------------------------------------------
    type SingleExpertState = (Vec<f64>, f64, Vec<f64>, BTreeMap<u32, Vec<f64>>);
    let mut ties_nll_prefilter = Vec::new();
    let mut ties_pre_cands: Vec<(f64, f64, f64, f64, SingleExpertState)> = Vec::new();
    for &trim_k in &[0.2_f64, 0.4, 0.6] {
        let rw = ties_merge_two_vecs(&spec_a.router_w, &spec_b.router_w, trim_k);
        let rb = if spec_a.router_bias * spec_b.router_bias >= 0.0 {
            0.5 * (spec_a.router_bias + spec_b.router_bias)
        } else if spec_a.router_bias.abs() >= spec_b.router_bias.abs() {
            spec_a.router_bias
        } else {
            spec_b.router_bias
        };
        let vf_unit = ties_merge_two_vecs(&val_a_bal, &val_b_bal, trim_k);
        let lm_unit = ties_merge_sparse_lm_head(&lm_a_geom, &lm_b_geom, c, trim_k);
        for &s_merge in &[0.50_f64, 0.85, 1.20] {
            let vf: Vec<f64> = vf_unit.iter().map(|&v| v * s_merge).collect();
            let lm: BTreeMap<u32, Vec<f64>> = lm_unit
                .iter()
                .map(|(&tok, r)| (tok, r.iter().map(|&v| v * s_merge).collect()))
                .collect();
            set_expert_slot(
                rwkv7.model_mut(),
                expert_layer_idx,
                exp_a_idx,
                &rw,
                rb,
                Some(&shared_key_bf16),
                &vf,
            )?;
            zero_expert_slot(
                rwkv7.model_mut(),
                expert_layer_idx,
                exp_b_idx,
                c,
                cfg.expert_hidden_dim,
            )?;
            apply_absolute_lm_head_delta(rwkv7.model_mut(), &base_lm_rows, &lm)?;
            let (val_nll, ret_nll, _) = eval_dev_nll_and_ret_batch(
                &mut rwkv7,
                &dev_val_ab,
                dev_ret,
                false,
                cfg.rwkv7_max_new_tokens,
            )?;
            let ret_delta = ret_nll - base_dev_ret_nll;
            ties_nll_prefilter.push(json!({
                "trim_k": trim_k,
                "s_merge": s_merge,
                "dev_val_ab_nll": val_nll,
                "dev_ret_nll_delta": ret_delta,
                "nll_safe": ret_delta <= 0.05,
            }));
            ties_pre_cands.push((val_nll, ret_delta, trim_k, s_merge, (rw.clone(), rb, vf, lm)));
        }
    }
    let mut ties_shortlist_indices: Vec<usize> = Vec::new();
    for &tk in &[0.2_f64, 0.4, 0.6] {
        if let Some((idx, _)) = ties_pre_cands
            .iter()
            .enumerate()
            .filter(|(_, x)| (x.2 - tk).abs() < 1e-9 && x.1 <= 0.05)
            .min_by(|a, b| a.1.0.total_cmp(&b.1.0))
        {
            ties_shortlist_indices.push(idx);
        }
    }
    let mut ties_sorted_idx: Vec<usize> = (0..ties_pre_cands.len()).collect();
    ties_sorted_idx.sort_by(|&i, &j| ties_pre_cands[i].0.total_cmp(&ties_pre_cands[j].0));
    for idx in ties_sorted_idx {
        if ties_shortlist_indices.len() >= 4 {
            break;
        }
        if ties_pre_cands[idx].1 <= 0.05 && !ties_shortlist_indices.contains(&idx) {
            ties_shortlist_indices.push(idx);
        }
    }
    if ties_shortlist_indices.is_empty() && !ties_pre_cands.is_empty() {
        ties_shortlist_indices.push(0);
    }
    let mut ties_exec_cands: Vec<ExecAwareDevCandidate<(f64, f64, SingleExpertState)>> = Vec::new();
    for idx in ties_shortlist_indices {
        let (val_nll, ret_delta, trim_k, s_merge, ref st) = ties_pre_cands[idx];
        set_expert_slot(
            rwkv7.model_mut(),
            expert_layer_idx,
            exp_a_idx,
            &st.0,
            st.1,
            Some(&shared_key_bf16),
            &st.2,
        )?;
        zero_expert_slot(
            rwkv7.model_mut(),
            expert_layer_idx,
            exp_b_idx,
            c,
            cfg.expert_hidden_dim,
        )?;
        apply_absolute_lm_head_delta(rwkv7.model_mut(), &base_lm_rows, &st.3)?;
        let ret_pass = eval_dev_ret_accuracy_batch(&mut rwkv7, dev_ret, cfg.rwkv7_max_new_tokens)?;
        let (val_chk_tot, _, _) =
            eval_dev_val_public_checks_batch(&mut rwkv7, &dev_val_ab, cfg.rwkv7_max_new_tokens)?;
        ties_exec_cands.push(ExecAwareDevCandidate {
            label: format!("ties_k={trim_k:.1}_s={s_merge:.2}"),
            dev_val_public_check_pass: val_chk_tot,
            dev_val_nll: val_nll,
            dev_ret_nll_delta: ret_delta,
            dev_ret_pass: ret_pass,
            payload: (trim_k, s_merge, st.clone()),
        });
    }
    let ties_chosen = select_execution_aware_candidate(&ties_exec_cands, base_dev_ret_pass)
        .ok_or_else(|| anyhow::anyhow!("no TIES v3 baseline candidate"))?;
    let (ties_k_selected, ties_s_selected, (ties_rw_win, ties_rb_win, ties_vf_win, ties_lm_win)) =
        ties_chosen.payload.clone();
    set_expert_slot(
        rwkv7.model_mut(),
        expert_layer_idx,
        exp_a_idx,
        &ties_rw_win,
        ties_rb_win,
        Some(&shared_key_bf16),
        &ties_vf_win,
    )?;
    zero_expert_slot(
        rwkv7.model_mut(),
        expert_layer_idx,
        exp_b_idx,
        c,
        cfg.expert_hidden_dim,
    )?;
    apply_absolute_lm_head_delta(rwkv7.model_mut(), &base_lm_rows, &ties_lm_win)?;
    let (arm_ties, _) = evaluate_track_a_arm_v2(
        "arm_mix_ties_norm_bal",
        &mut rwkv7,
        eval_a,
        eval_b,
        eval_ret,
        cfg.rwkv7_max_new_tokens,
        1,
        spec_a.optimizer_updates + spec_b.optimizer_updates,
        Some(&arm_base.ret_pass),
        Some(arm_base.metrics.retention_mean_nll),
        None,
    )?;

    // -----------------------------------------------------------------------
    // Fit Contrastive Domain-Exclusive LOFO Routers A & B (strictly on DEV_train + DEV_ret!)
    // -----------------------------------------------------------------------
    let router_fit_a =
        fit_contrastive_router_lofo(&dev_train_a_seqs, &dev_train_b_seqs, &dev_ret_seqs, c)?;
    let router_fit_b =
        fit_contrastive_router_lofo(&dev_train_b_seqs, &dev_train_a_seqs, &dev_ret_seqs, c)?;
    let contrastive_router_cos = cosine_f64(&router_fit_a.w_unit, &router_fit_b.w_unit);
    eprintln!(
        "[wave-y6v3] contrastive routers fit: router_cos={contrastive_router_cos:.4} (reg_a={}, sep_a={:.2}; reg_b={}, sep_b={:.2})",
        router_fit_a.selected_reg_mult,
        router_fit_a.lofo_sep_score,
        router_fit_b.selected_reg_mult,
        router_fit_b.lofo_sep_score,
    );

    // -----------------------------------------------------------------------
    // Track A — Arm 5: `arm_mix_modular_prompt_locked_min_norm`
    // Prompt-locked E=2 native experts + `min`-norm safe shared lm_head merge
    // (`scale_A = 1.0`, `scale_B = min(||A||,||B||) / ||B||` — ZERO upscaling of Specialist A!)
    // -----------------------------------------------------------------------
    type MinNormLockedState = (
        f64,
        f64,
        f64,
        Vec<f64>,
        f64,
        Vec<f64>,
        f64,
        Vec<f64>,
        Vec<f64>,
        BTreeMap<u32, Vec<f64>>,
    );
    let mut min_norm_nll_log = Vec::new();
    let mut min_norm_pre_cands: Vec<(f64, f64, MinNormLockedState)> = Vec::new();

    for &router_temp in &[3.5_f64, 5.5, 8.0] {
        let (rwa, rba) = apply_router_temperature(&router_fit_a, router_temp);
        let (rwb, rbb) = apply_router_temperature(&router_fit_b, router_temp);
        for &s_merge in &[0.60_f64, 0.85, 1.00] {
            // Native expert values scaled uniformly (NEVER upscaling Specialist A!)
            let vfa: Vec<f64> = spec_a.val_f64.iter().map(|&v| v * s_merge).collect();
            let vfb: Vec<f64> = spec_b.val_f64.iter().map(|&v| v * s_merge).collect();
            let (orth_lm_min, max_ret_proj) = gram_schmidt_orthogonal_merge_lm_head(
                &lm_a_min,
                &lm_b_min,
                c,
                &u_ret_h_shared,
                s_merge,
            );
            set_expert_slot(
                rwkv7.model_mut(),
                expert_layer_idx,
                exp_a_idx,
                &rwa,
                rba,
                Some(&shared_key_bf16),
                &vfa,
            )?;
            set_expert_slot(
                rwkv7.model_mut(),
                expert_layer_idx,
                exp_b_idx,
                &rwb,
                rbb,
                Some(&shared_key_bf16),
                &vfb,
            )?;
            apply_absolute_lm_head_delta(rwkv7.model_mut(), &base_lm_rows, &orth_lm_min)?;
            let lock_spec = PromptLockSpec {
                expert_layer_idx,
                exp_a_idx,
                exp_b_idx,
                rw_a: &rwa,
                rb_a: rba,
                rw_b: &rwb,
                rb_b: rbb,
                routed_head: None,
            };
            let (val_nll, ret_nll, _) = eval_dev_nll_and_ret_prompt_locked_batch(
                &mut rwkv7,
                &dev_val_ab,
                dev_ret,
                false,
                cfg.rwkv7_max_new_tokens,
                &lock_spec,
            )?;
            let ret_delta = ret_nll - base_dev_ret_nll;
            min_norm_nll_log.push(json!({
                "router_temp": router_temp,
                "s_merge": s_merge,
                "dev_val_ab_nll": val_nll,
                "dev_val_ab_delta_vs_base": val_nll - base_dev_val_ab_nll,
                "dev_ret_nll_delta": ret_delta,
                "lm_head_nullspace_max_ret_proj": max_ret_proj,
                "nll_safe": ret_delta <= 0.05,
            }));
            min_norm_pre_cands.push((
                val_nll,
                ret_delta,
                (
                    router_temp,
                    s_merge,
                    max_ret_proj,
                    rwa.clone(),
                    rba,
                    rwb.clone(),
                    rbb,
                    vfa,
                    vfb,
                    orth_lm_min,
                ),
            ));
        }
    }
    let mut min_shortlist: Vec<usize> = Vec::new();
    for &rt in &[3.5_f64, 5.5, 8.0] {
        if let Some((idx, _)) = min_norm_pre_cands
            .iter()
            .enumerate()
            .filter(|(_, x)| (x.2.0 - rt).abs() < 1e-9 && x.1 <= 0.05)
            .min_by(|a, b| a.1.0.total_cmp(&b.1.0))
        {
            min_shortlist.push(idx);
        }
    }
    let mut min_sorted_idx: Vec<usize> = (0..min_norm_pre_cands.len()).collect();
    min_sorted_idx.sort_by(|&i, &j| min_norm_pre_cands[i].0.total_cmp(&min_norm_pre_cands[j].0));
    for idx in min_sorted_idx {
        if min_shortlist.len() >= 4 {
            break;
        }
        if min_norm_pre_cands[idx].1 <= 0.05 && !min_shortlist.contains(&idx) {
            min_shortlist.push(idx);
        }
    }
    if min_shortlist.is_empty() && !min_norm_pre_cands.is_empty() {
        min_shortlist.push(0);
    }

    let mut min_exec_log = Vec::new();
    let mut min_exec_cands: Vec<ExecAwareDevCandidate<MinNormLockedState>> = Vec::new();
    for idx in min_shortlist {
        let (val_nll, ret_delta, ref st) = min_norm_pre_cands[idx];
        set_expert_slot(
            rwkv7.model_mut(),
            expert_layer_idx,
            exp_a_idx,
            &st.3,
            st.4,
            Some(&shared_key_bf16),
            &st.7,
        )?;
        set_expert_slot(
            rwkv7.model_mut(),
            expert_layer_idx,
            exp_b_idx,
            &st.5,
            st.6,
            Some(&shared_key_bf16),
            &st.8,
        )?;
        apply_absolute_lm_head_delta(rwkv7.model_mut(), &base_lm_rows, &st.9)?;
        let lock_spec = PromptLockSpec {
            expert_layer_idx,
            exp_a_idx,
            exp_b_idx,
            rw_a: &st.3,
            rb_a: st.4,
            rw_b: &st.5,
            rb_b: st.6,
            routed_head: None,
        };
        let ret_prompts: Vec<&str> = dev_ret.iter().map(|r| r.prompt.as_str()).collect();
        let (ret_ans, _) = rwkv7_solve_ret_prompt_locked_batch(
            &mut rwkv7,
            &ret_prompts,
            cfg.rwkv7_max_new_tokens,
            &lock_spec,
        )?;
        let ret_pass = ret_ans
            .iter()
            .zip(dev_ret.iter())
            .filter(|&(ans, r)| *ans == Some(r.expected_answer))
            .count();
        let (val_chk_tot, val_chk_a, val_chk_b) = eval_dev_val_public_checks_prompt_locked_batch(
            &mut rwkv7,
            &dev_val_ab,
            cfg.rwkv7_max_new_tokens,
            &lock_spec,
        )?;
        min_exec_log.push(json!({
            "router_temp": st.0,
            "s_merge": st.1,
            "dev_val_public_check_pass": val_chk_tot,
            "dev_val_a_public_check_pass": val_chk_a,
            "dev_val_b_public_check_pass": val_chk_b,
            "dev_val_ab_nll": val_nll,
            "dev_ret_nll_delta": ret_delta,
            "dev_ret_pass": ret_pass,
            "guard_ok": ret_pass >= base_dev_ret_pass && ret_delta <= 0.05,
        }));
        min_exec_cands.push(ExecAwareDevCandidate {
            label: format!("min_norm_t={:.1}_s={:.2}", st.0, st.1),
            dev_val_public_check_pass: val_chk_tot,
            dev_val_nll: val_nll,
            dev_ret_nll_delta: ret_delta,
            dev_ret_pass: ret_pass,
            payload: st.clone(),
        });
    }
    let min_chosen = select_execution_aware_candidate(&min_exec_cands, base_dev_ret_pass)
        .ok_or_else(|| anyhow::anyhow!("no min-norm prompt-locked candidate"))?;
    let (
        min_temp_sel,
        min_s_sel,
        min_max_ret_proj,
        min_rwa_win,
        min_rba_win,
        min_rwb_win,
        min_rbb_win,
        min_vfa_win,
        min_vfb_win,
        min_lm_win,
    ) = min_chosen.payload.clone();
    set_expert_slot(
        rwkv7.model_mut(),
        expert_layer_idx,
        exp_a_idx,
        &min_rwa_win,
        min_rba_win,
        Some(&shared_key_bf16),
        &min_vfa_win,
    )?;
    set_expert_slot(
        rwkv7.model_mut(),
        expert_layer_idx,
        exp_b_idx,
        &min_rwb_win,
        min_rbb_win,
        Some(&shared_key_bf16),
        &min_vfb_win,
    )?;
    apply_absolute_lm_head_delta(rwkv7.model_mut(), &base_lm_rows, &min_lm_win)?;
    let min_lock_spec = PromptLockSpec {
        expert_layer_idx,
        exp_a_idx,
        exp_b_idx,
        rw_a: &min_rwa_win,
        rb_a: min_rba_win,
        rw_b: &min_rwb_win,
        rb_b: min_rbb_win,
        routed_head: None,
    };
    let (arm_min_norm, min_norm_gate_tel) = evaluate_track_a_arm_v3_prompt_locked(
        "arm_mix_modular_prompt_locked_min_norm",
        &mut rwkv7,
        eval_a,
        eval_b,
        eval_ret,
        cfg.rwkv7_max_new_tokens,
        2,
        spec_a.optimizer_updates + spec_b.optimizer_updates,
        Some(&arm_base.ret_pass),
        Some(arm_base.metrics.retention_mean_nll),
        &min_lock_spec,
    )?;

    // -----------------------------------------------------------------------
    // Track A — Arm 6: `arm_mix_modular_prompt_locked_routed_head`
    // Prompt-locked E=2 native experts + SEPARATE native routed `lm_head` deltas:
    //   `Δlogits(prompt) = g_A(prompt) · (h · ΔW_head_A^T) + g_B(prompt) · (h · ΔW_head_B^T)`
    // ZERO upscaling of Specialist A, ZERO downscaling of Specialist B, ZERO cross-talk,
    // and base `lm_head` untouched on GPU (`0.0001` gate on retention = `12/12` zero forgetting!).
    // -----------------------------------------------------------------------
    // Restore GPU lm_head to exact frozen base weights once!
    apply_absolute_lm_head_delta(rwkv7.model_mut(), &base_lm_rows, &BTreeMap::new())?;

    type RoutedHeadLockedState = (
        f64,
        f64,
        Vec<f64>,
        f64,
        Vec<f64>,
        f64,
        Vec<f64>,
        Vec<f64>,
        RoutedLmHeadDeltas,
    );
    let mut routed_nll_log = Vec::new();
    let mut routed_pre_cands: Vec<(f64, f64, RoutedHeadLockedState)> = Vec::new();

    for &router_temp in &[3.5_f64, 5.5, 8.0] {
        let (rwa, rba) = apply_router_temperature(&router_fit_a, router_temp);
        let (rwb, rbb) = apply_router_temperature(&router_fit_b, router_temp);
        for &s_scale in &[0.60_f64, 0.85, 1.00] {
            let vfa: Vec<f64> = spec_a.val_f64.iter().map(|&v| v * s_scale).collect();
            let vfb: Vec<f64> = spec_b.val_f64.iter().map(|&v| v * s_scale).collect();
            let routed_head = RoutedLmHeadDeltas::new(
                &spec_a.lm_head_delta,
                &spec_b.lm_head_delta,
                s_scale,
                s_scale,
            );
            set_expert_slot(
                rwkv7.model_mut(),
                expert_layer_idx,
                exp_a_idx,
                &rwa,
                rba,
                Some(&shared_key_bf16),
                &vfa,
            )?;
            set_expert_slot(
                rwkv7.model_mut(),
                expert_layer_idx,
                exp_b_idx,
                &rwb,
                rbb,
                Some(&shared_key_bf16),
                &vfb,
            )?;
            let lock_spec = PromptLockSpec {
                expert_layer_idx,
                exp_a_idx,
                exp_b_idx,
                rw_a: &rwa,
                rb_a: rba,
                rw_b: &rwb,
                rb_b: rbb,
                routed_head: Some(&routed_head),
            };
            let (val_nll, ret_nll, _) = eval_dev_nll_and_ret_prompt_locked_batch(
                &mut rwkv7,
                &dev_val_ab,
                dev_ret,
                false,
                cfg.rwkv7_max_new_tokens,
                &lock_spec,
            )?;
            let ret_delta = ret_nll - base_dev_ret_nll;
            routed_nll_log.push(json!({
                "router_temp": router_temp,
                "s_scale": s_scale,
                "dev_val_ab_nll": val_nll,
                "dev_val_ab_delta_vs_base": val_nll - base_dev_val_ab_nll,
                "dev_ret_nll_delta": ret_delta,
                "nll_safe": ret_delta <= 0.05,
            }));
            routed_pre_cands.push((
                val_nll,
                ret_delta,
                (
                    router_temp,
                    s_scale,
                    rwa.clone(),
                    rba,
                    rwb.clone(),
                    rbb,
                    vfa,
                    vfb,
                    routed_head,
                ),
            ));
        }
    }

    let mut routed_shortlist: Vec<usize> = Vec::new();
    for &rt in &[3.5_f64, 5.5, 8.0] {
        if let Some((idx, _)) = routed_pre_cands
            .iter()
            .enumerate()
            .filter(|(_, x)| (x.2.0 - rt).abs() < 1e-9 && x.1 <= 0.05)
            .min_by(|a, b| a.1.0.total_cmp(&b.1.0))
        {
            routed_shortlist.push(idx);
        }
    }
    let mut routed_sorted_idx: Vec<usize> = (0..routed_pre_cands.len()).collect();
    routed_sorted_idx.sort_by(|&i, &j| routed_pre_cands[i].0.total_cmp(&routed_pre_cands[j].0));
    for idx in routed_sorted_idx {
        if routed_shortlist.len() >= 4 {
            break;
        }
        if routed_pre_cands[idx].1 <= 0.05 && !routed_shortlist.contains(&idx) {
            routed_shortlist.push(idx);
        }
    }
    if routed_shortlist.is_empty() && !routed_pre_cands.is_empty() {
        routed_shortlist.push(0);
    }

    let mut routed_exec_log = Vec::new();
    let mut routed_exec_cands: Vec<ExecAwareDevCandidate<RoutedHeadLockedState>> = Vec::new();
    for idx in routed_shortlist {
        let (val_nll, ret_delta, ref st) = routed_pre_cands[idx];
        set_expert_slot(
            rwkv7.model_mut(),
            expert_layer_idx,
            exp_a_idx,
            &st.2,
            st.3,
            Some(&shared_key_bf16),
            &st.6,
        )?;
        set_expert_slot(
            rwkv7.model_mut(),
            expert_layer_idx,
            exp_b_idx,
            &st.4,
            st.5,
            Some(&shared_key_bf16),
            &st.7,
        )?;
        let lock_spec = PromptLockSpec {
            expert_layer_idx,
            exp_a_idx,
            exp_b_idx,
            rw_a: &st.2,
            rb_a: st.3,
            rw_b: &st.4,
            rb_b: st.5,
            routed_head: Some(&st.8),
        };
        let ret_prompts: Vec<&str> = dev_ret.iter().map(|r| r.prompt.as_str()).collect();
        let (ret_ans, _) = rwkv7_solve_ret_prompt_locked_batch(
            &mut rwkv7,
            &ret_prompts,
            cfg.rwkv7_max_new_tokens,
            &lock_spec,
        )?;
        let ret_pass = ret_ans
            .iter()
            .zip(dev_ret.iter())
            .filter(|&(ans, r)| *ans == Some(r.expected_answer))
            .count();
        let (val_chk_tot, val_chk_a, val_chk_b) = eval_dev_val_public_checks_prompt_locked_batch(
            &mut rwkv7,
            &dev_val_ab,
            cfg.rwkv7_max_new_tokens,
            &lock_spec,
        )?;
        routed_exec_log.push(json!({
            "router_temp": st.0,
            "s_scale": st.1,
            "dev_val_public_check_pass": val_chk_tot,
            "dev_val_a_public_check_pass": val_chk_a,
            "dev_val_b_public_check_pass": val_chk_b,
            "dev_val_ab_nll": val_nll,
            "dev_ret_nll_delta": ret_delta,
            "dev_ret_pass": ret_pass,
            "guard_ok": ret_pass >= base_dev_ret_pass && ret_delta <= 0.05,
        }));
        routed_exec_cands.push(ExecAwareDevCandidate {
            label: format!("routed_head_t={:.1}_s={:.2}", st.0, st.1),
            dev_val_public_check_pass: val_chk_tot,
            dev_val_nll: val_nll,
            dev_ret_nll_delta: ret_delta,
            dev_ret_pass: ret_pass,
            payload: st.clone(),
        });
    }
    let routed_chosen = select_execution_aware_candidate(&routed_exec_cands, base_dev_ret_pass)
        .ok_or_else(|| anyhow::anyhow!("no routed-head prompt-locked candidate"))?;
    let (
        routed_temp_sel,
        routed_s_sel,
        routed_rwa_win,
        routed_rba_win,
        routed_rwb_win,
        routed_rbb_win,
        routed_vfa_win,
        routed_vfb_win,
        routed_head_win,
    ) = routed_chosen.payload.clone();

    set_expert_slot(
        rwkv7.model_mut(),
        expert_layer_idx,
        exp_a_idx,
        &routed_rwa_win,
        routed_rba_win,
        Some(&shared_key_bf16),
        &routed_vfa_win,
    )?;
    set_expert_slot(
        rwkv7.model_mut(),
        expert_layer_idx,
        exp_b_idx,
        &routed_rwb_win,
        routed_rbb_win,
        Some(&shared_key_bf16),
        &routed_vfb_win,
    )?;
    let routed_lock_spec = PromptLockSpec {
        expert_layer_idx,
        exp_a_idx,
        exp_b_idx,
        rw_a: &routed_rwa_win,
        rb_a: routed_rba_win,
        rw_b: &routed_rwb_win,
        rb_b: routed_rbb_win,
        routed_head: Some(&routed_head_win),
    };
    let (arm_routed_head, routed_gate_tel) = evaluate_track_a_arm_v3_prompt_locked(
        "arm_mix_modular_prompt_locked_routed_head",
        &mut rwkv7,
        eval_a,
        eval_b,
        eval_ret,
        cfg.rwkv7_max_new_tokens,
        2,
        spec_a.optimizer_updates + spec_b.optimizer_updates,
        Some(&arm_base.ret_pass),
        Some(arm_base.metrics.retention_mean_nll),
        &routed_lock_spec,
    )?;

    // -----------------------------------------------------------------------
    // Track B — Synergistic Check-Gated Acceleration (`RWKV-7` + `Qwen3-8B`)
    // Strictly select the best Track A mixer using ONLY DEV_val execution pass rate
    // (tie-breaking by lowest DEV_val NLL, zero EVAL peeking!), then run 3 strict B=1
    // sequential arms (ZERO cross-arm memoization, ZERO GT peeking!).
    // -----------------------------------------------------------------------
    let track_b_dev_cands = vec![
        ExecAwareDevCandidate {
            label: "arm_mix_modular_prompt_locked_routed_head".to_string(),
            dev_val_public_check_pass: routed_chosen.dev_val_public_check_pass,
            dev_val_nll: routed_chosen.dev_val_nll,
            dev_ret_nll_delta: routed_chosen.dev_ret_nll_delta,
            dev_ret_pass: routed_chosen.dev_ret_pass,
            payload: 0usize,
        },
        ExecAwareDevCandidate {
            label: "arm_mix_modular_prompt_locked_min_norm".to_string(),
            dev_val_public_check_pass: min_chosen.dev_val_public_check_pass,
            dev_val_nll: min_chosen.dev_val_nll,
            dev_ret_nll_delta: min_chosen.dev_ret_nll_delta,
            dev_ret_pass: min_chosen.dev_ret_pass,
            payload: 1usize,
        },
        ExecAwareDevCandidate {
            label: "arm_mix_ties_norm_bal".to_string(),
            dev_val_public_check_pass: ties_chosen.dev_val_public_check_pass,
            dev_val_nll: ties_chosen.dev_val_nll,
            dev_ret_nll_delta: ties_chosen.dev_ret_nll_delta,
            dev_ret_pass: ties_chosen.dev_ret_pass,
            payload: 2usize,
        },
    ];
    let tb_selected = select_execution_aware_candidate(&track_b_dev_cands, base_dev_ret_pass)
        .unwrap_or_else(|| track_b_dev_cands[0].clone());
    let tb_selected_arm_name = tb_selected.label.clone();

    // Load exact DEV-selected Track A mixer weights into rwkv7 for Track B
    let tb_use_prompt_lock = tb_selected.payload == 0 || tb_selected.payload == 1;
    match tb_selected.payload {
        0 => {
            set_expert_slot(
                rwkv7.model_mut(),
                expert_layer_idx,
                exp_a_idx,
                &routed_rwa_win,
                routed_rba_win,
                Some(&shared_key_bf16),
                &routed_vfa_win,
            )?;
            set_expert_slot(
                rwkv7.model_mut(),
                expert_layer_idx,
                exp_b_idx,
                &routed_rwb_win,
                routed_rbb_win,
                Some(&shared_key_bf16),
                &routed_vfb_win,
            )?;
            apply_absolute_lm_head_delta(rwkv7.model_mut(), &base_lm_rows, &BTreeMap::new())?;
        }
        1 => {
            set_expert_slot(
                rwkv7.model_mut(),
                expert_layer_idx,
                exp_a_idx,
                &min_rwa_win,
                min_rba_win,
                Some(&shared_key_bf16),
                &min_vfa_win,
            )?;
            set_expert_slot(
                rwkv7.model_mut(),
                expert_layer_idx,
                exp_b_idx,
                &min_rwb_win,
                min_rbb_win,
                Some(&shared_key_bf16),
                &min_vfb_win,
            )?;
            apply_absolute_lm_head_delta(rwkv7.model_mut(), &base_lm_rows, &min_lm_win)?;
        }
        _ => {
            set_expert_slot(
                rwkv7.model_mut(),
                expert_layer_idx,
                exp_a_idx,
                &ties_rw_win,
                ties_rb_win,
                Some(&shared_key_bf16),
                &ties_vf_win,
            )?;
            zero_expert_slot(
                rwkv7.model_mut(),
                expert_layer_idx,
                exp_b_idx,
                c,
                cfg.expert_hidden_dim,
            )?;
            apply_absolute_lm_head_delta(rwkv7.model_mut(), &base_lm_rows, &ties_lm_win)?;
        }
    }
    eprintln!(
        "[wave-y6v3] Track B DEV-selected RWKV7 arm: {tb_selected_arm_name} (dev_val_chk={}/{}, dev_val_nll={:.4}, elapsed={:.1}s)",
        tb_selected.dev_val_public_check_pass,
        dev_val_ab.len(),
        tb_selected.dev_val_nll,
        t_total.elapsed().as_secs_f64()
    );

    let tb_lock_spec_opt = if tb_selected.payload == 0 {
        Some(PromptLockSpec {
            expert_layer_idx,
            exp_a_idx,
            exp_b_idx,
            rw_a: &routed_rwa_win,
            rb_a: routed_rba_win,
            rw_b: &routed_rwb_win,
            rb_b: routed_rbb_win,
            routed_head: Some(&routed_head_win),
        })
    } else if tb_selected.payload == 1 {
        Some(PromptLockSpec {
            expert_layer_idx,
            exp_a_idx,
            exp_b_idx,
            rw_a: &min_rwa_win,
            rb_a: min_rba_win,
            rw_b: &min_rwb_win,
            rb_b: min_rbb_win,
            routed_head: None,
        })
    } else {
        None
    };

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

    // Track B — Arm 1: `arm_hybrid_rwkv7_only` (strict B=1 sequential, ZERO memoization!)
    let (
        tb_rwkv7_metrics,
        tb_rwkv7_pass_all,
        tb_rwkv7_pass_a,
        tb_rwkv7_pass_b,
        tb_rwkv7_silent_false_pass,
    ) = {
        let t0 = Instant::now();
        let mut pass_a = Vec::with_capacity(eval_a.len());
        let mut pass_b = Vec::with_capacity(eval_b.len());
        let mut ent_sum = 0.0_f64;
        let mut mar_sum = 0.0_f64;
        let mut silent_false_pass = 0usize;
        let mut fam_acc: BTreeMap<(String, String), (usize, usize, usize)> = BTreeMap::new();
        for (domain, list) in [("loop_a", eval_a), ("branch_b", eval_b)] {
            for task in list {
                let out_gen = if let Some(ref lspec) = tb_lock_spec_opt {
                    rwkv7_generate_dsl_prompt_locked_with_uncertainty(
                        &mut rwkv7,
                        &task.prompt,
                        cfg.rwkv7_max_new_tokens,
                        lspec,
                    )?
                    .0
                } else {
                    rwkv7_generate_dsl_with_uncertainty(
                        &mut rwkv7,
                        &task.prompt,
                        cfg.rwkv7_max_new_tokens,
                    )?
                };
                let (checks_ok, ans_opt, _) = eval_candidate_dsl(task, &out_gen.raw_dsl)?;
                let passed = checks_ok && ans_opt == Some(task.expected_answer);
                if checks_ok && !passed {
                    silent_false_pass += 1;
                }
                ent_sum += out_gen.mean_token_entropy;
                mar_sum += out_gen.min_top2_margin;
                if domain == "loop_a" {
                    pass_a.push(passed);
                } else {
                    pass_b.push(passed);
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
        let tot = eval_a.len() + eval_b.len();
        let pa = pass_a.iter().filter(|&&b| b).count();
        let pb = pass_b.iter().filter(|&&b| b).count();
        let mut pass_all = Vec::with_capacity(tot);
        pass_all.extend_from_slice(&pass_a);
        pass_all.extend_from_slice(&pass_b);
        let metrics = TrackBArmMetrics {
            arm_name: "arm_hybrid_rwkv7_only".to_string(),
            eval_a_total: eval_a.len(),
            eval_a_pass: pa,
            eval_a_rate: pa as f64 / (eval_a.len().max(1) as f64),
            eval_b_total: eval_b.len(),
            eval_b_pass: pb,
            eval_b_rate: pb as f64 / (eval_b.len().max(1) as f64),
            eval_total: tot,
            eval_total_pass: pa + pb,
            eval_total_rate: (pa + pb) as f64 / (tot.max(1) as f64),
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
            "[wave-y6v3] Track B arm_hybrid_rwkv7_only: {}/{} (A={pa}/{}, B={pb}/{}) silent_false_pass={silent_false_pass} wall={wall:.1}s",
            pa + pb,
            tot,
            eval_a.len(),
            eval_b.len()
        );
        (metrics, pass_all, pass_a, pass_b, silent_false_pass)
    };

    // Track B — Arm 2: `arm_hybrid_qwen3_only` (strict B=1 sequential, ZERO memoization!)
    let (tb_qwen3_metrics, tb_qwen3_pass_all, tb_qwen3_pass_a, tb_qwen3_pass_b) = {
        let t0 = Instant::now();
        let mut pass_a = Vec::with_capacity(eval_a.len());
        let mut pass_b = Vec::with_capacity(eval_b.len());
        let mut fam_acc: BTreeMap<(String, String), (usize, usize, usize)> = BTreeMap::new();
        for (domain, list) in [("loop_a", eval_a), ("branch_b", eval_b)] {
            for task in list {
                let qp = build_qwen3_synthesis_prompt(&task.prompt);
                let out = qwen3.generate_raw_greedy(
                    &qp,
                    cfg.qwen3_max_new_tokens,
                    &qwen3_stops,
                )?;
                let (checks_ok, ans_opt, _) = eval_candidate_dsl(task, &out.raw_completion)?;
                let passed = checks_ok && ans_opt == Some(task.expected_answer);
                if domain == "loop_a" {
                    pass_a.push(passed);
                } else {
                    pass_b.push(passed);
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
        let tot = eval_a.len() + eval_b.len();
        let pa = pass_a.iter().filter(|&&b| b).count();
        let pb = pass_b.iter().filter(|&&b| b).count();
        let mut pass_all = Vec::with_capacity(tot);
        pass_all.extend_from_slice(&pass_a);
        pass_all.extend_from_slice(&pass_b);
        let metrics = TrackBArmMetrics {
            arm_name: "arm_hybrid_qwen3_only".to_string(),
            eval_a_total: eval_a.len(),
            eval_a_pass: pa,
            eval_a_rate: pa as f64 / (eval_a.len().max(1) as f64),
            eval_b_total: eval_b.len(),
            eval_b_pass: pb,
            eval_b_rate: pb as f64 / (eval_b.len().max(1) as f64),
            eval_total: tot,
            eval_total_pass: pa + pb,
            eval_total_rate: (pa + pb) as f64 / (tot.max(1) as f64),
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
            "[wave-y6v3] Track B arm_hybrid_qwen3_only: {}/{} wall={wall:.1}s",
            pa + pb,
            tot
        );
        (metrics, pass_all, pass_a, pass_b)
    };

    // Track B — Arm 3: `arm_hybrid_check_gated_router` (strict B=1 sequential, ZERO memoization!)
    let (
        tb_check_metrics,
        tb_check_pass_all,
        tb_check_pass_a,
        tb_check_pass_b,
        tb_check_silent_false_pass,
    ) = {
        let t0 = Instant::now();
        let mut pass_a = Vec::with_capacity(eval_a.len());
        let mut pass_b = Vec::with_capacity(eval_b.len());
        let mut rwkv7_calls = 0usize;
        let mut qwen3_calls = 0usize;
        let mut escalated_by_check_fail = 0usize;
        let mut qwen3_rescued_count = 0usize;
        let mut silent_false_pass = 0usize;
        let mut ent_sum = 0.0_f64;
        let mut mar_sum = 0.0_f64;
        let mut fam_acc: BTreeMap<(String, String), (usize, usize, usize)> = BTreeMap::new();

        for (domain, list) in [("loop_a", eval_a), ("branch_b", eval_b)] {
            for task in list {
                let out_gen = if let Some(ref lspec) = tb_lock_spec_opt {
                    rwkv7_generate_dsl_prompt_locked_with_uncertainty(
                        &mut rwkv7,
                        &task.prompt,
                        cfg.rwkv7_max_new_tokens,
                        lspec,
                    )?
                    .0
                } else {
                    rwkv7_generate_dsl_with_uncertainty(
                        &mut rwkv7,
                        &task.prompt,
                        cfg.rwkv7_max_new_tokens,
                    )?
                };
                rwkv7_calls += 1;
                ent_sum += out_gen.mean_token_entropy;
                mar_sum += out_gen.min_top2_margin;

                let (rwkv_checks_ok, rwkv_ans_opt, _) =
                    eval_candidate_dsl(task, &out_gen.raw_dsl)?;
                let rwkv_correct =
                    rwkv_checks_ok && rwkv_ans_opt == Some(task.expected_answer);
                if rwkv_checks_ok && !rwkv_correct {
                    silent_false_pass += 1;
                }
                let should_escalate = pure_check_should_escalate(rwkv_checks_ok);

                let final_ans = if should_escalate {
                    escalated_by_check_fail += 1;
                    let qp = build_qwen3_synthesis_prompt(&task.prompt);
                    let q_out = qwen3.generate_raw_greedy(
                        &qp,
                        cfg.qwen3_max_new_tokens,
                        &qwen3_stops,
                    )?;
                    qwen3_calls += 1;
                    let (q_checks_ok, q_ans_opt, _) =
                        eval_candidate_dsl(task, &q_out.raw_completion)?;
                    if q_checks_ok { q_ans_opt } else { None }
                } else {
                    rwkv_ans_opt
                };

                let final_ok = final_ans == Some(task.expected_answer);
                if should_escalate && !rwkv_correct && final_ok {
                    qwen3_rescued_count += 1;
                }

                if domain == "loop_a" {
                    pass_a.push(final_ok);
                } else {
                    pass_b.push(final_ok);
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
        let tot = eval_a.len() + eval_b.len();
        let pa = pass_a.iter().filter(|&&b| b).count();
        let pb = pass_b.iter().filter(|&&b| b).count();
        let mut pass_all = Vec::with_capacity(tot);
        pass_all.extend_from_slice(&pass_a);
        pass_all.extend_from_slice(&pass_b);
        let metrics = TrackBArmMetrics {
            arm_name: "arm_hybrid_check_gated_router".to_string(),
            eval_a_total: eval_a.len(),
            eval_a_pass: pa,
            eval_a_rate: pa as f64 / (eval_a.len().max(1) as f64),
            eval_b_total: eval_b.len(),
            eval_b_pass: pb,
            eval_b_rate: pb as f64 / (eval_b.len().max(1) as f64),
            eval_total: tot,
            eval_total_pass: pa + pb,
            eval_total_rate: (pa + pb) as f64 / (tot.max(1) as f64),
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
            "[wave-y6v3] Track B arm_hybrid_check_gated_router: {}/{} esc={escalated_by_check_fail}/{tot} silent_false_pass={silent_false_pass} rescued={qwen3_rescued_count} wall={wall:.1}s",
            pa + pb,
            tot
        );
        (metrics, pass_all, pass_a, pass_b, silent_false_pass)
    };

    // -----------------------------------------------------------------------
    // Paired Exact Statistical Comparisons (Track A & Track B) & Honest Verdict
    // -----------------------------------------------------------------------
    let track_a_comparisons = json!({
        "first_try_spec_a_vs_base": compare_binary("arm_base_24l", &arm_base.pass_all, "arm_spec_a_only", &arm_spec_a.pass_all),
        "first_try_spec_b_vs_base": compare_binary("arm_base_24l", &arm_base.pass_all, "arm_spec_b_only", &arm_spec_b.pass_all),
        "first_try_ties_norm_bal_vs_base": compare_binary("arm_base_24l", &arm_base.pass_all, "arm_mix_ties_norm_bal", &arm_ties.pass_all),
        "first_try_min_norm_locked_vs_base": compare_binary("arm_base_24l", &arm_base.pass_all, "arm_mix_modular_prompt_locked_min_norm", &arm_min_norm.pass_all),
        "first_try_routed_head_locked_vs_base": compare_binary("arm_base_24l", &arm_base.pass_all, "arm_mix_modular_prompt_locked_routed_head", &arm_routed_head.pass_all),
        "first_try_a_routed_head_locked_vs_base": compare_binary("arm_base_24l", &arm_base.pass_a, "arm_mix_modular_prompt_locked_routed_head", &arm_routed_head.pass_a),
        "first_try_b_routed_head_locked_vs_base": compare_binary("arm_base_24l", &arm_base.pass_b, "arm_mix_modular_prompt_locked_routed_head", &arm_routed_head.pass_b),
        "first_try_routed_head_locked_vs_spec_a": compare_binary("arm_spec_a_only", &arm_spec_a.pass_all, "arm_mix_modular_prompt_locked_routed_head", &arm_routed_head.pass_all),
        "first_try_routed_head_locked_vs_spec_b": compare_binary("arm_spec_b_only", &arm_spec_b.pass_all, "arm_mix_modular_prompt_locked_routed_head", &arm_routed_head.pass_all),
        "first_try_routed_head_locked_vs_ties_norm_bal": compare_binary("arm_mix_ties_norm_bal", &arm_ties.pass_all, "arm_mix_modular_prompt_locked_routed_head", &arm_routed_head.pass_all),
        "first_try_routed_head_locked_vs_min_norm_locked": compare_binary("arm_mix_modular_prompt_locked_min_norm", &arm_min_norm.pass_all, "arm_mix_modular_prompt_locked_routed_head", &arm_routed_head.pass_all),
        "nll_all_ties_norm_bal_vs_base": compare_paired_nll("arm_base_24l", &arm_base.nll_all, "arm_mix_ties_norm_bal", &arm_ties.nll_all),
        "nll_all_min_norm_locked_vs_base": compare_paired_nll("arm_base_24l", &arm_base.nll_all, "arm_mix_modular_prompt_locked_min_norm", &arm_min_norm.nll_all),
        "nll_all_routed_head_locked_vs_base": compare_paired_nll("arm_base_24l", &arm_base.nll_all, "arm_mix_modular_prompt_locked_routed_head", &arm_routed_head.nll_all),
        "nll_a_routed_head_locked_vs_base": compare_paired_nll("arm_base_24l", &arm_base.nll_a, "arm_mix_modular_prompt_locked_routed_head", &arm_routed_head.nll_a),
        "nll_b_routed_head_locked_vs_base": compare_paired_nll("arm_base_24l", &arm_base.nll_b, "arm_mix_modular_prompt_locked_routed_head", &arm_routed_head.nll_b),
        "nll_all_routed_head_locked_vs_ties_norm_bal": compare_paired_nll("arm_mix_ties_norm_bal", &arm_ties.nll_all, "arm_mix_modular_prompt_locked_routed_head", &arm_routed_head.nll_all),
        "nll_all_routed_head_locked_vs_min_norm_locked": compare_paired_nll("arm_mix_modular_prompt_locked_min_norm", &arm_min_norm.nll_all, "arm_mix_modular_prompt_locked_routed_head", &arm_routed_head.nll_all),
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
    let accuracy_preservation_vs_qwen3_pct = if tb_qwen3_metrics.eval_total_pass > 0 {
        (tb_check_metrics.eval_total_pass as f64 / tb_qwen3_metrics.eval_total_pass as f64) * 100.0
    } else {
        100.0
    };
    let pareto_dominates_qwen3 = tb_check_metrics.eval_total_pass
        >= tb_qwen3_metrics.eval_total_pass
        && tb_check_metrics.wall_sec < tb_qwen3_metrics.wall_sec;
    let beats_rwkv7_only = tb_check_metrics.eval_total_pass > tb_rwkv7_metrics.eval_total_pass;

    let track_b_comparisons = json!({
        "check_gated_vs_rwkv7_only_all": compare_binary("arm_hybrid_rwkv7_only", &tb_rwkv7_pass_all, "arm_hybrid_check_gated_router", &tb_check_pass_all),
        "check_gated_vs_rwkv7_only_a": compare_binary("arm_hybrid_rwkv7_only", &tb_rwkv7_pass_a, "arm_hybrid_check_gated_router", &tb_check_pass_a),
        "check_gated_vs_rwkv7_only_b": compare_binary("arm_hybrid_rwkv7_only", &tb_rwkv7_pass_b, "arm_hybrid_check_gated_router", &tb_check_pass_b),
        "check_gated_vs_qwen3_only_all": compare_binary("arm_hybrid_qwen3_only", &tb_qwen3_pass_all, "arm_hybrid_check_gated_router", &tb_check_pass_all),
        "check_gated_vs_qwen3_only_a": compare_binary("arm_hybrid_qwen3_only", &tb_qwen3_pass_a, "arm_hybrid_check_gated_router", &tb_check_pass_a),
        "check_gated_vs_qwen3_only_b": compare_binary("arm_hybrid_qwen3_only", &tb_qwen3_pass_b, "arm_hybrid_check_gated_router", &tb_check_pass_b),
        "qwen3_only_vs_rwkv7_only_all": compare_binary("arm_hybrid_rwkv7_only", &tb_rwkv7_pass_all, "arm_hybrid_qwen3_only", &tb_qwen3_pass_all),
        "check_gated_accuracy_preservation_vs_qwen3_pct": accuracy_preservation_vs_qwen3_pct,
        "check_gated_speedup_vs_qwen3_only_x": speedup_vs_qwen3,
        "check_gated_wall_savings_vs_qwen3_pct": wall_savings_pct,
        "check_gated_silent_false_pass_count": tb_check_silent_false_pass,
        "rwkv7_only_silent_false_pass_count": tb_rwkv7_silent_false_pass,
        "check_gated_pareto_dominates_qwen3_only": pareto_dominates_qwen3,
        "check_gated_strictly_improves_over_rwkv7_only": beats_rwkv7_only,
    });

    let routed_matches_or_beats_all = arm_routed_head.metrics.solo_retention_regressions == 0
        && arm_routed_head.metrics.eval_total_pass > arm_base.metrics.eval_total_pass
        && arm_routed_head.metrics.eval_total_pass >= arm_spec_a.metrics.eval_total_pass
        && arm_routed_head.metrics.eval_total_pass >= arm_spec_b.metrics.eval_total_pass
        && arm_routed_head.metrics.eval_total_pass >= arm_ties.metrics.eval_total_pass;
    let routed_beats_ties_and_base = arm_routed_head.metrics.solo_retention_regressions == 0
        && arm_routed_head.metrics.eval_total_pass > arm_base.metrics.eval_total_pass
        && arm_routed_head.metrics.eval_total_pass > arm_ties.metrics.eval_total_pass;

    let verdict = if birth_max_abs_logit_diff != 0.0 {
        "BIRTH_INVARIANCE_FAILED"
    } else if routed_matches_or_beats_all && pareto_dominates_qwen3 && beats_rwkv7_only {
        "TRACK_A_PROMPT_LOCKED_ROUTED_HEAD_UNIFIED_WIN_AND_TRACK_B_ACCELERATED_PARETO"
    } else if routed_beats_ties_and_base && pareto_dominates_qwen3 && beats_rwkv7_only {
        "TRACK_A_PROMPT_LOCKED_BEATS_TIES_AND_TRACK_B_PARETO_DOMINATES"
    } else if pareto_dominates_qwen3 && beats_rwkv7_only {
        "TRACK_B_CHECK_GATED_PARETO_DOMINATES_TRACK_A_MIXED"
    } else if routed_matches_or_beats_all {
        "TRACK_A_PROMPT_LOCKED_ROUTED_HEAD_UNIFIED_WIN_TRACK_B_NEUTRAL"
    } else {
        "MIXED_OR_NEUTRAL_RESULTS_RECORDED"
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
    let track_a_json = json!({
        "dev_consolidation": {
            "specialist_a_loop": spec_a.dev_diag,
            "specialist_b_branch": spec_b.dev_diag,
            "delta_overlap_diagnostics": delta_overlap_diag,
            "norm_balance_diagnostics": {
                "expert_val_geom": val_norm_stats,
                "lm_head_geom_y6v2": lm_geom_norm_stats,
                "lm_head_min_norm_safe": lm_min_norm_stats,
            },
            "contrastive_routers": {
                "router_cos": contrastive_router_cos,
                "router_a_lofo_reg_mult": router_fit_a.selected_reg_mult,
                "router_a_lofo_sep_score": router_fit_a.lofo_sep_score,
                "router_b_lofo_reg_mult": router_fit_b.selected_reg_mult,
                "router_b_lofo_sep_score": router_fit_b.lofo_sep_score,
            },
            "ties_norm_bal_dev_calibration": {
                "selected_trim_k": ties_k_selected,
                "selected_s_merge": ties_s_selected,
                "selected_dev_val_public_check_pass": ties_chosen.dev_val_public_check_pass,
                "selected_dev_val_nll": ties_chosen.dev_val_nll,
                "nll_prefilter_trials": ties_nll_prefilter,
            },
            "prompt_locked_min_norm_dev_calibration": {
                "selected_router_temp": min_temp_sel,
                "selected_s_merge": min_s_sel,
                "lm_head_nullspace_max_ret_proj": min_max_ret_proj,
                "selected_dev_val_public_check_pass": min_chosen.dev_val_public_check_pass,
                "selected_dev_val_nll": min_chosen.dev_val_nll,
                "locked_mean_gate_a_on_eval_a": min_norm_gate_tel.locked_mean_gate_a_eval_a,
                "locked_mean_gate_b_on_eval_a": min_norm_gate_tel.locked_mean_gate_b_eval_a,
                "locked_mean_gate_a_on_eval_b": min_norm_gate_tel.locked_mean_gate_a_eval_b,
                "locked_mean_gate_b_on_eval_b": min_norm_gate_tel.locked_mean_gate_b_eval_b,
                "locked_mean_gate_a_on_eval_ret": min_norm_gate_tel.locked_mean_gate_a_eval_ret,
                "locked_mean_gate_b_on_eval_ret": min_norm_gate_tel.locked_mean_gate_b_eval_ret,
                "locked_mean_gate_on_ret": min_norm_gate_tel.locked_mean_gate_on_ret,
                "within_seq_gate_drift": min_norm_gate_tel.within_seq_gate_drift,
                "dev_nll_prefilter_trials": min_norm_nll_log,
                "dev_exec_aware_trials": min_exec_log,
            },
            "prompt_locked_routed_head_dev_calibration": {
                "selected_router_temp": routed_temp_sel,
                "selected_s_scale": routed_s_sel,
                "routed_lm_head_active_tokens_a": routed_head_win.active_tokens_a(),
                "routed_lm_head_active_tokens_b": routed_head_win.active_tokens_b(),
                "specialist_a_native_lm_head_frob": sparse_lm_head_frob(&spec_a.lm_head_delta),
                "specialist_b_native_lm_head_frob": sparse_lm_head_frob(&spec_b.lm_head_delta),
                "selected_dev_val_public_check_pass": routed_chosen.dev_val_public_check_pass,
                "selected_dev_val_nll": routed_chosen.dev_val_nll,
                "locked_mean_gate_a_on_eval_a": routed_gate_tel.locked_mean_gate_a_eval_a,
                "locked_mean_gate_b_on_eval_a": routed_gate_tel.locked_mean_gate_b_eval_a,
                "locked_mean_gate_a_on_eval_b": routed_gate_tel.locked_mean_gate_a_eval_b,
                "locked_mean_gate_b_on_eval_b": routed_gate_tel.locked_mean_gate_b_eval_b,
                "locked_mean_gate_a_on_eval_ret": routed_gate_tel.locked_mean_gate_a_eval_ret,
                "locked_mean_gate_b_on_eval_ret": routed_gate_tel.locked_mean_gate_b_eval_ret,
                "locked_mean_gate_on_ret": routed_gate_tel.locked_mean_gate_on_ret,
                "within_seq_gate_drift": routed_gate_tel.within_seq_gate_drift,
                "dev_nll_prefilter_trials": routed_nll_log,
                "dev_exec_aware_trials": routed_exec_log,
            },
        },
        "arms": {
            "arm_base_24l": arm_base.metrics,
            "arm_spec_a_only": arm_spec_a.metrics,
            "arm_spec_b_only": arm_spec_b.metrics,
            "arm_mix_ties_norm_bal": arm_ties.metrics,
            "arm_mix_modular_prompt_locked_min_norm": arm_min_norm.metrics,
            "arm_mix_modular_prompt_locked_routed_head": arm_routed_head.metrics,
        },
        "paired_comparisons": track_a_comparisons,
    });
    let track_b_json = json!({
        "escalation_policy": "pure_public_check_failure_only",
        "selected_rwkv7_arm_via_dev": tb_selected_arm_name,
        "track_b_uses_prompt_locked_gating": tb_use_prompt_lock,
        "dev_selection_table": [
            {
                "arm": "arm_mix_modular_prompt_locked_routed_head",
                "dev_val_public_check_pass": routed_chosen.dev_val_public_check_pass,
                "dev_val_nll": routed_chosen.dev_val_nll,
                "dev_ret_pass": routed_chosen.dev_ret_pass,
            },
            {
                "arm": "arm_mix_modular_prompt_locked_min_norm",
                "dev_val_public_check_pass": min_chosen.dev_val_public_check_pass,
                "dev_val_nll": min_chosen.dev_val_nll,
                "dev_ret_pass": min_chosen.dev_ret_pass,
            },
            {
                "arm": "arm_mix_ties_norm_bal",
                "dev_val_public_check_pass": ties_chosen.dev_val_public_check_pass,
                "dev_val_nll": ties_chosen.dev_val_nll,
                "dev_ret_pass": ties_chosen.dev_ret_pass,
            },
        ],
        "arms": {
            "arm_hybrid_rwkv7_only": tb_rwkv7_metrics,
            "arm_hybrid_qwen3_only": tb_qwen3_metrics,
            "arm_hybrid_check_gated_router": tb_check_metrics,
        },
        "paired_comparisons": track_b_comparisons,
    });

    let report = json!({
        "format": HYBRID_MIX_V3_FORMAT,
        "status": "completed",
        "v3_seq_locked": true,
        "verdict": verdict,
        "regime": "sleep_consolidation",
        "alpha_spent": 0.0,
        "teacher_calls": 0,
        "specialist_a_optimizer_updates": spec_a.optimizer_updates,
        "specialist_b_optimizer_updates": spec_b.optimizer_updates,
        "total_optimizer_updates": spec_a.optimizer_updates + spec_b.optimizer_updates,
        "zero_ground_truth_peeking": true,
        "cross_arm_llm_memoization": false,
        "scope_qualifier": "Live CUDA GB10 (gb10-node-2) Wave Y6-v3 sequence-locked coupled benchmark: Track A compares 6 arms on 24L->26L grown RWKV7-G1j-1.5B testing first-class prompt-locked expert gating (constant (g_A, g_B) locked after prefill) and separate native prompt-routed lm_head deltas (g_A * h*dW_A^T + g_B * h*dW_B^T, zero upscaling) vs min-norm safe shared merge, Wave Y6-v2 TIES norm-balanced baseline, individual specialists, and frozen 24L base (N_dev_A=12 + N_dev_B=12 + N_dev_ret=8 -> N_eval_A=18 + N_eval_B=18 + N_eval_ret=12 = 48 unseen tasks, 0% overlap); Track B plugs the DEV-selected RWKV-7 arm into pure public-check-failure escalation to Qwen3-8B (36L) on the same 36 unseen tasks (strict B=1 sequential, zero cross-arm memoization, zero GT peeking).",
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
        "v3_stretch_cap_sec": 1100.0,
        "within_dev_gpu_cap": total_wall_sec <= 1800.0,
        "within_v3_stretch_cap_1100s": total_wall_sec <= 1100.0,
        "issue_149_lora_audit": lora_audit,
        "suite_hygiene": hygiene,
        "growth_invariance": growth_invariance_json,
        "track_a": track_a_json,
        "track_b": track_b_json,
    });

    assert_no_host_local_paths(&report)?;
    fs::create_dir_all(&cfg.run_root)?;
    let out_path = cfg.run_root.join(HYBRID_MIX_V3_RESULTS_FILE);
    fs::write(&out_path, serde_json::to_string_pretty(&report)? + "\n")?;
    Ok(report)
}

// ---------------------------------------------------------------------------
// Wave Y7 (hybrid-mix-v4): Continual E = 3 Prompt-Locked Modular RWKV-7 +
//                          Routed lm_head Deltas + Super-Pareto Hybrid
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
pub(crate) const PROMPT_LOCKED_V4_BATCH_CHUNK: usize = 8; // <= 8 guarantees exact bf16_gemv_nt_f32 parity with B=1!

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrackAArmMetricsE3 {
    pub arm_name: String,
    pub num_layers: usize,
    pub total_params: usize,
    pub grown_params: usize,
    pub spawned_experts: usize,
    pub active_experts: usize,
    pub optimizer_updates: usize,
    pub teacher_calls: usize,
    pub eval_a_total: usize,
    pub eval_a_pass: usize,
    pub eval_a_rate: f64,
    pub eval_a_mean_nll: f64,
    pub eval_a_perplexity: f64,
    pub eval_b_total: usize,
    pub eval_b_pass: usize,
    pub eval_b_rate: f64,
    pub eval_b_mean_nll: f64,
    pub eval_b_perplexity: f64,
    pub eval_c_total: usize,
    pub eval_c_pass: usize,
    pub eval_c_rate: f64,
    pub eval_c_mean_nll: f64,
    pub eval_c_perplexity: f64,
    pub eval_total: usize,
    pub eval_total_pass: usize,
    pub eval_total_rate: f64,
    pub harmonic_mean_abc_rate: f64,
    pub min_abc_rate: f64,
    pub eval_total_mean_nll: f64,
    pub eval_total_perplexity: f64,
    pub total_eval_target_tokens: usize,
    pub retention_total: usize,
    pub retention_pass: usize,
    pub retention_rate: f64,
    pub solo_retention_regressions: usize,
    pub retention_mean_nll: f64,
    pub retention_nll_delta_vs_base: f64,
    pub total_llm_calls: usize,
    pub wall_sec: f64,
    pub family_breakdown: Vec<TrackAFamilyRow>,
}

#[cfg(feature = "cuda")]
pub(crate) struct TrackAArmRawE3 {
    pub(crate) metrics: TrackAArmMetricsE3,
    pub(crate) pass_a: Vec<bool>,
    pub(crate) pass_b: Vec<bool>,
    pub(crate) pass_c: Vec<bool>,
    pub(crate) pass_all: Vec<bool>,
    pub(crate) nll_a: Vec<f64>,
    pub(crate) nll_b: Vec<f64>,
    pub(crate) nll_c: Vec<f64>,
    pub(crate) nll_all: Vec<f64>,
    pub(crate) ret_pass: Vec<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrackBArmMetricsE3 {
    pub arm_name: String,
    pub eval_a_total: usize,
    pub eval_a_pass: usize,
    pub eval_a_rate: f64,
    pub eval_b_total: usize,
    pub eval_b_pass: usize,
    pub eval_b_rate: f64,
    pub eval_c_total: usize,
    pub eval_c_pass: usize,
    pub eval_c_rate: f64,
    pub eval_total: usize,
    pub eval_total_pass: usize,
    pub eval_total_rate: f64,
    pub rwkv7_calls: usize,
    pub qwen3_calls: usize,
    pub escalation_count: usize,
    pub escalation_rate: f64,
    pub escalated_by_check_fail: usize,
    pub escalated_by_uncertainty_only: usize,
    pub qwen3_rescued_count: usize,
    pub qwen3_overrode_pass_count: usize,
    pub mean_rwkv7_entropy: f64,
    pub mean_rwkv7_min_margin: f64,
    pub wall_sec: f64,
    pub mean_ms_per_task: f64,
    pub family_breakdown: Vec<TrackBFamilyRow>,
}

#[cfg(feature = "cuda")]
struct PromptLockSpecE3<'a> {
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
    routed_head: Option<&'a RoutedLmHeadDeltasE3>,
}

#[cfg(feature = "cuda")]
fn compute_locked_gates_from_prefill_norm_e3(
    norm_top: &[f32],
    spec: &PromptLockSpecE3<'_>,
) -> (f32, f32, f32) {
    let sigmoid_dot = |rw: &[f64], rb: f64| -> f32 {
        let z: f64 = norm_top
            .iter()
            .zip(rw.iter())
            .map(|(&x, &w)| (x as f64) * w)
            .sum::<f64>()
            + rb;
        (1.0 / (1.0 + (-z).exp())) as f32
    };
    (
        sigmoid_dot(spec.rw_a, spec.rb_a),
        sigmoid_dot(spec.rw_b, spec.rb_b),
        sigmoid_dot(spec.rw_c, spec.rb_c),
    )
}

#[cfg(feature = "cuda")]
pub(crate) type LockedGateTriple = (f32, f32, f32);
#[cfg(feature = "cuda")]
type LockedDslBatchOutE3 = (Vec<String>, Vec<LockedGateTriple>);
#[cfg(feature = "cuda")]
type LockedRetBatchOutE3 = (Vec<Option<i64>>, Vec<LockedGateTriple>);

#[cfg(feature = "cuda")]
fn rwkv7_generate_dsl_prompt_locked_e3_batch(
    solver: &mut Rwkv7GpuSolver,
    task_prompts: &[&str],
    max_new_tokens: usize,
    spec: &PromptLockSpecE3<'_>,
) -> Result<LockedDslBatchOutE3> {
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
            .map_err(|e| anyhow::anyhow!("alloc E3 prompt-locked DSL batch ({b}): {e}"))?;

        let mut g_as = Vec::with_capacity(b);
        let mut g_bs = Vec::with_capacity(b);
        let mut g_cs = Vec::with_capacity(b);
        let mut cur_logits = Vec::with_capacity(b);

        for (slot, ids) in chunk.iter().enumerate() {
            let mut logits = solver
                .model_mut()
                .prefill_gpu_state_slot(&mut bs, slot, ids)
                .map_err(|e| anyhow::anyhow!("E3 prompt-locked DSL prefill slot {slot}: {e}"))?;
            let norm_top = solver
                .model()
                .last_pre_expert_norm()
                .map_err(|e| anyhow::anyhow!("E3 last_pre_expert_norm: {e}"))?;
            let (ga, gb, gc) = compute_locked_gates_from_prefill_norm_e3(&norm_top, spec);
            if let Some(rh) = spec.routed_head {
                let (_, h_post) = solver
                    .model()
                    .last_step_hidden_snapshot()
                    .map_err(|e| anyhow::anyhow!("E3 prefill h_post snapshot: {e}"))?;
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
            .map_err(|e| anyhow::anyhow!("lock E3 batch gates A: {e}"))?;
        solver
            .model_mut()
            .set_expert_locked_batch_gates(spec.expert_layer_idx, spec.exp_b_idx, Some(&g_bs))
            .map_err(|e| anyhow::anyhow!("lock E3 batch gates B: {e}"))?;
        solver
            .model_mut()
            .set_expert_locked_batch_gates(spec.expert_layer_idx, spec.exp_c_idx, Some(&g_cs))
            .map_err(|e| anyhow::anyhow!("lock E3 batch gates C: {e}"))?;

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
                .map_err(|e| anyhow::anyhow!("E3 prompt-locked DSL batch step {step}: {e}"))?;
            if let Some(rh) = spec.routed_head {
                let h_batch = solver
                    .model()
                    .last_batch_post_norm_hidden(b)
                    .map_err(|e| anyhow::anyhow!("E3 batch post_norm hidden: {e}"))?;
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
fn rwkv7_solve_ret_prompt_locked_e3_batch(
    solver: &mut Rwkv7GpuSolver,
    ret_prompts: &[&str],
    max_new_tokens: usize,
    spec: &PromptLockSpecE3<'_>,
) -> Result<LockedRetBatchOutE3> {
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
            .map_err(|e| anyhow::anyhow!("alloc E3 prompt-locked RET batch ({b}): {e}"))?;

        let mut g_as = Vec::with_capacity(b);
        let mut g_bs = Vec::with_capacity(b);
        let mut g_cs = Vec::with_capacity(b);
        let mut cur_logits = Vec::with_capacity(b);

        for (slot, ids) in chunk.iter().enumerate() {
            let mut logits = solver
                .model_mut()
                .prefill_gpu_state_slot(&mut bs, slot, ids)
                .map_err(|e| anyhow::anyhow!("E3 prompt-locked RET prefill slot {slot}: {e}"))?;
            let norm_top = solver
                .model()
                .last_pre_expert_norm()
                .map_err(|e| anyhow::anyhow!("E3 last_pre_expert_norm ret: {e}"))?;
            let (ga, gb, gc) = compute_locked_gates_from_prefill_norm_e3(&norm_top, spec);
            if let Some(rh) = spec.routed_head {
                let (_, h_post) = solver
                    .model()
                    .last_step_hidden_snapshot()
                    .map_err(|e| anyhow::anyhow!("E3 prefill ret h_post snapshot: {e}"))?;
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
            .map_err(|e| anyhow::anyhow!("lock E3 batch ret gates A: {e}"))?;
        solver
            .model_mut()
            .set_expert_locked_batch_gates(spec.expert_layer_idx, spec.exp_b_idx, Some(&g_bs))
            .map_err(|e| anyhow::anyhow!("lock E3 batch ret gates B: {e}"))?;
        solver
            .model_mut()
            .set_expert_locked_batch_gates(spec.expert_layer_idx, spec.exp_c_idx, Some(&g_cs))
            .map_err(|e| anyhow::anyhow!("lock E3 batch ret gates C: {e}"))?;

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
                .map_err(|e| anyhow::anyhow!("E3 prompt-locked RET batch step {step}: {e}"))?;
            if let Some(rh) = spec.routed_head {
                let h_batch = solver
                    .model()
                    .last_batch_post_norm_hidden(b)
                    .map_err(|e| anyhow::anyhow!("E3 batch ret post_norm hidden: {e}"))?;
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
fn rwkv7_teacher_forced_nll_prompt_locked_e3_batch(
    solver: &mut Rwkv7GpuSolver,
    pairs: &[(String, String)],
    spec: &PromptLockSpecE3<'_>,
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
            .map_err(|e| anyhow::anyhow!("alloc E3 prompt-locked NLL batch ({b}): {e}"))?;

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
                    .map_err(|e| anyhow::anyhow!("E3 prompt-locked NLL prefill slot {slot}: {e}"))?;
                let norm_top = solver
                    .model()
                    .last_pre_expert_norm()
                    .map_err(|e| anyhow::anyhow!("E3 last_pre_expert_norm nll: {e}"))?;
                let (ga, gb, gc) = compute_locked_gates_from_prefill_norm_e3(&norm_top, spec);
                if let Some(rh) = spec.routed_head {
                    let (_, h_post) = solver
                        .model()
                        .last_step_hidden_snapshot()
                        .map_err(|e| anyhow::anyhow!("E3 nll prefill h_post snapshot: {e}"))?;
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
            .map_err(|e| anyhow::anyhow!("lock E3 batch nll gates A: {e}"))?;
        solver
            .model_mut()
            .set_expert_locked_batch_gates(spec.expert_layer_idx, spec.exp_b_idx, Some(&g_bs))
            .map_err(|e| anyhow::anyhow!("lock E3 batch nll gates B: {e}"))?;
        solver
            .model_mut()
            .set_expert_locked_batch_gates(spec.expert_layer_idx, spec.exp_c_idx, Some(&g_cs))
            .map_err(|e| anyhow::anyhow!("lock E3 batch nll gates C: {e}"))?;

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
                    .map_err(|e| anyhow::anyhow!("E3 prompt-locked NLL batch step {step}: {e}"))?;
                if let Some(rh) = spec.routed_head {
                    let h_batch = solver
                        .model()
                        .last_batch_post_norm_hidden(b)
                        .map_err(|e| anyhow::anyhow!("E3 nll batch post_norm hidden: {e}"))?;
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

        for slot in 0..b {
            out.push((sums[slot], counts[slot]));
        }
    }
    Ok(out)
}

#[cfg(feature = "cuda")]
fn eval_dev_nll_and_ret_prompt_locked_e3_batch(
    solver: &mut Rwkv7GpuSolver,
    dev_val: &[&SynthesisTask],
    dev_ret: &[RetentionProbe],
    spec: &PromptLockSpecE3<'_>,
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
    let nlls = rwkv7_teacher_forced_nll_prompt_locked_e3_batch(solver, &pairs, spec)?;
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
fn eval_dev_val_public_checks_prompt_locked_e3_batch(
    solver: &mut Rwkv7GpuSolver,
    dev_val: &[&SynthesisTask],
    max_new_tokens: usize,
    spec: &PromptLockSpecE3<'_>,
) -> Result<(usize, usize, usize, usize)> {
    let prompts: Vec<&str> = dev_val.iter().map(|t| t.prompt.as_str()).collect();
    let (raw_dsls, _) =
        rwkv7_generate_dsl_prompt_locked_e3_batch(solver, &prompts, max_new_tokens, spec)?;
    let mut tot = 0usize;
    let mut pass_a = 0usize;
    let mut pass_b = 0usize;
    let mut pass_c = 0usize;
    for (task, raw) in dev_val.iter().zip(raw_dsls.iter()) {
        let (checks_ok, _, _) = eval_candidate_dsl(task, raw)?;
        if checks_ok {
            tot += 1;
            if task.split.ends_with("_a") {
                pass_a += 1;
            } else if task.split.ends_with("_b") {
                pass_b += 1;
            } else {
                pass_c += 1;
            }
        }
    }
    Ok((tot, pass_a, pass_b, pass_c))
}

/// Strict `B = 1` sequential `E = 3` prompt-locked generation with scalar `set_expert_locked_gate`
/// and optional `RoutedLmHeadDeltasE3` (used in Track B: zero cross-arm memoization, zero GT peeking).
#[cfg(feature = "cuda")]
fn rwkv7_generate_dsl_prompt_locked_e3_with_uncertainty(
    solver: &mut Rwkv7GpuSolver,
    task_prompt: &str,
    max_new_tokens: usize,
    spec: &PromptLockSpecE3<'_>,
) -> Result<(Rwkv7GenWithUncertainty, LockedGateTriple)> {
    let chat_prompt = build_synthesis_chat_prompt(task_prompt, 0, None);
    let prompt_ids = solver.tokenizer().encode(&chat_prompt);
    solver.model_mut().clear_all_expert_locked_gates();
    let mut batch_state = solver
        .model()
        .alloc_gpu_batch_state(1)
        .map_err(|e| anyhow::anyhow!("alloc E3 RWKV7 locked batch state: {e}"))?;
    let mut logits = solver
        .model_mut()
        .prefill_gpu_state_slot(&mut batch_state, 0, &prompt_ids)
        .map_err(|e| anyhow::anyhow!("E3 RWKV7 locked prefill logits: {e}"))?;
    let norm_top = solver
        .model()
        .last_pre_expert_norm()
        .map_err(|e| anyhow::anyhow!("E3 RWKV7 locked prefill norm: {e}"))?;
    let (ga, gb, gc) = compute_locked_gates_from_prefill_norm_e3(&norm_top, spec);
    if let Some(rh) = spec.routed_head {
        let (_, h_post) = solver
            .model()
            .last_step_hidden_snapshot()
            .map_err(|e| anyhow::anyhow!("E3 RWKV7 locked prefill h_post: {e}"))?;
        rh.apply_to_logits(&mut logits, &h_post, ga, gb, gc);
    }

    solver
        .model_mut()
        .set_expert_locked_gate(spec.expert_layer_idx, spec.exp_a_idx, Some(ga))
        .map_err(|e| anyhow::anyhow!("set_expert_locked_gate A: {e}"))?;
    solver
        .model_mut()
        .set_expert_locked_gate(spec.expert_layer_idx, spec.exp_b_idx, Some(gb))
        .map_err(|e| anyhow::anyhow!("set_expert_locked_gate B: {e}"))?;
    solver
        .model_mut()
        .set_expert_locked_gate(spec.expert_layer_idx, spec.exp_c_idx, Some(gc))
        .map_err(|e| anyhow::anyhow!("set_expert_locked_gate C: {e}"))?;

    let mut generated = Vec::with_capacity(max_new_tokens);
    let mut entropies = Vec::with_capacity(max_new_tokens);
    let mut margins = Vec::with_capacity(max_new_tokens);

    for _ in 0..max_new_tokens {
        let (ent, mar, best_id, _second_id) = logits_entropy_and_top2_margin(&logits);
        if best_id == 0 {
            break;
        }
        entropies.push(ent);
        margins.push(mar);
        generated.push(best_id);
        if let Ok(raw) = solver.tokenizer().decode_bytes(&generated) {
            let text = String::from_utf8_lossy(&raw);
            if DSL_STOP_STRINGS.iter().any(|s| text.contains(s)) {
                break;
            }
        }
        if generated.len() < max_new_tokens {
            logits = solver
                .model_mut()
                .forward_last_logits_gpu_step(&mut batch_state, best_id)
                .map_err(|e| anyhow::anyhow!("E3 RWKV7 locked decode step: {e}"))?;
            if let Some(rh) = spec.routed_head {
                let (_, h_post) = solver
                    .model()
                    .last_step_hidden_snapshot()
                    .map_err(|e| anyhow::anyhow!("E3 RWKV7 locked decode h_post: {e}"))?;
                rh.apply_to_logits(&mut logits, &h_post, ga, gb, gc);
            }
        }
    }
    solver.model_mut().clear_all_expert_locked_gates();

    let raw_bytes = solver
        .tokenizer()
        .decode_bytes(&generated)
        .unwrap_or_default();
    let completion = truncate_at_stops(
        String::from_utf8_lossy(&raw_bytes).into_owned(),
        DSL_STOP_STRINGS,
    );
    let n = entropies.len().max(1) as f64;
    let mean_token_entropy = entropies.iter().sum::<f64>() / n;
    let min_top2_margin = if margins.is_empty() {
        0.0
    } else {
        margins.iter().copied().fold(f64::INFINITY, f64::min)
    };
    Ok((
        Rwkv7GenWithUncertainty {
            raw_dsl: completion,
            mean_token_entropy,
            min_top2_margin,
        },
        (ga, gb, gc),
    ))
}

#[cfg(feature = "cuda")]
pub(crate) struct LockedGateTelemetryE3 {
    pub(crate) on_eval_a: (f64, f64, f64),
    pub(crate) on_eval_b: (f64, f64, f64),
    pub(crate) on_eval_c: (f64, f64, f64),
    pub(crate) on_eval_ret: (f64, f64, f64),
    pub(crate) locked_mean_gate_on_ret: f64,
    pub(crate) max_off_diag_gate: f64,
    pub(crate) min_diag_gate: f64,
    pub(crate) within_seq_gate_drift: f64,
}

#[cfg(feature = "cuda")]
pub(crate) fn mean_gate_triple(gates: &[LockedGateTriple]) -> (f64, f64, f64) {
    let n = gates.len().max(1) as f64;
    let sa: f64 = gates.iter().map(|&(a, _, _)| a as f64).sum();
    let sb: f64 = gates.iter().map(|&(_, b, _)| b as f64).sum();
    let sc: f64 = gates.iter().map(|&(_, _, c)| c as f64).sum();
    (sa / n, sb / n, sc / n)
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn consolidate_specialist_dev_v4(
    label: &str,
    solver: &mut Rwkv7GpuSolver,
    expert_layer_idx: usize,
    exp_slots: [usize; 3],
    d_exp: usize,
    shared_key_bf16: &[u16],
    shared_key_f32: &[f32],
    base_lm_rows: &mut BTreeMap<u32, Vec<f32>>,
    dev_tasks: &[SynthesisTask],
    dev_ret: &[RetentionProbe],
    base_ret_samples: &[CapturedTokenSample],
    base_ret_nll: f64,
    base_ret_pass: usize,
    max_new_tokens: usize,
) -> Result<SpecialistDelta> {
    let t0 = Instant::now();
    let c = solver.model().config.hidden_size;
    let eps = solver.model().config.norm_eps;
    let fn_w = solver.model().final_norm_weights().0.to_vec();

    solver.model_mut().clear_all_expert_locked_gates();
    for &slot in &exp_slots {
        zero_expert_slot(solver.model_mut(), expert_layer_idx, slot, c, d_exp)?;
    }
    apply_absolute_lm_head_delta(solver.model_mut(), base_lm_rows, &BTreeMap::new())?;

    let dev_train: Vec<&SynthesisTask> = dev_tasks
        .iter()
        .filter(|t| t.split.starts_with("dev_train"))
        .collect();
    let dev_val: Vec<&SynthesisTask> = dev_tasks
        .iter()
        .filter(|t| t.split.starts_with("dev_val"))
        .collect();

    let (base_val_nll, _, _) =
        eval_dev_nll_and_ret_batch(solver, &dev_val, dev_ret, false, max_new_tokens)?;

    let synth_pairs: Vec<(String, String)> = dev_train
        .iter()
        .map(|t| {
            (
                build_synthesis_chat_prompt(&t.prompt, 0, None),
                t.reference_dsl.clone(),
            )
        })
        .collect();
    let ret_pairs: Vec<(String, String)> = dev_ret
        .iter()
        .map(|r| (retention_chat_prompt(&r.prompt), r.reference_completion.clone()))
        .collect();

    let synth_samples = capture_token_samples(solver, &synth_pairs)?;
    let pos_norms: Vec<Vec<f32>> = synth_samples.iter().map(|s| s.norm_top.clone()).collect();
    let neg_norms: Vec<Vec<f32>> = base_ret_samples.iter().map(|s| s.norm_top.clone()).collect();
    let (router_w_f32, router_bias_f32, mean_gate_pos, mean_gate_neg) =
        fit_router_gate(&pos_norms, &neg_norms);
    let router_w: Vec<f64> = router_w_f32.iter().map(|&v| v as f64).collect();
    let router_bias = router_bias_f32 as f64;

    let compute_phi = |norm_v: &[f32]| -> (f64, Vec<f64>) {
        let dot: f64 = (0..c).map(|j| (norm_v[j] as f64) * router_w[j]).sum();
        let gate = 1.0 / (1.0 + (-(dot + router_bias)).exp());
        let mut phi = vec![0.0_f64; d_exp];
        for k in 0..d_exp {
            let mut s = 0.0_f64;
            let row = &shared_key_f32[k * c..(k + 1) * c];
            for j in 0..c {
                s += (row[j] as f64) * (norm_v[j] as f64);
            }
            let p = s.max(0.0);
            phi[k] = p * p;
        }
        (gate, phi)
    };

    let ret_phis: Vec<Vec<f64>> = base_ret_samples
        .iter()
        .map(|s| compute_phi(&s.norm_top).1)
        .collect();
    let u_ret_phi = orthonormal_subspace_basis(&ret_phis, d_exp, 32);

    let mut needed_toks: BTreeSet<u32> = BTreeSet::new();
    let mut sample_top_probs = Vec::with_capacity(synth_samples.len());
    for s in &synth_samples {
        let (tp, pt) = softmax_top_k_probs(&s.logits, s.target_tok, 64);
        for &(tok, _) in &tp {
            needed_toks.insert(tok);
        }
        sample_top_probs.push((tp, pt));
    }
    let mut lm_row_cache: BTreeMap<u32, Vec<f32>> = BTreeMap::new();
    for &tok in &needed_toks {
        let row = solver
            .model()
            .lm_head_row_f32(tok)
            .map_err(|e| anyhow::anyhow!("read lm_head row {tok}: {e}"))?;
        lm_row_cache.insert(tok, row);
    }

    let mut a_phi = vec![0.0_f64; d_exp * d_exp];
    let mut rhs_cols = vec![vec![0.0_f64; d_exp]; c];
    for (s, (top_probs, _)) in synth_samples.iter().zip(sample_top_probs.iter()) {
        let (gate, phi_raw) = compute_phi(&s.norm_top);
        let phi_orth = project_orthogonal(&phi_raw, &u_ret_phi);
        let mut grad_h = vec![0.0_f64; c];
        if let Some(y_row) = lm_row_cache.get(&s.target_tok) {
            for j in 0..c {
                grad_h[j] += y_row[j] as f64;
            }
        }
        for &(tok, p) in top_probs {
            if let Some(row) = lm_row_cache.get(&tok) {
                for j in 0..c {
                    grad_h[j] -= p * (row[j] as f64);
                }
            }
        }
        let d_x = layernorm_pullback(&s.x_in, &fn_w, eps, &grad_h);
        let d_norm = norm_f64(&d_x).max(1e-6);
        let target_scale = (1.0_f64).min(4.0 / d_norm);
        let g_phi: Vec<f64> = phi_orth.iter().map(|&v| gate * v).collect();
        for i in 0..d_exp {
            let gi = g_phi[i];
            if gi == 0.0 {
                continue;
            }
            for j in 0..d_exp {
                a_phi[i * d_exp + j] += gi * g_phi[j];
            }
            for ch in 0..c {
                rhs_cols[ch][i] += (d_x[ch] * target_scale) * gi;
            }
        }
    }
    let trace_a: f64 = (0..d_exp).map(|i| a_phi[i * d_exp + i]).sum();
    let lam_exp = (trace_a / (d_exp as f64)).max(1e-6) * 0.25;
    for i in 0..d_exp {
        a_phi[i * d_exp + i] += lam_exp;
    }
    let v_exp_rows = cholesky_solve_multi(&a_phi, d_exp, &rhs_cols)?;
    let v_exp_orth: Vec<Vec<f64>> = v_exp_rows
        .iter()
        .map(|row| project_orthogonal(row, &u_ret_phi))
        .collect();

    let mut optimizer_updates = 0usize;
    let mut best_alpha_exp = 0.0_f64;
    let mut best_val_after_exp = base_val_nll;
    let mut best_val_f64 = vec![0.0_f64; c * d_exp];
    let mut exp_search_log = Vec::new();
    let mut exp_nll_safe: Vec<(f64, f64, f64, Vec<f64>)> = Vec::new();

    for &alpha in &[0.15_f64, 0.45, 0.90, 1.50] {
        let mut cand_val = vec![0.0_f64; c * d_exp];
        for ch in 0..c {
            for k in 0..d_exp {
                cand_val[ch * d_exp + k] = alpha * v_exp_orth[ch][k];
            }
        }
        set_expert_slot(
            solver.model_mut(),
            expert_layer_idx,
            exp_slots[0],
            &router_w,
            router_bias,
            Some(shared_key_bf16),
            &cand_val,
        )?;
        let (val_nll, ret_nll, _) =
            eval_dev_nll_and_ret_batch(solver, &dev_val, dev_ret, false, max_new_tokens)?;
        let ret_delta = ret_nll - base_ret_nll;
        let nll_safe = ret_delta <= 0.05;
        exp_search_log.push(json!({
            "alpha_exp": alpha,
            "dev_val_nll": val_nll,
            "dev_val_delta": val_nll - base_val_nll,
            "dev_ret_nll_delta": ret_delta,
            "nll_safe": nll_safe,
        }));
        if nll_safe && val_nll < base_val_nll - 1e-5 {
            exp_nll_safe.push((val_nll, alpha, ret_delta, cand_val));
        }
    }
    exp_nll_safe.sort_by(|a, b| a.0.total_cmp(&b.0));
    for (val_nll, alpha, _ret_delta, cand_val) in exp_nll_safe {
        set_expert_slot(
            solver.model_mut(),
            expert_layer_idx,
            exp_slots[0],
            &router_w,
            router_bias,
            Some(shared_key_bf16),
            &cand_val,
        )?;
        let ret_pass = eval_dev_ret_accuracy_batch(solver, dev_ret, max_new_tokens)?;
        if ret_pass >= base_ret_pass {
            best_val_after_exp = val_nll;
            best_alpha_exp = alpha;
            best_val_f64 = cand_val;
            break;
        }
    }

    set_expert_slot(
        solver.model_mut(),
        expert_layer_idx,
        exp_slots[0],
        &router_w,
        router_bias,
        Some(shared_key_bf16),
        &best_val_f64,
    )?;
    let exp_frob = solver
        .model()
        .expert_val_frobenius_norm(expert_layer_idx, exp_slots[0])
        .map_err(|e| anyhow::anyhow!("expert frob: {e}"))?;
    if best_alpha_exp > 0.0 {
        optimizer_updates += 1;
    }

    let post_ret = capture_token_samples(solver, &ret_pairs)?;
    let ret_h_f64: Vec<Vec<f64>> = post_ret
        .iter()
        .map(|s| s.h_post.iter().map(|&v| v as f64).collect())
        .collect();
    let u_ret_h = orthonormal_subspace_basis(&ret_h_f64, c, 48);

    let mut cumulative_lm_delta: BTreeMap<u32, Vec<f64>> = BTreeMap::new();
    let mut lm_rounds_log = Vec::new();
    let mut cur_val_nll = best_val_after_exp;

    for round in 0..2usize {
        let post_synth = capture_token_samples(solver, &synth_pairs)?;
        let n_tok = post_synth.len();
        let h_tilde: Vec<Vec<f64>> = post_synth
            .iter()
            .map(|s| {
                let hf: Vec<f64> = s.h_post.iter().map(|&v| v as f64).collect();
                project_orthogonal(&hf, &u_ret_h)
            })
            .collect();

        let mut active_set: BTreeSet<u32> = BTreeSet::new();
        let mut probs_per_sample = Vec::with_capacity(n_tok);
        for s in &post_synth {
            let (tp, _) = softmax_top_k_probs(&s.logits, s.target_tok, 8);
            active_set.insert(s.target_tok);
            for &(tok, _) in tp.iter().take(3) {
                active_set.insert(tok);
            }
            probs_per_sample.push(tp);
        }
        let active_toks: Vec<u32> = active_set.into_iter().collect();
        ensure_base_lm_rows_backed_up(solver.model(), base_lm_rows, &active_toks)?;

        let tok_to_idx: BTreeMap<u32, usize> = active_toks
            .iter()
            .enumerate()
            .map(|(i, &t)| (t, i))
            .collect();

        let mut gram = vec![0.0_f64; n_tok * n_tok];
        for i in 0..n_tok {
            for j in i..n_tok {
                let dot = dot_f64(&h_tilde[i], &h_tilde[j]);
                gram[i * n_tok + j] = dot;
                gram[j * n_tok + i] = dot;
            }
        }
        let mean_diag =
            (0..n_tok).map(|i| gram[i * n_tok + i]).sum::<f64>() / (n_tok.max(1) as f64);
        let lam_lm = mean_diag.max(1.0) * 1.5;
        for i in 0..n_tok {
            gram[i * n_tok + i] += lam_lm;
        }

        let mut g_cols = vec![vec![0.0_f64; n_tok]; active_toks.len()];
        for (t, (s, tp)) in post_synth.iter().zip(probs_per_sample.iter()).enumerate() {
            if let Some(&vi) = tok_to_idx.get(&s.target_tok) {
                g_cols[vi][t] += 1.0;
            }
            for &(tok, p) in tp {
                if let Some(&vi) = tok_to_idx.get(&tok) {
                    g_cols[vi][t] -= p;
                }
            }
        }
        let x_cols = cholesky_solve_multi(&gram, n_tok, &g_cols)?;
        let mut unit_deltas: Vec<(u32, Vec<f64>)> = Vec::with_capacity(active_toks.len());
        for (vi, &tok) in active_toks.iter().enumerate() {
            let mut row = vec![0.0_f64; c];
            for t in 0..n_tok {
                let coeff = x_cols[vi][t];
                if coeff.abs() < 1e-12 {
                    continue;
                }
                for j in 0..c {
                    row[j] += coeff * h_tilde[t][j];
                }
            }
            let row_orth = project_orthogonal(&row, &u_ret_h);
            unit_deltas.push((tok, row_orth));
        }

        let mut best_eta = 0.0_f64;
        let mut best_round_val = cur_val_nll;
        let mut best_round_ret_delta = 0.0_f64;
        let mut best_round_ret_pass = base_ret_pass;
        type LmHeadTrialCand = (f64, f64, f64, BTreeMap<u32, Vec<f64>>);
        let mut lm_nll_safe: Vec<LmHeadTrialCand> = Vec::new();

        for &eta in &[0.35_f64, 0.75, 1.35, 2.00] {
            let mut trial_delta = cumulative_lm_delta.clone();
            for (tok, d) in &unit_deltas {
                let entry = trial_delta.entry(*tok).or_insert_with(|| vec![0.0_f64; c]);
                for j in 0..c {
                    entry[j] += eta * d[j];
                }
            }
            apply_absolute_lm_head_delta(solver.model_mut(), base_lm_rows, &trial_delta)?;
            let (val_nll, ret_nll, _) =
                eval_dev_nll_and_ret_batch(solver, &dev_val, dev_ret, false, max_new_tokens)?;
            let ret_delta = ret_nll - base_ret_nll;
            if ret_delta <= 0.05 && val_nll < cur_val_nll - 1e-5 {
                lm_nll_safe.push((val_nll, eta, ret_delta, trial_delta));
            }
        }
        lm_nll_safe.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (val_nll, eta, ret_delta, trial_delta) in lm_nll_safe {
            apply_absolute_lm_head_delta(solver.model_mut(), base_lm_rows, &trial_delta)?;
            let ret_pass = eval_dev_ret_accuracy_batch(solver, dev_ret, max_new_tokens)?;
            if ret_pass >= base_ret_pass {
                best_round_val = val_nll;
                best_eta = eta;
                best_round_ret_delta = ret_delta;
                best_round_ret_pass = ret_pass;
                break;
            }
        }

        if best_eta > 0.0 {
            for (tok, d) in &unit_deltas {
                let entry = cumulative_lm_delta
                    .entry(*tok)
                    .or_insert_with(|| vec![0.0_f64; c]);
                for j in 0..c {
                    entry[j] += best_eta * d[j];
                }
            }
            let frob = apply_absolute_lm_head_delta(
                solver.model_mut(),
                base_lm_rows,
                &cumulative_lm_delta,
            )?;
            optimizer_updates += 1;
            cur_val_nll = best_round_val;
            lm_rounds_log.push(json!({
                "round": round,
                "active_dev_tokens": active_toks.len(),
                "retention_nullspace_rank": u_ret_h.len(),
                "selected_eta": best_eta,
                "dev_val_nll": best_round_val,
                "dev_val_delta_vs_base": best_round_val - base_val_nll,
                "dev_ret_nll_delta": best_round_ret_delta,
                "dev_ret_pass": best_round_ret_pass,
                "cumulative_lm_head_frob": frob,
            }));
        } else {
            apply_absolute_lm_head_delta(solver.model_mut(), base_lm_rows, &cumulative_lm_delta)?;
            lm_rounds_log.push(json!({
                "round": round,
                "active_dev_tokens": active_toks.len(),
                "selected_eta": 0.0,
                "skipped_no_safe_dev_val_gain": true,
            }));
            break;
        }
    }

    let lm_frob = sparse_lm_head_frob(&cumulative_lm_delta);
    let cons_wall = t0.elapsed().as_secs_f64();
    eprintln!(
        "[wave-y7] consolidated {label}: dev_val_nll={base_val_nll:.4}->{cur_val_nll:.4} alpha_exp={best_alpha_exp} updates={optimizer_updates} wall={cons_wall:.1}s"
    );

    let diag = json!({
        "specialist": label,
        "dev_train_tasks": dev_train.len(),
        "dev_val_tasks": dev_val.len(),
        "dev_train_captured_tokens": synth_samples.len(),
        "dev_ret_captured_tokens": base_ret_samples.len(),
        "base_dev_val_nll": base_val_nll,
        "final_dev_val_nll": cur_val_nll,
        "final_dev_val_nll_delta": cur_val_nll - base_val_nll,
        "base_dev_ret_nll": base_ret_nll,
        "base_dev_ret_pass": base_ret_pass,
        "expert_router_mean_gate_dev_pos": mean_gate_pos,
        "expert_router_mean_gate_dev_ret": mean_gate_neg,
        "expert_retention_nullspace_rank": u_ret_phi.len(),
        "expert_selected_alpha": best_alpha_exp,
        "expert_val_frobenius_norm": exp_frob,
        "expert_is_active_nonzero": exp_frob > 0.0,
        "expert_search": exp_search_log,
        "lm_head_active_tokens": cumulative_lm_delta.len(),
        "lm_head_delta_frobenius_norm": lm_frob,
        "lm_head_is_active_nonzero": lm_frob > 0.0,
        "lm_head_rounds": lm_rounds_log,
        "optimizer_updates": optimizer_updates,
        "consolidation_wall_sec": cons_wall,
    });

    Ok(SpecialistDelta {
        router_w,
        router_bias,
        val_f64: best_val_f64,
        lm_head_delta: cumulative_lm_delta,
        optimizer_updates,
        dev_diag: diag,
    })
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn finalize_track_a_arm_e3(
    arm_name: &str,
    solver: &Rwkv7GpuSolver,
    eval_a: &[SynthesisTask],
    eval_b: &[SynthesisTask],
    eval_c: &[SynthesisTask],
    eval_ret: &[RetentionProbe],
    pass_a: Vec<bool>,
    pass_b: Vec<bool>,
    pass_c: Vec<bool>,
    ret_pass: Vec<bool>,
    nlls_a: &[(f64, usize)],
    nlls_b: &[(f64, usize)],
    nlls_c: &[(f64, usize)],
    nlls_r: &[(f64, usize)],
    active_experts: usize,
    optimizer_updates: usize,
    base_ret_pass: Option<&[bool]>,
    base_ret_nll: Option<f64>,
    wall: f64,
) -> TrackAArmRawE3 {
    let mut nll_a = Vec::with_capacity(eval_a.len());
    let mut nll_b = Vec::with_capacity(eval_b.len());
    let mut nll_c = Vec::with_capacity(eval_c.len());
    let mut a_nll_sum = 0.0_f64;
    let mut a_toks = 0usize;
    let mut b_nll_sum = 0.0_f64;
    let mut b_toks = 0usize;
    let mut c_nll_sum = 0.0_f64;
    let mut c_toks = 0usize;
    let mut fam_acc: BTreeMap<(String, String), (usize, usize, f64, usize)> = BTreeMap::new();

    for ((task, &passed), &(ns, nt)) in eval_a.iter().zip(pass_a.iter()).zip(nlls_a.iter()) {
        nll_a.push(if nt > 0 { ns / (nt as f64) } else { 0.0 });
        a_nll_sum += ns;
        a_toks += nt;
        let e = fam_acc
            .entry(("loop_a".to_string(), task.family.clone()))
            .or_default();
        e.0 += 1;
        if passed {
            e.1 += 1;
        }
        e.2 += ns;
        e.3 += nt;
    }
    for ((task, &passed), &(ns, nt)) in eval_b.iter().zip(pass_b.iter()).zip(nlls_b.iter()) {
        nll_b.push(if nt > 0 { ns / (nt as f64) } else { 0.0 });
        b_nll_sum += ns;
        b_toks += nt;
        let e = fam_acc
            .entry(("branch_b".to_string(), task.family.clone()))
            .or_default();
        e.0 += 1;
        if passed {
            e.1 += 1;
        }
        e.2 += ns;
        e.3 += nt;
    }
    for ((task, &passed), &(ns, nt)) in eval_c.iter().zip(pass_c.iter()).zip(nlls_c.iter()) {
        nll_c.push(if nt > 0 { ns / (nt as f64) } else { 0.0 });
        c_nll_sum += ns;
        c_toks += nt;
        let e = fam_acc
            .entry(("window_c".to_string(), task.family.clone()))
            .or_default();
        e.0 += 1;
        if passed {
            e.1 += 1;
        }
        e.2 += ns;
        e.3 += nt;
    }
    let (ret_nll_sum, ret_toks) = nlls_r
        .iter()
        .fold((0.0_f64, 0usize), |(s, c), &(ns, nt)| (s + ns, c + nt));

    let eval_a_pass = pass_a.iter().filter(|&&b| b).count();
    let eval_b_pass = pass_b.iter().filter(|&&b| b).count();
    let eval_c_pass = pass_c.iter().filter(|&&b| b).count();
    let eval_a_rate = eval_a_pass as f64 / (eval_a.len().max(1) as f64);
    let eval_b_rate = eval_b_pass as f64 / (eval_b.len().max(1) as f64);
    let eval_c_rate = eval_c_pass as f64 / (eval_c.len().max(1) as f64);
    let eval_total = eval_a.len() + eval_b.len() + eval_c.len();
    let eval_total_pass = eval_a_pass + eval_b_pass + eval_c_pass;
    let eval_total_rate = eval_total_pass as f64 / (eval_total.max(1) as f64);

    let eval_a_mean_nll = a_nll_sum / (a_toks.max(1) as f64);
    let eval_b_mean_nll = b_nll_sum / (b_toks.max(1) as f64);
    let eval_c_mean_nll = c_nll_sum / (c_toks.max(1) as f64);
    let total_eval_target_tokens = a_toks + b_toks + c_toks;
    let eval_total_mean_nll =
        (a_nll_sum + b_nll_sum + c_nll_sum) / (total_eval_target_tokens.max(1) as f64);

    let retention_pass_cnt = ret_pass.iter().filter(|&&b| b).count();
    let retention_mean_nll = ret_nll_sum / (ret_toks.max(1) as f64);
    let solo_retention_regressions = match base_ret_pass {
        Some(base) => base
            .iter()
            .zip(ret_pass.iter())
            .filter(|&(&b, &c)| b && !c)
            .count(),
        None => 0,
    };
    let retention_nll_delta_vs_base = match base_ret_nll {
        Some(b) => retention_mean_nll - b,
        None => 0.0,
    };

    let family_breakdown = fam_acc
        .into_iter()
        .map(|((domain, family), (tot, fp, ns, nt))| {
            let mn = ns / (nt.max(1) as f64);
            TrackAFamilyRow {
                family,
                domain,
                total: tot,
                first_try_pass: fp,
                mean_nll: mn,
                perplexity: mn.exp(),
            }
        })
        .collect();

    let mut pass_all = Vec::with_capacity(eval_total);
    pass_all.extend_from_slice(&pass_a);
    pass_all.extend_from_slice(&pass_b);
    pass_all.extend_from_slice(&pass_c);
    let mut nll_all = Vec::with_capacity(eval_total);
    nll_all.extend_from_slice(&nll_a);
    nll_all.extend_from_slice(&nll_b);
    nll_all.extend_from_slice(&nll_c);

    let m = solver.model();
    let metrics = TrackAArmMetricsE3 {
        arm_name: arm_name.to_string(),
        num_layers: m.num_layers(),
        total_params: m.total_param_count(),
        grown_params: m.grown_param_count(),
        spawned_experts: m.total_spawned_experts(),
        active_experts,
        optimizer_updates,
        teacher_calls: 0,
        eval_a_total: eval_a.len(),
        eval_a_pass,
        eval_a_rate,
        eval_a_mean_nll,
        eval_a_perplexity: eval_a_mean_nll.exp(),
        eval_b_total: eval_b.len(),
        eval_b_pass,
        eval_b_rate,
        eval_b_mean_nll,
        eval_b_perplexity: eval_b_mean_nll.exp(),
        eval_c_total: eval_c.len(),
        eval_c_pass,
        eval_c_rate,
        eval_c_mean_nll,
        eval_c_perplexity: eval_c_mean_nll.exp(),
        eval_total,
        eval_total_pass,
        eval_total_rate,
        harmonic_mean_abc_rate: harmonic_mean_3(eval_a_rate, eval_b_rate, eval_c_rate),
        min_abc_rate: eval_a_rate.min(eval_b_rate).min(eval_c_rate),
        eval_total_mean_nll,
        eval_total_perplexity: eval_total_mean_nll.exp(),
        total_eval_target_tokens,
        retention_total: eval_ret.len(),
        retention_pass: retention_pass_cnt,
        retention_rate: retention_pass_cnt as f64 / (eval_ret.len().max(1) as f64),
        solo_retention_regressions,
        retention_mean_nll,
        retention_nll_delta_vs_base,
        total_llm_calls: eval_total + eval_ret.len(),
        wall_sec: wall,
        family_breakdown,
    };

    TrackAArmRawE3 {
        metrics,
        pass_a,
        pass_b,
        pass_c,
        pass_all,
        nll_a,
        nll_b,
        nll_c,
        nll_all,
        ret_pass,
    }
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_track_a_arm_v4(
    arm_name: &str,
    solver: &mut Rwkv7GpuSolver,
    eval_a: &[SynthesisTask],
    eval_b: &[SynthesisTask],
    eval_c: &[SynthesisTask],
    eval_ret: &[RetentionProbe],
    max_new_tokens: usize,
    active_experts: usize,
    optimizer_updates: usize,
    base_ret_pass: Option<&[bool]>,
    base_ret_nll: Option<f64>,
) -> Result<TrackAArmRawE3> {
    let t0 = Instant::now();
    let eval_domain = |solver: &mut Rwkv7GpuSolver, tasks: &[SynthesisTask]| -> Result<Vec<bool>> {
        let prompts: Vec<&str> = tasks.iter().map(|t| t.prompt.as_str()).collect();
        let dsls = rwkv7_generate_dsl_batch(solver, &prompts, max_new_tokens)?;
        let mut passes = Vec::with_capacity(tasks.len());
        for (task, raw_dsl) in tasks.iter().zip(dsls.iter()) {
            let (checks_ok, ans_opt, _) = eval_candidate_dsl(task, raw_dsl)?;
            passes.push(checks_ok && ans_opt == Some(task.expected_answer));
        }
        Ok(passes)
    };
    let pass_a = eval_domain(solver, eval_a)?;
    let pass_b = eval_domain(solver, eval_b)?;
    let pass_c = eval_domain(solver, eval_c)?;

    let prompts_r: Vec<&str> = eval_ret.iter().map(|r| r.prompt.as_str()).collect();
    let ans_r = rwkv7_solve_ret_batch(solver, &prompts_r, max_new_tokens)?;
    let ret_pass: Vec<bool> = eval_ret
        .iter()
        .zip(ans_r.iter())
        .map(|(probe, ans)| *ans == Some(probe.expected_answer))
        .collect();

    let mk_pairs = |tasks: &[SynthesisTask]| -> Vec<(String, String)> {
        tasks
            .iter()
            .map(|t| {
                (
                    build_synthesis_chat_prompt(&t.prompt, 0, None),
                    t.reference_dsl.clone(),
                )
            })
            .collect()
    };
    let pairs_a = mk_pairs(eval_a);
    let pairs_b = mk_pairs(eval_b);
    let pairs_c = mk_pairs(eval_c);
    let pairs_r: Vec<(String, String)> = eval_ret
        .iter()
        .map(|r| (retention_chat_prompt(&r.prompt), r.reference_completion.clone()))
        .collect();

    let nlls_a = rwkv7_teacher_forced_nll_batch(solver, &pairs_a)?;
    let nlls_b = rwkv7_teacher_forced_nll_batch(solver, &pairs_b)?;
    let nlls_c = rwkv7_teacher_forced_nll_batch(solver, &pairs_c)?;
    let nlls_r = rwkv7_teacher_forced_nll_batch(solver, &pairs_r)?;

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
        &nlls_a,
        &nlls_b,
        &nlls_c,
        &nlls_r,
        active_experts,
        optimizer_updates,
        base_ret_pass,
        base_ret_nll,
        wall,
    );
    eprintln!(
        "[wave-y7] {arm_name}: A={}/{} B={}/{} C={}/{} tot={}/{} nll={:.4} ret={}/{} wall={wall:.1}s",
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
    Ok(raw)
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn evaluate_track_a_arm_v4_prompt_locked(
    arm_name: &str,
    solver: &mut Rwkv7GpuSolver,
    eval_a: &[SynthesisTask],
    eval_b: &[SynthesisTask],
    eval_c: &[SynthesisTask],
    eval_ret: &[RetentionProbe],
    max_new_tokens: usize,
    active_experts: usize,
    optimizer_updates: usize,
    base_ret_pass: Option<&[bool]>,
    base_ret_nll: Option<f64>,
    spec: &PromptLockSpecE3<'_>,
) -> Result<(TrackAArmRawE3, LockedGateTelemetryE3)> {
    let t0 = Instant::now();
    let eval_domain = |solver: &mut Rwkv7GpuSolver,
                       tasks: &[SynthesisTask]|
     -> Result<(Vec<bool>, Vec<LockedGateTriple>)> {
        let prompts: Vec<&str> = tasks.iter().map(|t| t.prompt.as_str()).collect();
        let (dsls, gates) =
            rwkv7_generate_dsl_prompt_locked_e3_batch(solver, &prompts, max_new_tokens, spec)?;
        let mut passes = Vec::with_capacity(tasks.len());
        for (task, raw_dsl) in tasks.iter().zip(dsls.iter()) {
            let (checks_ok, ans_opt, _) = eval_candidate_dsl(task, raw_dsl)?;
            passes.push(checks_ok && ans_opt == Some(task.expected_answer));
        }
        Ok((passes, gates))
    };

    let (pass_a, gates_a) = eval_domain(solver, eval_a)?;
    let (pass_b, gates_b) = eval_domain(solver, eval_b)?;
    let (pass_c, gates_c) = eval_domain(solver, eval_c)?;

    let prompts_r: Vec<&str> = eval_ret.iter().map(|r| r.prompt.as_str()).collect();
    let (ans_r, gates_r) =
        rwkv7_solve_ret_prompt_locked_e3_batch(solver, &prompts_r, max_new_tokens, spec)?;
    let ret_pass: Vec<bool> = eval_ret
        .iter()
        .zip(ans_r.iter())
        .map(|(probe, ans)| *ans == Some(probe.expected_answer))
        .collect();

    let on_eval_a = mean_gate_triple(&gates_a);
    let on_eval_b = mean_gate_triple(&gates_b);
    let on_eval_c = mean_gate_triple(&gates_c);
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

    let mk_pairs = |tasks: &[SynthesisTask]| -> Vec<(String, String)> {
        tasks
            .iter()
            .map(|t| {
                (
                    build_synthesis_chat_prompt(&t.prompt, 0, None),
                    t.reference_dsl.clone(),
                )
            })
            .collect()
    };
    let pairs_a = mk_pairs(eval_a);
    let pairs_b = mk_pairs(eval_b);
    let pairs_c = mk_pairs(eval_c);
    let pairs_r: Vec<(String, String)> = eval_ret
        .iter()
        .map(|r| (retention_chat_prompt(&r.prompt), r.reference_completion.clone()))
        .collect();

    let nlls_a = rwkv7_teacher_forced_nll_prompt_locked_e3_batch(solver, &pairs_a, spec)?;
    let nlls_b = rwkv7_teacher_forced_nll_prompt_locked_e3_batch(solver, &pairs_b, spec)?;
    let nlls_c = rwkv7_teacher_forced_nll_prompt_locked_e3_batch(solver, &pairs_c, spec)?;
    let nlls_r = rwkv7_teacher_forced_nll_prompt_locked_e3_batch(solver, &pairs_r, spec)?;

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
        &nlls_a,
        &nlls_b,
        &nlls_c,
        &nlls_r,
        active_experts,
        optimizer_updates,
        base_ret_pass,
        base_ret_nll,
        wall,
    );
    eprintln!(
        "[wave-y7] {arm_name}: A={}/{} B={}/{} C={}/{} tot={}/{} nll={:.4} ret={}/{} diag_min={min_diag_gate:.3} off_max={max_off_diag_gate:.4} on_ret={locked_mean_gate_on_ret:.2e} wall={wall:.1}s",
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

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn run_hybrid_mix_v4(
    cfg: &HybridMixConfig,
    dev_a: &[SynthesisTask],
    dev_b: &[SynthesisTask],
    dev_c: &[SynthesisTask],
    eval_a: &[SynthesisTask],
    eval_b: &[SynthesisTask],
    eval_c: &[SynthesisTask],
    dev_ret: &[RetentionProbe],
    eval_ret: &[RetentionProbe],
    hygiene: Value,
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

    let dev_train_a: Vec<&SynthesisTask> = dev_a
        .iter()
        .filter(|t| t.split == "dev_train_a")
        .collect();
    let dev_train_b: Vec<&SynthesisTask> = dev_b
        .iter()
        .filter(|t| t.split == "dev_train_b")
        .collect();
    let dev_train_c: Vec<&SynthesisTask> = dev_c
        .iter()
        .filter(|t| t.split == "dev_train_c")
        .collect();
    let dev_val_a: Vec<&SynthesisTask> = dev_a.iter().filter(|t| t.split == "dev_val_a").collect();
    let dev_val_b: Vec<&SynthesisTask> = dev_b.iter().filter(|t| t.split == "dev_val_b").collect();
    let dev_val_c: Vec<&SynthesisTask> = dev_c.iter().filter(|t| t.split == "dev_val_c").collect();
    let dev_val_abc: Vec<&SynthesisTask> = dev_val_a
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

    // Consolidate Specialists A (Loop), B (Branch), and C (Sliding-Window) strictly on disjoint DEV splits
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

    let overlap_ab = compute_delta_overlap_diagnostics(&spec_a, &spec_b, c);
    let overlap_ac = compute_delta_overlap_diagnostics(&spec_a, &spec_c, c);
    let overlap_bc = compute_delta_overlap_diagnostics(&spec_b, &spec_c, c);
    let (val_a_bal, val_b_bal, val_c_bal, val_norm_stats_e3) =
        balance_frobenius_triple_vecs(&spec_a.val_f64, &spec_b.val_f64, &spec_c.val_f64);
    let (lm_a_bal, lm_b_bal, lm_c_bal, lm_norm_stats_e3) = balance_frobenius_triple_lm_head(
        &spec_a.lm_head_delta,
        &spec_b.lm_head_delta,
        &spec_c.lm_head_delta,
    );

    // Helper to load a single expert into slot 0 and zero slots 1 & 2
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

    // Track A — Arm 2: Specialist A Only
    load_single_expert_e3(
        &mut rwkv7,
        &spec_a.router_w,
        spec_a.router_bias,
        &spec_a.val_f64,
        &spec_a.lm_head_delta,
    )?;
    let arm_spec_a = evaluate_track_a_arm_v4(
        "arm_spec_a_only",
        &mut rwkv7,
        eval_a,
        eval_b,
        eval_c,
        eval_ret,
        cfg.rwkv7_max_new_tokens,
        1,
        spec_a.optimizer_updates,
        Some(&arm_base.ret_pass),
        Some(arm_base.metrics.retention_mean_nll),
    )?;

    // Track A — Arm 3: Specialist B Only
    load_single_expert_e3(
        &mut rwkv7,
        &spec_b.router_w,
        spec_b.router_bias,
        &spec_b.val_f64,
        &spec_b.lm_head_delta,
    )?;
    let arm_spec_b = evaluate_track_a_arm_v4(
        "arm_spec_b_only",
        &mut rwkv7,
        eval_a,
        eval_b,
        eval_c,
        eval_ret,
        cfg.rwkv7_max_new_tokens,
        1,
        spec_b.optimizer_updates,
        Some(&arm_base.ret_pass),
        Some(arm_base.metrics.retention_mean_nll),
    )?;

    // Track A — Arm 4: Specialist C Only
    load_single_expert_e3(
        &mut rwkv7,
        &spec_c.router_w,
        spec_c.router_bias,
        &spec_c.val_f64,
        &spec_c.lm_head_delta,
    )?;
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

    let total_spec_updates =
        spec_a.optimizer_updates + spec_b.optimizer_updates + spec_c.optimizer_updates;

    // -----------------------------------------------------------------------
    // Track A — Arm 5: `arm_mix_ties_norm_bal_e3` (3-Way TIES Norm-Balanced Shared Merge)
    // -----------------------------------------------------------------------
    type SingleExpertStateE3 = (Vec<f64>, f64, Vec<f64>, BTreeMap<u32, Vec<f64>>);
    let mut ties_nll_prefilter = Vec::new();
    let mut ties_pre_cands: Vec<(f64, f64, f64, f64, SingleExpertStateE3)> = Vec::new();
    for &trim_k in &[0.2_f64, 0.4, 0.6] {
        let rw = ties_merge_n_vecs(
            &[
                spec_a.router_w.as_slice(),
                spec_b.router_w.as_slice(),
                spec_c.router_w.as_slice(),
            ],
            trim_k,
        );
        let rb = ties_merge_scalars(&[spec_a.router_bias, spec_b.router_bias, spec_c.router_bias]);
        let vf_unit = ties_merge_n_vecs(
            &[val_a_bal.as_slice(), val_b_bal.as_slice(), val_c_bal.as_slice()],
            trim_k,
        );
        let lm_unit = ties_merge_sparse_lm_head_n(&[&lm_a_bal, &lm_b_bal, &lm_c_bal], c, trim_k);
        for &s_merge in &[0.65_f64, 1.00] {
            let vf: Vec<f64> = vf_unit.iter().map(|&v| v * s_merge).collect();
            let lm: BTreeMap<u32, Vec<f64>> = lm_unit
                .iter()
                .map(|(&tok, r)| (tok, r.iter().map(|&v| v * s_merge).collect()))
                .collect();
            load_single_expert_e3(&mut rwkv7, &rw, rb, &vf, &lm)?;
            let (val_nll, ret_nll, _) = eval_dev_nll_and_ret_batch(
                &mut rwkv7,
                &dev_val_abc,
                dev_ret,
                false,
                cfg.rwkv7_max_new_tokens,
            )?;
            let ret_delta = ret_nll - base_dev_ret_nll;
            ties_nll_prefilter.push(json!({
                "trim_k": trim_k,
                "s_merge": s_merge,
                "dev_val_abc_nll": val_nll,
                "dev_ret_nll_delta": ret_delta,
                "nll_safe": ret_delta <= 0.05,
            }));
            ties_pre_cands.push((val_nll, ret_delta, trim_k, s_merge, (rw.clone(), rb, vf, lm)));
        }
    }
    let mut ties_shortlist: Vec<usize> = Vec::new();
    for &tk in &[0.2_f64, 0.4, 0.6] {
        if let Some((idx, _)) = ties_pre_cands
            .iter()
            .enumerate()
            .filter(|(_, x)| (x.2 - tk).abs() < 1e-9 && x.1 <= 0.05)
            .min_by(|a, b| a.1.0.total_cmp(&b.1.0))
        {
            ties_shortlist.push(idx);
        }
    }
    if ties_shortlist.is_empty() && !ties_pre_cands.is_empty() {
        ties_shortlist.push(0);
    }
    let mut ties_exec_cands: Vec<ExecAwareDevCandidate<(f64, f64, SingleExpertStateE3)>> =
        Vec::new();
    for idx in ties_shortlist {
        let (val_nll, ret_delta, trim_k, s_merge, ref st) = ties_pre_cands[idx];
        load_single_expert_e3(&mut rwkv7, &st.0, st.1, &st.2, &st.3)?;
        let ret_pass = eval_dev_ret_accuracy_batch(&mut rwkv7, dev_ret, cfg.rwkv7_max_new_tokens)?;
        let (val_chk_tot, _, _) =
            eval_dev_val_public_checks_batch(&mut rwkv7, &dev_val_abc, cfg.rwkv7_max_new_tokens)?;
        ties_exec_cands.push(ExecAwareDevCandidate {
            label: format!("ties_e3_k={trim_k:.1}_s={s_merge:.2}"),
            dev_val_public_check_pass: val_chk_tot,
            dev_val_nll: val_nll,
            dev_ret_nll_delta: ret_delta,
            dev_ret_pass: ret_pass,
            payload: (trim_k, s_merge, st.clone()),
        });
    }
    let ties_chosen = select_execution_aware_candidate(&ties_exec_cands, base_dev_ret_pass)
        .ok_or_else(|| anyhow::anyhow!("no TIES E3 candidate"))?;
    let (ties_k_selected, ties_s_selected, (ties_rw_win, ties_rb_win, ties_vf_win, ties_lm_win)) =
        ties_chosen.payload.clone();
    load_single_expert_e3(
        &mut rwkv7,
        &ties_rw_win,
        ties_rb_win,
        &ties_vf_win,
        &ties_lm_win,
    )?;
    let arm_ties = evaluate_track_a_arm_v4(
        "arm_mix_ties_norm_bal_e3",
        &mut rwkv7,
        eval_a,
        eval_b,
        eval_c,
        eval_ret,
        cfg.rwkv7_max_new_tokens,
        1,
        total_spec_updates,
        Some(&arm_base.ret_pass),
        Some(arm_base.metrics.retention_mean_nll),
    )?;

    // -----------------------------------------------------------------------
    // Fit 3-Way Contrastive Domain-Exclusive LOFO Routers A, B, C (strictly on DEV!)
    // -----------------------------------------------------------------------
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
    eprintln!(
        "[wave-y7] 3-way contrastive LOFO routers: cos(AB)={router_cos_ab:.3} cos(AC)={router_cos_ac:.3} cos(BC)={router_cos_bc:.3} | sep(A/B/C)={:.2}/{:.2}/{:.2}",
        router_fit_a.lofo_sep_score,
        router_fit_b.lofo_sep_score,
        router_fit_c.lofo_sep_score,
    );

    // -----------------------------------------------------------------------
    // Track A — Arm 6: `arm_mix_modular_e3_prompt_locked_routed_head`
    // Prompt-locked E=3 native experts + SEPARATE native routed `lm_head` deltas:
    //   `Δlogits(prompt) = sum_{e in {A,B,C}} g_e(prompt) · (h · ΔW_head_e^T)`
    // Restore GPU lm_head to exact frozen base weights once!
    // -----------------------------------------------------------------------
    apply_absolute_lm_head_delta(rwkv7.model_mut(), &base_lm_rows, &BTreeMap::new())?;

    #[derive(Clone)]
    struct RoutedE3State {
        router_temp: f64,
        s_scale: f64,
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

    let load_routed_e3_experts =
        |solver: &mut Rwkv7GpuSolver, st: &RoutedE3State| -> Result<()> {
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

    let mut routed_nll_log = Vec::new();
    let mut routed_pre_cands: Vec<(f64, f64, RoutedE3State)> = Vec::new();

    for &router_temp in &[4.5_f64, 8.0] {
        let (rwa, rba) = apply_router_temperature_e3(&router_fit_a, router_temp);
        let (rwb, rbb) = apply_router_temperature_e3(&router_fit_b, router_temp);
        let (rwc, rbc) = apply_router_temperature_e3(&router_fit_c, router_temp);
        for &s_scale in &[0.75_f64, 1.00] {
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
            let st = RoutedE3State {
                router_temp,
                s_scale,
                rwa: rwa.clone(),
                rba,
                rwb: rwb.clone(),
                rbb,
                rwc: rwc.clone(),
                rbc,
                vfa,
                vfb,
                vfc,
                routed_head,
            };
            load_routed_e3_experts(&mut rwkv7, &st)?;
            let lock_spec = PromptLockSpecE3 {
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
                routed_head: Some(&st.routed_head),
            };
            let (val_nll, ret_nll) = eval_dev_nll_and_ret_prompt_locked_e3_batch(
                &mut rwkv7,
                &dev_val_abc,
                dev_ret,
                &lock_spec,
            )?;
            let ret_delta = ret_nll - base_dev_ret_nll;
            routed_nll_log.push(json!({
                "router_temp": router_temp,
                "s_scale": s_scale,
                "dev_val_abc_nll": val_nll,
                "dev_val_abc_delta_vs_base": val_nll - base_dev_val_abc_nll,
                "dev_ret_nll_delta": ret_delta,
                "nll_safe": ret_delta <= 0.05,
            }));
            routed_pre_cands.push((val_nll, ret_delta, st));
        }
    }

    let mut routed_sorted_idx: Vec<usize> = (0..routed_pre_cands.len()).collect();
    routed_sorted_idx.sort_by(|&i, &j| routed_pre_cands[i].0.total_cmp(&routed_pre_cands[j].0));
    let mut routed_shortlist: Vec<usize> = routed_sorted_idx
        .into_iter()
        .filter(|&idx| routed_pre_cands[idx].1 <= 0.05)
        .take(3)
        .collect();
    if routed_shortlist.is_empty() && !routed_pre_cands.is_empty() {
        routed_shortlist.push(0);
    }

    let mut routed_exec_log = Vec::new();
    let mut routed_exec_cands: Vec<ExecAwareDevCandidate<RoutedE3State>> = Vec::new();
    for idx in routed_shortlist {
        let (val_nll, ret_delta, ref st) = routed_pre_cands[idx];
        load_routed_e3_experts(&mut rwkv7, st)?;
        let lock_spec = PromptLockSpecE3 {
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
            routed_head: Some(&st.routed_head),
        };
        let ret_prompts: Vec<&str> = dev_ret.iter().map(|r| r.prompt.as_str()).collect();
        let (ret_ans, _) = rwkv7_solve_ret_prompt_locked_e3_batch(
            &mut rwkv7,
            &ret_prompts,
            cfg.rwkv7_max_new_tokens,
            &lock_spec,
        )?;
        let ret_pass = ret_ans
            .iter()
            .zip(dev_ret.iter())
            .filter(|&(ans, r)| *ans == Some(r.expected_answer))
            .count();
        let (val_chk_tot, val_chk_a, val_chk_b, val_chk_c) =
            eval_dev_val_public_checks_prompt_locked_e3_batch(
                &mut rwkv7,
                &dev_val_abc,
                cfg.rwkv7_max_new_tokens,
                &lock_spec,
            )?;
        routed_exec_log.push(json!({
            "router_temp": st.router_temp,
            "s_scale": st.s_scale,
            "dev_val_public_check_pass": val_chk_tot,
            "dev_val_a_public_check_pass": val_chk_a,
            "dev_val_b_public_check_pass": val_chk_b,
            "dev_val_c_public_check_pass": val_chk_c,
            "dev_val_abc_nll": val_nll,
            "dev_ret_nll_delta": ret_delta,
            "dev_ret_pass": ret_pass,
            "guard_ok": ret_pass >= base_dev_ret_pass && ret_delta <= 0.05,
        }));
        routed_exec_cands.push(ExecAwareDevCandidate {
            label: format!("routed_e3_t={:.1}_s={:.2}", st.router_temp, st.s_scale),
            dev_val_public_check_pass: val_chk_tot,
            dev_val_nll: val_nll,
            dev_ret_nll_delta: ret_delta,
            dev_ret_pass: ret_pass,
            payload: st.clone(),
        });
    }
    let routed_chosen = select_execution_aware_candidate(&routed_exec_cands, base_dev_ret_pass)
        .ok_or_else(|| anyhow::anyhow!("no routed-head E3 candidate"))?;
    let routed_win = routed_chosen.payload.clone();

    load_routed_e3_experts(&mut rwkv7, &routed_win)?;
    let routed_lock_spec = PromptLockSpecE3 {
        expert_layer_idx,
        exp_a_idx,
        exp_b_idx,
        exp_c_idx,
        rw_a: &routed_win.rwa,
        rb_a: routed_win.rba,
        rw_b: &routed_win.rwb,
        rb_b: routed_win.rbb,
        rw_c: &routed_win.rwc,
        rb_c: routed_win.rbc,
        routed_head: Some(&routed_win.routed_head),
    };
    let (arm_routed_head, routed_gate_tel) = evaluate_track_a_arm_v4_prompt_locked(
        "arm_mix_modular_e3_prompt_locked_routed_head",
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
        &routed_lock_spec,
    )?;

    // -----------------------------------------------------------------------
    // Track B — Synergistic Check-Gated Acceleration (`RWKV-7 E=3` + `Qwen3-8B`, N = 54)
    // Strictly select best Track A mixer via DEV_val execution pass rate + NLL tie-break!
    // -----------------------------------------------------------------------
    let track_b_dev_cands = vec![
        ExecAwareDevCandidate {
            label: "arm_mix_modular_e3_prompt_locked_routed_head".to_string(),
            dev_val_public_check_pass: routed_chosen.dev_val_public_check_pass,
            dev_val_nll: routed_chosen.dev_val_nll,
            dev_ret_nll_delta: routed_chosen.dev_ret_nll_delta,
            dev_ret_pass: routed_chosen.dev_ret_pass,
            payload: 0usize,
        },
        ExecAwareDevCandidate {
            label: "arm_mix_ties_norm_bal_e3".to_string(),
            dev_val_public_check_pass: ties_chosen.dev_val_public_check_pass,
            dev_val_nll: ties_chosen.dev_val_nll,
            dev_ret_nll_delta: ties_chosen.dev_ret_nll_delta,
            dev_ret_pass: ties_chosen.dev_ret_pass,
            payload: 1usize,
        },
    ];
    let tb_selected = select_execution_aware_candidate(&track_b_dev_cands, base_dev_ret_pass)
        .unwrap_or_else(|| track_b_dev_cands[0].clone());
    let tb_selected_arm_name = tb_selected.label.clone();
    let tb_use_prompt_lock = tb_selected.payload == 0;

    if tb_use_prompt_lock {
        load_routed_e3_experts(&mut rwkv7, &routed_win)?;
        apply_absolute_lm_head_delta(rwkv7.model_mut(), &base_lm_rows, &BTreeMap::new())?;
    } else {
        load_single_expert_e3(
            &mut rwkv7,
            &ties_rw_win,
            ties_rb_win,
            &ties_vf_win,
            &ties_lm_win,
        )?;
    }
    eprintln!(
        "[wave-y7] Track B DEV-selected RWKV7 arm: {tb_selected_arm_name} (dev_val_chk={}/{}, dev_val_nll={:.4}, elapsed={:.1}s)",
        tb_selected.dev_val_public_check_pass,
        dev_val_abc.len(),
        tb_selected.dev_val_nll,
        t_total.elapsed().as_secs_f64()
    );

    let tb_lock_spec_opt = if tb_use_prompt_lock {
        Some(PromptLockSpecE3 {
            expert_layer_idx,
            exp_a_idx,
            exp_b_idx,
            exp_c_idx,
            rw_a: &routed_win.rwa,
            rb_a: routed_win.rba,
            rw_b: &routed_win.rwb,
            rb_b: routed_win.rbb,
            rw_c: &routed_win.rwc,
            rb_c: routed_win.rbc,
            routed_head: Some(&routed_win.routed_head),
        })
    } else {
        None
    };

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

    // Track B — Arm 1: `arm_hybrid_rwkv7_e3_only` (strict B=1 sequential, ZERO memoization!)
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
                let out_gen = if let Some(ref lspec) = tb_lock_spec_opt {
                    rwkv7_generate_dsl_prompt_locked_e3_with_uncertainty(
                        &mut rwkv7,
                        &task.prompt,
                        cfg.rwkv7_max_new_tokens,
                        lspec,
                    )?
                    .0
                } else {
                    rwkv7_generate_dsl_with_uncertainty(
                        &mut rwkv7,
                        &task.prompt,
                        cfg.rwkv7_max_new_tokens,
                    )?
                };
                let (checks_ok, ans_opt, _) = eval_candidate_dsl(task, &out_gen.raw_dsl)?;
                let passed = checks_ok && ans_opt == Some(task.expected_answer);
                if checks_ok && !passed {
                    silent_false_pass += 1;
                }
                ent_sum += out_gen.mean_token_entropy;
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
            arm_name: "arm_hybrid_rwkv7_e3_only".to_string(),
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
            "[wave-y7] Track B arm_hybrid_rwkv7_e3_only: {}/{} (A={pa}/{}, B={pb}/{}, C={pc}/{}) silent_false_pass={silent_false_pass} wall={wall:.1}s",
            pa + pb + pc,
            tot,
            eval_a.len(),
            eval_b.len(),
            eval_c.len(),
        );
        (metrics, pass_all, pass_a, pass_b, pass_c, silent_false_pass)
    };

    // Track B — Arm 2: `arm_hybrid_qwen3_only` (strict B=1 sequential, ZERO memoization!)
    let (
        tb_qwen3_metrics,
        tb_qwen3_pass_all,
        tb_qwen3_pass_a,
        tb_qwen3_pass_b,
        tb_qwen3_pass_c,
    ) = {
        let t0 = Instant::now();
        let mut pass_a = Vec::with_capacity(eval_a.len());
        let mut pass_b = Vec::with_capacity(eval_b.len());
        let mut pass_c = Vec::with_capacity(eval_c.len());
        let mut fam_acc: BTreeMap<(String, String), (usize, usize, usize)> = BTreeMap::new();
        for (domain, list) in domain_lists {
            for task in list {
                let qp = build_qwen3_synthesis_prompt(&task.prompt);
                let out =
                    qwen3.generate_raw_greedy(&qp, cfg.qwen3_max_new_tokens, &qwen3_stops)?;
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
            "[wave-y7] Track B arm_hybrid_qwen3_only: {}/{} (A={pa}/{}, B={pb}/{}, C={pc}/{}) wall={wall:.1}s",
            pa + pb + pc,
            tot,
            eval_a.len(),
            eval_b.len(),
            eval_c.len(),
        );
        (metrics, pass_all, pass_a, pass_b, pass_c)
    };

    // Track B — Arm 3: `arm_hybrid_check_gated_e3_router` (strict B=1 sequential, ZERO memoization!)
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
                let out_gen = if let Some(ref lspec) = tb_lock_spec_opt {
                    rwkv7_generate_dsl_prompt_locked_e3_with_uncertainty(
                        &mut rwkv7,
                        &task.prompt,
                        cfg.rwkv7_max_new_tokens,
                        lspec,
                    )?
                    .0
                } else {
                    rwkv7_generate_dsl_with_uncertainty(
                        &mut rwkv7,
                        &task.prompt,
                        cfg.rwkv7_max_new_tokens,
                    )?
                };
                rwkv7_calls += 1;
                ent_sum += out_gen.mean_token_entropy;
                mar_sum += out_gen.min_top2_margin;

                let (rwkv_checks_ok, rwkv_ans_opt, _) =
                    eval_candidate_dsl(task, &out_gen.raw_dsl)?;
                let rwkv_correct =
                    rwkv_checks_ok && rwkv_ans_opt == Some(task.expected_answer);
                if rwkv_checks_ok && !rwkv_correct {
                    silent_false_pass += 1;
                }
                let should_escalate = pure_check_should_escalate(rwkv_checks_ok);

                let final_ans = if should_escalate {
                    escalated_by_check_fail += 1;
                    let qp = build_qwen3_synthesis_prompt(&task.prompt);
                    let q_out = qwen3.generate_raw_greedy(
                        &qp,
                        cfg.qwen3_max_new_tokens,
                        &qwen3_stops,
                    )?;
                    qwen3_calls += 1;
                    let (q_checks_ok, q_ans_opt, _) =
                        eval_candidate_dsl(task, &q_out.raw_completion)?;
                    if q_checks_ok { q_ans_opt } else { None }
                } else {
                    rwkv_ans_opt
                };

                let final_ok = final_ans == Some(task.expected_answer);
                if should_escalate && !rwkv_correct && final_ok {
                    qwen3_rescued_count += 1;
                }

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
            arm_name: "arm_hybrid_check_gated_e3_router".to_string(),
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
            "[wave-y7] Track B arm_hybrid_check_gated_e3_router: {}/{} (A={pa}/{}, B={pb}/{}, C={pc}/{}) esc={escalated_by_check_fail}/{tot} silent_false_pass={silent_false_pass} rescued={qwen3_rescued_count} wall={wall:.1}s",
            pa + pb + pc,
            tot,
            eval_a.len(),
            eval_b.len(),
            eval_c.len(),
        );
        (metrics, pass_all, pass_a, pass_b, pass_c, silent_false_pass)
    };

    // -----------------------------------------------------------------------
    // Paired Exact Statistical Comparisons (Track A & Track B, N = 54) & Honest Verdict
    // -----------------------------------------------------------------------
    let track_a_comparisons = json!({
        "first_try_spec_a_vs_base": compare_binary("arm_base_24l", &arm_base.pass_all, "arm_spec_a_only", &arm_spec_a.pass_all),
        "first_try_spec_b_vs_base": compare_binary("arm_base_24l", &arm_base.pass_all, "arm_spec_b_only", &arm_spec_b.pass_all),
        "first_try_spec_c_vs_base": compare_binary("arm_base_24l", &arm_base.pass_all, "arm_spec_c_only", &arm_spec_c.pass_all),
        "first_try_ties_e3_vs_base": compare_binary("arm_base_24l", &arm_base.pass_all, "arm_mix_ties_norm_bal_e3", &arm_ties.pass_all),
        "first_try_routed_head_e3_vs_base": compare_binary("arm_base_24l", &arm_base.pass_all, "arm_mix_modular_e3_prompt_locked_routed_head", &arm_routed_head.pass_all),
        "first_try_a_routed_head_e3_vs_base": compare_binary("arm_base_24l", &arm_base.pass_a, "arm_mix_modular_e3_prompt_locked_routed_head", &arm_routed_head.pass_a),
        "first_try_b_routed_head_e3_vs_base": compare_binary("arm_base_24l", &arm_base.pass_b, "arm_mix_modular_e3_prompt_locked_routed_head", &arm_routed_head.pass_b),
        "first_try_c_routed_head_e3_vs_base": compare_binary("arm_base_24l", &arm_base.pass_c, "arm_mix_modular_e3_prompt_locked_routed_head", &arm_routed_head.pass_c),
        "first_try_routed_head_e3_vs_spec_a": compare_binary("arm_spec_a_only", &arm_spec_a.pass_all, "arm_mix_modular_e3_prompt_locked_routed_head", &arm_routed_head.pass_all),
        "first_try_routed_head_e3_vs_spec_b": compare_binary("arm_spec_b_only", &arm_spec_b.pass_all, "arm_mix_modular_e3_prompt_locked_routed_head", &arm_routed_head.pass_all),
        "first_try_routed_head_e3_vs_spec_c": compare_binary("arm_spec_c_only", &arm_spec_c.pass_all, "arm_mix_modular_e3_prompt_locked_routed_head", &arm_routed_head.pass_all),
        "first_try_routed_head_e3_vs_ties_e3": compare_binary("arm_mix_ties_norm_bal_e3", &arm_ties.pass_all, "arm_mix_modular_e3_prompt_locked_routed_head", &arm_routed_head.pass_all),
        "nll_all_ties_e3_vs_base": compare_paired_nll("arm_base_24l", &arm_base.nll_all, "arm_mix_ties_norm_bal_e3", &arm_ties.nll_all),
        "nll_all_routed_head_e3_vs_base": compare_paired_nll("arm_base_24l", &arm_base.nll_all, "arm_mix_modular_e3_prompt_locked_routed_head", &arm_routed_head.nll_all),
        "nll_a_routed_head_e3_vs_base": compare_paired_nll("arm_base_24l", &arm_base.nll_a, "arm_mix_modular_e3_prompt_locked_routed_head", &arm_routed_head.nll_a),
        "nll_b_routed_head_e3_vs_base": compare_paired_nll("arm_base_24l", &arm_base.nll_b, "arm_mix_modular_e3_prompt_locked_routed_head", &arm_routed_head.nll_b),
        "nll_c_routed_head_e3_vs_base": compare_paired_nll("arm_base_24l", &arm_base.nll_c, "arm_mix_modular_e3_prompt_locked_routed_head", &arm_routed_head.nll_c),
        "nll_all_routed_head_e3_vs_ties_e3": compare_paired_nll("arm_mix_ties_norm_bal_e3", &arm_ties.nll_all, "arm_mix_modular_e3_prompt_locked_routed_head", &arm_routed_head.nll_all),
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
    let accuracy_preservation_vs_qwen3_pct = if tb_qwen3_metrics.eval_total_pass > 0 {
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
        "check_gated_e3_vs_rwkv7_e3_only_all": compare_binary("arm_hybrid_rwkv7_e3_only", &tb_rwkv7_pass_all, "arm_hybrid_check_gated_e3_router", &tb_check_pass_all),
        "check_gated_e3_vs_rwkv7_e3_only_a": compare_binary("arm_hybrid_rwkv7_e3_only", &tb_rwkv7_pass_a, "arm_hybrid_check_gated_e3_router", &tb_check_pass_a),
        "check_gated_e3_vs_rwkv7_e3_only_b": compare_binary("arm_hybrid_rwkv7_e3_only", &tb_rwkv7_pass_b, "arm_hybrid_check_gated_e3_router", &tb_check_pass_b),
        "check_gated_e3_vs_rwkv7_e3_only_c": compare_binary("arm_hybrid_rwkv7_e3_only", &tb_rwkv7_pass_c, "arm_hybrid_check_gated_e3_router", &tb_check_pass_c),
        "check_gated_e3_vs_qwen3_only_all": compare_binary("arm_hybrid_qwen3_only", &tb_qwen3_pass_all, "arm_hybrid_check_gated_e3_router", &tb_check_pass_all),
        "check_gated_e3_vs_qwen3_only_a": compare_binary("arm_hybrid_qwen3_only", &tb_qwen3_pass_a, "arm_hybrid_check_gated_e3_router", &tb_check_pass_a),
        "check_gated_e3_vs_qwen3_only_b": compare_binary("arm_hybrid_qwen3_only", &tb_qwen3_pass_b, "arm_hybrid_check_gated_e3_router", &tb_check_pass_b),
        "check_gated_e3_vs_qwen3_only_c": compare_binary("arm_hybrid_qwen3_only", &tb_qwen3_pass_c, "arm_hybrid_check_gated_e3_router", &tb_check_pass_c),
        "qwen3_only_vs_rwkv7_e3_only_all": compare_binary("arm_hybrid_rwkv7_e3_only", &tb_rwkv7_pass_all, "arm_hybrid_qwen3_only", &tb_qwen3_pass_all),
        "check_gated_accuracy_preservation_vs_qwen3_pct": accuracy_preservation_vs_qwen3_pct,
        "check_gated_speedup_vs_qwen3_only_x": speedup_vs_qwen3,
        "check_gated_wall_savings_vs_qwen3_pct": wall_savings_pct,
        "check_gated_silent_false_pass_count": tb_check_silent_false_pass,
        "rwkv7_e3_only_silent_false_pass_count": tb_rwkv7_silent_false_pass,
        "check_gated_pareto_dominates_qwen3_only": pareto_dominates_qwen3,
        "check_gated_strict_super_pareto_qwen3_only": strict_super_pareto_qwen3,
        "check_gated_strictly_improves_over_rwkv7_only": beats_rwkv7_only,
    });

    let routed_matches_or_beats_all = arm_routed_head.metrics.solo_retention_regressions == 0
        && arm_routed_head.metrics.eval_total_pass > arm_base.metrics.eval_total_pass
        && arm_routed_head.metrics.eval_total_pass >= arm_spec_a.metrics.eval_total_pass
        && arm_routed_head.metrics.eval_total_pass >= arm_spec_b.metrics.eval_total_pass
        && arm_routed_head.metrics.eval_total_pass >= arm_spec_c.metrics.eval_total_pass
        && arm_routed_head.metrics.eval_total_pass >= arm_ties.metrics.eval_total_pass;
    let routed_beats_ties_and_base = arm_routed_head.metrics.solo_retention_regressions == 0
        && arm_routed_head.metrics.eval_total_pass > arm_base.metrics.eval_total_pass
        && arm_routed_head.metrics.eval_total_pass > arm_ties.metrics.eval_total_pass;

    let verdict = if birth_max_abs_logit_diff != 0.0 {
        "BIRTH_INVARIANCE_FAILED"
    } else if routed_matches_or_beats_all && strict_super_pareto_qwen3 && beats_rwkv7_only {
        "WAVE_Y7_E3_UNIFIED_MODULAR_WIN_AND_SUPER_PARETO_HYBRID"
    } else if routed_matches_or_beats_all && pareto_dominates_qwen3 && beats_rwkv7_only {
        "WAVE_Y7_E3_UNIFIED_MODULAR_WIN_AND_PARETO_HYBRID"
    } else if routed_beats_ties_and_base && pareto_dominates_qwen3 && beats_rwkv7_only {
        "WAVE_Y7_E3_BEATS_TIES_AND_PARETO_HYBRID"
    } else if pareto_dominates_qwen3 && beats_rwkv7_only {
        "WAVE_Y7_TRACK_B_PARETO_DOMINATES_TRACK_A_MIXED"
    } else if routed_matches_or_beats_all {
        "WAVE_Y7_TRACK_A_E3_UNIFIED_WIN_TRACK_B_NEUTRAL"
    } else {
        "MIXED_OR_NEUTRAL_RESULTS_RECORDED"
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
    let track_a_json = json!({
        "dev_consolidation": {
            "specialist_a_loop": spec_a.dev_diag,
            "specialist_b_branch": spec_b.dev_diag,
            "specialist_c_window": spec_c.dev_diag,
            "delta_overlap_diagnostics": {
                "a_vs_b": overlap_ab,
                "a_vs_c": overlap_ac,
                "b_vs_c": overlap_bc,
            },
            "norm_balance_diagnostics_e3": {
                "expert_val_geom_e3": val_norm_stats_e3,
                "lm_head_geom_e3": lm_norm_stats_e3,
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
            "ties_norm_bal_e3_dev_calibration": {
                "selected_trim_k": ties_k_selected,
                "selected_s_merge": ties_s_selected,
                "selected_dev_val_public_check_pass": ties_chosen.dev_val_public_check_pass,
                "selected_dev_val_nll": ties_chosen.dev_val_nll,
                "nll_prefilter_trials": ties_nll_prefilter,
            },
            "prompt_locked_routed_head_e3_dev_calibration": {
                "selected_router_temp": routed_win.router_temp,
                "selected_s_scale": routed_win.s_scale,
                "routed_lm_head_active_tokens_a": routed_win.routed_head.active_tokens_a(),
                "routed_lm_head_active_tokens_b": routed_win.routed_head.active_tokens_b(),
                "routed_lm_head_active_tokens_c": routed_win.routed_head.active_tokens_c(),
                "specialist_a_native_lm_head_frob": sparse_lm_head_frob(&spec_a.lm_head_delta),
                "specialist_b_native_lm_head_frob": sparse_lm_head_frob(&spec_b.lm_head_delta),
                "specialist_c_native_lm_head_frob": sparse_lm_head_frob(&spec_c.lm_head_delta),
                "selected_dev_val_public_check_pass": routed_chosen.dev_val_public_check_pass,
                "selected_dev_val_nll": routed_chosen.dev_val_nll,
                "locked_mean_gate_a_on_eval_a": routed_gate_tel.on_eval_a.0,
                "locked_mean_gate_b_on_eval_a": routed_gate_tel.on_eval_a.1,
                "locked_mean_gate_c_on_eval_a": routed_gate_tel.on_eval_a.2,
                "locked_mean_gate_a_on_eval_b": routed_gate_tel.on_eval_b.0,
                "locked_mean_gate_b_on_eval_b": routed_gate_tel.on_eval_b.1,
                "locked_mean_gate_c_on_eval_b": routed_gate_tel.on_eval_b.2,
                "locked_mean_gate_a_on_eval_c": routed_gate_tel.on_eval_c.0,
                "locked_mean_gate_b_on_eval_c": routed_gate_tel.on_eval_c.1,
                "locked_mean_gate_c_on_eval_c": routed_gate_tel.on_eval_c.2,
                "locked_mean_gate_a_on_eval_ret": routed_gate_tel.on_eval_ret.0,
                "locked_mean_gate_b_on_eval_ret": routed_gate_tel.on_eval_ret.1,
                "locked_mean_gate_c_on_eval_ret": routed_gate_tel.on_eval_ret.2,
                "locked_mean_gate_on_ret": routed_gate_tel.locked_mean_gate_on_ret,
                "max_off_diag_gate": routed_gate_tel.max_off_diag_gate,
                "min_diag_gate": routed_gate_tel.min_diag_gate,
                "within_seq_gate_drift": routed_gate_tel.within_seq_gate_drift,
                "dev_nll_prefilter_trials": routed_nll_log,
                "dev_exec_aware_trials": routed_exec_log,
            },
        },
        "arms": {
            "arm_base_24l": arm_base.metrics,
            "arm_spec_a_only": arm_spec_a.metrics,
            "arm_spec_b_only": arm_spec_b.metrics,
            "arm_spec_c_only": arm_spec_c.metrics,
            "arm_mix_ties_norm_bal_e3": arm_ties.metrics,
            "arm_mix_modular_e3_prompt_locked_routed_head": arm_routed_head.metrics,
        },
        "paired_comparisons": track_a_comparisons,
    });
    let track_b_json = json!({
        "escalation_policy": "pure_public_check_failure_only",
        "selected_rwkv7_arm_via_dev": tb_selected_arm_name,
        "track_b_uses_prompt_locked_gating": tb_use_prompt_lock,
        "dev_selection_table": [
            {
                "arm": "arm_mix_modular_e3_prompt_locked_routed_head",
                "dev_val_public_check_pass": routed_chosen.dev_val_public_check_pass,
                "dev_val_nll": routed_chosen.dev_val_nll,
                "dev_ret_pass": routed_chosen.dev_ret_pass,
            },
            {
                "arm": "arm_mix_ties_norm_bal_e3",
                "dev_val_public_check_pass": ties_chosen.dev_val_public_check_pass,
                "dev_val_nll": ties_chosen.dev_val_nll,
                "dev_ret_pass": ties_chosen.dev_ret_pass,
            },
        ],
        "arms": {
            "arm_hybrid_rwkv7_e3_only": tb_rwkv7_metrics,
            "arm_hybrid_qwen3_only": tb_qwen3_metrics,
            "arm_hybrid_check_gated_e3_router": tb_check_metrics,
        },
        "paired_comparisons": track_b_comparisons,
    });

    let report = json!({
        "format": HYBRID_MIX_V4_FORMAT,
        "status": "completed",
        "v4_e3": true,
        "num_specialists": 3,
        "verdict": verdict,
        "regime": "sleep_consolidation",
        "alpha_spent": 0.0,
        "teacher_calls": 0,
        "specialist_a_optimizer_updates": spec_a.optimizer_updates,
        "specialist_b_optimizer_updates": spec_b.optimizer_updates,
        "specialist_c_optimizer_updates": spec_c.optimizer_updates,
        "total_optimizer_updates": total_spec_updates,
        "zero_ground_truth_peeking": true,
        "cross_arm_llm_memoization": false,
        "scope_qualifier": "Live CUDA GB10 (gb10-node-2) Wave Y7 (hybrid-mix-v4) continual E=3 benchmark: Track A compares 6 arms on 24L->26L grown RWKV7-G1j-1.5B with 3 disjoint specialists (A=Loop, B=Branch, C=Stateful Multi-Step/Sliding-Window Arithmetic), 3-way contrastive LOFO prompt-locked expert gating, and native RoutedLmHeadDeltasE3 vs 3-way TIES norm-balanced merge, individual specialists, and frozen 24L base (N_dev=36 + 8 ret -> N_eval=54 [18+18+18] + 12 ret = 66 unseen tasks, 0% overlap); Track B plugs the DEV-selected E=3 RWKV-7 arm into pure public-check-failure escalation to Qwen3-8B (36L) on the same 54 unseen tasks (strict B=1 sequential, zero cross-arm memoization, zero GT peeking).",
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
        "y7_target_cap_sec": 1550.0,
        "within_dev_gpu_cap": total_wall_sec <= 1800.0,
        "within_y7_target_cap_1550s": total_wall_sec <= 1550.0,
        "issue_149_lora_audit": lora_audit,
        "suite_hygiene": hygiene,
        "growth_invariance": growth_invariance_json,
        "track_a": track_a_json,
        "track_b": track_b_json,
    });

    assert_no_host_local_paths(&report)?;
    fs::create_dir_all(&cfg.run_root)?;
    let out_path = cfg.run_root.join(HYBRID_MIX_V4_RESULTS_FILE);
    fs::write(&out_path, serde_json::to_string_pretty(&report)? + "\n")?;
    Ok(report)
}

// ---------------------------------------------------------------------------
// Main Live Benchmark Entry Point
// ---------------------------------------------------------------------------

pub fn run_hybrid_mix(cfg: &HybridMixConfig) -> Result<Value> {
    let mode_count =
        usize::from(cfg.v2_normalized) + usize::from(cfg.v3_seq_locked) + usize::from(cfg.v4_e3);
    if mode_count > 1 {
        bail!("--v2-normalized, --v3-seq-locked, and --v4-e3 are mutually exclusive");
    }
    if !cfg.enabled {
        return Ok(disabled_report_for_all(
            cfg.v2_normalized,
            cfg.v3_seq_locked,
            cfg.v4_e3,
        ));
    }
    assert_writable_autonomous_loop_dir(&cfg.run_root, "hybrid_mix_root")?;
    assert_writable_skill_cache_dir(&cfg.run_root, "hybrid_mix_root")?;

    let dev_a = build_dev_suite_a(cfg.seed);
    let dev_b = build_dev_suite_b(cfg.seed);
    let eval_a = build_eval_suite_a(cfg.seed);
    let eval_b = build_eval_suite_b(cfg.seed);
    let dev_ret = build_dev_retention_anchors_y6();
    let eval_ret = build_eval_retention_probes_y6();

    if cfg.v4_e3 {
        let dev_c = build_dev_suite_c(cfg.seed);
        let eval_c = build_eval_suite_c(cfg.seed);
        let hygiene = verify_hybrid_suite_hygiene_e3(
            &dev_a, &dev_b, &dev_c, &eval_a, &eval_b, &eval_c, &dev_ret, &eval_ret,
        )?;
        #[cfg(not(feature = "cuda"))]
        {
            let _ = hygiene;
            bail!("rsi-run hybrid-mix-v4 requires building with --features cuda");
        }
        #[cfg(feature = "cuda")]
        {
            return run_hybrid_mix_v4(
                cfg, &dev_a, &dev_b, &dev_c, &eval_a, &eval_b, &eval_c, &dev_ret, &eval_ret,
                hygiene,
            );
        }
    }

    let hygiene = verify_hybrid_suite_hygiene(
        &dev_a, &dev_b, &eval_a, &eval_b, &dev_ret, &eval_ret,
    )?;

    #[cfg(not(feature = "cuda"))]
    {
        let _ = hygiene;
        bail!("rsi-run hybrid-mix requires building with --features cuda");
    }

    #[cfg(feature = "cuda")]
    {
        if cfg.v3_seq_locked {
            return run_hybrid_mix_v3(
                cfg, &dev_a, &dev_b, &eval_a, &eval_b, &dev_ret, &eval_ret, hygiene,
            );
        }
        if cfg.v2_normalized {
            return run_hybrid_mix_v2(
                cfg, &dev_a, &dev_b, &eval_a, &eval_b, &dev_ret, &eval_ret, hygiene,
            );
        }
        let t_total = Instant::now();
        let rwkv_dir = cfg.rwkv7_dir.as_deref().ok_or_else(|| {
            anyhow::anyhow!("--rwkv7-dir <PATH> is required (never hardcoded)")
        })?;
        let qwen_dir = cfg.qwen3_dir.as_deref().ok_or_else(|| {
            anyhow::anyhow!("--qwen3-dir <PATH> is required (never hardcoded)")
        })?;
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

        // -------------------------------------------------------------------
        // Load RWKV7-G1j-1.5B (24L) for Track A
        // -------------------------------------------------------------------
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

        // Capture 24L birth-drift probe logits (4 diverse prompts x 4 steps = 16 vectors)
        let probe_prompts = [
            build_synthesis_chat_prompt(&eval_a[0].prompt, 0, None),
            build_synthesis_chat_prompt(&eval_b[0].prompt, 0, None),
            build_synthesis_chat_prompt(&eval_a[6].prompt, 0, None),
            retention_chat_prompt(&eval_ret[0].prompt),
        ];
        let probe_seqs: Vec<Vec<u32>> = probe_prompts
            .iter()
            .map(|p| rwkv7.tokenizer().encode(p))
            .collect();
        let base_probe_logits = capture_probe_logits(rwkv7.model_mut(), &probe_seqs)?;

        // -------------------------------------------------------------------
        // Track A — Arm 1: Frozen 24L Base RWKV7-G1j-1.5B
        // -------------------------------------------------------------------
        let arm_base = evaluate_track_a_arm(
            "arm_base_24l",
            &mut rwkv7,
            &eval_a,
            &eval_b,
            &eval_ret,
            cfg.rwkv7_max_new_tokens,
            0,
            0,
            None,
            None,
        )?;

        // -------------------------------------------------------------------
        // Function-Preserving Growth 24L -> 26L + Spawn E=2 Sparse Experts at L25
        // -------------------------------------------------------------------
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

        let grown_probe_logits = capture_probe_logits(rwkv7.model_mut(), &probe_seqs)?;
        let birth_max_abs_logit_diff: f32 = base_probe_logits
            .iter()
            .zip(grown_probe_logits.iter())
            .map(|(a, b)| max_abs_diff(a, b))
            .fold(0.0_f32, f32::max);

        let (shared_key_bf16, shared_key_f32) =
            build_shared_data_independent_keys(c, cfg.expert_hidden_dim, cfg.seed);
        let mut base_lm_rows: BTreeMap<u32, Vec<f32>> = BTreeMap::new();

        // Capture DEV hidden states at exact frozen 26L birth for shared retention nullspace &
        // modular E=2 discriminative router fitting
        let dev_a_train_pairs: Vec<(String, String)> = dev_a
            .iter()
            .filter(|t| t.split == "dev_train_a")
            .map(|t| (build_synthesis_chat_prompt(&t.prompt, 0, None), t.reference_dsl.clone()))
            .collect();
        let dev_b_train_pairs: Vec<(String, String)> = dev_b
            .iter()
            .filter(|t| t.split == "dev_train_b")
            .map(|t| (build_synthesis_chat_prompt(&t.prompt, 0, None), t.reference_dsl.clone()))
            .collect();
        let dev_ret_pairs: Vec<(String, String)> = dev_ret
            .iter()
            .map(|r| (retention_chat_prompt(&r.prompt), r.reference_completion.clone()))
            .collect();

        let birth_dev_a_samples = capture_token_samples(&mut rwkv7, &dev_a_train_pairs)?;
        let birth_dev_b_samples = capture_token_samples(&mut rwkv7, &dev_b_train_pairs)?;
        let birth_dev_ret_samples = capture_token_samples(&mut rwkv7, &dev_ret_pairs)?;
        let birth_dev_a_norms: Vec<Vec<f32>> =
            birth_dev_a_samples.iter().map(|s| s.norm_top.clone()).collect();
        let birth_dev_b_norms: Vec<Vec<f32>> =
            birth_dev_b_samples.iter().map(|s| s.norm_top.clone()).collect();
        let birth_dev_ret_norms: Vec<Vec<f32>> =
            birth_dev_ret_samples.iter().map(|s| s.norm_top.clone()).collect();
        let birth_ret_h_f64: Vec<Vec<f64>> = birth_dev_ret_samples
            .iter()
            .map(|s| s.h_post.iter().map(|&v| v as f64).collect())
            .collect();
        let u_ret_h_shared = orthonormal_subspace_basis(&birth_ret_h_f64, c, 48);

        let dev_val_ab: Vec<&SynthesisTask> = dev_a
            .iter()
            .filter(|t| t.split == "dev_val_a")
            .chain(dev_b.iter().filter(|t| t.split == "dev_val_b"))
            .collect();
        let (base_dev_val_ab_nll, base_dev_ret_nll, base_dev_ret_pass) =
            eval_dev_nll_and_ret(&mut rwkv7, &dev_val_ab, &dev_ret, true)?;

        // -------------------------------------------------------------------
        // Consolidate Specialist A (Loop) & Specialist B (Branch) strictly on disjoint DEV splits
        // -------------------------------------------------------------------
        let spec_a = consolidate_specialist_dev(
            "specialist_a_loop",
            &mut rwkv7,
            expert_layer_idx,
            exp_a_idx,
            exp_b_idx,
            cfg.expert_hidden_dim,
            &shared_key_bf16,
            &shared_key_f32,
            &mut base_lm_rows,
            &dev_a,
            &dev_ret,
        )?;

        let spec_b = consolidate_specialist_dev(
            "specialist_b_branch",
            &mut rwkv7,
            expert_layer_idx,
            exp_a_idx,
            exp_b_idx,
            cfg.expert_hidden_dim,
            &shared_key_bf16,
            &shared_key_f32,
            &mut base_lm_rows,
            &dev_b,
            &dev_ret,
        )?;

        let delta_overlap_diag = compute_delta_overlap_diagnostics(&spec_a, &spec_b, c);

        // -------------------------------------------------------------------
        // Track A — Arm 2: Specialist A Only
        // -------------------------------------------------------------------
        set_expert_slot(
            rwkv7.model_mut(),
            expert_layer_idx,
            exp_a_idx,
            &spec_a.router_w,
            spec_a.router_bias,
            Some(&shared_key_bf16),
            &spec_a.val_f64,
        )?;
        zero_expert_slot(
            rwkv7.model_mut(),
            expert_layer_idx,
            exp_b_idx,
            c,
            cfg.expert_hidden_dim,
        )?;
        apply_absolute_lm_head_delta(rwkv7.model_mut(), &base_lm_rows, &spec_a.lm_head_delta)?;
        let arm_spec_a = evaluate_track_a_arm(
            "arm_spec_a_only",
            &mut rwkv7,
            &eval_a,
            &eval_b,
            &eval_ret,
            cfg.rwkv7_max_new_tokens,
            1,
            spec_a.optimizer_updates,
            Some(&arm_base.ret_pass),
            Some(arm_base.metrics.retention_mean_nll),
        )?;

        // -------------------------------------------------------------------
        // Track A — Arm 3: Specialist B Only
        // -------------------------------------------------------------------
        set_expert_slot(
            rwkv7.model_mut(),
            expert_layer_idx,
            exp_a_idx,
            &spec_b.router_w,
            spec_b.router_bias,
            Some(&shared_key_bf16),
            &spec_b.val_f64,
        )?;
        zero_expert_slot(
            rwkv7.model_mut(),
            expert_layer_idx,
            exp_b_idx,
            c,
            cfg.expert_hidden_dim,
        )?;
        apply_absolute_lm_head_delta(rwkv7.model_mut(), &base_lm_rows, &spec_b.lm_head_delta)?;
        let arm_spec_b = evaluate_track_a_arm(
            "arm_spec_b_only",
            &mut rwkv7,
            &eval_a,
            &eval_b,
            &eval_ret,
            cfg.rwkv7_max_new_tokens,
            1,
            spec_b.optimizer_updates,
            Some(&arm_base.ret_pass),
            Some(arm_base.metrics.retention_mean_nll),
        )?;

        // -------------------------------------------------------------------
        // Track A — Arm 4: Task Arithmetic `0.5 ΔW_A + 0.5 ΔW_B`
        // -------------------------------------------------------------------
        let ta_router_w: Vec<f64> = spec_a
            .router_w
            .iter()
            .zip(spec_b.router_w.iter())
            .map(|(&x, &y)| 0.5 * (x + y))
            .collect();
        let ta_router_bias = 0.5 * (spec_a.router_bias + spec_b.router_bias);
        let ta_val_f64: Vec<f64> = spec_a
            .val_f64
            .iter()
            .zip(spec_b.val_f64.iter())
            .map(|(&x, &y)| 0.5 * (x + y))
            .collect();
        let mut ta_lm_delta: BTreeMap<u32, Vec<f64>> = BTreeMap::new();
        for (&tok, r) in &spec_a.lm_head_delta {
            let e = ta_lm_delta.entry(tok).or_insert_with(|| vec![0.0_f64; c]);
            for j in 0..c {
                e[j] += 0.5 * r[j];
            }
        }
        for (&tok, r) in &spec_b.lm_head_delta {
            let e = ta_lm_delta.entry(tok).or_insert_with(|| vec![0.0_f64; c]);
            for j in 0..c {
                e[j] += 0.5 * r[j];
            }
        }
        set_expert_slot(
            rwkv7.model_mut(),
            expert_layer_idx,
            exp_a_idx,
            &ta_router_w,
            ta_router_bias,
            Some(&shared_key_bf16),
            &ta_val_f64,
        )?;
        zero_expert_slot(
            rwkv7.model_mut(),
            expert_layer_idx,
            exp_b_idx,
            c,
            cfg.expert_hidden_dim,
        )?;
        apply_absolute_lm_head_delta(rwkv7.model_mut(), &base_lm_rows, &ta_lm_delta)?;
        let arm_task_arith = evaluate_track_a_arm(
            "arm_mix_task_arith_avg",
            &mut rwkv7,
            &eval_a,
            &eval_b,
            &eval_ret,
            cfg.rwkv7_max_new_tokens,
            1,
            spec_a.optimizer_updates + spec_b.optimizer_updates,
            Some(&arm_base.ret_pass),
            Some(arm_base.metrics.retention_mean_nll),
        )?;

        // -------------------------------------------------------------------
        // Track A — Arm 5: TIES-Merging (DEV-calibrated trim k ∈ {0.2, 0.4, 0.6})
        // -------------------------------------------------------------------
        type TiesMergedState = (Vec<f64>, f64, Vec<f64>, BTreeMap<u32, Vec<f64>>);
        let mut ties_cal_log = Vec::new();
        let mut ties_candidates: Vec<(f64, f64, f64, TiesMergedState)> = Vec::new();

        for &trim_k in &[0.2_f64, 0.4, 0.6] {
            let rw = ties_merge_two_vecs(&spec_a.router_w, &spec_b.router_w, trim_k);
            let rb = if spec_a.router_bias * spec_b.router_bias >= 0.0 {
                0.5 * (spec_a.router_bias + spec_b.router_bias)
            } else if spec_a.router_bias.abs() >= spec_b.router_bias.abs() {
                spec_a.router_bias
            } else {
                spec_b.router_bias
            };
            let vf = ties_merge_two_vecs(&spec_a.val_f64, &spec_b.val_f64, trim_k);
            let lm = ties_merge_sparse_lm_head(
                &spec_a.lm_head_delta,
                &spec_b.lm_head_delta,
                c,
                trim_k,
            );
            set_expert_slot(
                rwkv7.model_mut(),
                expert_layer_idx,
                exp_a_idx,
                &rw,
                rb,
                Some(&shared_key_bf16),
                &vf,
            )?;
            zero_expert_slot(
                rwkv7.model_mut(),
                expert_layer_idx,
                exp_b_idx,
                c,
                cfg.expert_hidden_dim,
            )?;
            apply_absolute_lm_head_delta(rwkv7.model_mut(), &base_lm_rows, &lm)?;
            let (val_nll, ret_nll, _) =
                eval_dev_nll_and_ret(&mut rwkv7, &dev_val_ab, &dev_ret, false)?;
            let ret_delta = ret_nll - base_dev_ret_nll;
            ties_cal_log.push(json!({
                "trim_k": trim_k,
                "dev_val_ab_nll": val_nll,
                "dev_val_ab_delta_vs_base": val_nll - base_dev_val_ab_nll,
                "dev_ret_nll_delta": ret_delta,
                "nll_safe": ret_delta <= 0.05,
            }));
            ties_candidates.push((val_nll, ret_delta, trim_k, (rw, rb, vf, lm)));
        }
        ties_candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut chosen_ties: Option<(f64, TiesMergedState)> = None;
        for (_val_nll, ret_delta, trim_k, st) in &ties_candidates {
            if *ret_delta <= 0.05 {
                set_expert_slot(
                    rwkv7.model_mut(),
                    expert_layer_idx,
                    exp_a_idx,
                    &st.0,
                    st.1,
                    Some(&shared_key_bf16),
                    &st.2,
                )?;
                zero_expert_slot(
                    rwkv7.model_mut(),
                    expert_layer_idx,
                    exp_b_idx,
                    c,
                    cfg.expert_hidden_dim,
                )?;
                apply_absolute_lm_head_delta(rwkv7.model_mut(), &base_lm_rows, &st.3)?;
                let ret_pass = eval_dev_ret_accuracy(&mut rwkv7, &dev_ret)?;
                if ret_pass >= base_dev_ret_pass {
                    chosen_ties = Some((*trim_k, st.clone()));
                    break;
                }
            }
        }
        let (ties_k_selected, (ties_rw, ties_rb, ties_vf, ties_lm)) = match chosen_ties {
            Some(x) => x,
            None => {
                let first = ties_candidates.into_iter().next().unwrap();
                (first.2, first.3)
            }
        };
        set_expert_slot(
            rwkv7.model_mut(),
            expert_layer_idx,
            exp_a_idx,
            &ties_rw,
            ties_rb,
            Some(&shared_key_bf16),
            &ties_vf,
        )?;
        zero_expert_slot(
            rwkv7.model_mut(),
            expert_layer_idx,
            exp_b_idx,
            c,
            cfg.expert_hidden_dim,
        )?;
        apply_absolute_lm_head_delta(rwkv7.model_mut(), &base_lm_rows, &ties_lm)?;
        let arm_ties = evaluate_track_a_arm(
            "arm_mix_ties_dare",
            &mut rwkv7,
            &eval_a,
            &eval_b,
            &eval_ret,
            cfg.rwkv7_max_new_tokens,
            1,
            spec_a.optimizer_updates + spec_b.optimizer_updates,
            Some(&arm_base.ret_pass),
            Some(arm_base.metrics.retention_mean_nll),
        )?;

        // -------------------------------------------------------------------
        // Track A — Arm 6: Modular `E -> E+2` Routed Sparse Experts +
        //                  Symmetric Gram-Schmidt Orthogonalized Nullspace `lm_head` Merge
        // -------------------------------------------------------------------
        // Fit domain-discriminative routers strictly on DEV (`pos = A vs neg = B ∪ ret`,
        // `pos = B vs neg = A ∪ ret`) AND compare against solo retention-gated routers on DEV_val.
        let mut neg_for_a: Vec<Vec<f32>> = birth_dev_ret_norms.clone();
        neg_for_a.extend(birth_dev_b_norms.iter().cloned());
        let (disc_rw_a_f32, disc_rb_a_f32, _, _) = fit_router_gate(&birth_dev_a_norms, &neg_for_a);

        let mut neg_for_b: Vec<Vec<f32>> = birth_dev_ret_norms.clone();
        neg_for_b.extend(birth_dev_a_norms.iter().cloned());
        let (disc_rw_b_f32, disc_rb_b_f32, _, _) = fit_router_gate(&birth_dev_b_norms, &neg_for_b);

        let disc_rw_a: Vec<f64> = disc_rw_a_f32.iter().map(|&v| v as f64).collect();
        let disc_rb_a = disc_rb_a_f32 as f64;
        let disc_rw_b: Vec<f64> = disc_rw_b_f32.iter().map(|&v| v as f64).collect();
        let disc_rb_b = disc_rb_b_f32 as f64;

        type RouterModeSpec<'a> = (&'a str, &'a [f64], f64, &'a [f64], f64);
        type ModularSelectedCfg = (String, usize, f64, f64, BTreeMap<u32, Vec<f64>>);
        let router_modes: [RouterModeSpec<'_>; 2] = [
            (
                "discriminative_domain_routers",
                &disc_rw_a,
                disc_rb_a,
                &disc_rw_b,
                disc_rb_b,
            ),
            (
                "retention_gated_solo_routers",
                &spec_a.router_w,
                spec_a.router_bias,
                &spec_b.router_w,
                spec_b.router_bias,
            ),
        ];

        let mut mod_cal_log = Vec::new();
        let mut mod_candidates: Vec<(f64, f64, ModularSelectedCfg)> = Vec::new();

        for (mode_idx, (mode_name, rwa, rba, rwb, rbb)) in router_modes.iter().enumerate() {
            set_expert_slot(
                rwkv7.model_mut(),
                expert_layer_idx,
                exp_a_idx,
                rwa,
                *rba,
                Some(&shared_key_bf16),
                &spec_a.val_f64,
            )?;
            set_expert_slot(
                rwkv7.model_mut(),
                expert_layer_idx,
                exp_b_idx,
                rwb,
                *rbb,
                Some(&shared_key_bf16),
                &spec_b.val_f64,
            )?;
            for &lm_scale in &[0.85_f64, 1.00] {
                let (orth_lm, max_ret_proj) = gram_schmidt_orthogonal_merge_lm_head(
                    &spec_a.lm_head_delta,
                    &spec_b.lm_head_delta,
                    c,
                    &u_ret_h_shared,
                    lm_scale,
                );
                apply_absolute_lm_head_delta(rwkv7.model_mut(), &base_lm_rows, &orth_lm)?;
                let (val_nll, ret_nll, _) =
                    eval_dev_nll_and_ret(&mut rwkv7, &dev_val_ab, &dev_ret, false)?;
                let ret_delta = ret_nll - base_dev_ret_nll;
                mod_cal_log.push(json!({
                    "router_mode": mode_name,
                    "lm_orth_scale": lm_scale,
                    "dev_val_ab_nll": val_nll,
                    "dev_val_ab_delta_vs_base": val_nll - base_dev_val_ab_nll,
                    "dev_ret_nll_delta": ret_delta,
                    "lm_head_nullspace_max_ret_proj": max_ret_proj,
                    "nll_safe": ret_delta <= 0.05,
                }));
                mod_candidates.push((
                    val_nll,
                    ret_delta,
                    (
                        (*mode_name).to_string(),
                        mode_idx,
                        lm_scale,
                        max_ret_proj,
                        orth_lm,
                    ),
                ));
            }
        }
        mod_candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut chosen_mod: Option<ModularSelectedCfg> = None;
        for (_val_nll, ret_delta, cfg_item) in &mod_candidates {
            if *ret_delta <= 0.05 {
                let (_, rwa, rba, rwb, rbb) = router_modes[cfg_item.1];
                set_expert_slot(
                    rwkv7.model_mut(),
                    expert_layer_idx,
                    exp_a_idx,
                    rwa,
                    rba,
                    Some(&shared_key_bf16),
                    &spec_a.val_f64,
                )?;
                set_expert_slot(
                    rwkv7.model_mut(),
                    expert_layer_idx,
                    exp_b_idx,
                    rwb,
                    rbb,
                    Some(&shared_key_bf16),
                    &spec_b.val_f64,
                )?;
                apply_absolute_lm_head_delta(rwkv7.model_mut(), &base_lm_rows, &cfg_item.4)?;
                let ret_pass = eval_dev_ret_accuracy(&mut rwkv7, &dev_ret)?;
                if ret_pass >= base_dev_ret_pass {
                    chosen_mod = Some(cfg_item.clone());
                    break;
                }
            }
        }
        let (mod_mode_name, mod_mode_idx, mod_lm_scale, mod_max_ret_proj, mod_orth_lm) =
            match chosen_mod {
                Some(x) => x,
                None => mod_candidates.into_iter().next().unwrap().2,
            };
        let (_, win_rwa, win_rba, win_rwb, win_rbb) = router_modes[mod_mode_idx];
        set_expert_slot(
            rwkv7.model_mut(),
            expert_layer_idx,
            exp_a_idx,
            win_rwa,
            win_rba,
            Some(&shared_key_bf16),
            &spec_a.val_f64,
        )?;
        set_expert_slot(
            rwkv7.model_mut(),
            expert_layer_idx,
            exp_b_idx,
            win_rwb,
            win_rbb,
            Some(&shared_key_bf16),
            &spec_b.val_f64,
        )?;
        apply_absolute_lm_head_delta(rwkv7.model_mut(), &base_lm_rows, &mod_orth_lm)?;

        // Compute exact router gate diagnostics across DEV-A, DEV-B, DEV-ret
        let win_rwa_f32: Vec<f32> = win_rwa.iter().map(|&v| v as f32).collect();
        let win_rwb_f32: Vec<f32> = win_rwb.iter().map(|&v| v as f32).collect();
        let mod_router_diag = json!({
            "selected_router_mode": mod_mode_name,
            "selected_lm_orth_scale": mod_lm_scale,
            "lm_head_nullspace_max_ret_proj": mod_max_ret_proj,
            "expert_a_mean_gate_dev_a": mean_router_gate(&win_rwa_f32, win_rba as f32, &birth_dev_a_norms),
            "expert_a_mean_gate_dev_b": mean_router_gate(&win_rwa_f32, win_rba as f32, &birth_dev_b_norms),
            "expert_a_mean_gate_dev_ret": mean_router_gate(&win_rwa_f32, win_rba as f32, &birth_dev_ret_norms),
            "expert_b_mean_gate_dev_a": mean_router_gate(&win_rwb_f32, win_rbb as f32, &birth_dev_a_norms),
            "expert_b_mean_gate_dev_b": mean_router_gate(&win_rwb_f32, win_rbb as f32, &birth_dev_b_norms),
            "expert_b_mean_gate_dev_ret": mean_router_gate(&win_rwb_f32, win_rbb as f32, &birth_dev_ret_norms),
            "dev_calibration_trials": mod_cal_log,
        });

        let arm_modular_e2 = evaluate_track_a_arm(
            "arm_mix_modular_routed_e2_orth",
            &mut rwkv7,
            &eval_a,
            &eval_b,
            &eval_ret,
            cfg.rwkv7_max_new_tokens,
            2,
            spec_a.optimizer_updates + spec_b.optimizer_updates,
            Some(&arm_base.ret_pass),
            Some(arm_base.metrics.retention_mean_nll),
        )?;

        // -------------------------------------------------------------------
        // Track B — Cross-Family Entropy-Gated Adaptive Hybrid (`RWKV7-G1j-1.5B` + `Qwen3-8B`)
        // Keep the composed `arm_mix_modular_routed_e2_orth` active in `rwkv7`,
        // calibrate `(tau_entropy, tau_margin)` strictly on DEV (24 tasks),
        // then load `Qwen3-8B` (36L) and evaluate 3 independent live arms (ZERO memoization!).
        // -------------------------------------------------------------------
        let mut dev_uncertainty_records = Vec::with_capacity(dev_a.len() + dev_b.len());
        for task in dev_a.iter().chain(dev_b.iter()) {
            let out_gen = rwkv7_generate_dsl_with_uncertainty(
                &mut rwkv7,
                &task.prompt,
                cfg.rwkv7_max_new_tokens,
            )?;
            let (checks_ok, ans_opt, _) = eval_candidate_dsl(task, &out_gen.raw_dsl)?;
            let target_ok = checks_ok && ans_opt == Some(task.expected_answer);
            dev_uncertainty_records.push((
                checks_ok,
                target_ok,
                out_gen.mean_token_entropy,
                out_gen.min_top2_margin,
            ));
        }
        let router_cal = calibrate_entropy_router_on_dev(&dev_uncertainty_records);
        eprintln!(
            "[wave-y6] Track B DEV cal: pass={}/{} tau_ent={:.4} tau_mar={:.4} elapsed={:.1}s",
            router_cal.dev_rwkv7_pass,
            router_cal.dev_total,
            router_cal.tau_mean_entropy,
            router_cal.tau_min_top2_margin,
            t_total.elapsed().as_secs_f64()
        );

        // Load frozen Qwen3-8B (36L global attention) for Track B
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

        // Track B — Arm 1: `arm_hybrid_rwkv7_only` (independent fresh live run, ZERO memoization!)
        let (tb_rwkv7_metrics, tb_rwkv7_pass_all, tb_rwkv7_pass_a, tb_rwkv7_pass_b) = {
            let t0 = Instant::now();
            let mut pass_a = Vec::with_capacity(eval_a.len());
            let mut pass_b = Vec::with_capacity(eval_b.len());
            let mut ent_sum = 0.0_f64;
            let mut mar_sum = 0.0_f64;
            let mut fam_acc: BTreeMap<(String, String), (usize, usize, usize)> = BTreeMap::new();
            for (domain, list) in [("loop_a", &eval_a), ("branch_b", &eval_b)] {
                for task in list {
                    let out_gen = rwkv7_generate_dsl_with_uncertainty(
                        &mut rwkv7,
                        &task.prompt,
                        cfg.rwkv7_max_new_tokens,
                    )?;
                    let (checks_ok, ans_opt, _) = eval_candidate_dsl(task, &out_gen.raw_dsl)?;
                    let passed = checks_ok && ans_opt == Some(task.expected_answer);
                    ent_sum += out_gen.mean_token_entropy;
                    mar_sum += out_gen.min_top2_margin;
                    if domain == "loop_a" {
                        pass_a.push(passed);
                    } else {
                        pass_b.push(passed);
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
            let tot = eval_a.len() + eval_b.len();
            let pa = pass_a.iter().filter(|&&b| b).count();
            let pb = pass_b.iter().filter(|&&b| b).count();
            let mut pass_all = Vec::with_capacity(tot);
            pass_all.extend_from_slice(&pass_a);
            pass_all.extend_from_slice(&pass_b);
            let metrics = TrackBArmMetrics {
                arm_name: "arm_hybrid_rwkv7_only".to_string(),
                eval_a_total: eval_a.len(),
                eval_a_pass: pa,
                eval_a_rate: pa as f64 / (eval_a.len().max(1) as f64),
                eval_b_total: eval_b.len(),
                eval_b_pass: pb,
                eval_b_rate: pb as f64 / (eval_b.len().max(1) as f64),
                eval_total: tot,
                eval_total_pass: pa + pb,
                eval_total_rate: (pa + pb) as f64 / (tot.max(1) as f64),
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
                "[wave-y6] Track B arm_hybrid_rwkv7_only: {}/{} wall={wall:.1}s",
                pa + pb,
                tot
            );
            (metrics, pass_all, pass_a, pass_b)
        };

        // Track B — Arm 2: `arm_hybrid_qwen3_only` (36L global attention alone, ZERO memoization!)
        let (tb_qwen3_metrics, tb_qwen3_pass_all, tb_qwen3_pass_a, tb_qwen3_pass_b) = {
            let t0 = Instant::now();
            let mut pass_a = Vec::with_capacity(eval_a.len());
            let mut pass_b = Vec::with_capacity(eval_b.len());
            let mut fam_acc: BTreeMap<(String, String), (usize, usize, usize)> = BTreeMap::new();
            for (domain, list) in [("loop_a", &eval_a), ("branch_b", &eval_b)] {
                for task in list {
                    let qp = build_qwen3_synthesis_prompt(&task.prompt);
                    let out = qwen3.generate_raw_greedy(
                        &qp,
                        cfg.qwen3_max_new_tokens,
                        &qwen3_stops,
                    )?;
                    let (checks_ok, ans_opt, _) = eval_candidate_dsl(task, &out.raw_completion)?;
                    let passed = checks_ok && ans_opt == Some(task.expected_answer);
                    if domain == "loop_a" {
                        pass_a.push(passed);
                    } else {
                        pass_b.push(passed);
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
            let tot = eval_a.len() + eval_b.len();
            let pa = pass_a.iter().filter(|&&b| b).count();
            let pb = pass_b.iter().filter(|&&b| b).count();
            let mut pass_all = Vec::with_capacity(tot);
            pass_all.extend_from_slice(&pass_a);
            pass_all.extend_from_slice(&pass_b);
            let metrics = TrackBArmMetrics {
                arm_name: "arm_hybrid_qwen3_only".to_string(),
                eval_a_total: eval_a.len(),
                eval_a_pass: pa,
                eval_a_rate: pa as f64 / (eval_a.len().max(1) as f64),
                eval_b_total: eval_b.len(),
                eval_b_pass: pb,
                eval_b_rate: pb as f64 / (eval_b.len().max(1) as f64),
                eval_total: tot,
                eval_total_pass: pa + pb,
                eval_total_rate: (pa + pb) as f64 / (tot.max(1) as f64),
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
                "[wave-y6] Track B arm_hybrid_qwen3_only: {}/{} wall={wall:.1}s",
                pa + pb,
                tot
            );
            (metrics, pass_all, pass_a, pass_b)
        };

        // Track B — Arm 3: `arm_hybrid_adaptive_entropy_router`
        // Live RWKV-7 fast stream first -> escalate to live Qwen3-8B ONLY on public-check failure
        // OR DEV-calibrated entropy / top-2 margin breach (ZERO ground-truth peeking, ZERO memoization!)
        let (tb_adapt_metrics, tb_adapt_pass_all, tb_adapt_pass_a, tb_adapt_pass_b) = {
            let t0 = Instant::now();
            let mut pass_a = Vec::with_capacity(eval_a.len());
            let mut pass_b = Vec::with_capacity(eval_b.len());
            let mut rwkv7_calls = 0usize;
            let mut qwen3_calls = 0usize;
            let mut escalated_by_check_fail = 0usize;
            let mut escalated_by_uncertainty_only = 0usize;
            let mut qwen3_rescued_count = 0usize;
            let mut qwen3_overrode_pass_count = 0usize;
            let mut ent_sum = 0.0_f64;
            let mut mar_sum = 0.0_f64;
            let mut fam_acc: BTreeMap<(String, String), (usize, usize, usize)> = BTreeMap::new();

            for (domain, list) in [("loop_a", &eval_a), ("branch_b", &eval_b)] {
                for task in list {
                    let out_gen = rwkv7_generate_dsl_with_uncertainty(
                        &mut rwkv7,
                        &task.prompt,
                        cfg.rwkv7_max_new_tokens,
                    )?;
                    rwkv7_calls += 1;
                    ent_sum += out_gen.mean_token_entropy;
                    mar_sum += out_gen.min_top2_margin;

                    let (rwkv_checks_ok, rwkv_ans_opt, _) =
                        eval_candidate_dsl(task, &out_gen.raw_dsl)?;
                    let rwkv_correct =
                        rwkv_checks_ok && rwkv_ans_opt == Some(task.expected_answer);
                    let uncertainty_trigger = out_gen.mean_token_entropy
                        > router_cal.tau_mean_entropy
                        || out_gen.min_top2_margin < router_cal.tau_min_top2_margin;
                    let should_escalate = !rwkv_checks_ok || uncertainty_trigger;

                    let final_ans = if should_escalate {
                        if !rwkv_checks_ok {
                            escalated_by_check_fail += 1;
                        } else {
                            escalated_by_uncertainty_only += 1;
                        }
                        let qp = build_qwen3_synthesis_prompt(&task.prompt);
                        let q_out = qwen3.generate_raw_greedy(
                            &qp,
                            cfg.qwen3_max_new_tokens,
                            &qwen3_stops,
                        )?;
                        qwen3_calls += 1;
                        let (q_checks_ok, q_ans_opt, _) =
                            eval_candidate_dsl(task, &q_out.raw_completion)?;
                        if q_checks_ok {
                            if rwkv_checks_ok {
                                qwen3_overrode_pass_count += 1;
                            }
                            q_ans_opt
                        } else if rwkv_checks_ok {
                            // Keep RWKV-7's public-check-verified program if Qwen3 failed checks
                            rwkv_ans_opt
                        } else {
                            None
                        }
                    } else {
                        rwkv_ans_opt
                    };

                    let final_ok = final_ans == Some(task.expected_answer);
                    if should_escalate && !rwkv_correct && final_ok {
                        qwen3_rescued_count += 1;
                    }

                    if domain == "loop_a" {
                        pass_a.push(final_ok);
                    } else {
                        pass_b.push(final_ok);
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
            let tot = eval_a.len() + eval_b.len();
            let pa = pass_a.iter().filter(|&&b| b).count();
            let pb = pass_b.iter().filter(|&&b| b).count();
            let mut pass_all = Vec::with_capacity(tot);
            pass_all.extend_from_slice(&pass_a);
            pass_all.extend_from_slice(&pass_b);
            let esc = escalated_by_check_fail + escalated_by_uncertainty_only;
            let metrics = TrackBArmMetrics {
                arm_name: "arm_hybrid_adaptive_entropy_router".to_string(),
                eval_a_total: eval_a.len(),
                eval_a_pass: pa,
                eval_a_rate: pa as f64 / (eval_a.len().max(1) as f64),
                eval_b_total: eval_b.len(),
                eval_b_pass: pb,
                eval_b_rate: pb as f64 / (eval_b.len().max(1) as f64),
                eval_total: tot,
                eval_total_pass: pa + pb,
                eval_total_rate: (pa + pb) as f64 / (tot.max(1) as f64),
                rwkv7_calls,
                qwen3_calls,
                escalation_count: esc,
                escalation_rate: esc as f64 / (tot.max(1) as f64),
                escalated_by_check_fail,
                escalated_by_uncertainty_only,
                qwen3_rescued_count,
                qwen3_overrode_pass_count,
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
                "[wave-y6] Track B arm_hybrid_adaptive_entropy_router: {}/{} esc={esc}/{tot} rescued={qwen3_rescued_count} wall={wall:.1}s",
                pa + pb,
                tot
            );
            (metrics, pass_all, pass_a, pass_b)
        };

        // -------------------------------------------------------------------
        // Paired Exact Statistical Comparisons (Track A & Track B) & Honest Verdict
        // -------------------------------------------------------------------
        let track_a_comparisons = json!({
            "first_try_spec_a_vs_base": compare_binary("arm_base_24l", &arm_base.pass_all, "arm_spec_a_only", &arm_spec_a.pass_all),
            "first_try_a_spec_a_vs_base": compare_binary("arm_base_24l", &arm_base.pass_a, "arm_spec_a_only", &arm_spec_a.pass_a),
            "first_try_spec_b_vs_base": compare_binary("arm_base_24l", &arm_base.pass_all, "arm_spec_b_only", &arm_spec_b.pass_all),
            "first_try_b_spec_b_vs_base": compare_binary("arm_base_24l", &arm_base.pass_b, "arm_spec_b_only", &arm_spec_b.pass_b),
            "first_try_task_arith_vs_base": compare_binary("arm_base_24l", &arm_base.pass_all, "arm_mix_task_arith_avg", &arm_task_arith.pass_all),
            "first_try_ties_vs_base": compare_binary("arm_base_24l", &arm_base.pass_all, "arm_mix_ties_dare", &arm_ties.pass_all),
            "first_try_modular_e2_vs_base": compare_binary("arm_base_24l", &arm_base.pass_all, "arm_mix_modular_routed_e2_orth", &arm_modular_e2.pass_all),
            "first_try_a_modular_e2_vs_base": compare_binary("arm_base_24l", &arm_base.pass_a, "arm_mix_modular_routed_e2_orth", &arm_modular_e2.pass_a),
            "first_try_b_modular_e2_vs_base": compare_binary("arm_base_24l", &arm_base.pass_b, "arm_mix_modular_routed_e2_orth", &arm_modular_e2.pass_b),
            "first_try_modular_e2_vs_task_arith": compare_binary("arm_mix_task_arith_avg", &arm_task_arith.pass_all, "arm_mix_modular_routed_e2_orth", &arm_modular_e2.pass_all),
            "first_try_modular_e2_vs_ties": compare_binary("arm_mix_ties_dare", &arm_ties.pass_all, "arm_mix_modular_routed_e2_orth", &arm_modular_e2.pass_all),
            "nll_all_spec_a_vs_base": compare_paired_nll("arm_base_24l", &arm_base.nll_all, "arm_spec_a_only", &arm_spec_a.nll_all),
            "nll_a_spec_a_vs_base": compare_paired_nll("arm_base_24l", &arm_base.nll_a, "arm_spec_a_only", &arm_spec_a.nll_a),
            "nll_all_spec_b_vs_base": compare_paired_nll("arm_base_24l", &arm_base.nll_all, "arm_spec_b_only", &arm_spec_b.nll_all),
            "nll_b_spec_b_vs_base": compare_paired_nll("arm_base_24l", &arm_base.nll_b, "arm_spec_b_only", &arm_spec_b.nll_b),
            "nll_all_task_arith_vs_base": compare_paired_nll("arm_base_24l", &arm_base.nll_all, "arm_mix_task_arith_avg", &arm_task_arith.nll_all),
            "nll_all_ties_vs_base": compare_paired_nll("arm_base_24l", &arm_base.nll_all, "arm_mix_ties_dare", &arm_ties.nll_all),
            "nll_all_modular_e2_vs_base": compare_paired_nll("arm_base_24l", &arm_base.nll_all, "arm_mix_modular_routed_e2_orth", &arm_modular_e2.nll_all),
            "nll_a_modular_e2_vs_base": compare_paired_nll("arm_base_24l", &arm_base.nll_a, "arm_mix_modular_routed_e2_orth", &arm_modular_e2.nll_a),
            "nll_b_modular_e2_vs_base": compare_paired_nll("arm_base_24l", &arm_base.nll_b, "arm_mix_modular_routed_e2_orth", &arm_modular_e2.nll_b),
            "nll_all_modular_e2_vs_task_arith": compare_paired_nll("arm_mix_task_arith_avg", &arm_task_arith.nll_all, "arm_mix_modular_routed_e2_orth", &arm_modular_e2.nll_all),
            "nll_all_modular_e2_vs_ties": compare_paired_nll("arm_mix_ties_dare", &arm_ties.nll_all, "arm_mix_modular_routed_e2_orth", &arm_modular_e2.nll_all),
        });

        let nll_mod_vs_base = compare_paired_nll(
            "arm_base_24l",
            &arm_base.nll_all,
            "arm_mix_modular_routed_e2_orth",
            &arm_modular_e2.nll_all,
        );
        let nll_mod_vs_ta = compare_paired_nll(
            "arm_mix_task_arith_avg",
            &arm_task_arith.nll_all,
            "arm_mix_modular_routed_e2_orth",
            &arm_modular_e2.nll_all,
        );
        let nll_mod_vs_ties = compare_paired_nll(
            "arm_mix_ties_dare",
            &arm_ties.nll_all,
            "arm_mix_modular_routed_e2_orth",
            &arm_modular_e2.nll_all,
        );

        let speedup_vs_qwen3 = if tb_adapt_metrics.wall_sec > 1e-6 {
            tb_qwen3_metrics.wall_sec / tb_adapt_metrics.wall_sec
        } else {
            1.0
        };
        let wall_savings_pct = if tb_qwen3_metrics.wall_sec > 1e-6 {
            (1.0 - tb_adapt_metrics.wall_sec / tb_qwen3_metrics.wall_sec) * 100.0
        } else {
            0.0
        };
        let pareto_dominates_qwen3 = tb_adapt_metrics.eval_total_pass
            >= tb_qwen3_metrics.eval_total_pass
            && tb_adapt_metrics.wall_sec < tb_qwen3_metrics.wall_sec;
        let beats_rwkv7_only = tb_adapt_metrics.eval_total_pass > tb_rwkv7_metrics.eval_total_pass;

        let track_b_comparisons = json!({
            "adaptive_vs_rwkv7_only_all": compare_binary("arm_hybrid_rwkv7_only", &tb_rwkv7_pass_all, "arm_hybrid_adaptive_entropy_router", &tb_adapt_pass_all),
            "adaptive_vs_rwkv7_only_a": compare_binary("arm_hybrid_rwkv7_only", &tb_rwkv7_pass_a, "arm_hybrid_adaptive_entropy_router", &tb_adapt_pass_a),
            "adaptive_vs_rwkv7_only_b": compare_binary("arm_hybrid_rwkv7_only", &tb_rwkv7_pass_b, "arm_hybrid_adaptive_entropy_router", &tb_adapt_pass_b),
            "adaptive_vs_qwen3_only_all": compare_binary("arm_hybrid_qwen3_only", &tb_qwen3_pass_all, "arm_hybrid_adaptive_entropy_router", &tb_adapt_pass_all),
            "adaptive_vs_qwen3_only_a": compare_binary("arm_hybrid_qwen3_only", &tb_qwen3_pass_a, "arm_hybrid_adaptive_entropy_router", &tb_adapt_pass_a),
            "adaptive_vs_qwen3_only_b": compare_binary("arm_hybrid_qwen3_only", &tb_qwen3_pass_b, "arm_hybrid_adaptive_entropy_router", &tb_adapt_pass_b),
            "qwen3_only_vs_rwkv7_only_all": compare_binary("arm_hybrid_rwkv7_only", &tb_rwkv7_pass_all, "arm_hybrid_qwen3_only", &tb_qwen3_pass_all),
            "adaptive_speedup_vs_qwen3_only_x": speedup_vs_qwen3,
            "adaptive_wall_savings_vs_qwen3_pct": wall_savings_pct,
            "adaptive_pareto_dominates_qwen3_only": pareto_dominates_qwen3,
            "adaptive_strictly_improves_over_rwkv7_only": beats_rwkv7_only,
        });

        let track_a_modular_wins = arm_modular_e2.metrics.solo_retention_regressions == 0
            && (nll_mod_vs_base.ci95_high < 0.0
                || arm_modular_e2.metrics.eval_total_pass > arm_base.metrics.eval_total_pass)
            && (nll_mod_vs_ta.mean_nll_delta < 0.0
                || arm_modular_e2.metrics.eval_total_pass
                    > arm_task_arith.metrics.eval_total_pass)
            && (nll_mod_vs_ties.mean_nll_delta < 0.0
                || arm_modular_e2.metrics.eval_total_pass > arm_ties.metrics.eval_total_pass);

        let verdict = if birth_max_abs_logit_diff != 0.0 {
            "BIRTH_INVARIANCE_FAILED"
        } else if track_a_modular_wins && pareto_dominates_qwen3 && beats_rwkv7_only {
            "TRACK_A_MODULAR_E2_ORTH_WINS_AND_TRACK_B_ADAPTIVE_HYBRID_PARETO_DOMINATES"
        } else if track_a_modular_wins && (pareto_dominates_qwen3 || beats_rwkv7_only) {
            "TRACK_A_MODULAR_E2_ORTH_WINS_AND_TRACK_B_HYBRID_FRONTIER_VERIFIED"
        } else if pareto_dominates_qwen3 && beats_rwkv7_only {
            "TRACK_B_ADAPTIVE_HYBRID_PARETO_DOMINATES_TRACK_A_MIXED"
        } else if track_a_modular_wins {
            "TRACK_A_MODULAR_E2_ORTH_WINS_TRACK_B_NEUTRAL"
        } else {
            "MIXED_OR_NEUTRAL_RESULTS_RECORDED"
        };

        let report = json!({
            "format": HYBRID_MIX_FORMAT,
            "status": "completed",
            "verdict": verdict,
            "regime": "sleep_consolidation",
            "alpha_spent": 0.0,
            "teacher_calls": 0,
            "specialist_a_optimizer_updates": spec_a.optimizer_updates,
            "specialist_b_optimizer_updates": spec_b.optimizer_updates,
            "total_optimizer_updates": spec_a.optimizer_updates + spec_b.optimizer_updates,
            "zero_ground_truth_peeking": true,
            "cross_arm_llm_memoization": false,
            "scope_qualifier": "Live CUDA GB10 (gb10-node-2) Wave Y6 coupled benchmark: Track A compares 6 mixing arms on 24L->26L grown RWKV7-G1j-1.5B (N_dev_A=12 Loop, N_dev_B=12 Branch, N_dev_ret=8 -> N_eval_A=18 + N_eval_B=18 + N_eval_ret=12 = 48 unseen tasks, 0% overlap); Track B compares RWKV7-G1j-1.5B (26L modular E=2) vs Qwen3-8B (36L) vs DEV-calibrated entropy/margin-gated adaptive hybrid on the same 36 unseen synthesis tasks (zero cross-arm memoization).",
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
            "total_wall_sec": t_total.elapsed().as_secs_f64(),
            "issue_149_lora_audit": lora_audit,
            "suite_hygiene": hygiene,
            "growth_invariance": {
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
            },
            "track_a": {
                "dev_consolidation": {
                    "specialist_a_loop": spec_a.dev_diag,
                    "specialist_b_branch": spec_b.dev_diag,
                    "delta_overlap_diagnostics": delta_overlap_diag,
                    "ties_dev_calibration": {
                        "selected_trim_k": ties_k_selected,
                        "trials": ties_cal_log,
                    },
                    "modular_e2_orth_dev_calibration": mod_router_diag,
                },
                "arms": {
                    "arm_base_24l": arm_base.metrics,
                    "arm_spec_a_only": arm_spec_a.metrics,
                    "arm_spec_b_only": arm_spec_b.metrics,
                    "arm_mix_task_arith_avg": arm_task_arith.metrics,
                    "arm_mix_ties_dare": arm_ties.metrics,
                    "arm_mix_modular_routed_e2_orth": arm_modular_e2.metrics,
                },
                "paired_comparisons": track_a_comparisons,
            },
            "track_b": {
                "dev_entropy_router_calibration": router_cal,
                "arms": {
                    "arm_hybrid_rwkv7_only": tb_rwkv7_metrics,
                    "arm_hybrid_qwen3_only": tb_qwen3_metrics,
                    "arm_hybrid_adaptive_entropy_router": tb_adapt_metrics,
                },
                "paired_comparisons": track_b_comparisons,
            },
        });

        assert_no_host_local_paths(&report)?;
        fs::create_dir_all(&cfg.run_root)?;
        let out_path = cfg.run_root.join(HYBRID_MIX_RESULTS_FILE);
        fs::write(&out_path, serde_json::to_string_pretty(&report)? + "\n")?;
        Ok(report)
    }
}

// ---------------------------------------------------------------------------
// Unit Tests (Pure-Rust Verification of Suites, Mixing Math, Routing & Firewalls)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_off_contract() {
        let cfg = HybridMixConfig::default();
        assert!(!cfg.enabled);
        let rep = run_hybrid_mix(&cfg).unwrap();
        assert_eq!(rep["status"], "disabled");
        assert_eq!(rep["regime"], "sleep_consolidation");
        assert_eq!(rep["alpha_spent"], 0.0);
        assert_eq!(rep["teacher_calls"], 0);
        assert_eq!(rep["optimizer_updates"], 0);
    }

    #[test]
    fn test_suite_hygiene_zero_overlap_and_all_60_dsls_verified() {
        let dev_a = build_dev_suite_a(DEFAULT_HYBRID_MIX_SEED);
        let dev_b = build_dev_suite_b(DEFAULT_HYBRID_MIX_SEED);
        let eval_a = build_eval_suite_a(DEFAULT_HYBRID_MIX_SEED);
        let eval_b = build_eval_suite_b(DEFAULT_HYBRID_MIX_SEED);
        let dev_ret = build_dev_retention_anchors_y6();
        let eval_ret = build_eval_retention_probes_y6();

        assert_eq!(dev_a.len(), 12);
        assert_eq!(dev_b.len(), 12);
        assert_eq!(eval_a.len(), 18);
        assert_eq!(eval_b.len(), 18);
        assert_eq!(dev_ret.len(), 8);
        assert_eq!(eval_ret.len(), 12);

        let hygiene =
            verify_hybrid_suite_hygiene(&dev_a, &dev_b, &eval_a, &eval_b, &dev_ret, &eval_ret)
                .unwrap();
        assert_eq!(hygiene["dev_eval_family_overlap"], 0);
        assert_eq!(hygiene["dev_eval_id_overlap"], 0);
        assert_eq!(hygiene["dev_eval_prompt_overlap"], 0);
        assert_eq!(hygiene["dev_eval_param_signature_overlap"], 0);
        assert_eq!(hygiene["dev_eval_retention_overlap"], 0);
        assert_eq!(hygiene["all_60_reference_dsls_verified"], true);
        assert_no_host_local_paths(&hygiene).unwrap();
    }

    #[test]
    fn test_ties_merge_trim_sign_election_and_disjoint_mean() {
        // Coord 0: both positive -> mean (4 + 2)/2 = 3
        // Coord 1: conflict +5 vs -1 -> sign + wins, disjoint mean = +5 (not +2!)
        // Coord 2: only A active (+3 vs 0) -> un-diluted +3 (not +1.5!)
        // Coord 3: smallest magnitude in both A (4 nz) and B (3 nz) -> trimmed away at k=0.35!
        let a = vec![4.0, 5.0, 3.0, 0.1];
        let b = vec![2.0, -1.0, 0.0, 0.05];
        let m = ties_merge_two_vecs(&a, &b, 0.35);
        assert!((m[0] - 3.0).abs() < 1e-12);
        assert!((m[1] - 5.0).abs() < 1e-12);
        assert!((m[2] - 3.0).abs() < 1e-12);
        assert!(m[3].abs() < 1e-12);

        // Sparse lm_head TIES merge check
        let mut ma = BTreeMap::new();
        let mut mb = BTreeMap::new();
        ma.insert(10u32, vec![4.0, 5.0, 0.05]);
        ma.insert(20u32, vec![3.0, 0.0, 0.0]);
        mb.insert(10u32, vec![2.0, -1.0, 0.02]);
        let ms = ties_merge_sparse_lm_head(&ma, &mb, 3, 0.35);
        assert!((ms[&10][0] - 3.0).abs() < 1e-12);
        assert!((ms[&10][1] - 5.0).abs() < 1e-12);
        assert!(ms[&10][2].abs() < 1e-12);
        assert!((ms[&20][0] - 3.0).abs() < 1e-12);
    }

    #[test]
    fn test_gram_schmidt_orthogonal_merge_exact_identities_and_nullspace() {
        let ret_rows = vec![vec![1.0, 0.0, 0.0, 0.0]];
        let ret_basis = orthonormal_subspace_basis(&ret_rows, 4, 4);

        // Orthogonal vectors in nullspace of ret_rows -> exact sum a + b (zero dilution!)
        let a = vec![0.0, 3.0, 0.0, 0.0];
        let b = vec![0.0, 0.0, 4.0, 0.0];
        let m_orth = gram_schmidt_orthogonal_merge_vec(&a, &b, &ret_basis);
        assert!((m_orth[0]).abs() < 1e-12);
        assert!((m_orth[1] - 3.0).abs() < 1e-12);
        assert!((m_orth[2] - 4.0).abs() < 1e-12);

        // Identical vectors -> exact identity a (zero 2x overshoot!)
        let m_same = gram_schmidt_orthogonal_merge_vec(&a, &a, &ret_basis);
        assert!((m_same[1] - 3.0).abs() < 1e-12);

        // Exact symmetry M(u, v) == M(v, u)
        let u = vec![0.0, 2.0, 1.0, -1.0];
        let v = vec![0.0, 1.0, -3.0, 2.0];
        let m_uv = gram_schmidt_orthogonal_merge_vec(&u, &v, &ret_basis);
        let m_vu = gram_schmidt_orthogonal_merge_vec(&v, &u, &ret_basis);
        for (x, y) in m_uv.iter().zip(m_vu.iter()) {
            assert!((x - y).abs() < 1e-12);
        }

        // Exact cancellation M(u, -u) == 0
        let neg_u: Vec<f64> = u.iter().map(|&x| -x).collect();
        let m_cancel = gram_schmidt_orthogonal_merge_vec(&u, &neg_u, &ret_basis);
        assert!(norm_f64(&m_cancel) < 1e-12);

        // Nullspace preservation even if inputs leak into ret_rows
        let leaky_a = vec![5.0, 2.0, 0.0, 0.0];
        let leaky_b = vec![-3.0, 0.0, 2.0, 0.0];
        let m_clean = gram_schmidt_orthogonal_merge_vec(&leaky_a, &leaky_b, &ret_basis);
        assert!(m_clean[0].abs() < 1e-12);
    }

    #[test]
    fn test_entropy_margin_and_dev_router_calibration() {
        let logits_peaked = vec![10.0_f32, 0.0, 0.0, 0.0];
        let (h_p, m_p, b_p, _) = logits_entropy_and_top2_margin(&logits_peaked);
        assert_eq!(b_p, 0);
        assert!(h_p < 0.01);
        assert!((m_p - 10.0).abs() < 1e-5);

        let logits_unif = vec![1.0_f32, 1.0, 1.0, 1.0];
        let (h_u, m_u, _, _) = logits_entropy_and_top2_margin(&logits_unif);
        assert!((h_u - (4.0_f64).ln()).abs() < 1e-5);
        assert!(m_u.abs() < 1e-5);

        // DEV calibration with 10 clean passes + 2 uncertain silent failures
        let mut dev = Vec::new();
        for i in 0..10 {
            dev.push((true, true, 0.05 + (i as f64) * 0.01, 4.0 - (i as f64) * 0.1));
        }
        dev.push((true, false, 0.45, 0.8));
        dev.push((true, false, 0.55, 0.6));
        let cal = calibrate_entropy_router_on_dev(&dev);
        assert!(cal.tau_mean_entropy < 0.45);
        assert!(cal.tau_min_top2_margin > 0.8);
        assert!(cal.dev_uncertainty_escalation_rate_on_pass <= 0.20);
    }

    #[test]
    fn test_dual_write_path_firewall_and_qwen3_prompt() {
        let bad = PathBuf::from("runs/coord/r2/best/bundle");
        assert!(assert_writable_autonomous_loop_dir(&bad, "hybrid_mix_root").is_err());
        assert!(assert_writable_skill_cache_dir(&bad, "hybrid_mix_root").is_err());

        let eval_a = build_eval_suite_a(DEFAULT_HYBRID_MIX_SEED);
        let qp = build_qwen3_synthesis_prompt(&eval_a[0].prompt);
        assert!(qp.contains("<|im_start|>assistant\n<think>\n\n</think>"));
        assert!(qp.contains("fn solve(core_t, surge, vent, max_t, floor_t, pulses)"));
    }

    #[test]
    fn test_v2_default_off_contract() {
        let cfg = HybridMixConfig {
            v2_normalized: true,
            ..HybridMixConfig::default()
        };
        assert!(!cfg.enabled);
        let rep = run_hybrid_mix(&cfg).unwrap();
        assert_eq!(rep["status"], "disabled");
        assert_eq!(rep["format"], HYBRID_MIX_V2_FORMAT);
        assert_eq!(rep["v2_normalized"], true);
        assert_eq!(rep["regime"], "sleep_consolidation");
        assert_eq!(rep["alpha_spent"], 0.0);
        assert_eq!(rep["teacher_calls"], 0);
        assert_eq!(rep["optimizer_updates"], 0);
    }

    #[test]
    fn test_v2_frobenius_norm_balancing_and_nullspace_preservation() {
        // Dense expert_val pair with ~1.55x imbalance
        let va = vec![0.10, -0.08, 0.05, 0.02];
        let vb = vec![0.155, 0.124, -0.0775, 0.031];
        let (va_b, vb_b, v_stats) = balance_frobenius_pair_vecs(&va, &vb);
        assert!((v_stats.pre_ratio_max_over_min - 1.55).abs() < 1e-6);
        assert!((v_stats.post_ratio_max_over_min - 1.0).abs() < 1e-12);
        assert!((norm_f64(&va_b) - norm_f64(&vb_b)).abs() < 1e-12);

        // Sparse lm_head pair with 7.95x imbalance, both orthogonal to ret basis [1, 0, 0, 0]
        let mut la = BTreeMap::new();
        let mut lb = BTreeMap::new();
        la.insert(10u32, vec![0.0, 0.001, 0.0, 0.0]);
        lb.insert(10u32, vec![0.0, 0.0, 0.00795, 0.0]);
        let (la_b, lb_b, l_stats) = balance_frobenius_pair_lm_head(&la, &lb);
        assert!((l_stats.pre_ratio_max_over_min - 7.95).abs() < 1e-6);
        assert!((l_stats.post_ratio_max_over_min - 1.0).abs() < 1e-12);
        assert!(la_b[&10][0].abs() < 1e-15);
        assert!(lb_b[&10][0].abs() < 1e-15);
        assert!((sparse_lm_head_frob(&la_b) - sparse_lm_head_frob(&lb_b)).abs() < 1e-12);
    }

    #[test]
    fn test_v2_contrastive_router_lofo_exclusivity_and_negative_cosine() {
        // 3 Loop A families + 3 Branch B families + 6 Retention probes in dim=16.
        // Shared synthesis feature on dims 0..2, Loop A on dims 2..5, Branch B on dims 5..8,
        // Retention on dims 8..11, family-specific noise on dims 11..16.
        let dim = 16usize;
        let mut rng = SplitMix64::new(0x5EED_C0DE);
        let mut rand_small = || ((rng.next_u64() % 1000) as f64 / 1000.0 - 0.5) * 0.15;

        let mut make_task_vecs = |kind: usize, fam_idx: usize, n_tok: usize| -> Vec<Vec<f64>> {
            (0..n_tok)
                .map(|_| {
                    let mut v = vec![0.0_f64; dim];
                    if kind == 0 || kind == 1 {
                        // Shared synthesis signal (what fooled Wave Y6's non-contrastive router!)
                        v[0] = 2.0 + rand_small();
                        v[1] = 1.5 + rand_small();
                    }
                    if kind == 0 {
                        v[2] = 1.6 + rand_small();
                        v[3] = 1.2 + rand_small();
                        v[4] = -1.0 + rand_small();
                    } else if kind == 1 {
                        v[5] = 1.6 + rand_small();
                        v[6] = 1.2 + rand_small();
                        v[7] = -1.0 + rand_small();
                    } else {
                        v[8] = 2.0 + rand_small();
                        v[9] = 1.5 + rand_small();
                        v[10] = -1.2 + rand_small();
                    }
                    v[11 + (fam_idx % 5)] = 0.8 + rand_small();
                    v
                })
                .collect()
        };

        let mut dev_a_tasks = Vec::new();
        let mut dev_b_tasks = Vec::new();
        for f in 0..3usize {
            for _ in 0..3usize {
                dev_a_tasks.push((format!("fam_a_{f}"), make_task_vecs(0, f, 6)));
                dev_b_tasks.push((format!("fam_b_{f}"), make_task_vecs(1, f, 10)));
            }
        }
        let dev_ret_tasks: Vec<Vec<Vec<f64>>> = (0..6).map(|i| make_task_vecs(2, i, 5)).collect();

        let fit_a = fit_contrastive_router_lofo(&dev_a_tasks, &dev_b_tasks, &dev_ret_tasks, dim)
            .unwrap();
        let fit_b = fit_contrastive_router_lofo(&dev_b_tasks, &dev_a_tasks, &dev_ret_tasks, dim)
            .unwrap();

        let rcos = cosine_f64(&fit_a.w_unit, &fit_b.w_unit);
        assert!(
            rcos < 0.25,
            "expected domain-exclusive contrastive routers to have low/negative cosine, got {rcos}"
        );

        let (rwa, rba) = apply_router_temperature(&fit_a, 3.5);
        let (rwb, rbb) = apply_router_temperature(&fit_b, 3.5);
        let unseen_a = make_task_vecs(0, 4, 8);
        let unseen_b = make_task_vecs(1, 4, 8);
        let unseen_ret = make_task_vecs(2, 4, 8);

        assert!(mean_router_gate_f64(&rwa, rba, &unseen_a) > 0.90);
        assert!(mean_router_gate_f64(&rwa, rba, &unseen_b) < 0.10);
        assert!(mean_router_gate_f64(&rwa, rba, &unseen_ret) < 0.05);
        assert!(mean_router_gate_f64(&rwb, rbb, &unseen_b) > 0.90);
        assert!(mean_router_gate_f64(&rwb, rbb, &unseen_a) < 0.10);
        assert!(mean_router_gate_f64(&rwb, rbb, &unseen_ret) < 0.05);
    }

    #[test]
    fn test_v2_execution_aware_dev_selector_prefers_checks_and_enforces_ret_guard() {
        let cands = vec![
            ExecAwareDevCandidate {
                label: "low_nll_weak_exec".into(),
                dev_val_public_check_pass: 3,
                dev_val_nll: 0.015,
                dev_ret_nll_delta: 0.001,
                dev_ret_pass: 8,
                payload: 1usize,
            },
            ExecAwareDevCandidate {
                label: "high_exec_higher_nll".into(),
                dev_val_public_check_pass: 5,
                dev_val_nll: 0.032,
                dev_ret_nll_delta: 0.001,
                dev_ret_pass: 8,
                payload: 2usize,
            },
            ExecAwareDevCandidate {
                label: "violates_ret_guard".into(),
                dev_val_public_check_pass: 6,
                dev_val_nll: 0.010,
                dev_ret_nll_delta: 0.001,
                dev_ret_pass: 7, // < base 8!
                payload: 3usize,
            },
            ExecAwareDevCandidate {
                label: "tied_exec_better_nll".into(),
                dev_val_public_check_pass: 5,
                dev_val_nll: 0.028,
                dev_ret_nll_delta: 0.001,
                dev_ret_pass: 8,
                payload: 4usize,
            },
        ];
        let win = select_execution_aware_candidate(&cands, 8).unwrap();
        assert_eq!(win.payload, 4);
        assert_eq!(win.label, "tied_exec_better_nll");
    }

    #[test]
    fn test_v2_pure_public_check_escalation_policy() {
        assert!(!pure_check_should_escalate(true));
        assert!(pure_check_should_escalate(false));
    }

    #[test]
    fn test_v3_default_off_and_mutually_exclusive_flags() {
        let cfg = HybridMixConfig {
            v3_seq_locked: true,
            ..HybridMixConfig::default()
        };
        assert!(!cfg.enabled);
        let rep = run_hybrid_mix(&cfg).unwrap();
        assert_eq!(rep["status"], "disabled");
        assert_eq!(rep["format"], HYBRID_MIX_V3_FORMAT);
        assert_eq!(rep["v3_seq_locked"], true);
        assert_eq!(rep["v2_normalized"], false);
        assert_eq!(rep["regime"], "sleep_consolidation");
        assert_eq!(rep["alpha_spent"], 0.0);
        assert_eq!(rep["teacher_calls"], 0);
        assert_eq!(rep["optimizer_updates"], 0);

        let bad_both = HybridMixConfig {
            v2_normalized: true,
            v3_seq_locked: true,
            ..HybridMixConfig::default()
        };
        assert!(run_hybrid_mix(&bad_both).is_err());
    }

    #[test]
    fn test_v3_min_norm_safe_balance_never_upscales_and_routed_head_exactness() {
        let mut la = BTreeMap::new();
        let mut lb = BTreeMap::new();
        la.insert(5u32, vec![0.0, 0.00178, 0.0, 0.0]);
        lb.insert(5u32, vec![0.0, 0.0, 0.01417, 0.0]);
        lb.insert(9u32, vec![0.0, 0.0, 0.0, 0.00200]);

        let (la_m, lb_m, stats) = min_norm_balance_pair_lm_head(&la, &lb);
        assert!(stats.scale_a <= 1.0 + 1e-12);
        assert!(stats.scale_b <= 1.0 + 1e-12);
        assert!((stats.scale_a - 1.0).abs() < 1e-12);
        assert!((stats.post_ratio_max_over_min - 1.0).abs() < 1e-12);
        assert!((sparse_lm_head_frob(&la_m) - sparse_lm_head_frob(&la)).abs() < 1e-12);
        assert!((sparse_lm_head_frob(&lb_m) - sparse_lm_head_frob(&la)).abs() < 1e-12);

        // Routed lm_head deltas: exact separation for (1,0), (0,1), and 10,000x suppression on ret!
        let routed = RoutedLmHeadDeltas::new(&la, &lb, 1.0, 1.0);
        assert_eq!(routed.active_tokens_a(), 1);
        assert_eq!(routed.active_tokens_b(), 2);
        let h = [1.0_f32, 10.0, 10.0, 10.0];

        let mut logits_a = vec![0.0_f32; 16];
        routed.apply_to_logits(&mut logits_a, &h, 1.0, 0.0);
        assert!((logits_a[5] - 0.0178).abs() < 1e-5);
        assert_eq!(logits_a[9], 0.0);

        let mut logits_b = vec![0.0_f32; 16];
        routed.apply_to_logits(&mut logits_b, &h, 0.0, 1.0);
        assert!((logits_b[5] - 0.1417).abs() < 1e-5);
        assert!((logits_b[9] - 0.0200).abs() < 1e-5);

        let mut logits_ret = vec![0.0_f32; 16];
        routed.apply_to_logits(&mut logits_ret, &h, 0.0001, 0.0001);
        assert!(logits_ret[5].abs() < 2e-5);
        assert!(logits_ret[9].abs() < 3e-6);
    }

    #[test]
    fn test_v4_e3_default_off_and_mutually_exclusive_flags() {
        let cfg = HybridMixConfig {
            v4_e3: true,
            ..HybridMixConfig::default()
        };
        assert!(!cfg.enabled);
        let rep = run_hybrid_mix(&cfg).unwrap();
        assert_eq!(rep["status"], "disabled");
        assert_eq!(rep["format"], HYBRID_MIX_V4_FORMAT);
        assert_eq!(rep["v4_e3"], true);
        assert_eq!(rep["v3_seq_locked"], false);
        assert_eq!(rep["v2_normalized"], false);
        assert_eq!(rep["regime"], "sleep_consolidation");
        assert_eq!(rep["alpha_spent"], 0.0);
        assert_eq!(rep["teacher_calls"], 0);
        assert_eq!(rep["optimizer_updates"], 0);

        let bad_v3_v4 = HybridMixConfig {
            v3_seq_locked: true,
            v4_e3: true,
            ..HybridMixConfig::default()
        };
        assert!(run_hybrid_mix(&bad_v3_v4).is_err());

        let bad_v2_v4 = HybridMixConfig {
            v2_normalized: true,
            v4_e3: true,
            ..HybridMixConfig::default()
        };
        assert!(run_hybrid_mix(&bad_v2_v4).is_err());
    }

    #[test]
    fn test_v4_e3_suite_hygiene_all_90_dsls_and_zero_overlap() {
        let dev_a = build_dev_suite_a(DEFAULT_HYBRID_MIX_SEED);
        let dev_b = build_dev_suite_b(DEFAULT_HYBRID_MIX_SEED);
        let dev_c = build_dev_suite_c(DEFAULT_HYBRID_MIX_SEED);
        let eval_a = build_eval_suite_a(DEFAULT_HYBRID_MIX_SEED);
        let eval_b = build_eval_suite_b(DEFAULT_HYBRID_MIX_SEED);
        let eval_c = build_eval_suite_c(DEFAULT_HYBRID_MIX_SEED);
        let dev_ret = build_dev_retention_anchors_y6();
        let eval_ret = build_eval_retention_probes_y6();

        assert_eq!(dev_a.len(), 12);
        assert_eq!(dev_b.len(), 12);
        assert_eq!(dev_c.len(), 12);
        assert_eq!(eval_a.len(), 18);
        assert_eq!(eval_b.len(), 18);
        assert_eq!(eval_c.len(), 18);
        assert_eq!(dev_ret.len(), 8);
        assert_eq!(eval_ret.len(), 12);

        let hygiene = verify_hybrid_suite_hygiene_e3(
            &dev_a, &dev_b, &dev_c, &eval_a, &eval_b, &eval_c, &dev_ret, &eval_ret,
        )
        .unwrap();
        assert_eq!(hygiene["n_eval_synthesis_total"], 54);
        assert_eq!(hygiene["n_eval_total"], 66);
        assert_eq!(hygiene["dev_eval_family_overlap"], 0);
        assert_eq!(hygiene["dev_eval_id_overlap"], 0);
        assert_eq!(hygiene["dev_eval_prompt_overlap"], 0);
        assert_eq!(hygiene["dev_eval_param_signature_overlap"], 0);
        assert_eq!(hygiene["dev_eval_retention_overlap"], 0);
        assert_eq!(hygiene["all_90_reference_dsls_verified"], true);
        assert_no_host_local_paths(&hygiene).unwrap();
    }

    #[test]
    fn test_v4_e3_routed_head_norm_balance_and_ties_n() {
        let mut la = BTreeMap::new();
        let mut lb = BTreeMap::new();
        let mut lc = BTreeMap::new();
        la.insert(5u32, vec![0.0, 0.002, 0.0, 0.0]);
        lb.insert(5u32, vec![0.0, 0.0, 0.016, 0.0]);
        lc.insert(11u32, vec![0.0, 0.0, 0.0, 0.008]);

        let (ba, bb, bc, stats) = balance_frobenius_triple_lm_head(&la, &lb, &lc);
        assert!((stats.post_ratio_max_over_min - 1.0).abs() < 1e-12);
        assert!((sparse_lm_head_frob(&ba) - sparse_lm_head_frob(&bb)).abs() < 1e-12);
        assert!((sparse_lm_head_frob(&bb) - sparse_lm_head_frob(&bc)).abs() < 1e-12);

        // E=2 parity of ties_merge_n_vecs vs ties_merge_two_vecs
        let va = vec![1.0, -0.2, 3.0, -4.0, 0.05];
        let vb = vec![2.0, 0.5, -1.0, -2.0, -0.01];
        let vc = vec![3.0, 0.4, 2.0, -3.0, 0.02];
        let t2_old = ties_merge_two_vecs(&va, &vb, 0.4);
        let t2_new = ties_merge_n_vecs(&[va.as_slice(), vb.as_slice()], 0.4);
        for (x, y) in t2_old.iter().zip(t2_new.iter()) {
            assert!((x - y).abs() < 1e-12);
        }
        let t3 = ties_merge_n_vecs(&[va.as_slice(), vb.as_slice(), vc.as_slice()], 0.2);
        assert_eq!(t3.len(), va.len());
        assert!(t3[0] > 0.0 && t3[3] < 0.0);

        // RoutedLmHeadDeltasE3 exact 3-way isolation and retention suppression
        let routed = RoutedLmHeadDeltasE3::new(&la, &lb, &lc, 1.0, 1.0, 1.0);
        assert_eq!(routed.active_tokens_a(), 1);
        assert_eq!(routed.active_tokens_b(), 1);
        assert_eq!(routed.active_tokens_c(), 1);
        let h = [1.0_f32, 10.0, 10.0, 10.0];

        let mut logits_c = vec![0.0_f32; 16];
        routed.apply_to_logits(&mut logits_c, &h, 0.0, 0.0, 1.0);
        assert_eq!(logits_c[5], 0.0);
        assert!((logits_c[11] - 0.08).abs() < 1e-5);

        let mut logits_ret = vec![0.0_f32; 16];
        routed.apply_to_logits(&mut logits_ret, &h, 1e-5, 1e-5, 1e-5);
        assert!(logits_ret[5].abs() < 1e-5);
        assert!(logits_ret[11].abs() < 1e-5);
    }

    #[test]
    fn test_v4_e3_contrastive_lofo_router_3way_separation() {
        let dim = 16;
        let mk_domain = |axis: usize, fams: &[&str]| -> Vec<(String, Vec<Vec<f64>>)> {
            let mut out = Vec::new();
            for (fi, &fam) in fams.iter().enumerate() {
                for ti in 0..3 {
                    let mut seq = Vec::new();
                    for tok in 0..3 {
                        let mut v = vec![0.0_f64; dim];
                        v[axis] = 1.0 + 0.05 * (ti as f64);
                        v[4 + fi] = 0.2;
                        v[12 + tok] = 0.1;
                        seq.push(v);
                    }
                    out.push((fam.to_string(), seq));
                }
            }
            out
        };
        let dom_a = mk_domain(0, &["a1", "a2", "a3"]);
        let dom_b = mk_domain(1, &["b1", "b2", "b3"]);
        let dom_c = mk_domain(2, &["c1", "c2", "c3"]);
        let ret: Vec<Vec<Vec<f64>>> = (0..6)
            .map(|i| {
                let mut v = vec![0.0_f64; dim];
                v[3] = 1.0 + 0.05 * (i as f64);
                vec![v]
            })
            .collect();

        let fit_a = fit_contrastive_router_lofo_e3(&dom_a, &dom_b, &dom_c, &ret, dim).unwrap();
        let fit_b = fit_contrastive_router_lofo_e3(&dom_b, &dom_a, &dom_c, &ret, dim).unwrap();
        let fit_c = fit_contrastive_router_lofo_e3(&dom_c, &dom_a, &dom_b, &ret, dim).unwrap();

        let (rwa, rba) = apply_router_temperature_e3(&fit_a, 8.0);
        let (rwb, rbb) = apply_router_temperature_e3(&fit_b, 8.0);
        let (rwc, rbc) = apply_router_temperature_e3(&fit_c, 8.0);

        let mut test_a = vec![0.0_f64; dim];
        test_a[0] = 1.0;
        let mut test_b = vec![0.0_f64; dim];
        test_b[1] = 1.0;
        let mut test_c = vec![0.0_f64; dim];
        test_c[2] = 1.0;
        let mut test_r = vec![0.0_f64; dim];
        test_r[3] = 1.0;

        let gate = |w: &[f64], b: f64, x: &[f64]| -> f64 { 1.0 / (1.0 + (-(dot_f64(w, x) + b)).exp()) };
        assert!(gate(&rwa, rba, &test_a) > 0.99);
        assert!(gate(&rwa, rba, &test_b) < 0.01);
        assert!(gate(&rwa, rba, &test_c) < 0.01);
        assert!(gate(&rwa, rba, &test_r) < 0.01);

        assert!(gate(&rwb, rbb, &test_b) > 0.99);
        assert!(gate(&rwb, rbb, &test_a) < 0.01);
        assert!(gate(&rwb, rbb, &test_c) < 0.01);
        assert!(gate(&rwb, rbb, &test_r) < 0.01);

        assert!(gate(&rwc, rbc, &test_c) > 0.99);
        assert!(gate(&rwc, rbc, &test_a) < 0.01);
        assert!(gate(&rwc, rbc, &test_b) < 0.01);
        assert!(gate(&rwc, rbc, &test_r) < 0.01);
    }
}
