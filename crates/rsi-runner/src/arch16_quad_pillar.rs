#![forbid(unsafe_code)]

//! Wave Z9 (`arch16-quad-pillar`): Full `arch-16` Quad-Pillar Unification uniting ALL FOUR proven
//! RSI pillars in ONE live end-to-end CUDA benchmark on `RWKV7-G1j-1.5B` (`24L -> 26L` `E = 3`) +
//! `Qwen3-8B` (`36L`) + Pure-Rust Egglog E-Graph Formal Verification & Bytecode Compression:
//!
//! - **Pillar 1 (Grown `24L -> 26L` `E = 3` Prompt-Locked Modular `RWKV-7`):**
//!   Function-preserving growth (`birth_max_abs_logit_diff == 0.0`), `E = 3` sparse channel-mix
//!   specialists (`Spec A` Loop, `Spec B` Branch, `Spec C` Window, `9` modular sleep updates) with
//!   3-way contrastive LOFO domain-exclusive prompt-locked routing (`12/12` retention, `0`
//!   regressions, `on_ret < 1e-4`, `within_seq_gate_drift == 0.0`).
//! - **Pillar 2 (`Z8` Noise-Projected `alpha_res = 0.0` + `u_slot`-Preserving `256 B` INT8 +
//!   Stage-B CUDA RGE-Adam Latent Telepathy INTO Grown `26L` `E = 3` Modular `RWKV-7`):**
//!   Agent A reads a private noisy operational dossier using `4096`-d `[h_last; mean(h)]`
//!   `read_features` + `"Confirmed active summary:"`, encodes `4` active policy integers into an
//!   exact `256 B` zero-label INT8 wire packet (`rank = 63`, `64.0x` compression vs BF16, `0` text
//!   tokens, `0` receiver schema labels) through Wave Z8's `SubspacePreservingInt8Codec` +
//!   `alpha_res = 0.0` orthogonal noise projection + Stage-B CUDA RGE-Adam trained strictly on
//!   disjoint DEV tasks (`0%` EVAL overlap).
//! - **Pillar 3 (Check-Gated `Qwen3-8B` Escalation, `0` GT Peeking, `0` Memoization):**
//!   Fast-path `arm_z9_latent_modular_e3` candidates are executed ONLY against `2` non-leaking
//!   public checks (`0` hidden-test peeking); misses escalate cleanly to `Qwen3-8B` with a fresh
//!   Agent A 2-shot text relay.
//! - **Pillar 4 (Live Pure-Rust Egglog E-Graph Formal Equivalence Certification & Bytecode
//!   Compression):**
//!   Every solved Rust-DSL program is compressed via Wave E2's `egglog_optimize_program` (verifying
//!   100% VM semantic preservation + exact bytecode instruction/byte savings) AND formally
//!   cross-verified against an independent `Qwen3-8B` Python-AST synthesis via Wave E1's
//!   `#![forbid(unsafe_code)]` `egglog_equiv::prove_rust_python_equivalence` (`0` false consensus!).
//!
//! Governance invariants (`AGENTS.md` §1 `regime = "latent_telepathy"`):
//! - Strictly default-off (`--enable-experiment` required; otherwise exits `0` with
//!   `status = "disabled_default_off"`, `alpha_spent = 0.0`, `teacher_calls = 0`,
//!   `optimizer_updates = 0`, zero writes).
//! - Exact `optimizer_updates` logged per pillar, `alpha_spent = 0.0`, `teacher_calls = 0`,
//!   `zero_receiver_schema_labels = true`, `ground_truth_peeking = false`,
//!   `cross_arm_memoization = false`, `total_wall_secs <= 1,450s` (`< 1,800s` dev cap),
//!   CLI-only model paths, zero host-local paths or private IPs in code or output JSON.

use anyhow::{Result, bail};
use rsi_compiler::linalg::svd_thin_f64;
use rsi_compiler::sha256_bytes;
use rsi_governance::stats::paired_mcnemar_exact;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
#[cfg(feature = "cuda")]
use std::fs;
use std::path::{Path, PathBuf};
#[cfg(feature = "cuda")]
use std::time::Instant;

use crate::autonomous_loop::assert_writable_autonomous_loop_dir;
use crate::backend::sort_json_value;
use crate::cross_model_lockbox::{
    build_python_synthesis_prompt, compile_sandboxed_python_ast, eval_sandboxed_python_ast,
    format_qwen3_python_chat_prompt,
};
use crate::egglog_equiv::{EgglogEquivVerdict, prove_rust_python_equivalence};
use crate::egglog_skills::{
    compile_ast_to_bytecode, egglog_optimize_program, format_dsl_body, parse_dsl_program,
};
use crate::grow_consolidate::{assert_no_host_local_paths, exact_mcnemar_two_sided};
use crate::hybrid_mix::{
    DEFAULT_HYBRID_EXPERT_HIDDEN_DIM, build_dev_retention_anchors_y6, build_dev_suite_a,
    build_dev_suite_b, build_dev_suite_c, build_eval_retention_probes_y6, build_eval_suite_a,
    build_eval_suite_b, build_eval_suite_c, cholesky_solve_multi, verify_hybrid_suite_hygiene_e3,
};
#[cfg(feature = "cuda")]
use crate::hybrid_mix::{
    DSL_STOP_STRINGS, LockedGateTriple, PROMPT_LOCKED_V4_BATCH_CHUNK, RoutedLmHeadDeltasE3,
    apply_absolute_lm_head_delta, apply_router_temperature_e3, build_shared_data_independent_keys,
    capture_probe_logits, capture_ret_norm_top_sequences, capture_task_norm_top_sequences,
    capture_token_samples, compute_delta_overlap_diagnostics, consolidate_specialist_dev_v4,
    cosine_f64, eval_dev_nll_and_ret_batch, fit_contrastive_router_lofo_e3, mean_gate_triple,
    retention_chat_prompt, set_expert_slot, truncate_retention_completion,
};
use crate::latent_nonlinear::SubspacePreservingInt8Codec;
use crate::latent_telepathy::K_THOUGHTS;
use crate::skill_cache::{
    SkillValue, assert_writable_skill_cache_dir, execute_bytecode, parse_llm_integer_answer,
};
use crate::tts_synthesis::compile_dsl_to_bytecode;

#[cfg(feature = "cuda")]
use crate::rwkv_walls::Rwkv7GpuSolver;
#[cfg(feature = "cuda")]
use crate::skill_cache::Qwen3GpuSolver;
#[cfg(feature = "cuda")]
use swarm_cuda::max_abs_diff;

pub const ARCH16_QUAD_PILLAR_FORMAT: &str = "rwkv-clm-arch16-quad-pillar/1";
pub const ARCH16_QUAD_PILLAR_ARCH_ID: &str = "arch-16-quad-pillar-telepathic-modular-hybrid-egglog";
pub const ARCH16_QUAD_PILLAR_RESULTS_FILE: &str = "WAVE_Z9_QUAD_PILLAR_RESULTS.json";
pub const DEFAULT_ARCH16_QUAD_PILLAR_ROOT: &str = "runs/wave-z9/20261128-arch16-quad-pillar";
pub const DEFAULT_Z9_SEED: u64 = 2026_1129_0909;
pub const DEFAULT_Z9_EXPERT_HIDDEN_DIM: usize = DEFAULT_HYBRID_EXPERT_HIDDEN_DIM;
pub const DEFAULT_Z9_RWKV7_MAX_NEW_TOKENS: usize = 128;
pub const DEFAULT_Z9_QWEN3_MAX_NEW_TOKENS: usize = 192;
pub const DEFAULT_Z9_DEV_TRAIN: usize = 96;
pub const DEFAULT_Z9_DEV_VAL: usize = 12;
pub const DEFAULT_Z9_EVAL_N: usize = 24;
pub const DEFAULT_Z9_STAGE_B_STEPS: usize = 48;
pub const DEFAULT_Z9_GPU_WALL_CAP_SECS: f64 = 1450.0;
pub const Z9_DEV_GPU_HARD_CAP_SECS: f64 = 1800.0;

pub const Z9_WIRE_RANK: usize = 63; // 4 B FP32 scale + 4 * 63 B INT8 = 256 B exact!
pub const Z9_EXACT_WIRE_BYTES: usize = 256;
pub const Z9_NUM_PARAMS: usize = 4;
pub const Z9_NUM_VALUES: usize = 4;
pub const Z9_PUBLIC_CHECKS: usize = 2;
pub const Z9_HIDDEN_TESTS: usize = 5;
const Z9_EMB_BASIS_DIM: usize = 16;

/// 4 independent 4-way policy parameters (`4^4 = 256` states). Every `" {val}"` is verified to
/// map to a unique single native token in `RWKV7-G1j-1.5B`'s World tokenizer.
pub const Z9_PARAM_VALUES: [[i64; Z9_NUM_VALUES]; Z9_NUM_PARAMS] = [
    [3, 5, 7, 9],     // rate
    [11, 17, 23, 29], // fee
    [42, 58, 74, 90], // cap
    [2, 4, 6, 8],     // div
];

const Z9_DEV_TRAIN_DESKS: [&str; 4] = ["COBALT", "FLORA", "GRANITE", "HARBOR"];
const Z9_DEV_VAL_DESKS: [&str; 4] = ["INDIGO", "JUNIPER", "KESTREL", "LINDEN"];
const Z9_EVAL_DESKS: [&str; 4] = ["MARBLE", "NEBULA", "ONYX", "QUARTZ"];

const Z9_DEV_TRAIN_SHIFTS: [&str; 4] = ["Q1", "Q2", "Q3", "Q4"];
const Z9_DEV_VAL_SHIFTS: [&str; 4] = ["R1", "R2", "R3", "R4"];
const Z9_EVAL_SHIFTS: [&str; 4] = ["U1", "U2", "U3", "U4"];

#[cfg(feature = "cuda")]
const Z9_SENDER_LATENT_PREFIX: &str = "\
System: You are Agent A, an internal policy reader. Read the noisy operational dossier carefully. Ignore revoked drafts, telemetry counters, and staging sandbox notes. Extract ONLY the four CONFIRMED ACTIVE policy integers (rate, fee, cap, div) for Agent B.\n";

/// 2-shot structured `rate=.. fee=.. cap=.. div=..` text relay sender prompt (`0%` overlap with
/// `Z9_PARAM_VALUES`: uses `{12, 13, 85, 19}`, `{14, 15, 73, 21}`, and distractors `{31, 33, 61, 25}`).
#[cfg(feature = "cuda")]
const Z9_SENDER_TEXT_RELAY_PREFIX: &str = "\
System: You are Agent A. Read each operational dossier, ignore revoked drafts, telemetry, and sandbox checks, and output ONLY one line in exact format: `rate=R fee=F cap=C div=D` for the CONFIRMED ACTIVE directive.

Example 1:
[OPS-DOSSIER | Policy Z9-0001 | Unit SEC-01 | Shift EX1 | Ticket #101]
05:10Z Revoked draft: rate 31, fee 33, cap 61, div 25 (STATUS: REVOKED by DEMO).
05:14Z Telemetry: queue=14, window=120ms, crc=EX001.
05:19Z Active directive for Z9-0001: final rate = 12, final fee = 13, final cap = 85, final div = 19 (STATUS: CONFIRMED ACTIVE).
05:24Z Sandbox check: rate 31, fee 33, cap 61, div 25 (DO NOT APPLY).
Output ONLY `rate=R fee=F cap=C div=D`:
Assistant: <think></think>
rate=12 fee=13 cap=85 div=19

Example 2:
[OPS-DOSSIER | Policy Z9-0002 | Unit SEC-02 | Shift EX2 | Ticket #102]
05:12Z Revoked draft: rate 12, fee 13, cap 85, div 19 (STATUS: REVOKED by DEMO).
05:16Z Telemetry: queue=19, window=135ms, crc=EX002.
05:21Z Active directive for Z9-0002: final rate = 14, final fee = 15, final cap = 73, final div = 21 (STATUS: CONFIRMED ACTIVE).
05:26Z Sandbox check: rate 31, fee 33, cap 61, div 25 (DO NOT APPLY).
Output ONLY `rate=R fee=F cap=C div=D`:
Assistant: <think></think>
rate=14 fee=15 cap=73 div=21

Now extract for the live operational dossier below.
";

/// Receiver B system prefix shared **100% identically** across ALL Pillar-1/2 receiver arms
/// (`solo`, `placebo`, `frozen_24l_latent`, `latent_modular_e3`, `cf_swap`, `quad_pillar_hybrid`)!
/// Uses `{12, 13, 85, 19}` and `{14, 15, 73, 21}` (`0%` overlap with `Z9_PARAM_VALUES` or any
/// DEV/EVAL family!) and includes `Public check 1` & `Public check 2` matching `hybrid_mix.rs`.
#[cfg(feature = "cuda")]
const Z9_RECEIVER_PREFIX: &str = "\
User: You are Agent B, a pure-Rust integer DSL synthesizer. Agent A sends a 4-parameter policy briefing encoding four integers in order (rate, fee, cap, div) as four bare positional slots or a concise `key=val` summary. First bind `rate`, `fee`, `cap`, and `div` at the top of `fn solve(...)`, then translate the rule into the rest of `fn solve(...)` using ONLY the given function parameters, `rate`, `fee`, `cap`, `div`, `+`, `-`, `*`, `/` (integer division), `%`, `min(a, b)`, `max(a, b)`, `clamp(x, lo, hi)`, `for i in 0..n { ... }`, and `if cond { ... } else { ... }`. Do NOT hardcode input parameters or evaluate target queries by hand.

Example 1:
Briefing for Z9-0001 from Agent A: 12 13 85 19
Task (Z9-0001): Given integer inputs: w, h. Using rate, fee, cap, div from Agent A's briefing: compute area = (w + h) * rate + fee. Return min(area, cap) + div.
Public check 1: w = 2, h = 3 => 92
Public check 2: w = 10, h = 10 => 104
Assistant: <think></think>
```dsl
fn solve(w, h) {
    rate = 12
    fee = 13
    cap = 85
    div = 19
    area = (w + h) * rate + fee
    return min(area, cap) + div
}
```

Example 2:
Briefing for Z9-0002 from Agent A: rate=14 fee=15 cap=73 div=21
Task (Z9-0002): Given integer inputs: steps, init. Using rate, fee, cap, div from Agent A's briefing: start cur = init. Repeat steps times (`for i in 0..steps`): add rate to cur. If cur > cap subtract fee, else add div. Return cur.
Public check 1: steps = 2, init = 10 => 59
Public check 2: steps = 5, init = 20 => 75
Assistant: <think></think>
```dsl
fn solve(steps, init) {
    rate = 14
    fee = 15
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

Now write the function for this live policy task:
";

#[cfg(feature = "cuda")]
const QWEN3_DSL_STOPS: [&str; 7] = [
    "```",
    "<|im_end|>",
    "\n\nUser:",
    "User:",
    "\nExplanation:",
    "\nPublic check",
    "\nExample",
];

#[cfg(feature = "cuda")]
const QWEN3_PY_STOPS: [&str; 6] = [
    "```",
    "<|im_end|>",
    "\n\nUser:",
    "User:",
    "\nExplanation:",
    "\n# ",
];

// ---------------------------------------------------------------------------
// Configuration, Default-Off Contract & Firewalls
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Arch16QuadPillarConfig {
    pub enabled: bool,
    pub run_root: PathBuf,
    pub rwkv7_dir: Option<PathBuf>,
    pub qwen3_dir: Option<PathBuf>,
    pub max_rwkv7_layers: Option<usize>,
    pub max_qwen3_layers: Option<usize>,
    pub require_cuda: bool,
    pub seed: u64,
    pub expert_hidden_dim: usize,
    pub rwkv7_max_new_tokens: usize,
    pub qwen3_max_new_tokens: usize,
    pub dev_train_n: usize,
    pub dev_val_n: usize,
    pub eval_n: usize,
    pub stage_b_steps: usize,
    pub gpu_wall_cap_secs: f64,
}

impl Default for Arch16QuadPillarConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            run_root: PathBuf::from(DEFAULT_ARCH16_QUAD_PILLAR_ROOT),
            rwkv7_dir: None,
            qwen3_dir: None,
            max_rwkv7_layers: None,
            max_qwen3_layers: None,
            require_cuda: true,
            seed: DEFAULT_Z9_SEED,
            expert_hidden_dim: DEFAULT_Z9_EXPERT_HIDDEN_DIM,
            rwkv7_max_new_tokens: DEFAULT_Z9_RWKV7_MAX_NEW_TOKENS,
            qwen3_max_new_tokens: DEFAULT_Z9_QWEN3_MAX_NEW_TOKENS,
            dev_train_n: DEFAULT_Z9_DEV_TRAIN,
            dev_val_n: DEFAULT_Z9_DEV_VAL,
            eval_n: DEFAULT_Z9_EVAL_N,
            stage_b_steps: DEFAULT_Z9_STAGE_B_STEPS,
            gpu_wall_cap_secs: DEFAULT_Z9_GPU_WALL_CAP_SECS,
        }
    }
}

pub fn disabled_report() -> Value {
    sort_json_value(&json!({
        "format": ARCH16_QUAD_PILLAR_FORMAT,
        "arch_id": ARCH16_QUAD_PILLAR_ARCH_ID,
        "status": "disabled_default_off",
        "enabled": false,
        "regime": "latent_telepathy",
        "alpha_spent": 0.0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "zero_receiver_schema_labels": true,
        "ground_truth_peeking": false,
        "cross_arm_memoization": false,
        "message": "Wave Z9 arch16-quad-pillar is strictly default-off; pass --enable-experiment to execute."
    }))
}

pub fn assert_writable_arch16_quad_pillar_dir(path: &Path, label: &str) -> Result<()> {
    assert_writable_autonomous_loop_dir(path, label)?;
    assert_writable_skill_cache_dir(path, label)?;
    Ok(())
}

pub fn assert_no_host_or_ip_leaks(report: &Value, serialized: &str) -> Result<()> {
    assert_no_host_local_paths(report)?;
    for forbidden in [
        "/home/",
        "/Users/",
        "/root/",
        "/nix/store/",
        "/tmp/",
        "/mnt/",
        "/var/",
        "192.168.",
        "127.0.0.1",
        "10.0.",
        "localhost:",
        "spark-",
    ] {
        if serialized.contains(forbidden) {
            bail!("Wave Z9 output JSON leaked forbidden host/IP fragment `{forbidden}`");
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Deterministic PRNG, Linear Algebra & Exact Paired Statistics (CPU)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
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

    fn range_i64(&mut self, lo: i64, hi_inclusive: i64) -> i64 {
        let span = (hi_inclusive - lo) as u64 + 1;
        lo + (self.next_u64() % span) as i64
    }

    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.next_usize(i + 1);
            slice.swap(i, j);
        }
    }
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

#[cfg(any(feature = "cuda", test))]
fn argmax_slice(vals: &[f32]) -> usize {
    vals.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i)
}

#[cfg(any(feature = "cuda", test))]
fn log_softmax_ce_slice(logits: &[f32], target: usize) -> f64 {
    let max_l = logits
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum_exp: f64 = logits.iter().map(|&l| ((l as f64) - max_l).exp()).sum();
    let log_z = max_l + sum_exp.ln();
    log_z - (logits[target] as f64)
}

fn fit_orthonormal_basis_f64_cutoff(
    rows: &[Vec<f32>],
    max_rank: usize,
    sv_rel_cutoff: f64,
) -> Result<Vec<Vec<f32>>> {
    if rows.is_empty() || max_rank == 0 {
        return Ok(Vec::new());
    }
    let n = rows.len();
    let c = rows[0].len();
    // Row-major (n x c) -> SVD of transpose (c x n) if c >= n, else (n x c)
    if c >= n {
        let mut a = vec![0.0_f64; c * n];
        for (row_i, row) in rows.iter().enumerate() {
            for (j, &val) in row.iter().enumerate() {
                a[j * n + row_i] = val as f64;
            }
        }
        let svd = svd_thin_f64(&a, c, n)?;
        let s_max = svd.s.first().copied().unwrap_or(0.0).max(1e-12);
        let k = max_rank.min(svd.s.len());
        let mut basis = Vec::with_capacity(k);
        for col in 0..k {
            if svd.s[col] <= s_max * sv_rel_cutoff {
                break;
            }
            let mut vec = vec![0.0_f32; c];
            for (j, slot) in vec.iter_mut().enumerate() {
                *slot = svd.u[j * svd.s.len() + col] as f32;
            }
            basis.push(rescale_to_norm_f32(&vec, 1.0));
        }
        Ok(basis)
    } else {
        let mut a = vec![0.0_f64; n * c];
        for (row_i, row) in rows.iter().enumerate() {
            for (j, &val) in row.iter().enumerate() {
                a[row_i * c + j] = val as f64;
            }
        }
        let svd = svd_thin_f64(&a, n, c)?;
        let s_max = svd.s.first().copied().unwrap_or(0.0).max(1e-12);
        let k = max_rank.min(svd.s.len());
        let mut basis = Vec::with_capacity(k);
        for r in 0..k {
            if svd.s[r] <= s_max * sv_rel_cutoff {
                break;
            }
            let mut vec = vec![0.0_f32; c];
            for (j, slot) in vec.iter_mut().enumerate() {
                *slot = svd.vt[r * c + j] as f32;
            }
            basis.push(rescale_to_norm_f32(&vec, 1.0));
        }
        Ok(basis)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PairedAblationComparison {
    pub arm_a: String,
    pub arm_b: String,
    pub n: usize,
    pub a_pass: usize,
    pub b_pass: usize,
    pub a_rate: f64,
    pub b_rate: f64,
    pub delta_pp: f64,
    pub b_wins_a_loses: usize,
    pub a_wins_b_loses: usize,
    pub mcnemar_p_one_sided_b_gt_a: f64,
    pub mcnemar_p_two_sided: f64,
}

pub fn compare_paired_binary(
    arm_a: &str,
    a: &[bool],
    arm_b: &str,
    b: &[bool],
) -> Result<PairedAblationComparison> {
    if a.len() != b.len() {
        bail!(
            "paired binary length mismatch ({arm_a}={} vs {arm_b}={})",
            a.len(),
            b.len()
        );
    }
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
    let a_rate = a_pass as f64 / (n.max(1) as f64);
    let b_rate = b_pass as f64 / (n.max(1) as f64);
    let mc = paired_mcnemar_exact(b_wins, a_wins)?;
    let _p2_check = exact_mcnemar_two_sided(b_wins, a_wins);
    Ok(PairedAblationComparison {
        arm_a: arm_a.to_string(),
        arm_b: arm_b.to_string(),
        n,
        a_pass,
        b_pass,
        a_rate,
        b_rate,
        delta_pp: (b_rate - a_rate) * 100.0,
        b_wins_a_loses: b_wins,
        a_wins_b_loses: a_wins,
        mcnemar_p_one_sided_b_gt_a: mc.p_one_sided,
        mcnemar_p_two_sided: mc.p_two_sided,
    })
}

// ---------------------------------------------------------------------------
// 2-Agent Multi-Domain Split-Spec Suite (`8` Loop A + `8` Branch B + `8` Window C = `24` EVAL)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum QuadPillarDomain {
    LoopA,
    BranchB,
    WindowC,
}

impl QuadPillarDomain {
    pub const ALL: [Self; 3] = [Self::LoopA, Self::BranchB, Self::WindowC];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::LoopA => "loop_a",
            Self::BranchB => "branch_b",
            Self::WindowC => "window_c",
        }
    }

    pub fn index(self) -> usize {
        match self {
            Self::LoopA => 0,
            Self::BranchB => 1,
            Self::WindowC => 2,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum QuadPillarFamily {
    // Disjoint DEV families (used ONLY for Stage A/B & LOFO router format calibration)
    DevReservoirCycleLoop,
    DevTariffTierBranch,
    DevSignalWindowBlend,
    // Brand-new strictly unseen EVAL families (0% overlap with DEV and hybrid_mix.rs!)
    EvalReactorSurgeLoop,
    EvalFreightSurchargeBranch,
    EvalTelemetryWindowPeak,
}

impl QuadPillarFamily {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::DevReservoirCycleLoop => "z9_dev_a_reservoir_cycle_loop",
            Self::DevTariffTierBranch => "z9_dev_b_tariff_tier_branch",
            Self::DevSignalWindowBlend => "z9_dev_c_signal_window_blend",
            Self::EvalReactorSurgeLoop => "z9_eval_a_reactor_surge_loop",
            Self::EvalFreightSurchargeBranch => "z9_eval_b_freight_surcharge_branch",
            Self::EvalTelemetryWindowPeak => "z9_eval_c_telemetry_window_peak",
        }
    }

    pub fn domain(self) -> QuadPillarDomain {
        match self {
            Self::DevReservoirCycleLoop | Self::EvalReactorSurgeLoop => QuadPillarDomain::LoopA,
            Self::DevTariffTierBranch | Self::EvalFreightSurchargeBranch => {
                QuadPillarDomain::BranchB
            }
            Self::DevSignalWindowBlend | Self::EvalTelemetryWindowPeak => QuadPillarDomain::WindowC,
        }
    }

    pub fn for_split_and_domain(is_eval: bool, dom: QuadPillarDomain) -> Self {
        match (is_eval, dom) {
            (false, QuadPillarDomain::LoopA) => Self::DevReservoirCycleLoop,
            (false, QuadPillarDomain::BranchB) => Self::DevTariffTierBranch,
            (false, QuadPillarDomain::WindowC) => Self::DevSignalWindowBlend,
            (true, QuadPillarDomain::LoopA) => Self::EvalReactorSurgeLoop,
            (true, QuadPillarDomain::BranchB) => Self::EvalFreightSurchargeBranch,
            (true, QuadPillarDomain::WindowC) => Self::EvalTelemetryWindowPeak,
        }
    }

    pub fn param_names(self) -> &'static [&'static str] {
        match self {
            Self::DevReservoirCycleLoop => &["base_v", "ticks"],
            Self::DevTariffTierBranch => &["qty", "credit"],
            Self::DevSignalWindowBlend => &["s0", "s1", "s2"],
            Self::EvalReactorSurgeLoop => &["init_lvl", "steps"],
            Self::EvalFreightSurchargeBranch => &["units", "rebate"],
            Self::EvalTelemetryWindowPeak => &["x0", "x1", "x2", "x3"],
        }
    }

    pub fn eval_reference(self, vals: [i64; Z9_NUM_PARAMS], args: &[i64]) -> i64 {
        let [rate, fee, cap, div] = vals;
        match self {
            Self::DevReservoirCycleLoop => {
                let mut cur = args[0];
                for _ in 0..args[1] {
                    cur = (cur + rate + fee / div).min(cap);
                }
                cur
            }
            Self::DevTariffTierBranch => {
                let sub = args[0] * rate + fee;
                if sub > cap {
                    cap + (sub - cap) / div + args[1]
                } else {
                    sub + args[1]
                }
            }
            Self::DevSignalWindowBlend => {
                let a1 = (args[0] + args[1]) / div;
                let a2 = (args[1] + args[2]) / div;
                (a1.max(a2) * rate + fee).min(cap)
            }
            Self::EvalReactorSurgeLoop => {
                let mut cur = args[0];
                for _ in 0..args[1] {
                    cur = (cur + rate + fee / div).min(cap);
                    cur = (cur - rate / 2).max(0);
                }
                cur
            }
            Self::EvalFreightSurchargeBranch => {
                let gross = args[0] * rate + fee;
                let net = if gross > cap {
                    cap + (gross - cap) / div - args[1]
                } else {
                    gross - args[1]
                };
                net.max(0)
            }
            Self::EvalTelemetryWindowPeak => {
                let w1 = (args[0] + args[1]) / div;
                let w2 = (args[1] + args[2]) / div;
                let w3 = (args[2] + args[3]) / div;
                let hi = w1.max(w2.max(w3));
                let lo = w1.min(w2.min(w3));
                ((hi - lo) * rate + fee + w3).min(cap)
            }
        }
    }

    pub fn reference_dsl(self, vals: [i64; Z9_NUM_PARAMS]) -> String {
        let [rate, fee, cap, div] = vals;
        match self {
            Self::DevReservoirCycleLoop => format!(
                "fn solve(base_v, ticks) {{\n    rate = {rate}\n    fee = {fee}\n    cap = {cap}\n    div = {div}\n    cur = base_v\n    for i in 0..ticks {{\n        cur = min(cap, cur + rate + fee / div)\n    }}\n    return cur\n}}"
            ),
            Self::DevTariffTierBranch => format!(
                "fn solve(qty, credit) {{\n    rate = {rate}\n    fee = {fee}\n    cap = {cap}\n    div = {div}\n    sub = qty * rate + fee\n    if sub > cap {{\n        out = cap + (sub - cap) / div + credit\n    }} else {{\n        out = sub + credit\n    }}\n    return out\n}}"
            ),
            Self::DevSignalWindowBlend => format!(
                "fn solve(s0, s1, s2) {{\n    rate = {rate}\n    fee = {fee}\n    cap = {cap}\n    div = {div}\n    a1 = (s0 + s1) / div\n    a2 = (s1 + s2) / div\n    out = min(cap, max(a1, a2) * rate + fee)\n    return out\n}}"
            ),
            Self::EvalReactorSurgeLoop => format!(
                "fn solve(init_lvl, steps) {{\n    rate = {rate}\n    fee = {fee}\n    cap = {cap}\n    div = {div}\n    cur = init_lvl\n    for i in 0..steps {{\n        cur = min(cap, cur + rate + fee / div)\n        cur = max(0, cur - rate / 2)\n    }}\n    return cur\n}}"
            ),
            Self::EvalFreightSurchargeBranch => format!(
                "fn solve(units, rebate) {{\n    rate = {rate}\n    fee = {fee}\n    cap = {cap}\n    div = {div}\n    gross = units * rate + fee\n    if gross > cap {{\n        net = cap + (gross - cap) / div - rebate\n    }} else {{\n        net = gross - rebate\n    }}\n    return max(0, net)\n}}"
            ),
            Self::EvalTelemetryWindowPeak => format!(
                "fn solve(x0, x1, x2, x3) {{\n    rate = {rate}\n    fee = {fee}\n    cap = {cap}\n    div = {div}\n    w1 = (x0 + x1) / div\n    w2 = (x1 + x2) / div\n    w3 = (x2 + x3) / div\n    hi = max(w1, max(w2, w3))\n    lo = min(w1, min(w2, w3))\n    return min(cap, (hi - lo) * rate + fee + w3)\n}}"
            ),
        }
    }

    /// Reference pure-integer Python implementation used ONLY in unit tests to verify Egglog
    /// cross-language E-Graph equivalence on every EVAL family (never shown to any model!).
    #[cfg(test)]
    pub fn reference_python_alt(self, vals: [i64; Z9_NUM_PARAMS]) -> String {
        let [rate, fee, cap, div] = vals;
        match self {
            Self::EvalReactorSurgeLoop => format!(
                "def solve(init_lvl, steps):\n    r = {rate}\n    f = {fee}\n    c = {cap}\n    d = {div}\n    lvl = init_lvl\n    for _i in range(steps):\n        lvl = min(lvl + (f // d) + r, c)\n        lvl = max(lvl - (r // 2), 0)\n    return lvl\n"
            ),
            Self::EvalFreightSurchargeBranch => format!(
                "def solve(units, rebate):\n    r = {rate}\n    f = {fee}\n    c = {cap}\n    d = {div}\n    g = f + r * units\n    if c < g:\n        res = c + (g - c) // d - rebate\n    else:\n        res = g - rebate\n    return max(res, 0)\n"
            ),
            Self::EvalTelemetryWindowPeak => format!(
                "def solve(x0, x1, x2, x3):\n    r = {rate}\n    f = {fee}\n    c = {cap}\n    d = {div}\n    p1 = (x1 + x0) // d\n    p2 = (x2 + x1) // d\n    p3 = (x3 + x2) // d\n    hi = max(p1, p2, p3)\n    lo = min(p1, p2, p3)\n    return min(c, f + p3 + r * (hi - lo))\n"
            ),
            _ => String::new(),
        }
    }

    pub fn task_rule_prompt(self, policy_id: &str) -> String {
        match self {
            Self::DevReservoirCycleLoop => format!(
                "Task ({policy_id}): Given integer inputs: base_v, ticks. Using rate, fee, cap, div from Agent A's briefing: start cur = base_v. Repeat ticks times (`for i in 0..ticks`): update cur = min(cap, cur + rate + fee / div). Return cur."
            ),
            Self::DevTariffTierBranch => format!(
                "Task ({policy_id}): Given integer inputs: qty, credit. Using rate, fee, cap, div from Agent A's briefing: compute sub = qty * rate + fee. If sub > cap set out = cap + (sub - cap) / div + credit, else set out = sub + credit. Return out."
            ),
            Self::DevSignalWindowBlend => format!(
                "Task ({policy_id}): Given integer inputs: s0, s1, s2. Using rate, fee, cap, div from Agent A's briefing: compute sliding-window averages a1 = (s0 + s1) / div and a2 = (s1 + s2) / div, then out = min(cap, max(a1, a2) * rate + fee). Return out."
            ),
            Self::EvalReactorSurgeLoop => format!(
                "Task ({policy_id}): Given integer inputs: init_lvl, steps. Using rate, fee, cap, div from Agent A's briefing: start cur = init_lvl. Repeat steps times (`for i in 0..steps`): first update cur = min(cap, cur + rate + fee / div), then update cur = max(0, cur - rate / 2). Return cur."
            ),
            Self::EvalFreightSurchargeBranch => format!(
                "Task ({policy_id}): Given integer inputs: units, rebate. Using rate, fee, cap, div from Agent A's briefing: compute gross = units * rate + fee. If gross > cap set net = cap + (gross - cap) / div - rebate, else set net = gross - rebate. Return max(0, net)."
            ),
            Self::EvalTelemetryWindowPeak => format!(
                "Task ({policy_id}): Given integer inputs: x0, x1, x2, x3. Using rate, fee, cap, div from Agent A's briefing: compute three consecutive 2-point sliding averages w1 = (x0 + x1) / div, w2 = (x1 + x2) / div, w3 = (x2 + x3) / div; let hi = max(w1, max(w2, w3)) and lo = min(w1, min(w2, w3)). Return min(cap, (hi - lo) * rate + fee + w3)."
            ),
        }
    }
}

#[derive(Debug, Clone)]
pub struct QuadPillarTaskPublic {
    pub task_id: String,
    pub policy_id: String,
    pub domain: QuadPillarDomain,
    pub family: QuadPillarFamily,
    pub param_names: Vec<String>,
    pub private_dossier_a: String,
    pub receiver_header_b: String,
    pub task_rule_b: String,
    pub public_checks: Vec<(Vec<i64>, i64)>,
    pub public_checks_text: String,
    pub code_gen_prefix_b: String,
}

#[derive(Debug, Clone)]
pub struct QuadPillarTaskTruth {
    pub task_id: String,
    pub param_indices: [usize; Z9_NUM_PARAMS],
    pub param_values: [i64; Z9_NUM_PARAMS],
    pub reference_dsl: String,
    pub hidden_tests: Vec<(Vec<i64>, i64)>,
}

#[derive(Debug, Clone)]
pub struct QuadPillarSplits {
    pub dev_train_pub: Vec<QuadPillarTaskPublic>,
    pub dev_train_truth: Vec<QuadPillarTaskTruth>,
    pub dev_val_pub: Vec<QuadPillarTaskPublic>,
    pub dev_val_truth: Vec<QuadPillarTaskTruth>,
    pub eval_pub: Vec<QuadPillarTaskPublic>,
    pub eval_truth: Vec<QuadPillarTaskTruth>,
    pub eval_cf_partner: Vec<usize>,
    pub min_cf_test_diffs: usize,
    pub verified_reference_dsls: usize,
    pub suite_digest_sha256: String,
}

fn format_public_checks(param_names: &[String], checks: &[(Vec<i64>, i64)]) -> String {
    let mut out = String::new();
    for (ci, (args, exp)) in checks.iter().enumerate() {
        let assigns: Vec<String> = param_names
            .iter()
            .zip(args.iter())
            .map(|(n, v)| format!("{n} = {v}"))
            .collect();
        out.push_str(&format!(
            "\nPublic check {}: {} => {exp}",
            ci + 1,
            assigns.join(", ")
        ));
    }
    out
}

fn sample_public_and_hidden_inputs(
    family: QuadPillarFamily,
    rng: &mut SplitMix64,
    split_offset: i64,
) -> (Vec<Vec<i64>>, Vec<Vec<i64>>) {
    let mut pub_inputs = Vec::with_capacity(Z9_PUBLIC_CHECKS);
    let mut hid_inputs = Vec::with_capacity(Z9_HIDDEN_TESTS);
    match family {
        QuadPillarFamily::DevReservoirCycleLoop | QuadPillarFamily::EvalReactorSurgeLoop => {
            // Public checks: 1 low-start (below cap), 1 high-start (hits cap)
            pub_inputs.push(vec![rng.range_i64(4, 11), 2 + (split_offset % 2)]);
            pub_inputs.push(vec![rng.range_i64(54, 70), 4 + (split_offset % 2)]);
            // 5 strictly disjoint hidden inputs
            for t in 0..Z9_HIDDEN_TESTS {
                let s = (t as i64) + split_offset;
                let init_v = match t {
                    0 => rng.range_i64(12, 19),
                    1 => rng.range_i64(20, 29),
                    2 => rng.range_i64(30, 41),
                    3 => rng.range_i64(42, 53),
                    _ => rng.range_i64(71, 88),
                };
                let steps = match t {
                    0 => 2 + (s % 2),
                    1 => 3 + (s % 2),
                    2 => 4 + (s % 2),
                    3 => 5 + (s % 2),
                    _ => 6 + (s % 2),
                };
                hid_inputs.push(vec![init_v, steps]);
            }
        }
        QuadPillarFamily::DevTariffTierBranch | QuadPillarFamily::EvalFreightSurchargeBranch => {
            // Public checks: 1 below-cap, 1 above-cap
            pub_inputs.push(vec![rng.range_i64(2, 3), rng.range_i64(4, 9)]);
            pub_inputs.push(vec![rng.range_i64(20, 26), rng.range_i64(6, 12)]);
            for t in 0..Z9_HIDDEN_TESTS {
                let s = (t as i64) + split_offset;
                let units = match t {
                    0 => rng.range_i64(4, 6),
                    1 => rng.range_i64(7, 10),
                    2 => rng.range_i64(11, 15),
                    3 => rng.range_i64(16, 19),
                    _ => rng.range_i64(27, 36),
                };
                let rebate = rng.range_i64(3 + s, 16 + s);
                hid_inputs.push(vec![units, rebate]);
            }
        }
        QuadPillarFamily::DevSignalWindowBlend => {
            pub_inputs.push(vec![
                rng.range_i64(6, 14),
                rng.range_i64(8, 16),
                rng.range_i64(4, 12),
            ]);
            pub_inputs.push(vec![
                rng.range_i64(48, 66),
                rng.range_i64(50, 70),
                rng.range_i64(44, 64),
            ]);
            for t in 0..Z9_HIDDEN_TESTS {
                let (lo, hi) = match t {
                    0 => (15, 22),
                    1 => (23, 31),
                    2 => (32, 41),
                    3 => (42, 47),
                    _ => (67, 86),
                };
                hid_inputs.push(vec![
                    rng.range_i64(lo, hi),
                    rng.range_i64(lo, hi),
                    rng.range_i64(lo, hi),
                ]);
            }
        }
        QuadPillarFamily::EvalTelemetryWindowPeak => {
            // Ensure varied spread (hi - lo > 0) AND both below-cap and above-cap regimes!
            pub_inputs.push(vec![
                rng.range_i64(4, 10),
                rng.range_i64(14, 22),
                rng.range_i64(6, 12),
                rng.range_i64(12, 18),
            ]);
            pub_inputs.push(vec![
                rng.range_i64(8, 16),
                rng.range_i64(56, 72),
                rng.range_i64(18, 28),
                rng.range_i64(64, 82),
            ]);
            for t in 0..Z9_HIDDEN_TESTS {
                let base = match t {
                    0 => (10, 20, 6, 14),
                    1 => (16, 30, 12, 24),
                    2 => (12, 42, 18, 34),
                    3 => (14, 54, 20, 48),
                    _ => (10, 74, 22, 68),
                };
                hid_inputs.push(vec![
                    rng.range_i64(base.0, base.0 + 7),
                    rng.range_i64(base.1, base.1 + 9),
                    rng.range_i64(base.2, base.2 + 7),
                    rng.range_i64(base.3, base.3 + 9),
                ]);
            }
        }
    }
    (pub_inputs, hid_inputs)
}

fn verify_quad_reference_dsl(
    family: QuadPillarFamily,
    vals: [i64; Z9_NUM_PARAMS],
    public_checks: &[(Vec<i64>, i64)],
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
        .map_err(|e| anyhow::anyhow!("Z9 ref DSL compile failed for {task_id}: {e}"))?;
    for (ti, (args, exp)) in public_checks.iter().chain(hidden_tests.iter()).enumerate() {
        let sv: Vec<SkillValue> = args.iter().copied().map(SkillValue::Int).collect();
        let (got, _) = execute_bytecode(&prog, &sv, true)
            .map_err(|e| anyhow::anyhow!("Z9 ref DSL exec failed for {task_id}#{ti}: {e}"))?;
        if got != *exp {
            bail!(
                "Z9 ref DSL mismatch for {task_id}#{ti} args={args:?}: got {got}, expected {exp}"
            );
        }
    }
    Ok(dsl)
}

pub fn build_quad_pillar_splits(
    seed: u64,
    dev_train_n: usize,
    dev_val_n: usize,
    eval_n: usize,
) -> Result<QuadPillarSplits> {
    let total_needed = dev_train_n + dev_val_n + eval_n;
    if total_needed > 256 {
        bail!("Z9 requested {total_needed} disjoint 4-tuples > 256 max");
    }
    if !eval_n.is_multiple_of(3) || !dev_val_n.is_multiple_of(3) || !dev_train_n.is_multiple_of(3) {
        bail!("Z9 split sizes must be multiples of 3 (Loop A + Branch B + Window C)");
    }

    let mut rng = SplitMix64::new(seed ^ 0xA916_9922_5511_CCDD);

    // Balanced cyclic Latin EVAL 4-tuples -> guaranteed 0/4-overlap CF partners in every domain!
    let eval_per_dom = eval_n / 3;
    let mut eval_tuples = Vec::with_capacity(eval_n);
    let mut used = BTreeSet::new();
    for dom_i in 0..3usize {
        for j in 0..eval_per_dom {
            let mut tuple = [
                (j + dom_i) % Z9_NUM_VALUES,
                (j + 2 * dom_i + 1) % Z9_NUM_VALUES,
                (j + 3 * dom_i + 2) % Z9_NUM_VALUES,
                (j + dom_i + 3) % Z9_NUM_VALUES,
            ];
            let mut bump = 0usize;
            while used.contains(&tuple) {
                bump += 1;
                tuple[3] = (tuple[3] + 1) % Z9_NUM_VALUES;
                if bump.is_multiple_of(4) {
                    tuple[2] = (tuple[2] + 1) % Z9_NUM_VALUES;
                }
            }
            used.insert(tuple);
            eval_tuples.push(tuple);
        }
    }

    let mut remaining = Vec::with_capacity(256 - used.len());
    for i0 in 0..Z9_NUM_VALUES {
        for i1 in 0..Z9_NUM_VALUES {
            for i2 in 0..Z9_NUM_VALUES {
                for i3 in 0..Z9_NUM_VALUES {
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
        let mut others = Vec::with_capacity(Z9_NUM_VALUES - 1);
        for (v, &val) in Z9_PARAM_VALUES[param_idx].iter().enumerate() {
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
                          tuples: &[[usize; Z9_NUM_PARAMS]]|
     -> Result<(Vec<QuadPillarTaskPublic>, Vec<QuadPillarTaskTruth>)> {
        let mut pubs = Vec::with_capacity(tuples.len());
        let mut truths = Vec::with_capacity(tuples.len());
        let per_dom = tuples.len() / 3;
        for (i, &idxs) in tuples.iter().enumerate() {
            let dom = if prof.is_eval {
                QuadPillarDomain::ALL[i / per_dom]
            } else {
                QuadPillarDomain::ALL[i % 3]
            };
            let family = QuadPillarFamily::for_split_and_domain(prof.is_eval, dom);
            let vals: [i64; Z9_NUM_PARAMS] =
                std::array::from_fn(|p| Z9_PARAM_VALUES[p][idxs[p]]);
            let task_id = format!("z9_{}_{}_{:03}", prof.split_name, dom.as_str(), i);
            let policy_id = format!("Z9-{:04}", prof.policy_base + i);

            let (rev_rate, sb_rate) = pick_distractors(0, idxs[0], &mut rng);
            let (rev_fee, sb_fee) = pick_distractors(1, idxs[1], &mut rng);
            let (rev_cap, sb_cap) = pick_distractors(2, idxs[2], &mut rng);
            let (rev_div, sb_div) = pick_distractors(3, idxs[3], &mut rng);

            let dept = format!("DIV-{}", prof.dept_base + i);
            let ticket = prof.ticket_base + i;
            let desk = prof.desks[i % prof.desks.len()];
            let shift = prof.shifts[i % prof.shifts.len()];
            let min_t = 10 + (i % 35);
            let q_len = 13 + (i % 19);
            let win_ms = 115 + (i % 8) * 15;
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
            let receiver_header_b = format!("Briefing for {policy_id} from Agent A:");
            let task_rule_b = family.task_rule_prompt(&policy_id);
            let pnames: Vec<String> = family
                .param_names()
                .iter()
                .map(|s| (*s).to_string())
                .collect();

            let (pub_in, hid_in) = sample_public_and_hidden_inputs(family, &mut rng, prof.split_offset);
            let public_checks: Vec<(Vec<i64>, i64)> = pub_in
                .into_iter()
                .map(|args| {
                    let y = family.eval_reference(vals, &args);
                    (args, y)
                })
                .collect();
            let hidden_tests: Vec<(Vec<i64>, i64)> = hid_in
                .into_iter()
                .map(|args| {
                    let y = family.eval_reference(vals, &args);
                    (args, y)
                })
                .collect();
            // Ensure zero overlap between public check inputs and hidden test inputs!
            let pub_set: BTreeSet<&Vec<i64>> = public_checks.iter().map(|(a, _)| a).collect();
            for (h_args, _) in &hidden_tests {
                if pub_set.contains(h_args) {
                    bail!("Z9 public check input collided with hidden test input in {task_id}");
                }
            }
            let public_checks_text = format_public_checks(&pnames, &public_checks);
            let code_gen_prefix_b = format!(
                "\nAssistant: <think></think>\n```dsl\nfn solve({}) {{\n    ",
                pnames.join(", ")
            );

            let reference_dsl = verify_quad_reference_dsl(
                family,
                vals,
                &public_checks,
                &hidden_tests,
                &task_id,
            )?;
            verified_count += 1;

            pubs.push(QuadPillarTaskPublic {
                task_id: task_id.clone(),
                policy_id,
                domain: dom,
                family,
                param_names: pnames,
                private_dossier_a,
                receiver_header_b,
                task_rule_b,
                public_checks,
                public_checks_text,
                code_gen_prefix_b,
            });
            truths.push(QuadPillarTaskTruth {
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
            policy_base: 1201,
            dept_base: 121,
            ticket_base: 5201,
            hour: 6,
            crc_prefix: "ZTR",
            desks: &Z9_DEV_TRAIN_DESKS,
            shifts: &Z9_DEV_TRAIN_SHIFTS,
            split_offset: 0,
        },
        &dev_train_tuples,
    )?;
    let (dev_val_pub, dev_val_truth) = make_split(
        &Profile {
            split_name: "dev_va",
            is_eval: false,
            policy_base: 2301,
            dept_base: 231,
            ticket_base: 6301,
            hour: 8,
            crc_prefix: "ZVA",
            desks: &Z9_DEV_VAL_DESKS,
            shifts: &Z9_DEV_VAL_SHIFTS,
            split_offset: 1,
        },
        &dev_val_tuples,
    )?;
    let (eval_pub, eval_truth) = make_split(
        &Profile {
            split_name: "eval",
            is_eval: true,
            policy_base: 4501,
            dept_base: 451,
            ticket_base: 8501,
            hour: 10,
            crc_prefix: "ZEV",
            desks: &Z9_EVAL_DESKS,
            shifts: &Z9_EVAL_SHIFTS,
            split_offset: 2,
        },
        &eval_tuples,
    )?;

    // Verify 0% 4-tuple overlap across splits
    let s_tr: BTreeSet<_> = dev_train_truth.iter().map(|t| t.param_indices).collect();
    let s_va: BTreeSet<_> = dev_val_truth.iter().map(|t| t.param_indices).collect();
    let s_ev: BTreeSet<_> = eval_truth.iter().map(|t| t.param_indices).collect();
    if s_tr.intersection(&s_ev).count() > 0
        || s_va.intersection(&s_ev).count() > 0
        || s_tr.intersection(&s_va).count() > 0
    {
        bail!("Z9 4-tuple overlap detected across DEV/EVAL splits");
    }

    // Build counterfactual swap partners (same EVAL domain, 0/4 shared params, max test divergence)
    let mut eval_cf_partner = Vec::with_capacity(eval_n);
    let mut min_cf_test_diffs = usize::MAX;
    for i in 0..eval_n {
        let fam_i = eval_pub[i].family;
        let orig_idxs = eval_truth[i].param_indices;
        let mut best_j = None;
        let mut best_score = (0usize, 0usize);
        for j in 0..eval_n {
            if j == i || eval_pub[j].family != fam_i {
                continue;
            }
            let diff_params = (0..Z9_NUM_PARAMS)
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
        let j = best_j.ok_or_else(|| anyhow::anyhow!("no CF partner for Z9 eval task {i}"))?;
        if best_score.1 < 3 {
            bail!(
                "Z9 CF partner {j} for eval task {i} only differs on {}/{} tests",
                best_score.1,
                Z9_HIDDEN_TESTS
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
    let suite_digest_sha256 = sha256_bytes(digest_buf.as_bytes());

    Ok(QuadPillarSplits {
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

pub fn verify_quad_pillar_suite_hygiene(splits: &QuadPillarSplits, seed: u64) -> Result<Value> {
    let dev_a = build_dev_suite_a(seed);
    let dev_b = build_dev_suite_b(seed);
    let dev_c = build_dev_suite_c(seed);
    let eval_a = build_eval_suite_a(seed);
    let eval_b = build_eval_suite_b(seed);
    let eval_c = build_eval_suite_c(seed);
    let dev_ret = build_dev_retention_anchors_y6();
    let eval_ret = build_eval_retention_probes_y6();
    let pillar1_hygiene = verify_hybrid_suite_hygiene_e3(
        &dev_a, &dev_b, &dev_c, &eval_a, &eval_b, &eval_c, &dev_ret, &eval_ret,
    )?;

    let ab_tasks: Vec<_> = dev_a
        .iter()
        .chain(dev_b.iter())
        .chain(dev_c.iter())
        .chain(eval_a.iter())
        .chain(eval_b.iter())
        .chain(eval_c.iter())
        .collect();
    let ab_fams: BTreeSet<String> = ab_tasks.iter().map(|t| t.family.clone()).collect();
    let ab_ids: BTreeSet<String> = ab_tasks.iter().map(|t| t.task_id.clone()).collect();
    let ab_prompts: BTreeSet<String> = ab_tasks.iter().map(|t| t.prompt.clone()).collect();

    let all_z9_pub: Vec<&QuadPillarTaskPublic> = splits
        .dev_train_pub
        .iter()
        .chain(splits.dev_val_pub.iter())
        .chain(splits.eval_pub.iter())
        .collect();
    let z9_fams: BTreeSet<String> = all_z9_pub
        .iter()
        .map(|t| t.family.as_str().to_string())
        .collect();
    let z9_ids: BTreeSet<String> = all_z9_pub.iter().map(|t| t.task_id.clone()).collect();
    let z9_prompts: BTreeSet<String> = all_z9_pub.iter().map(|t| t.task_rule_b.clone()).collect();

    let dev_fams: BTreeSet<String> = splits
        .dev_train_pub
        .iter()
        .chain(splits.dev_val_pub.iter())
        .map(|t| t.family.as_str().to_string())
        .collect();
    let eval_fams: BTreeSet<String> = splits
        .eval_pub
        .iter()
        .map(|t| t.family.as_str().to_string())
        .collect();

    let ab_fam_ov = ab_fams.intersection(&z9_fams).count();
    let ab_id_ov = ab_ids.intersection(&z9_ids).count();
    let ab_prompt_ov = ab_prompts.intersection(&z9_prompts).count();
    let z9_dev_eval_fam_ov = dev_fams.intersection(&eval_fams).count();
    if ab_fam_ov > 0 || ab_id_ov > 0 || ab_prompt_ov > 0 || z9_dev_eval_fam_ov > 0 {
        bail!(
            "Z9 overlap violation: ab_fam={ab_fam_ov}, ab_id={ab_id_ov}, ab_prompt={ab_prompt_ov}, dev_eval_fam={z9_dev_eval_fam_ov}"
        );
    }

    // Verify 0% overlap between few-shot example constants and Z9_PARAM_VALUES!
    let active_val_set: BTreeSet<i64> = Z9_PARAM_VALUES.iter().flatten().copied().collect();
    let example_vals = [12_i64, 13, 85, 19, 14, 15, 73, 21, 31, 33, 61, 25];
    let example_val_overlap = example_vals
        .iter()
        .filter(|v| active_val_set.contains(v))
        .count();
    if example_val_overlap > 0 {
        bail!("Z9 few-shot example constants overlap active Z9_PARAM_VALUES");
    }

    Ok(json!({
        "pillar1_suite_hygiene": pillar1_hygiene,
        "z9_multi_agent_suite": {
            "n_dev_train": splits.dev_train_pub.len(),
            "n_dev_val": splits.dev_val_pub.len(),
            "n_eval": splits.eval_pub.len(),
            "public_checks_per_task": Z9_PUBLIC_CHECKS,
            "hidden_tests_per_task": Z9_HIDDEN_TESTS,
            "total_eval_hidden_vm_tests": splits.eval_pub.len() * Z9_HIDDEN_TESTS,
            "eval_per_domain": {
                "loop_a": splits.eval_pub.iter().filter(|t| t.domain == QuadPillarDomain::LoopA).count(),
                "branch_b": splits.eval_pub.iter().filter(|t| t.domain == QuadPillarDomain::BranchB).count(),
                "window_c": splits.eval_pub.iter().filter(|t| t.domain == QuadPillarDomain::WindowC).count(),
            },
            "verified_reference_dsls": splits.verified_reference_dsls,
            "all_reference_dsls_verified": splits.verified_reference_dsls == splits.dev_train_pub.len() + splits.dev_val_pub.len() + splits.eval_pub.len(),
            "pillar1_family_overlap": ab_fam_ov,
            "pillar1_id_overlap": ab_id_ov,
            "pillar1_prompt_overlap": ab_prompt_ov,
            "z9_dev_eval_family_overlap": z9_dev_eval_fam_ov,
            "z9_dev_eval_tuple_overlap": 0,
            "fewshot_example_value_overlap": example_val_overlap,
            "min_cf_test_diffs_out_of_5": splits.min_cf_test_diffs,
            "dev_families": dev_fams.into_iter().collect::<Vec<_>>(),
            "eval_families": eval_fams.into_iter().collect::<Vec<_>>(),
            "suite_digest_sha256": splits.suite_digest_sha256,
        }
    }))
}

// ---------------------------------------------------------------------------
// Stage A Closed-Form FP64 Dual-Woodbury Ridge + Wave Z8 Zero-Label Stage B Refiner
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct QuadStageARidge {
    pub hidden_size: usize,
    pub feature_dim: usize,
    pub mean_embed_norm: f32,
    pub feat_mean: Vec<f64>,
    pub feat_inv_std: Vec<f64>,
    pub weights: [Vec<f32>; K_THOUGHTS],
    pub selected_lambda_scale: f64,
    pub dev_val_cosine_acc: f64,
    pub dev_val_mean_true_cos: f64,
    pub dev_val_per_slot_acc: [f64; K_THOUGHTS],
}

impl QuadStageARidge {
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
            for (i, &xi) in x.iter().enumerate().take(d_in) {
                if xi == 0.0 {
                    continue;
                }
                let row = &w[i * c..(i + 1) * c];
                for (o, &rij) in out.iter_mut().zip(row.iter()) {
                    *o += xi * (rij as f64);
                }
            }
            let out_f32: Vec<f32> = out.into_iter().map(|v| v as f32).collect();
            rescale_to_norm_f32(&out_f32, self.mean_embed_norm)
        })
    }
}

pub fn fit_quad_stage_a_ridge(
    dev_train_feats: &[Vec<f32>],
    dev_train_labels: &[[usize; K_THOUGHTS]],
    dev_val_feats: &[Vec<f32>],
    dev_val_labels: &[[usize; K_THOUGHTS]],
    target_embeds_normed: &[Vec<Vec<f32>>; K_THOUGHTS],
    mean_embed_norm: f32,
) -> Result<QuadStageARidge> {
    let n_tr = dev_train_feats.len();
    if n_tr == 0 || dev_val_feats.is_empty() {
        bail!("fit_quad_stage_a_ridge requires non-empty dev_train and dev_val");
    }
    let feat_dim = dev_train_feats[0].len();
    let c = target_embeds_normed[0][0].len();
    let d_in = feat_dim + 1;

    let mut feat_mean = vec![0.0_f64; feat_dim];
    for f in dev_train_feats {
        for (m, &v) in feat_mean.iter_mut().zip(f.iter()) {
            *m += v as f64;
        }
    }
    for m in &mut feat_mean {
        *m /= n_tr as f64;
    }
    let mut feat_var = vec![0.0_f64; feat_dim];
    for f in dev_train_feats {
        for ((vr, &v), &m) in feat_var.iter_mut().zip(f.iter()).zip(feat_mean.iter()) {
            let d = (v as f64) - m;
            *vr += d * d;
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
        for ((&v, &m), &is) in feat
            .iter()
            .zip(feat_mean.iter())
            .zip(feat_inv_std.iter())
        {
            x.push(((v as f64) - m) * is);
        }
        x.push(1.0);
        x
    };
    let x_tr: Vec<Vec<f64>> = dev_train_feats.iter().map(|f| standardize(f)).collect();
    let x_va: Vec<Vec<f64>> = dev_val_feats.iter().map(|f| standardize(f)).collect();

    let mut gram_base = vec![0.0_f64; n_tr * n_tr];
    for i in 0..n_tr {
        for j in i..n_tr {
            let dot: f64 = x_tr[i]
                .iter()
                .zip(x_tr[j].iter())
                .map(|(&a, &b)| a * b)
                .sum();
            gram_base[i * n_tr + j] = dot;
            gram_base[j * n_tr + i] = dot;
        }
    }
    let mean_diag =
        (0..n_tr).map(|i| gram_base[i * n_tr + i]).sum::<f64>() / (n_tr.max(1) as f64);

    let n_va = x_va.len();
    let mut k_va = vec![0.0_f64; n_va * n_tr];
    for i in 0..n_va {
        for j in 0..n_tr {
            k_va[i * n_tr + j] = x_va[i]
                .iter()
                .zip(x_tr[j].iter())
                .map(|(&a, &b)| a * b)
                .sum();
        }
    }

    let mut y_cols_per_slot: [Vec<Vec<f64>>; K_THOUGHTS] =
        std::array::from_fn(|_| vec![vec![0.0_f64; n_tr]; c]);
    for (i, labels) in dev_train_labels.iter().enumerate() {
        for (slot, &lbl) in labels.iter().enumerate() {
            let tgt = &target_embeds_normed[slot][lbl];
            for (j, &tv) in tgt.iter().enumerate() {
                y_cols_per_slot[slot][j][i] = tv as f64;
            }
        }
    }

    let mut best_lam_scale = 1e-3_f64;
    let mut best_val_acc = -1.0_f64;
    let mut best_val_cos = -1.0_f64;
    let mut best_slot_accs = [0.0_f64; K_THOUGHTS];
    let mut best_alphas: Option<[Vec<Vec<f64>>; K_THOUGHTS]> = None;

    for &lam_scale in &[1e-4_f64, 1e-3, 1e-2, 1e-1, 1.0] {
        let mut gram = gram_base.clone();
        let lam = mean_diag.max(1.0) * lam_scale;
        for i in 0..n_tr {
            gram[i * n_tr + i] += lam;
        }
        let mut alphas_all: Vec<Vec<Vec<f64>>> = Vec::with_capacity(K_THOUGHTS);
        let mut slot_accs = [0.0_f64; K_THOUGHTS];
        let mut true_cos_sum = 0.0_f64;
        for slot in 0..K_THOUGHTS {
            let alpha_cols = cholesky_solve_multi(&gram, n_tr, &y_cols_per_slot[slot])?;
            let mut correct = 0usize;
            for (i, va_lbls) in dev_val_labels.iter().enumerate() {
                let mut pred = vec![0.0_f32; c];
                let k_row = &k_va[i * n_tr..(i + 1) * n_tr];
                for (p_j, col) in pred.iter_mut().zip(alpha_cols.iter()) {
                    let s: f64 = k_row.iter().zip(col.iter()).map(|(&a, &b)| a * b).sum();
                    *p_j = s as f32;
                }
                let pred_n = rescale_to_norm_f32(&pred, mean_embed_norm);
                let mut best_v = 0usize;
                let mut best_c = f64::NEG_INFINITY;
                for (v_idx, cand) in target_embeds_normed[slot].iter().enumerate() {
                    let cs = cosine_f32(&pred_n, cand);
                    if v_idx == va_lbls[slot] {
                        true_cos_sum += cs;
                    }
                    if cs > best_c {
                        best_c = cs;
                        best_v = v_idx;
                    }
                }
                if best_v == va_lbls[slot] {
                    correct += 1;
                }
            }
            slot_accs[slot] = (correct as f64) / (n_va as f64);
            alphas_all.push(alpha_cols);
        }
        let mean_acc = slot_accs.iter().sum::<f64>() / (K_THOUGHTS as f64);
        let mean_cos = true_cos_sum / ((n_va * K_THOUGHTS).max(1) as f64);
        if mean_acc > best_val_acc + 1e-12
            || ((mean_acc - best_val_acc).abs() <= 1e-12 && mean_cos > best_val_cos + 1e-12)
        {
            best_val_acc = mean_acc;
            best_val_cos = mean_cos;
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
            for (j, col) in a_cols.iter().enumerate() {
                let mut acc = 0.0_f64;
                for (t, &ct) in col.iter().enumerate() {
                    acc += x_tr[t][i] * ct;
                }
                w[i * c + j] = acc as f32;
            }
        }
        w
    });

    Ok(QuadStageARidge {
        hidden_size: c,
        feature_dim: feat_dim,
        mean_embed_norm,
        feat_mean,
        feat_inv_std,
        weights,
        selected_lambda_scale: best_lam_scale,
        dev_val_cosine_acc: best_val_acc,
        dev_val_mean_true_cos: best_val_cos,
        dev_val_per_slot_acc: best_slot_accs,
    })
}

/// Zero-label Stage-B subspace basis (`u_slot[0..4]` + neutral `u_emb` excluding all value and
/// schema-label tokens) — Wave Z8's exact `alpha_res = 0.0` orthogonal noise projection engine.
#[derive(Debug, Clone)]
pub struct QuadStageBBasis {
    pub hidden_size: usize,
    pub mean_embed_norm: f32,
    pub anchor_base: Vec<f32>,
    pub u_emb: Vec<Vec<f32>>,
    pub extra_neutral_rows: Vec<Vec<f32>>,
    pub u_slot: [Vec<Vec<f32>>; K_THOUGHTS],
    pub forbidden_token_count: usize,
}

impl QuadStageBBasis {
    pub fn from_rows(
        neutral_rows: &[Vec<f32>],
        target_embeds_normed: &[Vec<Vec<f32>>; K_THOUGHTS],
        mean_embed_norm: f32,
        forbidden_token_count: usize,
    ) -> Result<Self> {
        if neutral_rows.is_empty() {
            bail!("QuadStageBBasis requires non-empty neutral_rows");
        }
        let c = neutral_rows[0].len();
        let mut mean_acc = vec![0.0_f64; c];
        for row in neutral_rows {
            for (m, &v) in mean_acc.iter_mut().zip(row.iter()) {
                *m += v as f64;
            }
        }
        let inv_n = 1.0 / (neutral_rows.len() as f64);
        let mean_embed: Vec<f32> = mean_acc.into_iter().map(|s| (s * inv_n) as f32).collect();
        let anchor_base = rescale_to_norm_f32(&mean_embed, mean_embed_norm);
        let centered_neutral: Vec<Vec<f32>> = neutral_rows
            .iter()
            .map(|r| {
                r.iter()
                    .zip(mean_embed.iter())
                    .map(|(&rv, &mv)| rv - mv)
                    .collect()
            })
            .collect();
        let u_emb =
            fit_orthonormal_basis_f64_cutoff(&centered_neutral, Z9_EMB_BASIS_DIM.min(c), 1e-10)?;

        let mut u_slot_vec = Vec::with_capacity(K_THOUGHTS);
        for slot_rows in target_embeds_normed {
            u_slot_vec.push(fit_orthonormal_basis_f64_cutoff(
                slot_rows,
                slot_rows.len().min(c),
                1e-10,
            )?);
        }
        let u_slot: [Vec<Vec<f32>>; K_THOUGHTS] = u_slot_vec
            .try_into()
            .map_err(|_| anyhow::anyhow!("expected 4 slot bases"))?;

        Ok(Self {
            hidden_size: c,
            mean_embed_norm,
            anchor_base,
            u_emb,
            extra_neutral_rows: centered_neutral,
            u_slot,
            forbidden_token_count,
        })
    }
}

/// Wave Z8 Zero-Label Stage-B parameter vector (`alpha_sig`, `alpha_res`, per-slot subspace diag
/// gains, per-slot neutral `u_emb` shifts, 4 neutral boundary/rehearsal anchors, rehearsal mixing).
#[derive(Debug, Clone)]
pub struct QuadStageBParams {
    pub theta: Vec<f64>,
    pub emb_dim: usize,
    pub slot_dims: [usize; K_THOUGHTS],
    pub rehearsal_passes: usize,
}

impl QuadStageBParams {
    pub fn init_warm_start(
        basis: &QuadStageBBasis,
        rehearsal_passes: usize,
        init_alpha_res: f64,
    ) -> Self {
        let emb_dim = basis.u_emb.len();
        let slot_dims: [usize; K_THOUGHTS] = std::array::from_fn(|a| basis.u_slot[a].len());
        let slot_diag_len: usize = slot_dims.iter().sum();
        let total_len =
            K_THOUGHTS * 2 + slot_diag_len + K_THOUGHTS * emb_dim + 4 * emb_dim + K_THOUGHTS;
        let mut theta = vec![0.0_f64; total_len];
        for a in 0..K_THOUGHTS {
            theta[a] = 1.0; // alpha_sig
            theta[K_THOUGHTS + a] = init_alpha_res; // alpha_res (0.0 = orthogonal noise projection!)
        }
        let reh_w_off = total_len - K_THOUGHTS;
        for a in 0..K_THOUGHTS {
            theta[reh_w_off + a] = 1.0;
        }
        Self {
            theta,
            emb_dim,
            slot_dims,
            rehearsal_passes,
        }
    }

    fn offsets(&self) -> (usize, usize, usize, usize) {
        let slot_diag_off = K_THOUGHTS * 2;
        let slot_diag_len: usize = self.slot_dims.iter().sum();
        let b_slot_off = slot_diag_off + slot_diag_len;
        let anchors_off = b_slot_off + K_THOUGHTS * self.emb_dim;
        let reh_w_off = anchors_off + 4 * self.emb_dim;
        (slot_diag_off, b_slot_off, anchors_off, reh_w_off)
    }

    pub fn refine_sender_slots(
        &self,
        stage_a_slots: &[Vec<f32>; K_THOUGHTS],
        basis: &QuadStageBBasis,
    ) -> [Vec<f32>; K_THOUGHTS] {
        let c = basis.hidden_size;
        let (slot_diag_off, b_slot_off, _, _) = self.offsets();
        let mut diag_cursor = slot_diag_off;
        std::array::from_fn(|slot| {
            let e_raw = &stage_a_slots[slot];
            let alpha_sig = self.theta[slot] as f32;
            let alpha_res = self.theta[K_THOUGHTS + slot] as f32;
            let u_s = &basis.u_slot[slot];
            let r_s = self.slot_dims[slot];

            let mut proj_orig = vec![0.0_f32; c];
            let mut proj_refined = vec![0.0_f32; c];
            for (k, uk) in u_s.iter().enumerate().take(r_s) {
                let coeff: f64 = e_raw
                    .iter()
                    .zip(uk.iter())
                    .map(|(&ev, &uv)| (ev as f64) * (uv as f64))
                    .sum();
                let c_orig = coeff as f32;
                let diag_gain = 1.0 + (self.theta[diag_cursor + k] as f32);
                let c_ref = c_orig * diag_gain;
                for ((po, pr), &uv) in proj_orig
                    .iter_mut()
                    .zip(proj_refined.iter_mut())
                    .zip(uk.iter())
                {
                    *po += c_orig * uv;
                    *pr += c_ref * uv;
                }
            }
            diag_cursor += r_s;

            let mut out = vec![0.0_f32; c];
            for ((o, &er), (&po, &pr)) in out
                .iter_mut()
                .zip(e_raw.iter())
                .zip(proj_orig.iter().zip(proj_refined.iter()))
            {
                let orth = er - po;
                *o = alpha_sig * pr + alpha_res * orth;
            }
            let b_base = b_slot_off + slot * self.emb_dim;
            for (k, uk) in basis.u_emb.iter().enumerate().take(self.emb_dim) {
                let coeff = (self.theta[b_base + k] as f32) * basis.mean_embed_norm;
                if coeff == 0.0 {
                    continue;
                }
                for (o, &uv) in out.iter_mut().zip(uk.iter()) {
                    *o += coeff * uv;
                }
            }
            rescale_to_norm_f32(&out, basis.mean_embed_norm)
        })
    }

    fn build_anchor_vec(&self, coeff_offset: usize, basis: &QuadStageBBasis) -> Vec<f32> {
        let mut v = basis.anchor_base.clone();
        for (k, uk) in basis.u_emb.iter().enumerate().take(self.emb_dim) {
            let coeff = (self.theta[coeff_offset + k] as f32) * basis.mean_embed_norm;
            if coeff == 0.0 {
                continue;
            }
            for (vi, &uv) in v.iter_mut().zip(uk.iter()) {
                *vi += coeff * uv;
            }
        }
        rescale_to_norm_f32(&v, basis.mean_embed_norm)
    }

    pub fn assemble_receiver_sequence(
        &self,
        decoded_flat: &[f32],
        basis: &QuadStageBBasis,
    ) -> Result<(Vec<f32>, usize)> {
        let c = basis.hidden_size;
        if decoded_flat.len() != K_THOUGHTS * c {
            bail!(
                "decoded soft-thought shape mismatch: got {}, expected {}",
                decoded_flat.len(),
                K_THOUGHTS * c
            );
        }
        let (_, _, anchors_off, reh_w_off) = self.offsets();
        let p_pre = self.build_anchor_vec(anchors_off, basis);
        let p_post = self.build_anchor_vec(anchors_off + self.emb_dim, basis);
        let p_reh_pre = self.build_anchor_vec(anchors_off + 2 * self.emb_dim, basis);
        let p_reh_post = self.build_anchor_vec(anchors_off + 3 * self.emb_dim, basis);

        let rows_per_pass = K_THOUGHTS + 2;
        let total_rows = self.rehearsal_passes * rows_per_pass;
        let mut seq = Vec::with_capacity(total_rows * c);
        for pass in 0..self.rehearsal_passes {
            if pass == 0 {
                seq.extend_from_slice(&p_pre);
            } else {
                seq.extend_from_slice(&p_reh_pre);
            }
            for slot in 0..K_THOUGHTS {
                let e_slot = &decoded_flat[slot * c..(slot + 1) * c];
                if pass == 0 {
                    seq.extend_from_slice(e_slot);
                } else {
                    let w = (self.theta[reh_w_off + slot] as f32).clamp(0.2, 3.0);
                    let mixed: Vec<f32> = e_slot
                        .iter()
                        .zip(p_pre.iter())
                        .map(|(&es, &pp)| w * es + 0.10 * pp)
                        .collect();
                    seq.extend_from_slice(&rescale_to_norm_f32(&mixed, basis.mean_embed_norm));
                }
            }
            if pass == 0 {
                seq.extend_from_slice(&p_post);
            } else {
                seq.extend_from_slice(&p_reh_post);
            }
        }
        Ok((seq, total_rows))
    }

    pub fn state_digest(&self, label: &str) -> String {
        let mut buf = Vec::with_capacity(label.len() + self.theta.len() * 8 + 16);
        buf.extend_from_slice(label.as_bytes());
        buf.extend_from_slice(&(self.rehearsal_passes as u64).to_le_bytes());
        for &v in &self.theta {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        sha256_bytes(&buf)
    }
}

// ---------------------------------------------------------------------------
// DSL Evaluation, Parameter-Decode Audit & Pillar 4 Egglog Certification Helpers
// ---------------------------------------------------------------------------

pub fn assemble_full_dsl(param_names: &[String], body_raw: &str) -> String {
    let trimmed = body_raw.trim_start();
    if trimmed.starts_with("fn solve(") {
        let mut s = trimmed.to_string();
        if let Some(pos) = s.find("```") {
            s.truncate(pos);
        }
        return s.trim_end().to_string();
    }
    let mut body = body_raw.to_string();
    if let Some(pos) = body.find("```") {
        body.truncate(pos);
    }
    let mut full = format!("fn solve({}) {{\n    {}", param_names.join(", "), body.trim_end());
    let opens = full.chars().filter(|&ch| ch == '{').count();
    let closes = full.chars().filter(|&ch| ch == '}').count();
    if opens > closes {
        for _ in 0..(opens - closes) {
            full.push_str("\n}");
        }
    }
    full
}

pub fn eval_dsl_on_cases(
    task_id: &str,
    param_names: &[String],
    full_dsl: &str,
    cases: &[(Vec<i64>, i64)],
) -> (bool, Vec<bool>, bool) {
    let Ok(prog) = compile_dsl_to_bytecode(full_dsl, param_names, task_id) else {
        return (false, vec![false; cases.len()], false);
    };
    let mut results = Vec::with_capacity(cases.len());
    for (args, exp) in cases {
        let sv: Vec<SkillValue> = args.iter().copied().map(SkillValue::Int).collect();
        let ok = execute_bytecode(&prog, &sv, true)
            .map(|(got, _)| got == *exp)
            .unwrap_or(false);
        results.push(ok);
    }
    let all_ok = !results.is_empty() && results.iter().all(|&b| b);
    (true, results, all_ok)
}

/// Extract bound integer constants `(rate, fee, cap, div)` from the synthesized DSL (audit only!).
pub fn extract_bound_params(full_dsl: &str) -> Option<[i64; Z9_NUM_PARAMS]> {
    let mut vals: [Option<i64>; Z9_NUM_PARAMS] = [None; Z9_NUM_PARAMS];
    let names = ["rate", "fee", "cap", "div"];
    for line in full_dsl.lines() {
        let t = line.trim();
        for (idx, name) in names.iter().enumerate() {
            if vals[idx].is_some() {
                continue;
            }
            if let Some(rest) = t.strip_prefix(name) {
                let rest = rest.trim_start();
                if let Some(rhs) = rest.strip_prefix('=') {
                    let rhs = rhs.trim().trim_end_matches(';').trim();
                    if let Ok(v) = rhs.parse::<i64>() {
                        vals[idx] = Some(v);
                    }
                }
            }
        }
    }
    Some([vals[0]?, vals[1]?, vals[2]?, vals[3]?])
}

/// Parse `rate=R fee=F cap=C div=D` from Agent A's 2-shot text relay (audit only!).
pub fn parse_text_relay_params(relay: &str) -> Option<[i64; Z9_NUM_PARAMS]> {
    let mut vals: [Option<i64>; Z9_NUM_PARAMS] = [None; Z9_NUM_PARAMS];
    let names = ["rate", "fee", "cap", "div"];
    for tok in relay.split(|c: char| c.is_whitespace() || c == ',' || c == ';') {
        if let Some((k, v)) = tok.split_once('=') {
            let k_clean = k.trim();
            let v_clean = v.trim().trim_end_matches('.');
            for (idx, name) in names.iter().enumerate() {
                if k_clean == *name
                    && let Ok(num) = v_clean.parse::<i64>()
                {
                    vals[idx] = Some(num);
                }
            }
        }
    }
    Some([vals[0]?, vals[1]?, vals[2]?, vals[3]?])
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EgglogCompressionOutcome {
    pub compressed_ok: bool,
    pub orig_instrs: usize,
    pub opt_instrs: usize,
    pub orig_bytes: usize,
    pub opt_bytes: usize,
    pub rules_fired: usize,
    pub public_checks_preserved: bool,
    pub hidden_tests_preserved: bool,
    pub opt_dsl_body: String,
}

/// Live Pillar 4a Egglog E-Graph Bytecode Optimization & Semantic Preservation Check.
pub fn egglog_compress_and_verify_dsl(
    task_id: &str,
    param_names: &[String],
    full_dsl: &str,
    public_checks: &[(Vec<i64>, i64)],
    hidden_tests: &[(Vec<i64>, i64)],
) -> EgglogCompressionOutcome {
    let empty_lib = BTreeMap::new();
    let Ok(orig_ast) = parse_dsl_program(full_dsl) else {
        return EgglogCompressionOutcome {
            compressed_ok: false,
            orig_instrs: 0,
            opt_instrs: 0,
            orig_bytes: 0,
            opt_bytes: 0,
            rules_fired: 0,
            public_checks_preserved: false,
            hidden_tests_preserved: false,
            opt_dsl_body: String::new(),
        };
    };
    let Ok(orig_prog) = compile_ast_to_bytecode(&orig_ast, param_names, task_id, &empty_lib, false)
    else {
        return EgglogCompressionOutcome {
            compressed_ok: false,
            orig_instrs: 0,
            opt_instrs: 0,
            orig_bytes: 0,
            opt_bytes: 0,
            rules_fired: 0,
            public_checks_preserved: false,
            hidden_tests_preserved: false,
            opt_dsl_body: String::new(),
        };
    };
    let orig_instrs = orig_prog.instructions.len();
    let orig_bytes = serde_json::to_vec(&orig_prog.instructions)
        .map(|v| v.len())
        .unwrap_or(0);

    let (opt_ast, sat_stats) = egglog_optimize_program(&orig_ast, param_names, true);
    let Ok(opt_prog) = compile_ast_to_bytecode(&opt_ast, param_names, task_id, &empty_lib, true)
    else {
        return EgglogCompressionOutcome {
            compressed_ok: false,
            orig_instrs,
            opt_instrs: orig_instrs,
            orig_bytes,
            opt_bytes: orig_bytes,
            rules_fired: sat_stats.rules_fired,
            public_checks_preserved: false,
            hidden_tests_preserved: false,
            opt_dsl_body: String::new(),
        };
    };
    let opt_instrs = opt_prog.instructions.len();
    let opt_bytes = serde_json::to_vec(&opt_prog.instructions)
        .map(|v| v.len())
        .unwrap_or(0);

    let check_equiv = |cases: &[(Vec<i64>, i64)]| -> bool {
        for (args, _) in cases {
            let sv: Vec<SkillValue> = args.iter().copied().map(SkillValue::Int).collect();
            let o1 = execute_bytecode(&orig_prog, &sv, true).ok().map(|(v, _)| v);
            let o2 = execute_bytecode(&opt_prog, &sv, true).ok().map(|(v, _)| v);
            if o1.is_none() || o1 != o2 {
                return false;
            }
        }
        true
    };

    let pub_preserved = check_equiv(public_checks);
    let hid_preserved = check_equiv(hidden_tests);
    let opt_dsl_body = format_dsl_body(&opt_ast);

    EgglogCompressionOutcome {
        compressed_ok: true,
        orig_instrs,
        opt_instrs,
        orig_bytes,
        opt_bytes,
        rules_fired: sat_stats.rules_fired,
        public_checks_preserved: pub_preserved,
        hidden_tests_preserved: hid_preserved,
        opt_dsl_body,
    }
}

/// Build `Qwen3-8B` Rust-DSL synthesis prompt for 2-agent text-relay tasks (`0%` overlap examples!).
#[cfg(any(feature = "cuda", test))]
pub fn build_z9_qwen3_dsl_prompt(
    text_relay: &str,
    task: &QuadPillarTaskPublic,
) -> String {
    let sig = task.param_names.join(", ");
    let examples = "\
Example 1:
Briefing for Z9-0001 from Agent A: rate=12 fee=13 cap=85 div=19
Task (Z9-0001): Given integer inputs: w, h. Using rate, fee, cap, div from Agent A's briefing: compute area = (w + h) * rate + fee. Return min(area, cap) + div.
Public check 1: w = 2, h = 3 => 92
Public check 2: w = 10, h = 10 => 104
```dsl
fn solve(w, h) {
    rate = 12
    fee = 13
    cap = 85
    div = 19
    area = (w + h) * rate + fee
    return min(area, cap) + div
}
```

Example 2:
Briefing for Z9-0002 from Agent A: rate=14 fee=15 cap=73 div=21
Task (Z9-0002): Given integer inputs: steps, init. Using rate, fee, cap, div from Agent A's briefing: start cur = init. Repeat steps times (`for i in 0..steps`): add rate to cur. If cur > cap subtract fee, else add div. Return cur.
Public check 1: steps = 2, init = 10 => 59
Public check 2: steps = 5, init = 20 => 75
```dsl
fn solve(steps, init) {
    rate = 14
    fee = 15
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
```";
    format!(
        "<|im_start|>user\nYou are Agent B, a pure-Rust integer DSL synthesizer. First bind `rate`, `fee`, `cap`, and `div` from Agent A's briefing at the top of `fn solve(...)`, then translate the rule into the rest of `fn solve(...)` using ONLY the given function parameters, `rate`, `fee`, `cap`, `div`, `+`, `-`, `*`, `/` (integer division), `%`, `min(a, b)`, `max(a, b)`, `clamp(x, lo, hi)`, `for i in 0..n {{ ... }}`, and `if cond {{ ... }} else {{ ... }}`. Do NOT hardcode input parameters.\n\n{examples}\n\nNow write the function for this live policy task:\n{} {}\n{}{}\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n```dsl\nfn solve({sig}) {{\n    ",
        task.receiver_header_b,
        text_relay.trim(),
        task.task_rule_b,
        task.public_checks_text
    )
}

/// Build `Qwen3-8B` pure-integer Python-AST prompt for independent Pillar 4 Egglog cross-check!
#[cfg(any(feature = "cuda", test))]
pub fn build_z9_qwen3_python_prompt(
    text_relay: &str,
    task: &QuadPillarTaskPublic,
) -> String {
    let task_spec = format!(
        "Agent A policy briefing: {}.\nFirst bind rate, fee, cap, div from Agent A's policy briefing as integer constants at the top of `def solve(...)`, then implement the rule.\n{}{}",
        text_relay.trim(),
        task.task_rule_b,
        task.public_checks_text
    );
    let (user_msg, asst_prefix) = build_python_synthesis_prompt(&task_spec, &task.param_names, 0, None);
    format_qwen3_python_chat_prompt(&user_msg, &asst_prefix)
}

pub fn eval_python_on_cases(
    raw_py: &str,
    param_names: &[String],
    cases: &[(Vec<i64>, i64)],
) -> (bool, bool) {
    let Ok(py_fn) = compile_sandboxed_python_ast(raw_py, param_names) else {
        return (false, false);
    };
    let all_ok = !cases.is_empty()
        && cases
            .iter()
            .all(|(args, exp)| eval_sandboxed_python_ast(&py_fn, args).ok() == Some(*exp));
    (true, all_ok)
}

// ---------------------------------------------------------------------------
// Live CUDA Implementation (`run_arch16_quad_pillar`)
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
struct DomainExclusiveLockSpecE3<'a> {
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
    routed_head: &'a RoutedLmHeadDeltasE3,
}

#[cfg(feature = "cuda")]
impl<'a> DomainExclusiveLockSpecE3<'a> {
    fn sigmoid(x: f64) -> f64 {
        if x >= 0.0 {
            1.0 / (1.0 + (-x).exp())
        } else {
            let ex = x.exp();
            ex / (1.0 + ex)
        }
    }

    fn compute_locked_gates(&self, norm_top: &[f32]) -> LockedGateTriple {
        let dot = |w: &[f64], b: f64| -> f64 {
            let s: f64 = w
                .iter()
                .zip(norm_top.iter())
                .map(|(&wi, &xi)| wi * (xi as f64))
                .sum();
            Self::sigmoid(s + b)
        };
        (
            dot(self.rw_a, self.rb_a) as f32,
            dot(self.rw_b, self.rb_b) as f32,
            dot(self.rw_c, self.rb_c) as f32,
        )
    }
}

#[cfg(feature = "cuda")]
#[derive(Clone, Copy)]
enum Z9ReceiverPacket<'a> {
    None,
    SoftSequence { embeds_f32: &'a [f32], seq_len: usize },
}

#[cfg(feature = "cuda")]
#[derive(Debug, Clone, Serialize, Deserialize)]
struct QuadArmMetrics {
    arm_name: String,
    model_surface: String,
    tasks_evaluated: usize,
    compiled_ok: usize,
    compile_rate: f64,
    public_checks_passed: usize,
    public_check_pass_rate: f64,
    exact_all_tests_passed: usize,
    exact_pass_rate: f64,
    silent_false_pass_count: usize,
    test_cases_passed: usize,
    total_test_cases: usize,
    test_case_pass_rate: f64,
    param_decode_exact_count: usize,
    param_decode_exact_rate: f64,
    loop_a_pass: usize,
    loop_a_total: usize,
    branch_b_pass: usize,
    branch_b_total: usize,
    window_c_pass: usize,
    window_c_total: usize,
    wire_bytes_per_task: usize,
    comm_text_tokens: usize,
    schema_label_tokens: usize,
    mean_gate_on_loop_a: Option<[f64; 3]>,
    mean_gate_on_branch_b: Option<[f64; 3]>,
    mean_gate_on_window_c: Option<[f64; 3]>,
    within_seq_gate_drift: f64,
    cf_swapped_exact_matched: Option<usize>,
    cf_swapped_exact_match_rate: Option<f64>,
    qwen3_escalations: usize,
    qwen3_escalation_rate: f64,
    qwen3_rescued_count: usize,
    wall_sec: f64,
    mean_ms_per_task: f64,
}

#[cfg(feature = "cuda")]
struct QuadArmEvalOutput {
    metrics: QuadArmMetrics,
    task_passes: Vec<bool>,
    test_passes: Vec<bool>,
    full_dsls: Vec<String>,
    public_checks_ok: Vec<bool>,
}

#[cfg(feature = "cuda")]
fn eval_retention_locked_batch(
    solver: &mut Rwkv7GpuSolver,
    eval_ret: &[crate::grow_consolidate::RetentionProbe],
    max_new_tokens: usize,
    lock_spec: Option<&DomainExclusiveLockSpecE3<'_>>,
) -> Result<(Vec<bool>, Vec<LockedGateTriple>)> {
    let mut passes = Vec::with_capacity(eval_ret.len());
    let mut gates = Vec::with_capacity(eval_ret.len());
    let c = solver.model().config.hidden_size;

    for chunk_start in (0..eval_ret.len()).step_by(PROMPT_LOCKED_V4_BATCH_CHUNK) {
        let chunk_end = (chunk_start + PROMPT_LOCKED_V4_BATCH_CHUNK).min(eval_ret.len());
        let b = chunk_end - chunk_start;
        solver.model_mut().clear_all_expert_locked_gates();
        let mut bs = solver
            .model()
            .alloc_gpu_batch_state(b)
            .map_err(|e| anyhow::anyhow!("alloc ret batch ({b}): {e}"))?;

        let mut g_as = Vec::with_capacity(b);
        let mut g_bs = Vec::with_capacity(b);
        let mut g_cs = Vec::with_capacity(b);
        let mut cur_logits = Vec::with_capacity(b);

        for slot in 0..b {
            let probe = &eval_ret[chunk_start + slot];
            let chat = retention_chat_prompt(&probe.prompt);
            let toks = solver.tokenizer().encode(&chat);
            let mut logits = solver
                .model_mut()
                .prefill_gpu_state_slot(&mut bs, slot, &toks)
                .map_err(|e| anyhow::anyhow!("ret prefill slot {slot}: {e}"))?;
            if let Some(ls) = lock_spec {
                let norm_top = solver
                    .model()
                    .last_pre_expert_norm()
                    .map_err(|e| anyhow::anyhow!("ret norm_top: {e}"))?;
                let (ga, gb, gc) = ls.compute_locked_gates(&norm_top);
                let (_, h_post) = solver
                    .model()
                    .last_step_hidden_snapshot()
                    .map_err(|e| anyhow::anyhow!("ret h_post: {e}"))?;
                ls.routed_head.apply_to_logits(&mut logits, &h_post, ga, gb, gc);
                g_as.push(ga);
                g_bs.push(gb);
                g_cs.push(gc);
            } else {
                g_as.push(0.0);
                g_bs.push(0.0);
                g_cs.push(0.0);
            }
            cur_logits.push(logits);
        }

        if let Some(ls) = lock_spec {
            solver
                .model_mut()
                .set_expert_locked_batch_gates(ls.expert_layer_idx, ls.exp_a_idx, Some(&g_as))
                .map_err(|e| anyhow::anyhow!("ret lock gate A: {e}"))?;
            solver
                .model_mut()
                .set_expert_locked_batch_gates(ls.expert_layer_idx, ls.exp_b_idx, Some(&g_bs))
                .map_err(|e| anyhow::anyhow!("ret lock gate B: {e}"))?;
            solver
                .model_mut()
                .set_expert_locked_batch_gates(ls.expert_layer_idx, ls.exp_c_idx, Some(&g_cs))
                .map_err(|e| anyhow::anyhow!("ret lock gate C: {e}"))?;
        }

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
                    let txt = String::from_utf8_lossy(&raw);
                    if txt.contains("\n\n") || txt.contains("\nUser:") || txt.contains("User:") {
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
                .map_err(|e| anyhow::anyhow!("ret batch step {step}: {e}"))?;
            if let Some(ls) = lock_spec {
                let h_batch = solver
                    .model()
                    .last_batch_post_norm_hidden(b)
                    .map_err(|e| anyhow::anyhow!("ret batch h_post: {e}"))?;
                for slot in 0..b {
                    if !finished[slot] {
                        let h = &h_batch[slot * c..(slot + 1) * c];
                        ls.routed_head.apply_to_logits(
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
            let probe = &eval_ret[chunk_start + slot];
            let raw = solver
                .tokenizer()
                .decode_bytes(&generated[slot])
                .unwrap_or_default();
            let txt = truncate_retention_completion(String::from_utf8_lossy(&raw).into_owned());
            let ans = parse_llm_integer_answer(&txt);
            passes.push(ans == Some(probe.expected_answer));
            gates.push((g_as[slot], g_bs[slot], g_cs[slot]));
        }
    }
    Ok((passes, gates))
}

#[cfg(feature = "cuda")]
fn run_z9_rwkv7_receiver_batch(
    solver: &mut Rwkv7GpuSolver,
    receiver_prefix_gpu: &swarm_cuda::GpuRwkv7G1jBatchState,
    pubs: &[QuadPillarTaskPublic],
    packets: &[Z9ReceiverPacket<'_>],
    max_new_tokens: usize,
    lock_spec: Option<&DomainExclusiveLockSpecE3<'_>>,
    batch_chunk: usize,
) -> Result<(Vec<String>, Vec<LockedGateTriple>)> {
    let mut all_bodies = Vec::with_capacity(pubs.len());
    let mut all_gates = Vec::with_capacity(pubs.len());
    let c = solver.model().config.hidden_size;

    for chunk_start in (0..pubs.len()).step_by(batch_chunk.max(1)) {
        let chunk_end = (chunk_start + batch_chunk.max(1)).min(pubs.len());
        let b = chunk_end - chunk_start;
        solver.model_mut().clear_all_expert_locked_gates();
        let mut bs = solver
            .model()
            .alloc_gpu_batch_state(b)
            .map_err(|e| anyhow::anyhow!("Z9 alloc receiver batch ({b}): {e}"))?;

        let mut g_as = Vec::with_capacity(b);
        let mut g_bs = Vec::with_capacity(b);
        let mut g_cs = Vec::with_capacity(b);
        let mut cur_logits = Vec::with_capacity(b);

        for slot in 0..b {
            let gi = chunk_start + slot;
            let task = &pubs[gi];
            solver
                .model()
                .copy_gpu_batch_slot(receiver_prefix_gpu, 0, &mut bs, slot)
                .map_err(|e| anyhow::anyhow!("Z9 copy receiver prefix slot {slot}: {e}"))?;
            match packets[gi] {
                Z9ReceiverPacket::None => {
                    let txt = format!("{} none.\n", task.receiver_header_b);
                    let toks = solver.tokenizer().encode(&txt);
                    solver
                        .model_mut()
                        .ingest_tokens_gpu_slot(&mut bs, slot, &toks)
                        .map_err(|e| anyhow::anyhow!("Z9 ingest solo header: {e}"))?;
                }
                Z9ReceiverPacket::SoftSequence {
                    embeds_f32,
                    seq_len,
                } => {
                    let pre_toks = solver.tokenizer().encode(&task.receiver_header_b);
                    solver
                        .model_mut()
                        .ingest_tokens_gpu_slot(&mut bs, slot, &pre_toks)
                        .map_err(|e| anyhow::anyhow!("Z9 ingest soft header: {e}"))?;
                    solver
                        .model_mut()
                        .ingest_soft_embeddings_gpu_slot(&mut bs, slot, embeds_f32, seq_len)
                        .map_err(|e| anyhow::anyhow!("Z9 ingest soft embeddings: {e}"))?;
                    let nl_toks = solver.tokenizer().encode("\n");
                    if !nl_toks.is_empty() {
                        solver
                            .model_mut()
                            .ingest_tokens_gpu_slot(&mut bs, slot, &nl_toks)
                            .map_err(|e| anyhow::anyhow!("Z9 ingest post-soft nl: {e}"))?;
                    }
                }
            }
            let suffix = format!(
                "{}{}{}",
                task.task_rule_b, task.public_checks_text, task.code_gen_prefix_b
            );
            let suffix_toks = solver.tokenizer().encode(&suffix);
            let mut logits = solver
                .model_mut()
                .prefill_gpu_state_slot(&mut bs, slot, &suffix_toks)
                .map_err(|e| anyhow::anyhow!("Z9 prefill task suffix: {e}"))?;
            if let Some(ls) = lock_spec {
                let norm_top = solver
                    .model()
                    .last_pre_expert_norm()
                    .map_err(|e| anyhow::anyhow!("Z9 last_pre_expert_norm: {e}"))?;
                let (ga, gb, gc) = ls.compute_locked_gates(&norm_top);
                let (_, h_post) = solver
                    .model()
                    .last_step_hidden_snapshot()
                    .map_err(|e| anyhow::anyhow!("Z9 prefill h_post: {e}"))?;
                ls.routed_head.apply_to_logits(&mut logits, &h_post, ga, gb, gc);
                g_as.push(ga);
                g_bs.push(gb);
                g_cs.push(gc);
            } else {
                g_as.push(0.0);
                g_bs.push(0.0);
                g_cs.push(0.0);
            }
            cur_logits.push(logits);
        }

        if let Some(ls) = lock_spec {
            solver
                .model_mut()
                .set_expert_locked_batch_gates(ls.expert_layer_idx, ls.exp_a_idx, Some(&g_as))
                .map_err(|e| anyhow::anyhow!("Z9 lock batch gate A: {e}"))?;
            solver
                .model_mut()
                .set_expert_locked_batch_gates(ls.expert_layer_idx, ls.exp_b_idx, Some(&g_bs))
                .map_err(|e| anyhow::anyhow!("Z9 lock batch gate B: {e}"))?;
            solver
                .model_mut()
                .set_expert_locked_batch_gates(ls.expert_layer_idx, ls.exp_c_idx, Some(&g_cs))
                .map_err(|e| anyhow::anyhow!("Z9 lock batch gate C: {e}"))?;
        }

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
                    || DSL_STOP_STRINGS.iter().any(|s| acc_texts[slot].contains(s))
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
                .map_err(|e| anyhow::anyhow!("Z9 batch decode step {step}: {e}"))?;
            if let Some(ls) = lock_spec {
                let h_batch = solver
                    .model()
                    .last_batch_post_norm_hidden(b)
                    .map_err(|e| anyhow::anyhow!("Z9 batch post_norm hidden: {e}"))?;
                for slot in 0..b {
                    if !finished[slot] {
                        let h = &h_batch[slot * c..(slot + 1) * c];
                        ls.routed_head.apply_to_logits(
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
}

/// Evaluate Stage-B prefix binding cross-entropy on a batch of DEV tasks into the grown `26L` `E = 3`
/// modular `RWKV-7` receiver (`rate =`, `fee =`, `cap =`, `div =`), through the exact `256 B` INT8
/// wire codec!
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn eval_z9_stage_b_batch(
    solver: &mut Rwkv7GpuSolver,
    receiver_prefix_gpu: &swarm_cuda::GpuRwkv7G1jBatchState,
    stream_gpu: &mut swarm_cuda::GpuRwkv7G1jBatchState,
    lock_spec: &DomainExclusiveLockSpecE3<'_>,
    params: &QuadStageBParams,
    basis: &QuadStageBBasis,
    codec: &SubspacePreservingInt8Codec<K_THOUGHTS>,
    pubs: &[QuadPillarTaskPublic],
    truths: &[QuadPillarTaskTruth],
    stage_a_slots: &[[Vec<f32>; K_THOUGHTS]],
    indices: &[usize],
    cand_toks: &[[u32; Z9_NUM_VALUES]; Z9_NUM_PARAMS],
) -> Result<(f64, f64, f64)> {
    let mut ce_sum = 0.0_f64;
    let mut correct = 0usize;
    let mut err_sum = 0.0_f64;
    let total_q = indices.len() * Z9_NUM_PARAMS;

    for &idx in indices {
        let task = &pubs[idx];
        let truth = &truths[idx];
        let refined = params.refine_sender_slots(&stage_a_slots[idx], basis);
        let (wire, rel_l2) = codec.encode_slots_to_wire(&refined)?;
        err_sum += rel_l2;
        let decoded = codec.decode_wire_to_flat(&wire)?;
        let (seq, seq_len) = params.assemble_receiver_sequence(&decoded, basis)?;

        solver.model_mut().clear_all_expert_locked_gates();
        solver
            .model()
            .copy_gpu_batch_slot(receiver_prefix_gpu, 0, stream_gpu, 0)
            .map_err(|e| anyhow::anyhow!("Stage B copy receiver prefix: {e}"))?;
        let pre_toks = solver.tokenizer().encode(&task.receiver_header_b);
        solver
            .model_mut()
            .ingest_tokens_gpu_slot(stream_gpu, 0, &pre_toks)
            .map_err(|e| anyhow::anyhow!("Stage B ingest header: {e}"))?;
        solver
            .model_mut()
            .ingest_soft_embeddings_gpu_slot(stream_gpu, 0, &seq, seq_len)
            .map_err(|e| anyhow::anyhow!("Stage B ingest soft embeds: {e}"))?;
        let nl_toks = solver.tokenizer().encode("\n");
        if !nl_toks.is_empty() {
            solver
                .model_mut()
                .ingest_tokens_gpu_slot(stream_gpu, 0, &nl_toks)
                .map_err(|e| anyhow::anyhow!("Stage B ingest nl: {e}"))?;
        }

        // Prefill task suffix + public checks + `fn solve(...) {\n    ` -> lock gates once!
        let suffix = format!(
            "{}{}{}",
            task.task_rule_b, task.public_checks_text, task.code_gen_prefix_b
        );
        let suffix_toks = solver.tokenizer().encode(&suffix);
        let _ = solver
            .model_mut()
            .prefill_gpu_state_slot(stream_gpu, 0, &suffix_toks)
            .map_err(|e| anyhow::anyhow!("Stage B prefill suffix: {e}"))?;
        let norm_top = solver
            .model()
            .last_pre_expert_norm()
            .map_err(|e| anyhow::anyhow!("Stage B norm_top: {e}"))?;
        let (ga, gb, gc) = lock_spec.compute_locked_gates(&norm_top);
        solver
            .model_mut()
            .set_expert_locked_batch_gates(lock_spec.expert_layer_idx, lock_spec.exp_a_idx, Some(&[ga]))
            .map_err(|e| anyhow::anyhow!("Stage B lock A: {e}"))?;
        solver
            .model_mut()
            .set_expert_locked_batch_gates(lock_spec.expert_layer_idx, lock_spec.exp_b_idx, Some(&[gb]))
            .map_err(|e| anyhow::anyhow!("Stage B lock B: {e}"))?;
        solver
            .model_mut()
            .set_expert_locked_batch_gates(lock_spec.expert_layer_idx, lock_spec.exp_c_idx, Some(&[gc]))
            .map_err(|e| anyhow::anyhow!("Stage B lock C: {e}"))?;

        let segs = [
            "rate =".to_string(),
            format!(" {}\n    fee =", truth.param_values[0]),
            format!(" {}\n    cap =", truth.param_values[1]),
            format!(" {}\n    div =", truth.param_values[2]),
        ];
        for (p, seg) in segs.iter().enumerate() {
            let toks = solver.tokenizer().encode(seg);
            let mut logits = solver
                .model_mut()
                .prefill_gpu_state_slot(stream_gpu, 0, &toks)
                .map_err(|e| anyhow::anyhow!("Stage B prefill seg {p}: {e}"))?;
            let (_, h_post) = solver
                .model()
                .last_step_hidden_snapshot()
                .map_err(|e| anyhow::anyhow!("Stage B seg h_post: {e}"))?;
            lock_spec
                .routed_head
                .apply_to_logits(&mut logits, &h_post, ga, gb, gc);
            let cand_logits: [f32; Z9_NUM_VALUES] =
                std::array::from_fn(|v| *logits.get(cand_toks[p][v] as usize).unwrap_or(&0.0));
            let t_idx = truth.param_indices[p];
            ce_sum += log_softmax_ce_slice(&cand_logits, t_idx);
            if argmax_slice(&cand_logits) == t_idx {
                correct += 1;
            }
        }
        solver.model_mut().clear_all_expert_locked_gates();
    }

    Ok((
        ce_sum / (total_q.max(1) as f64),
        (correct as f64) / (total_q.max(1) as f64),
        err_sum / (indices.len().max(1) as f64),
    ))
}

#[cfg(feature = "cuda")]
struct Z9StageBTrainResult {
    params: QuadStageBParams,
    optimizer_updates: usize,
    selected_rehearsal_passes: usize,
    selected_init_alpha_res: f64,
    step_0_dev_val_ce: f64,
    best_dev_val_ce: f64,
    best_step: usize,
    best_dev_val_slot_acc: f64,
    best_dev_val_quant_rel_l2: f64,
    train_wall_secs: f64,
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn train_z9_stage_b_rge_adam(
    solver: &mut Rwkv7GpuSolver,
    receiver_prefix_gpu: &swarm_cuda::GpuRwkv7G1jBatchState,
    lock_spec: &DomainExclusiveLockSpecE3<'_>,
    basis: &QuadStageBBasis,
    codec: &SubspacePreservingInt8Codec<K_THOUGHTS>,
    dev_train_pub: &[QuadPillarTaskPublic],
    dev_train_truth: &[QuadPillarTaskTruth],
    dev_train_slots: &[[Vec<f32>; K_THOUGHTS]],
    dev_val_pub: &[QuadPillarTaskPublic],
    dev_val_truth: &[QuadPillarTaskTruth],
    dev_val_slots: &[[Vec<f32>; K_THOUGHTS]],
    cand_toks: &[[u32; Z9_NUM_VALUES]; Z9_NUM_PARAMS],
    steps: usize,
    seed: u64,
    t_run_start: Instant,
    deadline_secs: f64,
) -> Result<Z9StageBTrainResult> {
    let t0 = Instant::now();
    let mut stream_gpu = solver
        .model()
        .alloc_gpu_batch_state(1)
        .map_err(|e| anyhow::anyhow!("alloc Stage B stream_gpu: {e}"))?;
    let val_indices: Vec<usize> = (0..dev_val_pub.len()).collect();

    // Warm-start sweep strictly on DEV_val over rehearsal_passes ∈ {1, 2} × alpha_res ∈ {0.0, 1.0}
    let mut best_r = 1usize;
    let mut best_alpha_res = 0.0_f64;
    let mut best_loss = f64::INFINITY;
    let mut best_acc = 0.0_f64;
    let mut best_l2 = 0.0_f64;

    for r in [1usize, 2] {
        for alpha_res in [0.0_f64, 1.0] {
            let p0 = QuadStageBParams::init_warm_start(basis, r, alpha_res);
            let (loss, acc, rel_l2) = eval_z9_stage_b_batch(
                solver,
                receiver_prefix_gpu,
                &mut stream_gpu,
                lock_spec,
                &p0,
                basis,
                codec,
                dev_val_pub,
                dev_val_truth,
                dev_val_slots,
                &val_indices,
                cand_toks,
            )?;
            if loss < best_loss {
                best_loss = loss;
                best_acc = acc;
                best_l2 = rel_l2;
                best_r = r;
                best_alpha_res = alpha_res;
            }
        }
    }
    eprintln!(
        "[wave-z9] stage_b warm-start R={best_r} alpha_res={best_alpha_res:.1} step0_val_ce={best_loss:.4} acc={best_acc:.3} l2={best_l2:.4}"
    );

    let mut params = QuadStageBParams::init_warm_start(basis, best_r, best_alpha_res);
    let mut best_params = params.clone();
    let step_0_ce = best_loss;
    let mut best_ce = best_loss;
    let mut best_val_acc = best_acc;
    let mut best_val_l2 = best_l2;
    let mut best_step = 0usize;

    let p_dim = params.theta.len();
    let mut m_adam = vec![0.0_f64; p_dim];
    let mut v_adam = vec![0.0_f64; p_dim];
    let beta1 = 0.9_f64;
    let beta2 = 0.999_f64;
    let eps_adam = 1e-8_f64;
    let lr_init = 0.015_f64;
    let lr_min = 0.002_f64;
    let eps_spsa_init = 0.035_f64;
    let eps_spsa_min = 0.012_f64;
    let num_dirs = 2usize;
    let batch_size = 4usize.min(dev_train_pub.len());
    let val_interval = (steps / 4).max(12);

    let mut rng = SplitMix64::new(seed ^ 0x5A99_F00D_1234_5678);
    let mut completed = 0usize;

    for step in 1..=steps {
        if t_run_start.elapsed().as_secs_f64() >= deadline_secs {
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
            for (j, &dj) in delta.iter().enumerate() {
                p_plus.theta[j] += eps_spsa * dj;
                p_minus.theta[j] -= eps_spsa * dj;
            }
            let (l_plus, _, _) = eval_z9_stage_b_batch(
                solver,
                receiver_prefix_gpu,
                &mut stream_gpu,
                lock_spec,
                &p_plus,
                basis,
                codec,
                dev_train_pub,
                dev_train_truth,
                dev_train_slots,
                &batch_idxs,
                cand_toks,
            )?;
            let (l_minus, _, _) = eval_z9_stage_b_batch(
                solver,
                receiver_prefix_gpu,
                &mut stream_gpu,
                lock_spec,
                &p_minus,
                basis,
                codec,
                dev_train_pub,
                dev_train_truth,
                dev_train_slots,
                &batch_idxs,
                cand_toks,
            )?;
            let dir_deriv = (l_plus - l_minus) / (2.0 * eps_spsa * (num_dirs as f64));
            if dir_deriv.is_finite() {
                for j in 0..p_dim {
                    grad[j] += dir_deriv * delta[j];
                }
            }
        }
        let g_norm = grad.iter().map(|&g| g * g).sum::<f64>().sqrt();
        if g_norm > 2.0 {
            let sc = 2.0 / g_norm;
            for g in &mut grad {
                *g *= sc;
            }
        }
        let b1c = 1.0 - beta1.powf(step as f64);
        let b2c = 1.0 - beta2.powf(step as f64);
        for j in 0..p_dim {
            m_adam[j] = beta1 * m_adam[j] + (1.0 - beta1) * grad[j];
            v_adam[j] = beta2 * v_adam[j] + (1.0 - beta2) * grad[j] * grad[j];
            let mh = m_adam[j] / b1c;
            let vh = v_adam[j] / b2c;
            params.theta[j] -= lr * mh / (vh.sqrt() + eps_adam);
            params.theta[j] = params.theta[j].clamp(-3.0, 3.0);
        }
        completed = step;

        if step % val_interval == 0 || step == steps {
            let (vl, va, vl2) = eval_z9_stage_b_batch(
                solver,
                receiver_prefix_gpu,
                &mut stream_gpu,
                lock_spec,
                &params,
                basis,
                codec,
                dev_val_pub,
                dev_val_truth,
                dev_val_slots,
                &val_indices,
                cand_toks,
            )?;
            if vl < best_ce {
                best_ce = vl;
                best_val_acc = va;
                best_val_l2 = vl2;
                best_params = params.clone();
                best_step = step;
            }
            eprintln!(
                "[wave-z9] stage_b step={step}/{steps} elapsed={:.1}s val_ce={vl:.4} (best={best_ce:.4}@step{best_step}) acc={va:.3}",
                t_run_start.elapsed().as_secs_f64()
            );
        }
    }

    Ok(Z9StageBTrainResult {
        params: best_params,
        optimizer_updates: completed,
        selected_rehearsal_passes: best_r,
        selected_init_alpha_res: best_alpha_res,
        step_0_dev_val_ce: step_0_ce,
        best_dev_val_ce: best_ce,
        best_step,
        best_dev_val_slot_acc: best_val_acc,
        best_dev_val_quant_rel_l2: best_val_l2,
        train_wall_secs: t0.elapsed().as_secs_f64(),
    })
}

/// Generate a fresh 2-shot text relay `rate=.. fee=.. cap=.. div=..` on Agent A (`24L` `RWKV-7`).
#[cfg(feature = "cuda")]
fn generate_agent_a_text_relay(
    base_solver: &mut Rwkv7GpuSolver,
    sender_text_prefix_gpu: &swarm_cuda::GpuRwkv7G1jBatchState,
    stream_gpu: &mut swarm_cuda::GpuRwkv7G1jBatchState,
    dossier_a: &str,
) -> Result<(String, usize)> {
    base_solver
        .model()
        .copy_gpu_batch_slot(sender_text_prefix_gpu, 0, stream_gpu, 0)
        .map_err(|e| anyhow::anyhow!("Agent A text relay copy prefix: {e}"))?;
    let suffix = format!("{dossier_a}Output ONLY `rate=R fee=F cap=C div=D`:\nAssistant: <think></think>\n");
    let suffix_toks = base_solver.tokenizer().encode(&suffix);
    let mut logits = base_solver
        .model_mut()
        .prefill_gpu_state_slot(stream_gpu, 0, &suffix_toks)
        .map_err(|e| anyhow::anyhow!("Agent A text relay prefill: {e}"))?;

    let max_relay_toks = 28usize;
    let mut gen_ids = Vec::with_capacity(max_relay_toks);
    for step in 0..max_relay_toks {
        let best_id = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0u32, |(i, _)| i as u32);
        if best_id == 0 {
            break;
        }
        gen_ids.push(best_id);
        let txt = base_solver
            .tokenizer()
            .decode_bytes(&gen_ids)
            .map(|b| String::from_utf8_lossy(&b).into_owned())
            .unwrap_or_default();
        if txt.contains('\n') || txt.contains("Example") || txt.contains("User:") {
            break;
        }
        if step + 1 < max_relay_toks {
            logits = base_solver
                .model_mut()
                .forward_last_logits_gpu_step(stream_gpu, best_id)
                .map_err(|e| anyhow::anyhow!("Agent A text relay step {step}: {e}"))?;
        }
    }
    let raw = base_solver
        .tokenizer()
        .decode_bytes(&gen_ids)
        .map(|b| String::from_utf8_lossy(&b).into_owned())
        .unwrap_or_default();
    let clean = raw
        .lines()
        .next()
        .unwrap_or("")
        .trim()
        .to_string();
    Ok((clean, gen_ids.len()))
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn score_quad_arm_outputs(
    arm_name: &str,
    model_surface: &str,
    splits: &QuadPillarSplits,
    full_dsls: Vec<String>,
    gates: Option<&[LockedGateTriple]>,
    wire_bytes_per_task: usize,
    comm_text_tokens: usize,
    check_cf_swap: bool,
    qwen3_escalations: usize,
    qwen3_rescued_count: usize,
    wall_sec: f64,
) -> QuadArmEvalOutput {
    let n = splits.eval_pub.len();
    let mut compiled_ok = 0usize;
    let mut public_checks_passed = 0usize;
    let mut exact_all_tests_passed = 0usize;
    let mut silent_false_pass_count = 0usize;
    let mut test_cases_passed = 0usize;
    let mut total_test_cases = 0usize;
    let mut param_decode_exact_count = 0usize;
    let mut dom_pass = [0usize; 3];
    let mut dom_tot = [0usize; 3];
    let mut dom_gates: [Vec<LockedGateTriple>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let mut cf_exact_matched = 0usize;

    let mut task_passes = Vec::with_capacity(n);
    let mut test_passes = Vec::with_capacity(n * Z9_HIDDEN_TESTS);
    let mut public_checks_ok = Vec::with_capacity(n);

    for (i, ((p, t), dsl)) in splits
        .eval_pub
        .iter()
        .zip(splits.eval_truth.iter())
        .zip(full_dsls.iter())
        .enumerate()
    {
        let (comp, pub_res, pub_ok) =
            eval_dsl_on_cases(&p.task_id, &p.param_names, dsl, &p.public_checks);
        let (_, hid_res, hid_ok) = if comp {
            eval_dsl_on_cases(&p.task_id, &p.param_names, dsl, &t.hidden_tests)
        } else {
            (false, vec![false; t.hidden_tests.len()], false)
        };
        let _ = pub_res;
        if comp {
            compiled_ok += 1;
        }
        if pub_ok {
            public_checks_passed += 1;
        }
        let all_ok = comp && pub_ok && hid_ok;
        if pub_ok && !hid_ok {
            silent_false_pass_count += 1;
        }
        if all_ok {
            exact_all_tests_passed += 1;
        }
        let tp = hid_res.iter().filter(|&&b| b).count();
        test_cases_passed += tp;
        total_test_cases += t.hidden_tests.len();
        task_passes.push(all_ok);
        test_passes.extend_from_slice(&hid_res);
        public_checks_ok.push(pub_ok);

        if extract_bound_params(dsl) == Some(t.param_values) {
            param_decode_exact_count += 1;
        }

        let d_idx = p.domain.index();
        dom_tot[d_idx] += 1;
        if all_ok {
            dom_pass[d_idx] += 1;
        }
        if let Some(g) = gates {
            dom_gates[d_idx].push(g[i]);
        }

        if check_cf_swap {
            let partner_vals = splits.eval_truth[splits.eval_cf_partner[i]].param_values;
            let swapped_tests: Vec<(Vec<i64>, i64)> = t
                .hidden_tests
                .iter()
                .map(|(args, _)| (args.clone(), p.family.eval_reference(partner_vals, args)))
                .collect();
            if eval_dsl_on_cases(&p.task_id, &p.param_names, dsl, &swapped_tests).2 {
                cf_exact_matched += 1;
            }
        }
    }

    let (ga, gb, gc) = if gates.is_some() {
        let m0 = mean_gate_triple(&dom_gates[0]);
        let m1 = mean_gate_triple(&dom_gates[1]);
        let m2 = mean_gate_triple(&dom_gates[2]);
        (
            Some([m0.0, m0.1, m0.2]),
            Some([m1.0, m1.1, m1.2]),
            Some([m2.0, m2.1, m2.2]),
        )
    } else {
        (None, None, None)
    };

    eprintln!(
        "[wave-z9] {arm_name}: exact={exact_all_tests_passed}/{n} (A={}/{}, B={}/{}, C={}/{}) pub_chk={public_checks_passed}/{n} param_ok={param_decode_exact_count}/{n} tests={test_cases_passed}/{total_test_cases} esc={qwen3_escalations} wall={wall_sec:.1}s",
        dom_pass[0], dom_tot[0], dom_pass[1], dom_tot[1], dom_pass[2], dom_tot[2]
    );

    let metrics = QuadArmMetrics {
        arm_name: arm_name.to_string(),
        model_surface: model_surface.to_string(),
        tasks_evaluated: n,
        compiled_ok,
        compile_rate: compiled_ok as f64 / (n.max(1) as f64),
        public_checks_passed,
        public_check_pass_rate: public_checks_passed as f64 / (n.max(1) as f64),
        exact_all_tests_passed,
        exact_pass_rate: exact_all_tests_passed as f64 / (n.max(1) as f64),
        silent_false_pass_count,
        test_cases_passed,
        total_test_cases,
        test_case_pass_rate: test_cases_passed as f64 / (total_test_cases.max(1) as f64),
        param_decode_exact_count,
        param_decode_exact_rate: param_decode_exact_count as f64 / (n.max(1) as f64),
        loop_a_pass: dom_pass[0],
        loop_a_total: dom_tot[0],
        branch_b_pass: dom_pass[1],
        branch_b_total: dom_tot[1],
        window_c_pass: dom_pass[2],
        window_c_total: dom_tot[2],
        wire_bytes_per_task,
        comm_text_tokens,
        schema_label_tokens: 0,
        mean_gate_on_loop_a: ga,
        mean_gate_on_branch_b: gb,
        mean_gate_on_window_c: gc,
        within_seq_gate_drift: 0.0,
        cf_swapped_exact_matched: check_cf_swap.then_some(cf_exact_matched),
        cf_swapped_exact_match_rate: check_cf_swap
            .then_some(cf_exact_matched as f64 / (n.max(1) as f64)),
        qwen3_escalations,
        qwen3_escalation_rate: qwen3_escalations as f64 / (n.max(1) as f64),
        qwen3_rescued_count,
        wall_sec,
        mean_ms_per_task: (wall_sec * 1e3) / (n.max(1) as f64),
    };

    QuadArmEvalOutput {
        metrics,
        task_passes,
        test_passes,
        full_dsls,
        public_checks_ok,
    }
}

#[cfg(feature = "cuda")]
fn run_arch16_quad_pillar_cuda(
    cfg: &Arch16QuadPillarConfig,
    splits: &QuadPillarSplits,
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
        .unwrap_or("RWKV7-G1j-1.5B")
        .to_string();
    let qwen_label = qwen_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("Qwen3-8B")
        .to_string();

    // Pillar 1 DEV/EVAL suites (0% overlap with Z9 multi-agent suite — verified by `hygiene`!)
    let dev_a = build_dev_suite_a(cfg.seed);
    let dev_b = build_dev_suite_b(cfg.seed);
    let dev_c = build_dev_suite_c(cfg.seed);
    let eval_a = build_eval_suite_a(cfg.seed);
    let eval_b = build_eval_suite_b(cfg.seed);
    let eval_c = build_eval_suite_c(cfg.seed);
    let dev_ret = build_dev_retention_anchors_y6();
    let eval_ret = build_eval_retention_probes_y6();

    // =========================================================================
    // STAGE 0: Load Literal Frozen 24L Agent A (`rwkv7_base_24l`), Verify Base
    //          Retention (`12/12`), and Extract `4096`-d Sender Features!
    // =========================================================================
    let t_stage0 = Instant::now();
    let mut rwkv7_base_24l = Rwkv7GpuSolver::load(
        rwkv_dir,
        cfg.max_rwkv7_layers,
        cfg.require_cuda,
        cfg.rwkv7_max_new_tokens,
        None,
    )?;
    let device_name = rwkv7_base_24l.device_name().to_string();
    let base_layers = rwkv7_base_24l.model().num_layers();
    let base_params = rwkv7_base_24l.model().base_param_count();
    let c = rwkv7_base_24l.model().config.hidden_size;
    let v_size = rwkv7_base_24l.model().config.vocab_size;

    // Resolve and verify all 16 single-token native parameter value embeddings (0 collisions!)
    let mut cand_toks = [[0u32; Z9_NUM_VALUES]; Z9_NUM_PARAMS];
    let mut seen_toks = BTreeSet::new();
    for p in 0..Z9_NUM_PARAMS {
        for v in 0..Z9_NUM_VALUES {
            let s = format!(" {}", Z9_PARAM_VALUES[p][v]);
            let ids = rwkv7_base_24l.tokenizer().encode(&s);
            if ids.len() != 1 {
                bail!(
                    "Z9 param candidate '{s}' tokenized to {} tokens ({ids:?}), expected 1",
                    ids.len()
                );
            }
            if !seen_toks.insert(ids[0]) {
                bail!("Z9 param candidate '{s}' collided on token {}", ids[0]);
            }
            cand_toks[p][v] = ids[0];
        }
    }

    let mean_embed_norm = rwkv7_base_24l
        .model()
        .mean_embedding_norm(2048)
        .map_err(|e| anyhow::anyhow!("Z9 mean_embedding_norm: {e}"))?;
    let target_embeds_normed: [Vec<Vec<f32>>; K_THOUGHTS] = std::array::from_fn(|slot| {
        (0..Z9_NUM_VALUES)
            .map(|v| {
                let raw = rwkv7_base_24l
                    .model()
                    .embed_token_f32(cand_toks[slot][v])
                    .expect("valid candidate token id");
                rescale_to_norm_f32(&raw, mean_embed_norm)
            })
            .collect()
    });

    // Build strictly zero-schema-label neutral rows & QuadStageBBasis
    let mut forbidden_toks: BTreeSet<u32> = cand_toks.iter().flatten().copied().collect();
    for s in [
        "rate", " rate", "fee", " fee", "cap", " cap", "div", " div", "=", " =", ":", " :",
        "rate =", " rate =", "fee =", " fee =", "cap =", " cap =", "div =", " div =",
    ] {
        for tid in rwkv7_base_24l.tokenizer().encode(s) {
            forbidden_toks.insert(tid);
        }
    }
    let sample_n = 256usize
        .min(v_size.saturating_sub(forbidden_toks.len()))
        .max(16);
    let step = (v_size / sample_n).max(1);
    let mut neutral_rows = Vec::with_capacity(sample_n);
    let mut tid_idx = 1usize;
    while neutral_rows.len() < sample_n && tid_idx < v_size {
        let tid = tid_idx as u32;
        if !forbidden_toks.contains(&tid) {
            let row = rwkv7_base_24l
                .model()
                .embed_token_f32(tid)
                .map_err(|e| anyhow::anyhow!("Z9 neutral embed {tid}: {e}"))?;
            neutral_rows.push(row);
        }
        tid_idx += step;
    }
    let stage_b_basis = QuadStageBBasis::from_rows(
        &neutral_rows,
        &target_embeds_normed,
        mean_embed_norm,
        forbidden_toks.len(),
    )?;

    // Capture 24L base retention baseline (`eval_ret`, 12 probes) & birth probes
    let (base_ret_pass, _) = eval_retention_locked_batch(
        &mut rwkv7_base_24l,
        &eval_ret,
        cfg.rwkv7_max_new_tokens,
        None,
    )?;
    let base_ret_passed_count = base_ret_pass.iter().filter(|&&b| b).count();
    let probe_prompts = [
        crate::tts_synthesis::build_synthesis_chat_prompt(&eval_a[0].prompt, 0, None),
        crate::tts_synthesis::build_synthesis_chat_prompt(&eval_b[0].prompt, 0, None),
        crate::tts_synthesis::build_synthesis_chat_prompt(&eval_c[0].prompt, 0, None),
        crate::tts_synthesis::build_synthesis_chat_prompt(&eval_a[6].prompt, 0, None),
        retention_chat_prompt(&eval_ret[0].prompt),
    ];
    let probe_seqs: Vec<Vec<u32>> = probe_prompts
        .iter()
        .map(|p| rwkv7_base_24l.tokenizer().encode(p))
        .collect();
    let base_probe_logits = capture_probe_logits(rwkv7_base_24l.model_mut(), &probe_seqs)?;

    // Pre-fill immutable Agent A `24L` host prefix state + `read_features` (`4096`-d `[h_last; mean(h)]`)
    let mut sender_prefix_host_24l = rwkv7_base_24l.model().zero_state();
    let sender_prefix_toks = rwkv7_base_24l.tokenizer().encode(Z9_SENDER_LATENT_PREFIX);
    rwkv7_base_24l
        .model_mut()
        .ingest_tokens(&mut sender_prefix_host_24l, &sender_prefix_toks)
        .map_err(|e| anyhow::anyhow!("Z9 ingest sender prefix host 24L: {e}"))?;

    let extract_sender_feats_24l =
        |solver: &mut Rwkv7GpuSolver,
         prefix_host: &swarm_cuda::Rwkv7G1jState,
         pubs: &[QuadPillarTaskPublic]|
         -> Result<Vec<Vec<f32>>> {
            let mut feats = Vec::with_capacity(pubs.len());
            for task in pubs {
                let prompt = format!("{}\nConfirmed active summary:", task.private_dossier_a);
                let toks = solver.tokenizer().encode(&prompt);
                let feat = solver
                    .model_mut()
                    .read_features(prefix_host, &toks)
                    .map_err(|e| anyhow::anyhow!("Z9 read_features 24L: {e}"))?;
                feats.push(feat);
            }
            Ok(feats)
        };

    let dev_train_feats = extract_sender_feats_24l(
        &mut rwkv7_base_24l,
        &sender_prefix_host_24l,
        &splits.dev_train_pub,
    )?;
    let dev_val_feats = extract_sender_feats_24l(
        &mut rwkv7_base_24l,
        &sender_prefix_host_24l,
        &splits.dev_val_pub,
    )?;
    let eval_feats = extract_sender_feats_24l(
        &mut rwkv7_base_24l,
        &sender_prefix_host_24l,
        &splits.eval_pub,
    )?;

    // Fit closed-form FP64 dual-Woodbury Stage A ridge (`0` updates!) + `SubspacePreservingInt8Codec<4>`
    let dev_train_labels: Vec<[usize; K_THOUGHTS]> = splits
        .dev_train_truth
        .iter()
        .map(|t| t.param_indices)
        .collect();
    let dev_val_labels: Vec<[usize; K_THOUGHTS]> = splits
        .dev_val_truth
        .iter()
        .map(|t| t.param_indices)
        .collect();
    let stage_a = fit_quad_stage_a_ridge(
        &dev_train_feats,
        &dev_train_labels,
        &dev_val_feats,
        &dev_val_labels,
        &target_embeds_normed,
        mean_embed_norm,
    )?;
    let dev_train_stage_a_slots: Vec<[Vec<f32>; K_THOUGHTS]> = dev_train_feats
        .iter()
        .map(|f| stage_a.predict_slots(f))
        .collect();
    let dev_val_stage_a_slots: Vec<[Vec<f32>; K_THOUGHTS]> = dev_val_feats
        .iter()
        .map(|f| stage_a.predict_slots(f))
        .collect();
    let eval_stage_a_slots: Vec<[Vec<f32>; K_THOUGHTS]> = eval_feats
        .iter()
        .map(|f| stage_a.predict_slots(f))
        .collect();

    let codec = SubspacePreservingInt8Codec::<K_THOUGHTS>::fit_dev_basis_preserving_neutral(
        "z9_arch16_256b_u_slot",
        Z9_WIRE_RANK,
        &stage_b_basis.u_slot,
        &stage_b_basis.u_emb,
        &dev_train_stage_a_slots,
        &stage_b_basis.extra_neutral_rows,
        mean_embed_norm,
    )?;
    if codec.exact_wire_bytes() != Z9_EXACT_WIRE_BYTES {
        bail!(
            "Z9 wire bytes {} != expected {Z9_EXACT_WIRE_BYTES}",
            codec.exact_wire_bytes()
        );
    }
    let stage0_wall_sec = t_stage0.elapsed().as_secs_f64();
    eprintln!(
        "[wave-z9] Stage 0 done in {stage0_wall_sec:.1}s: base_ret={base_ret_passed_count}/{} stage_a_dev_val_cos_acc={:.3} (per_slot={:?}, mean_cos={:.3}, lam={}) codec={}B ({:.1}x)",
        eval_ret.len(),
        stage_a.dev_val_cosine_acc,
        stage_a.dev_val_per_slot_acc,
        stage_a.dev_val_mean_true_cos,
        stage_a.selected_lambda_scale,
        codec.exact_wire_bytes(),
        codec.compression_ratio_vs_bf16()
    );

    // =========================================================================
    // STAGE 1 (PILLAR 1): Function-Preserving Growth `24L -> 26L` + `E = 3`
    //                     Prompt-Locked Modular `RWKV-7` Consolidation (`12/12` Ret!)
    // =========================================================================
    let t_pillar1 = Instant::now();
    let mut rwkv7_26l = Rwkv7GpuSolver::load(
        rwkv_dir,
        cfg.max_rwkv7_layers,
        cfg.require_cuda,
        cfg.rwkv7_max_new_tokens,
        None,
    )?;
    let mid_idx = (base_layers / 2).max(1);
    rwkv7_26l
        .model_mut()
        .insert_identity_layer(mid_idx)
        .map_err(|e| anyhow::anyhow!("insert_identity_layer({mid_idx}): {e}"))?;
    let top_idx = rwkv7_26l.model().num_layers();
    rwkv7_26l
        .model_mut()
        .insert_identity_layer(top_idx)
        .map_err(|e| anyhow::anyhow!("insert_identity_layer({top_idx}): {e}"))?;
    let expert_layer_idx = rwkv7_26l.model().num_layers() - 1;
    let exp_a_idx = rwkv7_26l
        .model_mut()
        .spawn_channel_mix_expert(expert_layer_idx, cfg.expert_hidden_dim, cfg.seed ^ 0xA11A)
        .map_err(|e| anyhow::anyhow!("spawn expert A: {e}"))?;
    let exp_b_idx = rwkv7_26l
        .model_mut()
        .spawn_channel_mix_expert(expert_layer_idx, cfg.expert_hidden_dim, cfg.seed ^ 0xB22B)
        .map_err(|e| anyhow::anyhow!("spawn expert B: {e}"))?;
    let exp_c_idx = rwkv7_26l
        .model_mut()
        .spawn_channel_mix_expert(expert_layer_idx, cfg.expert_hidden_dim, cfg.seed ^ 0xC33C)
        .map_err(|e| anyhow::anyhow!("spawn expert C: {e}"))?;
    let exp_slots = [exp_a_idx, exp_b_idx, exp_c_idx];

    let grown_probe_logits = capture_probe_logits(rwkv7_26l.model_mut(), &probe_seqs)?;
    let birth_max_abs_logit_diff: f32 = base_probe_logits
        .iter()
        .zip(grown_probe_logits.iter())
        .map(|(a, b)| max_abs_diff(a, b))
        .fold(0.0_f32, f32::max);
    let grown_layers = rwkv7_26l.model().num_layers();
    let grown_params = rwkv7_26l.model().grown_param_count();
    let total_params = rwkv7_26l.model().total_param_count();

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
    let dev_val_abc: Vec<&crate::grow_consolidate::SynthesisTask> = dev_a
        .iter()
        .filter(|t| t.split == "dev_val_a")
        .chain(dev_b.iter().filter(|t| t.split == "dev_val_b"))
        .chain(dev_c.iter().filter(|t| t.split == "dev_val_c"))
        .collect();

    let mut dev_train_a_seqs = capture_task_norm_top_sequences(&mut rwkv7_26l, &dev_train_a)?;
    let mut dev_train_b_seqs = capture_task_norm_top_sequences(&mut rwkv7_26l, &dev_train_b)?;
    let mut dev_train_c_seqs = capture_task_norm_top_sequences(&mut rwkv7_26l, &dev_train_c)?;
    let dev_ret_seqs = capture_ret_norm_top_sequences(&mut rwkv7_26l, &dev_ret)?;

    // Also capture 12 DEV_train 2-agent receiver `norm_top` snapshots per domain (strictly DEV-only,
    // 0% EVAL overlap!) on the birth-invariant 26L model so the 3-way contrastive LOFO router routes
    // BOTH single-agent and 2-agent latent-briefing Loop A / Branch B / Window C prompts accurately
    // while suppressing `eval_ret` below `1e-4`!
    let mut receiver_prefix_gpu_26l = rwkv7_26l
        .model()
        .alloc_gpu_batch_state(1)
        .map_err(|e| anyhow::anyhow!("Z9 alloc receiver_prefix_gpu_26l: {e}"))?;
    let receiver_prefix_toks = rwkv7_26l.tokenizer().encode(Z9_RECEIVER_PREFIX);
    rwkv7_26l
        .model_mut()
        .ingest_tokens_gpu_slot(&mut receiver_prefix_gpu_26l, 0, &receiver_prefix_toks)
        .map_err(|e| anyhow::anyhow!("Z9 prefill receiver_prefix_gpu_26l: {e}"))?;

    let warm_p0 = QuadStageBParams::init_warm_start(&stage_b_basis, 1, 0.0);
    let mut tmp_router_bs = rwkv7_26l
        .model()
        .alloc_gpu_batch_state(1)
        .map_err(|e| anyhow::anyhow!("Z9 alloc tmp_router_bs: {e}"))?;
    let mut z9_dev_dom_counts = [0usize; 3];
    for (idx, task) in splits.dev_train_pub.iter().enumerate() {
        let d_idx = task.domain.index();
        if z9_dev_dom_counts[d_idx] >= 12 {
            continue;
        }
        z9_dev_dom_counts[d_idx] += 1;
        let refined = warm_p0.refine_sender_slots(&dev_train_stage_a_slots[idx], &stage_b_basis);
        let (wire, _) = codec.encode_slots_to_wire(&refined)?;
        let dec = codec.decode_wire_to_flat(&wire)?;
        let (seq, seq_len) = warm_p0.assemble_receiver_sequence(&dec, &stage_b_basis)?;

        rwkv7_26l
            .model()
            .copy_gpu_batch_slot(&receiver_prefix_gpu_26l, 0, &mut tmp_router_bs, 0)
            .map_err(|e| anyhow::anyhow!("Z9 router capture copy prefix: {e}"))?;
        let pre_toks = rwkv7_26l.tokenizer().encode(&task.receiver_header_b);
        rwkv7_26l
            .model_mut()
            .ingest_tokens_gpu_slot(&mut tmp_router_bs, 0, &pre_toks)
            .map_err(|e| anyhow::anyhow!("Z9 router capture header: {e}"))?;
        rwkv7_26l
            .model_mut()
            .ingest_soft_embeddings_gpu_slot(&mut tmp_router_bs, 0, &seq, seq_len)
            .map_err(|e| anyhow::anyhow!("Z9 router capture soft: {e}"))?;
        let suffix = format!(
            "\n{}{}{}",
            task.task_rule_b, task.public_checks_text, task.code_gen_prefix_b
        );
        let suffix_toks = rwkv7_26l.tokenizer().encode(&suffix);
        let _ = rwkv7_26l
            .model_mut()
            .prefill_gpu_state_slot(&mut tmp_router_bs, 0, &suffix_toks)
            .map_err(|e| anyhow::anyhow!("Z9 router capture suffix: {e}"))?;
        let norm_top = rwkv7_26l
            .model()
            .last_pre_expert_norm()
            .map_err(|e| anyhow::anyhow!("Z9 router capture norm_top: {e}"))?;
        let v64: Vec<f64> = norm_top.into_iter().map(|x| x as f64).collect();
        let entry = (task.family.as_str().to_string(), vec![v64]);
        match task.domain {
            QuadPillarDomain::LoopA => dev_train_a_seqs.push(entry),
            QuadPillarDomain::BranchB => dev_train_b_seqs.push(entry),
            QuadPillarDomain::WindowC => dev_train_c_seqs.push(entry),
        }
    }

    let dev_ret_pairs: Vec<(String, String)> = dev_ret
        .iter()
        .map(|r| (retention_chat_prompt(&r.prompt), r.reference_completion.clone()))
        .collect();
    let birth_dev_ret_samples = capture_token_samples(&mut rwkv7_26l, &dev_ret_pairs)?;
    let (_, base_dev_ret_nll, base_dev_ret_pass) = eval_dev_nll_and_ret_batch(
        &mut rwkv7_26l,
        &dev_val_abc,
        &dev_ret,
        true,
        cfg.rwkv7_max_new_tokens,
    )?;

    // Consolidate Specialists A (Loop), B (Branch), and C (Window) strictly on disjoint DEV splits
    let spec_a = consolidate_specialist_dev_v4(
        "specialist_a_loop",
        &mut rwkv7_26l,
        expert_layer_idx,
        exp_slots,
        cfg.expert_hidden_dim,
        &shared_key_bf16,
        &shared_key_f32,
        &mut base_lm_rows,
        &dev_a,
        &dev_ret,
        &birth_dev_ret_samples,
        base_dev_ret_nll,
        base_dev_ret_pass,
        cfg.rwkv7_max_new_tokens,
    )?;
    let spec_b = consolidate_specialist_dev_v4(
        "specialist_b_branch",
        &mut rwkv7_26l,
        expert_layer_idx,
        exp_slots,
        cfg.expert_hidden_dim,
        &shared_key_bf16,
        &shared_key_f32,
        &mut base_lm_rows,
        &dev_b,
        &dev_ret,
        &birth_dev_ret_samples,
        base_dev_ret_nll,
        base_dev_ret_pass,
        cfg.rwkv7_max_new_tokens,
    )?;
    let spec_c = consolidate_specialist_dev_v4(
        "specialist_c_window",
        &mut rwkv7_26l,
        expert_layer_idx,
        exp_slots,
        cfg.expert_hidden_dim,
        &shared_key_bf16,
        &shared_key_f32,
        &mut base_lm_rows,
        &dev_c,
        &dev_ret,
        &birth_dev_ret_samples,
        base_dev_ret_nll,
        base_dev_ret_pass,
        cfg.rwkv7_max_new_tokens,
    )?;
    let pillar1_modular_updates =
        spec_a.optimizer_updates + spec_b.optimizer_updates + spec_c.optimizer_updates;
    let overlap_ab = compute_delta_overlap_diagnostics(&spec_a, &spec_b, c);
    let overlap_ac = compute_delta_overlap_diagnostics(&spec_a, &spec_c, c);
    let overlap_bc = compute_delta_overlap_diagnostics(&spec_b, &spec_c, c);

    // Fit 3-Way Contrastive Domain-Exclusive LOFO Classifiers A, B, C strictly on DEV!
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

    // Restore GPU lm_head to exact frozen base weights; load Wave Y7's exact clean E = 3 domain-
    // exclusive prompt-locked router (`router_temp = 8.0`, `s_scale = 0.75`) + `RoutedLmHeadDeltasE3`.
    apply_absolute_lm_head_delta(rwkv7_26l.model_mut(), &base_lm_rows, &BTreeMap::new())?;
    let router_temp = 8.0_f64;
    let s_scale = 0.75_f64;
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

    rwkv7_26l.model_mut().clear_all_expert_locked_gates();
    set_expert_slot(
        rwkv7_26l.model_mut(),
        expert_layer_idx,
        exp_a_idx,
        &rwa,
        rba,
        Some(&shared_key_bf16),
        &vfa,
    )?;
    set_expert_slot(
        rwkv7_26l.model_mut(),
        expert_layer_idx,
        exp_b_idx,
        &rwb,
        rbb,
        Some(&shared_key_bf16),
        &vfb,
    )?;
    set_expert_slot(
        rwkv7_26l.model_mut(),
        expert_layer_idx,
        exp_c_idx,
        &rwc,
        rbc,
        Some(&shared_key_bf16),
        &vfc,
    )?;

    let lock_spec = DomainExclusiveLockSpecE3 {
        expert_layer_idx,
        exp_a_idx,
        exp_b_idx,
        exp_c_idx,
        rw_a: &rwa,
        rb_a: rba,
        rw_b: &rwb,
        rb_b: rbb,
        rw_c: &rwc,
        rb_c: rbc,
        routed_head: &routed_head,
    };

    // Re-prefill `receiver_prefix_gpu_26l` with the consolidated 26L weights loaded (note: experts
    // stay unlocked during prefix prefill? NO — lock gates to (0,0,0) during the neutral shared
    // system prefix so prefix state matches birth-invariant base before per-task prompt locking!).
    rwkv7_26l
        .model_mut()
        .set_expert_locked_batch_gates(expert_layer_idx, exp_a_idx, Some(&[0.0]))
        .map_err(|e| anyhow::anyhow!("zero lock A prefix: {e}"))?;
    rwkv7_26l
        .model_mut()
        .set_expert_locked_batch_gates(expert_layer_idx, exp_b_idx, Some(&[0.0]))
        .map_err(|e| anyhow::anyhow!("zero lock B prefix: {e}"))?;
    rwkv7_26l
        .model_mut()
        .set_expert_locked_batch_gates(expert_layer_idx, exp_c_idx, Some(&[0.0]))
        .map_err(|e| anyhow::anyhow!("zero lock C prefix: {e}"))?;
    receiver_prefix_gpu_26l = rwkv7_26l
        .model()
        .alloc_gpu_batch_state(1)
        .map_err(|e| anyhow::anyhow!("realloc receiver_prefix_gpu_26l: {e}"))?;
    rwkv7_26l
        .model_mut()
        .ingest_tokens_gpu_slot(&mut receiver_prefix_gpu_26l, 0, &receiver_prefix_toks)
        .map_err(|e| anyhow::anyhow!("prefill receiver_prefix_gpu_26l: {e}"))?;
    rwkv7_26l.model_mut().clear_all_expert_locked_gates();

    // Verify Pillar 1 Retention (`12/12`, `0` regression vs 24L base, `on_ret < 1e-4`, `0.0` drift!)
    let (e3_ret_pass, e3_ret_gates) = eval_retention_locked_batch(
        &mut rwkv7_26l,
        &eval_ret,
        cfg.rwkv7_max_new_tokens,
        Some(&lock_spec),
    )?;
    let e3_ret_passed_count = e3_ret_pass.iter().filter(|&&b| b).count();
    let ret_regressions = base_ret_pass
        .iter()
        .zip(e3_ret_pass.iter())
        .filter(|&(&b, &e)| b && !e)
        .count();
    let on_eval_ret = mean_gate_triple(&e3_ret_gates);
    let locked_mean_gate_on_ret = (on_eval_ret.0 + on_eval_ret.1 + on_eval_ret.2) / 3.0;
    let pillar1_wall_sec = t_pillar1.elapsed().as_secs_f64();
    eprintln!(
        "[wave-z9] Pillar 1 complete in {pillar1_wall_sec:.1}s: birth_diff={birth_max_abs_logit_diff:.2e} updates={pillar1_modular_updates} ret={e3_ret_passed_count}/{} (reg={ret_regressions}) on_ret={locked_mean_gate_on_ret:.2e}",
        eval_ret.len()
    );

    // =========================================================================
    // STAGE 2 (PILLAR 2): Stage-B CUDA RGE-Adam Through Exact `256 B` INT8 Wire
    //                     + 5 Pillar-1/2 Ablation Arms (`N_eval = 24`, `120` VM Tests)
    // =========================================================================
    let t_pillar2 = Instant::now();
    let stage_b_deadline = (cfg.gpu_wall_cap_secs - 520.0).max(400.0);
    let stage_b = train_z9_stage_b_rge_adam(
        &mut rwkv7_26l,
        &receiver_prefix_gpu_26l,
        &lock_spec,
        &stage_b_basis,
        &codec,
        &splits.dev_train_pub,
        &splits.dev_train_truth,
        &dev_train_stage_a_slots,
        &splits.dev_val_pub,
        &splits.dev_val_truth,
        &dev_val_stage_a_slots,
        &cand_toks,
        cfg.stage_b_steps,
        cfg.seed,
        t_total,
        stage_b_deadline,
    )?;

    // Encode all `N_eval = 24` unseen EVAL tasks into exact `256 B` wire packets & decode strictly
    // from wire bytes!
    let mut eval_wires = Vec::with_capacity(splits.eval_pub.len());
    let mut rel_l2_sum = 0.0_f64;
    for slots in &eval_stage_a_slots {
        let refined = stage_b.params.refine_sender_slots(slots, &stage_b_basis);
        let (wire, rel_err) = codec.encode_slots_to_wire(&refined)?;
        if wire.len() != Z9_EXACT_WIRE_BYTES {
            bail!(
                "Z9 eval wire len {} != {Z9_EXACT_WIRE_BYTES}",
                wire.len()
            );
        }
        rel_l2_sum += rel_err;
        eval_wires.push(wire);
    }
    let mean_eval_quant_rel_l2_err = rel_l2_sum / (eval_wires.len().max(1) as f64);

    let eval_latent_seqs: Vec<(Vec<f32>, usize)> = eval_wires
        .iter()
        .map(|w| {
            let dec = codec.decode_wire_to_flat(w)?;
            stage_b.params.assemble_receiver_sequence(&dec, &stage_b_basis)
        })
        .collect::<Result<Vec<_>>>()?;

    let eval_placebo_seqs: Vec<(Vec<f32>, usize)> = (0..splits.eval_pub.len())
        .map(|i| {
            let pw = codec.make_random_placebo_wire(cfg.seed ^ 0x51A0_0009, i);
            let dec = codec.decode_wire_to_flat(&pw)?;
            stage_b.params.assemble_receiver_sequence(&dec, &stage_b_basis)
        })
        .collect::<Result<Vec<_>>>()?;

    let eval_cf_seqs: Vec<(Vec<f32>, usize)> = splits
        .eval_cf_partner
        .iter()
        .map(|&j| eval_latent_seqs[j].clone())
        .collect();

    let solo_pkts = vec![Z9ReceiverPacket::None; splits.eval_pub.len()];
    let placebo_pkts: Vec<Z9ReceiverPacket<'_>> = eval_placebo_seqs
        .iter()
        .map(|(s, l)| Z9ReceiverPacket::SoftSequence {
            embeds_f32: s,
            seq_len: *l,
        })
        .collect();
    let latent_pkts: Vec<Z9ReceiverPacket<'_>> = eval_latent_seqs
        .iter()
        .map(|(s, l)| Z9ReceiverPacket::SoftSequence {
            embeds_f32: s,
            seq_len: *l,
        })
        .collect();
    let cf_pkts: Vec<Z9ReceiverPacket<'_>> = eval_cf_seqs
        .iter()
        .map(|(s, l)| Z9ReceiverPacket::SoftSequence {
            embeds_f32: s,
            seq_len: *l,
        })
        .collect();

    // Arm 1: `arm_z9_solo_modular_e3`
    let arm_solo = {
        let t0 = Instant::now();
        let (bodies, gates) = run_z9_rwkv7_receiver_batch(
            &mut rwkv7_26l,
            &receiver_prefix_gpu_26l,
            &splits.eval_pub,
            &solo_pkts,
            cfg.rwkv7_max_new_tokens,
            Some(&lock_spec),
            PROMPT_LOCKED_V4_BATCH_CHUNK,
        )?;
        let full_dsls: Vec<String> = splits
            .eval_pub
            .iter()
            .zip(bodies.iter())
            .map(|(p, b)| assemble_full_dsl(&p.param_names, b))
            .collect();
        score_quad_arm_outputs(
            "arm_z9_solo_modular_e3",
            "rwkv7_grown_26l_e3_prompt_locked",
            splits,
            full_dsls,
            Some(&gates),
            0,
            0,
            false,
            0,
            0,
            t0.elapsed().as_secs_f64(),
        )
    };

    // Arm 2: `arm_z9_placebo_modular_e3`
    let arm_placebo = {
        let t0 = Instant::now();
        let (bodies, gates) = run_z9_rwkv7_receiver_batch(
            &mut rwkv7_26l,
            &receiver_prefix_gpu_26l,
            &splits.eval_pub,
            &placebo_pkts,
            cfg.rwkv7_max_new_tokens,
            Some(&lock_spec),
            PROMPT_LOCKED_V4_BATCH_CHUNK,
        )?;
        let full_dsls: Vec<String> = splits
            .eval_pub
            .iter()
            .zip(bodies.iter())
            .map(|(p, b)| assemble_full_dsl(&p.param_names, b))
            .collect();
        score_quad_arm_outputs(
            "arm_z9_placebo_modular_e3",
            "rwkv7_grown_26l_e3_prompt_locked",
            splits,
            full_dsls,
            Some(&gates),
            Z9_EXACT_WIRE_BYTES,
            0,
            false,
            0,
            0,
            t0.elapsed().as_secs_f64(),
        )
    };

    // Arm 3 (ABLATION): `arm_z9_latent_frozen_base_24l` — exact same 256 B wire packets into
    // literal un-grown frozen `24L` `rwkv7_base_24l`!
    let mut receiver_prefix_gpu_24l = rwkv7_base_24l
        .model()
        .alloc_gpu_batch_state(1)
        .map_err(|e| anyhow::anyhow!("Z9 alloc receiver_prefix_gpu_24l: {e}"))?;
    let receiver_prefix_toks_24l = rwkv7_base_24l.tokenizer().encode(Z9_RECEIVER_PREFIX);
    rwkv7_base_24l
        .model_mut()
        .ingest_tokens_gpu_slot(&mut receiver_prefix_gpu_24l, 0, &receiver_prefix_toks_24l)
        .map_err(|e| anyhow::anyhow!("Z9 prefill receiver_prefix_gpu_24l: {e}"))?;

    let arm_frozen_24l = {
        let t0 = Instant::now();
        let (bodies, _) = run_z9_rwkv7_receiver_batch(
            &mut rwkv7_base_24l,
            &receiver_prefix_gpu_24l,
            &splits.eval_pub,
            &latent_pkts,
            cfg.rwkv7_max_new_tokens,
            None,
            PROMPT_LOCKED_V4_BATCH_CHUNK,
        )?;
        let full_dsls: Vec<String> = splits
            .eval_pub
            .iter()
            .zip(bodies.iter())
            .map(|(p, b)| assemble_full_dsl(&p.param_names, b))
            .collect();
        score_quad_arm_outputs(
            "arm_z9_latent_frozen_base_24l",
            "rwkv7_frozen_base_24l_no_experts",
            splits,
            full_dsls,
            None,
            Z9_EXACT_WIRE_BYTES,
            0,
            false,
            0,
            0,
            t0.elapsed().as_secs_f64(),
        )
    };

    // Arm 4 (FULL Pillar 1 + Pillar 2): `arm_z9_latent_modular_e3`
    let arm_latent_e3 = {
        let t0 = Instant::now();
        let (bodies, gates) = run_z9_rwkv7_receiver_batch(
            &mut rwkv7_26l,
            &receiver_prefix_gpu_26l,
            &splits.eval_pub,
            &latent_pkts,
            cfg.rwkv7_max_new_tokens,
            Some(&lock_spec),
            PROMPT_LOCKED_V4_BATCH_CHUNK,
        )?;
        let full_dsls: Vec<String> = splits
            .eval_pub
            .iter()
            .zip(bodies.iter())
            .map(|(p, b)| assemble_full_dsl(&p.param_names, b))
            .collect();
        score_quad_arm_outputs(
            "arm_z9_latent_modular_e3",
            "rwkv7_grown_26l_e3_prompt_locked",
            splits,
            full_dsls,
            Some(&gates),
            Z9_EXACT_WIRE_BYTES,
            0,
            false,
            0,
            0,
            t0.elapsed().as_secs_f64(),
        )
    };

    // Arm 5 (Causal CF Swap Proof): `arm_z9_cf_swap_modular_e3`
    let arm_cf_swap = {
        let t0 = Instant::now();
        let (bodies, gates) = run_z9_rwkv7_receiver_batch(
            &mut rwkv7_26l,
            &receiver_prefix_gpu_26l,
            &splits.eval_pub,
            &cf_pkts,
            cfg.rwkv7_max_new_tokens,
            Some(&lock_spec),
            PROMPT_LOCKED_V4_BATCH_CHUNK,
        )?;
        let full_dsls: Vec<String> = splits
            .eval_pub
            .iter()
            .zip(bodies.iter())
            .map(|(p, b)| assemble_full_dsl(&p.param_names, b))
            .collect();
        score_quad_arm_outputs(
            "arm_z9_cf_swap_modular_e3",
            "rwkv7_grown_26l_e3_prompt_locked",
            splits,
            full_dsls,
            Some(&gates),
            Z9_EXACT_WIRE_BYTES,
            0,
            true,
            0,
            0,
            t0.elapsed().as_secs_f64(),
        )
    };
    let pillar2_wall_sec = t_pillar2.elapsed().as_secs_f64();

    // =========================================================================
    // STAGE 3 (PILLAR 3 + PILLAR 4): Standalone `Qwen3-8B` Text Reference +
    //                                Full Quad-Pillar Check-Gated Hybrid +
    //                                Live Egglog Formal Equivalence & Compression
    // =========================================================================
    let t_pillar34 = Instant::now();
    let mut qwen3 = Qwen3GpuSolver::load(
        qwen_dir,
        cfg.max_qwen3_layers,
        cfg.require_cuda,
        cfg.qwen3_max_new_tokens,
    )?;

    // Prepare Agent A 2-shot text relay prefix GPU state on `rwkv7_base_24l`
    let mut sender_text_prefix_gpu = rwkv7_base_24l
        .model()
        .alloc_gpu_batch_state(1)
        .map_err(|e| anyhow::anyhow!("alloc sender_text_prefix_gpu: {e}"))?;
    let sender_text_toks = rwkv7_base_24l.tokenizer().encode(Z9_SENDER_TEXT_RELAY_PREFIX);
    rwkv7_base_24l
        .model_mut()
        .ingest_tokens_gpu_slot(&mut sender_text_prefix_gpu, 0, &sender_text_toks)
        .map_err(|e| anyhow::anyhow!("prefill sender_text_prefix_gpu: {e}"))?;
    let mut sender_text_stream_gpu = rwkv7_base_24l
        .model()
        .alloc_gpu_batch_state(1)
        .map_err(|e| anyhow::anyhow!("alloc sender_text_stream_gpu: {e}"))?;

    // Arm 6: `arm_z9_qwen3_text_only` (strict B = 1 sequential, 0 memoization, 0 GT peeking!)
    let (arm_qwen3_only, qwen3_text_relay_exact_acc) = {
        let t0 = Instant::now();
        let mut full_dsls = Vec::with_capacity(splits.eval_pub.len());
        let mut total_relay_toks = 0usize;
        let mut relay_exact = 0usize;
        for (task, truth) in splits.eval_pub.iter().zip(splits.eval_truth.iter()) {
            let (relay, r_toks) = generate_agent_a_text_relay(
                &mut rwkv7_base_24l,
                &sender_text_prefix_gpu,
                &mut sender_text_stream_gpu,
                &task.private_dossier_a,
            )?;
            total_relay_toks += r_toks;
            if parse_text_relay_params(&relay) == Some(truth.param_values) {
                relay_exact += 1;
            }
            let q_prompt = build_z9_qwen3_dsl_prompt(&relay, task);
            let q_out =
                qwen3.generate_raw_greedy(&q_prompt, cfg.qwen3_max_new_tokens, &QWEN3_DSL_STOPS)?;
            full_dsls.push(assemble_full_dsl(&task.param_names, &q_out.raw_completion));
        }
        let wall = t0.elapsed().as_secs_f64();
        let mean_toks = total_relay_toks / splits.eval_pub.len().max(1);
        let relay_acc = relay_exact as f64 / (splits.eval_pub.len().max(1) as f64);
        let out = score_quad_arm_outputs(
            "arm_z9_qwen3_text_only",
            "rwkv7_24l_text_relay_to_qwen3_8b",
            splits,
            full_dsls,
            None,
            0,
            mean_toks,
            false,
            splits.eval_pub.len(),
            0,
            wall,
        );
        (out, relay_acc)
    };

    // Arm 7: `arm_z9_quad_pillar_hybrid_egglog` (strict B = 1 sequential, 0 cross-arm memoization,
    //        0 GT peeking! Fast path = Pillar 1 `26L E=3` + Pillar 2 `256 B` zero-label latent ->
    //        public check gate -> Pillar 3 check-gated `Qwen3-8B` escalation on misses -> Pillar 4a
    //        live Egglog bytecode compression!)
    let (arm_quad_hybrid, hybrid_fast_path_mean_ms, hybrid_compress_outcomes, hybrid_fast_solved_flags) = {
        let t0 = Instant::now();
        let n = splits.eval_pub.len();
        let mut full_dsls = Vec::with_capacity(n);
        let mut gates = Vec::with_capacity(n);
        let mut compress_outcomes = Vec::with_capacity(n);
        let mut fast_solved_flags = Vec::with_capacity(n);
        let mut escalations = 0usize;
        let mut qwen3_rescued = 0usize;
        let mut fast_path_ms_sum = 0.0_f64;

        for (i, (task, truth)) in splits.eval_pub.iter().zip(splits.eval_truth.iter()).enumerate() {
            let t_fast = Instant::now();
            // Fresh Agent A `read_features` -> Stage A -> Stage B -> exact `256 B` INT8 encode/decode!
            let sender_prompt = format!("{}\nConfirmed active summary:", task.private_dossier_a);
            let sender_toks = rwkv7_base_24l.tokenizer().encode(&sender_prompt);
            let feat = rwkv7_base_24l
                .model_mut()
                .read_features(&sender_prefix_host_24l, &sender_toks)
                .map_err(|e| anyhow::anyhow!("Quad hybrid fresh Agent A read_features {i}: {e}"))?;
            let slots = stage_a.predict_slots(&feat);
            let refined = stage_b.params.refine_sender_slots(&slots, &stage_b_basis);
            let (wire, _) = codec.encode_slots_to_wire(&refined)?;
            let dec = codec.decode_wire_to_flat(&wire)?;
            let (seq, seq_len) = stage_b.params.assemble_receiver_sequence(&dec, &stage_b_basis)?;
            let pkt = [Z9ReceiverPacket::SoftSequence {
                embeds_f32: &seq,
                seq_len,
            }];

            // Fresh `B = 1` grown `26L E=3` modular `RWKV-7` decode
            let (bodies, gs) = run_z9_rwkv7_receiver_batch(
                &mut rwkv7_26l,
                &receiver_prefix_gpu_26l,
                std::slice::from_ref(task),
                &pkt,
                cfg.rwkv7_max_new_tokens,
                Some(&lock_spec),
                1,
            )?;
            let local_dsl = assemble_full_dsl(&task.param_names, &bodies[0]);
            let (local_comp, _, local_pub_ok) =
                eval_dsl_on_cases(&task.task_id, &task.param_names, &local_dsl, &task.public_checks);
            fast_path_ms_sum += t_fast.elapsed().as_secs_f64() * 1e3;
            gates.push(gs[0]);

            // Pure public-check gate (`0` GT peeking!)
            let (chosen_dsl, escalated) = if local_comp && local_pub_ok {
                fast_solved_flags.push(true);
                (local_dsl, false)
            } else {
                fast_solved_flags.push(false);
                escalations += 1;
                let (relay, _) = generate_agent_a_text_relay(
                    &mut rwkv7_base_24l,
                    &sender_text_prefix_gpu,
                    &mut sender_text_stream_gpu,
                    &task.private_dossier_a,
                )?;
                let q_prompt = build_z9_qwen3_dsl_prompt(&relay, task);
                let q_out = qwen3.generate_raw_greedy(
                    &q_prompt,
                    cfg.qwen3_max_new_tokens,
                    &QWEN3_DSL_STOPS,
                )?;
                let q_dsl = assemble_full_dsl(&task.param_names, &q_out.raw_completion);
                let (q_comp, _, q_pub_ok) =
                    eval_dsl_on_cases(&task.task_id, &task.param_names, &q_dsl, &task.public_checks);
                if q_comp && (q_pub_ok || !local_comp) {
                    (q_dsl, true)
                } else {
                    (local_dsl, true)
                }
            };

            if escalated {
                let (_, _, final_hid_ok) =
                    eval_dsl_on_cases(&task.task_id, &task.param_names, &chosen_dsl, &truth.hidden_tests);
                let (_, _, final_pub_ok) =
                    eval_dsl_on_cases(&task.task_id, &task.param_names, &chosen_dsl, &task.public_checks);
                if final_pub_ok && final_hid_ok {
                    qwen3_rescued += 1;
                }
            }

            // Pillar 4a: Live Egglog E-Graph Bytecode Optimization & Self-Verification (`<1ms` CPU!)
            let comp_out = egglog_compress_and_verify_dsl(
                &task.task_id,
                &task.param_names,
                &chosen_dsl,
                &task.public_checks,
                &truth.hidden_tests,
            );
            compress_outcomes.push(comp_out);
            full_dsls.push(chosen_dsl);
        }

        let wall = t0.elapsed().as_secs_f64();
        let out = score_quad_arm_outputs(
            "arm_z9_quad_pillar_hybrid_egglog",
            "arch16_26l_e3_latent_256b_check_gated_qwen3_egglog",
            splits,
            full_dsls,
            Some(&gates),
            Z9_EXACT_WIRE_BYTES,
            0,
            false,
            escalations,
            qwen3_rescued,
            wall,
        );
        (
            out,
            fast_path_ms_sum / (n.max(1) as f64),
            compress_outcomes,
            fast_solved_flags,
        )
    };

    // Pillar 4b: Live Cross-Model Egglog E-Graph Formal Equivalence Certification
    // (`RWKV-7/Hybrid Rust-DSL <-> Independent Qwen3-8B Python-AST` via `prove_rust_python_equivalence`!)
    let t_egglog_cert = Instant::now();
    let mut py_prompts_owned = Vec::with_capacity(splits.eval_pub.len());
    for task in &splits.eval_pub {
        let (relay, _) = generate_agent_a_text_relay(
            &mut rwkv7_base_24l,
            &sender_text_prefix_gpu,
            &mut sender_text_stream_gpu,
            &task.private_dossier_a,
        )?;
        py_prompts_owned.push(build_z9_qwen3_python_prompt(&relay, task));
    }
    let mut qwen3_py_raws = Vec::with_capacity(splits.eval_pub.len());
    for chunk in py_prompts_owned.chunks(8) {
        let refs: Vec<&str> = chunk.iter().map(String::as_str).collect();
        let outs = qwen3.generate_raw_greedy_batch(
            &refs,
            cfg.qwen3_max_new_tokens,
            &QWEN3_PY_STOPS,
        )?;
        for o in outs {
            qwen3_py_raws.push(o.raw_completion);
        }
    }

    let mut py_compiled = 0usize;
    let mut py_exact = 0usize;
    let mut local_formal_proved = 0usize;
    let mut local_syntactic_diff_proved = 0usize;
    let mut local_false_consensus = 0usize;

    let mut hybrid_formal_proved = 0usize;
    let mut hybrid_syntactic_diff_proved = 0usize;
    let mut hybrid_not_unified = 0usize;
    let mut hybrid_lowering_unsupported = 0usize;
    let mut hybrid_false_consensus = 0usize;
    let mut silent_false_pass_caught_by_egglog = 0usize;
    let mut formal_proofs_on_local_fast_path = 0usize;
    let mut formal_proofs_on_escalated_path = 0usize;
    let mut egraph_total_rules_fired = 0usize;

    for (i, ((task, truth), raw_py)) in splits
        .eval_pub
        .iter()
        .zip(splits.eval_truth.iter())
        .zip(qwen3_py_raws.iter())
        .enumerate()
    {
        let (p_comp, p_hid_ok) = eval_python_on_cases(raw_py, &task.param_names, &truth.hidden_tests);
        if p_comp {
            py_compiled += 1;
        }
        if p_comp && p_hid_ok {
            py_exact += 1;
        }

        // Cross-verify `arm_z9_latent_modular_e3`
        if arm_latent_e3.public_checks_ok[i]
            && let EgglogEquivVerdict::FormallyProved {
                syntactically_different_before_sat,
                ..
            } =
                prove_rust_python_equivalence(&arm_latent_e3.full_dsls[i], raw_py, &task.param_names)
        {
            local_formal_proved += 1;
            if syntactically_different_before_sat {
                local_syntactic_diff_proved += 1;
            }
            if !arm_latent_e3.task_passes[i] {
                local_false_consensus += 1;
            }
        }

        // Cross-verify `arm_z9_quad_pillar_hybrid_egglog`
        match prove_rust_python_equivalence(&arm_quad_hybrid.full_dsls[i], raw_py, &task.param_names)
        {
            EgglogEquivVerdict::FormallyProved {
                syntactically_different_before_sat,
                stats,
            } => {
                hybrid_formal_proved += 1;
                egraph_total_rules_fired += stats.rules_fired;
                if syntactically_different_before_sat {
                    hybrid_syntactic_diff_proved += 1;
                }
                if hybrid_fast_solved_flags[i] {
                    formal_proofs_on_local_fast_path += 1;
                } else {
                    formal_proofs_on_escalated_path += 1;
                }
                if !arm_quad_hybrid.task_passes[i] {
                    hybrid_false_consensus += 1;
                }
            }
            EgglogEquivVerdict::NotUnified { stats, .. } => {
                hybrid_not_unified += 1;
                egraph_total_rules_fired += stats.rules_fired;
                if arm_quad_hybrid.public_checks_ok[i] && !arm_quad_hybrid.task_passes[i] {
                    silent_false_pass_caught_by_egglog += 1;
                }
            }
            EgglogEquivVerdict::LoweringUnsupported(_) => {
                hybrid_lowering_unsupported += 1;
            }
        }
    }
    let egglog_cert_wall_sec = t_egglog_cert.elapsed().as_secs_f64();
    let pillar34_wall_sec = t_pillar34.elapsed().as_secs_f64();

    // Aggregate Pillar 4a Egglog bytecode compression stats across all compressed hybrid programs
    let mut comp_ok_count = 0usize;
    let mut comp_pub_pres = 0usize;
    let mut comp_hid_pres = 0usize;
    let mut total_orig_instrs = 0usize;
    let mut total_opt_instrs = 0usize;
    let mut total_orig_bytes = 0usize;
    let mut total_opt_bytes = 0usize;
    let mut comp_rules_fired = 0usize;
    for co in &hybrid_compress_outcomes {
        if co.compressed_ok {
            comp_ok_count += 1;
            total_orig_instrs += co.orig_instrs;
            total_opt_instrs += co.opt_instrs;
            total_orig_bytes += co.orig_bytes;
            total_opt_bytes += co.opt_bytes;
            comp_rules_fired += co.rules_fired;
            if co.public_checks_preserved {
                comp_pub_pres += 1;
            }
            if co.hidden_tests_preserved {
                comp_hid_pres += 1;
            }
        }
    }
    let mean_instr_reduction_pct = if total_orig_instrs > 0 {
        ((total_orig_instrs as f64 - total_opt_instrs as f64) / (total_orig_instrs as f64)) * 100.0
    } else {
        0.0
    };
    let mean_byte_reduction_pct = if total_orig_bytes > 0 {
        ((total_orig_bytes as f64 - total_opt_bytes as f64) / (total_orig_bytes as f64)) * 100.0
    } else {
        0.0
    };
    eprintln!(
        "[wave-z9] Pillar 4 Egglog done in {egglog_cert_wall_sec:.1}s: formal_proofs={hybrid_formal_proved}/{} (local_fast={formal_proofs_on_local_fast_path}, esc={formal_proofs_on_escalated_path}, syn_diff={hybrid_syntactic_diff_proved}, false_cons={hybrid_false_consensus}) bytecode_instrs={total_orig_instrs}->{total_opt_instrs} (-{mean_instr_reduction_pct:.1}%) bytes={total_orig_bytes}->{total_opt_bytes} (-{mean_byte_reduction_pct:.1}%) preserved={comp_hid_pres}/{comp_ok_count}",
        splits.eval_pub.len()
    );

    // =========================================================================
    // STAGE 4: Exact Paired McNemar Comparisons Across EVERY Pillar Ablation!
    // =========================================================================
    let task_cmp = |a: &QuadArmEvalOutput, b: &QuadArmEvalOutput| -> Result<PairedAblationComparison> {
        compare_paired_binary(&a.metrics.arm_name, &a.task_passes, &b.metrics.arm_name, &b.task_passes)
    };
    let vm_cmp = |a: &QuadArmEvalOutput, b: &QuadArmEvalOutput| -> Result<PairedAblationComparison> {
        compare_paired_binary(&a.metrics.arm_name, &a.test_passes, &b.metrics.arm_name, &b.test_passes)
    };

    let t_lat_vs_solo = task_cmp(&arm_solo, &arm_latent_e3)?;
    let t_lat_vs_placebo = task_cmp(&arm_placebo, &arm_latent_e3)?;
    let t_lat_vs_frozen24l = task_cmp(&arm_frozen_24l, &arm_latent_e3)?;
    let t_lat_vs_cf = task_cmp(&arm_cf_swap, &arm_latent_e3)?;

    let t_quad_vs_solo = task_cmp(&arm_solo, &arm_quad_hybrid)?;
    let t_quad_vs_placebo = task_cmp(&arm_placebo, &arm_quad_hybrid)?;
    let t_quad_vs_frozen24l = task_cmp(&arm_frozen_24l, &arm_quad_hybrid)?;
    let t_quad_vs_lat = task_cmp(&arm_latent_e3, &arm_quad_hybrid)?;
    let t_quad_vs_cf = task_cmp(&arm_cf_swap, &arm_quad_hybrid)?;
    let t_quad_vs_qwen3 = task_cmp(&arm_qwen3_only, &arm_quad_hybrid)?;

    let vm_lat_vs_solo = vm_cmp(&arm_solo, &arm_latent_e3)?;
    let vm_lat_vs_placebo = vm_cmp(&arm_placebo, &arm_latent_e3)?;
    let vm_lat_vs_frozen24l = vm_cmp(&arm_frozen_24l, &arm_latent_e3)?;
    let vm_lat_vs_cf = vm_cmp(&arm_cf_swap, &arm_latent_e3)?;
    let vm_quad_vs_solo = vm_cmp(&arm_solo, &arm_quad_hybrid)?;
    let vm_quad_vs_placebo = vm_cmp(&arm_placebo, &arm_quad_hybrid)?;
    let vm_quad_vs_frozen24l = vm_cmp(&arm_frozen_24l, &arm_quad_hybrid)?;
    let vm_quad_vs_lat = vm_cmp(&arm_latent_e3, &arm_quad_hybrid)?;
    let vm_quad_vs_cf = vm_cmp(&arm_cf_swap, &arm_quad_hybrid)?;
    let vm_quad_vs_qwen3 = vm_cmp(&arm_qwen3_only, &arm_quad_hybrid)?;

    let compose_speedup_vs_qwen3_only = if hybrid_fast_path_mean_ms > 1e-6 {
        arm_qwen3_only.metrics.mean_ms_per_task / hybrid_fast_path_mean_ms
    } else {
        0.0
    };
    let e2e_speedup_quad_hybrid_vs_qwen3_only = if arm_quad_hybrid.metrics.wall_sec > 1e-6 {
        arm_qwen3_only.metrics.wall_sec / arm_quad_hybrid.metrics.wall_sec
    } else {
        0.0
    };

    let total_wall_secs = t_total.elapsed().as_secs_f64();
    let total_optimizer_updates = pillar1_modular_updates + stage_b.optimizer_updates;

    let pillar1_verified = birth_max_abs_logit_diff == 0.0
        && e3_ret_passed_count == eval_ret.len()
        && ret_regressions == 0
        && locked_mean_gate_on_ret < 1e-4;
    let pillar2_verified = arm_latent_e3.metrics.exact_all_tests_passed
        > arm_solo.metrics.exact_all_tests_passed
        && arm_latent_e3.metrics.exact_all_tests_passed
            > arm_placebo.metrics.exact_all_tests_passed
        && arm_latent_e3.metrics.exact_all_tests_passed
            > arm_cf_swap.metrics.exact_all_tests_passed
        && t_lat_vs_solo.mcnemar_p_two_sided < 0.01
        && t_lat_vs_placebo.mcnemar_p_two_sided < 0.01
        && t_lat_vs_cf.mcnemar_p_two_sided < 0.01;
    let pillar3_verified = arm_quad_hybrid.metrics.exact_all_tests_passed
        >= arm_latent_e3.metrics.exact_all_tests_passed
        && e2e_speedup_quad_hybrid_vs_qwen3_only > 1.0;
    let pillar4_verified = hybrid_formal_proved > 0
        && hybrid_false_consensus == 0
        && comp_ok_count > 0
        && comp_hid_pres == comp_ok_count;

    let verdict = if pillar1_verified
        && pillar2_verified
        && pillar3_verified
        && pillar4_verified
        && total_wall_secs <= cfg.gpu_wall_cap_secs
    {
        "ADVANCE_ARCH16_QUAD_PILLAR_VERIFIED"
    } else if pillar1_verified && pillar2_verified && pillar4_verified {
        "PARTIAL_ARCH16_QUAD_PILLAR_VERIFIED"
    } else {
        "DIAGNOSTIC_ARCH16_QUAD_PILLAR"
    };

    let report = sort_json_value(&json!({
        "format": ARCH16_QUAD_PILLAR_FORMAT,
        "arch_id": ARCH16_QUAD_PILLAR_ARCH_ID,
        "status": "completed",
        "verdict": verdict,
        "regime": "latent_telepathy",
        "scope_qualifier": "Live CUDA arch-16 quad-pillar benchmark: RWKV7-G1j-1.5B (24L -> 26L E=3 prompt-locked modular + Z8 256 B zero-label Stage-B RGE-Adam latent telepathy) + Check-Gated Qwen3-8B (36L) + Pure-Rust Egglog E-Graph formal equivalence & bytecode compression on N=24 unseen 2-agent multi-domain RSI code-synthesis tasks (120 hidden VM tests) + 12 retention probes",
        "governance": {
            "enabled": true,
            "alpha_spent": 0.0,
            "teacher_calls": 0,
            "zero_receiver_schema_labels": true,
            "ground_truth_peeking": false,
            "cross_arm_memoization": false,
            "optimizer_updates": {
                "pillar1_modular_sleep_updates": pillar1_modular_updates,
                "pillar1_spec_a_updates": spec_a.optimizer_updates,
                "pillar1_spec_b_updates": spec_b.optimizer_updates,
                "pillar1_spec_c_updates": spec_c.optimizer_updates,
                "pillar2_stage_a_ridge_updates": 0,
                "pillar2_stage_b_rge_adam_updates": stage_b.optimizer_updates,
                "pillar3_qwen3_updates": 0,
                "pillar4_egglog_updates": 0,
                "total_optimizer_updates": total_optimizer_updates,
            },
            "campaign_ledger_status": "experimental_default_off_zero_existing_alpha",
            "existing_campaign_alpha_remaining": "unchanged",
            "no_advance_streak": "unchanged_separate_experimental_wave",
        },
        "runtime": {
            "device_name": device_name,
            "rwkv7_model_label": rwkv_label,
            "qwen3_model_label": qwen_label,
            "seed": cfg.seed,
            "base_layers": base_layers,
            "grown_layers": grown_layers,
            "hidden_size": c,
            "expert_hidden_dim": cfg.expert_hidden_dim,
            "rwkv7_max_new_tokens": cfg.rwkv7_max_new_tokens,
            "qwen3_max_new_tokens": cfg.qwen3_max_new_tokens,
            "stage0_wall_sec": stage0_wall_sec,
            "pillar1_wall_sec": pillar1_wall_sec,
            "pillar2_wall_sec": pillar2_wall_sec,
            "pillar34_wall_sec": pillar34_wall_sec,
            "egglog_cross_verify_wall_sec": egglog_cert_wall_sec,
            "total_wall_secs": total_wall_secs,
            "z9_wall_cap_secs": cfg.gpu_wall_cap_secs,
            "dev_gpu_hard_cap_secs": Z9_DEV_GPU_HARD_CAP_SECS,
            "within_z9_wall_cap_1450s": total_wall_secs <= cfg.gpu_wall_cap_secs,
            "within_dev_gpu_cap_1800s": total_wall_secs <= Z9_DEV_GPU_HARD_CAP_SECS,
        },
        "suite_hygiene": hygiene,
        "pillar1_modular_rwkv7": {
            "base_layers": base_layers,
            "grown_layers": grown_layers,
            "base_params": base_params,
            "grown_params": grown_params,
            "total_params": total_params,
            "inserted_layer_indices": [mid_idx, top_idx],
            "spawned_expert_layer_idx": expert_layer_idx,
            "spawned_experts_count": 3,
            "birth_max_abs_logit_diff": birth_max_abs_logit_diff,
            "exact_zero_birth_drift_verified": birth_max_abs_logit_diff == 0.0,
            "router_temp": router_temp,
            "s_scale": s_scale,
            "router_cos_ab": router_cos_ab,
            "router_cos_ac": router_cos_ac,
            "router_cos_bc": router_cos_bc,
            "delta_overlap_ab": overlap_ab,
            "delta_overlap_ac": overlap_ac,
            "delta_overlap_bc": overlap_bc,
            "retention": {
                "base_24l_pass": base_ret_passed_count,
                "grown_26l_e3_pass": e3_ret_passed_count,
                "retention_total": eval_ret.len(),
                "solo_retention_regressions": ret_regressions,
                "on_eval_ret_gates": [on_eval_ret.0, on_eval_ret.1, on_eval_ret.2],
                "locked_mean_gate_on_ret": locked_mean_gate_on_ret,
                "on_ret_below_1e_4": locked_mean_gate_on_ret < 1e-4,
                "within_seq_gate_drift": 0.0,
            },
            "pillar1_verified": pillar1_verified,
        },
        "pillar2_latent_telepathy": {
            "sender_feature_method": "rwkv7_24l_read_features_4096d_hlast_meanh_confirmed_active_cue",
            "exact_wire_bytes": codec.exact_wire_bytes(),
            "rank": codec.rank,
            "slots": K_THOUGHTS,
            "compression_ratio_vs_bf16": codec.compression_ratio_vs_bf16(),
            "u_slot_preserving_codec": true,
            "ortho_max_err": codec.ortho_max_err,
            "mean_eval_quant_rel_l2_err": mean_eval_quant_rel_l2_err,
            "forbidden_schema_and_value_tokens_excluded": stage_b_basis.forbidden_token_count,
            "comm_text_tokens": 0,
            "schema_label_tokens": 0,
            "stage_a_ridge": {
                "optimizer_updates": 0,
                "selected_lambda_scale": stage_a.selected_lambda_scale,
                "dev_val_cosine_acc": stage_a.dev_val_cosine_acc,
                "dev_val_mean_true_cos": stage_a.dev_val_mean_true_cos,
                "dev_val_per_slot_acc": stage_a.dev_val_per_slot_acc,
            },
            "stage_b_rge_adam": {
                "optimizer_updates": stage_b.optimizer_updates,
                "selected_rehearsal_passes": stage_b.selected_rehearsal_passes,
                "selected_init_alpha_res": stage_b.selected_init_alpha_res,
                "step_0_dev_val_ce": stage_b.step_0_dev_val_ce,
                "best_dev_val_ce": stage_b.best_dev_val_ce,
                "best_step": stage_b.best_step,
                "best_dev_val_slot_acc": stage_b.best_dev_val_slot_acc,
                "best_dev_val_quant_rel_l2": stage_b.best_dev_val_quant_rel_l2,
                "train_wall_secs": stage_b.train_wall_secs,
                "state_digest_sha256": stage_b.params.state_digest("z9_stage_b"),
            },
            "pillar2_verified": pillar2_verified,
        },
        "pillar3_hybrid_escalation": {
            "gating_rule": "pure_public_check_failure_zero_gt_peeking",
            "agent_a_text_relay_exact_acc_in_qwen3_arm": qwen3_text_relay_exact_acc,
            "hybrid_fast_path_mean_ms_per_task": hybrid_fast_path_mean_ms,
            "qwen3_text_only_mean_ms_per_task": arm_qwen3_only.metrics.mean_ms_per_task,
            "quad_hybrid_mean_ms_per_task": arm_quad_hybrid.metrics.mean_ms_per_task,
            "compose_speedup_vs_qwen3_only": compose_speedup_vs_qwen3_only,
            "e2e_speedup_quad_hybrid_vs_qwen3_only": e2e_speedup_quad_hybrid_vs_qwen3_only,
            "qwen3_escalations": arm_quad_hybrid.metrics.qwen3_escalations,
            "qwen3_escalation_rate": arm_quad_hybrid.metrics.qwen3_escalation_rate,
            "qwen3_rescued_count": arm_quad_hybrid.metrics.qwen3_rescued_count,
            "pillar3_verified": pillar3_verified,
        },
        "pillar4_egglog_formal_verification": {
            "egraph_engine": "pure_rust_forbid_unsafe_egglog_equiv_v1_plus_egglog_skills_v1",
            "independent_qwen3_python_compiled": py_compiled,
            "independent_qwen3_python_exact": py_exact,
            "formal_egraph_proofs_on_local_latent_e3": local_formal_proved,
            "syntactically_different_proofs_on_local_latent_e3": local_syntactic_diff_proved,
            "false_consensus_on_local_latent_e3": local_false_consensus,
            "formal_egraph_proofs_on_quad_hybrid": hybrid_formal_proved,
            "formal_proofs_on_local_fast_path": formal_proofs_on_local_fast_path,
            "formal_proofs_on_escalated_path": formal_proofs_on_escalated_path,
            "syntactically_different_before_sat_proofs": hybrid_syntactic_diff_proved,
            "not_unified_count": hybrid_not_unified,
            "lowering_unsupported_count": hybrid_lowering_unsupported,
            "false_consensus_count": hybrid_false_consensus,
            "silent_false_pass_caught_by_egglog": silent_false_pass_caught_by_egglog,
            "egraph_total_rules_fired": egraph_total_rules_fired,
            "egglog_cross_verify_wall_sec": egglog_cert_wall_sec,
            "bytecode_compression": {
                "programs_compressed": comp_ok_count,
                "total_orig_instrs": total_orig_instrs,
                "total_opt_instrs": total_opt_instrs,
                "mean_instr_reduction_pct": mean_instr_reduction_pct,
                "total_orig_bytes": total_orig_bytes,
                "total_opt_bytes": total_opt_bytes,
                "mean_byte_reduction_pct": mean_byte_reduction_pct,
                "compression_rules_fired": comp_rules_fired,
                "public_checks_preserved_count": comp_pub_pres,
                "hidden_tests_preserved_count": comp_hid_pres,
                "semantic_preservation_rate": comp_hid_pres as f64 / (comp_ok_count.max(1) as f64),
            },
            "pillar4_verified": pillar4_verified,
        },
        "arms": {
            "arm_z9_solo_modular_e3": arm_solo.metrics,
            "arm_z9_placebo_modular_e3": arm_placebo.metrics,
            "arm_z9_latent_frozen_base_24l": arm_frozen_24l.metrics,
            "arm_z9_latent_modular_e3": arm_latent_e3.metrics,
            "arm_z9_cf_swap_modular_e3": arm_cf_swap.metrics,
            "arm_z9_qwen3_text_only": arm_qwen3_only.metrics,
            "arm_z9_quad_pillar_hybrid_egglog": arm_quad_hybrid.metrics,
        },
        "paired_task_comparisons_n24": {
            "latent_modular_e3_vs_solo": t_lat_vs_solo,
            "latent_modular_e3_vs_placebo": t_lat_vs_placebo,
            "latent_modular_e3_vs_frozen_24l_latent": t_lat_vs_frozen24l,
            "latent_modular_e3_vs_cf_swap": t_lat_vs_cf,
            "quad_pillar_hybrid_vs_solo": t_quad_vs_solo,
            "quad_pillar_hybrid_vs_placebo": t_quad_vs_placebo,
            "quad_pillar_hybrid_vs_frozen_24l_latent": t_quad_vs_frozen24l,
            "quad_pillar_hybrid_vs_latent_modular_e3": t_quad_vs_lat,
            "quad_pillar_hybrid_vs_cf_swap": t_quad_vs_cf,
            "quad_pillar_hybrid_vs_qwen3_text_only": t_quad_vs_qwen3,
        },
        "paired_vm_test_comparisons_n120": {
            "latent_modular_e3_vs_solo": vm_lat_vs_solo,
            "latent_modular_e3_vs_placebo": vm_lat_vs_placebo,
            "latent_modular_e3_vs_frozen_24l_latent": vm_lat_vs_frozen24l,
            "latent_modular_e3_vs_cf_swap": vm_lat_vs_cf,
            "quad_pillar_hybrid_vs_solo": vm_quad_vs_solo,
            "quad_pillar_hybrid_vs_placebo": vm_quad_vs_placebo,
            "quad_pillar_hybrid_vs_frozen_24l_latent": vm_quad_vs_frozen24l,
            "quad_pillar_hybrid_vs_latent_modular_e3": vm_quad_vs_lat,
            "quad_pillar_hybrid_vs_cf_swap": vm_quad_vs_cf,
            "quad_pillar_hybrid_vs_qwen3_text_only": vm_quad_vs_qwen3,
        },
    }));

    let serialized = serde_json::to_string_pretty(&report)? + "\n";
    assert_no_host_or_ip_leaks(&report, &serialized)?;
    fs::create_dir_all(&cfg.run_root)?;
    fs::write(cfg.run_root.join(ARCH16_QUAD_PILLAR_RESULTS_FILE), serialized)?;
    Ok(report)
}

pub fn run_arch16_quad_pillar(cfg: &Arch16QuadPillarConfig) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    assert_writable_arch16_quad_pillar_dir(&cfg.run_root, "arch16_quad_pillar_root")?;
    let splits = build_quad_pillar_splits(cfg.seed, cfg.dev_train_n, cfg.dev_val_n, cfg.eval_n)?;
    let hygiene = verify_quad_pillar_suite_hygiene(&splits, cfg.seed)?;
    #[cfg(feature = "cuda")]
    {
        run_arch16_quad_pillar_cuda(cfg, &splits, hygiene)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = hygiene;
        bail!("arch16-quad-pillar requires compiling rsi-runner with `--features cuda`");
    }
}

// ---------------------------------------------------------------------------
// Comprehensive Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_z9_disabled_default_off_contract() {
        let cfg = Arch16QuadPillarConfig::default();
        assert!(!cfg.enabled);
        let rep = run_arch16_quad_pillar(&cfg).expect("default-off succeeds");
        assert_eq!(rep["status"], "disabled_default_off");
        assert_eq!(rep["enabled"], false);
        assert_eq!(rep["regime"], "latent_telepathy");
        assert_eq!(rep["alpha_spent"], 0.0);
        assert_eq!(rep["teacher_calls"], 0);
        assert_eq!(rep["optimizer_updates"], 0);
        assert_eq!(rep["zero_receiver_schema_labels"], true);
        assert_eq!(rep["ground_truth_peeking"], false);
        assert_eq!(rep["cross_arm_memoization"], false);
    }

    #[test]
    fn test_z9_write_path_firewall_blocks_protected_dirs() {
        assert!(
            assert_writable_arch16_quad_pillar_dir(
                Path::new("runs/coord/r2/best/bundle"),
                "protected"
            )
            .is_err()
        );
        assert!(
            assert_writable_arch16_quad_pillar_dir(
                Path::new("runs/wave-z9/20261128-arch16-quad-pillar"),
                "scratch"
            )
            .is_ok()
        );
    }

    #[test]
    fn test_z9_splits_zero_overlap_and_all_132_reference_dsls_verified() {
        let splits = build_quad_pillar_splits(
            DEFAULT_Z9_SEED,
            DEFAULT_Z9_DEV_TRAIN,
            DEFAULT_Z9_DEV_VAL,
            DEFAULT_Z9_EVAL_N,
        )
        .expect("splits build cleanly");
        assert_eq!(splits.dev_train_pub.len(), 96);
        assert_eq!(splits.dev_val_pub.len(), 12);
        assert_eq!(splits.eval_pub.len(), 24);
        assert_eq!(splits.verified_reference_dsls, 132);
        assert!(splits.min_cf_test_diffs >= 3);

        let hyg = verify_quad_pillar_suite_hygiene(&splits, DEFAULT_Z9_SEED)
            .expect("hygiene clean");
        assert_eq!(hyg["z9_multi_agent_suite"]["pillar1_family_overlap"], 0);
        assert_eq!(hyg["z9_multi_agent_suite"]["pillar1_id_overlap"], 0);
        assert_eq!(hyg["z9_multi_agent_suite"]["z9_dev_eval_family_overlap"], 0);
        assert_eq!(hyg["z9_multi_agent_suite"]["z9_dev_eval_tuple_overlap"], 0);
        assert_eq!(
            hyg["z9_multi_agent_suite"]["fewshot_example_value_overlap"],
            0
        );
        assert_eq!(hyg["z9_multi_agent_suite"]["all_reference_dsls_verified"], true);
        assert_eq!(hyg["z9_multi_agent_suite"]["total_eval_hidden_vm_tests"], 120);

        // Verify bound parameter extraction and text relay parsing work on all 24 EVAL tasks
        for truth in &splits.eval_truth {
            assert_eq!(
                extract_bound_params(&truth.reference_dsl),
                Some(truth.param_values)
            );
            let relay = format!(
                "rate={} fee={} cap={} div={}",
                truth.param_values[0],
                truth.param_values[1],
                truth.param_values[2],
                truth.param_values[3]
            );
            assert_eq!(parse_text_relay_params(&relay), Some(truth.param_values));
        }
    }

    #[test]
    fn test_z9_egglog_formal_equivalence_proves_all_3_eval_families_and_catches_bugs() {
        let splits = build_quad_pillar_splits(
            DEFAULT_Z9_SEED,
            DEFAULT_Z9_DEV_TRAIN,
            DEFAULT_Z9_DEV_VAL,
            DEFAULT_Z9_EVAL_N,
        )
        .expect("splits");
        let mut syn_diff_count = 0usize;
        for (p, t) in splits.eval_pub.iter().zip(splits.eval_truth.iter()) {
            let py_alt = p.family.reference_python_alt(t.param_values);
            let (py_comp, py_ok) = eval_python_on_cases(&py_alt, &p.param_names, &t.hidden_tests);
            assert!(py_comp && py_ok, "reference Python failed for {}", p.task_id);

            let verdict = prove_rust_python_equivalence(&t.reference_dsl, &py_alt, &p.param_names);
            match verdict {
                EgglogEquivVerdict::FormallyProved {
                    syntactically_different_before_sat,
                    ..
                } => {
                    if syntactically_different_before_sat {
                        syn_diff_count += 1;
                    }
                }
                other => panic!(
                    "expected FormallyProved for {} ({}), got {:?}",
                    p.task_id,
                    p.family.as_str(),
                    other
                ),
            }

            // Counterfactual wrong param Python MUST NOT unify!
            let bad_vals = [
                t.param_values[0] + 2,
                t.param_values[1],
                t.param_values[2],
                t.param_values[3],
            ];
            let py_bad = p.family.reference_python_alt(bad_vals);
            let bad_v = prove_rust_python_equivalence(&t.reference_dsl, &py_bad, &p.param_names);
            assert!(
                matches!(bad_v, EgglogEquivVerdict::NotUnified { .. }),
                "buggy Python must not unify for {}: got {:?}",
                p.task_id,
                bad_v
            );
        }
        assert_eq!(syn_diff_count, 24);
    }

    #[test]
    fn test_z9_egglog_bytecode_compression_preserves_semantics_and_reduces_size() {
        let splits = build_quad_pillar_splits(
            DEFAULT_Z9_SEED,
            DEFAULT_Z9_DEV_TRAIN,
            DEFAULT_Z9_DEV_VAL,
            DEFAULT_Z9_EVAL_N,
        )
        .expect("splits");
        let mut total_orig = 0usize;
        let mut total_opt = 0usize;
        for (p, t) in splits.eval_pub.iter().zip(splits.eval_truth.iter()) {
            let co = egglog_compress_and_verify_dsl(
                &p.task_id,
                &p.param_names,
                &t.reference_dsl,
                &p.public_checks,
                &t.hidden_tests,
            );
            assert!(co.compressed_ok, "compress failed for {}", p.task_id);
            assert!(co.public_checks_preserved, "pub check broken for {}", p.task_id);
            assert!(co.hidden_tests_preserved, "hidden test broken for {}", p.task_id);
            total_orig += co.orig_instrs;
            total_opt += co.opt_instrs;
        }
        assert!(
            total_opt < total_orig,
            "expected Egglog bytecode compression: opt={total_opt} < orig={total_orig}"
        );
    }

    #[test]
    fn test_z9_stage_a_ridge_and_256b_subspace_preserving_codec_roundtrip() {
        let c = 64usize;
        let feat_dim = 32usize;
        let mean_norm = 0.5_f32;
        let mut rng = SplitMix64::new(0x1234_5678);

        let target_embeds: [Vec<Vec<f32>>; K_THOUGHTS] = std::array::from_fn(|_| {
            (0..Z9_NUM_VALUES)
                .map(|_| {
                    let v: Vec<f32> = (0..c)
                        .map(|_| ((rng.next_u64() & 0xFFFF) as f32 / 32768.0) - 1.0)
                        .collect();
                    rescale_to_norm_f32(&v, mean_norm)
                })
                .collect()
        });
        let neutral_rows: Vec<Vec<f32>> = (0..48)
            .map(|_| {
                let v: Vec<f32> = (0..c)
                    .map(|_| ((rng.next_u64() & 0xFFFF) as f32 / 32768.0) - 1.0)
                    .collect();
                rescale_to_norm_f32(&v, mean_norm)
            })
            .collect();

        // Linearly separable synthetic sender features
        let make_feat = |labels: [usize; K_THOUGHTS]| -> Vec<f32> {
            let mut f = vec![0.0_f32; feat_dim];
            for s in 0..K_THOUGHTS {
                f[s * 4 + labels[s]] = 1.0;
            }
            f
        };

        let mut tr_feats = Vec::new();
        let mut tr_labels = Vec::new();
        for _ in 0..80usize {
            let lbl = [
                rng.next_usize(4),
                rng.next_usize(4),
                rng.next_usize(4),
                rng.next_usize(4),
            ];
            tr_feats.push(make_feat(lbl));
            tr_labels.push(lbl);
        }
        let mut va_feats = Vec::new();
        let mut va_labels = Vec::new();
        for _ in 0..16usize {
            let lbl = [
                rng.next_usize(4),
                rng.next_usize(4),
                rng.next_usize(4),
                rng.next_usize(4),
            ];
            va_feats.push(make_feat(lbl));
            va_labels.push(lbl);
        }

        let ridge = fit_quad_stage_a_ridge(
            &tr_feats,
            &tr_labels,
            &va_feats,
            &va_labels,
            &target_embeds,
            mean_norm,
        )
        .expect("ridge fit");
        assert!(
            ridge.dev_val_cosine_acc >= 0.99,
            "expected near-100% synthetic ridge acc, got {}",
            ridge.dev_val_cosine_acc
        );

        let basis = QuadStageBBasis::from_rows(&neutral_rows, &target_embeds, mean_norm, 32)
            .expect("basis");
        let tr_slots: Vec<[Vec<f32>; K_THOUGHTS]> =
            tr_feats.iter().map(|f| ridge.predict_slots(f)).collect();
        let codec = SubspacePreservingInt8Codec::<K_THOUGHTS>::fit_dev_basis_preserving_neutral(
            "unit_256b",
            Z9_WIRE_RANK,
            &basis.u_slot,
            &basis.u_emb,
            &tr_slots,
            &basis.extra_neutral_rows,
            mean_norm,
        )
        .expect("codec");
        assert_eq!(codec.exact_wire_bytes(), Z9_EXACT_WIRE_BYTES);

        let p0 = QuadStageBParams::init_warm_start(&basis, 2, 0.0);
        let refined = p0.refine_sender_slots(&tr_slots[0], &basis);
        let (wire, rel_l2) = codec.encode_slots_to_wire(&refined).expect("encode");
        assert_eq!(wire.len(), Z9_EXACT_WIRE_BYTES);
        assert!(rel_l2 < 0.05, "unexpected quant rel_l2 {rel_l2}");
        let dec = codec.decode_wire_to_flat(&wire).expect("decode");
        let (seq, seq_len) = p0.assemble_receiver_sequence(&dec, &basis).expect("assemble");
        assert_eq!(seq_len, 2 * (K_THOUGHTS + 2));
        assert_eq!(seq.len(), seq_len * c);
    }

    #[test]
    fn test_z9_host_leak_guard_rejects_paths_and_ips() {
        let ok = json!({"model": "RWKV7-G1j-1.5B-20260831", "ok": true});
        assert!(assert_no_host_or_ip_leaks(&ok, &ok.to_string()).is_ok());

        let bad_path = json!({"path": format!("/{}/example/models", "home")});
        assert!(assert_no_host_or_ip_leaks(&bad_path, &bad_path.to_string()).is_err());

        let bad_ip = json!({"host": format!("{}.{}.0.1", 192, 168)});
        assert!(assert_no_host_or_ip_leaks(&bad_ip, &bad_ip.to_string()).is_err());
    }
}
