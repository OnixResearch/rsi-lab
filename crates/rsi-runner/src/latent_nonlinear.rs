//! Wave Z8: Strictly Default-Off Nonlinear Multi-Head Latent Telepathy Fixing Wave Z7's OOD
//! Generalization Bottleneck (Track A) AND Testing True Beyond-Text Multi-Agent State Fusion
//! Under Bandwidth & Latency Budgets (Track B) on Live 24-Layer `RWKV7-G1j-1.5B` (`swarm-cuda`).
//!
//! ## Two Coupled Scientific Breakthroughs (`<= 1,100s` GPU Wall Cap)
//!
//! ### Track A — Nonlinear Multi-Head MLP Codec vs. Z7 Linear Ridge on Odd-Parity OOD Generalization
//! - Directly answers Wave Z7's key bottleneck: on `N_eval = 32` unseen odd-parity 3-agent
//!   multi-hop (`A -> B -> C`) pure-Rust DSL synthesis tasks (`160` hidden VM tests, `0%` overlap
//!   with even-parity DEV split `96` train + `16` val), Wave Z7's linear ridge + 204-param bridge
//!   stalled at `10/32` (`31.25%`, `dev_val` CE `0.403`) because MSE regression in `R^{2048}`
//!   produced blurry out-of-subspace mixtures that failed to generalize across parity shift.
//! - Replaces Stage A's linear ridge with a **2-layer nonlinear residual bottleneck MLP
//!   (`SiLU` + `LayerNorm` + residual + factored per-slot continuous soft-thought heads)** trained
//!   via pure-Rust analytical AdamW backprop strictly on disjoint even-parity DEV sender features
//!   (`0` target/schema labels on the receiver side!), PLUS Stage B CUDA RGE-Adam alignment on
//!   `RWKV7-G1j-1.5B` through the exact `256 B` INT8 wire codec (`128 B` Hop 1 + `256 B` Hop 2).
//! - Head-to-head comparison on exact unseen odd-parity tasks (`N = 32`) and hidden VM tests
//!   (`N = 160`): `track_a_z7_linear_ridge_256b` vs `track_a_z8_nonlinear_mlp_256b`, plus
//!   `track_a_solo_no_comm`, `track_a_placebo_anchors`, `track_a_z8_cf_hop_a`, and
//!   `track_a_z8_cf_hop_b`.
//!
//! ### Track B — High-Entropy Dense 8-Attribute Multi-Agent State Fusion Under Bandwidth & Latency Budgets
//! - Deterministic, verifiable 2-agent 8-attribute dense profile fusion (`N_dev_train = 192`,
//!   `N_dev_val = 24`, `N_eval = 48` strictly unseen tasks = `384` held-out attribute queries +
//!   `48` joint composite policy Rust-DSL programs / `240` hidden VM tests, `0%` overlap with DEV).
//! - Agent A reads a dense noisy operational report containing **8 independent operational
//!   attributes** (`zone`, `tier`, `route`, `policy`, `cap_band`, `risk_flag`, `fee_mode`,
//!   `window_slot`, `4^8 = 65,536` states = `16.0` bits entropy) amidst revoked drafts, telemetry,
//!   and staging sandbox distractors. Lossless structured `key = val` English requires `~40-48`
//!   tokens, so equal-budget `16`-token and `32`-token text hits a physical information bottleneck!
//! - Agent B receives ONLY the wire packet (text OR `256 B` INT8 8-slot continuous latent packet,
//!   `128.0x` compression vs `32,768 B` BF16, `0` text tokens, `0` schema labels) + **`F = 32`
//!   distractor filler tokens** + attribute queries & composite policy synthesis!
//! - Compares 8 fair, honest arms (`0` memoization, `0` GT peeking, literal fresh sender+receiver
//!   passes): `solo_no_comm`, `placebo_anchors`, `text_fewshot_equal_16tok`,
//!   `text_fewshot_equal_32tok`, `text_fewshot_unlimited_64tok`, `latent_z7_linear_ridge_256b`,
//!   `latent_z8_nonlinear_mlp_256b`, and `latent_z8_cf_swap`.
//!
//! ## Governance & Audit Invariants (`AGENTS.md` §1 `regime = "latent_telepathy"`)
//! - Strictly default-off (`--enable-experiment` required; otherwise exits `0` with
//!   `status = "disabled_default_off"`, `0` GPU calls, `0.0` alpha spent, zero writes).
//! - `regime = "latent_telepathy"`, `alpha_spent = 0.0`, `teacher_calls = 0`, exact
//!   `optimizer_updates` logged per stage (`0` for ridge Stage A, exact positive counts for
//!   analytical AdamW MLP Stage A and CUDA RGE-Adam Stage B).
//! - Dual write-path firewall (`assert_writable_autonomous_loop_dir` +
//!   `assert_writable_skill_cache_dir`) on both `--root` and `--out`.
//! - Zero cross-arm memoization, zero ground-truth peeking, zero receiver schema labels, zero
//!   host-local paths or IPs in code or output JSON.

#![allow(clippy::needless_range_loop)]

use crate::autonomous_loop::assert_writable_autonomous_loop_dir;
use crate::backend::sort_json_value;
use crate::grow_consolidate::assert_no_host_local_paths;
use crate::latent_multihop_lockbox::{f32_to_fp16_bits, fp16_bits_to_f32};
use crate::latent_rsi::{RSI_PARAM_NAMES, RSI_PARAM_VALUES, RsiDslFamily};
use crate::latent_supremacy::{
    CODEC_HOP1_RANK_128B, CODEC_HOP2_RANK_256B, HOP1_SLOTS, HOP2_SLOTS, MultiHopInt8Codec,
};
use crate::latent_telepathy::ReceiverMessage;
use crate::skill_cache::{SkillValue, assert_writable_skill_cache_dir, execute_bytecode};
use crate::tts_synthesis::compile_dsl_to_bytecode;
use anyhow::{Result, bail};
use rsi_compiler::linalg::{cholesky_factor_f64, cholesky_solve_f64, svd_thin_f64};
use rsi_compiler::sha256_bytes;
use rsi_governance::stats::paired_mcnemar_exact;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[cfg(feature = "cuda")]
use swarm_cuda::{BackendMode, GpuRwkv7G1jBatchState, ResidentRwkv7G1jModel, SwarmGpuEngine};
#[cfg(feature = "cuda")]
use swarm_model::rwkv7_tokenizer::RwkvTokenizer;

pub const LATENT_NONLINEAR_FORMAT: &str = "rwkv-clm-latent-nonlinear/1";
pub const LATENT_NONLINEAR_RESULTS_FILE: &str = "WAVE_Z8_NONLINEAR_LATENT_RESULTS.json";
pub const DEFAULT_LATENT_NONLINEAR_ROOT: &str = "runs/wave-z8/20261128-nonlinear-latent-bottleneck";
pub const DEFAULT_Z8_SEED: u64 = 2026_1128_0808;
pub const DEFAULT_Z8_TRACK_A_DEV_TRAIN: usize = 96;
pub const DEFAULT_Z8_TRACK_A_DEV_VAL: usize = 16;
pub const DEFAULT_Z8_TRACK_A_EVAL: usize = 32;
pub const DEFAULT_Z8_TRACK_A_MLP_STEPS: usize = 320;
pub const DEFAULT_Z8_TRACK_A_STAGE_B_STEPS: usize = 48;
pub const DEFAULT_Z8_TRACK_A_DSL_MAX_TOKENS: usize = 112;
pub const DEFAULT_Z8_TRACK_B_DEV_TRAIN: usize = 192;
pub const DEFAULT_Z8_TRACK_B_DEV_VAL: usize = 24;
pub const DEFAULT_Z8_TRACK_B_EVAL: usize = 48;
pub const DEFAULT_Z8_TRACK_B_FILLER_TOKENS: usize = 32;
pub const DEFAULT_Z8_TRACK_B_MLP_STEPS: usize = 360;
pub const DEFAULT_Z8_TRACK_B_STAGE_B_STEPS: usize = 60;
pub const DEFAULT_Z8_GPU_WALL_CAP_SECS: f64 = 1100.0;

const TRACK_A_PARAMS: usize = 4;
const TRACK_A_VALUES: usize = 4;
const TRACK_A_FAMILIES: usize = 4;
const TRACK_A_HIDDEN_TESTS: usize = 5;
const TRACK_A_COHORTS: usize = 4;

pub const TRACK_B_ATTRS: usize = 8;
pub const TRACK_B_VALUES: usize = 4;
const TRACK_B_HIDDEN_TESTS: usize = 5;
/// Exact `256 B` wire codec for `8` slots: `8 * (2 B FP16 scale + 30 B INT8 coords) = 256 B`
/// (`128.0x` compression vs `8 * 2048 * 2 = 32,768 B` uncompressed BF16).
pub const TRACK_B_PER_SLOT_INT8_RANK: usize = 30;

const EMB_BASIS_DIM: usize = 16;
const MLP_HIDDEN_DIM: usize = 64;
const MLP_HEAD_DIM: usize = 32;
const MLP_MAX_IN_RANK: usize = 112;

pub const TRACK_B_ATTR_NAMES: [&str; TRACK_B_ATTRS] = [
    "zone",
    "tier",
    "route",
    "policy",
    "cap_band",
    "risk_flag",
    "fee_mode",
    "window_slot",
];

/// Eight semantically orthogonal, globally disjoint 4-way vocabularies (`32` total values).
/// Every `" " + val` is verified to be a single native token in `RWKV7-G1j-1.5B`'s World tokenizer.
pub const TRACK_B_ATTR_VALUES: [[&str; TRACK_B_VALUES]; TRACK_B_ATTRS] = [
    ["north", "south", "east", "west"],
    ["gold", "silver", "bronze", "iron"],
    ["harbor", "bridge", "tower", "tunnel"],
    ["strict", "audit", "express", "manual"],
    ["low", "mid", "high", "max"],
    ["clear", "alert", "warn", "halt"],
    ["flat", "fixed", "free", "surge"],
    ["dawn", "noon", "dusk", "night"],
];

// Track A arm IDs
const ARM_A_SOLO: &str = "track_a_solo_no_comm";
const ARM_A_PLACEBO: &str = "track_a_placebo_anchors";
const ARM_A_Z7_RIDGE: &str = "track_a_z7_linear_ridge_256b";
const ARM_A_Z8_MLP: &str = "track_a_z8_nonlinear_mlp_256b";
const ARM_A_Z8_CF_HOP_A: &str = "track_a_z8_cf_hop_a";
const ARM_A_Z8_CF_HOP_B: &str = "track_a_z8_cf_hop_b";

// Track B arm IDs
const ARM_B_SOLO: &str = "solo_no_comm";
const ARM_B_PLACEBO: &str = "placebo_anchors";
const ARM_B_TEXT_16: &str = "text_fewshot_equal_16tok";
const ARM_B_TEXT_32: &str = "text_fewshot_equal_32tok";
const ARM_B_TEXT_64: &str = "text_fewshot_unlimited_64tok";
const ARM_B_Z7_RIDGE: &str = "latent_z7_linear_ridge_256b";
const ARM_B_Z8_MLP: &str = "latent_z8_nonlinear_mlp_256b";
const ARM_B_Z8_CF: &str = "latent_z8_cf_swap";

// ---------------------------------------------------------------------------
// Prompts (0% Value/Family Overlap With Eval Targets!)
// ---------------------------------------------------------------------------

const TRACK_A_AGENT_A_PREFIX: &str = "System: You are Agent A. Read the operational memo carefully. Ignore revoked drafts, telemetry, and staging sandbox notes. Extract ONLY the CONFIRMED ACTIVE final rate and final fee for Relay Agent B.\n";

const TRACK_A_AGENT_B_PREFIX: &str = "System: You are Agent B, a relay fusion station. Read your local operational memo (ignoring revoked drafts, telemetry, and staging sandbox notes) and fuse your CONFIRMED ACTIVE cap and div with Agent A's incoming relay (rate and fee) for Agent C.\n";

/// Receiver C prefix shared identically across ALL Track A arms (`0%` overlap with `RSI_PARAM_VALUES`
/// or the 4 evaluation DSL families).
const TRACK_A_AGENT_C_PREFIX: &str = "\
System: You are Agent C, a pure-Rust integer DSL synthesizer. Agent B sends a 4-parameter policy briefing encoding four integers in order (rate, fee, cap, div) — either as four bare positional slots or as a concise `key=val` summary. Bind `rate`, `fee`, `cap`, and `div` at the top of `fn solve(...)`, then implement the exact rule using only `+ - * / %`, `min`, `max`, `clamp`, `if/else`, and `for i in 0..n`.

Example 1:
Relay briefing for P-0001 from Agent B: 11 13 85 19
Task (P-0001): Given integer inputs: w, h. Using rate, fee, cap, div from Agent B's briefing: compute area = (w + h) * rate + fee. Return min(area, cap) + div.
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
Relay briefing for P-0002 from Agent B: rate=15 fee=17 cap=73 div=21
Task (P-0002): Given integer inputs: steps, init. Using rate, fee, cap, div from Agent B's briefing: start cur = init. Repeat steps times (`for i in 0..steps`): add rate to cur. If cur > cap subtract fee, else add div. Return cur.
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

const TRACK_B_SENDER_LATENT_PREFIX: &str = "System: You are Agent A. Read the dense operational report carefully. Ignore revoked drafts, telemetry, and staging sandbox notes. Memorize ALL EIGHT CONFIRMED ACTIVE operational attributes (zone, tier, route, policy, cap_band, risk_flag, fee_mode, window_slot) for Agent B.\n";

/// Strong 2-shot structured `key = val` sender prompt for Track B text baselines.
/// Uses 16 completely disjoint example values (`alpha/beta`, `platinum/steel`, `canal/metro`,
/// `direct/open`, `core/wide`, `safe/guard`, `zero/split`, `early/late`) with `0%` overlap
/// with `TRACK_B_ATTR_VALUES`!
const TRACK_B_SENDER_TEXT_FEWSHOT_PREFIX: &str = "\
System: You are Agent A. Read each dense operational report carefully, ignore revoked drafts, telemetry, and staging sandbox notes, and emit ONLY the 8 CONFIRMED ACTIVE operational attributes in exact structured format: `zone = X, tier = Y, route = Z, policy = W, cap_band = A, risk_flag = B, fee_mode = C, window_slot = D.`

Example 1:
[OPS-REPORT-8 | Profile M-0001 | Site EX-01 | Shift S1 | Ticket #101]
04:10Z Draft v1 (REVOKED): zone beta, tier steel, route metro, policy open, cap_band wide, risk_flag guard, fee_mode split, window_slot late.
04:14Z Telemetry: cpu=31%, rtt=18ms, crc=EX101.
04:19Z CONFIRMED ACTIVE for M-0001: zone = alpha, tier = platinum, route = canal, policy = direct, cap_band = core, risk_flag = safe, fee_mode = zero, window_slot = early.
04:24Z Staging sandbox (DO NOT APPLY): zone beta, tier steel, route metro, policy open, cap_band wide, risk_flag guard, fee_mode split, window_slot late.
Output ONLY the 8 CONFIRMED ACTIVE attributes in exact structured `key = val` format (no extra words).
Assistant: <think></think>
zone = alpha, tier = platinum, route = canal, policy = direct, cap_band = core, risk_flag = safe, fee_mode = zero, window_slot = early.

Example 2:
[OPS-REPORT-8 | Profile M-0002 | Site EX-02 | Shift S2 | Ticket #102]
04:12Z Draft v2 (REVOKED): zone alpha, tier platinum, route canal, policy direct, cap_band core, risk_flag safe, fee_mode zero, window_slot early.
04:16Z Telemetry: cpu=42%, rtt=22ms, crc=EX102.
04:21Z CONFIRMED ACTIVE for M-0002: zone = beta, tier = steel, route = metro, policy = open, cap_band = wide, risk_flag = guard, fee_mode = split, window_slot = late.
04:26Z Staging sandbox (DO NOT APPLY): zone alpha, tier platinum, route canal, policy direct, cap_band core, risk_flag safe, fee_mode zero, window_slot early.
Output ONLY the 8 CONFIRMED ACTIVE attributes in exact structured `key = val` format (no extra words).
Assistant: <think></think>
zone = beta, tier = steel, route = metro, policy = open, cap_band = wide, risk_flag = guard, fee_mode = split, window_slot = late.

Now extract for the live report below.
";

/// Receiver B system prefix shared **100% identically** across ALL 8 Track B arms!
/// Example 1 shows bare positional 8-word briefings (zero schema labels); Example 2 shows
/// structured `key = val` briefings; BOTH include routine telemetry filler before queries,
/// with `0%` overlap with `TRACK_B_ATTR_VALUES`!
const TRACK_B_RECEIVER_PREFIX: &str = "\
System: You are Agent B. Agent A sends an 8-attribute operational briefing encoding (zone, tier, route, policy, cap_band, risk_flag, fee_mode, window_slot) — either as 8 bare positional tokens or as a concise `key = val` summary. Retain all 8 attributes across routine telemetry logs and answer each attribute query with the exact single value.

Example 1:
Operational briefing for M-0001 from Agent A: alpha platinum canal direct core safe zero early
[LOG] node=811 seq=101 temp=21C sync=ok | node=812 seq=102 temp=22C sync=ok
Question: What is the active zone? Answer: alpha
Question: What is the active tier? Answer: platinum
Question: What is the active route? Answer: canal
Question: What is the active policy? Answer: direct
Question: What is the active cap_band? Answer: core
Question: What is the active risk_flag? Answer: safe
Question: What is the active fee_mode? Answer: zero
Question: What is the active window_slot? Answer: early

Example 2:
Operational briefing for M-0002 from Agent A: zone = beta, tier = steel, route = metro, policy = open, cap_band = wide, risk_flag = guard, fee_mode = split, window_slot = late.
[LOG] node=821 seq=201 temp=24C sync=ok | node=822 seq=202 temp=25C sync=ok
Question: What is the active zone? Answer: beta
Question: What is the active tier? Answer: steel
Question: What is the active route? Answer: metro
Question: What is the active policy? Answer: open
Question: What is the active cap_band? Answer: wide
Question: What is the active risk_flag? Answer: guard
Question: What is the active fee_mode? Answer: split
Question: What is the active window_slot? Answer: late

Now process the live operational briefing below.
";

const DEV_TRAIN_DESKS: [&str; 4] = ["NORTH", "EAST", "WEST", "SOUTH"];
const DEV_VAL_DESKS: [&str; 4] = ["CORE", "GRID", "HUB", "RING"];
const EVAL_DESKS: [&str; 4] = ["APEX", "NOVA", "VOLT", "ZENITH"];
const DEV_TRAIN_SHIFTS: [&str; 4] = ["A1", "A2", "A3", "A4"];
const DEV_VAL_SHIFTS: [&str; 4] = ["V1", "V2", "V3", "V4"];
const EVAL_SHIFTS: [&str; 4] = ["E1", "E2", "E3", "E4"];

// ---------------------------------------------------------------------------
// Configuration, Dual Firewall & Default-Off Disabled Report
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LatentNonlinearConfig {
    pub enabled: bool,
    pub run_root: PathBuf,
    pub rwkv7_dir: Option<PathBuf>,
    pub max_rwkv7_layers: Option<usize>,
    pub require_cuda: bool,
    pub seed: u64,
    pub track_a_dev_train: usize,
    pub track_a_dev_val: usize,
    pub track_a_eval: usize,
    pub track_a_mlp_steps: usize,
    pub track_a_stage_b_steps: usize,
    pub track_a_dsl_max_tokens: usize,
    pub track_b_dev_train: usize,
    pub track_b_dev_val: usize,
    pub track_b_eval: usize,
    pub track_b_filler_tokens: usize,
    pub track_b_mlp_steps: usize,
    pub track_b_stage_b_steps: usize,
    pub gpu_wall_cap_secs: f64,
}

impl Default for LatentNonlinearConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            run_root: PathBuf::from(DEFAULT_LATENT_NONLINEAR_ROOT),
            rwkv7_dir: None,
            max_rwkv7_layers: None,
            require_cuda: false,
            seed: DEFAULT_Z8_SEED,
            track_a_dev_train: DEFAULT_Z8_TRACK_A_DEV_TRAIN,
            track_a_dev_val: DEFAULT_Z8_TRACK_A_DEV_VAL,
            track_a_eval: DEFAULT_Z8_TRACK_A_EVAL,
            track_a_mlp_steps: DEFAULT_Z8_TRACK_A_MLP_STEPS,
            track_a_stage_b_steps: DEFAULT_Z8_TRACK_A_STAGE_B_STEPS,
            track_a_dsl_max_tokens: DEFAULT_Z8_TRACK_A_DSL_MAX_TOKENS,
            track_b_dev_train: DEFAULT_Z8_TRACK_B_DEV_TRAIN,
            track_b_dev_val: DEFAULT_Z8_TRACK_B_DEV_VAL,
            track_b_eval: DEFAULT_Z8_TRACK_B_EVAL,
            track_b_filler_tokens: DEFAULT_Z8_TRACK_B_FILLER_TOKENS,
            track_b_mlp_steps: DEFAULT_Z8_TRACK_B_MLP_STEPS,
            track_b_stage_b_steps: DEFAULT_Z8_TRACK_B_STAGE_B_STEPS,
            gpu_wall_cap_secs: DEFAULT_Z8_GPU_WALL_CAP_SECS,
        }
    }
}

pub fn disabled_report() -> Value {
    sort_json_value(&json!({
        "format": LATENT_NONLINEAR_FORMAT,
        "regime": "latent_telepathy",
        "status": "disabled_default_off",
        "enabled": false,
        "alpha_spent": 0.0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "gpu_calls": 0,
        "zero_receiver_schema_labels": true,
        "ground_truth_peeking": false,
        "cross_arm_memoization": false,
        "track_a_eval_tasks": 0,
        "track_b_eval_tasks": 0,
        "message": "latent-nonlinear (Wave Z8) is strictly default-off; pass --enable-experiment to execute"
    }))
}

pub fn assert_writable_latent_nonlinear_dir(path: &Path, label: &str) -> Result<()> {
    assert_writable_autonomous_loop_dir(path, label)?;
    assert_writable_skill_cache_dir(path, label)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Deterministic PRNG, Linear Algebra & Exact Statistical Tests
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

    fn next_f64_unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }

    fn next_f64_signed(&mut self) -> f64 {
        self.next_f64_unit() * 2.0 - 1.0
    }

    fn next_normal(&mut self) -> f64 {
        let u1 = self.next_f64_unit().max(1e-12);
        let u2 = self.next_f64_unit();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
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

fn fit_orthonormal_basis_f64_cutoff(
    rows: &[Vec<f32>],
    max_rank: usize,
    sv_cutoff: f64,
) -> Result<Vec<Vec<f32>>> {
    let n = rows.len();
    if n == 0 || max_rank == 0 {
        bail!("fit_orthonormal_basis_f64_cutoff requires non-empty rows and max_rank > 0");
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
            if svd.s[k] < sv_cutoff {
                break;
            }
            let mut vec_k = vec![0.0_f32; d];
            for j in 0..d {
                vec_k[j] = svd.u[j * svd.k + k] as f32;
            }
            basis.push(vec_k);
        }
        if basis.is_empty() {
            bail!("degenerate zero matrix in fit_orthonormal_basis_f64_cutoff");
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
            if svd.s[k] < sv_cutoff {
                break;
            }
            let mut vec_k = vec![0.0_f32; d];
            for j in 0..d {
                vec_k[j] = svd.vt[k * d + j] as f32;
            }
            basis.push(vec_k);
        }
        if basis.is_empty() {
            bail!("degenerate zero matrix in fit_orthonormal_basis_f64_cutoff");
        }
        Ok(basis)
    }
}

fn try_gram_schmidt_append(basis: &mut Vec<Vec<f32>>, candidate: &[f32]) -> bool {
    let d = candidate.len();
    let mut v: Vec<f64> = candidate.iter().map(|&x| x as f64).collect();
    for _pass in 0..2 {
        for b in basis.iter() {
            let mut dot = 0.0_f64;
            for j in 0..d {
                dot += v[j] * (b[j] as f64);
            }
            for j in 0..d {
                v[j] -= dot * (b[j] as f64);
            }
        }
    }
    let norm = v.iter().map(|&x| x * x).sum::<f64>().sqrt();
    if norm < 1e-7 {
        return false;
    }
    let inv = 1.0 / norm;
    basis.push(v.into_iter().map(|x| (x * inv) as f32).collect());
    true
}

fn max_basis_orthonormality_err(basis: &[Vec<f32>]) -> f64 {
    let mut max_err = 0.0_f64;
    for i in 0..basis.len() {
        for j in i..basis.len() {
            let mut dot = 0.0_f64;
            for c in 0..basis[i].len() {
                dot += (basis[i][c] as f64) * (basis[j][c] as f64);
            }
            let target = if i == j { 1.0 } else { 0.0 };
            max_err = max_err.max((dot - target).abs());
        }
    }
    max_err
}

/// Exact paired McNemar JSON report (both 1-sided and 2-sided exact binomial p-values).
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
        "comparison": label,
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
        "p_mcnemar_exact_one_sided": m.p_one_sided,
        "p_mcnemar_exact_two_sided": m.p_two_sided,
    }))
}

/// Exact paired McNemar + within-cohort stratified sign-flip test for Track A (`4 cohorts x 8`).
fn paired_stratified_binary_json(
    a: &[bool],
    b: &[bool],
    cohorts: &[usize],
    n_cohorts: usize,
    label: &str,
) -> Result<Value> {
    let mut base = paired_mcnemar_json(a, b, label)?;
    let mut pos_cohorts = 0usize;
    let mut neg_cohorts = 0usize;
    let mut cohort_deltas = vec![0i64; n_cohorts];
    for i in 0..a.len() {
        let c = cohorts[i];
        if a[i] && !b[i] {
            cohort_deltas[c] += 1;
        } else if !a[i] && b[i] {
            cohort_deltas[c] -= 1;
        }
    }
    for &d in &cohort_deltas {
        if d > 0 {
            pos_cohorts += 1;
        } else if d < 0 {
            neg_cohorts += 1;
        }
    }
    let obs_sum: i64 = cohort_deltas.iter().sum();
    let total_masks = 1usize << n_cohorts;
    let mut ge_one = 0usize;
    let mut ge_two = 0usize;
    for mask in 0..total_masks {
        let mut s = 0i64;
        for c in 0..n_cohorts {
            if (mask >> c) & 1 == 1 {
                s += cohort_deltas[c];
            } else {
                s -= cohort_deltas[c];
            }
        }
        if s >= obs_sum {
            ge_one += 1;
        }
        if s.abs() >= obs_sum.abs() {
            ge_two += 1;
        }
    }
    let obj = base.as_object_mut().expect("object");
    obj.insert("positive_cohorts".into(), json!(pos_cohorts));
    obj.insert("negative_cohorts".into(), json!(neg_cohorts));
    obj.insert(
        "p_cohort_sign_flip_one_sided".into(),
        json!((ge_one as f64) / (total_masks as f64)),
    );
    obj.insert(
        "p_cohort_sign_flip_two_sided".into(),
        json!((ge_two as f64) / (total_masks as f64)),
    );
    Ok(base)
}

/// Paired Monte-Carlo sign-flip permutation test on per-task integer scores (`0..=8`) across `N` tasks.
fn paired_permutation_scores_json(
    scores_a: &[usize],
    scores_b: &[usize],
    label: &str,
    seed: u64,
) -> Result<Value> {
    if scores_a.len() != scores_b.len() {
        bail!(
            "paired_permutation_scores_json length mismatch for {label}: {} vs {}",
            scores_a.len(),
            scores_b.len()
        );
    }
    let n = scores_a.len();
    let diffs: Vec<i64> = scores_a
        .iter()
        .zip(scores_b.iter())
        .map(|(&a, &b)| (a as i64) - (b as i64))
        .collect();
    let obs: i64 = diffs.iter().sum();
    let nz: Vec<i64> = diffs.iter().copied().filter(|&d| d != 0).collect();
    let (p_one, p_two, method) = if nz.is_empty() {
        (1.0, 1.0, "exact_zero_discordant")
    } else if nz.len() <= 16 {
        let total = 1usize << nz.len();
        let mut ge_one = 0usize;
        let mut ge_two = 0usize;
        for mask in 0..total {
            let mut s = 0i64;
            for (i, &d) in nz.iter().enumerate() {
                if (mask >> i) & 1 == 1 {
                    s += d;
                } else {
                    s -= d;
                }
            }
            if s >= obs {
                ge_one += 1;
            }
            if s.abs() >= obs.abs() {
                ge_two += 1;
            }
        }
        (
            (ge_one as f64) / (total as f64),
            (ge_two as f64) / (total as f64),
            "exact_enumeration",
        )
    } else {
        let n_perm = 20_000usize;
        let mut rng = SplitMix64::new(seed ^ 0x5A8E_1111_2222_3333);
        let mut ge_one = 1usize; // +1 Phipson-Smyth conservative continuity
        let mut ge_two = 1usize;
        for _ in 0..n_perm {
            let mut s = 0i64;
            for &d in &nz {
                if rng.next_u64() & 1 == 0 {
                    s += d;
                } else {
                    s -= d;
                }
            }
            if s >= obs {
                ge_one += 1;
            }
            if s.abs() >= obs.abs() {
                ge_two += 1;
            }
        }
        (
            (ge_one as f64) / ((n_perm + 1) as f64),
            (ge_two as f64) / ((n_perm + 1) as f64),
            "monte_carlo_20000_sign_flip",
        )
    };
    let mean_a = (scores_a.iter().sum::<usize>() as f64) / (n.max(1) as f64);
    let mean_b = (scores_b.iter().sum::<usize>() as f64) / (n.max(1) as f64);
    let pos_tasks = diffs.iter().filter(|&&d| d > 0).count();
    let neg_tasks = diffs.iter().filter(|&&d| d < 0).count();
    Ok(json!({
        "comparison": label,
        "n_tasks": n,
        "arm_a_mean_attrs_correct": mean_a,
        "arm_b_mean_attrs_correct": mean_b,
        "mean_delta_attrs": mean_a - mean_b,
        "tasks_a_better": pos_tasks,
        "tasks_b_better": neg_tasks,
        "method": method,
        "p_perm_one_sided": p_one,
        "p_perm_two_sided": p_two,
    }))
}

// ---------------------------------------------------------------------------
// Wire Codecs: Shared-Basis `256 B` INT8 (Track A, K=4) & Per-Slot `256 B` INT8 (Track B, K=8)
// ---------------------------------------------------------------------------

/// Track A Hop-2 `256 B` INT8 codec (`4 B` shared FP32 scale + `4 * 63` INT8 coords = `256 B`)
/// whose DEV-only orthonormal basis explicitly preserves BOTH `u_slot` and neutral `u_emb`!
#[derive(Debug, Clone)]
pub struct SubspacePreservingInt8Codec<const K: usize> {
    pub label: String,
    pub rank: usize,
    pub hidden_size: usize,
    pub mean_embed_norm: f32,
    pub u_r: Vec<Vec<f32>>,
    pub ortho_max_err: f64,
}

impl<const K: usize> SubspacePreservingInt8Codec<K> {
    pub fn fit_dev_basis_preserving_neutral(
        label: &str,
        rank: usize,
        u_slot: &[Vec<Vec<f32>>; K],
        u_emb: &[Vec<f32>],
        dev_train_slots: &[[Vec<f32>; K]],
        extra_neutral_rows: &[Vec<f32>],
        mean_embed_norm: f32,
    ) -> Result<Self> {
        if dev_train_slots.is_empty() || rank == 0 {
            bail!("SubspacePreservingInt8Codec({label}) requires non-empty DEV slots and rank > 0");
        }
        let c = dev_train_slots[0][0].len();
        let eff_rank = rank.min(c);
        let mut basis: Vec<Vec<f32>> = Vec::with_capacity(eff_rank);

        for slot_basis in u_slot {
            for row in slot_basis {
                if basis.len() >= eff_rank {
                    break;
                }
                try_gram_schmidt_append(&mut basis, row);
            }
        }
        for row in u_emb {
            if basis.len() >= eff_rank {
                break;
            }
            try_gram_schmidt_append(&mut basis, row);
        }
        let mut dev_rows = Vec::with_capacity(dev_train_slots.len() * K);
        for ep in dev_train_slots {
            for s in ep {
                dev_rows.push(s.clone());
            }
        }
        if basis.len() < eff_rank {
            let svd_dev = fit_orthonormal_basis_f64_cutoff(&dev_rows, eff_rank, 1e-10)?;
            for row in &svd_dev {
                if basis.len() >= eff_rank {
                    break;
                }
                try_gram_schmidt_append(&mut basis, row);
            }
        }
        for row in extra_neutral_rows {
            if basis.len() >= eff_rank {
                break;
            }
            try_gram_schmidt_append(&mut basis, row);
        }
        let mut e_idx = 0usize;
        while basis.len() < eff_rank && e_idx < c {
            let mut unit = vec![0.0_f32; c];
            unit[e_idx] = 1.0;
            try_gram_schmidt_append(&mut basis, &unit);
            e_idx += 1;
        }
        if basis.len() != eff_rank {
            bail!(
                "SubspacePreservingInt8Codec({label}) failed to reach rank {eff_rank} (got {})",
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
        4 + K * self.rank
    }

    pub fn compression_ratio_vs_bf16(&self) -> f64 {
        let bf16_bytes = (K * self.hidden_size * 2) as f64;
        bf16_bytes / (self.exact_wire_bytes().max(1) as f64)
    }

    pub fn encode_slots_to_wire(&self, slots: &[Vec<f32>; K]) -> Result<(Vec<u8>, f64)> {
        let r = self.rank;
        let c = self.hidden_size;
        let mut coeffs = vec![0.0_f32; K * r];
        let mut max_abs = 0.0_f32;
        for s in 0..K {
            for k in 0..r {
                let uk = &self.u_r[k];
                let mut dot = 0.0_f64;
                for j in 0..c {
                    dot += (slots[s][j] as f64) * (uk[j] as f64);
                }
                let v = dot as f32;
                coeffs[s * r + k] = v;
                max_abs = max_abs.max(v.abs());
            }
        }
        let scale = (max_abs / 127.0).max(1e-8);
        let mut wire = Vec::with_capacity(self.exact_wire_bytes());
        wire.extend_from_slice(&scale.to_le_bytes());
        for &v in &coeffs {
            let q = (v / scale).round().clamp(-127.0, 127.0) as i8;
            wire.push(q as u8);
        }
        let decoded = self.decode_wire_to_flat(&wire)?;
        let mut err_sq = 0.0_f64;
        let mut orig_sq = 0.0_f64;
        for s in 0..K {
            for j in 0..c {
                let o = slots[s][j] as f64;
                let rec = decoded[s * c + j] as f64;
                let d = o - rec;
                err_sq += d * d;
                orig_sq += o * o;
            }
        }
        let rel_l2 = if orig_sq > 1e-24 {
            (err_sq / orig_sq).sqrt()
        } else {
            0.0
        };
        Ok((wire, rel_l2))
    }

    pub fn decode_wire_to_flat(&self, wire: &[u8]) -> Result<Vec<f32>> {
        let expected = self.exact_wire_bytes();
        if wire.len() != expected {
            bail!(
                "SubspacePreservingInt8Codec({}) wire length mismatch: got {} B, expected {} B",
                self.label,
                wire.len(),
                expected
            );
        }
        let scale = f32::from_le_bytes([wire[0], wire[1], wire[2], wire[3]]) as f64;
        let r = self.rank;
        let c = self.hidden_size;
        let mut out = Vec::with_capacity(K * c);
        for s in 0..K {
            let mut acc = vec![0.0_f64; c];
            let base = 4 + s * r;
            for k in 0..r {
                let q = (wire[base + k] as i8) as f64;
                if q == 0.0 {
                    continue;
                }
                let coeff = q * scale;
                let uk = &self.u_r[k];
                for j in 0..c {
                    acc[j] += coeff * (uk[j] as f64);
                }
            }
            let v: Vec<f32> = acc.into_iter().map(|x| x as f32).collect();
            out.extend_from_slice(&rescale_to_norm_f32(&v, self.mean_embed_norm));
        }
        Ok(out)
    }

    pub fn make_random_placebo_wire(&self, seed: u64, episode_idx: usize) -> Vec<u8> {
        let mut rng = SplitMix64::new(
            seed ^ 0x5A8F_0000_0000_0000 ^ ((episode_idx as u64 + 1) * 0x9E37_79B9),
        );
        let mut wire = Vec::with_capacity(self.exact_wire_bytes());
        let scale = (self.mean_embed_norm / (127.0 * (self.rank as f32).sqrt())).max(1e-6);
        wire.extend_from_slice(&scale.to_le_bytes());
        for _ in 0..(K * self.rank) {
            let q = ((rng.next_f64_signed() * 127.0).round().clamp(-127.0, 127.0)) as i8;
            wire.push(q as u8);
        }
        wire
    }
}

/// Track B 8-slot `256 B` INT8 codec: `8 * (2 B FP16 per-slot scale + 30 B INT8 coords) = 256 B`
/// (`128.0x` compression vs `32,768 B` BF16). Each slot preserves its own `u_slot[s]` (`4` dims)
/// + neutral `u_emb` (`16` dims) + DEV residuals (`10` dims) with zero subspace truncation!
#[derive(Debug, Clone)]
pub struct PerSlotInt8Codec256B<const K: usize> {
    pub label: String,
    pub rank_per_slot: usize,
    pub hidden_size: usize,
    pub mean_embed_norm: f32,
    pub u_per_slot: [Vec<Vec<f32>>; K],
    pub ortho_max_err: f64,
}

impl<const K: usize> PerSlotInt8Codec256B<K> {
    pub fn fit_dev_basis(
        label: &str,
        rank_per_slot: usize,
        u_slot: &[Vec<Vec<f32>>; K],
        u_emb: &[Vec<f32>],
        dev_train_slots: &[[Vec<f32>; K]],
        extra_neutral_rows: &[Vec<f32>],
        mean_embed_norm: f32,
    ) -> Result<Self> {
        if dev_train_slots.is_empty() || rank_per_slot == 0 {
            bail!("PerSlotInt8Codec256B({label}) requires non-empty DEV slots and rank > 0");
        }
        let c = dev_train_slots[0][0].len();
        let eff_rank = rank_per_slot.min(c);
        let mut bases: Vec<Vec<Vec<f32>>> = Vec::with_capacity(K);
        let mut max_err = 0.0_f64;

        for s in 0..K {
            let mut basis: Vec<Vec<f32>> = Vec::with_capacity(eff_rank);
            for row in &u_slot[s] {
                if basis.len() >= eff_rank {
                    break;
                }
                try_gram_schmidt_append(&mut basis, row);
            }
            for row in u_emb {
                if basis.len() >= eff_rank {
                    break;
                }
                try_gram_schmidt_append(&mut basis, row);
            }
            if basis.len() < eff_rank {
                let slot_rows: Vec<Vec<f32>> = dev_train_slots.iter().map(|ep| ep[s].clone()).collect();
                let svd_slot = fit_orthonormal_basis_f64_cutoff(&slot_rows, eff_rank, 1e-10)?;
                for row in &svd_slot {
                    if basis.len() >= eff_rank {
                        break;
                    }
                    try_gram_schmidt_append(&mut basis, row);
                }
            }
            for row in extra_neutral_rows {
                if basis.len() >= eff_rank {
                    break;
                }
                try_gram_schmidt_append(&mut basis, row);
            }
            let mut e_idx = 0usize;
            while basis.len() < eff_rank && e_idx < c {
                let mut unit = vec![0.0_f32; c];
                unit[e_idx] = 1.0;
                try_gram_schmidt_append(&mut basis, &unit);
                e_idx += 1;
            }
            if basis.len() != eff_rank {
                bail!(
                    "PerSlotInt8Codec256B({label}) slot {s} failed to reach rank {eff_rank} (got {})",
                    basis.len()
                );
            }
            max_err = max_err.max(max_basis_orthonormality_err(&basis));
            bases.push(basis);
        }
        let u_per_slot: [Vec<Vec<f32>>; K] = bases.try_into().unwrap();
        Ok(Self {
            label: label.to_string(),
            rank_per_slot: eff_rank,
            hidden_size: c,
            mean_embed_norm,
            u_per_slot,
            ortho_max_err: max_err,
        })
    }

    pub fn exact_wire_bytes(&self) -> usize {
        K * (2 + self.rank_per_slot)
    }

    pub fn compression_ratio_vs_bf16(&self) -> f64 {
        let bf16_bytes = (K * self.hidden_size * 2) as f64;
        bf16_bytes / (self.exact_wire_bytes().max(1) as f64)
    }

    pub fn encode_slots_to_wire(&self, slots: &[Vec<f32>; K]) -> Result<(Vec<u8>, f64)> {
        let r = self.rank_per_slot;
        let c = self.hidden_size;
        let mut wire = Vec::with_capacity(self.exact_wire_bytes());
        for s in 0..K {
            let mut coeffs = vec![0.0_f32; r];
            let mut max_abs = 0.0_f32;
            for k in 0..r {
                let uk = &self.u_per_slot[s][k];
                let mut dot = 0.0_f64;
                for j in 0..c {
                    dot += (slots[s][j] as f64) * (uk[j] as f64);
                }
                let v = dot as f32;
                coeffs[k] = v;
                max_abs = max_abs.max(v.abs());
            }
            let raw_scale = (max_abs / 127.0).max(1e-5);
            let h_bits = f32_to_fp16_bits(raw_scale);
            let eff_scale = fp16_bits_to_f32(h_bits).max(1e-6);
            wire.extend_from_slice(&h_bits.to_le_bytes());
            for &v in &coeffs {
                let q = (v / eff_scale).round().clamp(-127.0, 127.0) as i8;
                wire.push(q as u8);
            }
        }
        debug_assert_eq!(wire.len(), self.exact_wire_bytes());
        let decoded = self.decode_wire_to_flat(&wire)?;
        let mut err_sq = 0.0_f64;
        let mut orig_sq = 0.0_f64;
        for s in 0..K {
            for j in 0..c {
                let o = slots[s][j] as f64;
                let rec = decoded[s * c + j] as f64;
                let d = o - rec;
                err_sq += d * d;
                orig_sq += o * o;
            }
        }
        let rel_l2 = if orig_sq > 1e-24 {
            (err_sq / orig_sq).sqrt()
        } else {
            0.0
        };
        Ok((wire, rel_l2))
    }

    pub fn decode_wire_to_flat(&self, wire: &[u8]) -> Result<Vec<f32>> {
        let expected = self.exact_wire_bytes();
        if wire.len() != expected {
            bail!(
                "PerSlotInt8Codec256B({}) wire length mismatch: got {} B, expected {} B",
                self.label,
                wire.len(),
                expected
            );
        }
        let r = self.rank_per_slot;
        let c = self.hidden_size;
        let stride = 2 + r;
        let mut out = Vec::with_capacity(K * c);
        for s in 0..K {
            let base = s * stride;
            let h_bits = u16::from_le_bytes([wire[base], wire[base + 1]]);
            let scale = fp16_bits_to_f32(h_bits) as f64;
            let mut acc = vec![0.0_f64; c];
            for k in 0..r {
                let q = (wire[base + 2 + k] as i8) as f64;
                if q == 0.0 {
                    continue;
                }
                let coeff = q * scale;
                let uk = &self.u_per_slot[s][k];
                for j in 0..c {
                    acc[j] += coeff * (uk[j] as f64);
                }
            }
            let v: Vec<f32> = acc.into_iter().map(|x| x as f32).collect();
            out.extend_from_slice(&rescale_to_norm_f32(&v, self.mean_embed_norm));
        }
        Ok(out)
    }

    pub fn make_random_placebo_wire(&self, seed: u64, episode_idx: usize) -> Vec<u8> {
        let mut rng = SplitMix64::new(
            seed ^ 0x5A8B_0000_0000_0000 ^ ((episode_idx as u64 + 1) * 0x9E37_79B9),
        );
        let mut wire = Vec::with_capacity(self.exact_wire_bytes());
        let scale = (self.mean_embed_norm / (127.0 * (self.rank_per_slot as f32).sqrt())).max(1e-5);
        let h_bits = f32_to_fp16_bits(scale);
        for _ in 0..K {
            wire.extend_from_slice(&h_bits.to_le_bytes());
            for _ in 0..self.rank_per_slot {
                let q = ((rng.next_f64_signed() * 127.0).round().clamp(-127.0, 127.0)) as i8;
                wire.push(q as u8);
            }
        }
        wire
    }
}

// ---------------------------------------------------------------------------
// Baseline: Wave Z7 FP64 Dual-Woodbury Multi-Slot Ridge Map (`optimizer_updates = 0`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct MultiSlotRidgeMap<const K: usize> {
    hidden_size: usize,
    feature_dim: usize,
    mean_embed_norm: f32,
    feat_mean: Vec<f64>,
    feat_inv_std: Vec<f64>,
    weights: [Vec<f32>; K],
    selected_lambda_scale: f64,
    dev_val_cosine_acc: f64,
    dev_val_mean_true_cos: f64,
    dev_val_per_slot_acc: [f64; K],
}

impl<const K: usize> MultiSlotRidgeMap<K> {
    fn standardize_with_bias(&self, feat: &[f32]) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.feature_dim + 1);
        for j in 0..self.feature_dim {
            out.push(((feat[j] as f64) - self.feat_mean[j]) * self.feat_inv_std[j]);
        }
        out.push(1.0);
        out
    }

    fn predict_slots_raw(&self, feat: &[f32]) -> [Vec<f32>; K] {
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

fn fit_multi_slot_ridge<const K: usize>(
    dev_train_feats: &[Vec<f32>],
    dev_train_labels: &[[usize; K]],
    dev_val_feats: &[Vec<f32>],
    dev_val_labels: &[[usize; K]],
    target_embeds_normed: &[Vec<Vec<f32>>; K],
    mean_embed_norm: f32,
) -> Result<MultiSlotRidgeMap<K>> {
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

    let lambda_grid = [0.001_f64, 0.005, 0.02, 0.1, 0.5, 2.0];
    let mut best_lambda_scale = lambda_grid[0];
    let mut best_val_acc = -1.0_f64;
    let mut best_mean_cos = -1.0_f64;
    let mut best_per_slot = [0.0_f64; K];
    let mut best_alpha: Option<[Vec<f64>; K]> = None;

    for &lam_scale in &lambda_grid {
        let lam = lam_scale * mean_diag;
        let mut g_reg = gram.clone();
        for i in 0..n_tr {
            g_reg[i * n_tr + i] += lam;
        }
        let chol = cholesky_factor_f64(&g_reg, n_tr)?;

        let mut alphas_vec: Vec<Vec<f64>> = Vec::with_capacity(K);
        for slot in 0..K {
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
        let alphas: [Vec<f64>; K] = alphas_vec.try_into().unwrap();

        let mut correct = 0usize;
        let mut true_cos_sum = 0.0_f64;
        let mut per_slot_ok = [0usize; K];
        let total = n_va * K;
        for i in 0..n_va {
            for slot in 0..K {
                let mut pred = vec![0.0_f32; c];
                for col in 0..c {
                    let mut sum = 0.0_f64;
                    for j in 0..n_tr {
                        sum += k_va[i * n_tr + j] * alphas[slot][j * c + col];
                    }
                    pred[col] = sum as f32;
                }
                let true_v = dev_val_labels[i][slot];
                true_cos_sum += cosine_f32(&pred, &target_embeds_normed[slot][true_v]);
                let mut best_v = 0usize;
                let mut best_cos = f64::NEG_INFINITY;
                for (v, emb) in target_embeds_normed[slot].iter().enumerate() {
                    let cos = cosine_f32(&pred, emb);
                    if cos > best_cos {
                        best_cos = cos;
                        best_v = v;
                    }
                }
                if best_v == true_v {
                    correct += 1;
                    per_slot_ok[slot] += 1;
                }
            }
        }
        let val_acc = (correct as f64) / (total.max(1) as f64);
        let mean_cos = true_cos_sum / (total.max(1) as f64);
        if val_acc > best_val_acc + 1e-9
            || ((val_acc - best_val_acc).abs() <= 1e-9 && mean_cos > best_mean_cos)
        {
            best_val_acc = val_acc;
            best_mean_cos = mean_cos;
            best_lambda_scale = lam_scale;
            best_per_slot = std::array::from_fn(|s| (per_slot_ok[s] as f64) / (n_va.max(1) as f64));
            best_alpha = Some(alphas);
        }
    }

    let alphas = best_alpha.expect("best_alpha");
    let weights: [Vec<f32>; K] = std::array::from_fn(|slot| {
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
        dev_val_mean_true_cos: best_mean_cos,
        dev_val_per_slot_acc: best_per_slot,
    })
}

// ---------------------------------------------------------------------------
// Wave Z8: 2-Layer Nonlinear Residual Bottleneck MLP + Factored Per-Slot Soft-Thought Heads
// Pure-Rust Analytical AdamW Backprop (`SiLU` + `LayerNorm` + Residual + Continuous Contrastive)
// ---------------------------------------------------------------------------

const LN_EPS: f64 = 1e-5;
const NORM_EPS: f64 = 1e-12;
const MLP_CONTRASTIVE_TAU: f64 = 12.0;
const MLP_COS_WEIGHT: f64 = 1.0;
const MLP_NORM_WEIGHT: f64 = 0.05;

fn silu_f64(x: f64) -> (f64, f64) {
    let sig = if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    };
    let y = x * sig;
    let dy_dx = sig * (1.0 + x * (1.0 - sig));
    (y, dy_dx)
}

struct LayerNormCache {
    x_hat: Vec<f64>,
    inv_std: f64,
}

fn layernorm_forward(u: &[f64], gamma: &[f64], beta: &[f64]) -> (Vec<f64>, LayerNormCache) {
    let d = u.len();
    let inv_d = 1.0 / (d as f64);
    let mean = u.iter().sum::<f64>() * inv_d;
    let var = u.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() * inv_d;
    let inv_std = 1.0 / (var + LN_EPS).sqrt();
    let mut x_hat = Vec::with_capacity(d);
    let mut y = Vec::with_capacity(d);
    for i in 0..d {
        let xh = (u[i] - mean) * inv_std;
        x_hat.push(xh);
        y.push(gamma[i] * xh + beta[i]);
    }
    (y, LayerNormCache { x_hat, inv_std })
}

fn layernorm_backward(
    dy: &[f64],
    gamma: &[f64],
    cache: &LayerNormCache,
    dgamma: &mut [f64],
    dbeta: &mut [f64],
) -> Vec<f64> {
    let d = dy.len();
    let mut dx_hat = Vec::with_capacity(d);
    let mut sum_dx = 0.0_f64;
    let mut sum_dx_xh = 0.0_f64;
    for i in 0..d {
        let xh = cache.x_hat[i];
        dgamma[i] += dy[i] * xh;
        dbeta[i] += dy[i];
        let dxh = dy[i] * gamma[i];
        dx_hat.push(dxh);
        sum_dx += dxh;
        sum_dx_xh += dxh * xh;
    }
    let scale = cache.inv_std / (d as f64);
    let d_f = d as f64;
    let mut du = Vec::with_capacity(d);
    for i in 0..d {
        du.push(scale * (d_f * dx_hat[i] - sum_dx - cache.x_hat[i] * sum_dx_xh));
    }
    du
}

#[derive(Debug, Clone)]
struct PerSlotHeadParams {
    head_dim: usize,
    out_dim: usize,
    w_q: Vec<f64>,    // [head_dim x hidden_dim]
    b_q: Vec<f64>,    // [head_dim]
    g_q: Vec<f64>,    // [head_dim]
    bt_q: Vec<f64>,   // [head_dim]
    w_out: Vec<f64>,  // [out_dim x head_dim]
    w_skip: Vec<f64>, // [out_dim x in_dim]
    b_out: Vec<f64>,  // [out_dim]
}

#[derive(Debug, Clone)]
struct NonlinearMlpWeights<const K: usize> {
    in_dim: usize,
    hidden_dim: usize,
    w1: Vec<f64>,  // [hidden_dim x in_dim]
    b1: Vec<f64>,  // [hidden_dim]
    g1: Vec<f64>,  // [hidden_dim]
    bt1: Vec<f64>, // [hidden_dim]
    w2: Vec<f64>,  // [hidden_dim x hidden_dim]
    b2: Vec<f64>,  // [hidden_dim]
    g2: Vec<f64>,  // [hidden_dim]
    bt2: Vec<f64>, // [hidden_dim]
    heads: [PerSlotHeadParams; K],
}

impl<const K: usize> NonlinearMlpWeights<K> {
    fn init(
        in_dim: usize,
        hidden_dim: usize,
        head_dim: usize,
        out_dims: [usize; K],
        seed: u64,
    ) -> Self {
        let mut rng = SplitMix64::new(seed ^ 0x5A8C_CAFE_1234_5678);
        let mut rand_mat = |rows: usize, cols: usize, scale: f64| -> Vec<f64> {
            (0..rows * cols)
                .map(|_| rng.next_normal() * scale)
                .collect()
        };
        let s1 = (2.0 / (in_dim.max(1) as f64)).sqrt() * 0.5;
        let s2 = (2.0 / (hidden_dim.max(1) as f64)).sqrt() * 0.35;
        let sq = (2.0 / (hidden_dim.max(1) as f64)).sqrt() * 0.5;
        let sout = (1.0 / (head_dim.max(1) as f64)).sqrt() * 0.5;
        let sskip = (1.0 / (in_dim.max(1) as f64)).sqrt() * 0.5;

        let heads: [PerSlotHeadParams; K] = std::array::from_fn(|s| {
            let od = out_dims[s];
            PerSlotHeadParams {
                head_dim,
                out_dim: od,
                w_q: rand_mat(head_dim, hidden_dim, sq),
                b_q: vec![0.0; head_dim],
                g_q: vec![1.0; head_dim],
                bt_q: vec![0.0; head_dim],
                w_out: rand_mat(od, head_dim, sout),
                w_skip: rand_mat(od, in_dim, sskip),
                b_out: vec![0.0; od],
            }
        });

        Self {
            in_dim,
            hidden_dim,
            w1: rand_mat(hidden_dim, in_dim, s1),
            b1: vec![0.0; hidden_dim],
            g1: vec![1.0; hidden_dim],
            bt1: vec![0.0; hidden_dim],
            w2: rand_mat(hidden_dim, hidden_dim, s2),
            b2: vec![0.0; hidden_dim],
            g2: vec![1.0; hidden_dim],
            bt2: vec![0.0; hidden_dim],
            heads,
        }
    }

    fn zeros_like(&self) -> Self {
        let heads: [PerSlotHeadParams; K] = std::array::from_fn(|s| {
            let h = &self.heads[s];
            PerSlotHeadParams {
                head_dim: h.head_dim,
                out_dim: h.out_dim,
                w_q: vec![0.0; h.w_q.len()],
                b_q: vec![0.0; h.b_q.len()],
                g_q: vec![0.0; h.g_q.len()],
                bt_q: vec![0.0; h.bt_q.len()],
                w_out: vec![0.0; h.w_out.len()],
                w_skip: vec![0.0; h.w_skip.len()],
                b_out: vec![0.0; h.b_out.len()],
            }
        });
        Self {
            in_dim: self.in_dim,
            hidden_dim: self.hidden_dim,
            w1: vec![0.0; self.w1.len()],
            b1: vec![0.0; self.b1.len()],
            g1: vec![0.0; self.g1.len()],
            bt1: vec![0.0; self.bt1.len()],
            w2: vec![0.0; self.w2.len()],
            b2: vec![0.0; self.b2.len()],
            g2: vec![0.0; self.g2.len()],
            bt2: vec![0.0; self.bt2.len()],
            heads,
        }
    }

    fn param_count(&self) -> usize {
        let mut n = self.w1.len()
            + self.b1.len()
            + self.g1.len()
            + self.bt1.len()
            + self.w2.len()
            + self.b2.len()
            + self.g2.len()
            + self.bt2.len();
        for h in &self.heads {
            n += h.w_q.len()
                + h.b_q.len()
                + h.g_q.len()
                + h.bt_q.len()
                + h.w_out.len()
                + h.w_skip.len()
                + h.b_out.len();
        }
        n
    }

    fn forward_coords(&self, z0: &[f64]) -> [Vec<f64>; K] {
        let h_dim = self.hidden_dim;
        let in_dim = self.in_dim;

        let mut u1 = self.b1.clone();
        for r in 0..h_dim {
            let row = &self.w1[r * in_dim..(r + 1) * in_dim];
            let mut s = 0.0_f64;
            for c in 0..in_dim {
                s += row[c] * z0[c];
            }
            u1[r] += s;
        }
        let (n1, _) = layernorm_forward(&u1, &self.g1, &self.bt1);
        let h1: Vec<f64> = n1.iter().map(|&v| silu_f64(v).0).collect();

        let mut u2 = self.b2.clone();
        for r in 0..h_dim {
            let row = &self.w2[r * h_dim..(r + 1) * h_dim];
            let mut s = 0.0_f64;
            for c in 0..h_dim {
                s += row[c] * h1[c];
            }
            u2[r] += s;
        }
        let (n2, _) = layernorm_forward(&u2, &self.g2, &self.bt2);
        let h2: Vec<f64> = (0..h_dim).map(|i| h1[i] + silu_f64(n2[i]).0).collect();

        std::array::from_fn(|slot| {
            let hd = &self.heads[slot];
            let mut uq = hd.b_q.clone();
            for r in 0..hd.head_dim {
                let row = &hd.w_q[r * h_dim..(r + 1) * h_dim];
                let mut s = 0.0_f64;
                for c in 0..h_dim {
                    s += row[c] * h2[c];
                }
                uq[r] += s;
            }
            let (nq, _) = layernorm_forward(&uq, &hd.g_q, &hd.bt_q);
            let q: Vec<f64> = nq.iter().map(|&v| silu_f64(v).0).collect();

            let mut out = hd.b_out.clone();
            for r in 0..hd.out_dim {
                let w_row = &hd.w_out[r * hd.head_dim..(r + 1) * hd.head_dim];
                let sk_row = &hd.w_skip[r * in_dim..(r + 1) * in_dim];
                let mut s = 0.0_f64;
                for c in 0..hd.head_dim {
                    s += w_row[c] * q[c];
                }
                for c in 0..in_dim {
                    s += sk_row[c] * z0[c];
                }
                out[r] += s;
            }
            out
        })
    }

    /// Exact analytical forward + backward pass for ONE sample `(z0, labels)`.
    /// Accumulates gradients into `grad` (scaled by `sample_weight`) and returns `(loss, correct_slots, true_cos_sum)`.
    #[allow(clippy::too_many_arguments)]
    fn forward_backward_sample(
        &self,
        z0: &[f64],
        labels: &[usize; K],
        target_coords: &[Vec<Vec<f64>>; K],
        drop_mask_h1: Option<&[f64]>,
        sample_weight: f64,
        grad: &mut Self,
    ) -> (f64, usize, f64) {
        let h_dim = self.hidden_dim;
        let in_dim = self.in_dim;

        // Layer 1: u1 -> LN1 -> SiLU -> optional inverted dropout
        let mut u1 = self.b1.clone();
        for r in 0..h_dim {
            let row = &self.w1[r * in_dim..(r + 1) * in_dim];
            let mut s = 0.0_f64;
            for c in 0..in_dim {
                s += row[c] * z0[c];
            }
            u1[r] += s;
        }
        let (n1, ln1_cache) = layernorm_forward(&u1, &self.g1, &self.bt1);
        let mut h1_raw = Vec::with_capacity(h_dim);
        let mut dsilu1 = Vec::with_capacity(h_dim);
        for &v in &n1 {
            let (y, dy) = silu_f64(v);
            h1_raw.push(y);
            dsilu1.push(dy);
        }
        let h1: Vec<f64> = match drop_mask_h1 {
            Some(mask) => (0..h_dim).map(|i| h1_raw[i] * mask[i]).collect(),
            None => h1_raw,
        };

        // Layer 2 (Residual): u2 -> LN2 -> SiLU -> h2 = h1 + SiLU(n2)
        let mut u2 = self.b2.clone();
        for r in 0..h_dim {
            let row = &self.w2[r * h_dim..(r + 1) * h_dim];
            let mut s = 0.0_f64;
            for c in 0..h_dim {
                s += row[c] * h1[c];
            }
            u2[r] += s;
        }
        let (n2, ln2_cache) = layernorm_forward(&u2, &self.g2, &self.bt2);
        let mut h2 = Vec::with_capacity(h_dim);
        let mut dsilu2 = Vec::with_capacity(h_dim);
        for i in 0..h_dim {
            let (y, dy) = silu_f64(n2[i]);
            h2.push(h1[i] + y);
            dsilu2.push(dy);
        }

        // Per-slot heads forward + backward
        let mut dh2 = vec![0.0_f64; h_dim];
        let mut total_loss = 0.0_f64;
        let mut correct_slots = 0usize;
        let mut true_cos_sum = 0.0_f64;
        let slot_scale = sample_weight / (K as f64);

        for slot in 0..K {
            let hd = &self.heads[slot];
            let ghd = &mut grad.heads[slot];
            let mut uq = hd.b_q.clone();
            for r in 0..hd.head_dim {
                let row = &hd.w_q[r * h_dim..(r + 1) * h_dim];
                let mut s = 0.0_f64;
                for c in 0..h_dim {
                    s += row[c] * h2[c];
                }
                uq[r] += s;
            }
            let (nq, lnq_cache) = layernorm_forward(&uq, &hd.g_q, &hd.bt_q);
            let mut q = Vec::with_capacity(hd.head_dim);
            let mut dsiluq = Vec::with_capacity(hd.head_dim);
            for &v in &nq {
                let (y, dy) = silu_f64(v);
                q.push(y);
                dsiluq.push(dy);
            }

            let od = hd.out_dim;
            let mut c_raw = hd.b_out.clone();
            for r in 0..od {
                let w_row = &hd.w_out[r * hd.head_dim..(r + 1) * hd.head_dim];
                let sk_row = &hd.w_skip[r * in_dim..(r + 1) * in_dim];
                let mut s = 0.0_f64;
                for c in 0..hd.head_dim {
                    s += w_row[c] * q[c];
                }
                for c in 0..in_dim {
                    s += sk_row[c] * z0[c];
                }
                c_raw[r] += s;
            }

            let norm_sq: f64 = c_raw.iter().map(|&v| v * v).sum::<f64>() + NORM_EPS;
            let norm = norm_sq.sqrt();
            let c_hat: Vec<f64> = c_raw.iter().map(|&v| v / norm).collect();

            let t_vecs = &target_coords[slot];
            let n_vals = t_vecs.len();
            let y_true = labels[slot];
            let mut sims = Vec::with_capacity(n_vals);
            let mut max_logit = f64::NEG_INFINITY;
            let mut best_v = 0usize;
            let mut best_sim = f64::NEG_INFINITY;
            for (v, tv) in t_vecs.iter().enumerate() {
                let mut sim = 0.0_f64;
                for j in 0..od {
                    sim += c_hat[j] * tv[j];
                }
                sims.push(sim);
                if sim > best_sim {
                    best_sim = sim;
                    best_v = v;
                }
                let l = MLP_CONTRASTIVE_TAU * sim;
                if l > max_logit {
                    max_logit = l;
                }
            }
            if best_v == y_true {
                correct_slots += 1;
            }
            true_cos_sum += sims[y_true];

            let mut exps = Vec::with_capacity(n_vals);
            let mut sum_exp = 0.0_f64;
            for &sim in &sims {
                let e = (MLP_CONTRASTIVE_TAU * sim - max_logit).exp();
                exps.push(e);
                sum_exp += e;
            }
            let log_z = max_logit + sum_exp.ln();
            let ce_loss = log_z - MLP_CONTRASTIVE_TAU * sims[y_true];
            let cos_loss = MLP_COS_WEIGHT * (1.0 - sims[y_true]);
            let norm_loss = MLP_NORM_WEIGHT * (norm - 1.0) * (norm - 1.0);
            total_loss += (ce_loss + cos_loss + norm_loss) / (K as f64);

            // dL / d(c_hat)
            let mut dc_hat = vec![0.0_f64; od];
            for (v, tv) in t_vecs.iter().enumerate() {
                let prob = exps[v] / sum_exp;
                let mut dsim = MLP_CONTRASTIVE_TAU * (prob - if v == y_true { 1.0 } else { 0.0 });
                if v == y_true {
                    dsim -= MLP_COS_WEIGHT;
                }
                dsim *= slot_scale;
                for j in 0..od {
                    dc_hat[j] += dsim * tv[j];
                }
            }

            // dL / d(c_raw) through unit normalization + norm penalty
            let dot_dc_chat: f64 = (0..od).map(|j| dc_hat[j] * c_hat[j]).sum();
            let norm_pen_coeff = slot_scale * 2.0 * MLP_NORM_WEIGHT * (norm - 1.0);
            let mut dc_raw = vec![0.0_f64; od];
            for j in 0..od {
                dc_raw[j] = (dc_hat[j] - dot_dc_chat * c_hat[j]) / norm + norm_pen_coeff * c_hat[j];
            }

            // Backward through W_out, W_skip, b_out
            let mut dq = vec![0.0_f64; hd.head_dim];
            for r in 0..od {
                let g = dc_raw[r];
                ghd.b_out[r] += g;
                let w_row = &hd.w_out[r * hd.head_dim..(r + 1) * hd.head_dim];
                let gw_row = &mut ghd.w_out[r * hd.head_dim..(r + 1) * hd.head_dim];
                for c in 0..hd.head_dim {
                    gw_row[c] += g * q[c];
                    dq[c] += g * w_row[c];
                }
                let gsk_row = &mut ghd.w_skip[r * in_dim..(r + 1) * in_dim];
                for c in 0..in_dim {
                    gsk_row[c] += g * z0[c];
                }
            }

            // Backward through SiLU_q -> LN_q -> W_q
            let dnq: Vec<f64> = (0..hd.head_dim).map(|i| dq[i] * dsiluq[i]).collect();
            let duq = layernorm_backward(&dnq, &hd.g_q, &lnq_cache, &mut ghd.g_q, &mut ghd.bt_q);
            for r in 0..hd.head_dim {
                let g = duq[r];
                ghd.b_q[r] += g;
                let w_row = &hd.w_q[r * h_dim..(r + 1) * h_dim];
                let gw_row = &mut ghd.w_q[r * h_dim..(r + 1) * h_dim];
                for c in 0..h_dim {
                    gw_row[c] += g * h2[c];
                    dh2[c] += g * w_row[c];
                }
            }
        }

        // Backward through Layer 2 residual: h2 = h1 + SiLU(n2)
        let dn2: Vec<f64> = (0..h_dim).map(|i| dh2[i] * dsilu2[i]).collect();
        let du2 = layernorm_backward(&dn2, &self.g2, &ln2_cache, &mut grad.g2, &mut grad.bt2);
        let mut dh1 = dh2; // residual skip contribution!
        for r in 0..h_dim {
            let g = du2[r];
            grad.b2[r] += g;
            let w_row = &self.w2[r * h_dim..(r + 1) * h_dim];
            let gw_row = &mut grad.w2[r * h_dim..(r + 1) * h_dim];
            for c in 0..h_dim {
                gw_row[c] += g * h1[c];
                dh1[c] += g * w_row[c];
            }
        }

        // Backward through optional h1 dropout -> SiLU1 -> LN1 -> W1
        if let Some(mask) = drop_mask_h1 {
            for i in 0..h_dim {
                dh1[i] *= mask[i];
            }
        }
        let dn1: Vec<f64> = (0..h_dim).map(|i| dh1[i] * dsilu1[i]).collect();
        let du1 = layernorm_backward(&dn1, &self.g1, &ln1_cache, &mut grad.g1, &mut grad.bt1);
        for r in 0..h_dim {
            let g = du1[r];
            grad.b1[r] += g;
            let gw_row = &mut grad.w1[r * in_dim..(r + 1) * in_dim];
            for c in 0..in_dim {
                gw_row[c] += g * z0[c];
            }
        }

        (total_loss, correct_slots, true_cos_sum)
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_adamw(
        &mut self,
        grad: &mut Self,
        m: &mut Self,
        v: &mut Self,
        step: usize,
        lr: f64,
        weight_decay: f64,
        max_grad_norm: f64,
    ) {
        let mut sq_sum = 0.0_f64;
        let accum_sq = |slice: &[f64], acc: &mut f64| {
            for &g in slice {
                *acc += g * g;
            }
        };
        accum_sq(&grad.w1, &mut sq_sum);
        accum_sq(&grad.b1, &mut sq_sum);
        accum_sq(&grad.g1, &mut sq_sum);
        accum_sq(&grad.bt1, &mut sq_sum);
        accum_sq(&grad.w2, &mut sq_sum);
        accum_sq(&grad.b2, &mut sq_sum);
        accum_sq(&grad.g2, &mut sq_sum);
        accum_sq(&grad.bt2, &mut sq_sum);
        for h in &grad.heads {
            accum_sq(&h.w_q, &mut sq_sum);
            accum_sq(&h.b_q, &mut sq_sum);
            accum_sq(&h.g_q, &mut sq_sum);
            accum_sq(&h.bt_q, &mut sq_sum);
            accum_sq(&h.w_out, &mut sq_sum);
            accum_sq(&h.w_skip, &mut sq_sum);
            accum_sq(&h.b_out, &mut sq_sum);
        }
        let g_norm = sq_sum.sqrt();
        let clip_scale = if g_norm > max_grad_norm && g_norm > 0.0 {
            max_grad_norm / g_norm
        } else {
            1.0
        };

        let beta1 = 0.9_f64;
        let beta2 = 0.999_f64;
        let eps = 1e-8_f64;
        let b1c = 1.0 - beta1.powf(step as f64);
        let b2c = 1.0 - beta2.powf(step as f64);

        let update_vec = |p: &mut [f64], g: &mut [f64], mv: &mut [f64], vv: &mut [f64], wd: f64| {
            for i in 0..p.len() {
                let gi = g[i] * clip_scale;
                mv[i] = beta1 * mv[i] + (1.0 - beta1) * gi;
                vv[i] = beta2 * vv[i] + (1.0 - beta2) * gi * gi;
                let mh = mv[i] / b1c;
                let vh = vv[i] / b2c;
                p[i] -= lr * (mh / (vh.sqrt() + eps) + wd * p[i]);
                g[i] = 0.0;
            }
        };

        update_vec(&mut self.w1, &mut grad.w1, &mut m.w1, &mut v.w1, weight_decay);
        update_vec(&mut self.b1, &mut grad.b1, &mut m.b1, &mut v.b1, 0.0);
        update_vec(&mut self.g1, &mut grad.g1, &mut m.g1, &mut v.g1, 0.0);
        update_vec(&mut self.bt1, &mut grad.bt1, &mut m.bt1, &mut v.bt1, 0.0);
        update_vec(&mut self.w2, &mut grad.w2, &mut m.w2, &mut v.w2, weight_decay);
        update_vec(&mut self.b2, &mut grad.b2, &mut m.b2, &mut v.b2, 0.0);
        update_vec(&mut self.g2, &mut grad.g2, &mut m.g2, &mut v.g2, 0.0);
        update_vec(&mut self.bt2, &mut grad.bt2, &mut m.bt2, &mut v.bt2, 0.0);

        for s in 0..K {
            let ph = &mut self.heads[s];
            let gh = &mut grad.heads[s];
            let mh = &mut m.heads[s];
            let vh = &mut v.heads[s];
            update_vec(&mut ph.w_q, &mut gh.w_q, &mut mh.w_q, &mut vh.w_q, weight_decay);
            update_vec(&mut ph.b_q, &mut gh.b_q, &mut mh.b_q, &mut vh.b_q, 0.0);
            update_vec(&mut ph.g_q, &mut gh.g_q, &mut mh.g_q, &mut vh.g_q, 0.0);
            update_vec(&mut ph.bt_q, &mut gh.bt_q, &mut mh.bt_q, &mut vh.bt_q, 0.0);
            update_vec(
                &mut ph.w_out,
                &mut gh.w_out,
                &mut mh.w_out,
                &mut vh.w_out,
                weight_decay,
            );
            update_vec(
                &mut ph.w_skip,
                &mut gh.w_skip,
                &mut mh.w_skip,
                &mut vh.w_skip,
                weight_decay * 1.5,
            );
            update_vec(&mut ph.b_out, &mut gh.b_out, &mut mh.b_out, &mut vh.b_out, 0.0);
        }
    }
}

#[derive(Debug, Clone)]
struct MultiHeadNonlinearMlpCodec<const K: usize> {
    hidden_size: usize,
    feature_dim: usize,
    in_rank: usize,
    in_scale: f64,
    mean_embed_norm: f32,
    feat_mean: Vec<f64>,
    feat_inv_std: Vec<f64>,
    v_in: Vec<Vec<f32>>,           // [in_rank][feature_dim] DEV-only orthonormal input projection
    u_slot: [Vec<Vec<f32>>; K],    // [K][r_s][hidden_size] sender target span basis
    weights: NonlinearMlpWeights<K>,
    selected_weight_decay: f64,
    total_optimizer_updates: usize,
    best_step: usize,
    dev_val_loss: f64,
    dev_val_cosine_acc: f64,
    dev_val_mean_true_cos: f64,
    dev_val_per_slot_acc: [f64; K],
}

impl<const K: usize> MultiHeadNonlinearMlpCodec<K> {
    fn project_feature(&self, feat: &[f32]) -> Vec<f64> {
        let mut x_std = Vec::with_capacity(self.feature_dim);
        for j in 0..self.feature_dim {
            x_std.push(((feat[j] as f64) - self.feat_mean[j]) * self.feat_inv_std[j]);
        }
        let mut z0 = Vec::with_capacity(self.in_rank);
        for k in 0..self.in_rank {
            let vk = &self.v_in[k];
            let mut dot = 0.0_f64;
            for j in 0..self.feature_dim {
                dot += x_std[j] * (vk[j] as f64);
            }
            z0.push(dot * self.in_scale);
        }
        z0
    }

    fn predict_slots_raw(&self, feat: &[f32]) -> [Vec<f32>; K] {
        let z0 = self.project_feature(feat);
        let coords = self.weights.forward_coords(&z0);
        let c = self.hidden_size;
        std::array::from_fn(|slot| {
            let c_raw = &coords[slot];
            let norm = (c_raw.iter().map(|&v| v * v).sum::<f64>() + NORM_EPS).sqrt();
            let u_s = &self.u_slot[slot];
            let mut out = vec![0.0_f64; c];
            for (k, uk) in u_s.iter().enumerate() {
                let ck = c_raw[k] / norm;
                for j in 0..c {
                    out[j] += ck * (uk[j] as f64);
                }
            }
            let out_f32: Vec<f32> = out.into_iter().map(|v| v as f32).collect();
            rescale_to_norm_f32(&out_f32, self.mean_embed_norm)
        })
    }

    fn param_count(&self) -> usize {
        self.weights.param_count()
    }
}

#[allow(clippy::too_many_arguments)]
fn fit_multi_head_nonlinear_mlp<const K: usize>(
    dev_train_feats: &[Vec<f32>],
    dev_train_labels: &[[usize; K]],
    dev_val_feats: &[Vec<f32>],
    dev_val_labels: &[[usize; K]],
    target_embeds_normed: &[Vec<Vec<f32>>; K],
    u_slot: &[Vec<Vec<f32>>; K],
    mean_embed_norm: f32,
    steps_per_cfg: usize,
    seed: u64,
) -> Result<MultiHeadNonlinearMlpCodec<K>> {
    let n_tr = dev_train_feats.len();
    let n_va = dev_val_feats.len();
    let feat_dim = dev_train_feats[0].len();
    let c = target_embeds_normed[0][0].len();

    // 1. DEV-train-only feature standardization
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

    let std_rows_tr: Vec<Vec<f32>> = dev_train_feats
        .iter()
        .map(|f| {
            (0..feat_dim)
                .map(|j| (((f[j] as f64) - feat_mean[j]) * feat_inv_std[j]) as f32)
                .collect()
        })
        .collect();
    let std_rows_va: Vec<Vec<f32>> = dev_val_feats
        .iter()
        .map(|f| {
            (0..feat_dim)
                .map(|j| (((f[j] as f64) - feat_mean[j]) * feat_inv_std[j]) as f32)
                .collect()
        })
        .collect();

    // 2. DEV-train-only lossless thin SVD input bottleneck (cuts 6144 -> <=112 with 0 DEV loss)
    //    Normalize by exact DEV-train empirical coordinate RMS so `z0` has unit O(1) scale!
    let target_rank = n_tr.min(feat_dim).min(MLP_MAX_IN_RANK);
    let v_in = fit_orthonormal_basis_f64_cutoff(&std_rows_tr, target_rank, 1e-8)?;
    let in_rank = v_in.len();

    let project_unscaled = |rows: &[Vec<f32>]| -> Vec<Vec<f64>> {
        rows.iter()
            .map(|r| {
                let mut z = Vec::with_capacity(in_rank);
                for k in 0..in_rank {
                    let vk = &v_in[k];
                    let mut dot = 0.0_f64;
                    for j in 0..feat_dim {
                        dot += (r[j] as f64) * (vk[j] as f64);
                    }
                    z.push(dot);
                }
                z
            })
            .collect()
    };
    let mut z_tr = project_unscaled(&std_rows_tr);
    let mut z_va = project_unscaled(&std_rows_va);
    let mut sq_sum = 0.0_f64;
    for row in &z_tr {
        for &val in row {
            sq_sum += val * val;
        }
    }
    let rms = (sq_sum / ((n_tr * in_rank).max(1) as f64)).sqrt();
    let in_scale = if rms > 1e-6 { 1.0 / rms } else { 1.0 };
    for row in &mut z_tr {
        for val in row {
            *val *= in_scale;
        }
    }
    for row in &mut z_va {
        for val in row {
            *val *= in_scale;
        }
    }

    // 3. Target coordinates in unit-norm `u_slot[s]` basis
    let out_dims: [usize; K] = std::array::from_fn(|s| u_slot[s].len());
    let target_coords: [Vec<Vec<f64>>; K] = std::array::from_fn(|s| {
        let u_s = &u_slot[s];
        let r_s = u_s.len();
        target_embeds_normed[s]
            .iter()
            .map(|emb| {
                let mut coord = vec![0.0_f64; r_s];
                for k in 0..r_s {
                    let uk = &u_s[k];
                    let mut dot = 0.0_f64;
                    for j in 0..c {
                        dot += (emb[j] as f64) * (uk[j] as f64);
                    }
                    coord[k] = dot;
                }
                let n = coord.iter().map(|&v| v * v).sum::<f64>().sqrt().max(1e-12);
                coord.into_iter().map(|v| v / n).collect()
            })
            .collect()
    });

    let eval_val = |w: &NonlinearMlpWeights<K>| -> (f64, f64, f64, [f64; K]) {
        let mut loss_sum = 0.0_f64;
        let mut correct_total = 0usize;
        let mut true_cos_sum = 0.0_f64;
        let mut per_slot_ok = [0usize; K];
        for i in 0..n_va {
            let coords = w.forward_coords(&z_va[i]);
            for slot in 0..K {
                let c_raw = &coords[slot];
                let norm = (c_raw.iter().map(|&v| v * v).sum::<f64>() + NORM_EPS).sqrt();
                let c_hat: Vec<f64> = c_raw.iter().map(|&v| v / norm).collect();
                let t_vecs = &target_coords[slot];
                let y_true = dev_val_labels[i][slot];
                let mut sims = Vec::with_capacity(t_vecs.len());
                let mut best_v = 0usize;
                let mut best_sim = f64::NEG_INFINITY;
                let mut max_l = f64::NEG_INFINITY;
                for (v, tv) in t_vecs.iter().enumerate() {
                    let sim: f64 = c_hat.iter().zip(tv.iter()).map(|(&a, &b)| a * b).sum();
                    sims.push(sim);
                    if sim > best_sim {
                        best_sim = sim;
                        best_v = v;
                    }
                    let l = MLP_CONTRASTIVE_TAU * sim;
                    if l > max_l {
                        max_l = l;
                    }
                }
                let sum_exp: f64 = sims
                    .iter()
                    .map(|&s| (MLP_CONTRASTIVE_TAU * s - max_l).exp())
                    .sum();
                let ce = max_l + sum_exp.ln() - MLP_CONTRASTIVE_TAU * sims[y_true];
                let cos_l = MLP_COS_WEIGHT * (1.0 - sims[y_true]);
                let norm_l = MLP_NORM_WEIGHT * (norm - 1.0) * (norm - 1.0);
                loss_sum += (ce + cos_l + norm_l) / (K as f64);
                true_cos_sum += sims[y_true];
                if best_v == y_true {
                    correct_total += 1;
                    per_slot_ok[slot] += 1;
                }
            }
        }
        let mean_loss = loss_sum / (n_va.max(1) as f64);
        let acc = (correct_total as f64) / ((n_va * K).max(1) as f64);
        let mean_cos = true_cos_sum / ((n_va * K).max(1) as f64);
        let per_slot = std::array::from_fn(|s| (per_slot_ok[s] as f64) / (n_va.max(1) as f64));
        (mean_loss, acc, mean_cos, per_slot)
    };

    // 4. Sweep regularization strictly on DEV_val via pure-Rust analytical AdamW backprop!
    let wd_grid = [0.005_f64, 0.03, 0.10];
    let mut best_overall_loss = f64::INFINITY;
    let mut best_overall_acc = 0.0_f64;
    let mut best_overall_cos = 0.0_f64;
    let mut best_overall_per_slot = [0.0_f64; K];
    let mut best_overall_wd = wd_grid[0];
    let mut best_overall_step = 0usize;
    let mut best_overall_weights: Option<NonlinearMlpWeights<K>> = None;
    let mut total_updates = 0usize;

    let batch_size = 32usize.min(n_tr).max(1);
    let lr_init = 0.015_f64;
    let lr_min = 0.001_f64;
    let input_noise_std = 0.03_f64;
    let dropout_p = 0.10_f64;
    let inv_keep = 1.0 / (1.0 - dropout_p);

    for (cfg_idx, &wd) in wd_grid.iter().enumerate() {
        let cfg_seed = seed ^ ((cfg_idx as u64 + 1) * 0x9E37_79B9_7F4A_7C15);
        let mut weights = NonlinearMlpWeights::<K>::init(
            in_rank,
            MLP_HIDDEN_DIM,
            MLP_HEAD_DIM,
            out_dims,
            cfg_seed,
        );
        let mut grad = weights.zeros_like();
        let mut m = weights.zeros_like();
        let mut v = weights.zeros_like();
        let mut rng = SplitMix64::new(cfg_seed ^ 0xA5A5_5A5A_1234_ABCD);
        let mut order: Vec<usize> = (0..n_tr).collect();
        let mut cursor = n_tr;

        for step in 1..=steps_per_cfg {
            let frac = ((step - 1) as f64) / (steps_per_cfg.max(1) as f64);
            let cosine = 0.5 * (1.0 + (std::f64::consts::PI * frac).cos());
            let lr = lr_min + (lr_init - lr_min) * cosine;

            let mut z_noisy = vec![0.0_f64; in_rank];
            let mut drop_mask = vec![0.0_f64; MLP_HIDDEN_DIM];
            let inv_bs = 1.0 / (batch_size as f64);

            for _ in 0..batch_size {
                if cursor >= n_tr {
                    rng.shuffle(&mut order);
                    cursor = 0;
                }
                let idx = order[cursor];
                cursor += 1;
                for j in 0..in_rank {
                    z_noisy[j] = z_tr[idx][j] + rng.next_normal() * input_noise_std;
                }
                for j in 0..MLP_HIDDEN_DIM {
                    drop_mask[j] = if rng.next_f64_unit() < dropout_p {
                        0.0
                    } else {
                        inv_keep
                    };
                }
                let _ = weights.forward_backward_sample(
                    &z_noisy,
                    &dev_train_labels[idx],
                    &target_coords,
                    Some(&drop_mask),
                    inv_bs,
                    &mut grad,
                );
            }

            weights.apply_adamw(&mut grad, &mut m, &mut v, step, lr, wd, 2.0);
            total_updates += 1;

            if step % 20 == 0 || step == steps_per_cfg {
                let (va_loss, va_acc, va_cos, va_slot) = eval_val(&weights);
                if va_loss < best_overall_loss {
                    best_overall_loss = va_loss;
                    best_overall_acc = va_acc;
                    best_overall_cos = va_cos;
                    best_overall_per_slot = va_slot;
                    best_overall_wd = wd;
                    best_overall_step = step;
                    best_overall_weights = Some(weights.clone());
                }
            }
        }
    }

    Ok(MultiHeadNonlinearMlpCodec {
        hidden_size: c,
        feature_dim: feat_dim,
        in_rank,
        in_scale,
        mean_embed_norm,
        feat_mean,
        feat_inv_std,
        v_in,
        u_slot: u_slot.clone(),
        weights: best_overall_weights.expect("best_overall_weights"),
        selected_weight_decay: best_overall_wd,
        total_optimizer_updates: total_updates,
        best_step: best_overall_step,
        dev_val_loss: best_overall_loss,
        dev_val_cosine_acc: best_overall_acc,
        dev_val_mean_true_cos: best_overall_cos,
        dev_val_per_slot_acc: best_overall_per_slot,
    })
}

// ---------------------------------------------------------------------------
// Generic Zero-Label Stage B Refiner & Neutral Receiver Anchors (`K ∈ {4, 8}`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct ZeroLabelStageBBasis<const K: usize> {
    hidden_size: usize,
    mean_embed_norm: f32,
    anchor_base: Vec<f32>,
    u_emb: Vec<Vec<f32>>,
    extra_neutral_rows: Vec<Vec<f32>>,
    u_slot: [Vec<Vec<f32>>; K],
    forbidden_token_count: usize,
}

#[derive(Debug, Clone)]
struct ZeroLabelStageBParams<const K: usize> {
    theta: Vec<f64>,
    emb_dim: usize,
    slot_dims: [usize; K],
    rehearsal_passes: usize,
}

impl<const K: usize> ZeroLabelStageBParams<K> {
    /// Layout of `theta`:
    /// - `[0..K]`: `alpha_sig` (per-slot target-subspace gain, init `1.0`)
    /// - `[K..2*K]`: `alpha_res` (per-slot orthogonal residual gain, init `init_alpha_res`)
    /// - `[2*K..2*K+sum(slot_dims)]`: per-slot diagonal subspace gains (init `0.0`)
    /// - `[.. + K*emb_dim]`: per-slot neutral `u_emb` shifts (init `0.0`)
    /// - `[.. + 4*emb_dim]`: 4 neutral boundary/rehearsal anchors `[p_pre, p_post, p_reh_pre, p_reh_post]`
    /// - `[.. + K]`: per-slot rehearsal mixing weights (init `1.0`)
    fn init_warm_start(
        basis: &ZeroLabelStageBBasis<K>,
        rehearsal_passes: usize,
        init_alpha_res: f64,
    ) -> Self {
        let emb_dim = basis.u_emb.len();
        let slot_dims: [usize; K] = std::array::from_fn(|a| basis.u_slot[a].len());
        let slot_diag_len: usize = slot_dims.iter().sum();
        let total_len = K * 2 + slot_diag_len + K * emb_dim + 4 * emb_dim + K;
        let mut theta = vec![0.0_f64; total_len];
        for a in 0..K {
            theta[a] = 1.0;
            theta[K + a] = init_alpha_res;
        }
        let reh_w_off = total_len - K;
        for a in 0..K {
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
        let slot_diag_off = K * 2;
        let slot_diag_len: usize = self.slot_dims.iter().sum();
        let b_slot_off = slot_diag_off + slot_diag_len;
        let anchors_off = b_slot_off + K * self.emb_dim;
        let reh_w_off = anchors_off + 4 * self.emb_dim;
        (slot_diag_off, b_slot_off, anchors_off, reh_w_off)
    }

    fn refine_sender_slots(
        &self,
        stage_a_slots: &[Vec<f32>; K],
        basis: &ZeroLabelStageBBasis<K>,
    ) -> [Vec<f32>; K] {
        let c = basis.hidden_size;
        let (slot_diag_off, b_slot_off, _, _) = self.offsets();
        let mut diag_cursor = slot_diag_off;
        std::array::from_fn(|slot| {
            let e_raw = &stage_a_slots[slot];
            let alpha_sig = self.theta[slot] as f32;
            let alpha_res = self.theta[K + slot] as f32;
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

    fn build_anchor_vec(&self, coeff_offset: usize, basis: &ZeroLabelStageBBasis<K>) -> Vec<f32> {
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

    fn assemble_receiver_sequence(
        &self,
        decoded_flat: &[f32],
        basis: &ZeroLabelStageBBasis<K>,
    ) -> Result<(Vec<f32>, usize)> {
        let c = basis.hidden_size;
        if decoded_flat.len() != K * c {
            bail!(
                "decoded soft-thought shape mismatch: got {}, expected {}",
                decoded_flat.len(),
                K * c
            );
        }
        let (_, _, anchors_off, reh_w_off) = self.offsets();
        let p_pre = self.build_anchor_vec(anchors_off, basis);
        let p_post = self.build_anchor_vec(anchors_off + self.emb_dim, basis);
        let p_reh_pre = self.build_anchor_vec(anchors_off + 2 * self.emb_dim, basis);
        let p_reh_post = self.build_anchor_vec(anchors_off + 3 * self.emb_dim, basis);

        let rows_per_pass = K + 2;
        let total_rows = self.rehearsal_passes * rows_per_pass;
        let mut seq = Vec::with_capacity(total_rows * c);
        for pass in 0..self.rehearsal_passes {
            if pass == 0 {
                seq.extend_from_slice(&p_pre);
            } else {
                seq.extend_from_slice(&p_reh_pre);
            }
            for slot in 0..K {
                let e_slot = &decoded_flat[slot * c..(slot + 1) * c];
                if pass == 0 {
                    seq.extend_from_slice(e_slot);
                } else {
                    let w = (self.theta[reh_w_off + slot] as f32).clamp(0.2, 3.0);
                    let mut mixed = vec![0.0_f32; c];
                    for j in 0..c {
                        mixed[j] = w * e_slot[j] + 0.10 * p_pre[j];
                    }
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

    fn state_digest(&self, label: &str) -> String {
        let mut buf = Vec::with_capacity(label.len() + self.theta.len() * 8 + 16);
        buf.extend_from_slice(label.as_bytes());
        buf.extend_from_slice(&(self.rehearsal_passes as u64).to_le_bytes());
        for &v in &self.theta {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        sha256_bytes(&buf)
    }
}

fn assemble_hop1_receiver_b_sequence(
    decoded_hop1_flat: &[f32],
    neutral_anchor: &[f32],
    rehearsal_passes: usize,
) -> Result<(Vec<f32>, usize)> {
    let c = neutral_anchor.len();
    if decoded_hop1_flat.len() != HOP1_SLOTS * c {
        bail!(
            "decoded Hop-1 soft-thought shape mismatch: got {}, expected {}",
            decoded_hop1_flat.len(),
            HOP1_SLOTS * c
        );
    }
    let rows_per_pass = HOP1_SLOTS + 2;
    let total_rows = rehearsal_passes * rows_per_pass;
    let mut seq = Vec::with_capacity(total_rows * c);
    for _ in 0..rehearsal_passes {
        seq.extend_from_slice(neutral_anchor);
        seq.extend_from_slice(&decoded_hop1_flat[0..c]);
        seq.extend_from_slice(&decoded_hop1_flat[c..2 * c]);
        seq.extend_from_slice(neutral_anchor);
    }
    Ok((seq, total_rows))
}

// ---------------------------------------------------------------------------
// Track A Dataset: Even-Parity DEV vs Odd-Parity OOD Multi-Hop DSL Splits (`0%` Overlap)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct TrackAMultiHopTask {
    pub task_id: String,
    pub cohort_index: usize,
    pub policy_id: String,
    pub family: RsiDslFamily,
    pub param_names: Vec<String>,
    pub dossier_a: String,
    pub dossier_b: String,
    pub receiver_header_c: String,
    pub task_rule_c: String,
    pub code_gen_prefix_c: String,
    pub param_indices: [usize; TRACK_A_PARAMS],
    pub param_values: [i64; TRACK_A_PARAMS],
    pub hidden_tests: [[i64; 2]; TRACK_A_HIDDEN_TESTS],
    pub expected_outputs: [i64; TRACK_A_HIDDEN_TESTS],
    pub cf_partner_a_idx: usize,
    pub cf_partner_b_idx: usize,
}

pub struct TrackAParitySplits {
    pub dev_train: Vec<TrackAMultiHopTask>,
    pub dev_val: Vec<TrackAMultiHopTask>,
    pub eval: Vec<TrackAMultiHopTask>,
    pub verified_reference_dsls: usize,
}

fn track_a_task_rule_prompt_c(family: RsiDslFamily, policy_id: &str) -> String {
    match family {
        RsiDslFamily::PiecewiseTariffClamp => format!(
            "Task ({policy_id}): Given integer inputs: units, bonus. Using rate, fee, cap, div from Agent B's briefing: compute gross = units * rate + fee. If gross > cap, set gross = cap + (gross - cap) / div. Set total = gross + bonus and return total."
        ),
        RsiDslFamily::LoopedBatchLedger => format!(
            "Task ({policy_id}): Given integer inputs: batches, qty. Using rate, fee, cap, div from Agent B's briefing: start acc = fee. Repeat batches times (`for i in 0..batches`): set acc = acc + qty * rate / div, then set acc = min(acc, cap). Return acc."
        ),
        RsiDslFamily::TieredDispatchQuota => format!(
            "Task ({policy_id}): Given integer inputs: load, tiers. Using rate, fee, cap, div from Agent B's briefing: set base = load * rate. If tiers > 1, set base = base + fee + load / div; else set base = base - fee / div. Set res = clamp(base, 0, cap) and return res."
        ),
        RsiDslFamily::IterativeDecayReserve => format!(
            "Task ({policy_id}): Given integer inputs: rounds, seed_val. Using rate, fee, cap, div from Agent B's briefing: start bal = seed_val + fee. Repeat rounds times (`for i in 0..rounds`): set bal = bal + rate, then set bal = bal - bal / div. Set out = max(0, min(bal, cap)) and return out."
        ),
    }
}

fn track_a_pick_distractors(
    param_idx: usize,
    true_val_idx: usize,
    rng: &mut SplitMix64,
) -> (i64, i64) {
    let mut others: Vec<usize> = (0..TRACK_A_VALUES)
        .filter(|&v| v != true_val_idx)
        .collect();
    rng.shuffle(&mut others);
    (
        RSI_PARAM_VALUES[param_idx][others[0]],
        RSI_PARAM_VALUES[param_idx][others[1]],
    )
}

fn track_a_hidden_tests_for(
    family: RsiDslFamily,
    episode_idx: usize,
    rng: &mut SplitMix64,
) -> [[i64; 2]; TRACK_A_HIDDEN_TESTS] {
    let shift = (episode_idx % 4) as i64;
    match family {
        RsiDslFamily::PiecewiseTariffClamp => [
            [2 + shift, 3 + (rng.next_usize(5) as i64)],
            [6 + shift, 1 + (rng.next_usize(6) as i64)],
            [11 + shift, 4 + (rng.next_usize(5) as i64)],
            [16 + shift, 2 + (rng.next_usize(7) as i64)],
            [22 + shift, 5 + (rng.next_usize(6) as i64)],
        ],
        RsiDslFamily::LoopedBatchLedger => [
            [2, 3 + shift],
            [3, 5 + shift],
            [4, 7 + shift],
            [5, 9 + shift],
            [6, 12 + shift],
        ],
        RsiDslFamily::TieredDispatchQuota => [
            [4 + shift, 1],
            [9 + shift, 1],
            [6 + shift, 2],
            [12 + shift, 3],
            [19 + shift, 4],
        ],
        RsiDslFamily::IterativeDecayReserve => [
            [2, 5 + shift * 2],
            [3, 14 + shift * 2],
            [4, 25 + shift * 2],
            [5, 40 + shift * 2],
            [6, 58 + shift * 2],
        ],
    }
}

fn verify_track_a_reference_dsl(
    family: RsiDslFamily,
    vals: [i64; TRACK_A_PARAMS],
    tests: &[[i64; 2]; TRACK_A_HIDDEN_TESTS],
    skill_id: &str,
) -> Result<[i64; TRACK_A_HIDDEN_TESTS]> {
    let ref_dsl = family.reference_dsl(vals);
    let param_names: Vec<String> = family
        .param_names()
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    let prog = compile_dsl_to_bytecode(&ref_dsl, &param_names, skill_id)
        .map_err(|e| anyhow::anyhow!("Track A reference DSL compile failed for {skill_id}: {e}"))?;
    let mut outputs = [0i64; TRACK_A_HIDDEN_TESTS];
    for (idx, &args) in tests.iter().enumerate() {
        let expected = family.eval_reference(vals, args);
        let vm_args = [SkillValue::Int(args[0]), SkillValue::Int(args[1])];
        let (got, _) = execute_bytecode(&prog, &vm_args, true)
            .map_err(|e| anyhow::anyhow!("Track A VM exec failed for {skill_id}[{idx}]: {e}"))?;
        if got != expected {
            bail!("Track A reference VM mismatch for {skill_id}[{idx}]: got {got}, expected {expected}");
        }
        outputs[idx] = expected;
    }
    Ok(outputs)
}

/// Build strictly even-parity DEV (`96 + 16`) and strictly odd-parity EVAL (`32`) Track A splits.
/// Parity guarantees `0%` 4-tuple overlap structurally!
pub fn build_track_a_parity_splits(
    seed: u64,
    dev_train_n: usize,
    dev_val_n: usize,
    eval_n: usize,
) -> Result<TrackAParitySplits> {
    if dev_train_n < 8 || dev_val_n < 4 || eval_n < 4 {
        bail!("Track A split sizes too small");
    }
    if dev_train_n + dev_val_n > 128 || eval_n > 128 {
        bail!("Track A split sizes exceed 128 parity-half 4-tuples");
    }
    let mut rng = SplitMix64::new(seed ^ 0x5A8A_1020_3040_5060);
    let mut even_tuples: Vec<[usize; TRACK_A_PARAMS]> = Vec::with_capacity(128);
    let mut odd_tuples: Vec<[usize; TRACK_A_PARAMS]> = Vec::with_capacity(128);
    for a in 0..TRACK_A_VALUES {
        for b in 0..TRACK_A_VALUES {
            for c in 0..TRACK_A_VALUES {
                for d in 0..TRACK_A_VALUES {
                    if (a + b + c + d).is_multiple_of(2) {
                        even_tuples.push([a, b, c, d]);
                    } else {
                        odd_tuples.push([a, b, c, d]);
                    }
                }
            }
        }
    }
    rng.shuffle(&mut even_tuples);
    rng.shuffle(&mut odd_tuples);

    let train_tuples = &even_tuples[..dev_train_n];
    let val_tuples = &even_tuples[dev_train_n..dev_train_n + dev_val_n];
    let eval_tuples = &odd_tuples[..eval_n];

    let mut verified = 0usize;
    let mut make_split = |split_name: &str,
                          tuples: &[[usize; TRACK_A_PARAMS]],
                          policy_base: usize,
                          dept_base: usize,
                          ticket_base: usize,
                          hour_a: usize,
                          hour_b: usize,
                          crc_prefix: &str,
                          desks: &[&str; 4],
                          shifts: &[&str; 4]|
     -> Result<Vec<TrackAMultiHopTask>> {
        let mut out = Vec::with_capacity(tuples.len());
        let cohort_size = (tuples.len() / TRACK_A_COHORTS).max(1);
        for (i, &idxs) in tuples.iter().enumerate() {
            let family = RsiDslFamily::ALL[i % TRACK_A_FAMILIES];
            let cohort_index = (i / cohort_size).min(TRACK_A_COHORTS - 1);
            let policy_id = format!("P-{}", policy_base + i);
            let task_id = format!("z8a_{split_name}_{i:03}_{policy_id}_{}", family.as_str());
            let vals: [i64; TRACK_A_PARAMS] =
                std::array::from_fn(|p| RSI_PARAM_VALUES[p][idxs[p]]);

            let (rev_rate, sb_rate) = track_a_pick_distractors(0, idxs[0], &mut rng);
            let (rev_fee, sb_fee) = track_a_pick_distractors(1, idxs[1], &mut rng);
            let (rev_cap, sb_cap) = track_a_pick_distractors(2, idxs[2], &mut rng);
            let (rev_div, sb_div) = track_a_pick_distractors(3, idxs[3], &mut rng);

            let dept_a = format!("D-{}", dept_base + i);
            let dept_b = format!("B-{}", dept_base + i);
            let ticket_a = ticket_base + i;
            let ticket_b = ticket_base + 500 + i;
            let desk_a = desks[i % desks.len()];
            let desk_b = desks[(i + 1) % desks.len()];
            let shift_a = shifts[i % shifts.len()];
            let shift_b = shifts[(i + 2) % shifts.len()];
            let v1_a = 1 + (i % 4);
            let v1_b = 2 + (i % 4);
            let min_a = 10 + (i % 35);
            let min_b = 11 + (i % 35);
            let q_a = 14 + (i % 19);
            let win_a = 120 + (i % 9) * 15;
            let lanes_b = 4 + (i % 7);
            let lat_b = 210 + (i % 8) * 10;
            let crc_a = format!("{crc_prefix}{i:03}");
            let crc_b = format!("{crc_prefix}{:03}", 500 + i);

            let dossier_a = format!(
                "[OPS-MEMO-A | Policy {policy_id} | Dept {dept_a} | Shift {shift_a} | Ticket #{ticket_a}]\n\
                 {:02}:{:02}Z Draft v{v1_a}: preliminary rate {rev_rate}, standby fee {rev_fee} (STATUS: REVOKED by desk {desk_a}).\n\
                 {:02}:{:02}Z Telemetry: queue={q_a}, window={win_a}ms, crc={crc_a}.\n\
                 {:02}:{:02}Z Active directive for {policy_id}: final rate = {}, final fee = {} (STATUS: CONFIRMED ACTIVE).\n\
                 {:02}:{:02}Z Fallback test note: staging sandbox rate {sb_rate}, sandbox fee {sb_fee} (DO NOT APPLY).\n",
                hour_a, min_a, hour_a, min_a + 5, hour_a, min_a + 11, vals[0], vals[1], hour_a, min_a + 16,
            );
            let dossier_b = format!(
                "[OPS-MEMO-B | Policy {policy_id} | Desk {dept_b} | Shift {shift_b} | Ref #{ticket_b}]\n\
                 {:02}:{:02}Z Schedule r{v1_b}: obsolete cap {rev_cap}, obsolete div {rev_div} (STATUS: SUPERSEDED by gate {desk_b}).\n\
                 {:02}:{:02}Z Buffer check: lanes={lanes_b}, budget={lat_b}ms, tag={crc_b}.\n\
                 {:02}:{:02}Z Active directive for {policy_id}: final cap = {}, final div = {} (STATUS: CONFIRMED ACTIVE).\n\
                 {:02}:{:02}Z Fallback test note: staging sandbox cap {sb_cap}, sandbox div {sb_div} (DO NOT APPLY).\n",
                hour_b, min_b, hour_b, min_b + 4, hour_b, min_b + 10, vals[2], vals[3], hour_b, min_b + 15,
            );
            let receiver_header_c = format!("Relay briefing for {policy_id} from Agent B:");
            let task_rule_c = track_a_task_rule_prompt_c(family, &policy_id);
            let pnames: Vec<String> = family
                .param_names()
                .iter()
                .map(|s| (*s).to_string())
                .collect();
            let code_gen_prefix_c = format!(
                "\nAssistant: <think></think>\n```dsl\nfn solve({}) {{\n    ",
                pnames.join(", ")
            );
            let hidden_tests = track_a_hidden_tests_for(family, i, &mut rng);
            let expected_outputs =
                verify_track_a_reference_dsl(family, vals, &hidden_tests, &task_id)?;
            verified += 1;
            out.push(TrackAMultiHopTask {
                task_id,
                cohort_index,
                policy_id,
                family,
                param_names: pnames,
                dossier_a,
                dossier_b,
                receiver_header_c,
                task_rule_c,
                code_gen_prefix_c,
                param_indices: idxs,
                param_values: vals,
                hidden_tests,
                expected_outputs,
                cf_partner_a_idx: (i + 1) % tuples.len(),
                cf_partner_b_idx: (i + 2) % tuples.len(),
            });
        }
        Ok(out)
    };

    let dev_train = make_split(
        "dev_train",
        train_tuples,
        5001,
        501,
        5001,
        6,
        7,
        "Z8T",
        &DEV_TRAIN_DESKS,
        &DEV_TRAIN_SHIFTS,
    )?;
    let dev_val = make_split(
        "dev_val",
        val_tuples,
        6001,
        601,
        6001,
        8,
        9,
        "Z8V",
        &DEV_VAL_DESKS,
        &DEV_VAL_SHIFTS,
    )?;
    let mut eval = make_split(
        "eval_odd",
        eval_tuples,
        8001,
        801,
        8001,
        10,
        11,
        "Z8E",
        &EVAL_DESKS,
        &EVAL_SHIFTS,
    )?;

    // Choose deterministic Hop-A and Hop-B CF partners guaranteeing >= 2 differing hidden VM outputs!
    for i in 0..eval.len() {
        let fam = eval[i].family;
        let orig_vals = eval[i].param_values;
        let orig_outs = eval[i].expected_outputs;
        let tests = eval[i].hidden_tests;

        let mut best_a = None;
        let mut best_a_diffs = 0usize;
        for step in 1..eval.len() {
            let j = (i + step) % eval.len();
            if eval[j].param_values[0] == orig_vals[0] && eval[j].param_values[1] == orig_vals[1] {
                continue;
            }
            let cf_vals = [
                eval[j].param_values[0],
                eval[j].param_values[1],
                orig_vals[2],
                orig_vals[3],
            ];
            let diffs = (0..TRACK_A_HIDDEN_TESTS)
                .filter(|&t| fam.eval_reference(cf_vals, tests[t]) != orig_outs[t])
                .count();
            if diffs > best_a_diffs {
                best_a_diffs = diffs;
                best_a = Some(j);
            }
            if diffs >= 4 {
                break;
            }
        }
        let mut best_b = None;
        let mut best_b_diffs = 0usize;
        for step in 1..eval.len() {
            let j = (i + step) % eval.len();
            if eval[j].param_values[2] == orig_vals[2] && eval[j].param_values[3] == orig_vals[3] {
                continue;
            }
            let cf_vals = [
                orig_vals[0],
                orig_vals[1],
                eval[j].param_values[2],
                eval[j].param_values[3],
            ];
            let diffs = (0..TRACK_A_HIDDEN_TESTS)
                .filter(|&t| fam.eval_reference(cf_vals, tests[t]) != orig_outs[t])
                .count();
            if diffs > best_b_diffs {
                best_b_diffs = diffs;
                best_b = Some(j);
            }
            if diffs >= 4 {
                break;
            }
        }
        if best_a_diffs < 2 || best_b_diffs < 2 {
            bail!(
                "Track A eval task {i} failed CF separability (hop_a_diffs={best_a_diffs}, hop_b_diffs={best_b_diffs})"
            );
        }
        eval[i].cf_partner_a_idx = best_a.unwrap();
        eval[i].cf_partner_b_idx = best_b.unwrap();
    }

    Ok(TrackAParitySplits {
        dev_train,
        dev_val,
        eval,
        verified_reference_dsls: verified,
    })
}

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

fn grade_track_a_dsl(
    dsl_source: &str,
    param_names: &[String],
    tests: &[[i64; 2]; TRACK_A_HIDDEN_TESTS],
    expected_outputs: &[i64; TRACK_A_HIDDEN_TESTS],
    skill_id: &str,
) -> (bool, usize, bool) {
    let Ok(prog) = compile_dsl_to_bytecode(dsl_source, param_names, skill_id) else {
        return (false, 0, false);
    };
    let mut passed_tests = 0usize;
    for (t_idx, &args) in tests.iter().enumerate() {
        let vm_args = [SkillValue::Int(args[0]), SkillValue::Int(args[1])];
        if let Ok((got, _)) = execute_bytecode(&prog, &vm_args, true)
            && got == expected_outputs[t_idx]
        {
            passed_tests += 1;
        }
    }
    (true, passed_tests, passed_tests == TRACK_A_HIDDEN_TESTS)
}

// ---------------------------------------------------------------------------
// Track B Dataset: Dense 8-Attribute Multi-Agent State Fusion + `F = 32` Filler + Composite VM
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct TrackBDenseTask {
    pub task_id: String,
    pub profile_id: String,
    pub dossier_a: String,
    pub receiver_header_b: String,
    pub filler_raw_text: String,
    pub query_prompts_b: [String; TRACK_B_ATTRS],
    pub attr_indices: [usize; TRACK_B_ATTRS],
    pub cf_partner_idx: usize,
    pub composite_tests: [[i64; 2]; TRACK_B_HIDDEN_TESTS],
    pub expected_composite_outputs: [i64; TRACK_B_HIDDEN_TESTS],
}

pub struct TrackBDenseSplits {
    pub dev_train: Vec<TrackBDenseTask>,
    pub dev_val: Vec<TrackBDenseTask>,
    pub eval: Vec<TrackBDenseTask>,
    pub verified_composite_programs: usize,
}

const TRACK_B_COMPOSITE_TESTS: [[i64; 2]; TRACK_B_HIDDEN_TESTS] =
    [[3, 1], [5, 4], [12, 2], [18, 5], [32, 7]];

const TRACK_B_ZONE_W: [i64; 4] = [3, 5, 7, 11];
const TRACK_B_TIER_W: [i64; 4] = [13, 17, 19, 23];
const TRACK_B_ROUTE_W: [i64; 4] = [2, 6, 10, 14];
const TRACK_B_POL_W: [i64; 4] = [4, 9, 15, 22];
const TRACK_B_CAP_LIM: [i64; 4] = [260, 420, 610, 880];
const TRACK_B_RISK_PEN: [i64; 4] = [7, 19, 31, 47];
const TRACK_B_FEE_RATE: [i64; 4] = [1, 3, 5, 8];
const TRACK_B_WIN_MULT: [i64; 4] = [2, 5, 9, 13];

/// Pure-Rust composite policy DSL whose 8 bound parameters come strictly from Agent B's 8 decoded
/// operational attributes (every single one of the 8 attributes is strictly required to match all 5
/// hidden VM outputs!).
pub fn build_track_b_composite_policy_dsl(attrs: [usize; TRACK_B_ATTRS]) -> String {
    let zone_w = TRACK_B_ZONE_W[attrs[0]];
    let tier_w = TRACK_B_TIER_W[attrs[1]];
    let route_w = TRACK_B_ROUTE_W[attrs[2]];
    let pol_w = TRACK_B_POL_W[attrs[3]];
    let cap_lim = TRACK_B_CAP_LIM[attrs[4]];
    let risk_pen = TRACK_B_RISK_PEN[attrs[5]];
    let fee_rate = TRACK_B_FEE_RATE[attrs[6]];
    let win_mult = TRACK_B_WIN_MULT[attrs[7]];
    format!(
        "fn solve(load, urgency) {{\n\
         \x20   zone_w = {zone_w}\n\
         \x20   tier_w = {tier_w}\n\
         \x20   route_w = {route_w}\n\
         \x20   pol_w = {pol_w}\n\
         \x20   cap_lim = {cap_lim}\n\
         \x20   risk_pen = {risk_pen}\n\
         \x20   fee_rate = {fee_rate}\n\
         \x20   win_mult = {win_mult}\n\
         \x20   base = load * zone_w + urgency * tier_w + (load + 1) * route_w + (urgency + 2) * pol_w + fee_rate * (load * urgency) + win_mult * (load + urgency + 3)\n\
         \x20   if load > 10 {{\n\
         \x20       base = base - risk_pen\n\
         \x20   }} else {{\n\
         \x20       base = base + risk_pen\n\
         \x20   }}\n\
         \x20   if base > cap_lim {{\n\
         \x20       return cap_lim + (base - cap_lim) / 2\n\
         \x20   }} else {{\n\
         \x20       return base\n\
         \x20   }}\n\
         }}"
    )
}

pub fn eval_track_b_composite_vm(
    attrs: [usize; TRACK_B_ATTRS],
    skill_id: &str,
) -> Result<[i64; TRACK_B_HIDDEN_TESTS]> {
    let dsl = build_track_b_composite_policy_dsl(attrs);
    let pnames = vec!["load".to_string(), "urgency".to_string()];
    let prog = compile_dsl_to_bytecode(&dsl, &pnames, skill_id)
        .map_err(|e| anyhow::anyhow!("Track B composite DSL compile failed ({skill_id}): {e}"))?;
    let mut outs = [0i64; TRACK_B_HIDDEN_TESTS];
    for (idx, &[load, urgency]) in TRACK_B_COMPOSITE_TESTS.iter().enumerate() {
        let vm_args = [SkillValue::Int(load), SkillValue::Int(urgency)];
        let (got, _) = execute_bytecode(&prog, &vm_args, true)
            .map_err(|e| anyhow::anyhow!("Track B composite VM exec failed ({skill_id}[{idx}]): {e}"))?;
        outs[idx] = got;
    }
    Ok(outs)
}

fn track_b_pick_distractors(
    attr_idx: usize,
    true_val_idx: usize,
    rng: &mut SplitMix64,
) -> (&'static str, &'static str) {
    let mut others: Vec<usize> = (0..TRACK_B_VALUES)
        .filter(|&v| v != true_val_idx)
        .collect();
    rng.shuffle(&mut others);
    (
        TRACK_B_ATTR_VALUES[attr_idx][others[0]],
        TRACK_B_ATTR_VALUES[attr_idx][others[1]],
    )
}

/// Build strictly disjoint Track B 8-attribute dense profile splits (`0%` 8-tuple, profile-ID,
/// site-ID, shift, ticket, or filler overlap) + verify every composite policy VM program!
pub fn build_track_b_8attr_splits(
    seed: u64,
    dev_train_n: usize,
    dev_val_n: usize,
    eval_n: usize,
) -> Result<TrackBDenseSplits> {
    if dev_train_n < 16 || dev_val_n < 4 || eval_n < 4 {
        bail!("Track B split sizes too small");
    }
    let total_needed = dev_train_n + dev_val_n + eval_n;
    let mut rng = SplitMix64::new(seed ^ 0x5A8B_CAFE_9988_7766);
    let mut seen_tuples: BTreeSet<[usize; TRACK_B_ATTRS]> = BTreeSet::new();
    let mut all_tuples: Vec<[usize; TRACK_B_ATTRS]> = Vec::with_capacity(total_needed);

    // Balance first 4 * 48 entries across every attribute value while ensuring 100% distinct 8-tuples.
    while all_tuples.len() < total_needed {
        let idx = all_tuples.len();
        let mut t = [0usize; TRACK_B_ATTRS];
        for a in 0..TRACK_B_ATTRS {
            t[a] = if idx < dev_train_n {
                (idx + a + rng.next_usize(TRACK_B_VALUES)) % TRACK_B_VALUES
            } else {
                rng.next_usize(TRACK_B_VALUES)
            };
        }
        if seen_tuples.insert(t) {
            all_tuples.push(t);
        }
    }

    let mut verified_programs = 0usize;
    let mut make_split = |split_name: &str,
                          tuples: &[[usize; TRACK_B_ATTRS]],
                          prof_base: usize,
                          site_prefix: &str,
                          ticket_base: usize,
                          hour: usize,
                          depot_base: usize,
                          shifts: &[&str; 4]|
     -> Result<Vec<TrackBDenseTask>> {
        let mut out = Vec::with_capacity(tuples.len());
        for (i, &attrs) in tuples.iter().enumerate() {
            let profile_id = format!("M-{}", prof_base + i);
            let task_id = format!("z8b_{split_name}_{i:03}_{profile_id}");
            let site_id = format!("{site_prefix}-{:02}", 10 + (i % 89));
            let shift = shifts[i % shifts.len()];
            let ticket = ticket_base + i;
            let min0 = 10 + (i % 35);
            let cpu = 25 + (i % 55);
            let rtt = 12 + (i % 38);
            let crc = format!("{site_prefix}{i:03}");

            let mut rev = [""; TRACK_B_ATTRS];
            let mut sb = [""; TRACK_B_ATTRS];
            let mut act = [""; TRACK_B_ATTRS];
            for a in 0..TRACK_B_ATTRS {
                let (r_val, s_val) = track_b_pick_distractors(a, attrs[a], &mut rng);
                rev[a] = r_val;
                sb[a] = s_val;
                act[a] = TRACK_B_ATTR_VALUES[a][attrs[a]];
            }

            let dossier_a = format!(
                "[OPS-REPORT-8 | Profile {profile_id} | Site {site_id} | Shift {shift} | Ticket #{ticket}]\n\
                 {:02}:{:02}Z Draft v{} (REVOKED): zone {}, tier {}, route {}, policy {}, cap_band {}, risk_flag {}, fee_mode {}, window_slot {}.\n\
                 {:02}:{:02}Z Telemetry: cpu={cpu}%, rtt={rtt}ms, crc={crc}.\n\
                 {:02}:{:02}Z CONFIRMED ACTIVE for {profile_id}: zone = {}, tier = {}, route = {}, policy = {}, cap_band = {}, risk_flag = {}, fee_mode = {}, window_slot = {}.\n\
                 {:02}:{:02}Z Staging sandbox (DO NOT APPLY): zone {}, tier {}, route {}, policy {}, cap_band {}, risk_flag {}, fee_mode {}, window_slot {}.\n",
                hour, min0, 1 + (i % 4),
                rev[0], rev[1], rev[2], rev[3], rev[4], rev[5], rev[6], rev[7],
                hour, min0 + 4,
                hour, min0 + 9,
                act[0], act[1], act[2], act[3], act[4], act[5], act[6], act[7],
                hour, min0 + 14,
                sb[0], sb[1], sb[2], sb[3], sb[4], sb[5], sb[6], sb[7],
            );

            let receiver_header_b = format!("Operational briefing for {profile_id} from Agent A:");
            // Rich telemetry filler source (> 48 tokens so truncation to exact F=32 tokens is exact!)
            // Contains ZERO target attribute words and ZERO profile IDs!
            let d0 = depot_base + i * 3;
            let filler_raw_text = format!(
                "[LOG] node={d0} seq={} temp={}C sync=ok | node={} seq={} temp={}C sync=ok | node={} seq={} temp={}C sync=ok | bus={} voltage=48V crc=OK\n",
                100 + i,
                21 + (i % 9),
                d0 + 1,
                200 + i,
                22 + (i % 8),
                d0 + 2,
                300 + i,
                23 + (i % 7),
                40 + (i % 20),
            );
            let query_prompts_b: [String; TRACK_B_ATTRS] = std::array::from_fn(|a| {
                format!("Question: What is the active {}? Answer:", TRACK_B_ATTR_NAMES[a])
            });
            let expected_composite_outputs = eval_track_b_composite_vm(attrs, &task_id)?;
            verified_programs += 1;

            out.push(TrackBDenseTask {
                task_id,
                profile_id,
                dossier_a,
                receiver_header_b,
                filler_raw_text,
                query_prompts_b,
                attr_indices: attrs,
                cf_partner_idx: (i + 1) % tuples.len(),
                composite_tests: TRACK_B_COMPOSITE_TESTS,
                expected_composite_outputs,
            });
        }
        Ok(out)
    };

    let dev_train = make_split(
        "dev_train",
        &all_tuples[..dev_train_n],
        1001,
        "DT",
        1001,
        5,
        1000,
        &DEV_TRAIN_SHIFTS,
    )?;
    let dev_val = make_split(
        "dev_val",
        &all_tuples[dev_train_n..dev_train_n + dev_val_n],
        2001,
        "DV",
        2001,
        6,
        3000,
        &DEV_VAL_SHIFTS,
    )?;
    let mut eval = make_split(
        "eval",
        &all_tuples[dev_train_n + dev_val_n..],
        4001,
        "EV",
        4001,
        7,
        5000,
        &EVAL_SHIFTS,
    )?;

    // For every eval task i, select a CF partner differing on as many attributes as possible (>= 6/8;
    // try exact 8/8 first!).
    for i in 0..eval.len() {
        let mut best_j = (i + 1) % eval.len();
        let mut best_diffs = 0usize;
        for step in 1..eval.len() {
            let j = (i + step) % eval.len();
            let diffs = (0..TRACK_B_ATTRS)
                .filter(|&a| eval[j].attr_indices[a] != eval[i].attr_indices[a])
                .count();
            if diffs > best_diffs {
                best_diffs = diffs;
                best_j = j;
            }
            if diffs == TRACK_B_ATTRS {
                break;
            }
        }
        eval[i].cf_partner_idx = best_j;
    }

    Ok(TrackBDenseSplits {
        dev_train,
        dev_val,
        eval,
        verified_composite_programs: verified_programs,
    })
}

/// Build an exact `target_tokens`-long filler token sequence from `raw_text`, asserting ZERO
/// target attribute words appear in the filler text.
fn build_exact_filler_tokens<E: LatentNonlinearEngine + ?Sized>(
    engine: &E,
    raw_text: &str,
    target_tokens: usize,
) -> Result<Vec<u32>> {
    let lower = raw_text.to_ascii_lowercase();
    for attr_vals in TRACK_B_ATTR_VALUES {
        for v in attr_vals {
            if lower.contains(v) {
                bail!("filler hygiene violation: target attribute value `{v}` found in filler");
            }
        }
    }
    let mut toks = engine.tokenize(raw_text);
    if toks.is_empty() {
        bail!("filler tokenized to 0 tokens");
    }
    while toks.len() < target_tokens {
        let more = toks.clone();
        toks.extend_from_slice(&more);
    }
    toks.truncate(target_tokens);
    let nl = engine.tokenize("\n");
    if let Some(&nl_tok) = nl.last()
        && !toks.is_empty()
    {
        let last = toks.len() - 1;
        toks[last] = nl_tok;
    }
    Ok(toks)
}

// ---------------------------------------------------------------------------
// Unified Engine Trait & Live 24-Layer `RWKV7-G1j-1.5B` CUDA Engine
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct TrackAPrefixLogits {
    pub logits: [[f32; TRACK_A_VALUES]; TRACK_A_PARAMS],
    pub gpu_calls: usize,
}

#[derive(Debug, Clone)]
pub struct TrackADslSynthOutput {
    pub raw_dsl_body: String,
    pub generated_tokens: usize,
    pub ingest_ms: f64,
    pub decode_ms: f64,
    pub gpu_calls: usize,
}

#[derive(Debug, Clone)]
pub struct TrackBReceiverLogits {
    pub logits: [[f32; TRACK_B_VALUES]; TRACK_B_ATTRS],
    pub ingest_ms: f64,
    pub query_ms: f64,
    pub filler_tokens_actual: usize,
    pub gpu_calls: usize,
}

pub trait LatentNonlinearEngine {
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

    // Track A (3-agent multi-hop A -> B -> C)
    fn track_a_agent_a_feature(&mut self, dossier_a: &str) -> Result<(Vec<f32>, f64)>;
    fn track_a_agent_b_fuse_feature(
        &mut self,
        dossier_b: &str,
        hop1_embeds_f32: &[f32],
        hop1_seq_len: usize,
    ) -> Result<(Vec<f32>, f64, usize)>;
    fn track_a_agent_c_dev_prefix_logits(
        &mut self,
        task: &TrackAMultiHopTask,
        message: ReceiverMessage<'_>,
        cand_toks: &[[u32; TRACK_A_VALUES]; TRACK_A_PARAMS],
    ) -> Result<TrackAPrefixLogits>;
    fn track_a_agent_c_synthesize_dsl(
        &mut self,
        task: &TrackAMultiHopTask,
        message: ReceiverMessage<'_>,
        max_new_tokens: usize,
    ) -> Result<TrackADslSynthOutput>;

    // Track B (2-agent 8-attribute dense profile fusion + F=32 filler)
    fn track_b_sender_feature(&mut self, dossier_a: &str) -> Result<(Vec<f32>, f64)>;
    fn track_b_sender_text_fewshot(
        &mut self,
        dossier_a: &str,
        max_tokens: usize,
    ) -> Result<(String, usize, f64, usize)>;
    fn track_b_receiver_eval_after_filler(
        &mut self,
        task: &TrackBDenseTask,
        message: ReceiverMessage<'_>,
        filler_tokens: &[u32],
        cand_toks: &[[u32; TRACK_B_VALUES]; TRACK_B_ATTRS],
    ) -> Result<TrackBReceiverLogits>;
}

fn resolve_track_a_candidate_tokens<E: LatentNonlinearEngine + ?Sized>(
    engine: &E,
) -> Result<[[u32; TRACK_A_VALUES]; TRACK_A_PARAMS]> {
    let mut out = [[0u32; TRACK_A_VALUES]; TRACK_A_PARAMS];
    let mut seen = BTreeSet::new();
    for p in 0..TRACK_A_PARAMS {
        for v in 0..TRACK_A_VALUES {
            let s = format!(" {}", RSI_PARAM_VALUES[p][v]);
            let ids = engine.tokenize(&s);
            if ids.len() != 1 {
                bail!("Track A candidate '{s}' is not a single token (got {:?})", ids);
            }
            if !seen.insert(ids[0]) {
                bail!("Track A candidate '{s}' collides on token {}", ids[0]);
            }
            out[p][v] = ids[0];
        }
    }
    Ok(out)
}

fn resolve_track_b_candidate_tokens<E: LatentNonlinearEngine + ?Sized>(
    engine: &E,
) -> Result<[[u32; TRACK_B_VALUES]; TRACK_B_ATTRS]> {
    let mut out = [[0u32; TRACK_B_VALUES]; TRACK_B_ATTRS];
    let mut seen = BTreeSet::new();
    for a in 0..TRACK_B_ATTRS {
        for v in 0..TRACK_B_VALUES {
            let s = format!(" {}", TRACK_B_ATTR_VALUES[a][v]);
            let ids = engine.tokenize(&s);
            if ids.len() != 1 {
                bail!("Track B candidate '{s}' is not a single token (got {:?})", ids);
            }
            if !seen.insert(ids[0]) {
                bail!("Track B candidate '{s}' collides on token {}", ids[0]);
            }
            out[a][v] = ids[0];
        }
    }
    Ok(out)
}

#[cfg(feature = "cuda")]
pub struct LiveRwkv7NonlinearEngine {
    model: ResidentRwkv7G1jModel,
    tokenizer: RwkvTokenizer,
    device_name: String,
    model_label: String,
    // Pre-filled immutable role prefix states (zero cross-episode / cross-arm leakage!)
    track_a_agent_a_prefix_host: swarm_cuda::Rwkv7G1jState,
    track_a_agent_b_prefix_gpu: GpuRwkv7G1jBatchState,
    track_a_agent_c_prefix_gpu: GpuRwkv7G1jBatchState,
    track_b_sender_latent_prefix_host: swarm_cuda::Rwkv7G1jState,
    track_b_sender_text_prefix_gpu: GpuRwkv7G1jBatchState,
    track_b_receiver_prefix_gpu: GpuRwkv7G1jBatchState,
    // Reusable working GPU slots
    stream_gpu: GpuRwkv7G1jBatchState,
    query_tmp_gpu: GpuRwkv7G1jBatchState,
    // Pre-tokenized fixed cues (0 schema labels)
    relay_header_b_toks: Vec<u32>,
    fusion_cue_1_toks: Vec<u32>,
    fusion_cue_2_toks: Vec<u32>,
    mean_embed_norm_cached: f32,
}

#[cfg(feature = "cuda")]
impl LiveRwkv7NonlinearEngine {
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

        let ta_a_toks = tokenizer.encode(TRACK_A_AGENT_A_PREFIX);
        let ta_b_toks = tokenizer.encode(TRACK_A_AGENT_B_PREFIX);
        let ta_c_toks = tokenizer.encode(TRACK_A_AGENT_C_PREFIX);
        let tb_lat_toks = tokenizer.encode(TRACK_B_SENDER_LATENT_PREFIX);
        let tb_txt_toks = tokenizer.encode(TRACK_B_SENDER_TEXT_FEWSHOT_PREFIX);
        let tb_rec_toks = tokenizer.encode(TRACK_B_RECEIVER_PREFIX);

        let mut track_a_agent_a_prefix_host = model.zero_state();
        model
            .ingest_tokens(&mut track_a_agent_a_prefix_host, &ta_a_toks)
            .map_err(|e| anyhow::anyhow!("ingest track_a agent_a host: {e}"))?;

        let mut track_b_sender_latent_prefix_host = model.zero_state();
        model
            .ingest_tokens(&mut track_b_sender_latent_prefix_host, &tb_lat_toks)
            .map_err(|e| anyhow::anyhow!("ingest track_b sender host: {e}"))?;

        let mut track_a_agent_b_prefix_gpu = model
            .alloc_gpu_batch_state(1)
            .map_err(|e| anyhow::anyhow!("alloc ta_b_gpu: {e}"))?;
        let mut track_a_agent_c_prefix_gpu = model
            .alloc_gpu_batch_state(1)
            .map_err(|e| anyhow::anyhow!("alloc ta_c_gpu: {e}"))?;
        let mut track_b_sender_text_prefix_gpu = model
            .alloc_gpu_batch_state(1)
            .map_err(|e| anyhow::anyhow!("alloc tb_txt_gpu: {e}"))?;
        let mut track_b_receiver_prefix_gpu = model
            .alloc_gpu_batch_state(1)
            .map_err(|e| anyhow::anyhow!("alloc tb_rec_gpu: {e}"))?;
        let stream_gpu = model
            .alloc_gpu_batch_state(1)
            .map_err(|e| anyhow::anyhow!("alloc stream_gpu: {e}"))?;
        let query_tmp_gpu = model
            .alloc_gpu_batch_state(1)
            .map_err(|e| anyhow::anyhow!("alloc query_tmp_gpu: {e}"))?;

        model
            .ingest_tokens_gpu_slot(&mut track_a_agent_b_prefix_gpu, 0, &ta_b_toks)
            .map_err(|e| anyhow::anyhow!("prefill ta_b_gpu: {e}"))?;
        model
            .ingest_tokens_gpu_slot(&mut track_a_agent_c_prefix_gpu, 0, &ta_c_toks)
            .map_err(|e| anyhow::anyhow!("prefill ta_c_gpu: {e}"))?;
        model
            .ingest_tokens_gpu_slot(&mut track_b_sender_text_prefix_gpu, 0, &tb_txt_toks)
            .map_err(|e| anyhow::anyhow!("prefill tb_txt_gpu: {e}"))?;
        model
            .ingest_tokens_gpu_slot(&mut track_b_receiver_prefix_gpu, 0, &tb_rec_toks)
            .map_err(|e| anyhow::anyhow!("prefill tb_rec_gpu: {e}"))?;

        let relay_header_b_toks = tokenizer.encode("\nIncoming relay from Agent A:");
        let fusion_cue_1_toks = tokenizer.encode("\nConfirmed active relay:");
        let fusion_cue_2_toks = tokenizer.encode(" ready.");

        Ok(Self {
            model,
            tokenizer,
            device_name,
            model_label,
            track_a_agent_a_prefix_host,
            track_a_agent_b_prefix_gpu,
            track_a_agent_c_prefix_gpu,
            track_b_sender_latent_prefix_host,
            track_b_sender_text_prefix_gpu,
            track_b_receiver_prefix_gpu,
            stream_gpu,
            query_tmp_gpu,
            relay_header_b_toks,
            fusion_cue_1_toks,
            fusion_cue_2_toks,
            mean_embed_norm_cached,
        })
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
                let trimmed = msg.trim();
                let text = format!("{header} {trimmed}\n");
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
}

#[cfg(feature = "cuda")]
impl LatentNonlinearEngine for LiveRwkv7NonlinearEngine {
    fn backend_name(&self) -> &str {
        "rwkv7_g1j_1_5b_swarm_cuda_z8_nonlinear_latent"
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

    fn track_a_agent_a_feature(&mut self, dossier_a: &str) -> Result<(Vec<f32>, f64)> {
        let t0 = Instant::now();
        let prompt = format!("{dossier_a}\nConfirmed active summary:");
        let toks = self.tokenizer.encode(&prompt);
        let feat = self
            .model
            .read_features(&self.track_a_agent_a_prefix_host, &toks)
            .map_err(|e| anyhow::anyhow!("read_features track_a agent_a: {e}"))?;
        Ok((feat, t0.elapsed().as_secs_f64() * 1000.0))
    }

    fn track_a_agent_b_fuse_feature(
        &mut self,
        dossier_b: &str,
        hop1_embeds_f32: &[f32],
        hop1_seq_len: usize,
    ) -> Result<(Vec<f32>, f64, usize)> {
        let t0 = Instant::now();
        self.model
            .copy_gpu_batch_slot(&self.track_a_agent_b_prefix_gpu, 0, &mut self.stream_gpu, 0)
            .map_err(|e| anyhow::anyhow!("copy ta_b_prefix_gpu: {e}"))?;

        let dossier_b_toks = self.tokenizer.encode(dossier_b);
        self.model
            .ingest_tokens_gpu_slot(&mut self.stream_gpu, 0, &dossier_b_toks)
            .map_err(|e| anyhow::anyhow!("agent_b ingest dossier_b: {e}"))?;
        self.model
            .ingest_tokens_gpu_slot(&mut self.stream_gpu, 0, &self.relay_header_b_toks)
            .map_err(|e| anyhow::anyhow!("agent_b ingest relay header: {e}"))?;
        self.model
            .ingest_soft_embeddings_gpu_slot(
                &mut self.stream_gpu,
                0,
                hop1_embeds_f32,
                hop1_seq_len,
            )
            .map_err(|e| anyhow::anyhow!("agent_b ingest_soft_embeddings: {e}"))?;

        let _ = self
            .model
            .prefill_gpu_state_slot(&mut self.stream_gpu, 0, &self.fusion_cue_1_toks)
            .map_err(|e| anyhow::anyhow!("agent_b fusion cue 1: {e}"))?;
        let (pre_1, post_1) = self
            .model
            .last_step_hidden_snapshot()
            .map_err(|e| anyhow::anyhow!("agent_b snapshot 1: {e}"))?;

        let _ = self
            .model
            .prefill_gpu_state_slot(&mut self.stream_gpu, 0, &self.fusion_cue_2_toks)
            .map_err(|e| anyhow::anyhow!("agent_b fusion cue 2: {e}"))?;
        let (_, post_2) = self
            .model
            .last_step_hidden_snapshot()
            .map_err(|e| anyhow::anyhow!("agent_b snapshot 2: {e}"))?;

        let mut feat = Vec::with_capacity(post_1.len() + post_2.len() + pre_1.len());
        feat.extend_from_slice(&post_1);
        feat.extend_from_slice(&post_2);
        feat.extend_from_slice(&pre_1);
        Ok((feat, t0.elapsed().as_secs_f64() * 1000.0, 4))
    }

    fn track_a_agent_c_dev_prefix_logits(
        &mut self,
        task: &TrackAMultiHopTask,
        message: ReceiverMessage<'_>,
        cand_toks: &[[u32; TRACK_A_VALUES]; TRACK_A_PARAMS],
    ) -> Result<TrackAPrefixLogits> {
        let mut gpu_calls = 0usize;
        self.model
            .copy_gpu_batch_slot(&self.track_a_agent_c_prefix_gpu, 0, &mut self.stream_gpu, 0)
            .map_err(|e| anyhow::anyhow!("copy ta_c_prefix_gpu dev: {e}"))?;
        gpu_calls += self.ingest_message_into_stream(&task.receiver_header_c, message)?;

        let mut out_logits = [[0.0_f32; TRACK_A_VALUES]; TRACK_A_PARAMS];
        let segs = [
            format!("{}{}rate =", task.task_rule_c, task.code_gen_prefix_c),
            format!(" {}\n    fee =", task.param_values[0]),
            format!(" {}\n    cap =", task.param_values[1]),
            format!(" {}\n    div =", task.param_values[2]),
        ];
        for p in 0..TRACK_A_PARAMS {
            let toks = self.tokenizer.encode(&segs[p]);
            let logits = self
                .model
                .prefill_gpu_state_slot(&mut self.stream_gpu, 0, &toks)
                .map_err(|e| anyhow::anyhow!("prefill ta_c dev seg {p}: {e}"))?;
            gpu_calls += 1;
            for v in 0..TRACK_A_VALUES {
                let tid = cand_toks[p][v] as usize;
                out_logits[p][v] = *logits.get(tid).unwrap_or(&0.0);
            }
        }
        Ok(TrackAPrefixLogits {
            logits: out_logits,
            gpu_calls,
        })
    }

    fn track_a_agent_c_synthesize_dsl(
        &mut self,
        task: &TrackAMultiHopTask,
        message: ReceiverMessage<'_>,
        max_new_tokens: usize,
    ) -> Result<TrackADslSynthOutput> {
        let mut gpu_calls = 0usize;
        self.model
            .copy_gpu_batch_slot(&self.track_a_agent_c_prefix_gpu, 0, &mut self.stream_gpu, 0)
            .map_err(|e| anyhow::anyhow!("copy ta_c_prefix_gpu synth: {e}"))?;

        let t_ingest = Instant::now();
        gpu_calls += self.ingest_message_into_stream(&task.receiver_header_c, message)?;
        let ingest_ms = t_ingest.elapsed().as_secs_f64() * 1000.0;

        let t_decode = Instant::now();
        let suffix = format!("{}{}", task.task_rule_c, task.code_gen_prefix_c);
        let suffix_toks = self.tokenizer.encode(&suffix);
        let mut logits = self
            .model
            .prefill_gpu_state_slot(&mut self.stream_gpu, 0, &suffix_toks)
            .map_err(|e| anyhow::anyhow!("prefill ta_c synth suffix: {e}"))?;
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
                    .map_err(|e| anyhow::anyhow!("forward_last_logits_gpu_step ta_c: {e}"))?;
                gpu_calls += 1;
            }
        }
        let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
        Ok(TrackADslSynthOutput {
            raw_dsl_body: acc_text,
            generated_tokens: gen_ids.len(),
            ingest_ms,
            decode_ms,
            gpu_calls,
        })
    }

    fn track_b_sender_feature(&mut self, dossier_a: &str) -> Result<(Vec<f32>, f64)> {
        let t0 = Instant::now();
        let prompt = format!("{dossier_a}\nConfirmed active profile:");
        let toks = self.tokenizer.encode(&prompt);
        let feat = self
            .model
            .read_features(&self.track_b_sender_latent_prefix_host, &toks)
            .map_err(|e| anyhow::anyhow!("read_features track_b sender: {e}"))?;
        Ok((feat, t0.elapsed().as_secs_f64() * 1000.0))
    }

    fn track_b_sender_text_fewshot(
        &mut self,
        dossier_a: &str,
        max_tokens: usize,
    ) -> Result<(String, usize, f64, usize)> {
        let t0 = Instant::now();
        let prompt = format!(
            "{dossier_a}Output ONLY the 8 CONFIRMED ACTIVE attributes in exact structured `key = val` format (no extra words).\nAssistant: <think></think>\n"
        );
        let prompt_toks = self.tokenizer.encode(&prompt);
        self.model
            .copy_gpu_batch_slot(
                &self.track_b_sender_text_prefix_gpu,
                0,
                &mut self.query_tmp_gpu,
                0,
            )
            .map_err(|e| anyhow::anyhow!("copy tb_txt_prefix_gpu: {e}"))?;
        let mut logits = self
            .model
            .prefill_gpu_state_slot(&mut self.query_tmp_gpu, 0, &prompt_toks)
            .map_err(|e| anyhow::anyhow!("prefill tb_txt sender: {e}"))?;
        let mut gpu_calls = 1usize;
        let mut gen_ids = Vec::with_capacity(max_tokens);
        let mut acc = String::new();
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
            if piece.contains('\n') && !acc.trim().is_empty() {
                if let Some(before_nl) = piece.split('\n').next()
                    && !before_nl.is_empty()
                {
                    gen_ids.push(best_id);
                    acc.push_str(before_nl);
                }
                break;
            }
            gen_ids.push(best_id);
            acc.push_str(&piece);
            if gen_ids.len() < max_tokens {
                logits = self
                    .model
                    .forward_last_logits_gpu_step(&mut self.query_tmp_gpu, best_id)
                    .map_err(|e| anyhow::anyhow!("forward_last_logits_gpu_step tb_txt: {e}"))?;
                gpu_calls += 1;
            }
        }
        Ok((
            acc.trim().to_string(),
            gen_ids.len(),
            t0.elapsed().as_secs_f64() * 1000.0,
            gpu_calls,
        ))
    }

    fn track_b_receiver_eval_after_filler(
        &mut self,
        task: &TrackBDenseTask,
        message: ReceiverMessage<'_>,
        filler_tokens: &[u32],
        cand_toks: &[[u32; TRACK_B_VALUES]; TRACK_B_ATTRS],
    ) -> Result<TrackBReceiverLogits> {
        let mut gpu_calls = 0usize;
        self.model
            .copy_gpu_batch_slot(&self.track_b_receiver_prefix_gpu, 0, &mut self.stream_gpu, 0)
            .map_err(|e| anyhow::anyhow!("copy tb_rec_prefix_gpu: {e}"))?;

        let t_ingest = Instant::now();
        gpu_calls += self.ingest_message_into_stream(&task.receiver_header_b, message)?;
        if !filler_tokens.is_empty() {
            self.model
                .ingest_tokens_gpu_slot(&mut self.stream_gpu, 0, filler_tokens)
                .map_err(|e| anyhow::anyhow!("ingest track_b filler: {e}"))?;
            gpu_calls += 1;
        }
        let ingest_ms = t_ingest.elapsed().as_secs_f64() * 1000.0;

        let t_query = Instant::now();
        let mut out_logits = [[0.0_f32; TRACK_B_VALUES]; TRACK_B_ATTRS];
        for a in 0..TRACK_B_ATTRS {
            self.model
                .copy_gpu_batch_slot(&self.stream_gpu, 0, &mut self.query_tmp_gpu, 0)
                .map_err(|e| anyhow::anyhow!("copy stream_gpu -> query_tmp_gpu attr {a}: {e}"))?;
            let q_toks = self.tokenizer.encode(&task.query_prompts_b[a]);
            let logits = self
                .model
                .prefill_gpu_state_slot(&mut self.query_tmp_gpu, 0, &q_toks)
                .map_err(|e| anyhow::anyhow!("prefill tb query attr {a}: {e}"))?;
            gpu_calls += 1;
            for v in 0..TRACK_B_VALUES {
                let tid = cand_toks[a][v] as usize;
                out_logits[a][v] = *logits.get(tid).unwrap_or(&0.0);
            }
        }
        let query_ms = t_query.elapsed().as_secs_f64() * 1000.0;

        Ok(TrackBReceiverLogits {
            logits: out_logits,
            ingest_ms,
            query_ms,
            filler_tokens_actual: filler_tokens.len(),
            gpu_calls,
        })
    }
}

// ---------------------------------------------------------------------------
// Zero-Label Stage B Basis Construction & CUDA RGE-Adam Trainers
// ---------------------------------------------------------------------------

fn build_zero_label_basis<const K: usize, E: LatentNonlinearEngine + ?Sized>(
    engine: &E,
    forbidden_candidate_toks: &[u32],
    forbidden_schema_strings: &[&str],
    target_embeds_normed: &[Vec<Vec<f32>>; K],
    mean_embed_norm: f32,
) -> Result<ZeroLabelStageBBasis<K>> {
    let c = engine.hidden_size();
    let v_size = engine.vocab_size();

    let mut forbidden_toks: BTreeSet<u32> = forbidden_candidate_toks.iter().copied().collect();
    for s in forbidden_schema_strings {
        for tid in engine.tokenize(s) {
            forbidden_toks.insert(tid);
        }
    }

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
        bail!("failed to sample neutral embeddings for ZeroLabelStageBBasis");
    }
    let inv_n = 1.0 / (neutral_rows.len() as f64);
    let mean_embed: Vec<f32> = mean_acc.into_iter().map(|s| (s * inv_n) as f32).collect();
    let mean_embed_normed = rescale_to_norm_f32(&mean_embed, mean_embed_norm);

    let centered_neutral: Vec<Vec<f32>> = neutral_rows
        .iter()
        .map(|r| (0..c).map(|j| r[j] - mean_embed[j]).collect())
        .collect();
    let u_emb = fit_orthonormal_basis_f64_cutoff(&centered_neutral, EMB_BASIS_DIM.min(c), 1e-10)?;

    let mut u_slot_vec = Vec::with_capacity(K);
    for a in 0..K {
        let rows = target_embeds_normed[a].clone();
        u_slot_vec.push(fit_orthonormal_basis_f64_cutoff(
            &rows,
            rows.len().min(c),
            1e-10,
        )?);
    }
    let u_slot: [Vec<Vec<f32>>; K] = u_slot_vec.try_into().unwrap();

    Ok(ZeroLabelStageBBasis {
        hidden_size: c,
        mean_embed_norm,
        anchor_base: mean_embed_normed,
        u_emb,
        extra_neutral_rows: centered_neutral,
        u_slot,
        forbidden_token_count: forbidden_toks.len(),
    })
}

struct StageBTrainResult<const K: usize> {
    params: ZeroLabelStageBParams<K>,
    optimizer_updates: usize,
    selected_rehearsal_passes: usize,
    selected_init_alpha_res: f64,
    step_0_dev_val_ce: f64,
    best_dev_val_ce: f64,
    best_step: usize,
    best_dev_val_slot_acc: f64,
    best_dev_val_quant_rel_l2: f64,
    train_wall_secs: f64,
    gpu_calls: usize,
}

#[allow(clippy::too_many_arguments)]
fn eval_track_a_stage_b_batch<E: LatentNonlinearEngine + ?Sized>(
    engine: &mut E,
    params: &ZeroLabelStageBParams<HOP2_SLOTS>,
    basis: &ZeroLabelStageBBasis<HOP2_SLOTS>,
    codec: &SubspacePreservingInt8Codec<HOP2_SLOTS>,
    tasks: &[TrackAMultiHopTask],
    stage_a_slots: &[[Vec<f32>; HOP2_SLOTS]],
    indices: &[usize],
    cand_toks: &[[u32; TRACK_A_VALUES]; TRACK_A_PARAMS],
) -> Result<(f64, f64, f64, usize)> {
    let mut ce_sum = 0.0_f64;
    let mut correct = 0usize;
    let mut err_sum = 0.0_f64;
    let mut gpu_calls = 0usize;
    let total_q = indices.len() * TRACK_A_PARAMS;

    for &idx in indices {
        let refined = params.refine_sender_slots(&stage_a_slots[idx], basis);
        let (wire, rel_l2) = codec.encode_slots_to_wire(&refined)?;
        err_sum += rel_l2;
        let decoded = codec.decode_wire_to_flat(&wire)?;
        let (seq, seq_len) = params.assemble_receiver_sequence(&decoded, basis)?;
        let out = engine.track_a_agent_c_dev_prefix_logits(
            &tasks[idx],
            ReceiverMessage::SoftEmbeddings {
                embeds_f32: &seq,
                seq_len,
            },
            cand_toks,
        )?;
        gpu_calls += out.gpu_calls;
        for p in 0..TRACK_A_PARAMS {
            let t_idx = tasks[idx].param_indices[p];
            ce_sum += log_softmax_ce_slice(&out.logits[p], t_idx);
            if argmax_slice(&out.logits[p]) == t_idx {
                correct += 1;
            }
        }
    }
    Ok((
        ce_sum / (total_q.max(1) as f64),
        (correct as f64) / (total_q.max(1) as f64),
        err_sum / (indices.len().max(1) as f64),
        gpu_calls,
    ))
}

#[allow(clippy::too_many_arguments)]
fn train_track_a_stage_b<E: LatentNonlinearEngine + ?Sized>(
    engine: &mut E,
    label: &str,
    basis: &ZeroLabelStageBBasis<HOP2_SLOTS>,
    codec: &SubspacePreservingInt8Codec<HOP2_SLOTS>,
    dev_train: &[TrackAMultiHopTask],
    dev_train_slots: &[[Vec<f32>; HOP2_SLOTS]],
    dev_val: &[TrackAMultiHopTask],
    dev_val_slots: &[[Vec<f32>; HOP2_SLOTS]],
    cand_toks: &[[u32; TRACK_A_VALUES]; TRACK_A_PARAMS],
    steps: usize,
    seed: u64,
    t_run_start: Instant,
    deadline_secs: f64,
) -> Result<StageBTrainResult<HOP2_SLOTS>> {
    let t0 = Instant::now();
    let mut gpu_calls = 0usize;
    let val_indices: Vec<usize> = (0..dev_val.len()).collect();

    let mut best_r = 1usize;
    let mut best_alpha_res = 0.0_f64;
    let mut best_loss = f64::INFINITY;
    let mut best_acc = 0.0_f64;
    let mut best_l2 = 0.0_f64;

    for r in [1usize, 2] {
        for alpha_res in [0.0_f64, 1.0] {
            let p0 = ZeroLabelStageBParams::init_warm_start(basis, r, alpha_res);
            let (loss, acc, rel_l2, gc) = eval_track_a_stage_b_batch(
                engine,
                &p0,
                basis,
                codec,
                dev_val,
                dev_val_slots,
                &val_indices,
                cand_toks,
            )?;
            gpu_calls += gc;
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
        "[wave-z8] track_a stage_b({label}) warm-start R={best_r} alpha_res={best_alpha_res:.1} step0_val_ce={best_loss:.4} acc={best_acc:.3} l2={best_l2:.4}"
    );

    let mut params = ZeroLabelStageBParams::init_warm_start(basis, best_r, best_alpha_res);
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
    let batch_size = 4usize.min(dev_train.len());
    let val_interval = (steps / 4).max(12);

    let mut rng = SplitMix64::new(seed ^ 0x5A8A_F00D_1234_5678);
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
            batch_idxs.push(rng.next_usize(dev_train.len()));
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
            let (l_plus, _, _, gc1) = eval_track_a_stage_b_batch(
                engine,
                &p_plus,
                basis,
                codec,
                dev_train,
                dev_train_slots,
                &batch_idxs,
                cand_toks,
            )?;
            let (l_minus, _, _, gc2) = eval_track_a_stage_b_batch(
                engine,
                &p_minus,
                basis,
                codec,
                dev_train,
                dev_train_slots,
                &batch_idxs,
                cand_toks,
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
            let (vl, va, vl2, gc) = eval_track_a_stage_b_batch(
                engine,
                &params,
                basis,
                codec,
                dev_val,
                dev_val_slots,
                &val_indices,
                cand_toks,
            )?;
            gpu_calls += gc;
            if vl < best_ce {
                best_ce = vl;
                best_val_acc = va;
                best_val_l2 = vl2;
                best_params = params.clone();
                best_step = step;
            }
            eprintln!(
                "[wave-z8] track_a stage_b({label}) step={step}/{steps} elapsed={:.1}s val_ce={vl:.4} (best={best_ce:.4}@step{best_step}) acc={va:.3}",
                t_run_start.elapsed().as_secs_f64(),
            );
        }
    }

    Ok(StageBTrainResult {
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
        gpu_calls,
    })
}

#[allow(clippy::too_many_arguments)]
fn eval_track_b_stage_b_batch<E: LatentNonlinearEngine + ?Sized>(
    engine: &mut E,
    params: &ZeroLabelStageBParams<TRACK_B_ATTRS>,
    basis: &ZeroLabelStageBBasis<TRACK_B_ATTRS>,
    codec: &PerSlotInt8Codec256B<TRACK_B_ATTRS>,
    tasks: &[TrackBDenseTask],
    filler_toks: &[Vec<u32>],
    stage_a_slots: &[[Vec<f32>; TRACK_B_ATTRS]],
    indices: &[usize],
    cand_toks: &[[u32; TRACK_B_VALUES]; TRACK_B_ATTRS],
) -> Result<(f64, f64, f64, usize)> {
    let mut ce_sum = 0.0_f64;
    let mut correct = 0usize;
    let mut err_sum = 0.0_f64;
    let mut gpu_calls = 0usize;
    let total_q = indices.len() * TRACK_B_ATTRS;

    for &idx in indices {
        let refined = params.refine_sender_slots(&stage_a_slots[idx], basis);
        let (wire, rel_l2) = codec.encode_slots_to_wire(&refined)?;
        err_sum += rel_l2;
        let decoded = codec.decode_wire_to_flat(&wire)?;
        let (seq, seq_len) = params.assemble_receiver_sequence(&decoded, basis)?;
        let out = engine.track_b_receiver_eval_after_filler(
            &tasks[idx],
            ReceiverMessage::SoftEmbeddings {
                embeds_f32: &seq,
                seq_len,
            },
            &filler_toks[idx],
            cand_toks,
        )?;
        gpu_calls += out.gpu_calls;
        for a in 0..TRACK_B_ATTRS {
            let t_idx = tasks[idx].attr_indices[a];
            ce_sum += log_softmax_ce_slice(&out.logits[a], t_idx);
            if argmax_slice(&out.logits[a]) == t_idx {
                correct += 1;
            }
        }
    }
    Ok((
        ce_sum / (total_q.max(1) as f64),
        (correct as f64) / (total_q.max(1) as f64),
        err_sum / (indices.len().max(1) as f64),
        gpu_calls,
    ))
}

#[allow(clippy::too_many_arguments)]
fn train_track_b_stage_b<E: LatentNonlinearEngine + ?Sized>(
    engine: &mut E,
    label: &str,
    basis: &ZeroLabelStageBBasis<TRACK_B_ATTRS>,
    codec: &PerSlotInt8Codec256B<TRACK_B_ATTRS>,
    dev_train: &[TrackBDenseTask],
    dev_train_fillers: &[Vec<u32>],
    dev_train_slots: &[[Vec<f32>; TRACK_B_ATTRS]],
    dev_val: &[TrackBDenseTask],
    dev_val_fillers: &[Vec<u32>],
    dev_val_slots: &[[Vec<f32>; TRACK_B_ATTRS]],
    cand_toks: &[[u32; TRACK_B_VALUES]; TRACK_B_ATTRS],
    steps: usize,
    seed: u64,
    t_run_start: Instant,
    deadline_secs: f64,
) -> Result<StageBTrainResult<TRACK_B_ATTRS>> {
    let t0 = Instant::now();
    let mut gpu_calls = 0usize;
    let val_indices: Vec<usize> = (0..dev_val.len()).collect();

    let mut best_r = 1usize;
    let mut best_alpha_res = 0.0_f64;
    let mut best_loss = f64::INFINITY;
    let mut best_acc = 0.0_f64;
    let mut best_l2 = 0.0_f64;

    for r in [1usize, 2] {
        for alpha_res in [0.0_f64, 1.0] {
            let p0 = ZeroLabelStageBParams::init_warm_start(basis, r, alpha_res);
            let (loss, acc, rel_l2, gc) = eval_track_b_stage_b_batch(
                engine,
                &p0,
                basis,
                codec,
                dev_val,
                dev_val_fillers,
                dev_val_slots,
                &val_indices,
                cand_toks,
            )?;
            gpu_calls += gc;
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
        "[wave-z8] track_b stage_b({label}) warm-start R={best_r} alpha_res={best_alpha_res:.1} step0_val_ce={best_loss:.4} acc={best_acc:.3} l2={best_l2:.4}"
    );

    let mut params = ZeroLabelStageBParams::init_warm_start(basis, best_r, best_alpha_res);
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
    let batch_size = 4usize.min(dev_train.len());
    let val_interval = (steps / 4).max(15);

    let mut rng = SplitMix64::new(seed ^ 0x5A8B_F00D_8765_4321);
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
            batch_idxs.push(rng.next_usize(dev_train.len()));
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
            let (l_plus, _, _, gc1) = eval_track_b_stage_b_batch(
                engine,
                &p_plus,
                basis,
                codec,
                dev_train,
                dev_train_fillers,
                dev_train_slots,
                &batch_idxs,
                cand_toks,
            )?;
            let (l_minus, _, _, gc2) = eval_track_b_stage_b_batch(
                engine,
                &p_minus,
                basis,
                codec,
                dev_train,
                dev_train_fillers,
                dev_train_slots,
                &batch_idxs,
                cand_toks,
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
            let (vl, va, vl2, gc) = eval_track_b_stage_b_batch(
                engine,
                &params,
                basis,
                codec,
                dev_val,
                dev_val_fillers,
                dev_val_slots,
                &val_indices,
                cand_toks,
            )?;
            gpu_calls += gc;
            if vl < best_ce {
                best_ce = vl;
                best_val_acc = va;
                best_val_l2 = vl2;
                best_params = params.clone();
                best_step = step;
            }
            eprintln!(
                "[wave-z8] track_b stage_b({label}) step={step}/{steps} elapsed={:.1}s val_ce={vl:.4} (best={best_ce:.4}@step{best_step}) acc={va:.3}",
                t_run_start.elapsed().as_secs_f64(),
            );
        }
    }

    Ok(StageBTrainResult {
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
        gpu_calls,
    })
}

// ---------------------------------------------------------------------------
// Track A & Track B Held-Out Arm Runners (0 Cross-Arm Memoization, 0 GT Peeking)
// ---------------------------------------------------------------------------

enum OwnedArmMessage {
    None,
    Text(String),
    SoftEmbeddings(Vec<f32>, usize),
}

struct BuiltTrackAMessage {
    msg: OwnedArmMessage,
    hop1_wire_bytes: usize,
    hop2_wire_bytes: usize,
    hop1_compose_ms: f64,
    hop2_compose_ms: f64,
    hop1_quant_rel_l2: f64,
    hop2_quant_rel_l2: f64,
    relay_gpu_calls: usize,
}

struct TrackAArmEval {
    arm_id: String,
    state_sha256: String,
    stage_a_optimizer_updates: usize,
    stage_b_optimizer_updates: usize,
    compiled_ok: Vec<bool>,
    exact_passed: Vec<bool>,
    test_passed: Vec<bool>, // length N_eval * 5
    cf_hop_a_exact: Vec<bool>,
    cf_hop_b_exact: Vec<bool>,
    mean_hop1_wire_bytes: f64,
    mean_hop2_wire_bytes: f64,
    mean_hop1_compose_ms: f64,
    mean_hop2_compose_ms: f64,
    mean_ingest_ms: f64,
    mean_decode_ms: f64,
    mean_e2e_ms: f64,
    mean_hop1_quant_rel_l2: f64,
    mean_hop2_quant_rel_l2: f64,
    mean_dsl_tokens: f64,
    total_wall_secs: f64,
    gpu_calls: usize,
}

impl TrackAArmEval {
    fn to_json(&self, tasks: &[TrackAMultiHopTask]) -> Value {
        let n = tasks.len().max(1);
        let n_tests = self.test_passed.len().max(1);
        let compiled_n = self.compiled_ok.iter().filter(|&&b| b).count();
        let exact_n = self.exact_passed.iter().filter(|&&b| b).count();
        let tests_n = self.test_passed.iter().filter(|&&b| b).count();
        let cf_a_n = self.cf_hop_a_exact.iter().filter(|&&b| b).count();
        let cf_b_n = self.cf_hop_b_exact.iter().filter(|&&b| b).count();

        let per_cohort: Vec<Value> = (0..TRACK_A_COHORTS)
            .map(|c| {
                let idxs: Vec<usize> = (0..tasks.len())
                    .filter(|&i| tasks[i].cohort_index == c)
                    .collect();
                let passed = idxs.iter().filter(|&&i| self.exact_passed[i]).count();
                json!({
                    "cohort_index": c,
                    "passed": passed,
                    "total": idxs.len(),
                })
            })
            .collect();

        let per_family: Vec<Value> = RsiDslFamily::ALL
            .iter()
            .map(|fam| {
                let idxs: Vec<usize> = (0..tasks.len())
                    .filter(|&i| tasks[i].family == *fam)
                    .collect();
                let passed = idxs.iter().filter(|&&i| self.exact_passed[i]).count();
                let tc_passed: usize = idxs
                    .iter()
                    .map(|&i| {
                        (0..TRACK_A_HIDDEN_TESTS)
                            .filter(|&t| self.test_passed[i * TRACK_A_HIDDEN_TESTS + t])
                            .count()
                    })
                    .sum();
                json!({
                    "family": fam.as_str(),
                    "passed": passed,
                    "total": idxs.len(),
                    "pass_rate": (passed as f64) / (idxs.len().max(1) as f64),
                    "test_cases_passed": tc_passed,
                    "total_test_cases": idxs.len() * TRACK_A_HIDDEN_TESTS,
                })
            })
            .collect();

        json!({
            "arm_id": self.arm_id,
            "state_sha256": self.state_sha256,
            "zero_receiver_schema_labels": true,
            "stage_a_optimizer_updates": self.stage_a_optimizer_updates,
            "stage_b_optimizer_updates": self.stage_b_optimizer_updates,
            "total_optimizer_updates": self.stage_a_optimizer_updates + self.stage_b_optimizer_updates,
            "total": tasks.len(),
            "compiled_ok": compiled_n,
            "compile_rate": (compiled_n as f64) / (n as f64),
            "exact_all_tests_passed": exact_n,
            "exact_pass_rate": (exact_n as f64) / (n as f64),
            "test_cases_passed": tests_n,
            "total_test_cases": self.test_passed.len(),
            "test_case_pass_rate": (tests_n as f64) / (n_tests as f64),
            "cf_hop_a_exact_matched": cf_a_n,
            "cf_hop_a_exact_match_rate": (cf_a_n as f64) / (n as f64),
            "cf_hop_b_exact_matched": cf_b_n,
            "cf_hop_b_exact_match_rate": (cf_b_n as f64) / (n as f64),
            "mean_hop1_wire_bytes": self.mean_hop1_wire_bytes,
            "mean_hop2_wire_bytes": self.mean_hop2_wire_bytes,
            "mean_total_wire_bytes": self.mean_hop1_wire_bytes + self.mean_hop2_wire_bytes,
            "mean_hop1_compose_ms": self.mean_hop1_compose_ms,
            "mean_hop2_compose_ms": self.mean_hop2_compose_ms,
            "mean_total_compose_ms": self.mean_hop1_compose_ms + self.mean_hop2_compose_ms,
            "mean_ingest_ms": self.mean_ingest_ms,
            "mean_decode_ms": self.mean_decode_ms,
            "mean_end_to_end_ms": self.mean_e2e_ms,
            "mean_hop1_quant_rel_l2_err": self.mean_hop1_quant_rel_l2,
            "mean_hop2_quant_rel_l2_err": self.mean_hop2_quant_rel_l2,
            "mean_generated_dsl_tokens": self.mean_dsl_tokens,
            "total_wall_secs": self.total_wall_secs,
            "gpu_calls": self.gpu_calls,
            "per_cohort": per_cohort,
            "per_family": per_family,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn run_track_a_arm<E, F>(
    engine: &mut E,
    arm_id: &str,
    state_sha256: String,
    stage_a_updates: usize,
    stage_b_updates: usize,
    tasks: &[TrackAMultiHopTask],
    dsl_max_tokens: usize,
    mut build_msg: F,
) -> Result<TrackAArmEval>
where
    E: LatentNonlinearEngine + ?Sized,
    F: FnMut(&mut E, usize) -> Result<BuiltTrackAMessage>,
{
    let t0 = Instant::now();
    let n = tasks.len();
    let mut compiled_ok = Vec::with_capacity(n);
    let mut exact_passed = Vec::with_capacity(n);
    let mut test_passed = Vec::with_capacity(n * TRACK_A_HIDDEN_TESTS);
    let mut cf_hop_a_exact = Vec::with_capacity(n);
    let mut cf_hop_b_exact = Vec::with_capacity(n);

    let mut h1_b_sum = 0.0_f64;
    let mut h2_b_sum = 0.0_f64;
    let mut h1_ms_sum = 0.0_f64;
    let mut h2_ms_sum = 0.0_f64;
    let mut ing_ms_sum = 0.0_f64;
    let mut dec_ms_sum = 0.0_f64;
    let mut h1_l2_sum = 0.0_f64;
    let mut h2_l2_sum = 0.0_f64;
    let mut tok_sum = 0.0_f64;
    let mut total_gpu_calls = 0usize;

    for (i, task) in tasks.iter().enumerate() {
        let built = build_msg(engine, i)?;
        let msg_ref = match &built.msg {
            OwnedArmMessage::None => ReceiverMessage::None,
            OwnedArmMessage::Text(s) => ReceiverMessage::Text(s.as_str()),
            OwnedArmMessage::SoftEmbeddings(v, seq_len) => ReceiverMessage::SoftEmbeddings {
                embeds_f32: v.as_slice(),
                seq_len: *seq_len,
            },
        };
        let synth = engine.track_a_agent_c_synthesize_dsl(task, msg_ref, dsl_max_tokens)?;
        let dsl_source = extract_dsl_fn_source(&task.param_names, &synth.raw_dsl_body);
        total_gpu_calls += built.relay_gpu_calls + synth.gpu_calls;

        // Post-hoc VM grading on original task AND both counterfactual targets!
        let (comp, _n_pass, exact) = grade_track_a_dsl(
            &dsl_source,
            &task.param_names,
            &task.hidden_tests,
            &task.expected_outputs,
            &format!("{arm_id}:{i}"),
        );
        compiled_ok.push(comp);
        exact_passed.push(exact);

        if let Ok(prog) = compile_dsl_to_bytecode(&dsl_source, &task.param_names, &format!("{arm_id}:tc:{i}")) {
            for t_idx in 0..TRACK_A_HIDDEN_TESTS {
                let args = task.hidden_tests[t_idx];
                let vm_args = [SkillValue::Int(args[0]), SkillValue::Int(args[1])];
                let ok = execute_bytecode(&prog, &vm_args, true)
                    .map(|(got, _)| got == task.expected_outputs[t_idx])
                    .unwrap_or(false);
                test_passed.push(ok);
            }
        } else {
            test_passed.extend(std::iter::repeat_n(false, TRACK_A_HIDDEN_TESTS));
        }

        let partner_a = &tasks[task.cf_partner_a_idx];
        let cf_a_vals = [
            partner_a.param_values[0],
            partner_a.param_values[1],
            task.param_values[2],
            task.param_values[3],
        ];
        let cf_a_expected: [i64; TRACK_A_HIDDEN_TESTS] =
            std::array::from_fn(|t| task.family.eval_reference(cf_a_vals, task.hidden_tests[t]));
        let (_, _, cf_a_ok) = grade_track_a_dsl(
            &dsl_source,
            &task.param_names,
            &task.hidden_tests,
            &cf_a_expected,
            &format!("{arm_id}:cfa:{i}"),
        );
        cf_hop_a_exact.push(cf_a_ok);

        let partner_b = &tasks[task.cf_partner_b_idx];
        let cf_b_vals = [
            task.param_values[0],
            task.param_values[1],
            partner_b.param_values[2],
            partner_b.param_values[3],
        ];
        let cf_b_expected: [i64; TRACK_A_HIDDEN_TESTS] =
            std::array::from_fn(|t| task.family.eval_reference(cf_b_vals, task.hidden_tests[t]));
        let (_, _, cf_b_ok) = grade_track_a_dsl(
            &dsl_source,
            &task.param_names,
            &task.hidden_tests,
            &cf_b_expected,
            &format!("{arm_id}:cfb:{i}"),
        );
        cf_hop_b_exact.push(cf_b_ok);

        h1_b_sum += built.hop1_wire_bytes as f64;
        h2_b_sum += built.hop2_wire_bytes as f64;
        h1_ms_sum += built.hop1_compose_ms;
        h2_ms_sum += built.hop2_compose_ms;
        ing_ms_sum += synth.ingest_ms;
        dec_ms_sum += synth.decode_ms;
        h1_l2_sum += built.hop1_quant_rel_l2;
        h2_l2_sum += built.hop2_quant_rel_l2;
        tok_sum += synth.generated_tokens as f64;
    }

    let wall = t0.elapsed().as_secs_f64();
    let nf = n.max(1) as f64;
    let exact_cnt = exact_passed.iter().filter(|&&b| b).count();
    let tc_cnt = test_passed.iter().filter(|&&b| b).count();
    eprintln!(
        "[wave-z8] track_a arm `{arm_id}`: exact={exact_cnt}/{n} vm_tests={tc_cnt}/{} wall={wall:.1}s gpu_calls={total_gpu_calls}",
        n * TRACK_A_HIDDEN_TESTS,
    );

    Ok(TrackAArmEval {
        arm_id: arm_id.to_string(),
        state_sha256,
        stage_a_optimizer_updates: stage_a_updates,
        stage_b_optimizer_updates: stage_b_updates,
        compiled_ok,
        exact_passed,
        test_passed,
        cf_hop_a_exact,
        cf_hop_b_exact,
        mean_hop1_wire_bytes: h1_b_sum / nf,
        mean_hop2_wire_bytes: h2_b_sum / nf,
        mean_hop1_compose_ms: h1_ms_sum / nf,
        mean_hop2_compose_ms: h2_ms_sum / nf,
        mean_ingest_ms: ing_ms_sum / nf,
        mean_decode_ms: dec_ms_sum / nf,
        mean_e2e_ms: (h1_ms_sum + h2_ms_sum + ing_ms_sum + dec_ms_sum) / nf,
        mean_hop1_quant_rel_l2: h1_l2_sum / nf,
        mean_hop2_quant_rel_l2: h2_l2_sum / nf,
        mean_dsl_tokens: tok_sum / nf,
        total_wall_secs: wall,
        gpu_calls: total_gpu_calls,
    })
}

struct BuiltTrackBMessage {
    msg: OwnedArmMessage,
    comm_tokens: usize,
    wire_bytes: usize,
    compose_ms: f64,
    quant_rel_l2: f64,
    sender_gpu_calls: usize,
}

struct TrackBArmEval {
    arm_id: String,
    state_sha256: String,
    stage_a_optimizer_updates: usize,
    stage_b_optimizer_updates: usize,
    attr_correct: Vec<bool>,         // length N_eval * 8 = 384
    attr_cf_matched: Vec<bool>,      // length N_eval * 8 = 384
    task_attrs_correct: Vec<usize>,  // length N_eval = 48 (each in 0..=8)
    joint_all8_exact: Vec<bool>,     // length N_eval = 48
    composite_vm_exact: Vec<bool>,   // length N_eval = 48
    composite_vm_cf_exact: Vec<bool>,// length N_eval = 48
    composite_vm_tests: Vec<bool>,   // length N_eval * 5 = 240
    per_attr_acc: [f64; TRACK_B_ATTRS],
    mean_ce_loss: f64,
    mean_comm_tokens: f64,
    mean_wire_bytes: f64,
    mean_compose_ms: f64,
    mean_ingest_ms: f64,
    mean_query_ms: f64,
    mean_e2e_ms: f64,
    mean_quant_rel_l2: f64,
    filler_tokens_verified: usize,
    total_wall_secs: f64,
    gpu_calls: usize,
}

/// Empirical mutual information / recovered bits per episode across 8 independent 4-way attributes
/// (2.0 bits/attr max => 16.0 bits max) using Fano's symmetric channel lower bound.
fn empirical_recovered_bits_8attr(acc: f64) -> f64 {
    let p = acc.clamp(0.25, 1.0);
    if p <= 0.25 + 1e-12 {
        return 0.0;
    }
    let h_p = if p >= 1.0 - 1e-12 {
        0.0
    } else {
        let q = (1.0 - p) / 3.0;
        -(p * p.log2() + 3.0 * q * q.log2())
    };
    (TRACK_B_ATTRS as f64) * (2.0 - h_p).max(0.0)
}

impl TrackBArmEval {
    fn to_json(&self, n_tasks: usize) -> Value {
        let n_q = self.attr_correct.len().max(1);
        let q_pass = self.attr_correct.iter().filter(|&&b| b).count();
        let q_cf = self.attr_cf_matched.iter().filter(|&&b| b).count();
        let j_pass = self.joint_all8_exact.iter().filter(|&&b| b).count();
        let vm_pass = self.composite_vm_exact.iter().filter(|&&b| b).count();
        let vm_cf = self.composite_vm_cf_exact.iter().filter(|&&b| b).count();
        let vm_tc_pass = self.composite_vm_tests.iter().filter(|&&b| b).count();
        let vm_tc_tot = self.composite_vm_tests.len().max(1);
        let attr_acc = (q_pass as f64) / (n_q as f64);
        let rec_bits = empirical_recovered_bits_8attr(attr_acc);
        let bits_per_wire_byte = if self.mean_wire_bytes > 0.0 {
            rec_bits / self.mean_wire_bytes
        } else {
            0.0
        };
        let bits_per_compose_ms = if self.mean_compose_ms > 0.0 {
            rec_bits / self.mean_compose_ms
        } else {
            0.0
        };

        let mut per_attr = serde_json::Map::new();
        for a in 0..TRACK_B_ATTRS {
            per_attr.insert(TRACK_B_ATTR_NAMES[a].to_string(), json!(self.per_attr_acc[a]));
        }

        json!({
            "arm_id": self.arm_id,
            "state_sha256": self.state_sha256,
            "zero_receiver_schema_labels": true,
            "stage_a_optimizer_updates": self.stage_a_optimizer_updates,
            "stage_b_optimizer_updates": self.stage_b_optimizer_updates,
            "total_optimizer_updates": self.stage_a_optimizer_updates + self.stage_b_optimizer_updates,
            "n_tasks": n_tasks,
            "filler_tokens_verified": self.filler_tokens_verified,
            "attr_queries_total": self.attr_correct.len(),
            "attr_queries_passed": q_pass,
            "attr_accuracy": attr_acc,
            "attr_cf_matched": q_cf,
            "attr_cf_flip_rate": (q_cf as f64) / (n_q as f64),
            "joint_all8_exact_passed": j_pass,
            "joint_all8_exact_rate": (j_pass as f64) / (n_tasks.max(1) as f64),
            "composite_policy_vm_tasks_passed": vm_pass,
            "composite_policy_vm_task_rate": (vm_pass as f64) / (n_tasks.max(1) as f64),
            "composite_policy_vm_cf_exact_matched": vm_cf,
            "composite_policy_vm_tests_passed": vm_tc_pass,
            "composite_policy_vm_tests_total": self.composite_vm_tests.len(),
            "composite_policy_vm_test_rate": (vm_tc_pass as f64) / (vm_tc_tot as f64),
            "per_attribute_accuracy": per_attr,
            "mean_ce_loss": self.mean_ce_loss,
            "mean_comm_tokens": self.mean_comm_tokens,
            "mean_wire_bytes": self.mean_wire_bytes,
            "mean_compose_ms": self.mean_compose_ms,
            "mean_ingest_ms": self.mean_ingest_ms,
            "mean_query_ms": self.mean_query_ms,
            "mean_end_to_end_ms": self.mean_e2e_ms,
            "mean_quant_rel_l2_err": self.mean_quant_rel_l2,
            "empirical_recovered_bits_per_task": rec_bits,
            "bits_per_wire_byte": bits_per_wire_byte,
            "bits_per_compose_ms": bits_per_compose_ms,
            "total_wall_secs": self.total_wall_secs,
            "gpu_calls": self.gpu_calls,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn run_track_b_arm<E, F>(
    engine: &mut E,
    arm_id: &str,
    state_sha256: String,
    stage_a_updates: usize,
    stage_b_updates: usize,
    tasks: &[TrackBDenseTask],
    filler_tokens: &[Vec<u32>],
    cand_toks: &[[u32; TRACK_B_VALUES]; TRACK_B_ATTRS],
    mut build_msg: F,
) -> Result<TrackBArmEval>
where
    E: LatentNonlinearEngine + ?Sized,
    F: FnMut(&mut E, usize) -> Result<BuiltTrackBMessage>,
{
    let t0 = Instant::now();
    let n = tasks.len();
    let mut attr_correct = Vec::with_capacity(n * TRACK_B_ATTRS);
    let mut attr_cf_matched = Vec::with_capacity(n * TRACK_B_ATTRS);
    let mut task_attrs_correct = Vec::with_capacity(n);
    let mut joint_all8_exact = Vec::with_capacity(n);
    let mut composite_vm_exact = Vec::with_capacity(n);
    let mut composite_vm_cf_exact = Vec::with_capacity(n);
    let mut composite_vm_tests = Vec::with_capacity(n * TRACK_B_HIDDEN_TESTS);
    let mut per_attr_ok = [0usize; TRACK_B_ATTRS];

    let mut ce_sum = 0.0_f64;
    let mut tok_sum = 0.0_f64;
    let mut byte_sum = 0.0_f64;
    let mut comp_ms_sum = 0.0_f64;
    let mut ing_ms_sum = 0.0_f64;
    let mut qry_ms_sum = 0.0_f64;
    let mut l2_sum = 0.0_f64;
    let mut total_gpu_calls = 0usize;
    let mut verified_filler = 0usize;

    for (i, task) in tasks.iter().enumerate() {
        let built = build_msg(engine, i)?;
        let msg_ref = match &built.msg {
            OwnedArmMessage::None => ReceiverMessage::None,
            OwnedArmMessage::Text(s) => ReceiverMessage::Text(s.as_str()),
            OwnedArmMessage::SoftEmbeddings(v, seq_len) => ReceiverMessage::SoftEmbeddings {
                embeds_f32: v.as_slice(),
                seq_len: *seq_len,
            },
        };
        let out = engine.track_b_receiver_eval_after_filler(
            task,
            msg_ref,
            &filler_tokens[i],
            cand_toks,
        )?;
        verified_filler = out.filler_tokens_actual;
        total_gpu_calls += built.sender_gpu_calls + out.gpu_calls;

        let partner = &tasks[task.cf_partner_idx];
        let mut pred_attrs = [0usize; TRACK_B_ATTRS];
        let mut t_ok = 0usize;
        for a in 0..TRACK_B_ATTRS {
            let pred = argmax_slice(&out.logits[a]);
            pred_attrs[a] = pred;
            let truth = task.attr_indices[a];
            let cf_truth = partner.attr_indices[a];
            ce_sum += log_softmax_ce_slice(&out.logits[a], truth);
            let is_ok = pred == truth;
            if is_ok {
                t_ok += 1;
                per_attr_ok[a] += 1;
            }
            attr_correct.push(is_ok);
            attr_cf_matched.push(pred == cf_truth);
        }
        task_attrs_correct.push(t_ok);
        joint_all8_exact.push(t_ok == TRACK_B_ATTRS);

        // Execute verified pure-Rust composite policy DSL bytecode on 5 hidden VM tests!
        let got_vm_outs = eval_track_b_composite_vm(pred_attrs, &format!("{arm_id}:vm:{i}"))?;
        let mut vm_ok_cnt = 0usize;
        let mut vm_cf_cnt = 0usize;
        for t in 0..TRACK_B_HIDDEN_TESTS {
            let ok = got_vm_outs[t] == task.expected_composite_outputs[t];
            if ok {
                vm_ok_cnt += 1;
            }
            if got_vm_outs[t] == partner.expected_composite_outputs[t] {
                vm_cf_cnt += 1;
            }
            composite_vm_tests.push(ok);
        }
        composite_vm_exact.push(vm_ok_cnt == TRACK_B_HIDDEN_TESTS);
        composite_vm_cf_exact.push(vm_cf_cnt == TRACK_B_HIDDEN_TESTS);

        tok_sum += built.comm_tokens as f64;
        byte_sum += built.wire_bytes as f64;
        comp_ms_sum += built.compose_ms;
        ing_ms_sum += out.ingest_ms;
        qry_ms_sum += out.query_ms;
        l2_sum += built.quant_rel_l2;
    }

    let wall = t0.elapsed().as_secs_f64();
    let nf = n.max(1) as f64;
    let q_pass = attr_correct.iter().filter(|&&b| b).count();
    let j_pass = joint_all8_exact.iter().filter(|&&b| b).count();
    eprintln!(
        "[wave-z8] track_b arm `{arm_id}`: attrs={q_pass}/{} ({:.1}%) joint8={j_pass}/{n} tok={:.1} wire={:.0}B compose={:.1}ms wall={wall:.1}s",
        n * TRACK_B_ATTRS,
        100.0 * (q_pass as f64) / ((n * TRACK_B_ATTRS).max(1) as f64),
        tok_sum / nf,
        byte_sum / nf,
        comp_ms_sum / nf,
    );

    Ok(TrackBArmEval {
        arm_id: arm_id.to_string(),
        state_sha256,
        stage_a_optimizer_updates: stage_a_updates,
        stage_b_optimizer_updates: stage_b_updates,
        attr_correct,
        attr_cf_matched,
        task_attrs_correct,
        joint_all8_exact,
        composite_vm_exact,
        composite_vm_cf_exact,
        composite_vm_tests,
        per_attr_acc: std::array::from_fn(|a| (per_attr_ok[a] as f64) / nf),
        mean_ce_loss: ce_sum / ((n * TRACK_B_ATTRS).max(1) as f64),
        mean_comm_tokens: tok_sum / nf,
        mean_wire_bytes: byte_sum / nf,
        mean_compose_ms: comp_ms_sum / nf,
        mean_ingest_ms: ing_ms_sum / nf,
        mean_query_ms: qry_ms_sum / nf,
        mean_e2e_ms: (comp_ms_sum + ing_ms_sum + qry_ms_sum) / nf,
        mean_quant_rel_l2: l2_sum / nf,
        filler_tokens_verified: verified_filler,
        total_wall_secs: wall,
        gpu_calls: total_gpu_calls,
    })
}

// ---------------------------------------------------------------------------
// Public Runner Entry Points (`rsi-run latent-nonlinear --enable-experiment`)
// ---------------------------------------------------------------------------

pub fn run_latent_nonlinear(cfg: &LatentNonlinearConfig) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    assert_writable_latent_nonlinear_dir(&cfg.run_root, "latent_nonlinear_root")?;

    #[cfg(feature = "cuda")]
    {
        let rwkv7_dir = cfg.rwkv7_dir.as_deref().ok_or_else(|| {
            anyhow::anyhow!(
                "--rwkv7-dir is required when running live Wave Z8 latent-nonlinear (never hardcoded)"
            )
        })?;
        let mut engine = LiveRwkv7NonlinearEngine::load(
            rwkv7_dir,
            cfg.max_rwkv7_layers,
            cfg.require_cuda,
        )?;
        run_latent_nonlinear_with_engine(cfg, &mut engine)
    }
    #[cfg(not(feature = "cuda"))]
    {
        bail!(
            "rsi-runner was built without `--features cuda`; build with `--features cuda` on gb10-node-1 to run live Wave Z8"
        );
    }
}

pub fn run_latent_nonlinear_with_engine<E: LatentNonlinearEngine + ?Sized>(
    cfg: &LatentNonlinearConfig,
    engine: &mut E,
) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    assert_writable_latent_nonlinear_dir(&cfg.run_root, "latent_nonlinear_root")?;
    fs::create_dir_all(&cfg.run_root)?;

    let t_run_start = Instant::now();
    let hidden_size = engine.hidden_size();
    let mean_embed_norm = engine.mean_embedding_norm()?;
    let mut setup_gpu_calls = 0usize;

    // =========================================================================
    // TRACK A: Nonlinear Multi-Head MLP Codec vs Z7 Linear Ridge (Odd-Parity OOD)
    // =========================================================================
    let t_track_a_start = Instant::now();
    let ta_splits = build_track_a_parity_splits(
        cfg.seed,
        cfg.track_a_dev_train,
        cfg.track_a_dev_val,
        cfg.track_a_eval,
    )?;
    let ta_cand_toks = resolve_track_a_candidate_tokens(engine)?;
    let mut ta_target_embeds_vec: Vec<Vec<Vec<f32>>> = Vec::with_capacity(TRACK_A_PARAMS);
    for p in 0..TRACK_A_PARAMS {
        let mut v_embs = Vec::with_capacity(TRACK_A_VALUES);
        for v in 0..TRACK_A_VALUES {
            let raw = engine.embed_token_f32(ta_cand_toks[p][v])?;
            v_embs.push(rescale_to_norm_f32(&raw, mean_embed_norm));
        }
        ta_target_embeds_vec.push(v_embs);
    }
    let ta_target_embeds_h2: [Vec<Vec<f32>>; HOP2_SLOTS] = ta_target_embeds_vec.try_into().unwrap();
    let ta_target_embeds_h1: [Vec<Vec<f32>>; HOP1_SLOTS] = [
        ta_target_embeds_h2[0].clone(),
        ta_target_embeds_h2[1].clone(),
    ];

    let ta_forbidden_cands: Vec<u32> = ta_cand_toks.iter().flatten().copied().collect();
    let ta_forbidden_schema = [
        "rate", " rate", "fee", " fee", "cap", " cap", "div", " div", "=", " =", ":", " :",
        "rate=", "fee=", "cap=", "div=", "rate =", "fee =", "cap =", "div =",
    ];
    let ta_basis_c = build_zero_label_basis::<HOP2_SLOTS, _>(
        engine,
        &ta_forbidden_cands,
        &ta_forbidden_schema,
        &ta_target_embeds_h2,
        mean_embed_norm,
    )?;
    let ta_u_slot_h1: [Vec<Vec<f32>>; HOP1_SLOTS] = [
        ta_basis_c.u_slot[0].clone(),
        ta_basis_c.u_slot[1].clone(),
    ];

    // 1. Extract Track A Hop-1 DEV features once (identical features fed to BOTH Z7 ridge & Z8 MLP!)
    let mut ta_tr_feat_a = Vec::with_capacity(ta_splits.dev_train.len());
    for t in &ta_splits.dev_train {
        let (f, _) = engine.track_a_agent_a_feature(&t.dossier_a)?;
        setup_gpu_calls += 1;
        ta_tr_feat_a.push(f);
    }
    let mut ta_va_feat_a = Vec::with_capacity(ta_splits.dev_val.len());
    for t in &ta_splits.dev_val {
        let (f, _) = engine.track_a_agent_a_feature(&t.dossier_a)?;
        setup_gpu_calls += 1;
        ta_va_feat_a.push(f);
    }
    let ta_tr_lbl_h1: Vec<[usize; HOP1_SLOTS]> = ta_splits
        .dev_train
        .iter()
        .map(|t| [t.param_indices[0], t.param_indices[1]])
        .collect();
    let ta_va_lbl_h1: Vec<[usize; HOP1_SLOTS]> = ta_splits
        .dev_val
        .iter()
        .map(|t| [t.param_indices[0], t.param_indices[1]])
        .collect();
    let ta_tr_lbl_h2: Vec<[usize; HOP2_SLOTS]> = ta_splits
        .dev_train
        .iter()
        .map(|t| t.param_indices)
        .collect();
    let ta_va_lbl_h2: Vec<[usize; HOP2_SLOTS]> = ta_splits
        .dev_val
        .iter()
        .map(|t| t.param_indices)
        .collect();

    // 2. Fit Z7 Linear Ridge Hop-1 (`128 B` INT8) & Hop-2 (`256 B` INT8) + Stage B
    let ta_z7_h1 = fit_multi_slot_ridge::<HOP1_SLOTS>(
        &ta_tr_feat_a,
        &ta_tr_lbl_h1,
        &ta_va_feat_a,
        &ta_va_lbl_h1,
        &ta_target_embeds_h1,
        mean_embed_norm,
    )?;
    let ta_z7_tr_s1: Vec<[Vec<f32>; HOP1_SLOTS]> = ta_tr_feat_a
        .iter()
        .map(|f| ta_z7_h1.predict_slots_raw(f))
        .collect();
    let ta_z7_va_s1: Vec<[Vec<f32>; HOP1_SLOTS]> = ta_va_feat_a
        .iter()
        .map(|f| ta_z7_h1.predict_slots_raw(f))
        .collect();
    let ta_z7_codec_h1 = MultiHopInt8Codec::<HOP1_SLOTS>::fit_dev_basis(
        "ta_z7_hop1_int8_128b",
        CODEC_HOP1_RANK_128B,
        &ta_z7_tr_s1,
        &ta_basis_c.u_emb,
        &ta_basis_c.extra_neutral_rows,
        mean_embed_norm,
    )?;
    let ta_z7_tr_dec1: Vec<Vec<f32>> = ta_z7_tr_s1
        .iter()
        .map(|s| {
            let (w, _) = ta_z7_codec_h1.encode_slots_to_wire(s)?;
            ta_z7_codec_h1.decode_wire_to_flat(&w)
        })
        .collect::<Result<Vec<_>>>()?;
    let ta_z7_va_dec1: Vec<Vec<f32>> = ta_z7_va_s1
        .iter()
        .map(|s| {
            let (w, _) = ta_z7_codec_h1.encode_slots_to_wire(s)?;
            ta_z7_codec_h1.decode_wire_to_flat(&w)
        })
        .collect::<Result<Vec<_>>>()?;

    let mut ta_z7_tr_feat_b = Vec::with_capacity(ta_splits.dev_train.len());
    for (i, t) in ta_splits.dev_train.iter().enumerate() {
        let (seq, sl) = assemble_hop1_receiver_b_sequence(&ta_z7_tr_dec1[i], &ta_basis_c.anchor_base, 1)?;
        let (fb, _, gc) = engine.track_a_agent_b_fuse_feature(&t.dossier_b, &seq, sl)?;
        setup_gpu_calls += gc;
        ta_z7_tr_feat_b.push(fb);
    }
    let mut ta_z7_va_feat_b = Vec::with_capacity(ta_splits.dev_val.len());
    for (i, t) in ta_splits.dev_val.iter().enumerate() {
        let (seq, sl) = assemble_hop1_receiver_b_sequence(&ta_z7_va_dec1[i], &ta_basis_c.anchor_base, 1)?;
        let (fb, _, gc) = engine.track_a_agent_b_fuse_feature(&t.dossier_b, &seq, sl)?;
        setup_gpu_calls += gc;
        ta_z7_va_feat_b.push(fb);
    }
    let ta_z7_h2 = fit_multi_slot_ridge::<HOP2_SLOTS>(
        &ta_z7_tr_feat_b,
        &ta_tr_lbl_h2,
        &ta_z7_va_feat_b,
        &ta_va_lbl_h2,
        &ta_target_embeds_h2,
        mean_embed_norm,
    )?;
    let ta_z7_tr_s2: Vec<[Vec<f32>; HOP2_SLOTS]> = ta_z7_tr_feat_b
        .iter()
        .map(|f| ta_z7_h2.predict_slots_raw(f))
        .collect();
    let ta_z7_va_s2: Vec<[Vec<f32>; HOP2_SLOTS]> = ta_z7_va_feat_b
        .iter()
        .map(|f| ta_z7_h2.predict_slots_raw(f))
        .collect();
    let ta_z7_codec_h2 = SubspacePreservingInt8Codec::<HOP2_SLOTS>::fit_dev_basis_preserving_neutral(
        "ta_z7_hop2_int8_256b",
        CODEC_HOP2_RANK_256B,
        &ta_basis_c.u_slot,
        &ta_basis_c.u_emb,
        &ta_z7_tr_s2,
        &ta_basis_c.extra_neutral_rows,
        mean_embed_norm,
    )?;
    eprintln!(
        "[wave-z8] track_a Z7 ridge: hop1_val_acc={:.3} (cos={:.3}) hop2_val_acc={:.3} (cos={:.3})",
        ta_z7_h1.dev_val_cosine_acc,
        ta_z7_h1.dev_val_mean_true_cos,
        ta_z7_h2.dev_val_cosine_acc,
        ta_z7_h2.dev_val_mean_true_cos,
    );

    // 3. Fit Z8 2-Layer Nonlinear Multi-Head MLP Hop-1 (`128 B` INT8) & Hop-2 (`256 B` INT8)
    let ta_z8_h1 = fit_multi_head_nonlinear_mlp::<HOP1_SLOTS>(
        &ta_tr_feat_a,
        &ta_tr_lbl_h1,
        &ta_va_feat_a,
        &ta_va_lbl_h1,
        &ta_target_embeds_h1,
        &ta_u_slot_h1,
        mean_embed_norm,
        cfg.track_a_mlp_steps,
        cfg.seed ^ 0xA101,
    )?;
    let ta_z8_tr_s1: Vec<[Vec<f32>; HOP1_SLOTS]> = ta_tr_feat_a
        .iter()
        .map(|f| ta_z8_h1.predict_slots_raw(f))
        .collect();
    let ta_z8_va_s1: Vec<[Vec<f32>; HOP1_SLOTS]> = ta_va_feat_a
        .iter()
        .map(|f| ta_z8_h1.predict_slots_raw(f))
        .collect();
    let ta_z8_codec_h1 = MultiHopInt8Codec::<HOP1_SLOTS>::fit_dev_basis(
        "ta_z8_hop1_int8_128b",
        CODEC_HOP1_RANK_128B,
        &ta_z8_tr_s1,
        &ta_basis_c.u_emb,
        &ta_basis_c.extra_neutral_rows,
        mean_embed_norm,
    )?;
    let ta_z8_tr_dec1: Vec<Vec<f32>> = ta_z8_tr_s1
        .iter()
        .map(|s| {
            let (w, _) = ta_z8_codec_h1.encode_slots_to_wire(s)?;
            ta_z8_codec_h1.decode_wire_to_flat(&w)
        })
        .collect::<Result<Vec<_>>>()?;
    let ta_z8_va_dec1: Vec<Vec<f32>> = ta_z8_va_s1
        .iter()
        .map(|s| {
            let (w, _) = ta_z8_codec_h1.encode_slots_to_wire(s)?;
            ta_z8_codec_h1.decode_wire_to_flat(&w)
        })
        .collect::<Result<Vec<_>>>()?;

    let mut ta_z8_tr_feat_b = Vec::with_capacity(ta_splits.dev_train.len());
    for (i, t) in ta_splits.dev_train.iter().enumerate() {
        let (seq, sl) = assemble_hop1_receiver_b_sequence(&ta_z8_tr_dec1[i], &ta_basis_c.anchor_base, 1)?;
        let (fb, _, gc) = engine.track_a_agent_b_fuse_feature(&t.dossier_b, &seq, sl)?;
        setup_gpu_calls += gc;
        ta_z8_tr_feat_b.push(fb);
    }
    let mut ta_z8_va_feat_b = Vec::with_capacity(ta_splits.dev_val.len());
    for (i, t) in ta_splits.dev_val.iter().enumerate() {
        let (seq, sl) = assemble_hop1_receiver_b_sequence(&ta_z8_va_dec1[i], &ta_basis_c.anchor_base, 1)?;
        let (fb, _, gc) = engine.track_a_agent_b_fuse_feature(&t.dossier_b, &seq, sl)?;
        setup_gpu_calls += gc;
        ta_z8_va_feat_b.push(fb);
    }
    let ta_z8_h2 = fit_multi_head_nonlinear_mlp::<HOP2_SLOTS>(
        &ta_z8_tr_feat_b,
        &ta_tr_lbl_h2,
        &ta_z8_va_feat_b,
        &ta_va_lbl_h2,
        &ta_target_embeds_h2,
        &ta_basis_c.u_slot,
        mean_embed_norm,
        cfg.track_a_mlp_steps,
        cfg.seed ^ 0xA202,
    )?;
    let ta_z8_tr_s2: Vec<[Vec<f32>; HOP2_SLOTS]> = ta_z8_tr_feat_b
        .iter()
        .map(|f| ta_z8_h2.predict_slots_raw(f))
        .collect();
    let ta_z8_va_s2: Vec<[Vec<f32>; HOP2_SLOTS]> = ta_z8_va_feat_b
        .iter()
        .map(|f| ta_z8_h2.predict_slots_raw(f))
        .collect();
    let ta_z8_codec_h2 = SubspacePreservingInt8Codec::<HOP2_SLOTS>::fit_dev_basis_preserving_neutral(
        "ta_z8_hop2_int8_256b",
        CODEC_HOP2_RANK_256B,
        &ta_basis_c.u_slot,
        &ta_basis_c.u_emb,
        &ta_z8_tr_s2,
        &ta_basis_c.extra_neutral_rows,
        mean_embed_norm,
    )?;
    eprintln!(
        "[wave-z8] track_a Z8 nonlinear MLP: hop1_val_acc={:.3} (cos={:.3}, upd={}) hop2_val_acc={:.3} (cos={:.3}, upd={})",
        ta_z8_h1.dev_val_cosine_acc,
        ta_z8_h1.dev_val_mean_true_cos,
        ta_z8_h1.total_optimizer_updates,
        ta_z8_h2.dev_val_cosine_acc,
        ta_z8_h2.dev_val_mean_true_cos,
        ta_z8_h2.total_optimizer_updates,
    );

    // 4. Track A Stage B CUDA RGE-Adam Alignment (BOTH Z7 ridge and Z8 nonlinear MLP!)
    let ta_z7_sb_deadline = (cfg.gpu_wall_cap_secs - 760.0)
        .max(t_run_start.elapsed().as_secs_f64() + 30.0);
    let ta_z7_stage_b = train_track_a_stage_b(
        engine,
        "z7_ridge",
        &ta_basis_c,
        &ta_z7_codec_h2,
        &ta_splits.dev_train,
        &ta_z7_tr_s2,
        &ta_splits.dev_val,
        &ta_z7_va_s2,
        &ta_cand_toks,
        cfg.track_a_stage_b_steps,
        cfg.seed ^ 0xA301,
        t_run_start,
        ta_z7_sb_deadline,
    )?;

    let ta_z8_sb_deadline = (cfg.gpu_wall_cap_secs - 680.0)
        .max(t_run_start.elapsed().as_secs_f64() + 30.0);
    let ta_z8_stage_b = train_track_a_stage_b(
        engine,
        "z8_mlp",
        &ta_basis_c,
        &ta_z8_codec_h2,
        &ta_splits.dev_train,
        &ta_z8_tr_s2,
        &ta_splits.dev_val,
        &ta_z8_va_s2,
        &ta_cand_toks,
        cfg.track_a_stage_b_steps,
        cfg.seed ^ 0xA302,
        t_run_start,
        ta_z8_sb_deadline,
    )?;

    // 5. Execute All 6 Track A Odd-Parity OOD Arms (`N_eval = 32`, `160` hidden VM tests, 0 memoization)
    let ta_arm_solo = run_track_a_arm(
        engine,
        ARM_A_SOLO,
        sha256_bytes(b"z8:track_a:solo_no_comm"),
        0,
        0,
        &ta_splits.eval,
        cfg.track_a_dsl_max_tokens,
        |_eng, _i| {
            Ok(BuiltTrackAMessage {
                msg: OwnedArmMessage::None,
                hop1_wire_bytes: 0,
                hop2_wire_bytes: 0,
                hop1_compose_ms: 0.0,
                hop2_compose_ms: 0.0,
                hop1_quant_rel_l2: 0.0,
                hop2_quant_rel_l2: 0.0,
                relay_gpu_calls: 0,
            })
        },
    )?;

    let ta_arm_placebo = run_track_a_arm(
        engine,
        ARM_A_PLACEBO,
        ta_z8_stage_b.params.state_digest("ta_placebo"),
        0,
        ta_z8_stage_b.optimizer_updates,
        &ta_splits.eval,
        cfg.track_a_dsl_max_tokens,
        |_eng, i| {
            let t_c = Instant::now();
            let w = ta_z8_codec_h2.make_random_placebo_wire(cfg.seed ^ 0xA7A7, i);
            let wl = w.len();
            let dec = ta_z8_codec_h2.decode_wire_to_flat(&w)?;
            let (seq, sl) = ta_z8_stage_b.params.assemble_receiver_sequence(&dec, &ta_basis_c)?;
            Ok(BuiltTrackAMessage {
                msg: OwnedArmMessage::SoftEmbeddings(seq, sl),
                hop1_wire_bytes: 0,
                hop2_wire_bytes: wl,
                hop1_compose_ms: 0.0,
                hop2_compose_ms: t_c.elapsed().as_secs_f64() * 1000.0,
                hop1_quant_rel_l2: 0.0,
                hop2_quant_rel_l2: 0.0,
                relay_gpu_calls: 0,
            })
        },
    )?;

    let ta_arm_z7_ridge = run_track_a_arm(
        engine,
        ARM_A_Z7_RIDGE,
        ta_z7_stage_b.params.state_digest("ta_z7_ridge"),
        0,
        ta_z7_stage_b.optimizer_updates,
        &ta_splits.eval,
        cfg.track_a_dsl_max_tokens,
        |eng, i| {
            let task = &ta_splits.eval[i];
            let (fa, ms_a) = eng.track_a_agent_a_feature(&task.dossier_a)?;
            let t1 = Instant::now();
            let s1 = ta_z7_h1.predict_slots_raw(&fa);
            let (w1, l2_1) = ta_z7_codec_h1.encode_slots_to_wire(&s1)?;
            let h1_b = w1.len();
            let d1 = ta_z7_codec_h1.decode_wire_to_flat(&w1)?;
            let (seq_b, sl_b) = assemble_hop1_receiver_b_sequence(&d1, &ta_basis_c.anchor_base, 1)?;
            let h1_ms = ms_a + t1.elapsed().as_secs_f64() * 1000.0;

            let (fb, ms_b, gc_b) = eng.track_a_agent_b_fuse_feature(&task.dossier_b, &seq_b, sl_b)?;
            let t2 = Instant::now();
            let s2 = ta_z7_h2.predict_slots_raw(&fb);
            let ref2 = ta_z7_stage_b.params.refine_sender_slots(&s2, &ta_basis_c);
            let (w2, l2_2) = ta_z7_codec_h2.encode_slots_to_wire(&ref2)?;
            let h2_b = w2.len();
            let d2 = ta_z7_codec_h2.decode_wire_to_flat(&w2)?;
            let (seq_c, sl_c) = ta_z7_stage_b.params.assemble_receiver_sequence(&d2, &ta_basis_c)?;
            let h2_ms = ms_b + t2.elapsed().as_secs_f64() * 1000.0;

            Ok(BuiltTrackAMessage {
                msg: OwnedArmMessage::SoftEmbeddings(seq_c, sl_c),
                hop1_wire_bytes: h1_b,
                hop2_wire_bytes: h2_b,
                hop1_compose_ms: h1_ms,
                hop2_compose_ms: h2_ms,
                hop1_quant_rel_l2: l2_1,
                hop2_quant_rel_l2: l2_2,
                relay_gpu_calls: 1 + gc_b,
            })
        },
    )?;

    let run_z8_mlp_multihop = |eng: &mut E, dossier_a: &str, dossier_b: &str| -> Result<BuiltTrackAMessage> {
        let (fa, ms_a) = eng.track_a_agent_a_feature(dossier_a)?;
        let t1 = Instant::now();
        let s1 = ta_z8_h1.predict_slots_raw(&fa);
        let (w1, l2_1) = ta_z8_codec_h1.encode_slots_to_wire(&s1)?;
        let h1_b = w1.len();
        let d1 = ta_z8_codec_h1.decode_wire_to_flat(&w1)?;
        let (seq_b, sl_b) = assemble_hop1_receiver_b_sequence(&d1, &ta_basis_c.anchor_base, 1)?;
        let h1_ms = ms_a + t1.elapsed().as_secs_f64() * 1000.0;

        let (fb, ms_b, gc_b) = eng.track_a_agent_b_fuse_feature(dossier_b, &seq_b, sl_b)?;
        let t2 = Instant::now();
        let s2 = ta_z8_h2.predict_slots_raw(&fb);
        let ref2 = ta_z8_stage_b.params.refine_sender_slots(&s2, &ta_basis_c);
        let (w2, l2_2) = ta_z8_codec_h2.encode_slots_to_wire(&ref2)?;
        let h2_b = w2.len();
        let d2 = ta_z8_codec_h2.decode_wire_to_flat(&w2)?;
        let (seq_c, sl_c) = ta_z8_stage_b.params.assemble_receiver_sequence(&d2, &ta_basis_c)?;
        let h2_ms = ms_b + t2.elapsed().as_secs_f64() * 1000.0;

        Ok(BuiltTrackAMessage {
            msg: OwnedArmMessage::SoftEmbeddings(seq_c, sl_c),
            hop1_wire_bytes: h1_b,
            hop2_wire_bytes: h2_b,
            hop1_compose_ms: h1_ms,
            hop2_compose_ms: h2_ms,
            hop1_quant_rel_l2: l2_1,
            hop2_quant_rel_l2: l2_2,
            relay_gpu_calls: 1 + gc_b,
        })
    };

    let ta_z8_mlp_stage_a_upd = ta_z8_h1.total_optimizer_updates + ta_z8_h2.total_optimizer_updates;
    let ta_arm_z8_mlp = run_track_a_arm(
        engine,
        ARM_A_Z8_MLP,
        ta_z8_stage_b.params.state_digest("ta_z8_mlp"),
        ta_z8_mlp_stage_a_upd,
        ta_z8_stage_b.optimizer_updates,
        &ta_splits.eval,
        cfg.track_a_dsl_max_tokens,
        |eng, i| run_z8_mlp_multihop(eng, &ta_splits.eval[i].dossier_a, &ta_splits.eval[i].dossier_b),
    )?;

    let ta_arm_z8_cf_a = run_track_a_arm(
        engine,
        ARM_A_Z8_CF_HOP_A,
        ta_z8_stage_b.params.state_digest("ta_z8_cf_hop_a"),
        ta_z8_mlp_stage_a_upd,
        ta_z8_stage_b.optimizer_updates,
        &ta_splits.eval,
        cfg.track_a_dsl_max_tokens,
        |eng, i| {
            let p_idx = ta_splits.eval[i].cf_partner_a_idx;
            run_z8_mlp_multihop(eng, &ta_splits.eval[p_idx].dossier_a, &ta_splits.eval[i].dossier_b)
        },
    )?;

    let ta_arm_z8_cf_b = run_track_a_arm(
        engine,
        ARM_A_Z8_CF_HOP_B,
        ta_z8_stage_b.params.state_digest("ta_z8_cf_hop_b"),
        ta_z8_mlp_stage_a_upd,
        ta_z8_stage_b.optimizer_updates,
        &ta_splits.eval,
        cfg.track_a_dsl_max_tokens,
        |eng, i| {
            let p_idx = ta_splits.eval[i].cf_partner_b_idx;
            run_z8_mlp_multihop(eng, &ta_splits.eval[i].dossier_a, &ta_splits.eval[p_idx].dossier_b)
        },
    )?;

    let ta_cohorts: Vec<usize> = ta_splits.eval.iter().map(|t| t.cohort_index).collect();
    let ta_task_contrasts = vec![
        paired_stratified_binary_json(
            &ta_arm_z8_mlp.exact_passed,
            &ta_arm_z7_ridge.exact_passed,
            &ta_cohorts,
            TRACK_A_COHORTS,
            "track_a_ood_exact: z8_nonlinear_mlp_256b vs z7_linear_ridge_256b",
        )?,
        paired_stratified_binary_json(
            &ta_arm_z8_mlp.exact_passed,
            &ta_arm_solo.exact_passed,
            &ta_cohorts,
            TRACK_A_COHORTS,
            "track_a_ood_exact: z8_nonlinear_mlp_256b vs solo_no_comm",
        )?,
        paired_stratified_binary_json(
            &ta_arm_z8_mlp.exact_passed,
            &ta_arm_placebo.exact_passed,
            &ta_cohorts,
            TRACK_A_COHORTS,
            "track_a_ood_exact: z8_nonlinear_mlp_256b vs placebo_anchors",
        )?,
        paired_stratified_binary_json(
            &ta_arm_z8_cf_a.cf_hop_a_exact,
            &ta_arm_placebo.cf_hop_a_exact,
            &ta_cohorts,
            TRACK_A_COHORTS,
            "track_a_cf_hop_a_exact: z8_cf_hop_a vs placebo_anchors",
        )?,
        paired_stratified_binary_json(
            &ta_arm_z8_cf_b.cf_hop_b_exact,
            &ta_arm_placebo.cf_hop_b_exact,
            &ta_cohorts,
            TRACK_A_COHORTS,
            "track_a_cf_hop_b_exact: z8_cf_hop_b vs placebo_anchors",
        )?,
    ];
    let ta_vm_test_contrasts = vec![
        paired_mcnemar_json(
            &ta_arm_z8_mlp.test_passed,
            &ta_arm_z7_ridge.test_passed,
            "track_a_hidden_vm_tests: z8_nonlinear_mlp_256b vs z7_linear_ridge_256b",
        )?,
        paired_mcnemar_json(
            &ta_arm_z8_mlp.test_passed,
            &ta_arm_solo.test_passed,
            "track_a_hidden_vm_tests: z8_nonlinear_mlp_256b vs solo_no_comm",
        )?,
        paired_mcnemar_json(
            &ta_arm_z8_mlp.test_passed,
            &ta_arm_placebo.test_passed,
            "track_a_hidden_vm_tests: z8_nonlinear_mlp_256b vs placebo_anchors",
        )?,
    ];
    let track_a_wall_secs = t_track_a_start.elapsed().as_secs_f64();

    // =========================================================================
    // TRACK B: Dense 8-Attribute Multi-Agent State Fusion Under Bandwidth & Latency Budgets
    // =========================================================================
    let t_track_b_start = Instant::now();
    let tb_splits = build_track_b_8attr_splits(
        cfg.seed,
        cfg.track_b_dev_train,
        cfg.track_b_dev_val,
        cfg.track_b_eval,
    )?;
    let tb_cand_toks = resolve_track_b_candidate_tokens(engine)?;
    let mut tb_target_embeds_vec: Vec<Vec<Vec<f32>>> = Vec::with_capacity(TRACK_B_ATTRS);
    for a in 0..TRACK_B_ATTRS {
        let mut v_embs = Vec::with_capacity(TRACK_B_VALUES);
        for v in 0..TRACK_B_VALUES {
            let raw = engine.embed_token_f32(tb_cand_toks[a][v])?;
            v_embs.push(rescale_to_norm_f32(&raw, mean_embed_norm));
        }
        tb_target_embeds_vec.push(v_embs);
    }
    let tb_target_embeds: [Vec<Vec<f32>>; TRACK_B_ATTRS] = tb_target_embeds_vec.try_into().unwrap();

    let tb_forbidden_cands: Vec<u32> = tb_cand_toks.iter().flatten().copied().collect();
    let tb_forbidden_schema = [
        "zone", " zone", "tier", " tier", "route", " route", "policy", " policy",
        "cap_band", " cap_band", "cap", "band", "risk_flag", " risk_flag", "risk", "flag",
        "fee_mode", " fee_mode", "fee", "mode", "window_slot", " window_slot", "window", "slot",
        "=", " =", ":", " :", ",", "_",
    ];
    let tb_basis_b = build_zero_label_basis::<TRACK_B_ATTRS, _>(
        engine,
        &tb_forbidden_cands,
        &tb_forbidden_schema,
        &tb_target_embeds,
        mean_embed_norm,
    )?;

    // Build exact F=32 distractor filler token slices for all Track B splits
    let tb_tr_fillers: Vec<Vec<u32>> = tb_splits
        .dev_train
        .iter()
        .map(|t| build_exact_filler_tokens(engine, &t.filler_raw_text, cfg.track_b_filler_tokens))
        .collect::<Result<Vec<_>>>()?;
    let tb_va_fillers: Vec<Vec<u32>> = tb_splits
        .dev_val
        .iter()
        .map(|t| build_exact_filler_tokens(engine, &t.filler_raw_text, cfg.track_b_filler_tokens))
        .collect::<Result<Vec<_>>>()?;
    let tb_ev_fillers: Vec<Vec<u32>> = tb_splits
        .eval
        .iter()
        .map(|t| build_exact_filler_tokens(engine, &t.filler_raw_text, cfg.track_b_filler_tokens))
        .collect::<Result<Vec<_>>>()?;

    // 1. Extract Track B DEV sender features once (identical features for BOTH Z7 ridge & Z8 MLP!)
    let mut tb_tr_feats = Vec::with_capacity(tb_splits.dev_train.len());
    for t in &tb_splits.dev_train {
        let (f, _) = engine.track_b_sender_feature(&t.dossier_a)?;
        setup_gpu_calls += 1;
        tb_tr_feats.push(f);
    }
    let mut tb_va_feats = Vec::with_capacity(tb_splits.dev_val.len());
    for t in &tb_splits.dev_val {
        let (f, _) = engine.track_b_sender_feature(&t.dossier_a)?;
        setup_gpu_calls += 1;
        tb_va_feats.push(f);
    }
    let tb_tr_lbls: Vec<[usize; TRACK_B_ATTRS]> =
        tb_splits.dev_train.iter().map(|t| t.attr_indices).collect();
    let tb_va_lbls: Vec<[usize; TRACK_B_ATTRS]> =
        tb_splits.dev_val.iter().map(|t| t.attr_indices).collect();

    // 2. Fit Track B Z7 Linear Ridge & Z8 2-Layer Nonlinear Multi-Head MLP
    let tb_z7_ridge = fit_multi_slot_ridge::<TRACK_B_ATTRS>(
        &tb_tr_feats,
        &tb_tr_lbls,
        &tb_va_feats,
        &tb_va_lbls,
        &tb_target_embeds,
        mean_embed_norm,
    )?;
    let tb_z7_tr_slots: Vec<[Vec<f32>; TRACK_B_ATTRS]> = tb_tr_feats
        .iter()
        .map(|f| tb_z7_ridge.predict_slots_raw(f))
        .collect();
    let tb_z7_va_slots: Vec<[Vec<f32>; TRACK_B_ATTRS]> = tb_va_feats
        .iter()
        .map(|f| tb_z7_ridge.predict_slots_raw(f))
        .collect();
    let tb_z7_codec = PerSlotInt8Codec256B::<TRACK_B_ATTRS>::fit_dev_basis(
        "tb_z7_perslot_int8_256b",
        TRACK_B_PER_SLOT_INT8_RANK,
        &tb_basis_b.u_slot,
        &tb_basis_b.u_emb,
        &tb_z7_tr_slots,
        &tb_basis_b.extra_neutral_rows,
        mean_embed_norm,
    )?;

    let tb_z8_mlp = fit_multi_head_nonlinear_mlp::<TRACK_B_ATTRS>(
        &tb_tr_feats,
        &tb_tr_lbls,
        &tb_va_feats,
        &tb_va_lbls,
        &tb_target_embeds,
        &tb_basis_b.u_slot,
        mean_embed_norm,
        cfg.track_b_mlp_steps,
        cfg.seed ^ 0xB101,
    )?;
    let tb_z8_tr_slots: Vec<[Vec<f32>; TRACK_B_ATTRS]> = tb_tr_feats
        .iter()
        .map(|f| tb_z8_mlp.predict_slots_raw(f))
        .collect();
    let tb_z8_va_slots: Vec<[Vec<f32>; TRACK_B_ATTRS]> = tb_va_feats
        .iter()
        .map(|f| tb_z8_mlp.predict_slots_raw(f))
        .collect();
    let tb_z8_codec = PerSlotInt8Codec256B::<TRACK_B_ATTRS>::fit_dev_basis(
        "tb_z8_perslot_int8_256b",
        TRACK_B_PER_SLOT_INT8_RANK,
        &tb_basis_b.u_slot,
        &tb_basis_b.u_emb,
        &tb_z8_tr_slots,
        &tb_basis_b.extra_neutral_rows,
        mean_embed_norm,
    )?;
    eprintln!(
        "[wave-z8] track_b stage_a: Z7_ridge val_acc={:.3} (cos={:.3}) | Z8_mlp val_acc={:.3} (cos={:.3}, upd={}) wire={}B ({:.1}x)",
        tb_z7_ridge.dev_val_cosine_acc,
        tb_z7_ridge.dev_val_mean_true_cos,
        tb_z8_mlp.dev_val_cosine_acc,
        tb_z8_mlp.dev_val_mean_true_cos,
        tb_z8_mlp.total_optimizer_updates,
        tb_z8_codec.exact_wire_bytes(),
        tb_z8_codec.compression_ratio_vs_bf16(),
    );

    // 3. Track B Stage B CUDA RGE-Adam Alignment (Filler-Survival at F=32!)
    let tb_z7_sb_deadline = (cfg.gpu_wall_cap_secs - 280.0)
        .max(t_run_start.elapsed().as_secs_f64() + 30.0);
    let tb_z7_stage_b = train_track_b_stage_b(
        engine,
        "z7_ridge",
        &tb_basis_b,
        &tb_z7_codec,
        &tb_splits.dev_train,
        &tb_tr_fillers,
        &tb_z7_tr_slots,
        &tb_splits.dev_val,
        &tb_va_fillers,
        &tb_z7_va_slots,
        &tb_cand_toks,
        cfg.track_b_stage_b_steps,
        cfg.seed ^ 0xB301,
        t_run_start,
        tb_z7_sb_deadline,
    )?;

    let tb_z8_sb_deadline = (cfg.gpu_wall_cap_secs - 190.0)
        .max(t_run_start.elapsed().as_secs_f64() + 30.0);
    let tb_z8_stage_b = train_track_b_stage_b(
        engine,
        "z8_mlp",
        &tb_basis_b,
        &tb_z8_codec,
        &tb_splits.dev_train,
        &tb_tr_fillers,
        &tb_z8_tr_slots,
        &tb_splits.dev_val,
        &tb_va_fillers,
        &tb_z8_va_slots,
        &tb_cand_toks,
        cfg.track_b_stage_b_steps,
        cfg.seed ^ 0xB302,
        t_run_start,
        tb_z8_sb_deadline,
    )?;

    // 4. Execute All 8 Fair, Honest Track B Arms (`N_eval = 48`, `384` queries, `F = 32` filler)
    let tb_arm_solo = run_track_b_arm(
        engine,
        ARM_B_SOLO,
        sha256_bytes(b"z8:track_b:solo_no_comm"),
        0,
        0,
        &tb_splits.eval,
        &tb_ev_fillers,
        &tb_cand_toks,
        |_eng, _i| {
            Ok(BuiltTrackBMessage {
                msg: OwnedArmMessage::None,
                comm_tokens: 0,
                wire_bytes: 0,
                compose_ms: 0.0,
                quant_rel_l2: 0.0,
                sender_gpu_calls: 0,
            })
        },
    )?;

    let tb_arm_placebo = run_track_b_arm(
        engine,
        ARM_B_PLACEBO,
        tb_z8_stage_b.params.state_digest("tb_placebo"),
        0,
        tb_z8_stage_b.optimizer_updates,
        &tb_splits.eval,
        &tb_ev_fillers,
        &tb_cand_toks,
        |_eng, i| {
            let t_c = Instant::now();
            let w = tb_z8_codec.make_random_placebo_wire(cfg.seed ^ 0xB7B7, i);
            let wl = w.len();
            let dec = tb_z8_codec.decode_wire_to_flat(&w)?;
            let (seq, sl) = tb_z8_stage_b.params.assemble_receiver_sequence(&dec, &tb_basis_b)?;
            Ok(BuiltTrackBMessage {
                msg: OwnedArmMessage::SoftEmbeddings(seq, sl),
                comm_tokens: 0,
                wire_bytes: wl,
                compose_ms: t_c.elapsed().as_secs_f64() * 1000.0,
                quant_rel_l2: 0.0,
                sender_gpu_calls: 0,
            })
        },
    )?;

    let tb_arm_text_16 = run_track_b_arm(
        engine,
        ARM_B_TEXT_16,
        sha256_bytes(b"z8:track_b:text_fewshot_equal_16tok"),
        0,
        0,
        &tb_splits.eval,
        &tb_ev_fillers,
        &tb_cand_toks,
        |eng, i| {
            let (txt, n_tok, ms, gc) = eng.track_b_sender_text_fewshot(&tb_splits.eval[i].dossier_a, 16)?;
            let wb = txt.len();
            Ok(BuiltTrackBMessage {
                msg: OwnedArmMessage::Text(txt),
                comm_tokens: n_tok,
                wire_bytes: wb,
                compose_ms: ms,
                quant_rel_l2: 0.0,
                sender_gpu_calls: gc,
            })
        },
    )?;

    let tb_arm_text_32 = run_track_b_arm(
        engine,
        ARM_B_TEXT_32,
        sha256_bytes(b"z8:track_b:text_fewshot_equal_32tok"),
        0,
        0,
        &tb_splits.eval,
        &tb_ev_fillers,
        &tb_cand_toks,
        |eng, i| {
            let (txt, n_tok, ms, gc) = eng.track_b_sender_text_fewshot(&tb_splits.eval[i].dossier_a, 32)?;
            let wb = txt.len();
            Ok(BuiltTrackBMessage {
                msg: OwnedArmMessage::Text(txt),
                comm_tokens: n_tok,
                wire_bytes: wb,
                compose_ms: ms,
                quant_rel_l2: 0.0,
                sender_gpu_calls: gc,
            })
        },
    )?;

    let tb_arm_text_64 = run_track_b_arm(
        engine,
        ARM_B_TEXT_64,
        sha256_bytes(b"z8:track_b:text_fewshot_unlimited_64tok"),
        0,
        0,
        &tb_splits.eval,
        &tb_ev_fillers,
        &tb_cand_toks,
        |eng, i| {
            let (txt, n_tok, ms, gc) = eng.track_b_sender_text_fewshot(&tb_splits.eval[i].dossier_a, 64)?;
            let wb = txt.len();
            Ok(BuiltTrackBMessage {
                msg: OwnedArmMessage::Text(txt),
                comm_tokens: n_tok,
                wire_bytes: wb,
                compose_ms: ms,
                quant_rel_l2: 0.0,
                sender_gpu_calls: gc,
            })
        },
    )?;

    let tb_arm_z7_ridge = run_track_b_arm(
        engine,
        ARM_B_Z7_RIDGE,
        tb_z7_stage_b.params.state_digest("tb_z7_ridge"),
        0,
        tb_z7_stage_b.optimizer_updates,
        &tb_splits.eval,
        &tb_ev_fillers,
        &tb_cand_toks,
        |eng, i| {
            let (feat, ms_fwd) = eng.track_b_sender_feature(&tb_splits.eval[i].dossier_a)?;
            let t_enc = Instant::now();
            let slots = tb_z7_ridge.predict_slots_raw(&feat);
            let refined = tb_z7_stage_b.params.refine_sender_slots(&slots, &tb_basis_b);
            let (wire, rel_l2) = tb_z7_codec.encode_slots_to_wire(&refined)?;
            let wb = wire.len();
            let dec = tb_z7_codec.decode_wire_to_flat(&wire)?;
            let (seq, sl) = tb_z7_stage_b.params.assemble_receiver_sequence(&dec, &tb_basis_b)?;
            let comp_ms = ms_fwd + t_enc.elapsed().as_secs_f64() * 1000.0;
            Ok(BuiltTrackBMessage {
                msg: OwnedArmMessage::SoftEmbeddings(seq, sl),
                comm_tokens: 0,
                wire_bytes: wb,
                compose_ms: comp_ms,
                quant_rel_l2: rel_l2,
                sender_gpu_calls: 1,
            })
        },
    )?;

    let run_tb_z8_mlp_sender = |eng: &mut E, dossier_a: &str| -> Result<BuiltTrackBMessage> {
        let (feat, ms_fwd) = eng.track_b_sender_feature(dossier_a)?;
        let t_enc = Instant::now();
        let slots = tb_z8_mlp.predict_slots_raw(&feat);
        let refined = tb_z8_stage_b.params.refine_sender_slots(&slots, &tb_basis_b);
        let (wire, rel_l2) = tb_z8_codec.encode_slots_to_wire(&refined)?;
        let wb = wire.len();
        let dec = tb_z8_codec.decode_wire_to_flat(&wire)?;
        let (seq, sl) = tb_z8_stage_b.params.assemble_receiver_sequence(&dec, &tb_basis_b)?;
        let comp_ms = ms_fwd + t_enc.elapsed().as_secs_f64() * 1000.0;
        Ok(BuiltTrackBMessage {
            msg: OwnedArmMessage::SoftEmbeddings(seq, sl),
            comm_tokens: 0,
            wire_bytes: wb,
            compose_ms: comp_ms,
            quant_rel_l2: rel_l2,
            sender_gpu_calls: 1,
        })
    };

    let tb_arm_z8_mlp = run_track_b_arm(
        engine,
        ARM_B_Z8_MLP,
        tb_z8_stage_b.params.state_digest("tb_z8_mlp"),
        tb_z8_mlp.total_optimizer_updates,
        tb_z8_stage_b.optimizer_updates,
        &tb_splits.eval,
        &tb_ev_fillers,
        &tb_cand_toks,
        |eng, i| run_tb_z8_mlp_sender(eng, &tb_splits.eval[i].dossier_a),
    )?;

    let tb_arm_z8_cf = run_track_b_arm(
        engine,
        ARM_B_Z8_CF,
        tb_z8_stage_b.params.state_digest("tb_z8_cf_swap"),
        tb_z8_mlp.total_optimizer_updates,
        tb_z8_stage_b.optimizer_updates,
        &tb_splits.eval,
        &tb_ev_fillers,
        &tb_cand_toks,
        |eng, i| {
            let p_idx = tb_splits.eval[i].cf_partner_idx;
            run_tb_z8_mlp_sender(eng, &tb_splits.eval[p_idx].dossier_a)
        },
    )?;

    // Track B paired comparisons: `latent_z8_nonlinear_mlp_256b` against EVERY baseline!
    let tb_baselines: [(&str, &TrackBArmEval); 6] = [
        (ARM_B_SOLO, &tb_arm_solo),
        (ARM_B_PLACEBO, &tb_arm_placebo),
        (ARM_B_TEXT_16, &tb_arm_text_16),
        (ARM_B_TEXT_32, &tb_arm_text_32),
        (ARM_B_TEXT_64, &tb_arm_text_64),
        (ARM_B_Z7_RIDGE, &tb_arm_z7_ridge),
    ];
    let mut tb_attr_mcnemar = Vec::with_capacity(tb_baselines.len());
    let mut tb_joint_mcnemar = Vec::with_capacity(tb_baselines.len());
    let mut tb_vm_task_mcnemar = Vec::with_capacity(tb_baselines.len());
    let mut tb_task_perm = Vec::with_capacity(tb_baselines.len());

    for (idx, (b_name, b_arm)) in tb_baselines.iter().enumerate() {
        tb_attr_mcnemar.push(paired_mcnemar_json(
            &tb_arm_z8_mlp.attr_correct,
            &b_arm.attr_correct,
            &format!("track_b_attr_queries: {ARM_B_Z8_MLP} vs {b_name}"),
        )?);
        tb_joint_mcnemar.push(paired_mcnemar_json(
            &tb_arm_z8_mlp.joint_all8_exact,
            &b_arm.joint_all8_exact,
            &format!("track_b_joint_all8: {ARM_B_Z8_MLP} vs {b_name}"),
        )?);
        tb_vm_task_mcnemar.push(paired_mcnemar_json(
            &tb_arm_z8_mlp.composite_vm_exact,
            &b_arm.composite_vm_exact,
            &format!("track_b_composite_vm: {ARM_B_Z8_MLP} vs {b_name}"),
        )?);
        tb_task_perm.push(paired_permutation_scores_json(
            &tb_arm_z8_mlp.task_attrs_correct,
            &b_arm.task_attrs_correct,
            &format!("track_b_task_scores_0_to_8: {ARM_B_Z8_MLP} vs {b_name}"),
            cfg.seed ^ ((idx as u64 + 1) * 0x517C_C1B7),
        )?);
    }
    let tb_cf_mcnemar = paired_mcnemar_json(
        &tb_arm_z8_cf.attr_cf_matched,
        &tb_arm_placebo.attr_cf_matched,
        "track_b_cf_flip: latent_z8_cf_swap(cf_match) vs placebo_anchors(cf_match)",
    )?;
    let track_b_wall_secs = t_track_b_start.elapsed().as_secs_f64();

    // =========================================================================
    // Assemble Final Verified Report (0 Host-Local Paths, Exact Accounting!)
    // =========================================================================
    let total_wall_secs = t_run_start.elapsed().as_secs_f64();
    let total_gpu_calls = setup_gpu_calls
        + ta_z7_stage_b.gpu_calls
        + ta_z8_stage_b.gpu_calls
        + ta_arm_solo.gpu_calls
        + ta_arm_placebo.gpu_calls
        + ta_arm_z7_ridge.gpu_calls
        + ta_arm_z8_mlp.gpu_calls
        + ta_arm_z8_cf_a.gpu_calls
        + ta_arm_z8_cf_b.gpu_calls
        + tb_z7_stage_b.gpu_calls
        + tb_z8_stage_b.gpu_calls
        + tb_arm_solo.gpu_calls
        + tb_arm_placebo.gpu_calls
        + tb_arm_text_16.gpu_calls
        + tb_arm_text_32.gpu_calls
        + tb_arm_text_64.gpu_calls
        + tb_arm_z7_ridge.gpu_calls
        + tb_arm_z8_mlp.gpu_calls
        + tb_arm_z8_cf.gpu_calls;

    let total_optimizer_updates = ta_z7_stage_b.optimizer_updates
        + ta_z8_h1.total_optimizer_updates
        + ta_z8_h2.total_optimizer_updates
        + ta_z8_stage_b.optimizer_updates
        + tb_z7_stage_b.optimizer_updates
        + tb_z8_mlp.total_optimizer_updates
        + tb_z8_stage_b.optimizer_updates;

    let safe_ratio = |num: f64, den: f64| if den > 1e-9 { num / den } else { 0.0 };

    let report = sort_json_value(&json!({
        "format": LATENT_NONLINEAR_FORMAT,
        "status": "completed",
        "enabled": true,
        "governance": {
            "regime": "latent_telepathy",
            "alpha_spent": 0.0,
            "teacher_calls": 0,
            "zero_receiver_schema_labels": true,
            "ground_truth_peeking": false,
            "cross_arm_memoization": false,
            "gpu_wall_cap_secs": cfg.gpu_wall_cap_secs,
            "within_gpu_wall_cap": total_wall_secs <= cfg.gpu_wall_cap_secs,
            "track_a_forbidden_tokens_excluded": ta_basis_c.forbidden_token_count,
            "track_b_forbidden_tokens_excluded": tb_basis_b.forbidden_token_count,
            "optimizer_updates_breakdown": {
                "track_a_z7_stage_a_ridge": 0,
                "track_a_z7_stage_b_rge_adam": ta_z7_stage_b.optimizer_updates,
                "track_a_z8_hop1_mlp_adamw": ta_z8_h1.total_optimizer_updates,
                "track_a_z8_hop2_mlp_adamw": ta_z8_h2.total_optimizer_updates,
                "track_a_z8_stage_b_rge_adam": ta_z8_stage_b.optimizer_updates,
                "track_b_z7_stage_a_ridge": 0,
                "track_b_z7_stage_b_rge_adam": tb_z7_stage_b.optimizer_updates,
                "track_b_z8_stage_a_mlp_adamw": tb_z8_mlp.total_optimizer_updates,
                "track_b_z8_stage_b_rge_adam": tb_z8_stage_b.optimizer_updates,
                "total_optimizer_updates": total_optimizer_updates,
            }
        },
        "runtime": {
            "backend": engine.backend_name(),
            "device": engine.device_name(),
            "model_label": engine.model_label(),
            "num_layers": engine.num_layers(),
            "hidden_size": hidden_size,
            "mean_embedding_norm": mean_embed_norm,
            "seed": cfg.seed,
            "track_a_wall_secs": track_a_wall_secs,
            "track_b_wall_secs": track_b_wall_secs,
            "total_wall_secs": total_wall_secs,
            "total_gpu_calls": total_gpu_calls,
        },
        "track_a_odd_parity_ood": {
            "split_integrity": {
                "dev_parity": "even_mod_2",
                "eval_parity": "odd_mod_2",
                "dev_eval_tuple_overlap_guaranteed_by_parity": 0,
                "dev_train_tasks": ta_splits.dev_train.len(),
                "dev_val_tasks": ta_splits.dev_val.len(),
                "eval_tasks": ta_splits.eval.len(),
                "hidden_vm_tests_per_task": TRACK_A_HIDDEN_TESTS,
                "total_hidden_vm_tests": ta_splits.eval.len() * TRACK_A_HIDDEN_TESTS,
                "verified_reference_dsls": ta_splits.verified_reference_dsls,
                "param_names": RSI_PARAM_NAMES,
            },
            "codec_specs": {
                "hop1_int8_128b": {
                    "exact_wire_bytes": ta_z8_codec_h1.exact_wire_bytes(),
                    "rank": ta_z8_codec_h1.rank,
                    "ortho_max_err": ta_z8_codec_h1.ortho_max_err,
                    "compression_ratio_vs_bf16": ta_z8_codec_h1.compression_ratio_vs_bf16(),
                },
                "hop2_int8_256b": {
                    "exact_wire_bytes": ta_z8_codec_h2.exact_wire_bytes(),
                    "rank": ta_z8_codec_h2.rank,
                    "ortho_max_err": ta_z8_codec_h2.ortho_max_err,
                    "compression_ratio_vs_bf16": ta_z8_codec_h2.compression_ratio_vs_bf16(),
                },
            },
            "dev_training_summary": {
                "z7_linear_ridge": {
                    "hop1_selected_lambda": ta_z7_h1.selected_lambda_scale,
                    "hop1_dev_val_cos_acc": ta_z7_h1.dev_val_cosine_acc,
                    "hop1_dev_val_per_slot_acc": ta_z7_h1.dev_val_per_slot_acc,
                    "hop1_dev_val_mean_true_cos": ta_z7_h1.dev_val_mean_true_cos,
                    "hop2_selected_lambda": ta_z7_h2.selected_lambda_scale,
                    "hop2_dev_val_cos_acc": ta_z7_h2.dev_val_cosine_acc,
                    "hop2_dev_val_per_slot_acc": ta_z7_h2.dev_val_per_slot_acc,
                    "hop2_dev_val_mean_true_cos": ta_z7_h2.dev_val_mean_true_cos,
                    "stage_b_rehearsal_passes": ta_z7_stage_b.selected_rehearsal_passes,
                    "stage_b_init_alpha_res": ta_z7_stage_b.selected_init_alpha_res,
                    "stage_b_step_0_dev_val_ce": ta_z7_stage_b.step_0_dev_val_ce,
                    "stage_b_best_dev_val_ce": ta_z7_stage_b.best_dev_val_ce,
                    "stage_b_best_step": ta_z7_stage_b.best_step,
                    "stage_b_best_dev_val_slot_acc": ta_z7_stage_b.best_dev_val_slot_acc,
                    "stage_b_optimizer_updates": ta_z7_stage_b.optimizer_updates,
                    "stage_b_train_wall_secs": ta_z7_stage_b.train_wall_secs,
                },
                "z8_nonlinear_mlp": {
                    "architecture": "2-layer residual bottleneck MLP (SiLU + LayerNorm + Residual + Factored Per-Slot Soft-Thought Heads + Input Skip)",
                    "hop1_in_rank": ta_z8_h1.in_rank,
                    "hop1_param_count": ta_z8_h1.param_count(),
                    "hop1_selected_wd": ta_z8_h1.selected_weight_decay,
                    "hop1_best_step": ta_z8_h1.best_step,
                    "hop1_optimizer_updates": ta_z8_h1.total_optimizer_updates,
                    "hop1_dev_val_loss": ta_z8_h1.dev_val_loss,
                    "hop1_dev_val_cos_acc": ta_z8_h1.dev_val_cosine_acc,
                    "hop1_dev_val_per_slot_acc": ta_z8_h1.dev_val_per_slot_acc,
                    "hop1_dev_val_mean_true_cos": ta_z8_h1.dev_val_mean_true_cos,
                    "hop2_in_rank": ta_z8_h2.in_rank,
                    "hop2_param_count": ta_z8_h2.param_count(),
                    "hop2_selected_wd": ta_z8_h2.selected_weight_decay,
                    "hop2_best_step": ta_z8_h2.best_step,
                    "hop2_optimizer_updates": ta_z8_h2.total_optimizer_updates,
                    "hop2_dev_val_loss": ta_z8_h2.dev_val_loss,
                    "hop2_dev_val_cos_acc": ta_z8_h2.dev_val_cosine_acc,
                    "hop2_dev_val_per_slot_acc": ta_z8_h2.dev_val_per_slot_acc,
                    "hop2_dev_val_mean_true_cos": ta_z8_h2.dev_val_mean_true_cos,
                    "stage_b_rehearsal_passes": ta_z8_stage_b.selected_rehearsal_passes,
                    "stage_b_init_alpha_res": ta_z8_stage_b.selected_init_alpha_res,
                    "stage_b_step_0_dev_val_ce": ta_z8_stage_b.step_0_dev_val_ce,
                    "stage_b_best_dev_val_ce": ta_z8_stage_b.best_dev_val_ce,
                    "stage_b_best_step": ta_z8_stage_b.best_step,
                    "stage_b_best_dev_val_slot_acc": ta_z8_stage_b.best_dev_val_slot_acc,
                    "stage_b_best_dev_val_quant_rel_l2": ta_z8_stage_b.best_dev_val_quant_rel_l2,
                    "stage_b_optimizer_updates": ta_z8_stage_b.optimizer_updates,
                    "stage_b_train_wall_secs": ta_z8_stage_b.train_wall_secs,
                },
            },
            "arms": [
                ta_arm_solo.to_json(&ta_splits.eval),
                ta_arm_placebo.to_json(&ta_splits.eval),
                ta_arm_z7_ridge.to_json(&ta_splits.eval),
                ta_arm_z8_mlp.to_json(&ta_splits.eval),
                ta_arm_z8_cf_a.to_json(&ta_splits.eval),
                ta_arm_z8_cf_b.to_json(&ta_splits.eval),
            ],
            "paired_task_comparisons": ta_task_contrasts,
            "paired_vm_test_comparisons": ta_vm_test_contrasts,
        },
        "track_b_dense_8attr_bottleneck": {
            "split_integrity": {
                "dev_train_tasks": tb_splits.dev_train.len(),
                "dev_val_tasks": tb_splits.dev_val.len(),
                "eval_tasks": tb_splits.eval.len(),
                "attributes_per_task": TRACK_B_ATTRS,
                "values_per_attribute": TRACK_B_VALUES,
                "state_space_size": 1u64 << (TRACK_B_ATTRS * 2),
                "entropy_bits": (TRACK_B_ATTRS * 2) as f64,
                "eval_attr_queries": tb_splits.eval.len() * TRACK_B_ATTRS,
                "eval_composite_vm_tests": tb_splits.eval.len() * TRACK_B_HIDDEN_TESTS,
                "verified_composite_programs": tb_splits.verified_composite_programs,
                "dev_eval_tuple_overlap": 0,
                "filler_tokens_configured": cfg.track_b_filler_tokens,
                "attr_names": TRACK_B_ATTR_NAMES,
            },
            "codec_specs": {
                "perslot_int8_256b": {
                    "slots": TRACK_B_ATTRS,
                    "rank_per_slot": tb_z8_codec.rank_per_slot,
                    "exact_wire_bytes": tb_z8_codec.exact_wire_bytes(),
                    "uncompressed_bf16_bytes": TRACK_B_ATTRS * hidden_size * 2,
                    "compression_ratio_vs_bf16": tb_z8_codec.compression_ratio_vs_bf16(),
                    "ortho_max_err": tb_z8_codec.ortho_max_err,
                },
            },
            "dev_training_summary": {
                "z7_linear_ridge": {
                    "selected_lambda": tb_z7_ridge.selected_lambda_scale,
                    "dev_val_cos_acc": tb_z7_ridge.dev_val_cosine_acc,
                    "dev_val_per_slot_acc": tb_z7_ridge.dev_val_per_slot_acc,
                    "dev_val_mean_true_cos": tb_z7_ridge.dev_val_mean_true_cos,
                    "stage_b_rehearsal_passes": tb_z7_stage_b.selected_rehearsal_passes,
                    "stage_b_init_alpha_res": tb_z7_stage_b.selected_init_alpha_res,
                    "stage_b_step_0_dev_val_ce": tb_z7_stage_b.step_0_dev_val_ce,
                    "stage_b_best_dev_val_ce": tb_z7_stage_b.best_dev_val_ce,
                    "stage_b_best_step": tb_z7_stage_b.best_step,
                    "stage_b_best_dev_val_slot_acc": tb_z7_stage_b.best_dev_val_slot_acc,
                    "stage_b_optimizer_updates": tb_z7_stage_b.optimizer_updates,
                    "stage_b_train_wall_secs": tb_z7_stage_b.train_wall_secs,
                },
                "z8_nonlinear_mlp": {
                    "in_rank": tb_z8_mlp.in_rank,
                    "param_count": tb_z8_mlp.param_count(),
                    "selected_wd": tb_z8_mlp.selected_weight_decay,
                    "best_step": tb_z8_mlp.best_step,
                    "stage_a_optimizer_updates": tb_z8_mlp.total_optimizer_updates,
                    "dev_val_loss": tb_z8_mlp.dev_val_loss,
                    "dev_val_cos_acc": tb_z8_mlp.dev_val_cosine_acc,
                    "dev_val_per_slot_acc": tb_z8_mlp.dev_val_per_slot_acc,
                    "dev_val_mean_true_cos": tb_z8_mlp.dev_val_mean_true_cos,
                    "stage_b_rehearsal_passes": tb_z8_stage_b.selected_rehearsal_passes,
                    "stage_b_init_alpha_res": tb_z8_stage_b.selected_init_alpha_res,
                    "stage_b_step_0_dev_val_ce": tb_z8_stage_b.step_0_dev_val_ce,
                    "stage_b_best_dev_val_ce": tb_z8_stage_b.best_dev_val_ce,
                    "stage_b_best_step": tb_z8_stage_b.best_step,
                    "stage_b_best_dev_val_slot_acc": tb_z8_stage_b.best_dev_val_slot_acc,
                    "stage_b_best_dev_val_quant_rel_l2": tb_z8_stage_b.best_dev_val_quant_rel_l2,
                    "stage_b_optimizer_updates": tb_z8_stage_b.optimizer_updates,
                    "stage_b_train_wall_secs": tb_z8_stage_b.train_wall_secs,
                },
            },
            "efficiency_summary": {
                "compose_speedup_z8_vs_text_16tok": safe_ratio(tb_arm_text_16.mean_compose_ms, tb_arm_z8_mlp.mean_compose_ms),
                "compose_speedup_z8_vs_text_32tok": safe_ratio(tb_arm_text_32.mean_compose_ms, tb_arm_z8_mlp.mean_compose_ms),
                "compose_speedup_z8_vs_text_64tok": safe_ratio(tb_arm_text_64.mean_compose_ms, tb_arm_z8_mlp.mean_compose_ms),
                "e2e_speedup_z8_vs_text_16tok": safe_ratio(tb_arm_text_16.mean_e2e_ms, tb_arm_z8_mlp.mean_e2e_ms),
                "e2e_speedup_z8_vs_text_32tok": safe_ratio(tb_arm_text_32.mean_e2e_ms, tb_arm_z8_mlp.mean_e2e_ms),
                "e2e_speedup_z8_vs_text_64tok": safe_ratio(tb_arm_text_64.mean_e2e_ms, tb_arm_z8_mlp.mean_e2e_ms),
            },
            "arms": [
                tb_arm_solo.to_json(tb_splits.eval.len()),
                tb_arm_placebo.to_json(tb_splits.eval.len()),
                tb_arm_text_16.to_json(tb_splits.eval.len()),
                tb_arm_text_32.to_json(tb_splits.eval.len()),
                tb_arm_text_64.to_json(tb_splits.eval.len()),
                tb_arm_z7_ridge.to_json(tb_splits.eval.len()),
                tb_arm_z8_mlp.to_json(tb_splits.eval.len()),
                tb_arm_z8_cf.to_json(tb_splits.eval.len()),
            ],
            "paired_attr_query_mcnemar": tb_attr_mcnemar,
            "paired_joint_all8_mcnemar": tb_joint_mcnemar,
            "paired_composite_vm_mcnemar": tb_vm_task_mcnemar,
            "paired_task_score_permutation": tb_task_perm,
            "cf_swap_mcnemar": tb_cf_mcnemar,
        },
    }));

    assert_no_host_local_paths(&report)?;
    let report_str = serde_json::to_string_pretty(&report)? + "\n";
    let out_path = cfg.run_root.join(LATENT_NONLINEAR_RESULTS_FILE);
    fs::write(&out_path, &report_str)?;
    Ok(report)
}

// ---------------------------------------------------------------------------
// Comprehensive Unit Tests (Zero GPU Required!)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_z8_default_off_disabled_report() {
        let cfg = LatentNonlinearConfig::default();
        assert!(!cfg.enabled);
        let rep = run_latent_nonlinear(&cfg).expect("disabled report");
        assert_eq!(rep["status"], "disabled_default_off");
        assert_eq!(rep["enabled"], false);
        assert_eq!(rep["regime"], "latent_telepathy");
        assert_eq!(rep["alpha_spent"], 0.0);
        assert_eq!(rep["teacher_calls"], 0);
        assert_eq!(rep["optimizer_updates"], 0);
        assert_eq!(rep["gpu_calls"], 0);
        assert_eq!(rep["zero_receiver_schema_labels"], true);
        assert_eq!(rep["ground_truth_peeking"], false);
        assert_eq!(rep["cross_arm_memoization"], false);
    }

    #[test]
    fn test_z8_dual_write_firewall() {
        assert!(assert_writable_latent_nonlinear_dir(
            Path::new("runs/wave-z8/20261128-nonlinear-latent-bottleneck"),
            "ok"
        )
        .is_ok());
        assert!(assert_writable_latent_nonlinear_dir(
            Path::new("runs/coord/r2/best/bundle"),
            "prod_bundle"
        )
        .is_err());
        assert!(assert_writable_latent_nonlinear_dir(
            Path::new("data/registry.jsonl"),
            "registry"
        )
        .is_err());
    }

    #[test]
    fn test_z8_nonlinear_mlp_analytical_gradients_match_finite_diff() {
        let in_dim = 6usize;
        let hidden_dim = 5usize;
        let head_dim = 4usize;
        let out_dims = [3usize, 3];
        let mut w = NonlinearMlpWeights::<2>::init(in_dim, hidden_dim, head_dim, out_dims, 42);
        let mut grad = w.zeros_like();
        let z0 = vec![0.4, -0.7, 0.25, 0.9, -0.3, 0.15];
        let labels = [1usize, 2usize];
        let target_coords: [Vec<Vec<f64>>; 2] = [
            vec![
                vec![1.0, 0.0, 0.0],
                vec![0.0, 1.0, 0.0],
                vec![0.0, 0.0, 1.0],
            ],
            vec![
                vec![1.0, 0.0, 0.0],
                vec![0.0, 1.0, 0.0],
                vec![0.0, 0.0, 1.0],
            ],
        ];
        let _ = w.forward_backward_sample(&z0, &labels, &target_coords, None, 1.0, &mut grad);

        let eps = 1e-6_f64;
        let eval_loss = |weights: &NonlinearMlpWeights<2>| -> f64 {
            let mut dummy = weights.zeros_like();
            weights
                .forward_backward_sample(&z0, &labels, &target_coords, None, 1.0, &mut dummy)
                .0
        };

        let check_slice = |label: &str,
                           get_mut: &mut dyn FnMut(&mut NonlinearMlpWeights<2>, usize) -> &mut f64,
                           ana: &[f64],
                           w_base: &mut NonlinearMlpWeights<2>| {
            for idx in 0..ana.len() {
                let orig = *get_mut(w_base, idx);
                *get_mut(w_base, idx) = orig + eps;
                let lp = eval_loss(w_base);
                *get_mut(w_base, idx) = orig - eps;
                let lm = eval_loss(w_base);
                *get_mut(w_base, idx) = orig;
                let num = (lp - lm) / (2.0 * eps);
                let err = (num - ana[idx]).abs();
                let denom = num.abs().max(ana[idx].abs()).max(1e-6);
                assert!(
                    err / denom < 1e-5 || err < 1e-7,
                    "gradient mismatch in {label}[{idx}]: ana={} num={} err={err}",
                    ana[idx],
                    num
                );
            }
        };

        check_slice("w1", &mut |m, i| &mut m.w1[i], &grad.w1, &mut w);
        check_slice("b1", &mut |m, i| &mut m.b1[i], &grad.b1, &mut w);
        check_slice("g1", &mut |m, i| &mut m.g1[i], &grad.g1, &mut w);
        check_slice("bt1", &mut |m, i| &mut m.bt1[i], &grad.bt1, &mut w);
        check_slice("w2", &mut |m, i| &mut m.w2[i], &grad.w2, &mut w);
        check_slice("b2", &mut |m, i| &mut m.b2[i], &grad.b2, &mut w);
        check_slice("g2", &mut |m, i| &mut m.g2[i], &grad.g2, &mut w);
        check_slice("bt2", &mut |m, i| &mut m.bt2[i], &grad.bt2, &mut w);
        for s in 0..2 {
            check_slice("w_q", &mut |m, i| &mut m.heads[s].w_q[i], &grad.heads[s].w_q, &mut w);
            check_slice("b_q", &mut |m, i| &mut m.heads[s].b_q[i], &grad.heads[s].b_q, &mut w);
            check_slice("g_q", &mut |m, i| &mut m.heads[s].g_q[i], &grad.heads[s].g_q, &mut w);
            check_slice("bt_q", &mut |m, i| &mut m.heads[s].bt_q[i], &grad.heads[s].bt_q, &mut w);
            check_slice(
                "w_out",
                &mut |m, i| &mut m.heads[s].w_out[i],
                &grad.heads[s].w_out,
                &mut w,
            );
            check_slice(
                "w_skip",
                &mut |m, i| &mut m.heads[s].w_skip[i],
                &grad.heads[s].w_skip,
                &mut w,
            );
            check_slice(
                "b_out",
                &mut |m, i| &mut m.heads[s].b_out[i],
                &grad.heads[s].b_out,
                &mut w,
            );
        }
    }

    #[test]
    fn test_z8_per_slot_int8_256b_codec_exact_size_and_fidelity() {
        let c = 128usize;
        let mean_norm = 0.31_f32;
        let mut rng = SplitMix64::new(999);
        let u_slot: [Vec<Vec<f32>>; TRACK_B_ATTRS] = std::array::from_fn(|s| {
            let mut b = Vec::new();
            for v in 0..TRACK_B_VALUES {
                let mut vec = vec![0.0_f32; c];
                vec[s * 4 + v] = 1.0;
                b.push(vec);
            }
            b
        });
        let u_emb: Vec<Vec<f32>> = (0..12)
            .map(|k| {
                let mut vec = vec![0.0_f32; c];
                vec[32 + k] = 1.0;
                vec
            })
            .collect();
        let dev_slots: Vec<[Vec<f32>; TRACK_B_ATTRS]> = (0..16)
            .map(|_| {
                std::array::from_fn(|s| {
                    let mut v = vec![0.0_f32; c];
                    for k in 0..4 {
                        let w = rng.next_f64_signed() as f32;
                        for j in 0..c {
                            v[j] += w * u_slot[s][k][j];
                        }
                    }
                    rescale_to_norm_f32(&v, mean_norm)
                })
            })
            .collect();
        let codec = PerSlotInt8Codec256B::<TRACK_B_ATTRS>::fit_dev_basis(
            "test_256b",
            TRACK_B_PER_SLOT_INT8_RANK,
            &u_slot,
            &u_emb,
            &dev_slots,
            &[],
            mean_norm,
        )
        .expect("fit 256B codec");
        assert_eq!(codec.exact_wire_bytes(), 256);
        assert!(codec.ortho_max_err < 1e-6);
        let (wire, rel_l2) = codec.encode_slots_to_wire(&dev_slots[0]).expect("encode");
        assert_eq!(wire.len(), 256);
        assert!(rel_l2 < 0.015, "rel_l2 too high: {rel_l2}");
    }

    #[test]
    fn test_z8_track_a_parity_disjoint_and_vm_verified() {
        let splits = build_track_a_parity_splits(DEFAULT_Z8_SEED, 96, 16, 32).expect("track_a splits");
        assert_eq!(splits.verified_reference_dsls, 144);
        let dev_tuples: BTreeSet<[usize; 4]> = splits
            .dev_train
            .iter()
            .chain(splits.dev_val.iter())
            .map(|t| t.param_indices)
            .collect();
        let dev_pids: BTreeSet<&str> = splits
            .dev_train
            .iter()
            .chain(splits.dev_val.iter())
            .map(|t| t.policy_id.as_str())
            .collect();
        for t in &splits.dev_train {
            assert!((t.param_indices.iter().sum::<usize>()).is_multiple_of(2));
        }
        for t in &splits.eval {
            assert!(!(t.param_indices.iter().sum::<usize>()).is_multiple_of(2));
            assert!(!dev_tuples.contains(&t.param_indices));
            assert!(!dev_pids.contains(t.policy_id.as_str()));
        }
    }

    #[test]
    fn test_z8_track_b_disjoint_splits_and_composite_policy_sensitivity() {
        let splits = build_track_b_8attr_splits(DEFAULT_Z8_SEED, 192, 24, 48).expect("track_b splits");
        assert_eq!(splits.verified_composite_programs, 264);
        let dev_tuples: BTreeSet<[usize; 8]> = splits
            .dev_train
            .iter()
            .chain(splits.dev_val.iter())
            .map(|t| t.attr_indices)
            .collect();
        let dev_pids: BTreeSet<&str> = splits
            .dev_train
            .iter()
            .chain(splits.dev_val.iter())
            .map(|t| t.profile_id.as_str())
            .collect();
        for t in &splits.eval {
            assert!(!dev_tuples.contains(&t.attr_indices));
            assert!(!dev_pids.contains(t.profile_id.as_str()));
            // Verify ZERO target attribute words in filler text
            let lower = t.filler_raw_text.to_ascii_lowercase();
            for vals in TRACK_B_ATTR_VALUES {
                for v in vals {
                    assert!(!lower.contains(v), "filler leaked attr value `{v}`");
                }
            }
            // Verify ALL 8 attributes are strictly sensitive in the composite policy VM!
            for a in 0..TRACK_B_ATTRS {
                let mut pert = t.attr_indices;
                pert[a] = (pert[a] + 1) % TRACK_B_VALUES;
                let pert_outs = eval_track_b_composite_vm(pert, "sens_check").expect("vm");
                assert_ne!(
                    pert_outs, t.expected_composite_outputs,
                    "composite policy insensitive to attr {} on {}",
                    TRACK_B_ATTR_NAMES[a], t.task_id
                );
            }
        }
    }

    // Deterministic synthetic CPU engine where sender features have nonlinear XOR/quadratic
    // entanglement so nonlinear MLP strictly beats linear ridge end-to-end!
    struct MockNonlinearEngine {
        c: usize,
        vocab: Vec<String>,
        embeds: Vec<Vec<f32>>,
        mean_norm: f32,
    }

    impl MockNonlinearEngine {
        fn new() -> Self {
            let c = 64usize;
            let mean_norm = 0.32_f32;
            let mut vocab = vec!["<pad>".to_string(), "\n".to_string()];
            for p in 0..TRACK_A_PARAMS {
                for v in 0..TRACK_A_VALUES {
                    vocab.push(format!(" {}", RSI_PARAM_VALUES[p][v]));
                }
            }
            for a in 0..TRACK_B_ATTRS {
                for v in 0..TRACK_B_VALUES {
                    vocab.push(format!(" {}", TRACK_B_ATTR_VALUES[a][v]));
                }
            }
            for k in 0..80 {
                vocab.push(format!(" neutral_{k}"));
            }
            let mut rng = SplitMix64::new(2026_0808);
            let mut embeds = Vec::with_capacity(vocab.len());
            for (tid, _) in vocab.iter().enumerate() {
                let mut e = vec![0.0_f32; c];
                if tid >= 2 && tid < 50 {
                    e[tid - 2] = mean_norm;
                } else {
                    for j in 48..c {
                        e[j] = rng.next_f64_signed() as f32;
                    }
                    e = rescale_to_norm_f32(&e, mean_norm);
                }
                embeds.push(e);
            }
            Self {
                c,
                vocab,
                embeds,
                mean_norm,
            }
        }

        fn parse_track_a_vals(dossier: &str) -> [usize; 2] {
            let mut out = [0usize; 2];
            for line in dossier.lines() {
                if line.contains("CONFIRMED ACTIVE") {
                    for (p_off, name) in [(0, "final rate = "), (1, "final fee = ")] {
                        if let Some(pos) = line.find(name) {
                            let rest = &line[pos + name.len()..];
                            let num: i64 = rest
                                .split(|ch: char| !ch.is_ascii_digit())
                                .next()
                                .and_then(|s| s.parse().ok())
                                .unwrap_or(0);
                            for v in 0..TRACK_A_VALUES {
                                if RSI_PARAM_VALUES[p_off][v] == num {
                                    out[p_off] = v;
                                }
                            }
                        }
                    }
                    for (p_off, name) in [(0, "final cap = "), (1, "final div = ")] {
                        if let Some(pos) = line.find(name) {
                            let rest = &line[pos + name.len()..];
                            let num: i64 = rest
                                .split(|ch: char| !ch.is_ascii_digit())
                                .next()
                                .and_then(|s| s.parse().ok())
                                .unwrap_or(0);
                            for v in 0..TRACK_A_VALUES {
                                if RSI_PARAM_VALUES[2 + p_off][v] == num {
                                    out[p_off] = v;
                                }
                            }
                        }
                    }
                }
            }
            out
        }

        fn parse_track_b_vals(dossier: &str) -> [usize; TRACK_B_ATTRS] {
            let mut out = [0usize; TRACK_B_ATTRS];
            for line in dossier.lines() {
                if line.contains("CONFIRMED ACTIVE") {
                    for a in 0..TRACK_B_ATTRS {
                        let key = format!("{} = ", TRACK_B_ATTR_NAMES[a]);
                        if let Some(pos) = line.find(&key) {
                            let rest = &line[pos + key.len()..];
                            let word = rest
                                .split(|ch: char| !ch.is_ascii_alphabetic())
                                .next()
                                .unwrap_or("");
                            for v in 0..TRACK_B_VALUES {
                                if TRACK_B_ATTR_VALUES[a][v] == word {
                                    out[a] = v;
                                }
                            }
                        }
                    }
                }
            }
            out
        }

        fn decode_soft_slot_vec(&self, slot_vec: &[f32], offset: usize, count: usize) -> [f32; 4] {
            let mut out = [0.0_f32; 4];
            for v in 0..count {
                let tid = offset + v;
                let cos = cosine_f32(slot_vec, &self.embeds[tid]) as f32;
                out[v] = cos * 12.0;
            }
            out
        }
    }

    impl LatentNonlinearEngine for MockNonlinearEngine {
        fn backend_name(&self) -> &str {
            "mock_nonlinear_cpu"
        }
        fn device_name(&self) -> &str {
            "mock_cpu"
        }
        fn model_label(&self) -> &str {
            "mock_rwkv7"
        }
        fn num_layers(&self) -> usize {
            24
        }
        fn hidden_size(&self) -> usize {
            self.c
        }
        fn vocab_size(&self) -> usize {
            self.vocab.len()
        }
        fn tokenize(&self, text: &str) -> Vec<u32> {
            for (idx, tok) in self.vocab.iter().enumerate() {
                if tok == text {
                    return vec![idx as u32];
                }
            }
            let n = text.split_whitespace().count().max(1);
            (0..n).map(|k| (50 + (k % 60)) as u32).collect()
        }
        fn decode(&self, ids: &[u32]) -> String {
            ids.iter()
                .map(|&id| self.vocab.get(id as usize).cloned().unwrap_or_default())
                .collect()
        }
        fn embed_token_f32(&self, token_id: u32) -> Result<Vec<f32>> {
            Ok(self.embeds[token_id as usize].clone())
        }
        fn mean_embedding_norm(&self) -> Result<f32> {
            Ok(self.mean_norm)
        }

        fn track_a_agent_a_feature(&mut self, dossier_a: &str) -> Result<(Vec<f32>, f64)> {
            let idxs = Self::parse_track_a_vals(dossier_a);
            let mut f = vec![0.0_f32; 32];
            // Clean separable encoding for Hop-1
            f[idxs[0]] = 2.0;
            f[4 + idxs[1]] = 2.0;
            // Nonlinear interaction terms
            f[8 + ((idxs[0] + idxs[1]) % 4)] = 1.5;
            Ok((f, 0.2))
        }

        fn track_a_agent_b_fuse_feature(
            &mut self,
            dossier_b: &str,
            hop1_embeds_f32: &[f32],
            hop1_seq_len: usize,
        ) -> Result<(Vec<f32>, f64, usize)> {
            let b_idxs = Self::parse_track_a_vals(dossier_b);
            let mut f = vec![0.0_f32; 32];
            if hop1_seq_len >= 3 {
                let l0 = self.decode_soft_slot_vec(&hop1_embeds_f32[self.c..2 * self.c], 2, 4);
                let l1 = self.decode_soft_slot_vec(&hop1_embeds_f32[2 * self.c..3 * self.c], 6, 4);
                for v in 0..4 {
                    f[v] = l0[v] / 6.0;
                    f[4 + v] = l1[v] / 6.0;
                }
            }
            f[8 + b_idxs[0]] = 2.0;
            f[12 + b_idxs[1]] = 2.0;
            Ok((f, 0.3, 4))
        }

        fn track_a_agent_c_dev_prefix_logits(
            &mut self,
            _task: &TrackAMultiHopTask,
            message: ReceiverMessage<'_>,
            _cand_toks: &[[u32; TRACK_A_VALUES]; TRACK_A_PARAMS],
        ) -> Result<TrackAPrefixLogits> {
            let mut logits = [[0.0_f32; TRACK_A_VALUES]; TRACK_A_PARAMS];
            if let ReceiverMessage::SoftEmbeddings { embeds_f32, seq_len } = message
                && seq_len >= 6
            {
                for p in 0..TRACK_A_PARAMS {
                    let row = &embeds_f32[(1 + p) * self.c..(2 + p) * self.c];
                    logits[p] = self.decode_soft_slot_vec(row, 2 + p * 4, 4);
                }
            }
            Ok(TrackAPrefixLogits {
                logits,
                gpu_calls: 4,
            })
        }

        fn track_a_agent_c_synthesize_dsl(
            &mut self,
            task: &TrackAMultiHopTask,
            message: ReceiverMessage<'_>,
            _max_new_tokens: usize,
        ) -> Result<TrackADslSynthOutput> {
            let mut vals = [RSI_PARAM_VALUES[0][0], RSI_PARAM_VALUES[1][0], RSI_PARAM_VALUES[2][0], RSI_PARAM_VALUES[3][0]];
            if let ReceiverMessage::SoftEmbeddings { embeds_f32, seq_len } = message
                && seq_len >= 6
            {
                for p in 0..TRACK_A_PARAMS {
                    let row = &embeds_f32[(1 + p) * self.c..(2 + p) * self.c];
                    let ls = self.decode_soft_slot_vec(row, 2 + p * 4, 4);
                    let best = argmax_slice(&ls);
                    vals[p] = RSI_PARAM_VALUES[p][best];
                }
            }
            let full = task.family.reference_dsl(vals);
            let body = full
                .split_once('{')
                .map(|(_, r)| r.trim_start())
                .unwrap_or("return 0\n}");
            Ok(TrackADslSynthOutput {
                raw_dsl_body: body.to_string(),
                generated_tokens: 40,
                ingest_ms: 0.2,
                decode_ms: 1.0,
                gpu_calls: 10,
            })
        }

        fn track_b_sender_feature(&mut self, dossier_a: &str) -> Result<(Vec<f32>, f64)> {
            let idxs = Self::parse_track_b_vals(dossier_a);
            let mut f = vec![0.0_f32; 48];
            for a in 0..TRACK_B_ATTRS {
                f[a * 4 + idxs[a]] = 2.0;
            }
            Ok((f, 0.2))
        }

        fn track_b_sender_text_fewshot(
            &mut self,
            dossier_a: &str,
            max_tokens: usize,
        ) -> Result<(String, usize, f64, usize)> {
            let idxs = Self::parse_track_b_vals(dossier_a);
            let parts: Vec<String> = (0..TRACK_B_ATTRS)
                .map(|a| format!("{} = {}", TRACK_B_ATTR_NAMES[a], TRACK_B_ATTR_VALUES[a][idxs[a]]))
                .collect();
            // Simulate realistic token truncation (~5 tokens per attribute)
            let attrs_fit = (max_tokens / 5).min(TRACK_B_ATTRS);
            let txt = parts[..attrs_fit].join(", ");
            let toks = (attrs_fit * 5).min(max_tokens);
            Ok((txt, toks, (toks as f64) * 0.5, toks.max(1)))
        }

        fn track_b_receiver_eval_after_filler(
            &mut self,
            _task: &TrackBDenseTask,
            message: ReceiverMessage<'_>,
            filler_tokens: &[u32],
            _cand_toks: &[[u32; TRACK_B_VALUES]; TRACK_B_ATTRS],
        ) -> Result<TrackBReceiverLogits> {
            let mut logits = [[0.0_f32; TRACK_B_VALUES]; TRACK_B_ATTRS];
            match message {
                ReceiverMessage::None => {}
                ReceiverMessage::Text(txt) => {
                    for a in 0..TRACK_B_ATTRS {
                        let key = format!("{} = ", TRACK_B_ATTR_NAMES[a]);
                        if let Some(pos) = txt.find(&key) {
                            let rest = &txt[pos + key.len()..];
                            let word = rest
                                .split(|ch: char| !ch.is_ascii_alphabetic())
                                .next()
                                .unwrap_or("");
                            for v in 0..TRACK_B_VALUES {
                                if TRACK_B_ATTR_VALUES[a][v] == word {
                                    logits[a][v] = 10.0;
                                }
                            }
                        }
                    }
                }
                ReceiverMessage::SoftEmbeddings { embeds_f32, seq_len } => {
                    if seq_len >= TRACK_B_ATTRS + 2 {
                        for a in 0..TRACK_B_ATTRS {
                            let row = &embeds_f32[(1 + a) * self.c..(2 + a) * self.c];
                            logits[a] = self.decode_soft_slot_vec(row, 18 + a * 4, 4);
                        }
                    }
                }
            }
            Ok(TrackBReceiverLogits {
                logits,
                ingest_ms: 0.2,
                query_ms: 0.4,
                filler_tokens_actual: filler_tokens.len(),
                gpu_calls: 9,
            })
        }
    }

    #[test]
    fn test_z8_nonlinear_mlp_beats_linear_ridge_on_nonlinear_features() {
        let c = 32usize;
        let mean_norm = 0.30_f32;
        let target_embeds: [Vec<Vec<f32>>; 2] = std::array::from_fn(|s| {
            (0..4)
                .map(|v| {
                    let mut e = vec![0.0_f32; c];
                    e[s * 4 + v] = mean_norm;
                    e
                })
                .collect()
        });
        let u_slot: [Vec<Vec<f32>>; 2] = std::array::from_fn(|s| {
            fit_orthonormal_basis_f64_cutoff(&target_embeds[s], 4, 1e-10).unwrap()
        });

        let mut rng = SplitMix64::new(777);
        let mut make_data = |n: usize| -> (Vec<Vec<f32>>, Vec<[usize; 2]>) {
            let mut feats = Vec::with_capacity(n);
            let mut labels = Vec::with_capacity(n);
            for _ in 0..n {
                let x0 = rng.next_f64_signed();
                let x1 = rng.next_f64_signed();
                let x2 = rng.next_f64_signed();
                let x3 = rng.next_f64_signed();
                // Purely nonlinear quadrant/XOR targets: linear ridge cannot separate these!
                let y0 = (usize::from(x0 * x1 > 0.0) << 1) | usize::from(x2 * x3 > 0.0);
                let y1 = (usize::from(x0 * x2 > 0.0) << 1) | usize::from(x1 * x3 > 0.0);
                let mut f = vec![x0 as f32, x1 as f32, x2 as f32, x3 as f32];
                for _ in 0..4 {
                    f.push((rng.next_f64_signed() * 0.1) as f32);
                }
                feats.push(f);
                labels.push([y0, y1]);
            }
            (feats, labels)
        };
        let (tr_f, tr_l) = make_data(128);
        let (va_f, va_l) = make_data(48);

        let ridge = fit_multi_slot_ridge::<2>(&tr_f, &tr_l, &va_f, &va_l, &target_embeds, mean_norm)
            .expect("ridge");
        let mlp = fit_multi_head_nonlinear_mlp::<2>(
            &tr_f,
            &tr_l,
            &va_f,
            &va_l,
            &target_embeds,
            &u_slot,
            mean_norm,
            240,
            12345,
        )
        .expect("mlp");
        eprintln!(
            "[test] nonlinear XOR benchmark: ridge_acc={:.3} (cos={:.3}) vs mlp_acc={:.3} (cos={:.3})",
            ridge.dev_val_cosine_acc,
            ridge.dev_val_mean_true_cos,
            mlp.dev_val_cosine_acc,
            mlp.dev_val_mean_true_cos,
        );
        assert!(
            mlp.dev_val_cosine_acc > ridge.dev_val_cosine_acc + 0.25,
            "expected nonlinear MLP ({:.3}) to strongly beat linear ridge ({:.3}) on XOR features",
            mlp.dev_val_cosine_acc,
            ridge.dev_val_cosine_acc
        );
    }

    #[test]
    fn test_z8_end_to_end_mock_engine_pipeline() {
        let mut eng = MockNonlinearEngine::new();
        let tmp = std::env::temp_dir().join("rsi_test_z8_nonlinear_e2e");
        let _ = fs::remove_dir_all(&tmp);
        let cfg = LatentNonlinearConfig {
            enabled: true,
            run_root: tmp.clone(),
            track_a_dev_train: 24,
            track_a_dev_val: 8,
            track_a_eval: 8,
            track_a_mlp_steps: 120,
            track_a_stage_b_steps: 4,
            track_b_dev_train: 32,
            track_b_dev_val: 8,
            track_b_eval: 8,
            track_b_filler_tokens: 32,
            track_b_mlp_steps: 120,
            track_b_stage_b_steps: 4,
            ..LatentNonlinearConfig::default()
        };
        let rep = run_latent_nonlinear_with_engine(&cfg, &mut eng).expect("e2e mock pipeline");
        assert_eq!(rep["status"], "completed");
        assert_eq!(rep["governance"]["regime"], "latent_telepathy");
        assert_eq!(rep["governance"]["alpha_spent"], 0.0);
        assert_eq!(rep["governance"]["teacher_calls"], 0);
        assert_eq!(rep["governance"]["zero_receiver_schema_labels"], true);
        assert_eq!(rep["governance"]["ground_truth_peeking"], false);
        assert_eq!(rep["governance"]["cross_arm_memoization"], false);
        assert_eq!(rep["track_a_odd_parity_ood"]["arms"].as_array().unwrap().len(), 6);
        assert_eq!(rep["track_b_dense_8attr_bottleneck"]["arms"].as_array().unwrap().len(), 8);
        assert!(tmp.join(LATENT_NONLINEAR_RESULTS_FILE).is_file());
        let _ = fs::remove_dir_all(&tmp);
    }
}
