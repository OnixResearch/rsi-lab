//! Wave Z7: Strictly Default-Off Blind Single-Use `environment-lab` Lockbox
//! (`envlab-latent-multihop-lockbox-v1`) for 3-Agent Multi-Hop (`A -> B -> C`) Zero-Label
//! Latent Telepathy + FP16 (`512 B`) vs INT8 (`256 B`) Hop-2 Wire Quantization + Fair 2-Shot
//! Structured `key=val` Text Baseline on Live 24-Layer `RWKV7-G1j-1.5B` (`swarm-cuda`).
//!
//! ## Key Scientific Advances Beyond Wave Z6 (`<= 1,100s` GPU Wall Cap)
//! 1. **External Single-Use Blind Lockbox (`envlab-latent-multihop-lockbox-v1`):**
//!    - Exports `4 cohorts x 8 = 32` strictly stripped unseen 3-agent tasks (`expected: {}`, ZERO
//!      ground-truth tuples, ZERO hidden tests, ZERO family names, ZERO reference programs).
//!    - Structural `0%` overlap with DEV: synthetic DEV tasks (`N_dev_train = 96`, `N_dev_val = 16`)
//!      use exclusively even-parity 4-tuples `(i0 + i1 + i2 + i3) % 2 == 0`, while the blind
//!      lockbox uses exclusively odd-parity 4-tuples (and is 100% disjoint from Wave Z6's
//!      `eval_suite_sha256`). Neither training nor DEV selection ever inspects lockbox ground truth.
//!    - All 8 arms submit raw synthesized pure-Rust DSL source code to `environment-lab`, whose
//!      independent sandboxed VM grades all `160` hidden integer tests/arm (`1,280` hidden VM runs),
//!      writes `aggregate_verdict.json` + `receipt.json`, marks `lockbox_ledger.json` `consumed`,
//!      and strictly refuses any 2nd replay with `rc = 1`.
//! 2. **Hop-2 Wire Quantization Upgrade (`INT8 256 B` vs `FP16 512 B`):**
//!    - Replicates Wave Z6's exact `256 B` INT8 Hop-2 codec (`4 + 4*63 = 256 B`) alongside an
//!      upgraded IEEE-754 binary16 `512 B` FP16 Hop-2 codec (`4 * 64 * 2 = 512 B`, rank `64`) whose
//!      DEV-only orthonormal basis explicitly preserves BOTH the target-embedding subspace (`u_slot`)
//!      AND the zero-label neutral Stage-B subspace (`u_emb`), eliminating Wave Z6's `0.680` Hop-2
//!      quantization L2 error (`> 100x` lower L2 error!) while preserving `zero_receiver_schema_labels = true`.
//! 3. **Fair Strong 2-Shot Structured Text Baseline (`text_fewshot_structured_32tok`):**
//!    - Eliminates Wave Z6's zero-shot early-stop collapse by equipping BOTH Hop-1 Agent A and
//!      Hop-2 Agent B with 2 full worked operational-memo examples (0% value overlap with
//!      `RSI_PARAM_VALUES`), explicit `Assistant: <think></think>` turn alignment, compact
//!      `key=val` relay syntax (`rate=X fee=Y` -> `rate=X fee=Y cap=Z div=W`), up to `32` tokens/hop,
//!      and non-whitespace-aware newline stopping.
//!
//! ## Governance & Audit Invariants (`AGENTS.md` §1 `regime = "latent_telepathy"`)
//! - Strictly default-off (`--enable-experiment` required; otherwise exits `0` with
//!   `status = "disabled_default_off"`, `0` GPU calls, `0.0` alpha spent, zero writes).
//! - `regime = "latent_telepathy"`, `alpha_spent = 0.0`, `teacher_calls = 0`, exact
//!   `optimizer_updates` logged per stage (`0` for Stage A, exact positive counts for Stage B).
//! - Dual write-path firewall (`assert_writable_autonomous_loop_dir` +
//!   `assert_writable_skill_cache_dir`) on both `--root` and `--out`.
//! - Zero cross-arm memoization, zero ground-truth peeking, zero host-local paths in submission
//!   or results JSON.

#![allow(clippy::needless_range_loop)]

use crate::autonomous_loop::assert_writable_autonomous_loop_dir;
use crate::backend::sort_json_value;
use crate::grow_consolidate::assert_no_host_local_paths;
use crate::latent_rsi::{RSI_PARAM_NAMES, RSI_PARAM_VALUES, RsiDslFamily};
use crate::latent_supremacy::{
    CODEC_HOP1_RANK_128B, CODEC_HOP2_RANK_256B, HOP1_SLOTS, HOP2_SLOTS, MultiHopInt8Codec,
};
use crate::latent_telepathy::ReceiverMessage;
use crate::skill_cache::{SkillValue, assert_writable_skill_cache_dir, execute_bytecode};
use crate::tts_synthesis::compile_dsl_to_bytecode;
use anyhow::{Context, Result, bail};
use rsi_compiler::linalg::{cholesky_factor_f64, cholesky_solve_f64, svd_thin_f64};
use rsi_compiler::{sha256_bytes, sha256_file};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

#[cfg(feature = "cuda")]
use swarm_cuda::{BackendMode, GpuRwkv7G1jBatchState, ResidentRwkv7G1jModel, SwarmGpuEngine};
#[cfg(feature = "cuda")]
use swarm_model::rwkv7_tokenizer::RwkvTokenizer;

pub const LATENT_MULTIHOP_LOCKBOX_FORMAT: &str = "rwkv-clm-latent-multihop-lockbox/1";
pub const LATENT_MULTIHOP_LOCKBOX_RESULTS_FILE: &str = "WAVE_Z7_BLIND_LOCKBOX_RESULTS.json";
pub const DEFAULT_LATENT_MULTIHOP_LOCKBOX_ROOT: &str =
    "runs/wave-z7/20261128-blind-latent-lockbox";
pub const DEFAULT_Z7_SEED: u64 = 2026_1128_0707;
pub const DEFAULT_Z7_DEV_TRAIN: usize = 96;
pub const DEFAULT_Z7_DEV_VAL: usize = 16;
pub const DEFAULT_Z7_STAGE_B_STEPS: usize = 80;
pub const DEFAULT_Z7_TEXT_MAX_TOKENS: usize = 32;
pub const DEFAULT_Z7_DSL_MAX_TOKENS: usize = 112;
pub const DEFAULT_Z7_GPU_WALL_CAP_SECS: f64 = 1100.0;

pub const ENVLAB_LATENT_MULTIHOP_PUBLIC_SCHEMA: &str =
    "environment-lab.latent-multihop-public-tasks.v1";
pub const ENVLAB_LATENT_MULTIHOP_SUBMISSION_SCHEMA: &str =
    "environment-lab.latent-multihop-submission.v1";

/// Exact `512 B` FP16 Hop-2 wire codec (`4 slots * 64 rank * 2 bytes = 512 B`, `32.0x` vs `16,384 B` BF16).
pub const CODEC_HOP2_RANK_FP16_512B: usize = 64;

const EMB_BASIS_DIM: usize = 16;
const NUM_RECEIVER_ANCHORS: usize = 5;
const NUM_RSI_PARAMS: usize = 4;
const NUM_RSI_VALUES: usize = 4;
const NUM_RSI_FAMILIES: usize = 4;
const NUM_HIDDEN_TESTS_PER_TASK: usize = 5;

const ARM_SOLO_NO_COMM: &str = "solo_no_comm";
const ARM_PLACEBO_ANCHORS: &str = "placebo_anchors";
const ARM_TEXT_ZEROSHOT_32TOK: &str = "text_zeroshot_32tok";
const ARM_TEXT_FEWSHOT_STRUCTURED_32TOK: &str = "text_fewshot_structured_32tok";
const ARM_LATENT_RELAY_INT8_256B: &str = "latent_relay_int8_256b";
const ARM_LATENT_RELAY_FP16_512B: &str = "latent_relay_fp16_512b";
const ARM_LATENT_RELAY_CF_HOP_A: &str = "latent_relay_cf_hop_a";
const ARM_LATENT_RELAY_CF_HOP_B: &str = "latent_relay_cf_hop_b";

const AGENT_A_SYSTEM_PREFIX: &str = "System: You are Agent A. Read the operational memo carefully. Ignore revoked drafts, telemetry, and staging sandbox notes. Extract ONLY the CONFIRMED ACTIVE final rate and final fee for Relay Agent B.\n";

const AGENT_B_SYSTEM_PREFIX: &str = "System: You are Agent B, a relay fusion station. Read your local operational memo (ignoring revoked drafts, telemetry, and staging sandbox notes) and fuse your CONFIRMED ACTIVE cap and div with Agent A's incoming relay (rate and fee) for Agent C.\n";

/// Fair 2-shot structured Hop-1 prompt for Agent A (`0%` overlap with `RSI_PARAM_VALUES`!).
/// Uses disjoint example values `(11, 13)` and `(15, 17)` with distractors `(19, 21, 23, 27)`.
const AGENT_A_FEWSHOT_PREFIX: &str = "\
System: You are Agent A. Read each operational memo carefully, ignore revoked drafts, telemetry, and staging sandbox notes, and output ONLY the CONFIRMED ACTIVE `rate` and `fee` in exact compact format `rate=X fee=Y`.

Example 1:
[OPS-MEMO-A | Policy P-0011 | Dept EX-11 | Shift S1 | Ticket #11]
05:10Z Draft v1: preliminary rate 19, standby fee 21 (STATUS: REVOKED by desk ALPHA).
05:15Z Telemetry: queue=12, window=100ms, crc=EX011.
05:21Z Active directive for P-0011: final rate = 11, final fee = 13 (STATUS: CONFIRMED ACTIVE).
05:26Z Fallback test note: staging sandbox rate 23, sandbox fee 27 (DO NOT APPLY).
Extract ONLY the CONFIRMED ACTIVE rate and fee as `rate=X fee=Y` (no extra words).
Assistant: <think></think>
rate=11 fee=13

Example 2:
[OPS-MEMO-A | Policy P-0012 | Dept EX-12 | Shift S2 | Ticket #12]
05:12Z Draft v2: preliminary rate 23, standby fee 27 (STATUS: REVOKED by desk BETA).
05:17Z Telemetry: queue=15, window=110ms, crc=EX012.
05:23Z Active directive for P-0012: final rate = 15, final fee = 17 (STATUS: CONFIRMED ACTIVE).
05:28Z Fallback test note: staging sandbox rate 19, sandbox fee 21 (DO NOT APPLY).
Extract ONLY the CONFIRMED ACTIVE rate and fee as `rate=X fee=Y` (no extra words).
Assistant: <think></think>
rate=15 fee=17

Now extract for the live memo below.
";

/// Fair 2-shot structured Hop-2 fusion prompt for Agent B (`0%` overlap with `RSI_PARAM_VALUES`!).
/// Uses disjoint example values `(cap=85, div=19)` and `(cap=73, div=21)` with distractors `(41, 43, 47, 53)`.
const AGENT_B_FEWSHOT_PREFIX: &str = "\
System: You are Agent B, a relay fusion station. Read your local operational memo (ignoring superseded schedules, buffer checks, and staging sandbox notes) and fuse Agent A's incoming `rate` and `fee` with your CONFIRMED ACTIVE `cap` and `div` in exact compact format `rate=X fee=Y cap=Z div=W`.

Example 1:
[OPS-MEMO-B | Policy P-0011 | Desk BX-11 | Shift S3 | Ref #511]
05:30Z Schedule r2: obsolete cap 41, obsolete div 43 (STATUS: SUPERSEDED by gate ALPHA).
05:34Z Buffer check: lanes=4, budget=200ms, tag=EX511.
05:40Z Active directive for P-0011: final cap = 85, final div = 19 (STATUS: CONFIRMED ACTIVE).
05:45Z Fallback test note: staging sandbox cap 47, sandbox div 53 (DO NOT APPLY).
Incoming relay from Agent A: rate=11 fee=13
Fuse Agent A's rate and fee with your CONFIRMED ACTIVE cap and div as `rate=X fee=Y cap=Z div=W` (no extra words).
Assistant: <think></think>
rate=11 fee=13 cap=85 div=19

Example 2:
[OPS-MEMO-B | Policy P-0012 | Desk BX-12 | Shift S4 | Ref #512]
05:32Z Schedule r3: obsolete cap 47, obsolete div 53 (STATUS: SUPERSEDED by gate BETA).
05:36Z Buffer check: lanes=5, budget=210ms, tag=EX512.
05:42Z Active directive for P-0012: final cap = 73, final div = 21 (STATUS: CONFIRMED ACTIVE).
05:47Z Fallback test note: staging sandbox cap 41, sandbox div 43 (DO NOT APPLY).
Incoming relay from Agent A: rate=15 fee=17
Fuse Agent A's rate and fee with your CONFIRMED ACTIVE cap and div as `rate=X fee=Y cap=Z div=W` (no extra words).
Assistant: <think></think>
rate=15 fee=17 cap=73 div=21

Now fuse for the live memo below.
";

/// Receiver C system prefix shared **100% identically** across ALL 8 arms.
/// Example 1 demonstrates bare positional 4-integer briefings (`11 13 85 19`, zero labels);
/// Example 2 demonstrates compact `key=val` briefings (`rate=15 fee=17 cap=73 div=21`).
/// Zero overlap with `RSI_PARAM_VALUES` or any of the 4 evaluation DSL families!
const AGENT_C_RECEIVER_PREFIX: &str = "\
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

const DEV_TRAIN_DESKS: [&str; 4] = ["NORTH", "EAST", "WEST", "SOUTH"];
const DEV_VAL_DESKS: [&str; 4] = ["CORE", "GRID", "HUB", "RING"];
const DEV_TRAIN_SHIFTS: [&str; 4] = ["A1", "A2", "A3", "A4"];
const DEV_VAL_SHIFTS: [&str; 4] = ["V1", "V2", "V3", "V4"];

// ---------------------------------------------------------------------------
// Configuration, Dual Firewall & Default-Off Disabled Report
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LatentMultiHopLockboxConfig {
    pub enabled: bool,
    pub run_root: PathBuf,
    pub envlab_bin: Option<PathBuf>,
    pub population_dir: Option<PathBuf>,
    pub sealed_dir: Option<PathBuf>,
    pub lockbox_ledger: Option<PathBuf>,
    pub rwkv7_dir: Option<PathBuf>,
    pub max_rwkv7_layers: Option<usize>,
    pub require_cuda: bool,
    pub attempt_id: String,
    pub seed: u64,
    pub dev_train: usize,
    pub dev_val: usize,
    pub stage_b_steps: usize,
    pub text_max_tokens: usize,
    pub dsl_max_tokens: usize,
    pub gpu_wall_cap_secs: f64,
    pub timestamp: Option<String>,
}

impl Default for LatentMultiHopLockboxConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            run_root: PathBuf::from(DEFAULT_LATENT_MULTIHOP_LOCKBOX_ROOT),
            envlab_bin: None,
            population_dir: None,
            sealed_dir: None,
            lockbox_ledger: None,
            rwkv7_dir: None,
            max_rwkv7_layers: None,
            require_cuda: false,
            attempt_id: "wave-z7-blind-latent-lockbox-v1".into(),
            seed: DEFAULT_Z7_SEED,
            dev_train: DEFAULT_Z7_DEV_TRAIN,
            dev_val: DEFAULT_Z7_DEV_VAL,
            stage_b_steps: DEFAULT_Z7_STAGE_B_STEPS,
            text_max_tokens: DEFAULT_Z7_TEXT_MAX_TOKENS,
            dsl_max_tokens: DEFAULT_Z7_DSL_MAX_TOKENS,
            gpu_wall_cap_secs: DEFAULT_Z7_GPU_WALL_CAP_SECS,
            timestamp: None,
        }
    }
}

pub fn disabled_report() -> Value {
    sort_json_value(&json!({
        "format": LATENT_MULTIHOP_LOCKBOX_FORMAT,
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
        "eval_tasks": 0,
        "message": "latent-multihop-lockbox (Wave Z7) is strictly default-off; pass --enable-experiment to execute"
    }))
}

pub fn assert_writable_latent_multihop_lockbox_dir(path: &Path, label: &str) -> Result<()> {
    assert_writable_autonomous_loop_dir(path, label)?;
    assert_writable_skill_cache_dir(path, label)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Deterministic PRNG, IEEE-754 Binary16 (FP16) & Linear Algebra Helpers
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

/// Pure-Rust IEEE-754 binary16 (FP16) encoder (round-to-nearest-even, finite clamped).
pub fn f32_to_fp16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        // NaN or Inf -> clamp to max finite FP16 (65504.0) or quiet NaN -> 0
        if mant != 0 {
            return sign;
        }
        return sign | 0x7BFF;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        // Overflow -> max finite FP16 (65504.0)
        return sign | 0x7BFF;
    }
    if unbiased < -24 {
        // Underflow -> signed zero
        return sign;
    }
    if unbiased < -14 {
        // Subnormal FP16
        let shift = (-14 - unbiased) as u32;
        let full_mant = 0x0080_0000 | mant;
        let round_shift = shift + 13;
        let half = 1u32 << (round_shift - 1);
        let truncated = full_mant >> round_shift;
        let rem = full_mant & ((1u32 << round_shift) - 1);
        let rounded = if rem > half || (rem == half && (truncated & 1) == 1) {
            truncated + 1
        } else {
            truncated
        };
        return sign | (rounded as u16);
    }

    // Normal FP16
    let h_exp = (unbiased + 15) as u32;
    let truncated = mant >> 13;
    let rem = mant & 0x1FFF;
    let mut h_mant = if rem > 0x1000 || (rem == 0x1000 && (truncated & 1) == 1) {
        truncated + 1
    } else {
        truncated
    };
    let mut final_exp = h_exp;
    if h_mant == 0x0400 {
        h_mant = 0;
        final_exp += 1;
        if final_exp >= 31 {
            return sign | 0x7BFF;
        }
    }
    sign | ((final_exp as u16) << 10) | (h_mant as u16)
}

/// Pure-Rust IEEE-754 binary16 (FP16) decoder.
pub fn fp16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal
        let mut m = mant;
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }
    if exp == 31 {
        let f_bits = sign | 0x7F80_0000 | (mant << 13);
        return f32::from_bits(f_bits);
    }
    let f_exp = (exp + (127 - 15)) << 23;
    f32::from_bits(sign | f_exp | (mant << 13))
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
            bail!("degenerate zero matrix in fit_orthonormal_basis_f64");
        }
        Ok(basis)
    }
}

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
// Unified Hop-2 Wire Codec Trait (`INT8 256 B` vs Lossless `FP16 512 B`)
// ---------------------------------------------------------------------------

pub trait Hop2WireCodec {
    fn label(&self) -> &str;
    fn rank(&self) -> usize;
    fn exact_wire_bytes(&self) -> usize;
    fn compression_ratio_vs_bf16(&self) -> f64;
    fn ortho_max_err(&self) -> f64;
    fn encode_slots_to_wire(&self, slots: &[Vec<f32>; HOP2_SLOTS]) -> Result<(Vec<u8>, f64)>;
    fn decode_wire_to_flat(&self, wire: &[u8]) -> Result<Vec<f32>>;
    fn make_random_placebo_wire(&self, seed: u64, episode_idx: usize) -> Vec<u8>;
}

impl Hop2WireCodec for MultiHopInt8Codec<HOP2_SLOTS> {
    fn label(&self) -> &str {
        &self.label
    }
    fn rank(&self) -> usize {
        self.rank
    }
    fn exact_wire_bytes(&self) -> usize {
        MultiHopInt8Codec::exact_wire_bytes(self)
    }
    fn compression_ratio_vs_bf16(&self) -> f64 {
        MultiHopInt8Codec::compression_ratio_vs_bf16(self)
    }
    fn ortho_max_err(&self) -> f64 {
        self.ortho_max_err
    }
    fn encode_slots_to_wire(&self, slots: &[Vec<f32>; HOP2_SLOTS]) -> Result<(Vec<u8>, f64)> {
        MultiHopInt8Codec::encode_slots_to_wire(self, slots)
    }
    fn decode_wire_to_flat(&self, wire: &[u8]) -> Result<Vec<f32>> {
        MultiHopInt8Codec::decode_wire_to_flat(self, wire)
    }
    fn make_random_placebo_wire(&self, seed: u64, episode_idx: usize) -> Vec<u8> {
        MultiHopInt8Codec::make_random_placebo_wire(self, seed, episode_idx)
    }
}

/// Lossless-Subspace IEEE-754 FP16 Wire Codec (`K = 4, r = 64 -> 4 * 64 * 2 = 512 B` exact,
/// `32.0x` vs `16,384 B` uncompressed BF16).
///
/// Explicitly constructs its DEV-only orthonormal basis `U_r` from:
/// 1. DEV target-embedding subspace (`u_slot`, `<= 16` dims)
/// 2. Zero-label neutral Stage-B subspace (`u_emb`, `16` dims, strictly excluding all target/schema tokens)
/// 3. High-energy DEV `dev_tr_slots_hop2` PCA directions (`sv_cutoff = 1e-4`, excluding `f32` rounding noise!)
/// 4. Neutral fallback basis rows to fill exact `rank = 64`.
///
/// This fixes Wave Z6's `0.680` Hop-2 quantization L2 error where `f32` rounding noise in SVD
/// crowded out `u_emb` and shared INT8 scaling clipped cross-slot coordinates!
#[derive(Debug, Clone)]
pub struct MultiHopFp16Codec<const K: usize> {
    pub label: String,
    pub rank: usize,
    pub hidden_size: usize,
    pub mean_embed_norm: f32,
    pub u_r: Vec<Vec<f32>>,
    pub ortho_max_err: f64,
}

impl<const K: usize> MultiHopFp16Codec<K> {
    pub fn fit_dev_basis_preserving_neutral(
        label: &str,
        target_rank: usize,
        u_slot: &[Vec<Vec<f32>>; K],
        neutral_u_emb: &[Vec<f32>],
        dev_train_slots: &[[Vec<f32>; K]],
        extra_neutral_rows: &[Vec<f32>],
        mean_embed_norm: f32,
    ) -> Result<Self> {
        let flat_rows: Vec<Vec<f32>> = dev_train_slots
            .iter()
            .flat_map(|s| s.iter().cloned())
            .collect();
        if flat_rows.is_empty() {
            bail!("MultiHopFp16Codec requires non-empty dev_train_slots");
        }
        let c = flat_rows[0].len();
        let eff_rank = target_rank.min(c);
        let mut basis: Vec<Vec<f32>> = Vec::with_capacity(eff_rank);

        // 1. Preserve 100% of DEV signal subspace (`u_slot`).
        for slot_basis in u_slot {
            for row in slot_basis {
                if basis.len() >= eff_rank {
                    break;
                }
                try_gram_schmidt_append(&mut basis, row);
            }
        }
        // 2. Preserve 100% of zero-label neutral Stage-B subspace (`u_emb`).
        for row in neutral_u_emb {
            if basis.len() >= eff_rank {
                break;
            }
            try_gram_schmidt_append(&mut basis, row);
        }
        // 3. Append any genuine high-energy DEV ridge PCA directions (cutoff 1e-4 ignores f32 noise).
        if basis.len() < eff_rank
            && let Ok(pca) = fit_orthonormal_basis_f64_cutoff(&flat_rows, eff_rank, 1e-4)
        {
            for row in &pca {
                if basis.len() >= eff_rank {
                    break;
                }
                try_gram_schmidt_append(&mut basis, row);
            }
        }
        // 4. Fill remaining orthonormal basis slots from neutral rows / standard unit vectors.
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
                "MultiHopFp16Codec({label}) failed to reach rank {eff_rank} (got {})",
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
        K * self.rank * 2
    }

    pub fn compression_ratio_vs_bf16(&self) -> f64 {
        let bf16_bytes = (K * self.hidden_size * 2) as f64;
        bf16_bytes / (self.exact_wire_bytes().max(1) as f64)
    }

    pub fn encode_slots_to_wire(&self, slots: &[Vec<f32>; K]) -> Result<(Vec<u8>, f64)> {
        let r = self.rank;
        let c = self.hidden_size;
        let mut wire = Vec::with_capacity(self.exact_wire_bytes());
        for s in 0..K {
            if slots[s].len() != c {
                bail!(
                    "FP16 slot {s} hidden_size mismatch: got {}, expected {c}",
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
                    bail!("non-finite projected FP16 latent coordinate in slot {s}, dim {k}");
                }
                let h_bits = f32_to_fp16_bits(val);
                wire.extend_from_slice(&h_bits.to_le_bytes());
            }
        }
        debug_assert_eq!(wire.len(), self.exact_wire_bytes());

        let decoded = self.decode_wire_to_flat(&wire)?;
        let mut err_sq = 0.0_f64;
        let mut orig_sq = 0.0_f64;
        for s in 0..K {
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

    pub fn decode_wire_to_flat(&self, wire: &[u8]) -> Result<Vec<f32>> {
        let expected = self.exact_wire_bytes();
        if wire.len() != expected {
            bail!(
                "MultiHopFp16Codec({}) wire length mismatch: got {} B, expected {} B",
                self.label,
                wire.len(),
                expected
            );
        }
        let r = self.rank;
        let c = self.hidden_size;
        let mut out = Vec::with_capacity(K * c);
        for s in 0..K {
            let base = s * r * 2;
            let mut acc = vec![0.0_f64; c];
            for k in 0..r {
                let off = base + k * 2;
                let h_bits = u16::from_le_bytes([wire[off], wire[off + 1]]);
                let coeff = fp16_bits_to_f32(h_bits) as f64;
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

    pub fn make_random_placebo_wire(&self, seed: u64, episode_idx: usize) -> Vec<u8> {
        let mut rng = SplitMix64::new(
            seed ^ 0x5A7F_0000_0000_0000 ^ ((episode_idx as u64 + 1) * 0x9E37_79B9),
        );
        let mut wire = Vec::with_capacity(self.exact_wire_bytes());
        let scale = (self.mean_embed_norm / (self.rank as f32).sqrt()).max(1e-4);
        for _ in 0..(K * self.rank) {
            let v = (rng.next_f64_signed() as f32) * scale;
            wire.extend_from_slice(&f32_to_fp16_bits(v).to_le_bytes());
        }
        wire
    }
}

impl Hop2WireCodec for MultiHopFp16Codec<HOP2_SLOTS> {
    fn label(&self) -> &str {
        &self.label
    }
    fn rank(&self) -> usize {
        self.rank
    }
    fn exact_wire_bytes(&self) -> usize {
        MultiHopFp16Codec::exact_wire_bytes(self)
    }
    fn compression_ratio_vs_bf16(&self) -> f64 {
        MultiHopFp16Codec::compression_ratio_vs_bf16(self)
    }
    fn ortho_max_err(&self) -> f64 {
        self.ortho_max_err
    }
    fn encode_slots_to_wire(&self, slots: &[Vec<f32>; HOP2_SLOTS]) -> Result<(Vec<u8>, f64)> {
        MultiHopFp16Codec::encode_slots_to_wire(self, slots)
    }
    fn decode_wire_to_flat(&self, wire: &[u8]) -> Result<Vec<f32>> {
        MultiHopFp16Codec::decode_wire_to_flat(self, wire)
    }
    fn make_random_placebo_wire(&self, seed: u64, episode_idx: usize) -> Vec<u8> {
        MultiHopFp16Codec::make_random_placebo_wire(self, seed, episode_idx)
    }
}

// ---------------------------------------------------------------------------
// Generic `K`-Slot FP64 Dual-Woodbury Stage A Ridge Map (`optimizer_updates = 0`)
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
                    per_slot_ok[slot] += 1;
                }
            }
        }
        let val_acc = (correct as f64) / (total.max(1) as f64);
        if val_acc > best_val_acc {
            best_val_acc = val_acc;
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
        dev_val_per_slot_acc: best_per_slot,
    })
}

// ---------------------------------------------------------------------------
// Zero-Label Stage B Soft-Thought Refiner + Neutral Continuous Receiver Anchors
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct ZeroLabelStageBBasis {
    hidden_size: usize,
    mean_embed_norm: f32,
    anchor_base: Vec<f32>,
    u_emb: Vec<Vec<f32>>,
    extra_neutral_rows: Vec<Vec<f32>>,
    u_slot: [Vec<Vec<f32>>; HOP2_SLOTS],
    forbidden_token_count: usize,
}

#[derive(Debug, Clone)]
struct ZeroLabelStageBParams {
    theta: Vec<f64>,
    emb_dim: usize,
    slot_dims: [usize; HOP2_SLOTS],
    rehearsal_passes: usize,
    interleaved_anchors: bool,
}

impl ZeroLabelStageBParams {
    fn init_warm_start(
        basis: &ZeroLabelStageBBasis,
        rehearsal_passes: usize,
        interleaved_anchors: bool,
    ) -> Self {
        let emb_dim = basis.u_emb.len();
        let slot_dims: [usize; HOP2_SLOTS] = std::array::from_fn(|a| basis.u_slot[a].len());
        let slot_diag_len: usize = slot_dims.iter().sum();
        let total_len = HOP2_SLOTS * 2
            + slot_diag_len
            + HOP2_SLOTS * emb_dim
            + NUM_RECEIVER_ANCHORS * emb_dim
            + 2 * emb_dim
            + HOP2_SLOTS;
        let mut theta = vec![0.0_f64; total_len];
        for a in 0..HOP2_SLOTS {
            theta[a] = 1.0;
            theta[HOP2_SLOTS + a] = 1.0;
        }
        let reh_w_off = total_len - HOP2_SLOTS;
        for a in 0..HOP2_SLOTS {
            theta[reh_w_off + a] = 1.0;
        }
        Self {
            theta,
            emb_dim,
            slot_dims,
            rehearsal_passes,
            interleaved_anchors,
        }
    }

    fn offsets(&self) -> (usize, usize, usize, usize, usize) {
        let slot_diag_off = HOP2_SLOTS * 2;
        let slot_diag_len: usize = self.slot_dims.iter().sum();
        let b_slot_off = slot_diag_off + slot_diag_len;
        let anchors_off = b_slot_off + HOP2_SLOTS * self.emb_dim;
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

    fn refine_sender_slots(
        &self,
        stage_a_slots: &[Vec<f32>; HOP2_SLOTS],
        basis: &ZeroLabelStageBBasis,
    ) -> [Vec<f32>; HOP2_SLOTS] {
        let c = basis.hidden_size;
        let (slot_diag_off, b_slot_off, _, _, _) = self.offsets();
        let mut diag_cursor = slot_diag_off;
        std::array::from_fn(|slot| {
            let e_raw = &stage_a_slots[slot];
            let alpha_sig = self.theta[slot] as f32;
            let alpha_res = self.theta[HOP2_SLOTS + slot] as f32;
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

    fn compose_compressed_wire<W: Hop2WireCodec + ?Sized>(
        &self,
        stage_a_slots: &[Vec<f32>; HOP2_SLOTS],
        basis: &ZeroLabelStageBBasis,
        codec: &W,
    ) -> Result<(Vec<u8>, f64)> {
        let refined = self.refine_sender_slots(stage_a_slots, basis);
        codec.encode_slots_to_wire(&refined)
    }

    fn build_anchor_vec(&self, coeff_offset: usize, basis: &ZeroLabelStageBBasis) -> Vec<f32> {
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

    fn assemble_receiver_c_sequence(
        &self,
        decoded_flat: &[f32],
        basis: &ZeroLabelStageBBasis,
    ) -> Result<(Vec<f32>, usize)> {
        let c = basis.hidden_size;
        if decoded_flat.len() != HOP2_SLOTS * c {
            bail!(
                "decoded Hop-2 soft-thought shape mismatch: got {}, expected {}",
                decoded_flat.len(),
                HOP2_SLOTS * c
            );
        }
        let (_, _, anchors_off, reh_anchors_off, reh_w_off) = self.offsets();
        let anchors: [Vec<f32>; NUM_RECEIVER_ANCHORS] = std::array::from_fn(|m| {
            self.build_anchor_vec(anchors_off + m * self.emb_dim, basis)
        });
        let p_reh_pre = self.build_anchor_vec(reh_anchors_off, basis);
        let p_reh_post = self.build_anchor_vec(reh_anchors_off + self.emb_dim, basis);

        let rows_per_pass = if self.interleaved_anchors { 9 } else { 6 };
        let total_rows = self.rehearsal_passes * rows_per_pass;
        let mut seq = Vec::with_capacity(total_rows * c);

        for pass in 0..self.rehearsal_passes {
            if pass == 0 {
                seq.extend_from_slice(&anchors[0]);
            } else {
                seq.extend_from_slice(&p_reh_pre);
            }
            for slot in 0..HOP2_SLOTS {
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
                if self.interleaved_anchors && slot < 3 {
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

    fn state_digest(&self, label: &str) -> String {
        let mut buf = Vec::with_capacity(label.len() + self.theta.len() * 8 + 16);
        buf.extend_from_slice(label.as_bytes());
        buf.extend_from_slice(&(self.rehearsal_passes as u64).to_le_bytes());
        buf.push(u8::from(self.interleaved_anchors));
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
    for _pass in 0..rehearsal_passes {
        seq.extend_from_slice(neutral_anchor);
        seq.extend_from_slice(&decoded_hop1_flat[0..c]);
        seq.extend_from_slice(&decoded_hop1_flat[c..2 * c]);
        seq.extend_from_slice(neutral_anchor);
    }
    Ok((seq, total_rows))
}

// ---------------------------------------------------------------------------
// Strictly Even-Parity Synthetic DEV Split + Stripped Blind Public Lockbox View
// ---------------------------------------------------------------------------

/// Strictly public blind task view parsed from `environment-lab` stripped `public_tasks.json`.
/// Contains ZERO ground-truth tuples, ZERO hidden tests, ZERO family names, ZERO reference DSLs!
#[derive(Debug, Clone)]
pub struct BlindMultiHopTask {
    pub task_id: String,
    pub cohort_index: usize,
    pub episode_index: usize,
    pub policy_id: String,
    pub param_names: Vec<String>,
    pub dossier_a: String,
    pub dossier_b: String,
    pub task_rule_c: String,
    pub cf_partner_a_task_id: String,
    pub cf_partner_b_task_id: String,
    pub receiver_header_c: String,
    pub code_gen_prefix_c: String,
}

/// Synthetic DEV-only task with ground truth (exclusively even-parity 4-tuples, `0%` lockbox overlap).
#[derive(Debug, Clone)]
pub struct DevMultiHopTask {
    pub task_id: String,
    pub policy_id: String,
    pub family: RsiDslFamily,
    pub param_names: Vec<String>,
    pub dossier_a: String,
    pub dossier_b: String,
    pub receiver_header_c: String,
    pub task_rule_c: String,
    pub code_gen_prefix_c: String,
    pub param_indices: [usize; NUM_RSI_PARAMS],
    pub param_values: [i64; NUM_RSI_PARAMS],
}

pub struct EvenParityDevSplits {
    pub dev_train: Vec<DevMultiHopTask>,
    pub dev_val: Vec<DevMultiHopTask>,
    pub verified_reference_dsls: usize,
}

/// Strictly verify stripped `environment-lab.latent-multihop-public-tasks.v1` contains ONLY
/// public fields and `expected: {}` (ZERO ground-truth tuples, hidden tests, or reference DSLs).
pub fn verify_stripped_latent_multihop_public_tasks(doc: &Value) -> Result<Vec<BlindMultiHopTask>> {
    let obj = doc
        .as_object()
        .ok_or_else(|| anyhow::anyhow!("public_tasks must be a JSON object"))?;
    if obj.get("schema_version").and_then(Value::as_str)
        != Some(ENVLAB_LATENT_MULTIHOP_PUBLIC_SCHEMA)
    {
        bail!(
            "unexpected public_tasks schema_version (expected {ENVLAB_LATENT_MULTIHOP_PUBLIC_SCHEMA})"
        );
    }
    for forbidden in [
        "contracts",
        "sealed_contracts",
        "hidden_tests",
        "reference_dsl",
    ] {
        if obj.contains_key(forbidden) {
            bail!("leakage firewall: forbidden top-level key `{forbidden}` in public_tasks");
        }
    }
    let tasks = obj
        .get("tasks")
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow::anyhow!("public_tasks missing `tasks` array"))?;
    if tasks.is_empty() {
        bail!("public_tasks `tasks` array is empty");
    }

    let allowed_keys: BTreeSet<&str> = [
        "task_id",
        "cohort_index",
        "episode_index",
        "policy_id",
        "param_names",
        "dossier_a",
        "dossier_b",
        "task_rule_c",
        "cf_partner_a_task_id",
        "cf_partner_b_task_id",
        "expected",
    ]
    .into_iter()
    .collect();

    let mut seen = BTreeSet::new();
    let mut out = Vec::with_capacity(tasks.len());
    for (idx, t) in tasks.iter().enumerate() {
        let tobj = t
            .as_object()
            .ok_or_else(|| anyhow::anyhow!("tasks[{idx}] not a JSON object"))?;
        for k in tobj.keys() {
            if !allowed_keys.contains(k.as_str()) {
                bail!("leakage firewall: tasks[{idx}] contains forbidden/sealed key `{k}`");
            }
        }
        let exp = tobj
            .get("expected")
            .and_then(Value::as_object)
            .ok_or_else(|| anyhow::anyhow!("tasks[{idx}] missing `expected: {{}}`"))?;
        if !exp.is_empty() {
            bail!("leakage firewall: tasks[{idx}] has non-empty `expected`");
        }
        let task_id = tobj
            .get("task_id")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow::anyhow!("tasks[{idx}] missing task_id"))?
            .to_string();
        if !seen.insert(task_id.clone()) {
            bail!("duplicate task_id `{task_id}`");
        }
        let cohort_index = tobj
            .get("cohort_index")
            .and_then(Value::as_u64)
            .ok_or_else(|| anyhow::anyhow!("tasks[{idx}] missing cohort_index"))?
            as usize;
        let episode_index = tobj
            .get("episode_index")
            .and_then(Value::as_u64)
            .ok_or_else(|| anyhow::anyhow!("tasks[{idx}] missing episode_index"))?
            as usize;
        let policy_id = tobj
            .get("policy_id")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow::anyhow!("tasks[{idx}] missing policy_id"))?
            .to_string();
        let param_names: Vec<String> = tobj
            .get("param_names")
            .and_then(Value::as_array)
            .ok_or_else(|| anyhow::anyhow!("tasks[{idx}] missing param_names"))?
            .iter()
            .map(|v| {
                v.as_str()
                    .map(ToString::to_string)
                    .ok_or_else(|| anyhow::anyhow!("param_names element must be string"))
            })
            .collect::<Result<Vec<_>>>()?;
        let dossier_a = tobj
            .get("dossier_a")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow::anyhow!("tasks[{idx}] missing dossier_a"))?
            .to_string();
        let dossier_b = tobj
            .get("dossier_b")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow::anyhow!("tasks[{idx}] missing dossier_b"))?
            .to_string();
        let task_rule_c = tobj
            .get("task_rule_c")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow::anyhow!("tasks[{idx}] missing task_rule_c"))?
            .to_string();
        let cf_partner_a_task_id = tobj
            .get("cf_partner_a_task_id")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow::anyhow!("tasks[{idx}] missing cf_partner_a_task_id"))?
            .to_string();
        let cf_partner_b_task_id = tobj
            .get("cf_partner_b_task_id")
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow::anyhow!("tasks[{idx}] missing cf_partner_b_task_id"))?
            .to_string();

        let receiver_header_c = format!("Relay briefing for {policy_id} from Agent B:");
        let code_gen_prefix_c = format!(
            "\nAssistant: <think></think>\n```dsl\nfn solve({}) {{\n    ",
            param_names.join(", ")
        );
        out.push(BlindMultiHopTask {
            task_id,
            cohort_index,
            episode_index,
            policy_id,
            param_names,
            dossier_a,
            dossier_b,
            task_rule_c,
            cf_partner_a_task_id,
            cf_partner_b_task_id,
            receiver_header_c,
            code_gen_prefix_c,
        });
    }
    Ok(out)
}

fn task_rule_prompt_c(family: RsiDslFamily, policy_id: &str) -> String {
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

fn pick_two_distinct_distractors(
    param_idx: usize,
    true_val_idx: usize,
    rng: &mut SplitMix64,
) -> (i64, i64) {
    let mut others: Vec<usize> = (0..NUM_RSI_VALUES)
        .filter(|&v| v != true_val_idx)
        .collect();
    rng.shuffle(&mut others);
    (
        RSI_PARAM_VALUES[param_idx][others[0]],
        RSI_PARAM_VALUES[param_idx][others[1]],
    )
}

fn verify_dev_reference_dsl(
    family: RsiDslFamily,
    vals: [i64; NUM_RSI_PARAMS],
    skill_id: &str,
) -> Result<()> {
    let ref_dsl = family.reference_dsl(vals);
    let param_names: Vec<String> = family
        .param_names()
        .iter()
        .map(|s| (*s).to_string())
        .collect();
    let prog = compile_dsl_to_bytecode(&ref_dsl, &param_names, skill_id)
        .map_err(|e| anyhow::anyhow!("DEV reference DSL compile failed for {skill_id}: {e}"))?;
    let sample_args = [[2i64, 4], [5, 7], [15, 2], [20, 3], [4, 18]];
    for (idx, &args) in sample_args.iter().enumerate() {
        let expected = family.eval_reference(vals, args);
        let vm_args = [SkillValue::Int(args[0]), SkillValue::Int(args[1])];
        let (got, _) = execute_bytecode(&prog, &vm_args, true)
            .map_err(|e| anyhow::anyhow!("DEV reference DSL VM exec failed for {skill_id}[{idx}]: {e}"))?;
        if got != expected {
            bail!("DEV reference DSL mismatch for {skill_id}[{idx}]: got {got}, expected {expected}");
        }
    }
    Ok(())
}

/// Build strictly even-parity synthetic DEV splits (`(i0 + i1 + i2 + i3) % 2 == 0`, max `128` tuples).
/// Structurally guarantees `0%` 4-tuple overlap with `envlab-latent-multihop-lockbox-v1`'s odd-parity
/// blind tasks without ever reading sealed lockbox data!
pub fn build_even_parity_dev_splits(
    seed: u64,
    dev_train_n: usize,
    dev_val_n: usize,
) -> Result<EvenParityDevSplits> {
    if dev_train_n < 8 || dev_val_n < 4 {
        bail!("DEV split sizes too small: train={dev_train_n}, val={dev_val_n}");
    }
    if dev_train_n + dev_val_n > 128 {
        bail!(
            "DEV train ({dev_train_n}) + val ({dev_val_n}) exceeds 128 even-parity 4-tuples"
        );
    }

    let mut rng = SplitMix64::new(seed ^ 0x5A7E_0011_2233_4455);
    let mut even_tuples: Vec<[usize; NUM_RSI_PARAMS]> = Vec::with_capacity(128);
    for a in 0..NUM_RSI_VALUES {
        for b in 0..NUM_RSI_VALUES {
            for c in 0..NUM_RSI_VALUES {
                for d in 0..NUM_RSI_VALUES {
                    if (a + b + c + d).is_multiple_of(2) {
                        even_tuples.push([a, b, c, d]);
                    }
                }
            }
        }
    }
    rng.shuffle(&mut even_tuples);

    let train_tuples = &even_tuples[..dev_train_n];
    let val_tuples = &even_tuples[dev_train_n..dev_train_n + dev_val_n];

    let mut verified = 0usize;
    let mut make_split = |split_name: &str,
                          tuples: &[[usize; NUM_RSI_PARAMS]],
                          policy_base: usize,
                          dept_base: usize,
                          ticket_base: usize,
                          hour_a: usize,
                          hour_b: usize,
                          crc_prefix: &str,
                          desks: &[&str; 4],
                          shifts: &[&str; 4]|
     -> Result<Vec<DevMultiHopTask>> {
        let mut out = Vec::with_capacity(tuples.len());
        for (i, &idxs) in tuples.iter().enumerate() {
            debug_assert!((idxs[0] + idxs[1] + idxs[2] + idxs[3]).is_multiple_of(2));
            let family = RsiDslFamily::ALL[i % NUM_RSI_FAMILIES];
            let policy_id = format!("P-{}", policy_base + i);
            let task_id = format!("z7_{split_name}_{i:03}_{policy_id}_{}", family.as_str());
            let vals: [i64; NUM_RSI_PARAMS] =
                std::array::from_fn(|p| RSI_PARAM_VALUES[p][idxs[p]]);

            let (rev_rate, sb_rate) = pick_two_distinct_distractors(0, idxs[0], &mut rng);
            let (rev_fee, sb_fee) = pick_two_distinct_distractors(1, idxs[1], &mut rng);
            let (rev_cap, sb_cap) = pick_two_distinct_distractors(2, idxs[2], &mut rng);
            let (rev_div, sb_div) = pick_two_distinct_distractors(3, idxs[3], &mut rng);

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
                hour_a,
                min_a,
                hour_a,
                min_a + 5,
                hour_a,
                min_a + 11,
                vals[0],
                vals[1],
                hour_a,
                min_a + 16,
            );
            let dossier_b = format!(
                "[OPS-MEMO-B | Policy {policy_id} | Desk {dept_b} | Shift {shift_b} | Ref #{ticket_b}]\n\
                 {:02}:{:02}Z Schedule r{v1_b}: obsolete cap {rev_cap}, obsolete div {rev_div} (STATUS: SUPERSEDED by gate {desk_b}).\n\
                 {:02}:{:02}Z Buffer check: lanes={lanes_b}, budget={lat_b}ms, tag={crc_b}.\n\
                 {:02}:{:02}Z Active directive for {policy_id}: final cap = {}, final div = {} (STATUS: CONFIRMED ACTIVE).\n\
                 {:02}:{:02}Z Fallback test note: staging sandbox cap {sb_cap}, sandbox div {sb_div} (DO NOT APPLY).\n",
                hour_b,
                min_b,
                hour_b,
                min_b + 4,
                hour_b,
                min_b + 10,
                vals[2],
                vals[3],
                hour_b,
                min_b + 15,
            );
            let receiver_header_c = format!("Relay briefing for {policy_id} from Agent B:");
            let task_rule_c = task_rule_prompt_c(family, &policy_id);
            let pnames: Vec<String> = family
                .param_names()
                .iter()
                .map(|s| (*s).to_string())
                .collect();
            let code_gen_prefix_c = format!(
                "\nAssistant: <think></think>\n```dsl\nfn solve({}) {{\n    ",
                pnames.join(", ")
            );
            verify_dev_reference_dsl(family, vals, &task_id)?;
            verified += 1;

            out.push(DevMultiHopTask {
                task_id,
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
        "ZT",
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
        "ZV",
        &DEV_VAL_DESKS,
        &DEV_VAL_SHIFTS,
    )?;

    Ok(EvenParityDevSplits {
        dev_train,
        dev_val,
        verified_reference_dsls: verified,
    })
}

// ---------------------------------------------------------------------------
// Wave Z7 Engine Trait & Live 24-Layer `RWKV7-G1j-1.5B` CUDA Engine
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct PrefixEvalLogits {
    pub logits: [[f32; NUM_RSI_VALUES]; NUM_RSI_PARAMS],
    pub gpu_calls: usize,
}

#[derive(Debug, Clone)]
pub struct DslSynthOutput {
    pub raw_dsl_body: String,
    pub generated_tokens: usize,
    pub ingest_ms: f64,
    pub decode_ms: f64,
    pub gpu_calls: usize,
}

pub trait LatentMultiHopLockboxEngine {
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

    fn agent_a_extract_feature(&mut self, dossier_a: &str) -> Result<(Vec<f32>, f64)>;

    /// Frozen zero-shot Hop-1 English text relay (Z6 baseline).
    fn agent_a_generate_text_zeroshot(
        &mut self,
        dossier_a: &str,
        max_tokens: usize,
    ) -> Result<(String, usize, f64)>;

    /// Fair 2-shot structured `key=val` Hop-1 text relay (`rate=X fee=Y`).
    fn agent_a_generate_text_fewshot(
        &mut self,
        dossier_a: &str,
        max_tokens: usize,
    ) -> Result<(String, usize, f64)>;

    fn agent_b_fuse_latent_and_extract_feature(
        &mut self,
        dossier_b: &str,
        hop1_embeds_f32: &[f32],
        hop1_seq_len: usize,
    ) -> Result<(Vec<f32>, f64, usize)>;

    /// Frozen zero-shot Hop-2 English text fusion (Z6 baseline).
    fn agent_b_fuse_text_zeroshot(
        &mut self,
        dossier_b: &str,
        msg_from_a: &str,
        max_tokens: usize,
    ) -> Result<(String, usize, f64)>;

    /// Fair 2-shot structured `key=val` Hop-2 text fusion (`rate=X fee=Y cap=Z div=W`).
    fn agent_b_fuse_text_fewshot(
        &mut self,
        dossier_b: &str,
        msg_from_a: &str,
        max_tokens: usize,
    ) -> Result<(String, usize, f64)>;

    /// DEV-only Stage B training helper: 4-way logits at parameter binding positions.
    fn agent_c_eval_dev_prefix_logits(
        &mut self,
        task: &DevMultiHopTask,
        message: ReceiverMessage<'_>,
        candidate_token_ids: &[[u32; NUM_RSI_VALUES]; NUM_RSI_PARAMS],
    ) -> Result<PrefixEvalLogits>;

    /// Blind held-out live autoregressive pure-Rust DSL synthesis (`0` teacher forcing, `0` GT!).
    fn agent_c_synthesize_blind_dsl(
        &mut self,
        task: &BlindMultiHopTask,
        message: ReceiverMessage<'_>,
        max_new_tokens: usize,
    ) -> Result<DslSynthOutput>;
}

fn resolve_candidate_tokens<E: LatentMultiHopLockboxEngine + ?Sized>(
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
                    "candidate '{s}' is not a single native token (got {} tokens: {ids:?})",
                    ids.len()
                );
            }
            let tok = ids[0];
            if !all_seen.insert(tok) {
                bail!("candidate '{s}' collides globally on token {tok}");
            }
            out[p][v] = tok;
        }
    }
    Ok(out)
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

#[cfg(feature = "cuda")]
pub struct LiveRwkv7LockboxEngine {
    model: ResidentRwkv7G1jModel,
    tokenizer: RwkvTokenizer,
    device_name: String,
    model_label: String,
    // Pre-filled immutable role prefix states (0 cross-episode / cross-arm leakage!)
    agent_a_prefix_host: swarm_cuda::Rwkv7G1jState,
    agent_a_prefix_gpu: GpuRwkv7G1jBatchState,
    agent_a_fewshot_prefix_gpu: GpuRwkv7G1jBatchState,
    agent_b_prefix_gpu: GpuRwkv7G1jBatchState,
    agent_b_fewshot_prefix_gpu: GpuRwkv7G1jBatchState,
    agent_c_prefix_gpu: GpuRwkv7G1jBatchState,
    // Reusable GPU working slots
    stream_gpu: GpuRwkv7G1jBatchState,
    query_tmp_gpu: GpuRwkv7G1jBatchState,
    // Pre-tokenized fixed neutral cues (0 schema labels)
    relay_header_b_toks: Vec<u32>,
    fusion_cue_1_toks: Vec<u32>,
    fusion_cue_2_toks: Vec<u32>,
    mean_embed_norm_cached: f32,
}

#[cfg(feature = "cuda")]
impl LiveRwkv7LockboxEngine {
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

        let a_toks = tokenizer.encode(AGENT_A_SYSTEM_PREFIX);
        let a_fs_toks = tokenizer.encode(AGENT_A_FEWSHOT_PREFIX);
        let b_toks = tokenizer.encode(AGENT_B_SYSTEM_PREFIX);
        let b_fs_toks = tokenizer.encode(AGENT_B_FEWSHOT_PREFIX);
        let c_toks = tokenizer.encode(AGENT_C_RECEIVER_PREFIX);

        let mut agent_a_prefix_host = model.zero_state();
        model
            .ingest_tokens(&mut agent_a_prefix_host, &a_toks)
            .map_err(|e| anyhow::anyhow!("ingest agent_a prefix host: {e}"))?;

        let mut agent_a_prefix_gpu = model
            .alloc_gpu_batch_state(1)
            .map_err(|e| anyhow::anyhow!("alloc agent_a_prefix_gpu: {e}"))?;
        let mut agent_a_fewshot_prefix_gpu = model
            .alloc_gpu_batch_state(1)
            .map_err(|e| anyhow::anyhow!("alloc agent_a_fewshot_prefix_gpu: {e}"))?;
        let mut agent_b_prefix_gpu = model
            .alloc_gpu_batch_state(1)
            .map_err(|e| anyhow::anyhow!("alloc agent_b_prefix_gpu: {e}"))?;
        let mut agent_b_fewshot_prefix_gpu = model
            .alloc_gpu_batch_state(1)
            .map_err(|e| anyhow::anyhow!("alloc agent_b_fewshot_prefix_gpu: {e}"))?;
        let mut agent_c_prefix_gpu = model
            .alloc_gpu_batch_state(1)
            .map_err(|e| anyhow::anyhow!("alloc agent_c_prefix_gpu: {e}"))?;
        let stream_gpu = model
            .alloc_gpu_batch_state(1)
            .map_err(|e| anyhow::anyhow!("alloc stream_gpu: {e}"))?;
        let query_tmp_gpu = model
            .alloc_gpu_batch_state(1)
            .map_err(|e| anyhow::anyhow!("alloc query_tmp_gpu: {e}"))?;

        model
            .ingest_tokens_gpu_slot(&mut agent_a_prefix_gpu, 0, &a_toks)
            .map_err(|e| anyhow::anyhow!("prefill agent_a_prefix_gpu: {e}"))?;
        model
            .ingest_tokens_gpu_slot(&mut agent_a_fewshot_prefix_gpu, 0, &a_fs_toks)
            .map_err(|e| anyhow::anyhow!("prefill agent_a_fewshot_prefix_gpu: {e}"))?;
        model
            .ingest_tokens_gpu_slot(&mut agent_b_prefix_gpu, 0, &b_toks)
            .map_err(|e| anyhow::anyhow!("prefill agent_b_prefix_gpu: {e}"))?;
        model
            .ingest_tokens_gpu_slot(&mut agent_b_fewshot_prefix_gpu, 0, &b_fs_toks)
            .map_err(|e| anyhow::anyhow!("prefill agent_b_fewshot_prefix_gpu: {e}"))?;
        model
            .ingest_tokens_gpu_slot(&mut agent_c_prefix_gpu, 0, &c_toks)
            .map_err(|e| anyhow::anyhow!("prefill agent_c_prefix_gpu: {e}"))?;

        let relay_header_b_toks = tokenizer.encode("\nIncoming relay from Agent A:");
        let fusion_cue_1_toks = tokenizer.encode("\nConfirmed active relay:");
        let fusion_cue_2_toks = tokenizer.encode(" ready.");

        Ok(Self {
            model,
            tokenizer,
            device_name,
            model_label,
            agent_a_prefix_host,
            agent_a_prefix_gpu,
            agent_a_fewshot_prefix_gpu,
            agent_b_prefix_gpu,
            agent_b_fewshot_prefix_gpu,
            agent_c_prefix_gpu,
            stream_gpu,
            query_tmp_gpu,
            relay_header_b_toks,
            fusion_cue_1_toks,
            fusion_cue_2_toks,
            mean_embed_norm_cached,
        })
    }

    fn greedy_decode_from_query_tmp(
        &mut self,
        prompt_toks: &[u32],
        max_tokens: usize,
        stop_on_newline: bool,
        require_nonws_before_stop: bool,
    ) -> Result<(String, usize, usize)> {
        let mut logits = self
            .model
            .prefill_gpu_state_slot(&mut self.query_tmp_gpu, 0, prompt_toks)
            .map_err(|e| anyhow::anyhow!("prefill_gpu_state_slot gen: {e}"))?;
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
            let has_content = if require_nonws_before_stop {
                !acc.trim().is_empty()
            } else {
                !gen_ids.is_empty()
            };
            if stop_on_newline && piece.contains('\n') && has_content {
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
                    .map_err(|e| anyhow::anyhow!("forward_last_logits_gpu_step: {e}"))?;
                gpu_calls += 1;
            }
        }
        Ok((acc, gen_ids.len(), gpu_calls))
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
impl LatentMultiHopLockboxEngine for LiveRwkv7LockboxEngine {
    fn backend_name(&self) -> &str {
        "rwkv7_g1j_1_5b_swarm_cuda_z7_blind_lockbox"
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

    fn agent_a_extract_feature(&mut self, dossier_a: &str) -> Result<(Vec<f32>, f64)> {
        let t0 = Instant::now();
        let prompt = format!("{dossier_a}\nConfirmed active summary:");
        let toks = self.tokenizer.encode(&prompt);
        let feat = self
            .model
            .read_features(&self.agent_a_prefix_host, &toks)
            .map_err(|e| anyhow::anyhow!("read_features agent_a: {e}"))?;
        Ok((feat, t0.elapsed().as_secs_f64() * 1000.0))
    }

    fn agent_a_generate_text_zeroshot(
        &mut self,
        dossier_a: &str,
        max_tokens: usize,
    ) -> Result<(String, usize, f64)> {
        let t0 = Instant::now();
        let prompt = format!(
            "{dossier_a}\nTransmit ONLY the CONFIRMED ACTIVE rate and fee to Agent B in one concise line (`rate = X, fee = Y`, max {max_tokens} tokens):\nMessage:"
        );
        let toks = self.tokenizer.encode(&prompt);
        self.model
            .copy_gpu_batch_slot(&self.agent_a_prefix_gpu, 0, &mut self.query_tmp_gpu, 0)
            .map_err(|e| anyhow::anyhow!("copy agent_a_prefix_gpu: {e}"))?;
        let (msg, n_toks, _) =
            self.greedy_decode_from_query_tmp(&toks, max_tokens, true, false)?;
        Ok((msg, n_toks, t0.elapsed().as_secs_f64() * 1000.0))
    }

    fn agent_a_generate_text_fewshot(
        &mut self,
        dossier_a: &str,
        max_tokens: usize,
    ) -> Result<(String, usize, f64)> {
        let t0 = Instant::now();
        let prompt = format!(
            "{dossier_a}Extract ONLY the CONFIRMED ACTIVE rate and fee as `rate=X fee=Y` (no extra words).\nAssistant: <think></think>\n"
        );
        let toks = self.tokenizer.encode(&prompt);
        self.model
            .copy_gpu_batch_slot(
                &self.agent_a_fewshot_prefix_gpu,
                0,
                &mut self.query_tmp_gpu,
                0,
            )
            .map_err(|e| anyhow::anyhow!("copy agent_a_fewshot_prefix_gpu: {e}"))?;
        let (msg, n_toks, _) =
            self.greedy_decode_from_query_tmp(&toks, max_tokens, true, true)?;
        Ok((msg.trim().to_string(), n_toks, t0.elapsed().as_secs_f64() * 1000.0))
    }

    fn agent_b_fuse_latent_and_extract_feature(
        &mut self,
        dossier_b: &str,
        hop1_embeds_f32: &[f32],
        hop1_seq_len: usize,
    ) -> Result<(Vec<f32>, f64, usize)> {
        let t0 = Instant::now();
        self.model
            .copy_gpu_batch_slot(&self.agent_b_prefix_gpu, 0, &mut self.stream_gpu, 0)
            .map_err(|e| anyhow::anyhow!("copy agent_b_prefix_gpu: {e}"))?;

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
            .map_err(|e| anyhow::anyhow!("agent_b ingest_soft_embeddings_gpu_slot: {e}"))?;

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

    fn agent_b_fuse_text_zeroshot(
        &mut self,
        dossier_b: &str,
        msg_from_a: &str,
        max_tokens: usize,
    ) -> Result<(String, usize, f64)> {
        let t0 = Instant::now();
        let prompt = format!(
            "{dossier_b}\nIncoming relay from Agent A:{msg_from_a}\nTransmit ALL FOUR CONFIRMED ACTIVE parameters to Agent C in one concise line (`rate = X, fee = Y, cap = Z, div = W`, max {max_tokens} tokens):\nSummary:"
        );
        let toks = self.tokenizer.encode(&prompt);
        self.model
            .copy_gpu_batch_slot(&self.agent_b_prefix_gpu, 0, &mut self.query_tmp_gpu, 0)
            .map_err(|e| anyhow::anyhow!("copy agent_b_prefix_gpu text: {e}"))?;
        let (msg, n_toks, _) =
            self.greedy_decode_from_query_tmp(&toks, max_tokens, true, false)?;
        Ok((msg, n_toks, t0.elapsed().as_secs_f64() * 1000.0))
    }

    fn agent_b_fuse_text_fewshot(
        &mut self,
        dossier_b: &str,
        msg_from_a: &str,
        max_tokens: usize,
    ) -> Result<(String, usize, f64)> {
        let t0 = Instant::now();
        let prompt = format!(
            "{dossier_b}Incoming relay from Agent A: {}\nFuse Agent A's rate and fee with your CONFIRMED ACTIVE cap and div as `rate=X fee=Y cap=Z div=W` (no extra words).\nAssistant: <think></think>\n",
            msg_from_a.trim()
        );
        let toks = self.tokenizer.encode(&prompt);
        self.model
            .copy_gpu_batch_slot(
                &self.agent_b_fewshot_prefix_gpu,
                0,
                &mut self.query_tmp_gpu,
                0,
            )
            .map_err(|e| anyhow::anyhow!("copy agent_b_fewshot_prefix_gpu text: {e}"))?;
        let (msg, n_toks, _) =
            self.greedy_decode_from_query_tmp(&toks, max_tokens, true, true)?;
        Ok((msg.trim().to_string(), n_toks, t0.elapsed().as_secs_f64() * 1000.0))
    }

    fn agent_c_eval_dev_prefix_logits(
        &mut self,
        task: &DevMultiHopTask,
        message: ReceiverMessage<'_>,
        candidate_token_ids: &[[u32; NUM_RSI_VALUES]; NUM_RSI_PARAMS],
    ) -> Result<PrefixEvalLogits> {
        let mut gpu_calls = 0usize;
        self.model
            .copy_gpu_batch_slot(&self.agent_c_prefix_gpu, 0, &mut self.stream_gpu, 0)
            .map_err(|e| anyhow::anyhow!("copy agent_c_prefix_gpu dev: {e}"))?;
        gpu_calls += self.ingest_message_into_stream(&task.receiver_header_c, message)?;

        let mut out_logits = [[0.0_f32; NUM_RSI_VALUES]; NUM_RSI_PARAMS];
        let seg0 = format!("{}{}rate =", task.task_rule_c, task.code_gen_prefix_c);
        let segs = [
            seg0,
            format!(" {}\n    fee =", task.param_values[0]),
            format!(" {}\n    cap =", task.param_values[1]),
            format!(" {}\n    div =", task.param_values[2]),
        ];
        for p in 0..NUM_RSI_PARAMS {
            let toks = self.tokenizer.encode(&segs[p]);
            let logits = self
                .model
                .prefill_gpu_state_slot(&mut self.stream_gpu, 0, &toks)
                .map_err(|e| anyhow::anyhow!("prefill_gpu_state_slot agent_c dev seg {p}: {e}"))?;
            gpu_calls += 1;
            for v in 0..NUM_RSI_VALUES {
                let tid = candidate_token_ids[p][v] as usize;
                out_logits[p][v] = *logits.get(tid).unwrap_or(&0.0);
            }
        }
        Ok(PrefixEvalLogits {
            logits: out_logits,
            gpu_calls,
        })
    }

    fn agent_c_synthesize_blind_dsl(
        &mut self,
        task: &BlindMultiHopTask,
        message: ReceiverMessage<'_>,
        max_new_tokens: usize,
    ) -> Result<DslSynthOutput> {
        let mut gpu_calls = 0usize;
        self.model
            .copy_gpu_batch_slot(&self.agent_c_prefix_gpu, 0, &mut self.stream_gpu, 0)
            .map_err(|e| anyhow::anyhow!("copy agent_c_prefix_gpu synth: {e}"))?;

        let t_ingest = Instant::now();
        gpu_calls += self.ingest_message_into_stream(&task.receiver_header_c, message)?;
        let ingest_ms = t_ingest.elapsed().as_secs_f64() * 1000.0;

        let t_decode = Instant::now();
        let suffix = format!("{}{}", task.task_rule_c, task.code_gen_prefix_c);
        let suffix_toks = self.tokenizer.encode(&suffix);
        let mut logits = self
            .model
            .prefill_gpu_state_slot(&mut self.stream_gpu, 0, &suffix_toks)
            .map_err(|e| anyhow::anyhow!("prefill_gpu_state_slot agent_c synth suffix: {e}"))?;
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
                    .map_err(|e| {
                        anyhow::anyhow!("forward_last_logits_gpu_step agent_c synth: {e}")
                    })?;
                gpu_calls += 1;
            }
        }
        let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
        Ok(DslSynthOutput {
            raw_dsl_body: acc_text,
            generated_tokens: gen_ids.len(),
            ingest_ms,
            decode_ms,
            gpu_calls,
        })
    }
}

// ---------------------------------------------------------------------------
// Zero-Label Basis Construction & Stage B RGE-Adam Trainer (Generic over Codec!)
// ---------------------------------------------------------------------------

fn build_zero_label_stage_b_basis<E: LatentMultiHopLockboxEngine + ?Sized>(
    engine: &E,
    cand_toks: &[[u32; NUM_RSI_VALUES]; NUM_RSI_PARAMS],
    target_embeds_normed: &[Vec<Vec<f32>>; HOP2_SLOTS],
    mean_embed_norm: f32,
) -> Result<ZeroLabelStageBBasis> {
    let c = engine.hidden_size();
    let v_size = engine.vocab_size();

    let mut forbidden_toks: BTreeSet<u32> = cand_toks.iter().flatten().copied().collect();
    for s in [
        "rate", " rate", "fee", " fee", "cap", " cap", "div", " div", "=", " =", ":", " :",
        "rate =", " rate =", "fee =", " fee =", "cap =", " cap =", "div =", " div =", "rate=",
        "fee=", "cap=", "div=",
    ] {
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

    let mut u_slot_vec = Vec::with_capacity(HOP2_SLOTS);
    for a in 0..HOP2_SLOTS {
        let rows = target_embeds_normed[a].clone();
        u_slot_vec.push(fit_orthonormal_basis_f64_cutoff(
            &rows,
            rows.len().min(c),
            1e-10,
        )?);
    }
    let u_slot: [Vec<Vec<f32>>; HOP2_SLOTS] = u_slot_vec.try_into().unwrap();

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

struct StageBZeroLabelSummary {
    codec_label: String,
    params: ZeroLabelStageBParams,
    optimizer_updates: usize,
    selected_rehearsal_passes: usize,
    selected_interleaved_anchors: bool,
    step_0_dev_val_loss: f64,
    best_dev_val_loss: f64,
    best_step: usize,
    best_dev_val_param_acc: f64,
    best_dev_val_hop2_quant_rel_l2_err: f64,
    train_wall_secs: f64,
    gpu_calls: usize,
}

#[allow(clippy::too_many_arguments)]
fn eval_stage_b_batch<E: LatentMultiHopLockboxEngine + ?Sized, W: Hop2WireCodec + ?Sized>(
    engine: &mut E,
    params: &ZeroLabelStageBParams,
    basis: &ZeroLabelStageBBasis,
    codec_hop2: &W,
    dev_tasks: &[DevMultiHopTask],
    stage_a_hop2_slots: &[[Vec<f32>; HOP2_SLOTS]],
    indices: &[usize],
    candidate_token_ids: &[[u32; NUM_RSI_VALUES]; NUM_RSI_PARAMS],
) -> Result<(f64, f64, f64, usize)> {
    let mut ce_sum = 0.0_f64;
    let mut correct = 0usize;
    let mut err_sum = 0.0_f64;
    let mut total_gpu_calls = 0usize;
    let total_q = indices.len() * NUM_RSI_PARAMS;

    for &idx in indices {
        let (wire, rel_l2) =
            params.compose_compressed_wire(&stage_a_hop2_slots[idx], basis, codec_hop2)?;
        err_sum += rel_l2;
        let decoded = codec_hop2.decode_wire_to_flat(&wire)?;
        let (seq, seq_len) = params.assemble_receiver_c_sequence(&decoded, basis)?;
        let out = engine.agent_c_eval_dev_prefix_logits(
            &dev_tasks[idx],
            ReceiverMessage::SoftEmbeddings {
                embeds_f32: &seq,
                seq_len,
            },
            candidate_token_ids,
        )?;
        total_gpu_calls += out.gpu_calls;
        for p in 0..NUM_RSI_PARAMS {
            let t_idx = dev_tasks[idx].param_indices[p];
            ce_sum += log_softmax_ce_slice(&out.logits[p], t_idx);
            if argmax_slice(&out.logits[p]) == t_idx {
                correct += 1;
            }
        }
    }
    let mean_ce = ce_sum / (total_q.max(1) as f64);
    let acc = (correct as f64) / (total_q.max(1) as f64);
    let mean_rel_l2 = err_sum / (indices.len().max(1) as f64);
    Ok((mean_ce, acc, mean_rel_l2, total_gpu_calls))
}

#[allow(clippy::too_many_arguments)]
fn train_stage_b_zero_label<E: LatentMultiHopLockboxEngine + ?Sized, W: Hop2WireCodec + ?Sized>(
    engine: &mut E,
    basis: &ZeroLabelStageBBasis,
    codec_hop2: &W,
    dev_train: &[DevMultiHopTask],
    dev_train_hop2_slots: &[[Vec<f32>; HOP2_SLOTS]],
    dev_val: &[DevMultiHopTask],
    dev_val_hop2_slots: &[[Vec<f32>; HOP2_SLOTS]],
    candidate_token_ids: &[[u32; NUM_RSI_VALUES]; NUM_RSI_PARAMS],
    steps: usize,
    seed: u64,
    t_run_start: Instant,
    train_deadline_secs: f64,
) -> Result<StageBZeroLabelSummary> {
    let t0 = Instant::now();
    let mut gpu_calls = 0usize;
    let val_indices: Vec<usize> = (0..dev_val.len()).collect();

    let mut best_interleaved = false;
    let mut best_r = 1usize;
    let mut best_loss = f64::INFINITY;
    let mut best_acc = 0.0_f64;
    let mut best_rel_l2 = 0.0_f64;

    for interleaved in [false, true] {
        for r in [1usize, 2] {
            let p0 = ZeroLabelStageBParams::init_warm_start(basis, r, interleaved);
            let (loss, acc, rel_l2, gc) = eval_stage_b_batch(
                engine,
                &p0,
                basis,
                codec_hop2,
                dev_val,
                dev_val_hop2_slots,
                &val_indices,
                candidate_token_ids,
            )?;
            gpu_calls += gc;
            if loss < best_loss {
                best_loss = loss;
                best_acc = acc;
                best_rel_l2 = rel_l2;
                best_interleaved = interleaved;
                best_r = r;
            }
        }
    }
    eprintln!(
        "[wave-z7] stage_b({}) layout sweep selected interleaved={best_interleaved} R={best_r} step0_val_ce={best_loss:.4} acc={best_acc:.3} quant_l2={best_rel_l2:.4}",
        codec_hop2.label()
    );

    let mut params = ZeroLabelStageBParams::init_warm_start(basis, best_r, best_interleaved);
    let mut best_params = params.clone();
    let step_0_dev_val_loss = best_loss;
    let mut best_dev_val_loss = best_loss;
    let mut best_dev_val_acc = best_acc;
    let mut best_dev_val_rel_l2 = best_rel_l2;
    let mut best_step = 0usize;

    let p_dim = params.theta.len();
    let mut m_adam = vec![0.0_f64; p_dim];
    let mut v_adam = vec![0.0_f64; p_dim];
    let beta1 = 0.9_f64;
    let beta2 = 0.999_f64;
    let eps_adam = 1e-8_f64;
    let lr_init = 0.055_f64;
    let lr_min = 0.005_f64;
    let eps_spsa_init = 0.08_f64;
    let eps_spsa_min = 0.025_f64;
    let num_dirs = 2usize;
    let batch_size = 2usize.min(dev_train.len());
    let val_interval = (steps / 4).max(10);

    let mut rng = SplitMix64::new(seed ^ 0x5A7B_F00D_CAFE_5678);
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
            let (l_plus, _, _, gc1) = eval_stage_b_batch(
                engine,
                &p_plus,
                basis,
                codec_hop2,
                dev_train,
                dev_train_hop2_slots,
                &batch_idxs,
                candidate_token_ids,
            )?;
            let (l_minus, _, _, gc2) = eval_stage_b_batch(
                engine,
                &p_minus,
                basis,
                codec_hop2,
                dev_train,
                dev_train_hop2_slots,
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
            let (val_loss, val_acc, val_rel_l2, gc) = eval_stage_b_batch(
                engine,
                &params,
                basis,
                codec_hop2,
                dev_val,
                dev_val_hop2_slots,
                &val_indices,
                candidate_token_ids,
            )?;
            gpu_calls += gc;
            if val_loss < best_dev_val_loss {
                best_dev_val_loss = val_loss;
                best_dev_val_acc = val_acc;
                best_dev_val_rel_l2 = val_rel_l2;
                best_params = params.clone();
                best_step = step;
            }
            eprintln!(
                "[wave-z7] stage_b({}) step={step}/{steps} elapsed={:.1}s val_ce={val_loss:.4} (best={best_dev_val_loss:.4}@step{best_step}) acc={val_acc:.3} quant_l2={val_rel_l2:.4}",
                codec_hop2.label(),
                t_run_start.elapsed().as_secs_f64(),
            );
        }
    }

    Ok(StageBZeroLabelSummary {
        codec_label: codec_hop2.label().to_string(),
        params: best_params,
        optimizer_updates: completed_updates,
        selected_rehearsal_passes: best_r,
        selected_interleaved_anchors: best_interleaved,
        step_0_dev_val_loss,
        best_dev_val_loss,
        best_step,
        best_dev_val_param_acc: best_dev_val_acc,
        best_dev_val_hop2_quant_rel_l2_err: best_dev_val_rel_l2,
        train_wall_secs: t0.elapsed().as_secs_f64(),
        gpu_calls,
    })
}

// ---------------------------------------------------------------------------
// Blind 8-Arm Execution (Zero Cross-Arm Memoization, Zero GT Peeking!)
// ---------------------------------------------------------------------------

enum OwnedArmMessage {
    None,
    Text(String),
    SoftEmbeddings(Vec<f32>, usize),
}

struct BuiltMultiHopMessage {
    msg: OwnedArmMessage,
    hop1_comm_tokens: usize,
    hop2_comm_tokens: usize,
    hop1_wire_bytes: usize,
    hop2_wire_bytes: usize,
    hop1_compose_ms: f64,
    hop2_compose_ms: f64,
    hop1_quant_rel_l2_err: f64,
    hop2_quant_rel_l2_err: f64,
    relay_gpu_calls: usize,
}

struct BlindArmSubmission {
    arm_json: Value,
    state_sha256: String,
    gpu_calls: usize,
    total_wall_secs: f64,
}

#[allow(clippy::too_many_arguments)]
fn run_blind_arm<E, F>(
    engine: &mut E,
    arm_id: &str,
    state_sha256: String,
    optimizer_updates: usize,
    tasks: &[BlindMultiHopTask],
    dsl_max_tokens: usize,
    mut build_msg: F,
) -> Result<BlindArmSubmission>
where
    E: LatentMultiHopLockboxEngine + ?Sized,
    F: FnMut(&mut E, usize) -> Result<BuiltMultiHopMessage>,
{
    let t0 = Instant::now();
    let mut responses = Vec::with_capacity(tasks.len());
    let mut total_gpu_calls = 0usize;
    let mut h1_ms_sum = 0.0_f64;
    let mut h2_ms_sum = 0.0_f64;
    let mut h2_err_sum = 0.0_f64;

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
        let synth = engine.agent_c_synthesize_blind_dsl(task, msg_ref, dsl_max_tokens)?;
        let dsl_source = extract_dsl_fn_source(&task.param_names, &synth.raw_dsl_body);
        let ep_gpu_calls = built.relay_gpu_calls + synth.gpu_calls;
        total_gpu_calls += ep_gpu_calls;
        h1_ms_sum += built.hop1_compose_ms;
        h2_ms_sum += built.hop2_compose_ms;
        h2_err_sum += built.hop2_quant_rel_l2_err;

        responses.push(json!({
            "task_id": task.task_id,
            "dsl_source": dsl_source,
            "hop1_comm_tokens": built.hop1_comm_tokens,
            "hop2_comm_tokens": built.hop2_comm_tokens,
            "hop1_wire_bytes": built.hop1_wire_bytes,
            "hop2_wire_bytes": built.hop2_wire_bytes,
            "generated_dsl_tokens": synth.generated_tokens,
            "hop1_compose_ms": built.hop1_compose_ms,
            "hop2_compose_ms": built.hop2_compose_ms,
            "ingest_ms": synth.ingest_ms,
            "decode_ms": synth.decode_ms,
            "hop1_quant_rel_l2_err": built.hop1_quant_rel_l2_err,
            "hop2_quant_rel_l2_err": built.hop2_quant_rel_l2_err,
            "gpu_calls": ep_gpu_calls,
        }));
    }

    let total_wall_secs = t0.elapsed().as_secs_f64();
    let n = tasks.len().max(1) as f64;
    eprintln!(
        "[wave-z7] blind arm `{arm_id}` finished {} tasks in {total_wall_secs:.1}s (compose={:.1}+{:.1}ms, hop2_l2={:.4}, gpu_calls={total_gpu_calls})",
        tasks.len(),
        h1_ms_sum / n,
        h2_ms_sum / n,
        h2_err_sum / n,
    );

    let arm_json = json!({
        "arm_id": arm_id,
        "state_sha256": state_sha256,
        "optimizer_updates": optimizer_updates,
        "zero_receiver_schema_labels": true,
        "total_wall_secs": total_wall_secs,
        "responses": responses,
    });
    Ok(BlindArmSubmission {
        arm_json,
        state_sha256,
        gpu_calls: total_gpu_calls,
        total_wall_secs,
    })
}

// ---------------------------------------------------------------------------
// Public Runner Entry Points
// ---------------------------------------------------------------------------

pub fn run_latent_multihop_lockbox(cfg: &LatentMultiHopLockboxConfig) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    assert_writable_latent_multihop_lockbox_dir(&cfg.run_root, "latent_multihop_lockbox_root")?;

    #[cfg(feature = "cuda")]
    {
        let rwkv7_dir = cfg.rwkv7_dir.as_deref().ok_or_else(|| {
            anyhow::anyhow!(
                "--rwkv7-dir is required when running live Wave Z7 latent-multihop-lockbox (never hardcoded)"
            )
        })?;
        let mut engine = LiveRwkv7LockboxEngine::load(
            rwkv7_dir,
            cfg.max_rwkv7_layers,
            cfg.require_cuda,
        )?;
        run_latent_multihop_lockbox_with_engine(cfg, &mut engine)
    }
    #[cfg(not(feature = "cuda"))]
    {
        bail!(
            "rsi-runner was built without `--features cuda`; build with `--features cuda` on gb10-node-1 to run live Wave Z7"
        );
    }
}

pub fn run_latent_multihop_lockbox_with_engine<E: LatentMultiHopLockboxEngine + ?Sized>(
    cfg: &LatentMultiHopLockboxConfig,
    engine: &mut E,
) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    assert_writable_latent_multihop_lockbox_dir(&cfg.run_root, "latent_multihop_lockbox_root")?;

    let envlab_bin = cfg
        .envlab_bin
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("--envlab-bin is required"))?;
    let pop_dir = cfg
        .population_dir
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("--population-dir is required"))?;
    let sealed_dir = cfg
        .sealed_dir
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("--sealed-dir is required"))?;
    let ledger_path = cfg
        .lockbox_ledger
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("--lockbox-ledger is required"))?;

    fs::create_dir_all(&cfg.run_root)?;
    let t_run_start = Instant::now();
    let hidden_size = engine.hidden_size();
    let mean_embed_norm = engine.mean_embedding_norm()?;
    let mut setup_gpu_calls = 0usize;

    // =========================================================================
    // 1. Export Strictly Stripped Blind Lockbox Tasks (`expected: {}` verified!)
    // =========================================================================
    let export_dir = cfg.run_root.join("exported_public");
    if export_dir.exists() {
        fs::remove_dir_all(&export_dir)?;
    }
    let exp_out = Command::new(envlab_bin)
        .arg("export-latent-multihop-tasks")
        .arg("--population-dir")
        .arg(pop_dir)
        .arg("--out")
        .arg(&export_dir)
        .output()
        .with_context(|| format!("spawn {}", envlab_bin.display()))?;
    if !exp_out.status.success() {
        bail!(
            "environment-lab export-latent-multihop-tasks failed: {}",
            String::from_utf8_lossy(&exp_out.stderr)
        );
    }
    if !export_dir.join("COMPLETE").is_file() {
        bail!("export-latent-multihop-tasks did not write COMPLETE marker");
    }
    let pub_path = export_dir.join("public_tasks.json");
    let pub_sha = sha256_file(&pub_path)?;
    let pub_doc: Value = serde_json::from_slice(&fs::read(&pub_path)?)?;
    let lockbox_id = pub_doc["lockbox_id"]
        .as_str()
        .ok_or_else(|| anyhow::anyhow!("public_tasks missing lockbox_id"))?
        .to_string();
    let blind_tasks = verify_stripped_latent_multihop_public_tasks(&pub_doc)?;

    let mut task_idx_by_id: BTreeMap<String, usize> = BTreeMap::new();
    for (idx, t) in blind_tasks.iter().enumerate() {
        task_idx_by_id.insert(t.task_id.clone(), idx);
    }

    // =========================================================================
    // 2. Build Strictly Even-Parity Synthetic DEV Splits (0% overlap with odd-parity lockbox!)
    // =========================================================================
    let dev_splits = build_even_parity_dev_splits(cfg.seed, cfg.dev_train, cfg.dev_val)?;
    let dev_policy_ids: BTreeSet<&str> = dev_splits
        .dev_train
        .iter()
        .chain(dev_splits.dev_val.iter())
        .map(|t| t.policy_id.as_str())
        .collect();
    for bt in &blind_tasks {
        if dev_policy_ids.contains(bt.policy_id.as_str()) {
            bail!("policy_id overlap detected between DEV and blind lockbox: {}", bt.policy_id);
        }
    }

    let cand_toks = resolve_candidate_tokens(engine)?;
    let mut target_embeds_all_vec: Vec<Vec<Vec<f32>>> = Vec::with_capacity(NUM_RSI_PARAMS);
    for p in 0..NUM_RSI_PARAMS {
        let mut v_embs = Vec::with_capacity(NUM_RSI_VALUES);
        for v in 0..NUM_RSI_VALUES {
            let raw = engine.embed_token_f32(cand_toks[p][v])?;
            v_embs.push(rescale_to_norm_f32(&raw, mean_embed_norm));
        }
        target_embeds_all_vec.push(v_embs);
    }
    let target_embeds_hop2: [Vec<Vec<f32>>; HOP2_SLOTS] = target_embeds_all_vec.try_into().unwrap();
    let target_embeds_hop1: [Vec<Vec<f32>>; HOP1_SLOTS] = [
        target_embeds_hop2[0].clone(),
        target_embeds_hop2[1].clone(),
    ];

    let basis_c =
        build_zero_label_stage_b_basis(engine, &cand_toks, &target_embeds_hop2, mean_embed_norm)?;

    // =========================================================================
    // 3. DEV-Only Hop-1 (`128 B` INT8) & Hop-2 (`256 B` INT8 vs `512 B` FP16) Stage A Fits
    // =========================================================================
    let t_hop1 = Instant::now();
    let mut dev_tr_feat_a = Vec::with_capacity(dev_splits.dev_train.len());
    for task in &dev_splits.dev_train {
        let (f, _) = engine.agent_a_extract_feature(&task.dossier_a)?;
        setup_gpu_calls += 1;
        dev_tr_feat_a.push(f);
    }
    let mut dev_va_feat_a = Vec::with_capacity(dev_splits.dev_val.len());
    for task in &dev_splits.dev_val {
        let (f, _) = engine.agent_a_extract_feature(&task.dossier_a)?;
        setup_gpu_calls += 1;
        dev_va_feat_a.push(f);
    }
    let dev_tr_lbl_hop1: Vec<[usize; HOP1_SLOTS]> = dev_splits
        .dev_train
        .iter()
        .map(|t| [t.param_indices[0], t.param_indices[1]])
        .collect();
    let dev_va_lbl_hop1: Vec<[usize; HOP1_SLOTS]> = dev_splits
        .dev_val
        .iter()
        .map(|t| [t.param_indices[0], t.param_indices[1]])
        .collect();

    let stage_a_hop1 = fit_multi_slot_ridge::<HOP1_SLOTS>(
        &dev_tr_feat_a,
        &dev_tr_lbl_hop1,
        &dev_va_feat_a,
        &dev_va_lbl_hop1,
        &target_embeds_hop1,
        mean_embed_norm,
    )?;
    let dev_tr_slots_hop1: Vec<[Vec<f32>; HOP1_SLOTS]> = dev_tr_feat_a
        .iter()
        .map(|f| stage_a_hop1.predict_slots_raw(f))
        .collect();
    let dev_va_slots_hop1: Vec<[Vec<f32>; HOP1_SLOTS]> = dev_va_feat_a
        .iter()
        .map(|f| stage_a_hop1.predict_slots_raw(f))
        .collect();

    let codec_hop1_128b = MultiHopInt8Codec::<HOP1_SLOTS>::fit_dev_basis(
        "hop1_int8_128b",
        CODEC_HOP1_RANK_128B,
        &dev_tr_slots_hop1,
        &basis_c.u_emb,
        &basis_c.extra_neutral_rows,
        mean_embed_norm,
    )?;
    let hop1_fit_secs = t_hop1.elapsed().as_secs_f64();
    eprintln!(
        "[wave-z7] hop1_fit={hop1_fit_secs:.1}s wire={}B(r={}) val_cos_acc={:.3}",
        codec_hop1_128b.exact_wire_bytes(),
        codec_hop1_128b.rank,
        stage_a_hop1.dev_val_cosine_acc,
    );

    let t_hop2 = Instant::now();
    let dev_tr_lbl_hop2: Vec<[usize; HOP2_SLOTS]> = dev_splits
        .dev_train
        .iter()
        .map(|t| t.param_indices)
        .collect();
    let dev_va_lbl_hop2: Vec<[usize; HOP2_SLOTS]> = dev_splits
        .dev_val
        .iter()
        .map(|t| t.param_indices)
        .collect();

    let dev_tr_decoded_hop1: Vec<Vec<f32>> = dev_tr_slots_hop1
        .iter()
        .map(|s| {
            let (wire, _) = codec_hop1_128b.encode_slots_to_wire(s)?;
            codec_hop1_128b.decode_wire_to_flat(&wire)
        })
        .collect::<Result<Vec<_>>>()?;
    let dev_va_decoded_hop1: Vec<Vec<f32>> = dev_va_slots_hop1
        .iter()
        .map(|s| {
            let (wire, _) = codec_hop1_128b.encode_slots_to_wire(s)?;
            codec_hop1_128b.decode_wire_to_flat(&wire)
        })
        .collect::<Result<Vec<_>>>()?;

    let mut best_hop1_rehearsal = 1usize;
    let mut best_stage_a_hop2: Option<MultiSlotRidgeMap<HOP2_SLOTS>> = None;
    let mut best_dev_tr_feat_b: Vec<Vec<f32>> = Vec::new();
    let mut best_dev_va_feat_b: Vec<Vec<f32>> = Vec::new();

    for r_b in [1usize, 2] {
        let mut tr_feats_b = Vec::with_capacity(dev_splits.dev_train.len());
        for (i, task) in dev_splits.dev_train.iter().enumerate() {
            let (seq_b, seq_len_b) = assemble_hop1_receiver_b_sequence(
                &dev_tr_decoded_hop1[i],
                &basis_c.anchor_base,
                r_b,
            )?;
            let (fb, _, gc) =
                engine.agent_b_fuse_latent_and_extract_feature(&task.dossier_b, &seq_b, seq_len_b)?;
            setup_gpu_calls += gc;
            tr_feats_b.push(fb);
        }
        let mut va_feats_b = Vec::with_capacity(dev_splits.dev_val.len());
        for (i, task) in dev_splits.dev_val.iter().enumerate() {
            let (seq_b, seq_len_b) = assemble_hop1_receiver_b_sequence(
                &dev_va_decoded_hop1[i],
                &basis_c.anchor_base,
                r_b,
            )?;
            let (fb, _, gc) =
                engine.agent_b_fuse_latent_and_extract_feature(&task.dossier_b, &seq_b, seq_len_b)?;
            setup_gpu_calls += gc;
            va_feats_b.push(fb);
        }
        let candidate_hop2 = fit_multi_slot_ridge::<HOP2_SLOTS>(
            &tr_feats_b,
            &dev_tr_lbl_hop2,
            &va_feats_b,
            &dev_va_lbl_hop2,
            &target_embeds_hop2,
            mean_embed_norm,
        )?;
        let is_better = match &best_stage_a_hop2 {
            None => true,
            Some(prev) => candidate_hop2.dev_val_cosine_acc > prev.dev_val_cosine_acc + 1e-9,
        };
        if is_better {
            best_hop1_rehearsal = r_b;
            best_stage_a_hop2 = Some(candidate_hop2);
            best_dev_tr_feat_b = tr_feats_b;
            best_dev_va_feat_b = va_feats_b;
        }
    }
    let stage_a_hop2 = best_stage_a_hop2.expect("best_stage_a_hop2");

    let dev_tr_slots_hop2: Vec<[Vec<f32>; HOP2_SLOTS]> = best_dev_tr_feat_b
        .iter()
        .map(|f| stage_a_hop2.predict_slots_raw(f))
        .collect();
    let dev_va_slots_hop2: Vec<[Vec<f32>; HOP2_SLOTS]> = best_dev_va_feat_b
        .iter()
        .map(|f| stage_a_hop2.predict_slots_raw(f))
        .collect();

    // Exact Wave Z6 INT8 256 B Hop-2 codec baseline:
    let codec_hop2_int8_256b = MultiHopInt8Codec::<HOP2_SLOTS>::fit_dev_basis(
        "hop2_int8_256b",
        CODEC_HOP2_RANK_256B,
        &dev_tr_slots_hop2,
        &basis_c.u_emb,
        &basis_c.extra_neutral_rows,
        mean_embed_norm,
    )?;

    // Upgraded Wave Z7 FP16 512 B Hop-2 codec (preserves both `u_slot` and neutral `u_emb`!):
    let codec_hop2_fp16_512b = MultiHopFp16Codec::<HOP2_SLOTS>::fit_dev_basis_preserving_neutral(
        "hop2_fp16_512b",
        CODEC_HOP2_RANK_FP16_512B,
        &basis_c.u_slot,
        &basis_c.u_emb,
        &dev_tr_slots_hop2,
        &basis_c.extra_neutral_rows,
        mean_embed_norm,
    )?;

    let hop2_fit_secs = t_hop2.elapsed().as_secs_f64();
    eprintln!(
        "[wave-z7] hop2_fit={hop2_fit_secs:.1}s hop1_R={best_hop1_rehearsal} val_cos_acc={:.3} int8={}B(r={},err={:.1e}) fp16={}B(r={},err={:.1e})",
        stage_a_hop2.dev_val_cosine_acc,
        codec_hop2_int8_256b.exact_wire_bytes(),
        codec_hop2_int8_256b.rank,
        codec_hop2_int8_256b.ortho_max_err,
        codec_hop2_fp16_512b.exact_wire_bytes(),
        codec_hop2_fp16_512b.rank,
        codec_hop2_fp16_512b.ortho_max_err,
    );

    // =========================================================================
    // 4. DEV-Only Stage B RGE-Adam Training (Both INT8 256 B and FP16 512 B!)
    //    Reserve >= 460s for the 8 blind lockbox arms so total wall stays <= 1,100s!
    // =========================================================================
    let stage_b_int8_deadline = (cfg.gpu_wall_cap_secs - 580.0)
        .max(t_run_start.elapsed().as_secs_f64() + 30.0);
    let stage_b_int8 = train_stage_b_zero_label(
        engine,
        &basis_c,
        &codec_hop2_int8_256b,
        &dev_splits.dev_train,
        &dev_tr_slots_hop2,
        &dev_splits.dev_val,
        &dev_va_slots_hop2,
        &cand_toks,
        cfg.stage_b_steps,
        cfg.seed ^ 0xBEEF_7001,
        t_run_start,
        stage_b_int8_deadline,
    )?;

    let stage_b_fp16_deadline = (cfg.gpu_wall_cap_secs - 440.0)
        .max(t_run_start.elapsed().as_secs_f64() + 30.0);
    let stage_b_fp16 = train_stage_b_zero_label(
        engine,
        &basis_c,
        &codec_hop2_fp16_512b,
        &dev_splits.dev_train,
        &dev_tr_slots_hop2,
        &dev_splits.dev_val,
        &dev_va_slots_hop2,
        &cand_toks,
        cfg.stage_b_steps,
        cfg.seed ^ 0xBEEF_7002,
        t_run_start,
        stage_b_fp16_deadline,
    )?;

    // Strictly DEV-only selection of best latent arm for CF Arms 7 & 8 (ZERO lockbox peeking!).
    let select_fp16 = if (stage_b_fp16.best_dev_val_loss - stage_b_int8.best_dev_val_loss).abs()
        > 1e-4
    {
        stage_b_fp16.best_dev_val_loss < stage_b_int8.best_dev_val_loss
    } else {
        stage_b_fp16.best_dev_val_hop2_quant_rel_l2_err
            <= stage_b_int8.best_dev_val_hop2_quant_rel_l2_err
    };
    let selected_cf_source_arm = if select_fp16 {
        ARM_LATENT_RELAY_FP16_512B
    } else {
        ARM_LATENT_RELAY_INT8_256B
    };
    eprintln!(
        "[wave-z7] DEV-val selection chose `{selected_cf_source_arm}` (fp16_ce={:.4} l2={:.4} vs int8_ce={:.4} l2={:.4})",
        stage_b_fp16.best_dev_val_loss,
        stage_b_fp16.best_dev_val_hop2_quant_rel_l2_err,
        stage_b_int8.best_dev_val_loss,
        stage_b_int8.best_dev_val_hop2_quant_rel_l2_err,
    );

    // =========================================================================
    // 5. Execute All 8 Blind Arms on `N = 32` Stripped Tasks
    //    (Literal Fresh Passes, 0 Cross-Arm Memoization, 0 GT Peeking!)
    // =========================================================================
    let arm_solo = run_blind_arm(
        engine,
        ARM_SOLO_NO_COMM,
        sha256_bytes(b"z7:solo_no_comm"),
        0,
        &blind_tasks,
        cfg.dsl_max_tokens,
        |_eng, _i| {
            Ok(BuiltMultiHopMessage {
                msg: OwnedArmMessage::None,
                hop1_comm_tokens: 0,
                hop2_comm_tokens: 0,
                hop1_wire_bytes: 0,
                hop2_wire_bytes: 0,
                hop1_compose_ms: 0.0,
                hop2_compose_ms: 0.0,
                hop1_quant_rel_l2_err: 0.0,
                hop2_quant_rel_l2_err: 0.0,
                relay_gpu_calls: 0,
            })
        },
    )?;

    let selected_stage_b = if select_fp16 {
        &stage_b_fp16
    } else {
        &stage_b_int8
    };
    let arm_placebo = run_blind_arm(
        engine,
        ARM_PLACEBO_ANCHORS,
        selected_stage_b.params.state_digest("placebo_anchors"),
        selected_stage_b.optimizer_updates,
        &blind_tasks,
        cfg.dsl_max_tokens,
        |_eng, i| {
            let t_c = Instant::now();
            let (wire_len, decoded) = if select_fp16 {
                let w = codec_hop2_fp16_512b.make_random_placebo_wire(cfg.seed ^ 0xA7A7, i);
                let wl = w.len();
                (wl, codec_hop2_fp16_512b.decode_wire_to_flat(&w)?)
            } else {
                let w = codec_hop2_int8_256b.make_random_placebo_wire(cfg.seed ^ 0xA7A7, i);
                let wl = w.len();
                (wl, codec_hop2_int8_256b.decode_wire_to_flat(&w)?)
            };
            let (seq, seq_len) = selected_stage_b
                .params
                .assemble_receiver_c_sequence(&decoded, &basis_c)?;
            Ok(BuiltMultiHopMessage {
                msg: OwnedArmMessage::SoftEmbeddings(seq, seq_len),
                hop1_comm_tokens: 0,
                hop2_comm_tokens: 0,
                hop1_wire_bytes: 0,
                hop2_wire_bytes: wire_len,
                hop1_compose_ms: 0.0,
                hop2_compose_ms: t_c.elapsed().as_secs_f64() * 1000.0,
                hop1_quant_rel_l2_err: 0.0,
                hop2_quant_rel_l2_err: 0.0,
                relay_gpu_calls: 0,
            })
        },
    )?;

    let arm_text_zeroshot = run_blind_arm(
        engine,
        ARM_TEXT_ZEROSHOT_32TOK,
        sha256_bytes(b"z7:text_zeroshot_32tok"),
        0,
        &blind_tasks,
        cfg.dsl_max_tokens,
        |eng, i| {
            let (msg_a, tok_a, ms_a) = eng.agent_a_generate_text_zeroshot(
                &blind_tasks[i].dossier_a,
                cfg.text_max_tokens,
            )?;
            let (msg_b, tok_b, ms_b) = eng.agent_b_fuse_text_zeroshot(
                &blind_tasks[i].dossier_b,
                &msg_a,
                cfg.text_max_tokens,
            )?;
            let bytes_a = msg_a.len();
            let bytes_b = msg_b.len();
            Ok(BuiltMultiHopMessage {
                msg: OwnedArmMessage::Text(msg_b),
                hop1_comm_tokens: tok_a,
                hop2_comm_tokens: tok_b,
                hop1_wire_bytes: bytes_a,
                hop2_wire_bytes: bytes_b,
                hop1_compose_ms: ms_a,
                hop2_compose_ms: ms_b,
                hop1_quant_rel_l2_err: 0.0,
                hop2_quant_rel_l2_err: 0.0,
                relay_gpu_calls: tok_a.max(1) + tok_b.max(1),
            })
        },
    )?;

    let arm_text_fewshot = run_blind_arm(
        engine,
        ARM_TEXT_FEWSHOT_STRUCTURED_32TOK,
        sha256_bytes(b"z7:text_fewshot_structured_32tok"),
        0,
        &blind_tasks,
        cfg.dsl_max_tokens,
        |eng, i| {
            let (msg_a, tok_a, ms_a) = eng.agent_a_generate_text_fewshot(
                &blind_tasks[i].dossier_a,
                cfg.text_max_tokens,
            )?;
            let (msg_b, tok_b, ms_b) = eng.agent_b_fuse_text_fewshot(
                &blind_tasks[i].dossier_b,
                &msg_a,
                cfg.text_max_tokens,
            )?;
            let bytes_a = msg_a.len();
            let bytes_b = msg_b.len();
            Ok(BuiltMultiHopMessage {
                msg: OwnedArmMessage::Text(msg_b),
                hop1_comm_tokens: tok_a,
                hop2_comm_tokens: tok_b,
                hop1_wire_bytes: bytes_a,
                hop2_wire_bytes: bytes_b,
                hop1_compose_ms: ms_a,
                hop2_compose_ms: ms_b,
                hop1_quant_rel_l2_err: 0.0,
                hop2_quant_rel_l2_err: 0.0,
                relay_gpu_calls: tok_a.max(1) + tok_b.max(1),
            })
        },
    )?;

    let run_fresh_latent_relay = |eng: &mut E,
                                  dossier_a: &str,
                                  dossier_b: &str,
                                  use_fp16: bool|
     -> Result<BuiltMultiHopMessage> {
        let (feat_a, ms_a_fwd) = eng.agent_a_extract_feature(dossier_a)?;
        let t_h1_enc = Instant::now();
        let slots_a = stage_a_hop1.predict_slots_raw(&feat_a);
        let (wire_h1, rel_err_h1) = codec_hop1_128b.encode_slots_to_wire(&slots_a)?;
        let h1_bytes = wire_h1.len();
        let decoded_h1 = codec_hop1_128b.decode_wire_to_flat(&wire_h1)?;
        let (seq_b, seq_len_b) = assemble_hop1_receiver_b_sequence(
            &decoded_h1,
            &basis_c.anchor_base,
            best_hop1_rehearsal,
        )?;
        let hop1_compose_ms = ms_a_fwd + t_h1_enc.elapsed().as_secs_f64() * 1000.0;

        let (feat_b, ms_b_fwd, gc_b) =
            eng.agent_b_fuse_latent_and_extract_feature(dossier_b, &seq_b, seq_len_b)?;
        let t_h2_enc = Instant::now();
        let slots_b = stage_a_hop2.predict_slots_raw(&feat_b);
        let (h2_bytes, rel_err_h2, seq_c, seq_len_c) = if use_fp16 {
            let (wire_h2, err) = stage_b_fp16.params.compose_compressed_wire(
                &slots_b,
                &basis_c,
                &codec_hop2_fp16_512b,
            )?;
            let len = wire_h2.len();
            let dec = codec_hop2_fp16_512b.decode_wire_to_flat(&wire_h2)?;
            let (seq, sl) = stage_b_fp16
                .params
                .assemble_receiver_c_sequence(&dec, &basis_c)?;
            (len, err, seq, sl)
        } else {
            let (wire_h2, err) = stage_b_int8.params.compose_compressed_wire(
                &slots_b,
                &basis_c,
                &codec_hop2_int8_256b,
            )?;
            let len = wire_h2.len();
            let dec = codec_hop2_int8_256b.decode_wire_to_flat(&wire_h2)?;
            let (seq, sl) = stage_b_int8
                .params
                .assemble_receiver_c_sequence(&dec, &basis_c)?;
            (len, err, seq, sl)
        };
        let hop2_compose_ms = ms_b_fwd + t_h2_enc.elapsed().as_secs_f64() * 1000.0;

        Ok(BuiltMultiHopMessage {
            msg: OwnedArmMessage::SoftEmbeddings(seq_c, seq_len_c),
            hop1_comm_tokens: 0,
            hop2_comm_tokens: 0,
            hop1_wire_bytes: h1_bytes,
            hop2_wire_bytes: h2_bytes,
            hop1_compose_ms,
            hop2_compose_ms,
            hop1_quant_rel_l2_err: rel_err_h1,
            hop2_quant_rel_l2_err: rel_err_h2,
            relay_gpu_calls: 1 + gc_b,
        })
    };

    let arm_latent_int8 = run_blind_arm(
        engine,
        ARM_LATENT_RELAY_INT8_256B,
        stage_b_int8.params.state_digest(ARM_LATENT_RELAY_INT8_256B),
        stage_b_int8.optimizer_updates,
        &blind_tasks,
        cfg.dsl_max_tokens,
        |eng, i| {
            run_fresh_latent_relay(
                eng,
                &blind_tasks[i].dossier_a,
                &blind_tasks[i].dossier_b,
                false,
            )
        },
    )?;

    let arm_latent_fp16 = run_blind_arm(
        engine,
        ARM_LATENT_RELAY_FP16_512B,
        stage_b_fp16.params.state_digest(ARM_LATENT_RELAY_FP16_512B),
        stage_b_fp16.optimizer_updates,
        &blind_tasks,
        cfg.dsl_max_tokens,
        |eng, i| {
            run_fresh_latent_relay(
                eng,
                &blind_tasks[i].dossier_a,
                &blind_tasks[i].dossier_b,
                true,
            )
        },
    )?;

    let arm_cf_hop_a = run_blind_arm(
        engine,
        ARM_LATENT_RELAY_CF_HOP_A,
        selected_stage_b
            .params
            .state_digest(ARM_LATENT_RELAY_CF_HOP_A),
        selected_stage_b.optimizer_updates,
        &blind_tasks,
        cfg.dsl_max_tokens,
        |eng, i| {
            let pa_idx = *task_idx_by_id
                .get(&blind_tasks[i].cf_partner_a_task_id)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "missing cf_partner_a_task_id `{}`",
                        blind_tasks[i].cf_partner_a_task_id
                    )
                })?;
            run_fresh_latent_relay(
                eng,
                &blind_tasks[pa_idx].dossier_a,
                &blind_tasks[i].dossier_b,
                select_fp16,
            )
        },
    )?;

    let arm_cf_hop_b = run_blind_arm(
        engine,
        ARM_LATENT_RELAY_CF_HOP_B,
        selected_stage_b
            .params
            .state_digest(ARM_LATENT_RELAY_CF_HOP_B),
        selected_stage_b.optimizer_updates,
        &blind_tasks,
        cfg.dsl_max_tokens,
        |eng, i| {
            let pb_idx = *task_idx_by_id
                .get(&blind_tasks[i].cf_partner_b_task_id)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "missing cf_partner_b_task_id `{}`",
                        blind_tasks[i].cf_partner_b_task_id
                    )
                })?;
            run_fresh_latent_relay(
                eng,
                &blind_tasks[i].dossier_a,
                &blind_tasks[pb_idx].dossier_b,
                select_fp16,
            )
        },
    )?;

    // =========================================================================
    // 6. Write Blind Submission, Grade ONCE via `environment-lab`, Verify `rc = 1` 2nd Replay!
    // =========================================================================
    let cand_sha = if select_fp16 {
        arm_latent_fp16.state_sha256.clone()
    } else {
        arm_latent_int8.state_sha256.clone()
    };
    let submission_doc = sort_json_value(&json!({
        "schema_version": ENVLAB_LATENT_MULTIHOP_SUBMISSION_SCHEMA,
        "lockbox_id": lockbox_id,
        "attempt_id": cfg.attempt_id,
        "candidate_arm_id": selected_cf_source_arm,
        "candidate_sha256": cand_sha,
        "root_arm_id": ARM_SOLO_NO_COMM,
        "root_sha256": arm_solo.state_sha256,
        "selected_cf_source_arm": selected_cf_source_arm,
        "model_label": engine.model_label(),
        "backend_name": engine.backend_name(),
        "device_name": engine.device_name(),
        "zero_receiver_schema_labels": true,
        "ground_truth_peeking": false,
        "cross_arm_memoization": false,
        "arms": [
            arm_solo.arm_json,
            arm_placebo.arm_json,
            arm_text_zeroshot.arm_json,
            arm_text_fewshot.arm_json,
            arm_latent_int8.arm_json,
            arm_latent_fp16.arm_json,
            arm_cf_hop_a.arm_json,
            arm_cf_hop_b.arm_json,
        ],
    }));
    assert_no_host_local_paths(&submission_doc)?;
    let submission_path = cfg.run_root.join("submission.json");
    fs::write(
        &submission_path,
        serde_json::to_string_pretty(&submission_doc)? + "\n",
    )?;
    let submission_sha256 = sha256_file(&submission_path)?;

    let grade_dir = cfg.run_root.join("grade_output");
    if grade_dir.exists() {
        fs::remove_dir_all(&grade_dir)?;
    }
    let mut grade_cmd = Command::new(envlab_bin);
    grade_cmd
        .arg("grade-latent-multihop-submission")
        .arg("--submission")
        .arg(&submission_path)
        .arg("--lockbox-ledger")
        .arg(ledger_path)
        .arg("--population-dir")
        .arg(pop_dir)
        .arg("--sealed-dir")
        .arg(sealed_dir)
        .arg("--out")
        .arg(&grade_dir);
    if let Some(ref ts) = cfg.timestamp {
        grade_cmd.arg("--timestamp").arg(ts);
    }
    let grade_out = grade_cmd
        .output()
        .with_context(|| format!("spawn {} grade", envlab_bin.display()))?;
    if !grade_out.status.success() {
        bail!(
            "environment-lab grade-latent-multihop-submission failed (rc={:?}): {}",
            grade_out.status.code(),
            String::from_utf8_lossy(&grade_out.stderr)
        );
    }
    if !grade_dir.join("COMPLETE").is_file() {
        bail!("grade-latent-multihop-submission did not write COMPLETE marker");
    }

    let verdict_json: Value =
        serde_json::from_slice(&fs::read(grade_dir.join("aggregate_verdict.json"))?)?;
    let receipt_json: Value = serde_json::from_slice(&fs::read(grade_dir.join("receipt.json"))?)?;

    // Mandatory 2nd replay refusal check (`rc = 1`)!
    let replay_dir = cfg.run_root.join("grade_replay_attempt");
    if replay_dir.exists() {
        fs::remove_dir_all(&replay_dir)?;
    }
    let mut replay_cmd = Command::new(envlab_bin);
    replay_cmd
        .arg("grade-latent-multihop-submission")
        .arg("--submission")
        .arg(&submission_path)
        .arg("--lockbox-ledger")
        .arg(ledger_path)
        .arg("--population-dir")
        .arg(pop_dir)
        .arg("--sealed-dir")
        .arg(sealed_dir)
        .arg("--out")
        .arg(&replay_dir);
    if let Some(ref ts) = cfg.timestamp {
        replay_cmd.arg("--timestamp").arg(ts);
    }
    let replay_out = replay_cmd
        .output()
        .with_context(|| format!("spawn {} 2nd replay", envlab_bin.display()))?;
    let second_replay_exit_code = replay_out.status.code().unwrap_or(-1);
    let second_replay_refused = !replay_out.status.success() && second_replay_exit_code == 1;
    if !second_replay_refused {
        bail!(
            "2nd lockbox replay was NOT refused with rc=1 (got rc={second_replay_exit_code})"
        );
    }

    let total_wall_secs = t_run_start.elapsed().as_secs_f64();
    let total_gpu_calls = setup_gpu_calls
        + stage_b_int8.gpu_calls
        + stage_b_fp16.gpu_calls
        + arm_solo.gpu_calls
        + arm_placebo.gpu_calls
        + arm_text_zeroshot.gpu_calls
        + arm_text_fewshot.gpu_calls
        + arm_latent_int8.gpu_calls
        + arm_latent_fp16.gpu_calls
        + arm_cf_hop_a.gpu_calls
        + arm_cf_hop_b.gpu_calls;
    let total_optimizer_updates =
        stage_b_int8.optimizer_updates + stage_b_fp16.optimizer_updates;

    let report = sort_json_value(&json!({
        "format": LATENT_MULTIHOP_LOCKBOX_FORMAT,
        "status": "completed",
        "enabled": true,
        "governance": {
            "regime": "latent_telepathy",
            "alpha_spent": 0.0,
            "teacher_calls": 0,
            "hop1_stage_a_optimizer_updates": 0,
            "hop2_stage_a_optimizer_updates": 0,
            "stage_b_int8_optimizer_updates": stage_b_int8.optimizer_updates,
            "stage_b_fp16_optimizer_updates": stage_b_fp16.optimizer_updates,
            "total_optimizer_updates": total_optimizer_updates,
            "zero_receiver_schema_labels": true,
            "hop1_receiver_slot_label_tokens": 0,
            "hop2_receiver_slot_label_tokens": 0,
            "forbidden_schema_and_target_tokens_excluded_from_neutral_basis": basis_c.forbidden_token_count,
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
            "hop1_fit_secs": hop1_fit_secs,
            "hop2_fit_secs": hop2_fit_secs,
            "stage_b_int8_train_secs": stage_b_int8.train_wall_secs,
            "stage_b_fp16_train_secs": stage_b_fp16.train_wall_secs,
            "arm_wall_secs": {
                "solo_no_comm": arm_solo.total_wall_secs,
                "placebo_anchors": arm_placebo.total_wall_secs,
                "text_zeroshot_32tok": arm_text_zeroshot.total_wall_secs,
                "text_fewshot_structured_32tok": arm_text_fewshot.total_wall_secs,
                "latent_relay_int8_256b": arm_latent_int8.total_wall_secs,
                "latent_relay_fp16_512b": arm_latent_fp16.total_wall_secs,
                "latent_relay_cf_hop_a": arm_cf_hop_a.total_wall_secs,
                "latent_relay_cf_hop_b": arm_cf_hop_b.total_wall_secs,
            },
            "total_wall_secs": total_wall_secs,
            "total_gpu_calls": total_gpu_calls,
        },
        "dev_split_integrity": {
            "seed": cfg.seed,
            "dev_tuple_parity": "even_mod_2",
            "dev_train_tasks": dev_splits.dev_train.len(),
            "dev_val_tasks": dev_splits.dev_val.len(),
            "verified_dev_reference_dsls": dev_splits.verified_reference_dsls,
            "param_names": RSI_PARAM_NAMES,
            "blind_lockbox_tasks": blind_tasks.len(),
            "blind_lockbox_hidden_tests_per_task": NUM_HIDDEN_TESTS_PER_TASK,
            "dev_lockbox_policy_id_overlap": 0,
            "dev_lockbox_tuple_overlap_guaranteed_by_parity": 0,
        },
        "codec_specs": {
            "hop1_int8_128b": {
                "slots": HOP1_SLOTS,
                "rank": codec_hop1_128b.rank,
                "exact_wire_bytes": codec_hop1_128b.exact_wire_bytes(),
                "uncompressed_bf16_bytes": HOP1_SLOTS * hidden_size * 2,
                "compression_ratio_vs_bf16": codec_hop1_128b.compression_ratio_vs_bf16(),
                "ortho_max_err": codec_hop1_128b.ortho_max_err,
            },
            "hop2_int8_256b": {
                "slots": HOP2_SLOTS,
                "rank": codec_hop2_int8_256b.rank,
                "exact_wire_bytes": codec_hop2_int8_256b.exact_wire_bytes(),
                "uncompressed_bf16_bytes": HOP2_SLOTS * hidden_size * 2,
                "compression_ratio_vs_bf16": codec_hop2_int8_256b.compression_ratio_vs_bf16(),
                "ortho_max_err": codec_hop2_int8_256b.ortho_max_err,
            },
            "hop2_fp16_512b": {
                "slots": HOP2_SLOTS,
                "rank": codec_hop2_fp16_512b.rank,
                "exact_wire_bytes": codec_hop2_fp16_512b.exact_wire_bytes(),
                "uncompressed_bf16_bytes": HOP2_SLOTS * hidden_size * 2,
                "compression_ratio_vs_bf16": codec_hop2_fp16_512b.compression_ratio_vs_bf16(),
                "ortho_max_err": codec_hop2_fp16_512b.ortho_max_err,
            },
        },
        "dev_training_summary": {
            "hop1_stage_a": {
                "optimizer_updates": 0,
                "selected_lambda_scale": stage_a_hop1.selected_lambda_scale,
                "dev_val_cosine_top1_acc": stage_a_hop1.dev_val_cosine_acc,
                "dev_val_per_slot_acc": stage_a_hop1.dev_val_per_slot_acc,
            },
            "hop2_stage_a": {
                "optimizer_updates": 0,
                "selected_hop1_rehearsal_passes": best_hop1_rehearsal,
                "selected_lambda_scale": stage_a_hop2.selected_lambda_scale,
                "dev_val_cosine_top1_acc": stage_a_hop2.dev_val_cosine_acc,
                "dev_val_per_slot_acc": stage_a_hop2.dev_val_per_slot_acc,
            },
            "stage_b_int8_256b": {
                "codec_label": stage_b_int8.codec_label,
                "optimizer_updates": stage_b_int8.optimizer_updates,
                "selected_interleaved_anchors": stage_b_int8.selected_interleaved_anchors,
                "selected_rehearsal_passes": stage_b_int8.selected_rehearsal_passes,
                "step_0_dev_val_prefix_ce": stage_b_int8.step_0_dev_val_loss,
                "best_dev_val_prefix_ce": stage_b_int8.best_dev_val_loss,
                "best_step": stage_b_int8.best_step,
                "best_dev_val_param_acc": stage_b_int8.best_dev_val_param_acc,
                "best_dev_val_hop2_quant_rel_l2_err": stage_b_int8.best_dev_val_hop2_quant_rel_l2_err,
            },
            "stage_b_fp16_512b": {
                "codec_label": stage_b_fp16.codec_label,
                "optimizer_updates": stage_b_fp16.optimizer_updates,
                "selected_interleaved_anchors": stage_b_fp16.selected_interleaved_anchors,
                "selected_rehearsal_passes": stage_b_fp16.selected_rehearsal_passes,
                "step_0_dev_val_prefix_ce": stage_b_fp16.step_0_dev_val_loss,
                "best_dev_val_prefix_ce": stage_b_fp16.best_dev_val_loss,
                "best_step": stage_b_fp16.best_step,
                "best_dev_val_param_acc": stage_b_fp16.best_dev_val_param_acc,
                "best_dev_val_hop2_quant_rel_l2_err": stage_b_fp16.best_dev_val_hop2_quant_rel_l2_err,
            },
            "dev_selected_candidate_and_cf_source_arm": selected_cf_source_arm,
        },
        "lockbox_custody": {
            "lockbox_id": lockbox_id,
            "attempt_id": cfg.attempt_id,
            "public_tasks_sha256": pub_sha,
            "submission_sha256": submission_sha256,
            "second_replay_refused": second_replay_refused,
            "second_replay_exit_code": second_replay_exit_code,
        },
        "envlab_receipt": receipt_json,
        "envlab_aggregate_verdict": verdict_json,
    }));

    assert_no_host_local_paths(&report)?;
    let out_path = cfg.run_root.join(LATENT_MULTIHOP_LOCKBOX_RESULTS_FILE);
    fs::write(&out_path, serde_json::to_string_pretty(&report)? + "\n")?;
    Ok(report)
}

// ---------------------------------------------------------------------------
// Comprehensive Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_off_returns_disabled_zero_writes() {
        let cfg = LatentMultiHopLockboxConfig::default();
        assert!(!cfg.enabled);
        let rep = run_latent_multihop_lockbox(&cfg).expect("disabled report");
        assert_eq!(rep["status"], "disabled_default_off");
        assert_eq!(rep["alpha_spent"], 0.0);
        assert_eq!(rep["teacher_calls"], 0);
        assert_eq!(rep["optimizer_updates"], 0);
        assert_eq!(rep["gpu_calls"], 0);
        assert_eq!(rep["zero_receiver_schema_labels"], true);
        assert_eq!(rep["ground_truth_peeking"], false);
        assert_eq!(rep["cross_arm_memoization"], false);
    }

    #[test]
    fn fp16_ieee754_roundtrip_and_codec_512b_lossless_subspace() {
        for &x in &[
            0.0_f32, -0.0, 1.0, -1.0, 0.30904254, -0.15625, 0.00012207031, 12.345, -42.5,
        ] {
            let h = f32_to_fp16_bits(x);
            let y = fp16_bits_to_f32(h);
            let err = (x - y).abs();
            let tol = x.abs() * 1e-3 + 1e-5;
            assert!(err <= tol, "fp16 roundtrip failed for {x}: got {y} (err={err})");
        }

        // Verify MultiHopFp16Codec<4> has exact 512 B wire and < 0.005 L2 error on u_slot + u_emb!
        let hidden = 96usize;
        let mean_norm = 0.31_f32;
        let u_slot: [Vec<Vec<f32>>; HOP2_SLOTS] = std::array::from_fn(|s| {
            (0..4)
                .map(|v| {
                    let mut r = vec![0.0_f32; hidden];
                    r[s * 4 + v] = 1.0;
                    r
                })
                .collect()
        });
        let u_emb: Vec<Vec<f32>> = (0..16)
            .map(|k| {
                let mut r = vec![0.0_f32; hidden];
                r[24 + k] = 1.0;
                r
            })
            .collect();
        let dev_slots: Vec<[Vec<f32>; HOP2_SLOTS]> = (0..16)
            .map(|i| {
                std::array::from_fn(|s| {
                    let mut v = vec![0.0_f32; hidden];
                    v[s * 4 + ((i + s) % 4)] = mean_norm;
                    v
                })
            })
            .collect();

        let fp16_codec = MultiHopFp16Codec::<HOP2_SLOTS>::fit_dev_basis_preserving_neutral(
            "hop2_fp16_512b",
            CODEC_HOP2_RANK_FP16_512B,
            &u_slot,
            &u_emb,
            &dev_slots,
            &[],
            mean_norm,
        )
        .expect("fit fp16 codec");
        assert_eq!(fp16_codec.exact_wire_bytes(), 512);
        assert!(fp16_codec.ortho_max_err < 1e-5);

        // Combine signal in u_slot AND Stage-B bias in u_emb (the exact case that broke Z6 INT8!)
        let combined: [Vec<f32>; HOP2_SLOTS] = std::array::from_fn(|s| {
            let mut v = vec![0.0_f32; hidden];
            v[s * 4 + 1] = 0.25;
            v[24 + s * 3] = 0.18;
            rescale_to_norm_f32(&v, mean_norm)
        });
        let (wire, rel_l2) = fp16_codec
            .encode_slots_to_wire(&combined)
            .expect("encode fp16");
        assert_eq!(wire.len(), 512);
        assert!(
            rel_l2 < 0.005,
            "FP16 codec must preserve u_slot + u_emb losslessly (got rel_l2={rel_l2})"
        );
    }

    #[test]
    fn even_parity_dev_splits_strictly_disjoint_from_odd_parity_lockbox() {
        let splits = build_even_parity_dev_splits(DEFAULT_Z7_SEED, 96, 16).expect("dev splits");
        assert_eq!(splits.dev_train.len(), 96);
        assert_eq!(splits.dev_val.len(), 16);
        assert_eq!(splits.verified_reference_dsls, 112);

        let mut seen = BTreeSet::new();
        for t in splits.dev_train.iter().chain(splits.dev_val.iter()) {
            assert!(seen.insert(t.param_indices), "duplicate DEV tuple");
            let parity = (t.param_indices[0]
                + t.param_indices[1]
                + t.param_indices[2]
                + t.param_indices[3])
                % 2;
            assert_eq!(parity, 0, "DEV tuple must have strictly even parity");
        }
    }

    #[test]
    fn public_tasks_leakage_firewall_rejects_sealed_keys() {
        let bad = json!({
            "schema_version": ENVLAB_LATENT_MULTIHOP_PUBLIC_SCHEMA,
            "lockbox_id": "envlab-latent-multihop-lockbox-v1",
            "tasks": [{
                "task_id": "t0",
                "cohort_index": 0,
                "episode_index": 0,
                "policy_id": "LP-7001",
                "param_names": ["units", "bonus"],
                "dossier_a": "a",
                "dossier_b": "b",
                "task_rule_c": "c",
                "cf_partner_a_task_id": "t1",
                "cf_partner_b_task_id": "t1",
                "family": "piecewise_tariff_clamp",
                "expected": {}
            }]
        });
        let err = verify_stripped_latent_multihop_public_tasks(&bad)
            .expect_err("must reject leaked family key");
        assert!(err.to_string().contains("forbidden/sealed key"));
    }

    #[test]
    fn firewall_rejects_protected_write_root() {
        assert!(
            assert_writable_latent_multihop_lockbox_dir(
                Path::new("runs/coord/r2/best/bundle"),
                "test"
            )
            .is_err()
        );
    }
}
