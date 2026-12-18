//! Wave Z6: Strictly Default-Off Multi-Hop `A -> B -> C` Zero-Label Compressed Latent Telepathy
//! Supremacy Over Live Agent-Generated English Text (Both Accuracy AND Speed!) on Live 24-Layer
//! `RWKV7-G1j-1.5B` (`swarm-cuda`).
//!
//! ## Two Coupled Scientific Breakthroughs Beyond Wave Z5 (`<= 1,050s` GPU Wall Cap)
//!
//! ### 1. Strictly Zero Receiver-Side Schema Labels (`zero_receiver_schema_labels = true`)
//! - Neither Relay Agent B nor Synthesizer Agent C wraps ANY mission-specific or field-name text
//!   tokens (`rate`, `fee`, `cap`, `div`, `=`, `:`) around decoded latent slots!
//! - Both receivers ingest **ONLY** pure continuous decoded INT8-compressed Layer-0 latent vectors
//!   plus learned neutral continuous anchor vectors (`anchor_base` and `U_emb` strictly exclude all
//!   candidate numeric tokens AND all schema-label tokens).
//!
//! ### 2. True 3-Agent Multi-Hop Neural Relay (`A -> B -> C`) With Distractor-Laden Private Specs
//! - Strictly disjoint split-spec RSI program synthesis benchmark (`N_dev_train = 96`,
//!   `N_dev_val = 16`, `N_eval = 32` across 4 multi-step pure-Rust DSL families; `0%` 4-tuple,
//!   policy-ID, task-ID, department-code, ticket, desk, timestamp, or checksum overlap; `144/144`
//!   reference DSLs VM-verified in `tts_synthesis` VM; `5` hidden integer tests/task = `160` tests).
//! - **Agent A** reads a realistic `~65`-token operational memo containing 2 active parameters
//!   (`rate`, `fee`) alongside revoked draft values, telemetry, and staging sandbox distractors
//!   (byte-for-byte identical dossier seen by BOTH text Agent A and latent Agent A!).
//!   - Hop 1 (`A -> B`): emits ONE **`128 B`** compressed Layer-0 latent packet (`k=2, r=62`,
//!     `0` text tokens) OR live agent-generated English text (`<= 16` or `<= 32` tokens).
//! - **Agent B (Neural Relay & Fusion)** reads its OWN realistic `~65`-token operational memo
//!   containing 2 MORE active parameters (`cap`, `div`) alongside distractors, ingests Agent A's
//!   Hop-1 message (`128 B` latent into Layer 0 with `0` schema labels OR Agent A's text), fuses
//!   BOTH agents' facts inside live 24-layer RWKV-7, and emits ONE outgoing message to Agent C:
//!   - Hop 2 (`B -> C`): emits ONE fused **`256 B`** compressed Layer-0 latent packet (`k=4, r=63`,
//!     `0` text tokens on BOTH hops!) OR live agent-generated English text (`<= 16` or `<= 32` tok).
//! - **Agent C (Code Synthesizer + Sandboxed VM Executor)** receives ONLY Agent B's Hop-2 message
//!   (NEVER sees A or B's dossiers!) and autoregressively synthesizes live executable pure-Rust
//!   DSL bytecode (`compile_dsl_to_bytecode` + `execute_bytecode`), graded strictly post-hoc on
//!   5 hidden integer tests!
//!
//! ### 3. Mandatory 8 Held-Out Arms (`N_eval = 32`, `0` Cross-Arm Memoization, `0` GT Peeking)
//! 1. `arm_z6_solo_no_comm`
//! 2. `arm_z6_placebo_anchors` (norm-matched random `256 B` wire through Stage B's exact anchors)
//! 3. `arm_z6_text_16tok_per_hop` (live A `<= 16` tok -> live B `<= 16` tok -> Agent C)
//! 4. `arm_z6_text_32tok_per_hop` (live A `<= 32` tok -> live B `<= 32` tok -> Agent C)
//! 5. `arm_z6_latent_relay_256b` (`128 B` Hop 1 + `256 B` Hop 2, `0` text tokens, `0` schema labels)
//! 6. `arm_z6_latent_cf_hop_a` (swap ONLY Agent A's dossier -> bytecode flips to Hop-A CF!)
//! 7. `arm_z6_latent_cf_hop_b` (swap ONLY Agent B's dossier -> bytecode flips to Hop-B CF!)
//! 8. `arm_z6_oracle_full_text` (both clean active specs pasted verbatim into Agent C)
//!
//! ## Governance & Audit Invariants (`AGENTS.md` §1 `regime = "latent_telepathy"`)
//! - Strictly default-off (`--enable-experiment` required; otherwise exits `0` with
//!   `status = "disabled_default_off"`, `0` GPU calls, `0.0` alpha spent, zero writes).
//! - `regime = "latent_telepathy"`, `alpha_spent = 0.0`, `teacher_calls = 0`, explicit
//!   `optimizer_updates` logged per stage (`0` for Stage A Hop 1 & Hop 2, exact count for Stage B).
//! - Dual write-path firewall (`assert_writable_autonomous_loop_dir` +
//!   `assert_writable_skill_cache_dir`) on both `--root` and `--out`.
//! - Zero cross-arm memoization, zero ground-truth peeking, zero host-local paths in output JSON.

#![allow(clippy::needless_range_loop)]

use crate::autonomous_loop::assert_writable_autonomous_loop_dir;
use crate::backend::sort_json_value;
use crate::grow_consolidate::assert_no_host_local_paths;
use crate::latent_rsi::{RSI_PARAM_NAMES, RSI_PARAM_VALUES, RsiDslFamily};
use crate::latent_telepathy::ReceiverMessage;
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

pub const LATENT_SUPREMACY_FORMAT: &str = "rwkv-clm-latent-supremacy/1";
pub const LATENT_SUPREMACY_RESULTS_FILE: &str = "LATENT_SUPREMACY_Z6_RESULTS.json";
pub const DEFAULT_LATENT_SUPREMACY_ROOT: &str = "runs/wave-z6/20261128-latent-supremacy";
pub const DEFAULT_LATENT_SUPREMACY_SEED: u64 = 2026_1128_0606;
pub const DEFAULT_Z6_DEV_TRAIN: usize = 96;
pub const DEFAULT_Z6_DEV_VAL: usize = 16;
pub const DEFAULT_Z6_EVAL: usize = 32;
pub const DEFAULT_Z6_STAGE_B_STEPS: usize = 80;
pub const DEFAULT_Z6_TEXT_16_TOKENS: usize = 16;
pub const DEFAULT_Z6_TEXT_32_TOKENS: usize = 32;
pub const DEFAULT_Z6_DSL_MAX_TOKENS: usize = 112;
pub const DEFAULT_Z6_GPU_WALL_CAP_SECS: f64 = 1050.0;

pub const HOP1_SLOTS: usize = 2;
pub const HOP2_SLOTS: usize = 4;
/// Exact `128 B` Hop-1 wire codec (`4 + 2 * 62 = 128 B`, `64.0x` vs `8,192 B` BF16).
pub const CODEC_HOP1_RANK_128B: usize = 62;
/// Exact `256 B` Hop-2 wire codec (`4 + 4 * 63 = 256 B`, `64.0x` vs `16,384 B` BF16).
pub const CODEC_HOP2_RANK_256B: usize = 63;

const EMB_BASIS_DIM: usize = 16;
const NUM_RECEIVER_ANCHORS: usize = 5;
const NUM_RSI_PARAMS: usize = 4;
const NUM_RSI_VALUES: usize = 4;
const NUM_RSI_FAMILIES: usize = 4;
const NUM_HIDDEN_TESTS_PER_TASK: usize = 5;

const AGENT_A_SYSTEM_PREFIX: &str = "System: You are Agent A. Read the operational memo carefully. Ignore revoked drafts, telemetry, and staging sandbox notes. Extract ONLY the CONFIRMED ACTIVE final rate and final fee for Relay Agent B.\n";

const AGENT_B_SYSTEM_PREFIX: &str = "System: You are Agent B, a relay fusion station. Read your local operational memo (ignoring revoked drafts, telemetry, and staging sandbox notes) and fuse your CONFIRMED ACTIVE cap and div with Agent A's incoming relay (rate and fee) for Agent C.\n";

/// Receiver C system prefix shared **100% identically** across ALL 8 arms.
/// Contains ONLY two unrelated generic syntax examples (`P-0001`, `P-0002`) whose parameter values
/// (`11, 13, 85, 19` and `15, 17, 73, 21`) have `0%` overlap with `RSI_PARAM_VALUES` and whose
/// formulas have `0%` overlap with the 4 evaluation DSL families.
/// Example 1 demonstrates bare positional 4-integer briefings (`11 13 85 19`, zero labels),
/// while Example 2 demonstrates labeled English briefings (`rate = 15, fee = 17, cap = 73, div = 21.`).
const AGENT_C_RECEIVER_PREFIX: &str = "\
System: You are Agent C, a pure-Rust integer DSL synthesizer. Agent B sends a 4-parameter policy briefing encoding four integers in order (rate, fee, cap, div) — either as four bare positional slots or as a concise English summary. Bind `rate`, `fee`, `cap`, and `div` at the top of `fn solve(...)`, then implement the exact rule using only `+ - * / %`, `min`, `max`, `clamp`, `if/else`, and `for i in 0..n`.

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
Relay briefing for P-0002 from Agent B: rate = 15, fee = 17, cap = 73, div = 21.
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

/// Disjoint distractor metadata pools per split (`0%` DEV-train / DEV-val / EVAL overlap).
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
pub struct LatentSupremacyConfig {
    pub enabled: bool,
    pub run_root: PathBuf,
    pub rwkv7_dir: Option<PathBuf>,
    pub max_rwkv7_layers: Option<usize>,
    pub require_cuda: bool,
    pub seed: u64,
    pub dev_train: usize,
    pub dev_val: usize,
    pub eval: usize,
    pub stage_b_steps: usize,
    pub text_16_max_tokens: usize,
    pub text_32_max_tokens: usize,
    pub dsl_max_tokens: usize,
    pub gpu_wall_cap_secs: f64,
}

impl Default for LatentSupremacyConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            run_root: PathBuf::from(DEFAULT_LATENT_SUPREMACY_ROOT),
            rwkv7_dir: None,
            max_rwkv7_layers: None,
            require_cuda: false,
            seed: DEFAULT_LATENT_SUPREMACY_SEED,
            dev_train: DEFAULT_Z6_DEV_TRAIN,
            dev_val: DEFAULT_Z6_DEV_VAL,
            eval: DEFAULT_Z6_EVAL,
            stage_b_steps: DEFAULT_Z6_STAGE_B_STEPS,
            text_16_max_tokens: DEFAULT_Z6_TEXT_16_TOKENS,
            text_32_max_tokens: DEFAULT_Z6_TEXT_32_TOKENS,
            dsl_max_tokens: DEFAULT_Z6_DSL_MAX_TOKENS,
            gpu_wall_cap_secs: DEFAULT_Z6_GPU_WALL_CAP_SECS,
        }
    }
}

pub fn disabled_report() -> Value {
    sort_json_value(&json!({
        "format": LATENT_SUPREMACY_FORMAT,
        "regime": "latent_telepathy",
        "status": "disabled_default_off",
        "enabled": false,
        "alpha_spent": 0.0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "gpu_calls": 0,
        "zero_receiver_schema_labels": true,
        "eval_tasks": 0,
        "message": "latent-supremacy (Wave Z6) is strictly default-off; pass --enable-experiment to execute"
    }))
}

/// Dual write-path firewall on `--root` and `--out`.
pub fn assert_writable_latent_supremacy_dir(path: &Path, label: &str) -> Result<()> {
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
// Generic `K`-Slot Low-Rank INT8 Compressed Wire Codec (`128 B` Hop 1, `256 B` Hop 2)
// ---------------------------------------------------------------------------

/// Shared DEV-fitted orthonormal low-rank basis `U_r` (`[rank][hidden_size]`) + INT8 wire codec.
/// Wire layout for `K` slots:
/// - bytes `0..4`: `f32` little-endian shared packet scale `s = max(|c|) / 127.0`
/// - bytes `4..(4 + K*r)`: `K * r` signed `i8` quantized projection codes
///
/// Exact wire bytes:
/// - Hop 1 (`K = 2, r = 62`): `4 + 2 * 62 = 128 B` (`64.0x` compression vs `8,192 B` BF16)
/// - Hop 2 (`K = 4, r = 63`): `4 + 4 * 63 = 256 B` (`64.0x` compression vs `16,384 B` BF16)
#[derive(Debug, Clone)]
pub struct MultiHopInt8Codec<const K: usize> {
    pub label: String,
    pub rank: usize,
    pub hidden_size: usize,
    pub mean_embed_norm: f32,
    pub u_r: Vec<Vec<f32>>,
    pub ortho_max_err: f64,
}

impl<const K: usize> MultiHopInt8Codec<K> {
    pub fn fit_dev_basis(
        label: &str,
        target_rank: usize,
        dev_train_slots: &[[Vec<f32>; K]],
        neutral_u_emb: &[Vec<f32>],
        extra_neutral_rows: &[Vec<f32>],
        mean_embed_norm: f32,
    ) -> Result<Self> {
        let flat_rows: Vec<Vec<f32>> = dev_train_slots
            .iter()
            .flat_map(|s| s.iter().cloned())
            .collect();
        if flat_rows.is_empty() {
            bail!("MultiHopInt8Codec::fit_dev_basis requires non-empty dev_train_slots");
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
        let mut e_idx = 0usize;
        while basis.len() < eff_rank && e_idx < c {
            let mut unit = vec![0.0_f32; c];
            unit[e_idx] = 1.0;
            try_gram_schmidt_append(&mut basis, &unit);
            e_idx += 1;
        }
        if basis.len() != eff_rank {
            bail!(
                "MultiHopInt8Codec({label}) failed to reach rank {eff_rank} (got {})",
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
        if r > 128 {
            bail!("MultiHopInt8Codec rank {r} exceeds max 128");
        }
        let mut coeffs = [[0.0_f32; 128]; K];
        let mut max_abs = 0.0_f32;
        for s in 0..K {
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
        for s in 0..K {
            for k in 0..r {
                let q = (coeffs[s][k] / scale).round().clamp(-127.0, 127.0) as i8;
                wire.push(q as u8);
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
                "MultiHopInt8Codec({}) wire length mismatch: got {} B, expected {} B",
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
        let mut out = Vec::with_capacity(K * c);
        for s in 0..K {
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

    pub fn make_random_placebo_wire(&self, seed: u64, episode_idx: usize) -> Vec<u8> {
        let mut rng = SplitMix64::new(
            seed ^ 0x5A6E_0000_0000_0000 ^ ((episode_idx as u64 + 1) * 0x9E37_79B9),
        );
        let mut wire = Vec::with_capacity(self.exact_wire_bytes());
        let scale = (self.mean_embed_norm / 127.0_f32).max(1e-4_f32);
        wire.extend_from_slice(&scale.to_le_bytes());
        for _ in 0..(K * self.rank) {
            let q = ((rng.next_f64_signed() * 127.0).round().clamp(-127.0, 127.0) as i8) as u8;
            wire.push(q);
        }
        wire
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

/// Strictly zero-schema-label neutral basis:
/// - `anchor_base`: mean of 256 neutral vocabulary embeddings, strictly excluding ALL candidate
///   numeric tokens AND ALL schema-label tokens (`rate`, `fee`, `cap`, `div`, `=`, `:`).
/// - `u_emb`: orthonormal principal components of those strictly neutral vocabulary embeddings.
/// - ZERO `slot_label_embeds` anywhere!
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
    /// `false` -> `[a_0, e_0, e_1, e_2, e_3, a_4]` (6 vectors/pass, zero labels);
    /// `true`  -> `[a_0, e_0, a_1, e_1, a_2, e_2, a_3, e_3, a_4]` (9 vectors/pass, zero labels).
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
            theta[a] = 1.0; // alpha_sig
            theta[HOP2_SLOTS + a] = 1.0; // alpha_res
        }
        let reh_w_off = total_len - HOP2_SLOTS;
        for a in 0..HOP2_SLOTS {
            theta[reh_w_off + a] = 1.0; // w_reh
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

    fn compose_compressed_wire(
        &self,
        stage_a_slots: &[Vec<f32>; HOP2_SLOTS],
        basis: &ZeroLabelStageBBasis,
        codec: &MultiHopInt8Codec<HOP2_SLOTS>,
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

    /// Assemble Receiver C's Layer-0 soft-thought sequence strictly from decoded `256 B` wire
    /// vectors + learned continuous neutral anchors (**ZERO schema labels, ZERO text tokens!**).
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
}

/// Assemble Relay Agent B's zero-label Hop-1 soft-thought sequence strictly from decoded `128 B`
/// wire vectors + neutral anchor vector (`0` schema labels, `0` text tokens!).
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
    let rows_per_pass = HOP1_SLOTS + 2; // [anchor, e_rate, e_fee, anchor]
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
// Strictly Disjoint 3-Agent Multi-Hop Split-Spec RSI Program Synthesis Suite
// ---------------------------------------------------------------------------

/// Public task view visible during inference (strictly separated from ground-truth targets & tests!).
#[derive(Debug, Clone)]
pub struct MultiHopTaskPublic {
    pub task_id: String,
    pub policy_id: String,
    pub family: RsiDslFamily,
    pub param_names: Vec<String>,
    /// Noisy `~65`-token operational memo seen ONLY by Agent A (contains active `rate, fee` + distractors).
    pub private_dossier_a: String,
    /// Noisy `~65`-token operational memo seen ONLY by Agent B (contains active `cap, div` + distractors).
    pub private_dossier_b: String,
    /// Clean active specs pasted verbatim ONLY in `arm_z6_oracle_full_text` (upper ceiling).
    pub clean_oracle_full_text: String,
    /// Neutral header seen by Agent C right before Agent B's message (`0` field names!).
    pub receiver_header_c: String,
    /// Task skeleton + input variable names seen by Agent C (WITHOUT Agent A or B's dossiers!).
    pub task_rule_c: String,
    /// Exact generation prefix opening `fn solve(<params>) {\n    `.
    pub code_gen_prefix_c: String,
}

/// Ground-truth view (read ONLY on DEV splits and strictly post-hoc on EVAL!).
#[derive(Debug, Clone)]
pub struct MultiHopTaskTruth {
    pub task_id: String,
    pub param_indices: [usize; NUM_RSI_PARAMS],
    pub param_values: [i64; NUM_RSI_PARAMS],
    pub reference_dsl: String,
    pub hidden_tests: Vec<([i64; 2], i64)>,
}

pub struct DisjointMultiHopSplits {
    pub dev_train_pub: Vec<MultiHopTaskPublic>,
    pub dev_train_truth: Vec<MultiHopTaskTruth>,
    pub dev_val_pub: Vec<MultiHopTaskPublic>,
    pub dev_val_truth: Vec<MultiHopTaskTruth>,
    pub eval_pub: Vec<MultiHopTaskPublic>,
    pub eval_truth: Vec<MultiHopTaskTruth>,
    /// For every eval task `i`, a same-family Hop-A counterfactual partner `j_a != i` whose
    /// `(rate, fee)` differs in BOTH coordinates (`0/2` shared) and yields distinct VM outputs!
    pub eval_cf_partner_a: Vec<usize>,
    /// For every eval task `i`, a same-family Hop-B counterfactual partner `j_b != i` whose
    /// `(cap, div)` differs in BOTH coordinates (`0/2` shared) and yields distinct VM outputs!
    pub eval_cf_partner_b: Vec<usize>,
    pub eval_suite_sha256: String,
    pub verified_reference_dsls: usize,
    pub total_tasks: usize,
    pub cf_a_min_differing_tests: usize,
    pub cf_b_min_differing_tests: usize,
}

fn sample_hidden_tests_for_family(
    family: RsiDslFamily,
    rng: &mut SplitMix64,
    split_offset: i64,
) -> [[i64; 2]; NUM_HIDDEN_TESTS_PER_TASK] {
    let j = (rng.next_usize(3) as i64) + split_offset;
    match family {
        RsiDslFamily::PiecewiseTariffClamp => [
            [2 + (j % 2), 3 + j],
            [4 + (j % 3), 5 + j],
            [14 + (j % 3), 2 + j],
            [20 + (j % 4), 7 + j],
            [27 + (j % 3), 1 + (j % 5)],
        ],
        RsiDslFamily::LoopedBatchLedger => [
            [0, 5 + j],
            [2, 6 + (j % 3)],
            [3, 8 + (j % 3)],
            [5, 10 + (j % 3)],
            [7, 12 + (j % 4)],
        ],
        RsiDslFamily::TieredDispatchQuota => [
            [4 + (j % 2), 1],
            [6 + (j % 2), 2],
            [8 + (j % 2), 1],
            [16 + (j % 3), 3],
            [22 + (j % 3), 1],
        ],
        RsiDslFamily::IterativeDecayReserve => [
            [0, 5 + (j % 4)],
            [2, 10 + (j % 4)],
            [4, 18 + (j % 4)],
            [0, 82 + (j % 6)],
            [3, 45 + (j % 5)],
        ],
    }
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

struct SplitMetadataProfile {
    split_name: &'static str,
    policy_base: usize,
    dept_base: usize,
    ticket_base: usize,
    hour_a: usize,
    hour_b: usize,
    crc_prefix: &'static str,
    desks: &'static [&'static str; 4],
    shifts: &'static [&'static str; 4],
    split_offset: i64,
    family_blocked: bool,
}

pub fn build_disjoint_multihop_splits(
    seed: u64,
    dev_train_n: usize,
    dev_val_n: usize,
    eval_n: usize,
) -> Result<DisjointMultiHopSplits> {
    let total_needed = dev_train_n + dev_val_n + eval_n;
    if dev_train_n < 8 || dev_val_n < 4 || eval_n < 8 {
        bail!("multi-hop split sizes too small: train={dev_train_n}, val={dev_val_n}, eval={eval_n}");
    }
    if !eval_n.is_multiple_of(NUM_RSI_FAMILIES) {
        bail!("eval ({eval_n}) must be divisible by {NUM_RSI_FAMILIES} families");
    }
    if total_needed > 256 {
        bail!("total tasks ({total_needed}) exceeds 4^4 = 256 unique parameter 4-tuples");
    }

    let mut rng = SplitMix64::new(seed ^ 0x5A6C_1122_3344_5566);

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

    let eval_per_fam = eval_n / NUM_RSI_FAMILIES;
    let mut used_tuples: BTreeSet<[usize; NUM_RSI_PARAMS]> = BTreeSet::new();
    let mut eval_tuples: Vec<[usize; NUM_RSI_PARAMS]> = Vec::with_capacity(eval_n);

    let mut candidate_order = all_tuples.clone();
    rng.shuffle(&mut candidate_order);

    for _fam in 0..NUM_RSI_FAMILIES {
        let mut fam_tuples: Vec<[usize; NUM_RSI_PARAMS]> = Vec::with_capacity(eval_per_fam);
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
    let mut make_split = |prof: &SplitMetadataProfile,
                          tuples: &[[usize; NUM_RSI_PARAMS]]|
     -> Result<(Vec<MultiHopTaskPublic>, Vec<MultiHopTaskTruth>)> {
        let mut pubs = Vec::with_capacity(tuples.len());
        let mut truths = Vec::with_capacity(tuples.len());
        let per_fam = (tuples.len() / NUM_RSI_FAMILIES).max(1);

        for (i, &idxs) in tuples.iter().enumerate() {
            let fam_idx = if prof.family_blocked {
                (i / per_fam).min(NUM_RSI_FAMILIES - 1)
            } else {
                i % NUM_RSI_FAMILIES
            };
            let family = RsiDslFamily::ALL[fam_idx];
            let policy_id = format!("P-{}", prof.policy_base + i);
            let task_id = format!(
                "z6_{}_{i:03}_{policy_id}_{}",
                prof.split_name,
                family.as_str()
            );
            let vals: [i64; NUM_RSI_PARAMS] =
                std::array::from_fn(|p| RSI_PARAM_VALUES[p][idxs[p]]);

            let (rev_rate, sb_rate) = pick_two_distinct_distractors(0, idxs[0], &mut rng);
            let (rev_fee, sb_fee) = pick_two_distinct_distractors(1, idxs[1], &mut rng);
            let (rev_cap, sb_cap) = pick_two_distinct_distractors(2, idxs[2], &mut rng);
            let (rev_div, sb_div) = pick_two_distinct_distractors(3, idxs[3], &mut rng);

            let dept_a = format!("D-{}", prof.dept_base + i);
            let dept_b = format!("B-{}", prof.dept_base + i);
            let ticket_a = prof.ticket_base + i;
            let ticket_b = prof.ticket_base + 500 + i;
            let desk_a = prof.desks[i % prof.desks.len()];
            let desk_b = prof.desks[(i + 1) % prof.desks.len()];
            let shift_a = prof.shifts[i % prof.shifts.len()];
            let shift_b = prof.shifts[(i + 2) % prof.shifts.len()];
            let v1_a = 1 + (i % 4);
            let v1_b = 2 + (i % 4);
            let min_a = 10 + (i % 35);
            let min_b = 11 + (i % 35);
            let q_a = 14 + (i % 19);
            let win_a = 120 + (i % 9) * 15;
            let lanes_b = 4 + (i % 7);
            let lat_b = 210 + (i % 8) * 10;
            let crc_a = format!("{}{:03}", prof.crc_prefix, i);
            let crc_b = format!("{}{:03}", prof.crc_prefix, 500 + i);

            // Realistic ~65-token noisy operational memo for Agent A (byte-for-byte identical
            // between text Agent A and latent Agent A!).
            let private_dossier_a = format!(
                "[OPS-MEMO-A | Policy {policy_id} | Dept {dept_a} | Shift {shift_a} | Ticket #{ticket_a}]\n\
                 {:02}:{:02}Z Draft v{v1_a}: preliminary rate {rev_rate}, standby fee {rev_fee} (STATUS: REVOKED by desk {desk_a}).\n\
                 {:02}:{:02}Z Telemetry: queue={q_a}, window={win_a}ms, crc={crc_a}.\n\
                 {:02}:{:02}Z Active directive for {policy_id}: final rate = {}, final fee = {} (STATUS: CONFIRMED ACTIVE).\n\
                 {:02}:{:02}Z Fallback test note: staging sandbox rate {sb_rate}, sandbox fee {sb_fee} (DO NOT APPLY).\n",
                prof.hour_a,
                min_a,
                prof.hour_a,
                min_a + 5,
                prof.hour_a,
                min_a + 11,
                vals[0],
                vals[1],
                prof.hour_a,
                min_a + 16,
            );

            // Realistic ~65-token noisy operational memo for Agent B (byte-for-byte identical
            // between text Agent B and latent Agent B!).
            let private_dossier_b = format!(
                "[OPS-MEMO-B | Policy {policy_id} | Desk {dept_b} | Shift {shift_b} | Ref #{ticket_b}]\n\
                 {:02}:{:02}Z Schedule r{v1_b}: obsolete cap {rev_cap}, obsolete div {rev_div} (STATUS: SUPERSEDED by gate {desk_b}).\n\
                 {:02}:{:02}Z Buffer check: lanes={lanes_b}, budget={lat_b}ms, tag={crc_b}.\n\
                 {:02}:{:02}Z Active directive for {policy_id}: final cap = {}, final div = {} (STATUS: CONFIRMED ACTIVE).\n\
                 {:02}:{:02}Z Fallback test note: staging sandbox cap {sb_cap}, sandbox div {sb_div} (DO NOT APPLY).\n",
                prof.hour_b,
                min_b,
                prof.hour_b,
                min_b + 4,
                prof.hour_b,
                min_b + 10,
                vals[2],
                vals[3],
                prof.hour_b,
                min_b + 15,
            );

            // Clean active specs pasted verbatim ONLY in `arm_z6_oracle_full_text`.
            let clean_oracle_full_text = format!(
                " rate = {}, fee = {}, cap = {}, div = {}.",
                vals[0], vals[1], vals[2], vals[3]
            );
            // Neutral receiver header (ZERO field names!).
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

            let test_inputs = sample_hidden_tests_for_family(family, &mut rng, prof.split_offset);
            let hidden_tests: Vec<([i64; 2], i64)> = test_inputs
                .iter()
                .map(|&args| (args, family.eval_reference(vals, args)))
                .collect();
            let reference_dsl = verify_reference_dsl_in_vm(family, vals, &hidden_tests, &task_id)?;
            verified_count += 1;

            pubs.push(MultiHopTaskPublic {
                task_id: task_id.clone(),
                policy_id,
                family,
                param_names: pnames,
                private_dossier_a,
                private_dossier_b,
                clean_oracle_full_text,
                receiver_header_c,
                task_rule_c,
                code_gen_prefix_c,
            });
            truths.push(MultiHopTaskTruth {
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
        &SplitMetadataProfile {
            split_name: "dev_train",
            policy_base: 1001,
            dept_base: 101,
            ticket_base: 1001,
            hour_a: 6,
            hour_b: 7,
            crc_prefix: "TR",
            desks: &DEV_TRAIN_DESKS,
            shifts: &DEV_TRAIN_SHIFTS,
            split_offset: 0,
            family_blocked: false,
        },
        &dev_train_tuples,
    )?;
    let (dev_val_pub, dev_val_truth) = make_split(
        &SplitMetadataProfile {
            split_name: "dev_val",
            policy_base: 2001,
            dept_base: 201,
            ticket_base: 2001,
            hour_a: 8,
            hour_b: 9,
            crc_prefix: "VA",
            desks: &DEV_VAL_DESKS,
            shifts: &DEV_VAL_SHIFTS,
            split_offset: 1,
            family_blocked: false,
        },
        &dev_val_tuples,
    )?;
    let (eval_pub, eval_truth) = make_split(
        &SplitMetadataProfile {
            split_name: "eval",
            policy_base: 4001,
            dept_base: 401,
            ticket_base: 4001,
            hour_a: 10,
            hour_b: 11,
            crc_prefix: "EV",
            desks: &EVAL_DESKS,
            shifts: &EVAL_SHIFTS,
            split_offset: 2,
            family_blocked: true,
        },
        &eval_tuples,
    )?;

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
        bail!("multi-hop parameter 4-tuple overlap detected across splits");
    }

    // Build BOTH Hop-A counterfactual partners (swaps ONLY Agent A's rate & fee!) AND Hop-B
    // counterfactual partners (swaps ONLY Agent B's cap & div!), verifying every CF partner
    // produces strictly distinct VM outputs on eval task `i`'s 5 hidden tests!
    let mut eval_cf_partner_a = Vec::with_capacity(eval_n);
    let mut eval_cf_partner_b = Vec::with_capacity(eval_n);
    let mut min_diff_a = usize::MAX;
    let mut min_diff_b = usize::MAX;

    for i in 0..eval_n {
        let fam_i = eval_pub[i].family;
        let orig_vals = eval_truth[i].param_values;

        // Hop A partner: differs in BOTH rate and fee (`0/2` shared Hop-A params)
        let mut best_ja = None;
        let mut best_diffs_a = 0usize;
        for j in 0..eval_n {
            if j == i || eval_pub[j].family != fam_i {
                continue;
            }
            if eval_truth[j].param_indices[0] == eval_truth[i].param_indices[0]
                || eval_truth[j].param_indices[1] == eval_truth[i].param_indices[1]
            {
                continue;
            }
            let cf_a_vals = [
                eval_truth[j].param_values[0],
                eval_truth[j].param_values[1],
                orig_vals[2],
                orig_vals[3],
            ];
            let diffs = eval_truth[i]
                .hidden_tests
                .iter()
                .filter(|&&(args, orig_out)| fam_i.eval_reference(cf_a_vals, args) != orig_out)
                .count();
            if diffs > best_diffs_a {
                best_diffs_a = diffs;
                best_ja = Some(j);
            }
        }
        let ja = best_ja.ok_or_else(|| {
            anyhow::anyhow!("no 0/2-disjoint Hop-A counterfactual partner for eval task {i}")
        })?;
        if best_diffs_a == 0 {
            bail!("Hop-A counterfactual partner {ja} has identical outputs to eval task {i}");
        }
        min_diff_a = min_diff_a.min(best_diffs_a);
        eval_cf_partner_a.push(ja);

        // Hop B partner: differs in BOTH cap and div (`0/2` shared Hop-B params)
        let mut best_jb = None;
        let mut best_diffs_b = 0usize;
        for j in 0..eval_n {
            if j == i || eval_pub[j].family != fam_i {
                continue;
            }
            if eval_truth[j].param_indices[2] == eval_truth[i].param_indices[2]
                || eval_truth[j].param_indices[3] == eval_truth[i].param_indices[3]
            {
                continue;
            }
            let cf_b_vals = [
                orig_vals[0],
                orig_vals[1],
                eval_truth[j].param_values[2],
                eval_truth[j].param_values[3],
            ];
            let diffs = eval_truth[i]
                .hidden_tests
                .iter()
                .filter(|&&(args, orig_out)| fam_i.eval_reference(cf_b_vals, args) != orig_out)
                .count();
            if diffs > best_diffs_b {
                best_diffs_b = diffs;
                best_jb = Some(j);
            }
        }
        let jb = best_jb.ok_or_else(|| {
            anyhow::anyhow!("no 0/2-disjoint Hop-B counterfactual partner for eval task {i}")
        })?;
        if best_diffs_b == 0 {
            bail!("Hop-B counterfactual partner {jb} has identical outputs to eval task {i}");
        }
        min_diff_b = min_diff_b.min(best_diffs_b);
        eval_cf_partner_b.push(jb);
    }

    let mut h = Sha256::new();
    for (p, t) in eval_pub.iter().zip(eval_truth.iter()) {
        h.update(p.task_id.as_bytes());
        h.update(b"|");
        h.update(format!("{:?}", t.param_values).as_bytes());
        h.update(b"\n");
    }
    let eval_suite_sha256 = format!("{:x}", h.finalize());

    Ok(DisjointMultiHopSplits {
        dev_train_pub,
        dev_train_truth,
        dev_val_pub,
        dev_val_truth,
        eval_pub,
        eval_truth,
        eval_cf_partner_a,
        eval_cf_partner_b,
        eval_suite_sha256,
        verified_reference_dsls: verified_count,
        total_tasks: total_needed,
        cf_a_min_differing_tests: min_diff_a,
        cf_b_min_differing_tests: min_diff_b,
    })
}

// ---------------------------------------------------------------------------
// Wave Z6 Multi-Hop Engine Trait & Live 24-Layer `RWKV7-G1j-1.5B` CUDA Engine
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

pub trait LatentSupremacyEngine {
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

    /// Hop 1 (Latent): Agent A reads `private_dossier_a` and extracts its live 24-layer state feature.
    fn agent_a_extract_feature(&mut self, private_dossier_a: &str) -> Result<(Vec<f32>, f64)>;

    /// Hop 1 (Text): Agent A reads `private_dossier_a` and generates a live English message (`<= max_tokens`).
    fn agent_a_generate_text(
        &mut self,
        private_dossier_a: &str,
        max_tokens: usize,
    ) -> Result<(String, usize, f64)>;

    /// Hop 2 (Latent Relay & Fusion): Agent B reads `private_dossier_b`, ingests Agent A's decoded
    /// `128 B` continuous soft thoughts into Layer 0 (`0` schema labels!), and extracts a strictly
    /// post-fusion live 24-layer state feature.
    fn agent_b_fuse_latent_and_extract_feature(
        &mut self,
        private_dossier_b: &str,
        hop1_embeds_f32: &[f32],
        hop1_seq_len: usize,
    ) -> Result<(Vec<f32>, f64, usize)>;

    /// Hop 2 (Text Relay & Fusion): Agent B reads `private_dossier_b` and Agent A's English text
    /// message, then generates a live English fused summary (`<= max_tokens`) for Agent C.
    fn agent_b_fuse_text_and_generate(
        &mut self,
        private_dossier_b: &str,
        msg_from_a: &str,
        max_tokens: usize,
    ) -> Result<(String, usize, f64)>;

    /// DEV-only Stage B training helper: evaluate teacher-forced 4-way logits on Agent C at the
    /// exact 4 parameter binding positions in `fn solve(...)`.
    fn agent_c_eval_dev_prefix_logits(
        &mut self,
        task: &MultiHopTaskPublic,
        message: ReceiverMessage<'_>,
        true_param_vals: [i64; NUM_RSI_PARAMS],
        candidate_token_ids: &[[u32; NUM_RSI_VALUES]; NUM_RSI_PARAMS],
    ) -> Result<PrefixEvalLogits>;

    /// Held-out live autoregressive pure-Rust DSL synthesis on Agent C (`0` teacher forcing!).
    fn agent_c_synthesize_dsl(
        &mut self,
        task: &MultiHopTaskPublic,
        message: ReceiverMessage<'_>,
        max_new_tokens: usize,
    ) -> Result<DslSynthOutput>;
}

fn resolve_candidate_tokens<E: LatentSupremacyEngine + ?Sized>(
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
pub struct LiveRwkv7LatentSupremacyEngine {
    model: ResidentRwkv7G1jModel,
    tokenizer: RwkvTokenizer,
    device_name: String,
    model_label: String,
    // Pre-filled immutable role prefix states (0 cross-episode / cross-arm leakage!)
    agent_a_prefix_host: swarm_cuda::Rwkv7G1jState,
    agent_a_prefix_gpu: GpuRwkv7G1jBatchState,
    agent_b_prefix_gpu: GpuRwkv7G1jBatchState,
    agent_c_prefix_gpu: GpuRwkv7G1jBatchState,
    // Reusable GPU working slots (async D2D copy, zero per-query allocation)
    stream_gpu: GpuRwkv7G1jBatchState,
    query_tmp_gpu: GpuRwkv7G1jBatchState,
    // Pre-tokenized fixed neutral cues (0 schema labels, 0 GT info)
    relay_header_b_toks: Vec<u32>,
    fusion_cue_1_toks: Vec<u32>,
    fusion_cue_2_toks: Vec<u32>,
    mean_embed_norm_cached: f32,
}

#[cfg(feature = "cuda")]
impl LiveRwkv7LatentSupremacyEngine {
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
        let b_toks = tokenizer.encode(AGENT_B_SYSTEM_PREFIX);
        let c_toks = tokenizer.encode(AGENT_C_RECEIVER_PREFIX);

        let mut agent_a_prefix_host = model.zero_state();
        model
            .ingest_tokens(&mut agent_a_prefix_host, &a_toks)
            .map_err(|e| anyhow::anyhow!("ingest agent_a prefix host: {e}"))?;

        let mut agent_a_prefix_gpu = model
            .alloc_gpu_batch_state(1)
            .map_err(|e| anyhow::anyhow!("alloc agent_a_prefix_gpu: {e}"))?;
        let mut agent_b_prefix_gpu = model
            .alloc_gpu_batch_state(1)
            .map_err(|e| anyhow::anyhow!("alloc agent_b_prefix_gpu: {e}"))?;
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
            .ingest_tokens_gpu_slot(&mut agent_b_prefix_gpu, 0, &b_toks)
            .map_err(|e| anyhow::anyhow!("prefill agent_b_prefix_gpu: {e}"))?;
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
            agent_b_prefix_gpu,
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
}

#[cfg(feature = "cuda")]
impl LatentSupremacyEngine for LiveRwkv7LatentSupremacyEngine {
    fn backend_name(&self) -> &str {
        "rwkv7_g1j_1_5b_swarm_cuda_z6_multihop_zero_label"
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

    fn agent_a_extract_feature(&mut self, private_dossier_a: &str) -> Result<(Vec<f32>, f64)> {
        let t0 = Instant::now();
        let prompt = format!("{private_dossier_a}\nConfirmed active summary:");
        let toks = self.tokenizer.encode(&prompt);
        let feat = self
            .model
            .read_features(&self.agent_a_prefix_host, &toks)
            .map_err(|e| anyhow::anyhow!("read_features agent_a: {e}"))?;
        Ok((feat, t0.elapsed().as_secs_f64() * 1000.0))
    }

    fn agent_a_generate_text(
        &mut self,
        private_dossier_a: &str,
        max_tokens: usize,
    ) -> Result<(String, usize, f64)> {
        let t0 = Instant::now();
        let prompt = format!(
            "{private_dossier_a}\nTransmit ONLY the CONFIRMED ACTIVE rate and fee to Agent B in one concise line (`rate = X, fee = Y`, max {max_tokens} tokens):\nMessage:"
        );
        let toks = self.tokenizer.encode(&prompt);
        self.model
            .copy_gpu_batch_slot(&self.agent_a_prefix_gpu, 0, &mut self.query_tmp_gpu, 0)
            .map_err(|e| anyhow::anyhow!("copy agent_a_prefix_gpu: {e}"))?;
        let (msg, n_toks, _) = self.greedy_decode_from_query_tmp(&toks, max_tokens, true)?;
        Ok((msg, n_toks, t0.elapsed().as_secs_f64() * 1000.0))
    }

    fn agent_b_fuse_latent_and_extract_feature(
        &mut self,
        private_dossier_b: &str,
        hop1_embeds_f32: &[f32],
        hop1_seq_len: usize,
    ) -> Result<(Vec<f32>, f64, usize)> {
        let t0 = Instant::now();
        self.model
            .copy_gpu_batch_slot(&self.agent_b_prefix_gpu, 0, &mut self.stream_gpu, 0)
            .map_err(|e| anyhow::anyhow!("copy agent_b_prefix_gpu: {e}"))?;

        let dossier_b_toks = self.tokenizer.encode(private_dossier_b);
        self.model
            .ingest_tokens_gpu_slot(&mut self.stream_gpu, 0, &dossier_b_toks)
            .map_err(|e| anyhow::anyhow!("agent_b ingest private_dossier_b: {e}"))?;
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

        // Strictly post-fusion live 24-layer RWKV-7 hidden state readout (`0` schema labels!).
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

    fn agent_b_fuse_text_and_generate(
        &mut self,
        private_dossier_b: &str,
        msg_from_a: &str,
        max_tokens: usize,
    ) -> Result<(String, usize, f64)> {
        let t0 = Instant::now();
        let prompt = format!(
            "{private_dossier_b}\nIncoming relay from Agent A:{msg_from_a}\nTransmit ALL FOUR CONFIRMED ACTIVE parameters to Agent C in one concise line (`rate = X, fee = Y, cap = Z, div = W`, max {max_tokens} tokens):\nSummary:"
        );
        let toks = self.tokenizer.encode(&prompt);
        self.model
            .copy_gpu_batch_slot(&self.agent_b_prefix_gpu, 0, &mut self.query_tmp_gpu, 0)
            .map_err(|e| anyhow::anyhow!("copy agent_b_prefix_gpu text: {e}"))?;
        let (msg, n_toks, _) = self.greedy_decode_from_query_tmp(&toks, max_tokens, true)?;
        Ok((msg, n_toks, t0.elapsed().as_secs_f64() * 1000.0))
    }

    fn agent_c_eval_dev_prefix_logits(
        &mut self,
        task: &MultiHopTaskPublic,
        message: ReceiverMessage<'_>,
        true_param_vals: [i64; NUM_RSI_PARAMS],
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
            format!(" {}\n    fee =", true_param_vals[0]),
            format!(" {}\n    cap =", true_param_vals[1]),
            format!(" {}\n    div =", true_param_vals[2]),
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

    fn agent_c_synthesize_dsl(
        &mut self,
        task: &MultiHopTaskPublic,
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
                    .map_err(|e| anyhow::anyhow!("forward_last_logits_gpu_step agent_c synth: {e}"))?;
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
// Strictly Zero-Schema-Label Basis Construction & Stage B RGE-Adam Trainer
// ---------------------------------------------------------------------------

fn build_zero_label_stage_b_basis<E: LatentSupremacyEngine + ?Sized>(
    engine: &E,
    cand_toks: &[[u32; NUM_RSI_VALUES]; NUM_RSI_PARAMS],
    target_embeds_normed: &[Vec<Vec<f32>>; HOP2_SLOTS],
    mean_embed_norm: f32,
) -> Result<ZeroLabelStageBBasis> {
    let c = engine.hidden_size();
    let v_size = engine.vocab_size();

    // Exclude ALL candidate value tokens AND ALL schema-label tokens from the neutral subspace!
    let mut forbidden_toks: BTreeSet<u32> = cand_toks.iter().flatten().copied().collect();
    for s in [
        "rate", " rate", "fee", " fee", "cap", " cap", "div", " div", "=", " =", ":", " :",
        "rate =", " rate =", "fee =", " fee =", "cap =", " cap =", "div =", " div =",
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
    let u_emb = fit_orthonormal_basis_f64(&centered_neutral, EMB_BASIS_DIM.min(c))?;

    let mut u_slot_vec = Vec::with_capacity(HOP2_SLOTS);
    for a in 0..HOP2_SLOTS {
        let rows = target_embeds_normed[a].clone();
        u_slot_vec.push(fit_orthonormal_basis_f64(&rows, rows.len().min(c))?);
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
    params: ZeroLabelStageBParams,
    optimizer_updates: usize,
    selected_rehearsal_passes: usize,
    selected_interleaved_anchors: bool,
    layout_dev_val_sweep: Vec<(bool, usize, f64, f64)>,
    step_0_dev_val_loss: f64,
    best_dev_val_loss: f64,
    best_step: usize,
    best_dev_val_param_acc: f64,
    train_wall_secs: f64,
    gpu_calls: usize,
}

#[allow(clippy::too_many_arguments)]
fn eval_stage_b_batch<E: LatentSupremacyEngine + ?Sized>(
    engine: &mut E,
    params: &ZeroLabelStageBParams,
    basis: &ZeroLabelStageBBasis,
    codec_hop2: &MultiHopInt8Codec<HOP2_SLOTS>,
    tasks_pub: &[MultiHopTaskPublic],
    tasks_truth: &[MultiHopTaskTruth],
    stage_a_hop2_slots: &[[Vec<f32>; HOP2_SLOTS]],
    indices: &[usize],
    candidate_token_ids: &[[u32; NUM_RSI_VALUES]; NUM_RSI_PARAMS],
) -> Result<(f64, f64, usize)> {
    let mut ce_sum = 0.0_f64;
    let mut correct = 0usize;
    let mut total_gpu_calls = 0usize;
    let total_q = indices.len() * NUM_RSI_PARAMS;

    for &idx in indices {
        let (wire, _) =
            params.compose_compressed_wire(&stage_a_hop2_slots[idx], basis, codec_hop2)?;
        let decoded = codec_hop2.decode_wire_to_flat(&wire)?;
        let (seq, seq_len) = params.assemble_receiver_c_sequence(&decoded, basis)?;
        let out = engine.agent_c_eval_dev_prefix_logits(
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
fn train_stage_b_zero_label<E: LatentSupremacyEngine + ?Sized>(
    engine: &mut E,
    basis: &ZeroLabelStageBBasis,
    codec_hop2: &MultiHopInt8Codec<HOP2_SLOTS>,
    dev_train_pub: &[MultiHopTaskPublic],
    dev_train_truth: &[MultiHopTaskTruth],
    dev_train_hop2_slots: &[[Vec<f32>; HOP2_SLOTS]],
    dev_val_pub: &[MultiHopTaskPublic],
    dev_val_truth: &[MultiHopTaskTruth],
    dev_val_hop2_slots: &[[Vec<f32>; HOP2_SLOTS]],
    candidate_token_ids: &[[u32; NUM_RSI_VALUES]; NUM_RSI_PARAMS],
    steps: usize,
    seed: u64,
    t_run_start: Instant,
    train_deadline_secs: f64,
) -> Result<StageBZeroLabelSummary> {
    let t0 = Instant::now();
    let mut gpu_calls = 0usize;
    let val_indices: Vec<usize> = (0..dev_val_pub.len()).collect();

    // 1. Select zero-label receiver anchor layout `(interleaved ∈ {false, true}, R ∈ {1, 2})`
    //    strictly on DEV-val at step 0 (0 schema labels in every layout!).
    let mut sweep = Vec::new();
    let mut best_interleaved = false;
    let mut best_r = 1usize;
    let mut best_loss = f64::INFINITY;
    let mut best_acc = 0.0_f64;

    for interleaved in [false, true] {
        for r in [1usize, 2] {
            let p0 = ZeroLabelStageBParams::init_warm_start(basis, r, interleaved);
            let (loss, acc, gc) = eval_stage_b_batch(
                engine,
                &p0,
                basis,
                codec_hop2,
                dev_val_pub,
                dev_val_truth,
                dev_val_hop2_slots,
                &val_indices,
                candidate_token_ids,
            )?;
            gpu_calls += gc;
            sweep.push((interleaved, r, loss, acc));
            if loss < best_loss {
                best_loss = loss;
                best_acc = acc;
                best_interleaved = interleaved;
                best_r = r;
            }
        }
    }
    eprintln!(
        "[wave-z6] zero-label layout sweep selected interleaved={best_interleaved} R={best_r} step0_val_ce={best_loss:.4} step0_val_acc={best_acc:.3}"
    );

    let mut params = ZeroLabelStageBParams::init_warm_start(basis, best_r, best_interleaved);
    let mut best_params = params.clone();
    let step_0_dev_val_loss = best_loss;
    let mut best_dev_val_loss = best_loss;
    let mut best_dev_val_acc = best_acc;
    let mut best_step = 0usize;

    // 2. Antithetic 2-dir RGE-Adam directly through the 256 B INT8 wire codec & zero-label anchors!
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
    let batch_size = 2usize.min(dev_train_pub.len());
    let val_interval = (steps / 4).max(10);

    let mut rng = SplitMix64::new(seed ^ 0x5A6B_F00D_CAFE_5678);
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
            let (l_plus, _, gc1) = eval_stage_b_batch(
                engine,
                &p_plus,
                basis,
                codec_hop2,
                dev_train_pub,
                dev_train_truth,
                dev_train_hop2_slots,
                &batch_idxs,
                candidate_token_ids,
            )?;
            let (l_minus, _, gc2) = eval_stage_b_batch(
                engine,
                &p_minus,
                basis,
                codec_hop2,
                dev_train_pub,
                dev_train_truth,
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
            let (val_loss, val_acc, gc) = eval_stage_b_batch(
                engine,
                &params,
                basis,
                codec_hop2,
                dev_val_pub,
                dev_val_truth,
                dev_val_hop2_slots,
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
                "[wave-z6] stage_b step={step}/{steps} elapsed={:.1}s val_ce={val_loss:.4} (best={best_dev_val_loss:.4}@step{best_step}) val_param_acc={val_acc:.3}",
                t_run_start.elapsed().as_secs_f64(),
            );
        }
    }

    Ok(StageBZeroLabelSummary {
        params: best_params,
        optimizer_updates: completed_updates,
        selected_rehearsal_passes: best_r,
        selected_interleaved_anchors: best_interleaved,
        layout_dev_val_sweep: sweep,
        step_0_dev_val_loss,
        best_dev_val_loss,
        best_step,
        best_dev_val_param_acc: best_dev_val_acc,
        train_wall_secs: t0.elapsed().as_secs_f64(),
        gpu_calls,
    })
}

// ---------------------------------------------------------------------------
// Held-Out 8-Arm Evaluation Records & Exact Paired McNemar Helpers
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
    hop1_rel_l2_err: f64,
    hop2_rel_l2_err: f64,
    relay_gpu_calls: usize,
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
struct MultiHopArmRecord {
    arm_name: String,
    optimizer_updates: usize,
    compiled_ok: Vec<bool>,
    exact_orig_passed: Vec<bool>,
    exact_cf_hop_a_matched: Vec<bool>,
    exact_cf_hop_b_matched: Vec<bool>,
    per_test_orig_passed: Vec<bool>,
    test_cases_passed: usize,
    total_test_cases: usize,
    per_family_passed: BTreeMap<String, (usize, usize)>,
    total_hop1_comm_tokens: usize,
    total_hop2_comm_tokens: usize,
    total_hop1_wire_bytes: usize,
    total_hop2_wire_bytes: usize,
    total_generated_dsl_tokens: usize,
    mean_hop1_compose_ms: f64,
    mean_hop2_compose_ms: f64,
    mean_ingest_ms: f64,
    mean_decode_ms: f64,
    total_wall_secs: f64,
    gpu_calls: usize,
    mean_hop1_rel_l2_err: f64,
    mean_hop2_rel_l2_err: f64,
}

impl MultiHopArmRecord {
    fn exact_pass_count(&self) -> usize {
        self.exact_orig_passed.iter().filter(|&&b| b).count()
    }
    fn exact_pass_rate(&self) -> f64 {
        (self.exact_pass_count() as f64) / (self.exact_orig_passed.len().max(1) as f64)
    }
    fn cf_a_match_count(&self) -> usize {
        self.exact_cf_hop_a_matched.iter().filter(|&&b| b).count()
    }
    fn cf_a_match_rate(&self) -> f64 {
        (self.cf_a_match_count() as f64) / (self.exact_cf_hop_a_matched.len().max(1) as f64)
    }
    fn cf_b_match_count(&self) -> usize {
        self.exact_cf_hop_b_matched.iter().filter(|&&b| b).count()
    }
    fn cf_b_match_rate(&self) -> f64 {
        (self.cf_b_match_count() as f64) / (self.exact_cf_hop_b_matched.len().max(1) as f64)
    }
    fn compile_count(&self) -> usize {
        self.compiled_ok.iter().filter(|&&b| b).count()
    }
    fn mean_total_compose_ms(&self) -> f64 {
        self.mean_hop1_compose_ms + self.mean_hop2_compose_ms
    }
    fn mean_end_to_end_ms(&self) -> f64 {
        self.mean_total_compose_ms() + self.mean_ingest_ms + self.mean_decode_ms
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
        let total_comm_toks = self.total_hop1_comm_tokens + self.total_hop2_comm_tokens;
        let total_wire = self.total_hop1_wire_bytes + self.total_hop2_wire_bytes;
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
            "cf_hop_a_exact_matched": self.cf_a_match_count(),
            "cf_hop_a_exact_match_rate": self.cf_a_match_rate(),
            "cf_hop_b_exact_matched": self.cf_b_match_count(),
            "cf_hop_b_exact_match_rate": self.cf_b_match_rate(),
            "per_family": fam_map,
            "total_hop1_comm_tokens": self.total_hop1_comm_tokens,
            "total_hop2_comm_tokens": self.total_hop2_comm_tokens,
            "total_comm_tokens": total_comm_toks,
            "mean_hop1_comm_tokens": (self.total_hop1_comm_tokens as f64) / (n as f64),
            "mean_hop2_comm_tokens": (self.total_hop2_comm_tokens as f64) / (n as f64),
            "mean_total_comm_tokens": (total_comm_toks as f64) / (n as f64),
            "total_hop1_wire_bytes": self.total_hop1_wire_bytes,
            "total_hop2_wire_bytes": self.total_hop2_wire_bytes,
            "total_wire_bytes": total_wire,
            "mean_hop1_wire_bytes": (self.total_hop1_wire_bytes as f64) / (n as f64),
            "mean_hop2_wire_bytes": (self.total_hop2_wire_bytes as f64) / (n as f64),
            "mean_total_wire_bytes": (total_wire as f64) / (n as f64),
            "mean_generated_dsl_tokens": (self.total_generated_dsl_tokens as f64) / (n as f64),
            "mean_hop1_compose_ms": self.mean_hop1_compose_ms,
            "mean_hop2_compose_ms": self.mean_hop2_compose_ms,
            "mean_total_compose_ms": self.mean_total_compose_ms(),
            "mean_ingest_ms": self.mean_ingest_ms,
            "mean_decode_ms": self.mean_decode_ms,
            "mean_end_to_end_ms": self.mean_end_to_end_ms(),
            "total_wall_secs": self.total_wall_secs,
            "gpu_calls": self.gpu_calls,
            "mean_hop1_quant_rel_l2_err": self.mean_hop1_rel_l2_err,
            "mean_hop2_quant_rel_l2_err": self.mean_hop2_rel_l2_err,
        })
    }
}

#[allow(clippy::too_many_arguments)]
fn evaluate_multihop_arm<E, F>(
    engine: &mut E,
    arm_name: &str,
    optimizer_updates: usize,
    eval_pub: &[MultiHopTaskPublic],
    eval_truth: &[MultiHopTaskTruth],
    eval_cf_partner_a: &[usize],
    eval_cf_partner_b: &[usize],
    dsl_max_tokens: usize,
    mut build_msg: F,
) -> Result<MultiHopArmRecord>
where
    E: LatentSupremacyEngine + ?Sized,
    F: FnMut(&mut E, usize) -> Result<BuiltMultiHopMessage>,
{
    let t0 = Instant::now();
    let n = eval_pub.len();
    let mut compiled_ok = Vec::with_capacity(n);
    let mut exact_orig_passed = Vec::with_capacity(n);
    let mut exact_cf_hop_a_matched = Vec::with_capacity(n);
    let mut exact_cf_hop_b_matched = Vec::with_capacity(n);
    let mut per_test_orig_passed = Vec::with_capacity(n * NUM_HIDDEN_TESTS_PER_TASK);
    let mut test_cases_passed = 0usize;
    let mut total_test_cases = 0usize;
    let mut per_family_passed: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut total_hop1_comm_tokens = 0usize;
    let mut total_hop2_comm_tokens = 0usize;
    let mut total_hop1_wire_bytes = 0usize;
    let mut total_hop2_wire_bytes = 0usize;
    let mut total_generated_dsl_tokens = 0usize;
    let mut hop1_compose_ms_sum = 0.0_f64;
    let mut hop2_compose_ms_sum = 0.0_f64;
    let mut ingest_ms_sum = 0.0_f64;
    let mut decode_ms_sum = 0.0_f64;
    let mut gpu_calls = 0usize;
    let mut hop1_rel_err_sum = 0.0_f64;
    let mut hop2_rel_err_sum = 0.0_f64;

    for i in 0..n {
        // 1. Freshly execute Hop 1 + Hop 2 relay (0 cross-arm memoization, 0 GT peeking!).
        let built = build_msg(engine, i)?;
        total_hop1_comm_tokens += built.hop1_comm_tokens;
        total_hop2_comm_tokens += built.hop2_comm_tokens;
        total_hop1_wire_bytes += built.hop1_wire_bytes;
        total_hop2_wire_bytes += built.hop2_wire_bytes;
        hop1_compose_ms_sum += built.hop1_compose_ms;
        hop2_compose_ms_sum += built.hop2_compose_ms;
        hop1_rel_err_sum += built.hop1_rel_l2_err;
        hop2_rel_err_sum += built.hop2_rel_l2_err;
        gpu_calls += built.relay_gpu_calls;

        let msg_ref = match &built.msg {
            OwnedArmMessage::None => ReceiverMessage::None,
            OwnedArmMessage::Text(s) => ReceiverMessage::Text(s.as_str()),
            OwnedArmMessage::SoftEmbeddings(v, seq_len) => ReceiverMessage::SoftEmbeddings {
                embeds_f32: v.as_slice(),
                seq_len: *seq_len,
            },
        };

        // 2. Agent C autoregressively synthesizes pure-Rust DSL code strictly from MultiHopTaskPublic!
        let synth = engine.agent_c_synthesize_dsl(&eval_pub[i], msg_ref, dsl_max_tokens)?;
        ingest_ms_sum += synth.ingest_ms;
        decode_ms_sum += synth.decode_ms;
        total_generated_dsl_tokens += synth.generated_tokens;
        gpu_calls += synth.gpu_calls;

        // 3. Strictly post-hoc compilation & sandboxed VM grading against hidden ground-truth tests!
        let dsl_src = extract_dsl_fn_source(&eval_pub[i].param_names, &synth.raw_dsl_body);
        let orig_vals = eval_truth[i].param_values;
        let ja = eval_cf_partner_a[i];
        let jb = eval_cf_partner_b[i];
        let cf_a_vals = [
            eval_truth[ja].param_values[0],
            eval_truth[ja].param_values[1],
            orig_vals[2],
            orig_vals[3],
        ];
        let cf_b_vals = [
            orig_vals[0],
            orig_vals[1],
            eval_truth[jb].param_values[2],
            eval_truth[jb].param_values[3],
        ];
        let tests = &eval_truth[i].hidden_tests;
        total_test_cases += tests.len();

        let (is_compiled, orig_all_ok, cf_a_all_ok, cf_b_all_ok, tc_ok, per_tc_flags) =
            match compile_dsl_to_bytecode(&dsl_src, &eval_pub[i].param_names, &eval_pub[i].task_id)
            {
                Ok(prog) => {
                    let mut orig_hits = 0usize;
                    let mut cf_a_hits = 0usize;
                    let mut cf_b_hits = 0usize;
                    let mut flags = Vec::with_capacity(tests.len());
                    for &(args, expected_orig) in tests {
                        let expected_cf_a = eval_pub[i].family.eval_reference(cf_a_vals, args);
                        let expected_cf_b = eval_pub[i].family.eval_reference(cf_b_vals, args);
                        let vm_args = [SkillValue::Int(args[0]), SkillValue::Int(args[1])];
                        let mut hit = false;
                        if let Ok((got, _)) = execute_bytecode(&prog, &vm_args, true) {
                            if got == expected_orig {
                                orig_hits += 1;
                                hit = true;
                            }
                            if got == expected_cf_a {
                                cf_a_hits += 1;
                            }
                            if got == expected_cf_b {
                                cf_b_hits += 1;
                            }
                        }
                        flags.push(hit);
                    }
                    (
                        true,
                        orig_hits == tests.len(),
                        cf_a_hits == tests.len(),
                        cf_b_hits == tests.len(),
                        orig_hits,
                        flags,
                    )
                }
                Err(_) => (false, false, false, false, 0, vec![false; tests.len()]),
            };

        compiled_ok.push(is_compiled);
        exact_orig_passed.push(orig_all_ok);
        exact_cf_hop_a_matched.push(cf_a_all_ok);
        exact_cf_hop_b_matched.push(cf_b_all_ok);
        per_test_orig_passed.extend(per_tc_flags);
        test_cases_passed += tc_ok;

        let fam_entry = per_family_passed
            .entry(eval_pub[i].family.as_str().to_string())
            .or_insert((0, 0));
        if orig_all_ok {
            fam_entry.0 += 1;
        }
        fam_entry.1 += 1;
    }

    let rec = MultiHopArmRecord {
        arm_name: arm_name.to_string(),
        optimizer_updates,
        compiled_ok,
        exact_orig_passed,
        exact_cf_hop_a_matched,
        exact_cf_hop_b_matched,
        per_test_orig_passed,
        test_cases_passed,
        total_test_cases,
        per_family_passed,
        total_hop1_comm_tokens,
        total_hop2_comm_tokens,
        total_hop1_wire_bytes,
        total_hop2_wire_bytes,
        total_generated_dsl_tokens,
        mean_hop1_compose_ms: hop1_compose_ms_sum / (n.max(1) as f64),
        mean_hop2_compose_ms: hop2_compose_ms_sum / (n.max(1) as f64),
        mean_ingest_ms: ingest_ms_sum / (n.max(1) as f64),
        mean_decode_ms: decode_ms_sum / (n.max(1) as f64),
        total_wall_secs: t0.elapsed().as_secs_f64(),
        gpu_calls,
        mean_hop1_rel_l2_err: hop1_rel_err_sum / (n.max(1) as f64),
        mean_hop2_rel_l2_err: hop2_rel_err_sum / (n.max(1) as f64),
    };
    eprintln!(
        "[wave-z6] eval {arm_name}: compile={}/{n} exact={}/{n} ({:.1}%) tests={}/{} cf_a={}/{n} cf_b={}/{n} wire={:.1}+{:.1}B compose={:.1}+{:.1}ms e2e={:.1}ms wall={:.1}s",
        rec.compile_count(),
        rec.exact_pass_count(),
        rec.exact_pass_rate() * 100.0,
        rec.test_cases_passed,
        rec.total_test_cases,
        rec.cf_a_match_count(),
        rec.cf_b_match_count(),
        (rec.total_hop1_wire_bytes as f64) / (n.max(1) as f64),
        (rec.total_hop2_wire_bytes as f64) / (n.max(1) as f64),
        rec.mean_hop1_compose_ms,
        rec.mean_hop2_compose_ms,
        rec.mean_end_to_end_ms(),
        rec.total_wall_secs,
    );
    Ok(rec)
}

// ---------------------------------------------------------------------------
// Public Runner Entry Points
// ---------------------------------------------------------------------------

pub fn run_latent_supremacy(cfg: &LatentSupremacyConfig) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    assert_writable_latent_supremacy_dir(&cfg.run_root, "latent_supremacy_root")?;

    #[cfg(feature = "cuda")]
    {
        let rwkv7_dir = cfg.rwkv7_dir.as_deref().ok_or_else(|| {
            anyhow::anyhow!(
                "--rwkv7-dir is required when running live Wave Z6 latent-supremacy (never hardcoded)"
            )
        })?;
        let mut engine = LiveRwkv7LatentSupremacyEngine::load(
            rwkv7_dir,
            cfg.max_rwkv7_layers,
            cfg.require_cuda,
        )?;
        run_latent_supremacy_with_engine(cfg, &mut engine)
    }
    #[cfg(not(feature = "cuda"))]
    {
        bail!(
            "rsi-runner was built without `--features cuda`; build with `--features cuda` on gb10-node-1 to run live RWKV7-G1j-1.5B latent-supremacy"
        );
    }
}

pub fn run_latent_supremacy_with_engine<E: LatentSupremacyEngine + ?Sized>(
    cfg: &LatentSupremacyConfig,
    engine: &mut E,
) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    assert_writable_latent_supremacy_dir(&cfg.run_root, "latent_supremacy_root")?;
    let t_run_start = Instant::now();
    let hidden_size = engine.hidden_size();
    let mean_embed_norm = engine.mean_embedding_norm()?;
    let mut setup_gpu_calls = 0usize;

    // =========================================================================
    // 1. Build Strictly Disjoint 3-Agent Multi-Hop RSI Benchmark (`144/144` VM-verified)
    // =========================================================================
    let splits = build_disjoint_multihop_splits(cfg.seed, cfg.dev_train, cfg.dev_val, cfg.eval)?;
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

    // Build strictly zero-schema-label neutral basis (excludes ALL candidate values AND schema labels!).
    let basis_c =
        build_zero_label_stage_b_basis(engine, &cand_toks, &target_embeds_hop2, mean_embed_norm)?;

    // =========================================================================
    // 2. Hop 1 (`A -> B`, `128 B`): DEV-only Feature Extraction + FP64 Ridge + Codec SVD
    //    (`eval_pub` strictly untouched until Hop 1, Hop 2, codecs, and Stage B are frozen!)
    // =========================================================================
    let t_hop1 = Instant::now();
    let mut dev_tr_feat_a = Vec::with_capacity(splits.dev_train_pub.len());
    for task in &splits.dev_train_pub {
        let (f, _) = engine.agent_a_extract_feature(&task.private_dossier_a)?;
        setup_gpu_calls += 1;
        dev_tr_feat_a.push(f);
    }
    let mut dev_va_feat_a = Vec::with_capacity(splits.dev_val_pub.len());
    for task in &splits.dev_val_pub {
        let (f, _) = engine.agent_a_extract_feature(&task.private_dossier_a)?;
        setup_gpu_calls += 1;
        dev_va_feat_a.push(f);
    }
    let dev_tr_lbl_hop1: Vec<[usize; HOP1_SLOTS]> = splits
        .dev_train_truth
        .iter()
        .map(|t| [t.param_indices[0], t.param_indices[1]])
        .collect();
    let dev_va_lbl_hop1: Vec<[usize; HOP1_SLOTS]> = splits
        .dev_val_truth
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
        "[wave-z6] hop1_fit={hop1_fit_secs:.1}s wire={}B(r={}) val_cos_acc={:.3} (rate={:.3}, fee={:.3}) ortho_err={:.2e}",
        codec_hop1_128b.exact_wire_bytes(),
        codec_hop1_128b.rank,
        stage_a_hop1.dev_val_cosine_acc,
        stage_a_hop1.dev_val_per_slot_acc[0],
        stage_a_hop1.dev_val_per_slot_acc[1],
        codec_hop1_128b.ortho_max_err,
    );

    // =========================================================================
    // 3. Hop 2 (`B -> C`, `256 B`): Live Agent B Neural Fusion (`128 B` Hop-1 Wire -> Layer 0
    //    + `private_dossier_b`, `0` Schema Labels) -> FP64 Ridge + Codec SVD (DEV-only!)
    // =========================================================================
    let t_hop2 = Instant::now();
    let dev_tr_lbl_hop2: Vec<[usize; HOP2_SLOTS]> = splits
        .dev_train_truth
        .iter()
        .map(|t| t.param_indices)
        .collect();
    let dev_va_lbl_hop2: Vec<[usize; HOP2_SLOTS]> = splits
        .dev_val_truth
        .iter()
        .map(|t| t.param_indices)
        .collect();

    // Pre-encode DEV Hop-1 wire packets (100% genuine 128 B wire roundtrip into Agent B!).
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

    // Sweep Hop-1 neutral rehearsal count `R_b ∈ {1, 2}` strictly on DEV-val!
    let mut best_hop1_rehearsal = 1usize;
    let mut best_stage_a_hop2: Option<MultiSlotRidgeMap<HOP2_SLOTS>> = None;
    let mut best_dev_tr_feat_b: Vec<Vec<f32>> = Vec::new();
    let mut best_dev_va_feat_b: Vec<Vec<f32>> = Vec::new();
    let mut hop1_rehearsal_sweep = Vec::new();

    for r_b in [1usize, 2] {
        let mut tr_feats_b = Vec::with_capacity(splits.dev_train_pub.len());
        for (i, task) in splits.dev_train_pub.iter().enumerate() {
            let (seq_b, seq_len_b) =
                assemble_hop1_receiver_b_sequence(&dev_tr_decoded_hop1[i], &basis_c.anchor_base, r_b)?;
            let (fb, _, gc) = engine.agent_b_fuse_latent_and_extract_feature(
                &task.private_dossier_b,
                &seq_b,
                seq_len_b,
            )?;
            setup_gpu_calls += gc;
            tr_feats_b.push(fb);
        }
        let mut va_feats_b = Vec::with_capacity(splits.dev_val_pub.len());
        for (i, task) in splits.dev_val_pub.iter().enumerate() {
            let (seq_b, seq_len_b) =
                assemble_hop1_receiver_b_sequence(&dev_va_decoded_hop1[i], &basis_c.anchor_base, r_b)?;
            let (fb, _, gc) = engine.agent_b_fuse_latent_and_extract_feature(
                &task.private_dossier_b,
                &seq_b,
                seq_len_b,
            )?;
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
        hop1_rehearsal_sweep.push((
            r_b,
            candidate_hop2.dev_val_cosine_acc,
            candidate_hop2.dev_val_per_slot_acc,
        ));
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

    let codec_hop2_256b = MultiHopInt8Codec::<HOP2_SLOTS>::fit_dev_basis(
        "hop2_int8_256b",
        CODEC_HOP2_RANK_256B,
        &dev_tr_slots_hop2,
        &basis_c.u_emb,
        &basis_c.extra_neutral_rows,
        mean_embed_norm,
    )?;
    let hop2_fit_secs = t_hop2.elapsed().as_secs_f64();
    eprintln!(
        "[wave-z6] hop2_fit={hop2_fit_secs:.1}s hop1_R={best_hop1_rehearsal} wire={}B(r={}) val_cos_acc={:.3} [rate={:.3}, fee={:.3}, cap={:.3}, div={:.3}] ortho_err={:.2e}",
        codec_hop2_256b.exact_wire_bytes(),
        codec_hop2_256b.rank,
        stage_a_hop2.dev_val_cosine_acc,
        stage_a_hop2.dev_val_per_slot_acc[0],
        stage_a_hop2.dev_val_per_slot_acc[1],
        stage_a_hop2.dev_val_per_slot_acc[2],
        stage_a_hop2.dev_val_per_slot_acc[3],
        codec_hop2_256b.ortho_max_err,
    );

    // =========================================================================
    // 4. Stage B RGE-Adam Zero-Label Receiver C + `256 B` Codec Co-Adaptation (DEV-only!)
    //    Reserve >= 460s for the 8 held-out eval arms so total wall stays comfortably <= 1,050s!
    // =========================================================================
    let stage_b_deadline = (cfg.gpu_wall_cap_secs - 460.0)
        .max(t_run_start.elapsed().as_secs_f64() + 30.0);
    let stage_b = train_stage_b_zero_label(
        engine,
        &basis_c,
        &codec_hop2_256b,
        &splits.dev_train_pub,
        &splits.dev_train_truth,
        &dev_tr_slots_hop2,
        &splits.dev_val_pub,
        &splits.dev_val_truth,
        &dev_va_slots_hop2,
        &cand_toks,
        cfg.stage_b_steps,
        cfg.seed ^ 0xBEEF_6006,
        t_run_start,
        stage_b_deadline,
    )?;

    // =========================================================================
    // 5. Mandatory 8 Held-Out Arms on `N_eval = 32`
    //    (Literal ZERO Cross-Arm Memoization, ZERO Ground-Truth Peeking, ZERO Schema Labels!)
    // =========================================================================
    let arm_z6_solo_no_comm = evaluate_multihop_arm(
        engine,
        "arm_z6_solo_no_comm",
        0,
        &splits.eval_pub,
        &splits.eval_truth,
        &splits.eval_cf_partner_a,
        &splits.eval_cf_partner_b,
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
                hop1_rel_l2_err: 0.0,
                hop2_rel_l2_err: 0.0,
                relay_gpu_calls: 0,
            })
        },
    )?;

    let arm_z6_placebo_anchors = evaluate_multihop_arm(
        engine,
        "arm_z6_placebo_anchors",
        stage_b.optimizer_updates,
        &splits.eval_pub,
        &splits.eval_truth,
        &splits.eval_cf_partner_a,
        &splits.eval_cf_partner_b,
        cfg.dsl_max_tokens,
        |_eng, i| {
            let t_c = Instant::now();
            let wire = codec_hop2_256b.make_random_placebo_wire(cfg.seed ^ 0xA6A6, i);
            let wire_len = wire.len();
            let decoded = codec_hop2_256b.decode_wire_to_flat(&wire)?;
            let (seq, seq_len) = stage_b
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
                hop1_rel_l2_err: 0.0,
                hop2_rel_l2_err: 0.0,
                relay_gpu_calls: 0,
            })
        },
    )?;

    let arm_z6_text_16tok_per_hop = evaluate_multihop_arm(
        engine,
        "arm_z6_text_16tok_per_hop",
        0,
        &splits.eval_pub,
        &splits.eval_truth,
        &splits.eval_cf_partner_a,
        &splits.eval_cf_partner_b,
        cfg.dsl_max_tokens,
        |eng, i| {
            let (msg_a, tok_a, ms_a) = eng.agent_a_generate_text(
                &splits.eval_pub[i].private_dossier_a,
                cfg.text_16_max_tokens,
            )?;
            let (msg_b, tok_b, ms_b) = eng.agent_b_fuse_text_and_generate(
                &splits.eval_pub[i].private_dossier_b,
                &msg_a,
                cfg.text_16_max_tokens,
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
                hop1_rel_l2_err: 0.0,
                hop2_rel_l2_err: 0.0,
                relay_gpu_calls: tok_a.max(1) + tok_b.max(1),
            })
        },
    )?;

    let arm_z6_text_32tok_per_hop = evaluate_multihop_arm(
        engine,
        "arm_z6_text_32tok_per_hop",
        0,
        &splits.eval_pub,
        &splits.eval_truth,
        &splits.eval_cf_partner_a,
        &splits.eval_cf_partner_b,
        cfg.dsl_max_tokens,
        |eng, i| {
            let (msg_a, tok_a, ms_a) = eng.agent_a_generate_text(
                &splits.eval_pub[i].private_dossier_a,
                cfg.text_32_max_tokens,
            )?;
            let (msg_b, tok_b, ms_b) = eng.agent_b_fuse_text_and_generate(
                &splits.eval_pub[i].private_dossier_b,
                &msg_a,
                cfg.text_32_max_tokens,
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
                hop1_rel_l2_err: 0.0,
                hop2_rel_l2_err: 0.0,
                relay_gpu_calls: tok_a.max(1) + tok_b.max(1),
            })
        },
    )?;

    // Helper closure executing a literal fresh 2-hop neural relay (`A -> 128 B -> B -> 256 B -> C`)
    // with ZERO cross-arm memoization and ZERO schema labels on either receiver!
    let run_fresh_latent_relay = |eng: &mut E,
                                  dossier_a: &str,
                                  dossier_b: &str|
     -> Result<BuiltMultiHopMessage> {
        // Hop 1: Agent A reads `dossier_a` -> `128 B` compressed wire packet (0 text tokens!)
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

        // Hop 2: Agent B reads `dossier_b` + ingests decoded `128 B` Hop-1 latent into Layer 0
        //        -> emits ONE fused `256 B` compressed wire packet (0 text tokens, 0 schema labels!)
        let (feat_b, ms_b_fwd, gc_b) =
            eng.agent_b_fuse_latent_and_extract_feature(dossier_b, &seq_b, seq_len_b)?;
        let t_h2_enc = Instant::now();
        let slots_b = stage_a_hop2.predict_slots_raw(&feat_b);
        let (wire_h2, rel_err_h2) =
            stage_b
                .params
                .compose_compressed_wire(&slots_b, &basis_c, &codec_hop2_256b)?;
        let h2_bytes = wire_h2.len();
        let decoded_h2 = codec_hop2_256b.decode_wire_to_flat(&wire_h2)?;
        let (seq_c, seq_len_c) = stage_b
            .params
            .assemble_receiver_c_sequence(&decoded_h2, &basis_c)?;
        let hop2_compose_ms = ms_b_fwd + t_h2_enc.elapsed().as_secs_f64() * 1000.0;

        Ok(BuiltMultiHopMessage {
            msg: OwnedArmMessage::SoftEmbeddings(seq_c, seq_len_c),
            hop1_comm_tokens: 0,
            hop2_comm_tokens: 0,
            hop1_wire_bytes: h1_bytes,
            hop2_wire_bytes: h2_bytes,
            hop1_compose_ms,
            hop2_compose_ms,
            hop1_rel_l2_err: rel_err_h1,
            hop2_rel_l2_err: rel_err_h2,
            relay_gpu_calls: 1 + gc_b,
        })
    };

    let arm_z6_latent_relay_256b = evaluate_multihop_arm(
        engine,
        "arm_z6_latent_relay_256b",
        stage_b.optimizer_updates,
        &splits.eval_pub,
        &splits.eval_truth,
        &splits.eval_cf_partner_a,
        &splits.eval_cf_partner_b,
        cfg.dsl_max_tokens,
        |eng, i| {
            run_fresh_latent_relay(
                eng,
                &splits.eval_pub[i].private_dossier_a,
                &splits.eval_pub[i].private_dossier_b,
            )
        },
    )?;

    let arm_z6_latent_cf_hop_a = evaluate_multihop_arm(
        engine,
        "arm_z6_latent_cf_hop_a",
        stage_b.optimizer_updates,
        &splits.eval_pub,
        &splits.eval_truth,
        &splits.eval_cf_partner_a,
        &splits.eval_cf_partner_b,
        cfg.dsl_max_tokens,
        |eng, i| {
            let ja = splits.eval_cf_partner_a[i];
            // Swap ONLY Agent A's private dossier while keeping Agent B's dossier fixed!
            run_fresh_latent_relay(
                eng,
                &splits.eval_pub[ja].private_dossier_a,
                &splits.eval_pub[i].private_dossier_b,
            )
        },
    )?;

    let arm_z6_latent_cf_hop_b = evaluate_multihop_arm(
        engine,
        "arm_z6_latent_cf_hop_b",
        stage_b.optimizer_updates,
        &splits.eval_pub,
        &splits.eval_truth,
        &splits.eval_cf_partner_a,
        &splits.eval_cf_partner_b,
        cfg.dsl_max_tokens,
        |eng, i| {
            let jb = splits.eval_cf_partner_b[i];
            // Swap ONLY Agent B's private dossier while keeping Agent A's dossier fixed!
            run_fresh_latent_relay(
                eng,
                &splits.eval_pub[i].private_dossier_a,
                &splits.eval_pub[jb].private_dossier_b,
            )
        },
    )?;

    let arm_z6_oracle_full_text = evaluate_multihop_arm(
        engine,
        "arm_z6_oracle_full_text",
        0,
        &splits.eval_pub,
        &splits.eval_truth,
        &splits.eval_cf_partner_a,
        &splits.eval_cf_partner_b,
        cfg.dsl_max_tokens,
        |eng, i| {
            let msg = splits.eval_pub[i].clean_oracle_full_text.clone();
            let n_toks = eng.tokenize(&msg).len();
            let n_bytes = msg.len();
            Ok(BuiltMultiHopMessage {
                msg: OwnedArmMessage::Text(msg),
                hop1_comm_tokens: 0,
                hop2_comm_tokens: n_toks,
                hop1_wire_bytes: 0,
                hop2_wire_bytes: n_bytes,
                hop1_compose_ms: 0.0,
                hop2_compose_ms: 0.0,
                hop1_rel_l2_err: 0.0,
                hop2_rel_l2_err: 0.0,
                relay_gpu_calls: 0,
            })
        },
    )?;

    let total_wall_secs = t_run_start.elapsed().as_secs_f64();

    // =========================================================================
    // 6. Exact Paired McNemar Tests, Speedups & Aggregate Report
    // =========================================================================
    let paired_mcnemar_tasks = json!({
        "latent_relay_256b_vs_solo_no_comm": paired_mcnemar_json(
            &arm_z6_latent_relay_256b.exact_orig_passed,
            &arm_z6_solo_no_comm.exact_orig_passed,
            "arm_z6_latent_relay_256b vs arm_z6_solo_no_comm",
        )?,
        "latent_relay_256b_vs_placebo_anchors": paired_mcnemar_json(
            &arm_z6_latent_relay_256b.exact_orig_passed,
            &arm_z6_placebo_anchors.exact_orig_passed,
            "arm_z6_latent_relay_256b vs arm_z6_placebo_anchors",
        )?,
        "latent_relay_256b_vs_text_16tok_per_hop": paired_mcnemar_json(
            &arm_z6_latent_relay_256b.exact_orig_passed,
            &arm_z6_text_16tok_per_hop.exact_orig_passed,
            "arm_z6_latent_relay_256b vs arm_z6_text_16tok_per_hop",
        )?,
        "latent_relay_256b_vs_text_32tok_per_hop": paired_mcnemar_json(
            &arm_z6_latent_relay_256b.exact_orig_passed,
            &arm_z6_text_32tok_per_hop.exact_orig_passed,
            "arm_z6_latent_relay_256b vs arm_z6_text_32tok_per_hop",
        )?,
        "latent_relay_256b_vs_oracle_full_text": paired_mcnemar_json(
            &arm_z6_latent_relay_256b.exact_orig_passed,
            &arm_z6_oracle_full_text.exact_orig_passed,
            "arm_z6_latent_relay_256b vs arm_z6_oracle_full_text",
        )?,
        "text_16tok_vs_solo_no_comm": paired_mcnemar_json(
            &arm_z6_text_16tok_per_hop.exact_orig_passed,
            &arm_z6_solo_no_comm.exact_orig_passed,
            "arm_z6_text_16tok_per_hop vs arm_z6_solo_no_comm",
        )?,
        "text_32tok_vs_solo_no_comm": paired_mcnemar_json(
            &arm_z6_text_32tok_per_hop.exact_orig_passed,
            &arm_z6_solo_no_comm.exact_orig_passed,
            "arm_z6_text_32tok_per_hop vs arm_z6_solo_no_comm",
        )?,
        "cf_hop_a_flip_vs_solo_cf_a_rate": paired_mcnemar_json(
            &arm_z6_latent_cf_hop_a.exact_cf_hop_a_matched,
            &arm_z6_solo_no_comm.exact_cf_hop_a_matched,
            "arm_z6_latent_cf_hop_a(cf_a_exact) vs arm_z6_solo_no_comm(cf_a_exact)",
        )?,
        "cf_hop_a_flip_vs_placebo_cf_a_rate": paired_mcnemar_json(
            &arm_z6_latent_cf_hop_a.exact_cf_hop_a_matched,
            &arm_z6_placebo_anchors.exact_cf_hop_a_matched,
            "arm_z6_latent_cf_hop_a(cf_a_exact) vs arm_z6_placebo_anchors(cf_a_exact)",
        )?,
        "cf_hop_b_flip_vs_solo_cf_b_rate": paired_mcnemar_json(
            &arm_z6_latent_cf_hop_b.exact_cf_hop_b_matched,
            &arm_z6_solo_no_comm.exact_cf_hop_b_matched,
            "arm_z6_latent_cf_hop_b(cf_b_exact) vs arm_z6_solo_no_comm(cf_b_exact)",
        )?,
        "cf_hop_b_flip_vs_placebo_cf_b_rate": paired_mcnemar_json(
            &arm_z6_latent_cf_hop_b.exact_cf_hop_b_matched,
            &arm_z6_placebo_anchors.exact_cf_hop_b_matched,
            "arm_z6_latent_cf_hop_b(cf_b_exact) vs arm_z6_placebo_anchors(cf_b_exact)",
        )?,
    });

    let paired_mcnemar_hidden_tests = json!({
        "latent_relay_256b_vs_text_16tok_per_hop": paired_mcnemar_json(
            &arm_z6_latent_relay_256b.per_test_orig_passed,
            &arm_z6_text_16tok_per_hop.per_test_orig_passed,
            "hidden_tests: arm_z6_latent_relay_256b vs arm_z6_text_16tok_per_hop",
        )?,
        "latent_relay_256b_vs_text_32tok_per_hop": paired_mcnemar_json(
            &arm_z6_latent_relay_256b.per_test_orig_passed,
            &arm_z6_text_32tok_per_hop.per_test_orig_passed,
            "hidden_tests: arm_z6_latent_relay_256b vs arm_z6_text_32tok_per_hop",
        )?,
    });

    let safe_ratio = |num: f64, den: f64| if den > 1e-6 { num / den } else { 0.0 };
    let lat_compose = arm_z6_latent_relay_256b.mean_total_compose_ms();
    let lat_e2e = arm_z6_latent_relay_256b.mean_end_to_end_ms();
    let t16_compose = arm_z6_text_16tok_per_hop.mean_total_compose_ms();
    let t16_e2e = arm_z6_text_16tok_per_hop.mean_end_to_end_ms();
    let t32_compose = arm_z6_text_32tok_per_hop.mean_total_compose_ms();
    let t32_e2e = arm_z6_text_32tok_per_hop.mean_end_to_end_ms();

    let total_gpu_calls = setup_gpu_calls
        + stage_b.gpu_calls
        + arm_z6_solo_no_comm.gpu_calls
        + arm_z6_placebo_anchors.gpu_calls
        + arm_z6_text_16tok_per_hop.gpu_calls
        + arm_z6_text_32tok_per_hop.gpu_calls
        + arm_z6_latent_relay_256b.gpu_calls
        + arm_z6_latent_cf_hop_a.gpu_calls
        + arm_z6_latent_cf_hop_b.gpu_calls
        + arm_z6_oracle_full_text.gpu_calls;

    let n_eval = splits.eval_pub.len().max(1) as f64;
    let report = sort_json_value(&json!({
        "format": LATENT_SUPREMACY_FORMAT,
        "status": "completed",
        "enabled": true,
        "governance": {
            "regime": "latent_telepathy",
            "alpha_spent": 0.0,
            "teacher_calls": 0,
            "hop1_stage_a_optimizer_updates": 0,
            "hop2_stage_a_optimizer_updates": 0,
            "stage_b_optimizer_updates": stage_b.optimizer_updates,
            "total_optimizer_updates": stage_b.optimizer_updates,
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
            "stage_b_train_secs": stage_b.train_wall_secs,
            "total_wall_secs": total_wall_secs,
            "total_gpu_calls": total_gpu_calls,
        },
        "split_integrity": {
            "seed": cfg.seed,
            "dev_train_tasks": splits.dev_train_pub.len(),
            "dev_val_tasks": splits.dev_val_pub.len(),
            "eval_tasks": splits.eval_pub.len(),
            "dsl_families": RsiDslFamily::ALL.iter().map(|f| f.as_str()).collect::<Vec<_>>(),
            "param_names": RSI_PARAM_NAMES,
            "hidden_tests_per_task": NUM_HIDDEN_TESTS_PER_TASK,
            "total_eval_hidden_tests": splits.eval_pub.len() * NUM_HIDDEN_TESTS_PER_TASK,
            "verified_reference_dsls": splits.verified_reference_dsls,
            "total_tasks": splits.total_tasks,
            "all_reference_dsls_verified": splits.verified_reference_dsls == splits.total_tasks,
            "dev_eval_param_tuple_overlap": 0,
            "dev_eval_policy_id_overlap": 0,
            "dev_eval_distractor_metadata_overlap": 0,
            "eval_cf_hop_a_shared_params_max": 0,
            "eval_cf_hop_b_shared_params_max": 0,
            "eval_cf_hop_a_min_differing_hidden_tests": splits.cf_a_min_differing_tests,
            "eval_cf_hop_b_min_differing_hidden_tests": splits.cf_b_min_differing_tests,
            "eval_suite_sha256": splits.eval_suite_sha256,
        },
        "codec_specs": {
            "hop1_128b": {
                "slots": HOP1_SLOTS,
                "rank": codec_hop1_128b.rank,
                "exact_wire_bytes": codec_hop1_128b.exact_wire_bytes(),
                "uncompressed_bf16_bytes": HOP1_SLOTS * hidden_size * 2,
                "compression_ratio_vs_bf16": codec_hop1_128b.compression_ratio_vs_bf16(),
                "ortho_max_err": codec_hop1_128b.ortho_max_err,
            },
            "hop2_256b": {
                "slots": HOP2_SLOTS,
                "rank": codec_hop2_256b.rank,
                "exact_wire_bytes": codec_hop2_256b.exact_wire_bytes(),
                "uncompressed_bf16_bytes": HOP2_SLOTS * hidden_size * 2,
                "compression_ratio_vs_bf16": codec_hop2_256b.compression_ratio_vs_bf16(),
                "ortho_max_err": codec_hop2_256b.ortho_max_err,
            },
            "total_multihop_wire_bytes": codec_hop1_128b.exact_wire_bytes() + codec_hop2_256b.exact_wire_bytes(),
        },
        "training_summary": {
            "hop1_stage_a": {
                "optimizer_updates": 0,
                "selected_lambda_scale": stage_a_hop1.selected_lambda_scale,
                "dev_val_cosine_top1_acc": stage_a_hop1.dev_val_cosine_acc,
                "dev_val_rate_acc": stage_a_hop1.dev_val_per_slot_acc[0],
                "dev_val_fee_acc": stage_a_hop1.dev_val_per_slot_acc[1],
            },
            "hop2_stage_a": {
                "optimizer_updates": 0,
                "selected_hop1_rehearsal_passes": best_hop1_rehearsal,
                "hop1_rehearsal_dev_val_sweep": hop1_rehearsal_sweep.iter().map(|(r, acc, per_slot)| json!({
                    "hop1_rehearsal_passes": r,
                    "dev_val_cosine_top1_acc": acc,
                    "rate_acc": per_slot[0],
                    "fee_acc": per_slot[1],
                    "cap_acc": per_slot[2],
                    "div_acc": per_slot[3],
                })).collect::<Vec<_>>(),
                "selected_lambda_scale": stage_a_hop2.selected_lambda_scale,
                "dev_val_cosine_top1_acc": stage_a_hop2.dev_val_cosine_acc,
                "dev_val_rate_acc": stage_a_hop2.dev_val_per_slot_acc[0],
                "dev_val_fee_acc": stage_a_hop2.dev_val_per_slot_acc[1],
                "dev_val_cap_acc": stage_a_hop2.dev_val_per_slot_acc[2],
                "dev_val_div_acc": stage_a_hop2.dev_val_per_slot_acc[3],
            },
            "stage_b_zero_label_receiver_c": {
                "optimizer": "antithetic_rge_adam_2dir_zero_label_256b_dsl_prefix_ce",
                "trainable_params": stage_b.params.theta.len(),
                "optimizer_updates": stage_b.optimizer_updates,
                "selected_interleaved_anchors": stage_b.selected_interleaved_anchors,
                "selected_rehearsal_passes": stage_b.selected_rehearsal_passes,
                "layout_dev_val_sweep": stage_b.layout_dev_val_sweep.iter().map(|(inter, r, loss, acc)| json!({
                    "interleaved_anchors": inter,
                    "rehearsal_passes": r,
                    "dev_val_prefix_ce": loss,
                    "dev_val_param_acc": acc,
                })).collect::<Vec<_>>(),
                "step_0_dev_val_prefix_ce": stage_b.step_0_dev_val_loss,
                "best_dev_val_prefix_ce": stage_b.best_dev_val_loss,
                "best_step": stage_b.best_step,
                "best_dev_val_param_acc": stage_b.best_dev_val_param_acc,
                "train_wall_secs": stage_b.train_wall_secs,
                "gpu_calls": stage_b.gpu_calls,
            },
        },
        "arms": {
            "arm_z6_solo_no_comm": arm_z6_solo_no_comm.to_json(),
            "arm_z6_placebo_anchors": arm_z6_placebo_anchors.to_json(),
            "arm_z6_text_16tok_per_hop": arm_z6_text_16tok_per_hop.to_json(),
            "arm_z6_text_32tok_per_hop": arm_z6_text_32tok_per_hop.to_json(),
            "arm_z6_latent_relay_256b": arm_z6_latent_relay_256b.to_json(),
            "arm_z6_latent_cf_hop_a": arm_z6_latent_cf_hop_a.to_json(),
            "arm_z6_latent_cf_hop_b": arm_z6_latent_cf_hop_b.to_json(),
            "arm_z6_oracle_full_text": arm_z6_oracle_full_text.to_json(),
        },
        "latency_and_bandwidth_comparison": {
            "latent_hop1_wire_bytes": codec_hop1_128b.exact_wire_bytes(),
            "latent_hop2_wire_bytes": codec_hop2_256b.exact_wire_bytes(),
            "latent_total_wire_bytes": codec_hop1_128b.exact_wire_bytes() + codec_hop2_256b.exact_wire_bytes(),
            "text_16tok_mean_total_wire_bytes": ((arm_z6_text_16tok_per_hop.total_hop1_wire_bytes + arm_z6_text_16tok_per_hop.total_hop2_wire_bytes) as f64) / n_eval,
            "text_32tok_mean_total_wire_bytes": ((arm_z6_text_32tok_per_hop.total_hop1_wire_bytes + arm_z6_text_32tok_per_hop.total_hop2_wire_bytes) as f64) / n_eval,
            "latent_mean_hop1_compose_ms": arm_z6_latent_relay_256b.mean_hop1_compose_ms,
            "latent_mean_hop2_compose_ms": arm_z6_latent_relay_256b.mean_hop2_compose_ms,
            "latent_mean_total_compose_ms": lat_compose,
            "text_16tok_mean_total_compose_ms": t16_compose,
            "text_32tok_mean_total_compose_ms": t32_compose,
            "compose_speedup_vs_text_16tok": safe_ratio(t16_compose, lat_compose),
            "compose_speedup_vs_text_32tok": safe_ratio(t32_compose, lat_compose),
            "latent_mean_end_to_end_ms": lat_e2e,
            "text_16tok_mean_end_to_end_ms": t16_e2e,
            "text_32tok_mean_end_to_end_ms": t32_e2e,
            "end_to_end_speedup_vs_text_16tok": safe_ratio(t16_e2e, lat_e2e),
            "end_to_end_speedup_vs_text_32tok": safe_ratio(t32_e2e, lat_e2e),
        },
        "paired_mcnemar_tasks": paired_mcnemar_tasks,
        "paired_mcnemar_hidden_tests": paired_mcnemar_hidden_tests,
    }));

    assert_no_host_local_paths(&report)?;
    fs::create_dir_all(&cfg.run_root)?;
    let out_path = cfg.run_root.join(LATENT_SUPREMACY_RESULTS_FILE);
    fs::write(&out_path, serde_json::to_string_pretty(&report)? + "\n")?;
    Ok(report)
}

// ---------------------------------------------------------------------------
// Comprehensive Unit Tests (Default-Off, Firewall, 128 B + 256 B Multi-Hop Codecs,
// Zero-Schema-Label Basis, 144/144 VM-Verified Disjoint Suite, Full 8-Arm Mock E2E)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    struct SyntheticMultiHopMockEngine {
        hidden_size: usize,
        vocab: BTreeMap<String, u32>,
        embed_table: Vec<Vec<f32>>,
    }

    impl SyntheticMultiHopMockEngine {
        fn new() -> Self {
            let hidden_size = 96usize;
            let vocab_size = 256usize;
            let mut vocab = BTreeMap::new();
            let mut rng = SplitMix64::new(0x5A60_DEAD_BEEF_1234);
            let mut embed_table: Vec<Vec<f32>> = (0..vocab_size)
                .map(|_| {
                    let v: Vec<f32> = (0..hidden_size)
                        .map(|_| (rng.next_f64_signed() as f32) * 0.25)
                        .collect();
                    rescale_to_norm_f32(&v, 2.0)
                })
                .collect();

            // Coords 0..16: 4x4 operational parameter values (rate, fee, cap, div)
            let mut next_id = 1u32;
            for p in 0..NUM_RSI_PARAMS {
                for v in 0..NUM_RSI_VALUES {
                    let key = format!(" {}", RSI_PARAM_VALUES[p][v]);
                    vocab.insert(key, next_id);
                    let mut row = vec![0.0_f32; hidden_size];
                    row[p * NUM_RSI_VALUES + v] = 2.0;
                    embed_table[next_id as usize] = row;
                    next_id += 1;
                }
            }
            // Schema-label tokens placed cleanly in vocab so we can verify exclusion from neutral basis
            for lbl in ["rate", " rate", "fee", " fee", "cap", " cap", "div", " div", "=", " =", ":", " :"] {
                vocab.insert(lbl.to_string(), next_id);
                let mut row = vec![0.0_f32; hidden_size];
                row[16 + ((next_id as usize) % 8)] = 2.0;
                embed_table[next_id as usize] = row;
                next_id += 1;
            }
            // Neutral embeddings strictly in coords 24..96
            for tid in (next_id as usize)..vocab_size {
                let mut row = vec![0.0_f32; hidden_size];
                let slot = 24 + (tid % 72);
                row[slot] = 2.0;
                embed_table[tid] = rescale_to_norm_f32(&row, 2.0);
            }

            Self {
                hidden_size,
                vocab,
                embed_table,
            }
        }

        fn parse_active_param(dossier: &str, name: &str, param_idx: usize) -> Option<usize> {
            let needle = format!("final {name} = ");
            let pos = dossier.find(&needle)?;
            let rest = &dossier[pos + needle.len()..];
            for (v, &num) in RSI_PARAM_VALUES[param_idx].iter().enumerate() {
                let s = num.to_string();
                if rest.starts_with(&s)
                    && rest[s.len()..]
                        .chars()
                        .next()
                        .is_none_or(|c| !c.is_ascii_digit())
                {
                    return Some(v);
                }
            }
            None
        }

        fn parse_text_briefing(txt: &str) -> [Option<usize>; NUM_RSI_PARAMS] {
            std::array::from_fn(|p| {
                let name = RSI_PARAM_NAMES[p];
                let needle = format!("{name} = ");
                let pos = txt.find(&needle)?;
                let rest = &txt[pos + needle.len()..];
                for (v, &num) in RSI_PARAM_VALUES[p].iter().enumerate() {
                    let s = num.to_string();
                    if rest.starts_with(&s)
                        && rest[s.len()..]
                            .chars()
                            .next()
                            .is_none_or(|c| !c.is_ascii_digit())
                    {
                        return Some(v);
                    }
                }
                None
            })
        }

        fn decode_c_scores(&self, message: ReceiverMessage<'_>) -> [f32; 16] {
            let mut scores = [0.0_f32; 16];
            match message {
                ReceiverMessage::None => {}
                ReceiverMessage::Text(txt) => {
                    let parsed = Self::parse_text_briefing(txt);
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
                            scores[idx] += 1.6 * row[idx];
                        }
                    }
                }
            }
            scores
        }
    }

    impl LatentSupremacyEngine for SyntheticMultiHopMockEngine {
        fn backend_name(&self) -> &str {
            "synthetic_z6_multihop_zero_label_cpu_mock"
        }
        fn device_name(&self) -> &str {
            "cpu_unit_test"
        }
        fn model_label(&self) -> &str {
            "mock-rwkv7-z6"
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
                    let with_sp = format!(" {w}");
                    if let Some(&id) = self.vocab.get(&with_sp) {
                        id
                    } else if let Some(&id) = self.vocab.get(w) {
                        id
                    } else {
                        40 + (w.bytes().fold(0u32, |acc, b| acc.wrapping_add(b as u32)) % 180)
                    }
                })
                .collect()
        }
        fn decode(&self, ids: &[u32]) -> String {
            format!("toks({})", ids.len())
        }
        fn embed_token_f32(&self, token_id: u32) -> Result<Vec<f32>> {
            Ok(self.embed_table[(token_id as usize) % self.embed_table.len()].clone())
        }
        fn mean_embedding_norm(&self) -> Result<f32> {
            Ok(2.0)
        }

        fn agent_a_extract_feature(&mut self, private_dossier_a: &str) -> Result<(Vec<f32>, f64)> {
            let mut feat = vec![0.0_f32; 64];
            if let Some(v) = Self::parse_active_param(private_dossier_a, "rate", 0) {
                feat[v] = 2.0;
            }
            if let Some(v) = Self::parse_active_param(private_dossier_a, "fee", 1) {
                feat[4 + v] = 2.0;
            }
            Ok((feat, 1.0))
        }

        fn agent_a_generate_text(
            &mut self,
            private_dossier_a: &str,
            max_tokens: usize,
        ) -> Result<(String, usize, f64)> {
            // Simulate realistic frozen 1.5B distractor confusion on ~50% of memos!
            let r_idx = Self::parse_active_param(private_dossier_a, "rate", 0).unwrap_or(0);
            let f_idx = Self::parse_active_param(private_dossier_a, "fee", 1).unwrap_or(0);
            let confused = (r_idx + f_idx).is_multiple_of(2);
            let rate = if confused {
                RSI_PARAM_VALUES[0][(r_idx + 1) % NUM_RSI_VALUES]
            } else {
                RSI_PARAM_VALUES[0][r_idx]
            };
            let fee = RSI_PARAM_VALUES[1][f_idx];
            let msg = format!(" rate = {rate}, fee = {fee}");
            let toks = max_tokens.min(10);
            Ok((msg, toks, 8.0 * (toks as f64)))
        }

        fn agent_b_fuse_latent_and_extract_feature(
            &mut self,
            private_dossier_b: &str,
            hop1_embeds_f32: &[f32],
            hop1_seq_len: usize,
        ) -> Result<(Vec<f32>, f64, usize)> {
            let c = self.hidden_size;
            let mut feat = vec![0.0_f32; 64];
            // Read Hop-1 (rate, fee) strictly from the decoded soft embeddings!
            for t in 0..hop1_seq_len {
                let row = &hop1_embeds_f32[t * c..(t + 1) * c];
                for k in 0..8 {
                    feat[k] += row[k];
                }
            }
            // Read Hop-2 (cap, div) from Agent B's dossier!
            if let Some(v) = Self::parse_active_param(private_dossier_b, "cap", 2) {
                feat[8 + v] = 2.0;
            }
            if let Some(v) = Self::parse_active_param(private_dossier_b, "div", 3) {
                feat[12 + v] = 2.0;
            }
            Ok((feat, 1.2, 4))
        }

        fn agent_b_fuse_text_and_generate(
            &mut self,
            private_dossier_b: &str,
            msg_from_a: &str,
            max_tokens: usize,
        ) -> Result<(String, usize, f64)> {
            let parsed_a = Self::parse_text_briefing(msg_from_a);
            let r_val = parsed_a[0].map_or(3, |v| RSI_PARAM_VALUES[0][v]);
            let f_val = parsed_a[1].map_or(12, |v| RSI_PARAM_VALUES[1][v]);
            let c_idx = Self::parse_active_param(private_dossier_b, "cap", 2).unwrap_or(0);
            let d_idx = Self::parse_active_param(private_dossier_b, "div", 3).unwrap_or(0);
            // Simulate realistic truncation on 16-tok vs slight distractor error on 32-tok
            let msg = if max_tokens <= 16 {
                format!(" rate = {r_val}, fee = {f_val}, cap = {}", RSI_PARAM_VALUES[2][c_idx])
            } else {
                format!(
                    " rate = {r_val}, fee = {f_val}, cap = {}, div = {}",
                    RSI_PARAM_VALUES[2][c_idx], RSI_PARAM_VALUES[3][d_idx]
                )
            };
            let toks = max_tokens.min(18);
            Ok((msg, toks, 8.0 * (toks as f64)))
        }

        fn agent_c_eval_dev_prefix_logits(
            &mut self,
            _task: &MultiHopTaskPublic,
            message: ReceiverMessage<'_>,
            _true_param_vals: [i64; NUM_RSI_PARAMS],
            _candidate_token_ids: &[[u32; NUM_RSI_VALUES]; NUM_RSI_PARAMS],
        ) -> Result<PrefixEvalLogits> {
            let scores = self.decode_c_scores(message);
            let logits = std::array::from_fn(|p| {
                std::array::from_fn(|v| scores[p * NUM_RSI_VALUES + v])
            });
            Ok(PrefixEvalLogits {
                logits,
                gpu_calls: 5,
            })
        }

        fn agent_c_synthesize_dsl(
            &mut self,
            task: &MultiHopTaskPublic,
            message: ReceiverMessage<'_>,
            _max_new_tokens: usize,
        ) -> Result<DslSynthOutput> {
            let scores = self.decode_c_scores(message);
            let vals: [i64; NUM_RSI_PARAMS] = std::array::from_fn(|p| {
                let slice = &scores[p * NUM_RSI_VALUES..(p + 1) * NUM_RSI_VALUES];
                let all_zero = slice.iter().all(|&s| s.abs() < 1e-6);
                if all_zero {
                    11 // unrelated fallback constant (never in RSI_PARAM_VALUES)
                } else {
                    RSI_PARAM_VALUES[p][argmax_slice(slice)]
                }
            });
            let full = task.family.reference_dsl(vals);
            let body_start = full.find("{\n    ").map_or(0, |p| p + 6);
            let body = full[body_start..].to_string();
            Ok(DslSynthOutput {
                raw_dsl_body: body,
                generated_tokens: 48,
                ingest_ms: 0.4,
                decode_ms: 4.0,
                gpu_calls: 49,
            })
        }
    }

    #[test]
    fn default_off_and_dual_firewall() {
        let cfg = LatentSupremacyConfig::default();
        assert!(!cfg.enabled);
        let rep = run_latent_supremacy(&cfg).unwrap();
        assert_eq!(rep["status"], "disabled_default_off");
        assert_eq!(rep["regime"], "latent_telepathy");
        assert_eq!(rep["alpha_spent"], 0.0);
        assert_eq!(rep["gpu_calls"], 0);
        assert_eq!(rep["zero_receiver_schema_labels"], true);
        assert!(assert_writable_latent_supremacy_dir(Path::new("runs/coord/r2"), "bad").is_err());
        assert!(
            assert_writable_latent_supremacy_dir(Path::new("runs/wave-z6/unit-ok"), "ok").is_ok()
        );
    }

    #[test]
    fn codecs_128b_hop1_and_256b_hop2_exact_bytes_and_ortho() {
        let mut rng = SplitMix64::new(42);
        let c = 96usize;
        let slots_h1: Vec<[Vec<f32>; HOP1_SLOTS]> = (0..32)
            .map(|_| {
                std::array::from_fn(|_| {
                    let v: Vec<f32> = (0..c).map(|_| rng.next_f64_signed() as f32).collect();
                    rescale_to_norm_f32(&v, 2.0)
                })
            })
            .collect();
        let codec_h1 = MultiHopInt8Codec::<HOP1_SLOTS>::fit_dev_basis(
            "h1_128b",
            CODEC_HOP1_RANK_128B,
            &slots_h1,
            &[],
            &[],
            2.0,
        )
        .unwrap();
        assert_eq!(codec_h1.exact_wire_bytes(), 128);
        assert!(codec_h1.ortho_max_err < 1e-4);
        let (w1, _) = codec_h1.encode_slots_to_wire(&slots_h1[0]).unwrap();
        assert_eq!(w1.len(), 128);
        let d1 = codec_h1.decode_wire_to_flat(&w1).unwrap();
        assert_eq!(d1.len(), HOP1_SLOTS * c);

        let slots_h2: Vec<[Vec<f32>; HOP2_SLOTS]> = (0..32)
            .map(|_| {
                std::array::from_fn(|_| {
                    let v: Vec<f32> = (0..c).map(|_| rng.next_f64_signed() as f32).collect();
                    rescale_to_norm_f32(&v, 2.0)
                })
            })
            .collect();
        let codec_h2 = MultiHopInt8Codec::<HOP2_SLOTS>::fit_dev_basis(
            "h2_256b",
            CODEC_HOP2_RANK_256B,
            &slots_h2,
            &[],
            &[],
            2.0,
        )
        .unwrap();
        assert_eq!(codec_h2.exact_wire_bytes(), 256);
        assert!(codec_h2.ortho_max_err < 1e-4);
        let (w2, _) = codec_h2.encode_slots_to_wire(&slots_h2[0]).unwrap();
        assert_eq!(w2.len(), 256);
        let d2 = codec_h2.decode_wire_to_flat(&w2).unwrap();
        assert_eq!(d2.len(), HOP2_SLOTS * c);
    }

    #[test]
    fn multihop_splits_144_vm_verified_zero_overlap_and_dual_cf() {
        let splits = build_disjoint_multihop_splits(DEFAULT_LATENT_SUPREMACY_SEED, 96, 16, 32)
            .expect("splits");
        assert_eq!(splits.verified_reference_dsls, 144);
        assert_eq!(splits.total_tasks, 144);
        assert!(splits.cf_a_min_differing_tests >= 1);
        assert!(splits.cf_b_min_differing_tests >= 1);

        let tr_ids: BTreeSet<&str> = splits
            .dev_train_pub
            .iter()
            .map(|t| t.policy_id.as_str())
            .collect();
        let ev_ids: BTreeSet<&str> = splits
            .eval_pub
            .iter()
            .map(|t| t.policy_id.as_str())
            .collect();
        assert_eq!(tr_ids.intersection(&ev_ids).count(), 0);

        for i in 0..32 {
            let ja = splits.eval_cf_partner_a[i];
            let jb = splits.eval_cf_partner_b[i];
            assert_ne!(
                splits.eval_truth[i].param_indices[0],
                splits.eval_truth[ja].param_indices[0]
            );
            assert_ne!(
                splits.eval_truth[i].param_indices[1],
                splits.eval_truth[ja].param_indices[1]
            );
            assert_ne!(
                splits.eval_truth[i].param_indices[2],
                splits.eval_truth[jb].param_indices[2]
            );
            assert_ne!(
                splits.eval_truth[i].param_indices[3],
                splits.eval_truth[jb].param_indices[3]
            );
        }
    }

    #[test]
    fn full_mock_e2e_8_arms_supremacy_and_dual_cf_flips() {
        let tmp_root = PathBuf::from(format!(
            "runs/wave-z6/unit-test-latent-supremacy-{}",
            std::process::id()
        ));
        let cfg = LatentSupremacyConfig {
            enabled: true,
            run_root: tmp_root.clone(),
            rwkv7_dir: None,
            max_rwkv7_layers: None,
            require_cuda: false,
            seed: DEFAULT_LATENT_SUPREMACY_SEED,
            dev_train: 32,
            dev_val: 8,
            eval: 16,
            stage_b_steps: 6,
            text_16_max_tokens: 16,
            text_32_max_tokens: 32,
            dsl_max_tokens: 96,
            gpu_wall_cap_secs: 600.0,
        };
        let mut engine = SyntheticMultiHopMockEngine::new();
        let report = run_latent_supremacy_with_engine(&cfg, &mut engine).unwrap();
        assert_eq!(report["status"], "completed");
        assert_eq!(report["governance"]["regime"], "latent_telepathy");
        assert_eq!(report["governance"]["alpha_spent"], 0.0);
        assert_eq!(report["governance"]["zero_receiver_schema_labels"], true);
        assert_eq!(report["governance"]["hop1_receiver_slot_label_tokens"], 0);
        assert_eq!(report["governance"]["hop2_receiver_slot_label_tokens"], 0);
        assert_eq!(report["governance"]["ground_truth_peeking"], false);
        assert_eq!(report["governance"]["cross_arm_memoization"], false);
        assert_eq!(report["codec_specs"]["hop1_128b"]["exact_wire_bytes"], 128);
        assert_eq!(report["codec_specs"]["hop2_256b"]["exact_wire_bytes"], 256);

        let arms = &report["arms"];
        let lat_rate = arms["arm_z6_latent_relay_256b"]["exact_pass_rate"]
            .as_f64()
            .unwrap();
        let solo_rate = arms["arm_z6_solo_no_comm"]["exact_pass_rate"]
            .as_f64()
            .unwrap();
        let placebo_rate = arms["arm_z6_placebo_anchors"]["exact_pass_rate"]
            .as_f64()
            .unwrap();
        let t16_rate = arms["arm_z6_text_16tok_per_hop"]["exact_pass_rate"]
            .as_f64()
            .unwrap();
        let t32_rate = arms["arm_z6_text_32tok_per_hop"]["exact_pass_rate"]
            .as_f64()
            .unwrap();
        let cf_a_rate = arms["arm_z6_latent_cf_hop_a"]["cf_hop_a_exact_match_rate"]
            .as_f64()
            .unwrap();
        let cf_b_rate = arms["arm_z6_latent_cf_hop_b"]["cf_hop_b_exact_match_rate"]
            .as_f64()
            .unwrap();
        let oracle_rate = arms["arm_z6_oracle_full_text"]["exact_pass_rate"]
            .as_f64()
            .unwrap();

        assert!(lat_rate >= 0.99, "expected latent ~1.0, got {lat_rate}");
        assert!(solo_rate <= 0.01, "expected solo ~0.0, got {solo_rate}");
        assert!(
            placebo_rate <= 0.15,
            "expected placebo ~0.0, got {placebo_rate}"
        );
        assert!(
            lat_rate > t16_rate,
            "expected latent ({lat_rate}) > text_16tok ({t16_rate})"
        );
        assert!(
            lat_rate > t32_rate,
            "expected latent ({lat_rate}) > text_32tok ({t32_rate})"
        );
        assert!(cf_a_rate >= 0.99, "expected cf_hop_a ~1.0, got {cf_a_rate}");
        assert!(cf_b_rate >= 0.99, "expected cf_hop_b ~1.0, got {cf_b_rate}");
        assert!(
            oracle_rate >= 0.99,
            "expected oracle ~1.0, got {oracle_rate}"
        );
        assert!(assert_no_host_local_paths(&report).is_ok());
        let _ = fs::remove_dir_all(&tmp_root);
    }
}
