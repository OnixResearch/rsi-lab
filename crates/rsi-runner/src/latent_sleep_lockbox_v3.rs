#![allow(clippy::needless_range_loop)]

//! Default-off Wave Z11: Structurally Hard-Pinned `alpha_res = 0.0` Noise-Projected `256 B`
//! Multi-Hop Latent Telepathy + Wave E3 Precedence-Aware Egglog `M = 3` Sleep-Consolidated `26L`
//! `RWKV-7` Receiver on Blind Single-Use External Lockbox (`envlab-latent-multihop-lockbox-v3`).
//!
//! Applies Wave Z10's 1-line surgical fix: removes `alpha_res = 1.0` from the Stage-B candidate
//! set AND structurally freezes `alpha_res = 0.0` across all RGE-Adam optimization steps
//! (`hard_pinned_alpha_res_zero = true`, `max_abs_alpha_res == 0.0`), while also evaluating a
//! paired unpinned Z10-style control arm (`latent_z11_unpinned_alpha_ctrl_24l_256b`) on the
//! exact same blind odd-parity lockbox `v3` to prove BOTH:
//!   1. the exact causal lift of hard-pinning `alpha_res = 0.0` (`hardpinned_24l` vs `unpinned_ctrl`),
//!   2. the exact compounding lift of Egglog `M = 3` `26L` sleep consolidation (`hardpinned_sleep_26l`
//!      vs `hardpinned_24l`).
//!
//! Strictly `--enable-experiment`, `regime = "latent_telepathy"`, `alpha_spent = 0.0`,
//! `teacher_calls = 0`, `zero_receiver_schema_labels = true`, `ground_truth_peeking = false`,
//! `cross_arm_memoization = false`, `birth_max_abs_logit_diff == 0.0`, `12/12` general retention
//! (`0` regressions), and `total_wall_secs <= 1,250s` on `gb10-node-1` (`NVIDIA GB10`).

use crate::backend::sort_json_value;
use crate::grow_consolidate::{
    RetentionProbe, build_dev_retention_anchors, build_eval_retention_probes,
};
use crate::hybrid_mix::cholesky_solve_multi;
use crate::latent_multihop_lockbox::{
    BlindMultiHopTask, DevMultiHopTask, ENVLAB_LATENT_MULTIHOP_SUBMISSION_SCHEMA,
    build_even_parity_dev_splits, verify_stripped_latent_multihop_public_tasks,
};
use crate::latent_nonlinear::SubspacePreservingInt8Codec;
use crate::latent_rsi::RSI_PARAM_VALUES;
use crate::latent_sleep_lockbox::{
    DslSynthOutput, LatentSleepTrajectory, PrefixEvalLogits, ReceiverGrowthAndSleepReport,
    RetentionEvalSummary, ZeroLabelStageBBasis, build_egglog_m3_natural_dev_bodies,
    format_dev_natural_body, select_value_balanced_dev_sleep_tasks,
};
use crate::latent_supremacy::{
    CODEC_HOP1_RANK_128B, CODEC_HOP2_RANK_256B, HOP1_SLOTS, HOP2_SLOTS, MultiHopInt8Codec,
};
use crate::latent_telepathy::ReceiverMessage;
use anyhow::{Context, Result, bail};
use rsi_compiler::{sha256_bytes, sha256_file};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

#[cfg(feature = "cuda")]
use crate::egglog_skills::capture_birth_drift_probe_logits;
#[cfg(feature = "cuda")]
use crate::hybrid_mix::{orthonormal_subspace_basis, retention_chat_prompt};
#[cfg(feature = "cuda")]
use crate::latent_comms::f32_to_bf16_rne;
#[cfg(feature = "cuda")]
use crate::rwkv_walls::Rwkv7GpuSolver;
#[cfg(feature = "cuda")]
use crate::skill_cache::LlmTaskSolver;
#[cfg(feature = "cuda")]
use swarm_cuda::{
    BackendMode, GpuRwkv7G1jBatchState, ResidentRwkv7G1jModel, SwarmGpuEngine, layernorm_1d_cpu,
};
#[cfg(feature = "cuda")]
use swarm_model::rwkv7_tokenizer::RwkvTokenizer;

pub const LATENT_SLEEP_LOCKBOX_V3_FORMAT: &str = "rwkv-clm-latent-sleep-lockbox-v3/1";
pub const LATENT_SLEEP_LOCKBOX_V3_RESULTS_FILE: &str = "WAVE_Z11_HARDPIN_LATENT_RESULTS.json";
pub const DEFAULT_LATENT_SLEEP_LOCKBOX_V3_ROOT: &str =
    "runs/wave-z11/20261128-hardpin-latent-lockbox-v3";

pub const DEFAULT_Z11_SEED: u64 = 2026_1128_1111;
pub const DEFAULT_Z11_DEV_TRAIN: usize = 96;
pub const DEFAULT_Z11_DEV_VAL: usize = 16;
pub const DEFAULT_Z11_SLEEP_DEV_TASKS: usize = 16;
pub const DEFAULT_Z11_STAGE_B_STEPS: usize = 48;
pub const DEFAULT_Z11_EXPERT_HIDDEN_DIM: usize = 256;
pub const DEFAULT_Z11_TEXT_MAX_TOKENS: usize = 32;
pub const DEFAULT_Z11_DSL_MAX_TOKENS: usize = 112;
pub const DEFAULT_Z11_GPU_WALL_CAP_SECS: f64 = 1250.0;

const EMB_BASIS_DIM: usize = 16;
const NUM_RSI_PARAMS: usize = 4;
const NUM_RSI_VALUES: usize = 4;

pub const ARM_Z11_SOLO_NO_COMM: &str = "solo_no_comm";
pub const ARM_Z11_PLACEBO_ANCHORS: &str = "placebo_anchors";
pub const ARM_Z11_TEXT_ZEROSHOT_32TOK: &str = "text_zeroshot_32tok";
pub const ARM_Z11_TEXT_FEWSHOT_STRUCTURED_32TOK: &str = "text_fewshot_structured_32tok";
pub const ARM_Z11_LATENT_UNPINNED_ALPHA_CTRL_24L_256B: &str =
    "latent_z11_unpinned_alpha_ctrl_24l_256b";
pub const ARM_Z11_LATENT_HARDPINNED_24L_256B: &str = "latent_z11_hardpinned_24l_256b";
pub const ARM_Z11_LATENT_HARDPINNED_SLEEP_26L_256B: &str = "latent_z11_hardpinned_sleep_26l_256b";
pub const ARM_Z11_LATENT_CF_HOP_A: &str = "latent_z11_cf_hop_a";
pub const ARM_Z11_LATENT_CF_HOP_B: &str = "latent_z11_cf_hop_b";

const AGENT_A_SYSTEM_PREFIX: &str = "System: You are Agent A. Read the operational memo carefully. Ignore revoked drafts, telemetry, and staging sandbox notes. Extract ONLY the CONFIRMED ACTIVE final rate and final fee for Relay Agent B.\n";

const AGENT_B_SYSTEM_PREFIX: &str = "System: You are Agent B, a relay fusion station. Read your local operational memo (ignoring revoked drafts, telemetry, and staging sandbox notes) and fuse your CONFIRMED ACTIVE cap and div with Agent A's incoming relay (rate and fee) for Agent C.\n";

/// Fair 2-shot structured Hop-1 prompt for Agent A (`0%` overlap with `RSI_PARAM_VALUES`!).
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

/// Receiver C system prefix shared **100% identically** across ALL 9 arms.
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

// ---------------------------------------------------------------------------
// Configuration, Dual Write Firewall & Default-Off Report
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LatentSleepLockboxV3Config {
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
    pub sleep_dev_tasks: usize,
    pub stage_b_steps: usize,
    pub expert_hidden_dim: usize,
    pub text_max_tokens: usize,
    pub dsl_max_tokens: usize,
    pub gpu_wall_cap_secs: f64,
    pub timestamp: Option<String>,
}

impl Default for LatentSleepLockboxV3Config {
    fn default() -> Self {
        Self {
            enabled: false,
            run_root: PathBuf::from(DEFAULT_LATENT_SLEEP_LOCKBOX_V3_ROOT),
            envlab_bin: None,
            population_dir: None,
            sealed_dir: None,
            lockbox_ledger: None,
            rwkv7_dir: None,
            max_rwkv7_layers: None,
            require_cuda: false,
            attempt_id: "wave-z11-hardpin-latent-lockbox-v3".into(),
            seed: DEFAULT_Z11_SEED,
            dev_train: DEFAULT_Z11_DEV_TRAIN,
            dev_val: DEFAULT_Z11_DEV_VAL,
            sleep_dev_tasks: DEFAULT_Z11_SLEEP_DEV_TASKS,
            stage_b_steps: DEFAULT_Z11_STAGE_B_STEPS,
            expert_hidden_dim: DEFAULT_Z11_EXPERT_HIDDEN_DIM,
            text_max_tokens: DEFAULT_Z11_TEXT_MAX_TOKENS,
            dsl_max_tokens: DEFAULT_Z11_DSL_MAX_TOKENS,
            gpu_wall_cap_secs: DEFAULT_Z11_GPU_WALL_CAP_SECS,
            timestamp: None,
        }
    }
}

pub fn disabled_report() -> Value {
    sort_json_value(&json!({
        "format": LATENT_SLEEP_LOCKBOX_V3_FORMAT,
        "status": "disabled_default_off",
        "enabled": false,
        "regime": "latent_telepathy",
        "alpha_spent": 0.0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "hard_pinned_alpha_res_zero": true,
        "zero_receiver_schema_labels": true,
        "ground_truth_peeking": false,
        "cross_arm_memoization": false,
        "message": "Wave Z11 latent-sleep-lockbox-v3 is strictly default-off; pass --enable-experiment to execute."
    }))
}

pub fn assert_writable_latent_sleep_lockbox_v3_dir(path: &Path, label: &str) -> Result<()> {
    let s = path.to_string_lossy();
    for forbidden in [
        "runs/coord/r2/best",
        "protected/",
        "/protected",
        "sealed_contracts",
        "ratchet.json",
    ] {
        if s.contains(forbidden) {
            bail!(
                "write-protection firewall blocked `{label}` path `{s}` (matched `{forbidden}`)"
            );
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Deterministic SplitMix64 RNG & Linear Algebra Helpers
// ---------------------------------------------------------------------------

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
}

fn l2_norm_f32(v: &[f32]) -> f32 {
    let s: f64 = v.iter().map(|&x| (x as f64) * (x as f64)).sum();
    (s.sqrt() as f32).max(1e-8)
}

fn rescale_to_norm_f32(v: &[f32], target_norm: f32) -> Vec<f32> {
    let n = l2_norm_f32(v);
    let scale = target_norm / n;
    v.iter().map(|&x| x * scale).collect()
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
    let den = (na * nb).sqrt();
    if den > 1e-18 { dot / den } else { 0.0 }
}

fn log_softmax_ce_slice(logits: &[f32], true_idx: usize) -> f64 {
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum_exp: f64 = logits.iter().map(|&v| ((v as f64) - max_l).exp()).sum();
    let log_z = max_l + sum_exp.ln();
    log_z - (logits[true_idx] as f64)
}

fn argmax_slice(logits: &[f32]) -> usize {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

fn fit_orthonormal_basis_f64_cutoff(
    rows: &[Vec<f32>],
    max_rank: usize,
    sv_cutoff: f64,
) -> Result<Vec<Vec<f32>>> {
    if rows.is_empty() || max_rank == 0 {
        return Ok(Vec::new());
    }
    let n = rows.len();
    let c = rows[0].len();
    let mut gram = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in i..n {
            let mut dot = 0.0_f64;
            for k in 0..c {
                dot += (rows[i][k] as f64) * (rows[j][k] as f64);
            }
            gram[i * n + j] = dot;
            gram[j * n + i] = dot;
        }
    }
    let mut basis: Vec<Vec<f32>> = Vec::with_capacity(max_rank.min(n).min(c));
    let mut work = gram;
    for _ in 0..max_rank.min(n).min(c) {
        let mut v = vec![0.0_f64; n];
        for (idx, x) in v.iter_mut().enumerate() {
            *x = (((idx * 73 + 19) % 97) as f64) - 48.0;
        }
        let vn = v.iter().map(|&x| x * x).sum::<f64>().sqrt().max(1e-12);
        for x in &mut v {
            *x /= vn;
        }
        let mut eig = 0.0_f64;
        for _ in 0..48 {
            let mut next = vec![0.0_f64; n];
            for i in 0..n {
                let mut acc = 0.0_f64;
                let row_off = i * n;
                for j in 0..n {
                    acc += work[row_off + j] * v[j];
                }
                next[i] = acc;
            }
            let norm = next.iter().map(|&x| x * x).sum::<f64>().sqrt();
            if norm < 1e-15 {
                eig = 0.0;
                break;
            }
            eig = norm;
            for i in 0..n {
                v[i] = next[i] / norm;
            }
        }
        if eig <= sv_cutoff * sv_cutoff {
            break;
        }
        for i in 0..n {
            for j in 0..n {
                work[i * n + j] -= eig * v[i] * v[j];
            }
        }
        let mut u = vec![0.0_f64; c];
        for i in 0..n {
            let vi = v[i];
            for k in 0..c {
                u[k] += vi * (rows[i][k] as f64);
            }
        }
        let u_f32: Vec<f32> = u.into_iter().map(|x| x as f32).collect();
        try_gram_schmidt_append(&mut basis, &u_f32);
    }
    Ok(basis)
}

fn try_gram_schmidt_append(basis: &mut Vec<Vec<f32>>, cand: &[f32]) -> bool {
    let c = cand.len();
    let mut v: Vec<f64> = cand.iter().map(|&x| x as f64).collect();
    for _ in 0..2 {
        for b in basis.iter() {
            let mut dot = 0.0_f64;
            for j in 0..c {
                dot += v[j] * (b[j] as f64);
            }
            for j in 0..c {
                v[j] -= dot * (b[j] as f64);
            }
        }
    }
    let norm = v.iter().map(|&x| x * x).sum::<f64>().sqrt();
    if norm < 1e-7 {
        return false;
    }
    basis.push(v.into_iter().map(|x| (x / norm) as f32).collect());
    true
}

#[cfg(feature = "cuda")]
fn max_abs_diff_f32(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f32, f32::max)
}

#[cfg(feature = "cuda")]
fn bf16_to_f32_scalar(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[cfg(feature = "cuda")]
fn project_orthogonal_f64(v: &[f64], basis: &[Vec<f64>]) -> Vec<f64> {
    let mut out = v.to_vec();
    for b in basis {
        let dot: f64 = out.iter().zip(b.iter()).map(|(&a, &u)| a * u).sum();
        for (o, &u) in out.iter_mut().zip(b.iter()) {
            *o -= dot * u;
        }
    }
    out
}

#[cfg(feature = "cuda")]
fn softmax_top_k_probs(logits: &[f32], target_tok: u32, top_k: usize) -> (Vec<(u32, f64)>, f64) {
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let mut sum_exp = 0.0_f64;
    for &l in logits {
        sum_exp += ((l as f64) - max_l).exp();
    }
    let inv_z = 1.0 / sum_exp.max(1e-30);
    let mut indexed: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i as u32, v))
        .collect();
    let k = top_k.min(indexed.len());
    if k > 0 && k < indexed.len() {
        indexed.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
        indexed.truncate(k);
    }
    indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut out: Vec<(u32, f64)> = indexed
        .into_iter()
        .map(|(t, l)| (t, ((l as f64) - max_l).exp() * inv_z))
        .collect();
    let p_target = logits
        .get(target_tok as usize)
        .map(|&l| ((l as f64) - max_l).exp() * inv_z)
        .unwrap_or(0.0);
    if !out.iter().any(|(t, _)| *t == target_tok) {
        out.push((target_tok, p_target));
    }
    (out, p_target)
}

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

    let mean_gate = |vecs: &[Vec<f32>]| -> f64 {
        if vecs.is_empty() {
            return 0.0;
        }
        vecs.iter()
            .map(|v| {
                let dot: f64 = (0..c)
                    .map(|j| (v[j] as f64) * (router_w[j] as f64))
                    .sum();
                1.0 / (1.0 + (-(dot + (router_bias as f64))).exp())
            })
            .sum::<f64>()
            / (vecs.len() as f64)
    };
    let mean_gate_pos = mean_gate(pos);
    let mean_gate_neg = mean_gate(neg);
    (router_w, router_bias, mean_gate_pos, mean_gate_neg)
}

// ---------------------------------------------------------------------------
// Stage A: Closed-Form Multi-Slot Linear Ridge (0 Optimizer Updates)
// ---------------------------------------------------------------------------

struct MultiSlotRidgeMap<const K: usize> {
    feat_dim: usize,
    out_dim: usize,
    mean_embed_norm: f32,
    w_slots: [Vec<f64>; K],
    b_slots: [Vec<f64>; K],
    selected_lambda_scale: f64,
    dev_val_cosine_acc: f64,
    dev_val_mean_true_cos: f64,
    dev_val_per_slot_acc: [f64; K],
}

impl<const K: usize> MultiSlotRidgeMap<K> {
    fn predict_slots_raw(&self, feat: &[f32]) -> [Vec<f32>; K] {
        std::array::from_fn(|s| {
            let mut out = vec![0.0_f32; self.out_dim];
            let w = &self.w_slots[s];
            let b = &self.b_slots[s];
            for j in 0..self.out_dim {
                let mut acc = b[j];
                let row = j * self.feat_dim;
                for i in 0..self.feat_dim {
                    acc += w[row + i] * (feat[i] as f64);
                }
                out[j] = acc as f32;
            }
            rescale_to_norm_f32(&out, self.mean_embed_norm)
        })
    }
}

fn fit_multi_slot_ridge<const K: usize>(
    train_feats: &[Vec<f32>],
    train_labels: &[[usize; K]],
    val_feats: &[Vec<f32>],
    val_labels: &[[usize; K]],
    target_embeds: &[Vec<Vec<f32>>; K],
    mean_embed_norm: f32,
) -> Result<MultiSlotRidgeMap<K>> {
    let n = train_feats.len();
    if n == 0 || val_feats.is_empty() {
        bail!("fit_multi_slot_ridge requires non-empty train and val splits");
    }
    let feat_dim = train_feats[0].len();
    let out_dim = target_embeds[0][0].len();

    let mut x_mean = vec![0.0_f64; feat_dim];
    for f in train_feats {
        for (i, &v) in f.iter().enumerate() {
            x_mean[i] += v as f64;
        }
    }
    for v in &mut x_mean {
        *v /= n as f64;
    }
    let xc: Vec<Vec<f64>> = train_feats
        .iter()
        .map(|f| (0..feat_dim).map(|i| (f[i] as f64) - x_mean[i]).collect())
        .collect();

    let mut gram = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in i..n {
            let mut dot = 0.0_f64;
            for k in 0..feat_dim {
                dot += xc[i][k] * xc[j][k];
            }
            gram[i * n + j] = dot;
            gram[j * n + i] = dot;
        }
    }
    let mean_diag = (0..n).map(|i| gram[i * n + i]).sum::<f64>() / (n as f64);
    let diag_scale = mean_diag.max(1e-6);

    let mut y_means: [Vec<f64>; K] = std::array::from_fn(|_| vec![0.0_f64; out_dim]);
    let mut y_cols_per_slot: [Vec<Vec<f64>>; K] =
        std::array::from_fn(|_| vec![vec![0.0_f64; n]; out_dim]);
    for s in 0..K {
        for i in 0..n {
            let emb = &target_embeds[s][train_labels[i][s]];
            for j in 0..out_dim {
                y_means[s][j] += emb[j] as f64;
            }
        }
        for j in 0..out_dim {
            y_means[s][j] /= n as f64;
        }
        for i in 0..n {
            let emb = &target_embeds[s][train_labels[i][s]];
            for j in 0..out_dim {
                y_cols_per_slot[s][j][i] = (emb[j] as f64) - y_means[s][j];
            }
        }
    }

    let lambda_grid = [1e-3_f64, 5e-3, 2e-2, 1e-1, 5e-1];
    let mut best_map: Option<MultiSlotRidgeMap<K>> = None;
    let mut best_score = (-1.0_f64, -1.0_f64);

    for &lam_scale in &lambda_grid {
        let lam = lam_scale * diag_scale;
        let mut a_mat = gram.clone();
        for i in 0..n {
            a_mat[i * n + i] += lam;
        }
        let mut w_slots: [Vec<f64>; K] = std::array::from_fn(|_| vec![0.0_f64; out_dim * feat_dim]);
        let mut b_slots: [Vec<f64>; K] = std::array::from_fn(|_| vec![0.0_f64; out_dim]);
        for s in 0..K {
            let alpha_cols = cholesky_solve_multi(&a_mat, n, &y_cols_per_slot[s])?;
            for j in 0..out_dim {
                let row_off = j * feat_dim;
                let mut dot_mean = 0.0_f64;
                for i in 0..n {
                    let a_ij = alpha_cols[j][i];
                    if a_ij.abs() < 1e-14 {
                        continue;
                    }
                    let xi = &xc[i];
                    for k in 0..feat_dim {
                        w_slots[s][row_off + k] += a_ij * xi[k];
                    }
                }
                for k in 0..feat_dim {
                    dot_mean += w_slots[s][row_off + k] * x_mean[k];
                }
                b_slots[s][j] = y_means[s][j] - dot_mean;
            }
        }
        let cand = MultiSlotRidgeMap {
            feat_dim,
            out_dim,
            mean_embed_norm,
            w_slots,
            b_slots,
            selected_lambda_scale: lam_scale,
            dev_val_cosine_acc: 0.0,
            dev_val_mean_true_cos: 0.0,
            dev_val_per_slot_acc: [0.0; K],
        };
        let mut slot_ok = [0usize; K];
        let mut total_ok = 0usize;
        let mut cos_sum = 0.0_f64;
        for (idx, vf) in val_feats.iter().enumerate() {
            let pred = cand.predict_slots_raw(vf);
            for s in 0..K {
                let true_v = val_labels[idx][s];
                let mut best_v = 0usize;
                let mut best_c = f64::NEG_INFINITY;
                for (v, emb) in target_embeds[s].iter().enumerate() {
                    let cs = cosine_f32(&pred[s], emb);
                    if v == true_v {
                        cos_sum += cs;
                    }
                    if cs > best_c {
                        best_c = cs;
                        best_v = v;
                    }
                }
                if best_v == true_v {
                    slot_ok[s] += 1;
                    total_ok += 1;
                }
            }
        }
        let n_val = val_feats.len() as f64;
        let acc = (total_ok as f64) / ((K as f64) * n_val);
        let mean_cos = cos_sum / ((K as f64) * n_val);
        let per_slot = std::array::from_fn(|s| (slot_ok[s] as f64) / n_val);
        let score = (acc, mean_cos);
        if score.0 > best_score.0 + 1e-9
            || ((score.0 - best_score.0).abs() <= 1e-9 && score.1 > best_score.1)
        {
            best_score = score;
            best_map = Some(MultiSlotRidgeMap {
                dev_val_cosine_acc: acc,
                dev_val_mean_true_cos: mean_cos,
                dev_val_per_slot_acc: per_slot,
                ..cand
            });
        }
    }
    best_map.ok_or_else(|| anyhow::anyhow!("fit_multi_slot_ridge failed to produce a model"))
}

// ---------------------------------------------------------------------------
// Wave Z11 Structurally Hard-Pinned (`alpha_res = 0.0`) Zero-Label Stage-B Params
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct ZeroLabelStageBParamsV3 {
    pub theta: Vec<f64>,
    pub emb_dim: usize,
    pub slot_dims: [usize; HOP2_SLOTS],
    pub rehearsal_passes: usize,
    /// When `true`, `alpha_res` is structurally hard-pinned to `0.0` at initialization,
    /// during every RGE-Adam perturbation & update step, AND inside `refine_sender_slots`.
    pub hard_pinned_alpha_res_zero: bool,
}

impl ZeroLabelStageBParamsV3 {
    pub fn init_warm_start(
        basis: &ZeroLabelStageBBasis,
        rehearsal_passes: usize,
        init_alpha_res: f64,
        hard_pinned_alpha_res_zero: bool,
    ) -> Self {
        let emb_dim = basis.u_emb.len();
        let slot_dims: [usize; HOP2_SLOTS] = std::array::from_fn(|a| basis.u_slot[a].len());
        let slot_diag_len: usize = slot_dims.iter().sum();
        let total_len =
            HOP2_SLOTS * 2 + slot_diag_len + HOP2_SLOTS * emb_dim + 4 * emb_dim + HOP2_SLOTS;
        let mut theta = vec![0.0_f64; total_len];
        let effective_alpha_res = if hard_pinned_alpha_res_zero {
            0.0_f64
        } else {
            init_alpha_res
        };
        for a in 0..HOP2_SLOTS {
            theta[a] = 1.0;
            theta[HOP2_SLOTS + a] = effective_alpha_res;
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
            hard_pinned_alpha_res_zero,
        }
    }

    pub fn enforce_hard_pin(&mut self) {
        if self.hard_pinned_alpha_res_zero {
            for a in 0..HOP2_SLOTS {
                self.theta[HOP2_SLOTS + a] = 0.0;
            }
        }
    }

    pub fn alpha_res_slots(&self) -> [f64; HOP2_SLOTS] {
        std::array::from_fn(|a| {
            if self.hard_pinned_alpha_res_zero {
                0.0
            } else {
                self.theta[HOP2_SLOTS + a]
            }
        })
    }

    pub fn max_abs_alpha_res(&self) -> f64 {
        self.alpha_res_slots()
            .iter()
            .map(|&v| v.abs())
            .fold(0.0_f64, f64::max)
    }

    fn offsets(&self) -> (usize, usize, usize, usize) {
        let slot_diag_off = HOP2_SLOTS * 2;
        let slot_diag_len: usize = self.slot_dims.iter().sum();
        let b_slot_off = slot_diag_off + slot_diag_len;
        let anchors_off = b_slot_off + HOP2_SLOTS * self.emb_dim;
        let reh_w_off = anchors_off + 4 * self.emb_dim;
        (slot_diag_off, b_slot_off, anchors_off, reh_w_off)
    }

    /// Wave Z11 structurally hard-pinned orthogonal noise projection:
    /// when `hard_pinned_alpha_res_zero == true`, `alpha_res` is identically `0.0_f32`
    /// so ZERO out-of-subspace orthogonal ridge noise can leak into odd-parity OOD tasks!
    pub fn refine_sender_slots(
        &self,
        stage_a_slots: &[Vec<f32>; HOP2_SLOTS],
        basis: &ZeroLabelStageBBasis,
    ) -> [Vec<f32>; HOP2_SLOTS] {
        let c = basis.hidden_size;
        let (slot_diag_off, b_slot_off, _, _) = self.offsets();
        let mut diag_cursor = slot_diag_off;
        std::array::from_fn(|slot| {
            let e_raw = &stage_a_slots[slot];
            let alpha_sig = self.theta[slot] as f32;
            let alpha_res = if self.hard_pinned_alpha_res_zero {
                0.0_f32
            } else {
                self.theta[HOP2_SLOTS + slot] as f32
            };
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
            if self.hard_pinned_alpha_res_zero {
                for j in 0..c {
                    out[j] = alpha_sig * proj_refined[j];
                }
            } else {
                for j in 0..c {
                    let orth = e_raw[j] - proj_orig[j];
                    out[j] = alpha_sig * proj_refined[j] + alpha_res * orth;
                }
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

    pub fn assemble_receiver_sequence(
        &self,
        decoded_flat: &[f32],
        basis: &ZeroLabelStageBBasis,
    ) -> Result<(Vec<f32>, usize)> {
        let c = basis.hidden_size;
        if decoded_flat.len() != HOP2_SLOTS * c {
            bail!(
                "decoded soft-thought shape mismatch: got {}, expected {}",
                decoded_flat.len(),
                HOP2_SLOTS * c
            );
        }
        let (_, _, anchors_off, reh_w_off) = self.offsets();
        let p_pre = self.build_anchor_vec(anchors_off, basis);
        let p_post = self.build_anchor_vec(anchors_off + self.emb_dim, basis);
        let p_reh_pre = self.build_anchor_vec(anchors_off + 2 * self.emb_dim, basis);
        let p_reh_post = self.build_anchor_vec(anchors_off + 3 * self.emb_dim, basis);

        let rows_per_pass = HOP2_SLOTS + 2;
        let total_rows = self.rehearsal_passes * rows_per_pass;
        let mut seq = Vec::with_capacity(total_rows * c);
        for pass in 0..self.rehearsal_passes {
            if pass == 0 {
                seq.extend_from_slice(&p_pre);
            } else {
                seq.extend_from_slice(&p_reh_pre);
            }
            for slot in 0..HOP2_SLOTS {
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

    pub fn state_digest(&self, label: &str) -> String {
        let mut buf = Vec::with_capacity(label.len() + self.theta.len() * 8 + 24);
        buf.extend_from_slice(label.as_bytes());
        buf.push(if self.hard_pinned_alpha_res_zero { 1 } else { 0 });
        buf.extend_from_slice(&(self.rehearsal_passes as u64).to_le_bytes());
        for &v in &self.theta {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        sha256_bytes(&buf)
    }
}

fn assemble_hop1_receiver_b_sequence(
    decoded_flat: &[f32],
    anchor_base: &[f32],
    rehearsal_passes: usize,
) -> Result<(Vec<f32>, usize)> {
    let c = anchor_base.len();
    if decoded_flat.len() != HOP1_SLOTS * c {
        bail!(
            "Hop-1 decoded shape mismatch: got {}, expected {}",
            decoded_flat.len(),
            HOP1_SLOTS * c
        );
    }
    let rows_per_pass = HOP1_SLOTS + 2;
    let total_rows = rehearsal_passes * rows_per_pass;
    let mut seq = Vec::with_capacity(total_rows * c);
    for _ in 0..rehearsal_passes {
        seq.extend_from_slice(anchor_base);
        for slot in 0..HOP1_SLOTS {
            seq.extend_from_slice(&decoded_flat[slot * c..(slot + 1) * c]);
        }
        seq.extend_from_slice(anchor_base);
    }
    Ok((seq, total_rows))
}

// ---------------------------------------------------------------------------
// Engine Trait (`LatentSleepLockboxV3Engine`) + Clean 24L / 26L Receiver Separation
// ---------------------------------------------------------------------------

pub trait LatentSleepLockboxV3Engine {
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

    // Frozen 24L Agents A & B (NEVER mutated by receiver C sleep consolidation!)
    fn agent_a_extract_feature(&mut self, dossier_a: &str) -> Result<(Vec<f32>, f64)>;
    fn agent_a_generate_text_zeroshot(
        &mut self,
        dossier_a: &str,
        max_tokens: usize,
    ) -> Result<(String, usize, f64)>;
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
    fn agent_b_fuse_text_zeroshot(
        &mut self,
        dossier_b: &str,
        msg_from_a: &str,
        max_tokens: usize,
    ) -> Result<(String, usize, f64)>;
    fn agent_b_fuse_text_fewshot(
        &mut self,
        dossier_b: &str,
        msg_from_a: &str,
        max_tokens: usize,
    ) -> Result<(String, usize, f64)>;

    // Frozen 24L Receiver C (Arms 1–6 + Stage B)
    fn agent_c_frozen_eval_dev_prefix_logits(
        &mut self,
        task: &DevMultiHopTask,
        message: ReceiverMessage<'_>,
        candidate_token_ids: &[[u32; NUM_RSI_VALUES]; NUM_RSI_PARAMS],
    ) -> Result<PrefixEvalLogits>;
    fn agent_c_frozen_synthesize_blind_dsl(
        &mut self,
        task: &BlindMultiHopTask,
        message: ReceiverMessage<'_>,
        max_new_tokens: usize,
    ) -> Result<DslSynthOutput>;

    // Wave E3 Precedence-Aware Egglog `M = 3` Sleep Consolidation (`24L -> 26L`, 0.0 birth drift, 12/12 ret)
    #[allow(clippy::too_many_arguments)]
    fn grow_and_sleep_consolidate_receiver_26l(
        &mut self,
        dev_train_trajs: &[LatentSleepTrajectory],
        dev_val_trajs: &[LatentSleepTrajectory],
        cand_toks: &[[u32; NUM_RSI_VALUES]; NUM_RSI_PARAMS],
        dev_ret: &[RetentionProbe],
        eval_ret: &[RetentionProbe],
        expert_hidden_dim: usize,
        seed: u64,
    ) -> Result<ReceiverGrowthAndSleepReport>;

    // Sleep-Consolidated 26L Receiver C (Arms 7–9)
    fn agent_c_sleep26l_synthesize_blind_dsl(
        &mut self,
        task: &BlindMultiHopTask,
        message: ReceiverMessage<'_>,
        max_new_tokens: usize,
    ) -> Result<DslSynthOutput>;
}

fn resolve_candidate_tokens<E: LatentSleepLockboxV3Engine + ?Sized>(
    engine: &E,
) -> Result<[[u32; NUM_RSI_VALUES]; NUM_RSI_PARAMS]> {
    let mut out = [[0u32; NUM_RSI_VALUES]; NUM_RSI_PARAMS];
    for p in 0..NUM_RSI_PARAMS {
        for v in 0..NUM_RSI_VALUES {
            let s = format!(" {}", RSI_PARAM_VALUES[p][v]);
            let toks = engine.tokenize(&s);
            if toks.len() != 1 {
                bail!(
                    "expected single native token for `{s}`, got {} tokens: {:?}",
                    toks.len(),
                    toks
                );
            }
            out[p][v] = toks[0];
        }
    }
    Ok(out)
}

fn extract_dsl_fn_source(param_names: &[String], raw_body: &str) -> String {
    let mut body = raw_body.to_string();
    if let Some(pos) = body.find("```") {
        body.truncate(pos);
    }
    if let Some(pos) = body.find("\nUser:") {
        body.truncate(pos);
    }
    if let Some(pos) = body.find("\nExample") {
        body.truncate(pos);
    }
    let mut depth: i32 = 1;
    let mut end_idx = body.len();
    for (idx, ch) in body.char_indices() {
        if ch == '{' {
            depth += 1;
        } else if ch == '}' {
            depth -= 1;
            if depth <= 0 {
                end_idx = idx;
                break;
            }
        }
    }
    body.truncate(end_idx);
    let trimmed = body.trim_end();
    format!("fn solve({}) {{\n    {trimmed}\n}}", param_names.join(", "))
}

// ---------------------------------------------------------------------------
// Live CUDA Engine (`sender_24l` Frozen 24L + `receiver_solver` Grown 26L)
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
struct CapturedTokenSample {
    x_in: Vec<f32>,
    norm_top: Vec<f32>,
    h_post: Vec<f32>,
    logits: Vec<f32>,
    target_tok: u32,
}

#[cfg(feature = "cuda")]
struct CapturedSlotSample {
    h_post: Vec<f32>,
    cand_toks: [u32; NUM_RSI_VALUES],
    cand_logits: [f32; NUM_RSI_VALUES],
    true_val_idx: usize,
}

#[cfg(feature = "cuda")]
struct InactiveLogitCache {
    max_base: f64,
    sum_exp_inactive: f64,
}

#[cfg(feature = "cuda")]
fn precompute_inactive_logit_cache(
    samples: &[CapturedTokenSample],
    active_set: &BTreeSet<u32>,
) -> Vec<InactiveLogitCache> {
    samples
        .iter()
        .map(|s| {
            let max_base = s
                .logits
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max) as f64;
            let mut sum_exp_inactive = 0.0_f64;
            for (tok_idx, &l) in s.logits.iter().enumerate() {
                if !active_set.contains(&(tok_idx as u32)) {
                    sum_exp_inactive += ((l as f64) - max_base).exp();
                }
            }
            InactiveLogitCache {
                max_base,
                sum_exp_inactive,
            }
        })
        .collect()
}

/// Exact BF16-rounded NLL evaluation when ONLY `active_toks` rows of `lm_head` change!
/// Zero approximation: computes exact `bf16(orig + eta * d) - orig` inner product with cached
/// frozen-layer `h_post` and combines with exact `sum_exp_inactive`.
#[cfg(feature = "cuda")]
fn eval_exact_bf16_lm_head_nll(
    samples: &[CapturedTokenSample],
    inactive_cache: &[InactiveLogitCache],
    active_toks: &[u32],
    active_idx_by_tok: &BTreeMap<u32, usize>,
    delta_bf16_rows: &[Vec<f32>],
) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let c = delta_bf16_rows.first().map(|r| r.len()).unwrap_or(0);
    let mut nll_sum = 0.0_f64;
    let mut new_active_logits = vec![0.0_f64; active_toks.len()];

    for (s, ic) in samples.iter().zip(inactive_cache.iter()) {
        let mut m = ic.max_base;
        for (vi, (&tok, d_row)) in active_toks.iter().zip(delta_bf16_rows.iter()).enumerate() {
            let mut dot = 0.0_f64;
            for j in 0..c {
                dot += (d_row[j] as f64) * (s.h_post[j] as f64);
            }
            let nl = (s.logits[tok as usize] as f64) + dot;
            new_active_logits[vi] = nl;
            if nl > m {
                m = nl;
            }
        }
        let mut sum_exp = ic.sum_exp_inactive * (ic.max_base - m).exp();
        for &nl in &new_active_logits {
            sum_exp += (nl - m).exp();
        }
        let log_z = m + sum_exp.ln();
        let target_l = if let Some(&vi) = active_idx_by_tok.get(&s.target_tok) {
            new_active_logits[vi]
        } else {
            s.logits[s.target_tok as usize] as f64
        };
        nll_sum += log_z - target_l;
    }
    nll_sum / (samples.len() as f64)
}

#[cfg(feature = "cuda")]
fn eval_exact_bf16_lm_head_slot_acc(
    slot_samples: &[CapturedSlotSample],
    active_idx_by_tok: &BTreeMap<u32, usize>,
    delta_bf16_rows: &[Vec<f32>],
) -> f64 {
    if slot_samples.is_empty() {
        return 0.0;
    }
    let c = delta_bf16_rows.first().map(|r| r.len()).unwrap_or(0);
    let mut correct = 0usize;
    for s in slot_samples {
        let mut scores = s.cand_logits;
        for v in 0..NUM_RSI_VALUES {
            if let Some(&vi) = active_idx_by_tok.get(&s.cand_toks[v]) {
                let d_row = &delta_bf16_rows[vi];
                let mut dot = 0.0_f64;
                for j in 0..c {
                    dot += (d_row[j] as f64) * (s.h_post[j] as f64);
                }
                scores[v] = ((scores[v] as f64) + dot) as f32;
            }
        }
        if argmax_slice(&scores) == s.true_val_idx {
            correct += 1;
        }
    }
    (correct as f64) / (slot_samples.len() as f64)
}

#[cfg(feature = "cuda")]
fn apply_bf16_delta_to_cached_samples(
    samples: &mut [CapturedTokenSample],
    active_toks: &[u32],
    delta_bf16_rows: &[Vec<f32>],
) {
    let c = delta_bf16_rows.first().map(|r| r.len()).unwrap_or(0);
    for s in samples.iter_mut() {
        for (&tok, d_row) in active_toks.iter().zip(delta_bf16_rows.iter()) {
            let mut dot = 0.0_f64;
            for j in 0..c {
                dot += (d_row[j] as f64) * (s.h_post[j] as f64);
            }
            s.logits[tok as usize] = ((s.logits[tok as usize] as f64) + dot) as f32;
        }
    }
}

#[cfg(feature = "cuda")]
fn apply_bf16_delta_to_cached_slots(
    slot_samples: &mut [CapturedSlotSample],
    active_idx_by_tok: &BTreeMap<u32, usize>,
    delta_bf16_rows: &[Vec<f32>],
) {
    let c = delta_bf16_rows.first().map(|r| r.len()).unwrap_or(0);
    for s in slot_samples.iter_mut() {
        for v in 0..NUM_RSI_VALUES {
            if let Some(&vi) = active_idx_by_tok.get(&s.cand_toks[v]) {
                let d_row = &delta_bf16_rows[vi];
                let mut dot = 0.0_f64;
                for j in 0..c {
                    dot += (d_row[j] as f64) * (s.h_post[j] as f64);
                }
                s.cand_logits[v] = ((s.cand_logits[v] as f64) + dot) as f32;
            }
        }
    }
}

#[cfg(feature = "cuda")]
pub struct LiveRwkv7SleepLockboxV3Engine {
    // Frozen 24L model for Agents A & B and frozen 24L Arms 1–6
    sender_24l: ResidentRwkv7G1jModel,
    tokenizer: RwkvTokenizer,
    device_name: String,
    model_label: String,
    agent_a_prefix_host: swarm_cuda::Rwkv7G1jState,
    agent_a_prefix_gpu: GpuRwkv7G1jBatchState,
    agent_a_fewshot_prefix_gpu: GpuRwkv7G1jBatchState,
    agent_b_prefix_gpu: GpuRwkv7G1jBatchState,
    agent_b_fewshot_prefix_gpu: GpuRwkv7G1jBatchState,
    agent_c_24l_prefix_gpu: GpuRwkv7G1jBatchState,
    stream_24l_gpu: GpuRwkv7G1jBatchState,
    query_24l_gpu: GpuRwkv7G1jBatchState,

    // Dedicated Receiver C solver (loaded at 24L, grown to 26L + Egglog M=3 sleep consolidated!)
    receiver_solver: Rwkv7GpuSolver,
    agent_c_26l_prefix_gpu: Option<GpuRwkv7G1jBatchState>,
    stream_26l_gpu: Option<GpuRwkv7G1jBatchState>,

    // Fixed neutral cues (0 schema labels)
    agent_c_prefix_toks: Vec<u32>,
    relay_header_b_toks: Vec<u32>,
    fusion_cue_1_toks: Vec<u32>,
    fusion_cue_2_toks: Vec<u32>,
    mean_embed_norm_cached: f32,
}

#[cfg(feature = "cuda")]
impl LiveRwkv7SleepLockboxV3Engine {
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
        let mut sender_24l =
            ResidentRwkv7G1jModel::load_safetensors_dir(&engine, rwkv7_dir, max_layers, None, 16.0)
                .map_err(|e| anyhow::anyhow!("load frozen 24L RWKV7-G1j-1.5B weights: {e}"))?;
        sender_24l
            .load_lm_head(rwkv7_dir)
            .map_err(|e| anyhow::anyhow!("load frozen 24L lm_head: {e}"))?;
        let mean_embed_norm_cached = sender_24l
            .mean_embedding_norm(2048)
            .map_err(|e| anyhow::anyhow!("mean_embedding_norm: {e}"))?;

        let receiver_solver =
            Rwkv7GpuSolver::load(rwkv7_dir, max_layers, require_cuda, 128, None)?;

        let a_toks = tokenizer.encode(AGENT_A_SYSTEM_PREFIX);
        let a_fs_toks = tokenizer.encode(AGENT_A_FEWSHOT_PREFIX);
        let b_toks = tokenizer.encode(AGENT_B_SYSTEM_PREFIX);
        let b_fs_toks = tokenizer.encode(AGENT_B_FEWSHOT_PREFIX);
        let agent_c_prefix_toks = tokenizer.encode(AGENT_C_RECEIVER_PREFIX);

        let mut agent_a_prefix_host = sender_24l.zero_state();
        sender_24l
            .ingest_tokens(&mut agent_a_prefix_host, &a_toks)
            .map_err(|e| anyhow::anyhow!("ingest agent_a prefix host: {e}"))?;

        let mut agent_a_prefix_gpu = sender_24l
            .alloc_gpu_batch_state(1)
            .map_err(|e| anyhow::anyhow!("alloc agent_a_prefix_gpu: {e}"))?;
        let mut agent_a_fewshot_prefix_gpu = sender_24l
            .alloc_gpu_batch_state(1)
            .map_err(|e| anyhow::anyhow!("alloc agent_a_fewshot_prefix_gpu: {e}"))?;
        let mut agent_b_prefix_gpu = sender_24l
            .alloc_gpu_batch_state(1)
            .map_err(|e| anyhow::anyhow!("alloc agent_b_prefix_gpu: {e}"))?;
        let mut agent_b_fewshot_prefix_gpu = sender_24l
            .alloc_gpu_batch_state(1)
            .map_err(|e| anyhow::anyhow!("alloc agent_b_fewshot_prefix_gpu: {e}"))?;
        let mut agent_c_24l_prefix_gpu = sender_24l
            .alloc_gpu_batch_state(1)
            .map_err(|e| anyhow::anyhow!("alloc agent_c_24l_prefix_gpu: {e}"))?;
        let stream_24l_gpu = sender_24l
            .alloc_gpu_batch_state(1)
            .map_err(|e| anyhow::anyhow!("alloc stream_24l_gpu: {e}"))?;
        let query_24l_gpu = sender_24l
            .alloc_gpu_batch_state(1)
            .map_err(|e| anyhow::anyhow!("alloc query_24l_gpu: {e}"))?;

        sender_24l
            .ingest_tokens_gpu_slot(&mut agent_a_prefix_gpu, 0, &a_toks)
            .map_err(|e| anyhow::anyhow!("prefill agent_a_prefix_gpu: {e}"))?;
        sender_24l
            .ingest_tokens_gpu_slot(&mut agent_a_fewshot_prefix_gpu, 0, &a_fs_toks)
            .map_err(|e| anyhow::anyhow!("prefill agent_a_fewshot_prefix_gpu: {e}"))?;
        sender_24l
            .ingest_tokens_gpu_slot(&mut agent_b_prefix_gpu, 0, &b_toks)
            .map_err(|e| anyhow::anyhow!("prefill agent_b_prefix_gpu: {e}"))?;
        sender_24l
            .ingest_tokens_gpu_slot(&mut agent_b_fewshot_prefix_gpu, 0, &b_fs_toks)
            .map_err(|e| anyhow::anyhow!("prefill agent_b_fewshot_prefix_gpu: {e}"))?;
        sender_24l
            .ingest_tokens_gpu_slot(&mut agent_c_24l_prefix_gpu, 0, &agent_c_prefix_toks)
            .map_err(|e| anyhow::anyhow!("prefill agent_c_24l_prefix_gpu: {e}"))?;

        let relay_header_b_toks = tokenizer.encode("\nIncoming relay from Agent A:");
        let fusion_cue_1_toks = tokenizer.encode("\nConfirmed active relay:");
        let fusion_cue_2_toks = tokenizer.encode(" ready.");

        Ok(Self {
            sender_24l,
            tokenizer,
            device_name,
            model_label,
            agent_a_prefix_host,
            agent_a_prefix_gpu,
            agent_a_fewshot_prefix_gpu,
            agent_b_prefix_gpu,
            agent_b_fewshot_prefix_gpu,
            agent_c_24l_prefix_gpu,
            stream_24l_gpu,
            query_24l_gpu,
            receiver_solver,
            agent_c_26l_prefix_gpu: None,
            stream_26l_gpu: None,
            agent_c_prefix_toks,
            relay_header_b_toks,
            fusion_cue_1_toks,
            fusion_cue_2_toks,
            mean_embed_norm_cached,
        })
    }

    fn greedy_decode_from_query_24l(
        &mut self,
        prompt_toks: &[u32],
        max_tokens: usize,
        stop_on_newline: bool,
        require_nonws_before_stop: bool,
    ) -> Result<(String, usize, usize)> {
        let mut logits = self
            .sender_24l
            .prefill_gpu_state_slot(&mut self.query_24l_gpu, 0, prompt_toks)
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
                    .sender_24l
                    .forward_last_logits_gpu_step(&mut self.query_24l_gpu, best_id)
                    .map_err(|e| anyhow::anyhow!("forward_last_logits_gpu_step: {e}"))?;
                gpu_calls += 1;
            }
        }
        Ok((acc, gen_ids.len(), gpu_calls))
    }

    fn ingest_message_into_batch(
        model: &mut ResidentRwkv7G1jModel,
        tokenizer: &RwkvTokenizer,
        stream: &mut GpuRwkv7G1jBatchState,
        header: &str,
        message: ReceiverMessage<'_>,
    ) -> Result<usize> {
        match message {
            ReceiverMessage::None => {
                let text = format!("{header} none.\n");
                let toks = tokenizer.encode(&text);
                model
                    .ingest_tokens_gpu_slot(stream, 0, &toks)
                    .map_err(|e| anyhow::anyhow!("ingest none header: {e}"))?;
                Ok(1)
            }
            ReceiverMessage::Text(msg) => {
                let trimmed = msg.trim();
                let text = format!("{header} {trimmed}\n");
                let toks = tokenizer.encode(&text);
                model
                    .ingest_tokens_gpu_slot(stream, 0, &toks)
                    .map_err(|e| anyhow::anyhow!("ingest text msg: {e}"))?;
                Ok(1)
            }
            ReceiverMessage::SoftEmbeddings {
                embeds_f32,
                seq_len,
            } => {
                let pre_toks = tokenizer.encode(header);
                model
                    .ingest_tokens_gpu_slot(stream, 0, &pre_toks)
                    .map_err(|e| anyhow::anyhow!("ingest soft header: {e}"))?;
                model
                    .ingest_soft_embeddings_gpu_slot(stream, 0, embeds_f32, seq_len)
                    .map_err(|e| anyhow::anyhow!("ingest_soft_embeddings_gpu_slot: {e}"))?;
                let post_toks = tokenizer.encode("\n");
                if !post_toks.is_empty() {
                    model
                        .ingest_tokens_gpu_slot(stream, 0, &post_toks)
                        .map_err(|e| anyhow::anyhow!("ingest post-soft newline: {e}"))?;
                }
                Ok(2)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn synthesize_blind_dsl_on_model(
        model: &mut ResidentRwkv7G1jModel,
        tokenizer: &RwkvTokenizer,
        prefix_gpu: &GpuRwkv7G1jBatchState,
        stream_gpu: &mut GpuRwkv7G1jBatchState,
        task: &BlindMultiHopTask,
        message: ReceiverMessage<'_>,
        max_new_tokens: usize,
    ) -> Result<DslSynthOutput> {
        let mut gpu_calls = 0usize;
        model
            .copy_gpu_batch_slot(prefix_gpu, 0, stream_gpu, 0)
            .map_err(|e| anyhow::anyhow!("copy agent_c_prefix_gpu synth: {e}"))?;

        let t_ingest = Instant::now();
        gpu_calls += Self::ingest_message_into_batch(
            model,
            tokenizer,
            stream_gpu,
            &task.receiver_header_c,
            message,
        )?;
        let ingest_ms = t_ingest.elapsed().as_secs_f64() * 1000.0;

        let t_decode = Instant::now();
        let suffix = format!("{}{}", task.task_rule_c, task.code_gen_prefix_c);
        let suffix_toks = tokenizer.encode(&suffix);
        let mut logits = model
            .prefill_gpu_state_slot(stream_gpu, 0, &suffix_toks)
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
            let bytes = tokenizer.decode_bytes(&[best_id]).unwrap_or_default();
            let piece = String::from_utf8_lossy(&bytes);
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
                logits = model
                    .forward_last_logits_gpu_step(stream_gpu, best_id)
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

    fn refresh_26l_prefix(&mut self) -> Result<()> {
        let mut prefix_26l = self
            .receiver_solver
            .model()
            .alloc_gpu_batch_state(1)
            .map_err(|e| anyhow::anyhow!("alloc agent_c_26l_prefix_gpu: {e}"))?;
        self.receiver_solver
            .model_mut()
            .ingest_tokens_gpu_slot(&mut prefix_26l, 0, &self.agent_c_prefix_toks)
            .map_err(|e| anyhow::anyhow!("prefill agent_c_26l_prefix_gpu: {e}"))?;
        self.agent_c_26l_prefix_gpu = Some(prefix_26l);
        if self.stream_26l_gpu.is_none() {
            let st = self
                .receiver_solver
                .model()
                .alloc_gpu_batch_state(1)
                .map_err(|e| anyhow::anyhow!("alloc stream_26l_gpu: {e}"))?;
            self.stream_26l_gpu = Some(st);
        }
        Ok(())
    }

    fn eval_dev_ret_pass_count(&mut self, dev_ret: &[RetentionProbe]) -> Result<usize> {
        let mut ret_pass = 0usize;
        for r in dev_ret {
            let out = self.receiver_solver.solve(&r.prompt)?;
            if out.parsed_answer == Some(r.expected_answer) {
                ret_pass += 1;
            }
        }
        Ok(ret_pass)
    }

    fn evaluate_retention_probes_on_receiver(
        &mut self,
        probes: &[RetentionProbe],
        base_pass_vec: Option<&[bool]>,
    ) -> Result<RetentionEvalSummary> {
        let t0 = Instant::now();
        let mut pass_vec = Vec::with_capacity(probes.len());
        let mut nll_sum = 0.0_f64;
        let mut nll_toks = 0usize;
        for p in probes {
            let chat = retention_chat_prompt(&p.prompt);
            let (ns, nt) = self
                .receiver_solver
                .teacher_forced_nll(&chat, &p.reference_completion)?;
            nll_sum += ns;
            nll_toks += nt;
            let out = self.receiver_solver.solve(&p.prompt)?;
            pass_vec.push(out.parsed_answer == Some(p.expected_answer));
        }
        let passed = pass_vec.iter().filter(|&&b| b).count();
        let regressions_vs_base = match base_pass_vec {
            Some(base) => base
                .iter()
                .zip(pass_vec.iter())
                .filter(|&(&b, &c)| b && !c)
                .count(),
            None => 0,
        };
        Ok(RetentionEvalSummary {
            passed,
            total: probes.len(),
            pass_rate: (passed as f64) / (probes.len().max(1) as f64),
            mean_nll: nll_sum / (nll_toks.max(1) as f64),
            regressions_vs_base,
            pass_vec,
            wall_secs: t0.elapsed().as_secs_f64(),
        })
    }

    fn capture_latent_dev_token_samples(
        &mut self,
        trajs: &[LatentSleepTrajectory],
    ) -> Result<Vec<CapturedTokenSample>> {
        let prefix_26l = self
            .agent_c_26l_prefix_gpu
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("agent_c_26l_prefix_gpu not initialized"))?;
        let c = self.receiver_solver.model().config.hidden_size;
        let eps = self.receiver_solver.model().config.norm_eps;
        let ones = vec![1.0_f32; c];
        let zeros = vec![0.0_f32; c];
        let mut bs = self
            .receiver_solver
            .model()
            .alloc_gpu_batch_state(1)
            .map_err(|e| anyhow::anyhow!("alloc sleep capture batch state: {e}"))?;
        let mut out = Vec::new();
        for traj in trajs {
            let target_ids = self.tokenizer.encode(&traj.target_body);
            if target_ids.is_empty() {
                continue;
            }
            self.receiver_solver
                .model_mut()
                .copy_gpu_batch_slot(prefix_26l, 0, &mut bs, 0)
                .map_err(|e| anyhow::anyhow!("copy 26l prefix for capture: {e}"))?;
            Self::ingest_message_into_batch(
                self.receiver_solver.model_mut(),
                &self.tokenizer,
                &mut bs,
                &traj.receiver_header_c,
                ReceiverMessage::SoftEmbeddings {
                    embeds_f32: &traj.latent_seq,
                    seq_len: traj.latent_seq_len,
                },
            )?;
            let suffix = format!("{}{}", traj.task_rule_c, traj.code_gen_prefix_c);
            let suffix_toks = self.tokenizer.encode(&suffix);
            let mut logits = self
                .receiver_solver
                .model_mut()
                .prefill_gpu_state_slot(&mut bs, 0, &suffix_toks)
                .map_err(|e| anyhow::anyhow!("prefill latent DEV capture: {e}"))?;

            for (idx, &tok) in target_ids.iter().enumerate() {
                let (x_in, h_post) = self
                    .receiver_solver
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
                    logits = self
                        .receiver_solver
                        .model_mut()
                        .forward_last_logits_gpu_step(&mut bs, tok)
                        .map_err(|e| anyhow::anyhow!("decode latent DEV capture: {e}"))?;
                } else {
                    logits = Vec::new();
                }
            }
        }
        Ok(out)
    }

    fn capture_latent_dev_slot_samples(
        &mut self,
        trajs: &[LatentSleepTrajectory],
        cand_toks: &[[u32; NUM_RSI_VALUES]; NUM_RSI_PARAMS],
    ) -> Result<Vec<CapturedSlotSample>> {
        let prefix_26l = self
            .agent_c_26l_prefix_gpu
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("agent_c_26l_prefix_gpu not initialized"))?;
        let mut bs = self
            .receiver_solver
            .model()
            .alloc_gpu_batch_state(1)
            .map_err(|e| anyhow::anyhow!("alloc slot capture bs: {e}"))?;
        let mut out = Vec::with_capacity(trajs.len() * NUM_RSI_PARAMS);
        for traj in trajs {
            self.receiver_solver
                .model_mut()
                .copy_gpu_batch_slot(prefix_26l, 0, &mut bs, 0)
                .map_err(|e| anyhow::anyhow!("copy 26l prefix slot capture: {e}"))?;
            Self::ingest_message_into_batch(
                self.receiver_solver.model_mut(),
                &self.tokenizer,
                &mut bs,
                &traj.receiver_header_c,
                ReceiverMessage::SoftEmbeddings {
                    embeds_f32: &traj.latent_seq,
                    seq_len: traj.latent_seq_len,
                },
            )?;
            let segs = [
                format!("{}{}rate =", traj.task_rule_c, traj.code_gen_prefix_c),
                format!(" {}\n    fee =", traj.param_values[0]),
                format!(" {}\n    cap =", traj.param_values[1]),
                format!(" {}\n    div =", traj.param_values[2]),
            ];
            for p in 0..NUM_RSI_PARAMS {
                let toks = self.tokenizer.encode(&segs[p]);
                let lg = self
                    .receiver_solver
                    .model_mut()
                    .prefill_gpu_state_slot(&mut bs, 0, &toks)
                    .map_err(|e| anyhow::anyhow!("prefill slot capture {p}: {e}"))?;
                let (_, h_post) = self
                    .receiver_solver
                    .model()
                    .last_step_hidden_snapshot()
                    .map_err(|e| anyhow::anyhow!("slot hidden snapshot {p}: {e}"))?;
                let mut scores = [0.0_f32; NUM_RSI_VALUES];
                for v in 0..NUM_RSI_VALUES {
                    scores[v] = *lg.get(cand_toks[p][v] as usize).unwrap_or(&f32::NEG_INFINITY);
                }
                out.push(CapturedSlotSample {
                    h_post,
                    cand_toks: cand_toks[p],
                    cand_logits: scores,
                    true_val_idx: traj.param_indices[p],
                });
            }
        }
        Ok(out)
    }

    fn capture_text_ret_token_samples(
        &mut self,
        dev_ret: &[RetentionProbe],
    ) -> Result<Vec<CapturedTokenSample>> {
        let c = self.receiver_solver.model().config.hidden_size;
        let eps = self.receiver_solver.model().config.norm_eps;
        let ones = vec![1.0_f32; c];
        let zeros = vec![0.0_f32; c];
        let mut out = Vec::new();
        for r in dev_ret {
            let prompt = retention_chat_prompt(&r.prompt);
            let prompt_ids = self.tokenizer.encode(&prompt);
            let target_ids = self.tokenizer.encode(&r.reference_completion);
            if prompt_ids.is_empty() || target_ids.is_empty() {
                continue;
            }
            let mut bs = self
                .receiver_solver
                .model()
                .alloc_gpu_batch_state(1)
                .map_err(|e| anyhow::anyhow!("alloc ret capture bs: {e}"))?;
            let mut logits = self
                .receiver_solver
                .model_mut()
                .prefill_gpu_state_slot(&mut bs, 0, &prompt_ids)
                .map_err(|e| anyhow::anyhow!("prefill ret capture: {e}"))?;
            for (idx, &tok) in target_ids.iter().enumerate() {
                let (x_in, h_post) = self
                    .receiver_solver
                    .model()
                    .last_step_hidden_snapshot()
                    .map_err(|e| anyhow::anyhow!("ret hidden snapshot: {e}"))?;
                let mut norm_top = vec![0.0_f32; c];
                layernorm_1d_cpu(&x_in, Some(&ones), Some(&zeros), &mut norm_top, 1, c, eps)
                    .map_err(|e| anyhow::anyhow!("layernorm_1d_cpu ret: {e}"))?;
                out.push(CapturedTokenSample {
                    x_in,
                    norm_top,
                    h_post,
                    logits,
                    target_tok: tok,
                });
                if idx + 1 < target_ids.len() {
                    logits = self
                        .receiver_solver
                        .model_mut()
                        .forward_last_logits_gpu_step(&mut bs, tok)
                        .map_err(|e| anyhow::anyhow!("decode ret capture: {e}"))?;
                } else {
                    logits = Vec::new();
                }
            }
        }
        Ok(out)
    }

    fn eval_latent_dev_val_and_ret(
        &mut self,
        dev_val_trajs: &[LatentSleepTrajectory],
        cand_toks: &[[u32; NUM_RSI_VALUES]; NUM_RSI_PARAMS],
        dev_ret: &[RetentionProbe],
        check_ret_accuracy: bool,
    ) -> Result<(f64, f64, f64, usize)> {
        let prefix_26l = self
            .agent_c_26l_prefix_gpu
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("agent_c_26l_prefix_gpu not initialized"))?;
        let mut bs = self
            .receiver_solver
            .model()
            .alloc_gpu_batch_state(1)
            .map_err(|e| anyhow::anyhow!("alloc dev_val bs: {e}"))?;
        let mut bs_after_msg = self
            .receiver_solver
            .model()
            .alloc_gpu_batch_state(1)
            .map_err(|e| anyhow::anyhow!("alloc dev_val bs_after_msg: {e}"))?;

        let mut dsl_nll_sum = 0.0_f64;
        let mut dsl_toks = 0usize;
        let mut slot_correct = 0usize;
        let mut slot_total = 0usize;

        for traj in dev_val_trajs {
            // Ingest prefix + latent sequence ONCE per trajectory and reuse snapshot for both NLL & slots!
            self.receiver_solver
                .model_mut()
                .copy_gpu_batch_slot(prefix_26l, 0, &mut bs_after_msg, 0)
                .map_err(|e| anyhow::anyhow!("copy 26l prefix dev_val: {e}"))?;
            Self::ingest_message_into_batch(
                self.receiver_solver.model_mut(),
                &self.tokenizer,
                &mut bs_after_msg,
                &traj.receiver_header_c,
                ReceiverMessage::SoftEmbeddings {
                    embeds_f32: &traj.latent_seq,
                    seq_len: traj.latent_seq_len,
                },
            )?;

            // 1. Full latent-conditioned natural DSL teacher-forced NLL
            self.receiver_solver
                .model_mut()
                .copy_gpu_batch_slot(&bs_after_msg, 0, &mut bs, 0)
                .map_err(|e| anyhow::anyhow!("copy bs_after_msg nll: {e}"))?;
            let target_ids = self.tokenizer.encode(&traj.target_body);
            let suffix = format!("{}{}", traj.task_rule_c, traj.code_gen_prefix_c);
            let suffix_toks = self.tokenizer.encode(&suffix);
            let mut logits = self
                .receiver_solver
                .model_mut()
                .prefill_gpu_state_slot(&mut bs, 0, &suffix_toks)
                .map_err(|e| anyhow::anyhow!("prefill latent dev_val: {e}"))?;
            for (idx, &tok) in target_ids.iter().enumerate() {
                let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                let sum_exp: f64 = logits.iter().map(|&v| ((v as f64) - max_l).exp()).sum();
                let log_z = max_l + sum_exp.ln();
                let tl = logits[tok as usize] as f64;
                dsl_nll_sum += log_z - tl;
                dsl_toks += 1;
                if idx + 1 < target_ids.len() {
                    logits = self
                        .receiver_solver
                        .model_mut()
                        .forward_last_logits_gpu_step(&mut bs, tok)
                        .map_err(|e| anyhow::anyhow!("step latent dev_val: {e}"))?;
                }
            }

            // 2. Latent-conditioned 4-parameter readout accuracy on DEV-val (reuses bs_after_msg!)
            self.receiver_solver
                .model_mut()
                .copy_gpu_batch_slot(&bs_after_msg, 0, &mut bs, 0)
                .map_err(|e| anyhow::anyhow!("copy bs_after_msg slot: {e}"))?;
            let segs = [
                format!("{}{}rate =", traj.task_rule_c, traj.code_gen_prefix_c),
                format!(" {}\n    fee =", traj.param_values[0]),
                format!(" {}\n    cap =", traj.param_values[1]),
                format!(" {}\n    div =", traj.param_values[2]),
            ];
            for p in 0..NUM_RSI_PARAMS {
                let toks = self.tokenizer.encode(&segs[p]);
                let lg = self
                    .receiver_solver
                    .model_mut()
                    .prefill_gpu_state_slot(&mut bs, 0, &toks)
                    .map_err(|e| anyhow::anyhow!("prefill slot {p}: {e}"))?;
                let mut scores = [0.0_f32; NUM_RSI_VALUES];
                for v in 0..NUM_RSI_VALUES {
                    scores[v] = *lg.get(cand_toks[p][v] as usize).unwrap_or(&f32::NEG_INFINITY);
                }
                if argmax_slice(&scores) == traj.param_indices[p] {
                    slot_correct += 1;
                }
                slot_total += 1;
            }
        }

        let mut ret_sum = 0.0_f64;
        let mut ret_toks = 0usize;
        let mut ret_pass = 0usize;
        for r in dev_ret {
            let p = retention_chat_prompt(&r.prompt);
            let (ns, nt) = self
                .receiver_solver
                .teacher_forced_nll(&p, &r.reference_completion)?;
            ret_sum += ns;
            ret_toks += nt;
            if check_ret_accuracy {
                let out = self.receiver_solver.solve(&r.prompt)?;
                if out.parsed_answer == Some(r.expected_answer) {
                    ret_pass += 1;
                }
            }
        }
        Ok((
            dsl_nll_sum / (dsl_toks.max(1) as f64),
            (slot_correct as f64) / (slot_total.max(1) as f64),
            ret_sum / (ret_toks.max(1) as f64),
            ret_pass,
        ))
    }
}

#[cfg(feature = "cuda")]
impl LatentSleepLockboxV3Engine for LiveRwkv7SleepLockboxV3Engine {
    fn backend_name(&self) -> &str {
        "rwkv7_g1j_1_5b_swarm_cuda_z11_hardpin_latent_lockbox_v3"
    }
    fn device_name(&self) -> &str {
        &self.device_name
    }
    fn model_label(&self) -> &str {
        &self.model_label
    }
    fn num_layers(&self) -> usize {
        self.sender_24l.config.num_hidden_layers
    }
    fn hidden_size(&self) -> usize {
        self.sender_24l.config.hidden_size
    }
    fn vocab_size(&self) -> usize {
        self.sender_24l.config.vocab_size
    }
    fn tokenize(&self, text: &str) -> Vec<u32> {
        self.tokenizer.encode(text)
    }
    fn decode(&self, ids: &[u32]) -> String {
        let bytes = self.tokenizer.decode_bytes(ids).unwrap_or_default();
        String::from_utf8_lossy(&bytes).into_owned()
    }
    fn embed_token_f32(&self, token_id: u32) -> Result<Vec<f32>> {
        self.sender_24l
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
            .sender_24l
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
        self.sender_24l
            .copy_gpu_batch_slot(&self.agent_a_prefix_gpu, 0, &mut self.query_24l_gpu, 0)
            .map_err(|e| anyhow::anyhow!("copy agent_a_prefix_gpu: {e}"))?;
        let (msg, n_toks, _) =
            self.greedy_decode_from_query_24l(&toks, max_tokens, true, false)?;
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
        self.sender_24l
            .copy_gpu_batch_slot(
                &self.agent_a_fewshot_prefix_gpu,
                0,
                &mut self.query_24l_gpu,
                0,
            )
            .map_err(|e| anyhow::anyhow!("copy agent_a_fewshot_prefix_gpu: {e}"))?;
        let (msg, n_toks, _) =
            self.greedy_decode_from_query_24l(&toks, max_tokens, true, true)?;
        Ok((
            msg.trim().to_string(),
            n_toks,
            t0.elapsed().as_secs_f64() * 1000.0,
        ))
    }

    fn agent_b_fuse_latent_and_extract_feature(
        &mut self,
        dossier_b: &str,
        hop1_embeds_f32: &[f32],
        hop1_seq_len: usize,
    ) -> Result<(Vec<f32>, f64, usize)> {
        let t0 = Instant::now();
        self.sender_24l
            .copy_gpu_batch_slot(&self.agent_b_prefix_gpu, 0, &mut self.stream_24l_gpu, 0)
            .map_err(|e| anyhow::anyhow!("copy agent_b_prefix_gpu: {e}"))?;

        let dossier_b_toks = self.tokenizer.encode(dossier_b);
        self.sender_24l
            .ingest_tokens_gpu_slot(&mut self.stream_24l_gpu, 0, &dossier_b_toks)
            .map_err(|e| anyhow::anyhow!("agent_b ingest dossier_b: {e}"))?;
        self.sender_24l
            .ingest_tokens_gpu_slot(&mut self.stream_24l_gpu, 0, &self.relay_header_b_toks)
            .map_err(|e| anyhow::anyhow!("agent_b ingest relay header: {e}"))?;
        self.sender_24l
            .ingest_soft_embeddings_gpu_slot(
                &mut self.stream_24l_gpu,
                0,
                hop1_embeds_f32,
                hop1_seq_len,
            )
            .map_err(|e| anyhow::anyhow!("agent_b ingest_soft_embeddings_gpu_slot: {e}"))?;

        let _ = self
            .sender_24l
            .prefill_gpu_state_slot(&mut self.stream_24l_gpu, 0, &self.fusion_cue_1_toks)
            .map_err(|e| anyhow::anyhow!("agent_b fusion cue 1: {e}"))?;
        let (pre_1, post_1) = self
            .sender_24l
            .last_step_hidden_snapshot()
            .map_err(|e| anyhow::anyhow!("agent_b snapshot 1: {e}"))?;

        let _ = self
            .sender_24l
            .prefill_gpu_state_slot(&mut self.stream_24l_gpu, 0, &self.fusion_cue_2_toks)
            .map_err(|e| anyhow::anyhow!("agent_b fusion cue 2: {e}"))?;
        let (_, post_2) = self
            .sender_24l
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
        self.sender_24l
            .copy_gpu_batch_slot(&self.agent_b_prefix_gpu, 0, &mut self.query_24l_gpu, 0)
            .map_err(|e| anyhow::anyhow!("copy agent_b_prefix_gpu text: {e}"))?;
        let (msg, n_toks, _) =
            self.greedy_decode_from_query_24l(&toks, max_tokens, true, false)?;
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
        self.sender_24l
            .copy_gpu_batch_slot(
                &self.agent_b_fewshot_prefix_gpu,
                0,
                &mut self.query_24l_gpu,
                0,
            )
            .map_err(|e| anyhow::anyhow!("copy agent_b_fewshot_prefix_gpu text: {e}"))?;
        let (msg, n_toks, _) =
            self.greedy_decode_from_query_24l(&toks, max_tokens, true, true)?;
        Ok((
            msg.trim().to_string(),
            n_toks,
            t0.elapsed().as_secs_f64() * 1000.0,
        ))
    }

    fn agent_c_frozen_eval_dev_prefix_logits(
        &mut self,
        task: &DevMultiHopTask,
        message: ReceiverMessage<'_>,
        candidate_token_ids: &[[u32; NUM_RSI_VALUES]; NUM_RSI_PARAMS],
    ) -> Result<PrefixEvalLogits> {
        let mut gpu_calls = 0usize;
        self.sender_24l
            .copy_gpu_batch_slot(&self.agent_c_24l_prefix_gpu, 0, &mut self.stream_24l_gpu, 0)
            .map_err(|e| anyhow::anyhow!("copy agent_c_24l_prefix_gpu dev: {e}"))?;
        gpu_calls += Self::ingest_message_into_batch(
            &mut self.sender_24l,
            &self.tokenizer,
            &mut self.stream_24l_gpu,
            &task.receiver_header_c,
            message,
        )?;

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
                .sender_24l
                .prefill_gpu_state_slot(&mut self.stream_24l_gpu, 0, &toks)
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

    fn agent_c_frozen_synthesize_blind_dsl(
        &mut self,
        task: &BlindMultiHopTask,
        message: ReceiverMessage<'_>,
        max_new_tokens: usize,
    ) -> Result<DslSynthOutput> {
        Self::synthesize_blind_dsl_on_model(
            &mut self.sender_24l,
            &self.tokenizer,
            &self.agent_c_24l_prefix_gpu,
            &mut self.stream_24l_gpu,
            task,
            message,
            max_new_tokens,
        )
    }

    fn grow_and_sleep_consolidate_receiver_26l(
        &mut self,
        dev_train_trajs: &[LatentSleepTrajectory],
        dev_val_trajs: &[LatentSleepTrajectory],
        cand_toks: &[[u32; NUM_RSI_VALUES]; NUM_RSI_PARAMS],
        dev_ret: &[RetentionProbe],
        eval_ret: &[RetentionProbe],
        expert_hidden_dim: usize,
        seed: u64,
    ) -> Result<ReceiverGrowthAndSleepReport> {
        let t_sleep = Instant::now();
        let base_layers = self.receiver_solver.model().num_layers();
        let base_params = self.receiver_solver.model().total_param_count();

        // 1. Capture base 24L birth-drift probe logits (4 diverse prompts x 4 steps = 16 vectors)
        let probe_prompts = [
            format!(
                "{AGENT_C_RECEIVER_PREFIX}\n{}\n{}{}",
                dev_val_trajs[0].receiver_header_c,
                dev_val_trajs[0].task_rule_c,
                dev_val_trajs[0].code_gen_prefix_c
            ),
            format!(
                "{AGENT_C_RECEIVER_PREFIX}\n{}\n{}{}",
                dev_val_trajs[1 % dev_val_trajs.len()].receiver_header_c,
                dev_val_trajs[1 % dev_val_trajs.len()].task_rule_c,
                dev_val_trajs[1 % dev_val_trajs.len()].code_gen_prefix_c
            ),
            format!(
                "{AGENT_C_RECEIVER_PREFIX}\n{}\n{}{}",
                dev_val_trajs[2 % dev_val_trajs.len()].receiver_header_c,
                dev_val_trajs[2 % dev_val_trajs.len()].task_rule_c,
                dev_val_trajs[2 % dev_val_trajs.len()].code_gen_prefix_c
            ),
            retention_chat_prompt(&eval_ret[0].prompt),
        ];
        let probe_seqs: Vec<Vec<u32>> = probe_prompts
            .iter()
            .map(|p| self.tokenizer.encode(p))
            .collect();
        let base_probe_logits =
            capture_birth_drift_probe_logits(self.receiver_solver.model_mut(), &probe_seqs)?;

        // 2. Evaluate base 24L on all 12 general retention probes
        let base_retention_12 = self.evaluate_retention_probes_on_receiver(eval_ret, None)?;
        eprintln!(
            "[wave-z11] base 24L retention: {}/{} (nll={:.4}, wall={:.1}s)",
            base_retention_12.passed,
            base_retention_12.total,
            base_retention_12.mean_nll,
            base_retention_12.wall_secs
        );

        // 3. Physical Parameter Growth (`24L -> 26L` + Spawned Sparse Channel-Mix Expert)
        let mid_idx = (base_layers / 2).max(1);
        self.receiver_solver
            .model_mut()
            .insert_identity_layer(mid_idx)
            .map_err(|e| anyhow::anyhow!("insert_identity_layer({mid_idx}): {e}"))?;
        let top_idx = self.receiver_solver.model().num_layers();
        self.receiver_solver
            .model_mut()
            .insert_identity_layer(top_idx)
            .map_err(|e| anyhow::anyhow!("insert_identity_layer({top_idx}): {e}"))?;
        let expert_layer_idx = self.receiver_solver.model().num_layers() - 1;
        let expert_idx = self
            .receiver_solver
            .model_mut()
            .spawn_channel_mix_expert(expert_layer_idx, expert_hidden_dim, seed)
            .map_err(|e| anyhow::anyhow!("spawn_channel_mix_expert: {e}"))?;

        let grown_layers = self.receiver_solver.model().num_layers();
        let total_params = self.receiver_solver.model().total_param_count();
        let grown_params = total_params.saturating_sub(base_params);

        // 4. Verify EXACT `0.0` birth drift on `16` probe logit vectors (`26L` vs `24L`)!
        let grown_probe_logits =
            capture_birth_drift_probe_logits(self.receiver_solver.model_mut(), &probe_seqs)?;
        let birth_max_abs_logit_diff: f32 = base_probe_logits
            .iter()
            .zip(grown_probe_logits.iter())
            .map(|(a, b)| max_abs_diff_f32(a, b))
            .fold(0.0_f32, f32::max);
        if birth_max_abs_logit_diff != 0.0 {
            bail!(
                "24L -> 26L growth violated exact zero birth drift: max_abs_logit_diff = {birth_max_abs_logit_diff}"
            );
        }
        eprintln!(
            "[wave-z11] grown 24L -> {grown_layers}L (+{grown_params} params, expert_layer={expert_layer_idx}, d_exp={expert_hidden_dim}) birth_max_abs_logit_diff={birth_max_abs_logit_diff}"
        );

        // 5. Prefill 26L Agent C system prefix & run Wave E3 Egglog `M = 3` Sleep Consolidation!
        self.refresh_26l_prefix()?;
        let (base_val_nll, base_val_slot_acc, base_ret_nll, base_ret_pass) =
            self.eval_latent_dev_val_and_ret(dev_val_trajs, cand_toks, dev_ret, true)?;
        eprintln!(
            "[wave-z11] sleep base DEV-val: dsl_nll={base_val_nll:.4} slot_acc={base_val_slot_acc:.4} dev_ret={base_ret_pass}/{} (nll={base_ret_nll:.4})",
            dev_ret.len()
        );

        let c = self.receiver_solver.model().config.hidden_size;
        let eps = self.receiver_solver.model().config.norm_eps;
        let fn_w = self.receiver_solver.model().final_norm_weights().0.to_vec();

        let synth_samples = self.capture_latent_dev_token_samples(dev_train_trajs)?;
        let ret_samples = self.capture_text_ret_token_samples(dev_ret)?;
        if synth_samples.is_empty() {
            bail!("zero DEV latent synthesis token samples captured for sleep consolidation");
        }

        // 5a. Update 1: Sparse Channel-Mix Expert Router + Prototype Keys + Nullspace-Orthogonal Values
        let pos_norms: Vec<Vec<f32>> = synth_samples.iter().map(|s| s.norm_top.clone()).collect();
        let neg_norms: Vec<Vec<f32>> = ret_samples.iter().map(|s| s.norm_top.clone()).collect();
        let (router_w, router_bias, mean_gate_pos, mean_gate_neg) =
            fit_router_gate(&pos_norms, &neg_norms);

        let d_exp = expert_hidden_dim;
        let mut key_f32 = vec![0.0_f32; d_exp * c];
        let mut key_bf16 = vec![0u16; d_exp * c];
        for k in 0..d_exp {
            let src = &synth_samples[(k * synth_samples.len()) / d_exp].norm_top;
            let norm_sq: f64 = src.iter().map(|&v| (v as f64) * (v as f64)).sum();
            let inv = (1.0 / norm_sq.sqrt().max(1e-6)) as f32;
            for j in 0..c {
                let w = src[j] * inv;
                let b = f32_to_bf16_rne(w);
                key_bf16[k * c + j] = b;
                key_f32[k * c + j] = bf16_to_f32_scalar(b);
            }
        }

        let compute_expert_phi = |norm_v: &[f32]| -> (f64, Vec<f64>) {
            let dot: f64 = (0..c)
                .map(|j| (norm_v[j] as f64) * (router_w[j] as f64))
                .sum();
            let gate = 1.0 / (1.0 + (-(dot + (router_bias as f64))).exp());
            let mut phi = vec![0.0_f64; d_exp];
            for k in 0..d_exp {
                let mut s = 0.0_f64;
                let row = &key_f32[k * c..(k + 1) * c];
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
            .map(|s| compute_expert_phi(&s.norm_top).1)
            .collect();
        let u_ret_phi = orthonormal_subspace_basis(&ret_phis, d_exp, 32);

        let mut needed_toks: BTreeSet<u32> = BTreeSet::new();
        let mut sample_top_probs: Vec<(Vec<(u32, f64)>, f64)> =
            Vec::with_capacity(synth_samples.len());
        for s in &synth_samples {
            let (tp, pt) = softmax_top_k_probs(&s.logits, s.target_tok, 64);
            for &(tok, _) in &tp {
                needed_toks.insert(tok);
            }
            sample_top_probs.push((tp, pt));
        }
        let mut lm_row_cache: BTreeMap<u32, Vec<f32>> = BTreeMap::new();
        for &tok in &needed_toks {
            let row = self
                .receiver_solver
                .model()
                .lm_head_row_f32(tok)
                .map_err(|e| anyhow::anyhow!("read lm_head row {tok}: {e}"))?;
            lm_row_cache.insert(tok, row);
        }

        let mut a_phi = vec![0.0_f64; d_exp * d_exp];
        let mut rhs_cols = vec![vec![0.0_f64; d_exp]; c];
        for (s, (top_probs, _)) in synth_samples.iter().zip(sample_top_probs.iter()) {
            let (gate, phi_raw) = compute_expert_phi(&s.norm_top);
            let phi_orth = project_orthogonal_f64(&phi_raw, &u_ret_phi);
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
            let d_norm = d_x.iter().map(|&v| v * v).sum::<f64>().sqrt().max(1e-6);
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
        let lam_exp = (trace_a / (d_exp as f64)).max(1.0) * 0.25;
        for i in 0..d_exp {
            a_phi[i * d_exp + i] += lam_exp;
        }
        let v_exp_rows = cholesky_solve_multi(&a_phi, d_exp, &rhs_cols)?;
        let v_exp_orth: Vec<Vec<f64>> = v_exp_rows
            .iter()
            .map(|row| project_orthogonal_f64(row, &u_ret_phi))
            .collect();

        let mut optimizer_updates = 0usize;
        let mut alpha_cands: Vec<(f64, f64, f64, f64, Vec<u16>)> = Vec::new();
        let mut expert_search_log = Vec::new();
        for &alpha in &[0.10_f64, 0.35, 0.75, 1.50] {
            let mut cand_val_bf16 = vec![0u16; c * d_exp];
            for ch in 0..c {
                for k in 0..d_exp {
                    cand_val_bf16[ch * d_exp + k] =
                        f32_to_bf16_rne((alpha * v_exp_orth[ch][k]) as f32);
                }
            }
            self.receiver_solver
                .model_mut()
                .update_channel_mix_expert(
                    expert_layer_idx,
                    expert_idx,
                    &router_w,
                    router_bias,
                    Some(&key_bf16),
                    &cand_val_bf16,
                )
                .map_err(|e| anyhow::anyhow!("update expert trial: {e}"))?;
            self.refresh_26l_prefix()?;
            let (val_nll, val_slot_acc, ret_nll, _) =
                self.eval_latent_dev_val_and_ret(dev_val_trajs, cand_toks, dev_ret, false)?;
            let ret_delta = ret_nll - base_ret_nll;
            expert_search_log.push(json!({
                "alpha_exp": alpha,
                "dev_val_dsl_nll": val_nll,
                "dev_val_dsl_nll_delta": val_nll - base_val_nll,
                "dev_val_slot_acc": val_slot_acc,
                "dev_ret_nll_delta": ret_delta,
            }));
            if ret_delta <= 0.05
                && val_nll < base_val_nll - 1e-5
                && val_slot_acc + 1e-9 >= base_val_slot_acc
            {
                alpha_cands.push((val_nll, val_slot_acc, alpha, ret_delta, cand_val_bf16));
            }
        }
        // Prefer highest DEV-val slot_acc, then lowest DEV-val DSL NLL!
        alpha_cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.total_cmp(&b.0)));

        let mut best_alpha_exp = 0.0_f64;
        let mut best_val_after_exp = base_val_nll;
        let mut best_slot_after_exp = base_val_slot_acc;
        let mut winning_val_bf16 = vec![0u16; c * d_exp];
        for (val_nll, val_slot_acc, alpha, _, cand_bf16) in alpha_cands {
            self.receiver_solver
                .model_mut()
                .update_channel_mix_expert(
                    expert_layer_idx,
                    expert_idx,
                    &router_w,
                    router_bias,
                    Some(&key_bf16),
                    &cand_bf16,
                )
                .map_err(|e| anyhow::anyhow!("verify expert winner: {e}"))?;
            self.refresh_26l_prefix()?;
            // Exact dedicated retention accuracy check (no redundant discarded DEV-val pass!)
            let ret_pass = self.eval_dev_ret_pass_count(dev_ret)?;
            if ret_pass >= base_ret_pass {
                best_alpha_exp = alpha;
                best_val_after_exp = val_nll;
                best_slot_after_exp = val_slot_acc;
                winning_val_bf16 = cand_bf16;
                break;
            }
        }
        self.receiver_solver
            .model_mut()
            .update_channel_mix_expert(
                expert_layer_idx,
                expert_idx,
                &router_w,
                router_bias,
                Some(&key_bf16),
                &winning_val_bf16,
            )
            .map_err(|e| anyhow::anyhow!("commit winning expert: {e}"))?;
        self.refresh_26l_prefix()?;
        let expert_val_frob = self
            .receiver_solver
            .model()
            .expert_val_frobenius_norm(expert_layer_idx, expert_idx)
            .map_err(|e| anyhow::anyhow!("expert frob: {e}"))?;
        if best_alpha_exp > 0.0 {
            optimizer_updates += 1;
        }
        eprintln!(
            "[wave-z11] sleep expert update: alpha={best_alpha_exp} frob={expert_val_frob:.5} dev_val_nll={best_val_after_exp:.4} slot_acc={best_slot_after_exp:.4}"
        );

        // 5b. Updates 2 & 3: Nullspace-Orthogonal Woodbury/Cholesky `lm_head` Updates (`2` rounds).
        // Layers 0..26 & final_norm are strictly frozen during `lm_head` rounds, so `h_post` is
        // bit-for-bit invariant across rounds & `eta` trials; we capture once and evaluate exact
        // BF16 `lm_head` deltas, then cross-verify final NLL & slot_acc on live GPU!
        let mut lm_head_total_frob = 0.0_f64;
        let mut lm_head_rounds_log = Vec::new();
        let mut cur_val_nll = best_val_after_exp;
        let mut cur_slot_acc = best_slot_after_exp;

        let mut post_synth = self.capture_latent_dev_token_samples(dev_train_trajs)?;
        let mut post_ret = self.capture_text_ret_token_samples(dev_ret)?;
        let mut val_dsl_samples = self.capture_latent_dev_token_samples(dev_val_trajs)?;
        let mut val_slot_samples = self.capture_latent_dev_slot_samples(dev_val_trajs, cand_toks)?;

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
                project_orthogonal_f64(&hf, &u_ret_h)
            })
            .collect();

        let mut gram = vec![0.0_f64; n_tok * n_tok];
        for i in 0..n_tok {
            for j in i..n_tok {
                let dot: f64 = h_tilde[i]
                    .iter()
                    .zip(h_tilde[j].iter())
                    .map(|(&a, &b)| a * b)
                    .sum();
                gram[i * n_tok + j] = dot;
                gram[j * n_tok + i] = dot;
            }
        }
        let mean_diag =
            (0..n_tok).map(|i| gram[i * n_tok + i]).sum::<f64>() / (n_tok.max(1) as f64);
        let lam_lm = mean_diag.max(1.0) * 1.5 * ((n_tok as f64) / 500.0).max(1.0);
        for i in 0..n_tok {
            gram[i * n_tok + i] += lam_lm;
        }

        for round in 0..2usize {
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
            let active_toks: Vec<u32> = active_set.iter().copied().collect();
            let tok_to_idx: BTreeMap<u32, usize> = active_toks
                .iter()
                .enumerate()
                .map(|(i, &t)| (t, i))
                .collect();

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
            let mut unit_deltas: Vec<(u32, Vec<f32>)> = Vec::with_capacity(active_toks.len());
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
                let row_orth = project_orthogonal_f64(&row, &u_ret_h);
                unit_deltas.push((tok, row_orth.into_iter().map(|v| v as f32).collect()));
            }

            let mut saved_rows: Vec<(u32, Vec<f32>)> = Vec::with_capacity(active_toks.len());
            for &tok in &active_toks {
                let cur_row = self
                    .receiver_solver
                    .model()
                    .lm_head_row_f32(tok)
                    .map_err(|e| anyhow::anyhow!("backup lm_head row {tok}: {e}"))?;
                saved_rows.push((tok, cur_row));
            }

            let val_inactive = precompute_inactive_logit_cache(&val_dsl_samples, &active_set);
            let ret_inactive = precompute_inactive_logit_cache(&post_ret, &active_set);

            let compute_bf16_delta_rows = |eta: f64| -> Vec<Vec<f32>> {
                saved_rows
                    .iter()
                    .zip(unit_deltas.iter())
                    .map(|((_, orig), (_, d))| {
                        orig.iter()
                            .zip(d.iter())
                            .map(|(&o, &dv)| {
                                let new_bf16 = bf16_to_f32_scalar(f32_to_bf16_rne(o + dv * (eta as f32)));
                                new_bf16 - o
                            })
                            .collect()
                    })
                    .collect()
            };

            let mut eta_cands: Vec<(f64, f64, f64, f64, Vec<Vec<f32>>)> = Vec::new();
            for &eta in &[0.25_f64, 0.60, 1.15, 2.00] {
                let d_rows = compute_bf16_delta_rows(eta);
                let val_nll = eval_exact_bf16_lm_head_nll(
                    &val_dsl_samples,
                    &val_inactive,
                    &active_toks,
                    &tok_to_idx,
                    &d_rows,
                );
                let ret_nll = eval_exact_bf16_lm_head_nll(
                    &post_ret,
                    &ret_inactive,
                    &active_toks,
                    &tok_to_idx,
                    &d_rows,
                );
                let val_slot_acc =
                    eval_exact_bf16_lm_head_slot_acc(&val_slot_samples, &tok_to_idx, &d_rows);
                let ret_delta = ret_nll - base_ret_nll;
                if ret_delta <= 0.05
                    && val_nll < cur_val_nll - 1e-5
                    && val_slot_acc + 1e-9 >= cur_slot_acc
                {
                    eta_cands.push((val_nll, val_slot_acc, eta, ret_delta, d_rows));
                }
            }

            eta_cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.total_cmp(&b.0)));
            let mut committed = None;
            for (val_nll, val_slot_acc, eta, ret_delta, d_rows) in eta_cands {
                let scaled: Vec<(u32, Vec<f32>)> = unit_deltas
                    .iter()
                    .map(|(tok, d)| (*tok, d.iter().map(|&v| v * (eta as f32)).collect()))
                    .collect();
                let frob = self
                    .receiver_solver
                    .model_mut()
                    .apply_lm_head_rows_delta_bf16(&scaled)
                    .map_err(|e| anyhow::anyhow!("commit lm_head delta: {e}"))?;
                let ret_pass = self.eval_dev_ret_pass_count(dev_ret)?;
                if ret_pass >= base_ret_pass {
                    committed = Some((val_nll, val_slot_acc, eta, ret_delta, ret_pass, frob, d_rows));
                    break;
                }
                let mut restore = Vec::with_capacity(saved_rows.len());
                for (tok, orig) in &saved_rows {
                    let cur = self
                        .receiver_solver
                        .model()
                        .lm_head_row_f32(*tok)
                        .map_err(|e| anyhow::anyhow!("read cur lm_head row {tok}: {e}"))?;
                    let diff: Vec<f32> =
                        orig.iter().zip(cur.iter()).map(|(&o, &v)| o - v).collect();
                    restore.push((*tok, diff));
                }
                let _ = self
                    .receiver_solver
                    .model_mut()
                    .apply_lm_head_rows_delta_bf16(&restore)
                    .map_err(|e| anyhow::anyhow!("rollback lm_head rows: {e}"))?;
            }

            if let Some((val_nll, val_slot_acc, eta, ret_delta, ret_pass, frob, d_rows)) = committed
            {
                lm_head_total_frob =
                    (lm_head_total_frob * lm_head_total_frob + frob * frob).sqrt();
                optimizer_updates += 1;
                cur_val_nll = val_nll;
                cur_slot_acc = val_slot_acc;
                // Update cached logits for exact next round (`h_post` invariant!)
                apply_bf16_delta_to_cached_samples(&mut post_synth, &active_toks, &d_rows);
                apply_bf16_delta_to_cached_samples(&mut post_ret, &active_toks, &d_rows);
                apply_bf16_delta_to_cached_samples(&mut val_dsl_samples, &active_toks, &d_rows);
                apply_bf16_delta_to_cached_slots(&mut val_slot_samples, &tok_to_idx, &d_rows);
                eprintln!(
                    "[wave-z11] sleep lm_head round {round}: eta={eta} frob={frob:.5} dev_val_nll={val_nll:.4} slot_acc={val_slot_acc:.4} dev_ret={ret_pass}/{}",
                    dev_ret.len()
                );
                lm_head_rounds_log.push(json!({
                    "round": round,
                    "active_dev_tokens": active_toks.len(),
                    "retention_nullspace_rank": u_ret_h.len(),
                    "selected_eta": eta,
                    "dev_val_dsl_nll": val_nll,
                    "dev_val_dsl_nll_delta_vs_base": val_nll - base_val_nll,
                    "dev_val_slot_acc": val_slot_acc,
                    "dev_ret_nll_delta": ret_delta,
                    "dev_ret_pass": ret_pass,
                    "applied_bf16_frobenius_norm": frob,
                }));
            } else {
                lm_head_rounds_log.push(json!({
                    "round": round,
                    "active_dev_tokens": active_toks.len(),
                    "retention_nullspace_rank": u_ret_h.len(),
                    "selected_eta": 0.0,
                    "skipped_no_safe_dev_val_gain": true,
                }));
                break;
            }
        }

        // Live GPU cross-verification of final `lm_head` DEV-val NLL & slot_acc + 12/12 retention!
        self.refresh_26l_prefix()?;
        let (live_val_nll, live_val_slot_acc, _, _) =
            self.eval_latent_dev_val_and_ret(dev_val_trajs, cand_toks, dev_ret, false)?;
        let cache_vs_live_nll_diff = (live_val_nll - cur_val_nll).abs();
        eprintln!(
            "[wave-z11] sleep final live-GPU verify: val_nll={live_val_nll:.5} (cache_diff={cache_vs_live_nll_diff:.2e}) slot_acc={live_val_slot_acc:.4}"
        );

        let post_sleep_retention_12 = self.evaluate_retention_probes_on_receiver(
            eval_ret,
            Some(&base_retention_12.pass_vec),
        )?;
        eprintln!(
            "[wave-z11] post-sleep 26L retention: {}/{} (regressions={}, nll={:.4}, wall={:.1}s)",
            post_sleep_retention_12.passed,
            post_sleep_retention_12.total,
            post_sleep_retention_12.regressions_vs_base,
            post_sleep_retention_12.mean_nll,
            post_sleep_retention_12.wall_secs
        );

        let diag = json!({
            "dev_train_trajectories": dev_train_trajs.len(),
            "dev_train_captured_tokens": synth_samples.len(),
            "dev_ret_captured_tokens": ret_samples.len(),
            "base_dev_val_dsl_nll": base_val_nll,
            "base_dev_val_slot_acc": base_val_slot_acc,
            "base_dev_ret_nll": base_ret_nll,
            "base_dev_ret_pass": base_ret_pass,
            "final_dev_val_dsl_nll": live_val_nll,
            "final_dev_val_dsl_nll_delta": live_val_nll - base_val_nll,
            "final_dev_val_slot_acc": live_val_slot_acc,
            "lm_head_cache_vs_live_gpu_nll_diff": cache_vs_live_nll_diff,
            "expert_router_mean_gate_dev_synth": mean_gate_pos,
            "expert_router_mean_gate_dev_ret": mean_gate_neg,
            "expert_retention_nullspace_rank": u_ret_phi.len(),
            "expert_selected_alpha": best_alpha_exp,
            "expert_val_frobenius_norm": expert_val_frob,
            "expert_search": expert_search_log,
            "lm_head_delta_frobenius_norm": lm_head_total_frob,
            "lm_head_rounds": lm_head_rounds_log,
            "optimizer_updates": optimizer_updates,
        });

        let sleep_state_sha256 = sha256_bytes(
            format!(
                "z11_hardpin_sleep_26l:upd={optimizer_updates}:alpha={best_alpha_exp:.6}:efrob={expert_val_frob:.8}:lfrob={lm_head_total_frob:.8}:val={live_val_nll:.8}"
            )
            .as_bytes(),
        );

        Ok(ReceiverGrowthAndSleepReport {
            base_layers,
            grown_layers,
            base_params,
            grown_params,
            total_params,
            inserted_layer_indices: vec![mid_idx, top_idx],
            spawned_expert_layer_idx: expert_layer_idx,
            spawned_expert_hidden_dim: expert_hidden_dim,
            birth_probe_vectors_checked: base_probe_logits.len(),
            birth_max_abs_logit_diff,
            exact_zero_birth_drift_verified: birth_max_abs_logit_diff == 0.0,
            optimizer_updates,
            base_retention_12,
            post_sleep_retention_12,
            consolidation_diagnostics: diag,
            sleep_state_sha256,
            total_sleep_wall_secs: t_sleep.elapsed().as_secs_f64(),
        })
    }

    fn agent_c_sleep26l_synthesize_blind_dsl(
        &mut self,
        task: &BlindMultiHopTask,
        message: ReceiverMessage<'_>,
        max_new_tokens: usize,
    ) -> Result<DslSynthOutput> {
        let prefix_26l = self
            .agent_c_26l_prefix_gpu
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("agent_c_26l_prefix_gpu not initialized"))?;
        let mut stream_26l = self
            .stream_26l_gpu
            .take()
            .ok_or_else(|| anyhow::anyhow!("stream_26l_gpu not initialized"))?;
        let res = Self::synthesize_blind_dsl_on_model(
            self.receiver_solver.model_mut(),
            &self.tokenizer,
            prefix_26l,
            &mut stream_26l,
            task,
            message,
            max_new_tokens,
        );
        self.stream_26l_gpu = Some(stream_26l);
        res
    }
}

// ---------------------------------------------------------------------------
// Zero-Label Basis Construction & Z11 Stage-B CUDA RGE-Adam Trainers
// ---------------------------------------------------------------------------

fn build_zero_label_stage_b_basis<E: LatentSleepLockboxV3Engine + ?Sized>(
    engine: &E,
    cand_toks: &[[u32; NUM_RSI_VALUES]; NUM_RSI_PARAMS],
    target_embeds_normed: &[Vec<Vec<f32>>; HOP2_SLOTS],
    mean_embed_norm: f32,
) -> Result<ZeroLabelStageBBasis> {
    let c = engine.hidden_size();
    let mut forbidden: BTreeSet<u32> = cand_toks.iter().flatten().copied().collect();
    for s in [
        "rate", " rate", "fee", " fee", "cap", " cap", "div", " div", "=", " =", ":", " :",
        "rate=", "fee=", "cap=", "div=", "rate =", "fee =", "cap =", "div =",
    ] {
        for tid in engine.tokenize(s) {
            forbidden.insert(tid);
        }
    }
    let anchor_id = engine
        .tokenize(" |")
        .into_iter()
        .find(|t| !forbidden.contains(t))
        .unwrap_or(124);
    let anchor_base = rescale_to_norm_f32(&engine.embed_token_f32(anchor_id)?, mean_embed_norm);

    let neutral_words = [
        " data", " memo", " note", " item", " line", " code", " plan", " work", " step", " grid",
        " node", " task", " list", " file", " mode", " zone", " link", " port", " path", " gate",
        " mark", " unit", " pair", " team", " flow", " desk", " slot", " pack", " wing", " core",
        " ring", " hub", " bank", " dock", " yard", " lane", " beam", " wire", " bolt", " gear",
        " rail", " hull", " mast", " deck", " pipe", " tank", " pump", " coil", " fuse", " chip",
        " sync", " tick", " wave", " pulse", " scan", " ping", " echo", " mesh", " arch", " span",
        " peak", " base", " edge", " axis", " norm", " rank", " seed", " hash", " salt", " sign",
        " lock", " seal", " ward", " keep",
    ];
    let mut neutral_rows: Vec<Vec<f32>> = Vec::new();
    let mut seen_neutral = BTreeSet::new();
    for w in neutral_words {
        for tid in engine.tokenize(w) {
            if !forbidden.contains(&tid) && seen_neutral.insert(tid) {
                let e = engine.embed_token_f32(tid)?;
                neutral_rows.push(rescale_to_norm_f32(&e, mean_embed_norm));
            }
        }
        if neutral_rows.len() >= 96 {
            break;
        }
    }
    let vocab_sz = engine.vocab_size();
    let mut fallback_tid = 33u32;
    while neutral_rows.len() < 80 && (fallback_tid as usize) < vocab_sz {
        if !forbidden.contains(&fallback_tid) && seen_neutral.insert(fallback_tid) {
            let e = engine.embed_token_f32(fallback_tid)?;
            neutral_rows.push(rescale_to_norm_f32(&e, mean_embed_norm));
        }
        fallback_tid += 1;
    }
    let u_emb = fit_orthonormal_basis_f64_cutoff(&neutral_rows, EMB_BASIS_DIM, 1e-8)?;
    let u_slot: [Vec<Vec<f32>>; HOP2_SLOTS] = std::array::from_fn(|s| {
        fit_orthonormal_basis_f64_cutoff(&target_embeds_normed[s], NUM_RSI_VALUES, 1e-8)
            .unwrap_or_default()
    });
    Ok(ZeroLabelStageBBasis {
        hidden_size: c,
        mean_embed_norm,
        anchor_base,
        u_emb,
        extra_neutral_rows: neutral_rows,
        u_slot,
        forbidden_token_count: forbidden.len(),
    })
}

struct StageBV3TrainResult {
    params: ZeroLabelStageBParamsV3,
    hard_pinned_alpha_res_zero: bool,
    optimizer_updates: usize,
    selected_rehearsal_passes: usize,
    selected_init_alpha_res: f64,
    final_alpha_res_slots: [f64; HOP2_SLOTS],
    max_abs_alpha_res: f64,
    step_0_dev_val_ce: f64,
    best_dev_val_ce: f64,
    best_step: usize,
    best_dev_val_slot_acc: f64,
    best_dev_val_quant_rel_l2: f64,
    train_wall_secs: f64,
    gpu_calls: usize,
}

#[allow(clippy::too_many_arguments)]
fn eval_stage_b_v3_batch<E: LatentSleepLockboxV3Engine + ?Sized>(
    engine: &mut E,
    params: &ZeroLabelStageBParamsV3,
    basis: &ZeroLabelStageBBasis,
    codec: &SubspacePreservingInt8Codec<HOP2_SLOTS>,
    tasks: &[DevMultiHopTask],
    stage_a_slots: &[[Vec<f32>; HOP2_SLOTS]],
    indices: &[usize],
    cand_toks: &[[u32; NUM_RSI_VALUES]; NUM_RSI_PARAMS],
) -> Result<(f64, f64, f64, usize)> {
    let mut ce_sum = 0.0_f64;
    let mut correct = 0usize;
    let mut err_sum = 0.0_f64;
    let mut gpu_calls = 0usize;
    let total_q = indices.len() * NUM_RSI_PARAMS;

    for &idx in indices {
        let refined = params.refine_sender_slots(&stage_a_slots[idx], basis);
        let (wire, rel_l2) = codec.encode_slots_to_wire(&refined)?;
        err_sum += rel_l2;
        let decoded = codec.decode_wire_to_flat(&wire)?;
        let (seq, seq_len) = params.assemble_receiver_sequence(&decoded, basis)?;
        let out = engine.agent_c_frozen_eval_dev_prefix_logits(
            &tasks[idx],
            ReceiverMessage::SoftEmbeddings {
                embeds_f32: &seq,
                seq_len,
            },
            cand_toks,
        )?;
        gpu_calls += out.gpu_calls;
        for p in 0..NUM_RSI_PARAMS {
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

/// Train Wave Z11 Stage-B Zero-Label parameters via CUDA RGE-Adam.
///
/// - When `hard_pin_alpha_res_zero == true` (Wave Z11 primary):
///   1. Candidate set for `alpha_res` is ONLY `[0.0]` (`alpha_res = 1.0` REMOVED!),
///   2. `theta[HOP2_SLOTS..2*HOP2_SLOTS]` is structurally frozen at `0.0` during every RGE-Adam
///      perturbation and Adam update (`delta[j] = 0.0`, `theta[j] = 0.0`),
///   3. Verifies `best_params.max_abs_alpha_res() == 0.0` before returning!
/// - When `hard_pin_alpha_res_zero == false` (Z10-style unpinned paired control):
///   Searches `alpha_res in [0.0, 1.0]` on even-parity DEV-val and allows unpinned RGE-Adam updates.
#[allow(clippy::too_many_arguments)]
fn train_z11_stage_b<E: LatentSleepLockboxV3Engine + ?Sized>(
    engine: &mut E,
    label: &str,
    hard_pin_alpha_res_zero: bool,
    basis: &ZeroLabelStageBBasis,
    codec: &SubspacePreservingInt8Codec<HOP2_SLOTS>,
    dev_train: &[DevMultiHopTask],
    dev_train_slots: &[[Vec<f32>; HOP2_SLOTS]],
    dev_val: &[DevMultiHopTask],
    dev_val_slots: &[[Vec<f32>; HOP2_SLOTS]],
    cand_toks: &[[u32; NUM_RSI_VALUES]; NUM_RSI_PARAMS],
    steps: usize,
    seed: u64,
    t_run_start: Instant,
    deadline_secs: f64,
) -> Result<StageBV3TrainResult> {
    let t0 = Instant::now();
    let mut gpu_calls = 0usize;
    let val_indices: Vec<usize> = (0..dev_val.len()).collect();

    let alpha_candidates: &[f64] = if hard_pin_alpha_res_zero {
        &[0.0_f64]
    } else {
        &[0.0_f64, 1.0_f64]
    };

    let mut best_r = 1usize;
    let mut best_alpha_res = 0.0_f64;
    let mut best_loss = f64::INFINITY;
    let mut best_acc = 0.0_f64;
    let mut best_l2 = 0.0_f64;

    for r in [1usize, 2] {
        for &alpha_res in alpha_candidates {
            let p0 = ZeroLabelStageBParamsV3::init_warm_start(
                basis,
                r,
                alpha_res,
                hard_pin_alpha_res_zero,
            );
            let (loss, acc, rel_l2, gc) = eval_stage_b_v3_batch(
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
        "[wave-z11] stage_b({label}, hard_pin={hard_pin_alpha_res_zero}) warm-start R={best_r} alpha_res={best_alpha_res:.1} step0_val_ce={best_loss:.4} acc={best_acc:.3} l2={best_l2:.4}"
    );

    let mut params = ZeroLabelStageBParamsV3::init_warm_start(
        basis,
        best_r,
        best_alpha_res,
        hard_pin_alpha_res_zero,
    );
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

    let mut rng = SplitMix64::new(seed ^ 0x5A11_F00D_1234_5678);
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
            let mut delta: Vec<f64> = (0..p_dim)
                .map(|_| if rng.next_u64() & 1 == 0 { 1.0 } else { -1.0 })
                .collect();
            if hard_pin_alpha_res_zero {
                for j in HOP2_SLOTS..(2 * HOP2_SLOTS) {
                    delta[j] = 0.0;
                }
            }
            let mut p_plus = params.clone();
            let mut p_minus = params.clone();
            for j in 0..p_dim {
                p_plus.theta[j] += eps_spsa * delta[j];
                p_minus.theta[j] -= eps_spsa * delta[j];
            }
            p_plus.enforce_hard_pin();
            p_minus.enforce_hard_pin();
            let (l_plus, _, _, gc1) = eval_stage_b_v3_batch(
                engine,
                &p_plus,
                basis,
                codec,
                dev_train,
                dev_train_slots,
                &batch_idxs,
                cand_toks,
            )?;
            let (l_minus, _, _, gc2) = eval_stage_b_v3_batch(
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
            if hard_pin_alpha_res_zero && (HOP2_SLOTS..2 * HOP2_SLOTS).contains(&j) {
                params.theta[j] = 0.0;
                continue;
            }
            m_adam[j] = beta1 * m_adam[j] + (1.0 - beta1) * grad[j];
            v_adam[j] = beta2 * v_adam[j] + (1.0 - beta2) * grad[j] * grad[j];
            let mh = m_adam[j] / b1c;
            let vh = v_adam[j] / b2c;
            params.theta[j] -= lr * mh / (vh.sqrt() + eps_adam);
            params.theta[j] = params.theta[j].clamp(-3.0, 3.0);
        }
        params.enforce_hard_pin();
        completed = step;

        if step % val_interval == 0 || step == steps {
            let (vl, va, vl2, gc) = eval_stage_b_v3_batch(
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
                "[wave-z11] stage_b({label}) step={step}/{steps} elapsed={:.1}s val_ce={vl:.4} (best={best_ce:.4}@step{best_step}) acc={va:.3} max_alpha_res={:.3}",
                t_run_start.elapsed().as_secs_f64(),
                params.max_abs_alpha_res(),
            );
        }
    }

    let final_alpha_res_slots = best_params.alpha_res_slots();
    let max_abs_alpha_res = best_params.max_abs_alpha_res();
    if hard_pin_alpha_res_zero && max_abs_alpha_res != 0.0 {
        bail!(
            "hard_pinned_alpha_res_zero invariant violated: max_abs_alpha_res = {max_abs_alpha_res}"
        );
    }

    Ok(StageBV3TrainResult {
        params: best_params,
        hard_pinned_alpha_res_zero: hard_pin_alpha_res_zero,
        optimizer_updates: completed,
        selected_rehearsal_passes: best_r,
        selected_init_alpha_res: best_alpha_res,
        final_alpha_res_slots,
        max_abs_alpha_res,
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
// Blind Arm Runner (`0` Cross-Arm Memoization, `0` GT Peeking)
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
    arm_id: String,
    state_sha256: String,
    optimizer_updates: usize,
    total_wall_secs: f64,
    gpu_calls: usize,
    responses: Vec<Value>,
}

#[allow(clippy::too_many_arguments)]
fn run_blind_arm<E, F>(
    engine: &mut E,
    arm_id: &str,
    state_sha256: String,
    optimizer_updates: usize,
    use_sleep_26l_receiver: bool,
    tasks: &[BlindMultiHopTask],
    dsl_max_tokens: usize,
    mut build_msg: F,
) -> Result<BlindArmSubmission>
where
    E: LatentSleepLockboxV3Engine + ?Sized,
    F: FnMut(&mut E, usize) -> Result<BuiltMultiHopMessage>,
{
    let t0 = Instant::now();
    let mut responses = Vec::with_capacity(tasks.len());
    let mut total_gpu_calls = 0usize;

    for (i, task) in tasks.iter().enumerate() {
        let built = build_msg(engine, i)?;
        let msg_ref = match &built.msg {
            OwnedArmMessage::None => ReceiverMessage::None,
            OwnedArmMessage::Text(s) => ReceiverMessage::Text(s.as_str()),
            OwnedArmMessage::SoftEmbeddings(v, sl) => ReceiverMessage::SoftEmbeddings {
                embeds_f32: v,
                seq_len: *sl,
            },
        };
        let synth = if use_sleep_26l_receiver {
            engine.agent_c_sleep26l_synthesize_blind_dsl(task, msg_ref, dsl_max_tokens)?
        } else {
            engine.agent_c_frozen_synthesize_blind_dsl(task, msg_ref, dsl_max_tokens)?
        };
        let dsl_source = extract_dsl_fn_source(&task.param_names, &synth.raw_dsl_body);
        let ep_gpu_calls = built.relay_gpu_calls + synth.gpu_calls;
        total_gpu_calls += ep_gpu_calls;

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

    let wall = t0.elapsed().as_secs_f64();
    eprintln!(
        "[wave-z11] blind arm `{arm_id}` (receiver={}): tasks={} wall={wall:.1}s gpu_calls={total_gpu_calls}",
        if use_sleep_26l_receiver {
            "sleep_26l"
        } else {
            "frozen_24l"
        },
        tasks.len()
    );
    Ok(BlindArmSubmission {
        arm_id: arm_id.to_string(),
        state_sha256,
        optimizer_updates,
        total_wall_secs: wall,
        gpu_calls: total_gpu_calls,
        responses,
    })
}

// ---------------------------------------------------------------------------
// Public Runner Entry Points (`rsi-run latent-sleep-lockbox-v3 --enable-experiment`)
// ---------------------------------------------------------------------------

pub fn run_latent_sleep_lockbox_v3(cfg: &LatentSleepLockboxV3Config) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    assert_writable_latent_sleep_lockbox_v3_dir(&cfg.run_root, "latent_sleep_lockbox_v3_root")?;

    #[cfg(feature = "cuda")]
    {
        let rwkv7_dir = cfg.rwkv7_dir.as_deref().ok_or_else(|| {
            anyhow::anyhow!(
                "--rwkv7-dir is required when running live Wave Z11 latent-sleep-lockbox-v3 (never hardcoded)"
            )
        })?;
        let mut engine = LiveRwkv7SleepLockboxV3Engine::load(
            rwkv7_dir,
            cfg.max_rwkv7_layers,
            cfg.require_cuda,
        )?;
        run_latent_sleep_lockbox_v3_with_engine(cfg, &mut engine)
    }
    #[cfg(not(feature = "cuda"))]
    {
        bail!(
            "rsi-runner was built without `--features cuda`; build with `--features cuda` on gb10-node-1 to run live Wave Z11"
        );
    }
}

pub fn run_latent_sleep_lockbox_v3_with_engine<E: LatentSleepLockboxV3Engine + ?Sized>(
    cfg: &LatentSleepLockboxV3Config,
    engine: &mut E,
) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    assert_writable_latent_sleep_lockbox_v3_dir(&cfg.run_root, "latent_sleep_lockbox_v3_root")?;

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
    // 1. Export Strictly Stripped Blind Lockbox v3 Tasks (`expected: {}` verified!)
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
    // 2. Build Strictly Even-Parity Synthetic DEV Splits (0% overlap with odd-parity lockbox v3!)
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
            bail!(
                "policy_id overlap detected between DEV and blind lockbox v3: {}",
                bt.policy_id
            );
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
    let target_embeds_hop2: [Vec<Vec<f32>>; HOP2_SLOTS] =
        target_embeds_all_vec.try_into().unwrap();
    let target_embeds_hop1: [Vec<Vec<f32>>; HOP1_SLOTS] = [
        target_embeds_hop2[0].clone(),
        target_embeds_hop2[1].clone(),
    ];

    let basis_c =
        build_zero_label_stage_b_basis(engine, &cand_toks, &target_embeds_hop2, mean_embed_norm)?;

    // =========================================================================
    // 3. DEV-Only Hop-1 (`128 B` INT8) & Hop-2 (`u_slot`-Preserving `256 B` INT8) Fits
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
        "z11_hop1_int8_128b",
        CODEC_HOP1_RANK_128B,
        &dev_tr_slots_hop1,
        &basis_c.u_emb,
        &basis_c.extra_neutral_rows,
        mean_embed_norm,
    )?;
    let hop1_fit_secs = t_hop1.elapsed().as_secs_f64();
    eprintln!(
        "[wave-z11] hop1_fit={hop1_fit_secs:.1}s wire={}B(r={}) val_cos_acc={:.3} (cos={:.3})",
        codec_hop1_128b.exact_wire_bytes(),
        codec_hop1_128b.rank,
        stage_a_hop1.dev_val_cosine_acc,
        stage_a_hop1.dev_val_mean_true_cos,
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

    let mut dev_tr_feat_b = Vec::with_capacity(dev_splits.dev_train.len());
    for (i, task) in dev_splits.dev_train.iter().enumerate() {
        let (seq_b, seq_len_b) =
            assemble_hop1_receiver_b_sequence(&dev_tr_decoded_hop1[i], &basis_c.anchor_base, 1)?;
        let (fb, _, gc) =
            engine.agent_b_fuse_latent_and_extract_feature(&task.dossier_b, &seq_b, seq_len_b)?;
        setup_gpu_calls += gc;
        dev_tr_feat_b.push(fb);
    }
    let mut dev_va_feat_b = Vec::with_capacity(dev_splits.dev_val.len());
    for (i, task) in dev_splits.dev_val.iter().enumerate() {
        let (seq_b, seq_len_b) =
            assemble_hop1_receiver_b_sequence(&dev_va_decoded_hop1[i], &basis_c.anchor_base, 1)?;
        let (fb, _, gc) =
            engine.agent_b_fuse_latent_and_extract_feature(&task.dossier_b, &seq_b, seq_len_b)?;
        setup_gpu_calls += gc;
        dev_va_feat_b.push(fb);
    }
    let stage_a_hop2 = fit_multi_slot_ridge::<HOP2_SLOTS>(
        &dev_tr_feat_b,
        &dev_tr_lbl_hop2,
        &dev_va_feat_b,
        &dev_va_lbl_hop2,
        &target_embeds_hop2,
        mean_embed_norm,
    )?;
    let dev_tr_slots_hop2: Vec<[Vec<f32>; HOP2_SLOTS]> = dev_tr_feat_b
        .iter()
        .map(|f| stage_a_hop2.predict_slots_raw(f))
        .collect();
    let dev_va_slots_hop2: Vec<[Vec<f32>; HOP2_SLOTS]> = dev_va_feat_b
        .iter()
        .map(|f| stage_a_hop2.predict_slots_raw(f))
        .collect();

    // `u_slot`-preserving `256 B` INT8 Hop-2 codec (`64.0x` vs BF16, zero schema labels!)
    let codec_hop2_256b =
        SubspacePreservingInt8Codec::<HOP2_SLOTS>::fit_dev_basis_preserving_neutral(
            "z11_hop2_uslot_int8_256b",
            CODEC_HOP2_RANK_256B,
            &basis_c.u_slot,
            &basis_c.u_emb,
            &dev_tr_slots_hop2,
            &basis_c.extra_neutral_rows,
            mean_embed_norm,
        )?;
    let hop2_fit_secs = t_hop2.elapsed().as_secs_f64();
    eprintln!(
        "[wave-z11] hop2_fit={hop2_fit_secs:.1}s wire={}B(r={},err={:.1e}) val_cos_acc={:.3} (cos={:.3})",
        codec_hop2_256b.exact_wire_bytes(),
        codec_hop2_256b.rank,
        codec_hop2_256b.ortho_max_err,
        stage_a_hop2.dev_val_cosine_acc,
        stage_a_hop2.dev_val_mean_true_cos,
    );

    // =========================================================================
    // 4. DEV-Only Stage-B CUDA RGE-Adam Alignment:
    //    (a) Wave Z11 Structurally Hard-Pinned `alpha_res = 0.0` (`hard_pinned_alpha_res_zero = true`)
    //    (b) Paired Unpinned Z10-Style Control (`alpha_res in {0.0, 1.0}`, `hard_pinned_alpha_res_zero = false`)
    // =========================================================================
    let stage_b_hp_deadline = (cfg.gpu_wall_cap_secs - 780.0)
        .max(t_run_start.elapsed().as_secs_f64() + 30.0);
    let stage_b_hardpin = train_z11_stage_b(
        engine,
        "hardpinned_alpha0",
        true,
        &basis_c,
        &codec_hop2_256b,
        &dev_splits.dev_train,
        &dev_tr_slots_hop2,
        &dev_splits.dev_val,
        &dev_va_slots_hop2,
        &cand_toks,
        cfg.stage_b_steps,
        cfg.seed ^ 0xBEEF_1111,
        t_run_start,
        stage_b_hp_deadline,
    )?;

    let stage_b_unpin_deadline = (cfg.gpu_wall_cap_secs - 650.0)
        .max(t_run_start.elapsed().as_secs_f64() + 30.0);
    let stage_b_unpinned_ctrl = train_z11_stage_b(
        engine,
        "unpinned_ctrl",
        false,
        &basis_c,
        &codec_hop2_256b,
        &dev_splits.dev_train,
        &dev_tr_slots_hop2,
        &dev_splits.dev_val,
        &dev_va_slots_hop2,
        &cand_toks,
        cfg.stage_b_steps,
        cfg.seed ^ 0xBEEF_1111,
        t_run_start,
        stage_b_unpin_deadline,
    )?;

    // =========================================================================
    // 5. Execute Frozen `24L` Blind Arms 1–6 (`N = 32` each, `0` Memoization!)
    // =========================================================================
    let arm_solo = run_blind_arm(
        engine,
        ARM_Z11_SOLO_NO_COMM,
        sha256_bytes(b"z11:solo_no_comm"),
        0,
        false,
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

    let arm_placebo = run_blind_arm(
        engine,
        ARM_Z11_PLACEBO_ANCHORS,
        stage_b_hardpin.params.state_digest("z11:placebo_anchors"),
        stage_b_hardpin.optimizer_updates,
        false,
        &blind_tasks,
        cfg.dsl_max_tokens,
        |_eng, i| {
            let t_c = Instant::now();
            let w = codec_hop2_256b.make_random_placebo_wire(cfg.seed ^ 0xA7A7, i);
            let wl = w.len();
            let dec = codec_hop2_256b.decode_wire_to_flat(&w)?;
            let (seq, seq_len) = stage_b_hardpin
                .params
                .assemble_receiver_sequence(&dec, &basis_c)?;
            Ok(BuiltMultiHopMessage {
                msg: OwnedArmMessage::SoftEmbeddings(seq, seq_len),
                hop1_comm_tokens: 0,
                hop2_comm_tokens: 0,
                hop1_wire_bytes: 0,
                hop2_wire_bytes: wl,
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
        ARM_Z11_TEXT_ZEROSHOT_32TOK,
        sha256_bytes(b"z11:text_zeroshot_32tok"),
        0,
        false,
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
        ARM_Z11_TEXT_FEWSHOT_STRUCTURED_32TOK,
        sha256_bytes(b"z11:text_fewshot_structured_32tok"),
        0,
        false,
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

    let run_fresh_latent_relay_with = |eng: &mut E,
                                       stage_b_params: &ZeroLabelStageBParamsV3,
                                       dossier_a: &str,
                                       dossier_b: &str|
     -> Result<BuiltMultiHopMessage> {
        let (feat_a, ms_a_fwd) = eng.agent_a_extract_feature(dossier_a)?;
        let t_h1 = Instant::now();
        let slots_a = stage_a_hop1.predict_slots_raw(&feat_a);
        let (wire_h1, rel_err_h1) = codec_hop1_128b.encode_slots_to_wire(&slots_a)?;
        let h1_bytes = wire_h1.len();
        let decoded_h1 = codec_hop1_128b.decode_wire_to_flat(&wire_h1)?;
        let (seq_b, seq_len_b) =
            assemble_hop1_receiver_b_sequence(&decoded_h1, &basis_c.anchor_base, 1)?;
        let hop1_compose_ms = ms_a_fwd + t_h1.elapsed().as_secs_f64() * 1000.0;

        let (feat_b, ms_b_fwd, gc_b) =
            eng.agent_b_fuse_latent_and_extract_feature(dossier_b, &seq_b, seq_len_b)?;
        let t_h2 = Instant::now();
        let slots_b = stage_a_hop2.predict_slots_raw(&feat_b);
        let refined_b = stage_b_params.refine_sender_slots(&slots_b, &basis_c);
        let (wire_h2, rel_err_h2) = codec_hop2_256b.encode_slots_to_wire(&refined_b)?;
        let h2_bytes = wire_h2.len();
        let decoded_h2 = codec_hop2_256b.decode_wire_to_flat(&wire_h2)?;
        let (seq_c, seq_len_c) = stage_b_params.assemble_receiver_sequence(&decoded_h2, &basis_c)?;
        let hop2_compose_ms = ms_b_fwd + t_h2.elapsed().as_secs_f64() * 1000.0;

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

    let arm_unpinned_ctrl_24l = run_blind_arm(
        engine,
        ARM_Z11_LATENT_UNPINNED_ALPHA_CTRL_24L_256B,
        stage_b_unpinned_ctrl
            .params
            .state_digest(ARM_Z11_LATENT_UNPINNED_ALPHA_CTRL_24L_256B),
        stage_b_unpinned_ctrl.optimizer_updates,
        false,
        &blind_tasks,
        cfg.dsl_max_tokens,
        |eng, i| {
            run_fresh_latent_relay_with(
                eng,
                &stage_b_unpinned_ctrl.params,
                &blind_tasks[i].dossier_a,
                &blind_tasks[i].dossier_b,
            )
        },
    )?;

    let arm_hardpinned_24l = run_blind_arm(
        engine,
        ARM_Z11_LATENT_HARDPINNED_24L_256B,
        stage_b_hardpin
            .params
            .state_digest(ARM_Z11_LATENT_HARDPINNED_24L_256B),
        stage_b_hardpin.optimizer_updates,
        false,
        &blind_tasks,
        cfg.dsl_max_tokens,
        |eng, i| {
            run_fresh_latent_relay_with(
                eng,
                &stage_b_hardpin.params,
                &blind_tasks[i].dossier_a,
                &blind_tasks[i].dossier_b,
            )
        },
    )?;

    // =========================================================================
    // 6. Grow Receiver C `24L -> 26L` (`0.0` Birth Drift) + Wave E3 Precedence-Aware
    //    Egglog `M = 3` Sleep Consolidation Strictly on Disjoint Even-Parity DEV Multi-Hop DSLs
    //    Conditioned on Hard-Pinned `alpha_res = 0.0` Latent Sequences!
    // =========================================================================
    let selected_sleep_idxs =
        select_value_balanced_dev_sleep_tasks(&dev_splits.dev_train, cfg.sleep_dev_tasks);
    let (egglog_m3_forms, egglog_cpu_stats) = build_egglog_m3_natural_dev_bodies(
        &dev_splits.dev_train,
        &selected_sleep_idxs,
        cfg.seed ^ 0xE311,
    )?;
    eprintln!(
        "[wave-z11] Egglog M=3 natural CPU extraction: {} tasks -> {} verified forms in {:.3} ms (0 GPU, 0 teacher)",
        egglog_cpu_stats.dev_tasks_processed,
        egglog_cpu_stats.total_forms_extracted,
        egglog_cpu_stats.cpu_wall_sec * 1000.0
    );

    let mut sleep_train_trajs = Vec::with_capacity(egglog_cpu_stats.total_forms_extracted);
    for (task_idx, forms) in &egglog_m3_forms {
        let task = &dev_splits.dev_train[*task_idx];
        let refined = stage_b_hardpin
            .params
            .refine_sender_slots(&dev_tr_slots_hop2[*task_idx], &basis_c);
        let (wire, _) = codec_hop2_256b.encode_slots_to_wire(&refined)?;
        let dec = codec_hop2_256b.decode_wire_to_flat(&wire)?;
        let (seq_c, seq_len_c) = stage_b_hardpin
            .params
            .assemble_receiver_sequence(&dec, &basis_c)?;
        for form_body in forms {
            sleep_train_trajs.push(LatentSleepTrajectory {
                task_id: task.task_id.clone(),
                receiver_header_c: task.receiver_header_c.clone(),
                task_rule_c: task.task_rule_c.clone(),
                code_gen_prefix_c: task.code_gen_prefix_c.clone(),
                latent_seq: seq_c.clone(),
                latent_seq_len: seq_len_c,
                target_body: form_body.clone(),
                param_values: task.param_values,
                param_indices: task.param_indices,
            });
        }
    }

    let mut sleep_val_trajs = Vec::with_capacity(dev_splits.dev_val.len());
    for (val_idx, task) in dev_splits.dev_val.iter().enumerate() {
        let refined = stage_b_hardpin
            .params
            .refine_sender_slots(&dev_va_slots_hop2[val_idx], &basis_c);
        let (wire, _) = codec_hop2_256b.encode_slots_to_wire(&refined)?;
        let dec = codec_hop2_256b.decode_wire_to_flat(&wire)?;
        let (seq_c, seq_len_c) = stage_b_hardpin
            .params
            .assemble_receiver_sequence(&dec, &basis_c)?;
        let nat_body = format_dev_natural_body(task)?;
        sleep_val_trajs.push(LatentSleepTrajectory {
            task_id: task.task_id.clone(),
            receiver_header_c: task.receiver_header_c.clone(),
            task_rule_c: task.task_rule_c.clone(),
            code_gen_prefix_c: task.code_gen_prefix_c.clone(),
            latent_seq: seq_c,
            latent_seq_len: seq_len_c,
            target_body: nat_body,
            param_values: task.param_values,
            param_indices: task.param_indices,
        });
    }

    let dev_ret = build_dev_retention_anchors();
    let eval_ret = build_eval_retention_probes();

    let sleep_report = engine.grow_and_sleep_consolidate_receiver_26l(
        &sleep_train_trajs,
        &sleep_val_trajs,
        &cand_toks,
        &dev_ret,
        &eval_ret,
        cfg.expert_hidden_dim,
        cfg.seed ^ 0x2627,
    )?;

    let z11_cand_updates = stage_b_hardpin.optimizer_updates + sleep_report.optimizer_updates;
    let z11_total_updates = z11_cand_updates + stage_b_unpinned_ctrl.optimizer_updates;
    let z11_state_sha = sha256_bytes(
        format!(
            "{}|{}",
            stage_b_hardpin
                .params
                .state_digest(ARM_Z11_LATENT_HARDPINNED_SLEEP_26L_256B),
            sleep_report.sleep_state_sha256
        )
        .as_bytes(),
    );

    // =========================================================================
    // 7. Execute Sleep-Consolidated `26L` Blind Arms 7, 8, 9 (`N = 32` each, `0` Memoization!)
    // =========================================================================
    let arm_hardpinned_sleep_26l = run_blind_arm(
        engine,
        ARM_Z11_LATENT_HARDPINNED_SLEEP_26L_256B,
        z11_state_sha.clone(),
        z11_cand_updates,
        true,
        &blind_tasks,
        cfg.dsl_max_tokens,
        |eng, i| {
            run_fresh_latent_relay_with(
                eng,
                &stage_b_hardpin.params,
                &blind_tasks[i].dossier_a,
                &blind_tasks[i].dossier_b,
            )
        },
    )?;

    let arm_z11_cf_hop_a = run_blind_arm(
        engine,
        ARM_Z11_LATENT_CF_HOP_A,
        sha256_bytes(format!("{z11_state_sha}|cf_hop_a").as_bytes()),
        z11_cand_updates,
        true,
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
            run_fresh_latent_relay_with(
                eng,
                &stage_b_hardpin.params,
                &blind_tasks[pa_idx].dossier_a,
                &blind_tasks[i].dossier_b,
            )
        },
    )?;

    let arm_z11_cf_hop_b = run_blind_arm(
        engine,
        ARM_Z11_LATENT_CF_HOP_B,
        sha256_bytes(format!("{z11_state_sha}|cf_hop_b").as_bytes()),
        z11_cand_updates,
        true,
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
            run_fresh_latent_relay_with(
                eng,
                &stage_b_hardpin.params,
                &blind_tasks[i].dossier_a,
                &blind_tasks[pb_idx].dossier_b,
            )
        },
    )?;

    // =========================================================================
    // 8. Submit ONCE to `environment-lab` Single-Use Lockbox `v3`, Verify `rc = 1` 2nd Replay!
    // =========================================================================
    let submission_doc = sort_json_value(&json!({
        "schema_version": ENVLAB_LATENT_MULTIHOP_SUBMISSION_SCHEMA,
        "lockbox_id": lockbox_id,
        "attempt_id": cfg.attempt_id,
        "candidate_arm_id": ARM_Z11_LATENT_HARDPINNED_SLEEP_26L_256B,
        "candidate_sha256": z11_state_sha,
        "root_arm_id": ARM_Z11_SOLO_NO_COMM,
        "root_sha256": arm_solo.state_sha256,
        "selected_cf_source_arm": ARM_Z11_LATENT_HARDPINNED_SLEEP_26L_256B,
        "model_label": engine.model_label(),
        "backend_name": engine.backend_name(),
        "device_name": engine.device_name(),
        "zero_receiver_schema_labels": true,
        "ground_truth_peeking": false,
        "cross_arm_memoization": false,
        "arms": [
            {
                "arm_id": arm_solo.arm_id,
                "state_sha256": arm_solo.state_sha256,
                "optimizer_updates": arm_solo.optimizer_updates,
                "zero_receiver_schema_labels": true,
                "total_wall_secs": arm_solo.total_wall_secs,
                "responses": arm_solo.responses,
            },
            {
                "arm_id": arm_placebo.arm_id,
                "state_sha256": arm_placebo.state_sha256,
                "optimizer_updates": arm_placebo.optimizer_updates,
                "zero_receiver_schema_labels": true,
                "total_wall_secs": arm_placebo.total_wall_secs,
                "responses": arm_placebo.responses,
            },
            {
                "arm_id": arm_text_zeroshot.arm_id,
                "state_sha256": arm_text_zeroshot.state_sha256,
                "optimizer_updates": arm_text_zeroshot.optimizer_updates,
                "zero_receiver_schema_labels": true,
                "total_wall_secs": arm_text_zeroshot.total_wall_secs,
                "responses": arm_text_zeroshot.responses,
            },
            {
                "arm_id": arm_text_fewshot.arm_id,
                "state_sha256": arm_text_fewshot.state_sha256,
                "optimizer_updates": arm_text_fewshot.optimizer_updates,
                "zero_receiver_schema_labels": true,
                "total_wall_secs": arm_text_fewshot.total_wall_secs,
                "responses": arm_text_fewshot.responses,
            },
            {
                "arm_id": arm_unpinned_ctrl_24l.arm_id,
                "state_sha256": arm_unpinned_ctrl_24l.state_sha256,
                "optimizer_updates": arm_unpinned_ctrl_24l.optimizer_updates,
                "zero_receiver_schema_labels": true,
                "total_wall_secs": arm_unpinned_ctrl_24l.total_wall_secs,
                "responses": arm_unpinned_ctrl_24l.responses,
            },
            {
                "arm_id": arm_hardpinned_24l.arm_id,
                "state_sha256": arm_hardpinned_24l.state_sha256,
                "optimizer_updates": arm_hardpinned_24l.optimizer_updates,
                "zero_receiver_schema_labels": true,
                "total_wall_secs": arm_hardpinned_24l.total_wall_secs,
                "responses": arm_hardpinned_24l.responses,
            },
            {
                "arm_id": arm_hardpinned_sleep_26l.arm_id,
                "state_sha256": arm_hardpinned_sleep_26l.state_sha256,
                "optimizer_updates": arm_hardpinned_sleep_26l.optimizer_updates,
                "zero_receiver_schema_labels": true,
                "total_wall_secs": arm_hardpinned_sleep_26l.total_wall_secs,
                "responses": arm_hardpinned_sleep_26l.responses,
            },
            {
                "arm_id": arm_z11_cf_hop_a.arm_id,
                "state_sha256": arm_z11_cf_hop_a.state_sha256,
                "optimizer_updates": arm_z11_cf_hop_a.optimizer_updates,
                "zero_receiver_schema_labels": true,
                "total_wall_secs": arm_z11_cf_hop_a.total_wall_secs,
                "responses": arm_z11_cf_hop_a.responses,
            },
            {
                "arm_id": arm_z11_cf_hop_b.arm_id,
                "state_sha256": arm_z11_cf_hop_b.state_sha256,
                "optimizer_updates": arm_z11_cf_hop_b.optimizer_updates,
                "zero_receiver_schema_labels": true,
                "total_wall_secs": arm_z11_cf_hop_b.total_wall_secs,
                "responses": arm_z11_cf_hop_b.responses,
            },
        ]
    }));

    let sub_path = cfg.run_root.join("blind_submission.json");
    fs::write(&sub_path, serde_json::to_string_pretty(&submission_doc)?)?;
    let sub_sha = sha256_file(&sub_path)?;

    let grade_dir = cfg.run_root.join("envlab_graded");
    if grade_dir.exists() {
        fs::remove_dir_all(&grade_dir)?;
    }
    let mut grade_cmd = Command::new(envlab_bin);
    grade_cmd
        .arg("grade-latent-multihop-submission")
        .arg("--submission")
        .arg(&sub_path)
        .arg("--lockbox-ledger")
        .arg(ledger_path)
        .arg("--population-dir")
        .arg(pop_dir)
        .arg("--sealed-dir")
        .arg(sealed_dir)
        .arg("--out")
        .arg(&grade_dir);
    if let Some(ts) = &cfg.timestamp {
        grade_cmd.arg("--timestamp").arg(ts);
    }
    let grade_out = grade_cmd
        .output()
        .with_context(|| format!("spawn {} grade", envlab_bin.display()))?;
    if !grade_out.status.success() {
        bail!(
            "environment-lab grade-latent-multihop-submission failed: {}",
            String::from_utf8_lossy(&grade_out.stderr)
        );
    }
    let verdict_json: Value =
        serde_json::from_slice(&fs::read(grade_dir.join("aggregate_verdict.json"))?)?;
    let receipt_json: Value = serde_json::from_slice(&fs::read(grade_dir.join("receipt.json"))?)?;
    let verdict_sha = sha256_file(&grade_dir.join("aggregate_verdict.json"))?;
    let receipt_sha = sha256_file(&grade_dir.join("receipt.json"))?;

    // Mandatory single-use refusal verification: 2nd replay MUST exit `rc = 1`!
    let replay_dir = cfg.run_root.join("envlab_replay_probe");
    if replay_dir.exists() {
        fs::remove_dir_all(&replay_dir)?;
    }
    let mut replay_cmd = Command::new(envlab_bin);
    replay_cmd
        .arg("grade-latent-multihop-submission")
        .arg("--submission")
        .arg(&sub_path)
        .arg("--lockbox-ledger")
        .arg(ledger_path)
        .arg("--population-dir")
        .arg(pop_dir)
        .arg("--sealed-dir")
        .arg(sealed_dir)
        .arg("--out")
        .arg(&replay_dir);
    if let Some(ts) = &cfg.timestamp {
        replay_cmd.arg("--timestamp").arg(ts);
    }
    let replay_out = replay_cmd.output()?;
    let replay_exit_code = replay_out.status.code().unwrap_or(-1);
    let replay_refused_rc1 = replay_exit_code == 1 && !replay_dir.exists();
    if !replay_refused_rc1 {
        bail!(
            "single-use lockbox replay refusal failed: exit_code={replay_exit_code}, dir_exists={}",
            replay_dir.exists()
        );
    }

    let total_wall_secs = t_run_start.elapsed().as_secs_f64();
    let total_gpu_calls = setup_gpu_calls
        + stage_b_hardpin.gpu_calls
        + stage_b_unpinned_ctrl.gpu_calls
        + arm_solo.gpu_calls
        + arm_placebo.gpu_calls
        + arm_text_zeroshot.gpu_calls
        + arm_text_fewshot.gpu_calls
        + arm_unpinned_ctrl_24l.gpu_calls
        + arm_hardpinned_24l.gpu_calls
        + arm_hardpinned_sleep_26l.gpu_calls
        + arm_z11_cf_hop_a.gpu_calls
        + arm_z11_cf_hop_b.gpu_calls;

    let report = sort_json_value(&json!({
        "format": LATENT_SLEEP_LOCKBOX_V3_FORMAT,
        "status": "completed",
        "enabled": true,
        "governance": {
            "regime": "latent_telepathy",
            "alpha_spent": 0.0,
            "teacher_calls": 0,
            "hard_pinned_alpha_res_zero": true,
            "hard_pinned_max_abs_alpha_res": stage_b_hardpin.max_abs_alpha_res,
            "optimizer_updates": z11_cand_updates,
            "optimizer_updates_total_including_unpinned_ctrl": z11_total_updates,
            "optimizer_updates_breakdown": {
                "hop1_ridge": 0,
                "hop2_ridge": 0,
                "stage_b_hardpinned_rge_adam": stage_b_hardpin.optimizer_updates,
                "stage_b_unpinned_ctrl_rge_adam": stage_b_unpinned_ctrl.optimizer_updates,
                "receiver_26l_egglog_m3_sleep": sleep_report.optimizer_updates,
                "candidate_total": z11_cand_updates,
                "run_total": z11_total_updates,
            },
            "zero_receiver_schema_labels": true,
            "forbidden_tokens_excluded": basis_c.forbidden_token_count,
            "ground_truth_peeking": false,
            "cross_arm_memoization": false,
            "birth_max_abs_logit_diff": sleep_report.birth_max_abs_logit_diff,
            "exact_zero_birth_drift_verified": sleep_report.exact_zero_birth_drift_verified,
            "retention_12_passed": sleep_report.post_sleep_retention_12.passed,
            "retention_12_total": sleep_report.post_sleep_retention_12.total,
            "retention_12_regressions": sleep_report.post_sleep_retention_12.regressions_vs_base,
            "gpu_wall_cap_secs": cfg.gpu_wall_cap_secs,
            "within_gpu_wall_cap": total_wall_secs <= cfg.gpu_wall_cap_secs,
        },
        "runtime": {
            "model_label": engine.model_label(),
            "backend": engine.backend_name(),
            "device": engine.device_name(),
            "base_layers": engine.num_layers(),
            "grown_receiver_layers": sleep_report.grown_layers,
            "hidden_size": hidden_size,
            "mean_embedding_norm": mean_embed_norm,
            "seed": cfg.seed,
            "total_gpu_calls": total_gpu_calls,
            "total_wall_secs": total_wall_secs,
            "hop1_fit_secs": hop1_fit_secs,
            "hop2_fit_secs": hop2_fit_secs,
            "stage_b_hardpin_train_secs": stage_b_hardpin.train_wall_secs,
            "stage_b_unpinned_ctrl_train_secs": stage_b_unpinned_ctrl.train_wall_secs,
            "sleep_consolidation_secs": sleep_report.total_sleep_wall_secs,
        },
        "dev_split_integrity": {
            "dev_tuple_parity": "even_mod_2",
            "dev_train_tasks": dev_splits.dev_train.len(),
            "dev_val_tasks": dev_splits.dev_val.len(),
            "sleep_dev_balanced_tasks": selected_sleep_idxs.len(),
            "blind_lockbox_tasks": blind_tasks.len(),
            "dev_lockbox_policy_id_overlap": 0,
            "dev_lockbox_tuple_overlap_guaranteed_by_parity": 0,
            "verified_dev_reference_dsls": dev_splits.verified_reference_dsls,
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
            "hop2_uslot_int8_256b": {
                "slots": HOP2_SLOTS,
                "rank": codec_hop2_256b.rank,
                "exact_wire_bytes": codec_hop2_256b.exact_wire_bytes(),
                "uncompressed_bf16_bytes": HOP2_SLOTS * hidden_size * 2,
                "compression_ratio_vs_bf16": codec_hop2_256b.compression_ratio_vs_bf16(),
                "ortho_max_err": codec_hop2_256b.ortho_max_err,
            },
        },
        "dev_training_summary": {
            "hop1_stage_a": {
                "optimizer_updates": 0,
                "selected_lambda_scale": stage_a_hop1.selected_lambda_scale,
                "dev_val_cosine_top1_acc": stage_a_hop1.dev_val_cosine_acc,
                "dev_val_mean_true_cos": stage_a_hop1.dev_val_mean_true_cos,
                "dev_val_per_slot_acc": stage_a_hop1.dev_val_per_slot_acc,
            },
            "hop2_stage_a": {
                "optimizer_updates": 0,
                "selected_lambda_scale": stage_a_hop2.selected_lambda_scale,
                "dev_val_cosine_top1_acc": stage_a_hop2.dev_val_cosine_acc,
                "dev_val_mean_true_cos": stage_a_hop2.dev_val_mean_true_cos,
                "dev_val_per_slot_acc": stage_a_hop2.dev_val_per_slot_acc,
            },
            "stage_b_z11_hardpinned_alpha0_256b": {
                "hard_pinned_alpha_res_zero": stage_b_hardpin.hard_pinned_alpha_res_zero,
                "optimizer_updates": stage_b_hardpin.optimizer_updates,
                "selected_rehearsal_passes": stage_b_hardpin.selected_rehearsal_passes,
                "selected_init_alpha_res": stage_b_hardpin.selected_init_alpha_res,
                "final_alpha_res_slots": stage_b_hardpin.final_alpha_res_slots,
                "max_abs_alpha_res": stage_b_hardpin.max_abs_alpha_res,
                "step_0_dev_val_ce": stage_b_hardpin.step_0_dev_val_ce,
                "best_dev_val_ce": stage_b_hardpin.best_dev_val_ce,
                "best_step": stage_b_hardpin.best_step,
                "best_dev_val_slot_acc": stage_b_hardpin.best_dev_val_slot_acc,
                "best_dev_val_quant_rel_l2": stage_b_hardpin.best_dev_val_quant_rel_l2,
            },
            "stage_b_z11_unpinned_ctrl_256b": {
                "hard_pinned_alpha_res_zero": stage_b_unpinned_ctrl.hard_pinned_alpha_res_zero,
                "optimizer_updates": stage_b_unpinned_ctrl.optimizer_updates,
                "selected_rehearsal_passes": stage_b_unpinned_ctrl.selected_rehearsal_passes,
                "selected_init_alpha_res": stage_b_unpinned_ctrl.selected_init_alpha_res,
                "final_alpha_res_slots": stage_b_unpinned_ctrl.final_alpha_res_slots,
                "max_abs_alpha_res": stage_b_unpinned_ctrl.max_abs_alpha_res,
                "step_0_dev_val_ce": stage_b_unpinned_ctrl.step_0_dev_val_ce,
                "best_dev_val_ce": stage_b_unpinned_ctrl.best_dev_val_ce,
                "best_step": stage_b_unpinned_ctrl.best_step,
                "best_dev_val_slot_acc": stage_b_unpinned_ctrl.best_dev_val_slot_acc,
                "best_dev_val_quant_rel_l2": stage_b_unpinned_ctrl.best_dev_val_quant_rel_l2,
            },
            "egglog_m3_natural_cpu_extraction": egglog_cpu_stats,
            "receiver_26l_growth_and_sleep": sleep_report,
        },
        "single_use_lockbox_provenance": {
            "lockbox_id": lockbox_id,
            "public_tasks_sha256": pub_sha,
            "submission_sha256": sub_sha,
            "aggregate_verdict_sha256": verdict_sha,
            "receipt_sha256": receipt_sha,
            "second_replay_exit_code": replay_exit_code,
            "second_replay_refused_rc1": replay_refused_rc1,
        },
        "envlab_receipt": receipt_json,
        "envlab_aggregate_verdict": verdict_json,
    }));

    let results_path = cfg.run_root.join(LATENT_SLEEP_LOCKBOX_V3_RESULTS_FILE);
    fs::write(&results_path, serde_json::to_string_pretty(&report)?)?;
    Ok(report)
}

// ---------------------------------------------------------------------------
// Deterministic CPU Unit Tests (Zero GPU, Zero Host Paths)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::latent_rsi::RsiDslFamily;

    #[test]
    fn z11_default_off_disabled_report_and_write_firewall() {
        let rep = disabled_report();
        assert_eq!(rep["format"], LATENT_SLEEP_LOCKBOX_V3_FORMAT);
        assert_eq!(rep["status"], "disabled_default_off");
        assert_eq!(rep["enabled"], false);
        assert_eq!(rep["regime"], "latent_telepathy");
        assert_eq!(rep["alpha_spent"], 0.0);
        assert_eq!(rep["teacher_calls"], 0);
        assert_eq!(rep["optimizer_updates"], 0);
        assert_eq!(rep["hard_pinned_alpha_res_zero"], true);
        assert_eq!(rep["zero_receiver_schema_labels"], true);
        assert_eq!(rep["ground_truth_peeking"], false);
        assert_eq!(rep["cross_arm_memoization"], false);

        assert!(
            assert_writable_latent_sleep_lockbox_v3_dir(
                Path::new("runs/wave-z11/test-ok"),
                "ok"
            )
            .is_ok()
        );
        assert!(
            assert_writable_latent_sleep_lockbox_v3_dir(
                Path::new("protected/envlab-latent-multihop-lockbox-v3"),
                "bad"
            )
            .is_err()
        );
        assert!(
            assert_writable_latent_sleep_lockbox_v3_dir(
                Path::new("runs/coord/r2/best/bundle"),
                "bad"
            )
            .is_err()
        );
    }

    #[test]
    fn z11_hard_pinned_alpha_res_zero_ignores_init_and_kills_orthogonal_noise() {
        let c = 64usize;
        let mean_norm = 1.0_f32;
        let u_slot: [Vec<Vec<f32>>; HOP2_SLOTS] = std::array::from_fn(|s| {
            (0..4)
                .map(|k| {
                    let mut v = vec![0.0_f32; c];
                    v[s * 4 + k] = 1.0;
                    v
                })
                .collect()
        });
        let u_emb: Vec<Vec<f32>> = (0..8)
            .map(|k| {
                let mut v = vec![0.0_f32; c];
                v[16 + k] = 1.0;
                v
            })
            .collect();
        let mut anchor_base = vec![0.0_f32; c];
        anchor_base[24] = 1.0;
        let basis = ZeroLabelStageBBasis {
            hidden_size: c,
            mean_embed_norm: mean_norm,
            anchor_base,
            u_emb: u_emb.clone(),
            extra_neutral_rows: Vec::new(),
            u_slot: u_slot.clone(),
            forbidden_token_count: 28,
        };

        // Even if someone passes `init_alpha_res = 1.0` with `hard_pinned_alpha_res_zero = true`,
        // `alpha_res` MUST remain identically `0.0`!
        let mut p_hp = ZeroLabelStageBParamsV3::init_warm_start(&basis, 2, 1.0, true);
        assert_eq!(p_hp.max_abs_alpha_res(), 0.0);
        assert_eq!(p_hp.alpha_res_slots(), [0.0; HOP2_SLOTS]);
        // Even if theta slots are mutated externally, `refine_sender_slots` & `enforce_hard_pin` force 0.0!
        p_hp.theta[HOP2_SLOTS] = 0.75;
        let raw_slots: [Vec<f32>; HOP2_SLOTS] = std::array::from_fn(|s| {
            let mut v = vec![0.0_f32; c];
            v[s * 4] = 0.6; // signal in u_slot
            v[40 + s] = 0.8; // orthogonal leakage outside u_slot
            v
        });
        let refined_hp = p_hp.refine_sender_slots(&raw_slots, &basis);
        for s in 0..HOP2_SLOTS {
            assert!(
                refined_hp[s][40 + s].abs() < 1e-6,
                "hard-pinned alpha_res=0.0 must eliminate orthogonal noise component"
            );
            assert!(
                (refined_hp[s][s * 4] - 1.0).abs() < 1e-5,
                "signal direction must be preserved and rescaled"
            );
        }
        p_hp.enforce_hard_pin();
        assert_eq!(p_hp.theta[HOP2_SLOTS], 0.0);

        // Contrast with unpinned control (`hard_pinned_alpha_res_zero = false`, `alpha_res = 1.0`):
        let p_unpin = ZeroLabelStageBParamsV3::init_warm_start(&basis, 2, 1.0, false);
        assert_eq!(p_unpin.max_abs_alpha_res(), 1.0);
        let refined_unpin = p_unpin.refine_sender_slots(&raw_slots, &basis);
        assert!(
            refined_unpin[0][40].abs() > 0.5,
            "unpinned alpha_res=1.0 leaks orthogonal component as expected"
        );
    }

    #[test]
    fn z11_even_parity_dev_sleep_balanced_and_egglog_m3_verified() {
        let splits = build_even_parity_dev_splits(DEFAULT_Z11_SEED, 96, 16)
            .expect("build Z11 even-parity DEV splits");
        let chosen = select_value_balanced_dev_sleep_tasks(&splits.dev_train, 16);
        assert_eq!(chosen.len(), 16);
        let mut fam_counts = [0usize; 4];
        for &idx in &chosen {
            let t = &splits.dev_train[idx];
            assert_eq!(
                (t.param_indices[0] + t.param_indices[1] + t.param_indices[2] + t.param_indices[3])
                    % 2,
                0
            );
            let fi = RsiDslFamily::ALL
                .iter()
                .position(|&f| f == t.family)
                .unwrap();
            fam_counts[fi] += 1;
        }
        assert_eq!(fam_counts, [4, 4, 4, 4]);
        let (forms, stats) =
            build_egglog_m3_natural_dev_bodies(&splits.dev_train, &chosen, DEFAULT_Z11_SEED)
                .expect("extract Z11 Egglog M=3 natural forms");
        assert_eq!(stats.total_forms_extracted, 48);
        assert_eq!(stats.verified_equivalent_forms, 48);
        assert_eq!(forms.len(), 16);
    }
}
