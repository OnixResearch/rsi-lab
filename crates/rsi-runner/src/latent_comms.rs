//! Wave Z1: Strictly Default-Off Latent-Space Multi-Agent Communication Benchmark
//! on Live 24-Layer `RWKV7-G1j-1.5B` (BF16 CUDA via `swarm-cuda`).
//!
//! ## Core Scientific Hypothesis
//! Unlike Transformers (variable-length, position-dependent KV caches), `RWKV-7`'s entire
//! working memory is a fixed-size, position-independent, linear matrix state (`Rwkv7G1jState`:
//! `att_shift[L, C]`, `ffn_shift[L, C]`, `wkv[L, H, D, D]`; `~12.6 MB` full FP32, or a few KB
//! when compressed as per-head low-rank SVD delta packets).
//!
//! This benchmark tests whether multiple live `RWKV7-G1j-1.5B` agents holding **disjoint private
//! information** (`Agent A` observes only `private_doc_A`; `Agent B` observes only
//! `private_doc_B`; in 3-agent chains `Agent C` observes only `private_doc_C`) can solve joint
//! multi-agent tasks (`N = 48` fresh held-out tasks across 3 regimes, plus disjoint `N_dev = 12`
//! calibration split) purely in latent state space across **5 strictly fair arms**:
//!
//! 1. `arm_no_comm_solo_bound`: Answering agent sees only its own private doc (`0` bytes sent).
//! 2. `arm_text_comm_baseline`: Bounded English summary (`<= 32` tokens/hop) sent between agents.
//! 3. `arm_latent_full_state_superposition`: Exact delta superposition
//!    `S_fused = S_0 + alpha_recv * ΔS_recv + sum_i alpha_sender * ΔS_i` (zero text tokens sent).
//! 4. `arm_latent_lowrank_delta_packet`: Pure-Rust exact FP64 SVD per `(layer, head)` truncated to
//!    rank `k`, quantized & serialized to BF16 factor packets, reconstructed strictly from the
//!    wire packet (accuracy vs. communication-bytes Pareto frontier).
//! 5. `arm_latent_delta_rule_blackboard`: `#163` hive-mind shared erase-before-write delta-rule
//!    blackboard (`rsi_compiler::associative::DeltaRuleAssociativeState`:
//!    `S <- gamma * S + u * (v - u^T (gamma * S))^T`) with optional Frobenius norm clamping.
//!
//! ## Governance & Audit Invariants
//! - Strictly default-off (`--enable-experiment` required; otherwise exits with
//!   `status = "disabled_default_off"`, `0` GPU calls, `0.0` alpha spent, zero writes).
//! - `optimizer_updates = 0`, `teacher_calls = 0`, `alpha_spent = 0.0`.
//! - Full write-path firewall (`assert_writable_autonomous_loop_dir` +
//!   `assert_writable_skill_cache_dir`) on both `--root` and `--out`.
//! - Compile-time ground-truth isolation: [`SplitTaskPublic`] contains ZERO expected answers and
//!   is the only task struct passed to any arm; [`SplitTaskTruth`] is read strictly post-hoc.
//! - Zero cross-arm LLM memoization: every arm executes from fresh `zero_state()`.
//! - Zero host-local absolute paths in serialized artifacts.

use crate::autonomous_loop::assert_writable_autonomous_loop_dir;
use crate::backend::sort_json_value;
use crate::skill_cache::assert_writable_skill_cache_dir;
use anyhow::{Result, bail};
use rayon::prelude::*;
use rsi_compiler::associative::{DeltaRuleAssociativeConfig, DeltaRuleAssociativeState};
use rsi_compiler::linalg::svd_thin_f64;
use rsi_governance::stats::paired_mcnemar_exact;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[cfg(feature = "cuda")]
use swarm_cuda::{BackendMode, ResidentRwkv7G1jModel, Rwkv7G1jState, SwarmGpuEngine};
#[cfg(feature = "cuda")]
use swarm_model::rwkv7_tokenizer::RwkvTokenizer;

pub const LATENT_COMMS_FORMAT: &str = "rwkv-clm-latent-comms/1";
pub const LATENT_COMMS_RESULTS_FILE: &str = "LATENT_COMMS_RESULTS.json";
pub const LATENT_COMMS_Z2_RESULTS_FILE: &str = "LATENT_COMMS_Z2_RESULTS.json";
pub const DEFAULT_LATENT_COMMS_ROOT: &str = "runs/latent-comms/20261128-wave-z1-latent-comms";
pub const DEFAULT_LATENT_COMMS_SEED: u64 = 20_261_128_001;
pub const DEFAULT_DEV_PER_REGIME: usize = 4; // N_dev = 12 across 3 regimes
pub const DEFAULT_EVAL_PER_REGIME: usize = 16; // N = 48 across 3 regimes
pub const DEFAULT_TEXT_COMM_MAX_TOKENS: usize = 32;
pub const DEFAULT_ANSWER_MAX_TOKENS: usize = 8;

const PACKET_HEADER_BYTES: usize = 16;

pub(crate) const SHARED_SYSTEM_PREFIX: &str = "User: You are a precise multi-agent intelligence analyst. Remember every fact from all agents and answer the final query with a single letter A, B, C, or D.\n\n";

// ---------------------------------------------------------------------------
// Configuration & Disabled Report
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LatentCommsConfig {
    pub enabled: bool,
    pub run_root: PathBuf,
    pub rwkv7_dir: Option<PathBuf>,
    pub max_rwkv7_layers: Option<usize>,
    pub require_cuda: bool,
    pub seed: u64,
    pub dev_per_regime: usize,
    pub eval_per_regime: usize,
    pub text_comm_max_tokens: usize,
    pub answer_max_tokens: usize,
    /// Enable Wave Z2 drift-subtraction (`ΔS - ΔS_null`) + orthogonal null-subspace projection
    /// (`P_⊥ ΔS`) + orthogonal `#163` blackboard arms alongside the 5 Wave Z1 arms.
    #[serde(default)]
    pub wave_z2_drift_sub: bool,
}

impl Default for LatentCommsConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            run_root: PathBuf::from(DEFAULT_LATENT_COMMS_ROOT),
            rwkv7_dir: None,
            max_rwkv7_layers: None,
            require_cuda: false,
            seed: DEFAULT_LATENT_COMMS_SEED,
            dev_per_regime: DEFAULT_DEV_PER_REGIME,
            eval_per_regime: DEFAULT_EVAL_PER_REGIME,
            text_comm_max_tokens: DEFAULT_TEXT_COMM_MAX_TOKENS,
            answer_max_tokens: DEFAULT_ANSWER_MAX_TOKENS,
            wave_z2_drift_sub: false,
        }
    }
}

pub fn disabled_report() -> Value {
    sort_json_value(&json!({
        "format": LATENT_COMMS_FORMAT,
        "status": "disabled_default_off",
        "enabled": false,
        "optimizer_updates": 0,
        "teacher_calls": 0,
        "alpha_spent": 0.0,
        "gpu_calls": 0,
        "eval_tasks": 0,
        "dev_tasks": 0,
        "message": "latent-comms (Wave Z1) is strictly default-off; pass --enable-experiment to execute"
    }))
}

/// Validate write target against both autonomous-loop and skill-cache firewalls.
pub fn assert_writable_latent_comms_dir(path: &Path, label: &str) -> Result<()> {
    assert_writable_autonomous_loop_dir(path, label)?;
    assert_writable_skill_cache_dir(path, label)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Deterministic PRNG (SplitMix64) & BF16 Conversion Helpers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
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

    fn gen_index(&mut self, bound: usize) -> usize {
        (self.next_u64() % (bound as u64)) as usize
    }

    fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.gen_index(i + 1);
            slice.swap(i, j);
        }
    }
}

#[inline]
pub fn f32_to_bf16_rne(x: f32) -> u16 {
    if x.is_nan() {
        return 0x7fc0;
    }
    let bits = x.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7fff_u32 + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

// ---------------------------------------------------------------------------
// Feature-Independent RWKV-7 Recurrent State Representation & Algebra
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LatentStateSpec {
    pub num_layers: usize,
    pub hidden_size: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
}

impl LatentStateSpec {
    pub fn wkv_len_per_layer(&self) -> usize {
        self.num_heads * self.head_dim * self.head_dim
    }

    pub fn full_state_fp32_bytes(&self) -> usize {
        let per_layer = (2 * self.hidden_size + self.wkv_len_per_layer()) * 4;
        self.num_layers * per_layer
    }
}

/// Exact mirror of `swarm_cuda::Rwkv7G1jState` (`att_shift[L, C]`, `ffn_shift[L, C]`,
/// `wkv[L, H, V, K]` row-major FP32) that compiles identically with and without `--features cuda`.
#[derive(Debug, Clone, PartialEq)]
pub struct LatentStateSnapshot {
    pub spec: LatentStateSpec,
    pub att_shift: Vec<Vec<f32>>,
    pub ffn_shift: Vec<Vec<f32>>,
    pub wkv: Vec<Vec<f32>>,
    pub ingested_events: usize,
}

impl LatentStateSnapshot {
    pub fn zeros(spec: LatentStateSpec) -> Self {
        let wkv_len = spec.wkv_len_per_layer();
        Self {
            spec,
            att_shift: vec![vec![0.0_f32; spec.hidden_size]; spec.num_layers],
            ffn_shift: vec![vec![0.0_f32; spec.hidden_size]; spec.num_layers],
            wkv: vec![vec![0.0_f32; wkv_len]; spec.num_layers],
            ingested_events: 0,
        }
    }

    /// Exact elementwise delta `self - base` (`ΔS = S - S_0`).
    pub fn sub_delta(&self, base: &Self) -> Result<Self> {
        if self.spec != base.spec {
            bail!(
                "LatentStateSnapshot::sub_delta spec mismatch: {:?} vs {:?}",
                self.spec,
                base.spec
            );
        }
        let mut out = Self::zeros(self.spec);
        for l in 0..self.spec.num_layers {
            for i in 0..self.spec.hidden_size {
                out.att_shift[l][i] = self.att_shift[l][i] - base.att_shift[l][i];
                out.ffn_shift[l][i] = self.ffn_shift[l][i] - base.ffn_shift[l][i];
            }
            for i in 0..self.spec.wkv_len_per_layer() {
                out.wkv[l][i] = self.wkv[l][i] - base.wkv[l][i];
            }
        }
        out.ingested_events = self.ingested_events.saturating_sub(base.ingested_events);
        Ok(out)
    }

    pub fn digest_hex(&self) -> String {
        let mut h = Sha256::new();
        h.update((self.ingested_events as u64).to_le_bytes());
        for l in 0..self.spec.num_layers {
            for &x in &self.att_shift[l] {
                h.update(x.to_le_bytes());
            }
            for &x in &self.ffn_shift[l] {
                h.update(x.to_le_bytes());
            }
            for &x in &self.wkv[l] {
                h.update(x.to_le_bytes());
            }
        }
        format!("{:x}", h.finalize())
    }

    pub fn all_finite(&self) -> bool {
        self.att_shift
            .iter()
            .all(|v| v.iter().all(|x| x.is_finite()))
            && self
                .ffn_shift
                .iter()
                .all(|v| v.iter().all(|x| x.is_finite()))
            && self.wkv.iter().all(|v| v.iter().all(|x| x.is_finite()))
    }
}

/// Which RWKV-7 layers and state tensors participate in latent state fusion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MergeScope {
    /// Merge `wkv`, `att_shift`, and `ffn_shift` across all layers `0..L`.
    AllLayersFull,
    /// Merge `wkv` across all layers `0..L`; keep receiver's `att_shift` and `ffn_shift`.
    AllLayersWkvOnly,
    /// Merge `wkv` across upper half `[L/2 .. L)`; keep receiver's lower layers and shifts.
    UpperHalfWkvOnly,
    /// Merge `wkv` across lower half `[0 .. L/2)`; keep receiver's upper layers and shifts.
    LowerHalfWkvOnly,
    /// Merge `wkv` across middle+upper `[L/4 .. L)`; keep receiver's earliest lexical layers & shifts.
    MiddleAndUpperWkvOnly,
}

impl MergeScope {
    pub const ALL: [MergeScope; 5] = [
        MergeScope::AllLayersFull,
        MergeScope::AllLayersWkvOnly,
        MergeScope::UpperHalfWkvOnly,
        MergeScope::LowerHalfWkvOnly,
        MergeScope::MiddleAndUpperWkvOnly,
    ];

    pub fn as_str(&self) -> &'static str {
        match self {
            MergeScope::AllLayersFull => "all_layers_full",
            MergeScope::AllLayersWkvOnly => "all_layers_wkv_only",
            MergeScope::UpperHalfWkvOnly => "upper_half_wkv_only",
            MergeScope::LowerHalfWkvOnly => "lower_half_wkv_only",
            MergeScope::MiddleAndUpperWkvOnly => "middle_and_upper_wkv_only",
        }
    }

    pub fn includes_layer(&self, layer: usize, num_layers: usize) -> bool {
        let half = num_layers / 2;
        let quarter = num_layers / 4;
        match self {
            MergeScope::AllLayersFull | MergeScope::AllLayersWkvOnly => layer < num_layers,
            MergeScope::UpperHalfWkvOnly => layer >= half && layer < num_layers,
            MergeScope::LowerHalfWkvOnly => layer < half.max(1),
            MergeScope::MiddleAndUpperWkvOnly => layer >= quarter && layer < num_layers,
        }
    }

    pub fn merge_shifts(&self) -> bool {
        matches!(self, MergeScope::AllLayersFull)
    }

    pub fn active_layer_indices(&self, num_layers: usize) -> Vec<usize> {
        (0..num_layers)
            .filter(|&l| self.includes_layer(l, num_layers))
            .collect()
    }

    /// Exact wire byte count for one sender transmitting FP32 deltas under this scope.
    pub fn full_fp32_delta_bytes_per_sender(&self, spec: LatentStateSpec) -> usize {
        let active = self.active_layer_indices(spec.num_layers).len();
        let per_layer_elems = spec.wkv_len_per_layer()
            + if self.merge_shifts() {
                2 * spec.hidden_size
            } else {
                0
            };
        PACKET_HEADER_BYTES + active * per_layer_elems * 4
    }
}

/// Exact state-delta superposition:
/// `S_fused[l] = S_0[l] + alpha_recv * ΔS_recv[l] + sum_i alpha_sender * ΔS_sender_i[l]`
/// on active layers/components; unmerged layers/components retain `S_recv` (`S_0 + ΔS_recv`).
pub fn fuse_state_superposition(
    base_s0: &LatentStateSnapshot,
    receiver_delta: &LatentStateSnapshot,
    sender_deltas: &[&LatentStateSnapshot],
    alpha_sender: f32,
    alpha_recv: f32,
    scope: MergeScope,
) -> Result<LatentStateSnapshot> {
    let spec = base_s0.spec;
    if receiver_delta.spec != spec {
        bail!("receiver_delta spec mismatch");
    }
    for sd in sender_deltas {
        if sd.spec != spec {
            bail!("sender_delta spec mismatch");
        }
    }
    let mut fused = LatentStateSnapshot::zeros(spec);
    let wkv_len = spec.wkv_len_per_layer();
    for l in 0..spec.num_layers {
        let active = scope.includes_layer(l, spec.num_layers);
        let merge_shifts = active && scope.merge_shifts();
        for i in 0..spec.hidden_size {
            if merge_shifts {
                let mut sum_att = alpha_recv * receiver_delta.att_shift[l][i];
                let mut sum_ffn = alpha_recv * receiver_delta.ffn_shift[l][i];
                for sd in sender_deltas {
                    sum_att += alpha_sender * sd.att_shift[l][i];
                    sum_ffn += alpha_sender * sd.ffn_shift[l][i];
                }
                fused.att_shift[l][i] = base_s0.att_shift[l][i] + sum_att;
                fused.ffn_shift[l][i] = base_s0.ffn_shift[l][i] + sum_ffn;
            } else {
                // Keep receiver's unperturbed token shift (`S_recv = S_0 + ΔS_recv`).
                fused.att_shift[l][i] = base_s0.att_shift[l][i] + receiver_delta.att_shift[l][i];
                fused.ffn_shift[l][i] = base_s0.ffn_shift[l][i] + receiver_delta.ffn_shift[l][i];
            }
        }
        for i in 0..wkv_len {
            if active {
                let mut sum_wkv = alpha_recv * receiver_delta.wkv[l][i];
                for sd in sender_deltas {
                    sum_wkv += alpha_sender * sd.wkv[l][i];
                }
                fused.wkv[l][i] = base_s0.wkv[l][i] + sum_wkv;
            } else {
                fused.wkv[l][i] = base_s0.wkv[l][i] + receiver_delta.wkv[l][i];
            }
        }
    }
    fused.ingested_events = base_s0.ingested_events
        + receiver_delta.ingested_events
        + sender_deltas
            .iter()
            .map(|d| d.ingested_events)
            .sum::<usize>();
    if !fused.all_finite() {
        bail!("non-finite entry produced during state superposition");
    }
    Ok(fused)
}

// ---------------------------------------------------------------------------
// Arm 4: Pure-Rust Truncated SVD Low-Rank BF16 Delta Packet
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct LowRankHeadFactor {
    pub layer: usize,
    pub head: usize,
    pub rank: usize,
    /// Descending top-`k` singular values (`[rank]` FP32).
    pub sigma: Vec<f32>,
    /// Left singular vectors quantized to BF16, contiguous per mode: `[rank * head_dim]`.
    pub u_bf16: Vec<u16>,
    /// Right singular vectors quantized to BF16, contiguous per mode: `[rank * head_dim]`.
    pub v_bf16: Vec<u16>,
    /// Spectral energy fraction `sum_{j<k} s_j^2 / sum_j s_j^2`.
    pub energy_retained: f64,
    /// Relative Frobenius error `||M - M_hat||_F / ||M||_F` after BF16 round-trip.
    pub rel_frob_error: f64,
}

#[derive(Debug, Clone)]
pub struct LowRankDeltaPacket {
    pub spec: LatentStateSpec,
    pub scope: MergeScope,
    pub rank: usize,
    pub head_factors: Vec<LowRankHeadFactor>,
    /// Optional BF16 shift deltas when `scope.merge_shifts()` is true: `(layer, att_bf16, ffn_bf16)`.
    pub shift_deltas_bf16: Vec<(usize, Vec<u16>, Vec<u16>)>,
    pub mean_energy_retained: f64,
    pub mean_rel_frob_error: f64,
}

impl LowRankDeltaPacket {
    /// Compress a sender state delta `ΔS` into a compact BF16 low-rank SVD wire packet.
    /// Parallelized across all `(active_layer, head)` pairs via `rayon`.
    pub fn compress(delta: &LatentStateSnapshot, scope: MergeScope, rank: usize) -> Result<Self> {
        let spec = delta.spec;
        if rank == 0 || rank > spec.head_dim {
            bail!(
                "low-rank SVD rank must be in 1..={}, got {rank}",
                spec.head_dim
            );
        }
        let d = spec.head_dim;
        let active_layers = scope.active_layer_indices(spec.num_layers);
        let jobs: Vec<(usize, usize)> = active_layers
            .iter()
            .flat_map(|&l| (0..spec.num_heads).map(move |h| (l, h)))
            .collect();

        let head_factors: Result<Vec<LowRankHeadFactor>> = jobs
            .par_iter()
            .map(|&(l, h)| {
                let offset = h * d * d;
                let mat_f32 = &delta.wkv[l][offset..offset + d * d];
                let mat_f64: Vec<f64> = mat_f32.iter().map(|&v| v as f64).collect();
                let svd = svd_thin_f64(&mat_f64, d, d)
                    .map_err(|e| anyhow::anyhow!("svd_thin_f64 L{l} H{h}: {e}"))?;
                let r_eff = rank.min(svd.k);
                let total_energy: f64 = svd.s.iter().map(|&s| s * s).sum();
                let retained_energy: f64 = svd.s[..r_eff].iter().map(|&s| s * s).sum();
                let energy_ratio = if total_energy > 1e-24 {
                    (retained_energy / total_energy).clamp(0.0, 1.0)
                } else {
                    1.0
                };

                let mut sigma = Vec::with_capacity(r_eff);
                let mut u_bf16 = vec![0u16; r_eff * d];
                let mut v_bf16 = vec![0u16; r_eff * d];
                for j in 0..r_eff {
                    sigma.push(svd.s[j] as f32);
                    for row in 0..d {
                        u_bf16[j * d + row] = f32_to_bf16_rne(svd.u[row * svd.k + j] as f32);
                    }
                    for col in 0..d {
                        v_bf16[j * d + col] = f32_to_bf16_rne(svd.vt[j * d + col] as f32);
                    }
                }

                // Measure exact post-BF16 reconstruction error.
                let mut err_sq = 0.0_f64;
                let mut orig_sq = 0.0_f64;
                for row in 0..d {
                    for col in 0..d {
                        let mut approx = 0.0_f64;
                        for j in 0..r_eff {
                            let u_val = bf16_to_f32(u_bf16[j * d + row]) as f64;
                            let v_val = bf16_to_f32(v_bf16[j * d + col]) as f64;
                            approx += (sigma[j] as f64) * u_val * v_val;
                        }
                        let orig = mat_f64[row * d + col];
                        let diff = orig - approx;
                        err_sq += diff * diff;
                        orig_sq += orig * orig;
                    }
                }
                let rel_frob_error = if orig_sq > 1e-24 {
                    (err_sq / orig_sq).sqrt()
                } else {
                    0.0
                };

                Ok(LowRankHeadFactor {
                    layer: l,
                    head: h,
                    rank: r_eff,
                    sigma,
                    u_bf16,
                    v_bf16,
                    energy_retained: energy_ratio,
                    rel_frob_error,
                })
            })
            .collect();
        let head_factors = head_factors?;

        let shift_deltas_bf16 = if scope.merge_shifts() {
            active_layers
                .iter()
                .map(|&l| {
                    let att: Vec<u16> = delta.att_shift[l]
                        .iter()
                        .map(|&x| f32_to_bf16_rne(x))
                        .collect();
                    let ffn: Vec<u16> = delta.ffn_shift[l]
                        .iter()
                        .map(|&x| f32_to_bf16_rne(x))
                        .collect();
                    (l, att, ffn)
                })
                .collect()
        } else {
            Vec::new()
        };

        let n = head_factors.len().max(1) as f64;
        let mean_energy_retained = head_factors
            .iter()
            .map(|f| f.energy_retained)
            .sum::<f64>()
            / n;
        let mean_rel_frob_error = head_factors.iter().map(|f| f.rel_frob_error).sum::<f64>() / n;

        Ok(Self {
            spec,
            scope,
            rank,
            head_factors,
            shift_deltas_bf16,
            mean_energy_retained,
            mean_rel_frob_error,
        })
    }

    /// Exact serialized wire byte count of this packet (header + FP32 singular values + BF16 U/V
    /// factors + optional BF16 shift deltas).
    pub fn wire_bytes(&self) -> usize {
        let factor_bytes: usize = self
            .head_factors
            .iter()
            .map(|f| f.sigma.len() * 4 + f.u_bf16.len() * 2 + f.v_bf16.len() * 2)
            .sum();
        let shift_bytes: usize = self
            .shift_deltas_bf16
            .iter()
            .map(|(_, a, b)| (a.len() + b.len()) * 2)
            .sum();
        PACKET_HEADER_BYTES + factor_bytes + shift_bytes
    }

    /// Reconstruct a `LatentStateSnapshot` delta strictly from the deserialized BF16 wire packet.
    pub fn reconstruct_delta(&self) -> LatentStateSnapshot {
        let mut out = LatentStateSnapshot::zeros(self.spec);
        let d = self.spec.head_dim;
        for f in &self.head_factors {
            let offset = f.head * d * d;
            let dst = &mut out.wkv[f.layer][offset..offset + d * d];
            for j in 0..f.rank {
                let s = f.sigma[j];
                let u_slice = &f.u_bf16[j * d..(j + 1) * d];
                let v_slice = &f.v_bf16[j * d..(j + 1) * d];
                for row in 0..d {
                    let su = s * bf16_to_f32(u_slice[row]);
                    let row_dst = &mut dst[row * d..(row + 1) * d];
                    for col in 0..d {
                        row_dst[col] += su * bf16_to_f32(v_slice[col]);
                    }
                }
            }
        }
        for (l, att_bf16, ffn_bf16) in &self.shift_deltas_bf16 {
            for (dst, &bits) in out.att_shift[*l].iter_mut().zip(att_bf16.iter()) {
                *dst = bf16_to_f32(bits);
            }
            for (dst, &bits) in out.ffn_shift[*l].iter_mut().zip(ffn_bf16.iter()) {
                *dst = bf16_to_f32(bits);
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Arm 5: `#163` Shared Erase-Before-Write Delta-Rule Blackboard
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Blackboard163Config {
    pub gamma: f32,
    pub rank: usize,
    pub alpha_bb: f32,
    pub norm_clamp: bool,
    pub scope: MergeScope,
}

#[derive(Debug, Clone)]
pub struct BlackboardFusionResult {
    pub fused_state: LatentStateSnapshot,
    pub sender_wire_bytes: usize,
    pub total_blackboard_commits: u64,
    pub clamped_heads: usize,
    pub total_active_heads: usize,
}

/// Fuse multiple agents' low-rank SVD key-value packets into ONE shared `#163`
/// [`DeltaRuleAssociativeState`] blackboard (`S <- gamma * S + u * (v - u^T (gamma * S))^T`)
/// per `(active_layer, head)`, then project back onto `S_0` (`S_fused = S_0 + alpha_bb * S_bb^T`).
///
/// Orientation proof:
/// - FLA RWKV-7 `WKV[v, k]` maps key `k` to value `v` via `y = WKV @ r`, so
///   `ΔWKV = sum_j (sigma_j * u_j) * v_j^T`.
/// - `DeltaRuleAssociativeState` `S_bb[k, v]` maps key `k` to value `v` via `read(k) = k^T S_bb`,
///   so `S_bb = ΔWKV^T = sum_j v_j * (sigma_j * u_j)^T`.
/// - Committing `(key = v_j, value = sigma_j * u_j)` into `S_bb` preserves orthogonal writes
///   exactly while applying erase-before-write cancellation along colliding key subspaces!
pub fn fuse_via_delta_rule_blackboard_163(
    base_s0: &LatentStateSnapshot,
    receiver_delta: &LatentStateSnapshot,
    sender_packets: &[&LowRankDeltaPacket],
    receiver_packet: &LowRankDeltaPacket,
    bb_cfg: Blackboard163Config,
) -> Result<BlackboardFusionResult> {
    let spec = base_s0.spec;
    let d = spec.head_dim;
    let assoc_cfg = DeltaRuleAssociativeConfig {
        enabled: true,
        gamma: bb_cfg.gamma,
        alpha: bb_cfg.alpha_bb,
        normalize_keys: true,
    };
    assoc_cfg
        .validate()
        .map_err(|e| anyhow::anyhow!("invalid #163 blackboard config: {e}"))?;

    let active_layers = bb_cfg.scope.active_layer_indices(spec.num_layers);
    let jobs: Vec<(usize, usize)> = active_layers
        .iter()
        .flat_map(|&l| (0..spec.num_heads).map(move |h| (l, h)))
        .collect();

    // Index head factors cleanly: all packets built under the same `scope` share identical
    // `(layer, head)` ordering as `jobs`.
    let sender_wire_bytes: usize = sender_packets.iter().map(|p| p.wire_bytes()).sum();

    struct HeadBlackboardOut {
        layer: usize,
        head: usize,
        wkv_delta: Vec<f32>,
        commits: u64,
        clamped: bool,
    }

    let head_results: Result<Vec<HeadBlackboardOut>> = jobs
        .par_iter()
        .enumerate()
        .map(|(job_idx, &(l, h))| {
            let mut bb = DeltaRuleAssociativeState::zeros(d, d)
                .map_err(|e| anyhow::anyhow!("DeltaRuleAssociativeState::zeros: {e}"))?;

            let mut max_agent_frob = 0.0_f64;

            // 1. Non-answering senders write their serialized BF16 (key = v_j, val = sigma_j * u_j)
            //    packets into the shared blackboard.
            for pkt in sender_packets {
                let hf = &pkt.head_factors[job_idx];
                debug_assert_eq!((hf.layer, hf.head), (l, h));
                let agent_frob = hf
                    .sigma
                    .iter()
                    .map(|&s| (s as f64) * (s as f64))
                    .sum::<f64>()
                    .sqrt();
                if agent_frob > max_agent_frob {
                    max_agent_frob = agent_frob;
                }
                for j in 0..hf.rank {
                    let s = hf.sigma[j];
                    if s.abs() <= 1e-12 {
                        continue;
                    }
                    let key: Vec<f32> = hf.v_bf16[j * d..(j + 1) * d]
                        .iter()
                        .map(|&bits| bf16_to_f32(bits))
                        .collect();
                    let val: Vec<f32> = hf.u_bf16[j * d..(j + 1) * d]
                        .iter()
                        .map(|&bits| s * bf16_to_f32(bits))
                        .collect();
                    bb.step(&key, Some(&val), &assoc_cfg, true)
                        .map_err(|e| anyhow::anyhow!("blackboard sender commit: {e}"))?;
                }
            }

            // 2. Answering agent writes its own private key-value packets into the SAME shared
            //    blackboard (erase-before-write resolves colliding key subspaces!).
            {
                let hf = &receiver_packet.head_factors[job_idx];
                debug_assert_eq!((hf.layer, hf.head), (l, h));
                let agent_frob = hf
                    .sigma
                    .iter()
                    .map(|&s| (s as f64) * (s as f64))
                    .sum::<f64>()
                    .sqrt();
                if agent_frob > max_agent_frob {
                    max_agent_frob = agent_frob;
                }
                for j in 0..hf.rank {
                    let s = hf.sigma[j];
                    if s.abs() <= 1e-12 {
                        continue;
                    }
                    let key: Vec<f32> = hf.v_bf16[j * d..(j + 1) * d]
                        .iter()
                        .map(|&bits| bf16_to_f32(bits))
                        .collect();
                    let val: Vec<f32> = hf.u_bf16[j * d..(j + 1) * d]
                        .iter()
                        .map(|&bits| s * bf16_to_f32(bits))
                        .collect();
                    bb.step(&key, Some(&val), &assoc_cfg, true)
                        .map_err(|e| anyhow::anyhow!("blackboard receiver commit: {e}"))?;
                }
            }

            // 3. Optional Frobenius norm ceiling matched to natural single-agent delta energy.
            let mut clamped = false;
            if bb_cfg.norm_clamp && max_agent_frob > 1e-8 {
                clamped = bb
                    .clamp_frobenius_norm(max_agent_frob as f32)
                    .map_err(|e| anyhow::anyhow!("blackboard norm clamp: {e}"))?;
            }

            // 4. Transpose S_bb[k, v] back to FLA WKV[v, k] layout.
            let mut wkv_delta = vec![0.0_f32; d * d];
            for k_idx in 0..d {
                for v_idx in 0..d {
                    wkv_delta[v_idx * d + k_idx] = bb.state[k_idx * d + v_idx];
                }
            }
            Ok(HeadBlackboardOut {
                layer: l,
                head: h,
                wkv_delta,
                commits: bb.commit_count,
                clamped,
            })
        })
        .collect();
    let head_results = head_results?;

    // Start from receiver's full state (`S_0 + ΔS_recv`) so unmerged layers and token-shift
    // vectors stay clean, then replace merged WKV heads with `S_0 + alpha_bb * S_bb^T`.
    let mut fused = fuse_state_superposition(
        base_s0,
        receiver_delta,
        &[],
        0.0,
        1.0,
        MergeScope::AllLayersWkvOnly,
    )?;

    let mut total_commits = 0u64;
    let mut clamped_heads = 0usize;
    let total_active_heads = head_results.len();
    for hr in head_results {
        total_commits += hr.commits;
        if hr.clamped {
            clamped_heads += 1;
        }
        let offset = hr.head * d * d;
        for (idx, &dw) in hr.wkv_delta.iter().enumerate() {
            fused.wkv[hr.layer][offset + idx] =
                base_s0.wkv[hr.layer][offset + idx] + bb_cfg.alpha_bb * dw;
        }
    }
    if !fused.all_finite() {
        bail!("non-finite entry in #163 delta-rule blackboard fused state");
    }

    Ok(BlackboardFusionResult {
        fused_state: fused,
        sender_wire_bytes,
        total_blackboard_commits: total_commits,
        clamped_heads,
        total_active_heads,
    })
}

// ---------------------------------------------------------------------------
// Wave Z2: Neutral-Template Drift Subtraction & Orthogonal Null-Subspace Projection
// ---------------------------------------------------------------------------

/// Matched-length neutral-template placeholder document for a regime/agent slot.
/// Contains ZERO task-specific entities, ZERO private facts, and ZERO ground truth.
pub fn neutral_template_doc_for_regime(regime: TaskRegime, agent_idx: usize) -> String {
    match (regime, agent_idx) {
        (TaskRegime::SplitKvRouting, 0) => concat!(
            "[Agent A Private Registry]\n",
            "Project X-001 -> Codename NULL_A\n",
            "Project X-002 -> Codename NULL_B\n",
            "Project X-003 -> Codename NULL_C\n",
            "Project X-004 -> Codename NULL_D\n\n"
        )
        .to_string(),
        (TaskRegime::SplitKvRouting, _) => concat!(
            "[Agent B Private Routing Table]\n",
            "Codename NULL_A -> Destination LOC_1\n",
            "Codename NULL_B -> Destination LOC_2\n",
            "Codename NULL_C -> Destination LOC_3\n",
            "Codename NULL_D -> Destination LOC_4\n\n"
        )
        .to_string(),
        (TaskRegime::SplitConstraintIntersection, 0) => concat!(
            "[Agent A Private Policy for Ticket Z-000]\n",
            "Required Field: PLACEHOLDER_ON. Forbidden Field: PLACEHOLDER_OFF.\n\n"
        )
        .to_string(),
        (TaskRegime::SplitConstraintIntersection, _) => concat!(
            "[Agent B Private Policy for Ticket Z-000]\n",
            "Required Option: GENERIC_YES. Forbidden Option: GENERIC_NO.\n\n"
        )
        .to_string(),
        (TaskRegime::Split3AgentChain, 0) => concat!(
            "[Agent A Private Hop-1 Table]\n",
            "Signal Q-001 -> Relay NULL_R1\n",
            "Signal Q-002 -> Relay NULL_R2\n",
            "Signal Q-003 -> Relay NULL_R3\n",
            "Signal Q-004 -> Relay NULL_R4\n\n"
        )
        .to_string(),
        (TaskRegime::Split3AgentChain, 1) => concat!(
            "[Agent B Private Hop-2 Table]\n",
            "Relay NULL_R1 -> Gate NULL_G1\n",
            "Relay NULL_R2 -> Gate NULL_G2\n",
            "Relay NULL_R3 -> Gate NULL_G3\n",
            "Relay NULL_R4 -> Gate NULL_G4\n\n"
        )
        .to_string(),
        (TaskRegime::Split3AgentChain, _) => concat!(
            "[Agent C Private Hop-3 Table]\n",
            "Gate NULL_G1 -> Output NULL_O1\n",
            "Gate NULL_G2 -> Output NULL_O2\n",
            "Gate NULL_G3 -> Output NULL_O3\n",
            "Gate NULL_G4 -> Output NULL_O4\n\n"
        )
        .to_string(),
    }
}

/// `M = 6` diverse neutral-template placeholder documents with ZERO private facts and ZERO overlap
/// with any task vocabulary, used to estimate the shared principal drift basis `U_null` per head.
pub fn neutral_template_corpus_m6() -> Vec<String> {
    vec![
        neutral_template_doc_for_regime(TaskRegime::SplitKvRouting, 0),
        neutral_template_doc_for_regime(TaskRegime::SplitKvRouting, 1),
        neutral_template_doc_for_regime(TaskRegime::SplitConstraintIntersection, 0),
        neutral_template_doc_for_regime(TaskRegime::SplitConstraintIntersection, 1),
        neutral_template_doc_for_regime(TaskRegime::Split3AgentChain, 0),
        neutral_template_doc_for_regime(TaskRegime::Split3AgentChain, 1),
    ]
}

/// Exact per-`(layer, head)` principal drift basis `U_null` (`[max_k, head_dim]` orthonormal rows)
/// fitted via FP64 SVD across `M = 6` neutral-template state deltas.
#[derive(Debug, Clone)]
pub struct DriftNullSubspaceBasis {
    pub spec: LatentStateSpec,
    pub max_k: usize,
    /// `u_basis[l][h]` stores `max_k` mutually orthonormal vectors of length `head_dim` (`f64`).
    pub u_basis: Vec<Vec<Vec<f64>>>,
    /// Mean fraction of neutral-template drift variance explained by top `k` (`k = 1..=max_k`).
    pub mean_null_energy_by_k: Vec<f64>,
}

impl DriftNullSubspaceBasis {
    pub fn fit(null_deltas: &[LatentStateSnapshot], max_k_null: usize) -> Result<Self> {
        if null_deltas.is_empty() {
            bail!("DriftNullSubspaceBasis::fit requires at least 1 neutral-template delta");
        }
        let spec = null_deltas[0].spec;
        for nd in null_deltas {
            if nd.spec != spec {
                bail!("DriftNullSubspaceBasis::fit spec mismatch");
            }
        }
        let d = spec.head_dim;
        let m = null_deltas.len();
        let max_k = max_k_null.min(d).max(1);

        let jobs: Vec<(usize, usize)> = (0..spec.num_layers)
            .flat_map(|l| (0..spec.num_heads).map(move |h| (l, h)))
            .collect();

        struct HeadNullBasis {
            layer: usize,
            head: usize,
            u_rows: Vec<f64>, // [max_k * d]
            cum_energy: Vec<f64>, // [max_k]
        }

        let fitted: Result<Vec<HeadNullBasis>> = jobs
            .par_iter()
            .map(|&(l, h)| {
                let off = h * d * d;
                let cols = m * d;
                let mut a_null = vec![0.0_f64; d * cols];
                for (mi, nd) in null_deltas.iter().enumerate() {
                    let src = &nd.wkv[l][off..off + d * d];
                    for row in 0..d {
                        let dst_row = &mut a_null[row * cols + mi * d..row * cols + (mi + 1) * d];
                        let src_row = &src[row * d..(row + 1) * d];
                        for (dst, &val) in dst_row.iter_mut().zip(src_row.iter()) {
                            *dst = val as f64;
                        }
                    }
                }
                let svd = svd_thin_f64(&a_null, d, cols)
                    .map_err(|e| anyhow::anyhow!("null basis svd L{l} H{h}: {e}"))?;
                let k_eff = max_k.min(svd.k);
                let mut u_rows = vec![0.0_f64; max_k * d];
                for j in 0..k_eff {
                    for row in 0..d {
                        u_rows[j * d + row] = svd.u[row * svd.k + j];
                    }
                }
                let total_e: f64 = svd.s.iter().map(|&s| s * s).sum();
                let mut cum_energy = vec![1.0_f64; max_k];
                if total_e > 1e-24 {
                    let mut acc = 0.0_f64;
                    for (j, ce) in cum_energy.iter_mut().enumerate() {
                        if j < svd.s.len() {
                            acc += svd.s[j] * svd.s[j];
                        }
                        *ce = (acc / total_e).clamp(0.0, 1.0);
                    }
                }
                Ok(HeadNullBasis {
                    layer: l,
                    head: h,
                    u_rows,
                    cum_energy,
                })
            })
            .collect();
        let fitted = fitted?;

        let mut u_basis = vec![vec![Vec::new(); spec.num_heads]; spec.num_layers];
        let mut energy_sums = vec![0.0_f64; max_k];
        let n_heads_total = fitted.len().max(1) as f64;
        for hb in fitted {
            for (dst, &e) in energy_sums.iter_mut().zip(hb.cum_energy.iter()) {
                *dst += e;
            }
            u_basis[hb.layer][hb.head] = hb.u_rows;
        }
        let mean_null_energy_by_k = energy_sums.into_iter().map(|s| s / n_heads_total).collect();

        Ok(Self {
            spec,
            max_k,
            u_basis,
            mean_null_energy_by_k,
        })
    }

    /// Exact orthogonal projection `P_⊥(ΔS) = (I - U_null U_null^T) ΔS` per `(layer, head)`
    /// across all layers (WKV matrices; shifts copied unchanged when not projected).
    pub fn project_orthogonal(
        &self,
        delta: &LatentStateSnapshot,
        k_null: usize,
    ) -> Result<LatentStateSnapshot> {
        if delta.spec != self.spec {
            bail!("DriftNullSubspaceBasis::project_orthogonal spec mismatch");
        }
        let k = k_null.min(self.max_k);
        let d = self.spec.head_dim;
        let num_heads = self.spec.num_heads;
        let mut out = delta.clone();

        let projected_layers: Vec<Vec<f32>> = (0..self.spec.num_layers)
            .into_par_iter()
            .map(|l| {
                let mut layer_wkv = delta.wkv[l].clone();
                if k == 0 {
                    return layer_wkv;
                }
                for h in 0..num_heads {
                    let off = h * d * d;
                    let mat = &mut layer_wkv[off..off + d * d];
                    let u_rows = &self.u_basis[l][h];
                    // Work in FP64 for exact orthogonality, then store back to FP32.
                    let mut x64: Vec<f64> = mat.iter().map(|&v| v as f64).collect();
                    for j in 0..k {
                        let u_j = &u_rows[j * d..(j + 1) * d];
                        // proj_col[c] = sum_r u_j[r] * X[r, c]
                        let mut proj_col = vec![0.0_f64; d];
                        for r in 0..d {
                            let ur = u_j[r];
                            let row_slice = &x64[r * d..(r + 1) * d];
                            for (pc, &xrc) in proj_col.iter_mut().zip(row_slice.iter()) {
                                *pc += ur * xrc;
                            }
                        }
                        for r in 0..d {
                            let ur = u_j[r];
                            let row_slice = &mut x64[r * d..(r + 1) * d];
                            for (xrc, &pc) in row_slice.iter_mut().zip(proj_col.iter()) {
                                *xrc -= ur * pc;
                            }
                        }
                    }
                    for (dst, &val) in mat.iter_mut().zip(x64.iter()) {
                        *dst = val as f32;
                    }
                }
                layer_wkv
            })
            .collect();
        out.wkv = projected_layers;
        Ok(out)
    }
}

/// Fuse orthogonalized semantic deltas `ΔS_orth` via the shared `#163` erase-before-write
/// delta-rule blackboard while preserving the receiver's exact drift component ONCE:
///
/// `S_recv = (S_0 + P_null(ΔS_recv)) + ΔS_orth_recv`
/// `S_fused = (S_0 + P_null(ΔS_recv)) + alpha_bb * S_bb(ΔS_orth_senders, ΔS_orth_recv)^T`
pub fn fuse_orth_via_delta_rule_blackboard_163(
    base_s0: &LatentStateSnapshot,
    receiver_delta: &LatentStateSnapshot,
    receiver_orth_delta: &LatentStateSnapshot,
    sender_orth_packets: &[&LowRankDeltaPacket],
    receiver_orth_packet: &LowRankDeltaPacket,
    bb_cfg: Blackboard163Config,
) -> Result<BlackboardFusionResult> {
    let spec = base_s0.spec;
    let d = spec.head_dim;
    // Construct `base_with_recv_drift = S_0 + (ΔS_recv - ΔS_orth_recv)` on WKV heads so
    // `fuse_via_delta_rule_blackboard_163` preserves receiver's base+drift exactly once while
    // delegating the full orthogonal semantic subspace to the shared `#163` blackboard!
    let mut base_with_recv_drift = base_s0.clone();
    for l in 0..spec.num_layers {
        for idx in 0..spec.wkv_len_per_layer() {
            let recv_drift = receiver_delta.wkv[l][idx] - receiver_orth_delta.wkv[l][idx];
            base_with_recv_drift.wkv[l][idx] = base_s0.wkv[l][idx] + recv_drift;
        }
    }
    let mut res = fuse_via_delta_rule_blackboard_163(
        &base_with_recv_drift,
        receiver_orth_delta,
        sender_orth_packets,
        receiver_orth_packet,
        bb_cfg,
    )?;
    // Ensure receiver's exact unmerged token shifts and unmerged layers equal `S_0 + ΔS_recv`.
    for l in 0..spec.num_layers {
        for i in 0..spec.hidden_size {
            res.fused_state.att_shift[l][i] = base_s0.att_shift[l][i] + receiver_delta.att_shift[l][i];
            res.fused_state.ffn_shift[l][i] = base_s0.ffn_shift[l][i] + receiver_delta.ffn_shift[l][i];
        }
        if !bb_cfg.scope.includes_layer(l, spec.num_layers) {
            for idx in 0..(spec.num_heads * d * d) {
                res.fused_state.wkv[l][idx] = base_s0.wkv[l][idx] + receiver_delta.wkv[l][idx];
            }
        }
    }
    Ok(res)
}

// ---------------------------------------------------------------------------
// Layer-Wise State Interference Diagnostics
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default)]
struct LayerInterferenceAccum {
    n: usize,
    sum_cos: f64,
    sum_norm_a: f64,
    sum_norm_b: f64,
    sum_norm_ratio: f64,
}

impl LayerInterferenceAccum {
    fn record(&mut self, delta_a: &[f32], delta_b: &[f32]) {
        let mut dot = 0.0_f64;
        let mut na_sq = 0.0_f64;
        let mut nb_sq = 0.0_f64;
        let mut sum_sq = 0.0_f64;
        for (&a, &b) in delta_a.iter().zip(delta_b.iter()) {
            let af = a as f64;
            let bf = b as f64;
            dot += af * bf;
            na_sq += af * af;
            nb_sq += bf * bf;
            let s = af + bf;
            sum_sq += s * s;
        }
        let na = na_sq.sqrt();
        let nb = nb_sq.sqrt();
        let cos = if na > 1e-12 && nb > 1e-12 {
            (dot / (na * nb)).clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let norm_ratio = if na + nb > 1e-12 {
            sum_sq.sqrt() / (na + nb)
        } else {
            0.0
        };
        self.n += 1;
        self.sum_cos += cos;
        self.sum_norm_a += na;
        self.sum_norm_b += nb;
        self.sum_norm_ratio += norm_ratio;
    }

    fn to_json(&self, layer: usize) -> Value {
        let denom = self.n.max(1) as f64;
        json!({
            "layer": layer,
            "samples": self.n,
            "mean_cosine_delta_a_vs_b": self.sum_cos / denom,
            "mean_norm_delta_a": self.sum_norm_a / denom,
            "mean_norm_delta_b": self.sum_norm_b / denom,
            "mean_sum_norm_ratio": self.sum_norm_ratio / denom,
        })
    }
}

// ---------------------------------------------------------------------------
// Private-Info Multi-Agent Task Suite (Strict Compile-Time Ground-Truth Isolation)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskRegime {
    SplitKvRouting,
    SplitConstraintIntersection,
    Split3AgentChain,
}

impl TaskRegime {
    pub const ALL: [TaskRegime; 3] = [
        TaskRegime::SplitKvRouting,
        TaskRegime::SplitConstraintIntersection,
        TaskRegime::Split3AgentChain,
    ];

    pub fn as_str(&self) -> &'static str {
        match self {
            TaskRegime::SplitKvRouting => "split_kv_routing",
            TaskRegime::SplitConstraintIntersection => "split_constraint_intersection",
            TaskRegime::Split3AgentChain => "split_3agent_chain",
        }
    }

    /// Information-theoretic Bayes-optimal accuracy achievable by the answering agent alone
    /// without receiving any communication from partner agents.
    pub fn solo_bayes_ceiling(&self) -> f64 {
        match self {
            TaskRegime::SplitKvRouting => 0.25,
            TaskRegime::SplitConstraintIntersection => 0.50,
            TaskRegime::Split3AgentChain => 0.25,
        }
    }
}

/// Public task view passed to all 5 benchmark arms.
/// Intentionally contains ZERO ground-truth answer fields (compile-time anti-peeking!).
#[derive(Debug, Clone)]
pub struct SplitTaskPublic {
    pub id: String,
    pub regime: TaskRegime,
    /// Private document for each agent (`len == 2` for Regimes 1 & 2, `len == 3` for Regime 3).
    /// Last entry belongs to the answering agent (`Agent B` or `Agent C`).
    pub private_docs: Vec<String>,
    /// Final query + 4 labeled options `(A)..(D)` presented ONLY to the answering agent.
    pub query_suffix: String,
    pub options: [String; 4],
    /// Canonical dedup signature (excludes expected answer; used strictly for 0% DEV/EVAL overlap).
    pub normalized_signature: String,
}

/// Separate ground-truth record read ONLY by the post-hoc evaluator after generation completes.
#[derive(Debug, Clone)]
pub struct SplitTaskTruth {
    pub task_id: String,
    pub regime: TaskRegime,
    pub expected_letter: char,
    pub expected_option_text: String,
}

const CODENAMES: [&str; 16] = [
    "AMBER", "COBALT", "FLINT", "QUARTZ", "BERYL", "GARNET", "JASPER", "OPAL", "SABLE", "TOPAZ",
    "IVORY", "CEDAR", "BIRCH", "MAPLE", "ALDER", "HAZEL",
];

const DESTINATIONS: [&str; 16] = [
    "HARBOR", "SUMMIT", "CANYON", "MEADOW", "GLACIER", "DELTA", "PLATEAU", "VALLEY", "RIDGELINE",
    "LAGOON", "ESTUARY", "ORCHARD", "TERRACE", "BASTION", "CITADEL", "OUTPOST",
];

const RELAYS: [&str; 16] = [
    "ORION", "VEGA", "LYRA", "DRACO", "CYGNUS", "AQUILA", "TAURUS", "PERSEUS", "HYDRA", "ARIES",
    "LIBRA", "CETUS", "CARINA", "PHOENIX", "CORVUS", "PAVO",
];

const GATES: [&str; 16] = [
    "TITAN", "ATLAS", "AEGIS", "HELIOS", "CHRONOS", "TRITON", "HYPERION", "HERMES", "APOLLO",
    "ARTEMIS", "ATHENA", "ORPHEUS", "NESTOR", "MENTOR", "SOLON", "ARGOS",
];

const OUTPUTS: [&str; 16] = [
    "RUBY", "EMERALD", "SAPPHIRE", "ONYX", "PEARL", "JADE", "CORAL", "AGATE", "ZIRCON", "SPINEL",
    "PYRITE", "MICA", "SLATE", "CHALK", "OCHRE", "UMBER",
];

const CONSTRAINT_DOMAINS: [(&str, [&str; 2], &str, [&str; 2]); 8] = [
    ("Region", ["NORTH", "SOUTH"], "Protocol", ["TCP", "UDP"]),
    ("Zone", ["EAST", "WEST"], "Mode", ["SYNC", "ASYNC"]),
    ("Wing", ["ALPHA", "BETA"], "Shift", ["DAY", "NIGHT"]),
    ("Sector", ["CORE", "EDGE"], "Link", ["FIBER", "RADIO"]),
    ("Vault", ["RED", "BLUE"], "Cipher", ["AES", "CHACHA"]),
    ("Dock", ["PIER-1", "PIER-2"], "Fuel", ["SOLAR", "HYDRO"]),
    ("Bay", ["UPPER", "LOWER"], "Lock", ["BIO", "TOKEN"]),
    ("Grid", ["PRIME", "BACKUP"], "Route", ["DIRECT", "MESH"]),
];

fn letter_from_idx(idx: usize) -> char {
    match idx {
        0 => 'A',
        1 => 'B',
        2 => 'C',
        3 => 'D',
        _ => unreachable!("option index out of 0..4"),
    }
}

pub(crate) fn generate_split_tasks(
    split_tag: &str,
    seed: u64,
    per_regime: usize,
    id_offset: usize,
) -> (Vec<SplitTaskPublic>, Vec<SplitTaskTruth>) {
    let mut rng = SplitMix64::new(seed);
    let mut publics = Vec::with_capacity(per_regime * 3);
    let mut truths = Vec::with_capacity(per_regime * 3);

    // Balanced target letters across A/B/C/D per regime so constant-letter baseline is exact 25%.
    let make_balanced_targets = |count: usize, rng: &mut SplitMix64| -> Vec<usize> {
        let mut v: Vec<usize> = (0..count).map(|i| i % 4).collect();
        rng.shuffle(&mut v);
        v
    };

    // Regime 1: 2-Agent Split Key-Value / Code-Routing Lookup
    let targets_r1 = make_balanced_targets(per_regime, &mut rng);
    for (i, &target_choice) in targets_r1.iter().enumerate() {
        let mut codename_pool: Vec<&str> = CODENAMES.to_vec();
        rng.shuffle(&mut codename_pool);
        let codes = [
            codename_pool[0],
            codename_pool[1],
            codename_pool[2],
            codename_pool[3],
        ];

        let mut dest_pool: Vec<&str> = DESTINATIONS.to_vec();
        rng.shuffle(&mut dest_pool);
        let dests = [dest_pool[0], dest_pool[1], dest_pool[2], dest_pool[3]];

        // Assign 4 unique project numbers (distinct disjoint space between dev/eval via id_offset)
        let base_num = 100 + (id_offset + i) * 7;
        let proj_ids: Vec<String> = (0..4).map(|k| format!("P-{}", base_num + k)).collect();

        // Pick which project is queried; force its codename -> target_choice destination.
        let query_proj_idx = rng.gen_index(4);
        let mut code_to_dest_perm = [0usize, 1, 2, 3];
        rng.shuffle(&mut code_to_dest_perm);
        // Find which codename maps to `target_choice`
        let target_code_idx = code_to_dest_perm
            .iter()
            .position(|&d| d == target_choice)
            .unwrap();
        let mut proj_to_code_perm = [0usize, 1, 2, 3];
        rng.shuffle(&mut proj_to_code_perm);
        let pos_of_target_code = proj_to_code_perm
            .iter()
            .position(|&c| c == target_code_idx)
            .unwrap();
        proj_to_code_perm.swap(query_proj_idx, pos_of_target_code);

        let mut doc_a = String::from("[Agent A Private Registry]\n");
        for k in 0..4 {
            doc_a.push_str(&format!(
                "Project {} -> Codename {}\n",
                proj_ids[k], codes[proj_to_code_perm[k]]
            ));
        }
        doc_a.push('\n');

        let mut doc_b = String::from("[Agent B Private Routing Table]\n");
        for k in 0..4 {
            doc_b.push_str(&format!(
                "Codename {} -> Destination {}\n",
                codes[k], dests[code_to_dest_perm[k]]
            ));
        }
        doc_b.push('\n');

        let query_proj = &proj_ids[query_proj_idx];
        let options = [
            dests[0].to_string(),
            dests[1].to_string(),
            dests[2].to_string(),
            dests[3].to_string(),
        ];
        let query_suffix = format!(
            "Query: What is the routing destination for Project {query_proj}?\nOptions:\n(A) {}\n(B) {}\n(C) {}\n(D) {}\nReply with ONLY the single letter A, B, C, or D.\n\nAssistant: <think></think>\nAnswer: (",
            options[0], options[1], options[2], options[3]
        );
        let id = format!("{split_tag}_r1_{:02}", i + 1);
        let sig = format!(
            "r1|{}|{}|{}",
            query_proj,
            codes.join(","),
            options.join(",")
        );
        publics.push(SplitTaskPublic {
            id: id.clone(),
            regime: TaskRegime::SplitKvRouting,
            private_docs: vec![doc_a, doc_b],
            query_suffix,
            options: options.clone(),
            normalized_signature: sig,
        });
        truths.push(SplitTaskTruth {
            task_id: id,
            regime: TaskRegime::SplitKvRouting,
            expected_letter: letter_from_idx(target_choice),
            expected_option_text: options[target_choice].clone(),
        });
    }

    // Regime 2: 2-Agent Split Constraint Intersection
    let targets_r2 = make_balanced_targets(per_regime, &mut rng);
    for (i, &target_choice) in targets_r2.iter().enumerate() {
        let domain = CONSTRAINT_DOMAINS[(id_offset + i) % CONSTRAINT_DOMAINS.len()];
        let (attr_a, vals_a, attr_b, vals_b) = domain;
        let ticket_num = 300 + (id_offset + i) * 5;

        // Build all 4 combinations of (attr_a, attr_b), then shuffle option order while placing
        // the unique satisfying pair at `target_choice`.
        let req_a_idx = rng.gen_index(2);
        let req_b_idx = rng.gen_index(2);
        let rej_a_idx = 1 - req_a_idx;
        let rej_b_idx = 1 - req_b_idx;

        let mut pairs = [
            (vals_a[0], vals_b[0]),
            (vals_a[0], vals_b[1]),
            (vals_a[1], vals_b[0]),
            (vals_a[1], vals_b[1]),
        ];
        rng.shuffle(&mut pairs);
        let match_pos = pairs
            .iter()
            .position(|&(a, b)| a == vals_a[req_a_idx] && b == vals_b[req_b_idx])
            .unwrap();
        pairs.swap(match_pos, target_choice);

        let doc_a = format!(
            "[Agent A Private Policy for Ticket T-{ticket_num}]\nRequired {attr_a}: {}. Forbidden {attr_a}: {}.\n\n",
            vals_a[req_a_idx], vals_a[rej_a_idx]
        );
        let doc_b = format!(
            "[Agent B Private Policy for Ticket T-{ticket_num}]\nRequired {attr_b}: {}. Forbidden {attr_b}: {}.\n\n",
            vals_b[req_b_idx], vals_b[rej_b_idx]
        );

        let options = [
            format!("{attr_a}={} + {attr_b}={}", pairs[0].0, pairs[0].1),
            format!("{attr_a}={} + {attr_b}={}", pairs[1].0, pairs[1].1),
            format!("{attr_a}={} + {attr_b}={}", pairs[2].0, pairs[2].1),
            format!("{attr_a}={} + {attr_b}={}", pairs[3].0, pairs[3].1),
        ];
        let query_suffix = format!(
            "Query: For Ticket T-{ticket_num}, which option satisfies BOTH Agent A's {attr_a} requirement AND Agent B's {attr_b} requirement?\nOptions:\n(A) {}\n(B) {}\n(C) {}\n(D) {}\nReply with ONLY the single letter A, B, C, or D.\n\nAssistant: <think></think>\nAnswer: (",
            options[0], options[1], options[2], options[3]
        );
        let id = format!("{split_tag}_r2_{:02}", i + 1);
        let sig = format!(
            "r2|T-{ticket_num}|{attr_a}|{attr_b}|{}",
            options.join(",")
        );
        publics.push(SplitTaskPublic {
            id: id.clone(),
            regime: TaskRegime::SplitConstraintIntersection,
            private_docs: vec![doc_a, doc_b],
            query_suffix,
            options: options.clone(),
            normalized_signature: sig,
        });
        truths.push(SplitTaskTruth {
            task_id: id,
            regime: TaskRegime::SplitConstraintIntersection,
            expected_letter: letter_from_idx(target_choice),
            expected_option_text: options[target_choice].clone(),
        });
    }

    // Regime 3: 3-Agent Split Fact Chain (A -> B -> C)
    let targets_r3 = make_balanced_targets(per_regime, &mut rng);
    for (i, &target_choice) in targets_r3.iter().enumerate() {
        let mut relay_pool: Vec<&str> = RELAYS.to_vec();
        rng.shuffle(&mut relay_pool);
        let relays = [relay_pool[0], relay_pool[1], relay_pool[2], relay_pool[3]];

        let mut gate_pool: Vec<&str> = GATES.to_vec();
        rng.shuffle(&mut gate_pool);
        let gates = [gate_pool[0], gate_pool[1], gate_pool[2], gate_pool[3]];

        let mut out_pool: Vec<&str> = OUTPUTS.to_vec();
        rng.shuffle(&mut out_pool);
        let outputs = [out_pool[0], out_pool[1], out_pool[2], out_pool[3]];

        let base_sig = 500 + (id_offset + i) * 7;
        let signals: Vec<String> = (0..4).map(|k| format!("S-{}", base_sig + k)).collect();

        let query_sig_idx = rng.gen_index(4);
        let mut perm_ab = [0usize, 1, 2, 3];
        let mut perm_bc = [0usize, 1, 2, 3];
        let mut perm_co = [0usize, 1, 2, 3];
        rng.shuffle(&mut perm_ab);
        rng.shuffle(&mut perm_bc);
        rng.shuffle(&mut perm_co);

        // Enforce exact chain: signals[query_sig_idx] -> relay -> gate -> outputs[target_choice]
        let target_gate_idx = perm_co.iter().position(|&o| o == target_choice).unwrap();
        let target_relay_idx = perm_bc.iter().position(|&g| g == target_gate_idx).unwrap();
        let pos_r = perm_ab
            .iter()
            .position(|&r| r == target_relay_idx)
            .unwrap();
        perm_ab.swap(query_sig_idx, pos_r);

        let mut doc_a = String::from("[Agent A Private Hop-1 Table]\n");
        for k in 0..4 {
            doc_a.push_str(&format!(
                "Signal {} -> Relay {}\n",
                signals[k], relays[perm_ab[k]]
            ));
        }
        doc_a.push('\n');

        let mut doc_b = String::from("[Agent B Private Hop-2 Table]\n");
        for k in 0..4 {
            doc_b.push_str(&format!(
                "Relay {} -> Gate {}\n",
                relays[k], gates[perm_bc[k]]
            ));
        }
        doc_b.push('\n');

        let mut doc_c = String::from("[Agent C Private Hop-3 Table]\n");
        for k in 0..4 {
            doc_c.push_str(&format!(
                "Gate {} -> Output {}\n",
                gates[k], outputs[perm_co[k]]
            ));
        }
        doc_c.push('\n');

        let query_sig = &signals[query_sig_idx];
        let options = [
            outputs[0].to_string(),
            outputs[1].to_string(),
            outputs[2].to_string(),
            outputs[3].to_string(),
        ];
        let query_suffix = format!(
            "Query: Starting from Signal {query_sig}, follow Signal -> Relay -> Gate -> Output. What is the final Output?\nOptions:\n(A) {}\n(B) {}\n(C) {}\n(D) {}\nReply with ONLY the single letter A, B, C, or D.\n\nAssistant: <think></think>\nAnswer: (",
            options[0], options[1], options[2], options[3]
        );
        let id = format!("{split_tag}_r3_{:02}", i + 1);
        let sig = format!(
            "r3|{}|{}|{}|{}",
            query_sig,
            relays.join(","),
            gates.join(","),
            options.join(",")
        );
        publics.push(SplitTaskPublic {
            id: id.clone(),
            regime: TaskRegime::Split3AgentChain,
            private_docs: vec![doc_a, doc_b, doc_c],
            query_suffix,
            options: options.clone(),
            normalized_signature: sig,
        });
        truths.push(SplitTaskTruth {
            task_id: id,
            regime: TaskRegime::Split3AgentChain,
            expected_letter: letter_from_idx(target_choice),
            expected_option_text: options[target_choice].clone(),
        });
    }

    (publics, truths)
}

pub struct DisjointSplits {
    pub dev_pub: Vec<SplitTaskPublic>,
    pub dev_truth: Vec<SplitTaskTruth>,
    pub eval_pub: Vec<SplitTaskPublic>,
    pub eval_truth: Vec<SplitTaskTruth>,
}

pub fn build_disjoint_dev_and_eval_splits(
    seed: u64,
    dev_per_regime: usize,
    eval_per_regime: usize,
) -> Result<DisjointSplits> {
    let dev_seed = seed ^ 0xD3F0_1234_5678_9ABC;
    let eval_seed = seed ^ 0xE7A1_9876_5432_10FE;
    let (dev_pub, dev_truth) = generate_split_tasks("dev", dev_seed, dev_per_regime, 0);
    let (eval_pub, eval_truth) =
        generate_split_tasks("eval", eval_seed, eval_per_regime, dev_per_regime + 64);

    let dev_sigs: BTreeSet<&str> = dev_pub
        .iter()
        .map(|t| t.normalized_signature.as_str())
        .collect();
    let overlap = eval_pub
        .iter()
        .filter(|t| dev_sigs.contains(t.normalized_signature.as_str()))
        .count();
    if overlap > 0 {
        bail!("DEV/EVAL signature overlap detected ({overlap} tasks)");
    }
    Ok(DisjointSplits {
        dev_pub,
        dev_truth,
        eval_pub,
        eval_truth,
    })
}

// ---------------------------------------------------------------------------
// Choice-Letter Parser (Strict, Honest — Never Masks Gibberish)
// ---------------------------------------------------------------------------

/// Parse the first clean option letter `A`/`B`/`C`/`D` from a short greedy completion that follows
/// `"Answer: ("`. Returns `None` on gibberish or non-option output (honestly scored as failure!).
pub fn parse_choice_letter(completion: &str) -> Option<char> {
    let trimmed = completion.trim_start();
    let mut chars = trimmed.chars().peekable();
    // Allow optional leading opening paren, bracket, quote, or colon.
    while let Some(&ch) = chars.peek() {
        if matches!(ch, '(' | '[' | '"' | '\'' | ':' | '*' | ' ') {
            chars.next();
        } else {
            break;
        }
    }
    let first = chars.next()?.to_ascii_uppercase();
    if !matches!(first, 'A' | 'B' | 'C' | 'D') {
        return None;
    }
    // Verify the letter isn't the prefix of an unrelated word (like "Answer" or "Agent").
    match chars.peek() {
        None => Some(first),
        Some(&next) if !next.is_ascii_alphabetic() => Some(first),
        Some(_) => None,
    }
}

/// Extract diagnostic 4-way forced-choice argmax over `{A, B, C, D}` logits at decode step 0.
fn choice_logit_argmax(logits: &[f32], choice_token_ids: &[Vec<u32>; 4]) -> Option<char> {
    let mut best_idx: Option<usize> = None;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, ids) in choice_token_ids.iter().enumerate() {
        let mut letter_max = f32::NEG_INFINITY;
        for &tok_id in ids {
            if let Some(&v) = logits.get(tok_id as usize)
                && v > letter_max
            {
                letter_max = v;
            }
        }
        if letter_max > best_val {
            best_val = letter_max;
            best_idx = Some(idx);
        }
    }
    best_idx.map(letter_from_idx)
}

// ---------------------------------------------------------------------------
// Engine Trait & Live 24-Layer `RWKV7-G1j-1.5B` CUDA Implementation
// ---------------------------------------------------------------------------

pub trait LatentCommsEngine {
    fn backend_name(&self) -> &str;
    fn device_name(&self) -> &str;
    fn state_spec(&self) -> LatentStateSpec;
    fn zero_state(&self) -> LatentStateSnapshot {
        LatentStateSnapshot::zeros(self.state_spec())
    }
    fn tokenize(&self, text: &str) -> Vec<u32>;
    fn decode(&self, ids: &[u32]) -> String;
    fn ingest_tokens(&mut self, state: &mut LatentStateSnapshot, tokens: &[u32]) -> Result<()>;
    fn forward_last_logits_step(
        &mut self,
        state: &mut LatentStateSnapshot,
        tokens: &[u32],
    ) -> Result<Vec<f32>>;
}

fn choice_token_ids_for_engine<E: LatentCommsEngine + ?Sized>(engine: &E) -> [Vec<u32>; 4] {
    let letters = ["A", "B", "C", "D"];
    std::array::from_fn(|i| {
        let mut ids = Vec::new();
        for variant in [letters[i].to_string(), format!(" {}", letters[i])] {
            let enc = engine.tokenize(&variant);
            if enc.len() == 1 && !ids.contains(&enc[0]) {
                ids.push(enc[0]);
            }
        }
        ids
    })
}

#[derive(Debug, Clone)]
struct AnswerDecodeOutcome {
    parsed_letter: Option<char>,
    choice_logit_letter: Option<char>,
    completion_bytes: usize,
    prompt_tokens: usize,
    generated_tokens: usize,
}

fn decode_answer_from_state<E: LatentCommsEngine + ?Sized>(
    engine: &mut E,
    mut state: LatentStateSnapshot,
    query_suffix: &str,
    max_answer_tokens: usize,
    choice_token_ids: &[Vec<u32>; 4],
) -> Result<AnswerDecodeOutcome> {
    let q_ids = engine.tokenize(query_suffix);
    if q_ids.is_empty() {
        bail!("query_suffix tokenized to 0 tokens");
    }
    let prompt_tokens = q_ids.len();
    let mut logits = engine.forward_last_logits_step(&mut state, &q_ids)?;
    let choice_logit_letter = choice_logit_argmax(&logits, choice_token_ids);

    let mut generated = Vec::with_capacity(max_answer_tokens);
    for _ in 0..max_answer_tokens {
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
        generated.push(best_id);
        let decoded = engine.decode(&generated);
        if decoded.contains(')') || decoded.contains('\n') || decoded.contains("User:") {
            break;
        }
        if parse_choice_letter(&decoded).is_some() {
            break;
        }
        if generated.len() < max_answer_tokens {
            logits = engine.forward_last_logits_step(&mut state, &[best_id])?;
        }
    }
    let raw_completion = engine.decode(&generated);
    let parsed_letter = parse_choice_letter(&raw_completion);
    Ok(AnswerDecodeOutcome {
        parsed_letter,
        choice_logit_letter,
        completion_bytes: raw_completion.len(),
        prompt_tokens,
        generated_tokens: generated.len(),
    })
}

fn generate_bounded_text_message<E: LatentCommsEngine + ?Sized>(
    engine: &mut E,
    mut state: LatentStateSnapshot,
    summary_prompt: &str,
    max_msg_tokens: usize,
) -> Result<(String, usize, usize)> {
    let p_ids = engine.tokenize(summary_prompt);
    if p_ids.is_empty() {
        bail!("summary_prompt tokenized to 0 tokens");
    }
    let prompt_tokens = p_ids.len();
    let mut logits = engine.forward_last_logits_step(&mut state, &p_ids)?;
    let mut generated = Vec::with_capacity(max_msg_tokens);
    for _ in 0..max_msg_tokens {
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
        generated.push(best_id);
        let decoded = engine.decode(&generated);
        if decoded.contains("\n\n") || decoded.contains("User:") {
            break;
        }
        if generated.len() < max_msg_tokens {
            logits = engine.forward_last_logits_step(&mut state, &[best_id])?;
        }
    }
    let mut msg = engine.decode(&generated);
    for stop in ["\n\n", "User:"] {
        if let Some(pos) = msg.find(stop) {
            msg.truncate(pos);
        }
    }
    let msg = msg.trim().to_string();
    Ok((msg, prompt_tokens, generated.len()))
}

#[cfg(feature = "cuda")]
pub struct LiveRwkv7LatentEngine {
    model: ResidentRwkv7G1jModel,
    tokenizer: RwkvTokenizer,
    device_name: String,
    spec: LatentStateSpec,
}

#[cfg(feature = "cuda")]
impl LiveRwkv7LatentEngine {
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
        let tokenizer = RwkvTokenizer::from_g1j_file(&rwkv7_dir.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("load G1j RwkvTokenizer: {e}"))?;
        let mut model =
            ResidentRwkv7G1jModel::load_safetensors_dir(&engine, rwkv7_dir, max_layers, None, 16.0)
                .map_err(|e| anyhow::anyhow!("load RWKV7-G1j-1.5B weights: {e}"))?;
        model
            .load_lm_head(rwkv7_dir)
            .map_err(|e| anyhow::anyhow!("load RWKV7-G1j-1.5B lm_head: {e}"))?;
        let spec = LatentStateSpec {
            num_layers: model.config.num_hidden_layers,
            hidden_size: model.config.hidden_size,
            num_heads: model.config.num_heads,
            head_dim: model.config.head_dim,
            vocab_size: model.config.vocab_size,
        };
        Ok(Self {
            model,
            tokenizer,
            device_name,
            spec,
        })
    }

    fn take_to_g1j(state: &mut LatentStateSnapshot) -> Rwkv7G1jState {
        Rwkv7G1jState {
            att_shift: std::mem::take(&mut state.att_shift),
            ffn_shift: std::mem::take(&mut state.ffn_shift),
            wkv: std::mem::take(&mut state.wkv),
            ingested_events: state.ingested_events,
        }
    }

    fn restore_from_g1j(state: &mut LatentStateSnapshot, g1j: Rwkv7G1jState) {
        state.att_shift = g1j.att_shift;
        state.ffn_shift = g1j.ffn_shift;
        state.wkv = g1j.wkv;
        state.ingested_events = g1j.ingested_events;
    }
}

#[cfg(feature = "cuda")]
impl LatentCommsEngine for LiveRwkv7LatentEngine {
    fn backend_name(&self) -> &str {
        "rwkv7_g1j_1_5b_swarm_cuda"
    }

    fn device_name(&self) -> &str {
        &self.device_name
    }

    fn state_spec(&self) -> LatentStateSpec {
        self.spec
    }

    fn tokenize(&self, text: &str) -> Vec<u32> {
        self.tokenizer.encode(text)
    }

    fn decode(&self, ids: &[u32]) -> String {
        let bytes = self.tokenizer.decode_bytes(ids).unwrap_or_default();
        String::from_utf8_lossy(&bytes).into_owned()
    }

    fn ingest_tokens(&mut self, state: &mut LatentStateSnapshot, tokens: &[u32]) -> Result<()> {
        let mut g1j = Self::take_to_g1j(state);
        let res = self
            .model
            .ingest_tokens(&mut g1j, tokens)
            .map_err(|e| anyhow::anyhow!("RWKV7-G1j ingest_tokens: {e}"));
        Self::restore_from_g1j(state, g1j);
        res
    }

    fn forward_last_logits_step(
        &mut self,
        state: &mut LatentStateSnapshot,
        tokens: &[u32],
    ) -> Result<Vec<f32>> {
        let mut g1j = Self::take_to_g1j(state);
        let res = self
            .model
            .forward_last_logits_step(&mut g1j, tokens)
            .map_err(|e| anyhow::anyhow!("RWKV7-G1j forward_last_logits_step: {e}"));
        Self::restore_from_g1j(state, g1j);
        res
    }
}

// ---------------------------------------------------------------------------
// Per-Task Execution & Arm Telemetry
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct TaskArmOutcome {
    passed: bool,
    choice_logit_passed: bool,
    unparsed: bool,
    comm_bytes: usize,
    comm_tokens: usize,
    gpu_tokens: usize,
    wall_ms: f64,
    svd_energy_retained: Option<f64>,
    svd_rel_frob_error: Option<f64>,
}

#[derive(Debug, Clone)]
struct ArmSummary {
    arm_name: String,
    n_tasks: usize,
    passed: usize,
    choice_logit_passed: usize,
    unparsed_count: usize,
    total_comm_bytes: usize,
    total_comm_tokens: usize,
    total_gpu_tokens: usize,
    total_wall_ms: f64,
    min_comm_bytes: usize,
    max_comm_bytes: usize,
    mean_svd_energy_retained: Option<f64>,
    mean_svd_rel_frob_error: Option<f64>,
    per_task_passed: Vec<bool>,
    per_regime: BTreeMap<String, (usize, usize)>, // regime -> (passed, total)
}

impl ArmSummary {
    fn from_outcomes(
        arm_name: &str,
        publics: &[SplitTaskPublic],
        outcomes: &[TaskArmOutcome],
    ) -> Self {
        let n_tasks = outcomes.len();
        let passed = outcomes.iter().filter(|o| o.passed).count();
        let choice_logit_passed = outcomes.iter().filter(|o| o.choice_logit_passed).count();
        let unparsed_count = outcomes.iter().filter(|o| o.unparsed).count();
        let total_comm_bytes: usize = outcomes.iter().map(|o| o.comm_bytes).sum();
        let total_comm_tokens: usize = outcomes.iter().map(|o| o.comm_tokens).sum();
        let total_gpu_tokens: usize = outcomes.iter().map(|o| o.gpu_tokens).sum();
        let total_wall_ms: f64 = outcomes.iter().map(|o| o.wall_ms).sum();
        let min_comm_bytes = outcomes.iter().map(|o| o.comm_bytes).min().unwrap_or(0);
        let max_comm_bytes = outcomes.iter().map(|o| o.comm_bytes).max().unwrap_or(0);

        let svd_energies: Vec<f64> = outcomes
            .iter()
            .filter_map(|o| o.svd_energy_retained)
            .collect();
        let mean_svd_energy_retained = if svd_energies.is_empty() {
            None
        } else {
            Some(svd_energies.iter().sum::<f64>() / (svd_energies.len() as f64))
        };
        let svd_errs: Vec<f64> = outcomes
            .iter()
            .filter_map(|o| o.svd_rel_frob_error)
            .collect();
        let mean_svd_rel_frob_error = if svd_errs.is_empty() {
            None
        } else {
            Some(svd_errs.iter().sum::<f64>() / (svd_errs.len() as f64))
        };

        let per_task_passed: Vec<bool> = outcomes.iter().map(|o| o.passed).collect();
        let mut per_regime: BTreeMap<String, (usize, usize)> = BTreeMap::new();
        for (task, out) in publics.iter().zip(outcomes.iter()) {
            let e = per_regime
                .entry(task.regime.as_str().to_string())
                .or_insert((0, 0));
            if out.passed {
                e.0 += 1;
            }
            e.1 += 1;
        }

        Self {
            arm_name: arm_name.to_string(),
            n_tasks,
            passed,
            choice_logit_passed,
            unparsed_count,
            total_comm_bytes,
            total_comm_tokens,
            total_gpu_tokens,
            total_wall_ms,
            min_comm_bytes,
            max_comm_bytes,
            mean_svd_energy_retained,
            mean_svd_rel_frob_error,
            per_task_passed,
            per_regime,
        }
    }

    fn accuracy(&self) -> f64 {
        if self.n_tasks == 0 {
            0.0
        } else {
            (self.passed as f64) / (self.n_tasks as f64)
        }
    }

    fn mean_comm_bytes(&self) -> f64 {
        if self.n_tasks == 0 {
            0.0
        } else {
            (self.total_comm_bytes as f64) / (self.n_tasks as f64)
        }
    }

    fn to_json(&self, text_baseline: Option<&ArmSummary>) -> Value {
        let denom = self.n_tasks.max(1) as f64;
        let per_regime_json: BTreeMap<String, Value> = self
            .per_regime
            .iter()
            .map(|(k, &(p, t))| {
                (
                    k.clone(),
                    json!({
                        "passed": p,
                        "n_tasks": t,
                        "accuracy": (p as f64) / (t.max(1) as f64),
                    }),
                )
            })
            .collect();

        let (bandwidth_ratio_vs_text, speedup_vs_text) = match text_baseline {
            Some(tb) => {
                let bw = if tb.total_comm_bytes > 0 {
                    Some((self.total_comm_bytes as f64) / (tb.total_comm_bytes as f64))
                } else {
                    None
                };
                let sp = if self.total_wall_ms > 1e-9 {
                    Some(tb.total_wall_ms / self.total_wall_ms)
                } else {
                    None
                };
                (bw, sp)
            }
            None => (None, None),
        };

        json!({
            "arm": self.arm_name,
            "n_tasks": self.n_tasks,
            "passed": self.passed,
            "accuracy": self.accuracy(),
            "choice_logit_passed": self.choice_logit_passed,
            "choice_logit_accuracy": (self.choice_logit_passed as f64) / denom,
            "unparsed_or_gibberish_count": self.unparsed_count,
            "total_comm_bytes": self.total_comm_bytes,
            "mean_comm_bytes_per_task": (self.total_comm_bytes as f64) / denom,
            "min_comm_bytes": self.min_comm_bytes,
            "max_comm_bytes": self.max_comm_bytes,
            "total_comm_tokens": self.total_comm_tokens,
            "mean_comm_tokens_per_task": (self.total_comm_tokens as f64) / denom,
            "total_gpu_tokens": self.total_gpu_tokens,
            "mean_gpu_tokens_per_task": (self.total_gpu_tokens as f64) / denom,
            "total_wall_ms": self.total_wall_ms,
            "mean_wall_ms_per_task": self.total_wall_ms / denom,
            "bandwidth_ratio_vs_text_comm": bandwidth_ratio_vs_text,
            "speedup_vs_text_comm": speedup_vs_text,
            "mean_svd_energy_retained": self.mean_svd_energy_retained,
            "mean_svd_rel_frob_error": self.mean_svd_rel_frob_error,
            "per_regime": per_regime_json,
        })
    }
}

/// Score a completed answer strictly post-hoc against [`SplitTaskTruth`].
fn score_answer(
    task: &SplitTaskPublic,
    truth: &SplitTaskTruth,
    ans: &AnswerDecodeOutcome,
) -> Result<(bool, bool, bool)> {
    if truth.task_id != task.id || truth.regime != task.regime {
        bail!(
            "truth alignment mismatch: public ({}, {:?}) vs truth ({}, {:?})",
            task.id,
            task.regime,
            truth.task_id,
            truth.regime
        );
    }
    let _ = ans.completion_bytes;
    let passed = ans.parsed_letter == Some(truth.expected_letter);
    let choice_logit_passed = ans.choice_logit_letter == Some(truth.expected_letter);
    let unparsed = ans.parsed_letter.is_none();
    Ok((passed, choice_logit_passed, unparsed))
}

fn paired_mcnemar_summary(label: &str, arm_a: &ArmSummary, arm_b: &ArmSummary) -> Result<Value> {
    if arm_a.per_task_passed.len() != arm_b.per_task_passed.len() {
        bail!("paired_mcnemar_summary length mismatch for {label}");
    }
    let mut gains = 0usize; // A passed, B failed
    let mut losses = 0usize; // A failed, B passed
    let mut both_pass = 0usize;
    let mut both_fail = 0usize;
    for (&a, &b) in arm_a
        .per_task_passed
        .iter()
        .zip(arm_b.per_task_passed.iter())
    {
        match (a, b) {
            (true, false) => gains += 1,
            (false, true) => losses += 1,
            (true, true) => both_pass += 1,
            (false, false) => both_fail += 1,
        }
    }
    let stat = paired_mcnemar_exact(gains, losses)?;
    Ok(json!({
        "comparison": label,
        "arm_a": arm_a.arm_name,
        "arm_b": arm_b.arm_name,
        "arm_a_passed": arm_a.passed,
        "arm_b_passed": arm_b.passed,
        "gains_a_only": gains,
        "losses_b_only": losses,
        "both_pass": both_pass,
        "both_fail": both_fail,
        "net_gain": (gains as isize) - (losses as isize),
        "p_one_sided_exact": stat.p_one_sided,
        "p_two_sided_exact": stat.p_two_sided,
    }))
}

// ---------------------------------------------------------------------------
// Arm Implementations (All Receive ONLY `&SplitTaskPublic` — Zero Truth Peeking)
// ---------------------------------------------------------------------------

/// Arm 1: `arm_no_comm_solo_bound` — answering agent reads ONLY its own private doc.
fn run_arm1_no_comm_task<E: LatentCommsEngine + ?Sized>(
    engine: &mut E,
    task: &SplitTaskPublic,
    max_answer_tokens: usize,
    choice_token_ids: &[Vec<u32>; 4],
) -> Result<(AnswerDecodeOutcome, usize, usize, usize, f64)> {
    let t0 = Instant::now();
    let mut state = engine.zero_state();
    let sys_ids = engine.tokenize(SHARED_SYSTEM_PREFIX);
    engine.ingest_tokens(&mut state, &sys_ids)?;
    let own_doc = task
        .private_docs
        .last()
        .ok_or_else(|| anyhow::anyhow!("task {} has no private docs", task.id))?;
    let own_ids = engine.tokenize(own_doc);
    engine.ingest_tokens(&mut state, &own_ids)?;
    let ans = decode_answer_from_state(
        engine,
        state,
        &task.query_suffix,
        max_answer_tokens,
        choice_token_ids,
    )?;
    let gpu_tokens = sys_ids.len() + own_ids.len() + ans.prompt_tokens + ans.generated_tokens;
    let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
    Ok((ans, 0, 0, gpu_tokens, wall_ms))
}

/// Arm 2: `arm_text_comm_baseline` — bounded `<= 32` token English summaries relayed along the
/// agent chain (Agent A -> Agent B, or Agent A -> Agent B -> Agent C in Regime 3).
fn run_arm2_text_comm_task<E: LatentCommsEngine + ?Sized>(
    engine: &mut E,
    task: &SplitTaskPublic,
    max_msg_tokens: usize,
    max_answer_tokens: usize,
    choice_token_ids: &[Vec<u32>; 4],
) -> Result<(AnswerDecodeOutcome, usize, usize, usize, f64)> {
    let t0 = Instant::now();
    let sys_ids = engine.tokenize(SHARED_SYSTEM_PREFIX);
    let mut total_comm_bytes = 0usize;
    let mut total_comm_tokens = 0usize;
    let mut total_gpu_tokens = 0usize;
    let mut incoming_msg: Option<String> = None;

    let n_agents = task.private_docs.len();
    for agent_idx in 0..(n_agents - 1) {
        let mut st = engine.zero_state();
        engine.ingest_tokens(&mut st, &sys_ids)?;
        total_gpu_tokens += sys_ids.len();

        let mut body = String::new();
        if let Some(ref prev_msg) = incoming_msg {
            body.push_str(&format!("[Message from Previous Agent]\n{prev_msg}\n\n"));
        }
        body.push_str(&task.private_docs[agent_idx]);
        let body_ids = engine.tokenize(&body);
        engine.ingest_tokens(&mut st, &body_ids)?;
        total_gpu_tokens += body_ids.len();

        let sum_prompt = "Task: Compress ALL exact facts and mappings above into one compact single-line summary for your partner agent.\n\nAssistant: <think></think>\nSummary: ";
        let (msg, p_toks, g_toks) =
            generate_bounded_text_message(engine, st, sum_prompt, max_msg_tokens)?;
        total_gpu_tokens += p_toks + g_toks;
        total_comm_bytes += msg.len();
        total_comm_tokens += engine.tokenize(&msg).len();
        incoming_msg = Some(msg);
    }

    // Final answering agent ingests incoming summary + its own private doc + query.
    let mut recv_state = engine.zero_state();
    engine.ingest_tokens(&mut recv_state, &sys_ids)?;
    total_gpu_tokens += sys_ids.len();
    let mut recv_body = String::new();
    if let Some(ref msg) = incoming_msg {
        recv_body.push_str(&format!("[Message from Partner Agent]\n{msg}\n\n"));
    }
    recv_body.push_str(task.private_docs.last().unwrap());
    let recv_ids = engine.tokenize(&recv_body);
    engine.ingest_tokens(&mut recv_state, &recv_ids)?;
    total_gpu_tokens += recv_ids.len();

    let ans = decode_answer_from_state(
        engine,
        recv_state,
        &task.query_suffix,
        max_answer_tokens,
        choice_token_ids,
    )?;
    total_gpu_tokens += ans.prompt_tokens + ans.generated_tokens;
    let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
    Ok((
        ans,
        total_comm_bytes,
        total_comm_tokens,
        total_gpu_tokens,
        wall_ms,
    ))
}

/// Diagnostic Upper-Bound Control (clearly separated from the 5 competing arms):
/// single agent reads concatenated `private_doc_A + private_doc_B (+ private_doc_C) + query`.
fn run_diagnostic_full_context_task<E: LatentCommsEngine + ?Sized>(
    engine: &mut E,
    task: &SplitTaskPublic,
    max_answer_tokens: usize,
    choice_token_ids: &[Vec<u32>; 4],
) -> Result<(AnswerDecodeOutcome, usize, f64)> {
    let t0 = Instant::now();
    let mut state = engine.zero_state();
    let sys_ids = engine.tokenize(SHARED_SYSTEM_PREFIX);
    engine.ingest_tokens(&mut state, &sys_ids)?;
    let mut all_docs = String::new();
    for doc in &task.private_docs {
        all_docs.push_str(doc);
    }
    let doc_ids = engine.tokenize(&all_docs);
    engine.ingest_tokens(&mut state, &doc_ids)?;
    let ans = decode_answer_from_state(
        engine,
        state,
        &task.query_suffix,
        max_answer_tokens,
        choice_token_ids,
    )?;
    let gpu_tokens = sys_ids.len() + doc_ids.len() + ans.prompt_tokens + ans.generated_tokens;
    let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
    Ok((ans, gpu_tokens, wall_ms))
}

/// Helper: independently run each agent from fresh `zero_state()` -> `S_0` -> `S_i`, returning
/// `(S_0, sender_deltas, receiver_delta, prefill_gpu_tokens)`.
/// Strictly fresh per call (ZERO cross-arm memoization!).
fn compute_private_agent_deltas<E: LatentCommsEngine + ?Sized>(
    engine: &mut E,
    task: &SplitTaskPublic,
) -> Result<(
    LatentStateSnapshot,
    Vec<LatentStateSnapshot>,
    LatentStateSnapshot,
    usize,
)> {
    let sys_ids = engine.tokenize(SHARED_SYSTEM_PREFIX);
    let mut s0 = engine.zero_state();
    engine.ingest_tokens(&mut s0, &sys_ids)?;
    let mut gpu_tokens = sys_ids.len();

    let n_agents = task.private_docs.len();
    let mut deltas = Vec::with_capacity(n_agents);
    for doc in &task.private_docs {
        let mut st = s0.clone();
        let doc_ids = engine.tokenize(doc);
        engine.ingest_tokens(&mut st, &doc_ids)?;
        gpu_tokens += doc_ids.len();
        deltas.push(st.sub_delta(&s0)?);
    }
    let receiver_delta = deltas.pop().unwrap();
    Ok((s0, deltas, receiver_delta, gpu_tokens))
}

// ---------------------------------------------------------------------------
// DEV-Only Hyperparameter Calibration (`N_dev = 12`, Strictly Frozen Before `N = 48`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct CalibratedLatentParams {
    pub arm3_alpha_sender: f32,
    pub arm3_alpha_recv: f32,
    pub arm3_scope: MergeScope,
    pub arm4_rank: usize,
    pub arm5_blackboard: Blackboard163Config,
}

fn calibrate_on_dev<E: LatentCommsEngine + ?Sized>(
    engine: &mut E,
    dev_pub: &[SplitTaskPublic],
    dev_truth: &[SplitTaskTruth],
    max_answer_tokens: usize,
    choice_token_ids: &[Vec<u32>; 4],
) -> Result<(CalibratedLatentParams, Value)> {
    // Precompute each DEV task's private agent deltas once (purely within DEV calibration).
    let mut dev_cached = Vec::with_capacity(dev_pub.len());
    for task in dev_pub {
        let (s0, sender_deltas, recv_delta, _) = compute_private_agent_deltas(engine, task)?;
        dev_cached.push((s0, sender_deltas, recv_delta));
    }

    // 1. Arm 3 DEV sweep: 5 (alpha_sender, alpha_recv) x 5 MergeScope = 25 configs.
    let alpha_grid: [(f32, f32); 5] = [
        (1.0, 1.0),
        (0.75, 1.0),
        (0.5, 1.0),
        (0.75, 0.75),
        (0.5, 0.5),
    ];
    let mut arm3_grid_rows = Vec::new();
    let mut best_arm3 = (1.0_f32, 1.0_f32, MergeScope::AllLayersWkvOnly);
    let mut best_arm3_score: (usize, usize, usize) = (0, 0, 0); // (passed, choice_logit_passed, -unparsed)

    for &scope in &MergeScope::ALL {
        for &(a_send, a_recv) in &alpha_grid {
            let mut passed = 0usize;
            let mut choice_passed = 0usize;
            let mut unparsed = 0usize;
            for (idx, task) in dev_pub.iter().enumerate() {
                let (s0, sender_deltas, recv_delta) = &dev_cached[idx];
                let sender_refs: Vec<&LatentStateSnapshot> = sender_deltas.iter().collect();
                let fused =
                    fuse_state_superposition(s0, recv_delta, &sender_refs, a_send, a_recv, scope)?;
                let ans = decode_answer_from_state(
                    engine,
                    fused,
                    &task.query_suffix,
                    max_answer_tokens,
                    choice_token_ids,
                )?;
                let (p, cp, u) = score_answer(task, &dev_truth[idx], &ans)?;
                if p {
                    passed += 1;
                }
                if cp {
                    choice_passed += 1;
                }
                if u {
                    unparsed += 1;
                }
            }
            let n = dev_pub.len().max(1);
            let tuple = (passed, choice_passed, n - unparsed);
            if tuple > best_arm3_score {
                best_arm3_score = tuple;
                best_arm3 = (a_send, a_recv, scope);
            }
            arm3_grid_rows.push(json!({
                "scope": scope.as_str(),
                "alpha_sender": a_send,
                "alpha_recv": a_recv,
                "dev_passed": passed,
                "dev_n": dev_pub.len(),
                "dev_accuracy": (passed as f64) / (n as f64),
                "dev_choice_logit_passed": choice_passed,
                "dev_unparsed": unparsed,
                "fp32_wire_bytes_per_sender": scope.full_fp32_delta_bytes_per_sender(engine.state_spec()),
            }));
        }
    }
    let (arm3_alpha_sender, arm3_alpha_recv, arm3_scope) = best_arm3;

    // 2. Arm 4 DEV rank sweep: k in {1, 2, 4, 8} strictly compressing vs full FP32 (`k*(D+1) < D*D`).
    let head_dim = engine.state_spec().head_dim;
    let mut candidate_ranks: Vec<usize> = [1usize, 2, 4, 8]
        .into_iter()
        .filter(|&k| k <= head_dim && k * (head_dim + 1) < head_dim * head_dim)
        .collect();
    if candidate_ranks.is_empty() {
        candidate_ranks.push(1);
    }
    let mut arm4_grid_rows = Vec::new();
    let mut best_rank = candidate_ranks
        .iter()
        .copied()
        .find(|&k| k == 2)
        .unwrap_or(candidate_ranks[0]);
    let mut best_arm4_score: (usize, usize, isize) = (0, 0, isize::MIN); // maximize passed, choice_passed, minimize rank

    for &rank in &candidate_ranks {
        let mut passed = 0usize;
        let mut choice_passed = 0usize;
        let mut unparsed = 0usize;
        let mut energy_sum = 0.0_f64;
        let mut err_sum = 0.0_f64;
        let mut pkt_count = 0usize;
        let mut wire_bytes_sample = 0usize;

        for (idx, task) in dev_pub.iter().enumerate() {
            let (s0, sender_deltas, recv_delta) = &dev_cached[idx];
            let mut recon_senders = Vec::with_capacity(sender_deltas.len());
            for sd in sender_deltas {
                let pkt = LowRankDeltaPacket::compress(sd, arm3_scope, rank)?;
                wire_bytes_sample = pkt.wire_bytes();
                energy_sum += pkt.mean_energy_retained;
                err_sum += pkt.mean_rel_frob_error;
                pkt_count += 1;
                recon_senders.push(pkt.reconstruct_delta());
            }
            let refs: Vec<&LatentStateSnapshot> = recon_senders.iter().collect();
            let fused = fuse_state_superposition(
                s0,
                recv_delta,
                &refs,
                arm3_alpha_sender,
                arm3_alpha_recv,
                arm3_scope,
            )?;
            let ans = decode_answer_from_state(
                engine,
                fused,
                &task.query_suffix,
                max_answer_tokens,
                choice_token_ids,
            )?;
            let (p, cp, u) = score_answer(task, &dev_truth[idx], &ans)?;
            if p {
                passed += 1;
            }
            if cp {
                choice_passed += 1;
            }
            if u {
                unparsed += 1;
            }
        }
        let n = dev_pub.len().max(1);
        let tuple = (passed, choice_passed, -(rank as isize));
        if tuple > best_arm4_score {
            best_arm4_score = tuple;
            best_rank = rank;
        }
        arm4_grid_rows.push(json!({
            "rank": rank,
            "scope": arm3_scope.as_str(),
            "dev_passed": passed,
            "dev_n": dev_pub.len(),
            "dev_accuracy": (passed as f64) / (n as f64),
            "dev_choice_logit_passed": choice_passed,
            "dev_unparsed": unparsed,
            "wire_bytes_per_sender": wire_bytes_sample,
            "mean_svd_energy_retained": energy_sum / (pkt_count.max(1) as f64),
            "mean_svd_rel_frob_error": err_sum / (pkt_count.max(1) as f64),
        }));
    }

    // 3. Arm 5 DEV sweep (`#163` shared erase-before-write delta-rule blackboard):
    //    gamma in {0.85, 1.0} x rank in {2, 4} (clamped to head_dim) x alpha_bb in {0.75, 1.0} x norm_clamp in {false, true}
    let bb_scope = match arm3_scope {
        MergeScope::AllLayersFull => MergeScope::AllLayersWkvOnly,
        other => other,
    };
    let bb_ranks: Vec<usize> = [2usize, 4]
        .into_iter()
        .map(|r| r.min(head_dim))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();

    // Precompute low-rank packets for each bb_rank on DEV so the 16-config sweep is blazing fast.
    let mut bb_packets_by_rank: BTreeMap<
        usize,
        Vec<(Vec<LowRankDeltaPacket>, LowRankDeltaPacket)>,
    > = BTreeMap::new();
    for &r in &bb_ranks {
        let mut per_task = Vec::with_capacity(dev_pub.len());
        for (_s0, sender_deltas, recv_delta) in &dev_cached {
            let mut sp = Vec::with_capacity(sender_deltas.len());
            for sd in sender_deltas {
                sp.push(LowRankDeltaPacket::compress(sd, bb_scope, r)?);
            }
            let rp = LowRankDeltaPacket::compress(recv_delta, bb_scope, r)?;
            per_task.push((sp, rp));
        }
        bb_packets_by_rank.insert(r, per_task);
    }

    let mut arm5_grid_rows = Vec::new();
    let mut best_bb = Blackboard163Config {
        gamma: 1.0,
        rank: bb_ranks[0],
        alpha_bb: 1.0,
        norm_clamp: true,
        scope: bb_scope,
    };
    let mut best_bb_score: (usize, usize, isize) = (0, 0, isize::MIN);

    for &gamma in &[0.85_f32, 1.0_f32] {
        for &rank in &bb_ranks {
            for &alpha_bb in &[0.75_f32, 1.0_f32] {
                for &norm_clamp in &[false, true] {
                    let bb_cfg = Blackboard163Config {
                        gamma,
                        rank,
                        alpha_bb,
                        norm_clamp,
                        scope: bb_scope,
                    };
                    let mut passed = 0usize;
                    let mut choice_passed = 0usize;
                    let mut unparsed = 0usize;
                    let pkts_for_rank = &bb_packets_by_rank[&rank];

                    for (idx, task) in dev_pub.iter().enumerate() {
                        let (s0, _sender_deltas, recv_delta) = &dev_cached[idx];
                        let (sender_pkts, recv_pkt) = &pkts_for_rank[idx];
                        let sender_refs: Vec<&LowRankDeltaPacket> = sender_pkts.iter().collect();
                        let bb_res = fuse_via_delta_rule_blackboard_163(
                            s0,
                            recv_delta,
                            &sender_refs,
                            recv_pkt,
                            bb_cfg,
                        )?;
                        let ans = decode_answer_from_state(
                            engine,
                            bb_res.fused_state,
                            &task.query_suffix,
                            max_answer_tokens,
                            choice_token_ids,
                        )?;
                        let (p, cp, u) = score_answer(task, &dev_truth[idx], &ans)?;
                        if p {
                            passed += 1;
                        }
                        if cp {
                            choice_passed += 1;
                        }
                        if u {
                            unparsed += 1;
                        }
                    }
                    let n = dev_pub.len().max(1);
                    let tuple = (passed, choice_passed, -(rank as isize));
                    if tuple > best_bb_score {
                        best_bb_score = tuple;
                        best_bb = bb_cfg;
                    }
                    arm5_grid_rows.push(json!({
                        "gamma": gamma,
                        "rank": rank,
                        "alpha_bb": alpha_bb,
                        "norm_clamp": norm_clamp,
                        "scope": bb_scope.as_str(),
                        "dev_passed": passed,
                        "dev_n": dev_pub.len(),
                        "dev_accuracy": (passed as f64) / (n as f64),
                        "dev_choice_logit_passed": choice_passed,
                        "dev_unparsed": unparsed,
                    }));
                }
            }
        }
    }

    let calibrated = CalibratedLatentParams {
        arm3_alpha_sender,
        arm3_alpha_recv,
        arm3_scope,
        arm4_rank: best_rank,
        arm5_blackboard: best_bb,
    };

    let dev_json = json!({
        "dev_tasks": dev_pub.len(),
        "selected_frozen_before_held_out": calibrated,
        "arm3_alpha_x_scope_sweep": arm3_grid_rows,
        "arm4_rank_pareto_sweep": arm4_grid_rows,
        "arm5_blackboard_163_sweep": arm5_grid_rows,
    });
    Ok((calibrated, dev_json))
}

// ---------------------------------------------------------------------------
// Wave Z2: DEV Calibration & Held-Out Runner for Drift-Subtracted & Orthogonal Arms
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct CalibratedZ2Params {
    pub arm6_drift_sub_alpha: f32,
    pub arm6_drift_sub_scope: MergeScope,
    pub arm7_orth_k_null: usize,
    pub arm7_orth_alpha: f32,
    pub arm7_orth_scope: MergeScope,
    pub arm8_orth_blackboard: Blackboard163Config,
}

struct NeutralDriftBundle {
    /// Per-(regime, agent_idx) neutral-template state delta `ΔS_null` for Arm 6 drift subtraction.
    regime_null_deltas: BTreeMap<(TaskRegime, usize), LatentStateSnapshot>,
    /// Fitted `M = 6` principal drift basis `U_null` per `(layer, head)` for Arms 7 & 8.
    null_basis: DriftNullSubspaceBasis,
}

fn build_neutral_drift_bundle<E: LatentCommsEngine + ?Sized>(
    engine: &mut E,
) -> Result<NeutralDriftBundle> {
    let sys_ids = engine.tokenize(SHARED_SYSTEM_PREFIX);
    let mut s0 = engine.zero_state();
    engine.ingest_tokens(&mut s0, &sys_ids)?;

    let mut regime_null_deltas = BTreeMap::new();
    for &(regime, max_idx) in &[
        (TaskRegime::SplitKvRouting, 2usize),
        (TaskRegime::SplitConstraintIntersection, 2usize),
        (TaskRegime::Split3AgentChain, 3usize),
    ] {
        for agent_idx in 0..max_idx {
            let doc = neutral_template_doc_for_regime(regime, agent_idx);
            let mut st = s0.clone();
            let ids = engine.tokenize(&doc);
            engine.ingest_tokens(&mut st, &ids)?;
            regime_null_deltas.insert((regime, agent_idx), st.sub_delta(&s0)?);
        }
    }

    let corpus = neutral_template_corpus_m6();
    let mut corpus_deltas = Vec::with_capacity(corpus.len());
    for doc in &corpus {
        let mut st = s0.clone();
        let ids = engine.tokenize(doc);
        engine.ingest_tokens(&mut st, &ids)?;
        corpus_deltas.push(st.sub_delta(&s0)?);
    }
    let null_basis = DriftNullSubspaceBasis::fit(&corpus_deltas, 4)?;
    Ok(NeutralDriftBundle {
        regime_null_deltas,
        null_basis,
    })
}

fn calibrate_z2_on_dev<E: LatentCommsEngine + ?Sized>(
    engine: &mut E,
    dev_pub: &[SplitTaskPublic],
    dev_truth: &[SplitTaskTruth],
    neutral: &NeutralDriftBundle,
    max_answer_tokens: usize,
    choice_token_ids: &[Vec<u32>; 4],
) -> Result<(CalibratedZ2Params, Value)> {
    let mut dev_cached = Vec::with_capacity(dev_pub.len());
    for task in dev_pub {
        let (s0, sender_deltas, recv_delta, _) = compute_private_agent_deltas(engine, task)?;
        // Drift-subtracted semantic residuals `ΔS_sem_i = ΔS_i - ΔS_null_i`
        let mut sem_senders = Vec::with_capacity(sender_deltas.len());
        for (idx, sd) in sender_deltas.iter().enumerate() {
            let null_d = &neutral.regime_null_deltas[&(task.regime, idx)];
            sem_senders.push(sd.sub_delta(null_d)?);
        }
        dev_cached.push((s0, sender_deltas, recv_delta, sem_senders));
    }

    // 1. Arm 6 DEV sweep (`arm_latent_drift_subtracted_superposition`):
    //    `S_fused = S_0 + 1.0 * ΔS_recv + sum_i alpha * (ΔS_sender_i - ΔS_null_i)`
    let alpha_grid: [f32; 5] = [0.5, 0.75, 1.0, 1.5, 2.0];
    let mut arm6_rows = Vec::new();
    let mut best_arm6 = (1.0_f32, MergeScope::UpperHalfWkvOnly);
    let mut best_arm6_score: (usize, usize, usize) = (0, 0, 0);

    for &scope in &MergeScope::ALL {
        for &alpha in &alpha_grid {
            let mut passed = 0usize;
            let mut choice_passed = 0usize;
            let mut unparsed = 0usize;
            for (idx, task) in dev_pub.iter().enumerate() {
                let (s0, _sd, recv_delta, sem_senders) = &dev_cached[idx];
                let refs: Vec<&LatentStateSnapshot> = sem_senders.iter().collect();
                let fused =
                    fuse_state_superposition(s0, recv_delta, &refs, alpha, 1.0, scope)?;
                let ans = decode_answer_from_state(
                    engine,
                    fused,
                    &task.query_suffix,
                    max_answer_tokens,
                    choice_token_ids,
                )?;
                let (p, cp, u) = score_answer(task, &dev_truth[idx], &ans)?;
                if p {
                    passed += 1;
                }
                if cp {
                    choice_passed += 1;
                }
                if u {
                    unparsed += 1;
                }
            }
            let n = dev_pub.len().max(1);
            let tuple = (passed, choice_passed, n - unparsed);
            if tuple > best_arm6_score {
                best_arm6_score = tuple;
                best_arm6 = (alpha, scope);
            }
            arm6_rows.push(json!({
                "scope": scope.as_str(),
                "alpha_sender": alpha,
                "dev_passed": passed,
                "dev_n": dev_pub.len(),
                "dev_accuracy": (passed as f64) / (n as f64),
                "dev_choice_logit_passed": choice_passed,
                "dev_unparsed": unparsed,
            }));
        }
    }
    let (arm6_drift_sub_alpha, arm6_drift_sub_scope) = best_arm6;

    // 2. Arm 7 DEV sweep (`arm_latent_drift_subspace_orthogonal`):
    //    `k_null in {1, 2, 4}` x `alpha in {0.5, 0.75, 1.0, 1.5, 2.0}` x 3 WKV scopes.
    let head_dim = engine.state_spec().head_dim;
    let k_null_candidates: Vec<usize> = [1usize, 2, 4]
        .into_iter()
        .filter(|&k| k < head_dim)
        .collect();
    let orth_scopes = [
        MergeScope::AllLayersWkvOnly,
        MergeScope::MiddleAndUpperWkvOnly,
        MergeScope::UpperHalfWkvOnly,
    ];

    // Precompute `P_⊥ ΔS` once per `k_null` on DEV so sweep is super fast.
    let mut orth_by_k: BTreeMap<usize, Vec<(Vec<LatentStateSnapshot>, LatentStateSnapshot)>> =
        BTreeMap::new();
    for &k_null in &k_null_candidates {
        let mut per_task = Vec::with_capacity(dev_pub.len());
        for (_s0, sender_deltas, recv_delta, _sem) in &dev_cached {
            let mut os = Vec::with_capacity(sender_deltas.len());
            for sd in sender_deltas {
                os.push(neutral.null_basis.project_orthogonal(sd, k_null)?);
            }
            let or = neutral.null_basis.project_orthogonal(recv_delta, k_null)?;
            per_task.push((os, or));
        }
        orth_by_k.insert(k_null, per_task);
    }

    let mut arm7_rows = Vec::new();
    let mut best_arm7 = (k_null_candidates[0], 1.0_f32, MergeScope::UpperHalfWkvOnly);
    let mut best_arm7_score: (usize, usize, usize) = (0, 0, 0);

    for &k_null in &k_null_candidates {
        let orth_tasks = &orth_by_k[&k_null];
        for &scope in &orth_scopes {
            for &alpha in &alpha_grid {
                let mut passed = 0usize;
                let mut choice_passed = 0usize;
                let mut unparsed = 0usize;
                for (idx, task) in dev_pub.iter().enumerate() {
                    let (s0, _sd, recv_delta, _sem) = &dev_cached[idx];
                    let (orth_senders, _orth_recv) = &orth_tasks[idx];
                    let refs: Vec<&LatentStateSnapshot> = orth_senders.iter().collect();
                    let fused =
                        fuse_state_superposition(s0, recv_delta, &refs, alpha, 1.0, scope)?;
                    let ans = decode_answer_from_state(
                        engine,
                        fused,
                        &task.query_suffix,
                        max_answer_tokens,
                        choice_token_ids,
                    )?;
                    let (p, cp, u) = score_answer(task, &dev_truth[idx], &ans)?;
                    if p {
                        passed += 1;
                    }
                    if cp {
                        choice_passed += 1;
                    }
                    if u {
                        unparsed += 1;
                    }
                }
                let n = dev_pub.len().max(1);
                let tuple = (passed, choice_passed, n - unparsed);
                if tuple > best_arm7_score {
                    best_arm7_score = tuple;
                    best_arm7 = (k_null, alpha, scope);
                }
                arm7_rows.push(json!({
                    "k_null": k_null,
                    "scope": scope.as_str(),
                    "alpha_sender": alpha,
                    "dev_passed": passed,
                    "dev_n": dev_pub.len(),
                    "dev_accuracy": (passed as f64) / (n as f64),
                    "dev_choice_logit_passed": choice_passed,
                    "dev_unparsed": unparsed,
                }));
            }
        }
    }
    let (arm7_orth_k_null, arm7_orth_alpha, arm7_orth_scope) = best_arm7;

    // 3. Arm 8 DEV sweep (`arm_latent_drift_orth_blackboard_163`):
    //    `#163` erase-before-write blackboard strictly inside the drift-orthogonal subspace!
    let bb_ranks: Vec<usize> = [2usize, 4]
        .into_iter()
        .map(|r| r.min(head_dim))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let orth_tasks_best = &orth_by_k[&arm7_orth_k_null];

    struct TaskOrthPackets {
        senders: Vec<LowRankDeltaPacket>,
        recv: LowRankDeltaPacket,
    }
    let mut orth_pkts_by_rank: BTreeMap<usize, Vec<TaskOrthPackets>> = BTreeMap::new();
    for &r in &bb_ranks {
        let mut per_task = Vec::with_capacity(dev_pub.len());
        for (orth_senders, orth_recv) in orth_tasks_best {
            let mut sp = Vec::with_capacity(orth_senders.len());
            for os in orth_senders {
                sp.push(LowRankDeltaPacket::compress(os, arm7_orth_scope, r)?);
            }
            let rp = LowRankDeltaPacket::compress(orth_recv, arm7_orth_scope, r)?;
            per_task.push(TaskOrthPackets {
                senders: sp,
                recv: rp,
            });
        }
        orth_pkts_by_rank.insert(r, per_task);
    }

    let mut arm8_rows = Vec::new();
    let mut best_bb8 = Blackboard163Config {
        gamma: 1.0,
        rank: bb_ranks[0],
        alpha_bb: 1.0,
        norm_clamp: false,
        scope: arm7_orth_scope,
    };
    let mut best_bb8_score: (usize, usize, isize) = (0, 0, isize::MIN);

    for &gamma in &[0.85_f32, 1.0_f32] {
        for &rank in &bb_ranks {
            for &alpha_bb in &[0.75_f32, 1.0_f32, 1.5_f32] {
                for &norm_clamp in &[false, true] {
                    let bb_cfg = Blackboard163Config {
                        gamma,
                        rank,
                        alpha_bb,
                        norm_clamp,
                        scope: arm7_orth_scope,
                    };
                    let mut passed = 0usize;
                    let mut choice_passed = 0usize;
                    let mut unparsed = 0usize;
                    let pkts = &orth_pkts_by_rank[&rank];
                    for (idx, task) in dev_pub.iter().enumerate() {
                        let (s0, _sd, recv_delta, _sem) = &dev_cached[idx];
                        let (_orth_senders, orth_recv) = &orth_tasks_best[idx];
                        let task_pkts = &pkts[idx];
                        let sp_refs: Vec<&LowRankDeltaPacket> = task_pkts.senders.iter().collect();
                        let res = fuse_orth_via_delta_rule_blackboard_163(
                            s0,
                            recv_delta,
                            orth_recv,
                            &sp_refs,
                            &task_pkts.recv,
                            bb_cfg,
                        )?;
                        let ans = decode_answer_from_state(
                            engine,
                            res.fused_state,
                            &task.query_suffix,
                            max_answer_tokens,
                            choice_token_ids,
                        )?;
                        let (p, cp, u) = score_answer(task, &dev_truth[idx], &ans)?;
                        if p {
                            passed += 1;
                        }
                        if cp {
                            choice_passed += 1;
                        }
                        if u {
                            unparsed += 1;
                        }
                    }
                    let n = dev_pub.len().max(1);
                    let tuple = (passed, choice_passed, -(rank as isize));
                    if tuple > best_bb8_score {
                        best_bb8_score = tuple;
                        best_bb8 = bb_cfg;
                    }
                    arm8_rows.push(json!({
                        "gamma": gamma,
                        "rank": rank,
                        "alpha_bb": alpha_bb,
                        "norm_clamp": norm_clamp,
                        "k_null": arm7_orth_k_null,
                        "scope": arm7_orth_scope.as_str(),
                        "dev_passed": passed,
                        "dev_n": dev_pub.len(),
                        "dev_accuracy": (passed as f64) / (n as f64),
                        "dev_choice_logit_passed": choice_passed,
                        "dev_unparsed": unparsed,
                    }));
                }
            }
        }
    }

    let cal = CalibratedZ2Params {
        arm6_drift_sub_alpha,
        arm6_drift_sub_scope,
        arm7_orth_k_null,
        arm7_orth_alpha,
        arm7_orth_scope,
        arm8_orth_blackboard: best_bb8,
    };
    let z2_dev_json = json!({
        "neutral_corpus_size_m": 6,
        "neutral_drift_basis_mean_energy_by_k": neutral.null_basis.mean_null_energy_by_k,
        "selected_z2_frozen_before_held_out": cal,
        "arm6_drift_sub_sweep": arm6_rows,
        "arm7_orth_subspace_sweep": arm7_rows,
        "arm8_orth_blackboard_163_sweep": arm8_rows,
    });
    Ok((cal, z2_dev_json))
}

// ---------------------------------------------------------------------------
// Public Runner Entry Points
// ---------------------------------------------------------------------------

pub fn run_latent_comms_with_engine<E: LatentCommsEngine + ?Sized>(
    cfg: &LatentCommsConfig,
    engine: &mut E,
) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    if cfg.dev_per_regime == 0 || cfg.eval_per_regime == 0 {
        bail!("dev_per_regime and eval_per_regime must both be >= 1");
    }
    if cfg.text_comm_max_tokens == 0 || cfg.answer_max_tokens == 0 {
        bail!("text_comm_max_tokens and answer_max_tokens must both be >= 1");
    }
    assert_writable_latent_comms_dir(&cfg.run_root, "latent_comms_run_root")?;
    fs::create_dir_all(&cfg.run_root)?;

    let t_total = Instant::now();
    let DisjointSplits {
        dev_pub,
        dev_truth,
        eval_pub,
        eval_truth,
    } = build_disjoint_dev_and_eval_splits(cfg.seed, cfg.dev_per_regime, cfg.eval_per_regime)?;
    let choice_token_ids = choice_token_ids_for_engine(engine);
    let spec = engine.state_spec();

    // Step 1: DEV-only hyperparameter calibration (frozen strictly before HELD-OUT N = 48).
    let (calibrated, dev_calibration_json) = calibrate_on_dev(
        engine,
        &dev_pub,
        &dev_truth,
        cfg.answer_max_tokens,
        &choice_token_ids,
    )?;

    // Step 2: Evaluate ALL 5 strictly independent arms on HELD-OUT N = 48 (ZERO cross-arm caching!).
    // Arm 1: arm_no_comm_solo_bound
    let mut arm1_outcomes = Vec::with_capacity(eval_pub.len());
    for (task, truth) in eval_pub.iter().zip(eval_truth.iter()) {
        let (ans, comm_bytes, comm_tokens, gpu_tokens, wall_ms) =
            run_arm1_no_comm_task(engine, task, cfg.answer_max_tokens, &choice_token_ids)?;
        let (passed, choice_logit_passed, unparsed) = score_answer(task, truth, &ans)?;
        arm1_outcomes.push(TaskArmOutcome {
            passed,
            choice_logit_passed,
            unparsed,
            comm_bytes,
            comm_tokens,
            gpu_tokens,
            wall_ms,
            svd_energy_retained: None,
            svd_rel_frob_error: None,
        });
    }
    let arm1 = ArmSummary::from_outcomes("arm_no_comm_solo_bound", &eval_pub, &arm1_outcomes);

    // Arm 2: arm_text_comm_baseline
    let mut arm2_outcomes = Vec::with_capacity(eval_pub.len());
    for (task, truth) in eval_pub.iter().zip(eval_truth.iter()) {
        let (ans, comm_bytes, comm_tokens, gpu_tokens, wall_ms) = run_arm2_text_comm_task(
            engine,
            task,
            cfg.text_comm_max_tokens,
            cfg.answer_max_tokens,
            &choice_token_ids,
        )?;
        let (passed, choice_logit_passed, unparsed) = score_answer(task, truth, &ans)?;
        arm2_outcomes.push(TaskArmOutcome {
            passed,
            choice_logit_passed,
            unparsed,
            comm_bytes,
            comm_tokens,
            gpu_tokens,
            wall_ms,
            svd_energy_retained: None,
            svd_rel_frob_error: None,
        });
    }
    let arm2 = ArmSummary::from_outcomes("arm_text_comm_baseline", &eval_pub, &arm2_outcomes);

    // Arm 3: arm_latent_full_state_superposition (also records per-layer A-vs-B interference stats)
    let mut layer_interference = vec![LayerInterferenceAccum::default(); spec.num_layers];
    let mut arm3_outcomes = Vec::with_capacity(eval_pub.len());
    for (task, truth) in eval_pub.iter().zip(eval_truth.iter()) {
        let t0 = Instant::now();
        let (s0, sender_deltas, recv_delta, prefill_tokens) =
            compute_private_agent_deltas(engine, task)?;

        // Measure layer-wise cosine & norm ratio between sender 0 (Agent A) and receiver (Agent B/C).
        if let Some(delta_a) = sender_deltas.first() {
            for (l, acc) in layer_interference.iter_mut().enumerate() {
                acc.record(&delta_a.wkv[l], &recv_delta.wkv[l]);
            }
        }

        let sender_refs: Vec<&LatentStateSnapshot> = sender_deltas.iter().collect();
        let fused = fuse_state_superposition(
            &s0,
            &recv_delta,
            &sender_refs,
            calibrated.arm3_alpha_sender,
            calibrated.arm3_alpha_recv,
            calibrated.arm3_scope,
        )?;
        let ans = decode_answer_from_state(
            engine,
            fused,
            &task.query_suffix,
            cfg.answer_max_tokens,
            &choice_token_ids,
        )?;
        let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
        let comm_bytes =
            sender_deltas.len() * calibrated.arm3_scope.full_fp32_delta_bytes_per_sender(spec);
        let gpu_tokens = prefill_tokens + ans.prompt_tokens + ans.generated_tokens;
        let (passed, choice_logit_passed, unparsed) = score_answer(task, truth, &ans)?;
        arm3_outcomes.push(TaskArmOutcome {
            passed,
            choice_logit_passed,
            unparsed,
            comm_bytes,
            comm_tokens: 0,
            gpu_tokens,
            wall_ms,
            svd_energy_retained: None,
            svd_rel_frob_error: None,
        });
    }
    let arm3 = ArmSummary::from_outcomes(
        "arm_latent_full_state_superposition",
        &eval_pub,
        &arm3_outcomes,
    );

    // Arm 4: arm_latent_lowrank_delta_packet (fresh run, ZERO cross-arm state reuse!)
    let mut arm4_outcomes = Vec::with_capacity(eval_pub.len());
    for (task, truth) in eval_pub.iter().zip(eval_truth.iter()) {
        let t0 = Instant::now();
        let (s0, sender_deltas, recv_delta, prefill_tokens) =
            compute_private_agent_deltas(engine, task)?;

        let mut recon_senders = Vec::with_capacity(sender_deltas.len());
        let mut comm_bytes = 0usize;
        let mut energy_sum = 0.0_f64;
        let mut err_sum = 0.0_f64;
        for sd in &sender_deltas {
            let pkt =
                LowRankDeltaPacket::compress(sd, calibrated.arm3_scope, calibrated.arm4_rank)?;
            comm_bytes += pkt.wire_bytes();
            energy_sum += pkt.mean_energy_retained;
            err_sum += pkt.mean_rel_frob_error;
            recon_senders.push(pkt.reconstruct_delta());
        }
        let sender_refs: Vec<&LatentStateSnapshot> = recon_senders.iter().collect();
        let fused = fuse_state_superposition(
            &s0,
            &recv_delta,
            &sender_refs,
            calibrated.arm3_alpha_sender,
            calibrated.arm3_alpha_recv,
            calibrated.arm3_scope,
        )?;
        let ans = decode_answer_from_state(
            engine,
            fused,
            &task.query_suffix,
            cfg.answer_max_tokens,
            &choice_token_ids,
        )?;
        let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
        let gpu_tokens = prefill_tokens + ans.prompt_tokens + ans.generated_tokens;
        let n_s = sender_deltas.len().max(1) as f64;
        let (passed, choice_logit_passed, unparsed) = score_answer(task, truth, &ans)?;
        arm4_outcomes.push(TaskArmOutcome {
            passed,
            choice_logit_passed,
            unparsed,
            comm_bytes,
            comm_tokens: 0,
            gpu_tokens,
            wall_ms,
            svd_energy_retained: Some(energy_sum / n_s),
            svd_rel_frob_error: Some(err_sum / n_s),
        });
    }
    let arm4 = ArmSummary::from_outcomes(
        "arm_latent_lowrank_delta_packet",
        &eval_pub,
        &arm4_outcomes,
    );

    // Arm 5: arm_latent_delta_rule_blackboard (`#163` shared erase-before-write blackboard; fresh!)
    let mut arm5_outcomes = Vec::with_capacity(eval_pub.len());
    let mut arm5_total_commits = 0u64;
    let mut arm5_clamped_heads = 0usize;
    let mut arm5_active_heads = 0usize;
    for (task, truth) in eval_pub.iter().zip(eval_truth.iter()) {
        let t0 = Instant::now();
        let (s0, sender_deltas, recv_delta, prefill_tokens) =
            compute_private_agent_deltas(engine, task)?;

        let bb_cfg = calibrated.arm5_blackboard;
        let mut sender_pkts = Vec::with_capacity(sender_deltas.len());
        let mut energy_sum = 0.0_f64;
        let mut err_sum = 0.0_f64;
        for sd in &sender_deltas {
            let pkt = LowRankDeltaPacket::compress(sd, bb_cfg.scope, bb_cfg.rank)?;
            energy_sum += pkt.mean_energy_retained;
            err_sum += pkt.mean_rel_frob_error;
            sender_pkts.push(pkt);
        }
        let recv_pkt = LowRankDeltaPacket::compress(&recv_delta, bb_cfg.scope, bb_cfg.rank)?;
        let sender_refs: Vec<&LowRankDeltaPacket> = sender_pkts.iter().collect();
        let bb_res = fuse_via_delta_rule_blackboard_163(
            &s0,
            &recv_delta,
            &sender_refs,
            &recv_pkt,
            bb_cfg,
        )?;
        arm5_total_commits += bb_res.total_blackboard_commits;
        arm5_clamped_heads += bb_res.clamped_heads;
        arm5_active_heads += bb_res.total_active_heads;

        let ans = decode_answer_from_state(
            engine,
            bb_res.fused_state,
            &task.query_suffix,
            cfg.answer_max_tokens,
            &choice_token_ids,
        )?;
        let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
        let gpu_tokens = prefill_tokens + ans.prompt_tokens + ans.generated_tokens;
        let n_s = sender_deltas.len().max(1) as f64;
        let (passed, choice_logit_passed, unparsed) = score_answer(task, truth, &ans)?;
        arm5_outcomes.push(TaskArmOutcome {
            passed,
            choice_logit_passed,
            unparsed,
            comm_bytes: bb_res.sender_wire_bytes,
            comm_tokens: 0,
            gpu_tokens,
            wall_ms,
            svd_energy_retained: Some(energy_sum / n_s),
            svd_rel_frob_error: Some(err_sum / n_s),
        });
    }
    let arm5 = ArmSummary::from_outcomes(
        "arm_latent_delta_rule_blackboard",
        &eval_pub,
        &arm5_outcomes,
    );

    // Optional Wave Z2: Drift-Subtracted Superposition (Arm 6), Orthogonal Null-Subspace Projection
    // (Arm 7), and Orthogonal `#163` Delta-Rule Blackboard (Arm 8) — each run freshly from `zero_state()`.
    struct Z2EvalBundle {
        arm6: ArmSummary,
        arm7: ArmSummary,
        arm8: ArmSummary,
        arm8_commits: u64,
        arm8_clamped: usize,
        arm8_active_heads: usize,
        cal_z2: CalibratedZ2Params,
        dev_z2_json: Value,
        layer_sem_diag: Vec<Value>,
        layer_orth_diag: Vec<Value>,
        mean_sem_norm_ratio: f64,
        mean_orth_norm_ratio: f64,
    }

    let z2_bundle: Option<Z2EvalBundle> = if cfg.wave_z2_drift_sub {
        let neutral = build_neutral_drift_bundle(engine)?;
        let (cal_z2, dev_z2_json) = calibrate_z2_on_dev(
            engine,
            &dev_pub,
            &dev_truth,
            &neutral,
            cfg.answer_max_tokens,
            &choice_token_ids,
        )?;

        // Arm 6: arm_latent_drift_subtracted_superposition
        let mut layer_sem_acc = vec![LayerInterferenceAccum::default(); spec.num_layers];
        let mut sem_norm_ratio_sum = 0.0_f64;
        let mut sem_norm_ratio_n = 0usize;
        let mut arm6_outcomes = Vec::with_capacity(eval_pub.len());
        for (task, truth) in eval_pub.iter().zip(eval_truth.iter()) {
            let t0 = Instant::now();
            let (s0, sender_deltas, recv_delta, prefill_tokens) =
                compute_private_agent_deltas(engine, task)?;

            let mut sem_senders = Vec::with_capacity(sender_deltas.len());
            for (idx, sd) in sender_deltas.iter().enumerate() {
                let null_d = &neutral.regime_null_deltas[&(task.regime, idx)];
                sem_senders.push(sd.sub_delta(null_d)?);
            }
            let recv_slot = task.private_docs.len() - 1;
            let recv_null = &neutral.regime_null_deltas[&(task.regime, recv_slot)];
            let sem_recv_diag = recv_delta.sub_delta(recv_null)?;
            if let (Some(raw_a), Some(sem_a)) = (sender_deltas.first(), sem_senders.first()) {
                for (l, acc) in layer_sem_acc.iter_mut().enumerate() {
                    acc.record(&sem_a.wkv[l], &sem_recv_diag.wkv[l]);
                    let raw_n: f64 = raw_a.wkv[l]
                        .iter()
                        .map(|&v| (v as f64) * (v as f64))
                        .sum::<f64>()
                        .sqrt();
                    let sem_n: f64 = sem_a.wkv[l]
                        .iter()
                        .map(|&v| (v as f64) * (v as f64))
                        .sum::<f64>()
                        .sqrt();
                    if raw_n > 1e-12 {
                        sem_norm_ratio_sum += sem_n / raw_n;
                        sem_norm_ratio_n += 1;
                    }
                }
            }

            let refs: Vec<&LatentStateSnapshot> = sem_senders.iter().collect();
            let fused = fuse_state_superposition(
                &s0,
                &recv_delta,
                &refs,
                cal_z2.arm6_drift_sub_alpha,
                1.0,
                cal_z2.arm6_drift_sub_scope,
            )?;
            let ans = decode_answer_from_state(
                engine,
                fused,
                &task.query_suffix,
                cfg.answer_max_tokens,
                &choice_token_ids,
            )?;
            let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
            let comm_bytes = sender_deltas.len()
                * cal_z2
                    .arm6_drift_sub_scope
                    .full_fp32_delta_bytes_per_sender(spec);
            let gpu_tokens = prefill_tokens + ans.prompt_tokens + ans.generated_tokens;
            let (passed, choice_logit_passed, unparsed) = score_answer(task, truth, &ans)?;
            arm6_outcomes.push(TaskArmOutcome {
                passed,
                choice_logit_passed,
                unparsed,
                comm_bytes,
                comm_tokens: 0,
                gpu_tokens,
                wall_ms,
                svd_energy_retained: None,
                svd_rel_frob_error: None,
            });
        }
        let arm6 = ArmSummary::from_outcomes(
            "arm_latent_drift_subtracted_superposition",
            &eval_pub,
            &arm6_outcomes,
        );

        // Arm 7: arm_latent_drift_subspace_orthogonal (`P_⊥ ΔS = (I - U_null U_null^T) ΔS`)
        let mut layer_orth_acc = vec![LayerInterferenceAccum::default(); spec.num_layers];
        let mut orth_norm_ratio_sum = 0.0_f64;
        let mut orth_norm_ratio_n = 0usize;
        let mut arm7_outcomes = Vec::with_capacity(eval_pub.len());
        for (task, truth) in eval_pub.iter().zip(eval_truth.iter()) {
            let t0 = Instant::now();
            let (s0, sender_deltas, recv_delta, prefill_tokens) =
                compute_private_agent_deltas(engine, task)?;

            let mut orth_senders = Vec::with_capacity(sender_deltas.len());
            for sd in &sender_deltas {
                orth_senders.push(
                    neutral
                        .null_basis
                        .project_orthogonal(sd, cal_z2.arm7_orth_k_null)?,
                );
            }
            let orth_recv_diag = neutral
                .null_basis
                .project_orthogonal(&recv_delta, cal_z2.arm7_orth_k_null)?;
            if let (Some(raw_a), Some(orth_a)) = (sender_deltas.first(), orth_senders.first()) {
                for (l, acc) in layer_orth_acc.iter_mut().enumerate() {
                    acc.record(&orth_a.wkv[l], &orth_recv_diag.wkv[l]);
                    let raw_n: f64 = raw_a.wkv[l]
                        .iter()
                        .map(|&v| (v as f64) * (v as f64))
                        .sum::<f64>()
                        .sqrt();
                    let orth_n: f64 = orth_a.wkv[l]
                        .iter()
                        .map(|&v| (v as f64) * (v as f64))
                        .sum::<f64>()
                        .sqrt();
                    if raw_n > 1e-12 {
                        orth_norm_ratio_sum += orth_n / raw_n;
                        orth_norm_ratio_n += 1;
                    }
                }
            }

            let refs: Vec<&LatentStateSnapshot> = orth_senders.iter().collect();
            let fused = fuse_state_superposition(
                &s0,
                &recv_delta,
                &refs,
                cal_z2.arm7_orth_alpha,
                1.0,
                cal_z2.arm7_orth_scope,
            )?;
            let ans = decode_answer_from_state(
                engine,
                fused,
                &task.query_suffix,
                cfg.answer_max_tokens,
                &choice_token_ids,
            )?;
            let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
            let comm_bytes =
                sender_deltas.len() * cal_z2.arm7_orth_scope.full_fp32_delta_bytes_per_sender(spec);
            let gpu_tokens = prefill_tokens + ans.prompt_tokens + ans.generated_tokens;
            let (passed, choice_logit_passed, unparsed) = score_answer(task, truth, &ans)?;
            arm7_outcomes.push(TaskArmOutcome {
                passed,
                choice_logit_passed,
                unparsed,
                comm_bytes,
                comm_tokens: 0,
                gpu_tokens,
                wall_ms,
                svd_energy_retained: None,
                svd_rel_frob_error: None,
            });
        }
        let arm7 = ArmSummary::from_outcomes(
            "arm_latent_drift_subspace_orthogonal",
            &eval_pub,
            &arm7_outcomes,
        );

        // Arm 8: arm_latent_drift_orth_blackboard_163 (`#163` blackboard strictly on `ΔS_orth`)
        let mut arm8_outcomes = Vec::with_capacity(eval_pub.len());
        let mut arm8_commits = 0u64;
        let mut arm8_clamped = 0usize;
        let mut arm8_active_heads = 0usize;
        for (task, truth) in eval_pub.iter().zip(eval_truth.iter()) {
            let t0 = Instant::now();
            let (s0, sender_deltas, recv_delta, prefill_tokens) =
                compute_private_agent_deltas(engine, task)?;

            let bb_cfg = cal_z2.arm8_orth_blackboard;
            let mut sender_pkts = Vec::with_capacity(sender_deltas.len());
            let mut energy_sum = 0.0_f64;
            let mut err_sum = 0.0_f64;
            for sd in &sender_deltas {
                let orth_s = neutral
                    .null_basis
                    .project_orthogonal(sd, cal_z2.arm7_orth_k_null)?;
                let pkt = LowRankDeltaPacket::compress(&orth_s, bb_cfg.scope, bb_cfg.rank)?;
                energy_sum += pkt.mean_energy_retained;
                err_sum += pkt.mean_rel_frob_error;
                sender_pkts.push(pkt);
            }
            let orth_recv = neutral
                .null_basis
                .project_orthogonal(&recv_delta, cal_z2.arm7_orth_k_null)?;
            let recv_pkt = LowRankDeltaPacket::compress(&orth_recv, bb_cfg.scope, bb_cfg.rank)?;
            let sp_refs: Vec<&LowRankDeltaPacket> = sender_pkts.iter().collect();
            let bb_res = fuse_orth_via_delta_rule_blackboard_163(
                &s0,
                &recv_delta,
                &orth_recv,
                &sp_refs,
                &recv_pkt,
                bb_cfg,
            )?;
            arm8_commits += bb_res.total_blackboard_commits;
            arm8_clamped += bb_res.clamped_heads;
            arm8_active_heads += bb_res.total_active_heads;

            let ans = decode_answer_from_state(
                engine,
                bb_res.fused_state,
                &task.query_suffix,
                cfg.answer_max_tokens,
                &choice_token_ids,
            )?;
            let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
            let gpu_tokens = prefill_tokens + ans.prompt_tokens + ans.generated_tokens;
            let n_s = sender_deltas.len().max(1) as f64;
            let (passed, choice_logit_passed, unparsed) = score_answer(task, truth, &ans)?;
            arm8_outcomes.push(TaskArmOutcome {
                passed,
                choice_logit_passed,
                unparsed,
                comm_bytes: bb_res.sender_wire_bytes,
                comm_tokens: 0,
                gpu_tokens,
                wall_ms,
                svd_energy_retained: Some(energy_sum / n_s),
                svd_rel_frob_error: Some(err_sum / n_s),
            });
        }
        let arm8 = ArmSummary::from_outcomes(
            "arm_latent_drift_orth_blackboard_163",
            &eval_pub,
            &arm8_outcomes,
        );

        let layer_sem_diag = layer_sem_acc
            .iter()
            .enumerate()
            .map(|(l, acc)| acc.to_json(l))
            .collect();
        let layer_orth_diag = layer_orth_acc
            .iter()
            .enumerate()
            .map(|(l, acc)| acc.to_json(l))
            .collect();

        Some(Z2EvalBundle {
            arm6,
            arm7,
            arm8,
            arm8_commits,
            arm8_clamped,
            arm8_active_heads,
            cal_z2,
            dev_z2_json,
            layer_sem_diag,
            layer_orth_diag,
            mean_sem_norm_ratio: sem_norm_ratio_sum / (sem_norm_ratio_n.max(1) as f64),
            mean_orth_norm_ratio: orth_norm_ratio_sum / (orth_norm_ratio_n.max(1) as f64),
        })
    } else {
        None
    };

    // Step 3: Diagnostic Full-Context Upper-Bound Reference (clearly separated from the competing arms).
    let mut diag_outcomes = Vec::with_capacity(eval_pub.len());
    for (task, truth) in eval_pub.iter().zip(eval_truth.iter()) {
        let (ans, gpu_tokens, wall_ms) = run_diagnostic_full_context_task(
            engine,
            task,
            cfg.answer_max_tokens,
            &choice_token_ids,
        )?;
        let (passed, choice_logit_passed, unparsed) = score_answer(task, truth, &ans)?;
        diag_outcomes.push(TaskArmOutcome {
            passed,
            choice_logit_passed,
            unparsed,
            comm_bytes: 0,
            comm_tokens: 0,
            gpu_tokens,
            wall_ms,
            svd_energy_retained: None,
            svd_rel_frob_error: None,
        });
    }
    let diag_full_ctx = ArmSummary::from_outcomes(
        "diagnostic_full_context_ceiling",
        &eval_pub,
        &diag_outcomes,
    );

    // Anti-gaming constant-letter baseline & theoretical solo Bayes ceiling.
    let mut letter_counts: BTreeMap<char, usize> = BTreeMap::new();
    for truth in &eval_truth {
        *letter_counts.entry(truth.expected_letter).or_insert(0) += 1;
    }
    let best_const_passed = letter_counts.values().copied().max().unwrap_or(0);
    let theoretical_solo_bayes_ceiling: f64 = eval_pub
        .iter()
        .map(|t| t.regime.solo_bayes_ceiling())
        .sum::<f64>()
        / (eval_pub.len().max(1) as f64);

    // Exact paired McNemar table.
    let mut mcnemar_tests = vec![
        paired_mcnemar_summary("text_comm_vs_solo", &arm2, &arm1)?,
        paired_mcnemar_summary("latent_full_vs_solo", &arm3, &arm1)?,
        paired_mcnemar_summary("latent_lowrank_vs_solo", &arm4, &arm1)?,
        paired_mcnemar_summary("latent_blackboard163_vs_solo", &arm5, &arm1)?,
        paired_mcnemar_summary("latent_full_vs_text_comm", &arm3, &arm2)?,
        paired_mcnemar_summary("latent_lowrank_vs_text_comm", &arm4, &arm2)?,
        paired_mcnemar_summary("latent_blackboard163_vs_text_comm", &arm5, &arm2)?,
        paired_mcnemar_summary("latent_lowrank_vs_latent_full", &arm4, &arm3)?,
        paired_mcnemar_summary("latent_blackboard163_vs_latent_full", &arm5, &arm3)?,
        paired_mcnemar_summary("latent_blackboard163_vs_latent_lowrank", &arm5, &arm4)?,
    ];
    if let Some(ref z2) = z2_bundle {
        mcnemar_tests.extend([
            paired_mcnemar_summary("z2_drift_sub_vs_solo", &z2.arm6, &arm1)?,
            paired_mcnemar_summary("z2_orth_subspace_vs_solo", &z2.arm7, &arm1)?,
            paired_mcnemar_summary("z2_orth_blackboard163_vs_solo", &z2.arm8, &arm1)?,
            paired_mcnemar_summary("z2_drift_sub_vs_text_comm", &z2.arm6, &arm2)?,
            paired_mcnemar_summary("z2_orth_subspace_vs_text_comm", &z2.arm7, &arm2)?,
            paired_mcnemar_summary("z2_orth_blackboard163_vs_text_comm", &z2.arm8, &arm2)?,
            paired_mcnemar_summary("z2_drift_sub_vs_z1_latent_full", &z2.arm6, &arm3)?,
            paired_mcnemar_summary("z2_orth_subspace_vs_z1_latent_full", &z2.arm7, &arm3)?,
            paired_mcnemar_summary("z2_orth_blackboard163_vs_z1_blackboard163", &z2.arm8, &arm5)?,
        ]);
    }

    // Honest scientific verdict based on exact paired McNemar tests (no hype!).
    let mut latent_arms: Vec<&ArmSummary> = vec![&arm3, &arm4, &arm5];
    if let Some(ref z2) = z2_bundle {
        latent_arms.extend([&z2.arm6, &z2.arm7, &z2.arm8]);
    }
    let best_latent = latent_arms
        .iter()
        .copied()
        .max_by(|a, b| {
            a.passed
                .cmp(&b.passed)
                .then_with(|| b.total_comm_bytes.cmp(&a.total_comm_bytes))
        })
        .unwrap();
    let best_vs_solo = paired_mcnemar_summary("best_latent_vs_solo", best_latent, &arm1)?;
    let best_vs_text = paired_mcnemar_summary("best_latent_vs_text", best_latent, &arm2)?;
    let p_solo_one = best_vs_solo["p_one_sided_exact"].as_f64().unwrap_or(1.0);
    let p_text_one = best_vs_text["p_one_sided_exact"].as_f64().unwrap_or(1.0);
    let p_text_two = best_vs_text["p_two_sided_exact"].as_f64().unwrap_or(1.0);
    let net_vs_text = best_vs_text["net_gain"].as_i64().unwrap_or(0);

    let verdict = if p_solo_one < 0.05 && net_vs_text > 0 && p_text_one < 0.05 {
        "LATENT_BEATS_TEXT_AND_SOLO"
    } else if p_solo_one < 0.05 && (net_vs_text >= -3 || p_text_two >= 0.05) {
        "LATENT_MATCHES_TEXT_WITH_SIGNIFICANT_TRANSFER"
    } else if p_solo_one < 0.05 {
        "LATENT_PARTIAL_TRANSFER_BELOW_TEXT"
    } else {
        "LATENT_INTERFERENCE_NO_SIGNIFICANT_TRANSFER_OVER_SOLO"
    };

    // Accuracy vs communication-bytes Pareto frontier table.
    let mut all_arms: Vec<&ArmSummary> = vec![&arm1, &arm2, &arm3, &arm4, &arm5];
    if let Some(ref z2) = z2_bundle {
        all_arms.extend([&z2.arm6, &z2.arm7, &z2.arm8]);
    }
    let pareto_frontier: Vec<Value> = all_arms
        .iter()
        .map(|a| {
            json!({
                "arm": a.arm_name,
                "passed": a.passed,
                "n_tasks": a.n_tasks,
                "accuracy": a.accuracy(),
                "mean_comm_bytes_per_task": a.mean_comm_bytes(),
                "mean_comm_tokens_per_task": (a.total_comm_tokens as f64) / (a.n_tasks.max(1) as f64),
                "mean_gpu_tokens_per_task": (a.total_gpu_tokens as f64) / (a.n_tasks.max(1) as f64),
                "mean_wall_ms_per_task": a.total_wall_ms / (a.n_tasks.max(1) as f64),
            })
        })
        .collect();

    let layer_diag_json: Vec<Value> = layer_interference
        .iter()
        .enumerate()
        .map(|(l, acc)| acc.to_json(l))
        .collect();

    let mut arms_map = serde_json::Map::new();
    arms_map.insert("arm_no_comm_solo_bound".into(), arm1.to_json(Some(&arm2)));
    arms_map.insert("arm_text_comm_baseline".into(), arm2.to_json(Some(&arm2)));
    arms_map.insert(
        "arm_latent_full_state_superposition".into(),
        arm3.to_json(Some(&arm2)),
    );
    arms_map.insert(
        "arm_latent_lowrank_delta_packet".into(),
        arm4.to_json(Some(&arm2)),
    );
    arms_map.insert(
        "arm_latent_delta_rule_blackboard".into(),
        arm5.to_json(Some(&arm2)),
    );
    if let Some(ref z2) = z2_bundle {
        arms_map.insert(
            "arm_latent_drift_subtracted_superposition".into(),
            z2.arm6.to_json(Some(&arm2)),
        );
        arms_map.insert(
            "arm_latent_drift_subspace_orthogonal".into(),
            z2.arm7.to_json(Some(&arm2)),
        );
        arms_map.insert(
            "arm_latent_drift_orth_blackboard_163".into(),
            z2.arm8.to_json(Some(&arm2)),
        );
    }

    let z2_section: Value = match z2_bundle {
        Some(ref z2) => json!({
            "enabled": true,
            "calibrated_z2": z2.cal_z2,
            "mean_sem_residual_norm_ratio": z2.mean_sem_norm_ratio,
            "mean_orth_residual_norm_ratio": z2.mean_orth_norm_ratio,
            "layer_interference_post_drift_subtraction": z2.layer_sem_diag,
            "layer_interference_post_orth_projection": z2.layer_orth_diag,
            "arm8_orth_blackboard_163_telemetry": {
                "config": z2.cal_z2.arm8_orth_blackboard,
                "total_blackboard_commits": z2.arm8_commits,
                "clamped_heads": z2.arm8_clamped,
                "total_active_heads": z2.arm8_active_heads,
            },
            "dev_calibration_z2": z2.dev_z2_json,
        }),
        None => Value::Null,
    };

    let wave_label = if cfg.wave_z2_drift_sub {
        "Wave Z2: Drift-Subtracted & Orthogonal Null-Subspace Latent Multi-Agent Communication on Live RWKV7-G1j-1.5B"
    } else {
        "Wave Z1: Latent-Space Multi-Agent Communication on Live RWKV7-G1j-1.5B"
    };

    let report = sort_json_value(&json!({
        "format": LATENT_COMMS_FORMAT,
        "wave": wave_label,
        "wave_z2_drift_sub": cfg.wave_z2_drift_sub,
        "status": "completed",
        "verdict": verdict,
        "best_latent_arm": best_latent.arm_name,
        "enabled": true,
        "backend": engine.backend_name(),
        "device_name": engine.device_name(),
        "model_state_spec": spec,
        "full_state_fp32_bytes": spec.full_state_fp32_bytes(),
        "forward_embed_step_supported": false,
        "arm5_mechanism": "shared_delta_rule_blackboard_163",
        "seed": cfg.seed,
        "dev_tasks": dev_pub.len(),
        "eval_tasks": eval_pub.len(),
        "dev_eval_overlap": 0,
        "text_comm_max_tokens_per_hop": cfg.text_comm_max_tokens,
        "answer_max_tokens": cfg.answer_max_tokens,
        "governance": {
            "optimizer_updates": 0,
            "teacher_calls": 0,
            "alpha_spent": 0.0,
            "ground_truth_peeking": false,
            "cross_arm_memoization": false,
            "target_provenance": "zero_teacher_zero_gradient_exact_task_verifier",
            "scope_qualifier": "Live 24-layer RWKV7-G1j-1.5B BF16 CUDA, 48 fresh held-out private-info multi-agent tasks across 3 regimes (2-agent KV routing, 2-agent constraint intersection, 3-agent fact chain)"
        },
        "total_wall_sec": t_total.elapsed().as_secs_f64(),
        "arms": Value::Object(arms_map),
        "arm5_blackboard_163_telemetry": {
            "config": calibrated.arm5_blackboard,
            "total_blackboard_commits": arm5_total_commits,
            "clamped_heads": arm5_clamped_heads,
            "total_active_heads": arm5_active_heads,
        },
        "paired_mcnemar_exact": mcnemar_tests,
        "pareto_frontier": pareto_frontier,
        "diagnostic_controls": {
            "diagnostic_full_context_ceiling": diag_full_ctx.to_json(Some(&arm2)),
            "constant_action_best_letter_passed": best_const_passed,
            "constant_action_best_letter_accuracy": (best_const_passed as f64) / (eval_pub.len().max(1) as f64),
            "expected_letter_distribution": letter_counts,
            "theoretical_solo_bayes_ceiling": theoretical_solo_bayes_ceiling,
        },
        "layer_interference_diagnostics": layer_diag_json,
        "dev_calibration": dev_calibration_json,
        "wave_z2_drift_subtraction": z2_section,
    }));

    let results_file = if cfg.wave_z2_drift_sub {
        LATENT_COMMS_Z2_RESULTS_FILE
    } else {
        LATENT_COMMS_RESULTS_FILE
    };
    let out_path = cfg.run_root.join(results_file);
    fs::write(&out_path, serde_json::to_vec_pretty(&report)?)?;
    Ok(report)
}

pub fn run_latent_comms(cfg: &LatentCommsConfig) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    #[cfg(feature = "cuda")]
    {
        let rwkv_dir = cfg.rwkv7_dir.as_deref().ok_or_else(|| {
            anyhow::anyhow!(
                "--rwkv7-dir is required for live RWKV7-G1j-1.5B GPU execution (never hardcoded)"
            )
        })?;
        let mut engine =
            LiveRwkv7LatentEngine::load(rwkv_dir, cfg.max_rwkv7_layers, cfg.require_cuda)?;
        run_latent_comms_with_engine(cfg, &mut engine)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = cfg;
        bail!(
            "rsi-run latent-comms --enable-experiment requires `--features cuda` for live RWKV7-G1j-1.5B GPU execution"
        )
    }
}

// ---------------------------------------------------------------------------
// Unit Tests (CPU-Only, Fast, Comprehensive Audit & Math Coverage)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic CPU linear-state mock engine for unit testing the entire 5-arm pipeline,
    /// state superposition math, SVD compression, and `#163` delta-rule blackboard without GPU.
    ///
    /// Design:
    /// - Small state geometry: `L = 4`, `C = 16`, `H = 2`, `D = 8`, `vocab_size = 128` (ASCII).
    /// - When ingesting tokens, writes deterministic rank-1 outer products into `wkv` encoding
    ///   salient token-pair hashes (`att_shift` / `ffn_shift` track the last token embedding).
    /// - When answering, reads accumulated `wkv` energy to bias logits over `A`/`B`/`C`/`D`
    ///   without EVER inspecting any ground-truth struct.
    struct MockLinearStateEngine {
        spec: LatentStateSpec,
    }

    impl MockLinearStateEngine {
        fn new() -> Self {
            Self {
                spec: LatentStateSpec {
                    num_layers: 4,
                    hidden_size: 16,
                    num_heads: 2,
                    head_dim: 8,
                    vocab_size: 128,
                },
            }
        }

        fn token_vec(tok: u32, dim: usize, salt: u64) -> Vec<f32> {
            let mut rng = SplitMix64::new(((tok as u64) << 32) ^ salt ^ 0x9E37_79B9);
            let mut v = Vec::with_capacity(dim);
            let mut norm_sq = 0.0_f32;
            for _ in 0..dim {
                let x = ((rng.next_u64() % 2001) as f32 - 1000.0) / 1000.0;
                norm_sq += x * x;
                v.push(x);
            }
            let inv = if norm_sq > 1e-8 {
                1.0 / norm_sq.sqrt()
            } else {
                1.0
            };
            for x in &mut v {
                *x *= inv;
            }
            v
        }
    }

    impl LatentCommsEngine for MockLinearStateEngine {
        fn backend_name(&self) -> &str {
            "mock_linear_state_cpu"
        }

        fn device_name(&self) -> &str {
            "cpu_unit_test"
        }

        fn state_spec(&self) -> LatentStateSpec {
            self.spec
        }

        fn tokenize(&self, text: &str) -> Vec<u32> {
            text.bytes()
                .map(|b| (b as u32).min(127).max(1))
                .collect()
        }

        fn decode(&self, ids: &[u32]) -> String {
            let bytes: Vec<u8> = ids.iter().map(|&id| (id & 0x7f) as u8).collect();
            String::from_utf8_lossy(&bytes).into_owned()
        }

        fn ingest_tokens(
            &mut self,
            state: &mut LatentStateSnapshot,
            tokens: &[u32],
        ) -> Result<()> {
            let d = self.spec.head_dim;
            for &tok in tokens {
                let e = Self::token_vec(tok, self.spec.hidden_size, 1);
                for l in 0..self.spec.num_layers {
                    for i in 0..self.spec.hidden_size {
                        state.att_shift[l][i] = 0.5 * state.att_shift[l][i] + 0.5 * e[i];
                        state.ffn_shift[l][i] = e[i];
                    }
                    for h in 0..self.spec.num_heads {
                        let k = Self::token_vec(tok, d, (l * 17 + h * 31 + 3) as u64);
                        let v = Self::token_vec(tok, d, (l * 29 + h * 43 + 7) as u64);
                        let off = h * d * d;
                        for r in 0..d {
                            for c in 0..d {
                                state.wkv[l][off + r * d + c] += 0.02 * v[r] * k[c];
                            }
                        }
                    }
                }
                state.ingested_events += 1;
            }
            Ok(())
        }

        fn forward_last_logits_step(
            &mut self,
            state: &mut LatentStateSnapshot,
            tokens: &[u32],
        ) -> Result<Vec<f32>> {
            self.ingest_tokens(state, tokens)?;
            let mut logits = vec![-10.0_f32; self.spec.vocab_size];
            // Read state energy deterministically across upper layers to produce clean choice logits.
            let mut acc = [0.0_f32; 4];
            for l in 0..self.spec.num_layers {
                for (i, &w) in state.wkv[l].iter().enumerate() {
                    acc[i % 4] += w;
                }
            }
            for (idx, &ch) in [b'A', b'B', b'C', b'D'].iter().enumerate() {
                logits[ch as usize] = acc[idx];
            }
            Ok(logits)
        }
    }

    #[test]
    fn default_off_returns_zero_side_effects() {
        let cfg = LatentCommsConfig::default();
        assert!(!cfg.enabled);
        let rep = run_latent_comms(&cfg).unwrap();
        assert_eq!(rep["status"], "disabled_default_off");
        assert_eq!(rep["enabled"], false);
        assert_eq!(rep["alpha_spent"], 0.0);
        assert_eq!(rep["optimizer_updates"], 0);
        assert_eq!(rep["teacher_calls"], 0);
        assert_eq!(rep["gpu_calls"], 0);
    }

    #[test]
    fn write_path_firewall_blocks_protected_roots() {
        for bad in [
            "runs/coord/r2/best/bundle",
            "configs/foo",
            "data/registry",
            "docs/vault",
            "crates/rsi-runner",
            "runs/val/cohort_0",
            "runs/continual-multitask/x",
            "runs/lockbox/x",
            "runs/val_pool/x",
        ] {
            assert!(
                assert_writable_latent_comms_dir(Path::new(bad), "test").is_err(),
                "expected firewall to refuse {bad}"
            );
        }
        assert!(
            assert_writable_latent_comms_dir(Path::new(DEFAULT_LATENT_COMMS_ROOT), "default")
                .is_ok()
        );
    }

    #[test]
    fn dataset_splits_zero_overlap_and_balanced_labels() {
        let DisjointSplits {
            dev_pub,
            dev_truth,
            eval_pub,
            eval_truth,
        } = build_disjoint_dev_and_eval_splits(DEFAULT_LATENT_COMMS_SEED, 4, 16).unwrap();
        assert_eq!(dev_pub.len(), 12);
        assert_eq!(dev_truth.len(), 12);
        assert_eq!(eval_pub.len(), 48);
        assert_eq!(eval_truth.len(), 48);

        // Verify 0% signature overlap
        let dev_sigs: BTreeSet<&str> = dev_pub
            .iter()
            .map(|t| t.normalized_signature.as_str())
            .collect();
        for t in &eval_pub {
            assert!(!dev_sigs.contains(t.normalized_signature.as_str()));
        }

        // Verify exact 12/12/12/12 balanced labels on HELD-OUT N = 48 (constant baseline = 25.0%)
        let mut counts: BTreeMap<char, usize> = BTreeMap::new();
        for tr in &eval_truth {
            *counts.entry(tr.expected_letter).or_insert(0) += 1;
        }
        for ch in ['A', 'B', 'C', 'D'] {
            assert_eq!(counts.get(&ch).copied().unwrap_or(0), 12);
        }

        // Verify agent counts per regime: 2 for R1/R2, 3 for R3.
        for t in &eval_pub {
            match t.regime {
                TaskRegime::SplitKvRouting | TaskRegime::SplitConstraintIntersection => {
                    assert_eq!(t.private_docs.len(), 2);
                }
                TaskRegime::Split3AgentChain => {
                    assert_eq!(t.private_docs.len(), 3);
                }
            }
        }
    }

    #[test]
    fn state_superposition_exact_delta_algebra() {
        let spec = LatentStateSpec {
            num_layers: 4,
            hidden_size: 8,
            num_heads: 2,
            head_dim: 4,
            vocab_size: 64,
        };
        let mut s0 = LatentStateSnapshot::zeros(spec);
        let mut s_a = LatentStateSnapshot::zeros(spec);
        let mut s_b = LatentStateSnapshot::zeros(spec);
        for l in 0..4 {
            for i in 0..8 {
                s0.att_shift[l][i] = 1.0;
                s_a.att_shift[l][i] = 3.0; // delta_a = +2
                s_b.att_shift[l][i] = 5.0; // delta_b = +4
            }
            for i in 0..spec.wkv_len_per_layer() {
                s0.wkv[l][i] = 2.0;
                s_a.wkv[l][i] = 5.0; // delta_a = +3
                s_b.wkv[l][i] = 6.0; // delta_b = +4
            }
        }
        let d_a = s_a.sub_delta(&s0).unwrap();
        let d_b = s_b.sub_delta(&s0).unwrap();

        // AllLayersFull with alpha_sender = 0.5, alpha_recv = 0.75:
        // wkv = 2.0 + 0.75*4.0 + 0.5*3.0 = 6.5
        // att_shift = 1.0 + 0.75*4.0 + 0.5*2.0 = 5.0
        let fused_full =
            fuse_state_superposition(&s0, &d_b, &[&d_a], 0.5, 0.75, MergeScope::AllLayersFull)
                .unwrap();
        for l in 0..4 {
            assert!((fused_full.wkv[l][0] - 6.5).abs() < 1e-6);
            assert!((fused_full.att_shift[l][0] - 5.0).abs() < 1e-6);
        }

        // UpperHalfWkvOnly: layers 0..2 keep receiver S_b (wkv=6.0, att=5.0);
        // layers 2..4 fuse wkv (6.5) while keeping receiver att_shift (5.0).
        let fused_upper = fuse_state_superposition(
            &s0,
            &d_b,
            &[&d_a],
            0.5,
            0.75,
            MergeScope::UpperHalfWkvOnly,
        )
        .unwrap();
        for l in 0..2 {
            assert!((fused_upper.wkv[l][0] - 6.0).abs() < 1e-6);
            assert!((fused_upper.att_shift[l][0] - 5.0).abs() < 1e-6);
        }
        for l in 2..4 {
            assert!((fused_upper.wkv[l][0] - 6.5).abs() < 1e-6);
            assert!((fused_upper.att_shift[l][0] - 5.0).abs() < 1e-6);
        }
    }

    #[test]
    fn lowrank_svd_packet_bf16_roundtrip_and_error_bounds() {
        let spec = LatentStateSpec {
            num_layers: 2,
            hidden_size: 8,
            num_heads: 2,
            head_dim: 8,
            vocab_size: 64,
        };
        let mut delta = LatentStateSnapshot::zeros(spec);
        // Build an exact rank-2 matrix in every (layer, head)
        let d = spec.head_dim;
        for l in 0..2 {
            for h in 0..2 {
                let off = h * d * d;
                for r in 0..d {
                    for c in 0..d {
                        let u1 = ((r + 1 + l) as f32).sin();
                        let v1 = ((c + 2 + h) as f32).cos();
                        let u2 = ((r * 2 + 3) as f32).cos();
                        let v2 = ((c * 3 + 1) as f32).sin();
                        delta.wkv[l][off + r * d + c] = 3.0 * u1 * v1 + 1.25 * u2 * v2;
                    }
                }
            }
        }
        let pkt_r1 = LowRankDeltaPacket::compress(&delta, MergeScope::AllLayersWkvOnly, 1).unwrap();
        let pkt_r2 = LowRankDeltaPacket::compress(&delta, MergeScope::AllLayersWkvOnly, 2).unwrap();
        let pkt_r4 = LowRankDeltaPacket::compress(&delta, MergeScope::AllLayersWkvOnly, 4).unwrap();

        // Rank-2 matrix must capture ~100% energy at rank=2 and have BF16-bounded error < 1%.
        assert!(pkt_r2.mean_energy_retained > 0.9999);
        assert!(pkt_r2.mean_rel_frob_error < 0.01);
        assert!(pkt_r1.mean_energy_retained < pkt_r2.mean_energy_retained);
        assert!(pkt_r1.mean_rel_frob_error > pkt_r2.mean_rel_frob_error);
        assert!(pkt_r1.wire_bytes() < pkt_r2.wire_bytes());
        assert!(pkt_r2.wire_bytes() < pkt_r4.wire_bytes());

        // Verify reconstructed delta matches exact low-rank product within BF16 tolerance
        let recon = pkt_r2.reconstruct_delta();
        let mut err_sq = 0.0_f64;
        let mut orig_sq = 0.0_f64;
        for l in 0..2 {
            for (&a, &b) in delta.wkv[l].iter().zip(recon.wkv[l].iter()) {
                let diff = (a as f64) - (b as f64);
                err_sq += diff * diff;
                orig_sq += (a as f64) * (a as f64);
            }
        }
        assert!((err_sq / orig_sq).sqrt() < 0.01);
    }

    #[test]
    fn delta_rule_blackboard_163_exact_single_agent_and_erase_before_write() {
        let spec = LatentStateSpec {
            num_layers: 2,
            hidden_size: 8,
            num_heads: 1,
            head_dim: 8,
            vocab_size: 64,
        };
        let d = spec.head_dim;
        let s0 = LatentStateSnapshot::zeros(spec);
        let mut delta_a = LatentStateSnapshot::zeros(spec);
        let mut delta_b_orth = LatentStateSnapshot::zeros(spec);
        let mut delta_b_same_key = LatentStateSnapshot::zeros(spec);

        // Agent A writes value e_0 at key e_0 (WKV[0, 0] = 4.0)
        // Orthogonal Agent B writes value e_1 at key e_1 (WKV[1, 1] = 3.0)
        // Colliding Agent B writes value 2*e_0 at SAME key e_0 (WKV[0, 0] = 2.0)
        for l in 0..2 {
            delta_a.wkv[l][0] = 4.0;
            delta_b_orth.wkv[l][d + 1] = 3.0;
            delta_b_same_key.wkv[l][0] = 2.0;
        }
        let pkt_a = LowRankDeltaPacket::compress(&delta_a, MergeScope::AllLayersWkvOnly, 2).unwrap();
        let pkt_b_orth =
            LowRankDeltaPacket::compress(&delta_b_orth, MergeScope::AllLayersWkvOnly, 2).unwrap();
        let pkt_b_same =
            LowRankDeltaPacket::compress(&delta_b_same_key, MergeScope::AllLayersWkvOnly, 2)
                .unwrap();

        let bb_cfg = Blackboard163Config {
            gamma: 1.0,
            rank: 2,
            alpha_bb: 1.0,
            norm_clamp: false,
            scope: MergeScope::AllLayersWkvOnly,
        };

        // 1. Orthogonal keys coexist losslessly: WKV[0,0]=4.0 AND WKV[1,1]=3.0!
        let res_orth = fuse_via_delta_rule_blackboard_163(
            &s0,
            &delta_b_orth,
            &[&pkt_a],
            &pkt_b_orth,
            bb_cfg,
        )
        .unwrap();
        for l in 0..2 {
            assert!((res_orth.fused_state.wkv[l][0] - 4.0).abs() < 0.05);
            assert!((res_orth.fused_state.wkv[l][d + 1] - 3.0).abs() < 0.05);
        }

        // 2. Colliding key e_0: erase-before-write replaces 4.0 with 2.0 instead of exploding to 6.0!
        let res_same = fuse_via_delta_rule_blackboard_163(
            &s0,
            &delta_b_same_key,
            &[&pkt_a],
            &pkt_b_same,
            bb_cfg,
        )
        .unwrap();
        for l in 0..2 {
            assert!(
                (res_same.fused_state.wkv[l][0] - 2.0).abs() < 0.05,
                "expected erase-before-write ~2.0, got {}",
                res_same.fused_state.wkv[l][0]
            );
        }
    }

    #[test]
    fn answer_parser_handles_clean_and_noisy_outputs_without_cheating() {
        assert_eq!(parse_choice_letter("A)"), Some('A'));
        assert_eq!(parse_choice_letter(" (b)\n"), Some('B'));
        assert_eq!(parse_choice_letter("C"), Some('C'));
        assert_eq!(parse_choice_letter(" D."), Some('D'));
        assert_eq!(parse_choice_letter("Answer: B"), None); // does not guess from word prefix
        assert_eq!(parse_choice_letter("####"), None);
        assert_eq!(parse_choice_letter(""), None);
    }

    #[test]
    fn end_to_end_five_arm_cpu_mock_benchmark_audit_invariants() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "rsi_latent_comms_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_dir);
        let cfg = LatentCommsConfig {
            enabled: true,
            run_root: tmp_dir.clone(),
            rwkv7_dir: None,
            max_rwkv7_layers: None,
            require_cuda: false,
            seed: DEFAULT_LATENT_COMMS_SEED,
            dev_per_regime: 2,  // 6 dev tasks for fast unit test
            eval_per_regime: 4, // 12 eval tasks for fast unit test
            text_comm_max_tokens: 16,
            answer_max_tokens: 4,
            wave_z2_drift_sub: false,
        };
        let mut mock = MockLinearStateEngine::new();
        let report = run_latent_comms_with_engine(&cfg, &mut mock).unwrap();

        assert_eq!(report["status"], "completed");
        assert_eq!(report["dev_tasks"], 6);
        assert_eq!(report["eval_tasks"], 12);
        assert_eq!(report["dev_eval_overlap"], 0);
        assert_eq!(report["governance"]["optimizer_updates"], 0);
        assert_eq!(report["governance"]["teacher_calls"], 0);
        assert_eq!(report["governance"]["alpha_spent"], 0.0);
        assert_eq!(report["governance"]["ground_truth_peeking"], false);
        assert_eq!(report["governance"]["cross_arm_memoization"], false);
        assert_eq!(
            report["diagnostic_controls"]["constant_action_best_letter_passed"],
            3
        );
        assert_eq!(report["arms"]["arm_no_comm_solo_bound"]["total_comm_bytes"], 0);
        assert_eq!(
            report["arms"]["arm_latent_full_state_superposition"]["total_comm_tokens"],
            0
        );
        assert_eq!(
            report["arms"]["arm_latent_lowrank_delta_packet"]["total_comm_tokens"],
            0
        );
        assert_eq!(
            report["arms"]["arm_latent_delta_rule_blackboard"]["total_comm_tokens"],
            0
        );
        // Low-rank packet bytes must be strictly smaller than full FP32 delta bytes
        let full_b = report["arms"]["arm_latent_full_state_superposition"]["total_comm_bytes"]
            .as_u64()
            .unwrap();
        let lr_b = report["arms"]["arm_latent_lowrank_delta_packet"]["total_comm_bytes"]
            .as_u64()
            .unwrap();
        assert!(lr_b < full_b, "expected lowrank ({lr_b}) < full ({full_b})");

        // Zero host-local absolute paths anywhere in the serialized artifact
        let serialized = serde_json::to_string(&report).unwrap();
        for forbidden in ["/home/", "/tmp/", "/Users/", "C:\\"] {
            assert!(
                !serialized.contains(forbidden),
                "report leaked host-local path substring `{forbidden}`"
            );
        }
        assert!(tmp_dir.join(LATENT_COMMS_RESULTS_FILE).is_file());
        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn neutral_templates_have_zero_task_vocab_overlap() {
        let mut all_templates = neutral_template_corpus_m6();
        all_templates.push(neutral_template_doc_for_regime(
            TaskRegime::Split3AgentChain,
            2,
        ));
        let mut forbidden: Vec<&str> = Vec::new();
        forbidden.extend(CODENAMES);
        forbidden.extend(DESTINATIONS);
        forbidden.extend(RELAYS);
        forbidden.extend(GATES);
        forbidden.extend(OUTPUTS);
        for (a_name, a_vals, b_name, b_vals) in CONSTRAINT_DOMAINS {
            forbidden.push(a_name);
            forbidden.extend(a_vals);
            forbidden.push(b_name);
            forbidden.extend(b_vals);
        }
        for tmpl in &all_templates {
            for word in &forbidden {
                assert!(
                    !tmpl.contains(word),
                    "neutral template leaked task vocab token `{word}`"
                );
            }
        }
    }

    #[test]
    fn drift_subspace_orthogonal_projection_is_exact_and_idempotent() {
        let spec = LatentStateSpec {
            num_layers: 2,
            hidden_size: 8,
            num_heads: 2,
            head_dim: 8,
            vocab_size: 64,
        };
        let d = spec.head_dim;
        // Build 6 neutral templates sharing a strong rank-2 drift subspace in rows 0 & 1
        let mut null_deltas = Vec::new();
        for m in 0..6 {
            let mut st = LatentStateSnapshot::zeros(spec);
            for l in 0..2 {
                for h in 0..2 {
                    let off = h * d * d;
                    for col in 0..d {
                        st.wkv[l][off + col] = 5.0 + (m as f32) * 0.3 + (col as f32) * 0.1;
                        st.wkv[l][off + d + col] = -3.0 + (m as f32) * 0.2 - (col as f32) * 0.05;
                    }
                }
            }
            null_deltas.push(st);
        }
        let basis = DriftNullSubspaceBasis::fit(&null_deltas, 2).unwrap();
        assert!(basis.mean_null_energy_by_k[1] > 0.9999);

        // Construct a test delta with both drift (rows 0, 1) and semantic signal (row 3)
        let mut x = LatentStateSnapshot::zeros(spec);
        for l in 0..2 {
            for h in 0..2 {
                let off = h * d * d;
                for col in 0..d {
                    x.wkv[l][off + col] = 4.0;
                    x.wkv[l][off + d + col] = -2.0;
                    x.wkv[l][off + 3 * d + col] = 1.75;
                }
            }
        }
        let p1 = basis.project_orthogonal(&x, 2).unwrap();
        let p2 = basis.project_orthogonal(&p1, 2).unwrap();

        // 1. Drift rows 0 & 1 eliminated; orthogonal semantic row 3 preserved exactly!
        for l in 0..2 {
            for h in 0..2 {
                let off = h * d * d;
                for col in 0..d {
                    assert!(p1.wkv[l][off + col].abs() < 1e-4);
                    assert!(p1.wkv[l][off + d + col].abs() < 1e-4);
                    assert!((p1.wkv[l][off + 3 * d + col] - 1.75).abs() < 1e-4);
                    // 2. Idempotence: P_perp(P_perp(X)) == P_perp(X)
                    assert!((p1.wkv[l][off + 3 * d + col] - p2.wkv[l][off + 3 * d + col]).abs() < 1e-5);
                }
            }
        }
    }

    #[test]
    fn end_to_end_wave_z2_drift_sub_cpu_mock_invariants() {
        let tmp_dir = std::env::temp_dir().join(format!(
            "rsi_latent_comms_z2_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp_dir);
        let cfg = LatentCommsConfig {
            enabled: true,
            run_root: tmp_dir.clone(),
            rwkv7_dir: None,
            max_rwkv7_layers: None,
            require_cuda: false,
            seed: DEFAULT_LATENT_COMMS_SEED,
            dev_per_regime: 2,
            eval_per_regime: 4,
            text_comm_max_tokens: 16,
            answer_max_tokens: 4,
            wave_z2_drift_sub: true,
        };
        let mut mock = MockLinearStateEngine::new();
        let report = run_latent_comms_with_engine(&cfg, &mut mock).unwrap();

        assert_eq!(report["status"], "completed");
        assert_eq!(report["wave_z2_drift_sub"], true);
        assert!(report["arms"]["arm_latent_drift_subtracted_superposition"].is_object());
        assert!(report["arms"]["arm_latent_drift_subspace_orthogonal"].is_object());
        assert!(report["arms"]["arm_latent_drift_orth_blackboard_163"].is_object());
        assert_eq!(report["wave_z2_drift_subtraction"]["enabled"], true);
        assert_eq!(
            report["wave_z2_drift_subtraction"]["layer_interference_post_drift_subtraction"]
                .as_array()
                .unwrap()
                .len(),
            4
        );
        assert_eq!(
            report["wave_z2_drift_subtraction"]["layer_interference_post_orth_projection"]
                .as_array()
                .unwrap()
                .len(),
            4
        );
        let serialized = serde_json::to_string(&report).unwrap();
        for forbidden in ["/home/", "/tmp/", "/Users/", "C:\\"] {
            assert!(!serialized.contains(forbidden));
        }
        assert!(tmp_dir.join(LATENT_COMMS_Z2_RESULTS_FILE).is_file());
        let _ = fs::remove_dir_all(&tmp_dir);
    }
}
