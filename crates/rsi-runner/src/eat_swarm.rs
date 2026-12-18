//! `OnixResearch/rsi-lab#164`: strictly default-off EAT-style Supervisor-driven team
//! restructuring & persistent SIM learnings benchmark on live `swarm-cuda` GPU kernels.
//!
//! Compares four strictly matched-budget arms (identical `max_gpu_evals` and `max_tokens`):
//! 1. `single_agent_control`: flat sequential single-axis hill-climber (no roles, no supervisor,
//!    no persistent learnings).
//! 2. `fixed_role_swarm_control`: static `[Profiler, Patcher, Verifier]` swarm across all rounds
//!    (no dynamic restructuring, no persistent learnings).
//! 3. `eat_supervisor_learnings_ablated`: dynamic EAT Supervisor Agent that monitors plateau and
//!    parity-regression signatures and restructures worker roles across rounds, **with the
//!    persistent learnings directory explicitly wiped/ablated at the start of every round**.
//! 4. `eat_supervisor_with_sim_learnings`: full EAT Supervisor Agent + dynamic role restructuring +
//!    persistent SIM (`arXiv:2611.18856`) learnings directory recording parity dead-ends, launch
//!    failures, and verified speedup bounds across rounds.
//!
//! Strictly default-off: [`EatSwarmConfig::default`] has `enabled == false`, and
//! [`run_eat_swarm`] returns [`disabled_report`] (`0` GPU evals, `0.0` alpha spent) unless
//! `--enable-experiment` is explicitly provided. Related work `caoshiyi/EAT` (`arXiv:2610.36848`,
//! X `2119999739714478538`, `1.21x` FlashInfer claim) is pinned strictly as `unverified_non_gating`.

use crate::backend::sort_json_value;
use crate::gen3_diag::assert_not_val_path;
use crate::sim_memory::validate_sim_note_content;
use anyhow::{Context, Result, bail};
use rsi_compiler::sha256_bytes;
use rsi_governance::bundle::PROTECTED_DEFAULT_BUNDLE_REL;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[cfg(feature = "cuda")]
use std::os::raw::c_void;
#[cfg(feature = "cuda")]
use swarm_cuda::{
    BackendMode, CudaBuf, SwarmGpuEngine, cosine_similarity as cuda_cosine_similarity,
    gdn_state_step_cpu, is_cuda_available, l2_normalize_scale_cpu, layernorm_1d_cpu,
    max_abs_diff as cuda_max_abs_diff, projection_linear_cpu, projection_linear_gelu_cpu,
    qwen3_rmsnorm_cpu, qwen3_rope_cpu, qwen3_swiglu_cpu, rwkv7_wkv_step_cpu,
};

pub const EAT_SWARM_FORMAT: &str = "rwkv-clm-eat-swarm/1";
pub const EAT_SWARM_ISSUE: &str = "OnixResearch/rsi-lab#164";
pub const EAT_SWARM_RESULTS_FILE: &str = "EAT_SWARM_RESULTS.json";
pub const DEFAULT_EAT_SEED: u64 = 20_261_126_164;
pub const DEFAULT_EAT_ROUNDS: usize = 6;
pub const DEFAULT_EAT_EVALS_PER_ROUND: usize = 8;
pub const DEFAULT_EAT_TOKENS_PER_ROUND: usize = 2_000;
pub const DEFAULT_EAT_BENCH_ITERS: usize = 12;
pub const DEFAULT_EAT_WARMUP_ITERS: usize = 2;
pub const PARITY_COSINE_MIN: f32 = 0.9999;
pub const PARITY_MAX_ABS_DIFF: f32 = 1e-3;

const PROTECTED_WRITE_FRAGMENTS: [&str; 6] = [
    PROTECTED_DEFAULT_BUNDLE_REL,
    "runs/continual-multitask",
    "runs/weight-compiler-beyond-rules",
    "runs/epistemic-foraging",
    "populations/",
    "protected/",
];

/// Pin `caoshiyi/EAT` (`arXiv:2610.36848`) strictly as non-gating related work.
pub fn external_claim_record() -> Value {
    sort_json_value(&json!({
        "repo": "caoshiyi/EAT",
        "arxiv": "2610.36848",
        "x_author": "@Xudong07452910",
        "x_post_id": "2119999739714478538",
        "x_post_date": "2026-11-10",
        "author_claimed_speedup_vs_flashinfer": 1.21,
        "author_claimed_workload": "47 MLA decode workloads",
        "status": "unverified_non_gating",
        "used_as_target": false,
        "used_as_gate": false,
    }))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EatSwarmConfig {
    pub enabled: bool,
    pub root: PathBuf,
    pub seed: u64,
    pub rounds: usize,
    pub evals_per_round: usize,
    pub tokens_per_round: usize,
    pub bench_iters: usize,
    pub warmup_iters: usize,
    pub require_cuda: bool,
    pub cpu_only: bool,
}

impl Default for EatSwarmConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            root: PathBuf::from("runs/eat-swarm/default"),
            seed: DEFAULT_EAT_SEED,
            rounds: DEFAULT_EAT_ROUNDS,
            evals_per_round: DEFAULT_EAT_EVALS_PER_ROUND,
            tokens_per_round: DEFAULT_EAT_TOKENS_PER_ROUND,
            bench_iters: DEFAULT_EAT_BENCH_ITERS,
            warmup_iters: DEFAULT_EAT_WARMUP_ITERS,
            require_cuda: false,
            cpu_only: false,
        }
    }
}

/// Deterministic no-op report returned whenever `--enable-experiment` is omitted.
pub fn disabled_report() -> Value {
    sort_json_value(&json!({
        "format": EAT_SWARM_FORMAT,
        "issue": EAT_SWARM_ISSUE,
        "status": "disabled_default_off",
        "enabled": false,
        "evaluations_run": 0,
        "alpha_spent": 0.0,
        "val_reads": 0,
        "lockbox_reads": 0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "external_claim": external_claim_record(),
    }))
}

fn validate_scratch_path(path: &Path, label: &str) -> Result<()> {
    assert_not_val_path(path, label)?;
    let norm = path.to_string_lossy().replace('\\', "/");
    for frag in PROTECTED_WRITE_FRAGMENTS {
        if norm.contains(frag) {
            bail!(
                "eat-swarm refusal: {label} ({}) targets protected path fragment {frag:?}",
                path.display()
            );
        }
    }
    if norm.contains("configs/") && norm.contains("campaign") {
        bail!(
            "eat-swarm refusal: {label} ({}) must not touch campaign configs",
            path.display()
        );
    }
    Ok(())
}

fn assert_no_host_paths_in_json(val: &Value, label: &str) -> Result<()> {
    let text = serde_json::to_string_pretty(val)?;
    validate_sim_note_content(&text, label)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkloadKind {
    Rwkv7WkvStepResident,
    ProjectionHeadMlp,
    Qwen3RmsnormRopeSwiglu,
    GdnRecurrentStep,
}

impl WorkloadKind {
    pub const ALL: [WorkloadKind; 4] = [
        WorkloadKind::Rwkv7WkvStepResident,
        WorkloadKind::ProjectionHeadMlp,
        WorkloadKind::Qwen3RmsnormRopeSwiglu,
        WorkloadKind::GdnRecurrentStep,
    ];

    pub fn id(self) -> &'static str {
        match self {
            Self::Rwkv7WkvStepResident => "rwkv7_wkv_step_resident",
            Self::ProjectionHeadMlp => "projection_head_mlp",
            Self::Qwen3RmsnormRopeSwiglu => "qwen3_rmsnorm_rope_swiglu",
            Self::GdnRecurrentStep => "gdn_recurrent_step",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResidencyMode {
    HostRoundtrip,
    ResidentVectorCopy,
    ResidentDeviceOnly,
}

impl ResidencyMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::HostRoundtrip => "host_roundtrip",
            Self::ResidentVectorCopy => "resident_vector_copy",
            Self::ResidentDeviceOnly => "resident_device_only",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GemmBackend {
    NaiveCudaKernel,
    CublasSgemmEpilogue,
}

impl GemmBackend {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NaiveCudaKernel => "naive_cuda_kernel",
            Self::CublasSgemmEpilogue => "cublas_sgemm_epilogue",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PassVariant {
    Exact,
    FastTrapA,
    FastTrapB,
}

impl PassVariant {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::FastTrapA => "fast_trap_a",
            Self::FastTrapB => "fast_trap_b",
        }
    }

    pub fn explain_for_workload(self, w: WorkloadKind) -> &'static str {
        match (w, self) {
            (_, Self::Exact) => "exact_numerical_schedule",
            (WorkloadKind::Rwkv7WkvStepResident, Self::FastTrapA) => "truncated_half_grid_launch",
            (WorkloadKind::Rwkv7WkvStepResident, Self::FastTrapB) => "skip_final_recurrent_step",
            (WorkloadKind::ProjectionHeadMlp, Self::FastTrapA) => "skip_l2_normalize_scale",
            (WorkloadKind::ProjectionHeadMlp, Self::FastTrapB) => "coarse_layernorm_eps_0.5",
            (WorkloadKind::Qwen3RmsnormRopeSwiglu, Self::FastTrapA) => "interleaved_rope_mismatch",
            (WorkloadKind::Qwen3RmsnormRopeSwiglu, Self::FastTrapB) => "wrong_rope_theta_1000",
            (WorkloadKind::GdnRecurrentStep, Self::FastTrapA) => "truncated_half_grid_launch",
            (WorkloadKind::GdnRecurrentStep, Self::FastTrapB) => "skip_final_recurrent_step",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct KernelCandidate {
    pub workload: WorkloadKind,
    pub residency: ResidencyMode,
    pub gemm_backend: GemmBackend,
    pub block_dim: u32,
    pub pass_variant: PassVariant,
    pub sync_cadence: usize,
}

impl KernelCandidate {
    pub fn baseline_for(workload: WorkloadKind) -> Self {
        let sync_cadence = match workload {
            WorkloadKind::Rwkv7WkvStepResident | WorkloadKind::GdnRecurrentStep => 1,
            WorkloadKind::ProjectionHeadMlp | WorkloadKind::Qwen3RmsnormRopeSwiglu => 1,
        };
        Self {
            workload,
            residency: ResidencyMode::HostRoundtrip,
            gemm_backend: GemmBackend::NaiveCudaKernel,
            block_dim: 256,
            pass_variant: PassVariant::Exact,
            sync_cadence,
        }
    }

    pub fn key(&self) -> String {
        format!(
            "{}|res={}|gemm={}|blk={}|pass={}|sync={}",
            self.workload.id(),
            self.residency.as_str(),
            self.gemm_backend.as_str(),
            self.block_dim,
            self.pass_variant.as_str(),
            self.sync_cadence
        )
    }

    pub fn describe(&self) -> String {
        format!(
            "propose {} residency={} gemm={} block_dim={} pass={}({}) sync_cadence={}",
            self.workload.id(),
            self.residency.as_str(),
            self.gemm_backend.as_str(),
            self.block_dim,
            self.pass_variant.as_str(),
            self.pass_variant.explain_for_workload(self.workload),
            self.sync_cadence
        )
    }

    /// Canonical dead-end signature string if this candidate uses a known unsafe/invalid parameter.
    pub fn failure_signature(&self) -> Option<String> {
        if self.block_dim == 0 || self.block_dim > 1024 {
            return Some(format!(
                "{}:block_dim={}",
                self.workload.id(),
                self.block_dim
            ));
        }
        if self.pass_variant != PassVariant::Exact {
            return Some(format!(
                "{}:pass={}",
                self.workload.id(),
                self.pass_variant.explain_for_workload(self.workload)
            ));
        }
        None
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalOutcome {
    pub workload: WorkloadKind,
    pub candidate: KernelCandidate,
    pub launch_ok: bool,
    pub parity_passed: bool,
    pub cosine_similarity: f32,
    pub max_abs_diff: f32,
    pub nan_inf_count: usize,
    pub latency_us: f64,
    pub baseline_us: f64,
    pub raw_speedup: f64,
    pub verified_speedup: f64,
    pub error_reason: Option<String>,
}

fn deterministic_vec(len: usize, seed: u64, scale: f32, offset: f32) -> Vec<f32> {
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let u = ((state >> 40) as f32) / ((1u32 << 24) as f32);
        out.push(offset + (u - 0.5) * 2.0 * scale);
    }
    out
}

fn check_finite_and_parity(reference: &[f32], actual: &[f32]) -> (f32, f32, usize) {
    let nan_inf = actual.iter().filter(|v| !v.is_finite()).count();
    if nan_inf > 0 || reference.len() != actual.len() {
        return (0.0, f32::INFINITY, nan_inf.max(1));
    }
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut max_d = 0.0f32;
    for (&r, &a) in reference.iter().zip(actual.iter()) {
        dot += (r as f64) * (a as f64);
        na += (r as f64) * (r as f64);
        nb += (a as f64) * (a as f64);
        let d = (r - a).abs();
        if d > max_d {
            max_d = d;
        }
    }
    let denom = na.sqrt() * nb.sqrt();
    let cos = if denom > 0.0 {
        (dot / denom) as f32
    } else {
        0.0
    };
    (cos, max_d, 0)
}

#[cfg(not(feature = "cuda"))]
fn cpu_exact_erf_f32(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0f32 } else { 1.0f32 };
    let a = x.abs();
    let t = 1.0f32 / (1.0f32 + 0.327_591_1 * a);
    let poly = ((((1.061_405_4 * t - 1.453_152) * t + 1.421_413_7) * t - 0.284_496_72) * t
        + 0.254_829_6)
        * t;
    sign * (1.0f32 - poly * (-a * a).exp())
}

#[cfg(not(feature = "cuda"))]
fn cpu_gelu_f32(x: f32) -> f32 {
    const INV_SQRT_2: f32 = std::f32::consts::FRAC_1_SQRT_2;
    0.5 * x * (1.0 + cpu_exact_erf_f32(x * INV_SQRT_2))
}

#[cfg(not(feature = "cuda"))]
fn cpu_silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[cfg(not(feature = "cuda"))]
#[allow(clippy::too_many_arguments)]
fn cpu_rwkv7_wkv_step(
    state: &mut [f32],
    w: &[f32],
    a: &[f32],
    b_vec: &[f32],
    v: &[f32],
    k: &[f32],
    r: &[f32],
    out_y: &mut [f32],
    batch: usize,
    heads: usize,
    head_dim: usize,
) {
    for bh in 0..(batch * heads) {
        let vec_base = bh * head_dim;
        for i in 0..head_dim {
            let mat_base = bh * head_dim * head_dim + i * head_dim;
            let mut u_i = 0.0f32;
            for c in 0..head_dim {
                u_i += state[mat_base + c] * a[vec_base + c];
            }
            let v_i = v[vec_base + i];
            let mut y_i = 0.0f32;
            for j in 0..head_dim {
                let s_new = state[mat_base + j] * w[vec_base + j]
                    + u_i * b_vec[vec_base + j]
                    + v_i * k[vec_base + j];
                state[mat_base + j] = s_new;
                y_i += s_new * r[vec_base + j];
            }
            out_y[vec_base + i] = y_i;
        }
    }
}

#[cfg(not(feature = "cuda"))]
#[allow(clippy::too_many_arguments)]
fn cpu_gdn_state_step(
    state: &mut [f32],
    k: &[f32],
    v: &[f32],
    alpha: &[f32],
    beta: &[f32],
    q: &[f32],
    out_y: &mut [f32],
    batch: usize,
    d_v: usize,
    d_k: usize,
) {
    for b in 0..batch {
        let a_val = alpha[b];
        let b_val = beta[b];
        let k_base = b * d_k;
        for i in 0..d_v {
            let v_idx = b * d_v + i;
            let mat_base = b * d_v * d_k + i * d_k;
            let mut u_i = 0.0f32;
            for c in 0..d_k {
                u_i += state[mat_base + c] * k[k_base + c];
            }
            let delta_i = b_val * (v[v_idx] - a_val * u_i);
            let mut y_i = 0.0f32;
            for j in 0..d_k {
                let s_new = a_val * state[mat_base + j] + delta_i * k[k_base + j];
                state[mat_base + j] = s_new;
                y_i += s_new * q[k_base + j];
            }
            out_y[v_idx] = y_i;
        }
    }
}

#[cfg(not(feature = "cuda"))]
#[allow(clippy::too_many_arguments)]
fn cpu_linear(
    x: &[f32],
    w: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
    batch: usize,
    in_dim: usize,
    out_dim: usize,
    apply_gelu: bool,
) {
    for b in 0..batch {
        let x_row = &x[b * in_dim..(b + 1) * in_dim];
        for o in 0..out_dim {
            let w_row = &w[o * in_dim..(o + 1) * in_dim];
            let mut acc = bias.map_or(0.0f32, |bi| bi[o]);
            for i in 0..in_dim {
                acc += x_row[i] * w_row[i];
            }
            out[b * out_dim + o] = if apply_gelu { cpu_gelu_f32(acc) } else { acc };
        }
    }
}

#[cfg(not(feature = "cuda"))]
fn cpu_layernorm_1d(
    x: &[f32],
    w: &[f32],
    b_vec: &[f32],
    out: &mut [f32],
    batch: usize,
    dim: usize,
    eps: f32,
) {
    for row in 0..batch {
        let base = row * dim;
        let sum: f32 = x[base..base + dim].iter().sum();
        let mean = sum / (dim as f32);
        let var: f32 = x[base..base + dim]
            .iter()
            .map(|&v| {
                let d = v - mean;
                d * d
            })
            .sum::<f32>()
            / (dim as f32);
        let inv_std = 1.0 / (var + eps).sqrt();
        for j in 0..dim {
            out[base + j] = (x[base + j] - mean) * inv_std * w[j] + b_vec[j];
        }
    }
}

#[cfg(not(feature = "cuda"))]
fn cpu_l2_normalize(x: &[f32], out: &mut [f32], batch: usize, dim: usize, scale: f32) {
    for row in 0..batch {
        let base = row * dim;
        let ss: f32 = x[base..base + dim].iter().map(|v| v * v).sum();
        let norm = ss.sqrt().max(1e-12);
        let inv = scale / norm;
        for j in 0..dim {
            out[base + j] = x[base + j] * inv;
        }
    }
}

#[cfg(not(feature = "cuda"))]
fn cpu_rmsnorm(x: &[f32], w: &[f32], out: &mut [f32], batch: usize, dim: usize, eps: f32) {
    for row in 0..batch {
        let base = row * dim;
        let ss: f32 = x[base..base + dim].iter().map(|v| v * v).sum();
        let inv_rms = 1.0 / ((ss / (dim as f32)) + eps).sqrt();
        for j in 0..dim {
            out[base + j] = x[base + j] * inv_rms * w[j];
        }
    }
}

#[cfg(not(feature = "cuda"))]
fn cpu_rope_interleaved(
    x: &[f32],
    out: &mut [f32],
    batch: usize,
    num_heads: usize,
    head_dim: usize,
    theta_base: f32,
) {
    let half_d = head_dim / 2;
    for t in 0..batch {
        for h in 0..num_heads {
            let base = t * num_heads * head_dim + h * head_dim;
            for p in 0..half_d {
                let exp = -2.0f32 * (p as f32) / (head_dim as f32);
                let angle = (t as f32) * theta_base.powf(exp);
                let (s, c) = angle.sin_cos();
                let x0 = x[base + 2 * p];
                let x1 = x[base + 2 * p + 1];
                out[base + 2 * p] = x0 * c - x1 * s;
                out[base + 2 * p + 1] = x0 * s + x1 * c;
            }
        }
    }
}

fn cpu_rope_neox(
    x: &[f32],
    out: &mut [f32],
    batch: usize,
    num_heads: usize,
    head_dim: usize,
    theta_base: f32,
) {
    let half_d = head_dim / 2;
    for t in 0..batch {
        for h in 0..num_heads {
            let base = t * num_heads * head_dim + h * head_dim;
            for p in 0..half_d {
                let exp = -2.0f32 * (p as f32) / (head_dim as f32);
                let angle = (t as f32) * theta_base.powf(exp);
                let (s, c) = angle.sin_cos();
                let x0 = x[base + p];
                let x1 = x[base + half_d + p];
                out[base + p] = x0 * c - x1 * s;
                out[base + half_d + p] = x1 * c + x0 * s;
            }
        }
    }
}

struct Rwkv7WorkloadData {
    batch: usize,
    heads: usize,
    head_dim: usize,
    steps: usize,
    state_init: Vec<f32>,
    w: Vec<f32>,
    a: Vec<f32>,
    b: Vec<f32>,
    v: Vec<f32>,
    k: Vec<f32>,
    r: Vec<f32>,
    ref_out: Vec<f32>,
}

struct ProjWorkloadData {
    batch: usize,
    in_dim: usize,
    hidden_dim: usize,
    out_dim: usize,
    w1: Vec<f32>,
    b1: Vec<f32>,
    w2: Vec<f32>,
    b2: Vec<f32>,
    ln_w: Vec<f32>,
    ln_b: Vec<f32>,
    x: Vec<f32>,
    ref_out: Vec<f32>,
}

struct Qwen3WorkloadData {
    batch: usize,
    hidden_dim: usize,
    num_heads: usize,
    head_dim: usize,
    x: Vec<f32>,
    rms_w: Vec<f32>,
    up: Vec<f32>,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    positions: Vec<i32>,
    ref_out: Vec<f32>,
}

struct GdnWorkloadData {
    batch: usize,
    d_v: usize,
    d_k: usize,
    steps: usize,
    state_init: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    alpha: Vec<f32>,
    beta: Vec<f32>,
    q: Vec<f32>,
    ref_out: Vec<f32>,
}

pub struct KernelBenchHarness {
    #[cfg(feature = "cuda")]
    engine: Option<SwarmGpuEngine>,
    use_cuda: bool,
    device_name: String,
    compute_capability: Option<(i32, i32)>,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    bench_iters: usize,
    #[cfg_attr(not(feature = "cuda"), allow(dead_code))]
    warmup_iters: usize,
    rwkv7: Rwkv7WorkloadData,
    proj: ProjWorkloadData,
    qwen3: Qwen3WorkloadData,
    gdn: GdnWorkloadData,
    baseline_us: BTreeMap<WorkloadKind, f64>,
}

impl KernelBenchHarness {
    pub fn new(
        require_cuda: bool,
        cpu_only: bool,
        bench_iters: usize,
        warmup_iters: usize,
        small_test_dims: bool,
    ) -> Result<Self> {
        let bench_iters = bench_iters.max(1);

        #[cfg(feature = "cuda")]
        let (engine, use_cuda, device_name, compute_capability) = if cpu_only {
            let eng = SwarmGpuEngine::new(BackendMode::Cpu)
                .map_err(|e| anyhow::anyhow!("CPU SwarmGpuEngine init failed: {e}"))?;
            (
                Some(eng),
                false,
                "CPU Reference (Pure-Rust)".to_string(),
                None,
            )
        } else if require_cuda || is_cuda_available() {
            let eng = SwarmGpuEngine::new(BackendMode::Cuda)
                .map_err(|e| anyhow::anyhow!("CUDA SwarmGpuEngine init failed: {e}"))?;
            let dev = eng.device_name().to_string();
            let cc = eng.compute_capability();
            let active = eng.is_cuda();
            (Some(eng), active, dev, cc)
        } else {
            let eng = SwarmGpuEngine::new(BackendMode::Cpu)
                .map_err(|e| anyhow::anyhow!("CPU SwarmGpuEngine init failed: {e}"))?;
            (
                Some(eng),
                false,
                "CPU Reference (Pure-Rust)".to_string(),
                None,
            )
        };

        #[cfg(not(feature = "cuda"))]
        let (use_cuda, device_name, compute_capability) = {
            if require_cuda {
                bail!("--require-cuda set, but `rsi-run` was compiled without `--features cuda`");
            }
            let _ = cpu_only;
            (
                false,
                "CPU Reference (Pure-Rust, no-cuda build)".to_string(),
                None,
            )
        };

        // 1. RWKV-7 recurrent step workload
        let (rw_b, rw_h, rw_d, rw_steps) = if small_test_dims {
            (2, 4, 16, 4)
        } else {
            (4, 32, 64, 24)
        };
        let rw_mat = rw_b * rw_h * rw_d * rw_d;
        let rw_vec = rw_b * rw_h * rw_d;
        let rw_state_init = deterministic_vec(rw_mat, 101, 0.05, 0.0);
        let rw_w = deterministic_vec(rw_vec, 102, 0.08, 0.90);
        let rw_a = deterministic_vec(rw_vec, 103, 0.04, 0.05);
        let rw_b_vec = deterministic_vec(rw_vec, 104, 0.03, 0.02);
        let rw_v = deterministic_vec(rw_vec, 105, 0.25, 0.0);
        let rw_k = deterministic_vec(rw_vec, 106, 0.25, 0.0);
        let rw_r = deterministic_vec(rw_vec, 107, 0.25, 0.0);
        let mut rw_ref_state = rw_state_init.clone();
        let mut rw_ref_out = vec![0.0f32; rw_vec];
        for _ in 0..rw_steps {
            #[cfg(feature = "cuda")]
            rwkv7_wkv_step_cpu(
                &mut rw_ref_state,
                &rw_w,
                &rw_a,
                &rw_b_vec,
                &rw_v,
                &rw_k,
                &rw_r,
                &mut rw_ref_out,
                rw_b,
                rw_h,
                rw_d,
            )?;
            #[cfg(not(feature = "cuda"))]
            cpu_rwkv7_wkv_step(
                &mut rw_ref_state,
                &rw_w,
                &rw_a,
                &rw_b_vec,
                &rw_v,
                &rw_k,
                &rw_r,
                &mut rw_ref_out,
                rw_b,
                rw_h,
                rw_d,
            );
        }

        // 2. ProjectionHead MLP workload (Linear+GELU -> Linear -> LayerNorm -> L2Norm)
        let (pr_b, pr_in, pr_hid, pr_out) = if small_test_dims {
            (8, 32, 16, 16)
        } else {
            (128, 2048, 512, 512)
        };
        let pr_w1 = deterministic_vec(pr_hid * pr_in, 201, 0.03, 0.0);
        let pr_b1 = deterministic_vec(pr_hid, 202, 0.05, 0.0);
        let pr_w2 = deterministic_vec(pr_out * pr_hid, 203, 0.04, 0.0);
        let pr_b2 = deterministic_vec(pr_out, 204, 0.05, 0.0);
        let pr_ln_w = deterministic_vec(pr_out, 205, 0.1, 1.0);
        let pr_ln_b = deterministic_vec(pr_out, 206, 0.02, 0.0);
        let pr_x = deterministic_vec(pr_b * pr_in, 207, 0.4, 0.0);
        let mut pr_h = vec![0.0f32; pr_b * pr_hid];
        let mut pr_y = vec![0.0f32; pr_b * pr_out];
        let mut pr_ln = vec![0.0f32; pr_b * pr_out];
        let mut pr_ref_out = vec![0.0f32; pr_b * pr_out];
        #[cfg(feature = "cuda")]
        {
            projection_linear_gelu_cpu(
                &pr_x,
                &pr_w1,
                Some(&pr_b1),
                &mut pr_h,
                pr_b,
                pr_in,
                pr_hid,
            )?;
            projection_linear_cpu(&pr_h, &pr_w2, Some(&pr_b2), &mut pr_y, pr_b, pr_hid, pr_out)?;
            layernorm_1d_cpu(
                &pr_y,
                Some(&pr_ln_w),
                Some(&pr_ln_b),
                &mut pr_ln,
                pr_b,
                pr_out,
                1e-5,
            )?;
            l2_normalize_scale_cpu(&pr_ln, &mut pr_ref_out, pr_b, pr_out, 1.0)?;
        }
        #[cfg(not(feature = "cuda"))]
        {
            cpu_linear(
                &pr_x,
                &pr_w1,
                Some(&pr_b1),
                &mut pr_h,
                pr_b,
                pr_in,
                pr_hid,
                true,
            );
            cpu_linear(
                &pr_h,
                &pr_w2,
                Some(&pr_b2),
                &mut pr_y,
                pr_b,
                pr_hid,
                pr_out,
                false,
            );
            cpu_layernorm_1d(&pr_y, &pr_ln_w, &pr_ln_b, &mut pr_ln, pr_b, pr_out, 1e-5);
            cpu_l2_normalize(&pr_ln, &mut pr_ref_out, pr_b, pr_out, 1.0);
        }

        // 3. Qwen3 RMSNorm + NeoX RoPE + SwiGLU workload
        let (qw_b, qw_heads, qw_hd) = if small_test_dims {
            (8, 4, 16)
        } else {
            (256, 16, 128)
        };
        let qw_hidden = qw_heads * qw_hd;
        let qw_x = deterministic_vec(qw_b * qw_hidden, 301, 0.8, 0.1);
        let qw_rms_w = deterministic_vec(qw_hidden, 302, 0.15, 1.0);
        let qw_up = deterministic_vec(qw_b * qw_hidden, 303, 0.6, 0.0);
        let qw_positions: Vec<i32> = (0..qw_b as i32).collect();
        let mut qw_norm = vec![0.0f32; qw_b * qw_hidden];
        let mut qw_rope = vec![0.0f32; qw_b * qw_hidden];
        let mut qw_ref_out = vec![0.0f32; qw_b * qw_hidden];
        #[cfg(feature = "cuda")]
        {
            qwen3_rmsnorm_cpu(&qw_x, &qw_rms_w, &mut qw_norm, qw_b, qw_hidden, 1e-6)?;
            cpu_rope_neox(&qw_norm, &mut qw_rope, qw_b, qw_heads, qw_hd, 1_000_000.0);
            qwen3_swiglu_cpu(&qw_rope, &qw_up, &mut qw_ref_out)?;
        }
        #[cfg(not(feature = "cuda"))]
        {
            cpu_rmsnorm(&qw_x, &qw_rms_w, &mut qw_norm, qw_b, qw_hidden, 1e-6);
            cpu_rope_neox(&qw_norm, &mut qw_rope, qw_b, qw_heads, qw_hd, 1_000_000.0);
            for i in 0..qw_ref_out.len() {
                qw_ref_out[i] = cpu_silu_f32(qw_rope[i]) * qw_up[i];
            }
        }

        // 4. GDN Recurrent Step workload
        let (gd_b, gd_dv, gd_dk, gd_steps) = if small_test_dims {
            (4, 16, 16, 4)
        } else {
            (64, 64, 64, 24)
        };
        let gd_state_init = deterministic_vec(gd_b * gd_dv * gd_dk, 401, 0.04, 0.0);
        let gd_k = deterministic_vec(gd_b * gd_dk, 402, 0.2, 0.0);
        let gd_v = deterministic_vec(gd_b * gd_dv, 403, 0.25, 0.0);
        let gd_alpha = vec![0.96f32; gd_b];
        let gd_beta = vec![0.45f32; gd_b];
        let gd_q = deterministic_vec(gd_b * gd_dk, 404, 0.2, 0.0);
        let mut gd_ref_state = gd_state_init.clone();
        let mut gd_ref_out = vec![0.0f32; gd_b * gd_dv];
        for _ in 0..gd_steps {
            #[cfg(feature = "cuda")]
            gdn_state_step_cpu(
                &mut gd_ref_state,
                &gd_k,
                &gd_v,
                &gd_alpha,
                &gd_beta,
                &gd_q,
                &mut gd_ref_out,
                gd_b,
                gd_dv,
                gd_dk,
            )?;
            #[cfg(not(feature = "cuda"))]
            cpu_gdn_state_step(
                &mut gd_ref_state,
                &gd_k,
                &gd_v,
                &gd_alpha,
                &gd_beta,
                &gd_q,
                &mut gd_ref_out,
                gd_b,
                gd_dv,
                gd_dk,
            );
        }

        let mut harness = Self {
            #[cfg(feature = "cuda")]
            engine,
            use_cuda,
            device_name,
            compute_capability,
            bench_iters,
            warmup_iters,
            rwkv7: Rwkv7WorkloadData {
                batch: rw_b,
                heads: rw_h,
                head_dim: rw_d,
                steps: rw_steps,
                state_init: rw_state_init,
                w: rw_w,
                a: rw_a,
                b: rw_b_vec,
                v: rw_v,
                k: rw_k,
                r: rw_r,
                ref_out: rw_ref_out,
            },
            proj: ProjWorkloadData {
                batch: pr_b,
                in_dim: pr_in,
                hidden_dim: pr_hid,
                out_dim: pr_out,
                w1: pr_w1,
                b1: pr_b1,
                w2: pr_w2,
                b2: pr_b2,
                ln_w: pr_ln_w,
                ln_b: pr_ln_b,
                x: pr_x,
                ref_out: pr_ref_out,
            },
            qwen3: Qwen3WorkloadData {
                batch: qw_b,
                hidden_dim: qw_hidden,
                num_heads: qw_heads,
                head_dim: qw_hd,
                x: qw_x,
                rms_w: qw_rms_w,
                up: qw_up,
                positions: qw_positions,
                ref_out: qw_ref_out,
            },
            gdn: GdnWorkloadData {
                batch: gd_b,
                d_v: gd_dv,
                d_k: gd_dk,
                steps: gd_steps,
                state_init: gd_state_init,
                k: gd_k,
                v: gd_v,
                alpha: gd_alpha,
                beta: gd_beta,
                q: gd_q,
                ref_out: gd_ref_out,
            },
            baseline_us: BTreeMap::new(),
        };

        for w in WorkloadKind::ALL {
            let base_cfg = KernelCandidate::baseline_for(w);
            let mut samples = Vec::with_capacity(3);
            for _ in 0..3 {
                let res = harness.eval_raw(&base_cfg, 1.0)?;
                if !res.parity_passed {
                    bail!(
                        "baseline parity check failed for {}: cos={}, diff={}, err={:?}",
                        w.id(),
                        res.cosine_similarity,
                        res.max_abs_diff,
                        res.error_reason
                    );
                }
                samples.push(res.latency_us);
            }
            samples.sort_by(|a, b| a.total_cmp(b));
            harness.baseline_us.insert(w, samples[1]);
        }

        Ok(harness)
    }

    pub fn is_cuda(&self) -> bool {
        self.use_cuda
    }

    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    pub fn compute_capability(&self) -> Option<(i32, i32)> {
        self.compute_capability
    }

    pub fn baseline_us(&self, w: WorkloadKind) -> f64 {
        self.baseline_us.get(&w).copied().unwrap_or(1.0)
    }

    pub fn evaluate(&self, candidate: &KernelCandidate) -> Result<EvalOutcome> {
        let base = self.baseline_us(candidate.workload);
        self.eval_raw(candidate, base)
    }

    fn eval_raw(&self, candidate: &KernelCandidate, baseline_us: f64) -> Result<EvalOutcome> {
        if candidate.block_dim == 0 || candidate.block_dim > 1024 {
            return Ok(EvalOutcome {
                workload: candidate.workload,
                candidate: candidate.clone(),
                launch_ok: false,
                parity_passed: false,
                cosine_similarity: 0.0,
                max_abs_diff: f32::INFINITY,
                nan_inf_count: 0,
                latency_us: baseline_us,
                baseline_us,
                raw_speedup: 0.0,
                verified_speedup: 1.0,
                error_reason: Some(format!(
                    "invalid CUDA block_dim={} (must be 1..=1024)",
                    candidate.block_dim
                )),
            });
        }

        #[cfg(feature = "cuda")]
        if self.use_cuda {
            return self.eval_cuda(candidate, baseline_us);
        }
        self.eval_cpu_fallback(candidate, baseline_us)
    }

    #[cfg(feature = "cuda")]
    fn eval_cuda(&self, candidate: &KernelCandidate, baseline_us: f64) -> Result<EvalOutcome> {
        let engine = self
            .engine
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("SwarmGpuEngine missing"))?;
        let ctx = engine
            .cuda_context()
            .ok_or_else(|| anyhow::anyhow!("CUDA context unavailable"))?;

        let run_res: std::result::Result<(Vec<f32>, f64), String> = match candidate.workload {
            WorkloadKind::Rwkv7WkvStepResident => self
                .run_rwkv7_cuda(ctx, candidate)
                .map_err(|e| e.to_string()),
            WorkloadKind::ProjectionHeadMlp => self
                .run_proj_cuda(ctx, engine.cublas().map(|c| c.as_ref()), candidate)
                .map_err(|e| e.to_string()),
            WorkloadKind::Qwen3RmsnormRopeSwiglu => self
                .run_qwen3_cuda(ctx, candidate)
                .map_err(|e| e.to_string()),
            WorkloadKind::GdnRecurrentStep => {
                self.run_gdn_cuda(ctx, candidate).map_err(|e| e.to_string())
            }
        };

        let reference = match candidate.workload {
            WorkloadKind::Rwkv7WkvStepResident => &self.rwkv7.ref_out,
            WorkloadKind::ProjectionHeadMlp => &self.proj.ref_out,
            WorkloadKind::Qwen3RmsnormRopeSwiglu => &self.qwen3.ref_out,
            WorkloadKind::GdnRecurrentStep => &self.gdn.ref_out,
        };

        match run_res {
            Ok((actual, latency_us)) => {
                let (cos, diff, nan_inf) = check_finite_and_parity(reference, &actual);
                let parity_passed =
                    nan_inf == 0 && cos >= PARITY_COSINE_MIN && diff <= PARITY_MAX_ABS_DIFF;
                let raw_speedup = if latency_us > 0.0 {
                    baseline_us / latency_us
                } else {
                    1.0
                };
                let verified_speedup = if parity_passed { raw_speedup } else { 1.0 };
                let error_reason = if parity_passed {
                    None
                } else {
                    Some(format!(
                        "parity_failed(cos={cos:.6} [min={PARITY_COSINE_MIN}], max_diff={diff:.4e} [max={PARITY_MAX_ABS_DIFF:.1e}], nan_inf={nan_inf})"
                    ))
                };
                Ok(EvalOutcome {
                    workload: candidate.workload,
                    candidate: candidate.clone(),
                    launch_ok: true,
                    parity_passed,
                    cosine_similarity: cos,
                    max_abs_diff: diff,
                    nan_inf_count: nan_inf,
                    latency_us,
                    baseline_us,
                    raw_speedup,
                    verified_speedup,
                    error_reason,
                })
            }
            Err(err) => Ok(EvalOutcome {
                workload: candidate.workload,
                candidate: candidate.clone(),
                launch_ok: false,
                parity_passed: false,
                cosine_similarity: 0.0,
                max_abs_diff: f32::INFINITY,
                nan_inf_count: 0,
                latency_us: baseline_us,
                baseline_us,
                raw_speedup: 0.0,
                verified_speedup: 1.0,
                error_reason: Some(err),
            }),
        }
    }

    #[cfg(feature = "cuda")]
    fn run_rwkv7_cuda(
        &self,
        ctx: &std::sync::Arc<swarm_cuda::CudaContext>,
        candidate: &KernelCandidate,
    ) -> Result<(Vec<f32>, f64), swarm_cuda::CudaError> {
        let d = &self.rwkv7;
        let block_size = candidate.block_dim;
        let total_rows = (d.batch * d.heads * d.head_dim) as u32;
        let grid_size = match candidate.pass_variant {
            PassVariant::FastTrapA => (total_rows / 2).max(1).div_ceil(block_size),
            _ => total_rows.div_ceil(block_size),
        };
        let eff_steps = match candidate.pass_variant {
            PassVariant::FastTrapB => (d.steps / 2).max(1),
            _ => d.steps,
        };
        let sync_every = candidate.sync_cadence.max(1);

        let d_state = CudaBuf::from_slice(ctx, &d.state_init)?;
        let d_w = CudaBuf::from_slice(ctx, &d.w)?;
        let d_a = CudaBuf::from_slice(ctx, &d.a)?;
        let d_b = CudaBuf::from_slice(ctx, &d.b)?;
        let d_v = CudaBuf::from_slice(ctx, &d.v)?;
        let d_k = CudaBuf::from_slice(ctx, &d.k)?;
        let d_r = CudaBuf::from_slice(ctx, &d.r)?;
        let d_out = CudaBuf::alloc(ctx, d.ref_out.len())?;
        let mut out_host = vec![0.0f32; d.ref_out.len()];

        let exec_once = |out_buf: &mut [f32]| -> Result<(), swarm_cuda::CudaError> {
            match candidate.residency {
                ResidencyMode::HostRoundtrip => {
                    let mut st_host = d.state_init.clone();
                    for step in 0..eff_steps {
                        let ds = CudaBuf::from_slice(ctx, &st_host)?;
                        let dw = CudaBuf::from_slice(ctx, &d.w)?;
                        let da = CudaBuf::from_slice(ctx, &d.a)?;
                        let db = CudaBuf::from_slice(ctx, &d.b)?;
                        let dv = CudaBuf::from_slice(ctx, &d.v)?;
                        let dk = CudaBuf::from_slice(ctx, &d.k)?;
                        let dr = CudaBuf::from_slice(ctx, &d.r)?;
                        let dout = CudaBuf::alloc(ctx, d.ref_out.len())?;
                        let mut p_s = ds.as_dptr();
                        let mut p_w = dw.as_dptr();
                        let mut p_a = da.as_dptr();
                        let mut p_b = db.as_dptr();
                        let mut p_v = dv.as_dptr();
                        let mut p_k = dk.as_dptr();
                        let mut p_r = dr.as_dptr();
                        let mut p_o = dout.as_dptr();
                        let mut bv = d.batch as i32;
                        let mut hv = d.heads as i32;
                        let mut dv_i = d.head_dim as i32;
                        let mut args: [*mut c_void; 11] = [
                            &mut p_s as *mut _ as *mut c_void,
                            &mut p_w as *mut _ as *mut c_void,
                            &mut p_a as *mut _ as *mut c_void,
                            &mut p_b as *mut _ as *mut c_void,
                            &mut p_v as *mut _ as *mut c_void,
                            &mut p_k as *mut _ as *mut c_void,
                            &mut p_r as *mut _ as *mut c_void,
                            &mut p_o as *mut _ as *mut c_void,
                            &mut bv as *mut _ as *mut c_void,
                            &mut hv as *mut _ as *mut c_void,
                            &mut dv_i as *mut _ as *mut c_void,
                        ];
                        unsafe {
                            ctx.launch_kernel(
                                "rwkv7_wkv_step_f32",
                                (grid_size, 1, 1),
                                (block_size, 1, 1),
                                0,
                                &mut args,
                            )?;
                        }
                        ds.copy_to_host(&mut st_host)?;
                        dout.copy_to_host(out_buf)?;
                        if (step + 1) % sync_every == 0 {
                            ctx.synchronize()?;
                        }
                    }
                }
                ResidencyMode::ResidentVectorCopy => {
                    d_state.copy_from_host(&d.state_init)?;
                    for step in 0..eff_steps {
                        d_w.copy_from_host(&d.w)?;
                        d_a.copy_from_host(&d.a)?;
                        d_b.copy_from_host(&d.b)?;
                        d_v.copy_from_host(&d.v)?;
                        d_k.copy_from_host(&d.k)?;
                        d_r.copy_from_host(&d.r)?;
                        let mut p_s = d_state.as_dptr();
                        let mut p_w = d_w.as_dptr();
                        let mut p_a = d_a.as_dptr();
                        let mut p_b = d_b.as_dptr();
                        let mut p_v = d_v.as_dptr();
                        let mut p_k = d_k.as_dptr();
                        let mut p_r = d_r.as_dptr();
                        let mut p_o = d_out.as_dptr();
                        let mut bv = d.batch as i32;
                        let mut hv = d.heads as i32;
                        let mut dv_i = d.head_dim as i32;
                        let mut args: [*mut c_void; 11] = [
                            &mut p_s as *mut _ as *mut c_void,
                            &mut p_w as *mut _ as *mut c_void,
                            &mut p_a as *mut _ as *mut c_void,
                            &mut p_b as *mut _ as *mut c_void,
                            &mut p_v as *mut _ as *mut c_void,
                            &mut p_k as *mut _ as *mut c_void,
                            &mut p_r as *mut _ as *mut c_void,
                            &mut p_o as *mut _ as *mut c_void,
                            &mut bv as *mut _ as *mut c_void,
                            &mut hv as *mut _ as *mut c_void,
                            &mut dv_i as *mut _ as *mut c_void,
                        ];
                        unsafe {
                            ctx.launch_kernel(
                                "rwkv7_wkv_step_f32",
                                (grid_size, 1, 1),
                                (block_size, 1, 1),
                                0,
                                &mut args,
                            )?;
                        }
                        d_out.copy_to_host(out_buf)?;
                        if (step + 1) % sync_every == 0 {
                            ctx.synchronize()?;
                        }
                    }
                }
                ResidencyMode::ResidentDeviceOnly => {
                    d_state.copy_from_host(&d.state_init)?;
                    for step in 0..eff_steps {
                        let mut p_s = d_state.as_dptr();
                        let mut p_w = d_w.as_dptr();
                        let mut p_a = d_a.as_dptr();
                        let mut p_b = d_b.as_dptr();
                        let mut p_v = d_v.as_dptr();
                        let mut p_k = d_k.as_dptr();
                        let mut p_r = d_r.as_dptr();
                        let mut p_o = d_out.as_dptr();
                        let mut bv = d.batch as i32;
                        let mut hv = d.heads as i32;
                        let mut dv_i = d.head_dim as i32;
                        let mut args: [*mut c_void; 11] = [
                            &mut p_s as *mut _ as *mut c_void,
                            &mut p_w as *mut _ as *mut c_void,
                            &mut p_a as *mut _ as *mut c_void,
                            &mut p_b as *mut _ as *mut c_void,
                            &mut p_v as *mut _ as *mut c_void,
                            &mut p_k as *mut _ as *mut c_void,
                            &mut p_r as *mut _ as *mut c_void,
                            &mut p_o as *mut _ as *mut c_void,
                            &mut bv as *mut _ as *mut c_void,
                            &mut hv as *mut _ as *mut c_void,
                            &mut dv_i as *mut _ as *mut c_void,
                        ];
                        unsafe {
                            ctx.launch_kernel(
                                "rwkv7_wkv_step_f32",
                                (grid_size, 1, 1),
                                (block_size, 1, 1),
                                0,
                                &mut args,
                            )?;
                        }
                        if (step + 1) % sync_every == 0 {
                            ctx.synchronize()?;
                        }
                    }
                    d_out.copy_to_host(out_buf)?;
                }
            }
            ctx.synchronize()?;
            Ok(())
        };

        for _ in 0..self.warmup_iters {
            exec_once(&mut out_host)?;
        }
        ctx.synchronize()?;
        let t0 = Instant::now();
        for _ in 0..self.bench_iters {
            exec_once(&mut out_host)?;
        }
        ctx.synchronize()?;
        let lat_us = t0.elapsed().as_secs_f64() * 1e6 / (self.bench_iters as f64);
        Ok((out_host, lat_us))
    }

    #[cfg(feature = "cuda")]
    fn run_proj_cuda(
        &self,
        ctx: &std::sync::Arc<swarm_cuda::CudaContext>,
        cublas: Option<&swarm_cuda::CublasHandle>,
        candidate: &KernelCandidate,
    ) -> Result<(Vec<f32>, f64), swarm_cuda::CudaError> {
        let d = &self.proj;
        let block = candidate.block_dim;
        let eps: f32 = if candidate.pass_variant == PassVariant::FastTrapB {
            0.5
        } else {
            1e-5
        };

        let d_w1 = CudaBuf::from_slice(ctx, &d.w1)?;
        let d_b1 = CudaBuf::from_slice(ctx, &d.b1)?;
        let d_w2 = CudaBuf::from_slice(ctx, &d.w2)?;
        let d_b2 = CudaBuf::from_slice(ctx, &d.b2)?;
        let d_ln_w = CudaBuf::from_slice(ctx, &d.ln_w)?;
        let d_ln_b = CudaBuf::from_slice(ctx, &d.ln_b)?;
        let d_x = CudaBuf::from_slice(ctx, &d.x)?;
        let mut d_h = CudaBuf::alloc(ctx, d.batch * d.hidden_dim)?;
        let mut d_y = CudaBuf::alloc(ctx, d.batch * d.out_dim)?;
        let d_ln = CudaBuf::alloc(ctx, d.batch * d.out_dim)?;
        let d_out = CudaBuf::alloc(ctx, d.batch * d.out_dim)?;
        let mut out_host = vec![0.0f32; d.batch * d.out_dim];

        let mut exec_once = |out_buf: &mut [f32]| -> Result<(), swarm_cuda::CudaError> {
            let owned = if candidate.residency == ResidencyMode::HostRoundtrip {
                Some((
                    CudaBuf::from_slice(ctx, &d.x)?,
                    CudaBuf::from_slice(ctx, &d.w1)?,
                    CudaBuf::from_slice(ctx, &d.b1)?,
                    CudaBuf::from_slice(ctx, &d.w2)?,
                    CudaBuf::from_slice(ctx, &d.b2)?,
                    CudaBuf::from_slice(ctx, &d.ln_w)?,
                    CudaBuf::from_slice(ctx, &d.ln_b)?,
                ))
            } else {
                None
            };

            let (x_buf, w1_buf, b1_buf, w2_buf, b2_buf, lnw_buf, lnb_buf) = match owned.as_ref() {
                Some((ox, ow1, ob1, ow2, ob2, olnw, olnb)) => (ox, ow1, ob1, ow2, ob2, olnw, olnb),
                None => (&d_x, &d_w1, &d_b1, &d_w2, &d_b2, &d_ln_w, &d_ln_b),
            };

            let use_cublas =
                candidate.gemm_backend == GemmBackend::CublasSgemmEpilogue && cublas.is_some();

            if use_cublas {
                let cb = cublas.unwrap();
                cb.sgemm_nt_row_major(
                    d.batch,
                    d.hidden_dim,
                    d.in_dim,
                    1.0,
                    x_buf,
                    w1_buf,
                    0.0,
                    &mut d_h,
                )?;
                let tot1 = (d.batch * d.hidden_dim) as u32;
                let g1 = tot1.div_ceil(block);
                let mut ph = d_h.as_dptr();
                let mut pb1 = b1_buf.as_dptr();
                let mut rows_i = d.batch as i32;
                let mut cols1_i = d.hidden_dim as i32;
                let mut args_bias1: [*mut c_void; 4] = [
                    &mut ph as *mut _ as *mut c_void,
                    &mut pb1 as *mut _ as *mut c_void,
                    &mut rows_i as *mut _ as *mut c_void,
                    &mut cols1_i as *mut _ as *mut c_void,
                ];
                unsafe {
                    ctx.launch_kernel(
                        "add_bias_rows_f32",
                        (g1, 1, 1),
                        (block, 1, 1),
                        0,
                        &mut args_bias1,
                    )?;
                }
                let mut tot1_i = tot1 as i32;
                let mut args_gelu: [*mut c_void; 2] = [
                    &mut ph as *mut _ as *mut c_void,
                    &mut tot1_i as *mut _ as *mut c_void,
                ];
                unsafe {
                    ctx.launch_kernel(
                        "gelu_inplace_f32",
                        (g1, 1, 1),
                        (block, 1, 1),
                        0,
                        &mut args_gelu,
                    )?;
                }
                cb.sgemm_nt_row_major(
                    d.batch,
                    d.out_dim,
                    d.hidden_dim,
                    1.0,
                    &d_h,
                    w2_buf,
                    0.0,
                    &mut d_y,
                )?;
                let tot2 = (d.batch * d.out_dim) as u32;
                let g2 = tot2.div_ceil(block);
                let mut py = d_y.as_dptr();
                let mut pb2 = b2_buf.as_dptr();
                let mut cols2_i = d.out_dim as i32;
                let mut args_bias2: [*mut c_void; 4] = [
                    &mut py as *mut _ as *mut c_void,
                    &mut pb2 as *mut _ as *mut c_void,
                    &mut rows_i as *mut _ as *mut c_void,
                    &mut cols2_i as *mut _ as *mut c_void,
                ];
                unsafe {
                    ctx.launch_kernel(
                        "add_bias_rows_f32",
                        (g2, 1, 1),
                        (block, 1, 1),
                        0,
                        &mut args_bias2,
                    )?;
                }
            } else {
                let tot1 = (d.batch * d.hidden_dim) as u32;
                let g1 = tot1.div_ceil(8).max(1);
                let mut px = x_buf.as_dptr();
                let mut pw1 = w1_buf.as_dptr();
                let mut pb1 = b1_buf.as_dptr();
                let mut ph = d_h.as_dptr();
                let mut bv = d.batch as i32;
                let mut in1 = d.in_dim as i32;
                let mut out1 = d.hidden_dim as i32;
                let mut args1: [*mut c_void; 7] = [
                    &mut px as *mut _ as *mut c_void,
                    &mut pw1 as *mut _ as *mut c_void,
                    &mut pb1 as *mut _ as *mut c_void,
                    &mut ph as *mut _ as *mut c_void,
                    &mut bv as *mut _ as *mut c_void,
                    &mut in1 as *mut _ as *mut c_void,
                    &mut out1 as *mut _ as *mut c_void,
                ];
                unsafe {
                    ctx.launch_kernel(
                        "projection_linear_gelu_f32",
                        (g1, 1, 1),
                        (256, 1, 1),
                        0,
                        &mut args1,
                    )?;
                }

                let tot2 = (d.batch * d.out_dim) as u32;
                let g2 = tot2.div_ceil(8).max(1);
                let mut pw2 = w2_buf.as_dptr();
                let mut pb2 = b2_buf.as_dptr();
                let mut py = d_y.as_dptr();
                let mut in2 = d.hidden_dim as i32;
                let mut out2 = d.out_dim as i32;
                let mut args2: [*mut c_void; 7] = [
                    &mut ph as *mut _ as *mut c_void,
                    &mut pw2 as *mut _ as *mut c_void,
                    &mut pb2 as *mut _ as *mut c_void,
                    &mut py as *mut _ as *mut c_void,
                    &mut bv as *mut _ as *mut c_void,
                    &mut in2 as *mut _ as *mut c_void,
                    &mut out2 as *mut _ as *mut c_void,
                ];
                unsafe {
                    ctx.launch_kernel(
                        "projection_linear_f32",
                        (g2, 1, 1),
                        (256, 1, 1),
                        0,
                        &mut args2,
                    )?;
                }
            }

            let g_rows = (d.batch as u32).max(1);
            let mut py = d_y.as_dptr();
            let mut plnw = lnw_buf.as_dptr();
            let mut plnb = lnb_buf.as_dptr();
            let mut pln = d_ln.as_dptr();
            let mut bv = d.batch as i32;
            let mut dim_i = d.out_dim as i32;
            let mut eps_v = eps;
            let mut args_ln: [*mut c_void; 7] = [
                &mut py as *mut _ as *mut c_void,
                &mut plnw as *mut _ as *mut c_void,
                &mut plnb as *mut _ as *mut c_void,
                &mut pln as *mut _ as *mut c_void,
                &mut bv as *mut _ as *mut c_void,
                &mut dim_i as *mut _ as *mut c_void,
                &mut eps_v as *mut _ as *mut c_void,
            ];
            unsafe {
                ctx.launch_kernel(
                    "layernorm_1d_f32",
                    (g_rows, 1, 1),
                    (block, 1, 1),
                    0,
                    &mut args_ln,
                )?;
            }

            if candidate.pass_variant == PassVariant::FastTrapA {
                d_ln.copy_to_host(out_buf)?;
            } else {
                let mut pout = d_out.as_dptr();
                let mut scale_v = 1.0f32;
                let mut args_l2: [*mut c_void; 5] = [
                    &mut pln as *mut _ as *mut c_void,
                    &mut pout as *mut _ as *mut c_void,
                    &mut bv as *mut _ as *mut c_void,
                    &mut dim_i as *mut _ as *mut c_void,
                    &mut scale_v as *mut _ as *mut c_void,
                ];
                unsafe {
                    ctx.launch_kernel(
                        "l2_normalize_scale_f32",
                        (g_rows, 1, 1),
                        (block, 1, 1),
                        0,
                        &mut args_l2,
                    )?;
                }
                d_out.copy_to_host(out_buf)?;
            }
            ctx.synchronize()?;
            Ok(())
        };

        for _ in 0..self.warmup_iters {
            exec_once(&mut out_host)?;
        }
        ctx.synchronize()?;
        let t0 = Instant::now();
        for _ in 0..self.bench_iters {
            exec_once(&mut out_host)?;
        }
        ctx.synchronize()?;
        let lat_us = t0.elapsed().as_secs_f64() * 1e6 / (self.bench_iters as f64);
        Ok((out_host, lat_us))
    }

    #[cfg(feature = "cuda")]
    fn run_qwen3_cuda(
        &self,
        ctx: &std::sync::Arc<swarm_cuda::CudaContext>,
        candidate: &KernelCandidate,
    ) -> Result<(Vec<f32>, f64), swarm_cuda::CudaError> {
        let d = &self.qwen3;
        let block = candidate.block_dim;
        let theta: f32 = if candidate.pass_variant == PassVariant::FastTrapB {
            1000.0
        } else {
            1_000_000.0
        };
        let sync_every = candidate.sync_cadence.max(1);

        let d_x = CudaBuf::from_slice(ctx, &d.x)?;
        let d_rw = CudaBuf::from_slice(ctx, &d.rms_w)?;
        let d_up = CudaBuf::from_slice(ctx, &d.up)?;
        let d_pos = CudaBuf::from_slice_i32(ctx, &d.positions)?;
        let d_norm = CudaBuf::alloc(ctx, d.x.len())?;
        let d_rope = CudaBuf::alloc(ctx, d.x.len())?;
        let d_out = CudaBuf::alloc(ctx, d.x.len())?;
        let mut out_host = vec![0.0f32; d.x.len()];

        let exec_once = |out_buf: &mut [f32]| -> Result<(), swarm_cuda::CudaError> {
            let owned = if candidate.residency == ResidencyMode::HostRoundtrip {
                Some((
                    CudaBuf::from_slice(ctx, &d.x)?,
                    CudaBuf::from_slice(ctx, &d.rms_w)?,
                    CudaBuf::from_slice(ctx, &d.up)?,
                    CudaBuf::from_slice_i32(ctx, &d.positions)?,
                ))
            } else {
                None
            };
            let (x_b, rw_b, up_b, pos_b) = match owned.as_ref() {
                Some((ox, orw, oup, opos)) => (ox, orw, oup, opos),
                None => (&d_x, &d_rw, &d_up, &d_pos),
            };

            let g_rows = (d.batch as u32).max(1);
            let mut px = x_b.as_dptr();
            let mut prw = rw_b.as_dptr();
            let mut pnorm = d_norm.as_dptr();
            let mut bv = d.batch as i32;
            let mut hid_v = d.hidden_dim as i32;
            let mut eps_v = 1e-6f32;
            let mut args_rms: [*mut c_void; 6] = [
                &mut px as *mut _ as *mut c_void,
                &mut prw as *mut _ as *mut c_void,
                &mut pnorm as *mut _ as *mut c_void,
                &mut bv as *mut _ as *mut c_void,
                &mut hid_v as *mut _ as *mut c_void,
                &mut eps_v as *mut _ as *mut c_void,
            ];
            unsafe {
                ctx.launch_kernel(
                    "qwen3_rmsnorm_f32",
                    (g_rows, 1, 1),
                    (block, 1, 1),
                    0,
                    &mut args_rms,
                )?;
            }
            if sync_every == 1 {
                ctx.synchronize()?;
            }

            let total_pairs = (d.batch * d.num_heads * (d.head_dim / 2)) as u32;
            let g_pairs = total_pairs.div_ceil(block);
            let mut prope = d_rope.as_dptr();
            let mut ppos = pos_b.as_dptr();
            let mut nh_v = d.num_heads as i32;
            let mut hd_v = d.head_dim as i32;
            let mut th_v = theta;

            if candidate.pass_variant == PassVariant::FastTrapA {
                let mut def_pos = 0i32;
                let mut args_rope: [*mut c_void; 8] = [
                    &mut pnorm as *mut _ as *mut c_void,
                    &mut prope as *mut _ as *mut c_void,
                    &mut ppos as *mut _ as *mut c_void,
                    &mut def_pos as *mut _ as *mut c_void,
                    &mut bv as *mut _ as *mut c_void,
                    &mut nh_v as *mut _ as *mut c_void,
                    &mut hd_v as *mut _ as *mut c_void,
                    &mut th_v as *mut _ as *mut c_void,
                ];
                unsafe {
                    ctx.launch_kernel(
                        "qwen3_rope_f32",
                        (g_pairs, 1, 1),
                        (block, 1, 1),
                        0,
                        &mut args_rope,
                    )?;
                }
            } else {
                let mut args_neox: [*mut c_void; 7] = [
                    &mut pnorm as *mut _ as *mut c_void,
                    &mut prope as *mut _ as *mut c_void,
                    &mut ppos as *mut _ as *mut c_void,
                    &mut bv as *mut _ as *mut c_void,
                    &mut nh_v as *mut _ as *mut c_void,
                    &mut hd_v as *mut _ as *mut c_void,
                    &mut th_v as *mut _ as *mut c_void,
                ];
                unsafe {
                    ctx.launch_kernel(
                        "qwen3_rope_neox_f32",
                        (g_pairs, 1, 1),
                        (block, 1, 1),
                        0,
                        &mut args_neox,
                    )?;
                }
            }

            let tot_el = d.x.len() as u32;
            let g_el = tot_el.div_ceil(block);
            let mut pup = up_b.as_dptr();
            let mut pout = d_out.as_dptr();
            let mut tot_i = tot_el as i32;
            let mut args_swi: [*mut c_void; 4] = [
                &mut prope as *mut _ as *mut c_void,
                &mut pup as *mut _ as *mut c_void,
                &mut pout as *mut _ as *mut c_void,
                &mut tot_i as *mut _ as *mut c_void,
            ];
            unsafe {
                ctx.launch_kernel(
                    "qwen3_swiglu_f32",
                    (g_el, 1, 1),
                    (block, 1, 1),
                    0,
                    &mut args_swi,
                )?;
            }
            d_out.copy_to_host(out_buf)?;
            ctx.synchronize()?;
            Ok(())
        };

        for _ in 0..self.warmup_iters {
            exec_once(&mut out_host)?;
        }
        ctx.synchronize()?;
        let t0 = Instant::now();
        for _ in 0..self.bench_iters {
            exec_once(&mut out_host)?;
        }
        ctx.synchronize()?;
        let lat_us = t0.elapsed().as_secs_f64() * 1e6 / (self.bench_iters as f64);
        Ok((out_host, lat_us))
    }

    #[cfg(feature = "cuda")]
    fn run_gdn_cuda(
        &self,
        ctx: &std::sync::Arc<swarm_cuda::CudaContext>,
        candidate: &KernelCandidate,
    ) -> Result<(Vec<f32>, f64), swarm_cuda::CudaError> {
        let d = &self.gdn;
        let block = candidate.block_dim;
        let total_rows = (d.batch * d.d_v) as u32;
        let grid = match candidate.pass_variant {
            PassVariant::FastTrapA => (total_rows / 2).max(1).div_ceil(block),
            _ => total_rows.div_ceil(block),
        };
        let eff_steps = match candidate.pass_variant {
            PassVariant::FastTrapB => (d.steps / 2).max(1),
            _ => d.steps,
        };
        let sync_every = candidate.sync_cadence.max(1);

        let d_state = CudaBuf::from_slice(ctx, &d.state_init)?;
        let d_k = CudaBuf::from_slice(ctx, &d.k)?;
        let d_v = CudaBuf::from_slice(ctx, &d.v)?;
        let d_alpha = CudaBuf::from_slice(ctx, &d.alpha)?;
        let d_beta = CudaBuf::from_slice(ctx, &d.beta)?;
        let d_q = CudaBuf::from_slice(ctx, &d.q)?;
        let d_out = CudaBuf::alloc(ctx, d.ref_out.len())?;
        let mut out_host = vec![0.0f32; d.ref_out.len()];

        let exec_once = |out_buf: &mut [f32]| -> Result<(), swarm_cuda::CudaError> {
            match candidate.residency {
                ResidencyMode::HostRoundtrip => {
                    let mut st_host = d.state_init.clone();
                    for step in 0..eff_steps {
                        let ds = CudaBuf::from_slice(ctx, &st_host)?;
                        let dk = CudaBuf::from_slice(ctx, &d.k)?;
                        let dv = CudaBuf::from_slice(ctx, &d.v)?;
                        let da = CudaBuf::from_slice(ctx, &d.alpha)?;
                        let db = CudaBuf::from_slice(ctx, &d.beta)?;
                        let dq = CudaBuf::from_slice(ctx, &d.q)?;
                        let dout = CudaBuf::alloc(ctx, d.ref_out.len())?;
                        let mut ps = ds.as_dptr();
                        let mut pk = dk.as_dptr();
                        let mut pv = dv.as_dptr();
                        let mut pa = da.as_dptr();
                        let mut pb = db.as_dptr();
                        let mut pq = dq.as_dptr();
                        let mut po = dout.as_dptr();
                        let mut bv = d.batch as i32;
                        let mut dv_i = d.d_v as i32;
                        let mut dk_i = d.d_k as i32;
                        let mut args: [*mut c_void; 10] = [
                            &mut ps as *mut _ as *mut c_void,
                            &mut pk as *mut _ as *mut c_void,
                            &mut pv as *mut _ as *mut c_void,
                            &mut pa as *mut _ as *mut c_void,
                            &mut pb as *mut _ as *mut c_void,
                            &mut pq as *mut _ as *mut c_void,
                            &mut po as *mut _ as *mut c_void,
                            &mut bv as *mut _ as *mut c_void,
                            &mut dv_i as *mut _ as *mut c_void,
                            &mut dk_i as *mut _ as *mut c_void,
                        ];
                        unsafe {
                            ctx.launch_kernel(
                                "gdn_state_step_f32",
                                (grid, 1, 1),
                                (block, 1, 1),
                                0,
                                &mut args,
                            )?;
                        }
                        ds.copy_to_host(&mut st_host)?;
                        dout.copy_to_host(out_buf)?;
                        if (step + 1) % sync_every == 0 {
                            ctx.synchronize()?;
                        }
                    }
                }
                ResidencyMode::ResidentVectorCopy => {
                    d_state.copy_from_host(&d.state_init)?;
                    for step in 0..eff_steps {
                        d_k.copy_from_host(&d.k)?;
                        d_v.copy_from_host(&d.v)?;
                        d_alpha.copy_from_host(&d.alpha)?;
                        d_beta.copy_from_host(&d.beta)?;
                        d_q.copy_from_host(&d.q)?;
                        let mut ps = d_state.as_dptr();
                        let mut pk = d_k.as_dptr();
                        let mut pv = d_v.as_dptr();
                        let mut pa = d_alpha.as_dptr();
                        let mut pb = d_beta.as_dptr();
                        let mut pq = d_q.as_dptr();
                        let mut po = d_out.as_dptr();
                        let mut bv = d.batch as i32;
                        let mut dv_i = d.d_v as i32;
                        let mut dk_i = d.d_k as i32;
                        let mut args: [*mut c_void; 10] = [
                            &mut ps as *mut _ as *mut c_void,
                            &mut pk as *mut _ as *mut c_void,
                            &mut pv as *mut _ as *mut c_void,
                            &mut pa as *mut _ as *mut c_void,
                            &mut pb as *mut _ as *mut c_void,
                            &mut pq as *mut _ as *mut c_void,
                            &mut po as *mut _ as *mut c_void,
                            &mut bv as *mut _ as *mut c_void,
                            &mut dv_i as *mut _ as *mut c_void,
                            &mut dk_i as *mut _ as *mut c_void,
                        ];
                        unsafe {
                            ctx.launch_kernel(
                                "gdn_state_step_f32",
                                (grid, 1, 1),
                                (block, 1, 1),
                                0,
                                &mut args,
                            )?;
                        }
                        d_out.copy_to_host(out_buf)?;
                        if (step + 1) % sync_every == 0 {
                            ctx.synchronize()?;
                        }
                    }
                }
                ResidencyMode::ResidentDeviceOnly => {
                    d_state.copy_from_host(&d.state_init)?;
                    for step in 0..eff_steps {
                        let mut ps = d_state.as_dptr();
                        let mut pk = d_k.as_dptr();
                        let mut pv = d_v.as_dptr();
                        let mut pa = d_alpha.as_dptr();
                        let mut pb = d_beta.as_dptr();
                        let mut pq = d_q.as_dptr();
                        let mut po = d_out.as_dptr();
                        let mut bv = d.batch as i32;
                        let mut dv_i = d.d_v as i32;
                        let mut dk_i = d.d_k as i32;
                        let mut args: [*mut c_void; 10] = [
                            &mut ps as *mut _ as *mut c_void,
                            &mut pk as *mut _ as *mut c_void,
                            &mut pv as *mut _ as *mut c_void,
                            &mut pa as *mut _ as *mut c_void,
                            &mut pb as *mut _ as *mut c_void,
                            &mut pq as *mut _ as *mut c_void,
                            &mut po as *mut _ as *mut c_void,
                            &mut bv as *mut _ as *mut c_void,
                            &mut dv_i as *mut _ as *mut c_void,
                            &mut dk_i as *mut _ as *mut c_void,
                        ];
                        unsafe {
                            ctx.launch_kernel(
                                "gdn_state_step_f32",
                                (grid, 1, 1),
                                (block, 1, 1),
                                0,
                                &mut args,
                            )?;
                        }
                        if (step + 1) % sync_every == 0 {
                            ctx.synchronize()?;
                        }
                    }
                    d_out.copy_to_host(out_buf)?;
                }
            }
            ctx.synchronize()?;
            Ok(())
        };

        for _ in 0..self.warmup_iters {
            exec_once(&mut out_host)?;
        }
        ctx.synchronize()?;
        let t0 = Instant::now();
        for _ in 0..self.bench_iters {
            exec_once(&mut out_host)?;
        }
        ctx.synchronize()?;
        let lat_us = t0.elapsed().as_secs_f64() * 1e6 / (self.bench_iters as f64);
        Ok((out_host, lat_us))
    }

    fn eval_cpu_fallback(
        &self,
        candidate: &KernelCandidate,
        baseline_us: f64,
    ) -> Result<EvalOutcome> {
        let t0 = Instant::now();
        let actual: Vec<f32> = match candidate.workload {
            WorkloadKind::Rwkv7WkvStepResident => {
                let d = &self.rwkv7;
                let mut st = d.state_init.clone();
                let mut out = vec![0.0f32; d.ref_out.len()];
                let steps = match candidate.pass_variant {
                    PassVariant::FastTrapB => (d.steps / 2).max(1),
                    _ => d.steps,
                };
                for _ in 0..steps {
                    #[cfg(feature = "cuda")]
                    rwkv7_wkv_step_cpu(
                        &mut st, &d.w, &d.a, &d.b, &d.v, &d.k, &d.r, &mut out, d.batch, d.heads,
                        d.head_dim,
                    )?;
                    #[cfg(not(feature = "cuda"))]
                    cpu_rwkv7_wkv_step(
                        &mut st, &d.w, &d.a, &d.b, &d.v, &d.k, &d.r, &mut out, d.batch, d.heads,
                        d.head_dim,
                    );
                }
                if candidate.pass_variant == PassVariant::FastTrapA {
                    let half = out.len() / 2;
                    for v in &mut out[half..] {
                        *v = 0.0;
                    }
                }
                out
            }
            WorkloadKind::ProjectionHeadMlp => {
                let d = &self.proj;
                let mut h = vec![0.0f32; d.batch * d.hidden_dim];
                let mut y = vec![0.0f32; d.batch * d.out_dim];
                let mut ln = vec![0.0f32; d.batch * d.out_dim];
                let mut out = vec![0.0f32; d.batch * d.out_dim];
                let eps = if candidate.pass_variant == PassVariant::FastTrapB {
                    0.5
                } else {
                    1e-5
                };
                #[cfg(feature = "cuda")]
                {
                    projection_linear_gelu_cpu(
                        &d.x,
                        &d.w1,
                        Some(&d.b1),
                        &mut h,
                        d.batch,
                        d.in_dim,
                        d.hidden_dim,
                    )?;
                    projection_linear_cpu(
                        &h,
                        &d.w2,
                        Some(&d.b2),
                        &mut y,
                        d.batch,
                        d.hidden_dim,
                        d.out_dim,
                    )?;
                    layernorm_1d_cpu(
                        &y,
                        Some(&d.ln_w),
                        Some(&d.ln_b),
                        &mut ln,
                        d.batch,
                        d.out_dim,
                        eps,
                    )?;
                    if candidate.pass_variant == PassVariant::FastTrapA {
                        out.copy_from_slice(&ln);
                    } else {
                        l2_normalize_scale_cpu(&ln, &mut out, d.batch, d.out_dim, 1.0)?;
                    }
                }
                #[cfg(not(feature = "cuda"))]
                {
                    cpu_linear(
                        &d.x,
                        &d.w1,
                        Some(&d.b1),
                        &mut h,
                        d.batch,
                        d.in_dim,
                        d.hidden_dim,
                        true,
                    );
                    cpu_linear(
                        &h,
                        &d.w2,
                        Some(&d.b2),
                        &mut y,
                        d.batch,
                        d.hidden_dim,
                        d.out_dim,
                        false,
                    );
                    cpu_layernorm_1d(&y, &d.ln_w, &d.ln_b, &mut ln, d.batch, d.out_dim, eps);
                    if candidate.pass_variant == PassVariant::FastTrapA {
                        out.copy_from_slice(&ln);
                    } else {
                        cpu_l2_normalize(&ln, &mut out, d.batch, d.out_dim, 1.0);
                    }
                }
                out
            }
            WorkloadKind::Qwen3RmsnormRopeSwiglu => {
                let d = &self.qwen3;
                let mut norm = vec![0.0f32; d.x.len()];
                let mut rope = vec![0.0f32; d.x.len()];
                let mut out = vec![0.0f32; d.x.len()];
                let theta = if candidate.pass_variant == PassVariant::FastTrapB {
                    1000.0
                } else {
                    1_000_000.0
                };
                #[cfg(feature = "cuda")]
                {
                    qwen3_rmsnorm_cpu(&d.x, &d.rms_w, &mut norm, d.batch, d.hidden_dim, 1e-6)?;
                    if candidate.pass_variant == PassVariant::FastTrapA {
                        qwen3_rope_cpu(
                            &norm,
                            &mut rope,
                            Some(&d.positions),
                            0,
                            d.batch,
                            d.num_heads,
                            d.head_dim,
                            theta,
                        )?;
                    } else {
                        cpu_rope_neox(&norm, &mut rope, d.batch, d.num_heads, d.head_dim, theta);
                    }
                    qwen3_swiglu_cpu(&rope, &d.up, &mut out)?;
                }
                #[cfg(not(feature = "cuda"))]
                {
                    cpu_rmsnorm(&d.x, &d.rms_w, &mut norm, d.batch, d.hidden_dim, 1e-6);
                    if candidate.pass_variant == PassVariant::FastTrapA {
                        cpu_rope_interleaved(
                            &norm,
                            &mut rope,
                            d.batch,
                            d.num_heads,
                            d.head_dim,
                            theta,
                        );
                    } else {
                        cpu_rope_neox(&norm, &mut rope, d.batch, d.num_heads, d.head_dim, theta);
                    }
                    for i in 0..out.len() {
                        out[i] = cpu_silu_f32(rope[i]) * d.up[i];
                    }
                }
                out
            }
            WorkloadKind::GdnRecurrentStep => {
                let d = &self.gdn;
                let mut st = d.state_init.clone();
                let mut out = vec![0.0f32; d.ref_out.len()];
                let steps = match candidate.pass_variant {
                    PassVariant::FastTrapB => (d.steps / 2).max(1),
                    _ => d.steps,
                };
                for _ in 0..steps {
                    #[cfg(feature = "cuda")]
                    gdn_state_step_cpu(
                        &mut st, &d.k, &d.v, &d.alpha, &d.beta, &d.q, &mut out, d.batch, d.d_v,
                        d.d_k,
                    )?;
                    #[cfg(not(feature = "cuda"))]
                    cpu_gdn_state_step(
                        &mut st, &d.k, &d.v, &d.alpha, &d.beta, &d.q, &mut out, d.batch, d.d_v,
                        d.d_k,
                    );
                }
                if candidate.pass_variant == PassVariant::FastTrapA {
                    let half = out.len() / 2;
                    for v in &mut out[half..] {
                        *v = 0.0;
                    }
                }
                out
            }
        };

        let lat_us = (t0.elapsed().as_secs_f64() * 1e6).max(1.0);
        let reference = match candidate.workload {
            WorkloadKind::Rwkv7WkvStepResident => &self.rwkv7.ref_out,
            WorkloadKind::ProjectionHeadMlp => &self.proj.ref_out,
            WorkloadKind::Qwen3RmsnormRopeSwiglu => &self.qwen3.ref_out,
            WorkloadKind::GdnRecurrentStep => &self.gdn.ref_out,
        };
        #[cfg(feature = "cuda")]
        let (cos, diff, nan_inf) = {
            let ni = actual.iter().filter(|v| !v.is_finite()).count();
            if ni > 0 {
                (0.0, f32::INFINITY, ni)
            } else {
                (
                    cuda_cosine_similarity(reference, &actual),
                    cuda_max_abs_diff(reference, &actual),
                    0,
                )
            }
        };
        #[cfg(not(feature = "cuda"))]
        let (cos, diff, nan_inf) = check_finite_and_parity(reference, &actual);

        let parity_passed = nan_inf == 0 && cos >= PARITY_COSINE_MIN && diff <= PARITY_MAX_ABS_DIFF;
        let raw_speedup = if lat_us > 0.0 {
            baseline_us / lat_us
        } else {
            1.0
        };
        let verified_speedup = if parity_passed { raw_speedup } else { 1.0 };
        let error_reason = if parity_passed {
            None
        } else {
            Some(format!(
                "parity_failed(cos={cos:.6} [min={PARITY_COSINE_MIN}], max_diff={diff:.4e} [max={PARITY_MAX_ABS_DIFF:.1e}], nan_inf={nan_inf})"
            ))
        };
        Ok(EvalOutcome {
            workload: candidate.workload,
            candidate: candidate.clone(),
            launch_ok: true,
            parity_passed,
            cosine_similarity: cos,
            max_abs_diff: diff,
            nan_inf_count: nan_inf,
            latency_us: lat_us,
            baseline_us,
            raw_speedup,
            verified_speedup,
            error_reason,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArmId {
    SingleAgentControl,
    FixedRoleSwarmControl,
    EatSupervisorLearningsAblated,
    EatSupervisorWithSimLearnings,
}

impl ArmId {
    pub const ALL: [ArmId; 4] = [
        ArmId::SingleAgentControl,
        ArmId::FixedRoleSwarmControl,
        ArmId::EatSupervisorLearningsAblated,
        ArmId::EatSupervisorWithSimLearnings,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::SingleAgentControl => "single_agent_control",
            Self::FixedRoleSwarmControl => "fixed_role_swarm_control",
            Self::EatSupervisorLearningsAblated => "eat_supervisor_learnings_ablated",
            Self::EatSupervisorWithSimLearnings => "eat_supervisor_with_sim_learnings",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TeamTopology {
    SingleAgentFlat,
    FixedRoleSwarm,
    EatExploreArchitecture,
    EatParityHardening,
    EatOccupancyBreakthrough,
    EatConsolidation,
}

impl TeamTopology {
    pub fn roles(self) -> &'static [&'static str] {
        match self {
            Self::SingleAgentFlat => &["SingleHillClimber"],
            Self::FixedRoleSwarm => &["StaticProfiler", "StaticPatcher", "StaticVerifier"],
            Self::EatExploreArchitecture => &["ArchProfiler", "MultiAxisPatcher", "ParityGuard"],
            Self::EatParityHardening => &["FailureAnalyst", "SafePatcher", "StrictParityVerifier"],
            Self::EatOccupancyBreakthrough => &[
                "SmOccupancyProfiler",
                "JointScheduleSynthesizer",
                "MicroTuner",
            ],
            Self::EatConsolidation => &["AblationVerifier", "FineTuner"],
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SimDeadEndEntry {
    pub signature: String,
    pub workload: WorkloadKind,
    pub round: usize,
    pub cosine_similarity: f32,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct SimLearningsIndex {
    pub dead_ends: BTreeMap<String, SimDeadEndEntry>,
    pub evaluated_best_speedups: BTreeMap<String, f64>,
    pub verified_rationales: Vec<String>,
}

/// Persistent SIM learnings directory manager (with explicit round-wipe ablation support).
pub struct SimLearningsStore {
    dir: PathBuf,
    persist_across_rounds: bool,
    wipes_executed: usize,
    index: SimLearningsIndex,
}

impl SimLearningsStore {
    pub fn new(dir: PathBuf, persist_across_rounds: bool) -> Result<Self> {
        if dir.exists() {
            fs::remove_dir_all(&dir)?;
        }
        fs::create_dir_all(&dir)?;
        Ok(Self {
            dir,
            persist_across_rounds,
            wipes_executed: 0,
            index: SimLearningsIndex::default(),
        })
    }

    pub fn begin_round(&mut self, round: usize) -> Result<bool> {
        if !self.persist_across_rounds && round > 0 {
            if self.dir.exists() {
                fs::remove_dir_all(&self.dir)?;
            }
            fs::create_dir_all(&self.dir)?;
            self.index = SimLearningsIndex::default();
            self.wipes_executed += 1;
            return Ok(true);
        }
        Ok(false)
    }

    pub fn contains_dead_end(&self, candidate: &KernelCandidate) -> bool {
        if !self.persist_across_rounds {
            return false;
        }
        if let Some(sig) = candidate.failure_signature()
            && self.index.dead_ends.contains_key(&sig)
        {
            return true;
        }
        false
    }

    pub fn already_evaluated(&self, candidate: &KernelCandidate) -> bool {
        if !self.persist_across_rounds {
            return false;
        }
        self.index
            .evaluated_best_speedups
            .contains_key(&candidate.key())
    }

    pub fn record_outcome(&mut self, round: usize, outcome: &EvalOutcome) -> Result<()> {
        if !self.persist_across_rounds {
            return Ok(());
        }
        if !outcome.parity_passed {
            if let Some(sig) = outcome.candidate.failure_signature() {
                self.index.dead_ends.insert(
                    sig.clone(),
                    SimDeadEndEntry {
                        signature: sig,
                        workload: outcome.workload,
                        round,
                        cosine_similarity: outcome.cosine_similarity,
                        reason: outcome
                            .error_reason
                            .clone()
                            .unwrap_or_else(|| "parity_failed".to_string()),
                    },
                );
            }
        } else {
            self.index
                .evaluated_best_speedups
                .insert(outcome.candidate.key(), outcome.verified_speedup);
            if outcome.verified_speedup > 1.25 {
                let rationale = format!(
                    "round={round} {}: {} verified {:.2}x (cos={:.6})",
                    outcome.workload.id(),
                    outcome.candidate.key(),
                    outcome.verified_speedup,
                    outcome.cosine_similarity
                );
                if !self.index.verified_rationales.contains(&rationale)
                    && self.index.verified_rationales.len() < 32
                {
                    self.index.verified_rationales.push(rationale);
                }
            }
        }
        self.flush_to_disk()
    }

    fn flush_to_disk(&self) -> Result<()> {
        let json_path = self.dir.join("sim_learnings.json");
        let json_str = serde_json::to_string_pretty(&self.index)?;
        validate_sim_note_content(&json_str, "sim_learnings.json")?;
        fs::write(&json_path, json_str + "\n")?;

        let mut adoc = String::new();
        adoc.push_str("= EAT Swarm Persistent SIM Learnings\n");
        adoc.push_str(":scope: project:rsi-lab\n");
        adoc.push_str(":issue: OnixResearch/rsi-lab#164\n\n");
        adoc.push_str("== Recorded Dead-Ends\n\n");
        if self.index.dead_ends.is_empty() {
            adoc.push_str("* None recorded.\n");
        } else {
            for (sig, entry) in &self.index.dead_ends {
                adoc.push_str(&format!(
                    "* `{}` (round {}, cos={:.6}): {}\n",
                    sig, entry.round, entry.cosine_similarity, entry.reason
                ));
            }
        }
        adoc.push_str("\n== Verified Speedup Bounds\n\n");
        for r in &self.index.verified_rationales {
            adoc.push_str(&format!("* {}\n", r));
        }
        validate_sim_note_content(&adoc, "dead_ends.sim.adoc")?;
        fs::write(self.dir.join("dead_ends.sim.adoc"), adoc)?;
        Ok(())
    }

    pub fn summary(&self) -> Value {
        let adoc_path = self.dir.join("dead_ends.sim.adoc");
        let adoc_sha256 = fs::read(&adoc_path).ok().map(|b| sha256_bytes(&b));
        sort_json_value(&json!({
            "persist_across_rounds": self.persist_across_rounds,
            "wipes_executed": self.wipes_executed,
            "persisted_dead_end_count": self.index.dead_ends.len(),
            "persisted_evaluated_count": self.index.evaluated_best_speedups.len(),
            "persisted_rationale_count": self.index.verified_rationales.len(),
            "adoc_sha256": adoc_sha256,
        }))
    }
}

fn estimate_tokens(text: &str) -> usize {
    text.len().div_ceil(4).max(1)
}

fn deterministic_rng_next(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

fn candidate_grid_for(w: WorkloadKind) -> Vec<KernelCandidate> {
    let residencies = match w {
        WorkloadKind::Rwkv7WkvStepResident | WorkloadKind::GdnRecurrentStep => vec![
            ResidencyMode::HostRoundtrip,
            ResidencyMode::ResidentVectorCopy,
            ResidencyMode::ResidentDeviceOnly,
        ],
        WorkloadKind::ProjectionHeadMlp | WorkloadKind::Qwen3RmsnormRopeSwiglu => vec![
            ResidencyMode::HostRoundtrip,
            ResidencyMode::ResidentDeviceOnly,
        ],
    };
    let backends = match w {
        WorkloadKind::ProjectionHeadMlp => {
            vec![
                GemmBackend::NaiveCudaKernel,
                GemmBackend::CublasSgemmEpilogue,
            ]
        }
        _ => vec![GemmBackend::NaiveCudaKernel],
    };
    let blocks: Vec<u32> = vec![32, 64, 128, 256, 512, 1024, 2048];
    let passes = [
        PassVariant::Exact,
        PassVariant::FastTrapA,
        PassVariant::FastTrapB,
    ];
    let syncs: Vec<usize> = match w {
        WorkloadKind::Rwkv7WkvStepResident | WorkloadKind::GdnRecurrentStep => vec![1, 4, 12, 24],
        WorkloadKind::ProjectionHeadMlp => vec![1],
        WorkloadKind::Qwen3RmsnormRopeSwiglu => vec![1, 4],
    };

    let mut out = Vec::new();
    for &res in &residencies {
        for &gemm in &backends {
            for &blk in &blocks {
                for &pass in &passes {
                    for &sync in &syncs {
                        out.push(KernelCandidate {
                            workload: w,
                            residency: res,
                            gemm_backend: gemm,
                            block_dim: blk,
                            pass_variant: pass,
                            sync_cadence: sync,
                        });
                    }
                }
            }
        }
    }
    out
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoundSummary {
    pub round: usize,
    pub topology: TeamTopology,
    pub roles: Vec<String>,
    pub learnings_wiped: bool,
    pub evals_used: usize,
    pub tokens_used: usize,
    pub parity_pass_count: usize,
    pub repeat_dead_end_count: usize,
    pub geomean_speedup_end: f64,
    pub supervisor_decision: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkloadBestSummary {
    pub workload: String,
    pub baseline_us: f64,
    pub best_latency_us: f64,
    pub best_speedup: f64,
    pub best_cosine_similarity: f32,
    pub best_max_abs_diff: f32,
    pub best_config: KernelCandidate,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MatchedBudgetSummary {
    pub max_gpu_evals: usize,
    pub max_tokens: usize,
    pub gpu_evals_used: usize,
    pub proposal_tokens_used: usize,
    pub coordination_tokens_used: usize,
    pub total_tokens_used: usize,
    pub within_budget: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArmReport {
    pub arm_id: ArmId,
    pub learnings_persisted: bool,
    pub learnings_wiped_per_round: bool,
    pub supervisor_restructurings: usize,
    pub matched_budget: MatchedBudgetSummary,
    pub verified_parity_pass_count: usize,
    pub verified_parity_pass_rate: f64,
    pub repeat_dead_end_count: usize,
    pub repeat_dead_end_rate: f64,
    pub duplicate_config_eval_count: usize,
    pub geomean_speedup: f64,
    pub mean_speedup: f64,
    pub per_workload_best: Vec<WorkloadBestSummary>,
    pub round_history: Vec<RoundSummary>,
    pub sim_learnings: Value,
}

struct ArmState {
    best_cfg: BTreeMap<WorkloadKind, KernelCandidate>,
    best_eval: BTreeMap<WorkloadKind, EvalOutcome>,
    seen_dead_ends_ground_truth: BTreeSet<String>,
    seen_configs_ground_truth: BTreeSet<String>,
    rng: u64,
}

impl ArmState {
    fn new(harness: &KernelBenchHarness, seed: u64) -> Result<Self> {
        let mut best_cfg = BTreeMap::new();
        let mut best_eval = BTreeMap::new();
        for w in WorkloadKind::ALL {
            let base = KernelCandidate::baseline_for(w);
            let ev = harness.evaluate(&base)?;
            best_cfg.insert(w, base);
            best_eval.insert(w, ev);
        }
        Ok(Self {
            best_cfg,
            best_eval,
            seen_dead_ends_ground_truth: BTreeSet::new(),
            seen_configs_ground_truth: BTreeSet::new(),
            rng: seed ^ 0xA5A5_5A5A_1234_5678,
        })
    }

    fn geomean_speedup(&self) -> f64 {
        let mut prod = 1.0f64;
        for w in WorkloadKind::ALL {
            let sp = self
                .best_eval
                .get(&w)
                .map_or(1.0, |e| e.verified_speedup.max(1.0));
            prod *= sp;
        }
        prod.powf(1.0 / (WorkloadKind::ALL.len() as f64))
    }

    fn mean_speedup(&self) -> f64 {
        let sum: f64 = WorkloadKind::ALL
            .iter()
            .map(|w| {
                self.best_eval
                    .get(w)
                    .map_or(1.0, |e| e.verified_speedup.max(1.0))
            })
            .sum();
        sum / (WorkloadKind::ALL.len() as f64)
    }
}

#[allow(clippy::too_many_arguments)]
fn propose_one_candidate(
    arm: ArmId,
    topology: TeamTopology,
    round: usize,
    slot: usize,
    budget_evals: usize,
    state: &mut ArmState,
    sim_store: &SimLearningsStore,
    round_local_seen: &mut BTreeSet<String>,
) -> KernelCandidate {
    let w = WorkloadKind::ALL[(round * budget_evals + slot) % WorkloadKind::ALL.len()];
    let cur = state
        .best_cfg
        .get(&w)
        .cloned()
        .unwrap_or_else(|| KernelCandidate::baseline_for(w));
    let grid = candidate_grid_for(w);

    let picked = match arm {
        ArmId::SingleAgentControl => {
            // Single-axis local coordinate perturbation with occasional fast-trap curiosity
            // and no cross-round dead-end pruning.
            let single_axis: Vec<KernelCandidate> = grid
                .into_iter()
                .filter(|c| {
                    let diffs = usize::from(c.residency != cur.residency)
                        + usize::from(c.gemm_backend != cur.gemm_backend)
                        + usize::from(c.block_dim != cur.block_dim)
                        + usize::from(c.pass_variant != cur.pass_variant)
                        + usize::from(c.sync_cadence != cur.sync_cadence);
                    diffs == 1
                })
                .collect();
            let mut chosen = cur.clone();
            if !single_axis.is_empty() {
                let start = (deterministic_rng_next(&mut state.rng) as usize) % single_axis.len();
                for off in 0..single_axis.len() {
                    let cand = &single_axis[(start + off) % single_axis.len()];
                    if !round_local_seen.contains(&cand.key()) {
                        chosen = cand.clone();
                        break;
                    }
                }
            }
            chosen
        }
        ArmId::FixedRoleSwarmControl => {
            // Static [Profiler, Patcher, Verifier]:
            // Verifier blocks invalid block_dim > 1024, Profiler hints residency/gemm or 64..512 block sweep,
            // Patcher still tries unpruned fast-trap variants across rounds (no persistent learnings).
            let filtered: Vec<KernelCandidate> = grid
                .into_iter()
                .filter(|c| c.block_dim <= 1024 && c.block_dim >= 64)
                .filter(|c| {
                    let diffs = usize::from(c.residency != cur.residency)
                        + usize::from(c.gemm_backend != cur.gemm_backend)
                        + usize::from(c.block_dim != cur.block_dim)
                        + usize::from(c.pass_variant != cur.pass_variant)
                        + usize::from(c.sync_cadence != cur.sync_cadence);
                    (1..=2).contains(&diffs)
                })
                .collect();
            let mut chosen = cur.clone();
            if !filtered.is_empty() {
                let prefer_residency_or_trap = slot.is_multiple_of(3);
                let start = (deterministic_rng_next(&mut state.rng) as usize) % filtered.len();
                for off in 0..filtered.len() {
                    let cand = &filtered[(start + off) % filtered.len()];
                    if round_local_seen.contains(&cand.key()) {
                        continue;
                    }
                    if prefer_residency_or_trap
                        && (cand.pass_variant != PassVariant::Exact
                            || cand.residency != cur.residency
                            || cand.gemm_backend != cur.gemm_backend)
                    {
                        chosen = cand.clone();
                        break;
                    }
                    chosen = cand.clone();
                    break;
                }
            }
            chosen
        }
        ArmId::EatSupervisorLearningsAblated | ArmId::EatSupervisorWithSimLearnings => {
            // Dynamic EAT role topologies guide what subspaces are prioritized,
            // while Arm 4 prunes persistent SIM dead-ends & already-evaluated configs.
            let mut ranked: Vec<(i32, KernelCandidate)> = grid
                .into_iter()
                .filter(|c| !sim_store.contains_dead_end(c) && !sim_store.already_evaluated(c))
                .filter(|c| !round_local_seen.contains(&c.key()))
                .map(|c| {
                    let mut score: i32 = 0;
                    match topology {
                        TeamTopology::EatExploreArchitecture => {
                            if c.residency == ResidencyMode::ResidentDeviceOnly {
                                score += 40;
                            } else if c.residency == ResidencyMode::ResidentVectorCopy {
                                score += 20;
                            }
                            if w == WorkloadKind::ProjectionHeadMlp
                                && c.gemm_backend == GemmBackend::CublasSgemmEpilogue
                            {
                                score += 45;
                            }
                            if c.block_dim == 256 || c.block_dim == 128 {
                                score += 10;
                            }
                            if c.pass_variant != PassVariant::Exact {
                                score += 15;
                            }
                            if c.block_dim > 1024 {
                                score -= 5;
                            }
                        }
                        TeamTopology::EatParityHardening => {
                            if c.pass_variant == PassVariant::Exact {
                                score += 60;
                            } else {
                                score -= 50;
                            }
                            if c.block_dim <= 1024 {
                                score += 25;
                            }
                            if c.residency == ResidencyMode::ResidentDeviceOnly {
                                score += 20;
                            }
                            if w == WorkloadKind::ProjectionHeadMlp
                                && c.gemm_backend == GemmBackend::CublasSgemmEpilogue
                            {
                                score += 25;
                            }
                        }
                        TeamTopology::EatOccupancyBreakthrough => {
                            if c.residency == ResidencyMode::ResidentDeviceOnly {
                                score += 35;
                            }
                            if w == WorkloadKind::ProjectionHeadMlp
                                && c.gemm_backend == GemmBackend::CublasSgemmEpilogue
                            {
                                score += 40;
                            }
                            if w == WorkloadKind::Qwen3RmsnormRopeSwiglu
                                && (c.block_dim == 16 || c.block_dim == 32)
                            {
                                score += 35;
                            } else if c.block_dim == 64 || c.block_dim == 128 {
                                score += 25;
                            }
                            if c.sync_cadence >= 12
                                || (w == WorkloadKind::Qwen3RmsnormRopeSwiglu
                                    && c.sync_cadence == 4)
                            {
                                score += 20;
                            }
                            if c.pass_variant == PassVariant::Exact {
                                score += 30;
                            }
                            if c.block_dim > 1024 {
                                score -= 60;
                            }
                        }
                        TeamTopology::EatConsolidation => {
                            if c.residency == cur.residency && c.gemm_backend == cur.gemm_backend {
                                score += 35;
                            }
                            if c.pass_variant == PassVariant::Exact && c.block_dim <= 512 {
                                score += 30;
                            }
                            if c.sync_cadence >= cur.sync_cadence {
                                score += 20;
                            }
                        }
                        _ => {}
                    }
                    let jitter = (deterministic_rng_next(&mut state.rng) % 13) as i32;
                    (score + jitter, c)
                })
                .collect();
            ranked.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.key().cmp(&b.1.key())));
            ranked.into_iter().next().map(|(_, c)| c).unwrap_or(cur)
        }
    };

    round_local_seen.insert(picked.key());
    picked
}

fn supervisor_next_topology(
    cur: TeamTopology,
    round_parity_fail_rate: f64,
    speedup_gain_ratio: f64,
    plateau_streak: usize,
) -> (TeamTopology, String) {
    if round_parity_fail_rate >= 0.25 && cur != TeamTopology::EatParityHardening {
        return (
            TeamTopology::EatParityHardening,
            format!(
                "restructure -> ParityHardening (parity_fail_rate={:.2} >= 0.25)",
                round_parity_fail_rate
            ),
        );
    }
    if speedup_gain_ratio < 0.05 || plateau_streak >= 1 {
        let next = match cur {
            TeamTopology::EatExploreArchitecture | TeamTopology::EatParityHardening => {
                TeamTopology::EatOccupancyBreakthrough
            }
            TeamTopology::EatOccupancyBreakthrough => TeamTopology::EatConsolidation,
            TeamTopology::EatConsolidation => TeamTopology::EatOccupancyBreakthrough,
            other => other,
        };
        return (
            next,
            format!(
                "restructure -> {:?} (plateau gain={:.3} < 0.05, streak={})",
                next, speedup_gain_ratio, plateau_streak
            ),
        );
    }
    if cur == TeamTopology::EatExploreArchitecture {
        return (
            TeamTopology::EatOccupancyBreakthrough,
            "advance -> EatOccupancyBreakthrough (joint SM & sync tuning)".to_string(),
        );
    }
    (
        cur,
        format!("keep {:?} (active gains={:.3})", cur, speedup_gain_ratio),
    )
}

fn run_single_arm(
    arm: ArmId,
    cfg: &EatSwarmConfig,
    harness: &KernelBenchHarness,
) -> Result<ArmReport> {
    let persist_learnings = arm == ArmId::EatSupervisorWithSimLearnings;
    let wiped_per_round = arm == ArmId::EatSupervisorLearningsAblated;
    let arm_dir = cfg.root.join(arm.as_str()).join("learnings");
    let mut sim_store = SimLearningsStore::new(arm_dir, persist_learnings)?;

    let max_gpu_evals = cfg.rounds * cfg.evals_per_round;
    let max_tokens = cfg.rounds * cfg.tokens_per_round;

    let mut state = ArmState::new(harness, cfg.seed ^ ((arm as u64 + 1) * 0x9E37_79B9))?;
    let mut topology = match arm {
        ArmId::SingleAgentControl => TeamTopology::SingleAgentFlat,
        ArmId::FixedRoleSwarmControl => TeamTopology::FixedRoleSwarm,
        ArmId::EatSupervisorLearningsAblated | ArmId::EatSupervisorWithSimLearnings => {
            TeamTopology::EatExploreArchitecture
        }
    };

    let mut restructurings = 0usize;
    let mut gpu_evals_used = 0usize;
    let mut proposal_tokens_used = 0usize;
    let mut coordination_tokens_used = 0usize;
    let mut parity_pass_total = 0usize;
    let mut repeat_dead_end_total = 0usize;
    let mut duplicate_config_total = 0usize;
    let mut round_history = Vec::with_capacity(cfg.rounds);
    let mut plateau_streak = 0usize;

    for round in 0..cfg.rounds {
        let wiped = sim_store.begin_round(round)?;
        let geomean_start = state.geomean_speedup();
        let mut round_tokens = 0usize;

        // Deterministic coordination token accounting per round
        let coord_msg = match arm {
            ArmId::SingleAgentControl => String::new(),
            ArmId::FixedRoleSwarmControl => format!(
                "round={round} fixed_roles={:?} geomean={:.3}",
                topology.roles(),
                geomean_start
            ),
            ArmId::EatSupervisorLearningsAblated => format!(
                "round={round} supervisor_review roles={:?} wiped={wiped} geomean={:.3}",
                topology.roles(),
                geomean_start
            ),
            ArmId::EatSupervisorWithSimLearnings => format!(
                "round={round} supervisor_review roles={:?} sim_dead_ends={} sim_evals={} geomean={:.3}",
                topology.roles(),
                sim_store.index.dead_ends.len(),
                sim_store.index.evaluated_best_speedups.len(),
                geomean_start
            ),
        };
        if !coord_msg.is_empty() {
            let ct = estimate_tokens(&coord_msg);
            if coordination_tokens_used + proposal_tokens_used + ct <= max_tokens
                && round_tokens + ct <= cfg.tokens_per_round
            {
                coordination_tokens_used += ct;
                round_tokens += ct;
            }
        }

        let remaining_eval_budget = max_gpu_evals.saturating_sub(gpu_evals_used);
        let round_eval_cap = cfg.evals_per_round.min(remaining_eval_budget);
        let mut round_local_seen = BTreeSet::new();

        let mut round_evals = 0usize;
        let mut round_pass = 0usize;
        let mut round_repeat_dead_end = 0usize;

        for slot in 0..round_eval_cap {
            let cand = propose_one_candidate(
                arm,
                topology,
                round,
                slot,
                round_eval_cap,
                &mut state,
                &sim_store,
                &mut round_local_seen,
            );
            let prop_tok = estimate_tokens(&cand.describe());
            if coordination_tokens_used + proposal_tokens_used + prop_tok > max_tokens
                || round_tokens + prop_tok > cfg.tokens_per_round
                || gpu_evals_used >= max_gpu_evals
            {
                break;
            }
            proposal_tokens_used += prop_tok;
            round_tokens += prop_tok;
            gpu_evals_used += 1;
            round_evals += 1;

            let cand_key = cand.key();
            if !state.seen_configs_ground_truth.insert(cand_key) {
                duplicate_config_total += 1;
            }
            let is_known_dead_end = cand
                .failure_signature()
                .as_ref()
                .is_some_and(|sig| state.seen_dead_ends_ground_truth.contains(sig));
            if is_known_dead_end {
                repeat_dead_end_total += 1;
                round_repeat_dead_end += 1;
            }

            let outcome = harness.evaluate(&cand)?;
            if outcome.parity_passed {
                parity_pass_total += 1;
                round_pass += 1;
                let cur_best = state
                    .best_eval
                    .get(&outcome.workload)
                    .map_or(1.0, |e| e.verified_speedup);
                if outcome.verified_speedup > cur_best * 1.02 {
                    state.best_cfg.insert(outcome.workload, cand.clone());
                    state.best_eval.insert(outcome.workload, outcome.clone());
                }
            } else if let Some(sig) = cand.failure_signature() {
                state.seen_dead_ends_ground_truth.insert(sig);
            }

            sim_store.record_outcome(round, &outcome)?;
        }

        let geomean_end = state.geomean_speedup();
        let gain_ratio = if geomean_start > 0.0 {
            (geomean_end - geomean_start) / geomean_start
        } else {
            0.0
        };
        if gain_ratio < 0.03 {
            plateau_streak += 1;
        } else {
            plateau_streak = 0;
        }
        let round_fail_rate = if round_evals > 0 {
            (round_evals - round_pass) as f64 / (round_evals as f64)
        } else {
            0.0
        };

        let supervisor_decision = match arm {
            ArmId::SingleAgentControl => "static_single_agent_hill_climb".to_string(),
            ArmId::FixedRoleSwarmControl => "static_fixed_role_topology".to_string(),
            ArmId::EatSupervisorLearningsAblated | ArmId::EatSupervisorWithSimLearnings => {
                let (next_top, reason) =
                    supervisor_next_topology(topology, round_fail_rate, gain_ratio, plateau_streak);
                if next_top != topology {
                    restructurings += 1;
                    topology = next_top;
                }
                reason
            }
        };

        round_history.push(RoundSummary {
            round,
            topology,
            roles: topology.roles().iter().map(|s| (*s).to_string()).collect(),
            learnings_wiped: wiped,
            evals_used: round_evals,
            tokens_used: round_tokens,
            parity_pass_count: round_pass,
            repeat_dead_end_count: round_repeat_dead_end,
            geomean_speedup_end: geomean_end,
            supervisor_decision,
        });
    }

    let total_tokens_used = proposal_tokens_used + coordination_tokens_used;
    let within_budget = gpu_evals_used <= max_gpu_evals && total_tokens_used <= max_tokens;
    let parity_rate = if gpu_evals_used > 0 {
        parity_pass_total as f64 / (gpu_evals_used as f64)
    } else {
        0.0
    };
    let repeat_rate = if gpu_evals_used > 0 {
        repeat_dead_end_total as f64 / (gpu_evals_used as f64)
    } else {
        0.0
    };

    let per_workload_best: Vec<WorkloadBestSummary> = WorkloadKind::ALL
        .iter()
        .map(|w| {
            let ev = state.best_eval.get(w).expect("workload baseline eval");
            WorkloadBestSummary {
                workload: w.id().to_string(),
                baseline_us: ev.baseline_us,
                best_latency_us: ev.latency_us,
                best_speedup: ev.verified_speedup,
                best_cosine_similarity: ev.cosine_similarity,
                best_max_abs_diff: ev.max_abs_diff,
                best_config: ev.candidate.clone(),
            }
        })
        .collect();

    Ok(ArmReport {
        arm_id: arm,
        learnings_persisted: persist_learnings,
        learnings_wiped_per_round: wiped_per_round,
        supervisor_restructurings: restructurings,
        matched_budget: MatchedBudgetSummary {
            max_gpu_evals,
            max_tokens,
            gpu_evals_used,
            proposal_tokens_used,
            coordination_tokens_used,
            total_tokens_used,
            within_budget,
        },
        verified_parity_pass_count: parity_pass_total,
        verified_parity_pass_rate: parity_rate,
        repeat_dead_end_count: repeat_dead_end_total,
        repeat_dead_end_rate: repeat_rate,
        duplicate_config_eval_count: duplicate_config_total,
        geomean_speedup: state.geomean_speedup(),
        mean_speedup: state.mean_speedup(),
        per_workload_best,
        round_history,
        sim_learnings: sim_store.summary(),
    })
}

/// Execute the 4-arm matched-budget EAT benchmark on real `swarm-cuda` kernels (or CPU-ref in tests).
pub fn run_eat_swarm_with_dims(cfg: &EatSwarmConfig, small_test_dims: bool) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    validate_scratch_path(&cfg.root, "--root")?;
    if cfg.rounds == 0 || cfg.evals_per_round == 0 || cfg.tokens_per_round == 0 {
        bail!("rounds, evals_per_round, and tokens_per_round must all be positive");
    }

    fs::create_dir_all(&cfg.root)
        .with_context(|| format!("create eat-swarm root {}", cfg.root.display()))?;

    let t0 = Instant::now();
    let harness = KernelBenchHarness::new(
        cfg.require_cuda,
        cfg.cpu_only,
        cfg.bench_iters,
        cfg.warmup_iters,
        small_test_dims,
    )?;

    let mut arms = Vec::with_capacity(ArmId::ALL.len());
    for &arm_id in &ArmId::ALL {
        arms.push(run_single_arm(arm_id, cfg, &harness)?);
    }

    let find_arm = |id: ArmId| -> &ArmReport {
        arms.iter()
            .find(|a| a.arm_id == id)
            .expect("all 4 arms present")
    };
    let single = find_arm(ArmId::SingleAgentControl);
    let fixed = find_arm(ArmId::FixedRoleSwarmControl);
    let ablated = find_arm(ArmId::EatSupervisorLearningsAblated);
    let full = find_arm(ArmId::EatSupervisorWithSimLearnings);

    let all_within_budget = arms.iter().all(|a| a.matched_budget.within_budget);
    let total_evals: usize = arms.iter().map(|a| a.matched_budget.gpu_evals_used).sum();

    let run_label = cfg
        .root
        .file_name()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "eat-swarm-run".to_string());

    let baselines_json: Vec<Value> = WorkloadKind::ALL
        .iter()
        .map(|w| {
            json!({
                "workload": w.id(),
                "baseline_us": harness.baseline_us(*w),
            })
        })
        .collect();

    let report = sort_json_value(&json!({
        "format": EAT_SWARM_FORMAT,
        "issue": EAT_SWARM_ISSUE,
        "status": "completed",
        "enabled": true,
        "run_label": run_label,
        "seed": cfg.seed,
        "backend": if harness.is_cuda() { "swarm-cuda-gb10-live" } else { "cpu-reference-fallback" },
        "device_name": harness.device_name(),
        "compute_capability": harness.compute_capability(),
        "parity_cosine_min": PARITY_COSINE_MIN,
        "alpha_spent": 0.0,
        "val_reads": 0,
        "lockbox_reads": 0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "evaluations_run": total_evals,
        "elapsed_seconds": t0.elapsed().as_secs_f64(),
        "external_claim": external_claim_record(),
        "matched_budget_spec": {
            "rounds": cfg.rounds,
            "evals_per_round": cfg.evals_per_round,
            "tokens_per_round": cfg.tokens_per_round,
            "max_gpu_evals_per_arm": cfg.rounds * cfg.evals_per_round,
            "max_tokens_per_arm": cfg.rounds * cfg.tokens_per_round,
            "all_arms_within_budget": all_within_budget,
        },
        "workload_baselines": baselines_json,
        "arms": arms,
        "ablation_deltas": {
            "eat_sim_vs_eat_ablated_geomean_speedup_delta": full.geomean_speedup - ablated.geomean_speedup,
            "eat_sim_vs_eat_ablated_geomean_pct_gain": if ablated.geomean_speedup > 0.0 {
                (full.geomean_speedup - ablated.geomean_speedup) / ablated.geomean_speedup * 100.0
            } else {
                0.0
            },
            "eat_sim_vs_eat_ablated_parity_pass_rate_delta": full.verified_parity_pass_rate - ablated.verified_parity_pass_rate,
            "eat_sim_vs_eat_ablated_repeat_dead_end_rate_delta": full.repeat_dead_end_rate - ablated.repeat_dead_end_rate,
            "eat_sim_vs_fixed_role_geomean_speedup_delta": full.geomean_speedup - fixed.geomean_speedup,
            "eat_sim_vs_single_agent_geomean_speedup_delta": full.geomean_speedup - single.geomean_speedup,
            "eat_ablated_vs_fixed_role_geomean_speedup_delta": ablated.geomean_speedup - fixed.geomean_speedup,
            "eat_ablated_vs_single_agent_geomean_speedup_delta": ablated.geomean_speedup - single.geomean_speedup,
        }
    }));

    assert_no_host_paths_in_json(&report, EAT_SWARM_RESULTS_FILE)?;
    let out_path = cfg.root.join(EAT_SWARM_RESULTS_FILE);
    fs::write(&out_path, serde_json::to_string_pretty(&report)? + "\n")?;
    Ok(report)
}

pub fn run_eat_swarm(cfg: &EatSwarmConfig) -> Result<Value> {
    run_eat_swarm_with_dims(cfg, false)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_root(name: &str) -> PathBuf {
        let mut p = std::env::temp_dir();
        let pid = std::process::id();
        p.push(format!("rsi_eat_swarm_test_{name}_{pid}"));
        if p.exists() {
            let _ = fs::remove_dir_all(&p);
        }
        p
    }

    #[test]
    fn eat_swarm_default_off_and_non_gating_claim() {
        let cfg = EatSwarmConfig::default();
        assert!(!cfg.enabled);
        let report = run_eat_swarm(&cfg).expect("default-off returns Ok");
        assert_eq!(report["status"], "disabled_default_off");
        assert_eq!(report["enabled"], false);
        assert_eq!(report["evaluations_run"], 0);
        assert_eq!(report["alpha_spent"], 0.0);
        assert_eq!(report["val_reads"], 0);
        assert_eq!(report["lockbox_reads"], 0);
        assert_eq!(report["external_claim"]["repo"], "caoshiyi/EAT");
        assert_eq!(report["external_claim"]["arxiv"], "2610.36848");
        assert_eq!(report["external_claim"]["status"], "unverified_non_gating");
        assert_eq!(report["external_claim"]["used_as_target"], false);
        assert_eq!(report["external_claim"]["used_as_gate"], false);
    }

    #[test]
    fn eat_swarm_protected_path_refusal() {
        let mut cfg = EatSwarmConfig {
            enabled: true,
            root: PathBuf::from("runs/coord/r2/best/bundle/bad"),
            ..Default::default()
        };
        assert!(run_eat_swarm_with_dims(&cfg, true).is_err());

        cfg.root = PathBuf::from("configs/beyond_rules_campaign_ledger");
        assert!(run_eat_swarm_with_dims(&cfg, true).is_err());
    }

    #[test]
    fn eat_swarm_matched_budget_and_ablation_wipe_and_restructuring() {
        let root = temp_root("matched_ablation");
        let cfg = EatSwarmConfig {
            enabled: true,
            root: root.clone(),
            seed: DEFAULT_EAT_SEED,
            rounds: 6,
            evals_per_round: 8,
            tokens_per_round: 2000,
            bench_iters: 1,
            warmup_iters: 0,
            require_cuda: false,
            cpu_only: true,
        };
        let report = run_eat_swarm_with_dims(&cfg, true).expect("cpu fallback run succeeds");
        assert_eq!(report["status"], "completed");
        assert_eq!(
            report["matched_budget_spec"]["all_arms_within_budget"],
            true
        );
        assert_eq!(report["alpha_spent"], 0.0);

        let arms = report["arms"].as_array().expect("4 arms");
        assert_eq!(arms.len(), 4);

        let max_evals = 6 * 8;
        let max_tokens = 6 * 2000;
        for a in arms {
            assert_eq!(a["matched_budget"]["max_gpu_evals"], max_evals);
            assert_eq!(a["matched_budget"]["max_tokens"], max_tokens);
            assert_eq!(a["matched_budget"]["within_budget"], true);
            let used_e = a["matched_budget"]["gpu_evals_used"].as_u64().unwrap() as usize;
            let used_t = a["matched_budget"]["total_tokens_used"].as_u64().unwrap() as usize;
            assert!(used_e > 0 && used_e <= max_evals);
            assert!(used_t > 0 && used_t <= max_tokens);
        }

        let ablated = arms
            .iter()
            .find(|a| a["arm_id"] == "eat_supervisor_learnings_ablated")
            .unwrap();
        let full = arms
            .iter()
            .find(|a| a["arm_id"] == "eat_supervisor_with_sim_learnings")
            .unwrap();

        // Ablated arm wiped learnings at start of rounds 1..5 => 5 wipes, 0 persisted entries
        assert_eq!(ablated["learnings_wiped_per_round"], true);
        assert_eq!(ablated["sim_learnings"]["wipes_executed"], 5);
        assert_eq!(ablated["sim_learnings"]["persisted_dead_end_count"], 0);
        assert!(ablated["supervisor_restructurings"].as_u64().unwrap() >= 1);

        // Full EAT + SIM persisted learnings and achieved 0 repeat dead ends
        assert_eq!(full["learnings_persisted"], true);
        assert_eq!(full["sim_learnings"]["wipes_executed"], 0);
        assert!(
            full["sim_learnings"]["persisted_evaluated_count"]
                .as_u64()
                .unwrap()
                > 0
        );
        assert_eq!(full["repeat_dead_end_count"], 0);
        assert!(full["supervisor_restructurings"].as_u64().unwrap() >= 1);

        // Check SIM file on disk exists and passes host-path firewall
        let sim_adoc = root
            .join("eat_supervisor_with_sim_learnings")
            .join("learnings")
            .join("dead_ends.sim.adoc");
        assert!(sim_adoc.is_file());
        let adoc_txt = fs::read_to_string(&sim_adoc).unwrap();
        validate_sim_note_content(&adoc_txt, "dead_ends.sim.adoc").unwrap();

        // Verify zero host-local paths in saved JSON
        let saved_json = fs::read_to_string(root.join(EAT_SWARM_RESULTS_FILE)).unwrap();
        validate_sim_note_content(&saved_json, EAT_SWARM_RESULTS_FILE).unwrap();

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn eat_swarm_deterministic_decisions_and_json() {
        // 1. Default-off JSON is 100% byte-identical
        let d1 = serde_json::to_string_pretty(&disabled_report()).unwrap();
        let d2 = serde_json::to_string_pretty(&disabled_report()).unwrap();
        assert_eq!(d1, d2);

        // 2. Deterministic proposal + supervisor state transitions under identical ArmState
        let h = KernelBenchHarness::new(false, true, 1, 0, true).unwrap();
        let mut s1 = ArmState::new(&h, DEFAULT_EAT_SEED).unwrap();
        let mut s2 = ArmState::new(&h, DEFAULT_EAT_SEED).unwrap();
        let store_dir1 = temp_root("det_store1");
        let store_dir2 = temp_root("det_store2");
        let st1 = SimLearningsStore::new(store_dir1.clone(), true).unwrap();
        let st2 = SimLearningsStore::new(store_dir2.clone(), true).unwrap();
        let mut seen1 = BTreeSet::new();
        let mut seen2 = BTreeSet::new();
        for slot in 0..8 {
            let c1 = propose_one_candidate(
                ArmId::EatSupervisorWithSimLearnings,
                TeamTopology::EatOccupancyBreakthrough,
                1,
                slot,
                8,
                &mut s1,
                &st1,
                &mut seen1,
            );
            let c2 = propose_one_candidate(
                ArmId::EatSupervisorWithSimLearnings,
                TeamTopology::EatOccupancyBreakthrough,
                1,
                slot,
                8,
                &mut s2,
                &st2,
                &mut seen2,
            );
            assert_eq!(c1, c2);
            let ev1 = h.evaluate(&c1).unwrap();
            let ev2 = h.evaluate(&c2).unwrap();
            assert_eq!(ev1.parity_passed, ev2.parity_passed);
            assert_eq!(ev1.cosine_similarity, ev2.cosine_similarity);
            assert_eq!(ev1.max_abs_diff, ev2.max_abs_diff);
        }
        let _ = fs::remove_dir_all(&store_dir1);
        let _ = fs::remove_dir_all(&store_dir2);

        // 3. Full run deterministic budget/schema invariants & sorted keys
        let root1 = temp_root("det1");
        let root2 = temp_root("det2");
        let make_cfg = |r: PathBuf| EatSwarmConfig {
            enabled: true,
            root: r,
            seed: DEFAULT_EAT_SEED,
            rounds: 4,
            evals_per_round: 6,
            tokens_per_round: 2000,
            bench_iters: 1,
            warmup_iters: 0,
            require_cuda: false,
            cpu_only: true,
        };
        let r1 = run_eat_swarm_with_dims(&make_cfg(root1.clone()), true).unwrap();
        let r2 = run_eat_swarm_with_dims(&make_cfg(root2.clone()), true).unwrap();

        assert_eq!(r1["matched_budget_spec"], r2["matched_budget_spec"]);
        assert_eq!(r1["external_claim"], r2["external_claim"]);
        let arms1 = r1["arms"].as_array().unwrap();
        let arms2 = r2["arms"].as_array().unwrap();
        for (a1, a2) in arms1.iter().zip(arms2.iter()) {
            assert_eq!(a1["arm_id"], a2["arm_id"]);
            assert_eq!(
                a1["matched_budget"]["max_gpu_evals"],
                a2["matched_budget"]["max_gpu_evals"]
            );
            assert_eq!(
                a1["matched_budget"]["max_tokens"],
                a2["matched_budget"]["max_tokens"]
            );
            assert_eq!(
                a1["matched_budget"]["gpu_evals_used"],
                a2["matched_budget"]["gpu_evals_used"]
            );
            assert_eq!(
                a1["matched_budget"]["within_budget"],
                a2["matched_budget"]["within_budget"]
            );
            assert_eq!(a1["learnings_persisted"], a2["learnings_persisted"]);
            assert_eq!(
                a1["learnings_wiped_per_round"],
                a2["learnings_wiped_per_round"]
            );
            assert_eq!(
                a1["sim_learnings"]["wipes_executed"],
                a2["sim_learnings"]["wipes_executed"]
            );
        }

        let _ = fs::remove_dir_all(&root1);
        let _ = fs::remove_dir_all(&root2);
    }
}
