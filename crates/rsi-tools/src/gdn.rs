//! Pure-Rust clean-room Gated DeltaNet (GDN) recurrent state working-memory
//! and multi-agent packed-read verification.
//!
//! Recurrence relation:
//! ```text
//! S_t = alpha_t * S_{t-1} * (I - beta_t * k_t k_t^T) + beta_t * v_t k_t^T
//! ```
//! where `S` is of shape `[d_v, d_k]`, `k` is key in `R^{d_k}`, `v` is value in `R^{d_v}`,
//! `alpha` is decay gate, and `beta` is write/update gate.
//!
//! Read operation:
//! ```text
//! y = S * q
//! ```
//! where `q` is query in `R^{d_k}` and `y` is readout in `R^{d_v}`.

use crate::ablation::t95_summary;
use crate::qp::orthonormal_basis;
use anyhow::{Result, bail};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;

pub const GDN_SCHEMA: &str = "rsi-lab.gdn_working_memory.v1";

/// Recurrent state matrix for Gated DeltaNet.
///
/// Matrix `S` is stored in row-major order with shape `[d_v, d_k]`
/// (i.e. `d_v` rows and `d_k` columns).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GdnState {
    pub d_k: usize,
    pub d_v: usize,
    pub s: Vec<f64>,
}

impl GdnState {
    /// Create a zero-initialized state with shape `[d_v, d_k]`.
    pub fn new(d_k: usize, d_v: usize) -> Self {
        Self {
            d_k,
            d_v,
            s: vec![0.0; d_k * d_v],
        }
    }

    /// Alias for zero-initialized state.
    pub fn zeros(d_k: usize, d_v: usize) -> Self {
        Self::new(d_k, d_v)
    }

    /// Create state from an existing row-major buffer.
    pub fn from_matrix(d_k: usize, d_v: usize, s: Vec<f64>) -> Result<Self> {
        if s.len() != d_k * d_v {
            bail!(
                "matrix buffer length {} does not match d_k * d_v = {}",
                s.len(),
                d_k * d_v
            );
        }
        for (idx, &val) in s.iter().enumerate() {
            if !val.is_finite() {
                bail!("matrix element at index {} is not finite: {}", idx, val);
            }
        }
        Ok(Self { d_k, d_v, s })
    }

    /// Matrix slice view.
    pub fn s(&self) -> &[f64] {
        &self.s
    }

    /// Mutable matrix slice view.
    pub fn s_mut(&mut self) -> &mut [f64] {
        &mut self.s
    }

    /// Frobenius norm of the state matrix: `sqrt(sum(S_{ij}^2))`.
    pub fn frobenius_norm(&self) -> f64 {
        self.s.iter().map(|&x| x * x).sum::<f64>().sqrt()
    }

    /// One step of Gated DeltaNet state update:
    /// `S_t = alpha * S_{t-1} * (I - beta * k k^T) + beta * v k^T`
    ///
    /// Exploits associativity: `S_{t-1} * (I - beta * k k^T) = S_{t-1} - beta * (S_{t-1} * k) k^T`.
    /// Let `u = S_{t-1} * k`.
    /// Then `S_t = alpha * S_{t-1} + beta * (v - alpha * u) k^T`.
    pub fn step(&mut self, k: &[f64], v: &[f64], alpha: f64, beta: f64) -> Result<()> {
        if k.len() != self.d_k {
            bail!(
                "k dimension mismatch: expected {}, got {}",
                self.d_k,
                k.len()
            );
        }
        if v.len() != self.d_v {
            bail!(
                "v dimension mismatch: expected {}, got {}",
                self.d_v,
                v.len()
            );
        }
        if !alpha.is_finite() || !beta.is_finite() {
            bail!("alpha ({alpha}) and beta ({beta}) must be finite floating-point values");
        }
        for (i, &ki) in k.iter().enumerate() {
            if !ki.is_finite() {
                bail!("k[{i}] is not finite: {ki}");
            }
        }
        for (i, &vi) in v.iter().enumerate() {
            if !vi.is_finite() {
                bail!("v[{i}] is not finite: {vi}");
            }
        }

        // Compute u = S_{t-1} * k of shape [d_v]
        let mut u = vec![0.0; self.d_v];
        for (i, ui) in u.iter_mut().enumerate() {
            let row = &self.s[i * self.d_k..(i + 1) * self.d_k];
            let mut sum = 0.0;
            for (&s_ij, &k_j) in row.iter().zip(k.iter()) {
                sum += s_ij * k_j;
            }
            *ui = sum;
        }

        // S_t[i, j] = alpha * S_{t-1}[i, j] + beta * (v[i] - alpha * u[i]) * k[j]
        for i in 0..self.d_v {
            let delta_i = beta * (v[i] - alpha * u[i]);
            let row_offset = i * self.d_k;
            let row = &mut self.s[row_offset..row_offset + self.d_k];
            for (s_ij, &k_j) in row.iter_mut().zip(k.iter()) {
                *s_ij = alpha * *s_ij + delta_i * k_j;
            }
        }

        Ok(())
    }

    /// Read from memory state: `y = S * q`.
    pub fn read(&self, q: &[f64]) -> Result<Vec<f64>> {
        if q.len() != self.d_k {
            bail!(
                "q dimension mismatch: expected {}, got {}",
                self.d_k,
                q.len()
            );
        }
        for (i, &qi) in q.iter().enumerate() {
            if !qi.is_finite() {
                bail!("q[{i}] is not finite: {qi}");
            }
        }

        let mut y = vec![0.0; self.d_v];
        for (i, yi) in y.iter_mut().enumerate() {
            let row = &self.s[i * self.d_k..(i + 1) * self.d_k];
            let mut sum = 0.0;
            for (&s_ij, &q_j) in row.iter().zip(q.iter()) {
                sum += s_ij * q_j;
            }
            *yi = sum;
        }
        Ok(y)
    }

    /// Parallel packed read across multiple agent states with strict bitwise parity verification
    /// against sequential execution.
    pub fn batch_read(states: &[GdnState], queries: &[Vec<f64>]) -> Result<Vec<Vec<f64>>> {
        if states.len() != queries.len() {
            bail!(
                "batch size mismatch: {} states vs {} queries",
                states.len(),
                queries.len()
            );
        }
        for (idx, (st, q)) in states.iter().zip(queries.iter()).enumerate() {
            if q.len() != st.d_k {
                bail!(
                    "agent {idx}: query length {} != state d_k {}",
                    q.len(),
                    st.d_k
                );
            }
        }

        // Rayon-parallel packed read across agents
        let par_results: Result<Vec<Vec<f64>>> = states
            .par_iter()
            .zip(queries.par_iter())
            .map(|(st, q)| st.read(q))
            .collect();
        let par = par_results?;

        // Bitwise parity verification against sequential reads
        for (idx, (st, q)) in states.iter().zip(queries.iter()).enumerate() {
            let seq = st.read(q)?;
            let p_row = &par[idx];
            if seq.len() != p_row.len() {
                bail!(
                    "agent {idx}: output length mismatch: seq {} != par {}",
                    seq.len(),
                    p_row.len()
                );
            }
            for (col, (&s_val, &p_val)) in seq.iter().zip(p_row.iter()).enumerate() {
                if s_val.to_bits() != p_val.to_bits() {
                    bail!(
                        "agent {idx} at dim {col}: bitwise parity failed: seq {s_val} ({:#018x}) != par {p_val} ({:#018x})",
                        s_val.to_bits(),
                        p_val.to_bits()
                    );
                }
            }
        }

        Ok(par)
    }

    /// Convenience helper to execute a step from input and optionally read.
    pub fn step_input(&mut self, input: &GdnStepInput) -> Result<Vec<f64>> {
        self.step(&input.k, &input.v, input.alpha, input.beta)?;
        self.read(&input.q)
    }
}

/// Typed input payload for a single GDN step.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GdnStepInput {
    pub k: Vec<f64>,
    pub v: Vec<f64>,
    pub q: Vec<f64>,
    pub alpha: f64,
    pub beta: f64,
}

impl GdnStepInput {
    pub fn new(k: Vec<f64>, v: Vec<f64>, q: Vec<f64>, alpha: f64, beta: f64) -> Self {
        Self {
            k,
            v,
            q,
            alpha,
            beta,
        }
    }
}

/// Configuration parameters for working-memory capacity probes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GdnProbeConfig {
    pub num_registers: usize,
    pub horizons: Vec<usize>,
    pub decays: Vec<f64>,
    pub betas: Vec<f64>,
    pub d_k: usize,
    pub d_v: usize,
    pub overwrite_ratio: f64,
    pub tolerance: f64,
    pub min_overwrite_fidelity_gain: f64,
    pub seeds: Vec<u64>,
}

impl Default for GdnProbeConfig {
    fn default() -> Self {
        Self {
            num_registers: 8,
            horizons: vec![0, 8, 32],
            decays: vec![1.0, 0.99],
            betas: vec![1.0, 0.8],
            d_k: 16,
            d_v: 16,
            overwrite_ratio: 0.5,
            tolerance: 1e-3,
            min_overwrite_fidelity_gain: 0.35,
            seeds: vec![42],
        }
    }
}

/// Metrics recorded for an individual probe trial.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GdnTrialReport {
    pub seed: u64,
    pub horizon: usize,
    pub alpha: f64,
    pub beta: f64,
    pub gdn_read_accuracy: f64,
    pub gdn_read_cosine: f64,
    pub gdn_overwrite_fidelity: f64,
    pub gdn_crosstalk_error: f64,
    pub gdn_frobenius_norm: f64,
    pub baseline_read_accuracy: f64,
    pub baseline_read_cosine: f64,
    pub baseline_overwrite_fidelity: f64,
    pub baseline_crosstalk_error: f64,
    pub baseline_frobenius_norm: f64,
    pub overwrite_fidelity_gain: f64,
}

/// Aggregated summary report of working-memory capacity probe.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GdnProbeReport {
    pub schema: String,
    pub protocol: GdnProbeConfig,
    pub num_trials: usize,
    pub read_accuracy: f64,
    pub read_cosine: f64,
    pub overwrite_fidelity: f64,
    pub crosstalk_error: f64,
    pub frobenius_norm: f64,
    pub overwrite_fidelity_gain: f64,
    pub crosstalk_reduction: f64,
    pub advance: bool,
    pub receipt_sha256: String,
    pub trials: Vec<GdnTrialReport>,
}

impl GdnProbeReport {
    pub fn read_accuracy(&self) -> f64 {
        self.read_accuracy
    }

    pub fn readback_accuracy(&self) -> f64 {
        self.read_accuracy
    }

    pub fn overwrite_fidelity(&self) -> f64 {
        self.overwrite_fidelity
    }

    pub fn crosstalk_error(&self) -> f64 {
        self.crosstalk_error
    }

    pub fn frobenius_norm(&self) -> f64 {
        self.frobenius_norm
    }

    pub fn receipt_sha256(&self) -> &str {
        &self.receipt_sha256
    }

    pub fn advance(&self) -> bool {
        self.advance
    }
}

// ----------------------------------------------------------------------------
// Deterministic PRNG for probe generation (SHA-256 stream)
// ----------------------------------------------------------------------------
struct DetRng {
    seed_key: Vec<u8>,
    counter: u64,
}

impl DetRng {
    fn new(tag: &str, seed: u64) -> Self {
        let mut key = Vec::with_capacity(tag.len() + 8);
        key.extend_from_slice(tag.as_bytes());
        key.extend_from_slice(&seed.to_le_bytes());
        Self {
            seed_key: key,
            counter: 0,
        }
    }

    fn next_u64(&mut self) -> u64 {
        let mut h = Sha256::new();
        h.update(&self.seed_key);
        h.update(self.counter.to_le_bytes());
        self.counter += 1;
        let out = h.finalize();
        u64::from_le_bytes(out[0..8].try_into().unwrap())
    }

    fn next_f64_open(&mut self) -> f64 {
        let u = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
        u.clamp(1e-15, 1.0 - 1e-15)
    }

    fn next_gauss(&mut self) -> f64 {
        let u1 = self.next_f64_open();
        let u2 = self.next_f64_open();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    fn next_unit_vector(&mut self, dim: usize) -> Vec<f64> {
        let mut v = Vec::with_capacity(dim);
        for _ in 0..dim {
            v.push(self.next_gauss());
        }
        let norm: f64 = v.iter().map(|&x| x * x).sum::<f64>().sqrt();
        if norm > 1e-12 {
            for x in &mut v {
                *x /= norm;
            }
        }
        v
    }
}

/// Baseline uncontrolled decay step: `S_t = alpha * S_{t-1} + beta * v k^T`.
fn uncontrolled_decay_step(
    s: &mut [f64],
    d_k: usize,
    _d_v: usize,
    k: &[f64],
    v: &[f64],
    alpha: f64,
    beta: f64,
) {
    for (i, &vi) in v.iter().enumerate() {
        let vi_beta = beta * vi;
        let offset = i * d_k;
        let row = &mut s[offset..offset + d_k];
        for (s_ij, &k_j) in row.iter_mut().zip(k.iter()) {
            *s_ij = alpha * *s_ij + vi_beta * k_j;
        }
    }
}

/// Dot product of two float64 slices.
fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

/// L2 norm of a float64 slice.
fn norm(a: &[f64]) -> f64 {
    dot(a, a).sqrt()
}

/// Run a single probe trial for GDN or uncontrolled decay baseline.
struct TrialResult {
    read_accuracy: f64,
    read_cosine: f64,
    overwrite_fidelity: f64,
    crosstalk_error: f64,
    frobenius_norm: f64,
}

struct ScenarioContext<'a> {
    address_basis: &'a [Vec<f64>],
    v1_dict: &'a [Vec<f64>],
    v2_dict: &'a [Vec<f64>],
    overwritten_set: &'a BTreeSet<usize>,
}

fn evaluate_arm_trial(
    is_gdn: bool,
    cfg: &GdnProbeConfig,
    horizon: usize,
    alpha: f64,
    beta: f64,
    ctx: &ScenarioContext<'_>,
) -> Result<TrialResult> {
    let r_count = cfg.num_registers;
    let d_k = cfg.d_k;
    let d_v = cfg.d_v;

    let zero_k = vec![0.0; d_k];
    let zero_v = vec![0.0; d_v];

    let mut gdn_state = GdnState::new(d_k, d_v);
    let mut baseline_s = vec![0.0; d_k * d_v];

    // Phase 1: Sequential initial WRITEs
    for r in 0..r_count {
        if is_gdn {
            gdn_state.step(&ctx.address_basis[r], &ctx.v1_dict[r], 1.0, beta)?;
        } else {
            uncontrolled_decay_step(
                &mut baseline_s,
                d_k,
                d_v,
                &ctx.address_basis[r],
                &ctx.v1_dict[r],
                1.0,
                beta,
            );
        }
    }

    // Phase 2: Distractor delay horizon
    for _ in 0..horizon {
        if is_gdn {
            gdn_state.step(&zero_k, &zero_v, alpha, 0.0)?;
        } else {
            uncontrolled_decay_step(&mut baseline_s, d_k, d_v, &zero_k, &zero_v, alpha, 0.0);
        }
    }

    // Phase 3: OVERWRITE selected registers
    for &r in ctx.overwritten_set {
        if is_gdn {
            gdn_state.step(&ctx.address_basis[r], &ctx.v2_dict[r], 1.0, beta)?;
        } else {
            uncontrolled_decay_step(
                &mut baseline_s,
                d_k,
                d_v,
                &ctx.address_basis[r],
                &ctx.v2_dict[r],
                1.0,
                beta,
            );
        }
    }

    // Phase 4: Distractor delay horizon
    for _ in 0..horizon {
        if is_gdn {
            gdn_state.step(&zero_k, &zero_v, alpha, 0.0)?;
        } else {
            uncontrolled_decay_step(&mut baseline_s, d_k, d_v, &zero_k, &zero_v, alpha, 0.0);
        }
    }

    // Phase 5: READ all registers
    let readouts: Vec<Vec<f64>> = if is_gdn {
        // Also verify batch_read bitwise consistency
        let states = vec![gdn_state.clone(); r_count];
        let queries: Vec<Vec<f64>> = (0..r_count).map(|r| ctx.address_basis[r].clone()).collect();
        GdnState::batch_read(&states, &queries)?
    } else {
        (0..r_count)
            .map(|r| {
                let q = &ctx.address_basis[r];
                let mut y = vec![0.0; d_v];
                for (i, yi) in y.iter_mut().enumerate() {
                    let row = &baseline_s[i * d_k..(i + 1) * d_k];
                    *yi = dot(row, q);
                }
                y
            })
            .collect()
    };

    let decay_overwritten = alpha.powi(horizon as i32);
    let decay_non_overwritten = alpha.powi((2 * horizon) as i32);

    let mut readback_hits = 0;
    let mut cosines = Vec::with_capacity(r_count);
    let mut overwrite_fidelities = Vec::with_capacity(ctx.overwritten_set.len());
    let mut crosstalk_errors = Vec::with_capacity(r_count);

    for (r, readout) in readouts.iter().enumerate() {
        let is_overwritten = ctx.overwritten_set.contains(&r);
        let target: Vec<f64> = if is_overwritten {
            ctx.v2_dict[r]
                .iter()
                .map(|&x| x * decay_overwritten)
                .collect()
        } else {
            ctx.v1_dict[r]
                .iter()
                .map(|&x| x * decay_non_overwritten)
                .collect()
        };

        let t_norm = norm(&target);
        let ro_norm = norm(readout);

        let cos_sim = if t_norm > 1e-9 && ro_norm > 1e-9 {
            dot(readout, &target) / (t_norm * ro_norm)
        } else if t_norm <= 1e-9 && ro_norm <= 1e-9 {
            1.0
        } else {
            0.0
        };
        cosines.push(cos_sim);

        let diff_norm = readout
            .iter()
            .zip(target.iter())
            .map(|(&x, &y)| (x - y) * (x - y))
            .sum::<f64>()
            .sqrt();
        let rel_err = diff_norm / (t_norm + 1e-9);

        if rel_err < cfg.tolerance || cos_sim >= 0.999 {
            readback_hits += 1;
        }

        if is_overwritten {
            let fid = (1.0 - rel_err).max(0.0);
            overwrite_fidelities.push(fid);
        }

        // Crosstalk error: leakage onto other register target vectors
        let mut leakage = 0.0;
        let mut other_count = 0;
        for other_r in 0..r_count {
            if other_r == r {
                continue;
            }
            let other_v = if ctx.overwritten_set.contains(&other_r) {
                &ctx.v2_dict[other_r]
            } else {
                &ctx.v1_dict[other_r]
            };
            leakage += dot(readout, other_v).abs();
            other_count += 1;
        }
        let avg_crosstalk = if other_count > 0 {
            leakage / (other_count as f64)
        } else {
            0.0
        };
        crosstalk_errors.push(avg_crosstalk);
    }

    let f_norm = if is_gdn {
        gdn_state.frobenius_norm()
    } else {
        baseline_s.iter().map(|&x| x * x).sum::<f64>().sqrt()
    };

    let mean_cos = cosines.iter().sum::<f64>() / (cosines.len() as f64);
    let mean_fid = if !overwrite_fidelities.is_empty() {
        overwrite_fidelities.iter().sum::<f64>() / (overwrite_fidelities.len() as f64)
    } else {
        1.0
    };
    let mean_cross = crosstalk_errors.iter().sum::<f64>() / (crosstalk_errors.len() as f64);

    Ok(TrialResult {
        read_accuracy: (readback_hits as f64) / (r_count as f64),
        read_cosine: mean_cos,
        overwrite_fidelity: mean_fid,
        crosstalk_error: mean_cross,
        frobenius_norm: f_norm,
    })
}

/// Execute working-memory probe evaluation testing sequential WRITE, OVERWRITE,
/// distractor decay, and READ accuracy against uncontrolled decay baseline.
pub fn run_working_memory_probe(cfg: &GdnProbeConfig) -> Result<GdnProbeReport> {
    if cfg.num_registers == 0 {
        bail!("num_registers must be greater than zero");
    }
    if cfg.d_k < cfg.num_registers {
        bail!(
            "d_k ({}) must be >= num_registers ({}) for orthonormal address projections",
            cfg.d_k,
            cfg.num_registers
        );
    }
    if cfg.d_v == 0 {
        bail!("d_v must be greater than zero");
    }
    if cfg.seeds.is_empty() {
        bail!("seeds list must not be empty");
    }
    if cfg.horizons.is_empty() {
        bail!("horizons list must not be empty");
    }
    if cfg.decays.is_empty() {
        bail!("decays list must not be empty");
    }
    if cfg.betas.is_empty() {
        bail!("betas list must not be empty");
    }

    let mut trials = Vec::new();

    let mut gdn_accuracies = Vec::new();
    let mut gdn_cosines = Vec::new();
    let mut gdn_fidelities = Vec::new();
    let mut gdn_crosstalks = Vec::new();
    let mut gdn_fnorms = Vec::new();

    let mut base_accuracies = Vec::new();
    let mut base_fidelities = Vec::new();
    let mut base_crosstalks = Vec::new();

    let mut paired_fidelity_gains = Vec::new();
    let mut paired_crosstalk_reductions = Vec::new();
    let mut paired_accuracy_gains = Vec::new();

    for &seed in &cfg.seeds {
        let mut rng = DetRng::new("gdn_working_memory_probe", seed);

        // Generate dense Gaussian rows and extract orthonormal basis [num_registers, d_k]
        let mut raw_rows = Vec::with_capacity(cfg.num_registers);
        for _ in 0..cfg.num_registers {
            let mut row = Vec::with_capacity(cfg.d_k);
            for _ in 0..cfg.d_k {
                row.push(rng.next_gauss());
            }
            raw_rows.push(row);
        }

        let mut basis = orthonormal_basis(&raw_rows, 1e-12, cfg.num_registers);
        if basis.len() < cfg.num_registers {
            for i in 0..cfg.d_k {
                if basis.len() >= cfg.num_registers {
                    break;
                }
                let mut e = vec![0.0; cfg.d_k];
                e[i] = 1.0;
                let mut aug = basis.clone();
                aug.push(e);
                basis = orthonormal_basis(&aug, 1e-12, cfg.num_registers);
            }
        }
        if basis.len() < cfg.num_registers {
            bail!("failed to construct full rank orthonormal address basis");
        }

        // Generate v1 for all registers
        let mut v1_dict = Vec::with_capacity(cfg.num_registers);
        for _ in 0..cfg.num_registers {
            v1_dict.push(rng.next_unit_vector(cfg.d_v));
        }

        // Select overwritten registers
        let num_overwrite = ((cfg.num_registers as f64) * cfg.overwrite_ratio)
            .round()
            .max(1.0) as usize;
        let mut perm: Vec<usize> = (0..cfg.num_registers).collect();
        for i in (1..cfg.num_registers).rev() {
            let j = (rng.next_u64() % (i as u64 + 1)) as usize;
            perm.swap(i, j);
        }
        let overwritten_set: BTreeSet<usize> = perm.into_iter().take(num_overwrite).collect();

        // Generate v2 for all registers
        let mut v2_dict = Vec::with_capacity(cfg.num_registers);
        for r in 0..cfg.num_registers {
            if overwritten_set.contains(&r) {
                v2_dict.push(rng.next_unit_vector(cfg.d_v));
            } else {
                v2_dict.push(vec![0.0; cfg.d_v]);
            }
        }

        let ctx = ScenarioContext {
            address_basis: &basis,
            v1_dict: &v1_dict,
            v2_dict: &v2_dict,
            overwritten_set: &overwritten_set,
        };

        for &horizon in &cfg.horizons {
            for &alpha in &cfg.decays {
                for &beta in &cfg.betas {
                    let gdn_res = evaluate_arm_trial(true, cfg, horizon, alpha, beta, &ctx)?;
                    let base_res = evaluate_arm_trial(false, cfg, horizon, alpha, beta, &ctx)?;

                    let fid_gain = gdn_res.overwrite_fidelity - base_res.overwrite_fidelity;
                    let cross_reduction = base_res.crosstalk_error - gdn_res.crosstalk_error;
                    let acc_gain = gdn_res.read_accuracy - base_res.read_accuracy;

                    gdn_accuracies.push(gdn_res.read_accuracy);
                    gdn_cosines.push(gdn_res.read_cosine);
                    gdn_fidelities.push(gdn_res.overwrite_fidelity);
                    gdn_crosstalks.push(gdn_res.crosstalk_error);
                    gdn_fnorms.push(gdn_res.frobenius_norm);

                    base_accuracies.push(base_res.read_accuracy);
                    base_fidelities.push(base_res.overwrite_fidelity);
                    base_crosstalks.push(base_res.crosstalk_error);

                    paired_fidelity_gains.push(fid_gain);
                    paired_crosstalk_reductions.push(cross_reduction);
                    paired_accuracy_gains.push(acc_gain);

                    trials.push(GdnTrialReport {
                        seed,
                        horizon,
                        alpha,
                        beta,
                        gdn_read_accuracy: gdn_res.read_accuracy,
                        gdn_read_cosine: gdn_res.read_cosine,
                        gdn_overwrite_fidelity: gdn_res.overwrite_fidelity,
                        gdn_crosstalk_error: gdn_res.crosstalk_error,
                        gdn_frobenius_norm: gdn_res.frobenius_norm,
                        baseline_read_accuracy: base_res.read_accuracy,
                        baseline_read_cosine: base_res.read_cosine,
                        baseline_overwrite_fidelity: base_res.overwrite_fidelity,
                        baseline_crosstalk_error: base_res.crosstalk_error,
                        baseline_frobenius_norm: base_res.frobenius_norm,
                        overwrite_fidelity_gain: fid_gain,
                    });
                }
            }
        }
    }

    let n = trials.len();
    if n == 0 {
        bail!("no probe trials executed");
    }

    let mean_acc = gdn_accuracies.iter().sum::<f64>() / (n as f64);
    let mean_cos = gdn_cosines.iter().sum::<f64>() / (n as f64);
    let mean_fid = gdn_fidelities.iter().sum::<f64>() / (n as f64);
    let mean_cross = gdn_crosstalks.iter().sum::<f64>() / (n as f64);
    let mean_fnorm = gdn_fnorms.iter().sum::<f64>() / (n as f64);

    let fid_summary = t95_summary(&paired_fidelity_gains)?;
    let cross_summary = t95_summary(&paired_crosstalk_reductions)?;
    let acc_summary = t95_summary(&paired_accuracy_gains)?;

    let fid_ci_lower = fid_summary
        .ci95_t
        .map(|ci| ci[0])
        .unwrap_or(fid_summary.mean);
    let advance = fid_ci_lower > cfg.min_overwrite_fidelity_gain && acc_summary.mean >= 0.0;

    let mut report = GdnProbeReport {
        schema: GDN_SCHEMA.to_string(),
        protocol: cfg.clone(),
        num_trials: n,
        read_accuracy: mean_acc,
        read_cosine: mean_cos,
        overwrite_fidelity: mean_fid,
        crosstalk_error: mean_cross,
        frobenius_norm: mean_fnorm,
        overwrite_fidelity_gain: fid_summary.mean,
        crosstalk_reduction: cross_summary.mean,
        advance,
        receipt_sha256: String::new(),
        trials,
    };

    // Canonical JSON SHA-256 receipt over payload
    let payload_bytes = serde_json::to_vec(&report)?;
    let mut h = Sha256::new();
    h.update(&payload_bytes);
    report.receipt_sha256 = format!("{:x}", h.finalize());

    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_exact_orthonormal_write_read() -> Result<()> {
        let d_k = 4;
        let d_v = 4;
        let mut state = GdnState::new(d_k, d_v);

        // Standard orthonormal basis vectors for keys
        let k0 = vec![1.0, 0.0, 0.0, 0.0];
        let k1 = vec![0.0, 1.0, 0.0, 0.0];
        let k2 = vec![0.0, 0.0, 1.0, 0.0];
        let k3 = vec![0.0, 0.0, 0.0, 1.0];

        let v0 = vec![1.5, -2.0, 0.5, 3.0];
        let v1 = vec![-1.0, 4.0, 2.5, -0.5];
        let v2 = vec![0.2, 0.3, -0.4, 0.5];
        let v3 = vec![3.1, -1.2, 0.0, 2.4];

        state.step(&k0, &v0, 1.0, 1.0)?;
        state.step(&k1, &v1, 1.0, 1.0)?;
        state.step(&k2, &v2, 1.0, 1.0)?;
        state.step(&k3, &v3, 1.0, 1.0)?;

        let r0 = state.read(&k0)?;
        let r1 = state.read(&k1)?;
        let r2 = state.read(&k2)?;
        let r3 = state.read(&k3)?;

        for (&actual, &expected) in r0.iter().zip(v0.iter()) {
            assert!((actual - expected).abs() < 1e-14);
        }
        for (&actual, &expected) in r1.iter().zip(v1.iter()) {
            assert!((actual - expected).abs() < 1e-14);
        }
        for (&actual, &expected) in r2.iter().zip(v2.iter()) {
            assert!((actual - expected).abs() < 1e-14);
        }
        for (&actual, &expected) in r3.iter().zip(v3.iter()) {
            assert!((actual - expected).abs() < 1e-14);
        }

        Ok(())
    }

    #[test]
    fn test_overwrite_replacement() -> Result<()> {
        let d_k = 4;
        let d_v = 4;
        let mut state = GdnState::new(d_k, d_v);

        let k0 = vec![1.0, 0.0, 0.0, 0.0];
        let k1 = vec![0.0, 1.0, 0.0, 0.0];

        let v0_initial = vec![10.0, 20.0, 30.0, 40.0];
        let v1 = vec![1.0, 2.0, 3.0, 4.0];
        let v0_overwrite = vec![-5.0, -15.0, 25.0, -35.0];

        // Write k0 and k1
        state.step(&k0, &v0_initial, 1.0, 1.0)?;
        state.step(&k1, &v1, 1.0, 1.0)?;

        // Verify initial readback
        let r0 = state.read(&k0)?;
        for (&actual, &expected) in r0.iter().zip(v0_initial.iter()) {
            assert!((actual - expected).abs() < 1e-14);
        }

        // Overwrite k0 with v0_overwrite
        state.step(&k0, &v0_overwrite, 1.0, 1.0)?;

        // Verify that read of k0 returns v0_overwrite exactly (v0_initial completely erased)
        let r0_after = state.read(&k0)?;
        for (&actual, &expected) in r0_after.iter().zip(v0_overwrite.iter()) {
            assert!((actual - expected).abs() < 1e-14);
        }

        // Verify that register k1 was unaffected by the overwrite of k0
        let r1_after = state.read(&k1)?;
        for (&actual, &expected) in r1_after.iter().zip(v1.iter()) {
            assert!((actual - expected).abs() < 1e-14);
        }

        Ok(())
    }

    #[test]
    fn test_decay_retention() -> Result<()> {
        let d_k = 4;
        let d_v = 4;
        let mut state = GdnState::new(d_k, d_v);

        let k = vec![1.0, 0.0, 0.0, 0.0];
        let v = vec![2.0, -4.0, 6.0, -8.0];
        state.step(&k, &v, 1.0, 1.0)?;

        let initial_fnorm = state.frobenius_norm();

        // 10 distractor decay steps with alpha = 0.90, beta = 0.0
        let zero_k = vec![0.0; d_k];
        let zero_v = vec![0.0; d_v];
        let alpha = 0.90;
        let steps = 10;
        for _ in 0..steps {
            state.step(&zero_k, &zero_v, alpha, 0.0)?;
        }

        let expected_factor = alpha.powi(steps);
        let r = state.read(&k)?;
        for (&actual, &v_elem) in r.iter().zip(v.iter()) {
            let expected = v_elem * expected_factor;
            assert!((actual - expected).abs() < 1e-14);
        }

        // Check Frobenius norm exact scaling
        let final_fnorm = state.frobenius_norm();
        assert!((final_fnorm - initial_fnorm * expected_factor).abs() < 1e-13);

        Ok(())
    }

    #[test]
    fn test_packed_vs_sequential_read_bitwise_parity() -> Result<()> {
        let num_agents = 32;
        let d_k = 16;
        let d_v = 16;

        let mut states = Vec::with_capacity(num_agents);
        let mut queries = Vec::with_capacity(num_agents);

        for a in 0..num_agents {
            let mut rng = DetRng::new("bitwise_parity_agent", a as u64);
            let mut s = Vec::with_capacity(d_k * d_v);
            for _ in 0..d_k * d_v {
                s.push(rng.next_gauss());
            }
            states.push(GdnState::from_matrix(d_k, d_v, s)?);
            queries.push(rng.next_unit_vector(d_k));
        }

        // Batch read executes rayon-parallel read and bitwise parity check against sequential
        let par_out = GdnState::batch_read(&states, &queries)?;

        // Manual sequential check verifying bitwise equality
        let seq_out: Result<Vec<Vec<f64>>> = states
            .iter()
            .zip(queries.iter())
            .map(|(s, q)| s.read(q))
            .collect();
        let seq = seq_out?;

        assert_eq!(par_out.len(), seq.len());
        for (a, (p_row, s_row)) in par_out.iter().zip(seq.iter()).enumerate() {
            assert_eq!(p_row.len(), s_row.len());
            for (col, (&p_val, &s_val)) in p_row.iter().zip(s_row.iter()).enumerate() {
                assert_eq!(
                    p_val.to_bits(),
                    s_val.to_bits(),
                    "agent {a} col {col}: bitwise parity failed ({p_val} vs {s_val})"
                );
            }
        }

        Ok(())
    }

    #[test]
    fn test_working_memory_probe_determinism() -> Result<()> {
        let cfg = GdnProbeConfig {
            num_registers: 4,
            horizons: vec![0, 4],
            decays: vec![1.0, 0.99],
            betas: vec![1.0],
            d_k: 8,
            d_v: 8,
            overwrite_ratio: 0.5,
            tolerance: 1e-3,
            min_overwrite_fidelity_gain: 0.35,
            seeds: vec![101, 102],
        };

        let report1 = run_working_memory_probe(&cfg)?;
        let report2 = run_working_memory_probe(&cfg)?;

        // Bit-for-bit deterministic reproducibility
        assert_eq!(report1.receipt_sha256, report2.receipt_sha256);
        assert_eq!(report1.receipt_sha256.len(), 64);
        assert_eq!(report1.num_trials, report2.num_trials);
        assert_eq!(report1.advance, report2.advance);
        assert!(report1.advance, "GDN should advance over baseline");
        assert!(report1.overwrite_fidelity > 0.90);
        assert!(report1.overwrite_fidelity_gain > 0.35);

        // Different seeds produce different receipts
        let mut cfg3 = cfg.clone();
        cfg3.seeds = vec![201, 202];
        let report3 = run_working_memory_probe(&cfg3)?;
        assert_ne!(report1.receipt_sha256, report3.receipt_sha256);

        Ok(())
    }

    #[test]
    fn test_dimension_and_nan_validation() {
        let mut st = GdnState::new(4, 4);

        // Invalid k dimension
        assert!(
            st.step(&[1.0, 0.0], &[1.0, 0.0, 0.0, 0.0], 1.0, 1.0)
                .is_err()
        );
        // Invalid v dimension
        assert!(
            st.step(&[1.0, 0.0, 0.0, 0.0], &[1.0, 0.0, 0.0, 0.0, 5.0], 1.0, 1.0)
                .is_err()
        );
        // NaN in alpha
        assert!(
            st.step(&[1.0, 0.0, 0.0, 0.0], &[1.0, 0.0, 0.0, 0.0], f64::NAN, 1.0)
                .is_err()
        );
        // NaN in k
        assert!(
            st.step(&[f64::NAN, 0.0, 0.0, 0.0], &[1.0, 0.0, 0.0, 0.0], 1.0, 1.0)
                .is_err()
        );
        // Read dimension mismatch
        assert!(st.read(&[1.0, 0.0]).is_err());
        // Batch read size mismatch
        let states = vec![st.clone()];
        let queries = vec![vec![1.0; 4], vec![1.0; 4]];
        assert!(GdnState::batch_read(&states, &queries).is_err());
    }
}
