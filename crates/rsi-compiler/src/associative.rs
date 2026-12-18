//! Opt-in FP32 erase-before-write delta-rule associative residual (`#163`).
//!
//! Disabled by default (`enabled = false`) so existing `ResidualHead` behavior is bit-for-bit
//! unchanged unless explicitly opted in.
//!
//! Update law (when `commit = true`):
//!
//! ```text
//! S <- gamma * S + u * (v - u^T (gamma * S))^T
//! ```
//!
//! where:
//! - `S` is the FP32 associative state matrix `[key_dim, val_dim]` (row-major),
//! - `gamma in [0, 1]` is the retention decay factor,
//! - `u` is the (optionally L2-normalized) key vector `[key_dim]`,
//! - `v` is the target value vector `[val_dim]`.
//!
//! When `commit = false`, reads are frozen snapshot reads (`r = u^T S`) that NEVER mutate `S`.

use crate::error::{CompilerError, Result};
use crate::linalg::{cholesky_factor_f64, cholesky_solve_f64};
use serde::{Deserialize, Serialize};

/// Configuration for the opt-in FP32 delta-rule associative residual (`#163`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeltaRuleAssociativeConfig {
    /// Disabled by default (`false`). When `false`, zero behavioral change vs standard `ResidualHead`.
    #[serde(default)]
    pub enabled: bool,
    /// Decay factor `gamma` in `[0.0, 1.0]` applied before writing (`S_decayed = gamma * S`).
    #[serde(default = "default_gamma")]
    pub gamma: f32,
    /// Blending scale applied to the associative read when added to `ResidualHead`.
    #[serde(default = "default_alpha")]
    pub alpha: f32,
    /// Whether to L2-normalize key vectors `u` before reading/writing (recommended `true` for exact
    /// erase-before-write recall `u^T u = 1`).
    #[serde(default = "default_normalize_keys")]
    pub normalize_keys: bool,
}

fn default_gamma() -> f32 {
    1.0
}

fn default_alpha() -> f32 {
    1.0
}

fn default_normalize_keys() -> bool {
    true
}

impl Default for DeltaRuleAssociativeConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            gamma: 1.0,
            alpha: 1.0,
            normalize_keys: true,
        }
    }
}

impl DeltaRuleAssociativeConfig {
    pub fn validate(&self) -> Result<()> {
        if !self.gamma.is_finite() || self.gamma < 0.0 || self.gamma > 1.0 {
            return Err(CompilerError::refused(format!(
                "delta_rule_associative: gamma must be finite in [0, 1], got {}",
                self.gamma
            )));
        }
        if !self.alpha.is_finite() {
            return Err(CompilerError::refused(format!(
                "delta_rule_associative: alpha must be finite, got {}",
                self.alpha
            )));
        }
        Ok(())
    }
}

/// FP32 erase-before-write delta-rule associative state matrix `S` (`[key_dim, val_dim]`, row-major).
#[derive(Debug, Clone, PartialEq)]
pub struct DeltaRuleAssociativeState {
    pub key_dim: usize,
    pub val_dim: usize,
    /// Row-major FP32 matrix `S` of shape `[key_dim, val_dim]`.
    pub state: Vec<f32>,
    /// Number of committed updates applied to `S`.
    pub commit_count: u64,
}

impl DeltaRuleAssociativeState {
    /// Allocate a zero-initialized FP32 associative state matrix `[key_dim, val_dim]`.
    pub fn zeros(key_dim: usize, val_dim: usize) -> Result<Self> {
        if key_dim == 0 || val_dim == 0 {
            return Err(CompilerError::refused(format!(
                "delta_rule_associative: invalid dimensions ({key_dim}, {val_dim})"
            )));
        }
        Ok(Self {
            key_dim,
            val_dim,
            state: vec![0.0f32; key_dim * val_dim],
            commit_count: 0,
        })
    }

    /// Reset state matrix `S` to zeros.
    pub fn reset(&mut self) {
        self.state.fill(0.0);
        self.commit_count = 0;
    }

    fn prepare_key(&self, key: &[f32], normalize: bool) -> Result<Vec<f32>> {
        if key.len() != self.key_dim {
            return Err(CompilerError::refused(format!(
                "delta_rule_associative: key dim {} != expected {}",
                key.len(),
                self.key_dim
            )));
        }
        if !key.iter().all(|v| v.is_finite()) {
            return Err(CompilerError::refused(
                "delta_rule_associative: non-finite key vector",
            ));
        }
        if !normalize {
            return Ok(key.to_vec());
        }
        let norm_sq: f32 = key.iter().map(|&x| x * x).sum();
        let norm = norm_sq.sqrt();
        if norm <= 1e-12 {
            return Ok(vec![0.0f32; self.key_dim]);
        }
        Ok(key.iter().map(|&x| x / norm).collect())
    }

    /// Frozen snapshot read: computes `u^T S` (`[val_dim]`) without mutating `S`.
    pub fn read_snapshot(&self, key: &[f32], normalize_keys: bool) -> Result<Vec<f32>> {
        let u = self.prepare_key(key, normalize_keys)?;
        let mut out = vec![0.0f32; self.val_dim];
        for (i, &ui) in u.iter().enumerate() {
            if ui == 0.0 {
                continue;
            }
            let row = &self.state[i * self.val_dim..(i + 1) * self.val_dim];
            for (o, &s_ij) in out.iter_mut().zip(row.iter()) {
                *o += ui * s_ij;
            }
        }
        Ok(out)
    }

    /// Erase-before-write delta-rule commit update:
    ///
    /// `S <- gamma * S + u * (v - u^T (gamma * S))^T`
    ///
    /// Returns the newly written recall vector `u^T S_new`.
    pub fn commit_update(
        &mut self,
        key: &[f32],
        value: &[f32],
        gamma: f32,
        normalize_keys: bool,
    ) -> Result<Vec<f32>> {
        if !gamma.is_finite() || !(0.0..=1.0).contains(&gamma) {
            return Err(CompilerError::refused(format!(
                "delta_rule_associative: gamma must be finite in [0, 1], got {gamma}"
            )));
        }
        if value.len() != self.val_dim {
            return Err(CompilerError::refused(format!(
                "delta_rule_associative: value dim {} != expected {}",
                value.len(),
                self.val_dim
            )));
        }
        if !value.iter().all(|v| v.is_finite()) {
            return Err(CompilerError::refused(
                "delta_rule_associative: non-finite value vector",
            ));
        }

        let u = self.prepare_key(key, normalize_keys)?;

        // Step 1: Decay S <- gamma * S and simultaneously accumulate pred = u^T (gamma * S).
        let mut pred = vec![0.0f32; self.val_dim];
        for (i, &ui) in u.iter().enumerate() {
            let row = &mut self.state[i * self.val_dim..(i + 1) * self.val_dim];
            for (j, s_ij) in row.iter_mut().enumerate() {
                let decayed = gamma * *s_ij;
                *s_ij = decayed;
                pred[j] += ui * decayed;
            }
        }

        // Step 2: Delta = v - u^T (gamma * S), then S += u * delta^T.
        let mut delta = vec![0.0f32; self.val_dim];
        for j in 0..self.val_dim {
            delta[j] = value[j] - pred[j];
        }
        for (i, &ui) in u.iter().enumerate() {
            if ui == 0.0 {
                continue;
            }
            let row = &mut self.state[i * self.val_dim..(i + 1) * self.val_dim];
            for (s_ij, &dj) in row.iter_mut().zip(delta.iter()) {
                *s_ij += ui * dj;
            }
        }

        if !self.state.iter().all(|v| v.is_finite()) {
            return Err(CompilerError::refused(
                "delta_rule_associative: non-finite state matrix after update",
            ));
        }
        self.commit_count += 1;

        // Return post-update recall u^T S_new.
        self.read_snapshot(key, normalize_keys)
    }

    /// Unified step API:
    /// - `commit == false`: frozen snapshot read (`u^T S`); `S` and `commit_count` are NEVER mutated.
    /// - `commit == true`: applies `S <- gamma * S + u * (v - u^T (gamma * S))^T` using `value`
    ///   (required when `commit == true`) and returns the read output.
    pub fn step(
        &mut self,
        key: &[f32],
        value: Option<&[f32]>,
        cfg: &DeltaRuleAssociativeConfig,
        commit: bool,
    ) -> Result<Vec<f32>> {
        cfg.validate()?;
        if !commit {
            return self.read_snapshot(key, cfg.normalize_keys);
        }
        let val = value.ok_or_else(|| {
            CompilerError::refused(
                "delta_rule_associative: value vector is required when commit = true",
            )
        })?;
        self.commit_update(key, val, cfg.gamma, cfg.normalize_keys)
    }

    /// Frobenius norm `||S||_F` of the associative state matrix in FP64.
    pub fn frobenius_norm(&self) -> f64 {
        self.state
            .iter()
            .map(|&v| (v as f64) * (v as f64))
            .sum::<f64>()
            .sqrt()
    }

    /// Enforce an explicit Frobenius norm ceiling `||S||_F <= max_norm`.
    /// Returns `Ok(true)` if the state was rescaled, `Ok(false)` otherwise.
    pub fn clamp_frobenius_norm(&mut self, max_norm: f32) -> Result<bool> {
        if !max_norm.is_finite() || max_norm <= 0.0 {
            return Err(CompilerError::refused(format!(
                "surprise_sidecar: max_state_norm must be finite and > 0, got {max_norm}"
            )));
        }
        let norm = self.frobenius_norm();
        if norm > (max_norm as f64) && norm > 0.0 {
            let scale = (max_norm as f64 / norm) as f32;
            for v in &mut self.state {
                *v *= scale;
            }
            return Ok(true);
        }
        Ok(false)
    }

    /// Closed-form `ok_multi`-anchored sidecar fit (`#181`):
    ///
    /// Solves the FP64 ridge-regularized anchored normal equations
    /// ```text
    /// (sum_i w_i u_i u_i^T + ok_anchor_lambda * sum_j u_ok_j u_ok_j^T + ridge_lambda * I) S
    ///     = sum_i w_i u_i v_i^T
    /// ```
    /// so rescued low-margin states steer toward `v_i` while already-correct `ok_multi` states
    /// are anchored toward zero residual (`0`) to prevent collateral flips.
    pub fn fit_anchored_ridge(
        dim: usize,
        rescue_pairs: &[(Vec<f32>, Vec<f32>, f64)],
        ok_anchor_keys: &[Vec<f32>],
        ok_anchor_lambda: f64,
        ridge_lambda: f64,
        max_state_norm: Option<f32>,
        normalize_keys: bool,
    ) -> Result<Self> {
        if dim == 0 {
            return Err(CompilerError::refused("surprise_sidecar: dim must be >= 1"));
        }
        if !ok_anchor_lambda.is_finite() || ok_anchor_lambda < 0.0 {
            return Err(CompilerError::refused(format!(
                "surprise_sidecar: ok_anchor_lambda must be finite and >= 0, got {ok_anchor_lambda}"
            )));
        }
        if !ridge_lambda.is_finite() || ridge_lambda <= 0.0 {
            return Err(CompilerError::refused(format!(
                "surprise_sidecar: ridge_lambda must be finite and > 0, got {ridge_lambda}"
            )));
        }
        let mut st = Self::zeros(dim, dim)?;
        if rescue_pairs.is_empty() {
            return Ok(st);
        }

        let mut gram = vec![0.0f64; dim * dim];
        for i in 0..dim {
            gram[i * dim + i] = ridge_lambda;
        }
        let mut rhs = vec![0.0f64; dim * dim];

        for (key, val, weight) in rescue_pairs {
            if !weight.is_finite() || *weight <= 0.0 {
                return Err(CompilerError::refused(format!(
                    "surprise_sidecar: rescue weight must be finite and > 0, got {weight}"
                )));
            }
            if val.len() != dim {
                return Err(CompilerError::refused(format!(
                    "surprise_sidecar: value dim {} != {dim}",
                    val.len()
                )));
            }
            let u = st.prepare_key(key, normalize_keys)?;
            let w = *weight;
            for i in 0..dim {
                let ui = (u[i] as f64) * w;
                if ui == 0.0 {
                    continue;
                }
                let g_row = &mut gram[i * dim..(i + 1) * dim];
                let r_row = &mut rhs[i * dim..(i + 1) * dim];
                for j in 0..dim {
                    g_row[j] += ui * (u[j] as f64);
                    r_row[j] += ui * (val[j] as f64);
                }
            }
        }

        if ok_anchor_lambda > 0.0 {
            for key in ok_anchor_keys {
                let u = st.prepare_key(key, normalize_keys)?;
                for i in 0..dim {
                    let ui = (u[i] as f64) * ok_anchor_lambda;
                    if ui == 0.0 {
                        continue;
                    }
                    let g_row = &mut gram[i * dim..(i + 1) * dim];
                    for j in 0..dim {
                        g_row[j] += ui * (u[j] as f64);
                    }
                }
            }
        }

        let chol = cholesky_factor_f64(&gram, dim)?;
        let sol = cholesky_solve_f64(&chol, dim, &rhs, dim)?;
        for (dst, &src) in st.state.iter_mut().zip(sol.iter()) {
            if !src.is_finite() {
                return Err(CompilerError::refused(
                    "surprise_sidecar: non-finite entry in anchored ridge solve",
                ));
            }
            *dst = src as f32;
        }
        st.commit_count = rescue_pairs.len() as u64;
        if let Some(max_norm) = max_state_norm {
            st.clamp_frobenius_norm(max_norm)?;
        }
        Ok(st)
    }
}

/// Configuration for the strictly default-off surprise/margin-gated anchored sidecar (`#181`).
///
/// Structural guarantees:
/// - `enabled == false` by default and `gate == 0.0` (zero-initialized parallel branch):
///   `Base(x) + 0 * Sidecar(x) == Base(x)` bit-for-bit at initialization or when disabled.
/// - Activates ONLY on multi-agent states whose base top-1 vs top-2 candidate logit margin is
///   strictly below `margin_threshold` (`m < margin_threshold`). Confident states (`m >=
///   margin_threshold`) and all solo states (`route == None`) receive exact `0.0` sidecar drift.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SurpriseGatedSidecarConfig {
    /// Disabled by default (`false`).
    pub enabled: bool,
    /// Zero-initialized scalar gate (`0.0` default; bit-for-bit identity at init).
    pub gate: f32,
    /// Logit margin threshold `top1 - top2` below which the sidecar activates (`> 0`).
    pub margin_threshold: f32,
    /// Smooth linear ramp `gate * (1 - margin / margin_threshold)` when `true`; hard step when `false`.
    pub soft_margin_gate: bool,
    /// Retention decay factor `gamma in [0, 1]` for online commits.
    pub gamma: f32,
    /// Retention anchor strength `ok_anchor_lambda >= 0` pulling `ok_multi` states toward `0`.
    pub ok_anchor_lambda: f64,
    /// Diagonal ridge `> 0` for anchored sidecar solve.
    pub ridge_lambda: f64,
    /// Optional explicit Frobenius norm cap on sidecar state `||S||_F <= max_state_norm`.
    pub max_state_norm: Option<f32>,
    /// Whether to L2-normalize key vectors `u` before reading/writing.
    pub normalize_keys: bool,
}

impl Default for SurpriseGatedSidecarConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            gate: 0.0,
            margin_threshold: 0.5,
            soft_margin_gate: true,
            gamma: 0.95,
            ok_anchor_lambda: 1.0,
            ridge_lambda: 1e-2,
            max_state_norm: Some(10.0),
            normalize_keys: true,
        }
    }
}

impl SurpriseGatedSidecarConfig {
    pub fn validate(&self) -> Result<()> {
        if !self.gate.is_finite() || self.gate < 0.0 {
            return Err(CompilerError::refused(format!(
                "surprise_sidecar: gate must be finite and >= 0, got {}",
                self.gate
            )));
        }
        if !self.margin_threshold.is_finite() || self.margin_threshold <= 0.0 {
            return Err(CompilerError::refused(format!(
                "surprise_sidecar: margin_threshold must be finite and > 0, got {}",
                self.margin_threshold
            )));
        }
        if !self.gamma.is_finite() || !(0.0..=1.0).contains(&self.gamma) {
            return Err(CompilerError::refused(format!(
                "surprise_sidecar: gamma must be finite in [0, 1], got {}",
                self.gamma
            )));
        }
        if !self.ok_anchor_lambda.is_finite() || self.ok_anchor_lambda < 0.0 {
            return Err(CompilerError::refused(format!(
                "surprise_sidecar: ok_anchor_lambda must be finite and >= 0, got {}",
                self.ok_anchor_lambda
            )));
        }
        if !self.ridge_lambda.is_finite() || self.ridge_lambda <= 0.0 {
            return Err(CompilerError::refused(format!(
                "surprise_sidecar: ridge_lambda must be finite and > 0, got {}",
                self.ridge_lambda
            )));
        }
        if let Some(m) = self.max_state_norm
            && (!m.is_finite() || m <= 0.0)
        {
            return Err(CompilerError::refused(format!(
                "surprise_sidecar: max_state_norm must be finite and > 0, got {m}"
            )));
        }
        Ok(())
    }

    /// Effective scalar gate for a given top-1 minus top-2 base logit margin.
    ///
    /// Returns exact `0.0` when disabled, when `gate == 0.0`, when `margin` is `None`
    /// (fewer than 2 candidates), or when `margin >= margin_threshold` (confident state).
    pub fn effective_gate(&self, base_margin: Option<f32>) -> f32 {
        if !self.enabled || self.gate == 0.0 {
            return 0.0;
        }
        let Some(m) = base_margin else {
            return 0.0;
        };
        if !m.is_finite() || m >= self.margin_threshold || self.margin_threshold <= 0.0 {
            return 0.0;
        }
        if self.soft_margin_gate {
            let ratio = (1.0 - (m.max(0.0) / self.margin_threshold)).clamp(0.0, 1.0);
            self.gate * ratio
        } else {
            self.gate
        }
    }
}

/// Compute base top-1 minus top-2 logit margin `(logit_1 - logit_2) >= 0` for surprise gating.
/// Returns `None` if fewer than 2 candidates exist or any score is non-finite.
pub fn compute_top2_margin(
    z_base: &[f32],
    candidate_vectors: &[Vec<f32>],
    logit_scale: f32,
) -> Option<f32> {
    if candidate_vectors.len() < 2 || !logit_scale.is_finite() {
        return None;
    }
    let mut top1 = f32::NEG_INFINITY;
    let mut top2 = f32::NEG_INFINITY;
    for cv in candidate_vectors {
        if cv.len() != z_base.len() {
            return None;
        }
        let dot: f32 = z_base.iter().zip(cv.iter()).map(|(&a, &b)| a * b).sum();
        let logit = dot * logit_scale;
        if !logit.is_finite() {
            return None;
        }
        if logit > top1 {
            top2 = top1;
            top1 = logit;
        } else if logit > top2 {
            top2 = logit;
        }
    }
    if !top1.is_finite() || !top2.is_finite() {
        return None;
    }
    Some((top1 - top2).max(0.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_is_disabled() {
        let cfg = DeltaRuleAssociativeConfig::default();
        assert!(!cfg.enabled);
        assert_eq!(cfg.gamma, 1.0);
        assert_eq!(cfg.alpha, 1.0);
        assert!(cfg.normalize_keys);
    }

    #[test]
    fn commit_false_never_mutates_state() {
        let cfg = DeltaRuleAssociativeConfig {
            enabled: true,
            gamma: 0.85,
            alpha: 1.0,
            normalize_keys: true,
        };
        let mut st = DeltaRuleAssociativeState::zeros(4, 4).unwrap();
        let k1 = [1.0f32, 0.0, 0.0, 0.0];
        let v1 = [2.0f32, -3.0, 0.5, 4.0];
        st.step(&k1, Some(&v1), &cfg, true).unwrap();
        assert_eq!(st.commit_count, 1);

        let snap_state = st.state.clone();
        // Multiple frozen snapshot reads with commit = false must never decay or mutate S.
        for _ in 0..5 {
            let out = st
                .step(&k1, Some(&[99.0, 99.0, 99.0, 99.0]), &cfg, false)
                .unwrap();
            assert_eq!(st.state, snap_state);
            assert_eq!(st.commit_count, 1);
            for (a, b) in out.iter().zip(v1.iter()) {
                assert!((a - b).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn erase_before_write_exact_recall_and_overwrite_on_orthogonal_and_repeated_keys() {
        let cfg = DeltaRuleAssociativeConfig {
            enabled: true,
            gamma: 1.0,
            alpha: 1.0,
            normalize_keys: true,
        };
        let mut st = DeltaRuleAssociativeState::zeros(4, 4).unwrap();

        // Two orthogonal unit keys
        let u1 = [1.0f32 / 2.0f32.sqrt(), 1.0f32 / 2.0f32.sqrt(), 0.0, 0.0];
        let u2 = [0.0, 0.0, 1.0f32 / 2.0f32.sqrt(), -1.0f32 / 2.0f32.sqrt()];
        let v1_old = [1.5f32, -2.5, 3.0, 0.25];
        let v2 = [-4.0f32, 0.75, 2.25, -1.5];
        let v1_new = [10.0f32, 20.0, -30.0, 40.0];

        // Write u1 -> v1_old and u2 -> v2
        st.step(&u1, Some(&v1_old), &cfg, true).unwrap();
        st.step(&u2, Some(&v2), &cfg, true).unwrap();

        let r1 = st.read_snapshot(&u1, true).unwrap();
        let r2 = st.read_snapshot(&u2, true).unwrap();
        for j in 0..4 {
            assert!((r1[j] - v1_old[j]).abs() < 1e-5);
            assert!((r2[j] - v2[j]).abs() < 1e-5);
        }

        // Overwrite repeated key u1 -> v1_new: must ERASE v1_old completely and leave u2 intact
        st.step(&u1, Some(&v1_new), &cfg, true).unwrap();
        let r1_after = st.read_snapshot(&u1, true).unwrap();
        let r2_after = st.read_snapshot(&u2, true).unwrap();
        for j in 0..4 {
            assert!(
                (r1_after[j] - v1_new[j]).abs() < 1e-5,
                "overwrite mismatch at {j}: got {}, expected {}",
                r1_after[j],
                v1_new[j]
            );
            assert!(
                (r2_after[j] - v2[j]).abs() < 1e-5,
                "orthogonal key disturbed at {j}: got {}, expected {}",
                r2_after[j],
                v2[j]
            );
        }

        // With gamma < 1: writing u1 -> v1_decay decays orthogonal u2 by gamma while recalling u1 exactly
        let cfg_decay = DeltaRuleAssociativeConfig {
            enabled: true,
            gamma: 0.5,
            alpha: 1.0,
            normalize_keys: true,
        };
        let v1_decay = [-1.0f32, 2.0, -3.0, 4.0];
        st.step(&u1, Some(&v1_decay), &cfg_decay, true).unwrap();
        let r1_d = st.read_snapshot(&u1, true).unwrap();
        let r2_d = st.read_snapshot(&u2, true).unwrap();
        for j in 0..4 {
            assert!((r1_d[j] - v1_decay[j]).abs() < 1e-5);
            assert!((r2_d[j] - 0.5 * v2[j]).abs() < 1e-5);
        }
    }

    #[test]
    fn surprise_sidecar_default_off_and_zero_init_gate() {
        let cfg = SurpriseGatedSidecarConfig::default();
        assert!(!cfg.enabled);
        assert_eq!(cfg.gate, 0.0);
        assert!(cfg.validate().is_ok());
        assert_eq!(cfg.effective_gate(Some(0.05)), 0.0);
        assert_eq!(cfg.effective_gate(None), 0.0);

        // Even when enabled, zero-initialized gate produces exact 0.0 effective gate
        let cfg_zero = SurpriseGatedSidecarConfig {
            enabled: true,
            gate: 0.0,
            ..SurpriseGatedSidecarConfig::default()
        };
        assert_eq!(cfg_zero.effective_gate(Some(0.01)), 0.0);
    }

    #[test]
    fn surprise_sidecar_activates_only_below_margin_threshold() {
        let cfg = SurpriseGatedSidecarConfig {
            enabled: true,
            gate: 0.5,
            margin_threshold: 1.0,
            soft_margin_gate: true,
            ..SurpriseGatedSidecarConfig::default()
        };
        assert_eq!(cfg.effective_gate(Some(1.0)), 0.0);
        assert_eq!(cfg.effective_gate(Some(2.5)), 0.0);
        assert_eq!(cfg.effective_gate(None), 0.0);
        let g_half = cfg.effective_gate(Some(0.5));
        assert!((g_half - 0.25).abs() < 1e-6);
        let g_zero = cfg.effective_gate(Some(0.0));
        assert!((g_zero - 0.5).abs() < 1e-6);

        let z = vec![1.0f32, 0.0, 0.0, 0.0];
        let cands = vec![vec![1.0f32, 0.0, 0.0, 0.0], vec![0.9f32, 0.1, 0.0, 0.0]];
        let m = compute_top2_margin(&z, &cands, 10.0).unwrap();
        assert!((m - 1.0).abs() < 1e-5);
        assert!(compute_top2_margin(&z, &cands[..1], 10.0).is_none());
    }

    #[test]
    fn anchored_ridge_sidecar_suppresses_ok_multi_and_clamps_norm() {
        let u_rescue = vec![1.0f32, 0.0, 0.0, 0.0];
        let v_rescue = vec![0.0f32, 2.0, 0.0, 0.0];
        let u_ok = vec![0.0f32, 1.0, 0.0, 0.0];
        // Shared component case: u_shared overlaps with u_ok
        let u_shared = vec![0.6f32, 0.8, 0.0, 0.0];

        let st_unanchored = DeltaRuleAssociativeState::fit_anchored_ridge(
            4,
            &[(u_shared.clone(), v_rescue.clone(), 1.0)],
            &[],
            0.0,
            1e-3,
            None,
            true,
        )
        .unwrap();
        let st_anchored = DeltaRuleAssociativeState::fit_anchored_ridge(
            4,
            &[(u_shared.clone(), v_rescue.clone(), 1.0)],
            std::slice::from_ref(&u_ok),
            100.0,
            1e-3,
            Some(1.5),
            true,
        )
        .unwrap();

        let leak_unanchored = st_unanchored.read_snapshot(&u_ok, true).unwrap();
        let leak_anchored = st_anchored.read_snapshot(&u_ok, true).unwrap();
        let norm_un: f32 = leak_unanchored.iter().map(|x| x * x).sum::<f32>().sqrt();
        let norm_an: f32 = leak_anchored.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!(
            norm_an < norm_un * 0.1,
            "ok_multi anchor must suppress collateral drift: anchored={norm_an}, unanchored={norm_un}"
        );
        assert!(st_anchored.frobenius_norm() <= 1.5 + 1e-5);

        // Orthogonal rescue remains strong under anchoring
        let st_orth = DeltaRuleAssociativeState::fit_anchored_ridge(
            4,
            &[(u_rescue.clone(), v_rescue.clone(), 1.0)],
            &[u_ok],
            100.0,
            1e-4,
            None,
            true,
        )
        .unwrap();
        let r_orth = st_orth.read_snapshot(&u_rescue, true).unwrap();
        assert!((r_orth[1] - 2.0).abs() < 1e-2);
    }
}
