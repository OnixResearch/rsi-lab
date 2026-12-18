//! Zero-teacher (`optimizer_updates = 0`, `teacher_calls = 0`) pure-Rust `float64`
//! weight-space compiler linear algebra core ported from `editgate/compiler.py`:
//! - Modified Gram-Schmidt orthonormal basis & exact nullspace projector (`project_null`)
//! - Cholesky factorization & lower-triangular whitening solve (`cholesky_lower`, `solve_lower`)
//! - Preconditioned box-constrained dual QP solved via FISTA with adaptive O'Donoghue-Candes
//!   restart and exact trust-region bisection (`solve_box_dual_qp`).

use anyhow::{Result, bail};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

const DUAL_REG: f64 = 1e-4;
const GUARD_CAP: f64 = 1e6;
const CAP_SAFETY: f64 = 0.999;

/// Build an orthonormal row basis `Q` (shape `[r, d]`) from input rows via pivoted modified Gram-Schmidt.
pub fn orthonormal_basis(rows: &[Vec<f64>], rtol: f64, max_rank: usize) -> Vec<Vec<f64>> {
    if rows.is_empty() || max_rank == 0 {
        return Vec::new();
    }
    let d = rows[0].len();
    let max_norm = rows
        .iter()
        .map(|r| dot(r, r).sqrt())
        .fold(0.0_f64, f64::max);
    let cutoff = (max_norm * rtol).max(1e-12);
    let mut basis: Vec<Vec<f64>> = Vec::new();
    for r in rows {
        if basis.len() >= max_rank {
            break;
        }
        if r.len() != d {
            continue;
        }
        let mut v = r.clone();
        // Two passes of modified Gram-Schmidt for float64 orthogonality (< 1e-15).
        for _ in 0..2 {
            for q in &basis {
                let c = dot(&v, q);
                for (vi, &qi) in v.iter_mut().zip(q.iter()) {
                    *vi -= c * qi;
                }
            }
        }
        let n = dot(&v, &v).sqrt();
        if n.is_finite() && n > cutoff {
            for vi in &mut v {
                *vi /= n;
            }
            basis.push(v);
        }
    }
    basis
}

/// Project vector `x` into the orthogonal complement of orthonormal row basis `basis`.
pub fn project_null(x: &[f64], basis: &[Vec<f64>]) -> Vec<f64> {
    let mut out = x.to_vec();
    for q in basis {
        let c = dot(&out, q);
        for (oi, &qi) in out.iter_mut().zip(q.iter()) {
            *oi -= c * qi;
        }
    }
    out
}

pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

/// Dense `n x n` lower-triangular Cholesky factorization `A = L L^T` for SPD matrix `a` (row-major).
pub fn cholesky_lower(n: usize, a: &[f64]) -> Result<Vec<f64>> {
    if a.len() != n * n {
        bail!("cholesky: expected {} elements, got {}", n * n, a.len());
    }
    let mut l = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = a[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if !(sum > 0.0 && sum.is_finite()) {
                    bail!("cholesky: matrix not positive definite at pivot {i} ({sum})");
                }
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    Ok(l)
}

/// Solve `L y = b` for lower-triangular `L` (row-major `n x n`).
pub fn solve_lower(n: usize, l: &[f64], b: &[f64]) -> Vec<f64> {
    let mut y = vec![0.0_f64; n];
    for i in 0..n {
        let mut s = b[i];
        for k in 0..i {
            s -= l[i * n + k] * y[k];
        }
        y[i] = s / l[i * n + i];
    }
    y
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QpConstraint {
    /// Nullspace-projected, whitened feature vector `q_tilde` (dim `d`).
    pub q_tilde: Vec<f64>,
    /// Output direction `v_out` (dim `p`).
    pub v_out: Vec<f64>,
    /// Target margin gap `g_i > 0` (or negative guard headroom).
    pub gap: f64,
    pub weight: f64,
    pub is_guard: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QpInput {
    pub constraints: Vec<QpConstraint>,
    pub cap_abs: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QpSolution {
    /// Row-major `[p, d]` compiled weight delta `Delta W`.
    pub delta_w: Vec<Vec<f64>>,
    pub frobenius_norm: f64,
    pub trust_region_active: bool,
    pub bisection_steps: usize,
    pub optimizer_updates: usize,
    pub teacher_calls: usize,
}

/// Estimate largest eigenvalue of symmetric PSD matrix `m x m` via power iteration.
fn max_eig_sym(m: usize, mat: &[f64]) -> f64 {
    if m == 0 {
        return 1.0;
    }
    let mut v = vec![1.0 / (m as f64).sqrt(); m];
    let mut rayleigh = 1.0;
    for _ in 0..48 {
        let mut w = vec![0.0; m];
        for i in 0..m {
            let row = &mat[i * m..(i + 1) * m];
            w[i] = dot(row, &v);
        }
        let n = dot(&w, &w).sqrt();
        if n <= 1e-30 {
            break;
        }
        for wi in &mut w {
            *wi /= n;
        }
        rayleigh = 0.0;
        for i in 0..m {
            rayleigh += w[i] * dot(&mat[i * m..(i + 1) * m], &w);
        }
        v = w;
    }
    rayleigh.max(1e-12)
}

/// Pure-Rust `float64` preconditioned box-constrained dual QP solver (FISTA + adaptive restart
/// + exact trust-region bisection), matching `editgate/compiler.py` (`optimizer_updates = 0`).
pub fn solve_box_dual_qp(input: &QpInput) -> Result<QpSolution> {
    let m = input.constraints.len();
    if m == 0 {
        bail!("qp: empty constraint list");
    }
    if !(input.cap_abs > 0.0 && input.cap_abs.is_finite()) {
        bail!("qp: cap_abs must be finite and positive");
    }
    let d = input.constraints[0].q_tilde.len();
    let p = input.constraints[0].v_out.len();
    for (i, c) in input.constraints.iter().enumerate() {
        if c.q_tilde.len() != d || c.v_out.len() != p {
            bail!("qp: constraint {i} dimension mismatch");
        }
    }

    // Kernel K[i, j] = (v_out[i] . v_out[j]) * (q_tilde[i] . q_tilde[j])
    let mut k0 = vec![0.0_f64; m * m];
    for i in 0..m {
        for j in i..m {
            let val = dot(&input.constraints[i].v_out, &input.constraints[j].v_out)
                * dot(&input.constraints[i].q_tilde, &input.constraints[j].q_tilde);
            k0[i * m + j] = val;
            k0[j * m + i] = val;
        }
    }
    let scale: Vec<f64> = (0..m).map(|i| k0[i * m + i].max(1e-30).sqrt()).collect();
    let mut hess = vec![0.0_f64; m * m];
    let mut hat_k = vec![0.0_f64; m * m];
    for i in 0..m {
        for j in 0..m {
            let v = k0[i * m + j] / (scale[i] * scale[j]);
            hat_k[i * m + j] = v;
            hess[i * m + j] = v + if i == j { DUAL_REG } else { 0.0 };
        }
    }
    let hat_g: Vec<f64> = (0..m)
        .map(|i| input.constraints[i].gap / scale[i])
        .collect();
    let lip = max_eig_sym(m, &hess);
    let step = 1.0 / lip;

    let fista = |upper: &[f64], init: Option<&[f64]>, max_iter: usize, tol: f64| -> Vec<f64> {
        let mut gamma = match init {
            Some(g0) => g0
                .iter()
                .zip(upper.iter())
                .map(|(&v, &u)| v.clamp(0.0, u))
                .collect(),
            None => vec![0.0_f64; m],
        };
        let mut y = gamma.clone();
        let mut t = 1.0_f64;
        for it in 0..max_iter {
            let mut g_next = vec![0.0_f64; m];
            let mut max_diff = 0.0_f64;
            let mut max_g = 1.0_f64;
            let mut restart_dot = 0.0_f64;
            for i in 0..m {
                let hy = dot(&hess[i * m..(i + 1) * m], &y);
                let grad = hat_g[i] - hy;
                let gn = (y[i] + step * grad).clamp(0.0, upper[i]);
                let diff = gn - gamma[i];
                max_diff = max_diff.max(diff.abs());
                max_g = max_g.max(gn.abs());
                restart_dot += (y[i] - gn) * diff;
                g_next[i] = gn;
            }
            if (it + 1) % 10 == 0 && max_diff <= tol * max_g {
                gamma = g_next;
                break;
            }
            if restart_dot > 0.0 {
                t = 1.0;
                y = g_next.clone();
            } else {
                let t_next = 0.5 * (1.0 + (1.0 + 4.0 * t * t).sqrt());
                let beta = (t - 1.0) / t_next;
                for i in 0..m {
                    y[i] = g_next[i] + beta * (g_next[i] - gamma[i]);
                }
                t = t_next;
            }
            gamma = g_next;
        }
        gamma
    };

    let frob_norm = |gamma: &[f64]| -> f64 {
        let mut q = 0.0_f64;
        for i in 0..m {
            q += gamma[i] * dot(&hat_k[i * m..(i + 1) * m], gamma);
        }
        q.max(0.0).sqrt()
    };

    let make_upper = |tau: f64| -> Vec<f64> {
        input
            .constraints
            .iter()
            .map(|c| {
                if c.is_guard {
                    GUARD_CAP
                } else {
                    tau * c.weight
                }
            })
            .collect()
    };

    let cap_target = CAP_SAFETY * input.cap_abs;
    let unc_upper = vec![GUARD_CAP; m];
    let gamma_unc = fista(&unc_upper, None, 260, 1e-11);
    let norm_unc = frob_norm(&gamma_unc);

    let (mut gamma, trust_active, bisection_steps) = if norm_unc <= cap_target {
        (gamma_unc, false, 0)
    } else {
        let mut tau_hi = 1e-12_f64;
        for (i, c) in input.constraints.iter().enumerate() {
            if !c.is_guard {
                tau_hi = tau_hi.max((gamma_unc[i] / c.weight.max(1e-30)) * 1.05);
            }
        }
        let mut tau_lo = 0.0_f64;
        let mut gamma_lo = vec![0.0_f64; m];
        let mut gamma_hi = gamma_unc;
        for _ in 0..36 {
            let tau_mid = 0.5 * (tau_lo + tau_hi);
            let warm: Vec<f64> = gamma_lo
                .iter()
                .zip(gamma_hi.iter())
                .map(|(&a, &b)| 0.5 * (a + b))
                .collect();
            let gm = fista(&make_upper(tau_mid), Some(&warm), 90, 1e-10);
            if frob_norm(&gm) <= cap_target {
                tau_lo = tau_mid;
                gamma_lo = gm;
            } else {
                tau_hi = tau_mid;
                gamma_hi = gm;
            }
        }
        let g = fista(&make_upper(tau_lo), Some(&gamma_lo), 240, 1e-11);
        (g, true, 36)
    };

    let fn_cur = frob_norm(&gamma);
    if fn_cur > input.cap_abs * (1.0 - 1e-6) {
        let s = cap_target / fn_cur.max(1e-30);
        for g in &mut gamma {
            *g *= s;
        }
    }

    let mut delta_w = vec![vec![0.0_f64; d]; p];
    for i in 0..m {
        let coeff = gamma[i] / scale[i];
        if coeff == 0.0 {
            continue;
        }
        let v = &input.constraints[i].v_out;
        let q = &input.constraints[i].q_tilde;
        for r in 0..p {
            let cv = coeff * v[r];
            for c in 0..d {
                delta_w[r][c] += cv * q[c];
            }
        }
    }
    let norm_sq: f64 = delta_w.iter().flat_map(|r| r.iter()).map(|&v| v * v).sum();
    Ok(QpSolution {
        delta_w,
        frobenius_norm: norm_sq.sqrt(),
        trust_region_active: trust_active,
        bisection_steps,
        optimizer_updates: 0,
        teacher_calls: 0,
    })
}

/// Solve a batch of independent QP instances (e.g., 8-fold CV folds or candidate slots)
/// in parallel across all CPU cores via `rayon` with zero GIL overhead.
pub fn solve_box_dual_qp_batch(inputs: &[QpInput]) -> Result<Vec<QpSolution>> {
    inputs.par_iter().map(solve_box_dual_qp).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nullspace_projection_is_exact_and_qp_respects_trust_region() {
        let solo = vec![vec![1.0, 0.0, 0.0, 0.0], vec![0.0, 1.0, 0.0, 0.0]];
        let basis = orthonormal_basis(&solo, 1e-6, 4);
        assert_eq!(basis.len(), 2);
        let q = project_null(&[3.0, -2.0, 1.0, 0.5], &basis);
        assert!(dot(&q, &solo[0]).abs() < 1e-14);
        assert!(dot(&q, &solo[1]).abs() < 1e-14);

        let sol = solve_box_dual_qp(&QpInput {
            constraints: vec![QpConstraint {
                q_tilde: q.clone(),
                v_out: vec![1.0, 0.0],
                gap: 0.5,
                weight: 1.5,
                is_guard: false,
            }],
            cap_abs: 0.1,
        })
        .unwrap();
        assert!(sol.frobenius_norm <= 0.1 + 1e-9);
        assert!(sol.trust_region_active);
        assert_eq!(sol.optimizer_updates, 0);
        assert_eq!(sol.teacher_calls, 0);
        // Delta W stays strictly orthogonal to solo anchors!
        assert!(dot(&sol.delta_w[0], &solo[0]).abs() < 1e-14);
        assert!(dot(&sol.delta_w[0], &solo[1]).abs() < 1e-14);
    }
}
