//! Dependency-free pure-Rust `f64` low-rank linear algebra & Sinkhorn-Knopp LoRA weight surgery.
//!
//! Functional Core (zero external BLAS, zero unsafe, zero I/O):
//! - Dense [`Mat64`] with checked dimensions, finiteness invariants, and bounded capacities.
//! - Re-orthogonalized thin Modified Gram-Schmidt QR ([`thin_qr`]) with pigeonhole orthonormal
//!   completion for exact rank-deficient / duplicate-adapter stability (`||Q^T Q - I|| < 1e-14`).
//! - Symmetric Jacobi eigendecomposition ([`symmetric_jacobi_eigen`]) and one-sided Jacobi SVD
//!   ([`svd_small`]) on small `(r, r)` core matrices without squaring condition numbers.
//! - Exact `O((out + in) * r^2)` low-rank Frobenius inner product ([`low_rank_inner_product`]),
//!   exact thin SVD of factored LoRA updates ([`low_rank_svd`]), and balanced rank-`out_rank`
//!   re-factorization ([`factor_svd_to_lora`]).
//! - Clean-room Birkhoff polytope Sinkhorn-Knopp doubly-stochastic projection
//!   ([`sinkhorn_doubly_stochastic`]) and spectral LoRA consolidation
//!   ([`sinkhorn_svd_merge_adapters`]).

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Bounded maximum number of scalar elements in a single [`Mat64`] (64 Mi floats = 512 MiB).
pub const MAX_MAT_ELEMS: usize = 64 * 1024 * 1024;

/// Bounded maximum number of adapters consolidated in a single Sinkhorn merge call.
pub const MAX_SINKHORN_ADAPTERS: usize = 1024;

/// Bounded maximum number of Sinkhorn-Knopp iterations.
pub const MAX_SINKHORN_ITERS: usize = 10_000;

/// Bounded maximum number of Jacobi sweeps for eigendecomposition / SVD convergence.
pub const MAX_JACOBI_SWEEPS: usize = 128;

/// Fail-closed typed error for algebraic LoRA weight surgery.
#[derive(Debug, Error)]
pub enum WeightSurgeryError {
    #[error(
        "E_INVALID_SHAPE: {name} shape ({rows}x{cols}) expects {expected_len} elements, got {actual_len}"
    )]
    InvalidShape {
        name: String,
        rows: usize,
        cols: usize,
        expected_len: usize,
        actual_len: usize,
    },

    #[error("E_NON_FINITE_WEIGHT: {name} contains NaN or Inf")]
    NonFiniteWeight { name: String },

    #[error("E_RANK_MISMATCH: lora_b cols ({b_cols}) != lora_a rows ({a_rows})")]
    RankMismatch { b_cols: usize, a_rows: usize },

    #[error("E_SHAPE_MISMATCH: {context}: expected {expected:?}, got {actual:?}")]
    ShapeMismatch {
        context: String,
        expected: (usize, usize),
        actual: (usize, usize),
    },

    #[error("E_INVALID_RANK: out_rank must be >= 1, got {out_rank}")]
    InvalidRank { out_rank: usize },

    #[error("E_SINKHORN_SHAPE: expected non-empty square matrix, got ({rows}x{cols})")]
    SinkhornShape { rows: usize, cols: usize },

    #[error("E_SINKHORN_ITERS: iters must be in 1..={MAX_SINKHORN_ITERS}, got {iters}")]
    SinkhornIters { iters: usize },

    #[error("E_SINKHORN_EPS: eps must be finite and > 0, got {eps}")]
    SinkhornEps { eps: f64 },

    #[error("E_SINKHORN_EMPTY: need >= 1 LoRA adapter to merge")]
    SinkhornEmpty,

    #[error("E_WEIGHT_COUNT: prior_weights len ({weights}) != adapters len ({adapters})")]
    WeightCountMismatch { weights: usize, adapters: usize },

    #[error("E_WEIGHT_SUM_ZERO: adapter prior weights sum to <= eps")]
    WeightSumZero,

    #[error("E_CAPACITY_EXCEEDED: {kind} exceeded bound {limit}")]
    CapacityExceeded { kind: &'static str, limit: usize },

    #[error("E_CONVERGENCE_FAILED: {algorithm} failed to converge in {max_sweeps} sweeps")]
    ConvergenceFailed {
        algorithm: &'static str,
        max_sweeps: usize,
    },
}

impl WeightSurgeryError {
    /// Stable machine-readable error code matching `lora_weight_surgery.py`.
    #[must_use]
    pub const fn code(&self) -> &'static str {
        match self {
            WeightSurgeryError::InvalidShape { .. } => "E_INVALID_SHAPE",
            WeightSurgeryError::NonFiniteWeight { .. } => "E_NON_FINITE_WEIGHT",
            WeightSurgeryError::RankMismatch { .. } => "E_RANK_MISMATCH",
            WeightSurgeryError::ShapeMismatch { .. } => "E_SHAPE_MISMATCH",
            WeightSurgeryError::InvalidRank { .. } => "E_INVALID_RANK",
            WeightSurgeryError::SinkhornShape { .. } => "E_SINKHORN_SHAPE",
            WeightSurgeryError::SinkhornIters { .. } => "E_SINKHORN_ITERS",
            WeightSurgeryError::SinkhornEps { .. } => "E_SINKHORN_EPS",
            WeightSurgeryError::SinkhornEmpty => "E_SINKHORN_EMPTY",
            WeightSurgeryError::WeightCountMismatch { .. } => "E_WEIGHT_COUNT",
            WeightSurgeryError::WeightSumZero => "E_WEIGHT_SUM_ZERO",
            WeightSurgeryError::CapacityExceeded { .. } => "E_CAPACITY_EXCEEDED",
            WeightSurgeryError::ConvergenceFailed { .. } => "E_CONVERGENCE_FAILED",
        }
    }
}

/// Row-major dense `f64` matrix with checked shape, finite entries, and bounded capacity.
#[derive(Debug, Clone, PartialEq)]
pub struct Mat64 {
    rows: usize,
    cols: usize,
    data: Vec<f64>,
}

impl Mat64 {
    /// Allocate a zero-filled `(rows, cols)` matrix.
    pub fn zeros(rows: usize, cols: usize) -> Result<Self, WeightSurgeryError> {
        let len = checked_elems(rows, cols)?;
        Ok(Self {
            rows,
            cols,
            data: vec![0.0_f64; len],
        })
    }

    /// Construct a `(rows, cols)` matrix from row-major data, rejecting NaN/Inf and shape mismatches.
    pub fn from_row_major(
        name: &str,
        rows: usize,
        cols: usize,
        data: Vec<f64>,
    ) -> Result<Self, WeightSurgeryError> {
        let expected_len = checked_elems(rows, cols)?;
        if data.len() != expected_len {
            return Err(WeightSurgeryError::InvalidShape {
                name: name.to_string(),
                rows,
                cols,
                expected_len,
                actual_len: data.len(),
            });
        }
        if !data.iter().all(|v| v.is_finite()) {
            return Err(WeightSurgeryError::NonFiniteWeight {
                name: name.to_string(),
            });
        }
        Ok(Self { rows, cols, data })
    }

    /// Construct an `n x n` identity matrix.
    pub fn identity(n: usize) -> Result<Self, WeightSurgeryError> {
        let mut m = Self::zeros(n, n)?;
        for i in 0..n {
            m.set_unchecked_in_bounds(i, i, 1.0);
        }
        Ok(m)
    }

    /// Number of rows.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns.
    #[must_use]
    pub const fn cols(&self) -> usize {
        self.cols
    }

    /// `(rows, cols)` shape tuple.
    #[must_use]
    pub const fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Underlying row-major slice.
    #[must_use]
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    /// Safe element getter.
    #[must_use]
    pub fn get(&self, r: usize, c: usize) -> Option<f64> {
        if r < self.rows && c < self.cols {
            self.data.get(r * self.cols + c).copied()
        } else {
            None
        }
    }

    /// Safe element setter; returns `false` if `(r, c)` is out of bounds or `v` is non-finite.
    pub fn set(&mut self, r: usize, c: usize, v: f64) -> bool {
        if r < self.rows
            && c < self.cols
            && v.is_finite()
            && let Some(slot) = self.data.get_mut(r * self.cols + c)
        {
            *slot = v;
            return true;
        }
        false
    }

    #[inline]
    fn get_in_bounds(&self, r: usize, c: usize) -> f64 {
        self.data.get(r * self.cols + c).copied().unwrap_or(0.0)
    }

    #[inline]
    fn set_unchecked_in_bounds(&mut self, r: usize, c: usize, v: f64) {
        if let Some(slot) = self.data.get_mut(r * self.cols + c) {
            *slot = v;
        }
    }

    /// Matrix transpose `A^T`.
    pub fn transpose(&self) -> Result<Self, WeightSurgeryError> {
        let mut out = Self::zeros(self.cols, self.rows)?;
        for r in 0..self.rows {
            let row_off = r * self.cols;
            for c in 0..self.cols {
                let v = self.data.get(row_off + c).copied().unwrap_or(0.0);
                out.set_unchecked_in_bounds(c, r, v);
            }
        }
        Ok(out)
    }

    /// Dense matrix multiplication `self @ rhs`.
    pub fn matmul(&self, rhs: &Self) -> Result<Self, WeightSurgeryError> {
        if self.cols != rhs.rows {
            return Err(WeightSurgeryError::ShapeMismatch {
                context: "matmul".to_string(),
                expected: (self.cols, rhs.cols),
                actual: (rhs.rows, rhs.cols),
            });
        }
        let m = self.rows;
        let k = self.cols;
        let n = rhs.cols;
        let mut out = Self::zeros(m, n)?;
        for i in 0..m {
            let a_row = i * k;
            let c_row = i * n;
            for p in 0..k {
                let a_ip = self.data.get(a_row + p).copied().unwrap_or(0.0);
                if a_ip == 0.0 {
                    continue;
                }
                let b_row = p * n;
                for j in 0..n {
                    let b_pj = rhs.data.get(b_row + j).copied().unwrap_or(0.0);
                    if let Some(slot) = out.data.get_mut(c_row + j) {
                        *slot += a_ip * b_pj;
                    }
                }
            }
        }
        Ok(out)
    }

    /// Multiply every entry by a finite scalar `factor`.
    pub fn scale(&self, factor: f64) -> Result<Self, WeightSurgeryError> {
        if !factor.is_finite() {
            return Err(WeightSurgeryError::NonFiniteWeight {
                name: "scale_factor".to_string(),
            });
        }
        let data: Vec<f64> = self.data.iter().map(|&v| v * factor).collect();
        Self::from_row_major("scaled_mat", self.rows, self.cols, data)
    }

    /// Exact Frobenius norm `||A||_F`.
    #[must_use]
    pub fn frobenius_norm(&self) -> f64 {
        self.data.iter().map(|&v| v * v).sum::<f64>().sqrt()
    }

    /// Maximum element-wise absolute difference `max |A_ij - B_ij|`.
    pub fn max_abs_diff(&self, other: &Self) -> Result<f64, WeightSurgeryError> {
        if self.shape() != other.shape() {
            return Err(WeightSurgeryError::ShapeMismatch {
                context: "max_abs_diff".to_string(),
                expected: self.shape(),
                actual: other.shape(),
            });
        }
        let mut max_d = 0.0_f64;
        for (&a, &b) in self.data.iter().zip(other.data.iter()) {
            let d = (a - b).abs();
            if d > max_d {
                max_d = d;
            }
        }
        Ok(max_d)
    }

    /// Horizontally concatenate matrices with equal row counts (`axis = 1`).
    pub fn hstack(mats: &[&Self]) -> Result<Self, WeightSurgeryError> {
        let Some(first) = mats.first() else {
            return Err(WeightSurgeryError::SinkhornEmpty);
        };
        let rows = first.rows;
        let mut total_cols = 0usize;
        for m in mats {
            if m.rows != rows {
                return Err(WeightSurgeryError::ShapeMismatch {
                    context: "hstack".to_string(),
                    expected: (rows, m.cols),
                    actual: m.shape(),
                });
            }
            total_cols =
                total_cols
                    .checked_add(m.cols)
                    .ok_or(WeightSurgeryError::CapacityExceeded {
                        kind: "hstack_cols",
                        limit: MAX_MAT_ELEMS,
                    })?;
        }
        let mut out = Self::zeros(rows, total_cols)?;
        let mut col_off = 0usize;
        for m in mats {
            for r in 0..rows {
                for c in 0..m.cols {
                    out.set_unchecked_in_bounds(r, col_off + c, m.get_in_bounds(r, c));
                }
            }
            col_off += m.cols;
        }
        Ok(out)
    }

    /// Vertically concatenate matrices with equal column counts (`axis = 0`).
    pub fn vstack(mats: &[&Self]) -> Result<Self, WeightSurgeryError> {
        let Some(first) = mats.first() else {
            return Err(WeightSurgeryError::SinkhornEmpty);
        };
        let cols = first.cols;
        let mut total_rows = 0usize;
        for m in mats {
            if m.cols != cols {
                return Err(WeightSurgeryError::ShapeMismatch {
                    context: "vstack".to_string(),
                    expected: (m.rows, cols),
                    actual: m.shape(),
                });
            }
            total_rows =
                total_rows
                    .checked_add(m.rows)
                    .ok_or(WeightSurgeryError::CapacityExceeded {
                        kind: "vstack_rows",
                        limit: MAX_MAT_ELEMS,
                    })?;
        }
        let len = checked_elems(total_rows, cols)?;
        let mut data = Vec::with_capacity(len);
        for m in mats {
            data.extend_from_slice(&m.data);
        }
        Ok(Self {
            rows: total_rows,
            cols,
            data,
        })
    }
}

fn checked_elems(rows: usize, cols: usize) -> Result<usize, WeightSurgeryError> {
    let len = rows
        .checked_mul(cols)
        .ok_or(WeightSurgeryError::CapacityExceeded {
            kind: "mat_elements",
            limit: MAX_MAT_ELEMS,
        })?;
    if len > MAX_MAT_ELEMS {
        return Err(WeightSurgeryError::CapacityExceeded {
            kind: "mat_elements",
            limit: MAX_MAT_ELEMS,
        });
    }
    Ok(len)
}

/// Thin SVD decomposition `M = U @ diag(S) @ Vt` with descending non-negative singular values.
#[derive(Debug, Clone, PartialEq)]
pub struct ThinSvd {
    pub u: Mat64,
    pub s: Vec<f64>,
    pub vt: Mat64,
}

/// Validated PEFT LoRA low-rank pair `(lora_a: [r, in], lora_b: [out, r])` representing `dW = B @ A`.
#[derive(Debug, Clone, PartialEq)]
pub struct LoraPair {
    pub lora_a: Mat64,
    pub lora_b: Mat64,
}

impl LoraPair {
    /// Construct a validated LoRA pair verifying `lora_b.cols() == lora_a.rows()`.
    pub fn new(lora_a: Mat64, lora_b: Mat64) -> Result<Self, WeightSurgeryError> {
        if lora_b.cols() != lora_a.rows() {
            return Err(WeightSurgeryError::RankMismatch {
                b_cols: lora_b.cols(),
                a_rows: lora_a.rows(),
            });
        }
        Ok(Self { lora_a, lora_b })
    }

    /// Adapter rank `r`.
    #[must_use]
    pub const fn rank(&self) -> usize {
        self.lora_a.rows()
    }

    /// Output dimension `out_dim`.
    #[must_use]
    pub const fn out_dim(&self) -> usize {
        self.lora_b.rows()
    }

    /// Input dimension `in_dim`.
    #[must_use]
    pub const fn in_dim(&self) -> usize {
        self.lora_a.cols()
    }
}

/// Diagnostics returned by [`sinkhorn_svd_merge_adapters`], JSON-compatible with `lora_weight_surgery.py`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SinkhornMergeDiagnostics {
    pub n_adapters: usize,
    pub out_rank: usize,
    pub sinkhorn_iters: usize,
    pub effective_weights: Vec<f64>,
    pub max_row_col_err: f64,
    pub rank_energy_retained: f64,
    pub merged_norm: f64,
}

// ---------------------------------------------------------------------------
// Thin Modified Gram-Schmidt QR + Jacobi Eigendecomposition / One-Sided SVD
// ---------------------------------------------------------------------------

/// Find a unit vector in `R^m` orthogonal to existing orthonormal basis columns `q_cols` (`len < m`).
fn complete_orthonormal_column(m: usize, q_cols: &[Vec<f64>]) -> Vec<f64> {
    let mut best_p = 0usize;
    let mut best_proj_sq = f64::INFINITY;
    for p in 0..m {
        let mut proj_sq = 0.0_f64;
        for col in q_cols {
            let v = col.get(p).copied().unwrap_or(0.0);
            proj_sq += v * v;
        }
        if proj_sq < best_proj_sq {
            best_proj_sq = proj_sq;
            best_p = p;
        }
    }
    let mut v = vec![0.0_f64; m];
    if let Some(slot) = v.get_mut(best_p) {
        *slot = 1.0;
    }
    for _ in 0..2 {
        for q in q_cols {
            let c: f64 = v.iter().zip(q.iter()).map(|(&vi, &qi)| vi * qi).sum();
            for (vi, &qi) in v.iter_mut().zip(q.iter()) {
                *vi -= c * qi;
            }
        }
    }
    let norm = v.iter().map(|&x| x * x).sum::<f64>().sqrt();
    if norm > 0.0 {
        for x in &mut v {
            *x /= norm;
        }
    }
    v
}

/// Re-orthogonalized thin Modified Gram-Schmidt QR decomposition `A = Q @ R`.
///
/// For `A` of shape `(m, n)` with `k = min(m, n)`, produces `Q: (m, k)` with orthonormal columns
/// (`||Q^T Q - I_k|| < 1e-14`, even on exact duplicate or zero columns via pigeonhole completion)
/// and upper-triangular `R: (k, n)` such that `Q @ R == A`.
pub fn thin_qr(mat: &Mat64) -> Result<(Mat64, Mat64), WeightSurgeryError> {
    let m = mat.rows();
    let n = mat.cols();
    let k = m.min(n);
    let mut q_cols: Vec<Vec<f64>> = Vec::with_capacity(k);
    let mut r = Mat64::zeros(k, n)?;

    for j in 0..k {
        let mut v = Vec::with_capacity(m);
        for row in 0..m {
            v.push(mat.get_in_bounds(row, j));
        }
        let orig_norm = v.iter().map(|&x| x * x).sum::<f64>().sqrt();

        // Two passes of Modified Gram-Schmidt for full float64 orthogonality.
        for _ in 0..2 {
            for (i, q_i) in q_cols.iter().enumerate() {
                let c: f64 = v.iter().zip(q_i.iter()).map(|(&vi, &qi)| vi * qi).sum();
                let prev = r.get_in_bounds(i, j);
                r.set_unchecked_in_bounds(i, j, prev + c);
                for (vi, &qi) in v.iter_mut().zip(q_i.iter()) {
                    *vi -= c * qi;
                }
            }
        }

        let norm = v.iter().map(|&x| x * x).sum::<f64>().sqrt();
        let tol = 1e-14 * orig_norm.max(1e-300);
        if norm > tol && norm.is_finite() {
            r.set_unchecked_in_bounds(j, j, norm);
            for x in &mut v {
                *x /= norm;
            }
            q_cols.push(v);
        } else {
            r.set_unchecked_in_bounds(j, j, 0.0);
            let completed = complete_orthonormal_column(m, &q_cols);
            q_cols.push(completed);
        }
    }

    // Remaining columns l in k..n when m < n (Q spans R^m completely).
    for l in k..n {
        for (i, q_i) in q_cols.iter().enumerate() {
            let mut dot = 0.0_f64;
            for (row, &qi) in q_i.iter().enumerate() {
                dot += qi * mat.get_in_bounds(row, l);
            }
            r.set_unchecked_in_bounds(i, l, dot);
        }
    }

    let mut q = Mat64::zeros(m, k)?;
    for (col_idx, col) in q_cols.iter().enumerate() {
        for (row, &val) in col.iter().enumerate() {
            q.set_unchecked_in_bounds(row, col_idx, val);
        }
    }

    Ok((q, r))
}

fn symmetrize_matrix(mat: &Mat64) -> Result<(Mat64, f64), WeightSurgeryError> {
    let n = mat.rows();
    let mut a = Mat64::zeros(n, n)?;
    let mut diag_scale = 0.0_f64;
    for i in 0..n {
        for j in 0..n {
            let sym = 0.5 * (mat.get_in_bounds(i, j) + mat.get_in_bounds(j, i));
            a.set_unchecked_in_bounds(i, j, sym);
            if sym.abs() > diag_scale {
                diag_scale = sym.abs();
            }
        }
    }
    Ok((a, diag_scale))
}

fn apply_jacobi_eigen_rotation(a: &mut Mat64, v: &mut Mat64, p: usize, q: usize, apq: f64) {
    let n = a.rows();
    let app = a.get_in_bounds(p, p);
    let aqq = a.get_in_bounds(q, q);
    let tau = (aqq - app) / (2.0 * apq);
    let t = if tau >= 0.0 {
        1.0 / (tau + (1.0 + tau * tau).sqrt())
    } else {
        -1.0 / (-tau + (1.0 + tau * tau).sqrt())
    };
    let c = 1.0 / (1.0 + t * t).sqrt();
    let s = t * c;

    a.set_unchecked_in_bounds(p, p, app - t * apq);
    a.set_unchecked_in_bounds(q, q, aqq + t * apq);
    a.set_unchecked_in_bounds(p, q, 0.0);
    a.set_unchecked_in_bounds(q, p, 0.0);

    for r in 0..n {
        if r != p && r != q {
            let arp = a.get_in_bounds(r, p);
            let arq = a.get_in_bounds(r, q);
            let nrp = c * arp - s * arq;
            let nrq = s * arp + c * arq;
            a.set_unchecked_in_bounds(r, p, nrp);
            a.set_unchecked_in_bounds(p, r, nrp);
            a.set_unchecked_in_bounds(r, q, nrq);
            a.set_unchecked_in_bounds(q, r, nrq);
        }
        let vrp = v.get_in_bounds(r, p);
        let vrq = v.get_in_bounds(r, q);
        v.set_unchecked_in_bounds(r, p, c * vrp - s * vrq);
        v.set_unchecked_in_bounds(r, q, s * vrp + c * vrq);
    }
}

fn assemble_sorted_eigen(a: &Mat64, v: &Mat64) -> Result<(Vec<f64>, Mat64), WeightSurgeryError> {
    let n = a.rows();
    let mut order: Vec<(usize, f64)> = (0..n).map(|i| (i, a.get_in_bounds(i, i))).collect();
    order.sort_by(|x, y| y.1.total_cmp(&x.1).then_with(|| x.0.cmp(&y.0)));

    let mut eigvals = Vec::with_capacity(n);
    let mut eigvecs = Mat64::zeros(n, n)?;
    for (new_col, &(old_col, val)) in order.iter().enumerate() {
        eigvals.push(val);
        for r in 0..n {
            eigvecs.set_unchecked_in_bounds(r, new_col, v.get_in_bounds(r, old_col));
        }
    }
    Ok((eigvals, eigvecs))
}

/// Cyclic symmetric Jacobi eigendecomposition `A = V diag(lambda) V^T` for a real symmetric `n x n` matrix.
///
/// Returns `(eigenvalues_desc, eigenvectors_cols)` sorted in descending order of eigenvalue.
pub fn symmetric_jacobi_eigen(mat: &Mat64) -> Result<(Vec<f64>, Mat64), WeightSurgeryError> {
    let n = mat.rows();
    if n != mat.cols() {
        return Err(WeightSurgeryError::SinkhornShape {
            rows: mat.rows(),
            cols: mat.cols(),
        });
    }
    if n == 0 {
        return Ok((Vec::new(), Mat64::zeros(0, 0)?));
    }

    let (mut a, diag_scale) = symmetrize_matrix(mat)?;
    let mut v = Mat64::identity(n)?;
    let tol = 1e-15 * diag_scale.max(1e-300);

    let mut converged = n <= 1;
    for _sweep in 0..MAX_JACOBI_SWEEPS {
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a.get_in_bounds(p, q);
                if apq.abs() > max_off {
                    max_off = apq.abs();
                }
                if apq.abs() > tol {
                    apply_jacobi_eigen_rotation(&mut a, &mut v, p, q, apq);
                }
            }
        }
        if max_off <= tol {
            converged = true;
            break;
        }
    }

    if !converged {
        return Err(WeightSurgeryError::ConvergenceFailed {
            algorithm: "symmetric_jacobi_eigen",
            max_sweeps: MAX_JACOBI_SWEEPS,
        });
    }
    assemble_sorted_eigen(&a, &v)
}

/// Exact thin SVD `M = U @ diag(S) @ Vt` of a small dense matrix via one-sided Jacobi rotations.
///
/// Works directly on columns of `M` (avoiding `M^T M` condition-number squaring), guarantees
/// orthonormal `U` (`m x k`) and `Vt` (`k x n`) even for zero or rank-deficient matrices,
/// with `k = min(m, n)` and singular values sorted in descending order.
pub fn svd_small(mat: &Mat64) -> Result<ThinSvd, WeightSurgeryError> {
    let m = mat.rows();
    let n = mat.cols();
    if m == 0 || n == 0 {
        return Ok(ThinSvd {
            u: Mat64::zeros(m, 0)?,
            s: Vec::new(),
            vt: Mat64::zeros(0, n)?,
        });
    }
    if m < n {
        // Transpose so rows >= cols, compute M^T = U' S Vt', then M = (Vt')^T S (U')^T.
        let mt = mat.transpose()?;
        let svd_t = svd_small_tall(&mt)?;
        let u = svd_t.vt.transpose()?;
        let vt = svd_t.u.transpose()?;
        return Ok(ThinSvd { u, s: svd_t.s, vt });
    }
    svd_small_tall(mat)
}

fn rotate_svd_column_pair(
    b_cols: &mut [Vec<f64>],
    v_cols: &mut [Vec<f64>],
    p: usize,
    q: usize,
) -> f64 {
    let (left_b, right_b) = b_cols.split_at_mut(q);
    let col_bp = &mut left_b[p];
    let col_bq = &mut right_b[0];

    let mut alpha = 0.0_f64;
    let mut beta = 0.0_f64;
    let mut gamma = 0.0_f64;
    for (&bp, &bq) in col_bp.iter().zip(col_bq.iter()) {
        alpha += bp * bp;
        beta += bq * bq;
        gamma += bp * bq;
    }
    let denom = alpha.sqrt() * beta.sqrt();
    if denom <= 1e-300 || !denom.is_finite() {
        return 0.0;
    }
    let cos_pq = gamma.abs() / denom;
    if cos_pq <= 1e-14 {
        return cos_pq;
    }
    let zeta = (beta - alpha) / (2.0 * gamma);
    let t = if zeta >= 0.0 {
        1.0 / (zeta + (1.0 + zeta * zeta).sqrt())
    } else {
        -1.0 / (-zeta + (1.0 + zeta * zeta).sqrt())
    };
    let c = 1.0 / (1.0 + t * t).sqrt();
    let s = t * c;

    for (bp, bq) in col_bp.iter_mut().zip(col_bq.iter_mut()) {
        let old_p = *bp;
        let old_q = *bq;
        *bp = c * old_p - s * old_q;
        *bq = s * old_p + c * old_q;
    }
    let (left_v, right_v) = v_cols.split_at_mut(q);
    for (vp, vq) in left_v[p].iter_mut().zip(right_v[0].iter_mut()) {
        let old_p = *vp;
        let old_q = *vq;
        *vp = c * old_p - s * old_q;
        *vq = s * old_p + c * old_q;
    }
    cos_pq
}

fn assemble_sorted_svd(
    m: usize,
    b_cols: &[Vec<f64>],
    v_cols: &[Vec<f64>],
) -> Result<ThinSvd, WeightSurgeryError> {
    let n = b_cols.len();
    let mut indexed: Vec<(usize, f64)> = b_cols
        .iter()
        .enumerate()
        .map(|(j, col)| (j, col.iter().map(|&x| x * x).sum::<f64>().sqrt()))
        .collect();
    indexed.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let max_sigma = indexed.first().map_or(0.0, |&(_, s)| s);
    let zero_tol = 1e-14 * max_sigma.max(1e-300);

    let mut u_cols: Vec<Vec<f64>> = Vec::with_capacity(n);
    let mut s_out = Vec::with_capacity(n);
    let mut vt = Mat64::zeros(n, n)?;

    for (new_idx, &(old_idx, sigma)) in indexed.iter().enumerate() {
        for (r, &val) in v_cols[old_idx].iter().enumerate() {
            vt.set_unchecked_in_bounds(new_idx, r, val);
        }
        if sigma > zero_tol {
            let mut u_col: Vec<f64> = b_cols[old_idx].iter().map(|&x| x / sigma).collect();
            for prev in &u_cols {
                let proj: f64 = u_col.iter().zip(prev.iter()).map(|(&a, &b)| a * b).sum();
                for (ui, &pi) in u_col.iter_mut().zip(prev.iter()) {
                    *ui -= proj * pi;
                }
            }
            let un = u_col.iter().map(|&x| x * x).sum::<f64>().sqrt();
            if un > 0.0 {
                for x in &mut u_col {
                    *x /= un;
                }
            }
            u_cols.push(u_col);
            s_out.push(sigma);
        } else {
            u_cols.push(complete_orthonormal_column(m, &u_cols));
            s_out.push(0.0);
        }
    }

    let mut u = Mat64::zeros(m, n)?;
    for (c, col) in u_cols.iter().enumerate() {
        for (r, &val) in col.iter().enumerate() {
            u.set_unchecked_in_bounds(r, c, val);
        }
    }

    Ok(ThinSvd { u, s: s_out, vt })
}

fn svd_small_tall(mat: &Mat64) -> Result<ThinSvd, WeightSurgeryError> {
    let m = mat.rows();
    let n = mat.cols();
    let mut b_cols: Vec<Vec<f64>> = (0..n)
        .map(|c| (0..m).map(|r| mat.get_in_bounds(r, c)).collect())
        .collect();
    let mut v_cols: Vec<Vec<f64>> = (0..n)
        .map(|c| {
            let mut col = vec![0.0_f64; n];
            if let Some(slot) = col.get_mut(c) {
                *slot = 1.0;
            }
            col
        })
        .collect();

    let mut converged = n <= 1;
    for _sweep in 0..MAX_JACOBI_SWEEPS {
        let mut max_cos = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                max_cos = max_cos.max(rotate_svd_column_pair(&mut b_cols, &mut v_cols, p, q));
            }
        }
        if max_cos <= 1e-14 {
            converged = true;
            break;
        }
    }

    if !converged {
        return Err(WeightSurgeryError::ConvergenceFailed {
            algorithm: "one_sided_jacobi_svd",
            max_sweeps: MAX_JACOBI_SWEEPS,
        });
    }

    assemble_sorted_svd(m, &b_cols, &v_cols)
}

/// Top singular value (spectral / operator 2-norm) of a small dense matrix.
pub fn spectral_norm_small(mat: &Mat64) -> Result<f64, WeightSurgeryError> {
    let svd = svd_small(mat)?;
    Ok(svd.s.first().copied().unwrap_or(0.0))
}

// ---------------------------------------------------------------------------
// Exact O((out + in) * r^2) Low-Rank LoRA Algebra & Sinkhorn Consolidation
// ---------------------------------------------------------------------------

/// Compute exact thin SVD `(U, S, Vt)` of `B @ A` in `O((out + in) * r^2)` via QR reduction.
pub fn low_rank_svd(lora_a: &Mat64, lora_b: &Mat64) -> Result<ThinSvd, WeightSurgeryError> {
    if lora_b.cols() != lora_a.rows() {
        return Err(WeightSurgeryError::RankMismatch {
            b_cols: lora_b.cols(),
            a_rows: lora_a.rows(),
        });
    }
    let (qb, rb) = thin_qr(lora_b)?;
    let at = lora_a.transpose()?;
    let (qa, ra) = thin_qr(&at)?;
    let ra_t = ra.transpose()?;
    let core = rb.matmul(&ra_t)?;
    let core_svd = svd_small(&core)?;
    let u = qb.matmul(&core_svd.u)?;
    let qa_t = qa.transpose()?;
    let vt = core_svd.vt.matmul(&qa_t)?;
    Ok(ThinSvd {
        u,
        s: core_svd.s,
        vt,
    })
}

/// Exact Frobenius inner product `<B1 A1, B2 A2>_F = tr((B1^T B2)(A2 A1^T))` in `O((out + in) * r^2)`.
pub fn low_rank_inner_product(
    a1: &Mat64,
    b1: &Mat64,
    a2: &Mat64,
    b2: &Mat64,
) -> Result<f64, WeightSurgeryError> {
    if b1.cols() != a1.rows() {
        return Err(WeightSurgeryError::RankMismatch {
            b_cols: b1.cols(),
            a_rows: a1.rows(),
        });
    }
    if b2.cols() != a2.rows() {
        return Err(WeightSurgeryError::RankMismatch {
            b_cols: b2.cols(),
            a_rows: a2.rows(),
        });
    }
    if b1.rows() != b2.rows() || a1.cols() != a2.cols() {
        return Err(WeightSurgeryError::ShapeMismatch {
            context: "low_rank_inner_product".to_string(),
            expected: (b1.rows(), a1.cols()),
            actual: (b2.rows(), a2.cols()),
        });
    }
    let b1_t = b1.transpose()?;
    let btb = b1_t.matmul(b2)?; // (r1, r2)
    let a1_t = a1.transpose()?;
    let aat = a2.matmul(&a1_t)?; // (r2, r1)

    let r1 = btb.rows();
    let r2 = btb.cols();
    let mut sum = 0.0_f64;
    for i in 0..r1 {
        for j in 0..r2 {
            sum += btb.get_in_bounds(i, j) * aat.get_in_bounds(j, i);
        }
    }
    Ok(sum)
}

/// Stable effective rank `||S||_1^2 / ||S||_2^2` (participation ratio of singular values).
#[must_use]
pub fn effective_rank(singular_values: &[f64]) -> f64 {
    let s2: f64 = singular_values.iter().map(|&x| x * x).sum();
    if s2 <= 1e-24 {
        return 0.0;
    }
    let s1: f64 = singular_values.iter().map(|&x| x.abs()).sum();
    (s1 * s1) / s2
}

/// Balanced exact factorization `B = U_r sqrt(S_r)`, `A = sqrt(S_r) Vt_r`, zero-padded to `out_rank`.
pub fn factor_svd_to_lora(
    u: &Mat64,
    s: &[f64],
    vt: &Mat64,
    out_rank: usize,
) -> Result<LoraPair, WeightSurgeryError> {
    if out_rank < 1 {
        return Err(WeightSurgeryError::InvalidRank { out_rank });
    }
    if u.cols() != s.len() || vt.rows() != s.len() {
        return Err(WeightSurgeryError::ShapeMismatch {
            context: "factor_svd_to_lora".to_string(),
            expected: (s.len(), s.len()),
            actual: (u.cols(), vt.rows()),
        });
    }
    let out_dim = u.rows();
    let in_dim = vt.cols();
    let k = out_rank.min(s.len());

    let mut b_out = Mat64::zeros(out_dim, out_rank)?;
    let mut a_out = Mat64::zeros(out_rank, in_dim)?;

    for (idx, &sigma) in s.iter().enumerate().take(k) {
        let sqrt_s = sigma.max(0.0).sqrt();
        for r in 0..out_dim {
            b_out.set_unchecked_in_bounds(r, idx, u.get_in_bounds(r, idx) * sqrt_s);
        }
        for c in 0..in_dim {
            a_out.set_unchecked_in_bounds(idx, c, sqrt_s * vt.get_in_bounds(idx, c));
        }
    }

    LoraPair::new(a_out, b_out)
}

/// Clean-room Sinkhorn-Knopp projection onto the Birkhoff polytope of doubly-stochastic matrices.
///
/// Guarantees strictly positive entries with all row sums and column sums converging to `1.0`
/// (hence spectral norm `<= 1.0`), preventing cross-adapter norm explosion.
pub fn sinkhorn_doubly_stochastic(
    mat: &Mat64,
    iters: usize,
    eps: f64,
) -> Result<Mat64, WeightSurgeryError> {
    let n = mat.rows();
    if n == 0 || n != mat.cols() {
        return Err(WeightSurgeryError::SinkhornShape {
            rows: mat.rows(),
            cols: mat.cols(),
        });
    }
    if !(1..=MAX_SINKHORN_ITERS).contains(&iters) {
        return Err(WeightSurgeryError::SinkhornIters { iters });
    }
    if !eps.is_finite() || eps <= 0.0 {
        return Err(WeightSurgeryError::SinkhornEps { eps });
    }

    let mut p = Mat64::zeros(n, n)?;
    for r in 0..n {
        for c in 0..n {
            p.set_unchecked_in_bounds(r, c, mat.get_in_bounds(r, c).max(eps));
        }
    }

    for _ in 0..iters {
        // Row normalization
        for r in 0..n {
            let mut row_sum = 0.0_f64;
            for c in 0..n {
                row_sum += p.get_in_bounds(r, c);
            }
            let inv = 1.0 / row_sum.max(eps);
            for c in 0..n {
                let v = p.get_in_bounds(r, c) * inv;
                p.set_unchecked_in_bounds(r, c, v);
            }
        }
        // Column normalization
        for c in 0..n {
            let mut col_sum = 0.0_f64;
            for r in 0..n {
                col_sum += p.get_in_bounds(r, c);
            }
            let inv = 1.0 / col_sum.max(eps);
            for r in 0..n {
                let v = p.get_in_bounds(r, c) * inv;
                p.set_unchecked_in_bounds(r, c, v);
            }
        }
    }

    Ok(p)
}

#[must_use]
fn round_places(v: f64, scale: f64) -> f64 {
    let r = (v * scale).round() / scale;
    if r == 0.0 { 0.0 } else { r }
}

fn validate_adapters_and_norms(
    adapters: &[(&Mat64, &Mat64)],
) -> Result<Vec<f64>, WeightSurgeryError> {
    let mut norms = Vec::with_capacity(adapters.len());
    let mut expected_dims: Option<(usize, usize)> = None;
    for &(a, b) in adapters {
        if b.cols() != a.rows() {
            return Err(WeightSurgeryError::RankMismatch {
                b_cols: b.cols(),
                a_rows: a.rows(),
            });
        }
        let dims = (b.rows(), a.cols());
        match expected_dims {
            None => expected_dims = Some(dims),
            Some(exp) if exp != dims => {
                return Err(WeightSurgeryError::ShapeMismatch {
                    context: "sinkhorn_svd_merge_adapters".to_string(),
                    expected: exp,
                    actual: dims,
                });
            }
            Some(_) => {}
        }
        let ip = low_rank_inner_product(a, b, a, b)?;
        norms.push(ip.max(0.0).sqrt());
    }
    Ok(norms)
}

fn normalize_prior_weights(
    k_n: usize,
    prior_weights: Option<&[f64]>,
    eps: f64,
) -> Result<Vec<f64>, WeightSurgeryError> {
    match prior_weights {
        None => Ok(vec![1.0 / (k_n as f64); k_n]),
        Some(ws) => {
            if ws.len() != k_n {
                return Err(WeightSurgeryError::WeightCountMismatch {
                    weights: ws.len(),
                    adapters: k_n,
                });
            }
            if !ws.iter().all(|w| w.is_finite()) {
                return Err(WeightSurgeryError::NonFiniteWeight {
                    name: "prior_weights".to_string(),
                });
            }
            let clamped: Vec<f64> = ws.iter().map(|&w| w.max(0.0)).collect();
            let w_sum: f64 = clamped.iter().sum();
            if w_sum <= eps {
                return Err(WeightSurgeryError::WeightSumZero);
            }
            Ok(clamped.into_iter().map(|w| w / w_sum).collect())
        }
    }
}

fn build_cosine_affinity_matrix(
    adapters: &[(&Mat64, &Mat64)],
    norms: &[f64],
) -> Result<Mat64, WeightSurgeryError> {
    let k_n = adapters.len();
    let mut affinity = Mat64::zeros(k_n, k_n)?;
    for i in 0..k_n {
        affinity.set_unchecked_in_bounds(i, i, 2.0_f64.exp());
        for j in (i + 1)..k_n {
            let denom = norms[i] * norms[j];
            let cos = if denom > 1e-12 {
                let ip = low_rank_inner_product(
                    adapters[i].0,
                    adapters[i].1,
                    adapters[j].0,
                    adapters[j].1,
                )?;
                (ip / denom).clamp(-1.0, 1.0)
            } else {
                0.0
            };
            let aff = (2.0 * cos.abs()).exp();
            affinity.set_unchecked_in_bounds(i, j, aff);
            affinity.set_unchecked_in_bounds(j, i, aff);
        }
    }
    Ok(affinity)
}

fn compute_effective_weights(
    prior: &[f64],
    ds_mat: &Mat64,
    post_softcap: f64,
    eps: f64,
) -> Vec<f64> {
    let k_n = prior.len();
    let mut eff_w: Vec<f64> = (0..k_n)
        .map(|i| prior[i] * ds_mat.get_in_bounds(i, i))
        .collect();
    let denom1 = eff_w.iter().sum::<f64>().max(eps);
    for w in &mut eff_w {
        *w /= denom1;
    }
    if post_softcap > 0.0 {
        for w in &mut eff_w {
            *w = post_softcap * (*w / post_softcap).tanh();
        }
        let denom2 = eff_w.iter().sum::<f64>().max(eps);
        for w in &mut eff_w {
            *w /= denom2;
        }
    }
    eff_w
}

fn max_doubly_stochastic_err(ds_mat: &Mat64) -> f64 {
    let k_n = ds_mat.rows();
    let mut max_err = 0.0_f64;
    for r in 0..k_n {
        let mut rs = 0.0_f64;
        for c in 0..k_n {
            rs += ds_mat.get_in_bounds(r, c);
        }
        max_err = max_err.max((rs - 1.0).abs());
    }
    for c in 0..k_n {
        let mut cs = 0.0_f64;
        for r in 0..k_n {
            cs += ds_mat.get_in_bounds(r, c);
        }
        max_err = max_err.max((cs - 1.0).abs());
    }
    max_err
}

/// Non-expansive doubly-stochastic spectral LoRA consolidation via Sinkhorn-Knopp + thin-QR SVD.
///
/// 1. Computes the exact `K x K` pairwise `dW = B @ A` cosine affinity matrix in `O(K^2 (out+in) r^2)`.
/// 2. Projects `exp(2 * |cos|)` onto the Birkhoff polytope via [`sinkhorn_doubly_stochastic`] so
///    redundant/collinear adapters split mass off-diagonal (lower `diag(ds_mat)`) while unique
///    orthogonal specialists preserve high self-mass.
/// 3. Combines `prior_weights * diag(ds_mat)` with optional smooth `post_softcap` tanh cap.
/// 4. Refactors the weighted sum into an exact rank-`out_rank` PEFT LoRA `(A_out, B_out)` via
///    [`low_rank_svd`] + [`factor_svd_to_lora`].
pub fn sinkhorn_svd_merge_adapters(
    adapters: &[(&Mat64, &Mat64)],
    out_rank: usize,
    prior_weights: Option<&[f64]>,
    sinkhorn_iters: usize,
    post_softcap: f64,
    eps: f64,
) -> Result<(LoraPair, SinkhornMergeDiagnostics), WeightSurgeryError> {
    let k_n = adapters.len();
    if k_n == 0 {
        return Err(WeightSurgeryError::SinkhornEmpty);
    }
    if k_n > MAX_SINKHORN_ADAPTERS {
        return Err(WeightSurgeryError::CapacityExceeded {
            kind: "sinkhorn_adapters",
            limit: MAX_SINKHORN_ADAPTERS,
        });
    }
    if out_rank < 1 {
        return Err(WeightSurgeryError::InvalidRank { out_rank });
    }
    if !eps.is_finite() || eps <= 0.0 {
        return Err(WeightSurgeryError::SinkhornEps { eps });
    }
    if !post_softcap.is_finite() {
        return Err(WeightSurgeryError::NonFiniteWeight {
            name: "post_softcap".to_string(),
        });
    }

    let norms = validate_adapters_and_norms(adapters)?;
    let prior = normalize_prior_weights(k_n, prior_weights, eps)?;
    let affinity = build_cosine_affinity_matrix(adapters, &norms)?;
    let ds_mat = sinkhorn_doubly_stochastic(&affinity, sinkhorn_iters, eps)?;
    let eff_w = compute_effective_weights(&prior, &ds_mat, post_softcap, eps);

    let mut scaled_bs: Vec<Mat64> = Vec::with_capacity(k_n);
    let mut a_refs: Vec<&Mat64> = Vec::with_capacity(k_n);
    for i in 0..k_n {
        scaled_bs.push(adapters[i].1.scale(eff_w[i])?);
        a_refs.push(adapters[i].0);
    }
    let b_refs: Vec<&Mat64> = scaled_bs.iter().collect();
    let svd = low_rank_svd(&Mat64::vstack(&a_refs)?, &Mat64::hstack(&b_refs)?)?;
    let merged = factor_svd_to_lora(&svd.u, &svd.s, &svd.vt, out_rank)?;

    let total_e: f64 = svd.s.iter().map(|&x| x * x).sum();
    let kept_e: f64 = svd.s.iter().take(out_rank).map(|&x| x * x).sum();
    let rank_energy_retained = if total_e > 1e-24 {
        kept_e / total_e
    } else {
        1.0
    };
    let merged_ip = low_rank_inner_product(
        &merged.lora_a,
        &merged.lora_b,
        &merged.lora_a,
        &merged.lora_b,
    )?;
    let diag = SinkhornMergeDiagnostics {
        n_adapters: k_n,
        out_rank,
        sinkhorn_iters,
        effective_weights: eff_w.iter().map(|&x| round_places(x, 1e6)).collect(),
        max_row_col_err: round_places(max_doubly_stochastic_err(&ds_mat), 1e8),
        rank_energy_retained: round_places(rank_energy_retained, 1e6),
        merged_norm: round_places(merged_ip.max(0.0).sqrt(), 1e6),
    };
    Ok((merged, diag))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Simple deterministic SplitMix64 PRNG for repeatable synthetic matrix tests.
    struct DetRng(u64);

    impl DetRng {
        fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn next_normal(&mut self) -> f64 {
            let u1 = ((self.next_u64() >> 11) as f64 + 1.0) / ((1u64 << 53) as f64 + 1.0);
            let u2 = ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
        }

        fn mat(&mut self, rows: usize, cols: usize, scale: f64) -> Mat64 {
            let data: Vec<f64> = (0..rows * cols)
                .map(|_| self.next_normal() * scale)
                .collect();
            Mat64::from_row_major("rand", rows, cols, data).unwrap()
        }
    }

    #[test]
    fn thin_qr_and_low_rank_svd_exact_reconstruction() {
        let mut rng = DetRng::new(101);
        let a = rng.mat(8, 64, 0.05);
        let b = rng.mat(48, 8, 0.05);
        let dense = b.matmul(&a).unwrap();

        let svd = low_rank_svd(&a, &b).unwrap();
        assert_eq!(svd.u.shape(), (48, 8));
        assert_eq!(svd.s.len(), 8);
        assert_eq!(svd.vt.shape(), (8, 64));

        // Verify singular values descending and non-negative
        for w in svd.s.windows(2) {
            assert!(w[0] >= w[1] && w[1] >= 0.0);
        }

        // Verify U^T U == I and Vt Vt^T == I
        let utu = svd.u.transpose().unwrap().matmul(&svd.u).unwrap();
        let eye = Mat64::identity(8).unwrap();
        assert!(utu.max_abs_diff(&eye).unwrap() < 1e-12);
        let vtv = svd.vt.matmul(&svd.vt.transpose().unwrap()).unwrap();
        assert!(vtv.max_abs_diff(&eye).unwrap() < 1e-12);

        // Verify exact reconstruction B @ A == U diag(S) Vt and factor_svd_to_lora roundtrip
        let refactored = factor_svd_to_lora(&svd.u, &svd.s, &svd.vt, 8).unwrap();
        let recon = refactored.lora_b.matmul(&refactored.lora_a).unwrap();
        let max_err = dense.max_abs_diff(&recon).unwrap();
        assert!(
            max_err < 1e-11,
            "expected reconstruction error < 1e-11, got {max_err}"
        );

        // Verify exact O((out+in) * r^2) Frobenius inner product matches dense ||B A||_F^2
        let ip = low_rank_inner_product(&a, &b, &a, &b).unwrap();
        let dense_sq = dense.frobenius_norm().powi(2);
        assert!((ip - dense_sq).abs() < 1e-10);
    }

    #[test]
    fn symmetric_jacobi_eigen_reconstructs_symmetric_matrix() {
        let mut rng = DetRng::new(77);
        let m = rng.mat(6, 6, 0.5);
        let sym = m.transpose().unwrap().matmul(&m).unwrap();
        let (vals, vecs) = symmetric_jacobi_eigen(&sym).unwrap();
        let mut diag = Mat64::zeros(6, 6).unwrap();
        for (i, &v) in vals.iter().enumerate() {
            assert!(diag.set(i, i, v));
        }
        let recon = vecs
            .matmul(&diag)
            .unwrap()
            .matmul(&vecs.transpose().unwrap())
            .unwrap();
        assert!(sym.max_abs_diff(&recon).unwrap() < 1e-11);
    }

    #[test]
    fn sinkhorn_doubly_stochastic_birkhoff_polytope_invariants() {
        let raw = Mat64::from_row_major(
            "raw_m",
            3,
            3,
            vec![2.0, 0.5, 0.1, 0.2, 3.0, 0.8, 0.4, 0.1, 1.5],
        )
        .unwrap();
        let ds = sinkhorn_doubly_stochastic(&raw, 20, 1e-6).unwrap();

        let mut max_err = 0.0_f64;
        for r in 0..3 {
            let row_sum: f64 = (0..3).map(|c| ds.get(r, c).unwrap()).sum();
            max_err = max_err.max((row_sum - 1.0).abs());
            for c in 0..3 {
                assert!(ds.get(r, c).unwrap() > 0.0);
            }
        }
        for c in 0..3 {
            let col_sum: f64 = (0..3).map(|r| ds.get(r, c).unwrap()).sum();
            max_err = max_err.max((col_sum - 1.0).abs());
        }
        assert!(
            max_err < 1e-6,
            "expected Birkhoff row/col error < 1e-6, got {max_err}"
        );

        let spec = spectral_norm_small(&ds).unwrap();
        assert!(
            spec <= 1.0 + 1e-6,
            "expected doubly-stochastic spectral norm <= 1.0, got {spec}"
        );
    }

    #[test]
    fn sinkhorn_svd_merge_downweights_duplicate_adapters_vs_unique_orthogonal_specialist() {
        let mut rng = DetRng::new(7);
        // Construct two orthogonal subspaces explicitly so adapter 2 is strictly orthogonal to adapter 0/1
        let a_dup = rng.mat(4, 32, 0.2);
        let b_dup = rng.mat(48, 4, 0.2);

        // Project a_uniq into the exact right nullspace of a_dup so cos(dup, uniq) == 0.0
        let (qa_dup, _) = thin_qr(&a_dup.transpose().unwrap()).unwrap(); // (32, 4)
        let a_raw = rng.mat(4, 32, 0.2);
        let proj = a_raw
            .matmul(&qa_dup)
            .unwrap()
            .matmul(&qa_dup.transpose().unwrap())
            .unwrap();
        let a_uniq_data: Vec<f64> = a_raw
            .as_slice()
            .iter()
            .zip(proj.as_slice().iter())
            .map(|(&x, &p)| x - p)
            .collect();
        let a_uniq = Mat64::from_row_major("a_uniq", 4, 32, a_uniq_data).unwrap();
        let b_uniq = rng.mat(48, 4, 0.2);

        let (merged, diag) = sinkhorn_svd_merge_adapters(
            &[(&a_dup, &b_dup), (&a_dup, &b_dup), (&a_uniq, &b_uniq)],
            8,
            None,
            40,
            3.0,
            1e-6,
        )
        .unwrap();

        assert_eq!(merged.lora_a.shape(), (8, 32));
        assert_eq!(merged.lora_b.shape(), (48, 8));
        assert_eq!(diag.n_adapters, 3);
        assert_eq!(diag.out_rank, 8);
        assert!(
            diag.max_row_col_err < 1e-6,
            "expected Birkhoff row/col error < 1e-6, got {}",
            diag.max_row_col_err
        );

        let w_sum: f64 = diag.effective_weights.iter().sum();
        assert!((w_sum - 1.0).abs() < 1e-5);
        // Unique orthogonal specialist (index 2) gets strictly higher weight than each redundant duplicate (0, 1)
        assert!(
            diag.effective_weights[2] > diag.effective_weights[0],
            "expected unique specialist weight {} > duplicate weight {}",
            diag.effective_weights[2],
            diag.effective_weights[0]
        );
        assert!(
            (diag.effective_weights[0] - diag.effective_weights[1]).abs() < 1e-6,
            "identical duplicates should receive equal weights"
        );
        // With out_rank = 8 covering rank-4 dup + rank-4 uniq, rank energy retained should be ~1.0!
        assert!(
            diag.rank_energy_retained > 0.999999,
            "expected near-100% energy retention, got {}",
            diag.rank_energy_retained
        );

        // Verify exact algebraic match of merged operator against dense weighted sum!
        let dw_dup = b_dup.matmul(&a_dup).unwrap();
        let dw_uniq = b_uniq.matmul(&a_uniq).unwrap();
        let w_dup_total = diag.effective_weights[0] + diag.effective_weights[1];
        let w_uniq = diag.effective_weights[2];
        let expected_data: Vec<f64> = dw_dup
            .as_slice()
            .iter()
            .zip(dw_uniq.as_slice().iter())
            .map(|(&d, &u)| w_dup_total * d + w_uniq * u)
            .collect();
        let expected_dense = Mat64::from_row_major("expected", 48, 32, expected_data).unwrap();
        let actual_dense = merged.lora_b.matmul(&merged.lora_a).unwrap();
        let err = expected_dense.max_abs_diff(&actual_dense).unwrap();
        assert!(err < 1e-6, "expected merged dense error < 1e-6, got {err}");
    }

    #[test]
    fn factor_svd_pads_when_out_rank_exceeds_singular_values() {
        let mut rng = DetRng::new(9);
        let a = rng.mat(2, 12, 0.1);
        let b = rng.mat(10, 2, 0.1);
        let dense = b.matmul(&a).unwrap();
        let svd = low_rank_svd(&a, &b).unwrap();
        let padded = factor_svd_to_lora(&svd.u, &svd.s, &svd.vt, 6).unwrap();
        assert_eq!(padded.lora_a.shape(), (6, 12));
        assert_eq!(padded.lora_b.shape(), (10, 6));
        let recon = padded.lora_b.matmul(&padded.lora_a).unwrap();
        assert!(dense.max_abs_diff(&recon).unwrap() < 1e-12);
    }

    #[test]
    fn error_paths_fail_closed() {
        assert_eq!(
            Mat64::from_row_major("nan", 1, 1, vec![f64::NAN])
                .unwrap_err()
                .code(),
            "E_NON_FINITE_WEIGHT"
        );
        let rect = Mat64::zeros(2, 3).unwrap();
        assert_eq!(
            sinkhorn_doubly_stochastic(&rect, 10, 1e-6)
                .unwrap_err()
                .code(),
            "E_SINKHORN_SHAPE"
        );
        assert_eq!(
            sinkhorn_svd_merge_adapters(&[], 4, None, 20, 3.0, 1e-6)
                .unwrap_err()
                .code(),
            "E_SINKHORN_EMPTY"
        );
    }

    #[test]
    fn tiny_scale_1e_16_matrices_survive_thin_qr_low_rank_svd_and_jacobi_eigen() {
        let mut rng = DetRng::new(2027);
        // 1. Direct 1e-16-scale matrix through thin_qr
        let tiny_m = rng.mat(12, 4, 1e-16);
        let (q, r) = thin_qr(&tiny_m).unwrap();
        let qr_recon = q.matmul(&r).unwrap();
        let qr_rel_err = tiny_m.max_abs_diff(&qr_recon).unwrap() / tiny_m.frobenius_norm();
        assert!(
            qr_rel_err < 1e-10,
            "thin_qr relative error on 1e-16 matrix must be < 1e-10, got {qr_rel_err:e}"
        );
        let qtq = q.transpose().unwrap().matmul(&q).unwrap();
        assert!(qtq.max_abs_diff(&Mat64::identity(4).unwrap()).unwrap() < 1e-12);

        // 2. 1e-16-scale LoRA product B @ A through low_rank_svd (both factors 1e-8 -> product 1e-16,
        //    and also one factor 1e-16 with unit partner)
        for (scale_a, scale_b) in [(1e-8, 1e-8), (1e-16, 1.0)] {
            let a = rng.mat(4, 16, scale_a);
            let b = rng.mat(12, 4, scale_b);
            let dense = b.matmul(&a).unwrap();
            let dense_norm = dense.frobenius_norm();
            assert!(dense_norm > 0.0 && dense_norm < 1e-13);

            let svd = low_rank_svd(&a, &b).unwrap();
            assert!(
                svd.s[0] > 0.0,
                "1e-16-scale singular value must not be zeroed by tolerance floor"
            );
            let refactored = factor_svd_to_lora(&svd.u, &svd.s, &svd.vt, 4).unwrap();
            let recon = refactored.lora_b.matmul(&refactored.lora_a).unwrap();
            let svd_rel_err = dense.max_abs_diff(&recon).unwrap() / dense_norm;
            assert!(
                svd_rel_err < 1e-10,
                "low_rank_svd relative error for scales ({scale_a:e}, {scale_b:e}) must be < 1e-10, got {svd_rel_err:e}"
            );
        }

        // 3. 1e-16-scale symmetric matrix through symmetric_jacobi_eigen
        let sym_base = rng.mat(5, 5, 1e-8);
        let sym_tiny = sym_base.transpose().unwrap().matmul(&sym_base).unwrap();
        let (vals, vecs) = symmetric_jacobi_eigen(&sym_tiny).unwrap();
        let mut diag = Mat64::zeros(5, 5).unwrap();
        for (i, &v) in vals.iter().enumerate() {
            assert!(diag.set(i, i, v));
        }
        let eig_recon = vecs
            .matmul(&diag)
            .unwrap()
            .matmul(&vecs.transpose().unwrap())
            .unwrap();
        let eig_rel_err = sym_tiny.max_abs_diff(&eig_recon).unwrap() / sym_tiny.frobenius_norm();
        assert!(
            eig_rel_err < 1e-10,
            "symmetric_jacobi_eigen relative error on 1e-16 matrix must be < 1e-10, got {eig_rel_err:e}"
        );
    }
}
