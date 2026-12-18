//! Pure-Rust `f64` numerical linear algebra for closed-form residual compilation:
//! - Parallel dense matrix multiplication (`matmul`, `matmul_at_b`, `matmul_a_bt`)
//! - Exact lower-triangular Cholesky factorization & solve with deterministic jitter fallback
//! - Direct Householder-bidiagonalization + Golub-Kahan implicit-shift QR thin SVD
//!   with canonical singular-vector sign fixing (exact `1e-15` singular value accuracy
//!   without squaring `W^T W`, required for lossless additive-rank `< 1e-10` verification)
//! - General rank-`k` column orthogonalization helper (`orthogonalize_columns_f64`).

use crate::error::{CompilerError, Result};
use rayon::prelude::*;

/// Dense matrix multiply `C = A @ B` where `A` is `[m, k]` and `B` is `[k, n]` (row-major).
pub fn matmul_f64(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    assert_eq!(a.len(), m * k);
    assert_eq!(b.len(), k * n);
    let mut c = vec![0.0f64; m * n];
    if m == 0 || k == 0 || n == 0 {
        return c;
    }
    if m >= 32 && m * k * n >= 65_536 {
        c.par_chunks_mut(n).enumerate().for_each(|(i, c_row)| {
            let a_row = &a[i * k..(i + 1) * k];
            for (p, &aip) in a_row.iter().enumerate() {
                if aip == 0.0 {
                    continue;
                }
                let b_row = &b[p * n..(p + 1) * n];
                for (cij, &bpj) in c_row.iter_mut().zip(b_row.iter()) {
                    *cij += aip * bpj;
                }
            }
        });
    } else {
        for i in 0..m {
            let a_row = &a[i * k..(i + 1) * k];
            let c_row = &mut c[i * n..(i + 1) * n];
            for (p, &aip) in a_row.iter().enumerate() {
                if aip == 0.0 {
                    continue;
                }
                let b_row = &b[p * n..(p + 1) * n];
                for (cij, &bpj) in c_row.iter_mut().zip(b_row.iter()) {
                    *cij += aip * bpj;
                }
            }
        }
    }
    c
}

/// Dense matrix multiply `C = A^T @ B` where `A` is `[m, k]` and `B` is `[m, n]` (row-major),
/// producing `C` of shape `[k, n]`.
pub fn matmul_at_b_f64(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    assert_eq!(a.len(), m * k);
    assert_eq!(b.len(), m * n);
    // Transpose A to [k, m] then call matmul_f64 for contiguous cache access.
    let mut at = vec![0.0f64; k * m];
    for r in 0..m {
        let a_row = &a[r * k..(r + 1) * k];
        for c_idx in 0..k {
            at[c_idx * m + r] = a_row[c_idx];
        }
    }
    matmul_f64(&at, b, k, m, n)
}

/// Dense matrix multiply `C = A @ B^T` where `A` is `[m, k]` and `B` is `[n, k]` (row-major),
/// producing `C` of shape `[m, n]`.
pub fn matmul_a_bt_f64(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    assert_eq!(a.len(), m * k);
    assert_eq!(b.len(), n * k);
    let mut c = vec![0.0f64; m * n];
    if m == 0 || k == 0 || n == 0 {
        return c;
    }
    if m >= 32 && m * k * n >= 65_536 {
        c.par_chunks_mut(n).enumerate().for_each(|(i, c_row)| {
            let a_row = &a[i * k..(i + 1) * k];
            for (j, cij) in c_row.iter_mut().enumerate() {
                let b_row = &b[j * k..(j + 1) * k];
                let mut acc = 0.0f64;
                for (&x, &y) in a_row.iter().zip(b_row.iter()) {
                    acc += x * y;
                }
                *cij = acc;
            }
        });
    } else {
        for i in 0..m {
            let a_row = &a[i * k..(i + 1) * k];
            let c_row = &mut c[i * n..(i + 1) * n];
            for (j, cij) in c_row.iter_mut().enumerate() {
                let b_row = &b[j * k..(j + 1) * k];
                let mut acc = 0.0f64;
                for (&x, &y) in a_row.iter().zip(b_row.iter()) {
                    acc += x * y;
                }
                *cij = acc;
            }
        }
    }
    c
}

/// Frobenius norm `||A||_F = sqrt(sum_i a_i^2)`.
pub fn frobenius_norm_f64(a: &[f64]) -> f64 {
    a.iter().map(|&v| v * v).sum::<f64>().sqrt()
}

/// Transpose a row-major `[rows, cols]` matrix into `[cols, rows]`.
pub fn transpose_f64(a: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    assert_eq!(a.len(), rows * cols);
    let mut out = vec![0.0f64; rows * cols];
    for r in 0..rows {
        let src = &a[r * cols..(r + 1) * cols];
        for c in 0..cols {
            out[c * rows + r] = src[c];
        }
    }
    out
}

/// Attempt exact lower-triangular Cholesky factorization `A = L L^T` on a symmetric `n x n` matrix
/// with diagonal shift `jitter >= 0.0`. Returns `None` if a non-positive pivot is encountered.
fn try_cholesky_lower(a: &[f64], n: usize, jitter: f64) -> Option<Vec<f64>> {
    let mut l = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = 0.5 * (a[i * n + j] + a[j * n + i]);
            if i == j {
                sum += jitter;
            }
            let row_i = &l[i * n..i * n + j];
            let row_j = &l[j * n..j * n + j];
            for (&lik, &ljk) in row_i.iter().zip(row_j.iter()) {
                sum -= lik * ljk;
            }
            if i == j {
                if !sum.is_finite() || sum <= 0.0 {
                    return None;
                }
                l[i * n + i] = sum.sqrt();
            } else {
                let diag = l[j * n + j];
                if !diag.is_finite() || diag == 0.0 {
                    return None;
                }
                l[i * n + j] = sum / diag;
            }
        }
    }
    Some(l)
}

/// Lower-triangular Cholesky factorization `A = L L^T` for symmetric positive-definite `A [n, n]`
/// with deterministic jitter fallback (`0`, then `1e-12 .. 1e-2` scaled by `max_diag.max(1.0)`).
pub fn cholesky_factor_f64(a: &[f64], n: usize) -> Result<Vec<f64>> {
    if a.len() != n * n {
        return Err(CompilerError::Math(format!(
            "cholesky_factor_f64: expected {} elements for {n}x{n}, got {}",
            n * n,
            a.len()
        )));
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    if !a.iter().all(|v| v.is_finite()) {
        return Err(CompilerError::Math(
            "cholesky_factor_f64: non-finite entry in matrix".into(),
        ));
    }
    let max_diag = (0..n)
        .map(|i| a[i * n + i].abs())
        .fold(0.0f64, f64::max)
        .max(1.0);
    const JITTERS: [f64; 7] = [0.0, 1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2];
    for &j in &JITTERS {
        let shift = if j == 0.0 { 0.0 } else { j * max_diag };
        if let Some(l) = try_cholesky_lower(a, n, shift) {
            return Ok(l);
        }
    }
    Err(CompilerError::Math(format!(
        "cholesky_factor_f64: matrix ({n}x{n}) is not positive definite even after jitter fallback"
    )))
}

/// Solve `L L^T X = B` given lower-triangular `L [n, n]` and right-hand side `B [n, rhs_cols]`
/// (row-major). Returns `X [n, rhs_cols]` (row-major).
pub fn cholesky_solve_f64(l: &[f64], n: usize, b: &[f64], rhs_cols: usize) -> Result<Vec<f64>> {
    if l.len() != n * n || b.len() != n * rhs_cols {
        return Err(CompilerError::Math(format!(
            "cholesky_solve_f64: shape mismatch (L={}, B={}, n={n}, rhs_cols={rhs_cols})",
            l.len(),
            b.len()
        )));
    }
    if n == 0 || rhs_cols == 0 {
        return Ok(vec![0.0; n * rhs_cols]);
    }
    // Solve each RHS column independently (parallelized when rhs_cols >= 32).
    let solve_col = |col: usize| -> Vec<f64> {
        let mut y = vec![0.0f64; n];
        // Forward substitution: L y = b[:, col]
        for i in 0..n {
            let mut sum = b[i * rhs_cols + col];
            let row = &l[i * n..i * n + i];
            for (k, &lik) in row.iter().enumerate() {
                sum -= lik * y[k];
            }
            y[i] = sum / l[i * n + i];
        }
        // Backward substitution: L^T x = y
        let mut x = vec![0.0f64; n];
        for i in (0..n).rev() {
            let mut sum = y[i];
            for k in (i + 1)..n {
                sum -= l[k * n + i] * x[k];
            }
            x[i] = sum / l[i * n + i];
        }
        x
    };

    let cols: Vec<Vec<f64>> = if rhs_cols >= 32 {
        (0..rhs_cols).into_par_iter().map(solve_col).collect()
    } else {
        (0..rhs_cols).map(solve_col).collect()
    };

    let mut out = vec![0.0f64; n * rhs_cols];
    for (col_idx, col_vec) in cols.into_iter().enumerate() {
        for r in 0..n {
            out[r * rhs_cols + col_idx] = col_vec[r];
        }
    }
    Ok(out)
}

/// Thin SVD decomposition `A = U diag(S) Vt` with descending `S >= 0` and canonical sign fixing.
#[derive(Debug, Clone)]
pub struct ThinSvd {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    /// Row-major `[m, k]` left singular vectors.
    pub u: Vec<f64>,
    /// Length `k` singular values sorted descending (`>= 0`).
    pub s: Vec<f64>,
    /// Row-major `[k, n]` right singular vectors (transposed).
    pub vt: Vec<f64>,
}

/// Canonicalize singular-vector signs deterministically to match Python `_canonicalize_svd_signs`:
/// for each column `j` of `U`, find `argmax |U[:, j]|` (first index on ties, matching `torch.argmax`);
/// if `U[idx, j] < 0`, negate column `j` of `U` and row `j` of `Vt`.
pub fn canonicalize_svd_signs(u: &mut [f64], vt: &mut [f64], m: usize, n: usize, k: usize) {
    for j in 0..k {
        let mut best_idx = 0usize;
        let mut best_abs = -1.0f64;
        for i in 0..m {
            let v = u[i * k + j].abs();
            if v > best_abs {
                best_abs = v;
                best_idx = i;
            }
        }
        if u[best_idx * k + j] < 0.0 {
            for i in 0..m {
                u[i * k + j] = -u[i * k + j];
            }
            let vt_row = &mut vt[j * n..(j + 1) * n];
            for val in vt_row.iter_mut() {
                *val = -*val;
            }
        }
    }
}

/// Pure-Rust `f64` Golub-Kahan-Reinsch thin SVD for `m >= n` (operates on column-major buffers
/// internally so Householder updates and Givens rotations are cache-contiguous and auto-vectorized).
fn svd_tall_f64(a_row_major: &[f64], m: usize, n: usize) -> Result<ThinSvd> {
    debug_assert!(m >= n);
    if n == 0 {
        return Ok(ThinSvd {
            m,
            n,
            k: 0,
            u: Vec::new(),
            s: Vec::new(),
            vt: Vec::new(),
        });
    }

    // Store U as column-major: u_cols[col][row], shape [n][m]
    let mut u_cols: Vec<Vec<f64>> = (0..n)
        .map(|col| (0..m).map(|row| a_row_major[row * n + col]).collect())
        .collect();
    // V stored as column-major: v_cols[col][row], shape [n][n]
    let mut v_cols: Vec<Vec<f64>> = vec![vec![0.0f64; n]; n];

    let mut w = vec![0.0f64; n]; // diagonal singular values
    let mut rv1 = vec![0.0f64; n]; // superdiagonal: rv1[i] = B[i-1, i], rv1[0] = 0

    let mut g = 0.0f64;
    let mut scale = 0.0f64;
    let mut anorm = 0.0f64;

    // Phase 1: Householder reduction to bidiagonal form (EISPACK / Golub-Reinsch)
    for i in 0..n {
        let l = i + 1;
        rv1[i] = scale * g;
        g = 0.0;
        scale = 0.0;
        let mut s = 0.0;

        if i < m {
            for &val in &u_cols[i][i..m] {
                scale += val.abs();
            }
            if scale != 0.0 {
                let inv_scale = 1.0 / scale;
                for slot in &mut u_cols[i][i..m] {
                    let val = *slot * inv_scale;
                    *slot = val;
                    s += val * val;
                }
                let f = u_cols[i][i];
                g = -s.sqrt().copysign(f);
                let h = f * g - s;
                u_cols[i][i] = f - g;

                // Apply left Householder reflector to remaining columns j = l..n
                let (left, right) = u_cols.split_at_mut(l);
                let col_i = &left[i][i..m];
                if right.len() >= 32 && (m - i) >= 32 {
                    right.par_iter_mut().for_each(|col_j| {
                        let slice_j = &mut col_j[i..m];
                        let mut dot = 0.0f64;
                        for (&ui, &uj) in col_i.iter().zip(slice_j.iter()) {
                            dot += ui * uj;
                        }
                        let factor = dot / h;
                        for (&ui, uj) in col_i.iter().zip(slice_j.iter_mut()) {
                            *uj += factor * ui;
                        }
                    });
                } else {
                    for col_j in right.iter_mut() {
                        let slice_j = &mut col_j[i..m];
                        let mut dot = 0.0f64;
                        for (&ui, &uj) in col_i.iter().zip(slice_j.iter()) {
                            dot += ui * uj;
                        }
                        let factor = dot / h;
                        for (&ui, uj) in col_i.iter().zip(slice_j.iter_mut()) {
                            *uj += factor * ui;
                        }
                    }
                }
                for slot in &mut u_cols[i][i..m] {
                    *slot *= scale;
                }
            }
        }
        w[i] = scale * g;
        g = 0.0;
        scale = 0.0;
        s = 0.0;

        if i < m && i + 1 < n {
            for col in &u_cols[l..n] {
                scale += col[i].abs();
            }
            if scale != 0.0 {
                let inv_scale = 1.0 / scale;
                for col in &mut u_cols[l..n] {
                    let val = col[i] * inv_scale;
                    col[i] = val;
                    s += val * val;
                }
                let f = u_cols[l][i];
                g = -s.sqrt().copysign(f);
                let h = f * g - s;
                u_cols[l][i] = f - g;
                for k in l..n {
                    rv1[k] = u_cols[k][i] / h;
                }
                // Apply right Householder reflector to rows j = l..m:
                // row_dot[j] = sum_{k=l..n} u[j, k] * u[i, k]
                let n_rows = m - l;
                if n_rows > 0 {
                    let mut row_dots = vec![0.0f64; n_rows];
                    for col in &u_cols[l..n] {
                        let u_ik = col[i];
                        if u_ik == 0.0 {
                            continue;
                        }
                        let col_k = &col[l..m];
                        for (rd, &u_jk) in row_dots.iter_mut().zip(col_k.iter()) {
                            *rd += u_jk * u_ik;
                        }
                    }
                    let right = &mut u_cols[l..n];
                    let rv1_slice = &rv1[l..n];
                    if right.len() >= 32 && n_rows >= 32 {
                        right.par_iter_mut().zip(rv1_slice.par_iter()).for_each(
                            |(col_k, &rv_k)| {
                                if rv_k == 0.0 {
                                    return;
                                }
                                let slice_k = &mut col_k[l..m];
                                for (u_jk, &rd) in slice_k.iter_mut().zip(row_dots.iter()) {
                                    *u_jk += rd * rv_k;
                                }
                            },
                        );
                    } else {
                        for (col_k, &rv_k) in right.iter_mut().zip(rv1_slice.iter()) {
                            if rv_k == 0.0 {
                                continue;
                            }
                            let slice_k = &mut col_k[l..m];
                            for (u_jk, &rd) in slice_k.iter_mut().zip(row_dots.iter()) {
                                *u_jk += rd * rv_k;
                            }
                        }
                    }
                }
                for col in &mut u_cols[l..n] {
                    col[i] *= scale;
                }
            }
        }
        anorm = anorm.max(w[i].abs() + rv1[i].abs());
    }

    // Phase 2: Accumulate right-hand transformations into V
    let mut l = n;
    for i in (0..n).rev() {
        if i < n - 1 {
            if g != 0.0 {
                let u_il = u_cols[l][i];
                for j in l..n {
                    // Double division avoids possible underflow
                    v_cols[i][j] = (u_cols[j][i] / u_il) / g;
                }
                let (left_v, right_v) = v_cols.split_at_mut(l);
                let vi = &left_v[i][l..n];
                let u_row_i: Vec<f64> = (l..n).map(|k| u_cols[k][i]).collect();
                if right_v.len() >= 32 {
                    right_v.par_iter_mut().for_each(|vj| {
                        let vj_slice = &mut vj[l..n];
                        let mut dot = 0.0f64;
                        for (&uk, &vkj) in u_row_i.iter().zip(vj_slice.iter()) {
                            dot += uk * vkj;
                        }
                        for (vkj, &vki) in vj_slice.iter_mut().zip(vi.iter()) {
                            *vkj += dot * vki;
                        }
                    });
                } else {
                    for vj in right_v.iter_mut() {
                        let vj_slice = &mut vj[l..n];
                        let mut dot = 0.0f64;
                        for (&uk, &vkj) in u_row_i.iter().zip(vj_slice.iter()) {
                            dot += uk * vkj;
                        }
                        for (vkj, &vki) in vj_slice.iter_mut().zip(vi.iter()) {
                            *vkj += dot * vki;
                        }
                    }
                }
            }
            for vj in &mut v_cols[l..n] {
                vj[i] = 0.0;
            }
            for slot in &mut v_cols[i][l..n] {
                *slot = 0.0;
            }
        }
        v_cols[i][i] = 1.0;
        g = rv1[i];
        l = i;
    }

    // Phase 3: Accumulate left-hand transformations into U
    for i in (0..n).rev() {
        let l = i + 1;
        let g_diag = w[i];
        for col in &mut u_cols[l..n] {
            col[i] = 0.0;
        }
        if g_diag != 0.0 {
            let inv_g = 1.0 / g_diag;
            if l < n {
                let u_ii = u_cols[i][i];
                let (left_u, right_u) = u_cols.split_at_mut(l);
                let ui_full = &left_u[i][i..m];
                let ui_tail = &left_u[i][l..m];
                if right_u.len() >= 32 && (m - i) >= 32 {
                    right_u.par_iter_mut().for_each(|uj| {
                        let mut dot = 0.0f64;
                        for (&uki, &ukj) in ui_tail.iter().zip(uj[l..m].iter()) {
                            dot += uki * ukj;
                        }
                        let f = (dot / u_ii) * inv_g;
                        for (&uki, ukj) in ui_full.iter().zip(uj[i..m].iter_mut()) {
                            *ukj += f * uki;
                        }
                    });
                } else {
                    for uj in right_u.iter_mut() {
                        let mut dot = 0.0f64;
                        for (&uki, &ukj) in ui_tail.iter().zip(uj[l..m].iter()) {
                            dot += uki * ukj;
                        }
                        let f = (dot / u_ii) * inv_g;
                        for (&uki, ukj) in ui_full.iter().zip(uj[i..m].iter_mut()) {
                            *ukj += f * uki;
                        }
                    }
                }
            }
            for slot in &mut u_cols[i][i..m] {
                *slot *= inv_g;
            }
        } else {
            for slot in &mut u_cols[i][i..m] {
                *slot = 0.0;
            }
        }
        u_cols[i][i] += 1.0;
    }

    // Phase 4: Diagonalization of bidiagonal form (Golub-Kahan QR iteration)
    let eps = f64::EPSILON;
    let abs_tol = 1e-15 * anorm;
    for k in (0..n).rev() {
        let mut converged = false;
        for _its in 0..80 {
            let mut flag = true;
            let mut l_split = 0usize;
            let mut nm = 0usize;
            for l_cand in (0..=k).rev() {
                l_split = l_cand;
                if l_cand == 0 {
                    flag = false;
                    break;
                }
                nm = l_cand - 1;
                let e_tol = (eps * (w[nm].abs() + w[l_cand].abs())).max(abs_tol);
                if rv1[l_cand].abs() <= e_tol {
                    flag = false;
                    break;
                }
                let w_tol = (eps * anorm).max(abs_tol);
                if w[nm].abs() <= w_tol {
                    break;
                }
            }

            if flag {
                // Cancellation of rv1[l_split], if l_split > 0
                let mut c = 0.0f64;
                let mut s = 1.0f64;
                for i in l_split..=k {
                    let f = s * rv1[i];
                    rv1[i] *= c;
                    if f.abs() <= abs_tol && f.abs() <= eps * w[i].abs() {
                        break;
                    }
                    let gi = w[i];
                    let h = f.hypot(gi);
                    w[i] = h;
                    let inv_h = 1.0 / h;
                    c = gi * inv_h;
                    s = -f * inv_h;
                    // Rotate columns nm and i of U
                    let (col_nm, col_i) = two_mut(&mut u_cols, nm, i);
                    for (y, z) in col_nm.iter_mut().zip(col_i.iter_mut()) {
                        let yv = *y;
                        let zv = *z;
                        *y = yv * c + zv * s;
                        *z = zv * c - yv * s;
                    }
                }
            }

            let mut z = w[k];
            if l_split == k {
                // Convergence for singular value k
                if z < 0.0 {
                    w[k] = -z;
                    for val in v_cols[k].iter_mut() {
                        *val = -*val;
                    }
                }
                converged = true;
                break;
            }

            // Wilkinson shift from bottom 2x2 minor + next QR transformation (bulge chase from l_split to k)
            nm = k - 1;
            let mut x_cur = w[l_split];
            let mut f_cur = ((w[nm] - w[k]) * (w[nm] + w[k])
                + (rv1[nm] - rv1[k]) * (rv1[nm] + rv1[k]))
                / (2.0 * rv1[k] * w[nm]);
            let g_shift = f_cur.hypot(1.0);
            f_cur = ((x_cur - w[k]) * (x_cur + w[k])
                + rv1[k] * ((w[nm] / (f_cur + g_shift.copysign(f_cur))) - rv1[k]))
                / x_cur;
            let mut c = 1.0f64;
            let mut s = 1.0f64;
            for j in l_split..=nm {
                let i = j + 1;
                let mut g_i = rv1[i];
                let y_i = w[i];
                let h_i = s * g_i;
                g_i *= c;
                z = f_cur.hypot(h_i);
                rv1[j] = z;
                if z != 0.0 {
                    c = f_cur / z;
                    s = h_i / z;
                } else {
                    c = 1.0;
                    s = 0.0;
                }
                f_cur = x_cur * c + g_i * s;
                g_i = g_i * c - x_cur * s;
                let h_next = y_i * s;
                let y_next = y_i * c;
                // Rotate columns j and i of V
                let (v_j, v_i) = two_mut(&mut v_cols, j, i);
                for (vx, vz) in v_j.iter_mut().zip(v_i.iter_mut()) {
                    let xv = *vx;
                    let zv = *vz;
                    *vx = xv * c + zv * s;
                    *vz = zv * c - xv * s;
                }
                z = f_cur.hypot(h_next);
                w[j] = z;
                if z != 0.0 {
                    let inv_z = 1.0 / z;
                    c = f_cur * inv_z;
                    s = h_next * inv_z;
                }
                f_cur = c * g_i + s * y_next;
                x_cur = c * y_next - s * g_i;
                // Rotate columns j and i of U
                let (u_j, u_i) = two_mut(&mut u_cols, j, i);
                for (uy, uz) in u_j.iter_mut().zip(u_i.iter_mut()) {
                    let yv = *uy;
                    let zv = *uz;
                    *uy = yv * c + zv * s;
                    *uz = zv * c - yv * s;
                }
            }
            rv1[l_split] = 0.0;
            rv1[k] = f_cur;
            w[k] = x_cur;
        }
        if !converged {
            return Err(CompilerError::Math(format!(
                "svd_thin_f64: failed to converge for singular value index {k} (m={m}, n={n})"
            )));
        }
    }

    // Phase 5: Sort singular values descending and convert column-major U, V to row-major U, Vt
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| w[b].total_cmp(&w[a]).then_with(|| a.cmp(&b)));

    let mut s_sorted = Vec::with_capacity(n);
    let mut u_out = vec![0.0f64; m * n];
    let mut vt_out = vec![0.0f64; n * n];
    for (new_j, &old_j) in order.iter().enumerate() {
        s_sorted.push(w[old_j].max(0.0));
        let u_col = &u_cols[old_j];
        for row in 0..m {
            u_out[row * n + new_j] = u_col[row];
        }
        let v_col = &v_cols[old_j];
        let vt_row = &mut vt_out[new_j * n..(new_j + 1) * n];
        vt_row.copy_from_slice(v_col);
    }

    canonicalize_svd_signs(&mut u_out, &mut vt_out, m, n, n);

    Ok(ThinSvd {
        m,
        n,
        k: n,
        u: u_out,
        s: s_sorted,
        vt: vt_out,
    })
}

#[inline]
fn two_mut<T>(slice: &mut [T], i: usize, j: usize) -> (&mut T, &mut T) {
    assert_ne!(i, j);
    if i < j {
        let (left, right) = slice.split_at_mut(j);
        (&mut left[i], &mut right[0])
    } else {
        let (left, right) = slice.split_at_mut(i);
        (&mut right[0], &mut left[j])
    }
}

/// Thin SVD `A = U diag(S) Vt` for arbitrary `[m, n]` row-major matrix `A`, with descending
/// singular values and canonical sign fixing matching Python `_canonicalize_svd_signs`.
pub fn svd_thin_f64(a: &[f64], m: usize, n: usize) -> Result<ThinSvd> {
    if a.len() != m * n {
        return Err(CompilerError::Math(format!(
            "svd_thin_f64: expected {} elements for {m}x{n}, got {}",
            m * n,
            a.len()
        )));
    }
    if !a.iter().all(|v| v.is_finite()) {
        return Err(CompilerError::Math(
            "svd_thin_f64: non-finite entry in input matrix".into(),
        ));
    }
    if m == 0 || n == 0 {
        return Ok(ThinSvd {
            m,
            n,
            k: 0,
            u: Vec::new(),
            s: Vec::new(),
            vt: Vec::new(),
        });
    }
    if m >= n {
        svd_tall_f64(a, m, n)
    } else {
        let at = transpose_f64(a, m, n);
        let svd_t = svd_tall_f64(&at, n, m)?;
        // A^T = U_t S Vt_t => A = (Vt_t^T) S (U_t^T)
        let k = m;
        let mut u = transpose_f64(&svd_t.vt, k, m); // [m, k]
        let mut vt = transpose_f64(&svd_t.u, n, k); // [k, n]
        canonicalize_svd_signs(&mut u, &mut vt, m, n, k);
        Ok(ThinSvd {
            m,
            n,
            k,
            u,
            s: svd_t.s,
            vt,
        })
    }
}

/// Project every column of `b_mat [dim, cols]` (row-major) orthogonal to a set of orthonormal
/// basis vectors `basis_rows` (each of length `dim`), returning `(b_orth, max_abs_dot)`.
pub fn orthogonalize_columns_f64(
    b_mat: &[f64],
    dim: usize,
    cols: usize,
    basis_rows: &[Vec<f64>],
) -> Result<(Vec<f64>, f64)> {
    if b_mat.len() != dim * cols {
        return Err(CompilerError::Math(format!(
            "orthogonalize_columns_f64: expected {} elements, got {}",
            dim * cols,
            b_mat.len()
        )));
    }
    let mut out = b_mat.to_vec();
    for u in basis_rows {
        if u.len() != dim {
            return Err(CompilerError::Math(format!(
                "orthogonalize_columns_f64: basis vector len {} != dim {dim}",
                u.len()
            )));
        }
        // dots[c] = u^T out[:, c]
        let mut dots = vec![0.0f64; cols];
        for r in 0..dim {
            let ur = u[r];
            let row = &out[r * cols..(r + 1) * cols];
            for (d, &val) in dots.iter_mut().zip(row.iter()) {
                *d += ur * val;
            }
        }
        for r in 0..dim {
            let ur = u[r];
            let row = &mut out[r * cols..(r + 1) * cols];
            for (val, &d) in row.iter_mut().zip(dots.iter()) {
                *val -= ur * d;
            }
        }
    }
    let mut max_abs_dot = 0.0f64;
    for u in basis_rows {
        for c in 0..cols {
            let mut dot = 0.0f64;
            for r in 0..dim {
                dot += u[r] * out[r * cols + c];
            }
            max_abs_dot = max_abs_dot.max(dot.abs());
        }
    }
    Ok((out, max_abs_dot))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cholesky_solve_matches_exact_system() {
        // SPD 3x3 matrix
        let a = vec![4.0, 2.0, -2.0, 2.0, 10.0, 4.0, -2.0, 4.0, 9.0];
        let x_true = vec![1.5, -2.0, 0.5, 3.0, -1.0, 2.5]; // [3, 2]
        let b = matmul_f64(&a, &x_true, 3, 3, 2);
        let l = cholesky_factor_f64(&a, 3).unwrap();
        let x_sol = cholesky_solve_f64(&l, 3, &b, 2).unwrap();
        for (a_v, b_v) in x_true.iter().zip(x_sol.iter()) {
            assert!((a_v - b_v).abs() < 1e-13);
        }
    }

    #[test]
    fn cholesky_jitter_fallback_handles_semidefinite_matrix() {
        // Rank-1 PSD matrix [[1, 1], [1, 1]]
        let a = vec![1.0, 1.0, 1.0, 1.0];
        let l = cholesky_factor_f64(&a, 2).unwrap();
        assert!(l.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn svd_thin_reconstructs_full_and_exact_low_rank_matrices() {
        // 1) Rectangular 6x4 matrix
        let m = 6usize;
        let n = 4usize;
        let mut a = vec![0.0f64; m * n];
        for i in 0..m {
            for j in 0..n {
                a[i * n + j] = ((i as f64 + 1.0) * 0.7 - (j as f64 + 0.3) * 1.1).sin()
                    + 0.25 * ((i * 3 + j * 5) as f64).cos();
            }
        }
        let svd = svd_thin_f64(&a, m, n).unwrap();
        // Reconstruct U * diag(S) * Vt
        let mut us = vec![0.0f64; m * svd.k];
        for i in 0..m {
            for j in 0..svd.k {
                us[i * svd.k + j] = svd.u[i * svd.k + j] * svd.s[j];
            }
        }
        let recon = matmul_f64(&us, &svd.vt, m, svd.k, n);
        let max_err = a
            .iter()
            .zip(recon.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f64, f64::max);
        assert!(max_err < 1e-13, "reconstruction max_err={max_err}");

        // Orthonormality U^T U = I, Vt Vt^T = I
        let utu = matmul_at_b_f64(&svd.u, &svd.u, m, svd.k, svd.k);
        let vvt = matmul_a_bt_f64(&svd.vt, &svd.vt, svd.k, n, svd.k);
        for i in 0..svd.k {
            for j in 0..svd.k {
                let target = if i == j { 1.0 } else { 0.0 };
                assert!((utu[i * svd.k + j] - target).abs() < 1e-13);
                assert!((vvt[i * svd.k + j] - target).abs() < 1e-13);
            }
        }

        // 2) Exact rank-3 matrix in 16x16 must have tail singular values < 1e-13 (essential for lossless additive-rank!)
        let d = 16usize;
        let r = 3usize;
        let mut b_fac = vec![0.0f64; d * r];
        let mut a_fac = vec![0.0f64; r * d];
        for i in 0..d {
            for j in 0..r {
                b_fac[i * r + j] = ((i * 7 + j * 11 + 1) as f64 * 0.31).sin();
                a_fac[j * d + i] = ((i * 5 + j * 13 + 2) as f64 * 0.27).cos();
            }
        }
        let low_rank = matmul_f64(&b_fac, &a_fac, d, r, d);
        let svd_lr = svd_thin_f64(&low_rank, d, d).unwrap();
        let tail_norm: f64 = svd_lr.s[r..].iter().map(|s| s * s).sum::<f64>().sqrt();
        assert!(
            tail_norm < 1e-12,
            "exact rank-{r} tail norm should be ~1e-15, got {tail_norm:.3e}"
        );
    }

    #[test]
    fn svd_wide_matrix_matches() {
        let m = 4usize;
        let n = 7usize;
        let a: Vec<f64> = (0..m * n)
            .map(|i| ((i as f64) * 0.43 + 0.1).sin())
            .collect();
        let svd = svd_thin_f64(&a, m, n).unwrap();
        assert_eq!(svd.k, m);
        let mut us = vec![0.0f64; m * m];
        for i in 0..m {
            for j in 0..m {
                us[i * m + j] = svd.u[i * m + j] * svd.s[j];
            }
        }
        let recon = matmul_f64(&us, &svd.vt, m, m, n);
        let max_err = a
            .iter()
            .zip(recon.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f64, f64::max);
        assert!(max_err < 1e-13, "wide reconstruction max_err={max_err}");
    }
}
