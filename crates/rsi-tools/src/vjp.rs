//! Pure-Rust `float64` analytical VJP for `Projection.head` + symmetric Jacobi SVD
//! principal subspace knee for `prior_solo_banks` (`optimizer_updates = 0`, zero autograd).

use crate::projection::ProjectionHead;
use crate::qp::orthonormal_basis;
use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};

/// High-precision `erf(x)` in `f64` (Sun/FDLIBM-style rational / Maclaurin + continued fraction,
/// accuracy < 1e-14 across the real line) so `gelu_f64` and `gelu_deriv_f64` match PyTorch `f64`.
pub fn erf_f64_exact(x: f64) -> f64 {
    if x == 0.0 {
        return 0.0;
    }
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let a = x.abs();
    if a > 6.0 {
        return sign;
    }
    if a < 2.2 {
        // Power series: erf(a) = (2/sqrt(pi)) * sum_{k=0}^inf (-1)^k a^(2k+1) / (k! (2k+1))
        let a2 = a * a;
        let mut term = a;
        let mut sum = a;
        for k in 1..60 {
            term *= -a2 / (k as f64);
            let add = term / (2 * k + 1) as f64;
            sum += add;
            if add.abs() <= 1e-16 * sum.abs() {
                break;
            }
        }
        sign * (2.0 / std::f64::consts::PI.sqrt()) * sum
    } else {
        // Complementary error function via Lentz continued fraction for erfc(a):
        // erfc(a) = (exp(-a^2) / sqrt(pi)) * 1 / (a + 1/2 / (a + 2/2 / (a + 3/2 / ...)))
        let mut b = a;
        let mut c = 1e300_f64;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..100 {
            let an = 0.5 * (i as f64);
            b = a;
            d = an * d + b;
            if d.abs() < 1e-300 {
                d = 1e-300;
            }
            c = b + an / c;
            if c.abs() < 1e-300 {
                c = 1e-300;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() < 1e-15 {
                break;
            }
        }
        let erfc = (-a * a).exp() * h / std::f64::consts::PI.sqrt();
        sign * (1.0 - erfc)
    }
}

#[inline]
pub fn gelu_f64(x: f64) -> f64 {
    0.5 * x * (1.0 + erf_f64_exact(x * std::f64::consts::FRAC_1_SQRT_2))
}

#[inline]
pub fn gelu_deriv_f64(x: f64) -> f64 {
    let inv_sqrt_2pi = 1.0 / (2.0 * std::f64::consts::PI).sqrt();
    let cdf = 0.5 * (1.0 + erf_f64_exact(x * std::f64::consts::FRAC_1_SQRT_2));
    let pdf = (-0.5 * x * x).exp() * inv_sqrt_2pi;
    cdf + x * pdf
}

/// Analytical VJP outputs for one `ProjectionHead` forward pass (`optimizer_updates = 0`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HeadVjp {
    pub unit_out: Vec<f64>,
    pub d_inp_weight: Vec<f64>,
    pub d_inp_bias: Option<Vec<f64>>,
    pub d_hidden_weights: Vec<Vec<f64>>,
    pub d_hidden_biases: Vec<Option<Vec<f64>>>,
    pub d_out_weight: Vec<f64>,
    pub d_out_bias: Option<Vec<f64>>,
    pub d_input: Vec<f64>,
}

fn linear_fwd_f64(
    w: &[f32],
    b: Option<&[f32]>,
    out_dim: usize,
    in_dim: usize,
    x: &[f64],
) -> Vec<f64> {
    let mut out = vec![0.0f64; out_dim];
    for o in 0..out_dim {
        let mut acc = b.map(|bv| bv[o] as f64).unwrap_or(0.0);
        let row = &w[o * in_dim..(o + 1) * in_dim];
        for i in 0..in_dim {
            acc += (row[i] as f64) * x[i];
        }
        out[o] = acc;
    }
    out
}

fn linear_vjp_f64(
    w: &[f32],
    has_bias: bool,
    out_dim: usize,
    in_dim: usize,
    x: &[f64],
    dy: &[f64],
) -> (Vec<f64>, Option<Vec<f64>>, Vec<f64>) {
    let mut dw = vec![0.0f64; out_dim * in_dim];
    let mut dx = vec![0.0f64; in_dim];
    for o in 0..out_dim {
        let dyo = dy[o];
        let row_w = &w[o * in_dim..(o + 1) * in_dim];
        let row_dw = &mut dw[o * in_dim..(o + 1) * in_dim];
        for i in 0..in_dim {
            row_dw[i] = dyo * x[i];
            dx[i] += (row_w[i] as f64) * dyo;
        }
    }
    let db = if has_bias { Some(dy.to_vec()) } else { None };
    (dw, db, dx)
}

/// Exact analytical `float64` forward + VJP of `ProjectionHead` for an upstream cotangent
/// `d_unit_out` (length `proj_dim`, e.g. `logit_scale * (a_good - a_bad)`).
pub fn projection_head_vjp_f64(
    head: &ProjectionHead,
    x: &[f64],
    d_unit_out: &[f64],
) -> Result<HeadVjp> {
    if x.len() != head.inp.in_dim {
        bail!("x len {} != inp.in_dim {}", x.len(), head.inp.in_dim);
    }
    if d_unit_out.len() != head.out.out_dim {
        bail!(
            "d_unit_out len {} != out.out_dim {}",
            d_unit_out.len(),
            head.out.out_dim
        );
    }

    // Forward pass (all in float64) matching `clm.heads.Head.forward`:
    //   x -> inp -> gelu -> [hidden[i] -> norms[i] -> gelu]* -> out -> L2-normalize
    let z0 = linear_fwd_f64(
        &head.inp.weight,
        head.inp.bias.as_deref(),
        head.inp.out_dim,
        head.inp.in_dim,
        x,
    );
    let mut cur: Vec<f64> = z0.iter().map(|&v| gelu_f64(v)).collect();

    let mut hid_inputs: Vec<Vec<f64>> = Vec::with_capacity(head.hidden.len());
    let mut hid_lin_out: Vec<Vec<f64>> = Vec::with_capacity(head.hidden.len());
    let mut hid_ln_stats: Vec<Option<(f64, f64)>> = Vec::with_capacity(head.hidden.len());
    let mut hid_pre_act: Vec<Vec<f64>> = Vec::with_capacity(head.hidden.len());

    for (idx, layer) in head.hidden.iter().enumerate() {
        hid_inputs.push(cur.clone());
        let lin_out = linear_fwd_f64(
            &layer.weight,
            layer.bias.as_deref(),
            layer.out_dim,
            layer.in_dim,
            &cur,
        );
        let (pre_act, stats) = if let Some(Some(ln)) = head.norms.get(idx) {
            let n = lin_out.len() as f64;
            let mean = lin_out.iter().sum::<f64>() / n;
            let var = lin_out
                .iter()
                .map(|&v| (v - mean) * (v - mean))
                .sum::<f64>()
                / n;
            let inv = 1.0 / (var + ln.eps as f64).sqrt();
            let normed: Vec<f64> = lin_out
                .iter()
                .enumerate()
                .map(|(i, &v)| (v - mean) * inv * (ln.weight[i] as f64) + (ln.bias[i] as f64))
                .collect();
            (normed, Some((mean, inv)))
        } else {
            (lin_out.clone(), None)
        };
        cur = pre_act.iter().map(|&v| gelu_f64(v)).collect();
        hid_lin_out.push(lin_out);
        hid_ln_stats.push(stats);
        hid_pre_act.push(pre_act);
    }

    let raw_out = linear_fwd_f64(
        &head.out.weight,
        head.out.bias.as_deref(),
        head.out.out_dim,
        head.out.in_dim,
        &cur,
    );
    let norm = raw_out
        .iter()
        .map(|&v| v * v)
        .sum::<f64>()
        .sqrt()
        .max(1e-12);
    let unit_out: Vec<f64> = raw_out.iter().map(|&v| v / norm).collect();

    // Reverse analytical VJP
    // 1) L2-normalize: d_raw = (d_unit - (d_unit . u) * u) / norm
    let dot_du: f64 = d_unit_out
        .iter()
        .zip(unit_out.iter())
        .map(|(&g, &u)| g * u)
        .sum();
    let d_raw: Vec<f64> = d_unit_out
        .iter()
        .zip(unit_out.iter())
        .map(|(&g, &u)| (g - dot_du * u) / norm)
        .collect();

    // 2) head.out
    let (d_out_weight, d_out_bias, mut d_cur) = linear_vjp_f64(
        &head.out.weight,
        head.out.bias.is_some(),
        head.out.out_dim,
        head.out.in_dim,
        &cur,
        &d_raw,
    );

    // 3) head.hidden + norms (reverse order)
    let mut d_hidden_weights = vec![Vec::new(); head.hidden.len()];
    let mut d_hidden_biases = vec![None; head.hidden.len()];
    for idx in (0..head.hidden.len()).rev() {
        let d_pre_act: Vec<f64> = d_cur
            .iter()
            .zip(hid_pre_act[idx].iter())
            .map(|(&g, &p)| g * gelu_deriv_f64(p))
            .collect();
        let d_lin_out: Vec<f64> = if let (Some(Some(ln)), Some((ln_mean, ln_inv_std))) =
            (head.norms.get(idx), hid_ln_stats[idx])
        {
            let lin_y = &hid_lin_out[idx];
            let n = lin_y.len() as f64;
            let xhat: Vec<f64> = lin_y.iter().map(|&v| (v - ln_mean) * ln_inv_std).collect();
            let dy_w: Vec<f64> = d_pre_act
                .iter()
                .enumerate()
                .map(|(i, &g)| g * (ln.weight[i] as f64))
                .collect();
            let sum_dyw: f64 = dy_w.iter().sum();
            let sum_dyw_xhat: f64 = dy_w.iter().zip(xhat.iter()).map(|(&a, &b)| a * b).sum();
            (0..lin_y.len())
                .map(|i| ln_inv_std * (dy_w[i] - (sum_dyw + xhat[i] * sum_dyw_xhat) / n))
                .collect()
        } else {
            d_pre_act
        };
        let layer = &head.hidden[idx];
        let (dw, db, dx) = linear_vjp_f64(
            &layer.weight,
            layer.bias.is_some(),
            layer.out_dim,
            layer.in_dim,
            &hid_inputs[idx],
            &d_lin_out,
        );
        d_hidden_weights[idx] = dw;
        d_hidden_biases[idx] = db;
        d_cur = dx;
    }

    // 4) GELU after inp
    let d_z0: Vec<f64> = d_cur
        .iter()
        .zip(z0.iter())
        .map(|(&g, &p)| g * gelu_deriv_f64(p))
        .collect();

    // 5) head.inp
    let (d_inp_weight, d_inp_bias, d_input) = linear_vjp_f64(
        &head.inp.weight,
        head.inp.bias.is_some(),
        head.inp.out_dim,
        head.inp.in_dim,
        x,
        &d_z0,
    );

    Ok(HeadVjp {
        unit_out,
        d_inp_weight,
        d_inp_bias,
        d_hidden_weights,
        d_hidden_biases,
        d_out_weight,
        d_out_bias,
        d_input,
    })
}

/// Classic cyclic Jacobi eigendecomposition for a symmetric `n x n` matrix `a` (row-major).
/// Returns `(eigenvalues_desc, eigenvectors_as_rows_desc)`.
pub fn symmetric_jacobi_eigh(a_in: &[f64], n: usize) -> Result<(Vec<f64>, Vec<Vec<f64>>)> {
    if a_in.len() != n * n {
        bail!(
            "symmetric_jacobi_eigh: expected {} elements, got {}",
            n * n,
            a_in.len()
        );
    }
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let mut a = a_in.to_vec();
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }

    let max_sweeps = 64;
    for _ in 0..max_sweeps {
        let mut max_off = 0.0f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                if apq.abs() > max_off {
                    max_off = apq.abs();
                }
                if apq.abs() < 1e-15 {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;

                for r in 0..n {
                    if r != p && r != q {
                        let arp = a[r * n + p];
                        let arq = a[r * n + q];
                        a[r * n + p] = c * arp - s * arq;
                        a[p * n + r] = a[r * n + p];
                        a[r * n + q] = s * arp + c * arq;
                        a[q * n + r] = a[r * n + q];
                    }
                }
                for r in 0..n {
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = c * vrp - s * vrq;
                    v[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
        if max_off < 1e-13 {
            break;
        }
    }

    let mut pairs: Vec<(f64, usize)> = (0..n).map(|i| (a[i * n + i], i)).collect();
    pairs.sort_by(|x, y| y.0.total_cmp(&x.0));
    let vals: Vec<f64> = pairs.iter().map(|&(val, _)| val).collect();
    let vecs: Vec<Vec<f64>> = pairs
        .iter()
        .map(|&(_, col)| (0..n).map(|r| v[r * n + col]).collect())
        .collect();
    Ok((vals, vecs))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SvdBankResult {
    pub singular_values: Vec<f64>,
    pub kept_rank: usize,
    pub captured_energy: f64,
    pub basis: Vec<Vec<f64>>,
}

/// Extract Tier-2 principal SVD subspace knee from a bank of row vectors (`m x d`),
/// optionally merged with Tier-1 exact nullspace rows via two-pass MGS.
pub fn svd_principal_subspace(
    rows: &[Vec<f64>],
    energy_ratio: f64,
    max_rank: Option<usize>,
    tier1_exact: &[Vec<f64>],
) -> Result<SvdBankResult> {
    if rows.is_empty() {
        let basis = orthonormal_basis(tier1_exact, 1e-12, tier1_exact.len());
        return Ok(SvdBankResult {
            singular_values: Vec::new(),
            kept_rank: basis.len(),
            captured_energy: 1.0,
            basis,
        });
    }
    let m = rows.len();
    let d = rows[0].len();
    for r in rows {
        if r.len() != d {
            bail!(
                "svd_principal_subspace: ragged row length {} != {}",
                r.len(),
                d
            );
        }
    }

    // Compute eigendecomposition on the smaller Gram matrix (m x m if m <= d else d x d)
    let (singular_values, right_vecs): (Vec<f64>, Vec<Vec<f64>>) = if m <= d {
        let mut gram = vec![0.0f64; m * m];
        for i in 0..m {
            for j in i..m {
                let dot: f64 = rows[i]
                    .iter()
                    .zip(rows[j].iter())
                    .map(|(&a, &b)| a * b)
                    .sum();
                gram[i * m + j] = dot;
                gram[j * m + i] = dot;
            }
        }
        let (eigs, u_vecs) = symmetric_jacobi_eigh(&gram, m)?;
        let mut svs = Vec::new();
        let mut v_rows = Vec::new();
        for (eig, u) in eigs.into_iter().zip(u_vecs) {
            let s = eig.max(0.0).sqrt();
            if s <= 1e-12 {
                continue;
            }
            let mut v = vec![0.0f64; d];
            for (i, &ui) in u.iter().enumerate() {
                for k in 0..d {
                    v[k] += ui * rows[i][k];
                }
            }
            for x in &mut v {
                *x /= s;
            }
            svs.push(s);
            v_rows.push(v);
        }
        (svs, v_rows)
    } else {
        let mut gram = vec![0.0f64; d * d];
        for r in rows {
            for i in 0..d {
                for j in i..d {
                    gram[i * d + j] += r[i] * r[j];
                }
            }
        }
        for i in 0..d {
            for j in 0..i {
                gram[i * d + j] = gram[j * d + i];
            }
        }
        let (eigs, v_vecs) = symmetric_jacobi_eigh(&gram, d)?;
        let mut svs = Vec::new();
        let mut v_rows = Vec::new();
        for (eig, v) in eigs.into_iter().zip(v_vecs) {
            let s = eig.max(0.0).sqrt();
            if s <= 1e-12 {
                continue;
            }
            svs.push(s);
            v_rows.push(v);
        }
        (svs, v_rows)
    };

    let total_energy: f64 = singular_values.iter().map(|s| s * s).sum();
    let cap = max_rank
        .unwrap_or(singular_values.len())
        .min(singular_values.len());
    let mut kept = 0usize;
    let mut acc_energy = 0.0f64;
    for &s in singular_values.iter().take(cap) {
        kept += 1;
        acc_energy += s * s;
        if total_energy > 0.0 && (acc_energy / total_energy) >= energy_ratio {
            break;
        }
    }

    let mut combined: Vec<Vec<f64>> = tier1_exact.to_vec();
    combined.extend(right_vecs.into_iter().take(kept));
    let cap_all = combined.len();
    let basis = orthonormal_basis(&combined, 1e-12, cap_all);

    Ok(SvdBankResult {
        singular_values,
        kept_rank: basis.len(),
        captured_energy: if total_energy > 0.0 {
            acc_energy / total_energy
        } else {
            1.0
        },
        basis,
    })
}

/// Exact analytical `float64` forward + VJP matching `vjp::head_vjp`.
pub fn head_vjp(head: &ProjectionHead, x: &[f64], d_unit_out: &[f64]) -> Result<HeadVjp> {
    projection_head_vjp_f64(head, x, d_unit_out)
}

/// Extract Tier-2 Jacobi SVD principal subspace knee + Tier-1 exact nullspace matching `vjp::build_svd_bank`.
pub fn build_svd_bank(
    rows: &[Vec<f64>],
    energy_ratio: f64,
    max_rank: Option<usize>,
    tier1_exact: &[Vec<f64>],
) -> Result<SvdBankResult> {
    svd_principal_subspace(rows, energy_ratio, max_rank, tier1_exact)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::projection::{LayerNorm1d, LinearLayer};

    fn toy_head() -> ProjectionHead {
        ProjectionHead {
            inp: LinearLayer {
                out_dim: 4,
                in_dim: 3,
                weight: vec![
                    0.3, -0.4, 0.5, -0.2, 0.7, 0.1, 0.6, 0.2, -0.3, -0.5, 0.4, 0.8,
                ],
                bias: Some(vec![0.1, -0.2, 0.05, 0.3]),
            },
            hidden: vec![LinearLayer {
                out_dim: 4,
                in_dim: 4,
                weight: vec![
                    0.2, -0.3, 0.4, 0.1, -0.5, 0.6, 0.2, -0.1, 0.3, 0.1, -0.4, 0.5, 0.1, -0.2, 0.3,
                    0.4,
                ],
                bias: Some(vec![-0.1, 0.2, 0.0, 0.15]),
            }],
            norms: vec![Some(LayerNorm1d {
                weight: vec![1.1, 0.9, 1.05, 0.95],
                bias: vec![0.02, -0.03, 0.01, 0.04],
                eps: 1e-5,
            })],
            out: LinearLayer {
                out_dim: 2,
                in_dim: 4,
                weight: vec![0.5, -0.4, 0.3, 0.2, -0.3, 0.6, -0.1, 0.4],
                bias: Some(vec![0.05, -0.05]),
            },
            logit_scale: 10.0,
            sha256: "test".into(),
        }
    }

    fn loss_of(head: &ProjectionHead, x: &[f64], cotangent: &[f64]) -> f64 {
        let v = projection_head_vjp_f64(head, x, cotangent).unwrap();
        v.unit_out
            .iter()
            .zip(cotangent.iter())
            .map(|(&u, &c)| u * c)
            .sum()
    }

    #[test]
    fn analytical_vjp_matches_central_finite_differences() {
        let head = toy_head();
        let x = vec![0.7, -1.2, 0.4];
        let cotangent = vec![1.3, -0.8];
        let vjp = projection_head_vjp_f64(&head, &x, &cotangent).unwrap();
        let eps = 1e-6;

        // Check d_input
        for i in 0..x.len() {
            let mut xp = x.clone();
            let mut xm = x.clone();
            xp[i] += eps;
            xm[i] -= eps;
            let fd =
                (loss_of(&head, &xp, &cotangent) - loss_of(&head, &xm, &cotangent)) / (2.0 * eps);
            assert!(
                (vjp.d_input[i] - fd).abs() < 1e-7,
                "d_input[{i}]: analytical={} fd={}",
                vjp.d_input[i],
                fd
            );
        }

        // Check d_out_weight (perturbed in f32? use small f32-representable step 1e-4)
        let eps_w = 1e-4f32;
        for i in 0..head.out.weight.len() {
            let mut hp = head.clone();
            let mut hm = head.clone();
            hp.out.weight[i] += eps_w;
            hm.out.weight[i] -= eps_w;
            let fd = (loss_of(&hp, &x, &cotangent) - loss_of(&hm, &x, &cotangent))
                / (2.0 * eps_w as f64);
            assert!(
                (vjp.d_out_weight[i] - fd).abs() < 5e-4,
                "d_out_weight[{i}]: analytical={} fd={}",
                vjp.d_out_weight[i],
                fd
            );
        }

        // Check d_inp_weight
        for i in 0..head.inp.weight.len() {
            let mut hp = head.clone();
            let mut hm = head.clone();
            hp.inp.weight[i] += eps_w;
            hm.inp.weight[i] -= eps_w;
            let fd = (loss_of(&hp, &x, &cotangent) - loss_of(&hm, &x, &cotangent))
                / (2.0 * eps_w as f64);
            assert!(
                (vjp.d_inp_weight[i] - fd).abs() < 5e-4,
                "d_inp_weight[{i}]: analytical={} fd={}",
                vjp.d_inp_weight[i],
                fd
            );
        }
    }

    #[test]
    fn svd_principal_subspace_extracts_exact_rank_and_energy() {
        // Rank-2 matrix embedded in R^4
        let rows = vec![
            vec![3.0, 0.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0, 0.0],
            vec![6.0, 2.0, 0.0, 0.0],
        ];
        let res = svd_principal_subspace(&rows, 0.99, None, &[]).unwrap();
        assert_eq!(res.kept_rank, 2);
        assert!(res.captured_energy >= 0.99);
        // Basis rows must be orthonormal
        let b0 = &res.basis[0];
        let b1 = &res.basis[1];
        let n0: f64 = b0.iter().map(|v| v * v).sum();
        let n1: f64 = b1.iter().map(|v| v * v).sum();
        let d01: f64 = b0.iter().zip(b1.iter()).map(|(a, b)| a * b).sum();
        assert!((n0 - 1.0).abs() < 1e-12);
        assert!((n1 - 1.0).abs() < 1e-12);
        assert!(d01.abs() < 1e-12);
    }
}
