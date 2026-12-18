//! Pure-Rust exact CPU reference implementations of all inference kernels.
//!
//! Provides golden mathematical reference implementations and verification
//! helpers for CUDA / GPU parity assertions.

use anyhow::{Result, bail};

/// Computes the maximum absolute difference between two slices.
pub fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(
        a.len(),
        b.len(),
        "slices must have the same length ({} vs {})",
        a.len(),
        b.len()
    );
    let mut max_diff = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let diff = (x - y).abs();
        if diff > max_diff {
            max_diff = diff;
        }
    }
    max_diff
}

/// Computes cosine similarity between two float vectors.
pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(
        a.len(),
        b.len(),
        "slices must have the same length ({} vs {})",
        a.len(),
        b.len()
    );
    let mut dot = 0.0f64;
    let mut norm_a = 0.0f64;
    let mut norm_b = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xd = x as f64;
        let yd = y as f64;
        dot += xd * yd;
        norm_a += xd * xd;
        norm_b += yd * yd;
    }
    let denom = (norm_a.sqrt() * norm_b.sqrt()).max(1e-12);
    (dot / denom) as f32
}

/// Exact Abramowitz & Stegun erf formula matching the CUDA device kernel.
#[allow(clippy::excessive_precision)]
pub fn exact_erf_f32(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let a = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * a);
    let poly = (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
        + 0.254829592)
        * t;
    sign * (1.0 - poly * (-a * a).exp())
}

/// Exact PyTorch GELU: `0.5 * x * (1 + erf(x / sqrt(2)))`.
pub fn gelu_f32(x: f32) -> f32 {
    0.5 * x * (1.0 + exact_erf_f32(x * std::f32::consts::FRAC_1_SQRT_2))
}

/// SiLU activation: `x / (1 + exp(-x))`.
pub fn silu_f32(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// 1. RWKV-7 recurrent state update and readout:
///
/// Recurrence relation:
/// ```text
/// S_t = S_{t-1} * w + (S_{t-1} * a) * b^T + v * k^T
/// y = S_t * r
/// ```
/// across `[batch, heads, head_dim]`.
#[allow(clippy::too_many_arguments)]
pub fn rwkv7_wkv_step_cpu(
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
) -> Result<()> {
    let bh = batch * heads;
    let vec_len = bh * head_dim;
    let mat_len = bh * head_dim * head_dim;

    if state.len() != mat_len {
        bail!("state len {} != expected {}", state.len(), mat_len);
    }
    if w.len() != vec_len || a.len() != vec_len || b_vec.len() != vec_len {
        bail!("input vector dimension mismatch");
    }
    if v.len() != vec_len || k.len() != vec_len || r.len() != vec_len || out_y.len() != vec_len {
        bail!("input/output vector dimension mismatch");
    }

    for bh_idx in 0..bh {
        let vec_base = bh_idx * head_dim;
        let mat_base = bh_idx * head_dim * head_dim;

        let w_h = &w[vec_base..vec_base + head_dim];
        let a_h = &a[vec_base..vec_base + head_dim];
        let b_h = &b_vec[vec_base..vec_base + head_dim];
        let v_h = &v[vec_base..vec_base + head_dim];
        let k_h = &k[vec_base..vec_base + head_dim];
        let r_h = &r[vec_base..vec_base + head_dim];
        let out_y_h = &mut out_y[vec_base..vec_base + head_dim];

        // Process each row i
        for i in 0..head_dim {
            let row_offset = mat_base + i * head_dim;

            // 1. Compute u_i = sum_c S_{t-1}[i, c] * a[c]
            let mut u_i = 0.0f32;
            for c in 0..head_dim {
                u_i += state[row_offset + c] * a_h[c];
            }

            let v_i = v_h[i];

            // 2. Update S_t[i, j] and compute readout y_i = sum_j S_t[i, j] * r[j]
            let mut y_i = 0.0f32;
            for j in 0..head_dim {
                let s_prev = state[row_offset + j];
                let s_new = s_prev * w_h[j] + u_i * b_h[j] + v_i * k_h[j];
                state[row_offset + j] = s_new;
                y_i += s_new * r_h[j];
            }
            out_y_h[i] = y_i;
        }
    }

    Ok(())
}

/// 2. Gated DeltaNet (GDN) recurrent state update and readout:
///
/// Recurrence relation:
/// ```text
/// S_t = alpha * S_{t-1} * (I - beta * k k^T) + beta * v k^T
///     = alpha * S_{t-1} + beta * (v - alpha * (S_{t-1} * k)) k^T
/// y = S_t * q
/// ```
/// across `[batch, d_v, d_k]`.
#[allow(clippy::too_many_arguments)]
pub fn gdn_state_step_cpu(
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
) -> Result<()> {
    let mat_len = batch * d_v * d_k;
    let k_len = batch * d_k;
    let v_len = batch * d_v;

    if state.len() != mat_len {
        bail!("state len {} != expected {}", state.len(), mat_len);
    }
    if k.len() != k_len || q.len() != k_len {
        bail!("k/q len mismatch: expected {}", k_len);
    }
    if v.len() != v_len || out_y.len() != v_len {
        bail!("v/out_y len mismatch: expected {}", v_len);
    }
    if alpha.len() != batch || beta.len() != batch {
        bail!("alpha/beta len mismatch: expected batch size {}", batch);
    }

    for b in 0..batch {
        let a_val = alpha[b];
        let b_val = beta[b];
        let k_base = b * d_k;
        let v_base = b * d_v;
        let mat_base = b * d_v * d_k;

        let k_b = &k[k_base..k_base + d_k];
        let q_b = &q[k_base..k_base + d_k];
        let v_b = &v[v_base..v_base + d_v];
        let out_y_b = &mut out_y[v_base..v_base + d_v];

        for i in 0..d_v {
            let row_offset = mat_base + i * d_k;

            // Compute u_i = sum_c S_{t-1}[i, c] * k[c]
            let mut u_i = 0.0f32;
            for c in 0..d_k {
                u_i += state[row_offset + c] * k_b[c];
            }

            let delta_i = b_val * (v_b[i] - a_val * u_i);

            // Update S_t[i, j] and compute readout y_i = sum_j S_t[i, j] * q[j]
            let mut y_i = 0.0f32;
            for j in 0..d_k {
                let s_new = a_val * state[row_offset + j] + delta_i * k_b[j];
                state[row_offset + j] = s_new;
                y_i += s_new * q_b[j];
            }
            out_y_b[i] = y_i;
        }
    }

    Ok(())
}

/// 3a. Qwen3-8B / CLM-v0.1-8B RMSNorm:
///
/// `out[b, j] = (x[b, j] / sqrt(mean(x[b]^2) + eps)) * weight[j]`
pub fn qwen3_rmsnorm_cpu(
    x: &[f32],
    weight: &[f32],
    out: &mut [f32],
    batch: usize,
    hidden_dim: usize,
    eps: f32,
) -> Result<()> {
    let total = batch * hidden_dim;
    if x.len() != total || out.len() != total {
        bail!("x/out len {} != expected {}", x.len(), total);
    }
    if weight.len() != hidden_dim {
        bail!("weight len {} != expected {}", weight.len(), hidden_dim);
    }

    for b in 0..batch {
        let base = b * hidden_dim;
        let x_b = &x[base..base + hidden_dim];
        let out_b = &mut out[base..base + hidden_dim];

        let sum_sq: f32 = x_b.iter().map(|&v| v * v).sum();
        let mean_sq = sum_sq / (hidden_dim as f32);
        let inv_rms = 1.0f32 / (mean_sq + eps).sqrt();

        for j in 0..hidden_dim {
            out_b[j] = x_b[j] * inv_rms * weight[j];
        }
    }

    Ok(())
}

/// 3b. Qwen3-8B / CLM-v0.1-8B SwiGLU activation:
///
/// `out[i] = silu(gate[i]) * up[i]`
pub fn qwen3_swiglu_cpu(gate: &[f32], up: &[f32], out: &mut [f32]) -> Result<()> {
    if gate.len() != up.len() || gate.len() != out.len() {
        bail!(
            "swiglu length mismatch: gate {}, up {}, out {}",
            gate.len(),
            up.len(),
            out.len()
        );
    }
    for ((g, u), o) in gate.iter().zip(up.iter()).zip(out.iter_mut()) {
        *o = silu_f32(*g) * *u;
    }
    Ok(())
}

/// 3c. Qwen3-8B / CLM-v0.1-8B Rotary Position Embedding (RoPE):
///
/// Applies 2D rotary embedding on contiguous even-odd pairs in `head_dim`.
#[allow(clippy::too_many_arguments)]
pub fn qwen3_rope_cpu(
    x: &[f32],
    out: &mut [f32],
    positions: Option<&[i32]>,
    default_pos: i32,
    batch: usize,
    num_heads: usize,
    head_dim: usize,
    theta_base: f32,
) -> Result<()> {
    if !head_dim.is_multiple_of(2) {
        bail!("head_dim must be even for RoPE, got {}", head_dim);
    }
    let total = batch * num_heads * head_dim;
    if x.len() != total || out.len() != total {
        bail!("x/out len {} != expected {}", x.len(), total);
    }
    if positions.is_some_and(|pos| pos.len() != batch) {
        bail!("positions len != batch {}", batch);
    }

    let half_d = head_dim / 2;

    for b in 0..batch {
        let pos = positions.map(|p| p[b]).unwrap_or(default_pos);
        for h in 0..num_heads {
            let bh_base = b * (num_heads * head_dim) + h * head_dim;
            for pair in 0..half_d {
                let exponent = -2.0f32 * (pair as f32) / (head_dim as f32);
                let theta = theta_base.powf(exponent);
                let angle = (pos as f32) * theta;
                let c = angle.cos();
                let s = angle.sin();

                let elem0 = bh_base + 2 * pair;
                let elem1 = elem0 + 1;

                let x0 = x[elem0];
                let x1 = x[elem1];

                out[elem0] = x0 * c - x1 * s;
                out[elem1] = x0 * s + x1 * c;
            }
        }
    }

    Ok(())
}

/// 4. Projection.head linear layer + exact GELU:
///
/// `out = GELU(x * weight^T + bias)`
#[allow(clippy::too_many_arguments)]
pub fn projection_linear_gelu_cpu(
    x: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
    batch: usize,
    in_features: usize,
    out_features: usize,
) -> Result<()> {
    if x.len() != batch * in_features {
        bail!("x len {} != {}", x.len(), batch * in_features);
    }
    if weight.len() != out_features * in_features {
        bail!(
            "weight len {} != {}",
            weight.len(),
            out_features * in_features
        );
    }
    if bias.is_some_and(|b| b.len() != out_features) {
        bail!("bias len != {}", out_features);
    }
    if out.len() != batch * out_features {
        bail!("out len {} != {}", out.len(), batch * out_features);
    }

    for b in 0..batch {
        let x_b = &x[b * in_features..(b + 1) * in_features];
        let out_b = &mut out[b * out_features..(b + 1) * out_features];

        for o in 0..out_features {
            let w_row = &weight[o * in_features..(o + 1) * in_features];
            let mut acc = bias.map(|b_slice| b_slice[o]).unwrap_or(0.0f32);
            for (&xi, &wi) in x_b.iter().zip(w_row.iter()) {
                acc += xi * wi;
            }
            out_b[o] = gelu_f32(acc);
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn projection_linear_cpu(
    x: &[f32],
    weight: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
    batch: usize,
    in_features: usize,
    out_features: usize,
) -> Result<()> {
    if x.len() != batch * in_features {
        bail!("x len {} != {}", x.len(), batch * in_features);
    }
    if weight.len() != out_features * in_features {
        bail!(
            "weight len {} != {}",
            weight.len(),
            out_features * in_features
        );
    }
    if bias.is_some_and(|b| b.len() != out_features) {
        bail!("bias len != {}", out_features);
    }
    if out.len() != batch * out_features {
        bail!("out len {} != {}", out.len(), batch * out_features);
    }

    for b in 0..batch {
        let x_b = &x[b * in_features..(b + 1) * in_features];
        let out_b = &mut out[b * out_features..(b + 1) * out_features];

        for o in 0..out_features {
            let w_row = &weight[o * in_features..(o + 1) * in_features];
            let mut acc = bias.map(|b_slice| b_slice[o]).unwrap_or(0.0f32);
            for (&xi, &wi) in x_b.iter().zip(w_row.iter()) {
                acc += xi * wi;
            }
            out_b[o] = acc;
        }
    }

    Ok(())
}

pub fn layernorm_1d_cpu(
    x: &[f32],
    weight: Option<&[f32]>,
    bias: Option<&[f32]>,
    out: &mut [f32],
    batch: usize,
    dim: usize,
    eps: f32,
) -> Result<()> {
    if x.len() != batch * dim || out.len() != batch * dim {
        bail!("buffer length mismatch for layernorm_1d_cpu");
    }
    for b in 0..batch {
        let x_b = &x[b * dim..(b + 1) * dim];
        let out_b = &mut out[b * dim..(b + 1) * dim];

        let mean = x_b.iter().sum::<f32>() / (dim as f32);
        let var = x_b
            .iter()
            .map(|&v| {
                let d = v - mean;
                d * d
            })
            .sum::<f32>()
            / (dim as f32);
        let inv_std = 1.0f32 / (var + eps).sqrt();

        for j in 0..dim {
            let w = weight.map(|w_slice| w_slice[j]).unwrap_or(1.0f32);
            let bi = bias.map(|b_slice| b_slice[j]).unwrap_or(0.0f32);
            out_b[j] = (x_b[j] - mean) * inv_std * w + bi;
        }
    }
    Ok(())
}

pub fn l2_normalize_scale_cpu(
    x: &[f32],
    out: &mut [f32],
    batch: usize,
    dim: usize,
    logit_scale: f32,
) -> Result<()> {
    if x.len() != batch * dim || out.len() != batch * dim {
        bail!("buffer length mismatch for l2_normalize_scale_cpu");
    }
    for b in 0..batch {
        let x_b = &x[b * dim..(b + 1) * dim];
        let out_b = &mut out[b * dim..(b + 1) * dim];

        let sum_sq: f32 = x_b.iter().map(|&v| v * v).sum();
        let norm = sum_sq.sqrt().max(1e-12f32);
        let inv_norm = logit_scale / norm;

        for j in 0..dim {
            out_b[j] = x_b[j] * inv_norm;
        }
    }
    Ok(())
}
