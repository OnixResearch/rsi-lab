//! Pure-Rust + CUDA Deep Upper-Layer (`L12–L23`) Weight Engine for `RWKV7-G1j-1.5B`.
//!
//! Provides two native zero-Python weight-editing engines operating directly on
//! [`ResidentRwkv7G1jModel`] (CPU reference + live NVIDIA CUDA/cuBLAS):
//!
//! 1. **Engine A — Deep `L12–L23` Algebraic Weight-Space Programming (`optimizer_updates = 0`):**
//!    - Captures per-layer activations on Retention Anchor trajectories (`att.output` input,
//!      `ffn.value` input `relu(k)^2`, `ffn.key` input, and `lm_head` post-norm hidden) and
//!      builds exact `f64` orthonormal principal bases `U_anchor,l` & orthogonal nullspace
//!      projectors `P_null,l = I - U_anchor,l U_anchor,l^T`.
//!    - Runs one analytical VJP pullback across `L23 -> L12` on disjoint Forge coding sequences
//!      (frozen `W_0`, `optimizer_updates = 0`), solves exact `f64` ridge/Woodbury normal
//!      equations per layer, projects every delta strictly into the anchor nullspace
//!      (`ΔW_safe,l = ΔW_raw,l · P_null,l`), and folds directly into BF16 weights.
//!
//! 2. **Engine B — Native Pure-Rust/CUDA Deep `L12–L23` LoRA Trainer (`optimizer_updates > 0`):**
//!    - Exact full-sequence BPTT forward + backward propagation across all upper blocks
//!      `L12–L23` + `final_norm` + `lm_head` (including LayerNorm backward, `relu^2` FFN
//!      backward, token-shift backward, RWKV-7 `wkv7` reverse-time BPTT, GroupNorm + `r_k`
//!      bonus + gate backward, `prep_kk_k` backward, and `v_mix`/`w`/`a`/`g` backward)
//!      using `cuBLAS` + runtime-compiled CUDA kernels.
//!    - Zero-initialized rank-`r` (`B = 0`, deterministic scaled `A`) LoRA adapters on
//!      `L12–L23` `att.output` (`o_proj`), `ffn.key`, and `ffn.value` with AdamW, cosine LR
//!      decay, and global gradient norm clipping.
//!    - Supports BOTH **unprojected merge** (`W_0 + scale · B A`) AND **algebraic nullspace-
//!      projected merge** (`W_0 + scale · (B A) · P_null(H_anchor)` = `W_0 + scale · B (A P_null)`),
//!      with exact `0.0` birth drift when `B = 0` or `scale = 0.0`.

use std::collections::HashMap;
use std::ffi::CString;
use std::fs;
use std::os::raw::{c_char, c_int, c_void};
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::cpu_ref::layernorm_1d_cpu;
use crate::cublas::CublasHandle;
use crate::driver::{CudaBuf, CudaContext, CudaError};
use crate::g1j_gpu::{
    CpuG1jLayer, GpuG1jLayer, ResidentRwkv7G1jModel, bf16_to_f32_scalar, f32_to_bf16_rne,
};

// ============================================================================
// Self-Contained Custom CUDA Backward & Utility Kernels
// ============================================================================

const DEEP_WEIGHT_KERNELS_CU: &str = r#"
extern "C" {

__device__ __forceinline__ float dw_sigmoid(float x) {
    return (x >= 0.0f) ? (1.0f / (1.0f + expf(-x))) : (expf(x) / (1.0f + expf(x)));
}

__global__ void dw_zero_f32(float* __restrict__ x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = 0.0f;
}

__global__ void dw_scale_inplace_f32(float* __restrict__ x, float alpha, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= alpha;
}

__global__ void dw_add_scaled_f32(
    float* __restrict__ y,
    const float* __restrict__ x,
    float alpha,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += alpha * x[i];
}

__global__ void dw_transpose_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int rows,
    int cols
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;
    if (idx >= total) return;
    int r = idx / cols;
    int c = idx % cols;
    dst[c * rows + r] = src[idx];
}

__global__ void dw_gather_rows_f32(
    const float* __restrict__ src,
    const int* __restrict__ indices,
    float* __restrict__ dst,
    int m,
    int dim
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = m * dim;
    if (idx >= total) return;
    int row = idx / dim;
    int c = idx % dim;
    dst[idx] = src[indices[row] * dim + c];
}

__global__ void dw_scatter_rows_f32(
    const float* __restrict__ src,
    const int* __restrict__ indices,
    float* __restrict__ dst,
    int m,
    int dim
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = m * dim;
    if (idx >= total) return;
    int row = idx / dim;
    int c = idx % dim;
    dst[indices[row] * dim + c] = src[idx];
}

// Copy [m, chunk_cols] slab into columns [col_offset..col_offset+chunk_cols] of [m, total_cols]
__global__ void dw_copy_cols_to_full_f32(
    const float* __restrict__ slab,
    float* __restrict__ full,
    int m,
    int chunk_cols,
    int total_cols,
    int col_offset
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = m * chunk_cols;
    if (idx >= total) return;
    int r = idx / chunk_cols;
    int c = idx % chunk_cols;
    full[(size_t)r * (size_t)total_cols + (size_t)(col_offset + c)] = slab[idx];
}

// Copy columns [col_offset..col_offset+chunk_cols] of [m, total_cols] into [m, chunk_cols] slab
__global__ void dw_copy_cols_from_full_f32(
    const float* __restrict__ full,
    float* __restrict__ slab,
    int m,
    int chunk_cols,
    int total_cols,
    int col_offset
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = m * chunk_cols;
    if (idx >= total) return;
    int r = idx / chunk_cols;
    int c = idx % chunk_cols;
    slab[idx] = full[(size_t)r * (size_t)total_cols + (size_t)(col_offset + c)];
}

// Fused cross-entropy forward loss + in-place dlogits = (softmax(logits) - one_hot(target)) * inv_scale
__global__ void dw_cross_entropy_fwd_bwd_f32(
    float* __restrict__ logits,
    const int* __restrict__ targets,
    float* __restrict__ losses_out,
    int m,
    int vocab,
    float inv_scale
) {
    int r = blockIdx.x;
    if (r >= m) return;
    int tid = threadIdx.x;
    int nthreads = blockDim.x;
    float* row = logits + (size_t)r * (size_t)vocab;

    float local_max = -1e30f;
    for (int v = tid; v < vocab; v += nthreads) {
        float val = row[v];
        if (val > local_max) local_max = val;
    }
    for (int off = 16; off > 0; off >>= 1) {
        float other = __shfl_down_sync(0xffffffff, local_max, off);
        if (other > local_max) local_max = other;
    }
    __shared__ float sh[32];
    int lane = tid & 31;
    int wid = tid >> 5;
    if (lane == 0) sh[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        int nw = (nthreads + 31) >> 5;
        float v = (tid < nw) ? sh[tid] : -1e30f;
        for (int off = 16; off > 0; off >>= 1) {
            float o = __shfl_down_sync(0xffffffff, v, off);
            if (o > v) v = o;
        }
        if (tid == 0) sh[0] = v;
    }
    __syncthreads();
    float max_val = sh[0];

    double local_sum = 0.0;
    for (int v = tid; v < vocab; v += nthreads) {
        local_sum += exp((double)row[v] - (double)max_val);
    }
    __shared__ double sh_d[32];
    for (int off = 16; off > 0; off >>= 1) {
        local_sum += __shfl_down_sync(0xffffffff, local_sum, off);
    }
    if (lane == 0) sh_d[wid] = local_sum;
    __syncthreads();
    if (wid == 0) {
        int nw = (nthreads + 31) >> 5;
        double v = (tid < nw) ? sh_d[tid] : 0.0;
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffff, v, off);
        }
        if (tid == 0) sh_d[0] = (double)max_val + log(v);
    }
    __syncthreads();
    double lse_d = sh_d[0];
    int tgt = targets[r];
    if (tid == 0) {
        double loss_d = lse_d - (double)row[tgt];
        float hi = (float)loss_d;
        float lo = (float)(loss_d - (double)hi);
        losses_out[2 * r] = hi;
        losses_out[2 * r + 1] = lo;
    }
    __syncthreads();
    for (int v = tid; v < vocab; v += nthreads) {
        float p = (float)exp((double)row[v] - lse_d);
        row[v] = (p - ((v == tgt) ? 1.0f : 0.0f)) * inv_scale;
    }
}

// 1D LayerNorm backward (1 block per row)
__global__ void dw_layernorm_1d_bwd_f32(
    const float* __restrict__ x,
    const float* __restrict__ dy,
    const float* __restrict__ weight,
    float* __restrict__ dx_out,
    int add_to_dx,
    int batch,
    int dim,
    float eps
) {
    int b = blockIdx.x;
    if (b >= batch) return;
    int tid = threadIdx.x;
    int nthreads = blockDim.x;
    int base = b * dim;
    __shared__ float sh[32];
    int lane = tid & 31;
    int wid = tid >> 5;
    int nw = (nthreads + 31) >> 5;

    float sum = 0.0f;
    for (int j = tid; j < dim; j += nthreads) sum += x[base + j];
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xffffffff, sum, off);
    if (lane == 0) sh[wid] = sum;
    __syncthreads();
    if (wid == 0) {
        float v = (tid < nw) ? sh[tid] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        if (tid == 0) sh[0] = v / (float)dim;
    }
    __syncthreads();
    float mean = sh[0];

    float sum_sq = 0.0f;
    for (int j = tid; j < dim; j += nthreads) {
        float d = x[base + j] - mean;
        sum_sq += d * d;
    }
    for (int off = 16; off > 0; off >>= 1) sum_sq += __shfl_down_sync(0xffffffff, sum_sq, off);
    if (lane == 0) sh[wid] = sum_sq;
    __syncthreads();
    if (wid == 0) {
        float v = (tid < nw) ? sh[tid] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        if (tid == 0) sh[0] = 1.0f / sqrtf(v / (float)dim + eps);
    }
    __syncthreads();
    float inv_std = sh[0];

    float sg = 0.0f;
    float sgx = 0.0f;
    for (int j = tid; j < dim; j += nthreads) {
        float xhat = (x[base + j] - mean) * inv_std;
        float g = dy[base + j] * weight[j];
        sg += g;
        sgx += g * xhat;
    }
    for (int off = 16; off > 0; off >>= 1) {
        sg += __shfl_down_sync(0xffffffff, sg, off);
        sgx += __shfl_down_sync(0xffffffff, sgx, off);
    }
    __shared__ float sh2[32];
    if (lane == 0) {
        sh[wid] = sg;
        sh2[wid] = sgx;
    }
    __syncthreads();
    if (wid == 0) {
        float v1 = (tid < nw) ? sh[tid] : 0.0f;
        float v2 = (tid < nw) ? sh2[tid] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            v1 += __shfl_down_sync(0xffffffff, v1, off);
            v2 += __shfl_down_sync(0xffffffff, v2, off);
        }
        if (tid == 0) {
            sh[0] = v1;
            sh2[0] = v2;
        }
    }
    __syncthreads();
    float tot_sg = sh[0];
    float tot_sgx = sh2[0];
    float scale = inv_std / (float)dim;

    for (int j = tid; j < dim; j += nthreads) {
        float xhat = (x[base + j] - mean) * inv_std;
        float g = dy[base + j] * weight[j];
        float dx = scale * ((float)dim * g - tot_sg - xhat * tot_sgx);
        if (add_to_dx) {
            dx_out[base + j] += dx;
        } else {
            dx_out[base + j] = dx;
        }
    }
}

__global__ void dw_sqrelu_bwd_f32(
    const float* __restrict__ pre,
    const float* __restrict__ d_act,
    float* __restrict__ d_pre,
    int total
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        float v = pre[i];
        d_pre[i] = (v > 0.0f) ? (d_act[i] * 2.0f * v) : 0.0f;
    }
}

__global__ void dw_token_shift_bwd_f32(
    const float* __restrict__ dxm,
    const float* __restrict__ x_factor,
    float* __restrict__ dn_out,
    int add_to_dn,
    int T,
    int C
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * C;
    if (idx >= total) return;
    int t = idx / C;
    int c = idx % C;
    float f = x_factor[c];
    float g = (1.0f - f) * dxm[idx];
    if (t + 1 < T) {
        g += f * dxm[(t + 1) * C + c];
    }
    if (add_to_dn) {
        dn_out[idx] += g;
    } else {
        dn_out[idx] = g;
    }
}

// Separate-output v_mix forward preserving v_raw
__global__ void dw_v_mix_fwd_f32(
    const float* __restrict__ v_raw,
    const float* __restrict__ v_first,
    const float* __restrict__ vg_raw,
    const float* __restrict__ bias,
    float* __restrict__ v_out,
    int T,
    int C
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * C) return;
    int c = idx % C;
    float sig = dw_sigmoid(vg_raw[idx] + bias[c]);
    float vr = v_raw[idx];
    v_out[idx] = vr + (v_first[idx] - vr) * sig;
}

__global__ void dw_v_mix_bwd_f32(
    const float* __restrict__ v_raw,
    const float* __restrict__ v_first,
    const float* __restrict__ vg_raw,
    const float* __restrict__ bias,
    const float* __restrict__ dv_out,
    float* __restrict__ dv_raw,
    float* __restrict__ dvg_raw,
    int T,
    int C
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * C) return;
    int c = idx % C;
    float sig = dw_sigmoid(vg_raw[idx] + bias[c]);
    float dvo = dv_out[idx];
    dv_raw[idx] = dvo * (1.0f - sig);
    dvg_raw[idx] = dvo * (v_first[idx] - v_raw[idx]) * sig * (1.0f - sig);
}

__global__ void dw_decay_exp_bwd_f32(
    const float* __restrict__ w_raw,
    const float* __restrict__ bias,
    const float* __restrict__ w_exp,
    const float* __restrict__ dw_exp,
    float* __restrict__ dw_raw,
    int T,
    int C
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * C) return;
    int c = idx % C;
    float sig = dw_sigmoid(w_raw[idx] + bias[c]);
    dw_raw[idx] = dw_exp[idx] * w_exp[idx] * (-0.60653067f) * sig * (1.0f - sig);
}

__global__ void dw_a_act_bwd_f32(
    const float* __restrict__ a_out,
    const float* __restrict__ da_out,
    float* __restrict__ da_raw,
    int total
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        float a = a_out[i];
        da_raw[i] = da_out[i] * a * (1.0f - a);
    }
}

__global__ void dw_tanh_bwd_f32(
    const float* __restrict__ tanh_out,
    const float* __restrict__ d_out,
    float* __restrict__ d_in,
    int total
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        float t = tanh_out[i];
        d_in[i] = d_out[i] * (1.0f - t * t);
    }
}

__global__ void dw_sigmoid_bwd_f32(
    const float* __restrict__ sig_out,
    const float* __restrict__ d_out,
    float* __restrict__ d_in,
    int total
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        float s = sig_out[i];
        d_in[i] = d_out[i] * s * (1.0f - s);
    }
}

// Separate-output prep_kk_k forward preserving k_raw
__global__ void dw_prep_kk_k_fwd_f32(
    const float* __restrict__ k_raw,
    const float* __restrict__ a,
    const float* __restrict__ k_k,
    const float* __restrict__ k_a,
    float* __restrict__ out_kk,
    float* __restrict__ out_k_scaled,
    int T,
    int heads,
    int head_dim
) {
    int global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    int th = global_tid >> 5;
    int lane = global_tid & 31;
    if (th >= T * heads) return;
    int h = th % heads;
    int base = th * head_dim;
    int h_base = h * head_dim;

    float sum_sq = 0.0f;
    for (int d = lane; d < head_dim; d += 32) {
        float sc = k_raw[base + d] * k_k[h_base + d];
        sum_sq += sc * sc;
    }
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, off);
    }
    float norm = sqrtf(sum_sq);
    if (norm < 1e-12f) norm = 1e-12f;
    float inv_norm = 1.0f / norm;
    for (int d = lane; d < head_dim; d += 32) {
        float kv = k_raw[base + d];
        out_kk[base + d] = kv * k_k[h_base + d] * inv_norm;
        out_k_scaled[base + d] = kv * (1.0f + (a[base + d] - 1.0f) * k_a[h_base + d]);
    }
}

__global__ void dw_prep_kk_k_bwd_f32(
    const float* __restrict__ k_raw,
    const float* __restrict__ a,
    const float* __restrict__ k_k,
    const float* __restrict__ k_a,
    const float* __restrict__ kk,
    const float* __restrict__ dk_scaled,
    const float* __restrict__ dkk,
    float* __restrict__ dk_raw,
    float* __restrict__ da_inout,
    int T,
    int heads,
    int head_dim
) {
    int global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    int th = global_tid >> 5;
    int lane = global_tid & 31;
    if (th >= T * heads) return;
    int h = th % heads;
    int base = th * head_dim;
    int h_base = h * head_dim;

    float sum_sq = 0.0f;
    float dot = 0.0f;
    for (int d = lane; d < head_dim; d += 32) {
        float sc = k_raw[base + d] * k_k[h_base + d];
        sum_sq += sc * sc;
        dot += dkk[base + d] * kk[base + d];
    }
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, off);
        dot += __shfl_xor_sync(0xffffffff, dot, off);
    }
    float raw_norm = sqrtf(sum_sq);
    bool clamped = (raw_norm < 1e-12f);
    float inv_norm = 1.0f / (clamped ? 1e-12f : raw_norm);

    for (int d = lane; d < head_dim; d += 32) {
        float kv = k_raw[base + d];
        float dks = dk_scaled[base + d];
        da_inout[base + d] += dks * kv * k_a[h_base + d];
        float dk1 = dks * (1.0f + (a[base + d] - 1.0f) * k_a[h_base + d]);
        float du = clamped ? (dkk[base + d] * inv_norm) : ((dkk[base + d] - kk[base + d] * dot) * inv_norm);
        dk_raw[base + d] = dk1 + du * k_k[h_base + d];
    }
}

// Separate-output GroupNorm + r_k bonus + gate forward preserving y_wkv
__global__ void dw_gnorm_bonus_gate_fwd_f32(
    const float* __restrict__ y_wkv,
    const float* __restrict__ r,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ r_k,
    const float* __restrict__ g_norm_w,
    const float* __restrict__ g_norm_b,
    float* __restrict__ y_out,
    int T,
    int heads,
    int head_dim,
    float group_eps
) {
    int global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    int th = global_tid >> 5;
    int lane = global_tid & 31;
    if (th >= T * heads) return;
    int h = th % heads;
    int base = th * head_dim;
    int h_base = h * head_dim;

    float sum = 0.0f;
    for (int d = lane; d < head_dim; d += 32) sum += y_wkv[base + d];
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, off);
    float mean = sum / (float)head_dim;

    float var_sum = 0.0f;
    float alpha = 0.0f;
    for (int d = lane; d < head_dim; d += 32) {
        float diff = y_wkv[base + d] - mean;
        var_sum += diff * diff;
        alpha += r[base + d] * k[base + d] * r_k[h_base + d];
    }
    for (int off = 16; off > 0; off >>= 1) {
        var_sum += __shfl_xor_sync(0xffffffff, var_sum, off);
        alpha += __shfl_xor_sync(0xffffffff, alpha, off);
    }
    float inv_std = 1.0f / sqrtf(var_sum / (float)head_dim + group_eps);

    for (int d = lane; d < head_dim; d += 32) {
        float gn = (y_wkv[base + d] - mean) * inv_std * g_norm_w[h_base + d] + g_norm_b[h_base + d];
        y_out[base + d] = (gn + alpha * v[base + d]) * g[base + d];
    }
}

__global__ void dw_gnorm_bonus_gate_bwd_f32(
    const float* __restrict__ y_wkv,
    const float* __restrict__ r,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ r_k,
    const float* __restrict__ g_norm_w,
    const float* __restrict__ g_norm_b,
    const float* __restrict__ dy_out,
    float* __restrict__ dy_wkv,
    float* __restrict__ dr_bonus,
    float* __restrict__ dk_bonus,
    float* __restrict__ dv_bonus,
    float* __restrict__ dg,
    int T,
    int heads,
    int head_dim,
    float group_eps
) {
    int global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    int th = global_tid >> 5;
    int lane = global_tid & 31;
    if (th >= T * heads) return;
    int h = th % heads;
    int base = th * head_dim;
    int h_base = h * head_dim;

    float sum = 0.0f;
    for (int d = lane; d < head_dim; d += 32) sum += y_wkv[base + d];
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffff, sum, off);
    float mean = sum / (float)head_dim;

    float var_sum = 0.0f;
    float alpha = 0.0f;
    for (int d = lane; d < head_dim; d += 32) {
        float diff = y_wkv[base + d] - mean;
        var_sum += diff * diff;
        alpha += r[base + d] * k[base + d] * r_k[h_base + d];
    }
    for (int off = 16; off > 0; off >>= 1) {
        var_sum += __shfl_xor_sync(0xffffffff, var_sum, off);
        alpha += __shfl_xor_sync(0xffffffff, alpha, off);
    }
    float inv_std = 1.0f / sqrtf(var_sum / (float)head_dim + group_eps);

    float d_alpha = 0.0f;
    float sum_gw = 0.0f;
    float sum_gwx = 0.0f;
    for (int d = lane; d < head_dim; d += 32) {
        float xhat = (y_wkv[base + d] - mean) * inv_std;
        float gn = xhat * g_norm_w[h_base + d] + g_norm_b[h_base + d];
        float dyo = dy_out[base + d];
        dg[base + d] = dyo * (gn + alpha * v[base + d]);
        float di = dyo * g[base + d];
        dv_bonus[base + d] = di * alpha;
        d_alpha += di * v[base + d];
        float gw = di * g_norm_w[h_base + d];
        sum_gw += gw;
        sum_gwx += gw * xhat;
    }
    for (int off = 16; off > 0; off >>= 1) {
        d_alpha += __shfl_xor_sync(0xffffffff, d_alpha, off);
        sum_gw += __shfl_xor_sync(0xffffffff, sum_gw, off);
        sum_gwx += __shfl_xor_sync(0xffffffff, sum_gwx, off);
    }
    float scale = inv_std / (float)head_dim;
    for (int d = lane; d < head_dim; d += 32) {
        float xhat = (y_wkv[base + d] - mean) * inv_std;
        float di = dy_out[base + d] * g[base + d];
        float gw = di * g_norm_w[h_base + d];
        dy_wkv[base + d] = scale * ((float)head_dim * gw - sum_gw - xhat * sum_gwx);
        dr_bonus[base + d] = d_alpha * k[base + d] * r_k[h_base + d];
        dk_bonus[base + d] = d_alpha * r[base + d] * r_k[h_base + d];
    }
}

// WKV-7 forward saving S_{t-1} for exact BPTT (zero initial state)
__global__ void dw_wkv_fwd_save_seq_f32(
    const float* __restrict__ w_exp,
    const float* __restrict__ kk,
    const float* __restrict__ a,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ r,
    float* __restrict__ s_prev_all,
    float* __restrict__ out_y,
    int T,
    int heads,
    int head_dim
) {
    int h = blockIdx.x;
    int i = threadIdx.x;
    if (h >= heads || i >= head_dim) return;

    __shared__ float sh_w[128];
    __shared__ float sh_kk[128];
    __shared__ float sh_a[128];
    __shared__ float sh_k[128];
    __shared__ float sh_r[128];

    float s[128];
    for (int j = 0; j < head_dim; ++j) s[j] = 0.0f;

    int C = heads * head_dim;
    int h_off = h * head_dim;
    size_t step_stride = (size_t)heads * (size_t)head_dim * (size_t)head_dim;
    size_t h_mat_off = (size_t)h * (size_t)head_dim * (size_t)head_dim + (size_t)i * (size_t)head_dim;

    for (int t = 0; t < T; ++t) {
        int base = t * C + h_off;
        sh_w[i] = w_exp[base + i];
        sh_kk[i] = kk[base + i];
        sh_a[i] = a[base + i];
        sh_k[i] = k[base + i];
        sh_r[i] = r[base + i];
        __syncthreads();

        float* s_dst = s_prev_all + (size_t)t * step_stride + h_mat_off;
        float u_i = 0.0f;
        for (int j = 0; j < head_dim; ++j) {
            s_dst[j] = s[j];
            u_i += s[j] * (-sh_kk[j]);
        }
        float v_i = v[base + i];
        float y_i = 0.0f;
        for (int j = 0; j < head_dim; ++j) {
            float s_new = s[j] * sh_w[j] + u_i * (sh_kk[j] * sh_a[j]) + v_i * sh_k[j];
            s[j] = s_new;
            y_i += s_new * sh_r[j];
        }
        out_y[base + i] = y_i;
        __syncthreads();
    }
}

// Exact WKV-7 reverse-time BPTT backward kernel
__global__ void dw_wkv_bwd_seq_f32(
    const float* __restrict__ s_prev_all,
    const float* __restrict__ w_exp,
    const float* __restrict__ kk,
    const float* __restrict__ a,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ r,
    const float* __restrict__ dy_wkv,
    const float* __restrict__ dr_bonus,
    const float* __restrict__ dk_bonus,
    const float* __restrict__ dv_bonus,
    float* __restrict__ dw_out,
    float* __restrict__ dkk_out,
    float* __restrict__ da_out,
    float* __restrict__ dk_out,
    float* __restrict__ dv_out,
    float* __restrict__ dr_out,
    int T,
    int heads,
    int head_dim
) {
    int h = blockIdx.x;
    int i = threadIdx.x;
    if (h >= heads || i >= head_dim) return;

    __shared__ float sh_w[128];
    __shared__ float sh_kk[128];
    __shared__ float sh_a[128];
    __shared__ float sh_k[128];
    __shared__ float sh_r[128];
    __shared__ float sh_v[128];
    __shared__ float sh_dy[128];
    __shared__ float sh_col_dr[128];
    __shared__ float sh_col_dk[128];
    __shared__ float sh_col_dw[128];
    __shared__ float sh_col_dkka[128];
    __shared__ float sh_col_dkku[128];

    float ds[128];
    for (int j = 0; j < head_dim; ++j) ds[j] = 0.0f;

    int C = heads * head_dim;
    int h_off = h * head_dim;
    size_t step_stride = (size_t)heads * (size_t)head_dim * (size_t)head_dim;
    size_t h_mat_off = (size_t)h * (size_t)head_dim * (size_t)head_dim + (size_t)i * (size_t)head_dim;

    for (int t = T - 1; t >= 0; --t) {
        int base = t * C + h_off;
        sh_w[i] = w_exp[base + i];
        sh_kk[i] = kk[base + i];
        sh_a[i] = a[base + i];
        sh_k[i] = k[base + i];
        sh_r[i] = r[base + i];
        sh_v[i] = v[base + i];
        sh_dy[i] = dy_wkv[base + i];
        sh_col_dr[i] = 0.0f;
        sh_col_dk[i] = 0.0f;
        sh_col_dw[i] = 0.0f;
        sh_col_dkka[i] = 0.0f;
        sh_col_dkku[i] = 0.0f;
        __syncthreads();

        const float* s_prev = s_prev_all + (size_t)t * step_stride + h_mat_off;
        float p_i = 0.0f;
        for (int j = 0; j < head_dim; ++j) {
            p_i += s_prev[j] * (-sh_kk[j]);
        }

        float v_i = sh_v[i];
        float dy_i = sh_dy[i];
        float dv_i = 0.0f;
        float dp_i = 0.0f;

        for (int j = 0; j < head_dim; ++j) {
            float sp = s_prev[j];
            float wj = sh_w[j];
            float kkj = sh_kk[j];
            float aj = sh_a[j];
            float kj = sh_k[j];
            float rj = sh_r[j];

            float st = sp * wj + p_i * (kkj * aj) + v_i * kj;
            float ds_tot = ds[j] + dy_i * rj;
            ds[j] = ds_tot;

            dv_i += ds_tot * kj;
            dp_i += ds_tot * (kkj * aj);

            atomicAdd(&sh_col_dr[j], dy_i * st);
            atomicAdd(&sh_col_dk[j], ds_tot * v_i);
            atomicAdd(&sh_col_dw[j], ds_tot * sp);
            atomicAdd(&sh_col_dkka[j], ds_tot * p_i);
        }

        for (int j = 0; j < head_dim; ++j) {
            float sp = s_prev[j];
            atomicAdd(&sh_col_dkku[j], -dp_i * sp);
            ds[j] = ds[j] * sh_w[j] + dp_i * (-sh_kk[j]);
        }
        __syncthreads();

        dv_out[base + i] = dv_i + dv_bonus[base + i];
        dr_out[base + i] = sh_col_dr[i] + dr_bonus[base + i];
        dk_out[base + i] = sh_col_dk[i] + dk_bonus[base + i];
        dw_out[base + i] = sh_col_dw[i];
        da_out[base + i] = sh_col_dkka[i] * sh_kk[i];
        dkk_out[base + i] = sh_col_dkka[i] * sh_a[i] + sh_col_dkku[i];
        __syncthreads();
    }
}

} // extern "C"
"#;

// ============================================================================
// Runtime CUDA Module Loader for Deep Weight Backward Kernels
// ============================================================================

type CuModuleLoadDataFn = unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> i32;
type CuModuleUnloadFn = unsafe extern "C" fn(*mut c_void) -> i32;
type CuModuleGetFunctionFn =
    unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> i32;
type CuLaunchKernelFn = unsafe extern "C" fn(
    *mut c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut c_void,
    *mut *mut c_void,
    *mut *mut c_void,
) -> i32;

struct DeepWeightCudaModule {
    ctx: Arc<CudaContext>,
    dl_handle: *mut c_void,
    module: *mut c_void,
    cu_module_unload: CuModuleUnloadFn,
    cu_launch_kernel: CuLaunchKernelFn,
    functions: HashMap<String, *mut c_void>,
}

unsafe impl Send for DeepWeightCudaModule {}
unsafe impl Sync for DeepWeightCudaModule {}

impl Drop for DeepWeightCudaModule {
    fn drop(&mut self) {
        if !self.module.is_null() {
            let _ = self.ctx.ensure_current();
            unsafe { (self.cu_module_unload)(self.module) };
        }
        if !self.dl_handle.is_null() {
            unsafe { libc::dlclose(self.dl_handle) };
        }
    }
}

impl DeepWeightCudaModule {
    fn compile_ptx(major: i32, minor: i32) -> Result<Vec<u8>, CudaError> {
        let mut hasher = Sha256::new();
        hasher.update(DEEP_WEIGHT_KERNELS_CU.as_bytes());
        hasher.update(format!("sm_{major}{minor}").as_bytes());
        let hash = format!("{:x}", hasher.finalize());
        let cache_ptx = std::env::temp_dir().join(format!("deep_weight_kernels_{hash}.ptx"));
        if let Ok(mut ptx) = fs::read(&cache_ptx)
            && !ptx.is_empty()
        {
            if *ptx.last().unwrap_or(&1) != 0 {
                ptx.push(0);
            }
            return Ok(ptx);
        }

        // Prefer nvcc if present, fall back to libnvrtc.so.
        let nvcc_opt = Self::find_nvcc();
        if let Some(nvcc) = nvcc_opt {
            let cu_path = std::env::temp_dir().join(format!("deep_weight_kernels_{hash}.cu"));
            fs::write(&cu_path, DEEP_WEIGHT_KERNELS_CU)?;
            let out = Command::new(&nvcc)
                .args([
                    "--ptx",
                    "-O3",
                    &format!("-arch=compute_{major}{minor}"),
                    "-o",
                ])
                .arg(&cache_ptx)
                .arg(&cu_path)
                .output()?;
            if out.status.success() {
                let mut ptx = fs::read(&cache_ptx)?;
                if *ptx.last().unwrap_or(&1) != 0 {
                    ptx.push(0);
                }
                return Ok(ptx);
            }
            let err_msg = format!(
                "nvcc failed ({}): {} {}",
                out.status,
                String::from_utf8_lossy(&out.stderr),
                String::from_utf8_lossy(&out.stdout)
            );
            // Fall back to nvrtc only if nvcc failed due to host compiler / environment issues;
            // otherwise surface the exact error if nvrtc also fails.
            return Self::compile_via_nvrtc(major, minor, &cache_ptx)
                .map_err(|e| CudaError::NvccFailed(format!("{err_msg}; nvrtc fallback: {e}")));
        }

        Self::compile_via_nvrtc(major, minor, &cache_ptx)
    }

    fn find_nvcc() -> Option<PathBuf> {
        if let Ok(p) = std::env::var("NVCC_PATH") {
            let pb = PathBuf::from(p);
            if pb.exists() {
                return Some(pb);
            }
        }
        for cand in [
            "nvcc",
            "/usr/local/cuda/bin/nvcc",
            "/usr/bin/nvcc",
        ] {
            if let Ok(out) = Command::new(cand).arg("--version").output()
                && out.status.success()
            {
                return Some(PathBuf::from(cand));
            }
        }
        None
    }

    fn compile_via_nvrtc(
        major: i32,
        minor: i32,
        cache_ptx: &PathBuf,
    ) -> Result<Vec<u8>, CudaError> {
        type NvrtcCreateFn = unsafe extern "C" fn(
            *mut *mut c_void,
            *const c_char,
            *const c_char,
            c_int,
            *const *const c_char,
            *const *const c_char,
        ) -> c_int;
        type NvrtcDestroyFn = unsafe extern "C" fn(*mut *mut c_void) -> c_int;
        type NvrtcCompileFn =
            unsafe extern "C" fn(*mut c_void, c_int, *const *const c_char) -> c_int;
        type NvrtcGetSizeFn = unsafe extern "C" fn(*mut c_void, *mut usize) -> c_int;
        type NvrtcGetStrFn = unsafe extern "C" fn(*mut c_void, *mut c_char) -> c_int;

        let mut cands = Vec::new();
        if let Ok(p) = std::env::var("NVRTC_LIB_PATH") {
            cands.push(p);
        }
        cands.extend([
            "libnvrtc.so".to_string(),
            "libnvrtc.so.13".to_string(),
            "libnvrtc.so.12".to_string(),
            "/usr/lib/aarch64-linux-gnu/libnvrtc.so.13".to_string(),
            "/usr/lib/aarch64-linux-gnu/libnvrtc.so.12".to_string(),
            "/usr/local/cuda/lib64/libnvrtc.so".to_string(),
        ]);
        // Preload libnvrtc-builtins with RTLD_GLOBAL when available in LD_LIBRARY_PATH
        for bname in [
            "libnvrtc-builtins.so.13.0",
            "libnvrtc-builtins.so.13",
            "libnvrtc-builtins.so.12",
            "libnvrtc-builtins.so",
        ] {
            if let Ok(cs) = CString::new(bname) {
                let bh = unsafe { libc::dlopen(cs.as_ptr(), libc::RTLD_NOW | libc::RTLD_GLOBAL) };
                if !bh.is_null() {
                    break;
                }
            }
        }
        let mut h = std::ptr::null_mut();
        for c in &cands {
            if let Ok(cs) = CString::new(c.as_str()) {
                h = unsafe { libc::dlopen(cs.as_ptr(), libc::RTLD_NOW | libc::RTLD_GLOBAL) };
                if !h.is_null() {
                    break;
                }
            }
        }
        if h.is_null() {
            return Err(CudaError::Unavailable(
                "neither nvcc nor libnvrtc.so found for deep_weight_engine kernels".into(),
            ));
        }
        struct Guard(*mut c_void);
        impl Drop for Guard {
            fn drop(&mut self) {
                unsafe { libc::dlclose(self.0) };
            }
        }
        let _g = Guard(h);

        unsafe fn sym<T>(h: *mut c_void, n: &str) -> Result<T, CudaError> {
            let cs = CString::new(n).unwrap();
            let p = unsafe { libc::dlsym(h, cs.as_ptr()) };
            if p.is_null() {
                return Err(CudaError::Unavailable(format!("missing nvrtc symbol {n}")));
            }
            Ok(unsafe { std::mem::transmute_copy(&p) })
        }

        let create: NvrtcCreateFn = unsafe { sym(h, "nvrtcCreateProgram")? };
        let destroy: NvrtcDestroyFn = unsafe { sym(h, "nvrtcDestroyProgram")? };
        let compile: NvrtcCompileFn = unsafe { sym(h, "nvrtcCompileProgram")? };
        let get_ptx_sz: NvrtcGetSizeFn = unsafe { sym(h, "nvrtcGetPTXSize")? };
        let get_ptx: NvrtcGetStrFn = unsafe { sym(h, "nvrtcGetPTX")? };
        let get_log_sz: NvrtcGetSizeFn = unsafe { sym(h, "nvrtcGetProgramLogSize")? };
        let get_log: NvrtcGetStrFn = unsafe { sym(h, "nvrtcGetProgramLog")? };

        let c_src = CString::new(DEEP_WEIGHT_KERNELS_CU).unwrap();
        let c_name = CString::new("deep_weight_kernels.cu").unwrap();
        let mut prog = std::ptr::null_mut();
        let rc = unsafe {
            create(
                &mut prog,
                c_src.as_ptr(),
                c_name.as_ptr(),
                0,
                std::ptr::null(),
                std::ptr::null(),
            )
        };
        if rc != 0 {
            return Err(CudaError::NvccFailed(format!("nvrtcCreateProgram rc={rc}")));
        }
        let arch = CString::new(format!("--gpu-architecture=compute_{major}{minor}")).unwrap();
        let opts = [arch.as_ptr()];
        let crc = unsafe { compile(prog, 1, opts.as_ptr()) };
        if crc != 0 {
            let mut lsz = 0usize;
            unsafe { get_log_sz(prog, &mut lsz) };
            let mut log = vec![0u8; lsz.max(1)];
            if lsz > 0 {
                unsafe { get_log(prog, log.as_mut_ptr() as *mut c_char) };
            }
            unsafe { destroy(&mut prog) };
            return Err(CudaError::NvccFailed(format!(
                "nvrtc compile failed rc={crc}: {}",
                String::from_utf8_lossy(&log)
            )));
        }
        let mut psz = 0usize;
        unsafe { get_ptx_sz(prog, &mut psz) };
        let mut ptx = vec![0u8; psz + 1];
        unsafe { get_ptx(prog, ptx.as_mut_ptr() as *mut c_char) };
        unsafe { destroy(&mut prog) };
        let _ = fs::write(cache_ptx, &ptx);
        Ok(ptx)
    }

    fn load(ctx: &Arc<CudaContext>) -> Result<Self, CudaError> {
        ctx.ensure_current()?;
        let (major, minor) = ctx.compute_capability;
        let ptx = Self::compile_ptx(major, minor)?;

        let mut dl_handle = std::ptr::null_mut();
        for name in [
            "libcuda.so.1",
            "libcuda.so",
            "/run/opengl-driver/lib/libcuda.so.1",
            "/usr/lib/aarch64-linux-gnu/libcuda.so.1",
        ] {
            let cs = CString::new(name).unwrap();
            dl_handle = unsafe { libc::dlopen(cs.as_ptr(), libc::RTLD_NOW) };
            if !dl_handle.is_null() {
                break;
            }
        }
        if dl_handle.is_null() {
            return Err(CudaError::Unavailable("libcuda.so.1 dlopen failed".into()));
        }

        unsafe fn sym<T>(h: *mut c_void, n: &str) -> Result<T, CudaError> {
            let cs = CString::new(n).unwrap();
            let p = unsafe { libc::dlsym(h, cs.as_ptr()) };
            if p.is_null() {
                return Err(CudaError::Unavailable(format!("missing cuda symbol {n}")));
            }
            Ok(unsafe { std::mem::transmute_copy(&p) })
        }

        let cu_load: CuModuleLoadDataFn = unsafe { sym(dl_handle, "cuModuleLoadData")? };
        let cu_unload: CuModuleUnloadFn = unsafe { sym(dl_handle, "cuModuleUnload")? };
        let cu_get_fn: CuModuleGetFunctionFn = unsafe { sym(dl_handle, "cuModuleGetFunction")? };
        let cu_launch: CuLaunchKernelFn = unsafe { sym(dl_handle, "cuLaunchKernel")? };

        let mut module = std::ptr::null_mut();
        let rc = unsafe { cu_load(&mut module, ptx.as_ptr() as *const c_void) };
        if rc != 0 || module.is_null() {
            unsafe { libc::dlclose(dl_handle) };
            return Err(CudaError::Driver(
                rc,
                format!("cuModuleLoadData for deep_weight_kernels failed rc={rc}"),
            ));
        }

        let kernel_names = [
            "dw_zero_f32",
            "dw_scale_inplace_f32",
            "dw_add_scaled_f32",
            "dw_transpose_f32",
            "dw_gather_rows_f32",
            "dw_scatter_rows_f32",
            "dw_copy_cols_to_full_f32",
            "dw_copy_cols_from_full_f32",
            "dw_cross_entropy_fwd_bwd_f32",
            "dw_layernorm_1d_bwd_f32",
            "dw_sqrelu_bwd_f32",
            "dw_token_shift_bwd_f32",
            "dw_v_mix_fwd_f32",
            "dw_v_mix_bwd_f32",
            "dw_decay_exp_bwd_f32",
            "dw_a_act_bwd_f32",
            "dw_tanh_bwd_f32",
            "dw_sigmoid_bwd_f32",
            "dw_prep_kk_k_fwd_f32",
            "dw_prep_kk_k_bwd_f32",
            "dw_gnorm_bonus_gate_fwd_f32",
            "dw_gnorm_bonus_gate_bwd_f32",
            "dw_wkv_fwd_save_seq_f32",
            "dw_wkv_bwd_seq_f32",
        ];

        let mut functions = HashMap::with_capacity(kernel_names.len());
        for &kname in &kernel_names {
            let cs = CString::new(kname).unwrap();
            let mut func = std::ptr::null_mut();
            let grc = unsafe { cu_get_fn(&mut func, module, cs.as_ptr()) };
            if grc != 0 || func.is_null() {
                unsafe {
                    cu_unload(module);
                    libc::dlclose(dl_handle);
                }
                return Err(CudaError::KernelNotFound(kname.to_string()));
            }
            functions.insert(kname.to_string(), func);
        }

        Ok(Self {
            ctx: Arc::clone(ctx),
            dl_handle,
            module,
            cu_module_unload: cu_unload,
            cu_launch_kernel: cu_launch,
            functions,
        })
    }

    unsafe fn launch_async(
        &self,
        name: &str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        args: &mut [*mut c_void],
    ) -> Result<(), CudaError> {
        self.ctx.ensure_current()?;
        let func = *self
            .functions
            .get(name)
            .ok_or_else(|| CudaError::KernelNotFound(name.to_string()))?;
        let rc = unsafe {
            (self.cu_launch_kernel)(
                func,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                0,
                std::ptr::null_mut(),
                args.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if rc != 0 {
            return Err(CudaError::Driver(
                rc,
                format!("launch deep_weight kernel '{name}' failed rc={rc}"),
            ));
        }
        Ok(())
    }
}

// ============================================================================
// Public Data Structures & Configuration
// ============================================================================

/// A single teacher-forced training or anchor sequence.
///
/// `tokens` has length `L >= 2`. Inputs are `tokens[0..L-1]` (`T = L - 1`) and
/// next-token targets are `tokens[1..L]`. `loss_mask` has length `T`; positions
/// where `loss_mask[t] == true` contribute to the mean cross-entropy loss.
#[derive(Clone, Debug)]
pub struct TrainingSample {
    pub tokens: Vec<u32>,
    pub loss_mask: Vec<bool>,
}

/// Precomputed frozen prefix (`L0..layer_start`) output for a [`TrainingSample`].
#[derive(Clone, Debug)]
pub struct CachedPrefixSample {
    pub x_in: Vec<f32>,
    pub v_first: Vec<f32>,
    pub seq_len: usize,
    pub mask_positions: Vec<usize>,
    pub targets: Vec<u32>,
}

/// Exact `f64` orthonormal principal basis for one linear projection's Retention Anchor inputs.
///
/// `basis_rows` stores `k` orthonormal row vectors of length `dim` (`U^T`, `[k, dim]`).
/// The orthogonal nullspace projector is `P_null = I - U U^T`, applied to a row vector `v` via
/// `v_null = v - Σ_i (v · u_i) u_i`.
#[derive(Clone, Debug, Default)]
pub struct SubspaceBasisF64 {
    pub dim: usize,
    pub basis_rows: Vec<Vec<f64>>,
}

impl SubspaceBasisF64 {
    pub fn rank(&self) -> usize {
        self.basis_rows.len()
    }

    /// Project vector `v` (`[dim]`) into the orthogonal complement `P_null v = v - U U^T v`.
    pub fn project_nullspace(&self, v: &[f64]) -> Vec<f64> {
        let mut out = v.to_vec();
        for u in &self.basis_rows {
            let mut dot = 0.0_f64;
            for j in 0..self.dim {
                dot += out[j] * u[j];
            }
            for j in 0..self.dim {
                out[j] -= dot * u[j];
            }
        }
        out
    }

    /// Apply right-hand nullspace projection `M_safe = M · P_null` in-place to row-major `[rows, dim]`.
    pub fn project_matrix_rows_inplace(&self, mat: &mut [f64], rows: usize) {
        for r in 0..rows {
            let row = &mut mat[r * self.dim..(r + 1) * self.dim];
            for u in &self.basis_rows {
                let mut dot = 0.0_f64;
                for j in 0..self.dim {
                    dot += row[j] * u[j];
                }
                for j in 0..self.dim {
                    row[j] -= dot * u[j];
                }
            }
        }
    }

    /// Measure relative anchor-subspace leakage `||M U||_F / max(||M||_F, 1e-18)`.
    pub fn relative_leakage(&self, mat: &[f64], rows: usize) -> f64 {
        if self.basis_rows.is_empty() || rows == 0 {
            return 0.0;
        }
        let mut m_sq = 0.0_f64;
        for &v in mat {
            m_sq += v * v;
        }
        if m_sq <= 1e-30 {
            return 0.0;
        }
        let mut leak_sq = 0.0_f64;
        for r in 0..rows {
            let row = &mat[r * self.dim..(r + 1) * self.dim];
            for u in &self.basis_rows {
                let mut dot = 0.0_f64;
                for j in 0..self.dim {
                    dot += row[j] * u[j];
                }
                leak_sq += dot * dot;
            }
        }
        (leak_sq / m_sq).sqrt()
    }
}

/// Per-layer Retention Anchor orthonormal subspace bases across `layer_start..=layer_end` + `lm_head`.
#[derive(Clone, Debug)]
pub struct AnchorNullspaceBasis {
    pub layer_start: usize,
    pub layer_end: usize,
    /// Per-layer `att.output` (`o_proj`) input basis (`dim = C`).
    pub o_proj_bases: Vec<SubspaceBasisF64>,
    /// Per-layer `ffn.key` input basis (`dim = C`).
    pub ffn_key_bases: Vec<SubspaceBasisF64>,
    /// Per-layer `ffn.value` input (`relu(k)^2`) basis (`dim = F`).
    pub ffn_val_bases: Vec<SubspaceBasisF64>,
    /// `lm_head` post-`final_norm` input basis (`dim = C`).
    pub lm_head_basis: SubspaceBasisF64,
    pub anchor_tokens_captured: usize,
}

impl AnchorNullspaceBasis {
    /// Construct from externally computed orthonormal bases (e.g. `rsi_compiler::linalg::thin_svd_f64`).
    pub fn from_external_bases(
        layer_start: usize,
        layer_end: usize,
        o_proj_bases: Vec<SubspaceBasisF64>,
        ffn_key_bases: Vec<SubspaceBasisF64>,
        ffn_val_bases: Vec<SubspaceBasisF64>,
        lm_head_basis: SubspaceBasisF64,
        anchor_tokens_captured: usize,
    ) -> Self {
        Self {
            layer_start,
            layer_end,
            o_proj_bases,
            ffn_key_bases,
            ffn_val_bases,
            lm_head_basis,
            anchor_tokens_captured,
        }
    }
}

/// Captured per-layer input activations for Retention Anchor SVD basis construction.
#[derive(Clone, Debug)]
pub struct CapturedAnchorActivations {
    pub layer_start: usize,
    pub layer_end: usize,
    /// Per-layer `o_proj` input vectors (`[N, C]`).
    pub o_proj_inputs: Vec<Vec<Vec<f32>>>,
    /// Per-layer `ffn.key` shifted input vectors (`[N, C]`).
    pub ffn_key_inputs: Vec<Vec<Vec<f32>>>,
    /// Per-layer `ffn.value` `relu(k)^2` vectors (`[N, F]`).
    pub ffn_val_inputs: Vec<Vec<Vec<f32>>>,
    /// `lm_head` post-`final_norm` vectors (`[N, C]`).
    pub lm_head_inputs: Vec<Vec<f32>>,
}

/// Configuration for Engine A: Deep `L12–L23` Algebraic Weight-Space Programming (`optimizer_updates = 0`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DeepAlgebraicConfig {
    pub layer_start: usize,
    pub layer_end: usize,
    pub ridge_lambda_scale: f64,
    pub ffn_subspace_rank: usize,
    pub scale_candidates: Vec<f64>,
    pub edit_o_proj: bool,
    pub edit_ffn_val: bool,
    pub edit_lm_head: bool,
    pub max_delta_norm_ratio: f64,
}

impl Default for DeepAlgebraicConfig {
    fn default() -> Self {
        Self {
            layer_start: 12,
            layer_end: 23,
            ridge_lambda_scale: 0.5,
            ffn_subspace_rank: 128,
            scale_candidates: vec![0.02, 0.05, 0.12, 0.25, 0.50, 1.0],
            edit_o_proj: true,
            edit_ffn_val: true,
            edit_lm_head: true,
            max_delta_norm_ratio: 0.08,
        }
    }
}

/// Summary report from Engine A (`optimizer_updates = 0`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DeepAlgebraicReport {
    pub optimizer_updates: usize,
    pub layer_start: usize,
    pub layer_end: usize,
    pub forge_tokens_used: usize,
    pub anchor_tokens_used: usize,
    pub selected_scale: f64,
    pub base_dev_val_nll: f64,
    pub compiled_dev_val_nll: f64,
    pub max_f64_nullspace_leakage: f64,
    pub total_bf16_delta_frob: f64,
    pub per_layer_o_proj_frob: Vec<f64>,
    pub per_layer_ffn_val_frob: Vec<f64>,
    pub lm_head_frob: f64,
}

/// Configuration for Engine B: Pure-Rust/CUDA Deep `L12–L23` LoRA Trainer (`optimizer_updates > 0`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DeepLoraConfig {
    pub layer_start: usize,
    pub layer_end: usize,
    pub rank: usize,
    pub alpha: f32,
    pub lr: f32,
    pub min_lr: f32,
    pub weight_decay: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub grad_clip_norm: f32,
    pub max_steps: usize,
    pub grad_accum_steps: usize,
    pub seed: u64,
}

impl Default for DeepLoraConfig {
    fn default() -> Self {
        Self {
            layer_start: 12,
            layer_end: 23,
            rank: 16,
            alpha: 16.0,
            lr: 3e-4,
            min_lr: 3e-5,
            weight_decay: 0.01,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            grad_clip_norm: 1.0,
            max_steps: 48,
            grad_accum_steps: 4,
            seed: 20_261_129_111,
        }
    }
}

/// Single LoRA `(A [rank, in_dim], B [out_dim, rank])` pair with AdamW moments.
#[derive(Clone, Debug)]
pub struct LoraPair {
    pub out_dim: usize,
    pub in_dim: usize,
    pub rank: usize,
    pub a: Vec<f32>,
    pub b: Vec<f32>,
    pub grad_a: Vec<f32>,
    pub grad_b: Vec<f32>,
    pub m_a: Vec<f32>,
    pub v_a: Vec<f32>,
    pub m_b: Vec<f32>,
    pub v_b: Vec<f32>,
}

impl LoraPair {
    pub fn new(out_dim: usize, in_dim: usize, rank: usize, seed: u64) -> Self {
        let mut s = seed ^ 0xd1b5_4a32_d192_ed03;
        let bound = (1.0 / (in_dim as f32).sqrt()).min(0.05);
        let mut a = Vec::with_capacity(rank * in_dim);
        for _ in 0..(rank * in_dim) {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
            a.push((u * 2.0 - 1.0) * bound);
        }
        // Strictly zero-initialized B guarantees 0.0 birth drift.
        let b = vec![0.0_f32; out_dim * rank];
        Self {
            out_dim,
            in_dim,
            rank,
            a,
            b,
            grad_a: vec![0.0_f32; rank * in_dim],
            grad_b: vec![0.0_f32; out_dim * rank],
            m_a: vec![0.0_f32; rank * in_dim],
            v_a: vec![0.0_f32; rank * in_dim],
            m_b: vec![0.0_f32; out_dim * rank],
            v_b: vec![0.0_f32; out_dim * rank],
        }
    }

    pub fn zero_grad(&mut self) {
        self.grad_a.fill(0.0);
        self.grad_b.fill(0.0);
    }

    pub fn grad_norm_sq(&self) -> f64 {
        let sa: f64 = self.grad_a.iter().map(|&g| (g as f64) * (g as f64)).sum();
        let sb: f64 = self.grad_b.iter().map(|&g| (g as f64) * (g as f64)).sum();
        sa + sb
    }

    pub fn scale_grad(&mut self, s: f32) {
        for g in &mut self.grad_a {
            *g *= s;
        }
        for g in &mut self.grad_b {
            *g *= s;
        }
    }

    pub fn adamw_step(
        &mut self,
        step: usize,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
    ) {
        let bc1 = 1.0 - beta1.powi(step as i32);
        let bc2 = 1.0 - beta2.powi(step as i32);
        for i in 0..self.a.len() {
            let g = self.grad_a[i];
            self.m_a[i] = beta1 * self.m_a[i] + (1.0 - beta1) * g;
            self.v_a[i] = beta2 * self.v_a[i] + (1.0 - beta2) * g * g;
            let m_hat = self.m_a[i] / bc1;
            let v_hat = self.v_a[i] / bc2;
            self.a[i] = self.a[i] * (1.0 - lr * weight_decay) - lr * m_hat / (v_hat.sqrt() + eps);
        }
        for i in 0..self.b.len() {
            let g = self.grad_b[i];
            self.m_b[i] = beta1 * self.m_b[i] + (1.0 - beta1) * g;
            self.v_b[i] = beta2 * self.v_b[i] + (1.0 - beta2) * g * g;
            let m_hat = self.m_b[i] / bc1;
            let v_hat = self.v_b[i] / bc2;
            self.b[i] = self.b[i] * (1.0 - lr * weight_decay) - lr * m_hat / (v_hat.sqrt() + eps);
        }
    }
}

/// Per-layer LoRA adapter bundle (`o_proj`, `ffn_key`, `ffn_val`).
#[derive(Clone, Debug)]
pub struct LayerLoraAdapters {
    pub layer: usize,
    pub o_proj: LoraPair,
    pub ffn_key: LoraPair,
    pub ffn_val: LoraPair,
}

/// Full upper-layer (`L12..=L23`) LoRA adapter set.
#[derive(Clone, Debug)]
pub struct DeepLoraAdapters {
    pub layer_start: usize,
    pub layer_end: usize,
    pub rank: usize,
    pub alpha: f32,
    pub layers: Vec<LayerLoraAdapters>,
}

impl DeepLoraAdapters {
    pub fn new(
        layer_start: usize,
        layer_end: usize,
        hidden_size: usize,
        intermediate_size: usize,
        rank: usize,
        alpha: f32,
        seed: u64,
    ) -> Self {
        let mut layers = Vec::with_capacity(layer_end - layer_start + 1);
        for (idx, l) in (layer_start..=layer_end).enumerate() {
            let base_seed =
                seed.wrapping_add(((idx as u64) + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            layers.push(LayerLoraAdapters {
                layer: l,
                o_proj: LoraPair::new(hidden_size, hidden_size, rank, base_seed ^ 1),
                ffn_key: LoraPair::new(intermediate_size, hidden_size, rank, base_seed ^ 2),
                ffn_val: LoraPair::new(hidden_size, intermediate_size, rank, base_seed ^ 3),
            });
        }
        Self {
            layer_start,
            layer_end,
            rank,
            alpha,
            layers,
        }
    }

    #[inline]
    pub fn scaling(&self) -> f32 {
        self.alpha / (self.rank.max(1) as f32)
    }

    pub fn total_trainable_params(&self) -> usize {
        self.layers
            .iter()
            .map(|l| {
                l.o_proj.a.len()
                    + l.o_proj.b.len()
                    + l.ffn_key.a.len()
                    + l.ffn_key.b.len()
                    + l.ffn_val.a.len()
                    + l.ffn_val.b.len()
            })
            .sum()
    }

    pub fn zero_grad(&mut self) {
        for l in &mut self.layers {
            l.o_proj.zero_grad();
            l.ffn_key.zero_grad();
            l.ffn_val.zero_grad();
        }
    }

    pub fn global_grad_norm(&self) -> f64 {
        let sum_sq: f64 = self
            .layers
            .iter()
            .map(|l| {
                l.o_proj.grad_norm_sq() + l.ffn_key.grad_norm_sq() + l.ffn_val.grad_norm_sq()
            })
            .sum();
        sum_sq.sqrt()
    }

    pub fn clip_grad_norm(&mut self, max_norm: f32) -> f64 {
        let gnorm = self.global_grad_norm();
        if max_norm > 0.0 && gnorm > (max_norm as f64) {
            let scale = (max_norm as f64 / gnorm) as f32;
            for l in &mut self.layers {
                l.o_proj.scale_grad(scale);
                l.ffn_key.scale_grad(scale);
                l.ffn_val.scale_grad(scale);
            }
        }
        gnorm
    }

    pub fn adamw_step(&mut self, step: usize, cfg: &DeepLoraConfig, lr: f32) {
        for l in &mut self.layers {
            l.o_proj
                .adamw_step(step, lr, cfg.beta1, cfg.beta2, cfg.eps, cfg.weight_decay);
            l.ffn_key
                .adamw_step(step, lr, cfg.beta1, cfg.beta2, cfg.eps, cfg.weight_decay);
            l.ffn_val
                .adamw_step(step, lr, cfg.beta1, cfg.beta2, cfg.eps, cfg.weight_decay);
        }
    }
}

/// Training summary report for Engine B (`DeepLoraTrainer`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DeepLoraTrainReport {
    pub optimizer_updates: usize,
    pub layer_start: usize,
    pub layer_end: usize,
    pub rank: usize,
    pub trainable_params: usize,
    pub initial_train_nll: f64,
    pub final_train_nll: f64,
    pub initial_dev_val_nll: f64,
    pub final_dev_val_nll: f64,
    pub step_losses: Vec<f64>,
    pub step_grad_norms: Vec<f64>,
}

/// Merge summary report (unprojected OR nullspace-projected).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DeepLoraMergeReport {
    pub nullspace_projected: bool,
    pub merge_scale: f32,
    pub total_bf16_delta_frob: f64,
    pub max_f64_nullspace_leakage: f64,
    pub layers_merged: usize,
}

// ============================================================================
// Pure-Rust `f64` Linear Algebra Helpers (Exact Gram / Jacobi SVD & Cholesky)
// ============================================================================

/// Compute up to `max_rank` exact `f64` orthonormal principal directions from sample rows `[N, D]`
/// via Gram/covariance symmetric Jacobi eigendecomposition (exact `f64`, zero external deps).
pub fn compute_orthonormal_basis_f64(
    samples: &[Vec<f32>],
    dim: usize,
    max_rank: usize,
    variance_threshold: f64,
) -> SubspaceBasisF64 {
    if samples.is_empty() || dim == 0 || max_rank == 0 {
        return SubspaceBasisF64 {
            dim,
            basis_rows: Vec::new(),
        };
    }
    // Use dual Gram matrix G = X X^T [N, N] when N <= min(dim, 512), else subsample/bucket to <= 512.
    let n_cap = 384usize;
    let selected: Vec<&Vec<f32>> = if samples.len() <= n_cap {
        samples.iter().collect()
    } else {
        (0..n_cap)
            .map(|i| &samples[(i * samples.len()) / n_cap])
            .collect()
    };
    let n = selected.len();
    let mut gram = vec![0.0_f64; n * n];
    for i in 0..n {
        let xi = &selected[i];
        for j in i..n {
            let xj = &selected[j];
            let mut dot = 0.0_f64;
            for c in 0..dim {
                dot += (xi[c] as f64) * (xj[c] as f64);
            }
            gram[i * n + j] = dot;
            gram[j * n + i] = dot;
        }
    }

    let (evals, evecs) = jacobi_symmetric_eigen_f64(&gram, n, 40);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| evals[b].total_cmp(&evals[a]));
    let total_var: f64 = evals.iter().filter(|&&e| e > 0.0).sum::<f64>().max(1e-30);
    let mut cum_var = 0.0_f64;
    let mut basis_rows: Vec<Vec<f64>> = Vec::new();

    for &idx in &order {
        if basis_rows.len() >= max_rank {
            break;
        }
        let lam = evals[idx];
        if lam <= 1e-12 * total_var {
            break;
        }
        // Right singular vector v = X^T u / sqrt(lam)
        let mut vec_d = vec![0.0_f64; dim];
        for i in 0..n {
            let coeff = evecs[i * n + idx];
            if coeff.abs() < 1e-15 {
                continue;
            }
            let xi = &selected[i];
            for c in 0..dim {
                vec_d[c] += coeff * (xi[c] as f64);
            }
        }
        // Modified Gram-Schmidt re-orthogonalization (twice for < 1e-15 precision).
        for _ in 0..2 {
            for prev in &basis_rows {
                let mut dot = 0.0_f64;
                for c in 0..dim {
                    dot += vec_d[c] * prev[c];
                }
                for c in 0..dim {
                    vec_d[c] -= dot * prev[c];
                }
            }
        }
        let norm = vec_d.iter().map(|&v| v * v).sum::<f64>().sqrt();
        if norm > 1e-10 {
            for v in &mut vec_d {
                *v /= norm;
            }
            basis_rows.push(vec_d);
            cum_var += lam;
            if cum_var / total_var >= variance_threshold {
                break;
            }
        }
    }

    SubspaceBasisF64 { dim, basis_rows }
}

/// Classical cyclic Jacobi symmetric eigendecomposition `A = V diag(d) V^T` for `n x n` symmetric `A`.
/// Returns `(eigenvalues [n], eigenvectors_row_major [n, n])` where column `j` of `V` is eigenvector `j`.
fn jacobi_symmetric_eigen_f64(a_in: &[f64], n: usize, max_sweeps: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = a_in.to_vec();
    let mut v = vec![0.0_f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    let tol = 1e-12_f64;
    for _sweep in 0..max_sweeps {
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                let abs_apq = apq.abs();
                if abs_apq > max_off {
                    max_off = abs_apq;
                }
                if abs_apq <= tol {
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
                        let nrp = c * arp - s * arq;
                        let nrq = s * arp + c * arq;
                        a[r * n + p] = nrp;
                        a[p * n + r] = nrp;
                        a[r * n + q] = nrq;
                        a[q * n + r] = nrq;
                    }
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = c * vrp - s * vrq;
                    v[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
        if max_off <= tol {
            break;
        }
    }
    let evals = (0..n).map(|i| a[i * n + i]).collect();
    (evals, v)
}

/// Exact `f64` Cholesky solve `(A) X = B` for SPD `A [n, n]` and multiple RHS rows `B [rhs, n]`.
fn cholesky_solve_rows_f64(a: &[f64], n: usize, rhs_rows: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, String> {
    if n == 0 {
        return Ok(vec![Vec::new(); rhs_rows.len()]);
    }
    let max_diag = (0..n)
        .map(|i| a[i * n + i].abs())
        .fold(0.0_f64, f64::max)
        .max(1.0);
    let mut l = vec![0.0_f64; n * n];
    let mut factored = false;
    for &jitter in &[0.0_f64, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2] {
        l.fill(0.0);
        let shift = jitter * max_diag;
        let mut ok = true;
        for i in 0..n {
            for j in 0..=i {
                let mut sum = 0.5 * (a[i * n + j] + a[j * n + i]);
                if i == j {
                    sum += shift;
                }
                for k in 0..j {
                    sum -= l[i * n + k] * l[j * n + k];
                }
                if i == j {
                    if !sum.is_finite() || sum <= 0.0 {
                        ok = false;
                        break;
                    }
                    l[i * n + i] = sum.sqrt();
                } else {
                    l[i * n + j] = sum / l[j * n + j];
                }
            }
            if !ok {
                break;
            }
        }
        if ok {
            factored = true;
            break;
        }
    }
    if !factored {
        return Err(format!("f64 Cholesky factorization failed for {n}x{n} matrix"));
    }

    let mut out = Vec::with_capacity(rhs_rows.len());
    let mut y = vec![0.0_f64; n];
    for b in rhs_rows {
        for i in 0..n {
            let mut s = b[i];
            for k in 0..i {
                s -= l[i * n + k] * y[k];
            }
            y[i] = s / l[i * n + i];
        }
        let mut x = vec![0.0_f64; n];
        for i in (0..n).rev() {
            let mut s = y[i];
            for k in (i + 1)..n {
                s -= l[k * n + i] * x[k];
            }
            x[i] = s / l[i * n + i];
        }
        out.push(x);
    }
    Ok(out)
}

// ============================================================================
// Pure-Rust Exact CPU Reference Forward + Backward for `L_start..=L_end`
// ============================================================================

#[inline]
fn sigmoid_f32_cpu(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn matmul_nt_bf16_cpu(x: &[f32], w_bf16: &[u16], t: usize, out_dim: usize, in_dim: usize) -> Vec<f32> {
    let mut y = vec![0.0_f32; t * out_dim];
    for step in 0..t {
        let xr = &x[step * in_dim..(step + 1) * in_dim];
        let yr = &mut y[step * out_dim..(step + 1) * out_dim];
        for o in 0..out_dim {
            let wr = &w_bf16[o * in_dim..(o + 1) * in_dim];
            let mut s = 0.0_f32;
            for i in 0..in_dim {
                s += xr[i] * bf16_to_f32_scalar(wr[i]);
            }
            yr[o] = s;
        }
    }
    y
}

fn matmul_nn_bf16_cpu(dy: &[f32], w_bf16: &[u16], t: usize, out_dim: usize, in_dim: usize) -> Vec<f32> {
    // dx[t, in_dim] = dy[t, out_dim] @ W[out_dim, in_dim]
    let mut dx = vec![0.0_f32; t * in_dim];
    for step in 0..t {
        let dyr = &dy[step * out_dim..(step + 1) * out_dim];
        let dxr = &mut dx[step * in_dim..(step + 1) * in_dim];
        for o in 0..out_dim {
            let g = dyr[o];
            if g == 0.0 {
                continue;
            }
            let wr = &w_bf16[o * in_dim..(o + 1) * in_dim];
            for i in 0..in_dim {
                dxr[i] += g * bf16_to_f32_scalar(wr[i]);
            }
        }
    }
    dx
}

fn lora_fwd_add_cpu(
    x: &[f32],
    pair: &LoraPair,
    scale: f32,
    t: usize,
    y_inout: &mut [f32],
) -> Vec<f32> {
    let r = pair.rank;
    let in_d = pair.in_dim;
    let out_d = pair.out_dim;
    let mut z = vec![0.0_f32; t * r];
    for step in 0..t {
        let xr = &x[step * in_d..(step + 1) * in_d];
        for k in 0..r {
            let ar = &pair.a[k * in_d..(k + 1) * in_d];
            let mut s = 0.0_f32;
            for i in 0..in_d {
                s += xr[i] * ar[i];
            }
            z[step * r + k] = s;
        }
        let yr = &mut y_inout[step * out_d..(step + 1) * out_d];
        for o in 0..out_d {
            let br = &pair.b[o * r..(o + 1) * r];
            let mut s = 0.0_f32;
            for k in 0..r {
                s += z[step * r + k] * br[k];
            }
            yr[o] += scale * s;
        }
    }
    z
}

fn lora_bwd_cpu(
    x: &[f32],
    z: &[f32],
    dy: &[f32],
    pair: &mut LoraPair,
    scale: f32,
    t: usize,
    dx_inout: &mut [f32],
) {
    let r = pair.rank;
    let in_d = pair.in_dim;
    let out_d = pair.out_dim;
    let mut dz = vec![0.0_f32; t * r];
    for step in 0..t {
        let dyr = &dy[step * out_d..(step + 1) * out_d];
        let zr = &z[step * r..(step + 1) * r];
        for o in 0..out_d {
            let g = dyr[o] * scale;
            let br = &pair.b[o * r..(o + 1) * r];
            let gbr = &mut pair.grad_b[o * r..(o + 1) * r];
            for k in 0..r {
                gbr[k] += g * zr[k];
                dz[step * r + k] += g * br[k];
            }
        }
    }
    for step in 0..t {
        let dzr = &dz[step * r..(step + 1) * r];
        let xr = &x[step * in_d..(step + 1) * in_d];
        let dxr = &mut dx_inout[step * in_d..(step + 1) * in_d];
        for k in 0..r {
            let g = dzr[k];
            let ar = &pair.a[k * in_d..(k + 1) * in_d];
            let gar = &mut pair.grad_a[k * in_d..(k + 1) * in_d];
            for i in 0..in_d {
                gar[i] += g * xr[i];
                dxr[i] += g * ar[i];
            }
        }
    }
}

fn layernorm_1d_bwd_cpu(
    x: &[f32],
    dy: &[f32],
    w: &[f32],
    t: usize,
    c: usize,
    eps: f32,
    dx_acc: &mut [f32],
) {
    for step in 0..t {
        let xr = &x[step * c..(step + 1) * c];
        let dyr = &dy[step * c..(step + 1) * c];
        let dxr = &mut dx_acc[step * c..(step + 1) * c];
        let mean: f32 = xr.iter().copied().sum::<f32>() / (c as f32);
        let var: f32 = xr.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / (c as f32);
        let inv_std = 1.0 / (var + eps).sqrt();
        let mut sg = 0.0_f32;
        let mut sgx = 0.0_f32;
        for j in 0..c {
            let xhat = (xr[j] - mean) * inv_std;
            let g = dyr[j] * w[j];
            sg += g;
            sgx += g * xhat;
        }
        let scale = inv_std / (c as f32);
        for j in 0..c {
            let xhat = (xr[j] - mean) * inv_std;
            let g = dyr[j] * w[j];
            dxr[j] += scale * ((c as f32) * g - sg - xhat * sgx);
        }
    }
}

fn token_shift_fwd_cpu(norm: &[f32], factor: &[f32], t: usize, c: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; t * c];
    for step in 0..t {
        for j in 0..c {
            let cur = norm[step * c + j];
            let prev = if step == 0 {
                0.0
            } else {
                norm[(step - 1) * c + j]
            };
            out[step * c + j] = cur + (prev - cur) * factor[j];
        }
    }
    out
}

fn token_shift_bwd_add_cpu(dxm: &[f32], factor: &[f32], t: usize, c: usize, dn: &mut [f32]) {
    for step in 0..t {
        for j in 0..c {
            let f = factor[j];
            let mut g = (1.0 - f) * dxm[step * c + j];
            if step + 1 < t {
                g += f * dxm[(step + 1) * c + j];
            }
            dn[step * c + j] += g;
        }
    }
}

struct CpuLayerCache {
    x_in: Vec<f32>,
    attn_norm: Vec<f32>,
    xm_v: Vec<f32>,
    r: Vec<f32>,
    k_raw: Vec<f32>,
    k_scaled: Vec<f32>,
    v_raw: Vec<f32>,
    vg_raw: Vec<f32>,
    v_low: Vec<f32>,
    v: Vec<f32>,
    w_low: Vec<f32>,
    w_raw: Vec<f32>,
    w_exp: Vec<f32>,
    a_low: Vec<f32>,
    a_out: Vec<f32>,
    g_low: Vec<f32>,
    g_out: Vec<f32>,
    kk: Vec<f32>,
    s_prev_all: Vec<f32>,
    y_wkv: Vec<f32>,
    y_out: Vec<f32>,
    z_o: Vec<f32>,
    x_mid: Vec<f32>,
    ffn_norm: Vec<f32>,
    xm_ffn: Vec<f32>,
    k_pre: Vec<f32>,
    k_act: Vec<f32>,
    z_key: Vec<f32>,
    z_val: Vec<f32>,
}

/// Optional per-layer VJP capture sink used by Engine A (`optimizer_updates = 0`).
struct VjpLayerSink<'a> {
    /// For each relative layer idx: callback `(rel_idx, y_out, dx_mid, k_act, dx_out)`
    on_layer: &'a mut dyn FnMut(usize, &[f32], &[f32], &[f32], &[f32]),
    /// Callback `(h_post_masked, dlogits_masked, targets)`
    on_lm_head: &'a mut dyn FnMut(&[f32], &[f32], &[u32]),
}

fn forward_backward_upper_cpu(
    model: &ResidentRwkv7G1jModel,
    sample: &CachedPrefixSample,
    mut adapters: Option<&mut DeepLoraAdapters>,
    layer_start: usize,
    layer_end: usize,
    compute_backward: bool,
    mut vjp_sink: Option<VjpLayerSink<'_>>,
) -> Result<f64, String> {
    let layers = model
        .cpu_layers_ref()
        .ok_or_else(|| "CPU layers not loaded".to_string())?;
    let lm_head = model
        .cpu_lm_head_ref()
        .ok_or_else(|| "CPU lm_head not loaded".to_string())?;
    let (fn_w, fn_b) = model.final_norm_weights();
    let cfg = &model.config;
    let t = sample.seq_len;
    let c = cfg.hidden_size;
    let ffn = cfg.intermediate_size;
    let heads = cfg.num_heads;
    let hd = cfg.head_dim;
    let eps = cfg.norm_eps;
    let vocab = cfg.vocab_size;
    let num_upper = layer_end - layer_start + 1;
    let scale = adapters.as_ref().map_or(0.0, |a| a.scaling());

    let mut x = sample.x_in.clone();
    let mut caches: Vec<CpuLayerCache> = Vec::with_capacity(num_upper);

    for rel in 0..num_upper {
        let l = layer_start + rel;
        let layer: &CpuG1jLayer = &layers[l];
        let x_in = x.clone();

        let mut attn_norm = vec![0.0_f32; t * c];
        layernorm_1d_cpu(
            &x_in,
            Some(&layer.attn_norm_w),
            Some(&layer.attn_norm_b),
            &mut attn_norm,
            t,
            c,
            eps,
        )
        .map_err(|e| e.to_string())?;

        let xm_r = token_shift_fwd_cpu(&attn_norm, &layer.x_r, t, c);
        let xm_k = token_shift_fwd_cpu(&attn_norm, &layer.x_k, t, c);
        let xm_v = token_shift_fwd_cpu(&attn_norm, &layer.x_v, t, c);
        let xm_w = token_shift_fwd_cpu(&attn_norm, &layer.x_w, t, c);
        let xm_a = token_shift_fwd_cpu(&attn_norm, &layer.x_a, t, c);
        let xm_g = token_shift_fwd_cpu(&attn_norm, &layer.x_g, t, c);

        let r = matmul_nt_bf16_cpu(&xm_r, &layer.r_proj, t, c, c);
        let k_raw = matmul_nt_bf16_cpu(&xm_k, &layer.k_proj, t, c, c);
        let v_raw = matmul_nt_bf16_cpu(&xm_v, &layer.v_proj, t, c, c);

        let (v_low, vg_raw, v) = if l > 0
            && let (Some(vl0), Some(vl2), Some(vlb)) =
                (&layer.v_lora0, &layer.v_lora2, &layer.v_lora2_b)
        {
            let v_low = matmul_nt_bf16_cpu(&xm_v, vl0, t, cfg.v_low_rank_dim, c);
            let vg_raw = matmul_nt_bf16_cpu(&v_low, vl2, t, c, cfg.v_low_rank_dim);
            let mut v = vec![0.0_f32; t * c];
            for idx in 0..(t * c) {
                let sig = sigmoid_f32_cpu(vg_raw[idx] + vlb[idx % c]);
                v[idx] = v_raw[idx] + (sample.v_first[idx] - v_raw[idx]) * sig;
            }
            (v_low, vg_raw, v)
        } else {
            (Vec::new(), Vec::new(), v_raw.clone())
        };

        let mut w_low = matmul_nt_bf16_cpu(&xm_w, &layer.w_lora0, t, cfg.decay_low_rank_dim, c);
        for val in &mut w_low {
            *val = val.tanh();
        }
        let w_raw = matmul_nt_bf16_cpu(&w_low, &layer.w_lora2, t, c, cfg.decay_low_rank_dim);
        let mut w_exp = vec![0.0_f32; t * c];
        for idx in 0..(t * c) {
            let sig = sigmoid_f32_cpu(w_raw[idx] + layer.w_lora2_b[idx % c]);
            w_exp[idx] = (-0.606_530_67 * sig).exp();
        }

        let a_low = matmul_nt_bf16_cpu(&xm_a, &layer.a_lora0, t, cfg.a_low_rank_dim, c);
        let a_raw = matmul_nt_bf16_cpu(&a_low, &layer.a_lora2, t, c, cfg.a_low_rank_dim);
        let mut a_out = vec![0.0_f32; t * c];
        for idx in 0..(t * c) {
            a_out[idx] = sigmoid_f32_cpu(a_raw[idx] + layer.a_lora2_b[idx % c]);
        }

        let mut g_low = matmul_nt_bf16_cpu(&xm_g, &layer.g_lora0, t, cfg.gate_low_rank_dim, c);
        for val in &mut g_low {
            *val = sigmoid_f32_cpu(*val);
        }
        let g_out = matmul_nt_bf16_cpu(&g_low, &layer.g_lora2, t, c, cfg.gate_low_rank_dim);

        let mut kk = vec![0.0_f32; t * c];
        let mut k_scaled = vec![0.0_f32; t * c];
        for step in 0..t {
            for h in 0..heads {
                let base = step * c + h * hd;
                let h_base = h * hd;
                let mut sum_sq = 0.0_f32;
                for d in 0..hd {
                    let sc = k_raw[base + d] * layer.k_k[h_base + d];
                    sum_sq += sc * sc;
                }
                let inv = 1.0 / sum_sq.sqrt().max(1e-12);
                for d in 0..hd {
                    let kv = k_raw[base + d];
                    kk[base + d] = kv * layer.k_k[h_base + d] * inv;
                    k_scaled[base + d] =
                        kv * (1.0 + (a_out[base + d] - 1.0) * layer.k_a[h_base + d]);
                }
            }
        }

        let step_stride = heads * hd * hd;
        let mut s_prev_all = vec![0.0_f32; t * step_stride];
        let mut s_cur = vec![0.0_f32; step_stride];
        let mut y_wkv = vec![0.0_f32; t * c];
        for step in 0..t {
            s_prev_all[step * step_stride..(step + 1) * step_stride].copy_from_slice(&s_cur);
            for h in 0..heads {
                let h_off = step * c + h * hd;
                for i in 0..hd {
                    let row_off = h * hd * hd + i * hd;
                    let mut u_i = 0.0_f32;
                    for j in 0..hd {
                        u_i += s_cur[row_off + j] * (-kk[h_off + j]);
                    }
                    let vi = v[h_off + i];
                    let mut yi = 0.0_f32;
                    for j in 0..hd {
                        let sn = s_cur[row_off + j] * w_exp[h_off + j]
                            + u_i * (kk[h_off + j] * a_out[h_off + j])
                            + vi * k_scaled[h_off + j];
                        s_cur[row_off + j] = sn;
                        yi += sn * r[h_off + j];
                    }
                    y_wkv[h_off + i] = yi;
                }
            }
        }

        let mut y_out = vec![0.0_f32; t * c];
        let geps = (hd as f32) * eps;
        for step in 0..t {
            for h in 0..heads {
                let base = step * c + h * hd;
                let h_base = h * hd;
                let mut mean = 0.0_f32;
                for d in 0..hd {
                    mean += y_wkv[base + d];
                }
                mean /= hd as f32;
                let mut var_sum = 0.0_f32;
                let mut alpha = 0.0_f32;
                for d in 0..hd {
                    let diff = y_wkv[base + d] - mean;
                    var_sum += diff * diff;
                    alpha += r[base + d] * k_scaled[base + d] * layer.r_k[h_base + d];
                }
                let inv_std = 1.0 / (var_sum / (hd as f32) + geps).sqrt();
                for d in 0..hd {
                    let gn = (y_wkv[base + d] - mean) * inv_std * layer.g_norm_w[h_base + d]
                        + layer.g_norm_b[h_base + d];
                    y_out[base + d] = (gn + alpha * v[base + d]) * g_out[base + d];
                }
            }
        }

        let mut att_out = matmul_nt_bf16_cpu(&y_out, &layer.o_proj, t, c, c);
        let z_o = if let Some(ad) = adapters.as_deref() {
            lora_fwd_add_cpu(&y_out, &ad.layers[rel].o_proj, scale, t, &mut att_out)
        } else {
            Vec::new()
        };
        let mut x_mid = x_in.clone();
        for idx in 0..(t * c) {
            x_mid[idx] += att_out[idx];
        }

        let mut ffn_norm = vec![0.0_f32; t * c];
        layernorm_1d_cpu(
            &x_mid,
            Some(&layer.ffn_norm_w),
            Some(&layer.ffn_norm_b),
            &mut ffn_norm,
            t,
            c,
            eps,
        )
        .map_err(|e| e.to_string())?;
        let xm_ffn = token_shift_fwd_cpu(&ffn_norm, &layer.ffn_x_k, t, c);
        let mut k_pre = matmul_nt_bf16_cpu(&xm_ffn, &layer.ffn_key, t, ffn, c);
        let z_key = if let Some(ad) = adapters.as_deref() {
            lora_fwd_add_cpu(&xm_ffn, &ad.layers[rel].ffn_key, scale, t, &mut k_pre)
        } else {
            Vec::new()
        };
        let k_act: Vec<f32> = k_pre
            .iter()
            .map(|&v| {
                let p = v.max(0.0);
                p * p
            })
            .collect();
        let mut ffn_out = matmul_nt_bf16_cpu(&k_act, &layer.ffn_val, t, c, ffn);
        let z_val = if let Some(ad) = adapters.as_deref() {
            lora_fwd_add_cpu(&k_act, &ad.layers[rel].ffn_val, scale, t, &mut ffn_out)
        } else {
            Vec::new()
        };
        let mut x_out = x_mid.clone();
        for idx in 0..(t * c) {
            x_out[idx] += ffn_out[idx];
        }
        x = x_out;

        if compute_backward {
            caches.push(CpuLayerCache {
                x_in,
                attn_norm,
                xm_v,
                r,
                k_raw,
                k_scaled,
                v_raw,
                vg_raw,
                v_low,
                v,
                w_low,
                w_raw,
                w_exp,
                a_low,
                a_out,
                g_low,
                g_out,
                kk,
                s_prev_all,
                y_wkv,
                y_out,
                z_o,
                x_mid,
                ffn_norm,
                xm_ffn,
                k_pre,
                k_act,
                z_key,
                z_val,
            });
        }
    }

    // Final norm + masked lm_head cross-entropy
    let mut h_post = vec![0.0_f32; t * c];
    layernorm_1d_cpu(&x, Some(fn_w), Some(fn_b), &mut h_post, t, c, eps)
        .map_err(|e| e.to_string())?;
    let m = sample.mask_positions.len();
    if m == 0 {
        return Ok(0.0);
    }
    let mut h_masked = vec![0.0_f32; m * c];
    for (row, &pos) in sample.mask_positions.iter().enumerate() {
        h_masked[row * c..(row + 1) * c].copy_from_slice(&h_post[pos * c..(pos + 1) * c]);
    }
    let mut logits = matmul_nt_bf16_cpu(&h_masked, lm_head, m, vocab, c);
    let mut total_loss = 0.0_f64;
    let inv_m = 1.0_f32 / (m as f32);
    for row in 0..m {
        let lr = &mut logits[row * vocab..(row + 1) * vocab];
        let max_v = lr.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum_e = 0.0_f64;
        for &v in lr.iter() {
            sum_e += ((v - max_v) as f64).exp();
        }
        let lse = (max_v as f64) + sum_e.ln();
        let tgt = sample.targets[row] as usize;
        total_loss += lse - (lr[tgt] as f64);
        if compute_backward {
            for (v, slot) in lr.iter_mut().enumerate() {
                let p = ((*slot as f64) - lse).exp() as f32;
                *slot = (p - if v == tgt { 1.0 } else { 0.0 }) * inv_m;
            }
        }
    }
    let mean_loss = total_loss / (m as f64);
    if !compute_backward {
        return Ok(mean_loss);
    }

    if let Some(sink) = vjp_sink.as_mut() {
        (sink.on_lm_head)(&h_masked, &logits, &sample.targets);
    }

    // Backward through lm_head & final_norm
    let dh_masked = matmul_nn_bf16_cpu(&logits, lm_head, m, vocab, c);
    let mut dh = vec![0.0_f32; t * c];
    for (row, &pos) in sample.mask_positions.iter().enumerate() {
        dh[pos * c..(pos + 1) * c].copy_from_slice(&dh_masked[row * c..(row + 1) * c]);
    }
    let mut dx = vec![0.0_f32; t * c];
    layernorm_1d_bwd_cpu(&x, &dh, fn_w, t, c, eps, &mut dx);

    // Backward through L_end down to L_start
    for rel in (0..num_upper).rev() {
        let l = layer_start + rel;
        let layer = &layers[l];
        let cache = &caches[rel];

        let dx_out = dx;
        let mut dx_mid = dx_out.clone();

        // FFN value backward
        let mut dk_act = matmul_nn_bf16_cpu(&dx_out, &layer.ffn_val, t, c, ffn);
        if let Some(ad) = adapters.as_deref_mut() {
            lora_bwd_cpu(
                &cache.k_act,
                &cache.z_val,
                &dx_out,
                &mut ad.layers[rel].ffn_val,
                scale,
                t,
                &mut dk_act,
            );
        }
        // sqrelu backward
        let mut dk_pre = vec![0.0_f32; t * ffn];
        for i in 0..(t * ffn) {
            let v = cache.k_pre[i];
            dk_pre[i] = if v > 0.0 { dk_act[i] * 2.0 * v } else { 0.0 };
        }
        // FFN key backward
        let mut dxm_ffn = matmul_nn_bf16_cpu(&dk_pre, &layer.ffn_key, t, ffn, c);
        if let Some(ad) = adapters.as_deref_mut() {
            lora_bwd_cpu(
                &cache.xm_ffn,
                &cache.z_key,
                &dk_pre,
                &mut ad.layers[rel].ffn_key,
                scale,
                t,
                &mut dxm_ffn,
            );
        }
        let mut dffn_norm = vec![0.0_f32; t * c];
        token_shift_bwd_add_cpu(&dxm_ffn, &layer.ffn_x_k, t, c, &mut dffn_norm);
        layernorm_1d_bwd_cpu(
            &cache.x_mid,
            &dffn_norm,
            &layer.ffn_norm_w,
            t,
            c,
            eps,
            &mut dx_mid,
        );

        if let Some(sink) = vjp_sink.as_mut() {
            (sink.on_layer)(rel, &cache.y_out, &dx_mid, &cache.k_act, &dx_out);
        }

        // Attention o_proj backward
        let mut dx_in = dx_mid.clone();
        let mut dy_out = matmul_nn_bf16_cpu(&dx_mid, &layer.o_proj, t, c, c);
        if let Some(ad) = adapters.as_deref_mut() {
            lora_bwd_cpu(
                &cache.y_out,
                &cache.z_o,
                &dx_mid,
                &mut ad.layers[rel].o_proj,
                scale,
                t,
                &mut dy_out,
            );
        }

        // GroupNorm + r_k bonus + gate backward
        let geps = (hd as f32) * eps;
        let mut dy_wkv = vec![0.0_f32; t * c];
        let mut dr_bonus = vec![0.0_f32; t * c];
        let mut dk_bonus = vec![0.0_f32; t * c];
        let mut dv_bonus = vec![0.0_f32; t * c];
        let mut dg = vec![0.0_f32; t * c];
        for step in 0..t {
            for h in 0..heads {
                let base = step * c + h * hd;
                let h_base = h * hd;
                let mut mean = 0.0_f32;
                for d in 0..hd {
                    mean += cache.y_wkv[base + d];
                }
                mean /= hd as f32;
                let mut var_sum = 0.0_f32;
                let mut alpha = 0.0_f32;
                for d in 0..hd {
                    let diff = cache.y_wkv[base + d] - mean;
                    var_sum += diff * diff;
                    alpha += cache.r[base + d] * cache.k_scaled[base + d] * layer.r_k[h_base + d];
                }
                let inv_std = 1.0 / (var_sum / (hd as f32) + geps).sqrt();
                let mut d_alpha = 0.0_f32;
                let mut sum_gw = 0.0_f32;
                let mut sum_gwx = 0.0_f32;
                for d in 0..hd {
                    let xhat = (cache.y_wkv[base + d] - mean) * inv_std;
                    let gn = xhat * layer.g_norm_w[h_base + d] + layer.g_norm_b[h_base + d];
                    let dyo = dy_out[base + d];
                    dg[base + d] = dyo * (gn + alpha * cache.v[base + d]);
                    let di = dyo * cache.g_out[base + d];
                    dv_bonus[base + d] = di * alpha;
                    d_alpha += di * cache.v[base + d];
                    let gw = di * layer.g_norm_w[h_base + d];
                    sum_gw += gw;
                    sum_gwx += gw * xhat;
                }
                let sc = inv_std / (hd as f32);
                for d in 0..hd {
                    let xhat = (cache.y_wkv[base + d] - mean) * inv_std;
                    let di = dy_out[base + d] * cache.g_out[base + d];
                    let gw = di * layer.g_norm_w[h_base + d];
                    dy_wkv[base + d] = sc * ((hd as f32) * gw - sum_gw - xhat * sum_gwx);
                    dr_bonus[base + d] = d_alpha * cache.k_scaled[base + d] * layer.r_k[h_base + d];
                    dk_bonus[base + d] = d_alpha * cache.r[base + d] * layer.r_k[h_base + d];
                }
            }
        }

        // Reverse-time exact WKV-7 BPTT backward
        let step_stride = heads * hd * hd;
        let mut ds = vec![0.0_f32; step_stride];
        let mut dw_exp = vec![0.0_f32; t * c];
        let mut dkk = vec![0.0_f32; t * c];
        let mut da_out = vec![0.0_f32; t * c];
        let mut dk_scaled = vec![0.0_f32; t * c];
        let mut dv = vec![0.0_f32; t * c];
        let mut dr = vec![0.0_f32; t * c];

        for step in (0..t).rev() {
            let s_prev_step = &cache.s_prev_all[step * step_stride..(step + 1) * step_stride];
            for h in 0..heads {
                let h_off = step * c + h * hd;
                let mut col_dr = vec![0.0_f32; hd];
                let mut col_dk = vec![0.0_f32; hd];
                let mut col_dw = vec![0.0_f32; hd];
                let mut col_dkka = vec![0.0_f32; hd];
                let mut col_dkku = vec![0.0_f32; hd];

                for i in 0..hd {
                    let row_off = h * hd * hd + i * hd;
                    let mut p_i = 0.0_f32;
                    for j in 0..hd {
                        p_i += s_prev_step[row_off + j] * (-cache.kk[h_off + j]);
                    }
                    let vi = cache.v[h_off + i];
                    let dy_i = dy_wkv[h_off + i];
                    let mut dv_i = 0.0_f32;
                    let mut dp_i = 0.0_f32;
                    for j in 0..hd {
                        let sp = s_prev_step[row_off + j];
                        let wj = cache.w_exp[h_off + j];
                        let kkj = cache.kk[h_off + j];
                        let aj = cache.a_out[h_off + j];
                        let kj = cache.k_scaled[h_off + j];
                        let rj = cache.r[h_off + j];

                        let st = sp * wj + p_i * (kkj * aj) + vi * kj;
                        let ds_tot = ds[row_off + j] + dy_i * rj;
                        ds[row_off + j] = ds_tot;

                        dv_i += ds_tot * kj;
                        dp_i += ds_tot * (kkj * aj);

                        col_dr[j] += dy_i * st;
                        col_dk[j] += ds_tot * vi;
                        col_dw[j] += ds_tot * sp;
                        col_dkka[j] += ds_tot * p_i;
                    }
                    dv[h_off + i] = dv_i + dv_bonus[h_off + i];
                    for j in 0..hd {
                        let sp = s_prev_step[row_off + j];
                        col_dkku[j] += -dp_i * sp;
                        ds[row_off + j] =
                            ds[row_off + j] * cache.w_exp[h_off + j] + dp_i * (-cache.kk[h_off + j]);
                    }
                }
                for j in 0..hd {
                    dr[h_off + j] = col_dr[j] + dr_bonus[h_off + j];
                    dk_scaled[h_off + j] = col_dk[j] + dk_bonus[h_off + j];
                    dw_exp[h_off + j] = col_dw[j];
                    da_out[h_off + j] = col_dkka[j] * cache.kk[h_off + j];
                    dkk[h_off + j] = col_dkka[j] * cache.a_out[h_off + j] + col_dkku[j];
                }
            }
        }

        // prep_kk_k backward
        let mut dk_raw = vec![0.0_f32; t * c];
        for step in 0..t {
            for h in 0..heads {
                let base = step * c + h * hd;
                let h_base = h * hd;
                let mut sum_sq = 0.0_f32;
                let mut dot = 0.0_f32;
                for d in 0..hd {
                    let sc = cache.k_raw[base + d] * layer.k_k[h_base + d];
                    sum_sq += sc * sc;
                    dot += dkk[base + d] * cache.kk[base + d];
                }
                let raw_norm = sum_sq.sqrt();
                let clamped = raw_norm < 1e-12;
                let inv_norm = 1.0 / if clamped { 1e-12 } else { raw_norm };
                for d in 0..hd {
                    let kv = cache.k_raw[base + d];
                    let dks = dk_scaled[base + d];
                    da_out[base + d] += dks * kv * layer.k_a[h_base + d];
                    let dk1 = dks * (1.0 + (cache.a_out[base + d] - 1.0) * layer.k_a[h_base + d]);
                    let du = if clamped {
                        dkk[base + d] * inv_norm
                    } else {
                        (dkk[base + d] - cache.kk[base + d] * dot) * inv_norm
                    };
                    dk_raw[base + d] = dk1 + du * layer.k_k[h_base + d];
                }
            }
        }

        // Accumulate d(attn_norm) from all 6 token-shifted branches
        let mut dattn_norm = vec![0.0_f32; t * c];

        // r
        let dxm_r = matmul_nn_bf16_cpu(&dr, &layer.r_proj, t, c, c);
        token_shift_bwd_add_cpu(&dxm_r, &layer.x_r, t, c, &mut dattn_norm);

        // k
        let dxm_k = matmul_nn_bf16_cpu(&dk_raw, &layer.k_proj, t, c, c);
        token_shift_bwd_add_cpu(&dxm_k, &layer.x_k, t, c, &mut dattn_norm);

        // v + v_mix
        let (dv_raw, dxm_v_extra) = if l > 0
            && let (Some(vl0), Some(vl2), Some(vlb)) =
                (&layer.v_lora0, &layer.v_lora2, &layer.v_lora2_b)
        {
            let mut dv_raw = vec![0.0_f32; t * c];
            let mut dvg_raw = vec![0.0_f32; t * c];
            for idx in 0..(t * c) {
                let sig = sigmoid_f32_cpu(cache.vg_raw[idx] + vlb[idx % c]);
                dv_raw[idx] = dv[idx] * (1.0 - sig);
                dvg_raw[idx] =
                    dv[idx] * (sample.v_first[idx] - cache.v_raw[idx]) * sig * (1.0 - sig);
            }
            let dv_low = matmul_nn_bf16_cpu(&dvg_raw, vl2, t, c, cfg.v_low_rank_dim);
            let dxm_vl = matmul_nn_bf16_cpu(&dv_low, vl0, t, cfg.v_low_rank_dim, c);
            (dv_raw, Some(dxm_vl))
        } else {
            (dv, None)
        };
        let mut dxm_v = matmul_nn_bf16_cpu(&dv_raw, &layer.v_proj, t, c, c);
        if let Some(extra) = dxm_v_extra {
            for i in 0..(t * c) {
                dxm_v[i] += extra[i];
            }
        }
        token_shift_bwd_add_cpu(&dxm_v, &layer.x_v, t, c, &mut dattn_norm);

        // w
        let mut dw_raw = vec![0.0_f32; t * c];
        for idx in 0..(t * c) {
            let sig = sigmoid_f32_cpu(cache.w_raw[idx] + layer.w_lora2_b[idx % c]);
            dw_raw[idx] = dw_exp[idx] * cache.w_exp[idx] * (-0.606_530_67) * sig * (1.0 - sig);
        }
        let mut dw_low = matmul_nn_bf16_cpu(&dw_raw, &layer.w_lora2, t, c, cfg.decay_low_rank_dim);
        for i in 0..dw_low.len() {
            let th = cache.w_low[i];
            dw_low[i] *= 1.0 - th * th;
        }
        let dxm_w = matmul_nn_bf16_cpu(&dw_low, &layer.w_lora0, t, cfg.decay_low_rank_dim, c);
        token_shift_bwd_add_cpu(&dxm_w, &layer.x_w, t, c, &mut dattn_norm);

        // a
        let mut da_raw = vec![0.0_f32; t * c];
        for idx in 0..(t * c) {
            let av = cache.a_out[idx];
            da_raw[idx] = da_out[idx] * av * (1.0 - av);
        }
        let da_low = matmul_nn_bf16_cpu(&da_raw, &layer.a_lora2, t, c, cfg.a_low_rank_dim);
        let dxm_a = matmul_nn_bf16_cpu(&da_low, &layer.a_lora0, t, cfg.a_low_rank_dim, c);
        token_shift_bwd_add_cpu(&dxm_a, &layer.x_a, t, c, &mut dattn_norm);

        // g
        let mut dg_low = matmul_nn_bf16_cpu(&dg, &layer.g_lora2, t, c, cfg.gate_low_rank_dim);
        for i in 0..dg_low.len() {
            let sg = cache.g_low[i];
            dg_low[i] *= sg * (1.0 - sg);
        }
        let dxm_g = matmul_nn_bf16_cpu(&dg_low, &layer.g_lora0, t, cfg.gate_low_rank_dim, c);
        token_shift_bwd_add_cpu(&dxm_g, &layer.x_g, t, c, &mut dattn_norm);

        // attn_norm backward -> dx_in
        layernorm_1d_bwd_cpu(
            &cache.x_in,
            &dattn_norm,
            &layer.attn_norm_w,
            t,
            c,
            eps,
            &mut dx_in,
        );
        let _ = (&cache.attn_norm, &cache.xm_v, &cache.v_low, &cache.a_low, &cache.ffn_norm);
        dx = dx_in;
    }

    Ok(mean_loss)
}

// ============================================================================
// Pure-Rust + CUDA GPU Forward + Exact Full-BPTT Backward for `L_start..=L_end`
// ============================================================================

struct GpuLoraPairBufs {
    d_a: CudaBuf<f32>,
    d_b: CudaBuf<f32>,
    d_grad_a: CudaBuf<f32>,
    d_grad_b: CudaBuf<f32>,
}

struct GpuLayerLoraBufs {
    o_proj: GpuLoraPairBufs,
    ffn_key: GpuLoraPairBufs,
    ffn_val: GpuLoraPairBufs,
}

struct GpuDeepWorkspace {
    ctx: Arc<CudaContext>,
    cublas: Arc<CublasHandle>,
    kmod: DeepWeightCudaModule,
    cap_t: usize,
    cap_m: usize,
    c: usize,
    ffn: usize,
    heads: usize,
    hd: usize,
    vocab: usize,
    max_rank_attn: usize,
    lora_rank: usize,
    lm_chunk: usize,
    // Reusable device buffers
    d_w_f32: CudaBuf<f32>,
    d_zero_c: CudaBuf<f32>,
    d_v_first: CudaBuf<f32>,
    d_x_saved: Vec<CudaBuf<f32>>, // [num_upper + 1] saved residual inputs x_in[rel] + x_top
    d_norm: CudaBuf<f32>,
    d_xm: CudaBuf<f32>,
    d_xm_v: CudaBuf<f32>,
    d_xm_ffn: CudaBuf<f32>,
    d_r: CudaBuf<f32>,
    d_k_raw: CudaBuf<f32>,
    d_k_scaled: CudaBuf<f32>,
    d_v_raw: CudaBuf<f32>,
    d_vg_raw: CudaBuf<f32>,
    d_v: CudaBuf<f32>,
    d_w_low: CudaBuf<f32>,
    d_w_raw: CudaBuf<f32>,
    d_w_exp: CudaBuf<f32>,
    d_a_low: CudaBuf<f32>,
    d_a_out: CudaBuf<f32>,
    d_g_low: CudaBuf<f32>,
    d_g_out: CudaBuf<f32>,
    d_kk: CudaBuf<f32>,
    d_s_prev_all: CudaBuf<f32>,
    d_y_wkv: CudaBuf<f32>,
    d_y_out: CudaBuf<f32>,
    d_x_mid: CudaBuf<f32>,
    d_k_pre: CudaBuf<f32>,
    d_k_act: CudaBuf<f32>,
    d_tmp_c: CudaBuf<f32>,
    d_tmp_c2: CudaBuf<f32>,
    d_tmp_ffn: CudaBuf<f32>,
    d_tmp_low: CudaBuf<f32>,
    d_dx: CudaBuf<f32>,
    d_dx_mid: CudaBuf<f32>,
    d_dx_in: CudaBuf<f32>,
    d_dy_out: CudaBuf<f32>,
    d_dy_wkv: CudaBuf<f32>,
    d_dr_b: CudaBuf<f32>,
    d_dk_b: CudaBuf<f32>,
    d_dv_b: CudaBuf<f32>,
    d_dg: CudaBuf<f32>,
    d_dw_exp: CudaBuf<f32>,
    d_dkk: CudaBuf<f32>,
    d_da_out: CudaBuf<f32>,
    d_dk_scaled: CudaBuf<f32>,
    d_dv: CudaBuf<f32>,
    d_dr: CudaBuf<f32>,
    d_dnorm: CudaBuf<f32>,
    // LoRA scratch
    d_z_o: CudaBuf<f32>,
    d_z_key: CudaBuf<f32>,
    d_z_val: CudaBuf<f32>,
    d_dz: CudaBuf<f32>,
    d_trans: CudaBuf<f32>,
    // LM head & cross-entropy scratch
    d_h_post: CudaBuf<f32>,
    d_h_masked: CudaBuf<f32>,
    d_mask_idx: CudaBuf<i32>,
    d_targets: CudaBuf<i32>,
    d_losses: CudaBuf<f32>,
    d_logits: CudaBuf<f32>,
    d_logits_slab: CudaBuf<f32>,
    d_lm_chunk_f32: CudaBuf<f32>,
}

impl GpuDeepWorkspace {
    fn new(
        model: &ResidentRwkv7G1jModel,
        num_upper: usize,
        cap_t: usize,
        cap_m: usize,
        lora_rank: usize,
    ) -> Result<Self, CudaError> {
        let ctx = model
            .engine()
            .cuda_context()
            .cloned()
            .ok_or_else(|| CudaError::Unavailable("no CUDA context".into()))?;
        let cublas = model
            .engine()
            .cublas()
            .cloned()
            .ok_or_else(|| CudaError::Unavailable("no cuBLAS handle".into()))?;
        let kmod = DeepWeightCudaModule::load(&ctx)?;

        let cfg = &model.config;
        let c = cfg.hidden_size;
        let ffn = cfg.intermediate_size;
        let heads = cfg.num_heads;
        let hd = cfg.head_dim;
        let vocab = cfg.vocab_size;
        let max_rank_attn = cfg
            .decay_low_rank_dim
            .max(cfg.a_low_rank_dim)
            .max(cfg.v_low_rank_dim)
            .max(cfg.gate_low_rank_dim);
        let r_alloc = lora_rank.max(1);
        let lm_chunk = vocab.min(16_384);
        let tc = cap_t * c;
        let tf = cap_t * ffn;
        let max_w = (ffn * c).max(c * c);
        let mut d_x_saved = Vec::with_capacity(num_upper + 1);
        for _ in 0..=num_upper {
            d_x_saved.push(CudaBuf::alloc(&ctx, tc)?);
        }

        let zero_c = vec![0.0_f32; c];
        Ok(Self {
            d_w_f32: CudaBuf::alloc(&ctx, max_w)?,
            d_zero_c: CudaBuf::from_slice(&ctx, &zero_c)?,
            d_v_first: CudaBuf::alloc(&ctx, tc)?,
            d_x_saved,
            d_norm: CudaBuf::alloc(&ctx, tc)?,
            d_xm: CudaBuf::alloc(&ctx, tc)?,
            d_xm_v: CudaBuf::alloc(&ctx, tc)?,
            d_xm_ffn: CudaBuf::alloc(&ctx, tc)?,
            d_r: CudaBuf::alloc(&ctx, tc)?,
            d_k_raw: CudaBuf::alloc(&ctx, tc)?,
            d_k_scaled: CudaBuf::alloc(&ctx, tc)?,
            d_v_raw: CudaBuf::alloc(&ctx, tc)?,
            d_vg_raw: CudaBuf::alloc(&ctx, tc)?,
            d_v: CudaBuf::alloc(&ctx, tc)?,
            d_w_low: CudaBuf::alloc(&ctx, cap_t * cfg.decay_low_rank_dim.max(1))?,
            d_w_raw: CudaBuf::alloc(&ctx, tc)?,
            d_w_exp: CudaBuf::alloc(&ctx, tc)?,
            d_a_low: CudaBuf::alloc(&ctx, cap_t * cfg.a_low_rank_dim.max(1))?,
            d_a_out: CudaBuf::alloc(&ctx, tc)?,
            d_g_low: CudaBuf::alloc(&ctx, cap_t * cfg.gate_low_rank_dim.max(1))?,
            d_g_out: CudaBuf::alloc(&ctx, tc)?,
            d_kk: CudaBuf::alloc(&ctx, tc)?,
            d_s_prev_all: CudaBuf::alloc(&ctx, cap_t * heads * hd * hd)?,
            d_y_wkv: CudaBuf::alloc(&ctx, tc)?,
            d_y_out: CudaBuf::alloc(&ctx, tc)?,
            d_x_mid: CudaBuf::alloc(&ctx, tc)?,
            d_k_pre: CudaBuf::alloc(&ctx, tf)?,
            d_k_act: CudaBuf::alloc(&ctx, tf)?,
            d_tmp_c: CudaBuf::alloc(&ctx, tc)?,
            d_tmp_c2: CudaBuf::alloc(&ctx, tc)?,
            d_tmp_ffn: CudaBuf::alloc(&ctx, tf)?,
            d_tmp_low: CudaBuf::alloc(&ctx, cap_t * max_rank_attn.max(1))?,
            d_dx: CudaBuf::alloc(&ctx, tc)?,
            d_dx_mid: CudaBuf::alloc(&ctx, tc)?,
            d_dx_in: CudaBuf::alloc(&ctx, tc)?,
            d_dy_out: CudaBuf::alloc(&ctx, tc)?,
            d_dy_wkv: CudaBuf::alloc(&ctx, tc)?,
            d_dr_b: CudaBuf::alloc(&ctx, tc)?,
            d_dk_b: CudaBuf::alloc(&ctx, tc)?,
            d_dv_b: CudaBuf::alloc(&ctx, tc)?,
            d_dg: CudaBuf::alloc(&ctx, tc)?,
            d_dw_exp: CudaBuf::alloc(&ctx, tc)?,
            d_dkk: CudaBuf::alloc(&ctx, tc)?,
            d_da_out: CudaBuf::alloc(&ctx, tc)?,
            d_dk_scaled: CudaBuf::alloc(&ctx, tc)?,
            d_dv: CudaBuf::alloc(&ctx, tc)?,
            d_dr: CudaBuf::alloc(&ctx, tc)?,
            d_dnorm: CudaBuf::alloc(&ctx, tc)?,
            d_z_o: CudaBuf::alloc(&ctx, cap_t * r_alloc)?,
            d_z_key: CudaBuf::alloc(&ctx, cap_t * r_alloc)?,
            d_z_val: CudaBuf::alloc(&ctx, cap_t * r_alloc)?,
            d_dz: CudaBuf::alloc(&ctx, cap_t * r_alloc)?,
            d_trans: CudaBuf::alloc(&ctx, tf.max(cap_t * r_alloc))?,
            d_h_post: CudaBuf::alloc(&ctx, tc)?,
            d_h_masked: CudaBuf::alloc(&ctx, cap_m.max(1) * c)?,
            d_mask_idx: CudaBuf::alloc_i32(&ctx, cap_m.max(1))?,
            d_targets: CudaBuf::alloc_i32(&ctx, cap_m.max(1))?,
            d_losses: CudaBuf::alloc(&ctx, 2 * cap_m.max(1))?,
            d_logits: CudaBuf::alloc(&ctx, cap_m.max(1) * vocab)?,
            d_logits_slab: CudaBuf::alloc(&ctx, cap_m.max(1) * lm_chunk)?,
            d_lm_chunk_f32: CudaBuf::alloc(&ctx, lm_chunk * c)?,
            ctx,
            cublas,
            kmod,
            cap_t,
            cap_m: cap_m.max(1),
            c,
            ffn,
            heads,
            hd,
            vocab,
            max_rank_attn,
            lora_rank: r_alloc,
            lm_chunk,
        })
    }

    fn bf16_to_f32(&self, src: &CudaBuf<u16>, dst: &CudaBuf<f32>, total: usize) -> Result<(), CudaError> {
        let block = 256u32;
        let grid = (total as u32).div_ceil(block).max(1);
        let mut sp = src.as_dptr();
        let mut dp = dst.as_dptr();
        let mut n = total as i32;
        let mut args: [*mut c_void; 3] = [
            &mut sp as *mut _ as *mut c_void,
            &mut dp as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
        ];
        unsafe {
            self.ctx
                .launch_kernel_async("bf16_to_f32", (grid, 1, 1), (block, 1, 1), 0, &mut args)
        }
    }

    fn bf16_offset_to_f32(
        &self,
        src: &CudaBuf<u16>,
        elem_offset: usize,
        dst: &CudaBuf<f32>,
        total: usize,
    ) -> Result<(), CudaError> {
        let block = 256u32;
        let grid = (total as u32).div_ceil(block).max(1);
        let mut sp = src.as_dptr() + ((elem_offset * 2) as u64);
        let mut dp = dst.as_dptr();
        let mut n = total as i32;
        let mut args: [*mut c_void; 3] = [
            &mut sp as *mut _ as *mut c_void,
            &mut dp as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
        ];
        unsafe {
            self.ctx
                .launch_kernel_async("bf16_to_f32", (grid, 1, 1), (block, 1, 1), 0, &mut args)
        }
    }

    fn layernorm_fwd(
        &self,
        x: &CudaBuf<f32>,
        w: &CudaBuf<f32>,
        b: &CudaBuf<f32>,
        out: &CudaBuf<f32>,
        t: usize,
        c: usize,
        eps: f32,
    ) -> Result<(), CudaError> {
        let mut xp = x.as_dptr();
        let mut wp = w.as_dptr();
        let mut bp = b.as_dptr();
        let mut op = out.as_dptr();
        let mut ti = t as i32;
        let mut ci = c as i32;
        let mut ep = eps;
        let mut args: [*mut c_void; 7] = [
            &mut xp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut ti as *mut _ as *mut c_void,
            &mut ci as *mut _ as *mut c_void,
            &mut ep as *mut _ as *mut c_void,
        ];
        unsafe {
            self.ctx
                .launch_kernel_async("layernorm_1d_f32", (t as u32, 1, 1), (256, 1, 1), 0, &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn layernorm_bwd(
        &self,
        x: &CudaBuf<f32>,
        dy: &CudaBuf<f32>,
        w: &CudaBuf<f32>,
        dx: &CudaBuf<f32>,
        add_to_dx: bool,
        t: usize,
        c: usize,
        eps: f32,
    ) -> Result<(), CudaError> {
        let mut xp = x.as_dptr();
        let mut dyp = dy.as_dptr();
        let mut wp = w.as_dptr();
        let mut dxp = dx.as_dptr();
        let mut add = if add_to_dx { 1i32 } else { 0i32 };
        let mut ti = t as i32;
        let mut ci = c as i32;
        let mut ep = eps;
        let mut args: [*mut c_void; 8] = [
            &mut xp as *mut _ as *mut c_void,
            &mut dyp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut dxp as *mut _ as *mut c_void,
            &mut add as *mut _ as *mut c_void,
            &mut ti as *mut _ as *mut c_void,
            &mut ci as *mut _ as *mut c_void,
            &mut ep as *mut _ as *mut c_void,
        ];
        unsafe {
            self.kmod
                .launch_async("dw_layernorm_1d_bwd_f32", (t as u32, 1, 1), (256, 1, 1), &mut args)
        }
    }

    fn token_shift_fwd(
        &self,
        norm: &CudaBuf<f32>,
        x_factor: &CudaBuf<f32>,
        out: &CudaBuf<f32>,
        t: usize,
        c: usize,
    ) -> Result<(), CudaError> {
        let grid = ((t * c) as u32).div_ceil(256).max(1);
        let mut np = norm.as_dptr();
        let mut zp = self.d_zero_c.as_dptr();
        let mut fp = x_factor.as_dptr();
        let mut op = out.as_dptr();
        let mut ti = t as i32;
        let mut ci = c as i32;
        let mut args: [*mut c_void; 6] = [
            &mut np as *mut _ as *mut c_void,
            &mut zp as *mut _ as *mut c_void,
            &mut fp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut ti as *mut _ as *mut c_void,
            &mut ci as *mut _ as *mut c_void,
        ];
        unsafe {
            self.ctx.launch_kernel_async(
                "rwkv7_token_shift_seq_f32",
                (grid, 1, 1),
                (256, 1, 1),
                0,
                &mut args,
            )
        }
    }

    fn token_shift_bwd(
        &self,
        dxm: &CudaBuf<f32>,
        x_factor: &CudaBuf<f32>,
        dn: &CudaBuf<f32>,
        add_to_dn: bool,
        t: usize,
        c: usize,
    ) -> Result<(), CudaError> {
        let grid = ((t * c) as u32).div_ceil(256).max(1);
        let mut dxp = dxm.as_dptr();
        let mut fp = x_factor.as_dptr();
        let mut dnp = dn.as_dptr();
        let mut add = if add_to_dn { 1i32 } else { 0i32 };
        let mut ti = t as i32;
        let mut ci = c as i32;
        let mut args: [*mut c_void; 6] = [
            &mut dxp as *mut _ as *mut c_void,
            &mut fp as *mut _ as *mut c_void,
            &mut dnp as *mut _ as *mut c_void,
            &mut add as *mut _ as *mut c_void,
            &mut ti as *mut _ as *mut c_void,
            &mut ci as *mut _ as *mut c_void,
        ];
        unsafe {
            self.kmod
                .launch_async("dw_token_shift_bwd_f32", (grid, 1, 1), (256, 1, 1), &mut args)
        }
    }

    fn transpose(&self, src: &CudaBuf<f32>, dst: &CudaBuf<f32>, rows: usize, cols: usize) -> Result<(), CudaError> {
        let grid = ((rows * cols) as u32).div_ceil(256).max(1);
        let mut sp = src.as_dptr();
        let mut dp = dst.as_dptr();
        let mut ri = rows as i32;
        let mut ci = cols as i32;
        let mut args: [*mut c_void; 4] = [
            &mut sp as *mut _ as *mut c_void,
            &mut dp as *mut _ as *mut c_void,
            &mut ri as *mut _ as *mut c_void,
            &mut ci as *mut _ as *mut c_void,
        ];
        unsafe {
            self.kmod
                .launch_async("dw_transpose_f32", (grid, 1, 1), (256, 1, 1), &mut args)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn lora_fwd_add_cublas(
        cublas: &CublasHandle,
        x: &CudaBuf<f32>,
        pair: &GpuLoraPairBufs,
        t: usize,
        out_d: usize,
        in_d: usize,
        r: usize,
        scale: f32,
        z_out: &mut CudaBuf<f32>,
        y_inout: &mut CudaBuf<f32>,
    ) -> Result<(), CudaError> {
        cublas.sgemm_nt_row_major(t, r, in_d, 1.0, x, &pair.d_a, 0.0, z_out)?;
        cublas.sgemm_nt_row_major(t, out_d, r, scale, z_out, &pair.d_b, 1.0, y_inout)
    }

    /// Run single layer `l` forward on GPU from `x_in_buf` into `x_out_buf`, populating all
    /// intermediate buffers in `self` (including `d_s_prev_all` when `save_for_bwd` is true).
    #[allow(clippy::too_many_arguments)]
    fn run_layer_fwd_gpu(
        &mut self,
        layer: &GpuG1jLayer,
        l: usize,
        cfg: &crate::g1j_gpu::Rwkv7G1jConfig,
        t: usize,
        x_in_idx: usize,
        x_out_idx: Option<usize>,
        lora: Option<&GpuLayerLoraBufs>,
        scale: f32,
        lora_rank: usize,
    ) -> Result<(), CudaError> {
        let c = self.c;
        let ffn = self.ffn;
        let heads = self.heads;
        let hd = self.hd;
        let eps = cfg.norm_eps;
        let tc = t * c;
        let block = 256u32;
        let grid_tc = (tc as u32).div_ceil(block).max(1);

        // 1. attn_norm
        self.layernorm_fwd(
            &self.d_x_saved[x_in_idx],
            &layer.attn_norm_w,
            &layer.attn_norm_b,
            &self.d_norm,
            t,
            c,
            eps,
        )?;

        // r = r_proj(shift(x_r))
        self.token_shift_fwd(&self.d_norm, &layer.x_r, &self.d_xm, t, c)?;
        self.bf16_to_f32(&layer.r_proj, &self.d_w_f32, c * c)?;
        self.cublas
            .sgemm_nt_row_major(t, c, c, 1.0, &self.d_xm, &self.d_w_f32, 0.0, &mut self.d_r)?;

        // k_raw = k_proj(shift(x_k))
        self.token_shift_fwd(&self.d_norm, &layer.x_k, &self.d_xm, t, c)?;
        self.bf16_to_f32(&layer.k_proj, &self.d_w_f32, c * c)?;
        self.cublas
            .sgemm_nt_row_major(t, c, c, 1.0, &self.d_xm, &self.d_w_f32, 0.0, &mut self.d_k_raw)?;

        // v_raw = v_proj(shift(x_v)) + v_mix
        self.token_shift_fwd(&self.d_norm, &layer.x_v, &self.d_xm_v, t, c)?;
        self.bf16_to_f32(&layer.v_proj, &self.d_w_f32, c * c)?;
        self.cublas
            .sgemm_nt_row_major(t, c, c, 1.0, &self.d_xm_v, &self.d_w_f32, 0.0, &mut self.d_v_raw)?;
        if l > 0
            && let (Some(vl0), Some(vl2), Some(vlb)) =
                (&layer.v_lora0, &layer.v_lora2, &layer.v_lora2_b)
        {
            let vr = cfg.v_low_rank_dim;
            self.bf16_to_f32(vl0, &self.d_w_f32, vr * c)?;
            self.cublas
                .sgemm_nt_row_major(t, vr, c, 1.0, &self.d_xm_v, &self.d_w_f32, 0.0, &mut self.d_tmp_low)?;
            self.bf16_to_f32(vl2, &self.d_w_f32, c * vr)?;
            self.cublas.sgemm_nt_row_major(
                t,
                c,
                vr,
                1.0,
                &self.d_tmp_low,
                &self.d_w_f32,
                0.0,
                &mut self.d_vg_raw,
            )?;
            let mut vrp = self.d_v_raw.as_dptr();
            let mut vfp = self.d_v_first.as_dptr();
            let mut vgp = self.d_vg_raw.as_dptr();
            let mut bp = vlb.as_dptr();
            let mut vop = self.d_v.as_dptr();
            let mut ti = t as i32;
            let mut ci = c as i32;
            let mut args: [*mut c_void; 7] = [
                &mut vrp as *mut _ as *mut c_void,
                &mut vfp as *mut _ as *mut c_void,
                &mut vgp as *mut _ as *mut c_void,
                &mut bp as *mut _ as *mut c_void,
                &mut vop as *mut _ as *mut c_void,
                &mut ti as *mut _ as *mut c_void,
                &mut ci as *mut _ as *mut c_void,
            ];
            unsafe {
                self.kmod
                    .launch_async("dw_v_mix_fwd_f32", (grid_tc, 1, 1), (block, 1, 1), &mut args)?;
            }
        } else {
            self.d_v.copy_from_device_prefix(&self.d_v_raw, tc)?;
        }

        // w
        let wr = cfg.decay_low_rank_dim;
        self.token_shift_fwd(&self.d_norm, &layer.x_w, &self.d_xm, t, c)?;
        self.bf16_to_f32(&layer.w_lora0, &self.d_w_f32, wr * c)?;
        self.cublas
            .sgemm_nt_row_major(t, wr, c, 1.0, &self.d_xm, &self.d_w_f32, 0.0, &mut self.d_w_low)?;
        {
            let mut lp = self.d_w_low.as_dptr();
            let mut n = (t * wr) as i32;
            let mut args: [*mut c_void; 2] = [
                &mut lp as *mut _ as *mut c_void,
                &mut n as *mut _ as *mut c_void,
            ];
            unsafe {
                self.ctx.launch_kernel_async(
                    "tanh_inplace_f32",
                    (((t * wr) as u32).div_ceil(block).max(1), 1, 1),
                    (block, 1, 1),
                    0,
                    &mut args,
                )?;
            }
        }
        self.bf16_to_f32(&layer.w_lora2, &self.d_w_f32, c * wr)?;
        self.cublas
            .sgemm_nt_row_major(t, c, wr, 1.0, &self.d_w_low, &self.d_w_f32, 0.0, &mut self.d_w_raw)?;
        {
            let mut wrp = self.d_w_raw.as_dptr();
            let mut wbp = layer.w_lora2_b.as_dptr();
            let mut wep = self.d_w_exp.as_dptr();
            let mut ti = t as i32;
            let mut ci = c as i32;
            let mut args: [*mut c_void; 5] = [
                &mut wrp as *mut _ as *mut c_void,
                &mut wbp as *mut _ as *mut c_void,
                &mut wep as *mut _ as *mut c_void,
                &mut ti as *mut _ as *mut c_void,
                &mut ci as *mut _ as *mut c_void,
            ];
            unsafe {
                self.ctx.launch_kernel_async(
                    "rwkv7_decay_exp_seq_f32",
                    (grid_tc, 1, 1),
                    (block, 1, 1),
                    0,
                    &mut args,
                )?;
            }
        }

        // a
        let ar = cfg.a_low_rank_dim;
        self.token_shift_fwd(&self.d_norm, &layer.x_a, &self.d_xm, t, c)?;
        self.bf16_to_f32(&layer.a_lora0, &self.d_w_f32, ar * c)?;
        self.cublas
            .sgemm_nt_row_major(t, ar, c, 1.0, &self.d_xm, &self.d_w_f32, 0.0, &mut self.d_a_low)?;
        self.bf16_to_f32(&layer.a_lora2, &self.d_w_f32, c * ar)?;
        self.cublas
            .sgemm_nt_row_major(t, c, ar, 1.0, &self.d_a_low, &self.d_w_f32, 0.0, &mut self.d_tmp_c)?;
        {
            let mut arp = self.d_tmp_c.as_dptr();
            let mut abp = layer.a_lora2_b.as_dptr();
            let mut aop = self.d_a_out.as_dptr();
            let mut ti = t as i32;
            let mut ci = c as i32;
            let mut args: [*mut c_void; 5] = [
                &mut arp as *mut _ as *mut c_void,
                &mut abp as *mut _ as *mut c_void,
                &mut aop as *mut _ as *mut c_void,
                &mut ti as *mut _ as *mut c_void,
                &mut ci as *mut _ as *mut c_void,
            ];
            unsafe {
                self.ctx.launch_kernel_async(
                    "rwkv7_a_act_seq_f32",
                    (grid_tc, 1, 1),
                    (block, 1, 1),
                    0,
                    &mut args,
                )?;
            }
        }

        // g
        let gr = cfg.gate_low_rank_dim;
        self.token_shift_fwd(&self.d_norm, &layer.x_g, &self.d_xm, t, c)?;
        self.bf16_to_f32(&layer.g_lora0, &self.d_w_f32, gr * c)?;
        self.cublas
            .sgemm_nt_row_major(t, gr, c, 1.0, &self.d_xm, &self.d_w_f32, 0.0, &mut self.d_g_low)?;
        {
            let mut lp = self.d_g_low.as_dptr();
            let mut n = (t * gr) as i32;
            let mut args: [*mut c_void; 2] = [
                &mut lp as *mut _ as *mut c_void,
                &mut n as *mut _ as *mut c_void,
            ];
            unsafe {
                self.ctx.launch_kernel_async(
                    "sigmoid_inplace_f32",
                    (((t * gr) as u32).div_ceil(block).max(1), 1, 1),
                    (block, 1, 1),
                    0,
                    &mut args,
                )?;
            }
        }
        self.bf16_to_f32(&layer.g_lora2, &self.d_w_f32, c * gr)?;
        self.cublas
            .sgemm_nt_row_major(t, c, gr, 1.0, &self.d_g_low, &self.d_w_f32, 0.0, &mut self.d_g_out)?;

        // prep_kk_k (preserving k_raw)
        {
            let total_th = (t * heads) as u32;
            let mut krp = self.d_k_raw.as_dptr();
            let mut ap = self.d_a_out.as_dptr();
            let mut kkwp = layer.k_k.as_dptr();
            let mut kawp = layer.k_a.as_dptr();
            let mut kkop = self.d_kk.as_dptr();
            let mut ksop = self.d_k_scaled.as_dptr();
            let mut ti = t as i32;
            let mut hi = heads as i32;
            let mut hdi = hd as i32;
            let mut args: [*mut c_void; 9] = [
                &mut krp as *mut _ as *mut c_void,
                &mut ap as *mut _ as *mut c_void,
                &mut kkwp as *mut _ as *mut c_void,
                &mut kawp as *mut _ as *mut c_void,
                &mut kkop as *mut _ as *mut c_void,
                &mut ksop as *mut _ as *mut c_void,
                &mut ti as *mut _ as *mut c_void,
                &mut hi as *mut _ as *mut c_void,
                &mut hdi as *mut _ as *mut c_void,
            ];
            unsafe {
                self.kmod.launch_async(
                    "dw_prep_kk_k_fwd_f32",
                    (total_th.div_ceil(8).max(1), 1, 1),
                    (block, 1, 1),
                    &mut args,
                )?;
            }
        }

        // wkv7 forward saving s_prev_all
        {
            let mut wp = self.d_w_exp.as_dptr();
            let mut kkp = self.d_kk.as_dptr();
            let mut ap = self.d_a_out.as_dptr();
            let mut kp = self.d_k_scaled.as_dptr();
            let mut vp = self.d_v.as_dptr();
            let mut rp = self.d_r.as_dptr();
            let mut sp = self.d_s_prev_all.as_dptr();
            let mut yp = self.d_y_wkv.as_dptr();
            let mut ti = t as i32;
            let mut hi = heads as i32;
            let mut hdi = hd as i32;
            let mut args: [*mut c_void; 11] = [
                &mut wp as *mut _ as *mut c_void,
                &mut kkp as *mut _ as *mut c_void,
                &mut ap as *mut _ as *mut c_void,
                &mut kp as *mut _ as *mut c_void,
                &mut vp as *mut _ as *mut c_void,
                &mut rp as *mut _ as *mut c_void,
                &mut sp as *mut _ as *mut c_void,
                &mut yp as *mut _ as *mut c_void,
                &mut ti as *mut _ as *mut c_void,
                &mut hi as *mut _ as *mut c_void,
                &mut hdi as *mut _ as *mut c_void,
            ];
            unsafe {
                self.kmod.launch_async(
                    "dw_wkv_fwd_save_seq_f32",
                    (heads as u32, 1, 1),
                    (hd as u32, 1, 1),
                    &mut args,
                )?;
            }
        }

        // gnorm_bonus_gate (preserving y_wkv)
        {
            let total_th = (t * heads) as u32;
            let mut ywp = self.d_y_wkv.as_dptr();
            let mut rp = self.d_r.as_dptr();
            let mut kp = self.d_k_scaled.as_dptr();
            let mut vp = self.d_v.as_dptr();
            let mut gp = self.d_g_out.as_dptr();
            let mut rkp = layer.r_k.as_dptr();
            let mut gnwp = layer.g_norm_w.as_dptr();
            let mut gnbp = layer.g_norm_b.as_dptr();
            let mut yop = self.d_y_out.as_dptr();
            let mut ti = t as i32;
            let mut hi = heads as i32;
            let mut hdi = hd as i32;
            let mut geps = (hd as f32) * eps;
            let mut args: [*mut c_void; 13] = [
                &mut ywp as *mut _ as *mut c_void,
                &mut rp as *mut _ as *mut c_void,
                &mut kp as *mut _ as *mut c_void,
                &mut vp as *mut _ as *mut c_void,
                &mut gp as *mut _ as *mut c_void,
                &mut rkp as *mut _ as *mut c_void,
                &mut gnwp as *mut _ as *mut c_void,
                &mut gnbp as *mut _ as *mut c_void,
                &mut yop as *mut _ as *mut c_void,
                &mut ti as *mut _ as *mut c_void,
                &mut hi as *mut _ as *mut c_void,
                &mut hdi as *mut _ as *mut c_void,
                &mut geps as *mut _ as *mut c_void,
            ];
            unsafe {
                self.kmod.launch_async(
                    "dw_gnorm_bonus_gate_fwd_f32",
                    (total_th.div_ceil(8).max(1), 1, 1),
                    (block, 1, 1),
                    &mut args,
                )?;
            }
        }

        // x_mid = x_in + o_proj(y_out) (+ LoRA)
        self.bf16_to_f32(&layer.o_proj, &self.d_w_f32, c * c)?;
        self.cublas
            .sgemm_nt_row_major(t, c, c, 1.0, &self.d_y_out, &self.d_w_f32, 0.0, &mut self.d_tmp_c)?;
        if let Some(lb) = lora {
            Self::lora_fwd_add_cublas(
                &self.cublas,
                &self.d_y_out,
                &lb.o_proj,
                t,
                c,
                c,
                lora_rank,
                scale,
                &mut self.d_z_o,
                &mut self.d_tmp_c,
            )?;
        }
        self.d_x_mid
            .copy_from_device_prefix(&self.d_x_saved[x_in_idx], tc)?;
        {
            let mut yp = self.d_x_mid.as_dptr();
            let mut xp = self.d_tmp_c.as_dptr();
            let mut n = tc as i32;
            let mut args: [*mut c_void; 3] = [
                &mut yp as *mut _ as *mut c_void,
                &mut xp as *mut _ as *mut c_void,
                &mut n as *mut _ as *mut c_void,
            ];
            unsafe {
                self.ctx
                    .launch_kernel_async("vector_add_f32", (grid_tc, 1, 1), (block, 1, 1), 0, &mut args)?;
            }
        }

        // FFN: ffn_norm -> shift -> key (+ LoRA) -> sqrelu -> val (+ LoRA) -> x_out = x_mid + ffn_out
        self.layernorm_fwd(
            &self.d_x_mid,
            &layer.ffn_norm_w,
            &layer.ffn_norm_b,
            &self.d_norm,
            t,
            c,
            eps,
        )?;
        self.token_shift_fwd(&self.d_norm, &layer.ffn_x_k, &self.d_xm_ffn, t, c)?;
        self.bf16_to_f32(&layer.ffn_key, &self.d_w_f32, ffn * c)?;
        self.cublas.sgemm_nt_row_major(
            t,
            ffn,
            c,
            1.0,
            &self.d_xm_ffn,
            &self.d_w_f32,
            0.0,
            &mut self.d_k_pre,
        )?;
        if let Some(lb) = lora {
            Self::lora_fwd_add_cublas(
                &self.cublas,
                &self.d_xm_ffn,
                &lb.ffn_key,
                t,
                ffn,
                c,
                lora_rank,
                scale,
                &mut self.d_z_key,
                &mut self.d_k_pre,
            )?;
        }
        {
            let mut inp = self.d_k_pre.as_dptr();
            let mut outp = self.d_k_act.as_dptr();
            let mut n = (t * ffn) as i32;
            let mut args: [*mut c_void; 3] = [
                &mut inp as *mut _ as *mut c_void,
                &mut outp as *mut _ as *mut c_void,
                &mut n as *mut _ as *mut c_void,
            ];
            unsafe {
                self.ctx.launch_kernel_async(
                    "squared_relu_f32",
                    (((t * ffn) as u32).div_ceil(block).max(1), 1, 1),
                    (block, 1, 1),
                    0,
                    &mut args,
                )?;
            }
        }
        self.bf16_to_f32(&layer.ffn_val, &self.d_w_f32, c * ffn)?;
        self.cublas.sgemm_nt_row_major(
            t,
            c,
            ffn,
            1.0,
            &self.d_k_act,
            &self.d_w_f32,
            0.0,
            &mut self.d_tmp_c,
        )?;
        if let Some(lb) = lora {
            Self::lora_fwd_add_cublas(
                &self.cublas,
                &self.d_k_act,
                &lb.ffn_val,
                t,
                c,
                ffn,
                lora_rank,
                scale,
                &mut self.d_z_val,
                &mut self.d_tmp_c,
            )?;
        }

        if let Some(out_idx) = x_out_idx {
            self.d_x_saved[out_idx].copy_from_device_prefix(&self.d_x_mid, tc)?;
            let mut yp = self.d_x_saved[out_idx].as_dptr();
            let mut xp = self.d_tmp_c.as_dptr();
            let mut n = tc as i32;
            let mut args: [*mut c_void; 3] = [
                &mut yp as *mut _ as *mut c_void,
                &mut xp as *mut _ as *mut c_void,
                &mut n as *mut _ as *mut c_void,
            ];
            unsafe {
                self.ctx
                    .launch_kernel_async("vector_add_f32", (grid_tc, 1, 1), (block, 1, 1), 0, &mut args)?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_backward_sample_gpu(
        &mut self,
        model: &ResidentRwkv7G1jModel,
        sample: &CachedPrefixSample,
        mut gpu_lora: Option<&mut [GpuLayerLoraBufs]>,
        layer_start: usize,
        layer_end: usize,
        scale: f32,
        lora_rank: usize,
        compute_backward: bool,
        mut vjp_sink: Option<VjpLayerSink<'_>>,
    ) -> Result<f64, CudaError> {
        let gpu_layers = model
            .gpu_layers_ref()
            .ok_or_else(|| CudaError::Unavailable("GPU layers missing".into()))?;
        let gpu_lm = model
            .gpu_lm_head_ref()
            .ok_or_else(|| CudaError::Unavailable("GPU lm_head missing".into()))?;
        let (fn_w, fn_b) = model
            .gpu_final_norm_refs()
            .ok_or_else(|| CudaError::Unavailable("GPU final_norm missing".into()))?;
        let cfg = &model.config;
        let t = sample.seq_len;
        let m = sample.mask_positions.len();
        if t == 0 || m == 0 {
            return Ok(0.0);
        }
        let c = self.c;
        let ffn = self.ffn;
        let heads = self.heads;
        let hd = self.hd;
        let eps = cfg.norm_eps;
        let tc = t * c;
        let num_upper = layer_end - layer_start + 1;
        let block = 256u32;
        let grid_tc = (tc as u32).div_ceil(block).max(1);

        // Upload x_in[0] and v_first
        self.d_x_saved[0].copy_from_host_prefix(&sample.x_in)?;
        self.d_v_first.copy_from_host_prefix(&sample.v_first)?;

        // Forward pass L_start..=L_end (checkpointing x_in[rel] for each layer)
        for rel in 0..num_upper {
            let l = layer_start + rel;
            let lb = gpu_lora.as_deref().map(|v| &v[rel]);
            self.run_layer_fwd_gpu(
                &gpu_layers[l],
                l,
                cfg,
                t,
                rel,
                Some(rel + 1),
                lb,
                scale,
                lora_rank,
            )?;
        }

        // Final norm -> d_h_post
        self.layernorm_fwd(&self.d_x_saved[num_upper], fn_w, fn_b, &self.d_h_post, t, c, eps)?;

        // Gather masked rows -> d_h_masked [m, c]
        let mask_i32: Vec<i32> = sample.mask_positions.iter().map(|&p| p as i32).collect();
        let tgt_i32: Vec<i32> = sample.targets.iter().map(|&tok| tok as i32).collect();
        self.d_mask_idx.copy_from_host_i32_prefix(&mask_i32)?;
        self.d_targets.copy_from_host_i32_prefix(&tgt_i32)?;
        {
            let mut sp = self.d_h_post.as_dptr();
            let mut ip = self.d_mask_idx.as_dptr();
            let mut dp = self.d_h_masked.as_dptr();
            let mut mi = m as i32;
            let mut ci = c as i32;
            let mut args: [*mut c_void; 5] = [
                &mut sp as *mut _ as *mut c_void,
                &mut ip as *mut _ as *mut c_void,
                &mut dp as *mut _ as *mut c_void,
                &mut mi as *mut _ as *mut c_void,
                &mut ci as *mut _ as *mut c_void,
            ];
            unsafe {
                self.kmod.launch_async(
                    "dw_gather_rows_f32",
                    (((m * c) as u32).div_ceil(block).max(1), 1, 1),
                    (block, 1, 1),
                    &mut args,
                )?;
            }
        }

        // Chunked lm_head forward: d_logits [m, vocab]
        let mut col0 = 0usize;
        while col0 < self.vocab {
            let chunk = self.lm_chunk.min(self.vocab - col0);
            self.bf16_offset_to_f32(gpu_lm, col0 * c, &self.d_lm_chunk_f32, chunk * c)?;
            self.cublas.sgemm_nt_row_major(
                m,
                chunk,
                c,
                1.0,
                &self.d_h_masked,
                &self.d_lm_chunk_f32,
                0.0,
                &mut self.d_logits_slab,
            )?;
            let mut sp = self.d_logits_slab.as_dptr();
            let mut fp = self.d_logits.as_dptr();
            let mut mi = m as i32;
            let mut ch = chunk as i32;
            let mut tv = self.vocab as i32;
            let mut off = col0 as i32;
            let mut args: [*mut c_void; 6] = [
                &mut sp as *mut _ as *mut c_void,
                &mut fp as *mut _ as *mut c_void,
                &mut mi as *mut _ as *mut c_void,
                &mut ch as *mut _ as *mut c_void,
                &mut tv as *mut _ as *mut c_void,
                &mut off as *mut _ as *mut c_void,
            ];
            unsafe {
                self.kmod.launch_async(
                    "dw_copy_cols_to_full_f32",
                    (((m * chunk) as u32).div_ceil(block).max(1), 1, 1),
                    (block, 1, 1),
                    &mut args,
                )?;
            }
            col0 += chunk;
        }

        // Fused cross-entropy forward + in-place dlogits
        {
            let mut lp = self.d_logits.as_dptr();
            let mut tp = self.d_targets.as_dptr();
            let mut lsp = self.d_losses.as_dptr();
            let mut mi = m as i32;
            let mut vi = self.vocab as i32;
            let mut inv = 1.0_f32 / (m as f32);
            let mut args: [*mut c_void; 6] = [
                &mut lp as *mut _ as *mut c_void,
                &mut tp as *mut _ as *mut c_void,
                &mut lsp as *mut _ as *mut c_void,
                &mut mi as *mut _ as *mut c_void,
                &mut vi as *mut _ as *mut c_void,
                &mut inv as *mut _ as *mut c_void,
            ];
            unsafe {
                self.kmod.launch_async(
                    "dw_cross_entropy_fwd_bwd_f32",
                    (m as u32, 1, 1),
                    (block, 1, 1),
                    &mut args,
                )?;
            }
        }
        let mut h_losses = vec![0.0_f32; 2 * m];
        self.d_losses.copy_to_host_prefix(&mut h_losses)?;
        let mean_loss = (0..m)
            .map(|r| (h_losses[2 * r] as f64) + (h_losses[2 * r + 1] as f64))
            .sum::<f64>()
            / (m as f64);
        if !compute_backward {
            return Ok(mean_loss);
        }

        if let Some(sink) = vjp_sink.as_mut() {
            let mut h_m = vec![0.0_f32; m * c];
            let mut dlog = vec![0.0_f32; m * self.vocab];
            self.d_h_masked.copy_to_host_prefix(&mut h_m)?;
            self.d_logits.copy_to_host_prefix(&mut dlog)?;
            (sink.on_lm_head)(&h_m, &dlog, &sample.targets);
        }

        // Chunked lm_head backward -> d_tmp_c2 (dh_masked [m, c])
        let mut col0 = 0usize;
        while col0 < self.vocab {
            let chunk = self.lm_chunk.min(self.vocab - col0);
            let mut fp = self.d_logits.as_dptr();
            let mut sp = self.d_logits_slab.as_dptr();
            let mut mi = m as i32;
            let mut ch = chunk as i32;
            let mut tv = self.vocab as i32;
            let mut off = col0 as i32;
            let mut args: [*mut c_void; 6] = [
                &mut fp as *mut _ as *mut c_void,
                &mut sp as *mut _ as *mut c_void,
                &mut mi as *mut _ as *mut c_void,
                &mut ch as *mut _ as *mut c_void,
                &mut tv as *mut _ as *mut c_void,
                &mut off as *mut _ as *mut c_void,
            ];
            unsafe {
                self.kmod.launch_async(
                    "dw_copy_cols_from_full_f32",
                    (((m * chunk) as u32).div_ceil(block).max(1), 1, 1),
                    (block, 1, 1),
                    &mut args,
                )?;
            }
            self.bf16_offset_to_f32(gpu_lm, col0 * c, &self.d_lm_chunk_f32, chunk * c)?;
            let beta = if col0 == 0 { 0.0 } else { 1.0 };
            self.cublas.sgemm_row_major(
                m,
                c,
                chunk,
                1.0,
                &self.d_logits_slab,
                &self.d_lm_chunk_f32,
                beta,
                &mut self.d_tmp_c2,
            )?;
            col0 += chunk;
        }

        // Scatter dh_masked into zeroed d_dnorm [t, c], then final_norm backward -> d_dx [t, c]
        {
            let mut zp = self.d_dnorm.as_dptr();
            let mut n = tc as i32;
            let mut args: [*mut c_void; 2] = [
                &mut zp as *mut _ as *mut c_void,
                &mut n as *mut _ as *mut c_void,
            ];
            unsafe {
                self.kmod
                    .launch_async("dw_zero_f32", (grid_tc, 1, 1), (block, 1, 1), &mut args)?;
            }
        }
        {
            let mut sp = self.d_tmp_c2.as_dptr();
            let mut ip = self.d_mask_idx.as_dptr();
            let mut dp = self.d_dnorm.as_dptr();
            let mut mi = m as i32;
            let mut ci = c as i32;
            let mut args: [*mut c_void; 5] = [
                &mut sp as *mut _ as *mut c_void,
                &mut ip as *mut _ as *mut c_void,
                &mut dp as *mut _ as *mut c_void,
                &mut mi as *mut _ as *mut c_void,
                &mut ci as *mut _ as *mut c_void,
            ];
            unsafe {
                self.kmod.launch_async(
                    "dw_scatter_rows_f32",
                    (((m * c) as u32).div_ceil(block).max(1), 1, 1),
                    (block, 1, 1),
                    &mut args,
                )?;
            }
        }
        self.layernorm_bwd(
            &self.d_x_saved[num_upper],
            &self.d_dnorm,
            fn_w,
            &self.d_dx,
            false,
            t,
            c,
            eps,
        )?;

        // Backward L_end down to L_start using activation checkpointing (recompute 1 layer forward, then exact backward!)
        for rel in (0..num_upper).rev() {
            let l = layer_start + rel;
            let layer = &gpu_layers[l];

            // Recompute layer `l` intermediates from checkpointed d_x_saved[rel]
            // (Skip recompute for top layer `num_upper - 1` since its intermediates are already live!)
            if rel + 1 < num_upper {
                let lb = gpu_lora.as_deref().map(|v| &v[rel]);
                self.run_layer_fwd_gpu(layer, l, cfg, t, rel, None, lb, scale, lora_rank)?;
            }

            // dx_mid = dx_out (residual)
            self.d_dx_mid.copy_from_device_prefix(&self.d_dx, tc)?;

            // FFN value backward: dk_act -> d_tmp_ffn
            self.bf16_to_f32(&layer.ffn_val, &self.d_w_f32, c * ffn)?;
            self.cublas.sgemm_row_major(
                t,
                ffn,
                c,
                1.0,
                &self.d_dx,
                &self.d_w_f32,
                0.0,
                &mut self.d_tmp_ffn,
            )?;
            if let Some(lvec) = gpu_lora.as_deref_mut() {
                // Temporarily swap out buffers to avoid borrow conflict
                let d_k_act_ptr = self.d_k_act.as_dptr();
                let _ = d_k_act_ptr;
                self.transpose(&self.d_dx, &self.d_trans, t, c)?;
                self.cublas.sgemm_row_major(
                    c,
                    lora_rank,
                    t,
                    scale,
                    &self.d_trans,
                    &self.d_z_val,
                    1.0,
                    &mut lvec[rel].ffn_val.d_grad_b,
                )?;
                self.cublas.sgemm_row_major(
                    t,
                    lora_rank,
                    c,
                    scale,
                    &self.d_dx,
                    &lvec[rel].ffn_val.d_b,
                    0.0,
                    &mut self.d_dz,
                )?;
                self.transpose(&self.d_dz, &self.d_trans, t, lora_rank)?;
                self.cublas.sgemm_row_major(
                    lora_rank,
                    ffn,
                    t,
                    1.0,
                    &self.d_trans,
                    &self.d_k_act,
                    1.0,
                    &mut lvec[rel].ffn_val.d_grad_a,
                )?;
                self.cublas.sgemm_row_major(
                    t,
                    ffn,
                    lora_rank,
                    1.0,
                    &self.d_dz,
                    &lvec[rel].ffn_val.d_a,
                    1.0,
                    &mut self.d_tmp_ffn,
                )?;
            }

            // sqrelu backward -> d_tmp_ffn in-place (dk_pre)
            {
                let mut pp = self.d_k_pre.as_dptr();
                let mut dap = self.d_tmp_ffn.as_dptr();
                let mut dpp = self.d_tmp_ffn.as_dptr();
                let mut n = (t * ffn) as i32;
                let mut args: [*mut c_void; 4] = [
                    &mut pp as *mut _ as *mut c_void,
                    &mut dap as *mut _ as *mut c_void,
                    &mut dpp as *mut _ as *mut c_void,
                    &mut n as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.kmod.launch_async(
                        "dw_sqrelu_bwd_f32",
                        (((t * ffn) as u32).div_ceil(block).max(1), 1, 1),
                        (block, 1, 1),
                        &mut args,
                    )?;
                }
            }

            // FFN key backward -> d_tmp_c (dxm_ffn)
            self.bf16_to_f32(&layer.ffn_key, &self.d_w_f32, ffn * c)?;
            self.cublas.sgemm_row_major(
                t,
                c,
                ffn,
                1.0,
                &self.d_tmp_ffn,
                &self.d_w_f32,
                0.0,
                &mut self.d_tmp_c,
            )?;
            if let Some(lvec) = gpu_lora.as_deref_mut() {
                self.transpose(&self.d_tmp_ffn, &self.d_trans, t, ffn)?;
                self.cublas.sgemm_row_major(
                    ffn,
                    lora_rank,
                    t,
                    scale,
                    &self.d_trans,
                    &self.d_z_key,
                    1.0,
                    &mut lvec[rel].ffn_key.d_grad_b,
                )?;
                self.cublas.sgemm_row_major(
                    t,
                    lora_rank,
                    ffn,
                    scale,
                    &self.d_tmp_ffn,
                    &lvec[rel].ffn_key.d_b,
                    0.0,
                    &mut self.d_dz,
                )?;
                self.transpose(&self.d_dz, &self.d_trans, t, lora_rank)?;
                self.cublas.sgemm_row_major(
                    lora_rank,
                    c,
                    t,
                    1.0,
                    &self.d_trans,
                    &self.d_xm_ffn,
                    1.0,
                    &mut lvec[rel].ffn_key.d_grad_a,
                )?;
                self.cublas.sgemm_row_major(
                    t,
                    c,
                    lora_rank,
                    1.0,
                    &self.d_dz,
                    &lvec[rel].ffn_key.d_a,
                    1.0,
                    &mut self.d_tmp_c,
                )?;
            }

            // ffn token-shift backward -> d_dnorm; ffn_norm backward -> add to d_dx_mid
            self.token_shift_bwd(&self.d_tmp_c, &layer.ffn_x_k, &self.d_dnorm, false, t, c)?;
            self.layernorm_bwd(
                &self.d_x_mid,
                &self.d_dnorm,
                &layer.ffn_norm_w,
                &self.d_dx_mid,
                true,
                t,
                c,
                eps,
            )?;

            if let Some(sink) = vjp_sink.as_mut() {
                let mut hy = vec![0.0_f32; tc];
                let mut hdxm = vec![0.0_f32; tc];
                let mut hka = vec![0.0_f32; t * ffn];
                let mut hdxo = vec![0.0_f32; tc];
                self.d_y_out.copy_to_host_prefix(&mut hy)?;
                self.d_dx_mid.copy_to_host_prefix(&mut hdxm)?;
                self.d_k_act.copy_to_host_prefix(&mut hka)?;
                self.d_dx.copy_to_host_prefix(&mut hdxo)?;
                (sink.on_layer)(rel, &hy, &hdxm, &hka, &hdxo);
            }

            // Attention o_proj backward: dx_in = dx_mid (residual), dy_out = dx_mid @ W_o (+ LoRA)
            self.d_dx_in.copy_from_device_prefix(&self.d_dx_mid, tc)?;
            self.bf16_to_f32(&layer.o_proj, &self.d_w_f32, c * c)?;
            self.cublas.sgemm_row_major(
                t,
                c,
                c,
                1.0,
                &self.d_dx_mid,
                &self.d_w_f32,
                0.0,
                &mut self.d_dy_out,
            )?;
            if let Some(lvec) = gpu_lora.as_deref_mut() {
                self.transpose(&self.d_dx_mid, &self.d_trans, t, c)?;
                self.cublas.sgemm_row_major(
                    c,
                    lora_rank,
                    t,
                    scale,
                    &self.d_trans,
                    &self.d_z_o,
                    1.0,
                    &mut lvec[rel].o_proj.d_grad_b,
                )?;
                self.cublas.sgemm_row_major(
                    t,
                    lora_rank,
                    c,
                    scale,
                    &self.d_dx_mid,
                    &lvec[rel].o_proj.d_b,
                    0.0,
                    &mut self.d_dz,
                )?;
                self.transpose(&self.d_dz, &self.d_trans, t, lora_rank)?;
                self.cublas.sgemm_row_major(
                    lora_rank,
                    c,
                    t,
                    1.0,
                    &self.d_trans,
                    &self.d_y_out,
                    1.0,
                    &mut lvec[rel].o_proj.d_grad_a,
                )?;
                self.cublas.sgemm_row_major(
                    t,
                    c,
                    lora_rank,
                    1.0,
                    &self.d_dz,
                    &lvec[rel].o_proj.d_a,
                    1.0,
                    &mut self.d_dy_out,
                )?;
            }

            // If we're at the bottom editable layer (rel == 0), we don't need dx_in for earlier frozen layers!
            if rel == 0 {
                break;
            }

            // GroupNorm + r_k bonus + gate backward
            {
                let total_th = (t * heads) as u32;
                let mut ywp = self.d_y_wkv.as_dptr();
                let mut rp = self.d_r.as_dptr();
                let mut kp = self.d_k_scaled.as_dptr();
                let mut vp = self.d_v.as_dptr();
                let mut gp = self.d_g_out.as_dptr();
                let mut rkp = layer.r_k.as_dptr();
                let mut gnwp = layer.g_norm_w.as_dptr();
                let mut gnbp = layer.g_norm_b.as_dptr();
                let mut dyop = self.d_dy_out.as_dptr();
                let mut dywp = self.d_dy_wkv.as_dptr();
                let mut drbp = self.d_dr_b.as_dptr();
                let mut dkbp = self.d_dk_b.as_dptr();
                let mut dvbp = self.d_dv_b.as_dptr();
                let mut dgp = self.d_dg.as_dptr();
                let mut ti = t as i32;
                let mut hi = heads as i32;
                let mut hdi = hd as i32;
                let mut geps = (hd as f32) * eps;
                let mut args: [*mut c_void; 18] = [
                    &mut ywp as *mut _ as *mut c_void,
                    &mut rp as *mut _ as *mut c_void,
                    &mut kp as *mut _ as *mut c_void,
                    &mut vp as *mut _ as *mut c_void,
                    &mut gp as *mut _ as *mut c_void,
                    &mut rkp as *mut _ as *mut c_void,
                    &mut gnwp as *mut _ as *mut c_void,
                    &mut gnbp as *mut _ as *mut c_void,
                    &mut dyop as *mut _ as *mut c_void,
                    &mut dywp as *mut _ as *mut c_void,
                    &mut drbp as *mut _ as *mut c_void,
                    &mut dkbp as *mut _ as *mut c_void,
                    &mut dvbp as *mut _ as *mut c_void,
                    &mut dgp as *mut _ as *mut c_void,
                    &mut ti as *mut _ as *mut c_void,
                    &mut hi as *mut _ as *mut c_void,
                    &mut hdi as *mut _ as *mut c_void,
                    &mut geps as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.kmod.launch_async(
                        "dw_gnorm_bonus_gate_bwd_f32",
                        (total_th.div_ceil(8).max(1), 1, 1),
                        (block, 1, 1),
                        &mut args,
                    )?;
                }
            }

            // Reverse-time exact WKV-7 BPTT backward
            {
                let mut sp = self.d_s_prev_all.as_dptr();
                let mut wp = self.d_w_exp.as_dptr();
                let mut kkp = self.d_kk.as_dptr();
                let mut ap = self.d_a_out.as_dptr();
                let mut kp = self.d_k_scaled.as_dptr();
                let mut vp = self.d_v.as_dptr();
                let mut rp = self.d_r.as_dptr();
                let mut dywp = self.d_dy_wkv.as_dptr();
                let mut drbp = self.d_dr_b.as_dptr();
                let mut dkbp = self.d_dk_b.as_dptr();
                let mut dvbp = self.d_dv_b.as_dptr();
                let mut dwop = self.d_dw_exp.as_dptr();
                let mut dkkop = self.d_dkk.as_dptr();
                let mut daop = self.d_da_out.as_dptr();
                let mut dkop = self.d_dk_scaled.as_dptr();
                let mut dvop = self.d_dv.as_dptr();
                let mut drop_ = self.d_dr.as_dptr();
                let mut ti = t as i32;
                let mut hi = heads as i32;
                let mut hdi = hd as i32;
                let mut args: [*mut c_void; 20] = [
                    &mut sp as *mut _ as *mut c_void,
                    &mut wp as *mut _ as *mut c_void,
                    &mut kkp as *mut _ as *mut c_void,
                    &mut ap as *mut _ as *mut c_void,
                    &mut kp as *mut _ as *mut c_void,
                    &mut vp as *mut _ as *mut c_void,
                    &mut rp as *mut _ as *mut c_void,
                    &mut dywp as *mut _ as *mut c_void,
                    &mut drbp as *mut _ as *mut c_void,
                    &mut dkbp as *mut _ as *mut c_void,
                    &mut dvbp as *mut _ as *mut c_void,
                    &mut dwop as *mut _ as *mut c_void,
                    &mut dkkop as *mut _ as *mut c_void,
                    &mut daop as *mut _ as *mut c_void,
                    &mut dkop as *mut _ as *mut c_void,
                    &mut dvop as *mut _ as *mut c_void,
                    &mut drop_ as *mut _ as *mut c_void,
                    &mut ti as *mut _ as *mut c_void,
                    &mut hi as *mut _ as *mut c_void,
                    &mut hdi as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.kmod.launch_async(
                        "dw_wkv_bwd_seq_f32",
                        (heads as u32, 1, 1),
                        (hd as u32, 1, 1),
                        &mut args,
                    )?;
                }
            }

            // prep_kk_k backward -> d_tmp_c (dk_raw) & adds to d_da_out
            {
                let total_th = (t * heads) as u32;
                let mut krp = self.d_k_raw.as_dptr();
                let mut ap = self.d_a_out.as_dptr();
                let mut kkwp = layer.k_k.as_dptr();
                let mut kawp = layer.k_a.as_dptr();
                let mut kkp = self.d_kk.as_dptr();
                let mut dksp = self.d_dk_scaled.as_dptr();
                let mut dkkp = self.d_dkk.as_dptr();
                let mut dkrp = self.d_tmp_c.as_dptr();
                let mut dap = self.d_da_out.as_dptr();
                let mut ti = t as i32;
                let mut hi = heads as i32;
                let mut hdi = hd as i32;
                let mut args: [*mut c_void; 12] = [
                    &mut krp as *mut _ as *mut c_void,
                    &mut ap as *mut _ as *mut c_void,
                    &mut kkwp as *mut _ as *mut c_void,
                    &mut kawp as *mut _ as *mut c_void,
                    &mut kkp as *mut _ as *mut c_void,
                    &mut dksp as *mut _ as *mut c_void,
                    &mut dkkp as *mut _ as *mut c_void,
                    &mut dkrp as *mut _ as *mut c_void,
                    &mut dap as *mut _ as *mut c_void,
                    &mut ti as *mut _ as *mut c_void,
                    &mut hi as *mut _ as *mut c_void,
                    &mut hdi as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.kmod.launch_async(
                        "dw_prep_kk_k_bwd_f32",
                        (total_th.div_ceil(8).max(1), 1, 1),
                        (block, 1, 1),
                        &mut args,
                    )?;
                }
            }

            // k branch -> d_dnorm (overwrite)
            self.bf16_to_f32(&layer.k_proj, &self.d_w_f32, c * c)?;
            self.cublas.sgemm_row_major(
                t,
                c,
                c,
                1.0,
                &self.d_tmp_c,
                &self.d_w_f32,
                0.0,
                &mut self.d_tmp_c2,
            )?;
            self.token_shift_bwd(&self.d_tmp_c2, &layer.x_k, &self.d_dnorm, false, t, c)?;

            // r branch -> add to d_dnorm
            self.bf16_to_f32(&layer.r_proj, &self.d_w_f32, c * c)?;
            self.cublas
                .sgemm_row_major(t, c, c, 1.0, &self.d_dr, &self.d_w_f32, 0.0, &mut self.d_tmp_c2)?;
            self.token_shift_bwd(&self.d_tmp_c2, &layer.x_r, &self.d_dnorm, true, t, c)?;

            // v + v_mix branch -> add to d_dnorm
            if l > 0
                && let (Some(vl0), Some(vl2), Some(vlb)) =
                    (&layer.v_lora0, &layer.v_lora2, &layer.v_lora2_b)
            {
                let vr = cfg.v_low_rank_dim;
                let mut vrp = self.d_v_raw.as_dptr();
                let mut vfp = self.d_v_first.as_dptr();
                let mut vgp = self.d_vg_raw.as_dptr();
                let mut bp = vlb.as_dptr();
                let mut dvop = self.d_dv.as_dptr();
                let mut dvrp = self.d_tmp_c.as_dptr();
                let mut dvgp = self.d_tmp_c2.as_dptr();
                let mut ti = t as i32;
                let mut ci = c as i32;
                let mut args: [*mut c_void; 9] = [
                    &mut vrp as *mut _ as *mut c_void,
                    &mut vfp as *mut _ as *mut c_void,
                    &mut vgp as *mut _ as *mut c_void,
                    &mut bp as *mut _ as *mut c_void,
                    &mut dvop as *mut _ as *mut c_void,
                    &mut dvrp as *mut _ as *mut c_void,
                    &mut dvgp as *mut _ as *mut c_void,
                    &mut ti as *mut _ as *mut c_void,
                    &mut ci as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.kmod
                        .launch_async("dw_v_mix_bwd_f32", (grid_tc, 1, 1), (block, 1, 1), &mut args)?;
                }
                // dxm_v = dv_raw @ W_v + (dvg_raw @ W_vl2) @ W_vl0
                self.bf16_to_f32(&layer.v_proj, &self.d_w_f32, c * c)?;
                self.cublas.sgemm_row_major(
                    t,
                    c,
                    c,
                    1.0,
                    &self.d_tmp_c,
                    &self.d_w_f32,
                    0.0,
                    &mut self.d_xm,
                )?;
                self.bf16_to_f32(vl2, &self.d_w_f32, c * vr)?;
                self.cublas.sgemm_row_major(
                    t,
                    vr,
                    c,
                    1.0,
                    &self.d_tmp_c2,
                    &self.d_w_f32,
                    0.0,
                    &mut self.d_tmp_low,
                )?;
                self.bf16_to_f32(vl0, &self.d_w_f32, vr * c)?;
                self.cublas.sgemm_row_major(
                    t,
                    c,
                    vr,
                    1.0,
                    &self.d_tmp_low,
                    &self.d_w_f32,
                    1.0,
                    &mut self.d_xm,
                )?;
                self.token_shift_bwd(&self.d_xm, &layer.x_v, &self.d_dnorm, true, t, c)?;
            } else {
                self.bf16_to_f32(&layer.v_proj, &self.d_w_f32, c * c)?;
                self.cublas.sgemm_row_major(
                    t,
                    c,
                    c,
                    1.0,
                    &self.d_dv,
                    &self.d_w_f32,
                    0.0,
                    &mut self.d_xm,
                )?;
                self.token_shift_bwd(&self.d_xm, &layer.x_v, &self.d_dnorm, true, t, c)?;
            }

            // w branch -> add to d_dnorm
            {
                let wr = cfg.decay_low_rank_dim;
                let mut wrp = self.d_w_raw.as_dptr();
                let mut wbp = layer.w_lora2_b.as_dptr();
                let mut wep = self.d_w_exp.as_dptr();
                let mut dwep = self.d_dw_exp.as_dptr();
                let mut dwrp = self.d_tmp_c.as_dptr();
                let mut ti = t as i32;
                let mut ci = c as i32;
                let mut args: [*mut c_void; 7] = [
                    &mut wrp as *mut _ as *mut c_void,
                    &mut wbp as *mut _ as *mut c_void,
                    &mut wep as *mut _ as *mut c_void,
                    &mut dwep as *mut _ as *mut c_void,
                    &mut dwrp as *mut _ as *mut c_void,
                    &mut ti as *mut _ as *mut c_void,
                    &mut ci as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.kmod.launch_async(
                        "dw_decay_exp_bwd_f32",
                        (grid_tc, 1, 1),
                        (block, 1, 1),
                        &mut args,
                    )?;
                }
                self.bf16_to_f32(&layer.w_lora2, &self.d_w_f32, c * wr)?;
                self.cublas.sgemm_row_major(
                    t,
                    wr,
                    c,
                    1.0,
                    &self.d_tmp_c,
                    &self.d_w_f32,
                    0.0,
                    &mut self.d_tmp_low,
                )?;
                {
                    let mut thp = self.d_w_low.as_dptr();
                    let mut dop = self.d_tmp_low.as_dptr();
                    let mut dip = self.d_tmp_low.as_dptr();
                    let mut n = (t * wr) as i32;
                    let mut args: [*mut c_void; 4] = [
                        &mut thp as *mut _ as *mut c_void,
                        &mut dop as *mut _ as *mut c_void,
                        &mut dip as *mut _ as *mut c_void,
                        &mut n as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        self.kmod.launch_async(
                            "dw_tanh_bwd_f32",
                            (((t * wr) as u32).div_ceil(block).max(1), 1, 1),
                            (block, 1, 1),
                            &mut args,
                        )?;
                    }
                }
                self.bf16_to_f32(&layer.w_lora0, &self.d_w_f32, wr * c)?;
                self.cublas.sgemm_row_major(
                    t,
                    c,
                    wr,
                    1.0,
                    &self.d_tmp_low,
                    &self.d_w_f32,
                    0.0,
                    &mut self.d_xm,
                )?;
                self.token_shift_bwd(&self.d_xm, &layer.x_w, &self.d_dnorm, true, t, c)?;
            }

            // a branch -> add to d_dnorm
            {
                let ar = cfg.a_low_rank_dim;
                let mut aop = self.d_a_out.as_dptr();
                let mut daop = self.d_da_out.as_dptr();
                let mut darp = self.d_tmp_c.as_dptr();
                let mut n = tc as i32;
                let mut args: [*mut c_void; 4] = [
                    &mut aop as *mut _ as *mut c_void,
                    &mut daop as *mut _ as *mut c_void,
                    &mut darp as *mut _ as *mut c_void,
                    &mut n as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.kmod
                        .launch_async("dw_a_act_bwd_f32", (grid_tc, 1, 1), (block, 1, 1), &mut args)?;
                }
                self.bf16_to_f32(&layer.a_lora2, &self.d_w_f32, c * ar)?;
                self.cublas.sgemm_row_major(
                    t,
                    ar,
                    c,
                    1.0,
                    &self.d_tmp_c,
                    &self.d_w_f32,
                    0.0,
                    &mut self.d_tmp_low,
                )?;
                self.bf16_to_f32(&layer.a_lora0, &self.d_w_f32, ar * c)?;
                self.cublas.sgemm_row_major(
                    t,
                    c,
                    ar,
                    1.0,
                    &self.d_tmp_low,
                    &self.d_w_f32,
                    0.0,
                    &mut self.d_xm,
                )?;
                self.token_shift_bwd(&self.d_xm, &layer.x_a, &self.d_dnorm, true, t, c)?;
            }

            // g branch -> add to d_dnorm
            {
                let gr = cfg.gate_low_rank_dim;
                self.bf16_to_f32(&layer.g_lora2, &self.d_w_f32, c * gr)?;
                self.cublas.sgemm_row_major(
                    t,
                    gr,
                    c,
                    1.0,
                    &self.d_dg,
                    &self.d_w_f32,
                    0.0,
                    &mut self.d_tmp_low,
                )?;
                {
                    let mut sgp = self.d_g_low.as_dptr();
                    let mut dop = self.d_tmp_low.as_dptr();
                    let mut dip = self.d_tmp_low.as_dptr();
                    let mut n = (t * gr) as i32;
                    let mut args: [*mut c_void; 4] = [
                        &mut sgp as *mut _ as *mut c_void,
                        &mut dop as *mut _ as *mut c_void,
                        &mut dip as *mut _ as *mut c_void,
                        &mut n as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        self.kmod.launch_async(
                            "dw_sigmoid_bwd_f32",
                            (((t * gr) as u32).div_ceil(block).max(1), 1, 1),
                            (block, 1, 1),
                            &mut args,
                        )?;
                    }
                }
                self.bf16_to_f32(&layer.g_lora0, &self.d_w_f32, gr * c)?;
                self.cublas.sgemm_row_major(
                    t,
                    c,
                    gr,
                    1.0,
                    &self.d_tmp_low,
                    &self.d_w_f32,
                    0.0,
                    &mut self.d_xm,
                )?;
                self.token_shift_bwd(&self.d_xm, &layer.x_g, &self.d_dnorm, true, t, c)?;
            }

            // attn_norm backward -> add to d_dx_in, then swap d_dx <- d_dx_in
            self.layernorm_bwd(
                &self.d_x_saved[rel],
                &self.d_dnorm,
                &layer.attn_norm_w,
                &self.d_dx_in,
                true,
                t,
                c,
                eps,
            )?;
            self.d_dx.copy_from_device_prefix(&self.d_dx_in, tc)?;
        }

        let _ = (self.cap_t, self.cap_m, self.max_rank_attn, self.lora_rank);
        Ok(mean_loss)
    }
}

// ============================================================================
// Prefix Caching & Retention Anchor Activation Capture
// ============================================================================

/// Precompute frozen prefix `(L0..layer_start)` inputs `(x_in, v_first)` for a batch of sequences.
pub fn cache_prefix_samples(
    model: &mut ResidentRwkv7G1jModel,
    samples: &[TrainingSample],
    layer_start: usize,
) -> Result<Vec<CachedPrefixSample>, String> {
    let mut out = Vec::with_capacity(samples.len());
    for s in samples {
        if s.tokens.len() < 2 {
            continue;
        }
        let t = s.tokens.len() - 1;
        if s.loss_mask.len() != t {
            return Err(format!(
                "TrainingSample loss_mask len {} != tokens.len() - 1 ({t})",
                s.loss_mask.len()
            ));
        }
        let mut mask_positions = Vec::new();
        let mut targets = Vec::new();
        for (pos, &flag) in s.loss_mask.iter().enumerate() {
            if flag {
                mask_positions.push(pos);
                targets.push(s.tokens[pos + 1]);
            }
        }
        if mask_positions.is_empty() {
            continue;
        }
        let (x_in, v_first) = model
            .run_prefix_layers(&s.tokens[..t], layer_start)
            .map_err(|e| format!("run_prefix_layers: {e}"))?;
        out.push(CachedPrefixSample {
            x_in,
            v_first,
            seq_len: t,
            mask_positions,
            targets,
        });
    }
    Ok(out)
}

/// Capture per-layer Retention Anchor input activations across `layer_start..=layer_end` + `lm_head`.
pub fn capture_anchor_activations(
    model: &mut ResidentRwkv7G1jModel,
    anchor_samples: &[TrainingSample],
    layer_start: usize,
    layer_end: usize,
    max_tokens_per_layer: usize,
) -> Result<CapturedAnchorActivations, String> {
    let cached = cache_prefix_samples(model, anchor_samples, layer_start)?;
    let num_upper = layer_end - layer_start + 1;
    let c = model.config.hidden_size;
    let ffn = model.config.intermediate_size;

    let mut o_proj_inputs: Vec<Vec<Vec<f32>>> = vec![Vec::new(); num_upper];
    let mut ffn_key_inputs: Vec<Vec<Vec<f32>>> = vec![Vec::new(); num_upper];
    let mut ffn_val_inputs: Vec<Vec<Vec<f32>>> = vec![Vec::new(); num_upper];
    let mut lm_head_inputs: Vec<Vec<f32>> = Vec::new();

    if model.gpu_layers_ref().is_some() {
        let max_t = cached.iter().map(|s| s.seq_len).max().unwrap_or(1).max(1);
        let max_m = cached
            .iter()
            .map(|s| s.mask_positions.len())
            .max()
            .unwrap_or(1)
            .max(1);
        let mut ws = GpuDeepWorkspace::new(model, num_upper, max_t, max_m, 1)
            .map_err(|e| e.to_string())?;
        let gpu_layers = model.gpu_layers_ref().unwrap();
        let (fn_w, fn_b) = model.gpu_final_norm_refs().unwrap();
        let cfg = &model.config;

        for s in &cached {
            let t = s.seq_len;
            ws.d_x_saved[0]
                .copy_from_host_prefix(&s.x_in)
                .map_err(|e| e.to_string())?;
            ws.d_v_first
                .copy_from_host_prefix(&s.v_first)
                .map_err(|e| e.to_string())?;
            for rel in 0..num_upper {
                let l = layer_start + rel;
                ws.run_layer_fwd_gpu(&gpu_layers[l], l, cfg, t, rel, Some(rel + 1), None, 0.0, 1)
                    .map_err(|e| e.to_string())?;
                if o_proj_inputs[rel].len() < max_tokens_per_layer {
                    let mut hy = vec![0.0_f32; t * c];
                    let mut hxm = vec![0.0_f32; t * c];
                    let mut hka = vec![0.0_f32; t * ffn];
                    ws.d_y_out
                        .copy_to_host_prefix(&mut hy)
                        .map_err(|e| e.to_string())?;
                    ws.d_xm_ffn
                        .copy_to_host_prefix(&mut hxm)
                        .map_err(|e| e.to_string())?;
                    ws.d_k_act
                        .copy_to_host_prefix(&mut hka)
                        .map_err(|e| e.to_string())?;
                    for &pos in &s.mask_positions {
                        if o_proj_inputs[rel].len() >= max_tokens_per_layer {
                            break;
                        }
                        o_proj_inputs[rel].push(hy[pos * c..(pos + 1) * c].to_vec());
                        ffn_key_inputs[rel].push(hxm[pos * c..(pos + 1) * c].to_vec());
                        ffn_val_inputs[rel].push(hka[pos * ffn..(pos + 1) * ffn].to_vec());
                    }
                }
            }
            if lm_head_inputs.len() < max_tokens_per_layer {
                ws.layernorm_fwd(
                    &ws.d_x_saved[num_upper],
                    fn_w,
                    fn_b,
                    &ws.d_h_post,
                    t,
                    c,
                    cfg.norm_eps,
                )
                .map_err(|e| e.to_string())?;
                let mut hh = vec![0.0_f32; t * c];
                ws.d_h_post
                    .copy_to_host_prefix(&mut hh)
                    .map_err(|e| e.to_string())?;
                for &pos in &s.mask_positions {
                    if lm_head_inputs.len() >= max_tokens_per_layer {
                        break;
                    }
                    lm_head_inputs.push(hh[pos * c..(pos + 1) * c].to_vec());
                }
            }
        }
    } else {
        // CPU path
        let layers = model
            .cpu_layers_ref()
            .ok_or_else(|| "no CPU or GPU layers".to_string())?;
        let (fn_w, fn_b) = model.final_norm_weights();
        let cfg = &model.config;
        let heads = cfg.num_heads;
        let hd = cfg.head_dim;
        let eps = cfg.norm_eps;
        for s in &cached {
            let t = s.seq_len;
            let mut x = s.x_in.clone();
            for rel in 0..num_upper {
                let l = layer_start + rel;
                let layer = &layers[l];
                let mut attn_norm = vec![0.0_f32; t * c];
                layernorm_1d_cpu(
                    &x,
                    Some(&layer.attn_norm_w),
                    Some(&layer.attn_norm_b),
                    &mut attn_norm,
                    t,
                    c,
                    eps,
                )
                .map_err(|e| e.to_string())?;
                let xm_r = token_shift_fwd_cpu(&attn_norm, &layer.x_r, t, c);
                let xm_k = token_shift_fwd_cpu(&attn_norm, &layer.x_k, t, c);
                let xm_v = token_shift_fwd_cpu(&attn_norm, &layer.x_v, t, c);
                let xm_w = token_shift_fwd_cpu(&attn_norm, &layer.x_w, t, c);
                let xm_a = token_shift_fwd_cpu(&attn_norm, &layer.x_a, t, c);
                let xm_g = token_shift_fwd_cpu(&attn_norm, &layer.x_g, t, c);
                let r = matmul_nt_bf16_cpu(&xm_r, &layer.r_proj, t, c, c);
                let k_raw = matmul_nt_bf16_cpu(&xm_k, &layer.k_proj, t, c, c);
                let v_raw = matmul_nt_bf16_cpu(&xm_v, &layer.v_proj, t, c, c);
                let v = if l > 0
                    && let (Some(vl0), Some(vl2), Some(vlb)) =
                        (&layer.v_lora0, &layer.v_lora2, &layer.v_lora2_b)
                {
                    let vl = matmul_nt_bf16_cpu(&xm_v, vl0, t, cfg.v_low_rank_dim, c);
                    let vg = matmul_nt_bf16_cpu(&vl, vl2, t, c, cfg.v_low_rank_dim);
                    (0..t * c)
                        .map(|idx| {
                            let sig = sigmoid_f32_cpu(vg[idx] + vlb[idx % c]);
                            v_raw[idx] + (s.v_first[idx] - v_raw[idx]) * sig
                        })
                        .collect()
                } else {
                    v_raw
                };
                let mut wl = matmul_nt_bf16_cpu(&xm_w, &layer.w_lora0, t, cfg.decay_low_rank_dim, c);
                for v in &mut wl {
                    *v = v.tanh();
                }
                let wr = matmul_nt_bf16_cpu(&wl, &layer.w_lora2, t, c, cfg.decay_low_rank_dim);
                let w_exp: Vec<f32> = (0..t * c)
                    .map(|idx| (-0.606_530_67 * sigmoid_f32_cpu(wr[idx] + layer.w_lora2_b[idx % c])).exp())
                    .collect();
                let al = matmul_nt_bf16_cpu(&xm_a, &layer.a_lora0, t, cfg.a_low_rank_dim, c);
                let ar = matmul_nt_bf16_cpu(&al, &layer.a_lora2, t, c, cfg.a_low_rank_dim);
                let a_out: Vec<f32> = (0..t * c)
                    .map(|idx| sigmoid_f32_cpu(ar[idx] + layer.a_lora2_b[idx % c]))
                    .collect();
                let mut gl = matmul_nt_bf16_cpu(&xm_g, &layer.g_lora0, t, cfg.gate_low_rank_dim, c);
                for v in &mut gl {
                    *v = sigmoid_f32_cpu(*v);
                }
                let g_out = matmul_nt_bf16_cpu(&gl, &layer.g_lora2, t, c, cfg.gate_low_rank_dim);
                let mut kk = vec![0.0_f32; t * c];
                let mut k_sc = vec![0.0_f32; t * c];
                for step in 0..t {
                    for h in 0..heads {
                        let base = step * c + h * hd;
                        let hb = h * hd;
                        let nsq: f32 = (0..hd)
                            .map(|d| (k_raw[base + d] * layer.k_k[hb + d]).powi(2))
                            .sum();
                        let inv = 1.0 / nsq.sqrt().max(1e-12);
                        for d in 0..hd {
                            kk[base + d] = k_raw[base + d] * layer.k_k[hb + d] * inv;
                            k_sc[base + d] = k_raw[base + d] * (1.0 + (a_out[base + d] - 1.0) * layer.k_a[hb + d]);
                        }
                    }
                }
                let mut s_cur = vec![0.0_f32; heads * hd * hd];
                let mut y_wkv = vec![0.0_f32; t * c];
                for step in 0..t {
                    for h in 0..heads {
                        let ho = step * c + h * hd;
                        for i in 0..hd {
                            let ro = h * hd * hd + i * hd;
                            let mut ui = 0.0_f32;
                            for j in 0..hd {
                                ui += s_cur[ro + j] * (-kk[ho + j]);
                            }
                            let mut yi = 0.0_f32;
                            for j in 0..hd {
                                let sn = s_cur[ro + j] * w_exp[ho + j]
                                    + ui * (kk[ho + j] * a_out[ho + j])
                                    + v[ho + i] * k_sc[ho + j];
                                s_cur[ro + j] = sn;
                                yi += sn * r[ho + j];
                            }
                            y_wkv[ho + i] = yi;
                        }
                    }
                }
                let mut y_out = vec![0.0_f32; t * c];
                let geps = (hd as f32) * eps;
                for step in 0..t {
                    for h in 0..heads {
                        let base = step * c + h * hd;
                        let hb = h * hd;
                        let mean = (0..hd).map(|d| y_wkv[base + d]).sum::<f32>() / (hd as f32);
                        let mut vs = 0.0_f32;
                        let mut al = 0.0_f32;
                        for d in 0..hd {
                            let df = y_wkv[base + d] - mean;
                            vs += df * df;
                            al += r[base + d] * k_sc[base + d] * layer.r_k[hb + d];
                        }
                        let inv = 1.0 / (vs / (hd as f32) + geps).sqrt();
                        for d in 0..hd {
                            let gn = (y_wkv[base + d] - mean) * inv * layer.g_norm_w[hb + d]
                                + layer.g_norm_b[hb + d];
                            y_out[base + d] = (gn + al * v[base + d]) * g_out[base + d];
                        }
                    }
                }
                let att_out = matmul_nt_bf16_cpu(&y_out, &layer.o_proj, t, c, c);
                for idx in 0..(t * c) {
                    x[idx] += att_out[idx];
                }
                let mut fn_seq = vec![0.0_f32; t * c];
                layernorm_1d_cpu(
                    &x,
                    Some(&layer.ffn_norm_w),
                    Some(&layer.ffn_norm_b),
                    &mut fn_seq,
                    t,
                    c,
                    eps,
                )
                .map_err(|e| e.to_string())?;
                let xm_ffn = token_shift_fwd_cpu(&fn_seq, &layer.ffn_x_k, t, c);
                let k_pre = matmul_nt_bf16_cpu(&xm_ffn, &layer.ffn_key, t, ffn, c);
                let k_act: Vec<f32> = k_pre.iter().map(|&v| v.max(0.0).powi(2)).collect();
                let ffn_out = matmul_nt_bf16_cpu(&k_act, &layer.ffn_val, t, c, ffn);
                for idx in 0..(t * c) {
                    x[idx] += ffn_out[idx];
                }
                if o_proj_inputs[rel].len() < max_tokens_per_layer {
                    for &pos in &s.mask_positions {
                        if o_proj_inputs[rel].len() >= max_tokens_per_layer {
                            break;
                        }
                        o_proj_inputs[rel].push(y_out[pos * c..(pos + 1) * c].to_vec());
                        ffn_key_inputs[rel].push(xm_ffn[pos * c..(pos + 1) * c].to_vec());
                        ffn_val_inputs[rel].push(k_act[pos * ffn..(pos + 1) * ffn].to_vec());
                    }
                }
            }
            if lm_head_inputs.len() < max_tokens_per_layer {
                let mut hp = vec![0.0_f32; t * c];
                layernorm_1d_cpu(&x, Some(fn_w), Some(fn_b), &mut hp, t, c, eps)
                    .map_err(|e| e.to_string())?;
                for &pos in &s.mask_positions {
                    if lm_head_inputs.len() >= max_tokens_per_layer {
                        break;
                    }
                    lm_head_inputs.push(hp[pos * c..(pos + 1) * c].to_vec());
                }
            }
        }
    }

    Ok(CapturedAnchorActivations {
        layer_start,
        layer_end,
        o_proj_inputs,
        ffn_key_inputs,
        ffn_val_inputs,
        lm_head_inputs,
    })
}

/// Build an [`AnchorNullspaceBasis`] directly from captured Retention Anchor activations
/// using exact `f64` Gram Jacobi eigendecomposition.
pub fn build_anchor_nullspace_basis(
    captured: &CapturedAnchorActivations,
    max_rank_c: usize,
    max_rank_ffn: usize,
    variance_threshold: f64,
) -> AnchorNullspaceBasis {
    let num_upper = captured.layer_end - captured.layer_start + 1;
    let c = captured
        .lm_head_inputs
        .first()
        .map_or(0, Vec::len);
    let ffn = captured
        .ffn_val_inputs
        .first()
        .and_then(|v| v.first())
        .map_or(0, Vec::len);

    let mut o_proj_bases = Vec::with_capacity(num_upper);
    let mut ffn_key_bases = Vec::with_capacity(num_upper);
    let mut ffn_val_bases = Vec::with_capacity(num_upper);
    for rel in 0..num_upper {
        o_proj_bases.push(compute_orthonormal_basis_f64(
            &captured.o_proj_inputs[rel],
            c,
            max_rank_c,
            variance_threshold,
        ));
        ffn_key_bases.push(compute_orthonormal_basis_f64(
            &captured.ffn_key_inputs[rel],
            c,
            max_rank_c,
            variance_threshold,
        ));
        ffn_val_bases.push(compute_orthonormal_basis_f64(
            &captured.ffn_val_inputs[rel],
            ffn,
            max_rank_ffn,
            variance_threshold,
        ));
    }
    let lm_head_basis = compute_orthonormal_basis_f64(
        &captured.lm_head_inputs,
        c,
        max_rank_c,
        variance_threshold,
    );
    AnchorNullspaceBasis {
        layer_start: captured.layer_start,
        layer_end: captured.layer_end,
        o_proj_bases,
        ffn_key_bases,
        ffn_val_bases,
        lm_head_basis,
        anchor_tokens_captured: captured.lm_head_inputs.len(),
    }
}

// ============================================================================
// Engine A: Deep `L12–L23` Algebraic Weight-Space Programming (`optimizer_updates = 0`)
// ============================================================================

/// Evaluate mean cross-entropy NLL over cached prefix samples using the live model BF16 weights.
pub fn eval_cached_samples_nll(
    model: &ResidentRwkv7G1jModel,
    samples: &[CachedPrefixSample],
    layer_start: usize,
    layer_end: usize,
) -> Result<f64, String> {
    if samples.is_empty() {
        return Ok(0.0);
    }
    let num_upper = layer_end - layer_start + 1;
    let mut total_loss_toks = 0.0_f64;
    let mut total_toks = 0usize;

    if model.gpu_layers_ref().is_some() {
        let max_t = samples.iter().map(|s| s.seq_len).max().unwrap_or(1).max(1);
        let max_m = samples
            .iter()
            .map(|s| s.mask_positions.len())
            .max()
            .unwrap_or(1)
            .max(1);
        let mut ws = GpuDeepWorkspace::new(model, num_upper, max_t, max_m, 1)
            .map_err(|e| e.to_string())?;
        for s in samples {
            let loss = ws
                .forward_backward_sample_gpu(
                    model,
                    s,
                    None,
                    layer_start,
                    layer_end,
                    0.0,
                    1,
                    false,
                    None,
                )
                .map_err(|e| e.to_string())?;
            let m = s.mask_positions.len();
            total_loss_toks += loss * (m as f64);
            total_toks += m;
        }
    } else {
        for s in samples {
            let loss = forward_backward_upper_cpu(
                model,
                s,
                None,
                layer_start,
                layer_end,
                false,
                None,
            )?;
            let m = s.mask_positions.len();
            total_loss_toks += loss * (m as f64);
            total_toks += m;
        }
    }
    Ok(total_loss_toks / (total_toks.max(1) as f64))
}

/// Compile and fold exact `f64` closed-form VJP + Woodbury/ridge nullspace weight deltas across
/// `L12–L23` (`att.output` + `ffn.value`) + `lm_head` with **`optimizer_updates = 0`**.
///
/// Every layer delta strictly satisfies `ΔW_safe,l = ΔW_raw,l · P_null,l` (`||ΔW_safe,l U_l||_F < 1e-12`
/// in `f64`).
pub fn compile_deep_algebraic_weights(
    model: &mut ResidentRwkv7G1jModel,
    forge_cached: &[CachedPrefixSample],
    dev_val_cached: &[CachedPrefixSample],
    anchor_basis: &AnchorNullspaceBasis,
    cfg: &DeepAlgebraicConfig,
) -> Result<DeepAlgebraicReport, String> {
    let layer_start = cfg.layer_start;
    let layer_end = cfg.layer_end;
    let num_upper = layer_end - layer_start + 1;
    let c = model.config.hidden_size;
    let ffn = model.config.intermediate_size;
    let vocab = model.config.vocab_size;

    let base_dev_val_nll = eval_cached_samples_nll(model, dev_val_cached, layer_start, layer_end)?;
    let snap = model.snapshot_upper_weights(layer_start, layer_end)?;

    // Subsample up to `max_vjp_tokens` masked tokens evenly across Forge samples so the dual
    // Woodbury Gram matrix [N_sub, N_sub] solves in exact f64 in milliseconds with 0 gradient steps!
    let max_vjp_tokens = 384usize;
    let total_masked: usize = forge_cached.iter().map(|s| s.mask_positions.len()).sum();
    let stride = (total_masked / max_vjp_tokens.max(1)).max(1);

    // Per-layer collected (a_tilde [dim], target_g [C]) pairs for dual Woodbury solve
    let mut o_acts: Vec<Vec<Vec<f64>>> = vec![Vec::new(); num_upper];
    let mut o_grads: Vec<Vec<Vec<f64>>> = vec![Vec::new(); num_upper];
    let mut ffn_acts: Vec<Vec<Vec<f64>>> = vec![Vec::new(); num_upper];
    let mut ffn_grads: Vec<Vec<Vec<f64>>> = vec![Vec::new(); num_upper];
    let mut lm_acts: Vec<Vec<f64>> = Vec::new();
    let mut lm_dlogits_sparse: Vec<Vec<(u32, f64)>> = Vec::new();
    let mut lm_active_tokens: std::collections::BTreeSet<u32> = std::collections::BTreeSet::new();

    // ONE frozen-W0 analytical VJP pass across Forge samples (ZERO parameter updates!)
    let mut global_tok_cursor = 0usize;
    if model.gpu_layers_ref().is_some() {
        let max_t = forge_cached
            .iter()
            .map(|s| s.seq_len)
            .max()
            .unwrap_or(1)
            .max(1);
        let max_m = forge_cached
            .iter()
            .map(|s| s.mask_positions.len())
            .max()
            .unwrap_or(1)
            .max(1);
        let mut ws = GpuDeepWorkspace::new(model, num_upper, max_t, max_m, 1)
            .map_err(|e| e.to_string())?;
        for s in forge_cached {
            let sample_start_cursor = global_tok_cursor;
            let mask_positions = &s.mask_positions;
            let m = mask_positions.len();
            let mut on_layer = |rel: usize, y_out: &[f32], dx_mid: &[f32], k_act: &[f32], dx_out: &[f32]| {
                for (mi, &pos) in mask_positions.iter().enumerate() {
                    if !(sample_start_cursor + mi).is_multiple_of(stride) {
                        continue;
                    }
                    if o_acts[rel].len() >= max_vjp_tokens {
                        break;
                    }
                    if cfg.edit_o_proj {
                        let a_raw: Vec<f64> =
                            y_out[pos * c..(pos + 1) * c].iter().map(|&v| v as f64).collect();
                        let a_null = anchor_basis.o_proj_bases[rel].project_nullspace(&a_raw);
                        // Negative gradient = steepest descent direction for residual stream!
                        let g_raw: Vec<f64> = dx_mid[pos * c..(pos + 1) * c]
                            .iter()
                            .map(|&v| -(v as f64) * (m as f64))
                            .collect();
                        o_acts[rel].push(a_null);
                        o_grads[rel].push(g_raw);
                    }
                    if cfg.edit_ffn_val {
                        let a_raw: Vec<f64> = k_act[pos * ffn..(pos + 1) * ffn]
                            .iter()
                            .map(|&v| v as f64)
                            .collect();
                        let a_null = anchor_basis.ffn_val_bases[rel].project_nullspace(&a_raw);
                        let g_raw: Vec<f64> = dx_out[pos * c..(pos + 1) * c]
                            .iter()
                            .map(|&v| -(v as f64) * (m as f64))
                            .collect();
                        ffn_acts[rel].push(a_null);
                        ffn_grads[rel].push(g_raw);
                    }
                }
            };
            let mut on_lm = |h_masked: &[f32], dlogits: &[f32], targets: &[u32]| {
                if !cfg.edit_lm_head {
                    return;
                }
                for mi in 0..m {
                    if !(sample_start_cursor + mi).is_multiple_of(stride) {
                        continue;
                    }
                    if lm_acts.len() >= max_vjp_tokens {
                        break;
                    }
                    let h_raw: Vec<f64> = h_masked[mi * c..(mi + 1) * c]
                        .iter()
                        .map(|&v| v as f64)
                        .collect();
                    let h_null = anchor_basis.lm_head_basis.project_nullspace(&h_raw);
                    let row = &dlogits[mi * vocab..(mi + 1) * vocab];
                    let tgt = targets[mi];
                    // Keep target + top-7 competing tokens (negative dlogits = (1_{v==y} - p_v))
                    let mut top: Vec<(u32, f64)> = Vec::with_capacity(8);
                    top.push((tgt, -(row[tgt as usize] as f64) * (m as f64)));
                    lm_active_tokens.insert(tgt);
                    // Find top-5 largest positive dlogit entries (highest wrong probabilities)
                    let mut best_wrong: [(u32, f32); 5] = [(0, -1.0); 5];
                    for (v, &dl) in row.iter().enumerate() {
                        if v as u32 == tgt {
                            continue;
                        }
                        if dl > best_wrong[4].1 {
                            best_wrong[4] = (v as u32, dl);
                            let mut k = 4;
                            while k > 0 && best_wrong[k].1 > best_wrong[k - 1].1 {
                                best_wrong.swap(k, k - 1);
                                k -= 1;
                            }
                        }
                    }
                    for &(tok, dl) in &best_wrong {
                        if dl > 1e-5 {
                            top.push((tok, -(dl as f64) * (m as f64)));
                            lm_active_tokens.insert(tok);
                        }
                    }
                    lm_acts.push(h_null);
                    lm_dlogits_sparse.push(top);
                }
            };
            ws.forward_backward_sample_gpu(
                model,
                s,
                None,
                layer_start,
                layer_end,
                0.0,
                1,
                true,
                Some(VjpLayerSink {
                    on_layer: &mut on_layer,
                    on_lm_head: &mut on_lm,
                }),
            )
            .map_err(|e| e.to_string())?;
            global_tok_cursor += m;
        }
    } else {
        for s in forge_cached {
            let sample_start_cursor = global_tok_cursor;
            let mask_positions = &s.mask_positions;
            let m = mask_positions.len();
            let mut on_layer = |rel: usize, y_out: &[f32], dx_mid: &[f32], k_act: &[f32], dx_out: &[f32]| {
                for (mi, &pos) in mask_positions.iter().enumerate() {
                    if !(sample_start_cursor + mi).is_multiple_of(stride) {
                        continue;
                    }
                    if o_acts[rel].len() >= max_vjp_tokens {
                        break;
                    }
                    if cfg.edit_o_proj {
                        let a_raw: Vec<f64> =
                            y_out[pos * c..(pos + 1) * c].iter().map(|&v| v as f64).collect();
                        let a_null = anchor_basis.o_proj_bases[rel].project_nullspace(&a_raw);
                        let g_raw: Vec<f64> = dx_mid[pos * c..(pos + 1) * c]
                            .iter()
                            .map(|&v| -(v as f64) * (m as f64))
                            .collect();
                        o_acts[rel].push(a_null);
                        o_grads[rel].push(g_raw);
                    }
                    if cfg.edit_ffn_val {
                        let a_raw: Vec<f64> = k_act[pos * ffn..(pos + 1) * ffn]
                            .iter()
                            .map(|&v| v as f64)
                            .collect();
                        let a_null = anchor_basis.ffn_val_bases[rel].project_nullspace(&a_raw);
                        let g_raw: Vec<f64> = dx_out[pos * c..(pos + 1) * c]
                            .iter()
                            .map(|&v| -(v as f64) * (m as f64))
                            .collect();
                        ffn_acts[rel].push(a_null);
                        ffn_grads[rel].push(g_raw);
                    }
                }
            };
            let mut on_lm = |h_masked: &[f32], dlogits: &[f32], targets: &[u32]| {
                if !cfg.edit_lm_head {
                    return;
                }
                for mi in 0..m {
                    if !(sample_start_cursor + mi).is_multiple_of(stride) {
                        continue;
                    }
                    if lm_acts.len() >= max_vjp_tokens {
                        break;
                    }
                    let h_raw: Vec<f64> = h_masked[mi * c..(mi + 1) * c]
                        .iter()
                        .map(|&v| v as f64)
                        .collect();
                    let h_null = anchor_basis.lm_head_basis.project_nullspace(&h_raw);
                    let row = &dlogits[mi * vocab..(mi + 1) * vocab];
                    let tgt = targets[mi];
                    let mut top: Vec<(u32, f64)> = Vec::new();
                    top.push((tgt, -(row[tgt as usize] as f64) * (m as f64)));
                    lm_active_tokens.insert(tgt);
                    for (v, &dl) in row.iter().enumerate() {
                        if v as u32 != tgt && dl > 1e-4 {
                            top.push((v as u32, -(dl as f64) * (m as f64)));
                            lm_active_tokens.insert(v as u32);
                        }
                    }
                    lm_acts.push(h_null);
                    lm_dlogits_sparse.push(top);
                }
            };
            forward_backward_upper_cpu(
                model,
                s,
                None,
                layer_start,
                layer_end,
                true,
                Some(VjpLayerSink {
                    on_layer: &mut on_layer,
                    on_lm_head: &mut on_lm,
                }),
            )?;
            global_tok_cursor += m;
        }
    }

    // Exact f64 Woodbury dual solver: ΔW = G^T (A A^T + λ I)^{-1} A, then ΔW_safe = ΔW · P_null
    let solve_dual_ridge_f64 = |acts: &[Vec<f64>],
                                grads: &[Vec<f64>],
                                out_d: usize,
                                in_d: usize,
                                basis: &SubspaceBasisF64,
                                lam_scale: f64|
     -> Result<(Vec<f64>, f64), String> {
        let n = acts.len();
        if n == 0 {
            return Ok((vec![0.0_f64; out_d * in_d], 0.0));
        }
        let mut gram = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in i..n {
                let mut dot = 0.0_f64;
                for d in 0..in_d {
                    dot += acts[i][d] * acts[j][d];
                }
                gram[i * n + j] = dot;
                gram[j * n + i] = dot;
            }
        }
        let mean_diag = (0..n).map(|i| gram[i * n + i]).sum::<f64>() / (n as f64);
        let lam = mean_diag.max(1e-6) * lam_scale.max(1e-4);
        for i in 0..n {
            gram[i * n + i] += lam;
        }
        // rhs_rows[o][i] = grads[i][o]
        let mut rhs_rows = vec![vec![0.0_f64; n]; out_d];
        for i in 0..n {
            for o in 0..out_d {
                rhs_rows[o][i] = grads[i][o];
            }
        }
        let coeffs = cholesky_solve_rows_f64(&gram, n, &rhs_rows)?;
        let mut dw = vec![0.0_f64; out_d * in_d];
        for o in 0..out_d {
            let dst = &mut dw[o * in_d..(o + 1) * in_d];
            for i in 0..n {
                let c_oi = coeffs[o][i];
                if c_oi.abs() < 1e-15 {
                    continue;
                }
                let ai = &acts[i];
                for d in 0..in_d {
                    dst[d] += c_oi * ai[d];
                }
            }
        }
        // Explicit right-hand nullspace projection: ΔW_safe = ΔW · P_null
        basis.project_matrix_rows_inplace(&mut dw, out_d);
        let leak = basis.relative_leakage(&dw, out_d);
        Ok((dw, leak))
    };

    let mut max_leak = 0.0_f64;
    let mut unit_o_deltas: Vec<Vec<f64>> = Vec::with_capacity(num_upper);
    let mut unit_ffn_deltas: Vec<Vec<f64>> = Vec::with_capacity(num_upper);
    for rel in 0..num_upper {
        let (mut dw_o, leak_o) = if cfg.edit_o_proj {
            solve_dual_ridge_f64(
                &o_acts[rel],
                &o_grads[rel],
                c,
                c,
                &anchor_basis.o_proj_bases[rel],
                cfg.ridge_lambda_scale,
            )?
        } else {
            (vec![0.0_f64; c * c], 0.0)
        };
        max_leak = max_leak.max(leak_o);
        // Normalize per-layer delta relative to base weight Frobenius norm so layers contribute coherently
        let base_o = &snap.layers[rel].o_proj;
        let base_o_frob = base_o
            .iter()
            .map(|&u| (bf16_to_f32_scalar(u) as f64).powi(2))
            .sum::<f64>()
            .sqrt()
            .max(1e-6);
        let dw_o_frob = dw_o.iter().map(|&v| v * v).sum::<f64>().sqrt();
        if dw_o_frob > 1e-12 {
            let cap = base_o_frob * cfg.max_delta_norm_ratio;
            if dw_o_frob > cap {
                let s = cap / dw_o_frob;
                for v in &mut dw_o {
                    *v *= s;
                }
            }
        }
        unit_o_deltas.push(dw_o);

        let (mut dw_f, leak_f) = if cfg.edit_ffn_val {
            solve_dual_ridge_f64(
                &ffn_acts[rel],
                &ffn_grads[rel],
                c,
                ffn,
                &anchor_basis.ffn_val_bases[rel],
                cfg.ridge_lambda_scale,
            )?
        } else {
            (vec![0.0_f64; c * ffn], 0.0)
        };
        max_leak = max_leak.max(leak_f);
        let base_f = &snap.layers[rel].ffn_val;
        let base_f_frob = base_f
            .iter()
            .map(|&u| (bf16_to_f32_scalar(u) as f64).powi(2))
            .sum::<f64>()
            .sqrt()
            .max(1e-6);
        let dw_f_frob = dw_f.iter().map(|&v| v * v).sum::<f64>().sqrt();
        if dw_f_frob > 1e-12 {
            let cap = base_f_frob * cfg.max_delta_norm_ratio;
            if dw_f_frob > cap {
                let s = cap / dw_f_frob;
                for v in &mut dw_f {
                    *v *= s;
                }
            }
        }
        unit_ffn_deltas.push(dw_f);
    }

    // Solve sparse-row lm_head Woodbury delta in f64 (projected into lm_head_basis nullspace)
    let active_toks: Vec<u32> = lm_active_tokens.into_iter().collect();
    let tok_to_idx: HashMap<u32, usize> = active_toks
        .iter()
        .enumerate()
        .map(|(i, &t)| (t, i))
        .collect();
    let mut unit_lm_rows: Vec<(u32, Vec<f64>)> = Vec::new();
    if cfg.edit_lm_head && !lm_acts.is_empty() && !active_toks.is_empty() {
        let n = lm_acts.len();
        let mut gram = vec![0.0_f64; n * n];
        for i in 0..n {
            for j in i..n {
                let mut dot = 0.0_f64;
                for d in 0..c {
                    dot += lm_acts[i][d] * lm_acts[j][d];
                }
                gram[i * n + j] = dot;
                gram[j * n + i] = dot;
            }
        }
        let mean_diag = (0..n).map(|i| gram[i * n + i]).sum::<f64>() / (n as f64);
        let lam = mean_diag.max(1e-6) * (cfg.ridge_lambda_scale * 2.0).max(0.5);
        for i in 0..n {
            gram[i * n + i] += lam;
        }
        let mut rhs_rows = vec![vec![0.0_f64; n]; active_toks.len()];
        for (i, entries) in lm_dlogits_sparse.iter().enumerate() {
            for &(tok, val) in entries {
                if let Some(&idx) = tok_to_idx.get(&tok) {
                    rhs_rows[idx][i] += val;
                }
            }
        }
        let coeffs = cholesky_solve_rows_f64(&gram, n, &rhs_rows)?;
        let mut all_lm_mat = vec![0.0_f64; active_toks.len() * c];
        for (idx, &tok) in active_toks.iter().enumerate() {
            let mut row = vec![0.0_f64; c];
            for i in 0..n {
                let ci = coeffs[idx][i];
                if ci.abs() < 1e-15 {
                    continue;
                }
                for d in 0..c {
                    row[d] += ci * lm_acts[i][d];
                }
            }
            let row_orth = anchor_basis.lm_head_basis.project_nullspace(&row);
            all_lm_mat[idx * c..(idx + 1) * c].copy_from_slice(&row_orth);
            unit_lm_rows.push((tok, row_orth));
        }
        let leak_lm = anchor_basis
            .lm_head_basis
            .relative_leakage(&all_lm_mat, active_toks.len());
        max_leak = max_leak.max(leak_lm);
    }

    // Helper to fold a single global scalar `scale` into GPU/CPU BF16 weights from base snapshot.
    let apply_scale = |model: &mut ResidentRwkv7G1jModel,
                       scale: f64|
     -> Result<(Vec<f64>, Vec<f64>, f64, f64), String> {
        model.restore_upper_weights(&snap)?;
        let mut o_frobs = vec![0.0_f64; num_upper];
        let mut f_frobs = vec![0.0_f64; num_upper];
        let mut tot_sq = 0.0_f64;

        for rel in 0..num_upper {
            let l = layer_start + rel;
            if cfg.edit_o_proj {
                let base = &snap.layers[rel].o_proj;
                let dw = &unit_o_deltas[rel];
                let mut merged = Vec::with_capacity(base.len());
                let mut dsq = 0.0_f64;
                for i in 0..base.len() {
                    let old_v = bf16_to_f32_scalar(base[i]);
                    let new_u = f32_to_bf16_rne(old_v + (scale * dw[i]) as f32);
                    let diff = (bf16_to_f32_scalar(new_u) - old_v) as f64;
                    dsq += diff * diff;
                    merged.push(new_u);
                }
                model.write_layer_bf16(l, "o_proj", &merged)?;
                o_frobs[rel] = dsq.sqrt();
                tot_sq += dsq;
            }
            if cfg.edit_ffn_val {
                let base = &snap.layers[rel].ffn_val;
                let dw = &unit_ffn_deltas[rel];
                let mut merged = Vec::with_capacity(base.len());
                let mut dsq = 0.0_f64;
                for i in 0..base.len() {
                    let old_v = bf16_to_f32_scalar(base[i]);
                    let new_u = f32_to_bf16_rne(old_v + (scale * dw[i]) as f32);
                    let diff = (bf16_to_f32_scalar(new_u) - old_v) as f64;
                    dsq += diff * diff;
                    merged.push(new_u);
                }
                model.write_layer_bf16(l, "ffn_val", &merged)?;
                f_frobs[rel] = dsq.sqrt();
                tot_sq += dsq;
            }
        }
        let mut lm_frob = 0.0_f64;
        if cfg.edit_lm_head && !unit_lm_rows.is_empty() && scale != 0.0 {
            let scaled_rows: Vec<(u32, Vec<f32>)> = unit_lm_rows
                .iter()
                .map(|(tok, row)| (*tok, row.iter().map(|&v| (scale * v) as f32).collect()))
                .collect();
            lm_frob = model.apply_lm_head_rows_delta_bf16(&scaled_rows)?;
            tot_sq += lm_frob * lm_frob;
        }
        Ok((o_frobs, f_frobs, lm_frob, tot_sq.sqrt()))
    };

    // Select global scale strictly on DEV-VAL NLL (closed-form line check, optimizer_updates = 0)
    let mut best_scale = 0.0_f64;
    let mut best_val_nll = base_dev_val_nll;
    for &sc in &cfg.scale_candidates {
        let _ = apply_scale(model, sc)?;
        let val_nll = eval_cached_samples_nll(model, dev_val_cached, layer_start, layer_end)?;
        if val_nll.is_finite() && val_nll < best_val_nll - 1e-6 {
            best_val_nll = val_nll;
            best_scale = sc;
        }
    }
    let (per_layer_o_proj_frob, per_layer_ffn_val_frob, lm_head_frob, total_bf16_delta_frob) =
        apply_scale(model, best_scale)?;

    Ok(DeepAlgebraicReport {
        optimizer_updates: 0,
        layer_start,
        layer_end,
        forge_tokens_used: o_acts.first().map_or(0, Vec::len).max(lm_acts.len()),
        anchor_tokens_used: anchor_basis.anchor_tokens_captured,
        selected_scale: best_scale,
        base_dev_val_nll,
        compiled_dev_val_nll: best_val_nll,
        max_f64_nullspace_leakage: max_leak,
        total_bf16_delta_frob,
        per_layer_o_proj_frob,
        per_layer_ffn_val_frob,
        lm_head_frob,
    })
}

// ============================================================================
// Engine B: Pure-Rust + CUDA Deep `L12–L23` LoRA Trainer (`optimizer_updates > 0`)
// ============================================================================

/// Compute exact loss & accumulate gradients into `adapters` for a single [`CachedPrefixSample`]
/// on GPU (if CUDA active) or CPU reference.
pub fn lora_forward_backward_sample(
    model: &ResidentRwkv7G1jModel,
    sample: &CachedPrefixSample,
    adapters: &mut DeepLoraAdapters,
    compute_backward: bool,
) -> Result<f64, String> {
    if model.gpu_layers_ref().is_some() {
        let num_upper = adapters.layer_end - adapters.layer_start + 1;
        let mut ws = GpuDeepWorkspace::new(
            model,
            num_upper,
            sample.seq_len.max(1),
            sample.mask_positions.len().max(1),
            adapters.rank,
        )
        .map_err(|e| e.to_string())?;
        let ctx = &ws.ctx;
        let mut gpu_lora = upload_lora_to_gpu(ctx, adapters).map_err(|e| e.to_string())?;
        let loss = ws
            .forward_backward_sample_gpu(
                model,
                sample,
                Some(&mut gpu_lora),
                adapters.layer_start,
                adapters.layer_end,
                adapters.scaling(),
                adapters.rank,
                compute_backward,
                None,
            )
            .map_err(|e| e.to_string())?;
        if compute_backward {
            download_lora_grads_from_gpu(&gpu_lora, adapters).map_err(|e| e.to_string())?;
        }
        Ok(loss)
    } else {
        let (ls, le) = (adapters.layer_start, adapters.layer_end);
        forward_backward_upper_cpu(
            model,
            sample,
            Some(adapters),
            ls,
            le,
            compute_backward,
            None,
        )
    }
}

fn upload_lora_to_gpu(
    ctx: &Arc<CudaContext>,
    adapters: &DeepLoraAdapters,
) -> Result<Vec<GpuLayerLoraBufs>, CudaError> {
    let mut out = Vec::with_capacity(adapters.layers.len());
    for l in &adapters.layers {
        let mk = |p: &LoraPair| -> Result<GpuLoraPairBufs, CudaError> {
            Ok(GpuLoraPairBufs {
                d_a: CudaBuf::from_slice(ctx, &p.a)?,
                d_b: CudaBuf::from_slice(ctx, &p.b)?,
                d_grad_a: CudaBuf::from_slice(ctx, &p.grad_a)?,
                d_grad_b: CudaBuf::from_slice(ctx, &p.grad_b)?,
            })
        };
        out.push(GpuLayerLoraBufs {
            o_proj: mk(&l.o_proj)?,
            ffn_key: mk(&l.ffn_key)?,
            ffn_val: mk(&l.ffn_val)?,
        });
    }
    Ok(out)
}

fn sync_lora_weights_to_gpu(
    adapters: &DeepLoraAdapters,
    gpu_lora: &mut [GpuLayerLoraBufs],
) -> Result<(), CudaError> {
    for (l, g) in adapters.layers.iter().zip(gpu_lora.iter_mut()) {
        g.o_proj.d_a.copy_from_host(&l.o_proj.a)?;
        g.o_proj.d_b.copy_from_host(&l.o_proj.b)?;
        g.ffn_key.d_a.copy_from_host(&l.ffn_key.a)?;
        g.ffn_key.d_b.copy_from_host(&l.ffn_key.b)?;
        g.ffn_val.d_a.copy_from_host(&l.ffn_val.a)?;
        g.ffn_val.d_b.copy_from_host(&l.ffn_val.b)?;
    }
    Ok(())
}

fn zero_gpu_lora_grads(
    ws: &GpuDeepWorkspace,
    gpu_lora: &mut [GpuLayerLoraBufs],
) -> Result<(), CudaError> {
    let zero_buf = |buf: &mut CudaBuf<f32>| -> Result<(), CudaError> {
        let n = buf.len();
        let grid = (n as u32).div_ceil(256).max(1);
        let mut p = buf.as_dptr();
        let mut ni = n as i32;
        let mut args: [*mut c_void; 2] = [
            &mut p as *mut _ as *mut c_void,
            &mut ni as *mut _ as *mut c_void,
        ];
        unsafe { ws.kmod.launch_async("dw_zero_f32", (grid, 1, 1), (256, 1, 1), &mut args) }
    };
    for g in gpu_lora.iter_mut() {
        zero_buf(&mut g.o_proj.d_grad_a)?;
        zero_buf(&mut g.o_proj.d_grad_b)?;
        zero_buf(&mut g.ffn_key.d_grad_a)?;
        zero_buf(&mut g.ffn_key.d_grad_b)?;
        zero_buf(&mut g.ffn_val.d_grad_a)?;
        zero_buf(&mut g.ffn_val.d_grad_b)?;
    }
    Ok(())
}

fn download_lora_grads_from_gpu(
    gpu_lora: &[GpuLayerLoraBufs],
    adapters: &mut DeepLoraAdapters,
) -> Result<(), CudaError> {
    for (g, l) in gpu_lora.iter().zip(adapters.layers.iter_mut()) {
        g.o_proj.d_grad_a.copy_to_host(&mut l.o_proj.grad_a)?;
        g.o_proj.d_grad_b.copy_to_host(&mut l.o_proj.grad_b)?;
        g.ffn_key.d_grad_a.copy_to_host(&mut l.ffn_key.grad_a)?;
        g.ffn_key.d_grad_b.copy_to_host(&mut l.ffn_key.grad_b)?;
        g.ffn_val.d_grad_a.copy_to_host(&mut l.ffn_val.grad_a)?;
        g.ffn_val.d_grad_b.copy_to_host(&mut l.ffn_val.grad_b)?;
    }
    Ok(())
}

/// Train deep `L12–L23` rank-`r` LoRA adapters natively in Pure Rust + CUDA using AdamW + cosine
/// LR decay + gradient clipping. Keeps the base model weights untouched and returns trained
/// [`DeepLoraAdapters`] ready for either unprojected or nullspace-projected BF16 merge.
pub fn train_deep_lora_rust_cuda(
    model: &ResidentRwkv7G1jModel,
    train_cached: &[CachedPrefixSample],
    dev_val_cached: &[CachedPrefixSample],
    cfg: &DeepLoraConfig,
) -> Result<(DeepLoraAdapters, DeepLoraTrainReport), String> {
    if train_cached.is_empty() {
        return Err("train_deep_lora_rust_cuda: empty train_cached".to_string());
    }
    let num_upper = cfg.layer_end - cfg.layer_start + 1;
    let mut adapters = DeepLoraAdapters::new(
        cfg.layer_start,
        cfg.layer_end,
        model.config.hidden_size,
        model.config.intermediate_size,
        cfg.rank,
        cfg.alpha,
        cfg.seed,
    );

    let max_t = train_cached
        .iter()
        .chain(dev_val_cached.iter())
        .map(|s| s.seq_len)
        .max()
        .unwrap_or(1)
        .max(1);
    let max_m = train_cached
        .iter()
        .chain(dev_val_cached.iter())
        .map(|s| s.mask_positions.len())
        .max()
        .unwrap_or(1)
        .max(1);

    let use_gpu = model.gpu_layers_ref().is_some();
    let mut ws_opt = if use_gpu {
        Some(
            GpuDeepWorkspace::new(model, num_upper, max_t, max_m, cfg.rank)
                .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };
    let mut gpu_lora_opt = if let Some(ws) = &ws_opt {
        Some(upload_lora_to_gpu(&ws.ctx, &adapters).map_err(|e| e.to_string())?)
    } else {
        None
    };

    let eval_with_adapters = |ws_opt: &mut Option<GpuDeepWorkspace>,
                              gpu_lora_opt: &mut Option<Vec<GpuLayerLoraBufs>>,
                              adapters: &mut DeepLoraAdapters,
                              samples: &[CachedPrefixSample]|
     -> Result<f64, String> {
        if samples.is_empty() {
            return Ok(0.0);
        }
        let mut loss_sum = 0.0_f64;
        let mut tok_sum = 0usize;
        if let (Some(ws), Some(gl)) = (ws_opt.as_mut(), gpu_lora_opt.as_mut()) {
            sync_lora_weights_to_gpu(adapters, gl).map_err(|e| e.to_string())?;
            for s in samples {
                let l = ws
                    .forward_backward_sample_gpu(
                        model,
                        s,
                        Some(gl),
                        adapters.layer_start,
                        adapters.layer_end,
                        adapters.scaling(),
                        adapters.rank,
                        false,
                        None,
                    )
                    .map_err(|e| e.to_string())?;
                loss_sum += l * (s.mask_positions.len() as f64);
                tok_sum += s.mask_positions.len();
            }
        } else {
            let (ls, le) = (adapters.layer_start, adapters.layer_end);
            for s in samples {
                let l = forward_backward_upper_cpu(
                    model,
                    s,
                    Some(adapters),
                    ls,
                    le,
                    false,
                    None,
                )?;
                loss_sum += l * (s.mask_positions.len() as f64);
                tok_sum += s.mask_positions.len();
            }
        }
        Ok(loss_sum / (tok_sum.max(1) as f64))
    };

    let initial_dev_val_nll =
        eval_with_adapters(&mut ws_opt, &mut gpu_lora_opt, &mut adapters, dev_val_cached)?;

    // Deterministic permutation of train indices
    let mut order: Vec<usize> = (0..train_cached.len()).collect();
    let mut rng = cfg.seed ^ 0xa076_1d64_78bd_642f;
    for i in (1..order.len()).rev() {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        let j = (rng as usize) % (i + 1);
        order.swap(i, j);
    }

    let accum = cfg.grad_accum_steps.max(1);
    let mut cursor = 0usize;
    let mut step_losses = Vec::with_capacity(cfg.max_steps);
    let mut step_grad_norms = Vec::with_capacity(cfg.max_steps);
    let mut best_val_nll = initial_dev_val_nll;
    let mut best_adapters = adapters.clone();

    for step in 1..=cfg.max_steps {
        adapters.zero_grad();
        if let (Some(ws), Some(gl)) = (ws_opt.as_ref(), gpu_lora_opt.as_mut()) {
            sync_lora_weights_to_gpu(&adapters, gl).map_err(|e| e.to_string())?;
            zero_gpu_lora_grads(ws, gl).map_err(|e| e.to_string())?;
        }

        let mut accum_loss = 0.0_f64;
        for _ in 0..accum {
            let idx = order[cursor % order.len()];
            cursor += 1;
            let sample = &train_cached[idx];
            let loss = if let (Some(ws), Some(gl)) = (ws_opt.as_mut(), gpu_lora_opt.as_mut()) {
                ws.forward_backward_sample_gpu(
                    model,
                    sample,
                    Some(gl),
                    adapters.layer_start,
                    adapters.layer_end,
                    adapters.scaling(),
                    adapters.rank,
                    true,
                    None,
                )
                .map_err(|e| e.to_string())?
            } else {
                let (ls, le) = (adapters.layer_start, adapters.layer_end);
                forward_backward_upper_cpu(
                    model,
                    sample,
                    Some(&mut adapters),
                    ls,
                    le,
                    true,
                    None,
                )?
            };
            accum_loss += loss;
        }
        if let Some(gl) = gpu_lora_opt.as_ref() {
            download_lora_grads_from_gpu(gl, &mut adapters).map_err(|e| e.to_string())?;
        }

        // Average accumulated gradients across micro-batches
        let inv_accum = 1.0_f32 / (accum as f32);
        for l in &mut adapters.layers {
            l.o_proj.scale_grad(inv_accum);
            l.ffn_key.scale_grad(inv_accum);
            l.ffn_val.scale_grad(inv_accum);
        }

        let gnorm = adapters.clip_grad_norm(cfg.grad_clip_norm);
        // Cosine LR decay with 4-step linear warmup
        let warmup = 4usize.min(cfg.max_steps.max(1));
        let lr = if step <= warmup {
            cfg.lr * (step as f32 / warmup as f32)
        } else {
            let progress = ((step - warmup) as f32) / ((cfg.max_steps - warmup).max(1) as f32);
            let cos_val = 0.5 * (1.0 + (std::f32::consts::PI * progress).cos());
            cfg.min_lr + (cfg.lr - cfg.min_lr) * cos_val
        };
        adapters.adamw_step(step, cfg, lr);

        let mean_step_loss = accum_loss / (accum as f64);
        step_losses.push(mean_step_loss);
        step_grad_norms.push(gnorm);

        // Periodic DEV-VAL checkpointing (strictly DEV-VAL, zero H1 peeking)
        if !dev_val_cached.is_empty() && (step.is_multiple_of(8) || step == cfg.max_steps) {
            let v_nll =
                eval_with_adapters(&mut ws_opt, &mut gpu_lora_opt, &mut adapters, dev_val_cached)?;
            if v_nll.is_finite() && v_nll < best_val_nll {
                best_val_nll = v_nll;
                best_adapters = adapters.clone();
            }
        }
    }

    if dev_val_cached.is_empty() {
        best_adapters = adapters.clone();
    }
    let final_dev_val_nll =
        eval_with_adapters(&mut ws_opt, &mut gpu_lora_opt, &mut best_adapters, dev_val_cached)?;
    let initial_train_nll = step_losses.first().copied().unwrap_or(0.0);
    let final_train_nll = step_losses.last().copied().unwrap_or(0.0);
    let report = DeepLoraTrainReport {
        optimizer_updates: cfg.max_steps,
        layer_start: cfg.layer_start,
        layer_end: cfg.layer_end,
        rank: cfg.rank,
        trainable_params: best_adapters.total_trainable_params(),
        initial_train_nll,
        final_train_nll,
        initial_dev_val_nll,
        final_dev_val_nll,
        step_losses,
        step_grad_norms,
    };
    Ok((best_adapters, report))
}

/// Merge trained [`DeepLoraAdapters`] into `model`'s BF16 weights (`L_start..=L_end`), either:
/// - **Unprojected** (`anchor_basis = None`): `W_merged = W_0 + (scale * alpha/r) * B @ A`
/// - **Nullspace-projected** (`anchor_basis = Some(basis)`): `W_merged = W_0 + (scale * alpha/r) * B @ (A · P_null(H_anchor))`
///
/// Exact `0.0` birth drift is guaranteed whenever `merge_scale == 0.0` or `B == 0`.
pub fn merge_deep_lora_into_model(
    model: &mut ResidentRwkv7G1jModel,
    adapters: &DeepLoraAdapters,
    anchor_basis: Option<&AnchorNullspaceBasis>,
    merge_scale: f32,
) -> Result<DeepLoraMergeReport, String> {
    let eff_scale = (adapters.scaling() * merge_scale) as f64;
    let mut tot_delta_sq = 0.0_f64;
    let mut max_leak = 0.0_f64;

    let fold_one = |base_bf16: &[u16],
                    pair: &LoraPair,
                    basis_opt: Option<&SubspaceBasisF64>,
                    eff_scale: f64|
     -> (Vec<u16>, f64, f64) {
        let out_d = pair.out_dim;
        let in_d = pair.in_dim;
        let r = pair.rank;
        if eff_scale == 0.0 || pair.b.iter().all(|&v| v == 0.0) {
            return (base_bf16.to_vec(), 0.0, 0.0);
        }
        // Build A_eff [r, in_d] in exact f64 and optionally project rows into anchor nullspace:
        // (B @ A) @ P_null = B @ (A @ P_null) = B @ A_null!
        let mut a_f64: Vec<f64> = pair.a.iter().map(|&v| v as f64).collect();
        let leak = if let Some(basis) = basis_opt {
            basis.project_matrix_rows_inplace(&mut a_f64, r);
            // Verify exact f64 leakage of A_null (and hence B @ A_null)
            basis.relative_leakage(&a_f64, r)
        } else {
            0.0
        };
        let mut merged = Vec::with_capacity(base_bf16.len());
        let mut dsq = 0.0_f64;
        for o in 0..out_d {
            let b_row = &pair.b[o * r..(o + 1) * r];
            let base_row = &base_bf16[o * in_d..(o + 1) * in_d];
            for i in 0..in_d {
                let mut dot = 0.0_f64;
                for k in 0..r {
                    dot += (b_row[k] as f64) * a_f64[k * in_d + i];
                }
                let old_v = bf16_to_f32_scalar(base_row[i]);
                let new_u = f32_to_bf16_rne(old_v + (eff_scale * dot) as f32);
                let diff = (bf16_to_f32_scalar(new_u) - old_v) as f64;
                dsq += diff * diff;
                merged.push(new_u);
            }
        }
        (merged, dsq, leak)
    };

    for (rel, layer_ad) in adapters.layers.iter().enumerate() {
        let l = layer_ad.layer;

        let base_o = model.read_layer_bf16(l, "o_proj")?;
        let (m_o, dsq_o, leak_o) = fold_one(
            &base_o,
            &layer_ad.o_proj,
            anchor_basis.map(|b| &b.o_proj_bases[rel]),
            eff_scale,
        );
        model.write_layer_bf16(l, "o_proj", &m_o)?;
        tot_delta_sq += dsq_o;
        max_leak = max_leak.max(leak_o);

        let base_k = model.read_layer_bf16(l, "ffn_key")?;
        let (m_k, dsq_k, leak_k) = fold_one(
            &base_k,
            &layer_ad.ffn_key,
            anchor_basis.map(|b| &b.ffn_key_bases[rel]),
            eff_scale,
        );
        model.write_layer_bf16(l, "ffn_key", &m_k)?;
        tot_delta_sq += dsq_k;
        max_leak = max_leak.max(leak_k);

        let base_v = model.read_layer_bf16(l, "ffn_val")?;
        let (m_v, dsq_v, leak_v) = fold_one(
            &base_v,
            &layer_ad.ffn_val,
            anchor_basis.map(|b| &b.ffn_val_bases[rel]),
            eff_scale,
        );
        model.write_layer_bf16(l, "ffn_val", &m_v)?;
        tot_delta_sq += dsq_v;
        max_leak = max_leak.max(leak_v);
    }

    Ok(DeepLoraMergeReport {
        nullspace_projected: anchor_basis.is_some(),
        merge_scale,
        total_bf16_delta_frob: tot_delta_sq.sqrt(),
        max_f64_nullspace_leakage: max_leak,
        layers_merged: adapters.layers.len(),
    })
}

// ============================================================================
// Mandatory Unit-Test Gate: Finite-Difference Gradient Check (< 1e-3) & Nullspace
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::g1j_gpu::Rwkv7G1jConfig;
    use crate::{BackendMode, SwarmGpuEngine, is_cuda_available, max_abs_diff};

    fn mini_config() -> Rwkv7G1jConfig {
        Rwkv7G1jConfig {
            vocab_size: 24,
            hidden_size: 16,
            num_hidden_layers: 4,
            head_dim: 8,
            num_heads: 2,
            intermediate_size: 32,
            decay_low_rank_dim: 4,
            a_low_rank_dim: 4,
            v_low_rank_dim: 4,
            gate_low_rank_dim: 8,
            norm_eps: 1e-5,
        }
    }

    fn init_nonzero_lora_for_gradcheck(adapters: &mut DeepLoraAdapters, seed: u64) {
        let mut s = seed ^ 0x517c_c1b7_2722_0a95;
        let mut next = || -> f32 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * 0.35
        };
        for l in &mut adapters.layers {
            for p in [&mut l.o_proj, &mut l.ffn_key, &mut l.ffn_val] {
                for v in &mut p.a {
                    *v = next();
                }
                for v in &mut p.b {
                    *v = next();
                }
            }
        }
    }

    fn verify_finite_diff_on_engine(mode: BackendMode) -> f64 {
        let engine = SwarmGpuEngine::new(mode).expect("init engine");
        let cfg = mini_config();
        let mut model =
            ResidentRwkv7G1jModel::build_synthetic_mini_rwkv7(&engine, cfg.clone(), 42)
                .expect("build synthetic mini-RWKV7");

        // Train upper layers L1..=L3 with L0 frozen (exact mirror of L12..=L23 with L0..L11 frozen)
        let layer_start = 1;
        let layer_end = 3;
        let sample = TrainingSample {
            tokens: vec![1, 5, 9, 13, 17, 3, 21],
            loss_mask: vec![false, true, true, true, true, true],
        };
        let cached = cache_prefix_samples(&mut model, &[sample], layer_start)
            .expect("cache prefix");
        let sample_c = &cached[0];

        let mut adapters = DeepLoraAdapters::new(
            layer_start,
            layer_end,
            cfg.hidden_size,
            cfg.intermediate_size,
            4,
            8.0,
            777,
        );
        init_nonzero_lora_for_gradcheck(&mut adapters, 999);
        adapters.zero_grad();

        let _base_loss = lora_forward_backward_sample(&model, sample_c, &mut adapters, true)
            .expect("analytic forward/backward");

        let eps = 3e-3_f32;
        let mut max_tensor_rel_err = 0.0_f64;
        let mut checked_params = 0usize;

        for rel in (0..adapters.layers.len()).rev() {
            for target_idx in 0..3 {
                for is_b in [false, true] {
                    let len = {
                        let p = match target_idx {
                            0 => &adapters.layers[rel].o_proj,
                            1 => &adapters.layers[rel].ffn_key,
                            _ => &adapters.layers[rel].ffn_val,
                        };
                        if is_b { p.b.len() } else { p.a.len() }
                    };
                    let mut diff_sq = 0.0_f64;
                    let mut ref_sq = 0.0_f64;
                    let mut max_abs = 0.0_f64;
                    let step = (len / 12).max(1);
                    for idx in (0..len).step_by(step) {
                        let analytic = {
                            let p = match target_idx {
                                0 => &adapters.layers[rel].o_proj,
                                1 => &adapters.layers[rel].ffn_key,
                                _ => &adapters.layers[rel].ffn_val,
                            };
                            if is_b { p.grad_b[idx] } else { p.grad_a[idx] }
                        } as f64;

                        let mut ad_plus = adapters.clone();
                        let mut ad_minus = adapters.clone();
                        {
                            let p_plus = match target_idx {
                                0 => &mut ad_plus.layers[rel].o_proj,
                                1 => &mut ad_plus.layers[rel].ffn_key,
                                _ => &mut ad_plus.layers[rel].ffn_val,
                            };
                            if is_b {
                                p_plus.b[idx] += eps;
                            } else {
                                p_plus.a[idx] += eps;
                            }
                        }
                        {
                            let p_minus = match target_idx {
                                0 => &mut ad_minus.layers[rel].o_proj,
                                1 => &mut ad_minus.layers[rel].ffn_key,
                                _ => &mut ad_minus.layers[rel].ffn_val,
                            };
                            if is_b {
                                p_minus.b[idx] -= eps;
                            } else {
                                p_minus.a[idx] -= eps;
                            }
                        }
                        let lp = lora_forward_backward_sample(&model, sample_c, &mut ad_plus, false)
                            .expect("fd plus");
                        let lm = lora_forward_backward_sample(&model, sample_c, &mut ad_minus, false)
                            .expect("fd minus");
                        let numeric = (lp - lm) / (2.0 * (eps as f64));
                        let diff = (analytic - numeric).abs();
                        if diff > max_abs {
                            max_abs = diff;
                        }
                        diff_sq += diff * diff;
                        ref_sq += numeric * numeric;
                        checked_params += 1;
                    }
                    let tensor_rel_err = diff_sq.sqrt() / ref_sq.sqrt().max(1e-6);
                    eprintln!(
                        "[gradcheck {mode:?}] L{} target={target_idx} is_b={is_b}: l2_rel_err={tensor_rel_err:.4e} max_abs={max_abs:.4e} ref_norm={:.4e}",
                        layer_start + rel,
                        ref_sq.sqrt()
                    );
                    assert!(
                        tensor_rel_err < 1e-3,
                        "Finite-diff tensor mismatch mode={mode:?} layer={} target={target_idx} is_b={is_b}: l2_rel_err={tensor_rel_err:.6e} max_abs={max_abs:.6e}",
                        layer_start + rel
                    );
                    if tensor_rel_err > max_tensor_rel_err {
                        max_tensor_rel_err = tensor_rel_err;
                    }
                }
            }
        }
        assert!(checked_params >= 100);
        max_tensor_rel_err
    }

    #[test]
    fn deep_lora_finite_diff_gradient_check_cpu() {
        let max_err = verify_finite_diff_on_engine(BackendMode::Cpu);
        assert!(max_err < 1e-3, "CPU max relative gradient error {max_err}");
    }

    #[test]
    fn deep_lora_finite_diff_gradient_check_cuda() {
        if !is_cuda_available() {
            return;
        }
        let max_err = verify_finite_diff_on_engine(BackendMode::Cuda);
        assert!(max_err < 1e-3, "CUDA max relative gradient error {max_err}");

        // Also verify direct CPU vs CUDA analytic gradient parity across all layers L1..=L3!
        let cfg = mini_config();
        let cpu_eng = SwarmGpuEngine::new(BackendMode::Cpu).unwrap();
        let gpu_eng = SwarmGpuEngine::new(BackendMode::Cuda).unwrap();
        let mut cpu_model =
            ResidentRwkv7G1jModel::build_synthetic_mini_rwkv7(&cpu_eng, cfg.clone(), 42).unwrap();
        let mut gpu_model =
            ResidentRwkv7G1jModel::build_synthetic_mini_rwkv7(&gpu_eng, cfg.clone(), 42).unwrap();
        let sample = TrainingSample {
            tokens: vec![1, 5, 9, 13, 17, 3, 21],
            loss_mask: vec![false, true, true, true, true, true],
        };
        let c_cpu = cache_prefix_samples(&mut cpu_model, &[sample.clone()], 1).unwrap();
        let c_gpu = cache_prefix_samples(&mut gpu_model, &[sample], 1).unwrap();
        let mut ad_cpu = DeepLoraAdapters::new(1, 3, cfg.hidden_size, cfg.intermediate_size, 4, 4.0, 777);
        init_nonzero_lora_for_gradcheck(&mut ad_cpu, 999);
        let mut ad_gpu = ad_cpu.clone();
        let loss_cpu = lora_forward_backward_sample(&cpu_model, &c_cpu[0], &mut ad_cpu, true).unwrap();
        let loss_gpu = lora_forward_backward_sample(&gpu_model, &c_gpu[0], &mut ad_gpu, true).unwrap();
        assert!((loss_cpu - loss_gpu).abs() < 1e-5, "loss mismatch cpu={loss_cpu} gpu={loss_gpu}");
        for rel in 0..ad_cpu.layers.len() {
            let da_o = max_abs_diff(&ad_cpu.layers[rel].o_proj.grad_a, &ad_gpu.layers[rel].o_proj.grad_a);
            let db_o = max_abs_diff(&ad_cpu.layers[rel].o_proj.grad_b, &ad_gpu.layers[rel].o_proj.grad_b);
            let da_k = max_abs_diff(&ad_cpu.layers[rel].ffn_key.grad_a, &ad_gpu.layers[rel].ffn_key.grad_a);
            let db_k = max_abs_diff(&ad_cpu.layers[rel].ffn_key.grad_b, &ad_gpu.layers[rel].ffn_key.grad_b);
            let da_v = max_abs_diff(&ad_cpu.layers[rel].ffn_val.grad_a, &ad_gpu.layers[rel].ffn_val.grad_a);
            let db_v = max_abs_diff(&ad_cpu.layers[rel].ffn_val.grad_b, &ad_gpu.layers[rel].ffn_val.grad_b);
            let max_d = da_o.max(db_o).max(da_k).max(db_k).max(da_v).max(db_v);
            assert!(max_d < 1e-4, "CPU/CUDA grad parity mismatch at rel={rel}: {max_d}");
        }
    }

    #[test]
    fn deep_nullspace_orthogonality_and_zero_birth_drift() {
        let engine = SwarmGpuEngine::new(BackendMode::Auto).expect("init engine");
        let cfg = mini_config();
        let mut model =
            ResidentRwkv7G1jModel::build_synthetic_mini_rwkv7(&engine, cfg.clone(), 123).unwrap();
        let anchors = vec![
            TrainingSample {
                tokens: vec![0, 2, 4, 6, 8, 10],
                loss_mask: vec![false, true, true, true, true],
            },
            TrainingSample {
                tokens: vec![1, 3, 5, 7, 9, 11],
                loss_mask: vec![false, true, true, true, true],
            },
        ];
        let forge = vec![
            TrainingSample {
                tokens: vec![2, 12, 14, 16, 18, 20],
                loss_mask: vec![false, true, true, true, true],
            },
            TrainingSample {
                tokens: vec![3, 13, 15, 17, 19, 21],
                loss_mask: vec![false, true, true, true, true],
            },
        ];

        // 1. Capture anchor basis
        let cap = capture_anchor_activations(&mut model, &anchors, 1, 3, 64).unwrap();
        let basis = build_anchor_nullspace_basis(&cap, 6, 8, 0.99);
        assert!(basis.lm_head_basis.rank() > 0);
        assert!(basis.o_proj_bases[0].rank() > 0);

        // 2. Verify exact 0.0 birth drift for zero-B LoRA and scale=0.0 merge
        let mut st0 = model.zero_state();
        let base_logits = model.forward_last_logits_step(&mut st0, &[1, 5, 9]).unwrap();
        let lora_zero = DeepLoraAdapters::new(1, 3, cfg.hidden_size, cfg.intermediate_size, 4, 4.0, 55);
        let merge_zero = merge_deep_lora_into_model(&mut model, &lora_zero, Some(&basis), 1.0).unwrap();
        assert_eq!(merge_zero.total_bf16_delta_frob, 0.0);
        let mut st1 = model.zero_state();
        let birth_logits = model.forward_last_logits_step(&mut st1, &[1, 5, 9]).unwrap();
        assert_eq!(max_abs_diff(&base_logits, &birth_logits), 0.0);

        // 3. Engine A: optimizer_updates == 0 & f64 nullspace leakage < 1e-12
        let forge_c = cache_prefix_samples(&mut model, &forge, 1).unwrap();
        let snap = model.snapshot_upper_weights(1, 3).unwrap();
        let alg_cfg = DeepAlgebraicConfig {
            layer_start: 1,
            layer_end: 3,
            ..Default::default()
        };
        let alg_rep =
            compile_deep_algebraic_weights(&mut model, &forge_c, &forge_c, &basis, &alg_cfg)
                .unwrap();
        assert_eq!(alg_rep.optimizer_updates, 0);
        assert!(
            alg_rep.max_f64_nullspace_leakage < 1e-12,
            "Engine A nullspace leakage {}",
            alg_rep.max_f64_nullspace_leakage
        );
        assert!(alg_rep.compiled_dev_val_nll <= alg_rep.base_dev_val_nll);

        // 4. Engine B: train LoRA & verify nullspace-projected merge leakage < 1e-12 + loss drop
        model.restore_upper_weights(&snap).unwrap();
        let lora_cfg = DeepLoraConfig {
            layer_start: 1,
            layer_end: 3,
            rank: 4,
            alpha: 4.0,
            lr: 5e-3,
            min_lr: 1e-3,
            max_steps: 10,
            grad_accum_steps: 2,
            ..Default::default()
        };
        let (trained, train_rep) =
            train_deep_lora_rust_cuda(&model, &forge_c, &forge_c, &lora_cfg).unwrap();
        assert_eq!(train_rep.optimizer_updates, 10);
        assert!(
            train_rep.final_dev_val_nll < train_rep.initial_dev_val_nll,
            "LoRA should reduce loss: init={} final={}",
            train_rep.initial_dev_val_nll,
            train_rep.final_dev_val_nll
        );
        let merge_null =
            merge_deep_lora_into_model(&mut model, &trained, Some(&basis), 1.0).unwrap();
        assert!(merge_null.nullspace_projected);
        assert!(merge_null.total_bf16_delta_frob > 0.0);
        assert!(
            merge_null.max_f64_nullspace_leakage < 1e-12,
            "Engine B nullproj leakage {}",
            merge_null.max_f64_nullspace_leakage
        );
    }
}
