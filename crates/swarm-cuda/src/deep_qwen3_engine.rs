//! Pure-Rust + CUDA Deep Upper-Layer (`L24–L35`) Weight Engine for `Qwen3-8B`.
//!
//! Provides two native zero-Python weight-editing engines operating directly on
//! [`ResidentQwen3Encoder`] (CPU reference + live NVIDIA CUDA/cuBLAS):
//!
//! 1. **Engine A — Deep `L24–L35` Algebraic Weight-Space Programming (`optimizer_updates = 0`):**
//!    - Captures per-layer activations on Retention Anchor trajectories (`self_attn.o_proj` input,
//!      `mlp.gate_proj`/`mlp.up_proj` shared `post_attention_layernorm` input, `mlp.down_proj`
//!      SwiGLU input, and `lm_head` post-`final_norm` hidden) and builds exact `f64` orthonormal
//!      principal bases `U_anchor,l` & orthogonal nullspace projectors `P_null,l = I - U_anchor,l U_anchor,l^T`.
//!    - Runs one analytical VJP pullback across `L35 -> L24` on frozen `W_0` (`optimizer_updates = 0`),
//!      solves exact `f64` dual Woodbury ridge systems in compact factor form `(C_f64, A_null_f64)`,
//!      verifies `max_f64_nullspace_leakage < 1e-12`, selects global scale on DEV-VAL NLL, and folds
//!      into BF16 weights.
//!
//! 2. **Engine B — Native Pure-Rust/CUDA Deep `L24–L35` LoRA Trainer (`optimizer_updates > 0`):**
//!    - Exact full-sequence forward + backward propagation across all upper blocks `L24–L35` +
//!      `final_norm` + `lm_head` (RMSNorm backward, SwiGLU backward, `down_proj`/`gate_proj`/`up_proj`
//!      backward, `o_proj` backward, exact causal GQA attention backward with zero atomics, inverse
//!      NeoX RoPE backward, per-head Q/K RMSNorm backward, fused QKV projection backward, and
//!      residual stream pullbacks) using `cuBLAS` + runtime-compiled CUDA kernels.
//!    - Zero-initialized rank-`r` (`B = 0`, deterministic scaled `A`) LoRA adapters on `L24–L35`
//!      `o_proj`, `gate_proj`, `up_proj`, and `down_proj` with AdamW, cosine LR decay, and global
//!      gradient norm clipping.
//!    - Supports BOTH unprojected (`W_0 + scale · B A`) AND algebraic nullspace-projected
//!      (`W_0 + scale · B (A P_null)`) merges, with exact `0.0` birth drift at `scale = 0.0` or `B = 0`.

use std::collections::{BTreeSet, HashMap};
use std::ffi::CString;
use std::fs;
use std::os::raw::{c_char, c_int, c_void};
use std::path::PathBuf;
use std::process::Command;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::cpu_ref::{qwen3_rmsnorm_cpu, qwen3_swiglu_cpu};
use crate::cublas::CublasHandle;
use crate::deep_weight_engine::{
    LoraPair, SubspaceBasisF64, TrainingSample, compute_orthonormal_basis_f64,
};
use crate::driver::{CudaBuf, CudaContext, CudaError};
use crate::g1j_gpu::{ResidentQwen3Encoder, bf16_to_f32_scalar, f32_to_bf16_rne};

// ============================================================================
// Self-Contained Custom CUDA Forward & Backward Kernels for Qwen3-8B
// ============================================================================

const DEEP_QWEN3_KERNELS_CU: &str = r#"
extern "C" {

__device__ __forceinline__ float dq_bf16_to_f32(unsigned short bits) {
    unsigned int u = ((unsigned int)bits) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ float dq_sigmoid(float x) {
    return (x >= 0.0f) ? (1.0f / (1.0f + expf(-x))) : (expf(x) / (1.0f + expf(x)));
}

__global__ void dq_zero_f32(float* __restrict__ x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = 0.0f;
}

__global__ void dq_add_scaled_f32(
    float* __restrict__ y,
    const float* __restrict__ x,
    float alpha,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += alpha * x[i];
}

__global__ void dq_transpose_f32(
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

__global__ void dq_bf16_to_f32_slice(
    const unsigned short* __restrict__ src,
    float* __restrict__ dst,
    unsigned long long src_offset,
    int count
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        dst[i] = dq_bf16_to_f32(src[src_offset + (unsigned long long)i]);
    }
}

__global__ void dq_gather_rows_f32(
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
    dst[idx] = src[(size_t)indices[row] * (size_t)dim + (size_t)c];
}

__global__ void dq_scatter_rows_f32(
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
    dst[(size_t)indices[row] * (size_t)dim + (size_t)c] = src[idx];
}

__global__ void dq_copy_cols_to_full_f32(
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

__global__ void dq_copy_cols_from_full_f32(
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

__global__ void dq_split_qkv_f32(
    const float* __restrict__ qkv,
    float* __restrict__ q,
    float* __restrict__ k,
    float* __restrict__ v,
    int T,
    int q_dim,
    int kv_dim
) {
    int stride = q_dim + 2 * kv_dim;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * stride) return;
    int t = idx / stride;
    int c = idx % stride;
    float val = qkv[idx];
    if (c < q_dim) {
        q[t * q_dim + c] = val;
    } else if (c < q_dim + kv_dim) {
        k[t * kv_dim + (c - q_dim)] = val;
    } else {
        v[t * kv_dim + (c - q_dim - kv_dim)] = val;
    }
}

__global__ void dq_pack_qkv_f32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ qkv,
    int T,
    int q_dim,
    int kv_dim
) {
    int stride = q_dim + 2 * kv_dim;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= T * stride) return;
    int t = idx / stride;
    int c = idx % stride;
    if (c < q_dim) {
        qkv[idx] = q[t * q_dim + c];
    } else if (c < q_dim + kv_dim) {
        qkv[idx] = k[t * kv_dim + (c - q_dim)];
    } else {
        qkv[idx] = v[t * kv_dim + (c - q_dim - kv_dim)];
    }
}

__global__ void dq_split_gate_up_f32(
    const float* __restrict__ gu,
    float* __restrict__ gate,
    float* __restrict__ up,
    int T,
    int inter
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * inter;
    if (idx >= total) return;
    int t = idx / inter;
    int c = idx % inter;
    gate[idx] = gu[(size_t)t * (size_t)(2 * inter) + (size_t)c];
    up[idx] = gu[(size_t)t * (size_t)(2 * inter) + (size_t)(inter + c)];
}

__global__ void dq_pack_gate_up_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ gu,
    int T,
    int inter
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * inter;
    if (idx >= total) return;
    int t = idx / inter;
    int c = idx % inter;
    gu[(size_t)t * (size_t)(2 * inter) + (size_t)c] = gate[idx];
    gu[(size_t)t * (size_t)(2 * inter) + (size_t)(inter + c)] = up[idx];
}

// RMSNorm forward: 1 block per row
__global__ void dq_rmsnorm_fwd_f32(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ out,
    int rows,
    int dim,
    float eps
) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int tid = threadIdx.x;
    int nthreads = blockDim.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int nw = (nthreads + 31) >> 5;
    size_t base = (size_t)r * (size_t)dim;
    __shared__ float sh[32];

    float sum_sq = 0.0f;
    for (int j = tid; j < dim; j += nthreads) {
        float v = x[base + (size_t)j];
        sum_sq += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_down_sync(0xffffffff, sum_sq, off);
    }
    if (lane == 0) sh[wid] = sum_sq;
    __syncthreads();
    if (wid == 0) {
        float v = (tid < nw) ? sh[tid] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffff, v, off);
        }
        if (tid == 0) sh[0] = rsqrtf(v / (float)dim + eps);
    }
    __syncthreads();
    float inv = sh[0];
    for (int j = tid; j < dim; j += nthreads) {
        out[base + (size_t)j] = x[base + (size_t)j] * inv * weight[j];
    }
}

// RMSNorm backward: 1 block per row
__global__ void dq_rmsnorm_bwd_f32(
    const float* __restrict__ x,
    const float* __restrict__ dy,
    const float* __restrict__ weight,
    float* __restrict__ dx_out,
    int add_to_dx,
    int rows,
    int dim,
    float eps
) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int tid = threadIdx.x;
    int nthreads = blockDim.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int nw = (nthreads + 31) >> 5;
    size_t base = (size_t)r * (size_t)dim;
    __shared__ float sh[32];

    float sum_sq = 0.0f;
    for (int j = tid; j < dim; j += nthreads) {
        float v = x[base + (size_t)j];
        sum_sq += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_down_sync(0xffffffff, sum_sq, off);
    }
    if (lane == 0) sh[wid] = sum_sq;
    __syncthreads();
    if (wid == 0) {
        float v = (tid < nw) ? sh[tid] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffff, v, off);
        }
        if (tid == 0) sh[0] = rsqrtf(v / (float)dim + eps);
    }
    __syncthreads();
    float inv = sh[0];
    __syncthreads();

    float sgx = 0.0f;
    for (int j = tid; j < dim; j += nthreads) {
        float xhat = x[base + (size_t)j] * inv;
        float g = dy[base + (size_t)j] * weight[j];
        sgx += g * xhat;
    }
    for (int off = 16; off > 0; off >>= 1) {
        sgx += __shfl_down_sync(0xffffffff, sgx, off);
    }
    if (lane == 0) sh[wid] = sgx;
    __syncthreads();
    if (wid == 0) {
        float v = (tid < nw) ? sh[tid] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffff, v, off);
        }
        if (tid == 0) sh[0] = v / (float)dim;
    }
    __syncthreads();
    float mean_gx = sh[0];

    for (int j = tid; j < dim; j += nthreads) {
        float xhat = x[base + (size_t)j] * inv;
        float g = dy[base + (size_t)j] * weight[j];
        float dx = inv * (g - xhat * mean_gx);
        if (add_to_dx) {
            dx_out[base + (size_t)j] += dx;
        } else {
            dx_out[base + (size_t)j] = dx;
        }
    }
}

// NeoX half-split RoPE forward (positions 0..T-1)
__global__ void dq_rope_neox_fwd_f32(
    const float* __restrict__ x,
    float* __restrict__ out,
    int T,
    int num_heads,
    int head_dim,
    float theta
) {
    int half = head_dim >> 1;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * num_heads * half;
    if (idx >= total) return;
    int p = idx % half;
    int tmp = idx / half;
    int h = tmp % num_heads;
    int t = tmp / num_heads;

    float inv_freq = powf(theta, -2.0f * (float)p / (float)head_dim);
    float ang = (float)t * inv_freq;
    float c = cosf(ang);
    float s = sinf(ang);
    size_t base = ((size_t)t * (size_t)num_heads + (size_t)h) * (size_t)head_dim;
    float x0 = x[base + (size_t)p];
    float x1 = x[base + (size_t)(half + p)];
    out[base + (size_t)p] = x0 * c - x1 * s;
    out[base + (size_t)(half + p)] = x1 * c + x0 * s;
}

// Inverse NeoX half-split RoPE backward
__global__ void dq_rope_neox_bwd_f32(
    const float* __restrict__ dy,
    float* __restrict__ dx,
    int T,
    int num_heads,
    int head_dim,
    float theta
) {
    int half = head_dim >> 1;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = T * num_heads * half;
    if (idx >= total) return;
    int p = idx % half;
    int tmp = idx / half;
    int h = tmp % num_heads;
    int t = tmp / num_heads;

    float inv_freq = powf(theta, -2.0f * (float)p / (float)head_dim);
    float ang = (float)t * inv_freq;
    float c = cosf(ang);
    float s = sinf(ang);
    size_t base = ((size_t)t * (size_t)num_heads + (size_t)h) * (size_t)head_dim;
    float dy0 = dy[base + (size_t)p];
    float dy1 = dy[base + (size_t)(half + p)];
    dx[base + (size_t)p] = dy0 * c + dy1 * s;
    dx[base + (size_t)(half + p)] = -dy0 * s + dy1 * c;
}

// Exact Causal GQA Attention forward saving O [T, NH, HD] and lse [NH, T]
// Grid: (T, NH, 1), Block: (128, 1, 1) — supports arbitrary head_dim <= 256
__global__ void dq_gqa_attn_fwd_lse_f32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ o,
    float* __restrict__ lse_out,
    int T,
    int nh,
    int nkv,
    int hd,
    float scale
) {
    int i = blockIdx.x;
    int h = blockIdx.y;
    if (i >= T || h >= nh) return;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int group = nh / nkv;
    int kv_h = h / group;
    int q_dim = nh * hd;
    int kv_dim = nkv * hd;
    const float* q_row = q + (size_t)i * (size_t)q_dim + (size_t)h * (size_t)hd;
    float* o_row = o + (size_t)i * (size_t)q_dim + (size_t)h * (size_t)hd;

    float q0 = (tid < hd) ? q_row[tid] : 0.0f;
    float q1 = (tid + 128 < hd) ? q_row[tid + 128] : 0.0f;

    __shared__ float sh[4];
    float max_s = -1e30f;

    // Pass 1: find max score over j in 0..=i
    for (int j = 0; j <= i; ++j) {
        const float* k_row = k + (size_t)j * (size_t)kv_dim + (size_t)kv_h * (size_t)hd;
        float partial = 0.0f;
        if (tid < hd) partial += q0 * k_row[tid];
        if (tid + 128 < hd) partial += q1 * k_row[tid + 128];
        for (int off = 16; off > 0; off >>= 1) {
            partial += __shfl_down_sync(0xffffffff, partial, off);
        }
        if (lane == 0) sh[wid] = partial;
        __syncthreads();
        if (tid == 0) {
            float dot = sh[0] + sh[1] + sh[2] + sh[3];
            sh[0] = dot * scale;
        }
        __syncthreads();
        float s = sh[0];
        __syncthreads();
        if (s > max_s) max_s = s;
    }

    // Pass 2: sum exp(s - max_s) and accumulate weighted V
    float sum_e = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int j = 0; j <= i; ++j) {
        const float* k_row = k + (size_t)j * (size_t)kv_dim + (size_t)kv_h * (size_t)hd;
        const float* v_row = v + (size_t)j * (size_t)kv_dim + (size_t)kv_h * (size_t)hd;
        float partial = 0.0f;
        if (tid < hd) partial += q0 * k_row[tid];
        if (tid + 128 < hd) partial += q1 * k_row[tid + 128];
        for (int off = 16; off > 0; off >>= 1) {
            partial += __shfl_down_sync(0xffffffff, partial, off);
        }
        if (lane == 0) sh[wid] = partial;
        __syncthreads();
        if (tid == 0) {
            float dot = sh[0] + sh[1] + sh[2] + sh[3];
            sh[0] = expf(dot * scale - max_s);
        }
        __syncthreads();
        float w = sh[0];
        __syncthreads();
        sum_e += w;
        if (tid < hd) acc0 += w * v_row[tid];
        if (tid + 128 < hd) acc1 += w * v_row[tid + 128];
    }

    float inv = 1.0f / fmaxf(sum_e, 1e-12f);
    if (tid < hd) o_row[tid] = acc0 * inv;
    if (tid + 128 < hd) o_row[tid + 128] = acc1 * inv;
    if (tid == 0) {
        lse_out[(size_t)h * (size_t)T + (size_t)i] = max_s + logf(fmaxf(sum_e, 1e-12f));
    }
}

// Causal GQA Attention backward (dQ_rot + D_row), ZERO atomics
// Grid: (T, NH, 1), Block: (128, 1, 1)
__global__ void dq_gqa_attn_bwd_dq_f32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ o,
    const float* __restrict__ do_in,
    const float* __restrict__ lse,
    float* __restrict__ dq_out,
    float* __restrict__ d_row_out,
    int T,
    int nh,
    int nkv,
    int hd,
    float scale
) {
    int i = blockIdx.x;
    int h = blockIdx.y;
    if (i >= T || h >= nh) return;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int group = nh / nkv;
    int kv_h = h / group;
    int q_dim = nh * hd;
    int kv_dim = nkv * hd;
    const float* q_row = q + (size_t)i * (size_t)q_dim + (size_t)h * (size_t)hd;
    const float* o_row = o + (size_t)i * (size_t)q_dim + (size_t)h * (size_t)hd;
    const float* do_row = do_in + (size_t)i * (size_t)q_dim + (size_t)h * (size_t)hd;
    float* dq_row = dq_out + (size_t)i * (size_t)q_dim + (size_t)h * (size_t)hd;

    float q0 = (tid < hd) ? q_row[tid] : 0.0f;
    float q1 = (tid + 128 < hd) ? q_row[tid + 128] : 0.0f;
    float do0 = (tid < hd) ? do_row[tid] : 0.0f;
    float do1 = (tid + 128 < hd) ? do_row[tid + 128] : 0.0f;

    __shared__ float sh[4];
    __shared__ float sh2[4];

    // D_row = dot(dO[i, h], O[i, h])
    float dp_o = 0.0f;
    if (tid < hd) dp_o += do0 * o_row[tid];
    if (tid + 128 < hd) dp_o += do1 * o_row[tid + 128];
    for (int off = 16; off > 0; off >>= 1) {
        dp_o += __shfl_down_sync(0xffffffff, dp_o, off);
    }
    if (lane == 0) sh[wid] = dp_o;
    __syncthreads();
    if (tid == 0) {
        float dval = sh[0] + sh[1] + sh[2] + sh[3];
        sh[0] = dval;
        d_row_out[(size_t)h * (size_t)T + (size_t)i] = dval;
    }
    __syncthreads();
    float d_row = sh[0];
    __syncthreads();
    float lse_hi = lse[(size_t)h * (size_t)T + (size_t)i];

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int j = 0; j <= i; ++j) {
        const float* k_row = k + (size_t)j * (size_t)kv_dim + (size_t)kv_h * (size_t)hd;
        const float* v_row = v + (size_t)j * (size_t)kv_dim + (size_t)kv_h * (size_t)hd;
        float k0 = (tid < hd) ? k_row[tid] : 0.0f;
        float k1 = (tid + 128 < hd) ? k_row[tid + 128] : 0.0f;
        float p_qk = 0.0f;
        float p_dov = 0.0f;
        if (tid < hd) {
            p_qk += q0 * k0;
            p_dov += do0 * v_row[tid];
        }
        if (tid + 128 < hd) {
            p_qk += q1 * k1;
            p_dov += do1 * v_row[tid + 128];
        }
        for (int off = 16; off > 0; off >>= 1) {
            p_qk += __shfl_down_sync(0xffffffff, p_qk, off);
            p_dov += __shfl_down_sync(0xffffffff, p_dov, off);
        }
        if (lane == 0) {
            sh[wid] = p_qk;
            sh2[wid] = p_dov;
        }
        __syncthreads();
        if (tid == 0) {
            float s = (sh[0] + sh[1] + sh[2] + sh[3]) * scale;
            float dp = sh2[0] + sh2[1] + sh2[2] + sh2[3];
            float p = expf(s - lse_hi);
            sh[0] = scale * p * (dp - d_row);
        }
        __syncthreads();
        float c = sh[0];
        __syncthreads();
        if (tid < hd) acc0 += c * k0;
        if (tid + 128 < hd) acc1 += c * k1;
    }

    if (tid < hd) dq_row[tid] = acc0;
    if (tid + 128 < hd) dq_row[tid + 128] = acc1;
}

// Causal GQA Attention backward (dK_rot + dV), ZERO atomics
// Grid: (T, NKV, 1), Block: (128, 1, 1)
__global__ void dq_gqa_attn_bwd_dkv_f32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ do_in,
    const float* __restrict__ lse,
    const float* __restrict__ d_row_in,
    float* __restrict__ dk_out,
    float* __restrict__ dv_out,
    int T,
    int nh,
    int nkv,
    int hd,
    float scale
) {
    int j = blockIdx.x;
    int kv_h = blockIdx.y;
    if (j >= T || kv_h >= nkv) return;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int group = nh / nkv;
    int q_dim = nh * hd;
    int kv_dim = nkv * hd;
    const float* k_row = k + (size_t)j * (size_t)kv_dim + (size_t)kv_h * (size_t)hd;
    const float* v_row = v + (size_t)j * (size_t)kv_dim + (size_t)kv_h * (size_t)hd;
    float* dk_row = dk_out + (size_t)j * (size_t)kv_dim + (size_t)kv_h * (size_t)hd;
    float* dv_row = dv_out + (size_t)j * (size_t)kv_dim + (size_t)kv_h * (size_t)hd;

    float k0 = (tid < hd) ? k_row[tid] : 0.0f;
    float k1 = (tid + 128 < hd) ? k_row[tid + 128] : 0.0f;
    float v0 = (tid < hd) ? v_row[tid] : 0.0f;
    float v1 = (tid + 128 < hd) ? v_row[tid + 128] : 0.0f;

    __shared__ float sh[4];
    __shared__ float sh2[4];

    float dk0 = 0.0f, dk1 = 0.0f;
    float dv0 = 0.0f, dv1 = 0.0f;

    for (int g = 0; g < group; ++g) {
        int h = kv_h * group + g;
        for (int i = j; i < T; ++i) {
            const float* q_row = q + (size_t)i * (size_t)q_dim + (size_t)h * (size_t)hd;
            const float* do_row = do_in + (size_t)i * (size_t)q_dim + (size_t)h * (size_t)hd;
            float q0 = (tid < hd) ? q_row[tid] : 0.0f;
            float q1 = (tid + 128 < hd) ? q_row[tid + 128] : 0.0f;
            float do0 = (tid < hd) ? do_row[tid] : 0.0f;
            float do1 = (tid + 128 < hd) ? do_row[tid + 128] : 0.0f;
            float p_qk = 0.0f;
            float p_dov = 0.0f;
            if (tid < hd) {
                p_qk += q0 * k0;
                p_dov += do0 * v0;
            }
            if (tid + 128 < hd) {
                p_qk += q1 * k1;
                p_dov += do1 * v1;
            }
            for (int off = 16; off > 0; off >>= 1) {
                p_qk += __shfl_down_sync(0xffffffff, p_qk, off);
                p_dov += __shfl_down_sync(0xffffffff, p_dov, off);
            }
            if (lane == 0) {
                sh[wid] = p_qk;
                sh2[wid] = p_dov;
            }
            __syncthreads();
            if (tid == 0) {
                float s = (sh[0] + sh[1] + sh[2] + sh[3]) * scale;
                float dp = sh2[0] + sh2[1] + sh2[2] + sh2[3];
                float lse_hi = lse[(size_t)h * (size_t)T + (size_t)i];
                float d_row = d_row_in[(size_t)h * (size_t)T + (size_t)i];
                float p = expf(s - lse_hi);
                sh[0] = p;
                sh2[0] = scale * p * (dp - d_row);
            }
            __syncthreads();
            float p = sh[0];
            float ds_sc = sh2[0];
            __syncthreads();
            if (tid < hd) {
                dk0 += ds_sc * q0;
                dv0 += p * do0;
            }
            if (tid + 128 < hd) {
                dk1 += ds_sc * q1;
                dv1 += p * do1;
            }
        }
    }

    if (tid < hd) {
        dk_row[tid] = dk0;
        dv_row[tid] = dv0;
    }
    if (tid + 128 < hd) {
        dk_row[tid + 128] = dk1;
        dv_row[tid + 128] = dv1;
    }
}

__global__ void dq_swiglu_fwd_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int total
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        float g = gate[i];
        float sig = dq_sigmoid(g);
        out[i] = (g * sig) * up[i];
    }
}

__global__ void dq_swiglu_bwd_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    const float* __restrict__ d_out,
    float* __restrict__ d_gate,
    float* __restrict__ d_up,
    int total
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        float g = gate[i];
        float u = up[i];
        float dy = d_out[i];
        float sig = dq_sigmoid(g);
        float silu = g * sig;
        d_up[i] = dy * silu;
        d_gate[i] = dy * u * sig * (1.0f + g * (1.0f - sig));
    }
}

// Fused cross-entropy forward loss + in-place dlogits = (softmax(logits) - one_hot(target)) * inv_scale
__global__ void dq_cross_entropy_fwd_bwd_f32(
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
    int nw = (nthreads + 31) >> 5;
    if (lane == 0) sh[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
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

} // extern "C"
"#;

// ============================================================================
// Runtime CUDA Module Loader for Deep Qwen3 Backward Kernels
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

struct DeepQwen3CudaModule {
    ctx: Arc<CudaContext>,
    dl_handle: *mut c_void,
    module: *mut c_void,
    cu_module_unload: CuModuleUnloadFn,
    cu_launch_kernel: CuLaunchKernelFn,
    functions: HashMap<String, *mut c_void>,
}

unsafe impl Send for DeepQwen3CudaModule {}
unsafe impl Sync for DeepQwen3CudaModule {}

impl Drop for DeepQwen3CudaModule {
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

impl DeepQwen3CudaModule {
    fn compile_ptx(major: i32, minor: i32) -> Result<Vec<u8>, CudaError> {
        let mut hasher = Sha256::new();
        hasher.update(DEEP_QWEN3_KERNELS_CU.as_bytes());
        hasher.update(format!("sm_{major}{minor}").as_bytes());
        let hash = format!("{:x}", hasher.finalize());
        let cache_ptx = std::env::temp_dir().join(format!("deep_qwen3_kernels_{hash}.ptx"));
        if let Ok(mut ptx) = fs::read(&cache_ptx)
            && !ptx.is_empty()
        {
            if *ptx.last().unwrap_or(&1) != 0 {
                ptx.push(0);
            }
            return Ok(ptx);
        }

        if let Some(nvcc) = Self::find_nvcc() {
            let cu_path = std::env::temp_dir().join(format!("deep_qwen3_kernels_{hash}.cu"));
            fs::write(&cu_path, DEEP_QWEN3_KERNELS_CU)?;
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
        for cand in ["nvcc", "/usr/local/cuda/bin/nvcc", "/usr/bin/nvcc"] {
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
                "neither nvcc nor libnvrtc.so found for deep_qwen3_engine kernels".into(),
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

        let c_src = CString::new(DEEP_QWEN3_KERNELS_CU).unwrap();
        let c_name = CString::new("deep_qwen3_kernels.cu").unwrap();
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
                format!("cuModuleLoadData for deep_qwen3_kernels failed rc={rc}"),
            ));
        }

        let kernel_names = [
            "dq_zero_f32",
            "dq_add_scaled_f32",
            "dq_transpose_f32",
            "dq_bf16_to_f32_slice",
            "dq_gather_rows_f32",
            "dq_scatter_rows_f32",
            "dq_copy_cols_to_full_f32",
            "dq_copy_cols_from_full_f32",
            "dq_split_qkv_f32",
            "dq_pack_qkv_f32",
            "dq_split_gate_up_f32",
            "dq_pack_gate_up_f32",
            "dq_rmsnorm_fwd_f32",
            "dq_rmsnorm_bwd_f32",
            "dq_rope_neox_fwd_f32",
            "dq_rope_neox_bwd_f32",
            "dq_gqa_attn_fwd_lse_f32",
            "dq_gqa_attn_bwd_dq_f32",
            "dq_gqa_attn_bwd_dkv_f32",
            "dq_swiglu_fwd_f32",
            "dq_swiglu_bwd_f32",
            "dq_cross_entropy_fwd_bwd_f32",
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
                format!("launch deep_qwen3 kernel '{name}' failed rc={rc}"),
            ));
        }
        Ok(())
    }
}

// ============================================================================
// Public Data Structures & Configuration
// ============================================================================

/// Precomputed frozen prefix (`L0..layer_start`) residual stream for a [`TrainingSample`].
#[derive(Clone, Debug)]
pub struct Qwen3CachedPrefixSample {
    pub x_in: Vec<f32>,
    pub seq_len: usize,
    pub mask_positions: Vec<usize>,
    pub targets: Vec<u32>,
}

/// Captured per-layer Retention Anchor input activations for `L24..=L35` + `lm_head`.
#[derive(Clone, Debug)]
pub struct Qwen3CapturedAnchorActivations {
    pub layer_start: usize,
    pub layer_end: usize,
    /// Per-layer `self_attn.o_proj` input vectors (`[N, q_dim]`).
    pub o_proj_inputs: Vec<Vec<Vec<f32>>>,
    /// Per-layer shared `mlp.gate_proj` & `mlp.up_proj` input vectors (`post_attention_layernorm`, `[N, d_model]`).
    pub mlp_in_inputs: Vec<Vec<Vec<f32>>>,
    /// Per-layer `mlp.down_proj` SwiGLU input vectors (`[N, intermediate_dim]`).
    pub down_proj_inputs: Vec<Vec<Vec<f32>>>,
    /// `lm_head` post-`final_norm` vectors (`[N, d_model]`).
    pub lm_head_inputs: Vec<Vec<f32>>,
}

/// Per-layer Retention Anchor orthonormal subspace bases across `layer_start..=layer_end` + `lm_head`.
#[derive(Clone, Debug)]
pub struct Qwen3AnchorNullspaceBasis {
    pub layer_start: usize,
    pub layer_end: usize,
    /// Per-layer `o_proj` input basis (`dim = q_dim`).
    pub o_proj_bases: Vec<SubspaceBasisF64>,
    /// Per-layer shared `gate_proj` / `up_proj` input basis (`dim = d_model`).
    pub mlp_in_bases: Vec<SubspaceBasisF64>,
    /// Per-layer `down_proj` SwiGLU input basis (`dim = intermediate_dim`).
    pub down_proj_bases: Vec<SubspaceBasisF64>,
    /// `lm_head` post-`final_norm` input basis (`dim = d_model`).
    pub lm_head_basis: SubspaceBasisF64,
    pub anchor_tokens_captured: usize,
}

impl Qwen3AnchorNullspaceBasis {
    pub fn from_external_bases(
        layer_start: usize,
        layer_end: usize,
        o_proj_bases: Vec<SubspaceBasisF64>,
        mlp_in_bases: Vec<SubspaceBasisF64>,
        down_proj_bases: Vec<SubspaceBasisF64>,
        lm_head_basis: SubspaceBasisF64,
        anchor_tokens_captured: usize,
    ) -> Self {
        Self {
            layer_start,
            layer_end,
            o_proj_bases,
            mlp_in_bases,
            down_proj_bases,
            lm_head_basis,
            anchor_tokens_captured,
        }
    }
}

/// Configuration for Engine A: Deep `L24–L35` Algebraic Weight-Space Programming (`optimizer_updates = 0`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Qwen3DeepAlgebraicConfig {
    pub layer_start: usize,
    pub layer_end: usize,
    pub max_vjp_tokens: usize,
    pub ridge_lambda_scale: f64,
    pub scale_candidates: Vec<f64>,
    pub edit_o_proj: bool,
    pub edit_gate_proj: bool,
    pub edit_up_proj: bool,
    pub edit_down_proj: bool,
    pub edit_lm_head: bool,
    pub max_delta_norm_ratio: f64,
}

impl Default for Qwen3DeepAlgebraicConfig {
    fn default() -> Self {
        Self {
            layer_start: 24,
            layer_end: 35,
            max_vjp_tokens: 256,
            ridge_lambda_scale: 0.5,
            scale_candidates: vec![0.01, 0.025, 0.06, 0.12, 0.25, 0.50],
            edit_o_proj: true,
            edit_gate_proj: true,
            edit_up_proj: true,
            edit_down_proj: true,
            edit_lm_head: true,
            max_delta_norm_ratio: 0.04,
        }
    }
}

/// Summary report from Engine A (`optimizer_updates = 0`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Qwen3DeepAlgebraicReport {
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
    pub per_layer_gate_proj_frob: Vec<f64>,
    pub per_layer_up_proj_frob: Vec<f64>,
    pub per_layer_down_proj_frob: Vec<f64>,
    pub lm_head_frob: f64,
}

/// Configuration for Engine B: Pure-Rust/CUDA Deep `L24–L35` LoRA Trainer (`optimizer_updates > 0`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Qwen3DeepLoraConfig {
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
    /// Optional explicit linear warmup step count:
    /// - `None`: legacy 10% warmup `(max_steps / 10).max(1)`
    /// - `Some(0)`: pure cosine decay from `lr` at step 1 to `min_lr` at `max_steps`
    /// - `Some(w)` (`w >= 1`): linear warmup over steps `1..=w`, then cosine decay over `(w + 1)..=max_steps`
    #[serde(default)]
    pub warmup_steps: Option<usize>,
    pub seed: u64,
}

impl Default for Qwen3DeepLoraConfig {
    fn default() -> Self {
        Self {
            layer_start: 24,
            layer_end: 35,
            rank: 16,
            alpha: 16.0,
            lr: 2.0e-4,
            min_lr: 2.0e-5,
            weight_decay: 0.01,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            grad_clip_norm: 1.0,
            max_steps: 32,
            grad_accum_steps: 4,
            warmup_steps: None,
            seed: 20_261_129_201,
        }
    }
}

/// Computes the per-step learning rate for a 1-based optimizer step `step_1based` in `1..=max_steps`.
///
/// - `warmup_steps == None`: legacy 10% warmup `warmup = (max_steps / 10).max(1)` (bit-identical to
///   previous behavior).
/// - `warmup_steps == Some(0)`: pure cosine decay from `lr` at step 1 to `min_lr` at `max_steps`
///   (zero warmup steps).
/// - `warmup_steps == Some(w)` (`w >= 1`): linear warmup `lr * (step / w)` over steps `1..=w`,
///   followed by cosine decay from `lr` to `min_lr` over `(w + 1)..=max_steps`.
pub fn compute_qwen3_lora_step_lr(
    step_1based: usize,
    max_steps: usize,
    lr: f32,
    min_lr: f32,
    warmup_steps: Option<usize>,
) -> f32 {
    let max_steps = max_steps.max(1);
    let step = step_1based.clamp(1, max_steps);
    let warmup = match warmup_steps {
        None => (max_steps / 10).max(1),
        Some(0) => {
            if step <= 1 || max_steps <= 1 {
                return lr;
            }
            let prog = ((step - 1) as f32) / ((max_steps - 1) as f32);
            let cos_w = 0.5 * (1.0 + (std::f32::consts::PI * prog).cos());
            return min_lr + (lr - min_lr) * cos_w;
        }
        Some(w) => w,
    };
    if step <= warmup {
        lr * (step as f32) / (warmup as f32)
    } else {
        let prog = ((step - warmup) as f32) / ((max_steps.saturating_sub(warmup)).max(1) as f32);
        let cos_w = 0.5 * (1.0 + (std::f32::consts::PI * prog).cos());
        min_lr + (lr - min_lr) * cos_w
    }
}

/// Per-layer LoRA adapter bundle (`o_proj`, `gate_proj`, `up_proj`, `down_proj`).
#[derive(Clone, Debug)]
pub struct Qwen3LayerLoraAdapters {
    pub layer: usize,
    pub o_proj: LoraPair,
    pub gate_proj: LoraPair,
    pub up_proj: LoraPair,
    pub down_proj: LoraPair,
}

/// Full upper-layer (`L24..=L35`) LoRA adapter set for `ResidentQwen3Encoder`.
#[derive(Clone, Debug)]
pub struct Qwen3DeepLoraAdapters {
    pub layer_start: usize,
    pub layer_end: usize,
    pub rank: usize,
    pub alpha: f32,
    pub layers: Vec<Qwen3LayerLoraAdapters>,
}

impl Qwen3DeepLoraAdapters {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        layer_start: usize,
        layer_end: usize,
        d_model: usize,
        q_dim: usize,
        intermediate_dim: usize,
        rank: usize,
        alpha: f32,
        seed: u64,
    ) -> Self {
        let mut layers = Vec::with_capacity(layer_end - layer_start + 1);
        for (idx, l) in (layer_start..=layer_end).enumerate() {
            let base_seed =
                seed.wrapping_add(((idx as u64) + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            layers.push(Qwen3LayerLoraAdapters {
                layer: l,
                o_proj: LoraPair::new(d_model, q_dim, rank, base_seed ^ 1),
                gate_proj: LoraPair::new(intermediate_dim, d_model, rank, base_seed ^ 2),
                up_proj: LoraPair::new(intermediate_dim, d_model, rank, base_seed ^ 3),
                down_proj: LoraPair::new(d_model, intermediate_dim, rank, base_seed ^ 4),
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

    pub fn scaling(&self) -> f32 {
        self.alpha / (self.rank.max(1) as f32)
    }

    pub fn total_trainable_params(&self) -> usize {
        self.layers
            .iter()
            .map(|l| {
                l.o_proj.a.len()
                    + l.o_proj.b.len()
                    + l.gate_proj.a.len()
                    + l.gate_proj.b.len()
                    + l.up_proj.a.len()
                    + l.up_proj.b.len()
                    + l.down_proj.a.len()
                    + l.down_proj.b.len()
            })
            .sum()
    }

    pub fn zero_grad(&mut self) {
        for l in &mut self.layers {
            l.o_proj.zero_grad();
            l.gate_proj.zero_grad();
            l.up_proj.zero_grad();
            l.down_proj.zero_grad();
        }
    }

    pub fn global_grad_norm(&self) -> f64 {
        let sq: f64 = self
            .layers
            .iter()
            .map(|l| {
                l.o_proj.grad_norm_sq()
                    + l.gate_proj.grad_norm_sq()
                    + l.up_proj.grad_norm_sq()
                    + l.down_proj.grad_norm_sq()
            })
            .sum();
        sq.sqrt()
    }

    pub fn clip_grad_norm(&mut self, max_norm: f32) -> f64 {
        let norm = self.global_grad_norm();
        if max_norm > 0.0 && norm > (max_norm as f64) {
            let s = (max_norm as f64 / norm) as f32;
            for l in &mut self.layers {
                l.o_proj.scale_grad(s);
                l.gate_proj.scale_grad(s);
                l.up_proj.scale_grad(s);
                l.down_proj.scale_grad(s);
            }
        }
        norm
    }

    pub fn adamw_step(&mut self, step: usize, cfg: &Qwen3DeepLoraConfig, lr: f32) {
        for l in &mut self.layers {
            l.o_proj
                .adamw_step(step, lr, cfg.beta1, cfg.beta2, cfg.eps, cfg.weight_decay);
            l.gate_proj
                .adamw_step(step, lr, cfg.beta1, cfg.beta2, cfg.eps, cfg.weight_decay);
            l.up_proj
                .adamw_step(step, lr, cfg.beta1, cfg.beta2, cfg.eps, cfg.weight_decay);
            l.down_proj
                .adamw_step(step, lr, cfg.beta1, cfg.beta2, cfg.eps, cfg.weight_decay);
        }
    }
}

/// Summary report from Engine B training (`optimizer_updates > 0`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Qwen3DeepLoraTrainReport {
    pub optimizer_updates: usize,
    pub total_samples_processed: usize,
    pub total_masked_tokens_processed: usize,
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

/// Summary report from folding trained LoRA adapters into `ResidentQwen3Encoder` BF16 weights.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Qwen3DeepLoraMergeReport {
    pub nullspace_projected: bool,
    pub merge_scale: f32,
    pub total_bf16_delta_frob: f64,
    pub max_f64_nullspace_leakage: f64,
    pub layers_merged: usize,
}

// ============================================================================
// Linear Algebra Utilities (f64 Cholesky & Dual Woodbury Factor Solve)
// ============================================================================

fn cholesky_solve_rows_f64(
    gram: &[f64],
    n: usize,
    rhs_rows: &[Vec<f64>],
) -> Result<Vec<Vec<f64>>, String> {
    let mut l = vec![0.0_f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = gram[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                if sum <= 1e-18 {
                    return Err(format!(
                        "Cholesky failed: non-SPD diagonal {sum:.3e} at {i}"
                    ));
                }
                l[i * n + j] = sum.sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    let mut out = Vec::with_capacity(rhs_rows.len());
    for b in rhs_rows {
        let mut y = vec![0.0_f64; n];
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

/// Compact low-rank exact `f64` dual Woodbury delta `ΔW_safe = C @ A_null` where
/// `C` is `[out_dim, n]` and `A_null` is `[n, in_dim]` with `A_null U_anchor = 0` (`< 1e-15`).
#[derive(Clone, Debug)]
struct DualWoodburyFactorF64 {
    out_dim: usize,
    in_dim: usize,
    n: usize,
    /// Flattened row-major `[out_dim, n]`.
    c_mat: Vec<f64>,
    /// Flattened row-major `[n, in_dim]`, strictly nullspace-projected.
    a_null: Vec<f64>,
}

impl DualWoodburyFactorF64 {
    fn zero(out_dim: usize, in_dim: usize) -> Self {
        Self {
            out_dim,
            in_dim,
            n: 0,
            c_mat: Vec::new(),
            a_null: Vec::new(),
        }
    }

    fn is_empty(&self) -> bool {
        self.n == 0 || self.c_mat.is_empty()
    }

    fn solve(
        acts_raw: &[Vec<f64>],
        grads: &[Vec<f64>],
        out_dim: usize,
        in_dim: usize,
        basis: &SubspaceBasisF64,
        lam_scale: f64,
        max_frob_cap: f64,
    ) -> Result<(Self, f64), String> {
        let n = acts_raw.len();
        if n == 0 {
            return Ok((Self::zero(out_dim, in_dim), 0.0));
        }

        // Double modified Gram-Schmidt projection into anchor nullspace -> < 1e-15 precision
        let mut a_null = vec![0.0_f64; n * in_dim];
        for (i, a) in acts_raw.iter().enumerate() {
            let p1 = basis.project_nullspace(a);
            let p2 = basis.project_nullspace(&p1);
            a_null[i * in_dim..(i + 1) * in_dim].copy_from_slice(&p2);
        }

        let mut gram = vec![0.0_f64; n * n];
        for i in 0..n {
            let ai = &a_null[i * in_dim..(i + 1) * in_dim];
            for j in i..n {
                let aj = &a_null[j * in_dim..(j + 1) * in_dim];
                let mut dot = 0.0_f64;
                for d in 0..in_dim {
                    dot += ai[d] * aj[d];
                }
                gram[i * n + j] = dot;
                gram[j * n + i] = dot;
            }
        }
        let raw_gram = gram.clone();
        let mean_diag = (0..n).map(|i| gram[i * n + i]).sum::<f64>() / (n as f64);
        if mean_diag <= 1e-20 {
            return Ok((Self::zero(out_dim, in_dim), 0.0));
        }
        let lam = mean_diag.max(1e-6) * lam_scale.max(1e-4);
        for i in 0..n {
            gram[i * n + i] += lam;
        }

        let mut rhs_rows = vec![vec![0.0_f64; n]; out_dim];
        for i in 0..n {
            for o in 0..out_dim {
                rhs_rows[o][i] = grads[i][o];
            }
        }
        let coeffs = cholesky_solve_rows_f64(&gram, n, &rhs_rows)?;
        let mut c_mat = vec![0.0_f64; out_dim * n];
        for o in 0..out_dim {
            c_mat[o * n..(o + 1) * n].copy_from_slice(&coeffs[o]);
        }

        // Exact Frobenius norm ||C A_null||_F = sqrt(tr(C G_raw C^T)) = sqrt(sum_{o,i,j} C[o,i] G_raw[i,j] C[o,j])
        let mut dw_frob_sq = 0.0_f64;
        for o in 0..out_dim {
            let co = &c_mat[o * n..(o + 1) * n];
            for i in 0..n {
                let coi = co[i];
                if coi.abs() < 1e-18 {
                    continue;
                }
                let mut g_co = 0.0_f64;
                for j in 0..n {
                    g_co += raw_gram[i * n + j] * co[j];
                }
                dw_frob_sq += coi * g_co;
            }
        }
        let dw_frob = dw_frob_sq.max(0.0).sqrt();
        if dw_frob > 1e-12 && max_frob_cap > 0.0 && dw_frob > max_frob_cap {
            let s = max_frob_cap / dw_frob;
            for v in &mut c_mat {
                *v *= s;
            }
        }

        // Exact f64 nullspace leakage ||C A_null U||_F / ||C A_null||_F
        let leak = if basis.basis_rows.is_empty() || dw_frob <= 1e-18 {
            0.0
        } else {
            let k = basis.basis_rows.len();
            // M = A_null @ U [n, k]
            let mut m_nk = vec![0.0_f64; n * k];
            for i in 0..n {
                let ai = &a_null[i * in_dim..(i + 1) * in_dim];
                for col in 0..k {
                    let u = &basis.basis_rows[col];
                    let mut dot = 0.0_f64;
                    for d in 0..in_dim {
                        dot += ai[d] * u[d];
                    }
                    m_nk[i * k + col] = dot;
                }
            }
            let mut leak_sq = 0.0_f64;
            let scale_after_cap = if dw_frob > 1e-12 && max_frob_cap > 0.0 && dw_frob > max_frob_cap
            {
                max_frob_cap / dw_frob
            } else {
                1.0
            };
            let eff_frob = dw_frob * scale_after_cap;
            for o in 0..out_dim {
                let co = &c_mat[o * n..(o + 1) * n];
                for col in 0..k {
                    let mut s = 0.0_f64;
                    for i in 0..n {
                        s += co[i] * m_nk[i * k + col];
                    }
                    leak_sq += s * s;
                }
            }
            (leak_sq.sqrt()) / eff_frob.max(1e-18)
        };

        Ok((
            Self {
                out_dim,
                in_dim,
                n,
                c_mat,
                a_null,
            },
            leak,
        ))
    }

    /// Fold `base_bf16 + scale * (C @ A_null)` into BF16 using parallel CPU threads,
    /// returning `(merged_bf16, post_bf16_delta_frob_sq)`.
    fn fold_into_bf16_parallel(&self, base_bf16: &[u16], scale: f64) -> (Vec<u16>, f64) {
        if self.is_empty() || scale == 0.0 {
            return (base_bf16.to_vec(), 0.0);
        }
        let out_dim = self.out_dim;
        let in_dim = self.in_dim;
        let n = self.n;
        let num_threads = std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(4)
            .min(20)
            .min(out_dim.max(1));
        let rows_per_thread = out_dim.div_ceil(num_threads);
        let mut merged = vec![0u16; out_dim * in_dim];
        let mut dsq_parts = vec![0.0_f64; num_threads];

        std::thread::scope(|s| {
            let mut rem_merged = merged.as_mut_slice();
            let mut rem_dsq = dsq_parts.as_mut_slice();
            for t in 0..num_threads {
                let r0 = t * rows_per_thread;
                if r0 >= out_dim {
                    break;
                }
                let r1 = (r0 + rows_per_thread).min(out_dim);
                let chunk_elems = (r1 - r0) * in_dim;
                let (dst_chunk, rest_m) = rem_merged.split_at_mut(chunk_elems);
                rem_merged = rest_m;
                let (dsq_slot, rest_d) = rem_dsq.split_at_mut(1);
                rem_dsq = rest_d;
                let c_mat = &self.c_mat;
                let a_null = &self.a_null;
                s.spawn(move || {
                    let mut local_dsq = 0.0_f64;
                    let mut row_acc = vec![0.0_f64; in_dim];
                    for o in r0..r1 {
                        row_acc.fill(0.0);
                        let co = &c_mat[o * n..(o + 1) * n];
                        for i in 0..n {
                            let ci = scale * co[i];
                            if ci.abs() < 1e-16 {
                                continue;
                            }
                            let ai = &a_null[i * in_dim..(i + 1) * in_dim];
                            for d in 0..in_dim {
                                row_acc[d] += ci * ai[d];
                            }
                        }
                        let base_row = &base_bf16[o * in_dim..(o + 1) * in_dim];
                        let out_row = &mut dst_chunk[(o - r0) * in_dim..(o - r0 + 1) * in_dim];
                        for d in 0..in_dim {
                            let old_v = bf16_to_f32_scalar(base_row[d]);
                            let new_u = f32_to_bf16_rne(old_v + row_acc[d] as f32);
                            let diff = (bf16_to_f32_scalar(new_u) - old_v) as f64;
                            local_dsq += diff * diff;
                            out_row[d] = new_u;
                        }
                    }
                    dsq_slot[0] = local_dsq;
                });
            }
        });

        let tot_dsq: f64 = dsq_parts.into_iter().sum();
        (merged, tot_dsq)
    }
}

// ============================================================================
// Pure-Rust CPU Reference Forward + Backward for Upper Qwen3 Blocks
// ============================================================================

fn cpu_bf16_linear_nt(a: &[f32], w_bf16: &[u16], m: usize, n: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; m * n];
    for r in 0..m {
        let a_row = &a[r * k..(r + 1) * k];
        for c in 0..n {
            let w_row = &w_bf16[c * k..(c + 1) * k];
            let mut sum = 0.0_f32;
            for p in 0..k {
                sum += a_row[p] * bf16_to_f32_scalar(w_row[p]);
            }
            out[r * n + c] = sum;
        }
    }
    out
}

fn cpu_bf16_linear_nn(dy: &[f32], w_bf16: &[u16], m: usize, n: usize, k: usize) -> Vec<f32> {
    // dy [m, n] @ w [n, k] -> [m, k]
    let mut dx = vec![0.0_f32; m * k];
    for r in 0..m {
        let dy_row = &dy[r * n..(r + 1) * n];
        let dx_row = &mut dx[r * k..(r + 1) * k];
        for c in 0..n {
            let g = dy_row[c];
            if g == 0.0 {
                continue;
            }
            let w_row = &w_bf16[c * k..(c + 1) * k];
            for p in 0..k {
                dx_row[p] += g * bf16_to_f32_scalar(w_row[p]);
            }
        }
    }
    dx
}

fn cpu_lora_fwd_add(x: &[f32], pair: &LoraPair, scale: f32, t: usize, y: &mut [f32]) -> Vec<f32> {
    let r = pair.rank;
    let k = pair.in_dim;
    let n = pair.out_dim;
    let mut h = vec![0.0_f32; t * r];
    for step in 0..t {
        let xr = &x[step * k..(step + 1) * k];
        for ri in 0..r {
            let ar = &pair.a[ri * k..(ri + 1) * k];
            let mut dot = 0.0_f32;
            for p in 0..k {
                dot += xr[p] * ar[p];
            }
            h[step * r + ri] = dot;
        }
        let hr = &h[step * r..(step + 1) * r];
        let yr = &mut y[step * n..(step + 1) * n];
        for o in 0..n {
            let br = &pair.b[o * r..(o + 1) * r];
            let mut dot = 0.0_f32;
            for ri in 0..r {
                dot += hr[ri] * br[ri];
            }
            yr[o] += scale * dot;
        }
    }
    h
}

fn cpu_lora_bwd_accum(
    x: &[f32],
    h: &[f32],
    dy: &[f32],
    pair: &mut LoraPair,
    scale: f32,
    t: usize,
    dx: &mut [f32],
) {
    let r = pair.rank;
    let k = pair.in_dim;
    let n = pair.out_dim;
    let mut dh = vec![0.0_f32; t * r];
    for step in 0..t {
        let dyr = &dy[step * n..(step + 1) * n];
        let hr = &h[step * r..(step + 1) * r];
        let dhr = &mut dh[step * r..(step + 1) * r];
        for o in 0..n {
            let g = dyr[o] * scale;
            let br = &pair.b[o * r..(o + 1) * r];
            let gbr = &mut pair.grad_b[o * r..(o + 1) * r];
            for ri in 0..r {
                gbr[ri] += g * hr[ri];
                dhr[ri] += g * br[ri];
            }
        }
        let xr = &x[step * k..(step + 1) * k];
        let dxr = &mut dx[step * k..(step + 1) * k];
        for ri in 0..r {
            let dhv = dhr[ri];
            let ar = &pair.a[ri * k..(ri + 1) * k];
            let gar = &mut pair.grad_a[ri * k..(ri + 1) * k];
            for p in 0..k {
                gar[p] += dhv * xr[p];
                dxr[p] += dhv * ar[p];
            }
        }
    }
}

fn cpu_rmsnorm_bwd(
    x: &[f32],
    dy: &[f32],
    w: &[f32],
    dx: &mut [f32],
    add_to_dx: bool,
    rows: usize,
    dim: usize,
    eps: f32,
) {
    for r in 0..rows {
        let base = r * dim;
        let mut sum_sq = 0.0_f32;
        for j in 0..dim {
            let v = x[base + j];
            sum_sq += v * v;
        }
        let inv = 1.0_f32 / (sum_sq / (dim as f32) + eps).sqrt();
        let mut sgx = 0.0_f32;
        for j in 0..dim {
            let xhat = x[base + j] * inv;
            let g = dy[base + j] * w[j];
            sgx += g * xhat;
        }
        let mean_gx = sgx / (dim as f32);
        for j in 0..dim {
            let xhat = x[base + j] * inv;
            let g = dy[base + j] * w[j];
            let d = inv * (g - xhat * mean_gx);
            if add_to_dx {
                dx[base + j] += d;
            } else {
                dx[base + j] = d;
            }
        }
    }
}

fn cpu_rope_neox_fwd(
    x: &[f32],
    t: usize,
    num_heads: usize,
    head_dim: usize,
    theta: f32,
) -> Vec<f32> {
    let mut out = vec![0.0_f32; x.len()];
    let half = head_dim / 2;
    for step in 0..t {
        for h in 0..num_heads {
            let base = (step * num_heads + h) * head_dim;
            for p in 0..half {
                let inv_freq = theta.powf(-2.0 * (p as f32) / (head_dim as f32));
                let ang = (step as f32) * inv_freq;
                let c = ang.cos();
                let s = ang.sin();
                let x0 = x[base + p];
                let x1 = x[base + half + p];
                out[base + p] = x0 * c - x1 * s;
                out[base + half + p] = x1 * c + x0 * s;
            }
        }
    }
    out
}

fn cpu_rope_neox_bwd(
    dy: &[f32],
    t: usize,
    num_heads: usize,
    head_dim: usize,
    theta: f32,
) -> Vec<f32> {
    let mut dx = vec![0.0_f32; dy.len()];
    let half = head_dim / 2;
    for step in 0..t {
        for h in 0..num_heads {
            let base = (step * num_heads + h) * head_dim;
            for p in 0..half {
                let inv_freq = theta.powf(-2.0 * (p as f32) / (head_dim as f32));
                let ang = (step as f32) * inv_freq;
                let c = ang.cos();
                let s = ang.sin();
                let dy0 = dy[base + p];
                let dy1 = dy[base + half + p];
                dx[base + p] = dy0 * c + dy1 * s;
                dx[base + half + p] = -dy0 * s + dy1 * c;
            }
        }
    }
    dx
}

struct CpuQwen3LayerCache {
    x_in: Vec<f32>,
    q_raw: Vec<f32>,
    k_raw: Vec<f32>,
    v: Vec<f32>,
    q_rot: Vec<f32>,
    k_rot: Vec<f32>,
    attn_out: Vec<f32>,
    lse: Vec<f32>,
    h_lora_o: Vec<f32>,
    x_mid: Vec<f32>,
    n2: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    sw: Vec<f32>,
    h_lora_gate: Vec<f32>,
    h_lora_up: Vec<f32>,
    h_lora_down: Vec<f32>,
}

struct Qwen3VjpSink<'a> {
    /// Callback `(rel, attn_out [T, q_dim], dx_mid [T, D], n2 [T, D], dgate [T, I], dup [T, I], sw [T, I], dx_out [T, D])`
    on_layer: &'a mut dyn FnMut(usize, &[f32], &[f32], &[f32], &[f32], &[f32], &[f32], &[f32]),
    /// Callback `(h_masked [M, D], dlogits [M, V], targets [M])`
    on_lm_head: &'a mut dyn FnMut(&[f32], &[f32], &[u32]),
}

#[allow(clippy::too_many_arguments)]
fn forward_backward_upper_cpu(
    model: &ResidentQwen3Encoder,
    sample: &Qwen3CachedPrefixSample,
    mut adapters: Option<&mut Qwen3DeepLoraAdapters>,
    layer_start: usize,
    layer_end: usize,
    compute_backward: bool,
    mut vjp_sink: Option<Qwen3VjpSink<'_>>,
) -> Result<f64, String> {
    let cpu_layers = model
        .cpu_layers_ref()
        .ok_or_else(|| "Qwen3 CPU layers not present".to_string())?;
    let lm_head = model
        .cpu_lm_head_ref()
        .ok_or_else(|| "Qwen3 CPU lm_head not loaded".to_string())?;
    let t = sample.seq_len;
    let m = sample.mask_positions.len();
    if m == 0 {
        return Ok(0.0);
    }
    let d = model.config.d_model;
    let nh = model.config.num_heads;
    let nkv = model.config.num_kv_heads;
    let hd = model.config.head_dim;
    let q_dim = nh * hd;
    let kv_dim = nkv * hd;
    let inter = model.config.intermediate_dim;
    let vocab = model.config.vocab_size;
    let eps = model.config.eps;
    let theta = model.config.rope_theta;
    let attn_scale = 1.0_f32 / (hd as f32).sqrt();
    let group = nh / nkv;
    let num_upper = layer_end - layer_start + 1;
    let lora_scale = adapters.as_ref().map_or(0.0_f32, |a| a.scaling());

    let mut caches = Vec::with_capacity(if compute_backward { num_upper } else { 0 });
    let mut curr = sample.x_in.clone();

    for rel in 0..num_upper {
        let layer = &cpu_layers[layer_start + rel];
        let x_in = curr.clone();
        let mut n1 = vec![0.0_f32; t * d];
        qwen3_rmsnorm_cpu(&x_in, &layer.input_layernorm, &mut n1, t, d, eps)
            .map_err(|e| e.to_string())?;

        let q_raw = cpu_bf16_linear_nt(&n1, &layer.q_proj, t, q_dim, d);
        let k_raw = cpu_bf16_linear_nt(&n1, &layer.k_proj, t, kv_dim, d);
        let v = cpu_bf16_linear_nt(&n1, &layer.v_proj, t, kv_dim, d);

        let mut q_norm = vec![0.0_f32; q_raw.len()];
        let mut k_norm = vec![0.0_f32; k_raw.len()];
        qwen3_rmsnorm_cpu(&q_raw, &layer.q_norm, &mut q_norm, t * nh, hd, eps)
            .map_err(|e| e.to_string())?;
        qwen3_rmsnorm_cpu(&k_raw, &layer.k_norm, &mut k_norm, t * nkv, hd, eps)
            .map_err(|e| e.to_string())?;

        let q_rot = cpu_rope_neox_fwd(&q_norm, t, nh, hd, theta);
        let k_rot = cpu_rope_neox_fwd(&k_norm, t, nkv, hd, theta);

        let mut attn_out = vec![0.0_f32; t * q_dim];
        let mut lse = vec![0.0_f32; nh * t];
        for h in 0..nh {
            let kv_h = h / group;
            for i in 0..t {
                let q_off = i * q_dim + h * hd;
                let mut scores = Vec::with_capacity(i + 1);
                let mut max_s = f32::NEG_INFINITY;
                for j in 0..=i {
                    let k_off = j * kv_dim + kv_h * hd;
                    let mut dot = 0.0_f32;
                    for dd in 0..hd {
                        dot += q_rot[q_off + dd] * k_rot[k_off + dd];
                    }
                    let s = dot * attn_scale;
                    max_s = max_s.max(s);
                    scores.push(s);
                }
                let mut sum_e = 0.0_f32;
                let mut ws = Vec::with_capacity(i + 1);
                for s in scores {
                    let w = (s - max_s).exp();
                    sum_e += w;
                    ws.push(w);
                }
                lse[h * t + i] = max_s + sum_e.max(1e-12).ln();
                let inv = 1.0_f32 / sum_e.max(1e-12);
                for (j, w) in ws.into_iter().enumerate() {
                    let v_off = j * kv_dim + kv_h * hd;
                    let nw = w * inv;
                    for dd in 0..hd {
                        attn_out[q_off + dd] += nw * v[v_off + dd];
                    }
                }
            }
        }

        let mut o_out = cpu_bf16_linear_nt(&attn_out, &layer.o_proj, t, d, q_dim);
        let h_lora_o = if let Some(ad) = adapters.as_ref() {
            cpu_lora_fwd_add(&attn_out, &ad.layers[rel].o_proj, lora_scale, t, &mut o_out)
        } else {
            Vec::new()
        };

        let mut x_mid = vec![0.0_f32; t * d];
        for i in 0..(t * d) {
            x_mid[i] = x_in[i] + o_out[i];
        }

        let mut n2 = vec![0.0_f32; t * d];
        qwen3_rmsnorm_cpu(&x_mid, &layer.post_attention_layernorm, &mut n2, t, d, eps)
            .map_err(|e| e.to_string())?;

        let mut gate = cpu_bf16_linear_nt(&n2, &layer.gate_proj, t, inter, d);
        let h_lora_gate = if let Some(ad) = adapters.as_ref() {
            cpu_lora_fwd_add(&n2, &ad.layers[rel].gate_proj, lora_scale, t, &mut gate)
        } else {
            Vec::new()
        };
        let mut up = cpu_bf16_linear_nt(&n2, &layer.up_proj, t, inter, d);
        let h_lora_up = if let Some(ad) = adapters.as_ref() {
            cpu_lora_fwd_add(&n2, &ad.layers[rel].up_proj, lora_scale, t, &mut up)
        } else {
            Vec::new()
        };

        let mut sw = vec![0.0_f32; t * inter];
        qwen3_swiglu_cpu(&gate, &up, &mut sw).map_err(|e| e.to_string())?;

        let mut down = cpu_bf16_linear_nt(&sw, &layer.down_proj, t, d, inter);
        let h_lora_down = if let Some(ad) = adapters.as_ref() {
            cpu_lora_fwd_add(&sw, &ad.layers[rel].down_proj, lora_scale, t, &mut down)
        } else {
            Vec::new()
        };

        for i in 0..(t * d) {
            curr[i] = x_mid[i] + down[i];
        }

        if compute_backward {
            caches.push(CpuQwen3LayerCache {
                x_in,
                q_raw,
                k_raw,
                v,
                q_rot,
                k_rot,
                attn_out,
                lse,
                h_lora_o,
                x_mid,
                n2,
                gate,
                up,
                sw,
                h_lora_gate,
                h_lora_up,
                h_lora_down,
            });
        }
    }

    // Final RMSNorm + masked lm_head + cross-entropy
    let mut h_final = vec![0.0_f32; t * d];
    qwen3_rmsnorm_cpu(&curr, model.final_norm_weight(), &mut h_final, t, d, eps)
        .map_err(|e| e.to_string())?;

    let mut h_masked = vec![0.0_f32; m * d];
    for (mi, &pos) in sample.mask_positions.iter().enumerate() {
        h_masked[mi * d..(mi + 1) * d].copy_from_slice(&h_final[pos * d..(pos + 1) * d]);
    }
    let mut logits = cpu_bf16_linear_nt(&h_masked, lm_head, m, vocab, d);
    let mut loss_sum = 0.0_f64;
    let inv_m = 1.0_f64 / (m as f64);
    for mi in 0..m {
        let row = &mut logits[mi * vocab..(mi + 1) * vocab];
        let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum_e: f64 = row.iter().map(|&v| ((v - max_v) as f64).exp()).sum();
        let lse = (max_v as f64) + sum_e.ln();
        let tgt = sample.targets[mi] as usize;
        loss_sum += lse - (row[tgt] as f64);
        if compute_backward {
            for (v_idx, slot) in row.iter_mut().enumerate() {
                let p = ((*slot as f64) - lse).exp();
                let target_ind = if v_idx == tgt { 1.0 } else { 0.0 };
                *slot = ((p - target_ind) * inv_m) as f32;
            }
        }
    }
    let mean_loss = loss_sum * inv_m;
    if !compute_backward {
        return Ok(mean_loss);
    }

    if let Some(sink) = vjp_sink.as_mut() {
        (sink.on_lm_head)(&h_masked, &logits, &sample.targets);
    }

    let dh_masked = cpu_bf16_linear_nn(&logits, lm_head, m, vocab, d);
    let mut dh_final = vec![0.0_f32; t * d];
    for (mi, &pos) in sample.mask_positions.iter().enumerate() {
        dh_final[pos * d..(pos + 1) * d].copy_from_slice(&dh_masked[mi * d..(mi + 1) * d]);
    }
    let mut dx = vec![0.0_f32; t * d];
    cpu_rmsnorm_bwd(
        &curr,
        &dh_final,
        model.final_norm_weight(),
        &mut dx,
        false,
        t,
        d,
        eps,
    );

    // Reverse sweep L_end -> L_start
    for rel in (0..num_upper).rev() {
        let layer = &cpu_layers[layer_start + rel];
        let cache = &caches[rel];
        let dx_out = dx.clone();

        // down_proj backward
        let mut dsw = cpu_bf16_linear_nn(&dx_out, &layer.down_proj, t, d, inter);
        if let Some(ad) = adapters.as_deref_mut() {
            cpu_lora_bwd_accum(
                &cache.sw,
                &cache.h_lora_down,
                &dx_out,
                &mut ad.layers[rel].down_proj,
                lora_scale,
                t,
                &mut dsw,
            );
        }

        // SwiGLU backward
        let mut dgate = vec![0.0_f32; t * inter];
        let mut dup = vec![0.0_f32; t * inter];
        for i in 0..(t * inter) {
            let g = cache.gate[i];
            let u = cache.up[i];
            let dy = dsw[i];
            let sig = if g >= 0.0 {
                1.0 / (1.0 + (-g).exp())
            } else {
                let eg = g.exp();
                eg / (1.0 + eg)
            };
            dup[i] = dy * (g * sig);
            dgate[i] = dy * u * sig * (1.0 + g * (1.0 - sig));
        }

        // gate_proj & up_proj backward
        let mut dn2 = cpu_bf16_linear_nn(&dgate, &layer.gate_proj, t, inter, d);
        let dn2_up = cpu_bf16_linear_nn(&dup, &layer.up_proj, t, inter, d);
        for i in 0..(t * d) {
            dn2[i] += dn2_up[i];
        }
        if let Some(ad) = adapters.as_deref_mut() {
            cpu_lora_bwd_accum(
                &cache.n2,
                &cache.h_lora_gate,
                &dgate,
                &mut ad.layers[rel].gate_proj,
                lora_scale,
                t,
                &mut dn2,
            );
            cpu_lora_bwd_accum(
                &cache.n2,
                &cache.h_lora_up,
                &dup,
                &mut ad.layers[rel].up_proj,
                lora_scale,
                t,
                &mut dn2,
            );
        }

        // post_attention_layernorm backward + residual add -> dx_mid
        let mut dx_mid = dx_out.clone();
        cpu_rmsnorm_bwd(
            &cache.x_mid,
            &dn2,
            &layer.post_attention_layernorm,
            &mut dx_mid,
            true,
            t,
            d,
            eps,
        );

        if let Some(sink) = vjp_sink.as_mut() {
            (sink.on_layer)(
                rel,
                &cache.attn_out,
                &dx_mid,
                &cache.n2,
                &dgate,
                &dup,
                &cache.sw,
                &dx_out,
            );
        }

        // o_proj backward
        let mut dattn = cpu_bf16_linear_nn(&dx_mid, &layer.o_proj, t, d, q_dim);
        if let Some(ad) = adapters.as_deref_mut() {
            cpu_lora_bwd_accum(
                &cache.attn_out,
                &cache.h_lora_o,
                &dx_mid,
                &mut ad.layers[rel].o_proj,
                lora_scale,
                t,
                &mut dattn,
            );
        }

        // Causal GQA attention backward
        let mut dq_rot = vec![0.0_f32; t * q_dim];
        let mut dk_rot = vec![0.0_f32; t * kv_dim];
        let mut dv = vec![0.0_f32; t * kv_dim];
        for h in 0..nh {
            let kv_h = h / group;
            for i in 0..t {
                let q_off = i * q_dim + h * hd;
                let mut d_row = 0.0_f32;
                for dd in 0..hd {
                    d_row += dattn[q_off + dd] * cache.attn_out[q_off + dd];
                }
                let lse_hi = cache.lse[h * t + i];
                for j in 0..=i {
                    let k_off = j * kv_dim + kv_h * hd;
                    let mut dot_qk = 0.0_f32;
                    let mut dp = 0.0_f32;
                    for dd in 0..hd {
                        dot_qk += cache.q_rot[q_off + dd] * cache.k_rot[k_off + dd];
                        dp += dattn[q_off + dd] * cache.v[k_off + dd];
                    }
                    let p = (dot_qk * attn_scale - lse_hi).exp();
                    let ds = p * (dp - d_row);
                    let ds_sc = attn_scale * ds;
                    for dd in 0..hd {
                        dq_rot[q_off + dd] += ds_sc * cache.k_rot[k_off + dd];
                        dk_rot[k_off + dd] += ds_sc * cache.q_rot[q_off + dd];
                        dv[k_off + dd] += p * dattn[q_off + dd];
                    }
                }
            }
        }

        // Inverse NeoX RoPE backward
        let dq_norm = cpu_rope_neox_bwd(&dq_rot, t, nh, hd, theta);
        let dk_norm = cpu_rope_neox_bwd(&dk_rot, t, nkv, hd, theta);

        // Per-head Q/K RMSNorm backward
        let mut dq_raw = vec![0.0_f32; t * q_dim];
        let mut dk_raw = vec![0.0_f32; t * kv_dim];
        cpu_rmsnorm_bwd(&cache.q_raw, &dq_norm, &layer.q_norm, &mut dq_raw, false, t * nh, hd, eps);
        cpu_rmsnorm_bwd(&cache.k_raw, &dk_norm, &layer.k_norm, &mut dk_raw, false, t * nkv, hd, eps);

        // QKV projection backward
        let dn1_q = cpu_bf16_linear_nn(&dq_raw, &layer.q_proj, t, q_dim, d);
        let dn1_k = cpu_bf16_linear_nn(&dk_raw, &layer.k_proj, t, kv_dim, d);
        let dn1_v = cpu_bf16_linear_nn(&dv, &layer.v_proj, t, kv_dim, d);
        let mut dn1 = vec![0.0_f32; t * d];
        for i in 0..(t * d) {
            dn1[i] = dn1_q[i] + dn1_k[i] + dn1_v[i];
        }

        // input_layernorm backward + residual add -> dx_in
        dx = dx_mid;
        cpu_rmsnorm_bwd(
            &cache.x_in,
            &dn1,
            &layer.input_layernorm,
            &mut dx,
            true,
            t,
            d,
            eps,
        );
    }

    Ok(mean_loss)
}

// ============================================================================
// GPU-Resident Workspace for Exact Forward + Backward on Upper Qwen3 Blocks
// ============================================================================

struct GpuQwen3LayerActs {
    x_in: CudaBuf<f32>,
    n1: CudaBuf<f32>,
    q_raw: CudaBuf<f32>,
    k_raw: CudaBuf<f32>,
    v: CudaBuf<f32>,
    q_rot: CudaBuf<f32>,
    k_rot: CudaBuf<f32>,
    attn_out: CudaBuf<f32>,
    lse: CudaBuf<f32>,
    x_mid: CudaBuf<f32>,
    n2: CudaBuf<f32>,
    gate: CudaBuf<f32>,
    up: CudaBuf<f32>,
    sw: CudaBuf<f32>,
    h_lora_o: CudaBuf<f32>,
    h_lora_gate: CudaBuf<f32>,
    h_lora_up: CudaBuf<f32>,
    h_lora_down: CudaBuf<f32>,
}

struct GpuQwen3DeepWorkspace {
    ctx: Arc<CudaContext>,
    cublas: Arc<CublasHandle>,
    kmod: DeepQwen3CudaModule,
    cap_t: usize,
    cap_m: usize,
    m_chunk: usize,
    vocab_chunk: usize,
    layers: Vec<GpuQwen3LayerActs>,
    // Shared scratch buffers
    d_w_f32: CudaBuf<f32>,
    d_curr: CudaBuf<f32>,
    d_h_final: CudaBuf<f32>,
    d_qkv: CudaBuf<f32>,
    d_q_norm: CudaBuf<f32>,
    d_k_norm: CudaBuf<f32>,
    d_proj: CudaBuf<f32>,
    d_gate_up: CudaBuf<f32>,
    // Backward scratch
    d_dx: CudaBuf<f32>,
    d_dx_mid: CudaBuf<f32>,
    d_dsw: CudaBuf<f32>,
    d_dgate: CudaBuf<f32>,
    d_dup: CudaBuf<f32>,
    d_dn: CudaBuf<f32>,
    d_dattn: CudaBuf<f32>,
    d_drow: CudaBuf<f32>,
    d_dq_rot: CudaBuf<f32>,
    d_dk_rot: CudaBuf<f32>,
    d_dv: CudaBuf<f32>,
    d_dq_raw: CudaBuf<f32>,
    d_dk_raw: CudaBuf<f32>,
    // LoRA device scratch
    d_a: CudaBuf<f32>,
    d_b: CudaBuf<f32>,
    d_grad_a: CudaBuf<f32>,
    d_grad_b: CudaBuf<f32>,
    d_dh_lora: CudaBuf<f32>,
    d_t_scratch: CudaBuf<f32>,
    // LM head / CE scratch
    d_mask_idx: CudaBuf<i32>,
    d_targets: CudaBuf<i32>,
    d_h_masked: CudaBuf<f32>,
    d_dh_masked: CudaBuf<f32>,
    d_dh_final: CudaBuf<f32>,
    d_logits_chunk: CudaBuf<f32>,
    d_logits_slab: CudaBuf<f32>,
    d_losses: CudaBuf<f32>,
}

impl GpuQwen3DeepWorkspace {
    fn new(
        model: &ResidentQwen3Encoder,
        num_upper: usize,
        cap_t: usize,
        cap_m: usize,
        lora_rank: usize,
    ) -> Result<Self, CudaError> {
        let ctx = model
            .engine()
            .cuda_context()
            .cloned()
            .ok_or_else(|| CudaError::Unavailable("CUDA context missing".into()))?;
        let cublas = model
            .engine()
            .cublas()
            .cloned()
            .ok_or_else(|| CudaError::Unavailable("cuBLAS handle missing".into()))?;
        let kmod = DeepQwen3CudaModule::load(&ctx)?;

        let d = model.config.d_model;
        let nh = model.config.num_heads;
        let nkv = model.config.num_kv_heads;
        let hd = model.config.head_dim;
        let q_dim = nh * hd;
        let kv_dim = nkv * hd;
        let inter = model.config.intermediate_dim;
        let vocab = model.config.vocab_size;

        let cap_t = cap_t.max(1);
        let cap_m = cap_m.max(1);
        let r = lora_rank.max(1);
        let m_chunk = cap_m.min(64).max(1);
        let vocab_chunk = vocab.min(16384).max(1);

        let max_w_elems = (2 * inter * d)
            .max((q_dim + 2 * kv_dim) * d)
            .max(vocab_chunk * d)
            .max(d * q_dim);

        let mut layers = Vec::with_capacity(num_upper);
        for _ in 0..num_upper {
            layers.push(GpuQwen3LayerActs {
                x_in: CudaBuf::alloc(&ctx, cap_t * d)?,
                n1: CudaBuf::alloc(&ctx, cap_t * d)?,
                q_raw: CudaBuf::alloc(&ctx, cap_t * q_dim)?,
                k_raw: CudaBuf::alloc(&ctx, cap_t * kv_dim)?,
                v: CudaBuf::alloc(&ctx, cap_t * kv_dim)?,
                q_rot: CudaBuf::alloc(&ctx, cap_t * q_dim)?,
                k_rot: CudaBuf::alloc(&ctx, cap_t * kv_dim)?,
                attn_out: CudaBuf::alloc(&ctx, cap_t * q_dim)?,
                lse: CudaBuf::alloc(&ctx, nh * cap_t)?,
                x_mid: CudaBuf::alloc(&ctx, cap_t * d)?,
                n2: CudaBuf::alloc(&ctx, cap_t * d)?,
                gate: CudaBuf::alloc(&ctx, cap_t * inter)?,
                up: CudaBuf::alloc(&ctx, cap_t * inter)?,
                sw: CudaBuf::alloc(&ctx, cap_t * inter)?,
                h_lora_o: CudaBuf::alloc(&ctx, cap_t * r)?,
                h_lora_gate: CudaBuf::alloc(&ctx, cap_t * r)?,
                h_lora_up: CudaBuf::alloc(&ctx, cap_t * r)?,
                h_lora_down: CudaBuf::alloc(&ctx, cap_t * r)?,
            });
        }

        let max_lora_dim = d.max(q_dim).max(inter);
        Ok(Self {
            ctx: Arc::clone(&ctx),
            cublas,
            kmod,
            cap_t,
            cap_m,
            m_chunk,
            vocab_chunk,
            layers,
            d_w_f32: CudaBuf::alloc(&ctx, max_w_elems)?,
            d_curr: CudaBuf::alloc(&ctx, cap_t * d)?,
            d_h_final: CudaBuf::alloc(&ctx, cap_t * d)?,
            d_qkv: CudaBuf::alloc(&ctx, cap_t * (q_dim + 2 * kv_dim))?,
            d_q_norm: CudaBuf::alloc(&ctx, cap_t * q_dim)?,
            d_k_norm: CudaBuf::alloc(&ctx, cap_t * kv_dim)?,
            d_proj: CudaBuf::alloc(&ctx, cap_t * d)?,
            d_gate_up: CudaBuf::alloc(&ctx, cap_t * 2 * inter)?,
            d_dx: CudaBuf::alloc(&ctx, cap_t * d)?,
            d_dx_mid: CudaBuf::alloc(&ctx, cap_t * d)?,
            d_dsw: CudaBuf::alloc(&ctx, cap_t * inter)?,
            d_dgate: CudaBuf::alloc(&ctx, cap_t * inter)?,
            d_dup: CudaBuf::alloc(&ctx, cap_t * inter)?,
            d_dn: CudaBuf::alloc(&ctx, cap_t * d)?,
            d_dattn: CudaBuf::alloc(&ctx, cap_t * q_dim)?,
            d_drow: CudaBuf::alloc(&ctx, nh * cap_t)?,
            d_dq_rot: CudaBuf::alloc(&ctx, cap_t * q_dim)?,
            d_dk_rot: CudaBuf::alloc(&ctx, cap_t * kv_dim)?,
            d_dv: CudaBuf::alloc(&ctx, cap_t * kv_dim)?,
            d_dq_raw: CudaBuf::alloc(&ctx, cap_t * q_dim)?,
            d_dk_raw: CudaBuf::alloc(&ctx, cap_t * kv_dim)?,
            d_a: CudaBuf::alloc(&ctx, r * max_lora_dim)?,
            d_b: CudaBuf::alloc(&ctx, max_lora_dim * r)?,
            d_grad_a: CudaBuf::alloc(&ctx, r * max_lora_dim)?,
            d_grad_b: CudaBuf::alloc(&ctx, max_lora_dim * r)?,
            d_dh_lora: CudaBuf::alloc(&ctx, cap_t * r)?,
            d_t_scratch: CudaBuf::alloc(&ctx, cap_t * max_lora_dim)?,
            d_mask_idx: CudaBuf::alloc_i32(&ctx, cap_m)?,
            d_targets: CudaBuf::alloc_i32(&ctx, m_chunk)?,
            d_h_masked: CudaBuf::alloc(&ctx, cap_m * d)?,
            d_dh_masked: CudaBuf::alloc(&ctx, cap_m * d)?,
            d_dh_final: CudaBuf::alloc(&ctx, cap_t * d)?,
            d_logits_chunk: CudaBuf::alloc(&ctx, m_chunk * vocab)?,
            d_logits_slab: CudaBuf::alloc(&ctx, m_chunk * vocab_chunk)?,
            d_losses: CudaBuf::alloc(&ctx, 2 * m_chunk)?,
        })
    }

    fn unpack_bf16_slice(
        &mut self,
        src: &CudaBuf<u16>,
        src_offset: usize,
        count: usize,
    ) -> Result<(), CudaError> {
        let block = 256u32;
        let grid = (count as u32).div_ceil(block).max(1);
        let mut s_p = src.as_dptr();
        let mut d_p = self.d_w_f32.as_dptr();
        let mut off_u64 = src_offset as u64;
        let mut cnt_i = count as i32;
        let mut args: [*mut c_void; 4] = [
            &mut s_p as *mut _ as *mut c_void,
            &mut d_p as *mut _ as *mut c_void,
            &mut off_u64 as *mut _ as *mut c_void,
            &mut cnt_i as *mut _ as *mut c_void,
        ];
        unsafe {
            self.kmod
                .launch_async("dq_bf16_to_f32_slice", (grid, 1, 1), (block, 1, 1), &mut args)
        }
    }

    fn zero_buf(kmod: &DeepQwen3CudaModule, buf: &mut CudaBuf<f32>, n: usize) -> Result<(), CudaError> {
        let block = 256u32;
        let grid = (n as u32).div_ceil(block).max(1);
        let mut p = buf.as_dptr();
        let mut n_i = n as i32;
        let mut args: [*mut c_void; 2] = [
            &mut p as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
        ];
        unsafe { kmod.launch_async("dq_zero_f32", (grid, 1, 1), (block, 1, 1), &mut args) }
    }

    fn add_scaled(
        kmod: &DeepQwen3CudaModule,
        y: &mut CudaBuf<f32>,
        x: &CudaBuf<f32>,
        alpha: f32,
        n: usize,
    ) -> Result<(), CudaError> {
        let block = 256u32;
        let grid = (n as u32).div_ceil(block).max(1);
        let mut y_p = y.as_dptr();
        let mut x_p = x.as_dptr();
        let mut a_f = alpha;
        let mut n_i = n as i32;
        let mut args: [*mut c_void; 4] = [
            &mut y_p as *mut _ as *mut c_void,
            &mut x_p as *mut _ as *mut c_void,
            &mut a_f as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
        ];
        unsafe { kmod.launch_async("dq_add_scaled_f32", (grid, 1, 1), (block, 1, 1), &mut args) }
    }

    fn transpose_f32(
        kmod: &DeepQwen3CudaModule,
        src: &CudaBuf<f32>,
        dst: &mut CudaBuf<f32>,
        rows: usize,
        cols: usize,
    ) -> Result<(), CudaError> {
        let block = 256u32;
        let grid = ((rows * cols) as u32).div_ceil(block).max(1);
        let mut s_p = src.as_dptr();
        let mut d_p = dst.as_dptr();
        let mut r_i = rows as i32;
        let mut c_i = cols as i32;
        let mut args: [*mut c_void; 4] = [
            &mut s_p as *mut _ as *mut c_void,
            &mut d_p as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut c_i as *mut _ as *mut c_void,
        ];
        unsafe { kmod.launch_async("dq_transpose_f32", (grid, 1, 1), (block, 1, 1), &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    fn rmsnorm_fwd(
        kmod: &DeepQwen3CudaModule,
        x: &CudaBuf<f32>,
        w: &CudaBuf<f32>,
        out: &mut CudaBuf<f32>,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<(), CudaError> {
        let block = 256u32;
        let mut x_p = x.as_dptr();
        let mut w_p = w.as_dptr();
        let mut o_p = out.as_dptr();
        let mut r_i = rows as i32;
        let mut d_i = dim as i32;
        let mut e_f = eps;
        let mut args: [*mut c_void; 6] = [
            &mut x_p as *mut _ as *mut c_void,
            &mut w_p as *mut _ as *mut c_void,
            &mut o_p as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
            &mut e_f as *mut _ as *mut c_void,
        ];
        unsafe {
            kmod.launch_async(
                "dq_rmsnorm_fwd_f32",
                (rows as u32, 1, 1),
                (block, 1, 1),
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn rmsnorm_bwd(
        kmod: &DeepQwen3CudaModule,
        x: &CudaBuf<f32>,
        dy: &CudaBuf<f32>,
        w: &CudaBuf<f32>,
        dx: &mut CudaBuf<f32>,
        add_to_dx: bool,
        rows: usize,
        dim: usize,
        eps: f32,
    ) -> Result<(), CudaError> {
        let block = 256u32;
        let mut x_p = x.as_dptr();
        let mut dy_p = dy.as_dptr();
        let mut w_p = w.as_dptr();
        let mut dx_p = dx.as_dptr();
        let mut add_i = if add_to_dx { 1i32 } else { 0i32 };
        let mut r_i = rows as i32;
        let mut d_i = dim as i32;
        let mut e_f = eps;
        let mut args: [*mut c_void; 8] = [
            &mut x_p as *mut _ as *mut c_void,
            &mut dy_p as *mut _ as *mut c_void,
            &mut w_p as *mut _ as *mut c_void,
            &mut dx_p as *mut _ as *mut c_void,
            &mut add_i as *mut _ as *mut c_void,
            &mut r_i as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
            &mut e_f as *mut _ as *mut c_void,
        ];
        unsafe {
            kmod.launch_async(
                "dq_rmsnorm_bwd_f32",
                (rows as u32, 1, 1),
                (block, 1, 1),
                &mut args,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn lora_fwd_add_gpu(
        cublas: &CublasHandle,
        d_a: &mut CudaBuf<f32>,
        d_b: &mut CudaBuf<f32>,
        x: &CudaBuf<f32>,
        h_out: &mut CudaBuf<f32>,
        y: &mut CudaBuf<f32>,
        pair: &LoraPair,
        scale: f32,
        t: usize,
    ) -> Result<(), CudaError> {
        let r = pair.rank;
        let k = pair.in_dim;
        let n = pair.out_dim;
        d_a.copy_from_host_prefix(&pair.a)?;
        d_b.copy_from_host_prefix(&pair.b)?;
        // h = x [t, k] @ A [r, k]^T -> [t, r]
        cublas.sgemm_nt_row_major(t, r, k, 1.0, x, d_a, 0.0, h_out)?;
        // y += scale * h [t, r] @ B [n, r]^T -> [t, n]
        cublas.sgemm_nt_row_major(t, n, r, scale, h_out, d_b, 1.0, y)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn lora_bwd_accum_gpu(
        kmod: &DeepQwen3CudaModule,
        cublas: &CublasHandle,
        d_a: &mut CudaBuf<f32>,
        d_b: &mut CudaBuf<f32>,
        d_grad_a: &mut CudaBuf<f32>,
        d_grad_b: &mut CudaBuf<f32>,
        d_dh: &mut CudaBuf<f32>,
        d_t_scratch: &mut CudaBuf<f32>,
        x: &CudaBuf<f32>,
        h: &CudaBuf<f32>,
        dy: &CudaBuf<f32>,
        dx: &mut CudaBuf<f32>,
        pair: &mut LoraPair,
        scale: f32,
        t: usize,
    ) -> Result<(), CudaError> {
        let r = pair.rank;
        let k = pair.in_dim;
        let n = pair.out_dim;
        d_a.copy_from_host_prefix(&pair.a)?;
        d_b.copy_from_host_prefix(&pair.b)?;

        // grad_B = scale * dy^T [n, t] @ h [t, r] -> [n, r]
        Self::transpose_f32(kmod, dy, d_t_scratch, t, n)?;
        cublas.sgemm_row_major(n, r, t, scale, d_t_scratch, h, 0.0, d_grad_b)?;
        let mut gb_host = vec![0.0_f32; n * r];
        d_grad_b.copy_to_host_prefix(&mut gb_host)?;
        for i in 0..gb_host.len() {
            pair.grad_b[i] += gb_host[i];
        }

        // dh = scale * dy [t, n] @ B [n, r] -> [t, r]
        cublas.sgemm_row_major(t, r, n, scale, dy, d_b, 0.0, d_dh)?;

        // grad_A = dh^T [r, t] @ x [t, k] -> [r, k]
        Self::transpose_f32(kmod, d_dh, d_t_scratch, t, r)?;
        cublas.sgemm_row_major(r, k, t, 1.0, d_t_scratch, x, 0.0, d_grad_a)?;
        let mut ga_host = vec![0.0_f32; r * k];
        d_grad_a.copy_to_host_prefix(&mut ga_host)?;
        for i in 0..ga_host.len() {
            pair.grad_a[i] += ga_host[i];
        }

        // dx += dh [t, r] @ A [r, k] -> [t, k]
        cublas.sgemm_row_major(t, k, r, 1.0, d_dh, d_a, 1.0, dx)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_backward_sample_gpu(
        &mut self,
        model: &ResidentQwen3Encoder,
        sample: &Qwen3CachedPrefixSample,
        mut adapters: Option<&mut Qwen3DeepLoraAdapters>,
        layer_start: usize,
        layer_end: usize,
        compute_backward: bool,
        mut vjp_sink: Option<Qwen3VjpSink<'_>>,
    ) -> Result<f64, CudaError> {
        let gpu_layers = model
            .gpu_layers_ref()
            .ok_or_else(|| CudaError::Unavailable("Qwen3 GPU layers missing".into()))?;
        let gpu_lm_head = model
            .gpu_lm_head_ref()
            .ok_or_else(|| CudaError::Unavailable("Qwen3 GPU lm_head missing".into()))?;
        let gpu_fn_w = model
            .gpu_final_norm_ref()
            .ok_or_else(|| CudaError::Unavailable("Qwen3 GPU final_norm missing".into()))?;

        let t = sample.seq_len;
        let m = sample.mask_positions.len();
        if m == 0 {
            return Ok(0.0);
        }
        if t > self.cap_t || m > self.cap_m {
            return Err(CudaError::BufferMismatch {
                expected: self.cap_t,
                actual: t,
            });
        }
        let d = model.config.d_model;
        let nh = model.config.num_heads;
        let nkv = model.config.num_kv_heads;
        let hd = model.config.head_dim;
        let q_dim = nh * hd;
        let kv_dim = nkv * hd;
        let inter = model.config.intermediate_dim;
        let vocab = model.config.vocab_size;
        let eps = model.config.eps;
        let theta = model.config.rope_theta;
        let attn_scale = 1.0_f32 / (hd as f32).sqrt();
        let num_upper = layer_end - layer_start + 1;
        let lora_scale = adapters.as_ref().map_or(0.0_f32, |a| a.scaling());
        let block = 256u32;

        self.d_curr.copy_from_host_prefix(&sample.x_in)?;

        // Forward sweep L_start ..= L_end
        for rel in 0..num_upper {
            let layer = &gpu_layers[layer_start + rel];
            // Save x_in
            self.layers[rel].x_in.copy_from_device_range(0, &self.d_curr, 0, t * d)?;

            // 1. input_layernorm
            {
                let la = &mut self.layers[rel];
                Self::rmsnorm_fwd(
                    &self.kmod,
                    &la.x_in,
                    &layer.input_layernorm,
                    &mut la.n1,
                    t,
                    d,
                    eps,
                )?;
            }

            // 2. QKV linear + split
            let qkv_out = q_dim + 2 * kv_dim;
            self.unpack_bf16_slice(&layer.qkv_proj, 0, qkv_out * d)?;
            self.cublas.sgemm_nt_row_major(
                t,
                qkv_out,
                d,
                1.0,
                &self.layers[rel].n1,
                &self.d_w_f32,
                0.0,
                &mut self.d_qkv,
            )?;
            {
                let total = t * qkv_out;
                let mut qkv_p = self.d_qkv.as_dptr();
                let mut q_p = self.layers[rel].q_raw.as_dptr();
                let mut k_p = self.layers[rel].k_raw.as_dptr();
                let mut v_p = self.layers[rel].v.as_dptr();
                let mut t_i = t as i32;
                let mut qd_i = q_dim as i32;
                let mut kvd_i = kv_dim as i32;
                let mut args: [*mut c_void; 7] = [
                    &mut qkv_p as *mut _ as *mut c_void,
                    &mut q_p as *mut _ as *mut c_void,
                    &mut k_p as *mut _ as *mut c_void,
                    &mut v_p as *mut _ as *mut c_void,
                    &mut t_i as *mut _ as *mut c_void,
                    &mut qd_i as *mut _ as *mut c_void,
                    &mut kvd_i as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.kmod.launch_async(
                        "dq_split_qkv_f32",
                        ((total as u32).div_ceil(block).max(1), 1, 1),
                        (block, 1, 1),
                        &mut args,
                    )?;
                }
            }

            // 3. Per-head Q/K RMSNorm + NeoX RoPE
            Self::rmsnorm_fwd(
                &self.kmod,
                &self.layers[rel].q_raw,
                &layer.q_norm,
                &mut self.d_q_norm,
                t * nh,
                hd,
                eps,
            )?;
            Self::rmsnorm_fwd(
                &self.kmod,
                &self.layers[rel].k_raw,
                &layer.k_norm,
                &mut self.d_k_norm,
                t * nkv,
                hd,
                eps,
            )?;
            {
                let pairs_q = (t * nh * (hd / 2)) as u32;
                let mut x_p = self.d_q_norm.as_dptr();
                let mut o_p = self.layers[rel].q_rot.as_dptr();
                let mut t_i = t as i32;
                let mut nh_i = nh as i32;
                let mut hd_i = hd as i32;
                let mut th_f = theta;
                let mut args: [*mut c_void; 6] = [
                    &mut x_p as *mut _ as *mut c_void,
                    &mut o_p as *mut _ as *mut c_void,
                    &mut t_i as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut hd_i as *mut _ as *mut c_void,
                    &mut th_f as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.kmod.launch_async(
                        "dq_rope_neox_fwd_f32",
                        (pairs_q.div_ceil(block).max(1), 1, 1),
                        (block, 1, 1),
                        &mut args,
                    )?;
                }
            }
            {
                let pairs_k = (t * nkv * (hd / 2)) as u32;
                let mut x_p = self.d_k_norm.as_dptr();
                let mut o_p = self.layers[rel].k_rot.as_dptr();
                let mut t_i = t as i32;
                let mut nkv_i = nkv as i32;
                let mut hd_i = hd as i32;
                let mut th_f = theta;
                let mut args: [*mut c_void; 6] = [
                    &mut x_p as *mut _ as *mut c_void,
                    &mut o_p as *mut _ as *mut c_void,
                    &mut t_i as *mut _ as *mut c_void,
                    &mut nkv_i as *mut _ as *mut c_void,
                    &mut hd_i as *mut _ as *mut c_void,
                    &mut th_f as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.kmod.launch_async(
                        "dq_rope_neox_fwd_f32",
                        (pairs_k.div_ceil(block).max(1), 1, 1),
                        (block, 1, 1),
                        &mut args,
                    )?;
                }
            }

            // 4. Exact causal GQA attention saving O & lse
            {
                let mut q_p = self.layers[rel].q_rot.as_dptr();
                let mut k_p = self.layers[rel].k_rot.as_dptr();
                let mut v_p = self.layers[rel].v.as_dptr();
                let mut o_p = self.layers[rel].attn_out.as_dptr();
                let mut lse_p = self.layers[rel].lse.as_dptr();
                let mut t_i = t as i32;
                let mut nh_i = nh as i32;
                let mut nkv_i = nkv as i32;
                let mut hd_i = hd as i32;
                let mut sc_f = attn_scale;
                let mut args: [*mut c_void; 10] = [
                    &mut q_p as *mut _ as *mut c_void,
                    &mut k_p as *mut _ as *mut c_void,
                    &mut v_p as *mut _ as *mut c_void,
                    &mut o_p as *mut _ as *mut c_void,
                    &mut lse_p as *mut _ as *mut c_void,
                    &mut t_i as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut nkv_i as *mut _ as *mut c_void,
                    &mut hd_i as *mut _ as *mut c_void,
                    &mut sc_f as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.kmod.launch_async(
                        "dq_gqa_attn_fwd_lse_f32",
                        (t as u32, nh as u32, 1),
                        (128, 1, 1),
                        &mut args,
                    )?;
                }
            }

            // 5. o_proj (+ LoRA_o) + residual -> x_mid
            self.unpack_bf16_slice(&layer.o_proj, 0, d * q_dim)?;
            self.cublas.sgemm_nt_row_major(
                t,
                d,
                q_dim,
                1.0,
                &self.layers[rel].attn_out,
                &self.d_w_f32,
                0.0,
                &mut self.d_proj,
            )?;
            if let Some(ad) = adapters.as_ref() {
                let la = &mut self.layers[rel];
                Self::lora_fwd_add_gpu(
                    &self.cublas,
                    &mut self.d_a,
                    &mut self.d_b,
                    &la.attn_out,
                    &mut la.h_lora_o,
                    &mut self.d_proj,
                    &ad.layers[rel].o_proj,
                    lora_scale,
                    t,
                )?;
            }
            {
                let la = &mut self.layers[rel];
                la.x_mid.copy_from_device_range(0, &la.x_in, 0, t * d)?;
                Self::add_scaled(&self.kmod, &mut la.x_mid, &self.d_proj, 1.0, t * d)?;

                // 6. post_attention_layernorm -> n2
                Self::rmsnorm_fwd(
                    &self.kmod,
                    &la.x_mid,
                    &layer.post_attention_layernorm,
                    &mut la.n2,
                    t,
                    d,
                    eps,
                )?;
            }

            // 7. Fused gate_up_proj + split -> gate, up (+ LoRA_gate, LoRA_up)
            self.unpack_bf16_slice(&layer.gate_up_proj, 0, 2 * inter * d)?;
            self.cublas.sgemm_nt_row_major(
                t,
                2 * inter,
                d,
                1.0,
                &self.layers[rel].n2,
                &self.d_w_f32,
                0.0,
                &mut self.d_gate_up,
            )?;
            {
                let total = t * inter;
                let mut gu_p = self.d_gate_up.as_dptr();
                let mut g_p = self.layers[rel].gate.as_dptr();
                let mut u_p = self.layers[rel].up.as_dptr();
                let mut t_i = t as i32;
                let mut in_i = inter as i32;
                let mut args: [*mut c_void; 5] = [
                    &mut gu_p as *mut _ as *mut c_void,
                    &mut g_p as *mut _ as *mut c_void,
                    &mut u_p as *mut _ as *mut c_void,
                    &mut t_i as *mut _ as *mut c_void,
                    &mut in_i as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.kmod.launch_async(
                        "dq_split_gate_up_f32",
                        ((total as u32).div_ceil(block).max(1), 1, 1),
                        (block, 1, 1),
                        &mut args,
                    )?;
                }
            }
            if let Some(ad) = adapters.as_ref() {
                let la = &mut self.layers[rel];
                Self::lora_fwd_add_gpu(
                    &self.cublas,
                    &mut self.d_a,
                    &mut self.d_b,
                    &la.n2,
                    &mut la.h_lora_gate,
                    &mut la.gate,
                    &ad.layers[rel].gate_proj,
                    lora_scale,
                    t,
                )?;
                Self::lora_fwd_add_gpu(
                    &self.cublas,
                    &mut self.d_a,
                    &mut self.d_b,
                    &la.n2,
                    &mut la.h_lora_up,
                    &mut la.up,
                    &ad.layers[rel].up_proj,
                    lora_scale,
                    t,
                )?;
            }

            // 8. SwiGLU
            {
                let total = t * inter;
                let mut g_p = self.layers[rel].gate.as_dptr();
                let mut u_p = self.layers[rel].up.as_dptr();
                let mut o_p = self.layers[rel].sw.as_dptr();
                let mut tot_i = total as i32;
                let mut args: [*mut c_void; 4] = [
                    &mut g_p as *mut _ as *mut c_void,
                    &mut u_p as *mut _ as *mut c_void,
                    &mut o_p as *mut _ as *mut c_void,
                    &mut tot_i as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.kmod.launch_async(
                        "dq_swiglu_fwd_f32",
                        ((total as u32).div_ceil(block).max(1), 1, 1),
                        (block, 1, 1),
                        &mut args,
                    )?;
                }
            }

            // 9. down_proj (+ LoRA_down) + residual -> d_curr
            self.unpack_bf16_slice(&layer.down_proj, 0, d * inter)?;
            self.cublas.sgemm_nt_row_major(
                t,
                d,
                inter,
                1.0,
                &self.layers[rel].sw,
                &self.d_w_f32,
                0.0,
                &mut self.d_proj,
            )?;
            if let Some(ad) = adapters.as_ref() {
                let la = &mut self.layers[rel];
                Self::lora_fwd_add_gpu(
                    &self.cublas,
                    &mut self.d_a,
                    &mut self.d_b,
                    &la.sw,
                    &mut la.h_lora_down,
                    &mut self.d_proj,
                    &ad.layers[rel].down_proj,
                    lora_scale,
                    t,
                )?;
            }
            self.d_curr
                .copy_from_device_range(0, &self.layers[rel].x_mid, 0, t * d)?;
            Self::add_scaled(&self.kmod, &mut self.d_curr, &self.d_proj, 1.0, t * d)?;
        }

        // Final RMSNorm + gather masked rows
        Self::rmsnorm_fwd(&self.kmod, &self.d_curr, gpu_fn_w, &mut self.d_h_final, t, d, eps)?;
        let mask_i32: Vec<i32> = sample.mask_positions.iter().map(|&p| p as i32).collect();
        self.d_mask_idx.copy_from_host_i32_prefix(&mask_i32)?;
        {
            let total = m * d;
            let mut src_p = self.d_h_final.as_dptr();
            let mut idx_p = self.d_mask_idx.as_dptr();
            let mut dst_p = self.d_h_masked.as_dptr();
            let mut m_i = m as i32;
            let mut d_i = d as i32;
            let mut args: [*mut c_void; 5] = [
                &mut src_p as *mut _ as *mut c_void,
                &mut idx_p as *mut _ as *mut c_void,
                &mut dst_p as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
            ];
            unsafe {
                self.kmod.launch_async(
                    "dq_gather_rows_f32",
                    ((total as u32).div_ceil(block).max(1), 1, 1),
                    (block, 1, 1),
                    &mut args,
                )?;
            }
        }

        // Chunked LM head forward + fused cross-entropy + LM head backward
        let inv_m = 1.0_f32 / (m as f32);
        let mut loss_sum = 0.0_f64;
        let mut h_masked_host_opt = if compute_backward && vjp_sink.is_some() {
            let mut buf = vec![0.0_f32; m * d];
            self.d_h_masked.copy_to_host_prefix(&mut buf)?;
            Some(buf)
        } else {
            None
        };
        let mut all_dlogits_host = if compute_backward && vjp_sink.is_some() {
            vec![0.0_f32; m * vocab]
        } else {
            Vec::new()
        };

        // Use a small chunk buffer for h_chunk and dh_chunk (reusing d_proj / d_dn if large enough, or small alloc)
        let d_h_chunk = CudaBuf::alloc(&self.ctx, self.m_chunk * d)?;
        let mut d_dh_chunk = CudaBuf::alloc(&self.ctx, self.m_chunk * d)?;
        let mut r0 = 0usize;
        while r0 < m {
            let mc = (m - r0).min(self.m_chunk);
            d_h_chunk.copy_from_device_range(0, &self.d_h_masked, r0 * d, mc * d)?;

            // Forward lm_head over vocab chunks
            let mut v0 = 0usize;
            while v0 < vocab {
                let vlen = (vocab - v0).min(self.vocab_chunk);
                self.unpack_bf16_slice(gpu_lm_head, v0 * d, vlen * d)?;
                self.cublas.sgemm_nt_row_major(
                    mc,
                    vlen,
                    d,
                    1.0,
                    &d_h_chunk,
                    &self.d_w_f32,
                    0.0,
                    &mut self.d_logits_slab,
                )?;
                let total = mc * vlen;
                let mut slab_p = self.d_logits_slab.as_dptr();
                let mut full_p = self.d_logits_chunk.as_dptr();
                let mut mc_i = mc as i32;
                let mut vc_i = vlen as i32;
                let mut tot_v = vocab as i32;
                let mut off_i = v0 as i32;
                let mut args: [*mut c_void; 6] = [
                    &mut slab_p as *mut _ as *mut c_void,
                    &mut full_p as *mut _ as *mut c_void,
                    &mut mc_i as *mut _ as *mut c_void,
                    &mut vc_i as *mut _ as *mut c_void,
                    &mut tot_v as *mut _ as *mut c_void,
                    &mut off_i as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.kmod.launch_async(
                        "dq_copy_cols_to_full_f32",
                        ((total as u32).div_ceil(block).max(1), 1, 1),
                        (block, 1, 1),
                        &mut args,
                    )?;
                }
                v0 += vlen;
            }

            // Cross-entropy forward + in-place dlogits
            let tgt_i32: Vec<i32> = sample.targets[r0..r0 + mc]
                .iter()
                .map(|&v| v as i32)
                .collect();
            self.d_targets.copy_from_host_i32_prefix(&tgt_i32)?;
            {
                let mut l_p = self.d_logits_chunk.as_dptr();
                let mut t_p = self.d_targets.as_dptr();
                let mut o_p = self.d_losses.as_dptr();
                let mut mc_i = mc as i32;
                let mut v_i = vocab as i32;
                let mut is_f = inv_m;
                let mut args: [*mut c_void; 6] = [
                    &mut l_p as *mut _ as *mut c_void,
                    &mut t_p as *mut _ as *mut c_void,
                    &mut o_p as *mut _ as *mut c_void,
                    &mut mc_i as *mut _ as *mut c_void,
                    &mut v_i as *mut _ as *mut c_void,
                    &mut is_f as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.kmod.launch_async(
                        "dq_cross_entropy_fwd_bwd_f32",
                        (mc as u32, 1, 1),
                        (256, 1, 1),
                        &mut args,
                    )?;
                }
            }
            let mut loss_pairs = vec![0.0_f32; 2 * mc];
            self.d_losses.copy_to_host_prefix(&mut loss_pairs)?;
            for ri in 0..mc {
                loss_sum += (loss_pairs[2 * ri] as f64) + (loss_pairs[2 * ri + 1] as f64);
            }

            if compute_backward {
                if !all_dlogits_host.is_empty() {
                    self.d_logits_chunk.copy_to_host_prefix(
                        &mut all_dlogits_host[r0 * vocab..(r0 + mc) * vocab],
                    )?;
                }
                // Backward lm_head over vocab chunks: dh_chunk = dlogits_chunk @ lm_head
                let mut v0 = 0usize;
                while v0 < vocab {
                    let vlen = (vocab - v0).min(self.vocab_chunk);
                    let total = mc * vlen;
                    let mut full_p = self.d_logits_chunk.as_dptr();
                    let mut slab_p = self.d_logits_slab.as_dptr();
                    let mut mc_i = mc as i32;
                    let mut vc_i = vlen as i32;
                    let mut tot_v = vocab as i32;
                    let mut off_i = v0 as i32;
                    let mut args: [*mut c_void; 6] = [
                        &mut full_p as *mut _ as *mut c_void,
                        &mut slab_p as *mut _ as *mut c_void,
                        &mut mc_i as *mut _ as *mut c_void,
                        &mut vc_i as *mut _ as *mut c_void,
                        &mut tot_v as *mut _ as *mut c_void,
                        &mut off_i as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        self.kmod.launch_async(
                            "dq_copy_cols_from_full_f32",
                            ((total as u32).div_ceil(block).max(1), 1, 1),
                            (block, 1, 1),
                            &mut args,
                        )?;
                    }
                    self.unpack_bf16_slice(gpu_lm_head, v0 * d, vlen * d)?;
                    let beta = if v0 == 0 { 0.0 } else { 1.0 };
                    self.cublas.sgemm_row_major(
                        mc,
                        d,
                        vlen,
                        1.0,
                        &self.d_logits_slab,
                        &self.d_w_f32,
                        beta,
                        &mut d_dh_chunk,
                    )?;
                    v0 += vlen;
                }
                self.d_dh_masked
                    .copy_from_device_range(r0 * d, &d_dh_chunk, 0, mc * d)?;
            }
            r0 += mc;
        }

        let mean_loss = loss_sum / (m as f64);
        if !compute_backward {
            return Ok(mean_loss);
        }

        if let (Some(sink), Some(hm)) = (vjp_sink.as_mut(), h_masked_host_opt.take()) {
            (sink.on_lm_head)(&hm, &all_dlogits_host, &sample.targets);
        }

        // Scatter dh_masked -> d_dh_final, then final RMSNorm backward -> d_dx
        Self::zero_buf(&self.kmod, &mut self.d_dh_final, t * d)?;
        {
            let total = m * d;
            let mut src_p = self.d_dh_masked.as_dptr();
            let mut idx_p = self.d_mask_idx.as_dptr();
            let mut dst_p = self.d_dh_final.as_dptr();
            let mut m_i = m as i32;
            let mut d_i = d as i32;
            let mut args: [*mut c_void; 5] = [
                &mut src_p as *mut _ as *mut c_void,
                &mut idx_p as *mut _ as *mut c_void,
                &mut dst_p as *mut _ as *mut c_void,
                &mut m_i as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
            ];
            unsafe {
                self.kmod.launch_async(
                    "dq_scatter_rows_f32",
                    ((total as u32).div_ceil(block).max(1), 1, 1),
                    (block, 1, 1),
                    &mut args,
                )?;
            }
        }
        Self::rmsnorm_bwd(
            &self.kmod,
            &self.d_curr,
            &self.d_dh_final,
            gpu_fn_w,
            &mut self.d_dx,
            false,
            t,
            d,
            eps,
        )?;

        // Reverse sweep L_end -> L_start
        for rel in (0..num_upper).rev() {
            let layer = &gpu_layers[layer_start + rel];
            // Keep dx_out in d_dx, copy to d_dx_mid for residual branch
            self.d_dx_mid.copy_from_device_range(0, &self.d_dx, 0, t * d)?;

            // 1. down_proj backward: dsw = dx_out @ down_proj
            self.unpack_bf16_slice(&layer.down_proj, 0, d * inter)?;
            self.cublas.sgemm_row_major(
                t,
                inter,
                d,
                1.0,
                &self.d_dx,
                &self.d_w_f32,
                0.0,
                &mut self.d_dsw,
            )?;
            if let Some(ad) = adapters.as_deref_mut() {
                Self::lora_bwd_accum_gpu(
                    &self.kmod,
                    &self.cublas,
                    &mut self.d_a,
                    &mut self.d_b,
                    &mut self.d_grad_a,
                    &mut self.d_grad_b,
                    &mut self.d_dh_lora,
                    &mut self.d_t_scratch,
                    &self.layers[rel].sw,
                    &self.layers[rel].h_lora_down,
                    &self.d_dx,
                    &mut self.d_dsw,
                    &mut ad.layers[rel].down_proj,
                    lora_scale,
                    t,
                )?;
            }

            // 2. SwiGLU backward -> dgate, dup
            {
                let total = t * inter;
                let mut g_p = self.layers[rel].gate.as_dptr();
                let mut u_p = self.layers[rel].up.as_dptr();
                let mut dy_p = self.d_dsw.as_dptr();
                let mut dg_p = self.d_dgate.as_dptr();
                let mut du_p = self.d_dup.as_dptr();
                let mut tot_i = total as i32;
                let mut args: [*mut c_void; 6] = [
                    &mut g_p as *mut _ as *mut c_void,
                    &mut u_p as *mut _ as *mut c_void,
                    &mut dy_p as *mut _ as *mut c_void,
                    &mut dg_p as *mut _ as *mut c_void,
                    &mut du_p as *mut _ as *mut c_void,
                    &mut tot_i as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.kmod.launch_async(
                        "dq_swiglu_bwd_f32",
                        ((total as u32).div_ceil(block).max(1), 1, 1),
                        (block, 1, 1),
                        &mut args,
                    )?;
                }
            }

            // 3. Pack (dgate, dup) -> d_gate_up, then dn2 = d_gate_up @ gate_up_proj (+ LoRA_gate, LoRA_up)
            {
                let total = t * inter;
                let mut g_p = self.d_dgate.as_dptr();
                let mut u_p = self.d_dup.as_dptr();
                let mut gu_p = self.d_gate_up.as_dptr();
                let mut t_i = t as i32;
                let mut in_i = inter as i32;
                let mut args: [*mut c_void; 5] = [
                    &mut g_p as *mut _ as *mut c_void,
                    &mut u_p as *mut _ as *mut c_void,
                    &mut gu_p as *mut _ as *mut c_void,
                    &mut t_i as *mut _ as *mut c_void,
                    &mut in_i as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.kmod.launch_async(
                        "dq_pack_gate_up_f32",
                        ((total as u32).div_ceil(block).max(1), 1, 1),
                        (block, 1, 1),
                        &mut args,
                    )?;
                }
            }
            self.unpack_bf16_slice(&layer.gate_up_proj, 0, 2 * inter * d)?;
            self.cublas.sgemm_row_major(
                t,
                d,
                2 * inter,
                1.0,
                &self.d_gate_up,
                &self.d_w_f32,
                0.0,
                &mut self.d_dn,
            )?;
            if let Some(ad) = adapters.as_deref_mut() {
                Self::lora_bwd_accum_gpu(
                    &self.kmod,
                    &self.cublas,
                    &mut self.d_a,
                    &mut self.d_b,
                    &mut self.d_grad_a,
                    &mut self.d_grad_b,
                    &mut self.d_dh_lora,
                    &mut self.d_t_scratch,
                    &self.layers[rel].n2,
                    &self.layers[rel].h_lora_gate,
                    &self.d_dgate,
                    &mut self.d_dn,
                    &mut ad.layers[rel].gate_proj,
                    lora_scale,
                    t,
                )?;
                Self::lora_bwd_accum_gpu(
                    &self.kmod,
                    &self.cublas,
                    &mut self.d_a,
                    &mut self.d_b,
                    &mut self.d_grad_a,
                    &mut self.d_grad_b,
                    &mut self.d_dh_lora,
                    &mut self.d_t_scratch,
                    &self.layers[rel].n2,
                    &self.layers[rel].h_lora_up,
                    &self.d_dup,
                    &mut self.d_dn,
                    &mut ad.layers[rel].up_proj,
                    lora_scale,
                    t,
                )?;
            }

            // 4. post_attention_layernorm backward + residual add into d_dx_mid
            Self::rmsnorm_bwd(
                &self.kmod,
                &self.layers[rel].x_mid,
                &self.d_dn,
                &layer.post_attention_layernorm,
                &mut self.d_dx_mid,
                true,
                t,
                d,
                eps,
            )?;

            if let Some(sink) = vjp_sink.as_mut() {
                let mut attn_h = vec![0.0_f32; t * q_dim];
                let mut dx_mid_h = vec![0.0_f32; t * d];
                let mut n2_h = vec![0.0_f32; t * d];
                let mut dgate_h = vec![0.0_f32; t * inter];
                let mut dup_h = vec![0.0_f32; t * inter];
                let mut sw_h = vec![0.0_f32; t * inter];
                let mut dx_out_h = vec![0.0_f32; t * d];
                self.layers[rel].attn_out.copy_to_host_prefix(&mut attn_h)?;
                self.d_dx_mid.copy_to_host_prefix(&mut dx_mid_h)?;
                self.layers[rel].n2.copy_to_host_prefix(&mut n2_h)?;
                self.d_dgate.copy_to_host_prefix(&mut dgate_h)?;
                self.d_dup.copy_to_host_prefix(&mut dup_h)?;
                self.layers[rel].sw.copy_to_host_prefix(&mut sw_h)?;
                self.d_dx.copy_to_host_prefix(&mut dx_out_h)?;
                (sink.on_layer)(
                    rel, &attn_h, &dx_mid_h, &n2_h, &dgate_h, &dup_h, &sw_h, &dx_out_h,
                );
            }

            // 5. o_proj backward: dattn = dx_mid @ o_proj (+ LoRA_o)
            self.unpack_bf16_slice(&layer.o_proj, 0, d * q_dim)?;
            self.cublas.sgemm_row_major(
                t,
                q_dim,
                d,
                1.0,
                &self.d_dx_mid,
                &self.d_w_f32,
                0.0,
                &mut self.d_dattn,
            )?;
            if let Some(ad) = adapters.as_deref_mut() {
                Self::lora_bwd_accum_gpu(
                    &self.kmod,
                    &self.cublas,
                    &mut self.d_a,
                    &mut self.d_b,
                    &mut self.d_grad_a,
                    &mut self.d_grad_b,
                    &mut self.d_dh_lora,
                    &mut self.d_t_scratch,
                    &self.layers[rel].attn_out,
                    &self.layers[rel].h_lora_o,
                    &self.d_dx_mid,
                    &mut self.d_dattn,
                    &mut ad.layers[rel].o_proj,
                    lora_scale,
                    t,
                )?;
            }

            // 6. Causal GQA attention backward (dQ_rot + D_row, then dK_rot + dV)
            {
                let mut q_p = self.layers[rel].q_rot.as_dptr();
                let mut k_p = self.layers[rel].k_rot.as_dptr();
                let mut v_p = self.layers[rel].v.as_dptr();
                let mut o_p = self.layers[rel].attn_out.as_dptr();
                let mut do_p = self.d_dattn.as_dptr();
                let mut lse_p = self.layers[rel].lse.as_dptr();
                let mut dq_p = self.d_dq_rot.as_dptr();
                let mut dr_p = self.d_drow.as_dptr();
                let mut t_i = t as i32;
                let mut nh_i = nh as i32;
                let mut nkv_i = nkv as i32;
                let mut hd_i = hd as i32;
                let mut sc_f = attn_scale;
                let mut args: [*mut c_void; 13] = [
                    &mut q_p as *mut _ as *mut c_void,
                    &mut k_p as *mut _ as *mut c_void,
                    &mut v_p as *mut _ as *mut c_void,
                    &mut o_p as *mut _ as *mut c_void,
                    &mut do_p as *mut _ as *mut c_void,
                    &mut lse_p as *mut _ as *mut c_void,
                    &mut dq_p as *mut _ as *mut c_void,
                    &mut dr_p as *mut _ as *mut c_void,
                    &mut t_i as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut nkv_i as *mut _ as *mut c_void,
                    &mut hd_i as *mut _ as *mut c_void,
                    &mut sc_f as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.kmod.launch_async(
                        "dq_gqa_attn_bwd_dq_f32",
                        (t as u32, nh as u32, 1),
                        (128, 1, 1),
                        &mut args,
                    )?;
                }
            }
            {
                let mut q_p = self.layers[rel].q_rot.as_dptr();
                let mut k_p = self.layers[rel].k_rot.as_dptr();
                let mut v_p = self.layers[rel].v.as_dptr();
                let mut do_p = self.d_dattn.as_dptr();
                let mut lse_p = self.layers[rel].lse.as_dptr();
                let mut dr_p = self.d_drow.as_dptr();
                let mut dk_p = self.d_dk_rot.as_dptr();
                let mut dv_p = self.d_dv.as_dptr();
                let mut t_i = t as i32;
                let mut nh_i = nh as i32;
                let mut nkv_i = nkv as i32;
                let mut hd_i = hd as i32;
                let mut sc_f = attn_scale;
                let mut args: [*mut c_void; 13] = [
                    &mut q_p as *mut _ as *mut c_void,
                    &mut k_p as *mut _ as *mut c_void,
                    &mut v_p as *mut _ as *mut c_void,
                    &mut do_p as *mut _ as *mut c_void,
                    &mut lse_p as *mut _ as *mut c_void,
                    &mut dr_p as *mut _ as *mut c_void,
                    &mut dk_p as *mut _ as *mut c_void,
                    &mut dv_p as *mut _ as *mut c_void,
                    &mut t_i as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut nkv_i as *mut _ as *mut c_void,
                    &mut hd_i as *mut _ as *mut c_void,
                    &mut sc_f as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.kmod.launch_async(
                        "dq_gqa_attn_bwd_dkv_f32",
                        (t as u32, nkv as u32, 1),
                        (128, 1, 1),
                        &mut args,
                    )?;
                }
            }

            // 7. Inverse NeoX RoPE backward -> d_q_norm, d_k_norm
            {
                let pairs_q = (t * nh * (hd / 2)) as u32;
                let mut dy_p = self.d_dq_rot.as_dptr();
                let mut dx_p = self.d_q_norm.as_dptr();
                let mut t_i = t as i32;
                let mut nh_i = nh as i32;
                let mut hd_i = hd as i32;
                let mut th_f = theta;
                let mut args: [*mut c_void; 6] = [
                    &mut dy_p as *mut _ as *mut c_void,
                    &mut dx_p as *mut _ as *mut c_void,
                    &mut t_i as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut hd_i as *mut _ as *mut c_void,
                    &mut th_f as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.kmod.launch_async(
                        "dq_rope_neox_bwd_f32",
                        (pairs_q.div_ceil(block).max(1), 1, 1),
                        (block, 1, 1),
                        &mut args,
                    )?;
                }
            }
            {
                let pairs_k = (t * nkv * (hd / 2)) as u32;
                let mut dy_p = self.d_dk_rot.as_dptr();
                let mut dx_p = self.d_k_norm.as_dptr();
                let mut t_i = t as i32;
                let mut nkv_i = nkv as i32;
                let mut hd_i = hd as i32;
                let mut th_f = theta;
                let mut args: [*mut c_void; 6] = [
                    &mut dy_p as *mut _ as *mut c_void,
                    &mut dx_p as *mut _ as *mut c_void,
                    &mut t_i as *mut _ as *mut c_void,
                    &mut nkv_i as *mut _ as *mut c_void,
                    &mut hd_i as *mut _ as *mut c_void,
                    &mut th_f as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.kmod.launch_async(
                        "dq_rope_neox_bwd_f32",
                        (pairs_k.div_ceil(block).max(1), 1, 1),
                        (block, 1, 1),
                        &mut args,
                    )?;
                }
            }

            // 8. Per-head Q/K RMSNorm backward -> d_dq_raw, d_dk_raw
            Self::rmsnorm_bwd(
                &self.kmod,
                &self.layers[rel].q_raw,
                &self.d_q_norm,
                &layer.q_norm,
                &mut self.d_dq_raw,
                false,
                t * nh,
                hd,
                eps,
            )?;
            Self::rmsnorm_bwd(
                &self.kmod,
                &self.layers[rel].k_raw,
                &self.d_k_norm,
                &layer.k_norm,
                &mut self.d_dk_raw,
                false,
                t * nkv,
                hd,
                eps,
            )?;

            // 9. Pack (dq_raw, dk_raw, dv) -> d_qkv, then dn1 = d_qkv @ qkv_proj
            let qkv_out = q_dim + 2 * kv_dim;
            {
                let total = t * qkv_out;
                let mut q_p = self.d_dq_raw.as_dptr();
                let mut k_p = self.d_dk_raw.as_dptr();
                let mut v_p = self.d_dv.as_dptr();
                let mut qkv_p = self.d_qkv.as_dptr();
                let mut t_i = t as i32;
                let mut qd_i = q_dim as i32;
                let mut kvd_i = kv_dim as i32;
                let mut args: [*mut c_void; 7] = [
                    &mut q_p as *mut _ as *mut c_void,
                    &mut k_p as *mut _ as *mut c_void,
                    &mut v_p as *mut _ as *mut c_void,
                    &mut qkv_p as *mut _ as *mut c_void,
                    &mut t_i as *mut _ as *mut c_void,
                    &mut qd_i as *mut _ as *mut c_void,
                    &mut kvd_i as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.kmod.launch_async(
                        "dq_pack_qkv_f32",
                        ((total as u32).div_ceil(block).max(1), 1, 1),
                        (block, 1, 1),
                        &mut args,
                    )?;
                }
            }
            self.unpack_bf16_slice(&layer.qkv_proj, 0, qkv_out * d)?;
            self.cublas.sgemm_row_major(
                t,
                d,
                qkv_out,
                1.0,
                &self.d_qkv,
                &self.d_w_f32,
                0.0,
                &mut self.d_dn,
            )?;

            // 10. input_layernorm backward + residual add -> d_dx (for next lower layer)
            self.d_dx.copy_from_device_range(0, &self.d_dx_mid, 0, t * d)?;
            Self::rmsnorm_bwd(
                &self.kmod,
                &self.layers[rel].x_in,
                &self.d_dn,
                &layer.input_layernorm,
                &mut self.d_dx,
                true,
                t,
                d,
                eps,
            )?;
        }

        Ok(mean_loss)
    }
}

// ============================================================================
// Public Prefix Caching, Anchor Capture, NLL Eval, Engine A & Engine B APIs
// ============================================================================

/// Precompute frozen prefix (`L0..layer_start`) hidden states for every [`TrainingSample`].
pub fn cache_qwen3_prefix_samples(
    model: &mut ResidentQwen3Encoder,
    samples: &[TrainingSample],
    layer_start: usize,
) -> Result<Vec<Qwen3CachedPrefixSample>, String> {
    let mut out = Vec::with_capacity(samples.len());
    for s in samples {
        if s.tokens.len() < 2 || s.loss_mask.len() != s.tokens.len() - 1 {
            continue;
        }
        let t = s.tokens.len() - 1;
        let mut mask_positions = Vec::new();
        let mut targets = Vec::new();
        for (pos, &keep) in s.loss_mask.iter().enumerate() {
            if keep {
                mask_positions.push(pos);
                targets.push(s.tokens[pos + 1]);
            }
        }
        if mask_positions.is_empty() {
            continue;
        }
        let x_in = model
            .forward_prefix_hidden(&s.tokens[..t], layer_start)
            .map_err(|e| e.to_string())?;
        out.push(Qwen3CachedPrefixSample {
            x_in,
            seq_len: t,
            mask_positions,
            targets,
        });
    }
    Ok(out)
}

/// Capture per-layer Retention Anchor input activations across `layer_start..=layer_end` + `lm_head`.
pub fn capture_qwen3_anchor_activations(
    model: &mut ResidentQwen3Encoder,
    anchor_samples: &[TrainingSample],
    layer_start: usize,
    layer_end: usize,
    max_tokens_total: usize,
) -> Result<Qwen3CapturedAnchorActivations, String> {
    let num_upper = layer_end - layer_start + 1;
    let cached = cache_qwen3_prefix_samples(model, anchor_samples, layer_start)?;
    let total_avail: usize = cached.iter().map(|s| s.mask_positions.len()).sum();
    let stride = (total_avail / max_tokens_total.max(1)).max(1);

    let d = model.config.d_model;
    let q_dim = model.config.num_heads * model.config.head_dim;
    let inter = model.config.intermediate_dim;

    let mut o_proj_inputs: Vec<Vec<Vec<f32>>> = vec![Vec::new(); num_upper];
    let mut mlp_in_inputs: Vec<Vec<Vec<f32>>> = vec![Vec::new(); num_upper];
    let mut down_proj_inputs: Vec<Vec<Vec<f32>>> = vec![Vec::new(); num_upper];
    let mut lm_head_inputs: Vec<Vec<f32>> = Vec::new();

    let mut cursor = 0usize;
    if model.gpu_layers_ref().is_some() {
        let max_t = cached.iter().map(|s| s.seq_len).max().unwrap_or(1).max(1);
        let max_m = cached
            .iter()
            .map(|s| s.mask_positions.len())
            .max()
            .unwrap_or(1)
            .max(1);
        let mut ws =
            GpuQwen3DeepWorkspace::new(model, num_upper, max_t, max_m, 1).map_err(|e| e.to_string())?;
        for s in &cached {
            let start_c = cursor;
            let m = s.mask_positions.len();
            // Run forward pass (compute_backward = false) to populate ws.layers[rel] and ws.d_h_masked!
            let _ = ws
                .forward_backward_sample_gpu(model, s, None, layer_start, layer_end, false, None)
                .map_err(|e| e.to_string())?;
            let mut picked_mi = Vec::new();
            for (mi, &pos) in s.mask_positions.iter().enumerate() {
                if (start_c + mi).is_multiple_of(stride)
                    && lm_head_inputs.len() + picked_mi.len() < max_tokens_total
                {
                    picked_mi.push((mi, pos));
                }
            }
            if !picked_mi.is_empty() {
                let mut hm = vec![0.0_f32; m * d];
                ws.d_h_masked
                    .copy_to_host_prefix(&mut hm)
                    .map_err(|e| e.to_string())?;
                for &(mi, _) in &picked_mi {
                    lm_head_inputs.push(hm[mi * d..(mi + 1) * d].to_vec());
                }
                for rel in 0..num_upper {
                    let mut attn_h = vec![0.0_f32; s.seq_len * q_dim];
                    let mut n2_h = vec![0.0_f32; s.seq_len * d];
                    let mut sw_h = vec![0.0_f32; s.seq_len * inter];
                    ws.layers[rel]
                        .attn_out
                        .copy_to_host_prefix(&mut attn_h)
                        .map_err(|e| e.to_string())?;
                    ws.layers[rel]
                        .n2
                        .copy_to_host_prefix(&mut n2_h)
                        .map_err(|e| e.to_string())?;
                    ws.layers[rel]
                        .sw
                        .copy_to_host_prefix(&mut sw_h)
                        .map_err(|e| e.to_string())?;
                    for &(_, pos) in &picked_mi {
                        o_proj_inputs[rel].push(attn_h[pos * q_dim..(pos + 1) * q_dim].to_vec());
                        mlp_in_inputs[rel].push(n2_h[pos * d..(pos + 1) * d].to_vec());
                        down_proj_inputs[rel].push(sw_h[pos * inter..(pos + 1) * inter].to_vec());
                    }
                }
            }
            cursor += m;
            if lm_head_inputs.len() >= max_tokens_total {
                break;
            }
        }
    } else {
        for s in &cached {
            let start_c = cursor;
            let m = s.mask_positions.len();
            let mut on_layer =
                |rel: usize,
                 attn_out: &[f32],
                 _dx_mid: &[f32],
                 n2: &[f32],
                 _dg: &[f32],
                 _du: &[f32],
                 sw: &[f32],
                 _dx_out: &[f32]| {
                    for (mi, &pos) in s.mask_positions.iter().enumerate() {
                        if (start_c + mi).is_multiple_of(stride)
                            && o_proj_inputs[rel].len() < max_tokens_total
                        {
                            o_proj_inputs[rel]
                                .push(attn_out[pos * q_dim..(pos + 1) * q_dim].to_vec());
                            mlp_in_inputs[rel].push(n2[pos * d..(pos + 1) * d].to_vec());
                            down_proj_inputs[rel]
                                .push(sw[pos * inter..(pos + 1) * inter].to_vec());
                        }
                    }
                };
            let mut on_lm = |h_masked: &[f32], _dlogits: &[f32], _targets: &[u32]| {
                for mi in 0..m {
                    if (start_c + mi).is_multiple_of(stride)
                        && lm_head_inputs.len() < max_tokens_total
                    {
                        lm_head_inputs.push(h_masked[mi * d..(mi + 1) * d].to_vec());
                    }
                }
            };
            let _ = forward_backward_upper_cpu(
                model,
                s,
                None,
                layer_start,
                layer_end,
                true,
                Some(Qwen3VjpSink {
                    on_layer: &mut on_layer,
                    on_lm_head: &mut on_lm,
                }),
            )?;
            cursor += m;
            if lm_head_inputs.len() >= max_tokens_total {
                break;
            }
        }
    }

    Ok(Qwen3CapturedAnchorActivations {
        layer_start,
        layer_end,
        o_proj_inputs,
        mlp_in_inputs,
        down_proj_inputs,
        lm_head_inputs,
    })
}

/// Build per-layer exact `f64` Retention Anchor nullspace bases from captured activations.
pub fn build_qwen3_anchor_nullspace_basis(
    cap: &Qwen3CapturedAnchorActivations,
    max_rank_d: usize,
    max_rank_inter: usize,
    energy_threshold: f64,
) -> Qwen3AnchorNullspaceBasis {
    let num_upper = cap.layer_end - cap.layer_start + 1;
    let d_o = cap
        .o_proj_inputs
        .first()
        .and_then(|v| v.first())
        .map_or(0, Vec::len);
    let d_m = cap
        .mlp_in_inputs
        .first()
        .and_then(|v| v.first())
        .map_or(0, Vec::len);
    let d_i = cap
        .down_proj_inputs
        .first()
        .and_then(|v| v.first())
        .map_or(0, Vec::len);
    let d_lm = cap.lm_head_inputs.first().map_or(0, Vec::len);

    let o_proj_bases = (0..num_upper)
        .map(|rel| {
            compute_orthonormal_basis_f64(&cap.o_proj_inputs[rel], d_o, max_rank_d, energy_threshold)
        })
        .collect();
    let mlp_in_bases = (0..num_upper)
        .map(|rel| {
            compute_orthonormal_basis_f64(&cap.mlp_in_inputs[rel], d_m, max_rank_d, energy_threshold)
        })
        .collect();
    let down_proj_bases = (0..num_upper)
        .map(|rel| {
            compute_orthonormal_basis_f64(
                &cap.down_proj_inputs[rel],
                d_i,
                max_rank_inter,
                energy_threshold,
            )
        })
        .collect();
    let lm_head_basis =
        compute_orthonormal_basis_f64(&cap.lm_head_inputs, d_lm, max_rank_d, energy_threshold);

    Qwen3AnchorNullspaceBasis {
        layer_start: cap.layer_start,
        layer_end: cap.layer_end,
        o_proj_bases,
        mlp_in_bases,
        down_proj_bases,
        lm_head_basis,
        anchor_tokens_captured: cap.lm_head_inputs.len(),
    }
}

/// Evaluate mean token-weighted cross-entropy NLL over cached prefix samples.
pub fn eval_qwen3_cached_samples_nll(
    model: &ResidentQwen3Encoder,
    samples: &[Qwen3CachedPrefixSample],
    layer_start: usize,
    layer_end: usize,
) -> Result<f64, String> {
    if samples.is_empty() {
        return Ok(0.0);
    }
    let num_upper = layer_end - layer_start + 1;
    let mut tot_loss = 0.0_f64;
    let mut tot_toks = 0usize;

    if model.gpu_layers_ref().is_some() {
        let max_t = samples.iter().map(|s| s.seq_len).max().unwrap_or(1).max(1);
        let max_m = samples
            .iter()
            .map(|s| s.mask_positions.len())
            .max()
            .unwrap_or(1)
            .max(1);
        let mut ws = GpuQwen3DeepWorkspace::new(model, num_upper, max_t, max_m, 1)
            .map_err(|e| e.to_string())?;
        for s in samples {
            let m = s.mask_positions.len();
            if m == 0 {
                continue;
            }
            let nll = ws
                .forward_backward_sample_gpu(model, s, None, layer_start, layer_end, false, None)
                .map_err(|e| e.to_string())?;
            tot_loss += nll * (m as f64);
            tot_toks += m;
        }
    } else {
        for s in samples {
            let m = s.mask_positions.len();
            if m == 0 {
                continue;
            }
            let nll =
                forward_backward_upper_cpu(model, s, None, layer_start, layer_end, false, None)?;
            tot_loss += nll * (m as f64);
            tot_toks += m;
        }
    }
    Ok(if tot_toks > 0 {
        tot_loss / (tot_toks as f64)
    } else {
        0.0
    })
}

/// **Engine A (`optimizer_updates = 0`)**: Compile exact `f64` nullspace-projected upper-layer
/// (`L24..=L35` `o_proj`, `gate_proj`, `up_proj`, `down_proj` + `lm_head`) weight deltas via one
/// frozen-`W_0` analytical VJP pullback + exact `f64` dual Woodbury ridge solve in compact factor form.
pub fn compile_qwen3_deep_algebraic_weights(
    model: &mut ResidentQwen3Encoder,
    forge_cached: &[Qwen3CachedPrefixSample],
    dev_val_cached: &[Qwen3CachedPrefixSample],
    anchor_basis: &Qwen3AnchorNullspaceBasis,
    cfg: &Qwen3DeepAlgebraicConfig,
) -> Result<Qwen3DeepAlgebraicReport, String> {
    let layer_start = cfg.layer_start;
    let layer_end = cfg.layer_end;
    let num_upper = layer_end - layer_start + 1;
    let d = model.config.d_model;
    let q_dim = model.config.num_heads * model.config.head_dim;
    let inter = model.config.intermediate_dim;
    let vocab = model.config.vocab_size;

    let base_dev_val_nll =
        eval_qwen3_cached_samples_nll(model, dev_val_cached, layer_start, layer_end)?;
    let snap = model.snapshot_upper_weights(layer_start, layer_end)?;

    let max_vjp = cfg.max_vjp_tokens.max(1);
    let total_masked: usize = forge_cached.iter().map(|s| s.mask_positions.len()).sum();
    let stride = (total_masked / max_vjp).max(1);

    let mut o_acts: Vec<Vec<Vec<f64>>> = vec![Vec::new(); num_upper];
    let mut o_grads: Vec<Vec<Vec<f64>>> = vec![Vec::new(); num_upper];
    let mut mlp_acts: Vec<Vec<Vec<f64>>> = vec![Vec::new(); num_upper];
    let mut gate_grads: Vec<Vec<Vec<f64>>> = vec![Vec::new(); num_upper];
    let mut up_grads: Vec<Vec<Vec<f64>>> = vec![Vec::new(); num_upper];
    let mut down_acts: Vec<Vec<Vec<f64>>> = vec![Vec::new(); num_upper];
    let mut down_grads: Vec<Vec<Vec<f64>>> = vec![Vec::new(); num_upper];
    let mut lm_acts: Vec<Vec<f64>> = Vec::new();
    let mut lm_dlogits_sparse: Vec<Vec<(u32, f64)>> = Vec::new();
    let mut lm_active_tokens: BTreeSet<u32> = BTreeSet::new();

    // ONE frozen-W0 analytical VJP pass across Forge samples (ZERO gradient steps!)
    let mut global_cursor = 0usize;
    let run_one_sample = |s: &Qwen3CachedPrefixSample,
                          start_c: usize,
                          on_layer: &mut dyn FnMut(
        usize,
        &[f32],
        &[f32],
        &[f32],
        &[f32],
        &[f32],
        &[f32],
        &[f32],
    ),
                          on_lm: &mut dyn FnMut(&[f32], &[f32], &[u32]),
                          ws_opt: &mut Option<GpuQwen3DeepWorkspace>|
     -> Result<(), String> {
        let _ = start_c;
        if let Some(ws) = ws_opt.as_mut() {
            ws.forward_backward_sample_gpu(
                model,
                s,
                None,
                layer_start,
                layer_end,
                true,
                Some(Qwen3VjpSink {
                    on_layer,
                    on_lm_head: on_lm,
                }),
            )
            .map_err(|e| e.to_string())?;
        } else {
            forward_backward_upper_cpu(
                model,
                s,
                None,
                layer_start,
                layer_end,
                true,
                Some(Qwen3VjpSink {
                    on_layer,
                    on_lm_head: on_lm,
                }),
            )?;
        }
        Ok(())
    };

    let mut ws_opt = if model.gpu_layers_ref().is_some() {
        let max_t = forge_cached.iter().map(|s| s.seq_len).max().unwrap_or(1).max(1);
        let max_m = forge_cached
            .iter()
            .map(|s| s.mask_positions.len())
            .max()
            .unwrap_or(1)
            .max(1);
        Some(
            GpuQwen3DeepWorkspace::new(model, num_upper, max_t, max_m, 1)
                .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };

    for s in forge_cached {
        let start_c = global_cursor;
        let mask_positions = &s.mask_positions;
        let m = mask_positions.len();
        let mut on_layer = |rel: usize,
                            attn_out: &[f32],
                            dx_mid: &[f32],
                            n2: &[f32],
                            dgate: &[f32],
                            dup: &[f32],
                            sw: &[f32],
                            dx_out: &[f32]| {
            for (mi, &pos) in mask_positions.iter().enumerate() {
                if !(start_c + mi).is_multiple_of(stride) {
                    continue;
                }
                if o_acts[rel].len() >= max_vjp
                    && mlp_acts[rel].len() >= max_vjp
                    && down_acts[rel].len() >= max_vjp
                {
                    break;
                }
                let mf = m as f64;
                if cfg.edit_o_proj && o_acts[rel].len() < max_vjp {
                    o_acts[rel].push(
                        attn_out[pos * q_dim..(pos + 1) * q_dim]
                            .iter()
                            .map(|&v| v as f64)
                            .collect(),
                    );
                    o_grads[rel].push(
                        dx_mid[pos * d..(pos + 1) * d]
                            .iter()
                            .map(|&v| -(v as f64) * mf)
                            .collect(),
                    );
                }
                if (cfg.edit_gate_proj || cfg.edit_up_proj) && mlp_acts[rel].len() < max_vjp {
                    mlp_acts[rel].push(n2[pos * d..(pos + 1) * d].iter().map(|&v| v as f64).collect());
                    if cfg.edit_gate_proj {
                        gate_grads[rel].push(
                            dgate[pos * inter..(pos + 1) * inter]
                                .iter()
                                .map(|&v| -(v as f64) * mf)
                                .collect(),
                        );
                    }
                    if cfg.edit_up_proj {
                        up_grads[rel].push(
                            dup[pos * inter..(pos + 1) * inter]
                                .iter()
                                .map(|&v| -(v as f64) * mf)
                                .collect(),
                        );
                    }
                }
                if cfg.edit_down_proj && down_acts[rel].len() < max_vjp {
                    down_acts[rel].push(
                        sw[pos * inter..(pos + 1) * inter]
                            .iter()
                            .map(|&v| v as f64)
                            .collect(),
                    );
                    down_grads[rel].push(
                        dx_out[pos * d..(pos + 1) * d]
                            .iter()
                            .map(|&v| -(v as f64) * mf)
                            .collect(),
                    );
                }
            }
        };
        let mut on_lm = |h_masked: &[f32], dlogits: &[f32], targets: &[u32]| {
            if !cfg.edit_lm_head {
                return;
            }
            let mf = m as f64;
            for mi in 0..m {
                if !(start_c + mi).is_multiple_of(stride) {
                    continue;
                }
                if lm_acts.len() >= max_vjp {
                    break;
                }
                let h_raw: Vec<f64> = h_masked[mi * d..(mi + 1) * d]
                    .iter()
                    .map(|&v| v as f64)
                    .collect();
                let p1 = anchor_basis.lm_head_basis.project_nullspace(&h_raw);
                let h_null = anchor_basis.lm_head_basis.project_nullspace(&p1);
                let row = &dlogits[mi * vocab..(mi + 1) * vocab];
                let tgt = targets[mi];
                let mut top: Vec<(u32, f64)> = Vec::with_capacity(8);
                top.push((tgt, -(row[tgt as usize] as f64) * mf));
                lm_active_tokens.insert(tgt);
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
                        top.push((tok, -(dl as f64) * mf));
                        lm_active_tokens.insert(tok);
                    }
                }
                lm_acts.push(h_null);
                lm_dlogits_sparse.push(top);
            }
        };
        run_one_sample(s, start_c, &mut on_layer, &mut on_lm, &mut ws_opt)?;
        global_cursor += m;
    }
    drop(ws_opt);

    let bf16_frob = |w: &[u16]| -> f64 {
        w.iter()
            .map(|&u| (bf16_to_f32_scalar(u) as f64).powi(2))
            .sum::<f64>()
            .sqrt()
            .max(1e-6)
    };

    // Solve compact exact f64 dual Woodbury factors per layer
    let mut max_leak = 0.0_f64;
    let mut o_factors = Vec::with_capacity(num_upper);
    let mut gate_factors = Vec::with_capacity(num_upper);
    let mut up_factors = Vec::with_capacity(num_upper);
    let mut down_factors = Vec::with_capacity(num_upper);

    for rel in 0..num_upper {
        let (fo, lo) = if cfg.edit_o_proj {
            let cap = bf16_frob(&snap.layers[rel].o_proj) * cfg.max_delta_norm_ratio;
            DualWoodburyFactorF64::solve(
                &o_acts[rel],
                &o_grads[rel],
                d,
                q_dim,
                &anchor_basis.o_proj_bases[rel],
                cfg.ridge_lambda_scale,
                cap,
            )?
        } else {
            (DualWoodburyFactorF64::zero(d, q_dim), 0.0)
        };
        max_leak = max_leak.max(lo);
        o_factors.push(fo);

        let (fg, lg) = if cfg.edit_gate_proj {
            let cap = bf16_frob(&snap.layers[rel].gate_proj) * cfg.max_delta_norm_ratio;
            DualWoodburyFactorF64::solve(
                &mlp_acts[rel],
                &gate_grads[rel],
                inter,
                d,
                &anchor_basis.mlp_in_bases[rel],
                cfg.ridge_lambda_scale,
                cap,
            )?
        } else {
            (DualWoodburyFactorF64::zero(inter, d), 0.0)
        };
        max_leak = max_leak.max(lg);
        gate_factors.push(fg);

        let (fu, lu) = if cfg.edit_up_proj {
            let cap = bf16_frob(&snap.layers[rel].up_proj) * cfg.max_delta_norm_ratio;
            DualWoodburyFactorF64::solve(
                &mlp_acts[rel],
                &up_grads[rel],
                inter,
                d,
                &anchor_basis.mlp_in_bases[rel],
                cfg.ridge_lambda_scale,
                cap,
            )?
        } else {
            (DualWoodburyFactorF64::zero(inter, d), 0.0)
        };
        max_leak = max_leak.max(lu);
        up_factors.push(fu);

        let (fd, ld) = if cfg.edit_down_proj {
            let cap = bf16_frob(&snap.layers[rel].down_proj) * cfg.max_delta_norm_ratio;
            DualWoodburyFactorF64::solve(
                &down_acts[rel],
                &down_grads[rel],
                d,
                inter,
                &anchor_basis.down_proj_bases[rel],
                cfg.ridge_lambda_scale,
                cap,
            )?
        } else {
            (DualWoodburyFactorF64::zero(d, inter), 0.0)
        };
        max_leak = max_leak.max(ld);
        down_factors.push(fd);
    }

    // Solve sparse-row lm_head Woodbury delta in f64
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
                for c in 0..d {
                    dot += lm_acts[i][c] * lm_acts[j][c];
                }
                gram[i * n + j] = dot;
                gram[j * n + i] = dot;
            }
        }
        let mean_diag = (0..n).map(|i| gram[i * n + i]).sum::<f64>() / (n as f64);
        if mean_diag > 1e-20 {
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
            let mut all_lm_mat = vec![0.0_f64; active_toks.len() * d];
            for (idx, &tok) in active_toks.iter().enumerate() {
                let mut row = vec![0.0_f64; d];
                for i in 0..n {
                    let ci = coeffs[idx][i];
                    if ci.abs() < 1e-16 {
                        continue;
                    }
                    for c in 0..d {
                        row[c] += ci * lm_acts[i][c];
                    }
                }
                let p1 = anchor_basis.lm_head_basis.project_nullspace(&row);
                let row_orth = anchor_basis.lm_head_basis.project_nullspace(&p1);
                all_lm_mat[idx * d..(idx + 1) * d].copy_from_slice(&row_orth);
                unit_lm_rows.push((tok, row_orth));
            }
            let leak_lm = anchor_basis
                .lm_head_basis
                .relative_leakage(&all_lm_mat, active_toks.len());
            max_leak = max_leak.max(leak_lm);
        }
    }

    // Apply candidate global scalar scale & evaluate DEV-VAL NLL (closed-form line check, 0 updates)
    type ScaleFrobTuple = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, f64, f64);
    let apply_scale = |model: &mut ResidentQwen3Encoder, scale: f64| -> Result<ScaleFrobTuple, String> {
        model.restore_upper_weights(&snap)?;
        let mut o_frobs = vec![0.0_f64; num_upper];
        let mut g_frobs = vec![0.0_f64; num_upper];
        let mut u_frobs = vec![0.0_f64; num_upper];
        let mut d_frobs = vec![0.0_f64; num_upper];
        if scale == 0.0 {
            return Ok((o_frobs, g_frobs, u_frobs, d_frobs, 0.0, 0.0));
        }
        let mut tot_sq = 0.0_f64;

        for rel in 0..num_upper {
            let l = layer_start + rel;
            if cfg.edit_o_proj && !o_factors[rel].is_empty() {
                let (merged, dsq) = o_factors[rel].fold_into_bf16_parallel(&snap.layers[rel].o_proj, scale);
                model.write_layer_bf16(l, "o_proj", &merged)?;
                o_frobs[rel] = dsq.sqrt();
                tot_sq += dsq;
            }
            if cfg.edit_gate_proj && !gate_factors[rel].is_empty() {
                let (merged, dsq) =
                    gate_factors[rel].fold_into_bf16_parallel(&snap.layers[rel].gate_proj, scale);
                model.write_layer_bf16(l, "gate_proj", &merged)?;
                g_frobs[rel] = dsq.sqrt();
                tot_sq += dsq;
            }
            if cfg.edit_up_proj && !up_factors[rel].is_empty() {
                let (merged, dsq) =
                    up_factors[rel].fold_into_bf16_parallel(&snap.layers[rel].up_proj, scale);
                model.write_layer_bf16(l, "up_proj", &merged)?;
                u_frobs[rel] = dsq.sqrt();
                tot_sq += dsq;
            }
            if cfg.edit_down_proj && !down_factors[rel].is_empty() {
                let (merged, dsq) =
                    down_factors[rel].fold_into_bf16_parallel(&snap.layers[rel].down_proj, scale);
                model.write_layer_bf16(l, "down_proj", &merged)?;
                d_frobs[rel] = dsq.sqrt();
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
        Ok((o_frobs, g_frobs, u_frobs, d_frobs, lm_frob, tot_sq.sqrt()))
    };

    let mut best_scale = 0.0_f64;
    let mut best_val_nll = base_dev_val_nll;
    let mut last_applied_scale: Option<f64> = None;
    let mut last_applied_frobs: Option<ScaleFrobTuple> = None;
    for &sc in &cfg.scale_candidates {
        let frobs = apply_scale(model, sc)?;
        last_applied_scale = Some(sc);
        last_applied_frobs = Some(frobs);
        let val_nll =
            eval_qwen3_cached_samples_nll(model, dev_val_cached, layer_start, layer_end)?;
        if val_nll.is_finite() && val_nll < best_val_nll - 1e-6 {
            best_val_nll = val_nll;
            best_scale = sc;
        }
    }
    let (
        per_layer_o_proj_frob,
        per_layer_gate_proj_frob,
        per_layer_up_proj_frob,
        per_layer_down_proj_frob,
        lm_head_frob,
        total_bf16_delta_frob,
    ) = if last_applied_scale == Some(best_scale)
        && let Some(frobs) = last_applied_frobs
    {
        frobs
    } else {
        apply_scale(model, best_scale)?
    };

    let forge_tokens_used = o_acts
        .first()
        .map_or(0, Vec::len)
        .max(mlp_acts.first().map_or(0, Vec::len))
        .max(down_acts.first().map_or(0, Vec::len))
        .max(lm_acts.len());

    Ok(Qwen3DeepAlgebraicReport {
        optimizer_updates: 0,
        layer_start,
        layer_end,
        forge_tokens_used,
        anchor_tokens_used: anchor_basis.anchor_tokens_captured,
        selected_scale: best_scale,
        base_dev_val_nll,
        compiled_dev_val_nll: best_val_nll,
        max_f64_nullspace_leakage: max_leak,
        total_bf16_delta_frob,
        per_layer_o_proj_frob,
        per_layer_gate_proj_frob,
        per_layer_up_proj_frob,
        per_layer_down_proj_frob,
        lm_head_frob,
    })
}

// ============================================================================
// Engine B: Pure-Rust + CUDA Deep `L24–L35` LoRA Trainer (`optimizer_updates > 0`)
// ============================================================================

/// Compute exact loss & accumulate gradients into `adapters` for a single [`Qwen3CachedPrefixSample`]
/// on GPU (if CUDA active) or CPU reference.
pub fn qwen3_lora_forward_backward_sample(
    model: &ResidentQwen3Encoder,
    sample: &Qwen3CachedPrefixSample,
    adapters: &mut Qwen3DeepLoraAdapters,
    compute_backward: bool,
) -> Result<f64, String> {
    let layer_start = adapters.layer_start;
    let layer_end = adapters.layer_end;
    if model.gpu_layers_ref().is_some() {
        let num_upper = layer_end - layer_start + 1;
        let mut ws = GpuQwen3DeepWorkspace::new(
            model,
            num_upper,
            sample.seq_len,
            sample.mask_positions.len().max(1),
            adapters.rank,
        )
        .map_err(|e| e.to_string())?;
        ws.forward_backward_sample_gpu(
            model,
            sample,
            Some(adapters),
            layer_start,
            layer_end,
            compute_backward,
            None,
        )
        .map_err(|e| e.to_string())
    } else {
        forward_backward_upper_cpu(
            model,
            sample,
            Some(adapters),
            layer_start,
            layer_end,
            compute_backward,
            None,
        )
    }
}

/// Evaluate mean token-weighted NLL of `adapters` on cached prefix samples (without merging).
pub fn eval_qwen3_lora_cached_nll(
    model: &ResidentQwen3Encoder,
    samples: &[Qwen3CachedPrefixSample],
    adapters: &mut Qwen3DeepLoraAdapters,
) -> Result<f64, String> {
    if samples.is_empty() {
        return Ok(0.0);
    }
    let layer_start = adapters.layer_start;
    let layer_end = adapters.layer_end;
    let num_upper = layer_end - layer_start + 1;
    let mut tot_loss = 0.0_f64;
    let mut tot_toks = 0usize;

    if model.gpu_layers_ref().is_some() {
        let max_t = samples.iter().map(|s| s.seq_len).max().unwrap_or(1).max(1);
        let max_m = samples
            .iter()
            .map(|s| s.mask_positions.len())
            .max()
            .unwrap_or(1)
            .max(1);
        let mut ws =
            GpuQwen3DeepWorkspace::new(model, num_upper, max_t, max_m, adapters.rank)
                .map_err(|e| e.to_string())?;
        for s in samples {
            let m = s.mask_positions.len();
            if m == 0 {
                continue;
            }
            let nll = ws
                .forward_backward_sample_gpu(
                    model,
                    s,
                    Some(adapters),
                    layer_start,
                    layer_end,
                    false,
                    None,
                )
                .map_err(|e| e.to_string())?;
            tot_loss += nll * (m as f64);
            tot_toks += m;
        }
    } else {
        for s in samples {
            let m = s.mask_positions.len();
            if m == 0 {
                continue;
            }
            let nll = forward_backward_upper_cpu(
                model,
                s,
                Some(adapters),
                layer_start,
                layer_end,
                false,
                None,
            )?;
            tot_loss += nll * (m as f64);
            tot_toks += m;
        }
    }
    Ok(if tot_toks > 0 {
        tot_loss / (tot_toks as f64)
    } else {
        0.0
    })
}

/// **Engine B (`optimizer_updates > 0`)**: Train deep `L24..=L35` rank-`r` LoRA adapters on
/// `ResidentQwen3Encoder` using exact pure-Rust/CUDA backpropagation, AdamW, cosine LR, and
/// global gradient norm clipping.
pub fn train_qwen3_deep_lora_rust_cuda(
    model: &ResidentQwen3Encoder,
    train_cached: &[Qwen3CachedPrefixSample],
    dev_val_cached: &[Qwen3CachedPrefixSample],
    cfg: &Qwen3DeepLoraConfig,
) -> Result<(Qwen3DeepLoraAdapters, Qwen3DeepLoraTrainReport), String> {
    if train_cached.is_empty() {
        return Err("train_qwen3_deep_lora_rust_cuda: empty train_cached".to_string());
    }
    let layer_start = cfg.layer_start;
    let layer_end = cfg.layer_end;
    let num_upper = layer_end - layer_start + 1;
    let d = model.config.d_model;
    let q_dim = model.config.num_heads * model.config.head_dim;
    let inter = model.config.intermediate_dim;

    let mut adapters = Qwen3DeepLoraAdapters::new(
        layer_start,
        layer_end,
        d,
        q_dim,
        inter,
        cfg.rank,
        cfg.alpha,
        cfg.seed,
    );
    let initial_dev_val_nll = eval_qwen3_lora_cached_nll(model, dev_val_cached, &mut adapters)?;

    // Deterministic Fisher-Yates order
    let mut order: Vec<usize> = (0..train_cached.len()).collect();
    let mut rng = cfg.seed ^ 0xa076_1d64_78bd_642f;
    for i in (1..order.len()).rev() {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let j = ((rng >> 33) as usize) % (i + 1);
        order.swap(i, j);
    }

    let mut ws_opt = if model.gpu_layers_ref().is_some() {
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
        Some(
            GpuQwen3DeepWorkspace::new(model, num_upper, max_t, max_m, cfg.rank)
                .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };

    let accum = cfg.grad_accum_steps.max(1);
    let max_steps = cfg.max_steps.max(1);
    let mut step_losses = Vec::with_capacity(max_steps);
    let mut step_grad_norms = Vec::with_capacity(max_steps);
    let mut cursor = 0usize;
    let mut total_samples_processed = 0usize;
    let mut total_masked_tokens_processed = 0usize;

    for step in 1..=max_steps {
        adapters.zero_grad();
        let mut step_loss_sum = 0.0_f64;
        let mut step_count = 0usize;
        for _ in 0..accum {
            let idx = order[cursor % order.len()];
            cursor += 1;
            let sample = &train_cached[idx];
            total_samples_processed += 1;
            total_masked_tokens_processed += sample.mask_positions.len();
            let loss = if let Some(ws) = ws_opt.as_mut() {
                ws.forward_backward_sample_gpu(
                    model,
                    sample,
                    Some(&mut adapters),
                    layer_start,
                    layer_end,
                    true,
                    None,
                )
                .map_err(|e| e.to_string())?
            } else {
                forward_backward_upper_cpu(
                    model,
                    sample,
                    Some(&mut adapters),
                    layer_start,
                    layer_end,
                    true,
                    None,
                )?
            };
            step_loss_sum += loss;
            step_count += 1;
        }
        let inv_acc = 1.0_f32 / (step_count.max(1) as f32);
        for l in &mut adapters.layers {
            l.o_proj.scale_grad(inv_acc);
            l.gate_proj.scale_grad(inv_acc);
            l.up_proj.scale_grad(inv_acc);
            l.down_proj.scale_grad(inv_acc);
        }
        let gnorm = adapters.clip_grad_norm(cfg.grad_clip_norm);

        let lr = compute_qwen3_lora_step_lr(step, max_steps, cfg.lr, cfg.min_lr, cfg.warmup_steps);
        adapters.adamw_step(step, cfg, lr);
        step_losses.push(step_loss_sum / (step_count.max(1) as f64));
        step_grad_norms.push(gnorm);
    }
    drop(ws_opt);

    let final_dev_val_nll = eval_qwen3_lora_cached_nll(model, dev_val_cached, &mut adapters)?;
    let initial_train_nll = step_losses.first().copied().unwrap_or(0.0);
    let final_train_nll = step_losses.last().copied().unwrap_or(0.0);
    let trainable_params = adapters.total_trainable_params();

    Ok((
        adapters,
        Qwen3DeepLoraTrainReport {
            optimizer_updates: max_steps,
            total_samples_processed,
            total_masked_tokens_processed,
            layer_start,
            layer_end,
            rank: cfg.rank,
            trainable_params,
            initial_train_nll,
            final_train_nll,
            initial_dev_val_nll,
            final_dev_val_nll,
            step_losses,
            step_grad_norms,
        },
    ))
}

/// Exact index-aligned LoRA trainer using an explicit `slot_indices` schedule (`len == max_steps * grad_accum_steps`)
/// and reporting true full-buffer completion-only token-weighted NLL (not `step_losses.first()`).
pub fn train_qwen3_deep_lora_scheduled_rust_cuda(
    model: &ResidentQwen3Encoder,
    train_cached: &[Qwen3CachedPrefixSample],
    slot_indices: &[usize],
    eval_nll_subset: &[Qwen3CachedPrefixSample],
    cfg: &Qwen3DeepLoraConfig,
) -> Result<(Qwen3DeepLoraAdapters, Qwen3DeepLoraTrainReport), String> {
    if train_cached.is_empty() {
        return Err("train_qwen3_deep_lora_scheduled_rust_cuda: empty train_cached".to_string());
    }
    let accum = cfg.grad_accum_steps.max(1);
    let max_steps = cfg.max_steps.max(1);
    let required_slots = accum * max_steps;
    if slot_indices.len() != required_slots {
        return Err(format!(
            "slot_indices len {} != max_steps * grad_accum_steps ({})",
            slot_indices.len(),
            required_slots
        ));
    }
    for &idx in slot_indices {
        if idx >= train_cached.len() {
            return Err(format!(
                "slot_indices entry {idx} out of bounds for train_cached len {}",
                train_cached.len()
            ));
        }
    }
    let layer_start = cfg.layer_start;
    let layer_end = cfg.layer_end;
    let num_upper = layer_end - layer_start + 1;
    let d = model.config.d_model;
    let q_dim = model.config.num_heads * model.config.head_dim;
    let inter = model.config.intermediate_dim;

    let mut adapters = Qwen3DeepLoraAdapters::new(
        layer_start,
        layer_end,
        d,
        q_dim,
        inter,
        cfg.rank,
        cfg.alpha,
        cfg.seed,
    );
    let initial_full_nll = eval_qwen3_lora_cached_nll(model, eval_nll_subset, &mut adapters)?;

    let mut ws_opt = if model.gpu_layers_ref().is_some() {
        let max_t = train_cached
            .iter()
            .chain(eval_nll_subset.iter())
            .map(|s| s.seq_len)
            .max()
            .unwrap_or(1)
            .max(1);
        let max_m = train_cached
            .iter()
            .chain(eval_nll_subset.iter())
            .map(|s| s.mask_positions.len())
            .max()
            .unwrap_or(1)
            .max(1);
        Some(
            GpuQwen3DeepWorkspace::new(model, num_upper, max_t, max_m, cfg.rank)
                .map_err(|e| e.to_string())?,
        )
    } else {
        None
    };

    let mut step_losses = Vec::with_capacity(max_steps);
    let mut step_grad_norms = Vec::with_capacity(max_steps);
    let mut total_samples_processed = 0usize;
    let mut total_masked_tokens_processed = 0usize;

    for step in 1..=max_steps {
        adapters.zero_grad();
        let mut step_loss_sum = 0.0_f64;
        let mut step_count = 0usize;
        for a in 0..accum {
            let idx = slot_indices[(step - 1) * accum + a];
            let sample = &train_cached[idx];
            if sample.mask_positions.is_empty() {
                continue;
            }
            let loss = if let Some(ws) = ws_opt.as_mut() {
                ws.forward_backward_sample_gpu(
                    model,
                    sample,
                    Some(&mut adapters),
                    layer_start,
                    layer_end,
                    true,
                    None,
                )
                .map_err(|e| e.to_string())?
            } else {
                forward_backward_upper_cpu(
                    model,
                    sample,
                    Some(&mut adapters),
                    layer_start,
                    layer_end,
                    true,
                    None,
                )?
            };
            step_loss_sum += loss;
            step_count += 1;
            total_samples_processed += 1;
            total_masked_tokens_processed += sample.mask_positions.len();
        }
        let inv_acc = 1.0_f32 / (step_count.max(1) as f32);
        for l in &mut adapters.layers {
            l.o_proj.scale_grad(inv_acc);
            l.gate_proj.scale_grad(inv_acc);
            l.up_proj.scale_grad(inv_acc);
            l.down_proj.scale_grad(inv_acc);
        }
        let gnorm = adapters.clip_grad_norm(cfg.grad_clip_norm);
        let lr = compute_qwen3_lora_step_lr(step, max_steps, cfg.lr, cfg.min_lr, cfg.warmup_steps);
        adapters.adamw_step(step, cfg, lr);
        step_losses.push(step_loss_sum / (step_count.max(1) as f64));
        step_grad_norms.push(gnorm);
    }
    drop(ws_opt);

    let final_full_nll = eval_qwen3_lora_cached_nll(model, eval_nll_subset, &mut adapters)?;
    let trainable_params = adapters.total_trainable_params();

    Ok((
        adapters,
        Qwen3DeepLoraTrainReport {
            optimizer_updates: max_steps,
            total_samples_processed,
            total_masked_tokens_processed,
            layer_start,
            layer_end,
            rank: cfg.rank,
            trainable_params,
            initial_train_nll: initial_full_nll,
            final_train_nll: final_full_nll,
            initial_dev_val_nll: initial_full_nll,
            final_dev_val_nll: final_full_nll,
            step_losses,
            step_grad_norms,
        },
    ))
}

/// Fold trained LoRA adapters into `ResidentQwen3Encoder` BF16 weights (`L24..=L35`):
/// - Unprojected (`anchor_basis = None`): `W_merged = W_0 + (scale * alpha/r) * B @ A`
/// - Nullspace-projected (`anchor_basis = Some(basis)`): `W_merged = W_0 + (scale * alpha/r) * B @ (A · P_null(H_anchor))`
///
/// Exact `0.0` birth drift is guaranteed whenever `merge_scale == 0.0` or `B == 0`.
pub fn merge_qwen3_lora_into_model(
    model: &mut ResidentQwen3Encoder,
    adapters: &Qwen3DeepLoraAdapters,
    anchor_basis: Option<&Qwen3AnchorNullspaceBasis>,
    merge_scale: f32,
) -> Result<Qwen3DeepLoraMergeReport, String> {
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
        // Project A rows into anchor nullspace twice in f64 for < 1e-15 orthogonality
        let mut a_f64: Vec<f64> = pair.a.iter().map(|&v| v as f64).collect();
        let leak = if let Some(basis) = basis_opt {
            basis.project_matrix_rows_inplace(&mut a_f64, r);
            basis.project_matrix_rows_inplace(&mut a_f64, r);
            basis.relative_leakage(&a_f64, r)
        } else {
            0.0
        };
        let b_f64: Vec<f64> = pair.b.iter().map(|&v| v as f64).collect();
        let factor = DualWoodburyFactorF64 {
            out_dim: out_d,
            in_dim: in_d,
            n: r,
            c_mat: b_f64,
            a_null: a_f64,
        };
        let (merged, dsq) = factor.fold_into_bf16_parallel(base_bf16, eff_scale);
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

        let base_g = model.read_layer_bf16(l, "gate_proj")?;
        let (m_g, dsq_g, leak_g) = fold_one(
            &base_g,
            &layer_ad.gate_proj,
            anchor_basis.map(|b| &b.mlp_in_bases[rel]),
            eff_scale,
        );
        model.write_layer_bf16(l, "gate_proj", &m_g)?;
        tot_delta_sq += dsq_g;
        max_leak = max_leak.max(leak_g);

        let base_u = model.read_layer_bf16(l, "up_proj")?;
        let (m_u, dsq_u, leak_u) = fold_one(
            &base_u,
            &layer_ad.up_proj,
            anchor_basis.map(|b| &b.mlp_in_bases[rel]),
            eff_scale,
        );
        model.write_layer_bf16(l, "up_proj", &m_u)?;
        tot_delta_sq += dsq_u;
        max_leak = max_leak.max(leak_u);

        let base_d = model.read_layer_bf16(l, "down_proj")?;
        let (m_d, dsq_d, leak_d) = fold_one(
            &base_d,
            &layer_ad.down_proj,
            anchor_basis.map(|b| &b.down_proj_bases[rel]),
            eff_scale,
        );
        model.write_layer_bf16(l, "down_proj", &m_d)?;
        tot_delta_sq += dsq_d;
        max_leak = max_leak.max(leak_d);
    }

    Ok(Qwen3DeepLoraMergeReport {
        nullspace_projected: anchor_basis.is_some(),
        merge_scale,
        total_bf16_delta_frob: tot_delta_sq.sqrt(),
        max_f64_nullspace_leakage: max_leak,
        layers_merged: adapters.layers.len(),
    })
}

// ============================================================================
// Mandatory Unit-Test Gate: Finite-Diff Gradient Check (< 1e-3), CPU/CUDA Parity
// (< 1e-4), Nullspace Leakage (< 1e-12), and Exact 0.0 Birth Drift
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::g1j_gpu::Qwen3EncoderConfig;
    use crate::{BackendMode, SwarmGpuEngine, is_cuda_available, max_abs_diff};

    fn mini_qwen3_config() -> Qwen3EncoderConfig {
        Qwen3EncoderConfig {
            vocab_size: 24,
            d_model: 16,
            num_layers: 4,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 4,
            intermediate_dim: 32,
            eps: 1e-6,
            rope_theta: 10000.0,
        }
    }

    fn init_nonzero_qwen3_lora_for_gradcheck(adapters: &mut Qwen3DeepLoraAdapters, seed: u64) {
        let mut s = seed ^ 0x517c_c1b7_2722_0a95;
        let mut next = || -> f32 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u = ((s >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * 0.30
        };
        for l in &mut adapters.layers {
            for p in [&mut l.o_proj, &mut l.gate_proj, &mut l.up_proj, &mut l.down_proj] {
                for v in &mut p.a {
                    *v = next();
                }
                for v in &mut p.b {
                    *v = next();
                }
            }
        }
    }

    fn verify_qwen3_finite_diff_on_engine(mode: BackendMode) -> f64 {
        let engine = SwarmGpuEngine::new(mode).expect("init engine");
        let cfg = mini_qwen3_config();
        let mut model =
            ResidentQwen3Encoder::build_synthetic_mini_qwen3(&engine, cfg.clone(), 42)
                .expect("build synthetic mini-Qwen3");

        // Train upper layers L1..=L3 with L0 frozen (exact mirror of L24..=L35 with L0..L23 frozen)
        let layer_start = 1;
        let layer_end = 3;
        let sample = TrainingSample {
            tokens: vec![1, 5, 9, 13, 17, 3, 21],
            loss_mask: vec![false, true, true, true, true, true],
        };
        let cached =
            cache_qwen3_prefix_samples(&mut model, &[sample], layer_start).expect("cache prefix");
        let sample_c = &cached[0];

        let mut adapters = Qwen3DeepLoraAdapters::new(
            layer_start,
            layer_end,
            cfg.d_model,
            cfg.num_heads * cfg.head_dim,
            cfg.intermediate_dim,
            4,
            8.0,
            777,
        );
        init_nonzero_qwen3_lora_for_gradcheck(&mut adapters, 999);
        adapters.zero_grad();

        let _base_loss = qwen3_lora_forward_backward_sample(&model, sample_c, &mut adapters, true)
            .expect("analytic forward/backward");

        let eps = 3e-3_f32;
        let mut max_tensor_rel_err = 0.0_f64;
        let mut checked_params = 0usize;

        for rel in (0..adapters.layers.len()).rev() {
            for target_idx in 0..4 {
                for is_b in [false, true] {
                    let len = {
                        let p = match target_idx {
                            0 => &adapters.layers[rel].o_proj,
                            1 => &adapters.layers[rel].gate_proj,
                            2 => &adapters.layers[rel].up_proj,
                            _ => &adapters.layers[rel].down_proj,
                        };
                        if is_b { p.b.len() } else { p.a.len() }
                    };
                    let mut diff_sq = 0.0_f64;
                    let mut ref_sq = 0.0_f64;
                    let mut max_abs = 0.0_f64;
                    let step = (len / 10).max(1);
                    for idx in (0..len).step_by(step) {
                        let analytic = {
                            let p = match target_idx {
                                0 => &adapters.layers[rel].o_proj,
                                1 => &adapters.layers[rel].gate_proj,
                                2 => &adapters.layers[rel].up_proj,
                                _ => &adapters.layers[rel].down_proj,
                            };
                            if is_b { p.grad_b[idx] } else { p.grad_a[idx] }
                        } as f64;

                        let mut ad_plus = adapters.clone();
                        let mut ad_minus = adapters.clone();
                        {
                            let p_plus = match target_idx {
                                0 => &mut ad_plus.layers[rel].o_proj,
                                1 => &mut ad_plus.layers[rel].gate_proj,
                                2 => &mut ad_plus.layers[rel].up_proj,
                                _ => &mut ad_plus.layers[rel].down_proj,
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
                                1 => &mut ad_minus.layers[rel].gate_proj,
                                2 => &mut ad_minus.layers[rel].up_proj,
                                _ => &mut ad_minus.layers[rel].down_proj,
                            };
                            if is_b {
                                p_minus.b[idx] -= eps;
                            } else {
                                p_minus.a[idx] -= eps;
                            }
                        }
                        let lp =
                            qwen3_lora_forward_backward_sample(&model, sample_c, &mut ad_plus, false)
                                .expect("fd plus");
                        let lm = qwen3_lora_forward_backward_sample(
                            &model,
                            sample_c,
                            &mut ad_minus,
                            false,
                        )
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
                        "[qwen3 gradcheck {mode:?}] L{} target={target_idx} is_b={is_b}: l2_rel_err={tensor_rel_err:.4e} max_abs={max_abs:.4e} ref_norm={:.4e}",
                        layer_start + rel,
                        ref_sq.sqrt()
                    );
                    assert!(
                        tensor_rel_err < 1e-3,
                        "Qwen3 finite-diff mismatch mode={mode:?} layer={} target={target_idx} is_b={is_b}: l2_rel_err={tensor_rel_err:.6e} max_abs={max_abs:.6e}",
                        layer_start + rel
                    );
                    if tensor_rel_err > max_tensor_rel_err {
                        max_tensor_rel_err = tensor_rel_err;
                    }
                }
            }
        }
        assert!(checked_params >= 120);
        max_tensor_rel_err
    }

    #[test]
    fn deep_qwen3_lora_finite_diff_gradient_check_cpu() {
        let max_err = verify_qwen3_finite_diff_on_engine(BackendMode::Cpu);
        assert!(max_err < 1e-3, "CPU max relative gradient error {max_err}");
    }

    #[test]
    fn deep_qwen3_lora_finite_diff_gradient_check_cuda() {
        if !is_cuda_available() {
            return;
        }
        let max_err = verify_qwen3_finite_diff_on_engine(BackendMode::Cuda);
        assert!(max_err < 1e-3, "CUDA max relative gradient error {max_err}");

        // Direct CPU vs CUDA analytic gradient parity (< 1e-4) across ALL layers L1..=L3 & ALL 4 targets!
        let cfg = mini_qwen3_config();
        let cpu_eng = SwarmGpuEngine::new(BackendMode::Cpu).unwrap();
        let gpu_eng = SwarmGpuEngine::new(BackendMode::Cuda).unwrap();
        let mut cpu_model =
            ResidentQwen3Encoder::build_synthetic_mini_qwen3(&cpu_eng, cfg.clone(), 42).unwrap();
        let mut gpu_model =
            ResidentQwen3Encoder::build_synthetic_mini_qwen3(&gpu_eng, cfg.clone(), 42).unwrap();
        let sample = TrainingSample {
            tokens: vec![1, 5, 9, 13, 17, 3, 21],
            loss_mask: vec![false, true, true, true, true, true],
        };
        let c_cpu = cache_qwen3_prefix_samples(&mut cpu_model, &[sample.clone()], 1).unwrap();
        let c_gpu = cache_qwen3_prefix_samples(&mut gpu_model, &[sample], 1).unwrap();
        assert!(
            max_abs_diff(&c_cpu[0].x_in, &c_gpu[0].x_in) < 1e-4,
            "CPU/CUDA prefix hidden mismatch"
        );
        let mut ad_cpu = Qwen3DeepLoraAdapters::new(
            1,
            3,
            cfg.d_model,
            cfg.num_heads * cfg.head_dim,
            cfg.intermediate_dim,
            4,
            8.0,
            777,
        );
        init_nonzero_qwen3_lora_for_gradcheck(&mut ad_cpu, 999);
        let mut ad_gpu = ad_cpu.clone();
        let loss_cpu =
            qwen3_lora_forward_backward_sample(&cpu_model, &c_cpu[0], &mut ad_cpu, true).unwrap();
        let loss_gpu =
            qwen3_lora_forward_backward_sample(&gpu_model, &c_gpu[0], &mut ad_gpu, true).unwrap();
        assert!(
            (loss_cpu - loss_gpu).abs() < 1e-5,
            "Qwen3 loss mismatch cpu={loss_cpu} gpu={loss_gpu}"
        );
        for rel in 0..ad_cpu.layers.len() {
            let max_d = [
                max_abs_diff(&ad_cpu.layers[rel].o_proj.grad_a, &ad_gpu.layers[rel].o_proj.grad_a),
                max_abs_diff(&ad_cpu.layers[rel].o_proj.grad_b, &ad_gpu.layers[rel].o_proj.grad_b),
                max_abs_diff(
                    &ad_cpu.layers[rel].gate_proj.grad_a,
                    &ad_gpu.layers[rel].gate_proj.grad_a,
                ),
                max_abs_diff(
                    &ad_cpu.layers[rel].gate_proj.grad_b,
                    &ad_gpu.layers[rel].gate_proj.grad_b,
                ),
                max_abs_diff(
                    &ad_cpu.layers[rel].up_proj.grad_a,
                    &ad_gpu.layers[rel].up_proj.grad_a,
                ),
                max_abs_diff(
                    &ad_cpu.layers[rel].up_proj.grad_b,
                    &ad_gpu.layers[rel].up_proj.grad_b,
                ),
                max_abs_diff(
                    &ad_cpu.layers[rel].down_proj.grad_a,
                    &ad_gpu.layers[rel].down_proj.grad_a,
                ),
                max_abs_diff(
                    &ad_cpu.layers[rel].down_proj.grad_b,
                    &ad_gpu.layers[rel].down_proj.grad_b,
                ),
            ]
            .into_iter()
            .fold(0.0_f32, f32::max);
            assert!(
                max_d < 1e-4,
                "Qwen3 CPU/CUDA grad parity mismatch at rel={rel}: {max_d}"
            );
        }
    }

    #[test]
    fn deep_qwen3_nullspace_orthogonality_and_zero_birth_drift() {
        let engine = SwarmGpuEngine::new(BackendMode::Auto).expect("init engine");
        let cfg = mini_qwen3_config();
        let mut model =
            ResidentQwen3Encoder::build_synthetic_mini_qwen3(&engine, cfg.clone(), 123).unwrap();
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
        let cap = capture_qwen3_anchor_activations(&mut model, &anchors, 1, 3, 64).unwrap();
        let basis = build_qwen3_anchor_nullspace_basis(&cap, 6, 8, 0.99);
        assert!(basis.lm_head_basis.rank() > 0);
        assert!(basis.o_proj_bases[0].rank() > 0);
        assert!(basis.mlp_in_bases[0].rank() > 0);
        assert!(basis.down_proj_bases[0].rank() > 0);

        // 2. Verify exact 0.0 birth drift for zero-B LoRA AND scale=0.0 merge
        let base_logits = model.forward_last_logits(&[1, 5, 9]).unwrap();
        let lora_zero = Qwen3DeepLoraAdapters::new(
            1,
            3,
            cfg.d_model,
            cfg.num_heads * cfg.head_dim,
            cfg.intermediate_dim,
            4,
            4.0,
            55,
        );
        let merge_zero =
            merge_qwen3_lora_into_model(&mut model, &lora_zero, Some(&basis), 1.0).unwrap();
        assert_eq!(merge_zero.total_bf16_delta_frob, 0.0);
        let birth_logits = model.forward_last_logits(&[1, 5, 9]).unwrap();
        assert_eq!(max_abs_diff(&base_logits, &birth_logits), 0.0);

        // 3. Engine A: optimizer_updates == 0 & f64 nullspace leakage < 1e-12
        let forge_c = cache_qwen3_prefix_samples(&mut model, &forge, 1).unwrap();
        let snap = model.snapshot_upper_weights(1, 3).unwrap();
        let alg_cfg = Qwen3DeepAlgebraicConfig {
            layer_start: 1,
            layer_end: 3,
            scale_candidates: vec![0.02, 0.05, 0.12, 0.25, 0.5, 1.0],
            ..Default::default()
        };
        let alg_rep =
            compile_qwen3_deep_algebraic_weights(&mut model, &forge_c, &forge_c, &basis, &alg_cfg)
                .unwrap();
        assert_eq!(alg_rep.optimizer_updates, 0);
        assert!(
            alg_rep.max_f64_nullspace_leakage < 1e-12,
            "Engine A nullspace leakage {}",
            alg_rep.max_f64_nullspace_leakage
        );
        assert!(alg_rep.compiled_dev_val_nll <= alg_rep.base_dev_val_nll);

        // 4. Engine B: train LoRA, verify exact 0.0 birth drift at scale=0.0, loss drop, and < 1e-12 nullspace leakage
        model.restore_upper_weights(&snap).unwrap();
        let lora_cfg = Qwen3DeepLoraConfig {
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
            train_qwen3_deep_lora_rust_cuda(&model, &forge_c, &forge_c, &lora_cfg).unwrap();
        assert_eq!(train_rep.optimizer_updates, 10);
        assert!(
            train_rep.final_dev_val_nll < train_rep.initial_dev_val_nll,
            "Qwen3 LoRA should reduce loss: init={} final={}",
            train_rep.initial_dev_val_nll,
            train_rep.final_dev_val_nll
        );
        let merge_scale_zero =
            merge_qwen3_lora_into_model(&mut model, &trained, Some(&basis), 0.0).unwrap();
        assert_eq!(merge_scale_zero.total_bf16_delta_frob, 0.0);
        let scale0_logits = model.forward_last_logits(&[1, 5, 9]).unwrap();
        assert_eq!(max_abs_diff(&base_logits, &scale0_logits), 0.0);

        let merge_null =
            merge_qwen3_lora_into_model(&mut model, &trained, Some(&basis), 1.0).unwrap();
        assert!(merge_null.nullspace_projected);
        assert!(merge_null.total_bf16_delta_frob > 0.0);
        assert!(
            merge_null.max_f64_nullspace_leakage < 1e-12,
            "Engine B nullproj leakage {}",
            merge_null.max_f64_nullspace_leakage
        );
    }

    #[test]
    fn deep_qwen3_cuda_hd128_long_seq_determinism_parity_and_snapshot_invariance() {
        if !is_cuda_available() {
            return;
        }
        // Real Qwen3-8B head_dim=128 with T=96 to strictly verify zero warp race in GQA attention
        // and RMSNorm kernels, CPU/CUDA loss+grad parity, and bit-exact snapshot/restore invariance.
        let cfg = Qwen3EncoderConfig {
            vocab_size: 48,
            d_model: 256,
            num_layers: 3,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 128,
            intermediate_dim: 512,
            eps: 1e-6,
            rope_theta: 1_000_000.0,
        };
        let eng_gpu = SwarmGpuEngine::new(BackendMode::Cuda).expect("cuda engine");
        let eng_cpu = SwarmGpuEngine::new(BackendMode::Cpu).expect("cpu engine");
        let mut m_gpu =
            ResidentQwen3Encoder::build_synthetic_mini_qwen3(&eng_gpu, cfg.clone(), 2026)
                .expect("gpu mini qwen3");
        let mut m_cpu =
            ResidentQwen3Encoder::build_synthetic_mini_qwen3(&eng_cpu, cfg.clone(), 2026)
                .expect("cpu mini qwen3");

        let tokens: Vec<u32> = (0..97).map(|i| ((i * 7 + 3) % cfg.vocab_size) as u32).collect();
        let loss_mask: Vec<bool> = (0..96).map(|i| i >= 24).collect();
        let sample = TrainingSample { tokens, loss_mask };
        let c_gpu = cache_qwen3_prefix_samples(&mut m_gpu, std::slice::from_ref(&sample), 1)
            .expect("cache gpu");
        let c_cpu = cache_qwen3_prefix_samples(&mut m_cpu, &[sample], 1).expect("cache cpu");

        // 1. Exact determinism across 3 consecutive GPU NLL evaluations
        let nll1 = eval_qwen3_cached_samples_nll(&m_gpu, &c_gpu, 1, 2).unwrap();
        let nll2 = eval_qwen3_cached_samples_nll(&m_gpu, &c_gpu, 1, 2).unwrap();
        let nll3 = eval_qwen3_cached_samples_nll(&m_gpu, &c_gpu, 1, 2).unwrap();
        assert_eq!(nll1, nll2, "CUDA hd=128 T=96 NLL non-deterministic: {nll1} vs {nll2}");
        assert_eq!(nll1, nll3, "CUDA hd=128 T=96 NLL non-deterministic: {nll1} vs {nll3}");

        // 2. CPU vs CUDA forward + backward gradient parity at hd=128, T=96 (using identical cached x_in)
        let mut ad_gpu = Qwen3DeepLoraAdapters::new(1, 2, 256, 512, 512, 4, 8.0, 123);
        init_nonzero_qwen3_lora_for_gradcheck(&mut ad_gpu, 456);
        let mut ad_cpu = ad_gpu.clone();
        ad_gpu.zero_grad();
        ad_cpu.zero_grad();
        let l_gpu = qwen3_lora_forward_backward_sample(&m_gpu, &c_gpu[0], &mut ad_gpu, true).unwrap();
        let l_cpu = qwen3_lora_forward_backward_sample(&m_cpu, &c_gpu[0], &mut ad_cpu, true).unwrap();
        assert!(
            (l_gpu - l_cpu).abs() < 1e-4,
            "hd=128 T=96 GPU/CPU loss mismatch: gpu={l_gpu} cpu={l_cpu}"
        );
        // Also check prefix-cached CPU vs GPU loss agrees within BF16 TensorCore tolerance (< 1e-2)
        let l_cpu_own_prefix = eval_qwen3_cached_samples_nll(&m_cpu, &c_cpu, 1, 2).unwrap();
        assert!(
            (nll1 - l_cpu_own_prefix).abs() < 1e-2,
            "hd=128 T=96 prefix BF16-TC vs CPU loss diff: gpu={nll1} cpu={l_cpu_own_prefix}"
        );
        let mut max_gdiff = 0.0_f32;
        for (lg, lc) in ad_gpu.layers.iter().zip(ad_cpu.layers.iter()) {
            for (pg, pc) in [
                (&lg.o_proj, &lc.o_proj),
                (&lg.gate_proj, &lc.gate_proj),
                (&lg.up_proj, &lc.up_proj),
                (&lg.down_proj, &lc.down_proj),
            ] {
                max_gdiff = max_gdiff.max(max_abs_diff(&pg.grad_a, &pc.grad_a));
                max_gdiff = max_gdiff.max(max_abs_diff(&pg.grad_b, &pc.grad_b));
            }
        }
        assert!(
            max_gdiff < 1e-3,
            "hd=128 T=96 GPU/CPU grad mismatch: max_abs_diff={max_gdiff}"
        );

        // 3. Bit-exact snapshot -> mutate -> restore invariance on GPU
        let snap = m_gpu.snapshot_upper_weights(1, 2).unwrap();
        let base_logits = m_gpu.forward_last_logits(&[1, 5, 9, 13, 17]).unwrap();
        let zeros_o = vec![0u16; snap.layers[0].o_proj.len()];
        m_gpu.write_layer_bf16(1, "o_proj", &zeros_o).unwrap();
        let nll_mut = eval_qwen3_cached_samples_nll(&m_gpu, &c_gpu, 1, 2).unwrap();
        assert!((nll_mut - nll1).abs() > 1e-4);
        m_gpu.restore_upper_weights(&snap).unwrap();
        let nll_restored = eval_qwen3_cached_samples_nll(&m_gpu, &c_gpu, 1, 2).unwrap();
        let restored_logits = m_gpu.forward_last_logits(&[1, 5, 9, 13, 17]).unwrap();
        assert_eq!(nll_restored, nll1, "restore_upper_weights changed NLL!");
        assert_eq!(
            max_abs_diff(&base_logits, &restored_logits),
            0.0,
            "restore_upper_weights changed forward_last_logits!"
        );
    }

    #[test]
    fn qwen3_lora_step_lr_none_matches_legacy_bit_for_bit() {
        assert_eq!(Qwen3DeepLoraConfig::default().warmup_steps, None);
        let lr = 2.0e-4_f32;
        let min_lr = 2.0e-5_f32;

        for max_steps in [28usize, 9usize] {
            let legacy_warmup = (max_steps / 10).max(1);
            for step in 1..=max_steps {
                let legacy = if step <= legacy_warmup {
                    lr * (step as f32) / (legacy_warmup as f32)
                } else {
                    let prog = ((step - legacy_warmup) as f32)
                        / ((max_steps - legacy_warmup).max(1) as f32);
                    let cos_w = 0.5 * (1.0 + (std::f32::consts::PI * prog).cos());
                    min_lr + (lr - min_lr) * cos_w
                };
                let got = compute_qwen3_lora_step_lr(step, max_steps, lr, min_lr, None);
                assert_eq!(
                    got.to_bits(),
                    legacy.to_bits(),
                    "warmup_steps=None mismatch at max_steps={max_steps}, step={step}: got={got} legacy={legacy}"
                );
            }
        }
    }

    #[test]
    fn qwen3_lora_step_lr_zero_warmup_pure_cosine_decay() {
        let lr = 2.0e-4_f32;
        let min_lr = 2.0e-5_f32;

        for max_steps in [28usize, 9usize] {
            let lrs: Vec<f32> = (1..=max_steps)
                .map(|s| compute_qwen3_lora_step_lr(s, max_steps, lr, min_lr, Some(0)))
                .collect();
            assert_eq!(lrs[0], lr, "step 1 must equal lr for Some(0)");
            assert_eq!(
                *lrs.last().unwrap(),
                min_lr,
                "final step must equal min_lr for Some(0)"
            );
            for i in 1..lrs.len() {
                assert!(
                    lrs[i] < lrs[i - 1],
                    "Some(0) must strictly decrease on max_steps={max_steps}: step {} ({}) >= step {} ({})",
                    i + 1,
                    lrs[i],
                    i,
                    lrs[i - 1]
                );
                let prog = (i as f32) / ((max_steps - 1) as f32);
                let expected =
                    min_lr + (lr - min_lr) * 0.5 * (1.0 + (std::f32::consts::PI * prog).cos());
                assert_eq!(lrs[i].to_bits(), expected.to_bits());
            }
        }
        assert_eq!(compute_qwen3_lora_step_lr(1, 1, lr, min_lr, Some(0)), lr);
    }

    #[test]
    fn qwen3_lora_step_lr_explicit_warmup_three_linear_then_cosine() {
        let lr = 3.0e-4_f32;
        let min_lr = 3.0e-5_f32;
        let max_steps = 15usize;

        let lrs: Vec<f32> = (1..=max_steps)
            .map(|s| compute_qwen3_lora_step_lr(s, max_steps, lr, min_lr, Some(3)))
            .collect();

        // Steps 1..=3: linear warmup lr/3, 2*lr/3, lr
        assert_eq!(lrs[0].to_bits(), (lr * 1.0 / 3.0).to_bits());
        assert_eq!(lrs[1].to_bits(), (lr * 2.0 / 3.0).to_bits());
        assert_eq!(lrs[2].to_bits(), (lr * 3.0 / 3.0).to_bits());
        assert!((lrs[0] - lr / 3.0).abs() < 1e-10);
        assert!((lrs[1] - 2.0 * lr / 3.0).abs() < 1e-10);
        assert_eq!(lrs[2], lr);

        // Steps 4..=15: monotonic cosine decay from lr to min_lr
        for step in 4..=max_steps {
            let idx = step - 1;
            assert!(
                lrs[idx] < lrs[idx - 1],
                "cosine decay must strictly decrease at step {step}: {} >= {}",
                lrs[idx],
                lrs[idx - 1]
            );
            let prog = ((step - 3) as f32) / ((max_steps - 3) as f32);
            let expected =
                min_lr + (lr - min_lr) * 0.5 * (1.0 + (std::f32::consts::PI * prog).cos());
            assert_eq!(lrs[idx].to_bits(), expected.to_bits());
        }
        // Midpoint step 9 has prog = 6/12 = 0.5 -> 0.5 * (lr + min_lr)
        assert!((lrs[8] - 0.5 * (lr + min_lr)).abs() < 1e-8);
        assert_eq!(lrs[max_steps - 1], min_lr);
    }
}
