// Pure-CUDA C kernel implementation for swarm-cuda.
// Supports runtime compilation via `nvcc --ptx`.
// No external dependencies, strictly C/C++98/C++11 compatible CUDA device code.

#ifndef __CUDACC_RTC__
#include <math.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

// Exact Abramowitz & Stegun erf formula for maximum portable parity with CPU reference
__device__ __forceinline__ float exact_erf_f32(float x) {
    float sign = (x < 0.0f) ? -1.0f : 1.0f;
    float a = fabsf(x);
    float t = 1.0f / (1.0f + 0.3275911f * a);
    float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t - 0.284496736f) * t
                  + 0.254829592f) * t;
    return sign * (1.0f - poly * expf(-a * a));
}

// Exact PyTorch F.gelu(..., approximate="none") = 0.5 * x * (1 + erf(x / sqrt(2)))
__device__ __forceinline__ float gelu_f32_dev(float x) {
    const float INV_SQRT_2 = 0.70710678118654752440f;
    return 0.5f * x * (1.0f + exact_erf_f32(x * INV_SQRT_2));
}

// SiLU activation: x / (1 + exp(-x))
__device__ __forceinline__ float silu_f32_dev(float x) {
    return x / (1.0f + expf(-x));
}

// 1. RWKV-7 recurrent state step:
// S_t = S_{t-1} * w + (S_{t-1} * a) * b^T + v * k^T
// y = S_t * r
//
// Shape layout:
// state: [batch, heads, head_dim, head_dim]
// w, a, b, v, k, r, out_y: [batch, heads, head_dim]
__global__ void rwkv7_wkv_step_f32(
    float* __restrict__ state,
    const float* __restrict__ w,
    const float* __restrict__ a,
    const float* __restrict__ b,
    const float* __restrict__ v,
    const float* __restrict__ k,
    const float* __restrict__ r,
    float* __restrict__ out_y,
    int batch,
    int heads,
    int head_dim
) {
    int total_rows = batch * heads * head_dim;
    int global_row = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_row >= total_rows) return;

    int bh = global_row / head_dim;
    int i = global_row % head_dim;

    int vec_base = bh * head_dim;
    int mat_base = bh * head_dim * head_dim + i * head_dim;

    // 1. Compute u_i = sum_c S_{t-1}[i, c] * a[c]
    float u_i = 0.0f;
    for (int c = 0; c < head_dim; ++c) {
        u_i += state[mat_base + c] * a[vec_base + c];
    }

    float v_i = v[vec_base + i];

    // 2. Update S_t[i, j] = S_{t-1}[i, j] * w[j] + u_i * b[j] + v_i * k[j]
    // 3. Simultaneously accumulate readout y[i] = sum_j S_t[i, j] * r[j]
    float y_i = 0.0f;
    for (int j = 0; j < head_dim; ++j) {
        float s_prev = state[mat_base + j];
        float w_j = w[vec_base + j];
        float b_j = b[vec_base + j];
        float k_j = k[vec_base + j];

        float s_new = s_prev * w_j + u_i * b_j + v_i * k_j;
        state[mat_base + j] = s_new;
        y_i += s_new * r[vec_base + j];
    }

    out_y[vec_base + i] = y_i;
}

// 2. Gated DeltaNet state step:
// S_t = alpha * S_{t-1} * (I - beta * k k^T) + beta * v k^T
//     = alpha * S_{t-1} + beta * (v - alpha * (S_{t-1} * k)) k^T
// y = S_t * q
//
// Shape layout:
// state: [batch, d_v, d_k]
// k, q: [batch, d_k]
// v, out_y: [batch, d_v]
// alpha, beta: [batch]
__global__ void gdn_state_step_f32(
    float* __restrict__ state,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    const float* __restrict__ q,
    float* __restrict__ out_y,
    int batch,
    int d_v,
    int d_k
) {
    int total_rows = batch * d_v;
    int global_row = blockIdx.x * blockDim.x + threadIdx.x;
    if (global_row >= total_rows) return;

    int b = global_row / d_v;
    int i = global_row % d_v;

    float a_val = alpha[b];
    float b_val = beta[b];

    int k_base = b * d_k;
    int v_idx = b * d_v + i;
    int mat_base = b * d_v * d_k + i * d_k;

    // Compute u_i = sum_c S_{t-1}[i, c] * k[c]
    float u_i = 0.0f;
    for (int c = 0; c < d_k; ++c) {
        u_i += state[mat_base + c] * k[k_base + c];
    }

    float delta_i = b_val * (v[v_idx] - a_val * u_i);

    // Update S_t[i, j] and compute readout y_i = sum_j S_t[i, j] * q[j]
    float y_i = 0.0f;
    for (int j = 0; j < d_k; ++j) {
        float s_new = a_val * state[mat_base + j] + delta_i * k[k_base + j];
        state[mat_base + j] = s_new;
        y_i += s_new * q[k_base + j];
    }

    out_y[v_idx] = y_i;
}

// 3. Qwen3-8B / CLM-v0.1-8B inference primitives:
// 3a. RMSNorm (1 block per row, warp+shared reduction):
// y_{b, j} = (x_{b, j} / sqrt(mean(x_{b}^2) + eps)) * weight[j]
__global__ void qwen3_rmsnorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ out,
    int batch,
    int hidden_dim,
    float eps
) {
    int b = blockIdx.x;
    if (b >= batch) return;

    int tid = threadIdx.x;
    int nthreads = blockDim.x;
    int base = b * hidden_dim;

    float sum_sq = 0.0f;
    if ((hidden_dim & 3) == 0) {
        int vec_dim = hidden_dim >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x + base);
        for (int j = tid; j < vec_dim; j += nthreads) {
            float4 v = x4[j];
            sum_sq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
    } else {
        for (int j = tid; j < hidden_dim; j += nthreads) {
            float val = x[base + j];
            sum_sq += val * val;
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_sq += __shfl_down_sync(0xffffffff, sum_sq, offset);
    }
    __shared__ float sh_reduce[32];
    int lane = tid & 31;
    int warp_id = tid >> 5;
    if (lane == 0) {
        sh_reduce[warp_id] = sum_sq;
    }
    __syncthreads();

    if (warp_id == 0) {
        int num_warps = (nthreads + 31) >> 5;
        float v = (tid < num_warps) ? sh_reduce[tid] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            v += __shfl_down_sync(0xffffffff, v, offset);
        }
        if (tid == 0) {
            float mean_sq = v / (float)hidden_dim;
            sh_reduce[0] = 1.0f / sqrtf(mean_sq + eps);
        }
    }
    __syncthreads();

    float inv_rms = sh_reduce[0];
    if ((hidden_dim & 3) == 0) {
        int vec_dim = hidden_dim >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x + base);
        const float4* w4 = reinterpret_cast<const float4*>(weight);
        float4* o4 = reinterpret_cast<float4*>(out + base);
        for (int j = tid; j < vec_dim; j += nthreads) {
            float4 xv = x4[j];
            float4 wv = w4[j];
            float4 ov;
            ov.x = xv.x * inv_rms * wv.x;
            ov.y = xv.y * inv_rms * wv.y;
            ov.z = xv.z * inv_rms * wv.z;
            ov.w = xv.w * inv_rms * wv.w;
            o4[j] = ov;
        }
    } else {
        for (int j = tid; j < hidden_dim; j += nthreads) {
            out[base + j] = x[base + j] * inv_rms * weight[j];
        }
    }
}

// 3b. SwiGLU activation:
// out[idx] = silu(gate[idx]) * up[idx]
__global__ void qwen3_swiglu_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int total_elements
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_elements) return;

    out[idx] = silu_f32_dev(gate[idx]) * up[idx];
}

// 3c. Rotary Position Embedding (RoPE):
// Applies 2D rotary embedding to paired consecutive head dimensions
__global__ void qwen3_rope_f32(
    const float* __restrict__ x,
    float* __restrict__ out,
    const int* __restrict__ positions,
    int default_pos,
    int batch,
    int num_heads,
    int head_dim,
    float theta_base
) {
    int total_pairs = batch * num_heads * (head_dim / 2);
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_pairs) return;

    int half_d = head_dim / 2;
    int pair_idx = idx % half_d;
    int bh = idx / half_d;
    int b = bh / num_heads;
    int h = bh % num_heads;

    int pos = positions ? positions[b] : default_pos;

    // theta = theta_base ^ (-2 * pair_idx / head_dim)
    float exponent = -2.0f * (float)pair_idx / (float)head_dim;
    float theta = powf(theta_base, exponent);
    float angle = (float)pos * theta;
    float c = cosf(angle);
    float s = sinf(angle);

    int elem0 = b * (num_heads * head_dim) + h * head_dim + 2 * pair_idx;
    int elem1 = elem0 + 1;

    float x0 = x[elem0];
    float x1 = x[elem1];

    out[elem0] = x0 * c - x1 * s;
    out[elem1] = x0 * s + x1 * c;
}

__device__ __forceinline__ float warp_dot_f32(
    const float* __restrict__ xr,
    const float* __restrict__ wr,
    int in_features,
    int lane
) {
    float acc = 0.0f;
    if (((in_features & 3) == 0) &&
        ((((size_t)xr | (size_t)wr) & 15u) == 0)) {
        int vec = in_features >> 2;
        const float4* xv = reinterpret_cast<const float4*>(xr);
        const float4* wv = reinterpret_cast<const float4*>(wr);
        for (int i = lane; i < vec; i += 32) {
            float4 a = xv[i];
            float4 w = wv[i];
            acc += a.x * w.x + a.y * w.y + a.z * w.z + a.w * w.w;
        }
    } else {
        for (int i = lane; i < in_features; i += 32) {
            acc += xr[i] * wr[i];
        }
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffff, acc, offset);
    }
    return acc;
}

// 4. Projection.head linear layer + exact GELU:
// Y = GELU(X * W^T + b)  (1 warp per output element, 8 warps per 256-thread block)
__global__ void projection_linear_gelu_f32(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int batch,
    int in_features,
    int out_features
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int idx = blockIdx.x * 8 + warp_id;
    int total = batch * out_features;
    if (idx >= total) return;

    int b = idx / out_features;
    int o = idx % out_features;

    float acc = warp_dot_f32(
        x + (size_t)b * (size_t)in_features,
        weight + (size_t)o * (size_t)in_features,
        in_features,
        lane
    );
    if (lane == 0) {
        if (bias != NULL) acc += bias[o];
        out[idx] = gelu_f32_dev(acc);
    }
}

// 4b. Projection.head linear layer (without activation):
// Y = X * W^T + b  (1 warp per output element, 8 warps per 256-thread block)
__global__ void projection_linear_f32(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int batch,
    int in_features,
    int out_features
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int idx = blockIdx.x * 8 + warp_id;
    int total = batch * out_features;
    if (idx >= total) return;

    int b = idx / out_features;
    int o = idx % out_features;

    float acc = warp_dot_f32(
        x + (size_t)b * (size_t)in_features,
        weight + (size_t)o * (size_t)in_features,
        in_features,
        lane
    );
    if (lane == 0) {
        if (bias != NULL) acc += bias[o];
        out[idx] = acc;
    }
}

// 4c. 1D LayerNorm (1 block per row, warp+shared reduction): (x - mean) / sqrt(var + eps) * weight + bias
__global__ void layernorm_1d_f32(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int batch,
    int dim,
    float eps
) {
    int b = blockIdx.x;
    if (b >= batch) return;

    int tid = threadIdx.x;
    int nthreads = blockDim.x;
    int base = b * dim;

    float sum = 0.0f;
    if ((dim & 3) == 0) {
        int vec_dim = dim >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x + base);
        for (int j = tid; j < vec_dim; j += nthreads) {
            float4 v = x4[j];
            sum += v.x + v.y + v.z + v.w;
        }
    } else {
        for (int j = tid; j < dim; j += nthreads) {
            sum += x[base + j];
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    __shared__ float sh_reduce[32];
    int lane = tid & 31;
    int warp_id = tid >> 5;
    if (lane == 0) {
        sh_reduce[warp_id] = sum;
    }
    __syncthreads();

    if (warp_id == 0) {
        int num_warps = (nthreads + 31) >> 5;
        float v = (tid < num_warps) ? sh_reduce[tid] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            v += __shfl_down_sync(0xffffffff, v, offset);
        }
        if (tid == 0) {
            sh_reduce[0] = v / (float)dim;
        }
    }
    __syncthreads();
    float mean = sh_reduce[0];

    float sum_sq = 0.0f;
    if ((dim & 3) == 0) {
        int vec_dim = dim >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x + base);
        for (int j = tid; j < vec_dim; j += nthreads) {
            float4 v = x4[j];
            float d0 = v.x - mean;
            float d1 = v.y - mean;
            float d2 = v.z - mean;
            float d3 = v.w - mean;
            sum_sq += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
        }
    } else {
        for (int j = tid; j < dim; j += nthreads) {
            float diff = x[base + j] - mean;
            sum_sq += diff * diff;
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_sq += __shfl_down_sync(0xffffffff, sum_sq, offset);
    }
    if (lane == 0) {
        sh_reduce[warp_id] = sum_sq;
    }
    __syncthreads();

    if (warp_id == 0) {
        int num_warps = (nthreads + 31) >> 5;
        float v = (tid < num_warps) ? sh_reduce[tid] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            v += __shfl_down_sync(0xffffffff, v, offset);
        }
        if (tid == 0) {
            float var = v / (float)dim;
            sh_reduce[0] = 1.0f / sqrtf(var + eps);
        }
    }
    __syncthreads();
    float inv_std = sh_reduce[0];

    if ((dim & 3) == 0 && weight != NULL && bias != NULL) {
        int vec_dim = dim >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x + base);
        const float4* w4 = reinterpret_cast<const float4*>(weight);
        const float4* b4 = reinterpret_cast<const float4*>(bias);
        float4* o4 = reinterpret_cast<float4*>(out + base);
        for (int j = tid; j < vec_dim; j += nthreads) {
            float4 xv = x4[j];
            float4 wv = w4[j];
            float4 bv = b4[j];
            float4 ov;
            ov.x = (xv.x - mean) * inv_std * wv.x + bv.x;
            ov.y = (xv.y - mean) * inv_std * wv.y + bv.y;
            ov.z = (xv.z - mean) * inv_std * wv.z + bv.z;
            ov.w = (xv.w - mean) * inv_std * wv.w + bv.w;
            o4[j] = ov;
        }
    } else {
        for (int j = tid; j < dim; j += nthreads) {
            float w = (weight != NULL) ? weight[j] : 1.0f;
            float bi = (bias != NULL) ? bias[j] : 0.0f;
            out[base + j] = (x[base + j] - mean) * inv_std * w + bi;
        }
    }
}

// 4d. In-place GELU: x[i] = gelu(x[i])
__global__ void gelu_inplace_f32(
    float* __restrict__ x,
    int total
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        x[idx] = gelu_f32_dev(x[idx]);
    }
}

// 4e. L2 normalization and logit_scale multiplication (1 block per row):
// out = (x / max(norm(x), 1e-12)) * logit_scale
__global__ void l2_normalize_scale_f32(
    const float* __restrict__ x,
    float* __restrict__ out,
    int batch,
    int dim,
    float logit_scale
) {
    int b = blockIdx.x;
    if (b >= batch) return;

    int tid = threadIdx.x;
    int nthreads = blockDim.x;
    int base = b * dim;
    float sum_sq = 0.0f;
    for (int j = tid; j < dim; j += nthreads) {
        float val = x[base + j];
        sum_sq += val * val;
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_sq += __shfl_down_sync(0xffffffff, sum_sq, offset);
    }
    __shared__ float sh_reduce[32];
    int lane = tid & 31;
    int warp_id = tid >> 5;
    if (lane == 0) {
        sh_reduce[warp_id] = sum_sq;
    }
    __syncthreads();

    if (warp_id == 0) {
        int num_warps = (nthreads + 31) >> 5;
        float v = (tid < num_warps) ? sh_reduce[tid] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            v += __shfl_down_sync(0xffffffff, v, offset);
        }
        if (tid == 0) {
            float norm = sqrtf(v);
            if (norm < 1e-12f) {
                norm = 1e-12f;
            }
            sh_reduce[0] = logit_scale / norm;
        }
    }
    __syncthreads();

    float inv_norm = sh_reduce[0];
    for (int j = tid; j < dim; j += nthreads) {
        out[base + j] = x[base + j] * inv_norm;
    }
}

// 5. Elementwise in-place vector addition: y[i] += x[i]
__global__ void vector_add_f32(
    float* __restrict__ y,
    const float* __restrict__ x,
    int total
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        y[idx] += x[idx];
    }
}

// 6. Squared ReLU: out[i] = max(0.0f, x[i])^2
__global__ void squared_relu_f32(
    const float* __restrict__ x,
    float* __restrict__ out,
    int total
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        float val = fmaxf(0.0f, x[idx]);
        out[idx] = val * val;
    }
}

// 7. Sigmoid gate: out[i] = x[i] * (1.0f / (1.0f + expf(-g[i])))
__global__ void sigmoid_gate_f32(
    const float* __restrict__ x,
    const float* __restrict__ g,
    float* __restrict__ out,
    int total
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        float sig = 1.0f / (1.0f + expf(-g[idx]));
        out[idx] = x[idx] * sig;
    }
}

// 8. BF16 (u16) -> F32 conversion on device
__global__ void bf16_to_f32(
    const unsigned short* __restrict__ src,
    float* __restrict__ dst,
    int total
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        unsigned int bits = ((unsigned int)src[idx]) << 16;
        dst[idx] = __uint_as_float(bits);
    }
}

// 9. Add bias vector [cols] to every row of x [rows, cols] in-place
__global__ void add_bias_rows_f32(
    float* __restrict__ x,
    const float* __restrict__ bias,
    int rows,
    int cols
) {
    int total = rows * cols;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        x[idx] += bias[idx % cols];
    }
}

// 10. In-place tanh and sigmoid
__global__ void tanh_inplace_f32(
    float* __restrict__ x,
    int total
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        x[idx] = tanhf(x[idx]);
    }
}

__global__ void sigmoid_inplace_f32(
    float* __restrict__ x,
    int total
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        float v = x[idx];
        x[idx] = (v >= 0.0f) ? (1.0f / (1.0f + expf(-v))) : (expf(v) / (1.0f + expf(v)));
    }
}

// 11. Copy last row of [rows, cols] into dst [cols]
__global__ void copy_last_row_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int rows,
    int cols
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < cols && rows > 0) {
        dst[c] = src[(rows - 1) * cols + c];
    }
}

// 12. RWKV-7 G1j token-shift mix over sequence [T, C]:
// prev[t] = (t == 0) ? prev_state[c] : norm_seq[(t - 1) * C + c]
// out_mixed[t, c] = norm_seq[t, c] + (prev[t] - norm_seq[t, c]) * x_factor[c]
__global__ void rwkv7_token_shift_seq_f32(
    const float* __restrict__ norm_seq,
    const float* __restrict__ prev_state,
    const float* __restrict__ x_factor,
    float* __restrict__ out_mixed,
    int T,
    int C
) {
    int total = T * C;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int t = idx / C;
    int c = idx % C;
    float cur = norm_seq[idx];
    float prev = (t == 0) ? prev_state[c] : norm_seq[(t - 1) * C + c];
    out_mixed[idx] = cur + (prev - cur) * x_factor[c];
}

// 12b. Fused RWKV-7 G1j token-shift + F32->BF16 RNE conversion
__global__ void rwkv7_token_shift_seq_bf16_f32(
    const float* __restrict__ norm_seq,
    const float* __restrict__ prev_state,
    const float* __restrict__ x_factor,
    unsigned short* __restrict__ out_bf16,
    int T,
    int C
) {
    int total = T * C;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int t = idx / C;
    int c = idx % C;
    float cur = norm_seq[idx];
    float prev = (t == 0) ? prev_state[c] : norm_seq[(t - 1) * C + c];
    float mixed = cur + (prev - cur) * x_factor[c];
    unsigned int bits = __float_as_uint(mixed);
    unsigned int lsb = (bits >> 16) & 1u;
    out_bf16[idx] = (unsigned short)((bits + (0x7fffu + lsb)) >> 16);
}

// 13. RWKV-7 G1j decay activation: w_exp[t, c] = exp(-0.60653067 * sigmoid(w_raw[t, c] + bias[c]))
__global__ void rwkv7_decay_exp_seq_f32(
    const float* __restrict__ w_raw,
    const float* __restrict__ bias,
    float* __restrict__ w_exp,
    int T,
    int C
) {
    int total = T * C;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int c = idx % C;
    float val = w_raw[idx] + bias[c];
    float sig = (val >= 0.0f) ? (1.0f / (1.0f + expf(-val))) : (expf(val) / (1.0f + expf(val)));
    w_exp[idx] = expf(-0.60653067f * sig);
}

// 14. RWKV-7 G1j a activation: a_out[t, c] = sigmoid(a_raw[t, c] + bias[c])
__global__ void rwkv7_a_act_seq_f32(
    const float* __restrict__ a_raw,
    const float* __restrict__ bias,
    float* __restrict__ a_out,
    int T,
    int C
) {
    int total = T * C;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int c = idx % C;
    float val = a_raw[idx] + bias[c];
    a_out[idx] = (val >= 0.0f) ? (1.0f / (1.0f + expf(-val))) : (expf(val) / (1.0f + expf(val)));
}

// 15. RWKV-7 G1j v_first mix (layers >= 1):
// v[t, c] += (v_first[t, c] - v[t, c]) * sigmoid(v_gate_raw[t, c] + bias[c])
__global__ void rwkv7_v_mix_seq_f32(
    float* __restrict__ v,
    const float* __restrict__ v_first,
    const float* __restrict__ v_gate_raw,
    const float* __restrict__ bias,
    int T,
    int C
) {
    int total = T * C;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int c = idx % C;
    float val = v_gate_raw[idx] + bias[c];
    float sig = (val >= 0.0f) ? (1.0f / (1.0f + expf(-val))) : (expf(val) / (1.0f + expf(val)));
    v[idx] += (v_first[idx] - v[idx]) * sig;
}

// 16. RWKV-7 G1j per-head kk normalization and k_a scaling over [T, heads, head_dim]
// 1 warp (32 threads) per (t, h) pair.
__global__ void rwkv7_prep_kk_k_seq_f32(
    float* __restrict__ k,
    const float* __restrict__ a,
    const float* __restrict__ k_k,
    const float* __restrict__ k_a,
    float* __restrict__ out_kk,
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
        float sc = k[base + d] * k_k[h_base + d];
        sum_sq += sc * sc;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, offset);
    }
    float norm = sqrtf(sum_sq);
    if (norm < 1e-12f) {
        norm = 1e-12f;
    }
    float inv_norm = 1.0f / norm;
    for (int d = lane; d < head_dim; d += 32) {
        float kv = k[base + d];
        out_kk[base + d] = kv * k_k[h_base + d] * inv_norm;
        k[base + d] = kv * (1.0f + (a[base + d] - 1.0f) * k_a[h_base + d]);
    }
}

// 17. RWKV-7 G1j register-resident sequence WKV recurrence kernel over T tokens.
// Grid: (heads, 1, 1), Block: (head_dim, 1, 1) with head_dim <= 128.
// State layout: [heads, head_dim (v), head_dim (k)].
__global__ void rwkv7_wkv_seq_f32(
    float* __restrict__ state,
    const float* __restrict__ w_exp,
    const float* __restrict__ kk,
    const float* __restrict__ a,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ r,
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

    int mat_base = h * head_dim * head_dim + i * head_dim;
    float s[128];
    for (int j = 0; j < head_dim; ++j) {
        s[j] = state[mat_base + j];
    }

    int C = heads * head_dim;
    int h_off = h * head_dim;

    for (int t = 0; t < T; ++t) {
        int base = t * C + h_off;
        sh_w[i] = w_exp[base + i];
        sh_kk[i] = kk[base + i];
        sh_a[i] = a[base + i];
        sh_k[i] = k[base + i];
        sh_r[i] = r[base + i];
        __syncthreads();

        float u_i = 0.0f;
        for (int j = 0; j < head_dim; ++j) {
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

    for (int j = 0; j < head_dim; ++j) {
        state[mat_base + j] = s[j];
    }
}

// 17b. Specialized register-resident sequence WKV kernel for head_dim == 64 with BT=8 token tiling.
// Keeps state strictly in 64 registers per thread and reduces __syncthreads() by 16x.
__global__ void rwkv7_wkv_seq_hd64_f32(
    float* __restrict__ state,
    const float* __restrict__ w_exp,
    const float* __restrict__ kk,
    const float* __restrict__ a,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ r,
    float* __restrict__ out_y,
    int T,
    int heads
) {
    int h = blockIdx.x;
    int i = threadIdx.x;
    if (h >= heads || i >= 64) return;

    __shared__ float sh_w[8][64];
    __shared__ float sh_kk[8][64];
    __shared__ float sh_a[8][64];
    __shared__ float sh_k[8][64];
    __shared__ float sh_v[8][64];
    __shared__ float sh_r[8][64];

    int mat_base = h * 4096 + i * 64;
    float s[64];
    #pragma unroll 8
    for (int j = 0; j < 64; ++j) {
        s[j] = state[mat_base + j];
    }

    int C = heads * 64;
    int h_off = h * 64;

    for (int t0 = 0; t0 < T; t0 += 8) {
        int chunk = min(8, T - t0);
        for (int dt = 0; dt < chunk; ++dt) {
            int base = (t0 + dt) * C + h_off;
            sh_w[dt][i] = w_exp[base + i];
            sh_kk[dt][i] = kk[base + i];
            sh_a[dt][i] = a[base + i];
            sh_k[dt][i] = k[base + i];
            sh_v[dt][i] = v[base + i];
            sh_r[dt][i] = r[base + i];
        }
        __syncthreads();

        for (int dt = 0; dt < chunk; ++dt) {
            float u_i = 0.0f;
            #pragma unroll 8
            for (int j = 0; j < 64; ++j) {
                u_i += s[j] * (-sh_kk[dt][j]);
            }
            float v_i = sh_v[dt][i];
            float y_i = 0.0f;
            #pragma unroll 8
            for (int j = 0; j < 64; ++j) {
                float s_new = s[j] * sh_w[dt][j] + u_i * (sh_kk[dt][j] * sh_a[dt][j]) + v_i * sh_k[dt][j];
                s[j] = s_new;
                y_i += s_new * sh_r[dt][j];
            }
            out_y[(t0 + dt) * C + h_off + i] = y_i;
        }
        __syncthreads();
    }

    #pragma unroll 8
    for (int j = 0; j < 64; ++j) {
        state[mat_base + j] = s[j];
    }
}

// 18. RWKV-7 G1j GroupNorm + r_k bonus + gate multiplication over [T, heads, head_dim]
// 1 warp (32 threads) per (t, h) pair.
__global__ void rwkv7_gnorm_bonus_gate_seq_f32(
    float* __restrict__ y,
    const float* __restrict__ r,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ r_k,
    const float* __restrict__ g_norm_w,
    const float* __restrict__ g_norm_b,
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
    for (int d = lane; d < head_dim; d += 32) {
        sum += y[base + d];
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_xor_sync(0xffffffff, sum, offset);
    }
    float mean = sum / (float)head_dim;

    float var_sum = 0.0f;
    float alpha = 0.0f;
    for (int d = lane; d < head_dim; d += 32) {
        float diff = y[base + d] - mean;
        var_sum += diff * diff;
        alpha += r[base + d] * k[base + d] * r_k[h_base + d];
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        var_sum += __shfl_xor_sync(0xffffffff, var_sum, offset);
        alpha += __shfl_xor_sync(0xffffffff, alpha, offset);
    }
    float inv_std = 1.0f / sqrtf(var_sum / (float)head_dim + group_eps);

    for (int d = lane; d < head_dim; d += 32) {
        float gn = (y[base + d] - mean) * inv_std * g_norm_w[h_base + d] + g_norm_b[h_base + d];
        y[base + d] = (gn + alpha * v[base + d]) * g[base + d];
    }
}

// 19. HuggingFace Qwen3 NeoX (half-split rotate_half) RoPE
__global__ void qwen3_rope_neox_f32(
    const float* __restrict__ x,
    float* __restrict__ out,
    const int* __restrict__ positions,
    int total_tokens,
    int num_heads,
    int head_dim,
    float theta_base
) {
    int half_d = head_dim / 2;
    int total_pairs = total_tokens * num_heads * half_d;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_pairs) return;

    int pair_idx = idx % half_d;
    int bh = idx / half_d;
    int t = bh / num_heads;
    int h = bh % num_heads;

    int pos = positions ? positions[t] : t;
    float exponent = -2.0f * (float)pair_idx / (float)head_dim;
    float inv_freq = powf(theta_base, exponent);
    float angle = (float)pos * inv_freq;
    float c = cosf(angle);
    float s = sinf(angle);

    int base = t * (num_heads * head_dim) + h * head_dim;
    int elem0 = base + pair_idx;
    int elem1 = base + half_d + pair_idx;

    float x0 = x[elem0];
    float x1 = x[elem1];
    out[elem0] = x0 * c - x1 * s;
    out[elem1] = x1 * c + x0 * s;
}

// 20. Qwen3 causal GQA attention on device (Flash-style tiled online softmax in shared mem)
// Grid: (ceil(seq_len / 4), batch * num_heads, 1), Block: (128, 1, 1) (4 warps/block).
// Dynamic shared memory: 2 * 16 * (head_dim + 1) * sizeof(float).
// q: [batch, seq_len, num_heads, head_dim]
// k, v: [batch, seq_len, num_kv_heads, head_dim]
// out: [batch, seq_len, num_heads, head_dim]
__global__ void qwen3_gqa_attn_f32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    int batch,
    int seq_len,
    int num_heads,
    int num_kv_heads,
    int head_dim,
    float scale
) {
    extern __shared__ float smem[];
    int s_stride = head_dim + 1;
    float* sh_k = smem;
    float* sh_v = smem + 16 * s_stride;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    int q_start = blockIdx.x * 4;
    int i = q_start + warp_id;
    int bh = blockIdx.y;
    if (bh >= batch * num_heads) return;
    int b = bh / num_heads;
    int h = bh % num_heads;
    int group_size = num_heads / num_kv_heads;
    int kv_h = h / group_size;

    int q_stride = num_heads * head_dim;
    int kv_stride = num_kv_heads * head_dim;

    bool valid_q = (i < seq_len);
    int t_i = b * seq_len + i;
    int q_off = t_i * q_stride + h * head_dim;

    float q_reg[8];
    float acc[8];
    int num_r = (head_dim + 31) >> 5;
    if (num_r > 8) num_r = 8;

    for (int r = 0; r < num_r; ++r) {
        int d = lane + r * 32;
        q_reg[r] = (valid_q && d < head_dim) ? q[q_off + d] : 0.0f;
        acc[r] = 0.0f;
    }

    float m_val = -1e30f;
    float l_val = 0.0f;

    int max_i = q_start + 3;
    if (max_i >= seq_len) max_i = seq_len - 1;

    for (int j_tile = 0; j_tile <= max_i; j_tile += 16) {
        int tile_len = max_i + 1 - j_tile;
        if (tile_len > 16) tile_len = 16;

        int total_load = tile_len * head_dim;
        for (int idx = tid; idx < total_load; idx += 128) {
            int jj = idx / head_dim;
            int dd = idx % head_dim;
            int t_j = b * seq_len + (j_tile + jj);
            int kv_off = t_j * kv_stride + kv_h * head_dim + dd;
            sh_k[jj * s_stride + dd] = k[kv_off];
            sh_v[jj * s_stride + dd] = v[kv_off];
        }
        __syncthreads();

        if (valid_q) {
            for (int jj = 0; jj < tile_len; ++jj) {
                int j = j_tile + jj;
                if (j > i) break;

                float dot = 0.0f;
                for (int r = 0; r < num_r; ++r) {
                    int d = lane + r * 32;
                    if (d < head_dim) {
                        dot += q_reg[r] * sh_k[jj * s_stride + d];
                    }
                }
                for (int offset = 16; offset > 0; offset >>= 1) {
                    dot += __shfl_xor_sync(0xffffffff, dot, offset);
                }

                float sc = dot * scale;
                float m_new = fmaxf(m_val, sc);
                float alpha = expf(m_val - m_new);
                float p = expf(sc - m_new);
                l_val = l_val * alpha + p;
                for (int r = 0; r < num_r; ++r) {
                    int d = lane + r * 32;
                    if (d < head_dim) {
                        acc[r] = acc[r] * alpha + p * sh_v[jj * s_stride + d];
                    }
                }
                m_val = m_new;
            }
        }
        __syncthreads();
    }

    if (valid_q) {
        float inv_l = 1.0f / fmaxf(l_val, 1e-12f);
        for (int r = 0; r < num_r; ++r) {
            int d = lane + r * 32;
            if (d < head_dim) {
                out[q_off + d] = acc[r] * inv_l;
            }
        }
    }
}

// 21. RWKV-7 helper: out_b[i] = -k[i] * a[i]
__global__ void rwkv7_neg_mul_f32(
    const float* __restrict__ k,
    const float* __restrict__ a,
    float* __restrict__ out_b,
    int total
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        out_b[idx] = -k[idx] * a[idx];
    }
}

// 22. RWKV-7 G1j single-chunk [h_last; mean(h)] pooling on device
// hidden: [T, C], out_feat: [2 * C]
__global__ void rwkv7_pool_last_mean_f32(
    const float* __restrict__ hidden,
    float* __restrict__ out_feat,
    int T,
    int C
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C || T <= 0) return;
    double sum = 0.0;
    for (int t = 0; t < T; ++t) {
        sum += (double)hidden[t * C + c];
    }
    out_feat[c] = hidden[(T - 1) * C + c];
    out_feat[C + c] = (float)(sum / (double)T);
}

// 23. Qwen3 extract per-sequence last real token row [batch, d]
__global__ void qwen3_extract_last_rows_f32(
    const float* __restrict__ norm_h,
    const int* __restrict__ lengths,
    float* __restrict__ out_rows,
    int batch,
    int seq_len,
    int d
) {
    int total = batch * d;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int bi = idx / d;
    int col = idx % d;
    int len_b = lengths[bi];
    int last_row = bi * seq_len + (len_b - 1);
    out_rows[idx] = norm_h[last_row * d + col];
}

// 24. GPU embedding lookup from BF16 table [vocab, d] to F32 [total_tokens, d]
// token_ids: [total_tokens] (or -1 / 0xffffffff for zero-padding)
__global__ void embed_lookup_bf16_to_f32(
    const unsigned short* __restrict__ embed_bf16,
    const unsigned int* __restrict__ token_ids,
    float* __restrict__ out_f32,
    int total_tokens,
    int d
) {
    int total = total_tokens * d;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int t = idx / d;
    int col = idx % d;
    unsigned int tok = token_ids[t];
    if (tok == 0xffffffffu) {
        out_f32[idx] = 0.0f;
    } else {
        unsigned int bits = ((unsigned int)embed_bf16[(size_t)tok * (size_t)d + (size_t)col]) << 16;
        out_f32[idx] = __uint_as_float(bits);
    }
}

// 25. F32 -> BF16 (round-to-nearest-even) vectorized 4 elements per thread
__device__ __forceinline__ unsigned short f32_to_bf16_rne_scalar(float v) {
    unsigned int bits = __float_as_uint(v);
    unsigned int lsb = (bits >> 16) & 1u;
    return (unsigned short)((bits + (0x7fffu + lsb)) >> 16);
}

__global__ void f32_to_bf16_rne_f32(
    const float* __restrict__ src,
    unsigned short* __restrict__ dst,
    int total
) {
    int base = (blockIdx.x * blockDim.x + threadIdx.x) << 2;
    if (base >= total) return;
    if (base + 3 < total) {
        float4 v = reinterpret_cast<const float4*>(src + base)[0];
        unsigned int p0 = (unsigned int)f32_to_bf16_rne_scalar(v.x)
                        | ((unsigned int)f32_to_bf16_rne_scalar(v.y) << 16);
        unsigned int p1 = (unsigned int)f32_to_bf16_rne_scalar(v.z)
                        | ((unsigned int)f32_to_bf16_rne_scalar(v.w) << 16);
        reinterpret_cast<uint2*>(dst + base)[0] = make_uint2(p0, p1);
    } else {
        for (int i = base; i < total; ++i) {
            dst[i] = f32_to_bf16_rne_scalar(src[i]);
        }
    }
}

// 26. Vectorized BF16 GEMV / small-M linear kernel: C[m, n] = A[m, k] * W_bf16[n, k]^T
// Requires 1 <= m <= 8 and k % 8 == 0.
// Grid: (ceil(n / 8), 1, 1), Block: (256, 1, 1) (8 warps per block, 1 warp per output column).
__global__ void bf16_gemv_nt_f32(
    const float* __restrict__ a,
    const unsigned short* __restrict__ w_bf16,
    float* __restrict__ c,
    int m,
    int n,
    int k
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int o = blockIdx.x * 8 + warp_id;
    if (o >= n) return;

    float acc[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        acc[r] = 0.0f;
    }

    const unsigned short* w_row = w_bf16 + (size_t)o * (size_t)k;
    int k_vec = k >> 3;
    const uint4* w4 = reinterpret_cast<const uint4*>(w_row);

    for (int kv = lane; kv < k_vec; kv += 32) {
        uint4 wp = w4[kv];
        float wf0 = __uint_as_float((wp.x & 0xffffu) << 16);
        float wf1 = __uint_as_float(wp.x & 0xffff0000u);
        float wf2 = __uint_as_float((wp.y & 0xffffu) << 16);
        float wf3 = __uint_as_float(wp.y & 0xffff0000u);
        float wf4 = __uint_as_float((wp.z & 0xffffu) << 16);
        float wf5 = __uint_as_float(wp.z & 0xffff0000u);
        float wf6 = __uint_as_float((wp.w & 0xffffu) << 16);
        float wf7 = __uint_as_float(wp.w & 0xffff0000u);

        int p = kv << 3;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < m) {
                const float4* a4 = reinterpret_cast<const float4*>(a + (size_t)r * (size_t)k + p);
                float4 av0 = a4[0];
                float4 av1 = a4[1];
                acc[r] += av0.x * wf0 + av0.y * wf1 + av0.z * wf2 + av0.w * wf3
                        + av1.x * wf4 + av1.y * wf5 + av1.z * wf6 + av1.w * wf7;
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r < m) {
            float v = acc[r];
            for (int offset = 16; offset > 0; offset >>= 1) {
                v += __shfl_down_sync(0xffffffff, v, offset);
            }
            if (lane == 0) {
                c[(size_t)r * (size_t)n + (size_t)o] = v;
            }
        }
    }
}

// 27. Qwen3 split fused [total_tokens, q_dim + 2*kv_dim] into q, k, v
__global__ void qwen3_split_qkv_f32(
    const float* __restrict__ qkv,
    float* __restrict__ q,
    float* __restrict__ k,
    float* __restrict__ v,
    int total_tokens,
    int q_dim,
    int kv_dim
) {
    int qkv_stride = q_dim + 2 * kv_dim;
    int total = total_tokens * qkv_stride;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int t = idx / qkv_stride;
    int col = idx % qkv_stride;
    float val = qkv[idx];
    if (col < q_dim) {
        q[(size_t)t * (size_t)q_dim + col] = val;
    } else if (col < q_dim + kv_dim) {
        k[(size_t)t * (size_t)kv_dim + (col - q_dim)] = val;
    } else {
        v[(size_t)t * (size_t)kv_dim + (col - q_dim - kv_dim)] = val;
    }
}

// 28. Qwen3 SwiGLU directly from packed [total_tokens, 2 * inter] (gate | up per token)
__global__ void qwen3_swiglu_packed_f32(
    const float* __restrict__ gate_up,
    float* __restrict__ out,
    int total_tokens,
    int inter
) {
    int total = total_tokens * inter;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int t = idx / inter;
    int col = idx % inter;
    size_t base = (size_t)t * (size_t)(2 * inter);
    float g = gate_up[base + col];
    float u = gate_up[base + inter + col];
    float sig = 1.0f / (1.0f + expf(-g));
    out[idx] = (g * sig) * u;
}

// 29. Zero-fill a device f32 buffer on GPU
__global__ void fill_zero_f32(
    float* __restrict__ dst,
    int total
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        dst[idx] = 0.0f;
    }
}

// 30. Device-to-device f32 copy
__global__ void copy_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int total
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total) {
        dst[idx] = src[idx];
    }
}

// 31. Deterministic row-wise argmax over [batch, vocab] -> out_ids[batch]
// Tie-breaking matches left-to-right `if (val > best_val)` (smallest index wins ties).
// Grid: (batch, 1, 1), Block: (256, 1, 1)
__global__ void argmax_rows_f32(
    const float* __restrict__ logits,
    unsigned int* __restrict__ out_ids,
    int batch,
    int vocab
) {
    int b = blockIdx.x;
    if (b >= batch) return;
    int tid = threadIdx.x;
    int nthreads = blockDim.x;
    const float* row = logits + (size_t)b * (size_t)vocab;

    float best_val = -__int_as_float(0x7f800000);
    unsigned int best_idx = 0u;
    for (int i = tid; i < vocab; i += nthreads) {
        float v = row[i];
        if (v > best_val || (v == best_val && (unsigned int)i < best_idx)) {
            best_val = v;
            best_idx = (unsigned int)i;
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_down_sync(0xffffffff, best_val, offset);
        unsigned int oi = __shfl_down_sync(0xffffffff, best_idx, offset);
        if (ov > best_val || (ov == best_val && oi < best_idx)) {
            best_val = ov;
            best_idx = oi;
        }
    }

    __shared__ float sh_val[32];
    __shared__ unsigned int sh_idx[32];
    int lane = tid & 31;
    int warp_id = tid >> 5;
    if (lane == 0) {
        sh_val[warp_id] = best_val;
        sh_idx[warp_id] = best_idx;
    }
    __syncthreads();

    if (warp_id == 0) {
        int num_warps = (nthreads + 31) >> 5;
        float wv = (tid < num_warps) ? sh_val[tid] : -__int_as_float(0x7f800000);
        unsigned int wi = (tid < num_warps) ? sh_idx[tid] : 0u;
        for (int offset = 16; offset > 0; offset >>= 1) {
            float ov = __shfl_down_sync(0xffffffff, wv, offset);
            unsigned int oi = __shfl_down_sync(0xffffffff, wi, offset);
            if (ov > wv || (ov == wv && oi < wi)) {
                wv = ov;
                wi = oi;
            }
        }
        if (tid == 0) {
            out_ids[b] = wi;
        }
    }
}

// 32. RWKV-7 G1j batched 1-token shift mix over [B, C]:
// out_mixed[b, c] = norm_b[b, c] + (prev_state[b, c] - norm_b[b, c]) * x_factor[c]
__global__ void rwkv7_token_shift_batch_f32(
    const float* __restrict__ norm_b,
    const float* __restrict__ prev_state,
    const float* __restrict__ x_factor,
    float* __restrict__ out_mixed,
    int B,
    int C
) {
    int total = B * C;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int c = idx % C;
    float cur = norm_b[idx];
    float prev = prev_state[idx];
    out_mixed[idx] = cur + (prev - cur) * x_factor[c];
}

// 32b. Fused RWKV-7 G1j batched 1-token shift mix + F32->BF16 RNE conversion
__global__ void rwkv7_token_shift_batch_bf16_f32(
    const float* __restrict__ norm_b,
    const float* __restrict__ prev_state,
    const float* __restrict__ x_factor,
    unsigned short* __restrict__ out_bf16,
    int B,
    int C
) {
    int total = B * C;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int c = idx % C;
    float cur = norm_b[idx];
    float prev = prev_state[idx];
    float mixed = cur + (prev - cur) * x_factor[c];
    out_bf16[idx] = f32_to_bf16_rne_scalar(mixed);
}

// 33. RWKV-7 G1j batched 1-token WKV step kernel (general head_dim <= 128).
// Grid: (B, heads, 1), Block: (head_dim, 1, 1).
// State layout (for one layer): [B, heads, head_dim (v), head_dim (k)].
// Vector layout: [B, heads * head_dim].
__global__ void rwkv7_wkv_batch_step_f32(
    float* __restrict__ state,
    const float* __restrict__ w_exp,
    const float* __restrict__ kk,
    const float* __restrict__ a,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ r,
    float* __restrict__ out_y,
    int B,
    int heads,
    int head_dim
) {
    int b = blockIdx.x;
    int h = blockIdx.y;
    int i = threadIdx.x;
    if (b >= B || h >= heads || i >= head_dim) return;

    __shared__ float sh_w[128];
    __shared__ float sh_kk[128];
    __shared__ float sh_a[128];
    __shared__ float sh_k[128];
    __shared__ float sh_r[128];

    int bh = b * heads + h;
    int base = bh * head_dim;
    sh_w[i] = w_exp[base + i];
    sh_kk[i] = kk[base + i];
    sh_a[i] = a[base + i];
    sh_k[i] = k[base + i];
    sh_r[i] = r[base + i];
    __syncthreads();

    size_t mat_base = (size_t)bh * (size_t)(head_dim * head_dim) + (size_t)i * (size_t)head_dim;
    float s[128];
    for (int j = 0; j < head_dim; ++j) {
        s[j] = state[mat_base + j];
    }

    float u_i = 0.0f;
    for (int j = 0; j < head_dim; ++j) {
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

    for (int j = 0; j < head_dim; ++j) {
        state[mat_base + j] = s[j];
    }
}

// 33b. Specialized RWKV-7 G1j batched 1-token WKV step kernel for head_dim == 64.
// Grid: (B, heads, 1), Block: (64, 1, 1).
// Uses vectorized float4 state loads/stores and matches rwkv7_wkv_seq_hd64_f32 op-for-op.
__global__ void rwkv7_wkv_batch_step_hd64_f32(
    float* __restrict__ state,
    const float* __restrict__ w_exp,
    const float* __restrict__ kk,
    const float* __restrict__ a,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ r,
    float* __restrict__ out_y,
    int B,
    int heads
) {
    int b = blockIdx.x;
    int h = blockIdx.y;
    int i = threadIdx.x;
    if (b >= B || h >= heads || i >= 64) return;

    __shared__ float sh_w[64];
    __shared__ float sh_kk[64];
    __shared__ float sh_a[64];
    __shared__ float sh_k[64];
    __shared__ float sh_r[64];

    int bh = b * heads + h;
    int base = bh * 64;
    sh_w[i] = w_exp[base + i];
    sh_kk[i] = kk[base + i];
    sh_a[i] = a[base + i];
    sh_k[i] = k[base + i];
    sh_r[i] = r[base + i];
    __syncthreads();

    size_t mat_base = (size_t)bh * 4096u + (size_t)i * 64u;
    float s[64];
    float4* s_vec = reinterpret_cast<float4*>(state + mat_base);
    #pragma unroll 4
    for (int q = 0; q < 16; ++q) {
        float4 v4 = s_vec[q];
        s[q * 4 + 0] = v4.x;
        s[q * 4 + 1] = v4.y;
        s[q * 4 + 2] = v4.z;
        s[q * 4 + 3] = v4.w;
    }

    float u_i = 0.0f;
    #pragma unroll 8
    for (int j = 0; j < 64; ++j) {
        u_i += s[j] * (-sh_kk[j]);
    }
    float v_i = v[base + i];
    float y_i = 0.0f;
    #pragma unroll 8
    for (int j = 0; j < 64; ++j) {
        float s_new = s[j] * sh_w[j] + u_i * (sh_kk[j] * sh_a[j]) + v_i * sh_k[j];
        s[j] = s_new;
        y_i += s_new * sh_r[j];
    }
    out_y[base + i] = y_i;

    #pragma unroll 4
    for (int q = 0; q < 16; ++q) {
        float4 v4;
        v4.x = s[q * 4 + 0];
        v4.y = s[q * 4 + 1];
        v4.z = s[q * 4 + 2];
        v4.w = s[q * 4 + 3];
        s_vec[q] = v4;
    }
}

// 34. Qwen3 KV-cache prefill scatter:
// Copies rotated K and V from [sub_b, seq_len, n_kv_heads, head_dim] into
// layer KV cache [B_total, n_kv_heads, max_seq, head_dim] at slots [slot_offset .. slot_offset + sub_b)
// for valid token positions t < lengths[sb].
__global__ void qwen3_kv_cache_write_prefill_f32(
    const float* __restrict__ k_rot,
    const float* __restrict__ v,
    const int* __restrict__ lengths,
    float* __restrict__ k_cache_layer,
    float* __restrict__ v_cache_layer,
    int sub_b,
    int slot_offset,
    int seq_len,
    int n_kv_heads,
    int max_seq,
    int head_dim
) {
    size_t total = (size_t)sub_b * (size_t)seq_len * (size_t)n_kv_heads * (size_t)head_dim;
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (idx >= total) return;

    int d = (int)(idx % (size_t)head_dim);
    size_t rem = idx / (size_t)head_dim;
    int kv_h = (int)(rem % (size_t)n_kv_heads);
    rem /= (size_t)n_kv_heads;
    int t = (int)(rem % (size_t)seq_len);
    int sb = (int)(rem / (size_t)seq_len);

    if (t >= lengths[sb] || t >= max_seq) return;

    int slot = slot_offset + sb;
    size_t dst = (((size_t)slot * (size_t)n_kv_heads + (size_t)kv_h) * (size_t)max_seq + (size_t)t)
                 * (size_t)head_dim + (size_t)d;
    k_cache_layer[dst] = k_rot[idx];
    v_cache_layer[dst] = v[idx];
}

// 35. Qwen3 KV-cache single-step append with fused NeoX half-split RoPE on K:
// k_normed, v: [batch, n_kv_heads, head_dim]
// k_cache_layer, v_cache_layer: [batch, n_kv_heads, max_seq, head_dim]
// positions: [batch] (target cache index / RoPE position for each sequence)
__global__ void qwen3_kv_cache_append_rope_f32(
    const float* __restrict__ k_normed,
    const float* __restrict__ v,
    const int* __restrict__ positions,
    float* __restrict__ k_cache_layer,
    float* __restrict__ v_cache_layer,
    int batch,
    int n_kv_heads,
    int max_seq,
    int head_dim,
    float theta_base
) {
    int half_d = head_dim >> 1;
    int total_pairs = batch * n_kv_heads * half_d;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_pairs) return;

    int p = idx % half_d;
    int bkv = idx / half_d;
    int b = bkv / n_kv_heads;
    int kv_h = bkv % n_kv_heads;
    int pos = positions[b];
    if (pos < 0 || pos >= max_seq) return;

    float exponent = -2.0f * (float)p / (float)head_dim;
    float inv_freq = powf(theta_base, exponent);
    float angle = (float)pos * inv_freq;
    float c = cosf(angle);
    float s = sinf(angle);

    size_t src_base = (size_t)bkv * (size_t)head_dim;
    float k0 = k_normed[src_base + p];
    float k1 = k_normed[src_base + half_d + p];
    float v0 = v[src_base + p];
    float v1 = v[src_base + half_d + p];

    size_t dst_base = (((size_t)b * (size_t)n_kv_heads + (size_t)kv_h) * (size_t)max_seq + (size_t)pos)
                      * (size_t)head_dim;
    k_cache_layer[dst_base + p] = k0 * c - k1 * s;
    k_cache_layer[dst_base + half_d + p] = k1 * c + k0 * s;
    v_cache_layer[dst_base + p] = v0;
    v_cache_layer[dst_base + half_d + p] = v1;
}

// 36. Qwen3 KV-cached incremental decode GQA attention with fused NeoX RoPE on Q:
// Grid: (batch, num_heads, 1), Block: (128, 1, 1) (4 warps split across time steps 0..=pos).
// q_normed, out: [batch, num_heads, head_dim]
// k_cache_layer, v_cache_layer: [batch, num_kv_heads, max_seq, head_dim]
// positions: [batch] (exact RoPE position of the current decode token; attends over 0..=pos)
__global__ void qwen3_attn_kv_decode_f32(
    const float* __restrict__ q_normed,
    const float* __restrict__ k_cache_layer,
    const float* __restrict__ v_cache_layer,
    const int* __restrict__ positions,
    float* __restrict__ out,
    int batch,
    int num_heads,
    int num_kv_heads,
    int max_seq,
    int head_dim,
    float scale,
    float theta_base
) {
    int b = blockIdx.x;
    int h = blockIdx.y;
    if (b >= batch || h >= num_heads || head_dim > 256) return;

    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    int pos = positions[b];
    if (pos < 0) return;
    if (pos >= max_seq) pos = max_seq - 1;

    int group_size = num_heads / num_kv_heads;
    int kv_h = h / group_size;

    size_t q_off = ((size_t)b * (size_t)num_heads + (size_t)h) * (size_t)head_dim;
    size_t kv_head_base = ((size_t)b * (size_t)num_kv_heads + (size_t)kv_h)
                          * (size_t)max_seq * (size_t)head_dim;

    __shared__ float sh_q[256];
    __shared__ float sh_m[4];
    __shared__ float sh_l[4];
    __shared__ float sh_acc[4][256];

    // Apply NeoX half-split RoPE to Q at exact `pos`
    int half_d = head_dim >> 1;
    for (int p = tid; p < half_d; p += blockDim.x) {
        float exponent = -2.0f * (float)p / (float)head_dim;
        float inv_freq = powf(theta_base, exponent);
        float angle = (float)pos * inv_freq;
        float c = cosf(angle);
        float s = sinf(angle);
        float x0 = q_normed[q_off + p];
        float x1 = q_normed[q_off + half_d + p];
        sh_q[p] = x0 * c - x1 * s;
        sh_q[half_d + p] = x1 * c + x0 * s;
    }
    __syncthreads();

    int num_r = (head_dim + 31) >> 5;
    float q_reg[8];
    float acc[8];
    for (int r = 0; r < num_r; ++r) {
        int d = lane + r * 32;
        q_reg[r] = (d < head_dim) ? sh_q[d] : 0.0f;
        acc[r] = 0.0f;
    }

    float m_val = -1e38f;
    float l_val = 0.0f;

    for (int t = warp_id; t <= pos; t += 4) {
        size_t kv_off = kv_head_base + (size_t)t * (size_t)head_dim;
        float dot = 0.0f;
        for (int r = 0; r < num_r; ++r) {
            int d = lane + r * 32;
            if (d < head_dim) {
                dot += q_reg[r] * k_cache_layer[kv_off + d];
            }
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_xor_sync(0xffffffff, dot, offset);
        }

        float sc = dot * scale;
        float m_new = fmaxf(m_val, sc);
        float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
        float p = expf(sc - m_new);
        l_val = l_val * alpha + p;
        for (int r = 0; r < num_r; ++r) {
            int d = lane + r * 32;
            if (d < head_dim) {
                acc[r] = acc[r] * alpha + p * v_cache_layer[kv_off + d];
            }
        }
        m_val = m_new;
    }

    if (lane == 0) {
        sh_m[warp_id] = m_val;
        sh_l[warp_id] = l_val;
    }
    for (int r = 0; r < num_r; ++r) {
        int d = lane + r * 32;
        if (d < head_dim) {
            sh_acc[warp_id][d] = acc[r];
        }
    }
    __syncthreads();

    float m_max = -1e38f;
    for (int w = 0; w < 4; ++w) {
        if (sh_l[w] > 0.0f && sh_m[w] > m_max) {
            m_max = sh_m[w];
        }
    }

    for (int d = tid; d < head_dim; d += blockDim.x) {
        float num = 0.0f;
        float den = 0.0f;
        for (int w = 0; w < 4; ++w) {
            if (sh_l[w] > 0.0f) {
                float sw = expf(sh_m[w] - m_max);
                num += sh_acc[w][d] * sw;
                den += sh_l[w] * sw;
            }
        }
        out[q_off + d] = num / fmaxf(den, 1e-12f);
    }
}

// Gated sparse channel_mix expert residual addition:
// For each row r in 0..rows:
//   gate = sigmoid(dot(norm[r, :], router_w[:]) + router_bias)
//   x[r, j] += gate * proj[r, j]
// Grid: (rows, 1, 1), Block: (256, 1, 1)
__global__ void rwkv7_gated_residual_add_f32(
    float* __restrict__ x,
    const float* __restrict__ proj,
    const float* __restrict__ norm,
    const float* __restrict__ router_w,
    float router_bias,
    int rows,
    int cols
) {
    int r = blockIdx.x;
    if (r >= rows) return;
    int tid = threadIdx.x;
    size_t row_off = (size_t)r * (size_t)cols;

    float partial = 0.0f;
    for (int j = tid; j < cols; j += blockDim.x) {
        partial += norm[row_off + j] * router_w[j];
    }

    __shared__ float sh_warp[8];
    int lane = tid & 31;
    int warp_id = tid >> 5;
    for (int offset = 16; offset > 0; offset >>= 1) {
        partial += __shfl_xor_sync(0xffffffff, partial, offset);
    }
    if (lane == 0) sh_warp[warp_id] = partial;
    __syncthreads();

    __shared__ float sh_gate;
    if (tid == 0) {
        float dot = 0.0f;
        for (int w = 0; w < 8; ++w) dot += sh_warp[w];
        float z = dot + router_bias;
        sh_gate = 1.0f / (1.0f + expf(-z));
    }
    __syncthreads();

    float gate = sh_gate;
    for (int j = tid; j < cols; j += blockDim.x) {
        x[row_off + j] += gate * proj[row_off + j];
    }
}

// Constant-scale residual addition for prompt-locked sparse channel_mix experts:
//   x[i] += scale * proj[i]
__global__ void rwkv7_scaled_residual_add_f32(
    float* __restrict__ x,
    const float* __restrict__ proj,
    float scale,
    int total
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        x[i] += scale * proj[i];
    }
}

// Per-row constant-scale residual addition for batched prompt-locked sparse experts:
//   x[r, j] += scales[r] * proj[r, j]
__global__ void rwkv7_row_scaled_residual_add_f32(
    float* __restrict__ x,
    const float* __restrict__ proj,
    const float* __restrict__ scales,
    int rows,
    int cols
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;
    if (idx < total) {
        int r = idx / cols;
        x[idx] += scales[r] * proj[idx];
    }
}

#ifdef __cplusplus
}
#endif
