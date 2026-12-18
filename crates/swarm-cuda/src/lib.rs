//! # swarm-cuda
//!
//! Pure-Rust GPU inference kernels (RWKV-7 `wkv7`, Gated DeltaNet `gdn`, `Projection.head`,
//! and Qwen3-8B RMSNorm/RoPE/SwiGLU) with zero-dependency runtime `libcuda.so.1` FFI,
//! runtime `nvcc --ptx` compilation, and automatic CPU reference parity.

pub mod cpu_ref;
pub mod cublas;
pub mod deep_qwen3_engine;
pub mod deep_weight_engine;
pub mod driver;
pub mod g1j_gpu;
pub mod models;
pub mod qwen3_tokenizer;
pub mod resident;

pub use cpu_ref::{
    cosine_similarity, exact_erf_f32, gdn_state_step_cpu, gelu_f32, l2_normalize_scale_cpu,
    layernorm_1d_cpu, max_abs_diff, projection_linear_cpu, projection_linear_gelu_cpu,
    qwen3_rmsnorm_cpu, qwen3_rope_cpu, qwen3_swiglu_cpu, rwkv7_wkv_step_cpu, silu_f32,
};
pub use cublas::{CublasHandle, is_cublas_available, sgemm_row_major_cpu};
pub use driver::{CudaBuf, CudaContext, CudaError, CudaLib, is_cuda_available};
pub use g1j_gpu::{
    GpuQwen3KvCache, GpuRwkv7G1jBatchState, LayerUpperSnapshot, LoraFoldAudit, Qwen3BatchGenOutput,
    Qwen3EncoderConfig, Qwen3LayerUpperSnapshot, Qwen3StopReason, Qwen3UpperWeightsSnapshot,
    RWKV7_LM_HEAD_ARGMAX_CHUNK, ResidentQwen3Encoder, ResidentRwkv7G1jModel, Rwkv7G1jConfig,
    Rwkv7G1jState, UpperWeightsSnapshot, audit_lora_safetensors, bf16_to_f32_scalar,
    f32_to_bf16_rne, has_complete_rust_fence, sample_top_k_top_p_splitmix64, sample_top_p_splitmix64,
};
pub use models::{
    HeadCfg, LayerNorm1d, LinearLayer, PoolingMode, ProjectionHead, ProjectionMeta,
    Qwen3LayerWeights, Qwen3Model, ResidentQwen3Model, ResidentRwkv7Model, Rwkv7LayerWeights,
    Rwkv7Model, SafeTensors, TensorView, load_safetensors_file,
};
pub use qwen3_tokenizer::{Qwen3Tokenizer, qwen3_pretokenize};
pub use resident::{
    ResidentGdnState, ResidentProjectionHead, ResidentProjectionLayer, ResidentRwkv7State,
};

use serde::{Deserialize, Serialize};
use std::os::raw::c_void;
use std::sync::Arc;

/// Execution backend mode for the inference engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BackendMode {
    /// Automatically detects CUDA; falls back to pure-Rust CPU reference if unavailable.
    Auto,
    /// Strictly requires CUDA; fails if unavailable.
    Cuda,
    /// Explicitly uses the pure-Rust CPU reference implementation.
    Cpu,
}

/// Unified high-level GPU / CPU inference engine.
#[derive(Clone)]
pub struct SwarmGpuEngine {
    mode: BackendMode,
    // Drop cublas before ctx so cublasDestroy_v2 runs while the CUDA context is active.
    cublas: Option<Arc<CublasHandle>>,
    ctx: Option<Arc<CudaContext>>,
}

impl SwarmGpuEngine {
    /// Constructs a new inference engine according to the selected `BackendMode`.
    pub fn new(mode: BackendMode) -> Result<Self, CudaError> {
        match mode {
            BackendMode::Cpu => Ok(Self {
                mode,
                ctx: None,
                cublas: None,
            }),
            BackendMode::Cuda => {
                let ctx = CudaContext::init()?;
                let cublas = match CublasHandle::new(&ctx) {
                    Ok(h) => Some(Arc::new(h)),
                    Err(CudaError::Unavailable(_)) => None,
                    Err(e) => return Err(e),
                };
                Ok(Self {
                    mode,
                    ctx: Some(ctx),
                    cublas,
                })
            }
            BackendMode::Auto => match CudaContext::init() {
                Ok(ctx) => {
                    let cublas = CublasHandle::new(&ctx).ok().map(Arc::new);
                    Ok(Self {
                        mode: BackendMode::Auto,
                        ctx: Some(ctx),
                        cublas,
                    })
                }
                Err(CudaError::Unavailable(_)) => Ok(Self {
                    mode: BackendMode::Auto,
                    ctx: None,
                    cublas: None,
                }),
                Err(e) => Err(e),
            },
        }
    }

    /// Returns `true` if GPU CUDA execution is active.
    pub fn is_cuda(&self) -> bool {
        self.ctx.is_some()
    }

    /// Returns the active backend mode.
    pub fn mode(&self) -> BackendMode {
        self.mode
    }

    /// Returns the descriptive device name.
    pub fn device_name(&self) -> &str {
        if let Some(ctx) = &self.ctx {
            &ctx.device_name
        } else {
            "CPU Reference (Pure-Rust SIMD/Scalar)"
        }
    }

    /// Returns the GPU compute capability `(major, minor)` if running on CUDA.
    pub fn compute_capability(&self) -> Option<(i32, i32)> {
        self.ctx.as_ref().map(|c| c.compute_capability)
    }

    /// Returns a reference to the active `CudaContext` if initialized.
    pub fn cuda_context(&self) -> Option<&Arc<CudaContext>> {
        self.ctx.as_ref()
    }

    /// Returns a reference to the active `CublasHandle` if initialized.
    pub fn cublas(&self) -> Option<&Arc<CublasHandle>> {
        self.cublas.as_ref()
    }

    /// Creates a GPU-resident RWKV-7 persistent state buffer.
    pub fn create_resident_rwkv7_state(
        &self,
        batch: usize,
        heads: usize,
        head_dim: usize,
    ) -> Result<ResidentRwkv7State, CudaError> {
        ResidentRwkv7State::new(self, batch, heads, head_dim)
    }

    /// Creates a GPU-resident Gated DeltaNet persistent state buffer.
    pub fn create_resident_gdn_state(
        &self,
        batch: usize,
        d_v: usize,
        d_k: usize,
    ) -> Result<ResidentGdnState, CudaError> {
        ResidentGdnState::new(self, batch, d_v, d_k)
    }

    /// Creates a GPU-resident linear projection layer with persistent weights and optional bias.
    pub fn create_resident_projection(
        &self,
        weight: &[f32],
        bias: Option<&[f32]>,
        in_features: usize,
        out_features: usize,
    ) -> Result<ResidentProjectionLayer, CudaError> {
        ResidentProjectionLayer::new(self, weight, bias, in_features, out_features)
    }

    /// Creates a GPU-resident multi-layer `Projection.head` inference model.
    pub fn create_resident_projection_head(
        &self,
        head: &ProjectionHead,
        batch: usize,
    ) -> Result<ResidentProjectionHead, CudaError> {
        ResidentProjectionHead::new(self, head, batch)
    }

    /// 1. RWKV-7 recurrent state step:
    ///
    /// `S_t = S_{t-1} * w + (S_{t-1} * a) * b^T + v * k^T` and readout `y = S_t * r`
    #[allow(clippy::too_many_arguments)]
    pub fn rwkv7_wkv_step(
        &self,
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
    ) -> Result<(), CudaError> {
        if let Some(ctx) = &self.ctx {
            let d_state = CudaBuf::from_slice(ctx, state)?;
            let d_w = CudaBuf::from_slice(ctx, w)?;
            let d_a = CudaBuf::from_slice(ctx, a)?;
            let d_b = CudaBuf::from_slice(ctx, b_vec)?;
            let d_v = CudaBuf::from_slice(ctx, v)?;
            let d_k = CudaBuf::from_slice(ctx, k)?;
            let d_r = CudaBuf::from_slice(ctx, r)?;
            let d_out = CudaBuf::alloc(ctx, out_y.len())?;

            let total_rows = (batch * heads * head_dim) as u32;
            let block_size = 256u32;
            let grid_size = total_rows.div_ceil(block_size);

            let mut state_ptr = d_state.as_dptr();
            let mut w_ptr = d_w.as_dptr();
            let mut a_ptr = d_a.as_dptr();
            let mut b_ptr = d_b.as_dptr();
            let mut v_ptr = d_v.as_dptr();
            let mut k_ptr = d_k.as_dptr();
            let mut r_ptr = d_r.as_dptr();
            let mut out_ptr = d_out.as_dptr();
            let mut b_val = batch as i32;
            let mut h_val = heads as i32;
            let mut d_val = head_dim as i32;

            let mut args: [*mut c_void; 11] = [
                &mut state_ptr as *mut _ as *mut c_void,
                &mut w_ptr as *mut _ as *mut c_void,
                &mut a_ptr as *mut _ as *mut c_void,
                &mut b_ptr as *mut _ as *mut c_void,
                &mut v_ptr as *mut _ as *mut c_void,
                &mut k_ptr as *mut _ as *mut c_void,
                &mut r_ptr as *mut _ as *mut c_void,
                &mut out_ptr as *mut _ as *mut c_void,
                &mut b_val as *mut _ as *mut c_void,
                &mut h_val as *mut _ as *mut c_void,
                &mut d_val as *mut _ as *mut c_void,
            ];

            unsafe {
                ctx.launch_kernel(
                    "rwkv7_wkv_step_f32",
                    (grid_size, 1, 1),
                    (block_size, 1, 1),
                    0,
                    &mut args,
                )?;
            }

            d_state.copy_to_host(state)?;
            d_out.copy_to_host(out_y)?;
            Ok(())
        } else {
            rwkv7_wkv_step_cpu(state, w, a, b_vec, v, k, r, out_y, batch, heads, head_dim)
                .map_err(|e| CudaError::Unavailable(e.to_string()))
        }
    }

    /// 2. Gated DeltaNet state step:
    ///
    /// `S_t = alpha * S_{t-1} * (I - beta * k k^T) + beta * v k^T` and readout `y = S_t * q`
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_state_step(
        &self,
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
    ) -> Result<(), CudaError> {
        if let Some(ctx) = &self.ctx {
            let d_state = CudaBuf::from_slice(ctx, state)?;
            let d_k_buf = CudaBuf::from_slice(ctx, k)?;
            let d_v_buf = CudaBuf::from_slice(ctx, v)?;
            let d_alpha = CudaBuf::from_slice(ctx, alpha)?;
            let d_beta = CudaBuf::from_slice(ctx, beta)?;
            let d_q = CudaBuf::from_slice(ctx, q)?;
            let d_out = CudaBuf::alloc(ctx, out_y.len())?;

            let total_rows = (batch * d_v) as u32;
            let block_size = 256u32;
            let grid_size = total_rows.div_ceil(block_size);

            let mut state_ptr = d_state.as_dptr();
            let mut k_ptr = d_k_buf.as_dptr();
            let mut v_ptr = d_v_buf.as_dptr();
            let mut alpha_ptr = d_alpha.as_dptr();
            let mut beta_ptr = d_beta.as_dptr();
            let mut q_ptr = d_q.as_dptr();
            let mut out_ptr = d_out.as_dptr();
            let mut b_val = batch as i32;
            let mut dv_val = d_v as i32;
            let mut dk_val = d_k as i32;

            let mut args: [*mut c_void; 10] = [
                &mut state_ptr as *mut _ as *mut c_void,
                &mut k_ptr as *mut _ as *mut c_void,
                &mut v_ptr as *mut _ as *mut c_void,
                &mut alpha_ptr as *mut _ as *mut c_void,
                &mut beta_ptr as *mut _ as *mut c_void,
                &mut q_ptr as *mut _ as *mut c_void,
                &mut out_ptr as *mut _ as *mut c_void,
                &mut b_val as *mut _ as *mut c_void,
                &mut dv_val as *mut _ as *mut c_void,
                &mut dk_val as *mut _ as *mut c_void,
            ];

            unsafe {
                ctx.launch_kernel(
                    "gdn_state_step_f32",
                    (grid_size, 1, 1),
                    (block_size, 1, 1),
                    0,
                    &mut args,
                )?;
            }

            d_state.copy_to_host(state)?;
            d_out.copy_to_host(out_y)?;
            Ok(())
        } else {
            gdn_state_step_cpu(state, k, v, alpha, beta, q, out_y, batch, d_v, d_k)
                .map_err(|e| CudaError::Unavailable(e.to_string()))
        }
    }

    /// 3a. Qwen3-8B / CLM-v0.1-8B RMSNorm
    pub fn qwen3_rmsnorm(
        &self,
        x: &[f32],
        weight: &[f32],
        out: &mut [f32],
        batch: usize,
        hidden_dim: usize,
        eps: f32,
    ) -> Result<(), CudaError> {
        if let Some(ctx) = &self.ctx {
            let d_x = CudaBuf::from_slice(ctx, x)?;
            let d_weight = CudaBuf::from_slice(ctx, weight)?;
            let d_out = CudaBuf::alloc(ctx, out.len())?;

            let total_rows = batch as u32;
            let block_size = 256u32;
            let grid_size = total_rows.max(1);

            let mut x_ptr = d_x.as_dptr();
            let mut w_ptr = d_weight.as_dptr();
            let mut out_ptr = d_out.as_dptr();
            let mut b_val = batch as i32;
            let mut h_val = hidden_dim as i32;
            let mut eps_val = eps;

            let mut args: [*mut c_void; 6] = [
                &mut x_ptr as *mut _ as *mut c_void,
                &mut w_ptr as *mut _ as *mut c_void,
                &mut out_ptr as *mut _ as *mut c_void,
                &mut b_val as *mut _ as *mut c_void,
                &mut h_val as *mut _ as *mut c_void,
                &mut eps_val as *mut _ as *mut c_void,
            ];

            unsafe {
                ctx.launch_kernel(
                    "qwen3_rmsnorm_f32",
                    (grid_size, 1, 1),
                    (block_size, 1, 1),
                    0,
                    &mut args,
                )?;
            }

            d_out.copy_to_host(out)?;
            Ok(())
        } else {
            qwen3_rmsnorm_cpu(x, weight, out, batch, hidden_dim, eps)
                .map_err(|e| CudaError::Unavailable(e.to_string()))
        }
    }

    /// 3b. Qwen3-8B / CLM-v0.1-8B SwiGLU activation
    pub fn qwen3_swiglu(&self, gate: &[f32], up: &[f32], out: &mut [f32]) -> Result<(), CudaError> {
        if let Some(ctx) = &self.ctx {
            let d_gate = CudaBuf::from_slice(ctx, gate)?;
            let d_up = CudaBuf::from_slice(ctx, up)?;
            let d_out = CudaBuf::alloc(ctx, out.len())?;

            let total = gate.len() as u32;
            let block_size = 256u32;
            let grid_size = total.div_ceil(block_size);

            let mut g_ptr = d_gate.as_dptr();
            let mut u_ptr = d_up.as_dptr();
            let mut out_ptr = d_out.as_dptr();
            let mut total_val = total as i32;

            let mut args: [*mut c_void; 4] = [
                &mut g_ptr as *mut _ as *mut c_void,
                &mut u_ptr as *mut _ as *mut c_void,
                &mut out_ptr as *mut _ as *mut c_void,
                &mut total_val as *mut _ as *mut c_void,
            ];

            unsafe {
                ctx.launch_kernel(
                    "qwen3_swiglu_f32",
                    (grid_size, 1, 1),
                    (block_size, 1, 1),
                    0,
                    &mut args,
                )?;
            }

            d_out.copy_to_host(out)?;
            Ok(())
        } else {
            qwen3_swiglu_cpu(gate, up, out).map_err(|e| CudaError::Unavailable(e.to_string()))
        }
    }

    /// 3c. Qwen3-8B / CLM-v0.1-8B RoPE
    #[allow(clippy::too_many_arguments)]
    pub fn qwen3_rope(
        &self,
        x: &[f32],
        out: &mut [f32],
        positions: Option<&[i32]>,
        default_pos: i32,
        batch: usize,
        num_heads: usize,
        head_dim: usize,
        theta_base: f32,
    ) -> Result<(), CudaError> {
        if let Some(ctx) = &self.ctx {
            let d_x = CudaBuf::from_slice(ctx, x)?;
            let d_out = CudaBuf::alloc(ctx, out.len())?;
            let d_pos = if let Some(p) = positions {
                Some(CudaBuf::from_slice_i32(ctx, p)?)
            } else {
                None
            };

            let total_pairs = (batch * num_heads * (head_dim / 2)) as u32;
            let block_size = 256u32;
            let grid_size = total_pairs.div_ceil(block_size);

            let mut x_ptr = d_x.as_dptr();
            let mut out_ptr = d_out.as_dptr();
            let mut pos_ptr = d_pos.as_ref().map(|p| p.as_dptr()).unwrap_or(0);
            let mut def_pos = default_pos;
            let mut b_val = batch as i32;
            let mut h_val = num_heads as i32;
            let mut d_val = head_dim as i32;
            let mut theta_val = theta_base;

            let mut args: [*mut c_void; 8] = [
                &mut x_ptr as *mut _ as *mut c_void,
                &mut out_ptr as *mut _ as *mut c_void,
                if d_pos.is_some() {
                    &mut pos_ptr as *mut _ as *mut c_void
                } else {
                    std::ptr::null_mut()
                },
                &mut def_pos as *mut _ as *mut c_void,
                &mut b_val as *mut _ as *mut c_void,
                &mut h_val as *mut _ as *mut c_void,
                &mut d_val as *mut _ as *mut c_void,
                &mut theta_val as *mut _ as *mut c_void,
            ];

            unsafe {
                ctx.launch_kernel(
                    "qwen3_rope_f32",
                    (grid_size, 1, 1),
                    (block_size, 1, 1),
                    0,
                    &mut args,
                )?;
            }

            d_out.copy_to_host(out)?;
            Ok(())
        } else {
            qwen3_rope_cpu(
                x,
                out,
                positions,
                default_pos,
                batch,
                num_heads,
                head_dim,
                theta_base,
            )
            .map_err(|e| CudaError::Unavailable(e.to_string()))
        }
    }

    /// 4. Projection.head linear + GELU
    #[allow(clippy::too_many_arguments)]
    pub fn projection_linear_gelu(
        &self,
        x: &[f32],
        weight: &[f32],
        bias: Option<&[f32]>,
        out: &mut [f32],
        batch: usize,
        in_features: usize,
        out_features: usize,
    ) -> Result<(), CudaError> {
        if let Some(ctx) = &self.ctx {
            let d_x = CudaBuf::from_slice(ctx, x)?;
            let d_w = CudaBuf::from_slice(ctx, weight)?;
            let d_b = if let Some(b) = bias {
                Some(CudaBuf::from_slice(ctx, b)?)
            } else {
                None
            };
            let d_out = CudaBuf::alloc(ctx, out.len())?;

            let total = (batch * out_features) as u32;
            let block_size = 256u32;
            let grid_size = total.div_ceil(8).max(1);

            let mut x_ptr = d_x.as_dptr();
            let mut w_ptr = d_w.as_dptr();
            let mut b_ptr = d_b.as_ref().map(|b| b.as_dptr()).unwrap_or(0);
            let mut out_ptr = d_out.as_dptr();
            let mut b_val = batch as i32;
            let mut in_val = in_features as i32;
            let mut out_val = out_features as i32;

            let mut args: [*mut c_void; 7] = [
                &mut x_ptr as *mut _ as *mut c_void,
                &mut w_ptr as *mut _ as *mut c_void,
                if d_b.is_some() {
                    &mut b_ptr as *mut _ as *mut c_void
                } else {
                    std::ptr::null_mut()
                },
                &mut out_ptr as *mut _ as *mut c_void,
                &mut b_val as *mut _ as *mut c_void,
                &mut in_val as *mut _ as *mut c_void,
                &mut out_val as *mut _ as *mut c_void,
            ];

            unsafe {
                ctx.launch_kernel(
                    "projection_linear_gelu_f32",
                    (grid_size, 1, 1),
                    (block_size, 1, 1),
                    0,
                    &mut args,
                )?;
            }

            d_out.copy_to_host(out)?;
            Ok(())
        } else {
            projection_linear_gelu_cpu(x, weight, bias, out, batch, in_features, out_features)
                .map_err(|e| CudaError::Unavailable(e.to_string()))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_engine_init_auto_or_cpu() {
        let cpu_engine = SwarmGpuEngine::new(BackendMode::Cpu).unwrap();
        assert!(!cpu_engine.is_cuda());
        assert!(cpu_engine.device_name().contains("CPU"));

        let auto_engine = SwarmGpuEngine::new(BackendMode::Auto).unwrap();
        if is_cuda_available() {
            assert!(auto_engine.is_cuda());
        } else {
            assert!(!auto_engine.is_cuda());
        }
    }

    #[test]
    fn test_rwkv7_wkv_step_reference_and_parity() {
        let batch = 2;
        let heads = 2;
        let head_dim = 4;
        let mat_len = batch * heads * head_dim * head_dim;
        let vec_len = batch * heads * head_dim;

        let state = vec![0.5f32; mat_len];
        let w = vec![0.9f32; vec_len];
        let a = vec![0.1f32; vec_len];
        let b = vec![0.2f32; vec_len];
        let v = vec![0.3f32; vec_len];
        let k = vec![0.4f32; vec_len];
        let r = vec![0.5f32; vec_len];
        let mut out_cpu = vec![0.0f32; vec_len];

        let mut state_cpu = state.clone();
        rwkv7_wkv_step_cpu(
            &mut state_cpu,
            &w,
            &a,
            &b,
            &v,
            &k,
            &r,
            &mut out_cpu,
            batch,
            heads,
            head_dim,
        )
        .unwrap();

        // Output must be finite and positive given positive inputs
        assert!(out_cpu.iter().all(|&x| x > 0.0 && x.is_finite()));

        if is_cuda_available() {
            let engine = SwarmGpuEngine::new(BackendMode::Cuda).unwrap();
            let mut state_cuda = state.clone();
            let mut out_cuda = vec![0.0f32; vec_len];

            engine
                .rwkv7_wkv_step(
                    &mut state_cuda,
                    &w,
                    &a,
                    &b,
                    &v,
                    &k,
                    &r,
                    &mut out_cuda,
                    batch,
                    heads,
                    head_dim,
                )
                .unwrap();

            assert!(max_abs_diff(&state_cpu, &state_cuda) < 1e-4);
            assert!(max_abs_diff(&out_cpu, &out_cuda) < 1e-4);
        }
    }

    #[test]
    fn test_gdn_state_step_reference_and_parity() {
        let batch = 2;
        let d_v = 3;
        let d_k = 4;
        let mat_len = batch * d_v * d_k;

        let state_init = vec![0.2f32; mat_len];
        let k = vec![0.5f32; batch * d_k];
        let v = vec![0.8f32; batch * d_v];
        let alpha = vec![0.95f32; batch];
        let beta = vec![0.5f32; batch];
        let q = vec![0.25f32; batch * d_k];

        let mut state_cpu = state_init.clone();
        let mut out_cpu = vec![0.0f32; batch * d_v];
        gdn_state_step_cpu(
            &mut state_cpu,
            &k,
            &v,
            &alpha,
            &beta,
            &q,
            &mut out_cpu,
            batch,
            d_v,
            d_k,
        )
        .unwrap();

        assert!(out_cpu.iter().all(|&x| x > 0.0 && x.is_finite()));

        if is_cuda_available() {
            let engine = SwarmGpuEngine::new(BackendMode::Cuda).unwrap();
            let mut state_cuda = state_init.clone();
            let mut out_cuda = vec![0.0f32; batch * d_v];

            engine
                .gdn_state_step(
                    &mut state_cuda,
                    &k,
                    &v,
                    &alpha,
                    &beta,
                    &q,
                    &mut out_cuda,
                    batch,
                    d_v,
                    d_k,
                )
                .unwrap();

            assert!(max_abs_diff(&state_cpu, &state_cuda) < 1e-4);
            assert!(max_abs_diff(&out_cpu, &out_cuda) < 1e-4);
        }
    }

    #[test]
    fn test_qwen3_primitives_reference_and_parity() {
        // 1. RMSNorm
        let batch = 2;
        let hidden_dim = 4;
        let x = vec![1.0f32, -2.0, 3.0, -4.0, 2.0, 0.0, -2.0, 1.0];
        let weight = vec![1.0f32, 1.5, 0.5, 2.0];
        let mut out_norm_cpu = vec![0.0f32; batch * hidden_dim];
        qwen3_rmsnorm_cpu(&x, &weight, &mut out_norm_cpu, batch, hidden_dim, 1e-6).unwrap();
        assert!(out_norm_cpu.iter().all(|&v| v.is_finite()));

        // 2. SwiGLU
        let gate = vec![-1.0f32, 0.0, 1.0, 2.0];
        let up = vec![2.0f32, 3.0, 0.5, -1.0];
        let mut out_swiglu_cpu = vec![0.0f32; 4];
        qwen3_swiglu_cpu(&gate, &up, &mut out_swiglu_cpu).unwrap();
        assert!(out_swiglu_cpu.iter().all(|&v| v.is_finite()));

        // 3. RoPE
        let num_heads = 2;
        let head_dim = 4;
        let x_rope = vec![1.0f32; batch * num_heads * head_dim];
        let mut out_rope_cpu = vec![0.0f32; batch * num_heads * head_dim];
        let positions = vec![0, 5];
        qwen3_rope_cpu(
            &x_rope,
            &mut out_rope_cpu,
            Some(&positions),
            0,
            batch,
            num_heads,
            head_dim,
            10000.0,
        )
        .unwrap();
        assert!(out_rope_cpu.iter().all(|&v| v.is_finite()));

        if is_cuda_available() {
            let engine = SwarmGpuEngine::new(BackendMode::Cuda).unwrap();

            let mut out_norm_cuda = vec![0.0f32; batch * hidden_dim];
            engine
                .qwen3_rmsnorm(&x, &weight, &mut out_norm_cuda, batch, hidden_dim, 1e-6)
                .unwrap();
            assert!(max_abs_diff(&out_norm_cpu, &out_norm_cuda) < 1e-4);

            let mut out_swiglu_cuda = vec![0.0f32; 4];
            engine
                .qwen3_swiglu(&gate, &up, &mut out_swiglu_cuda)
                .unwrap();
            assert!(max_abs_diff(&out_swiglu_cpu, &out_swiglu_cuda) < 1e-4);

            let mut out_rope_cuda = vec![0.0f32; batch * num_heads * head_dim];
            engine
                .qwen3_rope(
                    &x_rope,
                    &mut out_rope_cuda,
                    Some(&positions),
                    0,
                    batch,
                    num_heads,
                    head_dim,
                    10000.0,
                )
                .unwrap();
            assert!(max_abs_diff(&out_rope_cpu, &out_rope_cuda) < 1e-4);
        }
    }

    #[test]
    fn test_projection_linear_gelu_reference_and_parity() {
        let batch = 2;
        let in_features = 3;
        let out_features = 2;

        let x = vec![1.0f32, 0.5, -1.0, 2.0, -1.5, 0.0];
        let weight = vec![0.1f32, -0.2, 0.3, -0.4, 0.5, -0.6];
        let bias = vec![0.05f32, -0.05];

        let mut out_cpu = vec![0.0f32; batch * out_features];
        projection_linear_gelu_cpu(
            &x,
            &weight,
            Some(&bias),
            &mut out_cpu,
            batch,
            in_features,
            out_features,
        )
        .unwrap();

        assert!(out_cpu.iter().all(|&v| v.is_finite()));

        if is_cuda_available() {
            let engine = SwarmGpuEngine::new(BackendMode::Cuda).unwrap();
            let mut out_cuda = vec![0.0f32; batch * out_features];
            engine
                .projection_linear_gelu(
                    &x,
                    &weight,
                    Some(&bias),
                    &mut out_cuda,
                    batch,
                    in_features,
                    out_features,
                )
                .unwrap();

            assert!(max_abs_diff(&out_cpu, &out_cuda) < 1e-4);
        }
    }

    #[test]
    fn test_resident_rwkv7_multi_step_parity_and_clone_isolation() {
        let batch = 2;
        let heads = 2;
        let head_dim = 4;
        let mat_len = batch * heads * head_dim * head_dim;
        let vec_len = batch * heads * head_dim;

        let initial_state = vec![0.1f32; mat_len];
        let w = vec![0.9f32; vec_len];
        let a = vec![0.05f32; vec_len];
        let b = vec![0.02f32; vec_len];
        let v = vec![0.3f32; vec_len];
        let k = vec![0.4f32; vec_len];
        let r = vec![0.5f32; vec_len];

        // 1. Reference rollout on CPU
        let mut ref_state = initial_state.clone();
        let mut ref_out_1 = vec![0.0f32; vec_len];
        let mut ref_out_2 = vec![0.0f32; vec_len];
        rwkv7_wkv_step_cpu(
            &mut ref_state,
            &w,
            &a,
            &b,
            &v,
            &k,
            &r,
            &mut ref_out_1,
            batch,
            heads,
            head_dim,
        )
        .unwrap();
        rwkv7_wkv_step_cpu(
            &mut ref_state,
            &w,
            &a,
            &b,
            &v,
            &k,
            &r,
            &mut ref_out_2,
            batch,
            heads,
            head_dim,
        )
        .unwrap();

        // 2. Resident rollout on CPU engine
        let cpu_engine = SwarmGpuEngine::new(BackendMode::Cpu).unwrap();
        let mut res_cpu =
            ResidentRwkv7State::from_slice(&cpu_engine, &initial_state, batch, heads, head_dim)
                .unwrap();
        let mut res_out_1 = vec![0.0f32; vec_len];
        let mut res_out_2 = vec![0.0f32; vec_len];
        res_cpu
            .step_resident(&w, &a, &b, &v, &k, &r, &mut res_out_1)
            .unwrap();
        assert_eq!(res_out_1, ref_out_1);

        // Snapshot / Clone isolation check at step 1
        let mut clone_cpu = res_cpu.clone();
        let clone_state_before = clone_cpu.download_state_vec().unwrap();

        // Advance original to step 2
        res_cpu
            .step_resident(&w, &a, &b, &v, &k, &r, &mut res_out_2)
            .unwrap();
        assert_eq!(res_out_2, ref_out_2);
        assert_eq!(res_cpu.download_state_vec().unwrap(), ref_state);

        // Verify clone did not advance when original advanced
        let clone_state_after = clone_cpu.download_state_vec().unwrap();
        assert_eq!(clone_state_before, clone_state_after);
        assert_ne!(clone_state_after, res_cpu.download_state_vec().unwrap());

        // Now advance clone independently and check parity
        let mut clone_out_2 = vec![0.0f32; vec_len];
        clone_cpu
            .step_resident(&w, &a, &b, &v, &k, &r, &mut clone_out_2)
            .unwrap();
        assert_eq!(clone_out_2, ref_out_2);
        assert_eq!(clone_cpu.download_state_vec().unwrap(), ref_state);

        // 3. Parity with CUDA if available
        if is_cuda_available() {
            let cuda_engine = SwarmGpuEngine::new(BackendMode::Cuda).unwrap();
            let mut res_cuda = ResidentRwkv7State::from_slice(
                &cuda_engine,
                &initial_state,
                batch,
                heads,
                head_dim,
            )
            .unwrap();
            assert!(res_cuda.is_cuda());

            let mut cuda_out_1 = vec![0.0f32; vec_len];
            let mut cuda_out_2 = vec![0.0f32; vec_len];
            res_cuda
                .step_resident(&w, &a, &b, &v, &k, &r, &mut cuda_out_1)
                .unwrap();
            assert!(max_abs_diff(&cuda_out_1, &ref_out_1) < 1e-4);

            let mut cuda_clone = res_cuda.clone();
            assert!(cuda_clone.is_cuda());

            res_cuda
                .step_resident(&w, &a, &b, &v, &k, &r, &mut cuda_out_2)
                .unwrap();
            assert!(max_abs_diff(&cuda_out_2, &ref_out_2) < 1e-4);

            let final_cuda_state = res_cuda.download_state_vec().unwrap();
            assert!(max_abs_diff(&final_cuda_state, &ref_state) < 1e-4);

            // Verify clone isolation on GPU
            let clone_cuda_out_1 = cuda_clone.download_state_vec().unwrap();
            assert!(max_abs_diff(&clone_cuda_out_1, &final_cuda_state) > 1e-4);

            let mut clone_cuda_out_2 = vec![0.0f32; vec_len];
            cuda_clone
                .step_resident(&w, &a, &b, &v, &k, &r, &mut clone_cuda_out_2)
                .unwrap();
            assert!(max_abs_diff(&clone_cuda_out_2, &ref_out_2) < 1e-4);
        }
    }

    #[test]
    fn test_resident_gdn_multi_step_parity_and_clone_isolation() {
        let batch = 2;
        let d_v = 3;
        let d_k = 4;
        let mat_len = batch * d_v * d_k;

        let initial_state = vec![0.2f32; mat_len];
        let k = vec![0.5f32; batch * d_k];
        let v = vec![0.8f32; batch * d_v];
        let alpha = vec![0.95f32; batch];
        let beta = vec![0.5f32; batch];
        let q = vec![0.25f32; batch * d_k];

        // 1. Reference CPU rollout
        let mut ref_state = initial_state.clone();
        let mut ref_out_1 = vec![0.0f32; batch * d_v];
        let mut ref_out_2 = vec![0.0f32; batch * d_v];
        gdn_state_step_cpu(
            &mut ref_state,
            &k,
            &v,
            &alpha,
            &beta,
            &q,
            &mut ref_out_1,
            batch,
            d_v,
            d_k,
        )
        .unwrap();
        gdn_state_step_cpu(
            &mut ref_state,
            &k,
            &v,
            &alpha,
            &beta,
            &q,
            &mut ref_out_2,
            batch,
            d_v,
            d_k,
        )
        .unwrap();

        // 2. Resident CPU rollout
        let cpu_engine = SwarmGpuEngine::new(BackendMode::Cpu).unwrap();
        let mut res_cpu =
            ResidentGdnState::from_slice(&cpu_engine, &initial_state, batch, d_v, d_k).unwrap();
        let mut res_out_1 = vec![0.0f32; batch * d_v];
        let mut res_out_2 = vec![0.0f32; batch * d_v];
        res_cpu
            .step_resident(&k, &v, &alpha, &beta, &q, &mut res_out_1)
            .unwrap();
        assert_eq!(res_out_1, ref_out_1);

        let clone_cpu = res_cpu.clone();
        res_cpu
            .step_resident(&k, &v, &alpha, &beta, &q, &mut res_out_2)
            .unwrap();
        assert_eq!(res_out_2, ref_out_2);
        assert_eq!(res_cpu.download_state_vec().unwrap(), ref_state);

        // Clone isolation check
        assert_ne!(
            clone_cpu.download_state_vec().unwrap(),
            res_cpu.download_state_vec().unwrap()
        );

        // 3. CUDA parity
        if is_cuda_available() {
            let cuda_engine = SwarmGpuEngine::new(BackendMode::Cuda).unwrap();
            let mut res_cuda =
                ResidentGdnState::from_slice(&cuda_engine, &initial_state, batch, d_v, d_k)
                    .unwrap();
            let mut cuda_out_1 = vec![0.0f32; batch * d_v];
            let mut cuda_out_2 = vec![0.0f32; batch * d_v];
            res_cuda
                .step_resident(&k, &v, &alpha, &beta, &q, &mut cuda_out_1)
                .unwrap();
            assert!(max_abs_diff(&cuda_out_1, &ref_out_1) < 1e-4);

            let mut cuda_clone = res_cuda.clone();
            res_cuda
                .step_resident(&k, &v, &alpha, &beta, &q, &mut cuda_out_2)
                .unwrap();
            assert!(max_abs_diff(&cuda_out_2, &ref_out_2) < 1e-4);
            assert!(max_abs_diff(&res_cuda.download_state_vec().unwrap(), &ref_state) < 1e-4);

            let mut cuda_clone_out = vec![0.0f32; batch * d_v];
            cuda_clone
                .step_resident(&k, &v, &alpha, &beta, &q, &mut cuda_clone_out)
                .unwrap();
            assert!(max_abs_diff(&cuda_clone_out, &ref_out_2) < 1e-4);
        }
    }

    #[test]
    fn test_resident_projection_multi_step_parity_and_clone_isolation() {
        let batch = 2;
        let in_features = 3;
        let out_features = 2;

        let weight = vec![0.1f32, -0.2, 0.3, -0.4, 0.5, -0.6];
        let bias = vec![0.05f32, -0.05];
        let x1 = vec![1.0f32, 0.5, -1.0, 2.0, -1.5, 0.0];
        let x2 = vec![-0.5f32, 1.2, 0.3, 0.0, -1.0, 2.5];

        let mut ref_out_1 = vec![0.0f32; batch * out_features];
        let mut ref_out_2 = vec![0.0f32; batch * out_features];
        projection_linear_gelu_cpu(
            &x1,
            &weight,
            Some(&bias),
            &mut ref_out_1,
            batch,
            in_features,
            out_features,
        )
        .unwrap();
        projection_linear_gelu_cpu(
            &x2,
            &weight,
            Some(&bias),
            &mut ref_out_2,
            batch,
            in_features,
            out_features,
        )
        .unwrap();

        // Resident CPU
        let cpu_engine = SwarmGpuEngine::new(BackendMode::Cpu).unwrap();
        let mut res_proj = ResidentProjectionLayer::new(
            &cpu_engine,
            &weight,
            Some(&bias),
            in_features,
            out_features,
        )
        .unwrap();
        let mut res_out_1 = vec![0.0f32; batch * out_features];
        let mut res_out_2 = vec![0.0f32; batch * out_features];
        res_proj.forward_resident(&x1, &mut res_out_1).unwrap();
        res_proj.forward_resident(&x2, &mut res_out_2).unwrap();
        assert_eq!(res_out_1, ref_out_1);
        assert_eq!(res_out_2, ref_out_2);

        // Clone
        let mut clone_proj = res_proj.clone();
        let mut clone_out_2 = vec![0.0f32; batch * out_features];
        clone_proj.forward_resident(&x2, &mut clone_out_2).unwrap();
        assert_eq!(clone_out_2, ref_out_2);

        // CUDA parity
        if is_cuda_available() {
            let cuda_engine = SwarmGpuEngine::new(BackendMode::Cuda).unwrap();
            let mut cuda_proj = ResidentProjectionLayer::new(
                &cuda_engine,
                &weight,
                Some(&bias),
                in_features,
                out_features,
            )
            .unwrap();
            let mut cuda_out_1 = vec![0.0f32; batch * out_features];
            let mut cuda_out_2 = vec![0.0f32; batch * out_features];
            cuda_proj.forward_resident(&x1, &mut cuda_out_1).unwrap();
            cuda_proj.forward_resident(&x2, &mut cuda_out_2).unwrap();
            assert!(max_abs_diff(&cuda_out_1, &ref_out_1) < 1e-4);
            assert!(max_abs_diff(&cuda_out_2, &ref_out_2) < 1e-4);

            let mut cuda_clone = cuda_proj.clone();
            let mut cuda_clone_out = vec![0.0f32; batch * out_features];
            cuda_clone
                .forward_resident(&x2, &mut cuda_clone_out)
                .unwrap();
            assert!(max_abs_diff(&cuda_clone_out, &ref_out_2) < 1e-4);
        }
    }

    #[test]
    fn test_row_major_sgemm_cpu_and_cublas_parity() {
        let m = 3;
        let k = 4;
        let n = 2;

        let a = vec![
            1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
        ];
        let b = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let mut c_cpu = vec![0.0f32; m * n];

        // A * B manually:
        // row 0: [1*1 + 2*3 + 3*5 + 4*7, 1*2 + 2*4 + 3*6 + 4*8] = [1+6+15+28, 2+8+18+32] = [50, 60]
        // row 1: [5*1 + 6*3 + 7*5 + 8*7, 5*2 + 6*4 + 7*6 + 8*8] = [5+18+35+56, 10+24+42+64] = [114, 140]
        // row 2: [9*1 + 10*3 + 11*5 + 12*7, 9*2 + 10*4 + 11*6 + 12*8] = [9+30+55+84, 18+40+66+96] = [178, 220]
        crate::cublas::sgemm_row_major_cpu(m, n, k, 1.0, &a, &b, 0.0, &mut c_cpu);
        let expected = vec![50.0f32, 60.0, 114.0, 140.0, 178.0, 220.0];
        assert_eq!(c_cpu, expected);

        // Test beta accumulation
        crate::cublas::sgemm_row_major_cpu(m, n, k, 2.0, &a, &b, 0.5, &mut c_cpu);
        // expected: 2.0 * [50, 60, ...] + 0.5 * [50, 60, ...] = 2.5 * expected
        for (actual, exp) in c_cpu.iter().zip(expected.iter()) {
            assert!((actual - 2.5 * exp).abs() < 1e-4);
        }

        if is_cuda_available() && is_cublas_available() {
            let ctx = CudaContext::init().unwrap();
            let cublas = CublasHandle::new(&ctx).unwrap();

            let d_a = CudaBuf::from_slice(&ctx, &a).unwrap();
            let d_b = CudaBuf::from_slice(&ctx, &b).unwrap();
            let mut d_c = CudaBuf::alloc(&ctx, m * n).unwrap();

            cublas
                .sgemm_row_major(m, n, k, 1.0, &d_a, &d_b, 0.0, &mut d_c)
                .unwrap();

            let c_gpu = d_c.to_vec().unwrap();
            assert!(max_abs_diff(&c_gpu, &expected) < 1e-4);
        }
    }

    #[test]
    fn test_safetensors_f32_bf16_load_roundtrip() {
        let t1_data = vec![1.0f32, -2.5, 3.125, 0.0, 42.0, -100.5];
        let t2_data = vec![0.5f32, 1.5, -0.75, 2.25];

        let tensors = [
            ("layer.weight", &[2, 3][..], t1_data.as_slice()),
            ("layer.bias", &[4][..], t2_data.as_slice()),
        ];

        // 1. F32 roundtrip
        let bytes_f32 = SafeTensors::save_to_bytes(&tensors, false);
        let loaded_f32 = SafeTensors::load_from_bytes(&bytes_f32).unwrap();
        assert_eq!(loaded_f32.len(), 2);

        let t1_loaded = loaded_f32.get("layer.weight").unwrap();
        assert_eq!(t1_loaded.shape, vec![2, 3]);
        assert_eq!(t1_loaded.data, t1_data);

        let t2_loaded = loaded_f32.get("layer.bias").unwrap();
        assert_eq!(t2_loaded.shape, vec![4]);
        assert_eq!(t2_loaded.data, t2_data);

        // 2. BF16 roundtrip
        let bytes_bf16 = SafeTensors::save_to_bytes(&tensors, true);
        let loaded_bf16 = SafeTensors::load_from_bytes(&bytes_bf16).unwrap();
        assert_eq!(loaded_bf16.len(), 2);

        let t1_bf16 = loaded_bf16.get("layer.weight").unwrap();
        assert_eq!(t1_bf16.shape, vec![2, 3]);
        assert!(max_abs_diff(&t1_bf16.data, &t1_data) < 1e-2);

        let t2_bf16 = loaded_bf16.get("layer.bias").unwrap();
        assert_eq!(t2_bf16.shape, vec![4]);
        assert!(max_abs_diff(&t2_bf16.data, &t2_data) < 1e-2);
    }

    #[test]
    fn test_rwkv7_multilayer_forward_parity_and_state_progression() {
        let num_layers = 4;
        let d_model = 128;
        let heads = 4;
        let head_dim = 32;
        let d_ffn = 256;
        let batch = 2;

        let model = Rwkv7Model::synthetic(num_layers, d_model, heads, head_dim, d_ffn);
        let engine = SwarmGpuEngine::new(BackendMode::Auto).unwrap();

        let x1 = vec![0.05f32; batch * d_model];
        let x2 = vec![-0.03f32; batch * d_model];

        // Reference CPU execution
        let mut cpu_states = vec![vec![0.0f32; batch * heads * head_dim * head_dim]; num_layers];
        let mut out1_cpu = vec![0.0f32; batch * d_model];
        let mut out2_cpu = vec![0.0f32; batch * d_model];

        model
            .forward_cpu(&mut cpu_states, &x1, &mut out1_cpu, batch)
            .unwrap();
        model
            .forward_cpu(&mut cpu_states, &x2, &mut out2_cpu, batch)
            .unwrap();

        // State progression check: states must be non-zero after steps
        for (l, s) in cpu_states.iter().enumerate() {
            let sum_sq: f32 = s.iter().map(|&v| v * v).sum();
            assert!(
                sum_sq > 1e-12,
                "layer {l} state should have progressed and be non-zero"
            );
        }

        // Resident model execution (GPU or CPU fallback)
        let mut res_model = ResidentRwkv7Model::new(&engine, &model, batch).unwrap();
        let mut out1_res = vec![0.0f32; batch * d_model];
        let mut out2_res = vec![0.0f32; batch * d_model];

        res_model.forward(&x1, &mut out1_res).unwrap();
        assert!(max_abs_diff(&out1_res, &out1_cpu) < 1e-3);

        res_model.forward(&x2, &mut out2_res).unwrap();
        assert!(max_abs_diff(&out2_res, &out2_cpu) < 1e-3);

        // Download state check
        let mut downloaded = vec![0.0f32; batch * heads * head_dim * head_dim];
        res_model.download_state(0, &mut downloaded).unwrap();
        assert!(max_abs_diff(&downloaded, &cpu_states[0]) < 1e-3);

        // Reset state check
        res_model.reset_state().unwrap();
        res_model.download_state(0, &mut downloaded).unwrap();
        assert_eq!(downloaded, vec![0.0f32; downloaded.len()]);
    }

    #[test]
    fn test_qwen3_multilayer_forward_parity() {
        let num_layers = 4;
        let d_model = 128;
        let num_heads = 4;
        let num_kv_heads = 2;
        let head_dim = 32;
        let intermediate_dim = 256;
        let batch = 2;
        let seq_len = 4;

        let model = Qwen3Model::synthetic(
            num_layers,
            d_model,
            num_heads,
            num_kv_heads,
            head_dim,
            intermediate_dim,
        );
        let engine = SwarmGpuEngine::new(BackendMode::Auto).unwrap();

        let total_tokens = batch * seq_len;
        let mut x = Vec::with_capacity(total_tokens * d_model);
        for i in 0..total_tokens * d_model {
            x.push(((i % 17) as f32 - 8.0) * 0.01f32);
        }

        // Test LastToken pooling
        let mut out_last_cpu = vec![0.0f32; batch * d_model];
        model
            .forward_cpu(
                &x,
                batch,
                seq_len,
                PoolingMode::LastToken,
                &mut out_last_cpu,
            )
            .unwrap();

        let mut res_model = ResidentQwen3Model::new(&engine, &model, batch, seq_len).unwrap();
        let mut out_last_res = vec![0.0f32; batch * d_model];
        res_model
            .forward(&x, PoolingMode::LastToken, &mut out_last_res)
            .unwrap();
        assert!(max_abs_diff(&out_last_res, &out_last_cpu) < 1e-3);

        // Test Mean pooling
        let mut out_mean_cpu = vec![0.0f32; batch * d_model];
        model
            .forward_cpu(&x, batch, seq_len, PoolingMode::Mean, &mut out_mean_cpu)
            .unwrap();

        let mut out_mean_res = vec![0.0f32; batch * d_model];
        res_model
            .forward(&x, PoolingMode::Mean, &mut out_mean_res)
            .unwrap();
        assert!(max_abs_diff(&out_mean_res, &out_mean_cpu) < 1e-3);
    }

    #[test]
    fn test_projection_head_safetensors_load_and_parity() {
        let temp_dir = std::env::temp_dir().join(format!("proj_test_{}", std::process::id()));
        let head_synth = ProjectionHead::synthetic(16, 8, 3, 4);

        // Save synthetic head to disk
        head_synth.save_dir(&temp_dir, false).unwrap();

        // Load head via load_dir (which reads projection.json and projection.safetensors via load_safetensors_file)
        let loaded = ProjectionHead::load_dir(&temp_dir).unwrap();
        assert_eq!(loaded.inp.in_dim, 16);
        assert_eq!(loaded.inp.out_dim, 8);
        assert_eq!(loaded.hidden.len(), 1);
        assert_eq!(loaded.out.out_dim, 4);
        assert_eq!(
            loaded.sha256,
            loaded.meta.as_ref().unwrap().projection_sha256
        );

        let batch = 2;
        let mut x = vec![0.0f32; batch * 16];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i % 7) as f32 - 3.0) * 0.1;
        }

        let mut out_cpu = vec![0.0f32; batch * 4];
        loaded.forward_cpu(&x, &mut out_cpu, batch).unwrap();

        let engine = SwarmGpuEngine::new(BackendMode::Auto).unwrap();
        let mut res_head = ResidentProjectionHead::new(&engine, &loaded, batch).unwrap();
        let mut out_res = vec![0.0f32; batch * 4];
        res_head.forward(&x, &mut out_res).unwrap();

        let diff = max_abs_diff(&out_cpu, &out_res);
        let cos = cosine_similarity(&out_cpu, &out_res);
        assert!(diff < 1e-4, "diff = {diff}");
        assert!(cos > 0.999999, "cos = {cos}");

        // Also test BF16 roundtrip save/load
        head_synth.save_dir(&temp_dir, true).unwrap();
        let loaded_bf16 = ProjectionHead::load_dir(&temp_dir).unwrap();
        let mut out_bf16_cpu = vec![0.0f32; batch * 4];
        loaded_bf16
            .forward_cpu(&x, &mut out_bf16_cpu, batch)
            .unwrap();
        let cos_bf16 = cosine_similarity(&out_cpu, &out_bf16_cpu);
        assert!(cos_bf16 > 0.999, "BF16 cos = {cos_bf16}");

        // Clean up
        let _ = std::fs::remove_dir_all(&temp_dir);
    }

    #[test]
    fn test_multi_context_interleaved_determinism() {
        if !is_cuda_available() {
            return;
        }
        let engine_a = SwarmGpuEngine::new(BackendMode::Cuda).unwrap();
        let engine_b = SwarmGpuEngine::new(BackendMode::Cuda).unwrap();

        let heads = 4usize;
        let head_dim = 8usize;
        let batch = 2usize;
        let n = batch * heads * head_dim;

        let mut st_a = ResidentRwkv7State::new(&engine_a, batch, heads, head_dim).unwrap();
        let mut st_b = ResidentRwkv7State::new(&engine_b, batch, heads, head_dim).unwrap();
        let mut st_ref = ResidentRwkv7State::new(&engine_a, batch, heads, head_dim).unwrap();

        let w: Vec<f32> = (0..n).map(|i| -0.05 - 0.01 * ((i % 7) as f32)).collect();
        let k: Vec<f32> = (0..n).map(|i| ((i % 5) as f32 - 2.0) * 0.1).collect();
        let v: Vec<f32> = (0..n).map(|i| ((i % 6) as f32 - 2.5) * 0.1).collect();
        let a: Vec<f32> = (0..n).map(|i| ((i % 4) as f32) * 0.05).collect();
        let b: Vec<f32> = (0..n).map(|i| -((i % 4) as f32) * 0.05).collect();
        let r: Vec<f32> = (0..n).map(|i| 0.2 + ((i % 3) as f32) * 0.1).collect();

        let mut y_ref = vec![0.0f32; n];
        for _ in 0..3 {
            st_ref
                .step_resident(&w, &a, &b, &v, &k, &r, &mut y_ref)
                .unwrap();
        }

        let mut y_a = vec![0.0f32; n];
        let mut y_b = vec![0.0f32; n];
        for _ in 0..3 {
            st_a.step_resident(&w, &a, &b, &v, &k, &r, &mut y_a)
                .unwrap();
            st_b.step_resident(&w, &a, &b, &v, &k, &r, &mut y_b)
                .unwrap();
        }
        assert_eq!(max_abs_diff(&y_ref, &y_a), 0.0);
        assert_eq!(max_abs_diff(&y_ref, &y_b), 0.0);

        let head = ProjectionHead::synthetic(16, 8, 3, 4);
        let x = vec![0.15f32; batch * 16];
        let mut res_a = ResidentProjectionHead::new(&engine_a, &head, batch).unwrap();
        let mut res_b = ResidentProjectionHead::new(&engine_b, &head, batch).unwrap();
        let mut out_a = vec![0.0f32; batch * 4];
        let mut out_b = vec![0.0f32; batch * 4];
        res_a.forward(&x, &mut out_a).unwrap();
        res_b.forward(&x, &mut out_b).unwrap();
        assert_eq!(max_abs_diff(&out_a, &out_b), 0.0);

        let a_mat = vec![0.25f32; 4 * 8];
        let b_mat = vec![0.5f32; 4 * 8];
        let da_a = CudaBuf::from_slice(engine_a.cuda_context().unwrap(), &a_mat).unwrap();
        let db_a = CudaBuf::from_slice(engine_a.cuda_context().unwrap(), &b_mat).unwrap();
        let mut dc_a = CudaBuf::alloc(engine_a.cuda_context().unwrap(), 16).unwrap();
        let da_b = CudaBuf::from_slice(engine_b.cuda_context().unwrap(), &a_mat).unwrap();
        let db_b = CudaBuf::from_slice(engine_b.cuda_context().unwrap(), &b_mat).unwrap();
        let mut dc_b = CudaBuf::alloc(engine_b.cuda_context().unwrap(), 16).unwrap();
        engine_a
            .cublas()
            .unwrap()
            .sgemm_nt_row_major(4, 4, 8, 1.0, &da_a, &db_a, 0.0, &mut dc_a)
            .unwrap();
        engine_b
            .cublas()
            .unwrap()
            .sgemm_nt_row_major(4, 4, 8, 1.0, &da_b, &db_b, 0.0, &mut dc_b)
            .unwrap();
        let mut hc_a = vec![0.0f32; 16];
        let mut hc_b = vec![0.0f32; 16];
        dc_a.copy_to_host(&mut hc_a).unwrap();
        dc_b.copy_to_host(&mut hc_b).unwrap();
        assert_eq!(max_abs_diff(&hc_a, &hc_b), 0.0);
    }
}
