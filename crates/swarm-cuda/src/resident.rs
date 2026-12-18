//! GPU-resident and CPU-reference state and weight buffers.
//!
//! Provides zero-copy recurrent rollouts with preallocated device buffers,
//! eliminating per-step `cuMemAlloc`/`cuMemFree` calls and device transfers
//! across sequential inference steps.

use std::os::raw::c_void;
use std::sync::Arc;

use crate::SwarmGpuEngine;
use crate::cpu_ref::{gdn_state_step_cpu, projection_linear_gelu_cpu, rwkv7_wkv_step_cpu};
use crate::driver::{CudaBuf, CudaContext, CudaError};
use crate::models::ProjectionHead;

/// Internal storage for resident RWKV-7 recurrent state and reusable scratch buffers.
enum Rwkv7Storage {
    Cuda {
        ctx: Arc<CudaContext>,
        d_state: CudaBuf<f32>,
        d_w: CudaBuf<f32>,
        d_a: CudaBuf<f32>,
        d_b: CudaBuf<f32>,
        d_v: CudaBuf<f32>,
        d_k: CudaBuf<f32>,
        d_r: CudaBuf<f32>,
        d_out: CudaBuf<f32>,
    },
    Cpu {
        state: Vec<f32>,
    },
}

/// GPU-resident (or CPU-fallback) persistent state buffer for RWKV-7 recurrent steps.
///
/// In CUDA mode, `state` remains permanently on the device across multi-step rollouts,
/// while scratch buffers (`w, a, b, v, k, r, out_y`) are preallocated once on creation,
/// ensuring zero per-step memory allocations and zero state H2D/D2H transfers.
pub struct ResidentRwkv7State {
    engine: SwarmGpuEngine,
    batch: usize,
    heads: usize,
    head_dim: usize,
    storage: Rwkv7Storage,
}

impl ResidentRwkv7State {
    /// Creates a new zero-initialized resident RWKV-7 state.
    pub fn new(
        engine: &SwarmGpuEngine,
        batch: usize,
        heads: usize,
        head_dim: usize,
    ) -> Result<Self, CudaError> {
        let state_len = batch * heads * head_dim * head_dim;
        let zero_init = vec![0.0f32; state_len];
        Self::from_slice(engine, &zero_init, batch, heads, head_dim)
    }

    /// Creates a new resident RWKV-7 state initialized from an existing host slice.
    pub fn from_slice(
        engine: &SwarmGpuEngine,
        initial_state: &[f32],
        batch: usize,
        heads: usize,
        head_dim: usize,
    ) -> Result<Self, CudaError> {
        let state_len = batch * heads * head_dim * head_dim;
        let vec_len = batch * heads * head_dim;

        if initial_state.len() != state_len {
            return Err(CudaError::BufferMismatch {
                expected: state_len,
                actual: initial_state.len(),
            });
        }

        let storage = if let Some(ctx) = engine.cuda_context() {
            let d_state = CudaBuf::from_slice(ctx, initial_state)?;
            let d_w = CudaBuf::alloc(ctx, vec_len)?;
            let d_a = CudaBuf::alloc(ctx, vec_len)?;
            let d_b = CudaBuf::alloc(ctx, vec_len)?;
            let d_v = CudaBuf::alloc(ctx, vec_len)?;
            let d_k = CudaBuf::alloc(ctx, vec_len)?;
            let d_r = CudaBuf::alloc(ctx, vec_len)?;
            let d_out = CudaBuf::alloc(ctx, vec_len)?;

            Rwkv7Storage::Cuda {
                ctx: Arc::clone(ctx),
                d_state,
                d_w,
                d_a,
                d_b,
                d_v,
                d_k,
                d_r,
                d_out,
            }
        } else {
            Rwkv7Storage::Cpu {
                state: initial_state.to_vec(),
            }
        };

        Ok(Self {
            engine: engine.clone(),
            batch,
            heads,
            head_dim,
            storage,
        })
    }

    pub fn batch(&self) -> usize {
        self.batch
    }

    pub fn heads(&self) -> usize {
        self.heads
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    pub fn state_len(&self) -> usize {
        self.batch * self.heads * self.head_dim * self.head_dim
    }

    pub fn vec_len(&self) -> usize {
        self.batch * self.heads * self.head_dim
    }

    pub fn is_cuda(&self) -> bool {
        matches!(self.storage, Rwkv7Storage::Cuda { .. })
    }

    pub fn engine(&self) -> &SwarmGpuEngine {
        &self.engine
    }

    /// Downloads the current persistent state into `dest`.
    pub fn download_state(&self, dest: &mut [f32]) -> Result<(), CudaError> {
        let expected = self.state_len();
        if dest.len() != expected {
            return Err(CudaError::BufferMismatch {
                expected,
                actual: dest.len(),
            });
        }
        match &self.storage {
            Rwkv7Storage::Cuda { d_state, .. } => d_state.copy_to_host(dest),
            Rwkv7Storage::Cpu { state } => {
                dest.copy_from_slice(state);
                Ok(())
            }
        }
    }

    /// Downloads the current persistent state into a newly allocated `Vec<f32>`.
    pub fn download_state_vec(&self) -> Result<Vec<f32>, CudaError> {
        let mut out = vec![0.0f32; self.state_len()];
        self.download_state(&mut out)?;
        Ok(out)
    }

    /// Overwrites the current persistent state from a host slice.
    pub fn upload_state(&mut self, src: &[f32]) -> Result<(), CudaError> {
        let expected = self.state_len();
        if src.len() != expected {
            return Err(CudaError::BufferMismatch {
                expected,
                actual: src.len(),
            });
        }
        match &mut self.storage {
            Rwkv7Storage::Cuda { d_state, .. } => d_state.copy_from_host(src),
            Rwkv7Storage::Cpu { state } => {
                state.copy_from_slice(src);
                Ok(())
            }
        }
    }

    /// Executes one recurrent step using resident GPU/CPU state and preallocated scratch buffers.
    ///
    /// Performs zero per-step memory allocations and zero state transfers between host and device.
    #[allow(clippy::too_many_arguments)]
    pub fn step_resident(
        &mut self,
        w: &[f32],
        a: &[f32],
        b: &[f32],
        v: &[f32],
        k: &[f32],
        r: &[f32],
        out_y: &mut [f32],
    ) -> Result<(), CudaError> {
        let vec_len = self.vec_len();
        if w.len() != vec_len
            || a.len() != vec_len
            || b.len() != vec_len
            || v.len() != vec_len
            || k.len() != vec_len
            || r.len() != vec_len
            || out_y.len() != vec_len
        {
            return Err(CudaError::BufferMismatch {
                expected: vec_len,
                actual: w.len(),
            });
        }

        match &mut self.storage {
            Rwkv7Storage::Cuda {
                ctx,
                d_state,
                d_w,
                d_a,
                d_b,
                d_v,
                d_k,
                d_r,
                d_out,
            } => {
                d_w.copy_from_host(w)?;
                d_a.copy_from_host(a)?;
                d_b.copy_from_host(b)?;
                d_v.copy_from_host(v)?;
                d_k.copy_from_host(k)?;
                d_r.copy_from_host(r)?;

                let total_rows = (self.batch * self.heads * self.head_dim) as u32;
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
                let mut b_val = self.batch as i32;
                let mut h_val = self.heads as i32;
                let mut d_val = self.head_dim as i32;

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

                d_out.copy_to_host(out_y)?;
                Ok(())
            }
            Rwkv7Storage::Cpu { state } => rwkv7_wkv_step_cpu(
                state,
                w,
                a,
                b,
                v,
                k,
                r,
                out_y,
                self.batch,
                self.heads,
                self.head_dim,
            )
            .map_err(|e| CudaError::Unavailable(e.to_string())),
        }
    }

    /// Executes one recurrent step entirely on the GPU device without any host copies.
    #[allow(clippy::too_many_arguments)]
    pub fn step_resident_device(
        &mut self,
        d_w: &CudaBuf<f32>,
        d_a: &CudaBuf<f32>,
        d_b: &CudaBuf<f32>,
        d_v: &CudaBuf<f32>,
        d_k: &CudaBuf<f32>,
        d_r: &CudaBuf<f32>,
        d_out: &mut CudaBuf<f32>,
    ) -> Result<(), CudaError> {
        let vec_len = self.vec_len();
        if d_w.len() < vec_len
            || d_a.len() < vec_len
            || d_b.len() < vec_len
            || d_v.len() < vec_len
            || d_k.len() < vec_len
            || d_r.len() < vec_len
            || d_out.len() < vec_len
        {
            return Err(CudaError::BufferMismatch {
                expected: vec_len,
                actual: d_w.len(),
            });
        }

        match &mut self.storage {
            Rwkv7Storage::Cuda { ctx, d_state, .. } => {
                let total_rows = (self.batch * self.heads * self.head_dim) as u32;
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
                let mut b_val = self.batch as i32;
                let mut h_val = self.heads as i32;
                let mut d_val = self.head_dim as i32;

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
                    ctx.launch_kernel_async(
                        "rwkv7_wkv_step_f32",
                        (grid_size, 1, 1),
                        (block_size, 1, 1),
                        0,
                        &mut args,
                    )?;
                }

                Ok(())
            }
            Rwkv7Storage::Cpu { .. } => Err(CudaError::Unavailable(
                "step_resident_device is only supported in CUDA mode".to_string(),
            )),
        }
    }

    /// Creates an independent isolated clone of this resident state.
    pub fn try_clone(&self) -> Result<Self, CudaError> {
        let host_state = self.download_state_vec()?;
        Self::from_slice(
            &self.engine,
            &host_state,
            self.batch,
            self.heads,
            self.head_dim,
        )
    }
}

impl Clone for ResidentRwkv7State {
    fn clone(&self) -> Self {
        self.try_clone()
            .expect("cloning resident RWKV-7 state buffer")
    }
}

/// Internal storage for resident Gated DeltaNet state and reusable scratch buffers.
enum GdnStorage {
    Cuda {
        ctx: Arc<CudaContext>,
        d_state: CudaBuf<f32>,
        d_k: CudaBuf<f32>,
        d_v: CudaBuf<f32>,
        d_alpha: CudaBuf<f32>,
        d_beta: CudaBuf<f32>,
        d_q: CudaBuf<f32>,
        d_out: CudaBuf<f32>,
    },
    Cpu {
        state: Vec<f32>,
    },
}

/// GPU-resident (or CPU-fallback) persistent state buffer for Gated DeltaNet steps.
///
/// In CUDA mode, `state` remains permanently on the device across rollouts,
/// while scratch buffers are preallocated once, ensuring zero per-step allocations.
pub struct ResidentGdnState {
    engine: SwarmGpuEngine,
    batch: usize,
    d_v: usize,
    d_k: usize,
    storage: GdnStorage,
}

impl ResidentGdnState {
    /// Creates a new zero-initialized resident Gated DeltaNet state.
    pub fn new(
        engine: &SwarmGpuEngine,
        batch: usize,
        d_v: usize,
        d_k: usize,
    ) -> Result<Self, CudaError> {
        let state_len = batch * d_v * d_k;
        let zero_init = vec![0.0f32; state_len];
        Self::from_slice(engine, &zero_init, batch, d_v, d_k)
    }

    /// Creates a new resident Gated DeltaNet state initialized from an existing host slice.
    pub fn from_slice(
        engine: &SwarmGpuEngine,
        initial_state: &[f32],
        batch: usize,
        d_v: usize,
        d_k: usize,
    ) -> Result<Self, CudaError> {
        let state_len = batch * d_v * d_k;
        if initial_state.len() != state_len {
            return Err(CudaError::BufferMismatch {
                expected: state_len,
                actual: initial_state.len(),
            });
        }

        let storage = if let Some(ctx) = engine.cuda_context() {
            let d_state = CudaBuf::from_slice(ctx, initial_state)?;
            let d_k_buf = CudaBuf::alloc(ctx, batch * d_k)?;
            let d_v_buf = CudaBuf::alloc(ctx, batch * d_v)?;
            let d_alpha = CudaBuf::alloc(ctx, batch)?;
            let d_beta = CudaBuf::alloc(ctx, batch)?;
            let d_q = CudaBuf::alloc(ctx, batch * d_k)?;
            let d_out = CudaBuf::alloc(ctx, batch * d_v)?;

            GdnStorage::Cuda {
                ctx: Arc::clone(ctx),
                d_state,
                d_k: d_k_buf,
                d_v: d_v_buf,
                d_alpha,
                d_beta,
                d_q,
                d_out,
            }
        } else {
            GdnStorage::Cpu {
                state: initial_state.to_vec(),
            }
        };

        Ok(Self {
            engine: engine.clone(),
            batch,
            d_v,
            d_k,
            storage,
        })
    }

    pub fn batch(&self) -> usize {
        self.batch
    }

    pub fn d_v(&self) -> usize {
        self.d_v
    }

    pub fn d_k(&self) -> usize {
        self.d_k
    }

    pub fn state_len(&self) -> usize {
        self.batch * self.d_v * self.d_k
    }

    pub fn is_cuda(&self) -> bool {
        matches!(self.storage, GdnStorage::Cuda { .. })
    }

    pub fn engine(&self) -> &SwarmGpuEngine {
        &self.engine
    }

    /// Downloads the current persistent state into `dest`.
    pub fn download_state(&self, dest: &mut [f32]) -> Result<(), CudaError> {
        let expected = self.state_len();
        if dest.len() != expected {
            return Err(CudaError::BufferMismatch {
                expected,
                actual: dest.len(),
            });
        }
        match &self.storage {
            GdnStorage::Cuda { d_state, .. } => d_state.copy_to_host(dest),
            GdnStorage::Cpu { state } => {
                dest.copy_from_slice(state);
                Ok(())
            }
        }
    }

    /// Downloads the current persistent state into a newly allocated `Vec<f32>`.
    pub fn download_state_vec(&self) -> Result<Vec<f32>, CudaError> {
        let mut out = vec![0.0f32; self.state_len()];
        self.download_state(&mut out)?;
        Ok(out)
    }

    /// Overwrites the current persistent state from a host slice.
    pub fn upload_state(&mut self, src: &[f32]) -> Result<(), CudaError> {
        let expected = self.state_len();
        if src.len() != expected {
            return Err(CudaError::BufferMismatch {
                expected,
                actual: src.len(),
            });
        }
        match &mut self.storage {
            GdnStorage::Cuda { d_state, .. } => d_state.copy_from_host(src),
            GdnStorage::Cpu { state } => {
                state.copy_from_slice(src);
                Ok(())
            }
        }
    }

    /// Executes one Gated DeltaNet step using resident GPU/CPU state and preallocated scratch buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn step_resident(
        &mut self,
        k: &[f32],
        v: &[f32],
        alpha: &[f32],
        beta: &[f32],
        q: &[f32],
        out_y: &mut [f32],
    ) -> Result<(), CudaError> {
        let expected_k = self.batch * self.d_k;
        let expected_v = self.batch * self.d_v;
        if k.len() != expected_k || q.len() != expected_k {
            return Err(CudaError::BufferMismatch {
                expected: expected_k,
                actual: k.len(),
            });
        }
        if v.len() != expected_v || out_y.len() != expected_v {
            return Err(CudaError::BufferMismatch {
                expected: expected_v,
                actual: v.len(),
            });
        }
        if alpha.len() != self.batch || beta.len() != self.batch {
            return Err(CudaError::BufferMismatch {
                expected: self.batch,
                actual: alpha.len(),
            });
        }

        match &mut self.storage {
            GdnStorage::Cuda {
                ctx,
                d_state,
                d_k,
                d_v,
                d_alpha,
                d_beta,
                d_q,
                d_out,
            } => {
                d_k.copy_from_host(k)?;
                d_v.copy_from_host(v)?;
                d_alpha.copy_from_host(alpha)?;
                d_beta.copy_from_host(beta)?;
                d_q.copy_from_host(q)?;

                let total_rows = (self.batch * self.d_v) as u32;
                let block_size = 256u32;
                let grid_size = total_rows.div_ceil(block_size);

                let mut state_ptr = d_state.as_dptr();
                let mut k_ptr = d_k.as_dptr();
                let mut v_ptr = d_v.as_dptr();
                let mut alpha_ptr = d_alpha.as_dptr();
                let mut beta_ptr = d_beta.as_dptr();
                let mut q_ptr = d_q.as_dptr();
                let mut out_ptr = d_out.as_dptr();
                let mut b_val = self.batch as i32;
                let mut dv_val = self.d_v as i32;
                let mut dk_val = self.d_k as i32;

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

                d_out.copy_to_host(out_y)?;
                Ok(())
            }
            GdnStorage::Cpu { state } => gdn_state_step_cpu(
                state, k, v, alpha, beta, q, out_y, self.batch, self.d_v, self.d_k,
            )
            .map_err(|e| CudaError::Unavailable(e.to_string())),
        }
    }

    /// Creates an independent isolated clone of this resident state.
    pub fn try_clone(&self) -> Result<Self, CudaError> {
        let host_state = self.download_state_vec()?;
        Self::from_slice(&self.engine, &host_state, self.batch, self.d_v, self.d_k)
    }
}

impl Clone for ResidentGdnState {
    fn clone(&self) -> Self {
        self.try_clone().expect("cloning resident GDN state buffer")
    }
}

/// Internal storage for resident projection weights and biases.
enum ProjectionStorage {
    Cuda {
        ctx: Arc<CudaContext>,
        d_weight: CudaBuf<f32>,
        d_bias: Option<CudaBuf<f32>>,
        d_x: Option<CudaBuf<f32>>,
        d_out: Option<CudaBuf<f32>>,
    },
    Cpu {
        weight: Vec<f32>,
        bias: Option<Vec<f32>>,
    },
}

/// GPU-resident (or CPU-fallback) projection layer holding persistent weight and bias buffers.
///
/// In CUDA mode, weights and biases remain permanently on the GPU, so `forward_resident`
/// performs zero per-step weight H2D transfers.
pub struct ResidentProjectionLayer {
    engine: SwarmGpuEngine,
    in_features: usize,
    out_features: usize,
    storage: ProjectionStorage,
}

impl ResidentProjectionLayer {
    /// Creates a new resident projection layer with persistent weights and optional bias.
    pub fn new(
        engine: &SwarmGpuEngine,
        weight: &[f32],
        bias: Option<&[f32]>,
        in_features: usize,
        out_features: usize,
    ) -> Result<Self, CudaError> {
        let expected_weight = out_features * in_features;
        if weight.len() != expected_weight {
            return Err(CudaError::BufferMismatch {
                expected: expected_weight,
                actual: weight.len(),
            });
        }
        if let Some(b) = bias
            && b.len() != out_features
        {
            return Err(CudaError::BufferMismatch {
                expected: out_features,
                actual: b.len(),
            });
        }

        let storage = if let Some(ctx) = engine.cuda_context() {
            let d_weight = CudaBuf::from_slice(ctx, weight)?;
            let d_bias = bias.map(|b| CudaBuf::from_slice(ctx, b)).transpose()?;
            ProjectionStorage::Cuda {
                ctx: Arc::clone(ctx),
                d_weight,
                d_bias,
                d_x: None,
                d_out: None,
            }
        } else {
            ProjectionStorage::Cpu {
                weight: weight.to_vec(),
                bias: bias.map(|b| b.to_vec()),
            }
        };

        Ok(Self {
            engine: engine.clone(),
            in_features,
            out_features,
            storage,
        })
    }

    pub fn in_features(&self) -> usize {
        self.in_features
    }

    pub fn out_features(&self) -> usize {
        self.out_features
    }

    pub fn is_cuda(&self) -> bool {
        matches!(self.storage, ProjectionStorage::Cuda { .. })
    }

    pub fn engine(&self) -> &SwarmGpuEngine {
        &self.engine
    }

    /// Evaluates linear projection + GELU with zero per-step weight H2D copies.
    pub fn forward_resident(&mut self, x: &[f32], out: &mut [f32]) -> Result<(), CudaError> {
        if !x.len().is_multiple_of(self.in_features) {
            return Err(CudaError::BufferMismatch {
                expected: self.in_features,
                actual: x.len(),
            });
        }
        let batch = x.len() / self.in_features;
        let expected_out = batch * self.out_features;
        if out.len() != expected_out {
            return Err(CudaError::BufferMismatch {
                expected: expected_out,
                actual: out.len(),
            });
        }

        match &mut self.storage {
            ProjectionStorage::Cuda {
                ctx,
                d_weight,
                d_bias,
                d_x,
                d_out,
            } => {
                // Reuse existing device scratch buffers or allocate if batch changed
                let need_x = d_x.as_ref().is_none_or(|b| b.len() != x.len());
                if need_x {
                    *d_x = Some(CudaBuf::alloc(ctx, x.len())?);
                }
                let buf_x = d_x.as_ref().unwrap();
                buf_x.copy_from_host(x)?;

                let need_out = d_out.as_ref().is_none_or(|b| b.len() != out.len());
                if need_out {
                    *d_out = Some(CudaBuf::alloc(ctx, out.len())?);
                }
                let buf_out = d_out.as_ref().unwrap();

                let total = (batch * self.out_features) as u32;
                let block_size = 256u32;
                let grid_size = total.div_ceil(8).max(1);

                let mut x_ptr = buf_x.as_dptr();
                let mut w_ptr = d_weight.as_dptr();
                let mut b_ptr = d_bias.as_ref().map(|b| b.as_dptr()).unwrap_or(0);
                let mut out_ptr = buf_out.as_dptr();
                let mut b_val = batch as i32;
                let mut in_val = self.in_features as i32;
                let mut out_val = self.out_features as i32;

                let mut args: [*mut c_void; 7] = [
                    &mut x_ptr as *mut _ as *mut c_void,
                    &mut w_ptr as *mut _ as *mut c_void,
                    if d_bias.is_some() {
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

                buf_out.copy_to_host(out)?;
                Ok(())
            }
            ProjectionStorage::Cpu { weight, bias } => projection_linear_gelu_cpu(
                x,
                weight,
                bias.as_deref(),
                out,
                batch,
                self.in_features,
                self.out_features,
            )
            .map_err(|e| CudaError::Unavailable(e.to_string())),
        }
    }

    /// Creates an independent isolated clone of this resident projection layer.
    pub fn try_clone(&self) -> Result<Self, CudaError> {
        match &self.storage {
            ProjectionStorage::Cuda {
                d_weight, d_bias, ..
            } => {
                let weight = d_weight.to_vec()?;
                let bias = d_bias.as_ref().map(|b| b.to_vec()).transpose()?;
                Self::new(
                    &self.engine,
                    &weight,
                    bias.as_deref(),
                    self.in_features,
                    self.out_features,
                )
            }
            ProjectionStorage::Cpu { weight, bias } => Self::new(
                &self.engine,
                weight,
                bias.as_deref(),
                self.in_features,
                self.out_features,
            ),
        }
    }
}

impl Clone for ResidentProjectionLayer {
    fn clone(&self) -> Self {
        self.try_clone().expect("cloning resident projection layer")
    }
}

// ============================================================================
// Resident Multi-Layer Projection.head
// ============================================================================

struct CudaProjectionHeadBuffers {
    ctx: Arc<CudaContext>,
    d_x: CudaBuf<f32>,
    d_h1: CudaBuf<f32>,
    d_h2: CudaBuf<f32>,
    d_y: CudaBuf<f32>,
    d_out: CudaBuf<f32>,
    d_inp_weight: CudaBuf<f32>,
    d_inp_bias: Option<CudaBuf<f32>>,
    d_hidden_weights: Vec<CudaBuf<f32>>,
    d_hidden_biases: Vec<Option<CudaBuf<f32>>>,
    d_norm_weights: Vec<Option<CudaBuf<f32>>>,
    d_norm_biases: Vec<Option<CudaBuf<f32>>>,
    d_out_weight: CudaBuf<f32>,
    d_out_bias: Option<CudaBuf<f32>>,
}

enum ResidentProjectionHeadStorage {
    Cuda(Box<CudaProjectionHeadBuffers>),
    Cpu,
}

/// GPU-resident (or CPU-fallback) multi-layer `Projection.head` inference model.
pub struct ResidentProjectionHead {
    engine: SwarmGpuEngine,
    head: ProjectionHead,
    batch: usize,
    storage: ResidentProjectionHeadStorage,
}

impl ResidentProjectionHead {
    pub fn new(
        engine: &SwarmGpuEngine,
        head: &ProjectionHead,
        batch: usize,
    ) -> Result<Self, CudaError> {
        let storage = if let Some(ctx) = engine.cuda_context() {
            let in_dim = head.inp.in_dim;
            let width = head.inp.out_dim;
            let out_dim = head.out.out_dim;

            let d_x = CudaBuf::alloc(ctx, batch * in_dim)?;
            let d_h1 = CudaBuf::alloc(ctx, batch * width)?;
            let d_h2 = CudaBuf::alloc(ctx, batch * width)?;
            let d_y = CudaBuf::alloc(ctx, batch * out_dim)?;
            let d_out = CudaBuf::alloc(ctx, batch * out_dim)?;

            let d_inp_weight = CudaBuf::from_slice(ctx, &head.inp.weight)?;
            let d_inp_bias = head
                .inp
                .bias
                .as_ref()
                .map(|b| CudaBuf::from_slice(ctx, b))
                .transpose()?;

            let mut d_hidden_weights = Vec::with_capacity(head.hidden.len());
            let mut d_hidden_biases = Vec::with_capacity(head.hidden.len());
            let mut d_norm_weights = Vec::with_capacity(head.hidden.len());
            let mut d_norm_biases = Vec::with_capacity(head.hidden.len());

            for (i, layer) in head.hidden.iter().enumerate() {
                d_hidden_weights.push(CudaBuf::from_slice(ctx, &layer.weight)?);
                d_hidden_biases.push(
                    layer
                        .bias
                        .as_ref()
                        .map(|b| CudaBuf::from_slice(ctx, b))
                        .transpose()?,
                );
                if let Some(Some(norm)) = head.norms.get(i) {
                    d_norm_weights.push(Some(CudaBuf::from_slice(ctx, &norm.weight)?));
                    d_norm_biases.push(Some(CudaBuf::from_slice(ctx, &norm.bias)?));
                } else {
                    d_norm_weights.push(None);
                    d_norm_biases.push(None);
                }
            }

            let d_out_weight = CudaBuf::from_slice(ctx, &head.out.weight)?;
            let d_out_bias = head
                .out
                .bias
                .as_ref()
                .map(|b| CudaBuf::from_slice(ctx, b))
                .transpose()?;

            ResidentProjectionHeadStorage::Cuda(Box::new(CudaProjectionHeadBuffers {
                ctx: Arc::clone(ctx),
                d_x,
                d_h1,
                d_h2,
                d_y,
                d_out,
                d_inp_weight,
                d_inp_bias,
                d_hidden_weights,
                d_hidden_biases,
                d_norm_weights,
                d_norm_biases,
                d_out_weight,
                d_out_bias,
            }))
        } else {
            ResidentProjectionHeadStorage::Cpu
        };

        Ok(Self {
            engine: engine.clone(),
            head: head.clone(),
            batch,
            storage,
        })
    }

    pub fn forward(&mut self, x: &[f32], out: &mut [f32]) -> Result<(), CudaError> {
        self.forward_with_scale(x, out, self.head.logit_scale)
    }

    /// Executes the multi-layer `Projection.head` forward pass returning unit-norm `z0`
    /// (`F.normalize(head(x), dim=-1)` with scale `1.0`, matching `Projection.project`).
    pub fn forward_unit(&mut self, x: &[f32], out: &mut [f32]) -> Result<(), CudaError> {
        self.forward_with_scale(x, out, 1.0_f32)
    }

    fn forward_with_scale(
        &mut self,
        x: &[f32],
        out: &mut [f32],
        output_scale: f32,
    ) -> Result<(), CudaError> {
        let expected_x = self.batch * self.head.inp.in_dim;
        let expected_out = self.batch * self.head.out.out_dim;
        if x.len() != expected_x || out.len() != expected_out {
            return Err(CudaError::BufferMismatch {
                expected: expected_x,
                actual: x.len(),
            });
        }

        match &mut self.storage {
            ResidentProjectionHeadStorage::Cuda(buf) => {
                let CudaProjectionHeadBuffers {
                    ctx,
                    d_x,
                    d_h1,
                    d_h2,
                    d_y,
                    d_out,
                    d_inp_weight,
                    d_inp_bias,
                    d_hidden_weights,
                    d_hidden_biases,
                    d_norm_weights,
                    d_norm_biases,
                    d_out_weight,
                    d_out_bias,
                } = buf.as_mut();
                d_x.copy_from_host(x)?;

                let block_size = 256u32;
                let batch = self.batch;
                let width = self.head.inp.out_dim;
                let in_dim = self.head.inp.in_dim;

                // 1. inp: linear + gelu -> d_h1
                {
                    let total = (batch * width) as u32;
                    let grid = total.div_ceil(8).max(1);
                    let mut x_ptr = d_x.as_dptr();
                    let mut w_ptr = d_inp_weight.as_dptr();
                    let mut b_ptr = d_inp_bias.as_ref().map(|b| b.as_dptr()).unwrap_or(0);
                    let mut out_ptr = d_h1.as_dptr();
                    let mut b_val = batch as i32;
                    let mut in_val = in_dim as i32;
                    let mut out_val = width as i32;

                    let mut args: [*mut c_void; 7] = [
                        &mut x_ptr as *mut _ as *mut c_void,
                        &mut w_ptr as *mut _ as *mut c_void,
                        if d_inp_bias.is_some() {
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
                        ctx.launch_kernel_async(
                            "projection_linear_gelu_f32",
                            (grid, 1, 1),
                            (block_size, 1, 1),
                            0,
                            &mut args,
                        )?;
                    }
                }

                // 2. hidden layers
                let mut current_is_h1 = true;
                for (i, layer) in self.head.hidden.iter().enumerate() {
                    let (src_ptr, dst_ptr) = if current_is_h1 {
                        (d_h1.as_dptr(), d_h2.as_dptr())
                    } else {
                        (d_h2.as_dptr(), d_h1.as_dptr())
                    };

                    // Linear without activation -> dst
                    let total = (batch * layer.out_dim) as u32;
                    let grid = total.div_ceil(8).max(1);
                    let mut in_p = src_ptr;
                    let mut w_ptr = d_hidden_weights[i].as_dptr();
                    let mut b_ptr = d_hidden_biases[i]
                        .as_ref()
                        .map(|b| b.as_dptr())
                        .unwrap_or(0);
                    let mut out_p = dst_ptr;
                    let mut b_val = batch as i32;
                    let mut in_val = layer.in_dim as i32;
                    let mut out_val = layer.out_dim as i32;

                    let mut args: [*mut c_void; 7] = [
                        &mut in_p as *mut _ as *mut c_void,
                        &mut w_ptr as *mut _ as *mut c_void,
                        if d_hidden_biases[i].is_some() {
                            &mut b_ptr as *mut _ as *mut c_void
                        } else {
                            std::ptr::null_mut()
                        },
                        &mut out_p as *mut _ as *mut c_void,
                        &mut b_val as *mut _ as *mut c_void,
                        &mut in_val as *mut _ as *mut c_void,
                        &mut out_val as *mut _ as *mut c_void,
                    ];

                    unsafe {
                        ctx.launch_kernel_async(
                            "projection_linear_f32",
                            (grid, 1, 1),
                            (block_size, 1, 1),
                            0,
                            &mut args,
                        )?;
                    }

                    // Layernorm if present (1 block per row)
                    if let Some(Some(norm)) = self.head.norms.get(i) {
                        let grid_bn = (batch as u32).max(1);
                        let mut x_p = dst_ptr;
                        let mut nw_ptr =
                            d_norm_weights[i].as_ref().map(|b| b.as_dptr()).unwrap_or(0);
                        let mut nb_ptr =
                            d_norm_biases[i].as_ref().map(|b| b.as_dptr()).unwrap_or(0);
                        let mut out_ln_ptr = dst_ptr;
                        let mut b_ln_val = batch as i32;
                        let mut dim_val = layer.out_dim as i32;
                        let mut eps_val = norm.eps;

                        let mut ln_args: [*mut c_void; 7] = [
                            &mut x_p as *mut _ as *mut c_void,
                            &mut nw_ptr as *mut _ as *mut c_void,
                            &mut nb_ptr as *mut _ as *mut c_void,
                            &mut out_ln_ptr as *mut _ as *mut c_void,
                            &mut b_ln_val as *mut _ as *mut c_void,
                            &mut dim_val as *mut _ as *mut c_void,
                            &mut eps_val as *mut _ as *mut c_void,
                        ];

                        unsafe {
                            ctx.launch_kernel_async(
                                "layernorm_1d_f32",
                                (grid_bn, 1, 1),
                                (block_size, 1, 1),
                                0,
                                &mut ln_args,
                            )?;
                        }
                    }

                    // In-place GELU
                    {
                        let total_elem = (batch * layer.out_dim) as u32;
                        let grid_gelu = total_elem.div_ceil(block_size);
                        let mut ptr = dst_ptr;
                        let mut total_val = total_elem as i32;
                        let mut gelu_args: [*mut c_void; 2] = [
                            &mut ptr as *mut _ as *mut c_void,
                            &mut total_val as *mut _ as *mut c_void,
                        ];
                        unsafe {
                            ctx.launch_kernel_async(
                                "gelu_inplace_f32",
                                (grid_gelu, 1, 1),
                                (block_size, 1, 1),
                                0,
                                &mut gelu_args,
                            )?;
                        }
                    }

                    current_is_h1 = !current_is_h1;
                }

                // 3. out: linear without activation -> d_y
                let final_src_ptr = if current_is_h1 {
                    d_h1.as_dptr()
                } else {
                    d_h2.as_dptr()
                };
                {
                    let out_dim = self.head.out.out_dim;
                    let total = (batch * out_dim) as u32;
                    let grid = total.div_ceil(8).max(1);
                    let mut in_p = final_src_ptr;
                    let mut w_ptr = d_out_weight.as_dptr();
                    let mut b_ptr = d_out_bias.as_ref().map(|b| b.as_dptr()).unwrap_or(0);
                    let mut out_p = d_y.as_dptr();
                    let mut b_val = batch as i32;
                    let mut in_val = self.head.out.in_dim as i32;
                    let mut out_val = out_dim as i32;

                    let mut args: [*mut c_void; 7] = [
                        &mut in_p as *mut _ as *mut c_void,
                        &mut w_ptr as *mut _ as *mut c_void,
                        if d_out_bias.is_some() {
                            &mut b_ptr as *mut _ as *mut c_void
                        } else {
                            std::ptr::null_mut()
                        },
                        &mut out_p as *mut _ as *mut c_void,
                        &mut b_val as *mut _ as *mut c_void,
                        &mut in_val as *mut _ as *mut c_void,
                        &mut out_val as *mut _ as *mut c_void,
                    ];

                    unsafe {
                        ctx.launch_kernel_async(
                            "projection_linear_f32",
                            (grid, 1, 1),
                            (block_size, 1, 1),
                            0,
                            &mut args,
                        )?;
                    }
                }

                // 4. L2 normalize and scale -> d_out (1 block per row)
                {
                    let out_dim = self.head.out.out_dim;
                    let grid = (batch as u32).max(1);
                    let mut x_p = d_y.as_dptr();
                    let mut out_p = d_out.as_dptr();
                    let mut b_val = batch as i32;
                    let mut dim_val = out_dim as i32;
                    let mut scale_val = output_scale;

                    let mut args: [*mut c_void; 5] = [
                        &mut x_p as *mut _ as *mut c_void,
                        &mut out_p as *mut _ as *mut c_void,
                        &mut b_val as *mut _ as *mut c_void,
                        &mut dim_val as *mut _ as *mut c_void,
                        &mut scale_val as *mut _ as *mut c_void,
                    ];

                    unsafe {
                        ctx.launch_kernel_async(
                            "l2_normalize_scale_f32",
                            (grid, 1, 1),
                            (block_size, 1, 1),
                            0,
                            &mut args,
                        )?;
                    }
                }

                d_out.copy_to_host(out)?;
                Ok(())
            }
            ResidentProjectionHeadStorage::Cpu => self
                .head
                .forward_cpu_with_scale(x, out, self.batch, output_scale)
                .map_err(CudaError::Unavailable),
        }
    }

    pub fn is_cuda(&self) -> bool {
        matches!(self.storage, ResidentProjectionHeadStorage::Cuda { .. })
    }

    pub fn engine(&self) -> &SwarmGpuEngine {
        &self.engine
    }

    pub fn head(&self) -> &ProjectionHead {
        &self.head
    }
}
