//! Full-depth GPU-resident BF16/FP32 inference engines for real HuggingFace weights:
//! - [`ResidentRwkv7G1jModel`]: Exact 24-layer FLA `RWKV7-G1j-1.5B-20260831` architecture
//!   (token shift, pre_norm, attn_norm, ffn_norm, w/a/v/g_lora, v_first, k_k, k_a, r_k,
//!   register-resident sequence WKV kernel, g_norm, squared-ReLU FFN, final norm,
//!   optional LoRA folding, and `feat_v1:last+meansuffix:final_norm` 4096-d feature pooling).
//! - [`ResidentQwen3Encoder`]: Exact 36-layer HuggingFace `Qwen3-8B` architecture
//!   (BPE tokenizer, embed_tokens, RMSNorm, Q/K per-head RMSNorm, NeoX half-split RoPE,
//!   GPU causal GQA attention, SwiGLU MLP, final RMSNorm, and `last-token/final-norm/l2` pooling).
//!
//! All 2D linear weights are stored on GPU in BF16 (`CudaBuf<u16>`) and expanded on-device
//! into a single reusable FP32 scratch buffer before cuBLAS `sgemm_nt_row_major`, keeping total
//! memory well below 48 GB even when both models are loaded simultaneously (`~2.8 GB` RWKV-7 +
//! `~15.2 GB` Qwen3-8B).

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::os::raw::c_void;
use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::SwarmGpuEngine;
use crate::cpu_ref::{layernorm_1d_cpu, qwen3_rmsnorm_cpu, qwen3_swiglu_cpu};
use crate::cublas::CublasHandle;
use crate::driver::{CudaBuf, CudaContext, CudaError};
use crate::qwen3_tokenizer::Qwen3Tokenizer;

// ============================================================================
// Seek-Based BF16 / F32 SafeTensors Reader (Single-File or Sharded)
// ============================================================================

struct ShardedSafeTensors {
    dir: std::path::PathBuf,
    weight_map: HashMap<String, String>,
    open_files: HashMap<String, (File, u64, serde_json::Map<String, serde_json::Value>)>,
}

impl ShardedSafeTensors {
    fn open_dir<P: AsRef<Path>>(dir: P) -> Result<Self, String> {
        let dir = dir.as_ref().to_path_buf();
        let index_path = dir.join("model.safetensors.index.json");
        let weight_map = if index_path.is_file() {
            let s = std::fs::read_to_string(&index_path)
                .map_err(|e| format!("failed to read {}: {e}", index_path.display()))?;
            let v: serde_json::Value = serde_json::from_str(&s)
                .map_err(|e| format!("failed to parse {}: {e}", index_path.display()))?;
            v["weight_map"]
                .as_object()
                .ok_or_else(|| "model.safetensors.index.json missing weight_map".to_string())?
                .iter()
                .filter_map(|(k, val)| val.as_str().map(|f| (k.clone(), f.to_string())))
                .collect()
        } else {
            HashMap::new()
        };
        Ok(Self {
            dir,
            weight_map,
            open_files: HashMap::new(),
        })
    }

    fn open_shard(&mut self, shard_name: &str) -> Result<(), String> {
        if self.open_files.contains_key(shard_name) {
            return Ok(());
        }
        let path = self.dir.join(shard_name);
        let mut file =
            File::open(&path).map_err(|e| format!("failed to open {}: {e}", path.display()))?;
        let mut len_buf = [0u8; 8];
        file.read_exact(&mut len_buf)
            .map_err(|e| format!("failed reading header len of {}: {e}", path.display()))?;
        let header_len = u64::from_le_bytes(len_buf) as usize;
        let mut hbytes = vec![0u8; header_len];
        file.read_exact(&mut hbytes)
            .map_err(|e| format!("failed reading header JSON of {}: {e}", path.display()))?;
        let hval: serde_json::Value = serde_json::from_slice(&hbytes)
            .map_err(|e| format!("invalid header JSON in {}: {e}", path.display()))?;
        let header = hval
            .as_object()
            .cloned()
            .ok_or_else(|| format!("safetensors header root not an object: {}", path.display()))?;
        self.open_files.insert(
            shard_name.to_string(),
            (file, (8 + header_len) as u64, header),
        );
        Ok(())
    }

    fn read_raw(&mut self, name: &str) -> Result<(String, Vec<usize>, Vec<u8>), String> {
        let shard = self
            .weight_map
            .get(name)
            .cloned()
            .unwrap_or_else(|| "model.safetensors".to_string());
        self.open_shard(&shard)?;
        let (file, data_base, header) = self.open_files.get_mut(&shard).expect("shard opened");
        let meta = header
            .get(name)
            .ok_or_else(|| format!("missing tensor '{name}' in {shard}"))?;
        let dtype = meta["dtype"]
            .as_str()
            .ok_or_else(|| format!("tensor '{name}' missing dtype"))?
            .to_string();
        let shape: Vec<usize> = meta["shape"]
            .as_array()
            .ok_or_else(|| format!("tensor '{name}' missing shape"))?
            .iter()
            .map(|v| v.as_u64().unwrap_or(0) as usize)
            .collect();
        let offsets = meta["data_offsets"]
            .as_array()
            .ok_or_else(|| format!("tensor '{name}' missing data_offsets"))?;
        let start = offsets[0].as_u64().unwrap_or(0);
        let end = offsets[1].as_u64().unwrap_or(0);
        let byte_len = (end - start) as usize;

        file.seek(SeekFrom::Start(*data_base + start))
            .map_err(|e| format!("seek failed for '{name}': {e}"))?;
        let mut buf = vec![0u8; byte_len];
        file.read_exact(&mut buf)
            .map_err(|e| format!("read failed for '{name}': {e}"))?;
        Ok((dtype, shape, buf))
    }

    fn read_bf16_u16(&mut self, name: &str) -> Result<(Vec<usize>, Vec<u16>), String> {
        let (dtype, shape, buf) = self.read_raw(name)?;
        let num_elems: usize = shape.iter().copied().product::<usize>().max(1);
        match dtype.as_str() {
            "BF16" => {
                if buf.len() != num_elems * 2 {
                    return Err(format!("BF16 byte len mismatch for '{name}'"));
                }
                let data = buf
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| u16::from_le_bytes(*c))
                    .collect();
                Ok((shape, data))
            }
            "F32" => {
                if buf.len() != num_elems * 4 {
                    return Err(format!("F32 byte len mismatch for '{name}'"));
                }
                let data = buf
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| (u32::from_le_bytes(*c) >> 16) as u16)
                    .collect();
                Ok((shape, data))
            }
            other => Err(format!("unsupported dtype '{other}' for '{name}'")),
        }
    }

    fn read_f32(&mut self, name: &str) -> Result<(Vec<usize>, Vec<f32>), String> {
        let (dtype, shape, buf) = self.read_raw(name)?;
        let num_elems: usize = shape.iter().copied().product::<usize>().max(1);
        match dtype.as_str() {
            "BF16" => {
                if buf.len() != num_elems * 2 {
                    return Err(format!("BF16 byte len mismatch for '{name}'"));
                }
                let data = buf
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| f32::from_bits((u16::from_le_bytes(*c) as u32) << 16))
                    .collect();
                Ok((shape, data))
            }
            "F32" => {
                if buf.len() != num_elems * 4 {
                    return Err(format!("F32 byte len mismatch for '{name}'"));
                }
                let data = buf
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect();
                Ok((shape, data))
            }
            other => Err(format!("unsupported dtype '{other}' for '{name}'")),
        }
    }
}

#[inline]
pub fn bf16_to_f32_scalar(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
pub fn f32_to_bf16_rne(x: f32) -> u16 {
    let bits = x.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7fff_u32 + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn argmax_slice_f32(logits: &[f32]) -> u32 {
    let mut best_id = 0u32;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &val) in logits.iter().enumerate() {
        if val > best_val {
            best_val = val;
            best_id = idx as u32;
        }
    }
    best_id
}

// ============================================================================
// GPU Kernel Launch Helpers
// ============================================================================

fn launch_bf16_to_f32(
    ctx: &CudaContext,
    src: &CudaBuf<u16>,
    dst: &mut CudaBuf<f32>,
    total: usize,
) -> Result<(), CudaError> {
    let block = 256u32;
    let grid = (total as u32).div_ceil(block);
    let mut s_ptr = src.as_dptr();
    let mut d_ptr = dst.as_dptr();
    let mut n = total as i32;
    let mut args: [*mut c_void; 3] = [
        &mut s_ptr as *mut _ as *mut c_void,
        &mut d_ptr as *mut _ as *mut c_void,
        &mut n as *mut _ as *mut c_void,
    ];
    unsafe { ctx.launch_kernel_async("bf16_to_f32", (grid, 1, 1), (block, 1, 1), 0, &mut args) }
}

/// Computes `C[m, n] = A[m, k] @ W_bf16[n, k]^T`:
/// - For `1 <= m <= 8` and `k % 8 == 0`: uses vectorized `bf16_gemv_nt_f32` (exact FP32 accumulation, 0 weight dequant).
/// - For `m > 8` when `cublasGemmEx` is available: converts `A[m, k]` to BF16 and runs BF16 Tensor Core `cublasGemmEx` (`CUBLAS_COMPUTE_32F`).
/// - Otherwise falls back to `bf16_to_f32` + `sgemm_nt_row_major`.
#[allow(clippy::too_many_arguments)]
fn gpu_linear_bf16(
    ctx: &CudaContext,
    cublas: &CublasHandle,
    m: usize,
    n: usize,
    k: usize,
    a: &CudaBuf<f32>,
    a_bf16_scratch: &mut CudaBuf<u16>,
    w_bf16: &CudaBuf<u16>,
    w_f32_scratch: &mut CudaBuf<f32>,
    c: &mut CudaBuf<f32>,
) -> Result<(), CudaError> {
    let block = 256u32;
    if (1..=8).contains(&m) && k.is_multiple_of(8) {
        let mut a_p = a.as_dptr();
        let mut w_p = w_bf16.as_dptr();
        let mut c_p = c.as_dptr();
        let mut m_i = m as i32;
        let mut n_i = n as i32;
        let mut k_i = k as i32;
        let mut args: [*mut c_void; 6] = [
            &mut a_p as *mut _ as *mut c_void,
            &mut w_p as *mut _ as *mut c_void,
            &mut c_p as *mut _ as *mut c_void,
            &mut m_i as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
            &mut k_i as *mut _ as *mut c_void,
        ];
        return unsafe {
            ctx.launch_kernel_async(
                "bf16_gemv_nt_f32",
                ((n as u32).div_ceil(8).max(1), 1, 1),
                (block, 1, 1),
                0,
                &mut args,
            )
        };
    }
    if cublas.supports_gemm_ex() && a_bf16_scratch.len() >= m * k {
        launch_f32_to_bf16(ctx, a, a_bf16_scratch, m * k)?;
        return cublas.bf16_gemm_nt_row_major(m, n, k, 1.0, a_bf16_scratch, w_bf16, 0.0, c);
    }
    launch_bf16_to_f32(ctx, w_bf16, w_f32_scratch, n * k)?;
    cublas.sgemm_nt_row_major(m, n, k, 1.0, a, w_f32_scratch, 0.0, c)
}

/// Computes `C[m, n] = A_bf16[m, k] @ W_bf16[n, k]^T` directly when `A` is already converted to BF16.
#[allow(clippy::too_many_arguments)]
fn gpu_linear_bf16_preconverted(
    ctx: &CudaContext,
    cublas: &CublasHandle,
    m: usize,
    n: usize,
    k: usize,
    a_f32: &CudaBuf<f32>,
    a_bf16: &CudaBuf<u16>,
    w_bf16: &CudaBuf<u16>,
    w_f32_scratch: &mut CudaBuf<f32>,
    c: &mut CudaBuf<f32>,
) -> Result<(), CudaError> {
    if (1..=8).contains(&m) && k.is_multiple_of(8) {
        let mut a_p = a_f32.as_dptr();
        let mut w_p = w_bf16.as_dptr();
        let mut c_p = c.as_dptr();
        let mut m_i = m as i32;
        let mut n_i = n as i32;
        let mut k_i = k as i32;
        let mut args: [*mut c_void; 6] = [
            &mut a_p as *mut _ as *mut c_void,
            &mut w_p as *mut _ as *mut c_void,
            &mut c_p as *mut _ as *mut c_void,
            &mut m_i as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
            &mut k_i as *mut _ as *mut c_void,
        ];
        return unsafe {
            ctx.launch_kernel_async(
                "bf16_gemv_nt_f32",
                ((n as u32).div_ceil(8).max(1), 1, 1),
                (256, 1, 1),
                0,
                &mut args,
            )
        };
    }
    if cublas.supports_gemm_ex() && a_bf16.len() >= m * k {
        return cublas.bf16_gemm_nt_row_major(m, n, k, 1.0, a_bf16, w_bf16, 0.0, c);
    }
    launch_bf16_to_f32(ctx, w_bf16, w_f32_scratch, n * k)?;
    cublas.sgemm_nt_row_major(m, n, k, 1.0, a_f32, w_f32_scratch, 0.0, c)
}

fn launch_f32_to_bf16(
    ctx: &CudaContext,
    src: &CudaBuf<f32>,
    dst: &mut CudaBuf<u16>,
    total: usize,
) -> Result<(), CudaError> {
    let block = 256u32;
    let mut src_p = src.as_dptr();
    let mut dst_p = dst.as_dptr();
    let mut n_i = total as i32;
    let mut args: [*mut c_void; 3] = [
        &mut src_p as *mut _ as *mut c_void,
        &mut dst_p as *mut _ as *mut c_void,
        &mut n_i as *mut _ as *mut c_void,
    ];
    unsafe {
        ctx.launch_kernel_async(
            "f32_to_bf16_rne_f32",
            ((total as u32).div_ceil(4 * block).max(1), 1, 1),
            (block, 1, 1),
            0,
            &mut args,
        )
    }
}

/// Maximum `f32` elements processed by a single `fill_zero_f32` or `copy_f32` kernel launch
/// (`2^28` elements = `1 GiB`), preventing `i32` / `u32` overflow when `B >= 683` (`wkv_total > 2^31`).
const MAX_F32_ELEMS_PER_LAUNCH: usize = 1usize << 28;

/// Maximum batch rows materialized simultaneously in `d_logits` during argmax-only (`!return_logits`)
/// batched decode steps (`128 * 65536 * 4 B = 32 MiB` cap instead of `512 MiB` at `B = 2048`),
/// while keeping ALL `B` live recurrent states simultaneously resident in GPU memory.
pub const RWKV7_LM_HEAD_ARGMAX_CHUNK: usize = 128;

fn launch_fill_zero_f32(
    ctx: &CudaContext,
    dst: &mut CudaBuf<f32>,
    total: usize,
) -> Result<(), CudaError> {
    if total == 0 {
        return Ok(());
    }
    let block = 256u32;
    let base_dptr = dst.as_dptr();
    let mut offset = 0usize;
    while offset < total {
        let chunk = (total - offset).min(MAX_F32_ELEMS_PER_LAUNCH);
        let grid = (chunk as u32).div_ceil(block).max(1);
        let mut dst_p = base_dptr + ((offset * std::mem::size_of::<f32>()) as u64);
        let mut n_i = chunk as i32;
        let mut args: [*mut c_void; 2] = [
            &mut dst_p as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
        ];
        unsafe {
            ctx.launch_kernel_async("fill_zero_f32", (grid, 1, 1), (block, 1, 1), 0, &mut args)?;
        }
        offset += chunk;
    }
    Ok(())
}

fn launch_copy_f32(
    ctx: &CudaContext,
    src_dptr: u64,
    dst_dptr: u64,
    total: usize,
) -> Result<(), CudaError> {
    if total == 0 {
        return Ok(());
    }
    let block = 256u32;
    let mut offset = 0usize;
    while offset < total {
        let chunk = (total - offset).min(MAX_F32_ELEMS_PER_LAUNCH);
        let grid = (chunk as u32).div_ceil(block).max(1);
        let byte_off = (offset * std::mem::size_of::<f32>()) as u64;
        let mut s_p = src_dptr + byte_off;
        let mut d_p = dst_dptr + byte_off;
        let mut n_i = chunk as i32;
        let mut args: [*mut c_void; 3] = [
            &mut s_p as *mut _ as *mut c_void,
            &mut d_p as *mut _ as *mut c_void,
            &mut n_i as *mut _ as *mut c_void,
        ];
        unsafe {
            ctx.launch_kernel_async("copy_f32", (grid, 1, 1), (block, 1, 1), 0, &mut args)?;
        }
        offset += chunk;
    }
    Ok(())
}

fn launch_argmax_rows_f32_dptr(
    ctx: &CudaContext,
    logits_dptr: u64,
    out_ids_dptr: u64,
    batch: usize,
    vocab: usize,
) -> Result<(), CudaError> {
    let block = 256u32;
    let mut l_p = logits_dptr;
    let mut o_p = out_ids_dptr;
    let mut b_i = batch as i32;
    let mut v_i = vocab as i32;
    let mut args: [*mut c_void; 4] = [
        &mut l_p as *mut _ as *mut c_void,
        &mut o_p as *mut _ as *mut c_void,
        &mut b_i as *mut _ as *mut c_void,
        &mut v_i as *mut _ as *mut c_void,
    ];
    unsafe {
        ctx.launch_kernel_async(
            "argmax_rows_f32",
            (batch as u32, 1, 1),
            (block, 1, 1),
            0,
            &mut args,
        )
    }
}

fn launch_argmax_rows_f32(
    ctx: &CudaContext,
    logits: &CudaBuf<f32>,
    out_ids: &mut CudaBuf<u32>,
    batch: usize,
    vocab: usize,
) -> Result<(), CudaError> {
    launch_argmax_rows_f32_dptr(ctx, logits.as_dptr(), out_ids.as_dptr(), batch, vocab)
}

#[allow(clippy::too_many_arguments)]
fn rwkv7_shift_and_linear(
    ctx: &CudaContext,
    cublas: &CublasHandle,
    t: usize,
    n_out: usize,
    c: usize,
    d_norm: &CudaBuf<f32>,
    prev_p: u64,
    x_fac: &CudaBuf<f32>,
    d_mixed: &mut CudaBuf<f32>,
    d_a_bf16: &mut CudaBuf<u16>,
    w_bf16: &CudaBuf<u16>,
    d_w_f32: &mut CudaBuf<f32>,
    out: &mut CudaBuf<f32>,
) -> Result<(), CudaError> {
    let block = 256u32;
    let grid_tc = ((t * c) as u32).div_ceil(block);
    let mut norm_p = d_norm.as_dptr();
    let mut prev_arg = prev_p;
    let mut fac_p = x_fac.as_dptr();
    let mut t_i = t as i32;
    let mut c_i = c as i32;
    if t > 8 && cublas.supports_gemm_ex() {
        let mut out_bf16_p = d_a_bf16.as_dptr();
        let mut args: [*mut c_void; 6] = [
            &mut norm_p as *mut _ as *mut c_void,
            &mut prev_arg as *mut _ as *mut c_void,
            &mut fac_p as *mut _ as *mut c_void,
            &mut out_bf16_p as *mut _ as *mut c_void,
            &mut t_i as *mut _ as *mut c_void,
            &mut c_i as *mut _ as *mut c_void,
        ];
        unsafe {
            ctx.launch_kernel_async(
                "rwkv7_token_shift_seq_bf16_f32",
                (grid_tc, 1, 1),
                (block, 1, 1),
                0,
                &mut args,
            )?;
        }
        return gpu_linear_bf16_preconverted(
            ctx, cublas, t, n_out, c, d_mixed, d_a_bf16, w_bf16, d_w_f32, out,
        );
    }
    let mut out_p = d_mixed.as_dptr();
    let mut args: [*mut c_void; 6] = [
        &mut norm_p as *mut _ as *mut c_void,
        &mut prev_arg as *mut _ as *mut c_void,
        &mut fac_p as *mut _ as *mut c_void,
        &mut out_p as *mut _ as *mut c_void,
        &mut t_i as *mut _ as *mut c_void,
        &mut c_i as *mut _ as *mut c_void,
    ];
    unsafe {
        ctx.launch_kernel_async(
            "rwkv7_token_shift_seq_f32",
            (grid_tc, 1, 1),
            (block, 1, 1),
            0,
            &mut args,
        )?;
    }
    gpu_linear_bf16_preconverted(
        ctx, cublas, t, n_out, c, d_mixed, d_a_bf16, w_bf16, d_w_f32, out,
    )
}

#[allow(clippy::too_many_arguments)]
fn rwkv7_batch_shift_and_linear(
    ctx: &CudaContext,
    cublas: &CublasHandle,
    b: usize,
    n_out: usize,
    c: usize,
    d_norm: &CudaBuf<f32>,
    prev_p: u64,
    x_fac: &CudaBuf<f32>,
    d_mixed: &mut CudaBuf<f32>,
    d_a_bf16: &mut CudaBuf<u16>,
    w_bf16: &CudaBuf<u16>,
    d_w_f32: &mut CudaBuf<f32>,
    out: &mut CudaBuf<f32>,
) -> Result<(), CudaError> {
    let block = 256u32;
    let grid_bc = ((b * c) as u32).div_ceil(block).max(1);
    let mut norm_p = d_norm.as_dptr();
    let mut prev_arg = prev_p;
    let mut fac_p = x_fac.as_dptr();
    let mut b_i = b as i32;
    let mut c_i = c as i32;
    if b > 8 && cublas.supports_gemm_ex() {
        let mut out_bf16_p = d_a_bf16.as_dptr();
        let mut args: [*mut c_void; 6] = [
            &mut norm_p as *mut _ as *mut c_void,
            &mut prev_arg as *mut _ as *mut c_void,
            &mut fac_p as *mut _ as *mut c_void,
            &mut out_bf16_p as *mut _ as *mut c_void,
            &mut b_i as *mut _ as *mut c_void,
            &mut c_i as *mut _ as *mut c_void,
        ];
        unsafe {
            ctx.launch_kernel_async(
                "rwkv7_token_shift_batch_bf16_f32",
                (grid_bc, 1, 1),
                (block, 1, 1),
                0,
                &mut args,
            )?;
        }
        return gpu_linear_bf16_preconverted(
            ctx, cublas, b, n_out, c, d_mixed, d_a_bf16, w_bf16, d_w_f32, out,
        );
    }
    let mut out_p = d_mixed.as_dptr();
    let mut args: [*mut c_void; 6] = [
        &mut norm_p as *mut _ as *mut c_void,
        &mut prev_arg as *mut _ as *mut c_void,
        &mut fac_p as *mut _ as *mut c_void,
        &mut out_p as *mut _ as *mut c_void,
        &mut b_i as *mut _ as *mut c_void,
        &mut c_i as *mut _ as *mut c_void,
    ];
    unsafe {
        ctx.launch_kernel_async(
            "rwkv7_token_shift_batch_f32",
            (grid_bc, 1, 1),
            (block, 1, 1),
            0,
            &mut args,
        )?;
    }
    gpu_linear_bf16_preconverted(
        ctx, cublas, b, n_out, c, d_mixed, d_a_bf16, w_bf16, d_w_f32, out,
    )
}

#[allow(clippy::too_many_arguments)]
fn launch_layernorm_1d(
    ctx: &CudaContext,
    x: &CudaBuf<f32>,
    w: &CudaBuf<f32>,
    b: &CudaBuf<f32>,
    out: &mut CudaBuf<f32>,
    rows: usize,
    dim: usize,
    eps: f32,
) -> Result<(), CudaError> {
    let block = 256u32;
    let grid = (rows as u32).max(1);
    let mut x_ptr = x.as_dptr();
    let mut w_ptr = w.as_dptr();
    let mut b_ptr = b.as_dptr();
    let mut o_ptr = out.as_dptr();
    let mut r_val = rows as i32;
    let mut d_val = dim as i32;
    let mut e_val = eps;
    let mut args: [*mut c_void; 7] = [
        &mut x_ptr as *mut _ as *mut c_void,
        &mut w_ptr as *mut _ as *mut c_void,
        &mut b_ptr as *mut _ as *mut c_void,
        &mut o_ptr as *mut _ as *mut c_void,
        &mut r_val as *mut _ as *mut c_void,
        &mut d_val as *mut _ as *mut c_void,
        &mut e_val as *mut _ as *mut c_void,
    ];
    unsafe {
        ctx.launch_kernel_async(
            "layernorm_1d_f32",
            (grid, 1, 1),
            (block, 1, 1),
            0,
            &mut args,
        )
    }
}

fn launch_vector_add(
    ctx: &CudaContext,
    y: &mut CudaBuf<f32>,
    x: &CudaBuf<f32>,
    total: usize,
) -> Result<(), CudaError> {
    let block = 256u32;
    let grid = (total as u32).div_ceil(block);
    let mut y_ptr = y.as_dptr();
    let mut x_ptr = x.as_dptr();
    let mut n = total as i32;
    let mut args: [*mut c_void; 3] = [
        &mut y_ptr as *mut _ as *mut c_void,
        &mut x_ptr as *mut _ as *mut c_void,
        &mut n as *mut _ as *mut c_void,
    ];
    unsafe { ctx.launch_kernel_async("vector_add_f32", (grid, 1, 1), (block, 1, 1), 0, &mut args) }
}

#[allow(clippy::too_many_arguments)]
fn launch_gated_residual_add(
    ctx: &CudaContext,
    x: &mut CudaBuf<f32>,
    proj: &CudaBuf<f32>,
    norm: &CudaBuf<f32>,
    router_w: &CudaBuf<f32>,
    router_bias: f32,
    rows: usize,
    cols: usize,
) -> Result<(), CudaError> {
    if rows == 0 {
        return Ok(());
    }
    let block = 256u32;
    let mut x_ptr = x.as_dptr();
    let mut p_ptr = proj.as_dptr();
    let mut n_ptr = norm.as_dptr();
    let mut r_ptr = router_w.as_dptr();
    let mut rb = router_bias;
    let mut r_i = rows as i32;
    let mut c_i = cols as i32;
    let mut args: [*mut c_void; 7] = [
        &mut x_ptr as *mut _ as *mut c_void,
        &mut p_ptr as *mut _ as *mut c_void,
        &mut n_ptr as *mut _ as *mut c_void,
        &mut r_ptr as *mut _ as *mut c_void,
        &mut rb as *mut _ as *mut c_void,
        &mut r_i as *mut _ as *mut c_void,
        &mut c_i as *mut _ as *mut c_void,
    ];
    unsafe {
        ctx.launch_kernel_async(
            "rwkv7_gated_residual_add_f32",
            (rows as u32, 1, 1),
            (block, 1, 1),
            0,
            &mut args,
        )
    }
}

fn launch_scaled_residual_add(
    ctx: &CudaContext,
    x: &mut CudaBuf<f32>,
    proj: &CudaBuf<f32>,
    scale: f32,
    total: usize,
) -> Result<(), CudaError> {
    if total == 0 {
        return Ok(());
    }
    let block = 256u32;
    let grid = (total as u32).div_ceil(block).max(1);
    let mut x_ptr = x.as_dptr();
    let mut p_ptr = proj.as_dptr();
    let mut sc = scale;
    let mut n = total as i32;
    let mut args: [*mut c_void; 4] = [
        &mut x_ptr as *mut _ as *mut c_void,
        &mut p_ptr as *mut _ as *mut c_void,
        &mut sc as *mut _ as *mut c_void,
        &mut n as *mut _ as *mut c_void,
    ];
    unsafe {
        ctx.launch_kernel_async(
            "rwkv7_scaled_residual_add_f32",
            (grid, 1, 1),
            (block, 1, 1),
            0,
            &mut args,
        )
    }
}

fn launch_row_scaled_residual_add(
    ctx: &CudaContext,
    x: &mut CudaBuf<f32>,
    proj: &CudaBuf<f32>,
    scales: &CudaBuf<f32>,
    rows: usize,
    cols: usize,
) -> Result<(), CudaError> {
    let total = rows * cols;
    if total == 0 {
        return Ok(());
    }
    let block = 256u32;
    let grid = (total as u32).div_ceil(block).max(1);
    let mut x_ptr = x.as_dptr();
    let mut p_ptr = proj.as_dptr();
    let mut s_ptr = scales.as_dptr();
    let mut r_i = rows as i32;
    let mut c_i = cols as i32;
    let mut args: [*mut c_void; 5] = [
        &mut x_ptr as *mut _ as *mut c_void,
        &mut p_ptr as *mut _ as *mut c_void,
        &mut s_ptr as *mut _ as *mut c_void,
        &mut r_i as *mut _ as *mut c_void,
        &mut c_i as *mut _ as *mut c_void,
    ];
    unsafe {
        ctx.launch_kernel_async(
            "rwkv7_row_scaled_residual_add_f32",
            (grid, 1, 1),
            (block, 1, 1),
            0,
            &mut args,
        )
    }
}

// ============================================================================
// 1. Full-Depth FLA RWKV7-G1j-1.5B Model
// ============================================================================

/// Configuration for FLA RWKV7-G1j.
#[derive(Clone, Debug)]
pub struct Rwkv7G1jConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub head_dim: usize,
    pub num_heads: usize,
    pub intermediate_size: usize,
    pub decay_low_rank_dim: usize,
    pub a_low_rank_dim: usize,
    pub v_low_rank_dim: usize,
    pub gate_low_rank_dim: usize,
    pub norm_eps: f32,
}

/// Persistent recurrent state for one agent across all RWKV7-G1j layers.
/// Matches FLA layout (`att_shift[L, C]`, `ffn_shift[L, C]`, `wkv[L, H, V, K]` f32).
#[derive(Clone, Debug)]
pub struct Rwkv7G1jState {
    pub att_shift: Vec<Vec<f32>>,
    pub ffn_shift: Vec<Vec<f32>>,
    pub wkv: Vec<Vec<f32>>,
    pub ingested_events: usize,
}

impl Rwkv7G1jState {
    pub fn zeros(num_layers: usize, hidden_size: usize, heads: usize, head_dim: usize) -> Self {
        let wkv_len = heads * head_dim * head_dim;
        Self {
            att_shift: vec![vec![0.0_f32; hidden_size]; num_layers],
            ffn_shift: vec![vec![0.0_f32; hidden_size]; num_layers],
            wkv: vec![vec![0.0_f32; wkv_len]; num_layers],
            ingested_events: 0,
        }
    }

    pub fn digest_hex(&self) -> String {
        let mut h = Sha256::new();
        h.update((self.ingested_events as u64).to_le_bytes());
        for l in 0..self.att_shift.len() {
            for &x in &self.att_shift[l] {
                h.update(x.to_le_bytes());
            }
            for &x in &self.ffn_shift[l] {
                h.update(x.to_le_bytes());
            }
            for &x in &self.wkv[l] {
                h.update(x.to_le_bytes());
            }
        }
        format!("{:x}", h.finalize())
    }

    /// Insert a zero-initialized recurrent layer slot at `at_idx` (`0 <= at_idx <= num_layers`),
    /// matching [`ResidentRwkv7G1jModel::insert_identity_layer`] so existing states stay valid.
    pub fn insert_zero_layer(&mut self, at_idx: usize) -> Result<(), String> {
        let n_layers = self.att_shift.len();
        if at_idx > n_layers {
            return Err(format!(
                "insert_zero_layer index {at_idx} out of bounds for {n_layers} layers"
            ));
        }
        let hidden_size = self.att_shift.first().map_or(0, Vec::len);
        let wkv_len = self.wkv.first().map_or(0, Vec::len);
        self.att_shift.insert(at_idx, vec![0.0_f32; hidden_size]);
        self.ffn_shift.insert(at_idx, vec![0.0_f32; hidden_size]);
        self.wkv.insert(at_idx, vec![0.0_f32; wkv_len]);
        Ok(())
    }

    /// Total serialized FP32 byte footprint of this recurrent state.
    pub fn byte_len(&self) -> usize {
        let att: usize = self.att_shift.iter().map(Vec::len).sum();
        let ffn: usize = self.ffn_shift.iter().map(Vec::len).sum();
        let wkv: usize = self.wkv.iter().map(Vec::len).sum();
        (att + ffn + wkv) * std::mem::size_of::<f32>()
    }
}

/// GPU-resident (or CPU fallback) recurrent state for a batch of `B` independent RWKV7-G1j sequences.
///
/// Device layout (layer-major so per-layer batched steps operate on contiguous `[B, C]` / `[B, H, D, D]` slices):
/// - `d_att_shift`: `[num_layers, batch, hidden_size]` f32
/// - `d_ffn_shift`: `[num_layers, batch, hidden_size]` f32
/// - `d_wkv_state`: `[num_layers, batch, num_heads, head_dim, head_dim]` f32
pub struct GpuRwkv7G1jBatchState {
    batch: usize,
    num_layers: usize,
    hidden_size: usize,
    num_heads: usize,
    head_dim: usize,
    d_att_shift: Option<CudaBuf<f32>>,
    d_ffn_shift: Option<CudaBuf<f32>>,
    d_wkv_state: Option<CudaBuf<f32>>,
    cpu_states: Option<Vec<Rwkv7G1jState>>,
}

impl GpuRwkv7G1jBatchState {
    pub fn batch(&self) -> usize {
        self.batch
    }

    pub fn num_layers(&self) -> usize {
        self.num_layers
    }

    pub fn is_gpu(&self) -> bool {
        self.d_wkv_state.is_some()
    }

    #[inline]
    fn wkv_len(&self) -> usize {
        self.num_heads * self.head_dim * self.head_dim
    }

    #[inline]
    fn att_shift_offset_elems(&self, layer: usize, slot: usize) -> usize {
        (layer * self.batch + slot) * self.hidden_size
    }

    #[inline]
    fn ffn_shift_offset_elems(&self, layer: usize, slot: usize) -> usize {
        (layer * self.batch + slot) * self.hidden_size
    }

    #[inline]
    fn wkv_state_offset_elems(&self, layer: usize, slot: usize) -> usize {
        (layer * self.batch + slot) * self.wkv_len()
    }

    #[inline]
    fn att_shift_dptr(&self, layer: usize, slot: usize) -> u64 {
        let off = self.att_shift_offset_elems(layer, slot);
        self.d_att_shift.as_ref().expect("gpu att_shift").as_dptr()
            + ((off * std::mem::size_of::<f32>()) as u64)
    }

    #[inline]
    fn ffn_shift_dptr(&self, layer: usize, slot: usize) -> u64 {
        let off = self.ffn_shift_offset_elems(layer, slot);
        self.d_ffn_shift.as_ref().expect("gpu ffn_shift").as_dptr()
            + ((off * std::mem::size_of::<f32>()) as u64)
    }

    #[inline]
    fn wkv_state_dptr(&self, layer: usize, slot: usize) -> u64 {
        let off = self.wkv_state_offset_elems(layer, slot);
        self.d_wkv_state.as_ref().expect("gpu wkv_state").as_dptr()
            + ((off * std::mem::size_of::<f32>()) as u64)
    }
}

enum Rwkv7HostStateAccess<'a> {
    ReadOnly(&'a Rwkv7G1jState),
    ReadWrite(&'a mut Rwkv7G1jState),
}

enum SequenceChunkInput<'a> {
    Tokens(&'a [u32]),
    SoftEmbeddings(&'a [f32], usize),
}

impl SequenceChunkInput<'_> {
    fn seq_len(&self) -> usize {
        match self {
            Self::Tokens(toks) => toks.len(),
            Self::SoftEmbeddings(_, t) => *t,
        }
    }
}

impl Rwkv7HostStateAccess<'_> {
    fn as_ref(&self) -> &Rwkv7G1jState {
        match self {
            Self::ReadOnly(s) => s,
            Self::ReadWrite(s) => s,
        }
    }

    fn is_mut(&self) -> bool {
        matches!(self, Self::ReadWrite(_))
    }
}

struct CpuSparseExpert {
    hidden_dim: usize,
    router_w: Vec<f32>,
    router_bias: f32,
    locked_gate_override: Option<f32>,
    locked_batch_gates: Option<Vec<f32>>,
    key_bf16: Vec<u16>,
    val_bf16: Vec<u16>,
}

struct GpuSparseExpert {
    hidden_dim: usize,
    router_w: CudaBuf<f32>,
    router_bias: f32,
    locked_gate_override: Option<f32>,
    locked_batch_gates: Option<CudaBuf<f32>>,
    key_bf16: CudaBuf<u16>,
    val_bf16: CudaBuf<u16>,
}

pub(crate) struct CpuG1jLayer {
    pub(crate) pre_norm_w: Option<Vec<f32>>,
    pub(crate) pre_norm_b: Option<Vec<f32>>,
    pub(crate) attn_norm_w: Vec<f32>,
    pub(crate) attn_norm_b: Vec<f32>,
    pub(crate) ffn_norm_w: Vec<f32>,
    pub(crate) ffn_norm_b: Vec<f32>,
    pub(crate) x_r: Vec<f32>,
    pub(crate) x_w: Vec<f32>,
    pub(crate) x_k: Vec<f32>,
    pub(crate) x_v: Vec<f32>,
    pub(crate) x_a: Vec<f32>,
    pub(crate) x_g: Vec<f32>,
    pub(crate) r_proj: Vec<u16>,
    pub(crate) k_proj: Vec<u16>,
    pub(crate) v_proj: Vec<u16>,
    pub(crate) o_proj: Vec<u16>,
    pub(crate) w_lora0: Vec<u16>,
    pub(crate) w_lora2: Vec<u16>,
    pub(crate) w_lora2_b: Vec<f32>,
    pub(crate) a_lora0: Vec<u16>,
    pub(crate) a_lora2: Vec<u16>,
    pub(crate) a_lora2_b: Vec<f32>,
    pub(crate) v_lora0: Option<Vec<u16>>,
    pub(crate) v_lora2: Option<Vec<u16>>,
    pub(crate) v_lora2_b: Option<Vec<f32>>,
    pub(crate) g_lora0: Vec<u16>,
    pub(crate) g_lora2: Vec<u16>,
    pub(crate) k_k: Vec<f32>,
    pub(crate) k_a: Vec<f32>,
    pub(crate) r_k: Vec<f32>,
    pub(crate) g_norm_w: Vec<f32>,
    pub(crate) g_norm_b: Vec<f32>,
    pub(crate) ffn_x_k: Vec<f32>,
    pub(crate) ffn_key: Vec<u16>,
    pub(crate) ffn_val: Vec<u16>,
    extra_ffn_experts: Vec<CpuSparseExpert>,
}

pub(crate) struct GpuG1jLayer {
    pub(crate) pre_norm_w: Option<CudaBuf<f32>>,
    pub(crate) pre_norm_b: Option<CudaBuf<f32>>,
    pub(crate) attn_norm_w: CudaBuf<f32>,
    pub(crate) attn_norm_b: CudaBuf<f32>,
    pub(crate) ffn_norm_w: CudaBuf<f32>,
    pub(crate) ffn_norm_b: CudaBuf<f32>,
    pub(crate) x_r: CudaBuf<f32>,
    pub(crate) x_w: CudaBuf<f32>,
    pub(crate) x_k: CudaBuf<f32>,
    pub(crate) x_v: CudaBuf<f32>,
    pub(crate) x_a: CudaBuf<f32>,
    pub(crate) x_g: CudaBuf<f32>,
    pub(crate) r_proj: CudaBuf<u16>,
    pub(crate) k_proj: CudaBuf<u16>,
    pub(crate) v_proj: CudaBuf<u16>,
    pub(crate) o_proj: CudaBuf<u16>,
    pub(crate) w_lora0: CudaBuf<u16>,
    pub(crate) w_lora2: CudaBuf<u16>,
    pub(crate) w_lora2_b: CudaBuf<f32>,
    pub(crate) a_lora0: CudaBuf<u16>,
    pub(crate) a_lora2: CudaBuf<u16>,
    pub(crate) a_lora2_b: CudaBuf<f32>,
    pub(crate) v_lora0: Option<CudaBuf<u16>>,
    pub(crate) v_lora2: Option<CudaBuf<u16>>,
    pub(crate) v_lora2_b: Option<CudaBuf<f32>>,
    pub(crate) g_lora0: CudaBuf<u16>,
    pub(crate) g_lora2: CudaBuf<u16>,
    pub(crate) k_k: CudaBuf<f32>,
    pub(crate) k_a: CudaBuf<f32>,
    pub(crate) r_k: CudaBuf<f32>,
    pub(crate) g_norm_w: CudaBuf<f32>,
    pub(crate) g_norm_b: CudaBuf<f32>,
    pub(crate) ffn_x_k: CudaBuf<f32>,
    pub(crate) ffn_key: CudaBuf<u16>,
    pub(crate) ffn_val: CudaBuf<u16>,
    extra_ffn_experts: Vec<GpuSparseExpert>,
}

struct GpuG1jScratch {
    cap_t: usize,
    d_token_ids: CudaBuf<u32>,
    d_a_bf16: CudaBuf<u16>,
    d_w_f32: CudaBuf<f32>,
    d_x: CudaBuf<f32>,
    d_norm: CudaBuf<f32>,
    d_mixed: CudaBuf<f32>,
    d_all_att_shift: CudaBuf<f32>,
    d_all_ffn_shift: CudaBuf<f32>,
    d_all_wkv_state: CudaBuf<f32>,
    h_att_shift: Vec<f32>,
    h_ffn_shift: Vec<f32>,
    h_wkv_state: Vec<f32>,
    d_r: CudaBuf<f32>,
    d_k: CudaBuf<f32>,
    d_v: CudaBuf<f32>,
    d_v_first: CudaBuf<f32>,
    d_w: CudaBuf<f32>,
    d_a: CudaBuf<f32>,
    d_g: CudaBuf<f32>,
    d_kk: CudaBuf<f32>,
    d_low: CudaBuf<f32>,
    d_proj: CudaBuf<f32>,
    d_y: CudaBuf<f32>,
    d_ffn: CudaBuf<f32>,
    d_feat: CudaBuf<f32>,
    d_pre_expert_norm: CudaBuf<f32>,
}

impl GpuG1jScratch {
    fn new(ctx: &Arc<CudaContext>, cfg: &Rwkv7G1jConfig, cap_t: usize) -> Result<Self, CudaError> {
        let c = cfg.hidden_size;
        let ffn = cfg.intermediate_size;
        let max_rank = cfg
            .decay_low_rank_dim
            .max(cfg.a_low_rank_dim)
            .max(cfg.v_low_rank_dim)
            .max(cfg.gate_low_rank_dim);
        let max_w_elems = (ffn * c).max(c * c);
        let wkv_len = cfg.num_heads * cfg.head_dim * cfg.head_dim;
        let num_layers = cfg.num_hidden_layers;

        Ok(Self {
            cap_t,
            d_token_ids: CudaBuf::alloc_u32(ctx, cap_t)?,
            d_a_bf16: CudaBuf::alloc_u16(ctx, cap_t * ffn.max(c))?,
            d_w_f32: CudaBuf::alloc(ctx, max_w_elems)?,
            d_x: CudaBuf::alloc(ctx, cap_t * c)?,
            d_norm: CudaBuf::alloc(ctx, cap_t * c)?,
            d_mixed: CudaBuf::alloc(ctx, cap_t * c)?,
            d_all_att_shift: CudaBuf::alloc(ctx, num_layers * c)?,
            d_all_ffn_shift: CudaBuf::alloc(ctx, num_layers * c)?,
            d_all_wkv_state: CudaBuf::alloc(ctx, num_layers * wkv_len)?,
            h_att_shift: vec![0.0_f32; num_layers * c],
            h_ffn_shift: vec![0.0_f32; num_layers * c],
            h_wkv_state: vec![0.0_f32; num_layers * wkv_len],
            d_r: CudaBuf::alloc(ctx, cap_t * c)?,
            d_k: CudaBuf::alloc(ctx, cap_t * c)?,
            d_v: CudaBuf::alloc(ctx, cap_t * c)?,
            d_v_first: CudaBuf::alloc(ctx, cap_t * c)?,
            d_w: CudaBuf::alloc(ctx, cap_t * c)?,
            d_a: CudaBuf::alloc(ctx, cap_t * c)?,
            d_g: CudaBuf::alloc(ctx, cap_t * c)?,
            d_kk: CudaBuf::alloc(ctx, cap_t * c)?,
            d_low: CudaBuf::alloc(ctx, cap_t * max_rank)?,
            d_proj: CudaBuf::alloc(ctx, cap_t * c)?,
            d_y: CudaBuf::alloc(ctx, cap_t * c)?,
            d_ffn: CudaBuf::alloc(ctx, cap_t * ffn)?,
            d_feat: CudaBuf::alloc(ctx, 2 * c)?,
            d_pre_expert_norm: CudaBuf::alloc(ctx, c)?,
        })
    }
}

/// Per-layer BF16 snapshot for `o_proj`, `ffn_key`, and `ffn_val`.
#[derive(Clone)]
pub struct LayerUpperSnapshot {
    pub layer: usize,
    pub o_proj: Vec<u16>,
    pub ffn_key: Vec<u16>,
    pub ffn_val: Vec<u16>,
}

/// Snapshot of upper-layer (`L12..=L23`) BF16 weights + optional `lm_head` for instant rollback.
#[derive(Clone)]
pub struct UpperWeightsSnapshot {
    pub layer_start: usize,
    pub layer_end: usize,
    pub layers: Vec<LayerUpperSnapshot>,
    pub lm_head: Option<Vec<u16>>,
}

/// Audit summary for optional LoRA folding (`#149` inert-LoRA detection).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct LoraFoldAudit {
    pub lora_present: bool,
    pub total_pairs_found: usize,
    pub folded_nonzero_pairs: usize,
    pub inert_zero_b_pairs: usize,
    pub shape_mismatch_pairs: usize,
    pub max_b_frobenius_norm: f64,
    pub total_b_frobenius_norm_sq: f64,
    pub lora_is_inert: bool,
}

/// Full-depth FLA `RWKV7-G1j-1.5B` GPU-resident (or CPU reference) model.
pub struct ResidentRwkv7G1jModel {
    pub config: Rwkv7G1jConfig,
    engine: SwarmGpuEngine,
    embeddings_bf16: Vec<u16>,
    final_norm_w: Vec<f32>,
    final_norm_b: Vec<f32>,
    cpu_layers: Option<Vec<CpuG1jLayer>>,
    gpu_embed_bf16: Option<CudaBuf<u16>>,
    gpu_layers: Option<Vec<GpuG1jLayer>>,
    gpu_final_norm_w: Option<CudaBuf<f32>>,
    gpu_final_norm_b: Option<CudaBuf<f32>>,
    gpu_lm_head_bf16: Option<CudaBuf<u16>>,
    cpu_lm_head_bf16: Option<Vec<u16>>,
    d_lm_hidden: Option<CudaBuf<f32>>,
    d_logits: Option<CudaBuf<f32>>,
    d_argmax_ids: Option<CudaBuf<u32>>,
    scratch: Option<GpuG1jScratch>,
    lora_fold_audit: LoraFoldAudit,
    base_layer_count: usize,
    inserted_layer_indices: Vec<usize>,
    last_single_step_rows: usize,
    last_cpu_pre_norm_hidden: Vec<f32>,
    last_cpu_post_norm_hidden: Vec<f32>,
    has_pre_expert_norm: bool,
    last_cpu_pre_expert_norm: Vec<f32>,
    last_cpu_batch_post_norm_hidden: Vec<f32>,
    active_cpu_batch_slot: Option<usize>,
}

type LoraTensorMap = HashMap<String, (Vec<usize>, Vec<f32>)>;
type BatchLogitsOrArgmax = (Option<Vec<Vec<f32>>>, Option<Vec<u32>>);

/// Standalone `#149` audit of a `lora.safetensors` file checking `B` Frobenius norms for inertness.
pub fn audit_lora_safetensors(lora_path: &Path) -> Result<LoraFoldAudit, String> {
    let st = crate::models::load_safetensors_file(lora_path)?;
    let mut audit = LoraFoldAudit {
        lora_present: true,
        ..Default::default()
    };
    let mut prefixes: Vec<String> = st
        .keys()
        .filter_map(|k| k.strip_suffix(".b").map(str::to_string))
        .collect();
    prefixes.sort();
    for prefix in prefixes {
        let a_key = format!("{prefix}.a");
        let b_key = format!("{prefix}.b");
        let (Some(ta), Some(tb)) = (st.get(&a_key), st.get(&b_key)) else {
            continue;
        };
        audit.total_pairs_found += 1;
        if ta.shape.len() != 2 || tb.shape.len() != 2 || ta.shape[0] == 0 || tb.shape[1] != ta.shape[0]
        {
            audit.shape_mismatch_pairs += 1;
            continue;
        }
        let b_frob_sq: f64 = tb.data.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let b_frob = b_frob_sq.sqrt();
        audit.total_b_frobenius_norm_sq += b_frob_sq;
        if b_frob > audit.max_b_frobenius_norm {
            audit.max_b_frobenius_norm = b_frob;
        }
        if b_frob == 0.0 || tb.data.iter().all(|&v| v == 0.0) {
            audit.inert_zero_b_pairs += 1;
        } else {
            audit.folded_nonzero_pairs += 1;
        }
    }
    audit.lora_is_inert = audit.lora_present && audit.folded_nonzero_pairs == 0;
    Ok(audit)
}

/// Optionally fold non-zero LoRA `scale * B @ A` into a BF16 linear weight `[out, in]`,
/// recording exact Frobenius norms & `#149` inertness diagnostics in `audit`.
fn maybe_fold_lora_bf16(
    weight_bf16: &mut [u16],
    out_dim: usize,
    in_dim: usize,
    lora_tensors: Option<&LoraTensorMap>,
    key_prefix: &str,
    lora_alpha: f32,
    audit: &mut LoraFoldAudit,
) {
    let Some(map) = lora_tensors else {
        return;
    };
    let (Some((sa, a)), Some((sb, b))) = (
        map.get(&format!("{key_prefix}.a")),
        map.get(&format!("{key_prefix}.b")),
    ) else {
        return;
    };
    audit.total_pairs_found += 1;
    if sa.len() != 2 || sb.len() != 2 {
        audit.shape_mismatch_pairs += 1;
        return;
    }
    let rank = sa[0];
    if rank == 0 || sa[1] != in_dim || sb[0] != out_dim || sb[1] != rank {
        audit.shape_mismatch_pairs += 1;
        return;
    }
    let b_frob_sq: f64 = b.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let b_frob = b_frob_sq.sqrt();
    audit.total_b_frobenius_norm_sq += b_frob_sq;
    if b_frob > audit.max_b_frobenius_norm {
        audit.max_b_frobenius_norm = b_frob;
    }
    if b_frob == 0.0 || b.iter().all(|&v| v == 0.0) {
        audit.inert_zero_b_pairs += 1;
        return;
    }
    audit.folded_nonzero_pairs += 1;
    let scale = lora_alpha / (rank as f32);
    for o in 0..out_dim {
        for i in 0..in_dim {
            let mut delta = 0.0_f32;
            for r in 0..rank {
                delta += b[o * rank + r] * a[r * in_dim + i];
            }
            let base = bf16_to_f32_scalar(weight_bf16[o * in_dim + i]);
            weight_bf16[o * in_dim + i] = f32_to_bf16_rne(base + scale * delta);
        }
    }
}

fn rwkv7_layer_param_count(cfg: &Rwkv7G1jConfig, has_pre_norm: bool, has_v_lora: bool) -> usize {
    let c = cfg.hidden_size;
    let ffn = cfg.intermediate_size;
    let mut n = 0usize;
    if has_pre_norm {
        n += 2 * c;
    }
    // attn_norm (2C) + ffn_norm (2C) + g_norm (2C) + 10 per-channel vectors (x_*, k_*, r_k, ffn_x_k)
    n += 16 * c;
    // r, k, v, o projections
    n += 4 * c * c;
    // w_lora, a_lora, g_lora, optional v_lora
    n += 2 * c * cfg.decay_low_rank_dim + c;
    n += 2 * c * cfg.a_low_rank_dim + c;
    if has_v_lora {
        n += 2 * c * cfg.v_low_rank_dim + c;
    }
    n += 2 * c * cfg.gate_low_rank_dim;
    // ffn_key + ffn_val
    n += 2 * c * ffn;
    n
}

fn sparse_expert_param_count(hidden_size: usize, expert_hidden_dim: usize) -> usize {
    // router_w [C] + router_bias [1] + key [d_exp, C] + val [C, d_exp]
    hidden_size + 1 + 2 * hidden_size * expert_hidden_dim
}

impl ResidentRwkv7G1jModel {
    /// Load full-depth (or `max_layers`) FLA RWKV7-G1j weights from a HuggingFace model directory.
    /// Optionally loads and folds non-zero `lora.safetensors` (`lora_alpha` defaults to `16.0`).
    pub fn load_safetensors_dir<P: AsRef<Path>>(
        engine: &SwarmGpuEngine,
        dir: P,
        max_layers: Option<usize>,
        lora_path: Option<&Path>,
        lora_alpha: f32,
    ) -> Result<Self, String> {
        let dir = dir.as_ref();
        let cfg_str = std::fs::read_to_string(dir.join("config.json"))
            .map_err(|e| format!("read RWKV7 config.json: {e}"))?;
        let cfg_json: serde_json::Value =
            serde_json::from_str(&cfg_str).map_err(|e| format!("parse RWKV7 config.json: {e}"))?;

        let total_layers = cfg_json["num_hidden_layers"]
            .as_u64()
            .ok_or_else(|| "missing num_hidden_layers".to_string())?
            as usize;
        let hidden_size = cfg_json["hidden_size"]
            .as_u64()
            .ok_or_else(|| "missing hidden_size".to_string())? as usize;
        let head_dim = cfg_json["head_dim"]
            .as_u64()
            .ok_or_else(|| "missing head_dim".to_string())? as usize;
        let num_heads = hidden_size / head_dim;
        let intermediate_size = cfg_json["intermediate_size"]
            .as_u64()
            .ok_or_else(|| "missing intermediate_size".to_string())?
            as usize;
        let vocab_size = cfg_json["vocab_size"].as_u64().unwrap_or(65536) as usize;
        let decay_low_rank_dim = cfg_json["decay_low_rank_dim"].as_u64().unwrap_or(96) as usize;
        let a_low_rank_dim = cfg_json["a_low_rank_dim"].as_u64().unwrap_or(96) as usize;
        let v_low_rank_dim = cfg_json["v_low_rank_dim"].as_u64().unwrap_or(64) as usize;
        let gate_low_rank_dim = cfg_json["gate_low_rank_dim"].as_u64().unwrap_or(256) as usize;
        let norm_eps = cfg_json["norm_eps"].as_f64().unwrap_or(1e-5) as f32;

        let num_hidden_layers = max_layers.unwrap_or(total_layers).min(total_layers).max(1);
        let config = Rwkv7G1jConfig {
            vocab_size,
            hidden_size,
            num_hidden_layers,
            head_dim,
            num_heads,
            intermediate_size,
            decay_low_rank_dim,
            a_low_rank_dim,
            v_low_rank_dim,
            gate_low_rank_dim,
            norm_eps,
        };

        let mut lora_fold_audit = LoraFoldAudit::default();
        let lora_tensors: Option<LoraTensorMap> = if let Some(lp) = lora_path
            && lp.is_file()
        {
            lora_fold_audit.lora_present = true;
            let st = crate::models::load_safetensors_file(lp)?;
            let mut map = HashMap::new();
            for l in 0..total_layers {
                for proj in ["r_proj", "k_proj", "v_proj", "o_proj"] {
                    for ab in ["a", "b"] {
                        let k = format!("layers.{l}.attn.{proj}.{ab}");
                        if let Some(tv) = st.get(&k) {
                            map.insert(k, (tv.shape.clone(), tv.data.clone()));
                        }
                    }
                }
            }
            Some(map)
        } else {
            None
        };

        let mut reader = ShardedSafeTensors::open_dir(dir)?;
        let (_, embeddings_bf16) = reader.read_bf16_u16("model.embeddings.weight")?;
        let (_, final_norm_w) = reader.read_f32("model.norm.weight")?;
        let (_, final_norm_b) = reader.read_f32("model.norm.bias")?;

        let use_gpu = engine.cuda_context().is_some() && engine.cublas().is_some();
        let mut cpu_layers = if use_gpu {
            None
        } else {
            Some(Vec::with_capacity(num_hidden_layers))
        };
        let mut gpu_layers = if use_gpu {
            Some(Vec::with_capacity(num_hidden_layers))
        } else {
            None
        };

        for l in 0..num_hidden_layers {
            let p = format!("model.layers.{l}");
            let (pre_norm_w, pre_norm_b) = if l == 0 {
                (
                    Some(reader.read_f32(&format!("{p}.pre_norm.weight"))?.1),
                    Some(reader.read_f32(&format!("{p}.pre_norm.bias"))?.1),
                )
            } else {
                (None, None)
            };
            let attn_norm_w = reader.read_f32(&format!("{p}.attn_norm.weight"))?.1;
            let attn_norm_b = reader.read_f32(&format!("{p}.attn_norm.bias"))?.1;
            let ffn_norm_w = reader.read_f32(&format!("{p}.ffn_norm.weight"))?.1;
            let ffn_norm_b = reader.read_f32(&format!("{p}.ffn_norm.bias"))?.1;

            let x_r = reader.read_f32(&format!("{p}.attn.x_r"))?.1;
            let x_w = reader.read_f32(&format!("{p}.attn.x_w"))?.1;
            let x_k = reader.read_f32(&format!("{p}.attn.x_k"))?.1;
            let x_v = reader.read_f32(&format!("{p}.attn.x_v"))?.1;
            let x_a = reader.read_f32(&format!("{p}.attn.x_a"))?.1;
            let x_g = reader.read_f32(&format!("{p}.attn.x_g"))?.1;

            let mut r_proj = reader.read_bf16_u16(&format!("{p}.attn.r_proj.weight"))?.1;
            let mut k_proj = reader.read_bf16_u16(&format!("{p}.attn.k_proj.weight"))?.1;
            let mut v_proj = reader.read_bf16_u16(&format!("{p}.attn.v_proj.weight"))?.1;
            let mut o_proj = reader.read_bf16_u16(&format!("{p}.attn.o_proj.weight"))?.1;

            maybe_fold_lora_bf16(
                &mut r_proj,
                hidden_size,
                hidden_size,
                lora_tensors.as_ref(),
                &format!("layers.{l}.attn.r_proj"),
                lora_alpha,
                &mut lora_fold_audit,
            );
            maybe_fold_lora_bf16(
                &mut k_proj,
                hidden_size,
                hidden_size,
                lora_tensors.as_ref(),
                &format!("layers.{l}.attn.k_proj"),
                lora_alpha,
                &mut lora_fold_audit,
            );
            maybe_fold_lora_bf16(
                &mut v_proj,
                hidden_size,
                hidden_size,
                lora_tensors.as_ref(),
                &format!("layers.{l}.attn.v_proj"),
                lora_alpha,
                &mut lora_fold_audit,
            );
            maybe_fold_lora_bf16(
                &mut o_proj,
                hidden_size,
                hidden_size,
                lora_tensors.as_ref(),
                &format!("layers.{l}.attn.o_proj"),
                lora_alpha,
                &mut lora_fold_audit,
            );

            let w_lora0 = reader
                .read_bf16_u16(&format!("{p}.attn.w_lora.lora.0.weight"))?
                .1;
            let w_lora2 = reader
                .read_bf16_u16(&format!("{p}.attn.w_lora.lora.2.weight"))?
                .1;
            let w_lora2_b = reader.read_f32(&format!("{p}.attn.w_lora.lora.2.bias"))?.1;

            let a_lora0 = reader
                .read_bf16_u16(&format!("{p}.attn.a_lora.lora.0.weight"))?
                .1;
            let a_lora2 = reader
                .read_bf16_u16(&format!("{p}.attn.a_lora.lora.2.weight"))?
                .1;
            let a_lora2_b = reader.read_f32(&format!("{p}.attn.a_lora.lora.2.bias"))?.1;

            let (v_lora0, v_lora2, v_lora2_b) = if l > 0 {
                (
                    Some(
                        reader
                            .read_bf16_u16(&format!("{p}.attn.v_lora.lora.0.weight"))?
                            .1,
                    ),
                    Some(
                        reader
                            .read_bf16_u16(&format!("{p}.attn.v_lora.lora.2.weight"))?
                            .1,
                    ),
                    Some(reader.read_f32(&format!("{p}.attn.v_lora.lora.2.bias"))?.1),
                )
            } else {
                (None, None, None)
            };

            let g_lora0 = reader
                .read_bf16_u16(&format!("{p}.attn.g_lora.lora.0.weight"))?
                .1;
            let g_lora2 = reader
                .read_bf16_u16(&format!("{p}.attn.g_lora.lora.2.weight"))?
                .1;

            let k_k = reader.read_f32(&format!("{p}.attn.k_k"))?.1;
            let k_a = reader.read_f32(&format!("{p}.attn.k_a"))?.1;
            let r_k = reader.read_f32(&format!("{p}.attn.r_k"))?.1;
            let g_norm_w = reader.read_f32(&format!("{p}.attn.g_norm.weight"))?.1;
            let g_norm_b = reader.read_f32(&format!("{p}.attn.g_norm.bias"))?.1;

            let ffn_x_k = reader.read_f32(&format!("{p}.ffn.x_k"))?.1;
            let ffn_key = reader.read_bf16_u16(&format!("{p}.ffn.key.weight"))?.1;
            let ffn_val = reader.read_bf16_u16(&format!("{p}.ffn.value.weight"))?.1;

            if let Some(ctx) = engine.cuda_context() {
                let gl = GpuG1jLayer {
                    pre_norm_w: pre_norm_w
                        .as_deref()
                        .map(|v| CudaBuf::from_slice(ctx, v))
                        .transpose()
                        .map_err(|e| e.to_string())?,
                    pre_norm_b: pre_norm_b
                        .as_deref()
                        .map(|v| CudaBuf::from_slice(ctx, v))
                        .transpose()
                        .map_err(|e| e.to_string())?,
                    attn_norm_w: CudaBuf::from_slice(ctx, &attn_norm_w)
                        .map_err(|e| e.to_string())?,
                    attn_norm_b: CudaBuf::from_slice(ctx, &attn_norm_b)
                        .map_err(|e| e.to_string())?,
                    ffn_norm_w: CudaBuf::from_slice(ctx, &ffn_norm_w).map_err(|e| e.to_string())?,
                    ffn_norm_b: CudaBuf::from_slice(ctx, &ffn_norm_b).map_err(|e| e.to_string())?,
                    x_r: CudaBuf::from_slice(ctx, &x_r).map_err(|e| e.to_string())?,
                    x_w: CudaBuf::from_slice(ctx, &x_w).map_err(|e| e.to_string())?,
                    x_k: CudaBuf::from_slice(ctx, &x_k).map_err(|e| e.to_string())?,
                    x_v: CudaBuf::from_slice(ctx, &x_v).map_err(|e| e.to_string())?,
                    x_a: CudaBuf::from_slice(ctx, &x_a).map_err(|e| e.to_string())?,
                    x_g: CudaBuf::from_slice(ctx, &x_g).map_err(|e| e.to_string())?,
                    r_proj: CudaBuf::from_slice_u16(ctx, &r_proj).map_err(|e| e.to_string())?,
                    k_proj: CudaBuf::from_slice_u16(ctx, &k_proj).map_err(|e| e.to_string())?,
                    v_proj: CudaBuf::from_slice_u16(ctx, &v_proj).map_err(|e| e.to_string())?,
                    o_proj: CudaBuf::from_slice_u16(ctx, &o_proj).map_err(|e| e.to_string())?,
                    w_lora0: CudaBuf::from_slice_u16(ctx, &w_lora0).map_err(|e| e.to_string())?,
                    w_lora2: CudaBuf::from_slice_u16(ctx, &w_lora2).map_err(|e| e.to_string())?,
                    w_lora2_b: CudaBuf::from_slice(ctx, &w_lora2_b).map_err(|e| e.to_string())?,
                    a_lora0: CudaBuf::from_slice_u16(ctx, &a_lora0).map_err(|e| e.to_string())?,
                    a_lora2: CudaBuf::from_slice_u16(ctx, &a_lora2).map_err(|e| e.to_string())?,
                    a_lora2_b: CudaBuf::from_slice(ctx, &a_lora2_b).map_err(|e| e.to_string())?,
                    v_lora0: v_lora0
                        .as_deref()
                        .map(|v| CudaBuf::from_slice_u16(ctx, v))
                        .transpose()
                        .map_err(|e| e.to_string())?,
                    v_lora2: v_lora2
                        .as_deref()
                        .map(|v| CudaBuf::from_slice_u16(ctx, v))
                        .transpose()
                        .map_err(|e| e.to_string())?,
                    v_lora2_b: v_lora2_b
                        .as_deref()
                        .map(|v| CudaBuf::from_slice(ctx, v))
                        .transpose()
                        .map_err(|e| e.to_string())?,
                    g_lora0: CudaBuf::from_slice_u16(ctx, &g_lora0).map_err(|e| e.to_string())?,
                    g_lora2: CudaBuf::from_slice_u16(ctx, &g_lora2).map_err(|e| e.to_string())?,
                    k_k: CudaBuf::from_slice(ctx, &k_k).map_err(|e| e.to_string())?,
                    k_a: CudaBuf::from_slice(ctx, &k_a).map_err(|e| e.to_string())?,
                    r_k: CudaBuf::from_slice(ctx, &r_k).map_err(|e| e.to_string())?,
                    g_norm_w: CudaBuf::from_slice(ctx, &g_norm_w).map_err(|e| e.to_string())?,
                    g_norm_b: CudaBuf::from_slice(ctx, &g_norm_b).map_err(|e| e.to_string())?,
                    ffn_x_k: CudaBuf::from_slice(ctx, &ffn_x_k).map_err(|e| e.to_string())?,
                    ffn_key: CudaBuf::from_slice_u16(ctx, &ffn_key).map_err(|e| e.to_string())?,
                    ffn_val: CudaBuf::from_slice_u16(ctx, &ffn_val).map_err(|e| e.to_string())?,
                    extra_ffn_experts: Vec::new(),
                };
                gpu_layers.as_mut().unwrap().push(gl);
            } else {
                cpu_layers.as_mut().unwrap().push(CpuG1jLayer {
                    pre_norm_w,
                    pre_norm_b,
                    attn_norm_w,
                    attn_norm_b,
                    ffn_norm_w,
                    ffn_norm_b,
                    x_r,
                    x_w,
                    x_k,
                    x_v,
                    x_a,
                    x_g,
                    r_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                    w_lora0,
                    w_lora2,
                    w_lora2_b,
                    a_lora0,
                    a_lora2,
                    a_lora2_b,
                    v_lora0,
                    v_lora2,
                    v_lora2_b,
                    g_lora0,
                    g_lora2,
                    k_k,
                    k_a,
                    r_k,
                    g_norm_w,
                    g_norm_b,
                    ffn_x_k,
                    ffn_key,
                    ffn_val,
                    extra_ffn_experts: Vec::new(),
                });
            }
        }

        lora_fold_audit.lora_is_inert =
            lora_fold_audit.lora_present && lora_fold_audit.folded_nonzero_pairs == 0;

        let (gpu_embed_bf16, gpu_final_norm_w, gpu_final_norm_b, scratch, embeddings_bf16) =
            if let Some(ctx) = engine.cuda_context() {
                (
                    Some(
                        CudaBuf::from_slice_u16(ctx, &embeddings_bf16)
                            .map_err(|e| e.to_string())?,
                    ),
                    Some(CudaBuf::from_slice(ctx, &final_norm_w).map_err(|e| e.to_string())?),
                    Some(CudaBuf::from_slice(ctx, &final_norm_b).map_err(|e| e.to_string())?),
                    Some(GpuG1jScratch::new(ctx, &config, 512).map_err(|e| e.to_string())?),
                    Vec::new(),
                )
            } else {
                (None, None, None, None, embeddings_bf16)
            };

        Ok(Self {
            config,
            engine: engine.clone(),
            embeddings_bf16,
            final_norm_w,
            final_norm_b,
            cpu_layers,
            gpu_embed_bf16,
            gpu_layers,
            gpu_final_norm_w,
            gpu_final_norm_b,
            gpu_lm_head_bf16: None,
            cpu_lm_head_bf16: None,
            d_lm_hidden: None,
            d_logits: None,
            d_argmax_ids: None,
            scratch,
            lora_fold_audit,
            base_layer_count: num_hidden_layers,
            inserted_layer_indices: Vec::new(),
            last_single_step_rows: 1,
            last_cpu_pre_norm_hidden: Vec::new(),
            last_cpu_post_norm_hidden: Vec::new(),
            has_pre_expert_norm: false,
            last_cpu_pre_expert_norm: Vec::new(),
            last_cpu_batch_post_norm_hidden: Vec::new(),
            active_cpu_batch_slot: None,
        })
    }

    /// Load `lm_head.weight` (`[vocab_size, hidden_size]` BF16) for recurrent `O(1)`-state causal generation.
    pub fn load_lm_head<P: AsRef<Path>>(&mut self, dir: P) -> Result<(), String> {
        let mut reader = ShardedSafeTensors::open_dir(dir.as_ref())?;
        let (shape, lm_head_bf16) = match reader.read_bf16_u16("lm_head.weight") {
            Ok(v) => v,
            Err(_) => reader.read_bf16_u16("model.embeddings.weight")?,
        };
        if shape.len() != 2
            || shape[0] != self.config.vocab_size
            || shape[1] != self.config.hidden_size
        {
            return Err(format!(
                "RWKV7 lm_head.weight shape mismatch: expected [{}, {}], got {:?}",
                self.config.vocab_size, self.config.hidden_size, shape
            ));
        }
        if let Some(ctx) = self.engine.cuda_context()
            && self.gpu_layers.is_some()
        {
            self.gpu_lm_head_bf16 =
                Some(CudaBuf::from_slice_u16(ctx, &lm_head_bf16).map_err(|e| e.to_string())?);
            self.d_lm_hidden =
                Some(CudaBuf::alloc(ctx, self.config.hidden_size).map_err(|e| e.to_string())?);
            self.d_logits =
                Some(CudaBuf::alloc(ctx, self.config.vocab_size).map_err(|e| e.to_string())?);
            self.d_argmax_ids = Some(CudaBuf::alloc_u32(ctx, 16).map_err(|e| e.to_string())?);
            self.cpu_lm_head_bf16 = None;
        } else {
            self.cpu_lm_head_bf16 = Some(lm_head_bf16);
        }
        Ok(())
    }

    pub fn has_lm_head(&self) -> bool {
        self.gpu_lm_head_bf16.is_some() || self.cpu_lm_head_bf16.is_some()
    }

    /// `#149` LoRA folding audit summary (detects inert all-zero `B` tensors cleanly).
    pub fn lora_fold_audit(&self) -> &LoraFoldAudit {
        &self.lora_fold_audit
    }

    /// Returns `true` if a LoRA file was supplied but had zero non-zero `B` tensors folded.
    pub fn lora_is_inert(&self) -> bool {
        self.lora_fold_audit.lora_is_inert
    }

    /// Total physical parameter count of the original un-grown base model (including `lm_head` if loaded).
    pub fn base_param_count(&self) -> usize {
        let c = self.config.hidden_size;
        let v = self.config.vocab_size;
        let mut total = v * c + 2 * c;
        if self.has_lm_head() {
            total += v * c;
        }
        for l in 0..self.base_layer_count {
            total += rwkv7_layer_param_count(&self.config, l == 0, l > 0);
        }
        total
    }

    /// Total physical parameter count currently resident in the model (including inserted layers and spawned experts).
    pub fn total_param_count(&self) -> usize {
        let c = self.config.hidden_size;
        let v = self.config.vocab_size;
        let mut total = v * c + 2 * c;
        if self.has_lm_head() {
            total += v * c;
        }
        if let Some(layers) = &self.gpu_layers {
            for layer in layers {
                total += rwkv7_layer_param_count(
                    &self.config,
                    layer.pre_norm_w.is_some(),
                    layer.v_lora0.is_some(),
                );
                for exp in &layer.extra_ffn_experts {
                    total += sparse_expert_param_count(c, exp.hidden_dim);
                }
            }
        } else if let Some(layers) = &self.cpu_layers {
            for layer in layers {
                total += rwkv7_layer_param_count(
                    &self.config,
                    layer.pre_norm_w.is_some(),
                    layer.v_lora0.is_some(),
                );
                for exp in &layer.extra_ffn_experts {
                    total += sparse_expert_param_count(c, exp.hidden_dim);
                }
            }
        }
        total
    }

    /// Net physical parameters added by growth operators (`insert_identity_layer` + `spawn_channel_mix_expert`).
    pub fn grown_param_count(&self) -> usize {
        self.total_param_count()
            .saturating_sub(self.base_param_count())
    }

    /// Total number of spawned sparse `channel_mix` experts across all layers.
    pub fn total_spawned_experts(&self) -> usize {
        if let Some(layers) = &self.gpu_layers {
            layers.iter().map(|l| l.extra_ffn_experts.len()).sum()
        } else if let Some(layers) = &self.cpu_layers {
            layers.iter().map(|l| l.extra_ffn_experts.len()).sum()
        } else {
            0
        }
    }

    /// Indices where identity layers were inserted.
    pub fn inserted_layer_indices(&self) -> &[usize] {
        &self.inserted_layer_indices
    }

    /// Exact function-preserving growth operator (a): spawn a sparse `channel_mix` expert
    /// (`E -> E + 1`) on `layer_idx` with deterministic non-zero `key_bf16`, `router_w = 0`,
    /// `router_bias = 0`, and **all-zero `val_bf16`** so `max_abs_logit_diff == 0.0` bit-for-bit at birth.
    ///
    /// Returns the newly spawned expert index within `layer.extra_ffn_experts`.
    pub fn spawn_channel_mix_expert(
        &mut self,
        layer_idx: usize,
        expert_hidden_dim: usize,
        seed: u64,
    ) -> Result<usize, String> {
        let n_layers = self.config.num_hidden_layers;
        if layer_idx >= n_layers {
            return Err(format!(
                "spawn_channel_mix_expert layer_idx {layer_idx} out of bounds for {n_layers} layers"
            ));
        }
        if expert_hidden_dim == 0
            || expert_hidden_dim > self.config.intermediate_size
            || !expert_hidden_dim.is_multiple_of(8)
        {
            return Err(format!(
                "expert_hidden_dim must be in 8..={} and divisible by 8, got {expert_hidden_dim}",
                self.config.intermediate_size
            ));
        }
        let c = self.config.hidden_size;
        let router_w = vec![0.0_f32; c];
        let router_bias = 0.0_f32;
        // Unit-variance deterministic non-zero key projection; zero-init value projection guarantees 0.0 birth drift.
        let scale = (1.0_f64 / (c as f64).sqrt()) as f32;
        let mut s = seed ^ ((layer_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) ^ 0x517C_C1B7_2722_0A95;
        let mut key_bf16 = Vec::with_capacity(expert_hidden_dim * c);
        for _ in 0..(expert_hidden_dim * c) {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = (((s >> 40) as f32) / ((1u32 << 24) as f32)) * 2.0 - 1.0;
            key_bf16.push(f32_to_bf16_rne(u * scale));
        }
        let val_bf16 = vec![0u16; c * expert_hidden_dim];

        if let (Some(ctx), Some(layers)) = (self.engine.cuda_context(), self.gpu_layers.as_mut()) {
            let exp = GpuSparseExpert {
                hidden_dim: expert_hidden_dim,
                router_w: CudaBuf::from_slice(ctx, &router_w).map_err(|e| e.to_string())?,
                router_bias,
                locked_gate_override: None,
                locked_batch_gates: None,
                key_bf16: CudaBuf::from_slice_u16(ctx, &key_bf16).map_err(|e| e.to_string())?,
                val_bf16: CudaBuf::from_slice_u16(ctx, &val_bf16).map_err(|e| e.to_string())?,
            };
            layers[layer_idx].extra_ffn_experts.push(exp);
            Ok(layers[layer_idx].extra_ffn_experts.len() - 1)
        } else if let Some(layers) = self.cpu_layers.as_mut() {
            layers[layer_idx].extra_ffn_experts.push(CpuSparseExpert {
                hidden_dim: expert_hidden_dim,
                router_w,
                router_bias,
                locked_gate_override: None,
                locked_batch_gates: None,
                key_bf16,
                val_bf16,
            });
            Ok(layers[layer_idx].extra_ffn_experts.len() - 1)
        } else {
            Err("no GPU or CPU layers initialized".to_string())
        }
    }

    /// Set or clear a prompt-locked scalar gate override (`locked_gate_override`) on a spawned
    /// sparse `channel_mix` expert. When `Some(g)`, forward passes apply constant gate `g`
    /// instead of re-evaluating `sigmoid(dot(norm, router_w) + router_bias)` per token.
    pub fn set_expert_locked_gate(
        &mut self,
        layer_idx: usize,
        expert_idx: usize,
        locked_gate: Option<f32>,
    ) -> Result<(), String> {
        if let Some(layers) = self.gpu_layers.as_mut() {
            let exp = layers
                .get_mut(layer_idx)
                .and_then(|l| l.extra_ffn_experts.get_mut(expert_idx))
                .ok_or_else(|| format!("expert ({layer_idx}, {expert_idx}) not found"))?;
            exp.locked_gate_override = locked_gate;
            exp.locked_batch_gates = None;
            Ok(())
        } else if let Some(layers) = self.cpu_layers.as_mut() {
            let exp = layers
                .get_mut(layer_idx)
                .and_then(|l| l.extra_ffn_experts.get_mut(expert_idx))
                .ok_or_else(|| format!("expert ({layer_idx}, {expert_idx}) not found"))?;
            exp.locked_gate_override = locked_gate;
            exp.locked_batch_gates = None;
            Ok(())
        } else {
            Err("no GPU or CPU layers initialized".to_string())
        }
    }

    /// Read the current scalar `locked_gate_override` for `(layer_idx, expert_idx)`.
    pub fn expert_locked_gate(
        &self,
        layer_idx: usize,
        expert_idx: usize,
    ) -> Result<Option<f32>, String> {
        if let Some(layers) = &self.gpu_layers {
            let exp = layers
                .get(layer_idx)
                .and_then(|l| l.extra_ffn_experts.get(expert_idx))
                .ok_or_else(|| format!("expert ({layer_idx}, {expert_idx}) not found"))?;
            Ok(exp.locked_gate_override)
        } else if let Some(layers) = &self.cpu_layers {
            let exp = layers
                .get(layer_idx)
                .and_then(|l| l.extra_ffn_experts.get(expert_idx))
                .ok_or_else(|| format!("expert ({layer_idx}, {expert_idx}) not found"))?;
            Ok(exp.locked_gate_override)
        } else {
            Err("no GPU or CPU layers initialized".to_string())
        }
    }

    /// Set or clear per-batch-slot prompt-locked gates (`[B]`) on a spawned sparse expert
    /// for exact batched autoregressive decoding with prompt-locked gating.
    pub fn set_expert_locked_batch_gates(
        &mut self,
        layer_idx: usize,
        expert_idx: usize,
        locked_gates: Option<&[f32]>,
    ) -> Result<(), String> {
        if let (Some(ctx), Some(layers)) = (self.engine.cuda_context(), self.gpu_layers.as_mut()) {
            let exp = layers
                .get_mut(layer_idx)
                .and_then(|l| l.extra_ffn_experts.get_mut(expert_idx))
                .ok_or_else(|| format!("expert ({layer_idx}, {expert_idx}) not found"))?;
            exp.locked_batch_gates = match locked_gates {
                Some(g) if !g.is_empty() => {
                    Some(CudaBuf::from_slice(ctx, g).map_err(|e| e.to_string())?)
                }
                _ => None,
            };
            if locked_gates.is_some() {
                exp.locked_gate_override = None;
            }
            Ok(())
        } else if let Some(layers) = self.cpu_layers.as_mut() {
            let exp = layers
                .get_mut(layer_idx)
                .and_then(|l| l.extra_ffn_experts.get_mut(expert_idx))
                .ok_or_else(|| format!("expert ({layer_idx}, {expert_idx}) not found"))?;
            exp.locked_batch_gates = match locked_gates {
                Some(g) if !g.is_empty() => Some(g.to_vec()),
                _ => None,
            };
            if locked_gates.is_some() {
                exp.locked_gate_override = None;
            }
            Ok(())
        } else {
            Err("no GPU or CPU layers initialized".to_string())
        }
    }

    /// Clear all scalar and batched prompt-locked gate overrides across every layer and expert.
    pub fn clear_all_expert_locked_gates(&mut self) {
        if let Some(layers) = self.gpu_layers.as_mut() {
            for layer in layers {
                for exp in &mut layer.extra_ffn_experts {
                    exp.locked_gate_override = None;
                    exp.locked_batch_gates = None;
                }
            }
        }
        if let Some(layers) = self.cpu_layers.as_mut() {
            for layer in layers {
                for exp in &mut layer.extra_ffn_experts {
                    exp.locked_gate_override = None;
                    exp.locked_batch_gates = None;
                }
            }
        }
    }

    /// Update the weights of a previously spawned sparse `channel_mix` expert on GPU or CPU.
    pub fn update_channel_mix_expert(
        &mut self,
        layer_idx: usize,
        expert_idx: usize,
        router_w: &[f32],
        router_bias: f32,
        key_bf16: Option<&[u16]>,
        val_bf16: &[u16],
    ) -> Result<(), String> {
        let c = self.config.hidden_size;
        if router_w.len() != c {
            return Err(format!(
                "router_w length {} != hidden_size {c}",
                router_w.len()
            ));
        }
        if let Some(layers) = self.gpu_layers.as_mut() {
            let layer = layers
                .get_mut(layer_idx)
                .ok_or_else(|| format!("layer_idx {layer_idx} out of bounds"))?;
            let exp = layer
                .extra_ffn_experts
                .get_mut(expert_idx)
                .ok_or_else(|| format!("expert_idx {expert_idx} out of bounds"))?;
            let expected = c * exp.hidden_dim;
            if val_bf16.len() != expected {
                return Err(format!(
                    "val_bf16 length {} != {expected}",
                    val_bf16.len()
                ));
            }
            if let Some(k) = key_bf16 {
                if k.len() != expected {
                    return Err(format!("key_bf16 length {} != {expected}", k.len()));
                }
                exp.key_bf16
                    .copy_from_host_u16_offset(0, k)
                    .map_err(|e| e.to_string())?;
            }
            exp.router_w
                .copy_from_host(router_w)
                .map_err(|e| e.to_string())?;
            exp.router_bias = router_bias;
            exp.val_bf16
                .copy_from_host_u16_offset(0, val_bf16)
                .map_err(|e| e.to_string())?;
            Ok(())
        } else if let Some(layers) = self.cpu_layers.as_mut() {
            let layer = layers
                .get_mut(layer_idx)
                .ok_or_else(|| format!("layer_idx {layer_idx} out of bounds"))?;
            let exp = layer
                .extra_ffn_experts
                .get_mut(expert_idx)
                .ok_or_else(|| format!("expert_idx {expert_idx} out of bounds"))?;
            let expected = c * exp.hidden_dim;
            if val_bf16.len() != expected {
                return Err(format!(
                    "val_bf16 length {} != {expected}",
                    val_bf16.len()
                ));
            }
            if let Some(k) = key_bf16 {
                if k.len() != expected {
                    return Err(format!("key_bf16 length {} != {expected}", k.len()));
                }
                exp.key_bf16.copy_from_slice(k);
            }
            exp.router_w.copy_from_slice(router_w);
            exp.router_bias = router_bias;
            exp.val_bf16.copy_from_slice(val_bf16);
            Ok(())
        } else {
            Err("no GPU or CPU layers initialized".to_string())
        }
    }

    /// Frobenius norm of a spawned sparse expert's `val_bf16` tensor (`0.0` at birth, `> 0.0` when active).
    pub fn expert_val_frobenius_norm(
        &self,
        layer_idx: usize,
        expert_idx: usize,
    ) -> Result<f64, String> {
        let c = self.config.hidden_size;
        if let Some(layers) = &self.gpu_layers {
            let exp = layers
                .get(layer_idx)
                .and_then(|l| l.extra_ffn_experts.get(expert_idx))
                .ok_or_else(|| format!("expert ({layer_idx}, {expert_idx}) not found"))?;
            let mut host = vec![0u16; c * exp.hidden_dim];
            exp.val_bf16
                .copy_to_host_u16_offset(0, &mut host)
                .map_err(|e| e.to_string())?;
            let sq: f64 = host
                .iter()
                .map(|&b| {
                    let v = bf16_to_f32_scalar(b) as f64;
                    v * v
                })
                .sum();
            Ok(sq.sqrt())
        } else if let Some(layers) = &self.cpu_layers {
            let exp = layers
                .get(layer_idx)
                .and_then(|l| l.extra_ffn_experts.get(expert_idx))
                .ok_or_else(|| format!("expert ({layer_idx}, {expert_idx}) not found"))?;
            let sq: f64 = exp
                .val_bf16
                .iter()
                .map(|&b| {
                    let v = bf16_to_f32_scalar(b) as f64;
                    v * v
                })
                .sum();
            Ok(sq.sqrt())
        } else {
            Err("no layers initialized".to_string())
        }
    }

    /// Exact function-preserving growth operator (b): insert a real identity-initialized
    /// `GpuG1jLayer` / `CpuG1jLayer` at `at_idx` (`1 <= at_idx <= num_layers`), growing depth
    /// `L -> L + 1` with zero-init `o_proj` and `ffn_val` so `h_{l+1} == h_l` and
    /// `max_abs_logit_diff == 0.0` bit-for-bit at birth!
    ///
    /// Note: `at_idx >= 1` preserves layer 0's `pre_norm` and `v_first` anchor intact.
    pub fn insert_identity_layer(&mut self, at_idx: usize) -> Result<(), String> {
        let n_layers = self.config.num_hidden_layers;
        if at_idx == 0 || at_idx > n_layers {
            return Err(format!(
                "insert_identity_layer requires 1 <= at_idx <= {n_layers} (layer 0 owns pre_norm & v_first), got {at_idx}"
            ));
        }
        let c = self.config.hidden_size;
        let ffn = self.config.intermediate_size;
        let wr = self.config.decay_low_rank_dim;
        let ar = self.config.a_low_rank_dim;
        let vr = self.config.v_low_rank_dim;
        let gr = self.config.gate_low_rank_dim;

        let ones_c = vec![1.0_f32; c];
        let zeros_c = vec![0.0_f32; c];
        let zeros_cc = vec![0u16; c * c];
        let zeros_w0 = vec![0u16; wr * c];
        let zeros_w2 = vec![0u16; c * wr];
        let zeros_a0 = vec![0u16; ar * c];
        let zeros_a2 = vec![0u16; c * ar];
        let zeros_v0 = vec![0u16; vr * c];
        let zeros_v2 = vec![0u16; c * vr];
        let zeros_g0 = vec![0u16; gr * c];
        let zeros_g2 = vec![0u16; c * gr];
        let zeros_ffn_key = vec![0u16; ffn * c];
        let zeros_ffn_val = vec![0u16; c * ffn];

        if let (Some(ctx), Some(layers)) = (self.engine.cuda_context(), self.gpu_layers.as_mut()) {
            let gl = GpuG1jLayer {
                pre_norm_w: None,
                pre_norm_b: None,
                attn_norm_w: CudaBuf::from_slice(ctx, &ones_c).map_err(|e| e.to_string())?,
                attn_norm_b: CudaBuf::from_slice(ctx, &zeros_c).map_err(|e| e.to_string())?,
                ffn_norm_w: CudaBuf::from_slice(ctx, &ones_c).map_err(|e| e.to_string())?,
                ffn_norm_b: CudaBuf::from_slice(ctx, &zeros_c).map_err(|e| e.to_string())?,
                x_r: CudaBuf::from_slice(ctx, &zeros_c).map_err(|e| e.to_string())?,
                x_w: CudaBuf::from_slice(ctx, &zeros_c).map_err(|e| e.to_string())?,
                x_k: CudaBuf::from_slice(ctx, &zeros_c).map_err(|e| e.to_string())?,
                x_v: CudaBuf::from_slice(ctx, &zeros_c).map_err(|e| e.to_string())?,
                x_a: CudaBuf::from_slice(ctx, &zeros_c).map_err(|e| e.to_string())?,
                x_g: CudaBuf::from_slice(ctx, &zeros_c).map_err(|e| e.to_string())?,
                r_proj: CudaBuf::from_slice_u16(ctx, &zeros_cc).map_err(|e| e.to_string())?,
                k_proj: CudaBuf::from_slice_u16(ctx, &zeros_cc).map_err(|e| e.to_string())?,
                v_proj: CudaBuf::from_slice_u16(ctx, &zeros_cc).map_err(|e| e.to_string())?,
                o_proj: CudaBuf::from_slice_u16(ctx, &zeros_cc).map_err(|e| e.to_string())?,
                w_lora0: CudaBuf::from_slice_u16(ctx, &zeros_w0).map_err(|e| e.to_string())?,
                w_lora2: CudaBuf::from_slice_u16(ctx, &zeros_w2).map_err(|e| e.to_string())?,
                w_lora2_b: CudaBuf::from_slice(ctx, &zeros_c).map_err(|e| e.to_string())?,
                a_lora0: CudaBuf::from_slice_u16(ctx, &zeros_a0).map_err(|e| e.to_string())?,
                a_lora2: CudaBuf::from_slice_u16(ctx, &zeros_a2).map_err(|e| e.to_string())?,
                a_lora2_b: CudaBuf::from_slice(ctx, &zeros_c).map_err(|e| e.to_string())?,
                v_lora0: Some(CudaBuf::from_slice_u16(ctx, &zeros_v0).map_err(|e| e.to_string())?),
                v_lora2: Some(CudaBuf::from_slice_u16(ctx, &zeros_v2).map_err(|e| e.to_string())?),
                v_lora2_b: Some(CudaBuf::from_slice(ctx, &zeros_c).map_err(|e| e.to_string())?),
                g_lora0: CudaBuf::from_slice_u16(ctx, &zeros_g0).map_err(|e| e.to_string())?,
                g_lora2: CudaBuf::from_slice_u16(ctx, &zeros_g2).map_err(|e| e.to_string())?,
                k_k: CudaBuf::from_slice(ctx, &ones_c).map_err(|e| e.to_string())?,
                k_a: CudaBuf::from_slice(ctx, &zeros_c).map_err(|e| e.to_string())?,
                r_k: CudaBuf::from_slice(ctx, &zeros_c).map_err(|e| e.to_string())?,
                g_norm_w: CudaBuf::from_slice(ctx, &ones_c).map_err(|e| e.to_string())?,
                g_norm_b: CudaBuf::from_slice(ctx, &zeros_c).map_err(|e| e.to_string())?,
                ffn_x_k: CudaBuf::from_slice(ctx, &zeros_c).map_err(|e| e.to_string())?,
                ffn_key: CudaBuf::from_slice_u16(ctx, &zeros_ffn_key).map_err(|e| e.to_string())?,
                ffn_val: CudaBuf::from_slice_u16(ctx, &zeros_ffn_val).map_err(|e| e.to_string())?,
                extra_ffn_experts: Vec::new(),
            };
            layers.insert(at_idx, gl);
            self.config.num_hidden_layers += 1;
            let cap_t = self.scratch.as_ref().map_or(512, |s| s.cap_t);
            self.scratch =
                Some(GpuG1jScratch::new(ctx, &self.config, cap_t).map_err(|e| e.to_string())?);
        } else if let Some(layers) = self.cpu_layers.as_mut() {
            layers.insert(
                at_idx,
                CpuG1jLayer {
                    pre_norm_w: None,
                    pre_norm_b: None,
                    attn_norm_w: ones_c.clone(),
                    attn_norm_b: zeros_c.clone(),
                    ffn_norm_w: ones_c.clone(),
                    ffn_norm_b: zeros_c.clone(),
                    x_r: zeros_c.clone(),
                    x_w: zeros_c.clone(),
                    x_k: zeros_c.clone(),
                    x_v: zeros_c.clone(),
                    x_a: zeros_c.clone(),
                    x_g: zeros_c.clone(),
                    r_proj: zeros_cc.clone(),
                    k_proj: zeros_cc.clone(),
                    v_proj: zeros_cc.clone(),
                    o_proj: zeros_cc,
                    w_lora0: zeros_w0,
                    w_lora2: zeros_w2,
                    w_lora2_b: zeros_c.clone(),
                    a_lora0: zeros_a0,
                    a_lora2: zeros_a2,
                    a_lora2_b: zeros_c.clone(),
                    v_lora0: Some(zeros_v0),
                    v_lora2: Some(zeros_v2),
                    v_lora2_b: Some(zeros_c.clone()),
                    g_lora0: zeros_g0,
                    g_lora2: zeros_g2,
                    k_k: ones_c.clone(),
                    k_a: zeros_c.clone(),
                    r_k: zeros_c.clone(),
                    g_norm_w: ones_c,
                    g_norm_b: zeros_c.clone(),
                    ffn_x_k: zeros_c,
                    ffn_key: zeros_ffn_key,
                    ffn_val: zeros_ffn_val,
                    extra_ffn_experts: Vec::new(),
                },
            );
            self.config.num_hidden_layers += 1;
        } else {
            return Err("no GPU or CPU layers initialized".to_string());
        }
        self.inserted_layer_indices.push(at_idx);
        Ok(())
    }

    /// Extend an existing `GpuRwkv7G1jBatchState` by inserting a zero-initialized layer at `at_idx`,
    /// keeping live recurrent states valid across [`Self::insert_identity_layer`].
    pub fn extend_gpu_batch_state_insert_layer(
        &self,
        state: &mut GpuRwkv7G1jBatchState,
        at_idx: usize,
    ) -> Result<(), CudaError> {
        let old_layers = state.num_layers;
        if at_idx > old_layers {
            return Err(CudaError::BufferMismatch {
                expected: old_layers,
                actual: at_idx,
            });
        }
        let new_layers = old_layers + 1;
        let b = state.batch;
        let c = state.hidden_size;
        let wkv_len = state.wkv_len();

        if let (Some(ctx), Some(old_att), Some(old_ffn), Some(old_wkv)) = (
            self.engine.cuda_context(),
            state.d_att_shift.as_ref(),
            state.d_ffn_shift.as_ref(),
            state.d_wkv_state.as_ref(),
        ) {
            let shift_per_layer = b * c;
            let wkv_per_layer = b * wkv_len;
            let mut new_att = CudaBuf::alloc(ctx, new_layers * shift_per_layer)?;
            let mut new_ffn = CudaBuf::alloc(ctx, new_layers * shift_per_layer)?;
            let mut new_wkv = CudaBuf::alloc(ctx, new_layers * wkv_per_layer)?;
            launch_fill_zero_f32(ctx, &mut new_att, new_layers * shift_per_layer)?;
            launch_fill_zero_f32(ctx, &mut new_ffn, new_layers * shift_per_layer)?;
            launch_fill_zero_f32(ctx, &mut new_wkv, new_layers * wkv_per_layer)?;

            if at_idx > 0 {
                new_att.copy_from_device_range(0, old_att, 0, at_idx * shift_per_layer)?;
                new_ffn.copy_from_device_range(0, old_ffn, 0, at_idx * shift_per_layer)?;
                new_wkv.copy_from_device_range(0, old_wkv, 0, at_idx * wkv_per_layer)?;
            }
            let tail_layers = old_layers - at_idx;
            if tail_layers > 0 {
                new_att.copy_from_device_range(
                    (at_idx + 1) * shift_per_layer,
                    old_att,
                    at_idx * shift_per_layer,
                    tail_layers * shift_per_layer,
                )?;
                new_ffn.copy_from_device_range(
                    (at_idx + 1) * shift_per_layer,
                    old_ffn,
                    at_idx * shift_per_layer,
                    tail_layers * shift_per_layer,
                )?;
                new_wkv.copy_from_device_range(
                    (at_idx + 1) * wkv_per_layer,
                    old_wkv,
                    at_idx * wkv_per_layer,
                    tail_layers * wkv_per_layer,
                )?;
            }
            state.d_att_shift = Some(new_att);
            state.d_ffn_shift = Some(new_ffn);
            state.d_wkv_state = Some(new_wkv);
            state.num_layers = new_layers;
        } else if let Some(cpu_states) = state.cpu_states.as_mut() {
            for st in cpu_states.iter_mut() {
                st.insert_zero_layer(at_idx)
                    .map_err(CudaError::Unavailable)?;
            }
            state.num_layers = new_layers;
        }
        Ok(())
    }

    /// Borrow `(final_norm_w, final_norm_b)` (`[hidden_size]`).
    pub fn final_norm_weights(&self) -> (&[f32], &[f32]) {
        (&self.final_norm_w, &self.final_norm_b)
    }

    /// Read a single row `token_id` (`[hidden_size]` f32) from `lm_head.weight` (GPU or CPU).
    pub fn lm_head_row_f32(&self, token_id: u32) -> Result<Vec<f32>, String> {
        let idx = token_id as usize;
        let c = self.config.hidden_size;
        if idx >= self.config.vocab_size {
            return Err(format!(
                "token_id {token_id} out of vocab range {}",
                self.config.vocab_size
            ));
        }
        let mut row_u16 = vec![0u16; c];
        if let Some(gpu_lm) = &self.gpu_lm_head_bf16 {
            gpu_lm
                .copy_to_host_u16_offset(idx * c, &mut row_u16)
                .map_err(|e| e.to_string())?;
        } else if let Some(cpu_lm) = &self.cpu_lm_head_bf16 {
            row_u16.copy_from_slice(&cpu_lm[idx * c..(idx + 1) * c]);
        } else {
            return Err("lm_head not loaded".to_string());
        }
        Ok(row_u16.into_iter().map(bf16_to_f32_scalar).collect())
    }

    /// Apply sparse-row BF16 deltas `lm_head[tok, :] += delta[:]` for sleep consolidation,
    /// returning the exact Frobenius norm of the post-quantization BF16 weight delta.
    pub fn apply_lm_head_rows_delta_bf16(
        &mut self,
        row_deltas: &[(u32, Vec<f32>)],
    ) -> Result<f64, String> {
        let c = self.config.hidden_size;
        let mut total_delta_sq = 0.0_f64;
        for (tok, delta) in row_deltas {
            let idx = *tok as usize;
            if idx >= self.config.vocab_size {
                return Err(format!("token_id {tok} out of vocab range"));
            }
            if delta.len() != c {
                return Err(format!("delta len {} != hidden_size {c}", delta.len()));
            }
            let mut row_u16 = vec![0u16; c];
            if let Some(gpu_lm) = &self.gpu_lm_head_bf16 {
                gpu_lm
                    .copy_to_host_u16_offset(idx * c, &mut row_u16)
                    .map_err(|e| e.to_string())?;
                for j in 0..c {
                    let old_v = bf16_to_f32_scalar(row_u16[j]);
                    let new_u16 = f32_to_bf16_rne(old_v + delta[j]);
                    let new_v = bf16_to_f32_scalar(new_u16);
                    let diff = (new_v - old_v) as f64;
                    total_delta_sq += diff * diff;
                    row_u16[j] = new_u16;
                }
                gpu_lm
                    .copy_from_host_u16_offset(idx * c, &row_u16)
                    .map_err(|e| e.to_string())?;
            } else if let Some(cpu_lm) = self.cpu_lm_head_bf16.as_mut() {
                let slice = &mut cpu_lm[idx * c..(idx + 1) * c];
                for j in 0..c {
                    let old_v = bf16_to_f32_scalar(slice[j]);
                    let new_u16 = f32_to_bf16_rne(old_v + delta[j]);
                    let new_v = bf16_to_f32_scalar(new_u16);
                    let diff = (new_v - old_v) as f64;
                    total_delta_sq += diff * diff;
                    slice[j] = new_u16;
                }
            } else {
                return Err("lm_head not loaded".to_string());
            }
        }
        Ok(total_delta_sq.sqrt())
    }

    /// Borrow the underlying [`SwarmGpuEngine`].
    pub fn engine(&self) -> &SwarmGpuEngine {
        &self.engine
    }

    /// Snapshot BF16 weights of layers `layer_start..=layer_end` (`o_proj`, `ffn_key`, `ffn_val`)
    /// plus `lm_head` (if loaded) for instant zero-disk-I/O rollback between experiment arms.
    pub fn snapshot_upper_weights(
        &self,
        layer_start: usize,
        layer_end: usize,
    ) -> Result<UpperWeightsSnapshot, String> {
        let nl = self.config.num_hidden_layers;
        if layer_start > layer_end || layer_end >= nl {
            return Err(format!(
                "invalid layer range {layer_start}..={layer_end} for {nl}-layer model"
            ));
        }
        let mut layers = Vec::with_capacity(layer_end - layer_start + 1);
        for l in layer_start..=layer_end {
            layers.push(LayerUpperSnapshot {
                layer: l,
                o_proj: self.read_layer_bf16(l, "o_proj")?,
                ffn_key: self.read_layer_bf16(l, "ffn_key")?,
                ffn_val: self.read_layer_bf16(l, "ffn_val")?,
            });
        }
        let lm_head = if self.has_lm_head() {
            Some(self.read_lm_head_bf16()?)
        } else {
            None
        };
        Ok(UpperWeightsSnapshot {
            layer_start,
            layer_end,
            layers,
            lm_head,
        })
    }

    /// Restore BF16 weights previously captured with [`Self::snapshot_upper_weights`].
    pub fn restore_upper_weights(&mut self, snap: &UpperWeightsSnapshot) -> Result<(), String> {
        for ls in &snap.layers {
            self.write_layer_bf16(ls.layer, "o_proj", &ls.o_proj)?;
            self.write_layer_bf16(ls.layer, "ffn_key", &ls.ffn_key)?;
            self.write_layer_bf16(ls.layer, "ffn_val", &ls.ffn_val)?;
        }
        if let Some(lm) = &snap.lm_head {
            self.write_lm_head_bf16(lm)?;
        }
        Ok(())
    }

    /// Export a standard HuggingFace-compatible merged BF16 `model.safetensors` directory from the
    /// live in-memory weights (streaming untouched base tensors from `base_dir/model.safetensors`
    /// and splicing in updated `o_proj`, `ffn.key`, `ffn.value`, and `lm_head` BF16 tensors).
    /// Returns the SHA-256 hex digest of the written `out_dir/model.safetensors`.
    pub fn save_merged_safetensors_dir(
        &self,
        base_dir: &Path,
        out_dir: &Path,
    ) -> Result<String, String> {
        use std::io::Write;

        std::fs::create_dir_all(out_dir)
            .map_err(|e| format!("create merged safetensors dir {}: {e}", out_dir.display()))?;
        for meta_file in [
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "generation_config.json",
            "chat_template.jinja",
        ] {
            let src = base_dir.join(meta_file);
            if src.is_file() {
                std::fs::copy(&src, out_dir.join(meta_file))
                    .map_err(|e| format!("copy {meta_file}: {e}"))?;
            }
        }

        let base_st = base_dir.join("model.safetensors");
        let mut src_file = File::open(&base_st)
            .map_err(|e| format!("open base {}: {e}", base_st.display()))?;
        let mut len_buf = [0u8; 8];
        src_file
            .read_exact(&mut len_buf)
            .map_err(|e| format!("read safetensors header len: {e}"))?;
        let header_len = u64::from_le_bytes(len_buf) as usize;
        let mut hbytes = vec![0u8; header_len];
        src_file
            .read_exact(&mut hbytes)
            .map_err(|e| format!("read safetensors header: {e}"))?;
        let hval: serde_json::Value = serde_json::from_slice(&hbytes)
            .map_err(|e| format!("parse safetensors header: {e}"))?;
        let header = hval
            .as_object()
            .ok_or_else(|| "safetensors header not an object".to_string())?;
        let data_base = (8 + header_len) as u64;

        // Collect tensor names sorted by original offset so we stream cleanly.
        let mut tensor_entries: Vec<(String, String, Vec<usize>, u64, u64)> = Vec::new();
        let mut metadata_opt: Option<serde_json::Value> = None;
        for (k, v) in header {
            if k == "__metadata__" {
                metadata_opt = Some(v.clone());
                continue;
            }
            let dtype = v["dtype"]
                .as_str()
                .ok_or_else(|| format!("tensor {k} missing dtype"))?
                .to_string();
            let shape: Vec<usize> = v["shape"]
                .as_array()
                .ok_or_else(|| format!("tensor {k} missing shape"))?
                .iter()
                .map(|x| x.as_u64().unwrap_or(0) as usize)
                .collect();
            let offs = v["data_offsets"]
                .as_array()
                .ok_or_else(|| format!("tensor {k} missing data_offsets"))?;
            let s0 = offs[0].as_u64().unwrap_or(0);
            let s1 = offs[1].as_u64().unwrap_or(0);
            tensor_entries.push((k.clone(), dtype, shape, s0, s1));
        }
        tensor_entries.sort_by_key(|e| e.3);

        // Build replacement map for updated BF16 tensors.
        let mut overrides: HashMap<String, Vec<u16>> = HashMap::new();
        for l in 0..self.config.num_hidden_layers {
            overrides.insert(
                format!("model.layers.{l}.attn.o_proj.weight"),
                self.read_layer_bf16(l, "o_proj")?,
            );
            overrides.insert(
                format!("model.layers.{l}.ffn.key.weight"),
                self.read_layer_bf16(l, "ffn_key")?,
            );
            overrides.insert(
                format!("model.layers.{l}.ffn.value.weight"),
                self.read_layer_bf16(l, "ffn_val")?,
            );
        }
        if self.has_lm_head() {
            overrides.insert("lm_head.weight".to_string(), self.read_lm_head_bf16()?);
        }

        // Recompute output header with exact byte offsets.
        let mut out_header = serde_json::Map::new();
        if let Some(meta) = metadata_opt {
            out_header.insert("__metadata__".to_string(), meta);
        }
        let mut cur_off = 0u64;
        for (name, dtype, shape, s0, s1) in &tensor_entries {
            let byte_len = if let Some(u16s) = overrides.get(name) {
                (u16s.len() * 2) as u64
            } else {
                *s1 - *s0
            };
            let out_dtype = if overrides.contains_key(name) {
                "BF16"
            } else {
                dtype.as_str()
            };
            out_header.insert(
                name.clone(),
                serde_json::json!({
                    "dtype": out_dtype,
                    "shape": shape,
                    "data_offsets": [cur_off, cur_off + byte_len],
                }),
            );
            cur_off += byte_len;
        }
        let out_header_bytes = serde_json::to_vec(&serde_json::Value::Object(out_header))
            .map_err(|e| format!("serialize output safetensors header: {e}"))?;

        let out_path = out_dir.join("model.safetensors");
        let mut out_file = std::io::BufWriter::new(
            File::create(&out_path)
                .map_err(|e| format!("create {}: {e}", out_path.display()))?,
        );
        let mut hasher = Sha256::new();

        let hlen_le = (out_header_bytes.len() as u64).to_le_bytes();
        out_file
            .write_all(&hlen_le)
            .map_err(|e| format!("write header len: {e}"))?;
        hasher.update(hlen_le);
        out_file
            .write_all(&out_header_bytes)
            .map_err(|e| format!("write header: {e}"))?;
        hasher.update(&out_header_bytes);

        let mut raw_buf = Vec::new();
        for (name, _dtype, _shape, s0, s1) in &tensor_entries {
            if let Some(u16s) = overrides.get(name) {
                let mut bytes = Vec::with_capacity(u16s.len() * 2);
                for &v in u16s {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
                out_file
                    .write_all(&bytes)
                    .map_err(|e| format!("write override tensor {name}: {e}"))?;
                hasher.update(&bytes);
            } else {
                let byte_len = (*s1 - *s0) as usize;
                raw_buf.resize(byte_len, 0u8);
                src_file
                    .seek(SeekFrom::Start(data_base + *s0))
                    .map_err(|e| format!("seek base tensor {name}: {e}"))?;
                src_file
                    .read_exact(&mut raw_buf)
                    .map_err(|e| format!("read base tensor {name}: {e}"))?;
                out_file
                    .write_all(&raw_buf)
                    .map_err(|e| format!("write base tensor {name}: {e}"))?;
                hasher.update(&raw_buf);
            }
        }
        out_file
            .flush()
            .map_err(|e| format!("flush merged safetensors: {e}"))?;
        Ok(format!("{:x}", hasher.finalize()))
    }

    pub(crate) fn gpu_layers_ref(&self) -> Option<&[GpuG1jLayer]> {
        self.gpu_layers.as_deref()
    }

    pub(crate) fn cpu_layers_ref(&self) -> Option<&[CpuG1jLayer]> {
        self.cpu_layers.as_deref()
    }

    pub(crate) fn gpu_lm_head_ref(&self) -> Option<&CudaBuf<u16>> {
        self.gpu_lm_head_bf16.as_ref()
    }

    pub(crate) fn cpu_lm_head_ref(&self) -> Option<&[u16]> {
        self.cpu_lm_head_bf16.as_deref()
    }

    pub(crate) fn gpu_final_norm_refs(&self) -> Option<(&CudaBuf<f32>, &CudaBuf<f32>)> {
        Some((
            self.gpu_final_norm_w.as_ref()?,
            self.gpu_final_norm_b.as_ref()?,
        ))
    }

    pub(crate) fn read_layer_bf16(&self, layer: usize, which: &str) -> Result<Vec<u16>, String> {
        if let Some(gl) = &self.gpu_layers {
            let l = gl
                .get(layer)
                .ok_or_else(|| format!("layer {layer} out of range"))?;
            let buf = match which {
                "o_proj" => &l.o_proj,
                "ffn_key" => &l.ffn_key,
                "ffn_val" => &l.ffn_val,
                _ => return Err(format!("unknown weight target '{which}'")),
            };
            let mut out = vec![0u16; buf.len()];
            buf.copy_to_host_u16_offset(0, &mut out)
                .map_err(|e| e.to_string())?;
            Ok(out)
        } else if let Some(cl) = &self.cpu_layers {
            let l = cl
                .get(layer)
                .ok_or_else(|| format!("layer {layer} out of range"))?;
            let slice = match which {
                "o_proj" => &l.o_proj,
                "ffn_key" => &l.ffn_key,
                "ffn_val" => &l.ffn_val,
                _ => return Err(format!("unknown weight target '{which}'")),
            };
            Ok(slice.clone())
        } else {
            Err("no layers loaded".to_string())
        }
    }

    pub(crate) fn write_layer_bf16(
        &mut self,
        layer: usize,
        which: &str,
        data: &[u16],
    ) -> Result<(), String> {
        if let Some(gl) = &mut self.gpu_layers {
            let l = gl
                .get_mut(layer)
                .ok_or_else(|| format!("layer {layer} out of range"))?;
            let buf = match which {
                "o_proj" => &mut l.o_proj,
                "ffn_key" => &mut l.ffn_key,
                "ffn_val" => &mut l.ffn_val,
                _ => return Err(format!("unknown weight target '{which}'")),
            };
            if data.len() != buf.len() {
                return Err(format!(
                    "weight len mismatch for layer {layer}.{which}: {} != {}",
                    data.len(),
                    buf.len()
                ));
            }
            buf.copy_from_host_u16_offset(0, data)
                .map_err(|e| e.to_string())?;
            Ok(())
        } else if let Some(cl) = &mut self.cpu_layers {
            let l = cl
                .get_mut(layer)
                .ok_or_else(|| format!("layer {layer} out of range"))?;
            let dst = match which {
                "o_proj" => &mut l.o_proj,
                "ffn_key" => &mut l.ffn_key,
                "ffn_val" => &mut l.ffn_val,
                _ => return Err(format!("unknown weight target '{which}'")),
            };
            if data.len() != dst.len() {
                return Err(format!(
                    "weight len mismatch for layer {layer}.{which}: {} != {}",
                    data.len(),
                    dst.len()
                ));
            }
            dst.copy_from_slice(data);
            Ok(())
        } else {
            Err("no layers loaded".to_string())
        }
    }

    pub(crate) fn read_lm_head_bf16(&self) -> Result<Vec<u16>, String> {
        if let Some(buf) = &self.gpu_lm_head_bf16 {
            let mut out = vec![0u16; buf.len()];
            buf.copy_to_host_u16_offset(0, &mut out)
                .map_err(|e| e.to_string())?;
            Ok(out)
        } else if let Some(cpu) = &self.cpu_lm_head_bf16 {
            Ok(cpu.clone())
        } else {
            Err("lm_head not loaded".to_string())
        }
    }

    pub(crate) fn write_lm_head_bf16(&mut self, data: &[u16]) -> Result<(), String> {
        if let Some(buf) = &mut self.gpu_lm_head_bf16 {
            if data.len() != buf.len() {
                return Err(format!(
                    "lm_head len mismatch: {} != {}",
                    data.len(),
                    buf.len()
                ));
            }
            buf.copy_from_host_u16_offset(0, data)
                .map_err(|e| e.to_string())?;
            Ok(())
        } else if let Some(cpu) = &mut self.cpu_lm_head_bf16 {
            if data.len() != cpu.len() {
                return Err(format!(
                    "lm_head len mismatch: {} != {}",
                    data.len(),
                    cpu.len()
                ));
            }
            cpu.copy_from_slice(data);
            Ok(())
        } else {
            Err("lm_head not loaded".to_string())
        }
    }

    /// Run frozen prefix layers `0..stop_before_layer` from zero initial state for a token
    /// sequence `tokens[0..T]`, returning `(x_at_layer [T*C], v_first [T*C])` in FP32.
    pub(crate) fn run_prefix_layers(
        &mut self,
        tokens: &[u32],
        stop_before_layer: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), CudaError> {
        let t = tokens.len();
        let c = self.config.hidden_size;
        if t == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let stop = stop_before_layer.min(self.config.num_hidden_layers);
        if self.gpu_layers.is_some() {
            for &tok in tokens {
                if tok as usize >= self.config.vocab_size {
                    return Err(CudaError::Unavailable(format!(
                        "RWKV-7 token ID {tok} out of vocab range {}",
                        self.config.vocab_size
                    )));
                }
            }
            let ctx = self.engine.cuda_context().cloned().expect("cuda context");
            let cublas = self.engine.cublas().cloned().expect("cublas handle");
            let current_cap = self.scratch.as_ref().map_or(0, |s| s.cap_t);
            if current_cap < t {
                self.scratch = Some(GpuG1jScratch::new(&ctx, &self.config, t)?);
            }
            let gpu_layers = self.gpu_layers.as_ref().expect("gpu_layers");
            let gpu_embed = self.gpu_embed_bf16.as_ref().expect("gpu_embed_bf16");
            let scratch = self.scratch.as_mut().expect("scratch");
            let heads = self.config.num_heads;
            let hd = self.config.head_dim;
            let ffn = self.config.intermediate_size;
            let eps = self.config.norm_eps;
            let block = 256u32;
            let wkv_len = heads * hd * hd;

            // Zero recurrent states for prefix layers.
            let zeros_c = vec![0.0_f32; stop.max(1) * c];
            let zeros_wkv = vec![0.0_f32; stop.max(1) * wkv_len];
            scratch.d_all_att_shift.copy_from_host_prefix(&zeros_c)?;
            scratch.d_all_ffn_shift.copy_from_host_prefix(&zeros_c)?;
            scratch.d_all_wkv_state.copy_from_host_prefix(&zeros_wkv)?;

            // Embed tokens -> scratch.d_x
            scratch.d_token_ids.copy_from_host_u32_prefix(tokens)?;
            let tc = t * c;
            {
                let mut emb_p = gpu_embed.as_dptr();
                let mut ids_p = scratch.d_token_ids.as_dptr();
                let mut out_p = scratch.d_x.as_dptr();
                let mut t_i = t as i32;
                let mut c_i = c as i32;
                let mut args: [*mut c_void; 5] = [
                    &mut emb_p as *mut _ as *mut c_void,
                    &mut ids_p as *mut _ as *mut c_void,
                    &mut out_p as *mut _ as *mut c_void,
                    &mut t_i as *mut _ as *mut c_void,
                    &mut c_i as *mut _ as *mut c_void,
                ];
                unsafe {
                    ctx.launch_kernel_async(
                        "embed_lookup_bf16_to_f32",
                        (tc as u32).div_ceil(block).max(1).into_grid(),
                        (block, 1, 1),
                        0,
                        &mut args,
                    )?;
                }
            }

            let att_base = scratch.d_all_att_shift.as_dptr();
            let ffn_base = scratch.d_all_ffn_shift.as_dptr();
            let wkv_base = scratch.d_all_wkv_state.as_dptr();

            for (l, layer) in gpu_layers.iter().enumerate().take(stop) {
                let att_shift_dptr = att_base + ((l * c * std::mem::size_of::<f32>()) as u64);
                let ffn_shift_dptr = ffn_base + ((l * c * std::mem::size_of::<f32>()) as u64);
                let wkv_state_dptr =
                    wkv_base + ((l * wkv_len * std::mem::size_of::<f32>()) as u64);

                if l == 0
                    && let (Some(pw), Some(pb)) = (&layer.pre_norm_w, &layer.pre_norm_b)
                {
                    launch_layernorm_1d(&ctx, &scratch.d_x, pw, pb, &mut scratch.d_norm, t, c, eps)?;
                    std::mem::swap(&mut scratch.d_x, &mut scratch.d_norm);
                }

                launch_layernorm_1d(
                    &ctx,
                    &scratch.d_x,
                    &layer.attn_norm_w,
                    &layer.attn_norm_b,
                    &mut scratch.d_norm,
                    t,
                    c,
                    eps,
                )?;
                let grid_tc = (tc as u32).div_ceil(block);

                rwkv7_shift_and_linear(
                    &ctx,
                    &cublas,
                    t,
                    c,
                    c,
                    &scratch.d_norm,
                    att_shift_dptr,
                    &layer.x_r,
                    &mut scratch.d_mixed,
                    &mut scratch.d_a_bf16,
                    &layer.r_proj,
                    &mut scratch.d_w_f32,
                    &mut scratch.d_r,
                )?;
                rwkv7_shift_and_linear(
                    &ctx,
                    &cublas,
                    t,
                    c,
                    c,
                    &scratch.d_norm,
                    att_shift_dptr,
                    &layer.x_k,
                    &mut scratch.d_mixed,
                    &mut scratch.d_a_bf16,
                    &layer.k_proj,
                    &mut scratch.d_w_f32,
                    &mut scratch.d_k,
                )?;
                rwkv7_shift_and_linear(
                    &ctx,
                    &cublas,
                    t,
                    c,
                    c,
                    &scratch.d_norm,
                    att_shift_dptr,
                    &layer.x_v,
                    &mut scratch.d_mixed,
                    &mut scratch.d_a_bf16,
                    &layer.v_proj,
                    &mut scratch.d_w_f32,
                    &mut scratch.d_v,
                )?;
                if l == 0 {
                    scratch
                        .d_v_first
                        .copy_from_device_prefix(&scratch.d_v, tc)?;
                } else if let (Some(vl0), Some(vl2), Some(vlb)) =
                    (&layer.v_lora0, &layer.v_lora2, &layer.v_lora2_b)
                {
                    let vr = self.config.v_low_rank_dim;
                    gpu_linear_bf16_preconverted(
                        &ctx,
                        &cublas,
                        t,
                        vr,
                        c,
                        &scratch.d_mixed,
                        &scratch.d_a_bf16,
                        vl0,
                        &mut scratch.d_w_f32,
                        &mut scratch.d_low,
                    )?;
                    gpu_linear_bf16(
                        &ctx,
                        &cublas,
                        t,
                        c,
                        vr,
                        &scratch.d_low,
                        &mut scratch.d_a_bf16,
                        vl2,
                        &mut scratch.d_w_f32,
                        &mut scratch.d_proj,
                    )?;
                    let mut v_p = scratch.d_v.as_dptr();
                    let mut vf_p = scratch.d_v_first.as_dptr();
                    let mut vg_p = scratch.d_proj.as_dptr();
                    let mut vb_p = vlb.as_dptr();
                    let mut t_i = t as i32;
                    let mut c_i = c as i32;
                    let mut args: [*mut c_void; 6] = [
                        &mut v_p as *mut _ as *mut c_void,
                        &mut vf_p as *mut _ as *mut c_void,
                        &mut vg_p as *mut _ as *mut c_void,
                        &mut vb_p as *mut _ as *mut c_void,
                        &mut t_i as *mut _ as *mut c_void,
                        &mut c_i as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        ctx.launch_kernel_async(
                            "rwkv7_v_mix_seq_f32",
                            (grid_tc, 1, 1),
                            (block, 1, 1),
                            0,
                            &mut args,
                        )?;
                    }
                }

                let wr = self.config.decay_low_rank_dim;
                rwkv7_shift_and_linear(
                    &ctx,
                    &cublas,
                    t,
                    wr,
                    c,
                    &scratch.d_norm,
                    att_shift_dptr,
                    &layer.x_w,
                    &mut scratch.d_mixed,
                    &mut scratch.d_a_bf16,
                    &layer.w_lora0,
                    &mut scratch.d_w_f32,
                    &mut scratch.d_low,
                )?;
                {
                    let mut low_p = scratch.d_low.as_dptr();
                    let mut n_low = (t * wr) as i32;
                    let mut args: [*mut c_void; 2] = [
                        &mut low_p as *mut _ as *mut c_void,
                        &mut n_low as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        ctx.launch_kernel_async(
                            "tanh_inplace_f32",
                            ((t * wr) as u32).div_ceil(block).max(1).into_grid(),
                            (block, 1, 1),
                            0,
                            &mut args,
                        )?;
                    }
                }
                gpu_linear_bf16(
                    &ctx,
                    &cublas,
                    t,
                    c,
                    wr,
                    &scratch.d_low,
                    &mut scratch.d_a_bf16,
                    &layer.w_lora2,
                    &mut scratch.d_w_f32,
                    &mut scratch.d_proj,
                )?;
                {
                    let mut wr_p = scratch.d_proj.as_dptr();
                    let mut wb_p = layer.w_lora2_b.as_dptr();
                    let mut we_p = scratch.d_w.as_dptr();
                    let mut t_i = t as i32;
                    let mut c_i = c as i32;
                    let mut args: [*mut c_void; 5] = [
                        &mut wr_p as *mut _ as *mut c_void,
                        &mut wb_p as *mut _ as *mut c_void,
                        &mut we_p as *mut _ as *mut c_void,
                        &mut t_i as *mut _ as *mut c_void,
                        &mut c_i as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        ctx.launch_kernel_async(
                            "rwkv7_decay_exp_seq_f32",
                            (grid_tc, 1, 1),
                            (block, 1, 1),
                            0,
                            &mut args,
                        )?;
                    }
                }

                let ar = self.config.a_low_rank_dim;
                rwkv7_shift_and_linear(
                    &ctx,
                    &cublas,
                    t,
                    ar,
                    c,
                    &scratch.d_norm,
                    att_shift_dptr,
                    &layer.x_a,
                    &mut scratch.d_mixed,
                    &mut scratch.d_a_bf16,
                    &layer.a_lora0,
                    &mut scratch.d_w_f32,
                    &mut scratch.d_low,
                )?;
                gpu_linear_bf16(
                    &ctx,
                    &cublas,
                    t,
                    c,
                    ar,
                    &scratch.d_low,
                    &mut scratch.d_a_bf16,
                    &layer.a_lora2,
                    &mut scratch.d_w_f32,
                    &mut scratch.d_proj,
                )?;
                {
                    let mut ar_p = scratch.d_proj.as_dptr();
                    let mut ab_p = layer.a_lora2_b.as_dptr();
                    let mut ao_p = scratch.d_a.as_dptr();
                    let mut t_i = t as i32;
                    let mut c_i = c as i32;
                    let mut args: [*mut c_void; 5] = [
                        &mut ar_p as *mut _ as *mut c_void,
                        &mut ab_p as *mut _ as *mut c_void,
                        &mut ao_p as *mut _ as *mut c_void,
                        &mut t_i as *mut _ as *mut c_void,
                        &mut c_i as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        ctx.launch_kernel_async(
                            "rwkv7_a_act_seq_f32",
                            (grid_tc, 1, 1),
                            (block, 1, 1),
                            0,
                            &mut args,
                        )?;
                    }
                }

                let gr = self.config.gate_low_rank_dim;
                rwkv7_shift_and_linear(
                    &ctx,
                    &cublas,
                    t,
                    gr,
                    c,
                    &scratch.d_norm,
                    att_shift_dptr,
                    &layer.x_g,
                    &mut scratch.d_mixed,
                    &mut scratch.d_a_bf16,
                    &layer.g_lora0,
                    &mut scratch.d_w_f32,
                    &mut scratch.d_low,
                )?;
                {
                    let mut low_p = scratch.d_low.as_dptr();
                    let mut n_low = (t * gr) as i32;
                    let mut args: [*mut c_void; 2] = [
                        &mut low_p as *mut _ as *mut c_void,
                        &mut n_low as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        ctx.launch_kernel_async(
                            "sigmoid_inplace_f32",
                            ((t * gr) as u32).div_ceil(block).max(1).into_grid(),
                            (block, 1, 1),
                            0,
                            &mut args,
                        )?;
                    }
                }
                gpu_linear_bf16(
                    &ctx,
                    &cublas,
                    t,
                    c,
                    gr,
                    &scratch.d_low,
                    &mut scratch.d_a_bf16,
                    &layer.g_lora2,
                    &mut scratch.d_w_f32,
                    &mut scratch.d_g,
                )?;

                {
                    let total_th = (t * heads) as u32;
                    let mut k_p = scratch.d_k.as_dptr();
                    let mut a_p = scratch.d_a.as_dptr();
                    let mut kk_w_p = layer.k_k.as_dptr();
                    let mut ka_w_p = layer.k_a.as_dptr();
                    let mut kk_out_p = scratch.d_kk.as_dptr();
                    let mut t_i = t as i32;
                    let mut h_i = heads as i32;
                    let mut hd_i = hd as i32;
                    let mut args: [*mut c_void; 8] = [
                        &mut k_p as *mut _ as *mut c_void,
                        &mut a_p as *mut _ as *mut c_void,
                        &mut kk_w_p as *mut _ as *mut c_void,
                        &mut ka_w_p as *mut _ as *mut c_void,
                        &mut kk_out_p as *mut _ as *mut c_void,
                        &mut t_i as *mut _ as *mut c_void,
                        &mut h_i as *mut _ as *mut c_void,
                        &mut hd_i as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        ctx.launch_kernel_async(
                            "rwkv7_prep_kk_k_seq_f32",
                            total_th.div_ceil(8).max(1).into_grid(),
                            (block, 1, 1),
                            0,
                            &mut args,
                        )?;
                    }
                }
                {
                    let mut s_p = wkv_state_dptr;
                    let mut w_p = scratch.d_w.as_dptr();
                    let mut kk_p = scratch.d_kk.as_dptr();
                    let mut a_p = scratch.d_a.as_dptr();
                    let mut k_p = scratch.d_k.as_dptr();
                    let mut v_p = scratch.d_v.as_dptr();
                    let mut r_p = scratch.d_r.as_dptr();
                    let mut y_p = scratch.d_y.as_dptr();
                    let mut t_i = t as i32;
                    let mut h_i = heads as i32;
                    let mut hd_i = hd as i32;
                    if hd == 64 {
                        let mut args: [*mut c_void; 10] = [
                            &mut s_p as *mut _ as *mut c_void,
                            &mut w_p as *mut _ as *mut c_void,
                            &mut kk_p as *mut _ as *mut c_void,
                            &mut a_p as *mut _ as *mut c_void,
                            &mut k_p as *mut _ as *mut c_void,
                            &mut v_p as *mut _ as *mut c_void,
                            &mut r_p as *mut _ as *mut c_void,
                            &mut y_p as *mut _ as *mut c_void,
                            &mut t_i as *mut _ as *mut c_void,
                            &mut h_i as *mut _ as *mut c_void,
                        ];
                        unsafe {
                            ctx.launch_kernel_async(
                                "rwkv7_wkv_seq_hd64_f32",
                                (heads as u32, 1, 1),
                                (64, 1, 1),
                                0,
                                &mut args,
                            )?;
                        }
                    } else {
                        let mut args: [*mut c_void; 11] = [
                            &mut s_p as *mut _ as *mut c_void,
                            &mut w_p as *mut _ as *mut c_void,
                            &mut kk_p as *mut _ as *mut c_void,
                            &mut a_p as *mut _ as *mut c_void,
                            &mut k_p as *mut _ as *mut c_void,
                            &mut v_p as *mut _ as *mut c_void,
                            &mut r_p as *mut _ as *mut c_void,
                            &mut y_p as *mut _ as *mut c_void,
                            &mut t_i as *mut _ as *mut c_void,
                            &mut h_i as *mut _ as *mut c_void,
                            &mut hd_i as *mut _ as *mut c_void,
                        ];
                        unsafe {
                            ctx.launch_kernel_async(
                                "rwkv7_wkv_seq_f32",
                                (heads as u32, 1, 1),
                                (hd as u32, 1, 1),
                                0,
                                &mut args,
                            )?;
                        }
                    }
                }
                {
                    let total_th = (t * heads) as u32;
                    let mut y_p = scratch.d_y.as_dptr();
                    let mut r_p = scratch.d_r.as_dptr();
                    let mut k_p = scratch.d_k.as_dptr();
                    let mut v_p = scratch.d_v.as_dptr();
                    let mut g_p = scratch.d_g.as_dptr();
                    let mut rk_p = layer.r_k.as_dptr();
                    let mut gnw_p = layer.g_norm_w.as_dptr();
                    let mut gnb_p = layer.g_norm_b.as_dptr();
                    let mut t_i = t as i32;
                    let mut h_i = heads as i32;
                    let mut hd_i = hd as i32;
                    let mut geps = (hd as f32) * eps;
                    let mut args: [*mut c_void; 12] = [
                        &mut y_p as *mut _ as *mut c_void,
                        &mut r_p as *mut _ as *mut c_void,
                        &mut k_p as *mut _ as *mut c_void,
                        &mut v_p as *mut _ as *mut c_void,
                        &mut g_p as *mut _ as *mut c_void,
                        &mut rk_p as *mut _ as *mut c_void,
                        &mut gnw_p as *mut _ as *mut c_void,
                        &mut gnb_p as *mut _ as *mut c_void,
                        &mut t_i as *mut _ as *mut c_void,
                        &mut h_i as *mut _ as *mut c_void,
                        &mut hd_i as *mut _ as *mut c_void,
                        &mut geps as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        ctx.launch_kernel_async(
                            "rwkv7_gnorm_bonus_gate_seq_f32",
                            total_th.div_ceil(8).max(1).into_grid(),
                            (block, 1, 1),
                            0,
                            &mut args,
                        )?;
                    }
                }
                gpu_linear_bf16(
                    &ctx,
                    &cublas,
                    t,
                    c,
                    c,
                    &scratch.d_y,
                    &mut scratch.d_a_bf16,
                    &layer.o_proj,
                    &mut scratch.d_w_f32,
                    &mut scratch.d_proj,
                )?;
                launch_vector_add(&ctx, &mut scratch.d_x, &scratch.d_proj, tc)?;

                launch_layernorm_1d(
                    &ctx,
                    &scratch.d_x,
                    &layer.ffn_norm_w,
                    &layer.ffn_norm_b,
                    &mut scratch.d_norm,
                    t,
                    c,
                    eps,
                )?;
                rwkv7_shift_and_linear(
                    &ctx,
                    &cublas,
                    t,
                    ffn,
                    c,
                    &scratch.d_norm,
                    ffn_shift_dptr,
                    &layer.ffn_x_k,
                    &mut scratch.d_mixed,
                    &mut scratch.d_a_bf16,
                    &layer.ffn_key,
                    &mut scratch.d_w_f32,
                    &mut scratch.d_ffn,
                )?;
                {
                    let mut fk_p = scratch.d_ffn.as_dptr();
                    let mut fk_o = scratch.d_ffn.as_dptr();
                    let mut n_ffn = (t * ffn) as i32;
                    let mut args: [*mut c_void; 3] = [
                        &mut fk_p as *mut _ as *mut c_void,
                        &mut fk_o as *mut _ as *mut c_void,
                        &mut n_ffn as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        ctx.launch_kernel_async(
                            "squared_relu_f32",
                            ((t * ffn) as u32).div_ceil(block).max(1).into_grid(),
                            (block, 1, 1),
                            0,
                            &mut args,
                        )?;
                    }
                }
                gpu_linear_bf16(
                    &ctx,
                    &cublas,
                    t,
                    c,
                    ffn,
                    &scratch.d_ffn,
                    &mut scratch.d_a_bf16,
                    &layer.ffn_val,
                    &mut scratch.d_w_f32,
                    &mut scratch.d_proj,
                )?;
                launch_vector_add(&ctx, &mut scratch.d_x, &scratch.d_proj, tc)?;
            }

            let mut x_out = vec![0.0_f32; tc];
            let mut v_first = vec![0.0_f32; tc];
            scratch.d_x.copy_to_host_prefix(&mut x_out)?;
            scratch.d_v_first.copy_to_host_prefix(&mut v_first)?;
            Ok((x_out, v_first))
        } else {
            let layers = self
                .cpu_layers
                .as_ref()
                .ok_or_else(|| CudaError::Unavailable("CPU layers not present".into()))?;
            let heads = self.config.num_heads;
            let hd = self.config.head_dim;
            let ffn = self.config.intermediate_size;
            let eps = self.config.norm_eps;
            let mut x_seq = self.embed_chunk(tokens)?;
            let mut v_first_seq = vec![0.0_f32; t * c];
            let matvec_bf16 = |w: &[u16], inp: &[f32], out_dim: usize, in_dim: usize| -> Vec<f32> {
                let mut out = vec![0.0_f32; out_dim];
                for o in 0..out_dim {
                    let row = &w[o * in_dim..(o + 1) * in_dim];
                    let mut sum = 0.0_f32;
                    for i in 0..in_dim {
                        sum += bf16_to_f32_scalar(row[i]) * inp[i];
                    }
                    out[o] = sum;
                }
                out
            };
            for (l, layer) in layers.iter().enumerate().take(stop) {
                if l == 0
                    && let (Some(pw), Some(pb)) = (&layer.pre_norm_w, &layer.pre_norm_b)
                {
                    let mut normed = vec![0.0_f32; t * c];
                    layernorm_1d_cpu(&x_seq, Some(pw), Some(pb), &mut normed, t, c, eps)
                        .map_err(|e| CudaError::Unavailable(e.to_string()))?;
                    x_seq = normed;
                }
                let mut norm_seq = vec![0.0_f32; t * c];
                layernorm_1d_cpu(
                    &x_seq,
                    Some(&layer.attn_norm_w),
                    Some(&layer.attn_norm_b),
                    &mut norm_seq,
                    t,
                    c,
                    eps,
                )
                .map_err(|e| CudaError::Unavailable(e.to_string()))?;
                let mut att_shift = vec![0.0_f32; c];
                let mut ffn_shift = vec![0.0_f32; c];
                let mut wkv = vec![0.0_f32; heads * hd * hd];
                for step in 0..t {
                    let norm = &norm_seq[step * c..(step + 1) * c];
                    let mix = |fac: &[f32]| -> Vec<f32> {
                        (0..c)
                            .map(|i| norm[i] + (att_shift[i] - norm[i]) * fac[i])
                            .collect()
                    };
                    let r = matvec_bf16(&layer.r_proj, &mix(&layer.x_r), c, c);
                    let mut k = matvec_bf16(&layer.k_proj, &mix(&layer.x_k), c, c);
                    let mv = mix(&layer.x_v);
                    let mut v = matvec_bf16(&layer.v_proj, &mv, c, c);
                    let w_low: Vec<f32> = matvec_bf16(
                        &layer.w_lora0,
                        &mix(&layer.x_w),
                        self.config.decay_low_rank_dim,
                        c,
                    )
                    .into_iter()
                    .map(f32::tanh)
                    .collect();
                    let mut w_exp =
                        matvec_bf16(&layer.w_lora2, &w_low, c, self.config.decay_low_rank_dim);
                    for (ws, &wb) in w_exp.iter_mut().zip(layer.w_lora2_b.iter()) {
                        *ws = (-0.606_530_67 * sigmoid_f32(*ws + wb)).exp();
                    }
                    let a_low = matvec_bf16(
                        &layer.a_lora0,
                        &mix(&layer.x_a),
                        self.config.a_low_rank_dim,
                        c,
                    );
                    let mut a = matvec_bf16(&layer.a_lora2, &a_low, c, self.config.a_low_rank_dim);
                    for (as_, &ab) in a.iter_mut().zip(layer.a_lora2_b.iter()) {
                        *as_ = sigmoid_f32(*as_ + ab);
                    }
                    let g_low: Vec<f32> = matvec_bf16(
                        &layer.g_lora0,
                        &mix(&layer.x_g),
                        self.config.gate_low_rank_dim,
                        c,
                    )
                    .into_iter()
                    .map(sigmoid_f32)
                    .collect();
                    let g = matvec_bf16(&layer.g_lora2, &g_low, c, self.config.gate_low_rank_dim);
                    if l == 0 {
                        v_first_seq[step * c..(step + 1) * c].copy_from_slice(&v);
                    } else if let (Some(vl0), Some(vl2), Some(vlb)) =
                        (&layer.v_lora0, &layer.v_lora2, &layer.v_lora2_b)
                    {
                        let v_low = matvec_bf16(vl0, &mv, self.config.v_low_rank_dim, c);
                        let vg = matvec_bf16(vl2, &v_low, c, self.config.v_low_rank_dim);
                        let vf = &v_first_seq[step * c..(step + 1) * c];
                        for i in 0..c {
                            v[i] += (vf[i] - v[i]) * sigmoid_f32(vg[i] + vlb[i]);
                        }
                    }
                    att_shift.copy_from_slice(norm);
                    let mut kk = vec![0.0_f32; c];
                    for h in 0..heads {
                        let base = h * hd;
                        let nsq: f32 = (0..hd)
                            .map(|d| {
                                let s = k[base + d] * layer.k_k[base + d];
                                s * s
                            })
                            .sum();
                        let inv = 1.0 / nsq.sqrt().max(1e-12);
                        for d in 0..hd {
                            let idx = base + d;
                            kk[idx] = k[idx] * layer.k_k[idx] * inv;
                            k[idx] *= 1.0 + (a[idx] - 1.0) * layer.k_a[idx];
                        }
                    }
                    let mut y = vec![0.0_f32; c];
                    for h in 0..heads {
                        let h_off = h * hd;
                        for i in 0..hd {
                            let row_off = h * hd * hd + i * hd;
                            let mut u_i = 0.0_f32;
                            for j in 0..hd {
                                u_i += wkv[row_off + j] * (-kk[h_off + j]);
                            }
                            let vi = v[h_off + i];
                            let mut yi = 0.0_f32;
                            for j in 0..hd {
                                let sn = wkv[row_off + j] * w_exp[h_off + j]
                                    + u_i * (kk[h_off + j] * a[h_off + j])
                                    + vi * k[h_off + j];
                                wkv[row_off + j] = sn;
                                yi += sn * r[h_off + j];
                            }
                            y[h_off + i] = yi;
                        }
                        let mut mean = 0.0_f32;
                        for d in 0..hd {
                            mean += y[h_off + d];
                        }
                        mean /= hd as f32;
                        let mut vs = 0.0_f32;
                        let mut alpha = 0.0_f32;
                        for d in 0..hd {
                            let diff = y[h_off + d] - mean;
                            vs += diff * diff;
                            alpha += r[h_off + d] * k[h_off + d] * layer.r_k[h_off + d];
                        }
                        let inv_std = 1.0 / (vs / (hd as f32) + (hd as f32) * eps).sqrt();
                        for d in 0..hd {
                            let gn = (y[h_off + d] - mean) * inv_std * layer.g_norm_w[h_off + d]
                                + layer.g_norm_b[h_off + d];
                            y[h_off + d] = (gn + alpha * v[h_off + d]) * g[h_off + d];
                        }
                    }
                    let o = matvec_bf16(&layer.o_proj, &y, c, c);
                    for i in 0..c {
                        x_seq[step * c + i] += o[i];
                    }
                }
                let mut fnorm_seq = vec![0.0_f32; t * c];
                layernorm_1d_cpu(
                    &x_seq,
                    Some(&layer.ffn_norm_w),
                    Some(&layer.ffn_norm_b),
                    &mut fnorm_seq,
                    t,
                    c,
                    eps,
                )
                .map_err(|e| CudaError::Unavailable(e.to_string()))?;
                for step in 0..t {
                    let norm = &fnorm_seq[step * c..(step + 1) * c];
                    let mk: Vec<f32> = (0..c)
                        .map(|i| norm[i] + (ffn_shift[i] - norm[i]) * layer.ffn_x_k[i])
                        .collect();
                    ffn_shift.copy_from_slice(norm);
                    let mut fk = matvec_bf16(&layer.ffn_key, &mk, ffn, c);
                    for v in &mut fk {
                        let p = v.max(0.0);
                        *v = p * p;
                    }
                    let fo = matvec_bf16(&layer.ffn_val, &fk, c, ffn);
                    for i in 0..c {
                        x_seq[step * c + i] += fo[i];
                    }
                }
            }
            Ok((x_seq, v_first_seq))
        }
    }

    /// Construct a deterministic synthetic mini-RWKV7 model (CPU or CUDA) for finite-difference
    /// gradient verification and algebraic nullspace unit tests.
    pub fn build_synthetic_mini_rwkv7(
        engine: &SwarmGpuEngine,
        config: Rwkv7G1jConfig,
        seed: u64,
    ) -> Result<Self, String> {
        let mut rng_state = seed ^ 0x9e37_79b9_7f4a_7c15;
        fn next_f32(state: &mut u64, scale: f32) -> f32 {
            *state ^= *state << 13;
            *state ^= *state >> 7;
            *state ^= *state << 17;
            let u = ((*state >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        }
        fn make_bf16(state: &mut u64, len: usize, scale: f32) -> Vec<u16> {
            (0..len)
                .map(|_| f32_to_bf16_rne(next_f32(state, scale)))
                .collect()
        }
        fn make_f32(state: &mut u64, len: usize, scale: f32, bias: f32) -> Vec<f32> {
            (0..len)
                .map(|_| bias + next_f32(state, scale))
                .collect()
        }

        let c = config.hidden_size;
        let ffn = config.intermediate_size;
        let v = config.vocab_size;
        let wr = config.decay_low_rank_dim;
        let ar = config.a_low_rank_dim;
        let vr = config.v_low_rank_dim;
        let gr = config.gate_low_rank_dim;

        let embeddings_bf16 = make_bf16(&mut rng_state, v * c, 0.25);
        let lm_head_bf16 = make_bf16(&mut rng_state, v * c, 0.20);
        let final_norm_w = make_f32(&mut rng_state, c, 0.1, 1.0);
        let final_norm_b = make_f32(&mut rng_state, c, 0.05, 0.0);

        let use_gpu = engine.cuda_context().is_some() && engine.cublas().is_some();
        let mut cpu_layers = if use_gpu { None } else { Some(Vec::new()) };
        let mut gpu_layers = if use_gpu { Some(Vec::new()) } else { None };

        for l in 0..config.num_hidden_layers {
            let pre_norm_w = if l == 0 {
                Some(make_f32(&mut rng_state, c, 0.1, 1.0))
            } else {
                None
            };
            let pre_norm_b = if l == 0 {
                Some(make_f32(&mut rng_state, c, 0.05, 0.0))
            } else {
                None
            };
            let attn_norm_w = make_f32(&mut rng_state, c, 0.1, 1.0);
            let attn_norm_b = make_f32(&mut rng_state, c, 0.05, 0.0);
            let ffn_norm_w = make_f32(&mut rng_state, c, 0.1, 1.0);
            let ffn_norm_b = make_f32(&mut rng_state, c, 0.05, 0.0);
            let x_r = make_f32(&mut rng_state, c, 0.3, 0.4);
            let x_w = make_f32(&mut rng_state, c, 0.3, 0.4);
            let x_k = make_f32(&mut rng_state, c, 0.3, 0.4);
            let x_v = make_f32(&mut rng_state, c, 0.3, 0.4);
            let x_a = make_f32(&mut rng_state, c, 0.3, 0.4);
            let x_g = make_f32(&mut rng_state, c, 0.3, 0.4);
            let r_proj = make_bf16(&mut rng_state, c * c, 0.2);
            let k_proj = make_bf16(&mut rng_state, c * c, 0.2);
            let v_proj = make_bf16(&mut rng_state, c * c, 0.2);
            let o_proj = make_bf16(&mut rng_state, c * c, 0.2);
            let w_lora0 = make_bf16(&mut rng_state, wr * c, 0.2);
            let w_lora2 = make_bf16(&mut rng_state, c * wr, 0.2);
            let w_lora2_b = make_f32(&mut rng_state, c, 0.2, -0.5);
            let a_lora0 = make_bf16(&mut rng_state, ar * c, 0.2);
            let a_lora2 = make_bf16(&mut rng_state, c * ar, 0.2);
            let a_lora2_b = make_f32(&mut rng_state, c, 0.2, 0.0);
            let (v_lora0, v_lora2, v_lora2_b) = if l > 0 {
                (
                    Some(make_bf16(&mut rng_state, vr * c, 0.2)),
                    Some(make_bf16(&mut rng_state, c * vr, 0.2)),
                    Some(make_f32(&mut rng_state, c, 0.2, 0.0)),
                )
            } else {
                (None, None, None)
            };
            let g_lora0 = make_bf16(&mut rng_state, gr * c, 0.2);
            let g_lora2 = make_bf16(&mut rng_state, c * gr, 0.2);
            let k_k = make_f32(&mut rng_state, c, 0.15, 0.85);
            let k_a = make_f32(&mut rng_state, c, 0.15, 0.5);
            let r_k = make_f32(&mut rng_state, c, 0.15, 0.1);
            let g_norm_w = make_f32(&mut rng_state, c, 0.1, 1.0);
            let g_norm_b = make_f32(&mut rng_state, c, 0.05, 0.0);
            let ffn_x_k = make_f32(&mut rng_state, c, 0.3, 0.4);
            let ffn_key = make_bf16(&mut rng_state, ffn * c, 0.2);
            let ffn_val = make_bf16(&mut rng_state, c * ffn, 0.2);

            if let Some(ctx) = engine.cuda_context() {
                gpu_layers.as_mut().unwrap().push(GpuG1jLayer {
                    pre_norm_w: pre_norm_w
                        .as_deref()
                        .map(|s| CudaBuf::from_slice(ctx, s))
                        .transpose()
                        .map_err(|e| e.to_string())?,
                    pre_norm_b: pre_norm_b
                        .as_deref()
                        .map(|s| CudaBuf::from_slice(ctx, s))
                        .transpose()
                        .map_err(|e| e.to_string())?,
                    attn_norm_w: CudaBuf::from_slice(ctx, &attn_norm_w).map_err(|e| e.to_string())?,
                    attn_norm_b: CudaBuf::from_slice(ctx, &attn_norm_b).map_err(|e| e.to_string())?,
                    ffn_norm_w: CudaBuf::from_slice(ctx, &ffn_norm_w).map_err(|e| e.to_string())?,
                    ffn_norm_b: CudaBuf::from_slice(ctx, &ffn_norm_b).map_err(|e| e.to_string())?,
                    x_r: CudaBuf::from_slice(ctx, &x_r).map_err(|e| e.to_string())?,
                    x_w: CudaBuf::from_slice(ctx, &x_w).map_err(|e| e.to_string())?,
                    x_k: CudaBuf::from_slice(ctx, &x_k).map_err(|e| e.to_string())?,
                    x_v: CudaBuf::from_slice(ctx, &x_v).map_err(|e| e.to_string())?,
                    x_a: CudaBuf::from_slice(ctx, &x_a).map_err(|e| e.to_string())?,
                    x_g: CudaBuf::from_slice(ctx, &x_g).map_err(|e| e.to_string())?,
                    r_proj: CudaBuf::from_slice_u16(ctx, &r_proj).map_err(|e| e.to_string())?,
                    k_proj: CudaBuf::from_slice_u16(ctx, &k_proj).map_err(|e| e.to_string())?,
                    v_proj: CudaBuf::from_slice_u16(ctx, &v_proj).map_err(|e| e.to_string())?,
                    o_proj: CudaBuf::from_slice_u16(ctx, &o_proj).map_err(|e| e.to_string())?,
                    w_lora0: CudaBuf::from_slice_u16(ctx, &w_lora0).map_err(|e| e.to_string())?,
                    w_lora2: CudaBuf::from_slice_u16(ctx, &w_lora2).map_err(|e| e.to_string())?,
                    w_lora2_b: CudaBuf::from_slice(ctx, &w_lora2_b).map_err(|e| e.to_string())?,
                    a_lora0: CudaBuf::from_slice_u16(ctx, &a_lora0).map_err(|e| e.to_string())?,
                    a_lora2: CudaBuf::from_slice_u16(ctx, &a_lora2).map_err(|e| e.to_string())?,
                    a_lora2_b: CudaBuf::from_slice(ctx, &a_lora2_b).map_err(|e| e.to_string())?,
                    v_lora0: v_lora0
                        .as_deref()
                        .map(|s| CudaBuf::from_slice_u16(ctx, s))
                        .transpose()
                        .map_err(|e| e.to_string())?,
                    v_lora2: v_lora2
                        .as_deref()
                        .map(|s| CudaBuf::from_slice_u16(ctx, s))
                        .transpose()
                        .map_err(|e| e.to_string())?,
                    v_lora2_b: v_lora2_b
                        .as_deref()
                        .map(|s| CudaBuf::from_slice(ctx, s))
                        .transpose()
                        .map_err(|e| e.to_string())?,
                    g_lora0: CudaBuf::from_slice_u16(ctx, &g_lora0).map_err(|e| e.to_string())?,
                    g_lora2: CudaBuf::from_slice_u16(ctx, &g_lora2).map_err(|e| e.to_string())?,
                    k_k: CudaBuf::from_slice(ctx, &k_k).map_err(|e| e.to_string())?,
                    k_a: CudaBuf::from_slice(ctx, &k_a).map_err(|e| e.to_string())?,
                    r_k: CudaBuf::from_slice(ctx, &r_k).map_err(|e| e.to_string())?,
                    g_norm_w: CudaBuf::from_slice(ctx, &g_norm_w).map_err(|e| e.to_string())?,
                    g_norm_b: CudaBuf::from_slice(ctx, &g_norm_b).map_err(|e| e.to_string())?,
                    ffn_x_k: CudaBuf::from_slice(ctx, &ffn_x_k).map_err(|e| e.to_string())?,
                    ffn_key: CudaBuf::from_slice_u16(ctx, &ffn_key).map_err(|e| e.to_string())?,
                    ffn_val: CudaBuf::from_slice_u16(ctx, &ffn_val).map_err(|e| e.to_string())?,
                    extra_ffn_experts: Vec::new(),
                });
            } else {
                cpu_layers.as_mut().unwrap().push(CpuG1jLayer {
                    pre_norm_w,
                    pre_norm_b,
                    attn_norm_w,
                    attn_norm_b,
                    ffn_norm_w,
                    ffn_norm_b,
                    x_r,
                    x_w,
                    x_k,
                    x_v,
                    x_a,
                    x_g,
                    r_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                    w_lora0,
                    w_lora2,
                    w_lora2_b,
                    a_lora0,
                    a_lora2,
                    a_lora2_b,
                    v_lora0,
                    v_lora2,
                    v_lora2_b,
                    g_lora0,
                    g_lora2,
                    k_k,
                    k_a,
                    r_k,
                    g_norm_w,
                    g_norm_b,
                    ffn_x_k,
                    ffn_key,
                    ffn_val,
                    extra_ffn_experts: Vec::new(),
                });
            }
        }

        let (
            gpu_embed_bf16,
            gpu_final_norm_w,
            gpu_final_norm_b,
            gpu_lm_head_bf16,
            cpu_lm_head_bf16,
            d_lm_hidden,
            d_logits,
            d_argmax_ids,
        ) = if let Some(ctx) = engine.cuda_context() {
            (
                Some(CudaBuf::from_slice_u16(ctx, &embeddings_bf16).map_err(|e| e.to_string())?),
                Some(CudaBuf::from_slice(ctx, &final_norm_w).map_err(|e| e.to_string())?),
                Some(CudaBuf::from_slice(ctx, &final_norm_b).map_err(|e| e.to_string())?),
                Some(CudaBuf::from_slice_u16(ctx, &lm_head_bf16).map_err(|e| e.to_string())?),
                None,
                Some(CudaBuf::alloc(ctx, c).map_err(|e| e.to_string())?),
                Some(CudaBuf::alloc(ctx, v).map_err(|e| e.to_string())?),
                Some(CudaBuf::alloc_u32(ctx, 1).map_err(|e| e.to_string())?),
            )
        } else {
            (None, None, None, None, Some(lm_head_bf16), None, None, None)
        };
        let base_layer_count = config.num_hidden_layers;
        Ok(Self {
            config,
            engine: engine.clone(),
            embeddings_bf16,
            final_norm_w,
            final_norm_b,
            cpu_layers,
            gpu_embed_bf16,
            gpu_layers,
            gpu_final_norm_w,
            gpu_final_norm_b,
            gpu_lm_head_bf16,
            cpu_lm_head_bf16,
            d_lm_hidden,
            d_logits,
            d_argmax_ids,
            scratch: None,
            lora_fold_audit: LoraFoldAudit::default(),
            base_layer_count,
            inserted_layer_indices: Vec::new(),
            last_single_step_rows: 0,
            last_cpu_pre_norm_hidden: Vec::new(),
            last_cpu_post_norm_hidden: Vec::new(),
            has_pre_expert_norm: false,
            last_cpu_pre_expert_norm: Vec::new(),
            last_cpu_batch_post_norm_hidden: Vec::new(),
            active_cpu_batch_slot: None,
        })
    }

    /// Return `(pre_final_norm_x, post_final_norm_h)` (`[C]`, `[C]`) from the most recent
    /// single-sequence (`B = 1`) `prefill_gpu_state_slot`, `forward_last_logits_gpu_step`,
    /// or `forward_last_logits_step` call.
    pub fn last_step_hidden_snapshot(&self) -> Result<(Vec<f32>, Vec<f32>), CudaError> {
        let c = self.config.hidden_size;
        if let Some(scratch) = &self.scratch {
            let row = self.last_single_step_rows.saturating_sub(1);
            let off = row * c;
            let mut pre = vec![0.0_f32; c];
            let mut post = vec![0.0_f32; c];
            scratch.d_x.copy_to_host_offset(off, &mut pre)?;
            scratch.d_norm.copy_to_host_offset(off, &mut post)?;
            Ok((pre, post))
        } else if self.last_cpu_pre_norm_hidden.len() == c
            && self.last_cpu_post_norm_hidden.len() == c
        {
            Ok((
                self.last_cpu_pre_norm_hidden.clone(),
                self.last_cpu_post_norm_hidden.clone(),
            ))
        } else {
            Err(CudaError::Unavailable(
                "no single-step hidden snapshot available yet".to_string(),
            ))
        }
    }

    /// Return the exact zero-perturbation `ffn_norm` vector (`[C]`) captured immediately before
    /// `extra_ffn_experts` on the last token of the most recent single-sequence forward/prefill.
    pub fn last_pre_expert_norm(&self) -> Result<Vec<f32>, CudaError> {
        let c = self.config.hidden_size;
        if let Some(scratch) = &self.scratch {
            if !self.has_pre_expert_norm {
                return Err(CudaError::Unavailable(
                    "no pre-expert norm snapshot available yet".to_string(),
                ));
            }
            let mut out = vec![0.0_f32; c];
            scratch.d_pre_expert_norm.copy_to_host_prefix(&mut out)?;
            Ok(out)
        } else if self.last_cpu_pre_expert_norm.len() == c {
            Ok(self.last_cpu_pre_expert_norm.clone())
        } else {
            Err(CudaError::Unavailable(
                "no pre-expert norm snapshot available yet".to_string(),
            ))
        }
    }

    /// Return the post-`final_norm` hidden vectors (`[batch * C]`, row-major) from the most recent
    /// `forward_last_logits_batch_step` call for prompt-locked routed `lm_head` projection.
    pub fn last_batch_post_norm_hidden(&self, batch: usize) -> Result<Vec<f32>, CudaError> {
        let c = self.config.hidden_size;
        let expected = batch * c;
        if let Some(scratch) = &self.scratch {
            if expected == 0 || scratch.d_norm.len() < expected {
                return Err(CudaError::BufferMismatch {
                    expected,
                    actual: scratch.d_norm.len(),
                });
            }
            let mut out = vec![0.0_f32; expected];
            scratch.d_norm.copy_to_host_prefix(&mut out)?;
            Ok(out)
        } else if self.last_cpu_batch_post_norm_hidden.len() == expected {
            Ok(self.last_cpu_batch_post_norm_hidden.clone())
        } else {
            Err(CudaError::Unavailable(
                "no batch post-norm hidden snapshot available yet".to_string(),
            ))
        }
    }

    /// Allocate a zero-initialized GPU-resident (or CPU fallback) batch state for `batch`
    /// independent RWKV7-G1j sequences. Keeps `[L, B, C]` shift vectors and `[L, B, H, D, D]`
    /// WKV states resident on GPU across decode tokens (eliminating per-token `12.6 MB` H2D/D2H).
    pub fn alloc_gpu_batch_state(&self, batch: usize) -> Result<GpuRwkv7G1jBatchState, CudaError> {
        if batch == 0 {
            return Err(CudaError::BufferMismatch {
                expected: 1,
                actual: 0,
            });
        }
        let num_layers = self.config.num_hidden_layers;
        let c = self.config.hidden_size;
        let heads = self.config.num_heads;
        let hd = self.config.head_dim;
        let wkv_len = heads * hd * hd;

        if let Some(ctx) = self.engine.cuda_context()
            && self.gpu_layers.is_some()
        {
            let shift_total = num_layers * batch * c;
            let wkv_total = num_layers * batch * wkv_len;
            let mut d_att_shift = CudaBuf::alloc(ctx, shift_total)?;
            let mut d_ffn_shift = CudaBuf::alloc(ctx, shift_total)?;
            let mut d_wkv_state = CudaBuf::alloc(ctx, wkv_total)?;
            launch_fill_zero_f32(ctx, &mut d_att_shift, shift_total)?;
            launch_fill_zero_f32(ctx, &mut d_ffn_shift, shift_total)?;
            launch_fill_zero_f32(ctx, &mut d_wkv_state, wkv_total)?;
            Ok(GpuRwkv7G1jBatchState {
                batch,
                num_layers,
                hidden_size: c,
                num_heads: heads,
                head_dim: hd,
                d_att_shift: Some(d_att_shift),
                d_ffn_shift: Some(d_ffn_shift),
                d_wkv_state: Some(d_wkv_state),
                cpu_states: None,
            })
        } else {
            Ok(GpuRwkv7G1jBatchState {
                batch,
                num_layers,
                hidden_size: c,
                num_heads: heads,
                head_dim: hd,
                d_att_shift: None,
                d_ffn_shift: None,
                d_wkv_state: None,
                cpu_states: Some(vec![self.zero_state(); batch]),
            })
        }
    }

    /// Exact recurrent state size in bytes (`att_shift + ffn_shift + wkv`) for `batch` live agents.
    pub fn batch_state_bytes(&self, batch: usize) -> usize {
        let num_layers = self.config.num_hidden_layers;
        let c = self.config.hidden_size;
        let wkv_len = self.config.num_heads * self.config.head_dim * self.config.head_dim;
        num_layers
            .saturating_mul(batch)
            .saturating_mul(2 * c + wkv_len)
            .saturating_mul(std::mem::size_of::<f32>())
    }

    /// Broadcast slot `0` of `state` to all remaining slots `1..state.batch()` in-place on GPU
    /// (or CPU fallback). Enables `O(1)`-state Markov prefix fork across `B` live agents.
    pub fn broadcast_gpu_batch_slot0(
        &self,
        state: &mut GpuRwkv7G1jBatchState,
    ) -> Result<(), CudaError> {
        self.validate_batch_state(state, Some(0))?;
        let b = state.batch;
        if b <= 1 {
            return Ok(());
        }
        let c = state.hidden_size;
        let wkv_len = state.wkv_len();
        if let (Some(att), Some(ffn), Some(wkv)) = (
            state.d_att_shift.as_ref(),
            state.d_ffn_shift.as_ref(),
            state.d_wkv_state.as_ref(),
        ) {
            for l in 0..state.num_layers {
                let src_att = state.att_shift_offset_elems(l, 0);
                let src_ffn = state.ffn_shift_offset_elems(l, 0);
                let src_wkv = state.wkv_state_offset_elems(l, 0);
                for slot in 1..b {
                    att.copy_from_device_range(
                        state.att_shift_offset_elems(l, slot),
                        att,
                        src_att,
                        c,
                    )?;
                    ffn.copy_from_device_range(
                        state.ffn_shift_offset_elems(l, slot),
                        ffn,
                        src_ffn,
                        c,
                    )?;
                    wkv.copy_from_device_range(
                        state.wkv_state_offset_elems(l, slot),
                        wkv,
                        src_wkv,
                        wkv_len,
                    )?;
                }
            }
        } else if let Some(cpu_states) = state.cpu_states.as_mut() {
            let src = cpu_states[0].clone();
            for st in cpu_states.iter_mut().skip(1) {
                *st = src.clone();
            }
        }
        Ok(())
    }

    /// Release oversized transient `d_logits` and `d_argmax_ids` buffers (retaining weights)
    /// so peak memory between large-batch sweep points remains tight.
    pub fn shrink_transient_scratch(&mut self) -> Result<(), CudaError> {
        if let Some(ctx) = self.engine.cuda_context().cloned()
            && self.gpu_layers.is_some()
        {
            self.d_logits = None;
            self.d_argmax_ids = None;
            if self.has_lm_head() {
                self.d_logits = Some(CudaBuf::alloc(&ctx, self.config.vocab_size)?);
                self.d_argmax_ids = Some(CudaBuf::alloc_u32(&ctx, 16)?);
            }
        }
        Ok(())
    }

    /// Zero all recurrent shift and WKV buffers in `state` on GPU (or CPU fallback).
    pub fn reset_gpu_batch_state(
        &self,
        state: &mut GpuRwkv7G1jBatchState,
    ) -> Result<(), CudaError> {
        if let (Some(ctx), Some(att), Some(ffn), Some(wkv)) = (
            self.engine.cuda_context(),
            state.d_att_shift.as_mut(),
            state.d_ffn_shift.as_mut(),
            state.d_wkv_state.as_mut(),
        ) {
            let att_len = att.len();
            let ffn_len = ffn.len();
            let wkv_len = wkv.len();
            launch_fill_zero_f32(ctx, att, att_len)?;
            launch_fill_zero_f32(ctx, ffn, ffn_len)?;
            launch_fill_zero_f32(ctx, wkv, wkv_len)?;
        } else if let Some(cpu_states) = state.cpu_states.as_mut() {
            for st in cpu_states.iter_mut() {
                *st = self.zero_state();
            }
        }
        Ok(())
    }

    fn validate_batch_state(
        &self,
        state: &GpuRwkv7G1jBatchState,
        slot: Option<usize>,
    ) -> Result<(), CudaError> {
        if state.num_layers != self.config.num_hidden_layers
            || state.hidden_size != self.config.hidden_size
            || state.num_heads != self.config.num_heads
            || state.head_dim != self.config.head_dim
        {
            return Err(CudaError::Unavailable(
                "GpuRwkv7G1jBatchState dimensions do not match model config".to_string(),
            ));
        }
        if let Some(s) = slot
            && s >= state.batch
        {
            return Err(CudaError::BufferMismatch {
                expected: state.batch,
                actual: s + 1,
            });
        }
        Ok(())
    }

    /// Upload a host `Rwkv7G1jState` into `slot` of a GPU-resident `GpuRwkv7G1jBatchState`.
    pub fn upload_state_to_batch_slot(
        &self,
        batch_state: &mut GpuRwkv7G1jBatchState,
        slot: usize,
        state: &Rwkv7G1jState,
    ) -> Result<(), CudaError> {
        self.validate_batch_state(batch_state, Some(slot))?;
        let num_layers = self.config.num_hidden_layers;
        let c = self.config.hidden_size;
        let wkv_len = batch_state.wkv_len();
        if state.att_shift.len() != num_layers
            || state.ffn_shift.len() != num_layers
            || state.wkv.len() != num_layers
        {
            return Err(CudaError::BufferMismatch {
                expected: num_layers,
                actual: state.att_shift.len(),
            });
        }
        if let (Some(d_att), Some(d_ffn), Some(d_wkv)) = (
            batch_state.d_att_shift.as_ref(),
            batch_state.d_ffn_shift.as_ref(),
            batch_state.d_wkv_state.as_ref(),
        ) {
            for l in 0..num_layers {
                if state.att_shift[l].len() != c
                    || state.ffn_shift[l].len() != c
                    || state.wkv[l].len() != wkv_len
                {
                    return Err(CudaError::BufferMismatch {
                        expected: wkv_len,
                        actual: state.wkv[l].len(),
                    });
                }
                d_att.copy_from_host_offset(
                    batch_state.att_shift_offset_elems(l, slot),
                    &state.att_shift[l],
                )?;
                d_ffn.copy_from_host_offset(
                    batch_state.ffn_shift_offset_elems(l, slot),
                    &state.ffn_shift[l],
                )?;
                d_wkv.copy_from_host_offset(
                    batch_state.wkv_state_offset_elems(l, slot),
                    &state.wkv[l],
                )?;
            }
        } else if let Some(cpu_states) = batch_state.cpu_states.as_mut() {
            cpu_states[slot] = state.clone();
        }
        Ok(())
    }

    /// Download `slot` from a GPU-resident `GpuRwkv7G1jBatchState` into a host `Rwkv7G1jState`.
    pub fn download_state_from_batch_slot(
        &self,
        batch_state: &GpuRwkv7G1jBatchState,
        slot: usize,
    ) -> Result<Rwkv7G1jState, CudaError> {
        self.validate_batch_state(batch_state, Some(slot))?;
        let mut out = self.zero_state();
        if let (Some(d_att), Some(d_ffn), Some(d_wkv)) = (
            batch_state.d_att_shift.as_ref(),
            batch_state.d_ffn_shift.as_ref(),
            batch_state.d_wkv_state.as_ref(),
        ) {
            for l in 0..self.config.num_hidden_layers {
                d_att.copy_to_host_offset(
                    batch_state.att_shift_offset_elems(l, slot),
                    &mut out.att_shift[l],
                )?;
                d_ffn.copy_to_host_offset(
                    batch_state.ffn_shift_offset_elems(l, slot),
                    &mut out.ffn_shift[l],
                )?;
                d_wkv.copy_to_host_offset(
                    batch_state.wkv_state_offset_elems(l, slot),
                    &mut out.wkv[l],
                )?;
            }
        } else if let Some(cpu_states) = batch_state.cpu_states.as_ref() {
            out = cpu_states[slot].clone();
        }
        Ok(out)
    }

    /// Advance `state` in-place over `tokens` (`O(T)` prefill or `O(1)` single-token decode) and
    /// return next-token unnormalized logits (`vocab_size`) from the final normed hidden state.
    pub fn forward_last_logits_step(
        &mut self,
        state: &mut Rwkv7G1jState,
        tokens: &[u32],
    ) -> Result<Vec<f32>, CudaError> {
        if tokens.is_empty() {
            return Err(CudaError::BufferMismatch {
                expected: 1,
                actual: 0,
            });
        }
        if !self.has_lm_head() {
            return Err(CudaError::Unavailable(
                "RWKV7 lm_head.weight not loaded; call load_lm_head() first".to_string(),
            ));
        }
        let c = self.config.hidden_size;
        let v = self.config.vocab_size;

        if self.gpu_layers.is_some() {
            for &tok in tokens {
                if tok as usize >= v {
                    return Err(CudaError::Unavailable(format!(
                        "RWKV-7 token ID {tok} out of vocab range {v}"
                    )));
                }
            }
            let ctx = self.engine.cuda_context().cloned().expect("cuda context");
            let cublas = self.engine.cublas().cloned().expect("cublas");
            let num_layers = self.config.num_hidden_layers;
            let wkv_len = self.config.num_heads * self.config.head_dim * self.config.head_dim;
            let max_chunk_t = tokens.len().min(512);
            let current_cap = self.scratch.as_ref().map_or(0, |s| s.cap_t);
            if current_cap < max_chunk_t {
                self.scratch = Some(GpuG1jScratch::new(&ctx, &self.config, max_chunk_t)?);
            }

            // Upload host state once across all chunks (0 CPU state clone!)
            {
                let scratch = self.scratch.as_mut().expect("scratch");
                for l in 0..num_layers {
                    scratch.h_att_shift[l * c..(l + 1) * c].copy_from_slice(&state.att_shift[l]);
                    scratch.h_ffn_shift[l * c..(l + 1) * c].copy_from_slice(&state.ffn_shift[l]);
                    scratch.h_wkv_state[l * wkv_len..(l + 1) * wkv_len]
                        .copy_from_slice(&state.wkv[l]);
                }
                scratch
                    .d_all_att_shift
                    .copy_from_host_prefix(&scratch.h_att_shift)?;
                scratch
                    .d_all_ffn_shift
                    .copy_from_host_prefix(&scratch.h_ffn_shift)?;
                scratch
                    .d_all_wkv_state
                    .copy_from_host_prefix(&scratch.h_wkv_state)?;
            }

            let chunks: Vec<&[u32]> = tokens.chunks(512).collect();
            let last_t = chunks.last().map_or(1, |ch| ch.len());
            for (idx, chunk) in chunks.iter().enumerate() {
                let is_last = idx + 1 == chunks.len();
                let (att_p, ffn_p, wkv_p) = {
                    let s = self.scratch.as_ref().expect("scratch");
                    (
                        s.d_all_att_shift.as_dptr(),
                        s.d_all_ffn_shift.as_dptr(),
                        s.d_all_wkv_state.as_dptr(),
                    )
                };
                self.run_sequence_chunk_gpu_dptrs(
                    att_p,
                    c,
                    ffn_p,
                    c,
                    wkv_p,
                    wkv_len,
                    true,
                    SequenceChunkInput::Tokens(chunk),
                    is_last,
                )?;
            }

            // Compute lm_head directly from GPU scratch.d_norm last row (0 hidden D2H/H2D round-trip)
            let scratch = self.scratch.as_mut().expect("scratch");
            let lm_head = self.gpu_lm_head_bf16.as_ref().expect("gpu_lm_head_bf16");
            let d_lm_hidden = self.d_lm_hidden.as_mut().expect("d_lm_hidden");
            let d_logits = self.d_logits.as_mut().expect("d_logits");
            {
                let block = 256u32;
                let mut src_p = scratch.d_norm.as_dptr();
                let mut dst_p = d_lm_hidden.as_dptr();
                let mut r_i = last_t as i32;
                let mut c_i = c as i32;
                let mut args: [*mut c_void; 4] = [
                    &mut src_p as *mut _ as *mut c_void,
                    &mut dst_p as *mut _ as *mut c_void,
                    &mut r_i as *mut _ as *mut c_void,
                    &mut c_i as *mut _ as *mut c_void,
                ];
                unsafe {
                    ctx.launch_kernel_async(
                        "copy_last_row_f32",
                        (c as u32).div_ceil(block).max(1).into_grid(),
                        (block, 1, 1),
                        0,
                        &mut args,
                    )?;
                }
            }
            gpu_linear_bf16(
                &ctx,
                &cublas,
                1,
                v,
                c,
                d_lm_hidden,
                &mut scratch.d_a_bf16,
                lm_head,
                &mut scratch.d_w_f32,
                d_logits,
            )?;

            // Sync updated state back to host struct and copy logits
            scratch
                .d_all_att_shift
                .copy_to_host_prefix(&mut scratch.h_att_shift)?;
            scratch
                .d_all_ffn_shift
                .copy_to_host_prefix(&mut scratch.h_ffn_shift)?;
            scratch
                .d_all_wkv_state
                .copy_to_host_prefix(&mut scratch.h_wkv_state)?;
            for l in 0..num_layers {
                state.att_shift[l].copy_from_slice(&scratch.h_att_shift[l * c..(l + 1) * c]);
                state.ffn_shift[l].copy_from_slice(&scratch.h_ffn_shift[l * c..(l + 1) * c]);
                state.wkv[l]
                    .copy_from_slice(&scratch.h_wkv_state[l * wkv_len..(l + 1) * wkv_len]);
            }
            let mut logits = vec![0.0_f32; v];
            d_logits.copy_to_host_prefix(&mut logits)?;
            Ok(logits)
        } else {
            let mut last_hidden = vec![0.0_f32; c];
            let chunks: Vec<&[u32]> = tokens.chunks(512).collect();
            for (idx, chunk) in chunks.iter().enumerate() {
                let need_hidden = idx + 1 == chunks.len();
                let out = self.run_sequence_chunk(state, chunk, need_hidden, false)?;
                if need_hidden {
                    let t = chunk.len();
                    last_hidden.copy_from_slice(&out[(t - 1) * c..t * c]);
                }
            }
            let w = self.cpu_lm_head_bf16.as_ref().expect("cpu_lm_head_bf16");
            let mut logits = vec![0.0_f32; v];
            for row in 0..v {
                let w_row = &w[row * c..(row + 1) * c];
                let mut sum = 0.0_f32;
                for j in 0..c {
                    sum += last_hidden[j] * bf16_to_f32_scalar(w_row[j]);
                }
                logits[row] = sum;
            }
            Ok(logits)
        }
    }

    /// Prefill `tokens` directly into `slot` of a GPU-resident `GpuRwkv7G1jBatchState` with
    /// zero state H2D/D2H transfers, returning unnormalized next-token logits `[vocab_size]`.
    pub fn prefill_gpu_state_slot(
        &mut self,
        state: &mut GpuRwkv7G1jBatchState,
        slot: usize,
        tokens: &[u32],
    ) -> Result<Vec<f32>, CudaError> {
        self.prefill_gpu_state_slot_logits_or_argmax(state, slot, tokens, true)
            .map(|(logits, _)| logits.expect("logits requested"))
    }

    /// Prefill `tokens` directly into `slot` of a GPU-resident `GpuRwkv7G1jBatchState` with
    /// zero state H2D/D2H transfers, returning ONLY the greedy argmax next-token ID (avoiding
    /// `[vocab_size]` FP32 D2H logit transfer).
    pub fn prefill_gpu_state_slot_argmax(
        &mut self,
        state: &mut GpuRwkv7G1jBatchState,
        slot: usize,
        tokens: &[u32],
    ) -> Result<u32, CudaError> {
        self.prefill_gpu_state_slot_logits_or_argmax(state, slot, tokens, false)
            .map(|(_, id)| id.expect("argmax id"))
    }

    /// Single-prompt GPU-resident `O(1)` decode step (`B = 1`) with zero state H2D/D2H transfers.
    pub fn forward_last_logits_gpu_step(
        &mut self,
        state: &mut GpuRwkv7G1jBatchState,
        token: u32,
    ) -> Result<Vec<f32>, CudaError> {
        if state.batch != 1 {
            return Err(CudaError::BufferMismatch {
                expected: 1,
                actual: state.batch,
            });
        }
        let mut all = self.forward_last_logits_batch_step(state, &[token])?;
        Ok(all.pop().expect("batch=1 logits"))
    }

    /// Batched GPU-resident 1-token decode step across `B = tokens.len()` independent sequences.
    ///
    /// Runs `M = B` `gpu_linear_bf16` projections + `rwkv7_wkv_batch_step_hd64_f32` (`grid = (B, H)`)
    /// with all shift and WKV states remaining resident on GPU (`0` state H2D/D2H transfers).
    /// Returns `B` unnormalized next-token logit vectors (`[B][vocab_size]`).
    pub fn forward_last_logits_batch_step(
        &mut self,
        state: &mut GpuRwkv7G1jBatchState,
        tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>, CudaError> {
        self.step_gpu_batch_logits_or_argmax(state, tokens, true)
            .map(|(logits, _)| logits.expect("logits requested"))
    }

    /// Batched GPU-resident 1-token decode step across `B = tokens.len()` independent sequences
    /// returning ONLY greedy argmax next-token IDs (`[B]`). Uses micro-chunked `lm_head` + argmax
    /// (`<= RWKV7_LM_HEAD_ARGMAX_CHUNK` rows in `d_logits` = `<= 32 MiB`) while keeping all `B`
    /// recurrent states simultaneously resident in GPU memory.
    pub fn step_gpu_batch_argmax(
        &mut self,
        state: &mut GpuRwkv7G1jBatchState,
        tokens: &[u32],
    ) -> Result<Vec<u32>, CudaError> {
        self.step_gpu_batch_logits_or_argmax(state, tokens, false)
            .map(|(_, ids)| ids.expect("argmax ids"))
    }

    /// Deterministically generate up to `max_new_tokens` for a single prompt using the
    /// GPU-resident `B = 1` fast path (`0` state H2D/D2H transfers + GPU argmax).
    pub fn generate_greedy(
        &mut self,
        prompt: &[u32],
        max_new_tokens: usize,
        stop_ids: &[u32],
    ) -> Result<Vec<u32>, CudaError> {
        if prompt.is_empty() {
            return Err(CudaError::BufferMismatch {
                expected: 1,
                actual: 0,
            });
        }
        if !self.has_lm_head() {
            return Err(CudaError::Unavailable(
                "RWKV7 lm_head.weight not loaded; call load_lm_head() first".to_string(),
            ));
        }
        if max_new_tokens == 0 {
            return Ok(Vec::new());
        }
        let mut state = self.alloc_gpu_batch_state(1)?;
        let (_, next_id_opt) =
            self.prefill_gpu_state_slot_logits_or_argmax(&mut state, 0, prompt, false)?;
        let mut next_id = next_id_opt.expect("argmax id");
        let mut generated = Vec::with_capacity(max_new_tokens);
        for step in 0..max_new_tokens {
            if stop_ids.contains(&next_id) {
                break;
            }
            generated.push(next_id);
            if step + 1 < max_new_tokens {
                let (_, ids_opt) =
                    self.step_gpu_batch_logits_or_argmax(&mut state, &[next_id], false)?;
                next_id = ids_opt.expect("argmax ids")[0];
            }
        }
        Ok(generated)
    }

    /// Deterministically generate up to `max_new_tokens` for a batch of variable-length prompts
    /// using GPU-resident `GpuRwkv7G1jBatchState` + batched `M = B` decode + GPU argmax.
    pub fn generate_greedy_batch(
        &mut self,
        prompts: &[Vec<u32>],
        max_new_tokens: usize,
        stop_ids: &[u32],
    ) -> Result<Vec<Vec<u32>>, CudaError> {
        if prompts.is_empty() {
            return Ok(Vec::new());
        }
        for p in prompts {
            if p.is_empty() {
                return Err(CudaError::BufferMismatch {
                    expected: 1,
                    actual: 0,
                });
            }
        }
        if !self.has_lm_head() {
            return Err(CudaError::Unavailable(
                "RWKV7 lm_head.weight not loaded; call load_lm_head() first".to_string(),
            ));
        }
        let b = prompts.len();
        if max_new_tokens == 0 {
            return Ok(vec![Vec::new(); b]);
        }

        let mut state = self.alloc_gpu_batch_state(b)?;
        let mut next_ids = Vec::with_capacity(b);
        for (slot, prompt) in prompts.iter().enumerate() {
            let (_, id_opt) =
                self.prefill_gpu_state_slot_logits_or_argmax(&mut state, slot, prompt, false)?;
            next_ids.push(id_opt.expect("argmax id"));
        }

        let mut generated: Vec<Vec<u32>> = (0..b)
            .map(|_| Vec::with_capacity(max_new_tokens))
            .collect();
        let mut finished = vec![false; b];
        let mut step_tokens = vec![0u32; b];

        for step in 0..max_new_tokens {
            let mut all_done = true;
            for bi in 0..b {
                if finished[bi] {
                    step_tokens[bi] = 0;
                    continue;
                }
                let tok = next_ids[bi];
                if stop_ids.contains(&tok) {
                    finished[bi] = true;
                    step_tokens[bi] = 0;
                } else {
                    generated[bi].push(tok);
                    step_tokens[bi] = tok;
                    all_done = false;
                }
            }
            if all_done {
                break;
            }
            if step + 1 < max_new_tokens {
                let (_, ids_opt) =
                    self.step_gpu_batch_logits_or_argmax(&mut state, &step_tokens, false)?;
                next_ids = ids_opt.expect("argmax ids");
            }
        }

        Ok(generated)
    }

    fn prefill_gpu_state_slot_logits_or_argmax(
        &mut self,
        state: &mut GpuRwkv7G1jBatchState,
        slot: usize,
        tokens: &[u32],
        return_logits: bool,
    ) -> Result<(Option<Vec<f32>>, Option<u32>), CudaError> {
        if tokens.is_empty() {
            return Err(CudaError::BufferMismatch {
                expected: 1,
                actual: 0,
            });
        }
        if !self.has_lm_head() {
            return Err(CudaError::Unavailable(
                "RWKV7 lm_head.weight not loaded; call load_lm_head() first".to_string(),
            ));
        }
        self.validate_batch_state(state, Some(slot))?;
        let c = self.config.hidden_size;
        let v = self.config.vocab_size;

        if self.gpu_layers.is_some() {
            if !state.is_gpu() {
                return Err(CudaError::Unavailable(
                    "expected GPU-resident GpuRwkv7G1jBatchState for CUDA model".to_string(),
                ));
            }
            for &tok in tokens {
                if tok as usize >= v {
                    return Err(CudaError::Unavailable(format!(
                        "RWKV-7 token ID {tok} out of vocab range {v}"
                    )));
                }
            }
            let batch = state.batch;
            let wkv_len = state.wkv_len();
            let att_base = state.att_shift_dptr(0, slot);
            let ffn_base = state.ffn_shift_dptr(0, slot);
            let wkv_base = state.wkv_state_dptr(0, slot);
            let chunks: Vec<&[u32]> = tokens.chunks(512).collect();
            let last_t = chunks.last().map_or(1, |ch| ch.len());
            for (idx, chunk) in chunks.iter().enumerate() {
                let is_last = idx + 1 == chunks.len();
                self.run_sequence_chunk_gpu_dptrs(
                    att_base,
                    batch * c,
                    ffn_base,
                    batch * c,
                    wkv_base,
                    batch * wkv_len,
                    true,
                    SequenceChunkInput::Tokens(chunk),
                    is_last,
                )?;
            }

            let ctx = self.engine.cuda_context().cloned().expect("cuda context");
            let cublas = self.engine.cublas().cloned().expect("cublas");
            if self.d_logits.as_ref().is_none_or(|b| b.len() < v) {
                self.d_logits = Some(CudaBuf::alloc(&ctx, v)?);
            }
            if !return_logits && self.d_argmax_ids.as_ref().is_none_or(|b| b.is_empty()) {
                self.d_argmax_ids = Some(CudaBuf::alloc_u32(&ctx, 16)?);
            }
            let scratch = self.scratch.as_mut().expect("scratch");
            let lm_head = self.gpu_lm_head_bf16.as_ref().expect("gpu_lm_head_bf16");
            let d_lm_hidden = self.d_lm_hidden.as_mut().expect("d_lm_hidden");
            let d_logits = self.d_logits.as_mut().expect("d_logits");
            {
                let block = 256u32;
                let mut src_p = scratch.d_norm.as_dptr();
                let mut dst_p = d_lm_hidden.as_dptr();
                let mut r_i = last_t as i32;
                let mut c_i = c as i32;
                let mut args: [*mut c_void; 4] = [
                    &mut src_p as *mut _ as *mut c_void,
                    &mut dst_p as *mut _ as *mut c_void,
                    &mut r_i as *mut _ as *mut c_void,
                    &mut c_i as *mut _ as *mut c_void,
                ];
                unsafe {
                    ctx.launch_kernel_async(
                        "copy_last_row_f32",
                        (c as u32).div_ceil(block).max(1).into_grid(),
                        (block, 1, 1),
                        0,
                        &mut args,
                    )?;
                }
            }
            gpu_linear_bf16(
                &ctx,
                &cublas,
                1,
                v,
                c,
                d_lm_hidden,
                &mut scratch.d_a_bf16,
                lm_head,
                &mut scratch.d_w_f32,
                d_logits,
            )?;
            if return_logits {
                let mut logits = vec![0.0_f32; v];
                d_logits.copy_to_host_prefix(&mut logits)?;
                Ok((Some(logits), None))
            } else {
                let d_argmax = self.d_argmax_ids.as_mut().expect("d_argmax_ids");
                launch_argmax_rows_f32(&ctx, d_logits, d_argmax, 1, v)?;
                let mut out_id = [0u32; 1];
                d_argmax.copy_to_host_u32_prefix(&mut out_id)?;
                Ok((None, Some(out_id[0])))
            }
        } else {
            let cpu_states = state
                .cpu_states
                .as_mut()
                .ok_or_else(|| CudaError::Unavailable("CPU batch states missing".to_string()))?;
            let logits = self.forward_last_logits_step(&mut cpu_states[slot], tokens)?;
            if return_logits {
                Ok((Some(logits), None))
            } else {
                Ok((None, Some(argmax_slice_f32(&logits))))
            }
        }
    }

    fn step_gpu_batch_logits_or_argmax(
        &mut self,
        state: &mut GpuRwkv7G1jBatchState,
        tokens: &[u32],
        return_logits: bool,
    ) -> Result<BatchLogitsOrArgmax, CudaError> {
        self.validate_batch_state(state, None)?;
        let b = tokens.len();
        if b == 0 || b != state.batch {
            return Err(CudaError::BufferMismatch {
                expected: state.batch,
                actual: b,
            });
        }
        if !self.has_lm_head() {
            return Err(CudaError::Unavailable(
                "RWKV7 lm_head.weight not loaded; call load_lm_head() first".to_string(),
            ));
        }

        let c = self.config.hidden_size;
        let v = self.config.vocab_size;

        if self.is_cuda() {
            if !state.is_gpu() {
                return Err(CudaError::Unavailable(
                    "expected GPU-resident GpuRwkv7G1jBatchState for CUDA model".to_string(),
                ));
            }
            for &tok in tokens {
                if tok as usize >= v {
                    return Err(CudaError::Unavailable(format!(
                        "RWKV-7 token ID {tok} out of vocab range {v}"
                    )));
                }
            }
            let ctx = self.engine.cuda_context().cloned().expect("cuda context");
            let cublas = self.engine.cublas().cloned().expect("cublas");
            let current_cap = self.scratch.as_ref().map_or(0, |s| s.cap_t);
            if current_cap < b {
                self.scratch = None;
                self.scratch = Some(GpuG1jScratch::new(&ctx, &self.config, b)?);
            }
            let logits_rows = if return_logits {
                b
            } else {
                b.min(RWKV7_LM_HEAD_ARGMAX_CHUNK)
            };
            if self
                .d_logits
                .as_ref()
                .is_none_or(|buf| buf.len() < logits_rows * v)
            {
                self.d_logits = None;
                self.d_logits = Some(CudaBuf::alloc(&ctx, logits_rows * v)?);
            }
            if !return_logits
                && self
                    .d_argmax_ids
                    .as_ref()
                    .is_none_or(|buf| buf.len() < b)
            {
                self.d_argmax_ids = None;
                self.d_argmax_ids = Some(CudaBuf::alloc_u32(&ctx, b.max(16))?);
            }

            let gpu_layers = self.gpu_layers.as_ref().expect("gpu_layers");
            let gpu_embed = self.gpu_embed_bf16.as_ref().expect("gpu_embed_bf16");
            let fnw = self.gpu_final_norm_w.as_ref().expect("gpu_final_norm_w");
            let fnb = self.gpu_final_norm_b.as_ref().expect("gpu_final_norm_b");
            let lm_head = self.gpu_lm_head_bf16.as_ref().expect("gpu_lm_head_bf16");
            let scratch = self.scratch.as_mut().expect("scratch");
            let d_logits = self.d_logits.as_mut().expect("d_logits");

            let heads = self.config.num_heads;
            let hd = self.config.head_dim;
            let ffn = self.config.intermediate_size;
            let eps = self.config.norm_eps;
            let block = 256u32;
            let bc = b * c;
            let grid_bc = (bc as u32).div_ceil(block).max(1);

            scratch.d_token_ids.copy_from_host_u32_prefix(tokens)?;
            {
                let mut emb_p = gpu_embed.as_dptr();
                let mut ids_p = scratch.d_token_ids.as_dptr();
                let mut out_p = scratch.d_x.as_dptr();
                let mut b_i = b as i32;
                let mut c_i = c as i32;
                let mut args: [*mut c_void; 5] = [
                    &mut emb_p as *mut _ as *mut c_void,
                    &mut ids_p as *mut _ as *mut c_void,
                    &mut out_p as *mut _ as *mut c_void,
                    &mut b_i as *mut _ as *mut c_void,
                    &mut c_i as *mut _ as *mut c_void,
                ];
                unsafe {
                    ctx.launch_kernel_async(
                        "embed_lookup_bf16_to_f32",
                        (grid_bc, 1, 1),
                        (block, 1, 1),
                        0,
                        &mut args,
                    )?;
                }
            }

            for (l, layer) in gpu_layers.iter().enumerate() {
                let att_shift_dptr = state.att_shift_dptr(l, 0);
                let ffn_shift_dptr = state.ffn_shift_dptr(l, 0);
                let wkv_state_dptr = state.wkv_state_dptr(l, 0);

                if l == 0
                    && let (Some(pw), Some(pb)) = (&layer.pre_norm_w, &layer.pre_norm_b)
                {
                    launch_layernorm_1d(
                        &ctx,
                        &scratch.d_x,
                        pw,
                        pb,
                        &mut scratch.d_norm,
                        b,
                        c,
                        eps,
                    )?;
                    std::mem::swap(&mut scratch.d_x, &mut scratch.d_norm);
                }

                // 1. attn_norm
                launch_layernorm_1d(
                    &ctx,
                    &scratch.d_x,
                    &layer.attn_norm_w,
                    &layer.attn_norm_b,
                    &mut scratch.d_norm,
                    b,
                    c,
                    eps,
                )?;

                // r = r_proj(batch_mix(x_r))
                rwkv7_batch_shift_and_linear(
                    &ctx,
                    &cublas,
                    b,
                    c,
                    c,
                    &scratch.d_norm,
                    att_shift_dptr,
                    &layer.x_r,
                    &mut scratch.d_mixed,
                    &mut scratch.d_a_bf16,
                    &layer.r_proj,
                    &mut scratch.d_w_f32,
                    &mut scratch.d_r,
                )?;

                // k = k_proj(batch_mix(x_k))
                rwkv7_batch_shift_and_linear(
                    &ctx,
                    &cublas,
                    b,
                    c,
                    c,
                    &scratch.d_norm,
                    att_shift_dptr,
                    &layer.x_k,
                    &mut scratch.d_mixed,
                    &mut scratch.d_a_bf16,
                    &layer.k_proj,
                    &mut scratch.d_w_f32,
                    &mut scratch.d_k,
                )?;

                // v = v_proj(batch_mix(x_v)) (+ v_first mix for l > 0)
                rwkv7_batch_shift_and_linear(
                    &ctx,
                    &cublas,
                    b,
                    c,
                    c,
                    &scratch.d_norm,
                    att_shift_dptr,
                    &layer.x_v,
                    &mut scratch.d_mixed,
                    &mut scratch.d_a_bf16,
                    &layer.v_proj,
                    &mut scratch.d_w_f32,
                    &mut scratch.d_v,
                )?;
                if l == 0 {
                    scratch
                        .d_v_first
                        .copy_from_device_prefix(&scratch.d_v, bc)?;
                } else if let (Some(vl0), Some(vl2), Some(vlb)) =
                    (&layer.v_lora0, &layer.v_lora2, &layer.v_lora2_b)
                {
                    let vr = self.config.v_low_rank_dim;
                    gpu_linear_bf16_preconverted(
                        &ctx,
                        &cublas,
                        b,
                        vr,
                        c,
                        &scratch.d_mixed,
                        &scratch.d_a_bf16,
                        vl0,
                        &mut scratch.d_w_f32,
                        &mut scratch.d_low,
                    )?;
                    gpu_linear_bf16(
                        &ctx,
                        &cublas,
                        b,
                        c,
                        vr,
                        &scratch.d_low,
                        &mut scratch.d_a_bf16,
                        vl2,
                        &mut scratch.d_w_f32,
                        &mut scratch.d_proj,
                    )?;
                    let mut v_p = scratch.d_v.as_dptr();
                    let mut vf_p = scratch.d_v_first.as_dptr();
                    let mut vg_p = scratch.d_proj.as_dptr();
                    let mut vb_p = vlb.as_dptr();
                    let mut b_i = b as i32;
                    let mut c_i = c as i32;
                    let mut args: [*mut c_void; 6] = [
                        &mut v_p as *mut _ as *mut c_void,
                        &mut vf_p as *mut _ as *mut c_void,
                        &mut vg_p as *mut _ as *mut c_void,
                        &mut vb_p as *mut _ as *mut c_void,
                        &mut b_i as *mut _ as *mut c_void,
                        &mut c_i as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        ctx.launch_kernel_async(
                            "rwkv7_v_mix_seq_f32",
                            (grid_bc, 1, 1),
                            (block, 1, 1),
                            0,
                            &mut args,
                        )?;
                    }
                }

                // w = exp(-0.60653067 * sigmoid(w_lora2(tanh(w_lora0(batch_mix(x_w)))) + b))
                let wr = self.config.decay_low_rank_dim;
                rwkv7_batch_shift_and_linear(
                    &ctx,
                    &cublas,
                    b,
                    wr,
                    c,
                    &scratch.d_norm,
                    att_shift_dptr,
                    &layer.x_w,
                    &mut scratch.d_mixed,
                    &mut scratch.d_a_bf16,
                    &layer.w_lora0,
                    &mut scratch.d_w_f32,
                    &mut scratch.d_low,
                )?;
                {
                    let mut low_p = scratch.d_low.as_dptr();
                    let mut n_low = (b * wr) as i32;
                    let mut args: [*mut c_void; 2] = [
                        &mut low_p as *mut _ as *mut c_void,
                        &mut n_low as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        ctx.launch_kernel_async(
                            "tanh_inplace_f32",
                            ((b * wr) as u32).div_ceil(block).max(1).into_grid(),
                            (block, 1, 1),
                            0,
                            &mut args,
                        )?;
                    }
                }
                gpu_linear_bf16(
                    &ctx,
                    &cublas,
                    b,
                    c,
                    wr,
                    &scratch.d_low,
                    &mut scratch.d_a_bf16,
                    &layer.w_lora2,
                    &mut scratch.d_w_f32,
                    &mut scratch.d_proj,
                )?;
                {
                    let mut wr_p = scratch.d_proj.as_dptr();
                    let mut wb_p = layer.w_lora2_b.as_dptr();
                    let mut we_p = scratch.d_w.as_dptr();
                    let mut b_i = b as i32;
                    let mut c_i = c as i32;
                    let mut args: [*mut c_void; 5] = [
                        &mut wr_p as *mut _ as *mut c_void,
                        &mut wb_p as *mut _ as *mut c_void,
                        &mut we_p as *mut _ as *mut c_void,
                        &mut b_i as *mut _ as *mut c_void,
                        &mut c_i as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        ctx.launch_kernel_async(
                            "rwkv7_decay_exp_seq_f32",
                            (grid_bc, 1, 1),
                            (block, 1, 1),
                            0,
                            &mut args,
                        )?;
                    }
                }

                // a = sigmoid(a_lora2(a_lora0(batch_mix(x_a))) + b)
                let ar = self.config.a_low_rank_dim;
                rwkv7_batch_shift_and_linear(
                    &ctx,
                    &cublas,
                    b,
                    ar,
                    c,
                    &scratch.d_norm,
                    att_shift_dptr,
                    &layer.x_a,
                    &mut scratch.d_mixed,
                    &mut scratch.d_a_bf16,
                    &layer.a_lora0,
                    &mut scratch.d_w_f32,
                    &mut scratch.d_low,
                )?;
                gpu_linear_bf16(
                    &ctx,
                    &cublas,
                    b,
                    c,
                    ar,
                    &scratch.d_low,
                    &mut scratch.d_a_bf16,
                    &layer.a_lora2,
                    &mut scratch.d_w_f32,
                    &mut scratch.d_proj,
                )?;
                {
                    let mut ar_p = scratch.d_proj.as_dptr();
                    let mut ab_p = layer.a_lora2_b.as_dptr();
                    let mut ao_p = scratch.d_a.as_dptr();
                    let mut b_i = b as i32;
                    let mut c_i = c as i32;
                    let mut args: [*mut c_void; 5] = [
                        &mut ar_p as *mut _ as *mut c_void,
                        &mut ab_p as *mut _ as *mut c_void,
                        &mut ao_p as *mut _ as *mut c_void,
                        &mut b_i as *mut _ as *mut c_void,
                        &mut c_i as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        ctx.launch_kernel_async(
                            "rwkv7_a_act_seq_f32",
                            (grid_bc, 1, 1),
                            (block, 1, 1),
                            0,
                            &mut args,
                        )?;
                    }
                }

                // g = g_lora2(sigmoid(g_lora0(batch_mix(x_g))))
                let gr = self.config.gate_low_rank_dim;
                rwkv7_batch_shift_and_linear(
                    &ctx,
                    &cublas,
                    b,
                    gr,
                    c,
                    &scratch.d_norm,
                    att_shift_dptr,
                    &layer.x_g,
                    &mut scratch.d_mixed,
                    &mut scratch.d_a_bf16,
                    &layer.g_lora0,
                    &mut scratch.d_w_f32,
                    &mut scratch.d_low,
                )?;
                {
                    let mut low_p = scratch.d_low.as_dptr();
                    let mut n_low = (b * gr) as i32;
                    let mut args: [*mut c_void; 2] = [
                        &mut low_p as *mut _ as *mut c_void,
                        &mut n_low as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        ctx.launch_kernel_async(
                            "sigmoid_inplace_f32",
                            ((b * gr) as u32).div_ceil(block).max(1).into_grid(),
                            (block, 1, 1),
                            0,
                            &mut args,
                        )?;
                    }
                }
                gpu_linear_bf16(
                    &ctx,
                    &cublas,
                    b,
                    c,
                    gr,
                    &scratch.d_low,
                    &mut scratch.d_a_bf16,
                    &layer.g_lora2,
                    &mut scratch.d_w_f32,
                    &mut scratch.d_g,
                )?;

                // Update GPU-resident att_shift[l, 0..B, :] = d_norm[0..B, :] in-place
                launch_copy_f32(&ctx, scratch.d_norm.as_dptr(), att_shift_dptr, bc)?;

                // Prep kk and k_a scaling (1 warp per (b, h))
                {
                    let total_bh = (b * heads) as u32;
                    let mut k_p = scratch.d_k.as_dptr();
                    let mut a_p = scratch.d_a.as_dptr();
                    let mut kk_w_p = layer.k_k.as_dptr();
                    let mut ka_w_p = layer.k_a.as_dptr();
                    let mut kk_out_p = scratch.d_kk.as_dptr();
                    let mut b_i = b as i32;
                    let mut h_i = heads as i32;
                    let mut hd_i = hd as i32;
                    let mut args: [*mut c_void; 8] = [
                        &mut k_p as *mut _ as *mut c_void,
                        &mut a_p as *mut _ as *mut c_void,
                        &mut kk_w_p as *mut _ as *mut c_void,
                        &mut ka_w_p as *mut _ as *mut c_void,
                        &mut kk_out_p as *mut _ as *mut c_void,
                        &mut b_i as *mut _ as *mut c_void,
                        &mut h_i as *mut _ as *mut c_void,
                        &mut hd_i as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        ctx.launch_kernel_async(
                            "rwkv7_prep_kk_k_seq_f32",
                            total_bh.div_ceil(8).max(1).into_grid(),
                            (block, 1, 1),
                            0,
                            &mut args,
                        )?;
                    }
                }

                // Batched GPU-resident WKV step: grid = (B, H)
                {
                    let mut s_p = wkv_state_dptr;
                    let mut w_p = scratch.d_w.as_dptr();
                    let mut kk_p = scratch.d_kk.as_dptr();
                    let mut a_p = scratch.d_a.as_dptr();
                    let mut k_p = scratch.d_k.as_dptr();
                    let mut v_p = scratch.d_v.as_dptr();
                    let mut r_p = scratch.d_r.as_dptr();
                    let mut y_p = scratch.d_y.as_dptr();
                    let mut b_i = b as i32;
                    let mut h_i = heads as i32;
                    let mut hd_i = hd as i32;
                    if hd == 64 {
                        let mut args: [*mut c_void; 10] = [
                            &mut s_p as *mut _ as *mut c_void,
                            &mut w_p as *mut _ as *mut c_void,
                            &mut kk_p as *mut _ as *mut c_void,
                            &mut a_p as *mut _ as *mut c_void,
                            &mut k_p as *mut _ as *mut c_void,
                            &mut v_p as *mut _ as *mut c_void,
                            &mut r_p as *mut _ as *mut c_void,
                            &mut y_p as *mut _ as *mut c_void,
                            &mut b_i as *mut _ as *mut c_void,
                            &mut h_i as *mut _ as *mut c_void,
                        ];
                        unsafe {
                            ctx.launch_kernel_async(
                                "rwkv7_wkv_batch_step_hd64_f32",
                                (b as u32, heads as u32, 1),
                                (64, 1, 1),
                                0,
                                &mut args,
                            )?;
                        }
                    } else {
                        let mut args: [*mut c_void; 11] = [
                            &mut s_p as *mut _ as *mut c_void,
                            &mut w_p as *mut _ as *mut c_void,
                            &mut kk_p as *mut _ as *mut c_void,
                            &mut a_p as *mut _ as *mut c_void,
                            &mut k_p as *mut _ as *mut c_void,
                            &mut v_p as *mut _ as *mut c_void,
                            &mut r_p as *mut _ as *mut c_void,
                            &mut y_p as *mut _ as *mut c_void,
                            &mut b_i as *mut _ as *mut c_void,
                            &mut h_i as *mut _ as *mut c_void,
                            &mut hd_i as *mut _ as *mut c_void,
                        ];
                        unsafe {
                            ctx.launch_kernel_async(
                                "rwkv7_wkv_batch_step_f32",
                                (b as u32, heads as u32, 1),
                                (hd as u32, 1, 1),
                                0,
                                &mut args,
                            )?;
                        }
                    }
                }

                // GroupNorm + r_k bonus + * g (1 warp per (b, h))
                {
                    let total_bh = (b * heads) as u32;
                    let mut y_p = scratch.d_y.as_dptr();
                    let mut r_p = scratch.d_r.as_dptr();
                    let mut k_p = scratch.d_k.as_dptr();
                    let mut v_p = scratch.d_v.as_dptr();
                    let mut g_p = scratch.d_g.as_dptr();
                    let mut rk_p = layer.r_k.as_dptr();
                    let mut gnw_p = layer.g_norm_w.as_dptr();
                    let mut gnb_p = layer.g_norm_b.as_dptr();
                    let mut b_i = b as i32;
                    let mut h_i = heads as i32;
                    let mut hd_i = hd as i32;
                    let mut geps = (hd as f32) * eps;
                    let mut args: [*mut c_void; 12] = [
                        &mut y_p as *mut _ as *mut c_void,
                        &mut r_p as *mut _ as *mut c_void,
                        &mut k_p as *mut _ as *mut c_void,
                        &mut v_p as *mut _ as *mut c_void,
                        &mut g_p as *mut _ as *mut c_void,
                        &mut rk_p as *mut _ as *mut c_void,
                        &mut gnw_p as *mut _ as *mut c_void,
                        &mut gnb_p as *mut _ as *mut c_void,
                        &mut b_i as *mut _ as *mut c_void,
                        &mut h_i as *mut _ as *mut c_void,
                        &mut hd_i as *mut _ as *mut c_void,
                        &mut geps as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        ctx.launch_kernel_async(
                            "rwkv7_gnorm_bonus_gate_seq_f32",
                            total_bh.div_ceil(8).max(1).into_grid(),
                            (block, 1, 1),
                            0,
                            &mut args,
                        )?;
                    }
                }

                // x += o_proj(y)
                gpu_linear_bf16(
                    &ctx,
                    &cublas,
                    b,
                    c,
                    c,
                    &scratch.d_y,
                    &mut scratch.d_a_bf16,
                    &layer.o_proj,
                    &mut scratch.d_w_f32,
                    &mut scratch.d_proj,
                )?;
                launch_vector_add(&ctx, &mut scratch.d_x, &scratch.d_proj, bc)?;

                // FFN: ffn_norm -> batch_shift -> key -> sqrelu -> val -> x += out
                launch_layernorm_1d(
                    &ctx,
                    &scratch.d_x,
                    &layer.ffn_norm_w,
                    &layer.ffn_norm_b,
                    &mut scratch.d_norm,
                    b,
                    c,
                    eps,
                )?;
                rwkv7_batch_shift_and_linear(
                    &ctx,
                    &cublas,
                    b,
                    ffn,
                    c,
                    &scratch.d_norm,
                    ffn_shift_dptr,
                    &layer.ffn_x_k,
                    &mut scratch.d_mixed,
                    &mut scratch.d_a_bf16,
                    &layer.ffn_key,
                    &mut scratch.d_w_f32,
                    &mut scratch.d_ffn,
                )?;
                launch_copy_f32(&ctx, scratch.d_norm.as_dptr(), ffn_shift_dptr, bc)?;
                {
                    let mut fk_p = scratch.d_ffn.as_dptr();
                    let mut fk_o = scratch.d_ffn.as_dptr();
                    let mut n_ffn = (b * ffn) as i32;
                    let mut args: [*mut c_void; 3] = [
                        &mut fk_p as *mut _ as *mut c_void,
                        &mut fk_o as *mut _ as *mut c_void,
                        &mut n_ffn as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        ctx.launch_kernel_async(
                            "squared_relu_f32",
                            ((b * ffn) as u32).div_ceil(block).max(1).into_grid(),
                            (block, 1, 1),
                            0,
                            &mut args,
                        )?;
                    }
                }
                gpu_linear_bf16(
                    &ctx,
                    &cublas,
                    b,
                    c,
                    ffn,
                    &scratch.d_ffn,
                    &mut scratch.d_a_bf16,
                    &layer.ffn_val,
                    &mut scratch.d_w_f32,
                    &mut scratch.d_proj,
                )?;
                launch_vector_add(&ctx, &mut scratch.d_x, &scratch.d_proj, bc)?;

                // Spawned sparse channel_mix experts (E -> E + k): 0.0 drift at birth when val_bf16 == 0.
                for exp in &layer.extra_ffn_experts {
                    let eh = exp.hidden_dim;
                    gpu_linear_bf16(
                        &ctx,
                        &cublas,
                        b,
                        eh,
                        c,
                        &scratch.d_norm,
                        &mut scratch.d_a_bf16,
                        &exp.key_bf16,
                        &mut scratch.d_w_f32,
                        &mut scratch.d_ffn,
                    )?;
                    {
                        let mut fk_p = scratch.d_ffn.as_dptr();
                        let mut fk_o = scratch.d_ffn.as_dptr();
                        let mut n_eh = (b * eh) as i32;
                        let mut args: [*mut c_void; 3] = [
                            &mut fk_p as *mut _ as *mut c_void,
                            &mut fk_o as *mut _ as *mut c_void,
                            &mut n_eh as *mut _ as *mut c_void,
                        ];
                        unsafe {
                            ctx.launch_kernel_async(
                                "squared_relu_f32",
                                ((b * eh) as u32).div_ceil(block).max(1).into_grid(),
                                (block, 1, 1),
                                0,
                                &mut args,
                            )?;
                        }
                    }
                    gpu_linear_bf16(
                        &ctx,
                        &cublas,
                        b,
                        c,
                        eh,
                        &scratch.d_ffn,
                        &mut scratch.d_a_bf16,
                        &exp.val_bf16,
                        &mut scratch.d_w_f32,
                        &mut scratch.d_proj,
                    )?;
                    if let Some(ref batch_scales) = exp.locked_batch_gates
                        && batch_scales.len() == b
                    {
                        launch_row_scaled_residual_add(
                            &ctx,
                            &mut scratch.d_x,
                            &scratch.d_proj,
                            batch_scales,
                            b,
                            c,
                        )?;
                    } else if let Some(locked_g) = exp.locked_gate_override {
                        launch_scaled_residual_add(&ctx, &mut scratch.d_x, &scratch.d_proj, locked_g, bc)?;
                    } else {
                        launch_gated_residual_add(
                            &ctx,
                            &mut scratch.d_x,
                            &scratch.d_proj,
                            &scratch.d_norm,
                            &exp.router_w,
                            exp.router_bias,
                            b,
                            c,
                        )?;
                    }
                }
            }

            // Final LayerNorm + batched lm_head
            // Note: scratch.d_norm holds the exact [B, C] post-norm hidden states (preserved intact
            // for `last_batch_post_norm_hidden`). For `!return_logits` with `B > RWKV7_LM_HEAD_ARGMAX_CHUNK`,
            // micro-chunk ONLY the lm_head + argmax step via `scratch.d_mixed` so `d_logits` stays
            // capped at `128 * V * 4 B = 32 MiB` while all `B` recurrent states remain GPU-resident.
            launch_layernorm_1d(&ctx, &scratch.d_x, fnw, fnb, &mut scratch.d_norm, b, c, eps)?;
            if b == 1 {
                self.last_single_step_rows = 1;
            }

            if return_logits {
                gpu_linear_bf16(
                    &ctx,
                    &cublas,
                    b,
                    v,
                    c,
                    &scratch.d_norm,
                    &mut scratch.d_a_bf16,
                    lm_head,
                    &mut scratch.d_w_f32,
                    d_logits,
                )?;
                let mut flat = vec![0.0_f32; b * v];
                d_logits.copy_to_host_prefix(&mut flat)?;
                let mut rows = Vec::with_capacity(b);
                for bi in 0..b {
                    rows.push(flat[bi * v..(bi + 1) * v].to_vec());
                }
                Ok((Some(rows), None))
            } else {
                let d_argmax = self.d_argmax_ids.as_mut().expect("d_argmax_ids");
                if b <= RWKV7_LM_HEAD_ARGMAX_CHUNK {
                    gpu_linear_bf16(
                        &ctx,
                        &cublas,
                        b,
                        v,
                        c,
                        &scratch.d_norm,
                        &mut scratch.d_a_bf16,
                        lm_head,
                        &mut scratch.d_w_f32,
                        d_logits,
                    )?;
                    launch_argmax_rows_f32(&ctx, d_logits, d_argmax, b, v)?;
                } else {
                    let argmax_base = d_argmax.as_dptr();
                    let mut start = 0usize;
                    while start < b {
                        let chunk = (b - start).min(RWKV7_LM_HEAD_ARGMAX_CHUNK);
                        scratch.d_mixed.copy_from_device_range(
                            0,
                            &scratch.d_norm,
                            start * c,
                            chunk * c,
                        )?;
                        gpu_linear_bf16(
                            &ctx,
                            &cublas,
                            chunk,
                            v,
                            c,
                            &scratch.d_mixed,
                            &mut scratch.d_a_bf16,
                            lm_head,
                            &mut scratch.d_w_f32,
                            d_logits,
                        )?;
                        let out_dptr =
                            argmax_base + ((start * std::mem::size_of::<u32>()) as u64);
                        launch_argmax_rows_f32_dptr(
                            &ctx,
                            d_logits.as_dptr(),
                            out_dptr,
                            chunk,
                            v,
                        )?;
                        start += chunk;
                    }
                }
                let mut out_ids = vec![0u32; b];
                d_argmax.copy_to_host_u32_prefix(&mut out_ids)?;
                Ok((None, Some(out_ids)))
            }
        } else {
            let cpu_states = state
                .cpu_states
                .as_mut()
                .ok_or_else(|| CudaError::Unavailable("CPU batch states missing".to_string()))?;
            let mut all_logits = if return_logits {
                Some(Vec::with_capacity(b))
            } else {
                None
            };
            let mut all_ids = if return_logits {
                None
            } else {
                Some(Vec::with_capacity(b))
            };
            let mut batch_post_hidden = Vec::with_capacity(b * c);
            for (bi, &tok) in tokens.iter().enumerate() {
                self.active_cpu_batch_slot = Some(bi);
                let step_res = self.forward_last_logits_step(&mut cpu_states[bi], &[tok]);
                self.active_cpu_batch_slot = None;
                let logits = step_res?;
                batch_post_hidden.extend_from_slice(&self.last_cpu_post_norm_hidden);
                if let Some(rows) = all_logits.as_mut() {
                    rows.push(logits);
                } else if let Some(ids) = all_ids.as_mut() {
                    ids.push(argmax_slice_f32(&logits));
                }
            }
            self.last_cpu_batch_post_norm_hidden = batch_post_hidden;
            Ok((all_logits, all_ids))
        }
    }

    pub fn zero_state(&self) -> Rwkv7G1jState {
        Rwkv7G1jState::zeros(
            self.config.num_hidden_layers,
            self.config.hidden_size,
            self.config.num_heads,
            self.config.head_dim,
        )
    }

    pub fn is_cuda(&self) -> bool {
        self.gpu_layers.is_some()
    }

    pub fn num_layers(&self) -> usize {
        self.config.num_hidden_layers
    }

    /// Advance `state` in-place over `tokens` (processing in sequence chunks on GPU).
    pub fn ingest_tokens(
        &mut self,
        state: &mut Rwkv7G1jState,
        tokens: &[u32],
    ) -> Result<(), CudaError> {
        if tokens.is_empty() {
            return Ok(());
        }
        // Process in chunks of at most 512 tokens to bound scratch memory cleanly
        for chunk in tokens.chunks(512) {
            let _ = self.run_sequence_chunk(state, chunk, false, false)?;
        }
        Ok(())
    }

    /// Read a single native input embedding row `token_id` (`[hidden_size]` f32) from
    /// `model.embeddings.weight` (GPU or CPU).
    pub fn embed_token_f32(&self, token_id: u32) -> Result<Vec<f32>, CudaError> {
        let idx = token_id as usize;
        let c = self.config.hidden_size;
        if idx >= self.config.vocab_size {
            return Err(CudaError::Unavailable(format!(
                "RWKV-7 token ID {token_id} out of vocab range {}",
                self.config.vocab_size
            )));
        }
        let mut row_u16 = vec![0u16; c];
        if let Some(gpu_embed) = &self.gpu_embed_bf16 {
            gpu_embed.copy_to_host_u16_offset(idx * c, &mut row_u16)?;
        } else {
            row_u16.copy_from_slice(&self.embeddings_bf16[idx * c..(idx + 1) * c]);
        }
        Ok(row_u16.into_iter().map(bf16_to_f32_scalar).collect())
    }

    /// Read native input embedding rows for `tokens` as a contiguous `[tokens.len() * hidden_size]` f32 buffer.
    pub fn embed_tokens_f32(&self, tokens: &[u32]) -> Result<Vec<f32>, CudaError> {
        let c = self.config.hidden_size;
        let mut out = Vec::with_capacity(tokens.len() * c);
        for &tok in tokens {
            out.extend_from_slice(&self.embed_token_f32(tok)?);
        }
        Ok(out)
    }

    /// Mean L2 norm of native `model.embeddings.weight` rows sampled deterministically across the vocabulary.
    pub fn mean_embedding_norm(&self, sample_count: usize) -> Result<f32, CudaError> {
        let v = self.config.vocab_size;
        if v == 0 {
            return Err(CudaError::Unavailable(
                "RWKV-7 vocab_size is zero".to_string(),
            ));
        }
        let count = sample_count.clamp(1, v);
        let step = (v / count).max(1);
        let mut sum_norm = 0.0_f64;
        let mut used = 0usize;
        let mut idx = 0usize;
        while used < count && idx < v {
            let row = self.embed_token_f32(idx as u32)?;
            let norm = row
                .iter()
                .map(|&x| (x as f64) * (x as f64))
                .sum::<f64>()
                .sqrt();
            sum_norm += norm;
            used += 1;
            idx += step;
        }
        Ok((sum_norm / (used.max(1) as f64)) as f32)
    }

    /// Feed continuous Layer-0 soft embedding vectors (`[seq_len, hidden_size]` row-major `f32`)
    /// directly through `ln0` (`pre_norm`) -> all `num_hidden_layers` RWKV-7 layers -> final `model.norm`,
    /// updating `state` in-place and returning `[seq_len * hidden_size]` final normed hidden states.
    pub fn ingest_soft_embeddings(
        &mut self,
        embeds_f32: &[f32],
        seq_len: usize,
        state: &mut Rwkv7G1jState,
    ) -> Result<Vec<f32>, CudaError> {
        let c = self.config.hidden_size;
        if seq_len == 0 || embeds_f32.len() != seq_len * c {
            return Err(CudaError::BufferMismatch {
                expected: seq_len.max(1) * c,
                actual: embeds_f32.len(),
            });
        }
        let num_layers = self.config.num_hidden_layers;
        let wkv_len = self.config.num_heads * self.config.head_dim * self.config.head_dim;
        if state.att_shift.len() != num_layers
            || state.ffn_shift.len() != num_layers
            || state.wkv.len() != num_layers
        {
            return Err(CudaError::BufferMismatch {
                expected: num_layers,
                actual: state.att_shift.len(),
            });
        }

        if self.gpu_layers.is_some() {
            let ctx = self.engine.cuda_context().cloned().expect("cuda context");
            let max_chunk_t = seq_len.min(512);
            let current_cap = self.scratch.as_ref().map_or(0, |s| s.cap_t);
            if current_cap < max_chunk_t {
                self.scratch = Some(GpuG1jScratch::new(&ctx, &self.config, max_chunk_t)?);
            }

            // Upload host state once across all chunks.
            {
                let scratch = self.scratch.as_mut().expect("scratch");
                for l in 0..num_layers {
                    scratch.h_att_shift[l * c..(l + 1) * c].copy_from_slice(&state.att_shift[l]);
                    scratch.h_ffn_shift[l * c..(l + 1) * c].copy_from_slice(&state.ffn_shift[l]);
                    scratch.h_wkv_state[l * wkv_len..(l + 1) * wkv_len]
                        .copy_from_slice(&state.wkv[l]);
                }
                scratch
                    .d_all_att_shift
                    .copy_from_host_prefix(&scratch.h_att_shift)?;
                scratch
                    .d_all_ffn_shift
                    .copy_from_host_prefix(&scratch.h_ffn_shift)?;
                scratch
                    .d_all_wkv_state
                    .copy_from_host_prefix(&scratch.h_wkv_state)?;
            }

            let mut all_hidden = Vec::with_capacity(seq_len * c);
            let mut offset = 0usize;
            while offset < seq_len {
                let chunk_t = (seq_len - offset).min(512);
                let chunk_slice = &embeds_f32[offset * c..(offset + chunk_t) * c];
                let (att_p, ffn_p, wkv_p) = {
                    let s = self.scratch.as_ref().expect("scratch");
                    (
                        s.d_all_att_shift.as_dptr(),
                        s.d_all_ffn_shift.as_dptr(),
                        s.d_all_wkv_state.as_dptr(),
                    )
                };
                self.run_sequence_chunk_gpu_dptrs(
                    att_p,
                    c,
                    ffn_p,
                    c,
                    wkv_p,
                    wkv_len,
                    true,
                    SequenceChunkInput::SoftEmbeddings(chunk_slice, chunk_t),
                    true,
                )?;
                let scratch = self.scratch.as_ref().expect("scratch");
                let mut chunk_out = vec![0.0_f32; chunk_t * c];
                scratch.d_norm.copy_to_host_prefix(&mut chunk_out)?;
                all_hidden.extend_from_slice(&chunk_out);
                offset += chunk_t;
            }

            // Download updated state once after all chunks.
            let scratch = self.scratch.as_mut().expect("scratch");
            scratch
                .d_all_att_shift
                .copy_to_host_prefix(&mut scratch.h_att_shift)?;
            scratch
                .d_all_ffn_shift
                .copy_to_host_prefix(&mut scratch.h_ffn_shift)?;
            scratch
                .d_all_wkv_state
                .copy_to_host_prefix(&mut scratch.h_wkv_state)?;
            for l in 0..num_layers {
                state.att_shift[l].copy_from_slice(&scratch.h_att_shift[l * c..(l + 1) * c]);
                state.ffn_shift[l].copy_from_slice(&scratch.h_ffn_shift[l * c..(l + 1) * c]);
                state.wkv[l]
                    .copy_from_slice(&scratch.h_wkv_state[l * wkv_len..(l + 1) * wkv_len]);
            }
            Ok(all_hidden)
        } else {
            let mut all_hidden = Vec::with_capacity(seq_len * c);
            let mut offset = 0usize;
            while offset < seq_len {
                let chunk_t = (seq_len - offset).min(512);
                let chunk_slice = &embeds_f32[offset * c..(offset + chunk_t) * c];
                let chunk_out = self.run_sequence_chunk_cpu(state, chunk_slice, chunk_t, true)?;
                all_hidden.extend_from_slice(&chunk_out);
                offset += chunk_t;
            }
            Ok(all_hidden)
        }
    }

    /// Async device-to-device copy of a single recurrent state slot between `GpuRwkv7G1jBatchState`s
    /// (zero host round-trip).
    pub fn copy_gpu_batch_slot(
        &self,
        src: &GpuRwkv7G1jBatchState,
        src_slot: usize,
        dst: &mut GpuRwkv7G1jBatchState,
        dst_slot: usize,
    ) -> Result<(), CudaError> {
        self.validate_batch_state(src, Some(src_slot))?;
        self.validate_batch_state(dst, Some(dst_slot))?;
        let c = self.config.hidden_size;
        let wkv_len = src.wkv_len();
        if let (
            Some(s_att),
            Some(s_ffn),
            Some(s_wkv),
            Some(d_att),
            Some(d_ffn),
            Some(d_wkv),
        ) = (
            src.d_att_shift.as_ref(),
            src.d_ffn_shift.as_ref(),
            src.d_wkv_state.as_ref(),
            dst.d_att_shift.as_ref(),
            dst.d_ffn_shift.as_ref(),
            dst.d_wkv_state.as_ref(),
        ) {
            for l in 0..self.config.num_hidden_layers {
                d_att.copy_from_device_range(
                    dst.att_shift_offset_elems(l, dst_slot),
                    s_att,
                    src.att_shift_offset_elems(l, src_slot),
                    c,
                )?;
                d_ffn.copy_from_device_range(
                    dst.ffn_shift_offset_elems(l, dst_slot),
                    s_ffn,
                    src.ffn_shift_offset_elems(l, src_slot),
                    c,
                )?;
                d_wkv.copy_from_device_range(
                    dst.wkv_state_offset_elems(l, dst_slot),
                    s_wkv,
                    src.wkv_state_offset_elems(l, src_slot),
                    wkv_len,
                )?;
            }
            Ok(())
        } else if let (Some(s_cpu), Some(d_cpu)) =
            (src.cpu_states.as_ref(), dst.cpu_states.as_mut())
        {
            d_cpu[dst_slot] = s_cpu[src_slot].clone();
            Ok(())
        } else {
            Err(CudaError::Unavailable(
                "mismatched GPU/CPU GpuRwkv7G1jBatchState in copy_gpu_batch_slot".to_string(),
            ))
        }
    }

    /// Advance a GPU-resident `GpuRwkv7G1jBatchState` slot in-place over `tokens` (zero state H2D/D2H,
    /// zero `lm_head` projection).
    pub fn ingest_tokens_gpu_slot(
        &mut self,
        state: &mut GpuRwkv7G1jBatchState,
        slot: usize,
        tokens: &[u32],
    ) -> Result<(), CudaError> {
        if tokens.is_empty() {
            return Ok(());
        }
        self.validate_batch_state(state, Some(slot))?;
        let c = self.config.hidden_size;
        let v = self.config.vocab_size;
        if self.gpu_layers.is_some() {
            if !state.is_gpu() {
                return Err(CudaError::Unavailable(
                    "expected GPU-resident GpuRwkv7G1jBatchState for CUDA model".to_string(),
                ));
            }
            for &tok in tokens {
                if tok as usize >= v {
                    return Err(CudaError::Unavailable(format!(
                        "RWKV-7 token ID {tok} out of vocab range {v}"
                    )));
                }
            }
            let batch = state.batch;
            let wkv_len = state.wkv_len();
            let att_base = state.att_shift_dptr(0, slot);
            let ffn_base = state.ffn_shift_dptr(0, slot);
            let wkv_base = state.wkv_state_dptr(0, slot);
            for chunk in tokens.chunks(1024) {
                self.run_sequence_chunk_gpu_dptrs(
                    att_base,
                    batch * c,
                    ffn_base,
                    batch * c,
                    wkv_base,
                    batch * wkv_len,
                    true,
                    SequenceChunkInput::Tokens(chunk),
                    false,
                )?;
            }
            Ok(())
        } else {
            let cpu_states = state
                .cpu_states
                .as_mut()
                .ok_or_else(|| CudaError::Unavailable("CPU batch states missing".to_string()))?;
            self.ingest_tokens(&mut cpu_states[slot], tokens)
        }
    }

    /// Advance a GPU-resident `GpuRwkv7G1jBatchState` slot in-place over continuous Layer-0 soft
    /// embeddings (`[seq_len, hidden_size]` row-major `f32`, zero state H2D/D2H, zero `lm_head`).
    pub fn ingest_soft_embeddings_gpu_slot(
        &mut self,
        state: &mut GpuRwkv7G1jBatchState,
        slot: usize,
        embeds_f32: &[f32],
        seq_len: usize,
    ) -> Result<(), CudaError> {
        self.validate_batch_state(state, Some(slot))?;
        let c = self.config.hidden_size;
        if seq_len == 0 || embeds_f32.len() != seq_len * c {
            return Err(CudaError::BufferMismatch {
                expected: seq_len.max(1) * c,
                actual: embeds_f32.len(),
            });
        }
        if self.gpu_layers.is_some() {
            if !state.is_gpu() {
                return Err(CudaError::Unavailable(
                    "expected GPU-resident GpuRwkv7G1jBatchState for CUDA model".to_string(),
                ));
            }
            let batch = state.batch;
            let wkv_len = state.wkv_len();
            let att_base = state.att_shift_dptr(0, slot);
            let ffn_base = state.ffn_shift_dptr(0, slot);
            let wkv_base = state.wkv_state_dptr(0, slot);
            let mut offset = 0usize;
            while offset < seq_len {
                let chunk_t = (seq_len - offset).min(512);
                let chunk_slice = &embeds_f32[offset * c..(offset + chunk_t) * c];
                self.run_sequence_chunk_gpu_dptrs(
                    att_base,
                    batch * c,
                    ffn_base,
                    batch * c,
                    wkv_base,
                    batch * wkv_len,
                    true,
                    SequenceChunkInput::SoftEmbeddings(chunk_slice, chunk_t),
                    false,
                )?;
                offset += chunk_t;
            }
            Ok(())
        } else {
            let cpu_states = state
                .cpu_states
                .as_mut()
                .ok_or_else(|| CudaError::Unavailable("CPU batch states missing".to_string()))?;
            let _ = self.ingest_soft_embeddings(embeds_f32, seq_len, &mut cpu_states[slot])?;
            Ok(())
        }
    }

    /// Non-mutating hybrid read: runs `suffix_tokens` on a copy of `state`, applies final
    /// `model.norm`, and returns the `2 * hidden_size` (`4096`-d) `[h_last; mean(h)]` feature vector.
    pub fn read_features(
        &mut self,
        state: &Rwkv7G1jState,
        suffix_tokens: &[u32],
    ) -> Result<Vec<f32>, CudaError> {
        if suffix_tokens.is_empty() {
            return Err(CudaError::BufferMismatch {
                expected: 1,
                actual: 0,
            });
        }
        let c = self.config.hidden_size;
        if suffix_tokens.len() <= 512 {
            // Single-chunk read: avoid cloning 12.6 MB state on CPU!
            return self.run_sequence_chunk_access(
                Rwkv7HostStateAccess::ReadOnly(state),
                suffix_tokens,
                true,
                true,
            );
        }

        let mut state_copy = state.clone();
        let mut sum_h = vec![0.0_f64; c];
        let mut last_h = vec![0.0_f32; c];
        let mut total_t = 0usize;

        for chunk in suffix_tokens.chunks(512) {
            let hidden = self.run_sequence_chunk(&mut state_copy, chunk, true, false)?;
            let t = chunk.len();
            for row in 0..t {
                let slice = &hidden[row * c..(row + 1) * c];
                for j in 0..c {
                    sum_h[j] += slice[j] as f64;
                }
            }
            last_h.copy_from_slice(&hidden[(t - 1) * c..t * c]);
            total_t += t;
        }

        let inv_t = 1.0_f64 / (total_t.max(1) as f64);
        let mut feat = Vec::with_capacity(2 * c);
        feat.extend_from_slice(&last_h);
        for s in sum_h {
            feat.push((s * inv_t) as f32);
        }
        Ok(feat)
    }

    fn embed_chunk(&self, tokens: &[u32]) -> Result<Vec<f32>, CudaError> {
        let c = self.config.hidden_size;
        let mut out = vec![0.0_f32; tokens.len() * c];
        for (t, &tok) in tokens.iter().enumerate() {
            if tok as usize >= self.config.vocab_size {
                return Err(CudaError::Unavailable(format!(
                    "RWKV-7 token ID {tok} out of vocab range {}",
                    self.config.vocab_size
                )));
            }
            let src = &self.embeddings_bf16[tok as usize * c..(tok as usize + 1) * c];
            let dst = &mut out[t * c..(t + 1) * c];
            for j in 0..c {
                dst[j] = bf16_to_f32_scalar(src[j]);
            }
        }
        Ok(out)
    }

    fn run_sequence_chunk(
        &mut self,
        state: &mut Rwkv7G1jState,
        tokens: &[u32],
        need_final_hidden: bool,
        pool_last_mean: bool,
    ) -> Result<Vec<f32>, CudaError> {
        self.run_sequence_chunk_access(
            Rwkv7HostStateAccess::ReadWrite(state),
            tokens,
            need_final_hidden,
            pool_last_mean,
        )
    }

    fn run_sequence_chunk_access(
        &mut self,
        mut state: Rwkv7HostStateAccess<'_>,
        tokens: &[u32],
        need_final_hidden: bool,
        pool_last_mean: bool,
    ) -> Result<Vec<f32>, CudaError> {
        let t = tokens.len();
        let c = self.config.hidden_size;
        let mutate_state = state.is_mut();

        if self.gpu_layers.is_some() {
            for &tok in tokens {
                if tok as usize >= self.config.vocab_size {
                    return Err(CudaError::Unavailable(format!(
                        "RWKV-7 token ID {tok} out of vocab range {}",
                        self.config.vocab_size
                    )));
                }
            }
            let ctx = self.engine.cuda_context().cloned().expect("cuda context");
            let current_cap = self.scratch.as_ref().map_or(0, |s| s.cap_t);
            if current_cap < t {
                self.scratch = Some(GpuG1jScratch::new(&ctx, &self.config, t)?);
            }
            let heads = self.config.num_heads;
            let hd = self.config.head_dim;
            let block = 256u32;
            let num_layers = self.config.num_hidden_layers;
            let wkv_len = heads * hd * hd;

            // Pack and upload all layers' recurrent state in 3 bulk transfers (0 CPU state clone!)
            let (att_base, ffn_base, wkv_base) = {
                let scratch = self.scratch.as_mut().unwrap();
                let st_ro = state.as_ref();
                for l in 0..num_layers {
                    scratch.h_att_shift[l * c..(l + 1) * c].copy_from_slice(&st_ro.att_shift[l]);
                    scratch.h_ffn_shift[l * c..(l + 1) * c].copy_from_slice(&st_ro.ffn_shift[l]);
                    scratch.h_wkv_state[l * wkv_len..(l + 1) * wkv_len]
                        .copy_from_slice(&st_ro.wkv[l]);
                }
                scratch
                    .d_all_att_shift
                    .copy_from_host_prefix(&scratch.h_att_shift)?;
                scratch
                    .d_all_ffn_shift
                    .copy_from_host_prefix(&scratch.h_ffn_shift)?;
                scratch
                    .d_all_wkv_state
                    .copy_from_host_prefix(&scratch.h_wkv_state)?;
                (
                    scratch.d_all_att_shift.as_dptr(),
                    scratch.d_all_ffn_shift.as_dptr(),
                    scratch.d_all_wkv_state.as_dptr(),
                )
            };

            self.run_sequence_chunk_gpu_dptrs(
                att_base,
                c,
                ffn_base,
                c,
                wkv_base,
                wkv_len,
                mutate_state,
                SequenceChunkInput::Tokens(tokens),
                need_final_hidden,
            )?;

            let scratch = self.scratch.as_mut().unwrap();
            if let Rwkv7HostStateAccess::ReadWrite(st_mut) = &mut state {
                scratch
                    .d_all_att_shift
                    .copy_to_host_prefix(&mut scratch.h_att_shift)?;
                scratch
                    .d_all_ffn_shift
                    .copy_to_host_prefix(&mut scratch.h_ffn_shift)?;
                scratch
                    .d_all_wkv_state
                    .copy_to_host_prefix(&mut scratch.h_wkv_state)?;
                for l in 0..num_layers {
                    st_mut.att_shift[l].copy_from_slice(&scratch.h_att_shift[l * c..(l + 1) * c]);
                    st_mut.ffn_shift[l].copy_from_slice(&scratch.h_ffn_shift[l * c..(l + 1) * c]);
                    st_mut.wkv[l]
                        .copy_from_slice(&scratch.h_wkv_state[l * wkv_len..(l + 1) * wkv_len]);
                }
            }

            if !need_final_hidden {
                if !mutate_state {
                    ctx.synchronize()?;
                }
                return Ok(Vec::new());
            }

            if pool_last_mean {
                let mut h_p = scratch.d_norm.as_dptr();
                let mut f_p = scratch.d_feat.as_dptr();
                let mut t_i = t as i32;
                let mut c_i = c as i32;
                let mut args: [*mut c_void; 4] = [
                    &mut h_p as *mut _ as *mut c_void,
                    &mut f_p as *mut _ as *mut c_void,
                    &mut t_i as *mut _ as *mut c_void,
                    &mut c_i as *mut _ as *mut c_void,
                ];
                unsafe {
                    ctx.launch_kernel_async(
                        "rwkv7_pool_last_mean_f32",
                        (c as u32).div_ceil(block).max(1).into_grid(),
                        (block, 1, 1),
                        0,
                        &mut args,
                    )?;
                }
                let mut feat = vec![0.0_f32; 2 * c];
                scratch.d_feat.copy_to_host_prefix(&mut feat)?;
                Ok(feat)
            } else {
                let mut out = vec![0.0_f32; t * c];
                scratch.d_norm.copy_to_host_prefix(&mut out)?;
                Ok(out)
            }
        } else {
            let x_host = self.embed_chunk(tokens)?;
            let hidden = match state {
                Rwkv7HostStateAccess::ReadWrite(st_mut) => {
                    self.run_sequence_chunk_cpu(st_mut, &x_host, t, need_final_hidden)?
                }
                Rwkv7HostStateAccess::ReadOnly(st_ro) => {
                    let mut st_tmp = st_ro.clone();
                    self.run_sequence_chunk_cpu(&mut st_tmp, &x_host, t, need_final_hidden)?
                }
            };
            if need_final_hidden && pool_last_mean {
                let mut sum_h = vec![0.0_f64; c];
                for row in 0..t {
                    let slice = &hidden[row * c..(row + 1) * c];
                    for j in 0..c {
                        sum_h[j] += slice[j] as f64;
                    }
                }
                let inv_t = 1.0_f64 / (t.max(1) as f64);
                let mut feat = Vec::with_capacity(2 * c);
                feat.extend_from_slice(&hidden[(t - 1) * c..t * c]);
                for s in sum_h {
                    feat.push((s * inv_t) as f32);
                }
                Ok(feat)
            } else {
                Ok(hidden)
            }
        }
    }

    /// Runs a sequence chunk `[0..t]` (discrete token IDs OR continuous Layer-0 soft embeddings)
    /// through all RWKV7-G1j GPU layers using arbitrary layer-strided device state pointers
    /// (either `scratch.d_all_*` or a slot inside `GpuRwkv7G1jBatchState`). When `run_final_norm`
    /// is true, writes `[t, C]` final normed hidden states to `scratch.d_norm`.
    #[allow(clippy::too_many_arguments)]
    fn run_sequence_chunk_gpu_dptrs(
        &mut self,
        att_base_dptr: u64,
        att_layer_stride_elems: usize,
        ffn_base_dptr: u64,
        ffn_layer_stride_elems: usize,
        wkv_base_dptr: u64,
        wkv_layer_stride_elems: usize,
        mutate_state: bool,
        input: SequenceChunkInput<'_>,
        run_final_norm: bool,
    ) -> Result<(), CudaError> {
        let t = input.seq_len();
        let c = self.config.hidden_size;
        let ctx = self.engine.cuda_context().cloned().expect("cuda context");
        let cublas = self.engine.cublas().cloned().expect("cublas handle");
        let current_cap = self.scratch.as_ref().map_or(0, |s| s.cap_t);
        if current_cap < t {
            self.scratch = Some(GpuG1jScratch::new(&ctx, &self.config, t)?);
        }
        let gpu_layers = self.gpu_layers.as_ref().expect("gpu_layers");
        let gpu_embed = self.gpu_embed_bf16.as_ref().expect("gpu_embed_bf16");
        let scratch = self.scratch.as_mut().expect("scratch");
        let heads = self.config.num_heads;
        let hd = self.config.head_dim;
        let ffn = self.config.intermediate_size;
        let eps = self.config.norm_eps;
        let block = 256u32;

        match input {
            SequenceChunkInput::Tokens(tokens) => {
                scratch.d_token_ids.copy_from_host_u32_prefix(tokens)?;
                let tc = t * c;
                let mut emb_p = gpu_embed.as_dptr();
                let mut ids_p = scratch.d_token_ids.as_dptr();
                let mut out_p = scratch.d_x.as_dptr();
                let mut t_i = t as i32;
                let mut c_i = c as i32;
                let mut args: [*mut c_void; 5] = [
                    &mut emb_p as *mut _ as *mut c_void,
                    &mut ids_p as *mut _ as *mut c_void,
                    &mut out_p as *mut _ as *mut c_void,
                    &mut t_i as *mut _ as *mut c_void,
                    &mut c_i as *mut _ as *mut c_void,
                ];
                unsafe {
                    ctx.launch_kernel_async(
                        "embed_lookup_bf16_to_f32",
                        (tc as u32).div_ceil(block).max(1).into_grid(),
                        (block, 1, 1),
                        0,
                        &mut args,
                    )?;
                }
            }
            SequenceChunkInput::SoftEmbeddings(embeds_f32, _) => {
                scratch.d_x.copy_from_host_prefix(embeds_f32)?;
            }
        }

        for (l, layer) in gpu_layers.iter().enumerate() {
            let att_shift_dptr =
                att_base_dptr + ((l * att_layer_stride_elems * std::mem::size_of::<f32>()) as u64);
            let ffn_shift_dptr =
                ffn_base_dptr + ((l * ffn_layer_stride_elems * std::mem::size_of::<f32>()) as u64);
            let wkv_state_dptr =
                wkv_base_dptr + ((l * wkv_layer_stride_elems * std::mem::size_of::<f32>()) as u64);

                if l == 0
                    && let (Some(pw), Some(pb)) = (&layer.pre_norm_w, &layer.pre_norm_b)
                {
                    launch_layernorm_1d(
                        &ctx,
                        &scratch.d_x,
                        pw,
                        pb,
                        &mut scratch.d_norm,
                        t,
                        c,
                        eps,
                    )?;
                    std::mem::swap(&mut scratch.d_x, &mut scratch.d_norm);
                }

                // 1. attn_norm
                launch_layernorm_1d(
                    &ctx,
                    &scratch.d_x,
                    &layer.attn_norm_w,
                    &layer.attn_norm_b,
                    &mut scratch.d_norm,
                    t,
                    c,
                    eps,
                )?;

                let tc = t * c;
                let grid_tc = (tc as u32).div_ceil(block);

                // r = r_proj(mix(x_r))
                rwkv7_shift_and_linear(
                    &ctx,
                    &cublas,
                    t,
                    c,
                    c,
                    &scratch.d_norm,
                    att_shift_dptr,
                    &layer.x_r,
                    &mut scratch.d_mixed,
                    &mut scratch.d_a_bf16,
                    &layer.r_proj,
                    &mut scratch.d_w_f32,
                    &mut scratch.d_r,
                )?;

                // k = k_proj(mix(x_k))
                rwkv7_shift_and_linear(
                    &ctx,
                    &cublas,
                    t,
                    c,
                    c,
                    &scratch.d_norm,
                    att_shift_dptr,
                    &layer.x_k,
                    &mut scratch.d_mixed,
                    &mut scratch.d_a_bf16,
                    &layer.k_proj,
                    &mut scratch.d_w_f32,
                    &mut scratch.d_k,
                )?;

                // v = v_proj(mix(x_v)) (+ v_first mix for l > 0, reusing shifted mix(x_v))
                rwkv7_shift_and_linear(
                    &ctx,
                    &cublas,
                    t,
                    c,
                    c,
                    &scratch.d_norm,
                    att_shift_dptr,
                    &layer.x_v,
                    &mut scratch.d_mixed,
                    &mut scratch.d_a_bf16,
                    &layer.v_proj,
                    &mut scratch.d_w_f32,
                    &mut scratch.d_v,
                )?;
                if l == 0 {
                    scratch
                        .d_v_first
                        .copy_from_device_prefix(&scratch.d_v, tc)?;
                } else if let (Some(vl0), Some(vl2), Some(vlb)) =
                    (&layer.v_lora0, &layer.v_lora2, &layer.v_lora2_b)
                {
                    let vr = self.config.v_low_rank_dim;
                    gpu_linear_bf16_preconverted(
                        &ctx,
                        &cublas,
                        t,
                        vr,
                        c,
                        &scratch.d_mixed,
                        &scratch.d_a_bf16,
                        vl0,
                        &mut scratch.d_w_f32,
                        &mut scratch.d_low,
                    )?;
                    gpu_linear_bf16(
                        &ctx,
                        &cublas,
                        t,
                        c,
                        vr,
                        &scratch.d_low,
                        &mut scratch.d_a_bf16,
                        vl2,
                        &mut scratch.d_w_f32,
                        &mut scratch.d_proj,
                    )?;
                    let mut v_p = scratch.d_v.as_dptr();
                    let mut vf_p = scratch.d_v_first.as_dptr();
                    let mut vg_p = scratch.d_proj.as_dptr();
                    let mut vb_p = vlb.as_dptr();
                    let mut t_i = t as i32;
                    let mut c_i = c as i32;
                    let mut args: [*mut c_void; 6] = [
                        &mut v_p as *mut _ as *mut c_void,
                        &mut vf_p as *mut _ as *mut c_void,
                        &mut vg_p as *mut _ as *mut c_void,
                        &mut vb_p as *mut _ as *mut c_void,
                        &mut t_i as *mut _ as *mut c_void,
                        &mut c_i as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        ctx.launch_kernel_async(
                            "rwkv7_v_mix_seq_f32",
                            (grid_tc, 1, 1),
                            (block, 1, 1),
                            0,
                            &mut args,
                        )?;
                    }
                }

                // w = exp(-0.60653067 * sigmoid(w_lora2(tanh(w_lora0(mix(x_w)))) + b))
                let wr = self.config.decay_low_rank_dim;
                rwkv7_shift_and_linear(
                    &ctx,
                    &cublas,
                    t,
                    wr,
                    c,
                    &scratch.d_norm,
                    att_shift_dptr,
                    &layer.x_w,
                    &mut scratch.d_mixed,
                    &mut scratch.d_a_bf16,
                    &layer.w_lora0,
                    &mut scratch.d_w_f32,
                    &mut scratch.d_low,
                )?;
                {
                    let mut low_p = scratch.d_low.as_dptr();
                    let mut n_low = (t * wr) as i32;
                    let mut args: [*mut c_void; 2] = [
                        &mut low_p as *mut _ as *mut c_void,
                        &mut n_low as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        ctx.launch_kernel_async(
                            "tanh_inplace_f32",
                            ((t * wr) as u32).div_ceil(block).max(1).into_grid(),
                            (block, 1, 1),
                            0,
                            &mut args,
                        )?;
                    }
                }
                gpu_linear_bf16(
                    &ctx,
                    &cublas,
                    t,
                    c,
                    wr,
                    &scratch.d_low,
                    &mut scratch.d_a_bf16,
                    &layer.w_lora2,
                    &mut scratch.d_w_f32,
                    &mut scratch.d_proj,
                )?;
                {
                    let mut wr_p = scratch.d_proj.as_dptr();
                    let mut wb_p = layer.w_lora2_b.as_dptr();
                    let mut we_p = scratch.d_w.as_dptr();
                    let mut t_i = t as i32;
                    let mut c_i = c as i32;
                    let mut args: [*mut c_void; 5] = [
                        &mut wr_p as *mut _ as *mut c_void,
                        &mut wb_p as *mut _ as *mut c_void,
                        &mut we_p as *mut _ as *mut c_void,
                        &mut t_i as *mut _ as *mut c_void,
                        &mut c_i as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        ctx.launch_kernel_async(
                            "rwkv7_decay_exp_seq_f32",
                            (grid_tc, 1, 1),
                            (block, 1, 1),
                            0,
                            &mut args,
                        )?;
                    }
                }

                // a = sigmoid(a_lora2(a_lora0(mix(x_a))) + b)
                let ar = self.config.a_low_rank_dim;
                rwkv7_shift_and_linear(
                    &ctx,
                    &cublas,
                    t,
                    ar,
                    c,
                    &scratch.d_norm,
                    att_shift_dptr,
                    &layer.x_a,
                    &mut scratch.d_mixed,
                    &mut scratch.d_a_bf16,
                    &layer.a_lora0,
                    &mut scratch.d_w_f32,
                    &mut scratch.d_low,
                )?;
                gpu_linear_bf16(
                    &ctx,
                    &cublas,
                    t,
                    c,
                    ar,
                    &scratch.d_low,
                    &mut scratch.d_a_bf16,
                    &layer.a_lora2,
                    &mut scratch.d_w_f32,
                    &mut scratch.d_proj,
                )?;
                {
                    let mut ar_p = scratch.d_proj.as_dptr();
                    let mut ab_p = layer.a_lora2_b.as_dptr();
                    let mut ao_p = scratch.d_a.as_dptr();
                    let mut t_i = t as i32;
                    let mut c_i = c as i32;
                    let mut args: [*mut c_void; 5] = [
                        &mut ar_p as *mut _ as *mut c_void,
                        &mut ab_p as *mut _ as *mut c_void,
                        &mut ao_p as *mut _ as *mut c_void,
                        &mut t_i as *mut _ as *mut c_void,
                        &mut c_i as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        ctx.launch_kernel_async(
                            "rwkv7_a_act_seq_f32",
                            (grid_tc, 1, 1),
                            (block, 1, 1),
                            0,
                            &mut args,
                        )?;
                    }
                }

                // g = g_lora2(sigmoid(g_lora0(mix(x_g))))
                let gr = self.config.gate_low_rank_dim;
                rwkv7_shift_and_linear(
                    &ctx,
                    &cublas,
                    t,
                    gr,
                    c,
                    &scratch.d_norm,
                    att_shift_dptr,
                    &layer.x_g,
                    &mut scratch.d_mixed,
                    &mut scratch.d_a_bf16,
                    &layer.g_lora0,
                    &mut scratch.d_w_f32,
                    &mut scratch.d_low,
                )?;
                {
                    let mut low_p = scratch.d_low.as_dptr();
                    let mut n_low = (t * gr) as i32;
                    let mut args: [*mut c_void; 2] = [
                        &mut low_p as *mut _ as *mut c_void,
                        &mut n_low as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        ctx.launch_kernel_async(
                            "sigmoid_inplace_f32",
                            ((t * gr) as u32).div_ceil(block).max(1).into_grid(),
                            (block, 1, 1),
                            0,
                            &mut args,
                        )?;
                    }
                }
                gpu_linear_bf16(
                    &ctx,
                    &cublas,
                    t,
                    c,
                    gr,
                    &scratch.d_low,
                    &mut scratch.d_a_bf16,
                    &layer.g_lora2,
                    &mut scratch.d_w_f32,
                    &mut scratch.d_g,
                )?;

                // Update d_all_att_shift[l] = last row of d_norm (async, on GPU)
                if mutate_state {
                    let mut src_p = scratch.d_norm.as_dptr();
                    let mut dst_p = att_shift_dptr;
                    let mut r_i = t as i32;
                    let mut c_i = c as i32;
                    let mut args: [*mut c_void; 4] = [
                        &mut src_p as *mut _ as *mut c_void,
                        &mut dst_p as *mut _ as *mut c_void,
                        &mut r_i as *mut _ as *mut c_void,
                        &mut c_i as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        ctx.launch_kernel_async(
                            "copy_last_row_f32",
                            (c as u32).div_ceil(block).max(1).into_grid(),
                            (block, 1, 1),
                            0,
                            &mut args,
                        )?;
                    }
                }

                // Prep kk and k_a scaling (1 warp per (t, h), 8 warps per 256-thread block)
                {
                    let total_th = (t * heads) as u32;
                    let mut k_p = scratch.d_k.as_dptr();
                    let mut a_p = scratch.d_a.as_dptr();
                    let mut kk_w_p = layer.k_k.as_dptr();
                    let mut ka_w_p = layer.k_a.as_dptr();
                    let mut kk_out_p = scratch.d_kk.as_dptr();
                    let mut t_i = t as i32;
                    let mut h_i = heads as i32;
                    let mut hd_i = hd as i32;
                    let mut args: [*mut c_void; 8] = [
                        &mut k_p as *mut _ as *mut c_void,
                        &mut a_p as *mut _ as *mut c_void,
                        &mut kk_w_p as *mut _ as *mut c_void,
                        &mut ka_w_p as *mut _ as *mut c_void,
                        &mut kk_out_p as *mut _ as *mut c_void,
                        &mut t_i as *mut _ as *mut c_void,
                        &mut h_i as *mut _ as *mut c_void,
                        &mut hd_i as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        ctx.launch_kernel_async(
                            "rwkv7_prep_kk_k_seq_f32",
                            total_th.div_ceil(8).max(1).into_grid(),
                            (block, 1, 1),
                            0,
                            &mut args,
                        )?;
                    }
                }

                // Run register-resident sequence WKV kernel in-place on d_all_wkv_state[l]
                {
                    let mut s_p = wkv_state_dptr;
                    let mut w_p = scratch.d_w.as_dptr();
                    let mut kk_p = scratch.d_kk.as_dptr();
                    let mut a_p = scratch.d_a.as_dptr();
                    let mut k_p = scratch.d_k.as_dptr();
                    let mut v_p = scratch.d_v.as_dptr();
                    let mut r_p = scratch.d_r.as_dptr();
                    let mut y_p = scratch.d_y.as_dptr();
                    let mut t_i = t as i32;
                    let mut h_i = heads as i32;
                    let mut hd_i = hd as i32;
                    if hd == 64 {
                        let mut args: [*mut c_void; 10] = [
                            &mut s_p as *mut _ as *mut c_void,
                            &mut w_p as *mut _ as *mut c_void,
                            &mut kk_p as *mut _ as *mut c_void,
                            &mut a_p as *mut _ as *mut c_void,
                            &mut k_p as *mut _ as *mut c_void,
                            &mut v_p as *mut _ as *mut c_void,
                            &mut r_p as *mut _ as *mut c_void,
                            &mut y_p as *mut _ as *mut c_void,
                            &mut t_i as *mut _ as *mut c_void,
                            &mut h_i as *mut _ as *mut c_void,
                        ];
                        unsafe {
                            ctx.launch_kernel_async(
                                "rwkv7_wkv_seq_hd64_f32",
                                (heads as u32, 1, 1),
                                (64, 1, 1),
                                0,
                                &mut args,
                            )?;
                        }
                    } else {
                        let mut args: [*mut c_void; 11] = [
                            &mut s_p as *mut _ as *mut c_void,
                            &mut w_p as *mut _ as *mut c_void,
                            &mut kk_p as *mut _ as *mut c_void,
                            &mut a_p as *mut _ as *mut c_void,
                            &mut k_p as *mut _ as *mut c_void,
                            &mut v_p as *mut _ as *mut c_void,
                            &mut r_p as *mut _ as *mut c_void,
                            &mut y_p as *mut _ as *mut c_void,
                            &mut t_i as *mut _ as *mut c_void,
                            &mut h_i as *mut _ as *mut c_void,
                            &mut hd_i as *mut _ as *mut c_void,
                        ];
                        unsafe {
                            ctx.launch_kernel_async(
                                "rwkv7_wkv_seq_f32",
                                (heads as u32, 1, 1),
                                (hd as u32, 1, 1),
                                0,
                                &mut args,
                            )?;
                        }
                    }
                }

                // GroupNorm + r_k bonus + * g (1 warp per (t, h), 8 warps per 256-thread block)
                {
                    let total_th = (t * heads) as u32;
                    let mut y_p = scratch.d_y.as_dptr();
                    let mut r_p = scratch.d_r.as_dptr();
                    let mut k_p = scratch.d_k.as_dptr();
                    let mut v_p = scratch.d_v.as_dptr();
                    let mut g_p = scratch.d_g.as_dptr();
                    let mut rk_p = layer.r_k.as_dptr();
                    let mut gnw_p = layer.g_norm_w.as_dptr();
                    let mut gnb_p = layer.g_norm_b.as_dptr();
                    let mut t_i = t as i32;
                    let mut h_i = heads as i32;
                    let mut hd_i = hd as i32;
                    let mut geps = (hd as f32) * eps;
                    let mut args: [*mut c_void; 12] = [
                        &mut y_p as *mut _ as *mut c_void,
                        &mut r_p as *mut _ as *mut c_void,
                        &mut k_p as *mut _ as *mut c_void,
                        &mut v_p as *mut _ as *mut c_void,
                        &mut g_p as *mut _ as *mut c_void,
                        &mut rk_p as *mut _ as *mut c_void,
                        &mut gnw_p as *mut _ as *mut c_void,
                        &mut gnb_p as *mut _ as *mut c_void,
                        &mut t_i as *mut _ as *mut c_void,
                        &mut h_i as *mut _ as *mut c_void,
                        &mut hd_i as *mut _ as *mut c_void,
                        &mut geps as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        ctx.launch_kernel_async(
                            "rwkv7_gnorm_bonus_gate_seq_f32",
                            total_th.div_ceil(8).max(1).into_grid(),
                            (block, 1, 1),
                            0,
                            &mut args,
                        )?;
                    }
                }

                // x += o_proj(y)
                gpu_linear_bf16(
                    &ctx,
                    &cublas,
                    t,
                    c,
                    c,
                    &scratch.d_y,
                    &mut scratch.d_a_bf16,
                    &layer.o_proj,
                    &mut scratch.d_w_f32,
                    &mut scratch.d_proj,
                )?;
                launch_vector_add(&ctx, &mut scratch.d_x, &scratch.d_proj, tc)?;

                // FFN: ffn_norm -> shift -> key -> sqrelu -> val -> x += out
                launch_layernorm_1d(
                    &ctx,
                    &scratch.d_x,
                    &layer.ffn_norm_w,
                    &layer.ffn_norm_b,
                    &mut scratch.d_norm,
                    t,
                    c,
                    eps,
                )?;
                rwkv7_shift_and_linear(
                    &ctx,
                    &cublas,
                    t,
                    ffn,
                    c,
                    &scratch.d_norm,
                    ffn_shift_dptr,
                    &layer.ffn_x_k,
                    &mut scratch.d_mixed,
                    &mut scratch.d_a_bf16,
                    &layer.ffn_key,
                    &mut scratch.d_w_f32,
                    &mut scratch.d_ffn,
                )?;
                if mutate_state {
                    let mut src_p = scratch.d_norm.as_dptr();
                    let mut dst_p = ffn_shift_dptr;
                    let mut r_i = t as i32;
                    let mut c_i = c as i32;
                    let mut args: [*mut c_void; 4] = [
                        &mut src_p as *mut _ as *mut c_void,
                        &mut dst_p as *mut _ as *mut c_void,
                        &mut r_i as *mut _ as *mut c_void,
                        &mut c_i as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        ctx.launch_kernel_async(
                            "copy_last_row_f32",
                            (c as u32).div_ceil(block).max(1).into_grid(),
                            (block, 1, 1),
                            0,
                            &mut args,
                        )?;
                    }
                }
                {
                    let mut fk_p = scratch.d_ffn.as_dptr();
                    let mut fk_o = scratch.d_ffn.as_dptr();
                    let mut n_ffn = (t * ffn) as i32;
                    let mut args: [*mut c_void; 3] = [
                        &mut fk_p as *mut _ as *mut c_void,
                        &mut fk_o as *mut _ as *mut c_void,
                        &mut n_ffn as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        ctx.launch_kernel_async(
                            "squared_relu_f32",
                            ((t * ffn) as u32).div_ceil(block).max(1).into_grid(),
                            (block, 1, 1),
                            0,
                            &mut args,
                        )?;
                    }
                }
                gpu_linear_bf16(
                    &ctx,
                    &cublas,
                    t,
                    c,
                    ffn,
                    &scratch.d_ffn,
                    &mut scratch.d_a_bf16,
                    &layer.ffn_val,
                    &mut scratch.d_w_f32,
                    &mut scratch.d_proj,
                )?;
                launch_vector_add(&ctx, &mut scratch.d_x, &scratch.d_proj, tc)?;

                // Spawned sparse channel_mix experts (E -> E + k): 0.0 drift at birth when val_bf16 == 0.
                if !layer.extra_ffn_experts.is_empty() && t > 0 {
                    let mut src_p = scratch.d_norm.as_dptr();
                    let mut dst_p = scratch.d_pre_expert_norm.as_dptr();
                    let mut r_i = t as i32;
                    let mut c_i = c as i32;
                    let mut args: [*mut c_void; 4] = [
                        &mut src_p as *mut _ as *mut c_void,
                        &mut dst_p as *mut _ as *mut c_void,
                        &mut r_i as *mut _ as *mut c_void,
                        &mut c_i as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        ctx.launch_kernel_async(
                            "copy_last_row_f32",
                            (c as u32).div_ceil(block).max(1).into_grid(),
                            (block, 1, 1),
                            0,
                            &mut args,
                        )?;
                    }
                    self.has_pre_expert_norm = true;
                }
                for exp in &layer.extra_ffn_experts {
                    let eh = exp.hidden_dim;
                    gpu_linear_bf16(
                        &ctx,
                        &cublas,
                        t,
                        eh,
                        c,
                        &scratch.d_norm,
                        &mut scratch.d_a_bf16,
                        &exp.key_bf16,
                        &mut scratch.d_w_f32,
                        &mut scratch.d_ffn,
                    )?;
                    {
                        let mut fk_p = scratch.d_ffn.as_dptr();
                        let mut fk_o = scratch.d_ffn.as_dptr();
                        let mut n_eh = (t * eh) as i32;
                        let mut args: [*mut c_void; 3] = [
                            &mut fk_p as *mut _ as *mut c_void,
                            &mut fk_o as *mut _ as *mut c_void,
                            &mut n_eh as *mut _ as *mut c_void,
                        ];
                        unsafe {
                            ctx.launch_kernel_async(
                                "squared_relu_f32",
                                ((t * eh) as u32).div_ceil(block).max(1).into_grid(),
                                (block, 1, 1),
                                0,
                                &mut args,
                            )?;
                        }
                    }
                    gpu_linear_bf16(
                        &ctx,
                        &cublas,
                        t,
                        c,
                        eh,
                        &scratch.d_ffn,
                        &mut scratch.d_a_bf16,
                        &exp.val_bf16,
                        &mut scratch.d_w_f32,
                        &mut scratch.d_proj,
                    )?;
                    if let Some(locked_g) = exp.locked_gate_override {
                        launch_scaled_residual_add(&ctx, &mut scratch.d_x, &scratch.d_proj, locked_g, tc)?;
                    } else {
                        launch_gated_residual_add(
                            &ctx,
                            &mut scratch.d_x,
                            &scratch.d_proj,
                            &scratch.d_norm,
                            &exp.router_w,
                            exp.router_bias,
                            t,
                            c,
                        )?;
                    }
                }
            }

        if run_final_norm {
            let fnw = self.gpu_final_norm_w.as_ref().expect("gpu_final_norm_w");
            let fnb = self.gpu_final_norm_b.as_ref().expect("gpu_final_norm_b");
            launch_layernorm_1d(&ctx, &scratch.d_x, fnw, fnb, &mut scratch.d_norm, t, c, eps)?;
            self.last_single_step_rows = t;
        }
        Ok(())
    }

    fn run_sequence_chunk_cpu(
        &mut self,
        state: &mut Rwkv7G1jState,
        x_init: &[f32],
        t: usize,
        need_final_hidden: bool,
    ) -> Result<Vec<f32>, CudaError> {
        let layers = self
            .cpu_layers
            .as_ref()
            .ok_or_else(|| CudaError::Unavailable("CPU layers not present".into()))?;
        let c = self.config.hidden_size;
        let heads = self.config.num_heads;
        let hd = self.config.head_dim;
        let ffn = self.config.intermediate_size;
        let eps = self.config.norm_eps;

        let mut x_seq = x_init.to_vec();
        let mut v_first_seq = vec![0.0_f32; t * c];

        let matvec_bf16 = |w: &[u16], inp: &[f32], out_dim: usize, in_dim: usize| -> Vec<f32> {
            let mut out = vec![0.0_f32; out_dim];
            for o in 0..out_dim {
                let row = &w[o * in_dim..(o + 1) * in_dim];
                let mut sum = 0.0_f32;
                for i in 0..in_dim {
                    sum += bf16_to_f32_scalar(row[i]) * inp[i];
                }
                out[o] = sum;
            }
            out
        };

        for (l, layer) in layers.iter().enumerate() {
            if l == 0
                && let (Some(pw), Some(pb)) = (&layer.pre_norm_w, &layer.pre_norm_b)
            {
                let mut normed = vec![0.0_f32; t * c];
                layernorm_1d_cpu(&x_seq, Some(pw), Some(pb), &mut normed, t, c, eps)
                    .map_err(|e| CudaError::Unavailable(e.to_string()))?;
                x_seq = normed;
            }
            let mut norm_seq = vec![0.0_f32; t * c];
            layernorm_1d_cpu(
                &x_seq,
                Some(&layer.attn_norm_w),
                Some(&layer.attn_norm_b),
                &mut norm_seq,
                t,
                c,
                eps,
            )
            .map_err(|e| CudaError::Unavailable(e.to_string()))?;

            for step in 0..t {
                let norm = &norm_seq[step * c..(step + 1) * c];
                let prev = &state.att_shift[l];
                let mix = |fac: &[f32]| -> Vec<f32> {
                    (0..c)
                        .map(|i| norm[i] + (prev[i] - norm[i]) * fac[i])
                        .collect()
                };
                let r = matvec_bf16(&layer.r_proj, &mix(&layer.x_r), c, c);
                let mut k = matvec_bf16(&layer.k_proj, &mix(&layer.x_k), c, c);
                let mv = mix(&layer.x_v);
                let mut v = matvec_bf16(&layer.v_proj, &mv, c, c);

                let w_low: Vec<f32> = matvec_bf16(
                    &layer.w_lora0,
                    &mix(&layer.x_w),
                    self.config.decay_low_rank_dim,
                    c,
                )
                .into_iter()
                .map(f32::tanh)
                .collect();
                let mut w_exp =
                    matvec_bf16(&layer.w_lora2, &w_low, c, self.config.decay_low_rank_dim);
                for (w_slot, &wb) in w_exp.iter_mut().zip(layer.w_lora2_b.iter()) {
                    *w_slot = (-0.606_530_67 * sigmoid_f32(*w_slot + wb)).exp();
                }

                let a_low = matvec_bf16(
                    &layer.a_lora0,
                    &mix(&layer.x_a),
                    self.config.a_low_rank_dim,
                    c,
                );
                let mut a = matvec_bf16(&layer.a_lora2, &a_low, c, self.config.a_low_rank_dim);
                for (a_slot, &ab) in a.iter_mut().zip(layer.a_lora2_b.iter()) {
                    *a_slot = sigmoid_f32(*a_slot + ab);
                }

                let g_low: Vec<f32> = matvec_bf16(
                    &layer.g_lora0,
                    &mix(&layer.x_g),
                    self.config.gate_low_rank_dim,
                    c,
                )
                .into_iter()
                .map(sigmoid_f32)
                .collect();
                let g = matvec_bf16(&layer.g_lora2, &g_low, c, self.config.gate_low_rank_dim);

                if l == 0 {
                    v_first_seq[step * c..(step + 1) * c].copy_from_slice(&v);
                } else if let (Some(vl0), Some(vl2), Some(vlb)) =
                    (&layer.v_lora0, &layer.v_lora2, &layer.v_lora2_b)
                {
                    let v_low = matvec_bf16(vl0, &mv, self.config.v_low_rank_dim, c);
                    let vg = matvec_bf16(vl2, &v_low, c, self.config.v_low_rank_dim);
                    let vf = &v_first_seq[step * c..(step + 1) * c];
                    for i in 0..c {
                        v[i] += (vf[i] - v[i]) * sigmoid_f32(vg[i] + vlb[i]);
                    }
                }

                state.att_shift[l].copy_from_slice(norm);

                let mut kk = vec![0.0_f32; c];
                for h in 0..heads {
                    let base = h * hd;
                    let norm_sq: f32 = (0..hd)
                        .map(|d| {
                            let s = k[base + d] * layer.k_k[base + d];
                            s * s
                        })
                        .sum();
                    let inv = 1.0 / norm_sq.sqrt().max(1e-12);
                    for d in 0..hd {
                        let idx = base + d;
                        kk[idx] = k[idx] * layer.k_k[idx] * inv;
                        k[idx] *= 1.0 + (a[idx] - 1.0) * layer.k_a[idx];
                    }
                }

                let mut y = vec![0.0_f32; c];
                for h in 0..heads {
                    let base = h * hd;
                    let s_mat = &mut state.wkv[l][h * hd * hd..(h + 1) * hd * hd];
                    for i in 0..hd {
                        let row = &mut s_mat[i * hd..(i + 1) * hd];
                        let mut u_i = 0.0_f32;
                        for j in 0..hd {
                            u_i += row[j] * (-kk[base + j]);
                        }
                        let v_i = v[base + i];
                        let mut y_i = 0.0_f32;
                        for j in 0..hd {
                            let s_new = row[j] * w_exp[base + j]
                                + u_i * (kk[base + j] * a[base + j])
                                + v_i * k[base + j];
                            row[j] = s_new;
                            y_i += s_new * r[base + j];
                        }
                        y[base + i] = y_i;
                    }
                    let mean = y[base..base + hd].iter().sum::<f32>() / (hd as f32);
                    let var = y[base..base + hd]
                        .iter()
                        .map(|&v| (v - mean) * (v - mean))
                        .sum::<f32>()
                        / (hd as f32);
                    let inv_std = 1.0 / (var + (hd as f32) * eps).sqrt();
                    let alpha: f32 = (0..hd)
                        .map(|d| r[base + d] * k[base + d] * layer.r_k[base + d])
                        .sum();
                    for d in 0..hd {
                        let idx = base + d;
                        let gn =
                            (y[idx] - mean) * inv_std * layer.g_norm_w[idx] + layer.g_norm_b[idx];
                        y[idx] = (gn + alpha * v[idx]) * g[idx];
                    }
                }

                let o = matvec_bf16(&layer.o_proj, &y, c, c);
                for i in 0..c {
                    x_seq[step * c + i] += o[i];
                }
            }

            // FFN
            layernorm_1d_cpu(
                &x_seq,
                Some(&layer.ffn_norm_w),
                Some(&layer.ffn_norm_b),
                &mut norm_seq,
                t,
                c,
                eps,
            )
            .map_err(|e| CudaError::Unavailable(e.to_string()))?;
            for step in 0..t {
                let norm = &norm_seq[step * c..(step + 1) * c];
                let prev = &state.ffn_shift[l];
                let mixed: Vec<f32> = (0..c)
                    .map(|i| norm[i] + (prev[i] - norm[i]) * layer.ffn_x_k[i])
                    .collect();
                state.ffn_shift[l].copy_from_slice(norm);
                let mut fk = matvec_bf16(&layer.ffn_key, &mixed, ffn, c);
                for v in &mut fk {
                    let p = v.max(0.0);
                    *v = p * p;
                }
                let fv = matvec_bf16(&layer.ffn_val, &fk, c, ffn);
                for i in 0..c {
                    x_seq[step * c + i] += fv[i];
                }
                if !layer.extra_ffn_experts.is_empty() && step + 1 == t {
                    self.last_cpu_pre_expert_norm = norm.to_vec();
                    self.has_pre_expert_norm = true;
                }
                for exp in &layer.extra_ffn_experts {
                    let gate = if let (Some(slot), Some(batch_g)) =
                        (self.active_cpu_batch_slot, &exp.locked_batch_gates)
                        && slot < batch_g.len()
                    {
                        batch_g[slot]
                    } else if let Some(locked_g) = exp.locked_gate_override {
                        locked_g
                    } else {
                        let dot: f32 = (0..c).map(|i| norm[i] * exp.router_w[i]).sum();
                        sigmoid_f32(dot + exp.router_bias)
                    };
                    let mut ek = matvec_bf16(&exp.key_bf16, norm, exp.hidden_dim, c);
                    for v in &mut ek {
                        let p = v.max(0.0);
                        *v = p * p;
                    }
                    let ev = matvec_bf16(&exp.val_bf16, &ek, c, exp.hidden_dim);
                    for i in 0..c {
                        x_seq[step * c + i] += gate * ev[i];
                    }
                }
            }
        }

        if !need_final_hidden {
            return Ok(Vec::new());
        }
        let mut out = vec![0.0_f32; t * c];
        layernorm_1d_cpu(
            &x_seq,
            Some(&self.final_norm_w),
            Some(&self.final_norm_b),
            &mut out,
            t,
            c,
            eps,
        )
        .map_err(|e| CudaError::Unavailable(e.to_string()))?;
        if t > 0 {
            self.last_cpu_pre_norm_hidden = x_seq[(t - 1) * c..t * c].to_vec();
            self.last_cpu_post_norm_hidden = out[(t - 1) * c..t * c].to_vec();
        }
        Ok(out)
    }
}

trait IntoGrid {
    fn into_grid(self) -> (u32, u32, u32);
}

impl IntoGrid for u32 {
    fn into_grid(self) -> (u32, u32, u32) {
        (self, 1, 1)
    }
}

// ============================================================================
// 2. Full-Depth HuggingFace Qwen3-8B Encoder
// ============================================================================

#[derive(Clone, Debug)]
pub struct Qwen3EncoderConfig {
    pub vocab_size: usize,
    pub d_model: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub intermediate_dim: usize,
    pub eps: f32,
    pub rope_theta: f32,
}

/// GPU-resident (or CPU fallback) KV cache for a batch of `B` independent Qwen3-8B sequences.
///
/// Device layout (layer-major):
/// - `d_k_cache`, `d_v_cache`: `[num_layers, batch, num_kv_heads, max_seq, head_dim]` f32
///
/// Each sequence `b` tracks its own exact token count `cache_lens[b]`, supporting arbitrary
/// variable-length prompts without left-padding or RoPE position drift.
pub struct GpuQwen3KvCache {
    batch: usize,
    max_seq: usize,
    num_layers: usize,
    num_kv_heads: usize,
    head_dim: usize,
    cache_lens: Vec<usize>,
    d_k_cache: Option<CudaBuf<f32>>,
    d_v_cache: Option<CudaBuf<f32>>,
    cpu_histories: Option<Vec<Vec<u32>>>,
}

impl GpuQwen3KvCache {
    pub fn batch(&self) -> usize {
        self.batch
    }

    pub fn max_seq(&self) -> usize {
        self.max_seq
    }

    pub fn cache_lens(&self) -> &[usize] {
        &self.cache_lens
    }

    pub fn is_gpu(&self) -> bool {
        self.d_k_cache.is_some()
    }

    pub fn clear(&mut self) {
        self.cache_lens.fill(0);
        if let Some(hists) = self.cpu_histories.as_mut() {
            for h in hists.iter_mut() {
                h.clear();
            }
        }
    }

    #[inline]
    fn layer_stride_elems(&self) -> usize {
        self.batch * self.num_kv_heads * self.max_seq * self.head_dim
    }

    #[inline]
    fn k_layer_dptr(&self, layer: usize) -> u64 {
        let off = layer * self.layer_stride_elems();
        self.d_k_cache.as_ref().expect("gpu k_cache").as_dptr()
            + ((off * std::mem::size_of::<f32>()) as u64)
    }

    #[inline]
    fn v_layer_dptr(&self, layer: usize) -> u64 {
        let off = layer * self.layer_stride_elems();
        self.d_v_cache.as_ref().expect("gpu v_cache").as_dptr()
            + ((off * std::mem::size_of::<f32>()) as u64)
    }
}

/// Per-layer BF16 weight snapshot for `ResidentQwen3Encoder` upper-layer rollback (`L24..=L35`).
#[derive(Clone, Debug)]
pub struct Qwen3LayerUpperSnapshot {
    pub layer: usize,
    pub o_proj: Vec<u16>,
    pub gate_proj: Vec<u16>,
    pub up_proj: Vec<u16>,
    pub down_proj: Vec<u16>,
}

/// Complete BF16 weight snapshot of `ResidentQwen3Encoder` layers `layer_start..=layer_end` + `lm_head`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Qwen3StopReason {
    EosToken,
    StopSequence,
    LengthLimit,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Qwen3BatchGenOutput {
    pub text: String,
    pub token_ids: Vec<u32>,
    pub prompt_tokens: usize,
    pub stop_reason: Qwen3StopReason,
}

#[inline]
fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Deterministic top-k + top-p (nucleus) sampler with SplitMix64 PRNG.
/// When `temperature <= 0.0`, returns exact deterministic argmax (matching GPU argmax tie-break).
/// When `top_k == 0`, disables top-k truncation (pure top-p).
pub fn sample_top_k_top_p_splitmix64(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    top_k: usize,
    rng_state: &mut u64,
) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    if temperature <= 0.0 || !temperature.is_finite() {
        return best_idx as u32;
    }
    let inv_t = 1.0_f64 / (temperature as f64);
    let max_f64 = best_val as f64;
    // Keep all tokens within 14.0 nats of the scaled max (exp(-14) < 8.4e-7).
    let cutoff = max_f64 - 14.0 * (temperature as f64);
    let mut cands: Vec<(usize, f64)> = Vec::with_capacity(256);
    for (i, &v) in logits.iter().enumerate() {
        let vf = v as f64;
        if vf >= cutoff && vf.is_finite() {
            cands.push((i, ((vf - max_f64) * inv_t).exp()));
        }
    }
    if cands.is_empty() {
        return best_idx as u32;
    }
    cands.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });
    if top_k > 0 && cands.len() > top_k {
        cands.truncate(top_k);
    }
    let total_w: f64 = cands.iter().map(|(_, w)| *w).sum();
    if total_w <= 0.0 || !total_w.is_finite() {
        return best_idx as u32;
    }
    let p_cap = (top_p as f64).clamp(1e-6, 1.0);
    let mut cum_p = 0.0_f64;
    let mut keep_n = 0usize;
    let mut kept_w = 0.0_f64;
    for &(_, w) in &cands {
        keep_n += 1;
        kept_w += w;
        cum_p += w / total_w;
        if cum_p >= p_cap {
            break;
        }
    }
    let u = ((splitmix64_next(rng_state) >> 11) as f64) * (1.0_f64 / ((1u64 << 53) as f64));
    let target = u * kept_w;
    let mut acc = 0.0_f64;
    for &(idx, w) in &cands[..keep_n] {
        acc += w;
        if acc >= target {
            return idx as u32;
        }
    }
    cands[keep_n - 1].0 as u32
}

/// Deterministic top-p (nucleus) sampler with SplitMix64 PRNG.
/// When `temperature <= 0.0`, returns exact deterministic argmax (matching GPU argmax tie-break).
pub fn sample_top_p_splitmix64(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    rng_state: &mut u64,
) -> u32 {
    sample_top_k_top_p_splitmix64(logits, temperature, top_p, 0, rng_state)
}

/// Returns true once `decoded` contains an opening ```` ```rust ```` fence followed by a closing ```` \n``` ```` line.
pub fn has_complete_rust_fence(decoded: &str) -> bool {
    let Some(open) = decoded.find("```rust") else {
        return false;
    };
    let rest = &decoded[open + 7..];
    let Some(nl) = rest.find('\n') else {
        return false;
    };
    let body = &rest[nl + 1..];
    for line in body.lines() {
        if line.trim() == "```" {
            return true;
        }
    }
    false
}

#[derive(Clone, Debug)]
pub struct Qwen3UpperWeightsSnapshot {
    pub layer_start: usize,
    pub layer_end: usize,
    pub layers: Vec<Qwen3LayerUpperSnapshot>,
    pub lm_head: Option<Vec<u16>>,
}

impl Qwen3UpperWeightsSnapshot {
    const BLOB_MAGIC: &'static [u8; 8] = b"Q3BF16V1";

    /// Deterministic SHA-256 over base revision, layer range, tensor shapes, and raw BF16 bytes.
    pub fn sha256_hex(&self, base_revision: &str) -> String {
        let mut h = Sha256::new();
        h.update(Self::BLOB_MAGIC);
        h.update((base_revision.len() as u64).to_le_bytes());
        h.update(base_revision.as_bytes());
        h.update((self.layer_start as u64).to_le_bytes());
        h.update((self.layer_end as u64).to_le_bytes());
        h.update((self.layers.len() as u64).to_le_bytes());
        for ls in &self.layers {
            h.update((ls.layer as u64).to_le_bytes());
            for (name, data) in [
                ("o_proj", &ls.o_proj),
                ("gate_proj", &ls.gate_proj),
                ("up_proj", &ls.up_proj),
                ("down_proj", &ls.down_proj),
            ] {
                h.update((name.len() as u64).to_le_bytes());
                h.update(name.as_bytes());
                h.update((data.len() as u64).to_le_bytes());
                for &u in data {
                    h.update(u.to_le_bytes());
                }
            }
        }
        match &self.lm_head {
            Some(lm) => {
                h.update([1u8]);
                h.update((lm.len() as u64).to_le_bytes());
                for &u in lm {
                    h.update(u.to_le_bytes());
                }
            }
            None => h.update([0u8]),
        }
        format!("{:x}", h.finalize())
    }

    /// Persist upper-layer BF16 snapshot to disk with self-verifying header and return SHA-256 hex.
    pub fn save_binary_file(&self, path: &Path, base_revision: &str) -> Result<String, String> {
        use std::io::{BufWriter, Write};
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("create_dir_all {}: {e}", parent.display()))?;
        }
        let digest = self.sha256_hex(base_revision);
        let file = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
        let mut w = BufWriter::new(file);
        let write_u64 = |w: &mut BufWriter<File>, v: u64| -> Result<(), String> {
            w.write_all(&v.to_le_bytes())
                .map_err(|e| format!("write u64: {e}"))
        };
        let write_u16_slice = |w: &mut BufWriter<File>, data: &[u16]| -> Result<(), String> {
            write_u64(w, data.len() as u64)?;
            let mut buf = Vec::with_capacity(data.len().min(65536) * 2);
            for chunk in data.chunks(65536) {
                buf.clear();
                for &u in chunk {
                    buf.extend_from_slice(&u.to_le_bytes());
                }
                w.write_all(&buf).map_err(|e| format!("write bf16: {e}"))?;
            }
            Ok(())
        };

        w.write_all(Self::BLOB_MAGIC)
            .map_err(|e| format!("write magic: {e}"))?;
        write_u64(&mut w, base_revision.len() as u64)?;
        w.write_all(base_revision.as_bytes())
            .map_err(|e| format!("write rev: {e}"))?;
        write_u64(&mut w, self.layer_start as u64)?;
        write_u64(&mut w, self.layer_end as u64)?;
        write_u64(&mut w, self.layers.len() as u64)?;
        for ls in &self.layers {
            write_u64(&mut w, ls.layer as u64)?;
            write_u16_slice(&mut w, &ls.o_proj)?;
            write_u16_slice(&mut w, &ls.gate_proj)?;
            write_u16_slice(&mut w, &ls.up_proj)?;
            write_u16_slice(&mut w, &ls.down_proj)?;
        }
        match &self.lm_head {
            Some(lm) => {
                w.write_all(&[1u8])
                    .map_err(|e| format!("write lm flag: {e}"))?;
                write_u16_slice(&mut w, lm)?;
            }
            None => {
                w.write_all(&[0u8])
                    .map_err(|e| format!("write lm flag: {e}"))?;
            }
        }
        w.flush().map_err(|e| format!("flush: {e}"))?;
        Ok(digest)
    }

    /// Load upper-layer BF16 snapshot from disk and verify exact base revision & SHA-256 digest.
    pub fn load_binary_file(
        path: &Path,
        expected_base_revision: &str,
        expected_sha256: &str,
    ) -> Result<Self, String> {
        use std::io::BufReader;
        let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut r = BufReader::new(file);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)
            .map_err(|e| format!("read magic: {e}"))?;
        if &magic != Self::BLOB_MAGIC {
            return Err("invalid Qwen3 BF16 blob magic".to_string());
        }
        let read_u64 = |r: &mut BufReader<File>| -> Result<u64, String> {
            let mut b = [0u8; 8];
            r.read_exact(&mut b).map_err(|e| format!("read u64: {e}"))?;
            Ok(u64::from_le_bytes(b))
        };
        let read_u16_vec = |r: &mut BufReader<File>| -> Result<Vec<u16>, String> {
            let n = read_u64(r)? as usize;
            let mut raw = vec![0u8; n * 2];
            r.read_exact(&mut raw)
                .map_err(|e| format!("read bf16 len={n}: {e}"))?;
            let mut out = Vec::with_capacity(n);
            for c in raw.chunks_exact(2) {
                out.push(u16::from_le_bytes([c[0], c[1]]));
            }
            Ok(out)
        };
        let rev_len = read_u64(&mut r)? as usize;
        let mut rev_bytes = vec![0u8; rev_len];
        r.read_exact(&mut rev_bytes)
            .map_err(|e| format!("read rev: {e}"))?;
        let rev = String::from_utf8(rev_bytes).map_err(|e| format!("utf8 rev: {e}"))?;
        if rev != expected_base_revision {
            return Err(format!(
                "base_revision mismatch: blob has `{rev}`, expected `{expected_base_revision}`"
            ));
        }
        let layer_start = read_u64(&mut r)? as usize;
        let layer_end = read_u64(&mut r)? as usize;
        let num_layers = read_u64(&mut r)? as usize;
        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            let layer = read_u64(&mut r)? as usize;
            let o_proj = read_u16_vec(&mut r)?;
            let gate_proj = read_u16_vec(&mut r)?;
            let up_proj = read_u16_vec(&mut r)?;
            let down_proj = read_u16_vec(&mut r)?;
            layers.push(Qwen3LayerUpperSnapshot {
                layer,
                o_proj,
                gate_proj,
                up_proj,
                down_proj,
            });
        }
        let mut lm_flag = [0u8; 1];
        r.read_exact(&mut lm_flag)
            .map_err(|e| format!("read lm flag: {e}"))?;
        let lm_head = if lm_flag[0] == 1 {
            Some(read_u16_vec(&mut r)?)
        } else {
            None
        };
        let snap = Self {
            layer_start,
            layer_end,
            layers,
            lm_head,
        };
        let actual_sha = snap.sha256_hex(&rev);
        if !expected_sha256.is_empty() && actual_sha != expected_sha256 {
            return Err(format!(
                "Qwen3 BF16 blob sha256 mismatch: actual `{actual_sha}` != expected `{expected_sha256}`"
            ));
        }
        Ok(snap)
    }
}

pub(crate) struct CpuQwen3Layer {
    pub(crate) input_layernorm: Vec<f32>,
    pub(crate) q_proj: Vec<u16>,
    pub(crate) k_proj: Vec<u16>,
    pub(crate) v_proj: Vec<u16>,
    pub(crate) o_proj: Vec<u16>,
    pub(crate) q_norm: Vec<f32>,
    pub(crate) k_norm: Vec<f32>,
    pub(crate) post_attention_layernorm: Vec<f32>,
    pub(crate) gate_proj: Vec<u16>,
    pub(crate) up_proj: Vec<u16>,
    pub(crate) down_proj: Vec<u16>,
}

pub(crate) struct GpuQwen3EncLayer {
    pub(crate) input_layernorm: CudaBuf<f32>,
    pub(crate) qkv_proj: CudaBuf<u16>,
    pub(crate) o_proj: CudaBuf<u16>,
    pub(crate) q_norm: CudaBuf<f32>,
    pub(crate) k_norm: CudaBuf<f32>,
    pub(crate) post_attention_layernorm: CudaBuf<f32>,
    pub(crate) gate_up_proj: CudaBuf<u16>,
    pub(crate) down_proj: CudaBuf<u16>,
}

struct GpuQwen3EncScratch {
    cap_t: usize,
    cap_b: usize,
    d_token_ids: CudaBuf<u32>,
    d_lengths: CudaBuf<i32>,
    d_last_rows: CudaBuf<f32>,
    d_a_bf16: CudaBuf<u16>,
    d_w_f32: CudaBuf<f32>,
    d_h: CudaBuf<f32>,
    d_norm: CudaBuf<f32>,
    d_qkv: CudaBuf<f32>,
    d_q: CudaBuf<f32>,
    d_k: CudaBuf<f32>,
    d_v: CudaBuf<f32>,
    d_q_rot: CudaBuf<f32>,
    d_k_rot: CudaBuf<f32>,
    d_attn: CudaBuf<f32>,
    d_proj: CudaBuf<f32>,
    d_gate_up: CudaBuf<f32>,
    d_swiglu: CudaBuf<f32>,
    d_positions: CudaBuf<i32>,
}

impl GpuQwen3EncScratch {
    fn new(
        ctx: &Arc<CudaContext>,
        cfg: &Qwen3EncoderConfig,
        cap_t: usize,
        cap_b: usize,
    ) -> Result<Self, CudaError> {
        let q_dim = cfg.num_heads * cfg.head_dim;
        let kv_dim = cfg.num_kv_heads * cfg.head_dim;
        let max_w_elems =
            ((2 * cfg.intermediate_dim) * cfg.d_model).max((q_dim + 2 * kv_dim) * cfg.d_model);
        Ok(Self {
            cap_t,
            cap_b,
            d_token_ids: CudaBuf::alloc_u32(ctx, cap_t)?,
            d_lengths: CudaBuf::alloc_i32(ctx, cap_b)?,
            d_last_rows: CudaBuf::alloc(ctx, cap_b * cfg.d_model)?,
            d_a_bf16: CudaBuf::alloc_u16(
                ctx,
                cap_t * cfg.intermediate_dim.max(cfg.d_model).max(q_dim),
            )?,
            d_w_f32: CudaBuf::alloc(ctx, max_w_elems)?,
            d_h: CudaBuf::alloc(ctx, cap_t * cfg.d_model)?,
            d_norm: CudaBuf::alloc(ctx, cap_t * cfg.d_model)?,
            d_qkv: CudaBuf::alloc(ctx, cap_t * (q_dim + 2 * kv_dim))?,
            d_q: CudaBuf::alloc(ctx, cap_t * q_dim)?,
            d_k: CudaBuf::alloc(ctx, cap_t * kv_dim)?,
            d_v: CudaBuf::alloc(ctx, cap_t * kv_dim)?,
            d_q_rot: CudaBuf::alloc(ctx, cap_t * q_dim)?,
            d_k_rot: CudaBuf::alloc(ctx, cap_t * kv_dim)?,
            d_attn: CudaBuf::alloc(ctx, cap_t * q_dim)?,
            d_proj: CudaBuf::alloc(ctx, cap_t * cfg.d_model)?,
            d_gate_up: CudaBuf::alloc(ctx, cap_t * 2 * cfg.intermediate_dim)?,
            d_swiglu: CudaBuf::alloc(ctx, cap_t * cfg.intermediate_dim)?,
            d_positions: CudaBuf::alloc_i32(ctx, cap_t)?,
        })
    }
}

/// Full-depth GPU-resident (or CPU reference) HuggingFace `Qwen3-8B` encoder with
/// exact BPE tokenizer, Q/K head RMSNorm, NeoX RoPE, GPU causal GQA attention, and
/// `last-token/final-norm/l2` pooling.
pub struct ResidentQwen3Encoder {
    pub config: Qwen3EncoderConfig,
    tokenizer: Qwen3Tokenizer,
    engine: SwarmGpuEngine,
    embed_tokens_bf16: Vec<u16>,
    final_norm: Vec<f32>,
    cpu_layers: Option<Vec<CpuQwen3Layer>>,
    gpu_embed_bf16: Option<CudaBuf<u16>>,
    gpu_layers: Option<Vec<GpuQwen3EncLayer>>,
    gpu_final_norm: Option<CudaBuf<f32>>,
    scratch: Option<GpuQwen3EncScratch>,
    gpu_lm_head_bf16: Option<CudaBuf<u16>>,
    cpu_lm_head_bf16: Option<Vec<u16>>,
    d_logits: Option<CudaBuf<f32>>,
    d_argmax_ids: Option<CudaBuf<u32>>,
}

impl ResidentQwen3Encoder {
    /// Load full-depth (or `max_layers`) Qwen3-8B encoder from a HuggingFace model directory.
    pub fn load_safetensors_dir<P: AsRef<Path>>(
        engine: &SwarmGpuEngine,
        dir: P,
        max_layers: Option<usize>,
    ) -> Result<Self, String> {
        let dir = dir.as_ref();
        let tokenizer = Qwen3Tokenizer::load(dir)?;
        let cfg_str = std::fs::read_to_string(dir.join("config.json"))
            .map_err(|e| format!("read Qwen3 config.json: {e}"))?;
        let cfg: serde_json::Value =
            serde_json::from_str(&cfg_str).map_err(|e| format!("parse Qwen3 config.json: {e}"))?;

        let total_layers = cfg["num_hidden_layers"]
            .as_u64()
            .ok_or_else(|| "missing num_hidden_layers".to_string())?
            as usize;
        let d_model = cfg["hidden_size"]
            .as_u64()
            .ok_or_else(|| "missing hidden_size".to_string())? as usize;
        let num_heads = cfg["num_attention_heads"]
            .as_u64()
            .ok_or_else(|| "missing num_attention_heads".to_string())?
            as usize;
        let num_kv_heads = cfg["num_key_value_heads"]
            .as_u64()
            .ok_or_else(|| "missing num_key_value_heads".to_string())?
            as usize;
        let head_dim = cfg["head_dim"]
            .as_u64()
            .map(|x| x as usize)
            .unwrap_or(d_model / num_heads);
        let intermediate_dim = cfg["intermediate_size"]
            .as_u64()
            .ok_or_else(|| "missing intermediate_size".to_string())?
            as usize;
        let vocab_size = cfg["vocab_size"].as_u64().unwrap_or(151936) as usize;
        let eps = cfg["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32;
        let rope_theta = cfg["rope_theta"].as_f64().unwrap_or(1_000_000.0) as f32;

        let num_layers = max_layers.unwrap_or(total_layers).min(total_layers).max(1);
        let config = Qwen3EncoderConfig {
            vocab_size,
            d_model,
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            intermediate_dim,
            eps,
            rope_theta,
        };

        let mut reader = ShardedSafeTensors::open_dir(dir)?;
        let (_, embed_tokens_bf16) = reader.read_bf16_u16("model.embed_tokens.weight")?;
        let (_, final_norm) = reader.read_f32("model.norm.weight")?;

        let use_gpu = engine.cuda_context().is_some() && engine.cublas().is_some();
        let mut cpu_layers = if use_gpu {
            None
        } else {
            Some(Vec::with_capacity(num_layers))
        };
        let mut gpu_layers = if use_gpu {
            Some(Vec::with_capacity(num_layers))
        } else {
            None
        };

        for l in 0..num_layers {
            let p = format!("model.layers.{l}");
            let input_layernorm = reader.read_f32(&format!("{p}.input_layernorm.weight"))?.1;
            let q_proj = reader
                .read_bf16_u16(&format!("{p}.self_attn.q_proj.weight"))?
                .1;
            let k_proj = reader
                .read_bf16_u16(&format!("{p}.self_attn.k_proj.weight"))?
                .1;
            let v_proj = reader
                .read_bf16_u16(&format!("{p}.self_attn.v_proj.weight"))?
                .1;
            let o_proj = reader
                .read_bf16_u16(&format!("{p}.self_attn.o_proj.weight"))?
                .1;
            let q_norm = reader
                .read_f32(&format!("{p}.self_attn.q_norm.weight"))
                .map(|(_, v)| v)
                .unwrap_or_else(|_| vec![1.0_f32; head_dim]);
            let k_norm = reader
                .read_f32(&format!("{p}.self_attn.k_norm.weight"))
                .map(|(_, v)| v)
                .unwrap_or_else(|_| vec![1.0_f32; head_dim]);
            let post_attention_layernorm = reader
                .read_f32(&format!("{p}.post_attention_layernorm.weight"))?
                .1;
            let gate_proj = reader
                .read_bf16_u16(&format!("{p}.mlp.gate_proj.weight"))?
                .1;
            let up_proj = reader.read_bf16_u16(&format!("{p}.mlp.up_proj.weight"))?.1;
            let down_proj = reader
                .read_bf16_u16(&format!("{p}.mlp.down_proj.weight"))?
                .1;

            if let Some(ctx) = engine.cuda_context() {
                let mut qkv_proj = Vec::with_capacity(q_proj.len() + k_proj.len() + v_proj.len());
                qkv_proj.extend_from_slice(&q_proj);
                qkv_proj.extend_from_slice(&k_proj);
                qkv_proj.extend_from_slice(&v_proj);
                let mut gate_up_proj = Vec::with_capacity(gate_proj.len() + up_proj.len());
                gate_up_proj.extend_from_slice(&gate_proj);
                gate_up_proj.extend_from_slice(&up_proj);
                gpu_layers.as_mut().unwrap().push(GpuQwen3EncLayer {
                    input_layernorm: CudaBuf::from_slice(ctx, &input_layernorm)
                        .map_err(|e| e.to_string())?,
                    qkv_proj: CudaBuf::from_slice_u16(ctx, &qkv_proj).map_err(|e| e.to_string())?,
                    o_proj: CudaBuf::from_slice_u16(ctx, &o_proj).map_err(|e| e.to_string())?,
                    q_norm: CudaBuf::from_slice(ctx, &q_norm).map_err(|e| e.to_string())?,
                    k_norm: CudaBuf::from_slice(ctx, &k_norm).map_err(|e| e.to_string())?,
                    post_attention_layernorm: CudaBuf::from_slice(ctx, &post_attention_layernorm)
                        .map_err(|e| e.to_string())?,
                    gate_up_proj: CudaBuf::from_slice_u16(ctx, &gate_up_proj)
                        .map_err(|e| e.to_string())?,
                    down_proj: CudaBuf::from_slice_u16(ctx, &down_proj)
                        .map_err(|e| e.to_string())?,
                });
            } else {
                cpu_layers.as_mut().unwrap().push(CpuQwen3Layer {
                    input_layernorm,
                    q_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                    q_norm,
                    k_norm,
                    post_attention_layernorm,
                    gate_proj,
                    up_proj,
                    down_proj,
                });
            }
        }

        let (gpu_embed_bf16, gpu_final_norm, scratch, embed_tokens_bf16) = if let Some(ctx) =
            engine.cuda_context()
        {
            (
                Some(CudaBuf::from_slice_u16(ctx, &embed_tokens_bf16).map_err(|e| e.to_string())?),
                Some(CudaBuf::from_slice(ctx, &final_norm).map_err(|e| e.to_string())?),
                Some(GpuQwen3EncScratch::new(ctx, &config, 256, 32).map_err(|e| e.to_string())?),
                Vec::new(),
            )
        } else {
            (None, None, None, embed_tokens_bf16)
        };

        Ok(Self {
            config,
            tokenizer,
            engine: engine.clone(),
            embed_tokens_bf16,
            final_norm,
            cpu_layers,
            gpu_embed_bf16,
            gpu_layers,
            gpu_final_norm,
            scratch,
            gpu_lm_head_bf16: None,
            cpu_lm_head_bf16: None,
            d_logits: None,
            d_argmax_ids: None,
        })
    }

    /// Load `lm_head.weight` (falling back to `model.embed_tokens.weight` if tied) for causal LM generation.
    pub fn load_lm_head<P: AsRef<Path>>(&mut self, dir: P) -> Result<(), String> {
        let mut reader = ShardedSafeTensors::open_dir(dir.as_ref())?;
        let (shape, lm_head_bf16) = match reader.read_bf16_u16("lm_head.weight") {
            Ok(v) => v,
            Err(_) => reader.read_bf16_u16("model.embed_tokens.weight")?,
        };
        if shape.len() != 2 || shape[0] != self.config.vocab_size || shape[1] != self.config.d_model
        {
            return Err(format!(
                "lm_head.weight shape mismatch: expected [{}, {}], got {:?}",
                self.config.vocab_size, self.config.d_model, shape
            ));
        }
        if let Some(ctx) = self.engine.cuda_context()
            && self.gpu_layers.is_some()
        {
            self.gpu_lm_head_bf16 =
                Some(CudaBuf::from_slice_u16(ctx, &lm_head_bf16).map_err(|e| e.to_string())?);
            self.d_logits =
                Some(CudaBuf::alloc(ctx, self.config.vocab_size).map_err(|e| e.to_string())?);
            self.d_argmax_ids = Some(CudaBuf::alloc_u32(ctx, 16).map_err(|e| e.to_string())?);
            self.cpu_lm_head_bf16 = None;
        } else {
            self.cpu_lm_head_bf16 = Some(lm_head_bf16);
        }
        Ok(())
    }

    pub fn has_lm_head(&self) -> bool {
        self.gpu_lm_head_bf16.is_some() || self.cpu_lm_head_bf16.is_some()
    }

    pub fn is_cuda(&self) -> bool {
        self.gpu_layers.is_some()
    }

    pub fn num_layers(&self) -> usize {
        self.config.num_layers
    }

    pub fn tokenizer(&self) -> &Qwen3Tokenizer {
        &self.tokenizer
    }

    /// Run a causal forward pass over `ids` and return unnormalized next-token logits (`vocab_size`).
    pub fn forward_last_logits(&mut self, ids: &[u32]) -> Result<Vec<f32>, CudaError> {
        if ids.is_empty() {
            return Err(CudaError::BufferMismatch {
                expected: 1,
                actual: 0,
            });
        }
        if !self.has_lm_head() {
            return Err(CudaError::Unavailable(
                "Qwen3 lm_head.weight not loaded; call load_lm_head() first".to_string(),
            ));
        }
        let t = ids.len();
        for &id in ids {
            if id as usize >= self.config.vocab_size {
                return Err(CudaError::Unavailable(format!(
                    "Qwen3 token ID {id} >= vocab_size {}",
                    self.config.vocab_size
                )));
            }
        }
        let v = self.config.vocab_size;
        let d = self.config.d_model;
        if self.gpu_layers.is_some() {
            let _ = self.forward_gpu_batch(ids, 1, t, &[t])?;
            let ctx = self.engine.cuda_context().cloned().expect("cuda context");
            let cublas = self.engine.cublas().cloned().expect("cublas");
            let scratch = self.scratch.as_mut().expect("scratch");
            let lm_head = self.gpu_lm_head_bf16.as_ref().expect("gpu_lm_head_bf16");
            let d_logits = self.d_logits.as_mut().expect("d_logits");
            gpu_linear_bf16(
                &ctx,
                &cublas,
                1,
                v,
                d,
                &scratch.d_last_rows,
                &mut scratch.d_a_bf16,
                lm_head,
                &mut scratch.d_w_f32,
                d_logits,
            )?;
            let mut logits = vec![0.0_f32; v];
            d_logits.copy_to_host_prefix(&mut logits)?;
            Ok(logits)
        } else {
            let mut h_init = vec![0.0_f32; t * d];
            for (step, &id) in ids.iter().enumerate() {
                let src = &self.embed_tokens_bf16[id as usize * d..(id as usize + 1) * d];
                let dst = &mut h_init[step * d..(step + 1) * d];
                for j in 0..d {
                    dst[j] = bf16_to_f32_scalar(src[j]);
                }
            }
            let last_hidden = self.forward_cpu(&h_init, t)?;
            let w = self.cpu_lm_head_bf16.as_ref().expect("cpu_lm_head_bf16");
            let mut logits = vec![0.0_f32; v];
            for row in 0..v {
                let w_row = &w[row * d..(row + 1) * d];
                let mut sum = 0.0_f32;
                for j in 0..d {
                    sum += last_hidden[j] * bf16_to_f32_scalar(w_row[j]);
                }
                logits[row] = sum;
            }
            Ok(logits)
        }
    }

    /// Allocate a GPU-resident (or CPU fallback) KV cache for `batch` sequences of up to `max_seq` tokens.
    pub fn alloc_kv_cache(&self, batch: usize, max_seq: usize) -> Result<GpuQwen3KvCache, CudaError> {
        if batch == 0 || max_seq == 0 {
            return Err(CudaError::BufferMismatch {
                expected: 1,
                actual: 0,
            });
        }
        let num_layers = self.config.num_layers;
        let num_kv_heads = self.config.num_kv_heads;
        let head_dim = self.config.head_dim;

        if let Some(ctx) = self.engine.cuda_context()
            && self.gpu_layers.is_some()
        {
            let total = num_layers
                .checked_mul(batch)
                .and_then(|v| v.checked_mul(num_kv_heads))
                .and_then(|v| v.checked_mul(max_seq))
                .and_then(|v| v.checked_mul(head_dim))
                .ok_or(CudaError::BufferMismatch {
                    expected: usize::MAX,
                    actual: usize::MAX,
                })?;
            let d_k_cache = CudaBuf::alloc(ctx, total)?;
            let d_v_cache = CudaBuf::alloc(ctx, total)?;
            Ok(GpuQwen3KvCache {
                batch,
                max_seq,
                num_layers,
                num_kv_heads,
                head_dim,
                cache_lens: vec![0usize; batch],
                d_k_cache: Some(d_k_cache),
                d_v_cache: Some(d_v_cache),
                cpu_histories: None,
            })
        } else {
            Ok(GpuQwen3KvCache {
                batch,
                max_seq,
                num_layers,
                num_kv_heads,
                head_dim,
                cache_lens: vec![0usize; batch],
                d_k_cache: None,
                d_v_cache: None,
                cpu_histories: Some(vec![Vec::new(); batch]),
            })
        }
    }

    fn validate_kv_cache(&self, cache: &GpuQwen3KvCache) -> Result<(), CudaError> {
        if cache.num_layers != self.config.num_layers
            || cache.num_kv_heads != self.config.num_kv_heads
            || cache.head_dim != self.config.head_dim
        {
            return Err(CudaError::Unavailable(
                "GpuQwen3KvCache dimensions do not match Qwen3 model config".to_string(),
            ));
        }
        Ok(())
    }

    /// Exact GPU-resident FP32 KV-cache byte footprint (`K + V`) for `(batch, max_seq)`.
    pub fn kv_cache_bytes(&self, batch: usize, max_seq: usize) -> usize {
        self.config
            .num_layers
            .saturating_mul(batch)
            .saturating_mul(self.config.num_kv_heads)
            .saturating_mul(max_seq)
            .saturating_mul(self.config.head_dim)
            .saturating_mul(2)
            .saturating_mul(std::mem::size_of::<f32>())
    }

    /// Prefill `prompts` (length `cache.batch()`, variable token lengths) into `cache` once,
    /// returning unnormalized next-token logits `[B][vocab_size]`.
    pub fn prefill_kv_cache_batch_logits(
        &mut self,
        cache: &mut GpuQwen3KvCache,
        prompts: &[Vec<u32>],
    ) -> Result<Vec<Vec<f32>>, CudaError> {
        self.prefill_kv_cache_batch_inner(cache, prompts, true)
            .map(|(logits, _)| logits.expect("logits requested"))
    }

    /// Prefill `prompts` into `cache` once, returning ONLY greedy argmax next-token IDs `[B]`.
    pub fn prefill_kv_cache_batch_argmax(
        &mut self,
        cache: &mut GpuQwen3KvCache,
        prompts: &[Vec<u32>],
    ) -> Result<Vec<u32>, CudaError> {
        self.prefill_kv_cache_batch_inner(cache, prompts, false)
            .map(|(_, ids)| ids.expect("argmax ids"))
    }

    /// Run a single `O(T)` incremental KV-cached decode step across `B = tokens.len()` sequences
    /// using `qwen3_kv_cache_append_rope_f32` + `qwen3_attn_kv_decode_f32` (`grid = (B, n_heads)`).
    /// Returns unnormalized next-token logits `[B][vocab_size]`.
    pub fn forward_last_logits_kv_batch_step(
        &mut self,
        cache: &mut GpuQwen3KvCache,
        tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>, CudaError> {
        self.step_kv_cache_batch_inner(cache, tokens, true)
            .map(|(logits, _)| logits.expect("logits requested"))
    }

    /// Run a single `O(T)` incremental KV-cached decode step across `B = tokens.len()` sequences,
    /// returning ONLY greedy argmax next-token IDs `[B]`.
    pub fn step_kv_cache_batch_argmax(
        &mut self,
        cache: &mut GpuQwen3KvCache,
        tokens: &[u32],
    ) -> Result<Vec<u32>, CudaError> {
        self.step_kv_cache_batch_inner(cache, tokens, false)
            .map(|(_, ids)| ids.expect("argmax ids"))
    }

    /// Legacy no-cache greedy decoding reference (`O(T^2)` re-prefill per token via `forward_last_logits`).
    /// Retained for exact parity and speedup benchmarking against KV-cached `generate_greedy`.
    pub fn generate_greedy_no_cache(
        &mut self,
        prompt: &str,
        max_new_tokens: usize,
        stop_token_ids: &[u32],
        stop_sequences: &[&str],
    ) -> Result<(String, Vec<u32>, usize), CudaError> {
        let mut ids = self.tokenizer.encode_with_special(prompt);
        let prompt_tokens = ids.len();
        let mut generated = Vec::with_capacity(max_new_tokens);
        for _ in 0..max_new_tokens {
            let logits = self.forward_last_logits(&ids)?;
            let best_id = argmax_slice_f32(&logits);
            if stop_token_ids.contains(&best_id) {
                break;
            }
            generated.push(best_id);
            ids.push(best_id);
            if !stop_sequences.is_empty() {
                let decoded = self.tokenizer.decode(&generated, true);
                if stop_sequences.iter().any(|s| decoded.contains(s)) {
                    break;
                }
            }
        }
        let mut text = self.tokenizer.decode(&generated, true);
        for s in stop_sequences {
            if let Some(pos) = text.find(s) {
                text.truncate(pos);
            }
        }
        Ok((text, generated, prompt_tokens))
    }

    /// Deterministically generate up to `max_new_tokens` via greedy argmax decoding.
    /// Uses GPU-resident `GpuQwen3KvCache` (prefill prompt once, then `O(T)` incremental decode
    /// per token) when CUDA is active, with automatic CPU fallback.
    /// Returns `(decoded_completion, generated_token_ids, prompt_token_count)`.
    pub fn generate_greedy(
        &mut self,
        prompt: &str,
        max_new_tokens: usize,
        stop_token_ids: &[u32],
        stop_sequences: &[&str],
    ) -> Result<(String, Vec<u32>, usize), CudaError> {
        if self.gpu_layers.is_none() {
            return self.generate_greedy_no_cache(
                prompt,
                max_new_tokens,
                stop_token_ids,
                stop_sequences,
            );
        }
        let mut results =
            self.generate_greedy_batch(&[prompt], max_new_tokens, stop_token_ids, stop_sequences)?;
        Ok(results.pop().expect("batch=1 result"))
    }

    /// Deterministically generate up to `max_new_tokens` for a batch of pre-tokenized variable-length
    /// prompts using GPU-resident `GpuQwen3KvCache` (batched prefill once + `O(T)` batched KV-cached decode).
    pub fn generate_greedy_ids_batch(
        &mut self,
        prompts: &[Vec<u32>],
        max_new_tokens: usize,
        stop_token_ids: &[u32],
    ) -> Result<Vec<Vec<u32>>, CudaError> {
        if prompts.is_empty() {
            return Ok(Vec::new());
        }
        for p in prompts {
            if p.is_empty() {
                return Err(CudaError::BufferMismatch {
                    expected: 1,
                    actual: 0,
                });
            }
        }
        if !self.has_lm_head() {
            return Err(CudaError::Unavailable(
                "Qwen3 lm_head.weight not loaded; call load_lm_head() first".to_string(),
            ));
        }
        let b = prompts.len();
        if max_new_tokens == 0 {
            return Ok(vec![Vec::new(); b]);
        }
        let max_prompt_len = prompts.iter().map(Vec::len).max().unwrap_or(1);
        let max_seq = max_prompt_len + max_new_tokens;
        let mut cache = self.alloc_kv_cache(b, max_seq)?;

        let (_, ids_opt) = self.prefill_kv_cache_batch_inner(&mut cache, prompts, false)?;
        let mut next_ids = ids_opt.expect("argmax ids");
        let mut generated: Vec<Vec<u32>> = (0..b)
            .map(|_| Vec::with_capacity(max_new_tokens))
            .collect();
        let mut finished = vec![false; b];
        let mut step_tokens = vec![0u32; b];

        for step in 0..max_new_tokens {
            let mut all_done = true;
            for bi in 0..b {
                if finished[bi] {
                    step_tokens[bi] = 0;
                    continue;
                }
                let tok = next_ids[bi];
                if stop_token_ids.contains(&tok) {
                    finished[bi] = true;
                    step_tokens[bi] = 0;
                } else {
                    generated[bi].push(tok);
                    step_tokens[bi] = tok;
                    all_done = false;
                }
            }
            if all_done {
                break;
            }
            if step + 1 < max_new_tokens {
                let (_, step_ids_opt) =
                    self.step_kv_cache_batch_inner(&mut cache, &step_tokens, false)?;
                next_ids = step_ids_opt.expect("argmax ids");
            }
        }

        Ok(generated)
    }

    /// Deterministically generate up to `max_new_tokens` for a batch of text prompts using
    /// GPU-resident `GpuQwen3KvCache` (batched prefill once + `O(T)` batched KV-cached decode).
    /// Returns `(decoded_completion, generated_token_ids, prompt_token_count)` per prompt.
    pub fn generate_greedy_batch(
        &mut self,
        prompts: &[&str],
        max_new_tokens: usize,
        stop_token_ids: &[u32],
        stop_sequences: &[&str],
    ) -> Result<Vec<(String, Vec<u32>, usize)>, CudaError> {
        if prompts.is_empty() {
            return Ok(Vec::new());
        }
        let tokenized: Vec<Vec<u32>> = prompts
            .iter()
            .map(|p| self.tokenizer.encode_with_special(p))
            .collect();
        let prompt_lens: Vec<usize> = tokenized.iter().map(Vec::len).collect();
        for &l in &prompt_lens {
            if l == 0 {
                return Err(CudaError::BufferMismatch {
                    expected: 1,
                    actual: 0,
                });
            }
        }
        if !self.has_lm_head() {
            return Err(CudaError::Unavailable(
                "Qwen3 lm_head.weight not loaded; call load_lm_head() first".to_string(),
            ));
        }
        let b = tokenized.len();
        if max_new_tokens == 0 {
            return Ok(prompt_lens
                .into_iter()
                .map(|pl| (String::new(), Vec::new(), pl))
                .collect());
        }

        let max_prompt_len = prompt_lens.iter().copied().max().unwrap_or(1);
        let max_seq = max_prompt_len + max_new_tokens;
        let mut cache = self.alloc_kv_cache(b, max_seq)?;
        let (_, ids_opt) = self.prefill_kv_cache_batch_inner(&mut cache, &tokenized, false)?;
        let mut next_ids = ids_opt.expect("argmax ids");

        let mut generated: Vec<Vec<u32>> = (0..b)
            .map(|_| Vec::with_capacity(max_new_tokens))
            .collect();
        let mut finished = vec![false; b];
        let mut step_tokens = vec![0u32; b];

        for step in 0..max_new_tokens {
            let mut all_done = true;
            for bi in 0..b {
                if finished[bi] {
                    step_tokens[bi] = 0;
                    continue;
                }
                let tok = next_ids[bi];
                if stop_token_ids.contains(&tok) {
                    finished[bi] = true;
                    step_tokens[bi] = 0;
                } else {
                    generated[bi].push(tok);
                    step_tokens[bi] = tok;
                    if !stop_sequences.is_empty() {
                        let decoded = self.tokenizer.decode(&generated[bi], true);
                        if stop_sequences.iter().any(|s| decoded.contains(s)) {
                            finished[bi] = true;
                            step_tokens[bi] = 0;
                            continue;
                        }
                    }
                    all_done = false;
                }
            }
            if all_done {
                break;
            }
            if step + 1 < max_new_tokens {
                let (_, step_ids_opt) =
                    self.step_kv_cache_batch_inner(&mut cache, &step_tokens, false)?;
                next_ids = step_ids_opt.expect("argmax ids");
            }
        }

        let mut results = Vec::with_capacity(b);
        for (bi, gen_toks) in generated.into_iter().enumerate() {
            let mut text = self.tokenizer.decode(&gen_toks, true);
            for s in stop_sequences {
                if let Some(pos) = text.find(s) {
                    text.truncate(pos);
                }
            }
            results.push((text, gen_toks, prompt_lens[bi]));
        }
        Ok(results)
    }

    /// Generate up to `max_new_tokens` for a batch of prompts with either deterministic greedy
    /// (`temperature <= 0.0`, bit-exact parity with [`Self::generate_greedy_batch`]) or seeded
    /// top-p nucleus sampling (`temperature > 0.0`, per-row SplitMix64 seed).
    ///
    /// Returns explicit [`Qwen3StopReason`] per row. When `stop_after_rust_fence` is true, stops
    /// immediately once an opening ```` ```rust ```` block is closed by ```` \n``` ```` (keeping
    /// the closing fence intact so fenced extractors receive the full block).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_sampled_batch(
        &mut self,
        prompts: &[&str],
        max_new_tokens: usize,
        temperature: f32,
        top_p: f32,
        seeds: &[u64],
        stop_token_ids: &[u32],
        stop_sequences: &[&str],
        stop_after_rust_fence: bool,
    ) -> Result<Vec<Qwen3BatchGenOutput>, CudaError> {
        self.generate_sampled_batch_topk(
            prompts,
            max_new_tokens,
            temperature,
            top_p,
            0,
            seeds,
            stop_token_ids,
            stop_sequences,
            stop_after_rust_fence,
        )
    }

    /// Batched generation with optional `top_k` + `top_p` sampling (`top_k = 0` disables top-k).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_sampled_batch_topk(
        &mut self,
        prompts: &[&str],
        max_new_tokens: usize,
        temperature: f32,
        top_p: f32,
        top_k: usize,
        seeds: &[u64],
        stop_token_ids: &[u32],
        stop_sequences: &[&str],
        stop_after_rust_fence: bool,
    ) -> Result<Vec<Qwen3BatchGenOutput>, CudaError> {
        if prompts.is_empty() {
            return Ok(Vec::new());
        }
        if seeds.len() != prompts.len() {
            return Err(CudaError::BufferMismatch {
                expected: prompts.len(),
                actual: seeds.len(),
            });
        }
        let tokenized: Vec<Vec<u32>> = prompts
            .iter()
            .map(|p| self.tokenizer.encode_with_special(p))
            .collect();
        let prompt_lens: Vec<usize> = tokenized.iter().map(Vec::len).collect();
        for &l in &prompt_lens {
            if l == 0 {
                return Err(CudaError::BufferMismatch {
                    expected: 1,
                    actual: 0,
                });
            }
        }
        if !self.has_lm_head() {
            return Err(CudaError::Unavailable(
                "Qwen3 lm_head.weight not loaded; call load_lm_head() first".to_string(),
            ));
        }
        let b = tokenized.len();
        if max_new_tokens == 0 {
            return Ok(prompt_lens
                .into_iter()
                .map(|pl| Qwen3BatchGenOutput {
                    text: String::new(),
                    token_ids: Vec::new(),
                    prompt_tokens: pl,
                    stop_reason: Qwen3StopReason::LengthLimit,
                })
                .collect());
        }

        let stochastic = temperature > 0.0 && temperature.is_finite();
        let mut rng_states: Vec<u64> = seeds.to_vec();
        let max_prompt_len = prompt_lens.iter().copied().max().unwrap_or(1);
        let max_seq = max_prompt_len + max_new_tokens;
        let mut cache = self.alloc_kv_cache(b, max_seq)?;

        let mut next_ids: Vec<u32> = if stochastic {
            let (logits_opt, _) = self.prefill_kv_cache_batch_inner(&mut cache, &tokenized, true)?;
            let logits_batch = logits_opt.expect("prefill logits");
            let mut out = vec![0u32; b];
            let n_threads = b.min(8).max(1);
            let chunk_sz = (b + n_threads - 1) / n_threads;
            std::thread::scope(|s| {
                let mut out_rest = out.as_mut_slice();
                let mut rng_rest = rng_states.as_mut_slice();
                let mut offset = 0usize;
                while offset < b {
                    let take = chunk_sz.min(b - offset);
                    let (o_c, o_rem) = out_rest.split_at_mut(take);
                    let (r_c, r_rem) = rng_rest.split_at_mut(take);
                    let l_slice = &logits_batch[offset..offset + take];
                    s.spawn(move || {
                        for i in 0..take {
                            o_c[i] = sample_top_k_top_p_splitmix64(
                                &l_slice[i],
                                temperature,
                                top_p,
                                top_k,
                                &mut r_c[i],
                            );
                        }
                    });
                    out_rest = o_rem;
                    rng_rest = r_rem;
                    offset += take;
                }
            });
            out
        } else {
            let (_, ids_opt) = self.prefill_kv_cache_batch_inner(&mut cache, &tokenized, false)?;
            ids_opt.expect("argmax ids")
        };

        let mut generated: Vec<Vec<u32>> = (0..b)
            .map(|_| Vec::with_capacity(max_new_tokens))
            .collect();
        let mut finished = vec![false; b];
        let mut reasons = vec![Qwen3StopReason::LengthLimit; b];
        let mut step_tokens = vec![0u32; b];

        for step in 0..max_new_tokens {
            let mut all_done = true;
            for bi in 0..b {
                if finished[bi] {
                    step_tokens[bi] = 0;
                    continue;
                }
                let tok = next_ids[bi];
                if stop_token_ids.contains(&tok) {
                    finished[bi] = true;
                    reasons[bi] = Qwen3StopReason::EosToken;
                    step_tokens[bi] = 0;
                } else {
                    generated[bi].push(tok);
                    step_tokens[bi] = tok;
                    let check_fence = if stop_after_rust_fence && generated[bi].len() >= 12 {
                        let piece = self.tokenizer.decode(&[tok], true);
                        piece.contains('`') || piece.contains('\n')
                    } else {
                        false
                    };
                    if !stop_sequences.is_empty() || check_fence {
                        let decoded = self.tokenizer.decode(&generated[bi], true);
                        let hit_seq = !stop_sequences.is_empty()
                            && stop_sequences.iter().any(|s| decoded.contains(s));
                        let hit_fence = check_fence && has_complete_rust_fence(&decoded);
                        if hit_seq || hit_fence {
                            finished[bi] = true;
                            reasons[bi] = Qwen3StopReason::StopSequence;
                            step_tokens[bi] = 0;
                            continue;
                        }
                    }
                    all_done = false;
                }
            }
            if all_done {
                break;
            }
            if step + 1 < max_new_tokens {
                next_ids = if stochastic {
                    let (logits_opt, _) =
                        self.step_kv_cache_batch_inner(&mut cache, &step_tokens, true)?;
                    let logits_batch = logits_opt.expect("step logits");
                    let mut out = vec![0u32; b];
                    let n_threads = b.min(8).max(1);
                    let chunk_sz = (b + n_threads - 1) / n_threads;
                    std::thread::scope(|s| {
                        let mut out_rest = out.as_mut_slice();
                        let mut rng_rest = rng_states.as_mut_slice();
                        let mut offset = 0usize;
                        while offset < b {
                            let take = chunk_sz.min(b - offset);
                            let (o_c, o_rem) = out_rest.split_at_mut(take);
                            let (r_c, r_rem) = rng_rest.split_at_mut(take);
                            let l_slice = &logits_batch[offset..offset + take];
                            let f_slice = &finished[offset..offset + take];
                            s.spawn(move || {
                                for i in 0..take {
                                    if !f_slice[i] {
                                        o_c[i] = sample_top_k_top_p_splitmix64(
                                            &l_slice[i],
                                            temperature,
                                            top_p,
                                            top_k,
                                            &mut r_c[i],
                                        );
                                    }
                                }
                            });
                            out_rest = o_rem;
                            rng_rest = r_rem;
                            offset += take;
                        }
                    });
                    out
                } else {
                    let (_, ids_opt) =
                        self.step_kv_cache_batch_inner(&mut cache, &step_tokens, false)?;
                    ids_opt.expect("argmax ids")
                };
            }
        }

        let mut results = Vec::with_capacity(b);
        for (bi, gen_toks) in generated.into_iter().enumerate() {
            let mut text = self.tokenizer.decode(&gen_toks, true);
            for s in stop_sequences {
                if let Some(pos) = text.find(s) {
                    text.truncate(pos);
                }
            }
            results.push(Qwen3BatchGenOutput {
                text,
                token_ids: gen_toks,
                prompt_tokens: prompt_lens[bi],
                stop_reason: reasons[bi],
            });
        }
        Ok(results)
    }

    /// Prefill a batch of prompts and return the final-position FP32 logits `[B][vocab_size]`,
    /// used for exact parent vs. reloaded-child logit parity verification.
    pub fn prefill_last_logits_batch(&mut self, prompts: &[&str]) -> Result<Vec<Vec<f32>>, CudaError> {
        if prompts.is_empty() {
            return Ok(Vec::new());
        }
        let tokenized: Vec<Vec<u32>> = prompts
            .iter()
            .map(|p| self.tokenizer.encode_with_special(p))
            .collect();
        let max_prompt_len = tokenized.iter().map(Vec::len).max().unwrap_or(1).max(1);
        let mut cache = self.alloc_kv_cache(tokenized.len(), max_prompt_len)?;
        let (logits_opt, _) = self.prefill_kv_cache_batch_inner(&mut cache, &tokenized, true)?;
        Ok(logits_opt.expect("prefill logits"))
    }

    fn prefill_kv_cache_batch_inner(
        &mut self,
        cache: &mut GpuQwen3KvCache,
        prompts: &[Vec<u32>],
        return_logits: bool,
    ) -> Result<BatchLogitsOrArgmax, CudaError> {
        self.validate_kv_cache(cache)?;
        let b = prompts.len();
        if b == 0 || b != cache.batch {
            return Err(CudaError::BufferMismatch {
                expected: cache.batch,
                actual: b,
            });
        }
        if !self.has_lm_head() {
            return Err(CudaError::Unavailable(
                "Qwen3 lm_head.weight not loaded; call load_lm_head() first".to_string(),
            ));
        }
        let v = self.config.vocab_size;
        let d = self.config.d_model;
        for p in prompts {
            if p.is_empty() {
                return Err(CudaError::BufferMismatch {
                    expected: 1,
                    actual: 0,
                });
            }
            if p.len() > cache.max_seq {
                return Err(CudaError::BufferMismatch {
                    expected: cache.max_seq,
                    actual: p.len(),
                });
            }
            for &id in p {
                if id as usize >= v {
                    return Err(CudaError::Unavailable(format!(
                        "Qwen3 token ID {id} >= vocab_size {v}"
                    )));
                }
            }
        }

        if self.gpu_layers.is_some() {
            if !cache.is_gpu() {
                return Err(CudaError::Unavailable(
                    "expected GPU-resident GpuQwen3KvCache for CUDA model".to_string(),
                ));
            }
            cache.clear();
            let max_batch_tokens = 2048usize;
            let mut all_logits = if return_logits {
                Some(Vec::with_capacity(b))
            } else {
                None
            };
            let mut all_ids = if return_logits {
                None
            } else {
                Some(Vec::with_capacity(b))
            };

            let mut cursor = 0usize;
            while cursor < b {
                let mut end = cursor;
                let mut max_len = 0usize;
                while end < b {
                    let l = prompts[end].len();
                    let next_max = max_len.max(l);
                    let next_b = (end - cursor) + 1;
                    if end > cursor && next_b * next_max > max_batch_tokens {
                        break;
                    }
                    max_len = next_max;
                    end += 1;
                }
                let sub_b = end - cursor;
                let t_max = max_len;
                let mut lengths = Vec::with_capacity(sub_b);
                let mut padded_ids = vec![u32::MAX; sub_b * t_max];
                for sb in 0..sub_b {
                    let ids = &prompts[cursor + sb];
                    lengths.push(ids.len());
                    for (step, &id) in ids.iter().enumerate() {
                        padded_ids[sb * t_max + step] = id;
                    }
                    cache.cache_lens[cursor + sb] = ids.len();
                }

                let _ = self.forward_gpu_batch_inner(
                    &padded_ids,
                    sub_b,
                    t_max,
                    &lengths,
                    Some((cache, cursor)),
                    false,
                )?;

                let ctx = self.engine.cuda_context().cloned().expect("cuda context");
                let cublas = self.engine.cublas().cloned().expect("cublas");
                if self
                    .d_logits
                    .as_ref()
                    .is_none_or(|buf| buf.len() < sub_b * v)
                {
                    self.d_logits = Some(CudaBuf::alloc(&ctx, sub_b * v)?);
                }
                if !return_logits
                    && self
                        .d_argmax_ids
                        .as_ref()
                        .is_none_or(|buf| buf.len() < sub_b)
                {
                    self.d_argmax_ids = Some(CudaBuf::alloc_u32(&ctx, sub_b.max(16))?);
                }
                let scratch = self.scratch.as_mut().expect("scratch");
                let lm_head = self.gpu_lm_head_bf16.as_ref().expect("gpu_lm_head_bf16");
                let d_logits = self.d_logits.as_mut().expect("d_logits");
                gpu_linear_bf16(
                    &ctx,
                    &cublas,
                    sub_b,
                    v,
                    d,
                    &scratch.d_last_rows,
                    &mut scratch.d_a_bf16,
                    lm_head,
                    &mut scratch.d_w_f32,
                    d_logits,
                )?;

                if let Some(rows) = all_logits.as_mut() {
                    let mut flat = vec![0.0_f32; sub_b * v];
                    d_logits.copy_to_host_prefix(&mut flat)?;
                    for sb in 0..sub_b {
                        rows.push(flat[sb * v..(sb + 1) * v].to_vec());
                    }
                } else if let Some(out_ids) = all_ids.as_mut() {
                    let d_argmax = self.d_argmax_ids.as_mut().expect("d_argmax_ids");
                    launch_argmax_rows_f32(&ctx, d_logits, d_argmax, sub_b, v)?;
                    let mut sub_ids = vec![0u32; sub_b];
                    d_argmax.copy_to_host_u32_prefix(&mut sub_ids)?;
                    out_ids.extend_from_slice(&sub_ids);
                }
                cursor = end;
            }
            Ok((all_logits, all_ids))
        } else {
            cache.clear();
            let mut all_logits = if return_logits {
                Some(Vec::with_capacity(b))
            } else {
                None
            };
            let mut all_ids = if return_logits {
                None
            } else {
                Some(Vec::with_capacity(b))
            };
            let hists = cache
                .cpu_histories
                .as_mut()
                .ok_or_else(|| CudaError::Unavailable("CPU KV histories missing".to_string()))?;
            for (bi, p) in prompts.iter().enumerate() {
                hists[bi] = p.clone();
                cache.cache_lens[bi] = p.len();
                let logits = self.forward_last_logits(p)?;
                if let Some(rows) = all_logits.as_mut() {
                    rows.push(logits);
                } else if let Some(ids) = all_ids.as_mut() {
                    ids.push(argmax_slice_f32(&logits));
                }
            }
            Ok((all_logits, all_ids))
        }
    }

    fn step_kv_cache_batch_inner(
        &mut self,
        cache: &mut GpuQwen3KvCache,
        tokens: &[u32],
        return_logits: bool,
    ) -> Result<BatchLogitsOrArgmax, CudaError> {
        self.validate_kv_cache(cache)?;
        let b = tokens.len();
        if b == 0 || b != cache.batch {
            return Err(CudaError::BufferMismatch {
                expected: cache.batch,
                actual: b,
            });
        }
        if !self.has_lm_head() {
            return Err(CudaError::Unavailable(
                "Qwen3 lm_head.weight not loaded; call load_lm_head() first".to_string(),
            ));
        }
        let v = self.config.vocab_size;
        for (bi, &tok) in tokens.iter().enumerate() {
            if tok as usize >= v {
                return Err(CudaError::Unavailable(format!(
                    "Qwen3 token ID {tok} >= vocab_size {v}"
                )));
            }
            if cache.cache_lens[bi] >= cache.max_seq {
                return Err(CudaError::BufferMismatch {
                    expected: cache.max_seq,
                    actual: cache.cache_lens[bi] + 1,
                });
            }
        }

        if self.is_cuda() {
            if !cache.is_gpu() {
                return Err(CudaError::Unavailable(
                    "expected GPU-resident GpuQwen3KvCache for CUDA model".to_string(),
                ));
            }
            let ctx = self.engine.cuda_context().cloned().expect("cuda context");
            let cublas = self.engine.cublas().cloned().expect("cublas");
            let cur_cap = self.scratch.as_ref().map_or(0, |s| s.cap_t);
            let cur_b = self.scratch.as_ref().map_or(0, |s| s.cap_b);
            if cur_cap < b || cur_b < b {
                self.scratch = Some(GpuQwen3EncScratch::new(
                    &ctx,
                    &self.config,
                    cur_cap.max(b),
                    cur_b.max(b),
                )?);
            }
            if self.d_logits.as_ref().is_none_or(|buf| buf.len() < b * v) {
                self.d_logits = Some(CudaBuf::alloc(&ctx, b * v)?);
            }
            if !return_logits
                && self
                    .d_argmax_ids
                    .as_ref()
                    .is_none_or(|buf| buf.len() < b)
            {
                self.d_argmax_ids = Some(CudaBuf::alloc_u32(&ctx, b.max(16))?);
            }

            let gpu_embed = self.gpu_embed_bf16.as_ref().expect("gpu_embed_bf16");
            let layers = self.gpu_layers.as_ref().expect("gpu_layers");
            let fn_w = self.gpu_final_norm.as_ref().expect("gpu_final_norm");
            let lm_head = self.gpu_lm_head_bf16.as_ref().expect("gpu_lm_head_bf16");
            let scratch = self.scratch.as_mut().expect("scratch");
            let d_logits = self.d_logits.as_mut().expect("d_logits");

            let d = self.config.d_model;
            let nh = self.config.num_heads;
            let nkv = self.config.num_kv_heads;
            let hd = self.config.head_dim;
            let q_dim = nh * hd;
            let kv_dim = nkv * hd;
            let inter = self.config.intermediate_dim;
            let eps = self.config.eps;
            let theta = self.config.rope_theta;
            let scale = 1.0_f32 / (hd as f32).sqrt();
            let max_seq = cache.max_seq;
            let block = 256u32;

            let positions_i32: Vec<i32> = cache.cache_lens.iter().map(|&l| l as i32).collect();
            scratch.d_positions.copy_from_host_i32_prefix(&positions_i32)?;
            scratch.d_token_ids.copy_from_host_u32_prefix(tokens)?;

            {
                let total_bd = b * d;
                let mut emb_p = gpu_embed.as_dptr();
                let mut ids_p = scratch.d_token_ids.as_dptr();
                let mut out_p = scratch.d_h.as_dptr();
                let mut b_i = b as i32;
                let mut d_i = d as i32;
                let mut args: [*mut c_void; 5] = [
                    &mut emb_p as *mut _ as *mut c_void,
                    &mut ids_p as *mut _ as *mut c_void,
                    &mut out_p as *mut _ as *mut c_void,
                    &mut b_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                ];
                unsafe {
                    ctx.launch_kernel_async(
                        "embed_lookup_bf16_to_f32",
                        (total_bd as u32).div_ceil(block).max(1).into_grid(),
                        (block, 1, 1),
                        0,
                        &mut args,
                    )?;
                }
            }

            let launch_rmsnorm = |inp: &CudaBuf<f32>,
                                  w: &CudaBuf<f32>,
                                  out: &mut CudaBuf<f32>,
                                  rows: usize,
                                  dim: usize|
             -> Result<(), CudaError> {
                let mut x_p = inp.as_dptr();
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
                    ctx.launch_kernel_async(
                        "qwen3_rmsnorm_f32",
                        (rows as u32).max(1).into_grid(),
                        (block, 1, 1),
                        0,
                        &mut args,
                    )
                }
            };

            for (l, layer) in layers.iter().enumerate() {
                // 1. input_layernorm
                launch_rmsnorm(&scratch.d_h, &layer.input_layernorm, &mut scratch.d_norm, b, d)?;

                // 2. Fused QKV projection + split into d_q, d_k, d_v (M = B)
                gpu_linear_bf16(
                    &ctx,
                    &cublas,
                    b,
                    q_dim + 2 * kv_dim,
                    d,
                    &scratch.d_norm,
                    &mut scratch.d_a_bf16,
                    &layer.qkv_proj,
                    &mut scratch.d_w_f32,
                    &mut scratch.d_qkv,
                )?;
                {
                    let total_qkv = b * (q_dim + 2 * kv_dim);
                    let mut qkv_p = scratch.d_qkv.as_dptr();
                    let mut q_p = scratch.d_q.as_dptr();
                    let mut k_p = scratch.d_k.as_dptr();
                    let mut v_p = scratch.d_v.as_dptr();
                    let mut b_i = b as i32;
                    let mut qd_i = q_dim as i32;
                    let mut kvd_i = kv_dim as i32;
                    let mut args: [*mut c_void; 7] = [
                        &mut qkv_p as *mut _ as *mut c_void,
                        &mut q_p as *mut _ as *mut c_void,
                        &mut k_p as *mut _ as *mut c_void,
                        &mut v_p as *mut _ as *mut c_void,
                        &mut b_i as *mut _ as *mut c_void,
                        &mut qd_i as *mut _ as *mut c_void,
                        &mut kvd_i as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        ctx.launch_kernel_async(
                            "qwen3_split_qkv_f32",
                            (total_qkv as u32).div_ceil(block).max(1).into_grid(),
                            (block, 1, 1),
                            0,
                            &mut args,
                        )?;
                    }
                }

                // 3. Per-head Q/K RMSNorm
                launch_rmsnorm(&scratch.d_q, &layer.q_norm, &mut scratch.d_q_rot, b * nh, hd)?;
                std::mem::swap(&mut scratch.d_q, &mut scratch.d_q_rot);
                launch_rmsnorm(&scratch.d_k, &layer.k_norm, &mut scratch.d_k_rot, b * nkv, hd)?;
                std::mem::swap(&mut scratch.d_k, &mut scratch.d_k_rot);

                // 4. Append RoPE(K) and V to GPU-resident KV cache at exact per-sequence pos
                let mut kc_p = cache.k_layer_dptr(l);
                let mut vc_p = cache.v_layer_dptr(l);
                {
                    let total_pairs = (b * nkv * (hd / 2)) as u32;
                    let mut k_p = scratch.d_k.as_dptr();
                    let mut v_p = scratch.d_v.as_dptr();
                    let mut pos_p = scratch.d_positions.as_dptr();
                    let mut b_i = b as i32;
                    let mut nkv_i = nkv as i32;
                    let mut ms_i = max_seq as i32;
                    let mut hd_i = hd as i32;
                    let mut th_f = theta;
                    let mut args: [*mut c_void; 10] = [
                        &mut k_p as *mut _ as *mut c_void,
                        &mut v_p as *mut _ as *mut c_void,
                        &mut pos_p as *mut _ as *mut c_void,
                        &mut kc_p as *mut _ as *mut c_void,
                        &mut vc_p as *mut _ as *mut c_void,
                        &mut b_i as *mut _ as *mut c_void,
                        &mut nkv_i as *mut _ as *mut c_void,
                        &mut ms_i as *mut _ as *mut c_void,
                        &mut hd_i as *mut _ as *mut c_void,
                        &mut th_f as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        ctx.launch_kernel_async(
                            "qwen3_kv_cache_append_rope_f32",
                            total_pairs.div_ceil(block).max(1).into_grid(),
                            (block, 1, 1),
                            0,
                            &mut args,
                        )?;
                    }
                }

                // 5. Incremental KV-cached GQA decode attention with fused RoPE(Q): grid = (B, n_heads)
                {
                    let mut q_p = scratch.d_q.as_dptr();
                    let mut pos_p = scratch.d_positions.as_dptr();
                    let mut o_p = scratch.d_attn.as_dptr();
                    let mut b_i = b as i32;
                    let mut nh_i = nh as i32;
                    let mut nkv_i = nkv as i32;
                    let mut ms_i = max_seq as i32;
                    let mut hd_i = hd as i32;
                    let mut sc_f = scale;
                    let mut th_f = theta;
                    let mut args: [*mut c_void; 12] = [
                        &mut q_p as *mut _ as *mut c_void,
                        &mut kc_p as *mut _ as *mut c_void,
                        &mut vc_p as *mut _ as *mut c_void,
                        &mut pos_p as *mut _ as *mut c_void,
                        &mut o_p as *mut _ as *mut c_void,
                        &mut b_i as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void,
                        &mut nkv_i as *mut _ as *mut c_void,
                        &mut ms_i as *mut _ as *mut c_void,
                        &mut hd_i as *mut _ as *mut c_void,
                        &mut sc_f as *mut _ as *mut c_void,
                        &mut th_f as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        ctx.launch_kernel_async(
                            "qwen3_attn_kv_decode_f32",
                            (b as u32, nh as u32, 1),
                            (128, 1, 1),
                            0,
                            &mut args,
                        )?;
                    }
                }

                // 6. o_proj + residual add
                gpu_linear_bf16(
                    &ctx,
                    &cublas,
                    b,
                    d,
                    q_dim,
                    &scratch.d_attn,
                    &mut scratch.d_a_bf16,
                    &layer.o_proj,
                    &mut scratch.d_w_f32,
                    &mut scratch.d_proj,
                )?;
                launch_vector_add(&ctx, &mut scratch.d_h, &scratch.d_proj, b * d)?;

                // 7. post_attention_layernorm + fused gate_up + packed SwiGLU + down + residual add
                launch_rmsnorm(
                    &scratch.d_h,
                    &layer.post_attention_layernorm,
                    &mut scratch.d_norm,
                    b,
                    d,
                )?;
                gpu_linear_bf16(
                    &ctx,
                    &cublas,
                    b,
                    2 * inter,
                    d,
                    &scratch.d_norm,
                    &mut scratch.d_a_bf16,
                    &layer.gate_up_proj,
                    &mut scratch.d_w_f32,
                    &mut scratch.d_gate_up,
                )?;
                {
                    let total_sw = b * inter;
                    let mut gu_p = scratch.d_gate_up.as_dptr();
                    let mut o_p = scratch.d_swiglu.as_dptr();
                    let mut b_i = b as i32;
                    let mut in_i = inter as i32;
                    let mut args: [*mut c_void; 4] = [
                        &mut gu_p as *mut _ as *mut c_void,
                        &mut o_p as *mut _ as *mut c_void,
                        &mut b_i as *mut _ as *mut c_void,
                        &mut in_i as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        ctx.launch_kernel_async(
                            "qwen3_swiglu_packed_f32",
                            (total_sw as u32).div_ceil(block).max(1).into_grid(),
                            (block, 1, 1),
                            0,
                            &mut args,
                        )?;
                    }
                }
                gpu_linear_bf16(
                    &ctx,
                    &cublas,
                    b,
                    d,
                    inter,
                    &scratch.d_swiglu,
                    &mut scratch.d_a_bf16,
                    &layer.down_proj,
                    &mut scratch.d_w_f32,
                    &mut scratch.d_proj,
                )?;
                launch_vector_add(&ctx, &mut scratch.d_h, &scratch.d_proj, b * d)?;
            }

            // Final RMSNorm + batched lm_head (M = B)
            launch_rmsnorm(&scratch.d_h, fn_w, &mut scratch.d_norm, b, d)?;
            for len in &mut cache.cache_lens {
                *len += 1;
            }
            gpu_linear_bf16(
                &ctx,
                &cublas,
                b,
                v,
                d,
                &scratch.d_norm,
                &mut scratch.d_a_bf16,
                lm_head,
                &mut scratch.d_w_f32,
                d_logits,
            )?;

            if return_logits {
                let mut flat = vec![0.0_f32; b * v];
                d_logits.copy_to_host_prefix(&mut flat)?;
                let mut rows = Vec::with_capacity(b);
                for bi in 0..b {
                    rows.push(flat[bi * v..(bi + 1) * v].to_vec());
                }
                Ok((Some(rows), None))
            } else {
                let d_argmax = self.d_argmax_ids.as_mut().expect("d_argmax_ids");
                launch_argmax_rows_f32(&ctx, d_logits, d_argmax, b, v)?;
                let mut out_ids = vec![0u32; b];
                d_argmax.copy_to_host_u32_prefix(&mut out_ids)?;
                Ok((None, Some(out_ids)))
            }
        } else {
            let mut all_logits = if return_logits {
                Some(Vec::with_capacity(b))
            } else {
                None
            };
            let mut all_ids = if return_logits {
                None
            } else {
                Some(Vec::with_capacity(b))
            };
            let hists = cache
                .cpu_histories
                .as_mut()
                .ok_or_else(|| CudaError::Unavailable("CPU KV histories missing".to_string()))?;
            for (bi, &tok) in tokens.iter().enumerate() {
                hists[bi].push(tok);
                cache.cache_lens[bi] = hists[bi].len();
                let logits = self.forward_last_logits(&hists[bi])?;
                if let Some(rows) = all_logits.as_mut() {
                    rows.push(logits);
                } else if let Some(ids) = all_ids.as_mut() {
                    ids.push(argmax_slice_f32(&logits));
                }
            }
            Ok((all_logits, all_ids))
        }
    }

    /// Encode text into a unit-norm `d_model` (`4096`-d) embedding (`last-token/final-norm/l2`).
    pub fn encode_text(&mut self, text: &str, max_tokens: usize) -> Result<Vec<f32>, CudaError> {
        let ids = self.tokenizer.encode_keep_head(text, max_tokens);
        self.encode_token_ids(&ids)
    }

    /// Encode a batch of texts into unit-norm `d_model` (`4096`-d) embeddings (`last-token/final-norm/l2`).
    ///
    /// Sorts texts by token length internally to minimize padding and processes them in GPU
    /// micro-batches (`batch_size`), while restoring the exact input ordering. Because causal
    /// attention at each sequence's final real token `len - 1` never attends past `len - 1`,
    /// right-padding is mathematically identical to `batch = 1` while amortizing BF16 weight
    /// bandwidth across the batch.
    pub fn encode_texts_batch(
        &mut self,
        texts: &[String],
        max_tokens: usize,
        batch_size: usize,
    ) -> Result<Vec<Vec<f32>>, CudaError> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let tokenized: Vec<Vec<u32>> = texts
            .iter()
            .map(|t| self.tokenizer.encode_keep_head(t, max_tokens))
            .collect();
        if self.gpu_layers.is_none() || batch_size <= 1 {
            return tokenized
                .iter()
                .map(|ids| self.encode_token_ids(ids))
                .collect();
        }

        let mut order: Vec<usize> = (0..tokenized.len()).collect();
        order.sort_by_key(|&i| tokenized[i].len());

        let max_batch_tokens = 2048usize;
        let mut results: Vec<Option<Vec<f32>>> = vec![None; texts.len()];
        let mut cursor = 0usize;

        while cursor < order.len() {
            let mut end = cursor;
            let mut max_len = 0usize;
            while end < order.len() && (end - cursor) < batch_size {
                let l = tokenized[order[end]].len();
                if l == 0 {
                    return Err(CudaError::BufferMismatch {
                        expected: 1,
                        actual: 0,
                    });
                }
                let next_max = max_len.max(l);
                let next_b = (end - cursor) + 1;
                if end > cursor && next_b * next_max > max_batch_tokens {
                    break;
                }
                max_len = next_max;
                end += 1;
            }
            let chunk = &order[cursor..end];
            let b = chunk.len();
            let t_max = max_len;
            let mut lengths = Vec::with_capacity(b);
            let mut padded_ids = vec![u32::MAX; b * t_max];

            for (bi, &orig_idx) in chunk.iter().enumerate() {
                let ids = &tokenized[orig_idx];
                lengths.push(ids.len());
                for (step, &id) in ids.iter().enumerate() {
                    if id as usize >= self.config.vocab_size {
                        return Err(CudaError::Unavailable(format!(
                            "Qwen3 token ID {id} >= vocab_size {}",
                            self.config.vocab_size
                        )));
                    }
                    padded_ids[bi * t_max + step] = id;
                }
            }

            let last_hiddens = self.forward_gpu_batch(&padded_ids, b, t_max, &lengths)?;
            for (&orig_idx, last_h) in chunk.iter().zip(last_hiddens) {
                let norm_sq: f64 = last_h.iter().map(|&x| (x as f64) * (x as f64)).sum();
                let inv = (1.0_f64 / norm_sq.sqrt().max(1e-12)) as f32;
                let unit: Vec<f32> = last_h.into_iter().map(|x| x * inv).collect();
                results[orig_idx] = Some(unit);
            }
            cursor = end;
        }

        Ok(results
            .into_iter()
            .map(|opt| opt.expect("all batch items populated"))
            .collect())
    }

    /// Encode token IDs into a unit-norm `d_model` (`4096`-d) embedding (`last-token/final-norm/l2`).
    pub fn encode_token_ids(&mut self, ids: &[u32]) -> Result<Vec<f32>, CudaError> {
        if ids.is_empty() {
            return Err(CudaError::BufferMismatch {
                expected: 1,
                actual: 0,
            });
        }
        let t = ids.len();
        for &id in ids {
            if id as usize >= self.config.vocab_size {
                return Err(CudaError::Unavailable(format!(
                    "Qwen3 token ID {id} >= vocab_size {}",
                    self.config.vocab_size
                )));
            }
        }

        let last_hidden = if self.gpu_layers.is_some() {
            self.forward_gpu_batch(ids, 1, t, &[t])?
                .into_iter()
                .next()
                .expect("batch=1 output")
        } else {
            let d = self.config.d_model;
            let mut h_init = vec![0.0_f32; t * d];
            for (step, &id) in ids.iter().enumerate() {
                let src = &self.embed_tokens_bf16[id as usize * d..(id as usize + 1) * d];
                let dst = &mut h_init[step * d..(step + 1) * d];
                for j in 0..d {
                    dst[j] = bf16_to_f32_scalar(src[j]);
                }
            }
            self.forward_cpu(&h_init, t)?
        };

        // L2-normalize (`last-token/final-norm/l2`)
        let norm_sq: f64 = last_hidden.iter().map(|&x| (x as f64) * (x as f64)).sum();
        let inv = (1.0_f64 / norm_sq.sqrt().max(1e-12)) as f32;
        Ok(last_hidden.into_iter().map(|x| x * inv).collect())
    }

    fn forward_gpu_batch(
        &mut self,
        padded_ids: &[u32],
        batch: usize,
        seq_len: usize,
        lengths: &[usize],
    ) -> Result<Vec<Vec<f32>>, CudaError> {
        self.forward_gpu_batch_inner(padded_ids, batch, seq_len, lengths, None, true)
    }

    fn forward_gpu_batch_inner(
        &mut self,
        padded_ids: &[u32],
        batch: usize,
        seq_len: usize,
        lengths: &[usize],
        kv_cache: Option<(&mut GpuQwen3KvCache, usize)>,
        return_host_rows: bool,
    ) -> Result<Vec<Vec<f32>>, CudaError> {
        let total_t = batch * seq_len;
        let ctx = self.engine.cuda_context().cloned().expect("cuda context");
        let cublas = self.engine.cublas().cloned().expect("cublas");
        let cur_cap = self.scratch.as_ref().map_or(0, |s| s.cap_t);
        let cur_b = self.scratch.as_ref().map_or(0, |s| s.cap_b);
        if cur_cap < total_t || cur_b < batch {
            self.scratch = Some(GpuQwen3EncScratch::new(
                &ctx,
                &self.config,
                cur_cap.max(total_t),
                cur_b.max(batch),
            )?);
        }
        let gpu_embed = self.gpu_embed_bf16.as_ref().unwrap();
        let layers = self.gpu_layers.as_ref().unwrap();
        let scratch = self.scratch.as_mut().unwrap();

        let d = self.config.d_model;
        let nh = self.config.num_heads;
        let nkv = self.config.num_kv_heads;
        let hd = self.config.head_dim;
        let q_dim = nh * hd;
        let kv_dim = nkv * hd;
        let inter = self.config.intermediate_dim;
        let eps = self.config.eps;
        let theta = self.config.rope_theta;
        let scale = 1.0_f32 / (hd as f32).sqrt();
        let block = 256u32;

        let mut positions = Vec::with_capacity(total_t);
        for _ in 0..batch {
            for pos in 0..seq_len {
                positions.push(pos as i32);
            }
        }
        let lengths_i32: Vec<i32> = lengths.iter().map(|&l| l as i32).collect();
        scratch.d_positions.copy_from_host_i32_prefix(&positions)?;
        scratch.d_lengths.copy_from_host_i32_prefix(&lengths_i32)?;
        scratch.d_token_ids.copy_from_host_u32_prefix(padded_ids)?;

        {
            let total_td = total_t * d;
            let mut emb_p = gpu_embed.as_dptr();
            let mut ids_p = scratch.d_token_ids.as_dptr();
            let mut out_p = scratch.d_h.as_dptr();
            let mut t_i = total_t as i32;
            let mut d_i = d as i32;
            let mut args: [*mut c_void; 5] = [
                &mut emb_p as *mut _ as *mut c_void,
                &mut ids_p as *mut _ as *mut c_void,
                &mut out_p as *mut _ as *mut c_void,
                &mut t_i as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
            ];
            unsafe {
                ctx.launch_kernel_async(
                    "embed_lookup_bf16_to_f32",
                    (total_td as u32).div_ceil(block).max(1).into_grid(),
                    (block, 1, 1),
                    0,
                    &mut args,
                )?;
            }
        }

        let launch_rmsnorm = |inp: &CudaBuf<f32>,
                              w: &CudaBuf<f32>,
                              out: &mut CudaBuf<f32>,
                              rows: usize,
                              dim: usize|
         -> Result<(), CudaError> {
            let mut x_p = inp.as_dptr();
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
                ctx.launch_kernel_async(
                    "qwen3_rmsnorm_f32",
                    (rows as u32).max(1).into_grid(),
                    (block, 1, 1),
                    0,
                    &mut args,
                )
            }
        };

        for (l, layer) in layers.iter().enumerate() {
            // 1. input_layernorm
            launch_rmsnorm(
                &scratch.d_h,
                &layer.input_layernorm,
                &mut scratch.d_norm,
                total_t,
                d,
            )?;

            // 2. Fused QKV projection + split into d_q, d_k, d_v
            gpu_linear_bf16(
                &ctx,
                &cublas,
                total_t,
                q_dim + 2 * kv_dim,
                d,
                &scratch.d_norm,
                &mut scratch.d_a_bf16,
                &layer.qkv_proj,
                &mut scratch.d_w_f32,
                &mut scratch.d_qkv,
            )?;
            {
                let total_qkv = total_t * (q_dim + 2 * kv_dim);
                let mut qkv_p = scratch.d_qkv.as_dptr();
                let mut q_p = scratch.d_q.as_dptr();
                let mut k_p = scratch.d_k.as_dptr();
                let mut v_p = scratch.d_v.as_dptr();
                let mut t_i = total_t as i32;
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
                    ctx.launch_kernel_async(
                        "qwen3_split_qkv_f32",
                        (total_qkv as u32).div_ceil(block).max(1).into_grid(),
                        (block, 1, 1),
                        0,
                        &mut args,
                    )?;
                }
            }

            // 3. Per-head Q/K RMSNorm
            launch_rmsnorm(
                &scratch.d_q,
                &layer.q_norm,
                &mut scratch.d_q_rot,
                total_t * nh,
                hd,
            )?;
            std::mem::swap(&mut scratch.d_q, &mut scratch.d_q_rot);
            launch_rmsnorm(
                &scratch.d_k,
                &layer.k_norm,
                &mut scratch.d_k_rot,
                total_t * nkv,
                hd,
            )?;
            std::mem::swap(&mut scratch.d_k, &mut scratch.d_k_rot);

            // 4. NeoX half-split RoPE on Q and K
            {
                let pairs_q = (total_t * nh * (hd / 2)) as u32;
                let mut x_p = scratch.d_q.as_dptr();
                let mut o_p = scratch.d_q_rot.as_dptr();
                let mut pos_p = scratch.d_positions.as_dptr();
                let mut t_i = total_t as i32;
                let mut nh_i = nh as i32;
                let mut hd_i = hd as i32;
                let mut th_f = theta;
                let mut args: [*mut c_void; 7] = [
                    &mut x_p as *mut _ as *mut c_void,
                    &mut o_p as *mut _ as *mut c_void,
                    &mut pos_p as *mut _ as *mut c_void,
                    &mut t_i as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut hd_i as *mut _ as *mut c_void,
                    &mut th_f as *mut _ as *mut c_void,
                ];
                unsafe {
                    ctx.launch_kernel_async(
                        "qwen3_rope_neox_f32",
                        pairs_q.div_ceil(block).max(1).into_grid(),
                        (block, 1, 1),
                        0,
                        &mut args,
                    )?;
                }
            }
            {
                let pairs_k = (total_t * nkv * (hd / 2)) as u32;
                let mut x_p = scratch.d_k.as_dptr();
                let mut o_p = scratch.d_k_rot.as_dptr();
                let mut pos_p = scratch.d_positions.as_dptr();
                let mut t_i = total_t as i32;
                let mut nkv_i = nkv as i32;
                let mut hd_i = hd as i32;
                let mut th_f = theta;
                let mut args: [*mut c_void; 7] = [
                    &mut x_p as *mut _ as *mut c_void,
                    &mut o_p as *mut _ as *mut c_void,
                    &mut pos_p as *mut _ as *mut c_void,
                    &mut t_i as *mut _ as *mut c_void,
                    &mut nkv_i as *mut _ as *mut c_void,
                    &mut hd_i as *mut _ as *mut c_void,
                    &mut th_f as *mut _ as *mut c_void,
                ];
                unsafe {
                    ctx.launch_kernel_async(
                        "qwen3_rope_neox_f32",
                        pairs_k.div_ceil(block).max(1).into_grid(),
                        (block, 1, 1),
                        0,
                        &mut args,
                    )?;
                }
            }

            // 4b. Optionally scatter prefill K_rot and V into GPU-resident KV cache
            if let Some((cache, slot_offset)) = kv_cache.as_ref() {
                let total_kv = (batch * seq_len * nkv * hd) as u32;
                let mut kr_p = scratch.d_k_rot.as_dptr();
                let mut v_p = scratch.d_v.as_dptr();
                let mut len_p = scratch.d_lengths.as_dptr();
                let mut kc_p = cache.k_layer_dptr(l);
                let mut vc_p = cache.v_layer_dptr(l);
                let mut sb_i = batch as i32;
                let mut so_i = *slot_offset as i32;
                let mut s_i = seq_len as i32;
                let mut nkv_i = nkv as i32;
                let mut ms_i = cache.max_seq as i32;
                let mut hd_i = hd as i32;
                let mut args: [*mut c_void; 11] = [
                    &mut kr_p as *mut _ as *mut c_void,
                    &mut v_p as *mut _ as *mut c_void,
                    &mut len_p as *mut _ as *mut c_void,
                    &mut kc_p as *mut _ as *mut c_void,
                    &mut vc_p as *mut _ as *mut c_void,
                    &mut sb_i as *mut _ as *mut c_void,
                    &mut so_i as *mut _ as *mut c_void,
                    &mut s_i as *mut _ as *mut c_void,
                    &mut nkv_i as *mut _ as *mut c_void,
                    &mut ms_i as *mut _ as *mut c_void,
                    &mut hd_i as *mut _ as *mut c_void,
                ];
                unsafe {
                    ctx.launch_kernel_async(
                        "qwen3_kv_cache_write_prefill_f32",
                        total_kv.div_ceil(block).max(1).into_grid(),
                        (block, 1, 1),
                        0,
                        &mut args,
                    )?;
                }
            }

            // 5. Causal GQA attention on GPU (Flash-style tiled online softmax)
            {
                let mut q_p = scratch.d_q_rot.as_dptr();
                let mut k_p = scratch.d_k_rot.as_dptr();
                let mut v_p = scratch.d_v.as_dptr();
                let mut o_p = scratch.d_attn.as_dptr();
                let mut b_i = batch as i32;
                let mut t_i = seq_len as i32;
                let mut nh_i = nh as i32;
                let mut nkv_i = nkv as i32;
                let mut hd_i = hd as i32;
                let mut sc_f = scale;
                let mut args: [*mut c_void; 10] = [
                    &mut q_p as *mut _ as *mut c_void,
                    &mut k_p as *mut _ as *mut c_void,
                    &mut v_p as *mut _ as *mut c_void,
                    &mut o_p as *mut _ as *mut c_void,
                    &mut b_i as *mut _ as *mut c_void,
                    &mut t_i as *mut _ as *mut c_void,
                    &mut nh_i as *mut _ as *mut c_void,
                    &mut nkv_i as *mut _ as *mut c_void,
                    &mut hd_i as *mut _ as *mut c_void,
                    &mut sc_f as *mut _ as *mut c_void,
                ];
                let smem_bytes = (2 * 16 * (hd + 1) * std::mem::size_of::<f32>()) as u32;
                let grid_x = (seq_len as u32).div_ceil(4).max(1);
                let grid_y = (batch * nh) as u32;
                unsafe {
                    ctx.launch_kernel_async(
                        "qwen3_gqa_attn_f32",
                        (grid_x, grid_y, 1),
                        (128, 1, 1),
                        smem_bytes,
                        &mut args,
                    )?;
                }
            }

            // 6. o_proj + residual add
            gpu_linear_bf16(
                &ctx,
                &cublas,
                total_t,
                d,
                q_dim,
                &scratch.d_attn,
                &mut scratch.d_a_bf16,
                &layer.o_proj,
                &mut scratch.d_w_f32,
                &mut scratch.d_proj,
            )?;
            launch_vector_add(&ctx, &mut scratch.d_h, &scratch.d_proj, total_t * d)?;

            // 7. post_attention_layernorm + fused gate_up + packed SwiGLU + down + residual add
            launch_rmsnorm(
                &scratch.d_h,
                &layer.post_attention_layernorm,
                &mut scratch.d_norm,
                total_t,
                d,
            )?;
            gpu_linear_bf16(
                &ctx,
                &cublas,
                total_t,
                2 * inter,
                d,
                &scratch.d_norm,
                &mut scratch.d_a_bf16,
                &layer.gate_up_proj,
                &mut scratch.d_w_f32,
                &mut scratch.d_gate_up,
            )?;
            {
                let total_sw = total_t * inter;
                let mut gu_p = scratch.d_gate_up.as_dptr();
                let mut o_p = scratch.d_swiglu.as_dptr();
                let mut t_i = total_t as i32;
                let mut in_i = inter as i32;
                let mut args: [*mut c_void; 4] = [
                    &mut gu_p as *mut _ as *mut c_void,
                    &mut o_p as *mut _ as *mut c_void,
                    &mut t_i as *mut _ as *mut c_void,
                    &mut in_i as *mut _ as *mut c_void,
                ];
                unsafe {
                    ctx.launch_kernel_async(
                        "qwen3_swiglu_packed_f32",
                        (total_sw as u32).div_ceil(block).max(1).into_grid(),
                        (block, 1, 1),
                        0,
                        &mut args,
                    )?;
                }
            }
            gpu_linear_bf16(
                &ctx,
                &cublas,
                total_t,
                d,
                inter,
                &scratch.d_swiglu,
                &mut scratch.d_a_bf16,
                &layer.down_proj,
                &mut scratch.d_w_f32,
                &mut scratch.d_proj,
            )?;
            launch_vector_add(&ctx, &mut scratch.d_h, &scratch.d_proj, total_t * d)?;
        }

        // Final RMSNorm over all tokens, then extract each sequence's real last token on GPU
        let fn_w = self.gpu_final_norm.as_ref().unwrap();
        launch_rmsnorm(&scratch.d_h, fn_w, &mut scratch.d_norm, total_t, d)?;
        {
            let total_out = batch * d;
            let mut n_p = scratch.d_norm.as_dptr();
            let mut l_p = scratch.d_lengths.as_dptr();
            let mut o_p = scratch.d_last_rows.as_dptr();
            let mut b_i = batch as i32;
            let mut s_i = seq_len as i32;
            let mut d_i = d as i32;
            let mut args: [*mut c_void; 6] = [
                &mut n_p as *mut _ as *mut c_void,
                &mut l_p as *mut _ as *mut c_void,
                &mut o_p as *mut _ as *mut c_void,
                &mut b_i as *mut _ as *mut c_void,
                &mut s_i as *mut _ as *mut c_void,
                &mut d_i as *mut _ as *mut c_void,
            ];
            unsafe {
                ctx.launch_kernel_async(
                    "qwen3_extract_last_rows_f32",
                    (total_out as u32).div_ceil(block).max(1).into_grid(),
                    (block, 1, 1),
                    0,
                    &mut args,
                )?;
            }
        }
        if !return_host_rows {
            return Ok(Vec::new());
        }
        let mut last_rows_host = vec![0.0_f32; batch * d];
        scratch
            .d_last_rows
            .copy_to_host_prefix(&mut last_rows_host)?;
        let mut outs = Vec::with_capacity(batch);
        for bi in 0..batch {
            outs.push(last_rows_host[bi * d..(bi + 1) * d].to_vec());
        }
        Ok(outs)
    }

    fn forward_cpu(&self, h_init: &[f32], t: usize) -> Result<Vec<f32>, CudaError> {
        let layers = self
            .cpu_layers
            .as_ref()
            .ok_or_else(|| CudaError::Unavailable("CPU layers not present".into()))?;
        let d = self.config.d_model;
        let nh = self.config.num_heads;
        let nkv = self.config.num_kv_heads;
        let hd = self.config.head_dim;
        let q_dim = nh * hd;
        let kv_dim = nkv * hd;
        let inter = self.config.intermediate_dim;
        let eps = self.config.eps;
        let theta = self.config.rope_theta;
        let scale = 1.0_f32 / (hd as f32).sqrt();
        let group = nh / nkv;

        let linear_bf16 = |a: &[f32], w: &[u16], m: usize, n: usize, k: usize| -> Vec<f32> {
            let mut out = vec![0.0_f32; m * n];
            for r in 0..m {
                let a_row = &a[r * k..(r + 1) * k];
                for c in 0..n {
                    let w_row = &w[c * k..(c + 1) * k];
                    let mut sum = 0.0_f32;
                    for p in 0..k {
                        sum += a_row[p] * bf16_to_f32_scalar(w_row[p]);
                    }
                    out[r * n + c] = sum;
                }
            }
            out
        };

        let rope_neox = |x: &[f32], heads: usize| -> Vec<f32> {
            let mut out = vec![0.0_f32; x.len()];
            let half = hd / 2;
            for step in 0..t {
                for h in 0..heads {
                    let base = step * heads * hd + h * hd;
                    for p in 0..half {
                        let inv_freq = theta.powf(-2.0 * (p as f32) / (hd as f32));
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
        };

        let mut curr = h_init.to_vec();
        for layer in layers {
            let mut norm_x = vec![0.0_f32; t * d];
            qwen3_rmsnorm_cpu(&curr, &layer.input_layernorm, &mut norm_x, t, d, eps)
                .map_err(|e| CudaError::Unavailable(e.to_string()))?;

            let q_raw = linear_bf16(&norm_x, &layer.q_proj, t, q_dim, d);
            let k_raw = linear_bf16(&norm_x, &layer.k_proj, t, kv_dim, d);
            let v = linear_bf16(&norm_x, &layer.v_proj, t, kv_dim, d);

            let mut q_normed = vec![0.0_f32; q_raw.len()];
            let mut k_normed = vec![0.0_f32; k_raw.len()];
            qwen3_rmsnorm_cpu(&q_raw, &layer.q_norm, &mut q_normed, t * nh, hd, eps)
                .map_err(|e| CudaError::Unavailable(e.to_string()))?;
            qwen3_rmsnorm_cpu(&k_raw, &layer.k_norm, &mut k_normed, t * nkv, hd, eps)
                .map_err(|e| CudaError::Unavailable(e.to_string()))?;

            let q_rot = rope_neox(&q_normed, nh);
            let k_rot = rope_neox(&k_normed, nkv);

            let mut attn = vec![0.0_f32; t * q_dim];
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
                        let s = dot * scale;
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
                    let inv = 1.0 / sum_e.max(1e-12);
                    for (j, w) in ws.into_iter().enumerate() {
                        let v_off = j * kv_dim + kv_h * hd;
                        let nw = w * inv;
                        for dd in 0..hd {
                            attn[q_off + dd] += nw * v[v_off + dd];
                        }
                    }
                }
            }

            let o = linear_bf16(&attn, &layer.o_proj, t, d, q_dim);
            for i in 0..t * d {
                curr[i] += o[i];
            }

            let mut norm_h = vec![0.0_f32; t * d];
            qwen3_rmsnorm_cpu(
                &curr,
                &layer.post_attention_layernorm,
                &mut norm_h,
                t,
                d,
                eps,
            )
            .map_err(|e| CudaError::Unavailable(e.to_string()))?;

            let gate = linear_bf16(&norm_h, &layer.gate_proj, t, inter, d);
            let up = linear_bf16(&norm_h, &layer.up_proj, t, inter, d);
            let mut sw = vec![0.0_f32; t * inter];
            qwen3_swiglu_cpu(&gate, &up, &mut sw)
                .map_err(|e| CudaError::Unavailable(e.to_string()))?;
            let down = linear_bf16(&sw, &layer.down_proj, t, d, inter);
            for i in 0..t * d {
                curr[i] += down[i];
            }
        }

        let mut last_out = vec![0.0_f32; d];
        qwen3_rmsnorm_cpu(
            &curr[(t - 1) * d..t * d],
            &self.final_norm,
            &mut last_out,
            1,
            d,
            eps,
        )
        .map_err(|e| CudaError::Unavailable(e.to_string()))?;
        Ok(last_out)
    }

    /// Borrow the underlying [`SwarmGpuEngine`].
    pub fn engine(&self) -> &SwarmGpuEngine {
        &self.engine
    }

    /// Borrow `model.norm.weight` (`[d_model]`).
    pub fn final_norm_weight(&self) -> &[f32] {
        &self.final_norm
    }

    pub(crate) fn gpu_layers_ref(&self) -> Option<&[GpuQwen3EncLayer]> {
        self.gpu_layers.as_deref()
    }

    pub(crate) fn cpu_layers_ref(&self) -> Option<&[CpuQwen3Layer]> {
        self.cpu_layers.as_deref()
    }

    pub(crate) fn gpu_lm_head_ref(&self) -> Option<&CudaBuf<u16>> {
        self.gpu_lm_head_bf16.as_ref()
    }

    pub(crate) fn cpu_lm_head_ref(&self) -> Option<&[u16]> {
        self.cpu_lm_head_bf16.as_deref()
    }

    pub(crate) fn gpu_final_norm_ref(&self) -> Option<&CudaBuf<f32>> {
        self.gpu_final_norm.as_ref()
    }

    /// Read a BF16 weight matrix (`"o_proj"`, `"gate_proj"`, `"up_proj"`, `"down_proj"`, or `"gate_up_proj"`)
    /// from layer `layer` (GPU or CPU).
    pub fn read_layer_bf16(&self, layer: usize, which: &str) -> Result<Vec<u16>, String> {
        let inter_d = self.config.intermediate_dim * self.config.d_model;
        if let Some(gl) = &self.gpu_layers {
            let l = gl
                .get(layer)
                .ok_or_else(|| format!("Qwen3 layer {layer} out of range"))?;
            match which {
                "o_proj" => {
                    let mut out = vec![0u16; l.o_proj.len()];
                    l.o_proj
                        .copy_to_host_u16_offset(0, &mut out)
                        .map_err(|e| e.to_string())?;
                    Ok(out)
                }
                "down_proj" => {
                    let mut out = vec![0u16; l.down_proj.len()];
                    l.down_proj
                        .copy_to_host_u16_offset(0, &mut out)
                        .map_err(|e| e.to_string())?;
                    Ok(out)
                }
                "gate_proj" => {
                    let mut out = vec![0u16; inter_d];
                    l.gate_up_proj
                        .copy_to_host_u16_offset(0, &mut out)
                        .map_err(|e| e.to_string())?;
                    Ok(out)
                }
                "up_proj" => {
                    let mut out = vec![0u16; inter_d];
                    l.gate_up_proj
                        .copy_to_host_u16_offset(inter_d, &mut out)
                        .map_err(|e| e.to_string())?;
                    Ok(out)
                }
                "gate_up_proj" => {
                    let mut out = vec![0u16; l.gate_up_proj.len()];
                    l.gate_up_proj
                        .copy_to_host_u16_offset(0, &mut out)
                        .map_err(|e| e.to_string())?;
                    Ok(out)
                }
                _ => Err(format!("unknown Qwen3 weight target '{which}'")),
            }
        } else if let Some(cl) = &self.cpu_layers {
            let l = cl
                .get(layer)
                .ok_or_else(|| format!("Qwen3 layer {layer} out of range"))?;
            match which {
                "o_proj" => Ok(l.o_proj.clone()),
                "gate_proj" => Ok(l.gate_proj.clone()),
                "up_proj" => Ok(l.up_proj.clone()),
                "down_proj" => Ok(l.down_proj.clone()),
                "gate_up_proj" => {
                    let mut out = Vec::with_capacity(l.gate_proj.len() + l.up_proj.len());
                    out.extend_from_slice(&l.gate_proj);
                    out.extend_from_slice(&l.up_proj);
                    Ok(out)
                }
                _ => Err(format!("unknown Qwen3 weight target '{which}'")),
            }
        } else {
            Err("Qwen3 layers not loaded".to_string())
        }
    }

    /// Write a BF16 weight matrix (`"o_proj"`, `"gate_proj"`, `"up_proj"`, `"down_proj"`, or `"gate_up_proj"`)
    /// into layer `layer` (GPU or CPU).
    pub fn write_layer_bf16(
        &mut self,
        layer: usize,
        which: &str,
        data: &[u16],
    ) -> Result<(), String> {
        let inter_d = self.config.intermediate_dim * self.config.d_model;
        if let Some(gl) = self.gpu_layers.as_mut() {
            let l = gl
                .get_mut(layer)
                .ok_or_else(|| format!("Qwen3 layer {layer} out of range"))?;
            match which {
                "o_proj" => {
                    if data.len() != l.o_proj.len() {
                        return Err(format!(
                            "Qwen3 o_proj len {} != expected {}",
                            data.len(),
                            l.o_proj.len()
                        ));
                    }
                    l.o_proj
                        .copy_from_host_u16_offset(0, data)
                        .map_err(|e| e.to_string())
                }
                "down_proj" => {
                    if data.len() != l.down_proj.len() {
                        return Err(format!(
                            "Qwen3 down_proj len {} != expected {}",
                            data.len(),
                            l.down_proj.len()
                        ));
                    }
                    l.down_proj
                        .copy_from_host_u16_offset(0, data)
                        .map_err(|e| e.to_string())
                }
                "gate_proj" => {
                    if data.len() != inter_d {
                        return Err(format!(
                            "Qwen3 gate_proj len {} != expected {inter_d}",
                            data.len()
                        ));
                    }
                    l.gate_up_proj
                        .copy_from_host_u16_offset(0, data)
                        .map_err(|e| e.to_string())
                }
                "up_proj" => {
                    if data.len() != inter_d {
                        return Err(format!(
                            "Qwen3 up_proj len {} != expected {inter_d}",
                            data.len()
                        ));
                    }
                    l.gate_up_proj
                        .copy_from_host_u16_offset(inter_d, data)
                        .map_err(|e| e.to_string())
                }
                "gate_up_proj" => {
                    if data.len() != l.gate_up_proj.len() {
                        return Err(format!(
                            "Qwen3 gate_up_proj len {} != expected {}",
                            data.len(),
                            l.gate_up_proj.len()
                        ));
                    }
                    l.gate_up_proj
                        .copy_from_host_u16_offset(0, data)
                        .map_err(|e| e.to_string())
                }
                _ => Err(format!("unknown Qwen3 weight target '{which}'")),
            }
        } else if let Some(cl) = self.cpu_layers.as_mut() {
            let l = cl
                .get_mut(layer)
                .ok_or_else(|| format!("Qwen3 layer {layer} out of range"))?;
            match which {
                "o_proj" => {
                    if data.len() != l.o_proj.len() {
                        return Err(format!("Qwen3 o_proj len mismatch"));
                    }
                    l.o_proj.copy_from_slice(data);
                    Ok(())
                }
                "gate_proj" => {
                    if data.len() != l.gate_proj.len() {
                        return Err(format!("Qwen3 gate_proj len mismatch"));
                    }
                    l.gate_proj.copy_from_slice(data);
                    Ok(())
                }
                "up_proj" => {
                    if data.len() != l.up_proj.len() {
                        return Err(format!("Qwen3 up_proj len mismatch"));
                    }
                    l.up_proj.copy_from_slice(data);
                    Ok(())
                }
                "down_proj" => {
                    if data.len() != l.down_proj.len() {
                        return Err(format!("Qwen3 down_proj len mismatch"));
                    }
                    l.down_proj.copy_from_slice(data);
                    Ok(())
                }
                "gate_up_proj" => {
                    if data.len() != 2 * inter_d {
                        return Err(format!("Qwen3 gate_up_proj len mismatch"));
                    }
                    l.gate_proj.copy_from_slice(&data[..inter_d]);
                    l.up_proj.copy_from_slice(&data[inter_d..]);
                    Ok(())
                }
                _ => Err(format!("unknown Qwen3 weight target '{which}'")),
            }
        } else {
            Err("Qwen3 layers not loaded".to_string())
        }
    }

    /// Read full BF16 `lm_head.weight` (`[vocab_size * d_model]`).
    pub fn read_lm_head_bf16(&self) -> Result<Vec<u16>, String> {
        if let Some(gpu_lm) = &self.gpu_lm_head_bf16 {
            let mut out = vec![0u16; gpu_lm.len()];
            gpu_lm
                .copy_to_host_u16_offset(0, &mut out)
                .map_err(|e| e.to_string())?;
            Ok(out)
        } else if let Some(cpu_lm) = &self.cpu_lm_head_bf16 {
            Ok(cpu_lm.clone())
        } else {
            Err("Qwen3 lm_head not loaded".to_string())
        }
    }

    /// Write full BF16 `lm_head.weight` (`[vocab_size * d_model]`).
    pub fn write_lm_head_bf16(&mut self, data: &[u16]) -> Result<(), String> {
        if let Some(gpu_lm) = self.gpu_lm_head_bf16.as_mut() {
            if data.len() != gpu_lm.len() {
                return Err(format!(
                    "Qwen3 lm_head len {} != expected {}",
                    data.len(),
                    gpu_lm.len()
                ));
            }
            gpu_lm
                .copy_from_host_u16_offset(0, data)
                .map_err(|e| e.to_string())
        } else if let Some(cpu_lm) = self.cpu_lm_head_bf16.as_mut() {
            if data.len() != cpu_lm.len() {
                return Err(format!(
                    "Qwen3 lm_head len {} != expected {}",
                    data.len(),
                    cpu_lm.len()
                ));
            }
            cpu_lm.copy_from_slice(data);
            Ok(())
        } else {
            Err("Qwen3 lm_head not loaded".to_string())
        }
    }

    /// Apply sparse-row BF16 deltas `lm_head[tok, :] += delta[:]` to `ResidentQwen3Encoder`,
    /// returning the exact post-quantization BF16 delta Frobenius norm.
    pub fn apply_lm_head_rows_delta_bf16(
        &mut self,
        row_deltas: &[(u32, Vec<f32>)],
    ) -> Result<f64, String> {
        let d = self.config.d_model;
        let mut total_delta_sq = 0.0_f64;
        for (tok, delta) in row_deltas {
            let idx = *tok as usize;
            if idx >= self.config.vocab_size {
                return Err(format!("token_id {tok} out of vocab range"));
            }
            if delta.len() != d {
                return Err(format!("delta len {} != d_model {d}", delta.len()));
            }
            let mut row_u16 = vec![0u16; d];
            if let Some(gpu_lm) = &self.gpu_lm_head_bf16 {
                gpu_lm
                    .copy_to_host_u16_offset(idx * d, &mut row_u16)
                    .map_err(|e| e.to_string())?;
                for j in 0..d {
                    let old_v = bf16_to_f32_scalar(row_u16[j]);
                    let new_u16 = f32_to_bf16_rne(old_v + delta[j]);
                    let new_v = bf16_to_f32_scalar(new_u16);
                    let diff = (new_v - old_v) as f64;
                    total_delta_sq += diff * diff;
                    row_u16[j] = new_u16;
                }
                gpu_lm
                    .copy_from_host_u16_offset(idx * d, &row_u16)
                    .map_err(|e| e.to_string())?;
            } else if let Some(cpu_lm) = self.cpu_lm_head_bf16.as_mut() {
                let slice = &mut cpu_lm[idx * d..(idx + 1) * d];
                for j in 0..d {
                    let old_v = bf16_to_f32_scalar(slice[j]);
                    let new_u16 = f32_to_bf16_rne(old_v + delta[j]);
                    let new_v = bf16_to_f32_scalar(new_u16);
                    let diff = (new_v - old_v) as f64;
                    total_delta_sq += diff * diff;
                    slice[j] = new_u16;
                }
            } else {
                return Err("Qwen3 lm_head not loaded".to_string());
            }
        }
        Ok(total_delta_sq.sqrt())
    }

    /// Snapshot BF16 weights of layers `layer_start..=layer_end` (`o_proj`, `gate_proj`,
    /// `up_proj`, `down_proj`) plus `lm_head` (if loaded) for instant rollback between arms.
    pub fn snapshot_upper_weights(
        &self,
        layer_start: usize,
        layer_end: usize,
    ) -> Result<Qwen3UpperWeightsSnapshot, String> {
        let nl = self.config.num_layers;
        if layer_start > layer_end || layer_end >= nl {
            return Err(format!(
                "invalid Qwen3 layer range {layer_start}..={layer_end} for {nl}-layer model"
            ));
        }
        let mut layers = Vec::with_capacity(layer_end - layer_start + 1);
        for l in layer_start..=layer_end {
            layers.push(Qwen3LayerUpperSnapshot {
                layer: l,
                o_proj: self.read_layer_bf16(l, "o_proj")?,
                gate_proj: self.read_layer_bf16(l, "gate_proj")?,
                up_proj: self.read_layer_bf16(l, "up_proj")?,
                down_proj: self.read_layer_bf16(l, "down_proj")?,
            });
        }
        let lm_head = if self.has_lm_head() {
            Some(self.read_lm_head_bf16()?)
        } else {
            None
        };
        Ok(Qwen3UpperWeightsSnapshot {
            layer_start,
            layer_end,
            layers,
            lm_head,
        })
    }

    /// Restore BF16 weights previously captured with [`Self::snapshot_upper_weights`].
    pub fn restore_upper_weights(&mut self, snap: &Qwen3UpperWeightsSnapshot) -> Result<(), String> {
        for ls in &snap.layers {
            self.write_layer_bf16(ls.layer, "o_proj", &ls.o_proj)?;
            self.write_layer_bf16(ls.layer, "gate_proj", &ls.gate_proj)?;
            self.write_layer_bf16(ls.layer, "up_proj", &ls.up_proj)?;
            self.write_layer_bf16(ls.layer, "down_proj", &ls.down_proj)?;
        }
        if let Some(lm) = &snap.lm_head {
            self.write_lm_head_bf16(lm)?;
        }
        Ok(())
    }

    /// Run embeddings + frozen prefix layers `0..stop_layer` on `ids` (`len = T`),
    /// returning the `[T * d_model]` residual stream entering layer `stop_layer`.
    pub fn forward_prefix_hidden(
        &mut self,
        ids: &[u32],
        stop_layer: usize,
    ) -> Result<Vec<f32>, CudaError> {
        if ids.is_empty() {
            return Err(CudaError::BufferMismatch {
                expected: 1,
                actual: 0,
            });
        }
        let nl = self.config.num_layers;
        let stop = stop_layer.min(nl);
        let t = ids.len();
        let d = self.config.d_model;
        let nh = self.config.num_heads;
        let nkv = self.config.num_kv_heads;
        let hd = self.config.head_dim;
        let q_dim = nh * hd;
        let kv_dim = nkv * hd;
        let inter = self.config.intermediate_dim;
        let eps = self.config.eps;
        let theta = self.config.rope_theta;
        let scale = 1.0_f32 / (hd as f32).sqrt();

        for &id in ids {
            if id as usize >= self.config.vocab_size {
                return Err(CudaError::Unavailable(format!(
                    "Qwen3 token ID {id} >= vocab_size {}",
                    self.config.vocab_size
                )));
            }
        }

        if self.gpu_layers.is_some() {
            let ctx = self.engine.cuda_context().cloned().expect("cuda context");
            let cublas = self.engine.cublas().cloned().expect("cublas");
            let cur_cap = self.scratch.as_ref().map_or(0, |s| s.cap_t);
            let cur_b = self.scratch.as_ref().map_or(0, |s| s.cap_b);
            if cur_cap < t || cur_b < 1 {
                self.scratch = Some(GpuQwen3EncScratch::new(
                    &ctx,
                    &self.config,
                    cur_cap.max(t),
                    cur_b.max(1),
                )?);
            }
            let gpu_embed = self.gpu_embed_bf16.as_ref().unwrap();
            let layers = self.gpu_layers.as_ref().unwrap();
            let scratch = self.scratch.as_mut().unwrap();
            let block = 256u32;

            let positions: Vec<i32> = (0..t).map(|p| p as i32).collect();
            scratch.d_positions.copy_from_host_i32_prefix(&positions)?;
            scratch.d_token_ids.copy_from_host_u32_prefix(ids)?;

            {
                let total_td = t * d;
                let mut emb_p = gpu_embed.as_dptr();
                let mut ids_p = scratch.d_token_ids.as_dptr();
                let mut out_p = scratch.d_h.as_dptr();
                let mut t_i = t as i32;
                let mut d_i = d as i32;
                let mut args: [*mut c_void; 5] = [
                    &mut emb_p as *mut _ as *mut c_void,
                    &mut ids_p as *mut _ as *mut c_void,
                    &mut out_p as *mut _ as *mut c_void,
                    &mut t_i as *mut _ as *mut c_void,
                    &mut d_i as *mut _ as *mut c_void,
                ];
                unsafe {
                    ctx.launch_kernel_async(
                        "embed_lookup_bf16_to_f32",
                        (total_td as u32).div_ceil(block).max(1).into_grid(),
                        (block, 1, 1),
                        0,
                        &mut args,
                    )?;
                }
            }

            let launch_rmsnorm = |inp: &CudaBuf<f32>,
                                  w: &CudaBuf<f32>,
                                  out: &mut CudaBuf<f32>,
                                  rows: usize,
                                  dim: usize|
             -> Result<(), CudaError> {
                let mut x_p = inp.as_dptr();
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
                    ctx.launch_kernel_async(
                        "qwen3_rmsnorm_f32",
                        (rows as u32).max(1).into_grid(),
                        (block, 1, 1),
                        0,
                        &mut args,
                    )
                }
            };

            for layer in &layers[..stop] {
                launch_rmsnorm(&scratch.d_h, &layer.input_layernorm, &mut scratch.d_norm, t, d)?;
                gpu_linear_bf16(
                    &ctx,
                    &cublas,
                    t,
                    q_dim + 2 * kv_dim,
                    d,
                    &scratch.d_norm,
                    &mut scratch.d_a_bf16,
                    &layer.qkv_proj,
                    &mut scratch.d_w_f32,
                    &mut scratch.d_qkv,
                )?;
                {
                    let total_qkv = t * (q_dim + 2 * kv_dim);
                    let mut qkv_p = scratch.d_qkv.as_dptr();
                    let mut q_p = scratch.d_q.as_dptr();
                    let mut k_p = scratch.d_k.as_dptr();
                    let mut v_p = scratch.d_v.as_dptr();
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
                        ctx.launch_kernel_async(
                            "qwen3_split_qkv_f32",
                            (total_qkv as u32).div_ceil(block).max(1).into_grid(),
                            (block, 1, 1),
                            0,
                            &mut args,
                        )?;
                    }
                }
                launch_rmsnorm(&scratch.d_q, &layer.q_norm, &mut scratch.d_q_rot, t * nh, hd)?;
                std::mem::swap(&mut scratch.d_q, &mut scratch.d_q_rot);
                launch_rmsnorm(&scratch.d_k, &layer.k_norm, &mut scratch.d_k_rot, t * nkv, hd)?;
                std::mem::swap(&mut scratch.d_k, &mut scratch.d_k_rot);
                {
                    let pairs_q = (t * nh * (hd / 2)) as u32;
                    let mut x_p = scratch.d_q.as_dptr();
                    let mut o_p = scratch.d_q_rot.as_dptr();
                    let mut pos_p = scratch.d_positions.as_dptr();
                    let mut t_i = t as i32;
                    let mut nh_i = nh as i32;
                    let mut hd_i = hd as i32;
                    let mut th_f = theta;
                    let mut args: [*mut c_void; 7] = [
                        &mut x_p as *mut _ as *mut c_void,
                        &mut o_p as *mut _ as *mut c_void,
                        &mut pos_p as *mut _ as *mut c_void,
                        &mut t_i as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void,
                        &mut hd_i as *mut _ as *mut c_void,
                        &mut th_f as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        ctx.launch_kernel_async(
                            "qwen3_rope_neox_f32",
                            pairs_q.div_ceil(block).max(1).into_grid(),
                            (block, 1, 1),
                            0,
                            &mut args,
                        )?;
                    }
                }
                {
                    let pairs_k = (t * nkv * (hd / 2)) as u32;
                    let mut x_p = scratch.d_k.as_dptr();
                    let mut o_p = scratch.d_k_rot.as_dptr();
                    let mut pos_p = scratch.d_positions.as_dptr();
                    let mut t_i = t as i32;
                    let mut nkv_i = nkv as i32;
                    let mut hd_i = hd as i32;
                    let mut th_f = theta;
                    let mut args: [*mut c_void; 7] = [
                        &mut x_p as *mut _ as *mut c_void,
                        &mut o_p as *mut _ as *mut c_void,
                        &mut pos_p as *mut _ as *mut c_void,
                        &mut t_i as *mut _ as *mut c_void,
                        &mut nkv_i as *mut _ as *mut c_void,
                        &mut hd_i as *mut _ as *mut c_void,
                        &mut th_f as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        ctx.launch_kernel_async(
                            "qwen3_rope_neox_f32",
                            pairs_k.div_ceil(block).max(1).into_grid(),
                            (block, 1, 1),
                            0,
                            &mut args,
                        )?;
                    }
                }
                {
                    let mut q_p = scratch.d_q_rot.as_dptr();
                    let mut k_p = scratch.d_k_rot.as_dptr();
                    let mut v_p = scratch.d_v.as_dptr();
                    let mut o_p = scratch.d_attn.as_dptr();
                    let mut b_i = 1i32;
                    let mut t_i = t as i32;
                    let mut nh_i = nh as i32;
                    let mut nkv_i = nkv as i32;
                    let mut hd_i = hd as i32;
                    let mut sc_f = scale;
                    let mut args: [*mut c_void; 10] = [
                        &mut q_p as *mut _ as *mut c_void,
                        &mut k_p as *mut _ as *mut c_void,
                        &mut v_p as *mut _ as *mut c_void,
                        &mut o_p as *mut _ as *mut c_void,
                        &mut b_i as *mut _ as *mut c_void,
                        &mut t_i as *mut _ as *mut c_void,
                        &mut nh_i as *mut _ as *mut c_void,
                        &mut nkv_i as *mut _ as *mut c_void,
                        &mut hd_i as *mut _ as *mut c_void,
                        &mut sc_f as *mut _ as *mut c_void,
                    ];
                    let smem_bytes = (2 * 16 * (hd + 1) * std::mem::size_of::<f32>()) as u32;
                    let grid_x = (t as u32).div_ceil(4).max(1);
                    let grid_y = nh as u32;
                    unsafe {
                        ctx.launch_kernel_async(
                            "qwen3_gqa_attn_f32",
                            (grid_x, grid_y, 1),
                            (128, 1, 1),
                            smem_bytes,
                            &mut args,
                        )?;
                    }
                }
                gpu_linear_bf16(
                    &ctx,
                    &cublas,
                    t,
                    d,
                    q_dim,
                    &scratch.d_attn,
                    &mut scratch.d_a_bf16,
                    &layer.o_proj,
                    &mut scratch.d_w_f32,
                    &mut scratch.d_proj,
                )?;
                launch_vector_add(&ctx, &mut scratch.d_h, &scratch.d_proj, t * d)?;
                launch_rmsnorm(
                    &scratch.d_h,
                    &layer.post_attention_layernorm,
                    &mut scratch.d_norm,
                    t,
                    d,
                )?;
                gpu_linear_bf16(
                    &ctx,
                    &cublas,
                    t,
                    2 * inter,
                    d,
                    &scratch.d_norm,
                    &mut scratch.d_a_bf16,
                    &layer.gate_up_proj,
                    &mut scratch.d_w_f32,
                    &mut scratch.d_gate_up,
                )?;
                {
                    let total_sw = t * inter;
                    let mut gu_p = scratch.d_gate_up.as_dptr();
                    let mut o_p = scratch.d_swiglu.as_dptr();
                    let mut t_i = t as i32;
                    let mut in_i = inter as i32;
                    let mut args: [*mut c_void; 4] = [
                        &mut gu_p as *mut _ as *mut c_void,
                        &mut o_p as *mut _ as *mut c_void,
                        &mut t_i as *mut _ as *mut c_void,
                        &mut in_i as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        ctx.launch_kernel_async(
                            "qwen3_swiglu_packed_f32",
                            (total_sw as u32).div_ceil(block).max(1).into_grid(),
                            (block, 1, 1),
                            0,
                            &mut args,
                        )?;
                    }
                }
                gpu_linear_bf16(
                    &ctx,
                    &cublas,
                    t,
                    d,
                    inter,
                    &scratch.d_swiglu,
                    &mut scratch.d_a_bf16,
                    &layer.down_proj,
                    &mut scratch.d_w_f32,
                    &mut scratch.d_proj,
                )?;
                launch_vector_add(&ctx, &mut scratch.d_h, &scratch.d_proj, t * d)?;
            }

            let mut out = vec![0.0_f32; t * d];
            scratch.d_h.copy_to_host_prefix(&mut out)?;
            Ok(out)
        } else {
            let layers = self
                .cpu_layers
                .as_ref()
                .ok_or_else(|| CudaError::Unavailable("CPU layers not present".into()))?;
            let group = nh / nkv;
            let mut curr = vec![0.0_f32; t * d];
            for (step, &id) in ids.iter().enumerate() {
                let src = &self.embed_tokens_bf16[id as usize * d..(id as usize + 1) * d];
                let dst = &mut curr[step * d..(step + 1) * d];
                for j in 0..d {
                    dst[j] = bf16_to_f32_scalar(src[j]);
                }
            }
            let linear_bf16 = |a: &[f32], w: &[u16], m: usize, n: usize, k: usize| -> Vec<f32> {
                let mut out = vec![0.0_f32; m * n];
                for r in 0..m {
                    let a_row = &a[r * k..(r + 1) * k];
                    for c in 0..n {
                        let w_row = &w[c * k..(c + 1) * k];
                        let mut sum = 0.0_f32;
                        for p in 0..k {
                            sum += a_row[p] * bf16_to_f32_scalar(w_row[p]);
                        }
                        out[r * n + c] = sum;
                    }
                }
                out
            };
            let rope_neox = |x: &[f32], heads: usize| -> Vec<f32> {
                let mut out = vec![0.0_f32; x.len()];
                let half = hd / 2;
                for step in 0..t {
                    for h in 0..heads {
                        let base = step * heads * hd + h * hd;
                        for p in 0..half {
                            let inv_freq = theta.powf(-2.0 * (p as f32) / (hd as f32));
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
            };
            for layer in &layers[..stop] {
                let mut norm_x = vec![0.0_f32; t * d];
                qwen3_rmsnorm_cpu(&curr, &layer.input_layernorm, &mut norm_x, t, d, eps)
                    .map_err(|e| CudaError::Unavailable(e.to_string()))?;
                let q_raw = linear_bf16(&norm_x, &layer.q_proj, t, q_dim, d);
                let k_raw = linear_bf16(&norm_x, &layer.k_proj, t, kv_dim, d);
                let v = linear_bf16(&norm_x, &layer.v_proj, t, kv_dim, d);
                let mut q_normed = vec![0.0_f32; q_raw.len()];
                let mut k_normed = vec![0.0_f32; k_raw.len()];
                qwen3_rmsnorm_cpu(&q_raw, &layer.q_norm, &mut q_normed, t * nh, hd, eps)
                    .map_err(|e| CudaError::Unavailable(e.to_string()))?;
                qwen3_rmsnorm_cpu(&k_raw, &layer.k_norm, &mut k_normed, t * nkv, hd, eps)
                    .map_err(|e| CudaError::Unavailable(e.to_string()))?;
                let q_rot = rope_neox(&q_normed, nh);
                let k_rot = rope_neox(&k_normed, nkv);
                let mut attn = vec![0.0_f32; t * q_dim];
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
                            let s = dot * scale;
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
                        let inv = 1.0 / sum_e.max(1e-12);
                        for (j, w) in ws.into_iter().enumerate() {
                            let v_off = j * kv_dim + kv_h * hd;
                            let nw = w * inv;
                            for dd in 0..hd {
                                attn[q_off + dd] += nw * v[v_off + dd];
                            }
                        }
                    }
                }
                let o = linear_bf16(&attn, &layer.o_proj, t, d, q_dim);
                for i in 0..t * d {
                    curr[i] += o[i];
                }
                let mut norm_h = vec![0.0_f32; t * d];
                qwen3_rmsnorm_cpu(
                    &curr,
                    &layer.post_attention_layernorm,
                    &mut norm_h,
                    t,
                    d,
                    eps,
                )
                .map_err(|e| CudaError::Unavailable(e.to_string()))?;
                let gate = linear_bf16(&norm_h, &layer.gate_proj, t, inter, d);
                let up = linear_bf16(&norm_h, &layer.up_proj, t, inter, d);
                let mut sw = vec![0.0_f32; t * inter];
                qwen3_swiglu_cpu(&gate, &up, &mut sw)
                    .map_err(|e| CudaError::Unavailable(e.to_string()))?;
                let down = linear_bf16(&sw, &layer.down_proj, t, d, inter);
                for i in 0..t * d {
                    curr[i] += down[i];
                }
            }
            Ok(curr)
        }
    }

    /// Build a deterministic synthetic mini-Qwen3 model (CPU or CUDA) for finite-difference
    /// gradient verification and nullspace unit tests.
    pub fn build_synthetic_mini_qwen3(
        engine: &SwarmGpuEngine,
        config: Qwen3EncoderConfig,
        seed: u64,
    ) -> Result<Self, String> {
        let det_f32 = |len: usize, s0: u64, base: f32, amp: f32| -> Vec<f32> {
            let mut s = s0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            (0..len)
                .map(|_| {
                    s = s
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let u = ((s >> 33) as f32) / ((1u64 << 31) as f32);
                    base + (u * 2.0 - 1.0) * amp
                })
                .collect()
        };
        let det_bf16 = |len: usize, s0: u64, amp: f32| -> Vec<u16> {
            det_f32(len, s0, 0.0, amp)
                .into_iter()
                .map(f32_to_bf16_rne)
                .collect()
        };

        let d = config.d_model;
        let q_dim = config.num_heads * config.head_dim;
        let kv_dim = config.num_kv_heads * config.head_dim;
        let inter = config.intermediate_dim;
        let vocab_size = config.vocab_size;

        let tokenizer = Qwen3Tokenizer::from_json_str(
            r#"{"model":{"vocab":{"a":0,"b":1,"c":2,"d":3},"merges":[]}}"#,
        )?;
        let embed_tokens_bf16 = det_bf16(vocab_size * d, seed ^ 501, 0.25);
        let lm_head_bf16 = det_bf16(vocab_size * d, seed ^ 602, 0.2);
        let final_norm = det_f32(d, seed ^ 703, 1.0, 0.15);

        let use_gpu = engine.cuda_context().is_some() && engine.cublas().is_some();
        let mut cpu_layers = if use_gpu { None } else { Some(Vec::new()) };
        let mut gpu_layers = if use_gpu { Some(Vec::new()) } else { None };

        for l in 0..config.num_layers {
            let s = seed.wrapping_add(3000 + (l as u64) * 97);
            let input_layernorm = det_f32(d, s + 1, 1.0, 0.15);
            let q_proj = det_bf16(q_dim * d, s + 2, 0.09);
            let k_proj = det_bf16(kv_dim * d, s + 3, 0.09);
            let v_proj = det_bf16(kv_dim * d, s + 4, 0.09);
            let o_proj = det_bf16(d * q_dim, s + 5, 0.09);
            let q_norm = det_f32(config.head_dim, s + 6, 1.0, 0.15);
            let k_norm = det_f32(config.head_dim, s + 7, 1.0, 0.15);
            let post_attention_layernorm = det_f32(d, s + 8, 1.0, 0.15);
            let gate_proj = det_bf16(inter * d, s + 9, 0.09);
            let up_proj = det_bf16(inter * d, s + 10, 0.09);
            let down_proj = det_bf16(d * inter, s + 11, 0.09);

            if let Some(ctx) = engine.cuda_context() {
                let mut qkv_proj = Vec::with_capacity(q_proj.len() + k_proj.len() + v_proj.len());
                qkv_proj.extend_from_slice(&q_proj);
                qkv_proj.extend_from_slice(&k_proj);
                qkv_proj.extend_from_slice(&v_proj);
                let mut gate_up_proj = Vec::with_capacity(gate_proj.len() + up_proj.len());
                gate_up_proj.extend_from_slice(&gate_proj);
                gate_up_proj.extend_from_slice(&up_proj);
                gpu_layers.as_mut().unwrap().push(GpuQwen3EncLayer {
                    input_layernorm: CudaBuf::from_slice(ctx, &input_layernorm)
                        .map_err(|e| e.to_string())?,
                    qkv_proj: CudaBuf::from_slice_u16(ctx, &qkv_proj).map_err(|e| e.to_string())?,
                    o_proj: CudaBuf::from_slice_u16(ctx, &o_proj).map_err(|e| e.to_string())?,
                    q_norm: CudaBuf::from_slice(ctx, &q_norm).map_err(|e| e.to_string())?,
                    k_norm: CudaBuf::from_slice(ctx, &k_norm).map_err(|e| e.to_string())?,
                    post_attention_layernorm: CudaBuf::from_slice(ctx, &post_attention_layernorm)
                        .map_err(|e| e.to_string())?,
                    gate_up_proj: CudaBuf::from_slice_u16(ctx, &gate_up_proj)
                        .map_err(|e| e.to_string())?,
                    down_proj: CudaBuf::from_slice_u16(ctx, &down_proj)
                        .map_err(|e| e.to_string())?,
                });
            } else {
                cpu_layers.as_mut().unwrap().push(CpuQwen3Layer {
                    input_layernorm,
                    q_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                    q_norm,
                    k_norm,
                    post_attention_layernorm,
                    gate_proj,
                    up_proj,
                    down_proj,
                });
            }
        }

        if let Some(ctx) = engine.cuda_context() {
            Ok(ResidentQwen3Encoder {
                config: config.clone(),
                tokenizer,
                engine: engine.clone(),
                embed_tokens_bf16: Vec::new(),
                final_norm: final_norm.clone(),
                cpu_layers: None,
                gpu_embed_bf16: Some(
                    CudaBuf::from_slice_u16(ctx, &embed_tokens_bf16).map_err(|e| e.to_string())?,
                ),
                gpu_layers,
                gpu_final_norm: Some(
                    CudaBuf::from_slice(ctx, &final_norm).map_err(|e| e.to_string())?,
                ),
                scratch: Some(
                    GpuQwen3EncScratch::new(ctx, &config, 256, 16).map_err(|e| e.to_string())?,
                ),
                gpu_lm_head_bf16: Some(
                    CudaBuf::from_slice_u16(ctx, &lm_head_bf16).map_err(|e| e.to_string())?,
                ),
                cpu_lm_head_bf16: None,
                d_logits: Some(CudaBuf::alloc(ctx, vocab_size).map_err(|e| e.to_string())?),
                d_argmax_ids: Some(CudaBuf::alloc_u32(ctx, 16).map_err(|e| e.to_string())?),
            })
        } else {
            Ok(ResidentQwen3Encoder {
                config,
                tokenizer,
                engine: engine.clone(),
                embed_tokens_bf16,
                final_norm,
                cpu_layers,
                gpu_embed_bf16: None,
                gpu_layers: None,
                gpu_final_norm: None,
                scratch: None,
                gpu_lm_head_bf16: None,
                cpu_lm_head_bf16: Some(lm_head_bf16),
                d_logits: None,
                d_argmax_ids: None,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::BackendMode;
    use crate::cpu_ref::max_abs_diff;

    fn det_f32_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((s >> 33) as f32) / ((1u64 << 31) as f32);
                (u * 2.0 - 1.0) * scale
            })
            .collect()
    }

    fn det_bf16_vec(len: usize, seed: u64, scale: f32) -> Vec<u16> {
        det_f32_vec(len, seed, scale)
            .into_iter()
            .map(f32_to_bf16_rne)
            .collect()
    }

    fn synthetic_rwkv7_g1j(
        engine: &SwarmGpuEngine,
        num_layers: usize,
        heads: usize,
        head_dim: usize,
        vocab_size: usize,
    ) -> ResidentRwkv7G1jModel {
        let c = heads * head_dim;
        let ffn = c * 2;
        let wr = 16;
        let ar = 16;
        let vr = 16;
        let gr = 32;
        let config = Rwkv7G1jConfig {
            vocab_size,
            hidden_size: c,
            num_hidden_layers: num_layers,
            head_dim,
            num_heads: heads,
            intermediate_size: ffn,
            decay_low_rank_dim: wr,
            a_low_rank_dim: ar,
            v_low_rank_dim: vr,
            gate_low_rank_dim: gr,
            norm_eps: 1e-5,
        };

        let embeddings_bf16 = det_bf16_vec(vocab_size * c, 101, 0.25);
        let lm_head_bf16 = det_bf16_vec(vocab_size * c, 202, 0.2);
        let final_norm_w = vec![1.0_f32; c];
        let final_norm_b = det_f32_vec(c, 303, 0.05);

        let use_gpu = engine.cuda_context().is_some() && engine.cublas().is_some();
        let mut cpu_layers = if use_gpu { None } else { Some(Vec::new()) };
        let mut gpu_layers = if use_gpu { Some(Vec::new()) } else { None };

        for l in 0..num_layers {
            let base_seed = 1000 + (l as u64) * 100;
            let (pre_norm_w, pre_norm_b) = if l == 0 {
                (Some(vec![1.0_f32; c]), Some(det_f32_vec(c, base_seed + 1, 0.02)))
            } else {
                (None, None)
            };
            let attn_norm_w = vec![1.0_f32; c];
            let attn_norm_b = det_f32_vec(c, base_seed + 2, 0.02);
            let ffn_norm_w = vec![1.0_f32; c];
            let ffn_norm_b = det_f32_vec(c, base_seed + 3, 0.02);
            let x_r = det_f32_vec(c, base_seed + 4, 0.5);
            let x_w = det_f32_vec(c, base_seed + 5, 0.5);
            let x_k = det_f32_vec(c, base_seed + 6, 0.5);
            let x_v = det_f32_vec(c, base_seed + 7, 0.5);
            let x_a = det_f32_vec(c, base_seed + 8, 0.5);
            let x_g = det_f32_vec(c, base_seed + 9, 0.5);
            let r_proj = det_bf16_vec(c * c, base_seed + 10, 0.08);
            let k_proj = det_bf16_vec(c * c, base_seed + 11, 0.08);
            let v_proj = det_bf16_vec(c * c, base_seed + 12, 0.08);
            let o_proj = det_bf16_vec(c * c, base_seed + 13, 0.08);
            let w_lora0 = det_bf16_vec(wr * c, base_seed + 14, 0.1);
            let w_lora2 = det_bf16_vec(c * wr, base_seed + 15, 0.1);
            let w_lora2_b = det_f32_vec(c, base_seed + 16, 0.3);
            let a_lora0 = det_bf16_vec(ar * c, base_seed + 17, 0.1);
            let a_lora2 = det_bf16_vec(c * ar, base_seed + 18, 0.1);
            let a_lora2_b = det_f32_vec(c, base_seed + 19, 0.3);
            let (v_lora0, v_lora2, v_lora2_b) = if l > 0 {
                (
                    Some(det_bf16_vec(vr * c, base_seed + 20, 0.1)),
                    Some(det_bf16_vec(c * vr, base_seed + 21, 0.1)),
                    Some(det_f32_vec(c, base_seed + 22, 0.2)),
                )
            } else {
                (None, None, None)
            };
            let g_lora0 = det_bf16_vec(gr * c, base_seed + 23, 0.1);
            let g_lora2 = det_bf16_vec(c * gr, base_seed + 24, 0.1);
            let k_k = det_f32_vec(c, base_seed + 25, 0.5);
            let k_a = det_f32_vec(c, base_seed + 26, 0.5);
            let r_k = det_f32_vec(c, base_seed + 27, 0.2);
            let g_norm_w = vec![1.0_f32; c];
            let g_norm_b = det_f32_vec(c, base_seed + 28, 0.02);
            let ffn_x_k = det_f32_vec(c, base_seed + 29, 0.5);
            let ffn_key = det_bf16_vec(ffn * c, base_seed + 30, 0.08);
            let ffn_val = det_bf16_vec(c * ffn, base_seed + 31, 0.08);

            if let Some(ctx) = engine.cuda_context() {
                gpu_layers.as_mut().unwrap().push(GpuG1jLayer {
                    pre_norm_w: pre_norm_w.as_deref().map(|v| CudaBuf::from_slice(ctx, v).unwrap()),
                    pre_norm_b: pre_norm_b.as_deref().map(|v| CudaBuf::from_slice(ctx, v).unwrap()),
                    attn_norm_w: CudaBuf::from_slice(ctx, &attn_norm_w).unwrap(),
                    attn_norm_b: CudaBuf::from_slice(ctx, &attn_norm_b).unwrap(),
                    ffn_norm_w: CudaBuf::from_slice(ctx, &ffn_norm_w).unwrap(),
                    ffn_norm_b: CudaBuf::from_slice(ctx, &ffn_norm_b).unwrap(),
                    x_r: CudaBuf::from_slice(ctx, &x_r).unwrap(),
                    x_w: CudaBuf::from_slice(ctx, &x_w).unwrap(),
                    x_k: CudaBuf::from_slice(ctx, &x_k).unwrap(),
                    x_v: CudaBuf::from_slice(ctx, &x_v).unwrap(),
                    x_a: CudaBuf::from_slice(ctx, &x_a).unwrap(),
                    x_g: CudaBuf::from_slice(ctx, &x_g).unwrap(),
                    r_proj: CudaBuf::from_slice_u16(ctx, &r_proj).unwrap(),
                    k_proj: CudaBuf::from_slice_u16(ctx, &k_proj).unwrap(),
                    v_proj: CudaBuf::from_slice_u16(ctx, &v_proj).unwrap(),
                    o_proj: CudaBuf::from_slice_u16(ctx, &o_proj).unwrap(),
                    w_lora0: CudaBuf::from_slice_u16(ctx, &w_lora0).unwrap(),
                    w_lora2: CudaBuf::from_slice_u16(ctx, &w_lora2).unwrap(),
                    w_lora2_b: CudaBuf::from_slice(ctx, &w_lora2_b).unwrap(),
                    a_lora0: CudaBuf::from_slice_u16(ctx, &a_lora0).unwrap(),
                    a_lora2: CudaBuf::from_slice_u16(ctx, &a_lora2).unwrap(),
                    a_lora2_b: CudaBuf::from_slice(ctx, &a_lora2_b).unwrap(),
                    v_lora0: v_lora0.as_deref().map(|v| CudaBuf::from_slice_u16(ctx, v).unwrap()),
                    v_lora2: v_lora2.as_deref().map(|v| CudaBuf::from_slice_u16(ctx, v).unwrap()),
                    v_lora2_b: v_lora2_b.as_deref().map(|v| CudaBuf::from_slice(ctx, v).unwrap()),
                    g_lora0: CudaBuf::from_slice_u16(ctx, &g_lora0).unwrap(),
                    g_lora2: CudaBuf::from_slice_u16(ctx, &g_lora2).unwrap(),
                    k_k: CudaBuf::from_slice(ctx, &k_k).unwrap(),
                    k_a: CudaBuf::from_slice(ctx, &k_a).unwrap(),
                    r_k: CudaBuf::from_slice(ctx, &r_k).unwrap(),
                    g_norm_w: CudaBuf::from_slice(ctx, &g_norm_w).unwrap(),
                    g_norm_b: CudaBuf::from_slice(ctx, &g_norm_b).unwrap(),
                    ffn_x_k: CudaBuf::from_slice(ctx, &ffn_x_k).unwrap(),
                    ffn_key: CudaBuf::from_slice_u16(ctx, &ffn_key).unwrap(),
                    ffn_val: CudaBuf::from_slice_u16(ctx, &ffn_val).unwrap(),
                    extra_ffn_experts: Vec::new(),
                });
            } else {
                cpu_layers.as_mut().unwrap().push(CpuG1jLayer {
                    pre_norm_w,
                    pre_norm_b,
                    attn_norm_w,
                    attn_norm_b,
                    ffn_norm_w,
                    ffn_norm_b,
                    x_r,
                    x_w,
                    x_k,
                    x_v,
                    x_a,
                    x_g,
                    r_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                    w_lora0,
                    w_lora2,
                    w_lora2_b,
                    a_lora0,
                    a_lora2,
                    a_lora2_b,
                    v_lora0,
                    v_lora2,
                    v_lora2_b,
                    g_lora0,
                    g_lora2,
                    k_k,
                    k_a,
                    r_k,
                    g_norm_w,
                    g_norm_b,
                    ffn_x_k,
                    ffn_key,
                    ffn_val,
                    extra_ffn_experts: Vec::new(),
                });
            }
        }

        if let Some(ctx) = engine.cuda_context() {
            ResidentRwkv7G1jModel {
                config: config.clone(),
                engine: engine.clone(),
                embeddings_bf16: Vec::new(),
                final_norm_w: final_norm_w.clone(),
                final_norm_b: final_norm_b.clone(),
                cpu_layers: None,
                gpu_embed_bf16: Some(CudaBuf::from_slice_u16(ctx, &embeddings_bf16).unwrap()),
                gpu_layers,
                gpu_final_norm_w: Some(CudaBuf::from_slice(ctx, &final_norm_w).unwrap()),
                gpu_final_norm_b: Some(CudaBuf::from_slice(ctx, &final_norm_b).unwrap()),
                gpu_lm_head_bf16: Some(CudaBuf::from_slice_u16(ctx, &lm_head_bf16).unwrap()),
                cpu_lm_head_bf16: None,
                d_lm_hidden: Some(CudaBuf::alloc(ctx, c).unwrap()),
                d_logits: Some(CudaBuf::alloc(ctx, vocab_size).unwrap()),
                d_argmax_ids: Some(CudaBuf::alloc_u32(ctx, 16).unwrap()),
                scratch: Some(GpuG1jScratch::new(ctx, &config, 64).unwrap()),
                lora_fold_audit: LoraFoldAudit::default(),
                base_layer_count: num_layers,
                inserted_layer_indices: Vec::new(),
                last_single_step_rows: 1,
                last_cpu_pre_norm_hidden: Vec::new(),
                last_cpu_post_norm_hidden: Vec::new(),
                has_pre_expert_norm: false,
                last_cpu_pre_expert_norm: Vec::new(),
                last_cpu_batch_post_norm_hidden: Vec::new(),
                active_cpu_batch_slot: None,
            }
        } else {
            ResidentRwkv7G1jModel {
                config,
                engine: engine.clone(),
                embeddings_bf16,
                final_norm_w,
                final_norm_b,
                cpu_layers,
                gpu_embed_bf16: None,
                gpu_layers: None,
                gpu_final_norm_w: None,
                gpu_final_norm_b: None,
                gpu_lm_head_bf16: None,
                cpu_lm_head_bf16: Some(lm_head_bf16),
                d_lm_hidden: None,
                d_logits: None,
                d_argmax_ids: None,
                scratch: None,
                lora_fold_audit: LoraFoldAudit::default(),
                base_layer_count: num_layers,
                inserted_layer_indices: Vec::new(),
                last_single_step_rows: 1,
                last_cpu_pre_norm_hidden: Vec::new(),
                last_cpu_post_norm_hidden: Vec::new(),
                has_pre_expert_norm: false,
                last_cpu_pre_expert_norm: Vec::new(),
                last_cpu_batch_post_norm_hidden: Vec::new(),
                active_cpu_batch_slot: None,
            }
        }
    }

    fn synthetic_qwen3(
        engine: &SwarmGpuEngine,
        num_layers: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        vocab_size: usize,
    ) -> ResidentQwen3Encoder {
        let d_model = num_heads * head_dim;
        let q_dim = num_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;
        let inter = d_model * 2;
        let config = Qwen3EncoderConfig {
            vocab_size,
            d_model,
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            intermediate_dim: inter,
            eps: 1e-6,
            rope_theta: 1_000_000.0,
        };
        let tokenizer = Qwen3Tokenizer::from_json_str(
            r#"{"model":{"vocab":{"a":0,"b":1,"c":2,"d":3},"merges":[]}}"#,
        )
        .unwrap();

        let embed_tokens_bf16 = det_bf16_vec(vocab_size * d_model, 501, 0.25);
        let lm_head_bf16 = det_bf16_vec(vocab_size * d_model, 602, 0.2);
        let final_norm = vec![1.0_f32; d_model];

        let use_gpu = engine.cuda_context().is_some() && engine.cublas().is_some();
        let mut cpu_layers = if use_gpu { None } else { Some(Vec::new()) };
        let mut gpu_layers = if use_gpu { Some(Vec::new()) } else { None };

        for l in 0..num_layers {
            let s = 3000 + (l as u64) * 50;
            let input_layernorm = vec![1.0_f32; d_model];
            let q_proj = det_bf16_vec(q_dim * d_model, s + 1, 0.08);
            let k_proj = det_bf16_vec(kv_dim * d_model, s + 2, 0.08);
            let v_proj = det_bf16_vec(kv_dim * d_model, s + 3, 0.08);
            let o_proj = det_bf16_vec(d_model * q_dim, s + 4, 0.08);
            let q_norm = vec![1.0_f32; head_dim];
            let k_norm = vec![1.0_f32; head_dim];
            let post_attention_layernorm = vec![1.0_f32; d_model];
            let gate_proj = det_bf16_vec(inter * d_model, s + 5, 0.08);
            let up_proj = det_bf16_vec(inter * d_model, s + 6, 0.08);
            let down_proj = det_bf16_vec(d_model * inter, s + 7, 0.08);

            if let Some(ctx) = engine.cuda_context() {
                let mut qkv_proj = Vec::with_capacity(q_proj.len() + k_proj.len() + v_proj.len());
                qkv_proj.extend_from_slice(&q_proj);
                qkv_proj.extend_from_slice(&k_proj);
                qkv_proj.extend_from_slice(&v_proj);
                let mut gate_up_proj = Vec::with_capacity(gate_proj.len() + up_proj.len());
                gate_up_proj.extend_from_slice(&gate_proj);
                gate_up_proj.extend_from_slice(&up_proj);
                gpu_layers.as_mut().unwrap().push(GpuQwen3EncLayer {
                    input_layernorm: CudaBuf::from_slice(ctx, &input_layernorm).unwrap(),
                    qkv_proj: CudaBuf::from_slice_u16(ctx, &qkv_proj).unwrap(),
                    o_proj: CudaBuf::from_slice_u16(ctx, &o_proj).unwrap(),
                    q_norm: CudaBuf::from_slice(ctx, &q_norm).unwrap(),
                    k_norm: CudaBuf::from_slice(ctx, &k_norm).unwrap(),
                    post_attention_layernorm: CudaBuf::from_slice(ctx, &post_attention_layernorm)
                        .unwrap(),
                    gate_up_proj: CudaBuf::from_slice_u16(ctx, &gate_up_proj).unwrap(),
                    down_proj: CudaBuf::from_slice_u16(ctx, &down_proj).unwrap(),
                });
            } else {
                cpu_layers.as_mut().unwrap().push(CpuQwen3Layer {
                    input_layernorm,
                    q_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                    q_norm,
                    k_norm,
                    post_attention_layernorm,
                    gate_proj,
                    up_proj,
                    down_proj,
                });
            }
        }

        if let Some(ctx) = engine.cuda_context() {
            ResidentQwen3Encoder {
                config: config.clone(),
                tokenizer,
                engine: engine.clone(),
                embed_tokens_bf16: Vec::new(),
                final_norm: final_norm.clone(),
                cpu_layers: None,
                gpu_embed_bf16: Some(CudaBuf::from_slice_u16(ctx, &embed_tokens_bf16).unwrap()),
                gpu_layers,
                gpu_final_norm: Some(CudaBuf::from_slice(ctx, &final_norm).unwrap()),
                scratch: Some(GpuQwen3EncScratch::new(ctx, &config, 256, 16).unwrap()),
                gpu_lm_head_bf16: Some(CudaBuf::from_slice_u16(ctx, &lm_head_bf16).unwrap()),
                cpu_lm_head_bf16: None,
                d_logits: Some(CudaBuf::alloc(ctx, vocab_size).unwrap()),
                d_argmax_ids: Some(CudaBuf::alloc_u32(ctx, 16).unwrap()),
            }
        } else {
            ResidentQwen3Encoder {
                config,
                tokenizer,
                engine: engine.clone(),
                embed_tokens_bf16,
                final_norm,
                cpu_layers,
                gpu_embed_bf16: None,
                gpu_layers: None,
                gpu_final_norm: None,
                scratch: None,
                gpu_lm_head_bf16: None,
                cpu_lm_head_bf16: Some(lm_head_bf16),
                d_logits: None,
                d_argmax_ids: None,
            }
        }
    }

    #[test]
    fn test_rwkv7_g1j_gpu_resident_and_batch_parity_hd64() {
        let engine = SwarmGpuEngine::new(BackendMode::Auto).unwrap();
        let mut model = synthetic_rwkv7_g1j(&engine, 2, 2, 64, 64);

        let prompts: Vec<Vec<u32>> = vec![
            vec![1, 5, 9],
            vec![2, 6, 10, 14, 18],
            vec![3, 7],
            vec![4, 8, 12, 16, 20, 24, 28],
            vec![11, 22, 33, 44],
            vec![15, 25, 35, 45, 55, 5],
            vec![7, 13, 19],
            vec![31, 32, 33, 34, 35, 36, 37, 38],
        ];
        let max_new = 8usize;

        // 1. Legacy B=1 reference (per prompt)
        let mut legacy_gens = Vec::new();
        let mut legacy_step_logits: Vec<Vec<Vec<f32>>> = Vec::new();
        let mut legacy_final_states = Vec::new();
        for p in &prompts {
            let mut st = model.zero_state();
            let mut logits = model.forward_last_logits_step(&mut st, p).unwrap();
            let mut gen_toks = Vec::new();
            let mut step_ls = vec![logits.clone()];
            for step in 0..max_new {
                let tok = argmax_slice_f32(&logits);
                gen_toks.push(tok);
                if step + 1 < max_new {
                    logits = model.forward_last_logits_step(&mut st, &[tok]).unwrap();
                    step_ls.push(logits.clone());
                }
            }
            legacy_gens.push(gen_toks);
            legacy_step_logits.push(step_ls);
            legacy_final_states.push(st);
        }

        // 2. B=1 GPU-resident generate_greedy parity
        let single_gen = model.generate_greedy(&prompts[0], max_new, &[]).unwrap();
        assert_eq!(single_gen, legacy_gens[0], "B=1 GPU-resident greedy mismatch");

        // 3. B=8 GPU-resident step-by-step logit parity + state download roundtrip
        let mut batch_state = model.alloc_gpu_batch_state(prompts.len()).unwrap();
        let mut cur_toks = Vec::with_capacity(prompts.len());
        for (slot, p) in prompts.iter().enumerate() {
            let logits = model.prefill_gpu_state_slot(&mut batch_state, slot, p).unwrap();
            let diff = max_abs_diff(&logits, &legacy_step_logits[slot][0]);
            assert!(diff <= 1e-3, "slot {slot} prefill logit diff = {diff}");
            cur_toks.push(argmax_slice_f32(&logits));
        }
        for step in 1..max_new {
            let step_logits = model
                .forward_last_logits_batch_step(&mut batch_state, &cur_toks)
                .unwrap();
            for (slot, (slot_logits, ref_steps)) in step_logits
                .iter()
                .zip(legacy_step_logits.iter())
                .enumerate()
            {
                let diff = max_abs_diff(slot_logits, &ref_steps[step]);
                assert!(
                    diff <= 1e-3,
                    "slot {slot} step {step} batched logit diff = {diff}"
                );
                cur_toks[slot] = argmax_slice_f32(slot_logits);
            }
        }
        let downloaded = model.download_state_from_batch_slot(&batch_state, 3).unwrap();
        assert!(
            max_abs_diff(&downloaded.wkv[0], &legacy_final_states[3].wkv[0]) <= 1e-4,
            "state download mismatch"
        );

        // 4. B=8 generate_greedy_batch exact token match (including stop_ids)
        let batch_gens = model.generate_greedy_batch(&prompts, max_new, &[]).unwrap();
        assert_eq!(batch_gens, legacy_gens, "B=8 generate_greedy_batch mismatch");

        let stop_tok = legacy_gens[1][2];
        let expected_stop_idx = legacy_gens[1]
            .iter()
            .position(|&t| t == stop_tok)
            .unwrap();
        let stopped_gens = model
            .generate_greedy_batch(&prompts, max_new, &[stop_tok])
            .unwrap();
        assert_eq!(stopped_gens[1], legacy_gens[1][..expected_stop_idx]);
    }

    #[test]
    fn test_qwen3_kv_cache_and_batch_parity() {
        let engine = SwarmGpuEngine::new(BackendMode::Auto).unwrap();
        let mut model = synthetic_qwen3(&engine, 2, 4, 2, 128, 64);

        // 1. Short-prompt exact F32 parity: legacy B=1 no-cache vs B=1 KV-cache (both m <= 8)
        let short_prompt = vec![1u32, 4, 7];
        let mut short_ids = short_prompt.clone();
        let mut short_cache = model.alloc_kv_cache(1, 8).unwrap();
        let mut kv_logits = model
            .prefill_kv_cache_batch_logits(&mut short_cache, std::slice::from_ref(&short_prompt))
            .unwrap()
            .pop()
            .unwrap();
        for step in 0..5 {
            let ref_logits = model.forward_last_logits(&short_ids).unwrap();
            let diff = max_abs_diff(&kv_logits, &ref_logits);
            assert!(
                diff <= 1e-3,
                "Qwen3 B=1 short-seq KV vs no-cache step {step} diff = {diff}"
            );
            let tok = argmax_slice_f32(&ref_logits);
            assert_eq!(argmax_slice_f32(&kv_logits), tok);
            short_ids.push(tok);
            if step + 1 < 5 {
                kv_logits = model
                    .forward_last_logits_kv_batch_step(&mut short_cache, &[tok])
                    .unwrap()
                    .pop()
                    .unwrap();
            }
        }

        // 2. Variable-length B=8 parity (prompt lens >= 9 so B=1 and B=8 prefill both use Tensor Core GEMM)
        let prompts: Vec<Vec<u32>> = vec![
            vec![1, 4, 7, 10, 13, 16, 19, 22, 25],
            vec![2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35],
            vec![3, 6, 9, 12, 15, 18, 21, 24, 27, 30],
            vec![9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22],
            vec![20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30],
            vec![30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42],
            vec![40, 41, 42, 43, 44, 45, 46, 47, 48],
            vec![50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 1],
        ];
        let max_new = 8usize;

        // B=1 KV-cached reference per prompt (exact same precision regime as B=8)
        let mut b1_kv_gens = Vec::new();
        let mut b1_kv_step_logits: Vec<Vec<Vec<f32>>> = Vec::new();
        for p in &prompts {
            let mut c1 = model.alloc_kv_cache(1, p.len() + max_new).unwrap();
            let mut logits = model
                .prefill_kv_cache_batch_logits(&mut c1, std::slice::from_ref(p))
                .unwrap()
                .pop()
                .unwrap();
            let mut gen_toks = Vec::new();
            let mut step_ls = vec![logits.clone()];
            for step in 0..max_new {
                let tok = argmax_slice_f32(&logits);
                gen_toks.push(tok);
                if step + 1 < max_new {
                    logits = model
                        .forward_last_logits_kv_batch_step(&mut c1, &[tok])
                        .unwrap()
                        .pop()
                        .unwrap();
                    step_ls.push(logits.clone());
                }
            }
            b1_kv_gens.push(gen_toks);
            b1_kv_step_logits.push(step_ls);
        }

        // B=8 KV-cached prefill + incremental decode logit parity vs B=1 KV-cached
        let max_seq = prompts.iter().map(Vec::len).max().unwrap() + max_new;
        let mut cache = model.alloc_kv_cache(prompts.len(), max_seq).unwrap();
        let prefill_logits = model
            .prefill_kv_cache_batch_logits(&mut cache, &prompts)
            .unwrap();
        let mut cur_toks = Vec::with_capacity(prompts.len());
        for (slot, (slot_logits, ref_steps)) in prefill_logits
            .iter()
            .zip(b1_kv_step_logits.iter())
            .enumerate()
        {
            let cos = crate::cpu_ref::cosine_similarity(slot_logits, &ref_steps[0]);
            assert!(cos >= 0.9999, "Qwen3 prefill slot {slot} cos = {cos}");
            assert_eq!(
                argmax_slice_f32(slot_logits),
                argmax_slice_f32(&ref_steps[0]),
                "Qwen3 prefill slot {slot} argmax mismatch"
            );
            cur_toks.push(argmax_slice_f32(slot_logits));
        }
        for step in 1..max_new {
            let step_logits = model
                .forward_last_logits_kv_batch_step(&mut cache, &cur_toks)
                .unwrap();
            for (slot, (slot_logits, ref_steps)) in step_logits
                .iter()
                .zip(b1_kv_step_logits.iter())
                .enumerate()
            {
                let cos = crate::cpu_ref::cosine_similarity(slot_logits, &ref_steps[step]);
                assert!(
                    cos >= 0.9999,
                    "Qwen3 KV decode slot {slot} step {step} cos = {cos}"
                );
                assert_eq!(
                    argmax_slice_f32(slot_logits),
                    argmax_slice_f32(&ref_steps[step]),
                    "Qwen3 KV decode slot {slot} step {step} argmax mismatch"
                );
                cur_toks[slot] = argmax_slice_f32(slot_logits);
            }
        }

        // 3. B=1 and B=8 generate_greedy_ids_batch exact token match
        let b1_gen = model
            .generate_greedy_ids_batch(&prompts[..1], max_new, &[])
            .unwrap();
        assert_eq!(b1_gen[0], b1_kv_gens[0], "Qwen3 B=1 KV greedy mismatch");

        let b8_gens = model
            .generate_greedy_ids_batch(&prompts, max_new, &[])
            .unwrap();
        assert_eq!(b8_gens, b1_kv_gens, "Qwen3 B=8 KV greedy mismatch");

        let stop_tok = b1_kv_gens[2][3];
        let expected_stop_idx = b1_kv_gens[2]
            .iter()
            .position(|&t| t == stop_tok)
            .unwrap();
        let stopped = model
            .generate_greedy_ids_batch(&prompts, max_new, &[stop_tok])
            .unwrap();
        assert_eq!(stopped[2], b1_kv_gens[2][..expected_stop_idx]);
    }

    #[test]
    fn test_rwkv7_g1j_growth_exact_zero_birth_drift() {
        let engine = SwarmGpuEngine::new(BackendMode::Auto).unwrap();
        let mut model = synthetic_rwkv7_g1j(&engine, 2, 2, 64, 64);
        let base_params = model.base_param_count();
        assert_eq!(model.total_param_count(), base_params);
        assert_eq!(model.grown_param_count(), 0);

        let prompt = vec![1u32, 7, 13, 19, 25, 31, 3, 9, 15, 21, 27, 33];
        let next_tok = 9u32;

        // Baseline logits on 2-layer model (both host-state and GPU-resident batch-state paths)
        let mut base_host_state = model.zero_state();
        let base_prefill = model
            .forward_last_logits_step(&mut base_host_state, &prompt)
            .unwrap();
        let base_step = model
            .forward_last_logits_step(&mut base_host_state, &[next_tok])
            .unwrap();

        let mut batch_state = model.alloc_gpu_batch_state(2).unwrap();
        let base_slot0_prefill = model
            .prefill_gpu_state_slot(&mut batch_state, 0, &prompt)
            .unwrap();
        let base_slot1_prefill = model
            .prefill_gpu_state_slot(&mut batch_state, 1, &[2, 4, 6, 8])
            .unwrap();

        // Operator (a): Spawn sparse channel_mix expert on layer 1 (E -> E+1)
        let exp_idx = model.spawn_channel_mix_expert(1, 32, 20261128).unwrap();
        assert_eq!(exp_idx, 0);
        assert_eq!(model.total_spawned_experts(), 1);
        assert!(model.grown_param_count() > 0);
        assert_eq!(model.expert_val_frobenius_norm(1, 0).unwrap(), 0.0);

        // Verify bit-for-bit 0.0 birth drift after expert spawn
        let mut st_exp = model.zero_state();
        let exp_prefill = model.forward_last_logits_step(&mut st_exp, &prompt).unwrap();
        let exp_step = model
            .forward_last_logits_step(&mut st_exp, &[next_tok])
            .unwrap();
        assert_eq!(
            max_abs_diff(&base_prefill, &exp_prefill),
            0.0,
            "sparse expert spawn must have exact 0.0 prefill logit drift"
        );
        assert_eq!(
            max_abs_diff(&base_step, &exp_step),
            0.0,
            "sparse expert spawn must have exact 0.0 decode logit drift"
        );

        // Operator (b): Insert two identity layers (2 -> 4 layers, at indices 1 and 3)
        // Reject index 0 (protects pre_norm & v_first)
        assert!(model.insert_identity_layer(0).is_err());
        model.insert_identity_layer(1).unwrap();
        model
            .extend_gpu_batch_state_insert_layer(&mut batch_state, 1)
            .unwrap();
        base_host_state.insert_zero_layer(1).unwrap();

        model.insert_identity_layer(3).unwrap();
        model
            .extend_gpu_batch_state_insert_layer(&mut batch_state, 3)
            .unwrap();
        base_host_state.insert_zero_layer(3).unwrap();
        assert_eq!(model.num_layers(), 4);
        assert_eq!(model.inserted_layer_indices(), &[1, 3]);
        assert!(model.grown_param_count() > 0);

        // Also spawn a sparse expert on the newly inserted top layer (index 3)
        model.spawn_channel_mix_expert(3, 32, 20261129).unwrap();
        assert_eq!(model.total_spawned_experts(), 2);

        // Verify bit-for-bit 0.0 birth drift on 4-layer + 2-expert grown model!
        let mut grown_host_state = model.zero_state();
        let grown_prefill = model
            .forward_last_logits_step(&mut grown_host_state, &prompt)
            .unwrap();
        let grown_step = model
            .forward_last_logits_step(&mut grown_host_state, &[next_tok])
            .unwrap();
        assert_eq!(
            max_abs_diff(&base_prefill, &grown_prefill),
            0.0,
            "2->4 identity layer + expert growth must have exact 0.0 prefill logit drift"
        );
        assert_eq!(
            max_abs_diff(&base_step, &grown_step),
            0.0,
            "2->4 identity layer + expert growth must have exact 0.0 decode logit drift"
        );

        // Verify extended live GPU batch_state preserves exact 0.0 drift on subsequent batched decode!
        let grown_batch_step = model
            .forward_last_logits_batch_step(&mut batch_state, &[next_tok, 5])
            .unwrap();
        assert_eq!(
            max_abs_diff(&base_step, &grown_batch_step[0]),
            0.0,
            "extended GPU batch_state must match base decode with exact 0.0 drift"
        );
        assert_eq!(base_slot0_prefill.len(), 64);
        assert_eq!(base_slot1_prefill.len(), 64);

        // Verify activating the top spawned expert with non-zero val_bf16 genuinely changes logits!
        let c = model.config.hidden_size;
        let router_w = vec![0.1_f32; c];
        let nonzero_val: Vec<u16> = (0..c)
            .flat_map(|o| {
                let sign = if o % 2 == 0 { 0.5_f32 } else { -0.5_f32 };
                (0..32).map(move |_| f32_to_bf16_rne(sign))
            })
            .collect();
        model
            .update_channel_mix_expert(3, 0, &router_w, 1.0, None, &nonzero_val)
            .unwrap();
        assert!(model.expert_val_frobenius_norm(3, 0).unwrap() > 1.0);
        let mut active_state = model.zero_state();
        let active_prefill = model
            .forward_last_logits_step(&mut active_state, &prompt)
            .unwrap();
        let active_diff = max_abs_diff(&base_prefill, &active_prefill);
        assert!(
            active_diff > 1e-3,
            "activating non-zero spawned expert must change logits (got diff={active_diff}, is_cuda={})",
            model.is_cuda()
        );
    }

    #[test]
    fn test_rwkv7_g1j_prompt_locked_expert_gate_constant_modulation() {
        let engine = SwarmGpuEngine::new(BackendMode::Auto).unwrap();
        let mut model = synthetic_rwkv7_g1j(&engine, 2, 2, 64, 64);
        let c = model.config.hidden_size;

        // Grow top identity layer (index 2) and spawn E=2 sparse experts on it.
        model.insert_identity_layer(2).unwrap();
        let exp_a = model.spawn_channel_mix_expert(2, 32, 2026112801).unwrap();
        let exp_b = model.spawn_channel_mix_expert(2, 32, 2026112802).unwrap();

        let prompt0: Vec<u32> = vec![1, 5, 11, 17, 23];
        let prompt1: Vec<u32> = vec![3, 9, 14, 29, 31];
        let gen_toks: Vec<u32> = vec![7, 13, 19, 27];

        // 1. Capture zero-expert baseline logits across prefill + 4 decode steps.
        let mut base_bs = model.alloc_gpu_batch_state(1).unwrap();
        let base_prefill = model
            .prefill_gpu_state_slot(&mut base_bs, 0, &prompt0)
            .unwrap();
        let mut base_steps = Vec::new();
        for &tok in &gen_toks {
            base_steps.push(model.forward_last_logits_gpu_step(&mut base_bs, tok).unwrap());
        }

        // Populate both experts with distinct non-zero val_bf16 weights and aggressive routers.
        let val_a: Vec<u16> = (0..c)
            .flat_map(|o| {
                let v = if o % 2 == 0 { 0.4_f32 } else { -0.3_f32 };
                (0..32).map(move |_| f32_to_bf16_rne(v))
            })
            .collect();
        let val_b: Vec<u16> = (0..c)
            .flat_map(|o| {
                let v = if o % 3 == 0 { -0.5_f32 } else { 0.25_f32 };
                (0..32).map(move |_| f32_to_bf16_rne(v))
            })
            .collect();
        let rw_pos = vec![1.5_f32; c];
        let rw_neg = vec![-1.5_f32; c];
        model
            .update_channel_mix_expert(2, exp_a, &rw_pos, 3.0, None, &val_a)
            .unwrap();
        model
            .update_channel_mix_expert(2, exp_b, &rw_pos, 3.0, None, &val_b)
            .unwrap();

        // 2. Locking BOTH experts to Some(0.0) must match zero-expert baseline bit-for-bit!
        model.set_expert_locked_gate(2, exp_a, Some(0.0)).unwrap();
        model.set_expert_locked_gate(2, exp_b, Some(0.0)).unwrap();
        assert_eq!(model.expert_locked_gate(2, exp_a).unwrap(), Some(0.0));
        let mut zero_bs = model.alloc_gpu_batch_state(1).unwrap();
        let zero_prefill = model
            .prefill_gpu_state_slot(&mut zero_bs, 0, &prompt0)
            .unwrap();
        assert_eq!(
            max_abs_diff(&base_prefill, &zero_prefill),
            0.0,
            "locked_gate=0.0 must reproduce exact zero-expert prefill logits"
        );
        for (i, &tok) in gen_toks.iter().enumerate() {
            let logits = model.forward_last_logits_gpu_step(&mut zero_bs, tok).unwrap();
            assert_eq!(
                max_abs_diff(&base_steps[i], &logits),
                0.0,
                "locked_gate=0.0 must reproduce exact zero-expert decode logits at step {i}"
            );
        }

        // 3. Locking (g_A=0.73, g_B=0.11) must produce IDENTICAL multi-step decode logits
        // regardless of violently flipping router_w (+1.5/+3.0 vs -1.5/-3.0), proving router
        // re-evaluation is completely bypassed during locked autoregressive generation!
        model.set_expert_locked_gate(2, exp_a, Some(0.73)).unwrap();
        model.set_expert_locked_gate(2, exp_b, Some(0.11)).unwrap();
        let mut lock_bs_pos = model.alloc_gpu_batch_state(1).unwrap();
        let _ = model
            .prefill_gpu_state_slot(&mut lock_bs_pos, 0, &prompt0)
            .unwrap();
        let pre_norm = model.last_pre_expert_norm().unwrap();
        assert_eq!(pre_norm.len(), c);
        let mut locked_steps_pos = Vec::new();
        for &tok in &gen_toks {
            locked_steps_pos.push(
                model
                    .forward_last_logits_gpu_step(&mut lock_bs_pos, tok)
                    .unwrap(),
            );
        }

        // Flip routers aggressively; locked gates must remain completely invariant!
        model
            .update_channel_mix_expert(2, exp_a, &rw_neg, -8.0, None, &val_a)
            .unwrap();
        model
            .update_channel_mix_expert(2, exp_b, &rw_neg, -8.0, None, &val_b)
            .unwrap();
        let mut lock_bs_neg = model.alloc_gpu_batch_state(1).unwrap();
        let _ = model
            .prefill_gpu_state_slot(&mut lock_bs_neg, 0, &prompt0)
            .unwrap();
        for (i, &tok) in gen_toks.iter().enumerate() {
            let logits = model
                .forward_last_logits_gpu_step(&mut lock_bs_neg, tok)
                .unwrap();
            assert_eq!(
                max_abs_diff(&locked_steps_pos[i], &logits),
                0.0,
                "locked_gate modulation must be exact constant across step {i} despite flipped router"
            );
            assert!(
                max_abs_diff(&base_steps[i], &logits) > 1e-3,
                "non-zero locked gate must actively modulate decode logits at step {i}"
            );
        }

        // 4. Verify batched per-slot locked gates match B=1 scalar locked gates!
        // Compute reference B=1 logits for prompt1 with (g_A=0.0, g_B=0.62).
        model.set_expert_locked_gate(2, exp_a, Some(0.0)).unwrap();
        model.set_expert_locked_gate(2, exp_b, Some(0.62)).unwrap();
        let mut ref1_bs = model.alloc_gpu_batch_state(1).unwrap();
        let _ = model
            .prefill_gpu_state_slot(&mut ref1_bs, 0, &prompt1)
            .unwrap();
        let mut ref1_steps = Vec::new();
        for &tok in &gen_toks {
            ref1_steps.push(model.forward_last_logits_gpu_step(&mut ref1_bs, tok).unwrap());
        }

        // Run B=2 batch with slot0=(0.73, 0.11) and slot1=(0.0, 0.62).
        model.clear_all_expert_locked_gates();
        let mut batch_bs = model.alloc_gpu_batch_state(2).unwrap();
        let _ = model
            .prefill_gpu_state_slot(&mut batch_bs, 0, &prompt0)
            .unwrap();
        let _ = model
            .prefill_gpu_state_slot(&mut batch_bs, 1, &prompt1)
            .unwrap();
        model
            .set_expert_locked_batch_gates(2, exp_a, Some(&[0.73, 0.0]))
            .unwrap();
        model
            .set_expert_locked_batch_gates(2, exp_b, Some(&[0.11, 0.62]))
            .unwrap();
        for (i, &tok) in gen_toks.iter().enumerate() {
            let batch_logits = model
                .forward_last_logits_batch_step(&mut batch_bs, &[tok, tok])
                .unwrap();
            let batch_h = model.last_batch_post_norm_hidden(2).unwrap();
            assert_eq!(batch_h.len(), 2 * c);
            assert!(
                max_abs_diff(&locked_steps_pos[i], &batch_logits[0]) < 1e-5,
                "batch slot 0 locked gate mismatch at step {i}"
            );
            assert!(
                max_abs_diff(&ref1_steps[i], &batch_logits[1]) < 1e-5,
                "batch slot 1 locked gate mismatch at step {i}"
            );
        }

        // 5. Clearing locked gates restores dynamic router behavior (differs from locked).
        model.clear_all_expert_locked_gates();
        assert_eq!(model.expert_locked_gate(2, exp_a).unwrap(), None);
        let mut dyn_bs = model.alloc_gpu_batch_state(1).unwrap();
        let _ = model
            .prefill_gpu_state_slot(&mut dyn_bs, 0, &prompt0)
            .unwrap();
        let dyn_step0 = model
            .forward_last_logits_gpu_step(&mut dyn_bs, gen_toks[0])
            .unwrap();
        assert!(
            max_abs_diff(&locked_steps_pos[0], &dyn_step0) > 1e-3,
            "clearing locked gates must restore dynamic routing"
        );
    }

    #[test]
    fn test_rwkv7_g1j_inert_lora_detection_issue_149() {
        let dir = std::env::temp_dir().join(format!(
            "swarm_cuda_lora_149_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&dir);

        let write_lora_file = |path: &Path, b_val: f32| {
            let a_data = vec![0.5_f32; 4 * 8];
            let b_data = vec![b_val; 8 * 4];
            let a_bytes = a_data.len() * 4;
            let b_bytes = b_data.len() * 4;
            let header = serde_json::json!({
                "layers.0.attn.r_proj.a": {
                    "dtype": "F32",
                    "shape": [4, 8],
                    "data_offsets": [0, a_bytes]
                },
                "layers.0.attn.r_proj.b": {
                    "dtype": "F32",
                    "shape": [8, 4],
                    "data_offsets": [a_bytes, a_bytes + b_bytes]
                }
            })
            .to_string();
            let hb = header.as_bytes();
            let mut out = Vec::with_capacity(8 + hb.len() + a_bytes + b_bytes);
            out.extend_from_slice(&(hb.len() as u64).to_le_bytes());
            out.extend_from_slice(hb);
            for v in a_data {
                out.extend_from_slice(&v.to_le_bytes());
            }
            for v in b_data {
                out.extend_from_slice(&v.to_le_bytes());
            }
            std::fs::write(path, out).unwrap();
        };

        let inert_path = dir.join("inert_lora.safetensors");
        write_lora_file(&inert_path, 0.0);
        let inert_audit = audit_lora_safetensors(&inert_path).unwrap();
        assert!(inert_audit.lora_present);
        assert!(inert_audit.lora_is_inert);
        assert_eq!(inert_audit.total_pairs_found, 1);
        assert_eq!(inert_audit.inert_zero_b_pairs, 1);
        assert_eq!(inert_audit.folded_nonzero_pairs, 0);
        assert_eq!(inert_audit.max_b_frobenius_norm, 0.0);

        let active_path = dir.join("active_lora.safetensors");
        write_lora_file(&active_path, 0.25);
        let active_audit = audit_lora_safetensors(&active_path).unwrap();
        assert!(active_audit.lora_present);
        assert!(!active_audit.lora_is_inert);
        assert_eq!(active_audit.total_pairs_found, 1);
        assert_eq!(active_audit.inert_zero_b_pairs, 0);
        assert_eq!(active_audit.folded_nonzero_pairs, 1);
        assert!(active_audit.max_b_frobenius_norm > 1.0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_ingest_soft_embeddings_bit_exact_parity_with_discrete_tokens() {
        let engine = SwarmGpuEngine::new(BackendMode::Auto).unwrap();
        let mut model = synthetic_rwkv7_g1j(&engine, 3, 2, 32, 64);

        let prefix = [1u32, 7, 13];
        let injected = [4u32, 19, 25, 42];
        let query = [9u32, 31];

        // 1. Standard discrete token path.
        let mut state_tok = model.zero_state();
        model.ingest_tokens(&mut state_tok, &prefix).unwrap();
        model.ingest_tokens(&mut state_tok, &injected).unwrap();
        let logits_tok = model
            .forward_last_logits_step(&mut state_tok, &query)
            .unwrap();

        // 2. Continuous Layer-0 soft-embedding injection path using exact native embeddings.
        let soft_embeds = model.embed_tokens_f32(&injected).unwrap();
        assert_eq!(soft_embeds.len(), injected.len() * model.config.hidden_size);
        let mean_norm = model.mean_embedding_norm(32).unwrap();
        assert!(mean_norm > 0.0 && mean_norm.is_finite());

        let mut state_soft = model.zero_state();
        model.ingest_tokens(&mut state_soft, &prefix).unwrap();
        let soft_hidden = model
            .ingest_soft_embeddings(&soft_embeds, injected.len(), &mut state_soft)
            .unwrap();
        assert_eq!(soft_hidden.len(), injected.len() * model.config.hidden_size);
        let logits_soft = model
            .forward_last_logits_step(&mut state_soft, &query)
            .unwrap();

        let logits_diff = max_abs_diff(&logits_tok, &logits_soft);
        assert!(
            logits_diff < 1e-5,
            "soft-embedding injection logits must match discrete tokens within <1e-5 (got {logits_diff}, is_cuda={})",
            model.is_cuda()
        );
        for l in 0..model.num_layers() {
            assert!(
                max_abs_diff(&state_tok.att_shift[l], &state_soft.att_shift[l]) < 1e-5,
                "att_shift mismatch at layer {l}"
            );
            assert!(
                max_abs_diff(&state_tok.ffn_shift[l], &state_soft.ffn_shift[l]) < 1e-5,
                "ffn_shift mismatch at layer {l}"
            );
            assert!(
                max_abs_diff(&state_tok.wkv[l], &state_soft.wkv[l]) < 1e-5,
                "wkv state mismatch at layer {l}"
            );
        }
        assert_eq!(
            state_tok.digest_hex(),
            state_soft.digest_hex(),
            "soft-embedding path should produce bit-exact identical state digest"
        );

        // 3. GPU-resident batch-slot soft-embedding & D2D copy parity check.
        let mut batch_state = model.alloc_gpu_batch_state(2).unwrap();
        model
            .ingest_tokens_gpu_slot(&mut batch_state, 0, &prefix)
            .unwrap();
        model
            .ingest_soft_embeddings_gpu_slot(&mut batch_state, 0, &soft_embeds, injected.len())
            .unwrap();
        let mut dst_state = model.alloc_gpu_batch_state(1).unwrap();
        model
            .copy_gpu_batch_slot(&batch_state, 0, &mut dst_state, 0)
            .unwrap();
        let logits_gpu_slot = model
            .prefill_gpu_state_slot(&mut dst_state, 0, &query)
            .unwrap();
        let slot_diff = max_abs_diff(&logits_tok, &logits_gpu_slot);
        assert!(
            slot_diff < 1e-5,
            "GPU-resident soft-embedding slot + D2D copy must match discrete tokens within <1e-5 (got {slot_diff})"
        );

        // 4. Dimension mismatch error check.
        assert!(
            model
                .ingest_soft_embeddings(&soft_embeds[..10], injected.len(), &mut state_soft)
                .is_err()
        );
    }

    #[test]
    fn test_rwkv7_chunked_lm_head_argmax_and_slot0_broadcast_parity() {
        let engine = SwarmGpuEngine::new(BackendMode::Auto).unwrap();
        let mut model = synthetic_rwkv7_g1j(&engine, 2, 2, 64, 64);

        // Cross the `RWKV7_LM_HEAD_ARGMAX_CHUNK = 128` boundary cleanly (`128 + 12 = 140`).
        let b = RWKV7_LM_HEAD_ARGMAX_CHUNK + 12;
        let prefix = vec![2u32, 7, 13, 5];
        let mut state_bcast = model.alloc_gpu_batch_state(b).unwrap();
        model
            .ingest_tokens_gpu_slot(&mut state_bcast, 0, &prefix)
            .unwrap();
        model.broadcast_gpu_batch_slot0(&mut state_bcast).unwrap();

        let suffixes: Vec<Vec<u32>> = (0..b)
            .map(|i| vec![((i * 7 + 3) % 24) as u32, ((i * 11 + 5) % 24) as u32])
            .collect();
        let mut step_toks = Vec::with_capacity(b);
        for (slot, suf) in suffixes.iter().enumerate() {
            let next = model
                .prefill_gpu_state_slot_argmax(&mut state_bcast, slot, suf)
                .unwrap();
            step_toks.push(next);
        }

        // Run 3 batched argmax decode steps crossing the 128-row lm_head micro-chunk boundary.
        let mut batch_gens: Vec<Vec<u32>> = step_toks.iter().map(|&t| vec![t]).collect();
        let mut cur = step_toks;
        for _ in 0..3 {
            let next_ids = model.step_gpu_batch_argmax(&mut state_bcast, &cur).unwrap();
            for i in 0..b {
                batch_gens[i].push(next_ids[i]);
            }
            cur = next_ids;
        }
        // Verify post-norm hidden snapshot remains intact (`[B * C]`) after chunked lm_head argmax.
        let post_norm = model.last_batch_post_norm_hidden(b).unwrap();
        assert_eq!(post_norm.len(), b * model.config.hidden_size);

        // Spot-check slots {0, 127, 128, b-1} against independent B=1 full-prefix greedy decode.
        for &slot in &[
            0usize,
            RWKV7_LM_HEAD_ARGMAX_CHUNK - 1,
            RWKV7_LM_HEAD_ARGMAX_CHUNK,
            b - 1,
        ] {
            let mut full_prompt = prefix.clone();
            full_prompt.extend_from_slice(&suffixes[slot]);
            let ref_gen = model.generate_greedy(&full_prompt, 4, &[]).unwrap();
            assert_eq!(
                batch_gens[slot], ref_gen,
                "chunked lm_head argmax + slot0 broadcast diverged at slot {slot}"
            );
        }

        // Verify exact batch_state_bytes calculation.
        let expected_per_agent = model.config.num_hidden_layers
            * (2 * model.config.hidden_size
                + model.config.num_heads * model.config.head_dim * model.config.head_dim)
            * std::mem::size_of::<f32>();
        assert_eq!(model.batch_state_bytes(b), b * expected_per_agent);
        model.shrink_transient_scratch().unwrap();
    }
}
