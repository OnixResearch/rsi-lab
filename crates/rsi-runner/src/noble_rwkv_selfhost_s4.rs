//! Sprint 14 Wave S4 (`noble-rwkv-selfhost-s4`):
//! Certified Self-Hosted `RWKV-7` Kernel Parity & Control-Plane Shootout:
//! `noble-lang @ f6b609b7` (`noble-gpu-lower` `NGRAPH-ERR-01` NVPTX RWKV-7 Layer +
//! Bounded-Scan WKV7 + 2D Tiled / Register-Tiled / Tensor-Core GEMM + `noble-stepper`
//! `rwkv_plane.rs` `LinearResource { CudaHandle }`) vs. Handwritten
//! `crates/swarm-cuda/src/g1j_gpu.rs` on Live `RWKV7-G1j-1.5B` GB10.
//!
//! 100% Pure Rust + CUDA (ZERO Python in inference or training):
//! - Default-off (`--enable-experiment` required).
//! - `campaign_alpha_spent = 0.0`, `optimizer_updates = 0`, `teacher_calls = 0`.
//! - `python_in_inference_or_training = false`, `writes_to_noble_repo = 0`.
//! - Strictly read-only invocation of pre-built `noble-stepper` and `noble-gpu-lower`
//!   binaries archived from `noble-lang @ f6b609b7`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use chrono::Utc;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::backend::sort_json_value;
use crate::grow_consolidate::assert_no_host_local_paths;
use crate::rwkv_mega_swarm::contains_forbidden_host_token;

#[cfg(feature = "cuda")]
use std::ffi::{CStr, CString};
#[cfg(feature = "cuda")]
use std::fs::File;
#[cfg(feature = "cuda")]
use std::io::{Read, Seek, SeekFrom};
#[cfg(feature = "cuda")]
use std::os::raw::{c_char, c_int, c_uint, c_void};
#[cfg(feature = "cuda")]
use std::sync::Arc;

#[cfg(feature = "cuda")]
use crate::grow_consolidate::{RetentionProbe, build_eval_retention_probes};
#[cfg(feature = "cuda")]
use crate::hybrid_mix::retention_chat_prompt;
#[cfg(feature = "cuda")]
use crate::skill_cache::parse_llm_integer_answer;
#[cfg(feature = "cuda")]
use swarm_cuda::{
    BackendMode, CudaBuf, CudaContext, ResidentRwkv7G1jModel, SwarmGpuEngine, cosine_similarity,
};
#[cfg(feature = "cuda")]
use swarm_model::rwkv7_tokenizer::RwkvTokenizer;

// ---------------------------------------------------------------------------
// Constants, Config, Disabled Report & Firewalls
// ---------------------------------------------------------------------------

pub const WAVE_S4_FORMAT: &str = "rwkv-clm-wave-s4-noble-rwkv-selfhost/1";
pub const DEFAULT_S4_OUT_PATH: &str = "data/evidence/wave_s4_noble_rwkv_selfhost.json";
pub const DEFAULT_S4_NOBLE_COMMIT: &str = "f6b609b7";
pub const DEFAULT_S4_SEED: u64 = 20_261_130_004;
pub const DEFAULT_S4_GPU_WALL_CAP_SECS: f64 = 1_650.0;
pub const DEFAULT_S4_HARD_GPU_CAP_SECS: f64 = 1_800.0;
pub const DEFAULT_S4_BENCH_ITERS: usize = 20;
pub const DEFAULT_S4_LIVE_DECODE_STEPS: usize = 16;

/// Full Part 1 batch sweep covering Wave S2's exact `B = 683` overflow boundary through `B = 6144`.
pub const DEFAULT_S4_PART1_BATCHES: &[u64] = &[1, 64, 512, 682, 683, 1024, 2048, 6144];
/// Live GB10 `ResidentRwkv7G1jModel` batch scaling sweep (`B = 1 .. 2,048`).
pub const DEFAULT_S4_LIVE_GPU_BATCHES: &[usize] = &[1, 64, 512, 683, 1024, 2048];

/// RWKV7-G1j-1.5B state elements per layer per agent: `32 heads * 64 * 64 = 131,072` FP32 values.
pub const RWKV7_G1J_STATE_ELEMS_PER_LAYER: u64 = 32 * 64 * 64;
pub const RWKV7_G1J_BASE_LAYERS: u64 = 24;
pub const RWKV7_G1J_GRAFTED_LAYERS: u64 = 26;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NobleRwkvSelfhostS4Config {
    pub enabled: bool,
    pub pre_gpu_only: bool,
    pub require_cuda: bool,
    pub out_path: PathBuf,
    pub noble_stepper_bin: Option<PathBuf>,
    pub noble_gpu_lower_bin: Option<PathBuf>,
    pub libllvm_path: Option<PathBuf>,
    pub rwkv7_dir: Option<PathBuf>,
    pub seed: u64,
    pub bench_iters: usize,
    pub live_decode_steps: usize,
    pub gpu_wall_cap_secs: f64,
    pub noble_commit: String,
    pub rsilab_commit: String,
}

impl Default for NobleRwkvSelfhostS4Config {
    fn default() -> Self {
        Self {
            enabled: false,
            pre_gpu_only: false,
            require_cuda: false,
            out_path: PathBuf::from(DEFAULT_S4_OUT_PATH),
            noble_stepper_bin: None,
            noble_gpu_lower_bin: None,
            libllvm_path: None,
            rwkv7_dir: None,
            seed: DEFAULT_S4_SEED,
            bench_iters: DEFAULT_S4_BENCH_ITERS,
            live_decode_steps: DEFAULT_S4_LIVE_DECODE_STEPS,
            gpu_wall_cap_secs: DEFAULT_S4_GPU_WALL_CAP_SECS,
            noble_commit: DEFAULT_S4_NOBLE_COMMIT.to_string(),
            rsilab_commit: "unpinned".to_string(),
        }
    }
}

pub fn disabled_report() -> Value {
    sort_json_value(&json!({
        "format": WAVE_S4_FORMAT,
        "status": "disabled_default_off",
        "enabled": false,
        "regime": "certified_selfhosted_rwkv7_kernel_parity_shootout",
        "campaign_alpha_spent": 0.0,
        "alpha_spent": 0.0,
        "optimizer_updates": 0,
        "teacher_calls": 0,
        "python_in_inference_or_training": false,
        "writes_to_noble_repo": 0,
        "gpu_wall_secs": 0.0,
        "noble_commit": DEFAULT_S4_NOBLE_COMMIT,
    }))
}

pub fn assert_writable_s4_evidence_path(path: &Path, label: &str) -> Result<()> {
    let lower = path
        .to_string_lossy()
        .replace('\\', "/")
        .to_ascii_lowercase();
    for forbidden in [
        "runs/coord",
        "best/bundle",
        "configs/",
        "data/campaigns",
        "data/registry.jsonl",
        "ratchet.json",
        "val_pool",
        "campaign_ledger",
        "crates/",
        "docs/",
        "/git/noble",
        "/noble",
        "noble/",
    ] {
        if lower == forbidden
            || lower.starts_with(&format!("{forbidden}/"))
            || lower.contains(&format!("/{forbidden}"))
            || lower.contains(forbidden)
        {
            bail!("Wave S4 firewall refused writing {label} to protected path `{lower}`");
        }
    }
    Ok(())
}

pub fn assert_no_s4_host_leaks(report: &Value) -> Result<()> {
    assert_no_host_local_paths(report)?;
    let serialized = serde_json::to_string(report)?;
    if let Some(tok) = contains_forbidden_host_token(&serialized) {
        bail!("Wave S4 leak firewall detected forbidden host/LAN/Tailscale token `{tok}`");
    }
    let forbidden = [
        concat!("192", ".", "168", "."),
        concat!("127", ".", "0", ".", "0", ".", "1"),
        concat!("100", ".", "64", "."),
        concat!("100", ".", "64", "."),
        concat!("spark", "-", "0001"),
        concat!("spark", "-", "0002"),
        concat!("spark", "-", "0003"),
        concat!("cluster-host", "-a"),
        concat!("cluster-host", "-b"),
        concat!("workstation", "-", "local"),
        concat!("/", "home", "/"),
        concat!("/", "Users", "/"),
        concat!("/", "nix", "/", "store", "/"),
        concat!("/", "tmp", "/"),
        concat!("/git/", "noble"),
    ];
    for pat in forbidden {
        if serialized.contains(pat) {
            bail!("Wave S4 leak firewall blocked forbidden token `{pat}` in evidence JSON");
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Local Pure-Rust Mirror of `rwkv_plane.rs` Invariants (Unit-Tested & Cross-Checked)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PlaneDType {
    I8,
    F16,
    Bf16,
    F32,
    I64,
}

impl PlaneDType {
    pub const fn size_bytes(self) -> u64 {
        match self {
            Self::I8 => 1,
            Self::F16 | Self::Bf16 => 2,
            Self::F32 => 4,
            Self::I64 => 8,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PlaneIndexWidth {
    U32,
    I64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlaneTensorDesc {
    pub name: String,
    pub dtype: PlaneDType,
    pub shape: Vec<u64>,
    pub strides: Vec<u64>,
    pub byte_offset: u64,
    pub max_bytes: u64,
    pub align_bytes: u64,
}

pub fn make_rwkv7_state_tensor_desc(
    batch_size: u64,
    num_layers: u64,
    state_elems_per_layer: u64,
    dtype: PlaneDType,
) -> PlaneTensorDesc {
    let layer_stride = state_elems_per_layer;
    let batch_stride = num_layers * layer_stride;
    let max_bytes = batch_size * batch_stride * dtype.size_bytes();
    PlaneTensorDesc {
        name: format!("rwkv7_state_b{batch_size}_l{num_layers}"),
        dtype,
        shape: vec![batch_size, num_layers, state_elems_per_layer],
        strides: vec![batch_stride, layer_stride, 1],
        byte_offset: 0,
        max_bytes,
        align_bytes: 256,
    }
}

/// Pure-Rust mirror of `noble-stepper`'s `TensorDesc::verify_bounds` for offline unit-test verification
/// and exact cross-checking against the live `noble-stepper` binary.
pub fn verify_tensor_bounds_local(
    desc: &PlaneTensorDesc,
    width: PlaneIndexWidth,
) -> std::result::Result<(u128, u128), String> {
    if desc.shape.is_empty() || desc.shape.len() != desc.strides.len() {
        return Err(format!("invalid rank on `{}`", desc.name));
    }
    if !desc.align_bytes.is_power_of_two() || desc.align_bytes < desc.dtype.size_bytes() {
        return Err(format!("invalid alignment on `{}`", desc.name));
    }
    if desc.byte_offset % desc.align_bytes != 0 {
        return Err(format!("unaligned byte_offset on `{}`", desc.name));
    }
    let mut max_elem_offset: u128 = 0;
    for (&dim, &stride) in desc.shape.iter().zip(desc.strides.iter()) {
        if dim == 0 {
            return Err(format!("zero dim on `{}`", desc.name));
        }
        let span = (dim as u128 - 1)
            .checked_mul(stride as u128)
            .ok_or_else(|| format!("stride overflow on `{}`", desc.name))?;
        max_elem_offset = max_elem_offset
            .checked_add(span)
            .ok_or_else(|| format!("elem offset overflow on `{}`", desc.name))?;
    }
    let payload_bytes = max_elem_offset
        .checked_add(1)
        .and_then(|n| n.checked_mul(desc.dtype.size_bytes() as u128))
        .ok_or_else(|| format!("payload byte overflow on `{}`", desc.name))?;
    let end_byte = (desc.byte_offset as u128)
        .checked_add(payload_bytes)
        .ok_or_else(|| format!("end byte overflow on `{}`", desc.name))?;
    match width {
        PlaneIndexWidth::U32 => {
            if max_elem_offset > i32::MAX as u128 || end_byte > i32::MAX as u128 {
                return Err(format!(
                    "u32/i32 state-offset overflow on `{}`: max_elem_offset={max_elem_offset}, end_byte={end_byte}",
                    desc.name
                ));
            }
        }
        PlaneIndexWidth::I64 => {
            if max_elem_offset > i64::MAX as u128 || end_byte > i64::MAX as u128 {
                return Err(format!(
                    "i64 offset overflow on `{}`: end_byte={end_byte}",
                    desc.name
                ));
            }
        }
    }
    if end_byte > desc.max_bytes as u128 {
        return Err(format!(
            "tensor `{}` exceeds max_bytes ({end_byte} > {})",
            desc.name, desc.max_bytes
        ));
    }
    Ok((max_elem_offset, end_byte))
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "kebab-case")]
pub enum PlaneControlOp {
    AcquireHandle {
        handle_id: String,
        device: String,
    },
    Dispatch {
        in_handle: String,
        out_handle: String,
        op: String,
        tensors: Vec<PlaneTensorDesc>,
    },
    ReleaseHandle {
        handle_id: String,
    },
    DupHandle {
        in_handle: String,
        out_left: String,
        out_right: String,
    },
    AmbientDispatch {
        op: String,
    },
    AllocBuffer {
        buf_id: String,
        desc: PlaneTensorDesc,
    },
    LaunchAsync {
        in_handle: String,
        out_handle: String,
        fence_id: String,
        op: String,
        read_bufs: Vec<String>,
        write_bufs: Vec<String>,
    },
    AwaitFence {
        fence_id: String,
    },
    HostReadBuffer {
        buf_id: String,
    },
    FreeBuffer {
        buf_id: String,
    },
}

/// Pure-Rust local mirror of `noble-stepper`'s `verify_linear_cuda_plan` (used in unit tests).
pub fn verify_linear_cuda_plan_local(
    ops: &[PlaneControlOp],
    index_width: PlaneIndexWidth,
) -> std::result::Result<(usize, usize, usize), String> {
    let mut live_handles: BTreeMap<String, String> = BTreeMap::new();
    let mut live_buffers: BTreeMap<String, (usize, Option<String>)> = BTreeMap::new();
    let mut live_fences: BTreeMap<String, (Vec<String>, Vec<String>)> = BTreeMap::new();
    let mut dispatches = 0usize;
    let mut async_launches = 0usize;
    let mut fences_awaited = 0usize;

    for (pc, op) in ops.iter().enumerate() {
        match op {
            PlaneControlOp::AcquireHandle { handle_id, device } => {
                if live_handles.contains_key(handle_id) {
                    return Err(format!("pc {pc}: duplicate live CudaHandle `{handle_id}`"));
                }
                live_handles.insert(handle_id.clone(), device.clone());
            }
            PlaneControlOp::Dispatch {
                in_handle,
                out_handle,
                tensors,
                ..
            } => {
                let dev = live_handles.remove(in_handle).ok_or_else(|| {
                    format!("pc {pc}: linearity violation: CudaHandle `{in_handle}` not live")
                })?;
                if live_handles.contains_key(out_handle) {
                    return Err(format!(
                        "pc {pc}: output CudaHandle `{out_handle}` shadows unconsumed handle"
                    ));
                }
                for t in tensors {
                    verify_tensor_bounds_local(t, index_width)?;
                }
                live_handles.insert(out_handle.clone(), dev);
                dispatches += 1;
            }
            PlaneControlOp::ReleaseHandle { handle_id } => {
                if live_handles.remove(handle_id).is_none() {
                    return Err(format!(
                        "pc {pc}: linearity violation: non-live CudaHandle `{handle_id}`"
                    ));
                }
            }
            PlaneControlOp::DupHandle { in_handle, .. } => {
                return Err(format!(
                    "pc {pc}: linearity refusal: CudaHandle `{in_handle}` is move-only"
                ));
            }
            PlaneControlOp::AmbientDispatch { op } => {
                return Err(format!(
                    "pc {pc}: ambient GPU refusal: `{op}` requires explicit linear CudaHandle"
                ));
            }
            PlaneControlOp::AllocBuffer { buf_id, desc } => {
                if live_buffers.contains_key(buf_id) {
                    return Err(format!("pc {pc}: duplicate live GPU buffer `{buf_id}`"));
                }
                verify_tensor_bounds_local(desc, index_width)?;
                live_buffers.insert(buf_id.clone(), (0, None));
            }
            PlaneControlOp::LaunchAsync {
                in_handle,
                out_handle,
                fence_id,
                read_bufs,
                write_bufs,
                ..
            } => {
                let dev = live_handles.remove(in_handle).ok_or_else(|| {
                    format!("pc {pc}: async linearity violation: `{in_handle}` not live")
                })?;
                if live_handles.contains_key(out_handle) {
                    return Err(format!("pc {pc}: handle shadow `{out_handle}`"));
                }
                if live_fences.contains_key(fence_id) {
                    return Err(format!("pc {pc}: duplicate fence `{fence_id}`"));
                }
                let mut wset = BTreeSet::new();
                for wb in write_bufs {
                    if !wset.insert(wb.as_str()) || read_bufs.iter().any(|r| r == wb) {
                        return Err(format!("pc {pc}: async aliasing hazard on `{wb}`"));
                    }
                }
                for rb in read_bufs {
                    let (_, writer) = live_buffers
                        .get(rb)
                        .ok_or_else(|| format!("pc {pc}: non-live read buffer `{rb}`"))?;
                    if let Some(w) = writer {
                        return Err(format!(
                            "pc {pc}: read-after-write hazard on `{rb}` (writer `{w}`)"
                        ));
                    }
                }
                for wb in write_bufs {
                    let (reads, writer) = live_buffers
                        .get(wb)
                        .ok_or_else(|| format!("pc {pc}: non-live write buffer `{wb}`"))?;
                    if let Some(w) = writer {
                        return Err(format!(
                            "pc {pc}: write-after-write hazard on `{wb}` (writer `{w}`)"
                        ));
                    }
                    if *reads > 0 {
                        return Err(format!("pc {pc}: write-after-read hazard on `{wb}`"));
                    }
                }
                for rb in read_bufs {
                    let entry = live_buffers
                        .get_mut(rb)
                        .ok_or_else(|| format!("pc {pc}: read buffer `{rb}` missing"))?;
                    entry.0 += 1;
                }
                for wb in write_bufs {
                    let entry = live_buffers
                        .get_mut(wb)
                        .ok_or_else(|| format!("pc {pc}: write buffer `{wb}` missing"))?;
                    entry.1 = Some(fence_id.clone());
                }
                live_fences.insert(fence_id.clone(), (read_bufs.clone(), write_bufs.clone()));
                live_handles.insert(out_handle.clone(), dev);
                async_launches += 1;
            }
            PlaneControlOp::AwaitFence { fence_id } => {
                let (rbs, wbs) = live_fences
                    .remove(fence_id)
                    .ok_or_else(|| format!("pc {pc}: fence `{fence_id}` missing"))?;
                for rb in &rbs {
                    if let Some(st) = live_buffers.get_mut(rb) {
                        st.0 = st.0.saturating_sub(1);
                    }
                }
                for wb in &wbs {
                    if let Some(st) = live_buffers.get_mut(wb) {
                        st.1 = None;
                    }
                }
                fences_awaited += 1;
            }
            PlaneControlOp::HostReadBuffer { buf_id } => {
                let (_, writer) = live_buffers
                    .get(buf_id)
                    .ok_or_else(|| format!("pc {pc}: non-live buffer `{buf_id}`"))?;
                if let Some(w) = writer {
                    return Err(format!(
                        "pc {pc}: host-read hazard on `{buf_id}` before fence `{w}`"
                    ));
                }
            }
            PlaneControlOp::FreeBuffer { buf_id } => {
                let (reads, writer) = live_buffers
                    .get(buf_id)
                    .ok_or_else(|| format!("pc {pc}: double-free `{buf_id}`"))?;
                if let Some(w) = writer {
                    return Err(format!(
                        "pc {pc}: use-after-free hazard on `{buf_id}` (writer `{w}`)"
                    ));
                }
                if *reads > 0 {
                    return Err(format!(
                        "pc {pc}: use-after-free hazard on `{buf_id}` ({reads} readers)"
                    ));
                }
                live_buffers.remove(buf_id);
            }
        }
    }
    if !live_fences.is_empty() {
        return Err("unawaited GpuFence leak".into());
    }
    if !live_buffers.is_empty() {
        return Err("unfreed GPU buffer leak".into());
    }
    if !live_handles.is_empty() {
        return Err("silent drop of unconsumed CudaHandle".into());
    }
    Ok((dispatches, async_launches, fences_awaited))
}

pub fn build_valid_sync_plan(batch_size: u64, num_layers: u64) -> Vec<PlaneControlOp> {
    let state_desc = make_rwkv7_state_tensor_desc(
        batch_size,
        num_layers,
        RWKV7_G1J_STATE_ELEMS_PER_LAYER,
        PlaneDType::F32,
    );
    let act_desc = PlaneTensorDesc {
        name: format!("rwkv7_act_b{batch_size}"),
        dtype: PlaneDType::F32,
        shape: vec![batch_size, 2048],
        strides: vec![2048, 1],
        byte_offset: 0,
        max_bytes: batch_size * 2048 * 4,
        align_bytes: 256,
    };
    vec![
        PlaneControlOp::AcquireHandle {
            handle_id: "h0".into(),
            device: "gb10:0".into(),
        },
        PlaneControlOp::Dispatch {
            in_handle: "h0".into(),
            out_handle: "h1".into(),
            op: "wkv7-step".into(),
            tensors: vec![state_desc, act_desc.clone()],
        },
        PlaneControlOp::Dispatch {
            in_handle: "h1".into(),
            out_handle: "h2".into(),
            op: "channel-mix".into(),
            tensors: vec![act_desc.clone()],
        },
        PlaneControlOp::Dispatch {
            in_handle: "h2".into(),
            out_handle: "h3".into(),
            op: "lm-head-argmax-chunked".into(),
            tensors: vec![act_desc],
        },
        PlaneControlOp::ReleaseHandle {
            handle_id: "h3".into(),
        },
    ]
}

pub fn build_valid_async_plan(batch_size: u64, num_layers: u64) -> Vec<PlaneControlOp> {
    let state_desc = make_rwkv7_state_tensor_desc(
        batch_size,
        num_layers,
        RWKV7_G1J_STATE_ELEMS_PER_LAYER,
        PlaneDType::F32,
    );
    let out_desc = |name: &str| PlaneTensorDesc {
        name: name.into(),
        dtype: PlaneDType::F32,
        shape: vec![batch_size, 2048],
        strides: vec![2048, 1],
        byte_offset: 0,
        max_bytes: batch_size * 2048 * 4,
        align_bytes: 256,
    };
    vec![
        PlaneControlOp::AcquireHandle {
            handle_id: "s0".into(),
            device: "gb10:0".into(),
        },
        PlaneControlOp::AllocBuffer {
            buf_id: "state".into(),
            desc: state_desc,
        },
        PlaneControlOp::AllocBuffer {
            buf_id: "out_a".into(),
            desc: out_desc("out_a"),
        },
        PlaneControlOp::AllocBuffer {
            buf_id: "out_b".into(),
            desc: out_desc("out_b"),
        },
        PlaneControlOp::LaunchAsync {
            in_handle: "s0".into(),
            out_handle: "s1".into(),
            fence_id: "f_a".into(),
            op: "wkv7-step".into(),
            read_bufs: vec!["state".into()],
            write_bufs: vec!["out_a".into()],
        },
        PlaneControlOp::LaunchAsync {
            in_handle: "s1".into(),
            out_handle: "s2".into(),
            fence_id: "f_b".into(),
            op: "channel-mix".into(),
            read_bufs: vec!["state".into()],
            write_bufs: vec!["out_b".into()],
        },
        PlaneControlOp::AwaitFence {
            fence_id: "f_a".into(),
        },
        PlaneControlOp::HostReadBuffer {
            buf_id: "out_a".into(),
        },
        PlaneControlOp::AwaitFence {
            fence_id: "f_b".into(),
        },
        PlaneControlOp::HostReadBuffer {
            buf_id: "out_b".into(),
        },
        PlaneControlOp::FreeBuffer {
            buf_id: "out_a".into(),
        },
        PlaneControlOp::FreeBuffer {
            buf_id: "out_b".into(),
        },
        PlaneControlOp::FreeBuffer {
            buf_id: "state".into(),
        },
        PlaneControlOp::ReleaseHandle {
            handle_id: "s2".into(),
        },
    ]
}

/// Constructs all 12 adversarial negative-control plans (`dup`, `drop`, `escape`, `ambient`,
/// async hazards, and `B=683` `u32` overflow). Each MUST fail closed!
pub fn build_adversarial_control_plans() -> Vec<(&'static str, PlaneIndexWidth, Vec<PlaneControlOp>)>
{
    let small_state = make_rwkv7_state_tensor_desc(64, 24, RWKV7_G1J_STATE_ELEMS_PER_LAYER, PlaneDType::F32);
    let b683_state = make_rwkv7_state_tensor_desc(683, 24, RWKV7_G1J_STATE_ELEMS_PER_LAYER, PlaneDType::F32);
    let good_async = build_valid_async_plan(64, 24);

    let mut host_read_hazard = good_async.clone();
    host_read_hazard.insert(
        5,
        PlaneControlOp::HostReadBuffer {
            buf_id: "out_a".into(),
        },
    );

    let mut uaf_hazard = good_async.clone();
    uaf_hazard.insert(
        6,
        PlaneControlOp::FreeBuffer {
            buf_id: "state".into(),
        },
    );

    let mut raw_hazard = good_async.clone();
    raw_hazard[5] = PlaneControlOp::LaunchAsync {
        in_handle: "s1".into(),
        out_handle: "s2".into(),
        fence_id: "f_b".into(),
        op: "channel-mix".into(),
        read_bufs: vec!["out_a".into()],
        write_bufs: vec!["out_b".into()],
    };

    let mut waw_hazard = good_async.clone();
    waw_hazard[5] = PlaneControlOp::LaunchAsync {
        in_handle: "s1".into(),
        out_handle: "s2".into(),
        fence_id: "f_b".into(),
        op: "channel-mix".into(),
        read_bufs: vec!["state".into()],
        write_bufs: vec!["out_a".into()],
    };

    let mut unawaited_fence = good_async.clone();
    unawaited_fence.retain(|op| !matches!(op, PlaneControlOp::AwaitFence { fence_id } if fence_id == "f_b"));

    vec![
        (
            "dup_linear_cuda_handle",
            PlaneIndexWidth::I64,
            vec![
                PlaneControlOp::AcquireHandle {
                    handle_id: "h0".into(),
                    device: "gb10:0".into(),
                },
                PlaneControlOp::DupHandle {
                    in_handle: "h0".into(),
                    out_left: "h1".into(),
                    out_right: "h2".into(),
                },
            ],
        ),
        (
            "silent_drop_cuda_handle",
            PlaneIndexWidth::I64,
            vec![
                PlaneControlOp::AcquireHandle {
                    handle_id: "h0".into(),
                    device: "gb10:0".into(),
                },
                PlaneControlOp::Dispatch {
                    in_handle: "h0".into(),
                    out_handle: "h1".into(),
                    op: "wkv7-step".into(),
                    tensors: vec![small_state.clone()],
                },
            ],
        ),
        (
            "escape_use_after_move_handle",
            PlaneIndexWidth::I64,
            vec![
                PlaneControlOp::AcquireHandle {
                    handle_id: "h0".into(),
                    device: "gb10:0".into(),
                },
                PlaneControlOp::Dispatch {
                    in_handle: "h0".into(),
                    out_handle: "h1".into(),
                    op: "wkv7-step".into(),
                    tensors: vec![small_state.clone()],
                },
                PlaneControlOp::Dispatch {
                    in_handle: "h0".into(),
                    out_handle: "h2".into(),
                    op: "channel-mix".into(),
                    tensors: vec![small_state.clone()],
                },
                PlaneControlOp::ReleaseHandle {
                    handle_id: "h1".into(),
                },
                PlaneControlOp::ReleaseHandle {
                    handle_id: "h2".into(),
                },
            ],
        ),
        (
            "double_release_cuda_handle",
            PlaneIndexWidth::I64,
            vec![
                PlaneControlOp::AcquireHandle {
                    handle_id: "h0".into(),
                    device: "gb10:0".into(),
                },
                PlaneControlOp::ReleaseHandle {
                    handle_id: "h0".into(),
                },
                PlaneControlOp::ReleaseHandle {
                    handle_id: "h0".into(),
                },
            ],
        ),
        (
            "shadow_unconsumed_cuda_handle",
            PlaneIndexWidth::I64,
            vec![
                PlaneControlOp::AcquireHandle {
                    handle_id: "h0".into(),
                    device: "gb10:0".into(),
                },
                PlaneControlOp::AcquireHandle {
                    handle_id: "h1".into(),
                    device: "gb10:0".into(),
                },
                PlaneControlOp::Dispatch {
                    in_handle: "h0".into(),
                    out_handle: "h1".into(),
                    op: "wkv7-step".into(),
                    tensors: vec![small_state.clone()],
                },
                PlaneControlOp::ReleaseHandle {
                    handle_id: "h1".into(),
                },
            ],
        ),
        (
            "ambient_gpu_dispatch_without_handle",
            PlaneIndexWidth::I64,
            vec![PlaneControlOp::AmbientDispatch {
                op: "wkv7-step".into(),
            }],
        ),
        (
            "async_host_read_before_fence",
            PlaneIndexWidth::I64,
            host_read_hazard,
        ),
        (
            "async_free_buffer_while_inflight_uaf",
            PlaneIndexWidth::I64,
            uaf_hazard,
        ),
        (
            "async_read_after_write_hazard",
            PlaneIndexWidth::I64,
            raw_hazard,
        ),
        (
            "async_write_after_write_hazard",
            PlaneIndexWidth::I64,
            waw_hazard,
        ),
        (
            "async_unawaited_fence_drop",
            PlaneIndexWidth::I64,
            unawaited_fence,
        ),
        (
            "wave_s2_b683_u32_state_offset_overflow",
            PlaneIndexWidth::U32,
            vec![
                PlaneControlOp::AcquireHandle {
                    handle_id: "h0".into(),
                    device: "gb10:0".into(),
                },
                PlaneControlOp::Dispatch {
                    in_handle: "h0".into(),
                    out_handle: "h1".into(),
                    op: "wkv7-step".into(),
                    tensors: vec![b683_state],
                },
                PlaneControlOp::ReleaseHandle {
                    handle_id: "h1".into(),
                },
            ],
        ),
    ]
}

// ---------------------------------------------------------------------------
// Subprocess Clients for Read-Only `noble-stepper` & `noble-gpu-lower` (`f6b609b7`)
// ---------------------------------------------------------------------------

fn invoke_json_tool(bin: &Path, request: &Value) -> Result<(i32, Value)> {
    let payload = serde_json::to_vec(request)?;
    let mut child = Command::new(bin)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("failed spawning tool binary `{}`", bin.display()))?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(&payload)?;
    }
    let out = child.wait_with_output()?;
    let rc = out.status.code().unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
    let parsed: Value = serde_json::from_str(&stdout).with_context(|| {
        format!(
            "tool `{}` (rc={rc}) emitted non-JSON stdout: `{stdout}` | stderr: `{stderr}`",
            bin.display()
        )
    })?;
    Ok((rc, parsed))
}

fn sha256_file_hex(path: &Path) -> Result<String> {
    let bytes = fs::read(path)?;
    let mut h = Sha256::new();
    h.update(&bytes);
    Ok(format!("{:x}", h.finalize()))
}

#[cfg(feature = "cuda")]
fn blake3_str(s: &str) -> String {
    blake3::hash(s.as_bytes()).to_hex().to_string()
}

// ---------------------------------------------------------------------------
// Exact FP64 CPU Golden References (Parallelized with Rayon)
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
fn splitmix64(st: &mut u64) -> u64 {
    *st = st.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *st;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[cfg(feature = "cuda")]
fn dyadic_signed(u: u64, scale_q: i32) -> f32 {
    let q = ((u >> 53) as i32) - 1024;
    ((q * scale_q) as f32) * (1.0f32 / 4096.0f32)
}

#[cfg(feature = "cuda")]
fn dyadic_decay(u: u64) -> f32 {
    let q = 2048 + (((u >> 53) % 1793) as i32);
    (q as f32) * (1.0f32 / 4096.0f32)
}

fn canon_f32_bits(f: f32) -> u32 {
    if f == 0.0 { 0u32 } else { f.to_bits() }
}

fn fnv1a_f32_checksum(vals: &[f32]) -> u64 {
    let mut csum = 0xcbf2_9ce4_8422_2325u64;
    for &v in vals {
        csum ^= canon_f32_bits(v) as u64;
        csum = csum.wrapping_mul(0x0000_0100_0000_01b3);
    }
    csum
}

pub fn exact_f64_wkv7_scan(
    s0: &[f32],
    w: &[f32],
    k: &[f32],
    v: &[f32],
    r: &[f32],
    b_lanes: usize,
    steps: usize,
) -> (Vec<f64>, Vec<f64>) {
    let mut y_out = vec![0.0f64; b_lanes * steps];
    let mut s_out = vec![0.0f64; b_lanes];
    y_out
        .par_chunks_mut(steps)
        .zip(s_out.par_iter_mut())
        .enumerate()
        .for_each(|(b, (y_row, so))| {
            let mut s = s0[b] as f64;
            let base = b * steps;
            for t in 0..steps {
                let idx = base + t;
                s = (w[idx] as f64) * s + (k[idx] as f64) * (v[idx] as f64);
                y_row[t] = (r[idx] as f64) * s;
            }
            *so = s;
        });
    (y_out, s_out)
}

pub fn exact_f64_gemm(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut c = vec![0.0f64; m * n];
    c.par_chunks_mut(n).enumerate().for_each(|(i, c_row)| {
        let a_row = &a[i * k..(i + 1) * k];
        for (kk, &av_f32) in a_row.iter().enumerate() {
            let av = av_f32 as f64;
            let b_row = &b[kk * n..(kk + 1) * n];
            for j in 0..n {
                c_row[j] += av * (b_row[j] as f64);
            }
        }
    });
    c
}

// justification: exact f64 reference RWKV-7 layer takes explicit weight slice references for parity verification
#[allow(clippy::too_many_arguments)]
pub fn exact_f64_rwkv7_layer(
    x: &[f32],
    g1: &[f32],
    g2: &[f32],
    wr: &[f32],
    ww: &[f32],
    wk: &[f32],
    wv: &[f32],
    wo: &[f32],
    wfu: &[f32],
    wfd: &[f32],
    t_len: usize,
    d_model: usize,
    n_heads: usize,
    d_ffn: usize,
    eps: f64,
) -> Vec<f64> {
    let head_dim = d_model / n_heads;
    // 1. RMSNorm-1
    let mut h1 = vec![0.0f64; t_len * d_model];
    for t in 0..t_len {
        let mut ss = 0.0f64;
        for d in 0..d_model {
            let xv = x[t * d_model + d] as f64;
            ss += xv * xv;
        }
        let inv = 1.0 / (ss / (d_model as f64) + eps).sqrt();
        for d in 0..d_model {
            h1[t * d_model + d] = ((x[t * d_model + d] as f64) * inv) * (g1[d] as f64);
        }
    }
    let matmul_f64_w = |lhs: &[f64], rhs: &[f32], m: usize, k: usize, n: usize| -> Vec<f64> {
        let mut out = vec![0.0f64; m * n];
        out.par_chunks_mut(n).enumerate().for_each(|(i, row)| {
            let lrow = &lhs[i * k..(i + 1) * k];
            for (kk, &lv) in lrow.iter().enumerate() {
                let rrow = &rhs[kk * n..(kk + 1) * n];
                for j in 0..n {
                    row[j] += lv * (rrow[j] as f64);
                }
            }
        });
        out
    };
    // 2. TimeMix GEMMs
    let r = matmul_f64_w(&h1, wr, t_len, d_model, d_model);
    let w = matmul_f64_w(&h1, ww, t_len, d_model, d_model);
    let k = matmul_f64_w(&h1, wk, t_len, d_model, d_model);
    let v = matmul_f64_w(&h1, wv, t_len, d_model, d_model);
    // 3. WKV7 Bounded-Scan (parallel across heads)
    let mut yw = vec![0.0f64; t_len * d_model];
    let head_outputs: Vec<Vec<f64>> = (0..n_heads)
        .into_par_iter()
        .map(|h| {
            let mut s = vec![0.0f64; head_dim * head_dim];
            let mut y_h = vec![0.0f64; t_len * head_dim];
            for t in 0..t_len {
                let base = t * d_model + h * head_dim;
                for i in 0..head_dim {
                    let wr_v = w[base + i].clamp(-1.0, 1.0);
                    let dec = 0.5 + 0.25 * wr_v;
                    let vi = v[base + i];
                    let mut acc = 0.0f64;
                    let row_s = i * head_dim;
                    for j in 0..head_dim {
                        let ns = dec * s[row_s + j] + k[base + j] * vi;
                        s[row_s + j] = ns;
                        acc += ns * r[base + j];
                    }
                    y_h[t * head_dim + i] = acc / (head_dim as f64);
                }
            }
            y_h
        })
        .collect();
    for h in 0..n_heads {
        for t in 0..t_len {
            let dst = t * d_model + h * head_dim;
            let src = t * head_dim;
            yw[dst..dst + head_dim].copy_from_slice(&head_outputs[h][src..src + head_dim]);
        }
    }
    // 4. OutProj + Residual
    let mut x1 = matmul_f64_w(&yw, wo, t_len, d_model, d_model);
    for i in 0..x1.len() {
        x1[i] += x[i] as f64;
    }
    // 5. RMSNorm-2 + Squared-ReLU FFN + Residual
    let mut h2 = vec![0.0f64; t_len * d_model];
    for t in 0..t_len {
        let mut ss = 0.0f64;
        for d in 0..d_model {
            ss += x1[t * d_model + d] * x1[t * d_model + d];
        }
        let inv = 1.0 / (ss / (d_model as f64) + eps).sqrt();
        for d in 0..d_model {
            h2[t * d_model + d] = (x1[t * d_model + d] * inv) * (g2[d] as f64);
        }
    }
    let mut u = matmul_f64_w(&h2, wfu, t_len, d_model, d_ffn);
    for val in &mut u {
        let p = if *val > 0.0 { *val } else { 0.0 };
        *val = p * p;
    }
    let mut yout = matmul_f64_w(&u, wfd, t_len, d_ffn, d_model);
    for i in 0..yout.len() {
        yout[i] += x1[i];
    }
    yout
}

#[derive(Debug, Clone)]
pub struct ParityMetrics {
    pub total_elements: usize,
    pub elements_within_bound: usize,
    pub max_abs_diff: f64,
    pub mean_abs_diff: f64,
    pub min_row_cos: f64,
    pub global_cos: f64,
    pub checksum_u64: u64,
}

pub fn compare_f32_vs_f64(
    got: &[f32],
    ref64: &[f64],
    rows: usize,
    cols: usize,
    cert_bound: f64,
) -> ParityMetrics {
    assert_eq!(got.len(), ref64.len());
    let mut max_abs = 0.0f64;
    let mut sum_abs = 0.0f64;
    let mut within = 0usize;
    let mut dot = 0.0f64;
    let mut ng = 0.0f64;
    let mut nr = 0.0f64;
    for (&g, &r) in got.iter().zip(ref64.iter()) {
        let g64 = g as f64;
        let diff = (g64 - r).abs();
        if diff > max_abs {
            max_abs = diff;
        }
        sum_abs += diff;
        if diff <= cert_bound {
            within += 1;
        }
        dot += g64 * r;
        ng += g64 * g64;
        nr += r * r;
    }
    let global_cos = if ng > 0.0 && nr > 0.0 {
        dot / (ng.sqrt() * nr.sqrt())
    } else if ng == 0.0 && nr == 0.0 {
        1.0
    } else {
        0.0
    };
    let mut min_row_cos = 1.0f64;
    if rows > 0 && cols > 0 && rows * cols == got.len() {
        for r_idx in 0..rows {
            let off = r_idx * cols;
            let mut rd = 0.0f64;
            let mut rng = 0.0f64;
            let mut rnr = 0.0f64;
            for c in 0..cols {
                let g64 = got[off + c] as f64;
                let refv = ref64[off + c];
                rd += g64 * refv;
                rng += g64 * g64;
                rnr += refv * refv;
            }
            let rcos = if rng > 1e-30 && rnr > 1e-30 {
                rd / (rng.sqrt() * rnr.sqrt())
            } else if rng <= 1e-30 && rnr <= 1e-30 {
                1.0
            } else {
                0.0
            };
            if rcos < min_row_cos {
                min_row_cos = rcos;
            }
        }
    }
    ParityMetrics {
        total_elements: got.len(),
        elements_within_bound: within,
        max_abs_diff: max_abs,
        mean_abs_diff: sum_abs / (got.len().max(1) as f64),
        min_row_cos,
        global_cos,
        checksum_u64: fnv1a_f32_checksum(got),
    }
}

pub fn compare_f32_vs_f32(a: &[f32], b: &[f32], rows: usize, cols: usize) -> (f64, f64, f64) {
    assert_eq!(a.len(), b.len());
    let mut max_abs = 0.0f64;
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xd = x as f64;
        let yd = y as f64;
        let d = (xd - yd).abs();
        if d > max_abs {
            max_abs = d;
        }
        dot += xd * yd;
        na += xd * xd;
        nb += yd * yd;
    }
    let global_cos = if na > 0.0 && nb > 0.0 {
        dot / (na.sqrt() * nb.sqrt())
    } else {
        1.0
    };
    let mut min_row_cos = 1.0f64;
    if rows > 0 && cols > 0 && rows * cols == a.len() {
        for r in 0..rows {
            let off = r * cols;
            let mut rd = 0.0f64;
            let mut rna = 0.0f64;
            let mut rnb = 0.0f64;
            for c in 0..cols {
                let xd = a[off + c] as f64;
                let yd = b[off + c] as f64;
                rd += xd * yd;
                rna += xd * xd;
                rnb += yd * yd;
            }
            let rcos = if rna > 1e-30 && rnb > 1e-30 {
                rd / (rna.sqrt() * rnb.sqrt())
            } else {
                1.0
            };
            if rcos < min_row_cos {
                min_row_cos = rcos;
            }
        }
    }
    (max_abs, min_row_cos, global_cos)
}

// ---------------------------------------------------------------------------
// Part 1 Runner — Live `noble-stepper` (`f6b609b7`) `rwkv_plane.rs` Verification
// ---------------------------------------------------------------------------

fn run_part1_rwkv_plane(stepper_bin: &Path) -> Result<Value> {
    let t0 = Instant::now();
    let stepper_sha256 = sha256_file_hex(stepper_bin)?;

    // 1A. Batch-Offset Overflow Sweep across B = [1, 64, 512, 682, 683, 1024, 2048, 6144]
    let mut batch_sweep_24l = Vec::new();
    let mut batch_sweep_26l = Vec::new();
    let mut u32_catches_b683_plus = true;
    let mut i64_passes_all = true;

    for &b in DEFAULT_S4_PART1_BATCHES {
        for (layers, out_vec) in [
            (RWKV7_G1J_BASE_LAYERS, &mut batch_sweep_24l),
            (RWKV7_G1J_GRAFTED_LAYERS, &mut batch_sweep_26l),
        ] {
            let desc = make_rwkv7_state_tensor_desc(
                b,
                layers,
                RWKV7_G1J_STATE_ELEMS_PER_LAYER,
                PlaneDType::F32,
            );
            let req_u32 = json!({
                "mode": "verify-tensor",
                "desc": desc,
                "index_width": "u32",
            });
            let req_i64 = json!({
                "mode": "verify-tensor",
                "desc": desc,
                "index_width": "i64",
            });
            let (_rc_u32, resp_u32) = invoke_json_tool(stepper_bin, &req_u32)?;
            let (_rc_i64, resp_i64) = invoke_json_tool(stepper_bin, &req_i64)?;

            let u32_ok = resp_u32["verified"].as_bool().unwrap_or(false);
            let i64_ok = resp_i64["verified"].as_bool().unwrap_or(false);
            let local_u32_ok = verify_tensor_bounds_local(&desc, PlaneIndexWidth::U32).is_ok();
            let local_i64 = verify_tensor_bounds_local(&desc, PlaneIndexWidth::I64);
            if u32_ok != local_u32_ok || i64_ok != local_i64.is_ok() {
                bail!("noble-stepper verify-tensor disagreed with local check at B={b}, L={layers}");
            }
            if b >= 683 && u32_ok {
                u32_catches_b683_plus = false;
            }
            if !i64_ok {
                i64_passes_all = false;
            }
            let total_elems = (b as u128) * (layers as u128) * (RWKV7_G1J_STATE_ELEMS_PER_LAYER as u128);
            let total_bytes = total_elems * 4;
            out_vec.push(json!({
                "batch_size": b,
                "num_layers": layers,
                "state_elems_per_layer": RWKV7_G1J_STATE_ELEMS_PER_LAYER,
                "total_elems": total_elems as u64,
                "total_bytes": total_bytes as u64,
                "exceeds_i32_elems": total_elems > i32::MAX as u128,
                "exceeds_u32_elems": total_elems > u32::MAX as u128,
                "exceeds_i32_bytes": total_bytes > i32::MAX as u128,
                "u32_verified": u32_ok,
                "u32_rejection": resp_u32.get("error").and_then(Value::as_str),
                "i64_verified": i64_ok,
                "i64_layout_blake3": resp_i64["proof"]["layout_blake3"].as_str(),
            }));
        }
    }

    if !u32_catches_b683_plus {
        bail!("Part 1A failure: U32 index check failed to catch B >= 683 overflow");
    }
    if !i64_passes_all {
        bail!("Part 1A failure: I64 index check did not verify all batches B = 1..6144");
    }

    // 1B. Move-only `LinearResource { CudaHandle }` Ownership & Async Hazard Invariants
    let mut valid_plan_results = Vec::new();
    for &b in DEFAULT_S4_PART1_BATCHES {
        let sync_ops = build_valid_sync_plan(b, RWKV7_G1J_BASE_LAYERS);
        let async_ops = build_valid_async_plan(b, RWKV7_G1J_GRAFTED_LAYERS);
        let (_, resp_sync) = invoke_json_tool(
            stepper_bin,
            &json!({
                "mode": "verify-cuda-plan",
                "ops": sync_ops,
                "index_width": "i64",
            }),
        )?;
        let (_, resp_async) = invoke_json_tool(
            stepper_bin,
            &json!({
                "mode": "verify-cuda-plan",
                "ops": async_ops,
                "index_width": "i64",
            }),
        )?;
        if resp_sync["verified"].as_bool() != Some(true)
            || resp_async["verified"].as_bool() != Some(true)
        {
            bail!("Part 1B failure: valid sync/async plan rejected at B={b}");
        }
        valid_plan_results.push(json!({
            "batch_size": b,
            "sync_24l_verified": true,
            "sync_dispatches_checked": resp_sync["receipt"]["dispatches_checked"],
            "sync_receipt_blake3": resp_sync["receipt"]["host_leaf_receipt_blake3"],
            "async_26l_verified": true,
            "async_launches_checked": resp_async["receipt"]["async_launches_checked"],
            "async_fences_awaited": resp_async["receipt"]["fences_awaited"],
            "async_receipt_blake3": resp_async["receipt"]["host_leaf_receipt_blake3"],
        }));
    }

    let adversarial = build_adversarial_control_plans();
    let mut adversarial_results = Vec::new();
    let mut adversarial_refused_count = 0usize;
    for (name, width, ops) in &adversarial {
        let width_str = match width {
            PlaneIndexWidth::U32 => "u32",
            PlaneIndexWidth::I64 => "i64",
        };
        let (_, resp) = invoke_json_tool(
            stepper_bin,
            &json!({
                "mode": "verify-cuda-plan",
                "ops": ops,
                "index_width": width_str,
            }),
        )?;
        let verified = resp["verified"].as_bool().unwrap_or(true);
        let err = resp
            .get("error")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        if verified {
            bail!("Part 1B failure: adversarial control `{name}` was NOT statically refused!");
        }
        adversarial_refused_count += 1;
        adversarial_results.push(json!({
            "control": name,
            "index_width": width_str,
            "statically_refused": true,
            "refusal_reason": err,
        }));
    }

    // 1C. `24L -> 26L` Zero-Drift Architectural Identity Certification (`mode: "rwkv-surgery"`)
    let probes: Vec<Vec<i64>> = (0..8usize)
        .map(|p| {
            (0..16usize)
                .map(|d| (((p * 37 + d * 19 + 11) % 251) as i64) - 125)
                .collect()
        })
        .collect();
    let mut surgery_results = Vec::new();
    for &b in DEFAULT_S4_PART1_BATCHES {
        let (rc, resp) = invoke_json_tool(
            stepper_bin,
            &json!({
                "mode": "rwkv-surgery",
                "base_layers": 24,
                "extra_layers": 2,
                "batch_size": b,
                "dim": 16,
                "probes": probes,
            }),
        )?;
        if rc != 0 || resp["status"].as_str() != Some("ok") {
            bail!("Part 1C failure: rwkv-surgery failed at B={b}: {resp}");
        }
        let before_hash = resp["before_output_blake3"].as_str().unwrap_or_default();
        let after_hash = resp["after_output_blake3"].as_str().unwrap_or_default();
        let exact_zero = resp["surgery_report"]["exact_zero_drift"]
            .as_bool()
            .unwrap_or(false);
        let max_drift = resp["surgery_report"]["max_abs_birth_drift"]
            .as_i64()
            .unwrap_or(-1);
        let recipe = resp["surgery_report"]["reflect_recipe_source"]
            .as_str()
            .unwrap_or_default();
        if before_hash != after_hash
            || !exact_zero
            || max_drift != 0
            || !recipe.contains("(alpha_res 0)")
            || !recipe.contains("(graft true)")
        {
            bail!("Part 1C failure: 24L->26L zero-drift invariant violated at B={b}");
        }
        surgery_results.push(json!({
            "batch_size": b,
            "before_layers": 24,
            "after_layers": 26,
            "exact_zero_drift": exact_zero,
            "max_abs_birth_drift": max_drift,
            "before_output_blake3": before_hash,
            "after_output_blake3": after_hash,
            "reflect_syntax_hash": resp["surgery_report"]["reflect_syntax_hash"],
            "reflect_structural_hash": resp["surgery_report"]["reflect_structural_hash"],
            "state_layout_blake3": resp["surgery_report"]["state_layout_proof"]["layout_blake3"],
            "state_end_byte_exclusive": resp["surgery_report"]["state_layout_proof"]["end_byte_exclusive"],
        }));
    }

    Ok(json!({
        "noble_stepper_bin_sha256": stepper_sha256,
        "batches_tested": DEFAULT_S4_PART1_BATCHES,
        "u32_catches_b683_and_above": u32_catches_b683_plus,
        "i64_certifies_all_batches_1_to_6144": i64_passes_all,
        "batch_offset_sweep_24l": batch_sweep_24l,
        "batch_offset_sweep_26l": batch_sweep_26l,
        "linear_resource_valid_plans": valid_plan_results,
        "linear_resource_adversarial_refused": adversarial_refused_count,
        "linear_resource_adversarial_total": adversarial.len(),
        "linear_resource_adversarial_controls": adversarial_results,
        "surgery_24l_to_26l_zero_drift_all_pass": true,
        "surgery_24l_to_26l_results": surgery_results,
        "wall_secs": t0.elapsed().as_secs_f64(),
    }))
}

// ---------------------------------------------------------------------------
// CUDA + LLVM NVPTX Runtime Infrastructure (`#[cfg(feature = "cuda")]`)
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
mod gpu_runtime {
    use super::*;

    const RTLD_NOW: c_int = 2;

    unsafe extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
        fn dlerror() -> *const c_char;
    }

    fn dl_last_error() -> String {
        unsafe {
            let p = dlerror();
            if p.is_null() {
                "unknown dlopen error".to_string()
            } else {
                CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        }
    }

    unsafe fn resolve_sym<T>(handle: *mut c_void, name: &str) -> Result<T> {
        let c_name = CString::new(name)?;
        let ptr = unsafe { dlsym(handle, c_name.as_ptr()) };
        if ptr.is_null() {
            bail!("dlsym failed for `{name}`: {}", dl_last_error());
        }
        Ok(unsafe { std::mem::transmute_copy(&ptr) })
    }

    // ---- In-Process LLVM 21 C-API NVPTX IR -> PTX Compiler ----

    type VoidFn = unsafe extern "C" fn();
    type ContextCreateFn = unsafe extern "C" fn() -> *mut c_void;
    type ContextDisposeFn = unsafe extern "C" fn(*mut c_void);
    type CreateMemBufCopyFn =
        unsafe extern "C" fn(*const c_char, usize, *const c_char) -> *mut c_void;
    type DisposeMemBufFn = unsafe extern "C" fn(*mut c_void);
    type GetBufStartFn = unsafe extern "C" fn(*mut c_void) -> *const c_char;
    type GetBufSizeFn = unsafe extern "C" fn(*mut c_void) -> usize;
    type ParseIrFn = unsafe extern "C" fn(
        *mut c_void,
        *mut c_void,
        *mut *mut c_void,
        *mut *mut c_char,
    ) -> c_int;
    type DisposeModFn = unsafe extern "C" fn(*mut c_void);
    type GetTargetFromTripleFn =
        unsafe extern "C" fn(*const c_char, *mut *mut c_void, *mut *mut c_char) -> c_int;
    type CreateTargetMachineFn = unsafe extern "C" fn(
        *mut c_void,
        *const c_char,
        *const c_char,
        *const c_char,
        c_int,
        c_int,
        c_int,
    ) -> *mut c_void;
    type DisposeTargetMachineFn = unsafe extern "C" fn(*mut c_void);
    type EmitToMemBufFn = unsafe extern "C" fn(
        *mut c_void,
        *mut c_void,
        c_int,
        *mut *mut c_char,
        *mut *mut c_void,
    ) -> c_int;
    type DisposeMessageFn = unsafe extern "C" fn(*mut c_char);

    pub struct LlvmNvptxCompiler {
        handle: *mut c_void,
        ctx_create: ContextCreateFn,
        ctx_dispose: ContextDisposeFn,
        create_mem_buf_copy: CreateMemBufCopyFn,
        dispose_mem_buf: DisposeMemBufFn,
        get_buf_start: GetBufStartFn,
        get_buf_size: GetBufSizeFn,
        parse_ir: ParseIrFn,
        dispose_mod: DisposeModFn,
        get_target_from_triple: GetTargetFromTripleFn,
        create_target_machine: CreateTargetMachineFn,
        dispose_target_machine: DisposeTargetMachineFn,
        emit_to_mem_buf: EmitToMemBufFn,
        dispose_message: DisposeMessageFn,
    }

    impl LlvmNvptxCompiler {
        pub fn load(explicit_path: Option<&Path>) -> Result<Self> {
            let mut candidates: Vec<String> = Vec::new();
            if let Some(p) = explicit_path {
                candidates.push(p.to_string_lossy().into_owned());
            }
            if let Ok(env_p) = std::env::var("NOBLE_LIBLLVM_PATH") {
                if !env_p.trim().is_empty() {
                    candidates.push(env_p);
                }
            }
            // Scan /mantle/store first, then /nix/store fallback, for libLLVM.so if not explicitly provided
            for store_root in ["/mantle/store", "/nix/store"] {
                if let Ok(entries) = fs::read_dir(store_root) {
                    for ent in entries.flatten() {
                        let name = ent.file_name().to_string_lossy().into_owned();
                        if name.contains("-llvm-") && name.ends_with("-lib") {
                            let lib = ent.path().join("lib").join("libLLVM.so");
                            if lib.is_file() {
                                candidates.push(lib.to_string_lossy().into_owned());
                            }
                        }
                    }
                }
            }
            candidates.extend([
                "libLLVM-21.so".to_string(),
                "libLLVM.so".to_string(),
                "libLLVM-18.so".to_string(),
            ]);

            let mut handle = std::ptr::null_mut();
            for cand in &candidates {
                if let Ok(c_path) = CString::new(cand.as_str()) {
                    handle = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW) };
                    if !handle.is_null() {
                        break;
                    }
                }
            }
            if handle.is_null() {
                bail!("failed to dlopen libLLVM for NVPTX IR codegen (pass --libllvm-path)");
            }

            unsafe {
                let init_info: VoidFn = resolve_sym(handle, "LLVMInitializeNVPTXTargetInfo")?;
                let init_tgt: VoidFn = resolve_sym(handle, "LLVMInitializeNVPTXTarget")?;
                let init_mc: VoidFn = resolve_sym(handle, "LLVMInitializeNVPTXTargetMC")?;
                let init_asm: VoidFn = resolve_sym(handle, "LLVMInitializeNVPTXAsmPrinter")?;
                init_info();
                init_tgt();
                init_mc();
                init_asm();

                Ok(Self {
                    handle,
                    ctx_create: resolve_sym(handle, "LLVMContextCreate")?,
                    ctx_dispose: resolve_sym(handle, "LLVMContextDispose")?,
                    create_mem_buf_copy: resolve_sym(
                        handle,
                        "LLVMCreateMemoryBufferWithMemoryRangeCopy",
                    )?,
                    dispose_mem_buf: resolve_sym(handle, "LLVMDisposeMemoryBuffer")?,
                    get_buf_start: resolve_sym(handle, "LLVMGetBufferStart")?,
                    get_buf_size: resolve_sym(handle, "LLVMGetBufferSize")?,
                    parse_ir: resolve_sym(handle, "LLVMParseIRInContext")?,
                    dispose_mod: resolve_sym(handle, "LLVMDisposeModule")?,
                    get_target_from_triple: resolve_sym(handle, "LLVMGetTargetFromTriple")?,
                    create_target_machine: resolve_sym(handle, "LLVMCreateTargetMachine")?,
                    dispose_target_machine: resolve_sym(handle, "LLVMDisposeTargetMachine")?,
                    emit_to_mem_buf: resolve_sym(handle, "LLVMTargetMachineEmitToMemoryBuffer")?,
                    dispose_message: resolve_sym(handle, "LLVMDisposeMessage")?,
                })
            }
        }

        pub fn compile_nvptx_ir_to_ptx(&self, ir_source: &str, cpu: &str) -> Result<String> {
            unsafe {
                let ctx = (self.ctx_create)();
                if ctx.is_null() {
                    bail!("LLVMContextCreate returned null");
                }
                let buf_name = CString::new("noble_nvptx.ll")?;
                let mem_buf = (self.create_mem_buf_copy)(
                    ir_source.as_ptr() as *const c_char,
                    ir_source.len(),
                    buf_name.as_ptr(),
                );
                let mut module: *mut c_void = std::ptr::null_mut();
                let mut err_msg: *mut c_char = std::ptr::null_mut();
                let parse_rc = (self.parse_ir)(ctx, mem_buf, &mut module, &mut err_msg);
                if parse_rc != 0 || module.is_null() {
                    let msg = if !err_msg.is_null() {
                        let s = CStr::from_ptr(err_msg).to_string_lossy().into_owned();
                        (self.dispose_message)(err_msg);
                        s
                    } else {
                        "unknown LLVMParseIRInContext error".to_string()
                    };
                    (self.ctx_dispose)(ctx);
                    bail!("LLVMParseIRInContext failed: {msg}");
                }

                let triple = CString::new("nvptx64-nvidia-cuda")?;
                let mut target: *mut c_void = std::ptr::null_mut();
                let mut tgt_err: *mut c_char = std::ptr::null_mut();
                let tgt_rc = (self.get_target_from_triple)(triple.as_ptr(), &mut target, &mut tgt_err);
                if tgt_rc != 0 || target.is_null() {
                    let msg = if !tgt_err.is_null() {
                        let s = CStr::from_ptr(tgt_err).to_string_lossy().into_owned();
                        (self.dispose_message)(tgt_err);
                        s
                    } else {
                        "unknown target triple error".to_string()
                    };
                    (self.dispose_mod)(module);
                    (self.ctx_dispose)(ctx);
                    bail!("LLVMGetTargetFromTriple failed: {msg}");
                }

                let c_cpu = CString::new(cpu)?;
                let c_feat = CString::new("+ptx80")?;
                // opt_level = 3 (Aggressive), reloc = 0 (Default), code_model = 0 (Default)
                let tm = (self.create_target_machine)(
                    target,
                    triple.as_ptr(),
                    c_cpu.as_ptr(),
                    c_feat.as_ptr(),
                    3,
                    0,
                    0,
                );
                if tm.is_null() {
                    (self.dispose_mod)(module);
                    (self.ctx_dispose)(ctx);
                    bail!("LLVMCreateTargetMachine returned null for nvptx64");
                }

                let mut out_buf: *mut c_void = std::ptr::null_mut();
                let mut emit_err: *mut c_char = std::ptr::null_mut();
                // file_type = 0 (LLVMAssemblyFile -> PTX text)
                let emit_rc = (self.emit_to_mem_buf)(tm, module, 0, &mut emit_err, &mut out_buf);
                if emit_rc != 0 || out_buf.is_null() {
                    let msg = if !emit_err.is_null() {
                        let s = CStr::from_ptr(emit_err).to_string_lossy().into_owned();
                        (self.dispose_message)(emit_err);
                        s
                    } else {
                        "unknown LLVMTargetMachineEmitToMemoryBuffer error".to_string()
                    };
                    (self.dispose_target_machine)(tm);
                    (self.dispose_mod)(module);
                    (self.ctx_dispose)(ctx);
                    bail!("LLVM NVPTX emit failed: {msg}");
                }

                let ptr = (self.get_buf_start)(out_buf) as *const u8;
                let len = (self.get_buf_size)(out_buf);
                let ptx = std::slice::from_raw_parts(ptr, len);
                let ptx_str = String::from_utf8_lossy(ptx).into_owned();

                (self.dispose_mem_buf)(out_buf);
                (self.dispose_target_machine)(tm);
                (self.dispose_mod)(module);
                (self.ctx_dispose)(ctx);
                Ok(ptx_str)
            }
        }
    }

    impl Drop for LlvmNvptxCompiler {
        fn drop(&mut self) {
            if !self.handle.is_null() {
                unsafe { dlclose(self.handle) };
            }
        }
    }

    // ---- Direct CUDA Driver PTX Module Loader (Shares Active `CudaContext`) ----

    type CuModuleLoadDataFn = unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> c_int;
    type CuModuleUnloadFn = unsafe extern "C" fn(*mut c_void) -> c_int;
    type CuModuleGetFunctionFn =
        unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> c_int;
    type CuLaunchKernelFn = unsafe extern "C" fn(
        *mut c_void,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        *mut c_void,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> c_int;
    type CuGetErrorStringFn = unsafe extern "C" fn(c_int, *mut *const c_char) -> c_int;

    pub struct NoblePtxModule {
        lib_handle: *mut c_void,
        ctx: Arc<CudaContext>,
        module: *mut c_void,
        cu_module_unload: CuModuleUnloadFn,
        cu_module_get_function: CuModuleGetFunctionFn,
        cu_launch_kernel: CuLaunchKernelFn,
        cu_get_error_string: CuGetErrorStringFn,
    }

    impl NoblePtxModule {
        pub fn load_ptx(ctx: &Arc<CudaContext>, ptx_source: &str) -> Result<Self> {
            ctx.ensure_current().map_err(|e| anyhow::anyhow!("{e}"))?;
            let candidates = [
                "/run/opengl-driver/lib/libcuda.so.1",
                "/run/opengl-driver/lib/libcuda.so",
                "libcuda.so.1",
                "libcuda.so",
            ];
            let mut lib_handle = std::ptr::null_mut();
            for cand in candidates {
                let c_name = CString::new(cand)?;
                lib_handle = unsafe { dlopen(c_name.as_ptr(), RTLD_NOW) };
                if !lib_handle.is_null() {
                    break;
                }
            }
            if lib_handle.is_null() {
                bail!("failed to dlopen libcuda.so.1 for Noble PTX module loading");
            }
            unsafe {
                let cu_module_load_data: CuModuleLoadDataFn =
                    resolve_sym(lib_handle, "cuModuleLoadData")?;
                let cu_module_unload: CuModuleUnloadFn =
                    resolve_sym(lib_handle, "cuModuleUnload")?;
                let cu_module_get_function: CuModuleGetFunctionFn =
                    resolve_sym(lib_handle, "cuModuleGetFunction")?;
                let cu_launch_kernel: CuLaunchKernelFn =
                    resolve_sym(lib_handle, "cuLaunchKernel")?;
                let cu_get_error_string: CuGetErrorStringFn =
                    resolve_sym(lib_handle, "cuGetErrorString")?;

                let mut bytes = ptx_source.as_bytes().to_vec();
                if *bytes.last().unwrap_or(&1) != 0 {
                    bytes.push(0);
                }
                let mut module: *mut c_void = std::ptr::null_mut();
                let rc = cu_module_load_data(&mut module, bytes.as_ptr() as *const c_void);
                if rc != 0 || module.is_null() {
                    let mut p: *const c_char = std::ptr::null();
                    let _ = cu_get_error_string(rc, &mut p);
                    let err_s = if p.is_null() {
                        format!("code {rc}")
                    } else {
                        CStr::from_ptr(p).to_string_lossy().into_owned()
                    };
                    dlclose(lib_handle);
                    bail!("cuModuleLoadData failed for Noble PTX: {err_s}");
                }
                Ok(Self {
                    lib_handle,
                    ctx: Arc::clone(ctx),
                    module,
                    cu_module_unload,
                    cu_module_get_function,
                    cu_launch_kernel,
                    cu_get_error_string,
                })
            }
        }

        pub fn get_function(&self, name: &str) -> Result<*mut c_void> {
            self.ctx
                .ensure_current()
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            let c_name = CString::new(name)?;
            let mut func: *mut c_void = std::ptr::null_mut();
            let rc = unsafe { (self.cu_module_get_function)(&mut func, self.module, c_name.as_ptr()) };
            if rc != 0 || func.is_null() {
                let mut p: *const c_char = std::ptr::null();
                unsafe { (self.cu_get_error_string)(rc, &mut p) };
                let err_s = if p.is_null() {
                    format!("code {rc}")
                } else {
                    unsafe { CStr::from_ptr(p).to_string_lossy().into_owned() }
                };
                bail!("cuModuleGetFunction(`{name}`) failed: {err_s}");
            }
            Ok(func)
        }

        pub unsafe fn launch_async(
            &self,
            func: *mut c_void,
            grid: (u32, u32, u32),
            block: (u32, u32, u32),
            args: &mut [*mut c_void],
        ) -> Result<()> {
            self.ctx
                .ensure_current()
                .map_err(|e| anyhow::anyhow!("{e}"))?;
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
                let mut p: *const c_char = std::ptr::null();
                unsafe { (self.cu_get_error_string)(rc, &mut p) };
                let err_s = if p.is_null() {
                    format!("code {rc}")
                } else {
                    unsafe { CStr::from_ptr(p).to_string_lossy().into_owned() }
                };
                bail!("cuLaunchKernel failed: {err_s}");
            }
            Ok(())
        }
    }

    impl Drop for NoblePtxModule {
        fn drop(&mut self) {
            let _ = self.ctx.ensure_current();
            if !self.module.is_null() {
                unsafe { (self.cu_module_unload)(self.module) };
            }
            if !self.lib_handle.is_null() {
                unsafe { dlclose(self.lib_handle) };
            }
        }
    }

    // ---- Seek-Based Real `RWKV7-G1j-1.5B` Layer-0 Weight Extractor ----

    pub struct RealRwkv7Layer0Weights {
        pub d_model: usize,
        pub n_heads: usize,
        pub head_dim: usize,
        pub d_ffn: usize,
        pub safetensors_header_sha256: String,
        /// `[T_sample, D]` real token embeddings
        pub x_tokens: Vec<f32>,
        pub g1: Vec<f32>,
        pub g2: Vec<f32>,
        /// All projections transposed to `[in, out]` row-major for `X @ W`:
        pub wr: Vec<f32>,
        pub ww: Vec<f32>,
        pub wk: Vec<f32>,
        pub wv: Vec<f32>,
        pub wo: Vec<f32>,
        pub wfu: Vec<f32>,
        pub wfd: Vec<f32>,
    }

    fn read_st_tensor_f32(
        file: &mut File,
        data_base: u64,
        header: &serde_json::Map<String, Value>,
        name: &str,
        max_rows: Option<usize>,
    ) -> Result<(Vec<usize>, Vec<f32>)> {
        let meta = header
            .get(name)
            .ok_or_else(|| anyhow::anyhow!("missing tensor `{name}` in model.safetensors"))?;
        let dtype = meta["dtype"]
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("tensor `{name}` missing dtype"))?;
        let shape: Vec<usize> = meta["shape"]
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("tensor `{name}` missing shape"))?
            .iter()
            .map(|v| v.as_u64().unwrap_or(0) as usize)
            .collect();
        let offsets = meta["data_offsets"]
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("tensor `{name}` missing data_offsets"))?;
        let start = offsets[0].as_u64().unwrap_or(0);
        let end = offsets[1].as_u64().unwrap_or(0);
        let elem_bytes = match dtype {
            "BF16" => 2usize,
            "F32" => 4usize,
            other => bail!("unsupported dtype `{other}` for `{name}`"),
        };
        let total_elems: usize = shape.iter().copied().product::<usize>().max(1);
        let (read_shape, read_elems) = if let Some(r_cap) = max_rows {
            if shape.len() == 2 && r_cap < shape[0] {
                (vec![r_cap, shape[1]], r_cap * shape[1])
            } else {
                (shape.clone(), total_elems)
            }
        } else {
            (shape.clone(), total_elems)
        };
        let byte_len = read_elems * elem_bytes;
        if start + (byte_len as u64) > end {
            bail!("tensor `{name}` byte range out of bounds");
        }
        file.seek(SeekFrom::Start(data_base + start))?;
        let mut buf = vec![0u8; byte_len];
        file.read_exact(&mut buf)?;
        let data: Vec<f32> = match dtype {
            "BF16" => buf
                .chunks_exact(2)
                .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
                .collect(),
            "F32" => buf
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            _ => bail!("tensor `{name}` unsupported dtype `{dtype}`"),
        };
        Ok((read_shape, data))
    }

    fn transpose_2d(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
        let mut dst = vec![0.0f32; rows * cols];
        for r in 0..rows {
            let row = &src[r * cols..(r + 1) * cols];
            for c in 0..cols {
                dst[c * rows + r] = row[c];
            }
        }
        dst
    }

    pub fn extract_real_layer0_weights(
        rwkv7_dir: &Path,
        t_sample: usize,
    ) -> Result<RealRwkv7Layer0Weights> {
        let cfg_str = fs::read_to_string(rwkv7_dir.join("config.json"))?;
        let cfg_v: Value = serde_json::from_str(&cfg_str)?;
        let d_model = cfg_v["hidden_size"].as_u64().unwrap_or(2048) as usize;
        let n_heads = cfg_v["num_heads"].as_u64().unwrap_or(32) as usize;
        let head_dim = cfg_v["head_dim"].as_u64().unwrap_or(64) as usize;
        let d_ffn = cfg_v["intermediate_size"].as_u64().unwrap_or(8192) as usize;

        let st_path = rwkv7_dir.join("model.safetensors");
        let mut file = File::open(&st_path)
            .with_context(|| format!("failed to open `{}`", st_path.display()))?;
        let mut len_buf = [0u8; 8];
        file.read_exact(&mut len_buf)?;
        let header_len = u64::from_le_bytes(len_buf) as usize;
        let mut hbytes = vec![0u8; header_len];
        file.read_exact(&mut hbytes)?;
        let mut h = Sha256::new();
        h.update(&hbytes);
        let safetensors_header_sha256 = format!("{:x}", h.finalize());

        let hval: Value = serde_json::from_slice(&hbytes)?;
        let header = hval
            .as_object()
            .ok_or_else(|| anyhow::anyhow!("safetensors header not JSON object"))?;
        let data_base = (8 + header_len) as u64;

        // Read real token embeddings for tokens 100..100+t_sample (skip pad token 0)
        let (_, emb_prefix) = read_st_tensor_f32(
            &mut file,
            data_base,
            header,
            "model.embeddings.weight",
            Some(100 + t_sample),
        )?;
        let x_tokens = emb_prefix[100 * d_model..(100 + t_sample) * d_model].to_vec();

        let (_, g1) =
            read_st_tensor_f32(&mut file, data_base, header, "model.layers.0.attn_norm.weight", None)?;
        let (_, g2) =
            read_st_tensor_f32(&mut file, data_base, header, "model.layers.0.ffn_norm.weight", None)?;
        let (_, wr_raw) =
            read_st_tensor_f32(&mut file, data_base, header, "model.layers.0.attn.r_proj.weight", None)?;
        let (_, wk_raw) =
            read_st_tensor_f32(&mut file, data_base, header, "model.layers.0.attn.k_proj.weight", None)?;
        let (_, wv_raw) =
            read_st_tensor_f32(&mut file, data_base, header, "model.layers.0.attn.v_proj.weight", None)?;
        let (_, wo_raw) =
            read_st_tensor_f32(&mut file, data_base, header, "model.layers.0.attn.o_proj.weight", None)?;
        let (w0_shape, w0_raw) = read_st_tensor_f32(
            &mut file,
            data_base,
            header,
            "model.layers.0.attn.w_lora.lora.0.weight",
            None,
        )?;
        let (w2_shape, w2_raw) = read_st_tensor_f32(
            &mut file,
            data_base,
            header,
            "model.layers.0.attn.w_lora.lora.2.weight",
            None,
        )?;
        let (ffn_k_shape, wfu_raw) =
            read_st_tensor_f32(&mut file, data_base, header, "model.layers.0.ffn.key.weight", None)?;
        let (ffn_v_shape, wfd_raw) =
            read_st_tensor_f32(&mut file, data_base, header, "model.layers.0.ffn.value.weight", None)?;

        let actual_ffn = ffn_k_shape[0];
        if ffn_k_shape != [actual_ffn, d_model] || ffn_v_shape != [d_model, actual_ffn] {
            bail!("unexpected FFN shapes: key={ffn_k_shape:?}, val={ffn_v_shape:?}");
        }
        // Compose effective decay projection W_w = W_w0^T @ W_w2^T ([D, r] @ [r, D] = [D, D])
        let r_dim = w0_shape[0];
        if w0_shape != [r_dim, d_model] || w2_shape != [d_model, r_dim] {
            bail!("unexpected w_lora shapes: w0={w0_shape:?}, w2={w2_shape:?}");
        }
        let w0_t = transpose_2d(&w0_raw, r_dim, d_model); // [D, r]
        let w2_t = transpose_2d(&w2_raw, d_model, r_dim); // [r, D]
        let mut ww = vec![0.0f32; d_model * d_model];
        ww.par_chunks_mut(d_model).enumerate().for_each(|(i, row)| {
            for rr in 0..r_dim {
                let a = w0_t[i * r_dim + rr];
                let brow = &w2_t[rr * d_model..(rr + 1) * d_model];
                for j in 0..d_model {
                    row[j] += a * brow[j];
                }
            }
        });

        Ok(RealRwkv7Layer0Weights {
            d_model,
            n_heads,
            head_dim,
            d_ffn: actual_ffn.min(d_ffn),
            safetensors_header_sha256,
            x_tokens,
            g1,
            g2,
            wr: transpose_2d(&wr_raw, d_model, d_model),
            ww,
            wk: transpose_2d(&wk_raw, d_model, d_model),
            wv: transpose_2d(&wv_raw, d_model, d_model),
            wo: transpose_2d(&wo_raw, d_model, d_model),
            wfu: transpose_2d(&wfu_raw, actual_ffn, d_model),
            wfd: transpose_2d(&wfd_raw, d_model, actual_ffn),
        })
    }

    // ---- Part 2A: Certified Bounded-Scan WKV7 + Head-to-Head vs Handwritten `swarm-cuda` ----

    pub fn run_part2a_wkv7_scan_shootout(
        engine: &SwarmGpuEngine,
        lower_bin: &Path,
        llvm: &LlvmNvptxCompiler,
        real_w: &RealRwkv7Layer0Weights,
        seed: u64,
        iters: usize,
    ) -> Result<Value> {
        let ctx = engine
            .cuda_context()
            .ok_or_else(|| anyhow::anyhow!("CUDA context required for Part 2A"))?;

        // Fail-closed negative control: omitted input_relation MUST be refused!
        let (rc_neg, neg_resp) = invoke_json_tool(
            lower_bin,
            &json!({
                "mode": "lower-wkv7-scan",
                "batch_lanes": 2048,
                "steps": 64,
                "seed": seed,
                "input_relation": null,
                "bounds": {
                    "max_abs_s0": 1.0,
                    "max_abs_w": 0.9375,
                    "max_abs_k": 1.0,
                    "max_abs_v": 1.0,
                    "max_abs_r": 1.0,
                }
            }),
        )?;
        let omitted_rel_refused = rc_neg != 0 || neg_resp["status"].as_str() == Some("error");
        if !omitted_rel_refused {
            bail!("NGRAPH-ERR-01 fail-closed failure: lower-wkv7-scan accepted null input_relation!");
        }

        // Case 1: Canonical Noble dyadic scan (B=2048, T=64) AND Case 2: Full RWKV7-G1j-1.5B state width (B=131072, T=64)
        let mut scan_cases = Vec::new();
        for (case_name, b_lanes, steps, use_real_scale) in [
            ("noble_canonical_b2048_t64", 2048usize, 64usize, false),
            (
                "rwkv7_g1j_1_5b_full_state_b131072_t64",
                (real_w.n_heads * real_w.head_dim * real_w.head_dim),
                64usize,
                true,
            ),
        ] {
            let max_abs_w = 0.9375f64;
            let max_abs_s0 = 1.0f64;
            let max_abs_k = 1.0f64;
            let max_abs_v = 1.0f64;
            let max_abs_r = 1.0f64;
            let (rc, bundle) = invoke_json_tool(
                lower_bin,
                &json!({
                    "mode": "lower-wkv7-scan",
                    "batch_lanes": b_lanes,
                    "steps": steps,
                    "seed": seed,
                    "input_relation": { "kind": "exact-dyadic" },
                    "bounds": {
                        "max_abs_s0": max_abs_s0,
                        "max_abs_w": max_abs_w,
                        "max_abs_k": max_abs_k,
                        "max_abs_v": max_abs_v,
                        "max_abs_r": max_abs_r,
                    }
                }),
            )?;
            if rc != 0 {
                bail!("lower-wkv7-scan failed for {case_name}: {bundle}");
            }
            let cert_y_bound = bundle["error_cert"]["max_output_abs_err"]
                .as_f64()
                .ok_or_else(|| anyhow::anyhow!("missing max_output_abs_err"))?;
            let cert_s_bound = bundle["error_cert"]["max_state_abs_err"]
                .as_f64()
                .ok_or_else(|| anyhow::anyhow!("missing max_state_abs_err"))?;
            let cert_blake3 = bundle["error_cert"]["certificate_blake3"]
                .as_str()
                .unwrap_or_default()
                .to_string();
            let ir_src = bundle["nvptx_kernel_ir"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("missing nvptx_kernel_ir"))?;
            let entry = bundle["nvptx_entry_name"]
                .as_str()
                .unwrap_or("noble_ptx_wkv7_scan");
            let ref_y_csum = bundle["ref_y_checksum_str"]
                .as_str()
                .unwrap_or_default()
                .to_string();
            let ref_s_csum = bundle["ref_s_checksum_str"]
                .as_str()
                .unwrap_or_default()
                .to_string();

            let ptx_src = llvm.compile_nvptx_ir_to_ptx(ir_src, "sm_80")?;
            let ptx_blake3 = blake3_str(&ptx_src);
            let ptx_mod = NoblePtxModule::load_ptx(ctx, &ptx_src)?;
            let fn_scan = ptx_mod.get_function(entry)?;

            let total = b_lanes * steps;
            let mut s0 = vec![0.0f32; b_lanes];
            let mut w = vec![0.0f32; total];
            let mut k = vec![0.0f32; total];
            let mut v = vec![0.0f32; total];
            let mut r = vec![0.0f32; total];
            if !use_real_scale {
                // Exact Noble dyadic generator matching `lower_wkv7_scan.rs`
                let mut st = seed ^ 0x517c_c1b7_2722_0a95;
                for item in &mut s0 {
                    *item = dyadic_signed(splitmix64(&mut st), 4);
                }
                for i in 0..total {
                    w[i] = dyadic_decay(splitmix64(&mut st));
                    k[i] = dyadic_signed(splitmix64(&mut st), 4);
                    v[i] = dyadic_signed(splitmix64(&mut st), 4);
                    r[i] = dyadic_signed(splitmix64(&mut st), 4);
                }
            } else {
                // Real RWKV7-G1j-1.5B Layer-0 weight-derived vectors clamped strictly within certified bounds
                let d_sq = real_w.wr.len();
                for b in 0..b_lanes {
                    s0[b] = real_w.x_tokens[b % real_w.x_tokens.len()].clamp(-0.99, 0.99);
                }
                for i in 0..total {
                    let w_raw = real_w.ww[i % d_sq].clamp(-1.0, 1.0);
                    w[i] = (0.5 + 0.25 * w_raw).clamp(0.25, 0.9375);
                    k[i] = real_w.wk[i % d_sq].clamp(-0.99, 0.99);
                    v[i] = real_w.wv[i % d_sq].clamp(-0.99, 0.99);
                    r[i] = real_w.wr[i % d_sq].clamp(-0.99, 0.99);
                }
            }

            let d_s0 = CudaBuf::from_slice(ctx, &s0).map_err(|e| anyhow::anyhow!("{e}"))?;
            let d_w = CudaBuf::from_slice(ctx, &w).map_err(|e| anyhow::anyhow!("{e}"))?;
            let d_k = CudaBuf::from_slice(ctx, &k).map_err(|e| anyhow::anyhow!("{e}"))?;
            let d_v = CudaBuf::from_slice(ctx, &v).map_err(|e| anyhow::anyhow!("{e}"))?;
            let d_r = CudaBuf::from_slice(ctx, &r).map_err(|e| anyhow::anyhow!("{e}"))?;
            let d_y = CudaBuf::alloc(ctx, total).map_err(|e| anyhow::anyhow!("{e}"))?;
            let d_so = CudaBuf::alloc(ctx, b_lanes).map_err(|e| anyhow::anyhow!("{e}"))?;

            let mut p_s0 = d_s0.as_dptr();
            let mut p_w = d_w.as_dptr();
            let mut p_k = d_k.as_dptr();
            let mut p_v = d_v.as_dptr();
            let mut p_r = d_r.as_dptr();
            let mut p_y = d_y.as_dptr();
            let mut p_so = d_so.as_dptr();
            let mut b_i64 = b_lanes as i64;
            let mut t_i64 = steps as i64;
            let mut args: [*mut c_void; 9] = [
                &mut p_s0 as *mut _ as *mut c_void,
                &mut p_w as *mut _ as *mut c_void,
                &mut p_k as *mut _ as *mut c_void,
                &mut p_v as *mut _ as *mut c_void,
                &mut p_r as *mut _ as *mut c_void,
                &mut p_y as *mut _ as *mut c_void,
                &mut p_so as *mut _ as *mut c_void,
                &mut b_i64 as *mut _ as *mut c_void,
                &mut t_i64 as *mut _ as *mut c_void,
            ];
            let block = 128u32;
            let grid = (b_lanes as u32).div_ceil(block);

            // Warmup
            unsafe { ptx_mod.launch_async(fn_scan, (grid, 1, 1), (block, 1, 1), &mut args)? };
            ctx.synchronize().map_err(|e| anyhow::anyhow!("{e}"))?;

            let t0 = Instant::now();
            for _ in 0..iters {
                unsafe { ptx_mod.launch_async(fn_scan, (grid, 1, 1), (block, 1, 1), &mut args)? };
            }
            ctx.synchronize().map_err(|e| anyhow::anyhow!("{e}"))?;
            let avg_us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);

            let gpu_y = d_y.to_vec().map_err(|e| anyhow::anyhow!("{e}"))?;
            let gpu_so = d_so.to_vec().map_err(|e| anyhow::anyhow!("{e}"))?;
            let (ref_y64, ref_s64) = exact_f64_wkv7_scan(&s0, &w, &k, &v, &r, b_lanes, steps);
            let py = compare_f32_vs_f64(&gpu_y, &ref_y64, b_lanes, steps, cert_y_bound);
            let ps = compare_f32_vs_f64(&gpu_so, &ref_s64, 1, b_lanes, cert_s_bound);

            if py.elements_within_bound != py.total_elements
                || ps.elements_within_bound != ps.total_elements
            {
                bail!(
                    "WKV7 scan `{case_name}` violated NGRAPH-ERR-01 bound: y_max={} (bound={}), s_max={} (bound={})",
                    py.max_abs_diff,
                    cert_y_bound,
                    ps.max_abs_diff,
                    cert_s_bound
                );
            }
            let flops = 4.0 * (b_lanes as f64) * (steps as f64);
            let gflops = flops / (avg_us * 1e3);
            scan_cases.push(json!({
                "case": case_name,
                "batch_lanes": b_lanes,
                "steps": steps,
                "uses_real_rwkv7_layer0_weights": use_real_scale,
                "entry_name": entry,
                "certificate_blake3": cert_blake3,
                "ptx_blake3": ptx_blake3,
                "cert_max_output_abs_err": cert_y_bound,
                "cert_max_state_abs_err": cert_s_bound,
                "gpu_max_abs_diff_y_vs_f64": py.max_abs_diff,
                "gpu_max_abs_diff_s_vs_f64": ps.max_abs_diff,
                "gpu_min_lane_cos_y_vs_f64": py.min_row_cos,
                "gpu_global_cos_y_vs_f64": py.global_cos,
                "y_elements_within_cert": py.elements_within_bound,
                "y_total_elements": py.total_elements,
                "s_elements_within_cert": ps.elements_within_bound,
                "s_total_elements": ps.total_elements,
                "all_elements_within_ngraph_err01": true,
                "canonical_y_checksum_match": !use_real_scale && py.checksum_u64.to_string() == ref_y_csum,
                "canonical_s_checksum_match": !use_real_scale && ps.checksum_u64.to_string() == ref_s_csum,
                "avg_us": avg_us,
                "us_per_step": avg_us / (steps as f64),
                "gflops": gflops,
                "lane_steps_per_sec": (total as f64) * 1e6 / avg_us,
            }));
        }

        // Head-to-Head WKV7 Matrix-State Kernel Shootout on exact RWKV7-G1j-1.5B geometry (H=32, N=64, T=64):
        // Noble `noble_rwkv7_wkv7_scan` (from `lower_rwkv7_layer` PTX 8.0) vs Handwritten `swarm-cuda` `rwkv7_wkv_seq_hd64_f32`
        // Using head-uniform real Layer-0 decay so BOTH kernels compute the EXACT SAME mathematical recurrence!
        let h_cnt = real_w.n_heads; // 32
        let n_dim = real_w.head_dim; // 64
        let d_dim = h_cnt * n_dim; // 2048
        let t_seq = 64usize;
        let (_rc_l, layer_bundle) = invoke_json_tool(
            lower_bin,
            &json!({
                "mode": "lower-rwkv7-layer",
                "seed": seed,
                "input_relation": { "kind": "exact-dyadic" },
                "config": {
                    "seq_len": t_seq,
                    "d_model": d_dim,
                    "n_heads": h_cnt,
                    "d_ffn": real_w.d_ffn,
                    "eps": 1e-4,
                    "max_abs_x": 0.5,
                    "max_abs_w": 0.00390625,
                    "max_abs_gamma": 1.0,
                }
            }),
        )?;
        let layer_ptx = layer_bundle["nvptx_layer_ptx"]
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("missing nvptx_layer_ptx"))?;
        let layer_mod = NoblePtxModule::load_ptx(ctx, layer_ptx)?;
        let fn_noble_wkv = layer_mod.get_function("noble_rwkv7_wkv7_scan")?;

        let td = t_seq * d_dim;
        let mut r_vec = vec![0.0f32; td];
        let mut w_raw = vec![0.0f32; td];
        let mut w_dec = vec![0.0f32; td];
        let mut k_vec = vec![0.0f32; td];
        let mut v_vec = vec![0.0f32; td];
        let zeros_td = vec![0.0f32; td];
        for t in 0..t_seq {
            for h in 0..h_cnt {
                // Head-uniform decay derived from real Layer-0 ww diagonal so row-wise == col-wise decay!
                let wr_h = real_w.ww[(t * h_cnt + h) % real_w.ww.len()].clamp(-1.0, 1.0);
                let dec_h = 0.5 + 0.25 * wr_h;
                let base = t * d_dim + h * n_dim;
                for i in 0..n_dim {
                    let wi = (base + i) % real_w.wr.len();
                    r_vec[base + i] = real_w.wr[wi].clamp(-0.5, 0.5);
                    k_vec[base + i] = real_w.wk[wi].clamp(-0.5, 0.5);
                    v_vec[base + i] = real_w.wv[wi].clamp(-0.5, 0.5);
                    w_raw[base + i] = wr_h;
                    w_dec[base + i] = dec_h;
                }
            }
        }
        let d_r = CudaBuf::from_slice(ctx, &r_vec).map_err(|e| anyhow::anyhow!("{e}"))?;
        let d_w_raw = CudaBuf::from_slice(ctx, &w_raw).map_err(|e| anyhow::anyhow!("{e}"))?;
        let d_w_dec = CudaBuf::from_slice(ctx, &w_dec).map_err(|e| anyhow::anyhow!("{e}"))?;
        let d_k = CudaBuf::from_slice(ctx, &k_vec).map_err(|e| anyhow::anyhow!("{e}"))?;
        let d_v = CudaBuf::from_slice(ctx, &v_vec).map_err(|e| anyhow::anyhow!("{e}"))?;
        let d_zeros = CudaBuf::from_slice(ctx, &zeros_td).map_err(|e| anyhow::anyhow!("{e}"))?;
        let d_s_noble = CudaBuf::alloc(ctx, h_cnt * n_dim * n_dim).map_err(|e| anyhow::anyhow!("{e}"))?;
        let d_y_noble = CudaBuf::alloc(ctx, td).map_err(|e| anyhow::anyhow!("{e}"))?;
        let d_s_swarm = CudaBuf::from_slice(ctx, &vec![0.0f32; h_cnt * n_dim * n_dim])
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let d_y_swarm = CudaBuf::alloc(ctx, td).map_err(|e| anyhow::anyhow!("{e}"))?;

        // Launch Noble `noble_rwkv7_wkv7_scan`
        let mut pr = d_r.as_dptr();
        let mut pw = d_w_raw.as_dptr();
        let mut pk = d_k.as_dptr();
        let mut pv = d_v.as_dptr();
        let mut ps_n = d_s_noble.as_dptr();
        let mut py_n = d_y_noble.as_dptr();
        let mut u_t = t_seq as u32;
        let mut u_d = d_dim as u32;
        let mut u_n = n_dim as u32;
        let mut a_noble: [*mut c_void; 9] = [
            &mut pr as *mut _ as *mut c_void,
            &mut pw as *mut _ as *mut c_void,
            &mut pk as *mut _ as *mut c_void,
            &mut pv as *mut _ as *mut c_void,
            &mut ps_n as *mut _ as *mut c_void,
            &mut py_n as *mut _ as *mut c_void,
            &mut u_t as *mut _ as *mut c_void,
            &mut u_d as *mut _ as *mut c_void,
            &mut u_n as *mut _ as *mut c_void,
        ];
        unsafe { layer_mod.launch_async(fn_noble_wkv, (h_cnt as u32, 1, 1), (n_dim as u32, 1, 1), &mut a_noble)? };
        ctx.synchronize().map_err(|e| anyhow::anyhow!("{e}"))?;
        let t_n0 = Instant::now();
        for _ in 0..iters {
            unsafe { layer_mod.launch_async(fn_noble_wkv, (h_cnt as u32, 1, 1), (n_dim as u32, 1, 1), &mut a_noble)? };
        }
        ctx.synchronize().map_err(|e| anyhow::anyhow!("{e}"))?;
        let noble_wkv_us = t_n0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
        let y_noble = d_y_noble.to_vec().map_err(|e| anyhow::anyhow!("{e}"))?;

        // Launch Handwritten `swarm-cuda` `rwkv7_wkv_seq_hd64_f32` (resetting state to 0 for exact parity check)
        let launch_swarm_wkv = |reset_zero: bool| -> Result<()> {
            if reset_zero {
                d_s_swarm
                    .copy_from_host(&vec![0.0f32; h_cnt * n_dim * n_dim])
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
            }
            let mut ps_s = d_s_swarm.as_dptr();
            let mut pw_d = d_w_dec.as_dptr();
            let mut pkk = d_zeros.as_dptr();
            let mut pa = d_zeros.as_dptr();
            let mut pk2 = d_k.as_dptr();
            let mut pv2 = d_v.as_dptr();
            let mut pr2 = d_r.as_dptr();
            let mut py_s = d_y_swarm.as_dptr();
            let mut i_t = t_seq as i32;
            let mut i_h = h_cnt as i32;
            let mut a_swarm: [*mut c_void; 10] = [
                &mut ps_s as *mut _ as *mut c_void,
                &mut pw_d as *mut _ as *mut c_void,
                &mut pkk as *mut _ as *mut c_void,
                &mut pa as *mut _ as *mut c_void,
                &mut pk2 as *mut _ as *mut c_void,
                &mut pv2 as *mut _ as *mut c_void,
                &mut pr2 as *mut _ as *mut c_void,
                &mut py_s as *mut _ as *mut c_void,
                &mut i_t as *mut _ as *mut c_void,
                &mut i_h as *mut _ as *mut c_void,
            ];
            unsafe {
                ctx.launch_kernel_async(
                    "rwkv7_wkv_seq_hd64_f32",
                    (h_cnt as u32, 1, 1),
                    (64, 1, 1),
                    0,
                    &mut a_swarm,
                )
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            }
            Ok(())
        };
        launch_swarm_wkv(true)?;
        ctx.synchronize().map_err(|e| anyhow::anyhow!("{e}"))?;
        let y_swarm_raw = d_y_swarm.to_vec().map_err(|e| anyhow::anyhow!("{e}"))?;
        let y_swarm_scaled: Vec<f32> = y_swarm_raw.iter().map(|&x| x / (n_dim as f32)).collect();

        // Time handwritten `rwkv7_wkv_seq_hd64_f32` (pure kernel launch latency, zero host reset)
        let t_s0 = Instant::now();
        for _ in 0..iters {
            launch_swarm_wkv(false)?;
        }
        ctx.synchronize().map_err(|e| anyhow::anyhow!("{e}"))?;
        let swarm_wkv_us = t_s0.elapsed().as_secs_f64() * 1e6 / (iters as f64);

        // Exact FP64 golden reference for head-uniform WKV7 scan
        let mut y_ref64 = vec![0.0f64; td];
        for h in 0..h_cnt {
            let mut s = vec![0.0f64; n_dim * n_dim];
            for t in 0..t_seq {
                let base = t * d_dim + h * n_dim;
                for i in 0..n_dim {
                    let dec = 0.5 + 0.25 * (w_raw[base + i] as f64).clamp(-1.0, 1.0);
                    let vi = v_vec[base + i] as f64;
                    let mut acc = 0.0f64;
                    for j in 0..n_dim {
                        let ns = dec * s[i * n_dim + j] + (k_vec[base + j] as f64) * vi;
                        s[i * n_dim + j] = ns;
                        acc += ns * (r_vec[base + j] as f64);
                    }
                    y_ref64[base + i] = acc / (n_dim as f64);
                }
            }
        }
        let noble_vs_f64 = compare_f32_vs_f64(&y_noble, &y_ref64, t_seq, d_dim, 1e-4);
        let swarm_vs_f64 = compare_f32_vs_f64(&y_swarm_scaled, &y_ref64, t_seq, d_dim, 1e-4);
        let (n_vs_s_max, n_vs_s_min_cos, n_vs_s_cos) =
            compare_f32_vs_f32(&y_noble, &y_swarm_scaled, t_seq, d_dim);

        Ok(json!({
            "omitted_input_relation_refused": omitted_rel_refused,
            "lower_wkv7_scan_cases": scan_cases,
            "head_to_head_wkv7_matrix_scan_h32_n64_t64": {
                "heads": h_cnt,
                "head_dim": n_dim,
                "seq_len": t_seq,
                "note": "Exact same recurrence via head-uniform real Layer-0 decay & kk=a=0; swarm-cuda readout divided by N=64 to match Noble mean-readout normalization.",
                "noble_ptx_avg_us": noble_wkv_us,
                "noble_ptx_us_per_step": noble_wkv_us / (t_seq as f64),
                "noble_ptx_tok_per_sec": (t_seq as f64) * 1e6 / noble_wkv_us,
                "swarm_cuda_hd64_avg_us": swarm_wkv_us,
                "swarm_cuda_hd64_us_per_step": swarm_wkv_us / (t_seq as f64),
                "swarm_cuda_hd64_tok_per_sec": (t_seq as f64) * 1e6 / swarm_wkv_us,
                "swarm_cuda_speedup_vs_noble_global_state_scan": noble_wkv_us / swarm_wkv_us.max(1e-6),
                "noble_vs_f64_max_abs_diff": noble_vs_f64.max_abs_diff,
                "noble_vs_f64_min_cos": noble_vs_f64.min_row_cos,
                "swarm_cuda_vs_f64_max_abs_diff": swarm_vs_f64.max_abs_diff,
                "swarm_cuda_vs_f64_min_cos": swarm_vs_f64.min_row_cos,
                "noble_vs_swarm_cuda_max_abs_diff": n_vs_s_max,
                "noble_vs_swarm_cuda_min_cos": n_vs_s_min_cos,
                "noble_vs_swarm_cuda_global_cos": n_vs_s_cos,
            }
        }))
    }

    // ---- Part 2B: Certified 2D Tiled / RegTile64 / Tensor-Core GEMM Shootout vs cuBLAS ----

    pub fn run_part2b_gemm_shootout(
        engine: &SwarmGpuEngine,
        lower_bin: &Path,
        llvm: &LlvmNvptxCompiler,
        real_w: &RealRwkv7Layer0Weights,
        seed: u64,
        iters: usize,
    ) -> Result<Value> {
        let ctx = engine
            .cuda_context()
            .ok_or_else(|| anyhow::anyhow!("CUDA context required for Part 2B"))?;
        let cublas = engine
            .cublas()
            .ok_or_else(|| anyhow::anyhow!("cuBLAS handle required for Part 2B"))?;

        // Fail-closed negative control: omitted input_relation MUST be refused!
        let (rc_neg, neg_resp) = invoke_json_tool(
            lower_bin,
            &json!({
                "mode": "lower-tiled-gemm",
                "m": 64, "k": 2048, "n": 2048,
                "seed": seed,
                "input_relation": null,
                "max_abs_a": 1.0,
                "max_abs_b": 1.0,
            }),
        )?;
        let omitted_rel_refused = rc_neg != 0 || neg_resp["status"].as_str() == Some("error");
        if !omitted_rel_refused {
            bail!("NGRAPH-ERR-01 fail-closed failure: lower-tiled-gemm accepted null input_relation!");
        }

        let d = real_w.d_model; // 2048
        let f = real_w.d_ffn; // 8192
        let shapes: Vec<(&str, usize, usize, usize, &[f32])> = vec![
            ("rwkv7_l0_r_proj_m64_k2048_n2048", 64, d, d, &real_w.wr),
            ("rwkv7_l0_r_proj_m512_k2048_n2048", 512, d, d, &real_w.wr),
            ("rwkv7_l0_r_proj_m2048_k2048_n2048", 2048, d, d, &real_w.wr),
            ("rwkv7_l0_ffn_key_m512_k2048_n8192", 512, d, f, &real_w.wfu),
        ];

        let mut shape_results = Vec::new();
        for (label, m, k, n, weight_b) in shapes {
            // Build real input activation matrix A[M, K] by tiling real token embeddings
            let mut mat_a = vec![0.0f32; m * k];
            let x_rows = real_w.x_tokens.len() / k;
            for r in 0..m {
                let src_r = r % x_rows;
                mat_a[r * k..(r + 1) * k]
                    .copy_from_slice(&real_w.x_tokens[src_r * k..(src_r + 1) * k]);
            }
            let max_abs_a = mat_a
                .iter()
                .fold(0.0f64, |acc, &v| acc.max((v as f64).abs()));
            let max_abs_b = weight_b
                .iter()
                .fold(0.0f64, |acc, &v| acc.max((v as f64).abs()));

            let (rc, bundle) = invoke_json_tool(
                lower_bin,
                &json!({
                    "mode": "lower-tiled-gemm",
                    "m": m, "k": k, "n": n,
                    "seed": seed,
                    "input_relation": { "kind": "exact-dyadic" },
                    "max_abs_a": max_abs_a,
                    "max_abs_b": max_abs_b,
                }),
            )?;
            if rc != 0 {
                bail!("lower-tiled-gemm failed for {label}: {bundle}");
            }
            let cert_bound = bundle["error_cert"]["max_abs_rounding_error"]
                .as_f64()
                .ok_or_else(|| anyhow::anyhow!("missing GEMM max_abs_rounding_error"))?;
            let cert_blake3 = bundle["error_cert"]["certificate_blake3"]
                .as_str()
                .unwrap_or_default()
                .to_string();

            let tiled16_ir = bundle["nvptx_kernel_ir"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("missing tiled16 nvptx_kernel_ir"))?;
            let tiled16_ptx = llvm.compile_nvptx_ir_to_ptx(tiled16_ir, "sm_80")?;
            let regtile64_ptx = bundle["nvptx_regtile64_ptx"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("missing nvptx_regtile64_ptx"))?;
            let tc_tf32_ptx = bundle["nvptx_tensorcore_tf32_ptx"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("missing nvptx_tensorcore_tf32_ptx"))?;

            let d_a = CudaBuf::from_slice(ctx, &mat_a).map_err(|e| anyhow::anyhow!("{e}"))?;
            let d_b = CudaBuf::from_slice(ctx, weight_b).map_err(|e| anyhow::anyhow!("{e}"))?;
            let mut d_c = CudaBuf::alloc(ctx, m * n).map_err(|e| anyhow::anyhow!("{e}"))?;

            // Exact FP64 golden reference (100% of M*N elements!)
            let ref64 = exact_f64_gemm(&mat_a, weight_b, m, k, n);
            let flops = 2.0 * (m as f64) * (k as f64) * (n as f64);

            // 1. Handwritten swarm-cuda cuBLAS `sgemm_row_major`
            cublas
                .sgemm_row_major(m, n, k, 1.0, &d_a, &d_b, 0.0, &mut d_c)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            ctx.synchronize().map_err(|e| anyhow::anyhow!("{e}"))?;
            let c_cublas = d_c.to_vec().map_err(|e| anyhow::anyhow!("{e}"))?;
            let t0 = Instant::now();
            for _ in 0..iters {
                cublas
                    .sgemm_row_major(m, n, k, 1.0, &d_a, &d_b, 0.0, &mut d_c)
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
            }
            ctx.synchronize().map_err(|e| anyhow::anyhow!("{e}"))?;
            let cublas_us = t0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
            let cublas_par = compare_f32_vs_f64(&c_cublas, &ref64, m, n, cert_bound);

            // Helper to run any Noble PTX GEMM variant
            let run_noble_gemm = |ptx_src: &str,
                                  entry: &str,
                                  block: (u32, u32, u32),
                                  tile_m: usize,
                                  tile_n: usize,
                                  strict_f32_cert: bool|
             -> Result<Value> {
                let pmod = NoblePtxModule::load_ptx(ctx, ptx_src)?;
                let func = pmod.get_function(entry)?;
                let mut pa = d_a.as_dptr();
                let mut pb = d_b.as_dptr();
                let mut pc = d_c.as_dptr();
                let mut m64 = m as i64;
                let mut k64 = k as i64;
                let mut n64 = n as i64;
                let mut args: [*mut c_void; 6] = [
                    &mut pa as *mut _ as *mut c_void,
                    &mut pb as *mut _ as *mut c_void,
                    &mut pc as *mut _ as *mut c_void,
                    &mut m64 as *mut _ as *mut c_void,
                    &mut k64 as *mut _ as *mut c_void,
                    &mut n64 as *mut _ as *mut c_void,
                ];
                let gx = (n.div_ceil(tile_n)) as u32;
                let gy = (m.div_ceil(tile_m)) as u32;
                unsafe { pmod.launch_async(func, (gx, gy, 1), block, &mut args)? };
                ctx.synchronize().map_err(|e| anyhow::anyhow!("{e}"))?;
                let c_got = d_c.to_vec().map_err(|e| anyhow::anyhow!("{e}"))?;
                let tk0 = Instant::now();
                for _ in 0..iters {
                    unsafe { pmod.launch_async(func, (gx, gy, 1), block, &mut args)? };
                }
                ctx.synchronize().map_err(|e| anyhow::anyhow!("{e}"))?;
                let avg_us = tk0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
                let par = compare_f32_vs_f64(&c_got, &ref64, m, n, cert_bound);
                let (vs_cb_max, vs_cb_min_cos, vs_cb_cos) =
                    compare_f32_vs_f32(&c_got, &c_cublas, m, n);
                if strict_f32_cert && par.elements_within_bound != par.total_elements {
                    bail!(
                        "Noble GEMM `{entry}` on `{label}` exceeded NGRAPH-ERR-01 bound: max={} > cert={}",
                        par.max_abs_diff,
                        cert_bound
                    );
                }
                Ok(json!({
                    "entry": entry,
                    "ptx_blake3": blake3_str(ptx_src),
                    "strict_fp32_ngraph_err01_certified": strict_f32_cert,
                    "all_elements_within_cert": par.elements_within_bound == par.total_elements,
                    "elements_within_cert": par.elements_within_bound,
                    "total_elements": par.total_elements,
                    "max_abs_diff_vs_f64": par.max_abs_diff,
                    "min_row_cos_vs_f64": par.min_row_cos,
                    "global_cos_vs_f64": par.global_cos,
                    "max_abs_diff_vs_cublas": vs_cb_max,
                    "min_row_cos_vs_cublas": vs_cb_min_cos,
                    "global_cos_vs_cublas": vs_cb_cos,
                    "avg_us": avg_us,
                    "gflops": flops / (avg_us * 1e3),
                    "ratio_vs_cublas": (flops / (avg_us * 1e3)) / (flops / (cublas_us * 1e3)),
                }))
            };

            let r_tiled16 = run_noble_gemm(
                &tiled16_ptx,
                "noble_ptx_gemm_tiled16",
                (16, 16, 1),
                16,
                16,
                true,
            )?;
            let r_regtile64 = run_noble_gemm(
                regtile64_ptx,
                "noble_ptx_gemm_regtile64",
                (16, 16, 1),
                64,
                64,
                true,
            )?;
            let r_tc_tf32 = run_noble_gemm(
                tc_tf32_ptx,
                "noble_ptx_gemm_tc_tf32",
                (32, 4, 1),
                32,
                32,
                false, // TF32 uses 10-bit mantissa hardware MMA; logged honestly alongside exact diff
            )?;

            shape_results.push(json!({
                "shape_label": label,
                "m": m,
                "k": k,
                "n": n,
                "max_abs_a": max_abs_a,
                "max_abs_b": max_abs_b,
                "certificate_blake3": cert_blake3,
                "cert_max_abs_rounding_error": cert_bound,
                "swarm_cuda_cublas": {
                    "avg_us": cublas_us,
                    "gflops": flops / (cublas_us * 1e3),
                    "max_abs_diff_vs_f64": cublas_par.max_abs_diff,
                    "min_row_cos_vs_f64": cublas_par.min_row_cos,
                    "global_cos_vs_f64": cublas_par.global_cos,
                    "all_elements_within_cert": cublas_par.elements_within_bound == cublas_par.total_elements,
                },
                "noble_tiled16_llvm_nvptx": r_tiled16,
                "noble_regtile64_ptx80": r_regtile64,
                "noble_tensorcore_tf32_ptx80": r_tc_tf32,
            }));
        }

        Ok(json!({
            "omitted_input_relation_refused": omitted_rel_refused,
            "shapes": shape_results,
        }))
    }

    // ---- Part 2C: Certified Full RWKV-7 Layer (`lower_rwkv7_layer`) Shootout ----

    pub fn run_part2c_rwkv7_layer_shootout(
        engine: &SwarmGpuEngine,
        lower_bin: &Path,
        real_w: &RealRwkv7Layer0Weights,
        seed: u64,
        iters: usize,
    ) -> Result<Value> {
        let ctx = engine
            .cuda_context()
            .ok_or_else(|| anyhow::anyhow!("CUDA context required for Part 2C"))?;
        let cublas = engine
            .cublas()
            .ok_or_else(|| anyhow::anyhow!("cuBLAS handle required for Part 2C"))?;

        let d = real_w.d_model; // 2048
        let h = real_w.n_heads; // 32
        let n = real_w.head_dim; // 64
        let f = real_w.d_ffn; // 8192
        let t_seq = 32usize;
        let eps = 1e-4f64;

        // Fail-closed negative control: omitted input_relation MUST be refused!
        let (rc_neg, neg_resp) = invoke_json_tool(
            lower_bin,
            &json!({
                "mode": "lower-rwkv7-layer",
                "seed": seed,
                "input_relation": null,
                "config": {
                    "seq_len": t_seq, "d_model": d, "n_heads": h, "d_ffn": f,
                    "eps": eps, "max_abs_x": 0.5, "max_abs_w": 0.00390625, "max_abs_gamma": 1.0,
                }
            }),
        )?;
        let omitted_rel_refused = rc_neg != 0 || neg_resp["status"].as_str() == Some("error");
        if !omitted_rel_refused {
            bail!("NGRAPH-ERR-01 fail-closed failure: lower-rwkv7-layer accepted null input_relation!");
        }

        let x_base = &real_w.x_tokens[..t_seq * d];
        let raw_max_w = [
            &real_w.wr,
            &real_w.ww,
            &real_w.wk,
            &real_w.wv,
            &real_w.wo,
            &real_w.wfu,
            &real_w.wfd,
        ]
        .iter()
        .flat_map(|v| v.iter())
        .fold(0.0f64, |acc, &x| acc.max((x as f64).abs()));
        let raw_max_x = x_base
            .iter()
            .fold(0.0f64, |acc, &x| acc.max((x as f64).abs()));
        let raw_max_gamma = real_w
            .g1
            .iter()
            .chain(real_w.g2.iter())
            .fold(0.0f64, |acc, &x| acc.max((x as f64).abs()));

        // Honest real-checkpoint audit: query NGRAPH-ERR-01 on raw unscaled RWKV7-G1j-1.5B Layer-0 outliers.
        let (rc_raw, raw_cert_resp) = invoke_json_tool(
            lower_bin,
            &json!({
                "mode": "lower-rwkv7-layer",
                "seed": seed,
                "input_relation": { "kind": "exact-dyadic" },
                "config": {
                    "seq_len": t_seq,
                    "d_model": d,
                    "n_heads": h,
                    "d_ffn": f,
                    "eps": eps,
                    "max_abs_x": raw_max_x,
                    "max_abs_w": raw_max_w,
                    "max_abs_gamma": raw_max_gamma,
                }
            }),
        )?;
        let raw_unscaled_cert_audit = json!({
            "raw_max_abs_x": raw_max_x,
            "raw_max_abs_w": raw_max_w,
            "raw_max_abs_gamma": raw_max_gamma,
            "certified_without_rescaling": rc_raw == 0 && raw_cert_resp.get("error_cert").is_some(),
            "fail_closed_refusal_reason": raw_cert_resp.get("error").and_then(Value::as_str),
        });

        let scale_q64 = (0.015625f64 / raw_max_w.max(1e-9)) as f32;
        let scale_q256 = (0.00390625f64 / raw_max_w.max(1e-9)) as f32;
        let gamma_scale = (1.0f64 / raw_max_gamma.max(1.0)) as f32;

        let mut profile_results = Vec::new();
        let mut cached_layer_ptx: Option<(String, String)> = None;
        for (profile_name, w_scale, g_scale, expect_cert) in [
            (
                "real_rwkv7_g1j_1_5b_layer0_certified_w_q64",
                scale_q64,
                gamma_scale,
                true,
            ),
            (
                "real_rwkv7_g1j_1_5b_layer0_certified_w_q256_tight",
                scale_q256,
                gamma_scale,
                true,
            ),
            (
                "real_rwkv7_g1j_1_5b_layer0_raw_unscaled_empirical",
                1.0f32,
                1.0f32,
                false,
            ),
        ] {
            let scale_vec = |v: &[f32], s: f32| -> Vec<f32> {
                if (s - 1.0).abs() < 1e-12 {
                    v.to_vec()
                } else {
                    v.iter().map(|&x| x * s).collect()
                }
            };
            let g1 = scale_vec(&real_w.g1, g_scale);
            let g2 = scale_vec(&real_w.g2, g_scale);
            let wr = scale_vec(&real_w.wr, w_scale);
            let ww = scale_vec(&real_w.ww, w_scale);
            let wk = scale_vec(&real_w.wk, w_scale);
            let wv = scale_vec(&real_w.wv, w_scale);
            let wo = scale_vec(&real_w.wo, w_scale);
            let wfu = scale_vec(&real_w.wfu, w_scale);
            let wfd = scale_vec(&real_w.wfd, w_scale);

            let max_abs_x = x_base
                .iter()
                .fold(0.0f64, |acc, &x| acc.max((x as f64).abs()));
            let max_abs_gamma = g1
                .iter()
                .chain(g2.iter())
                .fold(0.0f64, |acc, &x| acc.max((x as f64).abs()));
            let max_abs_w = [&wr, &ww, &wk, &wv, &wo, &wfu, &wfd]
                .iter()
                .flat_map(|v| v.iter())
                .fold(0.0f64, |acc, &x| acc.max((x as f64).abs()));

            let (cert_final_err, cert_blake3, cert_stages, ptx_src, ptx_blake3) = if expect_cert {
                let (rc, bundle) = invoke_json_tool(
                    lower_bin,
                    &json!({
                        "mode": "lower-rwkv7-layer",
                        "seed": seed,
                        "input_relation": { "kind": "exact-dyadic" },
                        "config": {
                            "seq_len": t_seq,
                            "d_model": d,
                            "n_heads": h,
                            "d_ffn": f,
                            "eps": eps,
                            "max_abs_x": max_abs_x,
                            "max_abs_w": max_abs_w,
                            "max_abs_gamma": max_abs_gamma,
                        }
                    }),
                )?;
                if rc != 0 {
                    bail!("lower-rwkv7-layer failed for {profile_name}: {bundle}");
                }
                let ferr = bundle["error_cert"]["final_max_abs_error"]
                    .as_f64()
                    .ok_or_else(|| anyhow::anyhow!("missing final_max_abs_error"))?;
                let cbl = bundle["error_cert"]["certificate_blake3"]
                    .as_str()
                    .unwrap_or_default()
                    .to_string();
                let stages = bundle["error_cert"]["stages"].clone();
                let ptx = bundle["nvptx_layer_ptx"]
                    .as_str()
                    .ok_or_else(|| anyhow::anyhow!("missing nvptx_layer_ptx"))?
                    .to_string();
                let pbl = blake3_str(&ptx);
                cached_layer_ptx = Some((ptx.clone(), pbl.clone()));
                (Some(ferr), Some(cbl), stages, ptx, pbl)
            } else {
                let (ptx, pbl) = cached_layer_ptx
                    .clone()
                    .ok_or_else(|| anyhow::anyhow!("missing cached layer PTX for raw empirical check"))?;
                (None, None, json!([]), ptx, pbl)
            };

            let pmod = NoblePtxModule::load_ptx(ctx, &ptx_src)?;
            let fn_rn = pmod.get_function("noble_rwkv7_rmsnorm")?;
            let fn_gemm = pmod.get_function("noble_rwkv7_gemm16")?;
            let fn_wkv = pmod.get_function("noble_rwkv7_wkv7_scan")?;
            let fn_sq = pmod.get_function("noble_rwkv7_sqrelu")?;
            let fn_add = pmod.get_function("noble_rwkv7_add_resid")?;

            // Upload weights & inputs to GPU once
            let d_x = CudaBuf::from_slice(ctx, x_base).map_err(|e| anyhow::anyhow!("{e}"))?;
            let d_g1 = CudaBuf::from_slice(ctx, &g1).map_err(|e| anyhow::anyhow!("{e}"))?;
            let d_g2 = CudaBuf::from_slice(ctx, &g2).map_err(|e| anyhow::anyhow!("{e}"))?;
            let d_wr = CudaBuf::from_slice(ctx, &wr).map_err(|e| anyhow::anyhow!("{e}"))?;
            let d_ww = CudaBuf::from_slice(ctx, &ww).map_err(|e| anyhow::anyhow!("{e}"))?;
            let d_wk = CudaBuf::from_slice(ctx, &wk).map_err(|e| anyhow::anyhow!("{e}"))?;
            let d_wv = CudaBuf::from_slice(ctx, &wv).map_err(|e| anyhow::anyhow!("{e}"))?;
            let d_wo = CudaBuf::from_slice(ctx, &wo).map_err(|e| anyhow::anyhow!("{e}"))?;
            let d_wfu = CudaBuf::from_slice(ctx, &wfu).map_err(|e| anyhow::anyhow!("{e}"))?;
            let d_wfd = CudaBuf::from_slice(ctx, &wfd).map_err(|e| anyhow::anyhow!("{e}"))?;

            let d_h1 = CudaBuf::alloc(ctx, t_seq * d).map_err(|e| anyhow::anyhow!("{e}"))?;
            let mut d_r = CudaBuf::alloc(ctx, t_seq * d).map_err(|e| anyhow::anyhow!("{e}"))?;
            let mut d_w = CudaBuf::alloc(ctx, t_seq * d).map_err(|e| anyhow::anyhow!("{e}"))?;
            let mut d_k = CudaBuf::alloc(ctx, t_seq * d).map_err(|e| anyhow::anyhow!("{e}"))?;
            let mut d_v = CudaBuf::alloc(ctx, t_seq * d).map_err(|e| anyhow::anyhow!("{e}"))?;
            let d_s = CudaBuf::alloc(ctx, h * n * n).map_err(|e| anyhow::anyhow!("{e}"))?;
            let d_yw = CudaBuf::alloc(ctx, t_seq * d).map_err(|e| anyhow::anyhow!("{e}"))?;
            let d_tmp = CudaBuf::alloc(ctx, t_seq * d).map_err(|e| anyhow::anyhow!("{e}"))?;
            let mut d_x1 = CudaBuf::alloc(ctx, t_seq * d).map_err(|e| anyhow::anyhow!("{e}"))?;
            let d_h2 = CudaBuf::alloc(ctx, t_seq * d).map_err(|e| anyhow::anyhow!("{e}"))?;
            let mut d_u = CudaBuf::alloc(ctx, t_seq * f).map_err(|e| anyhow::anyhow!("{e}"))?;
            let d_u2 = CudaBuf::alloc(ctx, t_seq * f).map_err(|e| anyhow::anyhow!("{e}"))?;
            let mut d_yout = CudaBuf::alloc(ctx, t_seq * d).map_err(|e| anyhow::anyhow!("{e}"))?;

            let u_t = t_seq as u32;
            let u_d = d as u32;
            let u_n = n as u32;
            let u_f = f as u32;
            let u_td = (t_seq * d) as u32;
            let u_tf = (t_seq * f) as u32;
            let eps_f32 = eps as f32;
            let gx_d = u_d.div_ceil(16);
            let gy_t = u_t.div_ceil(16);
            let gx_f = u_f.div_ceil(16);
            let g_td = u_td.div_ceil(256);
            let g_tf = u_tf.div_ceil(256);

            let run_noble_layer_once = || -> Result<()> {
                let mut px = d_x.as_dptr();
                let mut pg1 = d_g1.as_dptr();
                let mut pg2 = d_g2.as_dptr();
                let mut pwr = d_wr.as_dptr();
                let mut pww = d_ww.as_dptr();
                let mut pwk = d_wk.as_dptr();
                let mut pwv = d_wv.as_dptr();
                let mut pwo = d_wo.as_dptr();
                let mut pwfu = d_wfu.as_dptr();
                let mut pwfd = d_wfd.as_dptr();
                let mut ph1 = d_h1.as_dptr();
                let mut pr = d_r.as_dptr();
                let mut pw = d_w.as_dptr();
                let mut pk = d_k.as_dptr();
                let mut pv = d_v.as_dptr();
                let mut ps = d_s.as_dptr();
                let mut pyw = d_yw.as_dptr();
                let mut ptmp = d_tmp.as_dptr();
                let mut px1 = d_x1.as_dptr();
                let mut ph2 = d_h2.as_dptr();
                let mut pu = d_u.as_dptr();
                let mut pyout = d_yout.as_dptr();
                let mut mt = u_t;
                let mut md = u_d;
                let mut mn = u_n;
                let mut mf = u_f;
                let mut mtd = u_td;
                let mut mtf = u_tf;
                let mut meps = eps_f32;

                unsafe {
                    let mut a_rn1: [*mut c_void; 6] = [
                        &mut px as *mut _ as *mut c_void,
                        &mut pg1 as *mut _ as *mut c_void,
                        &mut ph1 as *mut _ as *mut c_void,
                        &mut mt as *mut _ as *mut c_void,
                        &mut md as *mut _ as *mut c_void,
                        &mut meps as *mut _ as *mut c_void,
                    ];
                    pmod.launch_async(fn_rn, (u_t, 1, 1), (1, 1, 1), &mut a_rn1)?;

                    for (w_ptr, out_ptr) in [
                        (&mut pwr, &mut pr),
                        (&mut pww, &mut pw),
                        (&mut pwk, &mut pk),
                        (&mut pwv, &mut pv),
                    ] {
                        let mut ag: [*mut c_void; 6] = [
                            &mut ph1 as *mut _ as *mut c_void,
                            w_ptr as *mut _ as *mut c_void,
                            out_ptr as *mut _ as *mut c_void,
                            &mut mt as *mut _ as *mut c_void,
                            &mut md as *mut _ as *mut c_void,
                            &mut md as *mut _ as *mut c_void,
                        ];
                        pmod.launch_async(fn_gemm, (gx_d, gy_t, 1), (16, 16, 1), &mut ag)?;
                    }

                    let mut a_wkv: [*mut c_void; 9] = [
                        &mut pr as *mut _ as *mut c_void,
                        &mut pw as *mut _ as *mut c_void,
                        &mut pk as *mut _ as *mut c_void,
                        &mut pv as *mut _ as *mut c_void,
                        &mut ps as *mut _ as *mut c_void,
                        &mut pyw as *mut _ as *mut c_void,
                        &mut mt as *mut _ as *mut c_void,
                        &mut md as *mut _ as *mut c_void,
                        &mut mn as *mut _ as *mut c_void,
                    ];
                    pmod.launch_async(fn_wkv, (h as u32, 1, 1), (u_n, 1, 1), &mut a_wkv)?;

                    let mut a_go: [*mut c_void; 6] = [
                        &mut pyw as *mut _ as *mut c_void,
                        &mut pwo as *mut _ as *mut c_void,
                        &mut ptmp as *mut _ as *mut c_void,
                        &mut mt as *mut _ as *mut c_void,
                        &mut md as *mut _ as *mut c_void,
                        &mut md as *mut _ as *mut c_void,
                    ];
                    pmod.launch_async(fn_gemm, (gx_d, gy_t, 1), (16, 16, 1), &mut a_go)?;

                    let mut a_ad1: [*mut c_void; 4] = [
                        &mut px as *mut _ as *mut c_void,
                        &mut ptmp as *mut _ as *mut c_void,
                        &mut px1 as *mut _ as *mut c_void,
                        &mut mtd as *mut _ as *mut c_void,
                    ];
                    pmod.launch_async(fn_add, (g_td, 1, 1), (256, 1, 1), &mut a_ad1)?;

                    let mut a_rn2: [*mut c_void; 6] = [
                        &mut px1 as *mut _ as *mut c_void,
                        &mut pg2 as *mut _ as *mut c_void,
                        &mut ph2 as *mut _ as *mut c_void,
                        &mut mt as *mut _ as *mut c_void,
                        &mut md as *mut _ as *mut c_void,
                        &mut meps as *mut _ as *mut c_void,
                    ];
                    pmod.launch_async(fn_rn, (u_t, 1, 1), (1, 1, 1), &mut a_rn2)?;

                    let mut a_gfu: [*mut c_void; 6] = [
                        &mut ph2 as *mut _ as *mut c_void,
                        &mut pwfu as *mut _ as *mut c_void,
                        &mut pu as *mut _ as *mut c_void,
                        &mut mt as *mut _ as *mut c_void,
                        &mut md as *mut _ as *mut c_void,
                        &mut mf as *mut _ as *mut c_void,
                    ];
                    pmod.launch_async(fn_gemm, (gx_f, gy_t, 1), (16, 16, 1), &mut a_gfu)?;

                    let mut a_sq: [*mut c_void; 2] = [
                        &mut pu as *mut _ as *mut c_void,
                        &mut mtf as *mut _ as *mut c_void,
                    ];
                    pmod.launch_async(fn_sq, (g_tf, 1, 1), (256, 1, 1), &mut a_sq)?;

                    let mut a_gfd: [*mut c_void; 6] = [
                        &mut pu as *mut _ as *mut c_void,
                        &mut pwfd as *mut _ as *mut c_void,
                        &mut ptmp as *mut _ as *mut c_void,
                        &mut mt as *mut _ as *mut c_void,
                        &mut mf as *mut _ as *mut c_void,
                        &mut md as *mut _ as *mut c_void,
                    ];
                    pmod.launch_async(fn_gemm, (gx_d, gy_t, 1), (16, 16, 1), &mut a_gfd)?;

                    let mut a_ad2: [*mut c_void; 4] = [
                        &mut px1 as *mut _ as *mut c_void,
                        &mut ptmp as *mut _ as *mut c_void,
                        &mut pyout as *mut _ as *mut c_void,
                        &mut mtd as *mut _ as *mut c_void,
                    ];
                    pmod.launch_async(fn_add, (g_td, 1, 1), (256, 1, 1), &mut a_ad2)?;
                }
                Ok(())
            };

            // Warmup + parity capture + timed benchmark for Noble NVPTX 5-kernel RWKV-7 Layer
            run_noble_layer_once()?;
            ctx.synchronize().map_err(|e| anyhow::anyhow!("{e}"))?;
            let noble_yout = d_yout.to_vec().map_err(|e| anyhow::anyhow!("{e}"))?;
            let tn0 = Instant::now();
            for _ in 0..iters {
                run_noble_layer_once()?;
            }
            ctx.synchronize().map_err(|e| anyhow::anyhow!("{e}"))?;
            let noble_avg_us = tn0.elapsed().as_secs_f64() * 1e6 / (iters as f64);

            // Handwritten `swarm-cuda` Hybrid-Primitive Layer on the exact same formula:
            // `qwen3_rmsnorm_f32` + cuBLAS `sgemm_row_major` + `noble_rwkv7_wkv7_scan` + `squared_relu_f32` + `vector_add_f32`
            let mut run_swarm_layer_once = || -> Result<()> {
                let mut px = d_x.as_dptr();
                let mut pg1 = d_g1.as_dptr();
                let mut ph1 = d_h1.as_dptr();
                let mut it_i = t_seq as i32;
                let mut id_i = d as i32;
                let mut meps = eps_f32;
                let mut a_rn1: [*mut c_void; 6] = [
                    &mut px as *mut _ as *mut c_void,
                    &mut pg1 as *mut _ as *mut c_void,
                    &mut ph1 as *mut _ as *mut c_void,
                    &mut it_i as *mut _ as *mut c_void,
                    &mut id_i as *mut _ as *mut c_void,
                    &mut meps as *mut _ as *mut c_void,
                ];
                unsafe {
                    ctx.launch_kernel_async(
                        "qwen3_rmsnorm_f32",
                        (u_t, 1, 1),
                        (256, 1, 1),
                        0,
                        &mut a_rn1,
                    )
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                }
                cublas
                    .sgemm_row_major(t_seq, d, d, 1.0, &d_h1, &d_wr, 0.0, &mut d_r)
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                cublas
                    .sgemm_row_major(t_seq, d, d, 1.0, &d_h1, &d_ww, 0.0, &mut d_w)
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                cublas
                    .sgemm_row_major(t_seq, d, d, 1.0, &d_h1, &d_wk, 0.0, &mut d_k)
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                cublas
                    .sgemm_row_major(t_seq, d, d, 1.0, &d_h1, &d_wv, 0.0, &mut d_v)
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                let mut pr = d_r.as_dptr();
                let mut pw = d_w.as_dptr();
                let mut pk = d_k.as_dptr();
                let mut pv = d_v.as_dptr();
                let mut ps = d_s.as_dptr();
                let mut pyw = d_yw.as_dptr();
                let mut mt = u_t;
                let mut md = u_d;
                let mut mn = u_n;
                let mut a_wkv: [*mut c_void; 9] = [
                    &mut pr as *mut _ as *mut c_void,
                    &mut pw as *mut _ as *mut c_void,
                    &mut pk as *mut _ as *mut c_void,
                    &mut pv as *mut _ as *mut c_void,
                    &mut ps as *mut _ as *mut c_void,
                    &mut pyw as *mut _ as *mut c_void,
                    &mut mt as *mut _ as *mut c_void,
                    &mut md as *mut _ as *mut c_void,
                    &mut mn as *mut _ as *mut c_void,
                ];
                unsafe {
                    pmod.launch_async(fn_wkv, (h as u32, 1, 1), (u_n, 1, 1), &mut a_wkv)?;
                }
                cublas
                    .sgemm_row_major(t_seq, d, d, 1.0, &d_yw, &d_wo, 0.0, &mut d_x1)
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                let mut px1 = d_x1.as_dptr();
                let mut px_in = d_x.as_dptr();
                let mut itd = u_td as i32;
                let mut a_vadd1: [*mut c_void; 3] = [
                    &mut px1 as *mut _ as *mut c_void,
                    &mut px_in as *mut _ as *mut c_void,
                    &mut itd as *mut _ as *mut c_void,
                ];
                unsafe {
                    ctx.launch_kernel_async(
                        "vector_add_f32",
                        (g_td, 1, 1),
                        (256, 1, 1),
                        0,
                        &mut a_vadd1,
                    )
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                }
                let mut pg2 = d_g2.as_dptr();
                let mut ph2 = d_h2.as_dptr();
                let mut a_rn2: [*mut c_void; 6] = [
                    &mut px1 as *mut _ as *mut c_void,
                    &mut pg2 as *mut _ as *mut c_void,
                    &mut ph2 as *mut _ as *mut c_void,
                    &mut it_i as *mut _ as *mut c_void,
                    &mut id_i as *mut _ as *mut c_void,
                    &mut meps as *mut _ as *mut c_void,
                ];
                unsafe {
                    ctx.launch_kernel_async(
                        "qwen3_rmsnorm_f32",
                        (u_t, 1, 1),
                        (256, 1, 1),
                        0,
                        &mut a_rn2,
                    )
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                }
                cublas
                    .sgemm_row_major(t_seq, f, d, 1.0, &d_h2, &d_wfu, 0.0, &mut d_u)
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                let mut pu = d_u.as_dptr();
                let mut pu2 = d_u2.as_dptr();
                let mut itf = u_tf as i32;
                let mut a_sq: [*mut c_void; 3] = [
                    &mut pu as *mut _ as *mut c_void,
                    &mut pu2 as *mut _ as *mut c_void,
                    &mut itf as *mut _ as *mut c_void,
                ];
                unsafe {
                    ctx.launch_kernel_async(
                        "squared_relu_f32",
                        (g_tf, 1, 1),
                        (256, 1, 1),
                        0,
                        &mut a_sq,
                    )
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                }
                cublas
                    .sgemm_row_major(t_seq, d, f, 1.0, &d_u2, &d_wfd, 0.0, &mut d_yout)
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                let mut pyout = d_yout.as_dptr();
                let mut a_vadd2: [*mut c_void; 3] = [
                    &mut pyout as *mut _ as *mut c_void,
                    &mut px1 as *mut _ as *mut c_void,
                    &mut itd as *mut _ as *mut c_void,
                ];
                unsafe {
                    ctx.launch_kernel_async(
                        "vector_add_f32",
                        (g_td, 1, 1),
                        (256, 1, 1),
                        0,
                        &mut a_vadd2,
                    )
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                }
                Ok(())
            };

            run_swarm_layer_once()?;
            ctx.synchronize().map_err(|e| anyhow::anyhow!("{e}"))?;
            let ts0 = Instant::now();
            for _ in 0..iters {
                run_swarm_layer_once()?;
            }
            ctx.synchronize().map_err(|e| anyhow::anyhow!("{e}"))?;
            let swarm_avg_us = ts0.elapsed().as_secs_f64() * 1e6 / (iters as f64);
            drop(run_swarm_layer_once);
            let swarm_yout = d_yout.to_vec().map_err(|e| anyhow::anyhow!("{e}"))?;

            // Exact FP64 golden reference across all 32 * 2048 = 65,536 elements
            let ref64 = exact_f64_rwkv7_layer(
                x_base, &g1, &g2, &wr, &ww, &wk, &wv, &wo, &wfu, &wfd, t_seq, d, h, f, eps,
            );
            let check_bound = cert_final_err.unwrap_or(f64::INFINITY);
            let noble_par = compare_f32_vs_f64(&noble_yout, &ref64, t_seq, d, check_bound);
            let swarm_par = compare_f32_vs_f64(&swarm_yout, &ref64, t_seq, d, check_bound);
            let (n_vs_s_max, n_vs_s_min_cos, n_vs_s_cos) =
                compare_f32_vs_f32(&noble_yout, &swarm_yout, t_seq, d);

            if let Some(ferr) = cert_final_err {
                if noble_par.elements_within_bound != noble_par.total_elements {
                    bail!(
                        "Noble RWKV-7 layer `{profile_name}` violated NGRAPH-ERR-01 final_max_abs_error: max={} > cert={ferr}",
                        noble_par.max_abs_diff
                    );
                }
            }

            let layer_flops = 2.0 * (t_seq as f64) * (5.0 * (d * d) as f64 + 2.0 * (d * f) as f64)
                + 4.0 * (t_seq * h * n * n) as f64;
            profile_results.push(json!({
                "profile": profile_name,
                "ngraph_err01_certified": expect_cert,
                "seq_len": t_seq,
                "d_model": d,
                "n_heads": h,
                "head_dim": n,
                "d_ffn": f,
                "weight_scale": w_scale,
                "gamma_scale": g_scale,
                "max_abs_x": max_abs_x,
                "max_abs_w": max_abs_w,
                "max_abs_gamma": max_abs_gamma,
                "certificate_blake3": cert_blake3,
                "ptx_blake3": ptx_blake3,
                "cert_final_max_abs_error": cert_final_err,
                "cert_stages": cert_stages,
                "noble_nvptx_layer": {
                    "all_elements_within_ngraph_err01": cert_final_err.map(|_| noble_par.elements_within_bound == noble_par.total_elements),
                    "elements_within_cert": noble_par.elements_within_bound,
                    "total_elements": noble_par.total_elements,
                    "max_abs_diff_vs_f64": noble_par.max_abs_diff,
                    "mean_abs_diff_vs_f64": noble_par.mean_abs_diff,
                    "min_token_cos_vs_f64": noble_par.min_row_cos,
                    "global_cos_vs_f64": noble_par.global_cos,
                    "avg_us": noble_avg_us,
                    "us_per_token": noble_avg_us / (t_seq as f64),
                    "tok_per_sec": (t_seq as f64) * 1e6 / noble_avg_us,
                    "gflops": layer_flops / (noble_avg_us * 1e3),
                },
                "swarm_cuda_cublas_layer": {
                    "all_elements_within_ngraph_err01": cert_final_err.map(|_| swarm_par.elements_within_bound == swarm_par.total_elements),
                    "max_abs_diff_vs_f64": swarm_par.max_abs_diff,
                    "mean_abs_diff_vs_f64": swarm_par.mean_abs_diff,
                    "min_token_cos_vs_f64": swarm_par.min_row_cos,
                    "global_cos_vs_f64": swarm_par.global_cos,
                    "avg_us": swarm_avg_us,
                    "us_per_token": swarm_avg_us / (t_seq as f64),
                    "tok_per_sec": (t_seq as f64) * 1e6 / swarm_avg_us,
                    "gflops": layer_flops / (swarm_avg_us * 1e3),
                },
                "noble_vs_swarm_cuda": {
                    "max_abs_diff": n_vs_s_max,
                    "min_token_cos": n_vs_s_min_cos,
                    "global_cos": n_vs_s_cos,
                    "cublas_speedup_over_noble_gemm16": noble_avg_us / swarm_avg_us.max(1e-6),
                }
            }));
        }

        Ok(json!({
            "omitted_input_relation_refused": omitted_rel_refused,
            "raw_unscaled_layer0_ngraph_err01_audit": raw_unscaled_cert_audit,
            "profiles": profile_results,
        }))
    }

    // ---- Part 2D: Live End-to-End `RWKV7-G1j-1.5B` Inference Parity, Split-Plane Control, & 12/12 Retention ----

    fn eval_retention_anchor_gpu(
        model: &mut ResidentRwkv7G1jModel,
        tokenizer: &RwkvTokenizer,
        probes: &[RetentionProbe],
    ) -> Result<(usize, Vec<bool>, Vec<Vec<u32>>, f64)> {
        let t0 = Instant::now();
        let prompt_ids: Vec<Vec<u32>> = probes
            .iter()
            .map(|r| tokenizer.encode(&retention_chat_prompt(&r.prompt)))
            .collect();
        let gen_ids = model
            .generate_greedy_batch(&prompt_ids, 64, &[0])
            .map_err(|e| anyhow::anyhow!("retention anchor generate_greedy_batch: {e}"))?;
        let mut passed_vec = Vec::with_capacity(probes.len());
        let mut passed = 0usize;
        for (ids, p) in gen_ids.iter().zip(probes.iter()) {
            let bytes = tokenizer.decode_bytes(ids).unwrap_or_default();
            let mut txt = String::from_utf8_lossy(&bytes).into_owned();
            if let Some(pos) = txt.find("\n\nUser:") {
                txt.truncate(pos);
            }
            let ok = parse_llm_integer_answer(&txt) == Some(p.expected_answer);
            if ok {
                passed += 1;
            }
            passed_vec.push(ok);
        }
        Ok((passed, passed_vec, gen_ids, t0.elapsed().as_secs_f64()))
    }

    pub fn run_part2d_live_rwkv7_inference_parity(
        engine: &SwarmGpuEngine,
        stepper_bin: &Path,
        rwkv7_dir: &Path,
        decode_steps: usize,
    ) -> Result<Value> {
        let t_load = Instant::now();
        let mut model =
            ResidentRwkv7G1jModel::load_safetensors_dir(engine, rwkv7_dir, None, None, 1.0)
                .map_err(|e| anyhow::anyhow!("load RWKV7-G1j-1.5B: {e}"))?;
        model
            .load_lm_head(rwkv7_dir)
            .map_err(|e| anyhow::anyhow!("load RWKV7-G1j-1.5B lm_head: {e}"))?;
        let load_secs = t_load.elapsed().as_secs_f64();
        let tokenizer = RwkvTokenizer::from_g1j_file(&rwkv7_dir.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("load RWKV7 tokenizer: {e}"))?;

        // 1. Live Split-Plane Control-Gated Batch Scaling (`B = 1, 64, 512, 683, 1024, 2048`)
        let mut batch_bench = Vec::new();
        for &b in DEFAULT_S4_LIVE_GPU_BATCHES {
            // Gate dispatch via live `noble-stepper` `verify-cuda-plan` (`IndexWidth::I64`)
            let plan = build_valid_sync_plan(b as u64, model.num_layers() as u64);
            let (_, plan_resp) = invoke_json_tool(
                stepper_bin,
                &json!({
                    "mode": "verify-cuda-plan",
                    "ops": plan,
                    "index_width": "i64",
                }),
            )?;
            if plan_resp["verified"].as_bool() != Some(true) {
                bail!("split-plane control gate rejected live GPU batch B={b}: {plan_resp}");
            }
            let receipt_blake3 = plan_resp["receipt"]["host_leaf_receipt_blake3"]
                .as_str()
                .unwrap_or_default()
                .to_string();

            let mut bstate = model
                .alloc_gpu_batch_state(b)
                .map_err(|e| anyhow::anyhow!("alloc_gpu_batch_state(B={b}): {e}"))?;
            let state_bytes = model.batch_state_bytes(b);
            let mut toks: Vec<u32> = (0..b).map(|i| 100 + (i as u32 % 500)).collect();
            // Warmup step
            toks = model
                .step_gpu_batch_argmax(&mut bstate, &toks)
                .map_err(|e| anyhow::anyhow!("warmup step_gpu_batch_argmax(B={b}): {e}"))?;
            let t0 = Instant::now();
            for _ in 0..decode_steps {
                toks = model
                    .step_gpu_batch_argmax(&mut bstate, &toks)
                    .map_err(|e| anyhow::anyhow!("step_gpu_batch_argmax(B={b}): {e}"))?;
            }
            let elapsed_s = t0.elapsed().as_secs_f64();
            let us_per_step = elapsed_s * 1e6 / (decode_steps as f64);
            let tok_per_sec = ((b * decode_steps) as f64) / elapsed_s.max(1e-9);
            drop(bstate);
            let _ = model.shrink_transient_scratch();

            batch_bench.push(json!({
                "batch_size": b,
                "num_layers": model.num_layers(),
                "split_plane_i64_verified": true,
                "split_plane_receipt_blake3": receipt_blake3,
                "gpu_state_bytes": state_bytes,
                "exceeds_wave_s2_b683_i32_boundary": b >= 683,
                "decode_steps": decode_steps,
                "us_per_step": us_per_step,
                "tok_per_sec": tok_per_sec,
                "sample_final_token_0": toks[0],
            }));
        }

        // 2. 24L Baseline `12/12` Retention Anchor + 4 Deterministic Logit Probes
        let probes = build_eval_retention_probes();
        let (ret_24l_passed, ret_24l_vec, ret_24l_gen_ids, ret_24l_secs) =
            eval_retention_anchor_gpu(&mut model, &tokenizer, &probes)?;
        let logit_prompts = [
            "User: Compute 18 * 6 + 15.\n\nAssistant:",
            "User: What is 2^10?\n\nAssistant:",
            "User: Summarize linear recurrence in one sentence.\n\nAssistant:",
            "User: Write a Rust function returning x + 1.\n\nAssistant:",
        ];
        let mut logits_24l = Vec::new();
        let mut argmax_24l = Vec::new();
        for p in logit_prompts {
            let ids = tokenizer.encode(p);
            let mut st = model.zero_state();
            let lg = model
                .forward_last_logits_step(&mut st, &ids)
                .map_err(|e| anyhow::anyhow!("24L forward_last_logits_step: {e}"))?;
            let top = lg
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i as u32)
                .unwrap_or(0);
            argmax_24l.push(top);
            logits_24l.push(lg);
        }

        // 3. Certify `24L -> 26L` via `noble-stepper` (`mode: "rwkv-surgery"`) & Apply Live Identity Graft!
        let (_, surg_resp) = invoke_json_tool(
            stepper_bin,
            &json!({
                "mode": "rwkv-surgery",
                "base_layers": 24,
                "extra_layers": 2,
                "batch_size": 2048,
                "dim": 16,
                "probes": [[1, -2, 3, -4, 5, -6, 7, -8, 9, -10, 11, -12, 13, -14, 15, -16]],
            }),
        )?;
        if surg_resp["surgery_report"]["exact_zero_drift"].as_bool() != Some(true) {
            bail!("noble-stepper refused 24L->26L zero-drift surgery before live graft");
        }
        model
            .insert_identity_layer(24)
            .map_err(|e| anyhow::anyhow!("insert_identity_layer(24): {e}"))?;
        model
            .insert_identity_layer(25)
            .map_err(|e| anyhow::anyhow!("insert_identity_layer(25): {e}"))?;
        if model.num_layers() != 26 {
            bail!("expected 26 layers after 24L->26L graft, got {}", model.num_layers());
        }

        // 4. Re-run exact same 4 Logit Probes & `12/12` Retention Anchor on `26L`!
        let mut max_logit_drift = 0.0f64;
        let mut min_logit_cos = 1.0f64;
        let mut argmax_exact_matches = 0usize;
        for (idx, p) in logit_prompts.iter().enumerate() {
            let ids = tokenizer.encode(p);
            let mut st = model.zero_state();
            let lg26 = model
                .forward_last_logits_step(&mut st, &ids)
                .map_err(|e| anyhow::anyhow!("26L forward_last_logits_step: {e}"))?;
            let top26 = lg26
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i as u32)
                .unwrap_or(0);
            if top26 == argmax_24l[idx] {
                argmax_exact_matches += 1;
            }
            for (&a, &b) in logits_24l[idx].iter().zip(lg26.iter()) {
                let d = ((a as f64) - (b as f64)).abs();
                if d > max_logit_drift {
                    max_logit_drift = d;
                }
            }
            let c = cosine_similarity(&logits_24l[idx], &lg26) as f64;
            if c < min_logit_cos {
                min_logit_cos = c;
            }
        }
        let (ret_26l_passed, ret_26l_vec, ret_26l_gen_ids, ret_26l_secs) =
            eval_retention_anchor_gpu(&mut model, &tokenizer, &probes)?;
        let exact_token_id_matches = ret_24l_gen_ids
            .iter()
            .zip(ret_26l_gen_ids.iter())
            .filter(|(a, b)| a == b)
            .count();

        Ok(json!({
            "model_architecture": "RWKV7-G1j-1.5B",
            "model_load_secs": load_secs,
            "base_layers": 24,
            "grafted_layers": model.num_layers(),
            "split_plane_batch_scaling_b1_to_b2048": batch_bench,
            "retention_anchor_24l": {
                "passed": ret_24l_passed,
                "total": probes.len(),
                "per_probe_pass": ret_24l_vec,
                "wall_secs": ret_24l_secs,
            },
            "retention_anchor_26l_post_graft": {
                "passed": ret_26l_passed,
                "total": probes.len(),
                "per_probe_pass": ret_26l_vec,
                "exact_token_id_match_vs_24l": exact_token_id_matches,
                "wall_secs": ret_26l_secs,
            },
            "live_24l_to_26l_birth_drift": {
                "noble_surgery_reflect_structural_hash": surg_resp["surgery_report"]["reflect_structural_hash"],
                "probe_count": logit_prompts.len(),
                "vocab_size": logits_24l[0].len(),
                "max_abs_logit_diff": max_logit_drift,
                "min_logit_cosine": min_logit_cos,
                "argmax_exact_matches": argmax_exact_matches,
                "exact_zero_drift": max_logit_drift == 0.0,
            },
        }))
    }
}

// ---------------------------------------------------------------------------
// Top-Level Wave S4 Entrypoint
// ---------------------------------------------------------------------------

pub fn run_noble_rwkv_selfhost_s4(cfg: &NobleRwkvSelfhostS4Config) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    assert_writable_s4_evidence_path(&cfg.out_path, "wave_s4_evidence_out")?;
    if cfg.gpu_wall_cap_secs > DEFAULT_S4_HARD_GPU_CAP_SECS {
        bail!(
            "gpu_wall_cap_secs ({}) exceeds binding 1,800s cap",
            cfg.gpu_wall_cap_secs
        );
    }

    let stepper_bin = cfg
        .noble_stepper_bin
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("--noble-stepper-bin is required"))?;
    let lower_bin = cfg
        .noble_gpu_lower_bin
        .as_deref()
        .ok_or_else(|| anyhow::anyhow!("--noble-gpu-lower-bin is required"))?;
    if !stepper_bin.is_file() {
        bail!("noble-stepper binary not found");
    }
    if !lower_bin.is_file() {
        bail!("noble-gpu-lower binary not found");
    }

    let t_total = Instant::now();
    let part1 = run_part1_rwkv_plane(stepper_bin)?;

    if cfg.pre_gpu_only {
        let report = sort_json_value(&json!({
            "format": WAVE_S4_FORMAT,
            "status": "pre_gpu_verified",
            "enabled": true,
            "pre_gpu_only": true,
            "timestamp_utc": Utc::now().to_rfc3339(),
            "regime": "certified_selfhosted_rwkv7_kernel_parity_shootout",
            "noble_commit": cfg.noble_commit,
            "rsilab_commit": cfg.rsilab_commit,
            "campaign_alpha_spent": 0.0,
            "alpha_spent": 0.0,
            "optimizer_updates": 0,
            "teacher_calls": 0,
            "python_in_inference_or_training": false,
            "writes_to_noble_repo": 0,
            "gpu_wall_secs": 0.0,
            "total_wall_secs": t_total.elapsed().as_secs_f64(),
            "part1_rwkv_plane_control": part1,
        }));
        assert_no_s4_host_leaks(&report)?;
        return Ok(report);
    }

    #[cfg(not(feature = "cuda"))]
    {
        let _ = lower_bin;
        bail!("Wave S4 live GPU execution requires building with `--features cuda`");
    }

    #[cfg(feature = "cuda")]
    {
        let rwkv7_dir = cfg
            .rwkv7_dir
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("--rwkv7-dir is required for live GPU verification"))?;
        let lower_sha256 = sha256_file_hex(lower_bin)?;
        let llvm = gpu_runtime::LlvmNvptxCompiler::load(cfg.libllvm_path.as_deref())?;
        let mode = if cfg.require_cuda {
            BackendMode::Cuda
        } else {
            BackendMode::Auto
        };
        let engine = SwarmGpuEngine::new(mode).map_err(|e| anyhow::anyhow!("CUDA init: {e}"))?;
        if !engine.is_cuda() {
            bail!("Wave S4 requires live CUDA GPU execution");
        }
        let device_name = engine.device_name().to_string();
        let cc = engine.compute_capability().unwrap_or((0, 0));

        let t_gpu = Instant::now();
        let real_w = gpu_runtime::extract_real_layer0_weights(rwkv7_dir, 64)?;
        let part2a = gpu_runtime::run_part2a_wkv7_scan_shootout(
            &engine,
            lower_bin,
            &llvm,
            &real_w,
            cfg.seed,
            cfg.bench_iters,
        )?;
        let part2b = gpu_runtime::run_part2b_gemm_shootout(
            &engine,
            lower_bin,
            &llvm,
            &real_w,
            cfg.seed,
            cfg.bench_iters,
        )?;
        let part2c = gpu_runtime::run_part2c_rwkv7_layer_shootout(
            &engine,
            lower_bin,
            &real_w,
            cfg.seed,
            cfg.bench_iters,
        )?;
        let part2d = gpu_runtime::run_part2d_live_rwkv7_inference_parity(
            &engine,
            stepper_bin,
            rwkv7_dir,
            cfg.live_decode_steps,
        )?;
        let gpu_wall_secs = t_gpu.elapsed().as_secs_f64();
        if gpu_wall_secs > cfg.gpu_wall_cap_secs {
            bail!(
                "Wave S4 GPU wall time {gpu_wall_secs:.2}s exceeded cap {:.1}s",
                cfg.gpu_wall_cap_secs
            );
        }

        let report = sort_json_value(&json!({
            "format": WAVE_S4_FORMAT,
            "status": "ok",
            "enabled": true,
            "pre_gpu_only": false,
            "timestamp_utc": Utc::now().to_rfc3339(),
            "regime": "certified_selfhosted_rwkv7_kernel_parity_shootout",
            "scope_qualifier": "Live NVIDIA GB10 CUDA hardware verification: noble-lang @ f6b609b7 (noble-stepper rwkv_plane + noble-gpu-lower NGRAPH-ERR-01 NVPTX) vs. handwritten swarm-cuda on RWKV7-G1j-1.5B",
            "noble_commit": cfg.noble_commit,
            "noble_gpu_lower_bin_sha256": lower_sha256,
            "rsilab_commit": cfg.rsilab_commit,
            "gpu_device": device_name,
            "gpu_compute_capability": format!("sm_{}{}", cc.0, cc.1),
            "rwkv7_safetensors_header_sha256": real_w.safetensors_header_sha256,
            "seed": cfg.seed,
            "bench_iters": cfg.bench_iters,
            "campaign_alpha_spent": 0.0,
            "alpha_spent": 0.0,
            "optimizer_updates": 0,
            "teacher_calls": 0,
            "python_in_inference_or_training": false,
            "writes_to_noble_repo": 0,
            "gpu_wall_secs": gpu_wall_secs,
            "gpu_wall_cap_secs": cfg.gpu_wall_cap_secs,
            "total_wall_secs": t_total.elapsed().as_secs_f64(),
            "part1_rwkv_plane_control": part1,
            "part2a_wkv7_bounded_scan_shootout": part2a,
            "part2b_gemm_tiled_regtile_tc_shootout": part2b,
            "part2c_full_rwkv7_layer_shootout": part2c,
            "part2d_live_rwkv7_1_5b_inference_and_graft_parity": part2d,
        }));

        assert_no_s4_host_leaks(&report)?;
        if let Some(parent) = cfg.out_path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&cfg.out_path, serde_json::to_string_pretty(&report)? + "\n")?;
        Ok(report)
    }
}

// ---------------------------------------------------------------------------
// Unit Tests (LinearResource refusal, B=683/2048/6144 u64 offsets, firewalls, f64 ref)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_disabled_report_governance_invariants() {
        let rep = disabled_report();
        assert_eq!(rep["status"], "disabled_default_off");
        assert_eq!(rep["enabled"], false);
        assert_eq!(rep["campaign_alpha_spent"], 0.0);
        assert_eq!(rep["optimizer_updates"], 0);
        assert_eq!(rep["teacher_calls"], 0);
        assert_eq!(rep["python_in_inference_or_training"], false);
        assert_eq!(rep["writes_to_noble_repo"], 0);
        assert_no_s4_host_leaks(&rep).unwrap();
    }

    #[test]
    fn test_batch_683_2048_6144_u64_offset_checks() {
        // B = 1, 64 fit inside i32 bytes & elements
        for &b in &[1u64, 64u64] {
            let desc = make_rwkv7_state_tensor_desc(
                b,
                RWKV7_G1J_BASE_LAYERS,
                RWKV7_G1J_STATE_ELEMS_PER_LAYER,
                PlaneDType::F32,
            );
            assert!(verify_tensor_bounds_local(&desc, PlaneIndexWidth::U32).is_ok());
            assert!(verify_tensor_bounds_local(&desc, PlaneIndexWidth::I64).is_ok());
        }
        // B = 683 is Wave S2's exact i32 element overflow (683 * 24 * 131072 = 2,148,532,224 > i32::MAX)
        // B = 2048 & 6144 exceed u32 elements too; ALL must fail U32 and pass I64!
        for &b in &[683u64, 1024u64, 2048u64, 6144u64] {
            let desc = make_rwkv7_state_tensor_desc(
                b,
                RWKV7_G1J_BASE_LAYERS,
                RWKV7_G1J_STATE_ELEMS_PER_LAYER,
                PlaneDType::F32,
            );
            let u32_res = verify_tensor_bounds_local(&desc, PlaneIndexWidth::U32);
            assert!(u32_res.is_err(), "U32 must reject overflow at B={b}");
            let (max_elem, end_byte) =
                verify_tensor_bounds_local(&desc, PlaneIndexWidth::I64).unwrap();
            let expected_elems = (b as u128) * 24 * 131_072;
            assert_eq!(max_elem, expected_elems - 1);
            assert_eq!(end_byte, expected_elems * 4);
        }
    }

    #[test]
    fn test_linear_resource_cuda_handle_refusals() {
        for &b in DEFAULT_S4_PART1_BATCHES {
            assert!(
                verify_linear_cuda_plan_local(
                    &build_valid_sync_plan(b, 24),
                    PlaneIndexWidth::I64
                )
                .is_ok()
            );
            assert!(
                verify_linear_cuda_plan_local(
                    &build_valid_async_plan(b, 26),
                    PlaneIndexWidth::I64
                )
                .is_ok()
            );
        }
        let controls = build_adversarial_control_plans();
        assert_eq!(controls.len(), 12);
        for (name, width, ops) in controls {
            let res = verify_linear_cuda_plan_local(&ops, width);
            assert!(
                res.is_err(),
                "adversarial control `{name}` must be statically refused"
            );
        }
    }

    #[test]
    fn test_s4_leak_firewall_and_write_path_firewall() {
        assert!(
            assert_writable_s4_evidence_path(Path::new(DEFAULT_S4_OUT_PATH), "evidence").is_ok()
        );
        for bad in [
            "/workspace/git/noble/foo.json",
            "noble/out.json",
            "runs/coord/r2/best/bundle/x.json",
            "crates/rsi-runner/src/x.json",
            "data/registry.jsonl",
        ] {
            assert!(
                assert_writable_s4_evidence_path(Path::new(bad), "test").is_err(),
                "must refuse protected path `{bad}`"
            );
        }
        let clean = json!({"device": "NVIDIA GB10", "status": "ok"});
        assert!(assert_no_s4_host_leaks(&clean).is_ok());
        for leak in [
            json!({"ip": "192.168.0.11"}),
            json!({"ts": "100.64.0.10"}),
            json!({"host": "spark-0001"}),
            json!({"path": "/tmp/wave-s4-noble-ro"}),
            json!({"home": concat!("/", "home/alice/model")}),
            json!({"store": "/nix/store/abc-llvm"}),
        ] {
            assert!(
                assert_no_s4_host_leaks(&leak).is_err(),
                "leak firewall must reject {leak}"
            );
        }
    }

    #[test]
    fn test_f64_reference_wkv7_and_layer_sanity() {
        let s0 = vec![0.5f32, -0.25f32];
        let w = vec![0.5f32, 0.5f32, 0.75f32, 0.75f32];
        let k = vec![1.0f32, 0.5f32, -0.5f32, 0.25f32];
        let v = vec![0.25f32, 0.5f32, 0.5f32, -0.5f32];
        let r = vec![1.0f32, 1.0f32, 1.0f32, 1.0f32];
        let (y, so) = exact_f64_wkv7_scan(&s0, &w, &k, &v, &r, 2, 2);
        // Lane 0: t=0: s=0.5*0.5 + 1*0.25 = 0.5; t=1: s=0.5*0.5 + 0.5*0.5 = 0.5
        assert!((y[0] - 0.5).abs() < 1e-12);
        assert!((so[0] - 0.5).abs() < 1e-12);
        // Micro layer check: D=8, H=2, F=16, T=2
        let x = vec![0.25f32; 16];
        let g = vec![1.0f32; 8];
        let wdd = vec![0.01f32; 64];
        let wdf = vec![0.01f32; 128];
        let out = exact_f64_rwkv7_layer(&x, &g, &g, &wdd, &wdd, &wdd, &wdd, &wdd, &wdf, &wdf, 2, 8, 2, 16, 1e-4);
        assert_eq!(out.len(), 16);
        assert!(out.iter().all(|v| v.is_finite()));
    }
}
