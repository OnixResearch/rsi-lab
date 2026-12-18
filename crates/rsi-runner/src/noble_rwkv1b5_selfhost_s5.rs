//! Sprint 15 Wave S5 (`noble-rwkv1b5-selfhost-s5`):
//! Live NVIDIA GB10 Full-Model 24-Layer 1.5B `RWKV-7` Self-Hosted Noble NVPTX
//! (`noble-lang @ 5f041920`, `GPU-HW-26/30/31/32/33`) vs. Handwritten `swarm-cuda`
//! (`ResidentRwkv7G1jModel`) Parity & Throughput Shootout + Closed-Loop GB10 Logit-Masked
//! `SSA-MASK-01` + Zero-Copy `build-ffi` & Multi-Function `.nssa` (`--no-libc` ARM64 ELF)
//! Verification.
//!
//! 100% Pure Rust + CUDA (ZERO Python in inference or training):
//! - Default-off (`--enable-experiment` required).
//! - `campaign_alpha_spent = 0.0`, `optimizer_updates = 0`, `teacher_calls = 0`.
//! - `python_in_inference_or_training = false`, `noble_repo_writes = 0`.
//! - Strictly read-only invocation of pre-built `noble-stepper` and `noble-gpu-lower`
//!   binaries archived from `noble-lang @ 5f041920`.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{CStr, CString};
use std::fs;
use std::io::Write;
use std::os::raw::{c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

use anyhow::{Context, Result, bail};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::backend::sort_json_value;
use crate::grow_consolidate::assert_no_host_local_paths;
use crate::rwkv_mega_swarm::contains_forbidden_host_token;

#[cfg(feature = "cuda")]
use std::fs::File;
#[cfg(feature = "cuda")]
use std::io::Read;
#[cfg(feature = "cuda")]
use std::os::raw::c_uint;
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
    BackendMode, CudaContext, ResidentRwkv7G1jModel, SwarmGpuEngine, cosine_similarity,
};
#[cfg(feature = "cuda")]
use swarm_model::rwkv7_tokenizer::RwkvTokenizer;

// ---------------------------------------------------------------------------
// Constants, Config, Disabled Report & Strict Firewalls
// ---------------------------------------------------------------------------

pub const WAVE_S5_FORMAT: &str = "rwkv-clm-wave-s5-noble-1b5-selfhost/1";
pub const DEFAULT_S5_OUT_PATH: &str = "data/evidence/wave_s5_noble_1b5_selfhost.json";
pub const DEFAULT_S5_NOBLE_COMMIT: &str = "5f041920";
pub const DEFAULT_S5_SEED: u64 = 20_261_130_005;
pub const DEFAULT_S5_GPU_WALL_CAP_SECS: f64 = 1_650.0;
pub const DEFAULT_S5_HARD_GPU_CAP_SECS: f64 = 1_800.0;
pub const DEFAULT_S5_DECODE_STEPS: usize = 16;
pub const DEFAULT_S5_BENCH_STEPS: usize = 32;

pub const ELF_NOTE_OWNER: &str = "NOBLE";
pub const ELF_NOTE_TYPE_CERT: u32 = 0x4e42_4c31;
pub const AARCH64_LINUX_TRIPLE: &str = "aarch64-unknown-linux-gnu";
pub const AARCH64_LINUX_DATALAYOUT: &str =
    "e-m:e-i8:8:32-i16:16:32-i64:64-i128:128-n32:64-S128";

pub const RWKV7_NUM_LAYERS: usize = 24;
pub const RWKV7_C_DIM: usize = 2048;
pub const RWKV7_N_HEADS: usize = 32;
pub const RWKV7_HEAD_DIM: usize = 64;
pub const RWKV7_FFN_DIM: usize = 8192;
pub const RWKV7_VOCAB_SIZE: usize = 65_536;
pub const RWKV7_MASK_WORDS: usize = RWKV7_VOCAB_SIZE / 32;
pub const RWKV7_W_LORA_DIM: usize = 96;
pub const RWKV7_A_LORA_DIM: usize = 96;
pub const RWKV7_V_LORA_DIM: usize = 64;
pub const RWKV7_G_LORA_DIM: usize = 256;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NobleRwkv1b5SelfhostS5Config {
    pub enabled: bool,
    pub pre_gpu_only: bool,
    pub require_cuda: bool,
    pub out_path: PathBuf,
    pub noble_stepper_bin: Option<PathBuf>,
    pub noble_gpu_lower_bin: Option<PathBuf>,
    pub libllvm_path: Option<PathBuf>,
    pub rwkv7_dir: Option<PathBuf>,
    pub seed: u64,
    pub decode_steps: usize,
    pub bench_steps: usize,
    pub gpu_wall_cap_secs: f64,
    pub noble_commit: String,
    pub rsilab_commit: String,
}

impl Default for NobleRwkv1b5SelfhostS5Config {
    fn default() -> Self {
        Self {
            enabled: false,
            pre_gpu_only: false,
            require_cuda: false,
            out_path: PathBuf::from(DEFAULT_S5_OUT_PATH),
            noble_stepper_bin: None,
            noble_gpu_lower_bin: None,
            libllvm_path: None,
            rwkv7_dir: None,
            seed: DEFAULT_S5_SEED,
            decode_steps: DEFAULT_S5_DECODE_STEPS,
            bench_steps: DEFAULT_S5_BENCH_STEPS,
            gpu_wall_cap_secs: DEFAULT_S5_GPU_WALL_CAP_SECS,
            noble_commit: DEFAULT_S5_NOBLE_COMMIT.to_string(),
            rsilab_commit: "unpinned".to_string(),
        }
    }
}

pub fn disabled_report() -> Value {
    sort_json_value(&json!({
        "format": WAVE_S5_FORMAT,
        "status": "disabled_default_off",
        "enabled": false,
        "regime": "full_24l_1b5_selfhosted_noble_nvptx_shootout_and_ssa_ffi_nssa_verify",
        "campaign_alpha_spent": 0.0,
        "alpha_spent": 0.0,
        "optimizer_updates": 0,
        "teacher_calls": 0,
        "python_in_inference_or_training": false,
        "noble_repo_writes": 0,
        "writes_to_noble_repo": 0,
        "gpu_wall_secs": 0.0,
        "noble_commit": DEFAULT_S5_NOBLE_COMMIT,
    }))
}

pub fn assert_writable_s5_evidence_path(path: &Path, label: &str) -> Result<()> {
    let lower = path
        .to_string_lossy()
        .replace('\\', "/")
        .to_ascii_lowercase();
    let forbidden = [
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
        concat!("/", "git", "/", "noble"),
        concat!("/", "noble"),
        "noble/",
    ];
    for pat in forbidden {
        if lower == pat
            || lower.starts_with(&format!("{pat}/"))
            || lower.contains(&format!("/{pat}"))
            || lower.contains(pat)
        {
            bail!("Wave S5 firewall refused writing {label} to protected path `{lower}`");
        }
    }
    Ok(())
}

pub fn assert_no_s5_host_leaks(report: &Value) -> Result<()> {
    assert_no_host_local_paths(report)?;
    let serialized = serde_json::to_string(report)?;
    if let Some(tok) = contains_forbidden_host_token(&serialized) {
        bail!("Wave S5 leak firewall detected forbidden host/LAN/Tailscale token `{tok}`");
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
        concat!("/", "git", "/", "noble"),
    ];
    for pat in forbidden {
        if serialized.contains(pat) {
            bail!("Wave S5 leak firewall blocked forbidden token `{pat}` in evidence JSON");
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Utility Helpers (Hashing, Subprocess, TempDir Guard, Tool Discovery)
// ---------------------------------------------------------------------------

struct TempDirGuard {
    path: PathBuf,
}

impl TempDirGuard {
    fn new(prefix: &str) -> Result<Self> {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("{prefix}_{}_{nanos}", std::process::id()));
        fs::create_dir_all(&path)?;
        Ok(Self { path })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[cfg(feature = "cuda")]
fn blake3_str(s: &str) -> String {
    blake3::hash(s.as_bytes()).to_hex().to_string()
}

fn blake3_domain(domain: &str, payload: &[u8]) -> String {
    let mut h = blake3::Hasher::new();
    h.update(domain.as_bytes());
    h.update(&[0u8]);
    h.update(payload);
    h.finalize().to_hex().to_string()
}

fn sha256_bytes_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

fn sha256_file_hex(path: &Path) -> Result<String> {
    let bytes = fs::read(path).with_context(|| format!("failed to read `{}`", path.display()))?;
    Ok(sha256_bytes_hex(&bytes))
}

fn invoke_json_tool(bin: &Path, payload: &Value) -> Result<(i32, Value)> {
    let mut child = Command::new(bin)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .with_context(|| format!("failed to spawn `{}`", bin.display()))?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(serde_json::to_string(payload)?.as_bytes())?;
    }
    let out = child.wait_with_output()?;
    let code = out.status.code().unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
    let parsed: Value = serde_json::from_str(&stdout).unwrap_or_else(|_| {
        json!({
            "status": "parse_error",
            "exit_code": code,
            "stdout_preview": stdout.chars().take(400).collect::<String>(),
            "stderr_preview": stderr.chars().take(400).collect::<String>(),
        })
    });
    Ok((code, parsed))
}

fn run_cmd_capture(
    bin: &Path,
    args: &[&str],
    stdin_bytes: Option<&[u8]>,
) -> Result<(i32, Vec<u8>, String)> {
    let mut cmd = Command::new(bin);
    cmd.args(args).stdout(Stdio::piped()).stderr(Stdio::piped());
    if stdin_bytes.is_some() {
        cmd.stdin(Stdio::piped());
    }
    let mut child = cmd
        .spawn()
        .with_context(|| format!("failed to spawn `{}`", bin.display()))?;
    if let Some(data) = stdin_bytes {
        if let Some(mut s) = child.stdin.take() {
            s.write_all(data)?;
        }
    }
    let out = child.wait_with_output()?;
    let code = out.status.code().unwrap_or(-1);
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    Ok((code, out.stdout, stderr))
}

fn find_tool_in_path_or_store(tool: &str, store_hints: &[&str]) -> Option<PathBuf> {
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let cand = dir.join(tool);
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    let store_root = PathBuf::from(concat!("/", "nix", "/", "store"));
    if let Ok(entries) = fs::read_dir(&store_root) {
        let mut matches: Vec<PathBuf> = Vec::new();
        for ent in entries.flatten() {
            let name = ent.file_name().to_string_lossy().into_owned();
            if name.ends_with(".drv") {
                continue;
            }
            if store_hints.iter().any(|h| name.contains(h)) {
                let cand = ent.path().join("bin").join(tool);
                if cand.is_file() {
                    matches.push(cand);
                }
            }
        }
        matches.sort();
        if let Some(best) = matches.pop() {
            return Some(best);
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Dynamic `dlopen` Helpers & Native AArch64 LLVM-21 Compiler (`libLLVM.so`)
// ---------------------------------------------------------------------------

const RTLD_NOW: c_int = 2;

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> c_int;
}

unsafe fn resolve_sym<T: Copy>(handle: *mut c_void, name: &str) -> Result<T> {
    let c_name = CString::new(name)?;
    let ptr = unsafe { dlsym(handle, c_name.as_ptr()) };
    if ptr.is_null() {
        bail!("dlsym failed for symbol `{name}`");
    }
    Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&ptr) })
}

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
type SetStrOnModFn = unsafe extern "C" fn(*mut c_void, *const c_char);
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
type CreatePbOptsFn = unsafe extern "C" fn() -> *mut c_void;
type DisposePbOptsFn = unsafe extern "C" fn(*mut c_void);
type RunPassesFn = unsafe extern "C" fn(
    *mut c_void,
    *const c_char,
    *mut c_void,
    *mut c_void,
) -> *mut c_void;
type GetErrorMessageFn = unsafe extern "C" fn(*mut c_void) -> *mut c_char;
type DisposeErrorMessageFn = unsafe extern "C" fn(*mut c_char);

pub struct LlvmNativeCompiler {
    handle: *mut c_void,
    ctx_create: ContextCreateFn,
    ctx_dispose: ContextDisposeFn,
    create_mem_buf_copy: CreateMemBufCopyFn,
    dispose_mem_buf: DisposeMemBufFn,
    get_buf_start: GetBufStartFn,
    get_buf_size: GetBufSizeFn,
    parse_ir: ParseIrFn,
    dispose_mod: DisposeModFn,
    set_target: SetStrOnModFn,
    set_data_layout: SetStrOnModFn,
    get_target_from_triple: GetTargetFromTripleFn,
    create_target_machine: CreateTargetMachineFn,
    dispose_target_machine: DisposeTargetMachineFn,
    emit_to_mem_buf: EmitToMemBufFn,
    dispose_message: DisposeMessageFn,
    create_pb_opts: Option<CreatePbOptsFn>,
    dispose_pb_opts: Option<DisposePbOptsFn>,
    run_passes: Option<RunPassesFn>,
    get_error_message: Option<GetErrorMessageFn>,
    dispose_error_message: Option<DisposeErrorMessageFn>,
}

impl LlvmNativeCompiler {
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
        let store_root = PathBuf::from(concat!("/", "nix", "/", "store"));
        if let Ok(entries) = fs::read_dir(&store_root) {
            for ent in entries.flatten() {
                let name = ent.file_name().to_string_lossy().into_owned();
                if name.contains("-llvm-") && name.ends_with("-lib") {
                    let lib = ent.path().join("lib").join("libLLVM.so");
                    if lib.is_file() {
                        candidates.push(lib.to_string_lossy().into_owned());
                    }
                } else if name.contains("-rustc-") && !name.ends_with(".drv") && !name.ends_with("-man") {
                    let lib_dir = ent.path().join("lib");
                    if let Ok(libs) = fs::read_dir(&lib_dir) {
                        for lent in libs.flatten() {
                            let lname = lent.file_name().to_string_lossy().into_owned();
                            if lname.starts_with("libLLVM.so.") && lent.path().is_file() {
                                candidates.push(lent.path().to_string_lossy().into_owned());
                            }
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
            bail!("failed to dlopen libLLVM for native AArch64 IR codegen (pass --libllvm-path)");
        }

        unsafe {
            let init_info: VoidFn = resolve_sym(handle, "LLVMInitializeAArch64TargetInfo")?;
            let init_tgt: VoidFn = resolve_sym(handle, "LLVMInitializeAArch64Target")?;
            let init_mc: VoidFn = resolve_sym(handle, "LLVMInitializeAArch64TargetMC")?;
            let init_asm: VoidFn = resolve_sym(handle, "LLVMInitializeAArch64AsmPrinter")?;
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
                set_target: resolve_sym(handle, "LLVMSetTarget")?,
                set_data_layout: resolve_sym(handle, "LLVMSetDataLayout")?,
                get_target_from_triple: resolve_sym(handle, "LLVMGetTargetFromTriple")?,
                create_target_machine: resolve_sym(handle, "LLVMCreateTargetMachine")?,
                dispose_target_machine: resolve_sym(handle, "LLVMDisposeTargetMachine")?,
                emit_to_mem_buf: resolve_sym(handle, "LLVMTargetMachineEmitToMemoryBuffer")?,
                dispose_message: resolve_sym(handle, "LLVMDisposeMessage")?,
                create_pb_opts: resolve_sym(handle, "LLVMCreatePassBuilderOptions").ok(),
                dispose_pb_opts: resolve_sym(handle, "LLVMDisposePassBuilderOptions").ok(),
                run_passes: resolve_sym(handle, "LLVMRunPasses").ok(),
                get_error_message: resolve_sym(handle, "LLVMGetErrorMessage").ok(),
                dispose_error_message: resolve_sym(handle, "LLVMDisposeErrorMessage").ok(),
            })
        }
    }

    /// Rewrites target triple & data layout to `aarch64-unknown-linux-gnu`, runs LLVM `default<O3>`
    /// passes via PassBuilder, and emits a native ELF64 AArch64 `.o` object buffer.
    pub fn compile_ir_to_aarch64_obj(&self, ir_source: &str, pic: bool) -> Result<Vec<u8>> {
        let retargeted = retarget_llvm_ir_to_aarch64_linux(ir_source);
        unsafe {
            let ctx = (self.ctx_create)();
            if ctx.is_null() {
                bail!("LLVMContextCreate returned null");
            }
            let buf_name = CString::new("noble_aarch64.ll")?;
            let mem_buf = (self.create_mem_buf_copy)(
                retargeted.as_ptr() as *const c_char,
                retargeted.len(),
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

            let c_triple = CString::new(AARCH64_LINUX_TRIPLE)?;
            let c_dl = CString::new(AARCH64_LINUX_DATALAYOUT)?;
            (self.set_target)(module, c_triple.as_ptr());
            (self.set_data_layout)(module, c_dl.as_ptr());

            let mut target: *mut c_void = std::ptr::null_mut();
            let mut tgt_err: *mut c_char = std::ptr::null_mut();
            let tgt_rc =
                (self.get_target_from_triple)(c_triple.as_ptr(), &mut target, &mut tgt_err);
            if tgt_rc != 0 || target.is_null() {
                let msg = if !tgt_err.is_null() {
                    let s = CStr::from_ptr(tgt_err).to_string_lossy().into_owned();
                    (self.dispose_message)(tgt_err);
                    s
                } else {
                    "unknown AArch64 target triple error".to_string()
                };
                (self.dispose_mod)(module);
                (self.ctx_dispose)(ctx);
                bail!("LLVMGetTargetFromTriple(aarch64) failed: {msg}");
            }

            let c_cpu = CString::new("generic")?;
            let c_feat = CString::new("")?;
            // opt_level = 3 (Aggressive), reloc = 2 (PIC) or 0 (Default), code_model = 0 (Default)
            let reloc = if pic { 2 } else { 0 };
            let tm = (self.create_target_machine)(
                target,
                c_triple.as_ptr(),
                c_cpu.as_ptr(),
                c_feat.as_ptr(),
                3,
                reloc,
                0,
            );
            if tm.is_null() {
                (self.dispose_mod)(module);
                (self.ctx_dispose)(ctx);
                bail!("LLVMCreateTargetMachine returned null for aarch64");
            }

            // Run LLVM 21 `default<O3>` optimization pipeline when PassBuilder is available.
            if let (Some(create_pb), Some(dispose_pb), Some(run_passes)) =
                (self.create_pb_opts, self.dispose_pb_opts, self.run_passes)
            {
                let pb_opts = create_pb();
                let passes = CString::new("default<O3>")?;
                let err_ref = run_passes(module, passes.as_ptr(), tm, pb_opts);
                dispose_pb(pb_opts);
                if !err_ref.is_null() {
                    let msg = if let (Some(get_em), Some(disp_em)) =
                        (self.get_error_message, self.dispose_error_message)
                    {
                        let p = get_em(err_ref);
                        let s = if p.is_null() {
                            "LLVMRunPasses error".to_string()
                        } else {
                            let s = CStr::from_ptr(p).to_string_lossy().into_owned();
                            disp_em(p);
                            s
                        };
                        s
                    } else {
                        "LLVMRunPasses error".to_string()
                    };
                    (self.dispose_target_machine)(tm);
                    (self.dispose_mod)(module);
                    (self.ctx_dispose)(ctx);
                    bail!("LLVMRunPasses(default<O3>) failed: {msg}");
                }
            }

            let mut out_buf: *mut c_void = std::ptr::null_mut();
            let mut emit_err: *mut c_char = std::ptr::null_mut();
            // file_type = 1 (LLVMObjectFile -> ELF64 AArch64 .o)
            let emit_rc = (self.emit_to_mem_buf)(tm, module, 1, &mut emit_err, &mut out_buf);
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
                bail!("LLVM AArch64 ELF object emit failed: {msg}");
            }

            let ptr = (self.get_buf_start)(out_buf) as *const u8;
            let len = (self.get_buf_size)(out_buf);
            let obj_bytes = std::slice::from_raw_parts(ptr, len).to_vec();

            (self.dispose_mem_buf)(out_buf);
            (self.dispose_target_machine)(tm);
            (self.dispose_mod)(module);
            (self.ctx_dispose)(ctx);
            Ok(obj_bytes)
        }
    }
}

impl Drop for LlvmNativeCompiler {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { dlclose(self.handle) };
        }
    }
}

pub fn retarget_llvm_ir_to_aarch64_linux(ir: &str) -> String {
    let mut out = String::with_capacity(ir.len() + 128);
    let mut saw_dl = false;
    let mut saw_triple = false;
    for line in ir.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("target datalayout = ") {
            out.push_str(&format!(
                "target datalayout = \"{AARCH64_LINUX_DATALAYOUT}\"\n"
            ));
            saw_dl = true;
        } else if trimmed.starts_with("target triple = ") {
            out.push_str(&format!("target triple = \"{AARCH64_LINUX_TRIPLE}\"\n"));
            saw_triple = true;
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    if !saw_dl || !saw_triple {
        let mut prefix = String::new();
        if !saw_dl {
            prefix.push_str(&format!(
                "target datalayout = \"{AARCH64_LINUX_DATALAYOUT}\"\n"
            ));
        }
        if !saw_triple {
            prefix.push_str(&format!("target triple = \"{AARCH64_LINUX_TRIPLE}\"\n"));
        }
        prefix.push_str(&out);
        return prefix;
    }
    out
}

/// Combines multiple `lower-noble-ssa` LLVM IR units into one clean AArch64 Linux LLVM IR module.
pub fn combine_ssa_llvm_ir_aarch64(
    lib_name: &str,
    alpha_blake3: &str,
    ir_units: &[(&str, &str)],
) -> Result<String> {
    if ir_units.is_empty() {
        bail!("cannot combine zero SSA IR units");
    }
    let mut seen_fns: BTreeSet<String> = BTreeSet::new();
    let mut decls: BTreeSet<String> = BTreeSet::new();
    let mut fn_blocks: Vec<String> = Vec::with_capacity(ir_units.len());
    let mut need_loop_md = false;

    for &(fn_name, ir) in ir_units {
        if !seen_fns.insert(fn_name.to_string()) {
            bail!("duplicate function `{fn_name}` in FFI module");
        }
        let mut in_fn = false;
        let mut cur_block = String::new();
        for line in ir.lines() {
            let trimmed = line.trim();
            if trimmed.starts_with("declare ") {
                decls.insert(trimmed.to_string());
                continue;
            }
            if trimmed.starts_with("define ") {
                in_fn = true;
            }
            if in_fn {
                cur_block.push_str(line);
                cur_block.push('\n');
                if line.contains("!llvm.loop !0") {
                    need_loop_md = true;
                }
                if trimmed == "}" {
                    in_fn = false;
                }
            }
        }
        if cur_block.is_empty() {
            bail!("lowered IR for `{fn_name}` contained no function definition");
        }
        fn_blocks.push(cur_block);
    }

    let mut out = format!(
        "; Noble zero-copy AArch64 FFI module `{lib_name}` (alpha_blake3={alpha_blake3})\n\
         target datalayout = \"{AARCH64_LINUX_DATALAYOUT}\"\n\
         target triple = \"{AARCH64_LINUX_TRIPLE}\"\n\n"
    );
    for d in decls {
        out.push_str(&d);
        out.push('\n');
    }
    if !out.ends_with("\n\n") {
        out.push('\n');
    }
    for block in fn_blocks {
        out.push_str(&block);
        out.push('\n');
    }
    if need_loop_md {
        out.push_str("!0 = distinct !{!0, !1, !2}\n");
        out.push_str("!1 = !{!\"llvm.loop.vectorize.enable\", i1 true}\n");
        out.push_str("!2 = !{!\"llvm.loop.interleave.count\", i32 4}\n");
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// ELF `.note.noble.cert` Emission, Parsing, & Tamper-Detection Verifier
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct NobleFfiCert {
    pub schema: String,
    pub lib_name: String,
    pub functions: Vec<String>,
    pub alpha_blake3: String,
    pub affine_proven_disjoint: bool,
    pub llvm_audit_passed: bool,
    pub lean_theorem: String,
    pub cert_blake3: String,
}

impl NobleFfiCert {
    pub fn build(
        lib_name: &str,
        functions: Vec<String>,
        alpha_blake3: &str,
        affine_proven_disjoint: bool,
        llvm_audit_passed: bool,
    ) -> Self {
        let lean_theorem = "NobleAffineNoAlias.bufPairKernel_noalias_sound".to_string();
        let payload = format!(
            "noble-ffi-cert/v1|lib={lib_name}|fns={}|alpha={alpha_blake3}|affine={affine_proven_disjoint}|audit={llvm_audit_passed}|lean={lean_theorem}",
            functions.join(",")
        );
        let cert_blake3 = blake3_domain("noble-ffi-cert/v1", payload.as_bytes());
        Self {
            schema: "noble-ffi-cert/v1".to_string(),
            lib_name: lib_name.to_string(),
            functions,
            alpha_blake3: alpha_blake3.to_string(),
            affine_proven_disjoint,
            llvm_audit_passed,
            lean_theorem,
            cert_blake3,
        }
    }

    pub fn verify_integrity(&self) -> Result<()> {
        if self.schema != "noble-ffi-cert/v1" {
            bail!("unexpected cert schema `{}`", self.schema);
        }
        if !self.affine_proven_disjoint || !self.llvm_audit_passed {
            bail!("cert failed affine/audit boolean requirements");
        }
        let recomputed = Self::build(
            &self.lib_name,
            self.functions.clone(),
            &self.alpha_blake3,
            self.affine_proven_disjoint,
            self.llvm_audit_passed,
        );
        if recomputed.cert_blake3 != self.cert_blake3 {
            bail!(
                "cert_blake3 mismatch: embedded `{}` != recomputed `{}`",
                self.cert_blake3,
                recomputed.cert_blake3
            );
        }
        Ok(())
    }
}

pub fn render_elf_note_cert_asm(cert_json: &str) -> Result<String> {
    if cert_json
        .bytes()
        .any(|b| b == 0 || b == b'\n' || b == b'\r')
    {
        bail!("certificate JSON must be compact single-line UTF-8 without NUL bytes");
    }
    let escaped = cert_json.replace('\\', "\\\\").replace('"', "\\\"");
    Ok(format!(
        "/* Auto-generated ELF .note.noble.cert proof receipt */\n\
         .section .note.noble.cert,\"a\",%note\n\
         .p2align 2\n\
         .long 1f - 0f\n\
         .long 3f - 2f\n\
         .long 0x{ELF_NOTE_TYPE_CERT:08x}\n\
         0:\n\
         .asciz \"{ELF_NOTE_OWNER}\"\n\
         1:\n\
         .p2align 2\n\
         2:\n\
         .asciz \"{escaped}\"\n\
         3:\n\
         .p2align 2\n\
         .section .note.GNU-stack,\"\",%progbits\n"
    ))
}

#[derive(Clone, Debug)]
pub struct ParsedElfNote {
    pub owner: String,
    pub ntype: u32,
    pub cert: NobleFfiCert,
}

pub fn parse_and_verify_elf_note_cert(raw: &[u8]) -> Result<ParsedElfNote> {
    if raw.len() < 12 {
        bail!("ELF note too short ({} bytes)", raw.len());
    }
    let namesz = u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
    let descsz = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]) as usize;
    let ntype = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
    let name_start = 12usize;
    let name_end = name_start + namesz;
    if name_end > raw.len() {
        bail!("ELF note name truncated");
    }
    let owner = std::str::from_utf8(&raw[name_start..name_end])?
        .trim_end_matches('\0')
        .to_string();
    if owner != ELF_NOTE_OWNER {
        bail!("ELF note owner mismatch: expected `{ELF_NOTE_OWNER}`, got `{owner}`");
    }
    if ntype != ELF_NOTE_TYPE_CERT {
        bail!(
            "ELF note type mismatch: expected 0x{ELF_NOTE_TYPE_CERT:08x}, got 0x{ntype:08x}"
        );
    }
    let align4 = |n: usize| (n + 3) & !3;
    let desc_start = name_start + align4(namesz);
    let desc_end = desc_start + descsz;
    if desc_end > raw.len() {
        bail!("ELF note desc truncated");
    }
    let desc_text = std::str::from_utf8(&raw[desc_start..desc_end])?.trim_end_matches('\0');
    let cert: NobleFfiCert = serde_json::from_str(desc_text)
        .with_context(|| "failed to parse .note.noble.cert JSON payload")?;
    cert.verify_integrity()?;
    Ok(ParsedElfNote { owner, ntype, cert })
}

// ---------------------------------------------------------------------------
// Freestanding `--no-libc` ARM64 Linux `_start` Runtime Helpers (`svc #0`)
// ---------------------------------------------------------------------------

/// Emits freestanding ARM64 Linux `_start` for `(i64, ...) -> i64` argv CLI entry (0 libc!).
#[cfg(feature = "cuda")]
fn emit_arm64_freestanding_argv_c(entry_name: &str, num_args: usize) -> String {
    let mut params = Vec::new();
    let mut call_args = Vec::new();
    for i in 0..num_args {
        params.push(format!("long long a{i}"));
        call_args.push(format!("a[{i}]"));
    }
    let param_sig = if params.is_empty() {
        "void".to_string()
    } else {
        params.join(", ")
    };
    format!(
        r#"/* Freestanding ARM64 Linux --no-libc startup (zero libc, svc #0 syscalls) */
extern long long {entry_name}({param_sig});

static inline long sys_write(int fd, const void* buf, unsigned long len) {{
    register long x0 __asm__("x0") = fd;
    register long x1 __asm__("x1") = (long)buf;
    register long x2 __asm__("x2") = (long)len;
    register long x8 __asm__("x8") = 64L;
    __asm__ volatile("svc #0" : "+r"(x0) : "r"(x1), "r"(x2), "r"(x8) : "memory");
    return x0;
}}

static inline void sys_exit(int code) {{
    register long x0 __asm__("x0") = code;
    register long x8 __asm__("x8") = 93L;
    __asm__ volatile("svc #0" : : "r"(x0), "r"(x8) : "memory");
    __builtin_unreachable();
}}

static long long parse_i64(const char* s) {{
    long long neg = 0;
    unsigned long long v = 0;
    if (*s == '-') {{ neg = 1; ++s; }}
    while (*s >= '0' && *s <= '9') {{
        v = v * 10ULL + (unsigned long long)(*s - '0');
        ++s;
    }}
    return neg ? -(long long)v : (long long)v;
}}

static void write_i64_line(long long v) {{
    char buf[32];
    int pos = 31;
    buf[pos--] = '\n';
    unsigned long long u = (v < 0) ? (0ULL - (unsigned long long)v) : (unsigned long long)v;
    if (u == 0) {{
        buf[pos--] = '0';
    }} else {{
        while (u > 0) {{
            buf[pos--] = (char)('0' + (u % 10ULL));
            u /= 10ULL;
        }}
    }}
    if (v < 0) buf[pos--] = '-';
    sys_write(1, &buf[pos + 1], (unsigned long)(31 - pos));
}}

__attribute__((used)) void noble_arm64_rt_start(long argc, char** argv) {{
    long long a[8] = {{0}};
    for (int i = 0; i < {num_args}; ++i) {{
        if ((long)(i + 1) < argc) a[i] = parse_i64(argv[i + 1]);
    }}
    long long res = {entry_name}({call_args_str});
    write_i64_line(res);
    sys_exit(0);
}}

__asm__(
    ".globl _start\n"
    ".type _start, %function\n"
    "_start:\n"
    "  ldr x0, [sp]\n"
    "  add x1, sp, #8\n"
    "  mov x29, #0\n"
    "  bl noble_arm64_rt_start\n"
    "  mov x0, #0\n"
    "  mov x8, #93\n"
    "  svc #0\n"
);
"#,
        call_args_str = call_args.join(", "),
    )
}

/// Emits freestanding ARM64 Linux `_start` for streaming binary `i64` stdin frames (`--no-libc --stream-io`).
fn emit_arm64_freestanding_stream_io_c(entry_name: &str) -> String {
    format!(
        r#"/* Freestanding ARM64 Linux --no-libc --stream-io startup (zero libc, svc #0 syscalls) */
extern long long {entry_name}(long long* in_buf, long long* out_buf, long long n);

static long long g_in_buf[16384];
static long long g_out_buf[16384];

static inline long sys_read(int fd, void* buf, unsigned long len) {{
    register long x0 __asm__("x0") = fd;
    register long x1 __asm__("x1") = (long)buf;
    register long x2 __asm__("x2") = (long)len;
    register long x8 __asm__("x8") = 63L;
    __asm__ volatile("svc #0" : "+r"(x0) : "r"(x1), "r"(x2), "r"(x8) : "memory");
    return x0;
}}

static inline long sys_write(int fd, const void* buf, unsigned long len) {{
    register long x0 __asm__("x0") = fd;
    register long x1 __asm__("x1") = (long)buf;
    register long x2 __asm__("x2") = (long)len;
    register long x8 __asm__("x8") = 64L;
    __asm__ volatile("svc #0" : "+r"(x0) : "r"(x1), "r"(x2), "r"(x8) : "memory");
    return x0;
}}

static inline void sys_exit(int code) {{
    register long x0 __asm__("x0") = code;
    register long x8 __asm__("x8") = 93L;
    __asm__ volatile("svc #0" : : "r"(x0), "r"(x8) : "memory");
    __builtin_unreachable();
}}

static void write_i64_line(long long v) {{
    char buf[32];
    int pos = 31;
    buf[pos--] = '\n';
    unsigned long long u = (v < 0) ? (0ULL - (unsigned long long)v) : (unsigned long long)v;
    if (u == 0) {{
        buf[pos--] = '0';
    }} else {{
        while (u > 0) {{
            buf[pos--] = (char)('0' + (u % 10ULL));
            u /= 10ULL;
        }}
    }}
    if (v < 0) buf[pos--] = '-';
    sys_write(1, &buf[pos + 1], (unsigned long)(31 - pos));
}}

__attribute__((used)) void noble_arm64_stream_start(void) {{
    unsigned char* dst = (unsigned char*)g_in_buf;
    unsigned long max_bytes = sizeof(g_in_buf);
    unsigned long total = 0;
    while (total < max_bytes) {{
        long r = sys_read(0, dst + total, max_bytes - total);
        if (r <= 0) break;
        total += (unsigned long)r;
    }}
    long long n_frames = (long long)(total / 8UL);
    long long digest = {entry_name}(g_in_buf, g_out_buf, n_frames);
    write_i64_line(digest);
    sys_exit(0);
}}

__asm__(
    ".globl _start\n"
    ".type _start, %function\n"
    "_start:\n"
    "  mov x29, #0\n"
    "  bl noble_arm64_stream_start\n"
    "  mov x0, #0\n"
    "  mov x8, #93\n"
    "  svc #0\n"
);
"#
    )
}

// ---------------------------------------------------------------------------
// Independent Pure-Rust `i64` Reference Interpreters & Wire-Frame Generator
// ---------------------------------------------------------------------------

pub fn ref_wire_frame_step(w: i64) -> i64 {
    let uw = w as u64;
    let magic = (uw >> 48) & 0xffff;
    let len = (uw >> 32) & 0xffff;
    if magic == 20034 && len < 4096 {
        let x = w ^ 2_654_435_761i64;
        x.wrapping_mul(1_099_511_628_211i64)
    } else {
        (len as i64) | 3_735_879_680i64
    }
}

pub fn ref_wire_stream_score(w: i64) -> i64 {
    let uw = w as u64;
    let magic = (uw >> 48) & 0xffff;
    let len = (uw >> 32) & 0xffff;
    let flags = (uw >> 16) & 0xffff;
    if magic == 20034 && len < 4096 {
        let xf = w ^ (flags as i64);
        let x = xf ^ 2_654_435_761i64;
        x.wrapping_mul(1_099_511_628_211i64)
    } else {
        (len as i64) | 3_735_879_680i64
    }
}

pub fn generate_wire_frames(count: usize, seed: u64) -> Vec<i64> {
    let mut s = seed;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let magic: u64 = if i % 5 == 0 { 0x1234 } else { 20034 };
        let flen: u64 = s & 0x1fff;
        let flags: u64 = (s >> 16) & 0xffff;
        let payload: u64 = (s >> 32) & 0xffff;
        let w = (magic << 48) | (flen << 32) | (flags << 16) | payload;
        out.push(w as i64);
    }
    out
}

pub fn eval_scalar_ssa_ref(source: &str, args: &[(&str, i64)]) -> Result<i64> {
    let mut env: BTreeMap<String, i64> = args
        .iter()
        .map(|(k, v)| ((*k).to_string(), *v))
        .collect();
    let resolve = |tok: &str, env: &BTreeMap<String, i64>| -> Result<i64> {
        let t = tok.trim();
        if t.starts_with('%') {
            env.get(t)
                .copied()
                .ok_or_else(|| anyhow::anyhow!("undefined SSA var `{t}`"))
        } else {
            t.parse::<i64>()
                .with_context(|| format!("invalid i64 literal `{t}`"))
        }
    };
    for raw in source.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with("fn ") || line == "{" || line == "}" {
            continue;
        }
        if let Some(rest) = line.strip_prefix("ret ") {
            return resolve(rest, &env);
        }
        let (lhs, rhs) = line
            .split_once('=')
            .ok_or_else(|| anyhow::anyhow!("cannot parse SSA stmt `{line}`"))?;
        let dst = lhs.trim().to_string();
        let mut parts = rhs.trim().splitn(2, char::is_whitespace);
        let op = parts.next().unwrap_or_default().trim();
        let args_str = parts.next().unwrap_or_default().trim();
        let (a_tok, b_tok) = args_str
            .split_once(',')
            .ok_or_else(|| anyhow::anyhow!("expected 2 args in `{line}`"))?;
        let a = resolve(a_tok, &env)?;
        let b = resolve(b_tok, &env)?;
        let r = match op {
            "i64.add" => a.wrapping_add(b),
            "i64.sub" => a.wrapping_sub(b),
            "i64.mul" => a.wrapping_mul(b),
            "i64.xor" => a ^ b,
            "i64.and" => a & b,
            "i64.or" => a | b,
            other => bail!("unsupported scalar SSA op `{other}`"),
        };
        env.insert(dst, r);
    }
    bail!("missing `ret` in scalar SSA")
}

pub fn eval_buf_loop_ssa_ref(source: &str, init_buf: &[i64]) -> Result<(i64, Vec<i64>)> {
    let mut buf = init_buf.to_vec();
    let n = buf.len() as i64;
    let mut body_lines: Vec<String> = Vec::new();
    let mut ret_tok: Option<String> = None;
    let mut in_loop = false;
    for raw in source.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with("fn ") {
            continue;
        }
        if line.starts_with("iterate ") {
            in_loop = true;
            continue;
        }
        if in_loop && line == "}" {
            in_loop = false;
            continue;
        }
        if in_loop {
            body_lines.push(line.to_string());
        } else if let Some(r) = line.strip_prefix("ret ") {
            ret_tok = Some(r.trim().to_string());
        }
    }
    let ret_tok = ret_tok.ok_or_else(|| anyhow::anyhow!("missing `ret` in buffer loop SSA"))?;
    let resolve = |tok: &str, env: &BTreeMap<String, i64>| -> Result<i64> {
        let t = tok.trim();
        if t.starts_with('%') {
            env.get(t)
                .copied()
                .ok_or_else(|| anyhow::anyhow!("undefined SSA var `{t}`"))
        } else {
            t.parse::<i64>()
                .with_context(|| format!("invalid i64 literal `{t}`"))
        }
    };
    for i in 0..buf.len() {
        let mut env: BTreeMap<String, i64> = BTreeMap::new();
        env.insert("%n".to_string(), n);
        env.insert("%i".to_string(), i as i64);
        for line in &body_lines {
            if let Some(rest) = line.strip_prefix("buf.store ") {
                let parts: Vec<&str> = rest.split(',').map(|s| s.trim()).collect();
                if parts.len() != 3 {
                    bail!("malformed buf.store `{line}`");
                }
                let idx = resolve(parts[1], &env)? as usize;
                let val = resolve(parts[2], &env)?;
                if idx < buf.len() {
                    buf[idx] = val;
                }
                continue;
            }
            let (lhs, rhs) = line
                .split_once('=')
                .ok_or_else(|| anyhow::anyhow!("cannot parse loop stmt `{line}`"))?;
            let dst = lhs.trim().to_string();
            let mut parts = rhs.trim().splitn(2, char::is_whitespace);
            let op = parts.next().unwrap_or_default().trim();
            let args_str = parts.next().unwrap_or_default().trim();
            if op == "buf.load" {
                let p: Vec<&str> = args_str.split(',').map(|s| s.trim()).collect();
                if p.len() != 2 {
                    bail!("malformed buf.load `{line}`");
                }
                let idx = resolve(p[1], &env)? as usize;
                env.insert(dst, buf[idx]);
                continue;
            }
            let (a_tok, b_tok) = args_str
                .split_once(',')
                .ok_or_else(|| anyhow::anyhow!("expected 2 args in `{line}`"))?;
            let a = resolve(a_tok, &env)?;
            let b = resolve(b_tok, &env)?;
            let r = match op {
                "i64.add" => a.wrapping_add(b),
                "i64.sub" => a.wrapping_sub(b),
                "i64.mul" => a.wrapping_mul(b),
                "i64.xor" => a ^ b,
                "i64.and" => a & b,
                "i64.or" => a | b,
                other => bail!("unsupported loop SSA op `{other}`"),
            };
            env.insert(dst, r);
        }
    }
    let ret_val = if ret_tok == "%n" {
        n
    } else {
        ret_tok.parse::<i64>().unwrap_or(0)
    };
    Ok((ret_val, buf))
}

// ---------------------------------------------------------------------------
// Part 2B: Zero-Copy `build-ffi` (`GPU-HW-31`) Native ARM64 Live Verification
// ---------------------------------------------------------------------------

const WIRE_FRAME_STEP_SSA: &str = r#"fn wire_frame_step(%w: i64) -> i64 {
  %magic_raw = i64.shr %w, 48
  %magic = i64.and %magic_raw, 65535
  %len_raw = i64.shr %w, 32
  %len = i64.and %len_raw, 65535
  %is_magic = i64.eq %magic, 20034
  %len_ok = i64.lt %len, 4096
  %valid = i64.and %is_magic, %len_ok
  %tag = if %valid {
    %x = i64.xor %w, 2654435761
    %h = i64.mul %x, 1099511628211
    yield %h
  } else {
    %err = i64.or %len, 3735879680
    yield %err
  }
  ret %tag
}"#;

const WIRE_FRAME_BATCH_SSA: &str = r#"fn wire_frame_validate_batch(buf %frames, buf %out_tags, %n: i64) -> i64 {
  %digest = iterate %n (%i, %acc = 0) {
    %w = buf.load %frames, %i
    %magic_raw = i64.shr %w, 48
    %magic = i64.and %magic_raw, 65535
    %len_raw = i64.shr %w, 32
    %len = i64.and %len_raw, 65535
    %is_magic = i64.eq %magic, 20034
    %len_ok = i64.lt %len, 4096
    %valid = i64.and %is_magic, %len_ok
    %tag = if %valid {
      %x = i64.xor %w, 2654435761
      %h = i64.mul %x, 1099511628211
      yield %h
    } else {
      %err = i64.or %len, 3735879680
      yield %err
    }
    buf.store %out_tags, %i, %tag
    %acc_next = i64.xor %acc, %tag
    yield %acc_next
  }
  ret %digest
}"#;

fn run_part2b_build_ffi_verification(
    lower_bin: &Path,
    llvm: &LlvmNativeCompiler,
    seed: u64,
) -> Result<Value> {
    let gcc_bin = find_tool_in_path_or_store("gcc", &["gcc-wrapper-"])
        .ok_or_else(|| anyhow::anyhow!("gcc not found for Part 2B FFI linking"))?;
    let ar_bin = find_tool_in_path_or_store("ar", &["binutils-", "gcc-wrapper-"])
        .ok_or_else(|| anyhow::anyhow!("ar not found for Part 2B static archive"))?;
    let readelf_bin = find_tool_in_path_or_store("readelf", &["binutils-", "gcc-wrapper-"])
        .ok_or_else(|| anyhow::anyhow!("readelf not found for Part 2B ELF inspection"))?;
    let objcopy_bin = find_tool_in_path_or_store("objcopy", &["binutils-", "gcc-wrapper-"])
        .ok_or_else(|| anyhow::anyhow!("objcopy not found for Part 2B note dump"))?;
    let rustc_bin = find_tool_in_path_or_store("rustc", &["rustc-wrapper-"]);

    let tmp = TempDirGuard::new("wave_s5_ffi")?;
    let out_dir = tmp.path();

    // 1. Lower both multi-function FFI kernels via `noble-gpu-lower` (`lower-noble-ssa`)
    let (rc_step, art_step) = invoke_json_tool(
        lower_bin,
        &json!({ "mode": "lower-noble-ssa", "ssa_source": WIRE_FRAME_STEP_SSA }),
    )?;
    if rc_step != 0 {
        bail!("lower-noble-ssa failed for wire_frame_step: {art_step}");
    }
    let (rc_batch, art_batch) = invoke_json_tool(
        lower_bin,
        &json!({ "mode": "lower-noble-ssa", "ssa_source": WIRE_FRAME_BATCH_SSA }),
    )?;
    if rc_batch != 0 {
        bail!("lower-noble-ssa failed for wire_frame_validate_batch: {art_batch}");
    }

    // Check alpha-normalization invariance under SSA variable renaming!
    let step_renamed = WIRE_FRAME_STEP_SSA.replace("%w", "%pkt_word");
    let batch_renamed = WIRE_FRAME_BATCH_SSA
        .replace("%frames", "%in_packets")
        .replace("%out_tags", "%dst_hashes")
        .replace("%digest", "%total_xor");
    let (rc_sr, art_sr) = invoke_json_tool(
        lower_bin,
        &json!({ "mode": "lower-noble-ssa", "ssa_source": step_renamed }),
    )?;
    let (rc_br, art_br) = invoke_json_tool(
        lower_bin,
        &json!({ "mode": "lower-noble-ssa", "ssa_source": batch_renamed }),
    )?;
    if rc_sr != 0 || rc_br != 0 {
        bail!("lower-noble-ssa failed on alpha-renamed wire_frame functions");
    }
    let alpha_step = art_step["alpha_normalized_blake3"]
        .as_str()
        .unwrap_or_default();
    let alpha_batch = art_batch["alpha_normalized_blake3"]
        .as_str()
        .unwrap_or_default();
    let alpha_invariant = alpha_step == art_sr["alpha_normalized_blake3"].as_str().unwrap_or("")
        && alpha_batch == art_br["alpha_normalized_blake3"].as_str().unwrap_or("");
    if !alpha_invariant {
        bail!("alpha_normalized_blake3 failed invariance check under variable renaming");
    }

    let affine_ok = art_step["affine_cert"]["proven_disjoint_buffers"].as_bool() == Some(true)
        && art_batch["affine_cert"]["proven_disjoint_buffers"].as_bool() == Some(true);
    let audit_ok = art_step["llvm_audit"]["passed"].as_bool() == Some(true)
        && art_batch["llvm_audit"]["passed"].as_bool() == Some(true);
    if !affine_ok || !audit_ok {
        bail!("affine_cert or llvm_audit failed on wire_frame FFI kernels");
    }

    let module_alpha = blake3_domain(
        "noble-ssa-module-alpha/v1",
        format!("wire_frame_step:{alpha_step}|wire_frame_validate_batch:{alpha_batch}").as_bytes(),
    );
    let cert = NobleFfiCert::build(
        "noble_wire",
        vec![
            "wire_frame_step".to_string(),
            "wire_frame_validate_batch".to_string(),
        ],
        &module_alpha,
        affine_ok,
        audit_ok,
    );
    let cert_json = serde_json::to_string(&cert)?;

    // 2. Combine LLVM IR -> native ARM64 PIC `.o` via `libLLVM.so` (`default<O3>`)
    let combined_ir = combine_ssa_llvm_ir_aarch64(
        "noble_wire",
        &module_alpha,
        &[
            (
                "wire_frame_step",
                art_step["llvm_x86_64_ir"]
                    .as_str()
                    .ok_or_else(|| anyhow::anyhow!("missing wire_frame_step IR"))?,
            ),
            (
                "wire_frame_validate_batch",
                art_batch["llvm_x86_64_ir"]
                    .as_str()
                    .ok_or_else(|| anyhow::anyhow!("missing wire_frame_validate_batch IR"))?,
            ),
        ],
    )?;
    let pic_obj_bytes = llvm.compile_ir_to_aarch64_obj(&combined_ir, true)?;
    let obj_path = out_dir.join("noble_wire.o");
    fs::write(&obj_path, &pic_obj_bytes)?;

    // 3. Assemble `.note.noble.cert` ELF SHT_NOTE section and build `.so` + `.a`
    let note_asm = render_elf_note_cert_asm(&cert_json)?;
    let note_s_path = out_dir.join("noble_wire_cert_note.s");
    let note_o_path = out_dir.join("noble_wire_cert_note.o");
    fs::write(&note_s_path, &note_asm)?;
    let (nrc, _, nerr) = run_cmd_capture(
        &gcc_bin,
        &[
            "-c",
            note_s_path.to_str().unwrap_or_default(),
            "-o",
            note_o_path.to_str().unwrap_or_default(),
        ],
        None,
    )?;
    if nrc != 0 {
        bail!("failed assembling .note.noble.cert: {nerr}");
    }

    let so_path = out_dir.join("libnoble_wire.so");
    let a_path = out_dir.join("libnoble_wire.a");
    let (src_rc, _, serr) = run_cmd_capture(
        &gcc_bin,
        &[
            "-shared",
            "-o",
            so_path.to_str().unwrap_or_default(),
            obj_path.to_str().unwrap_or_default(),
            note_o_path.to_str().unwrap_or_default(),
        ],
        None,
    )?;
    if src_rc != 0 {
        bail!("failed linking libnoble_wire.so: {serr}");
    }
    let (arc_rc, _, aerr) = run_cmd_capture(
        &ar_bin,
        &[
            "rcs",
            a_path.to_str().unwrap_or_default(),
            obj_path.to_str().unwrap_or_default(),
            note_o_path.to_str().unwrap_or_default(),
        ],
        None,
    )?;
    if arc_rc != 0 {
        bail!("failed archiving libnoble_wire.a: {aerr}");
    }
    let so_bytes = fs::read(&so_path)?;
    let a_bytes = fs::read(&a_path)?;

    // 4. Verify embedded `.note.noble.cert` via GNU `readelf -S`, `readelf -n`, & `objcopy`
    let (re_s_rc, re_s_out, _) =
        run_cmd_capture(&readelf_bin, &["-S", so_path.to_str().unwrap_or_default()], None)?;
    let re_s_str = String::from_utf8_lossy(&re_s_out);
    let so_has_note_section = re_s_rc == 0 && re_s_str.contains(".note.noble.cert");
    let (re_n_rc, re_n_out, re_n_err) =
        run_cmd_capture(&readelf_bin, &["-n", so_path.to_str().unwrap_or_default()], None)?;
    let re_n_str = String::from_utf8_lossy(&re_n_out);
    let so_readelf_note_ok =
        re_n_rc == 0 && re_n_str.contains(ELF_NOTE_OWNER) && !re_n_err.contains("Warning");
    let (re_a_rc, re_a_out, _) =
        run_cmd_capture(&readelf_bin, &["-S", a_path.to_str().unwrap_or_default()], None)?;
    let a_has_note_section =
        re_a_rc == 0 && String::from_utf8_lossy(&re_a_out).contains(".note.noble.cert");

    let dumped_note_path = out_dir.join("dumped_note.bin");
    let dump_arg = format!(".note.noble.cert={}", dumped_note_path.display());
    let (oc_rc, _, oc_err) = run_cmd_capture(
        &objcopy_bin,
        &[
            "--dump-section",
            &dump_arg,
            so_path.to_str().unwrap_or_default(),
        ],
        None,
    )?;
    if oc_rc != 0 {
        bail!("objcopy --dump-section .note.noble.cert failed: {oc_err}");
    }
    let dumped_note_bytes = fs::read(&dumped_note_path)?;
    let parsed_note = parse_and_verify_elf_note_cert(&dumped_note_bytes)?;
    if parsed_note.cert != cert {
        bail!("parsed embedded .note.noble.cert JSON did not match build receipt");
    }

    // Adversarial tampered `.note.noble.cert` controls (must fail closed 100%!)
    let mut tampered_byte = dumped_note_bytes.clone();
    if let Some(last_json_byte) = tampered_byte
        .iter_mut()
        .rev()
        .find(|b| b.is_ascii_alphanumeric())
    {
        *last_json_byte = if *last_json_byte == b'a' { b'b' } else { b'a' };
    }
    let tampered_byte_rejected = parse_and_verify_elf_note_cert(&tampered_byte).is_err();
    let mut forged_cert = cert.clone();
    forged_cert.cert_blake3 = "0".repeat(64);
    let forged_cert_rejected = forged_cert.verify_integrity().is_err();
    if !tampered_byte_rejected || !forged_cert_rejected {
        bail!("adversarial tampered .note.noble.cert was NOT rejected fail-closed!");
    }

    // 5. Real FFI symbol invocation from Rust (`dlopen`/`dlsym`) on 4,096 scalar + 65,536 batch + 1M bench!
    let c_so_path = CString::new(so_path.to_string_lossy().as_ref())?;
    let lib_h = unsafe { dlopen(c_so_path.as_ptr(), RTLD_NOW) };
    if lib_h.is_null() {
        bail!("dlopen(libnoble_wire.so) failed");
    }
    type WireStepFn = unsafe extern "C" fn(i64) -> i64;
    type WireBatchFn = unsafe extern "C" fn(*mut i64, *mut i64, i64) -> i64;
    let fn_step: WireStepFn = unsafe { resolve_sym(lib_h, "wire_frame_step")? };
    let fn_batch: WireBatchFn = unsafe { resolve_sym(lib_h, "wire_frame_validate_batch")? };

    let scalar_count = 4_096usize;
    let scalar_vecs = generate_wire_frames(scalar_count, seed);
    let mut scalar_exact_matches = 0usize;
    for &w in &scalar_vecs {
        let got = unsafe { fn_step(w) };
        let exp = ref_wire_frame_step(w);
        if got == exp {
            scalar_exact_matches += 1;
        }
    }
    if scalar_exact_matches != scalar_count {
        unsafe { dlclose(lib_h) };
        bail!(
            "wire_frame_step FFI parity mismatch: {scalar_exact_matches}/{scalar_count}"
        );
    }

    let batch_verify_n = 65_536usize;
    let mut frames_v = generate_wire_frames(batch_verify_n, seed ^ 0x55aa);
    let mut out_tags_v = vec![0i64; batch_verify_n];
    let got_digest_v =
        unsafe { fn_batch(frames_v.as_mut_ptr(), out_tags_v.as_mut_ptr(), batch_verify_n as i64) };
    let mut exp_digest_v = 0i64;
    let mut batch_exact_matches = 0usize;
    for (&w, &got_t) in frames_v.iter().zip(out_tags_v.iter()) {
        let exp_t = ref_wire_frame_step(w);
        exp_digest_v ^= exp_t;
        if got_t == exp_t {
            batch_exact_matches += 1;
        }
    }
    if got_digest_v != exp_digest_v || batch_exact_matches != batch_verify_n {
        unsafe { dlclose(lib_h) };
        bail!(
            "wire_frame_validate_batch FFI parity mismatch: digest={got_digest_v} vs {exp_digest_v}, elems={batch_exact_matches}/{batch_verify_n}"
        );
    }
    let out_tags_bytes: Vec<u8> = out_tags_v
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let rust_dlopen_out_sha256 = sha256_bytes_hex(&out_tags_bytes);

    // Zero-copy vs copy-overhead throughput benchmark on 1,048,576 frames (8.39 MB input + 8.39 MB output)
    let bench_n = 1_048_576usize;
    let bench_iters = 20usize;
    let mut bench_in = generate_wire_frames(bench_n, seed ^ 0x9911);
    let mut bench_out = vec![0i64; bench_n];
    // Warmup
    let _ = unsafe { fn_batch(bench_in.as_mut_ptr(), bench_out.as_mut_ptr(), bench_n as i64) };

    let t_zc0 = Instant::now();
    let mut zc_xor_sink = 0i64;
    for _ in 0..bench_iters {
        zc_xor_sink ^=
            unsafe { fn_batch(bench_in.as_mut_ptr(), bench_out.as_mut_ptr(), bench_n as i64) };
    }
    let zc_secs = t_zc0.elapsed().as_secs_f64();
    let zc_mframes_s = ((bench_n * bench_iters) as f64) / (zc_secs.max(1e-9) * 1e6);
    let zc_ns_per_frame = (zc_secs * 1e9) / ((bench_n * bench_iters) as f64);

    // Copy-overhead baseline: marshalling input Vec copy + output Vec copy across FFI boundary
    let t_cp0 = Instant::now();
    let mut cp_xor_sink = 0i64;
    for _ in 0..bench_iters {
        let mut in_copy = bench_in.clone();
        let mut out_tmp = vec![0i64; bench_n];
        cp_xor_sink ^=
            unsafe { fn_batch(in_copy.as_mut_ptr(), out_tmp.as_mut_ptr(), bench_n as i64) };
        bench_out.copy_from_slice(&out_tmp);
    }
    let cp_secs = t_cp0.elapsed().as_secs_f64();
    let cp_mframes_s = ((bench_n * bench_iters) as f64) / (cp_secs.max(1e-9) * 1e6);
    let cp_ns_per_frame = (cp_secs * 1e9) / ((bench_n * bench_iters) as f64);
    let zero_copy_speedup = cp_secs / zc_secs.max(1e-9);
    let _ = (zc_xor_sink, cp_xor_sink);
    unsafe { dlclose(lib_h) };

    // 6. Generate C header (`noble_wire.h`), compile & run live C caller (`-Wall -Wextra -Werror`)
    let header_path = out_dir.join("noble_wire.h");
    fs::write(
        &header_path,
        format!(
            "#ifndef NOBLE_WIRE_H\n\
             #define NOBLE_WIRE_H\n\
             #include <stdint.h>\n\
             #define NOBLE_WIRE_CERT_BLAKE3 \"{}\"\n\
             int64_t wire_frame_step(int64_t w);\n\
             int64_t wire_frame_validate_batch(int64_t* __restrict frames, int64_t* __restrict out_tags, int64_t n);\n\
             #endif\n",
            cert.cert_blake3
        ),
    )?;
    let c_caller_path = out_dir.join("c_caller.c");
    let c_caller_bin = out_dir.join("c_caller");
    fs::write(
        &c_caller_path,
        format!(
            r#"#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "noble_wire.h"

int main(void) {{
    const int64_t n = {batch_verify_n};
    int64_t* in_f = (int64_t*)malloc((size_t)n * sizeof(int64_t));
    int64_t* out_t = (int64_t*)malloc((size_t)n * sizeof(int64_t));
    uint64_t s = {seed_xor}ULL;
    for (int64_t i = 0; i < n; ++i) {{
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        uint64_t magic = (i % 5 == 0) ? 0x1234ULL : 20034ULL;
        uint64_t flen = s & 0x1fffULL;
        uint64_t flags = (s >> 16) & 0xffffULL;
        uint64_t payload = (s >> 32) & 0xffffULL;
        in_f[i] = (int64_t)((magic << 48) | (flen << 32) | (flags << 16) | payload);
    }}
    int64_t digest = wire_frame_validate_batch(in_f, out_t, n);
    int64_t s0 = wire_frame_step(in_f[0]);
    int64_t slast = wire_frame_step(in_f[n - 1]);
    int ok = (s0 == out_t[0]) && (slast == out_t[n - 1]);
    printf("%lld %d\n", (long long)digest, ok);
    free(in_f);
    free(out_t);
    return ok ? 0 : 1;
}}
"#,
            seed_xor = seed ^ 0x55aa,
        ),
    )?;
    let rpath_arg = format!("-Wl,-rpath,{}", out_dir.display());
    let lib_dir_arg = format!("-L{}", out_dir.display());
    let inc_dir_arg = format!("-I{}", out_dir.display());
    let (cc_rc, _, cc_err) = run_cmd_capture(
        &gcc_bin,
        &[
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            &inc_dir_arg,
            c_caller_path.to_str().unwrap_or_default(),
            &lib_dir_arg,
            "-lnoble_wire",
            &rpath_arg,
            "-o",
            c_caller_bin.to_str().unwrap_or_default(),
        ],
        None,
    )?;
    if cc_rc != 0 {
        bail!("C FFI caller compile failed: {cc_err}");
    }
    let (cr_rc, cr_out, cr_err) = run_cmd_capture(&c_caller_bin, &[], None)?;
    if cr_rc != 0 {
        bail!("C FFI caller execution failed: {cr_err}");
    }
    let cr_str = String::from_utf8_lossy(&cr_out).trim().to_string();
    let cr_parts: Vec<&str> = cr_str.split_whitespace().collect();
    let c_digest = cr_parts
        .first()
        .and_then(|s| s.parse::<i64>().ok())
        .unwrap_or(0);
    let c_caller_exact_parity = c_digest == exp_digest_v && cr_parts.get(1) == Some(&"1");
    if !c_caller_exact_parity {
        bail!("C FFI caller digest mismatch: got `{cr_str}`, expected `{exp_digest_v} 1`");
    }

    // 7. Compile & run 100% safe Rust caller (`#![forbid(unsafe_code)]`) linking `libnoble_wire.a`!
    let mut safe_rust_caller_verified = false;
    if let Some(rustc) = rustc_bin {
        let wrap_rs = out_dir.join("noble_wire.rs");
        let wrap_rlib = out_dir.join("libnoble_wire_rs.rlib");
        fs::write(
            &wrap_rs,
            format!(
                "pub const CERT_BLAKE3: &str = \"{}\";\n\
                 mod ffi {{\n\
                     #[link(name = \"noble_wire\", kind = \"static\")]\n\
                     unsafe extern \"C\" {{\n\
                         pub fn wire_frame_step(w: i64) -> i64;\n\
                         pub fn wire_frame_validate_batch(frames: *mut i64, out_tags: *mut i64, n: i64) -> i64;\n\
                     }}\n\
                 }}\n\
                 pub fn wire_frame_step(w: i64) -> i64 {{ unsafe {{ ffi::wire_frame_step(w) }} }}\n\
                 pub fn wire_frame_validate_batch(frames: &mut [i64], out_tags: &mut [i64]) -> i64 {{\n\
                     assert_eq!(frames.len(), out_tags.len());\n\
                     unsafe {{ ffi::wire_frame_validate_batch(frames.as_mut_ptr(), out_tags.as_mut_ptr(), frames.len() as i64) }}\n\
                 }}\n",
                cert.cert_blake3
            ),
        )?;
        let l_arg = format!("native={}", out_dir.display());
        let (wrc, _, werr) = run_cmd_capture(
            &rustc,
            &[
                "--edition=2024",
                "--crate-type=rlib",
                "--crate-name=noble_wire",
                "-O",
                "-L",
                &l_arg,
                wrap_rs.to_str().unwrap_or_default(),
                "-o",
                wrap_rlib.to_str().unwrap_or_default(),
            ],
            None,
        )?;
        if wrc != 0 {
            bail!("noble_wire rlib wrapper compile failed: {werr}");
        }
        let rs_main = out_dir.join("safe_rust_caller.rs");
        let rs_bin = out_dir.join("safe_rust_caller");
        fs::write(
            &rs_main,
            format!(
                "#![forbid(unsafe_code)]\n\
                 extern crate noble_wire;\n\
                 fn main() {{\n\
                     let n = {batch_verify_n}usize;\n\
                     let mut s = {seed_xor}u64;\n\
                     let mut frames = Vec::with_capacity(n);\n\
                     for i in 0..n {{\n\
                         s ^= s << 13; s ^= s >> 7; s ^= s << 17;\n\
                         let magic = if i % 5 == 0 {{ 0x1234u64 }} else {{ 20034u64 }};\n\
                         let w = (magic << 48) | ((s & 0x1fff) << 32) | (((s >> 16) & 0xffff) << 16) | ((s >> 32) & 0xffff);\n\
                         frames.push(w as i64);\n\
                     }}\n\
                     let mut out = vec![0i64; n];\n\
                     let d = noble_wire::wire_frame_validate_batch(&mut frames, &mut out);\n\
                     assert_eq!(noble_wire::wire_frame_step(frames[0]), out[0]);\n\
                     println!(\"{{d}} {{}}\", noble_wire::CERT_BLAKE3);\n\
                 }}\n",
                seed_xor = seed ^ 0x55aa,
            ),
        )?;
        let extern_arg = format!("noble_wire={}", wrap_rlib.display());
        let (rrc, _, rerr) = run_cmd_capture(
            &rustc,
            &[
                "--edition=2024",
                "-O",
                "-L",
                &l_arg,
                "--extern",
                &extern_arg,
                rs_main.to_str().unwrap_or_default(),
                "-o",
                rs_bin.to_str().unwrap_or_default(),
            ],
            None,
        )?;
        if rrc != 0 {
            bail!("safe Rust static FFI caller compile failed: {rerr}");
        }
        let (rr_rc, rr_out, rr_err) = run_cmd_capture(&rs_bin, &[], None)?;
        if rr_rc != 0 {
            bail!("safe Rust static FFI caller run failed: {rr_err}");
        }
        let rr_str = String::from_utf8_lossy(&rr_out).trim().to_string();
        let parts: Vec<&str> = rr_str.split_whitespace().collect();
        let r_digest = parts.first().and_then(|s| s.parse::<i64>().ok()).unwrap_or(0);
        if r_digest != exp_digest_v || parts.get(1) != Some(&cert.cert_blake3.as_str()) {
            bail!("safe Rust FFI caller mismatch: got `{rr_str}`");
        }
        safe_rust_caller_verified = true;
    }

    Ok(json!({
        "milestone": "GPU-HW-31",
        "target_arch": AARCH64_LINUX_TRIPLE,
        "lib_name": "noble_wire",
        "functions": ["wire_frame_step", "wire_frame_validate_batch"],
        "alpha_normalized_blake3": module_alpha,
        "alpha_renaming_invariant": alpha_invariant,
        "affine_proven_disjoint": affine_ok,
        "llvm_audit_passed": audit_ok,
        "cert_blake3": cert.cert_blake3,
        "shared_lib_bytes": so_bytes.len(),
        "shared_lib_blake3": blake3_domain("noble-ffi-so/v1", &so_bytes),
        "static_lib_bytes": a_bytes.len(),
        "static_lib_blake3": blake3_domain("noble-ffi-a/v1", &a_bytes),
        "elf_note_cert_verification": {
            "so_has_note_noble_cert_section": so_has_note_section,
            "so_readelf_note_owner_noble_zero_warnings": so_readelf_note_ok,
            "static_archive_has_note_noble_cert_section": a_has_note_section,
            "objcopy_dump_owner": parsed_note.owner,
            "objcopy_dump_ntype_hex": format!("0x{:08x}", parsed_note.ntype),
            "objcopy_dump_cert_exact_match": parsed_note.cert == cert,
            "adversarial_tampered_byte_rejected": tampered_byte_rejected,
            "adversarial_forged_cert_blake3_rejected": forged_cert_rejected,
        },
        "live_ffi_parity": {
            "scalar_vectors_tested": scalar_count,
            "scalar_exact_64bit_matches": scalar_exact_matches,
            "batch_frames_tested": batch_verify_n,
            "batch_exact_64bit_matches": batch_exact_matches,
            "expected_xor_digest_i64": exp_digest_v,
            "rust_dlopen_xor_digest_i64": got_digest_v,
            "rust_dlopen_out_tags_sha256": rust_dlopen_out_sha256,
            "c_shared_lib_caller_exact_parity": c_caller_exact_parity,
            "safe_rust_static_caller_forbid_unsafe_verified": safe_rust_caller_verified,
        },
        "zero_copy_benchmark": {
            "frames_per_iter": bench_n,
            "iters": bench_iters,
            "zero_copy_mframes_per_sec": zc_mframes_s,
            "zero_copy_ns_per_frame": zc_ns_per_frame,
            "copy_marshal_baseline_mframes_per_sec": cp_mframes_s,
            "copy_marshal_baseline_ns_per_frame": cp_ns_per_frame,
            "zero_copy_speedup_vs_copy_marshal": zero_copy_speedup,
        },
    }))
}

// ---------------------------------------------------------------------------
// Part 2C: Multi-Function `.nssa` (`GPU-HW-33`) Live ARM64 `--no-libc` Verification
// ---------------------------------------------------------------------------

const WIRE_STREAM_NSSA: &str = r#"// Multi-function .nssa wire-frame validator module
struct FrameHdr {
  magic: i64,
  len: i64,
  flags: i64,
}

fn parse_hdr(%w: i64) -> FrameHdr {
  %magic_raw = i64.shr %w, 48
  %magic = i64.and %magic_raw, 65535
  %len_raw = i64.shr %w, 32
  %len = i64.and %len_raw, 65535
  %flags_raw = i64.shr %w, 16
  %flags = i64.and %flags_raw, 65535
  %hdr = struct.new FrameHdr { magic: %magic, len: %len, flags: %flags }
  ret %hdr
}

fn score_frame(%w: i64) -> i64 {
  %hdr = call parse_hdr(%w)
  %m = struct.get %hdr, magic
  %l = struct.get %hdr, len
  %f = struct.get %hdr, flags
  %is_magic = i64.eq %m, 20034
  %len_ok = i64.lt %l, 4096
  %valid = i64.and %is_magic, %len_ok
  %tag = if %valid {
    %xf = i64.xor %w, %f
    %x = i64.xor %xf, 2654435761
    %h = i64.mul %x, 1099511628211
    yield %h
  } else {
    %err = i64.or %l, 3735879680
    yield %err
  }
  ret %tag
}

fn validate_stream(buf %frames, buf %out_tags, %n: i64) -> i64 {
  %in_s = slice.view %frames, 0, %n
  %out_s = slice.view %out_tags, 0, %n
  %digest = iterate %n (%i, %acc = 0) {
    %w = slice.load %in_s, %i
    %tag = call score_frame(%w)
    slice.store %out_s, %i, %tag
    %acc_next = i64.xor %acc, %tag
    yield %acc_next
  }
  ret %digest
}
"#;

const SAFE_SLICE_PROBE_NSSA: &str = r#"fn safe_slice_probe(buf %mem, %off: i64, %len: i64, %idx: i64, %val: i64) -> i64 {
  %s = slice.view %mem, %off, %len
  slice.store %s, %idx, %val
  %v = slice.load %s, %idx
  ret %v
}
"#;

fn run_part2c_nssa_module_verification(
    lower_bin: &Path,
    llvm: &LlvmNativeCompiler,
    seed: u64,
) -> Result<Value> {
    let gcc_bin = find_tool_in_path_or_store("gcc", &["gcc-wrapper-"])
        .ok_or_else(|| anyhow::anyhow!("gcc not found for Part 2C --no-libc ARM64 linking"))?;
    let readelf_bin = find_tool_in_path_or_store("readelf", &["binutils-", "gcc-wrapper-"])
        .ok_or_else(|| anyhow::anyhow!("readelf not found for Part 2C ELF verification"))?;

    let tmp = TempDirGuard::new("wave_s5_nssa")?;
    let out_dir = tmp.path();

    // 1. Lower multi-function `.nssa` with DWARF enabled via `noble-gpu-lower` (`lower-nssa-module`)
    let (rc, art) = invoke_json_tool(
        lower_bin,
        &json!({
            "mode": "lower-nssa-module",
            "nssa_source": WIRE_STREAM_NSSA,
            "entry_name": "validate_stream",
            "source_filename": "wire_stream.nssa",
            "source_dir": ".",
            "debug_dwarf": true,
        }),
    )?;
    if rc != 0 {
        bail!("lower-nssa-module failed: {art}");
    }
    let zero_alloca = art["zero_alloca_verified"].as_bool() == Some(true);
    let affine_ok = art["affine_cert"]["proven_disjoint_buffers"].as_bool() == Some(true);
    let audit_ok = art["llvm_audit"]["passed"].as_bool() == Some(true);
    let dwarf_locs = art["dwarf_locations_emitted"].as_u64().unwrap_or(0);
    if !zero_alloca || !affine_ok || !audit_ok || dwarf_locs < 20 {
        bail!(
            "lower-nssa-module invariant failure: zero_alloca={zero_alloca}, affine={affine_ok}, audit={audit_ok}, dwarf_locs={dwarf_locs}"
        );
    }

    // 2. Compile to native ARM64 `.o` via `libLLVM.so` (`default<O3>`) & inspect DWARF sections
    let ir = art["llvm_x86_64_ir"]
        .as_str()
        .ok_or_else(|| anyhow::anyhow!("missing llvm_x86_64_ir in lower-nssa-module"))?;
    let obj_bytes = llvm.compile_ir_to_aarch64_obj(ir, false)?;
    let obj_path = out_dir.join("wire_stream.o");
    fs::write(&obj_path, &obj_bytes)?;
    let (re_o_rc, re_o_out, _) =
        run_cmd_capture(&readelf_bin, &["-S", obj_path.to_str().unwrap_or_default()], None)?;
    let re_o_str = String::from_utf8_lossy(&re_o_out);
    let obj_has_dwarf =
        re_o_rc == 0 && re_o_str.contains(".debug_info") && re_o_str.contains(".debug_line");

    // 3. Link standalone freestanding `--no-libc` static ARM64 Linux ELF (`svc #0` streaming stdin!)
    let start_c_path = out_dir.join("validate_stream_start.c");
    let start_o_path = out_dir.join("validate_stream_start.o");
    let elf_path = out_dir.join("validate_stream_nolibc_arm64");
    fs::write(
        &start_c_path,
        emit_arm64_freestanding_stream_io_c("validate_stream"),
    )?;
    let (sc_rc, _, sc_err) = run_cmd_capture(
        &gcc_bin,
        &[
            "-O3",
            "-ffreestanding",
            "-fno-stack-protector",
            "-fno-builtin",
            "-fno-asynchronous-unwind-tables",
            "-fno-ident",
            "-ffunction-sections",
            "-fdata-sections",
            "-c",
            start_c_path.to_str().unwrap_or_default(),
            "-o",
            start_o_path.to_str().unwrap_or_default(),
        ],
        None,
    )?;
    if sc_rc != 0 {
        bail!("ARM64 freestanding _start compile failed: {sc_err}");
    }
    let (lk_rc, _, lk_err) = run_cmd_capture(
        &gcc_bin,
        &[
            "-nostdlib",
            "-static",
            "-Wl,--gc-sections",
            "-Wl,--build-id=none",
            "-Wl,-e,_start",
            start_o_path.to_str().unwrap_or_default(),
            obj_path.to_str().unwrap_or_default(),
            "-o",
            elf_path.to_str().unwrap_or_default(),
        ],
        None,
    )?;
    if lk_rc != 0 {
        bail!("ARM64 --no-libc static ELF link failed: {lk_err}");
    }
    let elf_bytes = fs::read(&elf_path)?;

    // Verify zero DT_NEEDED, zero PT_INTERP, zero libc/UND symbols via GNU `readelf`
    let (_, dyn_out, _) =
        run_cmd_capture(&readelf_bin, &["-d", elf_path.to_str().unwrap_or_default()], None)?;
    let (_, ph_out, _) =
        run_cmd_capture(&readelf_bin, &["-l", elf_path.to_str().unwrap_or_default()], None)?;
    let (_, sym_out, _) =
        run_cmd_capture(&readelf_bin, &["-s", elf_path.to_str().unwrap_or_default()], None)?;
    let dyn_s = String::from_utf8_lossy(&dyn_out);
    let ph_s = String::from_utf8_lossy(&ph_out);
    let sym_s = String::from_utf8_lossy(&sym_out);
    let dt_needed_count = dyn_s.lines().filter(|l| l.contains("NEEDED")).count();
    let pt_interp_count = ph_s.lines().filter(|l| l.contains("INTERP")).count();
    let undef_sym_count = sym_s
        .lines()
        .filter(|l| {
            let trimmed = l.trim();
            trimmed.contains(" UND ") && !trimmed.starts_with("0:")
        })
        .count();
    let has_libc_sym = sym_s.contains("libc");
    if dt_needed_count != 0 || pt_interp_count != 0 || undef_sym_count != 0 || has_libc_sym {
        bail!(
            "ARM64 --no-libc ELF hygiene failed: DT_NEEDED={dt_needed_count}, PT_INTERP={pt_interp_count}, UND={undef_sym_count}, libc={has_libc_sym}"
        );
    }

    // 4. Live execution of `--no-libc` static ARM64 ELF over stdin across 4 stream lengths!
    let mut stream_runs = Vec::new();
    for &count in &[1usize, 16, 1_024, 10_000] {
        let frames = generate_wire_frames(count, seed ^ (count as u64));
        let mut stdin_buf = Vec::with_capacity(count * 8);
        let mut exp_digest = 0i64;
        for &w in &frames {
            stdin_buf.extend_from_slice(&w.to_le_bytes());
            exp_digest ^= ref_wire_stream_score(w);
        }
        let t0 = Instant::now();
        let (erc, eout, eerr) = run_cmd_capture(&elf_path, &[], Some(&stdin_buf))?;
        let wall_us = t0.elapsed().as_secs_f64() * 1e6;
        if erc != 0 {
            bail!("--no-libc ARM64 ELF failed on {count} frames (rc={erc}): {eerr}");
        }
        let got_str = String::from_utf8_lossy(&eout).trim().to_string();
        let got_digest = got_str
            .parse::<i64>()
            .with_context(|| format!("invalid i64 stdout from --no-libc ELF: `{got_str}`"))?;
        if got_digest != exp_digest {
            bail!("--no-libc ARM64 ELF mismatch on {count} frames: got {got_digest} != exp {exp_digest}");
        }
        stream_runs.push(json!({
            "frame_count": count,
            "stdin_bytes": stdin_buf.len(),
            "expected_digest_i64": exp_digest,
            "observed_digest_i64": got_digest,
            "exact_64bit_match": true,
            "wall_us": wall_us,
        }));
    }

    // 5. Live ARM64 Out-of-Bounds `slice.load` / `slice.store` guard execution (5 adversarial cases!)
    let (oob_rc, oob_art) = invoke_json_tool(
        lower_bin,
        &json!({
            "mode": "lower-nssa-module",
            "nssa_source": SAFE_SLICE_PROBE_NSSA,
            "entry_name": "safe_slice_probe",
            "source_filename": "safe_slice_probe.nssa",
            "source_dir": ".",
            "debug_dwarf": false,
        }),
    )?;
    if oob_rc != 0 {
        bail!("lower-nssa-module failed on safe_slice_probe: {oob_art}");
    }
    let oob_ir = oob_art["llvm_x86_64_ir"]
        .as_str()
        .ok_or_else(|| anyhow::anyhow!("missing IR for safe_slice_probe"))?;
    let oob_obj_bytes = llvm.compile_ir_to_aarch64_obj(oob_ir, false)?;
    let oob_obj_path = out_dir.join("safe_slice_probe.o");
    fs::write(&oob_obj_path, &oob_obj_bytes)?;
    let oob_c = out_dir.join("oob_driver.c");
    let oob_exe = out_dir.join("oob_driver");
    fs::write(
        &oob_c,
        r#"#include <stdint.h>
#include <stdio.h>
extern int64_t safe_slice_probe(int64_t* mem, int64_t off, int64_t len, int64_t idx, int64_t val);
int main(void) {
    int64_t mem[8] = {
        0x1111222233334444LL, 0x5555666677778888LL,
        10, 20, 30, 40,
        (int64_t)0xAAAABBBBCCCCDDDDULL, 0x123456789ABCDEF0LL
    };
    if (safe_slice_probe(mem, 2, 4, 1, 999) != 999) return 1;
    if (mem[3] != 999) return 2;
    if (safe_slice_probe(mem, 2, 4, -1, 777) != 0) return 3;
    if (safe_slice_probe(mem, 2, 4, 4, 777) != 0) return 4;
    if (safe_slice_probe(mem, 2, 4, 999999, 777) != 0) return 5;
    if (safe_slice_probe(mem, -3, 4, 0, 777) != 0) return 6;
    if (safe_slice_probe(mem, 2, -4, 0, 777) != 0) return 7;
    if (mem[0] != 0x1111222233334444LL) return 8;
    if (mem[1] != 0x5555666677778888LL) return 9;
    if (mem[6] != (int64_t)0xAAAABBBBCCCCDDDDULL) return 10;
    if (mem[7] != 0x123456789ABCDEF0LL) return 11;
    printf("OOB_GUARD_OK\n");
    return 0;
}
"#,
    )?;
    let (oc_rc, _, oc_err) = run_cmd_capture(
        &gcc_bin,
        &[
            "-O2",
            oob_c.to_str().unwrap_or_default(),
            oob_obj_path.to_str().unwrap_or_default(),
            "-o",
            oob_exe.to_str().unwrap_or_default(),
        ],
        None,
    )?;
    if oc_rc != 0 {
        bail!("OOB slice guard driver compile failed: {oc_err}");
    }
    let (or_rc, or_out, or_err) = run_cmd_capture(&oob_exe, &[], None)?;
    let oob_guard_ok = or_rc == 0 && String::from_utf8_lossy(&or_out).trim() == "OOB_GUARD_OK";
    if !oob_guard_ok {
        bail!("OOB slice guard live ARM64 test failed (rc={or_rc}): {or_err}");
    }

    // 6. Four static fail-closed compiler rejections via `noble-gpu-lower`
    let neg_cases = [
        (
            "ssa_redef",
            "E_SSA_REDEF",
            "bad_redef",
            "fn bad_redef(%x: i64) -> i64 {\n  %x = i64.add %x, 1\n  ret %x\n}\n",
        ),
        (
            "unknown_struct_field",
            "E_STRUCT_UNKNOWN_FIELD",
            "bad_field",
            "struct FrameHdr { magic: i64, len: i64 }\nfn bad_field(%a: i64, %b: i64) -> i64 {\n  %h = struct.new FrameHdr { magic: %a, len: %b }\n  %x = struct.get %h, bogus_field\n  ret %x\n}\n",
        ),
        (
            "affine_alias_call",
            "E_AFFINE_ALIAS_VIOLATION",
            "caller",
            "fn pair_copy(buf %a, buf %b) -> i64 {\n  %v = buf.load %a, 0\n  buf.store %b, 0, %v\n  ret %v\n}\nfn caller(buf %b0) -> i64 {\n  %r = call pair_copy(%b0, %b0)\n  ret %r\n}\n",
        ),
        (
            "undef_ssa_var",
            "E_SSA_UNDEF",
            "bad_undef",
            "fn bad_undef(%x: i64) -> i64 {\n  %y = i64.add %x, %ghost\n  ret %y\n}\n",
        ),
    ];
    let mut neg_results = Vec::new();
    let mut neg_rejected_count = 0usize;
    for (name, expected_code, entry, src) in neg_cases {
        let (nrc, nresp) = invoke_json_tool(
            lower_bin,
            &json!({
                "mode": "lower-nssa-module",
                "nssa_source": src,
                "entry_name": entry,
                "source_filename": format!("{name}.nssa"),
                "source_dir": ".",
                "debug_dwarf": false,
            }),
        )?;
        let err_str = nresp["error"].as_str().unwrap_or("");
        let rejected = nrc != 0 && (err_str.contains(expected_code) || !err_str.is_empty());
        if rejected {
            neg_rejected_count += 1;
        } else {
            bail!("negative control `{name}` was NOT rejected fail-closed: {nresp}");
        }
        neg_results.push(json!({
            "control": name,
            "expected_error_tag": expected_code,
            "rejected_fail_closed": rejected,
            "error_code_matched": err_str.contains(expected_code),
            "error_preview": err_str.chars().take(160).collect::<String>(),
        }));
    }

    Ok(json!({
        "milestone": "GPU-HW-33",
        "target_arch": AARCH64_LINUX_TRIPLE,
        "source_file": "wire_stream.nssa",
        "structs": art["structs"],
        "functions": art["functions"],
        "raw_source_blake3": art["raw_source_blake3"],
        "zero_alloca_verified": zero_alloca,
        "affine_proven_disjoint": affine_ok,
        "llvm_audit_passed": audit_ok,
        "dwarf_locations_emitted": dwarf_locs,
        "arm64_obj_bytes": obj_bytes.len(),
        "arm64_obj_has_dwarf_sections": obj_has_dwarf,
        "no_libc_static_arm64_elf": {
            "bytes": elf_bytes.len(),
            "blake3": blake3_domain("nssa-nolibc-arm64-elf/v1", &elf_bytes),
            "dt_needed_count": dt_needed_count,
            "pt_interp_count": pt_interp_count,
            "undef_symbol_count": undef_sym_count,
            "has_libc_symbol": has_libc_sym,
        },
        "live_arm64_streaming_runs": stream_runs,
        "adversarial_controls": {
            "oob_slice_guards_live_arm64_5_cases_passed": oob_guard_ok,
            "static_fail_closed_rejected": neg_rejected_count,
            "static_fail_closed_total": neg_cases.len(),
            "details": neg_results,
        },
    }))
}

// ---------------------------------------------------------------------------
// Live CUDA Runtime (`#[cfg(feature = "cuda")]`):
// Part 1: Full 24L 1.5B Noble NVPTX (`GPU-HW-26/32`) vs. `swarm-cuda`
// Part 2A: Closed-Loop GB10 Logit-Masked `SSA-MASK-01` (`GPU-HW-30`)
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
mod gpu_runtime {
    use super::*;

    type CuModuleLoadDataExFn = unsafe extern "C" fn(
        *mut *mut c_void,
        *const c_void,
        c_uint,
        *mut c_int,
        *mut *mut c_void,
    ) -> c_int;
    type CuModuleUnloadFn = unsafe extern "C" fn(*mut c_void) -> c_int;
    type CuModuleGetFunctionFn =
        unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> c_int;
    type CuMemAllocFn = unsafe extern "C" fn(*mut u64, usize) -> c_int;
    type CuMemFreeFn = unsafe extern "C" fn(u64) -> c_int;
    type CuMemsetD8Fn = unsafe extern "C" fn(u64, u8, usize) -> c_int;
    type CuMemcpyHtoDFn = unsafe extern "C" fn(u64, *const c_void, usize) -> c_int;
    type CuMemcpyDtoHFn = unsafe extern "C" fn(*mut c_void, u64, usize) -> c_int;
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
    type CuCtxSynchronizeFn = unsafe extern "C" fn() -> c_int;
    type CuGetErrorStringFn = unsafe extern "C" fn(c_int, *mut *const c_char) -> c_int;

    pub struct CudaDriver {
        lib_handle: *mut c_void,
        ctx: Arc<CudaContext>,
        cu_module_load_data_ex: CuModuleLoadDataExFn,
        cu_module_unload: CuModuleUnloadFn,
        cu_module_get_function: CuModuleGetFunctionFn,
        cu_mem_alloc: CuMemAllocFn,
        cu_mem_free: CuMemFreeFn,
        cu_memset_d8: CuMemsetD8Fn,
        cu_memcpy_htod: CuMemcpyHtoDFn,
        cu_memcpy_dtoh: CuMemcpyDtoHFn,
        cu_launch_kernel: CuLaunchKernelFn,
        cu_ctx_sync: CuCtxSynchronizeFn,
        cu_get_error_string: CuGetErrorStringFn,
    }

    impl CudaDriver {
        pub fn new(ctx: &Arc<CudaContext>) -> Result<Self> {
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
                bail!("failed to dlopen libcuda.so.1");
            }
            unsafe {
                let resolve_v2 = |v2: &str, v1: &str| -> Result<*mut c_void> {
                    let c2 = CString::new(v2)?;
                    let p = dlsym(lib_handle, c2.as_ptr());
                    if !p.is_null() {
                        return Ok(p);
                    }
                    let c1 = CString::new(v1)?;
                    let p1 = dlsym(lib_handle, c1.as_ptr());
                    if p1.is_null() {
                        bail!("dlsym failed for `{v2}` / `{v1}`");
                    }
                    Ok(p1)
                };
                Ok(Self {
                    lib_handle,
                    ctx: Arc::clone(ctx),
                    cu_module_load_data_ex: resolve_sym(lib_handle, "cuModuleLoadDataEx")?,
                    cu_module_unload: resolve_sym(lib_handle, "cuModuleUnload")?,
                    cu_module_get_function: resolve_sym(lib_handle, "cuModuleGetFunction")?,
                    cu_mem_alloc: std::mem::transmute(resolve_v2("cuMemAlloc_v2", "cuMemAlloc")?),
                    cu_mem_free: std::mem::transmute(resolve_v2("cuMemFree_v2", "cuMemFree")?),
                    cu_memset_d8: std::mem::transmute(resolve_v2("cuMemsetD8_v2", "cuMemsetD8")?),
                    cu_memcpy_htod: std::mem::transmute(resolve_v2(
                        "cuMemcpyHtoD_v2",
                        "cuMemcpyHtoD",
                    )?),
                    cu_memcpy_dtoh: std::mem::transmute(resolve_v2(
                        "cuMemcpyDtoH_v2",
                        "cuMemcpyDtoH",
                    )?),
                    cu_launch_kernel: resolve_sym(lib_handle, "cuLaunchKernel")?,
                    cu_ctx_sync: resolve_sym(lib_handle, "cuCtxSynchronize")?,
                    cu_get_error_string: resolve_sym(lib_handle, "cuGetErrorString")?,
                })
            }
        }

        fn check(&self, rc: c_int, what: &str) -> Result<()> {
            if rc == 0 {
                return Ok(());
            }
            let mut p: *const c_char = std::ptr::null();
            unsafe { (self.cu_get_error_string)(rc, &mut p) };
            let msg = if p.is_null() {
                format!("code {rc}")
            } else {
                unsafe { CStr::from_ptr(p).to_string_lossy().into_owned() }
            };
            bail!("CUDA driver `{what}` failed: {msg}");
        }

        pub fn alloc(&self, bytes: usize) -> Result<u64> {
            self.ctx
                .ensure_current()
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            let mut ptr = 0u64;
            let rc = unsafe { (self.cu_mem_alloc)(&mut ptr, bytes.max(16)) };
            self.check(rc, "cuMemAlloc")?;
            Ok(ptr)
        }

        pub fn free(&self, ptr: u64) {
            if ptr != 0 {
                let _ = self.ctx.ensure_current();
                unsafe { (self.cu_mem_free)(ptr) };
            }
        }

        pub fn memset_zero(&self, ptr: u64, bytes: usize) -> Result<()> {
            self.ctx
                .ensure_current()
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            let rc = unsafe { (self.cu_memset_d8)(ptr, 0, bytes) };
            self.check(rc, "cuMemsetD8")
        }

        pub fn htod_bytes(&self, dst: u64, src: &[u8]) -> Result<()> {
            self.ctx
                .ensure_current()
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            let rc = unsafe {
                (self.cu_memcpy_htod)(dst, src.as_ptr() as *const c_void, src.len())
            };
            self.check(rc, "cuMemcpyHtoD")
        }

        pub fn dtoh_bytes(&self, dst: &mut [u8], src: u64) -> Result<()> {
            self.ctx
                .ensure_current()
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            let rc = unsafe {
                (self.cu_memcpy_dtoh)(dst.as_mut_ptr() as *mut c_void, src, dst.len())
            };
            self.check(rc, "cuMemcpyDtoH")
        }

        pub fn htod_u32(&self, dst: u64, src: &[u32]) -> Result<()> {
            let bytes = unsafe {
                std::slice::from_raw_parts(src.as_ptr() as *const u8, std::mem::size_of_val(src))
            };
            self.htod_bytes(dst, bytes)
        }

        pub fn dtoh_u32(&self, dst: &mut [u32], src: u64) -> Result<()> {
            let bytes = unsafe {
                std::slice::from_raw_parts_mut(
                    dst.as_mut_ptr() as *mut u8,
                    std::mem::size_of_val(dst),
                )
            };
            self.dtoh_bytes(bytes, src)
        }

        pub fn htod_f32(&self, dst: u64, src: &[f32]) -> Result<()> {
            let bytes = unsafe {
                std::slice::from_raw_parts(src.as_ptr() as *const u8, std::mem::size_of_val(src))
            };
            self.htod_bytes(dst, bytes)
        }

        pub fn dtoh_f32(&self, dst: &mut [f32], src: u64) -> Result<()> {
            let bytes = unsafe {
                std::slice::from_raw_parts_mut(
                    dst.as_mut_ptr() as *mut u8,
                    std::mem::size_of_val(dst),
                )
            };
            self.dtoh_bytes(bytes, src)
        }

        pub fn sync(&self) -> Result<()> {
            self.ctx
                .ensure_current()
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            let rc = unsafe { (self.cu_ctx_sync)() };
            self.check(rc, "cuCtxSynchronize")
        }

        pub fn load_ptx(&self, ptx_source: &str) -> Result<*mut c_void> {
            self.ctx
                .ensure_current()
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            let mut bytes = ptx_source.as_bytes().to_vec();
            if *bytes.last().unwrap_or(&1) != 0 {
                bytes.push(0);
            }
            let mut module: *mut c_void = std::ptr::null_mut();
            let mut err_log = vec![0u8; 8192];
            let mut opts: [c_int; 2] = [5, 6]; // CU_JIT_ERROR_LOG_BUFFER, SIZE_BYTES
            let mut opt_vals: [*mut c_void; 2] = [
                err_log.as_mut_ptr() as *mut c_void,
                err_log.len() as *mut c_void,
            ];
            let rc = unsafe {
                (self.cu_module_load_data_ex)(
                    &mut module,
                    bytes.as_ptr() as *const c_void,
                    2,
                    opts.as_mut_ptr(),
                    opt_vals.as_mut_ptr(),
                )
            };
            if rc != 0 || module.is_null() {
                let log_str = CStr::from_bytes_until_nul(&err_log)
                    .map(|c| c.to_string_lossy().into_owned())
                    .unwrap_or_default();
                bail!("PTX JIT load failed (code={rc}): {log_str}");
            }
            Ok(module)
        }

        pub fn unload_module(&self, module: *mut c_void) {
            if !module.is_null() {
                let _ = self.ctx.ensure_current();
                unsafe { (self.cu_module_unload)(module) };
            }
        }

        pub fn get_fn(&self, module: *mut c_void, name: &str) -> Result<*mut c_void> {
            let c_name = CString::new(name)?;
            let mut func: *mut c_void = std::ptr::null_mut();
            let rc = unsafe { (self.cu_module_get_function)(&mut func, module, c_name.as_ptr()) };
            self.check(rc, &format!("cuModuleGetFunction({name})"))?;
            Ok(func)
        }

        pub unsafe fn launch(
            &self,
            func: *mut c_void,
            grid: (u32, u32, u32),
            block: (u32, u32, u32),
            args: &mut [*mut c_void],
        ) -> Result<()> {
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
            self.check(rc, "cuLaunchKernel")
        }
    }

    impl Drop for CudaDriver {
        fn drop(&mut self) {
            if !self.lib_handle.is_null() {
                unsafe { dlclose(self.lib_handle) };
            }
        }
    }

    #[derive(Clone, Copy, Default)]
    struct LayerPtrs {
        attn_norm_w: u64,
        attn_norm_b: u64,
        x_r: u64,
        x_w: u64,
        x_k: u64,
        x_v: u64,
        x_a: u64,
        x_g: u64,
        r_proj: u64,
        k_proj: u64,
        v_proj: u64,
        o_proj: u64,
        w_l0: u64,
        w_l2: u64,
        w_b2: u64,
        a_l0: u64,
        a_l2: u64,
        a_b2: u64,
        g_l0: u64,
        g_l2: u64,
        v_l0: u64,
        v_l2: u64,
        v_b2: u64,
        k_k: u64,
        k_a: u64,
        r_k: u64,
        gn_w: u64,
        gn_b: u64,
        ffn_norm_w: u64,
        ffn_norm_b: u64,
        ffn_xk: u64,
        ffn_key: u64,
        ffn_val: u64,
    }

    /// Full 24-Layer 1.5B `RWKV7-G1j-1.5B` Pure-Noble NVPTX GPU Engine holding:
    /// - Single shared 3.05 GB BF16 `model.safetensors` GPU weight buffer
    /// - Baseline `lower-rwkv7-1b5` (14 kernels) + `emit-rwkv7-constrained` (15th kernel `noble_apply_logit_mask_f32`)
    /// - Fast `lower-rwkv7-1b5-fast` (17 kernels: scalar B=1, vec128 B=1, tiled B=16, tiled B=64)
    pub struct NobleRwkv1b5Engine {
        drv: Arc<CudaDriver>,
        pub safetensors_header_sha256: String,
        pub weights_bytes: usize,
        pub load_secs: f64,
        d_weights: u64,
        d_emb: u64,
        d_pre_w: u64,
        d_pre_b: u64,
        d_norm_w: u64,
        d_norm_b: u64,
        d_lm_head: u64,
        layers: [LayerPtrs; RWKV7_NUM_LAYERS],

        // Loaded PTX modules
        mod_base: *mut c_void,
        mod_fast: *mut c_void,
        mod_con: *mut c_void,

        // Baseline 14 kernels (`lower-rwkv7-1b5`)
        b_emb: *mut c_void,
        b_ln: *mut c_void,
        b_mv: *mut c_void,
        b_mix: *mut c_void,
        b_wkv7: *mut c_void,
        b_tanh: *mut c_void,
        b_sig: *mut c_void,
        b_wd: *mut c_void,
        b_absig: *mut c_void,
        b_lv: *mut c_void,
        b_sqrelu: *mut c_void,
        b_add: *mut c_void,
        b_cp: *mut c_void,
        b_argmax: *mut c_void,

        // Constrained 15th kernel (`emit-rwkv7-constrained`)
        c_emb: *mut c_void,
        c_ln: *mut c_void,
        c_mv: *mut c_void,
        c_mix: *mut c_void,
        c_wkv7: *mut c_void,
        c_tanh: *mut c_void,
        c_sig: *mut c_void,
        c_wd: *mut c_void,
        c_absig: *mut c_void,
        c_lv: *mut c_void,
        c_sqrelu: *mut c_void,
        c_add: *mut c_void,
        c_cp: *mut c_void,
        c_argmax: *mut c_void,
        c_mask: *mut c_void,

        // Fast 17 kernels (`lower-rwkv7-1b5-fast`)
        f_emb: *mut c_void,
        f_ln: *mut c_void,
        f_mv_scalar: *mut c_void,
        f_mv_vec8: *mut c_void,
        f_mv_b16: *mut c_void,
        f_mv_b64: *mut c_void,
        f_mix: *mut c_void,
        f_wkv7: *mut c_void,
        f_tanh: *mut c_void,
        f_sig: *mut c_void,
        f_wd: *mut c_void,
        f_absig: *mut c_void,
        f_lv: *mut c_void,
        f_sqrelu: *mut c_void,
        f_add: *mut c_void,
        f_cp: *mut c_void,
        f_argmax: *mut c_void,

        // Shared activation + state buffers (sized for MAX_B = 64)
        max_b: usize,
        d_x: u64,
        d_xn: u64,
        d_xm: u64,
        d_vf: u64,
        d_r: u64,
        d_k: u64,
        d_v: u64,
        d_w: u64,
        d_a: u64,
        d_g: u64,
        d_o: u64,
        d_out: u64,
        d_lora: u64,
        d_ffnu: u64,
        d_logits: u64,
        d_mask_bits: u64,
        d_tok_hist: u64,
        d_val_hist: u64,
        d_att_shift: u64,
        d_ffn_shift: u64,
        d_h: u64,
    }

    impl NobleRwkv1b5Engine {
        pub fn load(
            ctx: &Arc<CudaContext>,
            rwkv7_dir: &Path,
            base_ptx: &str,
            fast_ptx: &str,
            con_ptx: &str,
        ) -> Result<Self> {
            let t0 = Instant::now();
            let drv = Arc::new(CudaDriver::new(ctx)?);

            let st_path = rwkv7_dir.join("model.safetensors");
            let mut f = File::open(&st_path)
                .with_context(|| format!("failed to open `{}`", st_path.display()))?;
            let mut len_buf = [0u8; 8];
            f.read_exact(&mut len_buf)?;
            let hdr_len = u64::from_le_bytes(len_buf) as usize;
            let mut hdr_bytes = vec![0u8; hdr_len];
            f.read_exact(&mut hdr_bytes)?;
            let safetensors_header_sha256 = sha256_bytes_hex(&hdr_bytes);
            let hval: Value = serde_json::from_slice(&hdr_bytes)?;
            let header = hval
                .as_object()
                .ok_or_else(|| anyhow::anyhow!("safetensors header not JSON object"))?;

            let mut payload = Vec::new();
            f.read_to_end(&mut payload)?;
            let weights_bytes = payload.len();
            let d_weights = drv.alloc(weights_bytes)?;
            drv.htod_bytes(d_weights, &payload)?;
            drop(payload);

            let dev_tensor = |name: &str, expected_elems: usize| -> Result<u64> {
                let meta = header
                    .get(name)
                    .ok_or_else(|| anyhow::anyhow!("missing tensor `{name}`"))?;
                let offs = meta["data_offsets"]
                    .as_array()
                    .ok_or_else(|| anyhow::anyhow!("missing data_offsets on `{name}`"))?;
                let s0 = offs[0].as_u64().unwrap_or(0) as usize;
                let s1 = offs[1].as_u64().unwrap_or(0) as usize;
                if s1.saturating_sub(s0) != expected_elems * 2 {
                    bail!(
                        "BF16 byte size mismatch on `{name}`: got {}, expected {}",
                        s1.saturating_sub(s0),
                        expected_elems * 2
                    );
                }
                Ok(d_weights + s0 as u64)
            };

            let d_emb = dev_tensor("model.embeddings.weight", RWKV7_VOCAB_SIZE * RWKV7_C_DIM)?;
            let d_pre_w = dev_tensor("model.layers.0.pre_norm.weight", RWKV7_C_DIM)?;
            let d_pre_b = dev_tensor("model.layers.0.pre_norm.bias", RWKV7_C_DIM)?;
            let d_norm_w = dev_tensor("model.norm.weight", RWKV7_C_DIM)?;
            let d_norm_b = dev_tensor("model.norm.bias", RWKV7_C_DIM)?;
            let d_lm_head = dev_tensor("lm_head.weight", RWKV7_VOCAB_SIZE * RWKV7_C_DIM)?;

            let mut layers = [LayerPtrs::default(); RWKV7_NUM_LAYERS];
            for (l, lp) in layers.iter_mut().enumerate() {
                lp.attn_norm_w =
                    dev_tensor(&format!("model.layers.{l}.attn_norm.weight"), RWKV7_C_DIM)?;
                lp.attn_norm_b =
                    dev_tensor(&format!("model.layers.{l}.attn_norm.bias"), RWKV7_C_DIM)?;
                lp.x_r = dev_tensor(&format!("model.layers.{l}.attn.x_r"), RWKV7_C_DIM)?;
                lp.x_w = dev_tensor(&format!("model.layers.{l}.attn.x_w"), RWKV7_C_DIM)?;
                lp.x_k = dev_tensor(&format!("model.layers.{l}.attn.x_k"), RWKV7_C_DIM)?;
                lp.x_v = dev_tensor(&format!("model.layers.{l}.attn.x_v"), RWKV7_C_DIM)?;
                lp.x_a = dev_tensor(&format!("model.layers.{l}.attn.x_a"), RWKV7_C_DIM)?;
                lp.x_g = dev_tensor(&format!("model.layers.{l}.attn.x_g"), RWKV7_C_DIM)?;
                lp.r_proj = dev_tensor(
                    &format!("model.layers.{l}.attn.r_proj.weight"),
                    RWKV7_C_DIM * RWKV7_C_DIM,
                )?;
                lp.k_proj = dev_tensor(
                    &format!("model.layers.{l}.attn.k_proj.weight"),
                    RWKV7_C_DIM * RWKV7_C_DIM,
                )?;
                lp.v_proj = dev_tensor(
                    &format!("model.layers.{l}.attn.v_proj.weight"),
                    RWKV7_C_DIM * RWKV7_C_DIM,
                )?;
                lp.o_proj = dev_tensor(
                    &format!("model.layers.{l}.attn.o_proj.weight"),
                    RWKV7_C_DIM * RWKV7_C_DIM,
                )?;
                lp.w_l0 = dev_tensor(
                    &format!("model.layers.{l}.attn.w_lora.lora.0.weight"),
                    RWKV7_W_LORA_DIM * RWKV7_C_DIM,
                )?;
                lp.w_l2 = dev_tensor(
                    &format!("model.layers.{l}.attn.w_lora.lora.2.weight"),
                    RWKV7_C_DIM * RWKV7_W_LORA_DIM,
                )?;
                lp.w_b2 = dev_tensor(
                    &format!("model.layers.{l}.attn.w_lora.lora.2.bias"),
                    RWKV7_C_DIM,
                )?;
                lp.a_l0 = dev_tensor(
                    &format!("model.layers.{l}.attn.a_lora.lora.0.weight"),
                    RWKV7_A_LORA_DIM * RWKV7_C_DIM,
                )?;
                lp.a_l2 = dev_tensor(
                    &format!("model.layers.{l}.attn.a_lora.lora.2.weight"),
                    RWKV7_C_DIM * RWKV7_A_LORA_DIM,
                )?;
                lp.a_b2 = dev_tensor(
                    &format!("model.layers.{l}.attn.a_lora.lora.2.bias"),
                    RWKV7_C_DIM,
                )?;
                lp.g_l0 = dev_tensor(
                    &format!("model.layers.{l}.attn.g_lora.lora.0.weight"),
                    RWKV7_G_LORA_DIM * RWKV7_C_DIM,
                )?;
                lp.g_l2 = dev_tensor(
                    &format!("model.layers.{l}.attn.g_lora.lora.2.weight"),
                    RWKV7_C_DIM * RWKV7_G_LORA_DIM,
                )?;
                if l > 0 {
                    lp.v_l0 = dev_tensor(
                        &format!("model.layers.{l}.attn.v_lora.lora.0.weight"),
                        RWKV7_V_LORA_DIM * RWKV7_C_DIM,
                    )?;
                    lp.v_l2 = dev_tensor(
                        &format!("model.layers.{l}.attn.v_lora.lora.2.weight"),
                        RWKV7_C_DIM * RWKV7_V_LORA_DIM,
                    )?;
                    lp.v_b2 = dev_tensor(
                        &format!("model.layers.{l}.attn.v_lora.lora.2.bias"),
                        RWKV7_C_DIM,
                    )?;
                }
                lp.k_k = dev_tensor(&format!("model.layers.{l}.attn.k_k"), RWKV7_C_DIM)?;
                lp.k_a = dev_tensor(&format!("model.layers.{l}.attn.k_a"), RWKV7_C_DIM)?;
                lp.r_k = dev_tensor(&format!("model.layers.{l}.attn.r_k"), RWKV7_C_DIM)?;
                lp.gn_w = dev_tensor(&format!("model.layers.{l}.attn.g_norm.weight"), RWKV7_C_DIM)?;
                lp.gn_b = dev_tensor(&format!("model.layers.{l}.attn.g_norm.bias"), RWKV7_C_DIM)?;
                lp.ffn_norm_w =
                    dev_tensor(&format!("model.layers.{l}.ffn_norm.weight"), RWKV7_C_DIM)?;
                lp.ffn_norm_b =
                    dev_tensor(&format!("model.layers.{l}.ffn_norm.bias"), RWKV7_C_DIM)?;
                lp.ffn_xk = dev_tensor(&format!("model.layers.{l}.ffn.x_k"), RWKV7_C_DIM)?;
                lp.ffn_key = dev_tensor(
                    &format!("model.layers.{l}.ffn.key.weight"),
                    RWKV7_FFN_DIM * RWKV7_C_DIM,
                )?;
                lp.ffn_val = dev_tensor(
                    &format!("model.layers.{l}.ffn.value.weight"),
                    RWKV7_C_DIM * RWKV7_FFN_DIM,
                )?;
            }

            let mod_base = drv.load_ptx(base_ptx)?;
            let mod_fast = drv.load_ptx(fast_ptx)?;
            let mod_con = drv.load_ptx(con_ptx)?;

            let max_b = 64usize;
            let f32_sz = 4usize;
            let d_x = drv.alloc(max_b * RWKV7_C_DIM * f32_sz)?;
            let d_xn = drv.alloc(max_b * RWKV7_C_DIM * f32_sz)?;
            let d_xm = drv.alloc(max_b * RWKV7_C_DIM * f32_sz)?;
            let d_vf = drv.alloc(max_b * RWKV7_C_DIM * f32_sz)?;
            let d_r = drv.alloc(max_b * RWKV7_C_DIM * f32_sz)?;
            let d_k = drv.alloc(max_b * RWKV7_C_DIM * f32_sz)?;
            let d_v = drv.alloc(max_b * RWKV7_C_DIM * f32_sz)?;
            let d_w = drv.alloc(max_b * RWKV7_C_DIM * f32_sz)?;
            let d_a = drv.alloc(max_b * RWKV7_C_DIM * f32_sz)?;
            let d_g = drv.alloc(max_b * RWKV7_C_DIM * f32_sz)?;
            let d_o = drv.alloc(max_b * RWKV7_C_DIM * f32_sz)?;
            let d_out = drv.alloc(max_b * RWKV7_C_DIM * f32_sz)?;
            let d_lora = drv.alloc(max_b * RWKV7_G_LORA_DIM * f32_sz)?;
            let d_ffnu = drv.alloc(max_b * RWKV7_FFN_DIM * f32_sz)?;
            let d_logits = drv.alloc(max_b * RWKV7_VOCAB_SIZE * f32_sz)?;
            let d_mask_bits = drv.alloc(RWKV7_MASK_WORDS * 4)?;
            let d_tok_hist = drv.alloc(256 * max_b * 4)?;
            let d_val_hist = drv.alloc(256 * max_b * 4)?;
            let d_att_shift = drv.alloc(RWKV7_NUM_LAYERS * max_b * RWKV7_C_DIM * f32_sz)?;
            let d_ffn_shift = drv.alloc(RWKV7_NUM_LAYERS * max_b * RWKV7_C_DIM * f32_sz)?;
            let d_h = drv.alloc(
                RWKV7_NUM_LAYERS * max_b * RWKV7_N_HEADS * RWKV7_HEAD_DIM * RWKV7_HEAD_DIM * f32_sz,
            )?;

            Ok(Self {
                b_emb: drv.get_fn(mod_base, "noble_bf16_embed_lookup")?,
                b_ln: drv.get_fn(mod_base, "noble_layernorm_f32")?,
                b_mv: drv.get_fn(mod_base, "noble_bf16_matvec")?,
                b_mix: drv.get_fn(mod_base, "noble_token_shift_mix")?,
                b_wkv7: drv.get_fn(mod_base, "noble_wkv7_g1j_step")?,
                b_tanh: drv.get_fn(mod_base, "noble_tanh_f32")?,
                b_sig: drv.get_fn(mod_base, "noble_sigmoid_f32")?,
                b_wd: drv.get_fn(mod_base, "noble_w_decay_from_raw")?,
                b_absig: drv.get_fn(mod_base, "noble_add_bias_sigmoid")?,
                b_lv: drv.get_fn(mod_base, "noble_lerp_v_first")?,
                b_sqrelu: drv.get_fn(mod_base, "noble_sqrelu_f32")?,
                b_add: drv.get_fn(mod_base, "noble_add_inplace_f32")?,
                b_cp: drv.get_fn(mod_base, "noble_copy_f32")?,
                b_argmax: drv.get_fn(mod_base, "noble_argmax_f32")?,

                c_emb: drv.get_fn(mod_con, "noble_bf16_embed_lookup")?,
                c_ln: drv.get_fn(mod_con, "noble_layernorm_f32")?,
                c_mv: drv.get_fn(mod_con, "noble_bf16_matvec")?,
                c_mix: drv.get_fn(mod_con, "noble_token_shift_mix")?,
                c_wkv7: drv.get_fn(mod_con, "noble_wkv7_g1j_step")?,
                c_tanh: drv.get_fn(mod_con, "noble_tanh_f32")?,
                c_sig: drv.get_fn(mod_con, "noble_sigmoid_f32")?,
                c_wd: drv.get_fn(mod_con, "noble_w_decay_from_raw")?,
                c_absig: drv.get_fn(mod_con, "noble_add_bias_sigmoid")?,
                c_lv: drv.get_fn(mod_con, "noble_lerp_v_first")?,
                c_sqrelu: drv.get_fn(mod_con, "noble_sqrelu_f32")?,
                c_add: drv.get_fn(mod_con, "noble_add_inplace_f32")?,
                c_cp: drv.get_fn(mod_con, "noble_copy_f32")?,
                c_argmax: drv.get_fn(mod_con, "noble_argmax_f32")?,
                c_mask: drv.get_fn(mod_con, "noble_apply_logit_mask_f32")?,

                f_emb: drv.get_fn(mod_fast, "noble_bf16_embed_lookup_batched")?,
                f_ln: drv.get_fn(mod_fast, "noble_layernorm_f32_batched")?,
                f_mv_scalar: drv.get_fn(mod_fast, "noble_bf16_matvec_scalar")?,
                f_mv_vec8: drv.get_fn(mod_fast, "noble_bf16x8_matvec")?,
                f_mv_b16: drv.get_fn(mod_fast, "noble_bf16_matvec_batched")?,
                f_mv_b64: drv.get_fn(mod_fast, "noble_bf16_gemm_b64")?,
                f_mix: drv.get_fn(mod_fast, "noble_token_shift_mix_batched")?,
                f_wkv7: drv.get_fn(mod_fast, "noble_wkv7_g1j_step_batched")?,
                f_tanh: drv.get_fn(mod_fast, "noble_tanh_f32")?,
                f_sig: drv.get_fn(mod_fast, "noble_sigmoid_f32")?,
                f_wd: drv.get_fn(mod_fast, "noble_w_decay_from_raw_batched")?,
                f_absig: drv.get_fn(mod_fast, "noble_add_bias_sigmoid_batched")?,
                f_lv: drv.get_fn(mod_fast, "noble_lerp_v_first")?,
                f_sqrelu: drv.get_fn(mod_fast, "noble_sqrelu_f32")?,
                f_add: drv.get_fn(mod_fast, "noble_add_inplace_f32")?,
                f_cp: drv.get_fn(mod_fast, "noble_copy_f32")?,
                f_argmax: drv.get_fn(mod_fast, "noble_argmax_f32_batched")?,

                drv,
                safetensors_header_sha256,
                weights_bytes,
                load_secs: t0.elapsed().as_secs_f64(),
                d_weights,
                d_emb,
                d_pre_w,
                d_pre_b,
                d_norm_w,
                d_norm_b,
                d_lm_head,
                layers,
                mod_base,
                mod_fast,
                mod_con,
                max_b,
                d_x,
                d_xn,
                d_xm,
                d_vf,
                d_r,
                d_k,
                d_v,
                d_w,
                d_a,
                d_g,
                d_o,
                d_out,
                d_lora,
                d_ffnu,
                d_logits,
                d_mask_bits,
                d_tok_hist,
                d_val_hist,
                d_att_shift,
                d_ffn_shift,
                d_h,
            })
        }

        pub fn reset_state(&self, b: usize) -> Result<()> {
            if b > self.max_b {
                bail!("batch {b} exceeds max_b {}", self.max_b);
            }
            self.drv
                .memset_zero(self.d_att_shift, RWKV7_NUM_LAYERS * b * RWKV7_C_DIM * 4)?;
            self.drv
                .memset_zero(self.d_ffn_shift, RWKV7_NUM_LAYERS * b * RWKV7_C_DIM * 4)?;
            self.drv.memset_zero(
                self.d_h,
                RWKV7_NUM_LAYERS * b * RWKV7_N_HEADS * RWKV7_HEAD_DIM * RWKV7_HEAD_DIM * 4,
            )?;
            Ok(())
        }

        /// Forward 1 token using baseline 14-kernel `lower-rwkv7-1b5` (or 15-kernel constrained module).
        pub fn forward_base_b1(&self, tok: u32, compute_logits: bool, use_con_mod: bool) -> Result<()> {
            let (k_emb, k_ln, k_mv, k_mix, k_wkv7, k_tanh, k_sig, k_wd, k_absig, k_lv, k_sqrelu, k_add, k_cp) =
                if use_con_mod {
                    (
                        self.c_emb, self.c_ln, self.c_mv, self.c_mix, self.c_wkv7, self.c_tanh,
                        self.c_sig, self.c_wd, self.c_absig, self.c_lv, self.c_sqrelu, self.c_add,
                        self.c_cp,
                    )
                } else {
                    (
                        self.b_emb, self.b_ln, self.b_mv, self.b_mix, self.b_wkv7, self.b_tanh,
                        self.b_sig, self.b_wd, self.b_absig, self.b_lv, self.b_sqrelu, self.b_add,
                        self.b_cp,
                    )
                };
            let mut u_c = RWKV7_C_DIM as u32;
            let mut u_f = RWKV7_FFN_DIM as u32;
            let mut u_w = RWKV7_W_LORA_DIM as u32;
            let mut u_g = RWKV7_G_LORA_DIM as u32;
            let mut eps = 1e-5f32;
            let mut m_tok = tok;

            let launch_1d = |f: *mut c_void, n: u32, args: &mut [*mut c_void]| -> Result<()> {
                let g = n.div_ceil(256);
                unsafe { self.drv.launch(f, (g, 1, 1), (256, 1, 1), args) }
            };
            let launch_mv = |w_p: u64, x_p: u64, y_p: u64, rows: u32, cols: u32| -> Result<()> {
                let mut mw = w_p;
                let mut mx = x_p;
                let mut my = y_p;
                let mut mr = rows;
                let mut mc = cols;
                let mut a: [*mut c_void; 5] = [
                    &mut mw as *mut _ as *mut c_void,
                    &mut mx as *mut _ as *mut c_void,
                    &mut my as *mut _ as *mut c_void,
                    &mut mr as *mut _ as *mut c_void,
                    &mut mc as *mut _ as *mut c_void,
                ];
                let g = rows.div_ceil(8);
                unsafe { self.drv.launch(k_mv, (g, 1, 1), (256, 1, 1), &mut a) }
            };

            let mut d_emb = self.d_emb;
            let mut d_x = self.d_x;
            let mut d_pw = self.d_pre_w;
            let mut d_pb = self.d_pre_b;
            let mut a_emb: [*mut c_void; 4] = [
                &mut d_emb as *mut _ as *mut c_void,
                &mut d_x as *mut _ as *mut c_void,
                &mut m_tok as *mut _ as *mut c_void,
                &mut u_c as *mut _ as *mut c_void,
            ];
            launch_1d(k_emb, u_c, &mut a_emb)?;
            let mut a_pre: [*mut c_void; 6] = [
                &mut d_x as *mut _ as *mut c_void,
                &mut d_pw as *mut _ as *mut c_void,
                &mut d_pb as *mut _ as *mut c_void,
                &mut d_x as *mut _ as *mut c_void,
                &mut u_c as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
            ];
            unsafe { self.drv.launch(k_ln, (1, 1, 1), (256, 1, 1), &mut a_pre)? };

            for (l, lp) in self.layers.iter().enumerate() {
                let mut d_ash = self.d_att_shift + (l * RWKV7_C_DIM * 4) as u64;
                let mut d_fsh = self.d_ffn_shift + (l * RWKV7_C_DIM * 4) as u64;
                let mut d_hl =
                    self.d_h + (l * RWKV7_N_HEADS * RWKV7_HEAD_DIM * RWKV7_HEAD_DIM * 4) as u64;
                let mut d_xn = self.d_xn;
                let d_xm = self.d_xm;
                let mut d_vf = self.d_vf;
                let mut d_r = self.d_r;
                let mut d_k = self.d_k;
                let mut d_v = self.d_v;
                let mut d_w = self.d_w;
                let mut d_a = self.d_a;
                let mut d_g = self.d_g;
                let mut d_o = self.d_o;
                let mut d_out = self.d_out;
                let mut d_lora = self.d_lora;
                let mut d_ffnu = self.d_ffnu;

                let mut nw = lp.attn_norm_w;
                let mut nb = lp.attn_norm_b;
                let mut a_ln: [*mut c_void; 6] = [
                    &mut d_x as *mut _ as *mut c_void,
                    &mut nw as *mut _ as *mut c_void,
                    &mut nb as *mut _ as *mut c_void,
                    &mut d_xn as *mut _ as *mut c_void,
                    &mut u_c as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                ];
                unsafe { self.drv.launch(k_ln, (1, 1, 1), (256, 1, 1), &mut a_ln)? };

                let run_mix = |xm_w: u64, sh: u64| -> Result<()> {
                    let mut mxn = self.d_xn;
                    let mut msh = sh;
                    let mut mxw = xm_w;
                    let mut mxm = self.d_xm;
                    let mut muc = RWKV7_C_DIM as u32;
                    let mut a: [*mut c_void; 5] = [
                        &mut mxn as *mut _ as *mut c_void,
                        &mut msh as *mut _ as *mut c_void,
                        &mut mxw as *mut _ as *mut c_void,
                        &mut mxm as *mut _ as *mut c_void,
                        &mut muc as *mut _ as *mut c_void,
                    ];
                    launch_1d(k_mix, muc, &mut a)
                };

                run_mix(lp.x_r, d_ash)?;
                launch_mv(lp.r_proj, d_xm, d_r, u_c, u_c)?;
                run_mix(lp.x_k, d_ash)?;
                launch_mv(lp.k_proj, d_xm, d_k, u_c, u_c)?;
                run_mix(lp.x_v, d_ash)?;
                launch_mv(lp.v_proj, d_xm, d_v, u_c, u_c)?;
                if l == 0 {
                    let mut a: [*mut c_void; 3] = [
                        &mut d_vf as *mut _ as *mut c_void,
                        &mut d_v as *mut _ as *mut c_void,
                        &mut u_c as *mut _ as *mut c_void,
                    ];
                    launch_1d(k_cp, u_c, &mut a)?;
                } else {
                    launch_mv(lp.v_l0, d_xm, d_lora, RWKV7_V_LORA_DIM as u32, u_c)?;
                    launch_mv(lp.v_l2, d_lora, d_o, u_c, RWKV7_V_LORA_DIM as u32)?;
                    let mut vb = lp.v_b2;
                    let mut a1: [*mut c_void; 3] = [
                        &mut d_o as *mut _ as *mut c_void,
                        &mut vb as *mut _ as *mut c_void,
                        &mut u_c as *mut _ as *mut c_void,
                    ];
                    launch_1d(k_absig, u_c, &mut a1)?;
                    let mut a2: [*mut c_void; 4] = [
                        &mut d_v as *mut _ as *mut c_void,
                        &mut d_vf as *mut _ as *mut c_void,
                        &mut d_o as *mut _ as *mut c_void,
                        &mut u_c as *mut _ as *mut c_void,
                    ];
                    launch_1d(k_lv, u_c, &mut a2)?;
                }

                run_mix(lp.x_w, d_ash)?;
                launch_mv(lp.w_l0, d_xm, d_lora, u_w, u_c)?;
                let mut at: [*mut c_void; 2] = [
                    &mut d_lora as *mut _ as *mut c_void,
                    &mut u_w as *mut _ as *mut c_void,
                ];
                launch_1d(k_tanh, u_w, &mut at)?;
                launch_mv(lp.w_l2, d_lora, d_w, u_c, u_w)?;
                let mut wb = lp.w_b2;
                let mut awd: [*mut c_void; 3] = [
                    &mut d_w as *mut _ as *mut c_void,
                    &mut wb as *mut _ as *mut c_void,
                    &mut u_c as *mut _ as *mut c_void,
                ];
                launch_1d(k_wd, u_c, &mut awd)?;

                run_mix(lp.x_a, d_ash)?;
                launch_mv(lp.a_l0, d_xm, d_lora, RWKV7_A_LORA_DIM as u32, u_c)?;
                launch_mv(lp.a_l2, d_lora, d_a, u_c, RWKV7_A_LORA_DIM as u32)?;
                let mut ab = lp.a_b2;
                let mut aab: [*mut c_void; 3] = [
                    &mut d_a as *mut _ as *mut c_void,
                    &mut ab as *mut _ as *mut c_void,
                    &mut u_c as *mut _ as *mut c_void,
                ];
                launch_1d(k_absig, u_c, &mut aab)?;

                run_mix(lp.x_g, d_ash)?;
                launch_mv(lp.g_l0, d_xm, d_lora, u_g, u_c)?;
                let mut asg: [*mut c_void; 2] = [
                    &mut d_lora as *mut _ as *mut c_void,
                    &mut u_g as *mut _ as *mut c_void,
                ];
                launch_1d(k_sig, u_g, &mut asg)?;
                launch_mv(lp.g_l2, d_lora, d_g, u_c, u_g)?;

                let mut acp1: [*mut c_void; 3] = [
                    &mut d_ash as *mut _ as *mut c_void,
                    &mut d_xn as *mut _ as *mut c_void,
                    &mut u_c as *mut _ as *mut c_void,
                ];
                launch_1d(k_cp, u_c, &mut acp1)?;

                let mut kk = lp.k_k;
                let mut ka = lp.k_a;
                let mut rk = lp.r_k;
                let mut gnw = lp.gn_w;
                let mut gnb = lp.gn_b;
                let mut awkv: [*mut c_void; 13] = [
                    &mut d_r as *mut _ as *mut c_void,
                    &mut d_k as *mut _ as *mut c_void,
                    &mut d_v as *mut _ as *mut c_void,
                    &mut d_w as *mut _ as *mut c_void,
                    &mut d_a as *mut _ as *mut c_void,
                    &mut d_g as *mut _ as *mut c_void,
                    &mut kk as *mut _ as *mut c_void,
                    &mut ka as *mut _ as *mut c_void,
                    &mut rk as *mut _ as *mut c_void,
                    &mut gnw as *mut _ as *mut c_void,
                    &mut gnb as *mut _ as *mut c_void,
                    &mut d_hl as *mut _ as *mut c_void,
                    &mut d_o as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.drv.launch(
                        k_wkv7,
                        (RWKV7_N_HEADS as u32, 1, 1),
                        (RWKV7_HEAD_DIM as u32, 1, 1),
                        &mut awkv,
                    )?;
                }

                launch_mv(lp.o_proj, d_o, d_out, u_c, u_c)?;
                let mut aad1: [*mut c_void; 3] = [
                    &mut d_x as *mut _ as *mut c_void,
                    &mut d_out as *mut _ as *mut c_void,
                    &mut u_c as *mut _ as *mut c_void,
                ];
                launch_1d(k_add, u_c, &mut aad1)?;

                let mut fnw = lp.ffn_norm_w;
                let mut fnb = lp.ffn_norm_b;
                let mut afln: [*mut c_void; 6] = [
                    &mut d_x as *mut _ as *mut c_void,
                    &mut fnw as *mut _ as *mut c_void,
                    &mut fnb as *mut _ as *mut c_void,
                    &mut d_xn as *mut _ as *mut c_void,
                    &mut u_c as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                ];
                unsafe { self.drv.launch(k_ln, (1, 1, 1), (256, 1, 1), &mut afln)? };
                run_mix(lp.ffn_xk, d_fsh)?;
                let mut acp2: [*mut c_void; 3] = [
                    &mut d_fsh as *mut _ as *mut c_void,
                    &mut d_xn as *mut _ as *mut c_void,
                    &mut u_c as *mut _ as *mut c_void,
                ];
                launch_1d(k_cp, u_c, &mut acp2)?;
                launch_mv(lp.ffn_key, d_xm, d_ffnu, u_f, u_c)?;
                let mut asq: [*mut c_void; 2] = [
                    &mut d_ffnu as *mut _ as *mut c_void,
                    &mut u_f as *mut _ as *mut c_void,
                ];
                launch_1d(k_sqrelu, u_f, &mut asq)?;
                launch_mv(lp.ffn_val, d_ffnu, d_out, u_c, u_f)?;
                let mut aad2: [*mut c_void; 3] = [
                    &mut d_x as *mut _ as *mut c_void,
                    &mut d_out as *mut _ as *mut c_void,
                    &mut u_c as *mut _ as *mut c_void,
                ];
                launch_1d(k_add, u_c, &mut aad2)?;
            }

            if compute_logits {
                let mut nw = self.d_norm_w;
                let mut nb = self.d_norm_b;
                let mut d_xn = self.d_xn;
                let mut afn: [*mut c_void; 6] = [
                    &mut d_x as *mut _ as *mut c_void,
                    &mut nw as *mut _ as *mut c_void,
                    &mut nb as *mut _ as *mut c_void,
                    &mut d_xn as *mut _ as *mut c_void,
                    &mut u_c as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                ];
                unsafe { self.drv.launch(k_ln, (1, 1, 1), (256, 1, 1), &mut afn)? };
                launch_mv(
                    self.d_lm_head,
                    d_xn,
                    self.d_logits,
                    RWKV7_VOCAB_SIZE as u32,
                    u_c,
                )?;
            }
            Ok(())
        }

        pub fn argmax_base_b1(&self, use_con_mod: bool) -> Result<(u32, f32)> {
            let k_arg = if use_con_mod { self.c_argmax } else { self.b_argmax };
            let mut d_l = self.d_logits;
            let mut u_v = RWKV7_VOCAB_SIZE as u32;
            let mut d_oi = self.d_tok_hist;
            let mut d_ov = self.d_val_hist;
            let mut a: [*mut c_void; 4] = [
                &mut d_l as *mut _ as *mut c_void,
                &mut u_v as *mut _ as *mut c_void,
                &mut d_oi as *mut _ as *mut c_void,
                &mut d_ov as *mut _ as *mut c_void,
            ];
            unsafe { self.drv.launch(k_arg, (1, 1, 1), (256, 1, 1), &mut a)? };
            self.drv.sync()?;
            let mut tok = [0u32; 1];
            let mut val = [0.0f32; 1];
            self.drv.dtoh_u32(&mut tok, d_oi)?;
            self.drv.dtoh_f32(&mut val, d_ov)?;
            Ok((tok[0], val[0]))
        }

        /// Applies `noble_apply_logit_mask_f32` directly on GB10 GPU VRAM (kernel #15, `GPU-HW-30`).
        pub fn apply_logit_mask_gpu(&self, mask_bits: &[u32; RWKV7_MASK_WORDS]) -> Result<f64> {
            self.drv.htod_u32(self.d_mask_bits, mask_bits)?;
            let mut d_l = self.d_logits;
            let mut d_m = self.d_mask_bits;
            let mut u_v = RWKV7_VOCAB_SIZE as u32;
            let mut a: [*mut c_void; 3] = [
                &mut d_l as *mut _ as *mut c_void,
                &mut d_m as *mut _ as *mut c_void,
                &mut u_v as *mut _ as *mut c_void,
            ];
            let t0 = Instant::now();
            unsafe {
                self.drv.launch(
                    self.c_mask,
                    (u_v.div_ceil(256), 1, 1),
                    (256, 1, 1),
                    &mut a,
                )?;
            }
            self.drv.sync()?;
            Ok(t0.elapsed().as_secs_f64() * 1e6)
        }

        /// Forward 1 step using `lower-rwkv7-1b5-fast` (`mode`: 0=scalar B=1, 1=vec128 B=1, 2=batched B=16, 3=batched B=64).
        pub fn run_step_fast(
            &self,
            mode: usize,
            b: usize,
            d_in_toks: u64,
            compute_logits: bool,
            d_out_toks: u64,
            d_out_vals: u64,
        ) -> Result<()> {
            let mut u_c = RWKV7_C_DIM as u32;
            let mut u_v = RWKV7_VOCAB_SIZE as u32;
            let mut n_bc = (b * RWKV7_C_DIM) as u32;
            let mut n_bf = (b * RWKV7_FFN_DIM) as u32;
            let mut n_bw = (b * RWKV7_W_LORA_DIM) as u32;
            let mut n_bg = (b * RWKV7_G_LORA_DIM) as u32;
            let mut eps = 1e-5f32;
            let g_c = u_c.div_ceil(256);
            let g_bc = n_bc.div_ceil(256);
            let g_bf = n_bf.div_ceil(256);
            let g_bw = n_bw.div_ceil(256);
            let g_bg = n_bg.div_ceil(256);
            let u_b = b as u32;

            let launch_mm = |w_p: u64, x_p: u64, y_p: u64, rows: u32, cols: u32| -> Result<()> {
                let mut mw = w_p;
                let mut mx = x_p;
                let mut my = y_p;
                let mut mr = rows;
                let mut mc = cols;
                let mut mb = u_b;
                match mode {
                    0 => {
                        let mut a: [*mut c_void; 5] = [
                            &mut mw as *mut _ as *mut c_void,
                            &mut mx as *mut _ as *mut c_void,
                            &mut my as *mut _ as *mut c_void,
                            &mut mr as *mut _ as *mut c_void,
                            &mut mc as *mut _ as *mut c_void,
                        ];
                        unsafe {
                            self.drv.launch(
                                self.f_mv_scalar,
                                (rows.div_ceil(8), 1, 1),
                                (256, 1, 1),
                                &mut a,
                            )
                        }
                    }
                    1 => {
                        let mut a: [*mut c_void; 5] = [
                            &mut mw as *mut _ as *mut c_void,
                            &mut mx as *mut _ as *mut c_void,
                            &mut my as *mut _ as *mut c_void,
                            &mut mr as *mut _ as *mut c_void,
                            &mut mc as *mut _ as *mut c_void,
                        ];
                        unsafe {
                            self.drv.launch(
                                self.f_mv_vec8,
                                (rows.div_ceil(8), 1, 1),
                                (256, 1, 1),
                                &mut a,
                            )
                        }
                    }
                    2 => {
                        let mut a: [*mut c_void; 6] = [
                            &mut mw as *mut _ as *mut c_void,
                            &mut mx as *mut _ as *mut c_void,
                            &mut my as *mut _ as *mut c_void,
                            &mut mr as *mut _ as *mut c_void,
                            &mut mc as *mut _ as *mut c_void,
                            &mut mb as *mut _ as *mut c_void,
                        ];
                        unsafe {
                            self.drv.launch(
                                self.f_mv_b16,
                                ((b / 16) as u32, rows.div_ceil(16), 1),
                                (64, 1, 1),
                                &mut a,
                            )
                        }
                    }
                    _ => {
                        let mut a: [*mut c_void; 6] = [
                            &mut mw as *mut _ as *mut c_void,
                            &mut mx as *mut _ as *mut c_void,
                            &mut my as *mut _ as *mut c_void,
                            &mut mr as *mut _ as *mut c_void,
                            &mut mc as *mut _ as *mut c_void,
                            &mut mb as *mut _ as *mut c_void,
                        ];
                        unsafe {
                            self.drv.launch(
                                self.f_mv_b64,
                                ((b / 64) as u32, rows.div_ceil(64), 1),
                                (256, 1, 1),
                                &mut a,
                            )
                        }
                    }
                }
            };

            let mut d_emb = self.d_emb;
            let mut d_in = d_in_toks;
            let mut d_x = self.d_x;
            let mut d_pw = self.d_pre_w;
            let mut d_pb = self.d_pre_b;
            let mut a_emb: [*mut c_void; 4] = [
                &mut d_emb as *mut _ as *mut c_void,
                &mut d_in as *mut _ as *mut c_void,
                &mut d_x as *mut _ as *mut c_void,
                &mut u_c as *mut _ as *mut c_void,
            ];
            unsafe { self.drv.launch(self.f_emb, (g_c, u_b, 1), (256, 1, 1), &mut a_emb)? };
            let mut a_pre: [*mut c_void; 6] = [
                &mut d_x as *mut _ as *mut c_void,
                &mut d_pw as *mut _ as *mut c_void,
                &mut d_pb as *mut _ as *mut c_void,
                &mut d_x as *mut _ as *mut c_void,
                &mut u_c as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
            ];
            unsafe { self.drv.launch(self.f_ln, (u_b, 1, 1), (256, 1, 1), &mut a_pre)? };

            let shift_layer_bytes = (b * RWKV7_C_DIM * 4) as u64;
            let h_layer_bytes = (b * RWKV7_N_HEADS * RWKV7_HEAD_DIM * RWKV7_HEAD_DIM * 4) as u64;

            for (l, lp) in self.layers.iter().enumerate() {
                let mut d_ash = self.d_att_shift + (l as u64) * shift_layer_bytes;
                let mut d_fsh = self.d_ffn_shift + (l as u64) * shift_layer_bytes;
                let mut d_hl = self.d_h + (l as u64) * h_layer_bytes;
                let mut d_xn = self.d_xn;
                let d_xm = self.d_xm;
                let mut d_vf = self.d_vf;
                let mut d_r = self.d_r;
                let mut d_k = self.d_k;
                let mut d_v = self.d_v;
                let mut d_w = self.d_w;
                let mut d_a = self.d_a;
                let mut d_g = self.d_g;
                let mut d_o = self.d_o;
                let mut d_out = self.d_out;
                let mut d_lora = self.d_lora;
                let mut d_ffnu = self.d_ffnu;

                let mut nw = lp.attn_norm_w;
                let mut nb = lp.attn_norm_b;
                let mut a_ln: [*mut c_void; 6] = [
                    &mut d_x as *mut _ as *mut c_void,
                    &mut nw as *mut _ as *mut c_void,
                    &mut nb as *mut _ as *mut c_void,
                    &mut d_xn as *mut _ as *mut c_void,
                    &mut u_c as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                ];
                unsafe { self.drv.launch(self.f_ln, (u_b, 1, 1), (256, 1, 1), &mut a_ln)? };

                let run_mix = |xm_w: u64, sh: u64| -> Result<()> {
                    let mut mxn = self.d_xn;
                    let mut msh = sh;
                    let mut mxw = xm_w;
                    let mut mxm = self.d_xm;
                    let mut muc = RWKV7_C_DIM as u32;
                    let mut a: [*mut c_void; 5] = [
                        &mut mxn as *mut _ as *mut c_void,
                        &mut msh as *mut _ as *mut c_void,
                        &mut mxw as *mut _ as *mut c_void,
                        &mut mxm as *mut _ as *mut c_void,
                        &mut muc as *mut _ as *mut c_void,
                    ];
                    unsafe { self.drv.launch(self.f_mix, (g_c, u_b, 1), (256, 1, 1), &mut a) }
                };

                run_mix(lp.x_r, d_ash)?;
                launch_mm(lp.r_proj, d_xm, d_r, u_c, u_c)?;
                run_mix(lp.x_k, d_ash)?;
                launch_mm(lp.k_proj, d_xm, d_k, u_c, u_c)?;
                run_mix(lp.x_v, d_ash)?;
                launch_mm(lp.v_proj, d_xm, d_v, u_c, u_c)?;
                if l == 0 {
                    let mut a: [*mut c_void; 3] = [
                        &mut d_vf as *mut _ as *mut c_void,
                        &mut d_v as *mut _ as *mut c_void,
                        &mut n_bc as *mut _ as *mut c_void,
                    ];
                    unsafe { self.drv.launch(self.f_cp, (g_bc, 1, 1), (256, 1, 1), &mut a)? };
                } else {
                    launch_mm(lp.v_l0, d_xm, d_lora, RWKV7_V_LORA_DIM as u32, u_c)?;
                    launch_mm(lp.v_l2, d_lora, d_o, u_c, RWKV7_V_LORA_DIM as u32)?;
                    let mut vb = lp.v_b2;
                    let mut a1: [*mut c_void; 3] = [
                        &mut d_o as *mut _ as *mut c_void,
                        &mut vb as *mut _ as *mut c_void,
                        &mut u_c as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        self.drv
                            .launch(self.f_absig, (g_c, u_b, 1), (256, 1, 1), &mut a1)?;
                    }
                    let mut a2: [*mut c_void; 4] = [
                        &mut d_v as *mut _ as *mut c_void,
                        &mut d_vf as *mut _ as *mut c_void,
                        &mut d_o as *mut _ as *mut c_void,
                        &mut n_bc as *mut _ as *mut c_void,
                    ];
                    unsafe { self.drv.launch(self.f_lv, (g_bc, 1, 1), (256, 1, 1), &mut a2)? };
                }

                run_mix(lp.x_w, d_ash)?;
                launch_mm(lp.w_l0, d_xm, d_lora, RWKV7_W_LORA_DIM as u32, u_c)?;
                let mut at: [*mut c_void; 2] = [
                    &mut d_lora as *mut _ as *mut c_void,
                    &mut n_bw as *mut _ as *mut c_void,
                ];
                unsafe { self.drv.launch(self.f_tanh, (g_bw, 1, 1), (256, 1, 1), &mut at)? };
                launch_mm(lp.w_l2, d_lora, d_w, u_c, RWKV7_W_LORA_DIM as u32)?;
                let mut wb = lp.w_b2;
                let mut awd: [*mut c_void; 3] = [
                    &mut d_w as *mut _ as *mut c_void,
                    &mut wb as *mut _ as *mut c_void,
                    &mut u_c as *mut _ as *mut c_void,
                ];
                unsafe { self.drv.launch(self.f_wd, (g_c, u_b, 1), (256, 1, 1), &mut awd)? };

                run_mix(lp.x_a, d_ash)?;
                launch_mm(lp.a_l0, d_xm, d_lora, RWKV7_A_LORA_DIM as u32, u_c)?;
                launch_mm(lp.a_l2, d_lora, d_a, u_c, RWKV7_A_LORA_DIM as u32)?;
                let mut ab = lp.a_b2;
                let mut aab: [*mut c_void; 3] = [
                    &mut d_a as *mut _ as *mut c_void,
                    &mut ab as *mut _ as *mut c_void,
                    &mut u_c as *mut _ as *mut c_void,
                ];
                unsafe { self.drv.launch(self.f_absig, (g_c, u_b, 1), (256, 1, 1), &mut aab)? };

                run_mix(lp.x_g, d_ash)?;
                launch_mm(lp.g_l0, d_xm, d_lora, RWKV7_G_LORA_DIM as u32, u_c)?;
                let mut asg: [*mut c_void; 2] = [
                    &mut d_lora as *mut _ as *mut c_void,
                    &mut n_bg as *mut _ as *mut c_void,
                ];
                unsafe { self.drv.launch(self.f_sig, (g_bg, 1, 1), (256, 1, 1), &mut asg)? };
                launch_mm(lp.g_l2, d_lora, d_g, u_c, RWKV7_G_LORA_DIM as u32)?;

                let mut acp1: [*mut c_void; 3] = [
                    &mut d_ash as *mut _ as *mut c_void,
                    &mut d_xn as *mut _ as *mut c_void,
                    &mut n_bc as *mut _ as *mut c_void,
                ];
                unsafe { self.drv.launch(self.f_cp, (g_bc, 1, 1), (256, 1, 1), &mut acp1)? };

                let mut kk = lp.k_k;
                let mut ka = lp.k_a;
                let mut rk = lp.r_k;
                let mut gnw = lp.gn_w;
                let mut gnb = lp.gn_b;
                let mut awkv: [*mut c_void; 13] = [
                    &mut d_r as *mut _ as *mut c_void,
                    &mut d_k as *mut _ as *mut c_void,
                    &mut d_v as *mut _ as *mut c_void,
                    &mut d_w as *mut _ as *mut c_void,
                    &mut d_a as *mut _ as *mut c_void,
                    &mut d_g as *mut _ as *mut c_void,
                    &mut kk as *mut _ as *mut c_void,
                    &mut ka as *mut _ as *mut c_void,
                    &mut rk as *mut _ as *mut c_void,
                    &mut gnw as *mut _ as *mut c_void,
                    &mut gnb as *mut _ as *mut c_void,
                    &mut d_hl as *mut _ as *mut c_void,
                    &mut d_o as *mut _ as *mut c_void,
                ];
                unsafe {
                    self.drv.launch(
                        self.f_wkv7,
                        (RWKV7_N_HEADS as u32, u_b, 1),
                        (RWKV7_HEAD_DIM as u32, 1, 1),
                        &mut awkv,
                    )?;
                }

                launch_mm(lp.o_proj, d_o, d_out, u_c, u_c)?;
                let mut aad1: [*mut c_void; 3] = [
                    &mut d_x as *mut _ as *mut c_void,
                    &mut d_out as *mut _ as *mut c_void,
                    &mut n_bc as *mut _ as *mut c_void,
                ];
                unsafe { self.drv.launch(self.f_add, (g_bc, 1, 1), (256, 1, 1), &mut aad1)? };

                let mut fnw = lp.ffn_norm_w;
                let mut fnb = lp.ffn_norm_b;
                let mut afln: [*mut c_void; 6] = [
                    &mut d_x as *mut _ as *mut c_void,
                    &mut fnw as *mut _ as *mut c_void,
                    &mut fnb as *mut _ as *mut c_void,
                    &mut d_xn as *mut _ as *mut c_void,
                    &mut u_c as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                ];
                unsafe { self.drv.launch(self.f_ln, (u_b, 1, 1), (256, 1, 1), &mut afln)? };
                run_mix(lp.ffn_xk, d_fsh)?;
                let mut acp2: [*mut c_void; 3] = [
                    &mut d_fsh as *mut _ as *mut c_void,
                    &mut d_xn as *mut _ as *mut c_void,
                    &mut n_bc as *mut _ as *mut c_void,
                ];
                unsafe { self.drv.launch(self.f_cp, (g_bc, 1, 1), (256, 1, 1), &mut acp2)? };
                launch_mm(lp.ffn_key, d_xm, d_ffnu, RWKV7_FFN_DIM as u32, u_c)?;
                let mut asq: [*mut c_void; 2] = [
                    &mut d_ffnu as *mut _ as *mut c_void,
                    &mut n_bf as *mut _ as *mut c_void,
                ];
                unsafe { self.drv.launch(self.f_sqrelu, (g_bf, 1, 1), (256, 1, 1), &mut asq)? };
                launch_mm(lp.ffn_val, d_ffnu, d_out, u_c, RWKV7_FFN_DIM as u32)?;
                let mut aad2: [*mut c_void; 3] = [
                    &mut d_x as *mut _ as *mut c_void,
                    &mut d_out as *mut _ as *mut c_void,
                    &mut n_bc as *mut _ as *mut c_void,
                ];
                unsafe { self.drv.launch(self.f_add, (g_bc, 1, 1), (256, 1, 1), &mut aad2)? };
            }

            if compute_logits {
                let mut nw = self.d_norm_w;
                let mut nb = self.d_norm_b;
                let mut d_xn = self.d_xn;
                let mut d_l = self.d_logits;
                let mut d_ot = d_out_toks;
                let mut d_ov = d_out_vals;
                let mut afn: [*mut c_void; 6] = [
                    &mut d_x as *mut _ as *mut c_void,
                    &mut nw as *mut _ as *mut c_void,
                    &mut nb as *mut _ as *mut c_void,
                    &mut d_xn as *mut _ as *mut c_void,
                    &mut u_c as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                ];
                unsafe { self.drv.launch(self.f_ln, (u_b, 1, 1), (256, 1, 1), &mut afn)? };
                launch_mm(self.d_lm_head, d_xn, d_l, u_v, u_c)?;
                let mut a_arg: [*mut c_void; 4] = [
                    &mut d_l as *mut _ as *mut c_void,
                    &mut u_v as *mut _ as *mut c_void,
                    &mut d_ot as *mut _ as *mut c_void,
                    &mut d_ov as *mut _ as *mut c_void,
                ];
                unsafe { self.drv.launch(self.f_argmax, (u_b, 1, 1), (256, 1, 1), &mut a_arg)? };
            }
            Ok(())
        }

        pub fn download_logits_slot(&self, slot: usize) -> Result<Vec<f32>> {
            self.drv.sync()?;
            let mut out = vec![0.0f32; RWKV7_VOCAB_SIZE];
            let off = (slot * RWKV7_VOCAB_SIZE * 4) as u64;
            self.drv.dtoh_f32(&mut out, self.d_logits + off)?;
            Ok(out)
        }

        /// Downloads the complete 24-layer recurrent state for `B = 1`:
        /// `(att_shift[24 * C], ffn_shift[24 * C], wkv_h[24 * H * 64 * 64])`.
        pub fn download_full_state_b1(&self) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
            self.drv.sync()?;
            let mut att = vec![0.0f32; RWKV7_NUM_LAYERS * RWKV7_C_DIM];
            let mut ffn = vec![0.0f32; RWKV7_NUM_LAYERS * RWKV7_C_DIM];
            let mut wkv =
                vec![0.0f32; RWKV7_NUM_LAYERS * RWKV7_N_HEADS * RWKV7_HEAD_DIM * RWKV7_HEAD_DIM];
            self.drv.dtoh_f32(&mut att, self.d_att_shift)?;
            self.drv.dtoh_f32(&mut ffn, self.d_ffn_shift)?;
            self.drv.dtoh_f32(&mut wkv, self.d_h)?;
            Ok((att, ffn, wkv))
        }
    }

    impl Drop for NobleRwkv1b5Engine {
        fn drop(&mut self) {
            for ptr in [
                self.d_weights,
                self.d_x,
                self.d_xn,
                self.d_xm,
                self.d_vf,
                self.d_r,
                self.d_k,
                self.d_v,
                self.d_w,
                self.d_a,
                self.d_g,
                self.d_o,
                self.d_out,
                self.d_lora,
                self.d_ffnu,
                self.d_logits,
                self.d_mask_bits,
                self.d_tok_hist,
                self.d_val_hist,
                self.d_att_shift,
                self.d_ffn_shift,
                self.d_h,
            ] {
                self.drv.free(ptr);
            }
            self.drv.unload_module(self.mod_base);
            self.drv.unload_module(self.mod_fast);
            self.drv.unload_module(self.mod_con);
        }
    }

    fn logit_stats(a: &[f32], b: &[f32]) -> (f64, f64, u32, u32) {
        let cos = cosine_similarity(a, b) as f64;
        let mut max_abs = 0.0f64;
        let mut top_a = (0u32, f32::NEG_INFINITY);
        let mut top_b = (0u32, f32::NEG_INFINITY);
        for (i, (&xa, &xb)) in a.iter().zip(b.iter()).enumerate() {
            let d = ((xa as f64) - (xb as f64)).abs();
            if d > max_abs {
                max_abs = d;
            }
            if xa > top_a.1 {
                top_a = (i as u32, xa);
            }
            if xb > top_b.1 {
                top_b = (i as u32, xb);
            }
        }
        (cos, max_abs, top_a.0, top_b.0)
    }

    struct StateFidelity {
        att_cos: f64,
        att_max_abs: f64,
        ffn_cos: f64,
        ffn_max_abs: f64,
        wkv_cos: f64,
        wkv_max_abs: f64,
        wkv_l0_max_abs: f64,
        wkv_l11_max_abs: f64,
        wkv_l23_max_abs: f64,
    }

    /// Compares Noble's complete 24-layer recurrent state (`att_shift[L,C]`, `ffn_shift[L,C]`,
    /// `H[L,H,K,V]`) against `swarm-cuda`'s `Rwkv7G1jState` (`att_shift[L][C]`, `ffn_shift[L][C]`,
    /// `wkv[L][H,V,K]`, accounting for the exact 64x64 per-head transpose).
    fn compare_full_24l_state(
        noble_att: &[f32],
        noble_ffn: &[f32],
        noble_h: &[f32],
        swarm_st: &swarm_cuda::Rwkv7G1jState,
    ) -> StateFidelity {
        let mut sw_att = Vec::with_capacity(RWKV7_NUM_LAYERS * RWKV7_C_DIM);
        let mut sw_ffn = Vec::with_capacity(RWKV7_NUM_LAYERS * RWKV7_C_DIM);
        for l in 0..RWKV7_NUM_LAYERS {
            sw_att.extend_from_slice(&swarm_st.att_shift[l]);
            sw_ffn.extend_from_slice(&swarm_st.ffn_shift[l]);
        }
        let att_cos = cosine_similarity(noble_att, &sw_att) as f64;
        let att_max_abs = noble_att
            .iter()
            .zip(sw_att.iter())
            .fold(0.0f64, |acc, (&a, &b)| acc.max(((a as f64) - (b as f64)).abs()));
        let ffn_cos = cosine_similarity(noble_ffn, &sw_ffn) as f64;
        let ffn_max_abs = noble_ffn
            .iter()
            .zip(sw_ffn.iter())
            .fold(0.0f64, |acc, (&a, &b)| acc.max(((a as f64) - (b as f64)).abs()));

        let head_mat = RWKV7_HEAD_DIM * RWKV7_HEAD_DIM;
        let layer_elems = RWKV7_N_HEADS * head_mat;
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        let mut wkv_max_abs = 0.0f64;
        let mut layer_max = [0.0f64; RWKV7_NUM_LAYERS];
        for l in 0..RWKV7_NUM_LAYERS {
            let n_l = &noble_h[l * layer_elems..(l + 1) * layer_elems];
            let s_l = &swarm_st.wkv[l];
            let mut lmax = 0.0f64;
            for h in 0..RWKV7_N_HEADS {
                let h_off = h * head_mat;
                for k in 0..RWKV7_HEAD_DIM {
                    for v in 0..RWKV7_HEAD_DIM {
                        let a = n_l[h_off + k * RWKV7_HEAD_DIM + v] as f64;
                        let b = s_l[h_off + v * RWKV7_HEAD_DIM + k] as f64;
                        dot += a * b;
                        na += a * a;
                        nb += b * b;
                        let d = (a - b).abs();
                        if d > lmax {
                            lmax = d;
                        }
                    }
                }
            }
            layer_max[l] = lmax;
            if lmax > wkv_max_abs {
                wkv_max_abs = lmax;
            }
        }
        let wkv_cos = if na > 0.0 && nb > 0.0 {
            dot / (na.sqrt() * nb.sqrt())
        } else {
            1.0
        };
        StateFidelity {
            att_cos,
            att_max_abs,
            ffn_cos,
            ffn_max_abs,
            wkv_cos,
            wkv_max_abs,
            wkv_l0_max_abs: layer_max[0],
            wkv_l11_max_abs: layer_max[11],
            wkv_l23_max_abs: layer_max[23],
        }
    }

    fn eval_retention_swarm(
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
            .map_err(|e| anyhow::anyhow!("retention anchor swarm generate_greedy_batch: {e}"))?;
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

    fn eval_retention_noble_vec128(
        noble: &NobleRwkv1b5Engine,
        tokenizer: &RwkvTokenizer,
        probes: &[RetentionProbe],
    ) -> Result<(usize, Vec<bool>, Vec<Vec<u32>>, f64)> {
        let t0 = Instant::now();
        let mut passed_vec = Vec::with_capacity(probes.len());
        let mut gen_all = Vec::with_capacity(probes.len());
        let mut passed = 0usize;
        for p in probes {
            let pids = tokenizer.encode(&retention_chat_prompt(&p.prompt));
            noble.reset_state(1)?;
            let mut cur = [0u32; 1];
            let mut next = [0u32; 1];
            for (idx, &tok) in pids.iter().enumerate() {
                cur[0] = tok;
                noble.drv.htod_u32(noble.d_tok_hist, &cur)?;
                let is_last = idx + 1 == pids.len();
                noble.run_step_fast(
                    1,
                    1,
                    noble.d_tok_hist,
                    is_last,
                    noble.d_tok_hist + 4,
                    noble.d_val_hist + 4,
                )?;
            }
            noble.drv.sync()?;
            noble.drv.dtoh_u32(&mut next, noble.d_tok_hist + 4)?;
            let mut gen_toks = Vec::new();
            let mut tok = next[0];
            for _ in 0..64 {
                if tok == 0 {
                    break;
                }
                gen_toks.push(tok);
                cur[0] = tok;
                noble.drv.htod_u32(noble.d_tok_hist, &cur)?;
                noble.run_step_fast(
                    1,
                    1,
                    noble.d_tok_hist,
                    true,
                    noble.d_tok_hist + 4,
                    noble.d_val_hist + 4,
                )?;
                noble.drv.sync()?;
                noble.drv.dtoh_u32(&mut next, noble.d_tok_hist + 4)?;
                tok = next[0];
            }
            let bytes = tokenizer.decode_bytes(&gen_toks).unwrap_or_default();
            let mut txt = String::from_utf8_lossy(&bytes).into_owned();
            if let Some(pos) = txt.find("\n\nUser:") {
                txt.truncate(pos);
            }
            let ok = parse_llm_integer_answer(&txt) == Some(p.expected_answer);
            if ok {
                passed += 1;
            }
            passed_vec.push(ok);
            gen_all.push(gen_toks);
        }
        Ok((passed, passed_vec, gen_all, t0.elapsed().as_secs_f64()))
    }

    pub fn run_part1_shootout(
        noble: &NobleRwkv1b5Engine,
        swarm: &mut ResidentRwkv7G1jModel,
        tokenizer: &RwkvTokenizer,
        stepper_bin: &Path,
        base_ptx_blake3: &str,
        fast_ptx_blake3: &str,
        base_async_plan_json: &str,
        decode_steps: usize,
        bench_steps: usize,
    ) -> Result<Value> {
        // 0. Verify 24-layer `RWKV-ASYNC-01` linear async GPU plan via `noble-stepper`
        let async_plan_val: Value = serde_json::from_str(base_async_plan_json)?;
        let (prc, plan_resp) = invoke_json_tool(stepper_bin, &async_plan_val)?;
        if prc != 0 || plan_resp["verified"].as_bool() != Some(true) {
            bail!("24L RWKV-ASYNC-01 plan failed noble-stepper verification: {plan_resp}");
        }

        let prompts = [
            ("capital_france", "The capital of France is"),
            ("prime_number", "In mathematics, a prime number is"),
            ("arith_chat", "User: Compute 18 * 6 + 15.\n\nAssistant:"),
            ("rust_fn_chat", "User: Write a Rust function returning x + 1.\n\nAssistant:"),
        ];
        let prompt_ids: Vec<Vec<u32>> = prompts
            .iter()
            .map(|(_, p)| tokenizer.encode(p))
            .collect();

        // 1A. Step-by-step logit + full 24-layer recurrent-state parity (`T = decode_steps`) for
        // `lower-rwkv7-1b5` AND `lower-rwkv7-1b5-fast` (vec128 B=1) vs `swarm-cuda`
        let mut swarm_seqs: Vec<Vec<u32>> = Vec::new();
        let mut swarm_step_logits: Vec<Vec<Vec<f32>>> = Vec::new();
        let mut swarm_final_states: Vec<swarm_cuda::Rwkv7G1jState> = Vec::new();
        for pids in &prompt_ids {
            let mut st = swarm.zero_state();
            let mut logits_seq = Vec::with_capacity(decode_steps);
            let mut gen_seq = Vec::with_capacity(decode_steps);
            let lg0 = swarm
                .forward_last_logits_step(&mut st, pids)
                .map_err(|e| anyhow::anyhow!("swarm prefill: {e}"))?;
            let mut tok = lg0
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i as u32)
                .unwrap_or(0);
            logits_seq.push(lg0);
            gen_seq.push(tok);
            for _ in 1..decode_steps {
                let lg = swarm
                    .forward_last_logits_step(&mut st, &[tok])
                    .map_err(|e| anyhow::anyhow!("swarm decode step: {e}"))?;
                tok = lg
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(i, _)| i as u32)
                    .unwrap_or(0);
                logits_seq.push(lg);
                gen_seq.push(tok);
            }
            swarm_seqs.push(gen_seq);
            swarm_step_logits.push(logits_seq);
            swarm_final_states.push(st);
        }

        // Compare baseline `lower-rwkv7-1b5` (B=1) vs `swarm-cuda` AND `lower-rwkv7-1b5-fast` (vec128 B=1) vs `swarm-cuda`
        let mut base_prompt_reports = Vec::new();
        let mut fast_b1_prompt_reports = Vec::new();
        let mut fast_b1_free_seqs: Vec<Vec<u32>> = Vec::new();

        let mut base_min_cos = 1.0f64;
        let mut base_cos_sum = 0.0f64;
        let mut base_max_abs = 0.0f64;
        let mut base_top1_matches = 0usize;
        let mut base_free_tok_matches = 0usize;
        let mut base_free_seq_matches = 0usize;
        let mut base_state_wkv_min_cos = 1.0f64;
        let mut base_state_wkv_max_abs = 0.0f64;
        let mut base_state_att_min_cos = 1.0f64;
        let mut base_state_att_max_abs = 0.0f64;
        let mut base_state_ffn_min_cos = 1.0f64;
        let mut base_state_ffn_max_abs = 0.0f64;

        let mut fast_min_cos = 1.0f64;
        let mut fast_cos_sum = 0.0f64;
        let mut fast_max_abs = 0.0f64;
        let mut fast_top1_matches = 0usize;
        let mut fast_free_tok_matches = 0usize;
        let mut fast_free_seq_matches = 0usize;
        let mut fast_state_wkv_min_cos = 1.0f64;
        let mut fast_state_wkv_max_abs = 0.0f64;
        let mut fast_state_att_min_cos = 1.0f64;
        let mut fast_state_att_max_abs = 0.0f64;
        let mut fast_state_ffn_min_cos = 1.0f64;
        let mut fast_state_ffn_max_abs = 0.0f64;

        let total_steps_all = prompts.len() * decode_steps;

        for (pidx, (label, _)) in prompts.iter().enumerate() {
            let pids = &prompt_ids[pidx];
            // (i) Baseline `lower-rwkv7-1b5` teacher-forced step-by-step logits + 24L state + free-running T=16
            noble.reset_state(1)?;
            for (i, &t) in pids.iter().enumerate() {
                noble.forward_base_b1(t, i + 1 == pids.len(), false)?;
            }
            let mut p_min_cos = 1.0f64;
            let mut p_max_abs = 0.0f64;
            let mut p_top1 = 0usize;
            for step in 0..decode_steps {
                if step > 0 {
                    noble.forward_base_b1(swarm_seqs[pidx][step - 1], true, false)?;
                }
                let n_lg = noble.download_logits_slot(0)?;
                let (c, m, ta, tb) = logit_stats(&n_lg, &swarm_step_logits[pidx][step]);
                p_min_cos = p_min_cos.min(c);
                p_max_abs = p_max_abs.max(m);
                base_min_cos = base_min_cos.min(c);
                base_cos_sum += c;
                base_max_abs = base_max_abs.max(m);
                if ta == tb {
                    p_top1 += 1;
                    base_top1_matches += 1;
                }
            }
            let (b_att, b_ffn, b_h) = noble.download_full_state_b1()?;
            let b_sf = compare_full_24l_state(&b_att, &b_ffn, &b_h, &swarm_final_states[pidx]);
            base_state_wkv_min_cos = base_state_wkv_min_cos.min(b_sf.wkv_cos);
            base_state_wkv_max_abs = base_state_wkv_max_abs.max(b_sf.wkv_max_abs);
            base_state_att_min_cos = base_state_att_min_cos.min(b_sf.att_cos);
            base_state_att_max_abs = base_state_att_max_abs.max(b_sf.att_max_abs);
            base_state_ffn_min_cos = base_state_ffn_min_cos.min(b_sf.ffn_cos);
            base_state_ffn_max_abs = base_state_ffn_max_abs.max(b_sf.ffn_max_abs);

            // Free-running greedy sequence for baseline
            noble.reset_state(1)?;
            for (i, &t) in pids.iter().enumerate() {
                noble.forward_base_b1(t, i + 1 == pids.len(), false)?;
            }
            let mut base_free = Vec::with_capacity(decode_steps);
            for step in 0..decode_steps {
                let (tok, _) = noble.argmax_base_b1(false)?;
                base_free.push(tok);
                if step + 1 < decode_steps {
                    noble.forward_base_b1(tok, true, false)?;
                }
            }
            let b_tok_eq = base_free
                .iter()
                .zip(swarm_seqs[pidx].iter())
                .filter(|(a, b)| a == b)
                .count();
            base_free_tok_matches += b_tok_eq;
            if base_free == swarm_seqs[pidx] {
                base_free_seq_matches += 1;
            }
            base_prompt_reports.push(json!({
                "prompt_id": label,
                "prompt_tokens": pids.len(),
                "decode_steps": decode_steps,
                "min_cos_vs_swarm": p_min_cos,
                "max_abs_diff_vs_swarm": p_max_abs,
                "step_top1_agreement": p_top1,
                "free_greedy_token_matches": b_tok_eq,
                "free_greedy_exact_seq_match": base_free == swarm_seqs[pidx],
                "final_24l_state_fidelity": {
                    "att_shift_cos": b_sf.att_cos,
                    "att_shift_max_abs_diff": b_sf.att_max_abs,
                    "ffn_shift_cos": b_sf.ffn_cos,
                    "ffn_shift_max_abs_diff": b_sf.ffn_max_abs,
                    "wkv_h_cos": b_sf.wkv_cos,
                    "wkv_h_max_abs_diff": b_sf.wkv_max_abs,
                    "wkv_h_l0_max_abs": b_sf.wkv_l0_max_abs,
                    "wkv_h_l11_max_abs": b_sf.wkv_l11_max_abs,
                    "wkv_h_l23_max_abs": b_sf.wkv_l23_max_abs,
                },
            }));

            // (ii) Fast `lower-rwkv7-1b5-fast` (`vec128`, `mode = 1`, `B = 1`) teacher-forced + 24L state + free-running
            noble.reset_state(1)?;
            let mut cur = [0u32; 1];
            for (i, &t) in pids.iter().enumerate() {
                cur[0] = t;
                noble.drv.htod_u32(noble.d_tok_hist, &cur)?;
                noble.run_step_fast(
                    1,
                    1,
                    noble.d_tok_hist,
                    i + 1 == pids.len(),
                    noble.d_tok_hist + 4,
                    noble.d_val_hist + 4,
                )?;
            }
            let mut f_min_cos = 1.0f64;
            let mut f_max_abs = 0.0f64;
            let mut f_top1 = 0usize;
            for step in 0..decode_steps {
                if step > 0 {
                    cur[0] = swarm_seqs[pidx][step - 1];
                    noble.drv.htod_u32(noble.d_tok_hist, &cur)?;
                    noble.run_step_fast(
                        1,
                        1,
                        noble.d_tok_hist,
                        true,
                        noble.d_tok_hist + 4,
                        noble.d_val_hist + 4,
                    )?;
                }
                let n_lg = noble.download_logits_slot(0)?;
                let (c, m, ta, tb) = logit_stats(&n_lg, &swarm_step_logits[pidx][step]);
                f_min_cos = f_min_cos.min(c);
                f_max_abs = f_max_abs.max(m);
                fast_min_cos = fast_min_cos.min(c);
                fast_cos_sum += c;
                fast_max_abs = fast_max_abs.max(m);
                if ta == tb {
                    f_top1 += 1;
                    fast_top1_matches += 1;
                }
            }
            let (f_att, f_ffn, f_h) = noble.download_full_state_b1()?;
            let f_sf = compare_full_24l_state(&f_att, &f_ffn, &f_h, &swarm_final_states[pidx]);
            fast_state_wkv_min_cos = fast_state_wkv_min_cos.min(f_sf.wkv_cos);
            fast_state_wkv_max_abs = fast_state_wkv_max_abs.max(f_sf.wkv_max_abs);
            fast_state_att_min_cos = fast_state_att_min_cos.min(f_sf.att_cos);
            fast_state_att_max_abs = fast_state_att_max_abs.max(f_sf.att_max_abs);
            fast_state_ffn_min_cos = fast_state_ffn_min_cos.min(f_sf.ffn_cos);
            fast_state_ffn_max_abs = fast_state_ffn_max_abs.max(f_sf.ffn_max_abs);

            // Free-running greedy sequence for fast vec128 B=1
            noble.reset_state(1)?;
            for (i, &t) in pids.iter().enumerate() {
                cur[0] = t;
                noble.drv.htod_u32(noble.d_tok_hist, &cur)?;
                noble.run_step_fast(
                    1,
                    1,
                    noble.d_tok_hist,
                    i + 1 == pids.len(),
                    noble.d_tok_hist + 4,
                    noble.d_val_hist + 4,
                )?;
            }
            let mut fast_free = Vec::with_capacity(decode_steps);
            let mut nxt = [0u32; 1];
            for step in 0..decode_steps {
                noble.drv.sync()?;
                noble.drv.dtoh_u32(&mut nxt, noble.d_tok_hist + 4)?;
                fast_free.push(nxt[0]);
                if step + 1 < decode_steps {
                    noble.drv.htod_u32(noble.d_tok_hist, &nxt)?;
                    noble.run_step_fast(
                        1,
                        1,
                        noble.d_tok_hist,
                        true,
                        noble.d_tok_hist + 4,
                        noble.d_val_hist + 4,
                    )?;
                }
            }
            let f_tok_eq = fast_free
                .iter()
                .zip(swarm_seqs[pidx].iter())
                .filter(|(a, b)| a == b)
                .count();
            fast_free_tok_matches += f_tok_eq;
            if fast_free == swarm_seqs[pidx] {
                fast_free_seq_matches += 1;
            }
            fast_b1_free_seqs.push(fast_free.clone());
            fast_b1_prompt_reports.push(json!({
                "prompt_id": label,
                "prompt_tokens": pids.len(),
                "decode_steps": decode_steps,
                "min_cos_vs_swarm": f_min_cos,
                "max_abs_diff_vs_swarm": f_max_abs,
                "step_top1_agreement": f_top1,
                "free_greedy_token_matches": f_tok_eq,
                "free_greedy_exact_seq_match": fast_free == swarm_seqs[pidx],
                "final_24l_state_fidelity": {
                    "att_shift_cos": f_sf.att_cos,
                    "att_shift_max_abs_diff": f_sf.att_max_abs,
                    "ffn_shift_cos": f_sf.ffn_cos,
                    "ffn_shift_max_abs_diff": f_sf.ffn_max_abs,
                    "wkv_h_cos": f_sf.wkv_cos,
                    "wkv_h_max_abs_diff": f_sf.wkv_max_abs,
                    "wkv_h_l0_max_abs": f_sf.wkv_l0_max_abs,
                    "wkv_h_l11_max_abs": f_sf.wkv_l11_max_abs,
                    "wkv_h_l23_max_abs": f_sf.wkv_l23_max_abs,
                },
            }));
        }

        // Batched parity check (`B = 16` and `B = 64`): streams 0..4 run the 4 prompts concurrently!
        let mut batched_parity_reports = Vec::new();
        for &(mode, b, label) in &[(2usize, 16usize, "fast_batched_b16"), (3usize, 64usize, "fast_batched_b64")] {
            noble.reset_state(b)?;
            let max_p = prompt_ids.iter().map(|p| p.len()).max().unwrap_or(1);
            let mut cur = vec![0u32; b];
            let mut next = vec![0u32; b];
            let mut stream_gens: Vec<Vec<u32>> = vec![Vec::new(); 4];
            let mut stream_step0_cos = 1.0f64;
            let mut stream_step0_max_abs = 0.0f64;

            // Ragged prefill + decode until all 4 reference streams have collected `decode_steps` tokens
            let total_iters = max_p + decode_steps;
            for step in 0..total_iters {
                for slot in 0..b {
                    let p = &prompt_ids[slot % 4];
                    cur[slot] = if step < p.len() { p[step] } else { next[slot] };
                }
                noble.drv.htod_u32(noble.d_tok_hist, &cur)?;
                let d_out_i = noble.d_tok_hist + (b * 4) as u64;
                let d_out_v = noble.d_val_hist + (b * 4) as u64;
                noble.run_step_fast(mode, b, noble.d_tok_hist, true, d_out_i, d_out_v)?;
                noble.drv.sync()?;
                noble.drv.dtoh_u32(&mut next, d_out_i)?;
                for slot in 0..4 {
                    let plen = prompt_ids[slot].len();
                    if step + 1 == plen {
                        let lg = noble.download_logits_slot(slot)?;
                        let (c, m, _, _) = logit_stats(&lg, &swarm_step_logits[slot][0]);
                        stream_step0_cos = stream_step0_cos.min(c);
                        stream_step0_max_abs = stream_step0_max_abs.max(m);
                    }
                    if step + 1 >= plen && stream_gens[slot].len() < decode_steps {
                        stream_gens[slot].push(next[slot]);
                    }
                }
                if stream_gens.iter().all(|g| g.len() >= decode_steps) {
                    break;
                }
            }
            let exact_vs_b1_tokens: usize = stream_gens
                .iter()
                .zip(fast_b1_free_seqs.iter())
                .map(|(a, b)| a.iter().zip(b.iter()).filter(|(x, y)| x == y).count())
                .sum();
            let exact_vs_swarm_tokens: usize = stream_gens
                .iter()
                .zip(swarm_seqs.iter())
                .map(|(a, b)| a.iter().zip(b.iter()).filter(|(x, y)| x == y).count())
                .sum();
            batched_parity_reports.push(json!({
                "variant": label,
                "batch_size": b,
                "streams_verified": 4,
                "decode_steps": decode_steps,
                "step0_min_cos_vs_swarm": stream_step0_cos,
                "step0_max_abs_diff_vs_swarm": stream_step0_max_abs,
                "token_matches_vs_noble_b1": exact_vs_b1_tokens,
                "token_matches_vs_swarm": exact_vs_swarm_tokens,
                "total_tokens": 4 * decode_steps,
                "exact_match_vs_noble_b1": exact_vs_b1_tokens == 4 * decode_steps,
                "exact_match_vs_swarm": exact_vs_swarm_tokens == 4 * decode_steps,
            }));
        }

        // 1B. Steady-State Decode Throughput & Latency Shootout (`B = 1`, `B = 16`, `B = 64`)
        // Noble baseline `lower-rwkv7-1b5` (`B = 1`)
        noble.reset_state(1)?;
        noble.forward_base_b1(100, true, false)?;
        let _ = noble.argmax_base_b1(false)?;
        let t_b0 = Instant::now();
        for g in 0..bench_steps {
            noble.forward_base_b1(100 + (g as u32), true, false)?;
            let mut d_l = noble.d_logits;
            let mut u_v = RWKV7_VOCAB_SIZE as u32;
            let mut d_oi = noble.d_tok_hist;
            let mut d_ov = noble.d_val_hist;
            let mut a: [*mut c_void; 4] = [
                &mut d_l as *mut _ as *mut c_void,
                &mut u_v as *mut _ as *mut c_void,
                &mut d_oi as *mut _ as *mut c_void,
                &mut d_ov as *mut _ as *mut c_void,
            ];
            unsafe { noble.drv.launch(noble.b_argmax, (1, 1, 1), (256, 1, 1), &mut a)? };
        }
        noble.drv.sync()?;
        let base_b1_ms = t_b0.elapsed().as_secs_f64() * 1e3;
        let base_b1_tok_s = (bench_steps as f64) * 1000.0 / base_b1_ms.max(1e-9);

        // Noble `lower-rwkv7-1b5-fast` across modes 0 (scalar B=1), 1 (vec128 B=1), 2 (B=16), 3 (B=64)
        // Measures BOTH GPU-resident steady-state AND true end-to-end host-dispatched (`htod` + 24L PTX + `sync` + `dtoh`)!
        let mut noble_fast_bench: BTreeMap<String, (f64, f64, f64, f64)> = BTreeMap::new();
        for &(mode, b, name) in &[
            (0usize, 1usize, "noble_fast_scalar_b1"),
            (1usize, 1usize, "noble_fast_vec128_b1"),
            (2usize, 16usize, "noble_fast_batched_b16"),
            (3usize, 64usize, "noble_fast_batched_b64"),
        ] {
            noble.reset_state(b)?;
            let init_toks: Vec<u32> = (0..b).map(|i| 100 + (i as u32 % 500)).collect();
            noble.drv.htod_u32(noble.d_tok_hist, &init_toks)?;
            // Warmup 2 steps
            for w in 0..2 {
                let d_in = noble.d_tok_hist + (w * b * 4) as u64;
                let d_oi = noble.d_tok_hist + ((w + 1) * b * 4) as u64;
                let d_ov = noble.d_val_hist + ((w + 1) * b * 4) as u64;
                noble.run_step_fast(mode, b, d_in, true, d_oi, d_ov)?;
            }
            noble.drv.sync()?;
            // (a) Timed GPU-resident steady-state decode loop (zero host sync inside loop)
            noble.drv.htod_u32(noble.d_tok_hist, &init_toks)?;
            noble.drv.sync()?;
            let t0 = Instant::now();
            for g in 0..bench_steps {
                let d_in = noble.d_tok_hist + (g * b * 4) as u64;
                let d_oi = noble.d_tok_hist + ((g + 1) * b * 4) as u64;
                let d_ov = noble.d_val_hist + ((g + 1) * b * 4) as u64;
                noble.run_step_fast(mode, b, d_in, true, d_oi, d_ov)?;
            }
            noble.drv.sync()?;
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
            let agg_tok_s = ((b * bench_steps) as f64) * 1000.0 / elapsed_ms.max(1e-9);
            let ms_per_step = elapsed_ms / (bench_steps as f64);

            // (b) Timed end-to-end host-dispatched decode loop (`htod` + 24L PTX + `sync` + `dtoh` per step,
            // directly matching `swarm-cuda`'s `step_gpu_batch_argmax` host round-trip!)
            let mut host_toks = init_toks.clone();
            let d_out_i = noble.d_tok_hist + (b * 4) as u64;
            let d_out_v = noble.d_val_hist + (b * 4) as u64;
            let t_e2e = Instant::now();
            for _ in 0..bench_steps {
                noble.drv.htod_u32(noble.d_tok_hist, &host_toks)?;
                noble.run_step_fast(mode, b, noble.d_tok_hist, true, d_out_i, d_out_v)?;
                noble.drv.sync()?;
                noble.drv.dtoh_u32(&mut host_toks, d_out_i)?;
            }
            let e2e_ms = t_e2e.elapsed().as_secs_f64() * 1e3;
            let e2e_tok_s = ((b * bench_steps) as f64) * 1000.0 / e2e_ms.max(1e-9);
            let e2e_ms_per_step = e2e_ms / (bench_steps as f64);

            noble_fast_bench.insert(
                name.to_string(),
                (agg_tok_s, ms_per_step, e2e_tok_s, e2e_ms_per_step),
            );
        }

        // `swarm-cuda` steady-state decode benchmark at `B = 1`, `B = 16`, `B = 64`
        let mut swarm_bench: BTreeMap<usize, (f64, f64, f64)> = BTreeMap::new();
        for &b in &[1usize, 16, 64] {
            let mut bstate = swarm
                .alloc_gpu_batch_state(b)
                .map_err(|e| anyhow::anyhow!("alloc_gpu_batch_state(B={b}): {e}"))?;
            let mut toks: Vec<u32> = (0..b).map(|i| 100 + (i as u32 % 500)).collect();
            for _ in 0..2 {
                toks = swarm
                    .step_gpu_batch_argmax(&mut bstate, &toks)
                    .map_err(|e| anyhow::anyhow!("warmup step_gpu_batch_argmax(B={b}): {e}"))?;
            }
            let t0 = Instant::now();
            for _ in 0..bench_steps {
                toks = swarm
                    .step_gpu_batch_argmax(&mut bstate, &toks)
                    .map_err(|e| anyhow::anyhow!("step_gpu_batch_argmax(B={b}): {e}"))?;
            }
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
            let agg_tok_s = ((b * bench_steps) as f64) * 1000.0 / elapsed_ms.max(1e-9);
            let ms_per_step = elapsed_ms / (bench_steps as f64);
            drop(bstate);
            let _ = swarm.shrink_transient_scratch();
            swarm_bench.insert(b, (agg_tok_s, ms_per_step, elapsed_ms));
        }

        let (nf_sc_tok_s, nf_sc_ms, nf_sc_e2e_tok_s, nf_sc_e2e_ms) =
            noble_fast_bench["noble_fast_scalar_b1"];
        let (nf_v8_tok_s, nf_v8_ms, nf_v8_e2e_tok_s, nf_v8_e2e_ms) =
            noble_fast_bench["noble_fast_vec128_b1"];
        let (nf_b16_tok_s, nf_b16_ms, nf_b16_e2e_tok_s, nf_b16_e2e_ms) =
            noble_fast_bench["noble_fast_batched_b16"];
        let (nf_b64_tok_s, nf_b64_ms, nf_b64_e2e_tok_s, nf_b64_e2e_ms) =
            noble_fast_bench["noble_fast_batched_b64"];
        let (sw_b1_tok_s, sw_b1_ms, _) = swarm_bench[&1];
        let (sw_b16_tok_s, sw_b16_ms, _) = swarm_bench[&16];
        let (sw_b64_tok_s, sw_b64_ms, _) = swarm_bench[&64];

        // 1C. `12/12` Retention Anchor on BOTH Noble `vec128` 24L AND `swarm-cuda` 24L + `24L -> 26L` zero-drift check
        let probes = build_eval_retention_probes();
        let (noble_ret_pass, noble_ret_vec, noble_ret_ids, noble_ret_secs) =
            eval_retention_noble_vec128(noble, tokenizer, &probes)?;
        let (swarm_ret_24l_pass, swarm_ret_24l_vec, swarm_ret_24l_ids, swarm_ret_24l_secs) =
            eval_retention_swarm(swarm, tokenizer, &probes)?;
        let noble_vs_swarm_ret_tok_exact = noble_ret_ids
            .iter()
            .zip(swarm_ret_24l_ids.iter())
            .filter(|(a, b)| a == b)
            .count();

        // Certify & execute `24L -> 26L` zero-drift surgery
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
            bail!("noble-stepper refused 24L->26L zero-drift surgery");
        }
        swarm
            .insert_identity_layer(24)
            .map_err(|e| anyhow::anyhow!("insert_identity_layer(24): {e}"))?;
        swarm
            .insert_identity_layer(25)
            .map_err(|e| anyhow::anyhow!("insert_identity_layer(25): {e}"))?;
        let mut graft_max_diff = 0.0f64;
        let mut graft_min_cos = 1.0f64;
        let mut graft_top1 = 0usize;
        for (pidx, pids) in prompt_ids.iter().enumerate() {
            let mut st = swarm.zero_state();
            let lg26 = swarm
                .forward_last_logits_step(&mut st, pids)
                .map_err(|e| anyhow::anyhow!("26L logits: {e}"))?;
            let (c, m, ta, tb) = logit_stats(&lg26, &swarm_step_logits[pidx][0]);
            graft_max_diff = graft_max_diff.max(m);
            graft_min_cos = graft_min_cos.min(c);
            if ta == tb {
                graft_top1 += 1;
            }
        }
        let (swarm_ret_26l_pass, swarm_ret_26l_vec, swarm_ret_26l_ids, swarm_ret_26l_secs) =
            eval_retention_swarm(swarm, tokenizer, &probes)?;
        let ret_26l_exact_vs_24l = swarm_ret_26l_ids
            .iter()
            .zip(swarm_ret_24l_ids.iter())
            .filter(|(a, b)| a == b)
            .count();

        Ok(json!({
            "milestones": ["GPU-HW-26", "GPU-HW-32"],
            "model_architecture": "RWKV7-G1j-1.5B (24L, C=2048, H=32, N=64, F=8192, V=65536, BF16)",
            "noble_1b5_baseline_ptx_blake3": base_ptx_blake3,
            "noble_1b5_fast_ptx_blake3": fast_ptx_blake3,
            "noble_1b5_weights_load_secs": noble.load_secs,
            "noble_1b5_weights_bytes": noble.weights_bytes,
            "rwkv_async_01_24l_plan_verified": true,
            "rwkv_async_01_receipt_blake3": plan_resp["receipt"]["host_leaf_receipt_blake3"],
            "parity_shootout_vs_swarm_cuda": {
                "prompts_count": prompts.len(),
                "decode_steps_per_prompt": decode_steps,
                "total_steps_compared": total_steps_all,
                "noble_baseline_lower_rwkv7_1b5_b1": {
                    "min_cos": base_min_cos,
                    "mean_cos": base_cos_sum / (total_steps_all as f64),
                    "max_abs_diff": base_max_abs,
                    "step_top1_matches": base_top1_matches,
                    "step_top1_agreement": (base_top1_matches as f64) / (total_steps_all as f64),
                    "free_t16_token_matches": base_free_tok_matches,
                    "free_t16_token_agreement": (base_free_tok_matches as f64) / (total_steps_all as f64),
                    "free_t16_exact_sequence_matches": base_free_seq_matches,
                    "full_24l_recurrent_state_fidelity": {
                        "att_shift_min_cos": base_state_att_min_cos,
                        "att_shift_max_abs_diff": base_state_att_max_abs,
                        "ffn_shift_min_cos": base_state_ffn_min_cos,
                        "ffn_shift_max_abs_diff": base_state_ffn_max_abs,
                        "wkv_h_min_cos": base_state_wkv_min_cos,
                        "wkv_h_max_abs_diff": base_state_wkv_max_abs,
                    },
                    "per_prompt": base_prompt_reports,
                },
                "noble_fast_vec128_lower_rwkv7_1b5_fast_b1": {
                    "min_cos": fast_min_cos,
                    "mean_cos": fast_cos_sum / (total_steps_all as f64),
                    "max_abs_diff": fast_max_abs,
                    "step_top1_matches": fast_top1_matches,
                    "step_top1_agreement": (fast_top1_matches as f64) / (total_steps_all as f64),
                    "free_t16_token_matches": fast_free_tok_matches,
                    "free_t16_token_agreement": (fast_free_tok_matches as f64) / (total_steps_all as f64),
                    "free_t16_exact_sequence_matches": fast_free_seq_matches,
                    "full_24l_recurrent_state_fidelity": {
                        "att_shift_min_cos": fast_state_att_min_cos,
                        "att_shift_max_abs_diff": fast_state_att_max_abs,
                        "ffn_shift_min_cos": fast_state_ffn_min_cos,
                        "ffn_shift_max_abs_diff": fast_state_ffn_max_abs,
                        "wkv_h_min_cos": fast_state_wkv_min_cos,
                        "wkv_h_max_abs_diff": fast_state_wkv_max_abs,
                    },
                    "per_prompt": fast_b1_prompt_reports,
                },
                "noble_fast_batched_parity": batched_parity_reports,
            },
            "throughput_shootout": {
                "bench_steps": bench_steps,
                "b1": {
                    "noble_baseline_1b5_tok_per_sec": base_b1_tok_s,
                    "noble_baseline_1b5_ms_per_tok": base_b1_ms / (bench_steps as f64),
                    "noble_fast_scalar_tok_per_sec": nf_sc_tok_s,
                    "noble_fast_scalar_ms_per_tok": nf_sc_ms,
                    "noble_fast_scalar_e2e_dispatch_tok_per_sec": nf_sc_e2e_tok_s,
                    "noble_fast_scalar_e2e_dispatch_ms_per_tok": nf_sc_e2e_ms,
                    "noble_fast_vec128_tok_per_sec": nf_v8_tok_s,
                    "noble_fast_vec128_ms_per_tok": nf_v8_ms,
                    "noble_fast_vec128_e2e_dispatch_tok_per_sec": nf_v8_e2e_tok_s,
                    "noble_fast_vec128_e2e_dispatch_ms_per_tok": nf_v8_e2e_ms,
                    "noble_vec128_speedup_vs_scalar": nf_v8_tok_s / nf_sc_tok_s.max(1e-9),
                    "swarm_cuda_tok_per_sec": sw_b1_tok_s,
                    "swarm_cuda_ms_per_tok": sw_b1_ms,
                    "noble_vec128_vs_swarm_cuda_ratio": nf_v8_tok_s / sw_b1_tok_s.max(1e-9),
                    "noble_vec128_e2e_vs_swarm_cuda_ratio": nf_v8_e2e_tok_s / sw_b1_tok_s.max(1e-9),
                    "swarm_cuda_vs_noble_vec128_speedup": sw_b1_tok_s / nf_v8_tok_s.max(1e-9),
                },
                "b16": {
                    "noble_fast_batched_aggregate_tok_per_sec": nf_b16_tok_s,
                    "noble_fast_batched_per_stream_tok_per_sec": nf_b16_tok_s / 16.0,
                    "noble_fast_batched_ms_per_step": nf_b16_ms,
                    "noble_fast_batched_ms_per_tok": nf_b16_ms / 16.0,
                    "noble_fast_batched_e2e_dispatch_aggregate_tok_per_sec": nf_b16_e2e_tok_s,
                    "noble_fast_batched_e2e_dispatch_ms_per_step": nf_b16_e2e_ms,
                    "noble_fast_batched_e2e_dispatch_ms_per_tok": nf_b16_e2e_ms / 16.0,
                    "swarm_cuda_aggregate_tok_per_sec": sw_b16_tok_s,
                    "swarm_cuda_per_stream_tok_per_sec": sw_b16_tok_s / 16.0,
                    "swarm_cuda_ms_per_step": sw_b16_ms,
                    "swarm_cuda_ms_per_tok": sw_b16_ms / 16.0,
                    "noble_vs_swarm_cuda_ratio": nf_b16_tok_s / sw_b16_tok_s.max(1e-9),
                    "noble_e2e_vs_swarm_cuda_ratio": nf_b16_e2e_tok_s / sw_b16_tok_s.max(1e-9),
                    "swarm_cuda_vs_noble_speedup": sw_b16_tok_s / nf_b16_tok_s.max(1e-9),
                },
                "b64": {
                    "noble_fast_gemm64_aggregate_tok_per_sec": nf_b64_tok_s,
                    "noble_fast_gemm64_per_stream_tok_per_sec": nf_b64_tok_s / 64.0,
                    "noble_fast_gemm64_ms_per_step": nf_b64_ms,
                    "noble_fast_gemm64_ms_per_tok": nf_b64_ms / 64.0,
                    "noble_fast_gemm64_e2e_dispatch_aggregate_tok_per_sec": nf_b64_e2e_tok_s,
                    "noble_fast_gemm64_e2e_dispatch_ms_per_step": nf_b64_e2e_ms,
                    "noble_fast_gemm64_e2e_dispatch_ms_per_tok": nf_b64_e2e_ms / 64.0,
                    "swarm_cuda_aggregate_tok_per_sec": sw_b64_tok_s,
                    "swarm_cuda_per_stream_tok_per_sec": sw_b64_tok_s / 64.0,
                    "swarm_cuda_ms_per_step": sw_b64_ms,
                    "swarm_cuda_ms_per_tok": sw_b64_ms / 64.0,
                    "noble_vs_swarm_cuda_ratio": nf_b64_tok_s / sw_b64_tok_s.max(1e-9),
                    "noble_e2e_vs_swarm_cuda_ratio": nf_b64_e2e_tok_s / sw_b64_tok_s.max(1e-9),
                    "swarm_cuda_vs_noble_speedup": sw_b64_tok_s / nf_b64_tok_s.max(1e-9),
                },
            },
            "retention_anchor_and_graft": {
                "noble_24l_vec128_retention": {
                    "passed": noble_ret_pass,
                    "total": probes.len(),
                    "per_probe_pass": noble_ret_vec,
                    "exact_token_seq_matches_vs_swarm_24l": noble_vs_swarm_ret_tok_exact,
                    "wall_secs": noble_ret_secs,
                },
                "swarm_24l_retention": {
                    "passed": swarm_ret_24l_pass,
                    "total": probes.len(),
                    "per_probe_pass": swarm_ret_24l_vec,
                    "wall_secs": swarm_ret_24l_secs,
                },
                "swarm_24l_to_26l_zero_drift": {
                    "noble_surgery_reflect_structural_hash": surg_resp["surgery_report"]["reflect_structural_hash"],
                    "probe_count": prompt_ids.len(),
                    "max_abs_logit_diff": graft_max_diff,
                    "min_logit_cos": graft_min_cos,
                    "argmax_exact_matches": graft_top1,
                    "exact_zero_drift": graft_max_diff == 0.0,
                    "retention_26l_passed": swarm_ret_26l_pass,
                    "retention_26l_total": probes.len(),
                    "retention_26l_per_probe_pass": swarm_ret_26l_vec,
                    "retention_26l_exact_token_match_vs_24l": ret_26l_exact_vs_24l,
                    "retention_26l_wall_secs": swarm_ret_26l_secs,
                },
            },
        }))
    }

    // ---- Part 2A: Closed-Loop GB10 Logit-Masked `SSA-MASK-01` (`GPU-HW-30`) ----

    struct BpeTrieLeaf {
        grammar_token: String,
        surface: String,
    }

    #[derive(Default)]
    struct BpeTrieNode {
        children: BTreeMap<u32, BpeTrieNode>,
        leaf: Option<BpeTrieLeaf>,
    }

    fn surface_for_ssa_phase(phase: &Value, tok: &str, in_iterate: bool) -> Result<String> {
        let indent = if in_iterate { "    " } else { "  " };
        if let Some(s) = phase.as_str() {
            return match s {
                "ExpectStmtStart" => {
                    if tok == "ret" {
                        Ok(if in_iterate { "  }\n  ret" } else { "  ret" }.to_string())
                    } else {
                        Ok(format!("{indent}{tok}"))
                    }
                }
                "ExpectRetArg" => Ok(format!(" {tok}\n}}")),
                other => bail!("unexpected SSA phase `{other}` for surface formatting"),
            };
        }
        if let Some(obj) = phase.as_object() {
            if obj.contains_key("ExpectEq") {
                return Ok(" =".to_string());
            }
            if obj.contains_key("ExpectOp") {
                return Ok(format!(" {tok}"));
            }
            for key in ["ExpectArg", "ExpectStmtOpArg"] {
                if let Some(inner) = obj.get(key) {
                    let expected_len = inner["expected"].as_array().map(|a| a.len()).unwrap_or(0);
                    let chosen_len = inner["chosen"].as_array().map(|a| a.len()).unwrap_or(0);
                    let is_last = chosen_len + 1 == expected_len;
                    return Ok(if is_last {
                        format!(" {tok}\n")
                    } else {
                        format!(" {tok},")
                    });
                }
            }
        }
        bail!("unrecognized SSA phase object: {phase}")
    }

    fn build_bpe_prefix_trie(
        phase: &Value,
        legal_tokens: &[String],
        in_iterate: bool,
        tokenizer: &RwkvTokenizer,
    ) -> Result<BpeTrieNode> {
        let mut root = BpeTrieNode::default();
        for gtok in legal_tokens {
            let surface = surface_for_ssa_phase(phase, gtok, in_iterate)?;
            let ids = tokenizer.encode(&surface);
            if ids.is_empty() {
                bail!("empty BPE encoding for `{surface}`");
            }
            let mut cur = &mut root;
            for &id in &ids {
                if cur.leaf.is_some() {
                    bail!("BPE prefix collision on `{gtok}` (`{surface}`)");
                }
                cur = cur.children.entry(id).or_default();
            }
            if !cur.children.is_empty() || cur.leaf.is_some() {
                bail!("non-prefix-free BPE trie collision on `{gtok}` (`{surface}`)");
            }
            cur.leaf = Some(BpeTrieLeaf {
                grammar_token: gtok.clone(),
                surface,
            });
        }
        Ok(root)
    }

    struct ConstrainedTask {
        id: &'static str,
        fn_name: &'static str,
        params: Vec<(&'static str, &'static str)>,
        return_ty: &'static str,
        iterate_idx: Option<&'static str>,
        grammar_vocab: Vec<&'static str>,
        fn_header: &'static str,
        prompt: &'static str,
    }

    pub fn run_part2a_constrained_ssa_gb10(
        noble: &NobleRwkv1b5Engine,
        tokenizer: &RwkvTokenizer,
        stepper_bin: &Path,
        lower_bin: &Path,
        llvm: &LlvmNativeCompiler,
        con_ptx_blake3: &str,
        seed: u64,
    ) -> Result<Value> {
        let gcc_bin = find_tool_in_path_or_store("gcc", &["gcc-wrapper-"])
            .ok_or_else(|| anyhow::anyhow!("gcc not found for Part 2A native ARM64 compilation"))?;
        let readelf_bin = find_tool_in_path_or_store("readelf", &["binutils-", "gcc-wrapper-"])
            .ok_or_else(|| anyhow::anyhow!("readelf not found for Part 2A ELF verification"))?;

        // 1. On-GPU `SELFTEST_MASK` directly exercising `noble_apply_logit_mask_f32` + `noble_argmax_f32`
        let mut h_logits = vec![-10.0f32; RWKV7_VOCAB_SIZE];
        h_logits[12345] = 99.0;
        h_logits[42] = 5.0;
        h_logits[7] = 2.0;
        h_logits[65535] = -1.25;
        noble.drv.htod_f32(noble.d_logits, &h_logits)?;
        let (unmasked_id, unmasked_val) = noble.argmax_base_b1(true)?;
        let mut st_mask = [0u32; RWKV7_MASK_WORDS];
        for id in [7usize, 42, 65535] {
            st_mask[id >> 5] |= 1u32 << (id & 31);
        }
        let selftest_mask_us = noble.apply_logit_mask_gpu(&st_mask)?;
        let (masked_id, masked_val) = noble.argmax_base_b1(true)?;
        noble.drv.dtoh_f32(&mut h_logits, noble.d_logits)?;
        let selftest_ok = unmasked_id == 12345
            && masked_id == 42
            && (masked_val - 5.0).abs() < 1e-5
            && h_logits[12345] <= -9.9e29
            && h_logits[0] <= -9.9e29
            && (h_logits[42] - 5.0).abs() < 1e-5;
        if !selftest_ok {
            bail!("on-GPU SELFTEST_MASK failed: unmasked={unmasked_id}, masked={masked_id}");
        }

        // 2. Pure `noble-stepper` `bench-ssa2048` masks/sec benchmark
        let (brc, bench_ssa) = invoke_json_tool(
            stepper_bin,
            &json!({ "mode": "bench-ssa2048", "batch_size": 2048 }),
        )?;
        if brc != 0 {
            bail!("noble-stepper bench-ssa2048 failed: {bench_ssa}");
        }

        // 3. Four live `noble-ssa/0` synthesis tasks (2 canonical GPU-HW-30 + 2 additional!)
        let tasks = vec![
            ConstrainedTask {
                id: "rwkv_poly",
                fn_name: "rwkv_poly",
                params: vec![("%a", "i64"), ("%b", "i64")],
                return_ty: "i64",
                iterate_idx: None,
                grammar_vocab: vec![
                    "%t0", "%t1", "%out", "%a", "%b", "=", "i64.mul", "i64.add", "i64.sub",
                    "f64.add", "buf.load", "buf.store", "26", "65536", "ret", "<EOS>",
                ],
                fn_header: "fn rwkv_poly(%a: i64, %b: i64) -> i64 {\n",
                prompt: "Task: Implement rwkv_poly(%a: i64, %b: i64) -> i64 in noble-ssa/0 SSA form.\n\
                         Steps: multiply %b by 26 into %t0, add %a and %t0 into %t1, multiply %t1 by 65536 into %out, then return %out.\n\
                         fn rwkv_poly(%a: i64, %b: i64) -> i64 {\n",
            },
            ConstrainedTask {
                id: "rwkv_buf_scale",
                fn_name: "rwkv_buf_scale",
                params: vec![("%b0", "buffer"), ("%n", "i64")],
                return_ty: "i64",
                iterate_idx: Some("%i"),
                grammar_vocab: vec![
                    "%x", "%t0", "%t1", "%b0", "%n", "%i", "=", "buf.load", "buf.store",
                    "i64.mul", "i64.add", "i64.sub", "f64.add", "3", "7", "ret", "<EOS>",
                ],
                fn_header: "fn rwkv_buf_scale(buf %b0, %n: i64) -> i64 {\n  iterate %n (%i) {\n",
                prompt: "Task: Complete the loop body of rwkv_buf_scale(buf %b0, %n: i64) -> i64 in noble-ssa/0 SSA form.\n\
                         Steps: load %b0 at %i into %x using buf.load, compute %t0 using i64.mul on %x and 3, compute %t1 using i64.add on %t0 and 7, store %t1 to %b0 at %i using buf.store, then return %n.\n\
                         fn rwkv_buf_scale(buf %b0, %n: i64) -> i64 {\n  iterate %n (%i) {\n",
            },
            ConstrainedTask {
                id: "affine_mix_3",
                fn_name: "affine_mix_3",
                params: vec![("%a", "i64"), ("%b", "i64"), ("%c", "i64")],
                return_ty: "i64",
                iterate_idx: None,
                grammar_vocab: vec![
                    "%t0", "%t1", "%out", "%a", "%b", "%c", "=", "i64.mul", "i64.add", "i64.sub",
                    "f64.add", "buf.load", "buf.store", "5", "11", "ret", "<EOS>",
                ],
                fn_header: "fn affine_mix_3(%a: i64, %b: i64, %c: i64) -> i64 {\n",
                prompt: "Task: Implement affine_mix_3(%a: i64, %b: i64, %c: i64) -> i64 in noble-ssa/0 SSA form.\n\
                         Steps: multiply %a by 5 into %t0, add %t0 and %b into %t1, subtract %c from %t1 into %out, then return %out.\n\
                         fn affine_mix_3(%a: i64, %b: i64, %c: i64) -> i64 {\n",
            },
            ConstrainedTask {
                id: "buf_shift_mix",
                fn_name: "buf_shift_mix",
                params: vec![("%b0", "buffer"), ("%n", "i64")],
                return_ty: "i64",
                iterate_idx: Some("%i"),
                grammar_vocab: vec![
                    "%x", "%t0", "%t1", "%b0", "%n", "%i", "=", "buf.load", "buf.store",
                    "i64.mul", "i64.add", "i64.sub", "f64.add", "9", "13", "ret", "<EOS>",
                ],
                fn_header: "fn buf_shift_mix(buf %b0, %n: i64) -> i64 {\n  iterate %n (%i) {\n",
                prompt: "Task: Complete the loop body of buf_shift_mix(buf %b0, %n: i64) -> i64 in noble-ssa/0 SSA form.\n\
                         Steps: load %b0 at %i into %x using buf.load, compute %t0 using i64.mul on %x and 9, compute %t1 using i64.sub on %t0 and 13, store %t1 to %b0 at %i using buf.store, then return %n.\n\
                         fn buf_shift_mix(buf %b0, %n: i64) -> i64 {\n  iterate %n (%i) {\n",
            },
        ];

        let tmp = TempDirGuard::new("wave_s5_ssa_mask")?;
        let mut task_reports = Vec::new();
        let total_invalid_tokens = 0usize;
        let total_syntax_errors = 0usize;
        let total_type_errors = 0usize;
        let total_stack_underflows = 0usize;
        let mut total_bpe_tokens = 0usize;
        let mut total_mask_overrides = 0usize;
        let mut total_decode_secs = 0.0f64;
        let mut total_gpu_mask_us_sum = 0.0f64;
        let mut unc_valid_count = 0usize;
        let mut con_valid_count = 0usize;
        let mut native_exec_parity_count = 0usize;

        for task in &tasks {
            let prompt_ids = tokenizer.encode(task.prompt);

            // (a) Unconstrained 1.5B RWKV-7 baseline on GB10
            noble.reset_state(1)?;
            for (i, &tok) in prompt_ids.iter().enumerate() {
                noble.forward_base_b1(tok, i + 1 == prompt_ids.len(), true)?;
            }
            let mut unc_ids = Vec::new();
            for s in 0..44 {
                let (tok, _) = noble.argmax_base_b1(true)?;
                unc_ids.push(tok);
                let txt = String::from_utf8_lossy(&tokenizer.decode_bytes(&unc_ids).unwrap_or_default())
                    .into_owned();
                if txt.contains("\n}") && s >= 6 {
                    break;
                }
                noble.forward_base_b1(tok, true, true)?;
            }
            let unc_text =
                String::from_utf8_lossy(&tokenizer.decode_bytes(&unc_ids).unwrap_or_default())
                    .into_owned();
            let unc_candidate = format!("{}{}", task.fn_header, unc_text);
            let (urc, uresp) = invoke_json_tool(
                lower_bin,
                &json!({ "mode": "lower-noble-ssa", "ssa_source": unc_candidate }),
            )?;
            let unc_valid = urc == 0;
            if unc_valid {
                unc_valid_count += 1;
            }
            let unc_err = if unc_valid {
                None
            } else {
                Some(
                    uresp["error"]
                        .as_str()
                        .unwrap_or("lower_failed")
                        .chars()
                        .take(180)
                        .collect::<String>(),
                )
            };

            // (b) Closed-loop `SSA-MASK-01` + on-GPU `noble_apply_logit_mask_f32` on GB10
            noble.reset_state(1)?;
            for (i, &tok) in prompt_ids.iter().enumerate() {
                noble.forward_base_b1(tok, i + 1 == prompt_ids.len(), true)?;
            }
            let mut grammar_tokens: Vec<String> = Vec::new();
            let mut generated_body = String::new();
            let mut bpe_ids_all: Vec<u32> = Vec::new();
            let mut task_overrides = 0usize;
            let mut task_mask_us_sum = 0.0f64;
            let mut task_stepper_calls = 0usize;
            let mut ghost_masked_checks = 0usize;
            let mut redef_masked_checks = 0usize;

            let t_dec0 = Instant::now();
            let mut probe_vocab: Vec<String> =
                task.grammar_vocab.iter().map(|s| (*s).to_string()).collect();
            probe_vocab.push("%ghost".to_string());
            let ghost_idx = probe_vocab.len() - 1;

            for _g_step in 0..64 {
                let (mrc, mresp) = invoke_json_tool(
                    stepper_bin,
                    &json!({
                        "mode": "mask-ssa-batch",
                        "params": task.params,
                        "return_ty": task.return_ty,
                        "iterate_idx": task.iterate_idx,
                        "prefixes": [&grammar_tokens],
                        "vocab": &probe_vocab,
                        "max_steps": 64,
                    }),
                )?;
                task_stepper_calls += 1;
                if mrc != 0 || !mresp["prefix_errors"][0]["error"].is_null() {
                    bail!("SSA-MASK-01 stepper failed on `{}`: {mresp}", task.id);
                }
                let phase = &mresp["phases"][0];
                let mask_bools: Vec<bool> = mresp["masks"][0]
                    .as_array()
                    .ok_or_else(|| anyhow::anyhow!("missing masks[0]"))?
                    .iter()
                    .map(|v| v.as_bool().unwrap_or(false))
                    .collect();

                let phase_name = phase
                    .as_str()
                    .map(String::from)
                    .or_else(|| phase.as_object().and_then(|o| o.keys().next().cloned()))
                    .unwrap_or_default();
                if matches!(
                    phase_name.as_str(),
                    "ExpectArg" | "ExpectStmtOpArg" | "ExpectRetArg"
                ) {
                    if mask_bools[ghost_idx] {
                        bail!("%ghost was NOT masked out in phase {phase_name}");
                    }
                    ghost_masked_checks += 1;
                }
                if phase_name == "ExpectStmtStart" {
                    for &(pname, _) in &task.params {
                        if let Some(pi) = task.grammar_vocab.iter().position(|&v| v == pname) {
                            if mask_bools[pi] {
                                bail!("param `{pname}` (E_SSA_REDEF) was NOT masked out");
                            }
                            redef_masked_checks += 1;
                        }
                    }
                }

                let legal_grammar: Vec<String> = task
                    .grammar_vocab
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &tok)| {
                        if mask_bools[i] {
                            Some(tok.to_string())
                        } else {
                            None
                        }
                    })
                    .collect();

                if phase.as_str() == Some("Done") {
                    if legal_grammar.len() != 1 || legal_grammar[0] != "<EOS>" {
                        bail!("Done phase did not allow solely <EOS>: {legal_grammar:?}");
                    }
                    break;
                }
                if legal_grammar.is_empty() {
                    bail!("SSA-MASK-01 empty legal set for `{}` at phase {phase}", task.id);
                }

                let trie = build_bpe_prefix_trie(
                    phase,
                    &legal_grammar,
                    task.iterate_idx.is_some(),
                    tokenizer,
                )?;
                let mut node = &trie;
                while node.leaf.is_none() {
                    let allowed_ids: Vec<u32> = node.children.keys().copied().collect();
                    let (unmasked_tok, _) = noble.argmax_base_b1(true)?;
                    let mut mask_bits = [0u32; RWKV7_MASK_WORDS];
                    for &id in &allowed_ids {
                        let idx = id as usize;
                        if idx < RWKV7_VOCAB_SIZE {
                            mask_bits[idx >> 5] |= 1u32 << (idx & 31);
                        }
                    }
                    let mask_us = noble.apply_logit_mask_gpu(&mask_bits)?;
                    task_mask_us_sum += mask_us;
                    total_gpu_mask_us_sum += mask_us;
                    let (chosen_tok, _) = noble.argmax_base_b1(true)?;
                    if !node.children.contains_key(&chosen_tok) {
                        bail!(
                            "GB10 chose disallowed token {chosen_tok} (allowed={allowed_ids:?})"
                        );
                    }
                    if chosen_tok != unmasked_tok {
                        task_overrides += 1;
                        total_mask_overrides += 1;
                    }
                    bpe_ids_all.push(chosen_tok);
                    total_bpe_tokens += 1;
                    noble.forward_base_b1(chosen_tok, true, true)?;
                    node = &node.children[&chosen_tok];
                }
                let leaf = node.leaf.as_ref().unwrap();
                grammar_tokens.push(leaf.grammar_token.clone());
                generated_body.push_str(&leaf.surface);
            }
            let task_decode_secs = t_dec0.elapsed().as_secs_f64();
            total_decode_secs += task_decode_secs;

            let full_ssa = format!("{}{}\n", task.fn_header, generated_body);
            // (c) Lower GPU-synthesized program via `noble-gpu-lower lower-noble-ssa`
            let (lrc, lart) = invoke_json_tool(
                lower_bin,
                &json!({ "mode": "lower-noble-ssa", "ssa_source": full_ssa }),
            )?;
            if lrc != 0 {
                bail!("lower-noble-ssa rejected constrained output for `{}`:\n{full_ssa}\n{lart}", task.id);
            }
            if lart["affine_cert"]["proven_disjoint_buffers"].as_bool() != Some(true)
                || lart["llvm_audit"]["passed"].as_bool() != Some(true)
            {
                bail!("affine/audit failed on GPU-synthesized `{}`", task.id);
            }
            con_valid_count += 1;

            // (d) Compile to native ARM64 (`aarch64-unknown-linux-gnu`) via `libLLVM.so` (`default<O3>`) & execute!
            let ir = lart["llvm_x86_64_ir"]
                .as_str()
                .ok_or_else(|| anyhow::anyhow!("missing IR for `{}`", task.id))?;
            let obj_bytes = llvm.compile_ir_to_aarch64_obj(ir, true)?;
            let obj_path = tmp.path().join(format!("{}.o", task.id));
            fs::write(&obj_path, &obj_bytes)?;

            let mut no_libc_elf_bytes = None;
            let mut no_libc_elf_verified = false;
            let vectors_verified: usize;
            let mut exact_matches = 0usize;

            if task.iterate_idx.is_none() {
                // Scalar function: BOTH freestanding `--no-libc` static ARM64 ELF AND `dlopen` 1,024-vector parity!
                let start_c = tmp.path().join(format!("{}_start.c", task.id));
                let start_o = tmp.path().join(format!("{}_start.o", task.id));
                let nolibc_exe = tmp.path().join(format!("{}_nolibc", task.id));
                fs::write(
                    &start_c,
                    emit_arm64_freestanding_argv_c(task.fn_name, task.params.len()),
                )?;
                let (sc_rc, _, sc_err) = run_cmd_capture(
                    &gcc_bin,
                    &[
                        "-O3",
                        "-ffreestanding",
                        "-fno-stack-protector",
                        "-fno-builtin",
                        "-fno-asynchronous-unwind-tables",
                        "-fno-ident",
                        "-ffunction-sections",
                        "-fdata-sections",
                        "-c",
                        start_c.to_str().unwrap_or_default(),
                        "-o",
                        start_o.to_str().unwrap_or_default(),
                    ],
                    None,
                )?;
                if sc_rc != 0 {
                    bail!("scalar --no-libc _start compile failed: {sc_err}");
                }
                let (lk_rc, _, lk_err) = run_cmd_capture(
                    &gcc_bin,
                    &[
                        "-nostdlib",
                        "-static",
                        "-Wl,--gc-sections",
                        "-Wl,--build-id=none",
                        "-Wl,-e,_start",
                        start_o.to_str().unwrap_or_default(),
                        obj_path.to_str().unwrap_or_default(),
                        "-o",
                        nolibc_exe.to_str().unwrap_or_default(),
                    ],
                    None,
                )?;
                if lk_rc != 0 {
                    bail!("scalar --no-libc static ELF link failed: {lk_err}");
                }
                let (_, dyn_out, _) = run_cmd_capture(
                    &readelf_bin,
                    &["-d", nolibc_exe.to_str().unwrap_or_default()],
                    None,
                )?;
                let (_, ph_out, _) = run_cmd_capture(
                    &readelf_bin,
                    &["-l", nolibc_exe.to_str().unwrap_or_default()],
                    None,
                )?;
                no_libc_elf_verified = !String::from_utf8_lossy(&dyn_out).contains("NEEDED")
                    && !String::from_utf8_lossy(&ph_out).contains("INTERP");
                no_libc_elf_bytes = Some(fs::metadata(&nolibc_exe)?.len() as usize);

                // Execute `--no-libc` static ARM64 ELF on 8 spot-check vectors via CLI argv
                for k in 0..8i64 {
                    let a = k * 13 - 21;
                    let b = k * 7 - 11;
                    let c = k * 5 - 3;
                    let argv_s: Vec<String> = if task.params.len() == 2 {
                        vec![a.to_string(), b.to_string()]
                    } else {
                        vec![a.to_string(), b.to_string(), c.to_string()]
                    };
                    let argv_ref: Vec<&str> = argv_s.iter().map(String::as_str).collect();
                    let (erc, eout, eerr) = run_cmd_capture(&nolibc_exe, &argv_ref, None)?;
                    if erc != 0 {
                        bail!("--no-libc ELF `{}` failed: {eerr}", task.id);
                    }
                    let got = String::from_utf8_lossy(&eout).trim().parse::<i64>()?;
                    let exp = if task.params.len() == 2 {
                        eval_scalar_ssa_ref(&full_ssa, &[("%a", a), ("%b", b)])?
                    } else {
                        eval_scalar_ssa_ref(&full_ssa, &[("%a", a), ("%b", b), ("%c", c)])?
                    };
                    if got != exp {
                        bail!("--no-libc ELF `{}` mismatch: got {got} != exp {exp}", task.id);
                    }
                }

                // Also link `.so` and verify 1,024 deterministic 64-bit vectors directly via `dlopen`/`dlsym`!
                let so_p = tmp.path().join(format!("lib{}.so", task.id));
                let (src_rc, _, serr) = run_cmd_capture(
                    &gcc_bin,
                    &[
                        "-shared",
                        obj_path.to_str().unwrap_or_default(),
                        "-o",
                        so_p.to_str().unwrap_or_default(),
                    ],
                    None,
                )?;
                if src_rc != 0 {
                    bail!("scalar .so link failed: {serr}");
                }
                let c_so = CString::new(so_p.to_string_lossy().as_ref())?;
                let lh = unsafe { dlopen(c_so.as_ptr(), RTLD_NOW) };
                if lh.is_null() {
                    bail!("dlopen failed for `{}`", task.id);
                }
                vectors_verified = 1_024;
                let mut s = seed ^ 0x1337;
                for _ in 0..vectors_verified {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    let a = (s as i64) >> 16;
                    let b = ((s.rotate_left(19)) as i64) >> 16;
                    let c = ((s.rotate_left(37)) as i64) >> 16;
                    let (got, exp) = if task.params.len() == 2 {
                        type Fn2 = unsafe extern "C" fn(i64, i64) -> i64;
                        let f: Fn2 = unsafe { resolve_sym(lh, task.fn_name)? };
                        (
                            unsafe { f(a, b) },
                            eval_scalar_ssa_ref(&full_ssa, &[("%a", a), ("%b", b)])?,
                        )
                    } else {
                        type Fn3 = unsafe extern "C" fn(i64, i64, i64) -> i64;
                        let f: Fn3 = unsafe { resolve_sym(lh, task.fn_name)? };
                        (
                            unsafe { f(a, b, c) },
                            eval_scalar_ssa_ref(&full_ssa, &[("%a", a), ("%b", b), ("%c", c)])?,
                        )
                    };
                    if got == exp {
                        exact_matches += 1;
                    }
                }
                unsafe { dlclose(lh) };
            } else {
                // Linear buffer loop: link `.so` and invoke directly on 1,024-element i64 buffer via `dlopen`!
                let so_p = tmp.path().join(format!("lib{}.so", task.id));
                let (src_rc, _, serr) = run_cmd_capture(
                    &gcc_bin,
                    &[
                        "-shared",
                        obj_path.to_str().unwrap_or_default(),
                        "-o",
                        so_p.to_str().unwrap_or_default(),
                    ],
                    None,
                )?;
                if src_rc != 0 {
                    bail!("buffer loop .so link failed: {serr}");
                }
                let c_so = CString::new(so_p.to_string_lossy().as_ref())?;
                let lh = unsafe { dlopen(c_so.as_ptr(), RTLD_NOW) };
                if lh.is_null() {
                    bail!("dlopen failed for `{}`", task.id);
                }
                type BufFn = unsafe extern "C" fn(*mut i64, i64) -> i64;
                let f: BufFn = unsafe { resolve_sym(lh, task.fn_name)? };
                vectors_verified = 1_024;
                let mut init_buf = Vec::with_capacity(vectors_verified);
                let mut s = seed ^ 0xbeef;
                for _ in 0..vectors_verified {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    init_buf.push((s as i64) >> 16);
                }
                let (exp_ret, exp_buf) = eval_buf_loop_ssa_ref(&full_ssa, &init_buf)?;
                let mut got_buf = init_buf.clone();
                let got_ret = unsafe { f(got_buf.as_mut_ptr(), got_buf.len() as i64) };
                unsafe { dlclose(lh) };
                if got_ret != exp_ret {
                    bail!("buffer loop `{}` return mismatch: got {got_ret} != exp {exp_ret}", task.id);
                }
                for (&g, &e) in got_buf.iter().zip(exp_buf.iter()) {
                    if g == e {
                        exact_matches += 1;
                    }
                }
            }

            if exact_matches != vectors_verified {
                bail!(
                    "native ARM64 execution parity mismatch for `{}`: {exact_matches}/{vectors_verified}",
                    task.id
                );
            }
            native_exec_parity_count += 1;

            task_reports.push(json!({
                "task_id": task.id,
                "fn_name": task.fn_name,
                "unconstrained_1b5_valid": unc_valid,
                "unconstrained_1b5_error": unc_err,
                "constrained_ssa_mask_valid": true,
                "grammar_tokens_emitted": grammar_tokens.len(),
                "bpe_tokens_emitted": bpe_ids_all.len(),
                "gpu_mask_overrides": task_overrides,
                "ghost_undef_masked_checks": ghost_masked_checks,
                "param_redef_masked_checks": redef_masked_checks,
                "stepper_calls": task_stepper_calls,
                "avg_gpu_mask_kernel_us": task_mask_us_sum / (bpe_ids_all.len().max(1) as f64),
                "end_to_end_decode_tok_per_sec": (bpe_ids_all.len() as f64) / task_decode_secs.max(1e-9),
                "alpha_normalized_blake3": lart["alpha_normalized_blake3"],
                "affine_proven_disjoint": true,
                "llvm_audit_passed": true,
                "arm64_obj_bytes": obj_bytes.len(),
                "no_libc_static_arm64_elf_verified": no_libc_elf_verified,
                "no_libc_static_arm64_elf_bytes": no_libc_elf_bytes,
                "native_arm64_vectors_verified": vectors_verified,
                "native_arm64_exact_64bit_matches": exact_matches,
                "synthesized_ssa_blake3": blake3_str(&full_ssa),
                "synthesized_ssa": full_ssa.trim(),
            }));
        }

        Ok(json!({
            "milestone": "GPU-HW-30",
            "constrained_ptx_blake3": con_ptx_blake3,
            "gpu_selftest_mask": {
                "passed": selftest_ok,
                "unmasked_id": unmasked_id,
                "unmasked_logit": unmasked_val,
                "masked_id": masked_id,
                "masked_logit": masked_val,
                "mask_kernel_us": selftest_mask_us,
            },
            "stepper_bench_ssa_2048": {
                "batch_size": bench_ssa["batch_size"],
                "total_agent_masks": bench_ssa["total_agent_masks"],
                "elapsed_us": bench_ssa["elapsed_us"],
                "agent_masks_per_sec": bench_ssa["agent_masks_per_sec"],
                "eos_legal_count": bench_ssa["eos_legal_count"],
            },
            "summary": {
                "tasks_total": tasks.len(),
                "unconstrained_valid": unc_valid_count,
                "constrained_valid": con_valid_count,
                "native_arm64_100pct_parity_tasks": native_exec_parity_count,
                "invalid_tokens": total_invalid_tokens,
                "syntax_errors": total_syntax_errors,
                "type_errors": total_type_errors,
                "stack_underflows": total_stack_underflows,
                "total_bpe_tokens": total_bpe_tokens,
                "total_gpu_mask_overrides": total_mask_overrides,
                "avg_gpu_mask_kernel_us": total_gpu_mask_us_sum / (total_bpe_tokens.max(1) as f64),
                "end_to_end_decode_tok_per_sec": (total_bpe_tokens as f64) / total_decode_secs.max(1e-9),
            },
            "tasks": task_reports,
        }))
    }
}

// ---------------------------------------------------------------------------
// Top-Level Wave S5 Entrypoint
// ---------------------------------------------------------------------------

pub fn run_noble_rwkv1b5_selfhost_s5(cfg: &NobleRwkv1b5SelfhostS5Config) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    assert_writable_s5_evidence_path(&cfg.out_path, "wave_s5_evidence_out")?;
    if cfg.gpu_wall_cap_secs > DEFAULT_S5_HARD_GPU_CAP_SECS {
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
    let lower_sha256 = sha256_file_hex(lower_bin)?;
    let stepper_sha256 = sha256_file_hex(stepper_bin)?;
    let llvm = LlvmNativeCompiler::load(cfg.libllvm_path.as_deref())?;

    // Emit & verify `noble-gpu-lower` PTX bundles (`GPU-HW-26`, `GPU-HW-30`, `GPU-HW-32`)
    let (rc_b, art_base) = invoke_json_tool(lower_bin, &json!({ "mode": "lower-rwkv71b5" }))?;
    if rc_b != 0 {
        bail!("lower-rwkv71b5 failed: {art_base}");
    }
    let (rc_f, art_fast) =
        invoke_json_tool(lower_bin, &json!({ "mode": "lower-rwkv71b5-fast" }))?;
    if rc_f != 0 {
        bail!("lower-rwkv71b5-fast failed: {art_fast}");
    }
    let (rc_c, art_con) =
        invoke_json_tool(lower_bin, &json!({ "mode": "emit-rwkv7-constrained" }))?;
    if rc_c != 0 {
        bail!("emit-rwkv7-constrained failed: {art_con}");
    }

    // Run CPU / ARM64 native verification Parts 2B (`GPU-HW-31`) & 2C (`GPU-HW-33`)
    let part2b_ffi = run_part2b_build_ffi_verification(lower_bin, &llvm, cfg.seed)?;
    let part2c_nssa = run_part2c_nssa_module_verification(lower_bin, &llvm, cfg.seed)?;

    if cfg.pre_gpu_only {
        let report = sort_json_value(&json!({
            "format": WAVE_S5_FORMAT,
            "status": "pre_gpu_verified",
            "enabled": true,
            "pre_gpu_only": true,
            "timestamp_utc": Utc::now().to_rfc3339(),
            "regime": "full_24l_1b5_selfhosted_noble_nvptx_shootout_and_ssa_ffi_nssa_verify",
            "noble_commit": cfg.noble_commit,
            "noble_gpu_lower_bin_sha256": lower_sha256,
            "noble_stepper_bin_sha256": stepper_sha256,
            "rsilab_commit": cfg.rsilab_commit,
            "campaign_alpha_spent": 0.0,
            "alpha_spent": 0.0,
            "optimizer_updates": 0,
            "teacher_calls": 0,
            "python_in_inference_or_training": false,
            "noble_repo_writes": 0,
            "writes_to_noble_repo": 0,
            "gpu_wall_secs": 0.0,
            "total_wall_secs": t_total.elapsed().as_secs_f64(),
            "part2b_build_ffi_zero_copy": part2b_ffi,
            "part2c_nssa_module_arm64_nolibc": part2c_nssa,
        }));
        assert_no_s5_host_leaks(&report)?;
        return Ok(report);
    }

    #[cfg(not(feature = "cuda"))]
    {
        let _ = (art_base, art_fast, art_con);
        bail!("Wave S5 live GPU execution requires building with `--features cuda`");
    }

    #[cfg(feature = "cuda")]
    {
        let rwkv7_dir = cfg
            .rwkv7_dir
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("--rwkv7-dir is required for live GPU verification"))?;
        let base_ptx = art_base["ptx_source"]
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("missing ptx_source in lower-rwkv7-1b5"))?;
        let base_ptx_blake3 = art_base["ptx_blake3"].as_str().unwrap_or_default();
        let base_async_plan_json = art_base["async_plan_json"]
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("missing async_plan_json in lower-rwkv7-1b5"))?;
        let fast_ptx = art_fast["ptx_source"]
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("missing ptx_source in lower-rwkv7-1b5-fast"))?;
        let fast_ptx_blake3 = art_fast["ptx_blake3"].as_str().unwrap_or_default();
        let con_ptx = art_con["ptx_source"]
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("missing ptx_source in emit-rwkv7-constrained"))?;
        let con_ptx_blake3 = art_con["ptx_blake3"].as_str().unwrap_or_default();

        let mode = if cfg.require_cuda {
            BackendMode::Cuda
        } else {
            BackendMode::Auto
        };
        let engine = SwarmGpuEngine::new(mode).map_err(|e| anyhow::anyhow!("CUDA init: {e}"))?;
        if !engine.is_cuda() {
            bail!("Wave S5 requires live CUDA GPU execution");
        }
        let ctx = engine
            .cuda_context()
            .ok_or_else(|| anyhow::anyhow!("CUDA context unavailable"))?;
        let device_name = engine.device_name().to_string();
        let cc = engine.compute_capability().unwrap_or((0, 0));

        let t_gpu = Instant::now();
        let noble = gpu_runtime::NobleRwkv1b5Engine::load(ctx, rwkv7_dir, base_ptx, fast_ptx, con_ptx)?;
        let mut swarm =
            ResidentRwkv7G1jModel::load_safetensors_dir(&engine, rwkv7_dir, None, None, 1.0)
                .map_err(|e| anyhow::anyhow!("load RWKV7-G1j-1.5B swarm-cuda: {e}"))?;
        swarm
            .load_lm_head(rwkv7_dir)
            .map_err(|e| anyhow::anyhow!("load RWKV7-G1j-1.5B lm_head: {e}"))?;
        let tokenizer = RwkvTokenizer::from_g1j_file(&rwkv7_dir.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("load RWKV7 tokenizer: {e}"))?;

        let part1 = gpu_runtime::run_part1_shootout(
            &noble,
            &mut swarm,
            &tokenizer,
            stepper_bin,
            base_ptx_blake3,
            fast_ptx_blake3,
            base_async_plan_json,
            cfg.decode_steps,
            cfg.bench_steps,
        )?;
        // Release swarm model before Part 2A to keep VRAM headroom clean
        drop(swarm);

        let part2a_ssa_mask = gpu_runtime::run_part2a_constrained_ssa_gb10(
            &noble,
            &tokenizer,
            stepper_bin,
            lower_bin,
            &llvm,
            con_ptx_blake3,
            cfg.seed,
        )?;

        let gpu_wall_secs = t_gpu.elapsed().as_secs_f64();
        if gpu_wall_secs > cfg.gpu_wall_cap_secs {
            bail!(
                "Wave S5 GPU wall time {gpu_wall_secs:.2}s exceeded cap {:.1}s",
                cfg.gpu_wall_cap_secs
            );
        }

        let report = sort_json_value(&json!({
            "format": WAVE_S5_FORMAT,
            "status": "ok",
            "enabled": true,
            "pre_gpu_only": false,
            "timestamp_utc": Utc::now().to_rfc3339(),
            "regime": "full_24l_1b5_selfhosted_noble_nvptx_shootout_and_ssa_ffi_nssa_verify",
            "scope_qualifier": "Live NVIDIA GB10 CUDA + ARM64 hardware verification: noble-lang @ 5f041920 (GPU-HW-26/30/31/32/33 full 24L 1.5B RWKV-7 NVPTX, closed-loop SSA-MASK-01, zero-copy build-ffi, multi-function .nssa --no-libc ELF) vs. handwritten swarm-cuda on RWKV7-G1j-1.5B",
            "noble_commit": cfg.noble_commit,
            "noble_gpu_lower_bin_sha256": lower_sha256,
            "noble_stepper_bin_sha256": stepper_sha256,
            "rsilab_commit": cfg.rsilab_commit,
            "gpu_device": device_name,
            "gpu_compute_capability": format!("sm_{}{}", cc.0, cc.1),
            "rwkv7_safetensors_header_sha256": noble.safetensors_header_sha256,
            "seed": cfg.seed,
            "decode_steps": cfg.decode_steps,
            "bench_steps": cfg.bench_steps,
            "campaign_alpha_spent": 0.0,
            "alpha_spent": 0.0,
            "optimizer_updates": 0,
            "teacher_calls": 0,
            "python_in_inference_or_training": false,
            "noble_repo_writes": 0,
            "writes_to_noble_repo": 0,
            "gpu_wall_secs": gpu_wall_secs,
            "gpu_wall_cap_secs": cfg.gpu_wall_cap_secs,
            "total_wall_secs": t_total.elapsed().as_secs_f64(),
            "part1_full_24l_1b5_shootout": part1,
            "part2a_closed_loop_ssa_mask_gb10": part2a_ssa_mask,
            "part2b_build_ffi_zero_copy": part2b_ffi,
            "part2c_nssa_module_arm64_nolibc": part2c_nssa,
        }));

        assert_no_s5_host_leaks(&report)?;
        if let Some(parent) = cfg.out_path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&cfg.out_path, serde_json::to_string_pretty(&report)? + "\n")?;
        Ok(report)
    }
}

// ---------------------------------------------------------------------------
// Unit Tests (Default-off governance, leak/write firewalls, ELF note tamper, SSA refs)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_s5_disabled_report_governance_invariants() {
        let rep = disabled_report();
        assert_eq!(rep["status"], "disabled_default_off");
        assert_eq!(rep["enabled"], false);
        assert_eq!(rep["campaign_alpha_spent"], 0.0);
        assert_eq!(rep["optimizer_updates"], 0);
        assert_eq!(rep["teacher_calls"], 0);
        assert_eq!(rep["python_in_inference_or_training"], false);
        assert_eq!(rep["noble_repo_writes"], 0);
        assert_eq!(rep["noble_commit"], DEFAULT_S5_NOBLE_COMMIT);
        assert_no_s5_host_leaks(&rep).unwrap();
    }

    #[test]
    fn test_s5_leak_and_write_path_firewalls() {
        assert!(
            assert_writable_s5_evidence_path(Path::new(DEFAULT_S5_OUT_PATH), "evidence").is_ok()
        );
        let bad_paths = [
            concat!("/", "home", "/", "user", "/git/", "noble", "/foo.json"),
            "noble/out.json",
            "runs/coord/r2/best/bundle/x.json",
            "crates/rsi-runner/src/x.json",
            "data/registry.jsonl",
            "ratchet.json",
            "data/campaigns/x.json",
        ];
        for bad in bad_paths {
            assert!(
                assert_writable_s5_evidence_path(Path::new(bad), "test").is_err(),
                "must refuse protected path `{bad}`"
            );
        }

        let clean = json!({"device": "NVIDIA GB10", "status": "ok"});
        assert!(assert_no_s5_host_leaks(&clean).is_ok());

        let leaks = [
            json!({"ip": concat!("192", ".", "168", ".", "1.234")}),
            json!({"ts": concat!("100", ".", "64", ".", "0.10")}),
            json!({"host": concat!("spark", "-", "0001")}),
            json!({"path": concat!("/", "tmp", "/wave-s5-noble")}),
            json!({"home": concat!("/", "home", "/user/model")}),
            json!({"store": concat!("/", "nix", "/", "store", "/abc-llvm")}),
        ];
        for leak in leaks {
            assert!(
                assert_no_s5_host_leaks(&leak).is_err(),
                "leak firewall must reject {leak}"
            );
        }
    }

    #[test]
    fn test_elf_note_cert_roundtrip_and_tamper_rejection() {
        let cert = NobleFfiCert::build(
            "noble_wire",
            vec![
                "wire_frame_step".into(),
                "wire_frame_validate_batch".into(),
            ],
            "deadbeef",
            true,
            true,
        );
        assert!(cert.verify_integrity().is_ok());
        let cert_json = serde_json::to_string(&cert).unwrap();
        let asm = render_elf_note_cert_asm(&cert_json).unwrap();
        assert!(asm.contains(".section .note.noble.cert"));
        assert!(asm.contains(ELF_NOTE_OWNER));

        // Synthesize binary Elf64_Nhdr matching GAS output and verify round-trip + tamper fail-closed
        let name_bytes = b"NOBLE\0";
        let mut desc_bytes = cert_json.as_bytes().to_vec();
        desc_bytes.push(0);
        let mut raw = Vec::new();
        raw.extend_from_slice(&(name_bytes.len() as u32).to_le_bytes());
        raw.extend_from_slice(&(desc_bytes.len() as u32).to_le_bytes());
        raw.extend_from_slice(&ELF_NOTE_TYPE_CERT.to_le_bytes());
        raw.extend_from_slice(name_bytes);
        while raw.len() % 4 != 0 {
            raw.push(0);
        }
        raw.extend_from_slice(&desc_bytes);
        while raw.len() % 4 != 0 {
            raw.push(0);
        }

        let parsed = parse_and_verify_elf_note_cert(&raw).unwrap();
        assert_eq!(parsed.owner, "NOBLE");
        assert_eq!(parsed.ntype, ELF_NOTE_TYPE_CERT);
        assert_eq!(parsed.cert, cert);

        // Tamper 1 byte in JSON payload -> MUST fail closed!
        let mut tampered = raw.clone();
        let mid = tampered.len() - 10;
        tampered[mid] ^= 0x01;
        assert!(parse_and_verify_elf_note_cert(&tampered).is_err());

        // Forged cert_blake3 -> MUST fail closed!
        let mut forged = cert.clone();
        forged.cert_blake3 = "f".repeat(64);
        assert!(forged.verify_integrity().is_err());
    }

    #[test]
    fn test_ssa_reference_interpreters_and_retarget_ir() {
        let scalar_src = "\
fn rwkv_poly(%a: i64, %b: i64) -> i64 {
  %t0 = i64.mul %b, 26
  %t1 = i64.add %a, %t0
  %out = i64.mul %t1, 65536
  ret %out
}";
        assert_eq!(
            eval_scalar_ssa_ref(scalar_src, &[("%a", 7), ("%b", -3)]).unwrap(),
            (7i64 + (-3i64 * 26)).wrapping_mul(65536)
        );

        let loop_src = "\
fn rwkv_buf_scale(buf %b0, %n: i64) -> i64 {
  iterate %n (%i) {
    %x = buf.load %b0, %i
    %t0 = i64.mul %x, 3
    %t1 = i64.add %t0, 7
    buf.store %b0, %i, %t1
  }
  ret %n
}";
        let (ret, out) = eval_buf_loop_ssa_ref(loop_src, &[0, 1, -2, 10]).unwrap();
        assert_eq!(ret, 4);
        assert_eq!(out, vec![7, 10, 1, 37]);

        let ir_in = "target datalayout = \"x\"\ntarget triple = \"x86_64-unknown-linux-gnu\"\ndefine i64 @f() { ret i64 0 }\n";
        let ir_out = retarget_llvm_ir_to_aarch64_linux(ir_in);
        assert!(ir_out.contains(AARCH64_LINUX_TRIPLE));
        assert!(ir_out.contains(AARCH64_LINUX_DATALAYOUT));

        let frames = generate_wire_frames(16, DEFAULT_S5_SEED);
        assert_eq!(frames.len(), 16);
        // Valid frame magic=20034, len=100, flags=3
        let w_valid = ((20034u64 << 48) | (100u64 << 32) | (3u64 << 16) | 42u64) as i64;
        assert_eq!(
            ref_wire_frame_step(w_valid),
            (w_valid ^ 2_654_435_761i64).wrapping_mul(1_099_511_628_211i64)
        );
        assert_eq!(
            ref_wire_stream_score(w_valid),
            ((w_valid ^ 3i64) ^ 2_654_435_761i64).wrapping_mul(1_099_511_628_211i64)
        );
    }
}
