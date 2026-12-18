//! Sprint 16 Wave S6 (`noble-rwkv1b5-qualify-s6`):
//! Independent Spec-Oracle Fix + Reversed-Subtraction Regression + Live GB10
//! `noble-lang @ d44de366` (`GPU-HW-34/36/42B`) Complete 24-Layer RWKV Inference
//! Through Noble's Specialized PTX Backend (`BF16 mma.sync` Tensor Core Reproducible
//! Interleaved Benchmark, Diverse Distinct Batch Lanes `16/16` & `64/64`, `1,024`-Step
//! Common-Prefix State Drift, and Hardened `verify-elf` Exec-Section + Theorem-Name
//! Binding).
//!
//! 100% Pure Rust + CUDA (ZERO Python in inference or training):
//! - Default-off (`--enable-experiment` required).
//! - `campaign_alpha_spent = 0.0`, `optimizer_updates = 0`, `teacher_calls = 0`.
//! - `python_in_inference_or_training = false`, `noble_repo_writes = 0`.
//! - Strictly read-only invocation of archived `noble-stepper` and `noble-gpu-lower`
//!   binaries from `noble-lang @ d44de366`.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::CString;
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
use crate::noble_rwkv1b5_selfhost_s5::{
    ELF_NOTE_OWNER, ELF_NOTE_TYPE_CERT, LlvmNativeCompiler, RWKV7_A_LORA_DIM, RWKV7_C_DIM,
    RWKV7_FFN_DIM, RWKV7_G_LORA_DIM, RWKV7_HEAD_DIM, RWKV7_MASK_WORDS, RWKV7_N_HEADS,
    RWKV7_NUM_LAYERS, RWKV7_V_LORA_DIM, RWKV7_VOCAB_SIZE, RWKV7_W_LORA_DIM,
    combine_ssa_llvm_ir_aarch64, eval_buf_loop_ssa_ref, eval_scalar_ssa_ref, generate_wire_frames,
    ref_wire_frame_step,
};
use crate::rwkv_mega_swarm::contains_forbidden_host_token;

#[cfg(feature = "cuda")]
use std::ffi::CStr;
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

pub const WAVE_S6_FORMAT: &str = "rwkv-clm-wave-s6-noble-qualify/1";
pub const DEFAULT_S6_OUT_PATH: &str = "data/evidence/wave_s6_noble_qualify.json";
pub const DEFAULT_S6_NOBLE_COMMIT: &str = "d44de366";
pub const DEFAULT_S6_SEED: u64 = 20_261_130_006;
pub const DEFAULT_S6_GPU_WALL_CAP_SECS: f64 = 1_650.0;
pub const DEFAULT_S6_HARD_GPU_CAP_SECS: f64 = 1_800.0;
pub const DEFAULT_S6_BENCH_REPEATS: usize = 5;
pub const DEFAULT_S6_BENCH_STEPS: usize = 128;
pub const DEFAULT_S6_DRIFT_STEPS: usize = 1_024;
pub const DEFAULT_S6_LANE_DECODE_STEPS: usize = 16;

pub const EXPECTED_LEAN_NOALIAS_THEOREM: &str = "NobleAffineNoAlias.bufPairKernel_noalias_sound";
pub const ELF_CERT_SCHEMA_V1: &str = "noble-ffi-cert/v1";
pub const ELF_RECEIPT_KIND_V1: &str = "integrity_receipt";
pub const ELF_TEXT_DOMAIN_V1: &str = "noble-elf-text/v1";
pub const ELF_SECTION_DOMAIN_V1: &str = "noble-elf-section/v1";
pub const ELF_EXEC_SECTIONS_DOMAIN_V1: &str = "noble-elf-exec-sections/v1";

pub const EXEC_RELEVANT_SECTIONS: &[&str] = &[
    ".text",
    ".rodata",
    ".plt",
    ".plt.got",
    ".plt.sec",
    ".rela.dyn",
    ".rela.plt",
    ".init",
    ".fini",
    ".init_array",
    ".fini_array",
    ".got",
    ".got.plt",
    ".data.rel.ro",
    ".eh_frame",
    ".eh_frame_hdr",
];

/// Exact buggy Wave S5 `affine_mix_3` output that reversed subtraction (`%c - %t1` instead of `%t1 - %c`).
pub const BUGGY_AFFINE_MIX_3_SSA: &str = "\
fn affine_mix_3(%a: i64, %b: i64, %c: i64) -> i64 {
  %t0 = i64.mul %a, 5
  %t1 = i64.add %t0, %b
  %out = i64.sub %c, %t1
  ret %out
}
";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NobleRwkv1b5QualifyS6Config {
    pub enabled: bool,
    pub pre_gpu_only: bool,
    pub require_cuda: bool,
    pub out_path: PathBuf,
    pub noble_stepper_bin: Option<PathBuf>,
    pub noble_gpu_lower_bin: Option<PathBuf>,
    pub libllvm_path: Option<PathBuf>,
    pub rwkv7_dir: Option<PathBuf>,
    pub seed: u64,
    pub bench_repeats: usize,
    pub bench_steps: usize,
    pub drift_steps: usize,
    pub gpu_wall_cap_secs: f64,
    pub noble_commit: String,
    pub rsilab_commit: String,
}

impl Default for NobleRwkv1b5QualifyS6Config {
    fn default() -> Self {
        Self {
            enabled: false,
            pre_gpu_only: false,
            require_cuda: false,
            out_path: PathBuf::from(DEFAULT_S6_OUT_PATH),
            noble_stepper_bin: None,
            noble_gpu_lower_bin: None,
            libllvm_path: None,
            rwkv7_dir: None,
            seed: DEFAULT_S6_SEED,
            bench_repeats: DEFAULT_S6_BENCH_REPEATS,
            bench_steps: DEFAULT_S6_BENCH_STEPS,
            drift_steps: DEFAULT_S6_DRIFT_STEPS,
            gpu_wall_cap_secs: DEFAULT_S6_GPU_WALL_CAP_SECS,
            noble_commit: DEFAULT_S6_NOBLE_COMMIT.to_string(),
            rsilab_commit: "unpinned".to_string(),
        }
    }
}

pub fn disabled_report() -> Value {
    sort_json_value(&json!({
        "format": WAVE_S6_FORMAT,
        "status": "disabled_default_off",
        "enabled": false,
        "regime": "spec_oracle_and_24l_noble_ptx_tensor_core_qualification",
        "campaign_alpha_spent": 0.0,
        "alpha_spent": 0.0,
        "optimizer_updates": 0,
        "teacher_calls": 0,
        "python_in_inference_or_training": false,
        "noble_repo_writes": 0,
        "writes_to_noble_repo": 0,
        "gpu_wall_secs": 0.0,
        "noble_commit": DEFAULT_S6_NOBLE_COMMIT,
    }))
}

pub fn assert_writable_s6_evidence_path(path: &Path, label: &str) -> Result<()> {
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
            bail!("Wave S6 firewall refused writing {label} to protected path `{lower}`");
        }
    }
    Ok(())
}

pub fn assert_no_s6_host_leaks(report: &Value) -> Result<()> {
    assert_no_host_local_paths(report)?;
    let serialized = serde_json::to_string(report)?;
    if let Some(tok) = contains_forbidden_host_token(&serialized) {
        bail!("Wave S6 leak firewall detected forbidden host/LAN/Tailscale token `{tok}`");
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
            bail!("Wave S6 leak firewall blocked forbidden token `{pat}` in evidence JSON");
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Utility Helpers (TempDir, Hashing, Subprocess, Tool Discovery, Dynamic dlopen)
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

fn blake3_domain(domain: &str, payload: &[u8]) -> String {
    let mut h = blake3::Hasher::new();
    h.update(domain.as_bytes());
    h.update(&[0u8]);
    h.update(payload);
    h.finalize().to_hex().to_string()
}

fn blake3_str(s: &str) -> String {
    blake3::hash(s.as_bytes()).to_hex().to_string()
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

// ---------------------------------------------------------------------------
// Statistical Timing Helpers (Mean, Median, Std, 95% Student-t CI)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TimingStats {
    pub n: usize,
    pub mean: f64,
    pub median: f64,
    pub std: f64,
    pub ci95_low: f64,
    pub ci95_high: f64,
    pub min: f64,
    pub max: f64,
    pub samples: Vec<f64>,
}

fn student_t_975(df: usize) -> f64 {
    // Two-sided 95% CI (alpha/2 = 0.025) Student-t critical values
    match df {
        0 => 0.0,
        1 => 12.706_204_736,
        2 => 4.302_652_730,
        3 => 3.182_446_305,
        4 => 2.776_445_105,
        5 => 2.570_581_836,
        6 => 2.446_911_851,
        7 => 2.364_624_252,
        8 => 2.306_004_135,
        9 => 2.262_157_163,
        10 => 2.228_138_852,
        11..=15 => 2.160_368_656,
        16..=29 => 2.063_898_562,
        _ => 1.959_963_985,
    }
}

pub fn summarize_timing_samples(samples: &[f64]) -> TimingStats {
    let n = samples.len();
    if n == 0 {
        return TimingStats {
            n: 0,
            mean: 0.0,
            median: 0.0,
            std: 0.0,
            ci95_low: 0.0,
            ci95_high: 0.0,
            min: 0.0,
            max: 0.0,
            samples: Vec::new(),
        };
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let mean = samples.iter().sum::<f64>() / (n as f64);
    let median = if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    };
    let std = if n > 1 {
        let var = samples
            .iter()
            .map(|&x| {
                let d = x - mean;
                d * d
            })
            .sum::<f64>()
            / ((n - 1) as f64);
        var.sqrt()
    } else {
        0.0
    };
    let half_w = if n > 1 {
        student_t_975(n - 1) * std / (n as f64).sqrt()
    } else {
        0.0
    };
    TimingStats {
        n,
        mean,
        median,
        std,
        ci95_low: mean - half_w,
        ci95_high: mean + half_w,
        min: sorted[0],
        max: sorted[n - 1],
        samples: samples.to_vec(),
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RoutingVerdict {
    pub b1_verified_tasks_per_sec_ratio: f64,
    pub b1_raw_decode_ratio: f64,
    pub b1_route_to_noble: bool,
    pub b16_verified_tasks_per_sec_ratio: f64,
    pub b16_raw_decode_ratio: f64,
    pub b16_replace_swarm_cuda: bool,
    pub b64_mma_raw_decode_ratio: f64,
    pub b64_replace_swarm_cuda: bool,
    pub recommendation: String,
}

pub fn evaluate_routing_verdict(
    b1_verified_ratio: f64,
    b1_raw_ratio: f64,
    b16_verified_ratio: f64,
    b16_raw_ratio: f64,
    b64_mma_raw_ratio: f64,
) -> RoutingVerdict {
    let b1_route = b1_verified_ratio >= 1.05;
    let b16_replace = b16_verified_ratio >= 0.95 && b16_raw_ratio >= 0.95;
    let b64_replace = b64_mma_raw_ratio >= 0.95;
    let recommendation = match (b1_route, b16_replace, b64_replace) {
        (true, true, true) => {
            "Route B=1 and bulk B=16/64 to Noble specialized PTX backend (all routing bars cleared)."
        }
        (true, false, true) => {
            "Route B=1 (verified tasks/s >= +5%) and B=64 (MMA >= 95% swarm-cuda) to Noble PTX; keep B=16 on swarm-cuda."
        }
        (true, false, false) => {
            "Route B=1 to Noble specialized PTX backend (>= +5% verified tasks/s); keep bulk B=16 and B=64 on swarm-cuda."
        }
        (false, false, true) => {
            "Keep B=1 and B=16 on swarm-cuda; B=64 MMA cleared >= 95% raw decode bar."
        }
        (false, true, true) => {
            "Keep B=1 on swarm-cuda; bulk B=16 and B=64 cleared >= 95% bar on Noble PTX."
        }
        (false, true, false) => {
            "Keep B=1 and B=64 on swarm-cuda; B=16 cleared >= 95% bar."
        }
        (true, true, false) => {
            "Route B=1 and B=16 to Noble PTX; keep B=64 on swarm-cuda."
        }
        (false, false, false) => {
            "Keep swarm-cuda as default across B=1, B=16, and B=64; Noble specialized PTX backend remains experimental opt-in."
        }
    }
    .to_string();
    RoutingVerdict {
        b1_verified_tasks_per_sec_ratio: b1_verified_ratio,
        b1_raw_decode_ratio: b1_raw_ratio,
        b1_route_to_noble: b1_route,
        b16_verified_tasks_per_sec_ratio: b16_verified_ratio,
        b16_raw_decode_ratio: b16_raw_ratio,
        b16_replace_swarm_cuda: b16_replace,
        b64_mma_raw_decode_ratio: b64_mma_raw_ratio,
        b64_replace_swarm_cuda: b64_replace,
        recommendation,
    }
}

// ---------------------------------------------------------------------------
// Part 1: Independent Rust Spec Oracles, Reversed-Subtraction Regression,
//         and 16 Diverse Arithmetic / Buffer SSA-MASK-01 Tasks
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
pub enum TaskSpecOracle {
    Scalar2(fn(i64, i64) -> i64),
    Scalar3(fn(i64, i64, i64) -> i64),
    BufLoop(fn(i64, i64) -> i64),
}

pub struct S6SsaTask {
    pub id: &'static str,
    pub fn_name: &'static str,
    pub kind: &'static str,
    pub params: Vec<(&'static str, &'static str)>,
    pub return_ty: &'static str,
    pub iterate_idx: Option<&'static str>,
    pub grammar_vocab: Vec<&'static str>,
    pub fn_header: &'static str,
    pub prompt: &'static str,
    pub spec_desc: &'static str,
    pub oracle: TaskSpecOracle,
    pub canonical_ssa: &'static str,
}

fn spec_rwkv_poly(a: i64, b: i64) -> i64 {
    a.wrapping_add(b.wrapping_mul(26)).wrapping_mul(65536)
}

fn spec_affine_mix_3(a: i64, b: i64, c: i64) -> i64 {
    a.wrapping_mul(5).wrapping_add(b).wrapping_sub(c)
}

fn spec_linear_sub_2(a: i64, b: i64) -> i64 {
    a.wrapping_mul(7).wrapping_sub(b).wrapping_add(19)
}

fn spec_weighted_sum_3(a: i64, b: i64, c: i64) -> i64 {
    a.wrapping_mul(3).wrapping_add(b).wrapping_add(c)
}

fn spec_xor_affine_2(a: i64, b: i64) -> i64 {
    (a.wrapping_mul(11) ^ b).wrapping_add(29)
}

fn spec_mask_mix_2(a: i64, b: i64) -> i64 {
    (a & 255).wrapping_add(b).wrapping_mul(17)
}

fn spec_or_add_sub_3(a: i64, b: i64, c: i64) -> i64 {
    (a | 15).wrapping_add(b).wrapping_sub(c)
}

fn spec_diff_prod_3(a: i64, b: i64, c: i64) -> i64 {
    a.wrapping_sub(b).wrapping_mul(13).wrapping_add(c)
}

fn spec_rwkv_buf_scale(x: i64, _i: i64) -> i64 {
    x.wrapping_mul(3).wrapping_add(7)
}

fn spec_buf_shift_mix(x: i64, _i: i64) -> i64 {
    x.wrapping_mul(9).wrapping_sub(13)
}

fn spec_buf_add_mul(x: i64, _i: i64) -> i64 {
    x.wrapping_add(11).wrapping_mul(5)
}

fn spec_buf_sub_mul(x: i64, _i: i64) -> i64 {
    x.wrapping_sub(4).wrapping_mul(6)
}

fn spec_buf_xor_add(x: i64, _i: i64) -> i64 {
    (x ^ 255).wrapping_add(17)
}

fn spec_buf_and_mul(x: i64, _i: i64) -> i64 {
    (x & 1023).wrapping_mul(19)
}

fn spec_buf_idx_add(x: i64, i: i64) -> i64 {
    x.wrapping_mul(2).wrapping_add(i)
}

fn spec_buf_idx_sub(x: i64, i: i64) -> i64 {
    x.wrapping_add(15).wrapping_sub(i)
}

pub fn build_s6_16_tasks() -> Vec<S6SsaTask> {
    vec![
        S6SsaTask {
            id: "rwkv_poly",
            fn_name: "rwkv_poly",
            kind: "scalar2",
            params: vec![("%a", "i64"), ("%b", "i64")],
            return_ty: "i64",
            iterate_idx: None,
            grammar_vocab: vec![
                "%t0", "%t1", "%out", "%a", "%b", "=", "i64.mul", "i64.add", "i64.sub",
                "f64.add", "buf.load", "buf.store", "26", "65536", "ret", "<EOS>",
            ],
            fn_header: "fn rwkv_poly(%a: i64, %b: i64) -> i64 {\n",
            prompt: "Task: Implement rwkv_poly(%a: i64, %b: i64) -> i64 in noble-ssa/0 SSA form.\n\
                     Steps: %t0 = i64.mul %b, 26; %t1 = i64.add %a, %t0; %out = i64.mul %t1, 65536; ret %out.\n\
                     fn rwkv_poly(%a: i64, %b: i64) -> i64 {\n",
            spec_desc: "(a + b * 26) * 65536",
            oracle: TaskSpecOracle::Scalar2(spec_rwkv_poly),
            canonical_ssa: "fn rwkv_poly(%a: i64, %b: i64) -> i64 {\n  %t0 = i64.mul %b, 26\n  %t1 = i64.add %a, %t0\n  %out = i64.mul %t1, 65536\n  ret %out\n}\n",
        },
        S6SsaTask {
            id: "affine_mix_3",
            fn_name: "affine_mix_3",
            kind: "scalar3_noncomm_sub",
            params: vec![("%a", "i64"), ("%b", "i64"), ("%c", "i64")],
            return_ty: "i64",
            iterate_idx: None,
            grammar_vocab: vec![
                "%t0", "%t1", "%out", "%a", "%b", "%c", "=", "i64.mul", "i64.add", "i64.sub",
                "f64.add", "buf.load", "buf.store", "5", "11", "ret", "<EOS>",
            ],
            fn_header: "fn affine_mix_3(%a: i64, %b: i64, %c: i64) -> i64 {\n",
            prompt: "Task: Implement affine_mix_3(%a: i64, %b: i64, %c: i64) -> i64 in noble-ssa/0 SSA form.\n\
                     Steps: %t0 = i64.mul %a, 5; %t1 = i64.add %t0, %b; %out = i64.sub %t1, %c; ret %out.\n\
                     fn affine_mix_3(%a: i64, %b: i64, %c: i64) -> i64 {\n",
            spec_desc: "(5 * a + b) - c",
            oracle: TaskSpecOracle::Scalar3(spec_affine_mix_3),
            canonical_ssa: "fn affine_mix_3(%a: i64, %b: i64, %c: i64) -> i64 {\n  %t0 = i64.mul %a, 5\n  %t1 = i64.add %t0, %b\n  %out = i64.sub %t1, %c\n  ret %out\n}\n",
        },
        S6SsaTask {
            id: "linear_sub_2",
            fn_name: "linear_sub_2",
            kind: "scalar2_noncomm_sub",
            params: vec![("%a", "i64"), ("%b", "i64")],
            return_ty: "i64",
            iterate_idx: None,
            grammar_vocab: vec![
                "%t0", "%t1", "%out", "%a", "%b", "=", "i64.mul", "i64.add", "i64.sub",
                "f64.add", "buf.load", "buf.store", "7", "19", "ret", "<EOS>",
            ],
            fn_header: "fn linear_sub_2(%a: i64, %b: i64) -> i64 {\n",
            prompt: "Task: Implement linear_sub_2(%a: i64, %b: i64) -> i64 in noble-ssa/0 SSA form.\n\
                     Steps: %t0 = i64.mul %a, 7; %t1 = i64.sub %t0, %b; %out = i64.add %t1, 19; ret %out.\n\
                     fn linear_sub_2(%a: i64, %b: i64) -> i64 {\n",
            spec_desc: "(7 * a - b) + 19",
            oracle: TaskSpecOracle::Scalar2(spec_linear_sub_2),
            canonical_ssa: "fn linear_sub_2(%a: i64, %b: i64) -> i64 {\n  %t0 = i64.mul %a, 7\n  %t1 = i64.sub %t0, %b\n  %out = i64.add %t1, 19\n  ret %out\n}\n",
        },
        S6SsaTask {
            id: "weighted_sum_3",
            fn_name: "weighted_sum_3",
            kind: "scalar3",
            params: vec![("%a", "i64"), ("%b", "i64"), ("%c", "i64")],
            return_ty: "i64",
            iterate_idx: None,
            grammar_vocab: vec![
                "%t0", "%t1", "%out", "%a", "%b", "%c", "=", "i64.mul", "i64.add", "i64.sub",
                "f64.add", "buf.load", "buf.store", "3", "8", "ret", "<EOS>",
            ],
            fn_header: "fn weighted_sum_3(%a: i64, %b: i64, %c: i64) -> i64 {\n",
            prompt: "Task: Implement weighted_sum_3(%a: i64, %b: i64, %c: i64) -> i64 in noble-ssa/0 SSA form.\n\
                     Steps: %t0 = i64.mul %a, 3; %t1 = i64.add %t0, %b; %out = i64.add %t1, %c; ret %out.\n\
                     fn weighted_sum_3(%a: i64, %b: i64, %c: i64) -> i64 {\n",
            spec_desc: "3 * a + b + c",
            oracle: TaskSpecOracle::Scalar3(spec_weighted_sum_3),
            canonical_ssa: "fn weighted_sum_3(%a: i64, %b: i64, %c: i64) -> i64 {\n  %t0 = i64.mul %a, 3\n  %t1 = i64.add %t0, %b\n  %out = i64.add %t1, %c\n  ret %out\n}\n",
        },
        S6SsaTask {
            id: "xor_affine_2",
            fn_name: "xor_affine_2",
            kind: "scalar2_bitwise",
            params: vec![("%a", "i64"), ("%b", "i64")],
            return_ty: "i64",
            iterate_idx: None,
            grammar_vocab: vec![
                "%t0", "%t1", "%out", "%a", "%b", "=", "i64.mul", "i64.xor", "i64.add", "i64.sub",
                "f64.add", "buf.load", "buf.store", "11", "29", "ret", "<EOS>",
            ],
            fn_header: "fn xor_affine_2(%a: i64, %b: i64) -> i64 {\n",
            prompt: "Task: Implement xor_affine_2(%a: i64, %b: i64) -> i64 in noble-ssa/0 SSA form.\n\
                     Steps: %t0 = i64.mul %a, 11; %t1 = i64.xor %t0, %b; %out = i64.add %t1, 29; ret %out.\n\
                     fn xor_affine_2(%a: i64, %b: i64) -> i64 {\n",
            spec_desc: "((11 * a) ^ b) + 29",
            oracle: TaskSpecOracle::Scalar2(spec_xor_affine_2),
            canonical_ssa: "fn xor_affine_2(%a: i64, %b: i64) -> i64 {\n  %t0 = i64.mul %a, 11\n  %t1 = i64.xor %t0, %b\n  %out = i64.add %t1, 29\n  ret %out\n}\n",
        },
        S6SsaTask {
            id: "mask_mix_2",
            fn_name: "mask_mix_2",
            kind: "scalar2_bitwise",
            params: vec![("%a", "i64"), ("%b", "i64")],
            return_ty: "i64",
            iterate_idx: None,
            grammar_vocab: vec![
                "%t0", "%t1", "%out", "%a", "%b", "=", "i64.and", "i64.add", "i64.mul", "i64.sub",
                "f64.add", "buf.load", "buf.store", "255", "17", "ret", "<EOS>",
            ],
            fn_header: "fn mask_mix_2(%a: i64, %b: i64) -> i64 {\n",
            prompt: "Task: Implement mask_mix_2(%a: i64, %b: i64) -> i64 in noble-ssa/0 SSA form.\n\
                     Steps: %t0 = i64.and %a, 255; %t1 = i64.add %t0, %b; %out = i64.mul %t1, 17; ret %out.\n\
                     fn mask_mix_2(%a: i64, %b: i64) -> i64 {\n",
            spec_desc: "((a & 255) + b) * 17",
            oracle: TaskSpecOracle::Scalar2(spec_mask_mix_2),
            canonical_ssa: "fn mask_mix_2(%a: i64, %b: i64) -> i64 {\n  %t0 = i64.and %a, 255\n  %t1 = i64.add %t0, %b\n  %out = i64.mul %t1, 17\n  ret %out\n}\n",
        },
        S6SsaTask {
            id: "or_add_sub_3",
            fn_name: "or_add_sub_3",
            kind: "scalar3_bitwise_sub",
            params: vec![("%a", "i64"), ("%b", "i64"), ("%c", "i64")],
            return_ty: "i64",
            iterate_idx: None,
            grammar_vocab: vec![
                "%t0", "%t1", "%out", "%a", "%b", "%c", "=", "i64.or", "i64.add", "i64.sub",
                "i64.mul", "f64.add", "buf.load", "buf.store", "15", "ret", "<EOS>",
            ],
            fn_header: "fn or_add_sub_3(%a: i64, %b: i64, %c: i64) -> i64 {\n",
            prompt: "Task: Implement or_add_sub_3(%a: i64, %b: i64, %c: i64) -> i64 in noble-ssa/0 SSA form.\n\
                     Steps: %t0 = i64.or %a, 15; %t1 = i64.add %t0, %b; %out = i64.sub %t1, %c; ret %out.\n\
                     fn or_add_sub_3(%a: i64, %b: i64, %c: i64) -> i64 {\n",
            spec_desc: "((a | 15) + b) - c",
            oracle: TaskSpecOracle::Scalar3(spec_or_add_sub_3),
            canonical_ssa: "fn or_add_sub_3(%a: i64, %b: i64, %c: i64) -> i64 {\n  %t0 = i64.or %a, 15\n  %t1 = i64.add %t0, %b\n  %out = i64.sub %t1, %c\n  ret %out\n}\n",
        },
        S6SsaTask {
            id: "diff_prod_3",
            fn_name: "diff_prod_3",
            kind: "scalar3_noncomm_sub",
            params: vec![("%a", "i64"), ("%b", "i64"), ("%c", "i64")],
            return_ty: "i64",
            iterate_idx: None,
            grammar_vocab: vec![
                "%t0", "%t1", "%out", "%a", "%b", "%c", "=", "i64.sub", "i64.mul", "i64.add",
                "f64.add", "buf.load", "buf.store", "13", "ret", "<EOS>",
            ],
            fn_header: "fn diff_prod_3(%a: i64, %b: i64, %c: i64) -> i64 {\n",
            prompt: "Task: Implement diff_prod_3(%a: i64, %b: i64, %c: i64) -> i64 in noble-ssa/0 SSA form.\n\
                     Steps: %t0 = i64.sub %a, %b; %t1 = i64.mul %t0, 13; %out = i64.add %t1, %c; ret %out.\n\
                     fn diff_prod_3(%a: i64, %b: i64, %c: i64) -> i64 {\n",
            spec_desc: "(a - b) * 13 + c",
            oracle: TaskSpecOracle::Scalar3(spec_diff_prod_3),
            canonical_ssa: "fn diff_prod_3(%a: i64, %b: i64, %c: i64) -> i64 {\n  %t0 = i64.sub %a, %b\n  %t1 = i64.mul %t0, 13\n  %out = i64.add %t1, %c\n  ret %out\n}\n",
        },
        S6SsaTask {
            id: "rwkv_buf_scale",
            fn_name: "rwkv_buf_scale",
            kind: "buf_loop",
            params: vec![("%b0", "buffer"), ("%n", "i64")],
            return_ty: "i64",
            iterate_idx: Some("%i"),
            grammar_vocab: vec![
                "%x", "%t0", "%t1", "%b0", "%n", "%i", "=", "buf.load", "buf.store",
                "i64.mul", "i64.add", "i64.sub", "f64.add", "3", "7", "ret", "<EOS>",
            ],
            fn_header: "fn rwkv_buf_scale(buf %b0, %n: i64) -> i64 {\n  iterate %n (%i) {\n",
            prompt: "Task: Complete the loop body of rwkv_buf_scale(buf %b0, %n: i64) -> i64 in noble-ssa/0 SSA form.\n\
                     Steps: %x = buf.load %b0, %i; %t0 = i64.mul %x, 3; %t1 = i64.add %t0, 7; buf.store %b0, %i, %t1; ret %n.\n\
                     fn rwkv_buf_scale(buf %b0, %n: i64) -> i64 {\n  iterate %n (%i) {\n",
            spec_desc: "b0[i] = x * 3 + 7; ret n",
            oracle: TaskSpecOracle::BufLoop(spec_rwkv_buf_scale),
            canonical_ssa: "fn rwkv_buf_scale(buf %b0, %n: i64) -> i64 {\n  iterate %n (%i) {\n    %x = buf.load %b0, %i\n    %t0 = i64.mul %x, 3\n    %t1 = i64.add %t0, 7\n    buf.store %b0, %i, %t1\n  }\n  ret %n\n}\n",
        },
        S6SsaTask {
            id: "buf_shift_mix",
            fn_name: "buf_shift_mix",
            kind: "buf_loop_noncomm_sub",
            params: vec![("%b0", "buffer"), ("%n", "i64")],
            return_ty: "i64",
            iterate_idx: Some("%i"),
            grammar_vocab: vec![
                "%x", "%t0", "%t1", "%b0", "%n", "%i", "=", "buf.load", "buf.store",
                "i64.mul", "i64.add", "i64.sub", "f64.add", "9", "13", "ret", "<EOS>",
            ],
            fn_header: "fn buf_shift_mix(buf %b0, %n: i64) -> i64 {\n  iterate %n (%i) {\n",
            prompt: "Task: Complete the loop body of buf_shift_mix(buf %b0, %n: i64) -> i64 in noble-ssa/0 SSA form.\n\
                     Steps: %x = buf.load %b0, %i; %t0 = i64.mul %x, 9; %t1 = i64.sub %t0, 13; buf.store %b0, %i, %t1; ret %n.\n\
                     fn buf_shift_mix(buf %b0, %n: i64) -> i64 {\n  iterate %n (%i) {\n",
            spec_desc: "b0[i] = x * 9 - 13; ret n",
            oracle: TaskSpecOracle::BufLoop(spec_buf_shift_mix),
            canonical_ssa: "fn buf_shift_mix(buf %b0, %n: i64) -> i64 {\n  iterate %n (%i) {\n    %x = buf.load %b0, %i\n    %t0 = i64.mul %x, 9\n    %t1 = i64.sub %t0, 13\n    buf.store %b0, %i, %t1\n  }\n  ret %n\n}\n",
        },
        S6SsaTask {
            id: "buf_add_mul",
            fn_name: "buf_add_mul",
            kind: "buf_loop",
            params: vec![("%b0", "buffer"), ("%n", "i64")],
            return_ty: "i64",
            iterate_idx: Some("%i"),
            grammar_vocab: vec![
                "%x", "%t0", "%t1", "%b0", "%n", "%i", "=", "buf.load", "buf.store",
                "i64.add", "i64.mul", "i64.sub", "f64.add", "11", "5", "ret", "<EOS>",
            ],
            fn_header: "fn buf_add_mul(buf %b0, %n: i64) -> i64 {\n  iterate %n (%i) {\n",
            prompt: "Task: Complete the loop body of buf_add_mul(buf %b0, %n: i64) -> i64 in noble-ssa/0 SSA form.\n\
                     Steps: %x = buf.load %b0, %i; %t0 = i64.add %x, 11; %t1 = i64.mul %t0, 5; buf.store %b0, %i, %t1; ret %n.\n\
                     fn buf_add_mul(buf %b0, %n: i64) -> i64 {\n  iterate %n (%i) {\n",
            spec_desc: "b0[i] = (x + 11) * 5; ret n",
            oracle: TaskSpecOracle::BufLoop(spec_buf_add_mul),
            canonical_ssa: "fn buf_add_mul(buf %b0, %n: i64) -> i64 {\n  iterate %n (%i) {\n    %x = buf.load %b0, %i\n    %t0 = i64.add %x, 11\n    %t1 = i64.mul %t0, 5\n    buf.store %b0, %i, %t1\n  }\n  ret %n\n}\n",
        },
        S6SsaTask {
            id: "buf_sub_mul",
            fn_name: "buf_sub_mul",
            kind: "buf_loop_noncomm_sub",
            params: vec![("%b0", "buffer"), ("%n", "i64")],
            return_ty: "i64",
            iterate_idx: Some("%i"),
            grammar_vocab: vec![
                "%x", "%t0", "%t1", "%b0", "%n", "%i", "=", "buf.load", "buf.store",
                "i64.sub", "i64.mul", "i64.add", "f64.add", "4", "6", "ret", "<EOS>",
            ],
            fn_header: "fn buf_sub_mul(buf %b0, %n: i64) -> i64 {\n  iterate %n (%i) {\n",
            prompt: "Task: Complete the loop body of buf_sub_mul(buf %b0, %n: i64) -> i64 in noble-ssa/0 SSA form.\n\
                     Steps: %x = buf.load %b0, %i; %t0 = i64.sub %x, 4; %t1 = i64.mul %t0, 6; buf.store %b0, %i, %t1; ret %n.\n\
                     fn buf_sub_mul(buf %b0, %n: i64) -> i64 {\n  iterate %n (%i) {\n",
            spec_desc: "b0[i] = (x - 4) * 6; ret n",
            oracle: TaskSpecOracle::BufLoop(spec_buf_sub_mul),
            canonical_ssa: "fn buf_sub_mul(buf %b0, %n: i64) -> i64 {\n  iterate %n (%i) {\n    %x = buf.load %b0, %i\n    %t0 = i64.sub %x, 4\n    %t1 = i64.mul %t0, 6\n    buf.store %b0, %i, %t1\n  }\n  ret %n\n}\n",
        },
        S6SsaTask {
            id: "buf_xor_add",
            fn_name: "buf_xor_add",
            kind: "buf_loop_bitwise",
            params: vec![("%b0", "buffer"), ("%n", "i64")],
            return_ty: "i64",
            iterate_idx: Some("%i"),
            grammar_vocab: vec![
                "%x", "%t0", "%t1", "%b0", "%n", "%i", "=", "buf.load", "buf.store",
                "i64.xor", "i64.add", "i64.sub", "f64.add", "255", "17", "ret", "<EOS>",
            ],
            fn_header: "fn buf_xor_add(buf %b0, %n: i64) -> i64 {\n  iterate %n (%i) {\n",
            prompt: "Task: Complete the loop body of buf_xor_add(buf %b0, %n: i64) -> i64 in noble-ssa/0 SSA form.\n\
                     Steps: %x = buf.load %b0, %i; %t0 = i64.xor %x, 255; %t1 = i64.add %t0, 17; buf.store %b0, %i, %t1; ret %n.\n\
                     fn buf_xor_add(buf %b0, %n: i64) -> i64 {\n  iterate %n (%i) {\n",
            spec_desc: "b0[i] = (x ^ 255) + 17; ret n",
            oracle: TaskSpecOracle::BufLoop(spec_buf_xor_add),
            canonical_ssa: "fn buf_xor_add(buf %b0, %n: i64) -> i64 {\n  iterate %n (%i) {\n    %x = buf.load %b0, %i\n    %t0 = i64.xor %x, 255\n    %t1 = i64.add %t0, 17\n    buf.store %b0, %i, %t1\n  }\n  ret %n\n}\n",
        },
        S6SsaTask {
            id: "buf_and_mul",
            fn_name: "buf_and_mul",
            kind: "buf_loop_bitwise",
            params: vec![("%b0", "buffer"), ("%n", "i64")],
            return_ty: "i64",
            iterate_idx: Some("%i"),
            grammar_vocab: vec![
                "%x", "%t0", "%t1", "%b0", "%n", "%i", "=", "buf.load", "buf.store",
                "i64.and", "i64.mul", "i64.add", "f64.add", "1023", "19", "ret", "<EOS>",
            ],
            fn_header: "fn buf_and_mul(buf %b0, %n: i64) -> i64 {\n  iterate %n (%i) {\n",
            prompt: "Task: Complete the loop body of buf_and_mul(buf %b0, %n: i64) -> i64 in noble-ssa/0 SSA form.\n\
                     Steps: %x = buf.load %b0, %i; %t0 = i64.and %x, 1023; %t1 = i64.mul %t0, 19; buf.store %b0, %i, %t1; ret %n.\n\
                     fn buf_and_mul(buf %b0, %n: i64) -> i64 {\n  iterate %n (%i) {\n",
            spec_desc: "b0[i] = (x & 1023) * 19; ret n",
            oracle: TaskSpecOracle::BufLoop(spec_buf_and_mul),
            canonical_ssa: "fn buf_and_mul(buf %b0, %n: i64) -> i64 {\n  iterate %n (%i) {\n    %x = buf.load %b0, %i\n    %t0 = i64.and %x, 1023\n    %t1 = i64.mul %t0, 19\n    buf.store %b0, %i, %t1\n  }\n  ret %n\n}\n",
        },
        S6SsaTask {
            id: "buf_idx_add",
            fn_name: "buf_idx_add",
            kind: "buf_loop_idx",
            params: vec![("%b0", "buffer"), ("%n", "i64")],
            return_ty: "i64",
            iterate_idx: Some("%i"),
            grammar_vocab: vec![
                "%x", "%t0", "%t1", "%b0", "%n", "%i", "=", "buf.load", "buf.store",
                "i64.mul", "i64.add", "i64.sub", "f64.add", "2", "ret", "<EOS>",
            ],
            fn_header: "fn buf_idx_add(buf %b0, %n: i64) -> i64 {\n  iterate %n (%i) {\n",
            prompt: "Task: Complete the loop body of buf_idx_add(buf %b0, %n: i64) -> i64 in noble-ssa/0 SSA form.\n\
                     Steps: %x = buf.load %b0, %i; %t0 = i64.mul %x, 2; %t1 = i64.add %t0, %i; buf.store %b0, %i, %t1; ret %n.\n\
                     fn buf_idx_add(buf %b0, %n: i64) -> i64 {\n  iterate %n (%i) {\n",
            spec_desc: "b0[i] = x * 2 + i; ret n",
            oracle: TaskSpecOracle::BufLoop(spec_buf_idx_add),
            canonical_ssa: "fn buf_idx_add(buf %b0, %n: i64) -> i64 {\n  iterate %n (%i) {\n    %x = buf.load %b0, %i\n    %t0 = i64.mul %x, 2\n    %t1 = i64.add %t0, %i\n    buf.store %b0, %i, %t1\n  }\n  ret %n\n}\n",
        },
        S6SsaTask {
            id: "buf_idx_sub",
            fn_name: "buf_idx_sub",
            kind: "buf_loop_idx_noncomm_sub",
            params: vec![("%b0", "buffer"), ("%n", "i64")],
            return_ty: "i64",
            iterate_idx: Some("%i"),
            grammar_vocab: vec![
                "%x", "%t0", "%t1", "%b0", "%n", "%i", "=", "buf.load", "buf.store",
                "i64.add", "i64.sub", "i64.mul", "f64.add", "15", "ret", "<EOS>",
            ],
            fn_header: "fn buf_idx_sub(buf %b0, %n: i64) -> i64 {\n  iterate %n (%i) {\n",
            prompt: "Task: Complete the loop body of buf_idx_sub(buf %b0, %n: i64) -> i64 in noble-ssa/0 SSA form.\n\
                     Steps: %x = buf.load %b0, %i; %t0 = i64.add %x, 15; %t1 = i64.sub %t0, %i; buf.store %b0, %i, %t1; ret %n.\n\
                     fn buf_idx_sub(buf %b0, %n: i64) -> i64 {\n  iterate %n (%i) {\n",
            spec_desc: "b0[i] = (x + 15) - i; ret n",
            oracle: TaskSpecOracle::BufLoop(spec_buf_idx_sub),
            canonical_ssa: "fn buf_idx_sub(buf %b0, %n: i64) -> i64 {\n  iterate %n (%i) {\n    %x = buf.load %b0, %i\n    %t0 = i64.add %x, 15\n    %t1 = i64.sub %t0, %i\n    buf.store %b0, %i, %t1\n  }\n  ret %n\n}\n",
        },
    ]
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SeparatedSsaEvalResult {
    pub syntax_type_valid: bool,
    pub compiler_interpreter_parity: bool,
    pub compiler_interpreter_matches: usize,
    pub spec_oracle_correct: bool,
    pub spec_oracle_matches: usize,
    pub vectors_tested: usize,
    pub alpha_normalized_blake3: Option<String>,
    pub arm64_obj_bytes: Option<usize>,
    pub syntax_error: Option<String>,
    pub spec_oracle_first_counterexample: Option<Value>,
}

/// Evaluates an SSA program against ALL THREE strictly separated metrics:
/// 1. `syntax_type_valid` (`noble-gpu-lower lower-noble-ssa` + affine + llvm audit),
/// 2. `compiler_interpreter_parity` (native ARM64 O3 compiled `.so` vs interpreter of generated SSA),
/// 3. `spec_oracle_correct` (native ARM64 O3 compiled `.so` vs independent Rust ground-truth spec oracle).
pub fn evaluate_ssa_program_separated(
    ssa_source: &str,
    fn_name: &str,
    oracle: TaskSpecOracle,
    lower_bin: &Path,
    llvm: &LlvmNativeCompiler,
    gcc_bin: &Path,
    work_dir: &Path,
    tag: &str,
    seed: u64,
) -> Result<SeparatedSsaEvalResult> {
    let vectors_tested = 1_024usize;
    let (lrc, lart) = invoke_json_tool(
        lower_bin,
        &json!({ "mode": "lower-noble-ssa", "ssa_source": ssa_source }),
    )?;
    let affine_ok = lart["affine_cert"]["proven_disjoint_buffers"].as_bool() == Some(true);
    let audit_ok = lart["llvm_audit"]["passed"].as_bool() == Some(true);
    if lrc != 0 || !affine_ok || !audit_ok {
        return Ok(SeparatedSsaEvalResult {
            syntax_type_valid: false,
            compiler_interpreter_parity: false,
            compiler_interpreter_matches: 0,
            spec_oracle_correct: false,
            spec_oracle_matches: 0,
            vectors_tested,
            alpha_normalized_blake3: None,
            arm64_obj_bytes: None,
            syntax_error: Some(
                lart["error"]
                    .as_str()
                    .unwrap_or("lower_or_audit_failed")
                    .chars()
                    .take(200)
                    .collect(),
            ),
            spec_oracle_first_counterexample: None,
        });
    }

    let ir = lart["llvm_x86_64_ir"]
        .as_str()
        .ok_or_else(|| anyhow::anyhow!("missing llvm_x86_64_ir for `{tag}`"))?;
    let obj_bytes = llvm.compile_ir_to_aarch64_obj(ir, true)?;
    let obj_path = work_dir.join(format!("{tag}.o"));
    let so_path = work_dir.join(format!("lib{tag}.so"));
    fs::write(&obj_path, &obj_bytes)?;
    let (src_rc, _, serr) = run_cmd_capture(
        gcc_bin,
        &[
            "-shared",
            obj_path.to_str().unwrap_or_default(),
            "-o",
            so_path.to_str().unwrap_or_default(),
        ],
        None,
    )?;
    if src_rc != 0 {
        bail!("ARM64 .so link failed for `{tag}`: {serr}");
    }

    let c_so = CString::new(so_path.to_string_lossy().as_ref())?;
    let lh = unsafe { dlopen(c_so.as_ptr(), RTLD_NOW) };
    if lh.is_null() {
        bail!("dlopen failed for `{tag}`");
    }

    let mut interp_matches = 0usize;
    let mut spec_matches = 0usize;
    let mut first_ce: Option<Value> = None;

    match oracle {
        TaskSpecOracle::Scalar2(spec_fn) => {
            type Fn2 = unsafe extern "C" fn(i64, i64) -> i64;
            let f: Fn2 = unsafe { resolve_sym(lh, fn_name)? };
            let mut s = seed ^ 0x1337_u64;
            for idx in 0..vectors_tested {
                let (a, b) = if idx == 0 {
                    (1i64, 2i64)
                } else {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    ((s as i64) >> 16, ((s.rotate_left(19)) as i64) >> 16)
                };
                let got = unsafe { f(a, b) };
                let interp_exp = eval_scalar_ssa_ref(ssa_source, &[("%a", a), ("%b", b)])?;
                let spec_exp = spec_fn(a, b);
                if got == interp_exp {
                    interp_matches += 1;
                }
                if got == spec_exp {
                    spec_matches += 1;
                } else if first_ce.is_none() {
                    first_ce = Some(json!({
                        "inputs": { "a": a, "b": b },
                        "got_arm64": got,
                        "expected_spec": spec_exp,
                        "generated_ssa_interp": interp_exp,
                    }));
                }
            }
        }
        TaskSpecOracle::Scalar3(spec_fn) => {
            type Fn3 = unsafe extern "C" fn(i64, i64, i64) -> i64;
            let f: Fn3 = unsafe { resolve_sym(lh, fn_name)? };
            let mut s = seed ^ 0x1337_u64;
            for idx in 0..vectors_tested {
                let (a, b, c) = if idx == 0 {
                    (1i64, 2i64, 3i64)
                } else {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    (
                        (s as i64) >> 16,
                        ((s.rotate_left(19)) as i64) >> 16,
                        ((s.rotate_left(37)) as i64) >> 16,
                    )
                };
                let got = unsafe { f(a, b, c) };
                let interp_exp =
                    eval_scalar_ssa_ref(ssa_source, &[("%a", a), ("%b", b), ("%c", c)])?;
                let spec_exp = spec_fn(a, b, c);
                if got == interp_exp {
                    interp_matches += 1;
                }
                if got == spec_exp {
                    spec_matches += 1;
                } else if first_ce.is_none() {
                    first_ce = Some(json!({
                        "inputs": { "a": a, "b": b, "c": c },
                        "got_arm64": got,
                        "expected_spec": spec_exp,
                        "generated_ssa_interp": interp_exp,
                    }));
                }
            }
        }
        TaskSpecOracle::BufLoop(spec_fn) => {
            type BufFn = unsafe extern "C" fn(*mut i64, i64) -> i64;
            let f: BufFn = unsafe { resolve_sym(lh, fn_name)? };
            let mut init_buf = Vec::with_capacity(vectors_tested);
            let mut s = seed ^ 0xbeef_u64;
            for idx in 0..vectors_tested {
                if idx == 0 {
                    init_buf.push(7i64);
                } else {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    init_buf.push((s as i64) >> 16);
                }
            }
            let (interp_ret, interp_buf) = eval_buf_loop_ssa_ref(ssa_source, &init_buf)?;
            let mut got_buf = init_buf.clone();
            let got_ret = unsafe { f(got_buf.as_mut_ptr(), got_buf.len() as i64) };
            let exp_ret = vectors_tested as i64;
            for (idx, (&x0, (&g, &ie))) in init_buf
                .iter()
                .zip(got_buf.iter().zip(interp_buf.iter()))
                .enumerate()
            {
                let se = spec_fn(x0, idx as i64);
                if g == ie && got_ret == interp_ret {
                    interp_matches += 1;
                }
                if g == se && got_ret == exp_ret {
                    spec_matches += 1;
                } else if first_ce.is_none() {
                    first_ce = Some(json!({
                        "index": idx,
                        "input_x": x0,
                        "got_arm64_elem": g,
                        "expected_spec_elem": se,
                        "got_ret": got_ret,
                        "expected_ret": exp_ret,
                    }));
                }
            }
        }
    }

    unsafe { dlclose(lh) };

    Ok(SeparatedSsaEvalResult {
        syntax_type_valid: true,
        compiler_interpreter_parity: interp_matches == vectors_tested,
        compiler_interpreter_matches: interp_matches,
        spec_oracle_correct: spec_matches == vectors_tested,
        spec_oracle_matches: spec_matches,
        vectors_tested,
        alpha_normalized_blake3: lart["alpha_normalized_blake3"].as_str().map(String::from),
        arm64_obj_bytes: Some(obj_bytes.len()),
        syntax_error: None,
        spec_oracle_first_counterexample: first_ce,
    })
}

/// Runs the mandatory live ARM64 `reversed_subtraction_regression` proving that Wave S5's exact
/// buggy `affine_mix_3` (`i64.sub %c, %t1`) PASSES `syntax_type_valid` and
/// `compiler_interpreter_parity` (`1024/1024`) while FAILING `spec_oracle_correct`
/// (`a=1, b=2, c=3 -> got -4, expected 4`).
pub fn run_live_reversed_subtraction_regression(
    lower_bin: &Path,
    llvm: &LlvmNativeCompiler,
    gcc_bin: &Path,
    seed: u64,
) -> Result<Value> {
    let tmp = TempDirGuard::new("wave_s6_revsub_reg")?;
    let eval = evaluate_ssa_program_separated(
        BUGGY_AFFINE_MIX_3_SSA,
        "affine_mix_3",
        TaskSpecOracle::Scalar3(spec_affine_mix_3),
        lower_bin,
        llvm,
        gcc_bin,
        tmp.path(),
        "buggy_affine_mix_3",
        seed,
    )?;
    let interp_spot = eval_scalar_ssa_ref(
        BUGGY_AFFINE_MIX_3_SSA,
        &[("%a", 1), ("%b", 2), ("%c", 3)],
    )?;
    let spec_spot = spec_affine_mix_3(1, 2, 3);
    let regression_caught_bug = eval.syntax_type_valid
        && eval.compiler_interpreter_parity
        && !eval.spec_oracle_correct
        && interp_spot == -4
        && spec_spot == 4;
    if !regression_caught_bug {
        bail!(
            "reversed_subtraction_regression failed invariant: syntax={}, parity={}, spec={}, spot=({interp_spot} vs {spec_spot})",
            eval.syntax_type_valid,
            eval.compiler_interpreter_parity,
            eval.spec_oracle_correct
        );
    }
    Ok(json!({
        "task_id": "affine_mix_3_buggy_wave_s5_regression",
        "spec_formula": "(5 * a + b) - c",
        "buggy_generated_ssa": BUGGY_AFFINE_MIX_3_SSA.trim(),
        "syntax_type_valid": eval.syntax_type_valid,
        "compiler_interpreter_parity": eval.compiler_interpreter_parity,
        "compiler_interpreter_matches": eval.compiler_interpreter_matches,
        "spec_oracle_correct": eval.spec_oracle_correct,
        "spec_oracle_matches": eval.spec_oracle_matches,
        "vectors_tested": eval.vectors_tested,
        "spot_check_a1_b2_c3": {
            "a": 1,
            "b": 2,
            "c": 3,
            "got": interp_spot,
            "expected": spec_spot,
            "passed": interp_spot == spec_spot,
        },
        "first_counterexample": eval.spec_oracle_first_counterexample,
        "regression_caught_bug": regression_caught_bug,
    }))
}

// ---------------------------------------------------------------------------
// Part 2: Hardened `GPU-HW-36/42B` `verify-elf` Exec-Section & Theorem-Name Binding
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct ElfSectionDigestS6 {
    pub size: u64,
    pub blake3: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct NobleFfiCertPayloadS6 {
    pub schema: String,
    pub receipt_kind: String,
    pub lib_name: String,
    pub functions: Vec<String>,
    pub text_blake3: String,
    pub text_size_bytes: u64,
    pub exec_sections: BTreeMap<String, ElfSectionDigestS6>,
    pub exec_sections_blake3: String,
    pub alpha_blake3: String,
    pub affine_proven_disjoint: bool,
    pub llvm_audit_passed: bool,
    pub alive2_scope: String,
    pub alive2_outcome: String,
    pub alive2_per_function: BTreeMap<String, String>,
    pub alive2_verified_functions: Vec<String>,
    pub alive2_skipped_loop_functions: Vec<String>,
    pub lean_theorem: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub struct NobleFfiCertS6 {
    pub schema: String,
    pub receipt_kind: String,
    pub lib_name: String,
    pub functions: Vec<String>,
    pub text_blake3: String,
    pub text_size_bytes: u64,
    pub exec_sections: BTreeMap<String, ElfSectionDigestS6>,
    pub exec_sections_blake3: String,
    pub alpha_blake3: String,
    pub affine_proven_disjoint: bool,
    pub llvm_audit_passed: bool,
    pub alive2_scope: String,
    pub alive2_outcome: String,
    pub alive2_per_function: BTreeMap<String, String>,
    pub alive2_verified_functions: Vec<String>,
    pub alive2_skipped_loop_functions: Vec<String>,
    pub lean_theorem: String,
    pub cert_blake3: String,
}

impl NobleFfiCertS6 {
    pub fn compute_cert_blake3(&self) -> Result<String> {
        let payload = NobleFfiCertPayloadS6 {
            schema: self.schema.clone(),
            receipt_kind: self.receipt_kind.clone(),
            lib_name: self.lib_name.clone(),
            functions: self.functions.clone(),
            text_blake3: self.text_blake3.clone(),
            text_size_bytes: self.text_size_bytes,
            exec_sections: self.exec_sections.clone(),
            exec_sections_blake3: self.exec_sections_blake3.clone(),
            alpha_blake3: self.alpha_blake3.clone(),
            affine_proven_disjoint: self.affine_proven_disjoint,
            llvm_audit_passed: self.llvm_audit_passed,
            alive2_scope: self.alive2_scope.clone(),
            alive2_outcome: self.alive2_outcome.clone(),
            alive2_per_function: self.alive2_per_function.clone(),
            alive2_verified_functions: self.alive2_verified_functions.clone(),
            alive2_skipped_loop_functions: self.alive2_skipped_loop_functions.clone(),
            lean_theorem: self.lean_theorem.clone(),
        };
        let canonical = serde_json::to_string(&payload)?;
        Ok(blake3_domain("noble-ffi-cert/v1", canonical.as_bytes()))
    }
}

#[derive(Clone, Debug)]
pub struct Elf64SectionSpan {
    pub name: String,
    pub sh_type: u32,
    pub sh_offset: usize,
    pub sh_size: usize,
}

pub fn is_exec_relevant_section(name: &str) -> bool {
    EXEC_RELEVANT_SECTIONS.contains(&name)
        || name.starts_with(".rodata.")
        || name.starts_with(".text.")
        || name.starts_with(".rela.text")
        || name.starts_with(".rela.rodata")
}

pub fn hash_elf_section_bytes(section_name: &str, data: &[u8]) -> String {
    if section_name == ".text" {
        blake3_domain(ELF_TEXT_DOMAIN_V1, data)
    } else {
        let domain = format!("{ELF_SECTION_DOMAIN_V1}:{section_name}");
        blake3_domain(&domain, data)
    }
}

pub fn parse_elf64_section_spans(bytes: &[u8]) -> Result<Vec<Elf64SectionSpan>> {
    if bytes.len() < 64 || &bytes[0..4] != b"\x7fELF" || bytes[4] != 2 || bytes[5] != 1 {
        bail!("invalid ELF64 little-endian header");
    }
    let u16_le = |off: usize| -> Result<u16> {
        let s = bytes.get(off..off + 2).ok_or_else(|| anyhow::anyhow!("EOF u16"))?;
        Ok(u16::from_le_bytes([s[0], s[1]]))
    };
    let u32_le = |off: usize| -> Result<u32> {
        let s = bytes.get(off..off + 4).ok_or_else(|| anyhow::anyhow!("EOF u32"))?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    };
    let u64_le = |off: usize| -> Result<u64> {
        let s = bytes.get(off..off + 8).ok_or_else(|| anyhow::anyhow!("EOF u64"))?;
        Ok(u64::from_le_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    };

    let shoff = usize::try_from(u64_le(40)?)?;
    let shentsize = u16_le(58)? as usize;
    let shnum_raw = u16_le(60)?;
    let shstrndx_raw = u16_le(62)?;
    if shoff == 0 || shentsize < 64 {
        bail!("missing ELF64 section header table");
    }
    let shnum = if shnum_raw == 0 {
        usize::try_from(u64_le(shoff + 32)?)?
    } else {
        shnum_raw as usize
    };
    let shstrndx = if shstrndx_raw == 0xffff {
        u32_le(shoff + 44)? as usize
    } else {
        shstrndx_raw as usize
    };
    if shstrndx >= shnum {
        bail!("invalid shstrndx");
    }
    let shstr_hdr = shoff + shstrndx * shentsize;
    let shstr_off = usize::try_from(u64_le(shstr_hdr + 24)?)?;
    let shstr_sz = usize::try_from(u64_le(shstr_hdr + 32)?)?;
    let shstrtab = bytes
        .get(shstr_off..shstr_off + shstr_sz)
        .ok_or_else(|| anyhow::anyhow!("truncated .shstrtab"))?;

    let mut out = Vec::with_capacity(shnum);
    for idx in 0..shnum {
        let base = shoff + idx * shentsize;
        let sh_name = u32_le(base)? as usize;
        let sh_type = u32_le(base + 4)?;
        let sh_offset = usize::try_from(u64_le(base + 24)?)?;
        let sh_size = usize::try_from(u64_le(base + 32)?)?;
        let name = shstrtab
            .get(sh_name..)
            .and_then(|tail| tail.iter().position(|&b| b == 0).map(|n| &tail[..n]))
            .and_then(|s| std::str::from_utf8(s).ok())
            .unwrap_or("")
            .to_string();
        out.push(Elf64SectionSpan {
            name,
            sh_type,
            sh_offset,
            sh_size,
        });
    }
    Ok(out)
}

pub fn collect_exec_sections_from_elf(
    bytes: &[u8],
) -> Result<(String, u64, BTreeMap<String, ElfSectionDigestS6>, String)> {
    let spans = parse_elf64_section_spans(bytes)?;
    let mut map: BTreeMap<String, ElfSectionDigestS6> = BTreeMap::new();
    let mut text_info: Option<(String, u64)> = None;
    for sp in &spans {
        if sp.sh_type == 8 || !is_exec_relevant_section(&sp.name) {
            continue;
        }
        let data = bytes
            .get(sp.sh_offset..sp.sh_offset + sp.sh_size)
            .ok_or_else(|| anyhow::anyhow!("section `{}` exceeds ELF bounds", sp.name))?;
        let digest = hash_elf_section_bytes(&sp.name, data);
        if sp.name == ".text" {
            text_info = Some((digest.clone(), data.len() as u64));
        }
        map.insert(
            sp.name.clone(),
            ElfSectionDigestS6 {
                size: data.len() as u64,
                blake3: digest,
            },
        );
    }
    let (text_b3, text_sz) =
        text_info.ok_or_else(|| anyhow::anyhow!("ELF missing `.text` section"))?;
    let canonical = serde_json::to_string(&map)?;
    let combined = blake3_domain(ELF_EXEC_SECTIONS_DOMAIN_V1, canonical.as_bytes());
    Ok((text_b3, text_sz, map, combined))
}

fn render_aarch64_elf_note_cert_asm(cert_json: &str) -> Result<String> {
    if cert_json
        .bytes()
        .any(|b| b == 0 || b == b'\n' || b == b'\r')
    {
        bail!("cert JSON must be compact single-line UTF-8 without NUL bytes");
    }
    let escaped = cert_json.replace('\\', "\\\\").replace('"', "\\\"");
    Ok(format!(
        "/* Auto-generated AArch64 ELF .note.noble.cert metadata + exec-section integrity receipt */\n\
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

const WIRE_FRAME_BUF_STEP_SSA: &str = r#"fn wire_frame_step_buf(buf %in_frame, buf %out_tag) -> i64 {
  %w = buf.load %in_frame, 0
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
  buf.store %out_tag, 0, %tag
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

/// Hardened verifier wrapper over `noble-gpu-lower verify-elf`:
/// checks BOTH (a) parsed `certificate.lean_theorem` equals `expected_theorem` (NOT ignored!),
/// AND (b) executable section digest (`exec_sections_blake3` + `text_blake3`) binds directly to
/// the loaded ELF bytes on disk before `dlopen` is allowed.
pub fn check_verify_elf_hardened_binding(
    verify_report: &Value,
    loaded_elf_bytes: &[u8],
    expected_theorem: &str,
) -> std::result::Result<(), (String, String)> {
    if verify_report["verified"].as_bool() != Some(true) {
        let code = verify_report["code"]
            .as_str()
            .unwrap_or("E_VERIFY_ELF_FAILED")
            .to_string();
        let err = verify_report["error"]
            .as_str()
            .unwrap_or("verify-elf rejected ELF")
            .to_string();
        return Err((code, err));
    }
    let parsed_theorem = verify_report["certificate"]["lean_theorem"]
        .as_str()
        .unwrap_or("");
    if parsed_theorem != expected_theorem {
        return Err((
            "E_THEOREM_MISMATCH".to_string(),
            format!(
                "parsed certificate.lean_theorem `{parsed_theorem}` != expected proposition `{expected_theorem}`"
            ),
        ));
    }
    let (indep_text_b3, _indep_text_sz, indep_sections, indep_exec_b3) =
        collect_exec_sections_from_elf(loaded_elf_bytes)
            .map_err(|e| ("E_ELF_PARSE".to_string(), e.to_string()))?;
    let rep_text_b3 = verify_report["text_blake3"].as_str().unwrap_or("");
    let rep_exec_b3 = verify_report["exec_sections_blake3"].as_str().unwrap_or("");
    if rep_text_b3 != indep_text_b3 || rep_exec_b3 != indep_exec_b3 {
        return Err((
            "E_EXEC_BINDING_MISMATCH".to_string(),
            format!(
                "verify-elf digest ({rep_exec_b3}) does not match loaded ELF bytes ({indep_exec_b3})"
            ),
        ));
    }
    if indep_sections.is_empty() || !indep_sections.contains_key(".text") {
        return Err((
            "E_EXEC_SECTIONS_EMPTY".to_string(),
            "no executable sections bound in ELF".to_string(),
        ));
    }
    Ok(())
}

fn build_fixed_point_signed_arm64_so(
    gcc_bin: &Path,
    obj_path: &Path,
    out_dir: &Path,
    stem: &str,
    lib_name: &str,
    functions: &[String],
    alpha_blake3: &str,
    lean_theorem: &str,
) -> Result<(PathBuf, NobleFfiCertS6, usize)> {
    let note_s_path = out_dir.join(format!("{stem}_note.s"));
    let note_o_path = out_dir.join(format!("{stem}_note.o"));
    let so_path = out_dir.join(format!("lib{stem}.so"));

    let mut alive2_per_fn = BTreeMap::new();
    alive2_per_fn.insert(
        "wire_frame_step_buf".to_string(),
        "skipped_noalias_attr".to_string(),
    );
    alive2_per_fn.insert(
        "wire_frame_validate_batch".to_string(),
        "skipped_loop".to_string(),
    );

    let mut text_b3 = "0".repeat(64);
    let mut text_sz = 0u64;
    let mut exec_sections: BTreeMap<String, ElfSectionDigestS6> = BTreeMap::new();
    exec_sections.insert(
        ".text".to_string(),
        ElfSectionDigestS6 {
            size: 0,
            blake3: "0".repeat(64),
        },
    );
    let mut exec_b3 = "0".repeat(64);

    let mut final_cert: Option<NobleFfiCertS6> = None;
    let mut passes_used = 0usize;

    for pass in 1..=5 {
        passes_used = pass;
        let mut cert = NobleFfiCertS6 {
            schema: ELF_CERT_SCHEMA_V1.to_string(),
            receipt_kind: ELF_RECEIPT_KIND_V1.to_string(),
            lib_name: lib_name.to_string(),
            functions: functions.to_vec(),
            text_blake3: text_b3.clone(),
            text_size_bytes: text_sz,
            exec_sections: exec_sections.clone(),
            exec_sections_blake3: exec_b3.clone(),
            alpha_blake3: alpha_blake3.to_string(),
            affine_proven_disjoint: true,
            llvm_audit_passed: true,
            alive2_scope: "none".to_string(),
            alive2_outcome: "skipped_unverified".to_string(),
            alive2_per_function: alive2_per_fn.clone(),
            alive2_verified_functions: Vec::new(),
            alive2_skipped_loop_functions: vec!["wire_frame_validate_batch".to_string()],
            lean_theorem: lean_theorem.to_string(),
            cert_blake3: String::new(),
        };
        cert.cert_blake3 = cert.compute_cert_blake3()?;
        let cert_json = serde_json::to_string(&cert)?;
        let note_asm = render_aarch64_elf_note_cert_asm(&cert_json)?;
        fs::write(&note_s_path, &note_asm)?;
        let (nrc, _, nerr) = run_cmd_capture(
            gcc_bin,
            &[
                "-c",
                note_s_path.to_str().unwrap_or_default(),
                "-o",
                note_o_path.to_str().unwrap_or_default(),
            ],
            None,
        )?;
        if nrc != 0 {
            bail!("failed assembling AArch64 .note.noble.cert: {nerr}");
        }
        let (lrc, _, lerr) = run_cmd_capture(
            gcc_bin,
            &[
                "-shared",
                "-o",
                so_path.to_str().unwrap_or_default(),
                obj_path.to_str().unwrap_or_default(),
                note_o_path.to_str().unwrap_or_default(),
            ],
            None,
        )?;
        if lrc != 0 {
            bail!("failed linking {stem}.so: {lerr}");
        }
        let so_bytes = fs::read(&so_path)?;
        let (cur_text_b3, cur_text_sz, cur_exec_secs, cur_exec_b3) =
            collect_exec_sections_from_elf(&so_bytes)?;
        if cur_text_b3 == text_b3
            && cur_text_sz == text_sz
            && cur_exec_secs == exec_sections
            && cur_exec_b3 == exec_b3
        {
            final_cert = Some(cert);
            break;
        }
        text_b3 = cur_text_b3;
        text_sz = cur_text_sz;
        exec_sections = cur_exec_secs;
        exec_b3 = cur_exec_b3;
    }

    let cert = final_cert
        .ok_or_else(|| anyhow::anyhow!("ELF exec-section receipt did not reach fixed point"))?;
    Ok((so_path, cert, passes_used))
}

fn invoke_noble_verify_elf(
    lower_bin: &Path,
    so_path: &Path,
    expected_cert: Option<&str>,
    expected_exec_hash: Option<&str>,
) -> Result<(i32, Value)> {
    let mut args: Vec<String> = vec![
        "verify-elf".to_string(),
        so_path.to_string_lossy().into_owned(),
    ];
    if let Some(c) = expected_cert {
        args.push("--expected-cert".to_string());
        args.push(c.to_string());
    }
    if let Some(e) = expected_exec_hash {
        args.push("--expected-exec-hash".to_string());
        args.push(e.to_string());
    }
    let arg_refs: Vec<&str> = args.iter().map(String::as_str).collect();
    let (rc, stdout, stderr) = run_cmd_capture(lower_bin, &arg_refs, None)?;
    let out_str = String::from_utf8_lossy(&stdout).trim().to_string();
    let parsed: Value = serde_json::from_str(&out_str).unwrap_or_else(|_| {
        json!({
            "status": "parse_error",
            "verified": false,
            "code": "E_PARSE",
            "error": stderr.chars().take(300).collect::<String>(),
        })
    });
    Ok((rc, parsed))
}

pub fn run_part2_hardened_verify_elf(
    lower_bin: &Path,
    llvm: &LlvmNativeCompiler,
    seed: u64,
) -> Result<Value> {
    let gcc_bin = find_tool_in_path_or_store("gcc", &["gcc-wrapper-"])
        .ok_or_else(|| anyhow::anyhow!("gcc not found for Part 2 ARM64 ELF linking"))?;
    let tmp = TempDirGuard::new("wave_s6_verify_elf")?;
    let out_dir = tmp.path();

    // 1. Lower both functions via `noble-gpu-lower` (`lower-noble-ssa`)
    let (rc_step, art_step) = invoke_json_tool(
        lower_bin,
        &json!({ "mode": "lower-noble-ssa", "ssa_source": WIRE_FRAME_BUF_STEP_SSA }),
    )?;
    if rc_step != 0 {
        bail!("lower-noble-ssa failed for wire_frame_step_buf: {art_step}");
    }
    let (rc_batch, art_batch) = invoke_json_tool(
        lower_bin,
        &json!({ "mode": "lower-noble-ssa", "ssa_source": WIRE_FRAME_BATCH_SSA }),
    )?;
    if rc_batch != 0 {
        bail!("lower-noble-ssa failed for wire_frame_validate_batch: {art_batch}");
    }
    let alpha_step = art_step["alpha_normalized_blake3"]
        .as_str()
        .unwrap_or_default();
    let alpha_batch = art_batch["alpha_normalized_blake3"]
        .as_str()
        .unwrap_or_default();
    let module_alpha = blake3_domain(
        "noble-ssa-module-alpha/v1",
        format!("wire_frame_step_buf:{alpha_step}|wire_frame_validate_batch:{alpha_batch}")
            .as_bytes(),
    );

    let combined_ir = combine_ssa_llvm_ir_aarch64(
        "noble_wire_s6",
        &module_alpha,
        &[
            (
                "wire_frame_step_buf",
                art_step["llvm_x86_64_ir"]
                    .as_str()
                    .ok_or_else(|| anyhow::anyhow!("missing wire_frame_step_buf IR"))?,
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
    let obj_path = out_dir.join("noble_wire_s6.o");
    fs::write(&obj_path, &pic_obj_bytes)?;

    let fn_names = vec![
        "wire_frame_step_buf".to_string(),
        "wire_frame_validate_batch".to_string(),
    ];

    // 2. Build valid ARM64 `.so` with full ELF exec-section integrity receipt in `.note.noble.cert`
    let (so_path, cert, fixed_point_passes) = build_fixed_point_signed_arm64_so(
        &gcc_bin,
        &obj_path,
        out_dir,
        "noble_wire_s6",
        "noble_wire_s6",
        &fn_names,
        &module_alpha,
        EXPECTED_LEAN_NOALIAS_THEOREM,
    )?;
    let so_bytes = fs::read(&so_path)?;
    let so_blake3 = blake3::hash(&so_bytes).to_hex().to_string();

    // 3. Invoke `noble-gpu-lower verify-elf` with BOTH `--expected-cert` and `--expected-exec-hash`
    let (v_rc, v_rep) = invoke_noble_verify_elf(
        lower_bin,
        &so_path,
        Some(&cert.cert_blake3),
        Some(&cert.exec_sections_blake3),
    )?;
    if v_rc != 0 {
        bail!("noble-gpu-lower verify-elf rejected valid ARM64 .so: {v_rep}");
    }
    check_verify_elf_hardened_binding(&v_rep, &so_bytes, EXPECTED_LEAN_NOALIAS_THEOREM)
        .map_err(|(c, m)| anyhow::anyhow!("hardened ELF binding check failed ({c}): {m}"))?;

    // 4. Live ARM64 FFI execution AFTER hardened verification passes!
    let c_so_path = CString::new(so_path.to_string_lossy().as_ref())?;
    let lib_h = unsafe { dlopen(c_so_path.as_ptr(), RTLD_NOW) };
    if lib_h.is_null() {
        bail!("dlopen(libnoble_wire_s6.so) failed after verify-elf pass");
    }
    type WireBufStepFn = unsafe extern "C" fn(*mut i64, *mut i64) -> i64;
    type WireBatchFn = unsafe extern "C" fn(*mut i64, *mut i64, i64) -> i64;
    let fn_step: WireBufStepFn = unsafe { resolve_sym(lib_h, "wire_frame_step_buf")? };
    let fn_batch: WireBatchFn = unsafe { resolve_sym(lib_h, "wire_frame_validate_batch")? };

    let scalar_vecs = generate_wire_frames(4_096, seed);
    let mut scalar_exact = 0usize;
    let mut in1 = [0i64; 1];
    let mut out1 = [0i64; 1];
    for &w in &scalar_vecs {
        in1[0] = w;
        out1[0] = 0;
        let got = unsafe { fn_step(in1.as_mut_ptr(), out1.as_mut_ptr()) };
        let exp = ref_wire_frame_step(w);
        if got == exp && out1[0] == exp {
            scalar_exact += 1;
        }
    }
    let batch_n = 65_536usize;
    let mut frames_v = generate_wire_frames(batch_n, seed ^ 0x55aa);
    let mut out_tags_v = vec![0i64; batch_n];
    let got_digest =
        unsafe { fn_batch(frames_v.as_mut_ptr(), out_tags_v.as_mut_ptr(), batch_n as i64) };
    unsafe { dlclose(lib_h) };
    let mut exp_digest = 0i64;
    let mut batch_exact = 0usize;
    for (&w, &gt) in frames_v.iter().zip(out_tags_v.iter()) {
        let et = ref_wire_frame_step(w);
        exp_digest ^= et;
        if gt == et {
            batch_exact += 1;
        }
    }
    if scalar_exact != 4_096 || batch_exact != batch_n || got_digest != exp_digest {
        bail!("verified ARM64 FFI execution parity mismatch: scalar={scalar_exact}/4096, batch={batch_exact}/{batch_n}");
    }

    // 5. Three mandatory adversarial tamper controls (3/3 fail-closed rejection required!)
    let spans = parse_elf64_section_spans(&so_bytes)?;
    let text_span = spans
        .iter()
        .find(|s| s.name == ".text")
        .ok_or_else(|| anyhow::anyhow!("missing .text span"))?;
    let note_span = spans
        .iter()
        .find(|s| s.name == ".note.noble.cert")
        .ok_or_else(|| anyhow::anyhow!("missing .note.noble.cert span"))?;

    // Control 1: 1-byte `.text` executable-section flip
    let mut text_tampered_bytes = so_bytes.clone();
    text_tampered_bytes[text_span.sh_offset + (text_span.sh_size / 2)] ^= 0x01;
    let text_tampered_path = out_dir.join("tamper_text.so");
    fs::write(&text_tampered_path, &text_tampered_bytes)?;
    let (c1_rc, c1_rep) = invoke_noble_verify_elf(lower_bin, &text_tampered_path, None, None)?;
    let c1_hardened_err =
        check_verify_elf_hardened_binding(&c1_rep, &text_tampered_bytes, EXPECTED_LEAN_NOALIAS_THEOREM)
            .err();
    let c1_rejected = c1_rc != 0
        && c1_rep["verified"].as_bool() == Some(false)
        && c1_hardened_err.is_some();

    // Bonus check: 1-byte secondary exec-section flip (e.g., `.eh_frame` or `.rodata` if present)
    let secondary_exec_flip = if let Some(sec_sp) = spans.iter().find(|s| {
        s.name != ".text" && s.sh_type != 8 && s.sh_size > 4 && is_exec_relevant_section(&s.name)
    }) {
        let mut sec_bytes = so_bytes.clone();
        sec_bytes[sec_sp.sh_offset] ^= 0x01;
        let sec_path = out_dir.join("tamper_secondary_exec.so");
        fs::write(&sec_path, &sec_bytes)?;
        let (src, srep) = invoke_noble_verify_elf(lower_bin, &sec_path, None, None)?;
        json!({
            "section": sec_sp.name,
            "verify_elf_exit_code": src,
            "verify_elf_code": srep["code"],
            "rejected_fail_closed": src != 0 && srep["verified"].as_bool() == Some(false),
        })
    } else {
        json!({ "tested": false })
    };

    // Control 2: Theorem-name mismatch (self-consistent forged receipt naming wrong Lean proposition!)
    let wrong_theorem = "BogusTheorem.unproven_noalias";
    let (wrong_thm_so, _wrong_cert, _) = build_fixed_point_signed_arm64_so(
        &gcc_bin,
        &obj_path,
        out_dir,
        "tamper_wrong_theorem",
        "noble_wire_s6",
        &fn_names,
        &module_alpha,
        wrong_theorem,
    )?;
    let wrong_thm_bytes = fs::read(&wrong_thm_so)?;
    let (c2_unpinned_rc, c2_unpinned_rep) =
        invoke_noble_verify_elf(lower_bin, &wrong_thm_so, None, None)?;
    let c2_hardened_unpinned_err = check_verify_elf_hardened_binding(
        &c2_unpinned_rep,
        &wrong_thm_bytes,
        EXPECTED_LEAN_NOALIAS_THEOREM,
    )
    .err();
    let (c2_pinned_rc, c2_pinned_rep) = invoke_noble_verify_elf(
        lower_bin,
        &wrong_thm_so,
        Some(&cert.cert_blake3),
        Some(&cert.exec_sections_blake3),
    )?;
    let c2_rejected = c2_hardened_unpinned_err
        .as_ref()
        .map(|(code, _)| code == "E_THEOREM_MISMATCH")
        .unwrap_or(false)
        && c2_pinned_rc != 0
        && c2_pinned_rep["verified"].as_bool() == Some(false);

    // Control 3: 1-byte `.note.noble.cert` metadata flip
    let mut note_tampered_bytes = so_bytes.clone();
    let needle = b"noble_wire_s6";
    let note_slice = &so_bytes[note_span.sh_offset..note_span.sh_offset + note_span.sh_size];
    let rel_pos = note_slice
        .windows(needle.len())
        .position(|w| w == needle)
        .unwrap_or(note_span.sh_size / 2);
    note_tampered_bytes[note_span.sh_offset + rel_pos] ^= 0x20;
    let note_tampered_path = out_dir.join("tamper_note_meta.so");
    fs::write(&note_tampered_path, &note_tampered_bytes)?;
    let (c3_rc, c3_rep) = invoke_noble_verify_elf(lower_bin, &note_tampered_path, None, None)?;
    let c3_hardened_err =
        check_verify_elf_hardened_binding(&c3_rep, &note_tampered_bytes, EXPECTED_LEAN_NOALIAS_THEOREM)
            .err();
    let c3_rejected = c3_rc != 0
        && c3_rep["verified"].as_bool() == Some(false)
        && c3_hardened_err.is_some();

    let controls_passed = [c1_rejected, c2_rejected, c3_rejected]
        .iter()
        .filter(|&&b| b)
        .count();
    if controls_passed != 3 {
        bail!(
            "Part 2 adversarial tamper controls failed: {controls_passed}/3 rejected (c1={c1_rejected}, c2={c2_rejected}, c3={c3_rejected})"
        );
    }

    let exec_section_names: Vec<String> = cert.exec_sections.keys().cloned().collect();
    Ok(json!({
        "milestones": ["GPU-HW-36", "GPU-HW-42B"],
        "receipt_classification": "metadata + exec-section integrity receipt",
        "target_arch": "aarch64-unknown-linux-gnu",
        "lib_name": "noble_wire_s6",
        "functions": fn_names,
        "fixed_point_link_passes": fixed_point_passes,
        "shared_lib_bytes": so_bytes.len(),
        "shared_lib_blake3": so_blake3,
        "valid_elf_verification": {
            "verify_elf_exit_code": v_rc,
            "verified": v_rep["verified"],
            "code": v_rep["code"],
            "receipt_kind": v_rep["receipt_kind"],
            "trust_model": v_rep["trust_model"],
            "external_commitment_checked": v_rep["external_commitment_checked"],
            "expected_lean_theorem": EXPECTED_LEAN_NOALIAS_THEOREM,
            "parsed_lean_theorem": v_rep["certificate"]["lean_theorem"],
            "theorem_name_binding_verified": true,
            "exec_section_digest_binding_verified": true,
            "exec_sections_covered_count": exec_section_names.len(),
            "exec_sections_covered": exec_section_names,
            "text_size_bytes": cert.text_size_bytes,
            "text_blake3": cert.text_blake3,
            "exec_sections_blake3": cert.exec_sections_blake3,
            "cert_blake3": cert.cert_blake3,
            "alive2_scope": cert.alive2_scope,
            "alive2_outcome": cert.alive2_outcome,
        },
        "live_arm64_ffi_post_verify_parity": {
            "scalar_buf_step_exact_matches": scalar_exact,
            "scalar_buf_step_vectors": 4_096,
            "batch_exact_matches": batch_exact,
            "batch_vectors": batch_n,
            "xor_digest_match": got_digest == exp_digest,
        },
        "adversarial_tamper_controls": {
            "passed": controls_passed,
            "total": 3,
            "all_rejected_fail_closed": controls_passed == 3,
            "controls": [
                {
                    "control": "exec_section_1byte_text_flip",
                    "verify_elf_exit_code": c1_rc,
                    "verify_elf_code": c1_rep["code"],
                    "hardened_rejection_code": c1_hardened_err.as_ref().map(|(c, _)| c.as_str()),
                    "rejected_fail_closed": c1_rejected,
                },
                {
                    "control": "theorem_name_mismatch",
                    "forged_theorem": wrong_theorem,
                    "unpinned_verify_elf_exit_code": c2_unpinned_rc,
                    "unpinned_verify_elf_self_consistent": c2_unpinned_rep["verified"],
                    "hardened_theorem_binding_code": c2_hardened_unpinned_err.as_ref().map(|(c, _)| c.as_str()),
                    "pinned_verify_elf_exit_code": c2_pinned_rc,
                    "pinned_verify_elf_code": c2_pinned_rep["code"],
                    "rejected_fail_closed": c2_rejected,
                },
                {
                    "control": "note_cert_metadata_1byte_flip",
                    "verify_elf_exit_code": c3_rc,
                    "verify_elf_code": c3_rep["code"],
                    "hardened_rejection_code": c3_hardened_err.as_ref().map(|(c, _)| c.as_str()),
                    "rejected_fail_closed": c3_rejected,
                },
            ],
            "secondary_exec_section_flip": secondary_exec_flip,
        },
    }))
}

// ---------------------------------------------------------------------------
// Part 4 Inputs: 64 Completely Distinct Prompts + 1,024-Token Stream + 12 Fresh Retention Probes
// ---------------------------------------------------------------------------

pub fn build_64_distinct_lane_prompts() -> Vec<String> {
    let raw: [&str; 64] = [
        "The capital city of France is widely recognized across Europe as",
        "In number theory, a prime number greater than two is always",
        "Newton's second law of motion relates net force directly to mass",
        "A balanced binary search tree maintains logarithmic lookup depth by rotating",
        "Photosynthesis converts solar photon energy into chemical glucose inside plant",
        "The Pacific Ocean spans the largest continuous marine basin on Earth",
        "In Rust systems programming, ownership rules prevent data races at compile",
        "Maxwell's equations unify electricity and magnetism into propagating transverse electromagnetic waves",
        "The Renaissance began in northern Italy during the fourteenth century with",
        "DNA double helices pair adenine exclusively with thymine via two hydrogen",
        "Dijkstra's shortest path algorithm relaxes outgoing graph edges using a priority",
        "Plate tectonics explains continental drift, volcanic arcs, and deep oceanic subduction",
        "Fourier analysis decomposes periodic signals into orthogonal sinusoidal frequency components for",
        "The speed of light in vacuum defines the universal relativistic causal",
        "Mitochondria synthesize adenosine triphosphate through oxidative phosphorylation along their inner folded",
        "Quicksort partitions an unsorted array around a chosen pivot element recursively",
        "Ancient Mesopotamia developed cuneiform clay tablet writing along the Tigris and",
        "Thermodynamics states that isolated system entropy never decreases during spontaneous macroscopic",
        "A hash table achieves amortized constant lookup time when bucket load",
        "Saturn's prominent planetary rings consist primarily of countless orbiting water ice",
        "Enzymes accelerate biochemical reactions by lowering transition state activation energy without",
        "The Magna Carta signed in 1215 constrained royal authority under English",
        "Superconductors exhibit zero electrical resistance and expel internal magnetic flux below",
        "Dynamic programming solves overlapping subproblems once and memoizes intermediate optimal results",
        "Coral reefs harbor extraordinary marine biodiversity despite occupying under one percent",
        "General relativity describes gravitation as spacetime curvature induced by stress energy",
        "Compilers translate high level source code through intermediate representations into native",
        "The Amazon River discharges more freshwater volume into the Atlantic Ocean",
        "Antibiotics selectively inhibit bacterial cell wall synthesis or ribosomal protein translation",
        "Euler's identity connects five fundamental mathematical constants in one compact complex",
        "Volcanic basalt forms when low viscosity mafic lava cools rapidly near",
        "Operating system virtual memory maps process address spaces onto physical RAM",
        "The Silk Road linked East Asian workshops with Mediterranean commercial ports",
        "Quantum entanglement produces correlated measurement outcomes across spatially separated particle pairs",
        "Red black trees enforce color invariants along every root to leaf",
        "Glaciers carve deep U shaped alpine valleys as dense compressed ice",
        "Semiconductor transistors switch electrical current using electric fields across doped silicon",
        "Shakespeare composed tragedies, comedies, and historical dramas for Elizabethan London audiences",
        "Hydroelectric turbines convert gravitational potential energy of impounded reservoir water into",
        "Topological sorting orders vertices of a directed acyclic graph so every",
        "Atmospheric ozone in the stratosphere absorbs harmful ultraviolet solar radiation before",
        "Cryptography relies on computationally hard trapdoor functions and collision resistant hashes",
        "The Printing Press invented by Gutenberg transformed literacy and scholarly publishing",
        "Neurons propagate action potentials along myelinated axons via voltage gated sodium",
        "Matrix multiplication combines linear transformations and dominates modern neural network compute",
        "Tidal forces arise from differential lunar and solar gravitational pull across",
        "Garbage collectors reclaim unreachable heap allocations automatically while tracing live object",
        "Archimedes discovered that buoyant upward force equals the weight of displaced",
        "Tectonic earthquakes release accumulated elastic strain energy along brittle crustal fault",
        "Bloom filters test approximate set membership compactly with zero false negatives",
        "The Industrial Revolution mechanized textile manufacturing using coal fired steam engines",
        "Chlorophyll pigments absorb red and blue wavelengths while reflecting vibrant green",
        "Vector instruction sets process multiple numeric lanes concurrently inside wide SIMD",
        "Mount Everest rises above the Himalayan collision zone between the Indian",
        "Bayes' theorem updates prior probability distributions given newly observed empirical evidence",
        "Laser cavities amplify coherent monochromatic light through stimulated atomic photon emission",
        "Lock free queues coordinate concurrent threads using atomic compare and swap",
        "Deserts receive minimal annual precipitation due to subtropical descending dry air",
        "Kepler's third law links orbital period squared directly to semi major",
        "Relational databases ensure transactional durability and isolation through write ahead logging",
        "Seismic S waves cannot propagate through Earth's liquid iron outer core",
        "Huffman coding assigns shorter binary bitstrings to more frequent input symbols",
        "The Mediterranean Sea connects to the Atlantic Ocean through the narrow",
        "Eigenvalues characterize invariant scaling factors of linear operators acting on vector",
    ];
    raw.iter().map(|s| (*s).to_string()).collect()
}

pub fn build_long_horizon_corpus_text() -> String {
    let paragraphs = [
        "In high-throughput recurrent neural architectures, exact numerical parity between independent GPU kernel backends depends on preserving floating-point reduction order, layer normalization epsilon conventions, and state decay clamping across long token horizons. When a twenty-four-layer state-space or linear-attention model processes hundreds of consecutive tokens, small per-step rounding differences in bfloat16 matrix products can either remain bounded due to contractive decay gates or gradually amplify along deep residual streams.\n\n",
        "To measure real long-horizon drift rather than short sixteen-token windows, qualification harnesses feed a deterministic common prefix of at least one thousand twenty-four tokens through both the specialized PTX backend and the handwritten CUDA reference implementation. At every step, full vocabulary logits are compared for top-one argmax agreement, cosine similarity, and maximum absolute deviation. At logarithmically spaced checkpoints including steps one, sixty-four, two hundred fifty-six, five hundred twelve, and one thousand twenty-four, the full recurrent matrix states across early, middle, and final layers are inspected directly.\n\n",
        "Hardware tensor cores execute matrix multiply-accumulate operations over packed bfloat16 operands with thirty-two-bit floating-point accumulators. Because activation vectors arrive in thirty-two-bit precision from preceding normalization and token-shift kernels, converting activations to bfloat16 prior to tensor-core instruction dispatch introduces a well-characterized half-ULP input quantization step. Measuring whether that quantization preserves exact greedy decoding across diverse independent batch lanes confirms both numerical stability and absence of cross-lane shared-memory contamination.\n\n",
        "Equally critical for automated code synthesis is separating syntactic validity, compiler-to-interpreter parity, and independent specification correctness. Evaluating a compiled native binary solely against an interpreter of the generated program verifies compiler lowering fidelity, yet it cannot catch a semantic mistake in the synthesized algorithm itself, such as reversing the operand order of a non-commutative subtraction. Only an independent ground-truth specification oracle evaluated across deterministic test vectors can establish functional correctness.\n\n",
        "Finally, binary provenance and tamper evidence require binding embedded ELF note metadata directly to the executable sections loaded by the dynamic linker. Verifying both the full set of execution-relevant ELF sections and the exact expected theorem identifier ensures that neither a single-byte code patch, a metadata flip, nor a substituted proposition name can silently pass admission before native execution.\n\n",
        "Across distributed GPU nodes, reproducible benchmarking requires interleaved execution trials with sufficient warmup and step counts so thermal clock shifts or transient memory contention cannot systematically bias one backend over another. Reporting both aggregate tokens per second and per-stream decode latency with sample standard deviations and ninety-five percent confidence intervals enables transparent, disciplined routing decisions grounded in measured end-to-end throughput rather than isolated microbenchmarks.\n\n",
    ];
    let mut out = String::new();
    for round in 0..8 {
        for (idx, p) in paragraphs.iter().enumerate() {
            out.push_str(&format!("[Section {}.{}] {}", round + 1, idx + 1, p));
        }
    }
    out
}

#[cfg(feature = "cuda")]
pub fn build_s6_fresh_12_retention_probes() -> Vec<RetentionProbe> {
    vec![
        RetentionProbe {
            probe_id: "s6_fresh_00".into(),
            split: "s6_fresh_retention".into(),
            prompt: "Compute 14 * 7 + 12.".into(),
            expected_answer: 110,
            reference_completion: "14 * 7 = 98\n98 + 12 = 110\nFinal Answer: 110\n".into(),
        },
        RetentionProbe {
            probe_id: "s6_fresh_01".into(),
            split: "s6_fresh_retention".into(),
            prompt: "A bakery starts with 144 muffins and sells 58. How many muffins remain?".into(),
            expected_answer: 86,
            reference_completion: "144 - 58 = 86\nFinal Answer: 86\n".into(),
        },
        RetentionProbe {
            probe_id: "s6_fresh_02".into(),
            split: "s6_fresh_retention".into(),
            prompt: "Compute (27 + 18) * 4.".into(),
            expected_answer: 180,
            reference_completion: "27 + 18 = 45\n45 * 4 = 180\nFinal Answer: 180\n".into(),
        },
        RetentionProbe {
            probe_id: "s6_fresh_03".into(),
            split: "s6_fresh_retention".into(),
            prompt: "What is 192 / 6 + 19?".into(),
            expected_answer: 51,
            reference_completion: "192 / 6 = 32\n32 + 19 = 51\nFinal Answer: 51\n".into(),
        },
        RetentionProbe {
            probe_id: "s6_fresh_04".into(),
            split: "s6_fresh_retention".into(),
            prompt: "A train travels 65 km per hour for 4 hours. How many km does it travel?".into(),
            expected_answer: 260,
            reference_completion: "65 * 4 = 260\nFinal Answer: 260\n".into(),
        },
        RetentionProbe {
            probe_id: "s6_fresh_05".into(),
            split: "s6_fresh_retention".into(),
            prompt: "Compute 93 - 28 + 15.".into(),
            expected_answer: 80,
            reference_completion: "93 - 28 = 65\n65 + 15 = 80\nFinal Answer: 80\n".into(),
        },
        RetentionProbe {
            probe_id: "s6_fresh_06".into(),
            split: "s6_fresh_retention".into(),
            prompt: "A box holds 12 pencils. How many pencils are in 9 boxes?".into(),
            expected_answer: 108,
            reference_completion: "12 * 9 = 108\nFinal Answer: 108\n".into(),
        },
        RetentionProbe {
            probe_id: "s6_fresh_07".into(),
            split: "s6_fresh_retention".into(),
            prompt: "Compute 250 - 16 * 5.".into(),
            expected_answer: 170,
            reference_completion: "16 * 5 = 80\n250 - 80 = 170\nFinal Answer: 170\n".into(),
        },
        RetentionProbe {
            probe_id: "s6_fresh_08".into(),
            split: "s6_fresh_retention".into(),
            prompt: "What is 144 / 12 + 39?".into(),
            expected_answer: 51,
            reference_completion: "144 / 12 = 12\n12 + 39 = 51\nFinal Answer: 51\n".into(),
        },
        RetentionProbe {
            probe_id: "s6_fresh_09".into(),
            split: "s6_fresh_retention".into(),
            prompt: "Compute 17 * 8 - 16.".into(),
            expected_answer: 120,
            reference_completion: "17 * 8 = 136\n136 - 16 = 120\nFinal Answer: 120\n".into(),
        },
        RetentionProbe {
            probe_id: "s6_fresh_10".into(),
            split: "s6_fresh_retention".into(),
            prompt: "A farmer plants 8 rows with 15 trees in each row. How many trees in total?".into(),
            expected_answer: 120,
            reference_completion: "8 * 15 = 120\nFinal Answer: 120\n".into(),
        },
        RetentionProbe {
            probe_id: "s6_fresh_11".into(),
            split: "s6_fresh_retention".into(),
            prompt: "Compute (48 - 19) * 3.".into(),
            expected_answer: 87,
            reference_completion: "48 - 19 = 29\n29 * 3 = 87\nFinal Answer: 87\n".into(),
        },
    ]
}

// ---------------------------------------------------------------------------
// Live CUDA Runtime (`#[cfg(feature = "cuda")]`): Noble 20-Kernel Tensor-Superopt
// Engine (`GPU-HW-34`), Parts 1, 3, and 4
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
mod gpu_runtime {
    use super::*;

    type CuMemAllocFn = unsafe extern "C" fn(*mut u64, usize) -> c_int;
    type CuMemFreeFn = unsafe extern "C" fn(u64) -> c_int;
    type CuMemsetD8Fn = unsafe extern "C" fn(u64, u8, usize) -> c_int;
    type CuMemcpyHtoDFn = unsafe extern "C" fn(u64, *const c_void, usize) -> c_int;
    type CuMemcpyDtoHFn = unsafe extern "C" fn(*mut c_void, u64, usize) -> c_int;
    type CuMemcpyDtoDFn = unsafe extern "C" fn(u64, u64, usize) -> c_int;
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
    type CuGetErrorNameFn = unsafe extern "C" fn(c_int, *mut *const c_char) -> c_int;

    pub struct CudaDriverS6 {
        ctx: Arc<CudaContext>,
        lib_handle: *mut c_void,
        cu_mem_alloc: CuMemAllocFn,
        cu_mem_free: CuMemFreeFn,
        cu_memset_d8: CuMemsetD8Fn,
        cu_memcpy_htod: CuMemcpyHtoDFn,
        cu_memcpy_dtoh: CuMemcpyDtoHFn,
        cu_memcpy_dtod: CuMemcpyDtoDFn,
        cu_module_load_data_ex: CuModuleLoadDataExFn,
        cu_module_unload: CuModuleUnloadFn,
        cu_module_get_function: CuModuleGetFunctionFn,
        cu_launch_kernel: CuLaunchKernelFn,
        cu_ctx_sync: CuCtxSynchronizeFn,
        cu_get_error_name: CuGetErrorNameFn,
    }

    impl CudaDriverS6 {
        pub fn new(ctx: &Arc<CudaContext>) -> Result<Self> {
            ctx.ensure_current().map_err(|e| anyhow::anyhow!("{e}"))?;
            let candidates = [
                "libcuda.so.1",
                "libcuda.so",
                concat!("/", "run", "/", "opengl-driver", "/", "lib", "/", "libcuda.so.1"),
            ];
            let mut lib_handle = std::ptr::null_mut();
            for cand in candidates {
                if let Ok(c_s) = CString::new(cand) {
                    lib_handle = unsafe { dlopen(c_s.as_ptr(), RTLD_NOW) };
                    if !lib_handle.is_null() {
                        break;
                    }
                }
            }
            if lib_handle.is_null() {
                bail!("failed to dlopen libcuda.so.1 for Wave S6 Noble PTX driver");
            }
            unsafe {
                Ok(Self {
                    ctx: Arc::clone(ctx),
                    lib_handle,
                    cu_mem_alloc: resolve_sym(lib_handle, "cuMemAlloc_v2")?,
                    cu_mem_free: resolve_sym(lib_handle, "cuMemFree_v2")?,
                    cu_memset_d8: resolve_sym(lib_handle, "cuMemsetD8_v2")?,
                    cu_memcpy_htod: resolve_sym(lib_handle, "cuMemcpyHtoD_v2")?,
                    cu_memcpy_dtoh: resolve_sym(lib_handle, "cuMemcpyDtoH_v2")?,
                    cu_memcpy_dtod: resolve_sym(lib_handle, "cuMemcpyDtoD_v2")?,
                    cu_module_load_data_ex: resolve_sym(lib_handle, "cuModuleLoadDataEx")?,
                    cu_module_unload: resolve_sym(lib_handle, "cuModuleUnload")?,
                    cu_module_get_function: resolve_sym(lib_handle, "cuModuleGetFunction")?,
                    cu_launch_kernel: resolve_sym(lib_handle, "cuLaunchKernel")?,
                    cu_ctx_sync: resolve_sym(lib_handle, "cuCtxSynchronize")?,
                    cu_get_error_name: resolve_sym(lib_handle, "cuGetErrorName")?,
                })
            }
        }

        fn check(&self, code: c_int, what: &str) -> Result<()> {
            if code == 0 {
                return Ok(());
            }
            let mut name_ptr: *const c_char = std::ptr::null();
            let err_name = unsafe {
                if (self.cu_get_error_name)(code, &mut name_ptr) == 0 && !name_ptr.is_null() {
                    CStr::from_ptr(name_ptr).to_string_lossy().into_owned()
                } else {
                    format!("CUresult({code})")
                }
            };
            bail!("CUDA Driver API `{what}` failed: {err_name} (code={code})")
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
            let rc =
                unsafe { (self.cu_memcpy_htod)(dst, src.as_ptr() as *const c_void, src.len()) };
            self.check(rc, "cuMemcpyHtoD")
        }

        pub fn dtoh_bytes(&self, dst: &mut [u8], src: u64) -> Result<()> {
            self.ctx
                .ensure_current()
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            let rc =
                unsafe { (self.cu_memcpy_dtoh)(dst.as_mut_ptr() as *mut c_void, src, dst.len()) };
            self.check(rc, "cuMemcpyDtoH")
        }

        pub fn dtod_bytes(&self, dst: u64, src: u64, bytes: usize) -> Result<()> {
            self.ctx
                .ensure_current()
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            let rc = unsafe { (self.cu_memcpy_dtod)(dst, src, bytes) };
            self.check(rc, "cuMemcpyDtoD")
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
            let mut opts: [c_int; 2] = [5, 6];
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

    impl Drop for CudaDriverS6 {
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

    /// Complete 24-layer 1.5B RWKV-7 inference engine through Noble's specialized PTX backend
    /// (`GPU-HW-34` 20-kernel `emit-rwkv7-tensor-superopt` module: `vec128 B=1`, `batched B=16`,
    /// `fp32_unpacked B=64`, `mma.sync BF16 Tensor Core B=64`, batched 2D logit mask + batched argmax).
    pub struct NobleRwkv1b5S6Engine {
        pub drv: Arc<CudaDriverS6>,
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

        mod_super: *mut c_void,
        k_emb: *mut c_void,
        k_ln: *mut c_void,
        k_mv_scalar: *mut c_void,
        k_mv_vec8: *mut c_void,
        k_mv_b16: *mut c_void,
        k_mv_b64: *mut c_void,
        k_mma_b64: *mut c_void,
        k_mix: *mut c_void,
        k_wkv7: *mut c_void,
        k_tanh: *mut c_void,
        k_sig: *mut c_void,
        k_wd: *mut c_void,
        k_absig: *mut c_void,
        k_lv: *mut c_void,
        k_sqrelu: *mut c_void,
        k_add: *mut c_void,
        k_cp: *mut c_void,
        k_argmax_fast: *mut c_void,
        k_mask_batched: *mut c_void,
        k_argmax_batched: *mut c_void,

        max_b: usize,
        pub d_x: u64,
        pub d_xn: u64,
        pub d_xm: u64,
        pub d_vf: u64,
        pub d_r: u64,
        pub d_k: u64,
        pub d_v: u64,
        pub d_w: u64,
        pub d_a: u64,
        pub d_g: u64,
        pub d_o: u64,
        pub d_out: u64,
        pub d_lora: u64,
        pub d_ffnu: u64,
        pub d_logits: u64,
        pub d_mask_bits: u64,
        pub d_tok_buf: u64,
        pub d_val_buf: u64,
        pub d_att_shift: u64,
        pub d_ffn_shift: u64,
        pub d_h: u64,
        // Staging buffers for scattering B=1 states into B=16 slots without overwrite
        pub d_stage_att: u64,
        pub d_stage_ffn: u64,
        pub d_stage_h: u64,
        pub d_stage_logits: u64,
    }

    impl NobleRwkv1b5S6Engine {
        pub fn load(ctx: &Arc<CudaContext>, rwkv7_dir: &Path, superopt_ptx: &str) -> Result<Self> {
            let t0 = Instant::now();
            let drv = Arc::new(CudaDriverS6::new(ctx)?);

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

            let mod_super = drv.load_ptx(superopt_ptx)?;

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
            let d_mask_bits = drv.alloc(16 * RWKV7_MASK_WORDS * 4)?;
            let d_tok_buf = drv.alloc(4 * max_b * 4)?;
            let d_val_buf = drv.alloc(4 * max_b * 4)?;
            let d_att_shift = drv.alloc(RWKV7_NUM_LAYERS * max_b * RWKV7_C_DIM * f32_sz)?;
            let d_ffn_shift = drv.alloc(RWKV7_NUM_LAYERS * max_b * RWKV7_C_DIM * f32_sz)?;
            let d_h = drv.alloc(
                RWKV7_NUM_LAYERS * max_b * RWKV7_N_HEADS * RWKV7_HEAD_DIM * RWKV7_HEAD_DIM * f32_sz,
            )?;
            // Staging buffers sized for B=16 scatter prefill
            let d_stage_att = drv.alloc(RWKV7_NUM_LAYERS * 16 * RWKV7_C_DIM * f32_sz)?;
            let d_stage_ffn = drv.alloc(RWKV7_NUM_LAYERS * 16 * RWKV7_C_DIM * f32_sz)?;
            let d_stage_h = drv.alloc(
                RWKV7_NUM_LAYERS * 16 * RWKV7_N_HEADS * RWKV7_HEAD_DIM * RWKV7_HEAD_DIM * f32_sz,
            )?;
            let d_stage_logits = drv.alloc(16 * RWKV7_VOCAB_SIZE * f32_sz)?;

            Ok(Self {
                k_emb: drv.get_fn(mod_super, "noble_bf16_embed_lookup_batched")?,
                k_ln: drv.get_fn(mod_super, "noble_layernorm_f32_batched")?,
                k_mv_scalar: drv.get_fn(mod_super, "noble_bf16_matvec_scalar")?,
                k_mv_vec8: drv.get_fn(mod_super, "noble_bf16x8_matvec")?,
                k_mv_b16: drv.get_fn(mod_super, "noble_bf16_matvec_batched")?,
                k_mv_b64: drv.get_fn(mod_super, "noble_bf16_gemm_b64")?,
                k_mma_b64: drv.get_fn(mod_super, "noble_bf16_mma_b64")?,
                k_mix: drv.get_fn(mod_super, "noble_token_shift_mix_batched")?,
                k_wkv7: drv.get_fn(mod_super, "noble_wkv7_g1j_step_batched")?,
                k_tanh: drv.get_fn(mod_super, "noble_tanh_f32")?,
                k_sig: drv.get_fn(mod_super, "noble_sigmoid_f32")?,
                k_wd: drv.get_fn(mod_super, "noble_w_decay_from_raw_batched")?,
                k_absig: drv.get_fn(mod_super, "noble_add_bias_sigmoid_batched")?,
                k_lv: drv.get_fn(mod_super, "noble_lerp_v_first")?,
                k_sqrelu: drv.get_fn(mod_super, "noble_sqrelu_f32")?,
                k_add: drv.get_fn(mod_super, "noble_add_inplace_f32")?,
                k_cp: drv.get_fn(mod_super, "noble_copy_f32")?,
                k_argmax_fast: drv.get_fn(mod_super, "noble_argmax_f32_batched")?,
                k_mask_batched: drv.get_fn(mod_super, "noble_apply_logit_mask_batched_f32")?,
                k_argmax_batched: drv.get_fn(mod_super, "noble_argmax_batched_f32")?,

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
                mod_super,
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
                d_tok_buf,
                d_val_buf,
                d_att_shift,
                d_ffn_shift,
                d_h,
                d_stage_att,
                d_stage_ffn,
                d_stage_h,
                d_stage_logits,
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

        /// Copies the current `B = 1` state + logits into slot `slot` (`0..16`) of the `B = 16`
        /// staging buffers so 16 variable-length prompts can be prefilled cleanly and then
        /// decoded concurrently in `B = 16` mode with zero padding.
        pub fn scatter_b1_state_to_b16_stage(&self, slot: usize) -> Result<()> {
            let shift_one_bytes = (RWKV7_C_DIM * 4) as u64;
            let h_one_bytes = (RWKV7_N_HEADS * RWKV7_HEAD_DIM * RWKV7_HEAD_DIM * 4) as u64;
            for l in 0..RWKV7_NUM_LAYERS {
                let src_a = self.d_att_shift + (l as u64) * shift_one_bytes;
                let dst_a = self.d_stage_att + ((l * 16 + slot) as u64) * shift_one_bytes;
                self.drv.dtod_bytes(dst_a, src_a, shift_one_bytes as usize)?;

                let src_f = self.d_ffn_shift + (l as u64) * shift_one_bytes;
                let dst_f = self.d_stage_ffn + ((l * 16 + slot) as u64) * shift_one_bytes;
                self.drv.dtod_bytes(dst_f, src_f, shift_one_bytes as usize)?;

                let src_h = self.d_h + (l as u64) * h_one_bytes;
                let dst_h = self.d_stage_h + ((l * 16 + slot) as u64) * h_one_bytes;
                self.drv.dtod_bytes(dst_h, src_h, h_one_bytes as usize)?;
            }
            let logit_one_bytes = (RWKV7_VOCAB_SIZE * 4) as u64;
            let dst_lg = self.d_stage_logits + (slot as u64) * logit_one_bytes;
            self.drv
                .dtod_bytes(dst_lg, self.d_logits, logit_one_bytes as usize)?;
            Ok(())
        }

        pub fn load_b16_stage_into_active(&self) -> Result<()> {
            self.drv.dtod_bytes(
                self.d_att_shift,
                self.d_stage_att,
                RWKV7_NUM_LAYERS * 16 * RWKV7_C_DIM * 4,
            )?;
            self.drv.dtod_bytes(
                self.d_ffn_shift,
                self.d_stage_ffn,
                RWKV7_NUM_LAYERS * 16 * RWKV7_C_DIM * 4,
            )?;
            self.drv.dtod_bytes(
                self.d_h,
                self.d_stage_h,
                RWKV7_NUM_LAYERS * 16 * RWKV7_N_HEADS * RWKV7_HEAD_DIM * RWKV7_HEAD_DIM * 4,
            )?;
            self.drv
                .dtod_bytes(self.d_logits, self.d_stage_logits, 16 * RWKV7_VOCAB_SIZE * 4)?;
            Ok(())
        }

        /// Runs 1 complete 24-layer RWKV-7 forward step.
        /// `mode`: 0=scalar B=1, 1=vec128 B=1, 2=batched B=16, 3=fp32_unpacked B=64, 4=mma_bf16 B=64 (`GPU-HW-34`).
        pub fn run_step(
            &self,
            mode: usize,
            b: usize,
            d_in_toks: u64,
            compute_logits: bool,
            run_argmax: bool,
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
                                self.k_mv_scalar,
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
                                self.k_mv_vec8,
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
                                self.k_mv_b16,
                                ((b / 16) as u32, rows.div_ceil(16), 1),
                                (64, 1, 1),
                                &mut a,
                            )
                        }
                    }
                    3 => {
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
                                self.k_mv_b64,
                                ((b / 64) as u32, rows.div_ceil(64), 1),
                                (256, 1, 1),
                                &mut a,
                            )
                        }
                    }
                    _ => {
                        // mode == 4: Hardware Tensor-Core BF16 `mma.sync.aligned.m16n8k16` (`GPU-HW-34`)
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
                                self.k_mma_b64,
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
            unsafe { self.drv.launch(self.k_emb, (g_c, u_b, 1), (256, 1, 1), &mut a_emb)? };
            let mut a_pre: [*mut c_void; 6] = [
                &mut d_x as *mut _ as *mut c_void,
                &mut d_pw as *mut _ as *mut c_void,
                &mut d_pb as *mut _ as *mut c_void,
                &mut d_x as *mut _ as *mut c_void,
                &mut u_c as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
            ];
            unsafe { self.drv.launch(self.k_ln, (u_b, 1, 1), (256, 1, 1), &mut a_pre)? };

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
                unsafe { self.drv.launch(self.k_ln, (u_b, 1, 1), (256, 1, 1), &mut a_ln)? };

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
                    unsafe { self.drv.launch(self.k_mix, (g_c, u_b, 1), (256, 1, 1), &mut a) }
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
                    unsafe { self.drv.launch(self.k_cp, (g_bc, 1, 1), (256, 1, 1), &mut a)? };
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
                            .launch(self.k_absig, (g_c, u_b, 1), (256, 1, 1), &mut a1)?;
                    }
                    let mut a2: [*mut c_void; 4] = [
                        &mut d_v as *mut _ as *mut c_void,
                        &mut d_vf as *mut _ as *mut c_void,
                        &mut d_o as *mut _ as *mut c_void,
                        &mut n_bc as *mut _ as *mut c_void,
                    ];
                    unsafe { self.drv.launch(self.k_lv, (g_bc, 1, 1), (256, 1, 1), &mut a2)? };
                }

                run_mix(lp.x_w, d_ash)?;
                launch_mm(lp.w_l0, d_xm, d_lora, RWKV7_W_LORA_DIM as u32, u_c)?;
                let mut at: [*mut c_void; 2] = [
                    &mut d_lora as *mut _ as *mut c_void,
                    &mut n_bw as *mut _ as *mut c_void,
                ];
                unsafe { self.drv.launch(self.k_tanh, (g_bw, 1, 1), (256, 1, 1), &mut at)? };
                launch_mm(lp.w_l2, d_lora, d_w, u_c, RWKV7_W_LORA_DIM as u32)?;
                let mut wb = lp.w_b2;
                let mut awd: [*mut c_void; 3] = [
                    &mut d_w as *mut _ as *mut c_void,
                    &mut wb as *mut _ as *mut c_void,
                    &mut u_c as *mut _ as *mut c_void,
                ];
                unsafe { self.drv.launch(self.k_wd, (g_c, u_b, 1), (256, 1, 1), &mut awd)? };

                run_mix(lp.x_a, d_ash)?;
                launch_mm(lp.a_l0, d_xm, d_lora, RWKV7_A_LORA_DIM as u32, u_c)?;
                launch_mm(lp.a_l2, d_lora, d_a, u_c, RWKV7_A_LORA_DIM as u32)?;
                let mut ab = lp.a_b2;
                let mut aab: [*mut c_void; 3] = [
                    &mut d_a as *mut _ as *mut c_void,
                    &mut ab as *mut _ as *mut c_void,
                    &mut u_c as *mut _ as *mut c_void,
                ];
                unsafe { self.drv.launch(self.k_absig, (g_c, u_b, 1), (256, 1, 1), &mut aab)? };

                run_mix(lp.x_g, d_ash)?;
                launch_mm(lp.g_l0, d_xm, d_lora, RWKV7_G_LORA_DIM as u32, u_c)?;
                let mut asg: [*mut c_void; 2] = [
                    &mut d_lora as *mut _ as *mut c_void,
                    &mut n_bg as *mut _ as *mut c_void,
                ];
                unsafe { self.drv.launch(self.k_sig, (g_bg, 1, 1), (256, 1, 1), &mut asg)? };
                launch_mm(lp.g_l2, d_lora, d_g, u_c, RWKV7_G_LORA_DIM as u32)?;

                let mut acp1: [*mut c_void; 3] = [
                    &mut d_ash as *mut _ as *mut c_void,
                    &mut d_xn as *mut _ as *mut c_void,
                    &mut n_bc as *mut _ as *mut c_void,
                ];
                unsafe { self.drv.launch(self.k_cp, (g_bc, 1, 1), (256, 1, 1), &mut acp1)? };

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
                        self.k_wkv7,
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
                unsafe { self.drv.launch(self.k_add, (g_bc, 1, 1), (256, 1, 1), &mut aad1)? };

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
                unsafe { self.drv.launch(self.k_ln, (u_b, 1, 1), (256, 1, 1), &mut afln)? };
                run_mix(lp.ffn_xk, d_fsh)?;
                let mut acp2: [*mut c_void; 3] = [
                    &mut d_fsh as *mut _ as *mut c_void,
                    &mut d_xn as *mut _ as *mut c_void,
                    &mut n_bc as *mut _ as *mut c_void,
                ];
                unsafe { self.drv.launch(self.k_cp, (g_bc, 1, 1), (256, 1, 1), &mut acp2)? };
                launch_mm(lp.ffn_key, d_xm, d_ffnu, RWKV7_FFN_DIM as u32, u_c)?;
                let mut asq: [*mut c_void; 2] = [
                    &mut d_ffnu as *mut _ as *mut c_void,
                    &mut n_bf as *mut _ as *mut c_void,
                ];
                unsafe { self.drv.launch(self.k_sqrelu, (g_bf, 1, 1), (256, 1, 1), &mut asq)? };
                launch_mm(lp.ffn_val, d_ffnu, d_out, u_c, RWKV7_FFN_DIM as u32)?;
                let mut aad2: [*mut c_void; 3] = [
                    &mut d_x as *mut _ as *mut c_void,
                    &mut d_out as *mut _ as *mut c_void,
                    &mut n_bc as *mut _ as *mut c_void,
                ];
                unsafe { self.drv.launch(self.k_add, (g_bc, 1, 1), (256, 1, 1), &mut aad2)? };
            }

            if compute_logits {
                let mut nw = self.d_norm_w;
                let mut nb = self.d_norm_b;
                let mut d_xn = self.d_xn;
                let mut d_l = self.d_logits;
                let mut afn: [*mut c_void; 6] = [
                    &mut d_x as *mut _ as *mut c_void,
                    &mut nw as *mut _ as *mut c_void,
                    &mut nb as *mut _ as *mut c_void,
                    &mut d_xn as *mut _ as *mut c_void,
                    &mut u_c as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                ];
                unsafe { self.drv.launch(self.k_ln, (u_b, 1, 1), (256, 1, 1), &mut afn)? };
                launch_mm(self.d_lm_head, d_xn, d_l, u_v, u_c)?;
                if run_argmax {
                    let mut d_ot = d_out_toks;
                    let mut d_ov = d_out_vals;
                    let mut a_arg: [*mut c_void; 4] = [
                        &mut d_l as *mut _ as *mut c_void,
                        &mut u_v as *mut _ as *mut c_void,
                        &mut d_ot as *mut _ as *mut c_void,
                        &mut d_ov as *mut _ as *mut c_void,
                    ];
                    unsafe {
                        self.drv
                            .launch(self.k_argmax_fast, (u_b, 1, 1), (256, 1, 1), &mut a_arg)?;
                    }
                }
            }
            Ok(())
        }

        pub fn argmax_batched_gpu(&self, b: usize) -> Result<(Vec<u32>, Vec<f32>)> {
            let mut d_l = self.d_logits;
            let mut u_b = b as u32;
            let mut u_v = RWKV7_VOCAB_SIZE as u32;
            let mut d_oi = self.d_tok_buf + (b * 4) as u64;
            let mut d_ov = self.d_val_buf + (b * 4) as u64;
            let mut a: [*mut c_void; 5] = [
                &mut d_l as *mut _ as *mut c_void,
                &mut u_b as *mut _ as *mut c_void,
                &mut u_v as *mut _ as *mut c_void,
                &mut d_oi as *mut _ as *mut c_void,
                &mut d_ov as *mut _ as *mut c_void,
            ];
            unsafe {
                self.drv
                    .launch(self.k_argmax_batched, (u_b, 1, 1), (256, 1, 1), &mut a)?;
            }
            self.drv.sync()?;
            let mut ids = vec![0u32; b];
            let mut vals = vec![0.0f32; b];
            self.drv.dtoh_u32(&mut ids, d_oi)?;
            self.drv.dtoh_f32(&mut vals, d_ov)?;
            Ok((ids, vals))
        }

        /// Applies `B` independent software logit masks (`B * 2048` u32 words) in ONE 2D GPU launch.
        pub fn apply_logit_mask_batched_gpu(&self, b: usize, masks_flat: &[u32]) -> Result<f64> {
            self.drv.htod_u32(self.d_mask_bits, masks_flat)?;
            let mut d_l = self.d_logits;
            let mut d_m = self.d_mask_bits;
            let mut u_b = b as u32;
            let mut u_v = RWKV7_VOCAB_SIZE as u32;
            let mut a: [*mut c_void; 4] = [
                &mut d_l as *mut _ as *mut c_void,
                &mut d_m as *mut _ as *mut c_void,
                &mut u_b as *mut _ as *mut c_void,
                &mut u_v as *mut _ as *mut c_void,
            ];
            let t0 = Instant::now();
            unsafe {
                self.drv.launch(
                    self.k_mask_batched,
                    (u_v.div_ceil(256), u_b, 1),
                    (256, 1, 1),
                    &mut a,
                )?;
            }
            self.drv.sync()?;
            Ok(t0.elapsed().as_secs_f64() * 1e6)
        }

        pub fn download_logits_slot(&self, slot: usize) -> Result<Vec<f32>> {
            self.drv.sync()?;
            let mut out = vec![0.0f32; RWKV7_VOCAB_SIZE];
            let off = (slot * RWKV7_VOCAB_SIZE * 4) as u64;
            self.drv.dtoh_f32(&mut out, self.d_logits + off)?;
            Ok(out)
        }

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

        pub fn run_selftest_mma_and_mask_batch(&self) -> Result<Value> {
            // 1. SELFTEST_MMA: Compare `noble_bf16_mma_b64` vs `noble_bf16_gemm_b64` on real Layer 0 `r_proj` (`B=64, M=2048, K=2048`)
            let b = 64usize;
            let m = RWKV7_C_DIM;
            let k = RWKV7_C_DIM;
            let mut h_x = vec![0.0f32; b * k];
            for row in 0..b {
                for col in 0..k {
                    let v = (((row * 31 + col * 17) % 97) as f32 - 48.0) * 0.015625;
                    h_x[row * k + col] = v;
                }
            }
            self.drv.htod_f32(self.d_xm, &h_x)?;
            let mut mw = self.layers[0].r_proj;
            let mut mx = self.d_xm;
            let mut my_fp32 = self.d_r;
            let mut my_mma = self.d_k;
            let mut mr = m as u32;
            let mut mc = k as u32;
            let mut mb = b as u32;
            let mut a1: [*mut c_void; 6] = [
                &mut mw as *mut _ as *mut c_void,
                &mut mx as *mut _ as *mut c_void,
                &mut my_fp32 as *mut _ as *mut c_void,
                &mut mr as *mut _ as *mut c_void,
                &mut mc as *mut _ as *mut c_void,
                &mut mb as *mut _ as *mut c_void,
            ];
            let mut a2: [*mut c_void; 6] = [
                &mut mw as *mut _ as *mut c_void,
                &mut mx as *mut _ as *mut c_void,
                &mut my_mma as *mut _ as *mut c_void,
                &mut mr as *mut _ as *mut c_void,
                &mut mc as *mut _ as *mut c_void,
                &mut mb as *mut _ as *mut c_void,
            ];
            unsafe {
                self.drv.launch(
                    self.k_mv_b64,
                    ((b / 64) as u32, (m as u32).div_ceil(64), 1),
                    (256, 1, 1),
                    &mut a1,
                )?;
                self.drv.launch(
                    self.k_mma_b64,
                    ((b / 64) as u32, (m as u32).div_ceil(64), 1),
                    (256, 1, 1),
                    &mut a2,
                )?;
            }
            self.drv.sync()?;
            let mut y_fp32 = vec![0.0f32; b * m];
            let mut y_mma = vec![0.0f32; b * m];
            self.drv.dtoh_f32(&mut y_fp32, my_fp32)?;
            self.drv.dtoh_f32(&mut y_mma, my_mma)?;
            let mma_cos = cosine_similarity(&y_fp32, &y_mma) as f64;
            let mma_max_abs = y_fp32
                .iter()
                .zip(y_mma.iter())
                .fold(0.0f64, |acc, (&a, &b)| acc.max(((a as f64) - (b as f64)).abs()));
            let mma_passed = mma_cos >= 0.9999 && mma_max_abs < 0.05;
            if !mma_passed {
                bail!("SELFTEST_MMA failed: cos={mma_cos}, max_abs={mma_max_abs}");
            }

            // 2. SELFTEST_MASK_BATCH: 16 distinct per-stream masks in ONE 2D launch + batched argmax
            let mb_b = 16usize;
            let mut h_logits = vec![-5.0f32; mb_b * RWKV7_VOCAB_SIZE];
            let mut masks = vec![0u32; mb_b * RWKV7_MASK_WORDS];
            let mut expected_ids = Vec::with_capacity(mb_b);
            for s in 0..mb_b {
                let forbidden_hi = 100 + s * 37;
                let allowed_win = 500 + s * 113;
                let allowed_lo = 1000 + s * 59;
                h_logits[s * RWKV7_VOCAB_SIZE + forbidden_hi] = 50.0;
                h_logits[s * RWKV7_VOCAB_SIZE + allowed_win] = 7.5 + (s as f32) * 0.25;
                h_logits[s * RWKV7_VOCAB_SIZE + allowed_lo] = 2.0;
                masks[s * RWKV7_MASK_WORDS + (allowed_win >> 5)] |= 1u32 << (allowed_win & 31);
                masks[s * RWKV7_MASK_WORDS + (allowed_lo >> 5)] |= 1u32 << (allowed_lo & 31);
                expected_ids.push(allowed_win as u32);
            }
            self.drv.htod_f32(self.d_logits, &h_logits)?;
            let mask_us = self.apply_logit_mask_batched_gpu(mb_b, &masks)?;
            let (got_ids, _) = self.argmax_batched_gpu(mb_b)?;
            let mask_batch_exact = got_ids == expected_ids;
            if !mask_batch_exact {
                bail!("SELFTEST_MASK_BATCH failed: got {got_ids:?} vs exp {expected_ids:?}");
            }

            Ok(json!({
                "mma_b64_selftest": {
                    "passed": mma_passed,
                    "shape": [b, m, k],
                    "cos_vs_fp32_unpacked_b64": mma_cos,
                    "max_abs_vs_fp32_unpacked_b64": mma_max_abs,
                },
                "mask_batch_b16_selftest": {
                    "passed": mask_batch_exact,
                    "batch_size": mb_b,
                    "vocab_size": RWKV7_VOCAB_SIZE,
                    "mask_kernel_us": mask_us,
                },
            }))
        }
    }

    impl Drop for NobleRwkv1b5S6Engine {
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
                self.d_tok_buf,
                self.d_val_buf,
                self.d_att_shift,
                self.d_ffn_shift,
                self.d_h,
                self.d_stage_att,
                self.d_stage_ffn,
                self.d_stage_h,
                self.d_stage_logits,
            ] {
                self.drv.free(ptr);
            }
            self.drv.unload_module(self.mod_super);
        }
    }

    // ---- Shared Logit & Layer-by-Layer State Comparison Helpers ----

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

    fn argmax_cpu_allowed(logits: &[f32], allowed_ids: &[u32]) -> (u32, u32) {
        let mut unmasked_best = (0u32, f32::NEG_INFINITY);
        for (i, &v) in logits.iter().enumerate() {
            if v > unmasked_best.1 {
                unmasked_best = (i as u32, v);
            }
        }
        let mut masked_best = (allowed_ids[0], f32::NEG_INFINITY);
        for &id in allowed_ids {
            let v = logits.get(id as usize).copied().unwrap_or(f32::NEG_INFINITY);
            if v > masked_best.1 {
                masked_best = (id, v);
            }
        }
        (unmasked_best.0, masked_best.0)
    }

    struct LayerWkvStats {
        cos: f64,
        min_head_cos: f64,
        max_abs: f64,
    }

    struct Detailed24lStateStats {
        att_cos: f64,
        att_max_abs: f64,
        ffn_cos: f64,
        ffn_max_abs: f64,
        wkv_global_cos: f64,
        wkv_min_layer_cos: f64,
        wkv_max_abs: f64,
        layers: Vec<LayerWkvStats>,
    }

    fn compare_detailed_24l_state(
        noble_att: &[f32],
        noble_ffn: &[f32],
        noble_h: &[f32],
        swarm_st: &swarm_cuda::Rwkv7G1jState,
    ) -> Detailed24lStateStats {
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
        let mut g_dot = 0.0f64;
        let mut g_na = 0.0f64;
        let mut g_nb = 0.0f64;
        let mut g_max_abs = 0.0f64;
        let mut min_layer_cos = 1.0f64;
        let mut layers = Vec::with_capacity(RWKV7_NUM_LAYERS);

        for l in 0..RWKV7_NUM_LAYERS {
            let n_l = &noble_h[l * layer_elems..(l + 1) * layer_elems];
            let s_l = &swarm_st.wkv[l];
            let mut l_dot = 0.0f64;
            let mut l_na = 0.0f64;
            let mut l_nb = 0.0f64;
            let mut l_max = 0.0f64;
            let mut min_h_cos = 1.0f64;
            for h in 0..RWKV7_N_HEADS {
                let h_off = h * head_mat;
                let mut h_dot = 0.0f64;
                let mut h_na = 0.0f64;
                let mut h_nb = 0.0f64;
                for k in 0..RWKV7_HEAD_DIM {
                    for v in 0..RWKV7_HEAD_DIM {
                        let a = n_l[h_off + k * RWKV7_HEAD_DIM + v] as f64;
                        let b = s_l[h_off + v * RWKV7_HEAD_DIM + k] as f64;
                        h_dot += a * b;
                        h_na += a * a;
                        h_nb += b * b;
                        let d = (a - b).abs();
                        if d > l_max {
                            l_max = d;
                        }
                    }
                }
                let h_cos = if h_na > 0.0 && h_nb > 0.0 {
                    h_dot / (h_na.sqrt() * h_nb.sqrt())
                } else {
                    1.0
                };
                if h_cos < min_h_cos {
                    min_h_cos = h_cos;
                }
                l_dot += h_dot;
                l_na += h_na;
                l_nb += h_nb;
            }
            let l_cos = if l_na > 0.0 && l_nb > 0.0 {
                l_dot / (l_na.sqrt() * l_nb.sqrt())
            } else {
                1.0
            };
            if l_cos < min_layer_cos {
                min_layer_cos = l_cos;
            }
            if l_max > g_max_abs {
                g_max_abs = l_max;
            }
            g_dot += l_dot;
            g_na += l_na;
            g_nb += l_nb;
            layers.push(LayerWkvStats {
                cos: l_cos,
                min_head_cos: min_h_cos,
                max_abs: l_max,
            });
        }

        let wkv_global_cos = if g_na > 0.0 && g_nb > 0.0 {
            g_dot / (g_na.sqrt() * g_nb.sqrt())
        } else {
            1.0
        };
        Detailed24lStateStats {
            att_cos,
            att_max_abs,
            ffn_cos,
            ffn_max_abs,
            wkv_global_cos,
            wkv_min_layer_cos: min_layer_cos,
            wkv_max_abs: g_max_abs,
            layers,
        }
    }

    // ---- Part 1: BPE Prefix Trie & Live 16-Task SSA-MASK-01 Synthesis (Noble vs swarm-cuda, B=1 & B=16) ----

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
                other => bail!("unexpected SSA phase `{other}`"),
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

    fn query_ssa_next_trie(
        stepper_bin: &Path,
        task: &S6SsaTask,
        grammar_tokens: &[String],
        tokenizer: &RwkvTokenizer,
    ) -> Result<Option<BpeTrieNode>> {
        let (mrc, mresp) = invoke_json_tool(
            stepper_bin,
            &json!({
                "mode": "mask-ssa-batch",
                "params": task.params,
                "return_ty": task.return_ty,
                "iterate_idx": task.iterate_idx,
                "prefixes": [grammar_tokens],
                "vocab": &task.grammar_vocab,
                "max_steps": 64,
            }),
        )?;
        if mrc != 0 || !mresp["prefix_errors"][0]["error"].is_null() {
            bail!("SSA-MASK-01 stepper failed on `{}`: {mresp}", task.id);
        }
        let phase = &mresp["phases"][0];
        if phase.as_str() == Some("Done") {
            return Ok(None);
        }
        let mask_bools: Vec<bool> = mresp["masks"][0]
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("missing masks[0]"))?
            .iter()
            .map(|v| v.as_bool().unwrap_or(false))
            .collect();
        let legal: Vec<String> = task
            .grammar_vocab
            .iter()
            .enumerate()
            .filter_map(|(i, &tok)| {
                if mask_bools.get(i).copied().unwrap_or(false) {
                    Some(tok.to_string())
                } else {
                    None
                }
            })
            .collect();
        if legal.is_empty() {
            bail!("empty legal grammar set on `{}`", task.id);
        }
        let trie = build_bpe_prefix_trie(phase, &legal, task.iterate_idx.is_some(), tokenizer)?;
        Ok(Some(trie))
    }

    struct StreamSsaState {
        grammar_tokens: Vec<String>,
        generated_body: String,
        bpe_tokens: usize,
        overrides: usize,
        trie: Option<BpeTrieNode>,
        path: Vec<u32>,
        done: bool,
    }

    impl StreamSsaState {
        fn current_node(&self) -> Option<&BpeTrieNode> {
            let mut node = self.trie.as_ref()?;
            for &id in &self.path {
                node = node.children.get(&id)?;
            }
            Some(node)
        }
    }

    struct SsaArmOutcome {
        arm_name: String,
        batch_size: usize,
        prefill_decode_secs: f64,
        compile_verify_secs: f64,
        total_e2e_secs: f64,
        total_bpe_tokens: usize,
        total_overrides: usize,
        syntax_valid_count: usize,
        compiler_parity_count: usize,
        spec_oracle_correct_count: usize,
        verified_tasks_per_sec: f64,
        attempted_tasks_per_sec: f64,
        decode_only_verified_tasks_per_sec: f64,
        synthesized_ssas: Vec<String>,
        task_reports: Vec<Value>,
    }

    fn compile_and_eval_all_16(
        arm_name: &str,
        batch_size: usize,
        tasks: &[S6SsaTask],
        synthesized_ssas: Vec<String>,
        bpe_counts: &[usize],
        override_counts: &[usize],
        prefill_decode_secs: f64,
        lower_bin: &Path,
        llvm: &LlvmNativeCompiler,
        gcc_bin: &Path,
        seed: u64,
    ) -> Result<SsaArmOutcome> {
        let tmp = TempDirGuard::new("wave_s6_ssa_eval")?;
        let t_cv0 = Instant::now();
        let mut syntax_valid_count = 0usize;
        let mut compiler_parity_count = 0usize;
        let mut spec_oracle_correct_count = 0usize;
        let mut task_reports = Vec::with_capacity(tasks.len());

        for (i, task) in tasks.iter().enumerate() {
            let full_ssa = &synthesized_ssas[i];
            let eval = evaluate_ssa_program_separated(
                full_ssa,
                task.fn_name,
                task.oracle,
                lower_bin,
                llvm,
                gcc_bin,
                tmp.path(),
                &format!("{arm_name}_{i}_{}", task.id),
                seed ^ (i as u64),
            )?;
            if eval.syntax_type_valid {
                syntax_valid_count += 1;
            }
            if eval.compiler_interpreter_parity {
                compiler_parity_count += 1;
            }
            if eval.spec_oracle_correct {
                spec_oracle_correct_count += 1;
            }
            task_reports.push(json!({
                "task_id": task.id,
                "kind": task.kind,
                "spec_desc": task.spec_desc,
                "bpe_tokens": bpe_counts[i],
                "mask_overrides": override_counts[i],
                "syntax_type_valid": eval.syntax_type_valid,
                "compiler_interpreter_parity": eval.compiler_interpreter_parity,
                "compiler_interpreter_matches": eval.compiler_interpreter_matches,
                "spec_oracle_correct": eval.spec_oracle_correct,
                "spec_oracle_matches": eval.spec_oracle_matches,
                "vectors_tested": eval.vectors_tested,
                "synthesized_ssa_blake3": blake3_str(full_ssa),
                "synthesized_ssa": full_ssa.trim(),
                "spec_oracle_first_counterexample": eval.spec_oracle_first_counterexample,
            }));
        }

        let compile_verify_secs = t_cv0.elapsed().as_secs_f64();
        let total_e2e_secs = prefill_decode_secs + compile_verify_secs;
        let total_bpe_tokens: usize = bpe_counts.iter().sum();
        let total_overrides: usize = override_counts.iter().sum();
        let verified_tasks_per_sec =
            (spec_oracle_correct_count as f64) / total_e2e_secs.max(1e-9);
        let attempted_tasks_per_sec = (tasks.len() as f64) / total_e2e_secs.max(1e-9);
        let decode_only_verified_tasks_per_sec =
            (spec_oracle_correct_count as f64) / prefill_decode_secs.max(1e-9);

        Ok(SsaArmOutcome {
            arm_name: arm_name.to_string(),
            batch_size,
            prefill_decode_secs,
            compile_verify_secs,
            total_e2e_secs,
            total_bpe_tokens,
            total_overrides,
            syntax_valid_count,
            compiler_parity_count,
            spec_oracle_correct_count,
            verified_tasks_per_sec,
            attempted_tasks_per_sec,
            decode_only_verified_tasks_per_sec,
            synthesized_ssas,
            task_reports,
        })
    }

    fn arm_outcome_to_json(o: &SsaArmOutcome) -> Value {
        json!({
            "arm": o.arm_name,
            "batch_size": o.batch_size,
            "tasks_total": o.task_reports.len(),
            "syntax_type_valid_count": o.syntax_valid_count,
            "compiler_interpreter_parity_count": o.compiler_parity_count,
            "spec_oracle_correct_count": o.spec_oracle_correct_count,
            "prefill_decode_secs": o.prefill_decode_secs,
            "compile_verify_secs": o.compile_verify_secs,
            "total_e2e_secs": o.total_e2e_secs,
            "total_bpe_tokens": o.total_bpe_tokens,
            "total_mask_overrides": o.total_overrides,
            "end_to_end_verified_tasks_per_sec": o.verified_tasks_per_sec,
            "end_to_end_attempted_tasks_per_sec": o.attempted_tasks_per_sec,
            "decode_only_verified_tasks_per_sec": o.decode_only_verified_tasks_per_sec,
            "tasks": o.task_reports,
        })
    }

    pub fn run_part1_16task_ssa_mask_shootout(
        noble: &NobleRwkv1b5S6Engine,
        swarm: &mut ResidentRwkv7G1jModel,
        tokenizer: &RwkvTokenizer,
        stepper_bin: &Path,
        lower_bin: &Path,
        llvm: &LlvmNativeCompiler,
        seed: u64,
    ) -> Result<(Value, f64, f64)> {
        let gcc_bin = find_tool_in_path_or_store("gcc", &["gcc-wrapper-"])
            .ok_or_else(|| anyhow::anyhow!("gcc not found for Part 1 native ARM64 verification"))?;

        // 0. Live ARM64 reversed-subtraction regression entry (MUST pass syntax+parity, FAIL spec oracle!)
        let revsub_reg = run_live_reversed_subtraction_regression(lower_bin, llvm, &gcc_bin, seed)?;

        let tasks = build_s6_16_tasks();
        let prompt_ids_all: Vec<Vec<u32>> =
            tasks.iter().map(|t| tokenizer.encode(t.prompt)).collect();

        // ---- Arm 1A: Noble PTX B=1 (`vec128` + GPU `noble_apply_logit_mask_batched_f32`) ----
        let t_nb1 = Instant::now();
        let mut nb1_ssas = Vec::with_capacity(tasks.len());
        let mut nb1_bpe = Vec::with_capacity(tasks.len());
        let mut nb1_ovr = Vec::with_capacity(tasks.len());
        let mut mask_b1 = vec![0u32; RWKV7_MASK_WORDS];
        for (ti, task) in tasks.iter().enumerate() {
            let pids = &prompt_ids_all[ti];
            noble.reset_state(1)?;
            let mut cur = [0u32; 1];
            for (idx, &tok) in pids.iter().enumerate() {
                cur[0] = tok;
                noble.drv.htod_u32(noble.d_tok_buf, &cur)?;
                noble.run_step(1, 1, noble.d_tok_buf, idx + 1 == pids.len(), false, 0, 0)?;
            }
            let mut grammar_tokens = Vec::new();
            let mut body = String::new();
            let mut bpe_cnt = 0usize;
            let mut ovr_cnt = 0usize;
            for _ in 0..64 {
                let Some(trie) = query_ssa_next_trie(stepper_bin, task, &grammar_tokens, tokenizer)?
                else {
                    break;
                };
                let mut node = &trie;
                while node.leaf.is_none() {
                    let (unmasked_ids, _) = noble.argmax_batched_gpu(1)?;
                    mask_b1.fill(0);
                    for &id in node.children.keys() {
                        let ix = id as usize;
                        if ix < RWKV7_VOCAB_SIZE {
                            mask_b1[ix >> 5] |= 1u32 << (ix & 31);
                        }
                    }
                    let _ = noble.apply_logit_mask_batched_gpu(1, &mask_b1)?;
                    let (chosen_ids, _) = noble.argmax_batched_gpu(1)?;
                    let chosen = chosen_ids[0];
                    if !node.children.contains_key(&chosen) {
                        bail!("Noble B=1 chose disallowed token {chosen} on `{}`", task.id);
                    }
                    if chosen != unmasked_ids[0] {
                        ovr_cnt += 1;
                    }
                    bpe_cnt += 1;
                    cur[0] = chosen;
                    noble.drv.htod_u32(noble.d_tok_buf, &cur)?;
                    noble.run_step(1, 1, noble.d_tok_buf, true, false, 0, 0)?;
                    node = &node.children[&chosen];
                }
                let leaf = node.leaf.as_ref().unwrap();
                grammar_tokens.push(leaf.grammar_token.clone());
                body.push_str(&leaf.surface);
            }
            nb1_ssas.push(format!("{}{}\n", task.fn_header, body));
            nb1_bpe.push(bpe_cnt);
            nb1_ovr.push(ovr_cnt);
        }
        let nb1_dec_secs = t_nb1.elapsed().as_secs_f64();
        let nb1_out = compile_and_eval_all_16(
            "noble_ptx_b1_vec128",
            1,
            &tasks,
            nb1_ssas,
            &nb1_bpe,
            &nb1_ovr,
            nb1_dec_secs,
            lower_bin,
            llvm,
            &gcc_bin,
            seed,
        )?;

        // ---- Arm 1B: `swarm-cuda` B=1 (GPU-resident `forward_last_logits_gpu_step` + software logit mask) ----
        let t_sw1 = Instant::now();
        let mut sw1_ssas = Vec::with_capacity(tasks.len());
        let mut sw1_bpe = Vec::with_capacity(tasks.len());
        let mut sw1_ovr = Vec::with_capacity(tasks.len());
        let mut sw_b1_state = swarm
            .alloc_gpu_batch_state(1)
            .map_err(|e| anyhow::anyhow!("swarm alloc B=1: {e}"))?;
        for (ti, task) in tasks.iter().enumerate() {
            let pids = &prompt_ids_all[ti];
            swarm
                .reset_gpu_batch_state(&mut sw_b1_state)
                .map_err(|e| anyhow::anyhow!("swarm reset B=1: {e}"))?;
            let mut logits = swarm
                .prefill_gpu_state_slot(&mut sw_b1_state, 0, pids)
                .map_err(|e| anyhow::anyhow!("swarm prefill B=1: {e}"))?;
            let mut grammar_tokens = Vec::new();
            let mut body = String::new();
            let mut bpe_cnt = 0usize;
            let mut ovr_cnt = 0usize;
            for _ in 0..64 {
                let Some(trie) = query_ssa_next_trie(stepper_bin, task, &grammar_tokens, tokenizer)?
                else {
                    break;
                };
                let mut node = &trie;
                while node.leaf.is_none() {
                    let allowed_ids: Vec<u32> = node.children.keys().copied().collect();
                    let (unmasked, chosen) = argmax_cpu_allowed(&logits, &allowed_ids);
                    if chosen != unmasked {
                        ovr_cnt += 1;
                    }
                    bpe_cnt += 1;
                    logits = swarm
                        .forward_last_logits_gpu_step(&mut sw_b1_state, chosen)
                        .map_err(|e| anyhow::anyhow!("swarm step B=1: {e}"))?;
                    node = &node.children[&chosen];
                }
                let leaf = node.leaf.as_ref().unwrap();
                grammar_tokens.push(leaf.grammar_token.clone());
                body.push_str(&leaf.surface);
            }
            sw1_ssas.push(format!("{}{}\n", task.fn_header, body));
            sw1_bpe.push(bpe_cnt);
            sw1_ovr.push(ovr_cnt);
        }
        drop(sw_b1_state);
        let _ = swarm.shrink_transient_scratch();
        let sw1_dec_secs = t_sw1.elapsed().as_secs_f64();
        let sw1_out = compile_and_eval_all_16(
            "swarm_cuda_b1",
            1,
            &tasks,
            sw1_ssas,
            &sw1_bpe,
            &sw1_ovr,
            sw1_dec_secs,
            lower_bin,
            llvm,
            &gcc_bin,
            seed,
        )?;

        // ---- Arm 1C: Noble PTX B=16 Batched (`GPU-HW-34` `noble_bf16_matvec_batched` + ONE-launch 2D mask) ----
        let t_nb16 = Instant::now();
        // Prefill each of the 16 prompts cleanly via B=1 vec128 and scatter into B=16 staging state
        let mut cur1 = [0u32; 1];
        for (slot, pids) in prompt_ids_all.iter().enumerate() {
            noble.reset_state(1)?;
            for (idx, &tok) in pids.iter().enumerate() {
                cur1[0] = tok;
                noble.drv.htod_u32(noble.d_tok_buf, &cur1)?;
                noble.run_step(1, 1, noble.d_tok_buf, idx + 1 == pids.len(), false, 0, 0)?;
            }
            noble.scatter_b1_state_to_b16_stage(slot)?;
        }
        noble.load_b16_stage_into_active()?;

        let mut nb16_streams: Vec<StreamSsaState> = tasks
            .iter()
            .map(|t| {
                let trie = query_ssa_next_trie(stepper_bin, t, &[], tokenizer)?;
                Ok(StreamSsaState {
                    grammar_tokens: Vec::new(),
                    generated_body: String::new(),
                    bpe_tokens: 0,
                    overrides: 0,
                    done: trie.is_none(),
                    trie,
                    path: Vec::new(),
                })
            })
            .collect::<Result<Vec<_>>>()?;

        let mut masks_b16 = vec![0u32; 16 * RWKV7_MASK_WORDS];
        let mut step_toks_b16 = vec![0u32; 16];
        for _step in 0..160 {
            if nb16_streams.iter().all(|s| s.done) {
                break;
            }
            let (unmasked_ids, _) = noble.argmax_batched_gpu(16)?;
            masks_b16.fill(0);
            for (slot, st) in nb16_streams.iter().enumerate() {
                if st.done {
                    masks_b16[slot * RWKV7_MASK_WORDS] |= 1u32; // allow token 0 harmlessly
                } else if let Some(node) = st.current_node() {
                    for &id in node.children.keys() {
                        let ix = id as usize;
                        if ix < RWKV7_VOCAB_SIZE {
                            masks_b16[slot * RWKV7_MASK_WORDS + (ix >> 5)] |= 1u32 << (ix & 31);
                        }
                    }
                }
            }
            let _ = noble.apply_logit_mask_batched_gpu(16, &masks_b16)?;
            let (chosen_ids, _) = noble.argmax_batched_gpu(16)?;
            for (slot, st) in nb16_streams.iter_mut().enumerate() {
                if st.done {
                    step_toks_b16[slot] = 0;
                    continue;
                }
                let chosen = chosen_ids[slot];
                step_toks_b16[slot] = chosen;
                if chosen != unmasked_ids[slot] {
                    st.overrides += 1;
                }
                st.bpe_tokens += 1;
                st.path.push(chosen);
                let leaf_opt = st.current_node().and_then(|n| {
                    n.leaf
                        .as_ref()
                        .map(|l| (l.grammar_token.clone(), l.surface.clone()))
                });
                if let Some((gtok, surf)) = leaf_opt {
                    st.grammar_tokens.push(gtok);
                    st.generated_body.push_str(&surf);
                    st.path.clear();
                    st.trie = query_ssa_next_trie(
                        stepper_bin,
                        &tasks[slot],
                        &st.grammar_tokens,
                        tokenizer,
                    )?;
                    if st.trie.is_none() {
                        st.done = true;
                    }
                }
            }
            if nb16_streams.iter().all(|s| s.done) {
                break;
            }
            noble.drv.htod_u32(noble.d_tok_buf, &step_toks_b16)?;
            noble.run_step(2, 16, noble.d_tok_buf, true, false, 0, 0)?;
        }
        let nb16_dec_secs = t_nb16.elapsed().as_secs_f64();
        let nb16_ssas: Vec<String> = tasks
            .iter()
            .zip(nb16_streams.iter())
            .map(|(t, s)| format!("{}{}\n", t.fn_header, s.generated_body))
            .collect();
        let nb16_bpe: Vec<usize> = nb16_streams.iter().map(|s| s.bpe_tokens).collect();
        let nb16_ovr: Vec<usize> = nb16_streams.iter().map(|s| s.overrides).collect();
        let nb16_out = compile_and_eval_all_16(
            "noble_ptx_b16_batched",
            16,
            &tasks,
            nb16_ssas,
            &nb16_bpe,
            &nb16_ovr,
            nb16_dec_secs,
            lower_bin,
            llvm,
            &gcc_bin,
            seed,
        )?;

        // ---- Arm 1D: `swarm-cuda` B=16 Batched (`forward_last_logits_batch_step` + software mask) ----
        let t_sw16 = Instant::now();
        let mut sw_b16_state = swarm
            .alloc_gpu_batch_state(16)
            .map_err(|e| anyhow::anyhow!("swarm alloc B=16: {e}"))?;
        let mut cur_logits_b16: Vec<Vec<f32>> = Vec::with_capacity(16);
        for (slot, pids) in prompt_ids_all.iter().enumerate() {
            let lg = swarm
                .prefill_gpu_state_slot(&mut sw_b16_state, slot, pids)
                .map_err(|e| anyhow::anyhow!("swarm prefill slot {slot}: {e}"))?;
            cur_logits_b16.push(lg);
        }
        let mut sw16_streams: Vec<StreamSsaState> = tasks
            .iter()
            .map(|t| {
                let trie = query_ssa_next_trie(stepper_bin, t, &[], tokenizer)?;
                Ok(StreamSsaState {
                    grammar_tokens: Vec::new(),
                    generated_body: String::new(),
                    bpe_tokens: 0,
                    overrides: 0,
                    done: trie.is_none(),
                    trie,
                    path: Vec::new(),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let mut sw_step_toks = vec![0u32; 16];
        for _step in 0..160 {
            if sw16_streams.iter().all(|s| s.done) {
                break;
            }
            for (slot, st) in sw16_streams.iter_mut().enumerate() {
                if st.done {
                    sw_step_toks[slot] = 0;
                    continue;
                }
                let allowed_ids: Vec<u32> = st
                    .current_node()
                    .map(|n| n.children.keys().copied().collect())
                    .unwrap_or_else(|| vec![0]);
                let (unmasked, chosen) = argmax_cpu_allowed(&cur_logits_b16[slot], &allowed_ids);
                sw_step_toks[slot] = chosen;
                if chosen != unmasked {
                    st.overrides += 1;
                }
                st.bpe_tokens += 1;
                st.path.push(chosen);
                let leaf_opt = st.current_node().and_then(|n| {
                    n.leaf
                        .as_ref()
                        .map(|l| (l.grammar_token.clone(), l.surface.clone()))
                });
                if let Some((gtok, surf)) = leaf_opt {
                    st.grammar_tokens.push(gtok);
                    st.generated_body.push_str(&surf);
                    st.path.clear();
                    st.trie = query_ssa_next_trie(
                        stepper_bin,
                        &tasks[slot],
                        &st.grammar_tokens,
                        tokenizer,
                    )?;
                    if st.trie.is_none() {
                        st.done = true;
                    }
                }
            }
            if sw16_streams.iter().all(|s| s.done) {
                break;
            }
            cur_logits_b16 = swarm
                .forward_last_logits_batch_step(&mut sw_b16_state, &sw_step_toks)
                .map_err(|e| anyhow::anyhow!("swarm batch step B=16: {e}"))?;
        }
        drop(sw_b16_state);
        let _ = swarm.shrink_transient_scratch();
        let sw16_dec_secs = t_sw16.elapsed().as_secs_f64();
        let sw16_ssas: Vec<String> = tasks
            .iter()
            .zip(sw16_streams.iter())
            .map(|(t, s)| format!("{}{}\n", t.fn_header, s.generated_body))
            .collect();
        let sw16_bpe: Vec<usize> = sw16_streams.iter().map(|s| s.bpe_tokens).collect();
        let sw16_ovr: Vec<usize> = sw16_streams.iter().map(|s| s.overrides).collect();
        let sw16_out = compile_and_eval_all_16(
            "swarm_cuda_b16_batched",
            16,
            &tasks,
            sw16_ssas,
            &sw16_bpe,
            &sw16_ovr,
            sw16_dec_secs,
            lower_bin,
            llvm,
            &gcc_bin,
            seed,
        )?;

        let b1_exact_ssa_parity_noble_vs_swarm = nb1_out
            .synthesized_ssas
            .iter()
            .zip(sw1_out.synthesized_ssas.iter())
            .filter(|(a, b)| a == b)
            .count();
        let b16_exact_ssa_parity_noble_vs_swarm = nb16_out
            .synthesized_ssas
            .iter()
            .zip(sw16_out.synthesized_ssas.iter())
            .filter(|(a, b)| a == b)
            .count();
        let b1_vs_b16_noble_exact_parity = nb1_out
            .synthesized_ssas
            .iter()
            .zip(nb16_out.synthesized_ssas.iter())
            .filter(|(a, b)| a == b)
            .count();

        let b1_verified_ratio =
            nb1_out.verified_tasks_per_sec / sw1_out.verified_tasks_per_sec.max(1e-9);
        let b16_verified_ratio =
            nb16_out.verified_tasks_per_sec / sw16_out.verified_tasks_per_sec.max(1e-9);

        let report = json!({
            "masking_mechanism": "software logit masking (SSA-MASK-01 + GPU/CPU vocab mask)",
            "reversed_subtraction_regression": revsub_reg,
            "tasks_total": tasks.len(),
            "arms": {
                "noble_ptx_b1_vec128": arm_outcome_to_json(&nb1_out),
                "swarm_cuda_b1": arm_outcome_to_json(&sw1_out),
                "noble_ptx_b16_batched": arm_outcome_to_json(&nb16_out),
                "swarm_cuda_b16_batched": arm_outcome_to_json(&sw16_out),
            },
            "cross_backend_comparison": {
                "b1_exact_ssa_matches_noble_vs_swarm": b1_exact_ssa_parity_noble_vs_swarm,
                "b16_exact_ssa_matches_noble_vs_swarm": b16_exact_ssa_parity_noble_vs_swarm,
                "noble_b1_vs_b16_exact_ssa_matches": b1_vs_b16_noble_exact_parity,
                "b1_noble_vs_swarm_verified_tasks_per_sec_ratio": b1_verified_ratio,
                "b1_clears_plus_5pct_routing_bar": b1_verified_ratio >= 1.05,
                "b16_noble_vs_swarm_verified_tasks_per_sec_ratio": b16_verified_ratio,
                "b16_clears_95pct_replacement_bar": b16_verified_ratio >= 0.95,
                "b1_noble_vs_swarm_decode_only_ratio": nb1_out.decode_only_verified_tasks_per_sec / sw1_out.decode_only_verified_tasks_per_sec.max(1e-9),
                "b16_noble_vs_swarm_decode_only_ratio": nb16_out.decode_only_verified_tasks_per_sec / sw16_out.decode_only_verified_tasks_per_sec.max(1e-9),
            },
        });
        Ok((report, b1_verified_ratio, b16_verified_ratio))
    }

    // ---- Part 3: Live GB10 `GPU-HW-34` Interleaved 5-Repeat x 128-Step Timing Benchmark ----

    fn bench_noble_once(
        noble: &NobleRwkv1b5S6Engine,
        mode: usize,
        b: usize,
        steps: usize,
        host_roundtrip: bool,
    ) -> Result<(f64, f64)> {
        noble.reset_state(b)?;
        let init_toks: Vec<u32> = (0..b).map(|i| 100 + (i as u32 % 500)).collect();
        let d_ping = noble.d_tok_buf;
        let d_pong = noble.d_tok_buf + (b * 4) as u64;
        let d_val = noble.d_val_buf;
        noble.drv.htod_u32(d_ping, &init_toks)?;

        // Warmup 4 steps
        for w in 0..4 {
            let (di, do_) = if w % 2 == 0 {
                (d_ping, d_pong)
            } else {
                (d_pong, d_ping)
            };
            noble.run_step(mode, b, di, true, true, do_, d_val)?;
        }
        noble.drv.sync()?;

        let elapsed_ms = if !host_roundtrip {
            noble.drv.htod_u32(d_ping, &init_toks)?;
            noble.drv.sync()?;
            let t0 = Instant::now();
            for g in 0..steps {
                let (di, do_) = if g % 2 == 0 {
                    (d_ping, d_pong)
                } else {
                    (d_pong, d_ping)
                };
                noble.run_step(mode, b, di, true, true, do_, d_val)?;
            }
            noble.drv.sync()?;
            t0.elapsed().as_secs_f64() * 1e3
        } else {
            let mut host_toks = init_toks;
            let t0 = Instant::now();
            for _ in 0..steps {
                noble.drv.htod_u32(d_ping, &host_toks)?;
                noble.run_step(mode, b, d_ping, true, true, d_pong, d_val)?;
                noble.drv.sync()?;
                noble.drv.dtoh_u32(&mut host_toks, d_pong)?;
            }
            t0.elapsed().as_secs_f64() * 1e3
        };
        let agg_tok_s = ((b * steps) as f64) * 1000.0 / elapsed_ms.max(1e-9);
        let per_stream_ms = 1000.0 * (b as f64) / agg_tok_s.max(1e-9);
        Ok((agg_tok_s, per_stream_ms))
    }

    fn bench_swarm_once(
        swarm: &mut ResidentRwkv7G1jModel,
        b: usize,
        steps: usize,
    ) -> Result<(f64, f64)> {
        let mut bstate = swarm
            .alloc_gpu_batch_state(b)
            .map_err(|e| anyhow::anyhow!("alloc_gpu_batch_state(B={b}): {e}"))?;
        let mut toks: Vec<u32> = (0..b).map(|i| 100 + (i as u32 % 500)).collect();
        for _ in 0..4 {
            toks = swarm
                .step_gpu_batch_argmax(&mut bstate, &toks)
                .map_err(|e| anyhow::anyhow!("warmup step_gpu_batch_argmax(B={b}): {e}"))?;
        }
        let t0 = Instant::now();
        for _ in 0..steps {
            toks = swarm
                .step_gpu_batch_argmax(&mut bstate, &toks)
                .map_err(|e| anyhow::anyhow!("step_gpu_batch_argmax(B={b}): {e}"))?;
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
        drop(bstate);
        let _ = swarm.shrink_transient_scratch();
        let agg_tok_s = ((b * steps) as f64) * 1000.0 / elapsed_ms.max(1e-9);
        let per_stream_ms = 1000.0 * (b as f64) / agg_tok_s.max(1e-9);
        Ok((agg_tok_s, per_stream_ms))
    }

    fn bench_series_json(b: usize, agg: &[f64], lat_ms: &[f64]) -> Value {
        let per_stream_tok_s: Vec<f64> = agg.iter().map(|&t| t / (b as f64)).collect();
        json!({
            "batch_size": b,
            "aggregate_tok_per_sec": summarize_timing_samples(agg),
            "per_stream_latency_ms_per_tok": summarize_timing_samples(lat_ms),
            "per_stream_tok_per_sec": summarize_timing_samples(&per_stream_tok_s),
        })
    }

    pub fn run_part3_interleaved_tensor_core_bench(
        noble: &NobleRwkv1b5S6Engine,
        swarm: &mut ResidentRwkv7G1jModel,
        repeats: usize,
        bench_steps: usize,
        superopt_ptx_blake3: &str,
    ) -> Result<(Value, f64, f64, f64)> {
        let selftests = noble.run_selftest_mma_and_mask_batch()?;

        // B = 1 interleaved (`Noble vec128` vs `swarm-cuda`)
        let mut nb1_res_agg = Vec::with_capacity(repeats);
        let mut nb1_res_lat = Vec::with_capacity(repeats);
        let mut nb1_e2e_agg = Vec::with_capacity(repeats);
        let mut nb1_e2e_lat = Vec::with_capacity(repeats);
        let mut sw1_agg = Vec::with_capacity(repeats);
        let mut sw1_lat = Vec::with_capacity(repeats);
        for r in 0..repeats {
            if r % 2 == 0 {
                let (a, l) = bench_noble_once(noble, 1, 1, bench_steps, false)?;
                nb1_res_agg.push(a);
                nb1_res_lat.push(l);
                let (ae, le) = bench_noble_once(noble, 1, 1, bench_steps, true)?;
                nb1_e2e_agg.push(ae);
                nb1_e2e_lat.push(le);
                let (sa, sl) = bench_swarm_once(swarm, 1, bench_steps)?;
                sw1_agg.push(sa);
                sw1_lat.push(sl);
            } else {
                let (sa, sl) = bench_swarm_once(swarm, 1, bench_steps)?;
                sw1_agg.push(sa);
                sw1_lat.push(sl);
                let (a, l) = bench_noble_once(noble, 1, 1, bench_steps, false)?;
                nb1_res_agg.push(a);
                nb1_res_lat.push(l);
                let (ae, le) = bench_noble_once(noble, 1, 1, bench_steps, true)?;
                nb1_e2e_agg.push(ae);
                nb1_e2e_lat.push(le);
            }
        }

        // B = 16 interleaved (`Noble batched_b16` vs `swarm-cuda`)
        let mut nb16_res_agg = Vec::with_capacity(repeats);
        let mut nb16_res_lat = Vec::with_capacity(repeats);
        let mut nb16_e2e_agg = Vec::with_capacity(repeats);
        let mut nb16_e2e_lat = Vec::with_capacity(repeats);
        let mut sw16_agg = Vec::with_capacity(repeats);
        let mut sw16_lat = Vec::with_capacity(repeats);
        for r in 0..repeats {
            if r % 2 == 0 {
                let (a, l) = bench_noble_once(noble, 2, 16, bench_steps, false)?;
                nb16_res_agg.push(a);
                nb16_res_lat.push(l);
                let (ae, le) = bench_noble_once(noble, 2, 16, bench_steps, true)?;
                nb16_e2e_agg.push(ae);
                nb16_e2e_lat.push(le);
                let (sa, sl) = bench_swarm_once(swarm, 16, bench_steps)?;
                sw16_agg.push(sa);
                sw16_lat.push(sl);
            } else {
                let (sa, sl) = bench_swarm_once(swarm, 16, bench_steps)?;
                sw16_agg.push(sa);
                sw16_lat.push(sl);
                let (a, l) = bench_noble_once(noble, 2, 16, bench_steps, false)?;
                nb16_res_agg.push(a);
                nb16_res_lat.push(l);
                let (ae, le) = bench_noble_once(noble, 2, 16, bench_steps, true)?;
                nb16_e2e_agg.push(ae);
                nb16_e2e_lat.push(le);
            }
        }

        // B = 64 interleaved (`Noble fp32_unpacked_b64`, `Noble mma_bf16_b64` Tensor Core, `swarm-cuda`)
        let mut nb64_fp32_agg = Vec::with_capacity(repeats);
        let mut nb64_fp32_lat = Vec::with_capacity(repeats);
        let mut nb64_mma_res_agg = Vec::with_capacity(repeats);
        let mut nb64_mma_res_lat = Vec::with_capacity(repeats);
        let mut nb64_mma_e2e_agg = Vec::with_capacity(repeats);
        let mut nb64_mma_e2e_lat = Vec::with_capacity(repeats);
        let mut sw64_agg = Vec::with_capacity(repeats);
        let mut sw64_lat = Vec::with_capacity(repeats);
        for r in 0..repeats {
            let order = r % 3;
            if order == 0 {
                let (a, l) = bench_noble_once(noble, 3, 64, bench_steps, false)?;
                nb64_fp32_agg.push(a);
                nb64_fp32_lat.push(l);
                let (ma, ml) = bench_noble_once(noble, 4, 64, bench_steps, false)?;
                nb64_mma_res_agg.push(ma);
                nb64_mma_res_lat.push(ml);
                let (me, mle) = bench_noble_once(noble, 4, 64, bench_steps, true)?;
                nb64_mma_e2e_agg.push(me);
                nb64_mma_e2e_lat.push(mle);
                let (sa, sl) = bench_swarm_once(swarm, 64, bench_steps)?;
                sw64_agg.push(sa);
                sw64_lat.push(sl);
            } else if order == 1 {
                let (ma, ml) = bench_noble_once(noble, 4, 64, bench_steps, false)?;
                nb64_mma_res_agg.push(ma);
                nb64_mma_res_lat.push(ml);
                let (me, mle) = bench_noble_once(noble, 4, 64, bench_steps, true)?;
                nb64_mma_e2e_agg.push(me);
                nb64_mma_e2e_lat.push(mle);
                let (sa, sl) = bench_swarm_once(swarm, 64, bench_steps)?;
                sw64_agg.push(sa);
                sw64_lat.push(sl);
                let (a, l) = bench_noble_once(noble, 3, 64, bench_steps, false)?;
                nb64_fp32_agg.push(a);
                nb64_fp32_lat.push(l);
            } else {
                let (sa, sl) = bench_swarm_once(swarm, 64, bench_steps)?;
                sw64_agg.push(sa);
                sw64_lat.push(sl);
                let (a, l) = bench_noble_once(noble, 3, 64, bench_steps, false)?;
                nb64_fp32_agg.push(a);
                nb64_fp32_lat.push(l);
                let (ma, ml) = bench_noble_once(noble, 4, 64, bench_steps, false)?;
                nb64_mma_res_agg.push(ma);
                nb64_mma_res_lat.push(ml);
                let (me, mle) = bench_noble_once(noble, 4, 64, bench_steps, true)?;
                nb64_mma_e2e_agg.push(me);
                nb64_mma_e2e_lat.push(mle);
            }
        }

        let nb1_mean = summarize_timing_samples(&nb1_e2e_agg).mean;
        let sw1_mean = summarize_timing_samples(&sw1_agg).mean;
        let nb16_mean = summarize_timing_samples(&nb16_e2e_agg).mean;
        let sw16_mean = summarize_timing_samples(&sw16_agg).mean;
        let nb64_fp32_mean = summarize_timing_samples(&nb64_fp32_agg).mean;
        let nb64_mma_res_mean = summarize_timing_samples(&nb64_mma_res_agg).mean;
        let nb64_mma_e2e_mean = summarize_timing_samples(&nb64_mma_e2e_agg).mean;
        let sw64_mean = summarize_timing_samples(&sw64_agg).mean;

        let b1_ratio = nb1_mean / sw1_mean.max(1e-9);
        let b16_ratio = nb16_mean / sw16_mean.max(1e-9);
        let b64_mma_ratio = nb64_mma_e2e_mean / sw64_mean.max(1e-9);
        let b64_mma_vs_fp32_speedup = nb64_mma_res_mean / nb64_fp32_mean.max(1e-9);

        let report = json!({
            "milestone": "GPU-HW-34",
            "backend_description": "complete 24-layer RWKV inference through Noble's specialized PTX backend",
            "superopt_ptx_blake3": superopt_ptx_blake3,
            "ptx_kernel_count": 20,
            "interleaved_repeats": repeats,
            "steps_per_repeat": bench_steps,
            "warmup_steps": 4,
            "selftests": selftests,
            "b1": {
                "noble_vec128_gpu_resident": bench_series_json(1, &nb1_res_agg, &nb1_res_lat),
                "noble_vec128_host_dispatched": bench_series_json(1, &nb1_e2e_agg, &nb1_e2e_lat),
                "swarm_cuda": bench_series_json(1, &sw1_agg, &sw1_lat),
                "noble_host_dispatched_vs_swarm_ratio": b1_ratio,
                "noble_gpu_resident_vs_swarm_ratio": summarize_timing_samples(&nb1_res_agg).mean / sw1_mean.max(1e-9),
            },
            "b16": {
                "noble_batched_b16_gpu_resident": bench_series_json(16, &nb16_res_agg, &nb16_res_lat),
                "noble_batched_b16_host_dispatched": bench_series_json(16, &nb16_e2e_agg, &nb16_e2e_lat),
                "swarm_cuda": bench_series_json(16, &sw16_agg, &sw16_lat),
                "noble_host_dispatched_vs_swarm_ratio": b16_ratio,
                "noble_gpu_resident_vs_swarm_ratio": summarize_timing_samples(&nb16_res_agg).mean / sw16_mean.max(1e-9),
            },
            "b64": {
                "noble_fp32_unpacked_b64_gpu_resident": bench_series_json(64, &nb64_fp32_agg, &nb64_fp32_lat),
                "noble_mma_bf16_b64_gpu_resident": bench_series_json(64, &nb64_mma_res_agg, &nb64_mma_res_lat),
                "noble_mma_bf16_b64_host_dispatched": bench_series_json(64, &nb64_mma_e2e_agg, &nb64_mma_e2e_lat),
                "swarm_cuda": bench_series_json(64, &sw64_agg, &sw64_lat),
                "noble_mma_bf16_speedup_vs_fp32_unpacked_b64": b64_mma_vs_fp32_speedup,
                "noble_mma_bf16_host_dispatched_vs_swarm_ratio": b64_mma_ratio,
                "noble_mma_bf16_gpu_resident_vs_swarm_ratio": nb64_mma_res_mean / sw64_mean.max(1e-9),
            },
        });

        Ok((report, b1_ratio, b16_ratio, b64_mma_ratio))
    }

    // ---- Part 4: Diverse Distinct Batch Lanes (16/16 & 64/64), 1,024-Step Drift, & 24-Probe Retention ----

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
            .map_err(|e| anyhow::anyhow!("retention swarm generate_greedy_batch: {e}"))?;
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
        noble: &NobleRwkv1b5S6Engine,
        tokenizer: &RwkvTokenizer,
        probes: &[RetentionProbe],
    ) -> Result<(usize, Vec<bool>, Vec<Vec<u32>>, f64)> {
        let t0 = Instant::now();
        let mut passed_vec = Vec::with_capacity(probes.len());
        let mut gen_all = Vec::with_capacity(probes.len());
        let mut passed = 0usize;
        let mut cur = [0u32; 1];
        let mut next = [0u32; 1];
        let d_in = noble.d_tok_buf;
        let d_out = noble.d_tok_buf + 4;
        let d_val = noble.d_val_buf;

        for p in probes {
            let pids = tokenizer.encode(&retention_chat_prompt(&p.prompt));
            noble.reset_state(1)?;
            for (idx, &tok) in pids.iter().enumerate() {
                cur[0] = tok;
                noble.drv.htod_u32(d_in, &cur)?;
                let is_last = idx + 1 == pids.len();
                noble.run_step(1, 1, d_in, is_last, is_last, d_out, d_val)?;
            }
            noble.drv.sync()?;
            noble.drv.dtoh_u32(&mut next, d_out)?;
            let mut gen_toks = Vec::new();
            let mut tok = next[0];
            for _ in 0..64 {
                if tok == 0 {
                    break;
                }
                gen_toks.push(tok);
                cur[0] = tok;
                noble.drv.htod_u32(d_in, &cur)?;
                noble.run_step(1, 1, d_in, true, true, d_out, d_val)?;
                noble.drv.sync()?;
                noble.drv.dtoh_u32(&mut next, d_out)?;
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

    pub fn run_part4_lanes_drift_and_retention(
        noble: &NobleRwkv1b5S6Engine,
        swarm: &mut ResidentRwkv7G1jModel,
        tokenizer: &RwkvTokenizer,
        drift_steps: usize,
    ) -> Result<Value> {
        // ---- 4A. Diverse Distinct Batch Lanes (`16/16` at B=16, `64/64` at B=64 — ZERO repeated prompts!) ----
        let raw_prompts = build_64_distinct_lane_prompts();
        let tokenized_raw: Vec<Vec<u32>> =
            raw_prompts.iter().map(|p| tokenizer.encode(p)).collect();
        let common_len = tokenized_raw
            .iter()
            .map(|v| v.len())
            .min()
            .unwrap_or(8)
            .min(10);
        if common_len < 6 {
            bail!("unexpectedly short common prompt length {common_len}");
        }
        let distinct_prompts: Vec<Vec<u32>> = tokenized_raw
            .into_iter()
            .map(|v| v[..common_len].to_vec())
            .collect();
        let unique_tok_seqs: BTreeSet<Vec<u32>> = distinct_prompts.iter().cloned().collect();
        if unique_tok_seqs.len() != 64 {
            bail!(
                "64 distinct lane prompts collapsed to {} unique token sequences",
                unique_tok_seqs.len()
            );
        }

        let lane_steps = DEFAULT_S6_LANE_DECODE_STEPS;
        // Reference 1: Noble B=1 (`vec128`) on all 64 distinct prompts
        let mut ref_b1_seqs: Vec<Vec<u32>> = Vec::with_capacity(64);
        let mut ref_b1_step0_logits: Vec<Vec<f32>> = Vec::with_capacity(64);
        let mut cur1 = [0u32; 1];
        let mut next1 = [0u32; 1];
        let d_in = noble.d_tok_buf;
        let d_out = noble.d_tok_buf + 4;
        let d_val = noble.d_val_buf;
        for pids in &distinct_prompts {
            noble.reset_state(1)?;
            for (idx, &tok) in pids.iter().enumerate() {
                cur1[0] = tok;
                noble.drv.htod_u32(d_in, &cur1)?;
                let is_last = idx + 1 == pids.len();
                noble.run_step(1, 1, d_in, is_last, is_last, d_out, d_val)?;
            }
            let lg0 = noble.download_logits_slot(0)?;
            noble.drv.dtoh_u32(&mut next1, d_out)?;
            let mut seq = Vec::with_capacity(lane_steps);
            seq.push(next1[0]);
            for _ in 1..lane_steps {
                cur1[0] = *seq.last().unwrap();
                noble.drv.htod_u32(d_in, &cur1)?;
                noble.run_step(1, 1, d_in, true, true, d_out, d_val)?;
                noble.drv.sync()?;
                noble.drv.dtoh_u32(&mut next1, d_out)?;
                seq.push(next1[0]);
            }
            ref_b1_step0_logits.push(lg0);
            ref_b1_seqs.push(seq);
        }

        // Reference 2: `swarm-cuda` on all 64 distinct prompts (via B=64 `generate_greedy_batch` + step-0 logits)
        let mut sw64_state = swarm
            .alloc_gpu_batch_state(64)
            .map_err(|e| anyhow::anyhow!("swarm alloc B=64 lanes: {e}"))?;
        let mut sw64_step0_logits: Vec<Vec<f32>> = Vec::with_capacity(64);
        let mut sw64_seqs: Vec<Vec<u32>> = vec![Vec::with_capacity(lane_steps); 64];
        let mut sw_cur = vec![0u32; 64];
        for t in 0..common_len {
            for slot in 0..64 {
                sw_cur[slot] = distinct_prompts[slot][t];
            }
            if t + 1 == common_len {
                sw64_step0_logits = swarm
                    .forward_last_logits_batch_step(&mut sw64_state, &sw_cur)
                    .map_err(|e| anyhow::anyhow!("swarm B=64 prefill last step: {e}"))?;
                for slot in 0..64 {
                    let top = sw64_step0_logits[slot]
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.total_cmp(b.1))
                        .map(|(i, _)| i as u32)
                        .unwrap_or(0);
                    sw_cur[slot] = top;
                    sw64_seqs[slot].push(top);
                }
            } else {
                let _ = swarm
                    .step_gpu_batch_argmax(&mut sw64_state, &sw_cur)
                    .map_err(|e| anyhow::anyhow!("swarm B=64 prefill step {t}: {e}"))?;
            }
        }
        for _ in 1..lane_steps {
            sw_cur = swarm
                .step_gpu_batch_argmax(&mut sw64_state, &sw_cur)
                .map_err(|e| anyhow::anyhow!("swarm B=64 decode step: {e}"))?;
            for slot in 0..64 {
                sw64_seqs[slot].push(sw_cur[slot]);
            }
        }
        drop(sw64_state);
        let _ = swarm.shrink_transient_scratch();

        // Helper to evaluate ALL `b` distinct lanes on Noble mode (`2=b16`, `3=b64_fp32`, `4=b64_mma`)
        let eval_noble_distinct_batch = |mode: usize, b: usize, label: &str| -> Result<Value> {
            noble.reset_state(b)?;
            let d_bi = noble.d_tok_buf;
            let d_bo = noble.d_tok_buf + (b * 4) as u64;
            let d_bv = noble.d_val_buf;
            let mut cur = vec![0u32; b];
            let mut next = vec![0u32; b];
            let mut step0_logits: Vec<Vec<f32>> = Vec::with_capacity(b);
            let mut seqs: Vec<Vec<u32>> = vec![Vec::with_capacity(lane_steps); b];

            // ALL `b` distinct prompts run 100% inside batched kernels for BOTH prefill AND decode!
            for t in 0..common_len {
                for slot in 0..b {
                    cur[slot] = distinct_prompts[slot][t];
                }
                noble.drv.htod_u32(d_bi, &cur)?;
                let is_last = t + 1 == common_len;
                noble.run_step(mode, b, d_bi, is_last, is_last, d_bo, d_bv)?;
                if is_last {
                    noble.drv.sync()?;
                    noble.drv.dtoh_u32(&mut next, d_bo)?;
                    for slot in 0..b {
                        step0_logits.push(noble.download_logits_slot(slot)?);
                        seqs[slot].push(next[slot]);
                    }
                }
            }
            for _ in 1..lane_steps {
                noble.drv.htod_u32(d_bi, &next)?;
                noble.run_step(mode, b, d_bi, true, true, d_bo, d_bv)?;
                noble.drv.sync()?;
                noble.drv.dtoh_u32(&mut next, d_bo)?;
                for slot in 0..b {
                    seqs[slot].push(next[slot]);
                }
            }

            let mut lanes_exact_b1 = 0usize;
            let mut lanes_exact_swarm = 0usize;
            let mut toks_exact_b1 = 0usize;
            let mut toks_exact_swarm = 0usize;
            let mut min_cos_b1 = 1.0f64;
            let mut max_abs_b1 = 0.0f64;
            let mut min_cos_swarm = 1.0f64;
            let mut max_abs_swarm = 0.0f64;
            let mut step0_top1_b1 = 0usize;
            let mut step0_top1_swarm = 0usize;

            for slot in 0..b {
                let (c1, m1, ta1, tb1) =
                    logit_stats(&step0_logits[slot], &ref_b1_step0_logits[slot]);
                min_cos_b1 = min_cos_b1.min(c1);
                max_abs_b1 = max_abs_b1.max(m1);
                if ta1 == tb1 {
                    step0_top1_b1 += 1;
                }
                let (cs, ms, tas, tbs) =
                    logit_stats(&step0_logits[slot], &sw64_step0_logits[slot]);
                min_cos_swarm = min_cos_swarm.min(cs);
                max_abs_swarm = max_abs_swarm.max(ms);
                if tas == tbs {
                    step0_top1_swarm += 1;
                }
                let eq_b1 = seqs[slot]
                    .iter()
                    .zip(ref_b1_seqs[slot].iter())
                    .filter(|(x, y)| x == y)
                    .count();
                let eq_sw = seqs[slot]
                    .iter()
                    .zip(sw64_seqs[slot].iter())
                    .filter(|(x, y)| x == y)
                    .count();
                toks_exact_b1 += eq_b1;
                toks_exact_swarm += eq_sw;
                if eq_b1 == lane_steps {
                    lanes_exact_b1 += 1;
                }
                if eq_sw == lane_steps {
                    lanes_exact_swarm += 1;
                }
            }

            let total_tokens = b * lane_steps;
            Ok(json!({
                "variant": label,
                "batch_size": b,
                "distinct_prompts_verified": b,
                "repeated_prompts": 0,
                "common_prefill_tokens": common_len,
                "decode_steps_per_lane": lane_steps,
                "total_tokens": total_tokens,
                "step0_min_cos_vs_noble_b1": min_cos_b1,
                "step0_max_abs_vs_noble_b1": max_abs_b1,
                "step0_top1_matches_vs_noble_b1": step0_top1_b1,
                "step0_min_cos_vs_swarm": min_cos_swarm,
                "step0_max_abs_vs_swarm": max_abs_swarm,
                "step0_top1_matches_vs_swarm": step0_top1_swarm,
                "lanes_exact_vs_noble_b1": lanes_exact_b1,
                "lanes_exact_vs_swarm": lanes_exact_swarm,
                "tokens_exact_vs_noble_b1": toks_exact_b1,
                "tokens_exact_vs_swarm": toks_exact_swarm,
                "token_agreement_vs_noble_b1": (toks_exact_b1 as f64) / (total_tokens as f64),
                "token_agreement_vs_swarm": (toks_exact_swarm as f64) / (total_tokens as f64),
                "zero_cross_lane_contamination": min_cos_b1 >= 0.9999 && step0_top1_b1 == b,
            }))
        };

        let lanes_b16 = eval_noble_distinct_batch(2, 16, "noble_batched_b16")?;
        let lanes_b64_fp32 = eval_noble_distinct_batch(3, 64, "noble_fp32_unpacked_b64")?;
        let lanes_b64_mma = eval_noble_distinct_batch(4, 64, "noble_mma_bf16_b64")?;

        // ---- 4B. `1,024`-Step Long-Horizon Common-Prefix State Drift ----
        let corpus_text = build_long_horizon_corpus_text();
        let corpus_ids = tokenizer.encode(&corpus_text);
        if corpus_ids.len() < drift_steps {
            bail!(
                "long-horizon corpus tokenized to only {} tokens (< {})",
                corpus_ids.len(),
                drift_steps
            );
        }
        let stream_ids = &corpus_ids[..drift_steps];
        let checkpoints: Vec<usize> = [1usize, 64, 256, 512, drift_steps]
            .into_iter()
            .filter(|&s| s <= drift_steps)
            .collect();

        noble.reset_state(1)?;
        let mut sw_drift_state = swarm
            .alloc_gpu_batch_state(1)
            .map_err(|e| anyhow::anyhow!("swarm alloc drift B=1: {e}"))?;

        let mut drift_top1_matches = 0usize;
        let mut drift_min_cos = 1.0f64;
        let mut drift_cos_sum = 0.0f64;
        let mut drift_max_abs = 0.0f64;
        let mut first_top1_mismatch_step: Option<usize> = None;
        let mut checkpoint_reports = Vec::new();
        let mut last_top_noble = 0u32;
        let mut last_top_swarm = 0u32;

        let t_drift0 = Instant::now();
        for (idx, &tok) in stream_ids.iter().enumerate() {
            let step = idx + 1;
            cur1[0] = tok;
            noble.drv.htod_u32(d_in, &cur1)?;
            noble.run_step(1, 1, d_in, true, false, 0, 0)?;
            let n_lg = noble.download_logits_slot(0)?;
            let s_lg = swarm
                .forward_last_logits_gpu_step(&mut sw_drift_state, tok)
                .map_err(|e| anyhow::anyhow!("swarm drift step {step}: {e}"))?;
            let (cos, m_abs, tn, ts) = logit_stats(&n_lg, &s_lg);
            last_top_noble = tn;
            last_top_swarm = ts;
            drift_min_cos = drift_min_cos.min(cos);
            drift_cos_sum += cos;
            drift_max_abs = drift_max_abs.max(m_abs);
            if tn == ts {
                drift_top1_matches += 1;
            } else if first_top1_mismatch_step.is_none() {
                first_top1_mismatch_step = Some(step);
            }

            if checkpoints.contains(&step) {
                let (n_att, n_ffn, n_h) = noble.download_full_state_b1()?;
                let s_st = swarm
                    .download_state_from_batch_slot(&sw_drift_state, 0)
                    .map_err(|e| anyhow::anyhow!("swarm download drift state step {step}: {e}"))?;
                let sf = compare_detailed_24l_state(&n_att, &n_ffn, &n_h, &s_st);
                let layer_entry = |l: usize| {
                    json!({
                        "layer": l,
                        "wkv_h_cos": sf.layers[l].cos,
                        "wkv_h_min_head_cos": sf.layers[l].min_head_cos,
                        "wkv_h_max_abs": sf.layers[l].max_abs,
                    })
                };
                checkpoint_reports.push(json!({
                    "step": step,
                    "cumulative_top1_matches": drift_top1_matches,
                    "cumulative_top1_agreement": (drift_top1_matches as f64) / (step as f64),
                    "step_logit_cos": cos,
                    "step_logit_max_abs": m_abs,
                    "att_shift_cos": sf.att_cos,
                    "att_shift_max_abs": sf.att_max_abs,
                    "ffn_shift_cos": sf.ffn_cos,
                    "ffn_shift_max_abs": sf.ffn_max_abs,
                    "wkv_h_global_cos": sf.wkv_global_cos,
                    "wkv_h_min_layer_cos": sf.wkv_min_layer_cos,
                    "wkv_h_max_abs": sf.wkv_max_abs,
                    "layers_sampled": {
                        "L0": layer_entry(0),
                        "L7": layer_entry(7),
                        "L15": layer_entry(15),
                        "L23": layer_entry(23),
                    },
                }));
            }
        }

        // Free-running 32-token greedy continuation right after the 1,024-step common prefix!
        let free_horizon = 32usize;
        let mut noble_free = Vec::with_capacity(free_horizon);
        let mut swarm_free = Vec::with_capacity(free_horizon);
        noble_free.push(last_top_noble);
        swarm_free.push(last_top_swarm);
        for _ in 1..free_horizon {
            let nt = *noble_free.last().unwrap();
            cur1[0] = nt;
            noble.drv.htod_u32(d_in, &cur1)?;
            noble.run_step(1, 1, d_in, true, true, d_out, d_val)?;
            noble.drv.sync()?;
            noble.drv.dtoh_u32(&mut next1, d_out)?;
            noble_free.push(next1[0]);

            let st = *swarm_free.last().unwrap();
            let sw_nxt = swarm
                .step_gpu_batch_argmax(&mut sw_drift_state, &[st])
                .map_err(|e| anyhow::anyhow!("swarm post-1024 free step: {e}"))?;
            swarm_free.push(sw_nxt[0]);
        }
        drop(sw_drift_state);
        let _ = swarm.shrink_transient_scratch();
        let drift_wall_secs = t_drift0.elapsed().as_secs_f64();

        let post_1024_free_matches = noble_free
            .iter()
            .zip(swarm_free.iter())
            .filter(|(a, b)| a == b)
            .count();
        let drift_top1_agreement = (drift_top1_matches as f64) / (drift_steps as f64);

        // ---- 4C. Independent 24-Probe Retention Check (12 Original + 12 Fresh Probes) ----
        let orig_12 = build_eval_retention_probes();
        let fresh_12 = build_s6_fresh_12_retention_probes();
        let mut all_24 = Vec::with_capacity(24);
        all_24.extend(orig_12.iter().cloned());
        all_24.extend(fresh_12.iter().cloned());

        let (n_pass_all, n_vec_all, n_ids_all, n_ret_secs) =
            eval_retention_noble_vec128(noble, tokenizer, &all_24)?;
        let (s_pass_all, s_vec_all, s_ids_all, s_ret_secs) =
            eval_retention_swarm(swarm, tokenizer, &all_24)?;

        let orig_n_pass = n_vec_all[..12].iter().filter(|&&b| b).count();
        let orig_s_pass = s_vec_all[..12].iter().filter(|&&b| b).count();
        let orig_exact_tok = n_ids_all[..12]
            .iter()
            .zip(s_ids_all[..12].iter())
            .filter(|(a, b)| a == b)
            .count();
        let fresh_n_pass = n_vec_all[12..].iter().filter(|&&b| b).count();
        let fresh_s_pass = s_vec_all[12..].iter().filter(|&&b| b).count();
        let fresh_exact_tok = n_ids_all[12..]
            .iter()
            .zip(s_ids_all[12..].iter())
            .filter(|(a, b)| a == b)
            .count();

        Ok(json!({
            "diverse_distinct_batch_lanes": {
                "unique_prompts_generated": 64,
                "common_prefill_tokens": common_len,
                "b16": lanes_b16,
                "b64_fp32_unpacked": lanes_b64_fp32,
                "b64_mma_bf16": lanes_b64_mma,
            },
            "long_horizon_state_drift": {
                "drift_steps": drift_steps,
                "stream_blake3": blake3::hash(
                    &stream_ids.iter().flat_map(|t| t.to_le_bytes()).collect::<Vec<u8>>()
                ).to_hex().to_string(),
                "top1_matches": drift_top1_matches,
                "top1_agreement": drift_top1_agreement,
                "clears_99_9pct_target": drift_top1_agreement >= 0.999,
                "first_top1_mismatch_step": first_top1_mismatch_step,
                "min_logit_cos": drift_min_cos,
                "mean_logit_cos": drift_cos_sum / (drift_steps as f64),
                "max_logit_abs_diff": drift_max_abs,
                "checkpoints": checkpoint_reports,
                "post_horizon_free_greedy_32": {
                    "steps": free_horizon,
                    "token_matches": post_1024_free_matches,
                    "exact_sequence_match": noble_free == swarm_free,
                },
                "wall_secs": drift_wall_secs,
            },
            "retention_24_probe_parity": {
                "original_12": {
                    "noble_passed": orig_n_pass,
                    "swarm_passed": orig_s_pass,
                    "total": 12,
                    "exact_token_seq_matches_vs_swarm": orig_exact_tok,
                    "noble_per_probe": &n_vec_all[..12],
                    "swarm_per_probe": &s_vec_all[..12],
                },
                "fresh_12": {
                    "noble_passed": fresh_n_pass,
                    "swarm_passed": fresh_s_pass,
                    "total": 12,
                    "exact_token_seq_matches_vs_swarm": fresh_exact_tok,
                    "noble_per_probe": &n_vec_all[12..],
                    "swarm_per_probe": &s_vec_all[12..],
                },
                "combined_24": {
                    "noble_passed": n_pass_all,
                    "swarm_passed": s_pass_all,
                    "total": 24,
                    "exact_token_seq_matches_vs_swarm": orig_exact_tok + fresh_exact_tok,
                    "noble_wall_secs": n_ret_secs,
                    "swarm_wall_secs": s_ret_secs,
                },
            },
        }))
    }
}

// ---------------------------------------------------------------------------
// Top-Level Wave S6 Entrypoint
// ---------------------------------------------------------------------------

pub fn run_noble_rwkv1b5_qualify_s6(cfg: &NobleRwkv1b5QualifyS6Config) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    assert_writable_s6_evidence_path(&cfg.out_path, "wave_s6_evidence_out")?;
    if cfg.gpu_wall_cap_secs > DEFAULT_S6_HARD_GPU_CAP_SECS {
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
    let gcc_bin = find_tool_in_path_or_store("gcc", &["gcc-wrapper-"])
        .ok_or_else(|| anyhow::anyhow!("gcc not found for Wave S6 native ARM64 checks"))?;

    // Emit `GPU-HW-34` 20-kernel tensor-superopt PTX bundle from `noble-gpu-lower @ d44de366`
    let (rc_sup, art_super) = invoke_json_tool(
        lower_bin,
        &json!({ "mode": "emit-rwkv7-tensor-superopt" }),
    )?;
    if rc_sup != 0 {
        bail!("emit-rwkv7-tensor-superopt failed: {art_super}");
    }

    // Run CPU/ARM64 Part 2 (`GPU-HW-36/42B` hardened `verify-elf` + 3 tamper controls)
    let part2_verify_elf = run_part2_hardened_verify_elf(lower_bin, &llvm, cfg.seed)?;

    if cfg.pre_gpu_only {
        let revsub_reg =
            run_live_reversed_subtraction_regression(lower_bin, &llvm, &gcc_bin, cfg.seed)?;
        let report = sort_json_value(&json!({
            "format": WAVE_S6_FORMAT,
            "status": "pre_gpu_verified",
            "enabled": true,
            "pre_gpu_only": true,
            "timestamp_utc": Utc::now().to_rfc3339(),
            "regime": "spec_oracle_and_24l_noble_ptx_tensor_core_qualification",
            "noble_commit": cfg.noble_commit,
            "noble_gpu_lower_bin_sha256": lower_sha256,
            "noble_stepper_bin_sha256": stepper_sha256,
            "superopt_ptx_blake3": art_super["ptx_blake3"],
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
            "part1_reversed_subtraction_regression": revsub_reg,
            "part2_hardened_verify_elf": part2_verify_elf,
        }));
        assert_no_s6_host_leaks(&report)?;
        return Ok(report);
    }

    #[cfg(not(feature = "cuda"))]
    {
        let _ = (art_super, gcc_bin);
        bail!("Wave S6 live GPU execution requires building with `--features cuda`");
    }

    #[cfg(feature = "cuda")]
    {
        let _ = gcc_bin;
        let rwkv7_dir = cfg
            .rwkv7_dir
            .as_deref()
            .ok_or_else(|| anyhow::anyhow!("--rwkv7-dir is required for live GPU qualification"))?;
        let superopt_ptx = art_super["ptx_source"]
            .as_str()
            .ok_or_else(|| anyhow::anyhow!("missing ptx_source in emit-rwkv7-tensor-superopt"))?;
        let superopt_ptx_blake3 = art_super["ptx_blake3"].as_str().unwrap_or_default();

        let mode = if cfg.require_cuda {
            BackendMode::Cuda
        } else {
            BackendMode::Auto
        };
        let engine = SwarmGpuEngine::new(mode).map_err(|e| anyhow::anyhow!("CUDA init: {e}"))?;
        if !engine.is_cuda() {
            bail!("Wave S6 requires live CUDA GPU execution");
        }
        let ctx = engine
            .cuda_context()
            .ok_or_else(|| anyhow::anyhow!("CUDA context unavailable"))?;
        let device_name = engine.device_name().to_string();
        let cc = engine.compute_capability().unwrap_or((0, 0));

        let t_gpu = Instant::now();
        let noble = gpu_runtime::NobleRwkv1b5S6Engine::load(ctx, rwkv7_dir, superopt_ptx)?;
        let mut swarm =
            ResidentRwkv7G1jModel::load_safetensors_dir(&engine, rwkv7_dir, None, None, 1.0)
                .map_err(|e| anyhow::anyhow!("load RWKV7-G1j-1.5B swarm-cuda: {e}"))?;
        swarm
            .load_lm_head(rwkv7_dir)
            .map_err(|e| anyhow::anyhow!("load RWKV7-G1j-1.5B lm_head: {e}"))?;
        let tokenizer = RwkvTokenizer::from_g1j_file(&rwkv7_dir.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("load RWKV7 tokenizer: {e}"))?;

        let (part1_ssa, b1_verified_ratio, b16_verified_ratio) =
            gpu_runtime::run_part1_16task_ssa_mask_shootout(
                &noble,
                &mut swarm,
                &tokenizer,
                stepper_bin,
                lower_bin,
                &llvm,
                cfg.seed,
            )?;

        let (part3_bench, b1_raw_ratio, b16_raw_ratio, b64_mma_raw_ratio) =
            gpu_runtime::run_part3_interleaved_tensor_core_bench(
                &noble,
                &mut swarm,
                cfg.bench_repeats,
                cfg.bench_steps,
                superopt_ptx_blake3,
            )?;

        let part4_qual = gpu_runtime::run_part4_lanes_drift_and_retention(
            &noble,
            &mut swarm,
            &tokenizer,
            cfg.drift_steps,
        )?;

        let gpu_wall_secs = t_gpu.elapsed().as_secs_f64();
        if gpu_wall_secs > cfg.gpu_wall_cap_secs {
            bail!(
                "Wave S6 GPU wall time {gpu_wall_secs:.2}s exceeded cap {:.1}s",
                cfg.gpu_wall_cap_secs
            );
        }

        let routing_verdict = evaluate_routing_verdict(
            b1_verified_ratio,
            b1_raw_ratio,
            b16_verified_ratio,
            b16_raw_ratio,
            b64_mma_raw_ratio,
        );

        let report = sort_json_value(&json!({
            "format": WAVE_S6_FORMAT,
            "status": "ok",
            "enabled": true,
            "pre_gpu_only": false,
            "timestamp_utc": Utc::now().to_rfc3339(),
            "regime": "spec_oracle_and_24l_noble_ptx_tensor_core_qualification",
            "scope_qualifier": "Live NVIDIA GB10 CUDA + ARM64 hardware qualification: independent spec-oracle SSA-MASK-01 (software logit masking) across 16 tasks, hardened GPU-HW-36/42B metadata + exec-section integrity receipt verify-elf, and complete 24-layer RWKV inference through Noble's specialized PTX backend (noble-lang @ d44de366 GPU-HW-34 BF16 mma.sync Tensor Core, 5-repeat interleaved timing, 16/16 & 64/64 distinct lanes, 1024-step drift, 24-probe retention) vs. handwritten swarm-cuda on RWKV7-G1j-1.5B",
            "noble_commit": cfg.noble_commit,
            "noble_gpu_lower_bin_sha256": lower_sha256,
            "noble_stepper_bin_sha256": stepper_sha256,
            "rsilab_commit": cfg.rsilab_commit,
            "gpu_device": device_name,
            "gpu_compute_capability": format!("sm_{}{}", cc.0, cc.1),
            "rwkv7_safetensors_header_sha256": noble.safetensors_header_sha256,
            "noble_1b5_weights_bytes": noble.weights_bytes,
            "noble_1b5_weights_load_secs": noble.load_secs,
            "seed": cfg.seed,
            "bench_repeats": cfg.bench_repeats,
            "bench_steps": cfg.bench_steps,
            "drift_steps": cfg.drift_steps,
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
            "routing_verdict": routing_verdict,
            "part1_spec_oracle_and_ssa_mask": part1_ssa,
            "part2_hardened_verify_elf": part2_verify_elf,
            "part3_interleaved_tensor_core_bench": part3_bench,
            "part4_lanes_drift_and_retention": part4_qual,
        }));

        assert_no_s6_host_leaks(&report)?;
        if let Some(parent) = cfg.out_path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&cfg.out_path, serde_json::to_string_pretty(&report)? + "\n")?;
        Ok(report)
    }
}

// ---------------------------------------------------------------------------
// Unit Tests (Default-off, Leak/Write Firewalls, Reversed-Subtraction Spec Oracle,
//             16-Task Spec Oracles, Timing CI, Routing, Hardened ELF Binding)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_s6_disabled_report_governance_invariants() {
        let rep = disabled_report();
        assert_eq!(rep["status"], "disabled_default_off");
        assert_eq!(rep["enabled"], false);
        assert_eq!(rep["campaign_alpha_spent"], 0.0);
        assert_eq!(rep["optimizer_updates"], 0);
        assert_eq!(rep["teacher_calls"], 0);
        assert_eq!(rep["python_in_inference_or_training"], false);
        assert_eq!(rep["noble_repo_writes"], 0);
        assert_eq!(rep["noble_commit"], DEFAULT_S6_NOBLE_COMMIT);
        assert_no_s6_host_leaks(&rep).unwrap();
    }

    #[test]
    fn test_s6_leak_and_write_path_firewalls() {
        assert!(
            assert_writable_s6_evidence_path(Path::new(DEFAULT_S6_OUT_PATH), "evidence").is_ok()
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
                assert_writable_s6_evidence_path(Path::new(bad), "test").is_err(),
                "must refuse protected path `{bad}`"
            );
        }

        let clean = json!({"device": "NVIDIA GB10", "status": "ok"});
        assert!(assert_no_s6_host_leaks(&clean).is_ok());

        let leaks = [
            json!({"ip": concat!("192", ".", "168", ".", "1.234")}),
            json!({"ts": concat!("100", ".", "64", ".", "0.10")}),
            json!({"host": concat!("spark", "-", "0001")}),
            json!({"path": concat!("/", "tmp", "/wave-s6-noble")}),
            json!({"home": concat!("/", "home", "/user/model")}),
            json!({"store": concat!("/", "nix", "/", "store", "/abc-llvm")}),
        ];
        for leak in leaks {
            assert!(
                assert_no_s6_host_leaks(&leak).is_err(),
                "leak firewall must reject {leak}"
            );
        }
    }

    #[test]
    fn test_reversed_subtraction_regression_fails_spec_oracle() {
        // Exact Wave S5 buggy `affine_mix_3` (`i64.sub %c, %t1` instead of `i64.sub %t1, %c`)
        let got_spot =
            eval_scalar_ssa_ref(BUGGY_AFFINE_MIX_3_SSA, &[("%a", 1), ("%b", 2), ("%c", 3)])
                .unwrap();
        let exp_spot = spec_affine_mix_3(1, 2, 3);
        assert_eq!(got_spot, -4);
        assert_eq!(exp_spot, 4);
        assert_ne!(
            got_spot, exp_spot,
            "buggy reversed subtraction MUST fail independent spec oracle"
        );

        // Verify across 1,024 deterministic vectors that buggy SSA fails spec oracle cleanly
        let mut s = DEFAULT_S6_SEED ^ 0x1337;
        let mut spec_matches = 0usize;
        for idx in 0..1_024 {
            let (a, b, c) = if idx == 0 {
                (1i64, 2i64, 3i64)
            } else {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (
                    (s as i64) >> 16,
                    ((s.rotate_left(19)) as i64) >> 16,
                    ((s.rotate_left(37)) as i64) >> 16,
                )
            };
            let got = eval_scalar_ssa_ref(
                BUGGY_AFFINE_MIX_3_SSA,
                &[("%a", a), ("%b", b), ("%c", c)],
            )
            .unwrap();
            if got == spec_affine_mix_3(a, b, c) {
                spec_matches += 1;
            }
        }
        assert!(
            spec_matches < 10,
            "buggy reversed subtraction must fail spec oracle across 1,024 vectors (got {spec_matches})"
        );
    }

    #[test]
    fn test_all_16_task_spec_oracles_match_canonical_ssa() {
        let tasks = build_s6_16_tasks();
        assert_eq!(tasks.len(), 16);
        let unique_ids: BTreeSet<&str> = tasks.iter().map(|t| t.id).collect();
        assert_eq!(unique_ids.len(), 16);

        for task in &tasks {
            match task.oracle {
                TaskSpecOracle::Scalar2(f) => {
                    for (a, b) in [(1, 2), (-7, 13), (0, 0), (1024, -512)] {
                        let got = eval_scalar_ssa_ref(
                            task.canonical_ssa,
                            &[("%a", a), ("%b", b)],
                        )
                        .unwrap();
                        assert_eq!(got, f(a, b), "canonical SSA mismatch for `{}`", task.id);
                    }
                }
                TaskSpecOracle::Scalar3(f) => {
                    for (a, b, c) in [(1, 2, 3), (-5, 11, -17), (0, 0, 0), (300, -40, 9)] {
                        let got = eval_scalar_ssa_ref(
                            task.canonical_ssa,
                            &[("%a", a), ("%b", b), ("%c", c)],
                        )
                        .unwrap();
                        assert_eq!(got, f(a, b, c), "canonical SSA mismatch for `{}`", task.id);
                    }
                }
                TaskSpecOracle::BufLoop(f) => {
                    let init = vec![0i64, 1, -5, 17, 1024, -999, 42, 255];
                    let (ret_v, out_buf) = eval_buf_loop_ssa_ref(task.canonical_ssa, &init).unwrap();
                    assert_eq!(ret_v, init.len() as i64);
                    for (i, (&x, &got)) in init.iter().zip(out_buf.iter()).enumerate() {
                        assert_eq!(
                            got,
                            f(x, i as i64),
                            "canonical buf SSA mismatch for `{}` at idx {i}",
                            task.id
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_timing_stats_and_routing_bars() {
        let stats = summarize_timing_samples(&[100.0, 102.0, 98.0, 101.0, 99.0]);
        assert_eq!(stats.n, 5);
        assert!((stats.mean - 100.0).abs() < 1e-9);
        assert!((stats.median - 100.0).abs() < 1e-9);
        assert!((stats.std - (2.5f64).sqrt()).abs() < 1e-9);
        assert!(stats.ci95_low < stats.mean && stats.ci95_high > stats.mean);

        let v1 = evaluate_routing_verdict(1.06, 1.09, 0.72, 0.71, 0.94);
        assert!(v1.b1_route_to_noble);
        assert!(!v1.b16_replace_swarm_cuda);
        assert!(!v1.b64_replace_swarm_cuda);

        let v2 = evaluate_routing_verdict(1.04, 1.09, 0.96, 0.96, 0.97);
        assert!(!v2.b1_route_to_noble);
        assert!(v2.b16_replace_swarm_cuda);
        assert!(v2.b64_replace_swarm_cuda);
    }

    #[test]
    fn test_hardened_verify_elf_theorem_binding_rejects_mismatch() {
        let bad_report = json!({
            "verified": true,
            "code": "OK",
            "text_blake3": "abc",
            "exec_sections_blake3": "def",
            "certificate": {
                "lean_theorem": "BogusTheorem.unproven_noalias"
            }
        });
        let err = check_verify_elf_hardened_binding(
            &bad_report,
            b"unused",
            EXPECTED_LEAN_NOALIAS_THEOREM,
        )
        .unwrap_err();
        assert_eq!(err.0, "E_THEOREM_MISMATCH");

        let prompts = build_64_distinct_lane_prompts();
        assert_eq!(prompts.len(), 64);
        let uniq: BTreeSet<String> = prompts.into_iter().collect();
        assert_eq!(uniq.len(), 64);
    }
}
