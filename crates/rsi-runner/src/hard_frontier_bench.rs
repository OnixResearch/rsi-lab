#![forbid(unsafe_code)]

//! Wave H1 (`hard-frontier-bench`): Hard Non-Saturated Externally Grounded Frontier Benchmark
//! Suite (`HumanEval+` Real External Adversarial Slice `N = 48` / Full `164` + `compiler-lab`
//! 64-Bit Wrapping/Bit-Twiddling Suite `N = 24` via real `rustc -O2` + Multi-File Rust SWE
//! Algorithmic Bug-Fix Suite `N = 16` via real `rustc --test -O` + Randomized Property Tests).
//!
//! Strictly default-off (`--enable-experiment`), `0.0` existing-campaign `alpha`,
//! `optimizer_updates = 0`, `teacher_calls = 0`, zero mutations to active campaign ledgers,
//! `VAL`, lockboxes, or production bundle (`runs/coord/r2/best/bundle`).
//!
//! Zero host-local paths or IPs appear in committed code or output JSONs; all dataset,
//! manifest, model, and server locations are supplied via CLI flags.

use crate::autonomous_loop::assert_writable_autonomous_loop_dir;
use crate::backend::sort_json_value;
#[cfg(feature = "cuda")]
use crate::cross_model_lockbox::{Qwen3BatchCompleter, Qwen3LiveBatchClient};
use crate::cross_model_lockbox::{ModelTelemetry, assert_writable_cross_model_out_path};
#[cfg(any(feature = "cuda", test))]
use crate::grow_consolidate::exact_mcnemar_two_sided;
use crate::grow_consolidate::assert_no_host_local_paths;
#[cfg(feature = "cuda")]
use crate::rwkv_walls::Rwkv7GpuSolver;
use crate::skill_cache::LlmSolveOutput;
use anyhow::{Context, Result, bail};
use rsi_compiler::{sha256_bytes, sha256_file};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

pub const HARD_FRONTIER_BENCH_FORMAT: &str = "rwkv-clm-hard-frontier-bench/1";
pub const HARD_FRONTIER_BENCH_RESULTS_FILE: &str = "WAVE_H1_HARD_FRONTIER_RESULTS.json";
pub const DEFAULT_H1_RUN_ROOT: &str = "runs/wave-h1/20261129-hard-frontier-bench";
pub const DEFAULT_H1_DATASET_DIR: &str = "runs/benchmarks/external";
pub const DEFAULT_H1_MANIFEST_PATH: &str = "configs/benchmarks/h1_humaneval_plus_manifest.json";
pub const DEFAULT_H1_WALL_CAP_SECS: f64 = 1500.0;
pub const DEFAULT_H1_DEV_GPU_HARD_CAP_SECS: f64 = 1800.0;
pub const DEFAULT_H1_SUBPROCESS_TIMEOUT_SECS: u64 = 5;
pub const DEFAULT_H1_RUSTC_COMPILE_TIMEOUT_SECS: u64 = 5;
pub const DEFAULT_H1_SANDBOX_MEM_MB: u64 = 512;
pub const DEFAULT_H1_MAX_NEW_TOKENS: usize = 640;
pub const DEFAULT_H1_RWKV7_MAX_NEW_TOKENS: usize = 448;
pub const DEFAULT_H1_INKLING_PARALLEL_SLOTS: usize = 8;
pub const DEFAULT_H1_QWEN3_BATCH_SIZE: usize = 8;
pub const DEFAULT_H1_DIFF_FUZZ_PROBES: usize = 16;
pub const DEFAULT_H1_TRACK_B_EDGE_VECTORS: usize = 128;
pub const DEFAULT_H1_COMPILER_LAB_COMMIT: &str = "994652b1";
pub const DEFAULT_H1_PYTHON_BIN: &str = "python3";
pub const DEFAULT_H1_RUSTC_BIN: &str = "rustc";

static SANDBOX_COUNTER: AtomicU64 = AtomicU64::new(0);

// ---------------------------------------------------------------------------
// Configuration, Default-Off Contract & Path/IP Leak Firewall
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardFrontierBenchConfig {
    pub enabled: bool,
    pub pre_gpu_only: bool,
    pub full_humaneval_plus: bool,
    pub run_root: PathBuf,
    pub results_out: Option<PathBuf>,
    pub dataset_dir: PathBuf,
    pub manifest_path: PathBuf,
    pub rwkv7_dir: Option<PathBuf>,
    pub qwen3_dir: Option<PathBuf>,
    pub llama_url: Option<String>,
    pub max_rwkv7_layers: Option<usize>,
    pub max_qwen3_layers: Option<usize>,
    pub require_cuda: bool,
    pub max_new_tokens: usize,
    pub rwkv7_max_new_tokens: usize,
    pub inkling_parallel_slots: usize,
    pub qwen3_batch_size: usize,
    pub diff_fuzz_probes: usize,
    pub subprocess_timeout_secs: u64,
    pub rustc_compile_timeout_secs: u64,
    pub sandbox_mem_mb: u64,
    pub gpu_wall_cap_secs: f64,
    pub python_bin: String,
    pub rustc_bin: String,
    pub rsilab_commit: String,
    pub rwkv7_model_name: String,
    pub qwen3_model_name: String,
    pub inkling_model_name: String,
}

impl Default for HardFrontierBenchConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            pre_gpu_only: false,
            full_humaneval_plus: false,
            run_root: PathBuf::from(DEFAULT_H1_RUN_ROOT),
            results_out: None,
            dataset_dir: PathBuf::from(DEFAULT_H1_DATASET_DIR),
            manifest_path: PathBuf::from(DEFAULT_H1_MANIFEST_PATH),
            rwkv7_dir: None,
            qwen3_dir: None,
            llama_url: None,
            max_rwkv7_layers: None,
            max_qwen3_layers: None,
            require_cuda: true,
            max_new_tokens: DEFAULT_H1_MAX_NEW_TOKENS,
            rwkv7_max_new_tokens: DEFAULT_H1_RWKV7_MAX_NEW_TOKENS,
            inkling_parallel_slots: DEFAULT_H1_INKLING_PARALLEL_SLOTS,
            qwen3_batch_size: DEFAULT_H1_QWEN3_BATCH_SIZE,
            diff_fuzz_probes: DEFAULT_H1_DIFF_FUZZ_PROBES,
            subprocess_timeout_secs: DEFAULT_H1_SUBPROCESS_TIMEOUT_SECS,
            rustc_compile_timeout_secs: DEFAULT_H1_RUSTC_COMPILE_TIMEOUT_SECS,
            sandbox_mem_mb: DEFAULT_H1_SANDBOX_MEM_MB,
            gpu_wall_cap_secs: DEFAULT_H1_WALL_CAP_SECS,
            python_bin: DEFAULT_H1_PYTHON_BIN.into(),
            rustc_bin: DEFAULT_H1_RUSTC_BIN.into(),
            rsilab_commit: "unpinned".into(),
            rwkv7_model_name: "RWKV7-G1j-1.5B (BF16 safetensors)".into(),
            qwen3_model_name: "Qwen/Qwen3-8B (BF16 safetensors)".into(),
            inkling_model_name: "Inkling-2-Mini-UD-Q4_K_M.gguf".into(),
        }
    }
}

pub fn disabled_report() -> Value {
    sort_json_value(&json!({
        "format": HARD_FRONTIER_BENCH_FORMAT,
        "status": "disabled_default_off",
        "enabled": false,
        "alpha_spent": 0.0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "rwkv7_calls": 0,
        "qwen3_calls": 0,
        "inkling_calls": 0,
        "ground_truth_peeking": false,
        "cross_arm_memoization": false,
        "prompt_caching_disabled": true,
        "tracks": {
            "h1_a_humaneval_plus": "disabled",
            "h1_b_compiler_lab_bit_twiddling": "disabled",
            "h1_c_multi_file_rust_swe": "disabled"
        }
    }))
}

pub fn assert_no_h1_host_leaks(report: &Value) -> Result<()> {
    assert_no_host_local_paths(report)?;
    let serialized = serde_json::to_string(report)?;
    let forbidden_patterns = [
        concat!("/", "root", "/"),
        concat!("/", "nix", "/", "store", "/"),
        concat!("192", ".", "168", "."),
    ];
    for forbidden in forbidden_patterns {
        if serialized.contains(forbidden) {
            bail!("Wave H1 report contains forbidden host-local path or IP '{forbidden}'");
        }
    }
    Ok(())
}

pub fn assert_writable_h1_path(path: &Path, label: &str) -> Result<()> {
    assert_writable_autonomous_loop_dir(path, label)?;
    assert_writable_cross_model_out_path(path, label)?;
    let normalized = path.to_string_lossy().replace('\\', "/");
    for protected in [
        "configs/",
        "data/registry.jsonl",
        "ratchet.json",
        "runs/coord/r2/best/bundle",
    ] {
        if normalized == protected
            || normalized.starts_with(&format!("{protected}/"))
            || normalized.contains(&format!("/{protected}"))
        {
            bail!("refusing to write {label} into protected path `{normalized}`");
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Strict Subprocess Sandboxing (Timeout, Memory Limit, Isolated Dir, No Net)
// ---------------------------------------------------------------------------

struct TempSandboxDir {
    path: PathBuf,
}

impl TempSandboxDir {
    fn new(prefix: &str) -> Result<Self> {
        let seq = SANDBOX_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("rsi_h1_{prefix}_{pid}_{seq}"));
        if path.exists() {
            let _ = fs::remove_dir_all(&path);
        }
        fs::create_dir_all(&path)
            .with_context(|| format!("create sandbox dir {}", path.display()))?;
        Ok(Self { path })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempSandboxDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[derive(Debug, Clone)]
pub struct SandboxExecResult {
    pub success: bool,
    pub exit_code: Option<i32>,
    pub timed_out: bool,
    pub stdout: String,
    pub stderr: String,
    pub wall_ms: f64,
}

fn read_capped_stream<R: Read>(mut reader: R, cap_bytes: usize) -> Vec<u8> {
    let mut out = Vec::new();
    let mut buf = [0u8; 4096];
    loop {
        match reader.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                if out.len() < cap_bytes {
                    let take = n.min(cap_bytes - out.len());
                    out.extend_from_slice(&buf[..take]);
                }
            }
            Err(_) => break,
        }
    }
    out
}

pub fn run_sandboxed_process(
    program: &str,
    args: &[&str],
    cwd: &Path,
    stdin_bytes: Option<&[u8]>,
    timeout: Duration,
    mem_mb: Option<u64>,
) -> Result<SandboxExecResult> {
    let mut cmd = if let Some(mb) = mem_mb {
        let kb = mb.saturating_mul(1024);
        let cpu_s = timeout.as_secs().max(1);
        let mut c = Command::new("/bin/sh");
        c.arg("-c")
            .arg(format!(
                "ulimit -v {kb} -t {cpu_s} -f 16384 2>/dev/null; exec \"$@\""
            ))
            .arg("_")
            .arg(program)
            .args(args);
        c
    } else {
        let mut c = Command::new(program);
        c.args(args);
        c
    };

    cmd.current_dir(cwd)
        .env_clear()
        .env("HOME", cwd)
        .env("TMPDIR", cwd)
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .env("PYTHONNOUSERSITE", "1")
        .env("http_proxy", "http://127.0.0.1:0")
        .env("https_proxy", "http://127.0.0.1:0")
        .env("ALL_PROXY", "http://127.0.0.1:0")
        .env("NO_PROXY", "")
        .stdin(if stdin_bytes.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if let Ok(path_env) = std::env::var("PATH") {
        cmd.env("PATH", path_env);
    }

    let t0 = Instant::now();
    let mut child = cmd
        .spawn()
        .with_context(|| format!("spawn sandboxed process `{program}`"))?;

    if let Some(payload) = stdin_bytes
        && let Some(mut stdin_pipe) = child.stdin.take()
    {
        let _ = stdin_pipe.write_all(payload);
        let _ = stdin_pipe.flush();
    }

    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let stdout_handle = std::thread::spawn(move || {
        stdout_pipe
            .map(|p| read_capped_stream(p, 256 * 1024))
            .unwrap_or_default()
    });
    let stderr_handle = std::thread::spawn(move || {
        stderr_pipe
            .map(|p| read_capped_stream(p, 256 * 1024))
            .unwrap_or_default()
    });

    let mut timed_out = false;
    let status = loop {
        match child.try_wait()? {
            Some(st) => break Some(st),
            None => {
                if t0.elapsed() >= timeout {
                    timed_out = true;
                    let _ = child.kill();
                    let _ = child.wait();
                    break None;
                }
                std::thread::sleep(Duration::from_millis(5));
            }
        }
    };

    let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
    let stdout = String::from_utf8_lossy(&stdout_handle.join().unwrap_or_default()).into_owned();
    let stderr = String::from_utf8_lossy(&stderr_handle.join().unwrap_or_default()).into_owned();

    Ok(SandboxExecResult {
        success: !timed_out && status.map(|s| s.success()).unwrap_or(false),
        exit_code: status.and_then(|s| s.code()),
        timed_out,
        stdout,
        stderr,
        wall_ms,
    })
}

/// Static fail-closed firewall for candidate Rust code before invoking `rustc`.
pub fn validate_safe_rust_candidate(code: &str) -> Result<()> {
    if code.trim().is_empty() {
        bail!("empty Rust candidate");
    }
    if code.len() > 64 * 1024 {
        bail!("Rust candidate exceeds 64 KiB cap");
    }
    let forbidden_tokens = [
        "unsafe ",
        "unsafe{",
        "std::net",
        "std::process",
        "std::fs",
        "std::env",
        "std::os",
        "include_str!",
        "include_bytes!",
        "include!",
        "extern \"C\"",
        "#[link",
        "std::ffi",
        "libc::",
        "env!(",
        "option_env!(",
    ];
    for tok in forbidden_tokens {
        if code.contains(tok) {
            bail!("Rust candidate contains forbidden token `{tok}`");
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Track H1-A: Real External `HumanEval+` (`N = 48` Hard Slice / `164` Full)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize)]
pub struct H1ExternalManifest {
    pub format: String,
    pub source_repo: String,
    pub release_tag: String,
    pub source_url: String,
    pub archive_filename: String,
    pub archive_sha256: String,
    pub hard48_filename: String,
    pub hard48_jsonl_sha256: String,
    pub hard48_count: usize,
    pub hard48_total_base_tests: usize,
    pub hard48_total_plus_tests: usize,
    pub full164_filename: String,
    pub full164_jsonl_sha256: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct HumanEvalPlusTask {
    pub task_id: String,
    pub entry_point: String,
    pub prompt: String,
    pub prompt_prefix: String,
    pub canonical_solution: String,
    pub test: String,
    pub atol: f64,
    pub base_expected_digests: Vec<String>,
    #[serde(default)]
    pub base_expected_floats: Vec<f64>,
    pub plus_expected_digests: Vec<String>,
    #[serde(default)]
    pub plus_expected_floats: Vec<f64>,
    pub complexity_score: usize,
    pub ast_nodes: usize,
    pub control_branches: usize,
    pub solution_lines: usize,
    /// Untouched raw JSONL row preserving arbitrary-precision Python integers (`> u64::MAX`).
    #[serde(skip)]
    pub raw_row_json: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct H1AEvalVerdict {
    pub task_id: String,
    pub base_passed: bool,
    pub plus_passed: bool,
    pub passed_all: bool,
    pub base_count: usize,
    pub plus_count: usize,
    pub timed_out: bool,
    pub error_kind: Option<String>,
    pub wall_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct H1ADiffDisagreement {
    pub input_repr: String,
    pub cand_a_output: String,
    pub cand_b_output: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct H1ADiffFuzzResult {
    pub a_syntax_ok: bool,
    pub b_syntax_ok: bool,
    pub a_public_ok: bool,
    pub b_public_ok: bool,
    pub public_checks_found: usize,
    pub probes_tested: usize,
    pub agreed_all: bool,
    pub first_disagreement: Option<H1ADiffDisagreement>,
    pub timed_out: bool,
}

pub fn load_h1a_tasks(
    dataset_dir: &Path,
    manifest_path: &Path,
    full_humaneval_plus: bool,
) -> Result<(H1ExternalManifest, String, Vec<HumanEvalPlusTask>)> {
    let manifest_raw = fs::read_to_string(manifest_path)
        .with_context(|| format!("read H1 manifest {}", manifest_path.display()))?;
    let manifest: H1ExternalManifest = serde_json::from_str(&manifest_raw)
        .with_context(|| format!("parse H1 manifest {}", manifest_path.display()))?;
    let manifest_sha256 = sha256_bytes(manifest_raw.as_bytes());

    let archive_path = dataset_dir.join(&manifest.archive_filename);
    if archive_path.exists() {
        let actual_archive = sha256_file(&archive_path)?;
        if actual_archive != manifest.archive_sha256 {
            bail!(
                "HumanEval+ archive SHA-256 mismatch: got {actual_archive}, expected {}",
                manifest.archive_sha256
            );
        }
    }

    let (jsonl_name, expected_sha, expected_count) = if full_humaneval_plus {
        let sha = manifest
            .full164_jsonl_sha256
            .clone()
            .ok_or_else(|| anyhow::anyhow!("manifest lacks full164_jsonl_sha256"))?;
        (manifest.full164_filename.clone(), sha, 164usize)
    } else {
        (
            manifest.hard48_filename.clone(),
            manifest.hard48_jsonl_sha256.clone(),
            manifest.hard48_count,
        )
    };

    let jsonl_path = dataset_dir.join(&jsonl_name);
    if !jsonl_path.exists() {
        bail!(
            "missing materialized dataset `{}` — run `python3 scripts/fetch_hard_benchmarks.py{}` first",
            jsonl_name,
            if full_humaneval_plus {
                " --full-humaneval-plus"
            } else {
                ""
            }
        );
    }
    let actual_jsonl = sha256_file(&jsonl_path)?;
    if actual_jsonl != expected_sha {
        bail!("HumanEval+ JSONL SHA-256 mismatch: got {actual_jsonl}, expected {expected_sha}");
    }

    let content = fs::read_to_string(&jsonl_path)?;
    let mut tasks = Vec::with_capacity(expected_count);
    for (idx, line) in content.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let mut task: HumanEvalPlusTask = serde_json::from_str(line)
            .with_context(|| format!("parse HumanEval+ row {idx} in {jsonl_name}"))?;
        task.raw_row_json = line.to_string();
        tasks.push(task);
    }
    if tasks.len() != expected_count {
        bail!(
            "HumanEval+ task count mismatch: got {}, expected {}",
            tasks.len(),
            expected_count
        );
    }
    Ok((manifest, manifest_sha256, tasks))
}

/// Strictly `&str`-only prompt builder for Track H1-A (exact official HumanEval docstring +
/// signature only; ZERO hidden test cases or canonical solution leaked).
pub fn build_h1a_python_prompt(official_prompt: &str) -> String {
    format!(
        "Complete the following Python function accurately for all edge cases.\n\
         Return ONLY a single ```python ... ``` code block containing the complete self-contained implementation (including any needed standard-library imports and helper functions).\n\n\
         ```python\n\
         {official_prompt}\
         ```"
    )
}

/// Strictly zero-hidden-test differential repair prompt for Track H1-A: shows ONLY the official
/// public docstring, the model's prior attempt, and a concrete counterexample input where the
/// two models disagreed (ZERO hidden test cases, ZERO oracle outputs!).
pub fn build_h1a_diff_repair_prompt(
    official_prompt: &str,
    own_code: &str,
    peer_code: &str,
    disagreement: &H1ADiffDisagreement,
) -> String {
    format!(
        "Review and fix the Python implementation below.\n\
         Two independent candidate implementations disagreed on a synthetic edge-case input.\n\
         Analyze the exact specification in the docstring carefully, determine the right behavior on that input and all edge cases, and output ONLY the corrected ```python ... ``` code block.\n\n\
         Specification:\n\
         ```python\n\
         {official_prompt}\
         ```\n\n\
         Your previous candidate:\n\
         ```python\n\
         {own_code}\n\
         ```\n\n\
         Alternative candidate:\n\
         ```python\n\
         {peer_code}\n\
         ```\n\n\
         Disagreement input: {}\n\
         Your output: {}\n\
         Alternative output: {}\n",
        disagreement.input_repr, disagreement.cand_a_output, disagreement.cand_b_output
    )
}

/// Extract Python source from a fenced block or raw completion, ensuring any helper definitions
/// from `prompt_prefix` (e.g. `is_palindrome`, `poly`, `encode_cyclic`, `encode_shift`) remain
/// in scope and handling indented body-only completions cleanly.
pub fn extract_h1a_python_candidate(
    raw: &str,
    official_prompt: &str,
    prompt_prefix: &str,
    entry_point: &str,
) -> String {
    let cleaned = raw
        .split("<|end_message|>")
        .next()
        .unwrap_or(raw)
        .split("<|im_end|>")
        .next()
        .unwrap_or(raw)
        .split("<|content_model_end_sampling|>")
        .next()
        .unwrap_or(raw);

    let extracted = if let Some(idx) = cleaned.find("```python") {
        let rest = &cleaned[idx + "```python".len()..];
        let body = rest.strip_prefix('\n').unwrap_or(rest);
        body.split("```").next().unwrap_or(body).to_string()
    } else if let Some(idx) = cleaned.find("```") {
        let rest = &cleaned[idx + 3..];
        let body = if let Some(nl) = rest.find('\n') {
            &rest[nl + 1..]
        } else {
            rest
        };
        body.split("```").next().unwrap_or(body).to_string()
    } else {
        cleaned.to_string()
    };

    let def_marker = format!("def {entry_point}(");
    if extracted.contains(&def_marker) {
        if !prompt_prefix.trim().is_empty() && !extracted.contains(prompt_prefix.trim()) {
            format!("{prompt_prefix}\n{extracted}\n")
        } else {
            format!("{extracted}\n")
        }
    } else {
        // Model emitted only the indented body after the signature/docstring.
        let body = if extracted
            .lines()
            .find(|l| !l.trim().is_empty())
            .map(|l| l.starts_with(' ') || l.starts_with('\t'))
            .unwrap_or(false)
        {
            extracted
        } else {
            extracted
                .lines()
                .map(|l| {
                    if l.trim().is_empty() {
                        String::new()
                    } else {
                        format!("    {l}")
                    }
                })
                .collect::<Vec<_>>()
                .join("\n")
        };
        format!("{official_prompt}\n{body}\n")
    }
}

const H1A_PYTHON_EVAL_SCRIPT: &str = r#"
import copy, hashlib, json, math, os, pickle, resource, socket, subprocess, sys, urllib.request, http.client

def _blocked(*args, **kwargs):
    raise PermissionError("network and subprocess execution disabled in H1 sandbox")

def _apply_sandbox(mem_mb, cpu_secs):
    mem_bytes = int(mem_mb) * 1024 * 1024
    try:
        resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
    except Exception:
        pass
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (int(cpu_secs), int(cpu_secs)))
    except Exception:
        pass
    try:
        resource.setrlimit(resource.RLIMIT_FSIZE, (16 * 1024 * 1024, 16 * 1024 * 1024))
    except Exception:
        pass
    socket.socket = _blocked
    socket.create_connection = _blocked
    os.system = _blocked
    os.popen = _blocked
    subprocess.Popen = _blocked
    subprocess.run = _blocked
    urllib.request.urlopen = _blocked
    http.client.HTTPConnection = _blocked
    http.client.HTTPSConnection = _blocked

def _canonicalize(val):
    t = type(val)
    if t is float:
        return 0.0 if val == 0.0 else val
    if t is dict:
        return {k: _canonicalize(v) for k, v in sorted(val.items(), key=lambda kv: (type(kv[0]).__name__, str(kv[0])))}
    return val

def _digest(val):
    return hashlib.sha256(pickle.dumps(_canonicalize(val), protocol=4)).hexdigest()[:32]

def _matches(val, expected_digest, expected_float, atol, task_id, inp, ns):
    if task_id == "HumanEval/32":
        if not isinstance(val, (int, float)) or math.isnan(val) or math.isinf(val):
            return False
        poly_fn = ns.get("poly")
        if callable(poly_fn):
            try:
                return abs(poly_fn(inp[0], val)) <= max(atol, 1e-4)
            except Exception:
                return False
        return False
    if atol > 0.0 and expected_float is not None:
        if not isinstance(val, (int, float)) or type(val) is bool:
            return False
        return abs(float(val) - float(expected_float)) <= atol
    return _digest(val) == expected_digest

def main():
    outer = json.loads(sys.stdin.read())
    _apply_sandbox(outer["mem_mb"], outer["cpu_secs"])
    payload = json.loads(outer["task_row_json"])
    code = outer["candidate_code"]
    entry_point = payload["entry_point"]
    task_id = payload["task_id"]
    atol = float(payload.get("atol", 0.0))

    ns = {}
    try:
        exec(compile(code, "<candidate>", "exec"), ns)
    except SyntaxError as e:
        print(json.dumps({"base_passed": False, "plus_passed": False, "error_kind": f"syntax_error:{type(e).__name__}"}))
        return
    except Exception as e:
        print(json.dumps({"base_passed": False, "plus_passed": False, "error_kind": f"exec_error:{type(e).__name__}"}))
        return

    fn = ns.get(entry_point)
    if not callable(fn):
        print(json.dumps({"base_passed": False, "plus_passed": False, "error_kind": "missing_entry_point"}))
        return

    base_ok = True
    err = None
    try:
        test_ns = dict(ns)
        exec(compile(payload["test"], "<base_test>", "exec"), test_ns)
        test_ns["check"](fn)
        base_floats = payload.get("base_expected_floats") or []
        for idx, (inp, exp_dig) in enumerate(zip(payload["base_input"], payload["base_expected_digests"])):
            exp_f = base_floats[idx] if idx < len(base_floats) else None
            out = fn(*copy.deepcopy(inp))
            if not _matches(out, exp_dig, exp_f, atol, task_id, inp, ns):
                base_ok = False
                err = f"base_mismatch_case_{idx}"
                break
    except Exception as e:
        base_ok = False
        err = f"base_exception:{type(e).__name__}"

    plus_ok = False
    if base_ok:
        plus_ok = True
        try:
            plus_floats = payload.get("plus_expected_floats") or []
            for idx, (inp, exp_dig) in enumerate(zip(payload["plus_input"], payload["plus_expected_digests"])):
                exp_f = plus_floats[idx] if idx < len(plus_floats) else None
                out = fn(*copy.deepcopy(inp))
                if not _matches(out, exp_dig, exp_f, atol, task_id, inp, ns):
                    plus_ok = False
                    err = f"plus_mismatch_case_{idx}"
                    break
        except Exception as e:
            plus_ok = False
            err = f"plus_exception:{type(e).__name__}"

    print(json.dumps({"base_passed": base_ok, "plus_passed": plus_ok, "error_kind": err}))

if __name__ == "__main__":
    main()
"#;

pub fn eval_h1a_candidate_python(
    task: &HumanEvalPlusTask,
    candidate_code: &str,
    python_bin: &str,
    timeout: Duration,
    mem_mb: u64,
) -> Result<H1AEvalVerdict> {
    let sandbox = TempSandboxDir::new("h1a_eval")?;
    let payload = json!({
        "task_row_json": task.raw_row_json,
        "candidate_code": candidate_code,
        "mem_mb": mem_mb,
        "cpu_secs": timeout.as_secs().max(1),
    });
    let payload_bytes = serde_json::to_vec(&payload)?;
    let res = run_sandboxed_process(
        python_bin,
        &["-I", "-c", H1A_PYTHON_EVAL_SCRIPT],
        sandbox.path(),
        Some(&payload_bytes),
        timeout,
        None,
    )?;

    if res.timed_out {
        return Ok(H1AEvalVerdict {
            task_id: task.task_id.clone(),
            base_passed: false,
            plus_passed: false,
            passed_all: false,
            base_count: task.base_expected_digests.len(),
            plus_count: task.plus_expected_digests.len(),
            timed_out: true,
            error_kind: Some("timeout".into()),
            wall_ms: res.wall_ms,
        });
    }
    let last_line = res
        .stdout
        .lines()
        .rev()
        .find(|l| !l.trim().is_empty())
        .unwrap_or("");
    let parsed: Result<Value, _> = serde_json::from_str(last_line);
    match parsed {
        Ok(v) => {
            let base_passed = v["base_passed"].as_bool().unwrap_or(false);
            let plus_passed = v["plus_passed"].as_bool().unwrap_or(false);
            let error_kind = v["error_kind"].as_str().map(str::to_string);
            Ok(H1AEvalVerdict {
                task_id: task.task_id.clone(),
                base_passed,
                plus_passed,
                passed_all: base_passed && plus_passed,
                base_count: task.base_expected_digests.len(),
                plus_count: task.plus_expected_digests.len(),
                timed_out: false,
                error_kind,
                wall_ms: res.wall_ms,
            })
        }
        Err(_) => Ok(H1AEvalVerdict {
            task_id: task.task_id.clone(),
            base_passed: false,
            plus_passed: false,
            passed_all: false,
            base_count: task.base_expected_digests.len(),
            plus_count: task.plus_expected_digests.len(),
            timed_out: false,
            error_kind: Some(format!("sandbox_crash:rc={:?}", res.exit_code)),
            wall_ms: res.wall_ms,
        }),
    }
}

/// Zero-hidden-test public doctest + cross-model differential fuzzer for Track H1-A.
/// Receives ONLY the public docstring prompt (`official_prompt`) and candidate code(s) —
/// ZERO `base_input`, ZERO `plus_input`, ZERO `test`, ZERO `canonical_solution`!
const H1A_PYTHON_DIFF_FUZZ_SCRIPT: &str = r#"
import ast, copy, hashlib, json, os, re, resource, socket, struct, subprocess, sys, urllib.request, http.client

def _blocked(*args, **kwargs):
    raise PermissionError("network and subprocess execution disabled in H1 sandbox")

def _apply_sandbox(mem_mb, cpu_secs):
    mem_bytes = int(mem_mb) * 1024 * 1024
    try:
        resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
    except Exception:
        pass
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (int(cpu_secs), int(cpu_secs)))
    except Exception:
        pass
    socket.socket = _blocked
    socket.create_connection = _blocked
    os.system = _blocked
    os.popen = _blocked
    subprocess.Popen = _blocked
    subprocess.run = _blocked
    urllib.request.urlopen = _blocked
    http.client.HTTPConnection = _blocked
    http.client.HTTPSConnection = _blocked

def _parse_public_examples(prompt, entry_point):
    examples = []
    lines = prompt.splitlines()
    for i, line in enumerate(lines):
        s = line.strip()
        if s.startswith(">>>"):
            expr = s[3:].strip()
            if entry_point not in expr:
                continue
            exp_val = None
            if i + 1 < len(lines):
                nxt = lines[i + 1].strip()
                if nxt and not nxt.startswith(">>>") and not nxt.startswith('"""') and not nxt.startswith("'''"):
                    try:
                        exp_val = ast.literal_eval(nxt)
                    except Exception:
                        exp_val = None
            # Try parsing `entry_point(arg1, ...)` call args safely.
            try:
                node = ast.parse(expr, mode="eval").body
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == entry_point:
                    args = [ast.literal_eval(a) for a in node.args]
                    examples.append((args, exp_val, expr))
            except Exception:
                pass
        elif "==" in s and f"{entry_point}(" in s:
            m = re.search(rf"({re.escape(entry_point)}\([^)]*\))\s*==\s*(.+)", s)
            if m:
                try:
                    call_node = ast.parse(m.group(1), mode="eval").body
                    exp_val = ast.literal_eval(m.group(2).rstrip(",;"))
                    if isinstance(call_node, ast.Call):
                        args = [ast.literal_eval(a) for a in call_node.args]
                        examples.append((args, exp_val, m.group(1)))
                except Exception:
                    pass
    return examples

def _mutate_arg(val, step):
    if type(val) is bool:
        return not val if step % 2 == 0 else val
    if type(val) is int:
        deltas = [0, 1, -1, 2, -2, 7, -7, 13]
        if step == 0:
            return 0
        if step == 1:
            return abs(val) + 1
        return val + deltas[step % len(deltas)]
    if type(val) is float:
        deltas = [0.0, 0.5, -0.5, 1.0, -1.0, 0.01]
        return val + deltas[step % len(deltas)]
    if type(val) is str:
        if step == 0:
            return ""
        if step == 1:
            return val[::-1]
        if step == 2:
            return val + val
        if step == 3:
            return val.swapcase()
        return val[: max(1, len(val) // 2)]
    if type(val) is list:
        if step == 0:
            return []
        if step == 1:
            return list(reversed(val))
        if step == 2 and val:
            return val + [val[0]]
        if step == 3 and val:
            return [val[0]]
        return [_mutate_arg(x, step) for x in val[:6]]
    if type(val) is dict:
        if step == 0:
            return {}
        return dict(val)
    return val

def _synthesize_probes(examples, num_probes):
    probes = []
    seen = set()
    for args, _, _ in examples:
        key = repr(args)
        if key not in seen:
            seen.add(key)
            probes.append(args)
    if examples:
        for step in range(num_probes * 2):
            if len(probes) >= num_probes:
                break
            base_args = examples[step % len(examples)][0]
            mut = [_mutate_arg(a, step) for a in base_args]
            key = repr(mut)
            if key not in seen:
                seen.add(key)
                probes.append(mut)
    return probes[:num_probes]

def _load_fn(code, entry_point):
    ns = {}
    try:
        exec(compile(code, "<cand>", "exec"), ns)
    except Exception:
        return None
    fn = ns.get(entry_point)
    return fn if callable(fn) else None

def _run_public(fn, examples):
    if fn is None:
        return False
    for args, exp, _ in examples:
        if exp is None:
            continue
        try:
            got = fn(*copy.deepcopy(args))
            if type(got) is bool and type(exp) is not bool:
                return False
            if type(exp) is bool and type(got) is not bool:
                return False
            if got != exp:
                return False
        except Exception:
            return False
    return True

def main():
    payload = json.loads(sys.stdin.read())
    _apply_sandbox(payload["mem_mb"], payload["cpu_secs"])
    prompt = payload["official_prompt"]
    entry_point = payload["entry_point"]
    num_probes = int(payload["num_probes"])

    examples = _parse_public_examples(prompt, entry_point)
    fn_a = _load_fn(payload["cand_a"], entry_point)
    fn_b = _load_fn(payload["cand_b"], entry_point) if payload.get("cand_b") is not None else None

    a_syntax_ok = fn_a is not None
    b_syntax_ok = fn_b is not None
    a_public_ok = _run_public(fn_a, examples) if a_syntax_ok else False
    b_public_ok = _run_public(fn_b, examples) if b_syntax_ok else False

    probes = _synthesize_probes(examples, num_probes)
    agreed_all = a_syntax_ok and b_syntax_ok
    first_disagreement = None
    tested = 0

    if fn_a is not None and fn_b is not None:
        for args in probes:
            tested += 1
            try:
                out_a = ("ok", fn_a(*copy.deepcopy(args)))
            except Exception as e:
                out_a = ("err", type(e).__name__)
            try:
                out_b = ("ok", fn_b(*copy.deepcopy(args)))
            except Exception as e:
                out_b = ("err", type(e).__name__)
            same = (out_a[0] == out_b[0]) and (type(out_a[1]) is type(out_b[1])) and (out_a[1] == out_b[1])
            if not same:
                agreed_all = False
                first_disagreement = {
                    "input_repr": repr(tuple(args))[:240],
                    "cand_a_output": repr(out_a)[:240],
                    "cand_b_output": repr(out_b)[:240],
                }
                break

    print(json.dumps({
        "a_syntax_ok": a_syntax_ok,
        "b_syntax_ok": b_syntax_ok,
        "a_public_ok": a_public_ok,
        "b_public_ok": b_public_ok,
        "public_checks_found": sum(1 for _, exp, _ in examples if exp is not None),
        "probes_tested": tested,
        "agreed_all": agreed_all,
        "first_disagreement": first_disagreement,
    }))

if __name__ == "__main__":
    main()
"#;

#[allow(clippy::too_many_arguments)]
pub fn run_h1a_zero_hidden_diff_fuzz(
    official_prompt: &str,
    entry_point: &str,
    cand_a: &str,
    cand_b: Option<&str>,
    num_probes: usize,
    python_bin: &str,
    timeout: Duration,
    mem_mb: u64,
) -> Result<H1ADiffFuzzResult> {
    let sandbox = TempSandboxDir::new("h1a_fuzz")?;
    let payload = json!({
        "official_prompt": official_prompt,
        "entry_point": entry_point,
        "cand_a": cand_a,
        "cand_b": cand_b,
        "num_probes": num_probes,
        "mem_mb": mem_mb,
        "cpu_secs": timeout.as_secs().max(1),
    });
    let payload_bytes = serde_json::to_vec(&payload)?;
    let res = run_sandboxed_process(
        python_bin,
        &["-I", "-c", H1A_PYTHON_DIFF_FUZZ_SCRIPT],
        sandbox.path(),
        Some(&payload_bytes),
        timeout,
        None,
    )?;
    if res.timed_out {
        return Ok(H1ADiffFuzzResult {
            a_syntax_ok: false,
            b_syntax_ok: false,
            a_public_ok: false,
            b_public_ok: false,
            public_checks_found: 0,
            probes_tested: 0,
            agreed_all: false,
            first_disagreement: None,
            timed_out: true,
        });
    }
    let last_line = res
        .stdout
        .lines()
        .rev()
        .find(|l| !l.trim().is_empty())
        .unwrap_or("");
    let parsed: Value = serde_json::from_str(last_line).unwrap_or_else(|_| json!({}));
    let first_disagreement = parsed
        .get("first_disagreement")
        .and_then(|v| serde_json::from_value::<H1ADiffDisagreement>(v.clone()).ok());
    Ok(H1ADiffFuzzResult {
        a_syntax_ok: parsed["a_syntax_ok"].as_bool().unwrap_or(false),
        b_syntax_ok: parsed["b_syntax_ok"].as_bool().unwrap_or(false),
        a_public_ok: parsed["a_public_ok"].as_bool().unwrap_or(false),
        b_public_ok: parsed["b_public_ok"].as_bool().unwrap_or(false),
        public_checks_found: parsed["public_checks_found"].as_u64().unwrap_or(0) as usize,
        probes_tested: parsed["probes_tested"].as_u64().unwrap_or(0) as usize,
        agreed_all: parsed["agreed_all"].as_bool().unwrap_or(false),
        first_disagreement,
        timed_out: false,
    })
}

// ---------------------------------------------------------------------------
// Track H1-B: Real `compiler-lab` Hard 64-Bit Bit-Twiddling & Wrapping Suite
// (`N = 24` tasks x `128` boundary-rich edge vectors via real `rustc -O2`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct H1BTask {
    pub task_id: String,
    pub category: String,
    pub prompt: String,
    pub reference_solution: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct H1BEvalVerdict {
    pub task_id: String,
    pub compiled: bool,
    pub passed: bool,
    pub vectors_checked: usize,
    pub expected_checksum: u64,
    pub observed_checksum: Option<u64>,
    pub timed_out: bool,
    pub error_kind: Option<String>,
    pub wall_ms: f64,
}

/// Exact `compiler-lab @ 994652b1` schema-2 step checksum fold (`rotl(h, 7) ^ v`).
#[inline]
pub fn compiler_lab_step_checksum(h: u64, v: u64) -> u64 {
    h.rotate_left(7) ^ v
}

/// Fold all 128 edge-vector outputs with the `compiler-lab @ 994652b1` schema-2 checksum.
pub fn fold_h1b_outputs(outputs: &[u64]) -> u64 {
    let mut h = 0u64;
    for &v in outputs {
        h = compiler_lab_step_checksum(h, v);
    }
    h ^ (outputs.len() as u64).rotate_left(17)
}

/// Deterministic `128` boundary-rich `(x, y)` 64-bit edge vectors covering `0, 1, -1, i64::MIN,
/// i64::MAX, u64::MAX`, powers of 2 +/- 1, shifts `0, 1, 31, 32, 62, 63`, bitmasks, and
/// SplitMix64 fuzz pairs.
pub fn build_h1b_edge_vectors() -> Vec<(u64, u64)> {
    const BOUNDARIES: [u64; 24] = [
        0,
        1,
        2,
        3,
        7,
        31,
        32,
        62,
        63,
        64,
        u64::MAX,
        u64::MAX - 1,
        i64::MIN as u64,
        i64::MAX as u64,
        1u64 << 31,
        (1u64 << 31) - 1,
        1u64 << 32,
        (1u64 << 32) - 1,
        1u64 << 62,
        (1u64 << 62) - 1,
        0x5555_5555_5555_5555,
        0xAAAA_AAAA_AAAA_AAAA,
        0x0F0F_0F0F_0F0F_0F0F,
        0x0123_4567_89AB_CDEF,
    ];
    let mut vecs = Vec::with_capacity(DEFAULT_H1_TRACK_B_EDGE_VECTORS);
    // 64 structured critical boundary pairs (including i64::MIN with -1, shifts 0/31/32/62/63, etc.)
    let critical_pairs: [(u64, u64); 32] = [
        (0, 0),
        (0, 1),
        (1, 0),
        (1, 1),
        (u64::MAX, 0),
        (0, u64::MAX),
        (u64::MAX, u64::MAX),
        (u64::MAX, 1),
        (i64::MIN as u64, u64::MAX),
        (i64::MIN as u64, 0),
        (i64::MIN as u64, 1),
        (i64::MIN as u64, i64::MAX as u64),
        (i64::MAX as u64, i64::MIN as u64),
        (i64::MAX as u64, 1),
        (i64::MAX as u64, u64::MAX),
        (1u64 << 63, 63),
        (1u64 << 63, 64),
        (1u64 << 63, 32),
        (1u64 << 63, 31),
        (1u64 << 63, 1),
        (1u64 << 32, 32),
        ((1u64 << 32) - 1, (1u64 << 32) - 1),
        (1u64 << 31, 31),
        ((1u64 << 31) - 1, 62),
        (0x5555_5555_5555_5555, 0xAAAA_AAAA_AAAA_AAAA),
        (0xAAAA_AAAA_AAAA_AAAA, 0x5555_5555_5555_5555),
        (0x0F0F_0F0F_0F0F_0F0F, 0xF0F0_F0F0_F0F0_F0F0),
        (0x0123_4567_89AB_CDEF, 0xFEDC_BA98_7654_3210),
        (0x8000_0000_0000_0001, 0x7FFF_FFFF_FFFF_FFFF),
        (0xFFFF_FFFF_0000_0000, 0x0000_0000_FFFF_FFFF),
        (0x0000_0000_FFFF_FFFF, 0xFFFF_FFFF_0000_0000),
        (u64::MAX - 1, 63),
    ];
    vecs.extend_from_slice(&critical_pairs);
    for i in 0..32usize {
        let a = BOUNDARIES[i % BOUNDARIES.len()];
        let b = BOUNDARIES[(i * 7 + 5) % BOUNDARIES.len()];
        vecs.push((a, b));
    }
    // 64 deterministic SplitMix64 vectors to reach exact 128.
    let mut state = 0x9946_52B1_C0DE_2026u64;
    let mut next_u64 = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    while vecs.len() < DEFAULT_H1_TRACK_B_EDGE_VECTORS {
        let a = next_u64();
        let b = next_u64();
        vecs.push((a, b));
    }
    vecs
}

/// Strictly `&str`-only prompt wrapper for Track H1-B (pure Rust specification only).
pub fn build_h1b_rust_prompt(spec: &str) -> String {
    format!(
        "Implement the following pure-Rust 64-bit bit-twiddling / wrapping-arithmetic function.\n\
         Requirements:\n\
         - Signature MUST be exact: `pub fn solve(x: u64, y: u64) -> u64`\n\
         - Pure safe Rust only (no `unsafe`, no external crates, no I/O, no panic/overflow in debug or release mode).\n\
         - Return ONLY a single ```rust ... ``` code block containing `pub fn solve(x: u64, y: u64) -> u64` (and any small private helper functions if needed).\n\n\
         Specification:\n\
         {spec}\n"
    )
}

pub fn extract_rust_code_block(raw: &str) -> String {
    let cleaned = raw
        .split("<|end_message|>")
        .next()
        .unwrap_or(raw)
        .split("<|im_end|>")
        .next()
        .unwrap_or(raw)
        .split("<|content_model_end_sampling|>")
        .next()
        .unwrap_or(raw);

    if let Some(idx) = cleaned.find("```rust") {
        let rest = &cleaned[idx + "```rust".len()..];
        let body = rest.strip_prefix('\n').unwrap_or(rest);
        body.split("```").next().unwrap_or(body).trim().to_string()
    } else if let Some(idx) = cleaned.find("```rs") {
        let rest = &cleaned[idx + "```rs".len()..];
        let body = rest.strip_prefix('\n').unwrap_or(rest);
        body.split("```").next().unwrap_or(body).trim().to_string()
    } else if let Some(idx) = cleaned.find("```") {
        let rest = &cleaned[idx + 3..];
        let body = if let Some(nl) = rest.find('\n') {
            &rest[nl + 1..]
        } else {
            rest
        };
        body.split("```").next().unwrap_or(body).trim().to_string()
    } else {
        cleaned.trim().to_string()
    }
}

pub fn build_h1b_tasks() -> Vec<H1BTask> {
    vec![
        H1BTask {
            task_id: "h1b_01_compiler_lab_schema2_pipeline".into(),
            category: "schema2_wrapping_pipeline".into(),
            prompt: "Execute a 6-step wrapping 64-bit state machine starting from `acc = x` and checksum `h = 0u64`. After EACH step `acc = next`, fold `h = h.rotate_left(7) ^ acc`. Let `shift = (y & 63) as u32`.\n\
                     Step 1: `acc = acc.wrapping_add(y ^ 0x9E37_79B9_7F4A_7C15)`\n\
                     Step 2: `acc = ((acc as i64).wrapping_shr(shift)) as u64` (arithmetic right shift by `y & 63`)\n\
                     Step 3: `acc = acc.rotate_left(((y >> 6) & 63) as u32)`\n\
                     Step 4: Guarded signed division of `acc as i64` by `y as i64`: if `y == 0 || (acc as i64 == i64::MIN && y as i64 == -1)` keep `acc`, else `((acc as i64) / (y as i64)) as u64`\n\
                     Step 5: `acc = acc.swap_bytes()`\n\
                     Step 6: `acc = acc.wrapping_mul((x.count_ones() as u64).wrapping_add(1))`\n\
                     Return `h ^ y.rotate_left(17)`.".into(),
            reference_solution: r#"pub fn solve(x: u64, y: u64) -> u64 {
    let mut acc = x;
    let mut h = 0u64;
    let shift = (y & 63) as u32;
    acc = acc.wrapping_add(y ^ 0x9E37_79B9_7F4A_7C15);
    h = h.rotate_left(7) ^ acc;
    acc = ((acc as i64).wrapping_shr(shift)) as u64;
    h = h.rotate_left(7) ^ acc;
    acc = acc.rotate_left(((y >> 6) & 63) as u32);
    h = h.rotate_left(7) ^ acc;
    let (l, r) = (acc as i64, y as i64);
    acc = if r == 0 || (l == i64::MIN && r == -1) {
        acc
    } else {
        (l / r) as u64
    };
    h = h.rotate_left(7) ^ acc;
    acc = acc.swap_bytes();
    h = h.rotate_left(7) ^ acc;
    acc = acc.wrapping_mul((x.count_ones() as u64).wrapping_add(1));
    h = h.rotate_left(7) ^ acc;
    h ^ y.rotate_left(17)
}"#.into(),
        },
        H1BTask {
            task_id: "h1b_02_morton_zorder_interleave".into(),
            category: "bit_permutation".into(),
            prompt: "Compute the 64-bit Morton (Z-order) interleaving of the low 32 bits of `x` and low 32 bits of `y`: bit `i` of `(x & 0xFFFF_FFFF)` goes to bit `2*i` (even positions `0, 2, ..., 62`), and bit `i` of `(y & 0xFFFF_FFFF)` goes to bit `2*i + 1` (odd positions `1, 3, ..., 63`).".into(),
            reference_solution: r#"fn part1by1(mut n: u64) -> u64 {
    n &= 0x0000_0000_FFFF_FFFF;
    n = (n | (n << 16)) & 0x0000_FFFF_0000_FFFF;
    n = (n | (n << 8)) & 0x00FF_00FF_00FF_00FF;
    n = (n | (n << 4)) & 0x0F0F_0F0F_0F0F_0F0F;
    n = (n | (n << 2)) & 0x3333_3333_3333_3333;
    (n | (n << 1)) & 0x5555_5555_5555_5555
}

pub fn solve(x: u64, y: u64) -> u64 {
    part1by1(x) | (part1by1(y) << 1)
}"#.into(),
        },
        H1BTask {
            task_id: "h1b_03_morton_deinterleave_mix".into(),
            category: "bit_permutation".into(),
            prompt: "Deinterleave the 64-bit Morton code `x` into two 32-bit unsigned values: `even` formed from bits `0, 2, ..., 62` of `x` and `odd` formed from bits `1, 3, ..., 63` of `x`. Return `(even as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (odd as u64).rotate_left((y & 63) as u32)`.".into(),
            reference_solution: r#"fn compact1by1(mut n: u64) -> u32 {
    n &= 0x5555_5555_5555_5555;
    n = (n | (n >> 1)) & 0x3333_3333_3333_3333;
    n = (n | (n >> 2)) & 0x0F0F_0F0F_0F0F_0F0F;
    n = (n | (n >> 4)) & 0x00FF_00FF_00FF_00FF;
    n = (n | (n >> 8)) & 0x0000_FFFF_0000_FFFF;
    ((n | (n >> 16)) & 0x0000_0000_FFFF_FFFF) as u32
}

pub fn solve(x: u64, y: u64) -> u64 {
    let even = compact1by1(x) as u64;
    let odd = compact1by1(x >> 1) as u64;
    even.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ odd.rotate_left((y & 63) as u32)
}"#.into(),
        },
        H1BTask {
            task_id: "h1b_04_bit_reverse_masked_rot_mix".into(),
            category: "bit_twiddling".into(),
            prompt: "Let `shift = (y & 63) as u32`. Reverse all 64 bits of `x` (`r = x.reverse_bits()`), rotate `r` right by `shift`, wrapping-subtract `x.swap_bytes()`, then XOR with the signed arithmetic right shift `((x as i64).wrapping_shr(shift)) as u64`.".into(),
            reference_solution: r#"pub fn solve(x: u64, y: u64) -> u64 {
    let shift = (y & 63) as u32;
    let r = x.reverse_bits().rotate_right(shift);
    let sub = r.wrapping_sub(x.swap_bytes());
    let ashr = ((x as i64).wrapping_shr(shift)) as u64;
    sub ^ ashr
}"#.into(),
        },
        H1BTask {
            task_id: "h1b_05_branchless_signed_abs_clamp".into(),
            category: "signed_wrapping".into(),
            prompt: "Interpret `sx = x as i64` and `sy = y as i64`. Compute `abs_x = sx.unsigned_abs()` (note: for `i64::MIN`, `unsigned_abs()` is `1u64 << 63`). Let `lo = sx.min(sy)` and `hi = sx.max(sy)`. Compute `mid = sx.wrapping_add(sy) / 2` (wrapping addition then signed division by 2), clamp `mid` to `[lo, hi]` as `i64`, and return `(clamped as u64).rotate_left(13) ^ abs_x.wrapping_add(hi.wrapping_sub(lo) as u64)`.".into(),
            reference_solution: r#"pub fn solve(x: u64, y: u64) -> u64 {
    let sx = x as i64;
    let sy = y as i64;
    let abs_x = sx.unsigned_abs();
    let lo = sx.min(sy);
    let hi = sx.max(sy);
    let mid = sx.wrapping_add(sy) / 2;
    let clamped = mid.clamp(lo, hi);
    (clamped as u64).rotate_left(13) ^ abs_x.wrapping_add(hi.wrapping_sub(lo) as u64)
}"#.into(),
        },
        H1BTask {
            task_id: "h1b_06_narrow_32_16_signext_pipeline".into(),
            category: "narrow_width".into(),
            prompt: "Compute narrow-width operations matching `compiler-lab`: \n\
                     1) Take `x32 = (x & 0xFFFF_FFFF) as u32`, `y32 = (y & 0xFFFF_FFFF) as u32`, `s32 = y32 & 31`.\n\
                     2) `a = ((x32 as i32).wrapping_shr(s32)) as i64 as u64` (32-bit signed right shift, sign-extended to 64 bits).\n\
                     3) `b = (x32.rotate_left(s32)) as u64` (32-bit rotate left, zero-extended to 64 bits).\n\
                     4) Take `x16 = ((x >> 32) & 0xFFFF) as u16`, `s16 = ((y >> 32) & 15) as u32`. Let `c = ((x16.rotate_left(s16)) as i16) as i64 as u64` (16-bit rotate left, sign-extended to 64 bits).\n\
                     5) Fold `h = 0u64` across `[a, b, c]` via `h = h.rotate_left(7) ^ v` and return `h ^ y.rotate_left(17)`.".into(),
            reference_solution: r#"pub fn solve(x: u64, y: u64) -> u64 {
    let x32 = (x & 0xFFFF_FFFF) as u32;
    let s32 = (y & 31) as u32;
    let a = ((x32 as i32).wrapping_shr(s32)) as i64 as u64;
    let b = x32.rotate_left(s32) as u64;
    let x16 = ((x >> 32) & 0xFFFF) as u16;
    let s16 = ((y >> 32) & 15) as u32;
    let c = (x16.rotate_left(s16) as i16) as i64 as u64;
    let mut h = 0u64;
    for v in [a, b, c] {
        h = h.rotate_left(7) ^ v;
    }
    h ^ y.rotate_left(17)
}"#.into(),
        },
        H1BTask {
            task_id: "h1b_07_wrapping_mul_high_u64".into(),
            category: "wide_arithmetic".into(),
            prompt: "Compute the full 128-bit unsigned product `p = (x as u128) * (y as u128)`. Let `hi = (p >> 64) as u64` and `lo = p as u64`. Return `hi ^ lo.rotate_left(x.count_ones() & 63)`.".into(),
            reference_solution: r#"pub fn solve(x: u64, y: u64) -> u64 {
    let p = (x as u128) * (y as u128);
    let hi = (p >> 64) as u64;
    let lo = p as u64;
    hi ^ lo.rotate_left(x.count_ones() & 63)
}"#.into(),
        },
        H1BTask {
            task_id: "h1b_08_signed_mul_high_i64".into(),
            category: "wide_arithmetic".into(),
            prompt: "Compute the full 128-bit SIGNED product `p = (x as i64 as i128) * (y as i64 as i128)`. Let `hi = (p >> 64) as u64`. Let `sat = (x as i64).saturating_sub(y as i64) as u64`. Return `hi.wrapping_add(sat)`.".into(),
            reference_solution: r#"pub fn solve(x: u64, y: u64) -> u64 {
    let p = (x as i64 as i128) * (y as i64 as i128);
    let hi = (p >> 64) as u64;
    let sat = (x as i64).saturating_sub(y as i64) as u64;
    hi.wrapping_add(sat)
}"#.into(),
        },
        H1BTask {
            task_id: "h1b_09_modexp_64bit_overflow_safe".into(),
            category: "number_theory".into(),
            prompt: "Compute modular exponentiation `(x ^ e) mod m` without 64-bit multiplication overflow, where `m = (x ^ y) | 1` and `e = y & 0xFFFF_FFFF`. If `m == 1`, return `0`. Note that `0^0 mod m == 1` when `m > 1`.".into(),
            reference_solution: r#"pub fn solve(x: u64, y: u64) -> u64 {
    let m = (x ^ y) | 1;
    if m == 1 {
        return 0;
    }
    let m128 = m as u128;
    let mut base = (x as u128) % m128;
    let mut exp = y & 0xFFFF_FFFF;
    let mut res = 1u128;
    while exp > 0 {
        if (exp & 1) == 1 {
            res = (res * base) % m128;
        }
        base = (base * base) % m128;
        exp >>= 1;
    }
    res as u64
}"#.into(),
        },
        H1BTask {
            task_id: "h1b_10_binary_gcd_stein_64".into(),
            category: "number_theory".into(),
            prompt: "Compute `g = gcd(x, y)` for arbitrary `u64` (with `gcd(a, 0) = a`, `gcd(0, 0) = 0`). Return `g.wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ (x.wrapping_add(y) / g.max(1))`.".into(),
            reference_solution: r#"fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    if a == 0 {
        return b;
    }
    if b == 0 {
        return a;
    }
    let shift = (a | b).trailing_zeros();
    a >>= a.trailing_zeros();
    while b != 0 {
        b >>= b.trailing_zeros();
        if a > b {
            core::mem::swap(&mut a, &mut b);
        }
        b -= a;
    }
    a << shift
}

pub fn solve(x: u64, y: u64) -> u64 {
    let g = gcd_u64(x, y);
    g.wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ (x.wrapping_add(y) / g.max(1))
}"#.into(),
        },
        H1BTask {
            task_id: "h1b_11_pext_bit_extract_64".into(),
            category: "bmi2_emulation".into(),
            prompt: "Implement software 64-bit BMI2 `PEXT(x, y)`: extract bits from `x` at every bit position `i` (from `0` to `63`) where bit `i` of mask `y` is `1`, and pack them contiguously into the lowest `y.count_ones()` bits of the result (preserving LSB-to-MSB order, zero-filled above).".into(),
            reference_solution: r#"pub fn solve(x: u64, y: u64) -> u64 {
    let mut res = 0u64;
    let mut mask = y;
    let mut out_bit = 0u32;
    while mask != 0 {
        let idx = mask.trailing_zeros();
        if ((x >> idx) & 1) != 0 {
            res |= 1u64 << out_bit;
        }
        out_bit += 1;
        mask &= mask - 1;
    }
    res
}"#.into(),
        },
        H1BTask {
            task_id: "h1b_12_pdep_bit_deposit_64".into(),
            category: "bmi2_emulation".into(),
            prompt: "Implement software 64-bit BMI2 `PDEP(x, y)`: scatter the lowest `y.count_ones()` bits of `x` (bit `0`, bit `1`, ...) into the bit positions `i` (from LSB to MSB) where mask `y` has `1` bits. Positions where `y` has `0` bits remain `0`.".into(),
            reference_solution: r#"pub fn solve(x: u64, y: u64) -> u64 {
    let mut res = 0u64;
    let mut mask = y;
    let mut src_bit = 0u32;
    while mask != 0 {
        let lsb = mask & mask.wrapping_neg();
        if ((x >> src_bit) & 1) != 0 {
            res |= lsb;
        }
        src_bit += 1;
        mask &= mask - 1;
    }
    res
}"#.into(),
        },
        H1BTask {
            task_id: "h1b_13_next_perm_same_popcount".into(),
            category: "bit_twiddling".into(),
            prompt: "Compute `next_perm(x)`: the smallest `u64` strictly greater than `x` that has the exact same number of `1` bits (`count_ones()`). If no such `u64` exists (e.g. `x == 0`, `x == u64::MAX`, or all `1` bits are already packed at the MSB end), `next_perm = 0`. Return `next_perm ^ (y.count_zeros() as u64).rotate_left(19)`.".into(),
            reference_solution: r#"fn next_same_popcount(x: u64) -> u64 {
    if x == 0 {
        return 0;
    }
    let c = x & x.wrapping_neg();
    let Some(r) = x.checked_add(c) else {
        return 0;
    };
    let tz = x.trailing_zeros();
    let ones = (((r ^ x) >> 2) >> tz);
    r | ones
}

pub fn solve(x: u64, y: u64) -> u64 {
    next_same_popcount(x) ^ (y.count_zeros() as u64).rotate_left(19)
}"#.into(),
        },
        H1BTask {
            task_id: "h1b_14_clz_ctz_next_pow2_fold".into(),
            category: "bit_twiddling".into(),
            prompt: "Compute `p2 = x.checked_next_power_of_two().unwrap_or(0)` (so `0 -> 1`, `1 -> 1`, `> 2^63 -> 0`). Fold the 4 values `[p2, x.leading_zeros() as u64, x.trailing_zeros() as u64, y.leading_ones() as u64]` starting from `h = 0u64` via `h = h.rotate_left(7) ^ v`, and return `h ^ y.rotate_left(17)`.".into(),
            reference_solution: r#"pub fn solve(x: u64, y: u64) -> u64 {
    let p2 = x.checked_next_power_of_two().unwrap_or(0);
    let mut h = 0u64;
    for v in [
        p2,
        x.leading_zeros() as u64,
        x.trailing_zeros() as u64,
        y.leading_ones() as u64,
    ] {
        h = h.rotate_left(7) ^ v;
    }
    h ^ y.rotate_left(17)
}"#.into(),
        },
        H1BTask {
            task_id: "h1b_15_fnv1a_byte_stream_fold".into(),
            category: "hash_mixing".into(),
            prompt: "Compute the 64-bit FNV-1a hash over the 16 little-endian bytes of `x` followed by `y`: start at `h = 0xCBF2_9CE4_8422_2325u64`, and for each byte `b`, update `h = (h ^ (b as u64)).wrapping_mul(0x0000_0100_0000_01B3u64)`.".into(),
            reference_solution: r#"pub fn solve(x: u64, y: u64) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for b in x.to_le_bytes().into_iter().chain(y.to_le_bytes()) {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3u64);
    }
    h
}"#.into(),
        },
        H1BTask {
            task_id: "h1b_16_siphash_four_siprounds".into(),
            category: "hash_mixing".into(),
            prompt: "Initialize 4 SipHash state words:\n\
                     `v0 = x ^ 0x736f_6d65_7073_6575`, `v1 = y ^ 0x646f_7261_6e64_6f6d`,\n\
                     `v2 = x ^ 0x6c79_6765_6e65_7261`, `v3 = y ^ 0x7465_6462_7974_6573`.\n\
                     Run 4 exact SipRound iterations:\n\
                     `v0 = v0.wrapping_add(v1); v1 = v1.rotate_left(13); v1 ^= v0; v0 = v0.rotate_left(32);`\n\
                     `v2 = v2.wrapping_add(v3); v3 = v3.rotate_left(16); v3 ^= v2;`\n\
                     `v0 = v0.wrapping_add(v3); v3 = v3.rotate_left(21); v3 ^= v0;`\n\
                     `v2 = v2.wrapping_add(v1); v1 = v1.rotate_left(17); v1 ^= v2; v2 = v2.rotate_left(32);`\n\
                     Return `v0 ^ v1 ^ v2 ^ v3`.".into(),
            reference_solution: r#"pub fn solve(x: u64, y: u64) -> u64 {
    let mut v0 = x ^ 0x736f_6d65_7073_6575;
    let mut v1 = y ^ 0x646f_7261_6e64_6f6d;
    let mut v2 = x ^ 0x6c79_6765_6e65_7261;
    let mut v3 = y ^ 0x7465_6462_7974_6573;
    for _ in 0..4 {
        v0 = v0.wrapping_add(v1);
        v1 = v1.rotate_left(13);
        v1 ^= v0;
        v0 = v0.rotate_left(32);
        v2 = v2.wrapping_add(v3);
        v3 = v3.rotate_left(16);
        v3 ^= v2;
        v0 = v0.wrapping_add(v3);
        v3 = v3.rotate_left(21);
        v3 ^= v0;
        v2 = v2.wrapping_add(v1);
        v1 = v1.rotate_left(17);
        v1 ^= v2;
        v2 = v2.rotate_left(32);
    }
    v0 ^ v1 ^ v2 ^ v3
}"#.into(),
        },
        H1BTask {
            task_id: "h1b_17_crc64_xz_16bytes".into(),
            category: "crc_coding".into(),
            prompt: "Compute exact reflected CRC-64/XZ over the 16 little-endian bytes of `x` followed by `y`: init `crc = !0u64`, reflected polynomial `0xC96C_5795_D787_0F42u64`; for each byte `b`, `crc ^= b as u64`, then repeat 8 times: if `(crc & 1) != 0 { crc = (crc >> 1) ^ 0xC96C_5795_D787_0F42; } else { crc >>= 1; }`; return `!crc`.".into(),
            reference_solution: r#"pub fn solve(x: u64, y: u64) -> u64 {
    let mut crc = !0u64;
    for b in x.to_le_bytes().into_iter().chain(y.to_le_bytes()) {
        crc ^= b as u64;
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xC96C_5795_D787_0F42;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}"#.into(),
        },
        H1BTask {
            task_id: "h1b_18_splitmix64_chain_4step".into(),
            category: "hash_mixing".into(),
            prompt: "Starting from `state = x` and checksum `h = 0u64`, run 4 steps of SplitMix64:\n\
                     `state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);`\n\
                     `let mut z = state;`\n\
                     `z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);`\n\
                     `z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);`\n\
                     `z ^= z >> 31;`\n\
                     `h = h.rotate_left(7) ^ z;`\n\
                     Return `h ^ y.rotate_left(17)`.".into(),
            reference_solution: r#"pub fn solve(x: u64, y: u64) -> u64 {
    let mut state = x;
    let mut h = 0u64;
    for _ in 0..4 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        h = h.rotate_left(7) ^ z;
    }
    h ^ y.rotate_left(17)
}"#.into(),
        },
        H1BTask {
            task_id: "h1b_19_zigzag_encode_decode_mix".into(),
            category: "signed_wrapping".into(),
            prompt: "Compute:\n\
                     1) `enc_x = (((x as i64) << 1) ^ ((x as i64) >> 63)) as u64` (ZigZag encode of `x as i64`).\n\
                     2) `dec_y = ((y >> 1) ^ (y & 1).wrapping_neg()) as i64` (ZigZag decode of `y`).\n\
                     3) `sat_sum = (x as i64).saturating_add(dec_y) as u64`.\n\
                     4) Fold `[enc_x, dec_y as u64, sat_sum]` via `h = h.rotate_left(7) ^ v` from `h = 0`, and return `h ^ y.rotate_left(17)`.".into(),
            reference_solution: r#"pub fn solve(x: u64, y: u64) -> u64 {
    let sx = x as i64;
    let enc_x = ((sx << 1) ^ (sx >> 63)) as u64;
    let dec_y = ((y >> 1) ^ (y & 1).wrapping_neg()) as i64;
    let sat_sum = sx.saturating_add(dec_y) as u64;
    let mut h = 0u64;
    for v in [enc_x, dec_y as u64, sat_sum] {
        h = h.rotate_left(7) ^ v;
    }
    h ^ y.rotate_left(17)
}"#.into(),
        },
        H1BTask {
            task_id: "h1b_20_swar_byte_sat_add_abs_diff".into(),
            category: "swar_simd".into(),
            prompt: "Treat `x` and `y` as 8 little-endian `u8` lanes (`x.to_le_bytes()`, `y.to_le_bytes()`). Compute two packed 64-bit results:\n\
                     - `sat_add`: lane `i` is `xi.saturating_add(yi)`\n\
                     - `abs_diff`: lane `i` is `xi.abs_diff(yi)`\n\
                     Pack both back as little-endian `u64` and return `sat_add ^ abs_diff.rotate_left(13)`.".into(),
            reference_solution: r#"pub fn solve(x: u64, y: u64) -> u64 {
    let xb = x.to_le_bytes();
    let yb = y.to_le_bytes();
    let mut sa = [0u8; 8];
    let mut ad = [0u8; 8];
    for i in 0..8 {
        sa[i] = xb[i].saturating_add(yb[i]);
        ad[i] = xb[i].abs_diff(yb[i]);
    }
    u64::from_le_bytes(sa) ^ u64::from_le_bytes(ad).rotate_left(13)
}"#.into(),
        },
        H1BTask {
            task_id: "h1b_21_carryless_mul_gf2_64".into(),
            category: "gf2_algebra".into(),
            prompt: "Compute the full 128-bit carry-less multiplication (polynomial product over GF(2)) of `x` and `y`: `prod = XOR_{i=0..63 where (y >> i) & 1 == 1} ((x as u128) << i)`. Return `(prod as u64) ^ ((prod >> 64) as u64)`.".into(),
            reference_solution: r#"pub fn solve(x: u64, y: u64) -> u64 {
    let mut prod = 0u128;
    let x128 = x as u128;
    for i in 0..64u32 {
        if ((y >> i) & 1) != 0 {
            prod ^= x128 << i;
        }
    }
    (prod as u64) ^ ((prod >> 64) as u64)
}"#.into(),
        },
        H1BTask {
            task_id: "h1b_22_gray_code_inverse_hamming".into(),
            category: "bit_twiddling".into(),
            prompt: "Compute:\n\
                     1) `g = x ^ (x >> 1)` (binary-to-Gray of `x`).\n\
                     2) `b` = Gray-to-binary inverse of `y` (the unique `u64` such that `b ^ (b >> 1) == y`).\n\
                     3) `hamming = (g ^ b).count_ones()`.\n\
                     Return `g.wrapping_add(b).rotate_left(hamming & 63) ^ (hamming as u64)`.".into(),
            reference_solution: r#"pub fn solve(x: u64, y: u64) -> u64 {
    let g = x ^ (x >> 1);
    let mut b = y;
    b ^= b >> 32;
    b ^= b >> 16;
    b ^= b >> 8;
    b ^= b >> 4;
    b ^= b >> 2;
    b ^= b >> 1;
    let hamming = (g ^ b).count_ones();
    g.wrapping_add(b).rotate_left(hamming & 63) ^ (hamming as u64)
}"#.into(),
        },
        H1BTask {
            task_id: "h1b_23_bit_matrix_8x8_transpose_gf2_mul".into(),
            category: "gf2_algebra".into(),
            prompt: "Treat any `u64` `m` as an `8x8` bit matrix where entry `(r, c)` (`0 <= r, c < 8`) is bit `r * 8 + c` (`(m >> (r * 8 + c)) & 1`).\n\
                     1) Compute `t = transpose(x)` where bit `(c, r)` of `t` equals bit `(r, c)` of `x`.\n\
                     2) Compute `p = matmul_gf2(t, y)` where bit `(r, c)` of `p` is `XOR_{k=0..8} (t[r, k] & y[k, c])`.\n\
                     Return `t ^ p`.".into(),
            reference_solution: r#"pub fn solve(x: u64, y: u64) -> u64 {
    let mut t = 0u64;
    for r in 0..8usize {
        for c in 0..8usize {
            if ((x >> (r * 8 + c)) & 1) != 0 {
                t |= 1u64 << (c * 8 + r);
            }
        }
    }
    let mut p = 0u64;
    for r in 0..8usize {
        for c in 0..8usize {
            let mut acc = 0u64;
            for k in 0..8usize {
                let a = (t >> (r * 8 + k)) & 1;
                let b = (y >> (k * 8 + c)) & 1;
                acc ^= a & b;
            }
            if acc != 0 {
                p |= 1u64 << (r * 8 + c);
            }
        }
    }
    t ^ p
}"#.into(),
        },
        H1BTask {
            task_id: "h1b_24_compiler_lab_loop_switch_fold".into(),
            category: "schema2_control_flow".into(),
            prompt: "Execute a `compiler-lab` schema-2 state machine starting at `acc = x`, `h = 0u64`:\n\
                     1) Bounded loop `count = y % 9`: for `idx in 0..count`: `acc = acc.wrapping_add(y ^ idx).rotate_left(((idx + 5) & 63) as u32)`; fold `h = h.rotate_left(7) ^ acc`.\n\
                     2) Signed-less branch: if `(acc as i64) < ((y ^ 0x5A5A_5A5A_5A5A_5A5A) as i64)` then `acc = acc.wrapping_sub(y | 1)` else `acc = acc ^ y.swap_bytes()`; fold `h = h.rotate_left(7) ^ acc`.\n\
                     3) 4-arm switch on `acc & 3`:\n\
                        - `0 => acc = acc.wrapping_mul(0x9E37_79B9_7F4A_7C15)`\n\
                        - `1 => acc = ((acc as i64).wrapping_shr((y & 63) as u32)) as u64`\n\
                        - `2 => acc = acc.reverse_bits() ^ y`\n\
                        - `_ => acc = (acc.count_ones() as u64).wrapping_add(acc.leading_zeros() as u64).wrapping_add(y)`\n\
                        Fold `h = h.rotate_left(7) ^ acc`.\n\
                     Return `h ^ y.rotate_left(17)`.".into(),
            reference_solution: r#"pub fn solve(x: u64, y: u64) -> u64 {
    let mut acc = x;
    let mut h = 0u64;
    let count = y % 9;
    for idx in 0..count {
        acc = acc
            .wrapping_add(y ^ idx)
            .rotate_left(((idx + 5) & 63) as u32);
        h = h.rotate_left(7) ^ acc;
    }
    if (acc as i64) < ((y ^ 0x5A5A_5A5A_5A5A_5A5A) as i64) {
        acc = acc.wrapping_sub(y | 1);
    } else {
        acc ^= y.swap_bytes();
    }
    h = h.rotate_left(7) ^ acc;
    acc = match acc & 3 {
        0 => acc.wrapping_mul(0x9E37_79B9_7F4A_7C15),
        1 => ((acc as i64).wrapping_shr((y & 63) as u32)) as u64,
        2 => acc.reverse_bits() ^ y,
        _ => (acc.count_ones() as u64)
            .wrapping_add(acc.leading_zeros() as u64)
            .wrapping_add(y),
    };
    h = h.rotate_left(7) ^ acc;
    h ^ y.rotate_left(17)
}"#.into(),
        },
    ]
}

type H1BRunOutcome = (bool, Option<Vec<u64>>, bool, Option<String>, f64);

fn compile_and_run_h1b_vectors(
    candidate_code: &str,
    vectors: &[(u64, u64)],
    rustc_bin: &str,
    compile_timeout: Duration,
    exec_timeout: Duration,
    mem_mb: u64,
) -> Result<H1BRunOutcome> {
    let t0 = Instant::now();
    if let Err(e) = validate_safe_rust_candidate(candidate_code) {
        return Ok((
            false,
            None,
            false,
            Some(format!("safety_rejected:{e}")),
            t0.elapsed().as_secs_f64() * 1e3,
        ));
    }
    let sandbox = TempSandboxDir::new("h1b_eval")?;
    let mut vec_lit = String::new();
    for &(x, y) in vectors {
        vec_lit.push_str(&format!("    ({x}u64, {y}u64),\n"));
    }
    let harness = format!(
        "#![forbid(unsafe_code)]\n\
         #![allow(dead_code, unused_variables, unused_parens)]\n\
         mod candidate {{\n\
         {candidate_code}\n\
         }}\n\
         const VECTORS: &[(u64, u64)] = &[\n\
         {vec_lit}\
         ];\n\
         fn main() {{\n\
             for &(x, y) in VECTORS {{\n\
                 println!(\"{{}}\", candidate::solve(x, y));\n\
             }}\n\
         }}\n"
    );
    let src_path = sandbox.path().join("main.rs");
    let bin_path = sandbox.path().join("h1b_bin");
    fs::write(&src_path, harness)?;

    let compile_res = run_sandboxed_process(
        rustc_bin,
        &[
            "--edition=2021",
            "-C",
            "opt-level=2",
            "main.rs",
            "-o",
            "h1b_bin",
        ],
        sandbox.path(),
        None,
        compile_timeout,
        None,
    )?;
    if compile_res.timed_out {
        return Ok((
            false,
            None,
            true,
            Some("rustc_compile_timeout".into()),
            t0.elapsed().as_secs_f64() * 1e3,
        ));
    }
    if !compile_res.success {
        return Ok((
            false,
            None,
            false,
            Some("rustc_compile_error".into()),
            t0.elapsed().as_secs_f64() * 1e3,
        ));
    }

    let bin_str = bin_path.to_string_lossy().to_string();
    let run_res = run_sandboxed_process(
        &bin_str,
        &[],
        sandbox.path(),
        None,
        exec_timeout,
        Some(mem_mb),
    )?;
    let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
    if run_res.timed_out {
        return Ok((true, None, true, Some("exec_timeout".into()), wall_ms));
    }
    if !run_res.success {
        return Ok((
            true,
            None,
            false,
            Some(format!("runtime_error:rc={:?}", run_res.exit_code)),
            wall_ms,
        ));
    }
    let mut outputs = Vec::with_capacity(vectors.len());
    for line in run_res.stdout.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        match trimmed.parse::<u64>() {
            Ok(v) => outputs.push(v),
            Err(_) => {
                return Ok((true, None, false, Some("malformed_output".into()), wall_ms));
            }
        }
    }
    if outputs.len() != vectors.len() {
        return Ok((
            true,
            None,
            false,
            Some(format!(
                "output_count_mismatch:{}_vs_{}",
                outputs.len(),
                vectors.len()
            )),
            wall_ms,
        ));
    }
    Ok((true, Some(outputs), false, None, wall_ms))
}

#[allow(clippy::too_many_arguments)]
pub fn eval_h1b_candidate_rust(
    task: &H1BTask,
    candidate_code: &str,
    vectors: &[(u64, u64)],
    golden_outputs: &[u64],
    rustc_bin: &str,
    compile_timeout: Duration,
    exec_timeout: Duration,
    mem_mb: u64,
) -> Result<H1BEvalVerdict> {
    let expected_checksum = fold_h1b_outputs(golden_outputs);
    let (compiled, outputs_opt, timed_out, err, wall_ms) = compile_and_run_h1b_vectors(
        candidate_code,
        vectors,
        rustc_bin,
        compile_timeout,
        exec_timeout,
        mem_mb,
    )?;
    match outputs_opt {
        Some(outputs) => {
            let observed_checksum = fold_h1b_outputs(&outputs);
            let exact_match = outputs == golden_outputs && observed_checksum == expected_checksum;
            Ok(H1BEvalVerdict {
                task_id: task.task_id.clone(),
                compiled,
                passed: exact_match,
                vectors_checked: outputs.len(),
                expected_checksum,
                observed_checksum: Some(observed_checksum),
                timed_out,
                error_kind: if exact_match {
                    None
                } else {
                    Some("vector_checksum_mismatch".into())
                },
                wall_ms,
            })
        }
        None => Ok(H1BEvalVerdict {
            task_id: task.task_id.clone(),
            compiled,
            passed: false,
            vectors_checked: 0,
            expected_checksum,
            observed_checksum: None,
            timed_out,
            error_kind: err,
            wall_ms,
        }),
    }
}

/// Public synthetic probe pairs for ZERO-hidden-test cross-model differential fuzzing on H1-B.
const H1B_PUBLIC_DIFF_PROBES: [(u64, u64); 12] = [
    (0, 0),
    (1, 0),
    (0, 1),
    (1, 1),
    (42, 7),
    (u64::MAX, 1),
    (i64::MIN as u64, u64::MAX),
    (i64::MAX as u64, 31),
    (0x0123_4567_89AB_CDEF, 63),
    (0x5555_5555_5555_5555, 0xAAAA_AAAA_AAAA_AAAA),
    (1u64 << 32, 32),
    (0xDEAD_BEEF_CAFE_BABE, 17),
];

pub fn build_h1b_diff_repair_prompt(
    spec: &str,
    own_code: &str,
    peer_code: &str,
    x: u64,
    y: u64,
    own_out: u64,
    peer_out: u64,
) -> String {
    format!(
        "Review and fix your pure-Rust `pub fn solve(x: u64, y: u64) -> u64` implementation.\n\
         Two independent candidate implementations disagreed on a synthetic edge-case input.\n\
         Re-check bit widths, wrapping arithmetic, signed vs unsigned shifts, mask widths (`& 63`), and endianness carefully.\n\
         Return ONLY the corrected ```rust ... ``` code block.\n\n\
         Specification:\n\
         {spec}\n\n\
         Your previous candidate:\n\
         ```rust\n\
         {own_code}\n\
         ```\n\n\
         Alternative candidate:\n\
         ```rust\n\
         {peer_code}\n\
         ```\n\n\
         Disagreement input: x = 0x{x:016x} ({x}), y = 0x{y:016x} ({y})\n\
         Your output:        0x{own_out:016x} ({own_out})\n\
         Alternative output: 0x{peer_out:016x} ({peer_out})\n"
    )
}

// ---------------------------------------------------------------------------
// Track H1-C: Real Multi-File Rust Algorithmic & Bug-Fix SWE Suite (`N = 16`)
// Compiled & verified with real `rustc --test -O` + randomized property tests
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct H1CTask {
    pub task_id: String,
    pub category: String,
    pub support_mod: String,
    pub support_source: String,
    pub target_mod: String,
    pub buggy_target_source: String,
    pub golden_target_source: String,
    pub bug_report: String,
    pub hidden_tests_source: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct H1CEvalVerdict {
    pub task_id: String,
    pub compiled: bool,
    pub passed: bool,
    pub timed_out: bool,
    pub error_kind: Option<String>,
    pub wall_ms: f64,
}

/// Strictly `&str`-only prompt builder for Track H1-C (shows ONLY the multi-file source and
/// terse bug report — ZERO hidden test code or golden patches!).
pub fn build_h1c_swe_prompt(
    support_mod: &str,
    support_source: &str,
    target_mod: &str,
    buggy_target_source: &str,
    bug_report: &str,
) -> String {
    format!(
        "Fix the bug(s) in the Rust module `{target_mod}.rs` of the multi-file crate shown below.\n\
         Requirements:\n\
         - Do NOT change public struct/enum/function signatures.\n\
         - Pure safe Rust only (no `unsafe`, no external crates, no I/O).\n\
         - Return ONLY a single ```rust ... ``` code block containing the complete fixed `{target_mod}.rs` file.\n\n\
         Bug report:\n\
         {bug_report}\n\n\
         Read-only dependency module `{support_mod}.rs`:\n\
         ```rust\n\
         {support_source}\n\
         ```\n\n\
         Buggy target module `{target_mod}.rs`:\n\
         ```rust\n\
         {buggy_target_source}\n\
         ```\n"
    )
}

pub fn build_h1c_tasks() -> Vec<H1CTask> {
    let mut tasks = build_h1c_tasks_part1();
    tasks.extend(build_h1c_tasks_part2());
    tasks
}

fn build_h1c_tasks_part1() -> Vec<H1CTask> {
    vec![
        // 1. Dijkstra edge-case bug (stale heap entry + parallel edges + zero-weight + overflow)
        H1CTask {
            task_id: "h1c_01_dijkstra_edge_cases".into(),
            category: "shortest_path".into(),
            support_mod: "types".into(),
            support_source: r#"#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Edge {
    pub to: usize,
    pub weight: u64,
}

#[derive(Debug, Clone)]
pub struct Graph {
    pub adj: Vec<Vec<Edge>>,
}

impl Graph {
    pub fn new(n: usize) -> Self {
        Self { adj: vec![Vec::new(); n] }
    }
    pub fn add_edge(&mut self, from: usize, to: usize, weight: u64) {
        if from < self.adj.len() && to < self.adj.len() {
            self.adj[from].push(Edge { to, weight });
        }
    }
}"#.into(),
            target_mod: "solver".into(),
            buggy_target_source: r#"use crate::types::Graph;
use std::collections::BinaryHeap;
use std::cmp::Reverse;

/// Return shortest distance from `src` to `dst` in directed non-negative graph `g`.
/// Returns `None` if `src`/`dst` out of bounds or unreachable.
pub fn shortest_path(g: &Graph, src: usize, dst: usize) -> Option<u64> {
    let n = g.adj.len();
    if src >= n || dst >= n {
        return None;
    }
    let mut dist = vec![u64::MAX; n];
    let mut visited = vec![false; n];
    let mut heap = BinaryHeap::new();
    dist[src] = 0;
    heap.push(Reverse((0u64, src)));
    while let Some(Reverse((d, u))) = heap.pop() {
        if u == dst {
            return Some(d);
        }
        // BUG: marks visited before relaxing parallel/shorter edges properly and uses wrong check
        if visited[u] {
            continue;
        }
        visited[u] = true;
        for e in &g.adj[u] {
            if visited[e.to] {
                continue;
            }
            let nd = d + e.weight;
            // BUG: updates only if strictly less AND immediately marks visited[e.to] = true!
            if nd < dist[e.to] {
                dist[e.to] = nd;
                visited[e.to] = true;
                heap.push(Reverse((nd, e.to)));
            }
        }
    }
    None
}"#.into(),
            golden_target_source: r#"use crate::types::Graph;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// Return shortest distance from `src` to `dst` in directed non-negative graph `g`.
/// Returns `None` if `src`/`dst` out of bounds or unreachable.
pub fn shortest_path(g: &Graph, src: usize, dst: usize) -> Option<u64> {
    let n = g.adj.len();
    if src >= n || dst >= n {
        return None;
    }
    let mut dist: Vec<Option<u64>> = vec![None; n];
    let mut heap = BinaryHeap::new();
    dist[src] = Some(0);
    heap.push(Reverse((0u64, src)));
    while let Some(Reverse((d, u))) = heap.pop() {
        if dist[u].map(|best| d > best).unwrap_or(true) {
            continue;
        }
        if u == dst {
            return Some(d);
        }
        for e in &g.adj[u] {
            let nd = d.saturating_add(e.weight);
            if dist[e.to].map(|best| nd < best).unwrap_or(true) {
                dist[e.to] = Some(nd);
                heap.push(Reverse((nd, e.to)));
            }
        }
    }
    None
}"#.into(),
            bug_report: "shortest_path returns suboptimal distances on graphs with diamond shortcuts, parallel edges, or zero-weight multi-hop paths, and can overflow on huge edge weights.".into(),
            hidden_tests_source: r#"use crate::solver::shortest_path;
use crate::types::Graph;

fn naive_bellman_ford(g: &Graph, src: usize, dst: usize) -> Option<u64> {
    let n = g.adj.len();
    if src >= n || dst >= n { return None; }
    let mut d: Vec<Option<u64>> = vec![None; n];
    d[src] = Some(0);
    for _ in 0..n {
        let mut changed = false;
        for u in 0..n {
            let Some(du) = d[u] else { continue; };
            for e in &g.adj[u] {
                let nd = du.saturating_add(e.weight);
                if d[e.to].map(|cur| nd < cur).unwrap_or(true) {
                    d[e.to] = Some(nd);
                    changed = true;
                }
            }
        }
        if !changed { break; }
    }
    d[dst]
}

#[test]
fn test_dijkstra_corners_and_64_random_properties() {
    let mut g = Graph::new(4);
    g.add_edge(0, 1, 10);
    g.add_edge(0, 2, 1);
    g.add_edge(2, 1, 2);
    g.add_edge(1, 3, 1);
    assert_eq!(shortest_path(&g, 0, 3), Some(4));
    assert_eq!(shortest_path(&g, 0, 0), Some(0));
    assert_eq!(shortest_path(&g, 3, 0), None);
    assert_eq!(shortest_path(&g, 0, 99), None);

    let mut g2 = Graph::new(3);
    g2.add_edge(0, 1, u64::MAX - 5);
    g2.add_edge(1, 2, 100);
    assert_eq!(shortest_path(&g2, 0, 2), Some(u64::MAX));

    let mut s = 0xD11E_571A_0001u64;
    let mut next = || {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    for _ in 0..64 {
        let n = (next() % 14 + 3) as usize;
        let m = (next() % 40 + n as u64) as usize;
        let mut gr = Graph::new(n);
        for _ in 0..m {
            let u = (next() as usize) % n;
            let v = (next() as usize) % n;
            let w = if next() % 5 == 0 { 0 } else { next() % 50 };
            gr.add_edge(u, v, w);
        }
        let src = (next() as usize) % n;
        let dst = (next() as usize) % n;
        assert_eq!(shortest_path(&gr, src, dst), naive_bellman_ford(&gr, src, dst));
    }
}"#.into(),
        },

        // 2. Union-Find path-compression / rank / component-size bug
        H1CTask {
            task_id: "h1c_02_union_find_rank_compress".into(),
            category: "disjoint_set".into(),
            support_mod: "types".into(),
            support_source: r#"#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ComponentStats {
    pub components: usize,
    pub largest: usize,
}"#.into(),
            target_mod: "solver".into(),
            buggy_target_source: r#"use crate::types::ComponentStats;

pub struct UnionFind {
    parent: Vec<usize>,
    size: Vec<usize>,
    components: usize,
}

impl UnionFind {
    pub fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            size: vec![1; n],
            components: n,
        }
    }

    pub fn find(&mut self, x: usize) -> usize {
        if self.parent[x] != x {
            let r = self.find(self.parent[x]);
            self.parent[x] = r;
        }
        self.parent[x]
    }

    /// Merge sets containing `a` and `b`. Returns `true` iff they were previously disjoint.
    pub fn union(&mut self, a: usize, b: usize) -> bool {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            // BUG: decrements components even on redundant union!
            self.components = self.components.saturating_sub(1);
            return false;
        }
        // BUG: attaches smaller to larger wrong way AND overwrites wrong root's size
        if self.size[ra] < self.size[rb] {
            self.parent[ra] = rb;
            self.size[ra] += self.size[rb];
        } else {
            self.parent[rb] = ra;
            self.size[rb] += self.size[ra];
        }
        self.components -= 1;
        true
    }

    pub fn connected(&mut self, a: usize, b: usize) -> bool {
        self.find(a) == self.find(b)
    }

    pub fn component_size(&mut self, x: usize) -> usize {
        let r = self.find(x);
        self.size[r]
    }

    pub fn stats(&self) -> ComponentStats {
        let largest = self.size.iter().copied().max().unwrap_or(0);
        ComponentStats {
            components: self.components,
            largest,
        }
    }
}"#.into(),
            golden_target_source: r#"use crate::types::ComponentStats;

pub struct UnionFind {
    parent: Vec<usize>,
    size: Vec<usize>,
    components: usize,
}

impl UnionFind {
    pub fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            size: vec![1; n],
            components: n,
        }
    }

    pub fn find(&mut self, x: usize) -> usize {
        if self.parent[x] != x {
            let r = self.find(self.parent[x]);
            self.parent[x] = r;
        }
        self.parent[x]
    }

    /// Merge sets containing `a` and `b`. Returns `true` iff they were previously disjoint.
    pub fn union(&mut self, a: usize, b: usize) -> bool {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return false;
        }
        if self.size[ra] < self.size[rb] {
            self.parent[ra] = rb;
            self.size[rb] += self.size[ra];
        } else {
            self.parent[rb] = ra;
            self.size[ra] += self.size[rb];
        }
        self.components -= 1;
        true
    }

    pub fn connected(&mut self, a: usize, b: usize) -> bool {
        self.find(a) == self.find(b)
    }

    pub fn component_size(&mut self, x: usize) -> usize {
        let r = self.find(x);
        self.size[r]
    }

    pub fn stats(&self) -> ComponentStats {
        let mut largest = 0usize;
        for i in 0..self.parent.len() {
            if self.parent[i] == i && self.size[i] > largest {
                largest = self.size[i];
            }
        }
        ComponentStats {
            components: self.components,
            largest,
        }
    }
}"#.into(),
            bug_report: "UnionFind reports incorrect component_size, largest component, and component counts after merging and repeated/redundant union calls.".into(),
            hidden_tests_source: r#"use crate::solver::UnionFind;

#[test]
fn test_union_find_corners_and_64_random_properties() {
    let mut uf = UnionFind::new(5);
    assert!(uf.union(0, 1));
    assert!(!uf.union(0, 1));
    assert_eq!(uf.component_size(0), 2);
    assert_eq!(uf.component_size(1), 2);
    assert_eq!(uf.stats().components, 4);
    assert_eq!(uf.stats().largest, 2);
    assert!(uf.union(2, 3));
    assert!(uf.union(1, 3));
    assert_eq!(uf.component_size(2), 4);
    assert_eq!(uf.stats().components, 2);
    assert_eq!(uf.stats().largest, 4);

    let uf0 = UnionFind::new(0);
    assert_eq!(uf0.stats().components, 0);
    assert_eq!(uf0.stats().largest, 0);

    let mut s = 0x0F12_3456_789Au64;
    let mut next = || {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    for _ in 0..64 {
        let n = (next() % 20 + 2) as usize;
        let mut dsu = UnionFind::new(n);
        let mut color: Vec<usize> = (0..n).collect();
        for _ in 0..(n * 3) {
            let a = (next() as usize) % n;
            let b = (next() as usize) % n;
            let ca = color[a];
            let cb = color[b];
            let expected_merged = ca != cb;
            if expected_merged {
                for c in &mut color {
                    if *c == cb { *c = ca; }
                }
            }
            assert_eq!(dsu.union(a, b), expected_merged);
            assert_eq!(dsu.connected(a, b), true);
            let q = (next() as usize) % n;
            let exp_sz = color.iter().filter(|&&c| c == color[q]).count();
            assert_eq!(dsu.component_size(q), exp_sz);
            let mut counts = std::collections::BTreeMap::<usize, usize>::new();
            for &c in &color { *counts.entry(c).or_insert(0) += 1; }
            assert_eq!(dsu.stats().components, counts.len());
            assert_eq!(dsu.stats().largest, counts.values().copied().max().unwrap_or(0));
        }
    }
}"#.into(),
        },

        // 3. Kahn topological sort cycle + lexicographic + duplicate edges bug
        H1CTask {
            task_id: "h1c_03_kahn_toposort_cycle".into(),
            category: "graph_toposort".into(),
            support_mod: "graph".into(),
            support_source: r#"#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TopoError {
    CycleDetected,
    InvalidNode,
}"#.into(),
            target_mod: "solver".into(),
            buggy_target_source: r#"use crate::graph::TopoError;
use std::collections::VecDeque;

/// Compute the lexicographically smallest topological ordering of nodes `0..n`
/// given directed edges `(u, v)` meaning `u` must precede `v`.
/// Duplicate edges are allowed and must not break ordering.
/// Self-loops or any directed cycle must return `Err(TopoError::CycleDetected)`.
pub fn lex_topo_sort(n: usize, edges: &[(usize, usize)]) -> Result<Vec<usize>, TopoError> {
    let mut adj = vec![Vec::new(); n];
    let mut indeg = vec![0usize; n];
    for &(u, v) in edges {
        if u >= n || v >= n {
            return Err(TopoError::InvalidNode);
        }
        adj[u].push(v);
        indeg[v] += 1;
    }
    // BUG 1: Uses FIFO queue instead of min-heap, so result is not lexicographically smallest.
    // BUG 2: Does not check order.len() < n, so silently returns partial order on cycles!
    let mut q = VecDeque::new();
    for (i, &d) in indeg.iter().enumerate() {
        if d == 0 {
            q.push_back(i);
        }
    }
    let mut order = Vec::new();
    while let Some(u) = q.pop_front() {
        order.push(u);
        for &v in &adj[u] {
            indeg[v] -= 1;
            if indeg[v] == 0 {
                q.push_back(v);
            }
        }
    }
    Ok(order)
}"#.into(),
            golden_target_source: r#"use crate::graph::TopoError;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// Compute the lexicographically smallest topological ordering of nodes `0..n`
/// given directed edges `(u, v)` meaning `u` must precede `v`.
/// Duplicate edges are allowed and must not break ordering.
/// Self-loops or any directed cycle must return `Err(TopoError::CycleDetected)`.
pub fn lex_topo_sort(n: usize, edges: &[(usize, usize)]) -> Result<Vec<usize>, TopoError> {
    let mut adj = vec![Vec::new(); n];
    let mut indeg = vec![0usize; n];
    for &(u, v) in edges {
        if u >= n || v >= n {
            return Err(TopoError::InvalidNode);
        }
        adj[u].push(v);
        indeg[v] += 1;
    }
    let mut heap = BinaryHeap::new();
    for (i, &d) in indeg.iter().enumerate() {
        if d == 0 {
            heap.push(Reverse(i));
        }
    }
    let mut order = Vec::with_capacity(n);
    while let Some(Reverse(u)) = heap.pop() {
        order.push(u);
        for &v in &adj[u] {
            indeg[v] -= 1;
            if indeg[v] == 0 {
                heap.push(Reverse(v));
            }
        }
    }
    if order.len() != n {
        return Err(TopoError::CycleDetected);
    }
    Ok(order)
}"#.into(),
            bug_report: "lex_topo_sort returns a partial ordering instead of CycleDetected on cyclic graphs / self-loops, and does not produce the lexicographically smallest valid topological order.".into(),
            hidden_tests_source: r#"use crate::graph::TopoError;
use crate::solver::lex_topo_sort;

fn ref_lex_topo(n: usize, edges: &[(usize, usize)]) -> Result<Vec<usize>, TopoError> {
    let mut indeg = vec![0usize; n];
    let mut adj = vec![Vec::new(); n];
    for &(u, v) in edges {
        if u >= n || v >= n { return Err(TopoError::InvalidNode); }
        adj[u].push(v);
        indeg[v] += 1;
    }
    let mut used = vec![false; n];
    let mut res = Vec::with_capacity(n);
    for _ in 0..n {
        let pick = (0..n).find(|&i| !used[i] && indeg[i] == 0);
        let Some(u) = pick else { return Err(TopoError::CycleDetected); };
        used[u] = true;
        res.push(u);
        for &v in &adj[u] { indeg[v] -= 1; }
    }
    Ok(res)
}

#[test]
fn test_kahn_corners_and_64_random_properties() {
    assert_eq!(lex_topo_sort(3, &[(2, 0), (1, 0)]), Ok(vec![1, 2, 0]));
    assert_eq!(lex_topo_sort(4, &[(3, 1), (2, 0), (1, 0)]), Ok(vec![2, 3, 1, 0]));
    assert_eq!(lex_topo_sort(2, &[(0, 1), (1, 0)]), Err(TopoError::CycleDetected));
    assert_eq!(lex_topo_sort(2, &[(1, 1)]), Err(TopoError::CycleDetected));
    assert_eq!(lex_topo_sort(2, &[(0, 5)]), Err(TopoError::InvalidNode));
    assert_eq!(lex_topo_sort(3, &[(0, 2), (0, 2), (2, 1)]), Ok(vec![0, 2, 1]));

    let mut s = 0x7090_5017_0003u64;
    let mut next = || {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    for idx in 0..64 {
        let n = (next() % 12 + 2) as usize;
        let mut edges = Vec::new();
        let make_dag = idx % 3 != 0;
        let mut perm: Vec<usize> = (0..n).collect();
        for i in (1..n).rev() {
            let j = (next() as usize) % (i + 1);
            perm.swap(i, j);
        }
        let m = (next() % 24 + 1) as usize;
        for _ in 0..m {
            let a = (next() as usize) % n;
            let b = (next() as usize) % n;
            if make_dag {
                if a < b { edges.push((perm[a], perm[b])); }
            } else {
                edges.push((a, b));
            }
        }
        assert_eq!(lex_topo_sort(n, &edges), ref_lex_topo(n, &edges));
    }
}"#.into(),
        },

        // 4. Weighted Edit-Distance DP bug (unicode chars + custom costs + swap/init)
        H1CTask {
            task_id: "h1c_04_edit_distance_dp".into(),
            category: "dynamic_programming".into(),
            support_mod: "cost".into(),
            support_source: r#"#[derive(Debug, Clone, Copy)]
pub struct EditCosts {
    pub insert: u32,
    pub delete: u32,
    pub replace: u32,
}

impl Default for EditCosts {
    fn default() -> Self {
        Self { insert: 1, delete: 1, replace: 1 }
    }
}"#.into(),
            target_mod: "solver".into(),
            buggy_target_source: r#"use crate::cost::EditCosts;

/// Compute minimum weighted Levenshtein edit distance to transform `a` into `b`
/// over Unicode scalar values (`char`), with custom insert/delete/replace costs.
/// Note: replacing identical characters costs `0`; replacing distinct characters
/// costs `min(costs.replace, costs.delete + costs.insert)`.
pub fn edit_distance(a: &str, b: &str, costs: EditCosts) -> u32 {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    let m = ab.len();
    let n = bb.len();
    // BUG 1: Operates on UTF-8 bytes instead of Unicode chars.
    // BUG 2: Initializes base rows with `i as u32` instead of multiplying by delete/insert cost.
    // BUG 3: Does not allow delete+insert when cheaper than replace.
    let mut dp = vec![vec![0u32; n + 1]; m + 1];
    for i in 0..=m {
        dp[i][0] = i as u32;
    }
    for j in 0..=n {
        dp[0][j] = j as u32;
    }
    for i in 1..=m {
        for j in 1..=n {
            let sub = if ab[i - 1] == bb[j - 1] { 0 } else { costs.replace };
            dp[i][j] = (dp[i - 1][j] + costs.delete)
                .min(dp[i][j - 1] + costs.insert)
                .min(dp[i - 1][j - 1] + sub);
        }
    }
    dp[m][n]
}"#.into(),
            golden_target_source: r#"use crate::cost::EditCosts;

/// Compute minimum weighted Levenshtein edit distance to transform `a` into `b`
/// over Unicode scalar values (`char`), with custom insert/delete/replace costs.
/// Note: replacing identical characters costs `0`; replacing distinct characters
/// costs `min(costs.replace, costs.delete + costs.insert)`.
pub fn edit_distance(a: &str, b: &str, costs: EditCosts) -> u32 {
    let ac: Vec<char> = a.chars().collect();
    let bc: Vec<char> = b.chars().collect();
    let m = ac.len();
    let n = bc.len();
    let rep_cost = costs.replace.min(costs.delete.saturating_add(costs.insert));
    let mut prev = vec![0u32; n + 1];
    let mut curr = vec![0u32; n + 1];
    for j in 0..=n {
        prev[j] = (j as u32).saturating_mul(costs.insert);
    }
    for i in 1..=m {
        curr[0] = (i as u32).saturating_mul(costs.delete);
        for j in 1..=n {
            let sub = if ac[i - 1] == bc[j - 1] { 0 } else { rep_cost };
            curr[j] = (prev[j].saturating_add(costs.delete))
                .min(curr[j - 1].saturating_add(costs.insert))
                .min(prev[j - 1].saturating_add(sub));
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[n]
}"#.into(),
            bug_report: "edit_distance miscomputes distances when insert/delete costs differ from 1, when replace is more expensive than delete+insert, and on multi-byte UTF-8 characters.".into(),
            hidden_tests_source: r#"use crate::cost::EditCosts;
use crate::solver::edit_distance;

fn memo_dist(a: &[char], b: &[char], c: EditCosts) -> u32 {
    let mut dp = vec![vec![0u32; b.len() + 1]; a.len() + 1];
    for i in 1..=a.len() { dp[i][0] = i as u32 * c.delete; }
    for j in 1..=b.len() { dp[0][j] = j as u32 * c.insert; }
    for i in 1..=a.len() {
        for j in 1..=b.len() {
            let mut best = (dp[i - 1][j] + c.delete).min(dp[i][j - 1] + c.insert);
            let sub = if a[i - 1] == b[j - 1] { 0 } else { c.replace };
            best = best.min(dp[i - 1][j - 1] + sub);
            dp[i][j] = best;
        }
    }
    dp[a.len()][b.len()]
}

#[test]
fn test_edit_distance_corners_and_64_random_properties() {
    let c = EditCosts { insert: 3, delete: 5, replace: 100 };
    assert_eq!(edit_distance("a", "b", c), 8);
    assert_eq!(edit_distance("", "abc", c), 9);
    assert_eq!(edit_distance("abc", "", c), 15);
    assert_eq!(edit_distance("café", "cafe", EditCosts::default()), 1);
    assert_eq!(edit_distance("αβγ", "αδγ", EditCosts { insert: 2, delete: 3, replace: 4 }), 4);

    let alphabet = ['a', 'b', 'c', 'é', 'α', 'β'];
    let mut s = 0xED17_D157_0004u64;
    let mut next = || {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    for _ in 0..64 {
        let la = (next() % 10) as usize;
        let lb = (next() % 10) as usize;
        let va: Vec<char> = (0..la).map(|_| alphabet[(next() as usize) % alphabet.len()]).collect();
        let vb: Vec<char> = (0..lb).map(|_| alphabet[(next() as usize) % alphabet.len()]).collect();
        let sa: String = va.iter().collect();
        let sb: String = vb.iter().collect();
        let costs = EditCosts {
            insert: (next() % 9 + 1) as u32,
            delete: (next() % 9 + 1) as u32,
            replace: (next() % 20 + 1) as u32,
        };
        assert_eq!(edit_distance(&sa, &sb, costs), memo_dist(&va, &vb, costs));
    }
}"#.into(),
        },

        // 5. Pratt / recursive-descent expression parser precedence & right-assoc `^` bug
        H1CTask {
            task_id: "h1c_05_pratt_expr_parser".into(),
            category: "parsing".into(),
            support_mod: "lexer".into(),
            support_source: r#"#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Token {
    Num(i64),
    Plus,
    Minus,
    Star,
    Slash,
    Caret,
    LParen,
    RParen,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EvalError {
    LexError,
    ParseError,
    DivByZero,
    NegativeExponent,
    Overflow,
}

pub fn tokenize(input: &str) -> Result<Vec<Token>, EvalError> {
    let mut out = Vec::new();
    let bytes = input.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b' ' | b'\t' | b'\n' | b'\r' => i += 1,
            b'+' => { out.push(Token::Plus); i += 1; }
            b'-' => { out.push(Token::Minus); i += 1; }
            b'*' => { out.push(Token::Star); i += 1; }
            b'/' => { out.push(Token::Slash); i += 1; }
            b'^' => { out.push(Token::Caret); i += 1; }
            b'(' => { out.push(Token::LParen); i += 1; }
            b')' => { out.push(Token::RParen); i += 1; }
            b'0'..=b'9' => {
                let start = i;
                while i < bytes.len() && bytes[i].is_ascii_digit() { i += 1; }
                let s = std::str::from_utf8(&bytes[start..i]).map_err(|_| EvalError::LexError)?;
                let n = s.parse::<i64>().map_err(|_| EvalError::Overflow)?;
                out.push(Token::Num(n));
            }
            _ => return Err(EvalError::LexError),
        }
    }
    Ok(out)
}"#.into(),
            target_mod: "parser".into(),
            buggy_target_source: r#"use crate::lexer::{EvalError, Token, tokenize};

/// Evaluate an arithmetic expression with:
/// - `+`, `-` (lowest precedence, left-associative)
/// - `*`, `/` (middle precedence, left-associative, truncating integer div)
/// - unary `-` (binds looser than `^`, so `-2^2 == -(2^2) == -4`, and `2^-1` is NegativeExponent)
/// - `^` (highest binary precedence, RIGHT-associative: `2^3^2 == 2^(3^2) == 512`)
/// - parentheses `(...)`
/// Must reject trailing tokens, division by zero, negative exponents, and i64 overflow.
pub fn eval_expr(input: &str) -> Result<i64, EvalError> {
    let tokens = tokenize(input)?;
    let mut pos = 0usize;
    let val = parse_add(&tokens, &mut pos)?;
    Ok(val)
}

fn parse_add(toks: &[Token], pos: &mut usize) -> Result<i64, EvalError> {
    let mut acc = parse_mul(toks, pos)?;
    while let Some(tok) = toks.get(*pos) {
        match tok {
            Token::Plus => {
                *pos += 1;
                let r = parse_mul(toks, pos)?;
                acc = acc.checked_add(r).ok_or(EvalError::Overflow)?;
            }
            Token::Minus => {
                *pos += 1;
                let r = parse_mul(toks, pos)?;
                acc = acc.checked_sub(r).ok_or(EvalError::Overflow)?;
            }
            _ => break,
        }
    }
    Ok(acc)
}

fn parse_mul(toks: &[Token], pos: &mut usize) -> Result<i64, EvalError> {
    let mut acc = parse_pow(toks, pos)?;
    while let Some(tok) = toks.get(*pos) {
        match tok {
            Token::Star => {
                *pos += 1;
                let r = parse_pow(toks, pos)?;
                acc = acc.checked_mul(r).ok_or(EvalError::Overflow)?;
            }
            Token::Slash => {
                *pos += 1;
                let r = parse_pow(toks, pos)?;
                if r == 0 {
                    return Err(EvalError::DivByZero);
                }
                acc = acc.checked_div(r).ok_or(EvalError::Overflow)?;
            }
            _ => break,
        }
    }
    Ok(acc)
}

// BUG 1: `^` is parsed left-associatively instead of right-associatively!
// BUG 2: unary `-` binds tighter than `^` so `-2^2` becomes `(-2)^2 == 4` instead of `-4`!
// BUG 3: trailing garbage tokens (like `1 + 2 )`) are not rejected!
fn parse_pow(toks: &[Token], pos: &mut usize) -> Result<i64, EvalError> {
    let mut acc = parse_unary(toks, pos)?;
    while let Some(Token::Caret) = toks.get(*pos) {
        *pos += 1;
        let r = parse_unary(toks, pos)?;
        if r < 0 {
            return Err(EvalError::NegativeExponent);
        }
        let exp = u32::try_from(r).map_err(|_| EvalError::Overflow)?;
        acc = acc.checked_pow(exp).ok_or(EvalError::Overflow)?;
    }
    Ok(acc)
}

fn parse_unary(toks: &[Token], pos: &mut usize) -> Result<i64, EvalError> {
    if let Some(Token::Minus) = toks.get(*pos) {
        *pos += 1;
        let v = parse_unary(toks, pos)?;
        return v.checked_neg().ok_or(EvalError::Overflow);
    }
    parse_primary(toks, pos)
}

fn parse_primary(toks: &[Token], pos: &mut usize) -> Result<i64, EvalError> {
    match toks.get(*pos) {
        Some(Token::Num(n)) => {
            *pos += 1;
            Ok(*n)
        }
        Some(Token::LParen) => {
            *pos += 1;
            let v = parse_add(toks, pos)?;
            if toks.get(*pos) != Some(&Token::RParen) {
                return Err(EvalError::ParseError);
            }
            *pos += 1;
            Ok(v)
        }
        _ => Err(EvalError::ParseError),
    }
}"#.into(),
            golden_target_source: r#"use crate::lexer::{EvalError, Token, tokenize};

/// Evaluate an arithmetic expression with:
/// - `+`, `-` (lowest precedence, left-associative)
/// - `*`, `/` (middle precedence, left-associative, truncating integer div)
/// - unary `-` (binds looser than `^`, so `-2^2 == -(2^2) == -4`, and `2^-1` is NegativeExponent)
/// - `^` (highest binary precedence, RIGHT-associative: `2^3^2 == 2^(3^2) == 512`)
/// - parentheses `(...)`
/// Must reject trailing tokens, division by zero, negative exponents, and i64 overflow.
pub fn eval_expr(input: &str) -> Result<i64, EvalError> {
    let tokens = tokenize(input)?;
    let mut pos = 0usize;
    let val = parse_add(&tokens, &mut pos)?;
    if pos != tokens.len() {
        return Err(EvalError::ParseError);
    }
    Ok(val)
}

fn parse_add(toks: &[Token], pos: &mut usize) -> Result<i64, EvalError> {
    let mut acc = parse_mul(toks, pos)?;
    while let Some(tok) = toks.get(*pos) {
        match tok {
            Token::Plus => {
                *pos += 1;
                let r = parse_mul(toks, pos)?;
                acc = acc.checked_add(r).ok_or(EvalError::Overflow)?;
            }
            Token::Minus => {
                *pos += 1;
                let r = parse_mul(toks, pos)?;
                acc = acc.checked_sub(r).ok_or(EvalError::Overflow)?;
            }
            _ => break,
        }
    }
    Ok(acc)
}

fn parse_mul(toks: &[Token], pos: &mut usize) -> Result<i64, EvalError> {
    let mut acc = parse_unary(toks, pos)?;
    while let Some(tok) = toks.get(*pos) {
        match tok {
            Token::Star => {
                *pos += 1;
                let r = parse_unary(toks, pos)?;
                acc = acc.checked_mul(r).ok_or(EvalError::Overflow)?;
            }
            Token::Slash => {
                *pos += 1;
                let r = parse_unary(toks, pos)?;
                if r == 0 {
                    return Err(EvalError::DivByZero);
                }
                acc = acc.checked_div(r).ok_or(EvalError::Overflow)?;
            }
            _ => break,
        }
    }
    Ok(acc)
}

fn parse_unary(toks: &[Token], pos: &mut usize) -> Result<i64, EvalError> {
    if let Some(Token::Minus) = toks.get(*pos) {
        *pos += 1;
        let v = parse_unary(toks, pos)?;
        return v.checked_neg().ok_or(EvalError::Overflow);
    }
    parse_pow(toks, pos)
}

fn parse_pow(toks: &[Token], pos: &mut usize) -> Result<i64, EvalError> {
    let base = parse_primary(toks, pos)?;
    if let Some(Token::Caret) = toks.get(*pos) {
        *pos += 1;
        let exp_val = parse_unary(toks, pos)?;
        if exp_val < 0 {
            return Err(EvalError::NegativeExponent);
        }
        let exp = u32::try_from(exp_val).map_err(|_| EvalError::Overflow)?;
        return base.checked_pow(exp).ok_or(EvalError::Overflow);
    }
    Ok(base)
}

fn parse_primary(toks: &[Token], pos: &mut usize) -> Result<i64, EvalError> {
    match toks.get(*pos) {
        Some(Token::Num(n)) => {
            *pos += 1;
            Ok(*n)
        }
        Some(Token::LParen) => {
            *pos += 1;
            let v = parse_add(toks, pos)?;
            if toks.get(*pos) != Some(&Token::RParen) {
                return Err(EvalError::ParseError);
            }
            *pos += 1;
            Ok(v)
        }
        _ => Err(EvalError::ParseError),
    }
}"#.into(),
            bug_report: "eval_expr evaluates `2^3^2` as 64 instead of 512, evaluates `-2^2` as 4 instead of -4, and accepts malformed expressions with trailing tokens like `1 + 2 )`.".into(),
            hidden_tests_source: r#"use crate::lexer::EvalError;
use crate::parser::eval_expr;

#[test]
fn test_parser_corners_and_64_random_properties() {
    assert_eq!(eval_expr("2^3^2"), Ok(512));
    assert_eq!(eval_expr("-2^2"), Ok(-4));
    assert_eq!(eval_expr("(-2)^2"), Ok(4));
    assert_eq!(eval_expr("--3^2"), Ok(9));
    assert_eq!(eval_expr("2^-1"), Err(EvalError::NegativeExponent));
    assert_eq!(eval_expr("1 + 2 )"), Err(EvalError::ParseError));
    assert_eq!(eval_expr("10 / (3 - 3)"), Err(EvalError::DivByZero));
    assert_eq!(eval_expr("3 + 4 * 2 / (1 - 5)^2"), Ok(3));
    assert_eq!(eval_expr("10 - 3 - 2"), Ok(5));
    assert_eq!(eval_expr("24 / 6 / 2"), Ok(2));

    let mut s = 0x91A7_7E57_0005u64;
    let mut next = || {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    for _ in 0..64 {
        let a = (next() % 5 + 1) as i64;
        let b = (next() % 3 + 1) as i64;
        let c = (next() % 3) as i64;
        let d = (next() % 9 + 1) as i64;
        let expr = format!("-{a}^{b}^{c} + {d} * ({a} - {b})");
        let pow_bc = b.pow(c as u32);
        let expected = -(a.pow(pow_bc as u32)) + d * (a - b);
        assert_eq!(eval_expr(&expr), Ok(expected));
    }
}"#.into(),
        },

        // 6. Ring-buffer wraparound + overwrite-oldest + drain bug
        H1CTask {
            task_id: "h1c_06_ring_buffer_wraparound".into(),
            category: "data_structures".into(),
            support_mod: "storage".into(),
            support_source: r#"#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PushOutcome<T> {
    Inserted,
    Overwrote(T),
    ZeroCapacity,
}"#.into(),
            target_mod: "ring".into(),
            buggy_target_source: r#"use crate::storage::PushOutcome;

pub struct RingBuffer<T> {
    buf: Vec<Option<T>>,
    head: usize,
    len: usize,
}

impl<T> RingBuffer<T> {
    pub fn with_capacity(cap: usize) -> Self {
        let mut buf = Vec::with_capacity(cap);
        for _ in 0..cap {
            buf.push(None);
        }
        Self { buf, head: 0, len: 0 }
    }

    pub fn capacity(&self) -> usize { self.buf.len() }
    pub fn len(&self) -> usize { self.len }
    pub fn is_empty(&self) -> bool { self.len == 0 }

    /// Push `val`, overwriting and returning the oldest element if full.
    pub fn push_overwrite(&mut self, val: T) -> PushOutcome<T> {
        let cap = self.buf.len();
        if cap == 0 {
            return PushOutcome::ZeroCapacity;
        }
        if self.len == cap {
            let old = self.buf[self.head].replace(val).unwrap();
            // BUG 1: fails to wrap head modulo cap AND increments len beyond cap!
            self.head += 1;
            self.len += 1;
            PushOutcome::Overwrote(old)
        } else {
            let tail = (self.head + self.len) % cap;
            self.buf[tail] = Some(val);
            self.len += 1;
            PushOutcome::Inserted
        }
    }

    pub fn pop_front(&mut self) -> Option<T> {
        if self.len == 0 {
            return None;
        }
        let val = self.buf[self.head].take();
        self.head = (self.head + 1) % self.buf.len();
        self.len -= 1;
        val
    }

    /// Return reference to logical element `idx` (`0` = oldest, `len - 1` = newest).
    pub fn get(&self, idx: usize) -> Option<&T> {
        if idx >= self.len {
            return None;
        }
        // BUG 2: does not wrap `(head + idx) % cap`!
        self.buf.get(self.head + idx).and_then(|o| o.as_ref())
    }

    pub fn drain_all(&mut self) -> Vec<T> {
        let mut out = Vec::with_capacity(self.len);
        while let Some(v) = self.pop_front() {
            out.push(v);
        }
        out
    }
}"#.into(),
            golden_target_source: r#"use crate::storage::PushOutcome;

pub struct RingBuffer<T> {
    buf: Vec<Option<T>>,
    head: usize,
    len: usize,
}

impl<T> RingBuffer<T> {
    pub fn with_capacity(cap: usize) -> Self {
        let mut buf = Vec::with_capacity(cap);
        for _ in 0..cap {
            buf.push(None);
        }
        Self { buf, head: 0, len: 0 }
    }

    pub fn capacity(&self) -> usize { self.buf.len() }
    pub fn len(&self) -> usize { self.len }
    pub fn is_empty(&self) -> bool { self.len == 0 }

    /// Push `val`, overwriting and returning the oldest element if full.
    pub fn push_overwrite(&mut self, val: T) -> PushOutcome<T> {
        let cap = self.buf.len();
        if cap == 0 {
            return PushOutcome::ZeroCapacity;
        }
        if self.len == cap {
            let old = self.buf[self.head].replace(val).unwrap();
            self.head = (self.head + 1) % cap;
            PushOutcome::Overwrote(old)
        } else {
            let tail = (self.head + self.len) % cap;
            self.buf[tail] = Some(val);
            self.len += 1;
            PushOutcome::Inserted
        }
    }

    pub fn pop_front(&mut self) -> Option<T> {
        if self.len == 0 {
            return None;
        }
        let val = self.buf[self.head].take();
        self.head = (self.head + 1) % self.buf.len();
        self.len -= 1;
        val
    }

    /// Return reference to logical element `idx` (`0` = oldest, `len - 1` = newest).
    pub fn get(&self, idx: usize) -> Option<&T> {
        if idx >= self.len || self.buf.is_empty() {
            return None;
        }
        let slot = (self.head + idx) % self.buf.len();
        self.buf[slot].as_ref()
    }

    pub fn drain_all(&mut self) -> Vec<T> {
        let mut out = Vec::with_capacity(self.len);
        while let Some(v) = self.pop_front() {
            out.push(v);
        }
        out
    }
}"#.into(),
            bug_report: "RingBuffer panics or returns None on get() after wraparound, and push_overwrite corrupts head/len once capacity is exceeded.".into(),
            hidden_tests_source: r#"use crate::ring::RingBuffer;
use crate::storage::PushOutcome;
use std::collections::VecDeque;

#[test]
fn test_ring_buffer_corners_and_64_random_properties() {
    let mut r0 = RingBuffer::<i32>::with_capacity(0);
    assert_eq!(r0.push_overwrite(1), PushOutcome::ZeroCapacity);
    assert_eq!(r0.pop_front(), None);
    assert_eq!(r0.get(0), None);

    let mut r = RingBuffer::with_capacity(3);
    assert_eq!(r.push_overwrite(10), PushOutcome::Inserted);
    assert_eq!(r.push_overwrite(20), PushOutcome::Inserted);
    assert_eq!(r.push_overwrite(30), PushOutcome::Inserted);
    assert_eq!(r.push_overwrite(40), PushOutcome::Overwrote(10));
    assert_eq!(r.len(), 3);
    assert_eq!(r.get(0), Some(&20));
    assert_eq!(r.get(2), Some(&40));
    assert_eq!(r.drain_all(), vec![20, 30, 40]);

    let mut s = 0x1146_B0FF_0006u64;
    let mut next = || {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    for _ in 0..64 {
        let cap = (next() % 7 + 1) as usize;
        let mut rb = RingBuffer::with_capacity(cap);
        let mut dq = VecDeque::new();
        for step in 0..40u64 {
            match next() % 4 {
                0 | 1 => {
                    let v = (step * 17 + (next() % 100)) as i64;
                    let exp = if dq.len() == cap {
                        let old = dq.pop_front().unwrap();
                        dq.push_back(v);
                        PushOutcome::Overwrote(old)
                    } else {
                        dq.push_back(v);
                        PushOutcome::Inserted
                    };
                    assert_eq!(rb.push_overwrite(v), exp);
                }
                2 => {
                    assert_eq!(rb.pop_front(), dq.pop_front());
                }
                _ => {
                    assert_eq!(rb.len(), dq.len());
                    for i in 0..dq.len() {
                        assert_eq!(rb.get(i), dq.get(i));
                    }
                    assert_eq!(rb.get(dq.len()), None);
                }
            }
        }
        let exp_all: Vec<i64> = dq.drain(..).collect();
        assert_eq!(rb.drain_all(), exp_all);
        assert!(rb.is_empty());
    }
}"#.into(),
        },

        // 7. Interval merge & intersection boundary bug
        H1CTask {
            task_id: "h1c_07_interval_merge_boundary".into(),
            category: "intervals".into(),
            support_mod: "interval".into(),
            support_source: r#"#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct Interval {
    pub start: i64,
    pub end: i64,
}

impl Interval {
    pub fn new(start: i64, end: i64) -> Self {
        Self { start, end }
    }
}"#.into(),
            target_mod: "merger".into(),
            buggy_target_source: r#"use crate::interval::Interval;

/// Merge overlapping or touching closed intervals `[start, end]` (ignoring invalid `start > end`).
/// Output must be sorted by `start` with strictly separated disjoint closed intervals
/// (`out[i].end < out[i+1].start`).
pub fn merge_closed(intervals: &[Interval]) -> Vec<Interval> {
    let mut valid: Vec<Interval> = intervals.iter().copied().filter(|iv| iv.start <= iv.end).collect();
    valid.sort_by_key(|iv| iv.start);
    let mut out: Vec<Interval> = Vec::new();
    for iv in valid {
        if let Some(last) = out.last_mut() {
            // BUG 1: uses strict `<` instead of `<=` so touching intervals `[1,3]` and `[3,5]` fail to merge!
            // BUG 2: unconditionally overwrites `last.end = iv.end` so contained intervals `[1,10]` + `[2,5]` shrink to `[1,5]`!
            if iv.start < last.end {
                last.end = iv.end;
                continue;
            }
        }
        out.push(iv);
    }
    out
}

/// Compute exact sorted disjoint closed-interval intersection of two arbitrary interval sets.
pub fn intersect_sets(a: &[Interval], b: &[Interval]) -> Vec<Interval> {
    let ma = merge_closed(a);
    let mb = merge_closed(b);
    let mut out = Vec::new();
    let (mut i, mut j) = (0, 0);
    while i < ma.len() && j < mb.len() {
        let lo = ma[i].start.max(mb[j].start);
        let hi = ma[i].end.min(mb[j].end);
        // BUG 3: drops single-point intersections where `lo == hi`!
        if lo < hi {
            out.push(Interval::new(lo, hi));
        }
        if ma[i].end < mb[j].end {
            i += 1;
        } else {
            j += 1;
        }
    }
    out
}"#.into(),
            golden_target_source: r#"use crate::interval::Interval;

/// Merge overlapping or touching closed intervals `[start, end]` (ignoring invalid `start > end`).
/// Output must be sorted by `start` with strictly separated disjoint closed intervals
/// (`out[i].end < out[i+1].start`).
pub fn merge_closed(intervals: &[Interval]) -> Vec<Interval> {
    let mut valid: Vec<Interval> = intervals
        .iter()
        .copied()
        .filter(|iv| iv.start <= iv.end)
        .collect();
    valid.sort_by_key(|iv| (iv.start, iv.end));
    let mut out: Vec<Interval> = Vec::new();
    for iv in valid {
        if let Some(last) = out.last_mut() {
            if iv.start <= last.end {
                if iv.end > last.end {
                    last.end = iv.end;
                }
                continue;
            }
        }
        out.push(iv);
    }
    out
}

/// Compute exact sorted disjoint closed-interval intersection of two arbitrary interval sets.
pub fn intersect_sets(a: &[Interval], b: &[Interval]) -> Vec<Interval> {
    let ma = merge_closed(a);
    let mb = merge_closed(b);
    let mut out = Vec::new();
    let (mut i, mut j) = (0, 0);
    while i < ma.len() && j < mb.len() {
        let lo = ma[i].start.max(mb[j].start);
        let hi = ma[i].end.min(mb[j].end);
        if lo <= hi {
            out.push(Interval::new(lo, hi));
        }
        if ma[i].end < mb[j].end {
            i += 1;
        } else {
            j += 1;
        }
    }
    out
}"#.into(),
            bug_report: "merge_closed fails to merge touching endpoints `[a, b]` + `[b, c]` and truncates outer intervals when a nested interval appears; intersect_sets drops single-point `[p, p]` intersections.".into(),
            hidden_tests_source: r#"use crate::interval::Interval;
use crate::merger::{intersect_sets, merge_closed};

fn covered_points(ivs: &[Interval]) -> Vec<i64> {
    let mut pts = Vec::new();
    for p in -40..=40 {
        if ivs.iter().any(|iv| iv.start <= iv.end && p >= iv.start && p <= iv.end) {
            pts.push(p);
        }
    }
    pts
}

#[test]
fn test_intervals_corners_and_64_random_properties() {
    assert_eq!(
        merge_closed(&[Interval::new(1, 10), Interval::new(2, 5), Interval::new(10, 12)]),
        vec![Interval::new(1, 12)]
    );
    assert_eq!(
        intersect_sets(&[Interval::new(-5, 0)], &[Interval::new(0, 5)]),
        vec![Interval::new(0, 0)]
    );
    assert_eq!(merge_closed(&[Interval::new(5, 2)]), vec![]);

    let mut s = 0x147E_1FA1_0007u64;
    let mut next = || {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    for _ in 0..64 {
        let mut a = Vec::new();
        let mut b = Vec::new();
        for _ in 0..(next() % 10 + 1) {
            let x = (next() % 61) as i64 - 30;
            let y = x + (next() % 14) as i64 - 2;
            a.push(Interval::new(x, y));
        }
        for _ in 0..(next() % 10 + 1) {
            let x = (next() % 61) as i64 - 30;
            let y = x + (next() % 14) as i64 - 2;
            b.push(Interval::new(x, y));
        }
        let ma = merge_closed(&a);
        for w in ma.windows(2) {
            assert!(w[0].end < w[1].start);
        }
        assert_eq!(covered_points(&ma), covered_points(&a));
        let inter = intersect_sets(&a, &b);
        let pa = covered_points(&a);
        let pb = covered_points(&b);
        let exp_pts: Vec<i64> = pa.into_iter().filter(|p| pb.contains(p)).collect();
        assert_eq!(covered_points(&inter), exp_pts);
    }
}"#.into(),
        },

        // 8. LRU Cache eviction + update-existing-key bug
        H1CTask {
            task_id: "h1c_08_lru_cache_eviction".into(),
            category: "caching".into(),
            support_mod: "entry".into(),
            support_source: r#"#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheItem {
    pub key: i64,
    pub value: i64,
}"#.into(),
            target_mod: "cache".into(),
            buggy_target_source: r#"use crate::entry::CacheItem;
use std::collections::HashMap;

pub struct LruCache {
    cap: usize,
    // Ordered oldest (front) -> newest (back)
    order: Vec<i64>,
    map: HashMap<i64, i64>,
}

impl LruCache {
    pub fn new(cap: usize) -> Self {
        Self {
            cap,
            order: Vec::new(),
            map: HashMap::new(),
        }
    }

    pub fn len(&self) -> usize { self.map.len() }

    /// Fetch value for `key`, marking it most-recently-used if present.
    pub fn get(&mut self, key: i64) -> Option<i64> {
        let val = self.map.get(&key).copied()?;
        // BUG 1: fails to promote `key` to most-recently-used!
        Some(val)
    }

    /// Insert or update `(key, value)`. If inserting a new key when at capacity,
    /// evict and return the least-recently-used item.
    /// If `cap == 0`, stores nothing and returns `None`.
    pub fn put(&mut self, key: i64, value: i64) -> Option<CacheItem> {
        if self.cap == 0 {
            return None;
        }
        // BUG 2: checks `len == cap` BEFORE checking if `key` already exists,
        // spuriously evicting an entry on update of an existing key!
        let mut evicted = None;
        if self.map.len() == self.cap {
            let oldest = self.order.remove(0);
            if let Some(v) = self.map.remove(&oldest) {
                evicted = Some(CacheItem { key: oldest, value: v });
            }
        }
        if let Some(pos) = self.order.iter().position(|&k| k == key) {
            self.order.remove(pos);
        }
        self.order.push(key);
        self.map.insert(key, value);
        evicted
    }

    pub fn remove(&mut self, key: i64) -> Option<i64> {
        let v = self.map.remove(&key)?;
        if let Some(pos) = self.order.iter().position(|&k| k == key) {
            self.order.remove(pos);
        }
        Some(v)
    }
}"#.into(),
            golden_target_source: r#"use crate::entry::CacheItem;
use std::collections::HashMap;

pub struct LruCache {
    cap: usize,
    // Ordered oldest (front) -> newest (back)
    order: Vec<i64>,
    map: HashMap<i64, i64>,
}

impl LruCache {
    pub fn new(cap: usize) -> Self {
        Self {
            cap,
            order: Vec::new(),
            map: HashMap::new(),
        }
    }

    pub fn len(&self) -> usize { self.map.len() }

    fn touch(&mut self, key: i64) {
        if let Some(pos) = self.order.iter().position(|&k| k == key) {
            self.order.remove(pos);
        }
        self.order.push(key);
    }

    /// Fetch value for `key`, marking it most-recently-used if present.
    pub fn get(&mut self, key: i64) -> Option<i64> {
        let val = self.map.get(&key).copied()?;
        self.touch(key);
        Some(val)
    }

    /// Insert or update `(key, value)`. If inserting a new key when at capacity,
    /// evict and return the least-recently-used item.
    /// If `cap == 0`, stores nothing and returns `None`.
    pub fn put(&mut self, key: i64, value: i64) -> Option<CacheItem> {
        if self.cap == 0 {
            return None;
        }
        if self.map.contains_key(&key) {
            self.map.insert(key, value);
            self.touch(key);
            return None;
        }
        let mut evicted = None;
        if self.map.len() == self.cap {
            let oldest = self.order.remove(0);
            if let Some(v) = self.map.remove(&oldest) {
                evicted = Some(CacheItem { key: oldest, value: v });
            }
        }
        self.order.push(key);
        self.map.insert(key, value);
        evicted
    }

    pub fn remove(&mut self, key: i64) -> Option<i64> {
        let v = self.map.remove(&key)?;
        if let Some(pos) = self.order.iter().position(|&k| k == key) {
            self.order.remove(pos);
        }
        Some(v)
    }
}"#.into(),
            bug_report: "LruCache evicts recently accessed keys because get() does not refresh recency, and put() on an already-present key at full capacity spuriously evicts another entry.".into(),
            hidden_tests_source: r#"use crate::cache::LruCache;
use crate::entry::CacheItem;

#[test]
fn test_lru_corners_and_64_random_properties() {
    let mut c0 = LruCache::new(0);
    assert_eq!(c0.put(1, 10), None);
    assert_eq!(c0.get(1), None);

    let mut c = LruCache::new(2);
    assert_eq!(c.put(1, 10), None);
    assert_eq!(c.put(2, 20), None);
    assert_eq!(c.get(1), Some(10));
    assert_eq!(c.put(1, 11), None);
    assert_eq!(c.len(), 2);
    assert_eq!(c.put(3, 30), Some(CacheItem { key: 2, value: 20 }));
    assert_eq!(c.get(2), None);
    assert_eq!(c.get(1), Some(11));

    let mut s = 0x180C_AC4E_0008u64;
    let mut next = || {
        s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    for _ in 0..64 {
        let cap = (next() % 5 + 1) as usize;
        let mut lru = LruCache::new(cap);
        let mut model: Vec<(i64, i64)> = Vec::new(); // oldest..newest
        for _ in 0..45 {
            let k = (next() % 8) as i64;
            match next() % 3 {
                0 => {
                    let v = (next() % 1000) as i64;
                    let exp = if let Some(p) = model.iter().position(|&(mk, _)| mk == k) {
                        model.remove(p);
                        model.push((k, v));
                        None
                    } else {
                        let ev = if model.len() == cap {
                            let (ek, ev) = model.remove(0);
                            Some(CacheItem { key: ek, value: ev })
                        } else {
                            None
                        };
                        model.push((k, v));
                        ev
                    };
                    assert_eq!(lru.put(k, v), exp);
                }
                1 => {
                    let exp = if let Some(p) = model.iter().position(|&(mk, _)| mk == k) {
                        let pair = model.remove(p);
                        model.push(pair);
                        Some(pair.1)
                    } else {
                        None
                    };
                    assert_eq!(lru.get(k), exp);
                }
                _ => {
                    let exp = if let Some(p) = model.iter().position(|&(mk, _)| mk == k) {
                        Some(model.remove(p).1)
                    } else {
                        None
                    };
                    assert_eq!(lru.remove(k), exp);
                }
            }
            assert_eq!(lru.len(), model.len());
        }
    }
}"#.into(),
        },
    ]
}

fn build_h1c_tasks_part2() -> Vec<H1CTask> {
    vec![
        // 9. KMP string-search fallback & overlapping matches bug
        H1CTask {
            task_id: "h1c_09_kmp_string_search".into(),
            category: "string_algorithms".into(),
            support_mod: "pattern".into(),
            support_source: r#"#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MatchSummary {
    pub lps: Vec<usize>,
    pub positions: Vec<usize>,
}"#.into(),
            target_mod: "matcher".into(),
            buggy_target_source: r#"use crate::pattern::MatchSummary;

/// Compute the KMP prefix function (`lps`) of `pat` and ALL starting byte indices
/// (including overlapping occurrences) where `pat` appears in `text`.
/// If `pat` is empty, return empty `lps` and empty `positions`.
pub fn kmp_find_all(text: &[u8], pat: &[u8]) -> MatchSummary {
    if pat.is_empty() {
        return MatchSummary { lps: Vec::new(), positions: Vec::new() };
    }
    let m = pat.len();
    let mut lps = vec![0usize; m];
    let mut len = 0usize;
    let mut i = 1usize;
    while i < m {
        if pat[i] == pat[len] {
            len += 1;
            lps[i] = len;
            i += 1;
        } else if len != 0 {
            // BUG 1: resets len = 0 instead of falling back to lps[len - 1]!
            len = 0;
        } else {
            lps[i] = 0;
            i += 1;
        }
    }

    let mut positions = Vec::new();
    let mut j = 0usize;
    for (idx, &ch) in text.iter().enumerate() {
        while j > 0 && ch != pat[j] {
            j = lps[j - 1];
        }
        if ch == pat[j] {
            j += 1;
            if j == m {
                positions.push(idx + 1 - m);
                // BUG 2: resets j = 0 instead of j = lps[j - 1], missing overlapping matches!
                j = 0;
            }
        }
    }
    MatchSummary { lps, positions }
}"#.into(),
            golden_target_source: r#"use crate::pattern::MatchSummary;

/// Compute the KMP prefix function (`lps`) of `pat` and ALL starting byte indices
/// (including overlapping occurrences) where `pat` appears in `text`.
/// If `pat` is empty, return empty `lps` and empty `positions`.
pub fn kmp_find_all(text: &[u8], pat: &[u8]) -> MatchSummary {
    if pat.is_empty() {
        return MatchSummary { lps: Vec::new(), positions: Vec::new() };
    }
    let m = pat.len();
    let mut lps = vec![0usize; m];
    let mut len = 0usize;
    let mut i = 1usize;
    while i < m {
        if pat[i] == pat[len] {
            len += 1;
            lps[i] = len;
            i += 1;
        } else if len != 0 {
            len = lps[len - 1];
        } else {
            lps[i] = 0;
            i += 1;
        }
    }

    let mut positions = Vec::new();
    let mut j = 0usize;
    for (idx, &ch) in text.iter().enumerate() {
        while j > 0 && ch != pat[j] {
            j = lps[j - 1];
        }
        if ch == pat[j] {
            j += 1;
            if j == m {
                positions.push(idx + 1 - m);
                j = lps[j - 1];
            }
        }
    }
    MatchSummary { lps, positions }
}"#.into(),
            bug_report: "kmp_find_all computes incorrect LPS tables on patterns with nested borders like `aabaaac` and misses overlapping matches like `abab` in `ababab`.".into(),
            hidden_tests_source: r#"use crate::matcher::kmp_find_all;

fn naive_lps(pat: &[u8]) -> Vec<usize> {
    let mut out = vec![0usize; pat.len()];
    for i in 0..pat.len() {
        let mut best = 0;
        for k in 1..=i {
            if pat[..k] == pat[i + 1 - k..=i] { best = k; }
        }
        out[i] = best;
    }
    out
}

fn naive_find(text: &[u8], pat: &[u8]) -> Vec<usize> {
    if pat.is_empty() || pat.len() > text.len() { return Vec::new(); }
    (0..=text.len() - pat.len()).filter(|&i| &text[i..i + pat.len()] == pat).collect()
}

#[test]
fn test_kmp_corners_and_64_random_properties() {
    let s1 = kmp_find_all(b"abababab", b"abab");
    assert_eq!(s1.positions, vec![0, 2, 4]);
    let s2 = kmp_find_all(b"aabaaabaaac", b"aabaaac");
    assert_eq!(s2.lps, vec![0, 1, 0, 1, 2, 2, 0]);
    assert_eq!(s2.positions, vec![4]);
    assert_eq!(kmp_find_all(b"abc", b"").positions, vec![]);

    let mut st = 0x4A99_5EA1_0009u64;
    let mut next = || {
        st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = st;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    for _ in 0..64 {
        let tlen = (next() % 40 + 1) as usize;
        let plen = (next() % 9 + 1) as usize;
        let text: Vec<u8> = (0..tlen).map(|_| b'a' + (next() % 3) as u8).collect();
        let pat: Vec<u8> = (0..plen).map(|_| b'a' + (next() % 3) as u8).collect();
        let got = kmp_find_all(&text, &pat);
        assert_eq!(got.lps, naive_lps(&pat));
        assert_eq!(got.positions, naive_find(&text, &pat));
    }
}"#.into(),
        },

        // 10. Trie prefix-delete + count_prefix bug
        H1CTask {
            task_id: "h1c_10_trie_prefix_delete".into(),
            category: "trees".into(),
            support_mod: "node".into(),
            support_source: r#"use std::collections::BTreeMap;

#[derive(Debug, Default, Clone)]
pub struct TrieNode {
    pub children: BTreeMap<char, TrieNode>,
    pub word_count: usize,
    pub prefix_count: usize,
}"#.into(),
            target_mod: "trie".into(),
            buggy_target_source: r#"use crate::node::TrieNode;

#[derive(Debug, Default)]
pub struct PrefixTrie {
    root: TrieNode,
}

impl PrefixTrie {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, word: &str) {
        let mut cur = &mut self.root;
        cur.prefix_count += 1;
        for ch in word.chars() {
            cur = cur.children.entry(ch).or_default();
            cur.prefix_count += 1;
        }
        cur.word_count += 1;
    }

    pub fn contains(&self, word: &str) -> bool {
        let mut cur = &self.root;
        for ch in word.chars() {
            let Some(next) = cur.children.get(&ch) else {
                return false;
            };
            cur = next;
        }
        cur.word_count > 0
    }

    pub fn count_prefix(&self, prefix: &str) -> usize {
        let mut cur = &self.root;
        for ch in prefix.chars() {
            let Some(next) = cur.children.get(&ch) else {
                return 0;
            };
            cur = next;
        }
        cur.prefix_count
    }

    /// Delete ONE occurrence of `word`. Returns `true` iff an occurrence existed and was removed.
    /// Must preserve longer words sharing `word` as a prefix and never corrupt counts when `word` is absent.
    pub fn delete(&mut self, word: &str) -> bool {
        // BUG 1: decrements prefix_count BEFORE verifying `word` actually exists!
        // BUG 2: clears children of the terminal node, destroying longer words sharing this prefix!
        let mut cur = &mut self.root;
        cur.prefix_count = cur.prefix_count.saturating_sub(1);
        for ch in word.chars() {
            let Some(next) = cur.children.get_mut(&ch) else {
                return false;
            };
            next.prefix_count = next.prefix_count.saturating_sub(1);
            cur = next;
        }
        if cur.word_count == 0 {
            return false;
        }
        cur.word_count -= 1;
        cur.children.clear();
        true
    }
}"#.into(),
            golden_target_source: r#"use crate::node::TrieNode;

#[derive(Debug, Default)]
pub struct PrefixTrie {
    root: TrieNode,
}

impl PrefixTrie {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, word: &str) {
        let mut cur = &mut self.root;
        cur.prefix_count += 1;
        for ch in word.chars() {
            cur = cur.children.entry(ch).or_default();
            cur.prefix_count += 1;
        }
        cur.word_count += 1;
    }

    pub fn contains(&self, word: &str) -> bool {
        let mut cur = &self.root;
        for ch in word.chars() {
            let Some(next) = cur.children.get(&ch) else {
                return false;
            };
            cur = next;
        }
        cur.word_count > 0
    }

    pub fn count_prefix(&self, prefix: &str) -> usize {
        let mut cur = &self.root;
        for ch in prefix.chars() {
            let Some(next) = cur.children.get(&ch) else {
                return 0;
            };
            cur = next;
        }
        cur.prefix_count
    }

    /// Delete ONE occurrence of `word`. Returns `true` iff an occurrence existed and was removed.
    /// Must preserve longer words sharing `word` as a prefix and never corrupt counts when `word` is absent.
    pub fn delete(&mut self, word: &str) -> bool {
        if !self.contains(word) {
            return false;
        }
        let chars: Vec<char> = word.chars().collect();
        fn rec(node: &mut TrieNode, chars: &[char], idx: usize) {
            node.prefix_count -= 1;
            if idx == chars.len() {
                node.word_count -= 1;
                return;
            }
            let ch = chars[idx];
            let remove_child = {
                let child = node.children.get_mut(&ch).unwrap();
                rec(child, chars, idx + 1);
                child.prefix_count == 0
            };
            if remove_child {
                node.children.remove(&ch);
            }
        }
        rec(&mut self.root, &chars, 0);
        true
    }
}"#.into(),
            bug_report: "PrefixTrie::delete corrupts prefix_count when called on absent words or prefixes, and deleting a shorter prefix word wipes out longer stored words.".into(),
            hidden_tests_source: r#"use crate::trie::PrefixTrie;
use std::collections::BTreeMap;

#[test]
fn test_trie_corners_and_64_random_properties() {
    let mut t = PrefixTrie::new();
    t.insert("app");
    t.insert("apple");
    t.insert("app");
    assert!(!t.delete("ap"));
    assert!(!t.delete("banana"));
    assert_eq!(t.count_prefix("ap"), 3);
    assert!(t.delete("app"));
    assert!(t.contains("app"));
    assert!(t.contains("apple"));
    assert_eq!(t.count_prefix("ap"), 2);
    assert!(t.delete("app"));
    assert!(!t.contains("app"));
    assert!(t.contains("apple"));
    assert_eq!(t.count_prefix("app"), 1);

    let words = ["", "a", "ab", "abc", "abd", "b", "ba", "bb", "a1", "ab1"];
    let mut st = 0x711E_DE1E_0010u64;
    let mut next = || {
        st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = st;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    for _ in 0..64 {
        let mut trie = PrefixTrie::new();
        let mut bag: BTreeMap<&str, usize> = BTreeMap::new();
        for _ in 0..35 {
            let w = words[(next() as usize) % words.len()];
            match next() % 3 {
                0 => {
                    trie.insert(w);
                    *bag.entry(w).or_insert(0) += 1;
                }
                1 => {
                    let exp = if let Some(cnt) = bag.get_mut(w) {
                        if *cnt > 0 { *cnt -= 1; true } else { false }
                    } else {
                        false
                    };
                    assert_eq!(trie.delete(w), exp);
                }
                _ => {
                    let exp_has = bag.get(w).copied().unwrap_or(0) > 0;
                    assert_eq!(trie.contains(w), exp_has);
                    let exp_pref: usize = bag.iter().filter(|(k, _)| k.starts_with(w)).map(|(_, &v)| v).sum();
                    assert_eq!(trie.count_prefix(w), exp_pref);
                }
            }
        }
    }
}"#.into(),
        },

        // 11. Binary-indexed Fenwick tree off-by-one & lower_bound bug
        H1CTask {
            task_id: "h1c_11_fenwick_bit_off_by_one".into(),
            category: "range_queries".into(),
            support_mod: "ops".into(),
            support_source: r#"#[inline]
pub fn lowbit(i: usize) -> usize {
    i & i.wrapping_neg()
}"#.into(),
            target_mod: "fenwick".into(),
            buggy_target_source: r#"use crate::ops::lowbit;

/// 0-indexed Fenwick Tree (Binary Indexed Tree) over `n` elements `a[0..n]`.
pub struct FenwickTree {
    n: usize,
    tree: Vec<i64>,
}

impl FenwickTree {
    pub fn new(n: usize) -> Self {
        Self { n, tree: vec![0; n + 1] }
    }

    /// Add `delta` to `a[idx]` (`0 <= idx < n`).
    pub fn add(&mut self, idx: usize, delta: i64) {
        if idx >= self.n {
            return;
        }
        // BUG 1: starts at 0-based `idx` instead of `idx + 1`, infinite-looping on idx == 0!
        let mut i = idx;
        while i <= self.n && i > 0 {
            self.tree[i] += delta;
            i += lowbit(i);
        }
    }

    /// Inclusive prefix sum `a[0] + ... + a[idx]` (`0 <= idx < n`).
    pub fn prefix_sum(&self, idx: usize) -> i64 {
        if self.n == 0 {
            return 0;
        }
        let mut i = (idx.min(self.n - 1)) + 1;
        let mut sum = 0i64;
        while i > 0 {
            sum += self.tree[i];
            i -= lowbit(i);
        }
        sum
    }

    /// Inclusive range sum `a[l] + ... + a[r]`. Returns `0` if `l > r` or `l >= n`.
    pub fn range_sum(&self, l: usize, r: usize) -> i64 {
        if l > r || l >= self.n {
            return 0;
        }
        let rr = r.min(self.n - 1);
        // BUG 2: subtracts prefix_sum(l) instead of prefix_sum(l - 1) when l > 0!
        if l == 0 {
            self.prefix_sum(rr)
        } else {
            self.prefix_sum(rr) - self.prefix_sum(l)
        }
    }

    /// Assuming all `a[i] >= 0`, return the smallest 0-based index `idx` such that
    /// `prefix_sum(idx) >= target`, or `None` if total sum < target (or `target <= 0` on empty).
    pub fn lower_bound(&self, target: i64) -> Option<usize> {
        if self.n == 0 {
            return None;
        }
        if target <= 0 {
            return Some(0);
        }
        let mut pos = 0usize;
        let mut acc = 0i64;
        let mut step = self.n.next_power_of_two();
        while step > 0 {
            let next = pos + step;
            // BUG 3: uses `<=` instead of `<`, skipping past exact target hits!
            if next <= self.n && acc + self.tree[next] <= target {
                acc += self.tree[next];
                pos = next;
            }
            step >>= 1;
        }
        if pos >= self.n { None } else { Some(pos) }
    }
}"#.into(),
            golden_target_source: r#"use crate::ops::lowbit;

/// 0-indexed Fenwick Tree (Binary Indexed Tree) over `n` elements `a[0..n]`.
pub struct FenwickTree {
    n: usize,
    tree: Vec<i64>,
}

impl FenwickTree {
    pub fn new(n: usize) -> Self {
        Self { n, tree: vec![0; n + 1] }
    }

    /// Add `delta` to `a[idx]` (`0 <= idx < n`).
    pub fn add(&mut self, idx: usize, delta: i64) {
        if idx >= self.n {
            return;
        }
        let mut i = idx + 1;
        while i <= self.n {
            self.tree[i] += delta;
            i += lowbit(i);
        }
    }

    /// Inclusive prefix sum `a[0] + ... + a[idx]` (`0 <= idx < n`).
    pub fn prefix_sum(&self, idx: usize) -> i64 {
        if self.n == 0 {
            return 0;
        }
        let mut i = (idx.min(self.n - 1)) + 1;
        let mut sum = 0i64;
        while i > 0 {
            sum += self.tree[i];
            i -= lowbit(i);
        }
        sum
    }

    /// Inclusive range sum `a[l] + ... + a[r]`. Returns `0` if `l > r` or `l >= n`.
    pub fn range_sum(&self, l: usize, r: usize) -> i64 {
        if l > r || l >= self.n {
            return 0;
        }
        let rr = r.min(self.n - 1);
        if l == 0 {
            self.prefix_sum(rr)
        } else {
            self.prefix_sum(rr) - self.prefix_sum(l - 1)
        }
    }

    /// Assuming all `a[i] >= 0`, return the smallest 0-based index `idx` such that
    /// `prefix_sum(idx) >= target`, or `None` if total sum < target (or empty).
    pub fn lower_bound(&self, target: i64) -> Option<usize> {
        if self.n == 0 {
            return None;
        }
        if target <= 0 {
            return Some(0);
        }
        let mut pos = 0usize;
        let mut acc = 0i64;
        let mut step = self.n.next_power_of_two();
        while step > 0 {
            let next = pos + step;
            if next <= self.n && acc + self.tree[next] < target {
                acc += self.tree[next];
                pos = next;
            }
            step >>= 1;
        }
        if pos >= self.n { None } else { Some(pos) }
    }
}"#.into(),
            bug_report: "FenwickTree drops updates at index 0, shifts other indices off by one, excludes a[l] in range_sum(l, r), and overshoots exact hits in lower_bound.".into(),
            hidden_tests_source: r#"use crate::fenwick::FenwickTree;

#[test]
fn test_fenwick_corners_and_64_random_properties() {
    let mut ft = FenwickTree::new(5);
    ft.add(0, 3);
    ft.add(1, 2);
    ft.add(4, 5);
    assert_eq!(ft.prefix_sum(0), 3);
    assert_eq!(ft.range_sum(0, 4), 10);
    assert_eq!(ft.range_sum(1, 4), 7);
    assert_eq!(ft.lower_bound(3), Some(0));
    assert_eq!(ft.lower_bound(5), Some(1));
    assert_eq!(ft.lower_bound(6), Some(4));
    assert_eq!(ft.lower_bound(11), None);

    let mut st = 0xFE40_1C40_0011u64;
    let mut next = || {
        st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = st;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    for _ in 0..64 {
        let n = (next() % 18 + 1) as usize;
        let mut bit = FenwickTree::new(n);
        let mut arr = vec![0i64; n];
        for _ in 0..30 {
            let idx = (next() as usize) % n;
            let val = (next() % 12) as i64;
            bit.add(idx, val);
            arr[idx] += val;
            let l = (next() as usize) % n;
            let r = (next() as usize) % n;
            let exp_rs: i64 = if l <= r { arr[l..=r].iter().sum() } else { 0 };
            assert_eq!(bit.range_sum(l, r), exp_rs);
            let tot: i64 = arr.iter().sum();
            let tgt = (next() as i64 % (tot + 3).max(1)) as i64;
            let mut run = 0i64;
            let mut exp_lb = None;
            for (k, &v) in arr.iter().enumerate() {
                run += v;
                if run >= tgt { exp_lb = Some(k); break; }
            }
            assert_eq!(bit.lower_bound(tgt), exp_lb);
        }
    }
}"#.into(),
        },

        // 12. Segment-tree lazy propagation bug (range add + range sum & range max)
        H1CTask {
            task_id: "h1c_12_segtree_lazy_prop".into(),
            category: "range_queries".into(),
            support_mod: "node".into(),
            support_source: r#"#[derive(Debug, Clone, Copy, Default)]
pub struct SegNode {
    pub sum: i64,
    pub max: i64,
    pub lazy: i64,
}"#.into(),
            target_mod: "segtree".into(),
            buggy_target_source: r#"use crate::node::SegNode;

/// 0-indexed inclusive `[l, r]` lazy-propagating segment tree supporting
/// range-add, range-sum, and range-max.
pub struct LazySegTree {
    n: usize,
    nodes: Vec<SegNode>,
}

impl LazySegTree {
    pub fn from_slice(data: &[i64]) -> Self {
        let n = data.len();
        let mut st = Self {
            n,
            nodes: vec![SegNode::default(); (n * 4).max(4)],
        };
        if n > 0 {
            st.build(1, 0, n - 1, data);
        }
        st
    }

    fn build(&mut self, idx: usize, l: usize, r: usize, data: &[i64]) {
        if l == r {
            self.nodes[idx] = SegNode { sum: data[l], max: data[l], lazy: 0 };
            return;
        }
        let mid = (l + r) / 2;
        self.build(idx * 2, l, mid, data);
        self.build(idx * 2 + 1, mid + 1, r, data);
        self.pull(idx);
    }

    fn pull(&mut self, idx: usize) {
        self.nodes[idx].sum = self.nodes[idx * 2].sum + self.nodes[idx * 2 + 1].sum;
        self.nodes[idx].max = self.nodes[idx * 2].max.max(self.nodes[idx * 2 + 1].max);
    }

    fn apply(&mut self, idx: usize, l: usize, r: usize, val: i64) {
        let len = (r - l + 1) as i64;
        self.nodes[idx].sum += val * len;
        self.nodes[idx].max += val;
        // BUG 1: overwrites lazy instead of accumulating `+= val`!
        self.nodes[idx].lazy = val;
    }

    fn push(&mut self, idx: usize, l: usize, r: usize) {
        let lz = self.nodes[idx].lazy;
        if lz != 0 && l < r {
            let mid = (l + r) / 2;
            self.apply(idx * 2, l, mid, lz);
            self.apply(idx * 2 + 1, mid + 1, r, lz);
            // BUG 2: forgets to clear `self.nodes[idx].lazy = 0`!
        }
    }

    pub fn range_add(&mut self, ql: usize, qr: usize, val: i64) {
        if self.n == 0 || ql > qr || ql >= self.n { return; }
        let qr = qr.min(self.n - 1);
        self.update_rec(1, 0, self.n - 1, ql, qr, val);
    }

    fn update_rec(&mut self, idx: usize, l: usize, r: usize, ql: usize, qr: usize, val: i64) {
        if ql <= l && r <= qr {
            self.apply(idx, l, r, val);
            return;
        }
        self.push(idx, l, r);
        let mid = (l + r) / 2;
        if ql <= mid { self.update_rec(idx * 2, l, mid, ql, qr, val); }
        if qr > mid { self.update_rec(idx * 2 + 1, mid + 1, r, ql, qr, val); }
        self.pull(idx);
    }

    pub fn range_sum(&mut self, ql: usize, qr: usize) -> i64 {
        if self.n == 0 || ql > qr || ql >= self.n { return 0; }
        let qr = qr.min(self.n - 1);
        self.sum_rec(1, 0, self.n - 1, ql, qr)
    }

    fn sum_rec(&mut self, idx: usize, l: usize, r: usize, ql: usize, qr: usize) -> i64 {
        if ql <= l && r <= qr {
            return self.nodes[idx].sum;
        }
        self.push(idx, l, r);
        let mid = (l + r) / 2;
        let mut res = 0;
        if ql <= mid { res += self.sum_rec(idx * 2, l, mid, ql, qr); }
        if qr > mid { res += self.sum_rec(idx * 2 + 1, mid + 1, r, ql, qr); }
        res
    }

    pub fn range_max(&mut self, ql: usize, qr: usize) -> Option<i64> {
        if self.n == 0 || ql > qr || ql >= self.n { return None; }
        let qr = qr.min(self.n - 1);
        Some(self.max_rec(1, 0, self.n - 1, ql, qr))
    }

    fn max_rec(&mut self, idx: usize, l: usize, r: usize, ql: usize, qr: usize) -> i64 {
        if ql <= l && r <= qr {
            return self.nodes[idx].max;
        }
        self.push(idx, l, r);
        let mid = (l + r) / 2;
        let mut res = i64::MIN;
        if ql <= mid { res = res.max(self.max_rec(idx * 2, l, mid, ql, qr)); }
        if qr > mid { res = res.max(self.max_rec(idx * 2 + 1, mid + 1, r, ql, qr)); }
        res
    }
}"#.into(),
            golden_target_source: r#"use crate::node::SegNode;

/// 0-indexed inclusive `[l, r]` lazy-propagating segment tree supporting
/// range-add, range-sum, and range-max.
pub struct LazySegTree {
    n: usize,
    nodes: Vec<SegNode>,
}

impl LazySegTree {
    pub fn from_slice(data: &[i64]) -> Self {
        let n = data.len();
        let mut st = Self {
            n,
            nodes: vec![SegNode::default(); (n * 4).max(4)],
        };
        if n > 0 {
            st.build(1, 0, n - 1, data);
        }
        st
    }

    fn build(&mut self, idx: usize, l: usize, r: usize, data: &[i64]) {
        if l == r {
            self.nodes[idx] = SegNode { sum: data[l], max: data[l], lazy: 0 };
            return;
        }
        let mid = (l + r) / 2;
        self.build(idx * 2, l, mid, data);
        self.build(idx * 2 + 1, mid + 1, r, data);
        self.pull(idx);
    }

    fn pull(&mut self, idx: usize) {
        self.nodes[idx].sum = self.nodes[idx * 2].sum + self.nodes[idx * 2 + 1].sum;
        self.nodes[idx].max = self.nodes[idx * 2].max.max(self.nodes[idx * 2 + 1].max);
    }

    fn apply(&mut self, idx: usize, l: usize, r: usize, val: i64) {
        let len = (r - l + 1) as i64;
        self.nodes[idx].sum += val * len;
        self.nodes[idx].max += val;
        self.nodes[idx].lazy += val;
    }

    fn push(&mut self, idx: usize, l: usize, r: usize) {
        let lz = self.nodes[idx].lazy;
        if lz != 0 && l < r {
            let mid = (l + r) / 2;
            self.apply(idx * 2, l, mid, lz);
            self.apply(idx * 2 + 1, mid + 1, r, lz);
            self.nodes[idx].lazy = 0;
        }
    }

    pub fn range_add(&mut self, ql: usize, qr: usize, val: i64) {
        if self.n == 0 || ql > qr || ql >= self.n { return; }
        let qr = qr.min(self.n - 1);
        self.update_rec(1, 0, self.n - 1, ql, qr, val);
    }

    fn update_rec(&mut self, idx: usize, l: usize, r: usize, ql: usize, qr: usize, val: i64) {
        if ql <= l && r <= qr {
            self.apply(idx, l, r, val);
            return;
        }
        self.push(idx, l, r);
        let mid = (l + r) / 2;
        if ql <= mid { self.update_rec(idx * 2, l, mid, ql, qr, val); }
        if qr > mid { self.update_rec(idx * 2 + 1, mid + 1, r, ql, qr, val); }
        self.pull(idx);
    }

    pub fn range_sum(&mut self, ql: usize, qr: usize) -> i64 {
        if self.n == 0 || ql > qr || ql >= self.n { return 0; }
        let qr = qr.min(self.n - 1);
        self.sum_rec(1, 0, self.n - 1, ql, qr)
    }

    fn sum_rec(&mut self, idx: usize, l: usize, r: usize, ql: usize, qr: usize) -> i64 {
        if ql <= l && r <= qr {
            return self.nodes[idx].sum;
        }
        self.push(idx, l, r);
        let mid = (l + r) / 2;
        let mut res = 0;
        if ql <= mid { res += self.sum_rec(idx * 2, l, mid, ql, qr); }
        if qr > mid { res += self.sum_rec(idx * 2 + 1, mid + 1, r, ql, qr); }
        res
    }

    pub fn range_max(&mut self, ql: usize, qr: usize) -> Option<i64> {
        if self.n == 0 || ql > qr || ql >= self.n { return None; }
        let qr = qr.min(self.n - 1);
        Some(self.max_rec(1, 0, self.n - 1, ql, qr))
    }

    fn max_rec(&mut self, idx: usize, l: usize, r: usize, ql: usize, qr: usize) -> i64 {
        if ql <= l && r <= qr {
            return self.nodes[idx].max;
        }
        self.push(idx, l, r);
        let mid = (l + r) / 2;
        let mut res = i64::MIN;
        if ql <= mid { res = res.max(self.max_rec(idx * 2, l, mid, ql, qr)); }
        if qr > mid { res = res.max(self.max_rec(idx * 2 + 1, mid + 1, r, ql, qr)); }
        res
    }
}"#.into(),
            bug_report: "LazySegTree double-applies deferred updates on repeated queries and loses stacked lazy tags when multiple range_add operations target overlapping intervals.".into(),
            hidden_tests_source: r#"use crate::segtree::LazySegTree;

#[test]
fn test_segtree_corners_and_64_random_properties() {
    let mut st = LazySegTree::from_slice(&[1, 2, 3, 4, 5]);
    st.range_add(0, 4, 10);
    st.range_add(0, 4, 5);
    assert_eq!(st.range_sum(1, 3), 54);
    assert_eq!(st.range_sum(1, 3), 54);
    assert_eq!(st.range_max(0, 2), Some(18));

    let mut seed = 0x5E67_1A27_0012u64;
    let mut next = || {
        seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    for _ in 0..64 {
        let n = (next() % 16 + 1) as usize;
        let mut arr: Vec<i64> = (0..n).map(|_| (next() % 41) as i64 - 20).collect();
        let mut seg = LazySegTree::from_slice(&arr);
        for _ in 0..30 {
            let a = (next() as usize) % n;
            let b = (next() as usize) % n;
            let (l, r) = (a.min(b), a.max(b));
            match next() % 3 {
                0 => {
                    let v = (next() % 21) as i64 - 10;
                    seg.range_add(l, r, v);
                    for x in &mut arr[l..=r] { *x += v; }
                }
                1 => {
                    let exp: i64 = arr[l..=r].iter().sum();
                    assert_eq!(seg.range_sum(l, r), exp);
                }
                _ => {
                    let exp = arr[l..=r].iter().copied().max();
                    assert_eq!(seg.range_max(l, r), exp);
                }
            }
        }
    }
}"#.into(),
        },

        // 13. Cron expression parser & matcher bug
        H1CTask {
            task_id: "h1c_13_cron_expr_matcher".into(),
            category: "parsing".into(),
            support_mod: "field".into(),
            support_source: r#"#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Timestamp {
    pub minute: u8, // 0..=59
    pub hour: u8,   // 0..=23
    pub dom: u8,    // 1..=31
    pub month: u8,  // 1..=12
    pub dow: u8,    // 0..=6
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CronError {
    FieldCount,
    InvalidSyntax,
    OutOfRange,
    ZeroStep,
}"#.into(),
            target_mod: "cron".into(),
            buggy_target_source: r#"use crate::field::{CronError, Timestamp};

#[derive(Debug, Clone)]
pub struct CronSchedule {
    minutes: Vec<bool>, // len 60
    hours: Vec<bool>,   // len 24
    doms: Vec<bool>,    // len 32 (1..=31)
    months: Vec<bool>,  // len 13 (1..=12)
    dows: Vec<bool>,    // len 7 (0..=6)
}

impl CronSchedule {
    /// Parse a standard 5-field cron expression (`min hour dom month dow`) supporting:
    /// `*`, `*/s`, `v`, `a-b`, `a-b/s`, and comma-separated lists of these atoms.
    /// Rejects wrong field count, zero step, `a > b`, or values outside `[min, max]`.
    pub fn parse(expr: &str) -> Result<Self, CronError> {
        let parts: Vec<&str> = expr.split_whitespace().collect();
        if parts.len() != 5 {
            return Err(CronError::FieldCount);
        }
        Ok(Self {
            minutes: parse_field(parts[0], 0, 59)?,
            hours: parse_field(parts[1], 0, 23)?,
            doms: parse_field(parts[2], 1, 31)?,
            months: parse_field(parts[3], 1, 12)?,
            dows: parse_field(parts[4], 0, 6)?,
        })
    }

    pub fn matches(&self, ts: Timestamp) -> bool {
        (ts.minute as usize) < self.minutes.len()
            && self.minutes[ts.minute as usize]
            && (ts.hour as usize) < self.hours.len()
            && self.hours[ts.hour as usize]
            && (ts.dom as usize) < self.doms.len()
            && self.doms[ts.dom as usize]
            && (ts.month as usize) < self.months.len()
            && self.months[ts.month as usize]
            && (ts.dow as usize) < self.dows.len()
            && self.dows[ts.dow as usize]
    }
}

fn parse_field(field: &str, min: u8, max: u8) -> Result<Vec<bool>, CronError> {
    let mut allowed = vec![false; max as usize + 1];
    for atom in field.split(',') {
        let (range_part, step) = if let Some((l, r)) = atom.split_once('/') {
            let s: u8 = r.parse().map_err(|_| CronError::InvalidSyntax)?;
            if s == 0 {
                return Err(CronError::ZeroStep);
            }
            (l, s)
        } else {
            (atom, 1)
        };
        let (lo, hi) = if range_part == "*" {
            (min, max)
        } else if let Some((a, b)) = range_part.split_once('-') {
            let lo: u8 = a.parse().map_err(|_| CronError::InvalidSyntax)?;
            let hi: u8 = b.parse().map_err(|_| CronError::InvalidSyntax)?;
            // BUG 1: fails to reject lo > hi or out-of-range!
            (lo, hi)
        } else {
            let v: u8 = range_part.parse().map_err(|_| CronError::InvalidSyntax)?;
            if v < min || v > max {
                return Err(CronError::OutOfRange);
            }
            (v, v)
        };
        // BUG 2: uses `v % step == 0` instead of `(v - lo) % step == 0`, breaking `5-25/10` and `1-31/2`!
        // BUG 3: stops at `lo..hi` (exclusive) instead of `lo..=hi` (inclusive)!
        for v in lo..hi {
            if v % step == 0 {
                allowed[v as usize] = true;
            }
        }
    }
    Ok(allowed)
}"#.into(),
            golden_target_source: r#"use crate::field::{CronError, Timestamp};

#[derive(Debug, Clone)]
pub struct CronSchedule {
    minutes: Vec<bool>, // len 60
    hours: Vec<bool>,   // len 24
    doms: Vec<bool>,    // len 32 (1..=31)
    months: Vec<bool>,  // len 13 (1..=12)
    dows: Vec<bool>,    // len 7 (0..=6)
}

impl CronSchedule {
    /// Parse a standard 5-field cron expression (`min hour dom month dow`) supporting:
    /// `*`, `*/s`, `v`, `a-b`, `a-b/s`, and comma-separated lists of these atoms.
    /// Rejects wrong field count, zero step, `a > b`, or values outside `[min, max]`.
    pub fn parse(expr: &str) -> Result<Self, CronError> {
        let parts: Vec<&str> = expr.split_whitespace().collect();
        if parts.len() != 5 {
            return Err(CronError::FieldCount);
        }
        Ok(Self {
            minutes: parse_field(parts[0], 0, 59)?,
            hours: parse_field(parts[1], 0, 23)?,
            doms: parse_field(parts[2], 1, 31)?,
            months: parse_field(parts[3], 1, 12)?,
            dows: parse_field(parts[4], 0, 6)?,
        })
    }

    pub fn matches(&self, ts: Timestamp) -> bool {
        (ts.minute as usize) < self.minutes.len()
            && self.minutes[ts.minute as usize]
            && (ts.hour as usize) < self.hours.len()
            && self.hours[ts.hour as usize]
            && (ts.dom as usize) < self.doms.len()
            && self.doms[ts.dom as usize]
            && (ts.month as usize) < self.months.len()
            && self.months[ts.month as usize]
            && (ts.dow as usize) < self.dows.len()
            && self.dows[ts.dow as usize]
    }
}

fn parse_field(field: &str, min: u8, max: u8) -> Result<Vec<bool>, CronError> {
    if field.is_empty() {
        return Err(CronError::InvalidSyntax);
    }
    let mut allowed = vec![false; max as usize + 1];
    for atom in field.split(',') {
        if atom.is_empty() {
            return Err(CronError::InvalidSyntax);
        }
        let (range_part, step) = if let Some((l, r)) = atom.split_once('/') {
            if r.contains('/') {
                return Err(CronError::InvalidSyntax);
            }
            let s: u8 = r.parse().map_err(|_| CronError::InvalidSyntax)?;
            if s == 0 {
                return Err(CronError::ZeroStep);
            }
            (l, s)
        } else {
            (atom, 1)
        };
        let (lo, hi) = if range_part == "*" {
            (min, max)
        } else if let Some((a, b)) = range_part.split_once('-') {
            let lo: u8 = a.parse().map_err(|_| CronError::InvalidSyntax)?;
            let hi: u8 = b.parse().map_err(|_| CronError::InvalidSyntax)?;
            if lo < min || hi > max || lo > hi {
                return Err(CronError::OutOfRange);
            }
            (lo, hi)
        } else {
            let v: u8 = range_part.parse().map_err(|_| CronError::InvalidSyntax)?;
            if v < min || v > max {
                return Err(CronError::OutOfRange);
            }
            (v, v)
        };
        let mut v = lo as usize;
        let hi_u = hi as usize;
        let step_u = step as usize;
        while v <= hi_u {
            allowed[v] = true;
            v += step_u;
        }
    }
    Ok(allowed)
}"#.into(),
            bug_report: "CronSchedule::parse excludes single values and range upper endpoints, aligns steps to 0 instead of range start (breaking `5-25/10` and `*/2` on 1-based day-of-month), and fails to reject inverted/out-of-range bounds.".into(),
            hidden_tests_source: r#"use crate::cron::CronSchedule;
use crate::field::{CronError, Timestamp};

#[test]
fn test_cron_corners_and_64_random_properties() {
    let s = CronSchedule::parse("5-25/10 0 1-31/2 * 0,6").unwrap();
    assert!(s.matches(Timestamp { minute: 5, hour: 0, dom: 1, month: 1, dow: 0 }));
    assert!(s.matches(Timestamp { minute: 15, hour: 0, dom: 31, month: 12, dow: 6 }));
    assert!(s.matches(Timestamp { minute: 25, hour: 0, dom: 3, month: 6, dow: 0 }));
    assert!(!s.matches(Timestamp { minute: 10, hour: 0, dom: 1, month: 1, dow: 0 }));
    assert!(!s.matches(Timestamp { minute: 5, hour: 0, dom: 2, month: 1, dow: 0 }));

    assert_eq!(CronSchedule::parse("10-5 * * * *").unwrap_err(), CronError::OutOfRange);
    assert_eq!(CronSchedule::parse("0-60 * * * *").unwrap_err(), CronError::OutOfRange);
    assert_eq!(CronSchedule::parse("*/0 * * * *").unwrap_err(), CronError::ZeroStep);
    assert_eq!(CronSchedule::parse("* * * *").unwrap_err(), CronError::FieldCount);

    let mut seed = 0xC104_E491_0013u64;
    let mut next = || {
        seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    for _ in 0..64 {
        let a = (next() % 30) as u8;
        let b = a + (next() % (60 - a as u64)) as u8;
        let step = (next() % 7 + 1) as u8;
        let h = (next() % 24) as u8;
        let dom = (next() % 31 + 1) as u8;
        let expr = format!("{a}-{b}/{step} {h} {dom} * *");
        let sched = CronSchedule::parse(&expr).unwrap();
        for m in 0..60u8 {
            let exp = m >= a && m <= b && (m - a) % step == 0;
            assert_eq!(
                sched.matches(Timestamp { minute: m, hour: h, dom, month: 5, dow: 3 }),
                exp
            );
        }
    }
}"#.into(),
        },

        // 14. LEB128 u64 varint + UTF-8 length-prefixed frame codec overflow bug
        H1CTask {
            task_id: "h1c_14_varint_utf8_codec".into(),
            category: "serialization".into(),
            support_mod: "frame".into(),
            support_source: r#"#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CodecError {
    Truncated,
    VarintOverflow,
    NonCanonicalVarint,
    InvalidUtf8,
}"#.into(),
            target_mod: "codec".into(),
            buggy_target_source: r#"use crate::frame::CodecError;

/// Encode a `u64` in minimal canonical unsigned LEB128 format.
pub fn encode_varint(mut v: u64, out: &mut Vec<u8>) {
    loop {
        let mut byte = (v & 0x7F) as u8;
        v >>= 7;
        if v != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if v == 0 {
            break;
        }
    }
}

/// Decode a minimal canonical unsigned LEB128 `u64`, returning `(value, bytes_consumed)`.
/// Must reject truncated input, 64-bit overflow (including 10th byte > 1), and
/// non-canonical overlong encodings (trailing zero byte when more than 1 byte).
pub fn decode_varint(buf: &[u8]) -> Result<(u64, usize), CodecError> {
    let mut acc = 0u64;
    let mut shift = 0u32;
    for (i, &b) in buf.iter().enumerate() {
        // BUG 1: allows shift >= 64 (panics/wraps) and does not check 10th byte > 1!
        // BUG 2: accepts overlong encodings like [0x80, 0x00]!
        acc |= ((b & 0x7F) as u64).wrapping_shl(shift);
        if (b & 0x80) == 0 {
            return Ok((acc, i + 1));
        }
        shift += 7;
    }
    Err(CodecError::Truncated)
}

/// Encode a UTF-8 string as `[varint(byte_len)][utf8_bytes]`.
pub fn encode_string_frame(s: &str) -> Vec<u8> {
    let mut out = Vec::new();
    encode_varint(s.len() as u64, &mut out);
    out.extend_from_slice(s.as_bytes());
    out
}

/// Decode `[varint(byte_len)][utf8_bytes]`, returning `(String, total_bytes_consumed)`.
pub fn decode_string_frame(buf: &[u8]) -> Result<(String, usize), CodecError> {
    let (len_u64, used) = decode_varint(buf)?;
    let len = len_u64 as usize;
    // BUG 3: `used + len` can overflow usize on crafted varint near u64::MAX!
    if used + len > buf.len() {
        return Err(CodecError::Truncated);
    }
    let s = std::str::from_utf8(&buf[used..used + len])
        .map_err(|_| CodecError::InvalidUtf8)?
        .to_string();
    Ok((s, used + len))
}"#.into(),
            golden_target_source: r#"use crate::frame::CodecError;

/// Encode a `u64` in minimal canonical unsigned LEB128 format.
pub fn encode_varint(mut v: u64, out: &mut Vec<u8>) {
    loop {
        let mut byte = (v & 0x7F) as u8;
        v >>= 7;
        if v != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if v == 0 {
            break;
        }
    }
}

/// Decode a minimal canonical unsigned LEB128 `u64`, returning `(value, bytes_consumed)`.
/// Must reject truncated input, 64-bit overflow (including 10th byte > 1), and
/// non-canonical overlong encodings (trailing zero byte when more than 1 byte).
pub fn decode_varint(buf: &[u8]) -> Result<(u64, usize), CodecError> {
    let mut acc = 0u64;
    for (i, &b) in buf.iter().enumerate() {
        if i == 9 {
            if b > 1 {
                return Err(CodecError::VarintOverflow);
            }
            if b == 0 {
                return Err(CodecError::NonCanonicalVarint);
            }
            acc |= (b as u64) << 63;
            return Ok((acc, 10));
        }
        let low = (b & 0x7F) as u64;
        if (b & 0x80) == 0 {
            if i > 0 && low == 0 {
                return Err(CodecError::NonCanonicalVarint);
            }
            acc |= low << (i * 7);
            return Ok((acc, i + 1));
        }
        acc |= low << (i * 7);
    }
    Err(CodecError::Truncated)
}

/// Encode a UTF-8 string as `[varint(byte_len)][utf8_bytes]`.
pub fn encode_string_frame(s: &str) -> Vec<u8> {
    let mut out = Vec::new();
    encode_varint(s.len() as u64, &mut out);
    out.extend_from_slice(s.as_bytes());
    out
}

/// Decode `[varint(byte_len)][utf8_bytes]`, returning `(String, total_bytes_consumed)`.
pub fn decode_string_frame(buf: &[u8]) -> Result<(String, usize), CodecError> {
    let (len_u64, used) = decode_varint(buf)?;
    let len = usize::try_from(len_u64).map_err(|_| CodecError::Truncated)?;
    let end = used.checked_add(len).ok_or(CodecError::Truncated)?;
    if end > buf.len() {
        return Err(CodecError::Truncated);
    }
    let s = std::str::from_utf8(&buf[used..end])
        .map_err(|_| CodecError::InvalidUtf8)?
        .to_string();
    Ok((s, end))
}"#.into(),
            bug_report: "decode_varint silently wraps/accepts >64-bit varints (e.g. 10th byte = 0x02 or 11 bytes) and overlong encodings like [0x80, 0x00]; decode_string_frame can overflow usize on huge length prefixes.".into(),
            hidden_tests_source: r#"use crate::codec::{decode_string_frame, decode_varint, encode_string_frame, encode_varint};
use crate::frame::CodecError;

#[test]
fn test_varint_codec_corners_and_64_random_properties() {
    assert_eq!(decode_varint(&[0x80, 0x00]), Err(CodecError::NonCanonicalVarint));
    assert_eq!(decode_varint(&[0xFF; 9]), Err(CodecError::Truncated));
    let mut over10 = [0xFFu8; 10];
    over10[9] = 0x02;
    assert_eq!(decode_varint(&over10), Err(CodecError::VarintOverflow));
    let mut exact_max = [0xFFu8; 10];
    exact_max[9] = 0x01;
    assert_eq!(decode_varint(&exact_max), Ok((u64::MAX, 10)));
    assert_eq!(decode_string_frame(&exact_max), Err(CodecError::Truncated));
    assert_eq!(decode_string_frame(&[2, 0xFF, 0xFE]), Err(CodecError::InvalidUtf8));

    let mut seed = 0xFA11_47C0_0014u64;
    let mut next = || {
        seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let edges = [0u64, 1, 127, 128, 16383, 16384, u32::MAX as u64, i64::MAX as u64, u64::MAX];
    for &v in &edges {
        let mut buf = Vec::new();
        encode_varint(v, &mut buf);
        assert_eq!(decode_varint(&buf), Ok((v, buf.len())));
    }
    for _ in 0..64 {
        let v = next();
        let mut buf = Vec::new();
        encode_varint(v, &mut buf);
        buf.push(0xAA);
        assert_eq!(decode_varint(&buf), Ok((v, buf.len() - 1)));

        let slen = (next() % 20) as usize;
        let s: String = (0..slen).map(|_| char::from(b'a' + (next() % 26) as u8)).collect();
        let frame = encode_string_frame(&s);
        assert_eq!(decode_string_frame(&frame), Ok((s, frame.len())));
    }
}"#.into(),
        },

        // 15. Priority-aware DAG task scheduler with resource capacity & deadlock detection
        H1CTask {
            task_id: "h1c_15_task_scheduler_deadlock".into(),
            category: "scheduling".into(),
            support_mod: "model".into(),
            support_source: r#"#[derive(Debug, Clone)]
pub struct TaskSpec {
    pub id: usize,
    pub priority: u32,    // higher value = higher priority
    pub cost: u32,        // resource units required (must be <= capacity)
    pub deps: Vec<usize>, // prerequisite task IDs
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ScheduleError {
    InvalidDependency,
    ExceedsCapacity,
    Deadlock,
}"#.into(),
            target_mod: "scheduler".into(),
            buggy_target_source: r#"use crate::model::{ScheduleError, TaskSpec};

/// Schedule tasks into sequential batches where each batch's total `cost <= capacity`.
/// Rules:
/// - A task is ready once ALL its `deps` completed in STRICTLY EARLIER batches.
/// - In each batch, repeatedly pick the ready task with highest `(priority, Reverse(id))`
///   that fits in the remaining batch capacity (`remaining_cap >= task.cost`).
/// - If any task has `cost > capacity`, return `Err(ScheduleError::ExceedsCapacity)`.
/// - If any dep ID is out of range (`>= tasks.len()`), return `Err(ScheduleError::InvalidDependency)`.
/// - If unscheduled tasks remain when no task is ready (dependency cycle), return `Err(ScheduleError::Deadlock)`.
pub fn schedule_batches(tasks: &[TaskSpec], capacity: u32) -> Result<Vec<Vec<usize>>, ScheduleError> {
    let n = tasks.len();
    for t in tasks {
        if t.cost > capacity {
            return Err(ScheduleError::ExceedsCapacity);
        }
        for &d in &t.deps {
            if d >= n {
                return Err(ScheduleError::InvalidDependency);
            }
        }
    }
    let mut done = vec![false; n];
    let mut done_count = 0usize;
    let mut batches = Vec::new();
    while done_count < n {
        let mut ready: Vec<usize> = (0..n)
            .filter(|&i| !done[i] && tasks[i].deps.iter().all(|&d| done[d]))
            .collect();
        // BUG 1: breaks out with partial schedule instead of returning Err(Deadlock)!
        if ready.is_empty() {
            break;
        }
        // BUG 2: sorts ascending by priority instead of descending priority (with smaller id tie-break)!
        ready.sort_by_key(|&i| (tasks[i].priority, tasks[i].id));
        let mut rem = capacity;
        let mut batch = Vec::new();
        for i in ready {
            if tasks[i].cost <= rem {
                rem -= tasks[i].cost;
                batch.push(tasks[i].id);
                // BUG 3: marks done immediately inside batch loop (fine only because ready was precomputed,
                // wait: also does not handle tasks whose vec index != id, and stops on first non-fitting item!)
                done[i] = true;
                done_count += 1;
            } else {
                break;
            }
        }
        batches.push(batch);
    }
    Ok(batches)
}"#.into(),
            golden_target_source: r#"use crate::model::{ScheduleError, TaskSpec};
use std::cmp::Reverse;

/// Schedule tasks into sequential batches where each batch's total `cost <= capacity`.
/// Rules:
/// - A task is ready once ALL its `deps` completed in STRICTLY EARLIER batches.
/// - In each batch, repeatedly pick the ready task with highest `(priority, Reverse(id))`
///   that fits in the remaining batch capacity (`remaining_cap >= task.cost`).
/// - If any task has `cost > capacity`, return `Err(ScheduleError::ExceedsCapacity)`.
/// - If any dep ID is out of range (`>= tasks.len()`), return `Err(ScheduleError::InvalidDependency)`.
/// - If unscheduled tasks remain when no task is ready (dependency cycle), return `Err(ScheduleError::Deadlock)`.
pub fn schedule_batches(tasks: &[TaskSpec], capacity: u32) -> Result<Vec<Vec<usize>>, ScheduleError> {
    let n = tasks.len();
    for t in tasks {
        if t.cost > capacity {
            return Err(ScheduleError::ExceedsCapacity);
        }
        for &d in &t.deps {
            if d >= n {
                return Err(ScheduleError::InvalidDependency);
            }
        }
    }
    let mut done = vec![false; n];
    let mut done_count = 0usize;
    let mut batches = Vec::new();
    while done_count < n {
        let mut ready: Vec<usize> = (0..n)
            .filter(|&i| !done[i] && tasks[i].deps.iter().all(|&d| done[d]))
            .collect();
        if ready.is_empty() {
            return Err(ScheduleError::Deadlock);
        }
        ready.sort_by_key(|&i| (Reverse(tasks[i].priority), tasks[i].id));
        let mut rem = capacity;
        let mut batch = Vec::new();
        for i in ready {
            if tasks[i].cost <= rem {
                rem -= tasks[i].cost;
                batch.push(tasks[i].id);
                done[i] = true;
                done_count += 1;
            }
        }
        batches.push(batch);
    }
    Ok(batches)
}"#.into(),
            bug_report: "schedule_batches silently returns incomplete schedules on dependency cycles instead of Err(Deadlock), schedules lowest-priority tasks first, and stops packing a batch when one large ready task doesn't fit even though smaller ready tasks still fit.".into(),
            hidden_tests_source: r#"use crate::model::{ScheduleError, TaskSpec};
use crate::scheduler::schedule_batches;

#[test]
fn test_scheduler_corners_and_64_random_properties() {
    let tasks = vec![
        TaskSpec { id: 0, priority: 10, cost: 4, deps: vec![] },
        TaskSpec { id: 1, priority: 8, cost: 5, deps: vec![] },
        TaskSpec { id: 2, priority: 5, cost: 2, deps: vec![] },
        TaskSpec { id: 3, priority: 20, cost: 3, deps: vec![0, 2] },
    ];
    assert_eq!(schedule_batches(&tasks, 6), Ok(vec![vec![0, 2], vec![3], vec![1]]));

    let cyc = vec![
        TaskSpec { id: 0, priority: 1, cost: 1, deps: vec![1] },
        TaskSpec { id: 1, priority: 1, cost: 1, deps: vec![0] },
    ];
    assert_eq!(schedule_batches(&cyc, 5), Err(ScheduleError::Deadlock));
    assert_eq!(
        schedule_batches(&[TaskSpec { id: 0, priority: 1, cost: 9, deps: vec![] }], 5),
        Err(ScheduleError::ExceedsCapacity)
    );

    let mut seed = 0x5C4E_D01E_0015u64;
    let mut next = || {
        seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    for idx in 0..64 {
        let n = (next() % 10 + 2) as usize;
        let cap = (next() % 8 + 4) as u32;
        let make_cycle = idx % 5 == 0;
        let mut specs = Vec::new();
        for i in 0..n {
            let mut deps = Vec::new();
            for j in 0..i {
                if next() % 4 == 0 { deps.push(j); }
            }
            specs.push(TaskSpec {
                id: i,
                priority: (next() % 15) as u32,
                cost: (next() % cap as u64 + 1) as u32,
                deps,
            });
        }
        if make_cycle {
            specs[0].deps.push(n - 1);
            specs[n - 1].deps.push(0);
            assert_eq!(schedule_batches(&specs, cap), Err(ScheduleError::Deadlock));
            continue;
        }
        let batches = schedule_batches(&specs, cap).unwrap();
        let mut completed_batch = vec![usize::MAX; n];
        for (b_idx, b) in batches.iter().enumerate() {
            assert!(!b.is_empty());
            let mut cost_sum = 0u32;
            for &tid in b {
                assert_eq!(completed_batch[tid], usize::MAX);
                for &d in &specs[tid].deps {
                    assert!(completed_batch[d] < b_idx);
                }
                cost_sum += specs[tid].cost;
            }
            assert!(cost_sum <= cap);
            for &tid in b { completed_batch[tid] = b_idx; }
        }
        assert!(completed_batch.iter().all(|&b| b != usize::MAX));
    }
}"#.into(),
        },

        // 16. Consistent-hash ring wraparound, virtual-node removal & tie-breaking bug
        H1CTask {
            task_id: "h1c_16_consistent_hash_ring".into(),
            category: "distributed_systems".into(),
            support_mod: "hash".into(),
            support_source: r#"pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3u64);
    }
    h
}

pub fn vnode_token(node_id: &str, replica: u32) -> u64 {
    let mut buf = Vec::with_capacity(node_id.len() + 8);
    buf.extend_from_slice(node_id.as_bytes());
    buf.push(b'#');
    buf.extend_from_slice(&replica.to_le_bytes());
    fnv1a_64(&buf)
}"#.into(),
            target_mod: "ring".into(),
            buggy_target_source: r#"use crate::hash::{fnv1a_64, vnode_token};

pub struct HashRing {
    replicas: u32,
    // Sorted list of (token, node_id)
    ring: Vec<(u64, String)>,
}

impl HashRing {
    pub fn new(replicas: u32) -> Self {
        Self { replicas: replicas.max(1), ring: Vec::new() }
    }

    pub fn add_node(&mut self, node_id: &str) {
        self.remove_node(node_id);
        for r in 0..self.replicas {
            let tok = vnode_token(node_id, r);
            self.ring.push((tok, node_id.to_string()));
        }
        self.ring.sort();
    }

    pub fn remove_node(&mut self, node_id: &str) {
        // BUG 1: removes only the FIRST virtual node instead of all replicas!
        if let Some(pos) = self.ring.iter().position(|(_, id)| id == node_id) {
            self.ring.remove(pos);
        }
    }

    /// Return the owner node for `key` (first ring entry with `token >= fnv1a_64(key)`,
    /// wrapping clockwise to `ring[0]` if `key_hash` is greater than all ring tokens).
    pub fn get_node(&self, key: &[u8]) -> Option<&str> {
        if self.ring.is_empty() {
            return None;
        }
        let h = fnv1a_64(key);
        let idx = self.ring.partition_point(|(tok, _)| *tok < h);
        // BUG 2: returns None instead of wrapping around to ring[0] when idx == ring.len()!
        self.ring.get(idx).map(|(_, id)| id.as_str())
    }

    /// Return up to `k` DISTINCT physical node IDs walking clockwise from `key`'s position.
    pub fn get_n_distinct(&self, key: &[u8], k: usize) -> Vec<String> {
        if self.ring.is_empty() || k == 0 {
            return Vec::new();
        }
        let h = fnv1a_64(key);
        let start = self.ring.partition_point(|(tok, _)| *tok < h) % self.ring.len();
        let mut out = Vec::new();
        for offset in 0..self.ring.len() {
            let (_, id) = &self.ring[(start + offset) % self.ring.len()];
            // BUG 3: forgets deduplication of physical nodes across virtual replicas!
            out.push(id.clone());
            if out.len() == k {
                break;
            }
        }
        out
    }
}"#.into(),
            golden_target_source: r#"use crate::hash::{fnv1a_64, vnode_token};

pub struct HashRing {
    replicas: u32,
    // Sorted list of (token, node_id)
    ring: Vec<(u64, String)>,
}

impl HashRing {
    pub fn new(replicas: u32) -> Self {
        Self { replicas: replicas.max(1), ring: Vec::new() }
    }

    pub fn add_node(&mut self, node_id: &str) {
        self.remove_node(node_id);
        for r in 0..self.replicas {
            let tok = vnode_token(node_id, r);
            self.ring.push((tok, node_id.to_string()));
        }
        self.ring.sort();
    }

    pub fn remove_node(&mut self, node_id: &str) {
        self.ring.retain(|(_, id)| id != node_id);
    }

    /// Return the owner node for `key` (first ring entry with `token >= fnv1a_64(key)`,
    /// wrapping clockwise to `ring[0]` if `key_hash` is greater than all ring tokens).
    pub fn get_node(&self, key: &[u8]) -> Option<&str> {
        if self.ring.is_empty() {
            return None;
        }
        let h = fnv1a_64(key);
        let idx = self.ring.partition_point(|(tok, _)| *tok < h) % self.ring.len();
        Some(self.ring[idx].1.as_str())
    }

    /// Return up to `k` DISTINCT physical node IDs walking clockwise from `key`'s position.
    pub fn get_n_distinct(&self, key: &[u8], k: usize) -> Vec<String> {
        if self.ring.is_empty() || k == 0 {
            return Vec::new();
        }
        let h = fnv1a_64(key);
        let start = self.ring.partition_point(|(tok, _)| *tok < h) % self.ring.len();
        let mut out: Vec<String> = Vec::new();
        for offset in 0..self.ring.len() {
            let (_, id) = &self.ring[(start + offset) % self.ring.len()];
            if !out.iter().any(|existing| existing == id) {
                out.push(id.clone());
                if out.len() == k {
                    break;
                }
            }
        }
        out
    }
}"#.into(),
            bug_report: "HashRing::get_node returns None for keys hashing past the maximum ring token instead of wrapping to index 0, remove_node leaves stale virtual nodes behind, and get_n_distinct returns duplicate physical nodes.".into(),
            hidden_tests_source: r#"use crate::hash::{fnv1a_64, vnode_token};
use crate::ring::HashRing;
use std::collections::BTreeSet;

#[test]
fn test_hash_ring_corners_and_64_random_properties() {
    let mut ring = HashRing::new(8);
    assert_eq!(ring.get_node(b"abc"), None);
    ring.add_node("node-a");
    ring.add_node("node-b");
    ring.add_node("node-c");

    // Probe 100 keys to guarantee hitting wraparound past max ring token.
    for i in 0..100u64 {
        let key = format!("key-{i}");
        let owner = ring.get_node(key.as_bytes()).expect("must wrap clockwise");
        let top3 = ring.get_n_distinct(key.as_bytes(), 3);
        assert_eq!(top3.len(), 3);
        assert_eq!(top3[0], owner);
        let uniq: BTreeSet<&str> = top3.iter().map(String::as_str).collect();
        assert_eq!(uniq.len(), 3);
    }

    ring.remove_node("node-b");
    for i in 0..64u64 {
        let key = format!("after-rm-{i}");
        let owner = ring.get_node(key.as_bytes()).unwrap();
        assert_ne!(owner, "node-b");
        let top5 = ring.get_n_distinct(key.as_bytes(), 5);
        assert_eq!(top5.len(), 2);
        assert!(!top5.iter().any(|n| n == "node-b"));
    }

    // Verify exact clockwise token ordering against independent reference.
    let nodes = ["node-a", "node-c"];
    let mut ref_ring = Vec::new();
    for n in nodes {
        for r in 0..8u32 {
            ref_ring.push((vnode_token(n, r), n.to_string()));
        }
    }
    ref_ring.sort();
    for i in 0..64u64 {
        let key = format!("verify-{i}");
        let h = fnv1a_64(key.as_bytes());
        let pos = ref_ring.iter().position(|(t, _)| *t >= h).unwrap_or(0);
        assert_eq!(ring.get_node(key.as_bytes()), Some(ref_ring[pos].1.as_str()));
    }
}"#.into(),
        },
    ]
}

pub fn eval_h1c_candidate_rust(
    task: &H1CTask,
    candidate_target_source: &str,
    rustc_bin: &str,
    compile_timeout: Duration,
    exec_timeout: Duration,
    mem_mb: u64,
) -> Result<H1CEvalVerdict> {
    let t0 = Instant::now();
    if let Err(e) = validate_safe_rust_candidate(candidate_target_source) {
        return Ok(H1CEvalVerdict {
            task_id: task.task_id.clone(),
            compiled: false,
            passed: false,
            timed_out: false,
            error_kind: Some(format!("safety_rejected:{e}")),
            wall_ms: t0.elapsed().as_secs_f64() * 1e3,
        });
    }
    let sandbox = TempSandboxDir::new("h1c_swe")?;
    let lib_rs = format!(
        "#![forbid(unsafe_code)]\n\
         #![allow(dead_code, unused_variables, unused_imports)]\n\
         pub mod {};\n\
         pub mod {};\n\
         #[cfg(test)]\n\
         mod hidden_tests;\n",
        task.support_mod, task.target_mod
    );
    fs::write(sandbox.path().join("lib.rs"), lib_rs)?;
    fs::write(
        sandbox.path().join(format!("{}.rs", task.support_mod)),
        &task.support_source,
    )?;
    fs::write(
        sandbox.path().join(format!("{}.rs", task.target_mod)),
        candidate_target_source,
    )?;
    fs::write(
        sandbox.path().join("hidden_tests.rs"),
        &task.hidden_tests_source,
    )?;

    let compile_res = run_sandboxed_process(
        rustc_bin,
        &[
            "--edition=2021",
            "--test",
            "-C",
            "opt-level=2",
            "lib.rs",
            "-o",
            "h1c_test_bin",
        ],
        sandbox.path(),
        None,
        compile_timeout,
        None,
    )?;
    if compile_res.timed_out {
        return Ok(H1CEvalVerdict {
            task_id: task.task_id.clone(),
            compiled: false,
            passed: false,
            timed_out: true,
            error_kind: Some("rustc_compile_timeout".into()),
            wall_ms: t0.elapsed().as_secs_f64() * 1e3,
        });
    }
    if !compile_res.success {
        return Ok(H1CEvalVerdict {
            task_id: task.task_id.clone(),
            compiled: false,
            passed: false,
            timed_out: false,
            error_kind: Some("rustc_compile_error".into()),
            wall_ms: t0.elapsed().as_secs_f64() * 1e3,
        });
    }

    let bin_str = sandbox
        .path()
        .join("h1c_test_bin")
        .to_string_lossy()
        .to_string();
    let run_res = run_sandboxed_process(
        &bin_str,
        &["--test-threads=1"],
        sandbox.path(),
        None,
        exec_timeout,
        Some(mem_mb),
    )?;
    let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
    if run_res.timed_out {
        return Ok(H1CEvalVerdict {
            task_id: task.task_id.clone(),
            compiled: true,
            passed: false,
            timed_out: true,
            error_kind: Some("test_timeout".into()),
            wall_ms,
        });
    }
    Ok(H1CEvalVerdict {
        task_id: task.task_id.clone(),
        compiled: true,
        passed: run_res.success,
        timed_out: false,
        error_kind: if run_res.success {
            None
        } else {
            Some("hidden_tests_failed".into())
        },
        wall_ms,
    })
}

// ---------------------------------------------------------------------------
// LLM Completion Backends (HTTP Inkling `cache_prompt: false`, CUDA Qwen3/RWKV7)
// ---------------------------------------------------------------------------

pub trait H1TextCompleter: Sync {
    fn complete_one(&self, prompt: &str, max_tokens: usize, stops: &[&str]) -> Result<LlmSolveOutput>;
    fn telemetry(&self) -> ModelTelemetry;
}

pub struct H1InklingHttpClient {
    host: String,
    port: u16,
    completion_path: String,
    timeout: Duration,
    stats: Mutex<ModelTelemetry>,
}

impl H1InklingHttpClient {
    pub fn from_url(url: &str) -> Result<Self> {
        let rest = url
            .strip_prefix("http://")
            .ok_or_else(|| anyhow::anyhow!("expected http:// URL for llama-server"))?;
        let (host_port, raw_path) = match rest.find('/') {
            Some(i) => (&rest[..i], &rest[i..]),
            None => (rest, "/completion"),
        };
        let (host, port) = match host_port.rsplit_once(':') {
            Some((h, p)) => (h.to_string(), p.parse::<u16>().context("parse port")?),
            None => (host_port.to_string(), 80),
        };
        let completion_path = if raw_path.is_empty() || raw_path == "/" {
            "/completion".to_string()
        } else {
            raw_path.to_string()
        };
        Ok(Self {
            host,
            port,
            completion_path,
            timeout: Duration::from_secs(300),
            stats: Mutex::new(ModelTelemetry::default()),
        })
    }

    fn decode_chunked(body: &[u8]) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        let mut pos = 0usize;
        while pos < body.len() {
            let line_end = body[pos..]
                .windows(2)
                .position(|w| w == b"\r\n")
                .ok_or_else(|| anyhow::anyhow!("malformed HTTP chunked response"))?;
            let size_str = std::str::from_utf8(&body[pos..pos + line_end])?
                .split(';')
                .next()
                .unwrap_or("")
                .trim();
            let sz = usize::from_str_radix(size_str, 16)
                .with_context(|| format!("invalid chunk size `{size_str}`"))?;
            pos += line_end + 2;
            if sz == 0 {
                break;
            }
            if pos + sz > body.len() {
                bail!("truncated HTTP chunk");
            }
            out.extend_from_slice(&body[pos..pos + sz]);
            pos += sz + 2;
        }
        Ok(out)
    }

    fn post_json(&self, payload: &Value) -> Result<(Value, f64)> {
        let body_str = serde_json::to_string(payload)?;
        let req = format!(
            "POST {} HTTP/1.1\r\n\
             Host: {}:{}\r\n\
             Content-Type: application/json\r\n\
             Content-Length: {}\r\n\
             Connection: close\r\n\r\n\
             {body_str}",
            self.completion_path,
            self.host,
            self.port,
            body_str.len()
        );
        let t0 = Instant::now();
        let mut stream = TcpStream::connect((self.host.as_str(), self.port))
            .with_context(|| format!("connect llama-server at {}:{}", self.host, self.port))?;
        stream.set_read_timeout(Some(self.timeout))?;
        stream.set_write_timeout(Some(self.timeout))?;
        stream.write_all(req.as_bytes())?;
        stream.flush()?;

        let mut reader = BufReader::new(stream);
        let mut status_line = String::new();
        reader.read_line(&mut status_line)?;
        if !status_line.contains("200") {
            bail!("llama-server HTTP error: {}", status_line.trim_end());
        }
        let mut is_chunked = false;
        loop {
            let mut hline = String::new();
            let n = reader.read_line(&mut hline)?;
            if n == 0 || hline == "\r\n" || hline == "\n" {
                break;
            }
            if hline.to_ascii_lowercase().starts_with("transfer-encoding:")
                && hline.to_ascii_lowercase().contains("chunked")
            {
                is_chunked = true;
            }
        }
        let mut raw_body = Vec::new();
        reader.read_to_end(&mut raw_body)?;
        let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
        let decoded = if is_chunked {
            Self::decode_chunked(&raw_body)?
        } else {
            raw_body
        };
        let parsed: Value = serde_json::from_slice(&decoded)?;
        Ok((parsed, wall_ms))
    }
}

impl H1TextCompleter for H1InklingHttpClient {
    fn complete_one(&self, prompt: &str, max_tokens: usize, stops: &[&str]) -> Result<LlmSolveOutput> {
        let formatted = format!(
            "<|message_system|><|content_text|>Thinking effort level: 0.0<|end_message|>\
             <|message_user|><|content_text|>{prompt}<|end_message|>\
             <|message_model|><|content_text|>"
        );
        let mut all_stops: Vec<&str> = stops.to_vec();
        all_stops.push("<|end_message|>");
        all_stops.push("<|content_model_end_sampling|>");
        let payload = json!({
            "prompt": formatted,
            "n_predict": max_tokens,
            "temperature": 0.0,
            "top_k": 1,
            "seed": 42,
            "cache_prompt": false,
            "stop": all_stops,
        });
        let (resp, wall_ms) = self.post_json(&payload)?;
        let content = resp["content"].as_str().unwrap_or("").to_string();
        let prompt_tokens = resp["tokens_evaluated"].as_u64().unwrap_or(0) as usize;
        let generated_tokens = resp["tokens_predicted"].as_u64().unwrap_or(0) as usize;
        if let Ok(mut st) = self.stats.lock() {
            st.calls += 1;
            st.prompt_tokens += prompt_tokens;
            st.generated_tokens += generated_tokens;
            st.wall_ms += wall_ms;
            st.prompt_ms += resp["timings"]["prompt_ms"].as_f64().unwrap_or(0.0);
            st.decode_ms += resp["timings"]["predicted_ms"].as_f64().unwrap_or(0.0);
        }
        Ok(LlmSolveOutput {
            parsed_answer: None,
            raw_completion: content,
            prompt_tokens,
            generated_tokens,
            wall_ms,
        })
    }

    fn telemetry(&self) -> ModelTelemetry {
        self.stats.lock().map(|g| g.clone()).unwrap_or_default()
    }
}

#[cfg(any(feature = "cuda", test))]
fn format_qwen3_code_chat_prompt(user_msg: &str) -> String {
    format!(
        "<|im_start|>system\nYou are an expert systems and algorithms engineer. Output only clean, exact, self-contained code inside a single fenced code block.<|im_end|>\n\
         <|im_start|>user\n{user_msg}<|im_end|>\n\
         <|im_start|>assistant\n<think>\n\n</think>\n"
    )
}

#[cfg(any(feature = "cuda", test))]
fn format_rwkv7_code_chat_prompt(user_msg: &str) -> String {
    format!("User: {user_msg}\n\nAssistant: <think></think>\n")
}

#[cfg(any(feature = "cuda", test))]
fn run_inkling_jobs_parallel<C: H1TextCompleter>(
    client: &C,
    prompts: &[String],
    max_tokens: usize,
    stops: &[&str],
    max_workers: usize,
) -> Result<Vec<LlmSolveOutput>> {
    if prompts.is_empty() {
        return Ok(Vec::new());
    }
    let workers = max_workers.max(1).min(prompts.len());
    let next_idx = Mutex::new(0usize);
    let results: Mutex<Vec<Option<Result<LlmSolveOutput>>>> =
        Mutex::new((0..prompts.len()).map(|_| None).collect());

    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| loop {
                let idx = {
                    let mut guard = next_idx.lock().expect("lock next_idx");
                    if *guard >= prompts.len() {
                        break;
                    }
                    let i = *guard;
                    *guard += 1;
                    i
                };
                let res = client.complete_one(&prompts[idx], max_tokens, stops);
                let mut rguard = results.lock().expect("lock results");
                rguard[idx] = Some(res);
            });
        }
    });

    let mut out = Vec::with_capacity(prompts.len());
    for slot in results.into_inner().expect("unwrap results") {
        out.push(slot.ok_or_else(|| anyhow::anyhow!("missing Inkling slot"))??);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Pre-GPU Verification & Live GPU Orchestrator
// ---------------------------------------------------------------------------

pub fn run_pre_gpu_verification(cfg: &HardFrontierBenchConfig) -> Result<Value> {
    let t0 = Instant::now();
    let timeout = Duration::from_secs(cfg.subprocess_timeout_secs.clamp(1, 5));
    let compile_timeout = Duration::from_secs(cfg.rustc_compile_timeout_secs.clamp(1, 5));

    // 1. Default-off invariant verification
    let dis = disabled_report();
    if dis["enabled"].as_bool() != Some(false)
        || dis["alpha_spent"].as_f64() != Some(0.0)
        || dis["teacher_calls"].as_u64() != Some(0)
        || dis["optimizer_updates"].as_u64() != Some(0)
    {
        bail!("disabled_report invariant check failed");
    }

    // 2. Track H1-A: HumanEval+ canonical reference pass check (48/48 or 164/164)
    let t_a = Instant::now();
    let (manifest, manifest_sha256, h1a_tasks) = load_h1a_tasks(
        &cfg.dataset_dir,
        &cfg.manifest_path,
        cfg.full_humaneval_plus,
    )?;
    let mut h1a_passed = 0usize;
    let mut h1a_total_tests = 0usize;
    let mut h1a_failures = Vec::new();
    for task in &h1a_tasks {
        let canonical = format!("{}{}\n", task.prompt, task.canonical_solution);
        let verdict = eval_h1a_candidate_python(
            task,
            &canonical,
            &cfg.python_bin,
            timeout,
            cfg.sandbox_mem_mb,
        )?;
        h1a_total_tests += verdict.base_count + verdict.plus_count;
        if verdict.passed_all {
            h1a_passed += 1;
        } else {
            h1a_failures.push(json!({
                "task_id": task.task_id,
                "error_kind": verdict.error_kind,
                "timed_out": verdict.timed_out,
            }));
        }
    }
    let h1a_wall_ms = t_a.elapsed().as_secs_f64() * 1e3;
    if h1a_passed != h1a_tasks.len() {
        bail!(
            "H1-A pre-GPU canonical verification failed: {h1a_passed}/{} passed ({:?})",
            h1a_tasks.len(),
            h1a_failures
        );
    }

    // 3. Track H1-B: compiler-lab 64-bit wrapping/bit-twiddling (24/24 x 128 vectors via rustc -O2)
    let t_b = Instant::now();
    let h1b_tasks = build_h1b_tasks();
    let edge_vectors = build_h1b_edge_vectors();
    let mut h1b_passed = 0usize;
    let mut h1b_broken_passed = 0usize;
    let mut h1b_checksums = BTreeMap::new();
    let broken_stub = "pub fn solve(_x: u64, _y: u64) -> u64 { 0 }";
    for task in &h1b_tasks {
        let (compiled, outputs_opt, timed_out, err, _) = compile_and_run_h1b_vectors(
            &task.reference_solution,
            &edge_vectors,
            &cfg.rustc_bin,
            compile_timeout,
            timeout,
            cfg.sandbox_mem_mb,
        )?;
        let golden = outputs_opt.ok_or_else(|| {
            anyhow::anyhow!(
                "H1-B reference failed for {} (compiled={compiled}, timed_out={timed_out}, err={err:?})",
                task.task_id
            )
        })?;
        let v_ref = eval_h1b_candidate_rust(
            task,
            &task.reference_solution,
            &edge_vectors,
            &golden,
            &cfg.rustc_bin,
            compile_timeout,
            timeout,
            cfg.sandbox_mem_mb,
        )?;
        if v_ref.passed {
            h1b_passed += 1;
        }
        h1b_checksums.insert(task.task_id.clone(), format!("0x{:016x}", v_ref.expected_checksum));
        let v_broken = eval_h1b_candidate_rust(
            task,
            broken_stub,
            &edge_vectors,
            &golden,
            &cfg.rustc_bin,
            compile_timeout,
            timeout,
            cfg.sandbox_mem_mb,
        )?;
        if v_broken.passed {
            h1b_broken_passed += 1;
        }
    }
    let h1b_wall_ms = t_b.elapsed().as_secs_f64() * 1e3;
    if h1b_passed != h1b_tasks.len() || h1b_broken_passed != 0 {
        bail!(
            "H1-B pre-GPU verification failed: ref={h1b_passed}/{}, broken={h1b_broken_passed}/{}",
            h1b_tasks.len(),
            h1b_tasks.len()
        );
    }

    // 4. Track H1-C: Multi-file Rust SWE (buggy 0/16 FAIL, golden 16/16 PASS via rustc --test -O)
    let t_c = Instant::now();
    let h1c_tasks = build_h1c_tasks();
    let mut h1c_buggy_passed = 0usize;
    let mut h1c_golden_passed = 0usize;
    let mut h1c_buggy_compiled = 0usize;
    for task in &h1c_tasks {
        let v_buggy = eval_h1c_candidate_rust(
            task,
            &task.buggy_target_source,
            &cfg.rustc_bin,
            compile_timeout,
            timeout,
            cfg.sandbox_mem_mb,
        )?;
        if v_buggy.compiled {
            h1c_buggy_compiled += 1;
        }
        if v_buggy.passed {
            h1c_buggy_passed += 1;
        }
        let v_golden = eval_h1c_candidate_rust(
            task,
            &task.golden_target_source,
            &cfg.rustc_bin,
            compile_timeout,
            timeout,
            cfg.sandbox_mem_mb,
        )?;
        if v_golden.passed {
            h1c_golden_passed += 1;
        } else {
            bail!(
                "H1-C golden patch failed for {}: {:?}",
                task.task_id,
                v_golden.error_kind
            );
        }
    }
    let h1c_wall_ms = t_c.elapsed().as_secs_f64() * 1e3;
    if h1c_buggy_passed != 0 || h1c_golden_passed != h1c_tasks.len() {
        bail!(
            "H1-C pre-GPU verification failed: buggy_passed={h1c_buggy_passed}/16 (expected 0), golden_passed={h1c_golden_passed}/16"
        );
    }

    let report = sort_json_value(&json!({
        "format": HARD_FRONTIER_BENCH_FORMAT,
        "mode": "pre_gpu_verification",
        "status": "PRE_GPU_PASS",
        "enabled": true,
        "pre_gpu_only": true,
        "alpha_spent": 0.0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "rwkv7_calls": 0,
        "qwen3_calls": 0,
        "inkling_calls": 0,
        "ground_truth_peeking": false,
        "cross_arm_memoization": false,
        "prompt_caching_disabled": true,
        "compiler_lab_commit": DEFAULT_H1_COMPILER_LAB_COMMIT,
        "rsilab_commit": cfg.rsilab_commit,
        "sandbox_policy": {
            "subprocess_timeout_secs": timeout.as_secs(),
            "rustc_compile_timeout_secs": compile_timeout.as_secs(),
            "sandbox_mem_mb": cfg.sandbox_mem_mb,
            "network_disabled": true,
            "isolated_temp_dir": true,
            "fail_closed": true
        },
        "tracks": {
            "h1_a_humaneval_plus": {
                "source_repo": manifest.source_repo,
                "release_tag": manifest.release_tag,
                "archive_sha256": manifest.archive_sha256,
                "manifest_sha256": manifest_sha256,
                "slice": if cfg.full_humaneval_plus { "full164" } else { "hard48" },
                "total_tasks": h1a_tasks.len(),
                "canonical_passed": h1a_passed,
                "total_base_plus_tests": h1a_total_tests,
                "wall_ms": h1a_wall_ms
            },
            "h1_b_compiler_lab_bit_twiddling": {
                "compiler_lab_commit": DEFAULT_H1_COMPILER_LAB_COMMIT,
                "total_tasks": h1b_tasks.len(),
                "edge_vectors_per_task": edge_vectors.len(),
                "reference_passed": h1b_passed,
                "broken_stub_passed": h1b_broken_passed,
                "total_vector_checks": h1b_tasks.len() * edge_vectors.len(),
                "golden_folded_checksums": h1b_checksums,
                "wall_ms": h1b_wall_ms
            },
            "h1_c_multi_file_rust_swe": {
                "total_tasks": h1c_tasks.len(),
                "buggy_baselines_compiled": h1c_buggy_compiled,
                "buggy_baselines_passed": h1c_buggy_passed,
                "golden_patches_passed": h1c_golden_passed,
                "wall_ms": h1c_wall_ms
            }
        },
        "total_wall_secs": t0.elapsed().as_secs_f64()
    }));
    assert_no_h1_host_leaks(&report)?;
    Ok(report)
}

#[cfg(any(feature = "cuda", test))]
fn paired_mcnemar_json(arm_a_name: &str, a: &[bool], arm_b_name: &str, b: &[bool]) -> Value {
    let mut a_only = 0usize;
    let mut b_only = 0usize;
    let mut both_pass = 0usize;
    let mut both_fail = 0usize;
    for (&xa, &xb) in a.iter().zip(b.iter()) {
        match (xa, xb) {
            (true, true) => both_pass += 1,
            (true, false) => a_only += 1,
            (false, true) => b_only += 1,
            (false, false) => both_fail += 1,
        }
    }
    let n = a.len().min(b.len());
    json!({
        "arm_a": arm_a_name,
        "arm_b": arm_b_name,
        "n": n,
        "arm_a_only": a_only,
        "arm_b_only": b_only,
        "both_pass": both_pass,
        "both_fail": both_fail,
        "net_delta": a_only as i64 - b_only as i64,
        "exact_mcnemar_two_sided_p": exact_mcnemar_two_sided(a_only, b_only),
    })
}

#[cfg(any(feature = "cuda", test))]
fn compile_check_h1b_only(
    candidate_code: &str,
    rustc_bin: &str,
    compile_timeout: Duration,
) -> bool {
    if validate_safe_rust_candidate(candidate_code).is_err() {
        return false;
    }
    let Ok(sandbox) = TempSandboxDir::new("h1b_chk") else {
        return false;
    };
    let harness = format!(
        "#![forbid(unsafe_code)]\n\
         #![allow(dead_code, unused_variables, unused_parens)]\n\
         mod candidate {{\n{candidate_code}\n}}\n\
         fn main() {{ let _ = candidate::solve(1, 2); }}\n"
    );
    if fs::write(sandbox.path().join("main.rs"), harness).is_err() {
        return false;
    }
    run_sandboxed_process(
        rustc_bin,
        &["--edition=2021", "main.rs", "-o", "chk_bin"],
        sandbox.path(),
        None,
        compile_timeout,
        None,
    )
    .map(|r| r.success)
    .unwrap_or(false)
}

#[cfg(any(feature = "cuda", test))]
fn compile_check_h1c_only(
    task: &H1CTask,
    candidate_target_source: &str,
    rustc_bin: &str,
    compile_timeout: Duration,
) -> bool {
    if validate_safe_rust_candidate(candidate_target_source).is_err() {
        return false;
    }
    let Ok(sandbox) = TempSandboxDir::new("h1c_chk") else {
        return false;
    };
    let lib_rs = format!(
        "#![forbid(unsafe_code)]\n\
         #![allow(dead_code, unused_variables, unused_imports)]\n\
         pub mod {};\n\
         pub mod {};\n",
        task.support_mod, task.target_mod
    );
    if fs::write(sandbox.path().join("lib.rs"), lib_rs).is_err()
        || fs::write(
            sandbox.path().join(format!("{}.rs", task.support_mod)),
            &task.support_source,
        )
        .is_err()
        || fs::write(
            sandbox.path().join(format!("{}.rs", task.target_mod)),
            candidate_target_source,
        )
        .is_err()
    {
        return false;
    }
    run_sandboxed_process(
        rustc_bin,
        &[
            "--edition=2021",
            "--crate-type=lib",
            "lib.rs",
            "-o",
            "libchk.rlib",
        ],
        sandbox.path(),
        None,
        compile_timeout,
        None,
    )
    .map(|r| r.success)
    .unwrap_or(false)
}

pub fn run_hard_frontier_bench(cfg: &HardFrontierBenchConfig) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    if cfg.gpu_wall_cap_secs > DEFAULT_H1_DEV_GPU_HARD_CAP_SECS {
        bail!(
            "gpu_wall_cap_secs ({}) exceeds binding dev GPU cap ({})",
            cfg.gpu_wall_cap_secs,
            DEFAULT_H1_DEV_GPU_HARD_CAP_SECS
        );
    }
    if cfg.pre_gpu_only {
        return run_pre_gpu_verification(cfg);
    }

    #[cfg(not(feature = "cuda"))]
    {
        bail!("live GPU Wave H1 execution requires building rsi-runner with `--features cuda` (or pass `--pre-gpu-only`)");
    }

    #[cfg(feature = "cuda")]
    {
        run_hard_frontier_bench_live_gpu(cfg)
    }
}

#[cfg(feature = "cuda")]
fn run_hard_frontier_bench_live_gpu(cfg: &HardFrontierBenchConfig) -> Result<Value> {
    let t0 = Instant::now();
    let timeout = Duration::from_secs(cfg.subprocess_timeout_secs.clamp(1, 5));
    let compile_timeout = Duration::from_secs(cfg.rustc_compile_timeout_secs.clamp(1, 5));

    let rwkv7_dir = cfg
        .rwkv7_dir
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("--rwkv7-dir is required for live GPU Wave H1 run"))?;
    let qwen3_dir = cfg
        .qwen3_dir
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("--qwen3-dir is required for live GPU Wave H1 run"))?;
    let llama_url = cfg
        .llama_url
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("--llama-url is required for live GPU Wave H1 run"))?;

    let (manifest, manifest_sha256, h1a_tasks) = load_h1a_tasks(
        &cfg.dataset_dir,
        &cfg.manifest_path,
        cfg.full_humaneval_plus,
    )?;
    let h1b_tasks = build_h1b_tasks();
    let h1b_vectors = build_h1b_edge_vectors();
    let mut h1b_goldens = Vec::with_capacity(h1b_tasks.len());
    for task in &h1b_tasks {
        let (_, outs, _, err, _) = compile_and_run_h1b_vectors(
            &task.reference_solution,
            &h1b_vectors,
            &cfg.rustc_bin,
            compile_timeout,
            timeout,
            cfg.sandbox_mem_mb,
        )?;
        h1b_goldens.push(outs.ok_or_else(|| {
            anyhow::anyhow!("H1-B reference failed for {}: {err:?}", task.task_id)
        })?);
    }
    let h1c_tasks = build_h1c_tasks();

    // Build strictly `&str`-only prompts across all 3 tracks (ZERO hidden test leaks).
    let h1a_prompts: Vec<String> = h1a_tasks
        .iter()
        .map(|t| build_h1a_python_prompt(&t.prompt))
        .collect();
    let h1b_prompts: Vec<String> = h1b_tasks
        .iter()
        .map(|t| build_h1b_rust_prompt(&t.prompt))
        .collect();
    let h1c_prompts: Vec<String> = h1c_tasks
        .iter()
        .map(|t| {
            build_h1c_swe_prompt(
                &t.support_mod,
                &t.support_source,
                &t.target_mod,
                &t.buggy_target_source,
                &t.bug_report,
            )
        })
        .collect();

    let all_prompts: Vec<String> = h1a_prompts
        .iter()
        .chain(h1b_prompts.iter())
        .chain(h1c_prompts.iter())
        .cloned()
        .collect();
    let n_a = h1a_tasks.len();
    let n_b = h1b_tasks.len();
    let n_c = h1c_tasks.len();
    let stops = ["<|im_end|>", "\n\nUser:"];

    // Phase 1: RWKV7-G1j-1.5B (fast recurrent baseline)
    let mut rwkv7_raw = Vec::with_capacity(all_prompts.len());
    let mut rwkv7_tel = ModelTelemetry::default();
    let rwkv7_device: String;
    {
        let mut rwkv = Rwkv7GpuSolver::load(
            rwkv7_dir,
            cfg.max_rwkv7_layers,
            cfg.require_cuda,
            cfg.rwkv7_max_new_tokens,
            None,
        )?;
        rwkv7_device = rwkv.device_name().to_string();
        for p in &all_prompts {
            let chat = format_rwkv7_code_chat_prompt(p);
            let (out, _) = rwkv.generate_raw_deterministic(
                &chat,
                cfg.rwkv7_max_new_tokens,
                &stops,
                None,
            )?;
            rwkv7_tel.calls += 1;
            rwkv7_tel.prompt_tokens += out.prompt_tokens;
            rwkv7_tel.generated_tokens += out.generated_tokens;
            rwkv7_tel.wall_ms += out.wall_ms;
            rwkv7_raw.push(out.raw_completion);
        }
    }

    // Phase 2: Inkling-2-Mini (parallel llama-server slots, cache_prompt = false)
    let inkling = H1InklingHttpClient::from_url(llama_url)?;
    let inkling_outs = run_inkling_jobs_parallel(
        &inkling,
        &all_prompts,
        cfg.max_new_tokens,
        &stops,
        cfg.inkling_parallel_slots,
    )?;
    let inkling_raw: Vec<String> = inkling_outs.into_iter().map(|o| o.raw_completion).collect();

    // Phase 3: Qwen3-8B (batched CUDA forward pass)
    let mut qwen3 = Qwen3LiveBatchClient::load(
        qwen3_dir,
        cfg.max_qwen3_layers,
        cfg.require_cuda,
        cfg.max_new_tokens,
        cfg.qwen3_batch_size,
    )?;
    let qwen3_device = qwen3.device_name();
    let qwen3_chat_prompts: Vec<String> = all_prompts
        .iter()
        .map(|p| format_qwen3_code_chat_prompt(p))
        .collect();
    let qwen3_outs = qwen3.complete_batch(&qwen3_chat_prompts, cfg.max_new_tokens, &stops)?;
    let qwen3_raw: Vec<String> = qwen3_outs.into_iter().map(|o| o.raw_completion).collect();

    // Extract clean code candidates for all 3 single-model arms.
    let extract_all = |raws: &[String]| -> (Vec<String>, Vec<String>, Vec<String>) {
        let a = (0..n_a)
            .map(|i| {
                extract_h1a_python_candidate(
                    &raws[i],
                    &h1a_tasks[i].prompt,
                    &h1a_tasks[i].prompt_prefix,
                    &h1a_tasks[i].entry_point,
                )
            })
            .collect();
        let b = (0..n_b)
            .map(|i| extract_rust_code_block(&raws[n_a + i]))
            .collect();
        let c = (0..n_c)
            .map(|i| extract_rust_code_block(&raws[n_a + n_b + i]))
            .collect();
        (a, b, c)
    };
    let (rwkv_a, rwkv_b, rwkv_c) = extract_all(&rwkv7_raw);
    let (ink_a, ink_b, ink_c) = extract_all(&inkling_raw);
    let (qwen_a, qwen_b, qwen_c) = extract_all(&qwen3_raw);

    // Phase 4: Zero-hidden-test Check-Gated Hybrid Routing (RWKV7 -> public gate -> Qwen3)
    let mut hybrid_a = Vec::with_capacity(n_a);
    let mut hybrid_b = Vec::with_capacity(n_b);
    let mut hybrid_c = Vec::with_capacity(n_c);
    let mut hybrid_escalations_a = 0usize;
    let mut hybrid_escalations_b = 0usize;
    let mut hybrid_escalations_c = 0usize;

    for i in 0..n_a {
        let chk = run_h1a_zero_hidden_diff_fuzz(
            &h1a_tasks[i].prompt,
            &h1a_tasks[i].entry_point,
            &rwkv_a[i],
            None,
            1,
            &cfg.python_bin,
            timeout,
            cfg.sandbox_mem_mb,
        )?;
        let accept_fast = chk.a_syntax_ok && chk.a_public_ok && chk.public_checks_found > 0;
        if accept_fast {
            hybrid_a.push(rwkv_a[i].clone());
        } else {
            hybrid_escalations_a += 1;
            hybrid_a.push(qwen_a[i].clone());
        }
    }
    for i in 0..n_b {
        if compile_check_h1b_only(&rwkv_b[i], &cfg.rustc_bin, compile_timeout) {
            hybrid_b.push(rwkv_b[i].clone());
        } else {
            hybrid_escalations_b += 1;
            hybrid_b.push(qwen_b[i].clone());
        }
    }
    for i in 0..n_c {
        if compile_check_h1c_only(&h1c_tasks[i], &rwkv_c[i], &cfg.rustc_bin, compile_timeout) {
            hybrid_c.push(rwkv_c[i].clone());
        } else {
            hybrid_escalations_c += 1;
            hybrid_c.push(qwen_c[i].clone());
        }
    }

    // Phase 5: Zero-hidden-test Cross-Model Differential Consensus & Repair (Inkling <-> Qwen3)
    let mut diff_a = Vec::with_capacity(n_a);
    let mut diff_a_disagreements = 0usize;
    let mut diff_a_repaired_consensus = 0usize;
    let mut diff_a_repair_indices = Vec::new();
    let mut diff_a_qwen_repair_prompts = Vec::new();
    let mut diff_a_ink_repair_prompts = Vec::new();

    for i in 0..n_a {
        let fuzz = run_h1a_zero_hidden_diff_fuzz(
            &h1a_tasks[i].prompt,
            &h1a_tasks[i].entry_point,
            &qwen_a[i],
            Some(&ink_a[i]),
            cfg.diff_fuzz_probes,
            &cfg.python_bin,
            timeout,
            cfg.sandbox_mem_mb,
        )?;
        if fuzz.agreed_all && fuzz.a_public_ok && fuzz.b_public_ok {
            diff_a.push(qwen_a[i].clone());
        } else if let Some(dis) = fuzz.first_disagreement {
            diff_a_disagreements += 1;
            diff_a_repair_indices.push(i);
            diff_a_qwen_repair_prompts.push(format_qwen3_code_chat_prompt(
                &build_h1a_diff_repair_prompt(&h1a_tasks[i].prompt, &qwen_a[i], &ink_a[i], &dis),
            ));
            let swapped = H1ADiffDisagreement {
                input_repr: dis.input_repr.clone(),
                cand_a_output: dis.cand_b_output.clone(),
                cand_b_output: dis.cand_a_output.clone(),
            };
            diff_a_ink_repair_prompts.push(build_h1a_diff_repair_prompt(
                &h1a_tasks[i].prompt,
                &ink_a[i],
                &qwen_a[i],
                &swapped,
            ));
            diff_a.push(qwen_a[i].clone()); // placeholder replaced after repair
        } else if fuzz.b_public_ok && !fuzz.a_public_ok {
            diff_a.push(ink_a[i].clone());
        } else {
            diff_a.push(qwen_a[i].clone());
        }
    }

    if !diff_a_repair_indices.is_empty() && t0.elapsed().as_secs_f64() < cfg.gpu_wall_cap_secs * 0.85 {
        let rep_qwen =
            qwen3.complete_batch(&diff_a_qwen_repair_prompts, cfg.max_new_tokens, &stops)?;
        let rep_ink = run_inkling_jobs_parallel(
            &inkling,
            &diff_a_ink_repair_prompts,
            cfg.max_new_tokens,
            &stops,
            cfg.inkling_parallel_slots,
        )?;
        for (slot, &i) in diff_a_repair_indices.iter().enumerate() {
            let rq = extract_h1a_python_candidate(
                &rep_qwen[slot].raw_completion,
                &h1a_tasks[i].prompt,
                &h1a_tasks[i].prompt_prefix,
                &h1a_tasks[i].entry_point,
            );
            let ri = extract_h1a_python_candidate(
                &rep_ink[slot].raw_completion,
                &h1a_tasks[i].prompt,
                &h1a_tasks[i].prompt_prefix,
                &h1a_tasks[i].entry_point,
            );
            let rfuzz = run_h1a_zero_hidden_diff_fuzz(
                &h1a_tasks[i].prompt,
                &h1a_tasks[i].entry_point,
                &rq,
                Some(&ri),
                cfg.diff_fuzz_probes,
                &cfg.python_bin,
                timeout,
                cfg.sandbox_mem_mb,
            )?;
            if rfuzz.agreed_all && rfuzz.a_public_ok {
                diff_a_repaired_consensus += 1;
                diff_a[i] = rq;
            } else if rfuzz.b_public_ok && !rfuzz.a_public_ok {
                diff_a[i] = ri;
            } else if rfuzz.a_public_ok {
                diff_a[i] = rq;
            }
        }
    }

    // Track H1-B cross-model differential fuzzing on 12 public synthetic probes (ZERO hidden vectors!)
    let mut diff_b = Vec::with_capacity(n_b);
    let mut diff_b_disagreements = 0usize;
    let mut diff_b_repaired_consensus = 0usize;
    let mut diff_b_repair_indices = Vec::new();
    let mut diff_b_qwen_repair_prompts = Vec::new();
    let mut diff_b_ink_repair_prompts = Vec::new();

    for i in 0..n_b {
        let (_, qa_out, _, _, _) = compile_and_run_h1b_vectors(
            &qwen_b[i],
            &H1B_PUBLIC_DIFF_PROBES,
            &cfg.rustc_bin,
            compile_timeout,
            timeout,
            cfg.sandbox_mem_mb,
        )?;
        let (_, ia_out, _, _, _) = compile_and_run_h1b_vectors(
            &ink_b[i],
            &H1B_PUBLIC_DIFF_PROBES,
            &cfg.rustc_bin,
            compile_timeout,
            timeout,
            cfg.sandbox_mem_mb,
        )?;
        match (qa_out, ia_out) {
            (Some(qo), Some(io)) => {
                if let Some((idx, (&qv, &iv))) = qo
                    .iter()
                    .zip(io.iter())
                    .enumerate()
                    .find(|(_, (a, b))| a != b)
                {
                    let (px, py) = H1B_PUBLIC_DIFF_PROBES[idx];
                    diff_b_disagreements += 1;
                    diff_b_repair_indices.push(i);
                    diff_b_qwen_repair_prompts.push(format_qwen3_code_chat_prompt(
                        &build_h1b_diff_repair_prompt(
                            &h1b_tasks[i].prompt,
                            &qwen_b[i],
                            &ink_b[i],
                            px,
                            py,
                            qv,
                            iv,
                        ),
                    ));
                    diff_b_ink_repair_prompts.push(build_h1b_diff_repair_prompt(
                        &h1b_tasks[i].prompt,
                        &ink_b[i],
                        &qwen_b[i],
                        px,
                        py,
                        iv,
                        qv,
                    ));
                }
                diff_b.push(qwen_b[i].clone());
            }
            (Some(_), None) => diff_b.push(qwen_b[i].clone()),
            (None, Some(_)) => diff_b.push(ink_b[i].clone()),
            (None, None) => diff_b.push(qwen_b[i].clone()),
        }
    }

    if !diff_b_repair_indices.is_empty() && t0.elapsed().as_secs_f64() < cfg.gpu_wall_cap_secs * 0.90 {
        let rep_qwen =
            qwen3.complete_batch(&diff_b_qwen_repair_prompts, cfg.max_new_tokens, &stops)?;
        let rep_ink = run_inkling_jobs_parallel(
            &inkling,
            &diff_b_ink_repair_prompts,
            cfg.max_new_tokens,
            &stops,
            cfg.inkling_parallel_slots,
        )?;
        for (slot, &i) in diff_b_repair_indices.iter().enumerate() {
            let rq = extract_rust_code_block(&rep_qwen[slot].raw_completion);
            let ri = extract_rust_code_block(&rep_ink[slot].raw_completion);
            let (_, qo, _, _, _) = compile_and_run_h1b_vectors(
                &rq,
                &H1B_PUBLIC_DIFF_PROBES,
                &cfg.rustc_bin,
                compile_timeout,
                timeout,
                cfg.sandbox_mem_mb,
            )?;
            let (_, io, _, _, _) = compile_and_run_h1b_vectors(
                &ri,
                &H1B_PUBLIC_DIFF_PROBES,
                &cfg.rustc_bin,
                compile_timeout,
                timeout,
                cfg.sandbox_mem_mb,
            )?;
            match (qo, io) {
                (Some(q_vec), Some(i_vec)) => {
                    if q_vec == i_vec {
                        diff_b_repaired_consensus += 1;
                    }
                    diff_b[i] = rq;
                }
                (Some(_), None) => diff_b[i] = rq,
                (None, Some(_)) => diff_b[i] = ri,
                (None, None) => {}
            }
        }
    }

    // Track H1-C cross-model compile-gated selection (zero hidden test peeking!)
    let mut diff_c = Vec::with_capacity(n_c);
    for i in 0..n_c {
        let q_comp = compile_check_h1c_only(&h1c_tasks[i], &qwen_c[i], &cfg.rustc_bin, compile_timeout);
        let i_comp = compile_check_h1c_only(&h1c_tasks[i], &ink_c[i], &cfg.rustc_bin, compile_timeout);
        if q_comp {
            diff_c.push(qwen_c[i].clone());
        } else if i_comp {
            diff_c.push(ink_c[i].clone());
        } else {
            diff_c.push(qwen_c[i].clone());
        }
    }

    // Phase 6: Final Hidden Oracle Grading across all 5 arms (ZERO peeking during synthesis!)
    type ArmEvalOutcome = (Vec<bool>, Vec<bool>, Vec<bool>, usize);
    let eval_arm = |c_a: &[String], c_b: &[String], c_c: &[String]| -> Result<ArmEvalOutcome> {
        let mut pa = Vec::with_capacity(n_a);
        let mut pb = Vec::with_capacity(n_b);
        let mut pc = Vec::with_capacity(n_c);
        let mut base_only_a = 0usize;
        for i in 0..n_a {
            let v = eval_h1a_candidate_python(
                &h1a_tasks[i],
                &c_a[i],
                &cfg.python_bin,
                timeout,
                cfg.sandbox_mem_mb,
            )?;
            if v.base_passed {
                base_only_a += 1;
            }
            pa.push(v.passed_all);
        }
        for i in 0..n_b {
            let v = eval_h1b_candidate_rust(
                &h1b_tasks[i],
                &c_b[i],
                &h1b_vectors,
                &h1b_goldens[i],
                &cfg.rustc_bin,
                compile_timeout,
                timeout,
                cfg.sandbox_mem_mb,
            )?;
            pb.push(v.passed);
        }
        for i in 0..n_c {
            let v = eval_h1c_candidate_rust(
                &h1c_tasks[i],
                &c_c[i],
                &cfg.rustc_bin,
                compile_timeout,
                timeout,
                cfg.sandbox_mem_mb,
            )?;
            pc.push(v.passed);
        }
        Ok((pa, pb, pc, base_only_a))
    };

    let (r_a, r_b, r_c, r_base_a) = eval_arm(&rwkv_a, &rwkv_b, &rwkv_c)?;
    let (q_a, q_b, q_c, q_base_a) = eval_arm(&qwen_a, &qwen_b, &qwen_c)?;
    let (i_a, i_b, i_c, i_base_a) = eval_arm(&ink_a, &ink_b, &ink_c)?;
    let (h_a, h_b, h_c, h_base_a) = eval_arm(&hybrid_a, &hybrid_b, &hybrid_c)?;
    let (d_a, d_b, d_c, d_base_a) = eval_arm(&diff_a, &diff_b, &diff_c)?;

    let concat3 = |a: &[bool], b: &[bool], c: &[bool]| -> Vec<bool> {
        a.iter().chain(b.iter()).chain(c.iter()).copied().collect()
    };
    let r_all = concat3(&r_a, &r_b, &r_c);
    let q_all = concat3(&q_a, &q_b, &q_c);
    let i_all = concat3(&i_a, &i_b, &i_c);
    let h_all = concat3(&h_a, &h_b, &h_c);
    let d_all = concat3(&d_a, &d_b, &d_c);

    let arm_summary = |a: &[bool], base_a: usize, b: &[bool], c: &[bool]| -> Value {
        let pa = a.iter().filter(|&&x| x).count();
        let pb = b.iter().filter(|&&x| x).count();
        let pc = c.iter().filter(|&&x| x).count();
        let tot = a.len() + b.len() + c.len();
        let ptot = pa + pb + pc;
        json!({
            "h1_a_base_passed": base_a,
            "h1_a_plus_passed": pa,
            "h1_a_total": a.len(),
            "h1_a_pass_rate": pa as f64 / a.len().max(1) as f64,
            "h1_b_passed": pb,
            "h1_b_total": b.len(),
            "h1_b_pass_rate": pb as f64 / b.len().max(1) as f64,
            "h1_c_passed": pc,
            "h1_c_total": c.len(),
            "h1_c_pass_rate": pc as f64 / c.len().max(1) as f64,
            "combined_passed": ptot,
            "combined_total": tot,
            "combined_pass_rate": ptot as f64 / tot.max(1) as f64,
        })
    };

    let total_wall_secs = t0.elapsed().as_secs_f64();
    let qwen3_tel = qwen3.telemetry();
    let inkling_tel = inkling.telemetry();

    let report = sort_json_value(&json!({
        "format": HARD_FRONTIER_BENCH_FORMAT,
        "mode": "live_gpu_frontier_benchmark",
        "status": "COMPLETE",
        "enabled": true,
        "alpha_spent": 0.0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "ground_truth_peeking": false,
        "cross_arm_memoization": true,
        "cross_arm_memoization_scope": "deterministic_greedy_round0_reuse_for_composite_arms_4_and_5",
        "cross_arm_memoization_detail": "Arms 1-3 (RWKV7, Qwen3, Inkling) execute completely fresh independent GPU runs with cache_prompt=false; composite Arms 4-5 reuse deterministic greedy (temperature=0) Round-0 completions and run fresh GPU calls for Round-1 differential repairs",
        "prompt_caching_disabled": true,
        "compiler_lab_commit": DEFAULT_H1_COMPILER_LAB_COMMIT,
        "rsilab_commit": cfg.rsilab_commit,
        "total_wall_secs": total_wall_secs,
        "gpu_wall_cap_secs": cfg.gpu_wall_cap_secs,
        "within_dev_gpu_cap": total_wall_secs <= DEFAULT_H1_DEV_GPU_HARD_CAP_SECS,
        "devices": {
            "rwkv7": rwkv7_device,
            "qwen3": qwen3_device,
        },
        "models": {
            "rwkv7": cfg.rwkv7_model_name,
            "qwen3": cfg.qwen3_model_name,
            "inkling": cfg.inkling_model_name,
        },
        "external_dataset": {
            "source_repo": manifest.source_repo,
            "release_tag": manifest.release_tag,
            "archive_sha256": manifest.archive_sha256,
            "manifest_sha256": manifest_sha256,
            "slice": if cfg.full_humaneval_plus { "full164" } else { "hard48" },
        },
        "arms": {
            "arm_rwkv7_1_5b": arm_summary(&r_a, r_base_a, &r_b, &r_c),
            "arm_qwen3_8b": arm_summary(&q_a, q_base_a, &q_b, &q_c),
            "arm_inkling_2_mini": arm_summary(&i_a, i_base_a, &i_b, &i_c),
            "arm_check_gated_hybrid": arm_summary(&h_a, h_base_a, &h_b, &h_c),
            "arm_cross_model_diff_repair": arm_summary(&d_a, d_base_a, &d_b, &d_c),
        },
        "rsi_mechanisms": {
            "check_gated_hybrid": {
                "escalations_h1_a": hybrid_escalations_a,
                "escalations_h1_b": hybrid_escalations_b,
                "escalations_h1_c": hybrid_escalations_c,
                "total_escalations": hybrid_escalations_a + hybrid_escalations_b + hybrid_escalations_c,
                "escalation_rate": (hybrid_escalations_a + hybrid_escalations_b + hybrid_escalations_c) as f64 / (n_a + n_b + n_c).max(1) as f64,
            },
            "cross_model_diff_repair": {
                "h1_a_disagreements_detected": diff_a_disagreements,
                "h1_a_repairs_reached_consensus": diff_a_repaired_consensus,
                "h1_b_disagreements_detected": diff_b_disagreements,
                "h1_b_repairs_reached_consensus": diff_b_repaired_consensus,
            }
        },
        "paired_comparisons": {
            "diff_repair_vs_qwen3": paired_mcnemar_json("arm_cross_model_diff_repair", &d_all, "arm_qwen3_8b", &q_all),
            "diff_repair_vs_inkling": paired_mcnemar_json("arm_cross_model_diff_repair", &d_all, "arm_inkling_2_mini", &i_all),
            "hybrid_vs_rwkv7": paired_mcnemar_json("arm_check_gated_hybrid", &h_all, "arm_rwkv7_1_5b", &r_all),
            "hybrid_vs_qwen3": paired_mcnemar_json("arm_check_gated_hybrid", &h_all, "arm_qwen3_8b", &q_all),
            "qwen3_vs_rwkv7": paired_mcnemar_json("arm_qwen3_8b", &q_all, "arm_rwkv7_1_5b", &r_all),
        },
        "telemetry": {
            "rwkv7": rwkv7_tel,
            "qwen3": qwen3_tel,
            "inkling": inkling_tel,
        }
    }));

    assert_no_h1_host_leaks(&report)?;
    fs::create_dir_all(&cfg.run_root)?;
    let out_path = cfg
        .results_out
        .clone()
        .unwrap_or_else(|| cfg.run_root.join(HARD_FRONTIER_BENCH_RESULTS_FILE));
    assert_writable_h1_path(&out_path, "h1_results_out")?;
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&out_path, serde_json::to_string_pretty(&report)? + "\n")?;
    Ok(report)
}

// ---------------------------------------------------------------------------
// Unit & Pre-GPU Verification Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn workspace_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .expect("workspace root")
            .to_path_buf()
    }

    #[test]
    fn disabled_report_is_strictly_default_off_zero_alpha() {
        let rep = disabled_report();
        assert_eq!(rep["format"], HARD_FRONTIER_BENCH_FORMAT);
        assert_eq!(rep["status"], "disabled_default_off");
        assert_eq!(rep["enabled"], false);
        assert_eq!(rep["alpha_spent"], 0.0);
        assert_eq!(rep["teacher_calls"], 0);
        assert_eq!(rep["optimizer_updates"], 0);
        assert_eq!(rep["rwkv7_calls"], 0);
        assert_eq!(rep["qwen3_calls"], 0);
        assert_eq!(rep["inkling_calls"], 0);
        assert_eq!(rep["ground_truth_peeking"], false);
        assert_eq!(rep["prompt_caching_disabled"], true);
        assert_no_h1_host_leaks(&rep).expect("disabled report has no host leaks");

        let default_cfg = HardFrontierBenchConfig::default();
        assert!(!default_cfg.enabled);
        let run_rep = run_hard_frontier_bench(&default_cfg).expect("default-off run");
        assert_eq!(run_rep, rep);
    }

    #[test]
    fn h1_host_leak_and_safety_guards_fail_closed() {
        assert!(assert_no_h1_host_leaks(&json!({"ok": "runs/wave-h1/out.json"})).is_ok());
        let bad_home = format!("{}user/model", concat!("/", "home", "/"));
        let bad_nix = format!("{}abc-rust", concat!("/", "nix", "/", "store", "/"));
        let bad_ip = format!("http://{}1.234:8080", concat!("192", ".", "168", "."));
        let bad_root = format!("{}secret", concat!("/", "root", "/"));
        assert!(assert_no_h1_host_leaks(&json!({"bad": bad_home})).is_err());
        assert!(assert_no_h1_host_leaks(&json!({"bad": bad_nix})).is_err());
        assert!(assert_no_h1_host_leaks(&json!({"bad": bad_ip})).is_err());
        assert!(assert_no_h1_host_leaks(&json!({"bad": bad_root})).is_err());

        assert!(validate_safe_rust_candidate("pub fn solve(x: u64, y: u64) -> u64 { x ^ y }").is_ok());
        assert!(validate_safe_rust_candidate("pub fn solve(x: u64, y: u64) -> u64 { unsafe { x } }").is_err());
        assert!(validate_safe_rust_candidate("use std::net::TcpStream;").is_err());
        assert!(validate_safe_rust_candidate("use std::process::Command;").is_err());
        assert!(validate_safe_rust_candidate("let s = include_str!(\"foo\");").is_err());
    }

    #[test]
    fn h1_diff_fuzz_extractors_and_mcnemar_helpers_work() {
        let prompt = "def add_one(x: int) -> int:\n    \"\"\"\n    >>> add_one(1)\n    2\n    >>> add_one(5)\n    6\n    \"\"\"\n";
        let good = extract_h1a_python_candidate("```python\ndef add_one(x: int) -> int:\n    return x + 1\n```", prompt, "", "add_one");
        let bad = extract_h1a_python_candidate("```python\ndef add_one(x: int) -> int:\n    return x + 2\n```", prompt, "", "add_one");
        let fuzz = run_h1a_zero_hidden_diff_fuzz(
            prompt,
            "add_one",
            &good,
            Some(&bad),
            8,
            DEFAULT_H1_PYTHON_BIN,
            Duration::from_secs(2),
            256,
        )
        .expect("diff fuzz");
        assert!(fuzz.a_syntax_ok && fuzz.b_syntax_ok);
        assert!(fuzz.a_public_ok && !fuzz.b_public_ok);
        assert!(!fuzz.agreed_all);
        assert!(fuzz.first_disagreement.is_some());

        let q = format_qwen3_code_chat_prompt("test");
        let r = format_rwkv7_code_chat_prompt("test");
        assert!(q.contains("<|im_start|>"));
        assert!(r.contains("Assistant:"));
        assert_eq!(extract_rust_code_block("```rust\npub fn f() {}\n```"), "pub fn f() {}");

        let mc = paired_mcnemar_json("a", &[true, true, false], "b", &[true, false, false]);
        assert_eq!(mc["net_delta"], 1);
        assert!(compile_check_h1b_only(
            "pub fn solve(x: u64, y: u64) -> u64 { x ^ y }",
            DEFAULT_H1_RUSTC_BIN,
            Duration::from_secs(DEFAULT_H1_RUSTC_COMPILE_TIMEOUT_SECS),
        ));
        let h1c = build_h1c_tasks();
        assert!(compile_check_h1c_only(
            &h1c[0],
            &h1c[0].golden_target_source,
            DEFAULT_H1_RUSTC_BIN,
            Duration::from_secs(DEFAULT_H1_RUSTC_COMPILE_TIMEOUT_SECS),
        ));

        struct MockInkling;
        impl H1TextCompleter for MockInkling {
            fn complete_one(&self, prompt: &str, _max_tokens: usize, _stops: &[&str]) -> Result<LlmSolveOutput> {
                Ok(LlmSolveOutput {
                    parsed_answer: None,
                    raw_completion: format!("ok:{prompt}"),
                    prompt_tokens: 1,
                    generated_tokens: 1,
                    wall_ms: 0.1,
                })
            }
            fn telemetry(&self) -> ModelTelemetry {
                ModelTelemetry::default()
            }
        }
        let outs = run_inkling_jobs_parallel(&MockInkling, &["a".into(), "b".into()], 16, &[], 2)
            .expect("parallel mock");
        assert_eq!(outs.len(), 2);
        assert_eq!(outs[0].raw_completion, "ok:a");
        assert_eq!(outs[1].raw_completion, "ok:b");
    }

    #[test]
    fn h1_sandbox_enforces_python_timeout_and_blocks_network() {
        let sandbox = TempSandboxDir::new("test_py_sec").expect("temp dir");
        let res = run_sandboxed_process(
            DEFAULT_H1_PYTHON_BIN,
            &["-I", "-c", "while True: pass"],
            sandbox.path(),
            None,
            Duration::from_millis(250),
            None,
        )
        .expect("run timeout test");
        assert!(res.timed_out, "infinite loop must time out fail-closed");
        assert!(!res.success);

        let dummy_row = json!({
            "task_id": "HumanEval/TestNet",
            "entry_point": "f",
            "prompt": "def f(x):\n    pass\n",
            "prompt_prefix": "",
            "canonical_solution": "    return x\n",
            "test": "def check(candidate):\n    assert candidate(1) == 1\n",
            "atol": 0.0,
            "base_input": [[1]],
            "base_expected_digests": ["0".repeat(32)],
            "base_expected_floats": [],
            "plus_input": [],
            "plus_expected_digests": [],
            "plus_expected_floats": [],
            "complexity_score": 10,
            "ast_nodes": 10,
            "control_branches": 0,
            "solution_lines": 1,
        });
        let raw_row_json = serde_json::to_string(&dummy_row).expect("serialize dummy");
        let mut dummy_task: HumanEvalPlusTask =
            serde_json::from_str(&raw_row_json).expect("parse dummy");
        dummy_task.raw_row_json = raw_row_json;
        let net_cand = "import socket\ndef f(x):\n    s = socket.socket()\n    return x\n";
        let v = eval_h1a_candidate_python(
            &dummy_task,
            net_cand,
            DEFAULT_H1_PYTHON_BIN,
            Duration::from_secs(2),
            256,
        )
        .expect("eval net cand");
        assert!(!v.passed_all, "network attempt must fail closed in sandbox");
    }

    #[test]
    fn h1a_canonical_reference_solutions_pass_all_48_humaneval_plus() {
        let root = workspace_root();
        let dataset_dir = root.join(DEFAULT_H1_DATASET_DIR);
        let manifest_path = root.join(DEFAULT_H1_MANIFEST_PATH);
        let hard48_file = dataset_dir.join("humaneval_plus_hard48.jsonl");
        if !hard48_file.exists() {
            panic!(
                "missing materialized dataset `{}` — run `python3 scripts/fetch_hard_benchmarks.py`",
                hard48_file.display()
            );
        }
        let (_manifest, _sha, tasks) =
            load_h1a_tasks(&dataset_dir, &manifest_path, false).expect("load hard48");
        assert_eq!(tasks.len(), 48);

        let mut passed = 0usize;
        for task in &tasks {
            let prompt_msg = build_h1a_python_prompt(&task.prompt);
            assert!(prompt_msg.contains(&task.entry_point));
            assert!(!prompt_msg.contains(&task.canonical_solution));

            let canonical = format!("{}{}\n", task.prompt, task.canonical_solution);
            let verdict = eval_h1a_candidate_python(
                task,
                &canonical,
                DEFAULT_H1_PYTHON_BIN,
                Duration::from_secs(DEFAULT_H1_SUBPROCESS_TIMEOUT_SECS),
                DEFAULT_H1_SANDBOX_MEM_MB,
            )
            .expect("eval canonical");
            assert!(
                verdict.passed_all,
                "canonical solution failed for {}: {:?}",
                task.task_id, verdict
            );
            passed += 1;
        }
        assert_eq!(passed, 48);
    }

    #[test]
    fn h1b_reference_solutions_pass_24_by_128_edge_vectors_under_rustc_o2() {
        let tasks = build_h1b_tasks();
        assert_eq!(tasks.len(), 24);
        let vectors = build_h1b_edge_vectors();
        assert_eq!(vectors.len(), 128);

        let broken = "pub fn solve(_x: u64, _y: u64) -> u64 { 0 }";
        let mut ref_passed = 0usize;
        let mut broken_passed = 0usize;

        for task in &tasks {
            let (_c, outs_opt, _to, err, _) = compile_and_run_h1b_vectors(
                &task.reference_solution,
                &vectors,
                DEFAULT_H1_RUSTC_BIN,
                Duration::from_secs(DEFAULT_H1_RUSTC_COMPILE_TIMEOUT_SECS),
                Duration::from_secs(DEFAULT_H1_SUBPROCESS_TIMEOUT_SECS),
                DEFAULT_H1_SANDBOX_MEM_MB,
            )
            .expect("run ref");
            let golden = outs_opt.unwrap_or_else(|| {
                panic!("H1-B reference failed for {}: {err:?}", task.task_id)
            });
            let v_ref = eval_h1b_candidate_rust(
                task,
                &task.reference_solution,
                &vectors,
                &golden,
                DEFAULT_H1_RUSTC_BIN,
                Duration::from_secs(DEFAULT_H1_RUSTC_COMPILE_TIMEOUT_SECS),
                Duration::from_secs(DEFAULT_H1_SUBPROCESS_TIMEOUT_SECS),
                DEFAULT_H1_SANDBOX_MEM_MB,
            )
            .expect("eval ref");
            assert!(v_ref.passed, "H1-B ref failed for {}", task.task_id);
            assert_eq!(v_ref.vectors_checked, 128);
            ref_passed += 1;

            let v_bad = eval_h1b_candidate_rust(
                task,
                broken,
                &vectors,
                &golden,
                DEFAULT_H1_RUSTC_BIN,
                Duration::from_secs(DEFAULT_H1_RUSTC_COMPILE_TIMEOUT_SECS),
                Duration::from_secs(DEFAULT_H1_SUBPROCESS_TIMEOUT_SECS),
                DEFAULT_H1_SANDBOX_MEM_MB,
            )
            .expect("eval broken");
            if v_bad.passed {
                broken_passed += 1;
            }
        }
        assert_eq!(ref_passed, 24);
        assert_eq!(broken_passed, 0);
    }

    #[test]
    fn h1c_buggy_baselines_fail_0_of_16_and_golden_patches_pass_16_of_16() {
        let tasks = build_h1c_tasks();
        assert_eq!(tasks.len(), 16);

        let mut buggy_passed = 0usize;
        let mut golden_passed = 0usize;
        for task in &tasks {
            let prompt = build_h1c_swe_prompt(
                &task.support_mod,
                &task.support_source,
                &task.target_mod,
                &task.buggy_target_source,
                &task.bug_report,
            );
            assert!(!prompt.contains("hidden_tests"));
            assert!(!prompt.contains("#[test]"));

            let v_bug = eval_h1c_candidate_rust(
                task,
                &task.buggy_target_source,
                DEFAULT_H1_RUSTC_BIN,
                Duration::from_secs(DEFAULT_H1_RUSTC_COMPILE_TIMEOUT_SECS),
                Duration::from_secs(DEFAULT_H1_SUBPROCESS_TIMEOUT_SECS),
                DEFAULT_H1_SANDBOX_MEM_MB,
            )
            .expect("eval buggy");
            assert!(
                v_bug.compiled,
                "buggy baseline for {} must compile cleanly: {:?}",
                task.task_id, v_bug
            );
            if v_bug.passed {
                buggy_passed += 1;
            }
            assert!(
                !v_bug.passed,
                "buggy baseline for {} unexpectedly passed hidden tests!",
                task.task_id
            );

            let v_gold = eval_h1c_candidate_rust(
                task,
                &task.golden_target_source,
                DEFAULT_H1_RUSTC_BIN,
                Duration::from_secs(DEFAULT_H1_RUSTC_COMPILE_TIMEOUT_SECS),
                Duration::from_secs(DEFAULT_H1_SUBPROCESS_TIMEOUT_SECS),
                DEFAULT_H1_SANDBOX_MEM_MB,
            )
            .expect("eval golden");
            assert!(
                v_gold.compiled && v_gold.passed,
                "golden patch for {} failed hidden tests: {:?}",
                task.task_id, v_gold
            );
            golden_passed += 1;
        }
        assert_eq!(buggy_passed, 0);
        assert_eq!(golden_passed, 16);
    }
}
