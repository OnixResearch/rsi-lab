#![forbid(unsafe_code)]

//! Wave H3 (`hard-frontier-v3`): Full Official `164`-Task `HumanEval+` + `N = 32` Hard Multi-File
//! Rust SWE v2 (With 2-Stage Hard-Capped Thinking + Parallel Cross-Model Differential &
//! Compiler-Guided Repair).
//!
//! Two coordinated tracks strictly inside the binding `<= 1,800s` cumulative active GPU cap across
//! BOTH participating Sparks (configured target cap `<= 1,650s` with hard per-phase budget guards):
//!
//! - **Track H3-A — Full Official `164`-Task `HumanEval+` (`EvalPlus v0.1.10`, `~100,000+` base+plus tests):**
//!   1. Loads ALL `164` pinned tasks from `humaneval_plus_full164.jsonl` (SHA-256 verified against
//!      `configs/benchmarks/h1_humaneval_plus_manifest.json`).
//!   2. Runs fresh deterministic Round-0 `Inkling-2-Mini` (`cache_prompt = false`, 8 parallel slots)
//!      AND fresh deterministic Round-0 `Qwen3-8B` BF16 (`B = 16`) concurrently in parallel.
//!   3. Evaluates **4 clean arms** reporting BOTH official `HumanEval` (base) AND `HumanEval+` (base+plus)
//!      pass@1 across all `164` problems with exact paired McNemar `p_1s` / `p_2s`:
//!      - `arm_h3a_qwen3_8b` (fresh Round-0)
//!      - `arm_h3a_inkling_2_mini` (fresh Round-0)
//!      - `arm_h3a_compile_priority_ensemble` (zero-hidden-test docstring/syntax-gated + `Inkling`-priority)
//!      - `arm_h3a_live_cross_model_diff_repair` (live Round-1 counterexample-guided differential fuzzing
//!        repair on detected public disagreements / public-check failures — ZERO hidden test peeking!)
//!
//! - **Track H3-B — Hard Multi-File Rust SWE v2 (`N = 32` Self-Contained Buggy Multi-Module Rust Crates):**
//!   1. Combines Wave H1's `16` multi-file Rust SWE crates (`h1c_01`..`h1c_16`) PLUS `16` brand-new
//!      harder multi-module Rust systems/algorithmic buggy crates (`h3b_17`..`h3b_32`).
//!   2. Mandatory Pre-GPU Gate: ALL `32/32` buggy baselines compile cleanly & FAIL (`0/32` pass) and
//!      ALL `32/32` golden patches compile cleanly & PASS (`32/32` pass) under real `rustc --test -O`.
//!   3. Tests **2-Stage Hard-Capped Thinking** (`<= 256` think tokens -> forced native close tag ->
//!      `512` code tokens, from Wave E4b) on `Inkling-2-Mini` vs no-think `Inkling-2-Mini` vs
//!      `Qwen3-8B` + live Round-1 compiler-guided cross-model repair across **5 clean arms**:
//!      - `arm_h3b_qwen3_8b` (fresh Round-0)
//!      - `arm_h3b_inkling_nothink` (fresh Round-0, `effort = 0.0`)
//!      - `arm_h3b_inkling_capped_think` (fresh Round-0, 2-stage capped think `<=256` + `512` code)
//!      - `arm_h3b_compile_priority_ensemble` (zero-hidden-test compile/API-gated priority ensemble)
//!      - `arm_h3b_live_cross_model_compiler_repair` (live Round-1 compiler-guided cross-model repair)
//!
//! Governance & Hygiene:
//! - Strictly default-off (`--enable-experiment`), `alpha_spent = 0.0`, `teacher_calls = 0`,
//!   `optimizer_updates = 0`, `ground_truth_peeking = false`, `prompt_caching_disabled = true`,
//!   truthful `cross_arm_memoization = true` with exact scope for composite/repair arms,
//!   zero mutations to active ledgers/VAL/lockboxes/bundle, zero host-local paths or LAN IPs.

use crate::backend::sort_json_value;
#[cfg(feature = "cuda")]
use crate::cross_model_lockbox::{Qwen3BatchCompleter, Qwen3LiveBatchClient};
#[cfg(feature = "cuda")]
use crate::hard_frontier_bench::{
    build_h1a_diff_repair_prompt, build_h1a_python_prompt, build_h1c_swe_prompt,
    extract_h1a_python_candidate,
};
use crate::hard_frontier_bench::{
    DEFAULT_H1_DATASET_DIR, DEFAULT_H1_MANIFEST_PATH, DEFAULT_H1_PYTHON_BIN, DEFAULT_H1_RUSTC_BIN,
    DEFAULT_H1_SANDBOX_MEM_MB, H1ADiffDisagreement, H1AEvalVerdict, HumanEvalPlusTask,
    assert_no_h1_host_leaks, eval_h1c_candidate_rust, load_h1a_tasks, run_sandboxed_process,
};
#[cfg(any(feature = "cuda", test))]
use crate::hard_frontier_bench::extract_rust_code_block;
#[cfg(feature = "cuda")]
use crate::hard_frontier_rsi::{
    build_h2a_public_failure_repair_prompt, build_h2c_diff_repair_prompt,
};
use crate::hard_frontier_rsi::{
    H2ADiffFuzzResult, H2CCompileCheck, assert_no_h2_host_leaks, check_h2c_public_compile_gate,
};
use crate::hard_frontier_v3_swe::build_h3b_all_32_tasks;
#[cfg(feature = "cuda")]
use crate::skill_cache::LlmSolveOutput;
use anyhow::{Context, Result, bail};
#[cfg(feature = "cuda")]
use rsi_governance::stats::paired_mcnemar_exact;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

pub const HARD_FRONTIER_V3_FORMAT: &str = "rwkv-clm-hard-frontier-v3/1";
pub const HARD_FRONTIER_V3_RESULTS_FILE: &str = "WAVE_H3_HARD_FRONTIER_V3_RESULTS.json";
pub const DEFAULT_H3_RUN_ROOT: &str = "runs/wave-h3/20261129-hard-frontier-v3";
pub const DEFAULT_H3_DATASET_DIR: &str = DEFAULT_H1_DATASET_DIR;
pub const DEFAULT_H3_MANIFEST_PATH: &str = DEFAULT_H1_MANIFEST_PATH;
pub const DEFAULT_H3_CUMULATIVE_GPU_CAP_SECS: f64 = 1650.0;
pub const DEFAULT_H3_DEV_GPU_HARD_CAP_SECS: f64 = 1800.0;
pub const DEFAULT_H3_TRACK_A_GPU_CAP_SECS: f64 = 1050.0;
pub const DEFAULT_H3_TRACK_A_MAX_NEW_TOKENS: usize = 384;
pub const DEFAULT_H3_TRACK_B_MAX_NEW_TOKENS: usize = 640;
pub const DEFAULT_H3_THINK_STAGE1_MAX_TOKENS: usize = 256;
pub const DEFAULT_H3_THINK_STAGE2_MAX_TOKENS: usize = 512;
pub const DEFAULT_H3_THINK_EFFORT_LEVEL: &str = "0.1";
pub const DEFAULT_H3_INKLING_PARALLEL_SLOTS: usize = 8;
pub const DEFAULT_H3_QWEN3_TRACK_A_BATCH_SIZE: usize = 16;
pub const DEFAULT_H3_QWEN3_TRACK_B_BATCH_SIZE: usize = 8;
pub const DEFAULT_H3_DIFF_FUZZ_PROBES: usize = 24;
pub const DEFAULT_H3_TRACK_A_REPAIR_MAX_TASKS: usize = 64;
pub const DEFAULT_H3_TRACK_B_REPAIR_MAX_TASKS: usize = 24;
pub const DEFAULT_H3_CPU_EVAL_WORKERS: usize = 8;
pub const DEFAULT_H3_SUBPROCESS_TIMEOUT_SECS: u64 = 15;
pub const DEFAULT_H3_RUSTC_COMPILE_TIMEOUT_SECS: u64 = 10;
pub const DEFAULT_H3_SANDBOX_MEM_MB: u64 = DEFAULT_H1_SANDBOX_MEM_MB;
pub const DEFAULT_H3_SEED: u64 = 20_261_129_803;
pub const DEFAULT_H3_PYTHON_BIN: &str = DEFAULT_H1_PYTHON_BIN;
pub const DEFAULT_H3_RUSTC_BIN: &str = DEFAULT_H1_RUSTC_BIN;

pub const ARM_H3A_QWEN3_8B: &str = "arm_h3a_qwen3_8b";
pub const ARM_H3A_INKLING_2_MINI: &str = "arm_h3a_inkling_2_mini";
pub const ARM_H3A_COMPILE_PRIORITY_ENSEMBLE: &str = "arm_h3a_compile_priority_ensemble";
pub const ARM_H3A_LIVE_CROSS_MODEL_DIFF_REPAIR: &str = "arm_h3a_live_cross_model_diff_repair";

pub const ARM_H3B_QWEN3_8B: &str = "arm_h3b_qwen3_8b";
pub const ARM_H3B_INKLING_NOTHINK: &str = "arm_h3b_inkling_nothink";
pub const ARM_H3B_INKLING_CAPPED_THINK: &str = "arm_h3b_inkling_capped_think";
pub const ARM_H3B_COMPILE_PRIORITY_ENSEMBLE: &str = "arm_h3b_compile_priority_ensemble";
pub const ARM_H3B_LIVE_CROSS_MODEL_COMPILER_REPAIR: &str =
    "arm_h3b_live_cross_model_compiler_repair";

const STAGE1_THINK_STOPS: &[&str] = &[
    "<|end_message|>",
    "<|content_text|>",
    "<|content_model_end_sampling|>",
];

static H3_SANDBOX_COUNTER: AtomicU64 = AtomicU64::new(0);

// ---------------------------------------------------------------------------
// Configuration, Default-Off Contract & Host-Leak Firewall
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardFrontierV3Config {
    pub enabled: bool,
    pub pre_gpu_only: bool,
    pub run_root: PathBuf,
    pub results_out: Option<PathBuf>,
    pub dataset_dir: PathBuf,
    pub manifest_path: PathBuf,
    pub qwen3_dir: Option<PathBuf>,
    pub llama_url: Option<String>,
    pub max_qwen3_layers: Option<usize>,
    pub require_cuda: bool,
    pub track_a_max_new_tokens: usize,
    pub track_b_max_new_tokens: usize,
    pub think_stage1_max_tokens: usize,
    pub think_stage2_max_tokens: usize,
    pub think_effort_level: String,
    pub inkling_parallel_slots: usize,
    pub qwen3_track_a_batch_size: usize,
    pub qwen3_track_b_batch_size: usize,
    pub diff_fuzz_probes: usize,
    pub track_a_repair_max_tasks: usize,
    pub track_b_repair_max_tasks: usize,
    pub cpu_eval_workers: usize,
    pub seed: u64,
    pub subprocess_timeout_secs: u64,
    pub rustc_compile_timeout_secs: u64,
    pub sandbox_mem_mb: u64,
    pub cumulative_gpu_cap_secs: f64,
    pub track_a_gpu_cap_secs: f64,
    pub python_bin: String,
    pub rustc_bin: String,
    pub rsilab_commit: String,
    pub qwen3_model_name: String,
    pub inkling_model_name: String,
}

impl Default for HardFrontierV3Config {
    fn default() -> Self {
        Self {
            enabled: false,
            pre_gpu_only: false,
            run_root: PathBuf::from(DEFAULT_H3_RUN_ROOT),
            results_out: None,
            dataset_dir: PathBuf::from(DEFAULT_H3_DATASET_DIR),
            manifest_path: PathBuf::from(DEFAULT_H3_MANIFEST_PATH),
            qwen3_dir: None,
            llama_url: None,
            max_qwen3_layers: None,
            require_cuda: true,
            track_a_max_new_tokens: DEFAULT_H3_TRACK_A_MAX_NEW_TOKENS,
            track_b_max_new_tokens: DEFAULT_H3_TRACK_B_MAX_NEW_TOKENS,
            think_stage1_max_tokens: DEFAULT_H3_THINK_STAGE1_MAX_TOKENS,
            think_stage2_max_tokens: DEFAULT_H3_THINK_STAGE2_MAX_TOKENS,
            think_effort_level: DEFAULT_H3_THINK_EFFORT_LEVEL.into(),
            inkling_parallel_slots: DEFAULT_H3_INKLING_PARALLEL_SLOTS,
            qwen3_track_a_batch_size: DEFAULT_H3_QWEN3_TRACK_A_BATCH_SIZE,
            qwen3_track_b_batch_size: DEFAULT_H3_QWEN3_TRACK_B_BATCH_SIZE,
            diff_fuzz_probes: DEFAULT_H3_DIFF_FUZZ_PROBES,
            track_a_repair_max_tasks: DEFAULT_H3_TRACK_A_REPAIR_MAX_TASKS,
            track_b_repair_max_tasks: DEFAULT_H3_TRACK_B_REPAIR_MAX_TASKS,
            cpu_eval_workers: DEFAULT_H3_CPU_EVAL_WORKERS,
            seed: DEFAULT_H3_SEED,
            subprocess_timeout_secs: DEFAULT_H3_SUBPROCESS_TIMEOUT_SECS,
            rustc_compile_timeout_secs: DEFAULT_H3_RUSTC_COMPILE_TIMEOUT_SECS,
            sandbox_mem_mb: DEFAULT_H3_SANDBOX_MEM_MB,
            cumulative_gpu_cap_secs: DEFAULT_H3_CUMULATIVE_GPU_CAP_SECS,
            track_a_gpu_cap_secs: DEFAULT_H3_TRACK_A_GPU_CAP_SECS,
            python_bin: DEFAULT_H3_PYTHON_BIN.into(),
            rustc_bin: DEFAULT_H3_RUSTC_BIN.into(),
            rsilab_commit: "unpinned".into(),
            qwen3_model_name: "Qwen/Qwen3-8B (BF16 safetensors)".into(),
            inkling_model_name: "Inkling-2-Mini-UD-Q4_K_M.gguf".into(),
        }
    }
}

pub fn disabled_report() -> Value {
    sort_json_value(&json!({
        "format": HARD_FRONTIER_V3_FORMAT,
        "status": "disabled_default_off",
        "enabled": false,
        "regime": "zero_gradient_cross_model_diff_repair",
        "alpha_spent": 0.0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "qwen3_calls": 0,
        "inkling_calls": 0,
        "ground_truth_peeking": false,
        "cross_arm_memoization": false,
        "prompt_caching_disabled": true,
        "tracks": {
            "h3_a_humaneval_plus_full164": "disabled",
            "h3_b_multifile_rust_swe_v2_32": "disabled"
        }
    }))
}

pub fn assert_no_h3_host_leaks(report: &Value) -> Result<()> {
    assert_no_h1_host_leaks(report)?;
    assert_no_h2_host_leaks(report)?;
    let serialized = serde_json::to_string(report)?;
    let forbidden_patterns = [
        concat!("192", ".", "168", "."),
        concat!("127", ".", "0", ".", "0", ".", "1"),
        concat!("http://", "10", "."),
        concat!("/ho", "me/"),
        concat!("/Us", "ers/"),
        concat!("/t", "mp/"),
        concat!("spark", "-"),
        concat!("asp", "en"),
        concat!("local", "host"),
    ];
    for forbidden in forbidden_patterns {
        if serialized.contains(forbidden) {
            bail!("Wave H3 report contains forbidden host-local path, hostname, or IP '{forbidden}'");
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Isolated Temp Sandbox Directory & Parallel CPU Worker Helper
// ---------------------------------------------------------------------------

struct H3TempSandboxDir {
    path: PathBuf,
}

impl H3TempSandboxDir {
    fn new(prefix: &str) -> Result<Self> {
        let seq = H3_SANDBOX_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("rsi_h3_{prefix}_{pid}_{seq}"));
        if path.exists() {
            let _ = fs::remove_dir_all(&path);
        }
        fs::create_dir_all(&path)
            .with_context(|| format!("create H3 sandbox dir {}", path.display()))?;
        Ok(Self { path })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for H3TempSandboxDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

#[cfg(feature = "cuda")]
fn normalize_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Deterministic indexed parallel map across CPU threads (preserves exact index order).
fn parallel_map_indexed<T, F>(n: usize, max_workers: usize, f: F) -> Result<Vec<T>>
where
    T: Send,
    F: Fn(usize) -> Result<T> + Sync,
{
    if n == 0 {
        return Ok(Vec::new());
    }
    let workers = max_workers.max(1).min(n);
    let next_idx = Mutex::new(0usize);
    let slots: Mutex<Vec<Option<Result<T>>>> = Mutex::new((0..n).map(|_| None).collect());

    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| loop {
                let idx = {
                    let mut g = next_idx.lock().expect("lock next_idx");
                    if *g >= n {
                        break;
                    }
                    let i = *g;
                    *g += 1;
                    i
                };
                let res = f(idx);
                let mut sg = slots.lock().expect("lock slots");
                sg[idx] = Some(res);
            });
        }
    });

    let mut out = Vec::with_capacity(n);
    for slot in slots.into_inner().expect("unwrap slots") {
        out.push(slot.ok_or_else(|| anyhow::anyhow!("missing parallel CPU worker slot"))??);
    }
    Ok(out)
}

#[cfg(feature = "cuda")]
fn format_qwen3_code_chat_prompt(user_msg: &str) -> String {
    format!(
        "<|im_start|>system\nYou are an expert systems and algorithms engineer. Output only clean, exact, self-contained code inside a single fenced code block.<|im_end|>\n\
         <|im_start|>user\n{user_msg}<|im_end|>\n\
         <|im_start|>assistant\n<think>\n\n</think>\n"
    )
}

#[cfg(feature = "cuda")]
fn paired_mcnemar_report(arm_a_name: &str, a: &[bool], arm_b_name: &str, b: &[bool]) -> Result<Value> {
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
    let stats = paired_mcnemar_exact(a_only, b_only)?;
    Ok(json!({
        "arm_a": arm_a_name,
        "arm_b": arm_b_name,
        "n": n,
        "arm_a_only": a_only,
        "arm_b_only": b_only,
        "both_pass": both_pass,
        "both_fail": both_fail,
        "net_delta": a_only as i64 - b_only as i64,
        "exact_mcnemar_one_sided_p": stats.p_one_sided,
        "exact_mcnemar_two_sided_p": stats.p_two_sided,
    }))
}

// ---------------------------------------------------------------------------
// Inkling-2-Mini HTTP Client: No-Think AND 2-Stage Hard-Capped Thinking
// (`cache_prompt = false`, `temperature = 0.0`, `top_k = 1`, `seed = 42`)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct H3InklingTelemetry {
    pub nothink_calls: usize,
    pub capped_think_calls: usize,
    pub stage1_calls: usize,
    pub stage2_calls: usize,
    pub stage1_hit_think_cap: usize,
    pub stage2_hit_code_cap: usize,
    pub empty_code_truncations: usize,
    pub stage1_generated_tokens: usize,
    pub stage2_generated_tokens: usize,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub prompt_ms: f64,
    pub decode_ms: f64,
    pub wall_ms: f64,
}

#[derive(Debug, Clone)]
pub struct H3CappedThinkOutput {
    pub thought_text: String,
    pub fenced_completion: String,
    pub stage1_tokens: usize,
    pub stage2_tokens: usize,
    pub stage1_hit_think_cap: bool,
    pub stage2_hit_code_cap: bool,
    pub empty_code_truncation: bool,
    pub wall_ms: f64,
}

/// Format Stage 1 bounded-thought native Inkling prompt (`effort_level = "0.1"`).
pub fn format_h3_stage1_think_prompt(user_msg: &str, effort_level: &str) -> String {
    format!(
        "<|message_system|><|content_text|>Thinking effort level: {effort_level}<|end_message|>\
         <|message_user|><|content_text|>{user_msg}<|end_message|>\
         <|message_model|><|content_thinking|>"
    )
}

/// Format Stage 2 forced-close + guaranteed ```rust code-fence prompt for Track H3-B SWE v2.
pub fn format_h3_stage2_rust_prompt(stage1_prompt: &str, thought: &str) -> String {
    let cleaned_thought = thought
        .split("<|end_message|>")
        .next()
        .unwrap_or(thought)
        .split("<|content_text|>")
        .next()
        .unwrap_or(thought)
        .split("<|content_model_end_sampling|>")
        .next()
        .unwrap_or(thought);
    format!(
        "{stage1_prompt}{cleaned_thought}<|end_message|><|message_model|><|content_text|>```rust\n"
    )
}

/// Reassemble a clean fenced Rust block from Stage-2 completion text after the ` ```rust\n ` prefix.
pub fn assemble_h3_stage2_rust_completion(stage2_body: &str) -> String {
    let body = stage2_body
        .split("```")
        .next()
        .unwrap_or(stage2_body)
        .split("<|end_message|>")
        .next()
        .unwrap_or(stage2_body)
        .split("<|content_model_end_sampling|>")
        .next()
        .unwrap_or(stage2_body)
        .trim();
    if body.is_empty() {
        String::new()
    } else {
        format!("```rust\n{body}\n```")
    }
}

#[cfg(feature = "cuda")]
pub trait H3InklingCompleter: Sync {
    fn complete_nothink(
        &self,
        user_msg: &str,
        max_tokens: usize,
        stops: &[&str],
    ) -> Result<LlmSolveOutput>;

    fn complete_capped_think_rust(
        &self,
        user_msg: &str,
        effort_level: &str,
        stage1_think_max_tokens: usize,
        stage2_code_max_tokens: usize,
        code_stops: &[&str],
    ) -> Result<H3CappedThinkOutput>;

    fn telemetry(&self) -> H3InklingTelemetry;
}

pub struct H3InklingHttpClient {
    host: String,
    port: u16,
    completion_path: String,
    timeout: Duration,
    stats: Mutex<H3InklingTelemetry>,
}

impl H3InklingHttpClient {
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
            stats: Mutex::new(H3InklingTelemetry::default()),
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

#[cfg(feature = "cuda")]
impl H3InklingCompleter for H3InklingHttpClient {
    fn complete_nothink(
        &self,
        user_msg: &str,
        max_tokens: usize,
        stops: &[&str],
    ) -> Result<LlmSolveOutput> {
        let formatted = format!(
            "<|message_system|><|content_text|>Thinking effort level: 0.0<|end_message|>\
             <|message_user|><|content_text|>{user_msg}<|end_message|>\
             <|message_model|><|content_text|>"
        );
        let mut all_stops: Vec<&str> = stops.to_vec();
        all_stops.push("<|end_message|>");
        all_stops.push("<|content_model_end_sampling|>");
        let payload = json!({
            "prompt": formatted,
            "n_predict": max_tokens,
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 1,
            "seed": 42,
            "cache_prompt": false,
            "stop": all_stops,
        });
        let (resp, wall_ms) = self.post_json(&payload)?;
        let content = resp["content"].as_str().unwrap_or("").to_string();
        let pt = resp["tokens_evaluated"]
            .as_u64()
            .or_else(|| resp["timings"]["prompt_n"].as_u64())
            .unwrap_or(0) as usize;
        let gt = resp["tokens_predicted"]
            .as_u64()
            .or_else(|| resp["timings"]["predicted_n"].as_u64())
            .unwrap_or(0) as usize;
        let pms = resp["timings"]["prompt_ms"].as_f64().unwrap_or(0.0);
        let dms = resp["timings"]["predicted_ms"].as_f64().unwrap_or(0.0);
        if let Ok(mut st) = self.stats.lock() {
            st.nothink_calls += 1;
            st.prompt_tokens += pt;
            st.generated_tokens += gt;
            st.prompt_ms += pms;
            st.decode_ms += dms;
            st.wall_ms += wall_ms;
        }
        Ok(LlmSolveOutput {
            parsed_answer: None,
            raw_completion: content,
            prompt_tokens: pt,
            generated_tokens: gt,
            wall_ms,
        })
    }

    fn complete_capped_think_rust(
        &self,
        user_msg: &str,
        effort_level: &str,
        stage1_think_max_tokens: usize,
        stage2_code_max_tokens: usize,
        code_stops: &[&str],
    ) -> Result<H3CappedThinkOutput> {
        // Stage 1: Hard-capped native thinking (`<= stage1_think_max_tokens`)
        let s1_prompt = format_h3_stage1_think_prompt(user_msg, effort_level);
        let s1_payload = json!({
            "prompt": s1_prompt,
            "n_predict": stage1_think_max_tokens,
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 1,
            "seed": 42,
            "cache_prompt": false,
            "stop": STAGE1_THINK_STOPS,
        });
        let (v1, w1_ms) = self.post_json(&s1_payload)?;
        let thought = v1["content"].as_str().unwrap_or("").to_string();
        let s1_stop_type = v1["stop_type"].as_str().unwrap_or("");
        let pt1 = v1["tokens_evaluated"]
            .as_u64()
            .or_else(|| v1["timings"]["prompt_n"].as_u64())
            .unwrap_or(0) as usize;
        let gt1 = v1["tokens_predicted"]
            .as_u64()
            .or_else(|| v1["timings"]["predicted_n"].as_u64())
            .unwrap_or(0) as usize;
        let pms1 = v1["timings"]["prompt_ms"].as_f64().unwrap_or(0.0);
        let dms1 = v1["timings"]["predicted_ms"].as_f64().unwrap_or(0.0);
        let s1_hit_cap = s1_stop_type == "limit" || gt1 >= stage1_think_max_tokens;

        // Stage 2: Forced close tag -> guaranteed ```rust module emission (`<= stage2_code_max_tokens`)
        let s2_prompt = format_h3_stage2_rust_prompt(&s1_prompt, &thought);
        let mut s2_stops: Vec<&str> = vec!["```", "<|end_message|>", "<|content_model_end_sampling|>"];
        s2_stops.extend_from_slice(code_stops);
        let s2_payload = json!({
            "prompt": s2_prompt,
            "n_predict": stage2_code_max_tokens,
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 1,
            "seed": 42,
            "cache_prompt": false,
            "stop": s2_stops,
        });
        let (v2, w2_ms) = self.post_json(&s2_payload)?;
        let raw_body = v2["content"].as_str().unwrap_or("").to_string();
        let s2_stop_type = v2["stop_type"].as_str().unwrap_or("");
        let pt2 = v2["tokens_evaluated"]
            .as_u64()
            .or_else(|| v2["timings"]["prompt_n"].as_u64())
            .unwrap_or(0) as usize;
        let gt2 = v2["tokens_predicted"]
            .as_u64()
            .or_else(|| v2["timings"]["predicted_n"].as_u64())
            .unwrap_or(0) as usize;
        let pms2 = v2["timings"]["prompt_ms"].as_f64().unwrap_or(0.0);
        let dms2 = v2["timings"]["predicted_ms"].as_f64().unwrap_or(0.0);
        let s2_hit_cap = s2_stop_type == "limit" || gt2 >= stage2_code_max_tokens;

        let fenced = assemble_h3_stage2_rust_completion(&raw_body);
        let empty_code_truncation = fenced.trim().is_empty();
        let total_wall_ms = w1_ms + w2_ms;

        if let Ok(mut st) = self.stats.lock() {
            st.capped_think_calls += 1;
            st.stage1_calls += 1;
            st.stage2_calls += 1;
            if s1_hit_cap {
                st.stage1_hit_think_cap += 1;
            }
            if s2_hit_cap {
                st.stage2_hit_code_cap += 1;
            }
            if empty_code_truncation {
                st.empty_code_truncations += 1;
            }
            st.stage1_generated_tokens += gt1;
            st.stage2_generated_tokens += gt2;
            st.prompt_tokens += pt1 + pt2;
            st.generated_tokens += gt1 + gt2;
            st.prompt_ms += pms1 + pms2;
            st.decode_ms += dms1 + dms2;
            st.wall_ms += total_wall_ms;
        }

        Ok(H3CappedThinkOutput {
            thought_text: thought,
            fenced_completion: fenced,
            stage1_tokens: gt1,
            stage2_tokens: gt2,
            stage1_hit_think_cap: s1_hit_cap,
            stage2_hit_code_cap: s2_hit_cap,
            empty_code_truncation,
            wall_ms: total_wall_ms,
        })
    }

    fn telemetry(&self) -> H3InklingTelemetry {
        self.stats.lock().map(|g| g.clone()).unwrap_or_default()
    }
}

#[cfg(feature = "cuda")]
fn run_inkling_nothink_parallel<C: H3InklingCompleter>(
    client: &C,
    prompts: &[String],
    max_tokens: usize,
    stops: &[&str],
    max_workers: usize,
) -> Result<Vec<LlmSolveOutput>> {
    parallel_map_indexed(prompts.len(), max_workers, |idx| {
        client.complete_nothink(&prompts[idx], max_tokens, stops)
    })
}

#[cfg(feature = "cuda")]
fn run_inkling_capped_think_parallel<C: H3InklingCompleter>(
    client: &C,
    prompts: &[String],
    effort_level: &str,
    stage1_think_max_tokens: usize,
    stage2_code_max_tokens: usize,
    code_stops: &[&str],
    max_workers: usize,
) -> Result<Vec<H3CappedThinkOutput>> {
    parallel_map_indexed(prompts.len(), max_workers, |idx| {
        client.complete_capped_think_rust(
            &prompts[idx],
            effort_level,
            stage1_think_max_tokens,
            stage2_code_max_tokens,
            code_stops,
        )
    })
}

// ---------------------------------------------------------------------------
// Track H3-A: Float-Aware Zero-Hidden-Test Python Differential Fuzzer (`164` tasks)
// ---------------------------------------------------------------------------

/// Zero-hidden-test Python public-doctest + signature/type-guided & randomized differential fuzzer
/// upgraded for full `164`-task `HumanEval+` (adds safe float-tolerance comparison for float-valued
/// docstring examples & differential probes; ZERO hidden test cases or canonical solutions!).
const H3A_PYTHON_DIFF_FUZZ_SCRIPT: &str = r##"
import ast, copy, json, math, os, random, re, resource, signal, socket, subprocess, sys, urllib.request, http.client

class _ProbeTimeout(Exception):
    pass

def _probe_alarm_handler(signum, frame):
    raise _ProbeTimeout("probe_timeout")

def _call_with_timeout(fn, args, secs=0.15):
    old = signal.signal(signal.SIGALRM, _probe_alarm_handler)
    signal.setitimer(signal.ITIMER_REAL, secs)
    try:
        return ("ok", fn(*copy.deepcopy(args)))
    except _ProbeTimeout:
        return ("err", "Timeout")
    except Exception as e:
        return ("err", type(e).__name__)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, old)

def _blocked(*args, **kwargs):
    raise PermissionError("network and subprocess execution disabled in H3 sandbox")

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

def _values_match(a, b, tol=1e-4):
    if type(a) is bool or type(b) is bool:
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if isinstance(a, float) or isinstance(b, float):
            if math.isnan(a) or math.isnan(b) or math.isinf(a) or math.isinf(b):
                return False
            return abs(float(a) - float(b)) <= tol
        return a == b
    if type(a) is list and type(b) is list:
        return len(a) == len(b) and all(_values_match(x, y, tol) for x, y in zip(a, b))
    if type(a) is tuple and type(b) is tuple:
        return len(a) == len(b) and all(_values_match(x, y, tol) for x, y in zip(a, b))
    if type(a) is dict and type(b) is dict:
        if set(a.keys()) != set(b.keys()):
            return False
        return all(_values_match(a[k], b[k], tol) for k in a)
    return type(a) is type(b) and a == b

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
            try:
                node = ast.parse(expr, mode="eval").body
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == entry_point:
                    args = [ast.literal_eval(a) for a in node.args]
                    # Skip famous upstream OpenAI HumanEval/47 docstring typo (true median is 8.0, docstring says 15.0)
                    if entry_point == "median" and args == [[-10, 4, 6, 1000, 10, 20]] and exp_val == 15.0:
                        exp_val = None
                    examples.append((args, exp_val, expr))
            except Exception:
                pass
        elif f"{entry_point}(" in s:
            for sep in ("==", "=>", "->"):
                if sep in s:
                    m = re.search(rf"({re.escape(entry_point)}\([^)]*\))\s*{re.escape(sep)}\s*(.+)", s)
                    if m:
                        try:
                            call_node = ast.parse(m.group(1), mode="eval").body
                            rhs = m.group(2).split("#")[0].strip().rstrip(",;.")
                            exp_val = ast.literal_eval(rhs)
                            if isinstance(call_node, ast.Call):
                                args = [ast.literal_eval(a) for a in call_node.args]
                                examples.append((args, exp_val, m.group(1)))
                                break
                        except Exception:
                            pass
    return examples

def _mutate_arg(val, step, rng):
    if type(val) is bool:
        return not val if step % 2 == 0 else val
    if type(val) is int:
        edge = [0, 1, 2, -1, 3, -2, 5, 7, 11, -3, 13]
        if step < len(edge):
            return edge[step]
        return val + rng.randint(-8, 8)
    if type(val) is float:
        edge = [0.0, 1.0, -1.0, 0.5, -0.5, 2.5, -0.25]
        if step < len(edge):
            return edge[step]
        return round(val + rng.uniform(-3.0, 3.0), 3)
    if type(val) is str:
        if step == 0:
            return ""
        if step == 1:
            return val[::-1]
        if step == 2:
            return val.swapcase()
        if step == 3:
            return val + " " + val
        if step == 4:
            return "a"
        if step == 5:
            return "  " + val + "  "
        if step == 6:
            return val[: max(1, len(val) // 2)]
        pool = ["abc", "ABC", "a1b2", "()", "((()))", "1 2 3", "racecar", "xyxy"]
        return pool[step % len(pool)]
    if type(val) is list:
        if step == 0:
            return []
        if step == 1:
            return list(reversed(val))
        if step == 2 and val:
            return [val[0]]
        if step == 3 and val:
            return val + [val[0]]
        if step == 4 and val and all(type(x) is int for x in val):
            return [0, -1, 1, 0, -2, 2]
        if step == 5 and val and all(type(x) is int for x in val):
            return [val[0]] * max(2, min(4, len(val)))
        return [_mutate_arg(x, step + idx, rng) for idx, x in enumerate(val[:6])]
    if type(val) is tuple:
        return tuple(_mutate_arg(x, step, rng) for x in val)
    if type(val) is dict:
        if step == 0:
            return {}
        return dict(val)
    return val

def _probe_for_annotation(ann_str, name, step):
    low = (ann_str or "").lower()
    nlow = (name or "").lower()
    if "list[str" in low or "list[string" in low:
        cands = [[], ["a"], ["a", "bb", ""], ["abc", "ab", "a"], ["X", "x", "Y"]]
        return cands[step % len(cands)]
    if "list[float" in low:
        cands = [[], [0.0], [-1.5, 0.0, 1.5], [1.1, 1.2, 2.5], [3.0, 3.0]]
        return cands[step % len(cands)]
    if "list[int" in low or "list" in low or "arr" in nlow or "nums" in nlow or "lst" in nlow:
        cands = [[], [0], [1], [-1, 0, 1], [3, 1, 2, 1], [-5, -2, -5], [2, 4, 6, 8], [1, 2, 3, 4, 5]]
        return cands[step % len(cands)]
    if "dict" in low:
        cands = [{}, {"a": 1}, {"a": 1, "B": 2}, {"x": "y"}]
        return cands[step % len(cands)]
    if "bool" in low:
        return (step % 2) == 0
    if "float" in low:
        cands = [0.0, 1.0, -1.0, 0.5, 2.75, -3.25]
        return cands[step % len(cands)]
    if "str" in low or "txt" in nlow or "text" in nlow or "string" in nlow or "word" in nlow or nlow == "s":
        cands = ["", "a", "abc", "AbC 123", "  hello   world  ", "(()())", "0101", "racecar"]
        return cands[step % len(cands)]
    cands = [0, 1, -1, 2, 3, 5, 10, -7, 16, 25]
    return cands[step % len(cands)]

def _synthesize_signature_probes(prompt, entry_point, num_probes):
    try:
        tree = ast.parse(prompt + "\n    pass\n")
    except Exception:
        return []
    fn_node = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == entry_point:
            fn_node = node
            break
    if fn_node is None:
        return []
    params = []
    for arg in fn_node.args.args:
        ann = ast.unparse(arg.annotation) if arg.annotation is not None and hasattr(ast, "unparse") else ""
        params.append((arg.arg, ann))
    if not params:
        return []
    probes = []
    seen = set()
    for step in range(num_probes * 2):
        if len(probes) >= num_probes:
            break
        args = [_probe_for_annotation(ann, name, step + i) for i, (name, ann) in enumerate(params)]
        key = repr(args)
        if key not in seen:
            seen.add(key)
            probes.append(args)
    return probes

def _synthesize_probes(prompt, entry_point, examples, num_probes):
    rng = random.Random(20261129)
    probes = []
    seen = set()
    for args, _, _ in examples:
        key = repr(args)
        if key not in seen:
            seen.add(key)
            probes.append(args)
    if examples:
        for step in range(num_probes * 3):
            if len(probes) >= num_probes:
                break
            base_args = examples[step % len(examples)][0]
            mut = [_mutate_arg(a, step, rng) for a in base_args]
            key = repr(mut)
            if key not in seen:
                seen.add(key)
                probes.append(mut)
    if len(probes) < num_probes:
        for args in _synthesize_signature_probes(prompt, entry_point, num_probes):
            if len(probes) >= num_probes:
                break
            key = repr(args)
            if key not in seen:
                seen.add(key)
                probes.append(args)
    return probes[:num_probes]

def _load_fn(code, entry_point):
    ns = {}
    try:
        exec(compile(code, "<cand>", "exec"), ns)
    except Exception as e:
        return None, f"{type(e).__name__}: {str(e)[:120]}"
    fn = ns.get(entry_point)
    if not callable(fn):
        return None, f"missing_entry_point:{entry_point}"
    return fn, None

def _run_public(fn, load_err, examples):
    if fn is None:
        return False, load_err or "load_failed"
    for args, exp, expr in examples:
        if exp is None:
            continue
        status, val = _call_with_timeout(fn, args, 0.30)
        if status != "ok":
            return False, f"public_example_exception: {expr} => {val}"
        if not _values_match(val, exp, tol=1e-4):
            return False, f"public_example_failed: {expr} => got {repr(val)[:100]}, expected {repr(exp)[:100]}"
    return True, None

def main():
    payload = json.loads(sys.stdin.read())
    _apply_sandbox(payload["mem_mb"], payload["cpu_secs"])
    prompt = payload["official_prompt"]
    entry_point = payload["entry_point"]
    num_probes = int(payload["num_probes"])

    examples = _parse_public_examples(prompt, entry_point)
    fn_a, err_a = _load_fn(payload["cand_a"], entry_point)
    fn_b, err_b = (_load_fn(payload["cand_b"], entry_point) if payload.get("cand_b") is not None else (None, None))

    a_syntax_ok = fn_a is not None
    b_syntax_ok = fn_b is not None
    a_public_ok, a_fail = _run_public(fn_a, err_a, examples)
    b_public_ok, b_fail = _run_public(fn_b, err_b, examples) if payload.get("cand_b") is not None else (False, None)

    probes = _synthesize_probes(prompt, entry_point, examples, num_probes)
    agreed_all = a_syntax_ok and b_syntax_ok
    first_disagreement = None
    tested = 0

    if fn_a is not None and fn_b is not None:
        for args in probes:
            tested += 1
            out_a = _call_with_timeout(fn_a, args, 0.15)
            out_b = _call_with_timeout(fn_b, args, 0.15)
            same = (out_a[0] == out_b[0]) and (
                (out_a[0] == "err" and out_a[1] == out_b[1])
                or (out_a[0] == "ok" and _values_match(out_a[1], out_b[1], tol=1e-6))
            )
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
        "a_public_failure": a_fail,
        "b_public_failure": b_fail,
        "public_checks_found": sum(1 for _, exp, _ in examples if exp is not None),
        "probes_tested": tested,
        "agreed_all": agreed_all,
        "first_disagreement": first_disagreement,
    }))

if __name__ == "__main__":
    main()
"##;

#[allow(clippy::too_many_arguments)]
pub fn run_h3a_zero_hidden_diff_fuzz(
    official_prompt: &str,
    entry_point: &str,
    cand_a: &str,
    cand_b: Option<&str>,
    num_probes: usize,
    python_bin: &str,
    timeout: Duration,
    mem_mb: u64,
) -> Result<H2ADiffFuzzResult> {
    let sandbox = H3TempSandboxDir::new("h3a_fuzz")?;
    let payload = json!({
        "official_prompt": official_prompt,
        "entry_point": entry_point,
        "cand_a": cand_a,
        "cand_b": cand_b,
        "num_probes": num_probes,
        "mem_mb": mem_mb,
        "cpu_secs": timeout.as_secs().max(1),
    });
    let bytes = serde_json::to_vec(&payload)?;
    let res = run_sandboxed_process(
        python_bin,
        &["-I", "-c", H3A_PYTHON_DIFF_FUZZ_SCRIPT],
        sandbox.path(),
        Some(&bytes),
        timeout,
        None,
    )?;
    if res.timed_out {
        return Ok(H2ADiffFuzzResult {
            a_syntax_ok: false,
            b_syntax_ok: false,
            a_public_ok: false,
            b_public_ok: false,
            a_public_failure: Some("timeout".into()),
            b_public_failure: Some("timeout".into()),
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
    let parsed: Result<Value, _> = serde_json::from_str(last_line);
    match parsed {
        Ok(v) => {
            let first_disagreement = v
                .get("first_disagreement")
                .and_then(|d| serde_json::from_value::<Option<H1ADiffDisagreement>>(d.clone()).ok())
                .flatten();
            Ok(H2ADiffFuzzResult {
                a_syntax_ok: v["a_syntax_ok"].as_bool().unwrap_or(false),
                b_syntax_ok: v["b_syntax_ok"].as_bool().unwrap_or(false),
                a_public_ok: v["a_public_ok"].as_bool().unwrap_or(false),
                b_public_ok: v["b_public_ok"].as_bool().unwrap_or(false),
                a_public_failure: v["a_public_failure"].as_str().map(str::to_string),
                b_public_failure: v["b_public_failure"].as_str().map(str::to_string),
                public_checks_found: v["public_checks_found"].as_u64().unwrap_or(0) as usize,
                probes_tested: v["probes_tested"].as_u64().unwrap_or(0) as usize,
                agreed_all: v["agreed_all"].as_bool().unwrap_or(false),
                first_disagreement,
                timed_out: false,
            })
        }
        Err(_) => Ok(H2ADiffFuzzResult {
            a_syntax_ok: false,
            b_syntax_ok: false,
            a_public_ok: false,
            b_public_ok: false,
            a_public_failure: Some("fuzzer_parse_error".into()),
            b_public_failure: Some("fuzzer_parse_error".into()),
            public_checks_found: 0,
            probes_tested: 0,
            agreed_all: false,
            first_disagreement: None,
            timed_out: false,
        }),
    }
}

// ---------------------------------------------------------------------------
// Track H3-A: Full-164 HumanEval+ Sandboxed Python Evaluator
// ---------------------------------------------------------------------------

const H3A_PYTHON_EVAL_SCRIPT: &str = r#"
import copy, hashlib, json, math, os, pickle, resource, socket, subprocess, sys, urllib.request, http.client

def _blocked(*args, **kwargs):
    raise PermissionError("network and subprocess execution disabled in H3 sandbox")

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
        if not isinstance(val, (int, float)) or type(val) is bool or math.isnan(val) or math.isinf(val):
            return False
        tol = max(atol, 1e-4)
        poly_fn = ns.get("poly")
        if callable(poly_fn):
            try:
                if abs(poly_fn(inp[0], val)) <= tol:
                    return True
                if poly_fn(inp[0], val - tol) * poly_fn(inp[0], val + tol) <= 0.0:
                    return True
            except Exception:
                pass
        if expected_float is not None and abs(float(val) - float(expected_float)) <= tol:
            return True
        return False
    if atol > 0.0 and expected_float is not None:
        if not isinstance(val, (int, float)) or type(val) is bool or math.isnan(val) or math.isinf(val):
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

pub fn eval_h3a_candidate_python(
    task: &HumanEvalPlusTask,
    candidate_code: &str,
    python_bin: &str,
    timeout: Duration,
    mem_mb: u64,
) -> Result<H1AEvalVerdict> {
    let sandbox = H3TempSandboxDir::new("h3a_eval")?;
    let payload = json!({
        "task_row_json": task.raw_row_json,
        "candidate_code": candidate_code,
        "mem_mb": mem_mb,
        "cpu_secs": timeout.as_secs().max(1),
    });
    let payload_bytes = serde_json::to_vec(&payload)?;
    let res = run_sandboxed_process(
        python_bin,
        &["-I", "-c", H3A_PYTHON_EVAL_SCRIPT],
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

// ---------------------------------------------------------------------------
// Zero-Hidden-Test Arbitration Helpers (Pure & Deterministic)
// ---------------------------------------------------------------------------

/// Track H3-A zero-hidden-test ensemble arbitration (`Inkling`-priority tie-break).
pub fn build_h3a_compile_priority_ensemble(
    ink_a: &[String],
    qwen_a: &[String],
    fuzz: &[H2ADiffFuzzResult],
) -> (Vec<String>, usize) {
    let mut out = Vec::with_capacity(ink_a.len());
    let mut picked_qwen = 0usize;
    for i in 0..ink_a.len() {
        let f = &fuzz[i];
        // cand_a = ink, cand_b = qwen
        let pick_qwen = if f.a_syntax_ok && f.a_public_ok {
            false
        } else if f.b_syntax_ok && f.b_public_ok {
            true
        } else if f.a_syntax_ok {
            false
        } else {
            f.b_syntax_ok
        };
        if pick_qwen {
            picked_qwen += 1;
            out.push(qwen_a[i].clone());
        } else {
            out.push(ink_a[i].clone());
        }
    }
    (out, picked_qwen)
}

/// Select the best zero-hidden-test SWE candidate from an ordered priority list
/// `(label, code, compile_check)`: prefers first candidate with
/// `passed_public_gate() && changed_from_buggy`, else first with `passed_public_gate()`,
/// else index 0.
pub fn select_best_h3b_candidate<'a>(
    cands: &[(&'static str, &'a str, &'a H2CCompileCheck)],
) -> (&'static str, String, H2CCompileCheck) {
    if let Some((lbl, code, chk)) = cands
        .iter()
        .find(|(_, _, c)| c.passed_public_gate() && c.changed_from_buggy)
    {
        return (*lbl, (*code).to_string(), (*chk).clone());
    }
    if let Some((lbl, code, chk)) = cands.iter().find(|(_, _, c)| c.passed_public_gate()) {
        return (*lbl, (*code).to_string(), (*chk).clone());
    }
    let (lbl, code, chk) = cands[0];
    (lbl, code.to_string(), chk.clone())
}

// ---------------------------------------------------------------------------
// Pre-GPU Verification Gate (Mandatory Before Launching Any GPU Job!)
// ---------------------------------------------------------------------------

pub fn run_pre_gpu_verification(cfg: &HardFrontierV3Config) -> Result<Value> {
    let t0 = Instant::now();
    let timeout = Duration::from_secs(cfg.subprocess_timeout_secs.clamp(1, 30));
    let compile_timeout = Duration::from_secs(cfg.rustc_compile_timeout_secs.clamp(1, 15));
    let workers = cfg.cpu_eval_workers.clamp(1, 16);

    // 1. Verify default-off contract
    let dis = disabled_report();
    if dis["enabled"].as_bool() != Some(false)
        || dis["alpha_spent"].as_f64() != Some(0.0)
        || dis["teacher_calls"].as_u64() != Some(0)
        || dis["optimizer_updates"].as_u64() != Some(0)
        || dis["cross_arm_memoization"].as_bool() != Some(false)
    {
        bail!("Wave H3 disabled_report invariant failed");
    }

    // 2. Track H3-A: Load ALL 164 HumanEval+ tasks & verify SHA-256 + canonical base/plus + fuzzer
    let (manifest, manifest_sha256, h3a_tasks) =
        load_h1a_tasks(&cfg.dataset_dir, &cfg.manifest_path, true)?;
    if h3a_tasks.len() != 164 {
        bail!("expected 164 HumanEval+ tasks, got {}", h3a_tasks.len());
    }
    let total_base_tests: usize = h3a_tasks.iter().map(|t| t.base_expected_digests.len()).sum();
    let total_plus_tests: usize = h3a_tasks.iter().map(|t| t.plus_expected_digests.len()).sum();

    let h3a_canonical_checks = parallel_map_indexed(h3a_tasks.len(), workers, |i| {
        let t = &h3a_tasks[i];
        let canonical = format!("{}{}\n", t.prompt, t.canonical_solution);
        let ev = eval_h3a_candidate_python(
            t,
            &canonical,
            &cfg.python_bin,
            timeout,
            cfg.sandbox_mem_mb,
        )?;
        let fuzz = run_h3a_zero_hidden_diff_fuzz(
            &t.prompt,
            &t.entry_point,
            &canonical,
            Some(&canonical),
            cfg.diff_fuzz_probes.min(6),
            &cfg.python_bin,
            timeout,
            cfg.sandbox_mem_mb,
        )?;
        Ok((t.task_id.clone(), ev, fuzz))
    })?;

    let mut h3a_canon_base_pass = 0usize;
    let mut h3a_canon_plus_pass = 0usize;
    let mut h3a_canon_fuzz_pass = 0usize;
    let mut h3a_failures = Vec::new();
    for (tid, ev, fuzz) in &h3a_canonical_checks {
        if ev.base_passed {
            h3a_canon_base_pass += 1;
        }
        if ev.passed_all {
            h3a_canon_plus_pass += 1;
        } else {
            h3a_failures.push(format!("eval:{tid}:{:?}", ev.error_kind));
        }
        if fuzz.a_syntax_ok && fuzz.a_public_ok && fuzz.agreed_all {
            h3a_canon_fuzz_pass += 1;
        } else {
            h3a_failures.push(format!("fuzz:{tid}:{:?}", fuzz.a_public_failure));
        }
    }
    if h3a_canon_plus_pass != 164 || h3a_canon_fuzz_pass != 164 {
        bail!(
            "Track H3-A pre-GPU canonical verification failed (base={h3a_canon_base_pass}/164, plus={h3a_canon_plus_pass}/164, fuzz={h3a_canon_fuzz_pass}/164): {:?}",
            &h3a_failures[..h3a_failures.len().min(8)]
        );
    }

    // 3. Track H3-B: Load ALL 32 Multi-File Rust SWE v2 crates & verify 0/32 buggy, 32/32 golden!
    let h3b_tasks = build_h3b_all_32_tasks();
    if h3b_tasks.len() != 32 {
        bail!("expected 32 Multi-File Rust SWE v2 crates, got {}", h3b_tasks.len());
    }
    let unique_ids: BTreeSet<&str> = h3b_tasks.iter().map(|t| t.task_id.as_str()).collect();
    if unique_ids.len() != 32 {
        bail!("duplicate task_id detected in Track H3-B 32-crate suite");
    }

    let h3b_checks = parallel_map_indexed(h3b_tasks.len(), workers, |i| {
        let t = &h3b_tasks[i];
        let buggy_v = eval_h1c_candidate_rust(
            t,
            &t.buggy_target_source,
            &cfg.rustc_bin,
            compile_timeout,
            timeout,
            cfg.sandbox_mem_mb,
        )?;
        let golden_v = eval_h1c_candidate_rust(
            t,
            &t.golden_target_source,
            &cfg.rustc_bin,
            compile_timeout,
            timeout,
            cfg.sandbox_mem_mb,
        )?;
        let gate_v =
            check_h2c_public_compile_gate(t, &t.golden_target_source, &cfg.rustc_bin, compile_timeout)?;
        Ok((t.task_id.clone(), buggy_v, golden_v, gate_v))
    })?;

    let mut buggy_compiled = 0usize;
    let mut buggy_passed = 0usize;
    let mut golden_compiled = 0usize;
    let mut golden_passed = 0usize;
    let mut golden_gate_ok = 0usize;
    let mut h3b_failures = Vec::new();
    for (tid, bv, gv, gate) in &h3b_checks {
        if bv.compiled {
            buggy_compiled += 1;
        } else {
            h3b_failures.push(format!("buggy_compile:{tid}:{:?}", bv.error_kind));
        }
        if bv.passed {
            buggy_passed += 1;
            h3b_failures.push(format!("buggy_unexpected_pass:{tid}"));
        }
        if gv.compiled {
            golden_compiled += 1;
        }
        if gv.passed {
            golden_passed += 1;
        } else {
            h3b_failures.push(format!("golden_fail:{tid}:{:?}", gv.error_kind));
        }
        if gate.passed_public_gate() && gate.changed_from_buggy {
            golden_gate_ok += 1;
        } else {
            h3b_failures.push(format!("golden_gate:{tid}:{:?}", gate.error_diag));
        }
    }
    if buggy_compiled != 32
        || buggy_passed != 0
        || golden_compiled != 32
        || golden_passed != 32
        || golden_gate_ok != 32
    {
        bail!(
            "Track H3-B pre-GPU SWE v2 gate failed (buggy_compiled={buggy_compiled}/32, buggy_passed={buggy_passed}/32, golden_passed={golden_passed}/32, golden_gate={golden_gate_ok}/32): {:?}",
            &h3b_failures[..h3b_failures.len().min(10)]
        );
    }

    let report = sort_json_value(&json!({
        "format": HARD_FRONTIER_V3_FORMAT,
        "mode": "pre_gpu_verification",
        "status": "PRE_GPU_PASS",
        "enabled": true,
        "pre_gpu_only": true,
        "regime": "zero_gradient_cross_model_diff_repair",
        "alpha_spent": 0.0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "qwen3_calls": 0,
        "inkling_calls": 0,
        "ground_truth_peeking": false,
        "cross_arm_memoization": false,
        "prompt_caching_disabled": true,
        "rsilab_commit": cfg.rsilab_commit,
        "cumulative_gpu_cap_secs": cfg.cumulative_gpu_cap_secs,
        "binding_dev_gpu_hard_cap_secs": DEFAULT_H3_DEV_GPU_HARD_CAP_SECS,
        "track_h3_a_pre_gpu": {
            "source_repo": manifest.source_repo,
            "release_tag": manifest.release_tag,
            "archive_sha256": manifest.archive_sha256,
            "full164_jsonl_sha256": manifest.full164_jsonl_sha256,
            "manifest_sha256": manifest_sha256,
            "tasks_total": h3a_tasks.len(),
            "total_base_tests": total_base_tests,
            "total_plus_tests": total_plus_tests,
            "total_adversarial_tests": total_base_tests + total_plus_tests,
            "canonical_base_passed": h3a_canon_base_pass,
            "canonical_plus_passed": h3a_canon_plus_pass,
            "canonical_fuzzer_passed": h3a_canon_fuzz_pass,
        },
        "track_h3_b_pre_gpu": {
            "tasks_total": h3b_tasks.len(),
            "h1_carryover_tasks": 16,
            "new_h3b_tasks": 16,
            "buggy_baselines_compiled": buggy_compiled,
            "buggy_baselines_passed": buggy_passed,
            "golden_patches_compiled": golden_compiled,
            "golden_patches_passed": golden_passed,
            "golden_public_compile_gate_passed": golden_gate_ok,
        },
        "total_wall_secs": t0.elapsed().as_secs_f64(),
    }));
    assert_no_h3_host_leaks(&report)?;
    Ok(report)
}

// ---------------------------------------------------------------------------
// Top-Level Entrypoint & Live Multi-Spark GPU Orchestrator
// ---------------------------------------------------------------------------

pub fn run_hard_frontier_v3(cfg: &HardFrontierV3Config) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    if cfg.cumulative_gpu_cap_secs > DEFAULT_H3_DEV_GPU_HARD_CAP_SECS {
        bail!(
            "cumulative_gpu_cap_secs ({}) exceeds binding dev GPU hard cap ({})",
            cfg.cumulative_gpu_cap_secs,
            DEFAULT_H3_DEV_GPU_HARD_CAP_SECS
        );
    }
    if cfg.pre_gpu_only {
        return run_pre_gpu_verification(cfg);
    }

    #[cfg(not(feature = "cuda"))]
    {
        bail!("live GPU Wave H3 execution requires building rsi-runner with `--features cuda` (or pass `--pre-gpu-only`)");
    }

    #[cfg(feature = "cuda")]
    {
        run_hard_frontier_v3_live_gpu(cfg)
    }
}

#[cfg(feature = "cuda")]
fn run_hard_frontier_v3_live_gpu(cfg: &HardFrontierV3Config) -> Result<Value> {
    use crate::hard_frontier_bench::assert_writable_h1_path;

    let t0 = Instant::now();
    let timeout = Duration::from_secs(cfg.subprocess_timeout_secs.clamp(1, 30));
    let compile_timeout = Duration::from_secs(cfg.rustc_compile_timeout_secs.clamp(1, 15));
    let workers = cfg.cpu_eval_workers.clamp(1, 16);

    assert_writable_h1_path(&cfg.run_root, "run_root")?;
    if let Some(ref out_p) = cfg.results_out {
        assert_writable_h1_path(out_p, "results_out")?;
    }

    let qwen3_dir = cfg
        .qwen3_dir
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("--qwen3-dir is required for live GPU Wave H3 run"))?;
    let llama_url = cfg
        .llama_url
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("--llama-url is required for live GPU Wave H3 run"))?;

    // 1. Load Track H3-A (`164` official HumanEval+) and Track H3-B (`32` Multi-File Rust SWE v2)
    let (manifest, manifest_sha256, h3a_tasks) =
        load_h1a_tasks(&cfg.dataset_dir, &cfg.manifest_path, true)?;
    let hard48_ids: BTreeSet<String> = {
        let raw_manifest: Value = serde_json::from_str(&fs::read_to_string(&cfg.manifest_path)?)?;
        raw_manifest["hard48_tasks"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|x| x["task_id"].as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default()
    };
    let h3b_tasks = build_h3b_all_32_tasks();
    let n_a = h3a_tasks.len();
    let n_b = h3b_tasks.len();
    let total_base_tests: usize = h3a_tasks.iter().map(|t| t.base_expected_digests.len()).sum();
    let total_plus_tests: usize = h3a_tasks.iter().map(|t| t.plus_expected_digests.len()).sum();

    // Strictly `&str`-only prompts (ZERO hidden test leaks!)
    let h3a_prompts: Vec<String> = h3a_tasks
        .iter()
        .map(|t| build_h1a_python_prompt(&t.prompt))
        .collect();
    let h3b_prompts: Vec<String> = h3b_tasks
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

    let stops = ["<|im_end|>", "\n\nUser:"];
    let mut spark_qwen3_active_secs = 0.0_f64;
    let mut spark_inkling_active_secs = 0.0_f64;

    // 2. Connect Inkling HTTP client + load Qwen3-8B BF16 on local CUDA GPU
    let inkling = H3InklingHttpClient::from_url(llama_url)?;
    let t_qload = Instant::now();
    let mut qwen3 = Qwen3LiveBatchClient::load(
        qwen3_dir,
        cfg.max_qwen3_layers,
        cfg.require_cuda,
        cfg.track_b_max_new_tokens.max(cfg.track_a_max_new_tokens),
        cfg.qwen3_track_a_batch_size,
    )?;
    let qwen3_load_secs = t_qload.elapsed().as_secs_f64();
    spark_qwen3_active_secs += qwen3_load_secs;
    let qwen3_device = qwen3.device_name();

    // =========================================================================
    // TRACK H3-A: Full Official 164-Task HumanEval+ (Parallel Round-0 + Diff Repair)
    // =========================================================================
    let h3a_qwen_prompts: Vec<String> = h3a_prompts
        .iter()
        .map(|p| format_qwen3_code_chat_prompt(p))
        .collect();

    eprintln!(
        "[wave-h3] Track H3-A Phase 1: Launching Round-0 Inkling (8 slots) || Qwen3-8B (B={}) on N={} HumanEval+ tasks (max_tok={})...",
        cfg.qwen3_track_a_batch_size, n_a, cfg.track_a_max_new_tokens
    );
    let (h3a_q0_res, h3a_i0_res, h3a_q0_secs, h3a_i0_secs) = std::thread::scope(|s| {
        let ink_handle = s.spawn(|| {
            let ti = Instant::now();
            let res = run_inkling_nothink_parallel(
                &inkling,
                &h3a_prompts,
                cfg.track_a_max_new_tokens,
                &stops,
                cfg.inkling_parallel_slots,
            );
            (res, ti.elapsed().as_secs_f64())
        });
        let tq = Instant::now();
        let q_res = qwen3.complete_batch(&h3a_qwen_prompts, cfg.track_a_max_new_tokens, &stops);
        let q_secs = tq.elapsed().as_secs_f64();
        let (i_res, i_secs) = ink_handle.join().expect("H3-A Round-0 Inkling thread");
        (q_res, i_res, q_secs, i_secs)
    });
    spark_qwen3_active_secs += h3a_q0_secs;
    spark_inkling_active_secs += h3a_i0_secs;
    let h3a_q0_raw: Vec<String> = h3a_q0_res?.into_iter().map(|o| o.raw_completion).collect();
    let h3a_i0_raw: Vec<String> = h3a_i0_res?.into_iter().map(|o| o.raw_completion).collect();
    eprintln!(
        "[wave-h3] Track H3-A Round-0 complete: Qwen3={h3a_q0_secs:.1}s, Inkling={h3a_i0_secs:.1}s, cumulative_gpu={:.1}s / {:.1}s",
        spark_qwen3_active_secs + spark_inkling_active_secs,
        cfg.cumulative_gpu_cap_secs
    );

    let qwen_a0: Vec<String> = (0..n_a)
        .map(|i| {
            extract_h1a_python_candidate(
                &h3a_q0_raw[i],
                &h3a_tasks[i].prompt,
                &h3a_tasks[i].prompt_prefix,
                &h3a_tasks[i].entry_point,
            )
        })
        .collect();
    let ink_a0: Vec<String> = (0..n_a)
        .map(|i| {
            extract_h1a_python_candidate(
                &h3a_i0_raw[i],
                &h3a_tasks[i].prompt,
                &h3a_tasks[i].prompt_prefix,
                &h3a_tasks[i].entry_point,
            )
        })
        .collect();

    // Zero-hidden-test differential fuzzing across all 164 Round-0 pairs (parallel CPU!)
    let mut h3a_fuzz_cur: Vec<H2ADiffFuzzResult> = parallel_map_indexed(n_a, workers, |i| {
        run_h3a_zero_hidden_diff_fuzz(
            &h3a_tasks[i].prompt,
            &h3a_tasks[i].entry_point,
            &ink_a0[i],
            Some(&qwen_a0[i]),
            cfg.diff_fuzz_probes,
            &cfg.python_bin,
            timeout,
            cfg.sandbox_mem_mb,
        )
    })?;

    // Arm H3A-3: Zero-repair compile/docstring-gated + Inkling-priority ensemble
    let (ens_a, h3a_ens_picked_qwen) =
        build_h3a_compile_priority_ensemble(&ink_a0, &qwen_a0, &h3a_fuzz_cur);

    // Track H3-A Phase 2: Live Round-1 Counterexample-Guided Diff Repair (budget-gated!)
    let mut ink_a_cur = ink_a0.clone();
    let mut qwen_a_cur = qwen_a0.clone();

    // Prioritize: (priority 0 = public/syntax failure, priority 1 = fuzz disagreement)
    let mut h3a_candidates: Vec<(u8, usize)> = Vec::new();
    for (i, f) in h3a_fuzz_cur.iter().enumerate() {
        if !f.a_public_ok || !f.b_public_ok {
            h3a_candidates.push((0, i));
        } else if f.first_disagreement.is_some() {
            h3a_candidates.push((1, i));
        }
    }
    h3a_candidates.sort_unstable();
    let h3a_total_detected_triggers = h3a_candidates.len();

    let cur_gpu_before_a1 = spark_qwen3_active_secs + spark_inkling_active_secs;
    let rem_track_a_gpu = (cfg.track_a_gpu_cap_secs - cur_gpu_before_a1).max(0.0);
    // Conservative empirical estimate: ~6.0s cumulative GPU per H3-A repair task (384 tok, B=16 || 8 slots)
    let est_h3a_sec_per_task = 6.0_f64;
    let allowed_h3a_repairs = if rem_track_a_gpu > 30.0 {
        (((rem_track_a_gpu - 15.0) / est_h3a_sec_per_task).floor() as usize)
            .min(cfg.track_a_repair_max_tasks)
            .min(h3a_candidates.len())
    } else {
        0
    };

    let mut h3a_repair_q_secs = 0.0_f64;
    let mut h3a_repair_i_secs = 0.0_f64;
    let mut h3a_repairs_reached_consensus = 0usize;
    let mut h3a_monotonic_guards = 0usize;
    let h3a_repair_status: String;

    if allowed_h3a_repairs > 0 {
        let selected_a: Vec<usize> = h3a_candidates
            .iter()
            .take(allowed_h3a_repairs)
            .map(|&(_, idx)| idx)
            .collect();
        let mut ink_rep_prompts = Vec::with_capacity(selected_a.len());
        let mut qwen_rep_prompts = Vec::with_capacity(selected_a.len());

        for &i in &selected_a {
            let f = &h3a_fuzz_cur[i];
            if let Some(ref dis) = f.first_disagreement {
                ink_rep_prompts.push(build_h1a_diff_repair_prompt(
                    &h3a_tasks[i].prompt,
                    &ink_a_cur[i],
                    &qwen_a_cur[i],
                    dis,
                ));
                let swapped = H1ADiffDisagreement {
                    input_repr: dis.input_repr.clone(),
                    cand_a_output: dis.cand_b_output.clone(),
                    cand_b_output: dis.cand_a_output.clone(),
                };
                qwen_rep_prompts.push(format_qwen3_code_chat_prompt(
                    &build_h1a_diff_repair_prompt(
                        &h3a_tasks[i].prompt,
                        &qwen_a_cur[i],
                        &ink_a_cur[i],
                        &swapped,
                    ),
                ));
            } else {
                ink_rep_prompts.push(build_h2a_public_failure_repair_prompt(
                    &h3a_tasks[i].prompt,
                    &ink_a_cur[i],
                    f.a_public_failure.as_deref(),
                    &qwen_a_cur[i],
                    f.b_public_ok,
                ));
                qwen_rep_prompts.push(format_qwen3_code_chat_prompt(
                    &build_h2a_public_failure_repair_prompt(
                        &h3a_tasks[i].prompt,
                        &qwen_a_cur[i],
                        f.b_public_failure.as_deref(),
                        &ink_a_cur[i],
                        f.a_public_ok,
                    ),
                ));
            }
        }

        eprintln!(
            "[wave-h3] Track H3-A Phase 2: Repairing {}/{} detected disagreements concurrently on Inkling || Qwen3 (rem_track_a_gpu={rem_track_a_gpu:.1}s)...",
            selected_a.len(),
            h3a_total_detected_triggers
        );
        let (rq_res, ri_res, rq_s, ri_s) = std::thread::scope(|s| {
            let ink_handle = s.spawn(|| {
                let ti = Instant::now();
                let res = run_inkling_nothink_parallel(
                    &inkling,
                    &ink_rep_prompts,
                    cfg.track_a_max_new_tokens,
                    &stops,
                    cfg.inkling_parallel_slots,
                );
                (res, ti.elapsed().as_secs_f64())
            });
            let tq = Instant::now();
            let q_res = qwen3.complete_batch(&qwen_rep_prompts, cfg.track_a_max_new_tokens, &stops);
            let q_secs = tq.elapsed().as_secs_f64();
            let (i_res, i_secs) = ink_handle.join().expect("H3-A Repair Inkling thread");
            (q_res, i_res, q_secs, i_secs)
        });
        h3a_repair_q_secs = rq_s;
        h3a_repair_i_secs = ri_s;
        spark_qwen3_active_secs += rq_s;
        spark_inkling_active_secs += ri_s;
        let rep_q = rq_res?;
        let rep_i = ri_res?;

        let new_i_codes: Vec<String> = selected_a
            .iter()
            .enumerate()
            .map(|(slot, &i)| {
                extract_h1a_python_candidate(
                    &rep_i[slot].raw_completion,
                    &h3a_tasks[i].prompt,
                    &h3a_tasks[i].prompt_prefix,
                    &h3a_tasks[i].entry_point,
                )
            })
            .collect();
        let new_q_codes: Vec<String> = selected_a
            .iter()
            .enumerate()
            .map(|(slot, &i)| {
                extract_h1a_python_candidate(
                    &rep_q[slot].raw_completion,
                    &h3a_tasks[i].prompt,
                    &h3a_tasks[i].prompt_prefix,
                    &h3a_tasks[i].entry_point,
                )
            })
            .collect();

        let new_fuzzes: Vec<H2ADiffFuzzResult> =
            parallel_map_indexed(selected_a.len(), workers, |slot| {
                let i = selected_a[slot];
                run_h3a_zero_hidden_diff_fuzz(
                    &h3a_tasks[i].prompt,
                    &h3a_tasks[i].entry_point,
                    &new_i_codes[slot],
                    Some(&new_q_codes[slot]),
                    cfg.diff_fuzz_probes,
                    &cfg.python_bin,
                    timeout,
                    cfg.sandbox_mem_mb,
                )
            })?;

        for (slot, &i) in selected_a.iter().enumerate() {
            let old_f = &h3a_fuzz_cur[i];
            let f_new = &new_fuzzes[slot];
            let accept_i = (f_new.a_syntax_ok && f_new.a_public_ok)
                || !(old_f.a_syntax_ok && old_f.a_public_ok);
            let accept_q = (f_new.b_syntax_ok && f_new.b_public_ok)
                || !(old_f.b_syntax_ok && old_f.b_public_ok);
            if accept_i {
                ink_a_cur[i] = new_i_codes[slot].clone();
            } else {
                h3a_monotonic_guards += 1;
            }
            if accept_q {
                qwen_a_cur[i] = new_q_codes[slot].clone();
            } else {
                h3a_monotonic_guards += 1;
            }
            let f_final = if accept_i && accept_q {
                f_new.clone()
            } else {
                run_h3a_zero_hidden_diff_fuzz(
                    &h3a_tasks[i].prompt,
                    &h3a_tasks[i].entry_point,
                    &ink_a_cur[i],
                    Some(&qwen_a_cur[i]),
                    cfg.diff_fuzz_probes,
                    &cfg.python_bin,
                    timeout,
                    cfg.sandbox_mem_mb,
                )?
            };
            if f_final.agreed_all && f_final.a_public_ok && f_final.b_public_ok {
                h3a_repairs_reached_consensus += 1;
            }
            h3a_fuzz_cur[i] = f_final;
        }
        h3a_repair_status = "EXECUTED".into();
        eprintln!(
            "[wave-h3] Track H3-A Repair done: Qwen3={rq_s:.1}s, Inkling={ri_s:.1}s, consensus={h3a_repairs_reached_consensus}/{}, cumulative_gpu={:.1}s",
            selected_a.len(),
            spark_qwen3_active_secs + spark_inkling_active_secs
        );
    } else if h3a_total_detected_triggers == 0 {
        h3a_repair_status = "all_consensus_no_repair_needed".into();
    } else {
        h3a_repair_status = "skipped_track_a_gpu_budget_guard".into();
    }

    let (diff_a, h3a_diff_picked_qwen) =
        build_h3a_compile_priority_ensemble(&ink_a_cur, &qwen_a_cur, &h3a_fuzz_cur);

    // =========================================================================
    // TRACK H3-B: N = 32 Hard Multi-File Rust SWE v2 (No-Think vs 2-Stage Capped Think vs Qwen3)
    // =========================================================================
    // Note: Qwen3LiveBatchClient was created with track_a batch size; for Track H3-B we dispatch
    // chunks of `cfg.qwen3_track_b_batch_size` (default 8) to keep long SWE KV memory well under 48G!
    let h3b_qwen_prompts: Vec<String> = h3b_prompts
        .iter()
        .map(|p| format_qwen3_code_chat_prompt(p))
        .collect();

    eprintln!(
        "[wave-h3] Track H3-B Phase 1: Launching Round-0 Inkling (no-think + 2-stage capped-think) || Qwen3-8B (B={}) on N={} Rust SWE v2 crates...",
        cfg.qwen3_track_b_batch_size, n_b
    );

    let (
        h3b_q0_res,
        h3b_ink_nt_res,
        h3b_ink_ct_res,
        h3b_q0_secs,
        h3b_ink_nt_secs,
        h3b_ink_ct_secs,
    ) = std::thread::scope(|s| {
        let ink_handle = s.spawn(|| {
            let t_nt = Instant::now();
            let nt_res = run_inkling_nothink_parallel(
                &inkling,
                &h3b_prompts,
                cfg.track_b_max_new_tokens,
                &stops,
                cfg.inkling_parallel_slots,
            );
            let nt_secs = t_nt.elapsed().as_secs_f64();

            let t_ct = Instant::now();
            let ct_res = run_inkling_capped_think_parallel(
                &inkling,
                &h3b_prompts,
                &cfg.think_effort_level,
                cfg.think_stage1_max_tokens,
                cfg.think_stage2_max_tokens,
                &stops,
                cfg.inkling_parallel_slots,
            );
            let ct_secs = t_ct.elapsed().as_secs_f64();
            (nt_res, ct_res, nt_secs, ct_secs)
        });

        let tq = Instant::now();
        let mut q_all_outs = Vec::with_capacity(n_b);
        let mut q_err = None;
        for chunk in h3b_qwen_prompts.chunks(cfg.qwen3_track_b_batch_size.max(1)) {
            match qwen3.complete_batch(chunk, cfg.track_b_max_new_tokens, &stops) {
                Ok(v) => q_all_outs.extend(v),
                Err(e) => {
                    q_err = Some(e);
                    break;
                }
            }
        }
        let q_secs = tq.elapsed().as_secs_f64();
        let q_res = match q_err {
            Some(e) => Err(e),
            None => Ok(q_all_outs),
        };
        let (nt_res, ct_res, nt_secs, ct_secs) =
            ink_handle.join().expect("H3-B Round-0 Inkling thread");
        (q_res, nt_res, ct_res, q_secs, nt_secs, ct_secs)
    });

    spark_qwen3_active_secs += h3b_q0_secs;
    spark_inkling_active_secs += h3b_ink_nt_secs + h3b_ink_ct_secs;

    let h3b_q0_raw: Vec<String> = h3b_q0_res?.into_iter().map(|o| o.raw_completion).collect();
    let h3b_nt_raw: Vec<String> = h3b_ink_nt_res?.into_iter().map(|o| o.raw_completion).collect();
    let h3b_ct_outs = h3b_ink_ct_res?;

    let qwen_b0: Vec<String> = h3b_q0_raw
        .iter()
        .map(|r| extract_rust_code_block(r))
        .collect();
    let ink_nt_b0: Vec<String> = h3b_nt_raw
        .iter()
        .map(|r| extract_rust_code_block(r))
        .collect();
    let ink_ct_b0: Vec<String> = h3b_ct_outs
        .iter()
        .map(|o| extract_rust_code_block(&o.fenced_completion))
        .collect();

    eprintln!(
        "[wave-h3] Track H3-B Round-0 complete: Qwen3={h3b_q0_secs:.1}s, Inkling_NT={h3b_ink_nt_secs:.1}s, Inkling_CT={h3b_ink_ct_secs:.1}s, cumulative_gpu={:.1}s / {:.1}s",
        spark_qwen3_active_secs + spark_inkling_active_secs,
        cfg.cumulative_gpu_cap_secs
    );

    // Zero-hidden-test public compile/API gates across all 32 × 3 Round-0 SWE candidates (parallel CPU!)
    let h3b_checks_r0 = parallel_map_indexed(n_b, workers, |i| {
        let t = &h3b_tasks[i];
        let c_q = check_h2c_public_compile_gate(t, &qwen_b0[i], &cfg.rustc_bin, compile_timeout)?;
        let c_nt =
            check_h2c_public_compile_gate(t, &ink_nt_b0[i], &cfg.rustc_bin, compile_timeout)?;
        let c_ct =
            check_h2c_public_compile_gate(t, &ink_ct_b0[i], &cfg.rustc_bin, compile_timeout)?;
        Ok((c_q, c_nt, c_ct))
    })?;

    let mut qwen_b_chk: Vec<H2CCompileCheck> = Vec::with_capacity(n_b);
    let mut ink_nt_chk: Vec<H2CCompileCheck> = Vec::with_capacity(n_b);
    let mut ink_ct_chk: Vec<H2CCompileCheck> = Vec::with_capacity(n_b);
    for (cq, cnt, cct) in h3b_checks_r0 {
        qwen_b_chk.push(cq);
        ink_nt_chk.push(cnt);
        ink_ct_chk.push(cct);
    }

    // Arm H3B-4: Zero-repair compile/API-gated priority ensemble (`capped_think -> nothink -> qwen3`)
    let mut ens_b: Vec<String> = Vec::with_capacity(n_b);
    let mut h3b_ens_src_counts = [0usize; 3]; // [capped_think, nothink, qwen3]
    let mut ink_best_b: Vec<String> = Vec::with_capacity(n_b);
    let mut ink_best_chk: Vec<H2CCompileCheck> = Vec::with_capacity(n_b);

    for i in 0..n_b {
        let (lbl, code, _chk) = select_best_h3b_candidate(&[
            ("capped_think", &ink_ct_b0[i], &ink_ct_chk[i]),
            ("nothink", &ink_nt_b0[i], &ink_nt_chk[i]),
            ("qwen3", &qwen_b0[i], &qwen_b_chk[i]),
        ]);
        match lbl {
            "capped_think" => h3b_ens_src_counts[0] += 1,
            "nothink" => h3b_ens_src_counts[1] += 1,
            _ => h3b_ens_src_counts[2] += 1,
        }
        ens_b.push(code);

        // Best zero-hidden-test Inkling candidate for cross-model repair pairing
        let (_ilbl, icode, ichk) = select_best_h3b_candidate(&[
            ("capped_think", &ink_ct_b0[i], &ink_ct_chk[i]),
            ("nothink", &ink_nt_b0[i], &ink_nt_chk[i]),
        ]);
        ink_best_b.push(icode);
        ink_best_chk.push(ichk);
    }

    // Track H3-B Phase 2: Live Round-1 Compiler-Guided Cross-Model Repair (strictly budget-gated!)
    let mut ink_b_cur = ink_best_b.clone();
    let mut ink_b_cur_chk = ink_best_chk.clone();
    let mut qwen_b_cur = qwen_b0.clone();
    let mut qwen_b_cur_chk = qwen_b_chk.clone();

    // Priority 0: either Inkling or Qwen3 failed public compile/API gate or left buggy unchanged
    // Priority 1: both compiled cleanly & changed from buggy, but disagree materially
    let mut h3b_repair_cands: Vec<(u8, usize)> = Vec::new();
    for i in 0..n_b {
        let i_ok = ink_b_cur_chk[i].passed_public_gate() && ink_b_cur_chk[i].changed_from_buggy;
        let q_ok = qwen_b_cur_chk[i].passed_public_gate() && qwen_b_cur_chk[i].changed_from_buggy;
        if !i_ok || !q_ok {
            h3b_repair_cands.push((0, i));
        } else if normalize_ws(&ink_b_cur[i]) != normalize_ws(&qwen_b_cur[i]) {
            h3b_repair_cands.push((1, i));
        }
    }
    h3b_repair_cands.sort_unstable();
    let h3b_total_detected_triggers = h3b_repair_cands.len();

    let cur_gpu_before_b1 = spark_qwen3_active_secs + spark_inkling_active_secs;
    let rem_total_gpu = (cfg.cumulative_gpu_cap_secs - cur_gpu_before_b1).max(0.0);
    // Conservative estimate for long SWE repair prompts (640 tok, B=8 || 8 slots): ~12.5s cumulative GPU / task
    let est_h3b_sec_per_task = 12.5_f64;
    let allowed_h3b_repairs = if rem_total_gpu > 35.0 {
        (((rem_total_gpu - 20.0) / est_h3b_sec_per_task).floor() as usize)
            .min(cfg.track_b_repair_max_tasks)
            .min(h3b_repair_cands.len())
    } else {
        0
    };

    let mut h3b_repair_q_secs = 0.0_f64;
    let mut h3b_repair_i_secs = 0.0_f64;
    let mut h3b_repairs_reached_consensus = 0usize;
    let mut h3b_monotonic_guards = 0usize;
    let h3b_repair_status: String;

    if allowed_h3b_repairs > 0 {
        let selected_b: Vec<usize> = h3b_repair_cands
            .iter()
            .take(allowed_h3b_repairs)
            .map(|&(_, idx)| idx)
            .collect();
        let mut ink_rep_prompts = Vec::with_capacity(selected_b.len());
        let mut qwen_rep_prompts = Vec::with_capacity(selected_b.len());

        for &i in &selected_b {
            ink_rep_prompts.push(build_h2c_diff_repair_prompt(
                &h3b_tasks[i],
                &ink_b_cur[i],
                &ink_b_cur_chk[i],
                &qwen_b_cur[i],
                &qwen_b_cur_chk[i],
            ));
            qwen_rep_prompts.push(format_qwen3_code_chat_prompt(
                &build_h2c_diff_repair_prompt(
                    &h3b_tasks[i],
                    &qwen_b_cur[i],
                    &qwen_b_cur_chk[i],
                    &ink_b_cur[i],
                    &ink_b_cur_chk[i],
                ),
            ));
        }

        eprintln!(
            "[wave-h3] Track H3-B Phase 2: Repairing {}/{} SWE v2 tasks concurrently on Inkling || Qwen3 (rem_total_gpu={rem_total_gpu:.1}s)...",
            selected_b.len(),
            h3b_total_detected_triggers
        );
        let (rq_res, ri_res, rq_s, ri_s) = std::thread::scope(|s| {
            let ink_handle = s.spawn(|| {
                let ti = Instant::now();
                let res = run_inkling_nothink_parallel(
                    &inkling,
                    &ink_rep_prompts,
                    cfg.track_b_max_new_tokens,
                    &stops,
                    cfg.inkling_parallel_slots,
                );
                (res, ti.elapsed().as_secs_f64())
            });
            let tq = Instant::now();
            let mut q_all_outs = Vec::with_capacity(qwen_rep_prompts.len());
            let mut q_err = None;
            for chunk in qwen_rep_prompts.chunks(cfg.qwen3_track_b_batch_size.max(1)) {
                match qwen3.complete_batch(chunk, cfg.track_b_max_new_tokens, &stops) {
                    Ok(v) => q_all_outs.extend(v),
                    Err(e) => {
                        q_err = Some(e);
                        break;
                    }
                }
            }
            let q_secs = tq.elapsed().as_secs_f64();
            let q_res = match q_err {
                Some(e) => Err(e),
                None => Ok(q_all_outs),
            };
            let (i_res, i_secs) = ink_handle.join().expect("H3-B Repair Inkling thread");
            (q_res, i_res, q_secs, i_secs)
        });
        h3b_repair_q_secs = rq_s;
        h3b_repair_i_secs = ri_s;
        spark_qwen3_active_secs += rq_s;
        spark_inkling_active_secs += ri_s;
        let rep_q = rq_res?;
        let rep_i = ri_res?;

        let new_i_codes: Vec<String> = rep_i
            .iter()
            .map(|o| extract_rust_code_block(&o.raw_completion))
            .collect();
        let new_q_codes: Vec<String> = rep_q
            .iter()
            .map(|o| extract_rust_code_block(&o.raw_completion))
            .collect();

        let rep_chks = parallel_map_indexed(selected_b.len(), workers, |slot| {
            let i = selected_b[slot];
            let ci = check_h2c_public_compile_gate(
                &h3b_tasks[i],
                &new_i_codes[slot],
                &cfg.rustc_bin,
                compile_timeout,
            )?;
            let cq = check_h2c_public_compile_gate(
                &h3b_tasks[i],
                &new_q_codes[slot],
                &cfg.rustc_bin,
                compile_timeout,
            )?;
            Ok((ci, cq))
        })?;

        for (slot, &i) in selected_b.iter().enumerate() {
            let (ci, cq) = &rep_chks[slot];
            let old_i_ok = ink_b_cur_chk[i].passed_public_gate() && ink_b_cur_chk[i].changed_from_buggy;
            let new_i_ok = ci.passed_public_gate() && ci.changed_from_buggy;
            if new_i_ok || (!old_i_ok && ci.passed_public_gate()) || !ink_b_cur_chk[i].passed_public_gate() {
                ink_b_cur[i] = new_i_codes[slot].clone();
                ink_b_cur_chk[i] = ci.clone();
            } else {
                h3b_monotonic_guards += 1;
            }
            let old_q_ok = qwen_b_cur_chk[i].passed_public_gate() && qwen_b_cur_chk[i].changed_from_buggy;
            let new_q_ok = cq.passed_public_gate() && cq.changed_from_buggy;
            if new_q_ok || (!old_q_ok && cq.passed_public_gate()) || !qwen_b_cur_chk[i].passed_public_gate() {
                qwen_b_cur[i] = new_q_codes[slot].clone();
                qwen_b_cur_chk[i] = cq.clone();
            } else {
                h3b_monotonic_guards += 1;
            }
            if ink_b_cur_chk[i].passed_public_gate()
                && qwen_b_cur_chk[i].passed_public_gate()
                && normalize_ws(&ink_b_cur[i]) == normalize_ws(&qwen_b_cur[i])
            {
                h3b_repairs_reached_consensus += 1;
            }
        }
        h3b_repair_status = "EXECUTED".into();
        eprintln!(
            "[wave-h3] Track H3-B Repair done: Qwen3={rq_s:.1}s, Inkling={ri_s:.1}s, consensus={h3b_repairs_reached_consensus}/{}, cumulative_gpu={:.1}s",
            selected_b.len(),
            spark_qwen3_active_secs + spark_inkling_active_secs
        );
    } else if h3b_total_detected_triggers == 0 {
        h3b_repair_status = "all_consensus_no_repair_needed".into();
    } else {
        h3b_repair_status = "skipped_cumulative_gpu_budget_guard".into();
    }

    // Arm H3B-5 final selection: identical compile/API-gated arbitration (`ink_repaired -> qwen_repaired -> Round-0 fallback`)
    let mut diff_b: Vec<String> = Vec::with_capacity(n_b);
    let mut h3b_diff_src_counts = [0usize; 3]; // [ink_repaired, qwen_repaired, fallback]
    for i in 0..n_b {
        let (lbl, code, _chk) = select_best_h3b_candidate(&[
            ("ink_repaired", &ink_b_cur[i], &ink_b_cur_chk[i]),
            ("qwen_repaired", &qwen_b_cur[i], &qwen_b_cur_chk[i]),
            ("fallback_ct", &ink_ct_b0[i], &ink_ct_chk[i]),
            ("fallback_nt", &ink_nt_b0[i], &ink_nt_chk[i]),
        ]);
        match lbl {
            "ink_repaired" => h3b_diff_src_counts[0] += 1,
            "qwen_repaired" => h3b_diff_src_counts[1] += 1,
            _ => h3b_diff_src_counts[2] += 1,
        }
        diff_b.push(code);
    }

    let qwen3_tel = qwen3.telemetry();
    let inkling_tel = inkling.telemetry();
    drop(qwen3);

    // =========================================================================
    // Final Hidden Oracle Grading (Parallel CPU — ZERO peeking during generation/repair!)
    // =========================================================================
    eprintln!("[wave-h3] Grading all Track H3-A (164 x 6) and Track H3-B (32 x 7) arms on CPU...");
    let grade_h3a = |cands: &[String]| -> Result<(Vec<bool>, Vec<bool>)> {
        let res = parallel_map_indexed(n_a, workers, |i| {
            let v = eval_h3a_candidate_python(
                &h3a_tasks[i],
                &cands[i],
                &cfg.python_bin,
                timeout,
                cfg.sandbox_mem_mb,
            )?;
            Ok((v.base_passed, v.passed_all))
        })?;
        let base_v: Vec<bool> = res.iter().map(|&(b, _)| b).collect();
        let plus_v: Vec<bool> = res.iter().map(|&(_, p)| p).collect();
        Ok((base_v, plus_v))
    };

    let grade_h3b = |cands: &[String]| -> Result<(Vec<bool>, Vec<bool>)> {
        let res = parallel_map_indexed(n_b, workers, |i| {
            let v = eval_h1c_candidate_rust(
                &h3b_tasks[i],
                &cands[i],
                &cfg.rustc_bin,
                compile_timeout,
                timeout,
                cfg.sandbox_mem_mb,
            )?;
            Ok((v.compiled, v.passed))
        })?;
        let comp_v: Vec<bool> = res.iter().map(|&(c, _)| c).collect();
        let pass_v: Vec<bool> = res.iter().map(|&(_, p)| p).collect();
        Ok((comp_v, pass_v))
    };

    let (q_a_base, q_a_plus) = grade_h3a(&qwen_a0)?;
    let (i_a_base, i_a_plus) = grade_h3a(&ink_a0)?;
    let (e_a_base, e_a_plus) = grade_h3a(&ens_a)?;
    let (d_a_base, d_a_plus) = grade_h3a(&diff_a)?;
    let (ir_a_base, ir_a_plus) = grade_h3a(&ink_a_cur)?;
    let (qr_a_base, qr_a_plus) = grade_h3a(&qwen_a_cur)?;

    let (q_b_comp, q_b_pass) = grade_h3b(&qwen_b0)?;
    let (nt_b_comp, nt_b_pass) = grade_h3b(&ink_nt_b0)?;
    let (ct_b_comp, ct_b_pass) = grade_h3b(&ink_ct_b0)?;
    let (e_b_comp, e_b_pass) = grade_h3b(&ens_b)?;
    let (d_b_comp, d_b_pass) = grade_h3b(&diff_b)?;
    let (_, ir_b_pass) = grade_h3b(&ink_b_cur)?;
    let (_, qr_b_pass) = grade_h3b(&qwen_b_cur)?;

    // Helper summaries
    let count_true = |v: &[bool]| -> usize { v.iter().filter(|&&b| b).count() };
    let h3a_arm_json = |base_v: &[bool], plus_v: &[bool]| -> Value {
        let bp = count_true(base_v);
        let pp = count_true(plus_v);
        let h48_base = h3a_tasks
            .iter()
            .enumerate()
            .filter(|(i, t)| hard48_ids.contains(&t.task_id) && base_v[*i])
            .count();
        let h48_plus = h3a_tasks
            .iter()
            .enumerate()
            .filter(|(i, t)| hard48_ids.contains(&t.task_id) && plus_v[*i])
            .count();
        json!({
            "total": n_a,
            "humaneval_base_passed": bp,
            "humaneval_base_pass_at_1": (bp as f64) / (n_a as f64),
            "humaneval_plus_passed": pp,
            "humaneval_plus_pass_at_1": (pp as f64) / (n_a as f64),
            "hard48_subset_base_passed": h48_base,
            "hard48_subset_plus_passed": h48_plus,
        })
    };

    let h3b_arm_json = |comp_v: &[bool], pass_v: &[bool]| -> Value {
        let cp = count_true(comp_v);
        let pp = count_true(pass_v);
        let h1_16 = count_true(&pass_v[..16]);
        let new_16 = count_true(&pass_v[16..]);
        json!({
            "total": n_b,
            "compiled": cp,
            "passed": pp,
            "pass_rate": (pp as f64) / (n_b as f64),
            "h1_16_passed": h1_16,
            "new_16_passed": new_16,
        })
    };

    // Combined N = 196 frontier vectors (`164` HumanEval+ plus + `32` Rust SWE v2)
    let concat2 = |a: &[bool], b: &[bool]| -> Vec<bool> {
        a.iter().chain(b.iter()).copied().collect()
    };
    let comb_q = concat2(&q_a_plus, &q_b_pass);
    let comb_i_nt = concat2(&i_a_plus, &nt_b_pass);
    let comb_e = concat2(&e_a_plus, &e_b_pass);
    let comb_d = concat2(&d_a_plus, &d_b_pass);

    let h3a_union_r0_plus = i_a_plus
        .iter()
        .zip(q_a_plus.iter())
        .filter(|&(&a, &b)| a || b)
        .count();
    let h3a_union_post_plus = ir_a_plus
        .iter()
        .zip(qr_a_plus.iter())
        .filter(|&(&a, &b)| a || b)
        .count();
    let h3b_union_r0 = (0..n_b)
        .filter(|&i| q_b_pass[i] || nt_b_pass[i] || ct_b_pass[i])
        .count();
    let h3b_union_post = (0..n_b)
        .filter(|&i| ir_b_pass[i] || qr_b_pass[i] || ct_b_pass[i] || nt_b_pass[i])
        .count();

    let cumulative_active_gpu_secs = spark_qwen3_active_secs + spark_inkling_active_secs;
    let total_wall_secs = t0.elapsed().as_secs_f64();

    let report = sort_json_value(&json!({
        "format": HARD_FRONTIER_V3_FORMAT,
        "mode": "live_multi_spark_gpu",
        "status": "COMPLETE",
        "enabled": true,
        "regime": "zero_gradient_cross_model_diff_repair",
        "alpha_spent": 0.0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "ground_truth_peeking": false,
        "prompt_caching_disabled": true,
        "cross_arm_memoization": true,
        "cross_arm_memoization_scope": "deterministic_greedy_round0_reuse_for_composite_ensemble_and_repair_seed",
        "cross_arm_memoization_detail": "All single-model Round-0 arms (arm_h3a_qwen3_8b, arm_h3a_inkling_2_mini, arm_h3b_qwen3_8b, arm_h3b_inkling_nothink, arm_h3b_inkling_capped_think) execute completely fresh independent GPU runs with cache_prompt=false and temperature=0. Composite ensemble and live Round-1 repair arms reuse deterministic greedy Round-0 completions as their initial seed and execute fresh parallel GPU calls for all Round-1 counterexample/compiler-guided repairs.",
        "rsilab_commit": cfg.rsilab_commit,
        "models": {
            "qwen3": cfg.qwen3_model_name,
            "inkling": cfg.inkling_model_name,
        },
        "devices": {
            "qwen3_device": qwen3_device,
            "inkling_engine": format!(
                "llama.cpp llama-server CUDA SM121a (-np {}, cache_prompt=false, nothink effort=0.0 & 2-stage capped-think effort={} {}+{})",
                cfg.inkling_parallel_slots,
                cfg.think_effort_level,
                cfg.think_stage1_max_tokens,
                cfg.think_stage2_max_tokens,
            ),
        },
        "external_dataset": {
            "source_repo": manifest.source_repo,
            "release_tag": manifest.release_tag,
            "archive_sha256": manifest.archive_sha256,
            "full164_jsonl_sha256": manifest.full164_jsonl_sha256,
            "manifest_sha256": manifest_sha256,
            "humaneval_plus_tasks": n_a,
            "humaneval_total_base_tests": total_base_tests,
            "humaneval_total_plus_tests": total_plus_tests,
            "rust_swe_v2_tasks": n_b,
            "combined_frontier_tasks": n_a + n_b,
        },
        "gpu_accounting": {
            "qwen3_load_secs": qwen3_load_secs,
            "h3a_r0_qwen3_secs": h3a_q0_secs,
            "h3a_r0_inkling_secs": h3a_i0_secs,
            "h3a_r1_qwen3_secs": h3a_repair_q_secs,
            "h3a_r1_inkling_secs": h3a_repair_i_secs,
            "h3b_r0_qwen3_secs": h3b_q0_secs,
            "h3b_r0_inkling_nothink_secs": h3b_ink_nt_secs,
            "h3b_r0_inkling_capped_think_secs": h3b_ink_ct_secs,
            "h3b_r1_qwen3_secs": h3b_repair_q_secs,
            "h3b_r1_inkling_secs": h3b_repair_i_secs,
            "qwen3_active_gpu_secs": spark_qwen3_active_secs,
            "inkling_active_gpu_secs": spark_inkling_active_secs,
            "cumulative_active_gpu_secs": cumulative_active_gpu_secs,
            "configured_cumulative_gpu_cap_secs": cfg.cumulative_gpu_cap_secs,
            "binding_dev_gpu_hard_cap_secs": DEFAULT_H3_DEV_GPU_HARD_CAP_SECS,
            "within_configured_cap": cumulative_active_gpu_secs <= cfg.cumulative_gpu_cap_secs,
            "within_binding_dev_gpu_cap": cumulative_active_gpu_secs <= DEFAULT_H3_DEV_GPU_HARD_CAP_SECS,
            "total_wall_secs": total_wall_secs,
        },
        "track_h3_a_humaneval164": {
            "arms": {
                ARM_H3A_QWEN3_8B: h3a_arm_json(&q_a_base, &q_a_plus),
                ARM_H3A_INKLING_2_MINI: h3a_arm_json(&i_a_base, &i_a_plus),
                ARM_H3A_COMPILE_PRIORITY_ENSEMBLE: h3a_arm_json(&e_a_base, &e_a_plus),
                ARM_H3A_LIVE_CROSS_MODEL_DIFF_REPAIR: h3a_arm_json(&d_a_base, &d_a_plus),
            },
            "paired_comparisons_plus": {
                "diff_repair_vs_inkling": paired_mcnemar_report(
                    ARM_H3A_LIVE_CROSS_MODEL_DIFF_REPAIR, &d_a_plus,
                    ARM_H3A_INKLING_2_MINI, &i_a_plus,
                )?,
                "diff_repair_vs_qwen3": paired_mcnemar_report(
                    ARM_H3A_LIVE_CROSS_MODEL_DIFF_REPAIR, &d_a_plus,
                    ARM_H3A_QWEN3_8B, &q_a_plus,
                )?,
                "diff_repair_vs_ensemble": paired_mcnemar_report(
                    ARM_H3A_LIVE_CROSS_MODEL_DIFF_REPAIR, &d_a_plus,
                    ARM_H3A_COMPILE_PRIORITY_ENSEMBLE, &e_a_plus,
                )?,
                "ensemble_vs_inkling": paired_mcnemar_report(
                    ARM_H3A_COMPILE_PRIORITY_ENSEMBLE, &e_a_plus,
                    ARM_H3A_INKLING_2_MINI, &i_a_plus,
                )?,
                "qwen3_post_repair_vs_qwen3_r0": paired_mcnemar_report(
                    "qwen3_post_repair_diag", &qr_a_plus,
                    ARM_H3A_QWEN3_8B, &q_a_plus,
                )?,
                "inkling_post_repair_vs_inkling_r0": paired_mcnemar_report(
                    "inkling_post_repair_diag", &ir_a_plus,
                    ARM_H3A_INKLING_2_MINI, &i_a_plus,
                )?,
            },
            "paired_comparisons_base": {
                "diff_repair_vs_inkling": paired_mcnemar_report(
                    ARM_H3A_LIVE_CROSS_MODEL_DIFF_REPAIR, &d_a_base,
                    ARM_H3A_INKLING_2_MINI, &i_a_base,
                )?,
                "diff_repair_vs_qwen3": paired_mcnemar_report(
                    ARM_H3A_LIVE_CROSS_MODEL_DIFF_REPAIR, &d_a_base,
                    ARM_H3A_QWEN3_8B, &q_a_base,
                )?,
            },
            "diagnostics": {
                "round0_detected_triggers": h3a_total_detected_triggers,
                "repair_status": h3a_repair_status,
                "repair_executed_tasks_per_model": allowed_h3a_repairs,
                "repairs_reached_consensus": h3a_repairs_reached_consensus,
                "monotonic_guards_triggered": h3a_monotonic_guards,
                "ensemble_rescued_by_qwen3": h3a_ens_picked_qwen,
                "post_repair_picked_qwen3": h3a_diff_picked_qwen,
                "inkling_post_repair_base_passed": count_true(&ir_a_base),
                "inkling_post_repair_plus_passed": count_true(&ir_a_plus),
                "qwen3_post_repair_base_passed": count_true(&qr_a_base),
                "qwen3_post_repair_plus_passed": count_true(&qr_a_plus),
                "oracle_union_ceiling_r0_plus": h3a_union_r0_plus,
                "oracle_union_ceiling_post_repair_plus": h3a_union_post_plus,
            },
        },
        "track_h3_b_rust_swe_v2_32": {
            "arms": {
                ARM_H3B_QWEN3_8B: h3b_arm_json(&q_b_comp, &q_b_pass),
                ARM_H3B_INKLING_NOTHINK: h3b_arm_json(&nt_b_comp, &nt_b_pass),
                ARM_H3B_INKLING_CAPPED_THINK: h3b_arm_json(&ct_b_comp, &ct_b_pass),
                ARM_H3B_COMPILE_PRIORITY_ENSEMBLE: h3b_arm_json(&e_b_comp, &e_b_pass),
                ARM_H3B_LIVE_CROSS_MODEL_COMPILER_REPAIR: h3b_arm_json(&d_b_comp, &d_b_pass),
            },
            "paired_comparisons": {
                "capped_think_vs_nothink": paired_mcnemar_report(
                    ARM_H3B_INKLING_CAPPED_THINK, &ct_b_pass,
                    ARM_H3B_INKLING_NOTHINK, &nt_b_pass,
                )?,
                "compiler_repair_vs_inkling_nothink": paired_mcnemar_report(
                    ARM_H3B_LIVE_CROSS_MODEL_COMPILER_REPAIR, &d_b_pass,
                    ARM_H3B_INKLING_NOTHINK, &nt_b_pass,
                )?,
                "compiler_repair_vs_inkling_capped_think": paired_mcnemar_report(
                    ARM_H3B_LIVE_CROSS_MODEL_COMPILER_REPAIR, &d_b_pass,
                    ARM_H3B_INKLING_CAPPED_THINK, &ct_b_pass,
                )?,
                "compiler_repair_vs_qwen3": paired_mcnemar_report(
                    ARM_H3B_LIVE_CROSS_MODEL_COMPILER_REPAIR, &d_b_pass,
                    ARM_H3B_QWEN3_8B, &q_b_pass,
                )?,
                "compiler_repair_vs_ensemble": paired_mcnemar_report(
                    ARM_H3B_LIVE_CROSS_MODEL_COMPILER_REPAIR, &d_b_pass,
                    ARM_H3B_COMPILE_PRIORITY_ENSEMBLE, &e_b_pass,
                )?,
                "qwen3_post_repair_vs_qwen3_r0": paired_mcnemar_report(
                    "qwen3_swe_post_repair_diag", &qr_b_pass,
                    ARM_H3B_QWEN3_8B, &q_b_pass,
                )?,
            },
            "diagnostics": {
                "round0_detected_triggers": h3b_total_detected_triggers,
                "repair_status": h3b_repair_status,
                "repair_executed_tasks_per_model": allowed_h3b_repairs,
                "repairs_reached_consensus": h3b_repairs_reached_consensus,
                "monotonic_guards_triggered": h3b_monotonic_guards,
                "ensemble_source_counts": {
                    "capped_think": h3b_ens_src_counts[0],
                    "nothink": h3b_ens_src_counts[1],
                    "qwen3": h3b_ens_src_counts[2],
                },
                "post_repair_source_counts": {
                    "ink_repaired": h3b_diff_src_counts[0],
                    "qwen_repaired": h3b_diff_src_counts[1],
                    "round0_fallback": h3b_diff_src_counts[2],
                },
                "inkling_post_repair_passed": count_true(&ir_b_pass),
                "qwen3_post_repair_passed": count_true(&qr_b_pass),
                "oracle_union_ceiling_r0": h3b_union_r0,
                "oracle_union_ceiling_post_repair": h3b_union_post,
                "capped_think_stage1_hit_cap": h3b_ct_outs.iter().filter(|o| o.stage1_hit_think_cap).count(),
                "capped_think_stage2_hit_cap": h3b_ct_outs.iter().filter(|o| o.stage2_hit_code_cap).count(),
                "capped_think_empty_truncations": h3b_ct_outs.iter().filter(|o| o.empty_code_truncation).count(),
            },
        },
        "combined_frontier_196": {
            "total": n_a + n_b,
            "qwen3_8b_passed": count_true(&comb_q),
            "qwen3_8b_pass_rate": (count_true(&comb_q) as f64) / ((n_a + n_b) as f64),
            "inkling_nothink_passed": count_true(&comb_i_nt),
            "inkling_nothink_pass_rate": (count_true(&comb_i_nt) as f64) / ((n_a + n_b) as f64),
            "compile_priority_ensemble_passed": count_true(&comb_e),
            "compile_priority_ensemble_pass_rate": (count_true(&comb_e) as f64) / ((n_a + n_b) as f64),
            "live_cross_model_diff_repair_passed": count_true(&comb_d),
            "live_cross_model_diff_repair_pass_rate": (count_true(&comb_d) as f64) / ((n_a + n_b) as f64),
            "paired_comparisons": {
                "diff_repair_vs_inkling_nothink": paired_mcnemar_report(
                    "h3_combined_diff_repair", &comb_d,
                    "h3_combined_inkling_nothink", &comb_i_nt,
                )?,
                "diff_repair_vs_qwen3": paired_mcnemar_report(
                    "h3_combined_diff_repair", &comb_d,
                    "h3_combined_qwen3", &comb_q,
                )?,
                "diff_repair_vs_ensemble": paired_mcnemar_report(
                    "h3_combined_diff_repair", &comb_d,
                    "h3_combined_ensemble", &comb_e,
                )?,
            },
        },
        "telemetry": {
            "qwen3": qwen3_tel,
            "inkling": inkling_tel,
        },
    }));
    assert_no_h3_host_leaks(&report)?;

    fs::create_dir_all(&cfg.run_root)?;
    let out_path = cfg
        .results_out
        .clone()
        .unwrap_or_else(|| cfg.run_root.join(HARD_FRONTIER_V3_RESULTS_FILE));
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&out_path, serde_json::to_string_pretty(&report)?)?;

    Ok(report)
}

// ---------------------------------------------------------------------------
// Unit Tests (Default-Off, Host-Leak Firewall, 2-Stage Think Formatting,
// Float-Aware Diff Fuzzer, Arbitration, SWE v2 Integrity)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_h3_default_off_and_cap_rejection() {
        let cfg = HardFrontierV3Config::default();
        assert!(!cfg.enabled);
        let rep = run_hard_frontier_v3(&cfg).expect("default-off report");
        assert_eq!(rep["enabled"].as_bool(), Some(false));
        assert_eq!(rep["alpha_spent"].as_f64(), Some(0.0));
        assert_eq!(rep["teacher_calls"].as_u64(), Some(0));
        assert_eq!(rep["optimizer_updates"].as_u64(), Some(0));
        assert_eq!(rep["cross_arm_memoization"].as_bool(), Some(false));
        assert_no_h3_host_leaks(&rep).expect("default-off report leak-free");

        let bad_cap = HardFrontierV3Config {
            enabled: true,
            cumulative_gpu_cap_secs: 1900.0,
            ..Default::default()
        };
        assert!(run_hard_frontier_v3(&bad_cap).is_err());
    }

    #[test]
    fn test_h3_host_leak_firewall_catches_paths_and_ips() {
        let clean = json!({"ok": true, "model": "Qwen/Qwen3-8B", "tasks": 196});
        assert!(assert_no_h3_host_leaks(&clean).is_ok());

        let leak_ip = json!({"url": format!("http://{}.{}.1.244:18090", 192, 168)});
        assert!(assert_no_h3_host_leaks(&leak_ip).is_err());

        let leak_home = json!({"dir": format!("/{}{}/alice/data", "ho", "me")});
        assert!(assert_no_h3_host_leaks(&leak_home).is_err());
    }

    #[test]
    fn test_h3_two_stage_capped_think_formatting_and_reassembly() {
        let s1 = format_h3_stage1_think_prompt("Fix bug in btree.rs", "0.1");
        assert!(s1.contains("Thinking effort level: 0.1"));
        assert!(s1.ends_with("<|message_model|><|content_thinking|>"));

        let s2 = format_h3_stage2_rust_prompt(&s1, "Bug is split_off(t-1).<|end_message|>extra");
        assert!(s2.contains("Bug is split_off(t-1).<|end_message|><|message_model|><|content_text|>```rust\n"));
        assert!(!s2.contains("extra"));

        let fenced = assemble_h3_stage2_rust_completion("pub fn foo() -> i32 { 42 }\n```\nDone!");
        assert_eq!(fenced, "```rust\npub fn foo() -> i32 { 42 }\n```");
        assert_eq!(extract_rust_code_block(&fenced), "pub fn foo() -> i32 { 42 }");
    }

    #[test]
    fn test_h3a_float_aware_zero_hidden_diff_fuzz() {
        let prompt = "def half(x: float) -> float:\n    \"\"\"Return x / 2.\n    >>> half(3.0)\n    1.5\n    \"\"\"\n";
        let cand_a = "def half(x: float) -> float:\n    return x / 2.0\n";
        let cand_b = "def half(x: float) -> float:\n    return x * 0.5\n";
        let cand_bad = "def half(x: float) -> float:\n    return x / 3.0\n";

        let r_agree = run_h3a_zero_hidden_diff_fuzz(
            prompt,
            "half",
            cand_a,
            Some(cand_b),
            8,
            DEFAULT_H3_PYTHON_BIN,
            Duration::from_secs(5),
            DEFAULT_H3_SANDBOX_MEM_MB,
        )
        .expect("agree fuzz");
        assert!(r_agree.a_syntax_ok && r_agree.b_syntax_ok);
        assert!(r_agree.a_public_ok && r_agree.b_public_ok);
        assert!(r_agree.agreed_all);

        let r_diff = run_h3a_zero_hidden_diff_fuzz(
            prompt,
            "half",
            cand_a,
            Some(cand_bad),
            8,
            DEFAULT_H3_PYTHON_BIN,
            Duration::from_secs(5),
            DEFAULT_H3_SANDBOX_MEM_MB,
        )
        .expect("diff fuzz");
        assert!(r_diff.a_public_ok);
        assert!(!r_diff.b_public_ok);
        assert!(!r_diff.agreed_all);
        assert!(r_diff.first_disagreement.is_some());
    }

    #[test]
    fn test_h3b_32_swe_crates_unique_and_distinct() {
        let tasks = build_h3b_all_32_tasks();
        assert_eq!(tasks.len(), 32);
        let ids: BTreeSet<&str> = tasks.iter().map(|t| t.task_id.as_str()).collect();
        assert_eq!(ids.len(), 32);
        assert!(tasks[..16].iter().all(|t| t.task_id.starts_with("h1c_")));
        assert!(tasks[16..].iter().all(|t| t.task_id.starts_with("h3b_")));
    }

    #[test]
    fn test_h3b_select_best_candidate_priority() {
        let ok_changed = H2CCompileCheck {
            compiled_lib: true,
            compiled_test: true,
            preserves_public_api: true,
            changed_from_buggy: true,
            error_diag: None,
        };
        let ok_unchanged = H2CCompileCheck {
            compiled_lib: true,
            compiled_test: true,
            preserves_public_api: true,
            changed_from_buggy: false,
            error_diag: None,
        };
        let fail_comp = H2CCompileCheck {
            compiled_lib: false,
            compiled_test: false,
            preserves_public_api: true,
            changed_from_buggy: true,
            error_diag: Some("err".into()),
        };

        let (lbl, code, _) = select_best_h3b_candidate(&[
            ("capped_think", "bad", &fail_comp),
            ("nothink", "unchanged", &ok_unchanged),
            ("qwen3", "good_fix", &ok_changed),
        ]);
        assert_eq!(lbl, "qwen3");
        assert_eq!(code, "good_fix");
    }
}
