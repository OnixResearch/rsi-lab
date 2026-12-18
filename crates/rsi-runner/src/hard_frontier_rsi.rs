#![forbid(unsafe_code)]

//! Wave H2 (`hard-frontier-rsi`): Hard Non-Saturated Frontier RSI on Wave H1's Exact `N = 88`
//! Suite (`HumanEval+` `48` + `compiler-lab` `24 × 128` + Multi-File Rust SWE `16`).
//!
//! Two coordinated scientific tracks strictly inside the binding `<= 1,800s` cumulative active
//! GPU cap across participating Sparks (target cap `<= 1,650s` with hard per-phase deadlines):
//!
//! - **Track H2-A — Full Live Multi-Round Counterexample-Guided Cross-Model Differential Repair
//!   (`Inkling-2-Mini <-> Qwen3-8B`) on `N = 88`:**
//!   1. Runs fresh deterministic Round-0 `Inkling-2-Mini` (`gb10-node-3`, `cache_prompt = false`)
//!      AND fresh deterministic Round-0 `Qwen3-8B` (`gb10-node-1`) **concurrently in parallel**.
//!   2. Runs genuinely active Round-1 (and optional Round-2 if disagreements remain & within
//!      budget) counterexample-guided differential repair on EVERY detected disagreement or
//!      compile/public-check failure with **ZERO hidden test peeking**:
//!      - H1-A: public docstring tests + signature/type-guided & randomized differential fuzzing
//!        producing concrete counterexample input `x` where `f_inkling(x) != f_qwen3(x)`.
//!      - H1-B: `rustc -O2` compile gate (capturing compiler errors) + 24-pair public 64-bit
//!        boundary & deterministic randomized differential fuzzing producing concrete `(a, b)`.
//!      - H1-C: real `rustc --crate-type=lib` + `rustc --test` compile/syntax gate + public API
//!        preservation check + public bug-report differential review.
//!   3. Compares **4 clean arms** on exact `N = 88` with exact 1-sided & 2-sided paired McNemar
//!      p-values:
//!      - `arm_h2_qwen3_8b` (fresh Round-0 baseline)
//!      - `arm_h2_inkling_2_mini` (fresh Round-0 baseline)
//!      - `arm_h2_compile_priority_ensemble` (zero-repair baseline: compile/public-check gated +
//!        `Inkling`-priority tie-break — isolates pure arbitration gain)
//!      - `arm_h2_live_cross_model_diff_repair` (live Round-1/2 counterexample-guided repair +
//!        monotonic check guard + `Inkling`-priority tie-break on unresolved ties)
//!
//! - **Track H2-B — Zero-Drift `24L -> 26L` Coding Sleep Consolidation on Live `RWKV7-G1j-1.5B`:**
//!   Curates a strictly disjoint DEV-only Python/Rust coding curriculum (`16` tasks = `12` train +
//!   `4` val; programmatically verified `0%` overlap with all `88` held-out H1 tasks), grows
//!   `RWKV7-G1j-1.5B` `24L -> 26L` with exact `birth_max_abs_logit_diff == 0.0`, consolidates via
//!   nullspace-orthogonal sparse expert + exact cached-`h_post` Woodbury/Cholesky `lm_head`
//!   updates (`3–6` exact updates, `12/12` general retention verified), and tests whether
//!   consolidated `26L RWKV-7` beats frozen `24L RWKV-7` on the exact `N = 88` frontier.
//!
//! Governance & Hygiene:
//! - Strictly default-off (`--enable-experiment`), `regime = "sleep_consolidation"`,
//!   `alpha_spent = 0.0`, `teacher_calls = 0`, exact `optimizer_updates` logged,
//!   `ground_truth_peeking = false`, `prompt_caching_disabled = true`, zero mutations to active
//!   ledgers/VAL/lockboxes/production bundle, zero host-local paths or IPs in code or reports.

use crate::backend::sort_json_value;
#[cfg(feature = "cuda")]
use crate::cross_model_lockbox::{Qwen3BatchCompleter, Qwen3LiveBatchClient};
#[cfg(any(feature = "cuda", test))]
use crate::cross_model_lockbox::ModelTelemetry;
use crate::grow_consolidate::{build_dev_retention_anchors, build_eval_retention_probes};
#[cfg(feature = "cuda")]
use crate::grow_consolidate::RetentionProbe;
#[cfg(feature = "cuda")]
use crate::hard_frontier_bench::{
    H1InklingHttpClient, assert_writable_h1_path, build_h1a_diff_repair_prompt,
    build_h1b_diff_repair_prompt, build_h1b_edge_vectors, build_h1c_swe_prompt,
    eval_h1a_candidate_python, eval_h1b_candidate_rust, eval_h1c_candidate_rust,
    extract_h1a_python_candidate, extract_rust_code_block,
};
#[cfg(any(feature = "cuda", test))]
use crate::hard_frontier_bench::H1TextCompleter;
use crate::hard_frontier_bench::{
    DEFAULT_H1_COMPILER_LAB_COMMIT, DEFAULT_H1_DATASET_DIR, DEFAULT_H1_MANIFEST_PATH,
    DEFAULT_H1_PYTHON_BIN, DEFAULT_H1_RUSTC_BIN, DEFAULT_H1_RUSTC_COMPILE_TIMEOUT_SECS,
    DEFAULT_H1_SANDBOX_MEM_MB, DEFAULT_H1_SUBPROCESS_TIMEOUT_SECS, H1ADiffDisagreement, H1BTask,
    H1CTask, HumanEvalPlusTask, assert_no_h1_host_leaks, build_h1a_python_prompt,
    build_h1b_rust_prompt, build_h1b_tasks, build_h1c_tasks, load_h1a_tasks, run_sandboxed_process,
    validate_safe_rust_candidate,
};
#[cfg(feature = "cuda")]
use crate::hybrid_mix::{
    CapturedTokenSample, capture_probe_logits, capture_token_samples, cholesky_solve_multi,
    orthonormal_subspace_basis, project_orthogonal, retention_chat_prompt,
    rwkv7_teacher_forced_nll_batch, set_expert_slot,
};
#[cfg(feature = "cuda")]
use crate::latent_comms::f32_to_bf16_rne;
#[cfg(feature = "cuda")]
use crate::rwkv_walls::Rwkv7GpuSolver;
#[cfg(any(feature = "cuda", test))]
use crate::skill_cache::LlmSolveOutput;
#[cfg(feature = "cuda")]
use crate::skill_cache::parse_llm_integer_answer;
use anyhow::{Context, Result, bail};
#[cfg(any(feature = "cuda", test))]
use rsi_governance::stats::paired_mcnemar_exact;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
#[cfg(feature = "cuda")]
use std::collections::BTreeMap;
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
#[cfg(any(feature = "cuda", test))]
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

#[cfg(feature = "cuda")]
use swarm_cuda::max_abs_diff;

pub const HARD_FRONTIER_RSI_FORMAT: &str = "rwkv-clm-hard-frontier-rsi/1";
pub const HARD_FRONTIER_RSI_RESULTS_FILE: &str = "WAVE_H2_HARD_FRONTIER_RSI_RESULTS.json";
pub const HARD_FRONTIER_H2B_RESULTS_FILE: &str = "WAVE_H2B_RWKV7_CODING_SLEEP_RESULTS.json";
pub const DEFAULT_H2_RUN_ROOT: &str = "runs/wave-h2/20261129-hard-frontier-rsi";
pub const DEFAULT_H2B_RUN_ROOT: &str = "runs/wave-h2b/20261129-rwkv7-coding-sleep";
pub const DEFAULT_H2_DATASET_DIR: &str = DEFAULT_H1_DATASET_DIR;
pub const DEFAULT_H2_MANIFEST_PATH: &str = DEFAULT_H1_MANIFEST_PATH;
pub const DEFAULT_H2_CUMULATIVE_GPU_CAP_SECS: f64 = 1650.0;
pub const DEFAULT_H2_DEV_GPU_HARD_CAP_SECS: f64 = 1800.0;
pub const DEFAULT_H2_TRACK_B_GPU_BUDGET_SECS: f64 = 350.0;
pub const DEFAULT_H2_SUBPROCESS_TIMEOUT_SECS: u64 = DEFAULT_H1_SUBPROCESS_TIMEOUT_SECS;
pub const DEFAULT_H2_RUSTC_COMPILE_TIMEOUT_SECS: u64 = DEFAULT_H1_RUSTC_COMPILE_TIMEOUT_SECS;
pub const DEFAULT_H2_SANDBOX_MEM_MB: u64 = DEFAULT_H1_SANDBOX_MEM_MB;
pub const DEFAULT_H2_MAX_NEW_TOKENS: usize = 640;
pub const DEFAULT_H2_RWKV7_MAX_NEW_TOKENS: usize = 448;
pub const DEFAULT_H2_RWKV7_BATCH_SIZE: usize = 16;
pub const DEFAULT_H2_INKLING_PARALLEL_SLOTS: usize = 8;
pub const DEFAULT_H2_QWEN3_BATCH_SIZE: usize = 8;
pub const DEFAULT_H2_DIFF_FUZZ_PROBES: usize = 24;
pub const DEFAULT_H2_MAX_REPAIR_ROUNDS: usize = 2;
pub const DEFAULT_H2_EXPERT_HIDDEN_DIM: usize = 256;
pub const DEFAULT_H2_LM_HEAD_ROUNDS: usize = 4;
pub const DEFAULT_H2_SEED: u64 = 20_261_129_802;
pub const DEFAULT_H2_PYTHON_BIN: &str = DEFAULT_H1_PYTHON_BIN;
pub const DEFAULT_H2_RUSTC_BIN: &str = DEFAULT_H1_RUSTC_BIN;

pub const ARM_H2_QWEN3_8B: &str = "arm_h2_qwen3_8b";
pub const ARM_H2_INKLING_2_MINI: &str = "arm_h2_inkling_2_mini";
pub const ARM_H2_COMPILE_PRIORITY_ENSEMBLE: &str = "arm_h2_compile_priority_ensemble";
pub const ARM_H2_LIVE_CROSS_MODEL_DIFF_REPAIR: &str = "arm_h2_live_cross_model_diff_repair";
pub const ARM_H2B_RWKV7_FROZEN_24L: &str = "arm_h2b_rwkv7_frozen_24l";
pub const ARM_H2B_RWKV7_SLEEP_26L: &str = "arm_h2b_rwkv7_sleep_26l";

static H2_SANDBOX_COUNTER: AtomicU64 = AtomicU64::new(0);

// ---------------------------------------------------------------------------
// Configuration, Default-Off Contract & Path/IP Leak Firewall
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardFrontierRsiConfig {
    pub enabled: bool,
    pub pre_gpu_only: bool,
    pub skip_track_b: bool,
    pub track_h2b_only: bool,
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
    pub rwkv7_batch_size: usize,
    pub inkling_parallel_slots: usize,
    pub qwen3_batch_size: usize,
    pub diff_fuzz_probes: usize,
    pub max_repair_rounds: usize,
    pub expert_hidden_dim: usize,
    pub lm_head_rounds: usize,
    pub seed: u64,
    pub subprocess_timeout_secs: u64,
    pub rustc_compile_timeout_secs: u64,
    pub sandbox_mem_mb: u64,
    pub cumulative_gpu_cap_secs: f64,
    pub track_b_gpu_budget_secs: f64,
    pub python_bin: String,
    pub rustc_bin: String,
    pub rsilab_commit: String,
    pub rwkv7_model_name: String,
    pub qwen3_model_name: String,
    pub inkling_model_name: String,
}

impl Default for HardFrontierRsiConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            pre_gpu_only: false,
            skip_track_b: false,
            track_h2b_only: false,
            run_root: PathBuf::from(DEFAULT_H2_RUN_ROOT),
            results_out: None,
            dataset_dir: PathBuf::from(DEFAULT_H2_DATASET_DIR),
            manifest_path: PathBuf::from(DEFAULT_H2_MANIFEST_PATH),
            rwkv7_dir: None,
            qwen3_dir: None,
            llama_url: None,
            max_rwkv7_layers: None,
            max_qwen3_layers: None,
            require_cuda: true,
            max_new_tokens: DEFAULT_H2_MAX_NEW_TOKENS,
            rwkv7_max_new_tokens: DEFAULT_H2_RWKV7_MAX_NEW_TOKENS,
            rwkv7_batch_size: DEFAULT_H2_RWKV7_BATCH_SIZE,
            inkling_parallel_slots: DEFAULT_H2_INKLING_PARALLEL_SLOTS,
            qwen3_batch_size: DEFAULT_H2_QWEN3_BATCH_SIZE,
            diff_fuzz_probes: DEFAULT_H2_DIFF_FUZZ_PROBES,
            max_repair_rounds: DEFAULT_H2_MAX_REPAIR_ROUNDS,
            expert_hidden_dim: DEFAULT_H2_EXPERT_HIDDEN_DIM,
            lm_head_rounds: DEFAULT_H2_LM_HEAD_ROUNDS,
            seed: DEFAULT_H2_SEED,
            subprocess_timeout_secs: DEFAULT_H2_SUBPROCESS_TIMEOUT_SECS,
            rustc_compile_timeout_secs: DEFAULT_H2_RUSTC_COMPILE_TIMEOUT_SECS,
            sandbox_mem_mb: DEFAULT_H2_SANDBOX_MEM_MB,
            cumulative_gpu_cap_secs: DEFAULT_H2_CUMULATIVE_GPU_CAP_SECS,
            track_b_gpu_budget_secs: DEFAULT_H2_TRACK_B_GPU_BUDGET_SECS,
            python_bin: DEFAULT_H2_PYTHON_BIN.into(),
            rustc_bin: DEFAULT_H2_RUSTC_BIN.into(),
            rsilab_commit: "unpinned".into(),
            rwkv7_model_name: "RWKV7-G1j-1.5B (BF16 safetensors)".into(),
            qwen3_model_name: "Qwen/Qwen3-8B (BF16 safetensors)".into(),
            inkling_model_name: "Inkling-2-Mini-UD-Q4_K_M.gguf".into(),
        }
    }
}

pub fn disabled_report() -> Value {
    sort_json_value(&json!({
        "format": HARD_FRONTIER_RSI_FORMAT,
        "status": "disabled_default_off",
        "enabled": false,
        "regime": "sleep_consolidation",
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
            "h2_a_live_cross_model_diff_repair": "disabled",
            "h2_b_rwkv7_24l_to_26l_coding_sleep": "disabled"
        }
    }))
}

pub fn assert_no_h2_host_leaks(report: &Value) -> Result<()> {
    assert_no_h1_host_leaks(report)?;
    let serialized = serde_json::to_string(report)?;
    let forbidden_patterns = [
        concat!("127", ".", "0", ".", "0", ".", "1"),
        concat!("http://", "10", "."),
        concat!("spark", "-", "0002"),
        concat!("spark", "-", "0003"),
        concat!("spark", "-", "0001"),
    ];
    for forbidden in forbidden_patterns {
        if serialized.contains(forbidden) {
            bail!("Wave H2 report contains forbidden host-local path, hostname, or IP '{forbidden}'");
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Isolated Temp Sandbox Directory & Utilities
// ---------------------------------------------------------------------------

struct H2TempSandboxDir {
    path: PathBuf,
}

impl H2TempSandboxDir {
    fn new(prefix: &str) -> Result<Self> {
        let seq = H2_SANDBOX_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("rsi_h2_{prefix}_{pid}_{seq}"));
        if path.exists() {
            let _ = fs::remove_dir_all(&path);
        }
        fs::create_dir_all(&path)
            .with_context(|| format!("create H2 sandbox dir {}", path.display()))?;
        Ok(Self { path })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for H2TempSandboxDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn normalize_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn truncate_diag(s: &str, max_chars: usize) -> String {
    let trimmed = s.trim();
    if trimmed.chars().count() <= max_chars {
        trimmed.to_string()
    } else {
        let head: String = trimmed.chars().take(max_chars).collect();
        format!("{head}...(truncated)")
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
        out.push(slot.ok_or_else(|| anyhow::anyhow!("missing Inkling worker slot"))??);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Track H2-A: Upgraded Zero-Hidden-Test Differential Fuzzers & Repair Prompts
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct H2ADiffFuzzResult {
    pub a_syntax_ok: bool,
    pub b_syntax_ok: bool,
    pub a_public_ok: bool,
    pub b_public_ok: bool,
    pub a_public_failure: Option<String>,
    pub b_public_failure: Option<String>,
    pub public_checks_found: usize,
    pub probes_tested: usize,
    pub agreed_all: bool,
    pub first_disagreement: Option<H1ADiffDisagreement>,
    pub timed_out: bool,
}

/// Upgraded zero-hidden-test Python public-doctest + signature/type-guided & randomized
/// differential fuzzer for Track H2-A. Receives ONLY the official public docstring prompt
/// and candidate code(s) — ZERO hidden test cases, ZERO `base_input`/`plus_input`/`test`!
const H2A_PYTHON_DIFF_FUZZ_SCRIPT: &str = r##"
import ast, copy, inspect, json, os, random, re, resource, signal, socket, subprocess, sys, urllib.request, http.client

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
    raise PermissionError("network and subprocess execution disabled in H2 sandbox")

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
        if (type(val) is bool) != (type(exp) is bool) or val != exp:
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
pub fn run_h2a_zero_hidden_diff_fuzz(
    official_prompt: &str,
    entry_point: &str,
    cand_a: &str,
    cand_b: Option<&str>,
    num_probes: usize,
    python_bin: &str,
    timeout: Duration,
    mem_mb: u64,
) -> Result<H2ADiffFuzzResult> {
    let sandbox = H2TempSandboxDir::new("h2a_fuzz")?;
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
        &["-I", "-c", H2A_PYTHON_DIFF_FUZZ_SCRIPT],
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

pub fn build_h2a_public_failure_repair_prompt(
    official_prompt: &str,
    own_code: &str,
    own_failure: Option<&str>,
    peer_code: &str,
    peer_public_ok: bool,
) -> String {
    let fail_desc = own_failure.unwrap_or("failed syntax or public docstring verification");
    let peer_status = if peer_public_ok {
        "passed syntax and public docstring checks"
    } else {
        "also had public-check or syntax issues"
    };
    format!(
        "Fix the Python implementation below.\n\
         Your previous candidate failed a public docstring or syntax check ({fail_desc}), while an independent alternative candidate ({peer_status}) is shown for cross-check.\n\
         Verify EVERY edge case in the docstring carefully and return ONLY a single corrected ```python ... ``` code block.\n\n\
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
         ```\n"
    )
}

/// Build 24 deterministic public 64-bit boundary + SplitMix64 differential probes for H1-B
/// (strictly independent of the 128 hidden oracle edge vectors in `build_h1b_edge_vectors()`!).
pub fn build_h2b_public_diff_probes() -> Vec<(u64, u64)> {
    let mut probes = vec![
        (0, 0),
        (1, 0),
        (0, 1),
        (1, 1),
        (42, 7),
        (u64::MAX, 1),
        (u64::MAX, u64::MAX),
        (i64::MIN as u64, u64::MAX),
        (i64::MAX as u64, 31),
        (0x0123_4567_89AB_CDEF, 63),
        (0x5555_5555_5555_5555, 0xAAAA_AAAA_AAAA_AAAA),
        (1u64 << 32, 32),
    ];
    let mut seed = 0x4832_4246_555A_0001u64;
    let mut next_u64 = || {
        seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    for _ in 0..12 {
        probes.push((next_u64(), next_u64()));
    }
    probes
}

#[derive(Debug, Clone)]
pub struct H2BProbeRun {
    pub compiled: bool,
    pub outputs: Option<Vec<u64>>,
    pub error_diag: Option<String>,
}

pub fn compile_and_run_h2b_probes(
    candidate_code: &str,
    probes: &[(u64, u64)],
    rustc_bin: &str,
    compile_timeout: Duration,
    exec_timeout: Duration,
    mem_mb: u64,
) -> Result<H2BProbeRun> {
    if let Err(e) = validate_safe_rust_candidate(candidate_code) {
        return Ok(H2BProbeRun {
            compiled: false,
            outputs: None,
            error_diag: Some(format!("safety_rejected: {e}")),
        });
    }
    let sandbox = H2TempSandboxDir::new("h2b_probe")?;
    let mut vec_lit = String::new();
    for &(x, y) in probes {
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
    fs::write(sandbox.path().join("main.rs"), harness)?;

    let compile_res = run_sandboxed_process(
        rustc_bin,
        &[
            "--edition=2021",
            "-C",
            "opt-level=2",
            "main.rs",
            "-o",
            "h2b_bin",
        ],
        sandbox.path(),
        None,
        compile_timeout,
        None,
    )?;
    if compile_res.timed_out {
        return Ok(H2BProbeRun {
            compiled: false,
            outputs: None,
            error_diag: Some("rustc compile timed out".into()),
        });
    }
    if !compile_res.success {
        return Ok(H2BProbeRun {
            compiled: false,
            outputs: None,
            error_diag: Some(truncate_diag(&compile_res.stderr, 480)),
        });
    }

    let bin_str = sandbox
        .path()
        .join("h2b_bin")
        .to_string_lossy()
        .to_string();
    let run_res = run_sandboxed_process(
        &bin_str,
        &[],
        sandbox.path(),
        None,
        exec_timeout,
        Some(mem_mb),
    )?;
    if run_res.timed_out {
        return Ok(H2BProbeRun {
            compiled: true,
            outputs: None,
            error_diag: Some("runtime execution timed out on public probes".into()),
        });
    }
    if !run_res.success {
        return Ok(H2BProbeRun {
            compiled: true,
            outputs: None,
            error_diag: Some(format!(
                "runtime panic/error (rc={:?}): {}",
                run_res.exit_code,
                truncate_diag(&run_res.stderr, 320)
            )),
        });
    }
    let mut outputs = Vec::with_capacity(probes.len());
    for line in run_res.stdout.lines() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        match t.parse::<u64>() {
            Ok(v) => outputs.push(v),
            Err(_) => {
                return Ok(H2BProbeRun {
                    compiled: true,
                    outputs: None,
                    error_diag: Some("malformed output".into()),
                });
            }
        }
    }
    if outputs.len() != probes.len() {
        return Ok(H2BProbeRun {
            compiled: true,
            outputs: None,
            error_diag: Some("output count mismatch".into()),
        });
    }
    Ok(H2BProbeRun {
        compiled: true,
        outputs: Some(outputs),
        error_diag: None,
    })
}

pub fn build_h2b_compile_repair_prompt(
    spec: &str,
    own_code: &str,
    own_error: &str,
    peer_code: &str,
    peer_compiled: bool,
) -> String {
    let peer_note = if peer_compiled {
        "compiled and ran cleanly on synthetic probes"
    } else {
        "also failed compilation or runtime checks"
    };
    format!(
        "Fix your pure-Rust `pub fn solve(x: u64, y: u64) -> u64` implementation.\n\
         Your previous candidate failed compilation or panicked on synthetic edge-case probes.\n\
         Use `#![forbid(unsafe_code)]`-safe Rust with explicit wrapping/overflow-safe arithmetic.\n\
         Return ONLY a single corrected ```rust ... ``` code block.\n\n\
         Specification:\n\
         {spec}\n\n\
         Your previous candidate:\n\
         ```rust\n\
         {own_code}\n\
         ```\n\n\
         Compiler/runtime diagnostic:\n\
         {own_error}\n\n\
         Alternative candidate ({peer_note}):\n\
         ```rust\n\
         {peer_code}\n\
         ```\n"
    )
}

#[derive(Debug, Clone)]
pub struct H2CCompileCheck {
    pub compiled_lib: bool,
    pub compiled_test: bool,
    pub preserves_public_api: bool,
    pub changed_from_buggy: bool,
    pub error_diag: Option<String>,
}

impl H2CCompileCheck {
    pub fn passed_public_gate(&self) -> bool {
        self.compiled_lib && self.compiled_test && self.preserves_public_api
    }
}

/// Extract declared `pub fn <name>`, `pub struct <name>`, `pub enum <name>` identifiers from
/// a Rust source file to verify a candidate patch preserves the public module surface.
pub fn extract_pub_rust_items(src: &str) -> BTreeSet<String> {
    let mut items = BTreeSet::new();
    for line in src.lines() {
        let t = line.trim();
        for prefix in ["pub fn ", "pub struct ", "pub enum "] {
            if let Some(rest) = t.strip_prefix(prefix) {
                let ident: String = rest
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect();
                if !ident.is_empty() {
                    items.insert(format!("{prefix}{ident}"));
                }
            }
        }
    }
    items
}

/// Zero-hidden-test compile & public-API gate for Track H1-C using real `rustc --crate-type=lib`
/// AND `rustc --test` (strictly WITHOUT `hidden_tests.rs` or `golden_target_source`!).
pub fn check_h2c_public_compile_gate(
    task: &H1CTask,
    candidate_target_source: &str,
    rustc_bin: &str,
    compile_timeout: Duration,
) -> Result<H2CCompileCheck> {
    if let Err(e) = validate_safe_rust_candidate(candidate_target_source) {
        return Ok(H2CCompileCheck {
            compiled_lib: false,
            compiled_test: false,
            preserves_public_api: false,
            changed_from_buggy: normalize_ws(candidate_target_source)
                != normalize_ws(&task.buggy_target_source),
            error_diag: Some(format!("safety_rejected: {e}")),
        });
    }
    let expected_items = extract_pub_rust_items(&task.buggy_target_source);
    let cand_items = extract_pub_rust_items(candidate_target_source);
    let preserves_public_api = expected_items.is_subset(&cand_items);
    let changed_from_buggy =
        normalize_ws(candidate_target_source) != normalize_ws(&task.buggy_target_source);

    let sandbox = H2TempSandboxDir::new("h2c_chk")?;
    let lib_rs = format!(
        "#![forbid(unsafe_code)]\n\
         #![allow(dead_code, unused_variables, unused_imports)]\n\
         pub mod {};\n\
         pub mod {};\n",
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

    let lib_res = run_sandboxed_process(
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
    )?;
    if !lib_res.success {
        return Ok(H2CCompileCheck {
            compiled_lib: false,
            compiled_test: false,
            preserves_public_api,
            changed_from_buggy,
            error_diag: Some(if lib_res.timed_out {
                "rustc --crate-type=lib timed out".into()
            } else {
                truncate_diag(&lib_res.stderr, 480)
            }),
        });
    }

    let test_res = run_sandboxed_process(
        rustc_bin,
        &["--edition=2021", "--test", "lib.rs", "-o", "chk_test_bin"],
        sandbox.path(),
        None,
        compile_timeout,
        None,
    )?;
    let error_diag = if !test_res.success {
        Some(if test_res.timed_out {
            "rustc --test timed out".into()
        } else {
            truncate_diag(&test_res.stderr, 480)
        })
    } else if !preserves_public_api {
        let missing: Vec<String> = expected_items.difference(&cand_items).cloned().collect();
        Some(format!("missing public API items: {}", missing.join(", ")))
    } else {
        None
    };

    Ok(H2CCompileCheck {
        compiled_lib: true,
        compiled_test: test_res.success,
        preserves_public_api,
        changed_from_buggy,
        error_diag,
    })
}

pub fn build_h2c_diff_repair_prompt(
    task: &H1CTask,
    own_code: &str,
    own_chk: &H2CCompileCheck,
    peer_code: &str,
    peer_chk: &H2CCompileCheck,
) -> String {
    let own_status = if own_chk.passed_public_gate() {
        "compiled cleanly (lib + test + public API preserved)".to_string()
    } else {
        format!(
            "FAILED public compile/API gate: {}",
            own_chk.error_diag.as_deref().unwrap_or("compile error")
        )
    };
    let peer_status = if peer_chk.passed_public_gate() {
        "compiled cleanly (lib + test + public API preserved)".to_string()
    } else {
        format!(
            "FAILED public compile/API gate: {}",
            peer_chk.error_diag.as_deref().unwrap_or("compile error")
        )
    };
    format!(
        "Review and fix the Rust module `{target_mod}.rs` below.\n\
         Two independent candidate patches were generated for the bug report. Compare BOTH patches carefully against EVERY bug symptom, docstring invariant, overflow/boundary corner case, and public API signature.\n\
         Keep `#![forbid(unsafe_code)]` safety and ALL existing public structs, enums, and method signatures intact.\n\
         Return ONLY a single ```rust ... ``` code block containing the complete corrected `{target_mod}.rs`.\n\n\
         Support module (`{support_mod}.rs`, read-only):\n\
         ```rust\n\
         {support_src}\n\
         ```\n\n\
         Original buggy module (`{target_mod}.rs`):\n\
         ```rust\n\
         {buggy_src}\n\
         ```\n\n\
         Bug report:\n\
         {bug_report}\n\n\
         Your previous candidate ({own_status}):\n\
         ```rust\n\
         {own_code}\n\
         ```\n\n\
         Alternative candidate ({peer_status}):\n\
         ```rust\n\
         {peer_code}\n\
         ```\n",
        target_mod = task.target_mod,
        support_mod = task.support_mod,
        support_src = task.support_source,
        buggy_src = task.buggy_target_source,
        bug_report = task.bug_report,
    )
}

// ---------------------------------------------------------------------------
// Track H2-B: Strictly Disjoint DEV-Only Python & Rust Coding Curriculum
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct H2BDevTask {
    pub task_id: String,
    pub split: String, // "dev_train" or "dev_val"
    pub lang: String,  // "python" or "rust"
    pub fn_name: String,
    pub user_prompt: String,
    pub target_completion: String,
    pub self_test_code: String,
}

pub fn build_h2b_dev_coding_curriculum() -> Vec<H2BDevTask> {
    let py_task = |task_id: &str,
                   split: &str,
                   fn_name: &str,
                   docstring_prompt: &str,
                   ref_code: &str,
                   self_test: &str|
     -> H2BDevTask {
        H2BDevTask {
            task_id: task_id.into(),
            split: split.into(),
            lang: "python".into(),
            fn_name: fn_name.into(),
            user_prompt: build_h1a_python_prompt(docstring_prompt),
            target_completion: format!("```python\n{}\n```", ref_code.trim()),
            self_test_code: format!("{}\n\n{}\n", ref_code.trim(), self_test.trim()),
        }
    };

    let rs_task = |task_id: &str,
                   split: &str,
                   fn_name: &str,
                   spec: &str,
                   ref_code: &str,
                   expected_check: &str|
     -> H2BDevTask {
        H2BDevTask {
            task_id: task_id.into(),
            split: split.into(),
            lang: "rust".into(),
            fn_name: fn_name.into(),
            user_prompt: build_h1b_rust_prompt(spec),
            target_completion: format!("```rust\n{}\n```", ref_code.trim()),
            self_test_code: format!("{}\n\n{}\n", ref_code.trim(), expected_check.trim()),
        }
    };

    vec![
        // --- 6 DEV-train Python tasks (strictly disjoint from all 164 HumanEval+ tasks) ---
        py_task(
            "h2b_dev_py_01_rle_pairs",
            "dev_train",
            "h2dev_rle_pairs",
            "def h2dev_rle_pairs(s: str) -> list:\n    \"\"\"Return run-length encoded (char, count) tuples for consecutive equal characters in s.\n    >>> h2dev_rle_pairs('aaabb')\n    [('a', 3), ('b', 2)]\n    >>> h2dev_rle_pairs('')\n    []\n    \"\"\"\n",
            "def h2dev_rle_pairs(s: str) -> list:\n    if not s:\n        return []\n    out = []\n    cur = s[0]\n    cnt = 1\n    for ch in s[1:]:\n        if ch == cur:\n            cnt += 1\n        else:\n            out.append((cur, cnt))\n            cur = ch\n            cnt = 1\n    out.append((cur, cnt))\n    return out",
            "assert h2dev_rle_pairs('') == []\nassert h2dev_rle_pairs('a') == [('a', 1)]\nassert h2dev_rle_pairs('aaabbcc') == [('a', 3), ('b', 2), ('c', 2)]",
        ),
        py_task(
            "h2b_dev_py_02_strict_peak_count",
            "dev_train",
            "h2dev_strict_peak_count",
            "def h2dev_strict_peak_count(nums: list) -> int:\n    \"\"\"Count interior indices i (0 < i < len(nums)-1) where nums[i] > nums[i-1] and nums[i] > nums[i+1].\n    >>> h2dev_strict_peak_count([1, 3, 2, 4, 1])\n    2\n    >>> h2dev_strict_peak_count([1, 2])\n    0\n    \"\"\"\n",
            "def h2dev_strict_peak_count(nums: list) -> int:\n    if len(nums) < 3:\n        return 0\n    total = 0\n    for i in range(1, len(nums) - 1):\n        if nums[i] > nums[i - 1] and nums[i] > nums[i + 1]:\n            total += 1\n    return total",
            "assert h2dev_strict_peak_count([]) == 0\nassert h2dev_strict_peak_count([1, 3, 2, 4, 1]) == 2\nassert h2dev_strict_peak_count([2, 2, 2]) == 0",
        ),
        py_task(
            "h2b_dev_py_03_max_drawdown",
            "dev_train",
            "h2dev_max_drawdown",
            "def h2dev_max_drawdown(prices: list) -> int:\n    \"\"\"Return the maximum peak-to-later-trough drop (max(prices[i] - prices[j]) for i <= j), or 0 if empty.\n    >>> h2dev_max_drawdown([10, 7, 12, 5, 8])\n    7\n    >>> h2dev_max_drawdown([1, 2, 3])\n    0\n    \"\"\"\n",
            "def h2dev_max_drawdown(prices: list) -> int:\n    if not prices:\n        return 0\n    peak = prices[0]\n    best = 0\n    for p in prices:\n        if p > peak:\n            peak = p\n        drop = peak - p\n        if drop > best:\n            best = drop\n    return best",
            "assert h2dev_max_drawdown([]) == 0\nassert h2dev_max_drawdown([10, 7, 12, 5, 8]) == 7\nassert h2dev_max_drawdown([1, 2, 3]) == 0",
        ),
        py_task(
            "h2b_dev_py_04_bracket_max_depth",
            "dev_train",
            "h2dev_bracket_max_depth",
            "def h2dev_bracket_max_depth(expr: str) -> int:\n    \"\"\"Return max nesting depth of balanced parentheses '()' in expr, or -1 if unbalanced.\n    >>> h2dev_bracket_max_depth('(a+(b*c))')\n    2\n    >>> h2dev_bracket_max_depth(')(')\n    -1\n    \"\"\"\n",
            "def h2dev_bracket_max_depth(expr: str) -> int:\n    depth = 0\n    best = 0\n    for ch in expr:\n        if ch == '(':\n            depth += 1\n            if depth > best:\n                best = depth\n        elif ch == ')':\n            depth -= 1\n            if depth < 0:\n                return -1\n    return best if depth == 0 else -1",
            "assert h2dev_bracket_max_depth('') == 0\nassert h2dev_bracket_max_depth('(a+(b*c))') == 2\nassert h2dev_bracket_max_depth(')(') == -1\nassert h2dev_bracket_max_depth('((') == -1",
        ),
        py_task(
            "h2b_dev_py_05_digit_root_steps",
            "dev_train",
            "h2dev_digit_root_steps",
            "def h2dev_digit_root_steps(n: int) -> tuple:\n    \"\"\"Repeatedly sum decimal digits of abs(n) until a single digit remains; return (digit_root, steps).\n    >>> h2dev_digit_root_steps(9875)\n    (2, 3)\n    >>> h2dev_digit_root_steps(7)\n    (7, 0)\n    \"\"\"\n",
            "def h2dev_digit_root_steps(n: int) -> tuple:\n    x = abs(n)\n    steps = 0\n    while x >= 10:\n        x = sum(int(d) for d in str(x))\n        steps += 1\n    return (x, steps)",
            "assert h2dev_digit_root_steps(0) == (0, 0)\nassert h2dev_digit_root_steps(9875) == (2, 3)\nassert h2dev_digit_root_steps(-99) == (9, 2)",
        ),
        py_task(
            "h2b_dev_py_06_merge_sorted_dedup",
            "dev_train",
            "h2dev_merge_sorted_dedup",
            "def h2dev_merge_sorted_dedup(a: list, b: list) -> list:\n    \"\"\"Merge two sorted lists of integers into one sorted list with duplicates removed.\n    >>> h2dev_merge_sorted_dedup([1, 2, 2, 5], [2, 3, 5, 6])\n    [1, 2, 3, 5, 6]\n    \"\"\"\n",
            "def h2dev_merge_sorted_dedup(a: list, b: list) -> list:\n    out = []\n    i = 0\n    j = 0\n    while i < len(a) or j < len(b):\n        if j == len(b) or (i < len(a) and a[i] <= b[j]):\n            val = a[i]\n            i += 1\n        else:\n            val = b[j]\n            j += 1\n        if not out or out[-1] != val:\n            out.append(val)\n    return out",
            "assert h2dev_merge_sorted_dedup([], []) == []\nassert h2dev_merge_sorted_dedup([1, 2, 2, 5], [2, 3, 5, 6]) == [1, 2, 3, 5, 6]",
        ),
        // --- 6 DEV-train Rust 64-bit wrapping/bit-twiddling tasks (disjoint from all 24 H1-B) ---
        rs_task(
            "h2b_dev_rs_01_wrapping_rot_mix",
            "dev_train",
            "h2dev_wrapping_rot_mix",
            "Let `s = (y & 63) as u32`. Compute `a = x.rotate_left(s).wrapping_add(y)` and `b = y.rotate_right(s).wrapping_sub(x)`. Return `a ^ b.wrapping_mul(3)`.",
            "pub fn solve(x: u64, y: u64) -> u64 {\n    let s = (y & 63) as u32;\n    let a = x.rotate_left(s).wrapping_add(y);\n    let b = y.rotate_right(s).wrapping_sub(x);\n    a ^ b.wrapping_mul(3)\n}",
            "fn main() {\n    assert_eq!(solve(0, 0), 0);\n    assert_eq!(solve(u64::MAX, 1), (u64::MAX.rotate_left(1).wrapping_add(1)) ^ (1u64.rotate_right(1).wrapping_sub(u64::MAX)).wrapping_mul(3));\n}",
        ),
        rs_task(
            "h2b_dev_rs_02_popcount_diff_shift",
            "dev_train",
            "h2dev_popcount_diff_shift",
            "Compute `px = x.count_ones() as u64` and `py = y.count_ones() as u64`. Let `diff = px.abs_diff(py)`. Return `(x ^ y).rotate_left((diff & 63) as u32).wrapping_add(px.wrapping_mul(py))`.",
            "pub fn solve(x: u64, y: u64) -> u64 {\n    let px = x.count_ones() as u64;\n    let py = y.count_ones() as u64;\n    let diff = px.abs_diff(py);\n    (x ^ y).rotate_left((diff & 63) as u32).wrapping_add(px.wrapping_mul(py))\n}",
            "fn main() {\n    assert_eq!(solve(0, 0), 0);\n    assert_eq!(solve(0xFF, 0x0F), (0xF0u64).rotate_left(4).wrapping_add(32));\n}",
        ),
        rs_task(
            "h2b_dev_rs_03_byte_swap_lane_xor",
            "dev_train",
            "h2dev_byte_swap_lane_xor",
            "Reverse the byte order of `x` (`sx = x.swap_bytes()`) and `y` (`sy = y.swap_bytes()`). Return `sx.wrapping_add(sy) ^ (x.wrapping_sub(y)).rotate_left(11)`.",
            "pub fn solve(x: u64, y: u64) -> u64 {\n    let sx = x.swap_bytes();\n    let sy = y.swap_bytes();\n    sx.wrapping_add(sy) ^ x.wrapping_sub(y).rotate_left(11)\n}",
            "fn main() {\n    assert_eq!(solve(0, 0), 0);\n    assert_eq!(solve(0x0102_0304_0506_0708, 1), 0x0102_0304_0506_0708u64.swap_bytes().wrapping_add(1u64.swap_bytes()) ^ 0x0102_0304_0506_0707u64.rotate_left(11));\n}",
        ),
        rs_task(
            "h2b_dev_rs_04_lz_tz_pack_mix",
            "dev_train",
            "h2dev_lz_tz_pack_mix",
            "Pack four 16-bit counts into one `u64`: bits `0..16` = `x.leading_zeros() as u64`, bits `16..32` = `x.trailing_zeros() as u64`, bits `32..48` = `y.leading_zeros() as u64`, bits `48..64` = `y.trailing_zeros() as u64`. Return that packed word XOR `(x & y)`.",
            "pub fn solve(x: u64, y: u64) -> u64 {\n    let p = (x.leading_zeros() as u64)\n        | ((x.trailing_zeros() as u64) << 16)\n        | ((y.leading_zeros() as u64) << 32)\n        | ((y.trailing_zeros() as u64) << 48);\n    p ^ (x & y)\n}",
            "fn main() {\n    assert_eq!(solve(0, 0), 64 | (64 << 16) | (64 << 32) | (64 << 48));\n    assert_eq!(solve(1, 1), (63 | (63 << 32)) ^ 1);\n}",
        ),
        rs_task(
            "h2b_dev_rs_05_nibble_swap_fold",
            "dev_train",
            "h2dev_nibble_swap_fold",
            "Swap the upper and lower 4-bit nibbles of every byte in `x` (`((x & 0x0F0F_0F0F_0F0F_0F0F) << 4) | ((x & 0xF0F0_F0F0_F0F0_F0F0) >> 4)`). Return that value wrapping-added to `y.reverse_bits()`.",
            "pub fn solve(x: u64, y: u64) -> u64 {\n    let swapped = ((x & 0x0F0F_0F0F_0F0F_0F0F) << 4) | ((x & 0xF0F0_F0F0_F0F0_F0F0) >> 4);\n    swapped.wrapping_add(y.reverse_bits())\n}",
            "fn main() {\n    assert_eq!(solve(0x12, 0), 0x21);\n    assert_eq!(solve(0xAB, 1), 0xBAu64.wrapping_add(1u64 << 63));\n}",
        ),
        rs_task(
            "h2b_dev_rs_06_saturating_sub_rot_fold",
            "dev_train",
            "h2dev_saturating_sub_rot_fold",
            "Compute `d1 = x.saturating_sub(y)` and `d2 = y.saturating_sub(x)`. Return `(d1 | d2).rotate_right((x & 63) as u32).wrapping_add(x.min(y))`.",
            "pub fn solve(x: u64, y: u64) -> u64 {\n    let d1 = x.saturating_sub(y);\n    let d2 = y.saturating_sub(x);\n    (d1 | d2).rotate_right((x & 63) as u32).wrapping_add(x.min(y))\n}",
            "fn main() {\n    assert_eq!(solve(10, 4), 6u64.rotate_right(10).wrapping_add(4));\n    assert_eq!(solve(4, 10), 6u64.rotate_right(4).wrapping_add(4));\n}",
        ),
        // --- 2 DEV-val Python tasks ---
        py_task(
            "h2b_dev_val_py_07_longest_run",
            "dev_val",
            "h2dev_longest_run",
            "def h2dev_longest_run(s: str) -> int:\n    \"\"\"Return the length of the longest contiguous run of identical characters in s (0 if empty).\n    >>> h2dev_longest_run('abbbcc')\n    3\n    >>> h2dev_longest_run('')\n    0\n    \"\"\"\n",
            "def h2dev_longest_run(s: str) -> int:\n    if not s:\n        return 0\n    best = 1\n    cur = 1\n    for i in range(1, len(s)):\n        if s[i] == s[i - 1]:\n            cur += 1\n            if cur > best:\n                best = cur\n        else:\n            cur = 1\n    return best",
            "assert h2dev_longest_run('') == 0\nassert h2dev_longest_run('abbbcc') == 3\nassert h2dev_longest_run('abcd') == 1",
        ),
        py_task(
            "h2b_dev_val_py_08_sign_flip_count",
            "dev_val",
            "h2dev_sign_flip_count",
            "def h2dev_sign_flip_count(nums: list) -> int:\n    \"\"\"Count sign changes between consecutive non-zero integers in nums (ignoring zeros).\n    >>> h2dev_sign_flip_count([1, 0, -2, -3, 4])\n    2\n    >>> h2dev_sign_flip_count([0, 0])\n    0\n    \"\"\"\n",
            "def h2dev_sign_flip_count(nums: list) -> int:\n    prev = 0\n    flips = 0\n    for x in nums:\n        if x == 0:\n            continue\n        sign = 1 if x > 0 else -1\n        if prev != 0 and sign != prev:\n            flips += 1\n        prev = sign\n    return flips",
            "assert h2dev_sign_flip_count([0, 0]) == 0\nassert h2dev_sign_flip_count([1, 0, -2, -3, 4]) == 2",
        ),
        // --- 2 DEV-val Rust tasks ---
        rs_task(
            "h2b_dev_val_rs_07_bit_parity_rot",
            "dev_val",
            "h2dev_bit_parity_rot",
            "Compute parity `p = (x.count_ones() & 1) as u64`. If `p == 1`, return `x.rotate_left(19) ^ y.wrapping_add(1)`; otherwise return `x.rotate_right(19) ^ y.wrapping_sub(1)`.",
            "pub fn solve(x: u64, y: u64) -> u64 {\n    let p = (x.count_ones() & 1) as u64;\n    if p == 1 {\n        x.rotate_left(19) ^ y.wrapping_add(1)\n    } else {\n        x.rotate_right(19) ^ y.wrapping_sub(1)\n    }\n}",
            "fn main() {\n    assert_eq!(solve(1, 5), 1u64.rotate_left(19) ^ 6);\n    assert_eq!(solve(3, 5), 3u64.rotate_right(19) ^ 4);\n}",
        ),
        rs_task(
            "h2b_dev_val_rs_08_halfword_cross_mul",
            "dev_val",
            "h2dev_halfword_cross_mul",
            "Split `x` into `x_lo = x & 0xFFFF_FFFF` and `x_hi = x >> 32`, and `y` into `y_lo = y & 0xFFFF_FFFF` and `y_hi = y >> 32`. Return `x_lo.wrapping_mul(y_hi).wrapping_add(x_hi.wrapping_mul(y_lo))`.",
            "pub fn solve(x: u64, y: u64) -> u64 {\n    let x_lo = x & 0xFFFF_FFFF;\n    let x_hi = x >> 32;\n    let y_lo = y & 0xFFFF_FFFF;\n    let y_hi = y >> 32;\n    x_lo.wrapping_mul(y_hi).wrapping_add(x_hi.wrapping_mul(y_lo))\n}",
            "fn main() {\n    assert_eq!(solve((3u64 << 32) | 5, (7u64 << 32) | 11), 5 * 7 + 3 * 11);\n}",
        ),
    ]
}

/// Programmatically verify `0%` overlap between Track H2-B DEV coding curriculum and all `88`
/// held-out Wave H1 tasks (task IDs, entry points, and module names).
pub fn verify_h2b_dev_disjoint_from_h1(
    dev_tasks: &[H2BDevTask],
    h1a_tasks: &[HumanEvalPlusTask],
    h1b_tasks: &[H1BTask],
    h1c_tasks: &[H1CTask],
) -> Result<Value> {
    let mut held_ids: BTreeSet<String> = BTreeSet::new();
    let mut held_names: BTreeSet<String> = BTreeSet::new();
    for t in h1a_tasks {
        held_ids.insert(t.task_id.to_ascii_lowercase());
        held_names.insert(t.entry_point.to_ascii_lowercase());
    }
    for t in h1b_tasks {
        held_ids.insert(t.task_id.to_ascii_lowercase());
    }
    for t in h1c_tasks {
        held_ids.insert(t.task_id.to_ascii_lowercase());
        held_names.insert(t.support_mod.to_ascii_lowercase());
        held_names.insert(t.target_mod.to_ascii_lowercase());
        for item in extract_pub_rust_items(&t.buggy_target_source) {
            if let Some(ident) = item.split_whitespace().last() {
                held_names.insert(ident.to_ascii_lowercase());
            }
        }
    }

    let mut dev_ids: BTreeSet<String> = BTreeSet::new();
    let mut dev_names: BTreeSet<String> = BTreeSet::new();
    for d in dev_tasks {
        let tid = d.task_id.to_ascii_lowercase();
        let fname = d.fn_name.to_ascii_lowercase();
        if !dev_ids.insert(tid.clone()) {
            bail!("duplicate DEV task_id `{}`", d.task_id);
        }
        if !dev_names.insert(fname.clone()) {
            bail!("duplicate DEV fn_name `{}`", d.fn_name);
        }
        if held_ids.contains(&tid) || held_names.contains(&fname) || held_ids.contains(&fname) {
            bail!(
                "H2-B DEV hygiene violation: `{}` / `{}` overlaps held-out H1 suite!",
                d.task_id,
                d.fn_name
            );
        }
    }

    let train_count = dev_tasks.iter().filter(|t| t.split == "dev_train").count();
    let val_count = dev_tasks.iter().filter(|t| t.split == "dev_val").count();
    Ok(json!({
        "dev_total": dev_tasks.len(),
        "dev_train": train_count,
        "dev_val": val_count,
        "held_out_total": h1a_tasks.len() + h1b_tasks.len() + h1c_tasks.len(),
        "overlap_count": 0usize,
        "zero_overlap_verified": true,
    }))
}

pub fn verify_h2b_dev_reference_solutions(
    dev_tasks: &[H2BDevTask],
    python_bin: &str,
    rustc_bin: &str,
    compile_timeout: Duration,
    exec_timeout: Duration,
    mem_mb: u64,
) -> Result<(usize, usize)> {
    let mut py_passed = 0usize;
    let mut rs_passed = 0usize;
    for task in dev_tasks {
        if task.lang == "python" {
            let sandbox = H2TempSandboxDir::new("h2b_dev_py")?;
            let script = sandbox.path().join("check.py");
            fs::write(&script, &task.self_test_code)?;
            let script_str = script.to_string_lossy().to_string();
            let res = run_sandboxed_process(
                python_bin,
                &["-I", &script_str],
                sandbox.path(),
                None,
                exec_timeout,
                Some(mem_mb),
            )?;
            if !res.success {
                bail!(
                    "H2-B DEV python reference failed for {}: {}",
                    task.task_id,
                    truncate_diag(&res.stderr, 240)
                );
            }
            py_passed += 1;
        } else {
            validate_safe_rust_candidate(&task.self_test_code)?;
            let sandbox = H2TempSandboxDir::new("h2b_dev_rs")?;
            let src = format!("#![forbid(unsafe_code)]\n{}", task.self_test_code);
            fs::write(sandbox.path().join("main.rs"), src)?;
            let comp = run_sandboxed_process(
                rustc_bin,
                &["--edition=2021", "-C", "opt-level=2", "main.rs", "-o", "dev_bin"],
                sandbox.path(),
                None,
                compile_timeout,
                None,
            )?;
            if !comp.success {
                bail!(
                    "H2-B DEV rust reference failed compile for {}: {}",
                    task.task_id,
                    truncate_diag(&comp.stderr, 240)
                );
            }
            let bin_str = sandbox.path().join("dev_bin").to_string_lossy().to_string();
            let run = run_sandboxed_process(
                &bin_str,
                &[],
                sandbox.path(),
                None,
                exec_timeout,
                Some(mem_mb),
            )?;
            if !run.success {
                bail!(
                    "H2-B DEV rust reference failed exec for {}: {}",
                    task.task_id,
                    truncate_diag(&run.stderr, 240)
                );
            }
            rs_passed += 1;
        }
    }
    Ok((py_passed, rs_passed))
}

// ---------------------------------------------------------------------------
// Pre-GPU Verification
// ---------------------------------------------------------------------------

pub fn run_pre_gpu_verification(cfg: &HardFrontierRsiConfig) -> Result<Value> {
    let t0 = Instant::now();
    let timeout = Duration::from_secs(cfg.subprocess_timeout_secs.clamp(1, 5));
    let compile_timeout = Duration::from_secs(cfg.rustc_compile_timeout_secs.clamp(1, 5));

    // 1. Default-off invariant check
    let dis = disabled_report();
    if dis["enabled"].as_bool() != Some(false)
        || dis["alpha_spent"].as_f64() != Some(0.0)
        || dis["teacher_calls"].as_u64() != Some(0)
        || dis["optimizer_updates"].as_u64() != Some(0)
        || dis["cross_arm_memoization"].as_bool() != Some(false)
    {
        bail!("Wave H2 disabled_report invariant failed");
    }

    // 2. Load exact N = 88 Wave H1 frontier suite (48 HumanEval+ + 24 compiler-lab + 16 SWE)
    let (manifest, manifest_sha256, h1a_tasks) =
        load_h1a_tasks(&cfg.dataset_dir, &cfg.manifest_path, false)?;
    let h1b_tasks = build_h1b_tasks();
    let h1b_probes = build_h2b_public_diff_probes();
    let h1c_tasks = build_h1c_tasks();

    // 3. Verify Track H2-A upgraded zero-hidden-test differential fuzzers & compile gates
    let mut h2a_canonical_public_ok = 0usize;
    for t in &h1a_tasks {
        let canonical = format!("{}{}\n", t.prompt, t.canonical_solution);
        let fuzz = run_h2a_zero_hidden_diff_fuzz(
            &t.prompt,
            &t.entry_point,
            &canonical,
            Some(&canonical),
            cfg.diff_fuzz_probes.min(8),
            &cfg.python_bin,
            timeout,
            cfg.sandbox_mem_mb,
        )?;
        if fuzz.a_syntax_ok && fuzz.a_public_ok && fuzz.agreed_all {
            h2a_canonical_public_ok += 1;
        }
    }
    if h2a_canonical_public_ok != h1a_tasks.len() {
        bail!(
            "H2-A zero-hidden-test fuzzer canonical check failed: {h2a_canonical_public_ok}/{}",
            h1a_tasks.len()
        );
    }

    let mut h2b_probe_ref_ok = 0usize;
    for t in &h1b_tasks {
        let run = compile_and_run_h2b_probes(
            &t.reference_solution,
            &h1b_probes,
            &cfg.rustc_bin,
            compile_timeout,
            timeout,
            cfg.sandbox_mem_mb,
        )?;
        if run.compiled && run.outputs.as_ref().map(Vec::len) == Some(h1b_probes.len()) {
            h2b_probe_ref_ok += 1;
        }
    }
    if h2b_probe_ref_ok != h1b_tasks.len() {
        bail!(
            "H2-B 24-probe public fuzzer reference check failed: {h2b_probe_ref_ok}/{}",
            h1b_tasks.len()
        );
    }

    let mut h2c_golden_gate_ok = 0usize;
    for t in &h1c_tasks {
        let chk = check_h2c_public_compile_gate(
            t,
            &t.golden_target_source,
            &cfg.rustc_bin,
            compile_timeout,
        )?;
        if chk.passed_public_gate() && chk.changed_from_buggy {
            h2c_golden_gate_ok += 1;
        }
    }
    if h2c_golden_gate_ok != h1c_tasks.len() {
        bail!(
            "H2-C public compile/API gate golden check failed: {h2c_golden_gate_ok}/{}",
            h1c_tasks.len()
        );
    }

    // 4. Verify Track H2-B DEV coding curriculum (0% overlap + 16/16 reference solutions pass)
    let dev_tasks = build_h2b_dev_coding_curriculum();
    let hygiene = verify_h2b_dev_disjoint_from_h1(&dev_tasks, &h1a_tasks, &h1b_tasks, &h1c_tasks)?;
    let (dev_py_passed, dev_rs_passed) = verify_h2b_dev_reference_solutions(
        &dev_tasks,
        &cfg.python_bin,
        &cfg.rustc_bin,
        compile_timeout,
        timeout,
        cfg.sandbox_mem_mb,
    )?;
    let dev_ret_count = build_dev_retention_anchors().len();
    let eval_ret_count = build_eval_retention_probes().len();

    let report = sort_json_value(&json!({
        "format": HARD_FRONTIER_RSI_FORMAT,
        "mode": "pre_gpu_verification",
        "status": "PRE_GPU_PASS",
        "enabled": true,
        "pre_gpu_only": true,
        "regime": "sleep_consolidation",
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
        "cumulative_gpu_cap_secs": cfg.cumulative_gpu_cap_secs,
        "binding_dev_gpu_hard_cap_secs": DEFAULT_H2_DEV_GPU_HARD_CAP_SECS,
        "track_h2_a_pre_gpu": {
            "h1_a_source_repo": manifest.source_repo,
            "h1_a_release_tag": manifest.release_tag,
            "h1_a_archive_sha256": manifest.archive_sha256,
            "h1_a_manifest_sha256": manifest_sha256,
            "h1_a_canonical_fuzzer_passed": h2a_canonical_public_ok,
            "h1_a_total": h1a_tasks.len(),
            "h1_b_public_probes": h1b_probes.len(),
            "h1_b_reference_probe_passed": h2b_probe_ref_ok,
            "h1_b_total": h1b_tasks.len(),
            "h1_c_golden_public_gate_passed": h2c_golden_gate_ok,
            "h1_c_total": h1c_tasks.len(),
            "combined_frontier_tasks": h1a_tasks.len() + h1b_tasks.len() + h1c_tasks.len(),
        },
        "track_h2_b_pre_gpu": {
            "hygiene": hygiene,
            "dev_python_references_passed": dev_py_passed,
            "dev_rust_references_passed": dev_rs_passed,
            "dev_retention_anchors": dev_ret_count,
            "eval_retention_probes": eval_ret_count,
        },
        "total_wall_secs": t0.elapsed().as_secs_f64(),
    }));
    assert_no_h2_host_leaks(&report)?;
    Ok(report)
}

// ---------------------------------------------------------------------------
// Track H2-A: Pure Arbitration + Multi-Round Differential Repair Core
// (Testable deterministically on both live GPUs & mock completers!)
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RepairTrack {
    H1A(usize),
    H1B(usize),
    H1C(usize),
}

/// Build Arm 3 (`arm_h2_compile_priority_ensemble`): strictly zero-repair compile/public-check
/// gated selection with `Inkling`-priority tie-break.
#[allow(clippy::too_many_arguments)]
pub fn build_compile_priority_ensemble(
    h1a_tasks: &[HumanEvalPlusTask],
    h1c_tasks: &[H1CTask],
    ink_a: &[String],
    qwen_a: &[String],
    h1a_fuzz0: &[H2ADiffFuzzResult],
    ink_b: &[String],
    qwen_b: &[String],
    h1b_ink0: &[H2BProbeRun],
    h1b_qwen0: &[H2BProbeRun],
    ink_c: &[String],
    qwen_c: &[String],
    h1c_ink0: &[H2CCompileCheck],
    h1c_qwen0: &[H2CCompileCheck],
) -> (Vec<String>, Vec<String>, Vec<String>, Value) {
    let mut ens_a = Vec::with_capacity(h1a_tasks.len());
    let mut a_picked_qwen = 0usize;
    for i in 0..h1a_tasks.len() {
        let f = &h1a_fuzz0[i];
        // Note: in `run_h2a_zero_hidden_diff_fuzz`, cand_a = ink, cand_b = qwen.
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
            a_picked_qwen += 1;
            ens_a.push(qwen_a[i].clone());
        } else {
            ens_a.push(ink_a[i].clone());
        }
    }

    let mut ens_b = Vec::with_capacity(ink_b.len());
    let mut b_picked_qwen = 0usize;
    for i in 0..ink_b.len() {
        let ink_ok = h1b_ink0[i].outputs.is_some();
        let qwen_ok = h1b_qwen0[i].outputs.is_some();
        if !ink_ok && qwen_ok {
            b_picked_qwen += 1;
            ens_b.push(qwen_b[i].clone());
        } else {
            ens_b.push(ink_b[i].clone());
        }
    }

    let mut ens_c = Vec::with_capacity(h1c_tasks.len());
    let mut c_picked_qwen = 0usize;
    for i in 0..h1c_tasks.len() {
        let ink_ok = h1c_ink0[i].passed_public_gate();
        let qwen_ok = h1c_qwen0[i].passed_public_gate();
        if !ink_ok && qwen_ok {
            c_picked_qwen += 1;
            ens_c.push(qwen_c[i].clone());
        } else {
            ens_c.push(ink_c[i].clone());
        }
    }

    let diag = json!({
        "tie_break_priority": "inkling_first",
        "h1_a_rescued_by_qwen3": a_picked_qwen,
        "h1_b_rescued_by_qwen3": b_picked_qwen,
        "h1_c_rescued_by_qwen3": c_picked_qwen,
        "total_rescued_by_qwen3": a_picked_qwen + b_picked_qwen + c_picked_qwen,
    });
    (ens_a, ens_b, ens_c, diag)
}

// ---------------------------------------------------------------------------
// Track H2-B: Exact Cached-`h_post` Zero-Drift `24L -> 26L` Sleep Consolidation
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
struct InactiveLogitCache {
    max_base: f64,
    sum_exp_inactive: f64,
}

#[cfg(feature = "cuda")]
fn bf16_to_f32_scalar(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[cfg(feature = "cuda")]
fn precompute_inactive_logit_cache(
    samples: &[CapturedTokenSample],
    active_set: &BTreeSet<u32>,
) -> Vec<InactiveLogitCache> {
    samples
        .iter()
        .map(|s| {
            let max_base = s
                .logits
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max) as f64;
            let mut sum_exp_inactive = 0.0_f64;
            for (tok_idx, &l) in s.logits.iter().enumerate() {
                if !active_set.contains(&(tok_idx as u32)) {
                    sum_exp_inactive += ((l as f64) - max_base).exp();
                }
            }
            InactiveLogitCache {
                max_base,
                sum_exp_inactive,
            }
        })
        .collect()
}

#[cfg(feature = "cuda")]
fn eval_exact_bf16_lm_head_nll(
    samples: &[CapturedTokenSample],
    inactive_cache: &[InactiveLogitCache],
    active_toks: &[u32],
    active_idx_by_tok: &BTreeMap<u32, usize>,
    delta_bf16_rows: &[Vec<f32>],
) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let c = delta_bf16_rows.first().map(Vec::len).unwrap_or(0);
    let mut nll_sum = 0.0_f64;
    let mut new_active_logits = vec![0.0_f64; active_toks.len()];

    for (s, ic) in samples.iter().zip(inactive_cache.iter()) {
        let mut m = ic.max_base;
        for (vi, (&tok, d_row)) in active_toks.iter().zip(delta_bf16_rows.iter()).enumerate() {
            let dot: f64 = d_row
                .iter()
                .take(c)
                .zip(s.h_post.iter())
                .map(|(&dv, &hv)| (dv as f64) * (hv as f64))
                .sum();
            let nl = (s.logits[tok as usize] as f64) + dot;
            new_active_logits[vi] = nl;
            if nl > m {
                m = nl;
            }
        }
        let mut sum_exp = ic.sum_exp_inactive * (ic.max_base - m).exp();
        for &nl in &new_active_logits {
            sum_exp += (nl - m).exp();
        }
        let log_z = m + sum_exp.ln();
        let target_l = if let Some(&vi) = active_idx_by_tok.get(&s.target_tok) {
            new_active_logits[vi]
        } else {
            s.logits[s.target_tok as usize] as f64
        };
        nll_sum += log_z - target_l;
    }
    nll_sum / (samples.len() as f64)
}

#[cfg(feature = "cuda")]
fn apply_bf16_delta_to_cached_samples(
    samples: &mut [CapturedTokenSample],
    active_toks: &[u32],
    delta_bf16_rows: &[Vec<f32>],
) {
    let c = delta_bf16_rows.first().map(Vec::len).unwrap_or(0);
    for s in samples.iter_mut() {
        for (&tok, d_row) in active_toks.iter().zip(delta_bf16_rows.iter()) {
            let dot: f64 = d_row
                .iter()
                .take(c)
                .zip(s.h_post.iter())
                .map(|(&dv, &hv)| (dv as f64) * (hv as f64))
                .sum();
            s.logits[tok as usize] = ((s.logits[tok as usize] as f64) + dot) as f32;
        }
    }
}

#[cfg(feature = "cuda")]
fn softmax_top_k_probs(logits: &[f32], target_tok: u32, top_k: usize) -> (Vec<(u32, f64)>, f64) {
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
    let mut exp_sum = 0.0_f64;
    for &v in logits {
        exp_sum += ((v as f64) - max_l).exp();
    }
    let inv_z = 1.0 / exp_sum.max(1e-30);
    let mut top: Vec<(u32, f32)> = Vec::with_capacity(top_k + 2);
    let mut min_top = f32::NEG_INFINITY;
    for (idx, &v) in logits.iter().enumerate() {
        if top.len() < top_k || v > min_top {
            top.push((idx as u32, v));
            if top.len() > top_k * 2 {
                top.sort_by(|a, b| b.1.total_cmp(&a.1));
                top.truncate(top_k);
                min_top = top.last().map_or(f32::NEG_INFINITY, |x| x.1);
            }
        }
    }
    top.sort_by(|a, b| b.1.total_cmp(&a.1));
    top.truncate(top_k);
    if !top.iter().any(|&(t, _)| t == target_tok) {
        top.push((target_tok, logits[target_tok as usize]));
    }
    let probs: Vec<(u32, f64)> = top
        .into_iter()
        .map(|(t, v)| (t, (((v as f64) - max_l).exp()) * inv_z))
        .collect();
    let p_target = (((logits[target_tok as usize] as f64) - max_l).exp()) * inv_z;
    (probs, p_target)
}

#[cfg(feature = "cuda")]
fn layernorm_pullback(x: &[f32], gamma: &[f32], eps: f32, grad_h: &[f64]) -> Vec<f64> {
    let c = x.len();
    let mut mean = 0.0_f64;
    for &v in x {
        mean += v as f64;
    }
    mean /= c as f64;
    let mut var = 0.0_f64;
    for &v in x {
        let d = (v as f64) - mean;
        var += d * d;
    }
    var /= c as f64;
    let inv_std = 1.0 / (var + (eps as f64)).sqrt();
    let mut x_hat = vec![0.0_f64; c];
    let mut dy = vec![0.0_f64; c];
    let mut sum_dy = 0.0_f64;
    let mut sum_dy_xhat = 0.0_f64;
    for i in 0..c {
        x_hat[i] = ((x[i] as f64) - mean) * inv_std;
        dy[i] = grad_h[i] * (gamma[i] as f64);
        sum_dy += dy[i];
        sum_dy_xhat += dy[i] * x_hat[i];
    }
    let inv_c = 1.0 / (c as f64);
    let mut dx = vec![0.0_f64; c];
    for i in 0..c {
        dx[i] = inv_std * (dy[i] - inv_c * sum_dy - inv_c * x_hat[i] * sum_dy_xhat);
    }
    dx
}

#[cfg(feature = "cuda")]
fn fit_binary_router_gate(pos: &[Vec<f32>], neg: &[Vec<f32>]) -> (Vec<f64>, f64, f64, f64) {
    let c = pos[0].len();
    let mut mu_p = vec![0.0_f64; c];
    let mut mu_n = vec![0.0_f64; c];
    for v in pos {
        for j in 0..c {
            mu_p[j] += v[j] as f64;
        }
    }
    for v in neg {
        for j in 0..c {
            mu_n[j] += v[j] as f64;
        }
    }
    let inv_p = 1.0 / (pos.len().max(1) as f64);
    let inv_n = 1.0 / (neg.len().max(1) as f64);
    let mut w = vec![0.0_f64; c];
    let mut norm_sq = 0.0_f64;
    for j in 0..c {
        mu_p[j] *= inv_p;
        mu_n[j] *= inv_n;
        w[j] = mu_p[j] - mu_n[j];
        norm_sq += w[j] * w[j];
    }
    let inv_norm = 1.0 / norm_sq.sqrt().max(1e-8);
    let scale = 6.0 * inv_norm;
    for v in &mut w {
        *v *= scale;
    }
    let dot_p: f64 = (0..c).map(|j| w[j] * mu_p[j]).sum();
    let dot_n: f64 = (0..c).map(|j| w[j] * mu_n[j]).sum();
    let bias = -0.5 * (dot_p + dot_n);
    let mean_gate = |xs: &[Vec<f32>]| -> f64 {
        let s: f64 = xs
            .iter()
            .map(|v| {
                let d: f64 = (0..c).map(|j| w[j] * (v[j] as f64)).sum();
                1.0 / (1.0 + (-(d + bias)).exp())
            })
            .sum();
        s / (xs.len().max(1) as f64)
    };
    let g_pos = mean_gate(pos);
    let g_neg = mean_gate(neg);
    (w, bias, g_pos, g_neg)
}

#[cfg(feature = "cuda")]
fn rwkv7_generate_code_batched(
    solver: &mut Rwkv7GpuSolver,
    prompts: &[String],
    max_new_tokens: usize,
    batch_size: usize,
    stops: &[&str],
) -> Result<(Vec<String>, ModelTelemetry)> {
    let mut raw_outs = Vec::with_capacity(prompts.len());
    let mut tel = ModelTelemetry::default();
    let bs = batch_size.max(1);

    for chunk in prompts.chunks(bs) {
        let t_chunk = Instant::now();
        let prompt_ids: Vec<Vec<u32>> = chunk
            .iter()
            .map(|p| {
                let chat = format_rwkv7_code_chat_prompt(p);
                solver.tokenizer().encode(&chat)
            })
            .collect();
        let chunk_prompt_toks: usize = prompt_ids.iter().map(Vec::len).sum();
        let gen_ids = solver
            .model_mut()
            .generate_greedy_batch(&prompt_ids, max_new_tokens, &[0])
            .map_err(|e| anyhow::anyhow!("rwkv7_generate_code_batched: {e}"))?;
        let chunk_ms = t_chunk.elapsed().as_secs_f64() * 1e3;
        tel.calls += chunk.len();
        tel.prompt_tokens += chunk_prompt_toks;
        tel.wall_ms += chunk_ms;

        for ids in gen_ids {
            tel.generated_tokens += ids.len();
            let raw_bytes = solver.tokenizer().decode_bytes(&ids).unwrap_or_default();
            let mut text = String::from_utf8_lossy(&raw_bytes).into_owned();
            for st in stops {
                if let Some(pos) = text.find(st) {
                    text.truncate(pos);
                }
            }
            raw_outs.push(text);
        }
    }
    Ok((raw_outs, tel))
}

#[cfg(feature = "cuda")]
fn rwkv7_eval_retention_probes_batched(
    solver: &mut Rwkv7GpuSolver,
    probes: &[RetentionProbe],
) -> Result<Vec<bool>> {
    if probes.is_empty() {
        return Ok(Vec::new());
    }
    let prompt_ids: Vec<Vec<u32>> = probes
        .iter()
        .map(|r| solver.tokenizer().encode(&retention_chat_prompt(&r.prompt)))
        .collect();
    let gen_ids = solver
        .model_mut()
        .generate_greedy_batch(&prompt_ids, 64, &[0])
        .map_err(|e| anyhow::anyhow!("rwkv7 retention batch: {e}"))?;
    let mut passed = Vec::with_capacity(probes.len());
    for (ids, probe) in gen_ids.iter().zip(probes.iter()) {
        let raw_bytes = solver.tokenizer().decode_bytes(ids).unwrap_or_default();
        let mut text = String::from_utf8_lossy(&raw_bytes).into_owned();
        if let Some(pos) = text.find("\n\nUser:") {
            text.truncate(pos);
        }
        passed.push(parse_llm_integer_answer(&text) == Some(probe.expected_answer));
    }
    Ok(passed)
}

#[cfg(feature = "cuda")]
fn eval_mean_nll_batched(solver: &mut Rwkv7GpuSolver, pairs: &[(String, String)]) -> Result<f64> {
    let rows = rwkv7_teacher_forced_nll_batch(solver, pairs)?;
    let sum: f64 = rows.iter().map(|(s, _)| *s).sum();
    let toks: usize = rows.iter().map(|(_, c)| *c).sum();
    Ok(sum / (toks.max(1) as f64))
}

#[cfg(feature = "cuda")]
struct TrackH2BOutcome {
    arm_24l_a: Vec<bool>,
    arm_24l_base_a: usize,
    arm_24l_b: Vec<bool>,
    arm_24l_c: Vec<bool>,
    arm_26l_a: Vec<bool>,
    arm_26l_base_a: usize,
    arm_26l_b: Vec<bool>,
    arm_26l_c: Vec<bool>,
    optimizer_updates: usize,
    active_gpu_secs: f64,
    rwkv7_device: String,
    rwkv7_24l_tel: ModelTelemetry,
    rwkv7_26l_tel: ModelTelemetry,
    details: Value,
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn run_track_h2b_sleep_consolidation(
    cfg: &HardFrontierRsiConfig,
    rwkv7_dir: &Path,
    all_prompts: &[String],
    h1a_tasks: &[HumanEvalPlusTask],
    h1b_tasks: &[H1BTask],
    h1b_vectors: &[(u64, u64)],
    h1b_goldens: &[Vec<u64>],
    h1c_tasks: &[H1CTask],
    timeout: Duration,
    compile_timeout: Duration,
) -> Result<TrackH2BOutcome> {
    let t_gpu = Instant::now();
    let stops = ["<|im_end|>", "\n\nUser:"];
    let n_a = h1a_tasks.len();
    let n_b = h1b_tasks.len();
    let n_c = h1c_tasks.len();

    let dev_tasks = build_h2b_dev_coding_curriculum();
    let hygiene = verify_h2b_dev_disjoint_from_h1(&dev_tasks, h1a_tasks, h1b_tasks, h1c_tasks)?;
    let dev_ret = build_dev_retention_anchors();
    let eval_ret = build_eval_retention_probes();

    let dev_train_pairs: Vec<(String, String)> = dev_tasks
        .iter()
        .filter(|t| t.split == "dev_train")
        .map(|t| {
            (
                format_rwkv7_code_chat_prompt(&t.user_prompt),
                t.target_completion.clone(),
            )
        })
        .collect();
    let dev_val_pairs: Vec<(String, String)> = dev_tasks
        .iter()
        .filter(|t| t.split == "dev_val")
        .map(|t| {
            (
                format_rwkv7_code_chat_prompt(&t.user_prompt),
                t.target_completion.clone(),
            )
        })
        .collect();
    let dev_ret_pairs: Vec<(String, String)> = dev_ret
        .iter()
        .map(|r| (retention_chat_prompt(&r.prompt), r.reference_completion.clone()))
        .collect();

    let mut solver = Rwkv7GpuSolver::load(
        rwkv7_dir,
        cfg.max_rwkv7_layers,
        cfg.require_cuda,
        cfg.rwkv7_max_new_tokens,
        None,
    )?;
    let rwkv7_device = solver.device_name().to_string();
    let base_layers = solver.model().num_layers();
    let base_params = solver.model().base_param_count();

    // 1. Birth-drift probe logits on frozen 24L
    let probe_prompts = [
        dev_train_pairs[0].0.clone(),
        dev_train_pairs[dev_train_pairs.len() - 1].0.clone(),
        retention_chat_prompt(&eval_ret[0].prompt),
        retention_chat_prompt(&eval_ret[1].prompt),
    ];
    let probe_seqs: Vec<Vec<u32>> = probe_prompts
        .iter()
        .map(|p| solver.tokenizer().encode(p))
        .collect();
    let base_probe_logits = capture_probe_logits(solver.model_mut(), &probe_seqs)?;

    // 2. Baseline frozen 24L evaluation on N = 88 + 12/12 general retention + read-only held-out coding NLL
    let heldout_a_pairs: Vec<(String, String)> = h1a_tasks
        .iter()
        .enumerate()
        .map(|(i, t)| {
            (
                format_rwkv7_code_chat_prompt(&all_prompts[i]),
                format!(
                    "```python\n{}{}\n```",
                    t.prompt.trim_end(),
                    t.canonical_solution.trim_end()
                ),
            )
        })
        .collect();
    let heldout_b_pairs: Vec<(String, String)> = h1b_tasks
        .iter()
        .enumerate()
        .map(|(i, t)| {
            (
                format_rwkv7_code_chat_prompt(&all_prompts[n_a + i]),
                format!("```rust\n{}\n```", t.reference_solution.trim()),
            )
        })
        .collect();
    let heldout_c_pairs: Vec<(String, String)> = h1c_tasks
        .iter()
        .enumerate()
        .map(|(i, t)| {
            (
                format_rwkv7_code_chat_prompt(&all_prompts[n_a + n_b + i]),
                format!("```rust\n{}\n```", t.golden_target_source.trim()),
            )
        })
        .collect();
    let eval_heldout_nll = |solver: &mut Rwkv7GpuSolver| -> Result<(f64, f64, f64, f64)> {
        let ra = rwkv7_teacher_forced_nll_batch(solver, &heldout_a_pairs)?;
        let rb = rwkv7_teacher_forced_nll_batch(solver, &heldout_b_pairs)?;
        let rc = rwkv7_teacher_forced_nll_batch(solver, &heldout_c_pairs)?;
        let summarize = |rows: &[(f64, usize)]| -> (f64, usize, f64) {
            let s: f64 = rows.iter().map(|(x, _)| *x).sum();
            let c: usize = rows.iter().map(|(_, n)| *n).sum();
            (s, c, s / (c.max(1) as f64))
        };
        let (sa, ca, na) = summarize(&ra);
        let (sb, cb, nb) = summarize(&rb);
        let (sc, cc, nc) = summarize(&rc);
        let all_nll = (sa + sb + sc) / ((ca + cb + cc).max(1) as f64);
        Ok((na, nb, nc, all_nll))
    };

    let base_eval_ret_vec = rwkv7_eval_retention_probes_batched(&mut solver, &eval_ret)?;
    let base_eval_ret_pass = base_eval_ret_vec.iter().filter(|&&b| b).count();
    let base_dev_ret_vec = rwkv7_eval_retention_probes_batched(&mut solver, &dev_ret)?;
    let base_dev_ret_pass = base_dev_ret_vec.iter().filter(|&&b| b).count();
    let base_val_nll = eval_mean_nll_batched(&mut solver, &dev_val_pairs)?;
    let base_ret_nll = eval_mean_nll_batched(&mut solver, &dev_ret_pairs)?;
    let (base_heldout_nll_a, base_heldout_nll_b, base_heldout_nll_c, base_heldout_nll_all) =
        eval_heldout_nll(&mut solver)?;

    let (raw_24l, tel_24l) = rwkv7_generate_code_batched(
        &mut solver,
        all_prompts,
        cfg.rwkv7_max_new_tokens,
        cfg.rwkv7_batch_size,
        &stops,
    )?;

    // 3. Exact zero-drift physical parameter growth: 24L -> 26L + sparse channel_mix expert
    let mid_idx = (base_layers / 2).max(1);
    solver
        .model_mut()
        .insert_identity_layer(mid_idx)
        .map_err(|e| anyhow::anyhow!("insert_identity_layer({mid_idx}): {e}"))?;
    let top_idx = solver.model().num_layers();
    solver
        .model_mut()
        .insert_identity_layer(top_idx)
        .map_err(|e| anyhow::anyhow!("insert_identity_layer({top_idx}): {e}"))?;
    let expert_layer_idx = solver.model().num_layers() - 1;
    let d_exp = cfg.expert_hidden_dim;
    let expert_idx = solver
        .model_mut()
        .spawn_channel_mix_expert(expert_layer_idx, d_exp, cfg.seed)
        .map_err(|e| anyhow::anyhow!("spawn_channel_mix_expert: {e}"))?;

    let birth_expert_frob = solver
        .model()
        .expert_val_frobenius_norm(expert_layer_idx, expert_idx)
        .map_err(|e| anyhow::anyhow!("birth expert frob: {e}"))?;
    let grown_probe_logits = capture_probe_logits(solver.model_mut(), &probe_seqs)?;
    let birth_max_abs_logit_diff: f32 = base_probe_logits
        .iter()
        .zip(grown_probe_logits.iter())
        .map(|(a, b)| max_abs_diff(a, b))
        .fold(0.0_f32, f32::max);
    if birth_max_abs_logit_diff != 0.0 {
        bail!(
            "H2-B zero-drift growth invariant violated: birth_max_abs_logit_diff = {birth_max_abs_logit_diff}"
        );
    }

    // 4. Consolidation Update 1: Nullspace-orthogonal sparse channel_mix expert on DEV coding
    let t_cons = Instant::now();
    let c = solver.model().config.hidden_size;
    let eps = solver.model().config.norm_eps;
    let fn_w = solver.model().final_norm_weights().0.to_vec();

    let synth_samples = capture_token_samples(&mut solver, &dev_train_pairs)?;
    let base_ret_samples = capture_token_samples(&mut solver, &dev_ret_pairs)?;
    if synth_samples.is_empty() {
        bail!("H2-B: zero DEV coding token samples captured");
    }

    let pos_norms: Vec<Vec<f32>> = synth_samples.iter().map(|s| s.norm_top.clone()).collect();
    let neg_norms: Vec<Vec<f32>> = base_ret_samples.iter().map(|s| s.norm_top.clone()).collect();
    let (router_w, router_b, mean_gate_pos, mean_gate_neg) =
        fit_binary_router_gate(&pos_norms, &neg_norms);

    let mut key_f32 = vec![0.0_f32; d_exp * c];
    let mut key_bf16 = vec![0u16; d_exp * c];
    for k in 0..d_exp {
        let src = &synth_samples[(k * synth_samples.len()) / d_exp].norm_top;
        let norm_sq: f64 = src.iter().map(|&v| (v as f64) * (v as f64)).sum();
        let inv = (1.0 / norm_sq.sqrt().max(1e-6)) as f32;
        for j in 0..c {
            let b = f32_to_bf16_rne(src[j] * inv);
            key_bf16[k * c + j] = b;
            key_f32[k * c + j] = bf16_to_f32_scalar(b);
        }
    }

    let compute_phi = |norm_v: &[f32]| -> (f64, Vec<f64>) {
        let dot: f64 = (0..c).map(|j| (norm_v[j] as f64) * router_w[j]).sum();
        let gate = 1.0 / (1.0 + (-(dot + router_b)).exp());
        let mut phi = vec![0.0_f64; d_exp];
        for k in 0..d_exp {
            let mut s = 0.0_f64;
            let row = &key_f32[k * c..(k + 1) * c];
            for j in 0..c {
                s += (row[j] as f64) * (norm_v[j] as f64);
            }
            let p = s.max(0.0);
            phi[k] = p * p;
        }
        (gate, phi)
    };

    let ret_phis: Vec<Vec<f64>> = base_ret_samples
        .iter()
        .map(|s| compute_phi(&s.norm_top).1)
        .collect();
    let u_ret_phi = orthonormal_subspace_basis(&ret_phis, d_exp, 32);

    let mut needed_toks: BTreeSet<u32> = BTreeSet::new();
    let mut sample_top_probs = Vec::with_capacity(synth_samples.len());
    for s in &synth_samples {
        let (tp, pt) = softmax_top_k_probs(&s.logits, s.target_tok, 64);
        for &(tok, _) in &tp {
            needed_toks.insert(tok);
        }
        sample_top_probs.push((tp, pt));
    }
    let mut lm_row_cache: BTreeMap<u32, Vec<f32>> = BTreeMap::new();
    for &tok in &needed_toks {
        let row = solver
            .model()
            .lm_head_row_f32(tok)
            .map_err(|e| anyhow::anyhow!("read lm_head row {tok}: {e}"))?;
        lm_row_cache.insert(tok, row);
    }

    let mut a_phi = vec![0.0_f64; d_exp * d_exp];
    let mut rhs_cols = vec![vec![0.0_f64; d_exp]; c];
    for (s, (top_probs, _)) in synth_samples.iter().zip(sample_top_probs.iter()) {
        let (gate, phi_raw) = compute_phi(&s.norm_top);
        let phi_orth = project_orthogonal(&phi_raw, &u_ret_phi);
        let mut grad_h = vec![0.0_f64; c];
        if let Some(y_row) = lm_row_cache.get(&s.target_tok) {
            for j in 0..c {
                grad_h[j] += y_row[j] as f64;
            }
        }
        for &(tok, p) in top_probs {
            if let Some(row) = lm_row_cache.get(&tok) {
                for j in 0..c {
                    grad_h[j] -= p * (row[j] as f64);
                }
            }
        }
        let d_x = layernorm_pullback(&s.x_in, &fn_w, eps, &grad_h);
        let d_norm = d_x.iter().map(|&v| v * v).sum::<f64>().sqrt().max(1e-6);
        let target_scale = (1.0_f64).min(4.0 / d_norm);
        let g_phi: Vec<f64> = phi_orth.iter().map(|&v| gate * v).collect();
        for i in 0..d_exp {
            let gi = g_phi[i];
            if gi == 0.0 {
                continue;
            }
            for j in 0..d_exp {
                a_phi[i * d_exp + j] += gi * g_phi[j];
            }
            for ch in 0..c {
                rhs_cols[ch][i] += (d_x[ch] * target_scale) * gi;
            }
        }
    }
    let trace_a: f64 = (0..d_exp).map(|i| a_phi[i * d_exp + i]).sum();
    let lam_exp = (trace_a / (d_exp as f64)).max(1.0) * 0.25;
    for i in 0..d_exp {
        a_phi[i * d_exp + i] += lam_exp;
    }
    let v_exp_rows = cholesky_solve_multi(&a_phi, d_exp, &rhs_cols)?;
    let v_exp_orth: Vec<Vec<f64>> = v_exp_rows
        .iter()
        .map(|row| project_orthogonal(row, &u_ret_phi))
        .collect();

    let mut optimizer_updates = 0usize;
    let mut alpha_cands: Vec<(f64, f64, Vec<f64>)> = Vec::new();
    for &alpha in &[0.08_f64, 0.25, 0.60, 1.25] {
        let mut cand_val_f64 = vec![0.0_f64; c * d_exp];
        for ch in 0..c {
            for k in 0..d_exp {
                cand_val_f64[ch * d_exp + k] = alpha * v_exp_orth[ch][k];
            }
        }
        set_expert_slot(
            solver.model_mut(),
            expert_layer_idx,
            expert_idx,
            &router_w,
            router_b,
            Some(&key_bf16),
            &cand_val_f64,
        )?;
        let val_nll = eval_mean_nll_batched(&mut solver, &dev_val_pairs)?;
        let ret_nll = eval_mean_nll_batched(&mut solver, &dev_ret_pairs)?;
        if (ret_nll - base_ret_nll) <= 0.05 && val_nll < base_val_nll - 1e-5 {
            alpha_cands.push((val_nll, alpha, cand_val_f64));
        }
    }
    alpha_cands.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut best_alpha = 0.0_f64;
    let mut cur_val_nll = base_val_nll;
    let mut winning_val_f64 = vec![0.0_f64; c * d_exp];
    for (val_nll, alpha, cand_f64) in alpha_cands {
        set_expert_slot(
            solver.model_mut(),
            expert_layer_idx,
            expert_idx,
            &router_w,
            router_b,
            Some(&key_bf16),
            &cand_f64,
        )?;
        let ret_vec = rwkv7_eval_retention_probes_batched(&mut solver, &dev_ret)?;
        let ret_pass = ret_vec.iter().filter(|&&b| b).count();
        if ret_pass >= base_dev_ret_pass {
            best_alpha = alpha;
            cur_val_nll = val_nll;
            winning_val_f64 = cand_f64;
            break;
        }
    }
    set_expert_slot(
        solver.model_mut(),
        expert_layer_idx,
        expert_idx,
        &router_w,
        router_b,
        Some(&key_bf16),
        &winning_val_f64,
    )?;
    if best_alpha > 0.0 {
        optimizer_updates += 1;
    }
    let expert_val_frob = solver
        .model()
        .expert_val_frobenius_norm(expert_layer_idx, expert_idx)
        .map_err(|e| anyhow::anyhow!("post-update expert frob: {e}"))?;

    // 5. Consolidation Updates 2..=(1 + lm_head_rounds): Exact cached-`h_post` Woodbury/Cholesky
    //    nullspace-orthogonal `lm_head` updates (`h_post` is bit-for-bit frozen across rounds!).
    let mut post_synth = capture_token_samples(&mut solver, &dev_train_pairs)?;
    let mut post_ret = capture_token_samples(&mut solver, &dev_ret_pairs)?;
    let mut val_samples = capture_token_samples(&mut solver, &dev_val_pairs)?;

    let ret_h_f64: Vec<Vec<f64>> = post_ret
        .iter()
        .map(|s| s.h_post.iter().map(|&v| v as f64).collect())
        .collect();
    let u_ret_h = orthonormal_subspace_basis(&ret_h_f64, c, 48);

    let n_tok = post_synth.len();
    let h_tilde: Vec<Vec<f64>> = post_synth
        .iter()
        .map(|s| {
            let hf: Vec<f64> = s.h_post.iter().map(|&v| v as f64).collect();
            project_orthogonal(&hf, &u_ret_h)
        })
        .collect();

    let mut gram = vec![0.0_f64; n_tok * n_tok];
    for i in 0..n_tok {
        for j in i..n_tok {
            let dot: f64 = h_tilde[i]
                .iter()
                .zip(h_tilde[j].iter())
                .map(|(&a, &b)| a * b)
                .sum();
            gram[i * n_tok + j] = dot;
            gram[j * n_tok + i] = dot;
        }
    }
    let mean_diag =
        (0..n_tok).map(|i| gram[i * n_tok + i]).sum::<f64>() / (n_tok.max(1) as f64);
    let lam_lm = mean_diag.max(1.0) * 1.5 * ((n_tok as f64) / 500.0).max(1.0);
    for i in 0..n_tok {
        gram[i * n_tok + i] += lam_lm;
    }

    let mut lm_head_total_frob = 0.0_f64;
    let mut lm_rounds_log = Vec::new();
    let max_lm_rounds = cfg.lm_head_rounds.clamp(1, 5);

    for round in 0..max_lm_rounds {
        let mut active_set: BTreeSet<u32> = BTreeSet::new();
        let mut probs_per_sample = Vec::with_capacity(n_tok);
        for s in &post_synth {
            let (tp, _) = softmax_top_k_probs(&s.logits, s.target_tok, 8);
            active_set.insert(s.target_tok);
            for &(tok, _) in tp.iter().take(3) {
                active_set.insert(tok);
            }
            probs_per_sample.push(tp);
        }
        let active_toks: Vec<u32> = active_set.iter().copied().collect();
        let tok_to_idx: BTreeMap<u32, usize> = active_toks
            .iter()
            .enumerate()
            .map(|(i, &t)| (t, i))
            .collect();

        let mut g_cols = vec![vec![0.0_f64; n_tok]; active_toks.len()];
        for (t, (s, tp)) in post_synth.iter().zip(probs_per_sample.iter()).enumerate() {
            if let Some(&vi) = tok_to_idx.get(&s.target_tok) {
                g_cols[vi][t] += 1.0;
            }
            for &(tok, p) in tp {
                if let Some(&vi) = tok_to_idx.get(&tok) {
                    g_cols[vi][t] -= p;
                }
            }
        }
        let x_cols = cholesky_solve_multi(&gram, n_tok, &g_cols)?;
        let mut unit_deltas: Vec<(u32, Vec<f32>)> = Vec::with_capacity(active_toks.len());
        for (vi, &tok) in active_toks.iter().enumerate() {
            let mut row = vec![0.0_f64; c];
            for t in 0..n_tok {
                let coeff = x_cols[vi][t];
                if coeff.abs() < 1e-12 {
                    continue;
                }
                for j in 0..c {
                    row[j] += coeff * h_tilde[t][j];
                }
            }
            let row_orth = project_orthogonal(&row, &u_ret_h);
            unit_deltas.push((tok, row_orth.into_iter().map(|v| v as f32).collect()));
        }

        let mut saved_rows: Vec<(u32, Vec<f32>)> = Vec::with_capacity(active_toks.len());
        for &tok in &active_toks {
            let cur_row = solver
                .model()
                .lm_head_row_f32(tok)
                .map_err(|e| anyhow::anyhow!("backup lm_head row {tok}: {e}"))?;
            saved_rows.push((tok, cur_row));
        }

        let val_inactive = precompute_inactive_logit_cache(&val_samples, &active_set);
        let ret_inactive = precompute_inactive_logit_cache(&post_ret, &active_set);

        let compute_bf16_delta_rows = |eta: f64| -> Vec<Vec<f32>> {
            saved_rows
                .iter()
                .zip(unit_deltas.iter())
                .map(|((_, orig), (_, d))| {
                    orig.iter()
                        .zip(d.iter())
                        .map(|(&o, &dv)| {
                            let new_bf16 =
                                bf16_to_f32_scalar(f32_to_bf16_rne(o + dv * (eta as f32)));
                            new_bf16 - o
                        })
                        .collect()
                })
                .collect()
        };

        let mut eta_cands: Vec<(f64, f64, f64, Vec<Vec<f32>>)> = Vec::new();
        for &eta in &[0.20_f64, 0.50, 1.00, 1.80] {
            let d_rows = compute_bf16_delta_rows(eta);
            let val_nll = eval_exact_bf16_lm_head_nll(
                &val_samples,
                &val_inactive,
                &active_toks,
                &tok_to_idx,
                &d_rows,
            );
            let ret_nll = eval_exact_bf16_lm_head_nll(
                &post_ret,
                &ret_inactive,
                &active_toks,
                &tok_to_idx,
                &d_rows,
            );
            let ret_delta = ret_nll - base_ret_nll;
            if ret_delta <= 0.05 && val_nll < cur_val_nll - 1e-5 {
                eta_cands.push((val_nll, eta, ret_delta, d_rows));
            }
        }
        eta_cands.sort_by(|a, b| a.0.total_cmp(&b.0));

        let mut committed = None;
        for (val_nll, eta, ret_delta, d_rows) in eta_cands {
            let scaled: Vec<(u32, Vec<f32>)> = unit_deltas
                .iter()
                .map(|(tok, d)| (*tok, d.iter().map(|&v| v * (eta as f32)).collect()))
                .collect();
            let frob = solver
                .model_mut()
                .apply_lm_head_rows_delta_bf16(&scaled)
                .map_err(|e| anyhow::anyhow!("commit H2-B lm_head delta: {e}"))?;
            let ret_vec = rwkv7_eval_retention_probes_batched(&mut solver, &dev_ret)?;
            let ret_pass = ret_vec.iter().filter(|&&b| b).count();
            if ret_pass >= base_dev_ret_pass {
                committed = Some((val_nll, eta, ret_delta, ret_pass, frob, d_rows));
                break;
            }
            let mut restore = Vec::with_capacity(saved_rows.len());
            for (tok, orig) in &saved_rows {
                let cur = solver
                    .model()
                    .lm_head_row_f32(*tok)
                    .map_err(|e| anyhow::anyhow!("read cur lm_head row {tok}: {e}"))?;
                let diff: Vec<f32> = orig.iter().zip(cur.iter()).map(|(&o, &v)| o - v).collect();
                restore.push((*tok, diff));
            }
            let _ = solver
                .model_mut()
                .apply_lm_head_rows_delta_bf16(&restore)
                .map_err(|e| anyhow::anyhow!("rollback H2-B lm_head rows: {e}"))?;
        }

        if let Some((val_nll, eta, ret_delta, ret_pass, frob, d_rows)) = committed {
            lm_head_total_frob = (lm_head_total_frob * lm_head_total_frob + frob * frob).sqrt();
            optimizer_updates += 1;
            cur_val_nll = val_nll;
            apply_bf16_delta_to_cached_samples(&mut post_synth, &active_toks, &d_rows);
            apply_bf16_delta_to_cached_samples(&mut post_ret, &active_toks, &d_rows);
            apply_bf16_delta_to_cached_samples(&mut val_samples, &active_toks, &d_rows);
            lm_rounds_log.push(json!({
                "round": round,
                "active_dev_tokens": active_toks.len(),
                "retention_nullspace_rank": u_ret_h.len(),
                "selected_eta": eta,
                "dev_val_nll": val_nll,
                "dev_ret_nll_delta": ret_delta,
                "dev_ret_pass": ret_pass,
                "bf16_frobenius_norm": frob,
            }));
        } else {
            lm_rounds_log.push(json!({
                "round": round,
                "selected_eta": 0.0,
                "skipped_no_safe_dev_val_gain": true,
            }));
            break;
        }
    }

    let live_final_val_nll = eval_mean_nll_batched(&mut solver, &dev_val_pairs)?;
    let cached_vs_live_val_nll_diff = (live_final_val_nll - cur_val_nll).abs();
    let consolidation_wall_secs = t_cons.elapsed().as_secs_f64();

    // 6. Consolidated 26L evaluation on 12/12 general retention + read-only held-out coding NLL + exact N = 88 frontier
    let post_eval_ret_vec = rwkv7_eval_retention_probes_batched(&mut solver, &eval_ret)?;
    let post_eval_ret_pass = post_eval_ret_vec.iter().filter(|&&b| b).count();
    let eval_ret_regressions = base_eval_ret_vec
        .iter()
        .zip(post_eval_ret_vec.iter())
        .filter(|&(&b, &a)| b && !a)
        .count();
    let (post_heldout_nll_a, post_heldout_nll_b, post_heldout_nll_c, post_heldout_nll_all) =
        eval_heldout_nll(&mut solver)?;

    let (raw_26l, tel_26l) = rwkv7_generate_code_batched(
        &mut solver,
        all_prompts,
        cfg.rwkv7_max_new_tokens,
        cfg.rwkv7_batch_size,
        &stops,
    )?;
    let grown_layers = solver.model().num_layers();
    let grown_params = solver.model().grown_param_count();
    let active_gpu_secs = t_gpu.elapsed().as_secs_f64();

    type TrackBGradeTuple = (Vec<bool>, usize, Vec<bool>, Vec<bool>);
    // CPU hidden oracle evaluation for both 24L and 26L
    let extract_and_grade = |raws: &[String]| -> Result<TrackBGradeTuple> {
        let mut pa = Vec::with_capacity(n_a);
        let mut base_a = 0usize;
        for i in 0..n_a {
            let cand = extract_h1a_python_candidate(
                &raws[i],
                &h1a_tasks[i].prompt,
                &h1a_tasks[i].prompt_prefix,
                &h1a_tasks[i].entry_point,
            );
            let v = eval_h1a_candidate_python(
                &h1a_tasks[i],
                &cand,
                &cfg.python_bin,
                timeout,
                cfg.sandbox_mem_mb,
            )?;
            if v.base_passed {
                base_a += 1;
            }
            pa.push(v.passed_all);
        }
        let mut pb = Vec::with_capacity(n_b);
        for i in 0..n_b {
            let cand = extract_rust_code_block(&raws[n_a + i]);
            let v = eval_h1b_candidate_rust(
                &h1b_tasks[i],
                &cand,
                h1b_vectors,
                &h1b_goldens[i],
                &cfg.rustc_bin,
                compile_timeout,
                timeout,
                cfg.sandbox_mem_mb,
            )?;
            pb.push(v.passed);
        }
        let mut pc = Vec::with_capacity(n_c);
        for i in 0..n_c {
            let cand = extract_rust_code_block(&raws[n_a + n_b + i]);
            let v = eval_h1c_candidate_rust(
                &h1c_tasks[i],
                &cand,
                &cfg.rustc_bin,
                compile_timeout,
                timeout,
                cfg.sandbox_mem_mb,
            )?;
            pc.push(v.passed);
        }
        Ok((pa, base_a, pb, pc))
    };

    let (arm_24l_a, arm_24l_base_a, arm_24l_b, arm_24l_c) = extract_and_grade(&raw_24l)?;
    let (arm_26l_a, arm_26l_base_a, arm_26l_b, arm_26l_c) = extract_and_grade(&raw_26l)?;

    let details = json!({
        "status": "COMPLETE",
        "hygiene": hygiene,
        "base_layers": base_layers,
        "grown_layers": grown_layers,
        "base_params": base_params,
        "grown_params": grown_params,
        "birth_max_abs_logit_diff": birth_max_abs_logit_diff,
        "birth_exact_zero_drift": birth_max_abs_logit_diff == 0.0,
        "birth_expert_frob": birth_expert_frob,
        "dev_train_captured_tokens": n_tok,
        "expert_router_mean_gate_pos": mean_gate_pos,
        "expert_router_mean_gate_neg": mean_gate_neg,
        "expert_selected_alpha": best_alpha,
        "expert_post_frob": expert_val_frob,
        "lm_head_total_frob": lm_head_total_frob,
        "lm_head_rounds": lm_rounds_log,
        "base_dev_val_nll": base_val_nll,
        "final_dev_val_nll_cached": cur_val_nll,
        "final_dev_val_nll_live": live_final_val_nll,
        "cached_vs_live_val_nll_diff": cached_vs_live_val_nll_diff,
        "dev_val_nll_delta": live_final_val_nll - base_val_nll,
        "heldout_coding_nll_24l": {
            "h1_a": base_heldout_nll_a,
            "h1_b": base_heldout_nll_b,
            "h1_c": base_heldout_nll_c,
            "combined": base_heldout_nll_all,
        },
        "heldout_coding_nll_26l": {
            "h1_a": post_heldout_nll_a,
            "h1_b": post_heldout_nll_b,
            "h1_c": post_heldout_nll_c,
            "combined": post_heldout_nll_all,
        },
        "heldout_coding_nll_delta": {
            "h1_a": post_heldout_nll_a - base_heldout_nll_a,
            "h1_b": post_heldout_nll_b - base_heldout_nll_b,
            "h1_c": post_heldout_nll_c - base_heldout_nll_c,
            "combined": post_heldout_nll_all - base_heldout_nll_all,
        },
        "optimizer_updates": optimizer_updates,
        "consolidation_wall_secs": consolidation_wall_secs,
        "general_retention_total": eval_ret.len(),
        "general_retention_24l_passed": base_eval_ret_pass,
        "general_retention_26l_passed": post_eval_ret_pass,
        "general_retention_regressions": eval_ret_regressions,
        "active_gpu_secs": active_gpu_secs,
    });

    Ok(TrackH2BOutcome {
        arm_24l_a,
        arm_24l_base_a,
        arm_24l_b,
        arm_24l_c,
        arm_26l_a,
        arm_26l_base_a,
        arm_26l_b,
        arm_26l_c,
        optimizer_updates,
        active_gpu_secs,
        rwkv7_device,
        rwkv7_24l_tel: tel_24l,
        rwkv7_26l_tel: tel_26l,
        details,
    })
}

// ---------------------------------------------------------------------------
// Top-Level Entrypoint & Live Multi-Spark GPU Orchestrator
// ---------------------------------------------------------------------------

pub fn run_hard_frontier_rsi(cfg: &HardFrontierRsiConfig) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    if cfg.track_h2b_only && cfg.skip_track_b {
        bail!("--track-h2b-only and --skip-track-b are mutually exclusive");
    }
    if cfg.cumulative_gpu_cap_secs > DEFAULT_H2_DEV_GPU_HARD_CAP_SECS {
        bail!(
            "cumulative_gpu_cap_secs ({}) exceeds binding dev GPU hard cap ({})",
            cfg.cumulative_gpu_cap_secs,
            DEFAULT_H2_DEV_GPU_HARD_CAP_SECS
        );
    }
    if cfg.pre_gpu_only {
        return run_pre_gpu_verification(cfg);
    }

    #[cfg(not(feature = "cuda"))]
    {
        bail!("live GPU Wave H2 execution requires building rsi-runner with `--features cuda` (or pass `--pre-gpu-only`)");
    }

    #[cfg(feature = "cuda")]
    {
        if cfg.track_h2b_only {
            run_track_h2b_standalone_live_gpu(cfg)
        } else {
            run_hard_frontier_rsi_live_gpu(cfg)
        }
    }
}

#[cfg(feature = "cuda")]
fn run_track_h2b_standalone_live_gpu(cfg: &HardFrontierRsiConfig) -> Result<Value> {
    let t0 = Instant::now();
    let timeout = Duration::from_secs(cfg.subprocess_timeout_secs.clamp(1, 5));
    let compile_timeout = Duration::from_secs(cfg.rustc_compile_timeout_secs.clamp(1, 5));
    let rwkv7_dir = cfg
        .rwkv7_dir
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("--rwkv7-dir is required for --track-h2b-only run"))?;

    // Load exact N = 88 Wave H1 suite (48 HumanEval+ + 24 compiler-lab + 16 Multi-File Rust SWE)
    let (manifest, manifest_sha256, h1a_tasks) =
        load_h1a_tasks(&cfg.dataset_dir, &cfg.manifest_path, false)?;
    let h1b_tasks = build_h1b_tasks();
    let h1b_edge_vectors = build_h1b_edge_vectors();
    let mut h1b_goldens = Vec::with_capacity(h1b_tasks.len());
    for task in &h1b_tasks {
        let run = compile_and_run_h2b_probes(
            &task.reference_solution,
            &h1b_edge_vectors,
            &cfg.rustc_bin,
            compile_timeout,
            timeout,
            cfg.sandbox_mem_mb,
        )?;
        h1b_goldens.push(run.outputs.ok_or_else(|| {
            anyhow::anyhow!(
                "H1-B reference failed for {}: {:?}",
                task.task_id,
                run.error_diag
            )
        })?);
    }
    let h1c_tasks = build_h1c_tasks();

    // Strictly `&str`-only prompts across all 3 tracks (ZERO hidden test leaks!)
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

    eprintln!(
        "[wave-h2b] Running standalone Track H2-B (`RWKV7-G1j-1.5B` `24L -> 26L` zero-drift coding sleep) on exact N={} frontier...",
        all_prompts.len()
    );
    let tb = run_track_h2b_sleep_consolidation(
        cfg,
        rwkv7_dir,
        &all_prompts,
        &h1a_tasks,
        &h1b_tasks,
        &h1b_edge_vectors,
        &h1b_goldens,
        &h1c_tasks,
        timeout,
        compile_timeout,
    )?;

    let concat3 = |a: &[bool], b: &[bool], c: &[bool]| -> Vec<bool> {
        a.iter().chain(b.iter()).chain(c.iter()).copied().collect()
    };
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

    let r24_all = concat3(&tb.arm_24l_a, &tb.arm_24l_b, &tb.arm_24l_c);
    let r26_all = concat3(&tb.arm_26l_a, &tb.arm_26l_b, &tb.arm_26l_c);
    let total_wall_secs = t0.elapsed().as_secs_f64();
    let cumulative_active_gpu_secs = tb.active_gpu_secs;

    let report = sort_json_value(&json!({
        "format": HARD_FRONTIER_RSI_FORMAT,
        "mode": "live_gpu_track_h2b_standalone",
        "status": "COMPLETE",
        "enabled": true,
        "regime": "sleep_consolidation",
        "alpha_spent": 0.0,
        "teacher_calls": 0,
        "optimizer_updates": tb.optimizer_updates,
        "ground_truth_peeking": false,
        "cross_arm_memoization": false,
        "cross_arm_memoization_scope": "none_fresh_independent_24l_and_26l_gpu_runs",
        "prompt_caching_disabled": true,
        "compiler_lab_commit": DEFAULT_H1_COMPILER_LAB_COMMIT,
        "rsilab_commit": cfg.rsilab_commit,
        "gpu_accounting": {
            "total_wall_secs": total_wall_secs,
            "cumulative_active_gpu_secs": cumulative_active_gpu_secs,
            "rwkv7_active_gpu_secs": tb.active_gpu_secs,
            "configured_cumulative_gpu_cap_secs": cfg.cumulative_gpu_cap_secs,
            "binding_dev_gpu_hard_cap_secs": DEFAULT_H2_DEV_GPU_HARD_CAP_SECS,
            "within_configured_cap": cumulative_active_gpu_secs <= cfg.cumulative_gpu_cap_secs,
            "within_binding_dev_gpu_cap": cumulative_active_gpu_secs <= DEFAULT_H2_DEV_GPU_HARD_CAP_SECS && total_wall_secs <= DEFAULT_H2_DEV_GPU_HARD_CAP_SECS,
        },
        "devices": {
            "rwkv7": tb.rwkv7_device,
        },
        "models": {
            "rwkv7": cfg.rwkv7_model_name,
        },
        "external_dataset": {
            "source_repo": manifest.source_repo,
            "release_tag": manifest.release_tag,
            "archive_sha256": manifest.archive_sha256,
            "manifest_sha256": manifest_sha256,
            "slice": "hard48",
        },
        "arms": {
            ARM_H2B_RWKV7_FROZEN_24L: arm_summary(&tb.arm_24l_a, tb.arm_24l_base_a, &tb.arm_24l_b, &tb.arm_24l_c),
            ARM_H2B_RWKV7_SLEEP_26L: arm_summary(&tb.arm_26l_a, tb.arm_26l_base_a, &tb.arm_26l_b, &tb.arm_26l_c),
        },
        "paired_comparisons": {
            "rwkv7_sleep_26l_vs_frozen_24l": paired_mcnemar_report(ARM_H2B_RWKV7_SLEEP_26L, &r26_all, ARM_H2B_RWKV7_FROZEN_24L, &r24_all)?,
            "rwkv7_sleep_26l_vs_frozen_24l_h1_a": paired_mcnemar_report(ARM_H2B_RWKV7_SLEEP_26L, &tb.arm_26l_a, ARM_H2B_RWKV7_FROZEN_24L, &tb.arm_24l_a)?,
            "rwkv7_sleep_26l_vs_frozen_24l_h1_b": paired_mcnemar_report(ARM_H2B_RWKV7_SLEEP_26L, &tb.arm_26l_b, ARM_H2B_RWKV7_FROZEN_24L, &tb.arm_24l_b)?,
            "rwkv7_sleep_26l_vs_frozen_24l_h1_c": paired_mcnemar_report(ARM_H2B_RWKV7_SLEEP_26L, &tb.arm_26l_c, ARM_H2B_RWKV7_FROZEN_24L, &tb.arm_24l_c)?,
        },
        "track_h2_b_sleep_consolidation": {
            "details": tb.details,
        },
        "telemetry": {
            "rwkv7_24l": tb.rwkv7_24l_tel,
            "rwkv7_26l": tb.rwkv7_26l_tel,
        },
    }));

    assert_no_h2_host_leaks(&report)?;
    fs::create_dir_all(&cfg.run_root)?;
    let out_path = cfg
        .results_out
        .clone()
        .unwrap_or_else(|| cfg.run_root.join(HARD_FRONTIER_H2B_RESULTS_FILE));
    assert_writable_h1_path(&out_path, "h2b_results_out")?;
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&out_path, serde_json::to_string_pretty(&report)? + "\n")?;
    Ok(report)
}

#[cfg(feature = "cuda")]
fn run_hard_frontier_rsi_live_gpu(cfg: &HardFrontierRsiConfig) -> Result<Value> {
    let t0 = Instant::now();
    let timeout = Duration::from_secs(cfg.subprocess_timeout_secs.clamp(1, 5));
    let compile_timeout = Duration::from_secs(cfg.rustc_compile_timeout_secs.clamp(1, 5));

    let qwen3_dir = cfg
        .qwen3_dir
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("--qwen3-dir is required for live GPU Wave H2 run"))?;
    let llama_url = cfg
        .llama_url
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("--llama-url is required for live GPU Wave H2 run"))?;
    if !cfg.skip_track_b && cfg.rwkv7_dir.is_none() {
        bail!("--rwkv7-dir is required unless --skip-track-b is passed");
    }

    // Load exact N = 88 Wave H1 suite (48 HumanEval+ + 24 compiler-lab + 16 Multi-File Rust SWE)
    let (manifest, manifest_sha256, h1a_tasks) =
        load_h1a_tasks(&cfg.dataset_dir, &cfg.manifest_path, false)?;
    let h1b_tasks = build_h1b_tasks();
    let h1b_edge_vectors = build_h1b_edge_vectors();
    let mut h1b_goldens = Vec::with_capacity(h1b_tasks.len());
    for task in &h1b_tasks {
        let run = compile_and_run_h2b_probes(
            &task.reference_solution,
            &h1b_edge_vectors,
            &cfg.rustc_bin,
            compile_timeout,
            timeout,
            cfg.sandbox_mem_mb,
        )?;
        h1b_goldens.push(run.outputs.ok_or_else(|| {
            anyhow::anyhow!(
                "H1-B reference failed for {}: {:?}",
                task.task_id,
                run.error_diag
            )
        })?);
    }
    let h1c_tasks = build_h1c_tasks();
    let h1b_public_probes = build_h2b_public_diff_probes();

    // Strictly `&str`-only prompts across all 3 tracks (ZERO hidden test leaks!)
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

    let track_b_reserved = if cfg.skip_track_b {
        0.0
    } else {
        cfg.track_b_gpu_budget_secs
    };
    let track_a_gpu_cap = (cfg.cumulative_gpu_cap_secs - track_b_reserved).max(900.0);

    let mut spark_qwen3_active_secs = 0.0_f64;
    let mut spark_inkling_active_secs = 0.0_f64;

    // -----------------------------------------------------------------------
    // Track H2-A Phase 1: Parallel Fresh Round-0 (`Inkling-2-Mini` || `Qwen3-8B`)
    // -----------------------------------------------------------------------
    let inkling = H1InklingHttpClient::from_url(llama_url)?;
    let t_qload = Instant::now();
    let mut qwen3 = Qwen3LiveBatchClient::load(
        qwen3_dir,
        cfg.max_qwen3_layers,
        cfg.require_cuda,
        cfg.max_new_tokens,
        cfg.qwen3_batch_size,
    )?;
    spark_qwen3_active_secs += t_qload.elapsed().as_secs_f64();
    let qwen3_device = qwen3.device_name();

    let qwen3_chat_prompts: Vec<String> = all_prompts
        .iter()
        .map(|p| format_qwen3_code_chat_prompt(p))
        .collect();

    eprintln!(
        "[wave-h2] Phase 1: Launching Round-0 Inkling (parallel HTTP) || Qwen3-8B (local CUDA) on N={} tasks...",
        all_prompts.len()
    );
    let (qwen3_r0_res, inkling_r0_res, q0_secs, i0_secs) = std::thread::scope(|s| {
        let ink_handle = s.spawn(|| {
            let t_i = Instant::now();
            let res = run_inkling_jobs_parallel(
                &inkling,
                &all_prompts,
                cfg.max_new_tokens,
                &stops,
                cfg.inkling_parallel_slots,
            );
            (res, t_i.elapsed().as_secs_f64())
        });
        let t_q = Instant::now();
        let q_res = qwen3.complete_batch(&qwen3_chat_prompts, cfg.max_new_tokens, &stops);
        let q_secs = t_q.elapsed().as_secs_f64();
        let (i_res, i_secs) = ink_handle.join().expect("Round-0 Inkling thread");
        (q_res, i_res, q_secs, i_secs)
    });
    spark_qwen3_active_secs += q0_secs;
    spark_inkling_active_secs += i0_secs;
    let qwen3_r0_raw: Vec<String> = qwen3_r0_res?.into_iter().map(|o| o.raw_completion).collect();
    let inkling_r0_raw: Vec<String> = inkling_r0_res?.into_iter().map(|o| o.raw_completion).collect();
    eprintln!(
        "[wave-h2] Round-0 complete: Qwen3={q0_secs:.1}s, Inkling={i0_secs:.1}s, cumulative_gpu={:.1}s / {:.1}s",
        spark_qwen3_active_secs + spark_inkling_active_secs,
        cfg.cumulative_gpu_cap_secs
    );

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
    let (qwen_a0, qwen_b0, qwen_c0) = extract_all(&qwen3_r0_raw);
    let (ink_a0, ink_b0, ink_c0) = extract_all(&inkling_r0_raw);

    // Zero-hidden-test Round-0 differential & compile checks across all 88 tasks
    let mut h1a_fuzz_cur: Vec<H2ADiffFuzzResult> = Vec::with_capacity(n_a);
    for i in 0..n_a {
        h1a_fuzz_cur.push(run_h2a_zero_hidden_diff_fuzz(
            &h1a_tasks[i].prompt,
            &h1a_tasks[i].entry_point,
            &ink_a0[i],
            Some(&qwen_a0[i]),
            cfg.diff_fuzz_probes,
            &cfg.python_bin,
            timeout,
            cfg.sandbox_mem_mb,
        )?);
    }
    let mut h1b_ink_cur: Vec<H2BProbeRun> = Vec::with_capacity(n_b);
    let mut h1b_qwen_cur: Vec<H2BProbeRun> = Vec::with_capacity(n_b);
    for i in 0..n_b {
        h1b_ink_cur.push(compile_and_run_h2b_probes(
            &ink_b0[i],
            &h1b_public_probes,
            &cfg.rustc_bin,
            compile_timeout,
            timeout,
            cfg.sandbox_mem_mb,
        )?);
        h1b_qwen_cur.push(compile_and_run_h2b_probes(
            &qwen_b0[i],
            &h1b_public_probes,
            &cfg.rustc_bin,
            compile_timeout,
            timeout,
            cfg.sandbox_mem_mb,
        )?);
    }
    let mut h1c_ink_cur: Vec<H2CCompileCheck> = Vec::with_capacity(n_c);
    let mut h1c_qwen_cur: Vec<H2CCompileCheck> = Vec::with_capacity(n_c);
    for i in 0..n_c {
        h1c_ink_cur.push(check_h2c_public_compile_gate(
            &h1c_tasks[i],
            &ink_c0[i],
            &cfg.rustc_bin,
            compile_timeout,
        )?);
        h1c_qwen_cur.push(check_h2c_public_compile_gate(
            &h1c_tasks[i],
            &qwen_c0[i],
            &cfg.rustc_bin,
            compile_timeout,
        )?);
    }

    // Arm 3: Zero-repair Compile/Public-Check Gated + Inkling-Priority Ensemble
    let (ens_a, ens_b, ens_c, ens_diag) = build_compile_priority_ensemble(
        &h1a_tasks,
        &h1c_tasks,
        &ink_a0,
        &qwen_a0,
        &h1a_fuzz_cur,
        &ink_b0,
        &qwen_b0,
        &h1b_ink_cur,
        &h1b_qwen_cur,
        &ink_c0,
        &qwen_c0,
        &h1c_ink_cur,
        &h1c_qwen_cur,
    );

    // -----------------------------------------------------------------------
    // Track H2-A Phase 2: Live Multi-Round Counterexample-Guided Diff Repair
    // -----------------------------------------------------------------------
    let mut ink_a_cur = ink_a0.clone();
    let mut qwen_a_cur = qwen_a0.clone();
    let mut ink_b_cur = ink_b0.clone();
    let mut qwen_b_cur = qwen_b0.clone();
    let mut ink_c_cur = ink_c0.clone();
    let mut qwen_c_cur = qwen_c0.clone();

    let mut repair_rounds_log = Vec::new();
    let mut total_a_disagreements_r0 = 0usize;
    let mut total_b_disagreements_r0 = 0usize;
    let mut total_c_triggers_r0 = 0usize;
    let mut total_a_consensus_after_repair = 0usize;
    let mut total_b_consensus_after_repair = 0usize;
    let mut total_c_consensus_after_repair = 0usize;
    let mut total_repair_calls_per_model = 0usize;

    for round_idx in 1..=cfg.max_repair_rounds.clamp(1, 2) {
        let mut jobs: Vec<RepairTrack> = Vec::new();
        let mut ink_repair_prompts: Vec<String> = Vec::new();
        let mut qwen_repair_prompts: Vec<String> = Vec::new();

        // H1-A triggers (zero hidden test peeking!)
        let mut round_a_triggers = 0usize;
        for i in 0..n_a {
            let f = &h1a_fuzz_cur[i];
            if let Some(ref dis) = f.first_disagreement {
                round_a_triggers += 1;
                if round_idx == 1 {
                    total_a_disagreements_r0 += 1;
                }
                jobs.push(RepairTrack::H1A(i));
                // In `h1a_fuzz_cur`, cand_a = ink, cand_b = qwen.
                ink_repair_prompts.push(build_h1a_diff_repair_prompt(
                    &h1a_tasks[i].prompt,
                    &ink_a_cur[i],
                    &qwen_a_cur[i],
                    dis,
                ));
                let swapped = H1ADiffDisagreement {
                    input_repr: dis.input_repr.clone(),
                    cand_a_output: dis.cand_b_output.clone(),
                    cand_b_output: dis.cand_a_output.clone(),
                };
                qwen_repair_prompts.push(format_qwen3_code_chat_prompt(
                    &build_h1a_diff_repair_prompt(
                        &h1a_tasks[i].prompt,
                        &qwen_a_cur[i],
                        &ink_a_cur[i],
                        &swapped,
                    ),
                ));
            } else if !f.a_public_ok || !f.b_public_ok {
                round_a_triggers += 1;
                if round_idx == 1 {
                    total_a_disagreements_r0 += 1;
                }
                jobs.push(RepairTrack::H1A(i));
                ink_repair_prompts.push(build_h2a_public_failure_repair_prompt(
                    &h1a_tasks[i].prompt,
                    &ink_a_cur[i],
                    f.a_public_failure.as_deref(),
                    &qwen_a_cur[i],
                    f.b_public_ok,
                ));
                qwen_repair_prompts.push(format_qwen3_code_chat_prompt(
                    &build_h2a_public_failure_repair_prompt(
                        &h1a_tasks[i].prompt,
                        &qwen_a_cur[i],
                        f.b_public_failure.as_deref(),
                        &ink_a_cur[i],
                        f.a_public_ok,
                    ),
                ));
            }
        }

        // H1-B triggers (zero hidden test peeking!)
        let mut round_b_triggers = 0usize;
        for i in 0..n_b {
            match (&h1b_ink_cur[i].outputs, &h1b_qwen_cur[i].outputs) {
                (Some(io), Some(qo)) => {
                    if let Some((idx, (&iv, &qv))) = io
                        .iter()
                        .zip(qo.iter())
                        .enumerate()
                        .find(|(_, (a, b))| a != b)
                    {
                        let (px, py) = h1b_public_probes[idx];
                        round_b_triggers += 1;
                        if round_idx == 1 {
                            total_b_disagreements_r0 += 1;
                        }
                        jobs.push(RepairTrack::H1B(i));
                        ink_repair_prompts.push(build_h1b_diff_repair_prompt(
                            &h1b_tasks[i].prompt,
                            &ink_b_cur[i],
                            &qwen_b_cur[i],
                            px,
                            py,
                            iv,
                            qv,
                        ));
                        qwen_repair_prompts.push(format_qwen3_code_chat_prompt(
                            &build_h1b_diff_repair_prompt(
                                &h1b_tasks[i].prompt,
                                &qwen_b_cur[i],
                                &ink_b_cur[i],
                                px,
                                py,
                                qv,
                                iv,
                            ),
                        ));
                    }
                }
                (Some(_), None) | (None, Some(_)) | (None, None) => {
                    round_b_triggers += 1;
                    if round_idx == 1 {
                        total_b_disagreements_r0 += 1;
                    }
                    jobs.push(RepairTrack::H1B(i));
                    ink_repair_prompts.push(build_h2b_compile_repair_prompt(
                        &h1b_tasks[i].prompt,
                        &ink_b_cur[i],
                        h1b_ink_cur[i]
                            .error_diag
                            .as_deref()
                            .unwrap_or("peer failed compile; double-check all edge cases"),
                        &qwen_b_cur[i],
                        h1b_qwen_cur[i].outputs.is_some(),
                    ));
                    qwen_repair_prompts.push(format_qwen3_code_chat_prompt(
                        &build_h2b_compile_repair_prompt(
                            &h1b_tasks[i].prompt,
                            &qwen_b_cur[i],
                            h1b_qwen_cur[i]
                                .error_diag
                                .as_deref()
                                .unwrap_or("peer failed compile; double-check all edge cases"),
                            &ink_b_cur[i],
                            h1b_ink_cur[i].outputs.is_some(),
                        ),
                    ));
                }
            }
        }

        // H1-C triggers (zero hidden test peeking!)
        let mut round_c_triggers = 0usize;
        for i in 0..n_c {
            let need_c = !h1c_ink_cur[i].passed_public_gate()
                || !h1c_qwen_cur[i].passed_public_gate()
                || (round_idx == 1 && normalize_ws(&ink_c_cur[i]) != normalize_ws(&qwen_c_cur[i]));
            if need_c {
                round_c_triggers += 1;
                if round_idx == 1 {
                    total_c_triggers_r0 += 1;
                }
                jobs.push(RepairTrack::H1C(i));
                ink_repair_prompts.push(build_h2c_diff_repair_prompt(
                    &h1c_tasks[i],
                    &ink_c_cur[i],
                    &h1c_ink_cur[i],
                    &qwen_c_cur[i],
                    &h1c_qwen_cur[i],
                ));
                qwen_repair_prompts.push(format_qwen3_code_chat_prompt(
                    &build_h2c_diff_repair_prompt(
                        &h1c_tasks[i],
                        &qwen_c_cur[i],
                        &h1c_qwen_cur[i],
                        &ink_c_cur[i],
                        &h1c_ink_cur[i],
                    ),
                ));
            }
        }

        if jobs.is_empty() {
            repair_rounds_log.push(json!({
                "round": round_idx,
                "triggered_tasks": 0,
                "status": "all_consensus_no_repair_needed",
            }));
            break;
        }

        // Hard cumulative active GPU budget check BEFORE launching repair round!
        let cur_gpu = spark_qwen3_active_secs + spark_inkling_active_secs;
        let est_round_gpu = (jobs.len() as f64) * 9.5;
        let allow_round = if round_idx == 1 {
            cur_gpu < track_a_gpu_cap - 40.0
        } else {
            cur_gpu + est_round_gpu <= track_a_gpu_cap
        };
        if !allow_round {
            eprintln!(
                "[wave-h2] Skipping repair round {round_idx} ({} jobs, est={est_round_gpu:.1}s) to respect track_a_gpu_cap={track_a_gpu_cap:.1}s (cur={cur_gpu:.1}s)",
                jobs.len()
            );
            repair_rounds_log.push(json!({
                "round": round_idx,
                "triggered_tasks": jobs.len(),
                "status": "skipped_gpu_budget_guard",
                "cumulative_gpu_secs_before": cur_gpu,
                "track_a_gpu_cap_secs": track_a_gpu_cap,
            }));
            break;
        }

        eprintln!(
            "[wave-h2] Repair Round {round_idx}: running {} tasks (A={}, B={}, C={}) concurrently on Inkling || Qwen3...",
            jobs.len(),
            round_a_triggers,
            round_b_triggers,
            round_c_triggers
        );
        let (rep_qwen_res, rep_ink_res, rq_secs, ri_secs) = std::thread::scope(|s| {
            let ink_handle = s.spawn(|| {
                let t_i = Instant::now();
                let res = run_inkling_jobs_parallel(
                    &inkling,
                    &ink_repair_prompts,
                    cfg.max_new_tokens,
                    &stops,
                    cfg.inkling_parallel_slots,
                );
                (res, t_i.elapsed().as_secs_f64())
            });
            let t_q = Instant::now();
            let q_res = qwen3.complete_batch(&qwen_repair_prompts, cfg.max_new_tokens, &stops);
            let q_secs = t_q.elapsed().as_secs_f64();
            let (i_res, i_secs) = ink_handle.join().expect("Repair Inkling thread");
            (q_res, i_res, q_secs, i_secs)
        });
        spark_qwen3_active_secs += rq_secs;
        spark_inkling_active_secs += ri_secs;
        total_repair_calls_per_model += jobs.len();

        let rep_qwen = rep_qwen_res?;
        let rep_ink = rep_ink_res?;

        let mut r_a_cons = 0usize;
        let mut r_b_cons = 0usize;
        let mut r_c_cons = 0usize;
        let mut r_monotonic_guards = 0usize;

        for (slot, job) in jobs.iter().enumerate() {
            match *job {
                RepairTrack::H1A(i) => {
                    let new_i = extract_h1a_python_candidate(
                        &rep_ink[slot].raw_completion,
                        &h1a_tasks[i].prompt,
                        &h1a_tasks[i].prompt_prefix,
                        &h1a_tasks[i].entry_point,
                    );
                    let new_q = extract_h1a_python_candidate(
                        &rep_qwen[slot].raw_completion,
                        &h1a_tasks[i].prompt,
                        &h1a_tasks[i].prompt_prefix,
                        &h1a_tasks[i].entry_point,
                    );
                    let f_new = run_h2a_zero_hidden_diff_fuzz(
                        &h1a_tasks[i].prompt,
                        &h1a_tasks[i].entry_point,
                        &new_i,
                        Some(&new_q),
                        cfg.diff_fuzz_probes,
                        &cfg.python_bin,
                        timeout,
                        cfg.sandbox_mem_mb,
                    )?;
                    // Monotonic zero-hidden-test check guard per model
                    let old_f = &h1a_fuzz_cur[i];
                    let accept_i = (f_new.a_syntax_ok && f_new.a_public_ok)
                        || !(old_f.a_syntax_ok && old_f.a_public_ok);
                    let accept_q = (f_new.b_syntax_ok && f_new.b_public_ok)
                        || !(old_f.b_syntax_ok && old_f.b_public_ok);
                    if accept_i {
                        ink_a_cur[i] = new_i;
                    } else {
                        r_monotonic_guards += 1;
                    }
                    if accept_q {
                        qwen_a_cur[i] = new_q;
                    } else {
                        r_monotonic_guards += 1;
                    }
                    let f_final = if accept_i && accept_q {
                        f_new
                    } else {
                        run_h2a_zero_hidden_diff_fuzz(
                            &h1a_tasks[i].prompt,
                            &h1a_tasks[i].entry_point,
                            &ink_a_cur[i],
                            Some(&qwen_a_cur[i]),
                            cfg.diff_fuzz_probes,
                            &cfg.python_bin,
                            timeout,
                            cfg.sandbox_mem_mb,
                        )?
                    };
                    if f_final.agreed_all && f_final.a_public_ok && f_final.b_public_ok {
                        r_a_cons += 1;
                    }
                    h1a_fuzz_cur[i] = f_final;
                }
                RepairTrack::H1B(i) => {
                    let new_i = extract_rust_code_block(&rep_ink[slot].raw_completion);
                    let new_q = extract_rust_code_block(&rep_qwen[slot].raw_completion);
                    let ri_run = compile_and_run_h2b_probes(
                        &new_i,
                        &h1b_public_probes,
                        &cfg.rustc_bin,
                        compile_timeout,
                        timeout,
                        cfg.sandbox_mem_mb,
                    )?;
                    let rq_run = compile_and_run_h2b_probes(
                        &new_q,
                        &h1b_public_probes,
                        &cfg.rustc_bin,
                        compile_timeout,
                        timeout,
                        cfg.sandbox_mem_mb,
                    )?;
                    if ri_run.outputs.is_some() || h1b_ink_cur[i].outputs.is_none() {
                        ink_b_cur[i] = new_i;
                        h1b_ink_cur[i] = ri_run;
                    } else {
                        r_monotonic_guards += 1;
                    }
                    if rq_run.outputs.is_some() || h1b_qwen_cur[i].outputs.is_none() {
                        qwen_b_cur[i] = new_q;
                        h1b_qwen_cur[i] = rq_run;
                    } else {
                        r_monotonic_guards += 1;
                    }
                    if let (Some(io), Some(qo)) =
                        (&h1b_ink_cur[i].outputs, &h1b_qwen_cur[i].outputs)
                        && io == qo
                    {
                        r_b_cons += 1;
                    }
                }
                RepairTrack::H1C(i) => {
                    let new_i = extract_rust_code_block(&rep_ink[slot].raw_completion);
                    let new_q = extract_rust_code_block(&rep_qwen[slot].raw_completion);
                    let ci = check_h2c_public_compile_gate(
                        &h1c_tasks[i],
                        &new_i,
                        &cfg.rustc_bin,
                        compile_timeout,
                    )?;
                    let cq = check_h2c_public_compile_gate(
                        &h1c_tasks[i],
                        &new_q,
                        &cfg.rustc_bin,
                        compile_timeout,
                    )?;
                    if ci.passed_public_gate() || !h1c_ink_cur[i].passed_public_gate() {
                        ink_c_cur[i] = new_i;
                        h1c_ink_cur[i] = ci;
                    } else {
                        r_monotonic_guards += 1;
                    }
                    if cq.passed_public_gate() || !h1c_qwen_cur[i].passed_public_gate() {
                        qwen_c_cur[i] = new_q;
                        h1c_qwen_cur[i] = cq;
                    } else {
                        r_monotonic_guards += 1;
                    }
                    if h1c_ink_cur[i].passed_public_gate()
                        && h1c_qwen_cur[i].passed_public_gate()
                        && normalize_ws(&ink_c_cur[i]) == normalize_ws(&qwen_c_cur[i])
                    {
                        r_c_cons += 1;
                    }
                }
            }
        }

        total_a_consensus_after_repair += r_a_cons;
        total_b_consensus_after_repair += r_b_cons;
        total_c_consensus_after_repair += r_c_cons;
        eprintln!(
            "[wave-h2] Repair Round {round_idx} done: Qwen3={rq_secs:.1}s, Inkling={ri_secs:.1}s, consensus=(A:{r_a_cons}, B:{r_b_cons}, C:{r_c_cons}), cumulative_gpu={:.1}s",
            spark_qwen3_active_secs + spark_inkling_active_secs
        );
        repair_rounds_log.push(json!({
            "round": round_idx,
            "status": "EXECUTED",
            "triggered_tasks": jobs.len(),
            "h1_a_triggered": round_a_triggers,
            "h1_b_triggered": round_b_triggers,
            "h1_c_triggered": round_c_triggers,
            "h1_a_reached_consensus": r_a_cons,
            "h1_b_reached_consensus": r_b_cons,
            "h1_c_reached_consensus": r_c_cons,
            "monotonic_safety_guards_triggered": r_monotonic_guards,
            "qwen3_active_secs": rq_secs,
            "inkling_active_secs": ri_secs,
        }));
    }

    // Arm 4 final selection: identical Inkling-priority arbitration on post-repair candidates!
    let (diff_a, diff_b, diff_c, diff_arb_diag) = build_compile_priority_ensemble(
        &h1a_tasks,
        &h1c_tasks,
        &ink_a_cur,
        &qwen_a_cur,
        &h1a_fuzz_cur,
        &ink_b_cur,
        &qwen_b_cur,
        &h1b_ink_cur,
        &h1b_qwen_cur,
        &ink_c_cur,
        &qwen_c_cur,
        &h1c_ink_cur,
        &h1c_qwen_cur,
    );

    let qwen3_tel = qwen3.telemetry();
    let inkling_tel = inkling.telemetry();
    // Free Qwen3 GPU VRAM completely BEFORE Track H2-B loads RWKV7-G1j-1.5B!
    drop(qwen3);

    // -----------------------------------------------------------------------
    // Track H2-B: Zero-Drift `24L -> 26L` Coding Sleep Consolidation on RWKV-7
    // -----------------------------------------------------------------------
    let mut spark_rwkv7_active_secs = 0.0_f64;
    let mut track_b_outcome: Option<TrackH2BOutcome> = None;
    let track_b_status_note: String;
    let cur_gpu_after_a = spark_qwen3_active_secs + spark_inkling_active_secs;

    if cfg.skip_track_b {
        track_b_status_note = "skipped_by_flag".into();
    } else if cur_gpu_after_a + 120.0 > cfg.cumulative_gpu_cap_secs {
        track_b_status_note = format!(
            "skipped_gpu_budget_guard (cumulative_after_track_a={cur_gpu_after_a:.1}s, cap={:.1}s)",
            cfg.cumulative_gpu_cap_secs
        );
    } else if let Some(ref rwkv7_dir) = cfg.rwkv7_dir {
        eprintln!(
            "[wave-h2] Track H2-B: Running 24L -> 26L zero-drift coding sleep consolidation on RWKV7-G1j-1.5B (remaining_budget={:.1}s)...",
            cfg.cumulative_gpu_cap_secs - cur_gpu_after_a
        );
        let res_b = run_track_h2b_sleep_consolidation(
            cfg,
            rwkv7_dir,
            &all_prompts,
            &h1a_tasks,
            &h1b_tasks,
            &h1b_edge_vectors,
            &h1b_goldens,
            &h1c_tasks,
            timeout,
            compile_timeout,
        )?;
        spark_rwkv7_active_secs = res_b.active_gpu_secs;
        track_b_outcome = Some(res_b);
        track_b_status_note = "COMPLETE".into();
    } else {
        track_b_status_note = "skipped_missing_rwkv7_dir".into();
    }

    // -----------------------------------------------------------------------
    // Final Hidden Oracle Grading across ALL Track H2-A arms (ZERO peeking!)
    // -----------------------------------------------------------------------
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
                &h1b_edge_vectors,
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

    let (q_a, q_b, q_c, q_base_a) = eval_arm(&qwen_a0, &qwen_b0, &qwen_c0)?;
    let (i_a, i_b, i_c, i_base_a) = eval_arm(&ink_a0, &ink_b0, &ink_c0)?;
    let (e_a, e_b, e_c, e_base_a) = eval_arm(&ens_a, &ens_b, &ens_c)?;
    let (d_a, d_b, d_c, d_base_a) = eval_arm(&diff_a, &diff_b, &diff_c)?;
    // Diagnostic-only post-repair single-model scores (measures how much each model learned from peer!)
    let (ir_a, ir_b, ir_c, _) = eval_arm(&ink_a_cur, &ink_b_cur, &ink_c_cur)?;
    let (qr_a, qr_b, qr_c, _) = eval_arm(&qwen_a_cur, &qwen_b_cur, &qwen_c_cur)?;

    let concat3 = |a: &[bool], b: &[bool], c: &[bool]| -> Vec<bool> {
        a.iter().chain(b.iter()).chain(c.iter()).copied().collect()
    };
    let q_all = concat3(&q_a, &q_b, &q_c);
    let i_all = concat3(&i_a, &i_b, &i_c);
    let e_all = concat3(&e_a, &e_b, &e_c);
    let d_all = concat3(&d_a, &d_b, &d_c);
    let ir_all = concat3(&ir_a, &ir_b, &ir_c);
    let qr_all = concat3(&qr_a, &qr_b, &qr_c);

    let union_r0_passed = i_all
        .iter()
        .zip(q_all.iter())
        .filter(|&(&a, &b)| a || b)
        .count();
    let union_post_repair_passed = ir_all
        .iter()
        .zip(qr_all.iter())
        .filter(|&(&a, &b)| a || b)
        .count();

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

    let cumulative_active_gpu_secs =
        spark_qwen3_active_secs + spark_inkling_active_secs + spark_rwkv7_active_secs;
    let total_wall_secs = t0.elapsed().as_secs_f64();

    let (
        optimizer_updates_total,
        track_b_arms_json,
        track_b_paired_json,
        track_b_details_json,
        rwkv7_device_str,
        rwkv7_tel_json,
    ) = if let Some(tb) = track_b_outcome {
        let r24_all = concat3(&tb.arm_24l_a, &tb.arm_24l_b, &tb.arm_24l_c);
        let r26_all = concat3(&tb.arm_26l_a, &tb.arm_26l_b, &tb.arm_26l_c);
        let arms_b = json!({
            ARM_H2B_RWKV7_FROZEN_24L: arm_summary(&tb.arm_24l_a, tb.arm_24l_base_a, &tb.arm_24l_b, &tb.arm_24l_c),
            ARM_H2B_RWKV7_SLEEP_26L: arm_summary(&tb.arm_26l_a, tb.arm_26l_base_a, &tb.arm_26l_b, &tb.arm_26l_c),
        });
        let paired_b = json!({
            "rwkv7_sleep_26l_vs_frozen_24l": paired_mcnemar_report(ARM_H2B_RWKV7_SLEEP_26L, &r26_all, ARM_H2B_RWKV7_FROZEN_24L, &r24_all)?,
            "rwkv7_sleep_26l_vs_frozen_24l_h1_a": paired_mcnemar_report(ARM_H2B_RWKV7_SLEEP_26L, &tb.arm_26l_a, ARM_H2B_RWKV7_FROZEN_24L, &tb.arm_24l_a)?,
            "rwkv7_sleep_26l_vs_frozen_24l_h1_b": paired_mcnemar_report(ARM_H2B_RWKV7_SLEEP_26L, &tb.arm_26l_b, ARM_H2B_RWKV7_FROZEN_24L, &tb.arm_24l_b)?,
            "rwkv7_sleep_26l_vs_frozen_24l_h1_c": paired_mcnemar_report(ARM_H2B_RWKV7_SLEEP_26L, &tb.arm_26l_c, ARM_H2B_RWKV7_FROZEN_24L, &tb.arm_24l_c)?,
        });
        let rtel = json!({
            "rwkv7_24l": tb.rwkv7_24l_tel,
            "rwkv7_26l": tb.rwkv7_26l_tel,
        });
        (
            tb.optimizer_updates,
            arms_b,
            paired_b,
            tb.details,
            Some(tb.rwkv7_device),
            rtel,
        )
    } else {
        (
            0usize,
            json!({}),
            json!({}),
            json!({ "status": track_b_status_note }),
            None,
            json!(null),
        )
    };

    let report = sort_json_value(&json!({
        "format": HARD_FRONTIER_RSI_FORMAT,
        "mode": "live_gpu_hard_frontier_rsi",
        "status": "COMPLETE",
        "enabled": true,
        "regime": "sleep_consolidation",
        "alpha_spent": 0.0,
        "teacher_calls": 0,
        "optimizer_updates": optimizer_updates_total,
        "ground_truth_peeking": false,
        "cross_arm_memoization": true,
        "cross_arm_memoization_scope": "deterministic_greedy_round0_reuse_for_composite_arms_3_and_4",
        "cross_arm_memoization_detail": "Track H2-A Arms 1-2 (arm_h2_qwen3_8b, arm_h2_inkling_2_mini) execute completely fresh parallel GPU runs with cache_prompt=false; composite Arms 3-4 reuse deterministic greedy (temperature=0) Round-0 completions and Arm 4 runs fresh parallel GPU calls for Round-1/Round-2 counterexample-guided differential repairs. Track H2-B RWKV-7 24L vs 26L arms execute completely fresh independent GPU runs with zero cross-arm memoization.",
        "prompt_caching_disabled": true,
        "compiler_lab_commit": DEFAULT_H1_COMPILER_LAB_COMMIT,
        "rsilab_commit": cfg.rsilab_commit,
        "gpu_accounting": {
            "total_wall_secs": total_wall_secs,
            "cumulative_active_gpu_secs": cumulative_active_gpu_secs,
            "qwen3_active_gpu_secs": spark_qwen3_active_secs,
            "inkling_active_gpu_secs": spark_inkling_active_secs,
            "rwkv7_active_gpu_secs": spark_rwkv7_active_secs,
            "configured_cumulative_gpu_cap_secs": cfg.cumulative_gpu_cap_secs,
            "binding_dev_gpu_hard_cap_secs": DEFAULT_H2_DEV_GPU_HARD_CAP_SECS,
            "within_configured_cap": cumulative_active_gpu_secs <= cfg.cumulative_gpu_cap_secs,
            "within_binding_dev_gpu_cap": cumulative_active_gpu_secs <= DEFAULT_H2_DEV_GPU_HARD_CAP_SECS && total_wall_secs <= DEFAULT_H2_DEV_GPU_HARD_CAP_SECS,
        },
        "devices": {
            "qwen3": qwen3_device,
            "rwkv7": rwkv7_device_str,
        },
        "models": {
            "qwen3": cfg.qwen3_model_name,
            "inkling": cfg.inkling_model_name,
            "rwkv7": cfg.rwkv7_model_name,
        },
        "external_dataset": {
            "source_repo": manifest.source_repo,
            "release_tag": manifest.release_tag,
            "archive_sha256": manifest.archive_sha256,
            "manifest_sha256": manifest_sha256,
            "slice": "hard48",
        },
        "arms": {
            ARM_H2_QWEN3_8B: arm_summary(&q_a, q_base_a, &q_b, &q_c),
            ARM_H2_INKLING_2_MINI: arm_summary(&i_a, i_base_a, &i_b, &i_c),
            ARM_H2_COMPILE_PRIORITY_ENSEMBLE: arm_summary(&e_a, e_base_a, &e_b, &e_c),
            ARM_H2_LIVE_CROSS_MODEL_DIFF_REPAIR: arm_summary(&d_a, d_base_a, &d_b, &d_c),
        },
        "track_h2_a_diagnostics": {
            "compile_priority_ensemble": ens_diag,
            "post_repair_arbitration": diff_arb_diag,
            "h1_a_round0_triggers": total_a_disagreements_r0,
            "h1_b_round0_triggers": total_b_disagreements_r0,
            "h1_c_round0_triggers": total_c_triggers_r0,
            "h1_a_repairs_reached_consensus": total_a_consensus_after_repair,
            "h1_b_repairs_reached_consensus": total_b_consensus_after_repair,
            "h1_c_repairs_reached_consensus": total_c_consensus_after_repair,
            "total_repair_calls_per_model": total_repair_calls_per_model,
            "repair_rounds": repair_rounds_log,
            "oracle_union_ceiling_round0": union_r0_passed,
            "oracle_union_ceiling_post_repair": union_post_repair_passed,
            "inkling_post_repair_diagnostic_passed": ir_all.iter().filter(|&&x| x).count(),
            "qwen3_post_repair_diagnostic_passed": qr_all.iter().filter(|&&x| x).count(),
        },
        "paired_comparisons": {
            "diff_repair_vs_inkling": paired_mcnemar_report(ARM_H2_LIVE_CROSS_MODEL_DIFF_REPAIR, &d_all, ARM_H2_INKLING_2_MINI, &i_all)?,
            "diff_repair_vs_compile_priority": paired_mcnemar_report(ARM_H2_LIVE_CROSS_MODEL_DIFF_REPAIR, &d_all, ARM_H2_COMPILE_PRIORITY_ENSEMBLE, &e_all)?,
            "diff_repair_vs_qwen3": paired_mcnemar_report(ARM_H2_LIVE_CROSS_MODEL_DIFF_REPAIR, &d_all, ARM_H2_QWEN3_8B, &q_all)?,
            "compile_priority_vs_inkling": paired_mcnemar_report(ARM_H2_COMPILE_PRIORITY_ENSEMBLE, &e_all, ARM_H2_INKLING_2_MINI, &i_all)?,
            "compile_priority_vs_qwen3": paired_mcnemar_report(ARM_H2_COMPILE_PRIORITY_ENSEMBLE, &e_all, ARM_H2_QWEN3_8B, &q_all)?,
            "inkling_vs_qwen3": paired_mcnemar_report(ARM_H2_INKLING_2_MINI, &i_all, ARM_H2_QWEN3_8B, &q_all)?,
            "diff_repair_vs_inkling_h1_a": paired_mcnemar_report(ARM_H2_LIVE_CROSS_MODEL_DIFF_REPAIR, &d_a, ARM_H2_INKLING_2_MINI, &i_a)?,
            "diff_repair_vs_inkling_h1_b": paired_mcnemar_report(ARM_H2_LIVE_CROSS_MODEL_DIFF_REPAIR, &d_b, ARM_H2_INKLING_2_MINI, &i_b)?,
            "diff_repair_vs_inkling_h1_c": paired_mcnemar_report(ARM_H2_LIVE_CROSS_MODEL_DIFF_REPAIR, &d_c, ARM_H2_INKLING_2_MINI, &i_c)?,
            "qwen3_post_repair_vs_round0": paired_mcnemar_report("qwen3_post_repair", &qr_all, ARM_H2_QWEN3_8B, &q_all)?,
            "inkling_post_repair_vs_round0": paired_mcnemar_report("inkling_post_repair", &ir_all, ARM_H2_INKLING_2_MINI, &i_all)?,
        },
        "track_h2_b_sleep_consolidation": {
            "details": track_b_details_json,
            "arms": track_b_arms_json,
            "paired_comparisons": track_b_paired_json,
        },
        "telemetry": {
            "qwen3": qwen3_tel,
            "inkling": inkling_tel,
            "rwkv7": rwkv7_tel_json,
        }
    }));

    assert_no_h2_host_leaks(&report)?;
    fs::create_dir_all(&cfg.run_root)?;
    let out_path = cfg
        .results_out
        .clone()
        .unwrap_or_else(|| cfg.run_root.join(HARD_FRONTIER_RSI_RESULTS_FILE));
    assert_writable_h1_path(&out_path, "h2_results_out")?;
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&out_path, serde_json::to_string_pretty(&report)? + "\n")?;
    Ok(report)
}

// ---------------------------------------------------------------------------
// Unit & Pre-GPU Hygiene Tests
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
    fn h2_disabled_report_is_strictly_default_off_zero_alpha() {
        let rep = disabled_report();
        assert_eq!(rep["format"], HARD_FRONTIER_RSI_FORMAT);
        assert_eq!(rep["status"], "disabled_default_off");
        assert_eq!(rep["enabled"], false);
        assert_eq!(rep["alpha_spent"], 0.0);
        assert_eq!(rep["teacher_calls"], 0);
        assert_eq!(rep["optimizer_updates"], 0);
        assert_eq!(rep["cross_arm_memoization"], false);
        assert_eq!(rep["ground_truth_peeking"], false);
        assert_eq!(rep["prompt_caching_disabled"], true);
        assert_no_h2_host_leaks(&rep).expect("disabled report has no host leaks");

        let default_cfg = HardFrontierRsiConfig::default();
        assert!(!default_cfg.enabled);
        let run_rep = run_hard_frontier_rsi(&default_cfg).expect("default-off run");
        assert_eq!(run_rep, rep);
    }

    #[test]
    fn h2_host_leak_and_cap_guards_fail_closed() {
        assert!(assert_no_h2_host_leaks(&json!({"ok": "runs/wave-h2/out.json"})).is_ok());
        let bad_home = format!("{}user/model", concat!("/", "home", "/"));
        let bad_ip = format!("http://{}0.11:8080", concat!("192", ".", "168", "."));
        let bad_loop = format!("http://{}:8080", concat!("127", ".", "0", ".", "0", ".", "1"));
        let bad_host = format!("{}-{}", "spark", "0003");
        assert!(assert_no_h2_host_leaks(&json!({"bad": bad_home})).is_err());
        assert!(assert_no_h2_host_leaks(&json!({"bad": bad_ip})).is_err());
        assert!(assert_no_h2_host_leaks(&json!({"bad": bad_loop})).is_err());
        assert!(assert_no_h2_host_leaks(&json!({"bad": bad_host})).is_err());

        let bad_cfg = HardFrontierRsiConfig {
            enabled: true,
            cumulative_gpu_cap_secs: 1801.0,
            ..Default::default()
        };
        assert!(run_hard_frontier_rsi(&bad_cfg).is_err());

        let mutually_exclusive_cfg = HardFrontierRsiConfig {
            enabled: true,
            track_h2b_only: true,
            skip_track_b: true,
            ..Default::default()
        };
        assert!(run_hard_frontier_rsi(&mutually_exclusive_cfg).is_err());
    }

    #[test]
    fn h2a_fuzzer_catches_disagreements_with_and_without_doctests() {
        // Case 1: Docstring with NO `>>>` examples at all — signature fallback must still find counterexample!
        let no_doc_prompt = "def sum_positive(nums: list[int]) -> int:\n    \"\"\"Return the sum of strictly positive ints.\"\"\"\n";
        let cand_good = "def sum_positive(nums: list[int]) -> int:\n    return sum(x for x in nums if x > 0)\n";
        let cand_bug = "def sum_positive(nums: list[int]) -> int:\n    return sum(nums)\n";
        let fuzz = run_h2a_zero_hidden_diff_fuzz(
            no_doc_prompt,
            "sum_positive",
            cand_good,
            Some(cand_bug),
            16,
            DEFAULT_H2_PYTHON_BIN,
            Duration::from_secs(3),
            256,
        )
        .expect("fuzzer without doctests");
        assert!(fuzz.a_syntax_ok && fuzz.b_syntax_ok);
        assert!(fuzz.probes_tested > 0, "signature fallback must generate probes");
        assert!(!fuzz.agreed_all, "must detect disagreement on negative list inputs");
        assert!(fuzz.first_disagreement.is_some());

        // Case 2: Public example failure diagnostic captured cleanly
        let doc_prompt = "def double_it(x: int) -> int:\n    \"\"\"\n    >>> double_it(3)\n    6\n    \"\"\"\n";
        let bad = "def double_it(x: int) -> int:\n    return x + 1\n";
        let fuzz2 = run_h2a_zero_hidden_diff_fuzz(
            doc_prompt,
            "double_it",
            bad,
            Some("def double_it(x: int) -> int:\n    return x * 2\n"),
            8,
            DEFAULT_H2_PYTHON_BIN,
            Duration::from_secs(3),
            256,
        )
        .expect("fuzzer with doctests");
        assert!(!fuzz2.a_public_ok && fuzz2.b_public_ok);
        assert!(fuzz2.a_public_failure.is_some());
    }

    #[test]
    fn h2b_public_probes_and_h2c_compile_gate_work() {
        let probes = build_h2b_public_diff_probes();
        assert_eq!(probes.len(), 24);
        let ok = compile_and_run_h2b_probes(
            "pub fn solve(x: u64, y: u64) -> u64 { x.wrapping_add(y) }",
            &probes,
            DEFAULT_H2_RUSTC_BIN,
            Duration::from_secs(DEFAULT_H2_RUSTC_COMPILE_TIMEOUT_SECS),
            Duration::from_secs(DEFAULT_H2_SUBPROCESS_TIMEOUT_SECS),
            256,
        )
        .expect("ok probe");
        assert!(ok.compiled && ok.outputs.as_ref().map(Vec::len) == Some(24));

        let bad = compile_and_run_h2b_probes(
            "pub fn solve(x: u64, y: u64) -> u64 { undefined_var }",
            &probes,
            DEFAULT_H2_RUSTC_BIN,
            Duration::from_secs(DEFAULT_H2_RUSTC_COMPILE_TIMEOUT_SECS),
            Duration::from_secs(DEFAULT_H2_SUBPROCESS_TIMEOUT_SECS),
            256,
        )
        .expect("bad probe");
        assert!(!bad.compiled && bad.error_diag.is_some());

        let h1c = build_h1c_tasks();
        let chk_gold = check_h2c_public_compile_gate(
            &h1c[0],
            &h1c[0].golden_target_source,
            DEFAULT_H2_RUSTC_BIN,
            Duration::from_secs(DEFAULT_H2_RUSTC_COMPILE_TIMEOUT_SECS),
        )
        .expect("golden gate");
        assert!(chk_gold.passed_public_gate() && chk_gold.changed_from_buggy);

        let chk_empty = check_h2c_public_compile_gate(
            &h1c[0],
            "// stripped api",
            DEFAULT_H2_RUSTC_BIN,
            Duration::from_secs(DEFAULT_H2_RUSTC_COMPILE_TIMEOUT_SECS),
        )
        .expect("empty gate");
        assert!(!chk_empty.preserves_public_api && !chk_empty.passed_public_gate());
    }

    #[test]
    fn h2b_dev_curriculum_is_disjoint_from_h1_and_all_16_references_pass() {
        let root = workspace_root();
        let dataset_dir = root.join(DEFAULT_H2_DATASET_DIR);
        let manifest_path = root.join(DEFAULT_H2_MANIFEST_PATH);
        let dev_tasks = build_h2b_dev_coding_curriculum();
        assert_eq!(dev_tasks.len(), 16);

        let h1b = build_h1b_tasks();
        let h1c = build_h1c_tasks();
        let h1a = if dataset_dir.join("humaneval_plus_hard48.jsonl").exists() {
            load_h1a_tasks(&dataset_dir, &manifest_path, false)
                .expect("load hard48")
                .2
        } else {
            Vec::new()
        };
        let hygiene = verify_h2b_dev_disjoint_from_h1(&dev_tasks, &h1a, &h1b, &h1c)
            .expect("zero overlap");
        assert_eq!(hygiene["overlap_count"], 0);
        assert_eq!(hygiene["zero_overlap_verified"], true);

        let (py_ok, rs_ok) = verify_h2b_dev_reference_solutions(
            &dev_tasks,
            DEFAULT_H2_PYTHON_BIN,
            DEFAULT_H2_RUSTC_BIN,
            Duration::from_secs(DEFAULT_H2_RUSTC_COMPILE_TIMEOUT_SECS),
            Duration::from_secs(DEFAULT_H2_SUBPROCESS_TIMEOUT_SECS),
            256,
        )
        .expect("dev refs pass");
        assert_eq!(py_ok, 8);
        assert_eq!(rs_ok, 8);
    }

    #[test]
    fn h2_mcnemar_and_parallel_inkling_runner_work() {
        let mc = paired_mcnemar_report(
            ARM_H2_LIVE_CROSS_MODEL_DIFF_REPAIR,
            &[true, true, true, true, true, true, false],
            ARM_H2_INKLING_2_MINI,
            &[false, false, false, false, false, false, false],
        )
        .expect("mcnemar");
        assert_eq!(mc["net_delta"], 6);
        assert!(mc["exact_mcnemar_one_sided_p"].as_f64().unwrap() < 0.02);
        assert!(mc["exact_mcnemar_two_sided_p"].as_f64().unwrap() < 0.04);

        struct MockInk;
        impl H1TextCompleter for MockInk {
            fn complete_one(&self, prompt: &str, _max: usize, _stops: &[&str]) -> Result<LlmSolveOutput> {
                Ok(LlmSolveOutput {
                    parsed_answer: None,
                    raw_completion: format!("rep:{prompt}"),
                    prompt_tokens: 2,
                    generated_tokens: 3,
                    wall_ms: 0.5,
                })
            }
            fn telemetry(&self) -> ModelTelemetry {
                ModelTelemetry::default()
            }
        }
        let outs = run_inkling_jobs_parallel(&MockInk, &["p1".into(), "p2".into()], 32, &[], 2)
            .expect("parallel ink");
        assert_eq!(outs.len(), 2);
        assert_eq!(outs[0].raw_completion, "rep:p1");
        assert_eq!(outs[1].raw_completion, "rep:p2");

        assert!(format_qwen3_code_chat_prompt("hi").contains("<|im_start|>"));
        assert!(format_rwkv7_code_chat_prompt("hi").contains("Assistant:"));

        // Verify Arm 3 compile-priority ensemble strictly prefers Inkling when valid,
        // and rescues with Qwen3 when Inkling fails public/compile gate.
        let h1c = build_h1c_tasks();
        let h1c_one = vec![h1c[0].clone()];
        let h1a_dummy: Vec<HumanEvalPlusTask> = Vec::new();
        let (ens_a, ens_b, ens_c, diag) = build_compile_priority_ensemble(
            &h1a_dummy,
            &h1c_one,
            &[],
            &[],
            &[],
            &["ink_ok".into(), "ink_bad".into()],
            &["qwen_ok".into(), "qwen_rescue".into()],
            &[
                H2BProbeRun {
                    compiled: true,
                    outputs: Some(vec![1]),
                    error_diag: None,
                },
                H2BProbeRun {
                    compiled: false,
                    outputs: None,
                    error_diag: Some("err".into()),
                },
            ],
            &[
                H2BProbeRun {
                    compiled: true,
                    outputs: Some(vec![2]),
                    error_diag: None,
                },
                H2BProbeRun {
                    compiled: true,
                    outputs: Some(vec![3]),
                    error_diag: None,
                },
            ],
            &["ink_c_bad".into()],
            &["qwen_c_ok".into()],
            &[H2CCompileCheck {
                compiled_lib: false,
                compiled_test: false,
                preserves_public_api: true,
                changed_from_buggy: true,
                error_diag: Some("err".into()),
            }],
            &[H2CCompileCheck {
                compiled_lib: true,
                compiled_test: true,
                preserves_public_api: true,
                changed_from_buggy: true,
                error_diag: None,
            }],
        );
        assert!(ens_a.is_empty());
        assert_eq!(ens_b, vec!["ink_ok".to_string(), "qwen_rescue".to_string()]);
        assert_eq!(ens_c, vec!["qwen_c_ok".to_string()]);
        assert_eq!(diag["h1_b_rescued_by_qwen3"], 1);
        assert_eq!(diag["h1_c_rescued_by_qwen3"], 1);
    }
}
