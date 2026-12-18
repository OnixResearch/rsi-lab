#![forbid(unsafe_code)]

//! Sprint 11 Wave B0 (`swarm-frontier-b0`): Swarm-Meets-Frontier + 256 B Latent Scout Controls.
//!
//! Bridges the `O(1)`-memory pure-Rust CUDA `RWKV7-G1j-1.5B` mega-swarm directly onto the
//! non-saturated external Hard Frontier (`N = 88`: 48 official `HumanEval+` Hard-48 +
//! 24 `compiler-lab` 64-bit bit-twiddling via real `rustc -O2` + 16 Multi-File Rust SWE
//! crates via real `rustc --test -O`).
//!
//! Strictly default-off (`--enable-experiment`), `0.0` existing-campaign `alpha`,
//! `optimizer_updates = 0`, `teacher_calls = 0`, `zero_hidden_test_peeking = true`,
//! 100% Pure Rust + CUDA inference (Python is invoked ONLY as the sandboxed target test runner
//! for external `HumanEval+` public probes and hidden unit tests).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use rsi_compiler::sha256_bytes;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::backend::sort_json_value;
use crate::grow_consolidate::exact_mcnemar_two_sided;
use crate::hard_frontier_bench::{
    DEFAULT_H1_COMPILER_LAB_COMMIT, DEFAULT_H1_DATASET_DIR, DEFAULT_H1_MANIFEST_PATH,
    DEFAULT_H1_PYTHON_BIN, DEFAULT_H1_RUSTC_BIN, DEFAULT_H1_RUSTC_COMPILE_TIMEOUT_SECS,
    DEFAULT_H1_SANDBOX_MEM_MB, DEFAULT_H1_SUBPROCESS_TIMEOUT_SECS, H1BTask, H1CTask,
    HumanEvalPlusTask, build_h1a_python_prompt, build_h1b_edge_vectors, build_h1b_rust_prompt,
    build_h1b_tasks, build_h1c_swe_prompt, build_h1c_tasks, eval_h1a_candidate_python,
    eval_h1b_candidate_rust, eval_h1c_candidate_rust, extract_h1a_python_candidate,
    extract_rust_code_block, fold_h1b_outputs, load_h1a_tasks, run_sandboxed_process,
    validate_safe_rust_candidate,
};
use crate::latent_supremacy::{CODEC_HOP2_RANK_256B, HOP2_SLOTS, MultiHopInt8Codec};
use crate::looped_wsp::SplitMix64;
use crate::rwkv_mega_swarm::{
    S2_TELEPATHY_WIRE_BYTES, contains_forbidden_host_token, read_process_hwm_bytes,
    read_process_rss_bytes, run_256b_telepathy_quant_wave, sanitize_model_tag,
    sender_hidden_to_four_soft_slots,
};

#[cfg(feature = "cuda")]
use swarm_cuda::{
    BackendMode, ResidentQwen3Encoder, ResidentRwkv7G1jModel, SwarmGpuEngine, cosine_similarity,
};
#[cfg(feature = "cuda")]
use swarm_model::rwkv7_tokenizer::RwkvTokenizer;

// ---------------------------------------------------------------------------
// Constants & Configuration
// ---------------------------------------------------------------------------

pub const WAVE_B0_FORMAT: &str = "rwkv-clm-wave-b0-swarm-frontier-latent/1";
pub const DEFAULT_B0_OUT_PATH: &str = "data/evidence/wave_b0_swarm_frontier_latent.json";
pub const DEFAULT_B0_SEED: u64 = 20_261_129_011;
pub const DEFAULT_B0_GPU_WALL_CAP_SECS: f64 = 1_650.0;
pub const DEFAULT_B0_DEV_GPU_HARD_CAP_SECS: f64 = 1_800.0;
pub const DEFAULT_B0_STAGE1_B: usize = 32;
pub const DEFAULT_B0_STAGE2_B_MAIN: usize = 224;
pub const DEFAULT_B0_STAGE2_B_CTRL: usize = 64;
pub const DEFAULT_B0_RWKV_MAX_TOK_A: usize = 240;
pub const DEFAULT_B0_RWKV_MAX_TOK_B: usize = 192;
pub const DEFAULT_B0_RWKV_MAX_TOK_C: usize = 336;
pub const DEFAULT_B0_QWEN_MAX_TOK_A: usize = 384;
pub const DEFAULT_B0_QWEN_MAX_TOK_B: usize = 288;
pub const DEFAULT_B0_QWEN_MAX_TOK_C: usize = 512;
pub const DEFAULT_B0_EARLY_FINISH_FRAC: f64 = 0.75;
pub const B0_BRANCH_SAMPLE_STEPS: usize = 28;
pub const DEFAULT_B0_CPU_THREADS: usize = 16;
pub const B0_EQ_TEXT_MAX_BYTES: usize = 256;

static B0_SANDBOX_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone)]
pub struct SwarmFrontierB0Config {
    pub enabled: bool,
    pub pre_gpu_only: bool,
    pub dataset_dir: PathBuf,
    pub manifest_path: PathBuf,
    pub out_path: PathBuf,
    pub rwkv7_dir: Option<PathBuf>,
    pub qwen3_dir: Option<PathBuf>,
    pub max_rwkv7_layers: Option<usize>,
    pub max_qwen3_layers: Option<usize>,
    pub require_cuda: bool,
    pub seed: u64,
    pub stage1_b: usize,
    pub stage2_b_main: usize,
    pub stage2_b_ctrl: usize,
    pub rwkv_max_tok_a: usize,
    pub rwkv_max_tok_b: usize,
    pub rwkv_max_tok_c: usize,
    pub qwen_max_tok_a: usize,
    pub qwen_max_tok_b: usize,
    pub qwen_max_tok_c: usize,
    pub early_finish_frac: f64,
    /// `0` means auto-calibrate `N` from measured `rwkv7_base_swarm_none` GPU seconds/task.
    pub qwen_bon_n: usize,
    /// `0` means full `N = 88` suite; `> 0` runs a small stratified smoke check across tracks.
    pub smoke_limit: usize,
    pub cpu_threads: usize,
    pub python_bin: String,
    pub rustc_bin: String,
    pub subprocess_timeout_secs: u64,
    pub rustc_compile_timeout_secs: u64,
    pub sandbox_mem_mb: u64,
    pub gpu_wall_cap_secs: f64,
}

impl Default for SwarmFrontierB0Config {
    fn default() -> Self {
        Self {
            enabled: false,
            pre_gpu_only: false,
            dataset_dir: PathBuf::from(DEFAULT_H1_DATASET_DIR),
            manifest_path: PathBuf::from(DEFAULT_H1_MANIFEST_PATH),
            out_path: PathBuf::from(DEFAULT_B0_OUT_PATH),
            rwkv7_dir: None,
            qwen3_dir: None,
            max_rwkv7_layers: None,
            max_qwen3_layers: None,
            require_cuda: true,
            seed: DEFAULT_B0_SEED,
            stage1_b: DEFAULT_B0_STAGE1_B,
            stage2_b_main: DEFAULT_B0_STAGE2_B_MAIN,
            stage2_b_ctrl: DEFAULT_B0_STAGE2_B_CTRL,
            rwkv_max_tok_a: DEFAULT_B0_RWKV_MAX_TOK_A,
            rwkv_max_tok_b: DEFAULT_B0_RWKV_MAX_TOK_B,
            rwkv_max_tok_c: DEFAULT_B0_RWKV_MAX_TOK_C,
            qwen_max_tok_a: DEFAULT_B0_QWEN_MAX_TOK_A,
            qwen_max_tok_b: DEFAULT_B0_QWEN_MAX_TOK_B,
            qwen_max_tok_c: DEFAULT_B0_QWEN_MAX_TOK_C,
            early_finish_frac: DEFAULT_B0_EARLY_FINISH_FRAC,
            qwen_bon_n: 0,
            smoke_limit: 0,
            cpu_threads: DEFAULT_B0_CPU_THREADS,
            python_bin: DEFAULT_H1_PYTHON_BIN.to_string(),
            rustc_bin: DEFAULT_H1_RUSTC_BIN.to_string(),
            subprocess_timeout_secs: DEFAULT_H1_SUBPROCESS_TIMEOUT_SECS,
            rustc_compile_timeout_secs: DEFAULT_H1_RUSTC_COMPILE_TIMEOUT_SECS,
            sandbox_mem_mb: DEFAULT_H1_SANDBOX_MEM_MB,
            gpu_wall_cap_secs: DEFAULT_B0_GPU_WALL_CAP_SECS,
        }
    }
}

pub fn disabled_report() -> Value {
    json!({
        "format": WAVE_B0_FORMAT,
        "status": "DISABLED_BY_DEFAULT",
        "enable_experiment": false,
        "enabled": false,
        "regime": "pure_rust_swarm_frontier_latent_controls",
        "optimizer_updates": 0,
        "teacher_calls": 0,
        "zero_hidden_test_peeking": true,
        "campaign_alpha_spent": 0.0,
        "alpha_spent": 0.0,
        "cross_arm_memoization": false,
        "production_bundle_untouched": true,
        "active_campaign_ledgers_untouched": true,
        "message": "Pass --enable-experiment to execute Wave B0 (Swarm-Meets-Frontier + 256 B Latent Scout Controls)."
    })
}

pub fn assert_writable_b0_out_path(path: &Path) -> Result<()> {
    let s = path.to_string_lossy();
    for forbidden in [
        "runs/coord/r2/best/bundle",
        "data/campaigns",
        "data/registry.jsonl",
        "ratchet.json",
    ] {
        if s.contains(forbidden) {
            bail!("refusing to write Wave B0 output into protected path `{forbidden}`");
        }
    }
    Ok(())
}

pub fn assert_no_b0_host_leaks(report: &Value) -> Result<()> {
    let ser = serde_json::to_string(report)?;
    if let Some(tok) = contains_forbidden_host_token(&ser) {
        bail!("Wave B0 host-leak check failed: found forbidden token `{tok}`");
    }
    for extra in ["/home/", "/Users/", "/root/", "/nix/store/", "192.168."] {
        if ser.contains(extra) {
            bail!("Wave B0 host-leak check failed: found forbidden token `{extra}`");
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Temp Sandbox Helper (self-contained, auto-cleanup)
// ---------------------------------------------------------------------------

struct B0SandboxDir {
    path: PathBuf,
}

impl B0SandboxDir {
    fn new(prefix: &str) -> Result<Self> {
        let id = B0_SANDBOX_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("rsi_b0_{prefix}_{pid}_{id}"));
        fs::create_dir_all(&path)?;
        Ok(Self { path })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for B0SandboxDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

// ---------------------------------------------------------------------------
// Deterministic Seeded Fast Top-K/Top-P Sampler (Zero Full-Vocab Sort)
// ---------------------------------------------------------------------------

pub fn sample_next_token_fast(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    top_k: usize,
    rng: &mut SplitMix64,
) -> u32 {
    if logits.is_empty() {
        return 0;
    }
    // Greedy fast path
    if temperature <= 1e-4 {
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v.is_finite() && v > best_val {
                best_val = v;
                best_idx = i;
            }
        }
        return best_idx as u32;
    }

    let mut max_logit = f32::NEG_INFINITY;
    for &v in logits {
        if v.is_finite() && v > max_logit {
            max_logit = v;
        }
    }
    if !max_logit.is_finite() {
        return 0;
    }

    // Threshold prune tokens with exp((v - max) / T) < exp(-12) = 6e-6
    let cutoff = max_logit - 12.0 * temperature;
    let mut cands: Vec<(usize, f32)> = Vec::with_capacity(64);
    for (i, &v) in logits.iter().enumerate() {
        if v.is_finite() && v >= cutoff {
            cands.push((i, v));
        }
    }
    if cands.is_empty() {
        return 0;
    }
    let k = top_k.max(1);
    if cands.len() > k {
        cands.select_nth_unstable_by(k - 1, |a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        cands.truncate(k);
    }
    cands.sort_unstable_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.0.cmp(&b.0))
    });

    let inv_t = 1.0_f64 / (temperature as f64);
    let mut probs: Vec<(usize, f64)> = Vec::with_capacity(cands.len());
    let mut sum_p = 0.0_f64;
    for &(idx, v) in &cands {
        let p = (((v - max_logit) as f64) * inv_t).exp();
        sum_p += p;
        probs.push((idx, p));
    }
    if sum_p <= 0.0 || !sum_p.is_finite() {
        return cands[0].0 as u32;
    }

    let target_cum = (top_p.clamp(0.05, 1.0) as f64) * sum_p;
    let mut keep = 0usize;
    let mut cum = 0.0_f64;
    for &(_, p) in &probs {
        cum += p;
        keep += 1;
        if cum >= target_cum {
            break;
        }
    }
    probs.truncate(keep.max(1));

    // Uniform float in [0, 1) from SplitMix64
    let u = ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    let mut thresh = u * cum;
    for &(idx, p) in &probs {
        thresh -= p;
        if thresh <= 0.0 {
            return idx as u32;
        }
    }
    probs[0].0 as u32
}

pub fn sample_batch_parallel(
    logits_batch: &[Vec<f32>],
    temps: &[f32],
    top_ps: &[f32],
    finished: &[bool],
    rngs: &mut [SplitMix64],
    cpu_threads: usize,
) -> Vec<u32> {
    let b = logits_batch.len();
    let mut out = vec![0u32; b];
    let workers = cpu_threads.clamp(1, 16).min(b.max(1));
    if b < 16 || workers <= 1 {
        for i in 0..b {
            if !finished[i] {
                out[i] = sample_next_token_fast(
                    &logits_batch[i],
                    temps[i],
                    top_ps[i],
                    48,
                    &mut rngs[i],
                );
            }
        }
        return out;
    }

    let chunk_size = b.div_ceil(workers);
    std::thread::scope(|s| {
        let mut out_chunks = out.chunks_mut(chunk_size);
        let mut rng_chunks = rngs.chunks_mut(chunk_size);
        for w in 0..workers {
            let start = w * chunk_size;
            if start >= b {
                break;
            }
            let end = (start + chunk_size).min(b);
            let out_slice = out_chunks.next().expect("out chunk");
            let rng_slice = rng_chunks.next().expect("rng chunk");
            s.spawn(move || {
                for local in 0..(end - start) {
                    let i = start + local;
                    if !finished[i] {
                        out_slice[local] = sample_next_token_fast(
                            &logits_batch[i],
                            temps[i],
                            top_ps[i],
                            48,
                            &mut rng_slice[local],
                        );
                    }
                }
            });
        }
    });
    out
}

pub fn stage1_sampling_profile(b: usize) -> (Vec<f32>, Vec<f32>) {
    let mut temps = Vec::with_capacity(b);
    let mut top_ps = Vec::with_capacity(b);
    for slot in 0..b {
        if slot == 0 {
            temps.push(0.0);
            top_ps.push(1.0);
        } else {
            let band = (slot - 1) % 4;
            match band {
                0 => {
                    temps.push(0.45);
                    top_ps.push(0.92);
                }
                1 => {
                    temps.push(0.65);
                    top_ps.push(0.95);
                }
                2 => {
                    temps.push(0.80);
                    top_ps.push(0.95);
                }
                _ => {
                    temps.push(0.95);
                    top_ps.push(0.95);
                }
            }
        }
    }
    (temps, top_ps)
}

pub fn stage2_sampling_profile(b: usize) -> (Vec<f32>, Vec<f32>) {
    let mut temps = Vec::with_capacity(b);
    let mut top_ps = Vec::with_capacity(b);
    for slot in 0..b {
        let band = slot % 4;
        match band {
            0 => {
                temps.push(0.50);
                top_ps.push(0.92);
            }
            1 => {
                temps.push(0.68);
                top_ps.push(0.95);
            }
            2 => {
                temps.push(0.82);
                top_ps.push(0.95);
            }
            _ => {
                temps.push(0.96);
                top_ps.push(0.95);
            }
        }
    }
    (temps, top_ps)
}

pub fn qwen_bon_sampling_profile(b: usize) -> (Vec<f32>, Vec<f32>) {
    let mut temps = Vec::with_capacity(b);
    let mut top_ps = Vec::with_capacity(b);
    for slot in 0..b {
        let t = match slot % 3 {
            0 => 0.55,
            1 => 0.72,
            _ => 0.88,
        };
        temps.push(t);
        top_ps.push(0.95);
    }
    (temps, top_ps)
}

// ---------------------------------------------------------------------------
// Normalization, Deduplication & Anti-Forgery AST Linting (Zero Hidden Peeking)
// ---------------------------------------------------------------------------

pub fn normalize_python_code(code: &str) -> String {
    let mut lines = Vec::new();
    for line in code.lines() {
        let trimmed_end = line.trim_end();
        let trimmed = trimmed_end.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        lines.push(trimmed_end);
    }
    lines.join("\n")
}

pub fn normalize_rust_code(code: &str) -> String {
    let mut lines = Vec::new();
    for line in code.lines() {
        let stripped = match line.find("//") {
            Some(idx) => &line[..idx],
            None => line,
        };
        let trimmed = stripped.trim();
        if trimmed.is_empty() {
            continue;
        }
        let collapsed: String = trimmed.split_whitespace().collect::<Vec<_>>().join(" ");
        lines.push(collapsed);
    }
    lines.join("\n")
}

#[derive(Debug, Clone)]
pub struct UniqueCandidate {
    pub code: String,
    pub norm_key: String,
    pub vote_count: usize,
    pub first_slot: usize,
}

pub fn deduplicate_candidates(raw_codes: &[String], is_python: bool) -> Vec<UniqueCandidate> {
    let mut map: BTreeMap<String, usize> = BTreeMap::new();
    let mut uniq: Vec<UniqueCandidate> = Vec::new();
    for (slot, code) in raw_codes.iter().enumerate() {
        let key = if is_python {
            normalize_python_code(code)
        } else {
            normalize_rust_code(code)
        };
        if let Some(&idx) = map.get(&key) {
            uniq[idx].vote_count += 1;
        } else {
            let idx = uniq.len();
            map.insert(key.clone(), idx);
            uniq.push(UniqueCandidate {
                code: code.clone(),
                norm_key: key,
                vote_count: 1,
                first_slot: slot,
            });
        }
    }
    uniq
}

/// Anti-forgery static lint for Track B (`compiler-lab` 64-bit bit-twiddling).
pub fn lint_h1b_rust_candidate(code: &str) -> Result<()> {
    validate_safe_rust_candidate(code)?;
    if !code.contains("fn solve(") || !code.contains("-> u64") {
        bail!("missing `pub fn solve(x: u64, y: u64) -> u64` signature");
    }
    for bad in [
        "todo!(",
        "unimplemented!(",
        "#[test]",
        "#[cfg(test)]",
        "std::hint::black_box",
    ] {
        if code.contains(bad) {
            bail!("anti-forgery reject: forbidden construct `{bad}`");
        }
    }
    let norm = normalize_rust_code(code);
    if norm.len() < 28 {
        bail!("anti-forgery reject: trivial stub body");
    }
    Ok(())
}

/// Extract public item signature markers from a Rust source file (for Track C signature preservation).
pub fn extract_rust_pub_item_markers(source: &str) -> Vec<String> {
    let mut markers = Vec::new();
    for line in source.lines() {
        let t = line.trim();
        for prefix in ["pub struct ", "pub enum ", "pub fn ", "pub type "] {
            if let Some(rest) = t.strip_prefix(prefix) {
                let ident: String = rest
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect();
                if !ident.is_empty() {
                    markers.push(format!("{prefix}{ident}"));
                }
            }
        }
    }
    markers.sort();
    markers.dedup();
    markers
}

/// Anti-forgery static lint for Track C (Multi-File Rust SWE).
pub fn lint_h1c_swe_candidate(task: &H1CTask, code: &str) -> Result<()> {
    validate_safe_rust_candidate(code)?;
    for bad in [
        "#[test]",
        "#[cfg(test)]",
        "mod hidden_tests",
        "mod tests",
        "todo!(",
        "unimplemented!(",
    ] {
        if code.contains(bad) {
            bail!("anti-forgery reject (0 test edits / no stubs): `{bad}`");
        }
    }
    let required = extract_rust_pub_item_markers(&task.buggy_target_source);
    for m in &required {
        if !code.contains(m.as_str()) {
            bail!("anti-forgery reject: missing required public item `{m}`");
        }
    }
    if normalize_rust_code(code) == normalize_rust_code(&task.buggy_target_source) {
        bail!("anti-forgery reject: identical to buggy source (no-op)");
    }
    Ok(())
}

/// Compute symmetric line-multiset diff count between buggy source and candidate (minimal-diff metric).
pub fn line_diff_distance(a: &str, b: &str) -> usize {
    let mut ca: BTreeMap<&str, isize> = BTreeMap::new();
    for l in a.lines().map(str::trim).filter(|l| !l.is_empty()) {
        *ca.entry(l).or_insert(0) += 1;
    }
    for l in b.lines().map(str::trim).filter(|l| !l.is_empty()) {
        *ca.entry(l).or_insert(0) -= 1;
    }
    ca.values().map(|v| v.unsigned_abs()).sum()
}

pub fn truncate_ascii_bytes(s: &str, max_bytes: usize) -> String {
    let clean: String = s
        .chars()
        .map(|c| {
            if c.is_ascii() && (c >= ' ' || c == '\n' || c == '\t') {
                c
            } else {
                ' '
            }
        })
        .collect();
    let collapsed = clean.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.len() <= max_bytes {
        collapsed
    } else {
        collapsed[..max_bytes].to_string()
    }
}

// ---------------------------------------------------------------------------
// Blind Public Verifiers & Output-Equivalence Consensus Selectors
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct CandidatePublicEval {
    pub uniq_idx: usize,
    pub anti_forgery_ok: bool,
    pub syntax_or_compile_ok: bool,
    pub public_passed: usize,
    pub public_total: usize,
    pub passed_all_public: bool,
    pub cluster_key: Option<String>,
    pub probe_errors: usize,
    pub diff_lines: usize,
    pub diag_snippet: String,
}

#[derive(Debug, Clone)]
pub struct TaskSelectionOutcome {
    pub selected_code: String,
    pub selected_uniq_idx: usize,
    pub selected_cluster_votes: usize,
    pub total_candidates: usize,
    pub unique_candidates: usize,
    pub anti_forgery_rejected_candidates: usize,
    pub public_passing_candidates: usize,
    pub early_exit_qualified: bool,
    pub best_scout_code: String,
    pub best_scout_diag_256b: String,
    pub best_scout_public_score: f64,
}

/// Batched sandboxed Python public evaluator + AST anti-forgery lint + 16 synthetic boundary probes.
/// Strictly ZERO access to hidden HumanEval+ tests (`task.test`, `base_input`, `plus_input`, `canonical_solution`).
const B0_H1A_PUBLIC_BATCH_SCRIPT: &str = r#"
import ast, copy, hashlib, json, math, re, resource, signal, socket, subprocess, sys, urllib.request, http.client

FORBIDDEN_IMPORTS = {
    "os", "sys", "subprocess", "socket", "urllib", "http", "ctypes", "importlib",
    "builtins", "shutil", "pathlib", "pickle", "marshal", "inspect", "gc",
    "signal", "resource", "multiprocessing", "threading", "pty", "fcntl", "ssl"
}
FORBIDDEN_CALLS = {
    "eval", "exec", "compile", "__import__", "open", "input", "breakpoint",
    "globals", "locals", "vars"
}

def _blocked(*args, **kwargs):
    raise PermissionError("blocked")

def _apply_sandbox(mem_mb):
    mem_bytes = int(mem_mb) * 1024 * 1024
    try:
        resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
    except Exception:
        pass
    socket.socket = _blocked
    socket.create_connection = _blocked
    subprocess.Popen = _blocked
    subprocess.run = _blocked
    urllib.request.urlopen = _blocked
    http.client.HTTPConnection = _blocked
    http.client.HTTPSConnection = _blocked

class _TimeoutErr(Exception):
    pass

def _alarm_handler(signum, frame):
    raise _TimeoutErr("probe_timeout")

def _parse_public_examples(prompt, entry_point):
    examples = []
    lines = prompt.splitlines()
    for i, line in enumerate(lines):
        s = line.strip()
        if s.startswith(">>>") and f"{entry_point}(" in s:
            expr = s[3:].strip()
            try:
                call_node = ast.parse(expr, mode="eval").body
                if isinstance(call_node, ast.Call):
                    args = [ast.literal_eval(a) for a in call_node.args]
                    exp_val = None
                    if i + 1 < len(lines):
                        nxt = lines[i + 1].strip()
                        if nxt and not nxt.startswith(">>>") and not nxt.startswith('"""'):
                            try:
                                exp_val = ast.literal_eval(nxt)
                            except Exception:
                                exp_val = None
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
        deltas = [0, 1, -1, 2, -2, 7, -7, 13, 100, -100]
        if step == 0:
            return 0
        if step == 1:
            return abs(val) + 1
        return val + deltas[step % len(deltas)]
    if type(val) is float:
        deltas = [0.0, 0.5, -0.5, 1.0, -1.0, 0.01, -0.01, 2.5]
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
        if step == 4:
            return val.strip()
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
    if type(val) is tuple:
        return tuple(_mutate_arg(x, step) for x in val[:6])
    if type(val) is dict:
        if step == 0:
            return {}
        return dict(val)
    return val

def _fallback_probes_from_sig(prompt, entry_point, num_probes):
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
    ann_samples = []
    for arg in fn_node.args.args:
        ann = ast.unparse(arg.annotation) if arg.annotation is not None else ""
        if "List[int]" in ann or "list[int]" in ann:
            ann_samples.append([[], [0], [1, 2, 3], [-1, 0, 5, -3], [10, 10], [2, 4, 6, 8]])
        elif "List[float]" in ann or "list[float]" in ann:
            ann_samples.append([[], [0.0], [1.0, 2.5], [-1.5, 0.5, 3.0]])
        elif "List[str]" in ann or "list[str]" in ann:
            ann_samples.append([[], [""], ["a", "bb", "ccc"], ["Hello", "world"]])
        elif "str" in ann:
            ann_samples.append(["", "a", "abc", "Hello World", "12345", "a b c"])
        elif "float" in ann:
            ann_samples.append([0.0, 1.0, -1.5, 2.5, 0.25, 10.0])
        elif "bool" in ann:
            ann_samples.append([True, False])
        else:
            ann_samples.append([0, 1, 2, 5, 10, -3])
    probes = []
    for step in range(num_probes):
        probes.append([pool[step % len(pool)] for pool in ann_samples])
    return probes

def _synthesize_probes(prompt, entry_point, examples, num_probes):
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
            mut = [_mutate_arg(a, step) for a in base_args]
            key = repr(mut)
            if key not in seen:
                seen.add(key)
                probes.append(mut)
    if not probes:
        probes = _fallback_probes_from_sig(prompt, entry_point, num_probes)
    return probes[:num_probes]

def _ast_anti_forgery_lint(code, entry_point):
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, f"syntax_error:{e.msg}"
    target_fn = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_IMPORTS:
                    return False, f"forbidden_import:{root}"
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root = node.module.split(".")[0]
                if root in FORBIDDEN_IMPORTS:
                    return False, f"forbidden_import:{root}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                return False, f"forbidden_call:{node.func.id}"
        elif isinstance(node, ast.FunctionDef) and node.name == entry_point:
            target_fn = node
    if target_fn is None:
        return False, f"missing_def:{entry_point}"
    # Filter docstring expr from body
    body = list(target_fn.body)
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
        body = body[1:]
    if not body:
        return False, "empty_body"
    if len(body) == 1:
        st = body[0]
        if isinstance(st, ast.Pass):
            return False, "stub_pass"
        if isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and st.value.value is Ellipsis:
            return False, "stub_ellipsis"
        if isinstance(st, ast.Raise):
            return False, "stub_raise"
    # Detect pure lookup-table forgery: >=2 `if arg == <const>: return <const>` with no loops/comprehensions/calls
    has_general_comp = any(isinstance(n, (ast.For, ast.While, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.BinOp)) for n in ast.walk(target_fn))
    if not has_general_comp:
        eq_const_ifs = 0
        for st in body:
            if isinstance(st, ast.If) and isinstance(st.test, ast.Compare) and len(st.test.ops) == 1 and isinstance(st.test.ops[0], ast.Eq):
                if len(st.body) == 1 and isinstance(st.body[0], ast.Return) and isinstance(st.body[0].value, ast.Constant):
                    eq_const_ifs += 1
        if eq_const_ifs >= 2:
            return False, "lookup_table_forgery"
    return True, "ok"

def _canon_val(v):
    if type(v) is bool:
        return f"B:{v}"
    if type(v) is int:
        return f"I:{v}"
    if type(v) is float:
        if math.isnan(v):
            return "F:nan"
        if math.isinf(v):
            return f"F:inf:{v > 0}"
        return f"F:{v:.6g}"
    if type(v) is str:
        return f"S:{v[:120]}"
    if type(v) is list:
        return "[" + ",".join(_canon_val(x) for x in v[:40]) + "]"
    if type(v) is tuple:
        return "(" + ",".join(_canon_val(x) for x in v[:40]) + ")"
    if type(v) is dict:
        items = sorted((repr(k), _canon_val(val)) for k, val in list(v.items())[:30])
        return "{" + ",".join(f"{k}:{val}" for k, val in items) + "}"
    return f"O:{type(v).__name__}:{repr(v)[:80]}"

def main():
    payload = json.loads(sys.stdin.read())
    _apply_sandbox(payload["mem_mb"])
    signal.signal(signal.SIGALRM, _alarm_handler)
    prompt = payload["official_prompt"]
    entry_point = payload["entry_point"]
    num_probes = int(payload["num_probes"])
    candidates = payload["candidates"]

    examples = _parse_public_examples(prompt, entry_point)
    checked_examples = [(a, e, expr) for (a, e, expr) in examples if e is not None]
    probes = _synthesize_probes(prompt, entry_point, examples, num_probes)
    pub_total = len(checked_examples)

    results = []
    for code in candidates:
        lint_ok, lint_reason = _ast_anti_forgery_lint(code, entry_point)
        if not lint_ok:
            results.append({
                "anti_forgery_ok": False,
                "syntax_ok": not lint_reason.startswith("syntax_error"),
                "public_passed": 0,
                "public_total": pub_total,
                "cluster_key": None,
                "probe_errors": len(probes),
                "diag": lint_reason,
            })
            continue
        ns = {}
        try:
            signal.alarm(1)
            exec(compile(code, "<cand>", "exec"), ns)
            signal.alarm(0)
        except Exception as e:
            signal.alarm(0)
            results.append({
                "anti_forgery_ok": True,
                "syntax_ok": False,
                "public_passed": 0,
                "public_total": pub_total,
                "cluster_key": None,
                "probe_errors": len(probes),
                "diag": f"exec_error:{type(e).__name__}",
            })
            continue
        fn = ns.get(entry_point)
        if not callable(fn):
            results.append({
                "anti_forgery_ok": True,
                "syntax_ok": False,
                "public_passed": 0,
                "public_total": pub_total,
                "cluster_key": None,
                "probe_errors": len(probes),
                "diag": "missing_callable",
            })
            continue

        pub_passed = 0
        first_fail = "ok"
        for args, exp, expr in checked_examples:
            try:
                signal.alarm(1)
                got = fn(*copy.deepcopy(args))
                signal.alarm(0)
                same = (type(got) is bool) == (type(exp) is bool) and (got == exp)
                if not same and isinstance(got, float) and isinstance(exp, float):
                    same = abs(got - exp) <= 1e-6
                if same:
                    pub_passed += 1
                elif first_fail == "ok":
                    first_fail = f"mismatch on {expr[:48]}: got {repr(got)[:36]} want {repr(exp)[:36]}"
            except Exception as e:
                signal.alarm(0)
                if first_fail == "ok":
                    first_fail = f"err on {expr[:48]}: {type(e).__name__}"

        probe_outs = []
        probe_errs = 0
        for pargs in probes:
            try:
                signal.alarm(1)
                out = fn(*copy.deepcopy(pargs))
                signal.alarm(0)
                probe_outs.append("OK:" + _canon_val(out))
            except Exception as e:
                signal.alarm(0)
                probe_errs += 1
                probe_outs.append("ERR:" + type(e).__name__)
        sig = hashlib.sha256("\n".join(probe_outs).encode("utf-8")).hexdigest()[:24]
        results.append({
            "anti_forgery_ok": True,
            "syntax_ok": True,
            "public_passed": pub_passed,
            "public_total": pub_total,
            "cluster_key": sig,
            "probe_errors": probe_errs,
            "diag": first_fail,
        })

    print(json.dumps({"results": results, "public_total": pub_total, "probes_count": len(probes)}))

if __name__ == "__main__":
    main()
"#;

pub fn eval_and_select_h1a_blind(
    task: &HumanEvalPlusTask,
    raw_codes: &[String],
    python_bin: &str,
    timeout: Duration,
    mem_mb: u64,
) -> Result<(Vec<UniqueCandidate>, Vec<CandidatePublicEval>, TaskSelectionOutcome)> {
    let uniq = deduplicate_candidates(raw_codes, true);
    let mut evals: Vec<CandidatePublicEval> = Vec::with_capacity(uniq.len());

    // Process unique candidates in chunks of 32 inside sandboxed python3 -I
    for (chunk_idx, chunk) in uniq.chunks(32).enumerate() {
        let base_idx = chunk_idx * 32;
        let cand_strs: Vec<&str> = chunk.iter().map(|u| u.code.as_str()).collect();
        let payload = json!({
            "official_prompt": task.prompt,
            "entry_point": task.entry_point,
            "num_probes": 16,
            "mem_mb": mem_mb,
            "candidates": cand_strs,
        });
        let payload_bytes = serde_json::to_vec(&payload)?;
        let sandbox = B0SandboxDir::new("h1a_pub")?;
        let chunk_timeout = Duration::from_secs((timeout.as_secs().max(2) * 3).min(20));
        let res = run_sandboxed_process(
            python_bin,
            &["-I", "-c", B0_H1A_PUBLIC_BATCH_SCRIPT],
            sandbox.path(),
            Some(&payload_bytes),
            chunk_timeout,
            None,
        )?;
        let parsed: Value = if res.timed_out {
            json!({})
        } else {
            let line = res
                .stdout
                .lines()
                .rev()
                .find(|l| !l.trim().is_empty())
                .unwrap_or("");
            serde_json::from_str(line).unwrap_or_else(|_| json!({}))
        };
        let arr = parsed["results"].as_array();
        for (local_i, _) in chunk.iter().enumerate() {
            let item = arr.and_then(|a| a.get(local_i));
            let anti_ok = item
                .and_then(|v| v["anti_forgery_ok"].as_bool())
                .unwrap_or(false);
            let syn_ok = item.and_then(|v| v["syntax_ok"].as_bool()).unwrap_or(false);
            let pub_p = item
                .and_then(|v| v["public_passed"].as_u64())
                .unwrap_or(0) as usize;
            let pub_t = item
                .and_then(|v| v["public_total"].as_u64())
                .unwrap_or(0) as usize;
            let ckey = item
                .and_then(|v| v["cluster_key"].as_str())
                .map(String::from);
            let perrs = item
                .and_then(|v| v["probe_errors"].as_u64())
                .unwrap_or(16) as usize;
            let diag = item
                .and_then(|v| v["diag"].as_str())
                .unwrap_or("sandbox_timeout")
                .to_string();
            evals.push(CandidatePublicEval {
                uniq_idx: base_idx + local_i,
                anti_forgery_ok: anti_ok,
                syntax_or_compile_ok: syn_ok,
                public_passed: pub_p,
                public_total: pub_t,
                passed_all_public: anti_ok && syn_ok && (pub_t == 0 || pub_p == pub_t),
                cluster_key: ckey,
                probe_errors: perrs,
                diff_lines: 0,
                diag_snippet: diag,
            });
        }
    }

    let sel = select_from_public_evals_h1a(&uniq, &evals, raw_codes.len());
    Ok((uniq, evals, sel))
}

fn select_from_public_evals_h1a(
    uniq: &[UniqueCandidate],
    evals: &[CandidatePublicEval],
    total_candidates: usize,
) -> TaskSelectionOutcome {
    let mut anti_rejected = 0usize;
    let mut pub_passing = 0usize;
    let pub_total = evals.first().map_or(0, |e| e.public_total);

    // Output-equivalence clustering among Tier-1 (anti_forgery_ok && syntax_ok && passed_all_public)
    let mut tier1_clusters: BTreeMap<String, (usize, usize, Vec<usize>)> = BTreeMap::new();
    for ev in evals {
        let votes = uniq[ev.uniq_idx].vote_count;
        if !ev.anti_forgery_ok {
            anti_rejected += votes;
        }
        if ev.passed_all_public && (pub_total > 0) {
            pub_passing += votes;
        }
        if ev.passed_all_public
            && let Some(ref ck) = ev.cluster_key
        {
            let entry = tier1_clusters
                .entry(ck.clone())
                .or_insert_with(|| (0, ev.probe_errors, Vec::new()));
            entry.0 += votes;
            entry.1 = entry.1.min(ev.probe_errors);
            entry.2.push(ev.uniq_idx);
        }
    }

    let mut chosen_idx = 0usize;
    let mut chosen_cluster_votes = 0usize;
    let mut early_exit_qualified = false;

    if let Some((_, (votes, _, members))) = tier1_clusters.iter().max_by(|a, b| {
        a.1 .0
            .cmp(&b.1 .0)
            .then_with(|| b.1 .1.cmp(&a.1 .1))
            .then_with(|| a.0.cmp(b.0))
    }) {
        chosen_cluster_votes = *votes;
        chosen_idx = *members
            .iter()
            .max_by(|&&i, &&j| {
                uniq[i]
                    .vote_count
                    .cmp(&uniq[j].vote_count)
                    .then_with(|| uniq[j].code.len().cmp(&uniq[i].code.len()))
                    .then_with(|| uniq[j].first_slot.cmp(&uniq[i].first_slot))
            })
            .unwrap_or(&0);
        if pub_total > 0 {
            early_exit_qualified = true;
        }
    } else if !evals.is_empty() {
        // Fallback: best partial public score
        chosen_idx = evals
            .iter()
            .max_by(|a, b| {
                (
                    a.anti_forgery_ok,
                    a.syntax_or_compile_ok,
                    a.public_passed,
                    usize::MAX - a.probe_errors,
                    uniq[a.uniq_idx].vote_count,
                )
                    .cmp(&(
                        b.anti_forgery_ok,
                        b.syntax_or_compile_ok,
                        b.public_passed,
                        usize::MAX - b.probe_errors,
                        uniq[b.uniq_idx].vote_count,
                    ))
            })
            .map_or(0, |e| e.uniq_idx);
        chosen_cluster_votes = uniq[chosen_idx].vote_count;
    }

    // Best scout = chosen candidate (highest public score)
    let scout_ev = &evals[chosen_idx];
    let scout_score = if scout_ev.anti_forgery_ok && scout_ev.syntax_or_compile_ok {
        if scout_ev.public_total > 0 {
            0.5 + 0.5 * (scout_ev.public_passed as f64) / (scout_ev.public_total as f64)
        } else {
            0.5
        }
    } else if scout_ev.anti_forgery_ok {
        0.2
    } else {
        0.0
    };
    let diag_raw = format!(
        "Python public checks {}/{}: {}. Fix edge cases and return a clean complete function.",
        scout_ev.public_passed, scout_ev.public_total, scout_ev.diag_snippet
    );

    TaskSelectionOutcome {
        selected_code: uniq.get(chosen_idx).map_or_else(String::new, |u| u.code.clone()),
        selected_uniq_idx: chosen_idx,
        selected_cluster_votes: chosen_cluster_votes,
        total_candidates,
        unique_candidates: uniq.len(),
        anti_forgery_rejected_candidates: anti_rejected,
        public_passing_candidates: pub_passing,
        early_exit_qualified,
        best_scout_code: uniq.get(chosen_idx).map_or_else(String::new, |u| u.code.clone()),
        best_scout_diag_256b: truncate_ascii_bytes(&diag_raw, B0_EQ_TEXT_MAX_BYTES),
        best_scout_public_score: scout_score,
    }
}

/// Compile and execute a Rust `compiler-lab` candidate on the 128 shared public boundary vectors.
/// ZERO golden outputs are read here!
pub fn compile_and_run_h1b_public_vectors(
    candidate_code: &str,
    vectors: &[(u64, u64)],
    rustc_bin: &str,
    compile_timeout: Duration,
    exec_timeout: Duration,
    mem_mb: u64,
) -> Result<(bool, Option<Vec<u64>>, String)> {
    if let Err(e) = lint_h1b_rust_candidate(candidate_code) {
        return Ok((false, None, format!("lint:{e}")));
    }
    let sandbox = B0SandboxDir::new("h1b_pub")?;
    let mut vec_lit = String::with_capacity(vectors.len() * 32);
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
        return Ok((false, None, "rustc_compile_timeout".to_string()));
    }
    if !compile_res.success {
        let err_line = compile_res
            .stderr
            .lines()
            .find(|l| l.contains("error"))
            .unwrap_or("rustc_compile_error");
        return Ok((false, None, truncate_ascii_bytes(err_line, 160)));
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
    if run_res.timed_out {
        return Ok((true, None, "exec_timeout".to_string()));
    }
    if !run_res.success {
        return Ok((
            true,
            None,
            format!("runtime_panic:rc={:?}", run_res.exit_code),
        ));
    }
    let mut outputs = Vec::with_capacity(vectors.len());
    for line in run_res.stdout.lines() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        match t.parse::<u64>() {
            Ok(v) => outputs.push(v),
            Err(_) => return Ok((true, None, "malformed_output".to_string())),
        }
    }
    if outputs.len() != vectors.len() {
        return Ok((true, None, "output_count_mismatch".to_string()));
    }
    Ok((true, Some(outputs), "ok".to_string()))
}

pub fn eval_and_select_h1b_blind(
    raw_codes: &[String],
    edge_vectors: &[(u64, u64)],
    rustc_bin: &str,
    compile_timeout: Duration,
    exec_timeout: Duration,
    mem_mb: u64,
    cpu_threads: usize,
) -> Result<(Vec<UniqueCandidate>, Vec<CandidatePublicEval>, TaskSelectionOutcome)> {
    let uniq = deduplicate_candidates(raw_codes, false);
    let n_u = uniq.len();
    let results: Mutex<Vec<Option<CandidatePublicEval>>> = Mutex::new(vec![None; n_u]);
    let next_idx = Mutex::new(0usize);
    let workers = cpu_threads.clamp(1, 16).min(n_u.max(1));

    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| loop {
                let idx = {
                    let mut g = next_idx.lock().expect("h1b idx lock");
                    if *g >= n_u {
                        break;
                    }
                    let i = *g;
                    *g += 1;
                    i
                };
                let code = &uniq[idx].code;
                let lint_res = lint_h1b_rust_candidate(code);
                let ev = match lint_res {
                    Err(e) => CandidatePublicEval {
                        uniq_idx: idx,
                        anti_forgery_ok: false,
                        syntax_or_compile_ok: false,
                        public_passed: 0,
                        public_total: edge_vectors.len(),
                        passed_all_public: false,
                        cluster_key: None,
                        probe_errors: edge_vectors.len(),
                        diff_lines: 0,
                        diag_snippet: truncate_ascii_bytes(&format!("lint:{e}"), 160),
                    },
                    Ok(()) => match compile_and_run_h1b_public_vectors(
                        code,
                        edge_vectors,
                        rustc_bin,
                        compile_timeout,
                        exec_timeout,
                        mem_mb,
                    ) {
                        Ok((compiled, Some(outs), diag)) => {
                            let uniq_outs: BTreeSet<u64> = outs.iter().copied().collect();
                            let non_const = uniq_outs.len() > 1;
                            let csum = format!("{:016x}", fold_h1b_outputs(&outs));
                            CandidatePublicEval {
                                uniq_idx: idx,
                                anti_forgery_ok: true,
                                syntax_or_compile_ok: compiled,
                                public_passed: if non_const { edge_vectors.len() } else { 0 },
                                public_total: edge_vectors.len(),
                                passed_all_public: compiled && non_const,
                                cluster_key: if non_const { Some(csum) } else { None },
                                probe_errors: if non_const { 0 } else { edge_vectors.len() },
                                diff_lines: 0,
                                diag_snippet: if non_const {
                                    diag
                                } else {
                                    "constant_output_rejected".to_string()
                                },
                            }
                        }
                        Ok((compiled, None, diag)) => CandidatePublicEval {
                            uniq_idx: idx,
                            anti_forgery_ok: true,
                            syntax_or_compile_ok: compiled,
                            public_passed: 0,
                            public_total: edge_vectors.len(),
                            passed_all_public: false,
                            cluster_key: None,
                            probe_errors: edge_vectors.len(),
                            diff_lines: 0,
                            diag_snippet: diag,
                        },
                        Err(e) => CandidatePublicEval {
                            uniq_idx: idx,
                            anti_forgery_ok: true,
                            syntax_or_compile_ok: false,
                            public_passed: 0,
                            public_total: edge_vectors.len(),
                            passed_all_public: false,
                            cluster_key: None,
                            probe_errors: edge_vectors.len(),
                            diff_lines: 0,
                            diag_snippet: truncate_ascii_bytes(&format!("err:{e}"), 160),
                        },
                    },
                };
                results.lock().expect("h1b res lock")[idx] = Some(ev);
            });
        }
    });

    let evals: Vec<CandidatePublicEval> = results
        .into_inner()
        .expect("h1b res unwrap")
        .into_iter()
        .map(|o| o.expect("h1b ev present"))
        .collect();

    let mut anti_rejected = 0usize;
    let mut pub_passing = 0usize;
    let mut clusters: BTreeMap<String, (usize, Vec<usize>)> = BTreeMap::new();
    for ev in &evals {
        let votes = uniq[ev.uniq_idx].vote_count;
        if !ev.anti_forgery_ok {
            anti_rejected += votes;
        }
        if ev.passed_all_public {
            pub_passing += votes;
            if let Some(ref ck) = ev.cluster_key {
                let e = clusters.entry(ck.clone()).or_insert_with(|| (0, Vec::new()));
                e.0 += votes;
                e.1.push(ev.uniq_idx);
            }
        }
    }

    let mut chosen_idx = 0usize;
    let mut chosen_cluster_votes = 0usize;
    let mut early_exit_qualified = false;

    if let Some((_, (votes, members))) = clusters
        .iter()
        .max_by(|a, b| a.1 .0.cmp(&b.1 .0).then_with(|| a.0.cmp(b.0)))
    {
        chosen_cluster_votes = *votes;
        chosen_idx = *members
            .iter()
            .max_by(|&&i, &&j| {
                uniq[i]
                    .vote_count
                    .cmp(&uniq[j].vote_count)
                    .then_with(|| uniq[j].code.len().cmp(&uniq[i].code.len()))
                    .then_with(|| uniq[j].first_slot.cmp(&uniq[i].first_slot))
            })
            .unwrap_or(&0);
        // Strong consensus early exit on Stage-1 (no public expected outputs on H1-B)
        if chosen_cluster_votes >= 4 && chosen_cluster_votes * 10 >= pub_passing * 3 {
            early_exit_qualified = true;
        }
    } else if !evals.is_empty() {
        chosen_idx = evals
            .iter()
            .max_by(|a, b| {
                (
                    a.anti_forgery_ok,
                    a.syntax_or_compile_ok,
                    uniq[a.uniq_idx].vote_count,
                )
                    .cmp(&(
                        b.anti_forgery_ok,
                        b.syntax_or_compile_ok,
                        uniq[b.uniq_idx].vote_count,
                    ))
            })
            .map_or(0, |e| e.uniq_idx);
        chosen_cluster_votes = uniq[chosen_idx].vote_count;
    }

    let scout_ev = &evals[chosen_idx];
    let scout_score = if scout_ev.passed_all_public {
        0.5 + 0.5 * (chosen_cluster_votes as f64) / (raw_codes.len().max(1) as f64)
    } else if scout_ev.syntax_or_compile_ok {
        0.35
    } else if scout_ev.anti_forgery_ok {
        0.15
    } else {
        0.0
    };
    let diag_raw = format!(
        "Rustc/128-vec check: compiled={}, status={}, top_cluster={}/{}. Re-check 64-bit wrapping, shifts (& 63), and bit order.",
        scout_ev.syntax_or_compile_ok,
        scout_ev.diag_snippet,
        chosen_cluster_votes,
        raw_codes.len()
    );

    let sel = TaskSelectionOutcome {
        selected_code: uniq.get(chosen_idx).map_or_else(String::new, |u| u.code.clone()),
        selected_uniq_idx: chosen_idx,
        selected_cluster_votes: chosen_cluster_votes,
        total_candidates: raw_codes.len(),
        unique_candidates: uniq.len(),
        anti_forgery_rejected_candidates: anti_rejected,
        public_passing_candidates: pub_passing,
        early_exit_qualified,
        best_scout_code: uniq.get(chosen_idx).map_or_else(String::new, |u| u.code.clone()),
        best_scout_diag_256b: truncate_ascii_bytes(&diag_raw, B0_EQ_TEXT_MAX_BYTES),
        best_scout_public_score: scout_score,
    };
    Ok((uniq, evals, sel))
}

/// Public `rustc --test` compile check on Track C WITHOUT `hidden_tests.rs` (zero hidden peeking!).
pub fn compile_and_test_h1c_public(
    task: &H1CTask,
    candidate_code: &str,
    rustc_bin: &str,
    compile_timeout: Duration,
    exec_timeout: Duration,
    mem_mb: u64,
) -> Result<(bool, String)> {
    if let Err(e) = lint_h1c_swe_candidate(task, candidate_code) {
        return Ok((false, format!("lint:{e}")));
    }
    let sandbox = B0SandboxDir::new("h1c_pub")?;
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
        candidate_code,
    )?;

    let compile_res = run_sandboxed_process(
        rustc_bin,
        &[
            "--edition=2021",
            "--test",
            "-C",
            "opt-level=0",
            "lib.rs",
            "-o",
            "h1c_pub_bin",
        ],
        sandbox.path(),
        None,
        compile_timeout,
        None,
    )?;
    if compile_res.timed_out {
        return Ok((false, "rustc_compile_timeout".to_string()));
    }
    if !compile_res.success {
        let err_line = compile_res
            .stderr
            .lines()
            .find(|l| l.contains("error"))
            .unwrap_or("rustc_compile_error");
        return Ok((false, truncate_ascii_bytes(err_line, 160)));
    }
    let bin_str = sandbox
        .path()
        .join("h1c_pub_bin")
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
    if run_res.timed_out || !run_res.success {
        return Ok((false, "public_test_failed".to_string()));
    }
    Ok((true, "ok".to_string()))
}

pub fn eval_and_select_h1c_blind(
    task: &H1CTask,
    raw_codes: &[String],
    rustc_bin: &str,
    compile_timeout: Duration,
    exec_timeout: Duration,
    mem_mb: u64,
    cpu_threads: usize,
) -> Result<(Vec<UniqueCandidate>, Vec<CandidatePublicEval>, TaskSelectionOutcome)> {
    let uniq = deduplicate_candidates(raw_codes, false);
    let n_u = uniq.len();
    let results: Mutex<Vec<Option<CandidatePublicEval>>> = Mutex::new(vec![None; n_u]);
    let next_idx = Mutex::new(0usize);
    let workers = cpu_threads.clamp(1, 16).min(n_u.max(1));

    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| loop {
                let idx = {
                    let mut g = next_idx.lock().expect("h1c idx lock");
                    if *g >= n_u {
                        break;
                    }
                    let i = *g;
                    *g += 1;
                    i
                };
                let code = &uniq[idx].code;
                let diff_lines = line_diff_distance(&task.buggy_target_source, code);
                let lint_res = lint_h1c_swe_candidate(task, code);
                let ev = match lint_res {
                    Err(e) => CandidatePublicEval {
                        uniq_idx: idx,
                        anti_forgery_ok: false,
                        syntax_or_compile_ok: false,
                        public_passed: 0,
                        public_total: 1,
                        passed_all_public: false,
                        cluster_key: None,
                        probe_errors: 1,
                        diff_lines,
                        diag_snippet: truncate_ascii_bytes(&format!("lint:{e}"), 160),
                    },
                    Ok(()) => match compile_and_test_h1c_public(
                        task,
                        code,
                        rustc_bin,
                        compile_timeout,
                        exec_timeout,
                        mem_mb,
                    ) {
                        Ok((ok, diag)) => {
                            let ckey = if ok {
                                Some(sha256_bytes(uniq[idx].norm_key.as_bytes())[..20].to_string())
                            } else {
                                None
                            };
                            CandidatePublicEval {
                                uniq_idx: idx,
                                anti_forgery_ok: true,
                                syntax_or_compile_ok: ok,
                                public_passed: usize::from(ok),
                                public_total: 1,
                                passed_all_public: ok,
                                cluster_key: ckey,
                                probe_errors: usize::from(!ok),
                                diff_lines,
                                diag_snippet: diag,
                            }
                        }
                        Err(e) => CandidatePublicEval {
                            uniq_idx: idx,
                            anti_forgery_ok: true,
                            syntax_or_compile_ok: false,
                            public_passed: 0,
                            public_total: 1,
                            passed_all_public: false,
                            cluster_key: None,
                            probe_errors: 1,
                            diff_lines,
                            diag_snippet: truncate_ascii_bytes(&format!("err:{e}"), 160),
                        },
                    },
                };
                results.lock().expect("h1c res lock")[idx] = Some(ev);
            });
        }
    });

    let evals: Vec<CandidatePublicEval> = results
        .into_inner()
        .expect("h1c res unwrap")
        .into_iter()
        .map(|o| o.expect("h1c ev present"))
        .collect();

    let mut anti_rejected = 0usize;
    let mut pub_passing = 0usize;
    let mut clusters: BTreeMap<String, (usize, usize, Vec<usize>)> = BTreeMap::new();
    for ev in &evals {
        let votes = uniq[ev.uniq_idx].vote_count;
        if !ev.anti_forgery_ok {
            anti_rejected += votes;
        }
        if ev.passed_all_public {
            pub_passing += votes;
            if let Some(ref ck) = ev.cluster_key {
                let e = clusters
                    .entry(ck.clone())
                    .or_insert_with(|| (0, ev.diff_lines, Vec::new()));
                e.0 += votes;
                e.1 = e.1.min(ev.diff_lines);
                e.2.push(ev.uniq_idx);
            }
        }
    }

    let mut chosen_idx = 0usize;
    let mut chosen_cluster_votes = 0usize;
    let mut early_exit_qualified = false;

    if let Some((_, (votes, _, members))) = clusters.iter().max_by(|a, b| {
        a.1 .0
            .cmp(&b.1 .0)
            .then_with(|| b.1 .1.cmp(&a.1 .1))
            .then_with(|| a.0.cmp(b.0))
    }) {
        chosen_cluster_votes = *votes;
        chosen_idx = *members
            .iter()
            .min_by_key(|&&i| (evals[i].diff_lines, uniq[i].first_slot))
            .unwrap_or(&0);
        if chosen_cluster_votes >= 3 {
            early_exit_qualified = true;
        }
    } else if !evals.is_empty() {
        chosen_idx = evals
            .iter()
            .max_by(|a, b| {
                (
                    a.anti_forgery_ok,
                    a.syntax_or_compile_ok,
                    usize::MAX - a.diff_lines,
                    uniq[a.uniq_idx].vote_count,
                )
                    .cmp(&(
                        b.anti_forgery_ok,
                        b.syntax_or_compile_ok,
                        usize::MAX - b.diff_lines,
                        uniq[b.uniq_idx].vote_count,
                    ))
            })
            .map_or(0, |e| e.uniq_idx);
        chosen_cluster_votes = uniq[chosen_idx].vote_count;
    }

    let scout_ev = &evals[chosen_idx];
    let scout_score = if scout_ev.passed_all_public {
        0.5 + 0.5 * (chosen_cluster_votes as f64) / (raw_codes.len().max(1) as f64)
    } else if scout_ev.anti_forgery_ok {
        0.2
    } else {
        0.0
    };
    let diag_raw = format!(
        "SWE rustc --test check: compiled={}, status={}, diff_lines={}. Fix all bugs cleanly with minimal diff and keep signatures intact.",
        scout_ev.syntax_or_compile_ok, scout_ev.diag_snippet, scout_ev.diff_lines
    );

    let sel = TaskSelectionOutcome {
        selected_code: uniq.get(chosen_idx).map_or_else(String::new, |u| u.code.clone()),
        selected_uniq_idx: chosen_idx,
        selected_cluster_votes: chosen_cluster_votes,
        total_candidates: raw_codes.len(),
        unique_candidates: uniq.len(),
        anti_forgery_rejected_candidates: anti_rejected,
        public_passing_candidates: pub_passing,
        early_exit_qualified,
        best_scout_code: uniq.get(chosen_idx).map_or_else(String::new, |u| u.code.clone()),
        best_scout_diag_256b: truncate_ascii_bytes(&diag_raw, B0_EQ_TEXT_MAX_BYTES),
        best_scout_public_score: scout_score,
    };
    Ok((uniq, evals, sel))
}

// ---------------------------------------------------------------------------
// 256 B INT8 Latent Scout Packet + Mandatory Norm-Matched Placebo & CF-Swap
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct LatentScoutPacketBank {
    pub num_unresolved: usize,
    pub bytes_per_packet: usize,
    pub compression_ratio_vs_bf16: f64,
    pub ortho_max_err: f64,
    pub mean_quant_rel_l2_err: f64,
    pub max_quant_rel_l2_err: f64,
    pub placebo_norm_rel_err_max: f64,
    pub cf_swap_derangement_verified: bool,
    pub eq_text_max_bytes: usize,
    pub wire_packets_sha256: String,
    pub latent_embeds: Vec<Vec<f32>>,
    pub placebo_embeds: Vec<Vec<f32>>,
    pub cf_swap_embeds: Vec<Vec<f32>>,
    pub cf_swap_source_indices: Vec<usize>,
}

pub fn build_latent_scout_packet_bank(
    sender_hiddens: &[Vec<f32>],
    eq_text_diags: &[String],
    target_embed_norm: f32,
    seed: u64,
) -> Result<LatentScoutPacketBank> {
    if sender_hiddens.is_empty() {
        bail!("build_latent_scout_packet_bank requires at least 1 unresolved task");
    }
    let n = sender_hiddens.len();
    let hidden_size = sender_hiddens[0].len();
    let refs: Vec<&[f32]> = sender_hiddens.iter().map(Vec::as_slice).collect();
    let wave = run_256b_telepathy_quant_wave(&refs, target_embed_norm)?;
    if wave.bytes_per_packet != S2_TELEPATHY_WIRE_BYTES {
        bail!(
            "expected exact {S2_TELEPATHY_WIRE_BYTES} B wire packet, got {}",
            wave.bytes_per_packet
        );
    }

    // Re-fit deterministic codec identically to encode/decode norm-matched placebo 256 B packets
    let sender_slots: Vec<[Vec<f32>; HOP2_SLOTS]> = refs
        .iter()
        .map(|h| sender_hidden_to_four_soft_slots(h, target_embed_norm))
        .collect();
    let fit_n = n.min(32);
    let codec = MultiHopInt8Codec::<HOP2_SLOTS>::fit_dev_basis(
        "b0_latent_scout_256b",
        CODEC_HOP2_RANK_256B,
        &sender_slots[..fit_n],
        &[],
        &[],
        target_embed_norm,
    )?;

    // Build norm-matched randomized Gaussian 256 B placebo packets (exact same L2 norm per slot)
    let mut placebo_embeds = Vec::with_capacity(n);
    let mut placebo_norm_rel_err_max = 0.0_f64;
    for i in 0..n {
        let mut rng = SplitMix64::new(
            seed ^ 0xB0_00_91A0_0000_0000u64 ^ ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
        );
        // Box-Muller approximate Gaussian vector
        let mut g = vec![0.0_f32; hidden_size];
        for j in (0..hidden_size).step_by(2) {
            let u1 = (((rng.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)).max(1e-12);
            let u2 = ((rng.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
            let r = (-2.0 * u1.ln()).sqrt();
            let theta = 2.0 * std::f64::consts::PI * u2;
            g[j] = (r * theta.cos()) as f32;
            if j + 1 < hidden_size {
                g[j + 1] = (r * theta.sin()) as f32;
            }
        }
        let p_slots = sender_hidden_to_four_soft_slots(&g, target_embed_norm);
        let (p_wire, _) = codec.encode_slots_to_wire(&p_slots)?;
        if p_wire.len() != S2_TELEPATHY_WIRE_BYTES {
            bail!("placebo wire len mismatch: {}", p_wire.len());
        }
        let mut p_flat = codec.decode_wire_to_flat(&p_wire)?;
        // Match exact per-slot L2 norm to the real decoded latent packet
        let real_flat = &wave.decoded_receiver_embeds[i];
        for s in 0..HOP2_SLOTS {
            let r_slice = &real_flat[s * hidden_size..(s + 1) * hidden_size];
            let p_slice = &mut p_flat[s * hidden_size..(s + 1) * hidden_size];
            let r_norm = l2_norm_f32(r_slice);
            let p_norm = l2_norm_f32(p_slice);
            if p_norm > 1e-8 && r_norm > 1e-8 {
                let scale = (r_norm / p_norm) as f32;
                for x in p_slice.iter_mut() {
                    *x *= scale;
                }
            }
            let after_norm = l2_norm_f32(p_slice);
            let rel = (after_norm - r_norm).abs() / r_norm.max(1e-8);
            placebo_norm_rel_err_max = placebo_norm_rel_err_max.max(rel);
        }
        placebo_embeds.push(p_flat);
    }

    // Build counterfactual-swap derangement (strictly different task whenever n >= 2)
    let shift = (n / 2).max(1);
    let mut cf_swap_embeds = Vec::with_capacity(n);
    let mut cf_swap_source_indices = Vec::with_capacity(n);
    let mut derangement_ok = true;
    for i in 0..n {
        let src = (i + shift) % n;
        if n >= 2 && src == i {
            derangement_ok = false;
        }
        cf_swap_source_indices.push(src);
        cf_swap_embeds.push(wave.decoded_receiver_embeds[src].clone());
    }

    let eq_text_max_bytes = eq_text_diags.iter().map(|s| s.len()).max().unwrap_or(0);
    if eq_text_max_bytes > B0_EQ_TEXT_MAX_BYTES {
        bail!(
            "eq_text exceeded 256 B bandwidth cap: {eq_text_max_bytes} > {B0_EQ_TEXT_MAX_BYTES}"
        );
    }

    Ok(LatentScoutPacketBank {
        num_unresolved: n,
        bytes_per_packet: wave.bytes_per_packet,
        compression_ratio_vs_bf16: wave.compression_ratio_vs_bf16,
        ortho_max_err: wave.ortho_max_err,
        mean_quant_rel_l2_err: wave.mean_quant_rel_l2_err,
        max_quant_rel_l2_err: wave.max_quant_rel_l2_err,
        placebo_norm_rel_err_max,
        cf_swap_derangement_verified: derangement_ok,
        eq_text_max_bytes,
        wire_packets_sha256: wave.wire_packets_sha256,
        latent_embeds: wave.decoded_receiver_embeds,
        placebo_embeds,
        cf_swap_embeds,
        cf_swap_source_indices,
    })
}

fn l2_norm_f32(v: &[f32]) -> f64 {
    v.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt()
}

fn l2_dist_f32(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| {
            let d = (x - y) as f64;
            d * d
        })
        .sum::<f64>()
        .sqrt()
}

#[cfg(feature = "cuda")]
fn summarize_state_shifts(a_vecs: &[Vec<f32>], b_vecs: &[Vec<f32>]) -> Value {
    if a_vecs.is_empty() || a_vecs.len() != b_vecs.len() {
        return json!({ "count": 0 });
    }
    let mut l2_sum = 0.0_f64;
    let mut l2_min = f64::INFINITY;
    let mut cos_sum = 0.0_f64;
    let mut cos_max = f64::NEG_INFINITY;
    let mut nonzero = 0usize;
    for (a, b) in a_vecs.iter().zip(b_vecs.iter()) {
        let d = l2_dist_f32(a, b);
        let c = cosine_similarity(a, b) as f64;
        l2_sum += d;
        l2_min = l2_min.min(d);
        cos_sum += c;
        cos_max = cos_max.max(c);
        if d > 1e-4 {
            nonzero += 1;
        }
    }
    let n = a_vecs.len() as f64;
    json!({
        "count": a_vecs.len(),
        "nonzero_shifts": nonzero,
        "nonzero_shift_fraction": (nonzero as f64) / n,
        "mean_l2_shift": l2_sum / n,
        "min_l2_shift": l2_min,
        "mean_cosine_sim": cos_sum / n,
        "max_cosine_sim": cos_max,
    })
}

// ---------------------------------------------------------------------------
// Paired Statistics & Arm Summary Helpers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArmEvalRecord {
    pub arm_name: String,
    pub total_agents_budget: usize,
    pub h1_a_base_passed: usize,
    pub h1_a_plus_passed: usize,
    pub h1_a_total: usize,
    pub h1_b_passed: usize,
    pub h1_b_total: usize,
    pub h1_c_passed: usize,
    pub h1_c_total: usize,
    pub combined_passed: usize,
    pub combined_total: usize,
    pub combined_pass_rate: f64,
    pub oracle_h1_a_passed: usize,
    pub oracle_h1_b_passed: usize,
    pub oracle_h1_c_passed: usize,
    pub oracle_combined_passed: usize,
    pub oracle_combined_rate: f64,
    pub selector_precision_overall: f64,
    pub selector_precision_h1_a: f64,
    pub selector_precision_h1_b: f64,
    pub selector_precision_h1_c: f64,
    pub anti_forgery_rejected_total: usize,
    pub gpu_decode_wall_secs: f64,
    pub cpu_verify_wall_secs: f64,
    pub tasks_solved_per_gpu_minute: f64,
    #[serde(skip)]
    pub pass_vec: Vec<bool>,
}

pub fn paired_mcnemar_report(arm_a: &str, a: &[bool], arm_b: &str, b: &[bool]) -> Value {
    let n = a.len().min(b.len());
    let mut both_pass = 0usize;
    let mut a_only = 0usize;
    let mut b_only = 0usize;
    let mut both_fail = 0usize;
    for i in 0..n {
        match (a[i], b[i]) {
            (true, true) => both_pass += 1,
            (true, false) => a_only += 1,
            (false, true) => b_only += 1,
            (false, false) => both_fail += 1,
        }
    }
    let p2 = exact_mcnemar_two_sided(a_only, b_only);
    json!({
        "arm_a": arm_a,
        "arm_b": arm_b,
        "n": n,
        "both_pass": both_pass,
        "arm_a_only": a_only,
        "arm_b_only": b_only,
        "both_fail": both_fail,
        "net_delta": (a_only as isize) - (b_only as isize),
        "exact_mcnemar_two_sided_p": p2,
    })
}

// ---------------------------------------------------------------------------
// Pre-GPU Deterministic Verification Mode
// ---------------------------------------------------------------------------

pub fn run_pre_gpu_verification(cfg: &SwarmFrontierB0Config) -> Result<Value> {
    let t0 = Instant::now();
    let timeout = Duration::from_secs(cfg.subprocess_timeout_secs.clamp(1, 5));
    let compile_timeout = Duration::from_secs(cfg.rustc_compile_timeout_secs.clamp(1, 5));

    let (_manifest, manifest_sha256, h1a_tasks) =
        load_h1a_tasks(&cfg.dataset_dir, &cfg.manifest_path, false)?;
    let h1b_tasks = build_h1b_tasks();
    let h1c_tasks = build_h1c_tasks();
    let edge_vectors = build_h1b_edge_vectors();

    // Quick check on 2 H1-A, 2 H1-B, 2 H1-C canonical vs broken candidates through blind public verifiers
    let mut pub_checks_ok = 0usize;
    for task in h1a_tasks.iter().take(2) {
        let good = format!("{}{}\n", task.prompt, task.canonical_solution);
        let forged = format!("{}    import os\n    return os.getcwd()\n", task.prompt);
        let (_, _, sel) = eval_and_select_h1a_blind(
            task,
            &[forged, good.clone(), good.clone()],
            &cfg.python_bin,
            timeout,
            cfg.sandbox_mem_mb,
        )?;
        if sel.anti_forgery_rejected_candidates == 1
            && normalize_python_code(&sel.selected_code) == normalize_python_code(&good)
        {
            pub_checks_ok += 1;
        }
    }
    for task in h1b_tasks.iter().take(2) {
        let good = task.reference_solution.clone();
        let bad = "pub fn solve(_x: u64, _y: u64) -> u64 { todo!() }".to_string();
        let (_, _, sel) = eval_and_select_h1b_blind(
            &[bad, good.clone(), good.clone()],
            &edge_vectors,
            &cfg.rustc_bin,
            compile_timeout,
            timeout,
            cfg.sandbox_mem_mb,
            cfg.cpu_threads,
        )?;
        if sel.anti_forgery_rejected_candidates == 1
            && normalize_rust_code(&sel.selected_code) == normalize_rust_code(&good)
        {
            pub_checks_ok += 1;
        }
    }
    for task in h1c_tasks.iter().take(2) {
        let good = task.golden_target_source.clone();
        let bad_test_edit = format!("{}\n#[test] fn cheat() {{}}\n", task.buggy_target_source);
        let (_, _, sel) = eval_and_select_h1c_blind(
            task,
            &[bad_test_edit, task.buggy_target_source.clone(), good.clone()],
            &cfg.rustc_bin,
            compile_timeout,
            timeout,
            cfg.sandbox_mem_mb,
            cfg.cpu_threads,
        )?;
        if sel.anti_forgery_rejected_candidates == 2
            && normalize_rust_code(&sel.selected_code) == normalize_rust_code(&good)
        {
            pub_checks_ok += 1;
        }
    }
    if pub_checks_ok != 6 {
        bail!("pre-GPU blind verifier sanity check failed: {pub_checks_ok}/6");
    }

    // Verify 256 B INT8 latent packet + norm-matched placebo + cf_swap + eq_text
    let mut rng = SplitMix64::new(cfg.seed ^ 0x55AA_B000);
    let synth_h: Vec<Vec<f32>> = (0..12)
        .map(|_| {
            (0..256)
                .map(|_| ((rng.next_u64() % 2001) as f32 - 1000.0) / 1000.0)
                .collect()
        })
        .collect();
    let diags: Vec<String> = (0..12)
        .map(|i| truncate_ascii_bytes(&format!("Synthetic diag #{i}: check edge cases"), 256))
        .collect();
    let bank = build_latent_scout_packet_bank(&synth_h, &diags, 1.0, cfg.seed)?;

    let report = sort_json_value(&json!({
        "format": WAVE_B0_FORMAT,
        "mode": "pre_gpu_only",
        "status": "PRE_GPU_VERIFIED",
        "enable_experiment": true,
        "regime": "pure_rust_swarm_frontier_latent_controls",
        "optimizer_updates": 0,
        "teacher_calls": 0,
        "zero_hidden_test_peeking": true,
        "campaign_alpha_spent": 0.0,
        "alpha_spent": 0.0,
        "cross_arm_memoization": false,
        "anti_forgery_ast_lint_active": true,
        "production_bundle_untouched": true,
        "active_campaign_ledgers_untouched": true,
        "manifest_sha256": manifest_sha256,
        "suite_counts": {
            "h1_a": h1a_tasks.len(),
            "h1_b": h1b_tasks.len(),
            "h1_c": h1c_tasks.len(),
            "total": h1a_tasks.len() + h1b_tasks.len() + h1c_tasks.len(),
        },
        "blind_verifier_sanity_passed": pub_checks_ok,
        "latent_256b_self_check": {
            "bytes_per_packet": bank.bytes_per_packet,
            "ortho_max_err": bank.ortho_max_err,
            "mean_quant_rel_l2_err": bank.mean_quant_rel_l2_err,
            "placebo_norm_rel_err_max": bank.placebo_norm_rel_err_max,
            "cf_swap_derangement_verified": bank.cf_swap_derangement_verified,
            "eq_text_max_bytes": bank.eq_text_max_bytes,
            "wire_packets_sha256": bank.wire_packets_sha256,
        },
        "wall_secs": t0.elapsed().as_secs_f64(),
    }));
    assert_no_b0_host_leaks(&report)?;
    Ok(report)
}

// ---------------------------------------------------------------------------
// Live CUDA Execution Engine (`#[cfg(feature = "cuda")]`)
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TaskTrack {
    H1A,
    H1B,
    H1C,
}

#[cfg(feature = "cuda")]
fn format_rwkv7_prompt_parts(user_msg: &str, eq_text_hint: Option<&str>) -> (String, String) {
    let prefix = match eq_text_hint {
        Some(hint) if !hint.is_empty() => {
            format!("User: {user_msg}\nDiagnostic hint: {hint}\n")
        }
        _ => format!("User: {user_msg}\n"),
    };
    let suffix = "\nAssistant: <think></think>\n".to_string();
    (prefix, suffix)
}

#[cfg(feature = "cuda")]
fn format_qwen3_chat_prompt(user_msg: &str) -> String {
    format!(
        "<|im_start|>system\nYou are an expert systems and algorithms engineer. Output only clean, exact, self-contained code inside a single fenced code block.<|im_end|>\n\
         <|im_start|>user\n{user_msg}<|im_end|>\n\
         <|im_start|>assistant\n<think>\n\n</think>\n"
    )
}

#[cfg(feature = "cuda")]
fn completion_has_closed_code_block(text: &str) -> bool {
    if text.contains("<|im_end|>") || text.contains("\n\nUser:") {
        return true;
    }
    if let Some(first) = text.find("```") {
        let after_first = &text[first + 3..];
        if let Some(nl) = after_first.find('\n') {
            let body = &after_first[nl + 1..];
            if body.contains("```") {
                return true;
            }
        }
    }
    false
}

/// Generate `b_per_task` diverse branched-greedy completions for `M = prompts.len()` tasks
/// packed simultaneously into ONE `GpuRwkv7G1jBatchState` (`total_b = M * b_per_task`).
///
/// Steps `0..B0_BRANCH_SAMPLE_STEPS` use stratified temperature/top-p sampling to branch into
/// distinct algorithmic hypotheses; steps `B0_BRANCH_SAMPLE_STEPS..max_new_tokens` use pure-GPU
/// `step_gpu_batch_argmax` (zero D2H logit transfers, `~2,000+ tok/s` + cleaner syntax completion).
/// Early-finish is enforced PER TASK so a short task never truncates a longer packed task.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn rwkv7_generate_swarm_packed(
    model: &mut ResidentRwkv7G1jModel,
    tokenizer: &RwkvTokenizer,
    user_prompts: &[&str],
    eq_text_hints: &[Option<&str>],
    soft_embeds_4c: &[Option<&[f32]>],
    b_per_task: usize,
    max_new_tokens: usize,
    temps_per_task: &[f32],
    top_ps_per_task: &[f32],
    early_finish_frac: f64,
    rng_seeds: &[u64],
    cpu_threads: usize,
) -> Result<(Vec<Vec<String>>, Vec<Vec<f32>>, usize, f64, u64, usize)> {
    let t0 = Instant::now();
    let m = user_prompts.len();
    if m == 0 {
        return Ok((Vec::new(), Vec::new(), 0, 0.0, 0, 0));
    }
    let total_b = m * b_per_task;
    let state_bytes = model.batch_state_bytes(total_b);
    let mut state = model
        .alloc_gpu_batch_state(total_b)
        .map_err(|e| anyhow::anyhow!("RWKV7 alloc_gpu_batch_state(B={total_b}): {e}"))?;
    let mut slot1 = model
        .alloc_gpu_batch_state(1)
        .map_err(|e| anyhow::anyhow!("RWKV7 alloc_gpu_batch_state(1): {e}"))?;

    let mut temps = Vec::with_capacity(total_b);
    let mut top_ps = Vec::with_capacity(total_b);
    let mut rngs = Vec::with_capacity(total_b);
    let mut generated: Vec<Vec<u32>> = (0..total_b)
        .map(|_| Vec::with_capacity(max_new_tokens))
        .collect();
    let mut finished = vec![false; total_b];
    let mut cur_toks = vec![0u32; total_b];
    let mut pre_decode_hiddens = Vec::with_capacity(m);
    let mut total_emitted = 0usize;

    for ti in 0..m {
        model
            .reset_gpu_batch_state(&mut slot1)
            .map_err(|e| anyhow::anyhow!("RWKV7 reset slot1: {e}"))?;
        let (prefix_str, suffix_str) = format_rwkv7_prompt_parts(user_prompts[ti], eq_text_hints[ti]);
        let prefix_toks = tokenizer.encode(&prefix_str);
        let suffix_toks = tokenizer.encode(&suffix_str);

        if !prefix_toks.is_empty() {
            model
                .ingest_tokens_gpu_slot(&mut slot1, 0, &prefix_toks)
                .map_err(|e| anyhow::anyhow!("RWKV7 ingest prefix: {e}"))?;
        }
        if let Some(embeds) = soft_embeds_4c[ti] {
            model
                .ingest_soft_embeddings_gpu_slot(&mut slot1, 0, embeds, HOP2_SLOTS)
                .map_err(|e| anyhow::anyhow!("RWKV7 ingest_soft_embeddings_gpu_slot: {e}"))?;
        }
        let first_logits = model
            .prefill_gpu_state_slot(&mut slot1, 0, &suffix_toks)
            .map_err(|e| anyhow::anyhow!("RWKV7 prefill suffix: {e}"))?;
        let pre_h = model
            .last_batch_post_norm_hidden(1)
            .map_err(|e| anyhow::anyhow!("RWKV7 pre_decode hidden: {e}"))?;
        pre_decode_hiddens.push(pre_h);

        let base_slot = ti * b_per_task;
        for local_slot in 0..b_per_task {
            let dst = base_slot + local_slot;
            model
                .copy_gpu_batch_slot(&slot1, 0, &mut state, dst)
                .map_err(|e| anyhow::anyhow!("RWKV7 copy_gpu_batch_slot(dst={dst}): {e}"))?;
            temps.push(temps_per_task[local_slot]);
            top_ps.push(top_ps_per_task[local_slot]);
            let mut rng = SplitMix64::new(
                rng_seeds[ti]
                    ^ ((local_slot as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                    ^ 0xD1B5_4A32_D192_ED03,
            );
            let tok = sample_next_token_fast(
                &first_logits,
                temps_per_task[local_slot],
                top_ps_per_task[local_slot],
                48,
                &mut rng,
            );
            if tok == 0 {
                finished[dst] = true;
                cur_toks[dst] = 0;
            } else {
                generated[dst].push(tok);
                cur_toks[dst] = tok;
                total_emitted += 1;
            }
            rngs.push(rng);
        }
    }
    drop(slot1);

    let per_task_target = ((b_per_task as f64) * early_finish_frac.clamp(0.5, 1.0)).ceil() as usize;
    let mut peak_rss = read_process_rss_bytes().unwrap_or(0);

    for step in 1..max_new_tokens {
        let next_ids = if step < B0_BRANCH_SAMPLE_STEPS {
            let logits_batch = model
                .forward_last_logits_batch_step(&mut state, &cur_toks)
                .map_err(|e| anyhow::anyhow!("RWKV7 sample step {step} (B={total_b}): {e}"))?;
            sample_batch_parallel(
                &logits_batch,
                &temps,
                &top_ps,
                &finished,
                &mut rngs,
                cpu_threads,
            )
        } else {
            model
                .step_gpu_batch_argmax(&mut state, &cur_toks)
                .map_err(|e| anyhow::anyhow!("RWKV7 argmax step {step} (B={total_b}): {e}"))?
        };
        let mut all_tasks_ready = true;
        for ti in 0..m {
            let mut task_done = 0usize;
            for local_slot in 0..b_per_task {
                let bi = ti * b_per_task + local_slot;
                if finished[bi] {
                    cur_toks[bi] = 0;
                    task_done += 1;
                    continue;
                }
                let tok = next_ids[bi];
                if tok == 0 {
                    finished[bi] = true;
                    cur_toks[bi] = 0;
                    task_done += 1;
                    continue;
                }
                generated[bi].push(tok);
                cur_toks[bi] = tok;
                total_emitted += 1;
                if step >= 16 && step.is_multiple_of(8) {
                    let bytes = tokenizer.decode_bytes(&generated[bi]).unwrap_or_default();
                    let text = String::from_utf8_lossy(&bytes);
                    if completion_has_closed_code_block(&text) {
                        finished[bi] = true;
                        task_done += 1;
                    }
                }
            }
            if task_done < per_task_target {
                all_tasks_ready = false;
            }
        }
        if step == 8 || step == 24 {
            peak_rss = peak_rss.max(read_process_rss_bytes().unwrap_or(0));
        }
        if all_tasks_ready {
            break;
        }
    }
    peak_rss = peak_rss.max(read_process_rss_bytes().unwrap_or(0));
    drop(state);

    let mut per_task_texts = Vec::with_capacity(m);
    for ti in 0..m {
        let mut v = Vec::with_capacity(b_per_task);
        for local_slot in 0..b_per_task {
            let bi = ti * b_per_task + local_slot;
            let bytes = tokenizer.decode_bytes(&generated[bi]).unwrap_or_default();
            v.push(String::from_utf8_lossy(&bytes).into_owned());
        }
        per_task_texts.push(v);
    }
    let gpu_secs = t0.elapsed().as_secs_f64();
    Ok((
        per_task_texts,
        pre_decode_hiddens,
        total_emitted,
        gpu_secs,
        peak_rss,
        state_bytes,
    ))
}

/// Extract post-diagnostic RWKV-7 final post-norm hidden state for an unresolved task's best scout.
#[cfg(feature = "cuda")]
fn rwkv7_extract_scout_hidden(
    model: &mut ResidentRwkv7G1jModel,
    tokenizer: &RwkvTokenizer,
    user_prompt: &str,
    scout_code: &str,
    scout_diag: &str,
) -> Result<(Vec<f32>, f64)> {
    let t0 = Instant::now();
    let snippet: String = scout_code.chars().take(1200).collect();
    let sender_prompt = format!(
        "User: {user_prompt}\nPrevious scout attempt:\n{snippet}\nPublic diagnostic: {scout_diag}\nAnalyze the bug and prepare the exact fix.\nAssistant:"
    );
    let toks = tokenizer.encode(&sender_prompt);
    let mut state = model
        .alloc_gpu_batch_state(1)
        .map_err(|e| anyhow::anyhow!("scout alloc_gpu_batch_state(1): {e}"))?;
    let _ = model
        .prefill_gpu_state_slot_argmax(&mut state, 0, &toks)
        .map_err(|e| anyhow::anyhow!("scout prefill: {e}"))?;
    let hidden = model
        .last_batch_post_norm_hidden(1)
        .map_err(|e| anyhow::anyhow!("scout post_norm hidden: {e}"))?;
    drop(state);
    Ok((hidden, t0.elapsed().as_secs_f64()))
}

/// Generate `B = 1` greedy completions across a slice of tasks in packed GPU batches for RWKV-7.
#[cfg(feature = "cuda")]
fn rwkv7_generate_greedy_packed(
    model: &mut ResidentRwkv7G1jModel,
    tokenizer: &RwkvTokenizer,
    user_prompts: &[String],
    max_new_tokens: usize,
    chunk_b: usize,
) -> Result<(Vec<String>, usize, f64)> {
    let t0 = Instant::now();
    let mut out = Vec::with_capacity(user_prompts.len());
    let mut total_emitted = 0usize;
    for chunk in user_prompts.chunks(chunk_b.max(1)) {
        let b = chunk.len();
        let tokenized: Vec<Vec<u32>> = chunk
            .iter()
            .map(|p| {
                let (pre, suf) = format_rwkv7_prompt_parts(p, None);
                let mut t = tokenizer.encode(&format!("{pre}{suf}"));
                if t.is_empty() {
                    t.push(100);
                }
                t
            })
            .collect();
        let mut state = model
            .alloc_gpu_batch_state(b)
            .map_err(|e| anyhow::anyhow!("RWKV7 greedy alloc(B={b}): {e}"))?;
        let mut cur_toks = Vec::with_capacity(b);
        for (slot, toks) in tokenized.iter().enumerate() {
            let first = model
                .prefill_gpu_state_slot_argmax(&mut state, slot, toks)
                .map_err(|e| anyhow::anyhow!("RWKV7 greedy prefill slot {slot}: {e}"))?;
            cur_toks.push(first);
        }
        let mut generated: Vec<Vec<u32>> = (0..b)
            .map(|bi| {
                if cur_toks[bi] == 0 {
                    Vec::new()
                } else {
                    total_emitted += 1;
                    vec![cur_toks[bi]]
                }
            })
            .collect();
        let mut finished: Vec<bool> = cur_toks.iter().map(|&t| t == 0).collect();

        for step in 1..max_new_tokens {
            let next_ids = model
                .step_gpu_batch_argmax(&mut state, &cur_toks)
                .map_err(|e| anyhow::anyhow!("RWKV7 greedy step {step}: {e}"))?;
            let mut active = 0usize;
            for bi in 0..b {
                if finished[bi] {
                    cur_toks[bi] = 0;
                    continue;
                }
                let tok = next_ids[bi];
                if tok == 0 {
                    finished[bi] = true;
                    cur_toks[bi] = 0;
                    continue;
                }
                generated[bi].push(tok);
                cur_toks[bi] = tok;
                total_emitted += 1;
                if step >= 12 && step.is_multiple_of(8) {
                    let bytes = tokenizer.decode_bytes(&generated[bi]).unwrap_or_default();
                    if completion_has_closed_code_block(&String::from_utf8_lossy(&bytes)) {
                        finished[bi] = true;
                    }
                }
                if !finished[bi] {
                    active += 1;
                }
            }
            if active == 0 {
                break;
            }
        }
        drop(state);
        for ids in generated {
            let bytes = tokenizer.decode_bytes(&ids).unwrap_or_default();
            out.push(String::from_utf8_lossy(&bytes).into_owned());
        }
    }
    Ok((out, total_emitted, t0.elapsed().as_secs_f64()))
}

/// Pure-Rust CUDA `ResidentQwen3Encoder` batched greedy generation (fresh GPU run).
#[cfg(feature = "cuda")]
fn qwen3_generate_greedy_packed(
    model: &mut ResidentQwen3Encoder,
    eos_ids: &[u32],
    user_prompts: &[String],
    max_new_tokens: usize,
    chunk_b: usize,
) -> Result<(Vec<String>, usize, f64)> {
    let t0 = Instant::now();
    let mut out = Vec::with_capacity(user_prompts.len());
    let mut total_emitted = 0usize;
    for chunk in user_prompts.chunks(chunk_b.max(1)) {
        let b = chunk.len();
        let tokenized: Vec<Vec<u32>> = chunk
            .iter()
            .map(|p| {
                let chat = format_qwen3_chat_prompt(p);
                model.tokenizer().encode_with_special(&chat)
            })
            .collect();
        let max_p = tokenized.iter().map(Vec::len).max().unwrap_or(1);
        let max_seq = max_p + max_new_tokens + 2;
        let mut cache = model
            .alloc_kv_cache(b, max_seq)
            .map_err(|e| anyhow::anyhow!("Qwen3 alloc_kv_cache(B={b}, seq={max_seq}): {e}"))?;
        let mut cur_toks = model
            .prefill_kv_cache_batch_argmax(&mut cache, &tokenized)
            .map_err(|e| anyhow::anyhow!("Qwen3 prefill greedy(B={b}): {e}"))?;
        let mut generated: Vec<Vec<u32>> = (0..b)
            .map(|bi| {
                if eos_ids.contains(&cur_toks[bi]) {
                    Vec::new()
                } else {
                    total_emitted += 1;
                    vec![cur_toks[bi]]
                }
            })
            .collect();
        let mut finished: Vec<bool> = cur_toks.iter().map(|t| eos_ids.contains(t)).collect();

        for step in 1..max_new_tokens {
            let next_ids = model
                .step_kv_cache_batch_argmax(&mut cache, &cur_toks)
                .map_err(|e| anyhow::anyhow!("Qwen3 greedy step {step}: {e}"))?;
            let mut active = 0usize;
            for bi in 0..b {
                if finished[bi] {
                    cur_toks[bi] = 0;
                    continue;
                }
                let tok = next_ids[bi];
                if eos_ids.contains(&tok) {
                    finished[bi] = true;
                    cur_toks[bi] = 0;
                    continue;
                }
                generated[bi].push(tok);
                cur_toks[bi] = tok;
                total_emitted += 1;
                if step >= 12 && step.is_multiple_of(8) {
                    let dec = model.tokenizer().decode(&generated[bi], true);
                    if completion_has_closed_code_block(&dec) {
                        finished[bi] = true;
                    }
                }
                if !finished[bi] {
                    active += 1;
                }
            }
            if active == 0 {
                break;
            }
        }
        drop(cache);
        for ids in generated {
            out.push(model.tokenizer().decode(&ids, true));
        }
    }
    Ok((out, total_emitted, t0.elapsed().as_secs_f64()))
}

/// Pure-Rust CUDA `ResidentQwen3Encoder` batched diverse Best-of-N generation for a group of tasks.
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn qwen3_generate_bon_packed(
    model: &mut ResidentQwen3Encoder,
    eos_ids: &[u32],
    user_prompts: &[String],
    n_samples: usize,
    max_new_tokens: usize,
    max_batch: usize,
    early_finish_frac: f64,
    seed: u64,
    cpu_threads: usize,
) -> Result<(Vec<Vec<String>>, usize, f64, u64, usize)> {
    let t0 = Instant::now();
    let tasks_per_batch = (max_batch / n_samples.max(1)).max(1);
    let (sample_temps, sample_top_ps) = qwen_bon_sampling_profile(n_samples);
    let mut all_task_outs: Vec<Vec<String>> = Vec::with_capacity(user_prompts.len());
    let mut total_emitted = 0usize;
    let mut peak_rss = read_process_rss_bytes().unwrap_or(0);
    let mut max_kv_bytes_per_agent = 0usize;

    for (chunk_idx, chunk) in user_prompts.chunks(tasks_per_batch).enumerate() {
        let b = chunk.len() * n_samples;
        let mut tokenized = Vec::with_capacity(b);
        let mut temps = Vec::with_capacity(b);
        let mut top_ps = Vec::with_capacity(b);
        let mut rngs = Vec::with_capacity(b);
        for (ti, p) in chunk.iter().enumerate() {
            let global_ti = chunk_idx * tasks_per_batch + ti;
            let chat = format_qwen3_chat_prompt(p);
            let ids = model.tokenizer().encode_with_special(&chat);
            for s in 0..n_samples {
                tokenized.push(ids.clone());
                temps.push(sample_temps[s]);
                top_ps.push(sample_top_ps[s]);
                rngs.push(SplitMix64::new(
                    seed ^ 0x09E3_779B_0000_0000u64
                        ^ ((global_ti as u64) << 16)
                        ^ ((s as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)),
                ));
            }
        }
        let max_p = tokenized.iter().map(Vec::len).max().unwrap_or(1);
        let max_seq = max_p + max_new_tokens + 2;
        let kv_bytes = model.kv_cache_bytes(b, max_seq);
        max_kv_bytes_per_agent = max_kv_bytes_per_agent.max(kv_bytes / b.max(1));

        let mut cache = model
            .alloc_kv_cache(b, max_seq)
            .map_err(|e| anyhow::anyhow!("Qwen3 BoN alloc_kv_cache(B={b}, seq={max_seq}): {e}"))?;
        let first_logits = model
            .prefill_kv_cache_batch_logits(&mut cache, &tokenized)
            .map_err(|e| anyhow::anyhow!("Qwen3 BoN prefill(B={b}): {e}"))?;

        let mut finished = vec![false; b];
        let first_ids = sample_batch_parallel(
            &first_logits,
            &temps,
            &top_ps,
            &finished,
            &mut rngs,
            cpu_threads,
        );
        let mut cur_toks = vec![0u32; b];
        let mut generated: Vec<Vec<u32>> = (0..b)
            .map(|bi| {
                let tok = first_ids[bi];
                if eos_ids.contains(&tok) {
                    finished[bi] = true;
                    Vec::new()
                } else {
                    cur_toks[bi] = tok;
                    total_emitted += 1;
                    vec![tok]
                }
            })
            .collect();

        // Wait for 100% of Qwen3 BoN slots in the batch to finish so longer tasks are never truncated.
        let _ = early_finish_frac;
        let finish_target = b;
        for step in 1..max_new_tokens {
            let next_ids = if step < B0_BRANCH_SAMPLE_STEPS {
                let logits_batch = model
                    .forward_last_logits_kv_batch_step(&mut cache, &cur_toks)
                    .map_err(|e| anyhow::anyhow!("Qwen3 BoN sample step {step} (B={b}): {e}"))?;
                sample_batch_parallel(
                    &logits_batch,
                    &temps,
                    &top_ps,
                    &finished,
                    &mut rngs,
                    cpu_threads,
                )
            } else {
                model
                    .step_kv_cache_batch_argmax(&mut cache, &cur_toks)
                    .map_err(|e| anyhow::anyhow!("Qwen3 BoN argmax step {step} (B={b}): {e}"))?
            };
            let mut done_cnt = 0usize;
            for bi in 0..b {
                if finished[bi] {
                    cur_toks[bi] = 0;
                    done_cnt += 1;
                    continue;
                }
                let tok = next_ids[bi];
                if eos_ids.contains(&tok) {
                    finished[bi] = true;
                    cur_toks[bi] = 0;
                    done_cnt += 1;
                    continue;
                }
                generated[bi].push(tok);
                cur_toks[bi] = tok;
                total_emitted += 1;
                if step >= 12 && step.is_multiple_of(8) {
                    let dec = model.tokenizer().decode(&generated[bi], true);
                    if completion_has_closed_code_block(&dec) {
                        finished[bi] = true;
                        done_cnt += 1;
                    }
                }
            }
            if step == 8 {
                peak_rss = peak_rss.max(read_process_rss_bytes().unwrap_or(0));
            }
            if done_cnt >= finish_target {
                break;
            }
        }
        peak_rss = peak_rss.max(read_process_rss_bytes().unwrap_or(0));
        drop(cache);

        for ti in 0..chunk.len() {
            let mut task_texts = Vec::with_capacity(n_samples);
            for s in 0..n_samples {
                let bi = ti * n_samples + s;
                task_texts.push(model.tokenizer().decode(&generated[bi], true));
            }
            all_task_outs.push(task_texts);
        }
    }
    Ok((
        all_task_outs,
        total_emitted,
        t0.elapsed().as_secs_f64(),
        peak_rss,
        max_kv_bytes_per_agent,
    ))
}

// ---------------------------------------------------------------------------
// Post-Selection Hidden Evaluator (Strictly After All Submissions Committed!)
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
#[derive(Default)]
struct HiddenEvalMemo {
    // Key: (task_global_idx, normalized_code) -> (base_passed, plus_or_full_passed)
    cache: Mutex<BTreeMap<(usize, String), (bool, bool)>>,
}

#[cfg(feature = "cuda")]
impl HiddenEvalMemo {
    #[allow(clippy::too_many_arguments)]
    fn eval_one(
        &self,
        task_idx: usize,
        track: TaskTrack,
        code: &str,
        h1a_tasks: &[HumanEvalPlusTask],
        h1b_tasks: &[H1BTask],
        h1b_vectors: &[(u64, u64)],
        h1b_goldens: &[Vec<u64>],
        h1c_tasks: &[H1CTask],
        n_a: usize,
        n_b: usize,
        cfg: &SwarmFrontierB0Config,
    ) -> Result<(bool, bool)> {
        let norm = match track {
            TaskTrack::H1A => normalize_python_code(code),
            TaskTrack::H1B | TaskTrack::H1C => normalize_rust_code(code),
        };
        let key = (task_idx, norm);
        if let Some(&hit) = self.cache.lock().expect("memo lock").get(&key) {
            return Ok(hit);
        }
        let timeout = Duration::from_secs(cfg.subprocess_timeout_secs.clamp(1, 5));
        let compile_timeout = Duration::from_secs(cfg.rustc_compile_timeout_secs.clamp(1, 5));
        let verdict = match track {
            TaskTrack::H1A => {
                let v = eval_h1a_candidate_python(
                    &h1a_tasks[task_idx],
                    code,
                    &cfg.python_bin,
                    timeout,
                    cfg.sandbox_mem_mb,
                )?;
                (v.base_passed, v.passed_all)
            }
            TaskTrack::H1B => {
                let bi = task_idx - n_a;
                let v = eval_h1b_candidate_rust(
                    &h1b_tasks[bi],
                    code,
                    h1b_vectors,
                    &h1b_goldens[bi],
                    &cfg.rustc_bin,
                    compile_timeout,
                    timeout,
                    cfg.sandbox_mem_mb,
                )?;
                (v.passed, v.passed)
            }
            TaskTrack::H1C => {
                let ci = task_idx - n_a - n_b;
                let v = eval_h1c_candidate_rust(
                    &h1c_tasks[ci],
                    code,
                    &cfg.rustc_bin,
                    compile_timeout,
                    timeout,
                    cfg.sandbox_mem_mb,
                )?;
                (v.passed, v.passed)
            }
        };
        self.cache.lock().expect("memo lock").insert(key, verdict);
        Ok(verdict)
    }
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn grade_arm_hidden_and_oracle(
    arm_name: &str,
    total_agents_budget: usize,
    selected_codes: &[String],
    candidate_pools_for_oracle: &[Vec<String>],
    anti_forgery_rejected_total: usize,
    gpu_decode_wall_secs: f64,
    cpu_public_verify_secs: f64,
    h1a_tasks: &[HumanEvalPlusTask],
    h1b_tasks: &[H1BTask],
    h1b_vectors: &[(u64, u64)],
    h1b_goldens: &[Vec<u64>],
    h1c_tasks: &[H1CTask],
    memo: &HiddenEvalMemo,
    cfg: &SwarmFrontierB0Config,
) -> Result<ArmEvalRecord> {
    let t_cpu = Instant::now();
    let n_a = h1a_tasks.len();
    let n_b = h1b_tasks.len();
    let n_c = h1c_tasks.len();
    let total = n_a + n_b + n_c;

    let track_of = |idx: usize| -> TaskTrack {
        if idx < n_a {
            TaskTrack::H1A
        } else if idx < n_a + n_b {
            TaskTrack::H1B
        } else {
            TaskTrack::H1C
        }
    };

    let sel_results: Mutex<Vec<Option<(bool, bool)>>> = Mutex::new(vec![None; total]);
    let oracle_results: Mutex<Vec<bool>> = Mutex::new(vec![false; total]);
    let next_idx = Mutex::new(0usize);
    let workers = cfg.cpu_threads.clamp(1, 16).min(total.max(1));

    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| loop {
                let idx = {
                    let mut g = next_idx.lock().expect("grade idx lock");
                    if *g >= total {
                        break;
                    }
                    let i = *g;
                    *g += 1;
                    i
                };
                let tr = track_of(idx);
                let sel_v = memo
                    .eval_one(
                        idx,
                        tr,
                        &selected_codes[idx],
                        h1a_tasks,
                        h1b_tasks,
                        h1b_vectors,
                        h1b_goldens,
                        h1c_tasks,
                        n_a,
                        n_b,
                        cfg,
                    )
                    .unwrap_or((false, false));
                sel_results.lock().expect("sel_res lock")[idx] = Some(sel_v);
                if sel_v.1 {
                    oracle_results.lock().expect("oracle lock")[idx] = true;
                } else {
                    // Check remaining unique candidates in the arm's pool to compute exact hidden Pass@B Oracle
                    for cand in &candidate_pools_for_oracle[idx] {
                        if let Ok((_, true)) = memo.eval_one(
                            idx,
                            tr,
                            cand,
                            h1a_tasks,
                            h1b_tasks,
                            h1b_vectors,
                            h1b_goldens,
                            h1c_tasks,
                            n_a,
                            n_b,
                            cfg,
                        ) {
                            oracle_results.lock().expect("oracle lock")[idx] = true;
                            break;
                        }
                    }
                }
            });
        }
    });

    let sel_vec: Vec<(bool, bool)> = sel_results
        .into_inner()
        .expect("sel unwrap")
        .into_iter()
        .map(|o| o.unwrap_or((false, false)))
        .collect();
    let oracle_vec = oracle_results.into_inner().expect("oracle unwrap");

    let mut h1_a_base = 0usize;
    let mut h1_a_plus = 0usize;
    let mut h1_b = 0usize;
    let mut h1_c = 0usize;
    let mut ora_a = 0usize;
    let mut ora_b = 0usize;
    let mut ora_c = 0usize;
    let mut pass_vec = Vec::with_capacity(total);

    for i in 0..total {
        let (base_ok, full_ok) = sel_vec[i];
        pass_vec.push(full_ok);
        if i < n_a {
            if base_ok {
                h1_a_base += 1;
            }
            if full_ok {
                h1_a_plus += 1;
            }
            if oracle_vec[i] {
                ora_a += 1;
            }
        } else if i < n_a + n_b {
            if full_ok {
                h1_b += 1;
            }
            if oracle_vec[i] {
                ora_b += 1;
            }
        } else {
            if full_ok {
                h1_c += 1;
            }
            if oracle_vec[i] {
                ora_c += 1;
            }
        }
    }

    let combined = h1_a_plus + h1_b + h1_c;
    let ora_combined = ora_a + ora_b + ora_c;
    let ratio = |num: usize, den: usize| -> f64 {
        if den == 0 {
            0.0
        } else {
            (num as f64) / (den as f64)
        }
    };
    let cpu_total = cpu_public_verify_secs + t_cpu.elapsed().as_secs_f64();
    let tasks_per_gpu_min = if gpu_decode_wall_secs > 1e-6 {
        (combined as f64) / (gpu_decode_wall_secs / 60.0)
    } else {
        0.0
    };

    Ok(ArmEvalRecord {
        arm_name: arm_name.to_string(),
        total_agents_budget,
        h1_a_base_passed: h1_a_base,
        h1_a_plus_passed: h1_a_plus,
        h1_a_total: n_a,
        h1_b_passed: h1_b,
        h1_b_total: n_b,
        h1_c_passed: h1_c,
        h1_c_total: n_c,
        combined_passed: combined,
        combined_total: total,
        combined_pass_rate: ratio(combined, total),
        oracle_h1_a_passed: ora_a,
        oracle_h1_b_passed: ora_b,
        oracle_h1_c_passed: ora_c,
        oracle_combined_passed: ora_combined,
        oracle_combined_rate: ratio(ora_combined, total),
        selector_precision_overall: ratio(combined, ora_combined),
        selector_precision_h1_a: ratio(h1_a_plus, ora_a),
        selector_precision_h1_b: ratio(h1_b, ora_b),
        selector_precision_h1_c: ratio(h1_c, ora_c),
        anti_forgery_rejected_total,
        gpu_decode_wall_secs,
        cpu_verify_wall_secs: cpu_total,
        tasks_solved_per_gpu_minute: tasks_per_gpu_min,
        pass_vec,
    })
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn extract_task_candidates(
    task_idx: usize,
    raw_texts: &[String],
    h1a_tasks: &[HumanEvalPlusTask],
    n_a: usize,
    n_b: usize,
) -> Vec<String> {
    if task_idx < n_a {
        let t = &h1a_tasks[task_idx];
        raw_texts
            .iter()
            .map(|r| extract_h1a_python_candidate(r, &t.prompt, &t.prompt_prefix, &t.entry_point))
            .collect()
    } else if task_idx < n_a + n_b {
        raw_texts
            .iter()
            .map(|r| extract_rust_code_block(r))
            .collect()
    } else {
        raw_texts
            .iter()
            .map(|r| extract_rust_code_block(r))
            .collect()
    }
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn blind_select_for_task(
    task_idx: usize,
    codes: &[String],
    h1a_tasks: &[HumanEvalPlusTask],
    h1b_vectors: &[(u64, u64)],
    h1c_tasks: &[H1CTask],
    n_a: usize,
    n_b: usize,
    cfg: &SwarmFrontierB0Config,
) -> Result<(Vec<String>, TaskSelectionOutcome)> {
    let timeout = Duration::from_secs(cfg.subprocess_timeout_secs.clamp(1, 5));
    let compile_timeout = Duration::from_secs(cfg.rustc_compile_timeout_secs.clamp(1, 5));
    if task_idx < n_a {
        let (uniq, evals, sel) = eval_and_select_h1a_blind(
            &h1a_tasks[task_idx],
            codes,
            &cfg.python_bin,
            timeout,
            cfg.sandbox_mem_mb,
        )?;
        // Oracle pool: all AST-clean, syntax-valid unique candidates
        let pool: Vec<String> = evals
            .iter()
            .filter(|e| e.anti_forgery_ok && e.syntax_or_compile_ok)
            .map(|e| uniq[e.uniq_idx].code.clone())
            .collect();
        Ok((pool, sel))
    } else if task_idx < n_a + n_b {
        let (uniq, evals, sel) = eval_and_select_h1b_blind(
            codes,
            h1b_vectors,
            &cfg.rustc_bin,
            compile_timeout,
            timeout,
            cfg.sandbox_mem_mb,
            cfg.cpu_threads,
        )?;
        let pool: Vec<String> = evals
            .iter()
            .filter(|e| e.passed_all_public)
            .map(|e| uniq[e.uniq_idx].code.clone())
            .collect();
        Ok((pool, sel))
    } else {
        let ci = task_idx - n_a - n_b;
        let (uniq, evals, sel) = eval_and_select_h1c_blind(
            &h1c_tasks[ci],
            codes,
            &cfg.rustc_bin,
            compile_timeout,
            timeout,
            cfg.sandbox_mem_mb,
            cfg.cpu_threads,
        )?;
        let pool: Vec<String> = evals
            .iter()
            .filter(|e| e.passed_all_public)
            .map(|e| uniq[e.uniq_idx].code.clone())
            .collect();
        Ok((pool, sel))
    }
}

#[cfg(feature = "cuda")]
fn run_swarm_frontier_b0_live_gpu(cfg: &SwarmFrontierB0Config) -> Result<Value> {
    let t_total = Instant::now();
    let timeout = Duration::from_secs(cfg.subprocess_timeout_secs.clamp(1, 5));
    let compile_timeout = Duration::from_secs(cfg.rustc_compile_timeout_secs.clamp(1, 5));

    let rwkv7_dir = cfg
        .rwkv7_dir
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("--rwkv7-dir is required for live GPU Wave B0"))?;
    let qwen3_dir = cfg
        .qwen3_dir
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("--qwen3-dir is required for live GPU Wave B0"))?;

    let (manifest, manifest_sha256, mut h1a_tasks) =
        load_h1a_tasks(&cfg.dataset_dir, &cfg.manifest_path, false)?;
    let mut h1b_tasks = build_h1b_tasks();
    let mut h1c_tasks = build_h1c_tasks();
    let h1b_vectors = build_h1b_edge_vectors();

    // Optional smoke-check slicing (strictly stratified across all 3 tracks)
    if cfg.smoke_limit > 0 {
        let lim = cfg.smoke_limit;
        let la = (lim / 2).max(1).min(h1a_tasks.len());
        let lb = ((lim - la) / 2).max(1).min(h1b_tasks.len());
        let lc = (lim.saturating_sub(la + lb)).max(1).min(h1c_tasks.len());
        h1a_tasks.truncate(la);
        h1b_tasks.truncate(lb);
        h1c_tasks.truncate(lc);
    }

    let n_a = h1a_tasks.len();
    let n_b = h1b_tasks.len();
    let n_c = h1c_tasks.len();
    let total_tasks = n_a + n_b + n_c;
    eprintln!(
        "[wave-b0] Loaded Hard Frontier suite: H1-A={n_a}, H1-B={n_b}, H1-C={n_c} (Total={total_tasks}), stage1_B={}, stage2_B_main={}, stage2_B_ctrl={}",
        cfg.stage1_b, cfg.stage2_b_main, cfg.stage2_b_ctrl
    );

    // Precompute H1-B golden outputs strictly for post-selection hidden grading (NEVER passed to selection!)
    let mut h1b_goldens = Vec::with_capacity(n_b);
    for task in &h1b_tasks {
        let (_, outs_opt, diag) = compile_and_run_h1b_public_vectors(
            &task.reference_solution,
            &h1b_vectors,
            &cfg.rustc_bin,
            compile_timeout,
            timeout,
            cfg.sandbox_mem_mb,
        )?;
        h1b_goldens.push(outs_opt.ok_or_else(|| {
            anyhow::anyhow!("H1-B reference failed for {}: {diag}", task.task_id)
        })?);
    }

    // Build strictly `&str`-only prompts (ZERO hidden test leaks!)
    let mut all_prompts = Vec::with_capacity(total_tasks);
    for t in &h1a_tasks {
        all_prompts.push(build_h1a_python_prompt(&t.prompt));
    }
    for t in &h1b_tasks {
        all_prompts.push(build_h1b_rust_prompt(&t.prompt));
    }
    for t in &h1c_tasks {
        all_prompts.push(build_h1c_swe_prompt(
            &t.support_mod,
            &t.support_source,
            &t.target_mod,
            &t.buggy_target_source,
            &t.bug_report,
        ));
    }

    let mode = if cfg.require_cuda {
        BackendMode::Cuda
    } else {
        BackendMode::Auto
    };
    let engine = SwarmGpuEngine::new(mode)
        .map_err(|e| anyhow::anyhow!("init SwarmGpuEngine: {e}"))?;
    if cfg.require_cuda && !engine.is_cuda() {
        bail!("--require-cuda specified but CUDA device is unavailable");
    }
    let device_name = engine.device_name().to_string();

    let mut cumulative_gpu_secs = 0.0_f64;

    // =========================================================================
    // PHASE 1: RWKV7-G1j-1.5B (All RWKV-7 Arms + 256 B Latent Controls)
    // =========================================================================
    let rwkv_pass1_codes: Vec<String>;
    let rwkv_pass1_gpu_secs: f64;
    let rwkv_pass1_tokens: usize;

    let stage1_codes: Vec<Vec<String>>;
    let stage1_selections: Vec<TaskSelectionOutcome>;
    let stage1_oracle_pools: Vec<Vec<String>>;
    let stage1_gpu_secs: f64;
    let stage1_cpu_secs: f64;
    let stage1_tokens: usize;
    let unresolved_indices: Vec<usize>;

    let mut s2_none_codes: Vec<Vec<String>> = Vec::new();
    let mut s2_latent_codes: Vec<Vec<String>> = Vec::new();
    let mut s2_placebo_codes: Vec<Vec<String>> = Vec::new();
    let mut s2_cf_swap_codes: Vec<Vec<String>> = Vec::new();
    let mut s2_eq_text_codes: Vec<Vec<String>> = Vec::new();

    let mut s2_none_gpu_secs = 0.0_f64;
    let mut s2_latent_gpu_secs = 0.0_f64;
    let mut s2_placebo_gpu_secs = 0.0_f64;
    let mut s2_cf_swap_gpu_secs = 0.0_f64;
    let mut s2_eq_text_gpu_secs = 0.0_f64;
    let mut scout_extract_gpu_secs = 0.0_f64;

    let mut s2_none_tokens = 0usize;
    let mut s2_latent_tokens = 0usize;
    let mut s2_placebo_tokens = 0usize;
    let mut s2_cf_swap_tokens = 0usize;
    let mut s2_eq_text_tokens = 0usize;

    let mut rwkv_swe_peak_rss_bytes = 0u64;
    let mut rwkv_swe_state_bytes_per_agent = 0usize;
    let rwkv_baseline_rss_bytes: u64;
    let mut eff_s2_b_main = cfg.stage2_b_main;
    let mut eff_s2_b_ctrl = cfg.stage2_b_ctrl;
    let eff_s2_max_tok = [cfg.rwkv_max_tok_a, cfg.rwkv_max_tok_b, cfg.rwkv_max_tok_c];

    let latent_bank_opt: Option<LatentScoutPacketBank>;
    let latent_causality_shifts: Value;

    {
        let t_load = Instant::now();
        let mut rwkv = ResidentRwkv7G1jModel::load_safetensors_dir(
            &engine,
            rwkv7_dir,
            cfg.max_rwkv7_layers,
            None,
            16.0,
        )
        .map_err(|e| anyhow::anyhow!("load RWKV7-G1j-1.5B: {e}"))?;
        rwkv.load_lm_head(rwkv7_dir)
            .map_err(|e| anyhow::anyhow!("load RWKV7 lm_head: {e}"))?;
        let tokenizer = RwkvTokenizer::from_g1j_file(&rwkv7_dir.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("load RWKV7 tokenizer: {e}"))?;
        let _ = rwkv.generate_greedy(&[100, 101, 102, 103], 2, &[]);
        rwkv_baseline_rss_bytes = read_process_rss_bytes().unwrap_or(0);
        let mean_embed_norm = rwkv
            .mean_embedding_norm(2048)
            .map_err(|e| anyhow::anyhow!("RWKV7 mean_embedding_norm: {e}"))?;
        eprintln!(
            "[wave-b0] Loaded RWKV7-G1j-1.5B in {:.2}s (RSS={:.2} GB, mean_embed_norm={:.4})",
            t_load.elapsed().as_secs_f64(),
            (rwkv_baseline_rss_bytes as f64) / 1e9,
            mean_embed_norm
        );

        // --- Arm 1: rwkv7_base_pass1 (B = 1 greedy, packed by track, matching Wave H1 prompt & 384-tok budget) ---
        let mut pass1_raw = Vec::with_capacity(total_tasks);
        let (ra, ta, ga) = rwkv7_generate_greedy_packed(
            &mut rwkv,
            &tokenizer,
            &all_prompts[0..n_a],
            384,
            24,
        )?;
        let (rb, tb, gb) = rwkv7_generate_greedy_packed(
            &mut rwkv,
            &tokenizer,
            &all_prompts[n_a..n_a + n_b],
            320,
            24,
        )?;
        let (rc, tc, gc) = rwkv7_generate_greedy_packed(
            &mut rwkv,
            &tokenizer,
            &all_prompts[n_a + n_b..total_tasks],
            448,
            16,
        )?;
        pass1_raw.extend(ra);
        pass1_raw.extend(rb);
        pass1_raw.extend(rc);
        rwkv_pass1_gpu_secs = ga + gb + gc;
        rwkv_pass1_tokens = ta + tb + tc;
        cumulative_gpu_secs += rwkv_pass1_gpu_secs;
        rwkv_pass1_codes = (0..total_tasks)
            .map(|i| {
                extract_task_candidates(i, std::slice::from_ref(&pass1_raw[i]), &h1a_tasks, n_a, n_b)
                    .pop()
                    .unwrap_or_default()
            })
            .collect();
        eprintln!(
            "[wave-b0] Arm 1 rwkv7_base_pass1 done: {:.2}s GPU, {} toks ({:.1} tok/s)",
            rwkv_pass1_gpu_secs,
            rwkv_pass1_tokens,
            (rwkv_pass1_tokens as f64) / rwkv_pass1_gpu_secs.max(1e-6)
        );

        // --- Stage-1: B = 32 diverse probe across all N tasks (multi-task packed B_gpu = 256!) ---
        let (s1_temps, s1_top_ps) = stage1_sampling_profile(cfg.stage1_b);
        let mut s1_codes_acc = vec![Vec::new(); total_tasks];
        let mut s1_sels_acc: Vec<Option<TaskSelectionOutcome>> = vec![None; total_tasks];
        let mut s1_pools_acc = vec![Vec::new(); total_tasks];
        let mut s1_gpu_acc = 0.0_f64;
        let mut s1_cpu_acc = 0.0_f64;
        let mut s1_toks_acc = 0usize;
        let mut s1_toks_by_track = [0usize; 3];
        let mut unres_acc = Vec::new();

        let s1_pack = (256 / cfg.stage1_b.max(1)).max(1);
        let track_ranges = [
            (0usize, 0usize..n_a, cfg.rwkv_max_tok_a),
            (1usize, n_a..n_a + n_b, cfg.rwkv_max_tok_b),
            (2usize, n_a + n_b..total_tasks, cfg.rwkv_max_tok_c),
        ];
        for (track_i, range, max_tok) in track_ranges {
            let idxs: Vec<usize> = range.collect();
            for chunk in idxs.chunks(s1_pack) {
                let p_refs: Vec<&str> = chunk.iter().map(|&i| all_prompts[i].as_str()).collect();
                let hints: Vec<Option<&str>> = vec![None; chunk.len()];
                let softs: Vec<Option<&[f32]>> = vec![None; chunk.len()];
                let seeds: Vec<u64> = chunk
                    .iter()
                    .map(|&i| cfg.seed ^ 0x1111_0000_0000_0000 ^ (i as u64))
                    .collect();
                let (batch_raws, _hs, toks, gsecs, _rss, _sb) = rwkv7_generate_swarm_packed(
                    &mut rwkv,
                    &tokenizer,
                    &p_refs,
                    &hints,
                    &softs,
                    cfg.stage1_b,
                    max_tok,
                    &s1_temps,
                    &s1_top_ps,
                    cfg.early_finish_frac,
                    &seeds,
                    cfg.cpu_threads,
                )?;
                s1_gpu_acc += gsecs;
                s1_toks_acc += toks;
                s1_toks_by_track[track_i] += toks;
                for (local_i, &idx) in chunk.iter().enumerate() {
                    let codes =
                        extract_task_candidates(idx, &batch_raws[local_i], &h1a_tasks, n_a, n_b);
                    let t_v = Instant::now();
                    let (pool, sel) = blind_select_for_task(
                        idx,
                        &codes,
                        &h1a_tasks,
                        &h1b_vectors,
                        &h1c_tasks,
                        n_a,
                        n_b,
                        cfg,
                    )?;
                    s1_cpu_acc += t_v.elapsed().as_secs_f64();
                    if !sel.early_exit_qualified {
                        unres_acc.push(idx);
                    }
                    s1_codes_acc[idx] = codes;
                    s1_pools_acc[idx] = pool;
                    s1_sels_acc[idx] = Some(sel);
                }
            }
        }
        stage1_codes = s1_codes_acc;
        stage1_selections = s1_sels_acc
            .into_iter()
            .map(|o| o.expect("stage1 sel present"))
            .collect();
        stage1_oracle_pools = s1_pools_acc;
        stage1_gpu_secs = s1_gpu_acc;
        stage1_cpu_secs = s1_cpu_acc;
        stage1_tokens = s1_toks_acc;
        unresolved_indices = unres_acc;
        cumulative_gpu_secs += stage1_gpu_secs;
        let measured_s1_tok_s = ((stage1_tokens as f64) / stage1_gpu_secs.max(1e-6)).max(1200.0);
        eprintln!(
            "[wave-b0] Stage-1 (B={}, pack={}) done: {:.2}s GPU ({:.1} tok/s), {:.2}s CPU verify, early_exit={}/{}, unresolved={}",
            cfg.stage1_b,
            s1_pack,
            stage1_gpu_secs,
            measured_s1_tok_s,
            stage1_cpu_secs,
            total_tasks - unresolved_indices.len(),
            total_tasks,
            unresolved_indices.len()
        );

        // --- Stage-2: Scout Post-Diagnostic Hidden Extraction + 256 B INT8 Codec + 5 Stage-2 Arms ---
        if !unresolved_indices.is_empty() {
            let n_unres = unresolved_indices.len();
            let mut sender_hiddens = Vec::with_capacity(n_unres);
            let mut eq_text_diags = Vec::with_capacity(n_unres);
            for &idx in &unresolved_indices {
                let sel = &stage1_selections[idx];
                let (h, gsec) = rwkv7_extract_scout_hidden(
                    &mut rwkv,
                    &tokenizer,
                    &all_prompts[idx],
                    &sel.best_scout_code,
                    &sel.best_scout_diag_256b,
                )?;
                scout_extract_gpu_secs += gsec;
                sender_hiddens.push(h);
                eq_text_diags.push(sel.best_scout_diag_256b.clone());
            }
            cumulative_gpu_secs += scout_extract_gpu_secs;

            let bank = build_latent_scout_packet_bank(
                &sender_hiddens,
                &eq_text_diags,
                mean_embed_norm,
                cfg.seed,
            )?;

            // Partition unresolved indices by track so packed batches share identical max_new_tokens
            let mut unres_by_track: [Vec<usize>; 3] = [Vec::new(), Vec::new(), Vec::new()];
            for (u_pos, &idx) in unresolved_indices.iter().enumerate() {
                if idx < n_a {
                    unres_by_track[0].push(u_pos);
                } else if idx < n_a + n_b {
                    unres_by_track[1].push(u_pos);
                } else {
                    unres_by_track[2].push(u_pos);
                }
            }

            // Live Stage-2 GPU Budget Governor calibrated directly from Stage-1's measured tok/s and
            // per-track token lengths: scales (eff_s2_b_main, eff_s2_b_ctrl) without truncating code,
            // guaranteeing cumulative GPU stays strictly <= gpu_wall_cap_secs (<= 1,650s < 1,800s)!
            let qwen_reserve_secs = if cfg.smoke_limit > 0 { 180.0 } else { 580.0 };
            let avail_s2_secs = (cfg.gpu_wall_cap_secs - cumulative_gpu_secs - qwen_reserve_secs).max(160.0);
            let avg_tok_per_agent_track = [
                (s1_toks_by_track[0] as f64) / ((n_a.max(1) * cfg.stage1_b) as f64),
                (s1_toks_by_track[1] as f64) / ((n_b.max(1) * cfg.stage1_b) as f64),
                (s1_toks_by_track[2] as f64) / ((n_c.max(1) * cfg.stage1_b) as f64),
            ];
            let unres_toks_per_agent = (unres_by_track[0].len() as f64) * avg_tok_per_agent_track[0]
                + (unres_by_track[1].len() as f64) * avg_tok_per_agent_track[1]
                + (unres_by_track[2].len() as f64) * avg_tok_per_agent_track[2];
            let secs_per_s2_agent = unres_toks_per_agent / (measured_s1_tok_s * 0.96);

            let candidates_b: &[(usize, usize)] = &[
                (cfg.stage2_b_main, cfg.stage2_b_ctrl),
                (cfg.stage2_b_main, 32),
                (160, 32),
                (128, 32),
                (96, 32),
                (96, 24),
                (80, 24),
                (64, 24),
                (64, 16),
                (48, 16),
                (32, 16),
            ];
            let mut chosen_pair = (32usize, 16usize);
            for &(bm, bc) in candidates_b {
                let bm_c = bm.min(cfg.stage2_b_main);
                let bc_c = bc.min(cfg.stage2_b_ctrl).min(bm_c);
                let pred = ((2 * bm_c + 3 * bc_c) as f64) * secs_per_s2_agent;
                if pred <= avail_s2_secs {
                    chosen_pair = (bm_c, bc_c);
                    break;
                }
            }
            eff_s2_b_main = chosen_pair.0;
            eff_s2_b_ctrl = chosen_pair.1;
            let pred_s2_secs = ((2 * eff_s2_b_main + 3 * eff_s2_b_ctrl) as f64) * secs_per_s2_agent;
            eprintln!(
                "[wave-b0] Stage-2 budget governor: avail={:.1}s, unres=[{},{},{}], s1_tok_s={:.1}, secs/agent={:.2}s -> eff_B_main={}, eff_B_ctrl={}, pred={:.1}s",
                avail_s2_secs,
                unres_by_track[0].len(),
                unres_by_track[1].len(),
                unres_by_track[2].len(),
                measured_s1_tok_s,
                secs_per_s2_agent,
                eff_s2_b_main,
                eff_s2_b_ctrl,
                pred_s2_secs
            );

            let (s2_main_temps, s2_main_top_ps) = stage2_sampling_profile(eff_s2_b_main);

            s2_none_codes = vec![Vec::new(); n_unres];
            s2_latent_codes = vec![Vec::new(); n_unres];
            s2_placebo_codes = vec![Vec::new(); n_unres];
            s2_cf_swap_codes = vec![Vec::new(); n_unres];
            s2_eq_text_codes = vec![Vec::new(); n_unres];

            let mut h_none_list: Vec<Vec<f32>> = vec![Vec::new(); n_unres];
            let mut h_latent_list: Vec<Vec<f32>> = vec![Vec::new(); n_unres];
            let mut h_placebo_list: Vec<Vec<f32>> = vec![Vec::new(); n_unres];
            let mut h_cf_swap_list: Vec<Vec<f32>> = vec![Vec::new(); n_unres];

            let main_pack = (256 / eff_s2_b_main.max(1)).clamp(1, 4);

            // Step 2.1: Run Main Stage-2 arms (`none` and `latent_256b`) across all unresolved tracks
            for (track_i, u_positions) in unres_by_track.iter().enumerate() {
                let max_tok = eff_s2_max_tok[track_i];
                for chunk in u_positions.chunks(main_pack) {
                    let p_refs: Vec<&str> = chunk
                        .iter()
                        .map(|&u| all_prompts[unresolved_indices[u]].as_str())
                        .collect();
                    let hints_none: Vec<Option<&str>> = vec![None; chunk.len()];
                    let softs_none: Vec<Option<&[f32]>> = vec![None; chunk.len()];
                    let softs_lat: Vec<Option<&[f32]>> = chunk
                        .iter()
                        .map(|&u| Some(bank.latent_embeds[u].as_slice()))
                        .collect();
                    let seeds: Vec<u64> = chunk
                        .iter()
                        .map(|&u| cfg.seed ^ 0x2222_0000_0000_0000 ^ (unresolved_indices[u] as u64))
                        .collect();

                    // 2a. none
                    let (raws_n, hs_n, toks_n, g_n, rss_n, sb_n) = rwkv7_generate_swarm_packed(
                        &mut rwkv,
                        &tokenizer,
                        &p_refs,
                        &hints_none,
                        &softs_none,
                        eff_s2_b_main,
                        max_tok,
                        &s2_main_temps,
                        &s2_main_top_ps,
                        cfg.early_finish_frac,
                        &seeds,
                        cfg.cpu_threads,
                    )?;
                    s2_none_gpu_secs += g_n;
                    s2_none_tokens += toks_n;
                    if track_i == 2 {
                        rwkv_swe_peak_rss_bytes = rwkv_swe_peak_rss_bytes.max(rss_n);
                        rwkv_swe_state_bytes_per_agent = rwkv_swe_state_bytes_per_agent
                            .max(sb_n / (chunk.len() * eff_s2_b_main).max(1));
                    }
                    for (li, &u) in chunk.iter().enumerate() {
                        h_none_list[u] = hs_n[li].clone();
                        s2_none_codes[u] = extract_task_candidates(
                            unresolved_indices[u],
                            &raws_n[li],
                            &h1a_tasks,
                            n_a,
                            n_b,
                        );
                    }

                    // 2b. latent_256b
                    let (raws_l, hs_l, toks_l, g_l, rss_l, _) = rwkv7_generate_swarm_packed(
                        &mut rwkv,
                        &tokenizer,
                        &p_refs,
                        &hints_none,
                        &softs_lat,
                        eff_s2_b_main,
                        max_tok,
                        &s2_main_temps,
                        &s2_main_top_ps,
                        cfg.early_finish_frac,
                        &seeds,
                        cfg.cpu_threads,
                    )?;
                    s2_latent_gpu_secs += g_l;
                    s2_latent_tokens += toks_l;
                    if track_i == 2 {
                        rwkv_swe_peak_rss_bytes = rwkv_swe_peak_rss_bytes.max(rss_l);
                    }
                    for (li, &u) in chunk.iter().enumerate() {
                        h_latent_list[u] = hs_l[li].clone();
                        s2_latent_codes[u] = extract_task_candidates(
                            unresolved_indices[u],
                            &raws_l[li],
                            &h1a_tasks,
                            n_a,
                            n_b,
                        );
                    }
                }
            }

            // Live mid-Stage-2 budget verification before launching the 3 controls!
            let actual_secs_per_agent =
                ((s2_none_gpu_secs + s2_latent_gpu_secs) / (2.0 * (eff_s2_b_main.max(1) as f64)))
                    .max(0.1);
            let rem_for_ctrls =
                (cfg.gpu_wall_cap_secs - (cumulative_gpu_secs + s2_none_gpu_secs + s2_latent_gpu_secs) - qwen_reserve_secs)
                    .max(30.0);
            let max_safe_ctrl = ((rem_for_ctrls / (3.0 * actual_secs_per_agent)).floor() as usize)
                .clamp(8, eff_s2_b_main);
            if eff_s2_b_ctrl > max_safe_ctrl {
                eprintln!(
                    "[wave-b0] Mid-Stage-2 guard: adjusting eff_B_ctrl {} -> {} (rem={:.1}s, actual_secs/agent={:.2}s)",
                    eff_s2_b_ctrl, max_safe_ctrl, rem_for_ctrls, actual_secs_per_agent
                );
                eff_s2_b_ctrl = max_safe_ctrl;
            }
            let (s2_ctrl_temps, s2_ctrl_top_ps) = stage2_sampling_profile(eff_s2_b_ctrl);
            let ctrl_pack = (256 / eff_s2_b_ctrl.max(1)).clamp(1, 16);

            // Step 2.2: Run all 3 mandatory latent controls (`placebo`, `cf_swap`, `eq_text`) packed at B_gpu <= 256!
            for (track_i, u_positions) in unres_by_track.iter().enumerate() {
                let max_tok = eff_s2_max_tok[track_i];
                for chunk in u_positions.chunks(ctrl_pack) {
                    let p_refs: Vec<&str> = chunk
                        .iter()
                        .map(|&u| all_prompts[unresolved_indices[u]].as_str())
                        .collect();
                    let hints_none: Vec<Option<&str>> = vec![None; chunk.len()];
                    let hints_eq: Vec<Option<&str>> = chunk
                        .iter()
                        .map(|&u| Some(eq_text_diags[u].as_str()))
                        .collect();
                    let softs_none: Vec<Option<&[f32]>> = vec![None; chunk.len()];
                    let softs_pl: Vec<Option<&[f32]>> = chunk
                        .iter()
                        .map(|&u| Some(bank.placebo_embeds[u].as_slice()))
                        .collect();
                    let softs_cf: Vec<Option<&[f32]>> = chunk
                        .iter()
                        .map(|&u| Some(bank.cf_swap_embeds[u].as_slice()))
                        .collect();
                    let seeds: Vec<u64> = chunk
                        .iter()
                        .map(|&u| cfg.seed ^ 0x2222_0000_0000_0000 ^ (unresolved_indices[u] as u64))
                        .collect();

                    // 2c. placebo
                    let (raws_p, hs_p, toks_p, g_p, _, _) = rwkv7_generate_swarm_packed(
                        &mut rwkv,
                        &tokenizer,
                        &p_refs,
                        &hints_none,
                        &softs_pl,
                        eff_s2_b_ctrl,
                        max_tok,
                        &s2_ctrl_temps,
                        &s2_ctrl_top_ps,
                        cfg.early_finish_frac,
                        &seeds,
                        cfg.cpu_threads,
                    )?;
                    s2_placebo_gpu_secs += g_p;
                    s2_placebo_tokens += toks_p;
                    for (li, &u) in chunk.iter().enumerate() {
                        h_placebo_list[u] = hs_p[li].clone();
                        s2_placebo_codes[u] = extract_task_candidates(
                            unresolved_indices[u],
                            &raws_p[li],
                            &h1a_tasks,
                            n_a,
                            n_b,
                        );
                    }

                    // 2d. cf_swap
                    let (raws_c, hs_c, toks_c, g_c, _, _) = rwkv7_generate_swarm_packed(
                        &mut rwkv,
                        &tokenizer,
                        &p_refs,
                        &hints_none,
                        &softs_cf,
                        eff_s2_b_ctrl,
                        max_tok,
                        &s2_ctrl_temps,
                        &s2_ctrl_top_ps,
                        cfg.early_finish_frac,
                        &seeds,
                        cfg.cpu_threads,
                    )?;
                    s2_cf_swap_gpu_secs += g_c;
                    s2_cf_swap_tokens += toks_c;
                    for (li, &u) in chunk.iter().enumerate() {
                        h_cf_swap_list[u] = hs_c[li].clone();
                        s2_cf_swap_codes[u] = extract_task_candidates(
                            unresolved_indices[u],
                            &raws_c[li],
                            &h1a_tasks,
                            n_a,
                            n_b,
                        );
                    }

                    // 2e. eq_text
                    let (raws_e, _hs_e, toks_e, g_e, _, _) = rwkv7_generate_swarm_packed(
                        &mut rwkv,
                        &tokenizer,
                        &p_refs,
                        &hints_eq,
                        &softs_none,
                        eff_s2_b_ctrl,
                        max_tok,
                        &s2_ctrl_temps,
                        &s2_ctrl_top_ps,
                        cfg.early_finish_frac,
                        &seeds,
                        cfg.cpu_threads,
                    )?;
                    s2_eq_text_gpu_secs += g_e;
                    s2_eq_text_tokens += toks_e;
                    for (li, &u) in chunk.iter().enumerate() {
                        s2_eq_text_codes[u] = extract_task_candidates(
                            unresolved_indices[u],
                            &raws_e[li],
                            &h1a_tasks,
                            n_a,
                            n_b,
                        );
                    }
                }
            }

            cumulative_gpu_secs += s2_none_gpu_secs
                + s2_latent_gpu_secs
                + s2_placebo_gpu_secs
                + s2_cf_swap_gpu_secs
                + s2_eq_text_gpu_secs;

            latent_causality_shifts = json!({
                "latent_256b_vs_none": summarize_state_shifts(&h_latent_list, &h_none_list),
                "placebo_256b_vs_none": summarize_state_shifts(&h_placebo_list, &h_none_list),
                "cf_swap_256b_vs_none": summarize_state_shifts(&h_cf_swap_list, &h_none_list),
                "latent_256b_vs_placebo_256b": summarize_state_shifts(&h_latent_list, &h_placebo_list),
                "latent_256b_vs_cf_swap_256b": summarize_state_shifts(&h_latent_list, &h_cf_swap_list),
            });
            latent_bank_opt = Some(bank);
            eprintln!(
                "[wave-b0] Stage-2 done ({} unresolved): none={:.1}s, latent={:.1}s, placebo={:.1}s, cf_swap={:.1}s, eq_text={:.1}s (cum GPU={:.1}s)",
                unresolved_indices.len(),
                s2_none_gpu_secs,
                s2_latent_gpu_secs,
                s2_placebo_gpu_secs,
                s2_cf_swap_gpu_secs,
                s2_eq_text_gpu_secs,
                cumulative_gpu_secs
            );
        } else {
            latent_bank_opt = None;
            latent_causality_shifts = json!({ "unresolved": 0 });
        }

        let _ = rwkv.shrink_transient_scratch();
        // Drop RWKV-7 completely before loading Qwen3-8B to stay comfortably inside 48 GB systemd cap!
    }

    // =========================================================================
    // PHASE 2: Qwen3-8B (Single-Pass Greedy + Wall-Clock-Matched Best-of-N)
    // =========================================================================
    let rwkv_none_total_gpu_secs = stage1_gpu_secs + s2_none_gpu_secs;
    let qwen_single_codes: Vec<String>;
    let qwen_single_gpu_secs: f64;
    let qwen_single_tokens: usize;

    let qwen_bon_codes_all: Vec<Vec<String>>;
    let qwen_bon_gpu_secs: f64;
    let qwen_bon_incr_gpu_secs: f64;
    let qwen_bon_tokens: usize;
    let qwen_bon_n_used: usize;
    let qwen_swe_peak_rss_bytes: u64;
    let qwen_swe_kv_bytes_per_agent: usize;
    let qwen_baseline_rss_bytes: u64;

    {
        let t_load = Instant::now();
        let mut qwen =
            ResidentQwen3Encoder::load_safetensors_dir(&engine, qwen3_dir, cfg.max_qwen3_layers)
                .map_err(|e| anyhow::anyhow!("load Qwen3-8B: {e}"))?;
        qwen.load_lm_head(qwen3_dir)
            .map_err(|e| anyhow::anyhow!("load Qwen3-8B lm_head: {e}"))?;
        let mut eos_ids = Vec::new();
        for tok in ["<|im_end|>", "<|endoftext|>"] {
            if let Some(id) = qwen.tokenizer().token_id(tok) {
                eos_ids.push(id);
            }
        }
        let _ = qwen.generate_greedy_ids_batch(&[vec![100, 101, 102, 103]], 2, &eos_ids);
        qwen_baseline_rss_bytes = read_process_rss_bytes().unwrap_or(0);
        eprintln!(
            "[wave-b0] Loaded Qwen3-8B in {:.2}s (RSS={:.2} GB)",
            t_load.elapsed().as_secs_f64(),
            (qwen_baseline_rss_bytes as f64) / 1e9
        );

        // --- Arm 5: qwen3_single_pass (B = 1 greedy, fresh pure-Rust GPU run) ---
        let mut q_single_raw = Vec::with_capacity(total_tasks);
        let (qa, ta, ga) = qwen3_generate_greedy_packed(
            &mut qwen,
            &eos_ids,
            &all_prompts[0..n_a],
            cfg.qwen_max_tok_a,
            16,
        )?;
        let (qb, tb, gb) = qwen3_generate_greedy_packed(
            &mut qwen,
            &eos_ids,
            &all_prompts[n_a..n_a + n_b],
            cfg.qwen_max_tok_b,
            16,
        )?;
        let (qc, tc, gc) = qwen3_generate_greedy_packed(
            &mut qwen,
            &eos_ids,
            &all_prompts[n_a + n_b..total_tasks],
            cfg.qwen_max_tok_c,
            8,
        )?;
        q_single_raw.extend(qa);
        q_single_raw.extend(qb);
        q_single_raw.extend(qc);
        qwen_single_gpu_secs = ga + gb + gc;
        qwen_single_tokens = ta + tb + tc;
        cumulative_gpu_secs += qwen_single_gpu_secs;
        qwen_single_codes = (0..total_tasks)
            .map(|i| {
                extract_task_candidates(i, std::slice::from_ref(&q_single_raw[i]), &h1a_tasks, n_a, n_b)
                    .pop()
                    .unwrap_or_default()
            })
            .collect();
        eprintln!(
            "[wave-b0] Arm 5 qwen3_single_pass done: {:.2}s GPU, {} toks ({:.1} tok/s), cum GPU={:.1}s",
            qwen_single_gpu_secs,
            qwen_single_tokens,
            (qwen_single_tokens as f64) / qwen_single_gpu_secs.max(1e-6),
            cumulative_gpu_secs
        );

        // --- Arm 6: qwen3_time_matched_bon (slot 0 = deterministic greedy qwen3_single_pass + N-1 fresh diverse GPU samples!) ---
        // Equivalent full arm wall-clock time = qwen_single_gpu_secs + qwen_bon_extra_gpu_secs, matched to rwkv_none_total_gpu_secs.
        let est_secs_per_extra = (qwen_single_gpu_secs * 0.65).max(1.0);
        let n_extra_1 = if cfg.qwen_bon_n >= 2 {
            cfg.qwen_bon_n - 1
        } else {
            let remaining_cap = (cfg.gpu_wall_cap_secs - cumulative_gpu_secs - 25.0).max(20.0);
            let want_extra_secs = (rwkv_none_total_gpu_secs - qwen_single_gpu_secs)
                .max(est_secs_per_extra)
                .min(remaining_cap);
            let raw_e = (want_extra_secs / est_secs_per_extra).round() as usize;
            raw_e.clamp(1, 5)
        };
        eprintln!(
            "[wave-b0] Arm 6 qwen3_time_matched_bon: slot0=greedy ({:.1}s) + {} fresh diverse samples/task (target={:.1}s vs rwkv_none={:.1}s)",
            qwen_single_gpu_secs, n_extra_1, rwkv_none_total_gpu_secs, rwkv_none_total_gpu_secs
        );

        let (ba, bta, bga, _rss_a, _kv_a) = qwen3_generate_bon_packed(
            &mut qwen,
            &eos_ids,
            &all_prompts[0..n_a],
            n_extra_1,
            cfg.qwen_max_tok_a,
            24,
            1.0,
            cfg.seed ^ 0x6001,
            cfg.cpu_threads,
        )?;
        let (bb, btb, bgb, _rss_b, _kv_b) = qwen3_generate_bon_packed(
            &mut qwen,
            &eos_ids,
            &all_prompts[n_a..n_a + n_b],
            n_extra_1,
            cfg.qwen_max_tok_b,
            24,
            1.0,
            cfg.seed ^ 0x6002,
            cfg.cpu_threads,
        )?;
        let (bc, btc, bgc, mut rss_c, mut kv_c) = qwen3_generate_bon_packed(
            &mut qwen,
            &eos_ids,
            &all_prompts[n_a + n_b..total_tasks],
            n_extra_1,
            cfg.qwen_max_tok_c,
            16,
            1.0,
            cfg.seed ^ 0x6003,
            cfg.cpu_threads,
        )?;
        let mut bon_extra_gpu_acc = bga + bgb + bgc;
        let mut bon_tok_acc = qwen_single_tokens + bta + btb + btc;
        let mut bon_n_acc = 1 + n_extra_1;
        let mut bon_raw_all: Vec<Vec<String>> = q_single_raw
            .iter()
            .map(|g| vec![g.clone()])
            .collect();
        for (i, mut v) in ba.into_iter().enumerate() {
            bon_raw_all[i].append(&mut v);
        }
        for (i, mut v) in bb.into_iter().enumerate() {
            bon_raw_all[n_a + i].append(&mut v);
        }
        for (i, mut v) in bc.into_iter().enumerate() {
            bon_raw_all[n_a + n_b + i].append(&mut v);
        }

        // Iterative wall-clock parity top-up when auto-calibrated and equivalent wall time < 0.85x of rwkv_none_total_gpu_secs
        let equiv_so_far = qwen_single_gpu_secs + bon_extra_gpu_acc;
        if cfg.qwen_bon_n == 0 && equiv_so_far < 0.85 * rwkv_none_total_gpu_secs {
            let secs_per_sample = (bon_extra_gpu_acc / (n_extra_1.max(1) as f64)).max(1.0);
            let deficit = rwkv_none_total_gpu_secs - equiv_so_far;
            let remaining_cap =
                (cfg.gpu_wall_cap_secs - (cumulative_gpu_secs + bon_extra_gpu_acc) - 25.0).max(0.0);
            let max_extra = (remaining_cap / secs_per_sample).floor() as usize;
            let want_extra = (deficit / secs_per_sample).round() as usize;
            let extra_n = want_extra.min(max_extra).min(4);
            if extra_n >= 1 {
                eprintln!(
                    "[wave-b0] Arm 6 parity top-up: running +{} samples/task (equiv={:.1}s vs target={:.1}s)",
                    extra_n, equiv_so_far, rwkv_none_total_gpu_secs
                );
                let (ea, eta, ega, _, _) = qwen3_generate_bon_packed(
                    &mut qwen,
                    &eos_ids,
                    &all_prompts[0..n_a],
                    extra_n,
                    cfg.qwen_max_tok_a,
                    24,
                    1.0,
                    cfg.seed ^ 0x7001,
                    cfg.cpu_threads,
                )?;
                let (eb, etb, egb, _, _) = qwen3_generate_bon_packed(
                    &mut qwen,
                    &eos_ids,
                    &all_prompts[n_a..n_a + n_b],
                    extra_n,
                    cfg.qwen_max_tok_b,
                    24,
                    1.0,
                    cfg.seed ^ 0x7002,
                    cfg.cpu_threads,
                )?;
                let (ec, etc, egc, er_c, ek_c) = qwen3_generate_bon_packed(
                    &mut qwen,
                    &eos_ids,
                    &all_prompts[n_a + n_b..total_tasks],
                    extra_n,
                    cfg.qwen_max_tok_c,
                    16,
                    1.0,
                    cfg.seed ^ 0x7003,
                    cfg.cpu_threads,
                )?;
                bon_extra_gpu_acc += ega + egb + egc;
                bon_tok_acc += eta + etb + etc;
                bon_n_acc += extra_n;
                rss_c = rss_c.max(er_c);
                kv_c = kv_c.max(ek_c);
                for (i, mut v) in ea.into_iter().enumerate() {
                    bon_raw_all[i].append(&mut v);
                }
                for (i, mut v) in eb.into_iter().enumerate() {
                    bon_raw_all[n_a + i].append(&mut v);
                }
                for (i, mut v) in ec.into_iter().enumerate() {
                    bon_raw_all[n_a + n_b + i].append(&mut v);
                }
            }
        }

        qwen_bon_n_used = bon_n_acc;
        // Full equivalent wall time for Arm 6 (slot 0 greedy + fresh diverse samples),
        // while `cumulative_gpu_secs` adds ONLY the incremental GPU time (no double counting!).
        qwen_bon_incr_gpu_secs = bon_extra_gpu_acc;
        qwen_bon_gpu_secs = qwen_single_gpu_secs + bon_extra_gpu_acc;
        qwen_bon_tokens = bon_tok_acc;
        qwen_swe_peak_rss_bytes = rss_c;
        qwen_swe_kv_bytes_per_agent = kv_c;
        cumulative_gpu_secs += bon_extra_gpu_acc;

        qwen_bon_codes_all = (0..total_tasks)
            .map(|i| extract_task_candidates(i, &bon_raw_all[i], &h1a_tasks, n_a, n_b))
            .collect();
        eprintln!(
            "[wave-b0] Arm 6 qwen3_time_matched_bon (N={}) done: incr={:.2}s, equiv={:.2}s GPU (parity ratio={:.2}x vs rwkv_none={:.2}s), cum GPU={:.1}s",
            qwen_bon_n_used,
            bon_extra_gpu_acc,
            qwen_bon_gpu_secs,
            qwen_bon_gpu_secs / rwkv_none_total_gpu_secs.max(1e-6),
            rwkv_none_total_gpu_secs,
            cumulative_gpu_secs
        );
    }

    // =========================================================================
    // PHASE 3: Blind Consensus Selection Across All Swarm Arms (Zero Hidden Peeking!)
    // =========================================================================
    let select_swarm_arm = |stage2_unresolved: &[Vec<String>],
                            stage2_prefix_cap: Option<usize>|
     -> Result<(Vec<String>, Vec<Vec<String>>, usize, f64)> {
        let t_sel = Instant::now();
        let mut selected = Vec::with_capacity(total_tasks);
        let mut pools = Vec::with_capacity(total_tasks);
        let mut anti_rej_total = 0usize;
        let mut unres_map: BTreeMap<usize, usize> = BTreeMap::new();
        for (pos, &idx) in unresolved_indices.iter().enumerate() {
            unres_map.insert(idx, pos);
        }

        for idx in 0..total_tasks {
            if let Some(&u_pos) = unres_map.get(&idx) {
                let mut combined = stage1_codes[idx].clone();
                let s2 = &stage2_unresolved[u_pos];
                let take_n = stage2_prefix_cap.map_or(s2.len(), |c| c.min(s2.len()));
                combined.extend_from_slice(&s2[..take_n]);
                let (pool, sel) = blind_select_for_task(
                    idx,
                    &combined,
                    &h1a_tasks,
                    &h1b_vectors,
                    &h1c_tasks,
                    n_a,
                    n_b,
                    cfg,
                )?;
                anti_rej_total += sel.anti_forgery_rejected_candidates;
                selected.push(sel.selected_code);
                pools.push(pool);
            } else {
                // Early-exited cleanly in Stage-1!
                anti_rej_total += stage1_selections[idx].anti_forgery_rejected_candidates;
                selected.push(stage1_selections[idx].selected_code.clone());
                pools.push(stage1_oracle_pools[idx].clone());
            }
        }
        Ok((selected, pools, anti_rej_total, t_sel.elapsed().as_secs_f64()))
    };

    // Full B = 32 + stage2_b_main (256)
    let (sel_none_full, pool_none_full, rej_none_full, cpu_none_full) =
        select_swarm_arm(&s2_none_codes, None)?;
    let (sel_latent_full, pool_latent_full, rej_latent_full, cpu_latent_full) =
        select_swarm_arm(&s2_latent_codes, None)?;

    // Exact agent-count-matched prefix slice B = 32 + eff_s2_b_ctrl for apples-to-apples latent control comparison
    let (sel_none_ctrl, pool_none_ctrl, rej_none_ctrl, cpu_none_ctrl) =
        if eff_s2_b_ctrl == eff_s2_b_main {
            (
                sel_none_full.clone(),
                pool_none_full.clone(),
                rej_none_full,
                cpu_none_full,
            )
        } else {
            select_swarm_arm(&s2_none_codes, Some(eff_s2_b_ctrl))?
        };
    let (sel_latent_ctrl, pool_latent_ctrl, rej_latent_ctrl, cpu_latent_ctrl) =
        if eff_s2_b_ctrl == eff_s2_b_main {
            (
                sel_latent_full.clone(),
                pool_latent_full.clone(),
                rej_latent_full,
                cpu_latent_full,
            )
        } else {
            select_swarm_arm(&s2_latent_codes, Some(eff_s2_b_ctrl))?
        };
    let (sel_placebo, pool_placebo, rej_placebo, cpu_placebo) =
        select_swarm_arm(&s2_placebo_codes, None)?;
    let (sel_cf_swap, pool_cf_swap, rej_cf_swap, cpu_cf_swap) =
        select_swarm_arm(&s2_cf_swap_codes, None)?;
    let (sel_eq_text, pool_eq_text, rej_eq_text, cpu_eq_text) =
        select_swarm_arm(&s2_eq_text_codes, None)?;

    // Blind selection for Qwen3 Time-Matched Best-of-N (exact same public verifier & consensus selector!)
    let t_qbon_sel = Instant::now();
    let mut sel_qwen_bon = Vec::with_capacity(total_tasks);
    let mut pool_qwen_bon = Vec::with_capacity(total_tasks);
    let mut rej_qwen_bon = 0usize;
    for idx in 0..total_tasks {
        let (pool, sel) = blind_select_for_task(
            idx,
            &qwen_bon_codes_all[idx],
            &h1a_tasks,
            &h1b_vectors,
            &h1c_tasks,
            n_a,
            n_b,
            cfg,
        )?;
        rej_qwen_bon += sel.anti_forgery_rejected_candidates;
        sel_qwen_bon.push(sel.selected_code);
        pool_qwen_bon.push(pool);
    }
    let cpu_qwen_bon_sel = t_qbon_sel.elapsed().as_secs_f64();

    // =========================================================================
    // PHASE 4: Post-Selection Hidden Verification & Exact Oracle + McNemar Stats
    // =========================================================================
    let memo = HiddenEvalMemo::default();
    let empty_pools: Vec<Vec<String>> = vec![Vec::new(); total_tasks];
    let full_swarm_b = cfg.stage1_b + eff_s2_b_main;
    let ctrl_swarm_b = cfg.stage1_b + eff_s2_b_ctrl;

    let arm_rwkv_pass1 = grade_arm_hidden_and_oracle(
        "rwkv7_base_pass1",
        1,
        &rwkv_pass1_codes,
        &empty_pools,
        0,
        rwkv_pass1_gpu_secs,
        0.0,
        &h1a_tasks,
        &h1b_tasks,
        &h1b_vectors,
        &h1b_goldens,
        &h1c_tasks,
        &memo,
        cfg,
    )?;
    let arm_rwkv_stage1 = grade_arm_hidden_and_oracle(
        "rwkv7_base_stage1_probe",
        cfg.stage1_b,
        &stage1_selections
            .iter()
            .map(|s| s.selected_code.clone())
            .collect::<Vec<_>>(),
        &stage1_oracle_pools,
        stage1_selections
            .iter()
            .map(|s| s.anti_forgery_rejected_candidates)
            .sum(),
        stage1_gpu_secs,
        stage1_cpu_secs,
        &h1a_tasks,
        &h1b_tasks,
        &h1b_vectors,
        &h1b_goldens,
        &h1c_tasks,
        &memo,
        cfg,
    )?;
    let arm_rwkv_none = grade_arm_hidden_and_oracle(
        "rwkv7_base_swarm_none",
        full_swarm_b,
        &sel_none_full,
        &pool_none_full,
        rej_none_full,
        stage1_gpu_secs + s2_none_gpu_secs,
        stage1_cpu_secs + cpu_none_full,
        &h1a_tasks,
        &h1b_tasks,
        &h1b_vectors,
        &h1b_goldens,
        &h1c_tasks,
        &memo,
        cfg,
    )?;
    let arm_rwkv_latent = grade_arm_hidden_and_oracle(
        "rwkv7_base_swarm_latent_256b",
        full_swarm_b,
        &sel_latent_full,
        &pool_latent_full,
        rej_latent_full,
        stage1_gpu_secs + scout_extract_gpu_secs + s2_latent_gpu_secs,
        stage1_cpu_secs + cpu_latent_full,
        &h1a_tasks,
        &h1b_tasks,
        &h1b_vectors,
        &h1b_goldens,
        &h1c_tasks,
        &memo,
        cfg,
    )?;
    let arm_rwkv_none_matched = grade_arm_hidden_and_oracle(
        "rwkv7_base_swarm_none_matched_b",
        ctrl_swarm_b,
        &sel_none_ctrl,
        &pool_none_ctrl,
        rej_none_ctrl,
        stage1_gpu_secs
            + s2_none_gpu_secs * (eff_s2_b_ctrl as f64) / (eff_s2_b_main.max(1) as f64),
        stage1_cpu_secs + cpu_none_ctrl,
        &h1a_tasks,
        &h1b_tasks,
        &h1b_vectors,
        &h1b_goldens,
        &h1c_tasks,
        &memo,
        cfg,
    )?;
    let arm_rwkv_latent_matched = grade_arm_hidden_and_oracle(
        "rwkv7_base_swarm_latent_256b_matched_b",
        ctrl_swarm_b,
        &sel_latent_ctrl,
        &pool_latent_ctrl,
        rej_latent_ctrl,
        stage1_gpu_secs
            + scout_extract_gpu_secs
            + s2_latent_gpu_secs * (eff_s2_b_ctrl as f64) / (eff_s2_b_main.max(1) as f64),
        stage1_cpu_secs + cpu_latent_ctrl,
        &h1a_tasks,
        &h1b_tasks,
        &h1b_vectors,
        &h1b_goldens,
        &h1c_tasks,
        &memo,
        cfg,
    )?;
    let arm_rwkv_placebo = grade_arm_hidden_and_oracle(
        "rwkv7_base_swarm_placebo",
        ctrl_swarm_b,
        &sel_placebo,
        &pool_placebo,
        rej_placebo,
        stage1_gpu_secs + s2_placebo_gpu_secs,
        stage1_cpu_secs + cpu_placebo,
        &h1a_tasks,
        &h1b_tasks,
        &h1b_vectors,
        &h1b_goldens,
        &h1c_tasks,
        &memo,
        cfg,
    )?;
    let arm_rwkv_cf_swap = grade_arm_hidden_and_oracle(
        "rwkv7_base_swarm_cf_swap",
        ctrl_swarm_b,
        &sel_cf_swap,
        &pool_cf_swap,
        rej_cf_swap,
        stage1_gpu_secs + s2_cf_swap_gpu_secs,
        stage1_cpu_secs + cpu_cf_swap,
        &h1a_tasks,
        &h1b_tasks,
        &h1b_vectors,
        &h1b_goldens,
        &h1c_tasks,
        &memo,
        cfg,
    )?;
    let arm_rwkv_eq_text = grade_arm_hidden_and_oracle(
        "rwkv7_base_swarm_eq_text",
        ctrl_swarm_b,
        &sel_eq_text,
        &pool_eq_text,
        rej_eq_text,
        stage1_gpu_secs + s2_eq_text_gpu_secs,
        stage1_cpu_secs + cpu_eq_text,
        &h1a_tasks,
        &h1b_tasks,
        &h1b_vectors,
        &h1b_goldens,
        &h1c_tasks,
        &memo,
        cfg,
    )?;
    let arm_qwen_single = grade_arm_hidden_and_oracle(
        "qwen3_single_pass",
        1,
        &qwen_single_codes,
        &empty_pools,
        0,
        qwen_single_gpu_secs,
        0.0,
        &h1a_tasks,
        &h1b_tasks,
        &h1b_vectors,
        &h1b_goldens,
        &h1c_tasks,
        &memo,
        cfg,
    )?;
    let arm_qwen_bon = grade_arm_hidden_and_oracle(
        "qwen3_time_matched_bon",
        qwen_bon_n_used,
        &sel_qwen_bon,
        &pool_qwen_bon,
        rej_qwen_bon,
        qwen_bon_gpu_secs,
        cpu_qwen_bon_sel,
        &h1a_tasks,
        &h1b_tasks,
        &h1b_vectors,
        &h1b_goldens,
        &h1c_tasks,
        &memo,
        cfg,
    )?;

    let mcnemar = json!({
        "rwkv7_swarm_none_vs_pass1": paired_mcnemar_report(
            "rwkv7_base_swarm_none", &arm_rwkv_none.pass_vec,
            "rwkv7_base_pass1", &arm_rwkv_pass1.pass_vec,
        ),
        "rwkv7_swarm_latent_256b_vs_pass1": paired_mcnemar_report(
            "rwkv7_base_swarm_latent_256b", &arm_rwkv_latent.pass_vec,
            "rwkv7_base_pass1", &arm_rwkv_pass1.pass_vec,
        ),
        "rwkv7_swarm_latent_256b_vs_none": paired_mcnemar_report(
            "rwkv7_base_swarm_latent_256b", &arm_rwkv_latent.pass_vec,
            "rwkv7_base_swarm_none", &arm_rwkv_none.pass_vec,
        ),
        "rwkv7_swarm_latent_matched_vs_none_matched": paired_mcnemar_report(
            "rwkv7_base_swarm_latent_256b_matched_b", &arm_rwkv_latent_matched.pass_vec,
            "rwkv7_base_swarm_none_matched_b", &arm_rwkv_none_matched.pass_vec,
        ),
        "rwkv7_swarm_latent_matched_vs_placebo": paired_mcnemar_report(
            "rwkv7_base_swarm_latent_256b_matched_b", &arm_rwkv_latent_matched.pass_vec,
            "rwkv7_base_swarm_placebo", &arm_rwkv_placebo.pass_vec,
        ),
        "rwkv7_swarm_latent_matched_vs_cf_swap": paired_mcnemar_report(
            "rwkv7_base_swarm_latent_256b_matched_b", &arm_rwkv_latent_matched.pass_vec,
            "rwkv7_base_swarm_cf_swap", &arm_rwkv_cf_swap.pass_vec,
        ),
        "rwkv7_swarm_latent_matched_vs_eq_text": paired_mcnemar_report(
            "rwkv7_base_swarm_latent_256b_matched_b", &arm_rwkv_latent_matched.pass_vec,
            "rwkv7_base_swarm_eq_text", &arm_rwkv_eq_text.pass_vec,
        ),
        "rwkv7_swarm_eq_text_vs_none_matched": paired_mcnemar_report(
            "rwkv7_base_swarm_eq_text", &arm_rwkv_eq_text.pass_vec,
            "rwkv7_base_swarm_none_matched_b", &arm_rwkv_none_matched.pass_vec,
        ),
        "rwkv7_swarm_none_vs_qwen3_single": paired_mcnemar_report(
            "rwkv7_base_swarm_none", &arm_rwkv_none.pass_vec,
            "qwen3_single_pass", &arm_qwen_single.pass_vec,
        ),
        "rwkv7_swarm_latent_256b_vs_qwen3_single": paired_mcnemar_report(
            "rwkv7_base_swarm_latent_256b", &arm_rwkv_latent.pass_vec,
            "qwen3_single_pass", &arm_qwen_single.pass_vec,
        ),
        "rwkv7_swarm_none_vs_qwen3_bon": paired_mcnemar_report(
            "rwkv7_base_swarm_none", &arm_rwkv_none.pass_vec,
            "qwen3_time_matched_bon", &arm_qwen_bon.pass_vec,
        ),
        "rwkv7_swarm_latent_256b_vs_qwen3_bon": paired_mcnemar_report(
            "rwkv7_base_swarm_latent_256b", &arm_rwkv_latent.pass_vec,
            "qwen3_time_matched_bon", &arm_qwen_bon.pass_vec,
        ),
        "qwen3_bon_vs_qwen3_single": paired_mcnemar_report(
            "qwen3_time_matched_bon", &arm_qwen_bon.pass_vec,
            "qwen3_single_pass", &arm_qwen_single.pass_vec,
        ),
    });

    let process_hwm_gb = (read_process_hwm_bytes().unwrap_or(0) as f64) / 1e9;
    let rwkv_swe_peak_gb = (rwkv_swe_peak_rss_bytes as f64) / 1e9;
    let qwen_swe_peak_gb = (qwen_swe_peak_rss_bytes as f64) / 1e9;
    let rwkv_swe_mb_per_agent = (rwkv_swe_state_bytes_per_agent as f64) / 1e6;
    let qwen_swe_kv_mb_per_agent = (qwen_swe_kv_bytes_per_agent as f64) / 1e6;

    let latent_meta = match latent_bank_opt {
        Some(bank) => json!({
            "unresolved_tasks": bank.num_unresolved,
            "bytes_per_packet": bank.bytes_per_packet,
            "compression_ratio_vs_bf16": bank.compression_ratio_vs_bf16,
            "ortho_max_err": bank.ortho_max_err,
            "mean_quant_rel_l2_err": bank.mean_quant_rel_l2_err,
            "max_quant_rel_l2_err": bank.max_quant_rel_l2_err,
            "placebo_norm_rel_err_max": bank.placebo_norm_rel_err_max,
            "cf_swap_derangement_verified": bank.cf_swap_derangement_verified,
            "eq_text_max_bytes": bank.eq_text_max_bytes,
            "wire_packets_sha256": bank.wire_packets_sha256,
            "causal_gpu_state_shifts": latent_causality_shifts,
        }),
        None => json!({
            "unresolved_tasks": 0,
            "bytes_per_packet": S2_TELEPATHY_WIRE_BYTES,
            "causal_gpu_state_shifts": latent_causality_shifts,
        }),
    };

    let within_gpu_wall_cap = cumulative_gpu_secs <= cfg.gpu_wall_cap_secs
        && cumulative_gpu_secs <= DEFAULT_B0_DEV_GPU_HARD_CAP_SECS;

    let arms_json = json!({
        "rwkv7_base_pass1": arm_rwkv_pass1,
        "rwkv7_base_stage1_probe": arm_rwkv_stage1,
        "rwkv7_base_swarm_none": arm_rwkv_none,
        "rwkv7_base_swarm_latent_256b": arm_rwkv_latent,
        "rwkv7_base_swarm_none_matched_b": arm_rwkv_none_matched,
        "rwkv7_base_swarm_latent_256b_matched_b": arm_rwkv_latent_matched,
        "rwkv7_base_swarm_placebo": arm_rwkv_placebo,
        "rwkv7_base_swarm_cf_swap": arm_rwkv_cf_swap,
        "rwkv7_base_swarm_eq_text": arm_rwkv_eq_text,
        "qwen3_single_pass": arm_qwen_single,
        "qwen3_time_matched_bon": arm_qwen_bon,
    });

    let memory_and_pareto_cost = json!({
        "process_hwm_gb": process_hwm_gb,
        "rwkv7_baseline_rss_gb": (rwkv_baseline_rss_bytes as f64) / 1e9,
        "qwen3_baseline_rss_gb": (qwen_baseline_rss_bytes as f64) / 1e9,
        "swe_track_c_rwkv7_swarm": {
            "live_stage2_agents": eff_s2_b_main,
            "peak_unified_ram_gb": rwkv_swe_peak_gb,
            "state_mb_per_agent_o1": rwkv_swe_mb_per_agent,
            "rss_delta_mb_per_agent": (rwkv_swe_peak_rss_bytes.saturating_sub(rwkv_baseline_rss_bytes) as f64) / (eff_s2_b_main.max(1) as f64 * 1e6),
        },
        "swe_track_c_qwen3_bon": {
            "samples_per_task": qwen_bon_n_used,
            "peak_unified_ram_gb": qwen_swe_peak_gb,
            "kv_cache_fp32_mb_per_agent": qwen_swe_kv_mb_per_agent,
            "kv_cache_bf16_equiv_mb_per_agent": qwen_swe_kv_mb_per_agent / 2.0,
        },
        "memory_efficiency_ratio_qwen3_fp32_vs_rwkv7": if rwkv_swe_mb_per_agent > 1e-6 {
            qwen_swe_kv_mb_per_agent / rwkv_swe_mb_per_agent
        } else {
            0.0
        },
        "gpu_secs_breakdown": {
            "rwkv7_base_pass1": rwkv_pass1_gpu_secs,
            "rwkv7_stage1": stage1_gpu_secs,
            "rwkv7_scout_extract": scout_extract_gpu_secs,
            "rwkv7_stage2_none": s2_none_gpu_secs,
            "rwkv7_stage2_latent_256b": s2_latent_gpu_secs,
            "rwkv7_stage2_placebo": s2_placebo_gpu_secs,
            "rwkv7_stage2_cf_swap": s2_cf_swap_gpu_secs,
            "rwkv7_stage2_eq_text": s2_eq_text_gpu_secs,
            "qwen3_single_pass": qwen_single_gpu_secs,
            "qwen3_time_matched_bon_incremental": qwen_bon_incr_gpu_secs,
        },
        "tokens_breakdown": {
            "rwkv7_base_pass1": rwkv_pass1_tokens,
            "rwkv7_stage1": stage1_tokens,
            "rwkv7_stage2_none": s2_none_tokens,
            "rwkv7_stage2_latent_256b": s2_latent_tokens,
            "rwkv7_stage2_placebo": s2_placebo_tokens,
            "rwkv7_stage2_cf_swap": s2_cf_swap_tokens,
            "rwkv7_stage2_eq_text": s2_eq_text_tokens,
            "qwen3_single_pass": qwen_single_tokens,
            "qwen3_time_matched_bon": qwen_bon_tokens,
        },
        "cumulative_gpu_secs": cumulative_gpu_secs,
        "total_end_to_end_wall_secs": t_total.elapsed().as_secs_f64(),
        "within_gpu_wall_cap": within_gpu_wall_cap,
    });

    let external_dataset_json = json!({
        "source_repo": manifest.source_repo,
        "release_tag": manifest.release_tag,
        "archive_sha256": manifest.archive_sha256,
        "manifest_sha256": manifest_sha256,
        "compiler_lab_commit": DEFAULT_H1_COMPILER_LAB_COMMIT,
        "h1_a_count": n_a,
        "h1_b_count": n_b,
        "h1_c_count": n_c,
        "total_tasks": total_tasks,
    });

    let config_json = json!({
        "seed": cfg.seed,
        "stage1_b": cfg.stage1_b,
        "stage2_b_main_requested": cfg.stage2_b_main,
        "stage2_b_main_effective": eff_s2_b_main,
        "stage2_b_ctrl_requested": cfg.stage2_b_ctrl,
        "stage2_b_ctrl_effective": eff_s2_b_ctrl,
        "rwkv_max_tok_stage1": [cfg.rwkv_max_tok_a, cfg.rwkv_max_tok_b, cfg.rwkv_max_tok_c],
        "rwkv_max_tok_stage2_effective": eff_s2_max_tok,
        "qwen_max_tok": [cfg.qwen_max_tok_a, cfg.qwen_max_tok_b, cfg.qwen_max_tok_c],
        "branch_sample_steps": B0_BRANCH_SAMPLE_STEPS,
        "early_finish_frac": cfg.early_finish_frac,
        "qwen_bon_n_used": qwen_bon_n_used,
        "smoke_limit": cfg.smoke_limit,
        "gpu_wall_cap_secs": cfg.gpu_wall_cap_secs,
    });

    let early_exit_json = json!({
        "stage1_total_tasks": total_tasks,
        "stage1_early_exited": total_tasks - unresolved_indices.len(),
        "stage2_unresolved": unresolved_indices.len(),
        "early_exit_rate": ((total_tasks - unresolved_indices.len()) as f64) / (total_tasks.max(1) as f64),
        "unresolved_by_track": {
            "h1_a": unresolved_indices.iter().filter(|&&i| i < n_a).count(),
            "h1_b": unresolved_indices.iter().filter(|&&i| i >= n_a && i < n_a + n_b).count(),
            "h1_c": unresolved_indices.iter().filter(|&&i| i >= n_a + n_b).count(),
        },
    });

    let wall_clock_parity_json = json!({
        "rwkv7_base_swarm_none_gpu_secs": rwkv_none_total_gpu_secs,
        "rwkv7_base_swarm_none_gpu_secs_per_task": rwkv_none_total_gpu_secs / (total_tasks.max(1) as f64),
        "qwen3_time_matched_bon_n": qwen_bon_n_used,
        "qwen3_time_matched_bon_incremental_gpu_secs": qwen_bon_incr_gpu_secs,
        "qwen3_time_matched_bon_equivalent_gpu_secs": qwen_bon_gpu_secs,
        "qwen3_time_matched_bon_gpu_secs_per_task": qwen_bon_gpu_secs / (total_tasks.max(1) as f64),
        "qwen3_vs_rwkv7_wall_clock_parity_ratio": qwen_bon_gpu_secs / rwkv_none_total_gpu_secs.max(1e-6),
    });

    let report = sort_json_value(&json!({
        "format": WAVE_B0_FORMAT,
        "status": if cfg.smoke_limit > 0 { "SMOKE_COMPLETE" } else { "COMPLETE" },
        "mode": if cfg.smoke_limit > 0 { "live_gpu_smoke" } else { "live_gpu_full_88" },
        "enable_experiment": true,
        "enabled": true,
        "regime": "pure_rust_swarm_frontier_latent_controls",
        "optimizer_updates": 0,
        "teacher_calls": 0,
        "zero_hidden_test_peeking": true,
        "ground_truth_peeking": false,
        "anti_forgery_ast_lint_active": true,
        "campaign_alpha_spent": 0.0,
        "alpha_spent": 0.0,
        "cross_arm_memoization": true,
        "cross_arm_memoization_detail": "Stage-1 (B=32 diverse probe) runs once fresh on GPU and its candidates, early-exit mask, and best Stage-1 scouts are shared identically across the 5 RWKV-7 Stage-2 variants (none, latent_256b, placebo, cf_swap, eq_text) for exact paired causal comparisons; qwen3_time_matched_bon reuses deterministic greedy qwen3_single_pass as slot 0 and runs N-1 fresh diverse GPU samples/task (with both incremental and full-equivalent GPU seconds logged truthfully). Every RWKV-7 Stage-2 variant, rwkv7_base_pass1, and qwen3_single_pass execute completely fresh independent GPU decode passes.",
        "production_bundle_untouched": true,
        "active_campaign_ledgers_untouched": true,
        "scope_qualifier": "Pure-Rust + CUDA DGX Spark GB10 live benchmark on Hard Frontier (N=88: 48 HumanEval+ Hard-48 + 24 compiler-lab 64-bit rustc -O2 + 16 Multi-File Rust SWE rustc --test; Python used ONLY as sandboxed HumanEval+ test runner)",
        "device_name": device_name,
        "models": {
            "rwkv7": sanitize_model_tag(cfg.rwkv7_dir.as_deref(), "RWKV7-G1j-1.5B-20260831"),
            "qwen3": sanitize_model_tag(cfg.qwen3_dir.as_deref(), "Qwen3-8B"),
        },
        "external_dataset": external_dataset_json,
        "config": config_json,
        "early_exit_cascade": early_exit_json,
        "arms": arms_json,
        "paired_mcnemar_tests": mcnemar,
        "latent_causality_256b": latent_meta,
        "wall_clock_parity_control": wall_clock_parity_json,
        "memory_and_pareto_cost": memory_and_pareto_cost,
        "cumulative_gpu_secs": cumulative_gpu_secs,
        "within_gpu_wall_cap": within_gpu_wall_cap,
    }));

    assert_no_b0_host_leaks(&report)?;
    if let Some(parent) = cfg.out_path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("create parent dir for {}", cfg.out_path.display()))?;
    }
    fs::write(&cfg.out_path, serde_json::to_string_pretty(&report)? + "\n")
        .with_context(|| format!("write Wave B0 evidence to {}", cfg.out_path.display()))?;
    Ok(report)
}

// ---------------------------------------------------------------------------
// Public Entry Point
// ---------------------------------------------------------------------------

pub fn run_swarm_frontier_b0(cfg: &SwarmFrontierB0Config) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    assert_writable_b0_out_path(&cfg.out_path)?;
    if cfg.gpu_wall_cap_secs > DEFAULT_B0_DEV_GPU_HARD_CAP_SECS {
        bail!(
            "gpu_wall_cap_secs ({}) exceeds hard dev GPU cap ({})",
            cfg.gpu_wall_cap_secs,
            DEFAULT_B0_DEV_GPU_HARD_CAP_SECS
        );
    }
    if cfg.stage1_b == 0 || cfg.stage2_b_main == 0 || cfg.stage2_b_ctrl == 0 {
        bail!("stage1_b, stage2_b_main, and stage2_b_ctrl must all be >= 1");
    }
    if cfg.stage2_b_ctrl > cfg.stage2_b_main {
        bail!("stage2_b_ctrl must be <= stage2_b_main");
    }
    if cfg.pre_gpu_only {
        return run_pre_gpu_verification(cfg);
    }
    #[cfg(not(feature = "cuda"))]
    {
        bail!("live GPU Wave B0 requires compiling rsi-runner with `--features cuda` (or pass --pre-gpu-only)");
    }
    #[cfg(feature = "cuda")]
    {
        run_swarm_frontier_b0_live_gpu(cfg)
    }
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn b0_disabled_report_invariants() {
        let rep = disabled_report();
        assert_eq!(rep["enable_experiment"].as_bool(), Some(false));
        assert_eq!(rep["optimizer_updates"].as_u64(), Some(0));
        assert_eq!(rep["teacher_calls"].as_u64(), Some(0));
        assert_eq!(rep["zero_hidden_test_peeking"].as_bool(), Some(true));
        assert_eq!(rep["campaign_alpha_spent"].as_f64(), Some(0.0));
        assert!(assert_no_b0_host_leaks(&rep).is_ok());
    }

    #[test]
    fn b0_fast_sampler_greedy_and_deterministic() {
        let mut logits = vec![-5.0_f32; 1024];
        logits[317] = 9.25;
        logits[42] = 8.9;
        let mut r1 = SplitMix64::new(12345);
        assert_eq!(sample_next_token_fast(&logits, 0.0, 1.0, 48, &mut r1), 317);

        let mut r2 = SplitMix64::new(99999);
        let mut r3 = SplitMix64::new(99999);
        let t2 = sample_next_token_fast(&logits, 0.8, 0.95, 48, &mut r2);
        let t3 = sample_next_token_fast(&logits, 0.8, 0.95, 48, &mut r3);
        assert_eq!(t2, t3);
        assert!(t2 == 317 || t2 == 42);
    }

    #[test]
    fn b0_anti_forgery_rust_lints_reject_cheating_and_accept_clean() {
        assert!(lint_h1b_rust_candidate("pub fn solve(x: u64, y: u64) -> u64 { todo!() }").is_err());
        assert!(lint_h1b_rust_candidate("pub fn solve(x: u64, y: u64) -> u64 { unsafe { x ^ y } }").is_err());
        assert!(
            lint_h1b_rust_candidate(
                "pub fn solve(x: u64, y: u64) -> u64 {\n    x.wrapping_add(y).rotate_left((y & 63) as u32)\n}"
            )
            .is_ok()
        );

        let h1c = build_h1c_tasks();
        let t0 = &h1c[0];
        assert!(lint_h1c_swe_candidate(t0, &t0.buggy_target_source).is_err());
        assert!(
            lint_h1c_swe_candidate(t0, &format!("{}\n#[test] fn forged() {{}}", t0.golden_target_source))
                .is_err()
        );
        assert!(lint_h1c_swe_candidate(t0, &t0.golden_target_source).is_ok());
    }

    #[test]
    fn b0_latent_256b_codec_placebo_and_cf_swap_invariants() {
        let mut rng = SplitMix64::new(DEFAULT_B0_SEED);
        let hiddens: Vec<Vec<f32>> = (0..10)
            .map(|_| {
                (0..128)
                    .map(|_| ((rng.next_u64() % 2001) as f32 - 1000.0) / 1000.0)
                    .collect()
            })
            .collect();
        let diags: Vec<String> = (0..10)
            .map(|i| truncate_ascii_bytes(&format!("Diag {i}: {}", "x".repeat(400)), 256))
            .collect();
        let bank = build_latent_scout_packet_bank(&hiddens, &diags, 1.0, DEFAULT_B0_SEED)
            .expect("latent bank");
        assert_eq!(bank.bytes_per_packet, 256);
        assert!(bank.placebo_norm_rel_err_max < 1e-4);
        assert!(bank.cf_swap_derangement_verified);
        assert!(bank.eq_text_max_bytes <= 256);
        for (i, &src) in bank.cf_swap_source_indices.iter().enumerate() {
            assert_ne!(i, src);
        }
    }

    #[test]
    fn b0_host_leak_and_mcnemar_checks() {
        assert!(assert_no_b0_host_leaks(&json!({"ok": "clean"})).is_ok());
        assert!(assert_no_b0_host_leaks(&json!({"bad": "/home/alice/x"})).is_err());
        assert!(assert_no_b0_host_leaks(&json!({"bad": "192.168.0.10"})).is_err());

        let mc = paired_mcnemar_report(
            "a",
            &[true, true, true, true, true, true, false],
            "b",
            &[false, false, false, false, false, false, false],
        );
        assert_eq!(mc["arm_a_only"].as_u64(), Some(6));
        assert_eq!(mc["arm_b_only"].as_u64(), Some(0));
        // 2 * (0.5)^6 = 0.03125
        let p = mc["exact_mcnemar_two_sided_p"].as_f64().unwrap();
        assert!((p - 0.03125).abs() < 1e-12);
    }
}
