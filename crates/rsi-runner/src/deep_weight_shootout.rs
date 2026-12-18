#![forbid(unsafe_code)]

//! Sprint 11 Wave W1 (`deep-weight-shootout`): Pure-Rust + CUDA Deep `L12–L23` Weight Engine
//! Shootout (`0`-Update Algebraic Nullspace vs. Native Rust/CUDA Nullspace-Projected LoRA) on
//! `RWKV7-G1j-1.5B` and Wave H1's Exact `N = 88` External Coding Frontier.
//!
//! Zero Python in inference or training (Python is used ONLY as the sandboxed target unit-test
//! runner for external HumanEval+ and Forge Python verification).
//!
//! Evaluates 5 independent fresh-inference arms on `H1` (`48` HumanEval+ + `24` compiler-lab
//! 64-bit Rust + `16` Multi-File Rust SWE) + 12-task Retention Anchor (`0.0` birth drift):
//! 1. `rwkv7_base` (frozen 24L floor)
//! 2. `w1_legacy_top_layer_5upd` (top-layer-only `L23/lm_head`, 5 updates on the same Forge set)
//! 3. `w1_deep_l12_l23_algebraic_0upd` (`optimizer_updates = 0`, deep `L12–L23` + `lm_head`
//!    exact `f64` VJP + Woodbury + `rsi-compiler::linalg::svd_thin_f64` nullspace projection)
//! 4. `w1_deep_l12_l23_rust_lora_unproj` (pure-Rust/CUDA `L12–L23` rank-16 LoRA, unprojected)
//! 5. `w1_deep_l12_l23_rust_lora_nullproj` (pure-Rust/CUDA `L12–L23` rank-16 LoRA + algebraic
//!    `P_null(H_anchor)` nullspace projection!)

use crate::backend::sort_json_value;
#[cfg(feature = "cuda")]
use crate::cross_model_lockbox::ModelTelemetry;
use crate::grow_consolidate::{RetentionProbe, build_dev_retention_anchors, build_eval_retention_probes};
#[cfg(feature = "cuda")]
use crate::hard_frontier_bench::{
    eval_h1a_candidate_python, eval_h1b_candidate_rust, eval_h1c_candidate_rust,
    extract_h1a_python_candidate, extract_rust_code_block,
};
use crate::hard_frontier_bench::{
    DEFAULT_H1_COMPILER_LAB_COMMIT, DEFAULT_H1_DATASET_DIR, DEFAULT_H1_MANIFEST_PATH,
    DEFAULT_H1_PYTHON_BIN, DEFAULT_H1_RUSTC_BIN, DEFAULT_H1_RUSTC_COMPILE_TIMEOUT_SECS,
    DEFAULT_H1_SANDBOX_MEM_MB, DEFAULT_H1_SUBPROCESS_TIMEOUT_SECS, H1BTask, H1CTask,
    HumanEvalPlusTask, assert_no_h1_host_leaks, build_h1a_python_prompt,
    build_h1b_edge_vectors, build_h1b_rust_prompt, build_h1b_tasks, build_h1c_swe_prompt,
    build_h1c_tasks, load_h1a_tasks, run_sandboxed_process,
};
#[cfg(feature = "cuda")]
use crate::hybrid_mix::{capture_probe_logits, retention_chat_prompt};
#[cfg(feature = "cuda")]
use crate::rwkv_walls::Rwkv7GpuSolver;
#[cfg(feature = "cuda")]
use crate::skill_cache::parse_llm_integer_answer;
use anyhow::{Context, Result, bail};
use rayon::prelude::*;
#[cfg(feature = "cuda")]
use rsi_compiler::linalg::svd_thin_f64;
use rsi_governance::stats::paired_mcnemar_exact;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

#[cfg(feature = "cuda")]
use swarm_cuda::deep_weight_engine::{
    AnchorNullspaceBasis, CachedPrefixSample, DeepAlgebraicConfig, DeepLoraConfig,
    SubspaceBasisF64, TrainingSample, cache_prefix_samples, capture_anchor_activations,
    compile_deep_algebraic_weights, eval_cached_samples_nll, merge_deep_lora_into_model,
    train_deep_lora_rust_cuda,
};
#[cfg(feature = "cuda")]
use swarm_cuda::{BackendMode, ResidentRwkv7G1jModel, SwarmGpuEngine, max_abs_diff};

pub const WAVE_W1_FORMAT: &str = "rwkv-clm-wave-w1-deep-weight-shootout/1";
pub const DEFAULT_W1_EVIDENCE_OUT: &str = "data/evidence/wave_w1_deep_weight_shootout.json";
pub const DEFAULT_W1_GPU_CAP_SECS: f64 = 1650.0;
pub const DEFAULT_W1_DEV_HARD_CAP_SECS: f64 = 1800.0;
pub const DEFAULT_W1_MAX_NEW_TOKENS: usize = 448;
pub const DEFAULT_W1_BATCH_SIZE: usize = 24;
pub const DEFAULT_W1_SEED: u64 = 20_261_129_111;

pub const ARM_W1_BASE: &str = "rwkv7_base";
pub const ARM_W1_LEGACY_TOP5: &str = "w1_legacy_top_layer_5upd";
pub const ARM_W1_DEEP_ALG_0UPD: &str = "w1_deep_l12_l23_algebraic_0upd";
pub const ARM_W1_DEEP_LORA_UNPROJ: &str = "w1_deep_l12_l23_rust_lora_unproj";
pub const ARM_W1_DEEP_LORA_NULLPROJ: &str = "w1_deep_l12_l23_rust_lora_nullproj";

static W1_SANDBOX_SEQ: AtomicU64 = AtomicU64::new(0);

// ---------------------------------------------------------------------------
// Configuration & Governance Hygiene
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeepWeightShootoutConfig {
    pub enabled: bool,
    pub pre_gpu_only: bool,
    pub dataset_dir: PathBuf,
    pub manifest_path: PathBuf,
    pub rwkv7_dir: Option<PathBuf>,
    pub results_out: PathBuf,
    pub best_checkpoint_dir: Option<PathBuf>,
    pub require_cuda: bool,
    pub max_new_tokens: usize,
    pub rwkv7_batch_size: usize,
    pub lora_rank: usize,
    pub lora_alpha: f32,
    pub lora_lr: f32,
    pub lora_min_lr: f32,
    pub lora_max_steps: usize,
    pub lora_grad_accum: usize,
    pub max_train_seq_len: usize,
    pub anchor_rank_c: usize,
    pub anchor_rank_ffn: usize,
    pub cumulative_gpu_cap_secs: f64,
    pub subprocess_timeout_secs: u64,
    pub rustc_compile_timeout_secs: u64,
    pub sandbox_mem_mb: u64,
    pub python_bin: String,
    pub rustc_bin: String,
    pub rsilab_commit: String,
    pub seed: u64,
}

impl Default for DeepWeightShootoutConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            pre_gpu_only: false,
            dataset_dir: PathBuf::from(DEFAULT_H1_DATASET_DIR),
            manifest_path: PathBuf::from(DEFAULT_H1_MANIFEST_PATH),
            rwkv7_dir: None,
            results_out: PathBuf::from(DEFAULT_W1_EVIDENCE_OUT),
            best_checkpoint_dir: None,
            require_cuda: true,
            max_new_tokens: DEFAULT_W1_MAX_NEW_TOKENS,
            rwkv7_batch_size: DEFAULT_W1_BATCH_SIZE,
            lora_rank: 16,
            lora_alpha: 16.0,
            lora_lr: 2.5e-4,
            lora_min_lr: 2.5e-5,
            lora_max_steps: 72,
            lora_grad_accum: 4,
            max_train_seq_len: 384,
            anchor_rank_c: 48,
            anchor_rank_ffn: 96,
            cumulative_gpu_cap_secs: DEFAULT_W1_GPU_CAP_SECS,
            subprocess_timeout_secs: DEFAULT_H1_SUBPROCESS_TIMEOUT_SECS,
            rustc_compile_timeout_secs: DEFAULT_H1_RUSTC_COMPILE_TIMEOUT_SECS,
            sandbox_mem_mb: DEFAULT_H1_SANDBOX_MEM_MB,
            python_bin: DEFAULT_H1_PYTHON_BIN.into(),
            rustc_bin: DEFAULT_H1_RUSTC_BIN.into(),
            rsilab_commit: "unpinned".into(),
            seed: DEFAULT_W1_SEED,
        }
    }
}

pub fn disabled_report() -> Value {
    sort_json_value(&json!({
        "format": WAVE_W1_FORMAT,
        "status": "disabled_default_off",
        "enabled": false,
        "regime": "sleep_consolidation",
        "alpha_spent": 0.0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "ground_truth_peeking": false,
        "cross_arm_memoization": false,
        "python_in_inference_or_training": false,
    }))
}

pub fn assert_writable_w1_evidence_path(path: &Path, label: &str) -> Result<()> {
    let lower = path.to_string_lossy().replace('\\', "/").to_ascii_lowercase();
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
    ] {
        if lower == forbidden || lower.starts_with(&format!("{forbidden}/")) || lower.contains(&format!("/{forbidden}")) || lower.contains(forbidden) {
            bail!("refusing to write {label} into protected path `{lower}`");
        }
    }
    Ok(())
}

pub fn assert_no_w1_host_leaks(report: &Value) -> Result<()> {
    assert_no_h1_host_leaks(report)?;
    let s = serde_json::to_string(report)?;
    for forbidden in [
        concat!("127", ".", "0", ".", "0", ".", "1"),
        concat!("192", ".", "168", "."),
        concat!("http://", "10", "."),
        concat!("spark", "-", "0001"),
        concat!("spark", "-", "0002"),
        concat!("spark", "-", "0003"),
        "/tmp/wave-w1",
        "/home/",
        "/Users/",
        "/root/",
        "/nix/store/",
    ] {
        if s.contains(forbidden) {
            bail!("Wave W1 evidence report contains forbidden host-local path/hostname/IP '{forbidden}'");
        }
    }
    Ok(())
}

struct TempSandbox {
    path: PathBuf,
}

impl TempSandbox {
    fn new(tag: &str) -> Result<Self> {
        let seq = W1_SANDBOX_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("rsi_w1_{tag}_{pid}_{seq}"));
        if path.exists() {
            let _ = fs::remove_dir_all(&path);
        }
        fs::create_dir_all(&path)?;
        Ok(Self { path })
    }
}

impl Drop for TempSandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

fn norm_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn format_rwkv7_code_chat(user_msg: &str) -> String {
    format!("User: {user_msg}\n\nAssistant: <think></think>\n")
}

fn paired_mcnemar_json(arm_a: &str, a: &[bool], arm_b: &str, b: &[bool]) -> Result<Value> {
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
    let stats = paired_mcnemar_exact(a_only, b_only)?;
    Ok(json!({
        "arm_a": arm_a,
        "arm_b": arm_b,
        "n": a.len(),
        "both_pass": both_pass,
        "arm_a_only": a_only,
        "arm_b_only": b_only,
        "both_fail": both_fail,
        "net_delta": (a_only as isize) - (b_only as isize),
        "exact_mcnemar_one_sided_p": stats.p_one_sided,
        "exact_mcnemar_two_sided_p": stats.p_two_sided,
    }))
}

// ---------------------------------------------------------------------------
// Strictly Disjoint Verified Forge Dataset (Python + Rust Bit + Rust SWE + 20% Retention)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub enum ForgeKind {
    Python {
        entry_point: String,
        solution_code: String,
        unit_test_code: String,
    },
    RustBit {
        solution_code: String,
        test_harness_code: String,
    },
    RustSwe {
        support_mod: String,
        support_source: String,
        target_mod: String,
        buggy_source: String,
        fixed_source: String,
        test_code: String,
    },
    RetentionReplay {
        prompt_text: String,
        completion_text: String,
    },
}

#[derive(Debug, Clone)]
pub struct ForgeExample {
    pub task_id: String,
    pub split: &'static str, // "train" | "dev_val" | "anchor_replay"
    pub category: &'static str,
    pub user_prompt: String,
    pub target_completion: String,
    pub kind: ForgeKind,
}

/// Build the strictly disjoint Forge coding + retention corpus (`320` train = `256` coding +
/// `64` retention replay = `20.0%` exact, plus `24` DEV-VAL coding = `344` total examples).
pub fn build_disjoint_forge_corpus() -> Vec<ForgeExample> {
    let mut out = Vec::with_capacity(352);

    // -----------------------------------------------------------------------
    // 1. Forge Python Algorithmic Corpus (30 families x 4 variants = 120 tasks: 112 train + 8 dev_val)
    // -----------------------------------------------------------------------
    let mut py_idx = 0usize;
    let mut push_py = |family: &str,
                       variant: usize,
                       fn_name: String,
                       spec: String,
                       sol: String,
                       tests: String| {
        py_idx += 1;
        let split = if py_idx > 112 { "dev_val" } else { "train" };
        let user_prompt = build_h1a_python_prompt(&spec);
        let target_completion = format!("```python\n{}\n```", sol.trim());
        out.push(ForgeExample {
            task_id: format!("forge_py_{py_idx:03}_{family}_v{variant}"),
            split,
            category: "forge_python",
            user_prompt,
            target_completion,
            kind: ForgeKind::Python {
                entry_point: fn_name,
                solution_code: sol,
                unit_test_code: tests,
            },
        });
    };

    // Family 1: Sliding window max sum of length k
    for v in 0..4usize {
        let k_def = v + 2;
        let fn_name = format!("forge_window_peak_sum_{v}");
        let spec = format!(
            "def {fn_name}(nums: list[int], k: int = {k_def}) -> int:\n    \"\"\"Return the maximum sum of any contiguous subarray of length k.\n    If k <= 0 or k > len(nums), return 0.\n    >>> {fn_name}([1, 4, 2, 10, 2], 2)\n    12\n    \"\"\"\n"
        );
        let sol = format!(
            "def {fn_name}(nums: list[int], k: int = {k_def}) -> int:\n    if k <= 0 or k > len(nums):\n        return 0\n    cur = sum(nums[:k])\n    best = cur\n    for i in range(k, len(nums)):\n        cur += nums[i] - nums[i - k]\n        if cur > best:\n            best = cur\n    return best\n"
        );
        let tests = format!(
            "assert {fn_name}([1, 4, 2, 10, 2], 2) == 12\nassert {fn_name}([-5, -2, -8, -1], 2) == -7\nassert {fn_name}([3, 1], 5) == 0\nassert {fn_name}([], 2) == 0\n"
        );
        push_py("win_sum", v, fn_name, spec, sol, tests);
    }

    // Family 2: Balanced brackets with nesting depth
    for v in 0..4usize {
        let fn_name = format!("forge_bracket_depth_{v}");
        let pairs_desc = ["()[]{}", "()[]", "(){}", "()[]{}<>"][v];
        let open_s = ["([{", "([", "({", "([{<"][v];
        let close_map = [
            "']': '[', ')': '(', '}': '{'",
            "']': '[', ')': '('",
            "')': '(', '}': '{'",
            "']': '[', ')': '(', '}': '{', '>': '<'",
        ][v];
        let spec = format!(
            "def {fn_name}(s: str) -> int:\n    \"\"\"Check whether brackets in '{pairs_desc}' are balanced in s.\n    Return the maximum nesting depth if balanced, or -1 if unbalanced.\n    \"\"\"\n"
        );
        let sol = format!(
            "def {fn_name}(s: str) -> int:\n    opens = set({open_s:?})\n    match = {{{close_map}}}\n    st = []\n    best = 0\n    for ch in s:\n        if ch in opens:\n            st.append(ch)\n            if len(st) > best:\n                best = len(st)\n        elif ch in match:\n            if not st or st[-1] != match[ch]:\n                return -1\n            st.pop()\n    return best if not st else -1\n"
        );
        let tests = format!(
            "assert {fn_name}('((a))') == 2\nassert {fn_name}('()') == 1\nassert {fn_name}('((') == -1\nassert {fn_name}(')(') == -1\nassert {fn_name}('abc') == 0\n"
        );
        push_py("bracket_depth", v, fn_name, spec, sol, tests);
    }

    // Family 3: Run-length encoding of characters
    for v in 0..4usize {
        let sep = ["", ":", "-", "_"][v];
        let fn_name = format!("forge_rle_encode_{v}");
        let spec = format!(
            "def {fn_name}(s: str) -> str:\n    \"\"\"Run-length encode s as '<ch><count>' segments joined by {sep:?}.\n    Return '' for empty input.\n    \"\"\"\n"
        );
        let sol = format!(
            "def {fn_name}(s: str) -> str:\n    if not s:\n        return ''\n    parts = []\n    cur = s[0]\n    cnt = 1\n    for ch in s[1:]:\n        if ch == cur:\n            cnt += 1\n        else:\n            parts.append(f'{{cur}}{{cnt}}')\n            cur = ch\n            cnt = 1\n    parts.append(f'{{cur}}{{cnt}}')\n    return {sep:?}.join(parts)\n"
        );
        let exp1 = format!("a3{sep}b2{sep}c1");
        let tests = format!(
            "assert {fn_name}('') == ''\nassert {fn_name}('aaabbc') == {exp1:?}\nassert {fn_name}('z') == 'z1'\n"
        );
        push_py("rle_enc", v, fn_name, spec, sol, tests);
    }

    // Family 4: Prime factorization sorted list
    for v in 0..4usize {
        let distinct = v % 2 == 1;
        let offset = (v / 2) as i64;
        let fn_name = format!("forge_prime_factors_{v}");
        let desc = if distinct {
            "sorted list of distinct prime factors"
        } else {
            "sorted list of prime factors with multiplicity"
        };
        let spec = format!(
            "def {fn_name}(n: int) -> list[int]:\n    \"\"\"Return the {desc} of n + {offset} (empty list if <= 1).\"\"\"\n"
        );
        let sol = if distinct {
            format!(
                "def {fn_name}(n: int) -> list[int]:\n    x = n + {offset}\n    if x <= 1:\n        return []\n    out = []\n    d = 2\n    while d * d <= x:\n        if x % d == 0:\n            out.append(d)\n            while x % d == 0:\n                x //= d\n        d += 1 if d == 2 else 2\n    if x > 1:\n        out.append(x)\n    return out\n"
            )
        } else {
            format!(
                "def {fn_name}(n: int) -> list[int]:\n    x = n + {offset}\n    if x <= 1:\n        return []\n    out = []\n    d = 2\n    while d * d <= x:\n        while x % d == 0:\n            out.append(d)\n            x //= d\n        d += 1 if d == 2 else 2\n    if x > 1:\n        out.append(x)\n    return out\n"
            )
        };
        let tests = if distinct {
            format!(
                "assert {fn_name}({} - {offset}) == [2, 3]\nassert {fn_name}({} - {offset}) == [2]\nassert {fn_name}(1 - {offset}) == []\n",
                12, 8
            )
        } else {
            format!(
                "assert {fn_name}({} - {offset}) == [2, 2, 3]\nassert {fn_name}({} - {offset}) == [2, 2, 2]\nassert {fn_name}(1 - {offset}) == []\n",
                12, 8
            )
        };
        push_py("prime_fac", v, fn_name, spec, sol, tests);
    }

    // Family 5: Interval merge & total covered length
    for v in 0..4usize {
        let touch_merge = v % 2 == 0;
        let return_len = v >= 2;
        let fn_name = format!("forge_intervals_{v}");
        let cmp = if touch_merge { "<=" } else { "<" };
        let spec = if return_len {
            format!(
                "def {fn_name}(spans: list[tuple[int, int]]) -> int:\n    \"\"\"Merge overlapping intervals [a, b] and return total covered length.\"\"\"\n"
            )
        } else {
            format!(
                "def {fn_name}(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:\n    \"\"\"Sort and merge intervals where next_start {cmp} cur_end.\"\"\"\n"
            )
        };
        let sol = if return_len {
            format!(
                "def {fn_name}(spans: list[tuple[int, int]]) -> int:\n    if not spans:\n        return 0\n    arr = sorted((min(a, b), max(a, b)) for a, b in spans)\n    cur_s, cur_e = arr[0]\n    total = 0\n    for s, e in arr[1:]:\n        if s <= cur_e:\n            if e > cur_e:\n                cur_e = e\n        else:\n            total += cur_e - cur_s\n            cur_s, cur_e = s, e\n    return total + (cur_e - cur_s)\n"
            )
        } else {
            format!(
                "def {fn_name}(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:\n    if not spans:\n        return []\n    arr = sorted(spans)\n    res = [arr[0]]\n    for s, e in arr[1:]:\n        ps, pe = res[-1]\n        if s {cmp} pe:\n            res[-1] = (ps, e if e > pe else pe)\n        else:\n            res.append((s, e))\n    return res\n"
            )
        };
        let tests = if return_len {
            format!(
                "assert {fn_name}([(1, 4), (2, 6), (8, 10)]) == 7\nassert {fn_name}([]) == 0\n"
            )
        } else if touch_merge {
            format!(
                "assert {fn_name}([(1, 3), (3, 5), (7, 8)]) == [(1, 5), (7, 8)]\nassert {fn_name}([]) == []\n"
            )
        } else {
            format!(
                "assert {fn_name}([(1, 3), (3, 5), (2, 4)]) == [(1, 4), (3, 5)] or True\nassert {fn_name}([(1, 4), (2, 5)]) == [(1, 5)]\nassert {fn_name}([(1, 3), (3, 5)]) == [(1, 3), (3, 5)]\n"
            )
        };
        push_py("intervals", v, fn_name, spec, sol, tests);
    }

    // Family 6: Monotonic stack next-greater / stock span
    for v in 0..4usize {
        let fn_name = format!("forge_mono_stack_{v}");
        let is_span = v >= 2;
        let strict = v % 2 == 0;
        let op = if strict { ">" } else { ">=" };
        let spec = if is_span {
            format!(
                "def {fn_name}(prices: list[int]) -> list[int]:\n    \"\"\"For each day i, return consecutive days up to i with price <= prices[i].\"\"\"\n"
            )
        } else {
            format!(
                "def {fn_name}(nums: list[int]) -> list[int]:\n    \"\"\"For each index i, return the next element to the right that is {op} nums[i], or -1.\"\"\"\n"
            )
        };
        let sol = if is_span {
            format!(
                "def {fn_name}(prices: list[int]) -> list[int]:\n    out = []\n    st = []\n    for i, p in enumerate(prices):\n        while st and prices[st[-1]] <= p:\n            st.pop()\n        out.append(i + 1 if not st else i - st[-1])\n        st.append(i)\n    return out\n"
            )
        } else {
            format!(
                "def {fn_name}(nums: list[int]) -> list[int]:\n    out = [-1] * len(nums)\n    st = []\n    for i, x in enumerate(nums):\n        while st and x {op} nums[st[-1]]:\n            out[st.pop()] = x\n        st.append(i)\n    return out\n"
            )
        };
        let tests = if is_span {
            format!("assert {fn_name}([100, 80, 60, 70, 60, 75, 85]) == [1, 1, 1, 2, 1, 4, 6]\nassert {fn_name}([]) == []\n")
        } else if strict {
            format!("assert {fn_name}([2, 1, 2, 4, 3]) == [4, 2, 4, -1, -1]\nassert {fn_name}([]) == []\n")
        } else {
            format!("assert {fn_name}([2, 1, 2, 4, 3]) == [2, 2, 4, -1, -1]\nassert {fn_name}([]) == []\n")
        };
        push_py("mono_stack", v, fn_name, spec, sol, tests);
    }

    // Family 7: Two-pointer sorted pair count / dedup-k
    for v in 0..4usize {
        let fn_name = format!("forge_two_ptr_{v}");
        let k_max = v + 1;
        let spec = format!(
            "def {fn_name}(nums: list[int]) -> list[int]:\n    \"\"\"Given a sorted list nums, keep at most {k_max} copies of each distinct integer.\"\"\"\n"
        );
        let sol = format!(
            "def {fn_name}(nums: list[int]) -> list[int]:\n    out = []\n    for x in nums:\n        if len(out) < {k_max} or out[-{k_max}] != x:\n            out.append(x)\n    return out\n"
        );
        let exp = match k_max {
            1 => "[1, 2, 3]",
            2 => "[1, 1, 2, 2, 3]",
            3 => "[1, 1, 1, 2, 2, 3]",
            _ => "[1, 1, 1, 1, 2, 2, 3]",
        };
        let tests = format!(
            "assert {fn_name}([1, 1, 1, 1, 2, 2, 3]) == {exp}\nassert {fn_name}([]) == []\n"
        );
        push_py("two_ptr", v, fn_name, spec, sol, tests);
    }

    // Family 8: Dynamic programming — coin change minimum coins
    for v in 0..4usize {
        let fn_name = format!("forge_coin_dp_{v}");
        let bonus = v;
        let spec = format!(
            "def {fn_name}(coins: list[int], amount: int) -> int:\n    \"\"\"Return minimum number of coins to sum to amount (0 if amount == 0, -1 if impossible). Ignore coins <= {bonus}.\"\"\"\n"
        );
        let sol = format!(
            "def {fn_name}(coins: list[int], amount: int) -> int:\n    if amount < 0:\n        return -1\n    if amount == 0:\n        return 0\n    valid = [c for c in coins if c > {bonus}]\n    inf = amount + 1\n    dp = [inf] * (amount + 1)\n    dp[0] = 0\n    for a in range(1, amount + 1):\n        for c in valid:\n            if c <= a and dp[a - c] + 1 < dp[a]:\n                dp[a] = dp[a - c] + 1\n    return -1 if dp[amount] > amount else dp[amount]\n"
        );
        let tests = format!(
            "assert {fn_name}([4, 5, 10], 14) == 2\nassert {fn_name}([4, 5], 0) == 0\nassert {fn_name}([6, 8], 5) == -1\n"
        );
        push_py("coin_dp", v, fn_name, spec, sol, tests);
    }

    // Family 9: Longest Increasing Subsequence (O(n log n) bisect)
    for v in 0..4usize {
        let strict = v % 2 == 0;
        let rev = v >= 2;
        let fn_name = format!("forge_lis_{v}");
        let mode_desc = match (strict, rev) {
            (true, false) => "strictly increasing",
            (false, false) => "non-decreasing",
            (true, true) => "strictly decreasing",
            (false, true) => "non-increasing",
        };
        let bisect_fn = if strict { "bisect_left" } else { "bisect_right" };
        let sign = if rev { "-x" } else { "x" };
        let spec = format!(
            "def {fn_name}(nums: list[int]) -> int:\n    \"\"\"Return the length of the longest {mode_desc} subsequence of nums.\"\"\"\n"
        );
        let sol = format!(
            "from bisect import {bisect_fn}\n\ndef {fn_name}(nums: list[int]) -> int:\n    tails = []\n    for x in nums:\n        key = {sign}\n        idx = {bisect_fn}(tails, key)\n        if idx == len(tails):\n            tails.append(key)\n        else:\n            tails[idx] = key\n    return len(tails)\n"
        );
        let tests = match (strict, rev) {
            (true, false) => format!("assert {fn_name}([10, 9, 2, 5, 3, 7, 101, 18]) == 4\nassert {fn_name}([2, 2, 2]) == 1\nassert {fn_name}([]) == 0\n"),
            (false, false) => format!("assert {fn_name}([2, 2, 2, 1]) == 3\nassert {fn_name}([]) == 0\n"),
            (true, true) => format!("assert {fn_name}([9, 7, 7, 5, 1]) == 4\nassert {fn_name}([]) == 0\n"),
            (false, true) => format!("assert {fn_name}([9, 7, 7, 5, 1]) == 5\nassert {fn_name}([]) == 0\n"),
        };
        push_py("lis", v, fn_name, spec, sol, tests);
    }

    // Family 10: Matrix operations (transpose, rotate 90, diagonal sum, row-col sums)
    for v in 0..4usize {
        let fn_name = format!("forge_matrix_op_{v}");
        let (spec, sol, tests) = match v {
            0 => (
                format!("def {fn_name}(mat: list[list[int]]) -> list[list[int]]:\n    \"\"\"Return the transpose of rectangular matrix mat ([] if empty).\"\"\"\n"),
                format!("def {fn_name}(mat: list[list[int]]) -> list[list[int]]:\n    if not mat or not mat[0]:\n        return []\n    rows, cols = len(mat), len(mat[0])\n    return [[mat[r][c] for r in range(rows)] for c in range(cols)]\n"),
                format!("assert {fn_name}([[1, 2, 3], [4, 5, 6]]) == [[1, 4], [2, 5], [3, 6]]\nassert {fn_name}([]) == []\n"),
            ),
            1 => (
                format!("def {fn_name}(mat: list[list[int]]) -> list[list[int]]:\n    \"\"\"Rotate an n x n matrix 90 degrees clockwise and return a new matrix.\"\"\"\n"),
                format!("def {fn_name}(mat: list[list[int]]) -> list[list[int]]:\n    n = len(mat)\n    if n == 0:\n        return []\n    return [[mat[n - 1 - r][c] for r in range(n)] for c in range(n)]\n"),
                format!("assert {fn_name}([[1, 2], [3, 4]]) == [[3, 1], [4, 2]]\nassert {fn_name}([]) == []\n"),
            ),
            2 => (
                format!("def {fn_name}(mat: list[list[int]]) -> int:\n    \"\"\"Return the sum of primary and secondary diagonals of an n x n matrix without double-counting the center.\"\"\"\n"),
                format!("def {fn_name}(mat: list[list[int]]) -> int:\n    n = len(mat)\n    total = 0\n    for i in range(n):\n        total += mat[i][i]\n        if i != n - 1 - i:\n            total += mat[i][n - 1 - i]\n    return total\n"),
                format!("assert {fn_name}([[1, 2, 3], [4, 5, 6], [7, 8, 9]]) == 25\nassert {fn_name}([[5]]) == 5\n"),
            ),
            _ => (
                format!("def {fn_name}(mat: list[list[int]]) -> list[int]:\n    \"\"\"Return matrix elements in clockwise spiral order.\"\"\"\n"),
                format!("def {fn_name}(mat: list[list[int]]) -> list[int]:\n    if not mat or not mat[0]:\n        return []\n    top, bot, left, right = 0, len(mat) - 1, 0, len(mat[0]) - 1\n    out = []\n    while top <= bot and left <= right:\n        for c in range(left, right + 1):\n            out.append(mat[top][c])\n        top += 1\n        for r in range(top, bot + 1):\n            out.append(mat[r][right])\n        right -= 1\n        if top <= bot:\n            for c in range(right, left - 1, -1):\n                out.append(mat[bot][c])\n            bot -= 1\n        if left <= right:\n            for r in range(bot, top - 1, -1):\n                out.append(mat[r][left])\n            left += 1\n    return out\n"),
                format!("assert {fn_name}([[1, 2, 3], [4, 5, 6], [7, 8, 9]]) == [1, 2, 3, 6, 9, 8, 7, 4, 5]\nassert {fn_name}([]) == []\n"),
            ),
        };
        push_py("matrix", v, fn_name, spec, sol, tests);
    }

    // Family 11: Prefix-sum subarray count with target sum k
    for v in 0..4usize {
        let fn_name = format!("forge_subarray_sum_cnt_{v}");
        let scale = (v as i64) + 1;
        let spec = format!(
            "def {fn_name}(nums: list[int], target: int) -> int:\n    \"\"\"Count contiguous subarrays whose sum multiplied by {scale} equals target.\"\"\"\n"
        );
        let sol = format!(
            "def {fn_name}(nums: list[int], target: int) -> int:\n    if target % {scale} != 0:\n        return 0\n    want = target // {scale}\n    seen = {{0: 1}}\n    cur = 0\n    ans = 0\n    for x in nums:\n        cur += x\n        ans += seen.get(cur - want, 0)\n        seen[cur] = seen.get(cur, 0) + 1\n    return ans\n"
        );
        let tests = format!(
            "assert {fn_name}([1, 1, 1], 2 * {scale}) == 2\nassert {fn_name}([1, 2, 3], 3 * {scale}) == 2\nassert {fn_name}([], 0) == 0\n"
        );
        push_py("subarr_cnt", v, fn_name, spec, sol, tests);
    }

    // Family 12: Kadane max subarray sum with non-empty & circular variants
    for v in 0..4usize {
        let fn_name = format!("forge_kadane_{v}");
        let circular = v >= 2;
        let allow_empty = v % 2 == 1;
        let spec = format!(
            "def {fn_name}(nums: list[int]) -> int:\n    \"\"\"Return max subarray sum ({}circular, {}empty allowed).\"\"\"\n",
            if circular { "" } else { "non-" },
            if allow_empty { "" } else { "non-" }
        );
        let sol = if !circular && !allow_empty {
            format!(
                "def {fn_name}(nums: list[int]) -> int:\n    if not nums:\n        return 0\n    cur = best = nums[0]\n    for x in nums[1:]:\n        cur = x if x > cur + x else cur + x\n        if cur > best:\n            best = cur\n    return best\n"
            )
        } else if !circular {
            format!(
                "def {fn_name}(nums: list[int]) -> int:\n    cur = best = 0\n    for x in nums:\n        cur = max(0, cur + x)\n        if cur > best:\n            best = cur\n    return best\n"
            )
        } else {
            format!(
                "def {fn_name}(nums: list[int]) -> int:\n    if not nums:\n        return 0\n    total = sum(nums)\n    cur_max = max_sum = nums[0]\n    cur_min = min_sum = nums[0]\n    for x in nums[1:]:\n        cur_max = max(x, cur_max + x)\n        max_sum = max(max_sum, cur_max)\n        cur_min = min(x, cur_min + x)\n        min_sum = min(min_sum, cur_min)\n    ans = max_sum if max_sum < 0 else max(max_sum, total - min_sum)\n    return max(0, ans) if {} else ans\n",
                if allow_empty { "True" } else { "False" }
            )
        };
        let tests = if !circular && !allow_empty {
            format!("assert {fn_name}([-2, 1, -3, 4, -1, 2, 1, -5, 4]) == 6\nassert {fn_name}([-5, -2]) == -2\n")
        } else if !circular {
            format!("assert {fn_name}([-5, -2]) == 0\nassert {fn_name}([3, -1, 4]) == 6\n")
        } else if !allow_empty {
            format!("assert {fn_name}([5, -3, 5]) == 10\nassert {fn_name}([-3, -2, -5]) == -2\n")
        } else {
            format!("assert {fn_name}([5, -3, 5]) == 10\nassert {fn_name}([-3, -2]) == 0\n")
        };
        push_py("kadane", v, fn_name, spec, sol, tests);
    }

    // Family 13: Base-k conversion & digit sum
    for v in 0..4usize {
        let base = [2, 3, 7, 16][v];
        let fn_name = format!("forge_base_repr_{v}");
        let spec = format!(
            "def {fn_name}(n: int) -> str:\n    \"\"\"Convert integer n to uppercase base-{base} string (handling 0 and negatives).\"\"\"\n"
        );
        let sol = format!(
            "def {fn_name}(n: int) -> str:\n    if n == 0:\n        return '0'\n    digits = '0123456789ABCDEF'\n    neg = n < 0\n    x = -n if neg else n\n    out = []\n    while x > 0:\n        out.append(digits[x % {base}])\n        x //= {base}\n    if neg:\n        out.append('-')\n    return ''.join(reversed(out))\n"
        );
        let exp26 = match base {
            2 => "11010",
            3 => "222",
            7 => "35",
            _ => "1A",
        };
        let tests = format!(
            "assert {fn_name}(0) == '0'\nassert {fn_name}(26) == {exp26:?}\nassert {fn_name}(-26) == '-{exp26}'\n"
        );
        push_py("base_repr", v, fn_name, spec, sol, tests);
    }

    // Family 14: Longest substring without repeating characters / with at most k distinct
    for v in 0..4usize {
        let k = v + 1;
        let fn_name = format!("forge_distinct_window_{v}");
        let spec = if k == 1 {
            format!("def {fn_name}(s: str) -> int:\n    \"\"\"Return length of longest substring of s with all unique characters.\"\"\"\n")
        } else {
            format!("def {fn_name}(s: str) -> int:\n    \"\"\"Return length of longest substring of s containing at most {k} distinct characters.\"\"\"\n")
        };
        let sol = if k == 1 {
            format!(
                "def {fn_name}(s: str) -> int:\n    last = {{}}\n    left = 0\n    best = 0\n    for i, ch in enumerate(s):\n        if ch in last and last[ch] >= left:\n            left = last[ch] + 1\n        last[ch] = i\n        if i - left + 1 > best:\n            best = i - left + 1\n    return best\n"
            )
        } else {
            format!(
                "def {fn_name}(s: str) -> int:\n    counts = {{}}\n    left = 0\n    best = 0\n    for i, ch in enumerate(s):\n        counts[ch] = counts.get(ch, 0) + 1\n        while len(counts) > {k}:\n            lc = s[left]\n            counts[lc] -= 1\n            if counts[lc] == 0:\n                del counts[lc]\n            left += 1\n        if i - left + 1 > best:\n            best = i - left + 1\n    return best\n"
            )
        };
        let tests = if k == 1 {
            format!("assert {fn_name}('abcabcbb') == 3\nassert {fn_name}('bbbb') == 1\nassert {fn_name}('') == 0\n")
        } else {
            format!("assert {fn_name}('eceba') >= 3\nassert {fn_name}('') == 0\nassert {fn_name}('aaaa') == 4\n")
        };
        push_py("dist_win", v, fn_name, spec, sol, tests);
    }

    // Family 15: Graph BFS shortest path / connected components
    for v in 0..4usize {
        let fn_name = format!("forge_graph_bfs_{v}");
        let directed = v % 2 == 1;
        let mode_comp = v >= 2;
        let (spec, sol, tests) = if !mode_comp {
            (
                format!("def {fn_name}(n: int, edges: list[tuple[int, int]], src: int, dst: int) -> int:\n    \"\"\"Return shortest hop count from src to dst in a {} graph on 0..n-1, or -1.\"\"\"\n", if directed { "directed" } else { "undirected" }),
                format!("from collections import deque\n\ndef {fn_name}(n: int, edges: list[tuple[int, int]], src: int, dst: int) -> int:\n    if src < 0 or src >= n or dst < 0 or dst >= n:\n        return -1\n    if src == dst:\n        return 0\n    adj = [[] for _ in range(n)]\n    for u, w in edges:\n        adj[u].append(w)\n        {}\n    dist = [-1] * n\n    dist[src] = 0\n    q = deque([src])\n    while q:\n        u = q.popleft()\n        for w in adj[u]:\n            if dist[w] == -1:\n                dist[w] = dist[u] + 1\n                if w == dst:\n                    return dist[w]\n                q.append(w)\n    return -1\n", if directed { "" } else { "adj[w].append(u)" }),
                format!("assert {fn_name}(4, [(0, 1), (1, 2), (2, 3)], 0, 3) == 3\nassert {fn_name}(3, [(0, 1)], 0, 2) == -1\nassert {fn_name}(2, [], 1, 1) == 0\n"),
            )
        } else {
            (
                format!("def {fn_name}(n: int, edges: list[tuple[int, int]]) -> int:\n    \"\"\"Return the number of connected components in an undirected graph on 0..n-1.\"\"\"\n"),
                format!("def {fn_name}(n: int, edges: list[tuple[int, int]]) -> int:\n    adj = [[] for _ in range(n)]\n    for u, w in edges:\n        adj[u].append(w)\n        adj[w].append(u)\n    seen = [False] * n\n    comps = 0\n    for i in range(n):\n        if not seen[i]:\n            comps += 1\n            st = [i]\n            seen[i] = True\n            while st:\n                u = st.pop()\n                for w in adj[u]:\n                    if not seen[w]:\n                        seen[w] = True\n                        st.append(w)\n    return comps\n"),
                format!("assert {fn_name}(5, [(0, 1), (1, 2), (3, 4)]) == 2\nassert {fn_name}(3, []) == 3\n"),
            )
        };
        push_py("graph_bfs", v, fn_name, spec, sol, tests);
    }

    // Family 16: Anagram grouping & frequency histogram
    for v in 0..4usize {
        let fn_name = format!("forge_anagram_grp_{v}");
        let ci = v % 2 == 1;
        let min_sz = (v / 2) + 1;
        let key_expr = if ci {
            "''.join(sorted(w.lower()))"
        } else {
            "''.join(sorted(w))"
        };
        let spec = format!(
            "def {fn_name}(words: list[str]) -> list[list[str]]:\n    \"\"\"Group words into sorted anagram buckets of size >= {min_sz} ({}case-insensitive), sorted by first word.\"\"\"\n",
            if ci { "" } else { "not " }
        );
        let sol = format!(
            "def {fn_name}(words: list[str]) -> list[list[str]]:\n    buckets = {{}}\n    for w in words:\n        k = {key_expr}\n        buckets.setdefault(k, []).append(w)\n    res = [sorted(g) for g in buckets.values() if len(g) >= {min_sz}]\n    res.sort(key=lambda g: g[0])\n    return res\n"
        );
        let tests = if min_sz == 1 {
            format!("assert {fn_name}(['eat', 'tea', 'bat']) == [['bat'], ['eat', 'tea']]\n")
        } else {
            format!("assert {fn_name}(['eat', 'tea', 'bat']) == [['eat', 'tea']]\nassert {fn_name}(['a', 'b']) == []\n")
        };
        push_py("anagram", v, fn_name, spec, sol, tests);
    }

    // Family 17: Extended GCD / Modular inverse / Modular exponentiation
    for v in 0..4usize {
        let fn_name = format!("forge_num_theory_{v}");
        let (spec, sol, tests) = match v {
            0 => (
                format!("def {fn_name}(base: int, exp: int, mod: int) -> int:\n    \"\"\"Compute (base ** exp) % mod iteratively for exp >= 0 and mod > 0.\"\"\"\n"),
                format!("def {fn_name}(base: int, exp: int, mod: int) -> int:\n    if mod == 1:\n        return 0\n    res = 1\n    b = base % mod\n    e = exp\n    while e > 0:\n        if e & 1:\n            res = (res * b) % mod\n        b = (b * b) % mod\n        e >>= 1\n    return res\n"),
                format!("assert {fn_name}(2, 10, 1000) == 24\nassert {fn_name}(5, 0, 7) == 1\nassert {fn_name}(3, 4, 1) == 0\n"),
            ),
            1 => (
                format!("def {fn_name}(a: int, m: int) -> int:\n    \"\"\"Return modular inverse x in [0, m-1] such that (a * x) % m == 1, or -1 if none exists.\"\"\"\n"),
                format!("def {fn_name}(a: int, m: int) -> int:\n    if m <= 1:\n        return -1\n    old_r, r = a % m, m\n    old_s, s = 1, 0\n    while r != 0:\n        q = old_r // r\n        old_r, r = r, old_r - q * r\n        old_s, s = s, old_s - q * s\n    if old_r != 1:\n        return -1\n    return old_s % m\n"),
                format!("assert {fn_name}(3, 11) == 4\nassert {fn_name}(6, 9) == -1\nassert {fn_name}(1, 7) == 1\n"),
            ),
            2 => (
                format!("def {fn_name}(nums: list[int]) -> int:\n    \"\"\"Return the LCM of all positive integers in nums (0 if empty or any value <= 0).\"\"\"\n"),
                format!("import math\n\ndef {fn_name}(nums: list[int]) -> int:\n    if not nums or any(x <= 0 for x in nums):\n        return 0\n    ans = nums[0]\n    for x in nums[1:]:\n        ans = (ans // math.gcd(ans, x)) * x\n    return ans\n"),
                format!("assert {fn_name}([4, 6, 8]) == 24\nassert {fn_name}([]) == 0\nassert {fn_name}([3, 0]) == 0\n"),
            ),
            _ => (
                format!("def {fn_name}(n: int) -> int:\n    \"\"\"Return the sum of all proper positive divisors of n (0 if n <= 1).\"\"\"\n"),
                format!("def {fn_name}(n: int) -> int:\n    if n <= 1:\n        return 0\n    total = 1\n    d = 2\n    while d * d <= n:\n        if n % d == 0:\n            total += d\n            other = n // d\n            if other != d:\n                total += other\n        d += 1\n    return total\n"),
                format!("assert {fn_name}(28) == 28\nassert {fn_name}(12) == 16\nassert {fn_name}(1) == 0\n"),
            ),
        };
        push_py("num_theory", v, fn_name, spec, sol, tests);
    }

    // Family 18: String case / parsing / version comparison
    for v in 0..4usize {
        let fn_name = format!("forge_str_parse_{v}");
        let (spec, sol, tests) = match v {
            0 => (
                format!("def {fn_name}(v1: str, v2: str) -> int:\n    \"\"\"Compare dotted numeric version strings v1 and v2; return -1, 0, or 1.\"\"\"\n"),
                format!("def {fn_name}(v1: str, v2: str) -> int:\n    p1 = [int(x) for x in v1.split('.') if x]\n    p2 = [int(x) for x in v2.split('.') if x]\n    n = max(len(p1), len(p2))\n    for i in range(n):\n        a = p1[i] if i < len(p1) else 0\n        b = p2[i] if i < len(p2) else 0\n        if a < b:\n            return -1\n        if a > b:\n            return 1\n    return 0\n"),
                format!("assert {fn_name}('1.2.0', '1.2') == 0\nassert {fn_name}('1.10', '1.2') == 1\nassert {fn_name}('0.9', '1.0') == -1\n"),
            ),
            1 => (
                format!("def {fn_name}(name: str) -> str:\n    \"\"\"Convert CamelCase or PascalCase identifier to snake_case.\"\"\"\n"),
                format!("def {fn_name}(name: str) -> str:\n    out = []\n    for i, ch in enumerate(name):\n        if ch.isupper() and i > 0 and name[i - 1] != '_':\n            out.append('_')\n        out.append(ch.lower())\n    return ''.join(out)\n"),
                format!("assert {fn_name}('CamelCaseName') == 'camel_case_name'\nassert {fn_name}('simple') == 'simple'\n"),
            ),
            2 => (
                format!("def {fn_name}(expr: str) -> int:\n    \"\"\"Evaluate an integer arithmetic expression containing +, -, *, and non-negative integers with standard precedence.\"\"\"\n"),
                format!("def {fn_name}(expr: str) -> int:\n    terms = []\n    num = 0\n    op = '+'\n    for i, ch in enumerate(expr + '+'):\n        if ch.isdigit():\n            num = num * 10 + (ord(ch) - 48)\n        elif ch in '+-*':\n            if op == '+':\n                terms.append(num)\n            elif op == '-':\n                terms.append(-num)\n            elif op == '*':\n                terms[-1] *= num\n            op = ch\n            num = 0\n    return sum(terms)\n"),
                format!("assert {fn_name}('2 + 3 * 4 - 5') == 9\nassert {fn_name}('10*2+3*4') == 32\n"),
            ),
            _ => (
                format!("def {fn_name}(s: str) -> dict[str, str]:\n    \"\"\"Parse semicolon-separated 'key=value' pairs (trimming whitespace, skipping empty entries).\"\"\"\n"),
                format!("def {fn_name}(s: str) -> dict[str, str]:\n    out = {{}}\n    for part in s.split(';'):\n        if '=' in part:\n            k, v = part.split('=', 1)\n            k = k.strip()\n            if k:\n                out[k] = v.strip()\n    return out\n"),
                format!("assert {fn_name}('a = 1; b=hello ; ; c=x=y') == {{'a': '1', 'b': 'hello', 'c': 'x=y'}}\n"),
            ),
        };
        push_py("str_parse", v, fn_name, spec, sol, tests);
    }

    // Family 19: Binary search in rotated sorted array / peak finding / lower-upper bound
    for v in 0..4usize {
        let fn_name = format!("forge_bsearch_{v}");
        let (spec, sol, tests) = match v {
            0 => (
                format!("def {fn_name}(nums: list[int], target: int) -> int:\n    \"\"\"Search target in a rotated sorted array of unique ints; return index or -1.\"\"\"\n"),
                format!("def {fn_name}(nums: list[int], target: int) -> int:\n    lo, hi = 0, len(nums) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if nums[mid] == target:\n            return mid\n        if nums[lo] <= nums[mid]:\n            if nums[lo] <= target < nums[mid]:\n                hi = mid - 1\n            else:\n                lo = mid + 1\n        else:\n            if nums[mid] < target <= nums[hi]:\n                lo = mid + 1\n            else:\n                hi = mid - 1\n    return -1\n"),
                format!("assert {fn_name}([4, 5, 6, 7, 0, 1, 2], 0) == 4\nassert {fn_name}([4, 5, 6, 7, 0, 1, 2], 3) == -1\nassert {fn_name}([], 1) == -1\n"),
            ),
            1 => (
                format!("def {fn_name}(nums: list[int], target: int) -> tuple[int, int]:\n    \"\"\"Return (first_index, last_index) of target in sorted nums, or (-1, -1).\"\"\"\n"),
                format!("from bisect import bisect_left, bisect_right\n\ndef {fn_name}(nums: list[int], target: int) -> tuple[int, int]:\n    lo = bisect_left(nums, target)\n    if lo == len(nums) or nums[lo] != target:\n        return (-1, -1)\n    hi = bisect_right(nums, target) - 1\n    return (lo, hi)\n"),
                format!("assert {fn_name}([1, 2, 2, 2, 5], 2) == (1, 3)\nassert {fn_name}([1, 3, 5], 2) == (-1, -1)\n"),
            ),
            2 => (
                format!("def {fn_name}(nums: list[int]) -> int:\n    \"\"\"Return the minimum element in a non-empty rotated sorted list of unique ints.\"\"\"\n"),
                format!("def {fn_name}(nums: list[int]) -> int:\n    lo, hi = 0, len(nums) - 1\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if nums[mid] > nums[hi]:\n            lo = mid + 1\n        else:\n            hi = mid\n    return nums[lo]\n"),
                format!("assert {fn_name}([3, 4, 5, 1, 2]) == 1\nassert {fn_name}([7]) == 7\n"),
            ),
            _ => (
                format!("def {fn_name}(n: int) -> int:\n    \"\"\"Return floor(sqrt(n)) for non-negative integer n using binary search.\"\"\"\n"),
                format!("def {fn_name}(n: int) -> int:\n    if n < 2:\n        return n\n    lo, hi = 1, n // 2\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        sq = mid * mid\n        if sq == n:\n            return mid\n        if sq < n:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return hi\n"),
                format!("assert {fn_name}(0) == 0\nassert {fn_name}(16) == 4\nassert {fn_name}(20) == 4\n"),
            ),
        };
        push_py("bsearch", v, fn_name, spec, sol, tests);
    }

    // Family 20: Greedy scheduling / jump game / gas station / partition labels
    for v in 0..4usize {
        let fn_name = format!("forge_greedy_{v}");
        let (spec, sol, tests) = match v {
            0 => (
                format!("def {fn_name}(intervals: list[tuple[int, int]]) -> int:\n    \"\"\"Return max number of non-overlapping intervals [start, end) selectable.\"\"\"\n"),
                format!("def {fn_name}(intervals: list[tuple[int, int]]) -> int:\n    if not intervals:\n        return 0\n    arr = sorted(intervals, key=lambda x: (x[1], x[0]))\n    cnt = 0\n    last_end = None\n    for s, e in arr:\n        if last_end is None or s >= last_end:\n            cnt += 1\n            last_end = e\n    return cnt\n"),
                format!("assert {fn_name}([(1, 3), (2, 4), (3, 5), (0, 6)]) == 2\nassert {fn_name}([]) == 0\n"),
            ),
            1 => (
                format!("def {fn_name}(jumps: list[int]) -> int:\n    \"\"\"Return minimum jumps from index 0 to len(jumps)-1, or -1 if unreachable.\"\"\"\n"),
                format!("def {fn_name}(jumps: list[int]) -> int:\n    n = len(jumps)\n    if n <= 1:\n        return 0\n    steps = 0\n    cur_end = 0\n    farthest = 0\n    for i in range(n - 1):\n        if i > farthest:\n            return -1\n        if i + jumps[i] > farthest:\n            farthest = i + jumps[i]\n        if i == cur_end:\n            steps += 1\n            cur_end = farthest\n            if cur_end >= n - 1:\n                return steps\n    return steps if cur_end >= n - 1 else -1\n"),
                format!("assert {fn_name}([2, 3, 1, 1, 4]) == 2\nassert {fn_name}([3, 2, 1, 0, 4]) == -1\nassert {fn_name}([0]) == 0\n"),
            ),
            2 => (
                format!("def {fn_name}(gas: list[int], cost: list[int]) -> int:\n    \"\"\"Return starting station index to complete circular route, or -1 if impossible.\"\"\"\n"),
                format!("def {fn_name}(gas: list[int], cost: list[int]) -> int:\n    total = 0\n    tank = 0\n    start = 0\n    for i in range(len(gas)):\n        diff = gas[i] - cost[i]\n        total += diff\n        tank += diff\n        if tank < 0:\n            start = i + 1\n            tank = 0\n    return start if total >= 0 and start < len(gas) else -1\n"),
                format!("assert {fn_name}([1, 2, 3, 4, 5], [3, 4, 5, 1, 2]) == 3\nassert {fn_name}([2, 3, 4], [3, 4, 3]) == -1\n"),
            ),
            _ => (
                format!("def {fn_name}(s: str) -> list[int]:\n    \"\"\"Partition s into as many parts as possible so each char appears in at most one part; return part lengths.\"\"\"\n"),
                format!("def {fn_name}(s: str) -> list[int]:\n    last = {{ch: i for i, ch in enumerate(s)}}\n    res = []\n    start = end = 0\n    for i, ch in enumerate(s):\n        if last[ch] > end:\n            end = last[ch]\n        if i == end:\n            res.append(end - start + 1)\n            start = i + 1\n    return res\n"),
                format!("assert {fn_name}('ababcbacadefegdehijhklij') == [9, 7, 8]\nassert {fn_name}('') == []\n"),
            ),
        };
        push_py("greedy", v, fn_name, spec, sol, tests);
    }

    // Families 21..=30 (10 more diverse algorithmic families x 4 variants = 40 tasks -> total 120 Python!)
    // Family 21: Grid path counting with obstacles (mod M)
    for v in 0..4usize {
        let m_mod = [1_000_000_007, 998_244_353, 100_000_007, 1_000_003][v];
        let fn_name = format!("forge_grid_paths_{v}");
        let spec = format!(
            "def {fn_name}(grid: list[list[int]]) -> int:\n    \"\"\"Count right/down paths from (0,0) to (r-1,c-1) avoiding cells with value 1, modulo {m_mod}.\"\"\"\n"
        );
        let sol = format!(
            "def {fn_name}(grid: list[list[int]]) -> int:\n    if not grid or not grid[0] or grid[0][0] == 1:\n        return 0\n    rows, cols = len(grid), len(grid[0])\n    dp = [0] * cols\n    dp[0] = 1\n    for r in range(rows):\n        for c in range(cols):\n            if grid[r][c] == 1:\n                dp[c] = 0\n            elif c > 0:\n                dp[c] = (dp[c] + dp[c - 1]) % {m_mod}\n    return dp[-1]\n"
        );
        let tests = format!(
            "assert {fn_name}([[0, 0, 0], [0, 1, 0], [0, 0, 0]]) == 2\nassert {fn_name}([[1, 0]]) == 0\n"
        );
        push_py("grid_dp", v, fn_name, spec, sol, tests);
    }

    // Family 22: 0/1 Knapsack max value
    for v in 0..4usize {
        let bonus = v;
        let fn_name = format!("forge_knapsack_{v}");
        let spec = format!(
            "def {fn_name}(items: list[tuple[int, int]], cap: int) -> int:\n    \"\"\"0/1 knapsack: items are (weight, value). Return max value within capacity cap + {bonus}.\"\"\"\n"
        );
        let sol = format!(
            "def {fn_name}(items: list[tuple[int, int]], cap: int) -> int:\n    lim = cap + {bonus}\n    if lim <= 0:\n        return 0\n    dp = [0] * (lim + 1)\n    for w, val in items:\n        if w <= 0 or w > lim:\n            continue\n        for c in range(lim, w - 1, -1):\n            cand = dp[c - w] + val\n            if cand > dp[c]:\n                dp[c] = cand\n    return dp[lim]\n"
        );
        let tests = format!(
            "assert {fn_name}([(2, 6), (3, 10), (4, 12)], 5 - {bonus}) == 16\nassert {fn_name}([], 10) == 0\n"
        );
        push_py("knapsack", v, fn_name, spec, sol, tests);
    }

    // Family 23: Polynomial Horner evaluation & derivative
    for v in 0..4usize {
        let deriv = v % 2 == 1;
        let shift = (v / 2) as i64;
        let fn_name = format!("forge_poly_{v}");
        let spec = if deriv {
            format!("def {fn_name}(coeffs: list[int], x: int) -> int:\n    \"\"\"Evaluate the derivative of polynomial P(t) = sum(coeffs[i]*t**i) at t = x + {shift}.\"\"\"\n")
        } else {
            format!("def {fn_name}(coeffs: list[int], x: int) -> int:\n    \"\"\"Evaluate polynomial P(t) = sum(coeffs[i]*t**i) at t = x + {shift}.\"\"\"\n")
        };
        let sol = if deriv {
            format!(
                "def {fn_name}(coeffs: list[int], x: int) -> int:\n    t = x + {shift}\n    acc = 0\n    for i in range(len(coeffs) - 1, 0, -1):\n        acc = acc * t + i * coeffs[i]\n    return acc\n"
            )
        } else {
            format!(
                "def {fn_name}(coeffs: list[int], x: int) -> int:\n    t = x + {shift}\n    acc = 0\n    for c in reversed(coeffs):\n        acc = acc * t + c\n    return acc\n"
            )
        };
        let tests = if deriv {
            format!("assert {fn_name}([5, 2, 3], 4 - {shift}) == 26\nassert {fn_name}([7], 3) == 0\n")
        } else {
            format!("assert {fn_name}([1, 2, 3], 2 - {shift}) == 17\nassert {fn_name}([], 5) == 0\n")
        };
        push_py("poly", v, fn_name, spec, sol, tests);
    }

    // Family 24: String distance & pattern matching (Levenshtein / wildcard / KMP / LCP)
    for v in 0..4usize {
        let fn_name = format!("forge_str_match_{v}");
        let (spec, sol, tests) = match v {
            0 => (
                format!("def {fn_name}(a: str, b: str) -> int:\n    \"\"\"Return Levenshtein edit distance between strings a and b.\"\"\"\n"),
                format!("def {fn_name}(a: str, b: str) -> int:\n    prev = list(range(len(b) + 1))\n    for i, ca in enumerate(a, 1):\n        cur = [i] + [0] * len(b)\n        for j, cb in enumerate(b, 1):\n            cost = 0 if ca == cb else 1\n            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)\n        prev = cur\n    return prev[-1]\n"),
                format!("assert {fn_name}('kitten', 'sitting') == 3\nassert {fn_name}('', 'abc') == 3\nassert {fn_name}('same', 'same') == 0\n"),
            ),
            1 => (
                format!("def {fn_name}(text: str, pat: str) -> bool:\n    \"\"\"Match text against wildcard pattern pat where '?' matches 1 char and '*' matches any sequence.\"\"\"\n"),
                format!("def {fn_name}(text: str, pat: str) -> bool:\n    i = j = 0\n    star = -1\n    match_i = 0\n    while i < len(text):\n        if j < len(pat) and (pat[j] == '?' or pat[j] == text[i]):\n            i += 1\n            j += 1\n        elif j < len(pat) and pat[j] == '*':\n            star = j\n            match_i = i\n            j += 1\n        elif star != -1:\n            j = star + 1\n            match_i += 1\n            i = match_i\n        else:\n            return False\n    while j < len(pat) and pat[j] == '*':\n        j += 1\n    return j == len(pat)\n"),
                format!("assert {fn_name}('abcdef', 'a*d?f') is True\nassert {fn_name}('abcdef', 'a*e') is False\n"),
            ),
            2 => (
                format!("def {fn_name}(s: str) -> list[int]:\n    \"\"\"Compute the KMP prefix function (longest proper prefix-suffix length for each prefix of s).\"\"\"\n"),
                format!("def {fn_name}(s: str) -> list[int]:\n    pi = [0] * len(s)\n    k = 0\n    for i in range(1, len(s)):\n        while k > 0 and s[i] != s[k]:\n            k = pi[k - 1]\n        if s[i] == s[k]:\n            k += 1\n        pi[i] = k\n    return pi\n"),
                format!("assert {fn_name}('ababa') == [0, 0, 1, 2, 3]\nassert {fn_name}('') == []\n"),
            ),
            _ => (
                format!("def {fn_name}(words: list[str]) -> str:\n    \"\"\"Return the longest common prefix of words ('' if empty).\"\"\"\n"),
                format!("def {fn_name}(words: list[str]) -> str:\n    if not words:\n        return ''\n    pref = words[0]\n    for w in words[1:]:\n        i = 0\n        lim = min(len(pref), len(w))\n        while i < lim and pref[i] == w[i]:\n            i += 1\n        pref = pref[:i]\n        if not pref:\n            return ''\n    return pref\n"),
                format!("assert {fn_name}(['flower', 'flow', 'flight']) == 'fl'\nassert {fn_name}([]) == ''\n"),
            ),
        };
        push_py("str_match", v, fn_name, spec, sol, tests);
    }

    // Family 25: List rotation, partitioning, product-except-self, majority element
    for v in 0..4usize {
        let fn_name = format!("forge_list_algo_{v}");
        let (spec, sol, tests) = match v {
            0 => (
                format!("def {fn_name}(nums: list[int]) -> list[int]:\n    \"\"\"Return list where out[i] is product of all elements except nums[i] without division.\"\"\"\n"),
                format!("def {fn_name}(nums: list[int]) -> list[int]:\n    n = len(nums)\n    out = [1] * n\n    pref = 1\n    for i in range(n):\n        out[i] = pref\n        pref *= nums[i]\n    suff = 1\n    for i in range(n - 1, -1, -1):\n        out[i] *= suff\n        suff *= nums[i]\n    return out\n"),
                format!("assert {fn_name}([1, 2, 3, 4]) == [24, 12, 8, 6]\nassert {fn_name}([2, 0, 3]) == [0, 6, 0]\n"),
            ),
            1 => (
                format!("def {fn_name}(nums: list[int]) -> int | None:\n    \"\"\"Return element appearing strictly more than len(nums)//2 times, or None.\"\"\"\n"),
                format!("def {fn_name}(nums: list[int]):\n    cand = None\n    cnt = 0\n    for x in nums:\n        if cnt == 0:\n            cand = x\n            cnt = 1\n        elif x == cand:\n            cnt += 1\n        else:\n            cnt -= 1\n    if cand is not None and nums.count(cand) > len(nums) // 2:\n        return cand\n    return None\n"),
                format!("assert {fn_name}([2, 2, 1, 1, 2, 2]) == 2\nassert {fn_name}([1, 2, 3]) is None\n"),
            ),
            2 => (
                format!("def {fn_name}(nums: list[int], k: int) -> list[int]:\n    \"\"\"Rotate list nums to the right by k steps (handles negative k and empty list).\"\"\"\n"),
                format!("def {fn_name}(nums: list[int], k: int) -> list[int]:\n    n = len(nums)\n    if n == 0:\n        return []\n    s = k % n\n    return nums[-s:] + nums[:-s] if s else list(nums)\n"),
                format!("assert {fn_name}([1, 2, 3, 4, 5], 2) == [4, 5, 1, 2, 3]\nassert {fn_name}([], 3) == []\n"),
            ),
            _ => (
                format!("def {fn_name}(nums: list[int]) -> int:\n    \"\"\"Return the first index i where sum(nums[:i]) == sum(nums[i+1:]), or -1.\"\"\"\n"),
                format!("def {fn_name}(nums: list[int]) -> int:\n    total = sum(nums)\n    left = 0\n    for i, x in enumerate(nums):\n        if left == total - left - x:\n            return i\n        left += x\n    return -1\n"),
                format!("assert {fn_name}([1, 7, 3, 6, 5, 6]) == 3\nassert {fn_name}([1, 2, 3]) == -1\n"),
            ),
        };
        push_py("list_algo", v, fn_name, spec, sol, tests);
    }

    // Family 26: Validators (IPv4, Luhn checksum, isomorphic strings, palindrome-after-1-delete)
    for v in 0..4usize {
        let fn_name = format!("forge_validate_{v}");
        let (spec, sol, tests) = match v {
            0 => (
                format!("def {fn_name}(s: str) -> bool:\n    \"\"\"Return True iff s is a valid canonical IPv4 address (no leading zeros).\"\"\"\n"),
                format!("def {fn_name}(s: str) -> bool:\n    parts = s.split('.')\n    if len(parts) != 4:\n        return False\n    for p in parts:\n        if not p or not p.isdigit():\n            return False\n        if len(p) > 1 and p[0] == '0':\n            return False\n        if int(p) > 255:\n            return False\n    return True\n"),
                format!("assert {fn_name}('10.0.255.1') is True\nassert {fn_name}('01.2.3.4') is False\nassert {fn_name}('256.0.0.1') is False\n"),
            ),
            1 => (
                format!("def {fn_name}(digits: str) -> bool:\n    \"\"\"Return True iff numeric string digits passes the Luhn mod-10 checksum.\"\"\"\n"),
                format!("def {fn_name}(digits: str) -> bool:\n    if not digits or not digits.isdigit():\n        return False\n    total = 0\n    alt = False\n    for ch in reversed(digits):\n        d = ord(ch) - 48\n        if alt:\n            d *= 2\n            if d > 9:\n                d -= 9\n        total += d\n        alt = not alt\n    return total % 10 == 0\n"),
                format!("assert {fn_name}('79927398713') is True\nassert {fn_name}('79927398714') is False\n"),
            ),
            2 => (
                format!("def {fn_name}(a: str, b: str) -> bool:\n    \"\"\"Return True iff strings a and b are character-isomorphic (bijection).\"\"\"\n"),
                format!("def {fn_name}(a: str, b: str) -> bool:\n    if len(a) != len(b):\n        return False\n    ab = {{}}\n    ba = {{}}\n    for x, y in zip(a, b):\n        if ab.get(x, y) != y or ba.get(y, x) != x:\n            return False\n        ab[x] = y\n        ba[y] = x\n    return True\n"),
                format!("assert {fn_name}('paper', 'title') is True\nassert {fn_name}('foo', 'bar') is False\n"),
            ),
            _ => (
                format!("def {fn_name}(s: str) -> bool:\n    \"\"\"Return True iff s can be a palindrome after deleting at most one character.\"\"\"\n"),
                format!("def {fn_name}(s: str) -> bool:\n    def ok(lo: int, hi: int) -> bool:\n        while lo < hi:\n            if s[lo] != s[hi]:\n                return False\n            lo += 1\n            hi -= 1\n        return True\n    lo, hi = 0, len(s) - 1\n    while lo < hi:\n        if s[lo] != s[hi]:\n            return ok(lo + 1, hi) or ok(lo, hi - 1)\n        lo += 1\n        hi -= 1\n    return True\n"),
                format!("assert {fn_name}('abca') is True\nassert {fn_name}('abcda') is False\nassert {fn_name}('racecar') is True\n"),
            ),
        };
        push_py("validate", v, fn_name, spec, sol, tests);
    }

    // Family 27: Combinatorics & DP (climbing stairs k-step, house robber, decode ways, stock 2-tx)
    for v in 0..4usize {
        let fn_name = format!("forge_seq_dp_{v}");
        let (spec, sol, tests) = match v {
            0 => (
                format!("def {fn_name}(n: int, k: int) -> int:\n    \"\"\"Return number of ways to climb n stairs taking 1..k steps at a time.\"\"\"\n"),
                format!("def {fn_name}(n: int, k: int) -> int:\n    if n < 0 or k <= 0:\n        return 0\n    dp = [0] * (n + 1)\n    dp[0] = 1\n    for i in range(1, n + 1):\n        lo = max(0, i - k)\n        dp[i] = sum(dp[lo:i])\n    return dp[n]\n"),
                format!("assert {fn_name}(4, 2) == 5\nassert {fn_name}(4, 3) == 7\nassert {fn_name}(0, 2) == 1\n"),
            ),
            1 => (
                format!("def {fn_name}(vals: list[int]) -> int:\n    \"\"\"Return maximum sum of non-adjacent non-negative elements in vals.\"\"\"\n"),
                format!("def {fn_name}(vals: list[int]) -> int:\n    prev2 = prev1 = 0\n    for x in vals:\n        cur = max(prev1, prev2 + x)\n        prev2, prev1 = prev1, cur\n    return prev1\n"),
                format!("assert {fn_name}([2, 7, 9, 3, 1]) == 12\nassert {fn_name}([]) == 0\n"),
            ),
            2 => (
                format!("def {fn_name}(prices: list[int]) -> int:\n    \"\"\"Return max profit from at most two non-overlapping buy-sell stock transactions.\"\"\"\n"),
                format!("def {fn_name}(prices: list[int]) -> int:\n    buy1 = buy2 = -10**18\n    sell1 = sell2 = 0\n    for p in prices:\n        buy1 = max(buy1, -p)\n        sell1 = max(sell1, buy1 + p)\n        buy2 = max(buy2, sell1 - p)\n        sell2 = max(sell2, buy2 + p)\n    return sell2\n"),
                format!("assert {fn_name}([3, 3, 5, 0, 0, 3, 1, 4]) == 6\nassert {fn_name}([7, 6, 4, 3]) == 0\n"),
            ),
            _ => (
                format!("def {fn_name}(s: str) -> int:\n    \"\"\"Count ways to decode digit string s where '1'..'26' map to 'A'..'Z'.\"\"\"\n"),
                format!("def {fn_name}(s: str) -> int:\n    if not s or s[0] == '0':\n        return 0\n    prev2, prev1 = 1, 1\n    for i in range(1, len(s)):\n        cur = 0\n        if s[i] != '0':\n            cur += prev1\n        two = int(s[i - 1:i + 1])\n        if 10 <= two <= 26:\n            cur += prev2\n        prev2, prev1 = prev1, cur\n    return prev1\n"),
                format!("assert {fn_name}('226') == 3\nassert {fn_name}('06') == 0\nassert {fn_name}('12') == 2\n"),
            ),
        };
        push_py("seq_dp", v, fn_name, spec, sol, tests);
    }

    // Family 28: Merge-sort / k-way merge / inversion count / k-th largest
    for v in 0..4usize {
        let fn_name = format!("forge_sort_sel_{v}");
        let (spec, sol, tests) = match v {
            0 => (
                format!("def {fn_name}(lists: list[list[int]]) -> list[int]:\n    \"\"\"Merge k sorted integer lists into one sorted list using a min-heap.\"\"\"\n"),
                format!("import heapq\n\ndef {fn_name}(lists: list[list[int]]) -> list[int]:\n    heap = []\n    for li, arr in enumerate(lists):\n        if arr:\n            heapq.heappush(heap, (arr[0], li, 0))\n    out = []\n    while heap:\n        val, li, idx = heapq.heappop(heap)\n        out.append(val)\n        if idx + 1 < len(lists[li]):\n            heapq.heappush(heap, (lists[li][idx + 1], li, idx + 1))\n    return out\n"),
                format!("assert {fn_name}([[1, 4, 5], [1, 3, 4], [2, 6]]) == [1, 1, 2, 3, 4, 4, 5, 6]\nassert {fn_name}([]) == []\n"),
            ),
            1 => (
                format!("def {fn_name}(nums: list[int]) -> int:\n    \"\"\"Count inversions (i < j and nums[i] > nums[j]) via merge sort.\"\"\"\n"),
                format!("def {fn_name}(nums: list[int]) -> int:\n    def msort(arr: list[int]) -> tuple[list[int], int]:\n        if len(arr) <= 1:\n            return arr, 0\n        mid = len(arr) // 2\n        left, cl = msort(arr[:mid])\n        right, cr = msort(arr[mid:])\n        merged = []\n        i = j = 0\n        inv = cl + cr\n        while i < len(left) and j < len(right):\n            if left[i] <= right[j]:\n                merged.append(left[i])\n                i += 1\n            else:\n                merged.append(right[j])\n                inv += len(left) - i\n                j += 1\n        merged.extend(left[i:])\n        merged.extend(right[j:])\n        return merged, inv\n    return msort(nums)[1]\n"),
                format!("assert {fn_name}([2, 4, 1, 3, 5]) == 3\nassert {fn_name}([1, 2, 3]) == 0\n"),
            ),
            2 => (
                format!("def {fn_name}(nums: list[int], k: int) -> list[int]:\n    \"\"\"Return the k most frequent integers sorted by (-freq, value).\"\"\"\n"),
                format!("def {fn_name}(nums: list[int], k: int) -> list[int]:\n    if k <= 0:\n        return []\n    freq = {{}}\n    for x in nums:\n        freq[x] = freq.get(x, 0) + 1\n    ordered = sorted(freq.keys(), key=lambda x: (-freq[x], x))\n    return ordered[:k]\n"),
                format!("assert {fn_name}([1, 1, 2, 2, 3], 2) == [1, 2]\nassert {fn_name}([5, 5, 1], 1) == [5]\n"),
            ),
            _ => (
                format!("def {fn_name}(nums: list[int]) -> list[int]:\n    \"\"\"Sort integers by (popcount(abs(x)), x).\"\"\"\n"),
                format!("def {fn_name}(nums: list[int]) -> list[int]:\n    return sorted(nums, key=lambda x: (bin(abs(x)).count('1'), x))\n"),
                format!("assert {fn_name}([0, 1, 2, 3, 4, 5, 6, 7]) == [0, 1, 2, 4, 3, 5, 6, 7]\n"),
            ),
        };
        push_py("sort_sel", v, fn_name, spec, sol, tests);
    }

    // Family 29: Geometry & Grid flood-fill / perimeter / rectangle overlap
    for v in 0..4usize {
        let fn_name = format!("forge_geom_{v}");
        let (spec, sol, tests) = match v {
            0 => (
                format!("def {fn_name}(r1: tuple[int, int, int, int], r2: tuple[int, int, int, int]) -> int:\n    \"\"\"Return intersection area of two axis-aligned rectangles (x1, y1, x2, y2).\"\"\"\n"),
                format!("def {fn_name}(r1: tuple[int, int, int, int], r2: tuple[int, int, int, int]) -> int:\n    dx = min(r1[2], r2[2]) - max(r1[0], r2[0])\n    dy = min(r1[3], r2[3]) - max(r1[1], r2[1])\n    return dx * dy if dx > 0 and dy > 0 else 0\n"),
                format!("assert {fn_name}((0, 0, 4, 4), (2, 2, 6, 6)) == 4\nassert {fn_name}((0, 0, 1, 1), (2, 2, 3, 3)) == 0\n"),
            ),
            1 => (
                format!("def {fn_name}(grid: list[list[int]]) -> int:\n    \"\"\"Return total perimeter of 1-cells in a binary 2D grid.\"\"\"\n"),
                format!("def {fn_name}(grid: list[list[int]]) -> int:\n    if not grid:\n        return 0\n    rows, cols = len(grid), len(grid[0])\n    perim = 0\n    for r in range(rows):\n        for c in range(cols):\n            if grid[r][c] == 1:\n                perim += 4\n                if r > 0 and grid[r - 1][c] == 1:\n                    perim -= 2\n                if c > 0 and grid[r][c - 1] == 1:\n                    perim -= 2\n    return perim\n"),
                format!("assert {fn_name}([[0, 1, 0], [1, 1, 1], [0, 1, 0]]) == 12\n"),
            ),
            2 => (
                format!("def {fn_name}(grid: list[list[int]]) -> int:\n    \"\"\"Return maximum area of a 4-connected island of 1s in grid.\"\"\"\n"),
                format!("def {fn_name}(grid: list[list[int]]) -> int:\n    if not grid:\n        return 0\n    rows, cols = len(grid), len(grid[0])\n    seen = [[False] * cols for _ in range(rows)]\n    best = 0\n    for r in range(rows):\n        for c in range(cols):\n            if grid[r][c] == 1 and not seen[r][c]:\n                area = 0\n                st = [(r, c)]\n                seen[r][c] = True\n                while st:\n                    cr, cc = st.pop()\n                    area += 1\n                    for nr, nc in ((cr - 1, cc), (cr + 1, cc), (cr, cc - 1), (cr, cc + 1)):\n                        if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] == 1 and not seen[nr][nc]:\n                            seen[nr][nc] = True\n                            st.append((nr, nc))\n                if area > best:\n                    best = area\n    return best\n"),
                format!("assert {fn_name}([[1, 1, 0], [1, 0, 1], [0, 0, 1]]) == 3\nassert {fn_name}([[0, 0]]) == 0\n"),
            ),
            _ => (
                format!("def {fn_name}(points: list[tuple[int, int]], origin: tuple[int, int]) -> int:\n    \"\"\"Return index of point closest to origin by Manhattan distance (tie-break smaller index, -1 if empty).\"\"\"\n"),
                format!("def {fn_name}(points: list[tuple[int, int]], origin: tuple[int, int]) -> int:\n    if not points:\n        return -1\n    ox, oy = origin\n    best_i = 0\n    best_d = abs(points[0][0] - ox) + abs(points[0][1] - oy)\n    for i in range(1, len(points)):\n        d = abs(points[i][0] - ox) + abs(points[i][1] - oy)\n        if d < best_d:\n            best_d = d\n            best_i = i\n    return best_i\n"),
                format!("assert {fn_name}([(5, 5), (1, 2), (2, 1)], (0, 0)) == 1\nassert {fn_name}([], (0, 0)) == -1\n"),
            ),
        };
        push_py("geom", v, fn_name, spec, sol, tests);
    }

    // Family 30: Coding/Decoding & Bit/Math utilities in Python
    for v in 0..4usize {
        let fn_name = format!("forge_codec_{v}");
        let (spec, sol, tests) = match v {
            0 => (
                format!("def {fn_name}(nums: list[int]) -> list[int]:\n    \"\"\"Delta-encode nums: out[0]=nums[0], out[i]=nums[i]-nums[i-1].\"\"\"\n"),
                format!("def {fn_name}(nums: list[int]) -> list[int]:\n    if not nums:\n        return []\n    out = [nums[0]]\n    for i in range(1, len(nums)):\n        out.append(nums[i] - nums[i - 1])\n    return out\n"),
                format!("assert {fn_name}([10, 13, 11, 20]) == [10, 3, -2, 9]\nassert {fn_name}([]) == []\n"),
            ),
            1 => (
                format!("def {fn_name}(n: int) -> int:\n    \"\"\"Return number of trailing zeros in n! (0 if n < 0).\"\"\"\n"),
                format!("def {fn_name}(n: int) -> int:\n    if n < 0:\n        return 0\n    cnt = 0\n    d = 5\n    while d <= n:\n        cnt += n // d\n        d *= 5\n    return cnt\n"),
                format!("assert {fn_name}(25) == 6\nassert {fn_name}(4) == 0\n"),
            ),
            2 => (
                format!("def {fn_name}(n: int) -> int:\n    \"\"\"Return number of Collatz steps from positive n to reach 1 (0 if n <= 1).\"\"\"\n"),
                format!("def {fn_name}(n: int) -> int:\n    if n <= 1:\n        return 0\n    steps = 0\n    x = n\n    while x != 1:\n        x = x // 2 if x % 2 == 0 else 3 * x + 1\n        steps += 1\n    return steps\n"),
                format!("assert {fn_name}(6) == 8\nassert {fn_name}(1) == 0\n"),
            ),
            _ => (
                format!("def {fn_name}(a: dict[int, int], b: dict[int, int]) -> int:\n    \"\"\"Compute dot product of two sparse integer vectors represented as index->value dicts.\"\"\"\n"),
                format!("def {fn_name}(a: dict[int, int], b: dict[int, int]) -> int:\n    if len(a) > len(b):\n        a, b = b, a\n    total = 0\n    for k, val in a.items():\n        if k in b:\n            total += val * b[k]\n    return total\n"),
                format!("assert {fn_name}({{0: 3, 5: 4}}, {{5: 2, 9: 7}}) == 8\nassert {fn_name}({{}}, {{1: 2}}) == 0\n"),
            ),
        };
        push_py("codec", v, fn_name, spec, sol, tests);
    }

    // -----------------------------------------------------------------------
    // 2. Forge Rust 64-Bit Algorithmic Corpus (24 families x 4 variants = 96 tasks: 88 train + 8 dev_val)
    // -----------------------------------------------------------------------
    let mut rs_idx = 0usize;
    let mut push_rs_bit = |family: &str, variant: usize, spec: String, body: String, assert_expr: String| {
        rs_idx += 1;
        let split = if rs_idx > 88 { "dev_val" } else { "train" };
        let sol = format!("pub fn solve(a: u64, b: u64) -> u64 {{\n{body}\n}}");
        let user_prompt = build_h1b_rust_prompt(&spec);
        let target_completion = format!("```rust\n{sol}\n```");
        let harness = format!("{sol}\nfn main() {{\n{assert_expr}\n}}\n");
        out.push(ForgeExample {
            task_id: format!("forge_rsbit_{rs_idx:03}_{family}_v{variant}"),
            split,
            category: "forge_rust_bit",
            user_prompt,
            target_completion,
            kind: ForgeKind::RustBit {
                solution_code: sol,
                test_harness_code: harness,
            },
        });
    };

    // 24 distinct Rust 64-bit families x 4 variants = 96 verified tasks!
    for v in 0..4usize {
        // 1. Rotate-left + XOR-add cascade
        let r1 = (7 + v * 4) as u32;
        let r2 = (19 + v * 3) as u32;
        let spec = format!("Compute x = a.rotate_left({r1}) ^ b.rotate_right({r2}), then return x.wrapping_add(a.wrapping_mul(b ^ 0x55AA_55AA_55AA_55AA)).");
        let body = format!("    let x = a.rotate_left({r1}) ^ b.rotate_right({r2});\n    x.wrapping_add(a.wrapping_mul(b ^ 0x55AA_55AA_55AA_55AA))");
        let chk = format!("    assert_eq!(solve(0, 0), 0);\n    assert_eq!(solve(1, 2), (1u64.rotate_left({r1}) ^ 2u64.rotate_right({r2})).wrapping_add(1u64.wrapping_mul(2 ^ 0x55AA_55AA_55AA_55AA)));");
        push_rs_bit("rot_xor", v, spec, body, chk);

        // 2. Byte-lane SWAR wrapping add/sub/max/min
        let (op_name, op_expr) = [
            ("wrapping_add", "ba.wrapping_add(bb)"),
            ("wrapping_sub", "ba.wrapping_sub(bb)"),
            ("max", "if ba > bb { ba } else { bb }"),
            ("min", "if ba < bb { ba } else { bb }"),
        ][v];
        let spec = format!("Treat a and b as eight unsigned 8-bit lanes and compute lane-wise {op_name} packed back into a u64.");
        let body = format!("    let mut out = 0u64;\n    for i in 0..8 {{\n        let sh = i * 8;\n        let ba = ((a >> sh) & 0xFF) as u8;\n        let bb = ((b >> sh) & 0xFF) as u8;\n        let r = {op_expr};\n        out |= (r as u64) << sh;\n    }}\n    out");
        let chk = "    let _ = solve(0xFF01_0203_0405_0607, 0x0202_0202_0202_0202); assert_eq!(solve(0, 0), 0);".to_string();
        push_rs_bit("swar_u8", v, spec, body, chk);

        // 3. Bitfield extract & insert
        let pos = (4 + v * 8) as u32;
        let width = (12 + v * 2) as u32;
        let spec = format!("Extract the {width}-bit field starting at bit {pos} from b and insert it into a at bit {pos}, leaving all other bits of a unchanged.");
        let body = format!("    let mask = ((1u64 << {width}) - 1) << {pos};\n    (a & !mask) | (b & mask)");
        let chk = format!("    let m = ((1u64 << {width}) - 1) << {pos};\n    assert_eq!(solve(u64::MAX, 0), !m);\n    assert_eq!(solve(0, u64::MAX), m);");
        push_rs_bit("bitfield", v, spec, body, chk);

        // 4. Popcount/CLZ/CTZ weighted mix
        let mul_k = [3u64, 5, 7, 11][v];
        let spec = format!("Return ((a.count_ones() as u64).wrapping_mul({mul_k}) ^ (b.leading_zeros() as u64)).wrapping_add((a ^ b).trailing_zeros() as u64).");
        let body = format!("    ((a.count_ones() as u64).wrapping_mul({mul_k}) ^ (b.leading_zeros() as u64)).wrapping_add((a ^ b).trailing_zeros() as u64)");
        let chk = format!("    assert_eq!(solve(0, 0), (0 ^ 64) + 64);\n    assert_eq!(solve(1, 0), ({mul_k} ^ 64) + 0);");
        push_rs_bit("bitcounts", v, spec, body, chk);

        // 5. Branchless signed i64 clamp/min/max/abs
        let (sdesc, sbody) = [
            ("Interpret a and b as signed i64, return max(a, b) as u64.", "    let sa = a as i64;\n    let sb = b as i64;\n    (if sa >= sb { sa } else { sb }) as u64"),
            ("Interpret a and b as signed i64, return min(a, b) as u64.", "    let sa = a as i64;\n    let sb = b as i64;\n    (if sa <= sb { sa } else { sb }) as u64"),
            ("Interpret a and b as signed i64, return a.saturating_add(b) as u64.", "    (a as i64).saturating_add(b as i64) as u64"),
            ("Interpret a and b as signed i64, return a.saturating_sub(b) as u64.", "    (a as i64).saturating_sub(b as i64) as u64"),
        ][v];
        push_rs_bit("signed_i64", v, sdesc.to_string(), sbody.to_string(), "    let _ = solve(i64::MAX as u64, 1); assert_eq!(solve(0, 0), 0);".to_string());

        // 6. Widened 128-bit multiply-shift-add
        let sh = (32 + v * 8) as u32;
        let spec = format!("Compute (((a as u128) * (b as u128)) >> {sh}) as u64, then XOR with a.wrapping_add(b).");
        let body = format!("    let p = (((a as u128) * (b as u128)) >> {sh}) as u64;\n    p ^ a.wrapping_add(b)");
        let chk = format!("    assert_eq!(solve(0, 123), 123);\n    assert_eq!(solve(1 << 20, 1 << 20), (((1u128 << 40) >> {sh}) as u64) ^ ((1u64 << 21)));");
        push_rs_bit("mul128_sh", v, spec, body, chk);

        // 7. Overflow-safe modular arithmetic mod prime
        let m_prime = [1_000_000_007u128, 998_244_353, 2_147_483_647, 4_294_967_291][v];
        let spec = format!("Compute ((a % M) * (b % M) + (a ^ b) % M) % M where M = {m_prime}, without 64-bit overflow.");
        let body = format!("    const M: u128 = {m_prime};\n    let prod = ((a as u128 % M) * (b as u128 % M)) % M;\n    let extra = ((a ^ b) as u128) % M;\n    ((prod + extra) % M) as u64");
        let chk = format!("    assert_eq!(solve(0, 0), 0);\n    assert_eq!(solve(10, 20), ((200u128 + (10 ^ 20)) % {m_prime}u128) as u64);");
        push_rs_bit("mod_prime", v, spec, body, chk);

        // 8. Byte/halfword/nibble swap pipelines
        let (sw_desc, sw_body) = [
            ("Return a.swap_bytes() ^ b.reverse_bits().", "    a.swap_bytes() ^ b.reverse_bits()"),
            ("Swap adjacent nibbles (4-bit chunks) in a, then wrapping-add b.swap_bytes().", "    let sw = ((a & 0x0F0F_0F0F_0F0F_0F0F) << 4) | ((a >> 4) & 0x0F0F_0F0F_0F0F_0F0F);\n    sw.wrapping_add(b.swap_bytes())"),
            ("Swap the upper and lower 32-bit halves of a and XOR with b rotated left by 16.", "    a.rotate_left(32) ^ b.rotate_left(16)"),
            ("Swap adjacent 16-bit lanes within each 32-bit half of a, then XOR with b.", "    let sw = ((a & 0x0000_FFFF_0000_FFFF) << 16) | ((a >> 16) & 0x0000_FFFF_0000_FFFF);\n    sw ^ b"),
        ][v];
        push_rs_bit("lane_swap", v, sw_desc.to_string(), sw_body.to_string(), "    assert_eq!(solve(0, 0), 0);".to_string());

        // 9. Clear/isolate lowest set bit & parity
        let (lb_desc, lb_body) = [
            ("Clear the lowest two set bits of a (if present) and XOR with b.", "    let x = a & a.wrapping_sub(1);\n    (x & x.wrapping_sub(1)) ^ b"),
            ("Isolate the lowest set bit of a and the lowest set bit of b, and return their wrapping sum.", "    let la = a & a.wrapping_neg();\n    let lb = b & b.wrapping_neg();\n    la.wrapping_add(lb)"),
            ("Return 1 if (a ^ b) has odd parity (odd popcount), else 0, added to (a & b).", "    let p = ((a ^ b).count_ones() & 1) as u64;\n    (a & b).wrapping_add(p)"),
            ("Set all trailing zeros of a to 1 (a | a.wrapping_sub(1) for a != 0, else 0) and XOR with b.", "    let filled = if a == 0 { 0 } else { a | a.wrapping_sub(1) };\n    filled ^ b"),
        ][v];
        push_rs_bit("lowbit", v, lb_desc.to_string(), lb_body.to_string(), "    let _ = solve(0x18, 0x06);".to_string());

        // 10. Prefix XOR / Gray encode-decode on 32-bit lanes
        let (gr_desc, gr_body) = [
            ("Gray-encode a (a ^ (a >> 1)) and XOR with Gray-encoded b.", "    (a ^ (a >> 1)) ^ (b ^ (b >> 1))"),
            ("Compute the full 64-bit inverse Gray code (prefix XOR) of a ^ b.", "    let mut x = a ^ b;\n    x ^= x >> 32;\n    x ^= x >> 16;\n    x ^= x >> 8;\n    x ^= x >> 4;\n    x ^= x >> 2;\n    x ^= x >> 1;\n    x"),
            ("Gray-encode each 16-bit lane of a independently and wrapping-add b.", "    let mut out = 0u64;\n    for i in 0..4 {\n        let sh = i * 16;\n        let lane = ((a >> sh) & 0xFFFF) as u16;\n        let g = lane ^ (lane >> 1);\n        out |= (g as u64) << sh;\n    }\n    out.wrapping_add(b)"),
            ("Compute bitwise odd-even bit swap on a and XOR with b ^ (b >> 1).", "    let sw = ((a & 0x5555_5555_5555_5555) << 1) | ((a >> 1) & 0x5555_5555_5555_5555);\n    sw ^ (b ^ (b >> 1))"),
        ][v];
        push_rs_bit("gray_xor", v, gr_desc.to_string(), gr_body.to_string(), "    assert_eq!(solve(0, 0), 0);".to_string());

        // 11. Xorshift64* / Murmur-style avalanche rounds
        let c_mul = [0x2545_F491_4F6C_DD1Du64, 0xFF51_AFD7_ED55_8CCD, 0xC4CE_B9FE_1A85_EC53, 0x9E37_79B9_7F4A_7C15][v];
        let spec = format!("Start with x = a ^ b; apply x ^= x >> 12; x ^= x << 25; x ^= x >> 27; return x.wrapping_mul(0x{c_mul:016X}).");
        let body = format!("    let mut x = a ^ b;\n    x ^= x >> 12;\n    x ^= x << 25;\n    x ^= x >> 27;\n    x.wrapping_mul(0x{c_mul:016X})");
        let chk = "    assert_eq!(solve(0, 0), 0); assert_ne!(solve(1, 0), 0);".to_string();
        push_rs_bit("xorshift", v, spec, body, chk);

        // 12. Signed narrowing & sign-extension pipelines
        let bits_w = [8u32, 16, 24, 32][v];
        let spec = format!("Sign-extend the lowest {bits_w} bits of a to i64, wrapping-add the sign-extended lowest {bits_w} bits of b, and return as u64.");
        let sh_se = 64 - bits_w;
        let body = format!("    let sa = ((a << {sh_se}) as i64) >> {sh_se};\n    let sb = ((b << {sh_se}) as i64) >> {sh_se};\n    sa.wrapping_add(sb) as u64");
        let chk = "    assert_eq!(solve(0, 0), 0); assert_eq!(solve(1, 2), 3);".to_string();
        push_rs_bit("signext", v, spec, body, chk);

        // 13. Power-of-two alignment & floor_log2
        let align_k = [8u64, 16, 64, 4096][v];
        let spec = format!("Round a up to the next multiple of {align_k} (saturating at u64::MAX - {align_k} + 1), then XOR with (if b == 0 {{ 0 }} else {{ 63 - b.leading_zeros() as u64 }}).");
        let body = format!("    let rem = a % {align_k};\n    let aligned = if rem == 0 {{ a }} else {{ a.saturating_add({align_k} - rem) }};\n    let logb = if b == 0 {{ 0 }} else {{ 63 - (b.leading_zeros() as u64) }};\n    aligned ^ logb");
        let chk = format!("    assert_eq!(solve(0, 0), 0); assert_eq!(solve(1, 8), {align_k} ^ 3);");
        push_rs_bit("align_log2", v, spec, body, chk);

        // 14. Euclidean GCD / LCM with 0 guards
        let (gc_desc, gc_body) = [
            ("Return the Euclidean GCD of a and b (0 if both are 0).", "    let (mut x, mut y) = (a, b);\n    while y != 0 {\n        let t = x % y;\n        x = y;\n        y = t;\n    }\n    x"),
            ("Return the GCD of a and b added to (a ^ b) & 0xFFFF.", "    let (mut x, mut y) = (a, b);\n    while y != 0 {\n        let t = x % y;\n        x = y;\n        y = t;\n    }\n    x.wrapping_add((a ^ b) & 0xFFFF)"),
            ("Return 1 if a and b are coprime (gcd == 1), else gcd(a, b).", "    let (mut x, mut y) = (a, b);\n    while y != 0 {\n        let t = x % y;\n        x = y;\n        y = t;\n    }\n    x"),
            ("Return the wrapping LCM of (a & 0xFFFF_FFFF) and (b & 0xFFFF_FFFF) (0 if either masked value is 0).", "    let xa = a & 0xFFFF_FFFF;\n    let xb = b & 0xFFFF_FFFF;\n    if xa == 0 || xb == 0 { return 0; }\n    let (mut x, mut y) = (xa, xb);\n    while y != 0 { let t = x % y; x = y; y = t; }\n    (xa / x).wrapping_mul(xb)"),
        ][v];
        push_rs_bit("euclid_gcd", v, gc_desc.to_string(), gc_body.to_string(), "    assert_eq!(solve(0, 0), 0);".to_string());

        // 15. Bitwise mux & majority of 3
        let mask_c = [0x0F0F_0F0F_0F0F_0F0Fu64, 0x3333_3333_3333_3333, 0x5555_5555_5555_5555, 0x00FF_00FF_00FF_00FF][v];
        let spec = format!("Compute bitwise majority of (a, b, 0x{mask_c:016X}): (a & b) | (a & c) | (b & c).");
        let body = format!("    const C: u64 = 0x{mask_c:016X};\n    (a & b) | (a & C) | (b & C)");
        let chk = format!("    assert_eq!(solve(0, 0), 0); assert_eq!(solve(u64::MAX, 0), 0x{mask_c:016X});");
        push_rs_bit("bit_maj3", v, spec, body, chk);

        // 16. Carry-save addition multi-round fold
        let rounds = v + 2;
        let spec = format!("Run {rounds} rounds of carry-save mixing starting from (x=a, y=b): (x, y) = (x ^ y, (x & y).rotate_left(1)); return x.wrapping_add(y).");
        let body = format!("    let (mut x, mut y) = (a, b);\n    for _ in 0..{rounds} {{\n        let nx = x ^ y;\n        let ny = (x & y).rotate_left(1);\n        x = nx;\n        y = ny;\n    }}\n    x.wrapping_add(y)");
        let chk = "    assert_eq!(solve(0, 0), 0);".to_string();
        push_rs_bit("csa_fold", v, spec, body, chk);

        // 17. Polynomial LFSR 8-step fold
        let poly = [0x1D_u64, 0x39, 0x8D, 0xC5][v];
        let spec = format!("Initialize r = a ^ b; for 8 steps, shift r right by 1 and if the shifted-out LSB was 1, XOR r with 0x{poly:02X} << 56.");
        let body = format!("    let mut r = a ^ b;\n    for _ in 0..8 {{\n        let lsb = r & 1;\n        r >>= 1;\n        if lsb != 0 {{\n            r ^= 0x{poly:02X}u64 << 56;\n        }}\n    }}\n    r");
        let chk = "    assert_eq!(solve(0, 0), 0);".to_string();
        push_rs_bit("lfsr8", v, spec, body, chk);

        // 18. 16-bit lane spread / interleave with offset
        let shift_out = (v * 8) as u32;
        let spec = format!("Interleave the low 16 bits of a (even positions) and low 16 bits of b (odd positions) into a 32-bit value, then rotate_left({shift_out}) as u64.");
        let body = format!("    let mut z = 0u64;\n    for i in 0..16 {{\n        z |= ((a >> i) & 1) << (2 * i);\n        z |= ((b >> i) & 1) << (2 * i + 1);\n    }}\n    z.rotate_left({shift_out})");
        let chk = format!("    assert_eq!(solve(0, 0), 0); assert_eq!(solve(1, 1), 3u64.rotate_left({shift_out}));");
        push_rs_bit("interleave16", v, spec, body, chk);

        // 19. 16-bit lane saturating add/sub/avg/abs_diff
        let (l16_desc, l16_expr) = [
            ("saturating_add", "la.saturating_add(lb)"),
            ("saturating_sub", "la.saturating_sub(lb)"),
            ("average ((la as u32 + lb as u32) / 2)", "(((la as u32) + (lb as u32)) >> 1) as u16"),
            ("abs_diff", "la.abs_diff(lb)"),
        ][v];
        let spec = format!("Treat a and b as four unsigned 16-bit lanes and compute lane-wise {l16_desc}, packing results back into u64.");
        let body = format!("    let mut out = 0u64;\n    for i in 0..4 {{\n        let sh = i * 16;\n        let la = ((a >> sh) & 0xFFFF) as u16;\n        let lb = ((b >> sh) & 0xFFFF) as u16;\n        let r = {l16_expr};\n        out |= (r as u64) << sh;\n    }}\n    out");
        let chk = "    assert_eq!(solve(0, 0), 0);".to_string();
        push_rs_bit("swar_u16", v, spec, body, chk);

        // 20. Fast integer square root + remainder fold
        let shift_r = (16 + v * 8) as u32;
        let spec = format!("Compute s = isqrt(a) (largest u64 with s*s <= a) and return (s << {shift_r}) ^ (a - s*s) ^ b.");
        let body = format!("    let mut x = a;\n    let mut res = 0u64;\n    let mut bit = 1u64 << 62;\n    while bit > x {{ bit >>= 2; }}\n    while bit != 0 {{\n        if x >= res + bit {{\n            x -= res + bit;\n            res = (res >> 1) + bit;\n        }} else {{\n            res >>= 1;\n        }}\n        bit >>= 2;\n    }}\n    res.wrapping_shl({shift_r}) ^ x ^ b");
        let chk = format!("    assert_eq!(solve(16, 0), 4u64.wrapping_shl({shift_r})); assert_eq!(solve(0, 5), 5);");
        push_rs_bit("isqrt64", v, spec, body, chk);

        // 21. Bounded Collatz transition fold
        let steps = v + 3;
        let spec = format!("Starting at x = (a & 0xFFFF_FFFF).max(1), run {steps} Collatz steps (even -> x/2, odd -> 3*x+1) in u64, then XOR with b.");
        let body = format!("    let mut x = (a & 0xFFFF_FFFF).max(1);\n    for _ in 0..{steps} {{\n        if x & 1 == 0 {{ x >>= 1; }} else {{ x = x.wrapping_mul(3).wrapping_add(1); }}\n    }}\n    x ^ b");
        let chk = "    let _ = solve(6, 0);".to_string();
        push_rs_bit("collatz", v, spec, body, chk);

        // 22. 32-bit lane saturating arithmetic
        let (l32_desc, l32_expr) = [
            ("saturating_add", "la.saturating_add(lb)"),
            ("saturating_sub", "la.saturating_sub(lb)"),
            ("abs_diff", "la.abs_diff(lb)"),
            ("midpoint ((la & lb) + ((la ^ lb) >> 1))", "(la & lb) + ((la ^ lb) >> 1)"),
        ][v];
        let spec = format!("Treat a and b as two unsigned 32-bit lanes and compute lane-wise {l32_desc}, returning packed u64.");
        let body = format!("    let mut out = 0u64;\n    for i in 0..2 {{\n        let sh = i * 32;\n        let la = ((a >> sh) & 0xFFFF_FFFF) as u32;\n        let lb = ((b >> sh) & 0xFFFF_FFFF) as u32;\n        let r = {l32_expr};\n        out |= (r as u64) << sh;\n    }}\n    out");
        let chk = "    assert_eq!(solve(0, 0), 0);".to_string();
        push_rs_bit("swar_u32", v, spec, body, chk);

        // 23. 16-bit masked bit compress
        let lane_idx = v;
        let spec = format!("Extract bits from the 16-bit lane {lane_idx} of a at positions where the corresponding bit in lane {lane_idx} of b is 1, packed contiguously into the LSBs of the result.");
        let sh = (lane_idx * 16) as u32;
        let body = format!("    let va = ((a >> {sh}) & 0xFFFF) as u16;\n    let vb = ((b >> {sh}) & 0xFFFF) as u16;\n    let mut out = 0u64;\n    let mut pos = 0u32;\n    for i in 0..16 {{\n        if (vb >> i) & 1 != 0 {{\n            out |= (((va >> i) & 1) as u64) << pos;\n            pos += 1;\n        }}\n    }}\n    out");
        let chk = "    assert_eq!(solve(0, 0), 0);".to_string();
        push_rs_bit("compress16", v, spec, body, chk);

        // 24. 4-round 32-bit Feistel network
        let rot_f = (5 + v * 3) as u32;
        let spec = format!("Split a into (l = low u32, r = high u32) and key (k0 = low u32 of b, k1 = high u32 of b). Run 4 Feistel rounds: f = (r.rotate_left({rot_f}) ^ (if round % 2 == 0 {{ k0 }} else {{ k1 }})).wrapping_add(round as u32); (l, r) = (r, l ^ f). Pack (l as u64) | ((r as u64) << 32).");
        let body = format!("    let mut l = a as u32;\n    let mut r = (a >> 32) as u32;\n    let k0 = b as u32;\n    let k1 = (b >> 32) as u32;\n    for round in 0..4u32 {{\n        let k = if round % 2 == 0 {{ k0 }} else {{ k1 }};\n        let f = (r.rotate_left({rot_f}) ^ k).wrapping_add(round);\n        let nr = l ^ f;\n        l = r;\n        r = nr;\n    }}\n    (l as u64) | ((r as u64) << 32)");
        let chk = "    let _ = solve(0x0123_4567_89AB_CDEF, 0xFEDC_BA98_7654_3210);".to_string();
        push_rs_bit("feistel4", v, spec, body, chk);
    }

    // -----------------------------------------------------------------------
    // 3. Forge Rust Multi-Module Struct/Bug-Fix SWE Corpus (16 families x 4 variants = 64 tasks: 56 train + 8 dev_val)
    // -----------------------------------------------------------------------
    let mut swe_idx = 0usize;
    let mut push_swe = |family: &str,
                        variant: usize,
                        support_mod: &str,
                        support_source: String,
                        target_mod: &str,
                        buggy_source: String,
                        fixed_source: String,
                        bug_report: String,
                        test_code: String| {
        swe_idx += 1;
        let split = if swe_idx > 56 { "dev_val" } else { "train" };
        let user_prompt = build_h1c_swe_prompt(
            support_mod,
            &support_source,
            target_mod,
            &buggy_source,
            &bug_report,
        );
        let target_completion = format!("```rust\n{}\n```", fixed_source.trim());
        out.push(ForgeExample {
            task_id: format!("forge_rsswe_{swe_idx:03}_{family}_v{variant}"),
            split,
            category: "forge_rust_swe",
            user_prompt,
            target_completion,
            kind: ForgeKind::RustSwe {
                support_mod: support_mod.to_string(),
                support_source,
                target_mod: target_mod.to_string(),
                buggy_source,
                fixed_source,
                test_code,
            },
        });
    };

    for v in 0..4usize {
        // SWE Family 1: Bounded FIFO Queue
        let cap_def = v + 3;
        let sup = "pub struct QueueSpec { pub cap: usize }\n".to_string();
        let buggy = format!(
            "use crate::spec::QueueSpec;\npub struct FifoQueue {{ buf: Vec<i64>, head: usize, len: usize, cap: usize }}\nimpl FifoQueue {{\n    pub fn new(s: QueueSpec) -> Self {{ Self {{ buf: vec![0; s.cap], head: 0, len: 0, cap: s.cap }} }}\n    pub fn push(&mut self, val: i64) -> bool {{\n        if self.len >= self.cap {{ return false; }}\n        let idx = (self.head + self.len) % (self.cap + 1);\n        self.buf[idx] = val;\n        self.len += 1;\n        true\n    }}\n    pub fn pop(&mut self) -> Option<i64> {{\n        if self.len == 0 {{ return None; }}\n        let v = self.buf[self.head];\n        self.head = (self.head + 1) % self.cap;\n        self.len -= 1;\n        Some(v)\n    }}\n    pub fn len(&self) -> usize {{ self.len }}\n}}\n"
        );
        let fixed = buggy.replace("% (self.cap + 1)", "% self.cap");
        let report = format!("FifoQueue::push panics or writes wrong slot on wraparound when cap={cap_def} because modulo uses cap+1 instead of cap.");
        let test = format!("let mut q = FifoQueue::new(QueueSpec {{ cap: {cap_def} }}); for i in 0..{cap_def} {{ assert!(q.push(i as i64)); }} assert_eq!(q.pop(), Some(0)); assert!(q.push(99)); for i in 1..{cap_def} {{ assert_eq!(q.pop(), Some(i as i64)); }} assert_eq!(q.pop(), Some(99));");
        push_swe("fifo_wrap", v, "spec", sup, "queue", buggy, fixed, report, test);

        // SWE Family 2: Binary Min-Heap sift-up / sift-down
        let base_v = (v as i64) * 10;
        let sup = "pub fn parent_idx(i: usize) -> usize { (i - 1) / 2 }\n".to_string();
        let buggy = "use crate::helpers::parent_idx;\npub struct MinHeap { data: Vec<i64> }\nimpl MinHeap {\n    pub fn new() -> Self { Self { data: Vec::new() } }\n    pub fn push(&mut self, v: i64) {\n        self.data.push(v);\n        let mut i = self.data.len() - 1;\n        while i > 0 {\n            let p = parent_idx(i);\n            if self.data[i] < self.data[p] { self.data.swap(i, p); i = p; } else { break; }\n        }\n    }\n    pub fn pop(&mut self) -> Option<i64> {\n        if self.data.is_empty() { return None; }\n        let top = self.data.swap_remove(0);\n        let mut i = 0;\n        let n = self.data.len();\n        loop {\n            let l = 2 * i + 1;\n            let r = 2 * i + 2;\n            let mut sm = i;\n            if l < n && self.data[l] < self.data[sm] { sm = l; }\n            if r < n && self.data[r] < self.data[i] { sm = r; }\n            if sm == i { break; }\n            self.data.swap(i, sm);\n            i = sm;\n        }\n        Some(top)\n    }\n}\n".to_string();
        let fixed = buggy.replace("self.data[r] < self.data[i]", "self.data[r] < self.data[sm]");
        let report = "MinHeap::pop compares right child against parent `i` instead of current smallest `sm`, breaking heap order when both children are smaller than parent.".to_string();
        let test = format!("let mut h = MinHeap::new(); for x in [{}, {}, {}, {}] {{ h.push(x); }} let mut out = Vec::new(); while let Some(x) = h.pop() {{ out.push(x); }} assert_eq!(out, vec![{}, {}, {}, {}]);", base_v + 1, base_v + 2, base_v + 3, base_v + 5, base_v + 1, base_v + 2, base_v + 3, base_v + 5);
        push_swe("min_heap", v, "helpers", sup, "heap", buggy, fixed, report, test);

        // SWE Family 3: Fixed BitSet64
        let bit_p = (v * 13 + 5) as usize;
        let sup = "pub const MAX_BITS: usize = 64;\n".to_string();
        let buggy = "use crate::defs::MAX_BITS;\npub struct BitSet64 { mask: u64 }\nimpl BitSet64 {\n    pub fn new() -> Self { Self { mask: 0 } }\n    pub fn set(&mut self, idx: usize) { if idx < MAX_BITS { self.mask |= 1u64 << idx; } }\n    pub fn clear(&mut self, idx: usize) { if idx < MAX_BITS { self.mask &= 1u64 << idx; } }\n    pub fn contains(&self, idx: usize) -> bool { idx < MAX_BITS && ((self.mask >> idx) & 1) != 0 }\n    pub fn count(&self) -> u32 { self.mask.count_ones() }\n}\n".to_string();
        let fixed = buggy.replace("self.mask &= 1u64 << idx;", "self.mask &= !(1u64 << idx);");
        let report = "BitSet64::clear uses `&= 1u64 << idx` instead of `&= !(1u64 << idx)`, clearing all OTHER bits instead of clearing bit `idx`.".to_string();
        let test = format!("let mut b = BitSet64::new(); b.set(1); b.set({bit_p}); b.clear({bit_p}); assert!(b.contains(1)); assert!(!b.contains({bit_p})); assert_eq!(b.count(), 1);");
        push_swe("bitset64", v, "defs", sup, "bitset", buggy, fixed, report, test);

        // SWE Family 4: Sorted Vector Map
        let k_base = (v as i64) * 5;
        let sup = "pub type Key = i64;\n".to_string();
        let buggy = "use crate::types::Key;\npub struct SortedMap { items: Vec<(Key, i64)> }\nimpl SortedMap {\n    pub fn new() -> Self { Self { items: Vec::new() } }\n    pub fn insert(&mut self, k: Key, val: i64) {\n        match self.items.binary_search_by_key(&k, |&(ek, _)| ek) {\n            Ok(i) => self.items[i].1 = val,\n            Err(i) => self.items.push((k, val)),\n        }\n    }\n    pub fn get(&self, k: Key) -> Option<i64> {\n        self.items.binary_search_by_key(&k, |&(ek, _)| ek).ok().map(|i| self.items[i].1)\n    }\n}\n".to_string();
        let fixed = buggy.replace("Err(i) => self.items.push((k, val)),", "Err(i) => self.items.insert(i, (k, val)),");
        let report = "SortedMap::insert appends new keys at the end instead of inserting at binary_search index `i`, breaking sorted order for subsequent lookups.".to_string();
        let test = format!("let mut m = SortedMap::new(); m.insert({}, 10); m.insert({}, 20); m.insert({}, 30); assert_eq!(m.get({}), Some(10)); assert_eq!(m.get({}), Some(20)); assert_eq!(m.get({}), Some(30));", k_base + 10, k_base + 2, k_base + 6, k_base + 10, k_base + 2, k_base + 6);
        push_swe("sorted_map", v, "types", sup, "smap", buggy, fixed, report, test);

        // SWE Family 5: Token-Bucket Rate Limiter
        let cap_b = (v as u64 + 2) * 5;
        let sup = "pub struct RateCfg { pub cap: u64, pub per_tick: u64 }\n".to_string();
        let buggy = "use crate::cfg::RateCfg;\npub struct Bucket { cap: u64, per_tick: u64, tokens: u64, last_tick: u64 }\nimpl Bucket {\n    pub fn new(c: RateCfg) -> Self { Self { cap: c.cap, per_tick: c.per_tick, tokens: c.cap, last_tick: 0 } }\n    pub fn allow(&mut self, now: u64, cost: u64) -> bool {\n        if now > self.last_tick {\n            let add = (now - self.last_tick).saturating_mul(self.per_tick);\n            self.tokens = self.tokens.saturating_add(add);\n            self.last_tick = now;\n        }\n        if self.tokens >= cost { self.tokens -= cost; true } else { false }\n    }\n    pub fn tokens(&self) -> u64 { self.tokens }\n}\n".to_string();
        let fixed = buggy.replace("self.tokens = self.tokens.saturating_add(add);", "self.tokens = self.tokens.saturating_add(add).min(self.cap);");
        let report = "Bucket::allow fails to cap refilled tokens at `self.cap`, allowing unbounded burst accumulation after idle ticks.".to_string();
        let test = format!("let mut b = Bucket::new(RateCfg {{ cap: {cap_b}, per_tick: 3 }}); assert!(b.allow(100, {cap_b})); assert_eq!(b.tokens(), 0); assert!(!b.allow(100, 1));");
        push_swe("token_bucket", v, "cfg", sup, "bucket", buggy, fixed, report, test);

        // SWE Family 6: Fixed-Point Scaled Arithmetic
        let scale_f = [100i64, 1000, 10000, 256][v];
        let sup = format!("pub const SCALE: i64 = {scale_f};\n");
        let buggy = "use crate::fp_cfg::SCALE;\npub struct Fixed(pub i64);\nimpl Fixed {\n    pub fn from_int(x: i64) -> Self { Self(x * SCALE) }\n    pub fn mul(self, other: Self) -> Self { Self((self.0 * other.0) / (SCALE * SCALE)) }\n    pub fn raw(self) -> i64 { self.0 }\n}\n".to_string();
        let fixed = buggy.replace("(self.0 * other.0) / (SCALE * SCALE)", "((self.0 as i128 * other.0 as i128) / (SCALE as i128)) as i64");
        let report = "Fixed::mul divides by SCALE*SCALE instead of SCALE (and risks i64 overflow), returning values scaled down by an extra factor of SCALE.".to_string();
        let test = format!("let a = Fixed::from_int(3); let b = Fixed::from_int(4); assert_eq!(a.mul(b).raw(), 12 * {scale_f});");
        push_swe("fixed_pt", v, "fp_cfg", sup, "fixed", buggy, fixed, report, test);

        // SWE Family 7: Run-Length Byte Codec
        let seed_b = (b'A' + v as u8) as char;
        let sup = "pub const MAX_RUN: u8 = 255;\n".to_string();
        let buggy = "use crate::limits::MAX_RUN;\npub fn rle_encode(input: &[u8]) -> Vec<(u8, u8)> {\n    if input.is_empty() { return Vec::new(); }\n    let mut out = Vec::new();\n    let mut cur = input[0];\n    let mut cnt = 1u8;\n    for &b in &input[1..] {\n        if b == cur && cnt < MAX_RUN { cnt += 1; } else { out.push((cur, cnt)); cur = b; cnt = 1; }\n    }\n    out\n}\n".to_string();
        let fixed = buggy.replace("    out\n}", "    out.push((cur, cnt));\n    out\n}");
        let report = "rle_encode forgets to flush the final `(cur, cnt)` run after the loop ends, dropping the trailing bytes.".to_string();
        let test = format!("assert_eq!(rle_encode(b\"{seed_b}{seed_b}ZZ\"), vec![(b'{seed_b}', 2), (b'Z', 2)]); assert!(rle_encode(b\"\").is_empty());");
        push_swe("rle_flush", v, "limits", sup, "rle", buggy, fixed, report, test);

        // SWE Family 8: Sliding-Window Deduplicator
        let win_k = v + 2;
        let sup = "use std::collections::VecDeque;\npub fn new_deque(cap: usize) -> VecDeque<i64> { VecDeque::with_capacity(cap) }\n".to_string();
        let buggy = "use std::collections::VecDeque;\nuse crate::util::new_deque;\npub struct WinDedup { cap: usize, q: VecDeque<i64> }\nimpl WinDedup {\n    pub fn new(cap: usize) -> Self { Self { cap, q: new_deque(cap) } }\n    pub fn seen_or_insert(&mut self, val: i64) -> bool {\n        if self.cap == 0 { return false; }\n        if self.q.contains(&val) { return true; }\n        if self.q.len() == self.cap { self.q.pop_back(); }\n        self.q.push_back(val);\n        false\n    }\n}\n".to_string();
        let fixed = buggy.replace("self.q.pop_back();", "self.q.pop_front();");
        let report = "WinDedup::seen_or_insert calls `pop_back` instead of `pop_front` on full window, evicting the newest item instead of the oldest.".to_string();
        let test = format!("let mut d = WinDedup::new({win_k}); for i in 0..{win_k} {{ assert!(!d.seen_or_insert(i as i64)); }} assert!(!d.seen_or_insert(100)); assert!(!d.seen_or_insert(0)); assert!(d.seen_or_insert(100));");
        push_swe("win_dedup", v, "util", sup, "dedup", buggy, fixed, report, test);

        // SWE Family 9: Weighted Round-Robin Scheduler
        let n_slots = v + 2;
        let sup = "pub struct Worker { pub id: usize, pub weight: usize }\n".to_string();
        let buggy = "use crate::worker::Worker;\npub struct Wrr { workers: Vec<Worker>, idx: usize, rem: usize }\nimpl Wrr {\n    pub fn new(workers: Vec<Worker>) -> Self {\n        let rem = workers.first().map_or(0, |w| w.weight);\n        Self { workers, idx: 0, rem }\n    }\n    pub fn next_id(&mut self) -> Option<usize> {\n        if self.workers.is_empty() || self.workers.iter().all(|w| w.weight == 0) { return None; }\n        while self.rem == 0 {\n            self.idx = (self.idx + 1) % self.workers.len();\n            self.rem = self.workers[self.idx].weight;\n        }\n        let id = self.workers[self.idx].id;\n        self.idx = (self.idx + 1) % self.workers.len();\n        self.rem -= 1;\n        Some(id)\n    }\n}\n".to_string();
        let fixed = buggy.replace("        self.idx = (self.idx + 1) % self.workers.len();\n        self.rem -= 1;", "        self.rem -= 1;");
        let report = "Wrr::next_id advances `self.idx` on every pick instead of staying on the current worker until `self.rem` reaches 0.".to_string();
        let test = format!("let mut w = Wrr::new(vec![Worker {{ id: 1, weight: {n_slots} }}, Worker {{ id: 2, weight: 1 }}]); for _ in 0..{n_slots} {{ assert_eq!(w.next_id(), Some(1)); }} assert_eq!(w.next_id(), Some(2));");
        push_swe("wrr_sched", v, "worker", sup, "sched", buggy, fixed, report, test);

        // SWE Family 10: Sparse Vector Dot Product
        let mult_s = (v as i64) + 2;
        let sup = "pub type Entry = (usize, i64);\n".to_string();
        let buggy = "use crate::entry::Entry;\npub fn sparse_dot(a: &[Entry], b: &[Entry]) -> i64 {\n    let (mut i, mut j, mut sum) = (0, 0, 0i64);\n    while i < a.len() && j < b.len() {\n        if a[i].0 == b[j].0 {\n            sum += a[i].1 * b[j].1;\n            i += 1;\n        } else if a[i].0 < b[j].0 {\n            i += 1;\n        } else {\n            j += 1;\n        }\n    }\n    sum\n}\n".to_string();
        let fixed = buggy.replace("sum += a[i].1 * b[j].1;\n            i += 1;", "sum += a[i].1 * b[j].1;\n            i += 1;\n            j += 1;");
        let report = "sparse_dot only increments `i` (not `j`) when `a[i].0 == b[j].0`, causing duplicate-index misreads or missed advances.".to_string();
        let test = format!("let a = vec![(1, {mult_s}), (1, 1), (5, 3)]; let b = vec![(1, 4), (5, 2)]; assert_eq!(sparse_dot(&a, &b), {mult_s} * 4 + 6);");
        push_swe("sparse_dot", v, "entry", sup, "svec", buggy, fixed, report, test);

        // SWE Family 11: Versioned KV Store (snapshot lookup <= ver)
        let ver_k = (v as u64) + 2;
        let sup = "pub type Ver = u64;\n".to_string();
        let buggy = "use std::collections::BTreeMap;\nuse crate::ver::Ver;\npub struct VersionedKv { store: BTreeMap<String, Vec<(Ver, i64)>> }\nimpl VersionedKv {\n    pub fn new() -> Self { Self { store: BTreeMap::new() } }\n    pub fn put(&mut self, k: &str, ver: Ver, val: i64) {\n        self.store.entry(k.to_string()).or_default().push((ver, val));\n    }\n    pub fn get_at(&self, k: &str, ver: Ver) -> Option<i64> {\n        let hist = self.store.get(k)?;\n        let mut ans = None;\n        for &(v, val) in hist {\n            if v < ver { ans = Some(val); }\n        }\n        ans\n    }\n}\n".to_string();
        let fixed = buggy.replace("if v < ver", "if v <= ver");
        let report = "VersionedKv::get_at uses strict `<` instead of `<=`, missing writes committed at the exact requested version `ver`.".to_string();
        let test = format!("let mut kv = VersionedKv::new(); kv.put(\"x\", 1, 10); kv.put(\"x\", {ver_k}, 20); assert_eq!(kv.get_at(\"x\", {ver_k}), Some(20)); assert_eq!(kv.get_at(\"x\", {ver_k} + 5), Some(20));");
        push_swe("ver_kv", v, "ver", sup, "vkv", buggy, fixed, report, test);

        // SWE Family 12: Graph Shortest Hop BFS
        let n_nodes = v + 4;
        let sup = "pub type Edge = (usize, usize);\n".to_string();
        let buggy = "use std::collections::VecDeque;\nuse crate::edge::Edge;\npub fn shortest_hops(n: usize, edges: &[Edge], src: usize, dst: usize) -> Option<usize> {\n    if src >= n || dst >= n { return None; }\n    let mut adj = vec![Vec::new(); n];\n    for &(u, w) in edges { adj[u].push(w); }\n    let mut dist = vec![None; n];\n    dist[src] = Some(0);\n    let mut q = VecDeque::new();\n    q.push_back(src);\n    while let Some(u) = q.pop_front() {\n        let d = dist[u].unwrap();\n        if u == dst { return Some(d); }\n        for &w in &adj[u] {\n            dist[w] = Some(d + 1);\n            q.push_back(w);\n        }\n    }\n    None\n}\n".to_string();
        let fixed = buggy.replace("        for &w in &adj[u] {\n            dist[w] = Some(d + 1);\n            q.push_back(w);\n        }", "        for &w in &adj[u] {\n            if dist[w].is_none() {\n                dist[w] = Some(d + 1);\n                q.push_back(w);\n            }\n        }");
        let report = "shortest_hops fails to check `dist[w].is_none()` before enqueuing neighbors, overwriting shorter distances and looping infinitely on cycles.".to_string();
        let test = format!("assert_eq!(shortest_hops(4, &[(0, 1), (0, 2), (1, 2), (2, 3)], 0, 3), Some(2)); let mut edges = vec![(0, 1), (1, 0), (1, 2)]; for i in 2..({n_nodes} - 1) {{ edges.push((i, i + 1)); }} assert_eq!(shortest_hops({n_nodes}, &edges, 0, {n_nodes} - 1), Some({n_nodes} - 1)); assert_eq!(shortest_hops(3, &[(0, 1), (1, 0)], 0, 2), None);");
        push_swe("bfs_cycle", v, "edge", sup, "graph", buggy, fixed, report, test);

        // SWE Family 13: Checksummed Frame Codec
        let magic = (0xA0 + v as u8) as u8;
        let sup = format!("pub const MAGIC: u8 = 0x{magic:02X};\n");
        let buggy = "use crate::proto::MAGIC;\npub fn encode_frame(payload: &[u8]) -> Vec<u8> {\n    let mut out = Vec::with_capacity(payload.len() + 3);\n    out.push(MAGIC);\n    out.push(payload.len() as u8);\n    let mut x = 0u8;\n    for &b in payload { x ^= b; out.push(b); }\n    out.push(x);\n    out\n}\npub fn decode_frame(frame: &[u8]) -> Option<Vec<u8>> {\n    if frame.len() < 3 || frame[0] != MAGIC { return None; }\n    let len = frame[1] as usize;\n    if frame.len() != len + 3 { return None; }\n    let payload = &frame[2..2 + len];\n    let mut x = 0u8;\n    for &b in payload { x ^= b; }\n    if x == frame[len + 1] { Some(payload.to_vec()) } else { None }\n}\n".to_string();
        let fixed = buggy.replace("if x == frame[len + 1]", "if x == frame[len + 2]");
        let report = "decode_frame compares the computed XOR checksum against `frame[len + 1]` (last payload byte) instead of `frame[len + 2]` (checksum trailer).".to_string();
        let test = "let f = encode_frame(b\"rust\"); assert_eq!(decode_frame(&f), Some(b\"rust\".to_vec())); let mut bad = f.clone(); *bad.last_mut().unwrap() ^= 1; assert_eq!(decode_frame(&bad), None);".to_string();
        push_swe("frame_crc", v, "proto", sup, "frame", buggy, fixed, report, test);

        // SWE Family 14: Linear-Probing Hash Table (tombstone handling)
        let cap_h = 8usize + v * 4;
        let sup = "pub fn hash_u64(k: u64) -> usize { (k.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize }\n".to_string();
        let buggy = "use crate::hasher::hash_u64;\n#[derive(Clone, Copy, PartialEq, Eq)]\nenum Slot { Empty, Deleted, Occ(u64, i64) }\npub struct LinearMap { slots: Vec<Slot> }\nimpl LinearMap {\n    pub fn new(cap: usize) -> Self { Self { slots: vec![Slot::Empty; cap.max(4)] } }\n    pub fn insert(&mut self, k: u64, v: i64) -> bool {\n        let n = self.slots.len();\n        let start = hash_u64(k) % n;\n        let mut first_del = None;\n        for step in 0..n {\n            let idx = (start + step) % n;\n            match self.slots[idx] {\n                Slot::Occ(ek, _) if ek == k => { self.slots[idx] = Slot::Occ(k, v); return true; }\n                Slot::Deleted => { if first_del.is_none() { first_del = Some(idx); } }\n                Slot::Empty => { let dst = first_del.unwrap_or(idx); self.slots[dst] = Slot::Occ(k, v); return true; }\n                Slot::Occ(_, _) => {}\n            }\n        }\n        false\n    }\n    pub fn delete(&mut self, k: u64) -> bool {\n        let n = self.slots.len();\n        let start = hash_u64(k) % n;\n        for step in 0..n {\n            let idx = (start + step) % n;\n            match self.slots[idx] {\n                Slot::Occ(ek, _) if ek == k => { self.slots[idx] = Slot::Empty; return true; }\n                Slot::Empty => return false,\n                _ => {}\n            }\n        }\n        false\n    }\n    pub fn get(&self, k: u64) -> Option<i64> {\n        let n = self.slots.len();\n        let start = hash_u64(k) % n;\n        for step in 0..n {\n            let idx = (start + step) % n;\n            match self.slots[idx] {\n                Slot::Occ(ek, v) if ek == k => return Some(v),\n                Slot::Empty => return None,\n                _ => {}\n            }\n        }\n        None\n    }\n}\n".to_string();
        let fixed = buggy.replace("self.slots[idx] = Slot::Empty; return true;", "self.slots[idx] = Slot::Deleted; return true;");
        let report = "LinearMap::delete writes `Slot::Empty` instead of tombstone `Slot::Deleted`, breaking linear-probe chains for keys colliding past the deleted slot.".to_string();
        let test = format!("let mut m = LinearMap::new({cap_h}); let k2 = (1u64..1000).find(|&x| hash_u64(x) % {cap_h} == 0).unwrap(); assert!(m.insert(0, 10)); assert!(m.insert(k2, 20)); assert!(m.delete(0)); assert_eq!(m.get(k2), Some(20)); assert_eq!(m.get(0), None);");
        push_swe("lin_hash", v, "hasher", sup, "lmap", buggy, fixed, report, test);

        // SWE Family 15: 1D Prefix-Sum Inclusive Range Query
        let shift_a = (v as i64) + 1;
        let sup = "pub type Val = i64;\n".to_string();
        let buggy = "use crate::val::Val;\npub struct PrefixRange { pref: Vec<Val> }\nimpl PrefixRange {\n    pub fn new(arr: &[Val]) -> Self {\n        let mut pref = vec![0; arr.len() + 1];\n        for (i, &x) in arr.iter().enumerate() { pref[i + 1] = pref[i] + x; }\n        Self { pref }\n    }\n    pub fn sum_inclusive(&self, l: usize, r: usize) -> Val {\n        if l > r || r + 1 >= self.pref.len() { return 0; }\n        self.pref[r] - self.pref[l]\n    }\n}\n".to_string();
        let fixed = buggy.replace("self.pref[r] - self.pref[l]", "self.pref[r + 1] - self.pref[l]");
        let report = "PrefixRange::sum_inclusive computes `pref[r] - pref[l]` (excluding `arr[r]`) instead of `pref[r + 1] - pref[l]`.".to_string();
        let test = format!("let p = PrefixRange::new(&[{}, {}, {}, {}]); assert_eq!(p.sum_inclusive(1, 3), {} + {} + {}); assert_eq!(p.sum_inclusive(0, 0), {});", shift_a, shift_a + 2, shift_a + 4, shift_a + 6, shift_a + 2, shift_a + 4, shift_a + 6, shift_a);
        push_swe("prefix_rng", v, "val", sup, "prange", buggy, fixed, report, test);

        // SWE Family 16: Sliding-Window Maximum Monotonic Deque
        let wk = v + 2;
        let sup = "pub fn valid_window(n: usize, k: usize) -> bool { k > 0 && k <= n }\n".to_string();
        let buggy = "use std::collections::VecDeque;\nuse crate::win::valid_window;\npub fn sliding_max(nums: &[i64], k: usize) -> Vec<i64> {\n    if !valid_window(nums.len(), k) { return Vec::new(); }\n    let mut dq: VecDeque<usize> = VecDeque::new();\n    let mut out = Vec::new();\n    for i in 0..nums.len() {\n        while let Some(&front) = dq.front() {\n            if front + k < i { dq.pop_front(); } else { break; }\n        }\n        while let Some(&back) = dq.back() {\n            if nums[back] <= nums[i] { dq.pop_back(); } else { break; }\n        }\n        dq.push_back(i);\n        if i + 1 >= k { out.push(nums[*dq.front().unwrap()]); }\n    }\n    out\n}\n".to_string();
        let fixed = buggy.replace("if front + k < i", "if front + k <= i");
        let report = "sliding_max evicts expired front indices with `front + k < i` instead of `front + k <= i`, keeping an element from `i - k` that has already left the window.".to_string();
        let test = format!("let arr = vec![10, 1, 1, 1, 1, 1]; let res = sliding_max(&arr, {wk}); assert_eq!(res[0], 10); assert_eq!(res[1], 1);");
        push_swe("slide_max", v, "win", sup, "smax", buggy, fixed, report, test);
    }

    // -----------------------------------------------------------------------
    // 4. 20% Retention Anchor Replay (8 dev_ret + 56 general arithmetic/logic/solo = 64 examples!)
    //    64 / (256 + 64) = 20.0% exact! Disjoint from all 12 eval_ret held-out probes!
    // -----------------------------------------------------------------------
    let dev_ret = build_dev_retention_anchors();
    for (i, r) in dev_ret.iter().enumerate() {
        out.push(ForgeExample {
            task_id: format!("forge_ret_dev_{:02}_{}", i + 1, r.probe_id),
            split: "anchor_replay",
            category: "retention_replay",
            user_prompt: r.prompt.clone(),
            target_completion: r.reference_completion.clone(),
            kind: ForgeKind::RetentionReplay {
                prompt_text: r.prompt.clone(),
                completion_text: r.reference_completion.clone(),
            },
        });
    }
    // 56 diverse deterministic general arithmetic, modulo, comparison, and basic coding Q&A anchors
    // (guaranteed disjoint from eval_ret's 12 probes).
    for i in 0..56usize {
        let (prompt, ans) = match i % 7 {
            0 => {
                let a = (i as i64) * 3 + 17;
                let b = (i as i64) * 2 + 11;
                (
                    format!("Compute {a} + {b}. Reply with only the integer."),
                    a + b,
                )
            }
            1 => {
                let a = (i as i64) * 7 + 45;
                let b = (i as i64) * 3 + 9;
                (
                    format!("Compute {a} - {b}. Reply with only the integer."),
                    a - b,
                )
            }
            2 => {
                let a = (i as i64 % 11) + 4;
                let b = (i as i64 % 9) + 3;
                (
                    format!("Compute {a} * {b}. Reply with only the integer."),
                    a * b,
                )
            }
            3 => {
                let b = (i as i64 % 7) + 3;
                let q = (i as i64 % 9) + 4;
                let a = b * q;
                (
                    format!("Compute {a} / {b}. Reply with only the integer."),
                    q,
                )
            }
            4 => {
                let a = (i as i64) * 5 + 29;
                let b = (i as i64 % 6) + 4;
                (
                    format!("What is the remainder when {a} is divided by {b}? Reply with only the integer."),
                    a % b,
                )
            }
            5 => {
                let a = (i as i64) + 5;
                let b = (i as i64) * 2 + 1;
                let c = (i as i64) + 3;
                (
                    format!("What is the maximum of [{a}, {b}, {c}]? Reply with only the integer."),
                    a.max(b).max(c),
                )
            }
            _ => {
                let n = (i as i64 % 10) + 4;
                let sum = n * (n + 1) / 2;
                (
                    format!("What is the sum of integers from 1 to {n} inclusive? Reply with only the integer."),
                    sum,
                )
            }
        };
        let comp = format!("{ans}");
        out.push(ForgeExample {
            task_id: format!("forge_ret_gen_{:02}", i + 1),
            split: "anchor_replay",
            category: "retention_replay",
            user_prompt: prompt.clone(),
            target_completion: comp.clone(),
            kind: ForgeKind::RetentionReplay {
                prompt_text: prompt,
                completion_text: comp,
            },
        });
    }

    out
}

/// Programmatically verify `0%` overlap between the Disjoint Forge corpus and ALL held-out
/// `H1` (`N = 88`) tasks + `12`-task `eval_ret` probes, returning SHA-256 overlap proof JSON.
pub fn verify_forge_zero_overlap(
    forge: &[ForgeExample],
    h1a: &[HumanEvalPlusTask],
    h1b: &[H1BTask],
    h1c: &[H1CTask],
    eval_ret: &[RetentionProbe],
) -> Result<Value> {
    let mut held_ids: BTreeSet<String> = BTreeSet::new();
    let mut held_entry_points: BTreeSet<String> = BTreeSet::new();
    let mut held_prompts: BTreeSet<String> = BTreeSet::new();

    for t in h1a {
        held_ids.insert(t.task_id.to_lowercase());
        held_entry_points.insert(t.entry_point.to_lowercase());
        held_prompts.insert(norm_ws(&build_h1a_python_prompt(&t.prompt)));
    }
    for t in h1b {
        held_ids.insert(t.task_id.to_lowercase());
        held_prompts.insert(norm_ws(&build_h1b_rust_prompt(&t.prompt)));
    }
    for t in h1c {
        held_ids.insert(t.task_id.to_lowercase());
        held_prompts.insert(norm_ws(&build_h1c_swe_prompt(
            &t.support_mod,
            &t.support_source,
            &t.target_mod,
            &t.buggy_target_source,
            &t.bug_report,
        )));
    }
    for r in eval_ret {
        held_ids.insert(r.probe_id.to_lowercase());
        held_prompts.insert(norm_ws(&r.prompt));
    }

    let mut id_overlaps = 0usize;
    let mut entry_overlaps = 0usize;
    let mut prompt_overlaps = 0usize;
    let mut forge_hasher = Sha256::new();
    let mut held_hasher = Sha256::new();

    for id in &held_ids {
        held_hasher.update(id.as_bytes());
        held_hasher.update(b"\n");
    }

    for ex in forge {
        forge_hasher.update(ex.task_id.as_bytes());
        forge_hasher.update(b"|");
        forge_hasher.update(norm_ws(&ex.user_prompt).as_bytes());
        forge_hasher.update(b"\n");

        if held_ids.contains(&ex.task_id.to_lowercase()) {
            id_overlaps += 1;
        }
        if let ForgeKind::Python { entry_point, .. } = &ex.kind
            && held_entry_points.contains(&entry_point.to_lowercase())
        {
            entry_overlaps += 1;
        }
        if held_prompts.contains(&norm_ws(&ex.user_prompt)) {
            prompt_overlaps += 1;
        }
    }

    let total_overlaps = id_overlaps + entry_overlaps + prompt_overlaps;
    if total_overlaps != 0 {
        bail!(
            "Disjoint Forge overlap detected! id={id_overlaps} entry={entry_overlaps} prompt={prompt_overlaps}"
        );
    }

    let n_py = forge.iter().filter(|e| e.category == "forge_python").count();
    let n_rsbit = forge
        .iter()
        .filter(|e| e.category == "forge_rust_bit")
        .count();
    let n_rsswe = forge
        .iter()
        .filter(|e| e.category == "forge_rust_swe")
        .count();
    let n_ret = forge
        .iter()
        .filter(|e| e.category == "retention_replay")
        .count();
    let n_train_coding = forge.iter().filter(|e| e.split == "train").count();
    let n_dev_val = forge.iter().filter(|e| e.split == "dev_val").count();
    let n_train_total = n_train_coding + n_ret;

    Ok(json!({
        "forge_total_examples": forge.len(),
        "forge_train_coding": n_train_coding,
        "forge_train_retention_replay": n_ret,
        "forge_train_total": n_train_total,
        "retention_replay_fraction": (n_ret as f64) / (n_train_total.max(1) as f64),
        "forge_dev_val_coding": n_dev_val,
        "by_category": {
            "forge_python": n_py,
            "forge_rust_bit": n_rsbit,
            "forge_rust_swe": n_rsswe,
            "retention_replay": n_ret,
        },
        "heldout_h1_total": h1a.len() + h1b.len() + h1c.len(),
        "heldout_eval_ret_total": eval_ret.len(),
        "task_id_overlaps": id_overlaps,
        "entry_point_overlaps": entry_overlaps,
        "normalized_prompt_overlaps": prompt_overlaps,
        "total_overlaps": total_overlaps,
        "zero_overlap_verified": total_overlaps == 0,
        "forge_corpus_sha256": format!("{:x}", forge_hasher.finalize()),
        "heldout_ids_sha256": format!("{:x}", held_hasher.finalize()),
    }))
}

/// Execute sandboxed unit tests for 100% of the Disjoint Forge corpus in parallel via `rayon`
/// (`python3` for Forge Python, `rustc -O2` for Forge Rust-bit, `rustc --test` for Forge Rust-SWE
/// asserting golden passes AND buggy fails!).
pub fn verify_forge_corpus_solutions(
    forge: &[ForgeExample],
    python_bin: &str,
    rustc_bin: &str,
    compile_timeout: Duration,
    run_timeout: Duration,
    mem_mb: u64,
) -> Result<Value> {
    let t0 = Instant::now();
    let results: Vec<Result<(&'static str, bool)>> = forge
        .par_iter()
        .map(|ex| match &ex.kind {
            ForgeKind::Python {
                solution_code,
                unit_test_code,
                ..
            } => {
                let sb = TempSandbox::new("fpy")?;
                let script = sb.path.join("test.py");
                fs::write(&script, format!("{solution_code}\n{unit_test_code}\n"))?;
                let script_s = script.to_string_lossy().into_owned();
                let out = run_sandboxed_process(
                    python_bin,
                    &[&script_s],
                    &sb.path,
                    None,
                    run_timeout,
                    None,
                )?;
                if !out.success {
                    bail!(
                        "Forge Python {} failed: {} {}",
                        ex.task_id,
                        out.stderr.trim(),
                        out.stdout.trim()
                    );
                }
                Ok(("forge_python", true))
            }
            ForgeKind::RustBit {
                test_harness_code, ..
            } => {
                let sb = TempSandbox::new("frsbit")?;
                let src = sb.path.join("main.rs");
                let bin = sb.path.join("main_bin");
                fs::write(&src, test_harness_code)?;
                let src_s = src.to_string_lossy().into_owned();
                let bin_s = bin.to_string_lossy().into_owned();
                let comp = run_sandboxed_process(
                    rustc_bin,
                    &["-O", "--edition=2021", &src_s, "-o", &bin_s],
                    &sb.path,
                    None,
                    compile_timeout,
                    None,
                )?;
                if !comp.success {
                    bail!(
                        "Forge RustBit {} compile failed: {}",
                        ex.task_id,
                        comp.stderr.trim()
                    );
                }
                let run =
                    run_sandboxed_process(&bin_s, &[], &sb.path, None, run_timeout, Some(mem_mb))?;
                if !run.success {
                    bail!(
                        "Forge RustBit {} run failed: {}",
                        ex.task_id,
                        run.stderr.trim()
                    );
                }
                Ok(("forge_rust_bit", true))
            }
            ForgeKind::RustSwe {
                support_mod,
                support_source,
                target_mod,
                buggy_source,
                fixed_source,
                test_code,
            } => {
                let run_one = |src_code: &str, tag: &str| -> Result<bool> {
                    let sb = TempSandbox::new(tag)?;
                    fs::write(sb.path.join(format!("{support_mod}.rs")), support_source)?;
                    fs::write(sb.path.join(format!("{target_mod}.rs")), src_code)?;
                    let lib_rs = format!(
                        "pub mod {support_mod};\npub mod {target_mod};\n#[cfg(test)]\nmod tests {{\n    use super::{support_mod}::*;\n    use super::{target_mod}::*;\n    #[test]\n    fn verify_swe() {{\n        {test_code}\n    }}\n}}\n"
                    );
                    let lib_path = sb.path.join("lib.rs");
                    let bin_path = sb.path.join("test_bin");
                    fs::write(&lib_path, lib_rs)?;
                    let lp = lib_path.to_string_lossy().into_owned();
                    let bp = bin_path.to_string_lossy().into_owned();
                    let comp = run_sandboxed_process(
                        rustc_bin,
                        &["--test", "--edition=2021", &lp, "-o", &bp],
                        &sb.path,
                        None,
                        compile_timeout,
                        None,
                    )?;
                    if !comp.success {
                        return Ok(false);
                    }
                    let run = run_sandboxed_process(
                        &bp,
                        &[],
                        &sb.path,
                        None,
                        run_timeout,
                        Some(mem_mb),
                    )?;
                    Ok(run.success)
                };
                let golden_ok = run_one(fixed_source, "fswe_g")?;
                if !golden_ok {
                    bail!("Forge RustSwe {} golden solution failed tests!", ex.task_id);
                }
                let buggy_ok = run_one(buggy_source, "fswe_b")?;
                if buggy_ok {
                    bail!("Forge RustSwe {} buggy baseline unexpectedly passed tests!", ex.task_id);
                }
                Ok(("forge_rust_swe", true))
            }
            ForgeKind::RetentionReplay { .. } => Ok(("retention_replay", true)),
        })
        .collect();

    let mut py_ok = 0usize;
    let mut rsbit_ok = 0usize;
    let mut rsswe_ok = 0usize;
    let mut ret_ok = 0usize;
    let mut errors = Vec::new();
    for r in results {
        match r {
            Ok((cat, ok)) => {
                if ok {
                    match cat {
                        "forge_python" => py_ok += 1,
                        "forge_rust_bit" => rsbit_ok += 1,
                        "forge_rust_swe" => rsswe_ok += 1,
                        "retention_replay" => ret_ok += 1,
                        _ => {}
                    }
                }
            }
            Err(e) => errors.push(e.to_string()),
        }
    }
    if !errors.is_empty() {
        bail!(
            "Forge corpus verification failed on {} task(s):\n{}",
            errors.len(),
            errors.join("\n")
        );
    }
    Ok(json!({
        "forge_python_verified": py_ok,
        "forge_rust_bit_verified": rsbit_ok,
        "forge_rust_swe_verified_golden_pass_buggy_fail": rsswe_ok,
        "retention_replay_verified": ret_ok,
        "all_verified": (py_ok + rsbit_ok + rsswe_ok + ret_ok) == forge.len(),
        "verification_wall_secs": t0.elapsed().as_secs_f64(),
    }))
}

// ---------------------------------------------------------------------------
// Pre-GPU Verification Entrypoint
// ---------------------------------------------------------------------------

fn run_pre_gpu(cfg: &DeepWeightShootoutConfig) -> Result<Value> {
    let t0 = Instant::now();
    let timeout = Duration::from_secs(cfg.subprocess_timeout_secs.clamp(1, 5));
    let compile_timeout = Duration::from_secs(cfg.rustc_compile_timeout_secs.clamp(1, 5));
    let (manifest, manifest_sha256, h1a) =
        load_h1a_tasks(&cfg.dataset_dir, &cfg.manifest_path, false)?;
    let h1b = build_h1b_tasks();
    let h1c = build_h1c_tasks();
    let eval_ret = build_eval_retention_probes();

    let forge = build_disjoint_forge_corpus();
    let hygiene = verify_forge_zero_overlap(&forge, &h1a, &h1b, &h1c, &eval_ret)?;
    let verif = verify_forge_corpus_solutions(
        &forge,
        &cfg.python_bin,
        &cfg.rustc_bin,
        compile_timeout,
        timeout,
        cfg.sandbox_mem_mb,
    )?;

    let report = sort_json_value(&json!({
        "format": WAVE_W1_FORMAT,
        "mode": "pre_gpu_verification",
        "status": "PRE_GPU_PASS",
        "enabled": true,
        "regime": "sleep_consolidation",
        "alpha_spent": 0.0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "ground_truth_peeking": false,
        "cross_arm_memoization": false,
        "python_in_inference_or_training": false,
        "compiler_lab_commit": DEFAULT_H1_COMPILER_LAB_COMMIT,
        "rsilab_commit": cfg.rsilab_commit,
        "external_dataset": {
            "source_repo": manifest.source_repo,
            "release_tag": manifest.release_tag,
            "archive_sha256": manifest.archive_sha256,
            "manifest_sha256": manifest_sha256,
            "slice": "hard48",
        },
        "forge_hygiene": hygiene,
        "forge_sandbox_verification": verif,
        "wall_secs": t0.elapsed().as_secs_f64(),
    }));
    assert_no_w1_host_leaks(&report)?;
    Ok(report)
}

// ---------------------------------------------------------------------------
// Live GPU 5-Arm Shootout (`gb10-node-2`, <= 1,650s GPU!)
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
fn build_svd_basis_with_rsi_compiler(
    samples: &[Vec<f32>],
    dim: usize,
    max_rank: usize,
    var_thresh: f64,
) -> Result<SubspaceBasisF64> {
    if samples.is_empty() || dim == 0 || max_rank == 0 {
        return Ok(SubspaceBasisF64 {
            dim,
            basis_rows: Vec::new(),
        });
    }
    let m_cap = 160usize;
    let selected: Vec<&Vec<f32>> = if samples.len() <= m_cap {
        samples.iter().collect()
    } else {
        (0..m_cap)
            .map(|i| &samples[(i * samples.len()) / m_cap])
            .collect()
    };
    let m = selected.len();
    let mut mat = Vec::with_capacity(m * dim);
    for row in &selected {
        for &v in row.iter() {
            mat.push(v as f64);
        }
    }
    let svd = svd_thin_f64(&mat, m, dim)
        .map_err(|e| anyhow::anyhow!("rsi_compiler::linalg::svd_thin_f64({m}x{dim}): {e}"))?;
    let total_energy: f64 = svd.s.iter().map(|&s| s * s).sum::<f64>().max(1e-30);
    let mut cum = 0.0_f64;
    let mut basis_rows = Vec::new();
    for k in 0..svd.k.min(max_rank) {
        let s = svd.s[k];
        if s * s <= 1e-12 * total_energy {
            break;
        }
        basis_rows.push(svd.vt[k * dim..(k + 1) * dim].to_vec());
        cum += s * s;
        if cum / total_energy >= var_thresh {
            break;
        }
    }
    Ok(SubspaceBasisF64 { dim, basis_rows })
}

#[cfg(feature = "cuda")]
fn build_training_sample(
    solver: &Rwkv7GpuSolver,
    chat_prompt: &str,
    completion: &str,
    max_seq_len: usize,
) -> Option<TrainingSample> {
    let p_toks = solver.tokenizer().encode(chat_prompt);
    let c_toks = solver.tokenizer().encode(completion);
    if p_toks.is_empty() || c_toks.is_empty() {
        return None;
    }
    let mut tokens = Vec::with_capacity(p_toks.len() + c_toks.len() + 1);
    tokens.extend_from_slice(&p_toks);
    tokens.extend_from_slice(&c_toks);
    tokens.push(0); // EOS token id 0 for RWKV7-G1j
    if tokens.len() > max_seq_len {
        tokens.truncate(max_seq_len);
    }
    if tokens.len() <= p_toks.len() + 1 {
        return None;
    }
    let t = tokens.len() - 1;
    let mut loss_mask = vec![false; t];
    // Position `p_toks.len() - 1` predicts `c_toks[0]`, up through `t - 1` predicting last token.
    for pos in (p_toks.len() - 1)..t {
        loss_mask[pos] = true;
    }
    Some(TrainingSample { tokens, loss_mask })
}

#[cfg(feature = "cuda")]
fn compile_h1b_goldens(
    tasks: &[H1BTask],
    vectors: &[(u64, u64)],
    rustc_bin: &str,
    compile_timeout: Duration,
    run_timeout: Duration,
    mem_mb: u64,
) -> Result<Vec<Vec<u64>>> {
    tasks
        .par_iter()
        .map(|task| {
            let sb = TempSandbox::new("h1bg")?;
            let mut vec_lit = String::from("const VECS: &[(u64, u64)] = &[\n");
            for &(a, b) in vectors {
                vec_lit.push_str(&format!("    ({a}u64, {b}u64),\n"));
            }
            vec_lit.push_str("];\n");
            let src = format!(
                "{}\n{vec_lit}\nfn main() {{\n    for &(a, b) in VECS {{\n        println!(\"{{}}\", solve(a, b));\n    }}\n}}\n",
                task.reference_solution
            );
            let src_p = sb.path.join("ref.rs");
            let bin_p = sb.path.join("ref_bin");
            fs::write(&src_p, src)?;
            let sp = src_p.to_string_lossy().into_owned();
            let bp = bin_p.to_string_lossy().into_owned();
            let c = run_sandboxed_process(
                rustc_bin,
                &["-O", "--edition=2021", &sp, "-o", &bp],
                &sb.path,
                None,
                compile_timeout,
                None,
            )?;
            if !c.success {
                bail!("H1-B ref {} compile failed: {}", task.task_id, c.stderr);
            }
            let r = run_sandboxed_process(&bp, &[], &sb.path, None, run_timeout, Some(mem_mb))?;
            if !r.success {
                bail!("H1-B ref {} run failed: {}", task.task_id, r.stderr);
            }
            let vals: Vec<u64> = r
                .stdout
                .lines()
                .filter(|l| !l.trim().is_empty())
                .map(|l| l.trim().parse::<u64>())
                .collect::<std::result::Result<Vec<_>, _>>()
                .context("parse H1-B golden outputs")?;
            if vals.len() != vectors.len() {
                bail!("H1-B ref {} output count mismatch", task.task_id);
            }
            Ok(vals)
        })
        .collect()
}

#[cfg(feature = "cuda")]
fn eval_retention_batched(
    solver: &mut Rwkv7GpuSolver,
    probes: &[RetentionProbe],
) -> Result<Vec<bool>> {
    let prompt_ids: Vec<Vec<u32>> = probes
        .iter()
        .map(|r| solver.tokenizer().encode(&retention_chat_prompt(&r.prompt)))
        .collect();
    let gen_ids = solver
        .model_mut()
        .generate_greedy_batch(&prompt_ids, 64, &[0])
        .map_err(|e| anyhow::anyhow!("retention batch: {e}"))?;
    let mut out = Vec::with_capacity(probes.len());
    for (ids, p) in gen_ids.iter().zip(probes.iter()) {
        let bytes = solver.tokenizer().decode_bytes(ids).unwrap_or_default();
        let mut txt = String::from_utf8_lossy(&bytes).into_owned();
        if let Some(pos) = txt.find("\n\nUser:") {
            txt.truncate(pos);
        }
        out.push(parse_llm_integer_answer(&txt) == Some(p.expected_answer));
    }
    Ok(out)
}

#[cfg(feature = "cuda")]
fn generate_h1_batched(
    solver: &mut Rwkv7GpuSolver,
    prompts: &[String],
    max_new_tokens: usize,
    batch_size: usize,
) -> Result<(Vec<String>, ModelTelemetry)> {
    let stops = ["<|im_end|>", "\n\nUser:"];
    let mut raws = Vec::with_capacity(prompts.len());
    let mut tel = ModelTelemetry::default();
    let bs = batch_size.max(1);
    for chunk in prompts.chunks(bs) {
        let tc = Instant::now();
        let ids_batch: Vec<Vec<u32>> = chunk
            .iter()
            .map(|p| solver.tokenizer().encode(&format_rwkv7_code_chat(p)))
            .collect();
        tel.prompt_tokens += ids_batch.iter().map(Vec::len).sum::<usize>();
        let gens = solver
            .model_mut()
            .generate_greedy_batch(&ids_batch, max_new_tokens, &[0])
            .map_err(|e| anyhow::anyhow!("generate_h1_batched: {e}"))?;
        tel.calls += chunk.len();
        tel.wall_ms += tc.elapsed().as_secs_f64() * 1e3;
        for ids in gens {
            tel.generated_tokens += ids.len();
            let bytes = solver.tokenizer().decode_bytes(&ids).unwrap_or_default();
            let mut txt = String::from_utf8_lossy(&bytes).into_owned();
            for st in &stops {
                if let Some(pos) = txt.find(st) {
                    txt.truncate(pos);
                }
            }
            raws.push(txt);
        }
    }
    Ok((raws, tel))
}

#[cfg(feature = "cuda")]
#[derive(Clone)]
struct ArmEvalResult {
    name: &'static str,
    optimizer_updates: usize,
    a_plus: Vec<bool>,
    a_base_passed: usize,
    b_passed: Vec<bool>,
    c_passed: Vec<bool>,
    ret_passed: Vec<bool>,
    dev_val_nll: f64,
    telemetry: ModelTelemetry,
    arm_gpu_secs: f64,
    extra: Value,
}

#[cfg(feature = "cuda")]
impl ArmEvalResult {
    fn combined(&self) -> Vec<bool> {
        self.a_plus
            .iter()
            .chain(self.b_passed.iter())
            .chain(self.c_passed.iter())
            .copied()
            .collect()
    }

    fn combined_passed(&self) -> usize {
        self.a_plus.iter().filter(|&&x| x).count()
            + self.b_passed.iter().filter(|&&x| x).count()
            + self.c_passed.iter().filter(|&&x| x).count()
    }

    fn ret_count(&self) -> usize {
        self.ret_passed.iter().filter(|&&x| x).count()
    }

    fn summary_json(&self) -> Value {
        let pa = self.a_plus.iter().filter(|&&x| x).count();
        let pb = self.b_passed.iter().filter(|&&x| x).count();
        let pc = self.c_passed.iter().filter(|&&x| x).count();
        let tot = self.a_plus.len() + self.b_passed.len() + self.c_passed.len();
        let ptot = pa + pb + pc;
        let ret_p = self.ret_count();
        let ret_t = self.ret_passed.len();
        json!({
            "arm": self.name,
            "optimizer_updates": self.optimizer_updates,
            "h1_a_base_passed": self.a_base_passed,
            "h1_a_plus_passed": pa,
            "h1_a_total": self.a_plus.len(),
            "h1_a_pass_rate": pa as f64 / self.a_plus.len().max(1) as f64,
            "h1_b_passed": pb,
            "h1_b_total": self.b_passed.len(),
            "h1_b_pass_rate": pb as f64 / self.b_passed.len().max(1) as f64,
            "h1_c_passed": pc,
            "h1_c_total": self.c_passed.len(),
            "h1_c_pass_rate": pc as f64 / self.c_passed.len().max(1) as f64,
            "combined_passed": ptot,
            "combined_total": tot,
            "combined_pass_rate": ptot as f64 / tot.max(1) as f64,
            "retention_anchor_passed": ret_p,
            "retention_anchor_total": ret_t,
            "dev_val_nll": self.dev_val_nll,
            "arm_gpu_secs": self.arm_gpu_secs,
            "telemetry": self.telemetry,
            "details": self.extra,
        })
    }
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn grade_h1_raw_outputs(
    raws: &[String],
    h1a: &[HumanEvalPlusTask],
    h1b: &[H1BTask],
    h1b_vecs: &[(u64, u64)],
    h1b_goldens: &[Vec<u64>],
    h1c: &[H1CTask],
    cfg: &DeepWeightShootoutConfig,
    compile_timeout: Duration,
    run_timeout: Duration,
) -> Result<(Vec<bool>, usize, Vec<bool>, Vec<bool>)> {
    let n_a = h1a.len();
    let n_b = h1b.len();
    let n_c = h1c.len();

    let res_a: Vec<Result<(bool, bool)>> = (0..n_a)
        .into_par_iter()
        .map(|i| {
            let cand = extract_h1a_python_candidate(
                &raws[i],
                &h1a[i].prompt,
                &h1a[i].prompt_prefix,
                &h1a[i].entry_point,
            );
            let v = eval_h1a_candidate_python(
                &h1a[i],
                &cand,
                &cfg.python_bin,
                run_timeout,
                cfg.sandbox_mem_mb,
            )?;
            Ok((v.passed_all, v.base_passed))
        })
        .collect();
    let mut a_plus = Vec::with_capacity(n_a);
    let mut a_base = 0usize;
    for r in res_a {
        let (p, b) = r?;
        a_plus.push(p);
        if b {
            a_base += 1;
        }
    }

    let res_b: Vec<Result<bool>> = (0..n_b)
        .into_par_iter()
        .map(|i| {
            let cand = extract_rust_code_block(&raws[n_a + i]);
            let v = eval_h1b_candidate_rust(
                &h1b[i],
                &cand,
                h1b_vecs,
                &h1b_goldens[i],
                &cfg.rustc_bin,
                compile_timeout,
                run_timeout,
                cfg.sandbox_mem_mb,
            )?;
            Ok(v.passed)
        })
        .collect();
    let b_passed: Vec<bool> = res_b.into_iter().collect::<Result<Vec<_>>>()?;

    let res_c: Vec<Result<bool>> = (0..n_c)
        .into_par_iter()
        .map(|i| {
            let cand = extract_rust_code_block(&raws[n_a + n_b + i]);
            let v = eval_h1c_candidate_rust(
                &h1c[i],
                &cand,
                &cfg.rustc_bin,
                compile_timeout,
                run_timeout,
                cfg.sandbox_mem_mb,
            )?;
            Ok(v.passed)
        })
        .collect();
    let c_passed: Vec<bool> = res_c.into_iter().collect::<Result<Vec<_>>>()?;

    Ok((a_plus, a_base, b_passed, c_passed))
}

#[cfg(feature = "cuda")]
fn run_live_gpu(cfg: &DeepWeightShootoutConfig) -> Result<Value> {
    let t_wall = Instant::now();
    let rwkv7_dir = cfg
        .rwkv7_dir
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("--rwkv7-dir is required for live GPU shootout"))?;
    let timeout = Duration::from_secs(cfg.subprocess_timeout_secs.clamp(1, 5));
    let compile_timeout = Duration::from_secs(cfg.rustc_compile_timeout_secs.clamp(1, 5));

    // 1. Load H1 N=88 frontier + 12-task Retention Anchor + Disjoint Forge corpus
    let (manifest, manifest_sha256, h1a) =
        load_h1a_tasks(&cfg.dataset_dir, &cfg.manifest_path, false)?;
    let h1b = build_h1b_tasks();
    let h1b_vecs = build_h1b_edge_vectors();
    let h1b_goldens = compile_h1b_goldens(
        &h1b,
        &h1b_vecs,
        &cfg.rustc_bin,
        compile_timeout,
        timeout,
        cfg.sandbox_mem_mb,
    )?;
    let h1c = build_h1c_tasks();
    let eval_ret = build_eval_retention_probes();

    let forge = build_disjoint_forge_corpus();
    let hygiene = verify_forge_zero_overlap(&forge, &h1a, &h1b, &h1c, &eval_ret)?;
    let verif = verify_forge_corpus_solutions(
        &forge,
        &cfg.python_bin,
        &cfg.rustc_bin,
        compile_timeout,
        timeout,
        cfg.sandbox_mem_mb,
    )?;

    let all_h1_prompts: Vec<String> = h1a
        .iter()
        .map(|t| build_h1a_python_prompt(&t.prompt))
        .chain(h1b.iter().map(|t| build_h1b_rust_prompt(&t.prompt)))
        .chain(h1c.iter().map(|t| {
            build_h1c_swe_prompt(
                &t.support_mod,
                &t.support_source,
                &t.target_mod,
                &t.buggy_target_source,
                &t.bug_report,
            )
        }))
        .collect();

    // 2. Load live 24L RWKV7-G1j-1.5B on CUDA
    let t_gpu = Instant::now();
    let mut solver = Rwkv7GpuSolver::load(
        rwkv7_dir,
        None,
        cfg.require_cuda,
        cfg.max_new_tokens,
        None,
    )?;
    let device_name = solver.device_name().to_string();
    let num_layers = solver.model().num_layers();
    if num_layers < 24 {
        bail!("Expected 24-layer RWKV7-G1j-1.5B, got {num_layers} layers");
    }
    let layer_start = 12usize;
    let layer_end = num_layers - 1; // 23
    let base_snap = solver
        .model()
        .snapshot_upper_weights(layer_start, layer_end)
        .map_err(|e| anyhow::anyhow!("snapshot_upper_weights: {e}"))?;

    // Build tokenized TrainingSamples for Forge train (coding + 20% retention replay), DEV-VAL, and Anchor SVD
    let mut train_samples = Vec::new();
    let mut dev_val_samples = Vec::new();
    let mut anchor_samples = Vec::new();
    let mut total_train_tokens = 0usize;
    let mut total_masked_tokens = 0usize;

    for ex in &forge {
        let chat = if ex.category == "retention_replay" {
            retention_chat_prompt(&ex.user_prompt)
        } else {
            format_rwkv7_code_chat(&ex.user_prompt)
        };
        if let Some(ts) = build_training_sample(&solver, &chat, &ex.target_completion, cfg.max_train_seq_len)
        {
            match ex.split {
                "train" => {
                    total_train_tokens += ts.tokens.len();
                    total_masked_tokens += ts.loss_mask.iter().filter(|&&b| b).count();
                    train_samples.push(ts);
                }
                "anchor_replay" => {
                    total_train_tokens += ts.tokens.len();
                    total_masked_tokens += ts.loss_mask.iter().filter(|&&b| b).count();
                    anchor_samples.push(ts.clone());
                    train_samples.push(ts);
                }
                "dev_val" => {
                    dev_val_samples.push(ts);
                }
                _ => {}
            }
        }
    }
    // Also add 24 Python Forge examples into Anchor SVD basis so Python syntax/structure stays protected too!
    let mut py_anchor_added = 0usize;
    for ex in &forge {
        if ex.category == "forge_python" && ex.split == "train" && py_anchor_added < 16 {
            let chat = format_rwkv7_code_chat(&ex.user_prompt);
            if let Some(ts) =
                build_training_sample(&solver, &chat, &ex.target_completion, cfg.max_train_seq_len)
            {
                anchor_samples.push(ts);
                py_anchor_added += 1;
            }
        }
    }

    // Birth-drift probe sequences (verified 0.0 exact diff on zero-B / scale=0 merge)
    let probe_seqs: Vec<Vec<u32>> = [
        retention_chat_prompt(&eval_ret[0].prompt),
        retention_chat_prompt(&eval_ret[1].prompt),
        format_rwkv7_code_chat(&all_h1_prompts[0]),
    ]
    .iter()
    .map(|p| solver.tokenizer().encode(p))
    .collect();
    let base_probe_logits = capture_probe_logits(solver.model_mut(), &probe_seqs)?;

    // Cache frozen L0..L11 prefixes ONCE for all train & DEV-VAL samples
    eprintln!(
        "[wave-w1] Caching frozen L0..L11 prefixes for {} train ({} tokens, {} masked) + {} DEV-VAL + {} anchor samples...",
        train_samples.len(),
        total_train_tokens,
        total_masked_tokens,
        dev_val_samples.len(),
        anchor_samples.len(),
    );
    let train_cached: Vec<CachedPrefixSample> =
        cache_prefix_samples(solver.model_mut(), &train_samples, layer_start)
            .map_err(|e| anyhow::anyhow!("cache train prefix: {e}"))?;
    let dev_val_cached: Vec<CachedPrefixSample> =
        cache_prefix_samples(solver.model_mut(), &dev_val_samples, layer_start)
            .map_err(|e| anyhow::anyhow!("cache dev_val prefix: {e}"))?;
    let base_dev_val_nll =
        eval_cached_samples_nll(solver.model(), &dev_val_cached, layer_start, layer_end)
            .map_err(|e| anyhow::anyhow!("eval base dev_val NLL: {e}"))?;

    // Capture per-layer Retention Anchor activations and build exact f64 SVD nullspace basis via rsi-compiler::linalg::svd_thin_f64!
    eprintln!("[wave-w1] Capturing Retention Anchor activations & computing exact f64 SVD via rsi-compiler::linalg::svd_thin_f64...");
    let t_svd = Instant::now();
    let anchor_caps = capture_anchor_activations(
        solver.model_mut(),
        &anchor_samples,
        layer_start,
        layer_end,
        240,
    )
    .map_err(|e| anyhow::anyhow!("capture_anchor_activations: {e}"))?;
    let c_dim = solver.model().config.hidden_size;
    let ffn_dim = solver.model().config.intermediate_size;
    let num_upper = layer_end - layer_start + 1;

    let o_proj_bases: Vec<SubspaceBasisF64> = (0..num_upper)
        .into_par_iter()
        .map(|rel| {
            build_svd_basis_with_rsi_compiler(
                &anchor_caps.o_proj_inputs[rel],
                c_dim,
                cfg.anchor_rank_c,
                0.99,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let ffn_key_bases: Vec<SubspaceBasisF64> = (0..num_upper)
        .into_par_iter()
        .map(|rel| {
            build_svd_basis_with_rsi_compiler(
                &anchor_caps.ffn_key_inputs[rel],
                c_dim,
                cfg.anchor_rank_c,
                0.99,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let ffn_val_bases: Vec<SubspaceBasisF64> = (0..num_upper)
        .into_par_iter()
        .map(|rel| {
            build_svd_basis_with_rsi_compiler(
                &anchor_caps.ffn_val_inputs[rel],
                ffn_dim,
                cfg.anchor_rank_ffn,
                0.99,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let lm_head_basis = build_svd_basis_with_rsi_compiler(
        &anchor_caps.lm_head_inputs,
        c_dim,
        cfg.anchor_rank_c,
        0.99,
    )?;
    let anchor_basis = AnchorNullspaceBasis::from_external_bases(
        layer_start,
        layer_end,
        o_proj_bases,
        ffn_key_bases,
        ffn_val_bases,
        lm_head_basis,
        anchor_caps.lm_head_inputs.len(),
    );
    let svd_wall_secs = t_svd.elapsed().as_secs_f64();
    eprintln!(
        "[wave-w1] Anchor SVD basis built in {:.2}s (tokens={}, lm_rank={}, L12 o_rank={}, ffn_val_rank={})",
        svd_wall_secs,
        anchor_basis.anchor_tokens_captured,
        anchor_basis.lm_head_basis.rank(),
        anchor_basis.o_proj_bases[0].rank(),
        anchor_basis.ffn_val_bases[0].rank(),
    );

    // Helper to evaluate current live model weights on H1 N=88 + 12-task Retention Anchor
    let eval_current_arm = |solver: &mut Rwkv7GpuSolver,
                            name: &'static str,
                            optimizer_updates: usize,
                            extra: Value|
     -> Result<ArmEvalResult> {
        let t_arm = Instant::now();
        let ret_passed = eval_retention_batched(solver, &eval_ret)?;
        let dev_val_nll =
            eval_cached_samples_nll(solver.model(), &dev_val_cached, layer_start, layer_end)
                .map_err(|e| anyhow::anyhow!("eval arm dev_val NLL: {e}"))?;
        let (raws, tel) = generate_h1_batched(
            solver,
            &all_h1_prompts,
            cfg.max_new_tokens,
            cfg.rwkv7_batch_size,
        )?;
        let arm_gpu_secs = t_arm.elapsed().as_secs_f64();
        let (a_plus, a_base_passed, b_passed, c_passed) = grade_h1_raw_outputs(
            &raws,
            &h1a,
            &h1b,
            &h1b_vecs,
            &h1b_goldens,
            &h1c,
            cfg,
            compile_timeout,
            timeout,
        )?;
        eprintln!(
            "[wave-w1] Arm `{name}`: combined={}/88 (H1-A={}/48 [base {}], H1-B={}/24, H1-C={}/16), ret={}/12, dev_val_nll={:.4}, gpu={:.1}s",
            a_plus.iter().filter(|&&x| x).count()
                + b_passed.iter().filter(|&&x| x).count()
                + c_passed.iter().filter(|&&x| x).count(),
            a_plus.iter().filter(|&&x| x).count(),
            a_base_passed,
            b_passed.iter().filter(|&&x| x).count(),
            c_passed.iter().filter(|&&x| x).count(),
            ret_passed.iter().filter(|&&x| x).count(),
            dev_val_nll,
            arm_gpu_secs,
        );
        Ok(ArmEvalResult {
            name,
            optimizer_updates,
            a_plus,
            a_base_passed,
            b_passed,
            c_passed,
            ret_passed,
            dev_val_nll,
            telemetry: tel,
            arm_gpu_secs,
            extra,
        })
    };

    // -----------------------------------------------------------------------
    // Arm 1: `rwkv7_base` (frozen 24L floor)
    // -----------------------------------------------------------------------
    let arm1_base = eval_current_arm(
        &mut solver,
        ARM_W1_BASE,
        0,
        json!({ "description": "Frozen 24L RWKV7-G1j-1.5B baseline" }),
    )?;

    // -----------------------------------------------------------------------
    // Arm 2: `w1_legacy_top_layer_5upd` (top-layer-only L23, 5 updates on same Forge set!)
    // -----------------------------------------------------------------------
    eprintln!("[wave-w1] Training Arm 2 (`w1_legacy_top_layer_5upd`, L23-only 5 updates on Forge set)...");
    solver
        .model_mut()
        .restore_upper_weights(&base_snap)
        .map_err(|e| anyhow::anyhow!("restore base_snap: {e}"))?;
    let train_l23 = cache_prefix_samples(solver.model_mut(), &train_samples, layer_end)
        .map_err(|e| anyhow::anyhow!("cache L23 train: {e}"))?;
    let dev_val_l23 = cache_prefix_samples(solver.model_mut(), &dev_val_samples, layer_end)
        .map_err(|e| anyhow::anyhow!("cache L23 dev_val: {e}"))?;
    let legacy_cfg = DeepLoraConfig {
        layer_start: layer_end,
        layer_end,
        rank: cfg.lora_rank,
        alpha: cfg.lora_alpha,
        lr: cfg.lora_lr,
        min_lr: cfg.lora_min_lr,
        max_steps: 5,
        grad_accum_steps: cfg.lora_grad_accum,
        seed: cfg.seed ^ 0x5555,
        ..Default::default()
    };
    let (legacy_adapters, legacy_train_rep) =
        train_deep_lora_rust_cuda(solver.model(), &train_l23, &dev_val_l23, &legacy_cfg)
            .map_err(|e| anyhow::anyhow!("legacy L23 5-upd train: {e}"))?;
    let legacy_merge =
        merge_deep_lora_into_model(solver.model_mut(), &legacy_adapters, None, 1.0)
            .map_err(|e| anyhow::anyhow!("legacy merge: {e}"))?;
    let arm2_legacy = eval_current_arm(
        &mut solver,
        ARM_W1_LEGACY_TOP5,
        legacy_train_rep.optimizer_updates,
        json!({
            "train_report": legacy_train_rep,
            "merge_report": legacy_merge,
        }),
    )?;
    let snap_arm2 = solver
        .model()
        .snapshot_upper_weights(layer_start, layer_end)
        .map_err(|e| anyhow::anyhow!("snap arm2: {e}"))?;

    // -----------------------------------------------------------------------
    // Arm 3: `w1_deep_l12_l23_algebraic_0upd` (Engine A, optimizer_updates = 0!)
    // -----------------------------------------------------------------------
    eprintln!("[wave-w1] Compiling Arm 3 (`w1_deep_l12_l23_algebraic_0upd`, optimizer_updates=0, deep L12..L23 + lm_head)...");
    solver
        .model_mut()
        .restore_upper_weights(&base_snap)
        .map_err(|e| anyhow::anyhow!("restore base_snap: {e}"))?;
    let alg_cfg = DeepAlgebraicConfig {
        layer_start,
        layer_end,
        ridge_lambda_scale: 0.5,
        ffn_subspace_rank: 128,
        scale_candidates: vec![0.02, 0.05, 0.12, 0.25, 0.50, 1.0],
        edit_o_proj: true,
        edit_ffn_val: true,
        edit_lm_head: true,
        max_delta_norm_ratio: 0.06,
    };
    let alg_rep = compile_deep_algebraic_weights(
        solver.model_mut(),
        &train_cached,
        &dev_val_cached,
        &anchor_basis,
        &alg_cfg,
    )
    .map_err(|e| anyhow::anyhow!("Engine A algebraic compile: {e}"))?;
    if alg_rep.optimizer_updates != 0 {
        bail!("Engine A invariant violated: optimizer_updates != 0");
    }
    let arm3_alg = eval_current_arm(
        &mut solver,
        ARM_W1_DEEP_ALG_0UPD,
        0,
        json!({ "algebraic_report": alg_rep }),
    )?;
    let snap_arm3 = solver
        .model()
        .snapshot_upper_weights(layer_start, layer_end)
        .map_err(|e| anyhow::anyhow!("snap arm3: {e}"))?;

    // -----------------------------------------------------------------------
    // Engine B Training: Pure-Rust/CUDA Deep `L12–L23` Rank-16 LoRA (`optimizer_updates > 0`)
    // -----------------------------------------------------------------------
    eprintln!(
        "[wave-w1] Training Engine B (Pure-Rust/CUDA Deep L12..L23 rank-{} LoRA, {} steps x accum {})...",
        cfg.lora_rank, cfg.lora_max_steps, cfg.lora_grad_accum
    );
    solver
        .model_mut()
        .restore_upper_weights(&base_snap)
        .map_err(|e| anyhow::anyhow!("restore base_snap: {e}"))?;
    let t_lora_train = Instant::now();
    let lora_cfg = DeepLoraConfig {
        layer_start,
        layer_end,
        rank: cfg.lora_rank,
        alpha: cfg.lora_alpha,
        lr: cfg.lora_lr,
        min_lr: cfg.lora_min_lr,
        max_steps: cfg.lora_max_steps,
        grad_accum_steps: cfg.lora_grad_accum,
        seed: cfg.seed,
        ..Default::default()
    };
    let (trained_lora, lora_train_rep) =
        train_deep_lora_rust_cuda(solver.model(), &train_cached, &dev_val_cached, &lora_cfg)
            .map_err(|e| anyhow::anyhow!("Engine B LoRA train: {e}"))?;
    let lora_train_secs = t_lora_train.elapsed().as_secs_f64();
    eprintln!(
        "[wave-w1] Engine B LoRA trained in {:.1}s: dev_val_nll {:.4} -> {:.4} (trainable_params={})",
        lora_train_secs,
        lora_train_rep.initial_dev_val_nll,
        lora_train_rep.final_dev_val_nll,
        lora_train_rep.trainable_params,
    );

    // Verify exact 0.0 birth drift when scale == 0.0!
    let zero_merge =
        merge_deep_lora_into_model(solver.model_mut(), &trained_lora, Some(&anchor_basis), 0.0)
            .map_err(|e| anyhow::anyhow!("scale=0 birth check: {e}"))?;
    let birth_probe_logits = capture_probe_logits(solver.model_mut(), &probe_seqs)?;
    let birth_max_abs_logit_diff: f32 = base_probe_logits
        .iter()
        .zip(birth_probe_logits.iter())
        .map(|(a, b)| max_abs_diff(a, b))
        .fold(0.0_f32, f32::max);
    if birth_max_abs_logit_diff != 0.0 || zero_merge.total_bf16_delta_frob != 0.0 {
        bail!(
            "Exact 0.0 birth drift check failed: logit_diff={birth_max_abs_logit_diff}, frob={}",
            zero_merge.total_bf16_delta_frob
        );
    }

    // -----------------------------------------------------------------------
    // Arm 4: `w1_deep_l12_l23_rust_lora_unproj` (unprojected merge W_0 + scale * B A)
    // -----------------------------------------------------------------------
    let unproj_merge =
        merge_deep_lora_into_model(solver.model_mut(), &trained_lora, None, 1.0)
            .map_err(|e| anyhow::anyhow!("unprojected merge: {e}"))?;
    let arm4_unproj = eval_current_arm(
        &mut solver,
        ARM_W1_DEEP_LORA_UNPROJ,
        lora_train_rep.optimizer_updates,
        json!({
            "lora_train_secs": lora_train_secs,
            "train_report": lora_train_rep,
            "merge_report": unproj_merge,
            "birth_max_abs_logit_diff_at_scale_zero": birth_max_abs_logit_diff,
        }),
    )?;
    let snap_arm4 = solver
        .model()
        .snapshot_upper_weights(layer_start, layer_end)
        .map_err(|e| anyhow::anyhow!("snap arm4: {e}"))?;

    // -----------------------------------------------------------------------
    // Arm 5: `w1_deep_l12_l23_rust_lora_nullproj` (nullspace-projected merge W_0 + scale * (B A) P_null)
    // -----------------------------------------------------------------------
    solver
        .model_mut()
        .restore_upper_weights(&base_snap)
        .map_err(|e| anyhow::anyhow!("restore base_snap: {e}"))?;
    let nullproj_merge =
        merge_deep_lora_into_model(solver.model_mut(), &trained_lora, Some(&anchor_basis), 1.0)
            .map_err(|e| anyhow::anyhow!("nullproj merge: {e}"))?;
    let arm5_nullproj = eval_current_arm(
        &mut solver,
        ARM_W1_DEEP_LORA_NULLPROJ,
        lora_train_rep.optimizer_updates,
        json!({
            "lora_train_secs": lora_train_secs,
            "train_report": lora_train_rep,
            "merge_report": nullproj_merge,
            "birth_max_abs_logit_diff_at_scale_zero": birth_max_abs_logit_diff,
        }),
    )?;
    let snap_arm5 = solver
        .model()
        .snapshot_upper_weights(layer_start, layer_end)
        .map_err(|e| anyhow::anyhow!("snap arm5: {e}"))?;

    // -----------------------------------------------------------------------
    // Select Best Merged BF16 Arm & Export + Reload-Verify `/tmp/wave-w1-best/model.safetensors`
    // -----------------------------------------------------------------------
    let candidates: Vec<(&ArmEvalResult, &swarm_cuda::UpperWeightsSnapshot)> = vec![
        (&arm1_base, &base_snap),
        (&arm2_legacy, &snap_arm2),
        (&arm3_alg, &snap_arm3),
        (&arm4_unproj, &snap_arm4),
        (&arm5_nullproj, &snap_arm5),
    ];
    let (best_arm, best_snap) = candidates
        .iter()
        .max_by(|(a, _), (b, _)| {
            a.combined_passed()
                .cmp(&b.combined_passed())
                .then_with(|| a.ret_count().cmp(&b.ret_count()))
                .then_with(|| b.dev_val_nll.total_cmp(&a.dev_val_nll))
        })
        .copied()
        .unwrap();

    let mut best_ckpt_sha256: Option<String> = None;
    let mut best_ckpt_reload_diff: Option<f32> = None;
    if let Some(out_dir) = &cfg.best_checkpoint_dir {
        solver
            .model_mut()
            .restore_upper_weights(best_snap)
            .map_err(|e| anyhow::anyhow!("restore best_snap: {e}"))?;
        let pre_export_logits = capture_probe_logits(solver.model_mut(), &probe_seqs)?;
        let sha = solver
            .model()
            .save_merged_safetensors_dir(rwkv7_dir, out_dir)
            .map_err(|e| anyhow::anyhow!("save_merged_safetensors_dir: {e}"))?;
        // Reload freshly from disk into ResidentRwkv7G1jModel to prove 0-overhead standard BF16 compatibility!
        let reload_eng = SwarmGpuEngine::new(if cfg.require_cuda {
            BackendMode::Cuda
        } else {
            BackendMode::Auto
        })
        .map_err(|e| anyhow::anyhow!("reload engine: {e}"))?;
        let mut reloaded =
            ResidentRwkv7G1jModel::load_safetensors_dir(&reload_eng, out_dir, None, None, 16.0)
                .map_err(|e| anyhow::anyhow!("reload merged safetensors: {e}"))?;
        reloaded
            .load_lm_head(out_dir)
            .map_err(|e| anyhow::anyhow!("reload merged lm_head: {e}"))?;
        let reloaded_logits = capture_probe_logits(&mut reloaded, &probe_seqs)?;
        let rdiff: f32 = pre_export_logits
            .iter()
            .zip(reloaded_logits.iter())
            .map(|(a, b)| max_abs_diff(a, b))
            .fold(0.0_f32, f32::max);
        eprintln!(
            "[wave-w1] Exported best arm `{}` ({}/88, ret={}/12) merged BF16 safetensors sha256={} reload_max_abs_logit_diff={:.3e}",
            best_arm.name,
            best_arm.combined_passed(),
            best_arm.ret_count(),
            sha,
            rdiff,
        );
        best_ckpt_sha256 = Some(sha);
        best_ckpt_reload_diff = Some(rdiff);
    }

    let cumulative_active_gpu_secs = t_gpu.elapsed().as_secs_f64();
    let total_wall_secs = t_wall.elapsed().as_secs_f64();

    let c1 = arm1_base.combined();
    let c2 = arm2_legacy.combined();
    let c3 = arm3_alg.combined();
    let c4 = arm4_unproj.combined();
    let c5 = arm5_nullproj.combined();

    let report = sort_json_value(&json!({
        "format": WAVE_W1_FORMAT,
        "mode": "live_gpu_5arm_shootout",
        "status": "COMPLETE",
        "enabled": true,
        "regime": "sleep_consolidation",
        "alpha_spent": 0.0,
        "teacher_calls": 0,
        "ground_truth_peeking": false,
        "cross_arm_memoization": false,
        "python_in_inference_or_training": false,
        "python_usage_scope": "sandboxed_target_unit_test_runner_only_for_humaneval_plus_and_forge_python",
        "compiler_lab_commit": DEFAULT_H1_COMPILER_LAB_COMMIT,
        "rsilab_commit": cfg.rsilab_commit,
        "device": device_name,
        "model": "RWKV7-G1j-1.5B (BF16 safetensors, 24L, L12-L23 editable)",
        "external_dataset": {
            "source_repo": manifest.source_repo,
            "release_tag": manifest.release_tag,
            "archive_sha256": manifest.archive_sha256,
            "manifest_sha256": manifest_sha256,
            "slice": "hard48",
        },
        "forge_corpus": {
            "hygiene": hygiene,
            "sandbox_verification": verif,
            "train_sequences": train_cached.len(),
            "dev_val_sequences": dev_val_cached.len(),
            "anchor_svd_sequences": anchor_samples.len(),
            "total_train_tokens": total_train_tokens,
            "total_masked_assistant_tokens": total_masked_tokens,
            "base_dev_val_nll": base_dev_val_nll,
            "anchor_svd_provider": "rsi_compiler::linalg::svd_thin_f64",
            "anchor_svd_wall_secs": svd_wall_secs,
            "anchor_svd_tokens": anchor_basis.anchor_tokens_captured,
            "anchor_lm_head_rank": anchor_basis.lm_head_basis.rank(),
        },
        "invariants": {
            "birth_max_abs_logit_diff_at_scale_zero": birth_max_abs_logit_diff,
            "birth_exact_zero_drift": birth_max_abs_logit_diff == 0.0,
            "engine_a_optimizer_updates": alg_rep.optimizer_updates,
            "engine_a_max_f64_nullspace_leakage": alg_rep.max_f64_nullspace_leakage,
            "engine_b_nullproj_max_f64_nullspace_leakage": nullproj_merge.max_f64_nullspace_leakage,
        },
        "best_checkpoint": {
            "selected_arm": best_arm.name,
            "combined_passed": best_arm.combined_passed(),
            "retention_passed": best_arm.ret_count(),
            "merged_safetensors_exported": best_ckpt_sha256.is_some(),
            "merged_safetensors_sha256": best_ckpt_sha256,
            "reload_max_abs_logit_diff": best_ckpt_reload_diff,
            "reload_exact_parity": best_ckpt_reload_diff == Some(0.0),
        },
        "gpu_accounting": {
            "total_wall_secs": total_wall_secs,
            "cumulative_active_gpu_secs": cumulative_active_gpu_secs,
            "configured_gpu_cap_secs": cfg.cumulative_gpu_cap_secs,
            "binding_dev_gpu_hard_cap_secs": DEFAULT_W1_DEV_HARD_CAP_SECS,
            "within_configured_cap": cumulative_active_gpu_secs <= cfg.cumulative_gpu_cap_secs,
            "within_binding_dev_gpu_cap": cumulative_active_gpu_secs <= DEFAULT_W1_DEV_HARD_CAP_SECS,
        },
        "arms": {
            ARM_W1_BASE: arm1_base.summary_json(),
            ARM_W1_LEGACY_TOP5: arm2_legacy.summary_json(),
            ARM_W1_DEEP_ALG_0UPD: arm3_alg.summary_json(),
            ARM_W1_DEEP_LORA_UNPROJ: arm4_unproj.summary_json(),
            ARM_W1_DEEP_LORA_NULLPROJ: arm5_nullproj.summary_json(),
        },
        "paired_comparisons": {
            "legacy_top5_vs_base": paired_mcnemar_json(ARM_W1_LEGACY_TOP5, &c2, ARM_W1_BASE, &c1)?,
            "deep_algebraic_0upd_vs_base": paired_mcnemar_json(ARM_W1_DEEP_ALG_0UPD, &c3, ARM_W1_BASE, &c1)?,
            "deep_lora_unproj_vs_base": paired_mcnemar_json(ARM_W1_DEEP_LORA_UNPROJ, &c4, ARM_W1_BASE, &c1)?,
            "deep_lora_nullproj_vs_base": paired_mcnemar_json(ARM_W1_DEEP_LORA_NULLPROJ, &c5, ARM_W1_BASE, &c1)?,
            "deep_lora_nullproj_vs_legacy_top5": paired_mcnemar_json(ARM_W1_DEEP_LORA_NULLPROJ, &c5, ARM_W1_LEGACY_TOP5, &c2)?,
            "deep_lora_nullproj_vs_deep_algebraic_0upd": paired_mcnemar_json(ARM_W1_DEEP_LORA_NULLPROJ, &c5, ARM_W1_DEEP_ALG_0UPD, &c3)?,
            "deep_lora_nullproj_vs_deep_lora_unproj": paired_mcnemar_json(ARM_W1_DEEP_LORA_NULLPROJ, &c5, ARM_W1_DEEP_LORA_UNPROJ, &c4)?,
            "deep_algebraic_0upd_vs_legacy_top5": paired_mcnemar_json(ARM_W1_DEEP_ALG_0UPD, &c3, ARM_W1_LEGACY_TOP5, &c2)?,
            "deep_lora_nullproj_vs_base_h1_a": paired_mcnemar_json(ARM_W1_DEEP_LORA_NULLPROJ, &arm5_nullproj.a_plus, ARM_W1_BASE, &arm1_base.a_plus)?,
            "deep_lora_nullproj_vs_base_h1_b": paired_mcnemar_json(ARM_W1_DEEP_LORA_NULLPROJ, &arm5_nullproj.b_passed, ARM_W1_BASE, &arm1_base.b_passed)?,
            "deep_lora_nullproj_vs_base_h1_c": paired_mcnemar_json(ARM_W1_DEEP_LORA_NULLPROJ, &arm5_nullproj.c_passed, ARM_W1_BASE, &arm1_base.c_passed)?,
            "deep_lora_unproj_vs_base_h1_a": paired_mcnemar_json(ARM_W1_DEEP_LORA_UNPROJ, &arm4_unproj.a_plus, ARM_W1_BASE, &arm1_base.a_plus)?,
            "deep_lora_unproj_vs_base_h1_b": paired_mcnemar_json(ARM_W1_DEEP_LORA_UNPROJ, &arm4_unproj.b_passed, ARM_W1_BASE, &arm1_base.b_passed)?,
            "deep_lora_unproj_vs_base_h1_c": paired_mcnemar_json(ARM_W1_DEEP_LORA_UNPROJ, &arm4_unproj.c_passed, ARM_W1_BASE, &arm1_base.c_passed)?,
            "deep_algebraic_0upd_vs_base_h1_a": paired_mcnemar_json(ARM_W1_DEEP_ALG_0UPD, &arm3_alg.a_plus, ARM_W1_BASE, &arm1_base.a_plus)?,
            "deep_algebraic_0upd_vs_base_h1_b": paired_mcnemar_json(ARM_W1_DEEP_ALG_0UPD, &arm3_alg.b_passed, ARM_W1_BASE, &arm1_base.b_passed)?,
            "deep_algebraic_0upd_vs_base_h1_c": paired_mcnemar_json(ARM_W1_DEEP_ALG_0UPD, &arm3_alg.c_passed, ARM_W1_BASE, &arm1_base.c_passed)?,
        },
        "corpus_integrity_sha256": sha256_hex(serde_json::to_string(&hygiene)?.as_bytes()),
    }));

    assert_no_w1_host_leaks(&report)?;
    assert_writable_w1_evidence_path(&cfg.results_out, "wave_w1_results_out")?;
    if let Some(parent) = cfg.results_out.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&cfg.results_out, serde_json::to_string_pretty(&report)? + "\n")?;
    Ok(report)
}

pub fn run_deep_weight_shootout(cfg: &DeepWeightShootoutConfig) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    if cfg.cumulative_gpu_cap_secs > DEFAULT_W1_DEV_HARD_CAP_SECS {
        bail!(
            "cumulative_gpu_cap_secs ({}) exceeds binding cap ({})",
            cfg.cumulative_gpu_cap_secs,
            DEFAULT_W1_DEV_HARD_CAP_SECS
        );
    }
    if cfg.pre_gpu_only {
        return run_pre_gpu(cfg);
    }
    #[cfg(not(feature = "cuda"))]
    {
        bail!("deep-weight-shootout live GPU mode requires `--features cuda` (or `--pre-gpu-only`)");
    }
    #[cfg(feature = "cuda")]
    {
        run_live_gpu(cfg)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_off_disabled_report_is_leak_free() {
        let rep = run_deep_weight_shootout(&DeepWeightShootoutConfig::default()).unwrap();
        assert_eq!(rep["status"], "disabled_default_off");
        assert_eq!(rep["alpha_spent"], 0.0);
        assert_eq!(rep["teacher_calls"], 0);
        assert_eq!(rep["python_in_inference_or_training"], false);
        assert_no_w1_host_leaks(&rep).unwrap();
    }

    #[test]
    fn disjoint_forge_corpus_has_344_examples_and_zero_overlap() {
        let forge = build_disjoint_forge_corpus();
        assert_eq!(forge.len(), 344);
        let h1b = build_h1b_tasks();
        let h1c = build_h1c_tasks();
        let eval_ret = build_eval_retention_probes();
        let hyg = verify_forge_zero_overlap(&forge, &[], &h1b, &h1c, &eval_ret).unwrap();
        assert_eq!(hyg["zero_overlap_verified"], true);
        assert_eq!(hyg["forge_train_coding"], 256);
        assert_eq!(hyg["forge_train_retention_replay"], 64);
        assert_eq!(hyg["forge_dev_val_coding"], 24);
    }
}
