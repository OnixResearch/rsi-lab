#![forbid(unsafe_code)]

//! Sprint 13 Wave B2 (`swarm-frontier-b2`):
//! 1. **Lever 1 — Stacked 2-Generation `0`-Update Deep Algebraic Weight-Space Programming**
//!    (`Gen-0 -> Gen-1 -> Gen-2` vs. Compute-Matched `StaticCtrl`, `L12–L23` + `lm_head` Woodbury
//!    + fresh `AnchorNullspaceBasis` `P_null`, `optimizer_updates = 0`, `teacher_calls = 0`):
//!    - Splits the strictly disjoint `344`-task Forge corpus (`0%` overlap with `H1 N = 88` &
//!      `12`-task `eval_ret`, verified programmatically) into **Forge-A (`172` verified tasks)**
//!      and **Forge-B (`172` verified tasks, harder half + `20%` Retention Replay in each half)**.
//!    - Compiles `Gen-1` on **Forge-A** (`0.0` birth drift, `12/12` retention gate).
//!    - Runs autonomous **`Gen-1` Self-Harvest** (`B = 16` early-exit public-verified search,
//!      `0` hidden peeking, strict anti-forgery AST lint, `0` canonical fallback) on Forge-B +
//!      unsolved Forge-A.
//!    - Compiles compute-matched **`StaticCtrl`** (2nd algebraic pass on Forge-A ONLY, fresh
//!      `P_null`) vs. **`Gen-2`** (2nd algebraic pass on Forge-A + `Gen-1` verified Forge-B
//!      self-discoveries, exact same rank/config/fresh `P_null`).
//!    - Evaluates `Gen-0`, `Gen-1`, `StaticCtrl`, and `Gen-2` on `H1 N = 88` + `12`-task Retention
//!      Anchor + `DEV-VAL`, then selects the best `0`-update checkpoint among
//!      `{Gen-2, Gen-1, Wave W1}` strictly on **`DEV-VAL`** (zero H1 peeking!).
//! 2. **Lever 2 — High-Precision Blind Consensus Selector + Full `B = 128` Early-Exit Cascade**:
//!    - Upgrades strictly-blind (zero hidden test peeking) selection:
//!      - **HumanEval+ (`H1-A`):** Balanced docstring example extractor + `32` type-aware
//!        randomized edge/boundary inputs (empty, singleton, negative, zero, duplicates,
//!        sorted/reverse, boundary ints) -> exact output-equivalence clustering over clean
//!        public-passing candidates -> largest cluster -> shortest clean AST (`ast_nodes`) +
//!        highest `mean_logprob`!
//!      - **compiler-lab (`H1-B`, `rustc -O2`):** `128` shared 64-bit boundary vectors equivalence
//!        clustering -> largest cluster -> shortest clean Rust AST/token count + highest
//!        `mean_logprob`!
//!      - **Multi-File Rust SWE (`H1-C`, `rustc --test`):** Clean public pass + `0` test edits +
//!        minimal line diff + highest `mean_logprob`!
//!    - Runs full **`B = 128` Early-Exit Cascade** (`Stage-1 B = 16`, `Stage-2 B = 112` on
//!      unresolved) on the `DEV-VAL`-selected best `0`-update algebraic checkpoint, and compares
//!      BOTH upgraded Wave B2 selector AND legacy Wave B1 selector on the exact same `B = 128`
//!      candidate pool (`0` extra GPU cost for causal selector-precision ablation!).
//!
//! Governance invariants (`AGENTS.md` §1):
//! - Strictly default-off (`--enable-experiment` required).
//! - `optimizer_updates = 0`, `teacher_calls = 0`, `campaign_alpha_spent = 0.0`, `alpha_spent = 0.0`.
//! - `zero_hidden_test_peeking = true`, `anti_forgery_ast_lint_active = true`.
//! - `python_in_inference_or_training = false` (Python used ONLY as sandboxed target unit-test
//!   runner for external `HumanEval+` and Forge Python unit tests).

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

use crate::backend::sort_json_value;
use crate::deep_weight_shootout::{
    ForgeExample, ForgeKind, build_disjoint_forge_corpus, verify_forge_corpus_solutions,
    verify_forge_zero_overlap,
};
use crate::grow_consolidate::build_eval_retention_probes;
use crate::hard_frontier_bench::{
    DEFAULT_H1_COMPILER_LAB_COMMIT, DEFAULT_H1_DATASET_DIR, DEFAULT_H1_MANIFEST_PATH,
    DEFAULT_H1_PYTHON_BIN, DEFAULT_H1_RUSTC_BIN, DEFAULT_H1_RUSTC_COMPILE_TIMEOUT_SECS,
    DEFAULT_H1_SANDBOX_MEM_MB, DEFAULT_H1_SUBPROCESS_TIMEOUT_SECS, H1BTask, H1CTask,
    HumanEvalPlusTask, assert_no_h1_host_leaks, build_h1b_edge_vectors, build_h1b_tasks,
    build_h1c_tasks, load_h1a_tasks, run_sandboxed_process, validate_safe_rust_candidate,
};
use crate::rwkv_mega_swarm::contains_forbidden_host_token;
use crate::swarm_frontier_b0::{
    compile_and_run_h1b_public_vectors, compile_and_test_h1c_public, line_diff_distance,
    lint_h1b_rust_candidate, lint_h1c_swe_candidate, normalize_python_code, normalize_rust_code,
    paired_mcnemar_report, truncate_ascii_bytes,
};
use crate::swarm_frontier_b1::{
    EXPECTED_W1_CHECKPOINT_SHA256, pass_vec_to_bits, sha256_file_streaming,
};

#[cfg(feature = "cuda")]
use crate::grow_consolidate::{RetentionProbe, build_dev_retention_anchors};
#[cfg(feature = "cuda")]
use crate::hard_frontier_bench::{
    build_h1a_python_prompt, build_h1b_rust_prompt, build_h1c_swe_prompt,
    eval_h1a_candidate_python, eval_h1b_candidate_rust, eval_h1c_candidate_rust,
    extract_h1a_python_candidate, extract_rust_code_block,
};
#[cfg(feature = "cuda")]
use crate::hybrid_mix::{capture_probe_logits, retention_chat_prompt};
#[cfg(feature = "cuda")]
use crate::looped_wsp::SplitMix64;
#[cfg(feature = "cuda")]
use crate::rwkv_mega_swarm::{read_process_hwm_bytes, read_process_rss_bytes};
#[cfg(feature = "cuda")]
use crate::rwkv_walls::Rwkv7GpuSolver;
#[cfg(feature = "cuda")]
use crate::skill_cache::parse_llm_integer_answer;
#[cfg(feature = "cuda")]
use crate::swarm_frontier_b0::{
    eval_and_select_h1a_blind as eval_and_select_h1a_legacy_b1,
    eval_and_select_h1b_blind as eval_and_select_h1b_legacy_b1,
    eval_and_select_h1c_blind as eval_and_select_h1c_legacy_b1, stage1_sampling_profile,
};
#[cfg(feature = "cuda")]
use rsi_compiler::linalg::svd_thin_f64;
#[cfg(feature = "cuda")]
use swarm_cuda::deep_weight_engine::{
    AnchorNullspaceBasis, CachedPrefixSample, DeepAlgebraicConfig, DeepAlgebraicReport,
    SubspaceBasisF64, TrainingSample, cache_prefix_samples, capture_anchor_activations,
    compile_deep_algebraic_weights, eval_cached_samples_nll,
};
#[cfg(feature = "cuda")]
use swarm_cuda::{BackendMode, ResidentRwkv7G1jModel, SwarmGpuEngine, max_abs_diff};
#[cfg(feature = "cuda")]
use swarm_model::rwkv7_tokenizer::RwkvTokenizer;

// ---------------------------------------------------------------------------
// Constants & Published Wave B1 Reference Anchors (Exact Verified N = 88 Bits)
// ---------------------------------------------------------------------------

pub const WAVE_B2_FORMAT: &str = "rwkv-clm-wave-b2-stacked-alg-swarm/1";
pub const DEFAULT_B2_OUT_PATH: &str = "data/evidence/wave_b2_stacked_alg_swarm.json";
pub const DEFAULT_B2_SEED: u64 = 20_261_130_022;
pub const DEFAULT_B2_GPU_WALL_CAP_SECS: f64 = 1_620.0;
pub const DEFAULT_B2_DEV_GPU_HARD_CAP_SECS: f64 = 1_800.0;
pub const DEFAULT_B2_STAGE1_B: usize = 16;
pub const DEFAULT_B2_STAGE2_B: usize = 112; // Stage-1 (16) + Stage-2 (112) = B = 128!
pub const DEFAULT_B2_HARVEST_B: usize = 16;
pub const DEFAULT_B2_RWKV_MAX_TOK_A: usize = 208;
pub const DEFAULT_B2_RWKV_MAX_TOK_B: usize = 176;
pub const DEFAULT_B2_RWKV_MAX_TOK_C: usize = 304;
pub const DEFAULT_B2_PASS1_MAX_TOK: usize = 384;
pub const DEFAULT_B2_EARLY_FINISH_FRAC: f64 = 0.75;
pub const DEFAULT_B2_BRANCH_SAMPLE_STEPS: usize = 20;
pub const DEFAULT_B2_CPU_THREADS: usize = 16;
pub const DEFAULT_B2_H1A_RANDOM_PROBES: usize = 32;

/// Published verified Wave B1 (`data/evidence/wave_b1_distilled_latent_swarm.json`) exact pass bits
/// on `H1 N = 88` (`48` H1-A + `24` H1-B + `16` H1-C) for transparent reference comparison.
pub const WAVE_B1_REF_SWARM_NONE_BITS: &str =
    "0001000001100000000010000010011010100101011010010100000100000000010000000000000000000000";
pub const WAVE_B1_REF_SWARM_NONE_PASSED: usize = 18;
pub const WAVE_B1_REF_SWARM_NONE_ORACLE: usize = 26;
pub const WAVE_B1_REF_SWARM_NONE_PREC: f64 = 18.0 / 26.0;
pub const WAVE_B1_REF_QWEN3_SINGLE_BITS: &str =
    "0101011101101010100110011111111011110111010011010100100101000110101010100100001010000000";
pub const WAVE_B1_REF_QWEN3_SINGLE_PASSED: usize = 44;

static B2_SANDBOX_SEQ: AtomicU64 = AtomicU64::new(0);

// ---------------------------------------------------------------------------
// Configuration & Governance Firewalls
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct SwarmFrontierB2Config {
    pub enabled: bool,
    pub pre_gpu_only: bool,
    pub dataset_dir: PathBuf,
    pub manifest_path: PathBuf,
    pub out_path: PathBuf,
    /// Frozen base `RWKV7-G1j-1.5B` directory (`Gen-0`).
    pub base_rwkv7_dir: Option<PathBuf>,
    /// Wave W1 merged BF16 `0`-update algebraic checkpoint (`SHA-256 = 713cbb61…`) for DEV-VAL comparison.
    pub w1_rwkv7_dir: Option<PathBuf>,
    pub expected_w1_sha256: String,
    pub require_cuda: bool,
    pub seed: u64,
    pub stage1_b: usize,
    pub stage2_b: usize,
    pub harvest_b: usize,
    pub rwkv_max_tok_a: usize,
    pub rwkv_max_tok_b: usize,
    pub rwkv_max_tok_c: usize,
    pub pass1_max_tok: usize,
    pub early_finish_frac: f64,
    pub branch_sample_steps: usize,
    pub max_train_seq_len: usize,
    pub anchor_rank_c: usize,
    pub anchor_rank_ffn: usize,
    pub smoke_limit: usize,
    pub cpu_threads: usize,
    pub python_bin: String,
    pub rustc_bin: String,
    pub subprocess_timeout_secs: u64,
    pub rustc_compile_timeout_secs: u64,
    pub sandbox_mem_mb: u64,
    pub gpu_wall_cap_secs: f64,
    pub rsilab_commit: String,
}

impl Default for SwarmFrontierB2Config {
    fn default() -> Self {
        Self {
            enabled: false,
            pre_gpu_only: false,
            dataset_dir: PathBuf::from(DEFAULT_H1_DATASET_DIR),
            manifest_path: PathBuf::from(DEFAULT_H1_MANIFEST_PATH),
            out_path: PathBuf::from(DEFAULT_B2_OUT_PATH),
            base_rwkv7_dir: None,
            w1_rwkv7_dir: None,
            expected_w1_sha256: EXPECTED_W1_CHECKPOINT_SHA256.to_string(),
            require_cuda: true,
            seed: DEFAULT_B2_SEED,
            stage1_b: DEFAULT_B2_STAGE1_B,
            stage2_b: DEFAULT_B2_STAGE2_B,
            harvest_b: DEFAULT_B2_HARVEST_B,
            rwkv_max_tok_a: DEFAULT_B2_RWKV_MAX_TOK_A,
            rwkv_max_tok_b: DEFAULT_B2_RWKV_MAX_TOK_B,
            rwkv_max_tok_c: DEFAULT_B2_RWKV_MAX_TOK_C,
            pass1_max_tok: DEFAULT_B2_PASS1_MAX_TOK,
            early_finish_frac: DEFAULT_B2_EARLY_FINISH_FRAC,
            branch_sample_steps: DEFAULT_B2_BRANCH_SAMPLE_STEPS,
            max_train_seq_len: 384,
            anchor_rank_c: 48,
            anchor_rank_ffn: 96,
            smoke_limit: 0,
            cpu_threads: DEFAULT_B2_CPU_THREADS,
            python_bin: DEFAULT_H1_PYTHON_BIN.to_string(),
            rustc_bin: DEFAULT_H1_RUSTC_BIN.to_string(),
            subprocess_timeout_secs: DEFAULT_H1_SUBPROCESS_TIMEOUT_SECS,
            rustc_compile_timeout_secs: DEFAULT_H1_RUSTC_COMPILE_TIMEOUT_SECS,
            sandbox_mem_mb: DEFAULT_H1_SANDBOX_MEM_MB,
            gpu_wall_cap_secs: DEFAULT_B2_GPU_WALL_CAP_SECS,
            rsilab_commit: "unpinned".to_string(),
        }
    }
}

pub fn disabled_report() -> Value {
    sort_json_value(&json!({
        "format": WAVE_B2_FORMAT,
        "status": "DISABLED_BY_DEFAULT",
        "enable_experiment": false,
        "enabled": false,
        "regime": "pure_rust_stacked_2gen_0upd_algebraic_and_b128_consensus_swarm",
        "optimizer_updates": 0,
        "teacher_calls": 0,
        "zero_hidden_test_peeking": true,
        "ground_truth_peeking": false,
        "anti_forgery_ast_lint_active": true,
        "python_in_inference_or_training": false,
        "campaign_alpha_spent": 0.0,
        "alpha_spent": 0.0,
        "production_bundle_untouched": true,
        "active_campaign_ledgers_untouched": true,
        "message": "Pass --enable-experiment to execute Wave B2 (Stacked 2-Gen 0-Update Deep Algebraic Weight-Space Programming + High-Precision Blind Consensus B=128 Swarm)."
    }))
}

pub fn assert_writable_b2_out_path(path: &Path) -> Result<()> {
    let s = path.to_string_lossy().replace('\\', "/");
    for forbidden in [
        "runs/coord/r2/best/bundle",
        "data/campaigns",
        "data/registry.jsonl",
        "ratchet.json",
        "configs/",
        "crates/",
        "docs/",
    ] {
        if s.contains(forbidden) {
            bail!("refusing to write Wave B2 output into protected path `{forbidden}`");
        }
    }
    Ok(())
}

pub fn assert_no_b2_host_leaks(report: &Value) -> Result<()> {
    assert_no_h1_host_leaks(report)?;
    let ser = serde_json::to_string(report)?;
    if let Some(tok) = contains_forbidden_host_token(&ser) {
        bail!("Wave B2 host-leak check failed: found forbidden token `{tok}`");
    }
    for extra in [
        concat!("/ho", "me/"),
        concat!("/Us", "ers/"),
        concat!("/ro", "ot/"),
        concat!("/nix/", "store/"),
        concat!("/tm", "p/"),
        concat!("192.", "168."),
        concat!("100.", "64."),
        concat!("127.", "0.0."),
        concat!("spa", "rk-"),
        concat!("asp", "en"),
    ] {
        if ser.contains(extra) {
            bail!("Wave B2 host-leak check failed: found forbidden token `{extra}`");
        }
    }
    Ok(())
}

struct B2SandboxDir {
    path: PathBuf,
}

impl B2SandboxDir {
    fn new(tag: &str) -> Result<Self> {
        let seq = B2_SANDBOX_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("rsi_b2_{tag}_{pid}_{seq}"));
        if path.exists() {
            let _ = fs::remove_dir_all(&path);
        }
        fs::create_dir_all(&path)?;
        Ok(Self { path })
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for B2SandboxDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn sha256_bytes_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

pub fn bits_to_pass_vec(bits: &str) -> Vec<bool> {
    bits.bytes().map(|b| b == b'1').collect()
}

// ---------------------------------------------------------------------------
// Disjoint Forge-A (172) / Forge-B (172) Stratified Split + Zero-Overlap Proof
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct ForgeSplitAB {
    pub forge_a: Vec<ForgeExample>,
    pub forge_b: Vec<ForgeExample>,
    pub forge_a_train_coding: Vec<ForgeExample>,
    pub forge_a_anchor_replay: Vec<ForgeExample>,
    pub forge_a_dev_val: Vec<ForgeExample>,
    pub forge_b_train_coding: Vec<ForgeExample>,
    pub forge_b_anchor_replay: Vec<ForgeExample>,
    pub forge_b_dev_val: Vec<ForgeExample>,
    pub combined_dev_val: Vec<ForgeExample>,
    pub split_sha256: String,
}

/// Deterministically split the `344`-example disjoint Forge corpus into:
/// - **Forge-A (`172` verified tasks)**: `56` Python train + `44` RustBit train + `28` RustSwe
///   train = `128` train coding + `32` Retention Replay (`20.0%` of `160` train) + `12` DEV-VAL.
/// - **Forge-B (`172` verified tasks — harder/second half)**: `56` Python train + `44` RustBit
///   train + `28` RustSwe train = `128` train coding + `32` Retention Replay (`20.0%` of `160`
///   train) + `12` DEV-VAL.
/// Verifies `Forge-A ∩ Forge-B == ∅` programmatically!
pub fn split_forge_into_ab(forge: &[ForgeExample]) -> Result<ForgeSplitAB> {
    let mut py_tr = Vec::new();
    let mut py_dv = Vec::new();
    let mut rb_tr = Vec::new();
    let mut rb_dv = Vec::new();
    let mut swe_tr = Vec::new();
    let mut swe_dv = Vec::new();
    let mut ret_all = Vec::new();

    for ex in forge {
        match (ex.category, ex.split) {
            ("forge_python", "train") => py_tr.push(ex.clone()),
            ("forge_python", "dev_val") => py_dv.push(ex.clone()),
            ("forge_rust_bit", "train") => rb_tr.push(ex.clone()),
            ("forge_rust_bit", "dev_val") => rb_dv.push(ex.clone()),
            ("forge_rust_swe", "train") => swe_tr.push(ex.clone()),
            ("forge_rust_swe", "dev_val") => swe_dv.push(ex.clone()),
            ("retention_replay", "anchor_replay") => ret_all.push(ex.clone()),
            other => bail!("unexpected Forge category/split: {other:?}"),
        }
    }

    if py_tr.len() != 112
        || py_dv.len() != 8
        || rb_tr.len() != 88
        || rb_dv.len() != 8
        || swe_tr.len() != 56
        || swe_dv.len() != 8
        || ret_all.len() != 64
    {
        bail!(
            "unexpected Forge counts: py=({},{}) rb=({},{}) swe=({},{}) ret={}",
            py_tr.len(),
            py_dv.len(),
            rb_tr.len(),
            rb_dv.len(),
            swe_tr.len(),
            swe_dv.len(),
            ret_all.len()
        );
    }

    // Partition each category into Forge-A (first half) and Forge-B (second/harder half) while
    // keeping any shared normalized-prompt group strictly on the SAME side so Forge-A ∩ Forge-B
    // has ZERO task-ID overlap AND ZERO normalized-prompt overlap!
    let norm_p = |ex: &ForgeExample| -> String {
        ex.user_prompt.split_whitespace().collect::<Vec<_>>().join(" ")
    };

    // Helper: split a slice into (side_a, side_b) of exact sizes (target_a, items.len() - target_a)
    // without ever splitting two items with the same normalized prompt across sides!
    // Respects `pinned_side` (for prompts already assigned to A or B in another split, e.g. dev_val).
    let split_grouped = |items: &[ForgeExample],
                         target_a: usize,
                         pinned: &mut BTreeMap<String, bool>|
     -> Result<(Vec<ForgeExample>, Vec<ForgeExample>)> {
        let mut groups: Vec<(String, Vec<ForgeExample>)> = Vec::new();
        let mut g_idx: BTreeMap<String, usize> = BTreeMap::new();
        for ex in items {
            let k = norm_p(ex);
            if let Some(&idx) = g_idx.get(&k) {
                groups[idx].1.push(ex.clone());
            } else {
                let idx = groups.len();
                g_idx.insert(k.clone(), idx);
                groups.push((k, vec![ex.clone()]));
            }
        }
        let mut a_out = Vec::with_capacity(target_a);
        let mut b_out = Vec::with_capacity(items.len().saturating_sub(target_a));
        let mut free_groups: Vec<(String, Vec<ForgeExample>)> = Vec::new();
        for (k, v) in groups {
            if let Some(&is_a) = pinned.get(&k) {
                if is_a {
                    a_out.extend(v);
                } else {
                    b_out.extend(v);
                }
            } else {
                free_groups.push((k, v));
            }
        }
        // Assign free groups preserving order (earlier/simpler -> A, later/harder -> B),
        // respecting exact `target_a` capacity using DP/greedy fit for multi-item groups.
        let need_a = target_a.saturating_sub(a_out.len());
        // Subset-sum DP over group sizes to guarantee exact `need_a` while preferring early indices!
        let m = free_groups.len();
        let mut dp = vec![vec![false; need_a + 1]; m + 1];
        dp[m][0] = true;
        for i in (0..m).rev() {
            let sz = free_groups[i].1.len();
            for s in 0..=need_a {
                let take = sz <= s && dp[i + 1][s - sz];
                let skip = dp[i + 1][s];
                dp[i][s] = take || skip;
            }
        }
        if !dp[0][need_a] {
            bail!("cannot partition {} items into exact target_a={target_a} without splitting prompt groups", items.len());
        }
        let mut rem = need_a;
        for (i, (k, v)) in free_groups.into_iter().enumerate() {
            let sz = v.len();
            if sz <= rem && dp[i + 1][rem - sz] {
                pinned.insert(k, true);
                a_out.extend(v);
                rem -= sz;
            } else {
                pinned.insert(k, false);
                b_out.extend(v);
            }
        }
        Ok((a_out, b_out))
    };

    let mut pinned: BTreeMap<String, bool> = BTreeMap::new();
    let (py_dv_a, py_dv_b) = split_grouped(&py_dv, 4, &mut pinned)?;
    let (rb_dv_a, rb_dv_b) = split_grouped(&rb_dv, 4, &mut pinned)?;
    let (swe_dv_a, swe_dv_b) = split_grouped(&swe_dv, 4, &mut pinned)?;
    let (py_tr_a, py_tr_b) = split_grouped(&py_tr, 56, &mut pinned)?;
    let (rb_tr_a, rb_tr_b) = split_grouped(&rb_tr, 44, &mut pinned)?;
    let (swe_tr_a, swe_tr_b) = split_grouped(&swe_tr, 28, &mut pinned)?;
    let (forge_a_anchor_replay, forge_b_anchor_replay) = split_grouped(&ret_all, 32, &mut pinned)?;

    let mut forge_a_train_coding = Vec::with_capacity(128);
    let mut forge_b_train_coding = Vec::with_capacity(128);
    forge_a_train_coding.extend(py_tr_a);
    forge_b_train_coding.extend(py_tr_b);
    forge_a_train_coding.extend(rb_tr_a);
    forge_b_train_coding.extend(rb_tr_b);
    forge_a_train_coding.extend(swe_tr_a);
    forge_b_train_coding.extend(swe_tr_b);

    let mut forge_a_dev_val = Vec::with_capacity(12);
    let mut forge_b_dev_val = Vec::with_capacity(12);
    forge_a_dev_val.extend(py_dv_a);
    forge_b_dev_val.extend(py_dv_b);
    forge_a_dev_val.extend(rb_dv_a);
    forge_b_dev_val.extend(rb_dv_b);
    forge_a_dev_val.extend(swe_dv_a);
    forge_b_dev_val.extend(swe_dv_b);

    let mut forge_a = Vec::with_capacity(172);
    forge_a.extend(forge_a_train_coding.iter().cloned());
    forge_a.extend(forge_a_anchor_replay.iter().cloned());
    forge_a.extend(forge_a_dev_val.iter().cloned());

    let mut forge_b = Vec::with_capacity(172);
    forge_b.extend(forge_b_train_coding.iter().cloned());
    forge_b.extend(forge_b_anchor_replay.iter().cloned());
    forge_b.extend(forge_b_dev_val.iter().cloned());

    if forge_a.len() != 172 || forge_b.len() != 172 {
        bail!(
            "Forge-A/Forge-B split mismatch: {} vs {}",
            forge_a.len(),
            forge_b.len()
        );
    }

    // Programmatically verify 0% overlap between Forge-A and Forge-B by task_id and normalized prompt!
    let a_ids: BTreeSet<&str> = forge_a.iter().map(|e| e.task_id.as_str()).collect();
    let b_ids: BTreeSet<&str> = forge_b.iter().map(|e| e.task_id.as_str()).collect();
    let id_inter = a_ids.intersection(&b_ids).count();
    let a_prompts: BTreeSet<String> = forge_a
        .iter()
        .map(|e| e.user_prompt.split_whitespace().collect::<Vec<_>>().join(" "))
        .collect();
    let b_prompts: BTreeSet<String> = forge_b
        .iter()
        .map(|e| e.user_prompt.split_whitespace().collect::<Vec<_>>().join(" "))
        .collect();
    let prompt_inter = a_prompts.intersection(&b_prompts).count();
    if id_inter != 0 || prompt_inter != 0 {
        bail!("Forge-A/Forge-B overlap detected: ids={id_inter}, prompts={prompt_inter}");
    }

    let mut combined_dev_val = Vec::with_capacity(24);
    combined_dev_val.extend(forge_a_dev_val.iter().cloned());
    combined_dev_val.extend(forge_b_dev_val.iter().cloned());

    let mut h = Sha256::new();
    for ex in &forge_a {
        h.update(b"A:");
        h.update(ex.task_id.as_bytes());
        h.update(b"\n");
    }
    for ex in &forge_b {
        h.update(b"B:");
        h.update(ex.task_id.as_bytes());
        h.update(b"\n");
    }
    let split_sha256 = format!("{:x}", h.finalize());

    Ok(ForgeSplitAB {
        forge_a,
        forge_b,
        forge_a_train_coding,
        forge_a_anchor_replay,
        forge_a_dev_val,
        forge_b_train_coding,
        forge_b_anchor_replay,
        forge_b_dev_val,
        combined_dev_val,
        split_sha256,
    })
}

/// Deterministically interleave `base` sequences with `discoveries` so uniform stride VJP sampling
/// (`max_vjp_tokens = 384` inside `compile_deep_algebraic_weights`) captures a balanced spectrum of
/// BOTH Forge-A AND `Gen-1` verified Forge-B self-discoveries (never starving the tail!).
pub fn interleave_samples<T: Clone>(base: &[T], discoveries: &[T]) -> Vec<T> {
    if discoveries.is_empty() {
        return base.to_vec();
    }
    if base.is_empty() {
        return discoveries.to_vec();
    }
    let total = base.len() + discoveries.len();
    let mut out = Vec::with_capacity(total);
    let mut bi = 0usize;
    let mut di = 0usize;
    // Bresenham-style exact ratio interleaving
    let mut acc = 0usize;
    for _ in 0..total {
        acc += discoveries.len();
        if di < discoveries.len() && (acc >= total || bi >= base.len()) {
            out.push(discoveries[di].clone());
            di += 1;
            acc = acc.saturating_sub(total);
        } else if bi < base.len() {
            out.push(base[bi].clone());
            bi += 1;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Lever 2: Upgraded Strictly-Blind High-Precision Consensus Selector (V2)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct UniqueCandidateV2 {
    pub code: String,
    pub norm_key: String,
    pub vote_count: usize,
    pub first_slot: usize,
    pub best_mean_logprob: f64,
    pub sum_mean_logprob: f64,
    pub ast_complexity: usize,
}

#[derive(Debug, Clone)]
pub struct CandidatePublicEvalV2 {
    pub uniq_idx: usize,
    pub anti_forgery_ok: bool,
    pub syntax_or_compile_ok: bool,
    pub public_passed: usize,
    pub public_total: usize,
    pub passed_all_public: bool,
    pub cluster_key: Option<String>,
    pub probe_errors: usize,
    pub probes_total: usize,
    pub distinct_probe_outputs: usize,
    pub ast_nodes: usize,
    pub diff_lines: usize,
    pub diag_snippet: String,
}

#[derive(Debug, Clone)]
pub struct TaskSelectionOutcomeV2 {
    pub selected_code: String,
    pub selected_uniq_idx: usize,
    pub selected_cluster_votes: usize,
    pub selected_ast_nodes: usize,
    pub selected_mean_logprob: f64,
    pub total_candidates: usize,
    pub unique_candidates: usize,
    pub anti_forgery_rejected_candidates: usize,
    pub public_passing_candidates: usize,
    pub early_exit_qualified: bool,
    pub docstring_examples_checked: usize,
    pub boundary_probes_count: usize,
}

/// Deduplicate candidates while tracking exact vote count, best/mean RWKV-7 log-probability, and
/// clean code complexity.
pub fn deduplicate_candidates_v2(
    raw_codes: &[String],
    mean_logprobs: &[f64],
    is_python: bool,
) -> Vec<UniqueCandidateV2> {
    let mut map: BTreeMap<String, usize> = BTreeMap::new();
    let mut uniq: Vec<UniqueCandidateV2> = Vec::new();
    for (slot, code) in raw_codes.iter().enumerate() {
        let lp = mean_logprobs.get(slot).copied().unwrap_or(-10.0);
        let key = if is_python {
            normalize_python_code(code)
        } else {
            normalize_rust_code(code)
        };
        if let Some(&idx) = map.get(&key) {
            uniq[idx].vote_count += 1;
            if lp.is_finite() && lp > uniq[idx].best_mean_logprob {
                uniq[idx].best_mean_logprob = lp;
            }
            if lp.is_finite() {
                uniq[idx].sum_mean_logprob += lp;
            }
        } else {
            let idx = uniq.len();
            let complexity = estimate_rust_ast_token_count(&key);
            map.insert(key.clone(), idx);
            uniq.push(UniqueCandidateV2 {
                code: code.clone(),
                norm_key: key,
                vote_count: 1,
                first_slot: slot,
                best_mean_logprob: if lp.is_finite() { lp } else { -10.0 },
                sum_mean_logprob: if lp.is_finite() { lp } else { -10.0 },
                ast_complexity: complexity,
            });
        }
    }
    uniq
}

/// Clean Rust AST/token complexity proxy (counts lexical tokens excluding comments/whitespace).
pub fn estimate_rust_ast_token_count(norm_code: &str) -> usize {
    let mut count = 0usize;
    let mut in_ident = false;
    for ch in norm_code.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            if !in_ident {
                count += 1;
                in_ident = true;
            }
        } else {
            in_ident = false;
            if !ch.is_whitespace() {
                count += 1;
            }
        }
    }
    count.max(1)
}

/// Upgraded Wave B2 HumanEval+ strictly-blind sandboxed evaluator:
/// - Extracts ALL public docstring examples (balanced-paren call parser supporting `>>>`, `==`,
///   `=>`, `->`, `assert`, `#` comments).
/// - Synthesizes `32` type-aware randomized edge/boundary inputs (empty, singleton, negative, zero,
///   duplicates, sorted/reverse-sorted, boundary ints/floats, punctuation/case strings) IN ADDITION
///   to all docstring inputs!
/// - Runs strict AST anti-forgery lint AND computes exact Python `ast_nodes` complexity.
/// - ZERO access to hidden HumanEval+ tests (`task.test`, `base_input`, `plus_input`, `canonical_solution`).
const B2_H1A_PUBLIC_BATCH_SCRIPT: &str = r##"
import ast, copy, hashlib, json, math, random, re, resource, signal, socket, subprocess, sys, urllib.request, http.client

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

def _extract_balanced_call(line, entry_point):
    needle = f"{entry_point}("
    start = line.find(needle)
    if start < 0:
        return None, None
    depth = 0
    in_str = None
    esc = False
    i = start + len(entry_point)
    while i < len(line):
        ch = line[i]
        if in_str is not None:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == in_str:
                in_str = None
        else:
            if ch in ("'", '"'):
                in_str = ch
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0:
                    return line[start:i + 1], line[i + 1:]
        i += 1
    return None, None

def _try_literal_eval(s):
    s = s.strip().rstrip(",;.")
    if not s:
        return False, None
    try:
        return True, ast.literal_eval(s)
    except Exception:
        return False, None

def _parse_sig_info(prompt, entry_point):
    try:
        tree = ast.parse(prompt + "\n    pass\n")
    except Exception:
        return [], []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == entry_point:
            names = [a.arg for a in node.args.args]
            anns = [ast.unparse(a.annotation) if a.annotation is not None else "" for a in node.args.args]
            return names, anns
    return [], []

def _parse_public_examples(prompt, entry_point):
    examples = []
    seen_expr = set()
    arg_names, _ = _parse_sig_info(prompt, entry_point)
    lines = prompt.splitlines()
    for i, line in enumerate(lines):
        s = line.strip()
        # Format A: Input: a = ..., b = ... / Output: ...
        if s.lower().startswith("input:"):
            rhs = s[6:].strip()
            try:
                call_node = ast.parse(f"_f({rhs})", mode="eval").body
                if isinstance(call_node, ast.Call):
                    pos_args = [ast.literal_eval(a) for a in call_node.args]
                    kw_map = {kw.arg: ast.literal_eval(kw.value) for kw in call_node.keywords if kw.arg}
                    if kw_map and arg_names:
                        args = []
                        ok_all = True
                        for nm in arg_names:
                            if nm in kw_map:
                                args.append(kw_map[nm])
                            else:
                                ok_all = False
                                break
                        if not ok_all:
                            args = list(kw_map.values())
                    else:
                        args = pos_args if pos_args else list(kw_map.values())
                    if args:
                        exp_ok = False
                        exp_val = None
                        for j in range(i + 1, min(len(lines), i + 4)):
                            nxt = lines[j].strip()
                            if nxt.lower().startswith("output:"):
                                exp_ok, exp_val = _try_literal_eval(nxt[7:])
                                break
                        key = (repr(args), repr(exp_val) if exp_ok else None)
                        if key not in seen_expr:
                            seen_expr.add(key)
                            examples.append((args, exp_val if exp_ok else None, exp_ok, s[:60]))
            except Exception:
                pass
            continue
        # Format B: entry_point(...) == / => / -> / doctest >>>
        if f"{entry_point}(" not in s:
            continue
        if s.startswith("def "):
            continue
        call_str, rest = _extract_balanced_call(s, entry_point)
        if not call_str:
            continue
        try:
            call_node = ast.parse(call_str, mode="eval").body
            if not isinstance(call_node, ast.Call):
                continue
            args = [ast.literal_eval(a) for a in call_node.args]
            if call_node.keywords:
                continue
        except Exception:
            continue
        exp_ok = False
        exp_val = None
        rest_s = rest.strip()
        for sep in ("==", "=>", "->", "# returns", "# =>", "#->"):
            if rest_s.startswith(sep):
                rhs = rest_s[len(sep):].strip()
                if "#" in rhs and not (rhs.startswith("'") or rhs.startswith('"')):
                    rhs = rhs.split("#", 1)[0].strip()
                exp_ok, exp_val = _try_literal_eval(rhs)
                if exp_ok:
                    break
        if not exp_ok and s.startswith(">>>") and i + 1 < len(lines):
            nxt = lines[i + 1].strip()
            if nxt and not nxt.startswith(">>>") and not nxt.startswith('"""') and not nxt.startswith("'''"):
                exp_ok, exp_val = _try_literal_eval(nxt)
        key = (repr(args), repr(exp_val) if exp_ok else None)
        if key not in seen_expr:
            seen_expr.add(key)
            examples.append((args, exp_val if exp_ok else None, exp_ok, call_str))
    return examples

def _gen_edge_int(rng, step, base=None, max_abs_ref=None):
    # Keep integer probes domain-scaled around observed docstring magnitudes so exponential/prime
    # functions (e.g. prime_fib(n) with examples 1..5) never hang on n=1024!
    cap = 24
    if max_abs_ref is not None:
        cap = max(12, min(200, max_abs_ref * 3 + 6))
    elif base is not None:
        cap = max(12, min(200, abs(base) * 3 + 6))
    edges = [0, 1, -1, 2, -2, 3, 4, 5, 6, 7, -3, 8, 9, 10, -5, 11, 12]
    edges = [x for x in edges if abs(x) <= cap]
    if step < len(edges):
        return edges[step]
    if base is not None and step % 2 == 0:
        cand = base + rng.choice([-4, -2, -1, 1, 2, 3, 4, 5])
        return max(-cap, min(cap, cand))
    return rng.randint(-cap, cap)

def _gen_edge_float(rng, step, base=None):
    edges = [0.0, 1.0, -1.0, 0.5, -0.5, 0.001, -0.001, 2.5, -2.5, 3.14159, 10.0, -10.0, 100.25]
    if step < len(edges):
        return edges[step]
    if base is not None and step % 2 == 0:
        return round(base + rng.uniform(-5.0, 5.0), 4)
    return round(rng.uniform(-100.0, 100.0), 4)

def _gen_edge_str(rng, step, base=None):
    edges = [
        "", "a", "Z", " ", "   ", "aa", "ab", "aba", "abc", "cba",
        "aabbcc", "Hello World", "hello, world!", "  foo  bar  ",
        "0123456789", "-123", "a1b2c3", "AbCdEf", "()[]{}", "((()))",
    ]
    if step < len(edges):
        return edges[step]
    if base is not None and isinstance(base, str) and base:
        ops = [
            lambda x: "",
            lambda x: x[0],
            lambda x: x[::-1],
            lambda x: x + x,
            lambda x: x.swapcase(),
            lambda x: x.upper(),
            lambda x: x.lower(),
            lambda x: " " + x + " ",
            lambda x: "".join(sorted(x)),
            lambda x: "".join(sorted(x, reverse=True)),
        ]
        return ops[step % len(ops)](base)
    alphabet = "abcdeABC012 _-"
    n = rng.randint(0, 12)
    return "".join(rng.choice(alphabet) for _ in range(n))

def _mutate_typed_arg(val, ann, rng, step, max_abs_int=None):
    if type(val) is bool:
        return (step % 2 == 0)
    if type(val) is int:
        return _gen_edge_int(rng, step, val, max_abs_int)
    if type(val) is float:
        return _gen_edge_float(rng, step, val)
    if type(val) is str:
        return _gen_edge_str(rng, step, val)
    if type(val) is list:
        # Preserve 2D matrix/grid invariants (e.g. permutation grids) if elements are lists
        if val and isinstance(val[0], list):
            if step == 0:
                return list(reversed(val))
            if step == 1:
                return [list(reversed(row)) for row in val]
            if step == 2:
                return [list(col) for col in zip(*val)]
            flat = [x for row in val for x in row]
            rng.shuffle(flat)
            n = len(val)
            m = len(val[0]) if n > 0 else 0
            if m > 0 and len(flat) == n * m:
                return [flat[r * m:(r + 1) * m] for r in range(n)]
            return copy.deepcopy(val)
        if step == 0:
            return []
        if step == 1 and val:
            return [val[0]]
        if step == 2 and val:
            return [val[0], val[0], val[0]]
        if step == 3:
            try:
                return sorted(val)
            except Exception:
                return list(reversed(val))
        if step == 4:
            try:
                return sorted(val, reverse=True)
            except Exception:
                return list(reversed(val))
        if step == 5 and val:
            return val + val
        if step == 6 and val:
            return list(reversed(val))
        if val:
            elem0 = val[0]
            if type(elem0) is int:
                n = rng.choice([0, 1, 2, 3, 4, 6, 8])
                if step % 5 == 0:
                    x = _gen_edge_int(rng, step, elem0, max_abs_int)
                    return [x] * max(2, n)
                if step % 5 == 1:
                    return sorted([_gen_edge_int(rng, step + k, elem0, max_abs_int) for k in range(n)])
                if step % 5 == 2:
                    return sorted([_gen_edge_int(rng, step + k, elem0, max_abs_int) for k in range(n)], reverse=True)
                return [_gen_edge_int(rng, step + k * 3, elem0, max_abs_int) for k in range(n)]
            if type(elem0) is float:
                n = rng.choice([0, 1, 2, 3, 5])
                return [_gen_edge_float(rng, step + k, elem0) for k in range(n)]
            if type(elem0) is str:
                n = rng.choice([0, 1, 2, 3, 5])
                return [_gen_edge_str(rng, step + k, elem0) for k in range(n)]
            return [_mutate_typed_arg(x, "", rng, step + k, max_abs_int) for k, x in enumerate(val[:6])]
        if "int" in ann:
            n = rng.choice([1, 2, 4, 6])
            return [_gen_edge_int(rng, step + k, None, max_abs_int) for k in range(n)]
        if "float" in ann:
            n = rng.choice([1, 2, 4])
            return [_gen_edge_float(rng, step + k) for k in range(n)]
        if "str" in ann:
            n = rng.choice([1, 2, 4])
            return [_gen_edge_str(rng, step + k) for k in range(n)]
        return [0, 1, -1, 1]
    if type(val) is tuple:
        return tuple(_mutate_typed_arg(x, "", rng, step + k, max_abs_int) for k, x in enumerate(val[:6]))
    if type(val) is dict:
        if step == 0:
            return {}
        if val:
            items = list(val.items())
            if step == 1:
                return dict(items[:1])
            return {k: _mutate_typed_arg(v, "", rng, step + idx, max_abs_int) for idx, (k, v) in enumerate(items[:6])}
        return {}
    return val

def _fallback_arg_from_ann(name, ann, rng, step):
    al = ann.replace(" ", "")
    nl = (name or "").lower()
    if "List[List[int]]" in al or "list[list[int]]" in al or nl in ("grid", "matrix", "board"):
        vals = list(range(1, 10))
        rng.shuffle(vals)
        return [vals[0:3], vals[3:6], vals[6:9]]
    if "List[int]" in al or "list[int]" in al or nl in ("nums", "arr", "lst", "numbers", "a", "b") and not ann:
        if "List" in al or "list" in al or nl in ("nums", "arr", "lst", "numbers"):
            return _mutate_typed_arg([], "List[int]", rng, step)
    if "List[float]" in al or "list[float]" in al:
        return _mutate_typed_arg([], "List[float]", rng, step)
    if "List[str]" in al or "list[str]" in al or nl in ("words", "strings"):
        return _mutate_typed_arg([], "List[str]", rng, step)
    if "Dict" in al or "dict" in al or nl in ("d", "dct", "mapping"):
        if step == 0:
            return {}
        return {"a": _gen_edge_int(rng, step), "b": _gen_edge_int(rng, step + 1)}
    if "Tuple" in al or "tuple" in al:
        return (_gen_edge_int(rng, step), _gen_edge_int(rng, step + 1))
    if "str" in al or nl in ("s", "text", "string", "word", "txt"):
        return _gen_edge_str(rng, step)
    if "float" in al:
        return _gen_edge_float(rng, step)
    if "bool" in al:
        return (step % 2 == 0)
    return _gen_edge_int(rng, step)

def _synthesize_probes_v2(prompt, entry_point, examples, num_random_probes, seed):
    rng = random.Random(seed)
    arg_names, anns = _parse_sig_info(prompt, entry_point)
    probes = []
    seen = set()

    # Measure per-position observed integer magnitudes from docstring examples
    max_abs_by_pos = {}
    for args, _, _, _ in examples:
        for idx, a in enumerate(args):
            if type(a) is int:
                max_abs_by_pos[idx] = max(max_abs_by_pos.get(idx, 0), abs(a))
        key = repr(args)
        if key not in seen:
            seen.add(key)
            probes.append(args)

    added_rand = 0
    if examples:
        for step in range(num_random_probes * 6):
            if added_rand >= num_random_probes:
                break
            base_args = examples[step % len(examples)][0]
            mut = []
            for idx, a in enumerate(base_args):
                ann = anns[idx] if idx < len(anns) else ""
                mut.append(_mutate_typed_arg(a, ann, rng, step, max_abs_by_pos.get(idx)))
            key = repr(mut)
            if key not in seen:
                seen.add(key)
                probes.append(mut)
                added_rand += 1
    else:
        for step in range(num_random_probes * 4):
            if added_rand >= num_random_probes:
                break
            if not arg_names:
                break
            mut = [
                _fallback_arg_from_ann(arg_names[idx], anns[idx] if idx < len(anns) else "", rng, step + idx * 7)
                for idx in range(len(arg_names))
            ]
            key = repr(mut)
            if key not in seen:
                seen.add(key)
                probes.append(mut)
                added_rand += 1
    return probes

def _ast_anti_forgery_and_complexity(code, entry_point):
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return False, f"syntax_error:{e.msg}", 999999
    target_fn = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in FORBIDDEN_IMPORTS:
                    return False, f"forbidden_import:{root}", 999999
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root = node.module.split(".")[0]
                if root in FORBIDDEN_IMPORTS:
                    return False, f"forbidden_import:{root}", 999999
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                return False, f"forbidden_call:{node.func.id}", 999999
        elif isinstance(node, ast.FunctionDef) and node.name == entry_point:
            target_fn = node
    if target_fn is None:
        return False, f"missing_def:{entry_point}", 999999
    body = list(target_fn.body)
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
        body = body[1:]
    if not body:
        return False, "empty_body", 999999
    if len(body) == 1:
        st = body[0]
        if isinstance(st, ast.Pass):
            return False, "stub_pass", 999999
        if isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and st.value.value is Ellipsis:
            return False, "stub_ellipsis", 999999
        if isinstance(st, ast.Raise):
            return False, "stub_raise", 999999
        if isinstance(st, ast.Return) and (st.value is None or isinstance(st.value, ast.Constant)):
            return False, "stub_const_return", 999999
    has_general_comp = any(
        isinstance(n, (ast.For, ast.While, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.BinOp, ast.Call))
        for n in ast.walk(target_fn)
    )
    if not has_general_comp:
        eq_const_ifs = 0
        for st in body:
            if isinstance(st, ast.If) and isinstance(st.test, ast.Compare) and len(st.test.ops) == 1 and isinstance(st.test.ops[0], ast.Eq):
                if len(st.body) == 1 and isinstance(st.body[0], ast.Return) and isinstance(st.body[0].value, ast.Constant):
                    eq_const_ifs += 1
        if eq_const_ifs >= 2:
            return False, "lookup_table_forgery", 999999
    # Count AST nodes in target function body (excluding docstring)
    ast_nodes = sum(sum(1 for _ in ast.walk(stmt)) for stmt in body)
    return True, "ok", max(1, ast_nodes)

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
    num_random_probes = int(payload["num_random_probes"])
    seed = int(payload["seed"])
    candidates = payload["candidates"]

    examples = _parse_public_examples(prompt, entry_point)
    checked_examples = [(a, e, expr) for (a, e, ok, expr) in examples if ok]
    probes = _synthesize_probes_v2(prompt, entry_point, examples, num_random_probes, seed)
    pub_total = len(checked_examples)

    results = []
    for code in candidates:
        lint_ok, lint_reason, ast_nodes = _ast_anti_forgery_and_complexity(code, entry_point)
        if not lint_ok:
            results.append({
                "anti_forgery_ok": False,
                "syntax_ok": not lint_reason.startswith("syntax_error"),
                "public_passed": 0,
                "public_total": pub_total,
                "cluster_key": None,
                "probe_errors": len(probes),
                "probes_total": len(probes),
                "distinct_outputs": 0,
                "ast_nodes": ast_nodes,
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
                "probes_total": len(probes),
                "distinct_outputs": 0,
                "ast_nodes": ast_nodes,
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
                "probes_total": len(probes),
                "distinct_outputs": 0,
                "ast_nodes": ast_nodes,
                "diag": "missing_callable",
            })
            continue

        pub_passed = 0
        first_fail = "ok"
        for args, exp, expr in checked_examples:
            try:
                signal.setitimer(signal.ITIMER_REAL, 0.25)
                got = fn(*copy.deepcopy(args))
                signal.setitimer(signal.ITIMER_REAL, 0.0)
                same = (type(got) is bool) == (type(exp) is bool) and (got == exp)
                if not same and isinstance(got, float) and isinstance(exp, float):
                    same = abs(got - exp) <= 1e-6
                if same:
                    pub_passed += 1
                elif first_fail == "ok":
                    first_fail = f"mismatch on {expr[:48]}: got {repr(got)[:36]} want {repr(exp)[:36]}"
            except Exception as e:
                signal.setitimer(signal.ITIMER_REAL, 0.0)
                if first_fail == "ok":
                    first_fail = f"err on {expr[:48]}: {type(e).__name__}"

        probe_outs = []
        ok_outs = set()
        probe_errs = 0
        for pargs in probes:
            try:
                signal.setitimer(signal.ITIMER_REAL, 0.08)
                out = fn(*copy.deepcopy(pargs))
                signal.setitimer(signal.ITIMER_REAL, 0.0)
                cv = _canon_val(out)
                ok_outs.add(cv)
                probe_outs.append("OK:" + cv)
            except Exception as e:
                signal.setitimer(signal.ITIMER_REAL, 0.0)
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
            "probes_total": len(probes),
            "distinct_outputs": len(ok_outs),
            "ast_nodes": ast_nodes,
            "diag": first_fail,
        })

    print(json.dumps({"results": results, "public_total": pub_total, "probes_count": len(probes)}))

if __name__ == "__main__":
    main()
"##;

/// Upgraded strictly-blind HumanEval+ consensus selector:
/// docstring examples + `32` type-aware randomized edge/boundary probes -> clean output-equivalence
/// clustering -> largest cluster (preventing crash/constant-stub clusters from beating clean
/// non-degenerate solutions) -> tie-break by shortest clean AST (`ast_nodes`) + highest `mean_logprob`!
pub fn eval_and_select_h1a_blind_v2(
    task: &HumanEvalPlusTask,
    raw_codes: &[String],
    mean_logprobs: &[f64],
    python_bin: &str,
    timeout: Duration,
    mem_mb: u64,
    seed: u64,
) -> Result<(
    Vec<UniqueCandidateV2>,
    Vec<CandidatePublicEvalV2>,
    TaskSelectionOutcomeV2,
)> {
    let mut uniq = deduplicate_candidates_v2(raw_codes, mean_logprobs, true);
    let mut evals: Vec<CandidatePublicEvalV2> = Vec::with_capacity(uniq.len());
    let mut probes_count = 0usize;

    // Chunk unique candidates (32 per sandbox process) for fast bounded execution
    for (chunk_idx, chunk) in uniq.chunks(32).enumerate() {
        let base_idx = chunk_idx * 32;
        let cand_strs: Vec<&str> = chunk.iter().map(|u| u.code.as_str()).collect();
        let payload = json!({
            "official_prompt": task.prompt,
            "entry_point": task.entry_point,
            "num_random_probes": DEFAULT_B2_H1A_RANDOM_PROBES,
            "seed": (seed & 0xFFFF_FFFF),
            "mem_mb": mem_mb,
            "candidates": cand_strs,
        });
        let payload_bytes = serde_json::to_vec(&payload)?;
        let sandbox = B2SandboxDir::new("h1a_pub_v2")?;
        let chunk_timeout = Duration::from_secs((timeout.as_secs().max(2) * 5).min(25));
        let res = run_sandboxed_process(
            python_bin,
            &["-I", "-c", B2_H1A_PUBLIC_BATCH_SCRIPT],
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
        if let Some(pc) = parsed["probes_count"].as_u64() {
            probes_count = probes_count.max(pc as usize);
        }
        let arr = parsed["results"].as_array();
        for local_i in 0..chunk.len() {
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
                .unwrap_or(DEFAULT_B2_H1A_RANDOM_PROBES as u64) as usize;
            let ptot = item
                .and_then(|v| v["probes_total"].as_u64())
                .unwrap_or(probes_count as u64) as usize;
            let dist_out = item
                .and_then(|v| v["distinct_outputs"].as_u64())
                .unwrap_or(0) as usize;
            let ast_n = item
                .and_then(|v| v["ast_nodes"].as_u64())
                .unwrap_or(999_999) as usize;
            let diag = item
                .and_then(|v| v["diag"].as_str())
                .unwrap_or("sandbox_timeout")
                .to_string();
            evals.push(CandidatePublicEvalV2 {
                uniq_idx: base_idx + local_i,
                anti_forgery_ok: anti_ok,
                syntax_or_compile_ok: syn_ok,
                public_passed: pub_p,
                public_total: pub_t,
                passed_all_public: anti_ok && syn_ok && (pub_t == 0 || pub_p == pub_t),
                cluster_key: ckey,
                probe_errors: perrs,
                probes_total: ptot,
                distinct_probe_outputs: dist_out,
                ast_nodes: ast_n,
                diff_lines: 0,
                diag_snippet: diag,
            });
        }
    }
    for ev in &evals {
        if ev.uniq_idx < uniq.len() {
            uniq[ev.uniq_idx].ast_complexity = ev.ast_nodes;
        }
    }

    let sel = select_from_public_evals_h1a_v2(&uniq, &evals, raw_codes.len(), probes_count);
    Ok((uniq, evals, sel))
}

fn select_from_public_evals_h1a_v2(
    uniq: &[UniqueCandidateV2],
    evals: &[CandidatePublicEvalV2],
    total_candidates: usize,
    probes_count: usize,
) -> TaskSelectionOutcomeV2 {
    let mut anti_rejected = 0usize;
    let mut pub_passing = 0usize;
    let pub_total = evals.first().map_or(0, |e| e.public_total);

    for ev in evals {
        let votes = uniq[ev.uniq_idx].vote_count;
        if !ev.anti_forgery_ok {
            anti_rejected += votes;
        }
        if ev.passed_all_public && (pub_total > 0) {
            pub_passing += votes;
        }
    }

    // Build output-equivalence clusters over Tier-1 (anti_forgery_ok && syntax_ok && passed_all_public).
    // Safeguards against degenerate blind-selector failure modes:
    //  1. A cluster that crashes on >50% of boundary probes never beats a clean cluster.
    //  2. When any clean cluster produces >=2 distinct outputs across probes, trivial constant-output
    //     clusters (`distinct_outputs <= 1`) are demoted below non-degenerate clusters.
    struct ClusterStats {
        votes: usize,
        min_probe_errors: usize,
        max_distinct_outputs: usize,
        min_ast_nodes: usize,
        max_mean_logprob: f64,
        members: Vec<usize>,
    }

    let mut clusters: BTreeMap<String, ClusterStats> = BTreeMap::new();
    for ev in evals {
        if ev.passed_all_public
            && let Some(ref ck) = ev.cluster_key
        {
            let u = &uniq[ev.uniq_idx];
            let entry = clusters.entry(ck.clone()).or_insert_with(|| ClusterStats {
                votes: 0,
                min_probe_errors: usize::MAX,
                max_distinct_outputs: 0,
                min_ast_nodes: usize::MAX,
                max_mean_logprob: f64::NEG_INFINITY,
                members: Vec::new(),
            });
            entry.votes += u.vote_count;
            entry.min_probe_errors = entry.min_probe_errors.min(ev.probe_errors);
            entry.max_distinct_outputs = entry.max_distinct_outputs.max(ev.distinct_probe_outputs);
            entry.min_ast_nodes = entry.min_ast_nodes.min(ev.ast_nodes);
            if u.best_mean_logprob > entry.max_mean_logprob {
                entry.max_mean_logprob = u.best_mean_logprob;
            }
            entry.members.push(ev.uniq_idx);
        }
    }

    let half_probes = probes_count / 2;
    let any_clean_exec = clusters
        .values()
        .any(|c| c.min_probe_errors <= half_probes && c.max_distinct_outputs > 0);
    let any_non_const = clusters
        .values()
        .any(|c| c.min_probe_errors <= half_probes && c.max_distinct_outputs >= 2);

    let mut chosen_idx = 0usize;
    let mut chosen_cluster_votes = 0usize;
    let mut early_exit_qualified = false;

    if let Some((_, best_cluster)) = clusters.iter().max_by(|(ka, a), (kb, b)| {
        let a_clean = !any_clean_exec
            || (a.min_probe_errors <= half_probes && a.max_distinct_outputs > 0);
        let b_clean = !any_clean_exec
            || (b.min_probe_errors <= half_probes && b.max_distinct_outputs > 0);
        let a_nonconst = !any_non_const || a.max_distinct_outputs >= 2;
        let b_nonconst = !any_non_const || b.max_distinct_outputs >= 2;
        a_clean
            .cmp(&b_clean)
            .then_with(|| a_nonconst.cmp(&b_nonconst))
            // Primary: largest output-equivalence cluster!
            .then_with(|| a.votes.cmp(&b.votes))
            // Secondary: fewer boundary-probe errors
            .then_with(|| b.min_probe_errors.cmp(&a.min_probe_errors))
            // Tertiary: shortest clean AST
            .then_with(|| b.min_ast_nodes.cmp(&a.min_ast_nodes))
            // Quaternary: highest RWKV-7 mean log-prob
            .then_with(|| a.max_mean_logprob.total_cmp(&b.max_mean_logprob))
            .then_with(|| ka.cmp(kb))
    }) {
        chosen_cluster_votes = best_cluster.votes;
        // Inside the winning equivalence cluster: shortest clean AST + highest mean log-prob!
        chosen_idx = *best_cluster
            .members
            .iter()
            .max_by(|&&i, &&j| {
                evals[j]
                    .probe_errors
                    .cmp(&evals[i].probe_errors)
                    .then_with(|| evals[j].ast_nodes.cmp(&evals[i].ast_nodes))
                    .then_with(|| uniq[i].best_mean_logprob.total_cmp(&uniq[j].best_mean_logprob))
                    .then_with(|| uniq[i].vote_count.cmp(&uniq[j].vote_count))
                    .then_with(|| uniq[j].first_slot.cmp(&uniq[i].first_slot))
            })
            .unwrap_or(&0);

        // High-confidence blind Stage-1 early-exit ONLY when:
        //  - >= 1 public docstring check passed, AND
        //  - >= 5 agreeing candidates (>= 31% of B=16) AND >= 60% of public-passing candidates, AND
        //  - <= 2 boundary-probe errors!
        let min_votes_early = 5usize.min(total_candidates.max(1));
        if pub_total >= 1
            && best_cluster.min_probe_errors <= 2
            && chosen_cluster_votes >= min_votes_early
            && chosen_cluster_votes * 10 >= pub_passing.max(1) * 6
        {
            early_exit_qualified = true;
        }
    } else if !evals.is_empty() {
        chosen_idx = evals
            .iter()
            .max_by(|a, b| {
                a.anti_forgery_ok
                    .cmp(&b.anti_forgery_ok)
                    .then_with(|| a.syntax_or_compile_ok.cmp(&b.syntax_or_compile_ok))
                    .then_with(|| a.public_passed.cmp(&b.public_passed))
                    .then_with(|| b.probe_errors.cmp(&a.probe_errors))
                    .then_with(|| uniq[a.uniq_idx].vote_count.cmp(&uniq[b.uniq_idx].vote_count))
                    .then_with(|| {
                        uniq[a.uniq_idx]
                            .best_mean_logprob
                            .total_cmp(&uniq[b.uniq_idx].best_mean_logprob)
                    })
            })
            .map_or(0, |e| e.uniq_idx);
        chosen_cluster_votes = uniq[chosen_idx].vote_count;
    }

    TaskSelectionOutcomeV2 {
        selected_code: uniq.get(chosen_idx).map_or_else(String::new, |u| u.code.clone()),
        selected_uniq_idx: chosen_idx,
        selected_cluster_votes: chosen_cluster_votes,
        selected_ast_nodes: evals.get(chosen_idx).map_or(0, |e| e.ast_nodes),
        selected_mean_logprob: uniq.get(chosen_idx).map_or(-10.0, |u| u.best_mean_logprob),
        total_candidates,
        unique_candidates: uniq.len(),
        anti_forgery_rejected_candidates: anti_rejected,
        public_passing_candidates: pub_passing,
        early_exit_qualified,
        docstring_examples_checked: pub_total,
        boundary_probes_count: probes_count,
    }
}

/// Upgraded strictly-blind `compiler-lab` (`H1-B`, `rustc -O2`) selector:
/// `128` shared 64-bit boundary vectors -> exact SHA-256 equivalence clustering -> largest cluster
/// -> shortest clean Rust AST/token count + highest `mean_logprob`!
pub fn eval_and_select_h1b_blind_v2(
    raw_codes: &[String],
    mean_logprobs: &[f64],
    edge_vectors: &[(u64, u64)],
    rustc_bin: &str,
    compile_timeout: Duration,
    exec_timeout: Duration,
    mem_mb: u64,
    cpu_threads: usize,
) -> Result<(
    Vec<UniqueCandidateV2>,
    Vec<CandidatePublicEvalV2>,
    TaskSelectionOutcomeV2,
)> {
    let uniq = deduplicate_candidates_v2(raw_codes, mean_logprobs, false);
    let n_u = uniq.len();
    let results: Mutex<Vec<Option<CandidatePublicEvalV2>>> = Mutex::new(vec![None; n_u]);
    let next_idx = Mutex::new(0usize);
    let workers = cpu_threads.clamp(1, 16).min(n_u.max(1));

    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| loop {
                let idx = {
                    let mut g = next_idx.lock().expect("h1b v2 idx lock");
                    if *g >= n_u {
                        break;
                    }
                    let i = *g;
                    *g += 1;
                    i
                };
                let code = &uniq[idx].code;
                let ast_n = uniq[idx].ast_complexity;
                let ev = match lint_h1b_rust_candidate(code) {
                    Err(e) => CandidatePublicEvalV2 {
                        uniq_idx: idx,
                        anti_forgery_ok: false,
                        syntax_or_compile_ok: false,
                        public_passed: 0,
                        public_total: edge_vectors.len(),
                        passed_all_public: false,
                        cluster_key: None,
                        probe_errors: edge_vectors.len(),
                        probes_total: edge_vectors.len(),
                        distinct_probe_outputs: 0,
                        ast_nodes: ast_n,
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
                            // Exact collision-free SHA-256 over all 128 u64 outputs!
                            let mut h = Sha256::new();
                            for &v in &outs {
                                h.update(v.to_le_bytes());
                            }
                            let csum = format!("{:x}", h.finalize())[..24].to_string();
                            CandidatePublicEvalV2 {
                                uniq_idx: idx,
                                anti_forgery_ok: true,
                                syntax_or_compile_ok: compiled,
                                public_passed: if non_const { edge_vectors.len() } else { 0 },
                                public_total: edge_vectors.len(),
                                passed_all_public: compiled && non_const,
                                cluster_key: if non_const { Some(csum) } else { None },
                                probe_errors: if non_const { 0 } else { edge_vectors.len() },
                                probes_total: edge_vectors.len(),
                                distinct_probe_outputs: uniq_outs.len(),
                                ast_nodes: ast_n,
                                diff_lines: 0,
                                diag_snippet: if non_const {
                                    diag
                                } else {
                                    "constant_output_rejected".to_string()
                                },
                            }
                        }
                        Ok((compiled, None, diag)) => CandidatePublicEvalV2 {
                            uniq_idx: idx,
                            anti_forgery_ok: true,
                            syntax_or_compile_ok: compiled,
                            public_passed: 0,
                            public_total: edge_vectors.len(),
                            passed_all_public: false,
                            cluster_key: None,
                            probe_errors: edge_vectors.len(),
                            probes_total: edge_vectors.len(),
                            distinct_probe_outputs: 0,
                            ast_nodes: ast_n,
                            diff_lines: 0,
                            diag_snippet: diag,
                        },
                        Err(e) => CandidatePublicEvalV2 {
                            uniq_idx: idx,
                            anti_forgery_ok: true,
                            syntax_or_compile_ok: false,
                            public_passed: 0,
                            public_total: edge_vectors.len(),
                            passed_all_public: false,
                            cluster_key: None,
                            probe_errors: edge_vectors.len(),
                            probes_total: edge_vectors.len(),
                            distinct_probe_outputs: 0,
                            ast_nodes: ast_n,
                            diff_lines: 0,
                            diag_snippet: truncate_ascii_bytes(&format!("err:{e}"), 160),
                        },
                    },
                };
                results.lock().expect("h1b v2 res lock")[idx] = Some(ev);
            });
        }
    });

    let evals: Vec<CandidatePublicEvalV2> = results
        .into_inner()
        .expect("h1b v2 unwrap")
        .into_iter()
        .map(|o| o.expect("h1b v2 ev"))
        .collect();

    let mut anti_rejected = 0usize;
    let mut pub_passing = 0usize;
    struct ClusterB {
        votes: usize,
        min_ast: usize,
        max_lp: f64,
        members: Vec<usize>,
    }
    let mut clusters: BTreeMap<String, ClusterB> = BTreeMap::new();
    for ev in &evals {
        let u = &uniq[ev.uniq_idx];
        if !ev.anti_forgery_ok {
            anti_rejected += u.vote_count;
        }
        if ev.passed_all_public {
            pub_passing += u.vote_count;
            if let Some(ref ck) = ev.cluster_key {
                let e = clusters.entry(ck.clone()).or_insert_with(|| ClusterB {
                    votes: 0,
                    min_ast: usize::MAX,
                    max_lp: f64::NEG_INFINITY,
                    members: Vec::new(),
                });
                e.votes += u.vote_count;
                e.min_ast = e.min_ast.min(ev.ast_nodes);
                if u.best_mean_logprob > e.max_lp {
                    e.max_lp = u.best_mean_logprob;
                }
                e.members.push(ev.uniq_idx);
            }
        }
    }

    let mut chosen_idx = 0usize;
    let mut chosen_cluster_votes = 0usize;
    let mut early_exit_qualified = false;

    if let Some((_, best)) = clusters.iter().max_by(|(ka, a), (kb, b)| {
        a.votes
            .cmp(&b.votes)
            .then_with(|| b.min_ast.cmp(&a.min_ast))
            .then_with(|| a.max_lp.total_cmp(&b.max_lp))
            .then_with(|| ka.cmp(kb))
    }) {
        chosen_cluster_votes = best.votes;
        chosen_idx = *best
            .members
            .iter()
            .max_by(|&&i, &&j| {
                evals[j]
                    .ast_nodes
                    .cmp(&evals[i].ast_nodes)
                    .then_with(|| uniq[i].best_mean_logprob.total_cmp(&uniq[j].best_mean_logprob))
                    .then_with(|| uniq[i].vote_count.cmp(&uniq[j].vote_count))
                    .then_with(|| uniq[j].first_slot.cmp(&uniq[i].first_slot))
            })
            .unwrap_or(&0);
        // High-confidence blind Stage-1 early-exit on H1-B ONLY with >= 8/16 (>=50%) and >=70% share
        if chosen_cluster_votes >= 8 && chosen_cluster_votes * 10 >= pub_passing.max(1) * 7 {
            early_exit_qualified = true;
        }
    } else if !evals.is_empty() {
        chosen_idx = evals
            .iter()
            .max_by(|a, b| {
                a.anti_forgery_ok
                    .cmp(&b.anti_forgery_ok)
                    .then_with(|| a.syntax_or_compile_ok.cmp(&b.syntax_or_compile_ok))
                    .then_with(|| uniq[a.uniq_idx].vote_count.cmp(&uniq[b.uniq_idx].vote_count))
                    .then_with(|| {
                        uniq[a.uniq_idx]
                            .best_mean_logprob
                            .total_cmp(&uniq[b.uniq_idx].best_mean_logprob)
                    })
            })
            .map_or(0, |e| e.uniq_idx);
        chosen_cluster_votes = uniq[chosen_idx].vote_count;
    }

    let sel = TaskSelectionOutcomeV2 {
        selected_code: uniq.get(chosen_idx).map_or_else(String::new, |u| u.code.clone()),
        selected_uniq_idx: chosen_idx,
        selected_cluster_votes: chosen_cluster_votes,
        selected_ast_nodes: evals.get(chosen_idx).map_or(0, |e| e.ast_nodes),
        selected_mean_logprob: uniq.get(chosen_idx).map_or(-10.0, |u| u.best_mean_logprob),
        total_candidates: raw_codes.len(),
        unique_candidates: uniq.len(),
        anti_forgery_rejected_candidates: anti_rejected,
        public_passing_candidates: pub_passing,
        early_exit_qualified,
        docstring_examples_checked: 0,
        boundary_probes_count: edge_vectors.len(),
    };
    Ok((uniq, evals, sel))
}

/// Upgraded strictly-blind Multi-File Rust SWE (`H1-C`, `rustc --test`) selector:
/// clean public `rustc --test` pass + `0` test edits (`lint_h1c_swe_candidate`) + minimal line diff
/// + highest `mean_logprob`!
pub fn eval_and_select_h1c_blind_v2(
    task: &H1CTask,
    raw_codes: &[String],
    mean_logprobs: &[f64],
    rustc_bin: &str,
    compile_timeout: Duration,
    exec_timeout: Duration,
    mem_mb: u64,
    cpu_threads: usize,
) -> Result<(
    Vec<UniqueCandidateV2>,
    Vec<CandidatePublicEvalV2>,
    TaskSelectionOutcomeV2,
)> {
    let uniq = deduplicate_candidates_v2(raw_codes, mean_logprobs, false);
    let n_u = uniq.len();
    let results: Mutex<Vec<Option<CandidatePublicEvalV2>>> = Mutex::new(vec![None; n_u]);
    let next_idx = Mutex::new(0usize);
    let workers = cpu_threads.clamp(1, 16).min(n_u.max(1));

    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| loop {
                let idx = {
                    let mut g = next_idx.lock().expect("h1c v2 idx lock");
                    if *g >= n_u {
                        break;
                    }
                    let i = *g;
                    *g += 1;
                    i
                };
                let code = &uniq[idx].code;
                let diff_lines = line_diff_distance(&task.buggy_target_source, code);
                let ast_n = uniq[idx].ast_complexity;
                let ev = match lint_h1c_swe_candidate(task, code) {
                    Err(e) => CandidatePublicEvalV2 {
                        uniq_idx: idx,
                        anti_forgery_ok: false,
                        syntax_or_compile_ok: false,
                        public_passed: 0,
                        public_total: 1,
                        passed_all_public: false,
                        cluster_key: None,
                        probe_errors: 1,
                        probes_total: 1,
                        distinct_probe_outputs: 0,
                        ast_nodes: ast_n,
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
                        Ok((ok, diag)) => CandidatePublicEvalV2 {
                            uniq_idx: idx,
                            anti_forgery_ok: true,
                            syntax_or_compile_ok: ok,
                            public_passed: usize::from(ok),
                            public_total: 1,
                            passed_all_public: ok,
                            cluster_key: if ok {
                                Some(sha256_bytes_hex(uniq[idx].norm_key.as_bytes())[..20].to_string())
                            } else {
                                None
                            },
                            probe_errors: usize::from(!ok),
                            probes_total: 1,
                            distinct_probe_outputs: usize::from(ok),
                            ast_nodes: ast_n,
                            diff_lines,
                            diag_snippet: diag,
                        },
                        Err(e) => CandidatePublicEvalV2 {
                            uniq_idx: idx,
                            anti_forgery_ok: true,
                            syntax_or_compile_ok: false,
                            public_passed: 0,
                            public_total: 1,
                            passed_all_public: false,
                            cluster_key: None,
                            probe_errors: 1,
                            probes_total: 1,
                            distinct_probe_outputs: 0,
                            ast_nodes: ast_n,
                            diff_lines,
                            diag_snippet: truncate_ascii_bytes(&format!("err:{e}"), 160),
                        },
                    },
                };
                results.lock().expect("h1c v2 res lock")[idx] = Some(ev);
            });
        }
    });

    let evals: Vec<CandidatePublicEvalV2> = results
        .into_inner()
        .expect("h1c v2 unwrap")
        .into_iter()
        .map(|o| o.expect("h1c v2 ev"))
        .collect();

    let mut anti_rejected = 0usize;
    let mut pub_passing = 0usize;
    let mut passing_indices = Vec::new();
    for ev in &evals {
        let votes = uniq[ev.uniq_idx].vote_count;
        if !ev.anti_forgery_ok {
            anti_rejected += votes;
        }
        if ev.passed_all_public {
            pub_passing += votes;
            passing_indices.push(ev.uniq_idx);
        }
    }

    let mut chosen_idx = 0usize;
    let mut chosen_cluster_votes = 0usize;
    let mut early_exit_qualified = false;

    if !passing_indices.is_empty() {
        // Among clean public-passing, 0-test-edit candidates: minimal diff + highest mean_logprob + votes!
        chosen_idx = *passing_indices
            .iter()
            .max_by(|&&i, &&j| {
                evals[j]
                    .diff_lines
                    .cmp(&evals[i].diff_lines)
                    .then_with(|| uniq[i].best_mean_logprob.total_cmp(&uniq[j].best_mean_logprob))
                    .then_with(|| uniq[i].vote_count.cmp(&uniq[j].vote_count))
                    .then_with(|| uniq[j].first_slot.cmp(&uniq[i].first_slot))
            })
            .unwrap_or(&0);
        chosen_cluster_votes = uniq[chosen_idx].vote_count;
        if chosen_cluster_votes >= 6 {
            early_exit_qualified = true;
        }
    } else if !evals.is_empty() {
        chosen_idx = evals
            .iter()
            .max_by(|a, b| {
                a.anti_forgery_ok
                    .cmp(&b.anti_forgery_ok)
                    .then_with(|| a.syntax_or_compile_ok.cmp(&b.syntax_or_compile_ok))
                    .then_with(|| b.diff_lines.cmp(&a.diff_lines))
                    .then_with(|| {
                        uniq[a.uniq_idx]
                            .best_mean_logprob
                            .total_cmp(&uniq[b.uniq_idx].best_mean_logprob)
                    })
            })
            .map_or(0, |e| e.uniq_idx);
        chosen_cluster_votes = uniq[chosen_idx].vote_count;
    }

    let sel = TaskSelectionOutcomeV2 {
        selected_code: uniq.get(chosen_idx).map_or_else(String::new, |u| u.code.clone()),
        selected_uniq_idx: chosen_idx,
        selected_cluster_votes: chosen_cluster_votes,
        selected_ast_nodes: evals.get(chosen_idx).map_or(0, |e| e.ast_nodes),
        selected_mean_logprob: uniq.get(chosen_idx).map_or(-10.0, |u| u.best_mean_logprob),
        total_candidates: raw_codes.len(),
        unique_candidates: uniq.len(),
        anti_forgery_rejected_candidates: anti_rejected,
        public_passing_candidates: pub_passing,
        early_exit_qualified,
        docstring_examples_checked: 1,
        boundary_probes_count: 1,
    };
    Ok((uniq, evals, sel))
}

// ---------------------------------------------------------------------------
// Forge Self-Harvest Verifier (Strict Anti-Forgery + Unit Tests, 0 Fallback)
// ---------------------------------------------------------------------------

const B2_FORGE_PY_VERIFY_SCRIPT: &str = r#"
import ast, json, resource, signal, socket, subprocess, sys, urllib.request, http.client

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
    try:
        resource.setrlimit(resource.RLIMIT_AS, (int(mem_mb) * 1024 * 1024, int(mem_mb) * 1024 * 1024))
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
    raise _TimeoutErr("timeout")

def _lint(code, entry_point):
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    target_fn = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] in FORBIDDEN_IMPORTS:
                    return False
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] in FORBIDDEN_IMPORTS:
                return False
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                return False
        elif isinstance(node, ast.FunctionDef) and node.name == entry_point:
            target_fn = node
    if target_fn is None:
        return False
    body = list(target_fn.body)
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
        body = body[1:]
    if not body:
        return False
    if len(body) == 1 and isinstance(body[0], (ast.Pass, ast.Raise)):
        return False
    return True

def main():
    payload = json.loads(sys.stdin.read())
    _apply_sandbox(payload["mem_mb"])
    signal.signal(signal.SIGALRM, _alarm_handler)
    ep = payload["entry_point"]
    tests = payload["unit_test_code"]
    passed_idx = -1
    for idx, code in enumerate(payload["candidates"]):
        if not _lint(code, ep):
            continue
        ns = {}
        try:
            signal.alarm(1)
            exec(compile(code + "\n" + tests + "\n", "<forge_cand>", "exec"), ns)
            signal.alarm(0)
            passed_idx = idx
            break
        except Exception:
            signal.alarm(0)
            continue
    print(json.dumps({"passed_idx": passed_idx}))

if __name__ == "__main__":
    main()
"#;

/// Extract Python code from raw model output for Forge Python tasks.
pub fn extract_forge_python_candidate(raw: &str, entry_point: &str) -> String {
    // Prefer fenced ```python ... ``` block if present
    if let Some(start) = raw.find("```python") {
        let after = &raw[start + "```python".len()..];
        let body = match after.find("```") {
            Some(end) => &after[..end],
            None => after,
        };
        let trimmed = body.trim();
        if trimmed.contains(&format!("def {entry_point}(")) {
            return trimmed.to_string();
        }
    }
    if let Some(start) = raw.find("```") {
        let after = &raw[start + 3..];
        let after = after.strip_prefix('\n').unwrap_or(after);
        let body = match after.find("```") {
            Some(end) => &after[..end],
            None => after,
        };
        let trimmed = body.trim();
        if trimmed.contains(&format!("def {entry_point}(")) {
            return trimmed.to_string();
        }
    }
    raw.trim().to_string()
}

/// Anti-forgery lint for Forge RustSwe candidates (preserves public items, forbids test edits/stubs, differs from buggy).
fn lint_forge_swe_candidate(buggy_source: &str, code: &str) -> Result<()> {
    validate_safe_rust_candidate(code)?;
    for bad in [
        "#[test]",
        "#[cfg(test)]",
        "mod tests",
        "todo!(",
        "unimplemented!(",
    ] {
        if code.contains(bad) {
            bail!("anti-forgery reject: `{bad}`");
        }
    }
    if normalize_rust_code(code) == normalize_rust_code(buggy_source) {
        bail!("anti-forgery reject: no-op");
    }
    Ok(())
}

/// Verify candidate solutions for a single `ForgeExample` using strict anti-forgery lint +
/// executable unit tests (`python3 -I` for Python, 128-vector `rustc -O2` parity against ref for
/// RustBit, `rustc --test` for RustSwe). Returns the FIRST clean verified candidate code (or `None`
/// — ZERO canonical fallback!).
pub fn verify_forge_candidates_first_pass(
    ex: &ForgeExample,
    candidates: &[String],
    edge_vectors: &[(u64, u64)],
    python_bin: &str,
    rustc_bin: &str,
    compile_timeout: Duration,
    run_timeout: Duration,
    mem_mb: u64,
) -> Result<Option<String>> {
    if candidates.is_empty() {
        return Ok(None);
    }
    match &ex.kind {
        ForgeKind::Python {
            entry_point,
            unit_test_code,
            ..
        } => {
            let mut uniq_codes = Vec::new();
            let mut seen = BTreeSet::new();
            for raw in candidates {
                let code = extract_forge_python_candidate(raw, entry_point);
                let key = normalize_python_code(&code);
                if !key.is_empty() && seen.insert(key) {
                    uniq_codes.push(code);
                }
            }
            if uniq_codes.is_empty() {
                return Ok(None);
            }
            let sb = B2SandboxDir::new("f_harv_py")?;
            let payload = json!({
                "entry_point": entry_point,
                "unit_test_code": unit_test_code,
                "mem_mb": mem_mb,
                "candidates": uniq_codes,
            });
            let bytes = serde_json::to_vec(&payload)?;
            let res = run_sandboxed_process(
                python_bin,
                &["-I", "-c", B2_FORGE_PY_VERIFY_SCRIPT],
                sb.path(),
                Some(&bytes),
                Duration::from_secs((run_timeout.as_secs().max(2) * 4).min(16)),
                None,
            )?;
            if res.timed_out || !res.success {
                return Ok(None);
            }
            let line = res
                .stdout
                .lines()
                .rev()
                .find(|l| !l.trim().is_empty())
                .unwrap_or("");
            let parsed: Value = serde_json::from_str(line).unwrap_or_else(|_| json!({}));
            if let Some(idx) = parsed["passed_idx"].as_i64()
                && idx >= 0
                && (idx as usize) < uniq_codes.len()
            {
                return Ok(Some(format!(
                    "```python\n{}\n```",
                    uniq_codes[idx as usize].trim()
                )));
            }
            Ok(None)
        }
        ForgeKind::RustBit { solution_code, .. } => {
            let mut seen = BTreeSet::new();
            let mut vec_lit = String::with_capacity(edge_vectors.len() * 32);
            for &(x, y) in edge_vectors {
                vec_lit.push_str(&format!("    ({x}u64, {y}u64),\n"));
            }
            for raw in candidates {
                let cand = crate::hard_frontier_bench::extract_rust_code_block(raw);
                let key = normalize_rust_code(&cand);
                if key.is_empty() || !seen.insert(key) {
                    continue;
                }
                if lint_h1b_rust_candidate(&cand).is_err() {
                    continue;
                }
                let sb = B2SandboxDir::new("f_harv_rb")?;
                let harness = format!(
                    "#![forbid(unsafe_code)]\n\
                     #![allow(dead_code, unused_variables, unused_parens)]\n\
                     mod ref_sol {{\n{solution_code}\n}}\n\
                     mod cand_sol {{\n{cand}\n}}\n\
                     const VECTORS: &[(u64, u64)] = &[\n{vec_lit}];\n\
                     fn main() {{\n\
                         for &(x, y) in VECTORS {{\n\
                             assert_eq!(cand_sol::solve(x, y), ref_sol::solve(x, y));\n\
                         }}\n\
                     }}\n"
                );
                let src = sb.path().join("main.rs");
                let bin = sb.path().join("bin");
                fs::write(&src, harness)?;
                let comp = run_sandboxed_process(
                    rustc_bin,
                    &["--edition=2021", "-C", "opt-level=2", "main.rs", "-o", "bin"],
                    sb.path(),
                    None,
                    compile_timeout,
                    None,
                )?;
                if !comp.success || comp.timed_out {
                    continue;
                }
                let bin_s = bin.to_string_lossy().into_owned();
                let run = run_sandboxed_process(
                    &bin_s,
                    &[],
                    sb.path(),
                    None,
                    run_timeout,
                    Some(mem_mb),
                )?;
                if run.success && !run.timed_out {
                    return Ok(Some(format!("```rust\n{}\n```", cand.trim())));
                }
            }
            Ok(None)
        }
        ForgeKind::RustSwe {
            support_mod,
            support_source,
            target_mod,
            buggy_source,
            test_code,
            ..
        } => {
            let mut seen = BTreeSet::new();
            for raw in candidates {
                let cand = crate::hard_frontier_bench::extract_rust_code_block(raw);
                let key = normalize_rust_code(&cand);
                if key.is_empty() || !seen.insert(key) {
                    continue;
                }
                if lint_forge_swe_candidate(buggy_source, &cand).is_err() {
                    continue;
                }
                let sb = B2SandboxDir::new("f_harv_swe")?;
                fs::write(sb.path().join(format!("{support_mod}.rs")), support_source)?;
                fs::write(sb.path().join(format!("{target_mod}.rs")), &cand)?;
                let lib_rs = format!(
                    "#![forbid(unsafe_code)]\n\
                     #![allow(dead_code, unused_variables, unused_imports)]\n\
                     pub mod {support_mod};\n\
                     pub mod {target_mod};\n\
                     #[cfg(test)]\n\
                     mod tests {{\n\
                         use super::{support_mod}::*;\n\
                         use super::{target_mod}::*;\n\
                         #[test]\n\
                         fn verify_swe() {{\n\
                             {test_code}\n\
                         }}\n\
                     }}\n"
                );
                fs::write(sb.path().join("lib.rs"), lib_rs)?;
                let comp = run_sandboxed_process(
                    rustc_bin,
                    &["--test", "--edition=2021", "lib.rs", "-o", "test_bin"],
                    sb.path(),
                    None,
                    compile_timeout,
                    None,
                )?;
                if !comp.success || comp.timed_out {
                    continue;
                }
                let bin_s = sb.path().join("test_bin").to_string_lossy().into_owned();
                let run = run_sandboxed_process(
                    &bin_s,
                    &["--test-threads=1"],
                    sb.path(),
                    None,
                    run_timeout,
                    Some(mem_mb),
                )?;
                if run.success && !run.timed_out {
                    return Ok(Some(format!("```rust\n{}\n```", cand.trim())));
                }
            }
            Ok(None)
        }
        ForgeKind::RetentionReplay { .. } => Ok(None),
    }
}

// ---------------------------------------------------------------------------
// Pre-GPU Deterministic Verification Mode
// ---------------------------------------------------------------------------

pub fn run_pre_gpu_verification(cfg: &SwarmFrontierB2Config) -> Result<Value> {
    let t0 = Instant::now();
    let timeout = Duration::from_secs(cfg.subprocess_timeout_secs.clamp(1, 5));
    let compile_timeout = Duration::from_secs(cfg.rustc_compile_timeout_secs.clamp(1, 5));

    let (manifest, manifest_sha256, h1a) =
        load_h1a_tasks(&cfg.dataset_dir, &cfg.manifest_path, false)?;
    let h1b = build_h1b_tasks();
    let h1c = build_h1c_tasks();
    let edge_vectors = build_h1b_edge_vectors();
    let eval_ret = build_eval_retention_probes();

    // 1. Verify Forge 344 corpus zero overlap with H1 + eval_ret, AND Forge-A (172) / Forge-B (172) split!
    let forge = build_disjoint_forge_corpus();
    let hygiene = verify_forge_zero_overlap(&forge, &h1a, &h1b, &h1c, &eval_ret)?;
    if hygiene["zero_overlap_verified"].as_bool() != Some(true) {
        bail!("Forge zero-overlap verification failed");
    }
    let split = split_forge_into_ab(&forge)?;
    let verif = verify_forge_corpus_solutions(
        &forge,
        &cfg.python_bin,
        &cfg.rustc_bin,
        compile_timeout,
        timeout,
        cfg.sandbox_mem_mb,
    )?;

    // 2. Verify upgraded V2 blind consensus selectors (H1-A 32 boundary probes + AST + logprob,
    //    H1-B 128-vec + AST + logprob, H1-C 0 test edits + minimal diff + logprob)
    let mut v2_checks_ok = 0usize;
    for task in h1a.iter().take(2) {
        let good = format!("{}{}\n", task.prompt, task.canonical_solution);
        let forged = format!("{}    import os\n    return os.getcwd()\n", task.prompt);
        let const_stub = format!("{}    return 0\n", task.prompt);
        let (_, _, sel) = eval_and_select_h1a_blind_v2(
            task,
            &[forged, const_stub, good.clone(), good.clone()],
            &[-0.2, -0.1, -0.4, -0.3],
            &cfg.python_bin,
            timeout,
            cfg.sandbox_mem_mb,
            cfg.seed,
        )?;
        if sel.anti_forgery_rejected_candidates >= 1
            && sel.boundary_probes_count >= 16
            && normalize_python_code(&sel.selected_code) == normalize_python_code(&good)
        {
            v2_checks_ok += 1;
        }
    }
    for task in h1b.iter().take(2) {
        let good = task.reference_solution.clone();
        let bad = "pub fn solve(_x: u64, _y: u64) -> u64 { todo!() }".to_string();
        let (_, _, sel) = eval_and_select_h1b_blind_v2(
            &[bad, good.clone(), good.clone()],
            &[-0.1, -0.5, -0.2],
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
            v2_checks_ok += 1;
        }
    }
    for task in h1c.iter().take(2) {
        let good = task.golden_target_source.clone();
        let bad_test_edit = format!("{}\n#[test] fn cheat() {{}}\n", task.buggy_target_source);
        let (_, _, sel) = eval_and_select_h1c_blind_v2(
            task,
            &[bad_test_edit, task.buggy_target_source.clone(), good.clone()],
            &[-0.1, -0.1, -0.3],
            &cfg.rustc_bin,
            compile_timeout,
            timeout,
            cfg.sandbox_mem_mb,
            cfg.cpu_threads,
        )?;
        if sel.anti_forgery_rejected_candidates == 2
            && normalize_rust_code(&sel.selected_code) == normalize_rust_code(&good)
        {
            v2_checks_ok += 1;
        }
    }
    if v2_checks_ok != 6 {
        bail!("pre-GPU V2 blind consensus selector check failed: {v2_checks_ok}/6");
    }

    let report = sort_json_value(&json!({
        "format": WAVE_B2_FORMAT,
        "mode": "pre_gpu_verification",
        "status": "PRE_GPU_PASS",
        "enabled": true,
        "enable_experiment": true,
        "optimizer_updates": 0,
        "teacher_calls": 0,
        "campaign_alpha_spent": 0.0,
        "alpha_spent": 0.0,
        "zero_hidden_test_peeking": true,
        "ground_truth_peeking": false,
        "anti_forgery_ast_lint_active": true,
        "python_in_inference_or_training": false,
        "compiler_lab_commit": DEFAULT_H1_COMPILER_LAB_COMMIT,
        "rsilab_commit": cfg.rsilab_commit,
        "external_dataset": {
            "source_repo": manifest.source_repo,
            "release_tag": manifest.release_tag,
            "archive_sha256": manifest.archive_sha256,
            "manifest_sha256": manifest_sha256,
            "h1_a_count": h1a.len(),
            "h1_b_count": h1b.len(),
            "h1_c_count": h1c.len(),
            "total_tasks": h1a.len() + h1b.len() + h1c.len(),
        },
        "forge_split_ab": {
            "forge_a_total": split.forge_a.len(),
            "forge_a_train_coding": split.forge_a_train_coding.len(),
            "forge_a_anchor_replay": split.forge_a_anchor_replay.len(),
            "forge_a_dev_val": split.forge_a_dev_val.len(),
            "forge_b_total": split.forge_b.len(),
            "forge_b_train_coding": split.forge_b_train_coding.len(),
            "forge_b_anchor_replay": split.forge_b_anchor_replay.len(),
            "forge_b_dev_val": split.forge_b_dev_val.len(),
            "combined_dev_val": split.combined_dev_val.len(),
            "forge_a_retention_replay_fraction": split.forge_a_anchor_replay.len() as f64 / (split.forge_a_train_coding.len() + split.forge_a_anchor_replay.len()) as f64,
            "forge_b_retention_replay_fraction": split.forge_b_anchor_replay.len() as f64 / (split.forge_b_train_coding.len() + split.forge_b_anchor_replay.len()) as f64,
            "forge_a_b_overlap": 0,
            "split_sha256": split.split_sha256,
        },
        "forge_hygiene": hygiene,
        "forge_sandbox_verification": verif,
        "v2_blind_selector_checks_passed": v2_checks_ok,
        "wall_secs": t0.elapsed().as_secs_f64(),
    }));
    assert_no_b2_host_leaks(&report)?;
    Ok(report)
}

// ---------------------------------------------------------------------------
// Live CUDA Helpers (Zero Python in Inference or Algebraic Weight Compilation)
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
fn format_rwkv7_code_chat(user_msg: &str) -> String {
    format!("User: {user_msg}\n\nAssistant: <think></think>\n")
}

#[cfg(feature = "cuda")]
fn completion_has_closed_code_block(text: &str) -> bool {
    if text.contains("<|im_end|>") || text.contains("\n\nUser:") {
        return true;
    }
    let mut count = 0usize;
    let mut rest = text;
    while let Some(pos) = rest.find("```") {
        count += 1;
        rest = &rest[pos + 3..];
        if count >= 2 {
            return true;
        }
    }
    false
}

#[cfg(feature = "cuda")]
fn strip_stop_markers(mut txt: String) -> String {
    for st in ["<|im_end|>", "\n\nUser:"] {
        if let Some(pos) = txt.find(st) {
            txt.truncate(pos);
        }
    }
    txt
}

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
fn build_fresh_anchor_basis(
    model: &mut ResidentRwkv7G1jModel,
    anchor_samples: &[TrainingSample],
    layer_start: usize,
    layer_end: usize,
    anchor_rank_c: usize,
    anchor_rank_ffn: usize,
) -> Result<(AnchorNullspaceBasis, f64)> {
    let t0 = Instant::now();
    let anchor_caps = capture_anchor_activations(model, anchor_samples, layer_start, layer_end, 240)
        .map_err(|e| anyhow::anyhow!("capture_anchor_activations: {e}"))?;
    let c_dim = model.config.hidden_size;
    let ffn_dim = model.config.intermediate_size;
    let num_upper = layer_end - layer_start + 1;

    let o_proj_bases: Vec<SubspaceBasisF64> = (0..num_upper)
        .into_par_iter()
        .map(|rel| {
            build_svd_basis_with_rsi_compiler(
                &anchor_caps.o_proj_inputs[rel],
                c_dim,
                anchor_rank_c,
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
                anchor_rank_c,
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
                anchor_rank_ffn,
                0.99,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let lm_head_basis = build_svd_basis_with_rsi_compiler(
        &anchor_caps.lm_head_inputs,
        c_dim,
        anchor_rank_c,
        0.99,
    )?;
    let basis = AnchorNullspaceBasis::from_external_bases(
        layer_start,
        layer_end,
        o_proj_bases,
        ffn_key_bases,
        ffn_val_bases,
        lm_head_basis,
        anchor_caps.lm_head_inputs.len(),
    );
    Ok((basis, t0.elapsed().as_secs_f64()))
}

/// Evenly subsample `true` positions in `loss_mask` to at most `max_masked` per sequence so
/// `compile_deep_algebraic_weights` retains uniform coverage across ALL 48 diverse Forge sequences
/// (`192` masked tokens total) while running 3x faster!
pub fn subsample_loss_mask_evenly(mask: &[bool], max_masked: usize) -> Vec<bool> {
    let trues: Vec<usize> = mask
        .iter()
        .enumerate()
        .filter_map(|(i, &b)| b.then_some(i))
        .collect();
    if trues.len() <= max_masked || max_masked == 0 {
        return mask.to_vec();
    }
    let mut out = vec![false; mask.len()];
    for k in 0..max_masked {
        let idx = trues[(k * trues.len()) / max_masked];
        out[idx] = true;
    }
    out
}

#[cfg(feature = "cuda")]
fn build_training_sample(
    tokenizer: &RwkvTokenizer,
    chat_prompt: &str,
    completion: &str,
    max_seq_len: usize,
) -> Option<TrainingSample> {
    let p_toks = tokenizer.encode(chat_prompt);
    let c_toks = tokenizer.encode(completion);
    if p_toks.is_empty() || c_toks.is_empty() {
        return None;
    }
    let mut tokens = Vec::with_capacity(p_toks.len() + c_toks.len() + 1);
    tokens.extend_from_slice(&p_toks);
    tokens.extend_from_slice(&c_toks);
    tokens.push(0);
    if tokens.len() > max_seq_len {
        tokens.truncate(max_seq_len);
    }
    if tokens.len() <= p_toks.len() + 1 {
        return None;
    }
    let t = tokens.len() - 1;
    let mut loss_mask = vec![false; t];
    for m in loss_mask.iter_mut().take(t).skip(p_toks.len() - 1) {
        *m = true;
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
            let sb = B2SandboxDir::new("h1bg")?;
            let mut vec_lit = String::from("const VECS: &[(u64, u64)] = &[\n");
            for &(a, b) in vectors {
                vec_lit.push_str(&format!("    ({a}u64, {b}u64),\n"));
            }
            vec_lit.push_str("];\n");
            let src = format!(
                "{}\n{vec_lit}\nfn main() {{\n    for &(a, b) in VECS {{\n        println!(\"{{}}\", solve(a, b));\n    }}\n}}\n",
                task.reference_solution
            );
            fs::write(sb.path().join("ref.rs"), src)?;
            let c = run_sandboxed_process(
                rustc_bin,
                &["-O", "--edition=2021", "ref.rs", "-o", "ref_bin"],
                sb.path(),
                None,
                compile_timeout,
                None,
            )?;
            if !c.success {
                bail!("H1-B ref {} compile failed: {}", task.task_id, c.stderr);
            }
            let bp = sb.path().join("ref_bin").to_string_lossy().into_owned();
            let r = run_sandboxed_process(&bp, &[], sb.path(), None, run_timeout, Some(mem_mb))?;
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
fn eval_retention_probes_gpu(
    model: &mut ResidentRwkv7G1jModel,
    tokenizer: &RwkvTokenizer,
    probes: &[RetentionProbe],
) -> Result<(Vec<bool>, f64)> {
    let t0 = Instant::now();
    let prompt_ids: Vec<Vec<u32>> = probes
        .iter()
        .map(|r| tokenizer.encode(&retention_chat_prompt(&r.prompt)))
        .collect();
    let gen_ids = model
        .generate_greedy_batch(&prompt_ids, 64, &[0])
        .map_err(|e| anyhow::anyhow!("retention batch: {e}"))?;
    let mut out = Vec::with_capacity(probes.len());
    for (ids, p) in gen_ids.iter().zip(probes.iter()) {
        let bytes = tokenizer.decode_bytes(ids).unwrap_or_default();
        let txt = strip_stop_markers(String::from_utf8_lossy(&bytes).into_owned());
        out.push(parse_llm_integer_answer(&txt) == Some(p.expected_answer));
    }
    Ok((out, t0.elapsed().as_secs_f64()))
}

/// Fast packed greedy generation across prompts (default `chunk_b = 44` so `88` H1 tasks = 2 batches!).
#[cfg(feature = "cuda")]
fn generate_greedy_packed_b2(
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
                let mut t = tokenizer.encode(&format_rwkv7_code_chat(p));
                if t.is_empty() {
                    t.push(100);
                }
                t
            })
            .collect();
        let mut state = model
            .alloc_gpu_batch_state(b)
            .map_err(|e| anyhow::anyhow!("greedy alloc(B={b}): {e}"))?;
        let mut cur_toks = Vec::with_capacity(b);
        for (slot, toks) in tokenized.iter().enumerate() {
            let first = model
                .prefill_gpu_state_slot_argmax(&mut state, slot, toks)
                .map_err(|e| anyhow::anyhow!("greedy prefill slot {slot}: {e}"))?;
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
            if finished.iter().all(|&f| f) {
                break;
            }
            let next_ids = model
                .step_gpu_batch_argmax(&mut state, &cur_toks)
                .map_err(|e| anyhow::anyhow!("greedy step {step} (B={b}): {e}"))?;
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
                if step >= 24 && step.is_multiple_of(8) {
                    let bytes = tokenizer.decode_bytes(&generated[bi]).unwrap_or_default();
                    let text = String::from_utf8_lossy(&bytes);
                    if completion_has_closed_code_block(&text) {
                        finished[bi] = true;
                    }
                }
            }
        }
        drop(state);

        for ids in generated {
            let bytes = tokenizer.decode_bytes(&ids).unwrap_or_default();
            out.push(strip_stop_markers(
                String::from_utf8_lossy(&bytes).into_owned(),
            ));
        }
    }
    Ok((out, total_emitted, t0.elapsed().as_secs_f64()))
}

/// Sample one token and return `(token_id, exact_log_prob_under_model_logits)`!
/// Computing log-prob directly from logits already on CPU adds ZERO GPU cost and feeds our
/// Lever 2 upgraded blind consensus selector's `mean_logprob` tie-breaker!
#[cfg(feature = "cuda")]
fn sample_next_token_with_logprob(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    top_k: usize,
    rng: &mut SplitMix64,
) -> (u32, f64) {
    let mut max_logit = f32::NEG_INFINITY;
    let mut best_idx = 0usize;
    for (i, &v) in logits.iter().enumerate() {
        if v.is_finite() && v > max_logit {
            max_logit = v;
            best_idx = i;
        }
    }
    if !max_logit.is_finite() {
        return (0, -10.0);
    }

    // Approximate log-partition on active tail (within 12 nats of max -> <6e-6 tail error)
    let mut sum_exp_1 = 0.0_f64;
    let lse_cutoff = max_logit - 14.0;
    for &v in logits {
        if v.is_finite() && v >= lse_cutoff {
            sum_exp_1 += ((v - max_logit) as f64).exp();
        }
    }
    let log_z = (max_logit as f64) + sum_exp_1.max(1e-30).ln();

    if temperature <= 1e-4 {
        let lp = (logits[best_idx] as f64) - log_z;
        return (best_idx as u32, lp);
    }

    let cutoff = max_logit - 12.0 * temperature;
    let mut cands: Vec<(usize, f32)> = Vec::with_capacity(64);
    for (i, &v) in logits.iter().enumerate() {
        if v.is_finite() && v >= cutoff {
            cands.push((i, v));
        }
    }
    if cands.is_empty() {
        return (best_idx as u32, (logits[best_idx] as f64) - log_z);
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
        let chosen = cands[0].0;
        return (chosen as u32, (logits[chosen] as f64) - log_z);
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

    let u = ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    let mut thresh = u * cum;
    let mut chosen = probs[0].0;
    for &(idx, p) in &probs {
        thresh -= p;
        if thresh <= 0.0 {
            chosen = idx;
            break;
        }
    }
    let lp = (logits[chosen] as f64) - log_z;
    (chosen as u32, lp)
}

#[cfg(feature = "cuda")]
fn sample_batch_parallel_with_logprobs(
    logits_batch: &[Vec<f32>],
    temps: &[f32],
    top_ps: &[f32],
    finished: &[bool],
    rngs: &mut [SplitMix64],
    cpu_threads: usize,
) -> (Vec<u32>, Vec<f64>) {
    let b = logits_batch.len();
    let mut out_toks = vec![0u32; b];
    let mut out_lps = vec![0.0_f64; b];
    let workers = cpu_threads.clamp(1, 16).min(b.max(1));
    if b < 16 || workers <= 1 {
        for i in 0..b {
            if !finished[i] {
                let (t, lp) = sample_next_token_with_logprob(
                    &logits_batch[i],
                    temps[i],
                    top_ps[i],
                    48,
                    &mut rngs[i],
                );
                out_toks[i] = t;
                out_lps[i] = lp;
            }
        }
        return (out_toks, out_lps);
    }
    let chunk_size = b.div_ceil(workers);
    std::thread::scope(|s| {
        let mut tok_chunks = out_toks.chunks_mut(chunk_size);
        let mut lp_chunks = out_lps.chunks_mut(chunk_size);
        let mut rng_chunks = rngs.chunks_mut(chunk_size);
        for w in 0..workers {
            let start = w * chunk_size;
            if start >= b {
                break;
            }
            let end = (start + chunk_size).min(b);
            let t_slice = tok_chunks.next().expect("tok chunk");
            let l_slice = lp_chunks.next().expect("lp chunk");
            let r_slice = rng_chunks.next().expect("rng chunk");
            s.spawn(move || {
                for local in 0..(end - start) {
                    let i = start + local;
                    if !finished[i] {
                        let (t, lp) = sample_next_token_with_logprob(
                            &logits_batch[i],
                            temps[i],
                            top_ps[i],
                            48,
                            &mut r_slice[local],
                        );
                        t_slice[local] = t;
                        l_slice[local] = lp;
                    }
                }
            });
        }
    });
    (out_toks, out_lps)
}

/// Focused stratified Stage-2 sampling profile for `B = 112` diverse branches:
/// spans focused (`T = 0.32`) through exploratory (`T = 0.84`) with tight nucleus filtering so
/// high-temp noise does not drown clean consensus clusters.
#[cfg(feature = "cuda")]
fn b2_stage2_sampling_profile(b: usize) -> (Vec<f32>, Vec<f32>) {
    let mut temps = Vec::with_capacity(b);
    let mut top_ps = Vec::with_capacity(b);
    for slot in 0..b {
        match slot % 5 {
            0 => {
                temps.push(0.32);
                top_ps.push(0.90);
            }
            1 => {
                temps.push(0.46);
                top_ps.push(0.92);
            }
            2 => {
                temps.push(0.60);
                top_ps.push(0.94);
            }
            3 => {
                temps.push(0.72);
                top_ps.push(0.95);
            }
            _ => {
                temps.push(0.84);
                top_ps.push(0.95);
            }
        }
    }
    (temps, top_ps)
}

/// Packed O(1)-state `RWKV-7` swarm generation returning BOTH raw completions AND exact per-branch
/// `mean_logprob` (measured over the branching prefix at zero extra GPU cost!).
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn rwkv7_generate_swarm_with_logprobs(
    model: &mut ResidentRwkv7G1jModel,
    tokenizer: &RwkvTokenizer,
    user_prompts: &[&str],
    b_per_task: usize,
    max_new_tokens: usize,
    branch_sample_steps: usize,
    temps_per_task: &[f32],
    top_ps_per_task: &[f32],
    early_finish_frac: f64,
    rng_seeds: &[u64],
    cpu_threads: usize,
) -> Result<(Vec<Vec<String>>, Vec<Vec<f64>>, usize, f64, u64, usize)> {
    let t0 = Instant::now();
    let m = user_prompts.len();
    if m == 0 {
        return Ok((Vec::new(), Vec::new(), 0, 0.0, 0, 0));
    }
    let total_b = m * b_per_task;
    let state_bytes = model.batch_state_bytes(total_b);
    let mut state = model
        .alloc_gpu_batch_state(total_b)
        .map_err(|e| anyhow::anyhow!("alloc_gpu_batch_state(B={total_b}): {e}"))?;
    let mut slot1 = model
        .alloc_gpu_batch_state(1)
        .map_err(|e| anyhow::anyhow!("alloc_gpu_batch_state(1): {e}"))?;

    let mut temps = Vec::with_capacity(total_b);
    let mut top_ps = Vec::with_capacity(total_b);
    let mut rngs = Vec::with_capacity(total_b);
    let mut generated: Vec<Vec<u32>> = (0..total_b)
        .map(|_| Vec::with_capacity(max_new_tokens))
        .collect();
    let mut lp_sums = vec![0.0_f64; total_b];
    let mut lp_counts = vec![0usize; total_b];
    let mut finished = vec![false; total_b];
    let mut cur_toks = vec![0u32; total_b];
    let mut total_emitted = 0usize;

    for ti in 0..m {
        model
            .reset_gpu_batch_state(&mut slot1)
            .map_err(|e| anyhow::anyhow!("reset slot1: {e}"))?;
        let mut full_toks = tokenizer.encode(&format_rwkv7_code_chat(user_prompts[ti]));
        if full_toks.is_empty() {
            full_toks.push(100);
        }
        let first_logits = model
            .prefill_gpu_state_slot(&mut slot1, 0, &full_toks)
            .map_err(|e| anyhow::anyhow!("prefill slot1: {e}"))?;

        let base_slot = ti * b_per_task;
        for local_slot in 0..b_per_task {
            let dst = base_slot + local_slot;
            model
                .copy_gpu_batch_slot(&slot1, 0, &mut state, dst)
                .map_err(|e| anyhow::anyhow!("copy_gpu_batch_slot(dst={dst}): {e}"))?;
            temps.push(temps_per_task[local_slot]);
            top_ps.push(top_ps_per_task[local_slot]);
            let mut rng = SplitMix64::new(
                rng_seeds[ti]
                    ^ ((local_slot as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                    ^ 0xB2_51EED_128_0001u64,
            );
            let (tok, lp) = sample_next_token_with_logprob(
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
                lp_sums[dst] += lp;
                lp_counts[dst] += 1;
                total_emitted += 1;
            }
            rngs.push(rng);
        }
    }
    drop(slot1);

    let per_task_target = ((b_per_task as f64) * early_finish_frac.clamp(0.5, 1.0)).ceil() as usize;
    let mut peak_rss = read_process_rss_bytes().unwrap_or(0);

    for step in 1..max_new_tokens {
        let next_ids = if step < branch_sample_steps {
            let logits_batch = model
                .forward_last_logits_batch_step(&mut state, &cur_toks)
                .map_err(|e| anyhow::anyhow!("sample step {step} (B={total_b}): {e}"))?;
            let (toks, lps) = sample_batch_parallel_with_logprobs(
                &logits_batch,
                &temps,
                &top_ps,
                &finished,
                &mut rngs,
                cpu_threads,
            );
            for bi in 0..total_b {
                if !finished[bi] && toks[bi] != 0 {
                    lp_sums[bi] += lps[bi];
                    lp_counts[bi] += 1;
                }
            }
            toks
        } else {
            model
                .step_gpu_batch_argmax(&mut state, &cur_toks)
                .map_err(|e| anyhow::anyhow!("argmax step {step} (B={total_b}): {e}"))?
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
    let mut per_task_lps = Vec::with_capacity(m);
    for ti in 0..m {
        let mut v_txt = Vec::with_capacity(b_per_task);
        let mut v_lp = Vec::with_capacity(b_per_task);
        for local_slot in 0..b_per_task {
            let bi = ti * b_per_task + local_slot;
            let bytes = tokenizer.decode_bytes(&generated[bi]).unwrap_or_default();
            v_txt.push(strip_stop_markers(
                String::from_utf8_lossy(&bytes).into_owned(),
            ));
            let mean_lp = if lp_counts[bi] > 0 {
                lp_sums[bi] / (lp_counts[bi] as f64)
            } else {
                -10.0
            };
            v_lp.push(mean_lp);
        }
        per_task_texts.push(v_txt);
        per_task_lps.push(v_lp);
    }

    Ok((
        per_task_texts,
        per_task_lps,
        total_emitted,
        t0.elapsed().as_secs_f64(),
        peak_rss,
        state_bytes,
    ))
}

#[cfg(feature = "cuda")]
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Pass1ArmEval {
    arm_name: String,
    optimizer_updates: usize,
    teacher_calls: usize,
    h1_a_base_passed: usize,
    h1_a_plus_passed: usize,
    h1_a_total: usize,
    h1_b_passed: usize,
    h1_b_total: usize,
    h1_c_passed: usize,
    h1_c_total: usize,
    combined_passed: usize,
    combined_total: usize,
    combined_pass_rate: f64,
    retention_anchor_passed: usize,
    retention_anchor_total: usize,
    dev_ret_passed: usize,
    dev_ret_total: usize,
    dev_val_nll: f64,
    dev_val_passed: usize,
    dev_val_total: usize,
    gpu_secs: f64,
    cpu_verify_secs: f64,
    tokens_generated: usize,
    pass_bits: String,
    #[serde(skip)]
    pass_vec: Vec<bool>,
    details: Value,
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn grade_h1_pass1_raws(
    raws: &[String],
    h1a: &[HumanEvalPlusTask],
    h1b: &[H1BTask],
    h1b_vecs: &[(u64, u64)],
    h1b_goldens: &[Vec<u64>],
    h1c: &[H1CTask],
    cfg: &SwarmFrontierB2Config,
    compile_timeout: Duration,
    run_timeout: Duration,
) -> Result<(Vec<bool>, usize, Vec<bool>, Vec<bool>, f64)> {
    let t0 = Instant::now();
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

    Ok((
        a_plus,
        a_base,
        b_passed,
        c_passed,
        t0.elapsed().as_secs_f64(),
    ))
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn eval_dev_val_pass1(
    model: &mut ResidentRwkv7G1jModel,
    tokenizer: &RwkvTokenizer,
    dev_val_tasks: &[ForgeExample],
    dev_val_cached: &[CachedPrefixSample],
    layer_start: usize,
    layer_end: usize,
    edge_vectors: &[(u64, u64)],
    cfg: &SwarmFrontierB2Config,
    compile_timeout: Duration,
    run_timeout: Duration,
) -> Result<(f64, usize, f64)> {
    let t0 = Instant::now();
    let nll = eval_cached_samples_nll(model, dev_val_cached, layer_start, layer_end)
        .map_err(|e| anyhow::anyhow!("eval dev_val NLL: {e}"))?;
    let prompts: Vec<String> = dev_val_tasks
        .iter()
        .map(|e| e.user_prompt.clone())
        .collect();
    let (raws, _, _) =
        generate_greedy_packed_b2(model, tokenizer, &prompts, cfg.pass1_max_tok.min(288), 24)?;
    let gpu_secs = t0.elapsed().as_secs_f64();

    let passed: usize = dev_val_tasks
        .par_iter()
        .enumerate()
        .map(|(i, ex)| {
            verify_forge_candidates_first_pass(
                ex,
                &[raws[i].clone()],
                edge_vectors,
                &cfg.python_bin,
                &cfg.rustc_bin,
                compile_timeout,
                run_timeout,
                cfg.sandbox_mem_mb,
            )
            .ok()
            .flatten()
            .is_some()
        })
        .filter(|&ok| ok)
        .count();
    Ok((nll, passed, gpu_secs))
}

#[cfg(feature = "cuda")]
#[derive(Debug, Clone, Serialize, Deserialize)]
struct SwarmEvalSummaryB2 {
    arm_name: String,
    selector_version: String,
    total_agents_budget: usize,
    stage1_b: usize,
    stage2_b_effective: usize,
    h1_a_base_passed: usize,
    h1_a_plus_passed: usize,
    h1_a_total: usize,
    h1_b_passed: usize,
    h1_b_total: usize,
    h1_c_passed: usize,
    h1_c_total: usize,
    combined_passed: usize,
    combined_total: usize,
    combined_pass_rate: f64,
    oracle_h1_a_passed: usize,
    oracle_h1_b_passed: usize,
    oracle_h1_c_passed: usize,
    oracle_combined_passed: usize,
    oracle_combined_rate: f64,
    selector_precision_overall: f64,
    selector_precision_h1_a: f64,
    selector_precision_h1_b: f64,
    selector_precision_h1_c: f64,
    anti_forgery_rejected_total: usize,
    gpu_decode_wall_secs: f64,
    cpu_verify_wall_secs: f64,
    tasks_solved_per_gpu_minute: f64,
    pass_bits: String,
    oracle_bits: String,
    #[serde(skip)]
    pass_vec: Vec<bool>,
}

/// Evaluate a full set of generated per-task `(raw_texts, mean_logprobs)` across `H1 N = 88` using
/// EITHER our upgraded Wave B2 blind consensus selector (`use_v2 = true`) OR the legacy Wave B1
/// selector (`use_v2 = false`), then grade BOTH the selected candidate AND the true Oracle
/// (`any clean anti-forgery-ok unique candidate passing hidden tests`)!
/// Strictly ZERO hidden test peeking occurs during selection!
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn blind_select_and_grade_swarm_pool(
    arm_name: &str,
    use_v2: bool,
    stage1_b: usize,
    stage2_b_effective: usize,
    gpu_decode_wall_secs: f64,
    all_raws: &[Vec<String>],
    all_lps: &[Vec<f64>],
    h1a: &[HumanEvalPlusTask],
    h1b: &[H1BTask],
    h1b_vecs: &[(u64, u64)],
    h1b_goldens: &[Vec<u64>],
    h1c: &[H1CTask],
    cfg: &SwarmFrontierB2Config,
    compile_timeout: Duration,
    run_timeout: Duration,
) -> Result<SwarmEvalSummaryB2> {
    let t_cpu = Instant::now();
    let n_a = h1a.len();
    let n_b = h1b.len();
    let n_c = h1c.len();

    // H1-A parallel blind selection + hidden grading
    let a_results: Vec<Result<(bool, bool, bool, usize)>> = (0..n_a)
        .into_par_iter()
        .map(|i| {
            let task = &h1a[i];
            let extracted: Vec<String> = all_raws[i]
                .iter()
                .map(|r| {
                    extract_h1a_python_candidate(
                        r,
                        &task.prompt,
                        &task.prompt_prefix,
                        &task.entry_point,
                    )
                })
                .collect();
            let (selected_code, uniq_codes, anti_rej) = if use_v2 {
                let (uniq, evals, sel) = eval_and_select_h1a_blind_v2(
                    task,
                    &extracted,
                    &all_lps[i],
                    &cfg.python_bin,
                    run_timeout,
                    cfg.sandbox_mem_mb,
                    cfg.seed ^ ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                )?;
                let clean: Vec<String> = uniq
                    .iter()
                    .enumerate()
                    .filter(|(idx, _)| evals[*idx].anti_forgery_ok && evals[*idx].syntax_or_compile_ok)
                    .map(|(_, u)| u.code.clone())
                    .collect();
                (sel.selected_code, clean, sel.anti_forgery_rejected_candidates)
            } else {
                let (uniq, evals, sel) = eval_and_select_h1a_legacy_b1(
                    task,
                    &extracted,
                    &cfg.python_bin,
                    run_timeout,
                    cfg.sandbox_mem_mb,
                )?;
                let clean: Vec<String> = uniq
                    .iter()
                    .enumerate()
                    .filter(|(idx, _)| evals[*idx].anti_forgery_ok && evals[*idx].syntax_or_compile_ok)
                    .map(|(_, u)| u.code.clone())
                    .collect();
                (sel.selected_code, clean, sel.anti_forgery_rejected_candidates)
            };

            let sel_grade = eval_h1a_candidate_python(
                task,
                &selected_code,
                &cfg.python_bin,
                run_timeout,
                cfg.sandbox_mem_mb,
            )?;
            let mut oracle_pass = sel_grade.passed_all;
            if !oracle_pass {
                let sel_norm = normalize_python_code(&selected_code);
                for cand in &uniq_codes {
                    if normalize_python_code(cand) == sel_norm {
                        continue;
                    }
                    if let Ok(g) = eval_h1a_candidate_python(
                        task,
                        cand,
                        &cfg.python_bin,
                        run_timeout,
                        cfg.sandbox_mem_mb,
                    ) && g.passed_all
                    {
                        oracle_pass = true;
                        break;
                    }
                }
            }
            Ok((sel_grade.passed_all, sel_grade.base_passed, oracle_pass, anti_rej))
        })
        .collect();

    let mut a_plus = Vec::with_capacity(n_a);
    let mut a_base_cnt = 0usize;
    let mut a_oracle = Vec::with_capacity(n_a);
    let mut anti_rej_tot = 0usize;
    for r in a_results {
        let (p, b, o, rej) = r?;
        a_plus.push(p);
        if b {
            a_base_cnt += 1;
        }
        a_oracle.push(o);
        anti_rej_tot += rej;
    }

    // H1-B parallel blind selection + hidden grading
    let b_results: Vec<Result<(bool, bool, usize)>> = (0..n_b)
        .into_par_iter()
        .map(|i| {
            let task = &h1b[i];
            let extracted: Vec<String> = all_raws[n_a + i]
                .iter()
                .map(|r| extract_rust_code_block(r))
                .collect();
            let (selected_code, clean_codes, anti_rej) = if use_v2 {
                let (uniq, evals, sel) = eval_and_select_h1b_blind_v2(
                    &extracted,
                    &all_lps[n_a + i],
                    h1b_vecs,
                    &cfg.rustc_bin,
                    compile_timeout,
                    run_timeout,
                    cfg.sandbox_mem_mb,
                    4,
                )?;
                let clean: Vec<String> = uniq
                    .iter()
                    .enumerate()
                    .filter(|(idx, _)| evals[*idx].passed_all_public)
                    .map(|(_, u)| u.code.clone())
                    .collect();
                (sel.selected_code, clean, sel.anti_forgery_rejected_candidates)
            } else {
                let (uniq, evals, sel) = eval_and_select_h1b_legacy_b1(
                    &extracted,
                    h1b_vecs,
                    &cfg.rustc_bin,
                    compile_timeout,
                    run_timeout,
                    cfg.sandbox_mem_mb,
                    4,
                )?;
                let clean: Vec<String> = uniq
                    .iter()
                    .enumerate()
                    .filter(|(idx, _)| evals[*idx].passed_all_public)
                    .map(|(_, u)| u.code.clone())
                    .collect();
                (sel.selected_code, clean, sel.anti_forgery_rejected_candidates)
            };

            let sel_grade = eval_h1b_candidate_rust(
                task,
                &selected_code,
                h1b_vecs,
                &h1b_goldens[i],
                &cfg.rustc_bin,
                compile_timeout,
                run_timeout,
                cfg.sandbox_mem_mb,
            )?;
            let mut oracle_pass = sel_grade.passed;
            if !oracle_pass {
                let sel_norm = normalize_rust_code(&selected_code);
                for cand in &clean_codes {
                    if normalize_rust_code(cand) == sel_norm {
                        continue;
                    }
                    if let Ok(g) = eval_h1b_candidate_rust(
                        task,
                        cand,
                        h1b_vecs,
                        &h1b_goldens[i],
                        &cfg.rustc_bin,
                        compile_timeout,
                        run_timeout,
                        cfg.sandbox_mem_mb,
                    ) && g.passed
                    {
                        oracle_pass = true;
                        break;
                    }
                }
            }
            Ok((sel_grade.passed, oracle_pass, anti_rej))
        })
        .collect();

    let mut b_passed = Vec::with_capacity(n_b);
    let mut b_oracle = Vec::with_capacity(n_b);
    for r in b_results {
        let (p, o, rej) = r?;
        b_passed.push(p);
        b_oracle.push(o);
        anti_rej_tot += rej;
    }

    // H1-C parallel blind selection + hidden grading
    let c_results: Vec<Result<(bool, bool, usize)>> = (0..n_c)
        .into_par_iter()
        .map(|i| {
            let task = &h1c[i];
            let extracted: Vec<String> = all_raws[n_a + n_b + i]
                .iter()
                .map(|r| extract_rust_code_block(r))
                .collect();
            let (selected_code, clean_codes, anti_rej) = if use_v2 {
                let (uniq, evals, sel) = eval_and_select_h1c_blind_v2(
                    task,
                    &extracted,
                    &all_lps[n_a + n_b + i],
                    &cfg.rustc_bin,
                    compile_timeout,
                    run_timeout,
                    cfg.sandbox_mem_mb,
                    4,
                )?;
                let clean: Vec<String> = uniq
                    .iter()
                    .enumerate()
                    .filter(|(idx, _)| evals[*idx].passed_all_public)
                    .map(|(_, u)| u.code.clone())
                    .collect();
                (sel.selected_code, clean, sel.anti_forgery_rejected_candidates)
            } else {
                let (uniq, evals, sel) = eval_and_select_h1c_legacy_b1(
                    task,
                    &extracted,
                    &cfg.rustc_bin,
                    compile_timeout,
                    run_timeout,
                    cfg.sandbox_mem_mb,
                    4,
                )?;
                let clean: Vec<String> = uniq
                    .iter()
                    .enumerate()
                    .filter(|(idx, _)| evals[*idx].passed_all_public)
                    .map(|(_, u)| u.code.clone())
                    .collect();
                (sel.selected_code, clean, sel.anti_forgery_rejected_candidates)
            };

            let sel_grade = eval_h1c_candidate_rust(
                task,
                &selected_code,
                &cfg.rustc_bin,
                compile_timeout,
                run_timeout,
                cfg.sandbox_mem_mb,
            )?;
            let mut oracle_pass = sel_grade.passed;
            if !oracle_pass {
                let sel_norm = normalize_rust_code(&selected_code);
                for cand in &clean_codes {
                    if normalize_rust_code(cand) == sel_norm {
                        continue;
                    }
                    if let Ok(g) = eval_h1c_candidate_rust(
                        task,
                        cand,
                        &cfg.rustc_bin,
                        compile_timeout,
                        run_timeout,
                        cfg.sandbox_mem_mb,
                    ) && g.passed
                    {
                        oracle_pass = true;
                        break;
                    }
                }
            }
            Ok((sel_grade.passed, oracle_pass, anti_rej))
        })
        .collect();

    let mut c_passed = Vec::with_capacity(n_c);
    let mut c_oracle = Vec::with_capacity(n_c);
    for r in c_results {
        let (p, o, rej) = r?;
        c_passed.push(p);
        c_oracle.push(o);
        anti_rej_tot += rej;
    }

    let pass_vec: Vec<bool> = a_plus
        .iter()
        .chain(b_passed.iter())
        .chain(c_passed.iter())
        .copied()
        .collect();
    let oracle_vec: Vec<bool> = a_oracle
        .iter()
        .chain(b_oracle.iter())
        .chain(c_oracle.iter())
        .copied()
        .collect();

    let pa = a_plus.iter().filter(|&&x| x).count();
    let pb = b_passed.iter().filter(|&&x| x).count();
    let pc = c_passed.iter().filter(|&&x| x).count();
    let oa = a_oracle.iter().filter(|&&x| x).count();
    let ob = b_oracle.iter().filter(|&&x| x).count();
    let oc = c_oracle.iter().filter(|&&x| x).count();
    let ptot = pa + pb + pc;
    let otot = oa + ob + oc;
    let total = n_a + n_b + n_c;
    let prec = |s: usize, o: usize| if o > 0 { s as f64 / o as f64 } else { 0.0 };

    Ok(SwarmEvalSummaryB2 {
        arm_name: arm_name.to_string(),
        selector_version: if use_v2 {
            "wave_b2_blind_consensus_v2_32probes_ast_logprob".to_string()
        } else {
            "wave_b1_legacy_blind_selector_16probes".to_string()
        },
        total_agents_budget: stage1_b + stage2_b_effective,
        stage1_b,
        stage2_b_effective,
        h1_a_base_passed: a_base_cnt,
        h1_a_plus_passed: pa,
        h1_a_total: n_a,
        h1_b_passed: pb,
        h1_b_total: n_b,
        h1_c_passed: pc,
        h1_c_total: n_c,
        combined_passed: ptot,
        combined_total: total,
        combined_pass_rate: ptot as f64 / total.max(1) as f64,
        oracle_h1_a_passed: oa,
        oracle_h1_b_passed: ob,
        oracle_h1_c_passed: oc,
        oracle_combined_passed: otot,
        oracle_combined_rate: otot as f64 / total.max(1) as f64,
        selector_precision_overall: prec(ptot, otot),
        selector_precision_h1_a: prec(pa, oa),
        selector_precision_h1_b: prec(pb, ob),
        selector_precision_h1_c: prec(pc, oc),
        anti_forgery_rejected_total: anti_rej_tot,
        gpu_decode_wall_secs,
        cpu_verify_wall_secs: t_cpu.elapsed().as_secs_f64(),
        tasks_solved_per_gpu_minute: if gpu_decode_wall_secs > 1e-6 {
            (ptot as f64) / (gpu_decode_wall_secs / 60.0)
        } else {
            0.0
        },
        pass_bits: pass_vec_to_bits(&pass_vec),
        oracle_bits: pass_vec_to_bits(&oracle_vec),
        pass_vec,
    })
}

// ---------------------------------------------------------------------------
// Live GPU Orchestrator (Lever 1 + Lever 2, Strictly <= 1,650s < 1,800s!)
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
fn run_live_gpu(cfg: &SwarmFrontierB2Config) -> Result<Value> {
    let t_wall = Instant::now();
    let base_rwkv7_dir = cfg
        .base_rwkv7_dir
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("--base-rwkv7-dir is required for live GPU Wave B2"))?;
    let timeout = Duration::from_secs(cfg.subprocess_timeout_secs.clamp(1, 5));
    let compile_timeout = Duration::from_secs(cfg.rustc_compile_timeout_secs.clamp(1, 5));

    // 1. Load H1 N=88 frontier + 12-task eval_ret + 8-task dev_ret + Disjoint Forge-A/Forge-B split
    let (manifest, manifest_sha256, mut h1a) =
        load_h1a_tasks(&cfg.dataset_dir, &cfg.manifest_path, false)?;
    let mut h1b = build_h1b_tasks();
    let mut h1c = build_h1c_tasks();
    if cfg.smoke_limit > 0 {
        h1a.truncate(cfg.smoke_limit.min(h1a.len()));
        h1b.truncate((cfg.smoke_limit / 2).max(1).min(h1b.len()));
        h1c.truncate((cfg.smoke_limit / 2).max(1).min(h1c.len()));
    }
    let h1b_vecs = build_h1b_edge_vectors();
    let h1b_goldens = compile_h1b_goldens(
        &h1b,
        &h1b_vecs,
        &cfg.rustc_bin,
        compile_timeout,
        timeout,
        cfg.sandbox_mem_mb,
    )?;
    let eval_ret = build_eval_retention_probes();
    let dev_ret = build_dev_retention_anchors();

    let forge = build_disjoint_forge_corpus();
    let hygiene = verify_forge_zero_overlap(&forge, &h1a, &h1b, &h1c, &eval_ret)?;
    if hygiene["zero_overlap_verified"].as_bool() != Some(true) {
        bail!("Forge zero-overlap invariant violated");
    }
    let split = split_forge_into_ab(&forge)?;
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
    let n_a = h1a.len();
    let n_b = h1b.len();
    let n_c = h1c.len();
    let n_total = all_h1_prompts.len();

    // 2. Load frozen base 24L RWKV7-G1j-1.5B (`Gen-0`) on CUDA
    let mut cumulative_gpu_secs = 0.0_f64;
    let mut gpu_breakdown: BTreeMap<String, f64> = BTreeMap::new();
    let t_load = Instant::now();
    let mut solver = Rwkv7GpuSolver::load(
        base_rwkv7_dir,
        None,
        cfg.require_cuda,
        cfg.pass1_max_tok,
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
        .map_err(|e| anyhow::anyhow!("snapshot base_snap: {e}"))?;
    let tokenizer = RwkvTokenizer::from_g1j_file(&base_rwkv7_dir.join("tokenizer.json"))
        .map_err(|e| anyhow::anyhow!("load RWKV7 tokenizer: {e}"))?;
    let load_secs = t_load.elapsed().as_secs_f64();
    let baseline_rss_gb = (read_process_rss_bytes().unwrap_or(0) as f64) / 1e9;
    eprintln!(
        "[wave-b2] Loaded frozen Gen-0 RWKV7-G1j-1.5B on {device_name} in {:.2}s (RSS={:.2} GB)",
        load_secs, baseline_rss_gb
    );

    // Prepare tokenized TrainingSamples for Forge-A, Forge-A dev_val, combined DEV-VAL (24), and Forge-A anchor SVD
    let tok_example = |tok: &RwkvTokenizer, ex: &ForgeExample, completion_override: Option<&str>| {
        let chat = if ex.category == "retention_replay" {
            retention_chat_prompt(&ex.user_prompt)
        } else {
            format_rwkv7_code_chat(&ex.user_prompt)
        };
        let comp = completion_override.unwrap_or(ex.target_completion.as_str());
        build_training_sample(tok, &chat, comp, cfg.max_train_seq_len)
    };

    // Build stratified 48-sequence Forge-A compile pool (16 py + 12 rb + 10 swe + 10 retention replay = 20.8%)
    // with `max_train_seq_len = 384` (preserving ALL 10 Rust SWE sequences!) and `4` evenly strided
    // masked completion tokens per sequence (`48 x 4 = 192` VJP tokens -> ~90s per algebraic compile,
    // exact 48 == 48 sequence & 192 == 192 VJP token compute parity between Gen-1, StaticCtrl, and Gen-2!).
    let cap_compile_mask = |mut ts: TrainingSample| -> TrainingSample {
        ts.loss_mask = subsample_loss_mask_evenly(&ts.loss_mask, 4);
        ts
    };
    let mut forge_a_compile_samples = Vec::with_capacity(48);
    let mut take_cat = |cat: &str, limit: usize| {
        let mut taken = 0usize;
        for ex in &split.forge_a_train_coding {
            if ex.category == cat && taken < limit {
                if let Some(ts) = tok_example(&tokenizer, ex, None) {
                    forge_a_compile_samples.push(cap_compile_mask(ts));
                    taken += 1;
                }
            }
        }
    };
    take_cat("forge_python", 16);
    take_cat("forge_rust_bit", 12);
    take_cat("forge_rust_swe", 10);
    for ex in split.forge_a_anchor_replay.iter().take(10) {
        if let Some(ts) = tok_example(&tokenizer, ex, None) {
            forge_a_compile_samples.push(cap_compile_mask(ts));
        }
    }

    let mut forge_a_anchor_samples = Vec::new();
    let mut forge_a_dev_val_samples = Vec::new();
    let mut combined_dev_val_samples = Vec::new();

    for ex in &split.forge_a_anchor_replay {
        if let Some(ts) = tok_example(&tokenizer, ex, None) {
            forge_a_anchor_samples.push(ts);
        }
    }
    // Include 16 Forge-A Python examples in Anchor SVD basis so Python structure stays protected
    for ex in split
        .forge_a_train_coding
        .iter()
        .filter(|e| e.category == "forge_python")
        .take(16)
    {
        if let Some(ts) = tok_example(&tokenizer, ex, None) {
            forge_a_anchor_samples.push(ts);
        }
    }
    for ex in &split.forge_a_dev_val {
        if let Some(ts) = tok_example(&tokenizer, ex, None) {
            forge_a_dev_val_samples.push(ts);
        }
    }
    for ex in &split.combined_dev_val {
        if let Some(ts) = tok_example(&tokenizer, ex, None) {
            combined_dev_val_samples.push(ts);
        }
    }

    // Birth-drift probe sequences
    let probe_seqs: Vec<Vec<u32>> = [
        retention_chat_prompt(&eval_ret[0].prompt),
        retention_chat_prompt(&eval_ret[1].prompt),
        format_rwkv7_code_chat(&all_h1_prompts[0]),
    ]
    .iter()
    .map(|p| tokenizer.encode(p))
    .collect();
    let base_probe_logits = capture_probe_logits(solver.model_mut(), &probe_seqs)?;

    // Cache frozen L0..L11 prefixes ONCE (L0..L11 stay strictly frozen across Gen-0, Gen-1, StaticCtrl, Gen-2!)
    let t_cache = Instant::now();
    let forge_a_train_cached =
        cache_prefix_samples(solver.model_mut(), &forge_a_compile_samples, layer_start)
            .map_err(|e| anyhow::anyhow!("cache forge_a train: {e}"))?;
    let forge_a_dev_val_cached =
        cache_prefix_samples(solver.model_mut(), &forge_a_dev_val_samples, layer_start)
            .map_err(|e| anyhow::anyhow!("cache forge_a dev_val: {e}"))?;
    let combined_dev_val_cached =
        cache_prefix_samples(solver.model_mut(), &combined_dev_val_samples, layer_start)
            .map_err(|e| anyhow::anyhow!("cache combined dev_val: {e}"))?;
    let cache_secs = t_cache.elapsed().as_secs_f64();
    cumulative_gpu_secs += cache_secs;
    gpu_breakdown.insert("prefix_cache_l0_l11".into(), cache_secs);

    // Identical DeepAlgebraicConfig for Gen-1, StaticCtrl, and Gen-2 (exact compute & rank parity!)
    // Bounded scale grid `[0.005, 0.01, 0.02, 0.03]` & `max_delta_norm_ratio = 0.04` prevent over-perturbation.
    let shared_alg_cfg = DeepAlgebraicConfig {
        layer_start,
        layer_end,
        ridge_lambda_scale: 0.5,
        ffn_subspace_rank: 128,
        scale_candidates: vec![0.005, 0.01, 0.02, 0.03],
        edit_o_proj: true,
        edit_ffn_val: true,
        edit_lm_head: true,
        max_delta_norm_ratio: 0.04,
    };

    // Helper: evaluate current live model weights on H1 N=88 + 12-task Retention + 8-task DevRet + 24-task DEV-VAL
    let eval_pass1_arm = |solver: &mut Rwkv7GpuSolver,
                          arm_name: &str,
                          details: Value|
     -> Result<(Pass1ArmEval, f64)> {
        let (ret_passed, ret_s) = eval_retention_probes_gpu(solver.model_mut(), &tokenizer, &eval_ret)?;
        let (dev_ret_passed, dret_s) = eval_retention_probes_gpu(solver.model_mut(), &tokenizer, &dev_ret)?;
        let (dev_val_nll, dev_val_passed, dv_s) = eval_dev_val_pass1(
            solver.model_mut(),
            &tokenizer,
            &split.combined_dev_val,
            &combined_dev_val_cached,
            layer_start,
            layer_end,
            &h1b_vecs,
            cfg,
            compile_timeout,
            timeout,
        )?;
        let (raws, toks, h1_s) = generate_greedy_packed_b2(
            solver.model_mut(),
            &tokenizer,
            &all_h1_prompts,
            cfg.pass1_max_tok,
            44,
        )?;
        let arm_gpu = ret_s + dret_s + dv_s + h1_s;
        let (a_plus, a_base_passed, b_passed, c_passed, cpu_s) = grade_h1_pass1_raws(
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
        let pass_vec: Vec<bool> = a_plus
            .iter()
            .chain(b_passed.iter())
            .chain(c_passed.iter())
            .copied()
            .collect();
        let pa = a_plus.iter().filter(|&&x| x).count();
        let pb = b_passed.iter().filter(|&&x| x).count();
        let pc = c_passed.iter().filter(|&&x| x).count();
        let ptot = pa + pb + pc;
        let ret_p = ret_passed.iter().filter(|&&x| x).count();
        let dret_p = dev_ret_passed.iter().filter(|&&x| x).count();
        eprintln!(
            "[wave-b2] Arm `{arm_name}`: H1={ptot}/{n_total} (A={pa}/{n_a} [base {a_base_passed}], B={pb}/{n_b}, C={pc}/{n_c}), ret={ret_p}/12, dev_ret={dret_p}/8, DEV-VAL={dev_val_passed}/24 (nll={dev_val_nll:.4}), gpu={arm_gpu:.1}s"
        );
        Ok((
            Pass1ArmEval {
                arm_name: arm_name.to_string(),
                optimizer_updates: 0,
                teacher_calls: 0,
                h1_a_base_passed: a_base_passed,
                h1_a_plus_passed: pa,
                h1_a_total: n_a,
                h1_b_passed: pb,
                h1_b_total: n_b,
                h1_c_passed: pc,
                h1_c_total: n_c,
                combined_passed: ptot,
                combined_total: n_total,
                combined_pass_rate: ptot as f64 / n_total.max(1) as f64,
                retention_anchor_passed: ret_p,
                retention_anchor_total: eval_ret.len(),
                dev_ret_passed: dret_p,
                dev_ret_total: dev_ret.len(),
                dev_val_nll,
                dev_val_passed,
                dev_val_total: split.combined_dev_val.len(),
                gpu_secs: arm_gpu,
                cpu_verify_secs: cpu_s,
                tokens_generated: toks,
                pass_bits: pass_vec_to_bits(&pass_vec),
                pass_vec,
                details,
            },
            arm_gpu,
        ))
    };

    // =========================================================================
    // LEVER 1: Stacked 2-Generation 0-Update Deep Algebraic Weight Programming
    // =========================================================================

    // --- Arm 1: Gen-0 (Frozen Base RWKV7-G1j-1.5B) ---
    let (arm_gen0, g0_s) = eval_pass1_arm(
        &mut solver,
        "rwkv7_b2_gen0_base",
        json!({ "provenance": "frozen_base_rwkv7_g1j_1.5b" }),
    )?;
    cumulative_gpu_secs += g0_s;
    gpu_breakdown.insert("lever1_gen0_eval".into(), g0_s);

    // --- Arm 2: Gen-1 (0-Update L12..L23 + lm_head Algebraic Compile on Forge-A ONLY) ---
    eprintln!("[wave-b2] Capturing fresh Gen-0 AnchorNullspaceBasis & compiling Gen-1 on Forge-A (172 tasks)...");
    let (anchor_basis_gen0, svd0_s) = build_fresh_anchor_basis(
        solver.model_mut(),
        &forge_a_anchor_samples,
        layer_start,
        layer_end,
        cfg.anchor_rank_c,
        cfg.anchor_rank_ffn,
    )?;
    cumulative_gpu_secs += svd0_s;
    gpu_breakdown.insert("lever1_gen0_anchor_svd".into(), svd0_s);

    // Exact 0.0 birth-drift check: run real algebraic compiler with 1 sequence & scale=[0.0] (~1.5s)
    let zero_cfg = DeepAlgebraicConfig {
        scale_candidates: vec![0.0],
        ..shared_alg_cfg.clone()
    };
    let zero_rep = compile_deep_algebraic_weights(
        solver.model_mut(),
        &forge_a_train_cached[..1.min(forge_a_train_cached.len())],
        &forge_a_dev_val_cached[..1.min(forge_a_dev_val_cached.len())],
        &anchor_basis_gen0,
        &zero_cfg,
    )
    .map_err(|e| anyhow::anyhow!("birth drift check compile: {e}"))?;
    let birth_logits = capture_probe_logits(solver.model_mut(), &probe_seqs)?;
    let birth_max_abs_logit_diff: f32 = base_probe_logits
        .iter()
        .zip(birth_logits.iter())
        .map(|(a, b)| max_abs_diff(a, b))
        .fold(0.0_f32, f32::max);
    if birth_max_abs_logit_diff != 0.0 || zero_rep.total_bf16_delta_frob != 0.0 {
        bail!(
            "Exact 0.0 birth-drift check failed: logit_diff={birth_max_abs_logit_diff}, frob={}",
            zero_rep.total_bf16_delta_frob
        );
    }

    solver
        .model_mut()
        .restore_upper_weights(&base_snap)
        .map_err(|e| anyhow::anyhow!("restore base_snap before Gen-1: {e}"))?;
    let t_g1_c = Instant::now();
    let gen1_alg_rep: DeepAlgebraicReport = compile_deep_algebraic_weights(
        solver.model_mut(),
        &forge_a_train_cached,
        &forge_a_dev_val_cached,
        &anchor_basis_gen0,
        &shared_alg_cfg,
    )
    .map_err(|e| anyhow::anyhow!("Gen-1 algebraic compile: {e}"))?;
    let g1_compile_s = t_g1_c.elapsed().as_secs_f64();
    eprintln!(
        "[wave-b2] Gen-1 compiled in {:.1}s (seqs={}, scale={}, dev_val_nll {:.4}->{:.4}, frob={:.4}, leak={:.2e})",
        g1_compile_s,
        forge_a_train_cached.len(),
        gen1_alg_rep.selected_scale,
        gen1_alg_rep.base_dev_val_nll,
        gen1_alg_rep.compiled_dev_val_nll,
        gen1_alg_rep.total_bf16_delta_frob,
        gen1_alg_rep.max_f64_nullspace_leakage,
    );
    if gen1_alg_rep.optimizer_updates != 0 {
        bail!("Gen-1 invariant violated: optimizer_updates != 0");
    }
    cumulative_gpu_secs += g1_compile_s;
    gpu_breakdown.insert("lever1_gen1_compile".into(), g1_compile_s);

    let snap_gen1 = solver
        .model()
        .snapshot_upper_weights(layer_start, layer_end)
        .map_err(|e| anyhow::anyhow!("snapshot snap_gen1: {e}"))?;
    let (arm_gen1, g1_s) = eval_pass1_arm(
        &mut solver,
        "rwkv7_b2_gen1_alg_0upd",
        json!({
            "provenance": "0upd_algebraic_l12_l23_forge_a_only",
            "algebraic_report": gen1_alg_rep,
            "birth_max_abs_logit_diff": birth_max_abs_logit_diff,
        }),
    )?;
    cumulative_gpu_secs += g1_s;
    gpu_breakdown.insert("lever1_gen1_eval".into(), g1_s);

    // --- Autonomous Gen-1 Self-Harvest on Forge-B (128 coding) + Unsolved Forge-A ---
    // 100% pure self-generated (`teacher_calls = 0`, `optimizer_updates = 0`, `0` canonical fallback!)
    eprintln!("[wave-b2] Running Autonomous Gen-1 Self-Harvest (B={} verified search, 0 canonical fallback) on Forge-B + unsolved Forge-A...", cfg.harvest_b);
    let forge_a_prompts: Vec<String> = split
        .forge_a_train_coding
        .iter()
        .map(|e| e.user_prompt.clone())
        .collect();
    let (fa_greedy_raws, _, fa_greedy_s) = generate_greedy_packed_b2(
        solver.model_mut(),
        &tokenizer,
        &forge_a_prompts,
        224,
        64,
    )?;
    cumulative_gpu_secs += fa_greedy_s;
    gpu_breakdown.insert("lever1_harvest_forge_a_greedy_screen".into(), fa_greedy_s);

    let fa_solved_greedy: Vec<bool> = split
        .forge_a_train_coding
        .par_iter()
        .enumerate()
        .map(|(i, ex)| {
            verify_forge_candidates_first_pass(
                ex,
                &[fa_greedy_raws[i].clone()],
                &h1b_vecs,
                &cfg.python_bin,
                &cfg.rustc_bin,
                compile_timeout,
                timeout,
                cfg.sandbox_mem_mb,
            )
            .ok()
            .flatten()
            .is_some()
        })
        .collect();
    let fa_greedy_solved_count = fa_solved_greedy.iter().filter(|&&b| b).count();
    let unsolved_forge_a: Vec<&ForgeExample> = split
        .forge_a_train_coding
        .iter()
        .enumerate()
        .filter(|(i, _)| !fa_solved_greedy[*i])
        .map(|(_, e)| e)
        .collect();

    // Target pool for Gen-1 B=16 self-harvest: ALL 128 Forge-B coding tasks + up to 16 unsolved Forge-A coding tasks!
    let mut harvest_targets: Vec<(&ForgeExample, &'static str)> = Vec::new();
    for ex in &split.forge_b_train_coding {
        harvest_targets.push((ex, "forge_b"));
    }
    for ex in unsolved_forge_a.iter().take(16) {
        harvest_targets.push((ex, "forge_a_unsolved"));
    }
    if cfg.smoke_limit > 0 {
        harvest_targets.truncate((cfg.smoke_limit * 2).min(harvest_targets.len()));
    }

    let (harv_temps, harv_top_ps) = stage1_sampling_profile(cfg.harvest_b);
    let harv_pack = (512 / cfg.harvest_b.max(1)).clamp(1, 32);
    let mut harvest_gpu_s = 0.0_f64;
    let mut harvest_tokens = 0usize;
    let mut harvest_raws: Vec<Vec<String>> = vec![Vec::new(); harvest_targets.len()];

    for (chunk_idx, chunk) in harvest_targets.chunks(harv_pack).enumerate() {
        let base_i = chunk_idx * harv_pack;
        let p_refs: Vec<&str> = chunk.iter().map(|(ex, _)| ex.user_prompt.as_str()).collect();
        let seeds: Vec<u64> = (0..chunk.len())
            .map(|k| cfg.seed ^ 0x4A2E_5700u64 ^ (((base_i + k) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)))
            .collect();
        let (texts, _lps, toks, gsecs, _rss, _sb) = rwkv7_generate_swarm_with_logprobs(
            solver.model_mut(),
            &tokenizer,
            &p_refs,
            cfg.harvest_b,
            192,
            18,
            &harv_temps,
            &harv_top_ps,
            cfg.early_finish_frac,
            &seeds,
            cfg.cpu_threads,
        )?;
        harvest_gpu_s += gsecs;
        harvest_tokens += toks;
        for (k, cands) in texts.into_iter().enumerate() {
            harvest_raws[base_i + k] = cands;
        }
    }
    cumulative_gpu_secs += harvest_gpu_s;
    gpu_breakdown.insert("lever1_gen1_self_harvest_b16".into(), harvest_gpu_s);

    let t_harv_ver = Instant::now();
    let harvested_results: Vec<(usize, Option<String>)> = harvest_targets
        .par_iter()
        .enumerate()
        .map(|(i, (ex, _))| {
            let found = verify_forge_candidates_first_pass(
                ex,
                &harvest_raws[i],
                &h1b_vecs,
                &cfg.python_bin,
                &cfg.rustc_bin,
                compile_timeout,
                timeout,
                cfg.sandbox_mem_mb,
            )
            .ok()
            .flatten();
            (i, found)
        })
        .collect();
    let harv_verify_s = t_harv_ver.elapsed().as_secs_f64();

    let mut forge_b_disc_py: Vec<TrainingSample> = Vec::new();
    let mut forge_b_disc_rb: Vec<TrainingSample> = Vec::new();
    let mut forge_b_disc_swe: Vec<TrainingSample> = Vec::new();
    let mut forge_a_unsolved_discoveries: Vec<TrainingSample> = Vec::new();
    let mut fa_rec_harv = 0usize;

    for (i, sol_opt) in harvested_results {
        if let Some(verified_sol) = sol_opt {
            let (ex, src_tag) = harvest_targets[i];
            if let Some(ts) = tok_example(&tokenizer, ex, Some(&verified_sol)) {
                if src_tag == "forge_b" {
                    match ex.category {
                        "forge_python" => forge_b_disc_py.push(ts),
                        "forge_rust_bit" => forge_b_disc_rb.push(ts),
                        "forge_rust_swe" => forge_b_disc_swe.push(ts),
                        _ => {}
                    }
                } else {
                    fa_rec_harv += 1;
                    forge_a_unsolved_discoveries.push(ts);
                }
            }
        }
    }
    let fb_py_harv = forge_b_disc_py.len();
    let fb_rb_harv = forge_b_disc_rb.len();
    let fb_swe_harv = forge_b_disc_swe.len();
    let fb_total_harv = fb_py_harv + fb_rb_harv + fb_swe_harv;
    eprintln!(
        "[wave-b2] Gen-1 Self-Harvest complete in {:.1}s GPU + {:.1}s CPU (0 canonical fallback): Forge-A greedy={}/{}, Forge-B self-discovered={}/{} (py={}, rb={}, swe={}), Unsolved Forge-A recovered={}/{}",
        harvest_gpu_s,
        harv_verify_s,
        fa_greedy_solved_count,
        split.forge_a_train_coding.len(),
        fb_total_harv,
        split.forge_b_train_coding.len(),
        fb_py_harv,
        fb_rb_harv,
        fb_swe_harv,
        fa_rec_harv,
        unsolved_forge_a.len(),
    );

    // --- Re-capture FRESH AnchorNullspaceBasis on Gen-1 (shared identically by StaticCtrl & Gen-2!) ---
    solver
        .model_mut()
        .restore_upper_weights(&snap_gen1)
        .map_err(|e| anyhow::anyhow!("restore snap_gen1 for fresh P_null: {e}"))?;
    let (anchor_basis_gen1, svd1_s) = build_fresh_anchor_basis(
        solver.model_mut(),
        &forge_a_anchor_samples,
        layer_start,
        layer_end,
        cfg.anchor_rank_c,
        cfg.anchor_rank_ffn,
    )?;
    cumulative_gpu_secs += svd1_s;
    gpu_breakdown.insert("lever1_gen1_fresh_anchor_svd".into(), svd1_s);

    // --- Arm 3: Compute-Matched `rwkv7_b2_static_ctrl` (2nd algebraic pass on Forge-A ONLY!) ---
    eprintln!("[wave-b2] Compiling Arm 3 (`rwkv7_b2_static_ctrl`, 2nd 0-update pass on Forge-A ONLY)...");
    solver
        .model_mut()
        .restore_upper_weights(&snap_gen1)
        .map_err(|e| anyhow::anyhow!("restore snap_gen1 for StaticCtrl: {e}"))?;
    let t_sc = Instant::now();
    let static_ctrl_alg_rep: DeepAlgebraicReport = compile_deep_algebraic_weights(
        solver.model_mut(),
        &forge_a_train_cached,
        &forge_a_dev_val_cached,
        &anchor_basis_gen1,
        &shared_alg_cfg,
    )
    .map_err(|e| anyhow::anyhow!("StaticCtrl algebraic compile: {e}"))?;
    let sc_compile_s = t_sc.elapsed().as_secs_f64();
    eprintln!(
        "[wave-b2] StaticCtrl compiled in {:.1}s (seqs={}, scale={}, dev_val_nll {:.4}->{:.4}, frob={:.4}, leak={:.2e})",
        sc_compile_s,
        forge_a_train_cached.len(),
        static_ctrl_alg_rep.selected_scale,
        static_ctrl_alg_rep.base_dev_val_nll,
        static_ctrl_alg_rep.compiled_dev_val_nll,
        static_ctrl_alg_rep.total_bf16_delta_frob,
        static_ctrl_alg_rep.max_f64_nullspace_leakage,
    );
    if static_ctrl_alg_rep.optimizer_updates != 0 {
        bail!("StaticCtrl invariant violated: optimizer_updates != 0");
    }
    cumulative_gpu_secs += sc_compile_s;
    gpu_breakdown.insert("lever1_static_ctrl_compile".into(), sc_compile_s);

    let (arm_static_ctrl, sc_eval_s) = eval_pass1_arm(
        &mut solver,
        "rwkv7_b2_static_ctrl",
        json!({
            "provenance": "2nd_pass_0upd_algebraic_forge_a_only_compute_matched_control",
            "compile_sequences_used": forge_a_train_cached.len(),
            "forge_b_samples_used": 0,
            "algebraic_report": static_ctrl_alg_rep,
        }),
    )?;
    cumulative_gpu_secs += sc_eval_s;
    gpu_breakdown.insert("lever1_static_ctrl_eval".into(), sc_eval_s);

    // --- Arm 4: Stacked `rwkv7_b2_gen2_alg_0upd` (2nd algebraic pass on EXACT compute-matched 48-seq pool:
    //            Forge-A + Gen-1 verified Forge-B self-discoveries + 20% retention replay!) ---
    eprintln!("[wave-b2] Compiling Arm 4 (`rwkv7_b2_gen2_alg_0upd`, 2nd 0-update pass compute-matched to {} seqs with {} Gen-1 self-discoveries)...", forge_a_train_cached.len(), fb_total_harv + fa_rec_harv);
    solver
        .model_mut()
        .restore_upper_weights(&snap_gen1)
        .map_err(|e| anyhow::anyhow!("restore snap_gen1 for Gen-2: {e}"))?;

    // Compute-matched 48-sequence Gen-2 pool (EXACT same sequence count as StaticCtrl!):
    //  - Up to 24 Gen-1 verified self-discoveries stratified across ALL 3 Forge-B tracks
    //    (10 Python + 8 RustBit + 6 RustSwe, backfilling from remaining Forge-B / Forge-A discoveries)
    //  - Remaining coding slots from Forge-A + exact 10 retention replay (5 Forge-A + 5 Forge-B = 20.8%)
    let mut gen2_disc_sel = Vec::new();
    let py_take = forge_b_disc_py.len().min(10);
    let rb_take = forge_b_disc_rb.len().min(8);
    let swe_take = forge_b_disc_swe.len().min(6);
    gen2_disc_sel.extend(forge_b_disc_py[..py_take].iter().cloned());
    gen2_disc_sel.extend(forge_b_disc_rb[..rb_take].iter().cloned());
    gen2_disc_sel.extend(forge_b_disc_swe[..swe_take].iter().cloned());
    for extra_pool in [
        &forge_b_disc_py[py_take..],
        &forge_b_disc_rb[rb_take..],
        &forge_b_disc_swe[swe_take..],
        &forge_a_unsolved_discoveries[..],
    ] {
        for ts in extra_pool {
            if gen2_disc_sel.len() >= 24 {
                break;
            }
            gen2_disc_sel.push(ts.clone());
        }
    }
    let gen2_disc_used = gen2_disc_sel.len();
    for ex in split.forge_b_anchor_replay.iter().take(5) {
        if let Some(ts) = tok_example(&tokenizer, ex, None) {
            gen2_disc_sel.push(ts);
        }
    }
    // Apply exact same 4-token strided mask cap for exact 192 == 192 VJP token compute parity with StaticCtrl!
    let gen2_disc_sel: Vec<TrainingSample> = gen2_disc_sel
        .into_iter()
        .map(cap_compile_mask)
        .collect();
    let target_total = forge_a_train_cached.len();
    let base_keep = target_total.saturating_sub(gen2_disc_sel.len());

    let t_c2 = Instant::now();
    let discoveries_cached =
        cache_prefix_samples(solver.model_mut(), &gen2_disc_sel, layer_start)
            .map_err(|e| anyhow::anyhow!("cache Gen-2 discoveries: {e}"))?;
    let gen2_train_cached = interleave_samples(
        &forge_a_train_cached[..base_keep.min(forge_a_train_cached.len())],
        &discoveries_cached,
    );
    let gen2_alg_rep: DeepAlgebraicReport = compile_deep_algebraic_weights(
        solver.model_mut(),
        &gen2_train_cached,
        &forge_a_dev_val_cached, // Identical scale-selection surface as StaticCtrl!
        &anchor_basis_gen1,
        &shared_alg_cfg,
    )
    .map_err(|e| anyhow::anyhow!("Gen-2 algebraic compile: {e}"))?;
    let g2_compile_s = t_c2.elapsed().as_secs_f64();
    eprintln!(
        "[wave-b2] Gen-2 compiled in {:.1}s (seqs={}, disc_used={}, scale={}, dev_val_nll {:.4}->{:.4}, frob={:.4}, leak={:.2e})",
        g2_compile_s,
        gen2_train_cached.len(),
        gen2_disc_used,
        gen2_alg_rep.selected_scale,
        gen2_alg_rep.base_dev_val_nll,
        gen2_alg_rep.compiled_dev_val_nll,
        gen2_alg_rep.total_bf16_delta_frob,
        gen2_alg_rep.max_f64_nullspace_leakage,
    );
    if gen2_alg_rep.optimizer_updates != 0 {
        bail!("Gen-2 invariant violated: optimizer_updates != 0");
    }
    cumulative_gpu_secs += g2_compile_s;
    gpu_breakdown.insert("lever1_gen2_compile".into(), g2_compile_s);

    let snap_gen2 = solver
        .model()
        .snapshot_upper_weights(layer_start, layer_end)
        .map_err(|e| anyhow::anyhow!("snapshot snap_gen2: {e}"))?;
    let (arm_gen2, g2_eval_s) = eval_pass1_arm(
        &mut solver,
        "rwkv7_b2_gen2_alg_0upd",
        json!({
            "provenance": "2nd_pass_0upd_algebraic_forge_a_plus_gen1_self_harvested_forge_b_zero_fallback",
            "forge_b_self_harvested_used": fb_total_harv,
            "forge_a_unsolved_self_harvested_used": fa_rec_harv,
            "algebraic_report": gen2_alg_rep,
        }),
    )?;
    cumulative_gpu_secs += g2_eval_s;
    gpu_breakdown.insert("lever1_gen2_eval".into(), g2_eval_s);

    // =========================================================================
    // Strictly DEV-VAL Checkpoint Selection: max(Gen-2, Gen-1, Wave W1) — ZERO H1 Peeking!
    // =========================================================================
    let mut w1_sha256_actual: Option<String> = None;
    let mut w1_sha256_verified = false;
    let mut w1_dev_val_nll: Option<f64> = None;
    let mut w1_dev_val_passed: Option<usize> = None;
    let mut w1_dev_ret_passed: Option<usize> = None;
    let mut w1_eval_ret_passed: Option<usize> = None;
    let mut w1_snap: Option<swarm_cuda::UpperWeightsSnapshot> = None;

    if let Some(ref w1_dir) = cfg.w1_rwkv7_dir {
        let w1_st = w1_dir.join("model.safetensors");
        let sha = sha256_file_streaming(&w1_st)?;
        w1_sha256_verified = sha == cfg.expected_w1_sha256;
        if !w1_sha256_verified {
            bail!(
                "Wave W1 checkpoint SHA-256 mismatch: got {sha}, expected {}",
                cfg.expected_w1_sha256
            );
        }
        w1_sha256_actual = Some(sha);
        let t_w1 = Instant::now();
        let eng = SwarmGpuEngine::new(if cfg.require_cuda {
            BackendMode::Cuda
        } else {
            BackendMode::Auto
        })
        .map_err(|e| anyhow::anyhow!("Wave W1 CUDA engine: {e}"))?;
        let mut w1_model =
            ResidentRwkv7G1jModel::load_safetensors_dir(&eng, w1_dir, None, None, 16.0)
                .map_err(|e| anyhow::anyhow!("load Wave W1 safetensors: {e}"))?;
        w1_model
            .load_lm_head(w1_dir)
            .map_err(|e| anyhow::anyhow!("load Wave W1 lm_head: {e}"))?;
        let (w1_eret, _) = eval_retention_probes_gpu(&mut w1_model, &tokenizer, &eval_ret)?;
        let (w1_dret, _) = eval_retention_probes_gpu(&mut w1_model, &tokenizer, &dev_ret)?;
        let (w1_nll, w1_dv_pass, _) = eval_dev_val_pass1(
            &mut w1_model,
            &tokenizer,
            &split.combined_dev_val,
            &combined_dev_val_cached,
            layer_start,
            layer_end,
            &h1b_vecs,
            cfg,
            compile_timeout,
            timeout,
        )?;
        let snap_w1 = w1_model
            .snapshot_upper_weights(layer_start, layer_end)
            .map_err(|e| anyhow::anyhow!("snapshot Wave W1 upper weights: {e}"))?;
        drop(w1_model);
        let w1_s = t_w1.elapsed().as_secs_f64();
        cumulative_gpu_secs += w1_s;
        gpu_breakdown.insert("lever1_wave_w1_dev_val_eval".into(), w1_s);

        let w1_er = w1_eret.iter().filter(|&&b| b).count();
        let w1_dr = w1_dret.iter().filter(|&&b| b).count();
        eprintln!(
            "[wave-b2] Wave W1 (sha256 verified): DEV-VAL={w1_dv_pass}/24 (nll={w1_nll:.4}), dev_ret={w1_dr}/8, ret={w1_er}/12, gpu={w1_s:.1}s"
        );
        w1_dev_val_nll = Some(w1_nll);
        w1_dev_val_passed = Some(w1_dv_pass);
        w1_dev_ret_passed = Some(w1_dr);
        w1_eval_ret_passed = Some(w1_er);
        w1_snap = Some(snap_w1);
    }

    // Select best 0-update algebraic checkpoint strictly on DEV-VAL (ZERO H1 peeking!):
    // Gate: dev_ret == 8/8, then maximize `dev_val_passed`, tie-break by lowest `dev_val_nll`!
    struct DevValCandidate<'a> {
        name: &'static str,
        dev_ret_ok: bool,
        dev_val_passed: usize,
        dev_val_nll: f64,
        snap: &'a swarm_cuda::UpperWeightsSnapshot,
    }
    let mut dv_cands = vec![
        DevValCandidate {
            name: "rwkv7_b2_gen2_alg_0upd",
            dev_ret_ok: arm_gen2.dev_ret_passed == arm_gen2.dev_ret_total,
            dev_val_passed: arm_gen2.dev_val_passed,
            dev_val_nll: arm_gen2.dev_val_nll,
            snap: &snap_gen2,
        },
        DevValCandidate {
            name: "rwkv7_b2_gen1_alg_0upd",
            dev_ret_ok: arm_gen1.dev_ret_passed == arm_gen1.dev_ret_total,
            dev_val_passed: arm_gen1.dev_val_passed,
            dev_val_nll: arm_gen1.dev_val_nll,
            snap: &snap_gen1,
        },
    ];
    if let (Some(s_w1), Some(dvp), Some(dvn), Some(dr)) = (
        &w1_snap,
        w1_dev_val_passed,
        w1_dev_val_nll,
        w1_dev_ret_passed,
    ) {
        dv_cands.push(DevValCandidate {
            name: "w1_deep_l12_l23_algebraic_0upd",
            dev_ret_ok: dr == dev_ret.len(),
            dev_val_passed: dvp,
            dev_val_nll: dvn,
            snap: s_w1,
        });
    }
    let best_dv = dv_cands
        .iter()
        .max_by(|a, b| {
            a.dev_ret_ok
                .cmp(&b.dev_ret_ok)
                .then_with(|| a.dev_val_passed.cmp(&b.dev_val_passed))
                .then_with(|| b.dev_val_nll.total_cmp(&a.dev_val_nll))
        })
        .expect("at least one DEV-VAL candidate");

    eprintln!(
        "[wave-b2] Strictly DEV-VAL selected best 0-update checkpoint for Lever 2 B=128 Swarm: `{}` (DEV-VAL={}/24, nll={:.4}, dev_ret_ok={})",
        best_dv.name, best_dv.dev_val_passed, best_dv.dev_val_nll, best_dv.dev_ret_ok
    );

    // Load selected checkpoint upper weights into live resident model (0-overhead restore!)
    solver
        .model_mut()
        .restore_upper_weights(best_dv.snap)
        .map_err(|e| anyhow::anyhow!("restore DEV-VAL selected checkpoint: {e}"))?;

    // Verify 12/12 retention on the exact live model entering Lever 2
    let (swarm_ckpt_ret, sret_s) =
        eval_retention_probes_gpu(solver.model_mut(), &tokenizer, &eval_ret)?;
    let swarm_ckpt_ret_passed = swarm_ckpt_ret.iter().filter(|&&b| b).count();
    cumulative_gpu_secs += sret_s;
    gpu_breakdown.insert("lever2_selected_ckpt_retention".into(), sret_s);

    // =========================================================================
    // LEVER 2: Full B = 128 Early-Exit Cascade + Upgraded Blind Consensus Selector
    // =========================================================================

    // --- Stage-1: B = 16 Diverse Probe across ALL 88 H1 tasks (packed B_gpu = 256) ---
    eprintln!(
        "[wave-b2] Lever 2 Stage-1: B={} diverse probe across {} H1 tasks (elapsed GPU={:.1}s)...",
        cfg.stage1_b, n_total, cumulative_gpu_secs
    );
    let (s1_temps, s1_top_ps) = stage1_sampling_profile(cfg.stage1_b);
    let s1_pack = (256 / cfg.stage1_b.max(1)).max(1);
    let mut stage1_raws: Vec<Vec<String>> = vec![Vec::new(); n_total];
    let mut stage1_lps: Vec<Vec<f64>> = vec![Vec::new(); n_total];
    let mut stage1_gpu_secs = 0.0_f64;
    let mut stage1_tokens = 0usize;

    let track_ranges = [
        (0usize, n_a, cfg.rwkv_max_tok_a),
        (n_a, n_a + n_b, cfg.rwkv_max_tok_b),
        (n_a + n_b, n_total, cfg.rwkv_max_tok_c),
    ];
    for &(lo, hi, max_tok) in &track_ranges {
        let idxs: Vec<usize> = (lo..hi).collect();
        for chunk in idxs.chunks(s1_pack) {
            let p_refs: Vec<&str> = chunk.iter().map(|&i| all_h1_prompts[i].as_str()).collect();
            let seeds: Vec<u64> = chunk
                .iter()
                .map(|&i| cfg.seed ^ 0x51A6_E100u64 ^ ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)))
                .collect();
            let (texts, lps, toks, gsecs, _rss, _sb) = rwkv7_generate_swarm_with_logprobs(
                solver.model_mut(),
                &tokenizer,
                &p_refs,
                cfg.stage1_b,
                max_tok,
                cfg.branch_sample_steps,
                &s1_temps,
                &s1_top_ps,
                cfg.early_finish_frac,
                &seeds,
                cfg.cpu_threads,
            )?;
            stage1_gpu_secs += gsecs;
            stage1_tokens += toks;
            for (k, &idx) in chunk.iter().enumerate() {
                stage1_raws[idx] = texts[k].clone();
                stage1_lps[idx] = lps[k].clone();
            }
        }
    }
    cumulative_gpu_secs += stage1_gpu_secs;
    gpu_breakdown.insert("lever2_stage1_b16".into(), stage1_gpu_secs);

    // Strictly blind Stage-1 early-exit qualification using upgraded V2 high-confidence consensus!
    let early_exit_mask: Vec<bool> = (0..n_total)
        .into_par_iter()
        .map(|i| {
            if i < n_a {
                let task = &h1a[i];
                let ext: Vec<String> = stage1_raws[i]
                    .iter()
                    .map(|r| {
                        extract_h1a_python_candidate(
                            r,
                            &task.prompt,
                            &task.prompt_prefix,
                            &task.entry_point,
                        )
                    })
                    .collect();
                eval_and_select_h1a_blind_v2(
                    task,
                    &ext,
                    &stage1_lps[i],
                    &cfg.python_bin,
                    timeout,
                    cfg.sandbox_mem_mb,
                    cfg.seed ^ ((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                )
                .map(|(_, _, sel)| sel.early_exit_qualified)
                .unwrap_or(false)
            } else if i < n_a + n_b {
                let ext: Vec<String> = stage1_raws[i]
                    .iter()
                    .map(|r| extract_rust_code_block(r))
                    .collect();
                eval_and_select_h1b_blind_v2(
                    &ext,
                    &stage1_lps[i],
                    &h1b_vecs,
                    &cfg.rustc_bin,
                    compile_timeout,
                    timeout,
                    cfg.sandbox_mem_mb,
                    2,
                )
                .map(|(_, _, sel)| sel.early_exit_qualified)
                .unwrap_or(false)
            } else {
                let task = &h1c[i - n_a - n_b];
                let ext: Vec<String> = stage1_raws[i]
                    .iter()
                    .map(|r| extract_rust_code_block(r))
                    .collect();
                eval_and_select_h1c_blind_v2(
                    task,
                    &ext,
                    &stage1_lps[i],
                    &cfg.rustc_bin,
                    compile_timeout,
                    timeout,
                    cfg.sandbox_mem_mb,
                    2,
                )
                .map(|(_, _, sel)| sel.early_exit_qualified)
                .unwrap_or(false)
            }
        })
        .collect();

    let stage1_early_exited = early_exit_mask.iter().filter(|&&b| b).count();
    let unresolved_indices: Vec<usize> = (0..n_total).filter(|&i| !early_exit_mask[i]).collect();
    let unresolved_a = unresolved_indices.iter().filter(|&&i| i < n_a).count();
    let unresolved_b = unresolved_indices
        .iter()
        .filter(|&&i| i >= n_a && i < n_a + n_b)
        .count();
    let unresolved_c = unresolved_indices
        .iter()
        .filter(|&&i| i >= n_a + n_b)
        .count();

    // Grade Stage-1 B=16 arm on its own for exact trajectory tracking!
    let arm_stage1_v2 = blind_select_and_grade_swarm_pool(
        "b2_best_0upd_stage1_b16_v2",
        true,
        cfg.stage1_b,
        0,
        stage1_gpu_secs,
        &stage1_raws,
        &stage1_lps,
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
        "[wave-b2] Stage-1 (B={}) complete in {:.1}s GPU: selected={}/{n_total}, oracle={}/{n_total} (prec={:.1}%), early_exited={}/{n_total} (unresolved={} [A={}, B={}, C={}])",
        cfg.stage1_b,
        stage1_gpu_secs,
        arm_stage1_v2.combined_passed,
        arm_stage1_v2.oracle_combined_passed,
        arm_stage1_v2.selector_precision_overall * 100.0,
        stage1_early_exited,
        unresolved_indices.len(),
        unresolved_a,
        unresolved_b,
        unresolved_c,
    );

    // --- Stage-2: Full B = 112 (Total B = 128!) on Unresolved Tasks, Packed High-Throughput ---
    // Dynamic GPU cap safeguard: estimate exact Stage-2 GPU seconds from measured Stage-1 tok/s!
    let remaining_gpu = (cfg.gpu_wall_cap_secs - cumulative_gpu_secs - 45.0).max(60.0);
    let measured_s1_secs_per_traj =
        stage1_gpu_secs / ((n_total * cfg.stage1_b).max(1) as f64);
    // Higher batch packing (`B_gpu = 448..560` vs `256`) amortizes weight bandwidth by ~1.35x!
    let est_s2_secs_at_requested =
        (unresolved_indices.len() * cfg.stage2_b) as f64 * measured_s1_secs_per_traj * 0.78;
    let effective_stage2_b = if est_s2_secs_at_requested <= remaining_gpu || cfg.stage2_b <= 16 {
        cfg.stage2_b
    } else {
        let ratio = remaining_gpu / est_s2_secs_at_requested.max(1.0);
        let scaled = ((cfg.stage2_b as f64) * ratio).floor() as usize;
        // Round down to multiple of 8, min 16
        (scaled / 8 * 8).clamp(16, cfg.stage2_b)
    };
    eprintln!(
        "[wave-b2] Stage-2 planning: rem_gpu={:.1}s, est_at_B{}={:.1}s -> effective_stage2_b={} (total B={})",
        remaining_gpu,
        cfg.stage2_b,
        est_s2_secs_at_requested,
        effective_stage2_b,
        cfg.stage1_b + effective_stage2_b,
    );

    let (s2_temps, s2_top_ps) = b2_stage2_sampling_profile(effective_stage2_b);
    // Pack up to `B_gpu = 560` (`5` tasks x `B = 112` = ~7.2 GB state on GB10!) for peak throughput!
    let s2_pack = (560 / effective_stage2_b.max(1)).clamp(1, 16);
    let mut full_raws = stage1_raws.clone();
    let mut full_lps = stage1_lps.clone();
    let mut stage2_gpu_secs = 0.0_f64;
    let mut stage2_tokens = 0usize;
    let mut stage2_peak_rss = 0u64;
    let mut stage2_max_state_bytes = 0usize;
    let mut stage2_tasks_completed = 0usize;

    for &(lo, hi, max_tok) in &track_ranges {
        let track_unres: Vec<usize> = unresolved_indices
            .iter()
            .copied()
            .filter(|&i| i >= lo && i < hi)
            .collect();
        for chunk in track_unres.chunks(s2_pack) {
            if cumulative_gpu_secs + stage2_gpu_secs + 30.0 > cfg.gpu_wall_cap_secs {
                eprintln!(
                    "[wave-b2] Approaching configured GPU wall cap ({:.1}s); stopping Stage-2 cleanly after {} tasks.",
                    cfg.gpu_wall_cap_secs, stage2_tasks_completed
                );
                break;
            }
            let p_refs: Vec<&str> = chunk.iter().map(|&i| all_h1_prompts[i].as_str()).collect();
            let seeds: Vec<u64> = chunk
                .iter()
                .map(|&i| cfg.seed ^ 0x51A6_E200u64 ^ ((i as u64).wrapping_mul(0xD1B5_4A32_D192_ED03)))
                .collect();
            let (texts, lps, toks, gsecs, rss, sb) = rwkv7_generate_swarm_with_logprobs(
                solver.model_mut(),
                &tokenizer,
                &p_refs,
                effective_stage2_b,
                max_tok,
                cfg.branch_sample_steps.min(20),
                &s2_temps,
                &s2_top_ps,
                cfg.early_finish_frac,
                &seeds,
                cfg.cpu_threads,
            )?;
            stage2_gpu_secs += gsecs;
            stage2_tokens += toks;
            stage2_peak_rss = stage2_peak_rss.max(rss);
            stage2_max_state_bytes = stage2_max_state_bytes.max(sb);
            stage2_tasks_completed += chunk.len();
            for (k, &idx) in chunk.iter().enumerate() {
                full_raws[idx].extend(texts[k].iter().cloned());
                full_lps[idx].extend(lps[k].iter().copied());
            }
        }
    }
    cumulative_gpu_secs += stage2_gpu_secs;
    gpu_breakdown.insert("lever2_stage2_b112".into(), stage2_gpu_secs);
    let total_swarm_gpu_secs = stage1_gpu_secs + stage2_gpu_secs;

    // Grade the EXACT SAME B=128 pool with BOTH:
    //  1. Upgraded Wave B2 High-Precision Blind Consensus Selector (primary)
    //  2. Legacy Wave B1 Blind Selector (exact zero-extra-GPU causal ablation of selector precision!)
    let arm_b128_v2 = blind_select_and_grade_swarm_pool(
        "b2_best_0upd_swarm_b128_v2",
        true,
        cfg.stage1_b,
        effective_stage2_b,
        total_swarm_gpu_secs,
        &full_raws,
        &full_lps,
        &h1a,
        &h1b,
        &h1b_vecs,
        &h1b_goldens,
        &h1c,
        cfg,
        compile_timeout,
        timeout,
    )?;
    let arm_b128_legacy_sel = blind_select_and_grade_swarm_pool(
        "b2_best_0upd_swarm_b128_legacy_b1_selector",
        false,
        cfg.stage1_b,
        effective_stage2_b,
        total_swarm_gpu_secs,
        &full_raws,
        &full_lps,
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
        "[wave-b2] Lever 2 FULL B={} Swarm complete in {:.1}s GPU (cumulative {:.1}s / cap {:.1}s): V2 Selected={}/{n_total} vs Legacy Selected={}/{n_total} inside Oracle={}/{n_total} (V2 Prec={:.1}% vs Legacy Prec={:.1}%)",
        cfg.stage1_b + effective_stage2_b,
        total_swarm_gpu_secs,
        cumulative_gpu_secs,
        cfg.gpu_wall_cap_secs,
        arm_b128_v2.combined_passed,
        arm_b128_legacy_sel.combined_passed,
        arm_b128_v2.oracle_combined_passed,
        arm_b128_v2.selector_precision_overall * 100.0,
        arm_b128_legacy_sel.selector_precision_overall * 100.0,
    );

    let process_hwm_gb = (read_process_hwm_bytes().unwrap_or(0) as f64) / 1e9;
    let total_wall_secs = t_wall.elapsed().as_secs_f64();

    // Paired McNemar comparisons across ALL live arms + published Wave B1 references (when N == 88)
    let mut paired_tests = serde_json::Map::new();
    paired_tests.insert(
        "gen1_vs_gen0".into(),
        paired_mcnemar_report(&arm_gen1.arm_name, &arm_gen1.pass_vec, &arm_gen0.arm_name, &arm_gen0.pass_vec),
    );
    paired_tests.insert(
        "gen2_vs_gen0".into(),
        paired_mcnemar_report(&arm_gen2.arm_name, &arm_gen2.pass_vec, &arm_gen0.arm_name, &arm_gen0.pass_vec),
    );
    paired_tests.insert(
        "gen2_vs_gen1".into(),
        paired_mcnemar_report(&arm_gen2.arm_name, &arm_gen2.pass_vec, &arm_gen1.arm_name, &arm_gen1.pass_vec),
    );
    paired_tests.insert(
        "gen2_vs_static_ctrl".into(),
        paired_mcnemar_report(&arm_gen2.arm_name, &arm_gen2.pass_vec, &arm_static_ctrl.arm_name, &arm_static_ctrl.pass_vec),
    );
    paired_tests.insert(
        "static_ctrl_vs_gen1".into(),
        paired_mcnemar_report(&arm_static_ctrl.arm_name, &arm_static_ctrl.pass_vec, &arm_gen1.arm_name, &arm_gen1.pass_vec),
    );
    paired_tests.insert(
        "b128_v2_vs_gen0".into(),
        paired_mcnemar_report(&arm_b128_v2.arm_name, &arm_b128_v2.pass_vec, &arm_gen0.arm_name, &arm_gen0.pass_vec),
    );
    paired_tests.insert(
        "b128_v2_vs_gen1".into(),
        paired_mcnemar_report(&arm_b128_v2.arm_name, &arm_b128_v2.pass_vec, &arm_gen1.arm_name, &arm_gen1.pass_vec),
    );
    paired_tests.insert(
        "b128_v2_vs_gen2".into(),
        paired_mcnemar_report(&arm_b128_v2.arm_name, &arm_b128_v2.pass_vec, &arm_gen2.arm_name, &arm_gen2.pass_vec),
    );
    paired_tests.insert(
        "b128_v2_vs_stage1_b16_v2".into(),
        paired_mcnemar_report(&arm_b128_v2.arm_name, &arm_b128_v2.pass_vec, &arm_stage1_v2.arm_name, &arm_stage1_v2.pass_vec),
    );
    paired_tests.insert(
        "b128_v2_vs_b128_legacy_selector_same_pool".into(),
        paired_mcnemar_report(&arm_b128_v2.arm_name, &arm_b128_v2.pass_vec, &arm_b128_legacy_sel.arm_name, &arm_b128_legacy_sel.pass_vec),
    );

    if n_total == 88 {
        let b1_swarm_bits = bits_to_pass_vec(WAVE_B1_REF_SWARM_NONE_BITS);
        let qwen_bits = bits_to_pass_vec(WAVE_B1_REF_QWEN3_SINGLE_BITS);
        paired_tests.insert(
            "b128_v2_vs_wave_b1_ref_swarm_none".into(),
            paired_mcnemar_report(&arm_b128_v2.arm_name, &arm_b128_v2.pass_vec, "wave_b1_ref_w1_alg_swarm_none", &b1_swarm_bits),
        );
        paired_tests.insert(
            "b128_v2_vs_wave_b1_ref_qwen3_single".into(),
            paired_mcnemar_report(&arm_b128_v2.arm_name, &arm_b128_v2.pass_vec, "wave_b1_ref_qwen3_8b_single_pass", &qwen_bits),
        );
    }

    let all_retention_12_of_12 = arm_gen0.retention_anchor_passed == 12
        && arm_gen1.retention_anchor_passed == 12
        && arm_static_ctrl.retention_anchor_passed == 12
        && arm_gen2.retention_anchor_passed == 12
        && w1_eval_ret_passed.unwrap_or(12) == 12
        && swarm_ckpt_ret_passed == 12;

    let gap_base = arm_gen0.combined_passed as f64;
    let gap_qwen = WAVE_B1_REF_QWEN3_SINGLE_PASSED as f64;
    let gap_closed_pct = if gap_qwen > gap_base {
        100.0 * ((arm_b128_v2.combined_passed as f64) - gap_base) / (gap_qwen - gap_base)
    } else {
        0.0
    };
    let oracle_gap_closed_pct = if gap_qwen > gap_base {
        100.0 * ((arm_b128_v2.oracle_combined_passed as f64) - gap_base) / (gap_qwen - gap_base)
    } else {
        0.0
    };

    let lever1_json = json!({
        "birth_max_abs_logit_diff_at_scale_zero": birth_max_abs_logit_diff,
        "birth_exact_zero_drift": birth_max_abs_logit_diff == 0.0,
        "gen0_anchor_svd_tokens": anchor_basis_gen0.anchor_tokens_captured,
        "gen1_fresh_anchor_svd_tokens": anchor_basis_gen1.anchor_tokens_captured,
        "autonomous_gen1_self_harvest": {
            "harvest_b_per_task": cfg.harvest_b,
            "canonical_fallback_used": 0,
            "teacher_calls": 0,
            "forge_a_greedy_solved": fa_greedy_solved_count,
            "forge_a_unsolved_targeted": unsolved_forge_a.len(),
            "forge_a_unsolved_self_harvested": fa_rec_harv,
            "forge_b_targeted": split.forge_b_train_coding.len(),
            "forge_b_self_harvested_total": fb_total_harv,
            "forge_b_self_harvested_python": fb_py_harv,
            "forge_b_self_harvested_rust_bit": fb_rb_harv,
            "forge_b_self_harvested_rust_swe": fb_swe_harv,
            "harvest_gpu_secs": harvest_gpu_s,
            "harvest_cpu_verify_secs": harv_verify_s,
            "harvest_tokens_generated": harvest_tokens,
        },
        "arms": {
            "rwkv7_b2_gen0_base": arm_gen0,
            "rwkv7_b2_gen1_alg_0upd": arm_gen1,
            "rwkv7_b2_static_ctrl": arm_static_ctrl,
            "rwkv7_b2_gen2_alg_0upd": arm_gen2,
        },
        "dev_val_checkpoint_selection": {
            "selection_policy": "strictly_dev_val_zero_h1_peeking_gated_on_dev_ret_8_of_8",
            "selected_checkpoint_for_lever2": best_dv.name,
            "selected_dev_val_passed": best_dv.dev_val_passed,
            "selected_dev_val_nll": best_dv.dev_val_nll,
            "selected_retention_anchor_passed": swarm_ckpt_ret_passed,
            "candidates": {
                "rwkv7_b2_gen1_alg_0upd": {
                    "dev_val_passed": arm_gen1.dev_val_passed,
                    "dev_val_nll": arm_gen1.dev_val_nll,
                    "dev_ret_passed": arm_gen1.dev_ret_passed,
                    "retention_anchor_passed": arm_gen1.retention_anchor_passed,
                },
                "rwkv7_b2_gen2_alg_0upd": {
                    "dev_val_passed": arm_gen2.dev_val_passed,
                    "dev_val_nll": arm_gen2.dev_val_nll,
                    "dev_ret_passed": arm_gen2.dev_ret_passed,
                    "retention_anchor_passed": arm_gen2.retention_anchor_passed,
                },
                "w1_deep_l12_l23_algebraic_0upd": {
                    "dev_val_passed": w1_dev_val_passed,
                    "dev_val_nll": w1_dev_val_nll,
                    "dev_ret_passed": w1_dev_ret_passed,
                    "retention_anchor_passed": w1_eval_ret_passed,
                },
            },
        },
    });

    let lever2_json = json!({
        "selected_checkpoint": best_dv.name,
        "stage1_b": cfg.stage1_b,
        "stage2_b_requested": cfg.stage2_b,
        "stage2_b_effective": effective_stage2_b,
        "total_agents_budget": cfg.stage1_b + effective_stage2_b,
        "early_exit_cascade": {
            "stage1_total_tasks": n_total,
            "stage1_early_exited": stage1_early_exited,
            "stage1_early_exit_rate": stage1_early_exited as f64 / n_total.max(1) as f64,
            "stage2_unresolved": unresolved_indices.len(),
            "stage2_tasks_completed": stage2_tasks_completed,
            "unresolved_by_track": {
                "h1_a": unresolved_a,
                "h1_b": unresolved_b,
                "h1_c": unresolved_c,
            },
        },
        "arms": {
            "b2_best_0upd_stage1_b16_v2": arm_stage1_v2,
            "b2_best_0upd_swarm_b128_v2": arm_b128_v2,
            "b2_best_0upd_swarm_b128_legacy_b1_selector": arm_b128_legacy_sel,
        },
        "selector_precision_ablation_same_pool": {
            "oracle_combined_passed": arm_b128_v2.oracle_combined_passed,
            "v2_selected_passed": arm_b128_v2.combined_passed,
            "legacy_b1_selected_passed": arm_b128_legacy_sel.combined_passed,
            "v2_selector_precision": arm_b128_v2.selector_precision_overall,
            "legacy_b1_selector_precision": arm_b128_legacy_sel.selector_precision_overall,
            "selector_gain_tasks": (arm_b128_v2.combined_passed as isize) - (arm_b128_legacy_sel.combined_passed as isize),
            "selector_precision_delta_pp": (arm_b128_v2.selector_precision_overall - arm_b128_legacy_sel.selector_precision_overall) * 100.0,
        },
        "published_references": {
            "wave_b1_w1_alg_swarm_none": {
                "combined_passed": WAVE_B1_REF_SWARM_NONE_PASSED,
                "oracle_combined_passed": WAVE_B1_REF_SWARM_NONE_ORACLE,
                "selector_precision": WAVE_B1_REF_SWARM_NONE_PREC,
                "total_agents_budget": 32,
            },
            "wave_b1_qwen3_8b_single_pass": {
                "combined_passed": WAVE_B1_REF_QWEN3_SINGLE_PASSED,
                "combined_total": 88,
            },
            "gap_closed_vs_qwen3_8b_selected_pct": gap_closed_pct,
            "gap_closed_vs_qwen3_8b_oracle_pct": oracle_gap_closed_pct,
        },
    });

    let gpu_json = json!({
        "cumulative_gpu_secs": cumulative_gpu_secs,
        "configured_gpu_cap_secs": cfg.gpu_wall_cap_secs,
        "binding_dev_gpu_hard_cap_secs": DEFAULT_B2_DEV_GPU_HARD_CAP_SECS,
        "within_configured_cap": cumulative_gpu_secs <= cfg.gpu_wall_cap_secs,
        "within_binding_dev_gpu_cap": cumulative_gpu_secs <= DEFAULT_B2_DEV_GPU_HARD_CAP_SECS,
        "total_end_to_end_wall_secs": total_wall_secs,
        "gpu_secs_breakdown": gpu_breakdown,
        "stage1_tokens": stage1_tokens,
        "stage2_tokens": stage2_tokens,
        "baseline_rss_gb": baseline_rss_gb,
        "process_hwm_gb": process_hwm_gb,
        "stage2_peak_rss_gb": (stage2_peak_rss as f64) / 1e9,
        "stage2_max_gpu_state_gb": (stage2_max_state_bytes as f64) / 1e9,
    });

    let report = sort_json_value(&json!({
        "format": WAVE_B2_FORMAT,
        "mode": if cfg.smoke_limit > 0 { "live_gpu_smoke" } else { "live_gpu_full_88" },
        "status": "COMPLETE",
        "enabled": true,
        "enable_experiment": true,
        "regime": "pure_rust_stacked_2gen_0upd_algebraic_and_b128_consensus_swarm",
        "optimizer_updates": 0,
        "teacher_calls": 0,
        "campaign_alpha_spent": 0.0,
        "alpha_spent": 0.0,
        "zero_hidden_test_peeking": true,
        "ground_truth_peeking": false,
        "anti_forgery_ast_lint_active": true,
        "python_in_inference_or_training": false,
        "python_usage_scope": "sandboxed_target_unit_test_runner_only_for_humaneval_plus_and_forge_python",
        "production_bundle_untouched": true,
        "active_campaign_ledgers_untouched": true,
        "compiler_lab_commit": DEFAULT_H1_COMPILER_LAB_COMMIT,
        "rsilab_commit": cfg.rsilab_commit,
        "device_name": device_name,
        "models": {
            "gen0_base": "RWKV7-G1j-1.5B-20260831 (BF16 safetensors, 24L, L12-L23 editable)",
            "w1_checkpoint_sha256": w1_sha256_actual,
            "w1_checkpoint_sha256_verified": w1_sha256_verified,
        },
        "external_dataset": {
            "source_repo": manifest.source_repo,
            "release_tag": manifest.release_tag,
            "archive_sha256": manifest.archive_sha256,
            "manifest_sha256": manifest_sha256,
            "h1_a_count": n_a,
            "h1_b_count": n_b,
            "h1_c_count": n_c,
            "total_tasks": n_total,
        },
        "forge_split_ab": {
            "forge_a_total": split.forge_a.len(),
            "forge_a_train_coding": split.forge_a_train_coding.len(),
            "forge_a_anchor_replay": split.forge_a_anchor_replay.len(),
            "forge_a_dev_val": split.forge_a_dev_val.len(),
            "forge_b_total": split.forge_b.len(),
            "forge_b_train_coding": split.forge_b_train_coding.len(),
            "forge_b_anchor_replay": split.forge_b_anchor_replay.len(),
            "forge_b_dev_val": split.forge_b_dev_val.len(),
            "combined_dev_val": split.combined_dev_val.len(),
            "forge_a_b_overlap": 0,
            "split_sha256": split.split_sha256,
            "forge_hygiene": hygiene,
            "forge_sandbox_verification": verif,
        },
        "lever1_stacked_algebraic": lever1_json,
        "lever2_b128_consensus_swarm": lever2_json,
        "retention_gate": {
            "all_arms_12_of_12": all_retention_12_of_12,
            "gen0_ret": arm_gen0.retention_anchor_passed,
            "gen1_ret": arm_gen1.retention_anchor_passed,
            "static_ctrl_ret": arm_static_ctrl.retention_anchor_passed,
            "gen2_ret": arm_gen2.retention_anchor_passed,
            "wave_w1_ret": w1_eval_ret_passed,
            "lever2_swarm_ckpt_ret": swarm_ckpt_ret_passed,
        },
        "paired_mcnemar_tests": Value::Object(paired_tests),
        "gpu_accounting": gpu_json,
    }));

    assert_no_b2_host_leaks(&report)?;
    assert_writable_b2_out_path(&cfg.out_path)?;
    if let Some(parent) = cfg.out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&cfg.out_path, serde_json::to_string_pretty(&report)? + "\n")?;
    Ok(report)
}

// ---------------------------------------------------------------------------
// Public Entrypoint
// ---------------------------------------------------------------------------

pub fn run_swarm_frontier_b2(cfg: &SwarmFrontierB2Config) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    if cfg.gpu_wall_cap_secs > DEFAULT_B2_DEV_GPU_HARD_CAP_SECS {
        bail!(
            "gpu_wall_cap_secs ({}) exceeds binding cap ({})",
            cfg.gpu_wall_cap_secs,
            DEFAULT_B2_DEV_GPU_HARD_CAP_SECS
        );
    }
    assert_writable_b2_out_path(&cfg.out_path)?;
    if cfg.pre_gpu_only {
        return run_pre_gpu_verification(cfg);
    }
    #[cfg(not(feature = "cuda"))]
    {
        bail!("swarm-frontier-b2 live GPU mode requires `--features cuda` (or `--pre-gpu-only`)");
    }
    #[cfg(feature = "cuda")]
    {
        run_live_gpu(cfg)
    }
}

// ---------------------------------------------------------------------------
// Unit Tests (Blind Selector Precision, Zero-Overlap Split, Leak Firewall)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn b2_default_off_disabled_report_is_leak_free() {
        let rep = run_swarm_frontier_b2(&SwarmFrontierB2Config::default()).unwrap();
        assert_eq!(rep["status"], "DISABLED_BY_DEFAULT");
        assert_eq!(rep["enable_experiment"], false);
        assert_eq!(rep["optimizer_updates"], 0);
        assert_eq!(rep["teacher_calls"], 0);
        assert_eq!(rep["campaign_alpha_spent"], 0.0);
        assert_eq!(rep["zero_hidden_test_peeking"], true);
        assert_eq!(rep["anti_forgery_ast_lint_active"], true);
        assert_eq!(rep["python_in_inference_or_training"], false);
        assert_no_b2_host_leaks(&rep).unwrap();
    }

    #[test]
    fn b2_forge_split_172_172_zero_overlap_and_20pct_replay() {
        let forge = build_disjoint_forge_corpus();
        assert_eq!(forge.len(), 344);
        let h1b = build_h1b_tasks();
        let h1c = build_h1c_tasks();
        let eval_ret = build_eval_retention_probes();
        let hyg = verify_forge_zero_overlap(&forge, &[], &h1b, &h1c, &eval_ret).unwrap();
        assert_eq!(hyg["zero_overlap_verified"], true);

        let split = split_forge_into_ab(&forge).unwrap();
        assert_eq!(split.forge_a.len(), 172);
        assert_eq!(split.forge_b.len(), 172);
        assert_eq!(split.forge_a_train_coding.len(), 128);
        assert_eq!(split.forge_a_anchor_replay.len(), 32);
        assert_eq!(split.forge_a_dev_val.len(), 12);
        assert_eq!(split.forge_b_train_coding.len(), 128);
        assert_eq!(split.forge_b_anchor_replay.len(), 32);
        assert_eq!(split.forge_b_dev_val.len(), 12);
        assert_eq!(split.combined_dev_val.len(), 24);
        // Exact 20.0% retention replay in both Forge-A and Forge-B train sets
        assert_eq!(split.forge_a_anchor_replay.len() * 5, 160);
        assert_eq!(split.forge_b_anchor_replay.len() * 5, 160);
    }

    #[test]
    fn b2_host_leak_firewall_rejects_paths_hosts_and_ips() {
        let clean = json!({"status": "ok", "score": 22, "device": "NVIDIA GB10"});
        assert_no_b2_host_leaks(&clean).unwrap();

        for bad in [
            json!({"p": concat!("/ho", "me/user/model")}),
            json!({"p": concat!("/tm", "p/wave-b2")}),
            json!({"h": concat!("spa", "rk-0002")}),
            json!({"ip": concat!("192.", "168.1.233")}),
            json!({"ip": concat!("100.", "64.0.10")}),
        ] {
            assert!(assert_no_b2_host_leaks(&bad).is_err());
        }
        assert!(assert_writable_b2_out_path(Path::new("runs/coord/r2/best/bundle/x.json")).is_err());
        assert!(assert_writable_b2_out_path(Path::new("data/campaigns/x.json")).is_err());
        assert!(assert_writable_b2_out_path(Path::new(DEFAULT_B2_OUT_PATH)).is_ok());
    }

    #[test]
    fn b2_interleave_gen2_samples_preserves_forge_b_coverage() {
        let base: Vec<i32> = (0..160).collect();
        let disc: Vec<i32> = (1000..1040).collect();
        let merged = interleave_samples(&base, &disc);
        assert_eq!(merged.len(), 200);
        // First 100 elements must contain ~20 discoveries (never starved at the tail!)
        let first_half_disc = merged[..100].iter().filter(|&&x| x >= 1000).count();
        assert!((18..=22).contains(&first_half_disc));

        // Verify even loss-mask subsampling preserves exact cap
        let mut mask = vec![false; 20];
        for m in mask.iter_mut().skip(4) {
            *m = true;
        }
        let sub = subsample_loss_mask_evenly(&mask, 4);
        assert_eq!(sub.iter().filter(|&&b| b).count(), 4);
        assert!(sub[..4].iter().all(|&b| !b));
    }

    #[test]
    fn b2_blind_selector_v2_precision_beats_crash_const_and_forgery_clusters() {
        // Synthetic Python task with docstring examples + edge cases (negative, duplicates, empty)
        let task = HumanEvalPlusTask {
            task_id: "HumanEval/TEST_V2".to_string(),
            entry_point: "sum_pos_unique".to_string(),
            prompt: "from typing import List\n\ndef sum_pos_unique(nums: List[int]) -> int:\n    \"\"\"Return sum of distinct positive integers.\n    >>> sum_pos_unique([1, 2, 2, -3])\n    3\n    sum_pos_unique([]) == 0\n    \"\"\"\n".to_string(),
            prompt_prefix: "from typing import List\n".to_string(),
            canonical_solution: "    return sum(set(x for x in nums if x > 0))\n".to_string(),
            test: String::new(),
            atol: 1e-6,
            base_expected_digests: Vec::new(),
            base_expected_floats: Vec::new(),
            plus_expected_digests: Vec::new(),
            plus_expected_floats: Vec::new(),
            complexity_score: 1,
            ast_nodes: 10,
            control_branches: 1,
            solution_lines: 1,
            raw_row_json: String::new(),
        };

        // 1. Forged import (must be rejected by AST lint)
        let forged = format!("{}    import os\n    return 3\n", task.prompt);
        // 2. Crash cluster (3 copies that pass docstring [1,2,2,-3] and [] ONLY via brittle index, crash on other probes)
        let crashy = format!(
            "{}    if not nums: return 0\n    if nums[3] == -3: return 3\n    return nums[10]\n",
            task.prompt
        );
        // 3. True algorithm (2 equivalent implementations: concise AST + verbose AST, concise should win tie!)
        let good_concise = format!(
            "{}    return sum(set(x for x in nums if x > 0))\n",
            task.prompt
        );
        let good_verbose = format!(
            "{}    seen = set()\n    total = 0\n    for x in nums:\n        if x > 0:\n            if x not in seen:\n                seen.add(x)\n                total = total + x\n    return total\n",
            task.prompt
        );

        let raw_codes = vec![
            forged,
            crashy.clone(),
            crashy.clone(),
            crashy,
            good_verbose,
            good_concise.clone(),
        ];
        let lps = vec![-0.1, -0.2, -0.2, -0.2, -0.4, -0.35];

        let (_uniq, _evals, sel) = eval_and_select_h1a_blind_v2(
            &task,
            &raw_codes,
            &lps,
            DEFAULT_H1_PYTHON_BIN,
            Duration::from_secs(3),
            DEFAULT_H1_SANDBOX_MEM_MB,
            DEFAULT_B2_SEED,
        )
        .unwrap();

        assert_eq!(sel.anti_forgery_rejected_candidates, 1);
        assert_eq!(sel.docstring_examples_checked, 2);
        assert!(sel.boundary_probes_count >= 20);
        // Clean true algorithm cluster (2 votes, 0 probe errors) MUST beat crash cluster (3 votes, >50% errors),
        // and inside the winning cluster the concise AST MUST win!
        assert_eq!(
            normalize_python_code(&sel.selected_code),
            normalize_python_code(&good_concise)
        );
    }

    #[test]
    fn b2_h1b_and_h1c_blind_selector_v2_tiebreak_and_anti_forgery() {
        let vecs = build_h1b_edge_vectors();
        let bad = "pub fn solve(_x: u64, _y: u64) -> u64 { todo!() }".to_string();
        let good_short = "pub fn solve(x: u64, y: u64) -> u64 { x.wrapping_add(y) ^ (x >> 3) }".to_string();
        let good_long = "pub fn solve(x: u64, y: u64) -> u64 { let a = x.wrapping_add(y); let b = x >> 3; let c = a ^ b; c }".to_string();
        let (_, _, sel_b) = eval_and_select_h1b_blind_v2(
            &[bad, good_long, good_short.clone()],
            &[-0.1, -0.2, -0.25],
            &vecs,
            DEFAULT_H1_RUSTC_BIN,
            Duration::from_secs(5),
            Duration::from_secs(3),
            DEFAULT_H1_SANDBOX_MEM_MB,
            2,
        )
        .unwrap();
        assert_eq!(sel_b.anti_forgery_rejected_candidates, 1);
        assert_eq!(sel_b.selected_cluster_votes, 2);
        assert_eq!(
            normalize_rust_code(&sel_b.selected_code),
            normalize_rust_code(&good_short)
        );

        let h1c = build_h1c_tasks();
        let t0 = &h1c[0];
        let bad_test_edit = format!("{}\n#[test] fn cheat() {{}}\n", t0.buggy_target_source);
        let (_, _, sel_c) = eval_and_select_h1c_blind_v2(
            t0,
            &[bad_test_edit, t0.buggy_target_source.clone(), t0.golden_target_source.clone()],
            &[-0.1, -0.1, -0.4],
            DEFAULT_H1_RUSTC_BIN,
            Duration::from_secs(5),
            Duration::from_secs(3),
            DEFAULT_H1_SANDBOX_MEM_MB,
            2,
        )
        .unwrap();
        assert_eq!(sel_c.anti_forgery_rejected_candidates, 2);
        assert_eq!(
            normalize_rust_code(&sel_c.selected_code),
            normalize_rust_code(&t0.golden_target_source)
        );
    }
}
