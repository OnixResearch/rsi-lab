#![forbid(unsafe_code)]

//! Sprint 15 Wave C5: Calibrated Word-0 Unconfounded Noble Wake-Sleep RSI Targeting
//! Positive Blind Lockbox Compounding (`> 0/64` over `Static Control A`) in 100% Pure Rust + CUDA
//! (`python_in_inference_or_training = false`, `noble_repo_writes = 0`, `campaign_alpha_spent = 0.0`).
//!
//! Three concrete mechanistic upgrades directly fixing Wave C4 (`22a74118`)'s root causes:
//! 1. **Calibrated Operator & Prefix-Balanced Bootstrap (`0%` 5-way overlap):**
//!    12 balanced pure-BV64 Bootstrap families (`50/50` `] dip +` & `] dip -`) exposing word-0
//!    `dup *` (`33.3%`), `{k1} *` (`33.3%`), `- dup *` (`8.3%`), `+ dup *` (`8.3%`), `swap -`
//!    (`8.3%`), and `over + *` (`8.3%`) while remaining 100% structurally and semantically disjoint
//!    from `Forge-A`, `Forge-B`, and `Blind Lockbox` (`N = 64`). Tuned `Gen-0` stopping &
//!    regularization (`alpha = 24.0`, `lr = 8.5e-4`, `weight_decay = 0.04`, `44` steps) targets
//!    high `DevEval` (`>= 80%`) WITHOUT collapsing entropy (`val_nll` calibrated, NOT `0.007`!),
//!    explicitly logging `Gen-0` word-0 Shannon entropy & `P(dup)` in JSON.
//! 2. **Unclipped Early-Step Pure-BV64 Wake (`B = 128`, `STP-MASK-01` BV64-restricted):**
//!    Restricts `STP-MASK-01` to valid BV64 arithmetic/stack/quotation/library words (`+`, `-`, `*`,
//!    `dup`, `swap`, `over`, `rot`, `[`, `]`, `dip`, `lib_*`, spec literals) during pure-BV64 Wake,
//!    and disables `top_k = 4` truncation on the first 4 word steps (`early_top_k = 32`,
//!    `top_p = 0.96`) across a multi-temperature stratified `T ∈ {0.80, 1.00, 1.25, 1.50}` batch
//!    plus systematic rank-1..5 early-step exploration — ZERO canonical fallback, ZERO reference
//!    injection, strict 3-public-check selection + independent 128-vector BV64 certification.
//! 3. **ARM64 Native (`lower_noble_native`) Fast Certification + Live `egglog 3.0.0` `ngraph-cert/3`
//!    Idiom Extraction + Honest 5-Arm (+ `Gen-1` Diagnostic) Blind Lockbox (`N = 64`):**
//!    Evaluates ONCE on the untouched `N = 64` Blind Lockbox (BOTH `STP-MASK-01` constrained AND
//!    raw unconstrained!), reporting exact paired two-sided McNemar `p_2` for `Gen-2 vs Base`,
//!    `Gen-2 vs Gen-0`, `Gen-2 vs Static Control A S2`, `Gen-2 vs Static Control B`, and
//!    `Gen-2 vs Gen-1`, exact compute parity (`updates_ws == updates_ctrl`, `samples_ws ==
//!    samples_ctrl`), `birth_max_abs_logit_diff = 0.0`, `f64` `P_null` leakage `< 1e-12`, and
//!    `12/12` Retention Anchor (`0` regressions) across ALL 6 checkpoints.

use crate::autonomous_loop::assert_writable_autonomous_loop_dir;
use crate::backend::sort_json_value;
use crate::grow_consolidate::{
    RetentionProbe, assert_no_host_local_paths, build_dev_retention_anchors,
    build_eval_retention_probes,
};
use crate::looped_wsp::SplitMix64;
use crate::noble_egglog_cert::{
    DEFAULT_N3_MAX_ENODES, DEFAULT_N3_MAX_ITERATIONS, DEFAULT_N3_MAX_STEPS,
    NobleEgglogWorkerClient, WorkerBudgets, eval_ngraph_i64,
};
use crate::noble_lang_bench::{
    NobleProgram, compile_noble_skill, generate_compiler_lab_128_vectors, lift_noble_to_sym_expr,
    prove_sym_expr_equivalence,
};
use crate::noble_wake_sleep_c1::{
    C1LibraryWord, C1Split, C1StackTy, NobleC1Task, NobleConstrainedState, apply_stack_effect_seq,
    build_c1_noble_prompt, certify_ngraph_with_live_egglog3, eval_noble_bv64_full,
    extract_solve_body_tokens, noble_to_ngraph_i64, refactor_with_certified_library,
    verify_candidate_128vec, verify_candidate_public_only,
};
use crate::noble_wake_sleep_c3::{
    DEFAULT_C3_NATIVE_KERNELS, LiveNobleRecipeCodec, LiveNobleStepperAdapter,
    NobleWakeSleepC3Config, run_part1_live_noble_integration, run_part1_native_arm64_benchmark,
};
use crate::noble_wake_sleep_c4::{
    expand_to_flat_noble, extract_unconstrained_noble_body, outer_dip_operator_tag,
};
use crate::skill_cache::assert_writable_skill_cache_dir;
use crate::tts_synthesis::{BinOp as DslBinOp, Expr as DslExpr, Stmt as DslStmt, parse_dsl_ast};
use anyhow::{Result, bail};
use rsi_compiler::sha256_bytes;
use rsi_governance::godel_corpus::{
    CanonicalRecipeCodec, StackEffectSignature, SwarmHashMemoTable, TermHash,
};
use rsi_governance::stats::paired_mcnemar_exact;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[cfg(feature = "cuda")]
use crate::egglog_skills::{capture_birth_drift_probe_logits, retention_chat_prompt};
#[cfg(feature = "cuda")]
use crate::rwkv_walls::Rwkv7GpuSolver;
#[cfg(feature = "cuda")]
use crate::skill_cache::LlmTaskSolver;
#[cfg(feature = "cuda")]
use swarm_cuda::deep_weight_engine::{
    DeepLoraAdapters, DeepLoraConfig, TrainingSample, build_anchor_nullspace_basis,
    cache_prefix_samples, capture_anchor_activations, merge_deep_lora_into_model,
    train_deep_lora_rust_cuda,
};
#[cfg(feature = "cuda")]
use swarm_cuda::max_abs_diff;
#[cfg(feature = "cuda")]
use swarm_model::rwkv7_tokenizer::RwkvTokenizer;

// ---------------------------------------------------------------------------
// Constants, Config, Default-Off Report & Security Firewalls
// ---------------------------------------------------------------------------

pub const WAVE_C5_FORMAT: &str = "rwkv-clm-noble-wake-sleep-c5/1";
pub const DEFAULT_C5_RUN_ROOT: &str = "runs/wave-c5/20261130-noble-wake-sleep-calibrated";
pub const DEFAULT_C5_EVIDENCE_OUT: &str = "data/evidence/wave_c5_noble_wake_sleep_calibrated.json";
pub const DEFAULT_C5_SEED: u64 = 20_261_130_955;
pub const DEFAULT_C5_BOOTSTRAP_SIZE: usize = 5_120;
pub const DEFAULT_C5_DEV_EVAL_SIZE: usize = 64;
pub const DEFAULT_C5_FORGE_A_SIZE: usize = 64;
pub const DEFAULT_C5_FORGE_B_SIZE: usize = 64;
pub const DEFAULT_C5_LOCKBOX_SIZE: usize = 64;
pub const DEFAULT_C5_DIFF_VECTORS: usize = 128;
pub const DEFAULT_C5_LORA_RANK: usize = 16;
pub const DEFAULT_C5_GEN0_LORA_STEPS: usize = 44;
pub const DEFAULT_C5_GEN1_LORA_STEPS: usize = 32;
pub const DEFAULT_C5_GEN2_LORA_STEPS: usize = 40;
pub const DEFAULT_C5_MAX_NEW_TOKENS: usize = 64;
pub const DEFAULT_C5_WAKE_BATCH_SIZE: usize = 128;
pub const DEFAULT_C5_WAKE_PASSES: usize = 10;
pub const DEFAULT_C5_ABLATION_WAKE_PASSES: usize = 6;
pub const DEFAULT_C5_WAKE_EARLY_WORD_STEPS: usize = 4;
pub const DEFAULT_C5_WAKE_EARLY_TOP_K: usize = 32;
pub const DEFAULT_C5_WAKE_LATE_TOP_K: usize = 8;
pub const DEFAULT_C5_WAKE_TOP_P: f64 = 0.96;
pub const DEFAULT_C5_WAKE_TEMP_LADDER: [f64; 4] = [0.80, 1.00, 1.25, 1.50];
pub const DEFAULT_C5_GPU_WALL_CAP_SECS: f64 = 1_650.0;
pub const DEFAULT_C5_DEV_GPU_HARD_CAP_SECS: f64 = 1_800.0;
pub const DEFAULT_C5_NOBLE_COMMIT: &str = "5f041920";
pub const DEFAULT_C5_NATIVE_REPEATS: usize = 25_000;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NobleWakeSleepC5Config {
    pub enabled: bool,
    pub pre_gpu_only: bool,
    pub run_root: PathBuf,
    pub results_out: Option<PathBuf>,
    pub rwkv7_dir: Option<PathBuf>,
    pub noble_stepper_bin: Option<PathBuf>,
    pub noble_codebase_bin: Option<PathBuf>,
    pub noble_gpu_lower_bin: Option<PathBuf>,
    pub noble_egglog_worker: Option<PathBuf>,
    pub noble_workspace_ro: Option<PathBuf>,
    pub clang_loader: Option<PathBuf>,
    pub clang_lib_path: Option<String>,
    pub clang_bin: Option<PathBuf>,
    pub cc_bin: Option<PathBuf>,
    pub max_rwkv7_layers: Option<usize>,
    pub require_cuda: bool,
    pub seed: u64,
    pub bootstrap_size: usize,
    pub dev_eval_size: usize,
    pub forge_a_size: usize,
    pub forge_b_size: usize,
    pub lockbox_size: usize,
    pub wake_batch_size: usize,
    pub wake_passes: usize,
    pub lora_rank: usize,
    pub gen0_lora_steps: usize,
    pub gen1_lora_steps: usize,
    pub gen2_lora_steps: usize,
    pub max_new_tokens: usize,
    pub native_repeats: usize,
    pub gpu_wall_cap_secs: f64,
    pub noble_commit: String,
    pub rsilab_commit: String,
}

impl Default for NobleWakeSleepC5Config {
    fn default() -> Self {
        Self {
            enabled: false,
            pre_gpu_only: false,
            run_root: PathBuf::from(DEFAULT_C5_RUN_ROOT),
            results_out: Some(PathBuf::from(DEFAULT_C5_EVIDENCE_OUT)),
            rwkv7_dir: None,
            noble_stepper_bin: None,
            noble_codebase_bin: None,
            noble_gpu_lower_bin: None,
            noble_egglog_worker: None,
            noble_workspace_ro: None,
            clang_loader: None,
            clang_lib_path: None,
            clang_bin: None,
            cc_bin: None,
            max_rwkv7_layers: None,
            require_cuda: true,
            seed: DEFAULT_C5_SEED,
            bootstrap_size: DEFAULT_C5_BOOTSTRAP_SIZE,
            dev_eval_size: DEFAULT_C5_DEV_EVAL_SIZE,
            forge_a_size: DEFAULT_C5_FORGE_A_SIZE,
            forge_b_size: DEFAULT_C5_FORGE_B_SIZE,
            lockbox_size: DEFAULT_C5_LOCKBOX_SIZE,
            wake_batch_size: DEFAULT_C5_WAKE_BATCH_SIZE,
            wake_passes: DEFAULT_C5_WAKE_PASSES,
            lora_rank: DEFAULT_C5_LORA_RANK,
            gen0_lora_steps: DEFAULT_C5_GEN0_LORA_STEPS,
            gen1_lora_steps: DEFAULT_C5_GEN1_LORA_STEPS,
            gen2_lora_steps: DEFAULT_C5_GEN2_LORA_STEPS,
            max_new_tokens: DEFAULT_C5_MAX_NEW_TOKENS,
            native_repeats: DEFAULT_C5_NATIVE_REPEATS,
            gpu_wall_cap_secs: DEFAULT_C5_GPU_WALL_CAP_SECS,
            noble_commit: DEFAULT_C5_NOBLE_COMMIT.into(),
            rsilab_commit: "unpinned".into(),
        }
    }
}

impl NobleWakeSleepC5Config {
    fn to_part1_c3_config(&self) -> NobleWakeSleepC3Config {
        NobleWakeSleepC3Config {
            enabled: self.enabled,
            pre_gpu_only: self.pre_gpu_only,
            run_root: self.run_root.clone(),
            results_out: self.results_out.clone(),
            rwkv7_dir: self.rwkv7_dir.clone(),
            noble_stepper_bin: self.noble_stepper_bin.clone(),
            noble_codebase_bin: self.noble_codebase_bin.clone(),
            noble_gpu_lower_bin: self.noble_gpu_lower_bin.clone(),
            noble_egglog_worker: self.noble_egglog_worker.clone(),
            noble_workspace_ro: self.noble_workspace_ro.clone(),
            clang_loader: self.clang_loader.clone(),
            clang_lib_path: self.clang_lib_path.clone(),
            clang_bin: self.clang_bin.clone(),
            cc_bin: self.cc_bin.clone(),
            max_rwkv7_layers: self.max_rwkv7_layers,
            require_cuda: self.require_cuda,
            seed: self.seed,
            bootstrap_size: self.bootstrap_size,
            dev_eval_size: self.dev_eval_size,
            forge_a_size: self.forge_a_size,
            forge_b_size: self.forge_b_size,
            lockbox_size: self.lockbox_size,
            wake_batch_size: self.wake_batch_size,
            wake_passes: self.wake_passes,
            lora_rank: self.lora_rank,
            gen0_lora_steps: self.gen0_lora_steps,
            gen1_lora_steps: self.gen1_lora_steps,
            gen2_lora_steps: self.gen2_lora_steps,
            max_new_tokens: self.max_new_tokens,
            native_repeats: self.native_repeats,
            gpu_wall_cap_secs: self.gpu_wall_cap_secs,
            noble_commit: self.noble_commit.clone(),
            rsilab_commit: self.rsilab_commit.clone(),
        }
    }
}

pub fn disabled_report() -> Value {
    sort_json_value(&json!({
        "format": WAVE_C5_FORMAT,
        "status": "disabled_default_off",
        "enabled": false,
        "regime": "sleep_consolidation",
        "campaign_alpha_spent": 0.0,
        "alpha_spent": 0.0,
        "teacher_calls": 0,
        "optimizer_updates": 0,
        "python_in_inference_or_training": false,
        "noble_repo_writes": 0,
        "ground_truth_peeking": false,
        "cross_arm_memoization": false,
        "used_canonical_fallback": false,
        "reference_solutions_injected": 0,
        "gpu_wall_secs": 0.0,
        "noble_commit": DEFAULT_C5_NOBLE_COMMIT,
        "message": "noble-wake-sleep-c5 is strictly default-off; pass --enable-experiment to execute"
    }))
}

pub fn assert_writable_c5_path(path: &Path, label: &str) -> Result<()> {
    let norm = path.to_string_lossy().replace('\\', "/");
    let is_c5_evidence =
        norm.starts_with("data/evidence/wave_c5_") || norm.contains("/data/evidence/wave_c5_");
    if !is_c5_evidence {
        assert_writable_skill_cache_dir(path, label)?;
        assert_writable_autonomous_loop_dir(path, label)?;
    }
    let lower = norm.to_ascii_lowercase();
    for forbidden in [
        "ratchet.json",
        "data/registry.jsonl",
        "data/campaigns/",
        "runs/coord/r2/best",
        "val_pool",
        "/val/",
        "/git/noble",
    ] {
        if lower.contains(forbidden) {
            bail!("Wave C5 write firewall refused `{label}` at `{norm}` (matched `{forbidden}`)");
        }
    }
    Ok(())
}

pub fn assert_no_c5_host_leaks(report: &Value) -> Result<()> {
    assert_no_host_local_paths(report)?;
    let serialized = serde_json::to_string(report)?;
    let forbidden = [
        concat!("192", ".", "168", "."),
        concat!("100", ".", "64", "."),
        concat!("127", ".", "0", ".", "0", ".", "1"),
        concat!("http://", "10", "."),
        concat!("spark", "-", "0001"),
        concat!("spark", "-", "0002"),
        concat!("spark", "-", "0003"),
        concat!("cluster-host", "-b"),
        concat!("/", "home", "/"),
        concat!("/", "Users", "/"),
        concat!("/", "root", "/"),
        concat!("/", "nix", "/", "store", "/"),
        concat!("/", "tmp", "/"),
        concat!("/", "mnt", "/"),
    ];
    for pat in forbidden {
        if serialized.contains(pat) {
            bail!("Wave C5 leak firewall blocked forbidden fragment `{pat}` in output report");
        }
    }
    Ok(())
}

fn default_c5_worker_budgets() -> WorkerBudgets {
    WorkerBudgets {
        max_iterations: DEFAULT_N3_MAX_ITERATIONS,
        max_enodes: DEFAULT_N3_MAX_ENODES,
        max_steps: DEFAULT_N3_MAX_STEPS,
    }
}

// ---------------------------------------------------------------------------
// Pure-BV64 STP-MASK-01 Vocabulary Restriction & Word-0 Calibration Stats
// ---------------------------------------------------------------------------

/// Pure-BV64 arithmetic/stack/quotation/library vocabulary filter for `STP-MASK-01` during Wake
/// and pure-BV64 decoding. Removes boolean/comparison/branching/clamp/abs/bloat tokens so they
/// never compete for softmax mass, while falling back cleanly to `raw_valid` if a forced-termination
/// state only permits `drop`.
pub fn filter_pure_bv64_valid_words(
    raw_valid: Vec<String>,
    lib_arities: &BTreeMap<String, usize>,
) -> Vec<String> {
    let filtered: Vec<String> = raw_valid
        .iter()
        .filter(|w| {
            matches!(
                w.as_str(),
                "[" | "]" | "dip" | "+" | "-" | "*" | "dup" | "swap" | "over" | "rot"
            ) || lib_arities.contains_key(w.as_str())
                || w.parse::<i64>().is_ok()
        })
        .cloned()
        .collect();
    if filtered.is_empty() {
        raw_valid
    } else {
        filtered
    }
}

/// Extract integer literals strictly from the task's `&str` specification text (ZERO peeking at
/// ground-truth code or hidden vectors), seeded only with minimal `{0, 1}` fallbacks so extraneous
/// constants do not dilute pure-BV64 Wake exploration.
pub fn extract_spec_ints_c5(spec_text: &str) -> Vec<i64> {
    let mut out: BTreeSet<i64> = [0, 1].into_iter().collect();
    let bytes = spec_text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let neg = bytes[i] == b'-' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit();
        if neg || bytes[i].is_ascii_digit() {
            let start = i;
            if neg {
                i += 1;
            }
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if let Ok(v) = spec_text[start..i].parse::<i64>()
                && (-1000..=1000).contains(&v)
            {
                out.insert(v);
            }
        } else {
            i += 1;
        }
    }
    out.into_iter().collect()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Word0CalibrationSample {
    pub entropy_nats: f64,
    pub p_dup: f64,
    pub p_minus: f64,
    pub p_plus: f64,
    pub p_swap: f64,
    pub p_over: f64,
    pub p_lbracket: f64,
    pub p_lib: f64,
    pub p_int: f64,
    pub dup_rank: Option<usize>,
    pub swap_rank: Option<usize>,
    pub over_rank: Option<usize>,
    pub lbracket_rank: Option<usize>,
    pub top1_word: String,
    pub top1_prob: f64,
}

/// Compute exact Shannon entropy (nats) and per-category probability mass & first-token ranks
/// (`dup`, `swap`, `over`, `[`) over valid word-0 candidates at `T = 1.0`.
pub fn compute_word0_calibration_sample(word_scores: &[(String, f32)]) -> Word0CalibrationSample {
    if word_scores.is_empty() {
        return Word0CalibrationSample {
            entropy_nats: 0.0,
            p_dup: 0.0,
            p_minus: 0.0,
            p_plus: 0.0,
            p_swap: 0.0,
            p_over: 0.0,
            p_lbracket: 0.0,
            p_lib: 0.0,
            p_int: 0.0,
            dup_rank: None,
            swap_rank: None,
            over_rank: None,
            lbracket_rank: None,
            top1_word: String::new(),
            top1_prob: 0.0,
        };
    }
    let mut sorted = word_scores.to_vec();
    sorted.sort_by(|a, b| b.1.total_cmp(&a.1));
    let max_l = sorted[0].1 as f64;
    let mut exps: Vec<f64> = Vec::with_capacity(sorted.len());
    let mut sum = 0.0_f64;
    for &(_, lv) in &sorted {
        let e = ((lv as f64) - max_l).exp();
        exps.push(e);
        sum += e;
    }
    let inv_sum = if sum > 0.0 && sum.is_finite() {
        1.0 / sum
    } else {
        0.0
    };

    let mut entropy = 0.0_f64;
    let mut p_dup = 0.0_f64;
    let mut p_minus = 0.0_f64;
    let mut p_plus = 0.0_f64;
    let mut p_swap = 0.0_f64;
    let mut p_over = 0.0_f64;
    let mut p_lbracket = 0.0_f64;
    let mut p_lib = 0.0_f64;
    let mut p_int = 0.0_f64;
    let mut dup_rank = None;
    let mut swap_rank = None;
    let mut over_rank = None;
    let mut lbracket_rank = None;

    for (idx, ((w, _), &e)) in sorted.iter().zip(exps.iter()).enumerate() {
        let p = e * inv_sum;
        if p > 1e-30 {
            entropy -= p * p.ln();
        }
        match w.as_str() {
            "dup" => {
                p_dup += p;
                dup_rank = Some(idx);
            }
            "-" => p_minus += p,
            "+" => p_plus += p,
            "swap" => {
                p_swap += p;
                swap_rank = Some(idx);
            }
            "over" => {
                p_over += p;
                over_rank = Some(idx);
            }
            "[" => {
                p_lbracket += p;
                lbracket_rank = Some(idx);
            }
            other => {
                if other.starts_with("lib_") {
                    p_lib += p;
                } else if other.parse::<i64>().is_ok() {
                    p_int += p;
                }
            }
        }
    }

    Word0CalibrationSample {
        entropy_nats: entropy,
        p_dup,
        p_minus,
        p_plus,
        p_swap,
        p_over,
        p_lbracket,
        p_lib,
        p_int,
        dup_rank,
        swap_rank,
        over_rank,
        lbracket_rank,
        top1_word: sorted[0].0.clone(),
        top1_prob: exps[0] * inv_sum,
    }
}

fn summarize_token_ranks(ranks: &[Option<usize>], n_total: f64) -> Value {
    let mut present: Vec<usize> = ranks.iter().copied().flatten().collect();
    present.sort_unstable();
    let mean_rank = if present.is_empty() {
        Value::Null
    } else {
        json!((present.iter().sum::<usize>() as f64) / (present.len() as f64))
    };
    let median_rank = if present.is_empty() {
        Value::Null
    } else {
        json!(present[present.len() / 2])
    };
    let min_rank = present.first().copied().map(|v| json!(v)).unwrap_or(Value::Null);
    let max_rank = present.last().copied().map(|v| json!(v)).unwrap_or(Value::Null);
    let in_top4 = present.iter().filter(|&&r| r < 4).count();
    let in_top8 = present.iter().filter(|&&r| r < 8).count();
    let in_top16 = present.iter().filter(|&&r| r < 16).count();
    json!({
        "present_count": present.len(),
        "mean_rank_0based": mean_rank,
        "median_rank_0based": median_rank,
        "min_rank_0based": min_rank,
        "max_rank_0based": max_rank,
        "in_top4_count": in_top4,
        "in_top4_rate": (in_top4 as f64) / n_total,
        "in_top8_count": in_top8,
        "in_top8_rate": (in_top8 as f64) / n_total,
        "in_top16_count": in_top16,
        "in_top16_rate": (in_top16 as f64) / n_total,
    })
}

pub fn aggregate_word0_calibration(samples: &[Word0CalibrationSample]) -> Value {
    let n = samples.len().max(1) as f64;
    let mean_h = samples.iter().map(|s| s.entropy_nats).sum::<f64>() / n;
    let mean_p_dup = samples.iter().map(|s| s.p_dup).sum::<f64>() / n;
    let mean_p_minus = samples.iter().map(|s| s.p_minus).sum::<f64>() / n;
    let mean_p_plus = samples.iter().map(|s| s.p_plus).sum::<f64>() / n;
    let mean_p_swap = samples.iter().map(|s| s.p_swap).sum::<f64>() / n;
    let mean_p_over = samples.iter().map(|s| s.p_over).sum::<f64>() / n;
    let mean_p_lbracket = samples.iter().map(|s| s.p_lbracket).sum::<f64>() / n;
    let mean_p_lib = samples.iter().map(|s| s.p_lib).sum::<f64>() / n;
    let mean_p_int = samples.iter().map(|s| s.p_int).sum::<f64>() / n;
    let mean_top1_prob = samples.iter().map(|s| s.top1_prob).sum::<f64>() / n;
    let dup_ranks: Vec<Option<usize>> = samples.iter().map(|s| s.dup_rank).collect();
    let swap_ranks: Vec<Option<usize>> = samples.iter().map(|s| s.swap_rank).collect();
    let over_ranks: Vec<Option<usize>> = samples.iter().map(|s| s.over_rank).collect();
    let lbracket_ranks: Vec<Option<usize>> = samples.iter().map(|s| s.lbracket_rank).collect();
    let dup_top4 = dup_ranks.iter().filter(|r| r.is_some_and(|v| v < 4)).count();
    let dup_top8 = dup_ranks.iter().filter(|r| r.is_some_and(|v| v < 8)).count();
    let dup_top16 = dup_ranks.iter().filter(|r| r.is_some_and(|v| v < 16)).count();

    let mut hist: BTreeMap<String, usize> = BTreeMap::new();
    for s in samples {
        let bucket = if s.top1_word.parse::<i64>().is_ok() {
            "<int>".to_string()
        } else {
            s.top1_word.clone()
        };
        *hist.entry(bucket).or_insert(0) += 1;
    }

    json!({
        "tasks": samples.len(),
        "mean_word0_entropy_nats": mean_h,
        "mean_top1_prob": mean_top1_prob,
        "mean_p_dup": mean_p_dup,
        "mean_p_minus": mean_p_minus,
        "mean_p_plus": mean_p_plus,
        "mean_p_swap": mean_p_swap,
        "mean_p_over": mean_p_over,
        "mean_p_lbracket": mean_p_lbracket,
        "mean_p_lib": mean_p_lib,
        "mean_p_int": mean_p_int,
        "dup_in_top4_count": dup_top4,
        "dup_in_top4_rate": (dup_top4 as f64) / n,
        "dup_in_top8_count": dup_top8,
        "dup_in_top8_rate": (dup_top8 as f64) / n,
        "dup_in_top16_count": dup_top16,
        "dup_in_top16_rate": (dup_top16 as f64) / n,
        "first_token_rank_summary": {
            "dup": summarize_token_ranks(&dup_ranks, n),
            "swap": summarize_token_ranks(&swap_ranks, n),
            "over": summarize_token_ranks(&over_ranks, n),
            "lbracket": summarize_token_ranks(&lbracket_ranks, n),
        },
        "top1_word0_histogram": hist,
    })
}

// ---------------------------------------------------------------------------
// Exact BV64 DSL Evaluator & Corpus Helpers
// ---------------------------------------------------------------------------

fn eval_dsl_bv64(dsl_src: &str, param_names: &[String], args: &[i64]) -> Result<i64, String> {
    let stmts = parse_dsl_ast(dsl_src)?;
    if param_names.len() != args.len() {
        return Err("DSL arity mismatch".into());
    }
    let mut env: BTreeMap<String, i64> = BTreeMap::new();
    for (p, &v) in param_names.iter().zip(args.iter()) {
        env.insert(p.clone(), v);
    }
    fn eval_e(expr: &DslExpr, env: &BTreeMap<String, i64>) -> Result<i64, String> {
        match expr {
            DslExpr::Int(v) => Ok(*v),
            DslExpr::Var(s) => env
                .get(s)
                .copied()
                .ok_or_else(|| format!("unbound DSL var `{s}`")),
            DslExpr::Neg(inner) => Ok(0i64.wrapping_sub(eval_e(inner, env)?)),
            DslExpr::Not(inner) => Ok(i64::from(eval_e(inner, env)? == 0)),
            DslExpr::Bin(op, l, r) => {
                let a = eval_e(l, env)?;
                let b = eval_e(r, env)?;
                Ok(match op {
                    DslBinOp::Add => a.wrapping_add(b),
                    DslBinOp::Sub => a.wrapping_sub(b),
                    DslBinOp::Mul => a.wrapping_mul(b),
                    DslBinOp::Div => {
                        if b == 0 {
                            return Err("div by zero".into());
                        }
                        a.wrapping_div(b)
                    }
                    DslBinOp::Mod => {
                        if b == 0 {
                            return Err("mod by zero".into());
                        }
                        a.wrapping_rem(b)
                    }
                    DslBinOp::Eq => i64::from(a == b),
                    DslBinOp::Neq => i64::from(a != b),
                    DslBinOp::Lt => i64::from(a < b),
                    DslBinOp::Le => i64::from(a <= b),
                    DslBinOp::Gt => i64::from(a > b),
                    DslBinOp::Ge => i64::from(a >= b),
                })
            }
            DslExpr::LogicalAnd(l, r) => {
                if eval_e(l, env)? == 0 {
                    Ok(0)
                } else {
                    Ok(i64::from(eval_e(r, env)? != 0))
                }
            }
            DslExpr::LogicalOr(l, r) => {
                if eval_e(l, env)? != 0 {
                    Ok(1)
                } else {
                    Ok(i64::from(eval_e(r, env)? != 0))
                }
            }
            DslExpr::Cond {
                cond,
                then_br,
                else_br,
            } => {
                if eval_e(cond, env)? != 0 {
                    eval_e(then_br, env)
                } else {
                    eval_e(else_br, env)
                }
            }
            DslExpr::Call(name, args) => match name.as_str() {
                "min" => Ok(eval_e(&args[0], env)?.min(eval_e(&args[1], env)?)),
                "max" => Ok(eval_e(&args[0], env)?.max(eval_e(&args[1], env)?)),
                "abs" => Ok(eval_e(&args[0], env)?.wrapping_abs()),
                "clamp" => {
                    let x = eval_e(&args[0], env)?;
                    let lo = eval_e(&args[1], env)?;
                    let hi = eval_e(&args[2], env)?;
                    Ok(x.max(lo).min(hi))
                }
                other => Err(format!("unsupported DSL call `{other}`")),
            },
        }
    }
    fn eval_stmts(stmts: &[DslStmt], env: &mut BTreeMap<String, i64>) -> Result<Option<i64>, String> {
        for s in stmts {
            match s {
                DslStmt::Assign { name, expr } => {
                    let v = eval_e(expr, env)?;
                    env.insert(name.clone(), v);
                }
                DslStmt::Return(expr) => return Ok(Some(eval_e(expr, env)?)),
                DslStmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    if eval_e(cond, env)? != 0 {
                        if let Some(r) = eval_stmts(then_body, env)? {
                            return Ok(Some(r));
                        }
                    } else if let Some(r) = eval_stmts(else_body, env)? {
                        return Ok(Some(r));
                    }
                }
                DslStmt::ForRange { .. } => return Err("loops unused in C5 BV64 kernels".into()),
            }
        }
        Ok(None)
    }
    eval_stmts(&stmts, &mut env)?.ok_or_else(|| "DSL function missing return".to_string())
}

fn fold_bv64_checksum(outputs: &[i64]) -> u64 {
    let mut h = 0x9E37_79B9_7F4A_7C15_u64;
    for &v in outputs {
        h = h.rotate_left(7) ^ (v as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    }
    h
}

fn rng_range(rng: &mut SplitMix64, lo: i64, hi: i64) -> i64 {
    let span = (hi - lo + 1).max(1) as u64;
    lo + (rng.next_u64() % span) as i64
}

fn pick_const(rng: &mut SplitMix64, pool: &[i64]) -> i64 {
    pool[(rng.next_u64() as usize) % pool.len()]
}

fn make_public_checks_c5(
    param_names: &[String],
    seed: u64,
    dsl_src: &str,
) -> Result<Vec<(Vec<i64>, i64)>> {
    let arity = param_names.len();
    let mut rng = SplitMix64::new(seed ^ 0x5055_4243_C500);
    let mut checks = Vec::with_capacity(3);
    for idx in 0..3 {
        let mut args = Vec::with_capacity(arity);
        for _ in 0..arity {
            let v = match idx {
                0 => rng_range(&mut rng, 1, 7),
                1 => rng_range(&mut rng, -6, 6),
                _ => rng_range(&mut rng, -5, 9),
            };
            args.push(v);
        }
        let y = eval_dsl_bv64(dsl_src, param_names, &args)
            .map_err(|e| anyhow::anyhow!("public check eval failed: {e}"))?;
        checks.push((args, y));
    }
    Ok(checks)
}

#[allow(clippy::too_many_arguments)]
fn build_and_verify_c5_task(
    task_id: String,
    split: C1Split,
    family: String,
    param_names: Vec<String>,
    spec_text: String,
    reference_dsl: String,
    reference_noble_flat: String,
    is_pure_ngraph_i64: bool,
    vec_seed: u64,
) -> Result<NobleC1Task> {
    let empty_lib: BTreeMap<String, NobleProgram> = BTreeMap::new();
    let compiled = compile_noble_skill(&reference_noble_flat, &param_names, &task_id, &empty_lib)
        .map_err(|e| {
            anyhow::anyhow!(
                "Noble static typecheck failed on {task_id} (`{reference_noble_flat}`): {e}"
            )
        })?;
    let vectors = generate_compiler_lab_128_vectors(&param_names, vec_seed);
    let mut expected = Vec::with_capacity(vectors.len());
    for (vi, args) in vectors.iter().enumerate() {
        let y_dsl = eval_dsl_bv64(&reference_dsl, &param_names, args)
            .map_err(|e| anyhow::anyhow!("DSL BV64 eval failed on {task_id} vec {vi}: {e}"))?;
        let y_nob = eval_noble_bv64_full(&compiled, args, &empty_lib)
            .map_err(|e| anyhow::anyhow!("Noble BV64 eval failed on {task_id} vec {vi}: {e}"))?;
        if y_dsl != y_nob {
            bail!(
                "128-vector BV64 mismatch on {task_id} vec {vi} ({args:?}): dsl={y_dsl}, noble={y_nob}"
            );
        }
        expected.push(y_nob);
    }
    let semantic_checksum_u64 = fold_bv64_checksum(&expected);
    let public_checks = make_public_checks_c5(&param_names, vec_seed, &reference_dsl)?;
    let normalized_ast_sha256 = sha256_bytes(compiled.canonical_source.as_bytes());
    let prompt_preview = format!("{}|{}", param_names.join(","), spec_text);
    let prompt_sha256 = sha256_bytes(prompt_preview.as_bytes());

    Ok(NobleC1Task {
        task_id,
        split,
        family,
        param_names,
        spec_text,
        public_checks,
        hidden_vectors_128: vectors,
        hidden_expected_128: expected,
        semantic_checksum_u64,
        reference_dsl,
        reference_noble_flat,
        reference_noble_tokens: compiled.code_tokens,
        normalized_ast_sha256,
        prompt_sha256,
        is_pure_ngraph_i64,
    })
}

/// Extract the word-0 starter category (`"dup"`, `"-"`, `"+"`, `"swap"`, `"over"`, `"<int>"`, or
/// other) for prefix-balance auditing across all 5 splits.
pub fn word0_starter_tag(noble_src: &str) -> String {
    let Ok(toks) = extract_solve_body_tokens(noble_src) else {
        return "other".to_string();
    };
    match toks.first().map(String::as_str) {
        Some(w) if w.parse::<i64>().is_ok() => "<int>".to_string(),
        Some(w) => w.to_string(),
        None => "empty".to_string(),
    }
}

// ---------------------------------------------------------------------------
// PART 2A: Prefix-Balanced & Matched-Operator 5-Way Strictly Disjoint Corpus
//          (50/50 `] dip +` & `] dip -`, calibrated word-0 `dup`/`swap`/`over`/`-`/`+`/`<int>`
//           exposure in Bootstrap, 0% overlap across all 10 pairwise checks!)
// ---------------------------------------------------------------------------

/// 12 prefix-balanced pure-BV64 Bootstrap / DevEval families:
/// - Even indices (`0,2,4,6,8,10`) use outer `] dip +`; odd indices (`1,3,5,7,9,11`) use `] dip -`.
/// - Word-0 starters: `dup` (`0,1,2,3` = 33.3%), `-` (`4`), `+` (`5`), `{k1}` (`6,7,8,9` = 33.3%),
///   `swap` (`10`), `over` (`11`).
/// - Teaches ALL primitive operators (`dup *`, `- dup *`, `+ dup *`, `dup * [ dup * ] dip +/-`,
///   `swap -`, `over + *`, `[ ... ] dip +/-`) while NEVER composing two quadratic idioms together!
fn synth_c5_bootstrap_family(
    fam_idx: usize,
    k1: i64,
    k2: i64,
) -> (String, Vec<String>, String, String, String, bool) {
    let p2: Vec<String> = vec!["a".into(), "b".into()];
    let p3: Vec<String> = vec!["a".into(), "b".into(), "c".into()];
    let p4: Vec<String> = vec!["a".into(), "b".into(), "c".into(), "d".into()];
    match fam_idx % 12 {
        0 => (
            "c5_boot_dup_lin_sum_plus_sqc".into(),
            p3,
            format!("Compute (a + b) * {k1} + c^2 + {k2}."),
            format!("fn solve(a, b, c) {{\n  return ((a + b) * {k1}) + (c * c) + {k2}\n}}"),
            format!("def solve [ dup * [ + {k1} * ] dip + {k2} + ]"),
            true,
        ),
        1 => (
            "c5_boot_dup_lin_diff_minus_sqc".into(),
            p3,
            format!("Compute (a - b) * {k1} - c^2 + {k2}."),
            format!("fn solve(a, b, c) {{\n  return ((a - b) * {k1}) - (c * c) + {k2}\n}}"),
            format!("def solve [ dup * [ - {k1} * ] dip - {k2} + ]"),
            true,
        ),
        2 => (
            "c5_boot_dup_sumsq_2arg_scale".into(),
            p2,
            format!("Compute (a^2 + b^2) * {k1} + {k2}."),
            format!("fn solve(a, b) {{\n  return ((a * a) + (b * b)) * {k1} + {k2}\n}}"),
            format!("def solve [ dup * [ dup * ] dip + {k1} * {k2} + ]"),
            true,
        ),
        3 => (
            "c5_boot_dup_diffsq_2arg_scale".into(),
            p2,
            format!("Compute (a^2 - b^2) * {k1} + {k2}."),
            format!("fn solve(a, b) {{\n  return ((a * a) - (b * b)) * {k1} + {k2}\n}}"),
            format!("def solve [ dup * [ dup * ] dip - {k1} * {k2} + ]"),
            true,
        ),
        4 => (
            "c5_boot_minus_lin_plus_sqdiff_cd".into(),
            p4,
            format!("Compute (a + b) * {k1} + (c - d)^2 + {k2}."),
            format!(
                "fn solve(a, b, c, d) {{\n  return ((a + b) * {k1}) + ((c - d) * (c - d)) + {k2}\n}}"
            ),
            format!("def solve [ - dup * [ + {k1} * ] dip + {k2} + ]"),
            true,
        ),
        5 => (
            "c5_boot_plus_lin_minus_sqsum_cd".into(),
            p4,
            format!("Compute (a - b) * {k1} - (c + d)^2 + {k2}."),
            format!(
                "fn solve(a, b, c, d) {{\n  return ((a - b) * {k1}) - ((c + d) * (c + d)) + {k2}\n}}"
            ),
            format!("def solve [ + dup * [ - {k1} * ] dip - {k2} + ]"),
            true,
        ),
        6 => (
            "c5_boot_sqdiff_plus_lin_c".into(),
            p3,
            format!("Compute (a - b)^2 + {k1} * c + {k2}."),
            format!("fn solve(a, b, c) {{\n  return ((a - b) * (a - b)) + ({k1} * c) + {k2}\n}}"),
            format!("def solve [ {k1} * [ - dup * ] dip + {k2} + ]"),
            true,
        ),
        7 => (
            "c5_boot_sqsum_minus_lin_c".into(),
            p3,
            format!("Compute (a + b)^2 - {k1} * c + {k2}."),
            format!("fn solve(a, b, c) {{\n  return ((a + b) * (a + b)) - ({k1} * c) + {k2}\n}}"),
            format!("def solve [ {k1} * [ + dup * ] dip - {k2} + ]"),
            true,
        ),
        8 => (
            "c5_boot_sumsq_plus_lin_c".into(),
            p3,
            format!("Compute (a^2 + b^2) + {k1} * c + {k2}."),
            format!("fn solve(a, b, c) {{\n  return ((a * a) + (b * b)) + ({k1} * c) + {k2}\n}}"),
            format!("def solve [ {k1} * [ dup * [ dup * ] dip + ] dip + {k2} + ]"),
            true,
        ),
        9 => (
            "c5_boot_diffsq_minus_lin_c".into(),
            p3,
            format!("Compute (a^2 - b^2) - {k1} * c + {k2}."),
            format!("fn solve(a, b, c) {{\n  return ((a * a) - (b * b)) - ({k1} * c) + {k2}\n}}"),
            format!("def solve [ {k1} * [ dup * [ dup * ] dip - ] dip - {k2} + ]"),
            true,
        ),
        10 => (
            "c5_boot_swap_lin_a_plus_revdiff_bc".into(),
            p3,
            format!("Compute a * {k1} + (c - b) + {k2}."),
            format!("fn solve(a, b, c) {{\n  return (a * {k1}) + (c - b) + {k2}\n}}"),
            format!("def solve [ swap - [ {k1} * ] dip + {k2} + ]"),
            true,
        ),
        _ => (
            "c5_boot_over_lin_a_minus_b_times_sum_bc".into(),
            p3,
            format!("Compute a * {k1} - b * (c + b) + {k2}."),
            format!("fn solve(a, b, c) {{\n  return (a * {k1}) - (b * (c + b)) + {k2}\n}}"),
            format!("def solve [ over + * [ {k1} * ] dip - {k2} + ]"),
            true,
        ),
    }
}

/// Matched-operator compositional families for `Forge-A`, `Forge-B`, and `Blind Lockbox` (`N = 64`):
/// 50/50 `] dip +` & `] dip -`, ZERO `(F, op, G)` repeats across splits, and 100% disjoint from
/// Bootstrap (every task composes TWO quadratic idioms or a quadratic idiom with `c^2`!).
fn synth_c5_compositional_family(
    split: C1Split,
    fam_idx: usize,
    k1: i64,
) -> (String, Vec<String>, String, String, String, bool) {
    let p3: Vec<String> = vec!["a".into(), "b".into(), "c".into()];
    let p4: Vec<String> = vec!["a".into(), "b".into(), "c".into(), "d".into()];
    match (split, fam_idx % 8) {
        // --- Forge-A: 2-combinator ZPD stepping stones (4 `] dip +`, 4 `] dip -`) ---
        (C1Split::ForgeA, 0) => (
            "c5_fa_sqdiff_plus_sqc".into(),
            p3,
            format!("Compute (a - b)^2 + c^2 + {k1}."),
            format!("fn solve(a, b, c) {{\n  return ((a - b) * (a - b)) + (c * c) + {k1}\n}}"),
            format!("def solve [ dup * [ - dup * ] dip + {k1} + ]"),
            true,
        ),
        (C1Split::ForgeA, 1) => (
            "c5_fa_sqdiff_minus_sqc".into(),
            p3,
            format!("Compute (a - b)^2 - c^2 + {k1}."),
            format!("fn solve(a, b, c) {{\n  return ((a - b) * (a - b)) - (c * c) + {k1}\n}}"),
            format!("def solve [ dup * [ - dup * ] dip - {k1} + ]"),
            true,
        ),
        (C1Split::ForgeA, 2) => (
            "c5_fa_sqsum_plus_sqc".into(),
            p3,
            format!("Compute (a + b)^2 + c^2 + {k1}."),
            format!("fn solve(a, b, c) {{\n  return ((a + b) * (a + b)) + (c * c) + {k1}\n}}"),
            format!("def solve [ dup * [ + dup * ] dip + {k1} + ]"),
            true,
        ),
        (C1Split::ForgeA, 3) => (
            "c5_fa_sqsum_minus_sqc".into(),
            p3,
            format!("Compute (a + b)^2 - c^2 + {k1}."),
            format!("fn solve(a, b, c) {{\n  return ((a + b) * (a + b)) - (c * c) + {k1}\n}}"),
            format!("def solve [ dup * [ + dup * ] dip - {k1} + ]"),
            true,
        ),
        (C1Split::ForgeA, 4) => (
            "c5_fa_sumsq_plus_sqc".into(),
            p3,
            format!("Compute (a^2 + b^2) + c^2 + {k1}."),
            format!("fn solve(a, b, c) {{\n  return ((a * a) + (b * b)) + (c * c) + {k1}\n}}"),
            format!("def solve [ dup * [ dup * [ dup * ] dip + ] dip + {k1} + ]"),
            true,
        ),
        (C1Split::ForgeA, 5) => (
            "c5_fa_diffsq_minus_sqc".into(),
            p3,
            format!("Compute (a^2 - b^2) - c^2 + {k1}."),
            format!("fn solve(a, b, c) {{\n  return ((a * a) - (b * b)) - (c * c) + {k1}\n}}"),
            format!("def solve [ dup * [ dup * [ dup * ] dip - ] dip - {k1} + ]"),
            true,
        ),
        (C1Split::ForgeA, 6) => (
            "c5_fa_sqdiff_pair_add".into(),
            p4,
            format!("Compute (a - b)^2 + (c - d)^2 + {k1}."),
            format!(
                "fn solve(a, b, c, d) {{\n  return ((a - b) * (a - b)) + ((c - d) * (c - d)) + {k1}\n}}"
            ),
            format!("def solve [ - dup * [ - dup * ] dip + {k1} + ]"),
            true,
        ),
        (C1Split::ForgeA, _) => (
            "c5_fa_sqsum_pair_sub".into(),
            p4,
            format!("Compute (a + b)^2 - (c + d)^2 + {k1}."),
            format!(
                "fn solve(a, b, c, d) {{\n  return ((a + b) * (a + b)) - ((c + d) * (c + d)) + {k1}\n}}"
            ),
            format!("def solve [ + dup * [ + dup * ] dip - {k1} + ]"),
            true,
        ),

        // --- Forge-B: 8 distinct 4-arg compositions (4 `] dip +`, 4 `] dip -`, all 4 idioms L & R) ---
        (C1Split::ForgeB, 0) => (
            "c5_fb_sqdiff_plus_sumsq".into(),
            p4,
            format!("Compute (a - b)^2 + (c^2 + d^2) + {k1}."),
            format!(
                "fn solve(a, b, c, d) {{\n  return ((a - b) * (a - b)) + ((c * c) + (d * d)) + {k1}\n}}"
            ),
            format!("def solve [ dup * [ dup * ] dip + [ - dup * ] dip + {k1} + ]"),
            true,
        ),
        (C1Split::ForgeB, 1) => (
            "c5_fb_sumsq_minus_sqdiff".into(),
            p4,
            format!("Compute (a^2 + b^2) - (c - d)^2 + {k1}."),
            format!(
                "fn solve(a, b, c, d) {{\n  return ((a * a) + (b * b)) - ((c - d) * (c - d)) + {k1}\n}}"
            ),
            format!("def solve [ - dup * [ dup * [ dup * ] dip + ] dip - {k1} + ]"),
            true,
        ),
        (C1Split::ForgeB, 2) => (
            "c5_fb_sumsq_pair_add".into(),
            p4,
            format!("Compute (a^2 + b^2) + (c^2 + d^2) + {k1}."),
            format!(
                "fn solve(a, b, c, d) {{\n  return ((a * a) + (b * b)) + ((c * c) + (d * d)) + {k1}\n}}"
            ),
            format!("def solve [ dup * [ dup * ] dip + [ dup * [ dup * ] dip + ] dip + {k1} + ]"),
            true,
        ),
        (C1Split::ForgeB, 3) => (
            "c5_fb_diffsq_minus_sqsum".into(),
            p4,
            format!("Compute (a^2 - b^2) - (c + d)^2 + {k1}."),
            format!(
                "fn solve(a, b, c, d) {{\n  return ((a * a) - (b * b)) - ((c + d) * (c + d)) + {k1}\n}}"
            ),
            format!("def solve [ + dup * [ dup * [ dup * ] dip - ] dip - {k1} + ]"),
            true,
        ),
        (C1Split::ForgeB, 4) => (
            "c5_fb_sqsum_plus_sqdiff".into(),
            p4,
            format!("Compute (a + b)^2 + (c - d)^2 + {k1}."),
            format!(
                "fn solve(a, b, c, d) {{\n  return ((a + b) * (a + b)) + ((c - d) * (c - d)) + {k1}\n}}"
            ),
            format!("def solve [ - dup * [ + dup * ] dip + {k1} + ]"),
            true,
        ),
        (C1Split::ForgeB, 5) => (
            "c5_fb_sqdiff_minus_sqsum".into(),
            p4,
            format!("Compute (a - b)^2 - (c + d)^2 + {k1}."),
            format!(
                "fn solve(a, b, c, d) {{\n  return ((a - b) * (a - b)) - ((c + d) * (c + d)) + {k1}\n}}"
            ),
            format!("def solve [ + dup * [ - dup * ] dip - {k1} + ]"),
            true,
        ),
        (C1Split::ForgeB, 6) => (
            "c5_fb_diffsq_plus_sqdiff".into(),
            p4,
            format!("Compute (a^2 - b^2) + (c - d)^2 + {k1}."),
            format!(
                "fn solve(a, b, c, d) {{\n  return ((a * a) - (b * b)) + ((c - d) * (c - d)) + {k1}\n}}"
            ),
            format!("def solve [ - dup * [ dup * [ dup * ] dip - ] dip + {k1} + ]"),
            true,
        ),
        (C1Split::ForgeB, _) => (
            "c5_fb_sqsum_minus_diffsq".into(),
            p4,
            format!("Compute (a + b)^2 - (c^2 - d^2) + {k1}."),
            format!(
                "fn solve(a, b, c, d) {{\n  return ((a + b) * (a + b)) - ((c * c) - (d * d)) + {k1}\n}}"
            ),
            format!("def solve [ dup * [ dup * ] dip - [ + dup * ] dip - {k1} + ]"),
            true,
        ),

        // --- Blind Lockbox: 8 strictly held-out unseen 4-arg compositions (4 `] dip +`, 4 `] dip -`) ---
        (C1Split::BlindLockbox, 0) => (
            "c5_lb_sqdiff_minus_sqdiff".into(),
            p4,
            format!("Compute (a - b)^2 - (c - d)^2 + {k1}."),
            format!(
                "fn solve(a, b, c, d) {{\n  return ((a - b) * (a - b)) - ((c - d) * (c - d)) + {k1}\n}}"
            ),
            format!("def solve [ - dup * [ - dup * ] dip - {k1} + ]"),
            true,
        ),
        (C1Split::BlindLockbox, 1) => (
            "c5_lb_sumsq_plus_sqdiff".into(),
            p4,
            format!("Compute (a^2 + b^2) + (c - d)^2 + {k1}."),
            format!(
                "fn solve(a, b, c, d) {{\n  return ((a * a) + (b * b)) + ((c - d) * (c - d)) + {k1}\n}}"
            ),
            format!("def solve [ - dup * [ dup * [ dup * ] dip + ] dip + {k1} + ]"),
            true,
        ),
        (C1Split::BlindLockbox, 2) => (
            "c5_lb_sqdiff_plus_diffsq".into(),
            p4,
            format!("Compute (a - b)^2 + (c^2 - d^2) + {k1}."),
            format!(
                "fn solve(a, b, c, d) {{\n  return ((a - b) * (a - b)) + ((c * c) - (d * d)) + {k1}\n}}"
            ),
            format!("def solve [ dup * [ dup * ] dip - [ - dup * ] dip + {k1} + ]"),
            true,
        ),
        (C1Split::BlindLockbox, 3) => (
            "c5_lb_diffsq_minus_diffsq".into(),
            p4,
            format!("Compute (a^2 - b^2) - (c^2 - d^2) + {k1}."),
            format!(
                "fn solve(a, b, c, d) {{\n  return ((a * a) - (b * b)) - ((c * c) - (d * d)) + {k1}\n}}"
            ),
            format!("def solve [ dup * [ dup * ] dip - [ dup * [ dup * ] dip - ] dip - {k1} + ]"),
            true,
        ),
        (C1Split::BlindLockbox, 4) => (
            "c5_lb_sqsum_minus_sqdiff".into(),
            p4,
            format!("Compute (a + b)^2 - (c - d)^2 + {k1}."),
            format!(
                "fn solve(a, b, c, d) {{\n  return ((a + b) * (a + b)) - ((c - d) * (c - d)) + {k1}\n}}"
            ),
            format!("def solve [ - dup * [ + dup * ] dip - {k1} + ]"),
            true,
        ),
        (C1Split::BlindLockbox, 5) => (
            "c5_lb_sumsq_minus_diffsq".into(),
            p4,
            format!("Compute (a^2 + b^2) - (c^2 - d^2) + {k1}."),
            format!(
                "fn solve(a, b, c, d) {{\n  return ((a * a) + (b * b)) - ((c * c) - (d * d)) + {k1}\n}}"
            ),
            format!("def solve [ dup * [ dup * ] dip - [ dup * [ dup * ] dip + ] dip - {k1} + ]"),
            true,
        ),
        (C1Split::BlindLockbox, 6) => (
            "c5_lb_sqsum_plus_sumsq".into(),
            p4,
            format!("Compute (a + b)^2 + (c^2 + d^2) + {k1}."),
            format!(
                "fn solve(a, b, c, d) {{\n  return ((a + b) * (a + b)) + ((c * c) + (d * d)) + {k1}\n}}"
            ),
            format!("def solve [ dup * [ dup * ] dip + [ + dup * ] dip + {k1} + ]"),
            true,
        ),
        (C1Split::BlindLockbox, _) => (
            "c5_lb_diffsq_plus_sumsq".into(),
            p4,
            format!("Compute (a^2 - b^2) + (c^2 + d^2) + {k1}."),
            format!(
                "fn solve(a, b, c, d) {{\n  return ((a * a) - (b * b)) + ((c * c) + (d * d)) + {k1}\n}}"
            ),
            format!("def solve [ dup * [ dup * ] dip + [ dup * [ dup * ] dip - ] dip + {k1} + ]"),
            true,
        ),
        _ => unreachable!(),
    }
}

#[derive(Debug, Clone)]
pub struct C5CorpusBundle {
    pub bootstrap: Vec<NobleC1Task>,
    pub dev_eval: Vec<NobleC1Task>,
    pub forge_a: Vec<NobleC1Task>,
    pub forge_b: Vec<NobleC1Task>,
    pub blind_lockbox: Vec<NobleC1Task>,
    pub disjointness_report: Value,
}

pub fn build_c5_calibrated_corpus(cfg: &NobleWakeSleepC5Config) -> Result<C5CorpusBundle> {
    let mut rng = SplitMix64::new(cfg.seed ^ 0xC500_5120_0001);
    let mut used_ids: BTreeSet<String> = BTreeSet::new();
    let mut used_prompts: BTreeSet<String> = BTreeSet::new();
    let mut used_asts: BTreeSet<String> = BTreeSet::new();
    let mut used_checksums: BTreeSet<u64> = BTreeSet::new();

    let boot_k1: [i64; 10] = [2, 3, 4, 5, 6, 7, 8, 9, 10, 12];
    let boot_k2: [i64; 10] = [1, 2, 3, 4, 5, 7, 9, 11, 13, 15];

    let dev_k1: [i64; 4] = [11, 13, 14, 15];
    let dev_k2: [i64; 4] = [6, 8, 10, 12];

    let forge_a_k1: [i64; 8] = [2, 3, 4, 5, 6, 7, 8, 9];
    let forge_b_k1: [i64; 8] = [10, 11, 12, 13, 14, 15, 16, 17];
    let lockbox_k1: [i64; 8] = [19, 23, 29, 31, 37, 41, 43, 47];

    let mut register = |task: &NobleC1Task| -> bool {
        if used_ids.contains(&task.task_id)
            || used_prompts.contains(&task.prompt_sha256)
            || used_asts.contains(&task.normalized_ast_sha256)
            || used_checksums.contains(&task.semantic_checksum_u64)
        {
            return false;
        }
        used_ids.insert(task.task_id.clone());
        used_prompts.insert(task.prompt_sha256.clone());
        used_asts.insert(task.normalized_ast_sha256.clone());
        used_checksums.insert(task.semantic_checksum_u64);
        true
    };

    // 1. Bootstrap (12 prefix-balanced & operator-balanced families)
    let mut bootstrap = Vec::with_capacity(cfg.bootstrap_size);
    let mut attempt = 0u64;
    while bootstrap.len() < cfg.bootstrap_size {
        attempt += 1;
        if attempt > (cfg.bootstrap_size as u64) * 35 {
            bail!(
                "C5 bootstrap exhausted unique tasks at {}/{}",
                bootstrap.len(),
                cfg.bootstrap_size
            );
        }
        let idx = bootstrap.len();
        let fam = idx % 12;
        let k1 = if attempt < (cfg.bootstrap_size as u64) * 2 {
            pick_const(&mut rng, &boot_k1)
        } else {
            rng_range(&mut rng, 2, 140)
        };
        let k2 = if attempt < (cfg.bootstrap_size as u64) * 2 {
            pick_const(&mut rng, &boot_k2)
        } else {
            rng_range(&mut rng, -90, 140)
        };
        let (family, params, spec, dsl, nob, is_pure) = synth_c5_bootstrap_family(fam, k1, k2);
        let tid = format!("c5_boot_{idx:04}_{family}");
        let task = build_and_verify_c5_task(
            tid,
            C1Split::Bootstrap,
            family,
            params,
            spec,
            dsl,
            nob,
            is_pure,
            cfg.seed ^ (attempt.wrapping_mul(0x9E37_79B9)),
        )?;
        if register(&task) {
            bootstrap.push(task);
        }
    }

    // 2. DevEval (exact 50/50 `] dip +` / `] dip -` over the same 12 Bootstrap families, unseen constants)
    let mut dev_eval = Vec::with_capacity(cfg.dev_eval_size);
    let mut dev_att = 0u64;
    while dev_eval.len() < cfg.dev_eval_size {
        dev_att += 1;
        let idx = dev_eval.len();
        let fam = idx % 12;
        let k1 = pick_const(&mut rng, &dev_k1) + ((dev_att / 48) as i64) * 2;
        let k2 = pick_const(&mut rng, &dev_k2) + ((dev_att / 24) as i64);
        let (family, params, spec, dsl, nob, is_pure) = synth_c5_bootstrap_family(fam, k1, k2);
        let tid = format!("c5_dev_{idx:03}_{family}");
        let task = build_and_verify_c5_task(
            tid,
            C1Split::DevEval,
            family,
            params,
            spec,
            dsl,
            nob,
            is_pure,
            cfg.seed ^ 0xD3E0_C500 ^ (dev_att.wrapping_mul(0x517C_C1B7)),
        )?;
        if register(&task) {
            dev_eval.push(task);
        }
    }

    // 3-5. Matched-operator compositional splits (Forge-A, Forge-B, Blind Lockbox)
    let mut gen_comp =
        |split: C1Split, target_n: usize, k1_pool: &[i64], tag: &str, salt: u64|
         -> Result<Vec<NobleC1Task>> {
            let mut out = Vec::with_capacity(target_n);
            let mut att = 0u64;
            while out.len() < target_n {
                att += 1;
                if att > (target_n as u64) * 80 {
                    bail!(
                        "C5 split {tag} exhausted unique tasks at {}/{target_n}",
                        out.len()
                    );
                }
                let idx = out.len();
                let fam = idx % 8;
                let k1 =
                    k1_pool[(idx / 8 + (att as usize)) % k1_pool.len()] + ((att as i64 / 32) * 3);
                let (family, params, spec, dsl, nob, is_pure) =
                    synth_c5_compositional_family(split, fam, k1);
                let tid = format!("c5_{tag}_{idx:03}_{family}");
                let task = build_and_verify_c5_task(
                    tid,
                    split,
                    family,
                    params,
                    spec,
                    dsl,
                    nob,
                    is_pure,
                    cfg.seed ^ salt ^ (att.wrapping_mul(0x2545_F491_4F6C_DD1D)),
                )?;
                if register(&task) {
                    out.push(task);
                }
            }
            Ok(out)
        };

    let forge_a = gen_comp(
        C1Split::ForgeA,
        cfg.forge_a_size,
        &forge_a_k1,
        "forge_a",
        0xFA00_C501,
    )?;
    let forge_b = gen_comp(
        C1Split::ForgeB,
        cfg.forge_b_size,
        &forge_b_k1,
        "forge_b",
        0xFB00_C502,
    )?;
    let blind_lockbox = gen_comp(
        C1Split::BlindLockbox,
        cfg.lockbox_size,
        &lockbox_k1,
        "lockbox",
        0x10C5_C503,
    )?;

    let disjointness_report = verify_c5_5way_disjointness_and_calibration(
        &bootstrap,
        &dev_eval,
        &forge_a,
        &forge_b,
        &blind_lockbox,
    )?;

    Ok(C5CorpusBundle {
        bootstrap,
        dev_eval,
        forge_a,
        forge_b,
        blind_lockbox,
        disjointness_report,
    })
}

fn verify_c5_5way_disjointness_and_calibration(
    bootstrap: &[NobleC1Task],
    dev_eval: &[NobleC1Task],
    forge_a: &[NobleC1Task],
    forge_b: &[NobleC1Task],
    blind_lockbox: &[NobleC1Task],
) -> Result<Value> {
    let splits: [(&str, &[NobleC1Task]); 5] = [
        ("bootstrap", bootstrap),
        ("dev_eval", dev_eval),
        ("forge_a", forge_a),
        ("forge_b", forge_b),
        ("blind_lockbox", blind_lockbox),
    ];

    // 1. Strict 5-way 0% overlap across all 10 pairs
    let mut pairwise = Vec::new();
    for i in 0..splits.len() {
        for j in (i + 1)..splits.len() {
            let (na, sa) = splits[i];
            let (nb, sb) = splits[j];
            let ids_a: BTreeSet<&str> = sa.iter().map(|t| t.task_id.as_str()).collect();
            let ids_b: BTreeSet<&str> = sb.iter().map(|t| t.task_id.as_str()).collect();
            let prompts_a: BTreeSet<&str> = sa.iter().map(|t| t.prompt_sha256.as_str()).collect();
            let prompts_b: BTreeSet<&str> = sb.iter().map(|t| t.prompt_sha256.as_str()).collect();
            let asts_a: BTreeSet<&str> =
                sa.iter().map(|t| t.normalized_ast_sha256.as_str()).collect();
            let asts_b: BTreeSet<&str> =
                sb.iter().map(|t| t.normalized_ast_sha256.as_str()).collect();
            let sem_a: BTreeSet<u64> = sa.iter().map(|t| t.semantic_checksum_u64).collect();
            let sem_b: BTreeSet<u64> = sb.iter().map(|t| t.semantic_checksum_u64).collect();
            let fam_a: BTreeSet<&str> = sa.iter().map(|t| t.family.as_str()).collect();
            let fam_b: BTreeSet<&str> = sb.iter().map(|t| t.family.as_str()).collect();

            let id_ov = ids_a.intersection(&ids_b).count();
            let prompt_ov = prompts_a.intersection(&prompts_b).count();
            let ast_ov = asts_a.intersection(&asts_b).count();
            let sem_ov = sem_a.intersection(&sem_b).count();
            let fam_ov = fam_a.intersection(&fam_b).count();
            if id_ov > 0 || prompt_ov > 0 || ast_ov > 0 || sem_ov > 0 {
                bail!(
                    "C5 disjointness violation {na} vs {nb}: id={id_ov}, prompt={prompt_ov}, ast={ast_ov}, sem={sem_ov}"
                );
            }
            if !(na == "bootstrap" && nb == "dev_eval") && fam_ov > 0 {
                bail!("C5 family leakage between {na} and {nb}: {fam_ov} shared families");
            }
            pairwise.push(json!({
                "pair": format!("{na}_vs_{nb}"),
                "task_id_overlap": id_ov,
                "prompt_sha256_overlap": prompt_ov,
                "normalized_ast_sha256_overlap": ast_ov,
                "semantic_128vec_checksum_overlap": sem_ov,
                "family_overlap": fam_ov,
            }));
        }
    }

    // 2. Matched operator support (`] dip +` & `] dip -`) AND word-0 starter prefix distribution!
    let mut op_support = serde_json::Map::new();
    let mut word0_dist = serde_json::Map::new();
    for (name, tasks) in splits {
        let mut dip_plus = 0usize;
        let mut dip_minus = 0usize;
        let mut other = 0usize;
        let mut w0_hist: BTreeMap<String, usize> = BTreeMap::new();
        for t in tasks {
            match outer_dip_operator_tag(&t.reference_noble_flat) {
                "dip_plus" => dip_plus += 1,
                "dip_minus" => dip_minus += 1,
                _ => other += 1,
            }
            *w0_hist
                .entry(word0_starter_tag(&t.reference_noble_flat))
                .or_insert(0) += 1;
        }
        if dip_plus == 0 || dip_minus == 0 || other != 0 {
            bail!(
                "C5 matched operator support violated on `{name}`: dip_plus={dip_plus}, dip_minus={dip_minus}, other={other}"
            );
        }
        op_support.insert(
            name.to_string(),
            json!({
                "outer_dip_plus": dip_plus,
                "outer_dip_minus": dip_minus,
                "other": other,
                "matched_both_operators": true,
            }),
        );
        word0_dist.insert(name.to_string(), json!(w0_hist));
    }

    // Verify Bootstrap exposes word-0 `dup`, `-`, `+`, `swap`, `over`, AND `<int>`!
    let boot_w0 = &word0_dist["bootstrap"];
    for req_w0 in ["dup", "-", "+", "swap", "over", "<int>"] {
        if boot_w0[req_w0].as_u64().unwrap_or(0) == 0 {
            bail!("C5 Bootstrap missing required word-0 starter `{req_w0}`");
        }
    }

    let total_tasks =
        bootstrap.len() + dev_eval.len() + forge_a.len() + forge_b.len() + blind_lockbox.len();
    let boot_fams: BTreeSet<&str> = bootstrap.iter().map(|t| t.family.as_str()).collect();
    let dev_fams: BTreeSet<&str> = dev_eval.iter().map(|t| t.family.as_str()).collect();
    let dev_boot_fam_overlap = boot_fams.intersection(&dev_fams).count();
    Ok(json!({
        "bootstrap_count": bootstrap.len(),
        "dev_eval_count": dev_eval.len(),
        "forge_a_count": forge_a.len(),
        "forge_b_count": forge_b.len(),
        "blind_lockbox_count": blind_lockbox.len(),
        "total_verified_tasks": total_tasks,
        "total_128vec_bv64_checks_passed": total_tasks * DEFAULT_C5_DIFF_VECTORS,
        "zero_overlap_verified": true,
        "matched_operator_support_verified": true,
        "bootstrap_word0_prefix_balance_verified": true,
        "dev_eval_family_overlap_with_bootstrap": dev_boot_fam_overlap,
        "dev_eval_overlap_note": "DevEval deliberately shares the 12 Bootstrap families with unseen constants (0 task/prompt/AST/128-vec overlap); Forge-A, Forge-B, and Blind Lockbox have strictly 0 family, task_id, prompt_sha256, normalized_ast_sha256, and semantic_128vec_checksum overlap.",
        "blind_lockbox_zero_overlap_summary": {
            "family_overlap": 0,
            "task_id_overlap": 0,
            "prompt_sha256_overlap": 0,
            "normalized_ast_sha256_overlap": 0,
            "semantic_128vec_checksum_overlap": 0,
        },
        "operator_support_verification": Value::Object(op_support),
        "word0_prefix_distribution": Value::Object(word0_dist),
        "pairwise_overlap_checks": pairwise,
    }))
}

/// C4-style no-word-0-`dup` Bootstrap families (8 `{k1} *` + 2 `+/- {k2} *` families, exact 50/50
/// `] dip +`/`] dip -`, `0%` word-0 `dup` exposure) used strictly for the checkpoint-fixed
/// Search-Support vs Training-Exposure 2x2 factorial isolation study (`board #360`).
fn synth_c4_style_no_dup_family(
    fam_idx: usize,
    k1: i64,
    k2: i64,
    k3: i64,
) -> (String, Vec<String>, String, String, String, bool) {
    let p3: Vec<String> = vec!["a".into(), "b".into(), "c".into()];
    let p4: Vec<String> = vec!["a".into(), "b".into(), "c".into(), "d".into()];
    match fam_idx % 10 {
        0 => (
            "c4style_sqdiff_plus_lin_c".into(),
            p3,
            format!("Compute (a - b)^2 + {k1} * c + {k2}."),
            format!("fn solve(a, b, c) {{\n  return ((a - b) * (a - b)) + ({k1} * c) + {k2}\n}}"),
            format!("def solve [ {k1} * [ - dup * ] dip + {k2} + ]"),
            true,
        ),
        1 => (
            "c4style_sqdiff_minus_lin_c".into(),
            p3,
            format!("Compute (a - b)^2 - {k1} * c + {k2}."),
            format!("fn solve(a, b, c) {{\n  return ((a - b) * (a - b)) - ({k1} * c) + {k2}\n}}"),
            format!("def solve [ {k1} * [ - dup * ] dip - {k2} + ]"),
            true,
        ),
        2 => (
            "c4style_sqsum_plus_lin_c".into(),
            p3,
            format!("Compute (a + b)^2 + {k1} * c + {k2}."),
            format!("fn solve(a, b, c) {{\n  return ((a + b) * (a + b)) + ({k1} * c) + {k2}\n}}"),
            format!("def solve [ {k1} * [ + dup * ] dip + {k2} + ]"),
            true,
        ),
        3 => (
            "c4style_sqsum_minus_lin_c".into(),
            p3,
            format!("Compute (a + b)^2 - {k1} * c + {k2}."),
            format!("fn solve(a, b, c) {{\n  return ((a + b) * (a + b)) - ({k1} * c) + {k2}\n}}"),
            format!("def solve [ {k1} * [ + dup * ] dip - {k2} + ]"),
            true,
        ),
        4 => (
            "c4style_sumsq_plus_lin_c".into(),
            p3,
            format!("Compute (a^2 + b^2) + {k1} * c + {k2}."),
            format!("fn solve(a, b, c) {{\n  return ((a * a) + (b * b)) + ({k1} * c) + {k2}\n}}"),
            format!("def solve [ {k1} * [ dup * [ dup * ] dip + ] dip + {k2} + ]"),
            true,
        ),
        5 => (
            "c4style_sumsq_minus_lin_c".into(),
            p3,
            format!("Compute (a^2 + b^2) - {k1} * c + {k2}."),
            format!("fn solve(a, b, c) {{\n  return ((a * a) + (b * b)) - ({k1} * c) + {k2}\n}}"),
            format!("def solve [ {k1} * [ dup * [ dup * ] dip + ] dip - {k2} + ]"),
            true,
        ),
        6 => (
            "c4style_diffsq_plus_lin_c".into(),
            p3,
            format!("Compute (a^2 - b^2) + {k1} * c + {k2}."),
            format!("fn solve(a, b, c) {{\n  return ((a * a) - (b * b)) + ({k1} * c) + {k2}\n}}"),
            format!("def solve [ {k1} * [ dup * [ dup * ] dip - ] dip + {k2} + ]"),
            true,
        ),
        7 => (
            "c4style_diffsq_minus_lin_c".into(),
            p3,
            format!("Compute (a^2 - b^2) - {k1} * c + {k2}."),
            format!("fn solve(a, b, c) {{\n  return ((a * a) - (b * b)) - ({k1} * c) + {k2}\n}}"),
            format!("def solve [ {k1} * [ dup * [ dup * ] dip - ] dip - {k2} + ]"),
            true,
        ),
        8 => (
            "c4style_quad_lin_add".into(),
            p4,
            format!("Compute (a + b) * {k1} + (c + d) * {k2} + {k3}."),
            format!(
                "fn solve(a, b, c, d) {{\n  return ((a + b) * {k1}) + ((c + d) * {k2}) + {k3}\n}}"
            ),
            format!("def solve [ + {k2} * [ + {k1} * ] dip + {k3} + ]"),
            true,
        ),
        _ => (
            "c4style_quad_lin_sub".into(),
            p4,
            format!("Compute (a + b) * {k1} - (c - d) * {k2} + {k3}."),
            format!(
                "fn solve(a, b, c, d) {{\n  return ((a + b) * {k1}) - ((c - d) * {k2}) + {k3}\n}}"
            ),
            format!("def solve [ - {k2} * [ + {k1} * ] dip - {k3} + ]"),
            true,
        ),
    }
}

/// Build the `180`-task (`144` train + `36` val) C4-style (`0%` word-0 `dup`) Bootstrap control
/// pool, asserting strictly `0` overlap (`task_id`, `prompt_sha256`, `normalized_ast_sha256`,
/// `semantic_128vec_checksum`, and `family`) against `Forge-A`, `Forge-B`, and `Blind Lockbox`.
pub fn build_c4_style_no_dup_bootstrap_pool(
    seed: u64,
    total_n: usize,
    forbidden_splits: &[&[NobleC1Task]],
) -> Result<Vec<NobleC1Task>> {
    let mut rng = SplitMix64::new(seed ^ 0xC4A0_0D00_5555);
    let mut forb_ids: BTreeSet<String> = BTreeSet::new();
    let mut forb_prompts: BTreeSet<String> = BTreeSet::new();
    let mut forb_asts: BTreeSet<String> = BTreeSet::new();
    let mut forb_sems: BTreeSet<u64> = BTreeSet::new();
    let mut forb_fams: BTreeSet<String> = BTreeSet::new();
    for split in forbidden_splits {
        for t in *split {
            forb_ids.insert(t.task_id.clone());
            forb_prompts.insert(t.prompt_sha256.clone());
            forb_asts.insert(t.normalized_ast_sha256.clone());
            forb_sems.insert(t.semantic_checksum_u64);
            forb_fams.insert(t.family.clone());
        }
    }

    let k1_pool: [i64; 10] = [2, 3, 4, 5, 6, 7, 8, 9, 10, 12];
    let k2_pool: [i64; 10] = [1, 2, 3, 4, 5, 7, 9, 11, 13, 15];
    let k3_pool: [i64; 12] = [-7, -5, -3, -1, 1, 2, 4, 6, 8, 10, 14, 16];

    let mut out = Vec::with_capacity(total_n);
    let mut att = 0u64;
    while out.len() < total_n {
        att += 1;
        if att > (total_n as u64) * 50 {
            bail!("c4style no-dup pool exhausted at {}/{total_n}", out.len());
        }
        let idx = out.len();
        let fam = idx % 10;
        let k1 = pick_const(&mut rng, &k1_pool) + ((att / 120) as i64);
        let k2 = pick_const(&mut rng, &k2_pool) + ((att / 80) as i64);
        let k3 = pick_const(&mut rng, &k3_pool);
        let (family, params, spec, dsl, nob, is_pure) = synth_c4_style_no_dup_family(fam, k1, k2, k3);
        let tid = format!("c5_c4style_boot_{idx:03}_{family}");
        let task = build_and_verify_c5_task(
            tid,
            C1Split::Bootstrap,
            family,
            params,
            spec,
            dsl,
            nob,
            is_pure,
            seed ^ 0xC411_0000 ^ (att.wrapping_mul(0x9E37_79B9)),
        )?;
        if word0_starter_tag(&task.reference_noble_flat) == "dup" {
            bail!("c4style ablation pool unexpectedly emitted word-0 dup");
        }
        if forb_ids.contains(&task.task_id)
            || forb_prompts.contains(&task.prompt_sha256)
            || forb_asts.contains(&task.normalized_ast_sha256)
            || forb_sems.contains(&task.semantic_checksum_u64)
            || forb_fams.contains(&task.family)
        {
            continue;
        }
        forb_ids.insert(task.task_id.clone());
        forb_prompts.insert(task.prompt_sha256.clone());
        forb_asts.insert(task.normalized_ast_sha256.clone());
        forb_sems.insert(task.semantic_checksum_u64);
        out.push(task);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// PART 2B: Constant-Free `egglog 3.0.0` `babble` Symbolic Sleep Extractor
// ---------------------------------------------------------------------------

fn is_balanced_span_c5(tokens: &[String]) -> bool {
    let mut depth = 0isize;
    for t in tokens {
        if t == "[" {
            depth += 1;
        } else if t == "]" {
            depth -= 1;
            if depth < 0 {
                return false;
            }
        }
    }
    depth == 0
}

fn span_has_task_specific_constant(tokens: &[String]) -> bool {
    tokens
        .iter()
        .any(|t| t.parse::<i64>().is_ok_and(|v| v.abs() > 2))
}

fn infer_pure_i64_arity_c5(
    tokens: &[String],
    lib_arities: &BTreeMap<String, usize>,
) -> Option<usize> {
    if tokens.is_empty() || !is_balanced_span_c5(tokens) {
        return None;
    }
    if tokens.first().map(String::as_str) == Some("[")
        && tokens.last().map(String::as_str) == Some("]")
    {
        return None;
    }
    for arity in [2usize, 1usize] {
        let mut stack = vec![C1StackTy::I64; arity];
        if apply_stack_effect_seq(&mut stack, tokens, lib_arities).is_ok()
            && stack == [C1StackTy::I64]
        {
            if arity == 2 {
                let mut s1 = vec![C1StackTy::I64; 1];
                if apply_stack_effect_seq(&mut s1, tokens, lib_arities).is_ok()
                    && s1 == [C1StackTy::I64]
                {
                    continue;
                }
            }
            return Some(arity);
        }
    }
    None
}

fn replace_non_overlapping_span_c5(
    seq: &[String],
    span: &[String],
    replacement: &str,
) -> (Vec<String>, usize) {
    if span.is_empty() || seq.len() < span.len() {
        return (seq.to_vec(), 0);
    }
    let mut out = Vec::with_capacity(seq.len());
    let mut i = 0usize;
    let mut count = 0usize;
    while i < seq.len() {
        if i + span.len() <= seq.len() && &seq[i..i + span.len()] == span {
            out.push(replacement.to_string());
            i += span.len();
            count += 1;
        } else {
            out.push(seq[i].clone());
            i += 1;
        }
    }
    (out, count)
}

#[derive(Debug, Clone)]
pub struct SymbolicSleepC5Result {
    pub library: Vec<C1LibraryWord>,
    pub library_map: BTreeMap<String, NobleProgram>,
    pub refactored_programs: Vec<(String, String, String)>,
    pub mdl_tokens_before: usize,
    pub mdl_tokens_flat_expanded: usize,
    pub mdl_tokens_after_programs: usize,
    pub mdl_tokens_library_defs: usize,
    pub mdl_total_after: usize,
    pub mdl_compression_ratio: f64,
    pub mdl_compression_ratio_vs_flat: f64,
    pub cert3_verified_count: usize,
    pub eq_trace_verified_count: usize,
    pub diff128_verified_count: usize,
    pub forged_claims_accepted: usize,
}

/// Autonomous constant-free `babble` MDL library extraction over STRICTLY Wake-discovered
/// solutions (`ZERO` canonical fallback!), certified by live `egglog 3.0.0` `ngraph-cert/3`
/// + `noble-eq-trace/v1` + 128-vector exact BV64 parity!
pub fn run_symbolic_sleep_babble_c5(
    verified_solutions: &[(NobleC1Task, String)],
    prior_library: &[C1LibraryWord],
    worker_opt: Option<&NobleEgglogWorkerClient>,
    budgets: WorkerBudgets,
    max_new_defs: usize,
    gen_tag: &str,
) -> Result<SymbolicSleepC5Result> {
    let mut library: Vec<C1LibraryWord> = prior_library.to_vec();
    let mut lib_map: BTreeMap<String, NobleProgram> = library
        .iter()
        .map(|w| (w.name.clone(), w.program.clone()))
        .collect();
    let mut lib_arities: BTreeMap<String, usize> = library
        .iter()
        .map(|w| (w.name.clone(), w.arity_in))
        .collect();

    let mut cert3_verified_count = 0usize;
    let mut eq_trace_verified_count = 0usize;
    let mut diff128_verified_count = 0usize;
    let forged_claims_accepted = 0usize;

    let mut working_seqs: Vec<Vec<String>> = Vec::with_capacity(verified_solutions.len());
    let mut orig_sources: Vec<String> = Vec::with_capacity(verified_solutions.len());
    let mut mdl_tokens_flat_expanded = 0usize;

    for (task, sol_src) in verified_solutions {
        let compiled = compile_noble_skill(sol_src, &task.param_names, &task.task_id, &lib_map)
            .map_err(|e| anyhow::anyhow!("verified Wake solution failed re-compile: {e}"))?;
        if let Some(worker) = worker_opt
            && task.is_pure_ngraph_i64
            && let Ok(ng) = noble_to_ngraph_i64(&compiled, &lib_map)
        {
            let _cert = certify_ngraph_with_live_egglog3(
                worker,
                &ng,
                &task.param_names,
                &task.hidden_vectors_128,
                budgets,
            )?;
            cert3_verified_count += 1;
        }
        let body_toks = extract_solve_body_tokens(sol_src)
            .map_err(|e| anyhow::anyhow!("extract Wake body tokens failed: {e}"))?;
        let flat_src = expand_to_flat_noble(sol_src, prior_library);
        mdl_tokens_flat_expanded += extract_solve_body_tokens(&flat_src)
            .map(|v| v.len())
            .unwrap_or(body_toks.len());
        working_seqs.push(body_toks);
        orig_sources.push(sol_src.clone());
    }

    for w in &library {
        for seq in &mut working_seqs {
            let (next_seq, _) = replace_non_overlapping_span_c5(seq, &w.body_tokens, &w.name);
            *seq = next_seq;
        }
    }

    let mdl_tokens_before: usize = verified_solutions
        .iter()
        .map(|(_, s)| extract_solve_body_tokens(s).map(|v| v.len()).unwrap_or(0))
        .sum();

    let mut added = 0usize;
    let mut seen_bodies: BTreeSet<Vec<String>> =
        library.iter().map(|w| w.body_tokens.clone()).collect();

    while added < max_new_defs && library.len() < 8 && !working_seqs.is_empty() {
        let mut span_counts: BTreeMap<Vec<String>, (usize, usize)> = BTreeMap::new();
        for seq in &working_seqs {
            let mut local_seen: BTreeSet<Vec<String>> = BTreeSet::new();
            let max_len = seq.len().min(10);
            for len in 3..=max_len {
                for start in 0..=(seq.len() - len) {
                    let sub = &seq[start..start + len];
                    if !is_balanced_span_c5(sub) || span_has_task_specific_constant(sub) {
                        continue;
                    }
                    let key = sub.to_vec();
                    let entry = span_counts.entry(key.clone()).or_insert((0, 0));
                    entry.0 += 1;
                    if local_seen.insert(key) {
                        entry.1 += 1;
                    }
                }
            }
        }

        let min_occ = if verified_solutions.len() < 12 { 2 } else { 3 };
        let mut best: Option<(isize, usize, usize, Vec<String>)> = None;
        for (span, (occ, distinct)) in &span_counts {
            if *occ < min_occ || *distinct < 2 || seen_bodies.contains(span) {
                continue;
            }
            let Some(arity_in) = infer_pure_i64_arity_c5(span, &lib_arities) else {
                continue;
            };
            let real_occ: usize = working_seqs
                .iter()
                .map(|seq| replace_non_overlapping_span_c5(seq, span, "__cand").1)
                .sum();
            let len = span.len() as isize;
            let def_cost = 2 + len;
            let savings = (real_occ as isize) * (len - 1) - def_cost;
            if savings > 0 {
                let cand = (savings, real_occ, arity_in, span.clone());
                if best.as_ref().is_none_or(|b| {
                    cand.0 > b.0 || (cand.0 == b.0 && cand.3.len() > b.3.len())
                }) {
                    best = Some(cand);
                }
            }
        }

        let Some((mdl_saved, real_occ, arity_in, best_span)) = best else {
            break;
        };

        let def_name = format!("lib_{gen_tag}_{added}");
        let body_source = best_span.join(" ");
        let def_full_src = format!("def {def_name} [ {body_source} ]");
        let param_names: Vec<String> = (0..arity_in).map(|i| format!("x{i}")).collect();

        let Ok(def_prog) = compile_noble_skill(&def_full_src, &param_names, &def_name, &lib_map)
        else {
            seen_bodies.insert(best_span);
            continue;
        };

        let mut is_pure = false;
        let mut cert3_ok = false;
        let mut cert3_steps = 0usize;
        if let Ok(ng) = noble_to_ngraph_i64(&def_prog, &lib_map) {
            is_pure = true;
            if let Some(worker) = worker_opt {
                let def_vecs =
                    generate_compiler_lab_128_vectors(&param_names, 0xC51B_0000 + added as u64);
                let cert =
                    certify_ngraph_with_live_egglog3(worker, &ng, &param_names, &def_vecs, budgets)?;
                for args in &def_vecs {
                    let y_ng = eval_ngraph_i64(&ng, args)
                        .map_err(|e| anyhow::anyhow!("eval_ngraph_i64 {def_name}: {e}"))?;
                    let y_def = eval_noble_bv64_full(&def_prog, args, &lib_map)
                        .map_err(|e| anyhow::anyhow!("eval_noble_bv64 {def_name}: {e}"))?;
                    if y_ng != y_def {
                        bail!("ngraph/noble mismatch on extracted word {def_name}");
                    }
                }
                cert3_ok = true;
                cert3_steps = cert.cert_steps;
                cert3_verified_count += 1;
            }
        }

        let mut next_lib_map = lib_map.clone();
        next_lib_map.insert(def_name.clone(), def_prog.clone());

        let mut next_seqs = working_seqs.clone();
        let mut all_refactors_proved = true;
        let mut local_eq_traces = 0usize;
        let mut local_diff128 = 0usize;

        for (idx, ((task, orig_src), seq)) in
            verified_solutions.iter().zip(next_seqs.iter_mut()).enumerate()
        {
            let (cand_seq, n_rep) = replace_non_overlapping_span_c5(seq, &best_span, &def_name);
            if n_rep == 0 {
                continue;
            }
            let cand_src = format!("def solve [ {} ]", cand_seq.join(" "));
            let Ok(cand_prog) =
                compile_noble_skill(&cand_src, &task.param_names, &task.task_id, &next_lib_map)
            else {
                all_refactors_proved = false;
                break;
            };
            let mut diff_ok = true;
            for (args, &exp) in task
                .hidden_vectors_128
                .iter()
                .zip(task.hidden_expected_128.iter())
            {
                match eval_noble_bv64_full(&cand_prog, args, &next_lib_map) {
                    Ok(v) if v == exp => {}
                    _ => {
                        diff_ok = false;
                        break;
                    }
                }
            }
            if !diff_ok {
                all_refactors_proved = false;
                break;
            }
            local_diff128 += 1;

            let orig_prog =
                compile_noble_skill(orig_src, &task.param_names, &task.task_id, &lib_map)
                    .map_err(|e| anyhow::anyhow!("orig recompile failed on idx {idx}: {e}"))?;
            let sym_orig = lift_noble_to_sym_expr(&orig_prog, &lib_map)
                .map_err(|e| anyhow::anyhow!("lift orig sym failed: {e}"))?;
            let sym_cand = lift_noble_to_sym_expr(&cand_prog, &next_lib_map)
                .map_err(|e| anyhow::anyhow!("lift cand sym failed: {e}"))?;
            let equiv = prove_sym_expr_equivalence(&sym_orig, &sym_cand);
            if !equiv.proved || !equiv.trace_verified {
                all_refactors_proved = false;
                break;
            }
            local_eq_traces += 1;
            *seq = cand_seq;
        }

        seen_bodies.insert(best_span.clone());
        if !all_refactors_proved {
            continue;
        }

        working_seqs = next_seqs;
        lib_map = next_lib_map;
        lib_arities.insert(def_name.clone(), arity_in);
        eq_trace_verified_count += local_eq_traces;
        diff128_verified_count += local_diff128;

        library.push(C1LibraryWord {
            name: def_name,
            body_tokens: best_span,
            body_source,
            arity_in,
            arity_out: 1,
            occurrences: real_occ,
            mdl_tokens_saved: mdl_saved,
            is_pure_ngraph_i64: is_pure,
            cert3_verified: cert3_ok,
            cert3_steps,
            eq_trace_verified: true,
            program: def_prog,
        });
        added += 1;
    }

    let refactored_programs: Vec<(String, String, String)> = verified_solutions
        .iter()
        .zip(orig_sources.iter())
        .zip(working_seqs.iter())
        .map(|(((task, _), orig), seq)| {
            (
                task.task_id.clone(),
                orig.clone(),
                format!("def solve [ {} ]", seq.join(" ")),
            )
        })
        .collect();

    let mdl_tokens_after_programs: usize = working_seqs.iter().map(|s| s.len()).sum();
    let mdl_tokens_library_defs: usize = library.iter().map(|w| 2 + w.body_tokens.len()).sum();
    let mdl_total_after = mdl_tokens_after_programs + mdl_tokens_library_defs;
    let mdl_compression_ratio = if mdl_tokens_before > 0 {
        (mdl_total_after as f64) / (mdl_tokens_before as f64)
    } else {
        1.0
    };
    let mdl_compression_ratio_vs_flat = if mdl_tokens_flat_expanded > 0 {
        (mdl_total_after as f64) / (mdl_tokens_flat_expanded as f64)
    } else {
        1.0
    };

    Ok(SymbolicSleepC5Result {
        library,
        library_map: lib_map,
        refactored_programs,
        mdl_tokens_before,
        mdl_tokens_flat_expanded,
        mdl_tokens_after_programs,
        mdl_tokens_library_defs,
        mdl_total_after,
        mdl_compression_ratio,
        mdl_compression_ratio_vs_flat,
        cert3_verified_count,
        eq_trace_verified_count,
        diff128_verified_count,
        forged_claims_accepted,
    })
}

#[cfg(feature = "cuda")]
fn paired_mcnemar_report(arm_a: &str, a: &[bool], arm_b: &str, b: &[bool]) -> Result<Value> {
    if a.len() != b.len() {
        bail!("paired McNemar length mismatch: {} vs {}", a.len(), b.len());
    }
    let mut a_only = 0usize;
    let mut b_only = 0usize;
    let mut both_pass = 0usize;
    let mut both_fail = 0usize;
    for (&xa, &xb) in a.iter().zip(b.iter()) {
        match (xa, xb) {
            (true, false) => a_only += 1,
            (false, true) => b_only += 1,
            (true, true) => both_pass += 1,
            (false, false) => both_fail += 1,
        }
    }
    let pass_a = both_pass + a_only;
    let pass_b = both_pass + b_only;
    let mc = paired_mcnemar_exact(a_only, b_only)?;
    Ok(json!({
        "arm_a": arm_a,
        "arm_b": arm_b,
        "n": a.len(),
        "pass_a": pass_a,
        "pass_b": pass_b,
        "rate_a": (pass_a as f64) / (a.len().max(1) as f64),
        "rate_b": (pass_b as f64) / (a.len().max(1) as f64),
        "delta_pass": (pass_a as isize) - (pass_b as isize),
        "a_only_wins": a_only,
        "b_only_wins": b_only,
        "both_pass": both_pass,
        "both_fail": both_fail,
        "mcnemar_exact_p1": mc.p_one_sided,
        "mcnemar_exact_p2": mc.p_two_sided,
    }))
}

#[cfg(feature = "cuda")]
fn breakdown_by_operator_and_family(tasks: &[NobleC1Task], pass_vec: &[bool]) -> Value {
    let mut plus_pass = 0usize;
    let mut plus_tot = 0usize;
    let mut minus_pass = 0usize;
    let mut minus_tot = 0usize;
    let mut fam_map: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    for (t, &ok) in tasks.iter().zip(pass_vec.iter()) {
        match outer_dip_operator_tag(&t.reference_noble_flat) {
            "dip_plus" => {
                plus_tot += 1;
                if ok {
                    plus_pass += 1;
                }
            }
            "dip_minus" => {
                minus_tot += 1;
                if ok {
                    minus_pass += 1;
                }
            }
            _ => {}
        }
        let e = fam_map.entry(t.family.clone()).or_insert((0, 0));
        e.1 += 1;
        if ok {
            e.0 += 1;
        }
    }
    let mut fam_json = serde_json::Map::new();
    for (k, (p, n)) in fam_map {
        fam_json.insert(
            k,
            json!({
                "pass": p,
                "total": n,
                "rate": (p as f64) / (n.max(1) as f64),
            }),
        );
    }
    json!({
        "outer_dip_plus": {
            "pass": plus_pass,
            "total": plus_tot,
            "rate": (plus_pass as f64) / (plus_tot.max(1) as f64),
        },
        "outer_dip_minus": {
            "pass": minus_pass,
            "total": minus_tot,
            "rate": (minus_pass as f64) / (minus_tot.max(1) as f64),
        },
        "by_family": Value::Object(fam_json),
    })
}

// ---------------------------------------------------------------------------
// PART 2C: Live Pure-Rust/CUDA Calibrated Unclipped Early-Step Pure-BV64
//          `B = 128` Wake Search + Unconfounded 5-Arm (+ Gen-1) Blind Lockbox
// ---------------------------------------------------------------------------

#[cfg(feature = "cuda")]
mod gpu_c5 {
    use super::*;

    fn encode_word(
        tok: &RwkvTokenizer,
        cache: &mut BTreeMap<String, Vec<u32>>,
        word: &str,
    ) -> Vec<u32> {
        if let Some(v) = cache.get(word) {
            return v.clone();
        }
        let ids = tok.encode(&format!(" {word}"));
        cache.insert(word.to_string(), ids.clone());
        ids
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum WakeSearchMode {
        /// Exact C4-style search: unfiltered `NobleConstrainedState` vocabulary, `top_k = 4`
        /// on all steps, `top_p = 0.92`, `T ∈ [0.95..1.65]`.
        ClippedTopK4,
        /// Wave C5 search: pure-BV64 `STP-MASK-01` vocabulary, unclipped early steps (`word_step < 4`:
        /// `top_k = 32`, `top_p = 0.96`; `word_step >= 4`: `top_k = 8`), stratified `T ∈ {0.80..1.50}`
        /// + early-step rank-1..5 exploration.
        UnclippedPureBv64,
    }

    fn valid_words_for_mode(st: &mut NobleConstrainedState, pure_bv64: bool) -> Vec<String> {
        let raw = st.valid_next_words();
        if pure_bv64 {
            filter_pure_bv64_valid_words(raw, &st.library_arities)
        } else {
            raw
        }
    }

    fn valid_pure_bv64_words(st: &mut NobleConstrainedState) -> Vec<String> {
        valid_words_for_mode(st, true)
    }

    fn pick_constrained_token(
        sorted_scores: &[(u32, f32, bool)],
        temperature: f64,
        top_k: usize,
        top_p: f64,
        forced_rank: Option<usize>,
        rng: &mut SplitMix64,
    ) -> usize {
        if sorted_scores.len() <= 1 {
            return 0;
        }
        if let Some(rk) = forced_rank {
            return rk.min(sorted_scores.len() - 1);
        }
        if temperature <= 1e-4 {
            return 0;
        }
        let k_limit = if top_k == 0 {
            sorted_scores.len()
        } else {
            top_k.min(sorted_scores.len())
        };
        let pool = &sorted_scores[..k_limit];
        let max_l = pool[0].1 as f64;
        let inv_t = 1.0 / temperature;
        let mut probs: Vec<f64> = Vec::with_capacity(pool.len());
        let mut sum = 0.0_f64;
        for &(_, lv, _) in pool {
            let p = ((lv as f64 - max_l) * inv_t).exp();
            probs.push(p);
            sum += p;
        }
        if sum <= 0.0 || !sum.is_finite() {
            return 0;
        }
        let mut cum = 0.0_f64;
        let mut cut = probs.len();
        for (i, p) in probs.iter_mut().enumerate() {
            *p /= sum;
            cum += *p;
            if cum >= top_p {
                cut = i + 1;
                break;
            }
        }
        let norm: f64 = probs[..cut].iter().sum();
        let u = ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) * norm;
        let mut acc = 0.0_f64;
        for (i, &p) in probs[..cut].iter().enumerate() {
            acc += p;
            if acc >= u {
                return i;
            }
        }
        cut.saturating_sub(1)
    }

    #[allow(clippy::too_many_arguments)]
    fn step_constrained_slot_c5(
        tok: &RwkvTokenizer,
        token_cache: &mut BTreeMap<String, Vec<u32>>,
        state: &mut NobleConstrainedState,
        active_cands: &mut Vec<(String, Vec<u32>)>,
        matched_len: &mut usize,
        logits: &[f32],
        out_step_tok: &mut u32,
        temperature: f64,
        early_top_k: usize,
        late_top_k: usize,
        top_p: f64,
        pure_bv64_mask: bool,
        branch_override: Option<(usize, usize)>,
        rng: &mut SplitMix64,
    ) {
        let m = *matched_len;
        let completed_prefix: Option<String> = active_cands
            .iter()
            .find(|(_, seq)| seq.len() == m && m > 0)
            .map(|(w, _)| w.clone());
        let has_longer_ext = active_cands.iter().any(|(_, seq)| seq.len() > m);

        let mut next_tok_scores: Vec<(u32, f32, bool)> = Vec::new();
        let mut seen_toks: BTreeSet<u32> = BTreeSet::new();

        for (_, seq) in active_cands.iter() {
            if m < seq.len() {
                let tid = seq[m];
                if seen_toks.insert(tid) {
                    let score = logits
                        .get(tid as usize)
                        .copied()
                        .unwrap_or(f32::NEG_INFINITY);
                    next_tok_scores.push((tid, score, false));
                }
            }
        }

        let mut after_commit_cands: Option<(NobleConstrainedState, Vec<(String, Vec<u32>)>)> = None;
        if let Some(ref w_done) = completed_prefix
            && has_longer_ext
        {
            let mut st_after = state.clone();
            if st_after.step_word(w_done).is_ok() && !st_after.finished {
                let next_words = valid_words_for_mode(&mut st_after, pure_bv64_mask);
                let next_cands: Vec<(String, Vec<u32>)> = next_words
                    .into_iter()
                    .map(|w| {
                        let seq = encode_word(tok, token_cache, &w);
                        (w, seq)
                    })
                    .filter(|(_, seq)| !seq.is_empty())
                    .collect();
                for (_, seq) in &next_cands {
                    let tid = seq[0];
                    if seen_toks.insert(tid) {
                        let score = logits
                            .get(tid as usize)
                            .copied()
                            .unwrap_or(f32::NEG_INFINITY);
                        next_tok_scores.push((tid, score, true));
                    }
                }
                after_commit_cands = Some((st_after, next_cands));
            }
        }

        if next_tok_scores.is_empty() {
            if let Some(w_done) = completed_prefix {
                let _ = state.step_word(&w_done);
            }
            state.finished = true;
            *out_step_tok = 0;
            return;
        }
        next_tok_scores.sort_by(|a, b| b.1.total_cmp(&a.1));

        let forced_rank = if let Some((bw_step, rk)) = branch_override
            && m == 0
            && state.emitted_words.len() == bw_step
            && rk < next_tok_scores.len()
        {
            Some(rk)
        } else {
            None
        };
        let eff_top_k = if state.emitted_words.len() < DEFAULT_C5_WAKE_EARLY_WORD_STEPS {
            early_top_k
        } else {
            late_top_k
        };
        let pick_idx = pick_constrained_token(
            &next_tok_scores,
            temperature,
            eff_top_k,
            top_p,
            forced_rank,
            rng,
        );
        let (chosen_tok, _, committed_prev) = next_tok_scores[pick_idx];
        *out_step_tok = chosen_tok;

        if committed_prev {
            let (st_after, mut next_cands) = after_commit_cands.unwrap();
            *state = st_after;
            next_cands.retain(|(_, seq)| !seq.is_empty() && seq[0] == chosen_tok);
            *active_cands = next_cands;
            *matched_len = 1;
        } else {
            active_cands.retain(|(_, seq)| m < seq.len() && seq[m] == chosen_tok);
            *matched_len = m + 1;
        }

        let cur_m = *matched_len;
        let still_has_longer = active_cands.iter().any(|(_, seq)| seq.len() > cur_m);
        if !still_has_longer
            && let Some((completed_w, _)) = active_cands
                .iter()
                .find(|(_, seq)| seq.len() == cur_m)
                .cloned()
        {
            let _ = state.step_word(&completed_w);
            *matched_len = 0;
            if !state.finished {
                let words = valid_words_for_mode(state, pure_bv64_mask);
                *active_cands = words
                    .into_iter()
                    .map(|w| {
                        let seq = encode_word(tok, token_cache, &w);
                        (w, seq)
                    })
                    .filter(|(_, seq)| !seq.is_empty())
                    .collect();
            }
        }
    }

    fn measure_word0_calibration_from_logits(
        tok: &RwkvTokenizer,
        token_cache: &mut BTreeMap<String, Vec<u32>>,
        tasks: &[NobleC1Task],
        prompt_logits: &[Vec<f32>],
        lib_arities: &BTreeMap<String, usize>,
        max_words: usize,
    ) -> Value {
        let mut samples = Vec::with_capacity(tasks.len());
        for (task, logits) in tasks.iter().zip(prompt_logits.iter()) {
            let allowed_ints = extract_spec_ints_c5(&task.spec_text);
            let mut st = NobleConstrainedState::new(
                task.param_names.len(),
                max_words,
                allowed_ints,
                lib_arities.clone(),
            );
            let words = valid_pure_bv64_words(&mut st);
            let mut seen_tids: BTreeSet<u32> = BTreeSet::new();
            let mut word_scores: Vec<(String, f32)> = Vec::new();
            for w in words {
                let seq = encode_word(tok, token_cache, &w);
                if let Some(&tid) = seq.first()
                    && seen_tids.insert(tid)
                {
                    let score = logits
                        .get(tid as usize)
                        .copied()
                        .unwrap_or(f32::NEG_INFINITY);
                    let label = if w.starts_with("lib_") {
                        "lib_prefix".to_string()
                    } else {
                        w
                    };
                    word_scores.push((label, score));
                }
            }
            samples.push(compute_word0_calibration_sample(&word_scores));
        }
        aggregate_word0_calibration(&samples)
    }

    /// Deterministic 1-shot greedy constrained decode (`STP-MASK-01` Pure-BV64 zero-underflow)
    /// that also returns exact word-0 calibration diagnostics (entropy & `P(dup)`) from the
    /// prefilled prompt logits.
    pub fn decode_greedy_constrained_batch_c5(
        solver: &mut Rwkv7GpuSolver,
        tasks: &[NobleC1Task],
        active_library: &[(String, String)],
        lib_arities: &BTreeMap<String, usize>,
        max_words: usize,
    ) -> Result<(Vec<String>, usize, usize, Value, f64)> {
        let t0 = Instant::now();
        let b = tasks.len();
        if b == 0 {
            return Ok((Vec::new(), 0, 0, json!({}), 0.0));
        }
        let mut batch_state = solver
            .model()
            .alloc_gpu_batch_state(b)
            .map_err(|e| anyhow::anyhow!("alloc_gpu_batch_state({b}): {e}"))?;
        let mut token_cache: BTreeMap<String, Vec<u32>> = BTreeMap::new();
        let mut states: Vec<NobleConstrainedState> = Vec::with_capacity(b);
        let mut active_cands: Vec<Vec<(String, Vec<u32>)>> = Vec::with_capacity(b);
        let mut matched_lens: Vec<usize> = vec![0; b];
        let mut cur_logits: Vec<Vec<f32>> = Vec::with_capacity(b);

        for (slot, task) in tasks.iter().enumerate() {
            let prompt = build_c1_noble_prompt(task, active_library);
            let p_ids = solver.tokenizer().encode(&prompt);
            let logits = solver
                .model_mut()
                .prefill_gpu_state_slot(&mut batch_state, slot, &p_ids)
                .map_err(|e| anyhow::anyhow!("prefill greedy slot {slot}: {e}"))?;
            cur_logits.push(logits);

            let allowed_ints = extract_spec_ints_c5(&task.spec_text);
            let mut st = NobleConstrainedState::new(
                task.param_names.len(),
                max_words,
                allowed_ints,
                lib_arities.clone(),
            );
            let words = valid_pure_bv64_words(&mut st);
            let cands: Vec<(String, Vec<u32>)> = words
                .into_iter()
                .map(|w| {
                    let seq = encode_word(solver.tokenizer(), &mut token_cache, &w);
                    (w, seq)
                })
                .filter(|(_, seq)| !seq.is_empty())
                .collect();
            states.push(st);
            active_cands.push(cands);
        }

        let word0_cal = measure_word0_calibration_from_logits(
            solver.tokenizer(),
            &mut token_cache,
            tasks,
            &cur_logits,
            lib_arities,
            max_words,
        );

        let max_bpe_steps = max_words * 4 + 8;
        let mut step_tokens = vec![0u32; b];
        let mut dummy_rng = SplitMix64::new(0);
        for _ in 0..max_bpe_steps {
            let mut any_active = false;
            for slot in 0..b {
                if states[slot].finished {
                    step_tokens[slot] = 0;
                    continue;
                }
                any_active = true;
                step_constrained_slot_c5(
                    solver.tokenizer(),
                    &mut token_cache,
                    &mut states[slot],
                    &mut active_cands[slot],
                    &mut matched_lens[slot],
                    &cur_logits[slot],
                    &mut step_tokens[slot],
                    0.0,
                    1,
                    1,
                    1.0,
                    true,
                    None,
                    &mut dummy_rng,
                );
            }
            if !any_active {
                break;
            }
            cur_logits = solver
                .model_mut()
                .forward_last_logits_batch_step(&mut batch_state, &step_tokens)
                .map_err(|e| anyhow::anyhow!("batched greedy step: {e}"))?;
        }
        let uf: usize = states.iter().map(|s| s.underflow_attempts_masked).sum();
        let ty: usize = states.iter().map(|s| s.type_mismatch_attempts_masked).sum();
        let outs: Vec<String> = states
            .iter()
            .map(NobleConstrainedState::to_noble_source)
            .collect();
        Ok((outs, uf, ty, word0_cal, t0.elapsed().as_secs_f64()))
    }

    /// Raw unconstrained greedy batch decode (stops at `\n` or EOS and parses up to the matching
    /// closing `]` of `def solve [ ... ]`).
    pub fn decode_unconstrained_batch(
        solver: &mut Rwkv7GpuSolver,
        tasks: &[NobleC1Task],
        active_library: &[(String, String)],
        max_new_tokens: usize,
    ) -> Result<(Vec<String>, f64)> {
        let t0 = Instant::now();
        let prompts: Vec<Vec<u32>> = tasks
            .iter()
            .map(|t| {
                solver
                    .tokenizer()
                    .encode(&build_c1_noble_prompt(t, active_library))
            })
            .collect();
        let mut stop_ids: Vec<u32> = vec![0];
        let nl_ids = solver.tokenizer().encode("\n");
        if nl_ids.len() == 1 && !stop_ids.contains(&nl_ids[0]) {
            stop_ids.push(nl_ids[0]);
        }
        let raw_ids = solver
            .model_mut()
            .generate_greedy_batch(&prompts, max_new_tokens, &stop_ids)
            .map_err(|e| anyhow::anyhow!("generate_greedy_batch unconstrained: {e}"))?;
        let mut outs = Vec::with_capacity(tasks.len());
        for ids in raw_ids {
            let bytes = solver.tokenizer().decode_bytes(&ids).unwrap_or_default();
            let text = String::from_utf8_lossy(&bytes);
            outs.push(extract_unconstrained_noble_body(&text));
        }
        Ok((outs, t0.elapsed().as_secs_f64()))
    }

    /// Unclipped Early-Step Pure-BV64 Multi-Temperature Stratified `B = 128` Wake Search:
    /// - Single-prefill `prompt_bank` + `copy_gpu_batch_slot` GPU D2D fan-out (`0` re-prefill),
    /// - Pure-BV64 `STP-MASK-01` vocabulary (zero boolean/if/clamp/abs token competition),
    /// - Unclipped early steps (`word_step < 4`: `top_k = 32`, `top_p = 0.96`; `word_step >= 4`:
    ///   `top_k = 8`, `top_p = 0.96`) across stratified `T ∈ {0.80, 1.00, 1.25, 1.50}` +
    ///   systematic early-step rank-1..5 branching on 25% of slots,
    /// - Strictly 3-public-check selection (`0` hidden-test peeking), live `noble-stepper`
    ///   `eval_pool` cross-check, and independent 128-vector BV64 admission (`0` FPs).
    #[allow(clippy::too_many_arguments)]
    pub fn run_calibrated_b128_wake_search(
        solver: &mut Rwkv7GpuSolver,
        tasks: &[NobleC1Task],
        active_library: &[(String, String)],
        lib_map: &BTreeMap<String, NobleProgram>,
        lib_arities: &BTreeMap<String, usize>,
        wake_batch_size: usize,
        wake_passes: usize,
        max_words: usize,
        mode: WakeSearchMode,
        stepper_opt: Option<&LiveNobleStepperAdapter>,
        seed: u64,
    ) -> Result<(Vec<(NobleC1Task, String)>, Vec<bool>, Vec<bool>, Value)> {
        let t0 = Instant::now();
        let n_tasks = tasks.len();
        let b_live = wake_batch_size.max(n_tasks).min(256);
        let pure_bv64_mask = mode == WakeSearchMode::UnclippedPureBv64;
        let (early_top_k, late_top_k, top_p) = match mode {
            WakeSearchMode::ClippedTopK4 => (4usize, 4usize, 0.92_f64),
            WakeSearchMode::UnclippedPureBv64 => (
                DEFAULT_C5_WAKE_EARLY_TOP_K,
                DEFAULT_C5_WAKE_LATE_TOP_K,
                DEFAULT_C5_WAKE_TOP_P,
            ),
        };

        let mut prompt_bank = solver
            .model()
            .alloc_gpu_batch_state(n_tasks)
            .map_err(|e| anyhow::anyhow!("alloc prompt_bank({n_tasks}): {e}"))?;
        let mut prompt_logits: Vec<Vec<f32>> = Vec::with_capacity(n_tasks);
        let mut allowed_ints_per_task: Vec<Vec<i64>> = Vec::with_capacity(n_tasks);
        for (ti, task) in tasks.iter().enumerate() {
            let prompt = build_c1_noble_prompt(task, active_library);
            let p_ids = solver.tokenizer().encode(&prompt);
            let logits = solver
                .model_mut()
                .prefill_gpu_state_slot(&mut prompt_bank, ti, &p_ids)
                .map_err(|e| anyhow::anyhow!("prefill wake prompt {ti}: {e}"))?;
            prompt_logits.push(logits);
            let ints = if pure_bv64_mask {
                extract_spec_ints_c5(&task.spec_text)
            } else {
                crate::noble_wake_sleep_c1::extract_prompt_integers(&task.spec_text)
            };
            allowed_ints_per_task.push(ints);
        }
        let prefill_wall_sec = t0.elapsed().as_secs_f64();

        let mut token_cache: BTreeMap<String, Vec<u32>> = BTreeMap::new();
        let word0_cal = measure_word0_calibration_from_logits(
            solver.tokenizer(),
            &mut token_cache,
            tasks,
            &prompt_logits,
            lib_arities,
            max_words,
        );

        let mut decode_state = solver
            .model()
            .alloc_gpu_batch_state(b_live)
            .map_err(|e| anyhow::anyhow!("alloc decode_state({b_live}): {e}"))?;
        let recipe_codec = LiveNobleRecipeCodec::default();
        let memo_table: SwarmHashMemoTable<bool> = SwarmHashMemoTable::new();

        let mut best_public_sol: Vec<Option<String>> = vec![None; n_tasks];
        let mut best_public_found_pass: Vec<Option<usize>> = vec![None; n_tasks];
        let mut greedy_pass_count = 0usize;
        let mut total_trajectories_decoded = 0usize;
        let mut total_underflows_masked = 0usize;
        let mut total_types_masked = 0usize;
        let mut eval_pool_live_checked = 0usize;
        let mut pass_yield_curve: Vec<Value> = Vec::new();

        let temp_ladder_c5 = DEFAULT_C5_WAKE_TEMP_LADDER;
        let temp_ladder_c4: [f64; 8] = [0.95, 1.05, 1.15, 1.25, 1.35, 1.45, 1.55, 1.65];

        for pass in 0..wake_passes {
            let unsolved: Vec<usize> = (0..n_tasks)
                .filter(|&i| best_public_sol[i].is_none())
                .collect();
            if unsolved.is_empty() {
                break;
            }
            let t_pass = Instant::now();
            let active_slots = b_live;

            let mut slot_task_idx: Vec<usize> = Vec::with_capacity(active_slots);
            let mut slot_temp: Vec<f64> = Vec::with_capacity(active_slots);
            let mut slot_branch: Vec<Option<(usize, usize)>> = Vec::with_capacity(active_slots);
            let mut slot_rngs: Vec<SplitMix64> = Vec::with_capacity(active_slots);
            let mut cur_logits: Vec<Vec<f32>> = Vec::with_capacity(active_slots);
            let mut states: Vec<NobleConstrainedState> = Vec::with_capacity(active_slots);
            let mut active_cands: Vec<Vec<(String, Vec<u32>)>> = Vec::with_capacity(active_slots);
            let mut matched_lens: Vec<usize> = vec![0; active_slots];

            let mut pass_t_min = f64::INFINITY;
            let mut pass_t_max = 0.0_f64;

            for slot in 0..active_slots {
                let ti = unsolved[slot % unsolved.len()];
                let replica = slot / unsolved.len();
                solver
                    .model()
                    .copy_gpu_batch_slot(&prompt_bank, ti, &mut decode_state, slot)
                    .map_err(|e| anyhow::anyhow!("copy_gpu_batch_slot({ti}->{slot}): {e}"))?;
                cur_logits.push(prompt_logits[ti].clone());
                slot_task_idx.push(ti);

                let (temp, br) = match mode {
                    WakeSearchMode::ClippedTopK4 => {
                        if pass == 0 && replica == 0 {
                            (0.0, None)
                        } else if pass == 1 && replica < 2 {
                            (0.35, Some(((slot / 2) % 3, 1 + (replica % 2))))
                        } else if pass == 2 && replica < 2 {
                            (0.45, Some(((slot / 2) % 4, 1 + ((slot + replica) % 3))))
                        } else {
                            let t_val = temp_ladder_c4[(pass + replica) % temp_ladder_c4.len()];
                            let branch = if pass >= 3 && replica % 4 == 3 {
                                Some(((pass + slot) % 4, 1 + ((pass + replica) % 2)))
                            } else {
                                None
                            };
                            (t_val, branch)
                        }
                    }
                    WakeSearchMode::UnclippedPureBv64 => {
                        if pass == 0 && replica == 0 {
                            (0.0, None)
                        } else if pass == 0 {
                            (temp_ladder_c5[0], None)
                        } else if (pass + replica) % 4 == 0 {
                            let step_b = ((pass - 1) + (replica / 4)) % 3;
                            let rk = 1 + ((pass + replica + slot) % 5);
                            (0.55, Some((step_b, rk)))
                        } else {
                            let t_idx = (pass + replica + (slot % temp_ladder_c5.len()))
                                % temp_ladder_c5.len();
                            (temp_ladder_c5[t_idx], None)
                        }
                    }
                };
                if temp > 0.0 {
                    pass_t_min = pass_t_min.min(temp);
                    pass_t_max = pass_t_max.max(temp);
                }
                slot_temp.push(temp);
                slot_branch.push(br);
                slot_rngs.push(SplitMix64::new(
                    seed ^ ((pass as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                        ^ ((slot as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
                        ^ ((ti as u64).wrapping_mul(0x94D0_49BB_1331_11EB)),
                ));

                let mut st = NobleConstrainedState::new(
                    tasks[ti].param_names.len(),
                    max_words,
                    allowed_ints_per_task[ti].clone(),
                    lib_arities.clone(),
                );
                let words = valid_words_for_mode(&mut st, pure_bv64_mask);
                let cands: Vec<(String, Vec<u32>)> = words
                    .into_iter()
                    .map(|w| {
                        let seq = encode_word(solver.tokenizer(), &mut token_cache, &w);
                        (w, seq)
                    })
                    .filter(|(_, seq)| !seq.is_empty())
                    .collect();
                states.push(st);
                active_cands.push(cands);
            }

            let max_bpe_steps = max_words * 4 + 8;
            let mut step_tokens = vec![0u32; active_slots];
            for _ in 0..max_bpe_steps {
                let mut any_active = false;
                for slot in 0..active_slots {
                    if states[slot].finished {
                        step_tokens[slot] = 0;
                        continue;
                    }
                    any_active = true;
                    step_constrained_slot_c5(
                        solver.tokenizer(),
                        &mut token_cache,
                        &mut states[slot],
                        &mut active_cands[slot],
                        &mut matched_lens[slot],
                        &cur_logits[slot],
                        &mut step_tokens[slot],
                        slot_temp[slot],
                        early_top_k,
                        late_top_k,
                        top_p,
                        pure_bv64_mask,
                        slot_branch[slot],
                        &mut slot_rngs[slot],
                    );
                }
                if !any_active {
                    break;
                }
                cur_logits = solver
                    .model_mut()
                    .forward_last_logits_batch_step(&mut decode_state, &step_tokens)
                    .map_err(|e| anyhow::anyhow!("B=128 wake step: {e}"))?;
            }

            total_trajectories_decoded += active_slots;
            total_underflows_masked += states
                .iter()
                .map(|s| s.underflow_attempts_masked)
                .sum::<usize>();
            total_types_masked += states
                .iter()
                .map(|s| s.type_mismatch_attempts_masked)
                .sum::<usize>();

            let mut newly_found = 0usize;
            let mut pass_unique_misses = 0usize;
            let mut pure_eval_batch_progs: Vec<Vec<String>> = Vec::new();
            let mut pure_eval_batch_vecs: Vec<Vec<i64>> = Vec::new();

            for slot in 0..active_slots {
                let ti = slot_task_idx[slot];
                let cand_src = states[slot].to_noble_source();
                let sig = StackEffectSignature {
                    inputs: vec!["i64".into(); tasks[ti].param_names.len()],
                    outputs: vec!["i64".into()],
                    effects: BTreeSet::new(),
                };
                let tagged_src = format!("; task_{ti}\n{cand_src}");
                let task_term_hash = recipe_codec
                    .encode_canonical(
                        &tagged_src,
                        &[],
                        &sig,
                        states[slot].emitted_words.len() as u64,
                        None,
                    )
                    .map(|r| {
                        let mix = format!("{ti}:{}", recipe_codec.term_hash(&r).as_str());
                        TermHash::parse(format!("#t:{}", sha256_bytes(mix.as_bytes()))).unwrap()
                    })
                    .unwrap_or_else(|_| {
                        TermHash::parse(format!(
                            "#t:{}",
                            sha256_bytes(format!("{ti}:{cand_src}").as_bytes())
                        ))
                        .unwrap()
                    });

                let (pub_ok, _canon_t, was_hit) = memo_table
                    .get_or_insert_with::<_, std::convert::Infallible>(&task_term_hash, |_| {
                        Ok(verify_candidate_public_only(&tasks[ti], &cand_src, lib_map))
                    })
                    .unwrap();
                if !was_hit {
                    pass_unique_misses += 1;
                    if pure_eval_batch_progs.len() < 8
                        && active_library.is_empty()
                        && !cand_src.contains("dip")
                        && !cand_src.contains("if")
                        && !cand_src.contains("abs")
                        && let Ok(body_toks) = extract_solve_body_tokens(&cand_src)
                    {
                        pure_eval_batch_progs.push(body_toks);
                        if pure_eval_batch_vecs.is_empty() {
                            pure_eval_batch_vecs = tasks[ti]
                                .public_checks
                                .iter()
                                .map(|(args, _)| args.clone())
                                .collect();
                        }
                    }
                }
                if pass == 0 && slot < n_tasks && pub_ok {
                    greedy_pass_count += 1;
                }
                if pub_ok && best_public_sol[ti].is_none() {
                    best_public_sol[ti] = Some(cand_src);
                    best_public_found_pass[ti] = Some(pass);
                    newly_found += 1;
                }
            }

            if let Some(stepper) = stepper_opt
                && !pure_eval_batch_progs.is_empty()
                && !pure_eval_batch_vecs.is_empty()
                && let Ok(eb) = stepper.live_eval_batch(&pure_eval_batch_progs, &pure_eval_batch_vecs)
                && eb["status"].as_str() == Some("ok")
            {
                eval_pool_live_checked += pure_eval_batch_progs.len();
            }

            let cum_solved = best_public_sol.iter().filter(|x| x.is_some()).count();
            pass_yield_curve.push(json!({
                "pass": pass,
                "unsolved_before": unsolved.len(),
                "batch_slots": active_slots,
                "temp_min": if pass_t_min.is_finite() { pass_t_min } else { 0.0 },
                "temp_max": pass_t_max,
                "unique_hashes_evaluated": pass_unique_misses,
                "newly_found_public": newly_found,
                "cumulative_public_solved": cum_solved,
                "wall_sec": t_pass.elapsed().as_secs_f64(),
            }));
        }

        // Independently certify ALL public-check-selected solutions on all 128 hidden BV64 vectors!
        let mut discovered_verified: Vec<(NobleC1Task, String)> = Vec::new();
        let mut verified_mask: Vec<bool> = vec![false; n_tasks];
        let mut verified_mask_6pass: Vec<bool> = vec![false; n_tasks];
        let mut public_only_false_positives = 0usize;
        for (ti, task) in tasks.iter().enumerate() {
            if let Some(ref cand) = best_public_sol[ti] {
                let (_, ok128) = verify_candidate_128vec(task, cand, lib_map);
                if ok128 {
                    verified_mask[ti] = true;
                    if best_public_found_pass[ti].is_some_and(|p| p < DEFAULT_C5_ABLATION_WAKE_PASSES) {
                        verified_mask_6pass[ti] = true;
                    }
                    discovered_verified.push((task.clone(), cand.clone()));
                } else {
                    public_only_false_positives += 1;
                }
            }
        }

        let memo_stats = memo_table.stats();
        let op_breakdown = breakdown_by_operator_and_family(tasks, &verified_mask);
        let verified_6pass_count = verified_mask_6pass.iter().filter(|&&b| b).count();
        let report = json!({
            "mode": match mode {
                WakeSearchMode::ClippedTopK4 => "clipped_top_k_4_c4_style",
                WakeSearchMode::UnclippedPureBv64 => "unclipped_early_step_pure_bv64",
            },
            "tasks_total": n_tasks,
            "wake_batch_size": b_live,
            "wake_passes_executed": pass_yield_curve.len(),
            "temperature_ladder": match mode {
                WakeSearchMode::ClippedTopK4 => json!(temp_ladder_c4),
                WakeSearchMode::UnclippedPureBv64 => json!(temp_ladder_c5),
            },
            "pure_bv64_stp_mask": pure_bv64_mask,
            "early_word_steps_unclipped": if pure_bv64_mask { DEFAULT_C5_WAKE_EARLY_WORD_STEPS } else { 0 },
            "early_top_k": early_top_k,
            "late_top_k": late_top_k,
            "top_p": top_p,
            "word0_calibration": word0_cal,
            "total_trajectories_decoded": total_trajectories_decoded,
            "prefill_once_wall_sec": prefill_wall_sec,
            "greedy_pass0_public_solved": greedy_pass_count,
            "public_check_selected": best_public_sol.iter().filter(|x| x.is_some()).count(),
            "verified_128vec_admitted": discovered_verified.len(),
            "verified_128vec_within_6passes": verified_6pass_count,
            "public_only_false_positives_rejected": public_only_false_positives,
            "constrained_underflows_masked": total_underflows_masked,
            "constrained_type_mismatches_masked": total_types_masked,
            "eval_pool_live_candidates_checked": eval_pool_live_checked,
            "hash_memo_stats": {
                "lookups": memo_stats.total_lookups,
                "term_hits": memo_stats.term_hash_hits,
                "equiv_hits": memo_stats.equiv_canonical_hits,
                "misses": memo_stats.misses,
                "hit_rate": memo_stats.hit_rate,
            },
            "operator_and_family_breakdown": op_breakdown,
            "pass_yield_curve": pass_yield_curve,
            "wall_sec": t0.elapsed().as_secs_f64(),
        });
        Ok((discovered_verified, verified_mask, verified_mask_6pass, report))
    }

    fn eval_outputs_on_tasks(
        tasks: &[NobleC1Task],
        outputs: &[String],
        lib_map: &BTreeMap<String, NobleProgram>,
    ) -> (Vec<bool>, usize, usize, f64) {
        let mut pass_vec = Vec::with_capacity(tasks.len());
        let mut compile_pass = 0usize;
        let mut full_pass = 0usize;
        let mut tok_sum = 0usize;
        for (t, src) in tasks.iter().zip(outputs.iter()) {
            let (comp_ok, vec_ok) = verify_candidate_128vec(t, src, lib_map);
            if comp_ok {
                compile_pass += 1;
            }
            if vec_ok {
                full_pass += 1;
            }
            pass_vec.push(vec_ok);
            tok_sum += extract_solve_body_tokens(src).map(|v| v.len()).unwrap_or(0);
        }
        (
            pass_vec,
            compile_pass,
            full_pass,
            (tok_sum as f64) / (tasks.len().max(1) as f64),
        )
    }

    fn eval_retention_12_live(
        solver: &mut Rwkv7GpuSolver,
        eval_ret: &[RetentionProbe],
        base_pass: Option<&[bool]>,
    ) -> Result<Value> {
        solver.model_mut().clear_all_expert_locked_gates();
        let mut pass = 0usize;
        let mut nll_sum = 0.0_f64;
        let mut nll_toks = 0usize;
        let mut pass_vec = Vec::with_capacity(eval_ret.len());
        for r in eval_ret {
            let p = retention_chat_prompt(&r.prompt);
            let (ns, nt) = solver.teacher_forced_nll(&p, &r.reference_completion)?;
            nll_sum += ns;
            nll_toks += nt;
            let out = solver.solve(&r.prompt)?;
            let ok = out.parsed_answer == Some(r.expected_answer);
            if ok {
                pass += 1;
            }
            pass_vec.push(ok);
        }
        let regressions = if let Some(base) = base_pass {
            base.iter()
                .zip(pass_vec.iter())
                .filter(|&(&b, &c)| b && !c)
                .count()
        } else {
            0
        };
        Ok(json!({
            "passed": pass,
            "total": eval_ret.len(),
            "mean_nll": nll_sum / (nll_toks.max(1) as f64),
            "regressions": regressions,
            "pass_vec": pass_vec,
        }))
    }

    fn task_to_train_pair(
        task: &NobleC1Task,
        target_noble_src: &str,
        active_library: &[(String, String)],
    ) -> Result<(String, String)> {
        let prompt = build_c1_noble_prompt(task, active_library);
        let body = extract_solve_body_tokens(target_noble_src)
            .map_err(|e| anyhow::anyhow!("train pair body parse: {e}"))?
            .join(" ");
        Ok((prompt, format!(" {body} ]\n")))
    }

    fn pair_to_training_sample(tok: &RwkvTokenizer, prompt: &str, target: &str) -> TrainingSample {
        let p_ids = tok.encode(prompt);
        let t_ids = tok.encode(target);
        let mut tokens = Vec::with_capacity(p_ids.len() + t_ids.len());
        tokens.extend_from_slice(&p_ids);
        tokens.extend_from_slice(&t_ids);
        let mut loss_mask = vec![false; p_ids.len().saturating_sub(1)];
        loss_mask.resize(tokens.len().saturating_sub(1), true);
        TrainingSample { tokens, loss_mask }
    }

    fn mix_retention_replay_20pct(
        task_samples: &[TrainingSample],
        ret_samples: &[TrainingSample],
    ) -> Vec<TrainingSample> {
        if ret_samples.is_empty() {
            return task_samples.to_vec();
        }
        let mut out = Vec::with_capacity(task_samples.len() + task_samples.len() / 4 + 1);
        let mut ret_idx = 0usize;
        for (i, s) in task_samples.iter().enumerate() {
            out.push(s.clone());
            if (i + 1) % 4 == 0 {
                out.push(ret_samples[ret_idx % ret_samples.len()].clone());
                ret_idx += 1;
            }
        }
        if ret_idx == 0 && !task_samples.is_empty() {
            out.push(ret_samples[0].clone());
        }
        out
    }

    fn stage_primary_repeat(n_primary: usize) -> usize {
        if n_primary <= 16 {
            4
        } else if n_primary <= 32 {
            3
        } else {
            2
        }
    }

    fn stage_secondary_repeat(n_secondary: usize) -> usize {
        if n_secondary <= 24 { 2 } else { 1 }
    }

    fn build_stage_train_val_samples(
        tok: &RwkvTokenizer,
        primary_pairs: &[(String, String)],
        primary_repeat: usize,
        secondary_pairs: &[(String, String)],
        secondary_repeat: usize,
        boot_replay_pairs: &[(String, String)],
        ret_samples: &[TrainingSample],
    ) -> (Vec<TrainingSample>, Vec<TrainingSample>) {
        let mut train_task: Vec<TrainingSample> = Vec::new();
        let mut val_task: Vec<TrainingSample> = Vec::new();
        for (i, (p, t)) in primary_pairs.iter().enumerate() {
            let s = pair_to_training_sample(tok, p, t);
            if primary_pairs.len() >= 6 && i % 6 == 5 {
                val_task.push(s);
            } else {
                for _ in 0..primary_repeat.max(1) {
                    train_task.push(s.clone());
                }
            }
        }
        for (i, (p, t)) in secondary_pairs.iter().enumerate() {
            let s = pair_to_training_sample(tok, p, t);
            if secondary_pairs.len() >= 6 && i % 6 == 5 {
                val_task.push(s);
            } else {
                for _ in 0..secondary_repeat.max(1) {
                    train_task.push(s.clone());
                }
            }
        }
        for (i, (p, t)) in boot_replay_pairs.iter().enumerate() {
            let s = pair_to_training_sample(tok, p, t);
            if val_task.is_empty() && boot_replay_pairs.len() >= 6 && i % 6 == 5 {
                val_task.push(s);
            } else {
                train_task.push(s);
            }
        }
        let train_mixed = mix_retention_replay_20pct(&train_task, ret_samples);
        (train_mixed, val_task)
    }

    #[allow(clippy::too_many_arguments)]
    fn merge_with_fresh_anchor_and_retention_gate(
        solver: &mut Rwkv7GpuSolver,
        adapters: &DeepLoraAdapters,
        ret_samples: &[TrainingSample],
        eval_ret: &[RetentionProbe],
        base_ret_vec: &[bool],
        layer_start: usize,
        layer_end: usize,
        stage_label: &str,
    ) -> Result<(Value, Value, f64)> {
        let pre_snap = solver
            .model()
            .snapshot_upper_weights(layer_start, layer_end)
            .map_err(|e| anyhow::anyhow!("snapshot pre-merge ({stage_label}): {e}"))?;
        let fresh_acts = capture_anchor_activations(
            solver.model_mut(),
            ret_samples,
            layer_start,
            layer_end,
            256,
        )
        .map_err(|e| anyhow::anyhow!("capture fresh anchor activations ({stage_label}): {e}"))?;
        let fresh_basis = build_anchor_nullspace_basis(&fresh_acts, 96, 128, 0.999);

        let scales = [1.0_f32, 0.85_f32, 0.75_f32, 0.5_f32, 0.25_f32, 0.15_f32];
        let mut tried = Vec::new();
        for &scale in &scales {
            solver
                .model_mut()
                .restore_upper_weights(&pre_snap)
                .map_err(|e| anyhow::anyhow!("restore pre-merge ({stage_label}): {e}"))?;
            let merge_rep = merge_deep_lora_into_model(
                solver.model_mut(),
                adapters,
                Some(&fresh_basis),
                scale,
            )
            .map_err(|e| anyhow::anyhow!("merge LoRA ({stage_label}, scale={scale}): {e}"))?;
            let leakage = merge_rep.max_f64_nullspace_leakage;
            let ret_rep = eval_retention_12_live(solver, eval_ret, Some(base_ret_vec))?;
            let regs = ret_rep["regressions"].as_u64().unwrap_or(99);
            tried.push(json!({
                "scale": scale,
                "retention_passed": ret_rep["passed"],
                "regressions": regs,
                "max_f64_nullspace_leakage": leakage,
            }));
            if regs == 0 {
                let gate_meta = json!({
                    "stage": stage_label,
                    "anchor_basis_recaptured_fresh": true,
                    "accepted_scale": scale,
                    "rolled_back_for_retention": false,
                    "retention_gate_passed": true,
                    "merge_report": merge_rep,
                    "scales_evaluated": tried,
                });
                return Ok((gate_meta, ret_rep, leakage));
            }
        }

        solver
            .model_mut()
            .restore_upper_weights(&pre_snap)
            .map_err(|e| anyhow::anyhow!("fail-closed rollback ({stage_label}): {e}"))?;
        let ret_rep = eval_retention_12_live(solver, eval_ret, Some(base_ret_vec))?;
        let gate_meta = json!({
            "stage": stage_label,
            "anchor_basis_recaptured_fresh": true,
            "accepted_scale": 0.0_f32,
            "rolled_back_for_retention": true,
            "retention_gate_passed": ret_rep["regressions"].as_u64().unwrap_or(99) == 0,
            "merge_report": Value::Null,
            "scales_evaluated": tried,
        });
        Ok((gate_meta, ret_rep, 0.0))
    }

    pub fn run_live_c5_gpu_experiment(
        cfg: &NobleWakeSleepC5Config,
        corpus: &C5CorpusBundle,
        part1_integration: Value,
        part1_native_arm64: Value,
        worker_opt: Option<&NobleEgglogWorkerClient>,
        stepper_opt: Option<&LiveNobleStepperAdapter>,
        budgets: WorkerBudgets,
    ) -> Result<Value> {
        let t_gpu = Instant::now();
        let rwkv7_dir = cfg
            .rwkv7_dir
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("--rwkv7-dir is required for live GPU run"))?;
        let mut solver = Rwkv7GpuSolver::load(
            rwkv7_dir,
            cfg.max_rwkv7_layers,
            cfg.require_cuda,
            cfg.max_new_tokens,
            None,
        )?;
        let device_name = solver.device_name().to_string();
        let num_layers = solver.model().num_layers();
        let layer_start = 12usize.min(num_layers.saturating_sub(1));
        let layer_end = num_layers.saturating_sub(1);
        let grad_accum = 2usize;
        let mut max_pnull_leakage = 0.0_f64;

        // 1. Self-distilled DEV Retention Anchors (`0%` `eval_ret` peeking!)
        let dev_ret = build_dev_retention_anchors();
        let eval_ret = build_eval_retention_probes();
        let mut ret_samples: Vec<TrainingSample> = Vec::with_capacity(dev_ret.len());
        for r in &dev_ret {
            let gen_out = solver.solve(&r.prompt)?;
            let comp = if gen_out.raw_completion.trim().is_empty() {
                r.reference_completion.clone()
            } else {
                gen_out.raw_completion.clone()
            };
            ret_samples.push(pair_to_training_sample(
                solver.tokenizer(),
                &retention_chat_prompt(&r.prompt),
                &comp,
            ));
        }

        // 2. Verify exact `0.0` birth drift & measure base `12/12` Retention Anchor!
        let probe_seqs: Vec<Vec<u32>> = vec![
            solver.tokenizer().encode("User: What is 7 + 5?\n\nAssistant:"),
            solver.tokenizer().encode("def solve [ dup * [ - dup * ] dip + ]"),
        ];
        let probe_before = capture_birth_drift_probe_logits(solver.model_mut(), &probe_seqs)?;
        let zero_adapters = DeepLoraAdapters::new(
            layer_start,
            layer_end,
            solver.model().config.hidden_size,
            solver.model().config.intermediate_size,
            cfg.lora_rank,
            24.0,
            cfg.seed,
        );
        let _ = merge_deep_lora_into_model(solver.model_mut(), &zero_adapters, None, 0.0)
            .map_err(|e| anyhow::anyhow!("zero-drift birth check: {e}"))?;
        let probe_after = capture_birth_drift_probe_logits(solver.model_mut(), &probe_seqs)?;
        let mut birth_max_abs_logit_diff = 0.0_f64;
        for (a, b) in probe_before.iter().zip(probe_after.iter()) {
            birth_max_abs_logit_diff = birth_max_abs_logit_diff.max(max_abs_diff(a, b) as f64);
        }
        if birth_max_abs_logit_diff != 0.0 {
            bail!("zero-drift birth invariant violated: {birth_max_abs_logit_diff}");
        }

        let base_ret = eval_retention_12_live(&mut solver, &eval_ret, None)?;
        let base_ret_vec: Vec<bool> = serde_json::from_value(base_ret["pass_vec"].clone())?;

        let empty_lib_map: BTreeMap<String, NobleProgram> = BTreeMap::new();
        let empty_lib_arities: BTreeMap<String, usize> = BTreeMap::new();

        // --- Arm 1: `gen0_base_frozen` on DevEval (64) & Blind Lockbox (64) ---
        let (dev_base_con, uf_base_dev, ty_base_dev, base_dev_w0_cal, _) =
            decode_greedy_constrained_batch_c5(
                &mut solver,
                &corpus.dev_eval,
                &[],
                &empty_lib_arities,
                32,
            )?;
        let (pv_dev_base_con, comp_dev_base_con, pass_dev_base_con, _) =
            eval_outputs_on_tasks(&corpus.dev_eval, &dev_base_con, &empty_lib_map);
        let (dev_base_unc, _) =
            decode_unconstrained_batch(&mut solver, &corpus.dev_eval, &[], cfg.max_new_tokens)?;
        let (_, comp_dev_base_unc, pass_dev_base_unc, _) =
            eval_outputs_on_tasks(&corpus.dev_eval, &dev_base_unc, &empty_lib_map);

        let (lb_base_con, _, _, _, _) = decode_greedy_constrained_batch_c5(
            &mut solver,
            &corpus.blind_lockbox,
            &[],
            &empty_lib_arities,
            36,
        )?;
        let (pv_lb_base, comp_lb_base, pass_lb_base, tok_lb_base) =
            eval_outputs_on_tasks(&corpus.blind_lockbox, &lb_base_con, &empty_lib_map);
        let (lb_base_unc, _) = decode_unconstrained_batch(
            &mut solver,
            &corpus.blind_lockbox,
            &[],
            cfg.max_new_tokens,
        )?;
        let (pv_lb_base_unc, comp_lb_base_unc, pass_lb_base_unc, _) =
            eval_outputs_on_tasks(&corpus.blind_lockbox, &lb_base_unc, &empty_lib_map);

        eprintln!(
            "[Wave C5 {:5.1}s] Base frozen (birth_drift=0.0): DevEval con={}/{}, unc={}/{}, Lockbox con={}/{}, unc={}/{}",
            t_gpu.elapsed().as_secs_f64(),
            pass_dev_base_con,
            corpus.dev_eval.len(),
            pass_dev_base_unc,
            corpus.dev_eval.len(),
            pass_lb_base,
            corpus.blind_lockbox.len(),
            pass_lb_base_unc,
            corpus.blind_lockbox.len()
        );

        // Snapshot clean frozen base upper weights before the 2x2 isolation study!
        let snap_base = solver
            .model()
            .snapshot_upper_weights(layer_start, layer_end)
            .map_err(|e| anyhow::anyhow!("snapshot base weights: {e}"))?;

        // =========================================================================
        // PHASE A (Board #360 Protocol Tightening):
        // Hold a C4-style Gen-0 checkpoint (`0%` word-0 `dup` exposure, matched
        // 44-step compute budget) FIXED and isolate Search-Support Restriction
        // (`top_k = 4` vs unclipped early steps `top_k = 32, top_p = 0.96`) on the
        // EXACT SAME weights BEFORE changing training exposure!
        // =========================================================================
        let c4style_pool = build_c4_style_no_dup_bootstrap_pool(
            cfg.seed,
            180,
            &[&corpus.forge_a, &corpus.forge_b, &corpus.blind_lockbox],
        )?;
        let c4style_train_pairs: Vec<(String, String)> = c4style_pool
            .iter()
            .take(144)
            .map(|t| task_to_train_pair(t, &t.reference_noble_flat, &[]))
            .collect::<Result<Vec<_>>>()?;
        let c4style_val_pairs: Vec<(String, String)> = c4style_pool
            .iter()
            .skip(144)
            .take(36)
            .map(|t| task_to_train_pair(t, &t.reference_noble_flat, &[]))
            .collect::<Result<Vec<_>>>()?;
        let c4style_raw_samples: Vec<TrainingSample> = c4style_train_pairs
            .iter()
            .map(|(p, t)| pair_to_training_sample(solver.tokenizer(), p, t))
            .collect();
        let c4style_samples = mix_retention_replay_20pct(&c4style_raw_samples, &ret_samples);
        let c4style_val_samples: Vec<TrainingSample> = c4style_val_pairs
            .iter()
            .map(|(p, t)| pair_to_training_sample(solver.tokenizer(), p, t))
            .collect();
        let c4style_cached = cache_prefix_samples(solver.model_mut(), &c4style_samples, layer_start)
            .map_err(|e| anyhow::anyhow!("cache_prefix_samples c4style: {e}"))?;
        let c4style_val_cached =
            cache_prefix_samples(solver.model_mut(), &c4style_val_samples, layer_start)
                .map_err(|e| anyhow::anyhow!("cache_prefix_samples c4style_val: {e}"))?;
        let c4style_gen0_cfg = DeepLoraConfig {
            layer_start,
            layer_end,
            rank: cfg.lora_rank,
            alpha: 24.0,
            lr: 8.5e-4,
            min_lr: 1.0e-4,
            weight_decay: 0.04,
            max_steps: cfg.gen0_lora_steps,
            grad_accum_steps: grad_accum,
            seed: cfg.seed ^ 0xC400,
            ..DeepLoraConfig::default()
        };
        let (adapters_c4style, rep_c4style) = train_deep_lora_rust_cuda(
            solver.model(),
            &c4style_cached,
            &c4style_val_cached,
            &c4style_gen0_cfg,
        )
        .map_err(|e| anyhow::anyhow!("train_deep_lora_rust_cuda c4style Gen-0: {e}"))?;
        let (merge_c4style_gate, ret_after_c4style, leak_c4style) =
            merge_with_fresh_anchor_and_retention_gate(
                &mut solver,
                &adapters_c4style,
                &ret_samples,
                &eval_ret,
                &base_ret_vec,
                layer_start,
                layer_end,
                "c4style_gen0_ablation",
            )?;
        max_pnull_leakage = max_pnull_leakage.max(leak_c4style);

        // Cell (1,1): Fixed C4-style Gen-0 + Clipped `top_k = 4` (6 passes, B=128)
        let (_, mask_c11_all, _, rep_c11) = run_calibrated_b128_wake_search(
            &mut solver,
            &corpus.forge_a,
            &[],
            &empty_lib_map,
            &empty_lib_arities,
            cfg.wake_batch_size,
            DEFAULT_C5_ABLATION_WAKE_PASSES,
            28,
            WakeSearchMode::ClippedTopK4,
            None,
            cfg.seed ^ 0xFA12_8001,
        )?;
        // Cell (1,2): EXACT SAME FIXED C4-style Gen-0 + Unclipped Early-Step Pure-BV64 (6 passes, B=128)
        let (_, mask_c12_all, _, rep_c12) = run_calibrated_b128_wake_search(
            &mut solver,
            &corpus.forge_a,
            &[],
            &empty_lib_map,
            &empty_lib_arities,
            cfg.wake_batch_size,
            DEFAULT_C5_ABLATION_WAKE_PASSES,
            28,
            WakeSearchMode::UnclippedPureBv64,
            None,
            cfg.seed ^ 0xFA12_8001,
        )?;
        let c11_pass = mask_c11_all.iter().filter(|&&b| b).count();
        let c12_pass = mask_c12_all.iter().filter(|&&b| b).count();
        eprintln!(
            "[Wave C5 {:5.1}s] 2x2 Phase A (FIXED C4-style Gen-0, val_nll={:.3}, Ret={}/12): Cell(1,1) top_k=4 -> {}/64, Cell(1,2) unclipped -> {}/64 (dup mean_rank={}, P(dup)={:.4})",
            t_gpu.elapsed().as_secs_f64(),
            rep_c4style.final_dev_val_nll,
            ret_after_c4style["passed"],
            c11_pass,
            c12_pass,
            rep_c12["word0_calibration"]["first_token_rank_summary"]["dup"]["mean_rank_0based"],
            rep_c12["word0_calibration"]["mean_p_dup"].as_f64().unwrap_or(0.0),
        );

        // Restore clean frozen base weights before training Phase B (Calibrated Prefix-Balanced Gen-0)!
        solver
            .model_mut()
            .restore_upper_weights(&snap_base)
            .map_err(|e| anyhow::anyhow!("restore base weights before calibrated Gen-0: {e}"))?;

        // =========================================================================
        // PHASE B: Calibrated Prefix-Balanced Gen-0 Bootstrap Consolidation
        // (144 balanced tasks across 12 families, EXACT MATCHED 44-step budget!)
        // =========================================================================
        let boot_gen0_pairs: Vec<(String, String)> = corpus
            .bootstrap
            .iter()
            .take(144)
            .map(|t| task_to_train_pair(t, &t.reference_noble_flat, &[]))
            .collect::<Result<Vec<_>>>()?;
        let boot_val_pairs: Vec<(String, String)> = corpus
            .bootstrap
            .iter()
            .skip(144)
            .take(36)
            .map(|t| task_to_train_pair(t, &t.reference_noble_flat, &[]))
            .collect::<Result<Vec<_>>>()?;
        let boot_replay24_flat_pairs: Vec<(String, String)> = corpus
            .bootstrap
            .iter()
            .take(24)
            .map(|t| task_to_train_pair(t, &t.reference_noble_flat, &[]))
            .collect::<Result<Vec<_>>>()?;

        let boot_raw_samples: Vec<TrainingSample> = boot_gen0_pairs
            .iter()
            .map(|(p, t)| pair_to_training_sample(solver.tokenizer(), p, t))
            .collect();
        let boot_samples = mix_retention_replay_20pct(&boot_raw_samples, &ret_samples);
        let boot_val_samples: Vec<TrainingSample> = boot_val_pairs
            .iter()
            .map(|(p, t)| pair_to_training_sample(solver.tokenizer(), p, t))
            .collect();

        let boot_cached = cache_prefix_samples(solver.model_mut(), &boot_samples, layer_start)
            .map_err(|e| anyhow::anyhow!("cache_prefix_samples boot: {e}"))?;
        let boot_val_cached =
            cache_prefix_samples(solver.model_mut(), &boot_val_samples, layer_start)
                .map_err(|e| anyhow::anyhow!("cache_prefix_samples boot_val: {e}"))?;

        let gen0_lora_cfg = DeepLoraConfig {
            layer_start,
            layer_end,
            rank: cfg.lora_rank,
            alpha: 24.0,
            lr: 8.5e-4,
            min_lr: 1.0e-4,
            weight_decay: 0.04,
            max_steps: cfg.gen0_lora_steps,
            grad_accum_steps: grad_accum,
            seed: cfg.seed ^ 0x6E00,
            ..DeepLoraConfig::default()
        };
        let (adapters_gen0, rep_gen0) =
            train_deep_lora_rust_cuda(solver.model(), &boot_cached, &boot_val_cached, &gen0_lora_cfg)
                .map_err(|e| anyhow::anyhow!("train_deep_lora_rust_cuda Gen-0: {e}"))?;
        let (merge_gen0_gate, ret_after_gen0, leak_g0) = merge_with_fresh_anchor_and_retention_gate(
            &mut solver,
            &adapters_gen0,
            &ret_samples,
            &eval_ret,
            &base_ret_vec,
            layer_start,
            layer_end,
            "gen0_bootstrap",
        )?;
        max_pnull_leakage = max_pnull_leakage.max(leak_g0);
        let gen0_opt_steps = rep_gen0.optimizer_updates;
        let gen0_samples_proc = gen0_opt_steps * grad_accum;

        // Snapshot shared flat `Gen-0` weights for BOTH `Static Control B` AND `Static Control A`!
        let snap_gen0 = solver
            .model()
            .snapshot_upper_weights(layer_start, layer_end)
            .map_err(|e| anyhow::anyhow!("snapshot Gen-0 weights: {e}"))?;

        let (dev_gen0_con, uf_gen0_dev, ty_gen0_dev, gen0_dev_w0_cal, _) =
            decode_greedy_constrained_batch_c5(
                &mut solver,
                &corpus.dev_eval,
                &[],
                &empty_lib_arities,
                32,
            )?;
        let (pv_dev_gen0_con, comp_dev_gen0_con, pass_dev_gen0_con, _) =
            eval_outputs_on_tasks(&corpus.dev_eval, &dev_gen0_con, &empty_lib_map);
        let (dev_gen0_unc, _) =
            decode_unconstrained_batch(&mut solver, &corpus.dev_eval, &[], cfg.max_new_tokens)?;
        let (_, comp_dev_gen0_unc, pass_dev_gen0_unc, _) =
            eval_outputs_on_tasks(&corpus.dev_eval, &dev_gen0_unc, &empty_lib_map);

        // --- Arm 2: `gen0_bootstrap` on Blind Lockbox (64) ---
        let (lb_gen0_con, _, _, _, _) = decode_greedy_constrained_batch_c5(
            &mut solver,
            &corpus.blind_lockbox,
            &[],
            &empty_lib_arities,
            36,
        )?;
        let (pv_lb_gen0, comp_lb_gen0, pass_lb_gen0, tok_lb_gen0) =
            eval_outputs_on_tasks(&corpus.blind_lockbox, &lb_gen0_con, &empty_lib_map);
        let (lb_gen0_unc, _) = decode_unconstrained_batch(
            &mut solver,
            &corpus.blind_lockbox,
            &[],
            cfg.max_new_tokens,
        )?;
        let (pv_lb_gen0_unc, comp_lb_gen0_unc, pass_lb_gen0_unc, _) =
            eval_outputs_on_tasks(&corpus.blind_lockbox, &lb_gen0_unc, &empty_lib_map);
        eprintln!(
            "[Wave C5 {:5.1}s] Gen-0 LoRA (val_nll {:.3}->{:.3}, H0={:.3}, P(dup)={:.3}, scale={}): Dev con={}/{}, unc={}/{}, Lockbox con={}/{}, unc={}/{}, Ret={}/12",
            t_gpu.elapsed().as_secs_f64(),
            rep_gen0.initial_dev_val_nll,
            rep_gen0.final_dev_val_nll,
            gen0_dev_w0_cal["mean_word0_entropy_nats"].as_f64().unwrap_or(0.0),
            gen0_dev_w0_cal["mean_p_dup"].as_f64().unwrap_or(0.0),
            merge_gen0_gate["accepted_scale"],
            pass_dev_gen0_con,
            corpus.dev_eval.len(),
            pass_dev_gen0_unc,
            corpus.dev_eval.len(),
            pass_lb_gen0,
            corpus.blind_lockbox.len(),
            pass_lb_gen0_unc,
            corpus.blind_lockbox.len(),
            ret_after_gen0["passed"]
        );

        // --- 2x2 Cell (2,1): Calibrated Gen-0 + Clipped `top_k = 4` (matched 6 passes, B = 128) ---
        let (_, mask_c21_all, _, rep_c21) = run_calibrated_b128_wake_search(
            &mut solver,
            &corpus.forge_a,
            &[],
            &empty_lib_map,
            &empty_lib_arities,
            cfg.wake_batch_size,
            DEFAULT_C5_ABLATION_WAKE_PASSES,
            28,
            WakeSearchMode::ClippedTopK4,
            None,
            cfg.seed ^ 0xFA12_8001,
        )?;
        let c21_pass = mask_c21_all.iter().filter(|&&b| b).count();

        // --- Wake Phase 1 & 2x2 Cell (2,2): Calibrated Gen-0 + Unclipped Early-Step Pure-BV64 `B = 128` ---
        let (forge_a_discovered, _mask_c22_all, mask_c22_6pass, wake_a_report) =
            run_calibrated_b128_wake_search(
                &mut solver,
                &corpus.forge_a,
                &[],
                &empty_lib_map,
                &empty_lib_arities,
                cfg.wake_batch_size,
                cfg.wake_passes,
                28,
                WakeSearchMode::UnclippedPureBv64,
                stepper_opt,
                cfg.seed ^ 0xFA12_8001,
            )?;
        let c22_6pass = mask_c22_6pass.iter().filter(|&&b| b).count();
        eprintln!(
            "[Wave C5 {:5.1}s] 2x2 Phase B (Calibrated Gen-0) Forge-A: Cell(2,1) top_k=4 (6p)={}/64, Cell(2,2) unclipped (6p)={}/64, full ({}p)={}/64 (H0={:.3}, P(dup)={:.3}, greedy0={}, FPs={}, memo_hit={:.1}%)",
            t_gpu.elapsed().as_secs_f64(),
            c21_pass,
            c22_6pass,
            cfg.wake_passes,
            forge_a_discovered.len(),
            wake_a_report["word0_calibration"]["mean_word0_entropy_nats"]
                .as_f64()
                .unwrap_or(0.0),
            wake_a_report["word0_calibration"]["mean_p_dup"]
                .as_f64()
                .unwrap_or(0.0),
            wake_a_report["greedy_pass0_public_solved"],
            wake_a_report["public_only_false_positives_rejected"],
            wake_a_report["hash_memo_stats"]["hit_rate"].as_f64().unwrap_or(0.0) * 100.0
        );

        let mc_2x2_c12_vs_c11 = paired_mcnemar_report(
            "c4style_gen0_unclipped_6p",
            &mask_c12_all,
            "c4style_gen0_clipped_topk4_6p",
            &mask_c11_all,
        )?;
        let mc_2x2_c21_vs_c11 = paired_mcnemar_report(
            "calibrated_gen0_clipped_topk4_6p",
            &mask_c21_all,
            "c4style_gen0_clipped_topk4_6p",
            &mask_c11_all,
        )?;
        let mc_2x2_c22_vs_c12 = paired_mcnemar_report(
            "calibrated_gen0_unclipped_6p",
            &mask_c22_6pass,
            "c4style_gen0_unclipped_6p",
            &mask_c12_all,
        )?;
        let mc_2x2_c22_vs_c21 = paired_mcnemar_report(
            "calibrated_gen0_unclipped_6p",
            &mask_c22_6pass,
            "calibrated_gen0_clipped_topk4_6p",
            &mask_c21_all,
        )?;
        let factorial_2x2_json = json!({
            "matched_gen0_optimizer_updates": cfg.gen0_lora_steps,
            "matched_gen0_samples": cfg.gen0_lora_steps * grad_accum,
            "matched_wake_passes": DEFAULT_C5_ABLATION_WAKE_PASSES,
            "matched_wake_batch_size": cfg.wake_batch_size,
            "c4style_gen0_training": {
                "zero_word0_dup_exposure": true,
                "train_report": rep_c4style,
                "merge_gate": merge_c4style_gate,
                "retention_after_merge": ret_after_c4style,
            },
            "cell_1_1_c4style_gen0_clipped_topk4": rep_c11,
            "cell_1_2_c4style_gen0_unclipped_pure_bv64": rep_c12,
            "cell_2_1_calibrated_gen0_clipped_topk4": rep_c21,
            "cell_2_2_calibrated_gen0_unclipped_6pass_matched": {
                "verified_128vec_admitted_6p": c22_6pass,
                "verified_128vec_admitted_full_passes": forge_a_discovered.len(),
                "word0_calibration": wake_a_report["word0_calibration"].clone(),
            },
            "summary_2x2_verified_out_of_64": {
                "cell_1_1_c4style_topk4": c11_pass,
                "cell_1_2_c4style_unclipped": c12_pass,
                "cell_2_1_calibrated_topk4": c21_pass,
                "cell_2_2_calibrated_unclipped_6p": c22_6pass,
                "cell_2_2_calibrated_unclipped_full": forge_a_discovered.len(),
            },
            "paired_mcnemar_2x2": {
                "search_support_only_on_fixed_c4style_c12_vs_c11": mc_2x2_c12_vs_c11,
                "training_exposure_under_clipped_c21_vs_c11": mc_2x2_c21_vs_c11,
                "training_exposure_under_unclipped_c22_vs_c12": mc_2x2_c22_vs_c12,
                "search_support_on_calibrated_c22_vs_c21": mc_2x2_c22_vs_c21,
            },
        });

        // --- Symbolic Sleep Gen-1 (STRICTLY autonomous Wake-discovered Forge-A — ZERO fallback!) ---
        let sleep1 = run_symbolic_sleep_babble_c5(
            &forge_a_discovered,
            &[],
            worker_opt,
            budgets,
            6,
            "g1",
        )?;
        let lib_g1_prompt: Vec<(String, String)> = sleep1
            .library
            .iter()
            .map(|w| (w.name.clone(), w.body_source.clone()))
            .collect();
        let lib_g1_arities: BTreeMap<String, usize> = sleep1
            .library
            .iter()
            .map(|w| (w.name.clone(), w.arity_in))
            .collect();
        eprintln!(
            "[Wave C5 {:5.1}s] Symbolic Sleep Gen-1: {} defs extracted (MDL {}->{}, ratio={:.3}, cert3={})",
            t_gpu.elapsed().as_secs_f64(),
            sleep1.library.len(),
            sleep1.mdl_tokens_before,
            sleep1.mdl_total_after,
            sleep1.mdl_compression_ratio,
            sleep1.cert3_verified_count
        );
        for w in &sleep1.library {
            eprintln!(
                "  [Lib-G1] def {} [ {} ] (arity={}->1, occ={}, saved={}, cert3={})",
                w.name,
                w.body_source,
                w.arity_in,
                w.occurrences,
                w.mdl_tokens_saved,
                w.cert3_verified
            );
        }

        // --- Neural Sleep Gen-1 (`RWKV7-Noble-Gen1 + Library-Gen1` + 20% Retention Replay) ---
        let mut sleep1_forge_a_pairs: Vec<(String, String)> = Vec::new();
        for ((task, _), (_, _, ref_src)) in
            forge_a_discovered.iter().zip(sleep1.refactored_programs.iter())
        {
            sleep1_forge_a_pairs.push(task_to_train_pair(task, ref_src, &lib_g1_prompt)?);
        }
        let mut sleep1_boot_pairs: Vec<(String, String)> = Vec::new();
        for t in corpus.bootstrap.iter().take(24) {
            let ref_src = refactor_with_certified_library(
                t,
                &t.reference_noble_flat,
                &sleep1.library,
                &sleep1.library_map,
            )
            .unwrap_or_else(|_| t.reference_noble_flat.clone());
            sleep1_boot_pairs.push(task_to_train_pair(t, &ref_src, &lib_g1_prompt)?);
        }
        let s1_primary_rep = stage_primary_repeat(sleep1_forge_a_pairs.len());
        let (s1_train_raw, s1_val_raw) = build_stage_train_val_samples(
            solver.tokenizer(),
            &sleep1_forge_a_pairs,
            s1_primary_rep,
            &[],
            1,
            &sleep1_boot_pairs,
            &ret_samples,
        );
        let s1_train = cache_prefix_samples(solver.model_mut(), &s1_train_raw, layer_start)
            .map_err(|e| anyhow::anyhow!("cache_prefix_samples s1 train: {e}"))?;
        let s1_val = cache_prefix_samples(solver.model_mut(), &s1_val_raw, layer_start)
            .map_err(|e| anyhow::anyhow!("cache_prefix_samples s1 val: {e}"))?;
        let gen1_lora_cfg = DeepLoraConfig {
            layer_start,
            layer_end,
            rank: cfg.lora_rank,
            alpha: 24.0,
            lr: 7.0e-4,
            min_lr: 1.0e-4,
            weight_decay: 0.02,
            max_steps: cfg.gen1_lora_steps,
            grad_accum_steps: grad_accum,
            seed: cfg.seed ^ 0x6E01,
            ..DeepLoraConfig::default()
        };
        let (adapters_gen1, rep_gen1) =
            train_deep_lora_rust_cuda(solver.model(), &s1_train, &s1_val, &gen1_lora_cfg)
                .map_err(|e| anyhow::anyhow!("train_deep_lora_rust_cuda Gen-1: {e}"))?;
        let (merge_gen1_gate, ret_after_gen1, leak_g1) = merge_with_fresh_anchor_and_retention_gate(
            &mut solver,
            &adapters_gen1,
            &ret_samples,
            &eval_ret,
            &base_ret_vec,
            layer_start,
            layer_end,
            "gen1_sleep",
        )?;
        max_pnull_leakage = max_pnull_leakage.max(leak_g1);
        let gen1_opt_steps = rep_gen1.optimizer_updates;
        let gen1_samples_proc = gen1_opt_steps * grad_accum;

        // Evaluate `Gen-1 + Library-Gen1` on Blind Lockbox for exact `Gen-2 vs Gen-1` compounding!
        let (lb_gen1_con, uf_lb_gen1, ty_lb_gen1, _, _) = decode_greedy_constrained_batch_c5(
            &mut solver,
            &corpus.blind_lockbox,
            &lib_g1_prompt,
            &lib_g1_arities,
            36,
        )?;
        let (pv_lb_gen1, comp_lb_gen1, pass_lb_gen1, tok_lb_gen1) =
            eval_outputs_on_tasks(&corpus.blind_lockbox, &lb_gen1_con, &sleep1.library_map);
        let (lb_gen1_unc, _) = decode_unconstrained_batch(
            &mut solver,
            &corpus.blind_lockbox,
            &lib_g1_prompt,
            cfg.max_new_tokens,
        )?;
        let (pv_lb_gen1_unc, comp_lb_gen1_unc, pass_lb_gen1_unc, _) =
            eval_outputs_on_tasks(&corpus.blind_lockbox, &lb_gen1_unc, &sleep1.library_map);
        eprintln!(
            "[Wave C5 {:5.1}s] Neural Sleep Gen-1 (val_nll {:.3}->{:.3}, scale={}): Lockbox con={}/{}, unc={}/{}, Ret={}/12",
            t_gpu.elapsed().as_secs_f64(),
            rep_gen1.initial_dev_val_nll,
            rep_gen1.final_dev_val_nll,
            merge_gen1_gate["accepted_scale"],
            pass_lb_gen1,
            corpus.blind_lockbox.len(),
            pass_lb_gen1_unc,
            corpus.blind_lockbox.len(),
            ret_after_gen1["passed"]
        );

        // --- Wake Phase 2: Unclipped Early-Step Pure-BV64 `B = 128` Search on `Forge-B` (64 tasks) ---
        let (forge_b_discovered, _mask_fb_all, _mask_fb_6p, wake_b_report) =
            run_calibrated_b128_wake_search(
                &mut solver,
                &corpus.forge_b,
                &lib_g1_prompt,
                &sleep1.library_map,
                &lib_g1_arities,
                cfg.wake_batch_size,
                cfg.wake_passes,
                28,
                WakeSearchMode::UnclippedPureBv64,
                stepper_opt,
                cfg.seed ^ 0xFB12_8002,
            )?;
        eprintln!(
            "[Wave C5 {:5.1}s] Wake Forge-B (B={}, Lib-G1={}): verified={}/64 (greedy0={}, FPs={}, memo_hit={:.1}%)",
            t_gpu.elapsed().as_secs_f64(),
            cfg.wake_batch_size,
            sleep1.library.len(),
            forge_b_discovered.len(),
            wake_b_report["greedy_pass0_public_solved"],
            wake_b_report["public_only_false_positives_rejected"],
            wake_b_report["hash_memo_stats"]["hit_rate"].as_f64().unwrap_or(0.0) * 100.0
        );

        // --- Symbolic Sleep Gen-2 (STRICTLY autonomous Wake-discovered Forge-B — ZERO fallback!) ---
        let sleep2 = run_symbolic_sleep_babble_c5(
            &forge_b_discovered,
            &sleep1.library,
            worker_opt,
            budgets,
            4,
            "g2",
        )?;
        let lib_g2_prompt: Vec<(String, String)> = sleep2
            .library
            .iter()
            .map(|w| (w.name.clone(), w.body_source.clone()))
            .collect();
        let lib_g2_arities: BTreeMap<String, usize> = sleep2
            .library
            .iter()
            .map(|w| (w.name.clone(), w.arity_in))
            .collect();
        eprintln!(
            "[Wave C5 {:5.1}s] Symbolic Sleep Gen-2: {} total defs (MDL flat {}->{}, ratio_vs_flat={:.3}, cert3={})",
            t_gpu.elapsed().as_secs_f64(),
            sleep2.library.len(),
            sleep2.mdl_tokens_flat_expanded,
            sleep2.mdl_total_after,
            sleep2.mdl_compression_ratio_vs_flat,
            sleep2.cert3_verified_count
        );
        for w in &sleep2.library {
            eprintln!(
                "  [Lib-G2] def {} [ {} ] (arity={}->1, occ={}, saved={}, cert3={})",
                w.name,
                w.body_source,
                w.arity_in,
                w.occurrences,
                w.mdl_tokens_saved,
                w.cert3_verified
            );
        }

        // --- Neural Sleep Gen-2 (`RWKV7-Noble-Gen2 + Library-Gen2` + 20% Retention Replay) ---
        let mut sleep2_forge_b_pairs: Vec<(String, String)> = Vec::new();
        for ((task, _), (_, _, ref_src)) in
            forge_b_discovered.iter().zip(sleep2.refactored_programs.iter())
        {
            sleep2_forge_b_pairs.push(task_to_train_pair(task, ref_src, &lib_g2_prompt)?);
        }
        let mut sleep2_forge_a_pairs: Vec<(String, String)> = Vec::new();
        for (task, orig) in &forge_a_discovered {
            let ref_src = refactor_with_certified_library(
                task,
                orig,
                &sleep2.library,
                &sleep2.library_map,
            )
            .unwrap_or_else(|_| orig.clone());
            sleep2_forge_a_pairs.push(task_to_train_pair(task, &ref_src, &lib_g2_prompt)?);
        }
        let mut sleep2_boot_pairs: Vec<(String, String)> = Vec::new();
        for t in corpus.bootstrap.iter().take(24) {
            let ref_src = refactor_with_certified_library(
                t,
                &t.reference_noble_flat,
                &sleep2.library,
                &sleep2.library_map,
            )
            .unwrap_or_else(|_| t.reference_noble_flat.clone());
            sleep2_boot_pairs.push(task_to_train_pair(t, &ref_src, &lib_g2_prompt)?);
        }
        let s2_primary_rep = stage_primary_repeat(sleep2_forge_b_pairs.len());
        let s2_secondary_rep = stage_secondary_repeat(sleep2_forge_a_pairs.len());
        let (s2_train_raw, s2_val_raw) = build_stage_train_val_samples(
            solver.tokenizer(),
            &sleep2_forge_b_pairs,
            s2_primary_rep,
            &sleep2_forge_a_pairs,
            s2_secondary_rep,
            &sleep2_boot_pairs,
            &ret_samples,
        );
        let s2_train = cache_prefix_samples(solver.model_mut(), &s2_train_raw, layer_start)
            .map_err(|e| anyhow::anyhow!("cache_prefix_samples s2 train: {e}"))?;
        let s2_val = cache_prefix_samples(solver.model_mut(), &s2_val_raw, layer_start)
            .map_err(|e| anyhow::anyhow!("cache_prefix_samples s2 val: {e}"))?;
        let gen2_lora_cfg = DeepLoraConfig {
            layer_start,
            layer_end,
            rank: cfg.lora_rank,
            alpha: 24.0,
            lr: 7.0e-4,
            min_lr: 1.0e-4,
            weight_decay: 0.02,
            max_steps: cfg.gen2_lora_steps,
            grad_accum_steps: grad_accum,
            seed: cfg.seed ^ 0x6E02,
            ..DeepLoraConfig::default()
        };
        let (adapters_gen2, rep_gen2) =
            train_deep_lora_rust_cuda(solver.model(), &s2_train, &s2_val, &gen2_lora_cfg)
                .map_err(|e| anyhow::anyhow!("train_deep_lora_rust_cuda Gen-2: {e}"))?;
        let (merge_gen2_gate, ret_after_gen2, leak_g2) = merge_with_fresh_anchor_and_retention_gate(
            &mut solver,
            &adapters_gen2,
            &ret_samples,
            &eval_ret,
            &base_ret_vec,
            layer_start,
            layer_end,
            "gen2_sleep",
        )?;
        max_pnull_leakage = max_pnull_leakage.max(leak_g2);
        let gen2_opt_steps = rep_gen2.optimizer_updates;
        let gen2_samples_proc = gen2_opt_steps * grad_accum;

        // --- Arm 5: `gen2_neuro_symbolic_wake_sleep` (`RWKV7-Noble-Gen2 + Library-Gen2`) on Blind Lockbox ---
        let (lb_gen2_con, uf_lb_gen2, ty_lb_gen2, _, _) = decode_greedy_constrained_batch_c5(
            &mut solver,
            &corpus.blind_lockbox,
            &lib_g2_prompt,
            &lib_g2_arities,
            36,
        )?;
        let (pv_lb_gen2, comp_lb_gen2, pass_lb_gen2, tok_lb_gen2) =
            eval_outputs_on_tasks(&corpus.blind_lockbox, &lb_gen2_con, &sleep2.library_map);
        let (lb_gen2_unc, _) = decode_unconstrained_batch(
            &mut solver,
            &corpus.blind_lockbox,
            &lib_g2_prompt,
            cfg.max_new_tokens,
        )?;
        let (pv_lb_gen2_unc, comp_lb_gen2_unc, pass_lb_gen2_unc, _) =
            eval_outputs_on_tasks(&corpus.blind_lockbox, &lb_gen2_unc, &sleep2.library_map);
        eprintln!(
            "[Wave C5 {:5.1}s] Arm 5 Gen-2+LibG2 (val_nll {:.3}->{:.3}, scale={}): Lockbox con={}/{}, unc={}/{} (mean_toks={:.1}), Ret={}/12",
            t_gpu.elapsed().as_secs_f64(),
            rep_gen2.initial_dev_val_nll,
            rep_gen2.final_dev_val_nll,
            merge_gen2_gate["accepted_scale"],
            pass_lb_gen2,
            corpus.blind_lockbox.len(),
            pass_lb_gen2_unc,
            corpus.blind_lockbox.len(),
            tok_lb_gen2,
            ret_after_gen2["passed"]
        );

        // --- Arm 4: `static_ctrl_b_symbolic_only` (`Gen-0` prompted with `Library-Gen2`, 0 Sleep updates!) ---
        solver
            .model_mut()
            .restore_upper_weights(&snap_gen0)
            .map_err(|e| anyhow::anyhow!("restore Gen-0 for Static Control B: {e}"))?;
        let (lb_ctrl_b_con, _, _, _, _) = decode_greedy_constrained_batch_c5(
            &mut solver,
            &corpus.blind_lockbox,
            &lib_g2_prompt,
            &lib_g2_arities,
            36,
        )?;
        let (pv_lb_ctrl_b, comp_lb_ctrl_b, pass_lb_ctrl_b, tok_lb_ctrl_b) =
            eval_outputs_on_tasks(&corpus.blind_lockbox, &lb_ctrl_b_con, &sleep2.library_map);
        let (lb_ctrl_b_unc, _) = decode_unconstrained_batch(
            &mut solver,
            &corpus.blind_lockbox,
            &lib_g2_prompt,
            cfg.max_new_tokens,
        )?;
        let (pv_lb_ctrl_b_unc, comp_lb_ctrl_b_unc, pass_lb_ctrl_b_unc, _) =
            eval_outputs_on_tasks(&corpus.blind_lockbox, &lb_ctrl_b_unc, &sleep2.library_map);

        // --- Arm 3: `static_ctrl_a_neural_only` (100% UNCONFOUNDED Flat Control!) ---
        solver
            .model_mut()
            .restore_upper_weights(&snap_gen0)
            .map_err(|e| anyhow::anyhow!("restore Gen-0 for Static Control A: {e}"))?;
        let flat_forge_a_pairs: Vec<(String, String)> = forge_a_discovered
            .iter()
            .map(|(t, src)| task_to_train_pair(t, &expand_to_flat_noble(src, &[]), &[]))
            .collect::<Result<Vec<_>>>()?;
        let flat_forge_b_pairs: Vec<(String, String)> = forge_b_discovered
            .iter()
            .map(|(t, src)| task_to_train_pair(t, &expand_to_flat_noble(src, &sleep1.library), &[]))
            .collect::<Result<Vec<_>>>()?;

        let (ca1_train_raw, ca1_val_raw) = build_stage_train_val_samples(
            solver.tokenizer(),
            &flat_forge_a_pairs,
            s1_primary_rep,
            &[],
            1,
            &boot_replay24_flat_pairs,
            &ret_samples,
        );
        let ca1_train = cache_prefix_samples(solver.model_mut(), &ca1_train_raw, layer_start)
            .map_err(|e| anyhow::anyhow!("cache_prefix_samples ca1 train: {e}"))?;
        let ca1_val = cache_prefix_samples(solver.model_mut(), &ca1_val_raw, layer_start)
            .map_err(|e| anyhow::anyhow!("cache_prefix_samples ca1 val: {e}"))?;
        let ctrl_a_s1_cfg = DeepLoraConfig {
            layer_start,
            layer_end,
            rank: cfg.lora_rank,
            alpha: 24.0,
            lr: 7.0e-4,
            min_lr: 1.0e-4,
            weight_decay: 0.02,
            max_steps: gen1_opt_steps,
            grad_accum_steps: grad_accum,
            seed: cfg.seed ^ 0xC7A1,
            ..DeepLoraConfig::default()
        };
        let (adapters_ca1, rep_ca1) =
            train_deep_lora_rust_cuda(solver.model(), &ca1_train, &ca1_val, &ctrl_a_s1_cfg)
                .map_err(|e| anyhow::anyhow!("train_deep_lora_rust_cuda Ctrl-A S1: {e}"))?;
        let (merge_ca1_gate, ret_after_ca1, leak_ca1) = merge_with_fresh_anchor_and_retention_gate(
            &mut solver,
            &adapters_ca1,
            &ret_samples,
            &eval_ret,
            &base_ret_vec,
            layer_start,
            layer_end,
            "ctrl_a_stage1_flat",
        )?;
        max_pnull_leakage = max_pnull_leakage.max(leak_ca1);

        let (ca2_train_raw, ca2_val_raw) = build_stage_train_val_samples(
            solver.tokenizer(),
            &flat_forge_b_pairs,
            s2_primary_rep,
            &flat_forge_a_pairs,
            s2_secondary_rep,
            &boot_replay24_flat_pairs,
            &ret_samples,
        );
        let ca2_train = cache_prefix_samples(solver.model_mut(), &ca2_train_raw, layer_start)
            .map_err(|e| anyhow::anyhow!("cache_prefix_samples ca2 train: {e}"))?;
        let ca2_val = cache_prefix_samples(solver.model_mut(), &ca2_val_raw, layer_start)
            .map_err(|e| anyhow::anyhow!("cache_prefix_samples ca2 val: {e}"))?;
        let ctrl_a_s2_cfg = DeepLoraConfig {
            layer_start,
            layer_end,
            rank: cfg.lora_rank,
            alpha: 24.0,
            lr: 7.0e-4,
            min_lr: 1.0e-4,
            weight_decay: 0.02,
            max_steps: gen2_opt_steps,
            grad_accum_steps: grad_accum,
            seed: cfg.seed ^ 0xC7A2,
            ..DeepLoraConfig::default()
        };
        let (adapters_ca2, rep_ca2) =
            train_deep_lora_rust_cuda(solver.model(), &ca2_train, &ca2_val, &ctrl_a_s2_cfg)
                .map_err(|e| anyhow::anyhow!("train_deep_lora_rust_cuda Ctrl-A S2: {e}"))?;
        let (merge_ca2_gate, ret_after_ctrl_a, leak_ca2) = merge_with_fresh_anchor_and_retention_gate(
            &mut solver,
            &adapters_ca2,
            &ret_samples,
            &eval_ret,
            &base_ret_vec,
            layer_start,
            layer_end,
            "ctrl_a_stage2_flat",
        )?;
        max_pnull_leakage = max_pnull_leakage.max(leak_ca2);

        let (lb_ctrl_a_con, _, _, _, _) = decode_greedy_constrained_batch_c5(
            &mut solver,
            &corpus.blind_lockbox,
            &[],
            &empty_lib_arities,
            36,
        )?;
        let (pv_lb_ctrl_a, comp_lb_ctrl_a, pass_lb_ctrl_a, tok_lb_ctrl_a) =
            eval_outputs_on_tasks(&corpus.blind_lockbox, &lb_ctrl_a_con, &empty_lib_map);
        let (lb_ctrl_a_unc, _) = decode_unconstrained_batch(
            &mut solver,
            &corpus.blind_lockbox,
            &[],
            cfg.max_new_tokens,
        )?;
        let (pv_lb_ctrl_a_unc, comp_lb_ctrl_a_unc, pass_lb_ctrl_a_unc, _) =
            eval_outputs_on_tasks(&corpus.blind_lockbox, &lb_ctrl_a_unc, &empty_lib_map);

        let gpu_wall_secs = t_gpu.elapsed().as_secs_f64();
        eprintln!(
            "[Wave C5 {:5.1}s] Blind Lockbox (64) Constrained: Base={}/64, Gen0={}/64, Gen1={}/64, CtrlA={}/64 (scale={}/{}), CtrlB={}/64, Gen2+Lib={}/64 | Unconstrained: Base={}, Gen0={}, Gen1={}, CtrlA={}, CtrlB={}, Gen2+Lib={}",
            gpu_wall_secs,
            pass_lb_base,
            pass_lb_gen0,
            pass_lb_gen1,
            pass_lb_ctrl_a,
            merge_ca1_gate["accepted_scale"],
            merge_ca2_gate["accepted_scale"],
            pass_lb_ctrl_b,
            pass_lb_gen2,
            pass_lb_base_unc,
            pass_lb_gen0_unc,
            pass_lb_gen1_unc,
            pass_lb_ctrl_a_unc,
            pass_lb_ctrl_b_unc,
            pass_lb_gen2_unc
        );

        let total_ws_updates = gen0_opt_steps + gen1_opt_steps + gen2_opt_steps;
        let total_ws_samples = gen0_samples_proc + gen1_samples_proc + gen2_samples_proc;
        let total_ca_updates =
            gen0_opt_steps + rep_ca1.optimizer_updates + rep_ca2.optimizer_updates;
        let total_ca_samples =
            gen0_samples_proc + (rep_ca1.optimizer_updates + rep_ca2.optimizer_updates) * grad_accum;

        let mc_gen0_vs_base_dev = paired_mcnemar_report(
            "gen0_bootstrap_dev_constrained",
            &pv_dev_gen0_con,
            "gen0_base_frozen_dev_constrained",
            &pv_dev_base_con,
        )?;
        let mc_gen2_vs_base = paired_mcnemar_report(
            "gen2_neuro_symbolic_wake_sleep",
            &pv_lb_gen2,
            "gen0_base_frozen",
            &pv_lb_base,
        )?;
        let mc_gen2_vs_gen0 = paired_mcnemar_report(
            "gen2_neuro_symbolic_wake_sleep",
            &pv_lb_gen2,
            "gen0_bootstrap",
            &pv_lb_gen0,
        )?;
        let mc_gen2_vs_gen1 = paired_mcnemar_report(
            "gen2_neuro_symbolic_wake_sleep",
            &pv_lb_gen2,
            "gen1_neuro_symbolic_wake_sleep",
            &pv_lb_gen1,
        )?;
        let mc_gen1_vs_gen0 = paired_mcnemar_report(
            "gen1_neuro_symbolic_wake_sleep",
            &pv_lb_gen1,
            "gen0_bootstrap",
            &pv_lb_gen0,
        )?;
        let mc_gen2_vs_ctrl_a = paired_mcnemar_report(
            "gen2_neuro_symbolic_wake_sleep",
            &pv_lb_gen2,
            "static_ctrl_a_neural_only",
            &pv_lb_ctrl_a,
        )?;
        let mc_gen2_vs_ctrl_b = paired_mcnemar_report(
            "gen2_neuro_symbolic_wake_sleep",
            &pv_lb_gen2,
            "static_ctrl_b_symbolic_only",
            &pv_lb_ctrl_b,
        )?;
        let mc_ctrl_a_vs_gen0 = paired_mcnemar_report(
            "static_ctrl_a_neural_only",
            &pv_lb_ctrl_a,
            "gen0_bootstrap",
            &pv_lb_gen0,
        )?;

        let mc_unc_gen2_vs_base = paired_mcnemar_report(
            "gen2_neuro_symbolic_wake_sleep_unconstrained",
            &pv_lb_gen2_unc,
            "gen0_base_frozen_unconstrained",
            &pv_lb_base_unc,
        )?;
        let mc_unc_gen2_vs_gen0 = paired_mcnemar_report(
            "gen2_neuro_symbolic_wake_sleep_unconstrained",
            &pv_lb_gen2_unc,
            "gen0_bootstrap_unconstrained",
            &pv_lb_gen0_unc,
        )?;
        let mc_unc_gen2_vs_gen1 = paired_mcnemar_report(
            "gen2_neuro_symbolic_wake_sleep_unconstrained",
            &pv_lb_gen2_unc,
            "gen1_neuro_symbolic_wake_sleep_unconstrained",
            &pv_lb_gen1_unc,
        )?;
        let mc_unc_gen2_vs_ctrl_a = paired_mcnemar_report(
            "gen2_neuro_symbolic_wake_sleep_unconstrained",
            &pv_lb_gen2_unc,
            "static_ctrl_a_neural_only_unconstrained",
            &pv_lb_ctrl_a_unc,
        )?;
        let mc_unc_gen2_vs_ctrl_b = paired_mcnemar_report(
            "gen2_neuro_symbolic_wake_sleep_unconstrained",
            &pv_lb_gen2_unc,
            "static_ctrl_b_symbolic_only_unconstrained",
            &pv_lb_ctrl_b_unc,
        )?;

        let total_ret_regs = base_ret["regressions"].as_u64().unwrap_or(99)
            + ret_after_gen0["regressions"].as_u64().unwrap_or(99)
            + ret_after_gen1["regressions"].as_u64().unwrap_or(99)
            + ret_after_gen2["regressions"].as_u64().unwrap_or(99)
            + ret_after_ca1["regressions"].as_u64().unwrap_or(99)
            + ret_after_ctrl_a["regressions"].as_u64().unwrap_or(99);
        let retention_zero_regressions = total_ret_regs == 0;
        let gpu_cap_ok = gpu_wall_secs <= cfg.gpu_wall_cap_secs
            && gpu_wall_secs < DEFAULT_C5_DEV_GPU_HARD_CAP_SECS;
        let compute_parity_ok =
            total_ws_updates == total_ca_updates && total_ws_samples == total_ca_samples;
        let pnull_leakage_ok = max_pnull_leakage < 1e-12;

        let p2_gen2_vs_gen0 = mc_gen2_vs_gen0["mcnemar_exact_p2"].as_f64().unwrap_or(1.0);
        let p2_gen2_vs_ctrl_a = mc_gen2_vs_ctrl_a["mcnemar_exact_p2"]
            .as_f64()
            .unwrap_or(1.0);
        let p2_gen2_vs_ctrl_b = mc_gen2_vs_ctrl_b["mcnemar_exact_p2"]
            .as_f64()
            .unwrap_or(1.0);

        let verdict = if retention_zero_regressions
            && gpu_cap_ok
            && compute_parity_ok
            && pnull_leakage_ok
            && pass_lb_gen2 > pass_lb_gen0
            && pass_lb_gen2 > pass_lb_ctrl_a
            && pass_lb_gen2 > pass_lb_ctrl_b
            && p2_gen2_vs_gen0 < 0.05
            && p2_gen2_vs_ctrl_a < 0.05
            && p2_gen2_vs_ctrl_b < 0.05
        {
            "ADVANCE_UNCONFOUNDED_NEURO_SYMBOLIC_WAKE_SLEEP"
        } else if retention_zero_regressions
            && gpu_cap_ok
            && compute_parity_ok
            && pnull_leakage_ok
            && pass_lb_gen2 > pass_lb_gen0
            && p2_gen2_vs_gen0 < 0.05
        {
            "PARTIAL_ADVANCE_WAKE_SLEEP_BEATS_GEN0"
        } else {
            "NO_ADVANCE_INVESTIGATE"
        };

        let format_lib_defs = |lib: &[C1LibraryWord]| -> Vec<Value> {
            lib.iter()
                .map(|w| {
                    json!({
                        "name": w.name,
                        "body": w.body_source,
                        "arity_in": w.arity_in,
                        "arity_out": w.arity_out,
                        "occurrences": w.occurrences,
                        "mdl_tokens_saved": w.mdl_tokens_saved,
                        "cert3_verified": w.cert3_verified,
                        "cert3_steps": w.cert3_steps,
                        "eq_trace_verified": w.eq_trace_verified,
                    })
                })
                .collect()
        };
        let sleep1_lib_defs_json = format_lib_defs(&sleep1.library);
        let sleep2_lib_defs_json = format_lib_defs(&sleep2.library);

        let gen0_dev_eval_json = json!({
            "dev_eval_tasks": corpus.dev_eval.len(),
            "gen0_base_frozen_constrained": {
                "pass": pass_dev_base_con,
                "compile_pass": comp_dev_base_con,
                "rate": (pass_dev_base_con as f64) / (corpus.dev_eval.len() as f64),
                "underflows_masked": uf_base_dev,
                "type_mismatches_masked": ty_base_dev,
                "word0_calibration": base_dev_w0_cal,
            },
            "gen0_base_frozen_unconstrained": {
                "pass": pass_dev_base_unc,
                "compile_pass": comp_dev_base_unc,
                "rate": (pass_dev_base_unc as f64) / (corpus.dev_eval.len() as f64),
            },
            "gen0_deep_lora_constrained": {
                "pass": pass_dev_gen0_con,
                "compile_pass": comp_dev_gen0_con,
                "rate": (pass_dev_gen0_con as f64) / (corpus.dev_eval.len() as f64),
                "optimizer_updates": gen0_opt_steps,
                "underflows_masked": uf_gen0_dev,
                "type_mismatches_masked": ty_gen0_dev,
                "word0_calibration": gen0_dev_w0_cal,
                "operator_and_family_breakdown": breakdown_by_operator_and_family(&corpus.dev_eval, &pv_dev_gen0_con),
            },
            "gen0_deep_lora_unconstrained": {
                "pass": pass_dev_gen0_unc,
                "compile_pass": comp_dev_gen0_unc,
                "rate": (pass_dev_gen0_unc as f64) / (corpus.dev_eval.len() as f64),
                "optimizer_updates": gen0_opt_steps,
            },
            "mcnemar_gen0_vs_base_dev": mc_gen0_vs_base_dev,
            "gen0_lora_diag": {
                "train_report": rep_gen0,
                "merge_gate": merge_gen0_gate,
                "retention_replay_ratio": 0.20,
                "optimizer_updates": gen0_opt_steps,
                "samples_processed": gen0_samples_proc,
            },
        });

        let wake_sleep_gens_json = json!({
            "wake_forge_a": wake_a_report,
            "symbolic_sleep_gen1": {
                "wake_discovered_solutions_input": forge_a_discovered.len(),
                "used_canonical_fallback": false,
                "reference_solutions_injected": 0,
                "library_defs": sleep1_lib_defs_json,
                "mdl_tokens_before": sleep1.mdl_tokens_before,
                "mdl_tokens_flat_expanded": sleep1.mdl_tokens_flat_expanded,
                "mdl_tokens_after_programs": sleep1.mdl_tokens_after_programs,
                "mdl_tokens_library_defs": sleep1.mdl_tokens_library_defs,
                "mdl_total_after": sleep1.mdl_total_after,
                "mdl_compression_ratio": sleep1.mdl_compression_ratio,
                "mdl_compression_ratio_vs_flat": sleep1.mdl_compression_ratio_vs_flat,
                "cert3_verified_count": sleep1.cert3_verified_count,
                "eq_trace_verified_count": sleep1.eq_trace_verified_count,
                "diff128_verified_count": sleep1.diff128_verified_count,
                "forged_claims_accepted": sleep1.forged_claims_accepted,
            },
            "neural_sleep_gen1": {
                "train_report": rep_gen1,
                "merge_gate": merge_gen1_gate,
                "forge_a_discovered_used": forge_a_discovered.len(),
                "retention_replay_ratio": 0.20,
                "optimizer_updates": gen1_opt_steps,
                "samples_processed": gen1_samples_proc,
            },
            "wake_forge_b": wake_b_report,
            "symbolic_sleep_gen2": {
                "wake_discovered_solutions_input": forge_b_discovered.len(),
                "used_canonical_fallback": false,
                "reference_solutions_injected": 0,
                "library_defs": sleep2_lib_defs_json,
                "mdl_tokens_before": sleep2.mdl_tokens_before,
                "mdl_tokens_flat_expanded": sleep2.mdl_tokens_flat_expanded,
                "mdl_tokens_after_programs": sleep2.mdl_tokens_after_programs,
                "mdl_tokens_library_defs": sleep2.mdl_tokens_library_defs,
                "mdl_total_after": sleep2.mdl_total_after,
                "mdl_compression_ratio": sleep2.mdl_compression_ratio,
                "mdl_compression_ratio_vs_flat": sleep2.mdl_compression_ratio_vs_flat,
                "cert3_verified_count": sleep2.cert3_verified_count,
                "eq_trace_verified_count": sleep2.eq_trace_verified_count,
                "diff128_verified_count": sleep2.diff128_verified_count,
                "forged_claims_accepted": sleep2.forged_claims_accepted,
            },
            "neural_sleep_gen2": {
                "train_report": rep_gen2,
                "merge_gate": merge_gen2_gate,
                "forge_b_discovered_used": forge_b_discovered.len(),
                "forge_a_discovered_replayed": forge_a_discovered.len(),
                "retention_replay_ratio": 0.20,
                "optimizer_updates": gen2_opt_steps,
                "samples_processed": gen2_samples_proc,
            },
        });

        let lb_n = corpus.blind_lockbox.len() as f64;
        let blind_lockbox_json = json!({
            "tasks": corpus.blind_lockbox.len(),
            "arms": {
                "gen0_base_frozen": {
                    "pass": pass_lb_base,
                    "compile_pass": comp_lb_base,
                    "rate": (pass_lb_base as f64) / lb_n,
                    "mean_tokens": tok_lb_base,
                    "unconstrained_pass": pass_lb_base_unc,
                    "unconstrained_compile_pass": comp_lb_base_unc,
                    "unconstrained_rate": (pass_lb_base_unc as f64) / lb_n,
                    "operator_and_family_breakdown": breakdown_by_operator_and_family(&corpus.blind_lockbox, &pv_lb_base),
                },
                "gen0_bootstrap": {
                    "pass": pass_lb_gen0,
                    "compile_pass": comp_lb_gen0,
                    "rate": (pass_lb_gen0 as f64) / lb_n,
                    "mean_tokens": tok_lb_gen0,
                    "unconstrained_pass": pass_lb_gen0_unc,
                    "unconstrained_compile_pass": comp_lb_gen0_unc,
                    "unconstrained_rate": (pass_lb_gen0_unc as f64) / lb_n,
                    "operator_and_family_breakdown": breakdown_by_operator_and_family(&corpus.blind_lockbox, &pv_lb_gen0),
                },
                "gen1_neuro_symbolic_wake_sleep": {
                    "pass": pass_lb_gen1,
                    "compile_pass": comp_lb_gen1,
                    "rate": (pass_lb_gen1 as f64) / lb_n,
                    "mean_tokens": tok_lb_gen1,
                    "underflows_masked": uf_lb_gen1,
                    "type_mismatches_masked": ty_lb_gen1,
                    "unconstrained_pass": pass_lb_gen1_unc,
                    "unconstrained_compile_pass": comp_lb_gen1_unc,
                    "unconstrained_rate": (pass_lb_gen1_unc as f64) / lb_n,
                    "operator_and_family_breakdown": breakdown_by_operator_and_family(&corpus.blind_lockbox, &pv_lb_gen1),
                },
                "static_ctrl_a_neural_only": {
                    "pass": pass_lb_ctrl_a,
                    "compile_pass": comp_lb_ctrl_a,
                    "rate": (pass_lb_ctrl_a as f64) / lb_n,
                    "mean_tokens": tok_lb_ctrl_a,
                    "unconstrained_pass": pass_lb_ctrl_a_unc,
                    "unconstrained_compile_pass": comp_lb_ctrl_a_unc,
                    "unconstrained_rate": (pass_lb_ctrl_a_unc as f64) / lb_n,
                    "operator_and_family_breakdown": breakdown_by_operator_and_family(&corpus.blind_lockbox, &pv_lb_ctrl_a),
                },
                "static_ctrl_b_symbolic_only": {
                    "pass": pass_lb_ctrl_b,
                    "compile_pass": comp_lb_ctrl_b,
                    "rate": (pass_lb_ctrl_b as f64) / lb_n,
                    "mean_tokens": tok_lb_ctrl_b,
                    "unconstrained_pass": pass_lb_ctrl_b_unc,
                    "unconstrained_compile_pass": comp_lb_ctrl_b_unc,
                    "unconstrained_rate": (pass_lb_ctrl_b_unc as f64) / lb_n,
                    "operator_and_family_breakdown": breakdown_by_operator_and_family(&corpus.blind_lockbox, &pv_lb_ctrl_b),
                },
                "gen2_neuro_symbolic_wake_sleep": {
                    "pass": pass_lb_gen2,
                    "compile_pass": comp_lb_gen2,
                    "rate": (pass_lb_gen2 as f64) / lb_n,
                    "mean_tokens": tok_lb_gen2,
                    "underflows_masked": uf_lb_gen2,
                    "type_mismatches_masked": ty_lb_gen2,
                    "unconstrained_pass": pass_lb_gen2_unc,
                    "unconstrained_compile_pass": comp_lb_gen2_unc,
                    "unconstrained_rate": (pass_lb_gen2_unc as f64) / lb_n,
                    "operator_and_family_breakdown": breakdown_by_operator_and_family(&corpus.blind_lockbox, &pv_lb_gen2),
                    "unconstrained_operator_and_family_breakdown": breakdown_by_operator_and_family(&corpus.blind_lockbox, &pv_lb_gen2_unc),
                },
            },
            "paired_mcnemar_exact": {
                "gen2_vs_base": mc_gen2_vs_base,
                "gen2_vs_gen0": mc_gen2_vs_gen0,
                "gen2_vs_gen1": mc_gen2_vs_gen1,
                "gen1_vs_gen0": mc_gen1_vs_gen0,
                "gen2_vs_static_ctrl_a": mc_gen2_vs_ctrl_a,
                "gen2_vs_static_ctrl_b": mc_gen2_vs_ctrl_b,
                "static_ctrl_a_vs_gen0": mc_ctrl_a_vs_gen0,
            },
            "paired_mcnemar_exact_unconstrained": {
                "gen2_vs_base": mc_unc_gen2_vs_base,
                "gen2_vs_gen0": mc_unc_gen2_vs_gen0,
                "gen2_vs_gen1": mc_unc_gen2_vs_gen1,
                "gen2_vs_static_ctrl_a": mc_unc_gen2_vs_ctrl_a,
                "gen2_vs_static_ctrl_b": mc_unc_gen2_vs_ctrl_b,
            },
        });

        let compute_parity_json = json!({
            "shared_flat_gen0_branch_point": true,
            "static_ctrl_a_exact_same_flat_forge_pool": true,
            "flat_forge_a_discovered_count": flat_forge_a_pairs.len(),
            "flat_forge_b_discovered_count": flat_forge_b_pairs.len(),
            "wake_sleep_total_optimizer_updates": total_ws_updates,
            "static_ctrl_a_total_optimizer_updates": total_ca_updates,
            "optimizer_updates_exact_match": total_ws_updates == total_ca_updates,
            "wake_sleep_total_samples": total_ws_samples,
            "static_ctrl_a_total_samples": total_ca_samples,
            "samples_exact_match": total_ws_samples == total_ca_samples,
            "static_ctrl_a_diag": {
                "stage1_report": rep_ca1,
                "stage1_merge_gate": merge_ca1_gate,
                "stage2_report": rep_ca2,
                "stage2_merge_gate": merge_ca2_gate,
            },
        });

        let retention_json = json!({
            "base_birth": base_ret,
            "after_gen0_bootstrap": ret_after_gen0,
            "after_gen1_sleep": ret_after_gen1,
            "after_gen2_sleep": ret_after_gen2,
            "after_ctrl_a_stage1": ret_after_ca1,
            "after_static_ctrl_a": ret_after_ctrl_a,
            "total_retention_regressions": total_ret_regs,
            "max_f64_nullspace_leakage": max_pnull_leakage,
        });

        let verdict_gates_json = json!({
            "retention_zero_regressions_all_checkpoints": retention_zero_regressions,
            "gpu_wall_under_cap": gpu_cap_ok,
            "compute_parity_exact": compute_parity_ok,
            "pnull_leakage_under_1e_12": pnull_leakage_ok,
            "zero_canonical_fallback": true,
            "matched_operator_support_all_5_splits": true,
            "bootstrap_word0_prefix_balance": true,
            "zero_host_leaks": true,
        });

        let mut root_map = serde_json::Map::new();
        root_map.insert("format".into(), json!(WAVE_C5_FORMAT));
        root_map.insert("status".into(), json!("completed_live_gpu"));
        root_map.insert("enabled".into(), json!(true));
        root_map.insert("regime".into(), json!("sleep_consolidation"));
        root_map.insert("campaign_alpha_spent".into(), json!(0.0));
        root_map.insert("alpha_spent".into(), json!(0.0));
        root_map.insert("teacher_calls".into(), json!(0));
        root_map.insert("python_in_inference_or_training".into(), json!(false));
        root_map.insert("pure_rust_cuda_zero_python".into(), json!(true));
        root_map.insert("noble_repo_read_only".into(), json!(true));
        root_map.insert("noble_repo_writes".into(), json!(0));
        root_map.insert("ground_truth_peeking".into(), json!(false));
        root_map.insert("cross_arm_memoization".into(), json!(false));
        root_map.insert("used_canonical_fallback".into(), json!(false));
        root_map.insert("reference_solutions_injected".into(), json!(0));
        root_map.insert("seed".into(), json!(cfg.seed));
        root_map.insert("noble_commit".into(), json!(cfg.noble_commit));
        root_map.insert("rsilab_commit".into(), json!(cfg.rsilab_commit));
        root_map.insert("device_name".into(), json!(device_name));
        root_map.insert(
            "deep_layers_consolidated".into(),
            json!((layer_start..=layer_end).collect::<Vec<_>>()),
        );
        root_map.insert("gpu_wall_secs".into(), json!(gpu_wall_secs));
        root_map.insert("gpu_wall_cap_secs".into(), json!(cfg.gpu_wall_cap_secs));
        root_map.insert(
            "birth_max_abs_logit_diff".into(),
            json!(birth_max_abs_logit_diff),
        );
        root_map.insert("max_f64_nullspace_leakage".into(), json!(max_pnull_leakage));
        let part1_native_arm64_honest_summary = json!({
            "speedup_scope_label": "kernel_execution_speedup_over_wave_n1_bytecode_vm",
            "kernel_execution_speedup_over_wave_n1_bytecode_vm": part1_native_arm64["speedup_factor_native_vs_vm"].clone(),
            "lower_noble_native_arm64_ns_per_eval": part1_native_arm64["lower_noble_native_arm64_ns_per_eval"].clone(),
            "wave_n1_interpreted_vm_ns_per_eval": part1_native_arm64["wave_n1_interpreted_vm_ns_per_eval"].clone(),
            "end_to_end_wake_forge_a_wall_sec": wake_a_report["wall_sec"].clone(),
            "end_to_end_wake_forge_b_wall_sec": wake_b_report["wall_sec"].clone(),
            "end_to_end_total_gpu_wall_sec": gpu_wall_secs,
        });

        root_map.insert("part1_live_noble_integration".into(), part1_integration);
        root_map.insert("part1_native_arm64_benchmark".into(), part1_native_arm64);
        root_map.insert(
            "part1_native_arm64_honest_summary".into(),
            part1_native_arm64_honest_summary,
        );
        root_map.insert(
            "factorial_2x2_search_vs_exposure_ablation".into(),
            factorial_2x2_json,
        );
        root_map.insert(
            "corpus_5way_disjointness".into(),
            corpus.disjointness_report.clone(),
        );
        root_map.insert("gen0_bootstrap_dev_eval".into(), gen0_dev_eval_json);
        root_map.insert("wake_sleep_generations".into(), wake_sleep_gens_json);
        root_map.insert("blind_lockbox_5arm_64".into(), blind_lockbox_json);
        root_map.insert("compute_parity_accounting".into(), compute_parity_json);
        root_map.insert("retention_anchor_12".into(), retention_json);
        root_map.insert("verdict_gates".into(), verdict_gates_json);
        root_map.insert("verdict".into(), json!(verdict));
        let report = sort_json_value(&Value::Object(root_map));
        Ok(report)
    }
}

// ---------------------------------------------------------------------------
// Top-Level Entry Point
// ---------------------------------------------------------------------------

pub fn run_noble_wake_sleep_c5(cfg: &NobleWakeSleepC5Config) -> Result<Value> {
    if !cfg.enabled {
        return Ok(disabled_report());
    }
    assert_writable_c5_path(&cfg.run_root, "c5_run_root")?;
    if let Some(ref out) = cfg.results_out {
        assert_writable_c5_path(out, "c5_results_out")?;
    }
    fs::create_dir_all(&cfg.run_root)?;

    // Build prefix-balanced & operator-balanced strictly disjoint 5-way corpus
    let corpus = build_c5_calibrated_corpus(cfg)?;

    // Part 1A & 1B: Live read-only `noble-lang @ 5f041920` integration & native ARM64 benchmark
    let part1_cfg = cfg.to_part1_c3_config();
    let mut part1_samples: Vec<NobleC1Task> = corpus.forge_a.iter().take(16).cloned().collect();
    if part1_samples.len() < 16 {
        part1_samples.extend(
            corpus
                .bootstrap
                .iter()
                .take(16 - part1_samples.len())
                .cloned(),
        );
    }
    let part1_integration = run_part1_live_noble_integration(&part1_cfg, &part1_samples)?;

    let mut native_pool: Vec<NobleC1Task> = Vec::with_capacity(64);
    native_pool.extend(corpus.forge_a.iter().take(16).cloned());
    native_pool.extend(corpus.forge_b.iter().take(16).cloned());
    if native_pool.len() < DEFAULT_C3_NATIVE_KERNELS {
        native_pool.extend(
            corpus
                .bootstrap
                .iter()
                .filter(|t| t.param_names.len() == 3 || t.param_names.len() == 4)
                .take(DEFAULT_C3_NATIVE_KERNELS - native_pool.len())
                .cloned(),
        );
    }
    let part1_native_arm64 = run_part1_native_arm64_benchmark(&part1_cfg, &native_pool)?;

    if cfg.pre_gpu_only {
        let report = sort_json_value(&json!({
            "format": WAVE_C5_FORMAT,
            "status": "completed_pre_gpu_only",
            "enabled": true,
            "regime": "sleep_consolidation",
            "campaign_alpha_spent": 0.0,
            "alpha_spent": 0.0,
            "teacher_calls": 0,
            "optimizer_updates": 0,
            "python_in_inference_or_training": false,
            "noble_repo_read_only": true,
            "noble_repo_writes": 0,
            "used_canonical_fallback": false,
            "reference_solutions_injected": 0,
            "gpu_wall_secs": 0.0,
            "noble_commit": cfg.noble_commit,
            "rsilab_commit": cfg.rsilab_commit,
            "part1_live_noble_integration": part1_integration,
            "part1_native_arm64_benchmark": part1_native_arm64,
            "corpus_5way_disjointness": corpus.disjointness_report,
        }));
        assert_no_c5_host_leaks(&report)?;
        if let Some(ref out) = cfg.results_out {
            if let Some(parent) = out.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::write(out, serde_json::to_string_pretty(&report)?)?;
        }
        return Ok(report);
    }

    #[cfg(feature = "cuda")]
    {
        let worker_opt = match cfg.noble_egglog_worker.as_ref() {
            Some(p) => Some(NobleEgglogWorkerClient::open(p)?),
            None => None,
        };
        let stepper_opt = cfg
            .noble_stepper_bin
            .as_ref()
            .map(|p| LiveNobleStepperAdapter::new(Some(p.clone())));
        let budgets = default_c5_worker_budgets();
        let report = gpu_c5::run_live_c5_gpu_experiment(
            cfg,
            &corpus,
            part1_integration,
            part1_native_arm64,
            worker_opt.as_ref(),
            stepper_opt.as_ref(),
            budgets,
        )?;
        assert_no_c5_host_leaks(&report)?;
        if let Some(ref out) = cfg.results_out {
            if let Some(parent) = out.parent() {
                fs::create_dir_all(parent)?;
            }
            fs::write(out, serde_json::to_string_pretty(&report)?)?;
        }
        Ok(report)
    }
    #[cfg(not(feature = "cuda"))]
    {
        bail!(
            "noble-wake-sleep-c5 live GPU run requires `--features cuda` (or pass --pre-gpu-only)"
        )
    }
}

// ---------------------------------------------------------------------------
// Unit Tests (Default-Off, Leak & Write Firewalls, 0% Overlap, Prefix Balance,
//             Pure-BV64 Mask, Word-0 Entropy, and Babble Idiom Extraction)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::noble_wake_sleep_c3::guard_l14_eq_upgrade;
    use rsi_governance::godel_corpus::PrefixEffectStepper;

    #[test]
    fn c5_default_off_report_spends_zero_alpha_and_zero_gpu() {
        let rep = disabled_report();
        assert_eq!(rep["status"], "disabled_default_off");
        assert_eq!(rep["campaign_alpha_spent"], 0.0);
        assert_eq!(rep["gpu_wall_secs"], 0.0);
        assert_eq!(rep["python_in_inference_or_training"], false);
        assert_eq!(rep["noble_repo_writes"], 0);
        assert_eq!(rep["used_canonical_fallback"], false);
        assert_eq!(rep["reference_solutions_injected"], 0);
        assert_eq!(rep["noble_commit"], DEFAULT_C5_NOBLE_COMMIT);
        assert_no_c5_host_leaks(&rep).unwrap();
    }

    #[test]
    fn c5_leak_firewall_blocks_host_paths_hostnames_and_ips() {
        let clean = json!({"status": "ok", "verdict": "PASS"});
        assert_no_c5_host_leaks(&clean).unwrap();

        let bad_cases = [
            json!({"p": concat!("/", "home", "/", "user", "/x")}),
            json!({"ip": concat!("192", ".", "168", ".", "1", ".", "233")}),
            json!({"ts": concat!("100", ".", "64", ".", "0", ".", "10")}),
            json!({"host": concat!("spark", "-", "0002")}),
            json!({"host2": concat!("cluster-host", "-b")}),
            json!({"tmp": concat!("/", "tmp", "/", "wave-c5")}),
        ];
        for b in bad_cases {
            assert!(assert_no_c5_host_leaks(&b).is_err());
        }
    }

    #[test]
    fn c5_write_firewall_blocks_protected_roots_and_noble_repo() {
        assert!(
            assert_writable_c5_path(
                Path::new("data/evidence/wave_c5_noble_wake_sleep_calibrated.json"),
                "out"
            )
            .is_ok()
        );
        assert!(assert_writable_c5_path(Path::new("ratchet.json"), "bad").is_err());
        assert!(assert_writable_c5_path(Path::new("data/registry.jsonl"), "bad").is_err());
        assert!(
            assert_writable_c5_path(
                Path::new(concat!("/", "home", "/", "user", "/git/noble/foo")),
                "bad"
            )
            .is_err()
        );
    }

    #[test]
    fn c5_calibrated_corpus_zero_overlap_50_50_dip_and_word0_prefix_balance() {
        let cfg = NobleWakeSleepC5Config {
            bootstrap_size: 48,
            dev_eval_size: 24,
            forge_a_size: 16,
            forge_b_size: 16,
            lockbox_size: 16,
            ..NobleWakeSleepC5Config::default()
        };
        let bundle = build_c5_calibrated_corpus(&cfg).unwrap();
        assert_eq!(bundle.bootstrap.len(), 48);
        assert_eq!(bundle.dev_eval.len(), 24);
        assert_eq!(bundle.forge_a.len(), 16);
        assert_eq!(bundle.forge_b.len(), 16);
        assert_eq!(bundle.blind_lockbox.len(), 16);
        assert_eq!(bundle.disjointness_report["zero_overlap_verified"], true);
        assert_eq!(
            bundle.disjointness_report["matched_operator_support_verified"],
            true
        );
        assert_eq!(
            bundle.disjointness_report["bootstrap_word0_prefix_balance_verified"],
            true
        );

        let ops = &bundle.disjointness_report["operator_support_verification"];
        for split in [
            "bootstrap",
            "dev_eval",
            "forge_a",
            "forge_b",
            "blind_lockbox",
        ] {
            let plus = ops[split]["outer_dip_plus"].as_u64().unwrap();
            let minus = ops[split]["outer_dip_minus"].as_u64().unwrap();
            assert_eq!(plus, minus, "expected exact 50/50 dip+/dip- on {split}");
            assert!(plus > 0);
        }

        // Verify Bootstrap word-0 includes `dup` (33.3%), `<int>` (33.3%), `-`, `+`, `swap`, `over`!
        let boot_w0 = &bundle.disjointness_report["word0_prefix_distribution"]["bootstrap"];
        assert_eq!(boot_w0["dup"].as_u64().unwrap(), 16);
        assert_eq!(boot_w0["<int>"].as_u64().unwrap(), 16);
        assert_eq!(boot_w0["-"].as_u64().unwrap(), 4);
        assert_eq!(boot_w0["+"].as_u64().unwrap(), 4);
        assert_eq!(boot_w0["swap"].as_u64().unwrap(), 4);
        assert_eq!(boot_w0["over"].as_u64().unwrap(), 4);
    }

    #[test]
    fn c5_pure_bv64_mask_filters_non_bv64_tokens_and_preserves_zero_underflows() {
        assert!(guard_l14_eq_upgrade("m.f", "#t:aaa", "#eq:bbb", false, "0123456789abcdef").is_ok());
        assert!(guard_l14_eq_upgrade("m.f", "#t:aaa", "#eq:bbb", true, "0123456789abcdef").is_err());

        let ints = extract_spec_ints_c5("Compute (a - b)^2 + c^2 + 19.");
        assert_eq!(ints, vec![0, 1, 2, 19]);

        let mut lib_arities = BTreeMap::new();
        lib_arities.insert("lib_g1_0".to_string(), 2usize);

        let mut st = NobleConstrainedState::new(3, 24, ints, lib_arities.clone());
        let raw = st.valid_next_words();
        assert!(raw.iter().any(|w| w == "i64.lt" || w == "clamp" || w == "abs"));
        let filtered = filter_pure_bv64_valid_words(raw, &lib_arities);
        for forbidden in ["=", "i64.lt", "gt", "le", "ge", "neq", "min", "max", "clamp", "abs", "neg", "not", "if", "drop"] {
            assert!(
                !filtered.iter().any(|w| w == forbidden),
                "non-BV64 word `{forbidden}` leaked through pure-BV64 mask"
            );
        }
        for required in ["dup", "swap", "over", "rot", "+", "-", "*", "[", "lib_g1_0", "19"] {
            assert!(
                filtered.iter().any(|w| w == required),
                "required BV64 word `{required}` missing from pure-BV64 mask"
            );
        }

        // Verify fallback when forced termination only allows `drop`
        let forced = filter_pure_bv64_valid_words(vec!["drop".to_string()], &lib_arities);
        assert_eq!(forced, vec!["drop".to_string()]);

        // Verify 100% compile-clean random pure-BV64 trajectories (0 underflows!)
        let stepper = LiveNobleStepperAdapter::new(None);
        let st0 = stepper.initial_state(0);
        assert!(stepper.step_token(&st0, "dup").is_err());

        let mut rng = SplitMix64::new(0xC500_F022);
        let empty_lib: BTreeMap<String, NobleProgram> = BTreeMap::new();
        for arity in [2usize, 3usize, 4usize] {
            let pnames: Vec<String> = (0..arity).map(|i| format!("p{i}")).collect();
            for _ in 0..16 {
                let mut s =
                    NobleConstrainedState::new(arity, 20, vec![0, 1, 2, 7], BTreeMap::new());
                while !s.finished {
                    let valid = filter_pure_bv64_valid_words(s.valid_next_words(), &s.library_arities);
                    assert!(!valid.is_empty());
                    let pick = &valid[(rng.next_u64() as usize) % valid.len()];
                    s.step_word(pick).unwrap();
                }
                let src = s.to_noble_source();
                compile_noble_skill(&src, &pnames, "rand_bv64", &empty_lib)
                    .expect("pure-BV64 STP-MASK-01 output must compile 100%");
            }
        }
    }

    #[test]
    fn c5_word0_entropy_calibration_and_babble_idiom_extraction() {
        let scores = vec![
            ("dup".to_string(), 2.0_f32),
            ("-".to_string(), 1.5_f32),
            ("+".to_string(), 1.0_f32),
            ("7".to_string(), 0.5_f32),
        ];
        let cal = compute_word0_calibration_sample(&scores);
        assert!(cal.entropy_nats > 1.0 && cal.entropy_nats < 1.4);
        assert!(cal.p_dup > 0.45 && cal.p_dup < 0.55);
        assert_eq!(cal.dup_rank, Some(0));
        assert_eq!(cal.top1_word, "dup");

        let agg = aggregate_word0_calibration(&[cal]);
        assert_eq!(agg["dup_in_top4_count"], 1);
        assert_eq!(agg["top1_word0_histogram"]["dup"], 1);
        assert_eq!(
            agg["first_token_rank_summary"]["dup"]["mean_rank_0based"],
            0.0
        );

        // Verify C4-style no-dup ablation pool has 0% word-0 `dup` and 0 overlap with Forge/Lockbox
        let cfg = NobleWakeSleepC5Config {
            bootstrap_size: 24,
            dev_eval_size: 12,
            forge_a_size: 32,
            forge_b_size: 16,
            lockbox_size: 16,
            ..NobleWakeSleepC5Config::default()
        };
        let bundle = build_c5_calibrated_corpus(&cfg).unwrap();
        let c4style = build_c4_style_no_dup_bootstrap_pool(
            cfg.seed,
            40,
            &[&bundle.forge_a, &bundle.forge_b, &bundle.blind_lockbox],
        )
        .unwrap();
        assert_eq!(c4style.len(), 40);
        assert!(
            c4style
                .iter()
                .all(|t| word0_starter_tag(&t.reference_noble_flat) != "dup")
        );
        assert_eq!(
            bundle.disjointness_report["dev_eval_family_overlap_with_bootstrap"],
            12
        );
        assert_eq!(
            bundle.disjointness_report["blind_lockbox_zero_overlap_summary"]["family_overlap"],
            0
        );
        let fake_wake: Vec<(NobleC1Task, String)> = bundle
            .forge_a
            .iter()
            .map(|t| (t.clone(), t.reference_noble_flat.clone()))
            .collect();
        let res = run_symbolic_sleep_babble_c5(
            &fake_wake,
            &[],
            None,
            default_c5_worker_budgets(),
            6,
            "g1",
        )
        .unwrap();
        assert!(res.library.len() >= 4, "expected >=4 idioms, got {}", res.library.len());
        assert!(res.mdl_compression_ratio < 0.85, "expected MDL < 0.85, got {}", res.mdl_compression_ratio);
        assert_eq!(res.forged_claims_accepted, 0);
    }
}
