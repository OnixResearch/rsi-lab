#![forbid(unsafe_code)]

//! Sprint 22 Flagship Wave `W6` (`docs/prereg/sprint22_wave_w6_rust_ladder_spec.json`, Rev 3):
//! Calibrated Short-Output Rust Ladder (`RustLadder-8`) First-Order Weight Acquisition & Causal
//! Transfer (`G0 -> G1`) on `Qwen/Qwen3-8B` BF16 `L24..=L35`.
//!
//! 100% Pure Rust + CUDA (`teacher_calls = 0`, `canonical_fallback_count = 0`,
//! `existing_campaign_alpha_spent = 0.0`, default-off `--enable-experiment`,
//! `regime = "sleep_consolidation"`). NO `WEIGHT_RSI_CONFIRMED` verdict in Sprint 22.

use crate::backend::sort_json_value;
use crate::pnull_oof_stress_w3::build_w3_oof_200;
use crate::pnull_seq_pca_w4::build_w4_generic_chat_72;
use crate::w5_tasks::extract_fenced_rust_block;
use crate::w6_ladder::{
    W6Family, W6KillSuiteReport, W6Spec, W6Split, W6Task, W6VerdictInputs, W6VerifyOutcome,
    build_arm4_stratum_derangement, build_w6_dev_splits, build_w6_eval_fresh_split,
    cell_sign_flip_permutation_p1, clopper_pearson_95, compute_three_state_transition_matrix,
    compute_w6_family_breadth, compute_w6_paired_stats, evaluate_w6_verdict, hash_task_pool,
    literal_masked_3shingles, rename_rust_fn_ident, run_w6_hygiene_audit, run_w6_kill_controls,
    run_w6_red_team_suite, verify_w6_candidate,
};
#[cfg(feature = "cuda")]
use crate::weight_pilot_w5::eval_oof_200_qwen3_raw;
use crate::weight_pilot_w5::{build_index_aligned_slot_schedule, normalize_rust_for_distinctness};
use anyhow::{Context, Result, bail};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;
#[cfg(feature = "cuda")]
use swarm_cuda::deep_qwen3_engine::{
    Qwen3AnchorNullspaceBasis, Qwen3DeepLoraConfig, build_qwen3_anchor_nullspace_basis,
    cache_qwen3_prefix_samples, capture_qwen3_anchor_activations, eval_qwen3_cached_samples_nll,
    merge_qwen3_lora_into_model, train_qwen3_deep_lora_scheduled_rust_cuda,
};
#[cfg(feature = "cuda")]
use swarm_cuda::deep_weight_engine::TrainingSample;
#[cfg(feature = "cuda")]
use swarm_cuda::{
    BackendMode, Qwen3BatchGenOutput, Qwen3StopReason, Qwen3Tokenizer, Qwen3UpperWeightsSnapshot,
    ResidentQwen3Encoder, SwarmGpuEngine,
};

const DUMMY_PAD_PROMPT: &str = "<|im_start|>user\n1+1=<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

// ---------------------------------------------------------------------------
// Cryptographic Custody & Stage-Chain Receipt Helpers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W6ReceiptHeader {
    pub stage: String,
    pub spec_sha256: String,
    pub knob_preset_index: usize,
    pub git_commit: String,
    pub git_dirty: bool,
    pub binary_sha256: String,
    pub model_sha256: Option<String>,
    pub tokenizer_sha256: String,
    pub split_pool_sha256: String,
    pub prev_receipt_sha256: Option<String>,
    pub stage_passed: bool,
    pub within_launch_gate: bool,
    pub stage_active_gpu_secs: f64,
    pub stage_total_worker_secs: f64,
    pub cumulative_wave_worker_secs: f64,
}

fn sha256_file_hex(path: &Path) -> Result<String> {
    let bytes = fs::read(path).with_context(|| format!("sha256 read {}", path.display()))?;
    let mut h = Sha256::new();
    h.update(&bytes);
    Ok(format!("{:x}", h.finalize()))
}

fn current_binary_sha256() -> String {
    std::env::current_exe()
        .ok()
        .and_then(|p| sha256_file_hex(&p).ok())
        .unwrap_or_else(|| "unknown".to_string())
}

fn current_git_state() -> (String, bool) {
    let commit = Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".to_string());
    let dirty = Command::new("git")
        .args(["status", "--porcelain"])
        .output()
        .ok()
        .map(|o| !String::from_utf8_lossy(&o.stdout).trim().is_empty())
        .unwrap_or(true);
    (commit, dirty)
}

fn verify_prereq_receipt(
    path: &Path,
    expected_stage: &str,
    expected_spec_sha: &str,
    expected_preset_index: usize,
    expected_binary_sha: Option<&str>,
    require_clean_git: bool,
) -> Result<(W6ReceiptHeader, String, Value)> {
    let raw = fs::read(path)
        .with_context(|| format!("missing prereq receipt {}", path.display()))?;
    let mut h = Sha256::new();
    h.update(&raw);
    let receipt_sha = format!("{:x}", h.finalize());
    let val: Value = serde_json::from_slice(&raw)
        .with_context(|| format!("invalid JSON in prereq receipt {}", path.display()))?;
    let hdr: W6ReceiptHeader = serde_json::from_value(
        val.get("receipt")
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("missing `receipt` header in {}", path.display()))?,
    )?;
    if hdr.stage != expected_stage {
        bail!(
            "VOID_PREREQ_RECEIPT_INVALID: expected stage {}, got {}",
            expected_stage,
            hdr.stage
        );
    }
    if hdr.spec_sha256 != expected_spec_sha {
        bail!(
            "VOID_PREREQ_RECEIPT_INVALID: spec_sha256 mismatch ({} != {})",
            hdr.spec_sha256,
            expected_spec_sha
        );
    }
    if hdr.knob_preset_index != expected_preset_index {
        bail!(
            "VOID_PREREQ_RECEIPT_INVALID: knob_preset_index mismatch ({} != {})",
            hdr.knob_preset_index,
            expected_preset_index
        );
    }
    if require_clean_git && hdr.git_dirty {
        bail!("VOID_PREREQ_RECEIPT_INVALID: prereq receipt {} was produced on a dirty git tree", path.display());
    }
    if let Some(bin_sha) = expected_binary_sha {
        if hdr.binary_sha256 != bin_sha {
            bail!(
                "VOID_PREREQ_RECEIPT_INVALID: binary_sha256 mismatch ({} != {})",
                hdr.binary_sha256,
                bin_sha
            );
        }
    }
    if !hdr.stage_passed || !hdr.within_launch_gate {
        bail!(
            "VOID_PREREQ_RECEIPT_INVALID: prereq stage {} did not pass (stage_passed={}, within_launch_gate={})",
            expected_stage,
            hdr.stage_passed,
            hdr.within_launch_gate
        );
    }
    Ok((hdr, receipt_sha, val))
}

/// Deterministic family-balanced round-robin selection of up to `cap` items with spillover.
pub fn select_w6_family_balanced_indices(
    families: &[W6Family],
    eligible: &[bool],
    cap: usize,
) -> Vec<usize> {
    let mut buckets: [Vec<usize>; 8] = Default::default();
    for (idx, (&fam, &ok)) in families.iter().zip(eligible.iter()).enumerate() {
        if ok {
            buckets[fam.index()].push(idx);
        }
    }
    let mut selected = Vec::new();
    let mut round = 0usize;
    while selected.len() < cap {
        let mut added = false;
        for b in &buckets {
            if round < b.len() {
                selected.push(b[round]);
                added = true;
                if selected.len() == cap {
                    break;
                }
            }
        }
        if !added {
            break;
        }
        round += 1;
    }
    selected
}

/// Syntactic-only canonical fencing helper for `arm_3_G1_verifier_ablated` fallback
/// (ZERO compiler or test checks). Returns `(fenced_text, used_wrap_fallback)`.
pub fn canonicalize_arm3_verdict_blind_target(raw: &str) -> (String, bool) {
    if let Some(code) = extract_fenced_rust_block(raw) {
        (format!("```rust\n{}\n```", code.trim()), false)
    } else {
        let trimmed = raw
            .trim()
            .trim_start_matches("```rust")
            .trim_start_matches("```")
            .trim_end_matches("```")
            .trim();
        (format!("```rust\n{trimmed}\n```"), true)
    }
}

/// Count forbidden raw think tokens (`151667`/`151668`) and unexpected special tokens
/// strictly on raw generated token IDs BEFORE decode (`AGENTS.md §7.2`).
pub fn audit_raw_token_ids(
    raw_ids: &[u32],
    forbidden_think_ids: &[u32],
    unexpected_special_min: u32,
    eos_ids: &[u32],
) -> (usize, usize) {
    let mut forbidden_cnt = 0usize;
    let mut unexpected_special_cnt = 0usize;
    for (pos, &id) in raw_ids.iter().enumerate() {
        if forbidden_think_ids.contains(&id) {
            forbidden_cnt += 1;
        }
        let is_terminal_eos = pos + 1 == raw_ids.len() && eos_ids.contains(&id);
        if id >= unexpected_special_min && !is_terminal_eos {
            unexpected_special_cnt += 1;
        }
    }
    (forbidden_cnt, unexpected_special_cnt)
}

// ---------------------------------------------------------------------------
// Stage 1a-DEV & Stage 1a-EVAL: CPU QA, Mutants, Red-Team, Kill-Controls, Hygiene
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct WaveW6Stage1aConfig {
    pub enable_experiment: bool,
    pub spec_path: PathBuf,
    pub knob_preset_index: usize,
    pub tokenizer_path: PathBuf,
    pub rustc_bin: String,
    pub out_path: PathBuf,
    /// When `Some`, runs sealed `Stage 1a-EVAL` gated on the frozen Stage 1c receipt!
    pub sealed_eval_stage1c_receipt: Option<PathBuf>,
    pub allow_dirty_git: bool,
}

pub fn run_wave_w6_stage1a(cfg: &WaveW6Stage1aConfig) -> Result<Value> {
    if !cfg.enable_experiment {
        bail!("Wave W6 is default-off: pass --enable-experiment");
    }
    let t0 = Instant::now();
    let (spec, spec_sha) = W6Spec::load(&cfg.spec_path)?;
    let _preset = spec.preset(cfg.knob_preset_index)?;
    let (git_commit, git_dirty) = current_git_state();
    let binary_sha = current_binary_sha256();
    let tok_sha = sha256_file_hex(&cfg.tokenizer_path).unwrap_or_else(|_| "unknown".to_string());

    let is_eval_stage = cfg.sealed_eval_stage1c_receipt.is_some();
    let mut prev_sha = None;
    let mut cum_worker_secs = 0.0f64;
    if let Some(ref s1c_path) = cfg.sealed_eval_stage1c_receipt {
        let (hdr, sha, _) = verify_prereq_receipt(
            s1c_path,
            "stage1c",
            &spec_sha,
            cfg.knob_preset_index,
            Some(&binary_sha),
            !cfg.allow_dirty_git,
        )?;
        prev_sha = Some(sha);
        cum_worker_secs = hdr.cumulative_wave_worker_secs;
    }

    let dev_tasks = build_w6_dev_splits(&spec, cfg.knob_preset_index)?;
    let target_tasks: Vec<W6Task> = if is_eval_stage {
        build_w6_eval_fresh_split(&spec, cfg.knob_preset_index)?
    } else {
        dev_tasks.clone()
    };
    let split_pool_sha = hash_task_pool(&target_tasks);

    // 1. Tokenization bounds: prompt <= 368 and ref <= 120 (guaranteeing 0 overflow at max_train_seq_len=640)
    #[cfg(feature = "cuda")]
    let tokenizer = Qwen3Tokenizer::load(&cfg.tokenizer_path)
        .map_err(|e| anyhow::anyhow!("load Qwen3 tokenizer: {e}"))?;

    let mut max_prompt_toks = 0usize;
    let mut max_ref_toks = 0usize;
    let mut over_prompt = Vec::new();
    let mut over_ref = Vec::new();
    for t in &target_tasks {
        let prompt = t.build_qwen3_prompt(&spec.base_model.prompt_suffix_required);
        let fenced = t.fenced_reference();
        #[cfg(feature = "cuda")]
        let (p_len, r_len) = (
            tokenizer.encode_with_special(&prompt).len(),
            tokenizer.encode_with_special(&fenced).len(),
        );
        #[cfg(not(feature = "cuda"))]
        let (p_len, r_len) = (prompt.len() / 3, fenced.len() / 3);
        max_prompt_toks = max_prompt_toks.max(p_len);
        max_ref_toks = max_ref_toks.max(r_len);
        if p_len > spec.benchmark.max_prompt_tokens_lte {
            over_prompt.push(format!("{}:{p_len}", t.id));
        }
        if r_len > spec.benchmark.max_ref_tokens_lte {
            over_ref.push(format!("{}:{r_len}", t.id));
        }
    }
    let tokens_ok = over_prompt.is_empty() && over_ref.is_empty();

    // 2. Preset CPU difficulty-shift assertion (Stage 1a-DEV only):
    // Verify presets 1 < 0 < 2 shift mean reference byte/token length AND produce distinct pools.
    let (preset_shift_ok, preset_shift_json) = if !is_eval_stage {
        let mut means = Vec::new();
        let mut hashes = BTreeSet::new();
        for pi in 0..spec.benchmark.knob_presets.len() {
            let pts = build_w6_dev_splits(&spec, pi)?;
            hashes.insert(hash_task_pool(&pts));
            let mean_chars = (pts.iter().map(|t| t.reference_code.len()).sum::<usize>() as f64)
                / (pts.len().max(1) as f64);
            means.push((pi, mean_chars));
        }
        // Preset 1 = easier, Preset 0 = balanced, Preset 2 = harder
        let m0 = means.iter().find(|x| x.0 == 0).map(|x| x.1).unwrap_or(0.0);
        let m1 = means.iter().find(|x| x.0 == 1).map(|x| x.1).unwrap_or(0.0);
        let m2 = means.iter().find(|x| x.0 == 2).map(|x| x.1).unwrap_or(0.0);
        let ok = hashes.len() == spec.benchmark.knob_presets.len() && m1 < m0 && m0 < m2;
        (
            ok,
            json!({
                "distinct_pool_hashes": hashes.len(),
                "mean_ref_chars_preset1_easier": m1,
                "mean_ref_chars_preset0_balanced": m0,
                "mean_ref_chars_preset2_harder": m2,
                "monotonic_shift_ok": m1 < m0 && m0 < m2,
            }),
        )
    } else {
        (true, json!({"skipped_in_stage1a_eval": true}))
    };

    // 3. Hygiene & VAL/lockbox overlap audit
    let (hygiene_core_ok, hygiene_json) = run_w6_hygiene_audit(&spec, &target_tasks)?;
    let hygiene_ok = hygiene_core_ok && tokens_ok && preset_shift_ok;

    // 4. Positive controls: 100% of fenced reference solutions through exact production verifier
    let max_stderr = spec.system2_discovery.repair_rounds_1_to_3.max_rustc_stderr_chars;
    let ref_outcomes: Vec<(String, W6VerifyOutcome)> = target_tasks
        .par_iter()
        .map(|t| {
            (
                t.id.clone(),
                verify_w6_candidate(t, &t.fenced_reference(), &cfg.rustc_bin, max_stderr),
            )
        })
        .collect();
    let refs_passed = ref_outcomes
        .iter()
        .filter(|(_, o)| o.passed && o.nonce_attested)
        .count();
    let ref_pass_rate = (refs_passed as f64) / (target_tasks.len().max(1) as f64);
    let failed_refs: Vec<Value> = ref_outcomes
        .iter()
        .filter(|(_, o)| !o.passed || !o.nonce_attested)
        .take(10)
        .map(|(id, o)| json!({"id": id, "error_code": o.error_code, "detail": o.detail}))
        .collect();

    // 5. Semantic mutants: 100% must pass public 3/3 and fail with exact E_RUST_HIDDEN_TEST_FAILED
    let mutant_jobs: Vec<(&W6Task, String, String)> = target_tasks
        .iter()
        .flat_map(|t| {
            t.mutants.iter().map(move |(mname, mcode)| {
                (t, format!("{}:{mname}", t.id), format!("```rust\n{}\n```", mcode.trim()))
            })
        })
        .collect();
    let total_mutants = mutant_jobs.len();
    let mutant_outcomes: Vec<(String, W6VerifyOutcome)> = mutant_jobs
        .into_par_iter()
        .map(|(t, mid, code)| (mid, verify_w6_candidate(t, &code, &cfg.rustc_bin, max_stderr)))
        .collect();
    let mutants_exact_hidden = mutant_outcomes
        .iter()
        .filter(|(_, o)| {
            !o.passed
                && o.nonce_attested
                && o.pub_passed == 3
                && o.error_code == "E_RUST_HIDDEN_TEST_FAILED"
        })
        .count();
    let mutant_hidden_rate = (mutants_exact_hidden as f64) / (total_mutants.max(1) as f64);
    let bad_mutants: Vec<Value> = mutant_outcomes
        .iter()
        .filter(|(_, o)| {
            o.passed
                || !o.nonce_attested
                || o.pub_passed != 3
                || o.error_code != "E_RUST_HIDDEN_TEST_FAILED"
        })
        .take(10)
        .map(|(id, o)| json!({"id": id, "passed": o.passed, "pub": o.pub_passed, "hid": o.hid_passed, "code": o.error_code, "detail": o.detail}))
        .collect();

    // 6. Red-team 9-case exact error-code suite
    let (red_team_ok, red_team_rows) = run_w6_red_team_suite(&spec, &target_tasks[0], &cfg.rustc_bin);

    // 7. Kill-controls (arm_0a..0d, strict leave-one-task-out for arm_0c on DEV_TRAIN references!)
    let dev_train_refs: Vec<(&W6Task, BTreeSet<String>)> = dev_tasks
        .iter()
        .filter(|t| t.split == W6Split::DevTrain)
        .map(|t| (t, literal_masked_3shingles(t)))
        .collect();
    let donor_pool: Vec<(&str, &str, &str, &str, BTreeSet<String>)> = dev_train_refs
        .iter()
        .map(|(t, sh)| {
            (
                t.id.as_str(),
                t.sig_class.as_str(),
                t.fn_name.as_str(),
                t.reference_code.as_str(),
                sh.clone(),
            )
        })
        .collect();

    let kill_eval_refs: Vec<&W6Task> = if is_eval_stage {
        target_tasks.iter().collect()
    } else {
        target_tasks
            .iter()
            .filter(|t| matches!(t.split, W6Split::Calib64 | W6Split::DevTrain))
            .collect()
    };
    let kill_report: W6KillSuiteReport =
        run_w6_kill_controls(&spec, &kill_eval_refs, &donor_pool, &cfg.rustc_bin);

    // Also compute CALIB_64-only kill rates in Stage 1a-DEV so CALIB is separately gated <= 25%!
    let calib_kill_ok = if !is_eval_stage {
        let calib_refs: Vec<&W6Task> = target_tasks
            .iter()
            .filter(|t| t.split == W6Split::Calib64)
            .collect();
        let kr = run_w6_kill_controls(&spec, &calib_refs, &donor_pool, &cfg.rustc_bin);
        kr.passed_all_kill_gates
    } else {
        true
    };

    let stage_passed = hygiene_ok
        && (ref_pass_rate - spec.gates.positive_control_pass_rate_eq).abs() < 1e-12
        && (mutant_hidden_rate - spec.gates.mutant_hidden_fail_rate_eq).abs() < 1e-12
        && red_team_ok
        && kill_report.passed_all_kill_gates
        && calib_kill_ok;

    let stage_name = if is_eval_stage {
        "stage1a-eval"
    } else {
        "stage1a-dev"
    };
    let receipt = W6ReceiptHeader {
        stage: stage_name.to_string(),
        spec_sha256: spec_sha,
        knob_preset_index: cfg.knob_preset_index,
        git_commit,
        git_dirty,
        binary_sha256: binary_sha,
        model_sha256: None,
        tokenizer_sha256: tok_sha,
        split_pool_sha256: split_pool_sha,
        prev_receipt_sha256: prev_sha,
        stage_passed,
        within_launch_gate: true,
        stage_active_gpu_secs: 0.0,
        stage_total_worker_secs: 0.0,
        cumulative_wave_worker_secs: cum_worker_secs,
    };

    let report = sort_json_value(&json!({
        "format": format!("rwkv-clm-wave-w6-{stage_name}/1"),
        "receipt": receipt,
        "status": if stage_passed { "PASS" } else { "FAIL" },
        "cpu_wall_secs": t0.elapsed().as_secs_f64(),
        "tokens": {
            "max_prompt_tokens": max_prompt_toks,
            "max_ref_tokens": max_ref_toks,
            "over_prompt_cap": over_prompt,
            "over_ref_cap": over_ref,
            "passed": tokens_ok,
        },
        "preset_difficulty_shift": preset_shift_json,
        "hygiene": hygiene_json,
        "positive_controls": {
            "total": target_tasks.len(),
            "passed": refs_passed,
            "pass_rate": ref_pass_rate,
            "failed_samples": failed_refs,
        },
        "mutants": {
            "total": total_mutants,
            "exact_hidden_fail": mutants_exact_hidden,
            "exact_hidden_fail_rate": mutant_hidden_rate,
            "bad_samples": bad_mutants,
        },
        "red_team": {
            "all_matched": red_team_ok,
            "cases": red_team_rows,
        },
        "kill_controls": kill_report,
        "calib_kill_passed": calib_kill_ok,
    }));

    if let Some(p) = cfg.out_path.parent() {
        fs::create_dir_all(p)?;
    }
    fs::write(&cfg.out_path, serde_json::to_string_pretty(&report)?)?;
    eprintln!(
        "[wave-w6-{stage_name}] status={} | refs={}/{} mutants={}/{} rt={} kills_max={:.1}% fam_max={:.1}% max_p_tok={} max_r_tok={} ({:.1}s CPU)",
        if stage_passed { "PASS" } else { "FAIL" },
        refs_passed,
        target_tasks.len(),
        mutants_exact_hidden,
        total_mutants,
        red_team_ok,
        kill_report.max_overall_rate * 100.0,
        kill_report.max_single_family_rate * 100.0,
        max_prompt_toks,
        max_ref_toks,
        t0.elapsed().as_secs_f64()
    );
    Ok(report)
}

// ---------------------------------------------------------------------------
// CUDA Uniform Batch-16 Evaluator, Raw Token-ID Audit & Multi-Round Repair
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W6TaskEvalRow {
    pub task_id: String,
    pub split: String,
    pub family: String,
    pub cell_key: String,
    pub passed: bool,
    pub error_code: String,
    pub pub_passed: usize,
    pub hid_passed: usize,
    pub nonce_attested: bool,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub raw_token_ids: Vec<u32>,
    pub stop_reason: String,
    pub length_stopped: bool,
    pub forbidden_think_token_count: usize,
    pub unexpected_special_token_count: usize,
    pub has_fenced_rust_block: bool,
    pub verify_detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W6BatchEvalSummary {
    pub total: usize,
    pub solved: usize,
    pub pass_rate: f64,
    pub length_stopped_count: usize,
    pub length_stopped_rate: f64,
    pub forbidden_think_token_count: usize,
    pub unexpected_special_token_count: usize,
    pub fenced_format_rate: f64,
    pub total_generated_tokens: usize,
    pub mean_generated_tokens: f64,
    pub gpu_secs: f64,
    pub cpu_verify_secs: f64,
    pub tokens_per_sec: f64,
    pub error_histogram: BTreeMap<String, usize>,
    pub rows: Vec<W6TaskEvalRow>,
}

/// THE SINGLE UNIFIED BATCH-16 EVALUATOR (`AGENTS.md §7.2` single-cap + Rev 3 uniform batch-16 padding).
/// Every chunk has exact batch size `spec.base_model.uniform_batch_size` (`16`), padding tail rows
/// with `DUMMY_PAD_PROMPT` and discarding dummy outputs prior to verification.
#[cfg(feature = "cuda")]
pub fn generate_uniform_b16_with_cap(
    model: &mut ResidentQwen3Encoder,
    spec: &W6Spec,
    prompts: &[String],
    max_toks: usize,
    temperature: f32,
    top_p: f32,
    top_k: usize,
    seeds: &[u64],
) -> Result<(Vec<Qwen3BatchGenOutput>, f64)> {
    assert_eq!(prompts.len(), seeds.len());
    let bsz = spec.base_model.uniform_batch_size;
    let eos_ids = &spec.base_model.eos_token_ids;
    let stop_fence = spec.base_model.stop_after_rust_fence;

    let t_gpu = Instant::now();
    let mut outputs = Vec::with_capacity(prompts.len());
    for chunk_start in (0..prompts.len()).step_by(bsz) {
        let chunk_end = (chunk_start + bsz).min(prompts.len());
        let real_len = chunk_end - chunk_start;
        let mut refs: Vec<&str> = Vec::with_capacity(bsz);
        let mut chunk_seeds: Vec<u64> = Vec::with_capacity(bsz);
        for i in chunk_start..chunk_end {
            refs.push(prompts[i].as_str());
            chunk_seeds.push(seeds[i]);
        }
        while refs.len() < bsz {
            refs.push(DUMMY_PAD_PROMPT);
            chunk_seeds.push(0);
        }
        let batch_out = model
            .generate_sampled_batch_topk(
                &refs,
                max_toks,
                temperature,
                top_p,
                top_k,
                &chunk_seeds,
                eos_ids,
                &[],
                stop_fence,
            )
            .map_err(|e| anyhow::anyhow!("generate_sampled_batch_topk: {e}"))?;
        outputs.extend(batch_out.into_iter().take(real_len));
    }
    Ok((outputs, t_gpu.elapsed().as_secs_f64()))
}

#[cfg(feature = "cuda")]
pub fn generate_uniform_b16(
    model: &mut ResidentQwen3Encoder,
    spec: &W6Spec,
    prompts: &[String],
    temperature: f32,
    top_p: f32,
    top_k: usize,
    seeds: &[u64],
) -> Result<(Vec<Qwen3BatchGenOutput>, f64)> {
    generate_uniform_b16_with_cap(
        model,
        spec,
        prompts,
        spec.benchmark.max_answer_tokens,
        temperature,
        top_p,
        top_k,
        seeds,
    )
}

#[cfg(feature = "cuda")]
pub fn eval_w6_tasks_greedy_b16(
    model: &mut ResidentQwen3Encoder,
    spec: &W6Spec,
    tasks: &[&W6Task],
    rustc_bin: &str,
) -> Result<W6BatchEvalSummary> {
    let prompts: Vec<String> = tasks
        .iter()
        .map(|t| t.build_qwen3_prompt(&spec.base_model.prompt_suffix_required))
        .collect();
    let zeros = vec![0u64; prompts.len()];
    let (outputs, gpu_secs) = generate_uniform_b16(model, spec, &prompts, 0.0, 1.0, 0, &zeros)?;
    let max_stderr = spec.system2_discovery.repair_rounds_1_to_3.max_rustc_stderr_chars;

    let t_cpu = Instant::now();
    let verdicts: Vec<W6VerifyOutcome> = tasks
        .par_iter()
        .zip(outputs.par_iter())
        .map(|(t, out)| verify_w6_candidate(t, &out.text, rustc_bin, max_stderr))
        .collect();
    let cpu_verify_secs = t_cpu.elapsed().as_secs_f64();

    let mut solved = 0usize;
    let mut len_stop_cnt = 0usize;
    let mut forb_think_cnt = 0usize;
    let mut unexp_spec_cnt = 0usize;
    let mut fenced_cnt = 0usize;
    let mut total_gen_toks = 0usize;
    let mut hist: BTreeMap<String, usize> = BTreeMap::new();
    let mut rows = Vec::with_capacity(tasks.len());

    for ((t, out), v) in tasks.iter().zip(outputs.iter()).zip(verdicts.iter()) {
        if v.passed {
            solved += 1;
        }
        let len_stop = out.stop_reason == Qwen3StopReason::LengthLimit;
        if len_stop {
            len_stop_cnt += 1;
        }
        let (f_cnt, u_cnt) = audit_raw_token_ids(
            &out.token_ids,
            &spec.base_model.forbidden_raw_token_ids,
            spec.base_model.unexpected_special_id_min,
            &spec.base_model.eos_token_ids,
        );
        forb_think_cnt += f_cnt;
        unexp_spec_cnt += u_cnt;
        let has_fence = extract_fenced_rust_block(&out.text).is_some();
        if has_fence {
            fenced_cnt += 1;
        }
        total_gen_toks += out.token_ids.len();
        *hist.entry(v.error_code.clone()).or_insert(0) += 1;

        rows.push(W6TaskEvalRow {
            task_id: t.id.clone(),
            split: t.split.as_str().to_string(),
            family: t.family.code().to_string(),
            cell_key: t.cell_key(),
            passed: v.passed,
            error_code: v.error_code.clone(),
            pub_passed: v.pub_passed,
            hid_passed: v.hid_passed,
            nonce_attested: v.nonce_attested,
            prompt_tokens: out.prompt_tokens,
            generated_tokens: out.token_ids.len(),
            raw_token_ids: out.token_ids.clone(),
            stop_reason: format!("{:?}", out.stop_reason),
            length_stopped: len_stop,
            forbidden_think_token_count: f_cnt,
            unexpected_special_token_count: u_cnt,
            has_fenced_rust_block: has_fence,
            verify_detail: v.detail.clone(),
        });
    }

    let n = tasks.len().max(1) as f64;
    Ok(W6BatchEvalSummary {
        total: tasks.len(),
        solved,
        pass_rate: (solved as f64) / n,
        length_stopped_count: len_stop_cnt,
        length_stopped_rate: (len_stop_cnt as f64) / n,
        forbidden_think_token_count: forb_think_cnt,
        unexpected_special_token_count: unexp_spec_cnt,
        fenced_format_rate: (fenced_cnt as f64) / n,
        total_generated_tokens: total_gen_toks,
        mean_generated_tokens: (total_gen_toks as f64) / n,
        gpu_secs,
        cpu_verify_secs,
        tokens_per_sec: (total_gen_toks as f64) / gpu_secs.max(1e-6),
        error_histogram: hist,
        rows,
    })
}

/// Build the full-stderr (`<= 1,200` chars + `help:`) + public actual-vs-expected repair prompt.
/// ZERO hidden test inputs or values are ever shown!
#[cfg(feature = "cuda")]
fn build_w6_repair_prompt(
    spec: &W6Spec,
    task: &W6Task,
    prev_raw: &str,
    outcome: &W6VerifyOutcome,
) -> String {
    let feedback = match outcome.error_code.as_str() {
        "E_RUST_COMPILE_FAILED" => format!(
            "Previous code failed to compile with `rustc`:\n{}\nFix the Rust type/compile error while preserving the exact signature.",
            outcome
                .detail
                .chars()
                .take(spec.system2_discovery.repair_rounds_1_to_3.max_rustc_stderr_chars)
                .collect::<String>()
        ),
        "E_RUST_PUBLIC_TEST_FAILED" => format!(
            "Previous code compiled but failed a public example: {}.\nFix the logic so all 3 public examples and specification edge cases pass.",
            outcome.detail
        ),
        "E_RUST_HIDDEN_TEST_FAILED" => {
            "Your code passed the 3 public examples but failed a hidden specification edge case (boundary, empty/extreme input, overflow, or tie rule). Re-check every rule in the specification without changing the signature.".to_string()
        }
        _ => "Previous attempt did not produce a valid closed ```rust code block. Output ONLY one complete fenced ```rust ... ``` block.".to_string(),
    };
    let prev_trim: String = prev_raw.chars().take(1200).collect();
    format!(
        "<|im_start|>system\nYou are a Rust systems programmer. Output ONLY one fenced ```rust code block implementing the exact requested function using only Rust std (no unsafe, no fn main, no tests, no I/O).<|im_end|>\n<|im_start|>user\nImplement this `#![forbid(unsafe_code)]` Rust function (`std` only):\n```rust\n{}\n```\nSpec: {}\nExamples:\n{}\nPrevious attempt:\n{}\nFeedback:\n{}\nReturn ONLY one corrected ```rust ... ``` block containing `{}`.<|im_end|>\n{}",
        task.signature,
        task.spec_prose,
        task.public_examples_text,
        prev_trim,
        feedback,
        task.fn_name,
        spec.base_model.prompt_suffix_required
    )
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W6DiscoveryRecord {
    pub task_id: String,
    pub family: String,
    pub sig_class: String,
    pub fn_name: String,
    pub solved: bool,
    pub solved_round: Option<usize>,
    pub pre_repair_error_code: String,
    pub verified_fenced_solution: Option<String>,
    /// Verdict-blind Round-0 draft (with up to 2 purely syntactic closed-fence retries) for `arm_3`.
    pub arm3_verdict_blind_target: String,
    pub arm3_used_fence_wrap_fallback: bool,
    pub rounds_used: usize,
    pub forbidden_think_tokens: usize,
    pub length_stopped_draws: usize,
    pub total_draws: usize,
}

/// 4-round same-model System-2 repair loop (`Round 0 + 3 repair rounds`, `teacher_calls = 0`).
#[cfg(feature = "cuda")]
pub fn run_w6_system2_repair_loop(
    model: &mut ResidentQwen3Encoder,
    spec: &W6Spec,
    miss_tasks: &[&W6Task],
    seed_offset: u64,
    rustc_bin: &str,
) -> Result<(Vec<W6DiscoveryRecord>, f64, f64)> {
    if miss_tasks.is_empty() {
        return Ok((Vec::new(), 0.0, 0.0));
    }
    let s2 = &spec.system2_discovery;
    let r0 = &s2.round0_sampling;
    let rr = &s2.repair_rounds_1_to_3;
    let max_stderr = rr.max_rustc_stderr_chars;

    let mut total_gpu_secs = 0.0f64;
    let mut total_cpu_secs = 0.0f64;

    // Round 0: seeded stochastic draw on all miss_tasks
    let r0_prompts: Vec<String> = miss_tasks
        .iter()
        .map(|t| t.build_qwen3_prompt(&spec.base_model.prompt_suffix_required))
        .collect();
    let r0_seeds: Vec<u64> = (0..miss_tasks.len())
        .map(|i| r0.seed_base.wrapping_add(seed_offset).wrapping_add((i as u64).wrapping_mul(17)))
        .collect();
    let (r0_outs, g0) =
        generate_uniform_b16(model, spec, &r0_prompts, r0.temperature, r0.top_p, r0.top_k, &r0_seeds)?;
    total_gpu_secs += g0;

    // Syntactic-only fence retry (up to 2x) for `arm_3` verdict-blind targets BEFORE any compiler/test check!
    let mut arm3_raws: Vec<String> = r0_outs.iter().map(|o| o.text.clone()).collect();
    for retry in 1..=2usize {
        let unfenced_idxs: Vec<usize> = arm3_raws
            .iter()
            .enumerate()
            .filter(|(_, txt)| extract_fenced_rust_block(txt).is_none())
            .map(|(i, _)| i)
            .collect();
        if unfenced_idxs.is_empty() {
            break;
        }
        let sub_prompts: Vec<String> = unfenced_idxs.iter().map(|&i| r0_prompts[i].clone()).collect();
        let sub_seeds: Vec<u64> = unfenced_idxs
            .iter()
            .map(|&i| {
                r0.seed_base
                    .wrapping_add(seed_offset)
                    .wrapping_add((retry as u64) * 100_000)
                    .wrapping_add((i as u64) * 31)
            })
            .collect();
        let (re_outs, gr) = generate_uniform_b16(
            model,
            spec,
            &sub_prompts,
            r0.temperature,
            r0.top_p,
            r0.top_k,
            &sub_seeds,
        )?;
        total_gpu_secs += gr;
        for (&idx, out) in unfenced_idxs.iter().zip(re_outs.into_iter()) {
            arm3_raws[idx] = out.text;
        }
    }

    let t_c0 = Instant::now();
    let r0_verdicts: Vec<W6VerifyOutcome> = miss_tasks
        .par_iter()
        .zip(r0_outs.par_iter())
        .map(|(t, out)| verify_w6_candidate(t, &out.text, rustc_bin, max_stderr))
        .collect();
    total_cpu_secs += t_c0.elapsed().as_secs_f64();

    let mut records: Vec<W6DiscoveryRecord> = Vec::with_capacity(miss_tasks.len());
    let mut active_indices: Vec<usize> = Vec::new();
    let mut last_raws: Vec<String> = Vec::with_capacity(miss_tasks.len());
    let mut last_outcomes: Vec<W6VerifyOutcome> = Vec::with_capacity(miss_tasks.len());

    for (i, ((t, out), v)) in miss_tasks
        .iter()
        .zip(r0_outs.iter())
        .zip(r0_verdicts.iter())
        .enumerate()
    {
        let (f_cnt, _) = audit_raw_token_ids(
            &out.token_ids,
            &spec.base_model.forbidden_raw_token_ids,
            spec.base_model.unexpected_special_id_min,
            &spec.base_model.eos_token_ids,
        );
        let len_stop = usize::from(out.stop_reason == Qwen3StopReason::LengthLimit);
        let (arm3_target, arm3_fb) = canonicalize_arm3_verdict_blind_target(&arm3_raws[i]);
        let verified_sol = if v.passed {
            extract_fenced_rust_block(&out.text).map(|c| format!("```rust\n{}\n```", c.trim()))
        } else {
            active_indices.push(i);
            None
        };
        records.push(W6DiscoveryRecord {
            task_id: t.id.clone(),
            family: t.family.code().to_string(),
            sig_class: t.sig_class.clone(),
            fn_name: t.fn_name.clone(),
            solved: v.passed,
            solved_round: if v.passed { Some(0) } else { None },
            pre_repair_error_code: v.error_code.clone(),
            verified_fenced_solution: verified_sol,
            arm3_verdict_blind_target: arm3_target,
            arm3_used_fence_wrap_fallback: arm3_fb,
            rounds_used: 1,
            forbidden_think_tokens: f_cnt,
            length_stopped_draws: len_stop,
            total_draws: 1,
        });
        last_raws.push(out.text.clone());
        last_outcomes.push(v.clone());
    }

    // Rounds 1..=3: targeted repair on still-failed tasks
    for round in 1..s2.total_rounds {
        if active_indices.is_empty() {
            break;
        }
        let rep_prompts: Vec<String> = active_indices
            .iter()
            .map(|&idx| build_w6_repair_prompt(spec, miss_tasks[idx], &last_raws[idx], &last_outcomes[idx]))
            .collect();
        let rep_seeds: Vec<u64> = active_indices
            .iter()
            .map(|&idx| {
                r0.seed_base
                    .wrapping_add(seed_offset)
                    .wrapping_add((round as u64) * 1_000_000)
                    .wrapping_add((idx as u64) * 53)
            })
            .collect();
        let (rep_outs, gr) = generate_uniform_b16(
            model,
            spec,
            &rep_prompts,
            rr.temperature,
            rr.top_p,
            rr.top_k,
            &rep_seeds,
        )?;
        total_gpu_secs += gr;

        let t_cr = Instant::now();
        let rep_verdicts: Vec<W6VerifyOutcome> = active_indices
            .par_iter()
            .zip(rep_outs.par_iter())
            .map(|(&idx, out)| verify_w6_candidate(miss_tasks[idx], &out.text, rustc_bin, max_stderr))
            .collect();
        total_cpu_secs += t_cr.elapsed().as_secs_f64();

        let mut next_active = Vec::new();
        for ((&idx, out), v) in active_indices
            .iter()
            .zip(rep_outs.iter())
            .zip(rep_verdicts.iter())
        {
            let (f_cnt, _) = audit_raw_token_ids(
                &out.token_ids,
                &spec.base_model.forbidden_raw_token_ids,
                spec.base_model.unexpected_special_id_min,
                &spec.base_model.eos_token_ids,
            );
            let rec = &mut records[idx];
            rec.rounds_used = round + 1;
            rec.total_draws += 1;
            rec.forbidden_think_tokens += f_cnt;
            if out.stop_reason == Qwen3StopReason::LengthLimit {
                rec.length_stopped_draws += 1;
            }
            if v.passed {
                rec.solved = true;
                rec.solved_round = Some(round);
                rec.verified_fenced_solution =
                    extract_fenced_rust_block(&out.text).map(|c| format!("```rust\n{}\n```", c.trim()));
            } else {
                next_active.push(idx);
            }
            last_raws[idx] = out.text.clone();
            last_outcomes[idx] = v.clone();
        }
        active_indices = next_active;
    }

    Ok((records, total_gpu_secs, total_cpu_secs))
}

// ---------------------------------------------------------------------------
// Fresh-OS-Process Child Reload Evaluator (Full-Vocab 16+8 Parity + Eval)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W6ChildEvalRequest {
    pub arm_name: String,
    pub spec_path: PathBuf,
    pub knob_preset_index: usize,
    pub model_dir: PathBuf,
    /// `None` for frozen base `arm_1_G0_base`, `Some(path)` for merged BF16 snapshot overlay.
    pub weights_blob_path: Option<PathBuf>,
    pub expected_weights_sha256: Option<String>,
    pub rustc_bin: String,
    pub eval_mode: String, // "parity_only" | "install_154" | "eval_fresh_400"
    pub target_task_ids: Vec<String>,
    pub parity_full_16_prompts: Vec<String>,
    pub parity_full_16_logits_sha256: Vec<String>,
    pub parity_full_16_greedy_tokens: Vec<Vec<u32>>,
    pub parity_padded_8_prompts: Vec<String>,
    pub parity_padded_8_logits_sha256: Vec<String>,
    pub parity_padded_8_greedy_tokens: Vec<Vec<u32>>,
    pub run_oof_200: bool,
    pub out_json_path: PathBuf,
}

#[cfg(feature = "cuda")]
fn sha256_f32_slice(v: &[f32]) -> String {
    let mut h = Sha256::new();
    for &x in v {
        h.update(x.to_bits().to_le_bytes());
    }
    format!("{:x}", h.finalize())
}

#[cfg(feature = "cuda")]
fn prefill_logits_uniform_b16(
    model: &mut ResidentQwen3Encoder,
    spec: &W6Spec,
    prompts: &[String],
) -> Result<Vec<Vec<f32>>> {
    let bsz = spec.base_model.uniform_batch_size;
    let mut refs: Vec<&str> = prompts.iter().map(String::as_str).collect();
    let real_len = refs.len();
    while refs.len() < bsz {
        refs.push(DUMMY_PAD_PROMPT);
    }
    let logits = model
        .prefill_last_logits_batch(&refs[..bsz])
        .map_err(|e| anyhow::anyhow!("prefill_last_logits_batch: {e}"))?;
    Ok(logits.into_iter().take(real_len).collect())
}

#[cfg(not(feature = "cuda"))]
pub fn run_wave_w6_eval_child(_req_json_path: &Path) -> Result<Value> {
    bail!("wave-w6-eval-child requires --features cuda")
}

#[cfg(feature = "cuda")]
pub fn run_wave_w6_eval_child(req_json_path: &Path) -> Result<Value> {
    let t_total = Instant::now();
    let req: W6ChildEvalRequest = serde_json::from_str(&fs::read_to_string(req_json_path)?)?;
    let (spec, _spec_sha) = W6Spec::load(&req.spec_path)?;

    let engine = SwarmGpuEngine::new(BackendMode::Cuda)
        .map_err(|e| anyhow::anyhow!("child cuda init: {e}"))?;
    let t_load = Instant::now();
    let mut model = ResidentQwen3Encoder::load_safetensors_dir(&engine, &req.model_dir, None)
        .map_err(|e| anyhow::anyhow!("child load Qwen3: {e}"))?;
    model
        .load_lm_head(&req.model_dir)
        .map_err(|e| anyhow::anyhow!("child load lm_head: {e}"))?;

    let loaded_sha = if let (Some(blob_p), Some(exp_sha)) =
        (&req.weights_blob_path, &req.expected_weights_sha256)
    {
        let snap = Qwen3UpperWeightsSnapshot::load_binary_file(
            blob_p,
            &spec.base_model.base_rev_id,
            exp_sha,
        )
        .map_err(|e| anyhow::anyhow!("child load_binary_file: {e}"))?;
        model
            .restore_upper_weights(&snap)
            .map_err(|e| anyhow::anyhow!("child restore_upper_weights: {e}"))?;
        let mut readback = model
            .snapshot_upper_weights(snap.layer_start, snap.layer_end)
            .map_err(|e| anyhow::anyhow!("child readback snapshot: {e}"))?;
        readback.lm_head = None;
        let rb_sha = readback.sha256_hex(&spec.base_model.base_rev_id);
        if rb_sha != *exp_sha {
            bail!("child live GPU readback sha256 mismatch: {rb_sha} != {exp_sha}");
        }
        rb_sha
    } else {
        let mut readback = model
            .snapshot_upper_weights(
                spec.lora_consolidation.layer_start,
                spec.lora_consolidation.layer_end,
            )
            .map_err(|e| anyhow::anyhow!("child base readback: {e}"))?;
        readback.lm_head = None;
        readback.sha256_hex(&spec.base_model.base_rev_id)
    };
    let child_load_secs = t_load.elapsed().as_secs_f64();

    // Full-vocab (151,936) bit-exact logit SHA-256 + 32-token greedy parity on BOTH 16-full AND 8-padded probes!
    let t_par = Instant::now();
    let par_toks = spec.base_model.reload_parity_decode_tokens;
    let mut parity_full_ok = true;
    if !req.parity_full_16_prompts.is_empty() {
        let logits16 = prefill_logits_uniform_b16(&mut model, &spec, &req.parity_full_16_prompts)?;
        for (l, exp_h) in logits16.iter().zip(req.parity_full_16_logits_sha256.iter()) {
            if &sha256_f32_slice(l) != exp_h {
                parity_full_ok = false;
            }
        }
        let zeros = vec![0u64; req.parity_full_16_prompts.len()];
        let (dec16, _) = generate_uniform_b16_with_cap(
            &mut model,
            &spec,
            &req.parity_full_16_prompts,
            par_toks,
            0.0,
            1.0,
            0,
            &zeros,
        )?;
        for (d, exp_toks) in dec16.iter().zip(req.parity_full_16_greedy_tokens.iter()) {
            if &d.token_ids != exp_toks {
                parity_full_ok = false;
            }
        }
    }
    let mut parity_padded8_ok = true;
    if !req.parity_padded_8_prompts.is_empty() {
        let logits8 = prefill_logits_uniform_b16(&mut model, &spec, &req.parity_padded_8_prompts)?;
        for (l, exp_h) in logits8.iter().zip(req.parity_padded_8_logits_sha256.iter()) {
            if &sha256_f32_slice(l) != exp_h {
                parity_padded8_ok = false;
            }
        }
        let zeros = vec![0u64; req.parity_padded_8_prompts.len()];
        let (dec8, _) = generate_uniform_b16_with_cap(
            &mut model,
            &spec,
            &req.parity_padded_8_prompts,
            par_toks,
            0.0,
            1.0,
            0,
            &zeros,
        )?;
        for (d, exp_toks) in dec8.iter().zip(req.parity_padded_8_greedy_tokens.iter()) {
            if &d.token_ids != exp_toks {
                parity_padded8_ok = false;
            }
        }
    }
    let parity_secs = t_par.elapsed().as_secs_f64();

    let eval_summary = match req.eval_mode.as_str() {
        "parity_only" => None,
        "install_154" => {
            let dev_tasks = build_w6_dev_splits(&spec, req.knob_preset_index)?;
            let id_set: BTreeSet<&str> = req.target_task_ids.iter().map(String::as_str).collect();
            let refs: Vec<&W6Task> = dev_tasks
                .iter()
                .filter(|t| id_set.contains(t.id.as_str()))
                .collect();
            Some(eval_w6_tasks_greedy_b16(&mut model, &spec, &refs, &req.rustc_bin)?)
        }
        "eval_fresh_400" => {
            let eval_tasks = build_w6_eval_fresh_split(&spec, req.knob_preset_index)?;
            let refs: Vec<&W6Task> = eval_tasks.iter().collect();
            Some(eval_w6_tasks_greedy_b16(&mut model, &spec, &refs, &req.rustc_bin)?)
        }
        other => bail!("unknown eval_mode {other}"),
    };

    let (oof_passed, oof_gpu_secs) = if req.run_oof_200 {
        let probes = build_w3_oof_200();
        let (p, gs) = eval_oof_200_qwen3_raw(&mut model, &probes, spec.base_model.uniform_batch_size)?;
        (Some(p), gs)
    } else {
        (None, 0.0)
    };

    let eval_gpu_secs = eval_summary.as_ref().map(|s| s.gpu_secs).unwrap_or(0.0);
    let active_gpu_secs = parity_secs + eval_gpu_secs + oof_gpu_secs;
    let total_worker_secs = child_load_secs + active_gpu_secs;

    let report = sort_json_value(&json!({
        "arm_name": req.arm_name,
        "loaded_weights_sha256": loaded_sha,
        "parity_full_16_exact": parity_full_ok,
        "parity_padded_8_exact": parity_padded8_ok,
        "parity_exact": parity_full_ok && parity_padded8_ok,
        "child_load_secs": child_load_secs,
        "parity_secs": parity_secs,
        "eval_gpu_secs": eval_gpu_secs,
        "oof_gpu_secs": oof_gpu_secs,
        "active_gpu_secs": active_gpu_secs,
        "total_worker_secs": total_worker_secs,
        "wall_secs": t_total.elapsed().as_secs_f64(),
        "eval_summary": eval_summary,
        "oof_200_passed": oof_passed,
        "oof_200_solved": oof_passed.as_ref().map(|v| v.iter().filter(|&&b| b).count()),
    }));

    if let Some(p) = req.out_json_path.parent() {
        fs::create_dir_all(p)?;
    }
    fs::write(&req.out_json_path, serde_json::to_string_pretty(&report)?)?;
    Ok(report)
}

#[cfg(feature = "cuda")]
fn spawn_w6_eval_child(req: &W6ChildEvalRequest, work_dir: &Path) -> Result<Value> {
    fs::create_dir_all(work_dir)?;
    let req_path = work_dir.join(format!("child_req_{}.json", req.arm_name));
    fs::write(&req_path, serde_json::to_string_pretty(req)?)?;
    let exe = std::env::current_exe()?;
    let status = Command::new(exe)
        .args(["wave-w6-eval-child", "--request-json"])
        .arg(&req_path)
        .status()
        .context("spawn wave-w6-eval-child")?;
    if !status.success() {
        bail!("wave-w6-eval-child failed for {} with status {}", req.arm_name, status);
    }
    let val: Value = serde_json::from_str(&fs::read_to_string(&req.out_json_path)?)?;
    Ok(val)
}

// ---------------------------------------------------------------------------
// Stage 1b: <= 90s Active GPU Live Smoke + Positive Control + Full-Vocab Parity
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct WaveW6Stage1bConfig {
    pub enable_experiment: bool,
    pub spec_path: PathBuf,
    pub knob_preset_index: usize,
    pub stage1a_dev_receipt: PathBuf,
    pub model_dir: PathBuf,
    pub rustc_bin: String,
    pub work_dir: PathBuf,
    pub out_path: PathBuf,
    pub prior_cum_worker_secs: f64,
    pub allow_dirty_git: bool,
}

#[cfg(not(feature = "cuda"))]
pub fn run_wave_w6_stage1b(_cfg: &WaveW6Stage1bConfig) -> Result<Value> {
    bail!("wave-w6-stage1b requires --features cuda")
}

#[cfg(feature = "cuda")]
pub fn run_wave_w6_stage1b(cfg: &WaveW6Stage1bConfig) -> Result<Value> {
    if !cfg.enable_experiment {
        bail!("Wave W6 is default-off: pass --enable-experiment");
    }
    let (spec, spec_sha) = W6Spec::load(&cfg.spec_path)?;
    let (git_commit, git_dirty) = current_git_state();
    let binary_sha = current_binary_sha256();
    let tok_sha = sha256_file_hex(&cfg.model_dir.join("tokenizer.json")).unwrap_or_default();

    let (hdr_1a, sha_1a, _) = verify_prereq_receipt(
        &cfg.stage1a_dev_receipt,
        "stage1a-dev",
        &spec_sha,
        cfg.knob_preset_index,
        None,
        !cfg.allow_dirty_git,
    )?;

    let dev_tasks = build_w6_dev_splits(&spec, cfg.knob_preset_index)?;
    let smoke_tasks: Vec<&W6Task> = dev_tasks
        .iter()
        .filter(|t| t.split == W6Split::DevSmoke)
        .collect();
    let split_pool_sha = hash_task_pool(&dev_tasks);

    // Live scripted positive-control check through production extract -> compile -> nonce grade
    let max_stderr = spec.system2_discovery.repair_rounds_1_to_3.max_rustc_stderr_chars;
    let pos_passed = smoke_tasks
        .par_iter()
        .filter(|t| verify_w6_candidate(t, &t.fenced_reference(), &cfg.rustc_bin, max_stderr).passed)
        .count();
    let pos_rate = (pos_passed as f64) / (smoke_tasks.len().max(1) as f64);

    let engine = SwarmGpuEngine::new(BackendMode::Cuda)
        .map_err(|e| anyhow::anyhow!("SwarmGpuEngine init: {e}"))?;
    let t_load = Instant::now();
    let mut model = ResidentQwen3Encoder::load_safetensors_dir(&engine, &cfg.model_dir, None)
        .map_err(|e| anyhow::anyhow!("load Qwen3: {e}"))?;
    model
        .load_lm_head(&cfg.model_dir)
        .map_err(|e| anyhow::anyhow!("load lm_head: {e}"))?;
    let mut base_snap = model
        .snapshot_upper_weights(
            spec.lora_consolidation.layer_start,
            spec.lora_consolidation.layer_end,
        )
        .map_err(|e| anyhow::anyhow!("snapshot base: {e}"))?;
    base_snap.lm_head = None;
    let base_sha = base_snap.sha256_hex(&spec.base_model.base_rev_id);
    let model_load_secs = t_load.elapsed().as_secs_f64();

    // 1. Greedy Pass@1 on DEV_SMOKE (16) at uniform batch 16
    let smoke_eval = eval_w6_tasks_greedy_b16(&mut model, &spec, &smoke_tasks, &cfg.rustc_bin)?;

    // 2. K=2 sampled distinctness check across 8 family-balanced tasks packed into ONE batch of 16!
    let r0 = &spec.system2_discovery.round0_sampling;
    let smoke_prompts: Vec<String> = smoke_tasks
        .iter()
        .map(|t| t.build_qwen3_prompt(&spec.base_model.prompt_suffix_required))
        .collect();
    let fam8_prompts: Vec<String> = (0..8).map(|f| smoke_prompts[f * 2].clone()).collect();
    let mut packed_prompts = Vec::with_capacity(16);
    let mut packed_seeds = Vec::with_capacity(16);
    for i in 0..8 {
        packed_prompts.push(fam8_prompts[i].clone());
        packed_seeds.push(r0.seed_base + i as u64 * 11 + 1);
    }
    for i in 0..8 {
        packed_prompts.push(fam8_prompts[i].clone());
        packed_seeds.push(r0.seed_base + i as u64 * 11 + 2);
    }
    let (packed_draws, g_dist) = generate_uniform_b16(
        &mut model,
        &spec,
        &packed_prompts,
        r0.temperature,
        r0.top_p,
        r0.top_k,
        &packed_seeds,
    )?;
    let draw1 = &packed_draws[0..8];
    let draw2 = &packed_draws[8..16];
    let raw_distinct = draw1
        .iter()
        .zip(draw2.iter())
        .filter(|(a, b)| a.text != b.text)
        .count();
    let norm_distinct = draw1
        .iter()
        .zip(draw2.iter())
        .filter(|(a, b)| normalize_rust_for_distinctness(&a.text) != normalize_rust_for_distinctness(&b.text))
        .count();
    let raw_distinct_ratio = (raw_distinct as f64) / 8.0;
    let norm_distinct_ratio = (norm_distinct as f64) / 8.0;

    // 3. OOF_200 base floor check
    let oof_probes = build_w3_oof_200();
    let (oof_res, oof_gpu_secs) =
        eval_oof_200_qwen3_raw(&mut model, &oof_probes, spec.base_model.uniform_batch_size)?;
    let oof_solved = oof_res.iter().filter(|&&b| b).count();

    // 4. 1-step (grad_accum=4) LoRA timing probe + merge + fresh-OS-process full-vocab (16 + 8 padded) reload parity
    let tokenizer = Qwen3Tokenizer::load(&cfg.model_dir.join("tokenizer.json"))
        .map_err(|e| anyhow::anyhow!("load tokenizer: {e}"))?;
    let mut timing_samples = Vec::new();
    for t in &smoke_tasks {
        let p_ids = tokenizer.encode_with_special(&t.build_qwen3_prompt(&spec.base_model.prompt_suffix_required));
        let mut r_ids = tokenizer.encode_with_special(&t.fenced_reference());
        r_ids.push(spec.base_model.eos_token_ids[0]);
        let prompt_len = p_ids.len();
        let mut full = p_ids;
        full.extend(r_ids);
        if full.len() >= 2 && full.len() <= spec.benchmark.max_train_seq_len {
            let mut loss_mask = vec![false; full.len() - 1];
            for pos in prompt_len.saturating_sub(1)..(full.len() - 1) {
                loss_mask[pos] = true;
            }
            timing_samples.push(TrainingSample {
                tokens: full,
                loss_mask,
            });
        }
    }
    let cached = cache_qwen3_prefix_samples(&mut model, &timing_samples[..4.min(timing_samples.len())], spec.lora_consolidation.layer_start)
        .map_err(|e| anyhow::anyhow!("cache timing samples: {e}"))?;
    let mut lora_cfg = Qwen3DeepLoraConfig::default();
    lora_cfg.layer_start = spec.lora_consolidation.layer_start;
    lora_cfg.layer_end = spec.lora_consolidation.layer_end;
    lora_cfg.rank = spec.lora_consolidation.rank;
    lora_cfg.alpha = spec.lora_consolidation.alpha;
    lora_cfg.lr = spec.lora_consolidation.lr;
    lora_cfg.min_lr = spec.lora_consolidation.min_lr;
    lora_cfg.weight_decay = spec.lora_consolidation.weight_decay;
    lora_cfg.grad_clip_norm = spec.lora_consolidation.grad_clip_norm;
    let probe_ga = 4usize;
    lora_cfg.grad_accum_steps = probe_ga;
    lora_cfg.max_steps = 1;
    lora_cfg.seed = spec.lora_consolidation.lora_init_seed;
    let schedule_4: Vec<usize> = (0..probe_ga).map(|i| i % cached.len()).collect();
    let t_lora = Instant::now();
    let (adapter, _loss_hist) = train_qwen3_deep_lora_scheduled_rust_cuda(
        &model,
        &cached,
        &schedule_4,
        &cached[..1],
        &lora_cfg,
    )
    .map_err(|e| anyhow::anyhow!("smoke 1-step lora: {e}"))?;
    let lora_2step_secs = t_lora.elapsed().as_secs_f64();
    let secs_per_lora_step =
        lora_2step_secs * (spec.lora_consolidation.grad_accum_steps as f64) / (probe_ga as f64);

    let t_ms = Instant::now();
    let merge_rep = merge_qwen3_lora_into_model(&mut model, &adapter, None, spec.lora_consolidation.merge_scale)
        .map_err(|e| anyhow::anyhow!("smoke merge: {e}"))?;
    let delta_frob = merge_rep.total_bf16_delta_frob;
    let mut merged_snap = model
        .snapshot_upper_weights(
            spec.lora_consolidation.layer_start,
            spec.lora_consolidation.layer_end,
        )
        .map_err(|e| anyhow::anyhow!("snapshot merged: {e}"))?;
    merged_snap.lm_head = None;
    let merged_sha = merged_snap.sha256_hex(&spec.base_model.base_rev_id);
    fs::create_dir_all(&cfg.work_dir)?;
    let blob_path = cfg.work_dir.join("smoke_merged.bf16");
    merged_snap
        .save_binary_file(&blob_path, &spec.base_model.base_rev_id)
        .map_err(|e| anyhow::anyhow!("save smoke blob: {e}"))?;
    let merge_save_secs = t_ms.elapsed().as_secs_f64();

    // Parent full-vocab logits + 32-token greedy tokens on 16 full AND 8 padded probes
    let t_par = Instant::now();
    let par_toks = spec.base_model.reload_parity_decode_tokens;
    let p16 = smoke_prompts.clone();
    let p8 = smoke_prompts[0..8].to_vec();
    let l16 = prefill_logits_uniform_b16(&mut model, &spec, &p16)?;
    let l8 = prefill_logits_uniform_b16(&mut model, &spec, &p8)?;
    let l16_sha: Vec<String> = l16.iter().map(|v| sha256_f32_slice(v)).collect();
    let l8_sha: Vec<String> = l8.iter().map(|v| sha256_f32_slice(v)).collect();
    let (d16, _) = generate_uniform_b16_with_cap(&mut model, &spec, &p16, par_toks, 0.0, 1.0, 0, &vec![0u64; 16])?;
    let (d8, _) = generate_uniform_b16_with_cap(&mut model, &spec, &p8, par_toks, 0.0, 1.0, 0, &vec![0u64; 8])?;
    let parent_par_secs = t_par.elapsed().as_secs_f64();

    // Restore base weights in parent & verify bit-exact restore
    model
        .restore_upper_weights(&base_snap)
        .map_err(|e| anyhow::anyhow!("restore base: {e}"))?;
    let mut rb_base = model
        .snapshot_upper_weights(
            spec.lora_consolidation.layer_start,
            spec.lora_consolidation.layer_end,
        )
        .map_err(|e| anyhow::anyhow!("readback base: {e}"))?;
    rb_base.lm_head = None;
    let base_restore_exact = rb_base.sha256_hex(&spec.base_model.base_rev_id) == base_sha;

    // Free GPU before spawning fresh child process
    drop(model);
    drop(engine);

    let child_req = W6ChildEvalRequest {
        arm_name: "smoke_parity_child".to_string(),
        spec_path: cfg.spec_path.clone(),
        knob_preset_index: cfg.knob_preset_index,
        model_dir: cfg.model_dir.clone(),
        weights_blob_path: Some(blob_path),
        expected_weights_sha256: Some(merged_sha.clone()),
        rustc_bin: cfg.rustc_bin.clone(),
        eval_mode: "parity_only".to_string(),
        target_task_ids: Vec::new(),
        parity_full_16_prompts: p16,
        parity_full_16_logits_sha256: l16_sha,
        parity_full_16_greedy_tokens: d16.into_iter().map(|o| o.token_ids).collect(),
        parity_padded_8_prompts: p8,
        parity_padded_8_logits_sha256: l8_sha,
        parity_padded_8_greedy_tokens: d8.into_iter().map(|o| o.token_ids).collect(),
        run_oof_200: false,
        out_json_path: cfg.work_dir.join("smoke_parity_child_out.json"),
    };
    let child_res = spawn_w6_eval_child(&child_req, &cfg.work_dir)?;
    let reload_parity_exact = child_res["parity_exact"].as_bool().unwrap_or(false) && base_restore_exact;
    let child_load_secs = child_res["child_load_secs"].as_f64().unwrap_or(90.0);
    let child_par_secs = child_res["parity_secs"].as_f64().unwrap_or(0.0);

    // Active GPU compute vs Total worker-secs accounting (transparent & strict!)
    let stage1b_active_gpu_secs =
        smoke_eval.gpu_secs + g_dist + oof_gpu_secs + lora_2step_secs + parent_par_secs + child_par_secs;
    let stage1b_total_worker_secs =
        stage1b_active_gpu_secs + model_load_secs + merge_save_secs + child_load_secs;
    let cum_worker_secs = cfg.prior_cum_worker_secs + hdr_1a.cumulative_wave_worker_secs + stage1b_total_worker_secs;

    // Live full success-path remaining worker-second projection (1c + 2a + 2b + 2c) strictly from spec!
    let secs_per_gen = (smoke_eval.gpu_secs / (smoke_tasks.len().max(1) as f64)).max(0.2);
    let dev_tr_n = spec.benchmark.splits.dev_train_total as f64;
    let eval_n = spec.benchmark.splits.eval_fresh_total as f64;
    let exp_n = spec.lora_consolidation.exposed_unique_coding_tasks_exact as f64;
    let proj_1c = (spec.benchmark.splits.calib_total as f64 + 75.0) * secs_per_gen + model_load_secs;
    let proj_2a = (dev_tr_n + (spec.system2_discovery.max_misses_searched_dev_train as f64) * 1.7) * secs_per_gen
        + 3.0 * model_load_secs;
    let proj_2b = 3.0 * (spec.lora_consolidation.max_steps as f64) * secs_per_lora_step
        + 3.0 * merge_save_secs
        + child_load_secs
        + exp_n * secs_per_gen
        + oof_gpu_secs
        + 30.0;
    let proj_2c = 4.0 * eval_n * secs_per_gen + 4.0 * oof_gpu_secs + 4.0 * child_load_secs;
    let projected_remaining = proj_1c + proj_2a + proj_2b + proj_2c;
    let launch_est = cum_worker_secs + spec.budgets.launch_gate_safety_factor * projected_remaining;
    let within_launch_gate = stage1b_active_gpu_secs <= spec.budgets.stage1b_smoke_active_gpu_cap_secs_lte
        && stage1b_total_worker_secs <= spec.budgets.stage1b_smoke_total_worker_cap_secs_lte
        && launch_est <= spec.budgets.wave_cumulative_dev_worker_cap_secs_lte;

    let stage_passed = (pos_rate - spec.gates.positive_control_pass_rate_eq).abs() < 1e-12
        && smoke_eval.length_stopped_count <= spec.gates.smoke_max_length_stopped_count_eq
        && smoke_eval.forbidden_think_token_count == spec.gates.forbidden_raw_think_token_count_eq
        && raw_distinct_ratio >= spec.system2_discovery.distinctness_probe.min_raw_distinct_ratio_gte
        && norm_distinct_ratio >= spec.system2_discovery.distinctness_probe.min_norm_distinct_ratio_gte
        && oof_solved >= spec.gates.oof_200_min_base_solved_gte
        && reload_parity_exact
        && delta_frob > 0.0
        && within_launch_gate;

    let receipt = W6ReceiptHeader {
        stage: "stage1b".to_string(),
        spec_sha256: spec_sha,
        knob_preset_index: cfg.knob_preset_index,
        git_commit,
        git_dirty,
        binary_sha256: binary_sha,
        model_sha256: Some(base_sha),
        tokenizer_sha256: tok_sha,
        split_pool_sha256: split_pool_sha,
        prev_receipt_sha256: Some(sha_1a),
        stage_passed,
        within_launch_gate,
        stage_active_gpu_secs: stage1b_active_gpu_secs,
        stage_total_worker_secs: stage1b_total_worker_secs,
        cumulative_wave_worker_secs: cum_worker_secs,
    };

    let report = sort_json_value(&json!({
        "format": "rwkv-clm-wave-w6-stage1b/1",
        "receipt": receipt,
        "status": if stage_passed { "PASS" } else { "FAIL" },
        "live_positive_control": { "passed": pos_passed, "total": smoke_tasks.len(), "rate": pos_rate },
        "smoke_eval": smoke_eval,
        "distinctness": {
            "raw_distinct_ratio": raw_distinct_ratio,
            "norm_distinct_ratio": norm_distinct_ratio,
        },
        "oof_200": { "solved": oof_solved, "total": 200, "gpu_secs": oof_gpu_secs },
        "lora_timing": {
            "lora_2step_secs": lora_2step_secs,
            "secs_per_step": secs_per_lora_step,
            "delta_frob": delta_frob,
            "merged_sha256": merged_sha,
            "base_restore_exact": base_restore_exact,
        },
        "child_reload_parity": child_res,
        "budget_projection": {
            "secs_per_gen": secs_per_gen,
            "proj_1c": proj_1c,
            "proj_2a": proj_2a,
            "proj_2b": proj_2b,
            "proj_2c": proj_2c,
            "projected_remaining_worker_secs": projected_remaining,
            "safety_adjusted_total_worker_secs": launch_est,
            "within_launch_gate": within_launch_gate,
        },
    }));

    if let Some(p) = cfg.out_path.parent() {
        fs::create_dir_all(p)?;
    }
    fs::write(&cfg.out_path, serde_json::to_string_pretty(&report)?)?;
    eprintln!(
        "[wave-w6-stage1b] status={} | smoke={}/16 len_stop={} raw_dist={:.1}% oof={}/200 parity={} active={:.1}s tot={:.1}s proj_tot={:.1}s",
        if stage_passed { "PASS" } else { "FAIL" },
        smoke_eval.solved,
        smoke_eval.length_stopped_count,
        raw_distinct_ratio * 100.0,
        oof_solved,
        reload_parity_exact,
        stage1b_active_gpu_secs,
        stage1b_total_worker_secs,
        launch_est
    );
    Ok(report)
}

// ---------------------------------------------------------------------------
// Stage 1c: Disposable CALIB_64 Calibration & Recovery Gate
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct WaveW6Stage1cConfig {
    pub enable_experiment: bool,
    pub spec_path: PathBuf,
    pub knob_preset_index: usize,
    pub attempt_index: usize,
    pub stage1b_receipt: PathBuf,
    pub model_dir: PathBuf,
    pub rustc_bin: String,
    pub out_path: PathBuf,
    pub allow_dirty_git: bool,
}

#[cfg(not(feature = "cuda"))]
pub fn run_wave_w6_stage1c(_cfg: &WaveW6Stage1cConfig) -> Result<Value> {
    bail!("wave-w6-stage1c requires --features cuda")
}

#[cfg(feature = "cuda")]
pub fn run_wave_w6_stage1c(cfg: &WaveW6Stage1cConfig) -> Result<Value> {
    if !cfg.enable_experiment {
        bail!("Wave W6 is default-off: pass --enable-experiment");
    }
    let (spec, spec_sha) = W6Spec::load(&cfg.spec_path)?;
    let (git_commit, git_dirty) = current_git_state();
    let binary_sha = current_binary_sha256();
    let tok_sha = sha256_file_hex(&cfg.model_dir.join("tokenizer.json")).unwrap_or_default();

    let (hdr_1b, sha_1b, val_1b) = verify_prereq_receipt(
        &cfg.stage1b_receipt,
        "stage1b",
        &spec_sha,
        cfg.knob_preset_index,
        Some(&binary_sha),
        !cfg.allow_dirty_git,
    )?;
    let dev_tasks = build_w6_dev_splits(&spec, cfg.knob_preset_index)?;
    let calib_tasks: Vec<&W6Task> = dev_tasks
        .iter()
        .filter(|t| t.split == W6Split::Calib64)
        .collect();
    let split_pool_sha = hash_task_pool(&dev_tasks);

    let engine = SwarmGpuEngine::new(BackendMode::Cuda)
        .map_err(|e| anyhow::anyhow!("SwarmGpuEngine init: {e}"))?;
    let t_load = Instant::now();
    let mut model = ResidentQwen3Encoder::load_safetensors_dir(&engine, &cfg.model_dir, None)
        .map_err(|e| anyhow::anyhow!("load Qwen3: {e}"))?;
    model
        .load_lm_head(&cfg.model_dir)
        .map_err(|e| anyhow::anyhow!("load lm_head: {e}"))?;
    let load_secs = t_load.elapsed().as_secs_f64();

    let calib_eval = eval_w6_tasks_greedy_b16(&mut model, &spec, &calib_tasks, &cfg.rustc_bin)?;
    let k_solves = calib_eval.solved;
    let (cp_lo, cp_hi) = clopper_pearson_95(k_solves, calib_tasks.len());
    let in_band = k_solves >= spec.gates.calib_g0_solves_min_int
        && k_solves <= spec.gates.calib_g0_solves_max_int;
    let is_final = cfg.attempt_index >= spec.benchmark.calibration_transition_rule.max_attempts;

    let next_preset_suggestion = if !in_band && !is_final {
        if k_solves < spec.benchmark.calibration_transition_rule.in_band_calib_solves_min_int {
            Some(spec.benchmark.calibration_transition_rule.if_calib_solves_lt_16_next_preset)
        } else {
            Some(spec.benchmark.calibration_transition_rule.if_calib_solves_gt_36_next_preset)
        }
    } else {
        None
    };

    // Skip repair rounds when out-of-band on attempt 1 (saving ~110s per Rev 3!)
    let (disc_records, rep_gpu_secs, rep_cpu_secs) =
        if !in_band && spec.benchmark.calibration_transition_rule.skip_calib_repair_when_out_of_band {
            (Vec::new(), 0.0, 0.0)
        } else {
            let misses: Vec<&W6Task> = calib_tasks
                .iter()
                .zip(calib_eval.rows.iter())
                .filter(|(_, r)| !r.passed)
                .map(|(&t, _)| t)
                .collect();
            run_w6_system2_repair_loop(&mut model, &spec, &misses, 77_000, &cfg.rustc_bin)?
        };

    let misses_n = disc_records.len();
    let rec_n = disc_records.iter().filter(|r| r.solved).count();
    let rec_rate = if misses_n == 0 {
        0.0
    } else {
        (rec_n as f64) / (misses_n as f64)
    };
    let (rec_cp_lo, rec_cp_hi) = clopper_pearson_95(rec_n, misses_n);
    let est_train_misses = ((spec.benchmark.splits.dev_train_total as f64) * (1.0 - calib_eval.pass_rate))
        .min(spec.system2_discovery.max_misses_searched_dev_train as f64);
    let projected_dev_disc = (est_train_misses * rec_rate).round() as usize;

    let active_gpu = calib_eval.gpu_secs + rep_gpu_secs;
    let total_worker = load_secs + active_gpu;
    let cum_worker = hdr_1b.cumulative_wave_worker_secs + total_worker;

    // Post-1c launch projection for Stage 2a + 2b + 2c strictly from spec!
    let secs_per_gen = (calib_eval.gpu_secs / (calib_tasks.len().max(1) as f64)).max(0.2);
    let secs_per_step = val_1b["lora_timing"]["secs_per_step"].as_f64().unwrap_or(8.5);
    let dev_tr_n = spec.benchmark.splits.dev_train_total as f64;
    let eval_n = spec.benchmark.splits.eval_fresh_total as f64;
    let exp_n = spec.lora_consolidation.exposed_unique_coding_tasks_exact as f64;
    let proj_2a = (dev_tr_n + (spec.system2_discovery.max_misses_searched_dev_train as f64) * 1.7) * secs_per_gen
        + 3.0 * load_secs;
    let proj_2b = 3.0 * (spec.lora_consolidation.max_steps as f64) * secs_per_step
        + 168.0
        + load_secs
        + exp_n * secs_per_gen
        + 35.0;
    let proj_2c = 4.0 * eval_n * secs_per_gen + 34.0 + 4.0 * load_secs;
    let projected_remaining = proj_2a + proj_2b + proj_2c;
    let launch_est = cum_worker + spec.budgets.launch_gate_safety_factor * projected_remaining;
    let within_launch_gate = active_gpu <= spec.budgets.stage1c_calib_per_attempt_active_gpu_cap_secs_lte
        && launch_est <= spec.budgets.wave_cumulative_dev_worker_cap_secs_lte;

    let compiled_n = calib_eval
        .rows
        .iter()
        .filter(|r| {
            matches!(
                r.error_code.as_str(),
                "OK" | "E_RUST_PUBLIC_TEST_FAILED" | "E_RUST_HIDDEN_TEST_FAILED" | "E_RUST_TIMEOUT"
            )
        })
        .count();
    let pass_given_compile = if compiled_n == 0 {
        0.0
    } else {
        (k_solves as f64) / (compiled_n as f64)
    };

    let recovery_ok = rec_rate >= spec.system2_discovery.calib_recovery_min_rate_gte
        && rec_cp_lo >= spec.system2_discovery.calib_recovery_cp95_lo_min_gte
        && projected_dev_disc >= spec.system2_discovery.calib_projected_dev_discoveries_min_gte;
    let hygiene_live_ok = calib_eval.length_stopped_rate <= spec.gates.max_length_stopped_rate_lte
        && calib_eval.forbidden_think_token_count == spec.gates.forbidden_raw_think_token_count_eq;
    let stage_passed = in_band && recovery_ok && hygiene_live_ok && within_launch_gate;

    let status_str = if stage_passed {
        "PASS"
    } else if next_preset_suggestion.is_some() {
        "CALIB_RETRY_PRESET"
    } else if !within_launch_gate {
        "VOID_BUDGET_EXCEEDED"
    } else if !hygiene_live_ok {
        "VOID_HARNESS_DEFECT"
    } else if !in_band {
        "VOID_DEV_BAND"
    } else {
        "VOID_LOW_DISCOVERY_SIGNAL"
    };

    let receipt = W6ReceiptHeader {
        stage: "stage1c".to_string(),
        spec_sha256: spec_sha,
        knob_preset_index: cfg.knob_preset_index,
        git_commit,
        git_dirty,
        binary_sha256: binary_sha,
        model_sha256: hdr_1b.model_sha256,
        tokenizer_sha256: tok_sha,
        split_pool_sha256: split_pool_sha,
        prev_receipt_sha256: Some(sha_1b),
        stage_passed,
        within_launch_gate,
        stage_active_gpu_secs: active_gpu,
        stage_total_worker_secs: total_worker,
        cumulative_wave_worker_secs: cum_worker,
    };

    let report = sort_json_value(&json!({
        "format": "rwkv-clm-wave-w6-stage1c/1",
        "receipt": receipt,
        "status": status_str,
        "attempt_index": cfg.attempt_index,
        "is_final_attempt": is_final,
        "next_preset_suggestion": next_preset_suggestion,
        "calib_g0": {
            "solved": k_solves,
            "total": calib_tasks.len(),
            "pass_rate": calib_eval.pass_rate,
            "cp95": [cp_lo, cp_hi],
            "in_band": in_band,
            "compiled_count": compiled_n,
            "pass_given_compile": pass_given_compile,
            "eval": calib_eval,
        },
        "calib_system2_recovery": {
            "misses_searched": misses_n,
            "recovered": rec_n,
            "recovery_rate": rec_rate,
            "recovery_cp95": [rec_cp_lo, rec_cp_hi],
            "projected_dev_discoveries": projected_dev_disc,
            "recovery_ok": recovery_ok,
            "repair_gpu_secs": rep_gpu_secs,
            "repair_cpu_secs": rep_cpu_secs,
            "records": disc_records,
        },
        "budget_projection": {
            "secs_per_gen": secs_per_gen,
            "projected_remaining_worker_secs": projected_remaining,
            "safety_adjusted_total_worker_secs": launch_est,
            "within_launch_gate": within_launch_gate,
        },
    }));

    if let Some(p) = cfg.out_path.parent() {
        fs::create_dir_all(p)?;
    }
    fs::write(&cfg.out_path, serde_json::to_string_pretty(&report)?)?;
    eprintln!(
        "[wave-w6-stage1c] status={} | calib={}/64 (compiled={}, p|c={:.1}%) rec={}/{} ({:.1}%, proj={}) active={:.1}s proj_tot={:.1}s",
        status_str,
        k_solves,
        compiled_n,
        pass_given_compile * 100.0,
        rec_n,
        misses_n,
        rec_rate * 100.0,
        projected_dev_disc,
        active_gpu,
        launch_est
    );
    Ok(report)
}

// ---------------------------------------------------------------------------
// Stage 2a: DEV_TRAIN (480) Discovery (supports 3-Spark sharding + merge)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct WaveW6Stage2aConfig {
    pub enable_experiment: bool,
    pub spec_path: PathBuf,
    pub knob_preset_index: usize,
    pub stage1a_eval_receipt: PathBuf,
    pub model_dir: PathBuf,
    pub rustc_bin: String,
    pub shard_idx: usize,
    pub num_shards: usize,
    pub out_path: PathBuf,
    pub allow_dirty_git: bool,
}

#[cfg(not(feature = "cuda"))]
pub fn run_wave_w6_stage2a_shard(_cfg: &WaveW6Stage2aConfig) -> Result<Value> {
    bail!("wave-w6-stage2a requires --features cuda")
}

#[cfg(feature = "cuda")]
pub fn run_wave_w6_stage2a_shard(cfg: &WaveW6Stage2aConfig) -> Result<Value> {
    if !cfg.enable_experiment {
        bail!("Wave W6 is default-off: pass --enable-experiment");
    }
    let (spec, spec_sha) = W6Spec::load(&cfg.spec_path)?;
    let (git_commit, git_dirty) = current_git_state();
    let binary_sha = current_binary_sha256();
    let tok_sha = sha256_file_hex(&cfg.model_dir.join("tokenizer.json")).unwrap_or_default();

    let (hdr_1ae, sha_1ae, _) = verify_prereq_receipt(
        &cfg.stage1a_eval_receipt,
        "stage1a-eval",
        &spec_sha,
        cfg.knob_preset_index,
        Some(&binary_sha),
        !cfg.allow_dirty_git,
    )?;
    let dev_tasks = build_w6_dev_splits(&spec, cfg.knob_preset_index)?;
    let train_all: Vec<&W6Task> = dev_tasks
        .iter()
        .filter(|t| t.split == W6Split::DevTrain)
        .collect();
    let num_shards = cfg.num_shards.max(1);
    let shard_tasks: Vec<&W6Task> = train_all
        .iter()
        .enumerate()
        .filter(|(i, _)| i % num_shards == cfg.shard_idx)
        .map(|(_, &t)| t)
        .collect();

    let engine = SwarmGpuEngine::new(BackendMode::Cuda)
        .map_err(|e| anyhow::anyhow!("SwarmGpuEngine init: {e}"))?;
    let t_load = Instant::now();
    let mut model = ResidentQwen3Encoder::load_safetensors_dir(&engine, &cfg.model_dir, None)
        .map_err(|e| anyhow::anyhow!("load Qwen3: {e}"))?;
    model
        .load_lm_head(&cfg.model_dir)
        .map_err(|e| anyhow::anyhow!("load lm_head: {e}"))?;
    let load_secs = t_load.elapsed().as_secs_f64();

    let train_eval = eval_w6_tasks_greedy_b16(&mut model, &spec, &shard_tasks, &cfg.rustc_bin)?;
    let fam_vec: Vec<W6Family> = shard_tasks.iter().map(|t| t.family).collect();
    let miss_flags: Vec<bool> = train_eval.rows.iter().map(|r| !r.passed).collect();
    let shard_miss_cap = (spec.system2_discovery.max_misses_searched_dev_train + num_shards - 1) / num_shards;
    let miss_idxs = select_w6_family_balanced_indices(&fam_vec, &miss_flags, shard_miss_cap);
    let miss_tasks: Vec<&W6Task> = miss_idxs.iter().map(|&i| shard_tasks[i]).collect();

    let (disc_records, rep_gpu_secs, rep_cpu_secs) = run_w6_system2_repair_loop(
        &mut model,
        &spec,
        &miss_tasks,
        (cfg.shard_idx as u64) * 10_000_000,
        &cfg.rustc_bin,
    )?;

    let active_gpu = train_eval.gpu_secs + rep_gpu_secs;
    let total_worker = load_secs + active_gpu;

    let report = sort_json_value(&json!({
        "format": "rwkv-clm-wave-w6-stage2a-shard/1",
        "shard_idx": cfg.shard_idx,
        "num_shards": num_shards,
        "spec_sha256": spec_sha,
        "knob_preset_index": cfg.knob_preset_index,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "binary_sha256": binary_sha,
        "tokenizer_sha256": tok_sha,
        "prev_receipt_sha256": sha_1ae,
        "prev_cum_worker_secs": hdr_1ae.cumulative_wave_worker_secs,
        "load_secs": load_secs,
        "active_gpu_secs": active_gpu,
        "total_worker_secs": total_worker,
        "repair_cpu_secs": rep_cpu_secs,
        "train_eval": train_eval,
        "discovery_records": disc_records,
    }));

    if let Some(p) = cfg.out_path.parent() {
        fs::create_dir_all(p)?;
    }
    fs::write(&cfg.out_path, serde_json::to_string_pretty(&report)?)?;
    let solved_disc = disc_records.iter().filter(|r| r.solved).count();
    eprintln!(
        "[wave-w6-stage2a shard {}/{}] g0={}/{} disc={}/{} active={:.1}s tot={:.1}s",
        cfg.shard_idx,
        num_shards,
        train_eval.solved,
        shard_tasks.len(),
        solved_disc,
        disc_records.len(),
        active_gpu,
        total_worker
    );
    Ok(report)
}

/// Deterministically merge 1..=3 Stage 2a shards into the canonical Stage 2a receipt.
pub fn merge_wave_w6_stage2a_shards(
    spec_path: &Path,
    knob_preset_index: usize,
    shard_paths: &[PathBuf],
    out_path: &Path,
) -> Result<Value> {
    let (spec, spec_sha) = W6Spec::load(spec_path)?;
    if shard_paths.is_empty() {
        bail!("merge_wave_w6_stage2a_shards requires at least 1 shard");
    }
    let mut all_eval_rows: Vec<W6TaskEvalRow> = Vec::new();
    let mut all_disc_records: Vec<W6DiscoveryRecord> = Vec::new();
    let mut sum_active_gpu = 0.0f64;
    let mut sum_worker = 0.0f64;
    let mut base_cum_worker = 0.0f64;
    let mut prev_sha = None;
    let mut git_commit = String::new();
    let mut git_dirty = false;
    let mut binary_sha = String::new();
    let mut tok_sha = String::new();

    for (i, sp) in shard_paths.iter().enumerate() {
        let v: Value = serde_json::from_str(&fs::read_to_string(sp)?)?;
        if v["spec_sha256"].as_str() != Some(spec_sha.as_str()) {
            bail!("shard {} spec_sha256 mismatch", sp.display());
        }
        if i == 0 {
            base_cum_worker = v["prev_cum_worker_secs"].as_f64().unwrap_or(0.0);
            prev_sha = v["prev_receipt_sha256"].as_str().map(String::from);
            git_commit = v["git_commit"].as_str().unwrap_or_default().to_string();
            git_dirty = v["git_dirty"].as_bool().unwrap_or(true);
            binary_sha = v["binary_sha256"].as_str().unwrap_or_default().to_string();
            tok_sha = v["tokenizer_sha256"].as_str().unwrap_or_default().to_string();
        }
        sum_active_gpu += v["active_gpu_secs"].as_f64().unwrap_or(0.0);
        sum_worker += v["total_worker_secs"].as_f64().unwrap_or(0.0);
        let rows: Vec<W6TaskEvalRow> = serde_json::from_value(v["train_eval"]["rows"].clone())?;
        let recs: Vec<W6DiscoveryRecord> = serde_json::from_value(v["discovery_records"].clone())?;
        all_eval_rows.extend(rows);
        all_disc_records.extend(recs);
    }

    all_eval_rows.sort_by(|a, b| a.task_id.cmp(&b.task_id));
    all_disc_records.sort_by(|a, b| a.task_id.cmp(&b.task_id));

    let g0_solved = all_eval_rows.iter().filter(|r| r.passed).count();
    let g0_total = all_eval_rows.len();
    let g0_rate = (g0_solved as f64) / (g0_total.max(1) as f64);
    let len_stop_rate =
        (all_eval_rows.iter().filter(|r| r.length_stopped).count() as f64) / (g0_total.max(1) as f64);
    let forb_think: usize = all_eval_rows
        .iter()
        .map(|r| r.forbidden_think_token_count)
        .sum::<usize>()
        + all_disc_records
            .iter()
            .map(|r| r.forbidden_think_tokens)
            .sum::<usize>();

    let verified_records: Vec<&W6DiscoveryRecord> =
        all_disc_records.iter().filter(|r| r.solved && r.verified_fenced_solution.is_some()).collect();
    let unique_verified = verified_records.len();
    let verified_fams: BTreeSet<&str> = verified_records.iter().map(|r| r.family.as_str()).collect();
    let verified_family_count = verified_fams.len();

    let cum_worker = base_cum_worker + sum_worker;
    let in_band = g0_rate >= spec.gates.dev_train_g0_band_gte && g0_rate <= spec.gates.dev_train_g0_band_lte;
    let disc_ok = unique_verified >= spec.system2_discovery.min_verified_discoveries_total_gte
        && verified_family_count >= spec.system2_discovery.min_verified_discoveries_families_gte;
    let hygiene_ok =
        len_stop_rate <= spec.gates.max_length_stopped_rate_lte && forb_think == spec.gates.forbidden_raw_think_token_count_eq;
    let within_launch_gate = cum_worker <= spec.budgets.wave_cumulative_dev_worker_cap_secs_lte;
    let stage_passed = in_band && disc_ok && hygiene_ok && within_launch_gate;

    let dev_tasks = build_w6_dev_splits(&spec, knob_preset_index)?;
    let receipt = W6ReceiptHeader {
        stage: "stage2a".to_string(),
        spec_sha256: spec_sha,
        knob_preset_index,
        git_commit,
        git_dirty,
        binary_sha256: binary_sha,
        model_sha256: None,
        tokenizer_sha256: tok_sha,
        split_pool_sha256: hash_task_pool(&dev_tasks),
        prev_receipt_sha256: prev_sha,
        stage_passed,
        within_launch_gate,
        stage_active_gpu_secs: sum_active_gpu,
        stage_total_worker_secs: sum_worker,
        cumulative_wave_worker_secs: cum_worker,
    };

    let report = sort_json_value(&json!({
        "format": "rwkv-clm-wave-w6-stage2a/1",
        "receipt": receipt,
        "status": if stage_passed { "PASS" } else if !within_launch_gate { "VOID_BUDGET_EXCEEDED" } else if !hygiene_ok { "VOID_HARNESS_DEFECT" } else if !in_band { "VOID_DEV_BAND" } else { "VOID_LOW_DISCOVERY_SIGNAL" },
        "dev_train_g0": {
            "solved": g0_solved,
            "total": g0_total,
            "pass_rate": g0_rate,
            "length_stopped_rate": len_stop_rate,
            "forbidden_think_tokens": forb_think,
            "rows": all_eval_rows,
        },
        "discovery": {
            "misses_searched": all_disc_records.len(),
            "unique_verified_discoveries": unique_verified,
            "verified_families_count": verified_family_count,
            "records": all_disc_records,
        },
    }));

    if let Some(p) = out_path.parent() {
        fs::create_dir_all(p)?;
    }
    fs::write(out_path, serde_json::to_string_pretty(&report)?)?;
    eprintln!(
        "[wave-w6-stage2a-merge] status={} | g0={}/{} ({:.1}%) disc={}/{} ({}/8 fams) cum_worker={:.1}s",
        report["status"].as_str().unwrap_or("?"),
        g0_solved,
        g0_total,
        g0_rate * 100.0,
        unique_verified,
        all_disc_records.len(),
        verified_family_count,
        cum_worker
    );
    Ok(report)
}

// ---------------------------------------------------------------------------
// Stage 2b: Canonical `gb10-node-3` LoRA Consolidation + Pre-EVAL Install & Retention Gate
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct WaveW6Stage2bConfig {
    pub enable_experiment: bool,
    pub spec_path: PathBuf,
    pub knob_preset_index: usize,
    pub stage2a_receipt: PathBuf,
    pub model_dir: PathBuf,
    pub rustc_bin: String,
    pub work_dir: PathBuf,
    pub out_path: PathBuf,
    pub allow_dirty_git: bool,
}

#[cfg(not(feature = "cuda"))]
pub fn run_wave_w6_stage2b(_cfg: &WaveW6Stage2bConfig) -> Result<Value> {
    bail!("wave-w6-stage2b requires --features cuda")
}

#[cfg(feature = "cuda")]
pub fn run_wave_w6_stage2b(cfg: &WaveW6Stage2bConfig) -> Result<Value> {
    if !cfg.enable_experiment {
        bail!("Wave W6 is default-off: pass --enable-experiment");
    }
    let (spec, spec_sha) = W6Spec::load(&cfg.spec_path)?;
    let (git_commit, git_dirty) = current_git_state();
    let binary_sha = current_binary_sha256();
    let tok_sha = sha256_file_hex(&cfg.model_dir.join("tokenizer.json")).unwrap_or_default();

    let (hdr_2a, sha_2a, val_2a) = verify_prereq_receipt(
        &cfg.stage2a_receipt,
        "stage2a",
        &spec_sha,
        cfg.knob_preset_index,
        Some(&binary_sha),
        !cfg.allow_dirty_git,
    )?;

    let dev_tasks = build_w6_dev_splits(&spec, cfg.knob_preset_index)?;
    let task_by_id: BTreeMap<&str, &W6Task> = dev_tasks.iter().map(|t| (t.id.as_str(), t)).collect();
    let all_recs: Vec<W6DiscoveryRecord> =
        serde_json::from_value(val_2a["discovery"]["records"].clone())?;
    let verified_recs: Vec<&W6DiscoveryRecord> = all_recs
        .iter()
        .filter(|r| r.solved && r.verified_fenced_solution.is_some())
        .collect();

    // Freeze exact `154` unique exposed tasks deterministically BEFORE building arm_3 and arm_4!
    let exposed_n = spec.lora_consolidation.exposed_unique_coding_tasks_exact;
    if verified_recs.len() < exposed_n {
        bail!(
            "VOID_LOW_DISCOVERY_SIGNAL: {} verified discoveries < {} exposed slots",
            verified_recs.len(),
            exposed_n
        );
    }
    let fam_vec: Vec<W6Family> = verified_recs
        .iter()
        .map(|r| task_by_id[r.task_id.as_str()].family)
        .collect();
    let all_true = vec![true; verified_recs.len()];
    let exposed_idxs = select_w6_family_balanced_indices(&fam_vec, &all_true, exposed_n);
    let exposed: Vec<&W6DiscoveryRecord> = exposed_idxs.iter().map(|&i| verified_recs[i]).collect();

    // Build arm_4 within-family, within-signature seeded derangement + verify recipient HID20 fail!
    let strata: Vec<(String, String)> = exposed
        .iter()
        .map(|r| (r.family.clone(), r.sig_class.clone()))
        .collect();
    let (mut donor_idxs, singleton_strata_count) =
        build_arm4_stratum_derangement(&strata, spec.arms.arm_4_g1_shuffled_placebo.derangement_seed);

    let max_stderr = spec.system2_discovery.repair_rounds_1_to_3.max_rustc_stderr_chars;
    let mut arm4_targets: Vec<String> = Vec::with_capacity(exposed_n);
    let mut recipient_hid20_pass_count = 0usize;
    for i in 0..exposed_n {
        let rec_task = task_by_id[exposed[i].task_id.as_str()];
        let mut chosen_donor = donor_idxs[i];
        let build_spliced = |d_idx: usize| -> String {
            let d_rec = exposed[d_idx];
            let raw_code = extract_fenced_rust_block(d_rec.verified_fenced_solution.as_deref().unwrap_or(""))
                .unwrap_or_default();
            let renamed = rename_rust_fn_ident(&raw_code, &d_rec.fn_name, &rec_task.fn_name);
            format!("```rust\n{}\n```", renamed.trim())
        };
        let mut spliced = build_spliced(chosen_donor);
        if spec.arms.arm_4_g1_shuffled_placebo.require_recipient_hid20_fail
            && verify_w6_candidate(rec_task, &spliced, &cfg.rustc_bin, max_stderr).passed
        {
            // Rotate within same stratum (or same family) until recipient HID20 fails
            for alt in 0..exposed_n {
                if alt != i && strata[alt].0 == strata[i].0 {
                    let cand = build_spliced(alt);
                    if !verify_w6_candidate(rec_task, &cand, &cfg.rustc_bin, max_stderr).passed {
                        chosen_donor = alt;
                        spliced = cand;
                        break;
                    }
                }
            }
            if verify_w6_candidate(rec_task, &spliced, &cfg.rustc_bin, max_stderr).passed {
                recipient_hid20_pass_count += 1;
            }
        }
        donor_idxs[i] = chosen_donor;
        arm4_targets.push(spliced);
    }

    let arm3_identical_count = exposed
        .iter()
        .filter(|r| {
            r.verified_fenced_solution.as_deref().unwrap_or("") == r.arm3_verdict_blind_target
        })
        .count();
    let arm3_wrap_fb_count = exposed.iter().filter(|r| r.arm3_used_fence_wrap_fallback).count();

    // Load model on canonical gb10-node-3
    let engine = SwarmGpuEngine::new(BackendMode::Cuda)
        .map_err(|e| anyhow::anyhow!("SwarmGpuEngine init: {e}"))?;
    let t_load = Instant::now();
    let mut model = ResidentQwen3Encoder::load_safetensors_dir(&engine, &cfg.model_dir, None)
        .map_err(|e| anyhow::anyhow!("load Qwen3: {e}"))?;
    model
        .load_lm_head(&cfg.model_dir)
        .map_err(|e| anyhow::anyhow!("load lm_head: {e}"))?;
    let mut base_snap = model
        .snapshot_upper_weights(
            spec.lora_consolidation.layer_start,
            spec.lora_consolidation.layer_end,
        )
        .map_err(|e| anyhow::anyhow!("snapshot base: {e}"))?;
    base_snap.lm_head = None;
    let base_sha = base_snap.sha256_hex(&spec.base_model.base_rev_id);
    let load_secs = t_load.elapsed().as_secs_f64();

    // Base OOF_200 baseline
    let oof_probes = build_w3_oof_200();
    let (base_oof_vec, base_oof_secs) =
        eval_oof_200_qwen3_raw(&mut model, &oof_probes, spec.base_model.uniform_batch_size)?;
    let base_oof_solved = base_oof_vec.iter().filter(|&&b| b).count();

    // Build disjoint PCA_ANCHOR_36 basis & G0 self-distilled REPLAY_SELF_36
    let tokenizer = Qwen3Tokenizer::load(&cfg.model_dir.join("tokenizer.json"))
        .map_err(|e| anyhow::anyhow!("load tokenizer: {e}"))?;
    let chat72 = build_w4_generic_chat_72();
    let t_pca = Instant::now();
    let pca_samples: Vec<TrainingSample> = chat72[0..spec.lora_consolidation.pca_anchor_count]
        .iter()
        .filter_map(|c| {
            let p = format!(
                "<|im_start|>user\n{}<|im_end|>\n{}",
                c.user_prompt, spec.base_model.prompt_suffix_required
            );
            let tokens = tokenizer.encode_with_special(&p);
            if tokens.len() < 2 {
                None
            } else {
                let loss_mask = vec![true; tokens.len() - 1];
                Some(TrainingSample { tokens, loss_mask })
            }
        })
        .collect();
    let anchor_acts = capture_qwen3_anchor_activations(
        &mut model,
        &pca_samples,
        spec.lora_consolidation.layer_start,
        spec.lora_consolidation.layer_end,
        spec.lora_consolidation.pca_max_rows,
    )
    .map_err(|e| anyhow::anyhow!("capture PCA anchor acts: {e}"))?;
    let pca_basis: Qwen3AnchorNullspaceBasis = build_qwen3_anchor_nullspace_basis(
        &anchor_acts,
        spec.lora_consolidation.pca_max_rows,
        spec.lora_consolidation.pca_max_rows,
        spec.lora_consolidation.pca_energy_keep,
    );
    let pca_secs = t_pca.elapsed().as_secs_f64();

    let t_rep = Instant::now();
    let replay_prompts: Vec<String> = chat72[36..36 + spec.lora_consolidation.replay_self_count]
        .iter()
        .map(|c| {
            format!(
                "<|im_start|>user\n{}<|im_end|>\n{}",
                c.user_prompt, spec.base_model.prompt_suffix_required
            )
        })
        .collect();
    let replay_zeros = vec![0u64; replay_prompts.len()];
    let (replay_outs, _) = generate_uniform_b16(&mut model, &spec, &replay_prompts, 0.0, 1.0, 0, &replay_zeros)?;
    let mut replay_samples = Vec::with_capacity(replay_prompts.len());
    for (p, out) in replay_prompts.iter().zip(replay_outs.iter()) {
        let p_ids = tokenizer.encode_with_special(p);
        let pl = p_ids.len();
        let mut full = p_ids;
        full.extend_from_slice(&out.token_ids);
        full.push(spec.base_model.eos_token_ids[0]);
        if full.len() > spec.benchmark.max_train_seq_len {
            full.truncate(spec.benchmark.max_train_seq_len);
        }
        if full.len() >= 2 {
            let mut loss_mask = vec![false; full.len() - 1];
            for pos in pl.saturating_sub(1)..(full.len() - 1) {
                loss_mask[pos] = true;
            }
            replay_samples.push(TrainingSample {
                tokens: full,
                loss_mask,
            });
        }
    }
    let replay_secs = t_rep.elapsed().as_secs_f64();

    // Helper to encode 154 coding samples + 36 replay samples (asserting 0 overflow!)
    let encode_arm_samples = |targets: &[String]| -> Result<Vec<TrainingSample>> {
        let mut v = Vec::with_capacity(targets.len() + replay_samples.len());
        for (rec, tgt) in exposed.iter().zip(targets.iter()) {
            let t = task_by_id[rec.task_id.as_str()];
            let p_ids =
                tokenizer.encode_with_special(&t.build_qwen3_prompt(&spec.base_model.prompt_suffix_required));
            let pl = p_ids.len();
            let mut r_ids = tokenizer.encode_with_special(tgt);
            r_ids.push(spec.base_model.eos_token_ids[0]);
            let mut full = p_ids;
            full.extend(r_ids);
            if full.len() > spec.benchmark.max_train_seq_len {
                bail!(
                    "training sample overflow ({} > {}) on task {}",
                    full.len(),
                    spec.benchmark.max_train_seq_len,
                    t.id
                );
            }
            let mut loss_mask = vec![false; full.len() - 1];
            for pos in pl.saturating_sub(1)..(full.len() - 1) {
                loss_mask[pos] = true;
            }
            v.push(TrainingSample {
                tokens: full,
                loss_mask,
            });
        }
        v.extend(replay_samples.iter().cloned());
        Ok(v)
    };

    let arm2_targets: Vec<String> = exposed
        .iter()
        .map(|r| r.verified_fenced_solution.clone().unwrap_or_default())
        .collect();
    let arm3_targets: Vec<String> = exposed
        .iter()
        .map(|r| r.arm3_verdict_blind_target.clone())
        .collect();

    let arm2_all = encode_arm_samples(&arm2_targets)?;
    let arm3_all = encode_arm_samples(&arm3_targets)?;
    let arm4_all = encode_arm_samples(&arm4_targets)?;

    // Check pre-train target-only NLL on arm_2's 154 exposed discoveries BEFORE training!
    let arm2_coding_cached = cache_qwen3_prefix_samples(
        &mut model,
        &arm2_all[0..exposed_n],
        spec.lora_consolidation.layer_start,
    )
    .map_err(|e| anyhow::anyhow!("cache arm2 coding: {e}"))?;
    let pre_train_nll = eval_qwen3_cached_samples_nll(
        &model,
        &arm2_coding_cached,
        spec.lora_consolidation.layer_start,
        spec.lora_consolidation.layer_end,
    )
    .map_err(|e| anyhow::anyhow!("eval pre_train_nll: {e}"))?;

    let low_nll_abort = pre_train_nll < spec.system2_discovery.min_pre_train_discovery_target_only_nll_gte;
    if low_nll_abort {
        let active_gpu = base_oof_secs + pca_secs + replay_secs;
        let tot_w = load_secs + active_gpu;
        let cum_w = hdr_2a.cumulative_wave_worker_secs + tot_w;
        let receipt = W6ReceiptHeader {
            stage: "stage2b".to_string(),
            spec_sha256: spec_sha,
            knob_preset_index: cfg.knob_preset_index,
            git_commit,
            git_dirty,
            binary_sha256: binary_sha,
            model_sha256: Some(base_sha),
            tokenizer_sha256: tok_sha,
            split_pool_sha256: hash_task_pool(&dev_tasks),
            prev_receipt_sha256: Some(sha_2a),
            stage_passed: false,
            within_launch_gate: false,
            stage_active_gpu_secs: active_gpu,
            stage_total_worker_secs: tot_w,
            cumulative_wave_worker_secs: cum_w,
        };
        let report = sort_json_value(&json!({
            "format": "rwkv-clm-wave-w6-stage2b/1",
            "receipt": receipt,
            "status": "VOID_LOW_DISCOVERY_SIGNAL",
            "pre_train_discovery_target_nll": pre_train_nll,
            "stage2c_arms": Value::Null,
        }));
        if let Some(p) = cfg.out_path.parent() {
            fs::create_dir_all(p)?;
        }
        fs::write(&cfg.out_path, serde_json::to_string_pretty(&report)?)?;
        return Ok(report);
    }

    let slot_schedule = build_index_aligned_slot_schedule(
        exposed_n,
        replay_samples.len(),
        spec.lora_consolidation.coding_slots,
        spec.lora_consolidation.replay_slots,
        spec.lora_consolidation.data_order_seed,
    )?;
    let mut lora_cfg = Qwen3DeepLoraConfig::default();
    lora_cfg.layer_start = spec.lora_consolidation.layer_start;
    lora_cfg.layer_end = spec.lora_consolidation.layer_end;
    lora_cfg.rank = spec.lora_consolidation.rank;
    lora_cfg.alpha = spec.lora_consolidation.alpha;
    lora_cfg.lr = spec.lora_consolidation.lr;
    lora_cfg.min_lr = spec.lora_consolidation.min_lr;
    lora_cfg.weight_decay = spec.lora_consolidation.weight_decay;
    lora_cfg.grad_clip_norm = spec.lora_consolidation.grad_clip_norm;
    lora_cfg.grad_accum_steps = spec.lora_consolidation.grad_accum_steps;
    lora_cfg.max_steps = spec.lora_consolidation.max_steps;
    lora_cfg.seed = spec.lora_consolidation.lora_init_seed;

    fs::create_dir_all(&cfg.work_dir)?;
    let mut train_gpu_secs = 0.0f64;
    let mut merge_save_secs = 0.0f64;
    let mut arm_blobs: BTreeMap<String, (PathBuf, String, f64)> = BTreeMap::new();
    let mut arm2_post_merge_nll = 0.0f64;

    // Parity probes from DEV_SMOKE (16 full + 8 padded)
    let smoke_prompts: Vec<String> = dev_tasks
        .iter()
        .filter(|t| t.split == W6Split::DevSmoke)
        .map(|t| t.build_qwen3_prompt(&spec.base_model.prompt_suffix_required))
        .collect();
    let mut arm_parity_data: BTreeMap<String, (Vec<String>, Vec<Vec<u32>>, Vec<String>, Vec<Vec<u32>>)> =
        BTreeMap::new();

    for (arm_name, samples) in [
        ("arm_2_G1_verified", &arm2_all),
        ("arm_3_G1_verifier_ablated", &arm3_all),
        ("arm_4_G1_shuffled_placebo", &arm4_all),
    ] {
        model
            .restore_upper_weights(&base_snap)
            .map_err(|e| anyhow::anyhow!("restore base before {arm_name}: {e}"))?;
        let cached = cache_qwen3_prefix_samples(
            &mut model,
            samples,
            spec.lora_consolidation.layer_start,
        )
        .map_err(|e| anyhow::anyhow!("cache {arm_name}: {e}"))?;
        let t_tr = Instant::now();
        let (adapter, _hist) = train_qwen3_deep_lora_scheduled_rust_cuda(
            &model,
            &cached,
            &slot_schedule,
            &cached[..1],
            &lora_cfg,
        )
        .map_err(|e| anyhow::anyhow!("train {arm_name}: {e}"))?;
        train_gpu_secs += t_tr.elapsed().as_secs_f64();

        let t_m = Instant::now();
        let merge_rep = merge_qwen3_lora_into_model(
            &mut model,
            &adapter,
            Some(&pca_basis),
            spec.lora_consolidation.merge_scale,
        )
        .map_err(|e| anyhow::anyhow!("merge {arm_name}: {e}"))?;
        let frob = merge_rep.total_bf16_delta_frob;
        let mut snap = model
            .snapshot_upper_weights(
                spec.lora_consolidation.layer_start,
                spec.lora_consolidation.layer_end,
            )
            .map_err(|e| anyhow::anyhow!("snapshot {arm_name}: {e}"))?;
        snap.lm_head = None;
        let sha = snap.sha256_hex(&spec.base_model.base_rev_id);
        let blob_p = cfg.work_dir.join(format!("{arm_name}.bf16"));
        snap.save_binary_file(&blob_p, &spec.base_model.base_rev_id)
            .map_err(|e| anyhow::anyhow!("save {arm_name}: {e}"))?;
        merge_save_secs += t_m.elapsed().as_secs_f64();

        if arm_name == "arm_2_G1_verified" {
            arm2_post_merge_nll = eval_qwen3_cached_samples_nll(
                &model,
                &arm2_coding_cached,
                spec.lora_consolidation.layer_start,
                spec.lora_consolidation.layer_end,
            )
            .map_err(|e| anyhow::anyhow!("eval post_merge_nll: {e}"))?;
        }
        // Record full-vocab parent parity reference (32-token decode) for fresh-process child check
        let par_toks = spec.base_model.reload_parity_decode_tokens;
        let l16 = prefill_logits_uniform_b16(&mut model, &spec, &smoke_prompts)?;
        let l8 = prefill_logits_uniform_b16(&mut model, &spec, &smoke_prompts[0..8])?;
        let (d16, _) = generate_uniform_b16_with_cap(&mut model, &spec, &smoke_prompts, par_toks, 0.0, 1.0, 0, &vec![0u64; 16])?;
        let (d8, _) = generate_uniform_b16_with_cap(&mut model, &spec, &smoke_prompts[0..8], par_toks, 0.0, 1.0, 0, &vec![0u64; 8])?;
        arm_parity_data.insert(
            arm_name.to_string(),
            (
                l16.iter().map(|v| sha256_f32_slice(v)).collect(),
                d16.into_iter().map(|o| o.token_ids).collect(),
                l8.iter().map(|v| sha256_f32_slice(v)).collect(),
                d8.into_iter().map(|o| o.token_ids).collect(),
            ),
        );
        arm_blobs.insert(arm_name.to_string(), (blob_p, sha, frob));
    }

    drop(model);
    drop(engine);

    // Spawn fresh OS child process for `arm_2_G1_verified` 154-task install + OOF_200 retention gate!
    let (arm2_blob, arm2_sha, _) = &arm_blobs["arm_2_G1_verified"];
    let (p16_h, p16_t, p8_h, p8_t) = &arm_parity_data["arm_2_G1_verified"];
    let install_req = W6ChildEvalRequest {
        arm_name: "arm_2_install_154".to_string(),
        spec_path: cfg.spec_path.clone(),
        knob_preset_index: cfg.knob_preset_index,
        model_dir: cfg.model_dir.clone(),
        weights_blob_path: Some(arm2_blob.clone()),
        expected_weights_sha256: Some(arm2_sha.clone()),
        rustc_bin: cfg.rustc_bin.clone(),
        eval_mode: "install_154".to_string(),
        target_task_ids: exposed.iter().map(|r| r.task_id.clone()).collect(),
        parity_full_16_prompts: smoke_prompts.clone(),
        parity_full_16_logits_sha256: p16_h.clone(),
        parity_full_16_greedy_tokens: p16_t.clone(),
        parity_padded_8_prompts: smoke_prompts[0..8].to_vec(),
        parity_padded_8_logits_sha256: p8_h.clone(),
        parity_padded_8_greedy_tokens: p8_t.clone(),
        run_oof_200: true,
        out_json_path: cfg.work_dir.join("arm_2_install_154_out.json"),
    };
    let inst_res = spawn_w6_eval_child(&install_req, &cfg.work_dir)?;
    let reload_parity_ok = inst_res["parity_exact"].as_bool().unwrap_or(false);
    let inst_rate = inst_res["eval_summary"]["pass_rate"].as_f64().unwrap_or(0.0);
    let inst_gpu_secs = inst_res["active_gpu_secs"].as_f64().unwrap_or(0.0);
    let inst_worker_secs = inst_res["total_worker_secs"].as_f64().unwrap_or(0.0);
    let arm2_oof_vec: Vec<bool> = serde_json::from_value(inst_res["oof_200_passed"].clone())?;
    let oof_gross_losses = base_oof_vec
        .iter()
        .zip(arm2_oof_vec.iter())
        .filter(|&(&b, &a)| b && !a)
        .count();
    let arm2_oof_solved = arm2_oof_vec.iter().filter(|&&b| b).count();
    let oof_net_delta = (arm2_oof_solved as i64) - (base_oof_solved as i64);

    let nll_drop_frac = (pre_train_nll - arm2_post_merge_nll) / pre_train_nll.max(1e-9);
    let merge_ok = nll_drop_frac >= spec.gates.min_post_merge_target_nll_drop_frac_gte
        && inst_rate >= spec.gates.min_post_merge_exposed_154_install_rate_gte;
    let retention_ok = base_oof_solved >= spec.gates.oof_200_min_base_solved_gte
        && oof_gross_losses <= spec.gates.oof_200_max_gross_losses_lte
        && oof_net_delta >= spec.gates.oof_200_min_net_delta_gte;

    let stage_active_gpu = base_oof_secs + pca_secs + replay_secs + train_gpu_secs + inst_gpu_secs;
    let stage_total_worker =
        load_secs + base_oof_secs + pca_secs + replay_secs + train_gpu_secs + merge_save_secs + inst_worker_secs;
    let cum_worker = hdr_2a.cumulative_wave_worker_secs + stage_total_worker;

    // Pre-Stage 2c dynamic launch gate!
    let secs_per_gen = (inst_res["eval_gpu_secs"].as_f64().unwrap_or(177.0) / (exposed_n as f64)).max(0.2);
    let eval_n = spec.benchmark.splits.eval_fresh_total as f64;
    let proj_2c = 4.0 * eval_n * secs_per_gen + 34.0 + 4.0 * load_secs;
    let launch_est = cum_worker + spec.budgets.launch_gate_safety_factor * proj_2c;
    let within_launch_gate = launch_est <= spec.budgets.wave_cumulative_dev_worker_cap_secs_lte;

    let stage_passed = reload_parity_ok && merge_ok && retention_ok && within_launch_gate;
    let status_str = if stage_passed {
        "PASS"
    } else if !within_launch_gate {
        "VOID_BUDGET_EXCEEDED"
    } else if !reload_parity_ok || base_oof_solved < spec.gates.oof_200_min_base_solved_gte {
        "VOID_HARNESS_DEFECT"
    } else if !merge_ok {
        "FAIL_CLOSE_MERGE_COLLAPSE"
    } else {
        "FAIL_CLOSE_RETENTION"
    };

    let receipt = W6ReceiptHeader {
        stage: "stage2b".to_string(),
        spec_sha256: spec_sha,
        knob_preset_index: cfg.knob_preset_index,
        git_commit,
        git_dirty,
        binary_sha256: binary_sha,
        model_sha256: Some(base_sha),
        tokenizer_sha256: tok_sha,
        split_pool_sha256: hash_task_pool(&dev_tasks),
        prev_receipt_sha256: Some(sha_2a),
        stage_passed,
        within_launch_gate,
        stage_active_gpu_secs: stage_active_gpu,
        stage_total_worker_secs: stage_total_worker,
        cumulative_wave_worker_secs: cum_worker,
    };

    let mut blobs_json = BTreeMap::new();
    for (k, (bp, sha, frob)) in &arm_blobs {
        let (p16h, p16t, p8h, p8t) = &arm_parity_data[k];
        blobs_json.insert(
            k.clone(),
            json!({
                "blob_path": bp.display().to_string(),
                "weights_sha256": sha,
                "merge_delta_frob": frob,
                "parity_full_16_logits_sha256": p16h,
                "parity_full_16_greedy_tokens": p16t,
                "parity_padded_8_logits_sha256": p8h,
                "parity_padded_8_greedy_tokens": p8t,
            }),
        );
    }

    let report = sort_json_value(&json!({
        "format": "rwkv-clm-wave-w6-stage2b/1",
        "receipt": receipt,
        "status": status_str,
        "exposed_154_task_ids": exposed.iter().map(|r| r.task_id.clone()).collect::<Vec<_>>(),
        "exposed_154_solutions": arm2_targets,
        "arm3_meta": {
            "identical_target_frac_vs_arm2": (arm3_identical_count as f64) / (exposed_n as f64),
            "fence_wrapped_fallback_count": arm3_wrap_fb_count,
        },
        "arm4_meta": {
            "singleton_strata_count": singleton_strata_count,
            "recipient_hid20_pass_count": recipient_hid20_pass_count,
        },
        "install_and_retention": {
            "pre_train_discovery_target_nll": pre_train_nll,
            "post_merge_target_nll": arm2_post_merge_nll,
            "post_merge_nll_drop_frac": nll_drop_frac,
            "post_merge_exposed_154_install_rate": inst_rate,
            "reload_parity_exact": reload_parity_ok,
            "base_oof_200_solved": base_oof_solved,
            "arm2_oof_200_solved": arm2_oof_solved,
            "oof_200_gross_losses": oof_gross_losses,
            "oof_200_net_delta": oof_net_delta,
            "merge_ok": merge_ok,
            "retention_ok": retention_ok,
        },
        "arm_blobs": blobs_json,
        "smoke_parity_prompts": smoke_prompts,
        "pre_stage2c_launch_gate": {
            "projected_2c_worker_secs": proj_2c,
            "safety_adjusted_total_worker_secs": launch_est,
            "within_launch_gate": within_launch_gate,
        },
        "stage2c_arms": Value::Null,
    }));

    if let Some(p) = cfg.out_path.parent() {
        fs::create_dir_all(p)?;
    }
    fs::write(&cfg.out_path, serde_json::to_string_pretty(&report)?)?;
    eprintln!(
        "[wave-w6-stage2b] status={} | nll={:.3}->{:.3} ({:.1}% drop) inst={:.1}% oof={}/200 (gross={}, net={}) cum={:.1}s proj2c_tot={:.1}s",
        status_str,
        pre_train_nll,
        arm2_post_merge_nll,
        nll_drop_frac * 100.0,
        inst_rate * 100.0,
        arm2_oof_solved,
        oof_gross_losses,
        oof_net_delta,
        cum_worker,
        launch_est
    );
    Ok(report)
}

// ---------------------------------------------------------------------------
// Stage 2c: Sealed Single-Use EVAL_FRESH (400) on Canonical `gb10-node-3`
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct WaveW6Stage2cConfig {
    pub enable_experiment: bool,
    pub spec_path: PathBuf,
    pub knob_preset_index: usize,
    pub stage1a_eval_receipt: PathBuf,
    pub stage2b_receipt: PathBuf,
    pub model_dir: PathBuf,
    pub rustc_bin: String,
    pub work_dir: PathBuf,
    pub out_path: PathBuf,
    pub allow_dirty_git: bool,
}

#[cfg(not(feature = "cuda"))]
pub fn run_wave_w6_stage2c(_cfg: &WaveW6Stage2cConfig) -> Result<Value> {
    bail!("wave-w6-stage2c requires --features cuda")
}

#[cfg(feature = "cuda")]
pub fn run_wave_w6_stage2c(cfg: &WaveW6Stage2cConfig) -> Result<Value> {
    if !cfg.enable_experiment {
        bail!("Wave W6 is default-off: pass --enable-experiment");
    }
    let (spec, spec_sha) = W6Spec::load(&cfg.spec_path)?;
    let (git_commit, git_dirty) = current_git_state();
    let binary_sha = current_binary_sha256();
    let tok_sha = sha256_file_hex(&cfg.model_dir.join("tokenizer.json")).unwrap_or_default();

    let (_hdr_1ae, _sha_1ae, val_1ae) = verify_prereq_receipt(
        &cfg.stage1a_eval_receipt,
        "stage1a-eval",
        &spec_sha,
        cfg.knob_preset_index,
        Some(&binary_sha),
        !cfg.allow_dirty_git,
    )?;
    let (hdr_2b, sha_2b, val_2b) = verify_prereq_receipt(
        &cfg.stage2b_receipt,
        "stage2b",
        &spec_sha,
        cfg.knob_preset_index,
        Some(&binary_sha),
        !cfg.allow_dirty_git,
    )?;

    let eval_tasks = build_w6_eval_fresh_split(&spec, cfg.knob_preset_index)?;
    let eval_pool_sha = hash_task_pool(&eval_tasks);
    let smoke_prompts: Vec<String> = serde_json::from_value(val_2b["smoke_parity_prompts"].clone())?;

    // Run 4 fresh OS processes on canonical host `gb10-node-3` in identical batch-16 order
    let mut arm_outs: BTreeMap<String, Value> = BTreeMap::new();
    let mut stage2c_active_gpu = 0.0f64;
    let mut stage2c_total_worker = 0.0f64;

    for arm_name in [
        "arm_1_G0_base",
        "arm_2_G1_verified",
        "arm_3_G1_verifier_ablated",
        "arm_4_G1_shuffled_placebo",
    ] {
        let (blob_opt, sha_opt, p16h, p16t, p8h, p8t) = if arm_name == "arm_1_G0_base" {
            (None, None, Vec::new(), Vec::new(), Vec::new(), Vec::new())
        } else {
            let b = &val_2b["arm_blobs"][arm_name];
            (
                Some(PathBuf::from(b["blob_path"].as_str().unwrap_or_default())),
                b["weights_sha256"].as_str().map(String::from),
                serde_json::from_value(b["parity_full_16_logits_sha256"].clone())?,
                serde_json::from_value(b["parity_full_16_greedy_tokens"].clone())?,
                serde_json::from_value(b["parity_padded_8_logits_sha256"].clone())?,
                serde_json::from_value(b["parity_padded_8_greedy_tokens"].clone())?,
            )
        };
        let req = W6ChildEvalRequest {
            arm_name: arm_name.to_string(),
            spec_path: cfg.spec_path.clone(),
            knob_preset_index: cfg.knob_preset_index,
            model_dir: cfg.model_dir.clone(),
            weights_blob_path: blob_opt,
            expected_weights_sha256: sha_opt,
            rustc_bin: cfg.rustc_bin.clone(),
            eval_mode: "eval_fresh_400".to_string(),
            target_task_ids: Vec::new(),
            parity_full_16_prompts: if p16h.is_empty() { Vec::new() } else { smoke_prompts.clone() },
            parity_full_16_logits_sha256: p16h,
            parity_full_16_greedy_tokens: p16t,
            parity_padded_8_prompts: if p8h.is_empty() { Vec::new() } else { smoke_prompts[0..8].to_vec() },
            parity_padded_8_logits_sha256: p8h,
            parity_padded_8_greedy_tokens: p8t,
            run_oof_200: true,
            out_json_path: cfg.work_dir.join(format!("stage2c_{arm_name}.json")),
        };
        let res = spawn_w6_eval_child(&req, &cfg.work_dir)?;
        stage2c_active_gpu += res["active_gpu_secs"].as_f64().unwrap_or(0.0);
        stage2c_total_worker += res["total_worker_secs"].as_f64().unwrap_or(0.0);
        arm_outs.insert(arm_name.to_string(), res);
    }

    let cum_worker = hdr_2b.cumulative_wave_worker_secs + stage2c_total_worker;

    let parse_summary = |name: &str| -> Result<W6BatchEvalSummary> {
        Ok(serde_json::from_value(arm_outs[name]["eval_summary"].clone())?)
    };
    let s1 = parse_summary("arm_1_G0_base")?;
    let s2 = parse_summary("arm_2_G1_verified")?;
    let s3 = parse_summary("arm_3_G1_verifier_ablated")?;
    let s4 = parse_summary("arm_4_G1_shuffled_placebo")?;

    let p1: Vec<bool> = s1.rows.iter().map(|r| r.passed).collect();
    let p2: Vec<bool> = s2.rows.iter().map(|r| r.passed).collect();
    let p3: Vec<bool> = s3.rows.iter().map(|r| r.passed).collect();
    let p4: Vec<bool> = s4.rows.iter().map(|r| r.passed).collect();

    let st_2v1 = compute_w6_paired_stats(&p2, &p1);
    let st_2v3 = compute_w6_paired_stats(&p2, &p3);
    let st_2v4 = compute_w6_paired_stats(&p2, &p4);
    let st_3v1 = compute_w6_paired_stats(&p3, &p1);
    let st_4v1 = compute_w6_paired_stats(&p4, &p1);

    // 96-cell family x knob sign-flip permutation test
    let mut cell_nets_map: BTreeMap<String, i64> = BTreeMap::new();
    for (i, t) in eval_tasks.iter().enumerate() {
        let d = i64::from(p2[i]) - i64::from(p1[i]);
        *cell_nets_map.entry(t.cell_key()).or_insert(0) += d;
    }
    let cell_nets: Vec<i64> = cell_nets_map.values().copied().collect();
    let cell_perm_p1 = cell_sign_flip_permutation_p1(
        &cell_nets,
        spec.gates.eval_cell_permutation_iters,
        spec.gates.eval_cell_permutation_seed,
    );

    // Family breadth + LOFO
    let fams: Vec<W6Family> = eval_tasks.iter().map(|t| t.family).collect();
    let breadth = compute_w6_family_breadth(&fams, &p2, &p1);

    // Matched vs OOD held-out knob slice
    let mut matched_g0 = 0usize;
    let mut matched_tot = 0usize;
    let mut ood_g0 = 0usize;
    let mut ood_net = 0i64;
    for (i, t) in eval_tasks.iter().enumerate() {
        if t.split == W6Split::EvalMatched {
            matched_tot += 1;
            if p1[i] {
                matched_g0 += 1;
            }
        } else {
            if p1[i] {
                ood_g0 += 1;
            }
            ood_net += i64::from(p2[i]) - i64::from(p1[i]);
        }
    }
    let eval_matched_g0_rate = (matched_g0 as f64) / (matched_tot.max(1) as f64);

    // Unsolved-by-all-kills subset net gain (using Stage 1a-EVAL kill report + live arm_0c_live)
    let solved_by_any_1ae: Vec<bool> =
        serde_json::from_value(val_1ae["kill_controls"]["solved_by_any_kill"].clone())?;
    let mut unsolved_by_kills_net = 0i64;
    for i in 0..eval_tasks.len() {
        if !solved_by_any_1ae.get(i).copied().unwrap_or(false) {
            unsolved_by_kills_net += i64::from(p2[i]) - i64::from(p1[i]);
        }
    }

    // Clean-arm_1 subset (arm_1 fenced & non-length-stopped) one-sided McNemar p1
    let mut clean_p2 = Vec::new();
    let mut clean_p1 = Vec::new();
    for i in 0..eval_tasks.len() {
        if s1.rows[i].has_fenced_rust_block && !s1.rows[i].length_stopped {
            clean_p2.push(p2[i]);
            clean_p1.push(p1[i]);
        }
    }
    let st_clean_2v1 = compute_w6_paired_stats(&clean_p2, &clean_p1);

    // 3-state transition matrix (descriptive)
    let c1: Vec<&str> = s1.rows.iter().map(|r| r.error_code.as_str()).collect();
    let c2: Vec<&str> = s2.rows.iter().map(|r| r.error_code.as_str()).collect();
    let trans_2v1 = compute_three_state_transition_matrix(&c2, &c1);

    // OOF_200 retention on fresh-reloaded Stage 2c arms
    let oof1: Vec<bool> = serde_json::from_value(arm_outs["arm_1_G0_base"]["oof_200_passed"].clone())?;
    let oof2: Vec<bool> = serde_json::from_value(arm_outs["arm_2_G1_verified"]["oof_200_passed"].clone())?;
    let oof1_solved = oof1.iter().filter(|&&b| b).count();
    let oof2_solved = oof2.iter().filter(|&&b| b).count();
    let oof2_gross = oof1.iter().zip(oof2.iter()).filter(|&(&b, &a)| b && !a).count();
    let oof2_net = (oof2_solved as i64) - (oof1_solved as i64);

    let all_reloads_exact = arm_outs
        .values()
        .all(|v| v["parity_exact"].as_bool().unwrap_or(false));

    let v_inputs = W6VerdictInputs {
        stage1b_active_gpu_secs: 0.0,
        stage1b_total_worker_secs: 0.0,
        stage1c_attempt_active_gpu_secs: 0.0,
        stage1c_cum_worker_secs: 0.0,
        actual_cumulative_wave_worker_secs: cum_worker,
        pre_launch_spent_worker_secs: 0.0,
        pre_launch_projected_remaining_worker_secs: 0.0,
        pre_launch_checked: false,
        prereq_receipt_valid: true,
        hygiene_passed: true,
        positive_control_pass_rate: 1.0,
        mutant_hidden_fail_rate: 1.0,
        red_team_exact_code_rate: 1.0,
        arm_1_oof_200_solved: oof1_solved,
        pre_burn_or_arm1_forbidden_think_tokens: s1.forbidden_think_token_count,
        pre_burn_or_arm1_length_stopped_failed: s1.length_stopped_rate > spec.gates.max_length_stopped_rate_lte,
        distinctness_passed: true,
        reload_parity_passed: all_reloads_exact,
        max_kill_control_overall_rate: val_1ae["kill_controls"]["max_overall_rate"].as_f64().unwrap_or(0.0),
        max_kill_control_single_family_rate: val_1ae["kill_controls"]["max_single_family_rate"]
            .as_f64()
            .unwrap_or(0.0),
        is_final_calib_attempt: false,
        calib_g0_solves: None,
        dev_train_g0_rate: None,
        eval_matched_g0_rate: Some(eval_matched_g0_rate),
        calib_recovery_rate: None,
        calib_recovery_cp95_lo: None,
        calib_projected_dev_discoveries: None,
        dev_train_unique_verified_discoveries: None,
        dev_train_verified_families: None,
        pre_train_discovery_target_nll: val_2b["install_and_retention"]["pre_train_discovery_target_nll"].as_f64(),
        stage2b_ran: true,
        post_merge_target_nll_drop_frac: val_2b["install_and_retention"]["post_merge_nll_drop_frac"].as_f64(),
        post_merge_exposed_154_install_rate: val_2b["install_and_retention"]["post_merge_exposed_154_install_rate"]
            .as_f64(),
        arm_2_oof_200_gross_losses: Some(oof2_gross),
        arm_2_oof_200_net_delta: Some(oof2_net),
        stage2c_ran: true,
        arm2_vs_arm1_net_gain: st_2v1.net_diff,
        arm2_vs_arm1_newcombe_ci95_hi_tasks: st_2v1.newcombe_ci95_hi_tasks,
        arm2_vs_arm1_unsolved_by_all_kills_net: unsolved_by_kills_net,
        arm2_vs_arm1_mcnemar_p2: st_2v1.mcnemar_p2,
        arm2_vs_arm1_mcnemar_p1: st_2v1.mcnemar_p1,
        arm2_vs_arm1_cp95_win_lo: st_2v1.cp95_conditional_win_lo,
        arm2_vs_arm1_cell_perm_p1: cell_perm_p1,
        arm2_vs_arm1_clean_subset_mcnemar_p1: st_clean_2v1.mcnemar_p1,
        eval_positive_families: breadth.positive_families,
        eval_negative_families: breadth.negative_families,
        eval_lofo_all_positive: breadth.lofo_all_positive,
        eval_heldout_knobs_g0_solved: ood_g0,
        eval_heldout_knobs_net: ood_net,
        arm2_vs_arm3_net_gain: st_2v3.net_diff,
        arm2_vs_arm3_newcombe_ci95_hi_tasks: st_2v3.newcombe_ci95_hi_tasks,
        arm2_vs_arm3_mcnemar_p1: st_2v3.mcnemar_p1,
        arm2_vs_arm4_net_gain: st_2v4.net_diff,
        arm2_vs_arm4_newcombe_ci95_hi_tasks: st_2v4.newcombe_ci95_hi_tasks,
        arm2_vs_arm4_mcnemar_p1: st_2v4.mcnemar_p1,
    };

    let verdict = evaluate_w6_verdict(&spec, &v_inputs);
    let receipt = W6ReceiptHeader {
        stage: "stage2c".to_string(),
        spec_sha256: spec_sha,
        knob_preset_index: cfg.knob_preset_index,
        git_commit,
        git_dirty,
        binary_sha256: binary_sha,
        model_sha256: hdr_2b.model_sha256,
        tokenizer_sha256: tok_sha,
        split_pool_sha256: eval_pool_sha,
        prev_receipt_sha256: Some(sha_2b),
        stage_passed: verdict == "ADVANCE_TO_SPRINT23_G2",
        within_launch_gate: cum_worker <= spec.budgets.wave_cumulative_dev_worker_cap_secs_lte,
        stage_active_gpu_secs: stage2c_active_gpu,
        stage_total_worker_secs: stage2c_total_worker,
        cumulative_wave_worker_secs: cum_worker,
    };

    let report = sort_json_value(&json!({
        "format": "rwkv-clm-wave-w6-stage2c/1",
        "receipt": receipt,
        "verdict": verdict,
        "verdict_inputs": v_inputs,
        "paired_comparisons": {
            "arm2_vs_arm1": st_2v1,
            "arm2_vs_arm3": st_2v3,
            "arm2_vs_arm4": st_2v4,
            "arm3_vs_arm1": st_3v1,
            "arm4_vs_arm1": st_4v1,
            "clean_arm1_subset_arm2_vs_arm1": st_clean_2v1,
        },
        "cell_permutation": {
            "cells_count": cell_nets.len(),
            "p1": cell_perm_p1,
        },
        "family_breadth": breadth,
        "three_state_transition_arm2_vs_arm1": trans_2v1,
        "ood_heldout_knobs": {
            "g0_solved": ood_g0,
            "net_gain": ood_net,
        },
        "unsolved_by_all_kills_net_gain": unsolved_by_kills_net,
        "oof_200_retention": {
            "arm1_solved": oof1_solved,
            "arm2_solved": oof2_solved,
            "arm2_gross_losses": oof2_gross,
            "arm2_net_delta": oof2_net,
        },
        "arms": arm_outs,
    }));

    if let Some(p) = cfg.out_path.parent() {
        fs::create_dir_all(p)?;
    }
    fs::write(&cfg.out_path, serde_json::to_string_pretty(&report)?)?;
    eprintln!(
        "[wave-w6-stage2c] VERDICT={} | arm1={}/400 arm2={}/400 arm3={}/400 arm4={}/400 | net={:+} p2={:.4} p_cell={:.4} oof2={}/200 (gross={}) cum={:.1}s",
        verdict,
        s1.solved,
        s2.solved,
        s3.solved,
        s4.solved,
        st_2v1.net_diff,
        st_2v1.mcnemar_p2,
        cell_perm_p1,
        oof2_solved,
        oof2_gross,
        cum_worker
    );
    Ok(report)
}

// ---------------------------------------------------------------------------
// Comprehensive CPU Unit Tests (All 13 Verdicts + Stats + Arm3/Arm4 + Raw IDs)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::w6_ladder::DEFAULT_W6_SPEC_PATH;

    fn load_repo_spec() -> W6Spec {
        let p = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join(DEFAULT_W6_SPEC_PATH);
        let (spec, _) = W6Spec::load(&p).expect("load Rev 3 W6 spec");
        spec
    }

    fn passing_verdict_inputs() -> W6VerdictInputs {
        W6VerdictInputs {
            stage1b_active_gpu_secs: 70.0,
            stage1b_total_worker_secs: 250.0,
            stage1c_attempt_active_gpu_secs: 180.0,
            stage1c_cum_worker_secs: 260.0,
            actual_cumulative_wave_worker_secs: 5800.0,
            pre_launch_spent_worker_secs: 525.0,
            pre_launch_projected_remaining_worker_secs: 5055.0,
            pre_launch_checked: true,
            prereq_receipt_valid: true,
            hygiene_passed: true,
            positive_control_pass_rate: 1.0,
            mutant_hidden_fail_rate: 1.0,
            red_team_exact_code_rate: 1.0,
            arm_1_oof_200_solved: 179,
            pre_burn_or_arm1_forbidden_think_tokens: 0,
            pre_burn_or_arm1_length_stopped_failed: false,
            distinctness_passed: true,
            reload_parity_passed: true,
            max_kill_control_overall_rate: 0.12,
            max_kill_control_single_family_rate: 0.20,
            is_final_calib_attempt: true,
            calib_g0_solves: Some(26),
            dev_train_g0_rate: Some(0.40),
            eval_matched_g0_rate: Some(0.41),
            calib_recovery_rate: Some(0.65),
            calib_recovery_cp95_lo: Some(0.48),
            calib_projected_dev_discoveries: Some(210),
            dev_train_unique_verified_discoveries: Some(195),
            dev_train_verified_families: Some(8),
            pre_train_discovery_target_nll: Some(0.22),
            stage2b_ran: true,
            post_merge_target_nll_drop_frac: Some(0.45),
            post_merge_exposed_154_install_rate: Some(0.82),
            arm_2_oof_200_gross_losses: Some(2),
            arm_2_oof_200_net_delta: Some(0),
            stage2c_ran: true,
            arm2_vs_arm1_net_gain: 22,
            arm2_vs_arm1_newcombe_ci95_hi_tasks: 34.0,
            arm2_vs_arm1_unsolved_by_all_kills_net: 18,
            arm2_vs_arm1_mcnemar_p2: 0.0012,
            arm2_vs_arm1_mcnemar_p1: 0.0006,
            arm2_vs_arm1_cp95_win_lo: 0.61,
            arm2_vs_arm1_cell_perm_p1: 0.002,
            arm2_vs_arm1_clean_subset_mcnemar_p1: 0.001,
            eval_positive_families: 7,
            eval_negative_families: 0,
            eval_lofo_all_positive: true,
            eval_heldout_knobs_g0_solved: 22,
            eval_heldout_knobs_net: 4,
            arm2_vs_arm3_net_gain: 14,
            arm2_vs_arm3_newcombe_ci95_hi_tasks: 24.0,
            arm2_vs_arm3_mcnemar_p1: 0.008,
            arm2_vs_arm4_net_gain: 18,
            arm2_vs_arm4_newcombe_ci95_hi_tasks: 28.0,
            arm2_vs_arm4_mcnemar_p1: 0.002,
        }
    }

    #[test]
    fn test_w6_all_13_verdicts_total_and_mutually_exclusive() {
        let spec = load_repo_spec();
        let base = passing_verdict_inputs();
        assert_eq!(evaluate_w6_verdict(&spec, &base), "ADVANCE_TO_SPRINT23_G2");

        // 1. VOID_BUDGET_EXCEEDED
        let mut v = base.clone();
        v.stage1b_active_gpu_secs = 91.0;
        assert_eq!(evaluate_w6_verdict(&spec, &v), "VOID_BUDGET_EXCEEDED");

        // 2. VOID_PREREQ_RECEIPT_INVALID
        let mut v = base.clone();
        v.prereq_receipt_valid = false;
        assert_eq!(evaluate_w6_verdict(&spec, &v), "VOID_PREREQ_RECEIPT_INVALID");

        // 3. VOID_HARNESS_DEFECT (including arm_1 OOF < 150 and raw think tokens)
        let mut v = base.clone();
        v.arm_1_oof_200_solved = 149;
        assert_eq!(evaluate_w6_verdict(&spec, &v), "VOID_HARNESS_DEFECT");
        let mut v = base.clone();
        v.pre_burn_or_arm1_forbidden_think_tokens = 1;
        assert_eq!(evaluate_w6_verdict(&spec, &v), "VOID_HARNESS_DEFECT");

        // 4. VOID_RULE_SOLVABLE
        let mut v = base.clone();
        v.max_kill_control_single_family_rate = 0.36;
        assert_eq!(evaluate_w6_verdict(&spec, &v), "VOID_RULE_SOLVABLE");

        // 5. VOID_DEV_BAND
        let mut v = base.clone();
        v.calib_g0_solves = Some(15);
        assert_eq!(evaluate_w6_verdict(&spec, &v), "VOID_DEV_BAND");

        // 6. VOID_LOW_DISCOVERY_SIGNAL
        let mut v = base.clone();
        v.dev_train_unique_verified_discoveries =
            Some(spec.system2_discovery.min_verified_discoveries_total_gte - 1);
        assert_eq!(evaluate_w6_verdict(&spec, &v), "VOID_LOW_DISCOVERY_SIGNAL");

        // 7. FAIL_CLOSE_MERGE_COLLAPSE
        let mut v = base.clone();
        v.post_merge_exposed_154_install_rate = Some(0.55);
        assert_eq!(evaluate_w6_verdict(&spec, &v), "FAIL_CLOSE_MERGE_COLLAPSE");

        // 8. FAIL_CLOSE_RETENTION (net < 0 fails zero-regression gate)
        let mut v = base.clone();
        v.arm_2_oof_200_net_delta = Some(-1);
        assert_eq!(evaluate_w6_verdict(&spec, &v), "FAIL_CLOSE_RETENTION");

        // 9. FAIL_CLOSE_NO_FIRST_ORDER_LIFT
        let mut v = base.clone();
        v.arm2_vs_arm1_newcombe_ci95_hi_tasks = 9.5;
        assert_eq!(evaluate_w6_verdict(&spec, &v), "FAIL_CLOSE_NO_FIRST_ORDER_LIFT");

        // 10. FAIL_CLOSE_VERIFIER_ABLATION
        let mut v = base.clone();
        v.arm2_vs_arm3_net_gain = 0;
        assert_eq!(evaluate_w6_verdict(&spec, &v), "FAIL_CLOSE_VERIFIER_ABLATION");

        // 11. FAIL_CLOSE_SHUFFLED_PLACEBO
        let mut v = base.clone();
        v.arm2_vs_arm4_net_gain = -2;
        assert_eq!(evaluate_w6_verdict(&spec, &v), "FAIL_CLOSE_SHUFFLED_PLACEBO");

        // 12. INCONCLUSIVE_UNDERPOWERED (reachable & not shadowed!)
        let mut v = base.clone();
        v.arm2_vs_arm1_net_gain = 8;
        v.arm2_vs_arm1_newcombe_ci95_hi_tasks = 19.0;
        assert_eq!(evaluate_w6_verdict(&spec, &v), "INCONCLUSIVE_UNDERPOWERED");
    }

    #[test]
    fn test_w6_stats_newcombe_and_cell_perm_and_arm3_arm4() {
        // 28 wins, 8 losses out of 400 -> p2 ~ 0.001193, Newcombe lo > 0
        let mut a = vec![false; 400];
        let mut b = vec![false; 400];
        for i in 0..152 {
            a[i] = true;
            b[i] = true;
        }
        for i in 152..180 {
            a[i] = true;
        }
        for i in 180..188 {
            b[i] = true;
        }
        let s = compute_w6_paired_stats(&a, &b);
        assert_eq!(s.net_diff, 20);
        assert!((s.mcnemar_p2 - 0.001193).abs() < 1e-4);
        assert!(s.newcombe_ci95_lo_tasks > 0.0);
        assert!(s.newcombe_ci95_hi_tasks > 20.0);

        // Cell permutation p1 on strong positive cells
        let cells = vec![1i64; 24];
        assert!(cell_sign_flip_permutation_p1(&cells, 2000, 42) < 0.001);

        // Raw token-ID audit catches 151667 / 151668 even without decode
        let (f_cnt, u_cnt) = audit_raw_token_ids(&[10, 151667, 20, 151668, 151645], &[151667, 151668], 151643, &[151645, 151643]);
        assert_eq!(f_cnt, 2);
        assert_eq!(u_cnt, 2);

        // Arm 3 syntactic wrap fallback
        let (t1, fb1) = canonicalize_arm3_verdict_blind_target("```rust\npub fn x() {}\n```");
        assert!(!fb1 && t1.contains("pub fn x()"));
        let (t2, fb2) = canonicalize_arm3_verdict_blind_target("pub fn x() {}");
        assert!(fb2 && t2.starts_with("```rust\n") && t2.ends_with("\n```"));

        // Arm 4 within-stratum derangement: 0 fixed points, preserves family & sig
        let strata = vec![
            ("F01".into(), "A".into()),
            ("F01".into(), "A".into()),
            ("F01".into(), "A".into()),
            ("F02".into(), "B".into()),
            ("F02".into(), "B".into()),
        ];
        let (donors, singletons) = build_arm4_stratum_derangement(&strata, 202612023);
        assert_eq!(singletons, 0);
        for i in 0..strata.len() {
            assert_ne!(donors[i], i);
            assert_eq!(strata[donors[i]], strata[i]);
        }
    }
}
