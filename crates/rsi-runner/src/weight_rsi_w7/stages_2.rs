#![forbid(unsafe_code)]

//! Sprint 23 Flagship Wave `W7` (`RustCore-8 v3 x12`, `docs/prereg/sprint23_wave_w7_rustcore8_spec.json`, Rev 5):
//! Stage 2a sharded discovery, Stage 2a deterministic merge, Stage 2b canonical 3-arm LoRA
//! consolidation + pre-EVAL install/retention gate, strictly post-2b Stage 1a-EVAL hygiene &
//! kill-controls audit, fresh-OS-process child reload evaluator (`parity_only` | `install_40` |
//! `eval_fresh_256`), and Stage 2c sealed single-use 4-arm `EVAL_FRESH (256)` evaluation.
//!
//! Self-contained module depending only on `super::*`, `crate::w7_rustcore::*`,
//! `crate::w6_ladder::*`, `crate::weight_rsi_w6::*`, `crate::weight_pilot_w5::*`,
//! `crate::pnull_oof_stress_w3::*`, `crate::pnull_seq_pca_w4::*`, and `swarm_cuda` (under `cuda`).

use super::{
    W7DiscoveryRecord, W7ReceiptHeader, W7Spec, W7Stage2aShardReport, W7Stage2bManifest,
    W7TaskEvalRow, W7VerdictInputs, binary_sha256_hex, build_w7_calib_64, build_w7_dev_smoke,
    build_w7_dev_train, build_w7_eval_fresh, evaluate_w7_dual_verdict, git_head_and_clean,
    hash_w7_task_pool, run_w7_hygiene_audit, run_w7_kill_controls, sha256_file_hex,
    verify_prereq_receipt_header,
};
use crate::backend::sort_json_value;
use crate::w6_ladder::spec::W6Family;
use crate::w7_rustcore::W7Task;
use anyhow::{Context, Result, bail};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[cfg(feature = "cuda")]
use super::{W7ArmBlobManifest, W7ChildEvalRequest, find_arm4_bipartite_matching};
#[cfg(feature = "cuda")]
use crate::pnull_oof_stress_w3::build_w3_oof_200;
#[cfg(feature = "cuda")]
use crate::pnull_seq_pca_w4::build_w4_generic_chat_72;
#[cfg(feature = "cuda")]
use crate::w5_tasks::extract_fenced_rust_block;
#[cfg(feature = "cuda")]
use crate::w6_ladder::stats::{
    cell_sign_flip_permutation_p1, compute_three_state_transition_matrix,
    compute_w6_family_breadth, compute_w6_paired_stats,
};
#[cfg(feature = "cuda")]
use crate::w6_ladder::verifier::rename_rust_fn_ident;
#[cfg(feature = "cuda")]
use crate::w7_rustcore::probe::{build_w7_repair_prompt, normalize_rust};
#[cfg(feature = "cuda")]
use crate::w7_rustcore::{W7VerifyOutcome, verify_w7_candidate};
#[cfg(feature = "cuda")]
use crate::weight_pilot_w5::eval_oof_200_qwen3_raw;
#[cfg(feature = "cuda")]
use crate::weight_rsi_w6::{
    audit_raw_token_ids, canonicalize_arm3_verdict_blind_target, select_w6_family_balanced_indices,
};
#[cfg(feature = "cuda")]
use rayon::prelude::*;
#[cfg(feature = "cuda")]
use serde::{Deserialize, Serialize};
#[cfg(feature = "cuda")]
use sha2::{Digest, Sha256};
#[cfg(feature = "cuda")]
use std::process::Command;
#[cfg(feature = "cuda")]
use swarm_cuda::deep_qwen3_engine::{
    Qwen3AnchorNullspaceBasis, Qwen3DeepLoraConfig, build_qwen3_anchor_nullspace_basis,
    cache_qwen3_prefix_samples, capture_qwen3_anchor_activations, eval_qwen3_cached_samples_nll,
    eval_qwen3_lora_cached_nll, merge_qwen3_lora_into_model,
    train_qwen3_deep_lora_scheduled_rust_cuda,
};
#[cfg(feature = "cuda")]
use swarm_cuda::deep_weight_engine::TrainingSample;
#[cfg(feature = "cuda")]
use swarm_cuda::{
    BackendMode, Qwen3BatchGenOutput, Qwen3StopReason, Qwen3Tokenizer, Qwen3UpperWeightsSnapshot,
    ResidentQwen3Encoder, SwarmGpuEngine,
};

#[cfg(feature = "cuda")]
const DUMMY_PAD_PROMPT: &str =
    "<|im_start|>user\n1+1=<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

const TRAINED_ARM_NAMES: [&str; 3] = [
    "arm_2_G1_verified",
    "arm_3_G1_system2_ablated",
    "arm_4_G1_shuffled_placebo",
];

// ===========================================================================
// Shared Batch Summary, Budget Projection & Deterministic Selection Helpers
// ===========================================================================

#[cfg(feature = "cuda")]
#[derive(Debug, Clone, Serialize, Deserialize)]
struct W7BatchEvalSummary {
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
    pub rows: Vec<W7TaskEvalRow>,
}

fn anchor_rate(spec: &W7Spec, key: &str, fallback: f64) -> f64 {
    spec.budgets
        .anchor_unit_rates
        .get(key)
        .copied()
        .unwrap_or(fallback)
}

#[cfg(feature = "cuda")]
fn current_hostname() -> String {
    if let Ok(h) = std::env::var("HOSTNAME")
        && !h.trim().is_empty()
    {
        return h.trim().to_string();
    }
    Command::new("hostname")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".to_string())
}

/// Deterministic per-family round-robin sharding of `DEV_TRAIN (256)` across `num_shards` workers
/// so every shard has balanced families (`10..=11` per family across 3 Sparks: `85 + 86 + 85 = 256`).
pub fn shard_w7_dev_train_indices(
    tasks: &[W7Task],
    shard_idx: usize,
    num_shards: usize,
) -> Vec<usize> {
    let n_shards = num_shards.max(1);
    let mut by_fam: [Vec<usize>; 8] = Default::default();
    for (idx, t) in tasks.iter().enumerate() {
        by_fam[t.family.index()].push(idx);
    }
    let mut selected = Vec::new();
    for (fam_idx, bucket) in by_fam.iter().enumerate() {
        for (pos, &task_idx) in bucket.iter().enumerate() {
            if (fam_idx + pos) % n_shards == shard_idx {
                selected.push(task_idx);
            }
        }
    }
    selected.sort_unstable();
    selected
}

/// Deterministic family-balanced round-robin selection of exact `target_n` (`40`) unique verified
/// `G0`-miss discoveries strictly from non-singleton `(family, sig_class)` strata (`count >= 2`),
/// guaranteeing that EVERY selected `(family, sig_class)` stratum also has count `>= 2` in the
/// frozen selection (so `arm_4` within-family, within-sig derangement never inherits a singleton).
///
/// Returns `(selected, eligible_non_singleton_total, eligible_families_count, excluded_singleton_count)`.
pub fn select_w7_exposed_non_singleton_discoveries(
    records: &[W7DiscoveryRecord],
    target_n: usize,
) -> (Vec<W7DiscoveryRecord>, usize, usize, usize) {
    let mut verified: Vec<&W7DiscoveryRecord> = records
        .iter()
        .filter(|r| r.solved && r.verified_fenced_solution.is_some())
        .collect();
    verified.sort_by(|a, b| a.task_id.cmp(&b.task_id));

    let mut by_stratum: BTreeMap<(String, String), Vec<W7DiscoveryRecord>> = BTreeMap::new();
    for r in verified {
        by_stratum
            .entry((r.family.clone(), r.sig_class.clone()))
            .or_default()
            .push(r.clone());
    }

    let mut excluded_singletons = 0usize;
    let mut eligible_strata: BTreeMap<(String, String), Vec<W7DiscoveryRecord>> = BTreeMap::new();
    let mut eligible_fams: BTreeSet<String> = BTreeSet::new();
    let mut eligible_total = 0usize;

    for (k, v) in by_stratum {
        if v.len() < 2 {
            excluded_singletons += v.len();
        } else {
            eligible_total += v.len();
            eligible_fams.insert(k.0.clone());
            eligible_strata.insert(k, v);
        }
    }

    if eligible_total < target_n {
        let all_eligible: Vec<W7DiscoveryRecord> =
            eligible_strata.into_values().flatten().collect();
        return (
            all_eligible,
            eligible_total,
            eligible_fams.len(),
            excluded_singletons,
        );
    }

    // Group eligible strata keys by canonical family order (`F01..F08`).
    let mut fam_strata: Vec<Vec<(String, String)>> = Vec::new();
    for fam in W6Family::ALL {
        let code = fam.code().to_string();
        let keys: Vec<(String, String)> = eligible_strata
            .keys()
            .filter(|(f, _)| f == &code)
            .cloned()
            .collect();
        if !keys.is_empty() {
            fam_strata.push(keys);
        }
    }
    let max_strata_per_fam = fam_strata.iter().map(Vec::len).max().unwrap_or(0);

    let mut cursors: BTreeMap<(String, String), usize> = BTreeMap::new();
    let mut seeded_keys: Vec<Vec<(String, String)>> = vec![Vec::new(); fam_strata.len()];
    let mut selected: Vec<W7DiscoveryRecord> = Vec::with_capacity(target_n);

    // Phase 1: seed 1 pair (2 items) per eligible stratum in family-balanced round-robin order.
    for s_slot in 0..max_strata_per_fam {
        for (fi, keys) in fam_strata.iter().enumerate() {
            if s_slot < keys.len() && selected.len() + 2 <= target_n {
                let key = &keys[s_slot];
                let bucket = &eligible_strata[key];
                selected.push(bucket[0].clone());
                selected.push(bucket[1].clone());
                cursors.insert(key.clone(), 2);
                seeded_keys[fi].push(key.clone());
            }
        }
    }

    // Phase 2: fill remaining slots 1-by-1 in family-balanced round-robin over already-seeded strata.
    let mut fam_stratum_rot: Vec<usize> = vec![0; seeded_keys.len()];
    while selected.len() < target_n {
        let mut added = false;
        for (fi, keys) in seeded_keys.iter().enumerate() {
            if keys.is_empty() || selected.len() == target_n {
                continue;
            }
            let start = fam_stratum_rot[fi] % keys.len();
            for offset in 0..keys.len() {
                let k_idx = (start + offset) % keys.len();
                let key = &keys[k_idx];
                let cur = cursors.get(key).copied().unwrap_or(0);
                let bucket = &eligible_strata[key];
                if cur < bucket.len() {
                    selected.push(bucket[cur].clone());
                    cursors.insert(key.clone(), cur + 1);
                    fam_stratum_rot[fi] = (k_idx + 1) % keys.len();
                    added = true;
                    break;
                }
            }
        }
        if !added {
            break;
        }
    }

    (
        selected,
        eligible_total,
        eligible_fams.len(),
        excluded_singletons,
    )
}

/// Rev 5 Stage 2b projected worker-seconds formula (`spec.budgets.projection_formulas`):
/// `base_load_sha + 4*oof + pca + rep16 + 40*arm3_blind + 3*prefix_cache + 84*step_ga8 +
/// 3*nll_evals + 3*merge_snap_save + 40*install_eval`.
pub fn project_stage2b_worker_secs(spec: &W7Spec, measured_g0_secs_per_task: Option<f64>) -> f64 {
    let base_load_sha = anchor_rate(spec, "base_load_plus_snapshot_sha_conservative", 65.0);
    let oof = anchor_rate(spec, "oof_200_secs_conservative", 10.0);
    let pca = anchor_rate(spec, "pca_anchor_36_secs_conservative", 10.0);
    let rep16 = anchor_rate(spec, "replay_self_16_secs_conservative", 45.0);
    let g0_per_task = measured_g0_secs_per_task
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or_else(|| anchor_rate(spec, "g0_secs_per_task_conservative", 2.70));
    let prefix_cache = anchor_rate(spec, "stage2b_prefix_cache_per_arm_conservative", 15.0);
    let step_ga8 = anchor_rate(spec, "train_ga8_seq1808_secs_per_step_conservative", 17.0);
    let nll_eval = anchor_rate(
        spec,
        "stage2b_lora_plus_merged_nll_per_arm_conservative",
        15.0,
    );
    let merge_save = anchor_rate(spec, "merge_plus_snapshot_sha_blob_save_conservative", 90.0);

    let exposed_n = spec.lora_consolidation.unique_coding_tasks_exact as f64;
    let total_steps = (3 * spec.lora_consolidation.max_steps) as f64;

    base_load_sha
        + 4.0 * oof
        + pca
        + rep16
        + exposed_n * g0_per_task
        + 3.0 * prefix_cache
        + total_steps * step_ga8
        + 3.0 * nll_eval
        + 3.0 * merge_save
        + exposed_n * g0_per_task
}

/// Rev 5 Stage 2c projected VAL worker-seconds formula (`spec.budgets.projection_formulas`):
/// `4 * (fresh_process_merged_reload + eval_fresh_total * g0_secs_per_task + oof_200)`.
pub fn project_stage2c_val_worker_secs(
    spec: &W7Spec,
    measured_g0_secs_per_task: Option<f64>,
    measured_oof_secs: Option<f64>,
) -> f64 {
    let fresh_reload = anchor_rate(spec, "fresh_process_merged_reload_conservative", 105.0);
    let g0_per_task = measured_g0_secs_per_task
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or_else(|| anchor_rate(spec, "g0_secs_per_task_conservative", 2.70));
    let oof = measured_oof_secs
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or_else(|| anchor_rate(spec, "oof_200_secs_conservative", 10.0));
    let eval_n = spec.benchmark.splits.eval_fresh_total as f64;
    4.0 * (fresh_reload + eval_n * g0_per_task + oof)
}

fn normalized_spec_key_for_overlap(t: &W7Task) -> String {
    let spec_ws = t
        .spec_bullets
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let ex_ws = t
        .public_examples_text
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    format!("{}|{}|{}", t.signature, spec_ws, ex_ws)
}

fn verify_frozen_arm_blobs_on_disk(
    manifest_2b: &W7Stage2bManifest,
    val_2b: &Value,
) -> Result<BTreeMap<String, Value>> {
    let mut out = BTreeMap::new();
    for arm_name in TRAINED_ARM_NAMES {
        let blob_manifest = manifest_2b.arm_blobs.get(arm_name).ok_or_else(|| {
            anyhow::anyhow!(
                "VOID_PREREQ_RECEIPT_INVALID: Stage 2b manifest missing frozen arm blob `{arm_name}`"
            )
        })?;
        let blob_path = Path::new(&blob_manifest.blob_path);
        if !blob_path.exists() {
            bail!(
                "VOID_PREREQ_RECEIPT_INVALID: missing frozen BF16 blob {} for `{arm_name}`",
                blob_path.display()
            );
        }
        if blob_manifest.weights_sha256.len() != 64 {
            bail!(
                "VOID_PREREQ_RECEIPT_INVALID: invalid weights_sha256 for `{arm_name}`: {}",
                blob_manifest.weights_sha256
            );
        }
        let actual_file_sha = sha256_file_hex(blob_path)?;
        if let Some(expected_file_sha) = val_2b
            .get("arm_blob_file_sha256")
            .and_then(|m| m.get(arm_name))
            .and_then(Value::as_str)
            && actual_file_sha != expected_file_sha
        {
            bail!(
                "VOID_PREREQ_RECEIPT_INVALID: on-disk blob file sha256 mismatch for `{arm_name}` (expected {expected_file_sha}, got {actual_file_sha})"
            );
        }
        out.insert(
            arm_name.to_string(),
            json!({
                "blob_path": blob_manifest.blob_path,
                "weights_sha256": blob_manifest.weights_sha256,
                "blob_file_sha256": actual_file_sha,
            }),
        );
    }
    Ok(out)
}

// ===========================================================================
// CUDA Uniform Batch-16 Generation, Prefill, Greedy Eval & 3-Round Repair
// ===========================================================================

#[cfg(feature = "cuda")]
fn sha256_f32_slice(v: &[f32]) -> String {
    let mut h = Sha256::new();
    for &x in v {
        h.update(x.to_bits().to_le_bytes());
    }
    format!("{:x}", h.finalize())
}

#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn generate_w7_uniform_b16_with_cap(
    model: &mut ResidentQwen3Encoder,
    spec: &W7Spec,
    prompts: &[String],
    max_toks: usize,
    temperature: f32,
    top_p: f32,
    top_k: usize,
    seeds: &[u64],
) -> Result<(Vec<Qwen3BatchGenOutput>, f64)> {
    assert_eq!(prompts.len(), seeds.len());
    if prompts.is_empty() {
        return Ok((Vec::new(), 0.0));
    }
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
fn prefill_w7_logits_uniform_b16(
    model: &mut ResidentQwen3Encoder,
    spec: &W7Spec,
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

#[cfg(feature = "cuda")]
fn eval_w7_tasks_greedy_b16_with_raws(
    model: &mut ResidentQwen3Encoder,
    spec: &W7Spec,
    tasks: &[&W7Task],
    rustc_bin: &str,
) -> Result<(W7BatchEvalSummary, Vec<String>)> {
    let prompts: Vec<String> = tasks
        .iter()
        .map(|t| t.build_qwen3_prompt(&spec.base_model.prompt_suffix_required))
        .collect();
    let zeros = vec![0u64; prompts.len()];
    let (outputs, gpu_secs) = generate_w7_uniform_b16_with_cap(
        model,
        spec,
        &prompts,
        spec.benchmark.max_answer_tokens,
        0.0,
        1.0,
        0,
        &zeros,
    )?;
    let max_stderr = spec
        .system2_discovery
        .repair_feedback
        .max_rustc_stderr_chars;

    let t_cpu = Instant::now();
    let verdicts: Vec<W7VerifyOutcome> = tasks
        .par_iter()
        .zip(outputs.par_iter())
        .map(|(t, out)| verify_w7_candidate(t, &out.text, rustc_bin, max_stderr))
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
    let mut raws = Vec::with_capacity(tasks.len());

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
        raws.push(out.text.clone());

        rows.push(W7TaskEvalRow {
            task_id: t.id.clone(),
            split: t.split.as_str().to_string(),
            family: t.family.code().to_string(),
            sig_class: t.sig_class.clone(),
            struct_key: t.struct_key.label(),
            cell_key: t.cell_key(),
            is_ood_struct: t.struct_key.is_ood_struct(),
            passed: v.passed,
            error_code: v.error_code.clone(),
            pub_passed: v.pub_passed,
            hid_passed: v.hid_passed,
            hidden_executed: v.hidden_executed,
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
    let summary = W7BatchEvalSummary {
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
    };
    Ok((summary, raws))
}

/// Rev 5 `3`-round feedback repair loop (`R1` feedback, `R2` anti-copy fresh rewrite with
/// `include_prev_code = false`, `R3` feedback — ZERO `R0` blind pass!).
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
fn run_w7_3round_repair_loop(
    model: &mut ResidentQwen3Encoder,
    spec: &W7Spec,
    miss_tasks: &[&W7Task],
    initial_raws: &[String],
    initial_err_codes: &[String],
    initial_details: &[String],
    seed_offset: u64,
    rustc_bin: &str,
) -> Result<(Vec<W7DiscoveryRecord>, f64, f64, usize, usize)> {
    if miss_tasks.is_empty() {
        return Ok((Vec::new(), 0.0, 0.0, 0, 0));
    }
    let s2 = &spec.system2_discovery;
    let samp = &s2.sampling;
    let max_stderr = s2.repair_feedback.max_rustc_stderr_chars;

    let mut records: Vec<W7DiscoveryRecord> = miss_tasks
        .iter()
        .enumerate()
        .map(|(i, t)| W7DiscoveryRecord {
            task_id: t.id.clone(),
            family: t.family.code().to_string(),
            sig_class: t.sig_class.clone(),
            struct_key: t.struct_key.label(),
            fn_name: t.fn_name.clone(),
            solved: false,
            solved_round: None,
            pre_repair_error_code: initial_err_codes[i].clone(),
            verified_fenced_solution: None,
            rounds_used: 0,
            noop_repair_draws: 0,
            total_repair_draws: 0,
            forbidden_think_tokens: 0,
            length_stopped_draws: 0,
            total_draws: 0,
        })
        .collect();

    let mut prev_code: Vec<String> = initial_raws
        .iter()
        .map(|raw| extract_fenced_rust_block(raw).unwrap_or_else(|| raw.clone()))
        .collect();
    let mut prev_err: Vec<String> = initial_err_codes.to_vec();
    let mut prev_det: Vec<String> = initial_details.to_vec();

    let mut total_gpu_secs = 0.0f64;
    let mut total_cpu_secs = 0.0f64;
    let mut noop_edits = 0usize;
    let mut total_attempts = 0usize;

    for round in 1..=s2.total_rounds {
        let active: Vec<usize> = (0..miss_tasks.len())
            .filter(|&mi| !records[mi].solved)
            .collect();
        if active.is_empty() {
            break;
        }
        let include_prev_code = !s2
            .repair_feedback
            .anticopy_fresh_rewrite_rounds
            .contains(&round);
        let prompts: Vec<String> = active
            .iter()
            .map(|&mi| {
                build_w7_repair_prompt(
                    miss_tasks[mi],
                    &prev_code[mi],
                    &prev_err[mi],
                    &prev_det[mi],
                    &spec.base_model.prompt_suffix_required,
                    include_prev_code,
                )
            })
            .collect();
        let seeds: Vec<u64> = active
            .iter()
            .map(|&mi| {
                samp.seed_base
                    .wrapping_add(seed_offset)
                    .wrapping_add((round as u64).wrapping_mul(1_000_000))
                    .wrapping_add((mi as u64).wrapping_mul(53))
            })
            .collect();

        let (outs, g_secs) = generate_w7_uniform_b16_with_cap(
            model,
            spec,
            &prompts,
            spec.benchmark.max_answer_tokens,
            samp.temperature,
            samp.top_p,
            samp.top_k,
            &seeds,
        )?;
        total_gpu_secs += g_secs;

        let t_cpu = Instant::now();
        let verdicts: Vec<W7VerifyOutcome> = active
            .par_iter()
            .zip(outs.par_iter())
            .map(|(&mi, out)| verify_w7_candidate(miss_tasks[mi], &out.text, rustc_bin, max_stderr))
            .collect();
        total_cpu_secs += t_cpu.elapsed().as_secs_f64();

        for (pos, &mi) in active.iter().enumerate() {
            let out = &outs[pos];
            let v = &verdicts[pos];
            let (f_cnt, _) = audit_raw_token_ids(
                &out.token_ids,
                &spec.base_model.forbidden_raw_token_ids,
                spec.base_model.unexpected_special_id_min,
                &spec.base_model.eos_token_ids,
            );
            let new_code = extract_fenced_rust_block(&out.text).unwrap_or_else(|| out.text.clone());
            let is_noop = normalize_rust(&new_code) == normalize_rust(&prev_code[mi]);
            total_attempts += 1;
            if is_noop {
                noop_edits += 1;
            }

            let rec = &mut records[mi];
            rec.rounds_used = round;
            rec.total_draws += 1;
            rec.total_repair_draws += 1;
            if is_noop {
                rec.noop_repair_draws += 1;
            }
            rec.forbidden_think_tokens += f_cnt;
            if out.stop_reason == Qwen3StopReason::LengthLimit {
                rec.length_stopped_draws += 1;
            }

            if v.passed {
                rec.solved = true;
                rec.solved_round = Some(round);
                rec.verified_fenced_solution = extract_fenced_rust_block(&out.text)
                    .map(|c| format!("```rust\n{}\n```", c.trim()));
            } else {
                prev_code[mi] = new_code;
                prev_err[mi] = v.error_code.clone();
                prev_det[mi] = v.detail.clone();
            }
        }
    }

    Ok((
        records,
        total_gpu_secs,
        total_cpu_secs,
        noop_edits,
        total_attempts,
    ))
}

// ===========================================================================
// 1. Stage 2a Shard: Balanced DEV_TRAIN (256) Sharded G0 + 3-Round Repair
// ===========================================================================

#[derive(Debug, Clone)]
pub struct WaveW7Stage2aConfig {
    pub enable_experiment: bool,
    pub spec_path: PathBuf,
    pub stage1c_receipt: PathBuf,
    pub model_dir: PathBuf,
    pub rustc_bin: String,
    pub shard_idx: usize,
    pub num_shards: usize,
    pub out_path: PathBuf,
    pub allow_dirty_git: bool,
}

#[cfg(not(feature = "cuda"))]
pub fn run_wave_w7_stage2a_shard(_cfg: &WaveW7Stage2aConfig) -> Result<Value> {
    bail!("wave-w7-stage2a requires --features cuda")
}

#[cfg(feature = "cuda")]
pub fn run_wave_w7_stage2a_shard(cfg: &WaveW7Stage2aConfig) -> Result<Value> {
    if !cfg.enable_experiment {
        bail!("Wave W7 is default-off: pass --enable-experiment");
    }
    let num_shards = cfg.num_shards.max(1);
    if cfg.shard_idx >= num_shards {
        bail!(
            "invalid Stage 2a shard_idx {} for num_shards {}",
            cfg.shard_idx,
            num_shards
        );
    }

    let (spec, spec_sha) = W7Spec::load(&cfg.spec_path)?;
    let (git_commit, git_tree_clean) = git_head_and_clean(None);
    let binary_sha = binary_sha256_hex();
    let tok_sha = sha256_file_hex(&cfg.model_dir.join("tokenizer.json")).unwrap_or_default();

    let (hdr_1c, sha_1c, _val_1c) = verify_prereq_receipt_header(
        &cfg.stage1c_receipt,
        "stage1c",
        &spec_sha,
        Some(&binary_sha),
        None,
        Some(&tok_sha),
        None,
        !cfg.allow_dirty_git,
    )?;

    let dev_train = build_w7_dev_train(&spec);
    let shard_indices = shard_w7_dev_train_indices(&dev_train, cfg.shard_idx, num_shards);
    let shard_tasks: Vec<&W7Task> = shard_indices.iter().map(|&i| &dev_train[i]).collect();

    let engine = SwarmGpuEngine::new(BackendMode::Cuda)
        .map_err(|e| anyhow::anyhow!("SwarmGpuEngine init: {e}"))?;
    let t_load = Instant::now();
    let mut model = ResidentQwen3Encoder::load_safetensors_dir(&engine, &cfg.model_dir, None)
        .map_err(|e| anyhow::anyhow!("load Qwen3: {e}"))?;
    model
        .load_lm_head(&cfg.model_dir)
        .map_err(|e| anyhow::anyhow!("load lm_head: {e}"))?;
    let load_secs = t_load.elapsed().as_secs_f64();

    let (g0_summary, g0_raws) =
        eval_w7_tasks_greedy_b16_with_raws(&mut model, &spec, &shard_tasks, &cfg.rustc_bin)?;

    // Exact miss cap across shards <= max_misses_searched_dev_train (144)
    let max_total_misses = spec.system2_discovery.max_misses_searched_dev_train;
    let shard_miss_cap = (max_total_misses / num_shards)
        + usize::from(cfg.shard_idx < (max_total_misses % num_shards));

    let fam_vec: Vec<W6Family> = shard_tasks.iter().map(|t| t.family).collect();
    let miss_flags: Vec<bool> = g0_summary.rows.iter().map(|r| !r.passed).collect();
    let selected_miss_local =
        select_w6_family_balanced_indices(&fam_vec, &miss_flags, shard_miss_cap);

    let miss_tasks: Vec<&W7Task> = selected_miss_local
        .iter()
        .map(|&i| shard_tasks[i])
        .collect();
    let miss_raws: Vec<String> = selected_miss_local
        .iter()
        .map(|&i| g0_raws[i].clone())
        .collect();
    let miss_errs: Vec<String> = selected_miss_local
        .iter()
        .map(|&i| g0_summary.rows[i].error_code.clone())
        .collect();
    let miss_dets: Vec<String> = selected_miss_local
        .iter()
        .map(|&i| g0_summary.rows[i].verify_detail.clone())
        .collect();

    let (disc_records, repair_gpu_secs, repair_cpu_secs, noop_edits, total_attempts) =
        run_w7_3round_repair_loop(
            &mut model,
            &spec,
            &miss_tasks,
            &miss_raws,
            &miss_errs,
            &miss_dets,
            (cfg.shard_idx as u64).wrapping_mul(10_000_000),
            &cfg.rustc_bin,
        )?;

    let active_gpu_secs = g0_summary.gpu_secs + repair_gpu_secs;
    let total_worker_secs = load_secs + active_gpu_secs;
    let host = current_hostname();

    let shard_report = W7Stage2aShardReport {
        format: "rwkv-clm-wave-w7-stage2a-shard/1".to_string(),
        shard_idx: cfg.shard_idx,
        num_shards,
        host: host.clone(),
        spec_sha256: spec_sha,
        git_commit,
        git_tree_clean,
        binary_sha256: binary_sha,
        model_sha256: hdr_1c.model_sha256,
        tokenizer_sha256: tok_sha,
        prev_receipt_sha256: Some(sha_1c),
        prev_cum_dev_worker_secs: hdr_1c.cumulative_dev_worker_secs,
        active_gpu_secs,
        total_worker_secs,
        g0_eval_rows: g0_summary.rows.clone(),
        discovery_records: disc_records.clone(),
    };

    let mut report_val = serde_json::to_value(&shard_report)?;
    if let Some(obj) = report_val.as_object_mut() {
        obj.insert("load_secs".to_string(), json!(load_secs));
        obj.insert("g0_gpu_secs".to_string(), json!(g0_summary.gpu_secs));
        obj.insert("repair_gpu_secs".to_string(), json!(repair_gpu_secs));
        obj.insert("repair_cpu_secs".to_string(), json!(repair_cpu_secs));
        obj.insert("g0_solved".to_string(), json!(g0_summary.solved));
        obj.insert("g0_total".to_string(), json!(g0_summary.total));
        obj.insert(
            "g0_length_stopped_count".to_string(),
            json!(g0_summary.length_stopped_count),
        );
        obj.insert(
            "g0_length_stopped_rate".to_string(),
            json!(g0_summary.length_stopped_rate),
        );
        obj.insert(
            "g0_forbidden_think_token_count".to_string(),
            json!(g0_summary.forbidden_think_token_count),
        );
        obj.insert("noop_edits".to_string(), json!(noop_edits));
        obj.insert("total_attempts".to_string(), json!(total_attempts));
    }
    let report = sort_json_value(&report_val);

    if let Some(p) = cfg.out_path.parent() {
        fs::create_dir_all(p)?;
    }
    fs::write(&cfg.out_path, serde_json::to_string_pretty(&report)?)?;

    let solved_disc = disc_records.iter().filter(|r| r.solved).count();
    eprintln!(
        "[wave-w7-stage2a shard {}/{} on {}] g0={}/{} (len_stop={}, think={}) disc={}/{} noop={}/{} active={:.1}s tot={:.1}s",
        cfg.shard_idx,
        num_shards,
        host,
        g0_summary.solved,
        shard_tasks.len(),
        g0_summary.length_stopped_count,
        g0_summary.forbidden_think_token_count,
        solved_disc,
        disc_records.len(),
        noop_edits,
        total_attempts,
        active_gpu_secs,
        total_worker_secs
    );
    Ok(report)
}

// ===========================================================================
// 2. Stage 2a Merge: Custody Audit + Non-Singleton Exact-40 Freeze + 2b Gate
// ===========================================================================

#[derive(Debug, Clone)]
pub struct WaveW7Stage2aMergeConfig {
    pub enable_experiment: bool,
    pub spec_path: PathBuf,
    pub stage1c_receipt: PathBuf,
    pub shard_paths: Vec<PathBuf>,
    pub out_path: PathBuf,
    pub allow_dirty_git: bool,
}

pub fn merge_wave_w7_stage2a_shards(cfg: &WaveW7Stage2aMergeConfig) -> Result<Value> {
    if !cfg.enable_experiment {
        bail!("Wave W7 is default-off: pass --enable-experiment");
    }
    if cfg.shard_paths.is_empty() {
        bail!("merge_wave_w7_stage2a_shards requires at least 1 shard path");
    }

    let (spec, spec_sha) = W7Spec::load(&cfg.spec_path)?;
    let (git_commit, git_tree_clean) = git_head_and_clean(None);
    let binary_sha = binary_sha256_hex();

    let (hdr_1c, sha_1c, _val_1c) = verify_prereq_receipt_header(
        &cfg.stage1c_receipt,
        "stage1c",
        &spec_sha,
        Some(&binary_sha),
        None,
        None,
        None,
        !cfg.allow_dirty_git,
    )?;

    let dev_train = build_w7_dev_train(&spec);
    let expected_task_ids: BTreeSet<String> = dev_train.iter().map(|t| t.id.clone()).collect();
    let expected_num_shards = cfg.shard_paths.len();

    let mut seen_shards: BTreeSet<usize> = BTreeSet::new();
    let mut seen_eval_ids: BTreeSet<String> = BTreeSet::new();
    let mut seen_disc_ids: BTreeSet<String> = BTreeSet::new();
    let mut all_eval_rows: Vec<W7TaskEvalRow> = Vec::with_capacity(dev_train.len());
    let mut all_disc_records: Vec<W7DiscoveryRecord> = Vec::new();
    let mut sum_active_gpu = 0.0f64;
    let mut sum_worker = 0.0f64;
    let mut sum_g0_gpu = 0.0f64;
    let mut sum_noop_edits = 0usize;
    let mut sum_total_attempts = 0usize;
    let mut shard_hosts = Vec::with_capacity(expected_num_shards);

    for sp in &cfg.shard_paths {
        let raw = fs::read_to_string(sp)
            .with_context(|| format!("read Stage 2a shard {}", sp.display()))?;
        let val: Value = serde_json::from_str(&raw)
            .with_context(|| format!("parse Stage 2a shard JSON {}", sp.display()))?;
        let shard: W7Stage2aShardReport = serde_json::from_value(val.clone())
            .with_context(|| format!("decode W7Stage2aShardReport {}", sp.display()))?;

        if shard.num_shards != expected_num_shards {
            bail!(
                "VOID_PREREQ_RECEIPT_INVALID: shard {} reports num_shards={}, expected {}",
                sp.display(),
                shard.num_shards,
                expected_num_shards
            );
        }
        if shard.shard_idx >= expected_num_shards || !seen_shards.insert(shard.shard_idx) {
            bail!(
                "VOID_PREREQ_RECEIPT_INVALID: duplicate or out-of-range shard_idx {} in {}",
                shard.shard_idx,
                sp.display()
            );
        }
        if shard.spec_sha256 != spec_sha {
            bail!(
                "VOID_PREREQ_RECEIPT_INVALID: shard {} spec_sha256 mismatch",
                sp.display()
            );
        }
        if shard.binary_sha256 != binary_sha {
            bail!(
                "VOID_PREREQ_RECEIPT_INVALID: shard {} binary_sha256 mismatch",
                sp.display()
            );
        }
        if shard.git_commit != hdr_1c.git_commit {
            bail!(
                "VOID_PREREQ_RECEIPT_INVALID: shard {} git_commit mismatch ({} != {})",
                sp.display(),
                shard.git_commit,
                hdr_1c.git_commit
            );
        }
        if !cfg.allow_dirty_git && !shard.git_tree_clean {
            bail!(
                "VOID_PREREQ_RECEIPT_INVALID: shard {} was produced on a dirty git tree",
                sp.display()
            );
        }
        if shard.tokenizer_sha256 != hdr_1c.tokenizer_sha256 {
            bail!(
                "VOID_PREREQ_RECEIPT_INVALID: shard {} tokenizer_sha256 mismatch",
                sp.display()
            );
        }
        if shard.prev_receipt_sha256.as_deref() != Some(sha_1c.as_str()) {
            bail!(
                "VOID_PREREQ_RECEIPT_INVALID: shard {} prev_receipt_sha256 mismatch",
                sp.display()
            );
        }

        sum_active_gpu += shard.active_gpu_secs;
        sum_worker += shard.total_worker_secs;
        sum_g0_gpu += val
            .get("g0_gpu_secs")
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        shard_hosts.push(shard.host);

        for row in shard.g0_eval_rows {
            if !expected_task_ids.contains(&row.task_id) {
                bail!(
                    "VOID_PREREQ_RECEIPT_INVALID: unexpected task_id `{}` in shard {}",
                    row.task_id,
                    sp.display()
                );
            }
            if !seen_eval_ids.insert(row.task_id.clone()) {
                bail!(
                    "VOID_PREREQ_RECEIPT_INVALID: duplicate task_id `{}` across Stage 2a shards",
                    row.task_id
                );
            }
            all_eval_rows.push(row);
        }

        for rec in shard.discovery_records {
            if !seen_disc_ids.insert(rec.task_id.clone()) {
                bail!(
                    "VOID_PREREQ_RECEIPT_INVALID: duplicate discovery task_id `{}` across Stage 2a shards",
                    rec.task_id
                );
            }
            sum_noop_edits += rec.noop_repair_draws;
            sum_total_attempts += rec.total_repair_draws;
            all_disc_records.push(rec);
        }
    }

    if seen_shards.len() != expected_num_shards {
        bail!(
            "VOID_PREREQ_RECEIPT_INVALID: missing shard indices (got {}/{})",
            seen_shards.len(),
            expected_num_shards
        );
    }
    if seen_eval_ids != expected_task_ids {
        bail!(
            "VOID_PREREQ_RECEIPT_INVALID: Stage 2a shards cover {}/{} DEV_TRAIN tasks",
            seen_eval_ids.len(),
            expected_task_ids.len()
        );
    }

    all_eval_rows.sort_by(|a, b| a.task_id.cmp(&b.task_id));
    all_disc_records.sort_by(|a, b| a.task_id.cmp(&b.task_id));

    // Verify every discovery record corresponds strictly to a G0 miss (zero G0-already-solved dilution).
    let g0_passed_by_id: BTreeMap<&str, bool> = all_eval_rows
        .iter()
        .map(|r| (r.task_id.as_str(), r.passed))
        .collect();
    for rec in &all_disc_records {
        if g0_passed_by_id.get(rec.task_id.as_str()).copied() != Some(false) {
            bail!(
                "VOID_HARNESS_DEFECT: discovery record `{}` is not a pure G0 miss",
                rec.task_id
            );
        }
    }

    let g0_solved = all_eval_rows.iter().filter(|r| r.passed).count();
    let g0_total = all_eval_rows.len();
    let g0_rate = (g0_solved as f64) / (g0_total.max(1) as f64);
    let len_stop_count = all_eval_rows.iter().filter(|r| r.length_stopped).count();
    let len_stop_rate = (len_stop_count as f64) / (g0_total.max(1) as f64);
    let forb_think: usize = all_eval_rows
        .iter()
        .map(|r| r.forbidden_think_token_count)
        .sum::<usize>()
        + all_disc_records
            .iter()
            .map(|r| r.forbidden_think_tokens)
            .sum::<usize>();

    let exact_n = spec.lora_consolidation.unique_coding_tasks_exact;
    let (exposed_40, eligible_non_singleton_total, eligible_families_count, excluded_singletons) =
        select_w7_exposed_non_singleton_discoveries(&all_disc_records, exact_n);

    let total_verified_raw = all_disc_records
        .iter()
        .filter(|r| r.solved && r.verified_fenced_solution.is_some())
        .count();

    let cum_dev_worker_secs = hdr_1c.cumulative_dev_worker_secs + sum_worker;
    let measured_g0_per_task = if sum_g0_gpu > 0.0 {
        Some(sum_g0_gpu / (g0_total.max(1) as f64))
    } else {
        None
    };
    let proj_2b = project_stage2b_worker_secs(&spec, measured_g0_per_task);
    let safety_proj_dev = cum_dev_worker_secs + spec.budgets.launch_gate_safety_factor * proj_2b;
    let within_launch_gate = cum_dev_worker_secs
        <= spec.budgets.wave_cumulative_dev_worker_cap_secs_lte
        && safety_proj_dev <= spec.budgets.wave_cumulative_dev_worker_cap_secs_lte;

    let v_inputs = W7VerdictInputs {
        actual_dev_worker_secs: cum_dev_worker_secs,
        pre_launch_dev_checked: true,
        spent_dev_worker_secs: cum_dev_worker_secs,
        projected_remaining_dev_worker_secs: proj_2b,
        prereq_receipt_valid: true,
        hygiene_passed: true,
        positive_control_pass_rate: 1.0,
        red_team_exact_code_rate: 1.0,
        base_model_decode_checked: true,
        base_forbidden_raw_think_token_count: forb_think,
        base_smoke_length_stopped_count: 0,
        base_max_length_stopped_rate: len_stop_rate,
        base_length_stopped_gate_failed: len_stop_rate
            > spec.gates.base_max_length_stopped_rate_lte,
        dev_train_g0_solves: Some(g0_solved),
        dev_train_eligible_non_singleton_discoveries: Some(eligible_non_singleton_total),
        dev_train_verified_families: Some(eligible_families_count),
        stage2b_completed: false,
        stage2c_completed: false,
        ..W7VerdictInputs::default()
    };
    let verdict = evaluate_w7_dual_verdict(&spec, &v_inputs);
    let stage_passed =
        verdict.run_validity == "VALID" && exposed_40.len() == exact_n && within_launch_gate;

    let receipt = W7ReceiptHeader {
        stage: "stage2a".to_string(),
        spec_sha256: spec_sha,
        git_commit,
        git_tree_clean,
        binary_sha256: binary_sha,
        model_sha256: hdr_1c.model_sha256,
        tokenizer_sha256: hdr_1c.tokenizer_sha256,
        split_pool_sha256: hash_w7_task_pool(&dev_train),
        prev_receipt_sha256: Some(sha_1c),
        stage_passed,
        within_launch_gate,
        stage_active_gpu_secs: sum_active_gpu,
        stage_total_worker_secs: sum_worker,
        cumulative_dev_worker_secs: cum_dev_worker_secs,
        cumulative_val_worker_secs: 0.0,
    };

    let mut exposed_per_fam: BTreeMap<String, usize> = BTreeMap::new();
    let mut exposed_per_stratum: BTreeMap<String, usize> = BTreeMap::new();
    for r in &exposed_40 {
        *exposed_per_fam.entry(r.family.clone()).or_insert(0) += 1;
        *exposed_per_stratum
            .entry(format!("{}_{}", r.family, r.sig_class))
            .or_insert(0) += 1;
    }

    let noop_rate = if sum_total_attempts > 0 {
        (sum_noop_edits as f64) / (sum_total_attempts as f64)
    } else {
        0.0
    };

    let report = sort_json_value(&json!({
        "format": "rwkv-clm-wave-w7-stage2a/1",
        "receipt": receipt,
        "status": if stage_passed { "PASS" } else { verdict.run_validity.as_str() },
        "verdict": {
            "run_validity": verdict.run_validity,
            "scientific_verdict": verdict.scientific_verdict,
            "final_decision": if stage_passed { Value::Null } else { json!(verdict.final_decision) },
            "triggered_voids": verdict.triggered_voids,
        },
        "shard_hosts": shard_hosts,
        "dev_train_g0": {
            "solved": g0_solved,
            "total": g0_total,
            "pass_rate": g0_rate,
            "length_stopped_count": len_stop_count,
            "length_stopped_rate": len_stop_rate,
            "forbidden_think_tokens": forb_think,
            "rows": all_eval_rows,
        },
        "discovery": {
            "misses_searched": all_disc_records.len(),
            "total_verified_raw": total_verified_raw,
            "excluded_singleton_discoveries": excluded_singletons,
            "eligible_non_singleton_discoveries": eligible_non_singleton_total,
            "eligible_verified_families": eligible_families_count,
            "exposed_selected_count": exposed_40.len(),
            "exposed_per_family": exposed_per_fam,
            "exposed_per_stratum": exposed_per_stratum,
            "noop_edits": sum_noop_edits,
            "total_repair_attempts": sum_total_attempts,
            "noop_rate": noop_rate,
            "records": all_disc_records,
        },
        "exposed_40": exposed_40,
        "pre_stage2b_launch_gate": {
            "spent_dev_worker_secs": cum_dev_worker_secs,
            "projected_stage2b_worker_secs": proj_2b,
            "safety_adjusted_dev_worker_secs": safety_proj_dev,
            "dev_worker_cap_secs": spec.budgets.wave_cumulative_dev_worker_cap_secs_lte,
            "within_launch_gate": within_launch_gate,
        },
        "stage2c_arms": Value::Null,
    }));

    if let Some(p) = cfg.out_path.parent() {
        fs::create_dir_all(p)?;
    }
    fs::write(&cfg.out_path, serde_json::to_string_pretty(&report)?)?;

    eprintln!(
        "[wave-w7-stage2a-merge] status={} | g0={}/{} ({:.1}%) eligible_non_sing={} ({}/8 fams, excl_sing={}) exposed={}/{} cum_dev={:.1}s proj2b_safe={:.1}s",
        report["status"].as_str().unwrap_or("?"),
        g0_solved,
        g0_total,
        g0_rate * 100.0,
        eligible_non_singleton_total,
        eligible_families_count,
        excluded_singletons,
        exposed_40.len(),
        exact_n,
        cum_dev_worker_secs,
        safety_proj_dev
    );
    Ok(report)
}

// ===========================================================================
// 3. Stage 2b: Canonical 3-Arm LoRA Consolidation + Pre-EVAL Install/Retention
// ===========================================================================

#[derive(Debug, Clone)]
pub struct WaveW7Stage2bConfig {
    pub enable_experiment: bool,
    pub spec_path: PathBuf,
    pub stage2a_receipt: PathBuf,
    pub model_dir: PathBuf,
    pub rustc_bin: String,
    pub work_dir: PathBuf,
    pub out_path: PathBuf,
    pub allow_dirty_git: bool,
}

#[cfg(not(feature = "cuda"))]
pub fn run_wave_w7_stage2b(_cfg: &WaveW7Stage2bConfig) -> Result<Value> {
    bail!("wave-w7-stage2b requires --features cuda")
}

#[cfg(feature = "cuda")]
pub fn run_wave_w7_stage2b(cfg: &WaveW7Stage2bConfig) -> Result<Value> {
    if !cfg.enable_experiment {
        bail!("Wave W7 is default-off: pass --enable-experiment");
    }
    let (spec, spec_sha) = W7Spec::load(&cfg.spec_path)?;
    let (git_commit, git_tree_clean) = git_head_and_clean(None);
    let binary_sha = binary_sha256_hex();
    let tok_sha = sha256_file_hex(&cfg.model_dir.join("tokenizer.json")).unwrap_or_default();

    let (hdr_2a, sha_2a, val_2a) = verify_prereq_receipt_header(
        &cfg.stage2a_receipt,
        "stage2a",
        &spec_sha,
        Some(&binary_sha),
        None,
        Some(&tok_sha),
        None,
        !cfg.allow_dirty_git,
    )?;

    let dev_train = build_w7_dev_train(&spec);
    let dev_train_pool_sha = hash_w7_task_pool(&dev_train);
    let task_by_id: BTreeMap<&str, &W7Task> =
        dev_train.iter().map(|t| (t.id.as_str(), t)).collect();

    let exposed: Vec<W7DiscoveryRecord> = serde_json::from_value(
        val_2a
            .get("exposed_40")
            .cloned()
            .ok_or_else(|| anyhow::anyhow!("Stage 2a receipt missing `exposed_40`"))?,
    )?;
    let exposed_n = spec.lora_consolidation.unique_coding_tasks_exact;
    if exposed.len() != exposed_n {
        bail!(
            "VOID_LOW_DISCOVERY_SIGNAL: Stage 2a exposed_40 len {} != exact {}",
            exposed.len(),
            exposed_n
        );
    }

    let mut exposed_tasks: Vec<&W7Task> = Vec::with_capacity(exposed_n);
    let mut arm2_targets: Vec<String> = Vec::with_capacity(exposed_n);
    for rec in &exposed {
        let t = task_by_id
            .get(rec.task_id.as_str())
            .copied()
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "VOID_PREREQ_RECEIPT_INVALID: exposed task `{}` not in DEV_TRAIN",
                    rec.task_id
                )
            })?;
        let sol = rec.verified_fenced_solution.clone().ok_or_else(|| {
            anyhow::anyhow!("exposed task `{}` missing verified solution", rec.task_id)
        })?;
        exposed_tasks.push(t);
        arm2_targets.push(sol);
    }

    // 1. CPU-only pre-GPU `arm_4` Kuhn bipartite matching (rejects PANIC_HID & HID14-all-pass edges!).
    let t_arm4_cpu = Instant::now();
    let arm4_match = find_arm4_bipartite_matching(&exposed_tasks, &arm2_targets, &cfg.rustc_bin);
    let arm4_match_cpu_secs = t_arm4_cpu.elapsed().as_secs_f64();

    let Some(matched_donor_for_recipient) = arm4_match.matched_donor_for_recipient.clone() else {
        let v_inputs = W7VerdictInputs {
            actual_dev_worker_secs: hdr_2a.cumulative_dev_worker_secs,
            prereq_receipt_valid: true,
            hygiene_passed: true,
            positive_control_pass_rate: 1.0,
            red_team_exact_code_rate: 1.0,
            arm4_matching_checked: true,
            arm4_complete_bipartite_matching_exists: false,
            stage2b_completed: false,
            stage2c_completed: false,
            ..W7VerdictInputs::default()
        };
        let verdict = evaluate_w7_dual_verdict(&spec, &v_inputs);
        let receipt = W7ReceiptHeader {
            stage: "stage2b".to_string(),
            spec_sha256: spec_sha,
            git_commit,
            git_tree_clean,
            binary_sha256: binary_sha,
            model_sha256: hdr_2a.model_sha256,
            tokenizer_sha256: tok_sha,
            split_pool_sha256: dev_train_pool_sha,
            prev_receipt_sha256: Some(sha_2a),
            stage_passed: false,
            within_launch_gate: false,
            stage_active_gpu_secs: 0.0,
            stage_total_worker_secs: 0.0,
            cumulative_dev_worker_secs: hdr_2a.cumulative_dev_worker_secs,
            cumulative_val_worker_secs: 0.0,
        };
        let report = sort_json_value(&json!({
            "format": "rwkv-clm-wave-w7-stage2b/1",
            "receipt": receipt,
            "status": verdict.run_validity,
            "run_validity": verdict.run_validity,
            "scientific_verdict": Value::Null,
            "final_decision": verdict.final_decision,
            "verdict": verdict,
            "arm4_match": arm4_match,
            "arm4_match_cpu_secs": arm4_match_cpu_secs,
            "stage2c_arms": Value::Null,
        }));
        if let Some(p) = cfg.out_path.parent() {
            fs::create_dir_all(p)?;
        }
        fs::write(&cfg.out_path, serde_json::to_string_pretty(&report)?)?;
        eprintln!(
            "[wave-w7-stage2b] PRE-EVAL STOP: VOID_LOW_DISCOVERY_SIGNAL (arm_4 complete size-{exposed_n} bipartite matching not found; edges={}/{}, panic_rej={})",
            arm4_match.qualifying_edges,
            arm4_match.candidate_edges_tested,
            arm4_match.rejected_panic
        );
        return Ok(report);
    };

    let mut arm4_targets: Vec<String> = Vec::with_capacity(exposed_n);
    for (recipient_j, &donor_i) in matched_donor_for_recipient.iter().enumerate() {
        let donor_code = extract_fenced_rust_block(&arm2_targets[donor_i])
            .unwrap_or_else(|| arm2_targets[donor_i].clone());
        let renamed = rename_rust_fn_ident(
            &donor_code,
            &exposed_tasks[donor_i].fn_name,
            &exposed_tasks[recipient_j].fn_name,
        );
        arm4_targets.push(format!("```rust\n{}\n```", renamed.trim()));
    }

    // 2. Load Qwen3-8B + lm_head, capture base upper-weight snapshot & SHA-256.
    let lc = &spec.lora_consolidation;
    let engine = SwarmGpuEngine::new(BackendMode::Cuda)
        .map_err(|e| anyhow::anyhow!("SwarmGpuEngine init: {e}"))?;
    let t_load = Instant::now();
    let mut model = ResidentQwen3Encoder::load_safetensors_dir(&engine, &cfg.model_dir, None)
        .map_err(|e| anyhow::anyhow!("load Qwen3: {e}"))?;
    model
        .load_lm_head(&cfg.model_dir)
        .map_err(|e| anyhow::anyhow!("load lm_head: {e}"))?;
    let mut base_snap = model
        .snapshot_upper_weights(lc.layer_start, lc.layer_end)
        .map_err(|e| anyhow::anyhow!("snapshot base upper weights: {e}"))?;
    base_snap.lm_head = None;
    let base_sha = base_snap.sha256_hex(&spec.base_model.base_rev_id);
    let load_secs = t_load.elapsed().as_secs_f64();

    // 3. Base OOF_200 baseline (>= 150) — fail fast before training if broken.
    let oof_probes = build_w3_oof_200();
    let (base_oof_vec, base_oof_secs) =
        eval_oof_200_qwen3_raw(&mut model, &oof_probes, spec.base_model.uniform_batch_size)?;
    let base_oof_solved = base_oof_vec.iter().filter(|&&b| b).count();
    if base_oof_solved < spec.gates.oof_200_min_base_solved_gte {
        let stage_worker = load_secs + base_oof_secs;
        let cum_dev = hdr_2a.cumulative_dev_worker_secs + stage_worker;
        let v_inputs = W7VerdictInputs {
            actual_dev_worker_secs: cum_dev,
            prereq_receipt_valid: true,
            hygiene_passed: true,
            positive_control_pass_rate: 1.0,
            red_team_exact_code_rate: 1.0,
            arm_1_oof_200_solved: Some(base_oof_solved),
            arm4_matching_checked: true,
            arm4_complete_bipartite_matching_exists: true,
            stage2b_completed: false,
            stage2c_completed: false,
            ..W7VerdictInputs::default()
        };
        let verdict = evaluate_w7_dual_verdict(&spec, &v_inputs);
        let receipt = W7ReceiptHeader {
            stage: "stage2b".to_string(),
            spec_sha256: spec_sha,
            git_commit,
            git_tree_clean,
            binary_sha256: binary_sha,
            model_sha256: Some(base_sha),
            tokenizer_sha256: tok_sha,
            split_pool_sha256: dev_train_pool_sha,
            prev_receipt_sha256: Some(sha_2a),
            stage_passed: false,
            within_launch_gate: false,
            stage_active_gpu_secs: base_oof_secs,
            stage_total_worker_secs: stage_worker,
            cumulative_dev_worker_secs: cum_dev,
            cumulative_val_worker_secs: 0.0,
        };
        let report = sort_json_value(&json!({
            "format": "rwkv-clm-wave-w7-stage2b/1",
            "receipt": receipt,
            "status": verdict.run_validity,
            "run_validity": verdict.run_validity,
            "scientific_verdict": Value::Null,
            "final_decision": verdict.final_decision,
            "verdict": verdict,
            "base_oof_200_solved": base_oof_solved,
            "stage2c_arms": Value::Null,
        }));
        if let Some(p) = cfg.out_path.parent() {
            fs::create_dir_all(p)?;
        }
        fs::write(&cfg.out_path, serde_json::to_string_pretty(&report)?)?;
        eprintln!(
            "[wave-w7-stage2b] PRE-TRAIN STOP: VOID_HARNESS_DEFECT (base OOF_200 {base_oof_solved}/200 < {})",
            spec.gates.oof_200_min_base_solved_gte
        );
        return Ok(report);
    }

    // 4. Build PCA_ANCHOR_36(max_rows=16, energy=0.90) & REPLAY_SELF_16
    let tokenizer = Qwen3Tokenizer::load(&cfg.model_dir.join("tokenizer.json"))
        .map_err(|e| anyhow::anyhow!("load Qwen3 tokenizer: {e}"))?;
    let chat72 = build_w4_generic_chat_72();

    let t_pca = Instant::now();
    let pca_samples: Vec<TrainingSample> = chat72[0..lc.pca_anchor_count]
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
        lc.layer_start,
        lc.layer_end,
        lc.pca_max_rows,
    )
    .map_err(|e| anyhow::anyhow!("capture PCA anchor activations: {e}"))?;
    let pca_basis: Qwen3AnchorNullspaceBasis = build_qwen3_anchor_nullspace_basis(
        &anchor_acts,
        lc.pca_max_rows,
        lc.pca_max_rows,
        lc.pca_energy_keep,
    );
    let pca_secs = t_pca.elapsed().as_secs_f64();

    let t_rep = Instant::now();
    let replay_prompts: Vec<String> = chat72[36..36 + lc.replay_self_count]
        .iter()
        .map(|c| {
            format!(
                "<|im_start|>user\n{}<|im_end|>\n{}",
                c.user_prompt, spec.base_model.prompt_suffix_required
            )
        })
        .collect();
    let replay_zeros = vec![0u64; replay_prompts.len()];
    let (replay_outs, _) = generate_w7_uniform_b16_with_cap(
        &mut model,
        &spec,
        &replay_prompts,
        spec.benchmark.max_answer_tokens,
        0.0,
        1.0,
        0,
        &replay_zeros,
    )?;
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
    if replay_samples.len() != lc.unique_replay_slots_per_epoch {
        bail!(
            "VOID_HARNESS_DEFECT: REPLAY_SELF count {} != expected {}",
            replay_samples.len(),
            lc.unique_replay_slots_per_epoch
        );
    }
    let replay_secs = t_rep.elapsed().as_secs_f64();

    // 5. Generate 40 fresh single-pass verdict-blind drafts for `arm_3_G1_system2_ablated`
    //    (ZERO compiler or test checks; up to 2 purely syntactic closed-fence retries!).
    let exposed_prompts: Vec<String> = exposed_tasks
        .iter()
        .map(|t| t.build_qwen3_prompt(&spec.base_model.prompt_suffix_required))
        .collect();
    let samp = &spec.system2_discovery.sampling;
    let arm3_seeds: Vec<u64> = (0..exposed_n)
        .map(|i| {
            samp.seed_base
                .wrapping_add(300_000_000)
                .wrapping_add((i as u64).wrapping_mul(37))
        })
        .collect();
    let (arm3_first_outs, mut arm3_gen_secs) = generate_w7_uniform_b16_with_cap(
        &mut model,
        &spec,
        &exposed_prompts,
        spec.benchmark.max_answer_tokens,
        samp.temperature,
        samp.top_p,
        samp.top_k,
        &arm3_seeds,
    )?;
    let mut arm3_raws: Vec<String> = arm3_first_outs.into_iter().map(|o| o.text).collect();
    for retry in 1..=2usize {
        let unfenced: Vec<usize> = arm3_raws
            .iter()
            .enumerate()
            .filter(|(_, txt)| extract_fenced_rust_block(txt).is_none())
            .map(|(i, _)| i)
            .collect();
        if unfenced.is_empty() {
            break;
        }
        let sub_prompts: Vec<String> = unfenced
            .iter()
            .map(|&i| exposed_prompts[i].clone())
            .collect();
        let sub_seeds: Vec<u64> = unfenced
            .iter()
            .map(|&i| {
                samp.seed_base
                    .wrapping_add(300_000_000)
                    .wrapping_add((retry as u64).wrapping_mul(1_000_000))
                    .wrapping_add((i as u64).wrapping_mul(41))
            })
            .collect();
        let (re_outs, gr) = generate_w7_uniform_b16_with_cap(
            &mut model,
            &spec,
            &sub_prompts,
            spec.benchmark.max_answer_tokens,
            samp.temperature,
            samp.top_p,
            samp.top_k,
            &sub_seeds,
        )?;
        arm3_gen_secs += gr;
        for (&idx, out) in unfenced.iter().zip(re_outs.into_iter()) {
            arm3_raws[idx] = out.text;
        }
    }
    let mut arm3_targets: Vec<String> = Vec::with_capacity(exposed_n);
    let mut arm3_wrap_fb_count = 0usize;
    for raw in &arm3_raws {
        let (canon, fb) = canonicalize_arm3_verdict_blind_target(raw);
        if fb {
            arm3_wrap_fb_count += 1;
        }
        arm3_targets.push(canon);
    }
    let arm3_identical_count = arm2_targets
        .iter()
        .zip(arm3_targets.iter())
        .filter(|(a, b)| a == b)
        .count();

    // 6. Encode 40 coding + 16 REPLAY_SELF_16 = 56 samples per arm (ZERO dropped samples!).
    let encode_arm_samples =
        |arm_label: &str, targets: &[String]| -> Result<(Vec<TrainingSample>, usize)> {
            let mut samples = Vec::with_capacity(targets.len() + replay_samples.len());
            let mut max_seq = 0usize;
            for (i, tgt) in targets.iter().enumerate() {
                let p_ids = tokenizer.encode_with_special(&exposed_prompts[i]);
                let pl = p_ids.len();
                let mut r_ids = tokenizer.encode_with_special(tgt);
                r_ids.push(spec.base_model.eos_token_ids[0]);
                let mut full = p_ids;
                full.extend(r_ids);
                max_seq = max_seq.max(full.len());
                if full.len() > spec.benchmark.max_train_seq_len {
                    bail!(
                        "VOID_HARNESS_DEFECT: training sample overflow ({} > {}) on {} task {}",
                        full.len(),
                        spec.benchmark.max_train_seq_len,
                        arm_label,
                        exposed_tasks[i].id
                    );
                }
                let mut loss_mask = vec![false; full.len() - 1];
                for pos in pl.saturating_sub(1)..(full.len() - 1) {
                    loss_mask[pos] = true;
                }
                samples.push(TrainingSample {
                    tokens: full,
                    loss_mask,
                });
            }
            for rs in &replay_samples {
                max_seq = max_seq.max(rs.tokens.len());
            }
            samples.extend(replay_samples.iter().cloned());
            Ok((samples, max_seq))
        };

    let (arm2_all, arm2_max_seq) = encode_arm_samples("arm_2_G1_verified", &arm2_targets)?;
    let (arm3_all, arm3_max_seq) = encode_arm_samples("arm_3_G1_system2_ablated", &arm3_targets)?;
    let (arm4_all, arm4_max_seq) = encode_arm_samples("arm_4_G1_shuffled_placebo", &arm4_targets)?;

    // 7. Measure pre-train pure-miss mean NLL on `arm_2`'s 40 coding samples BEFORE training!
    let t_pre_nll = Instant::now();
    let arm2_all_cached = cache_qwen3_prefix_samples(&mut model, &arm2_all, lc.layer_start)
        .map_err(|e| anyhow::anyhow!("cache arm_2 samples: {e}"))?;
    let pre_train_pure_miss_mean_nll = eval_qwen3_cached_samples_nll(
        &model,
        &arm2_all_cached[0..exposed_n],
        lc.layer_start,
        lc.layer_end,
    )
    .map_err(|e| anyhow::anyhow!("eval arm_2 pre_train_pure_miss_mean_nll: {e}"))?;
    let pre_nll_secs = t_pre_nll.elapsed().as_secs_f64();

    if pre_train_pure_miss_mean_nll
        < spec
            .system2_discovery
            .min_pre_train_discovery_aggregate_mean_target_nll_gte
    {
        let active_gpu = base_oof_secs + pca_secs + replay_secs + arm3_gen_secs + pre_nll_secs;
        let stage_worker = load_secs + active_gpu;
        let cum_dev = hdr_2a.cumulative_dev_worker_secs + stage_worker;
        let v_inputs = W7VerdictInputs {
            actual_dev_worker_secs: cum_dev,
            prereq_receipt_valid: true,
            hygiene_passed: true,
            positive_control_pass_rate: 1.0,
            red_team_exact_code_rate: 1.0,
            arm_1_oof_200_solved: Some(base_oof_solved),
            pre_train_pure_miss_aggregate_mean_nll: Some(pre_train_pure_miss_mean_nll),
            arm4_matching_checked: true,
            arm4_complete_bipartite_matching_exists: true,
            stage2b_completed: false,
            stage2c_completed: false,
            ..W7VerdictInputs::default()
        };
        let verdict = evaluate_w7_dual_verdict(&spec, &v_inputs);
        let receipt = W7ReceiptHeader {
            stage: "stage2b".to_string(),
            spec_sha256: spec_sha,
            git_commit,
            git_tree_clean,
            binary_sha256: binary_sha,
            model_sha256: Some(base_sha),
            tokenizer_sha256: tok_sha,
            split_pool_sha256: dev_train_pool_sha,
            prev_receipt_sha256: Some(sha_2a),
            stage_passed: false,
            within_launch_gate: false,
            stage_active_gpu_secs: active_gpu,
            stage_total_worker_secs: stage_worker,
            cumulative_dev_worker_secs: cum_dev,
            cumulative_val_worker_secs: 0.0,
        };
        let report = sort_json_value(&json!({
            "format": "rwkv-clm-wave-w7-stage2b/1",
            "receipt": receipt,
            "status": verdict.run_validity,
            "run_validity": verdict.run_validity,
            "scientific_verdict": Value::Null,
            "final_decision": verdict.final_decision,
            "verdict": verdict,
            "pre_train_pure_miss_mean_nll": pre_train_pure_miss_mean_nll,
            "arm4_match": arm4_match,
            "stage2c_arms": Value::Null,
        }));
        if let Some(p) = cfg.out_path.parent() {
            fs::create_dir_all(p)?;
        }
        fs::write(&cfg.out_path, serde_json::to_string_pretty(&report)?)?;
        eprintln!(
            "[wave-w7-stage2b] PRE-EVAL STOP: VOID_LOW_DISCOVERY_SIGNAL (pre_train_pure_miss_mean_nll={pre_train_pure_miss_mean_nll:.4} < {:.4})",
            spec.system2_discovery
                .min_pre_train_discovery_aggregate_mean_target_nll_gte
        );
        return Ok(report);
    }

    // 8. Build deterministic contiguous slot schedule: `slot[k] = k % 56` for `total_slots = 224`
    //    (`4` epochs x `56` slots = `224` slots, `grad_accum = 8`, `max_steps = 28`).
    let slots_per_epoch = exposed_n + lc.unique_replay_slots_per_epoch;
    if lc.total_slots != lc.max_steps * lc.grad_accum_steps
        || lc.total_slots != slots_per_epoch * lc.epochs
    {
        bail!(
            "VOID_HARNESS_DEFECT: Stage 2b slot schedule mismatch (total_slots={}, max_steps*ga={}, slots_per_epoch*epochs={})",
            lc.total_slots,
            lc.max_steps * lc.grad_accum_steps,
            slots_per_epoch * lc.epochs
        );
    }
    let slot_schedule: Vec<usize> = (0..lc.total_slots).map(|k| k % slots_per_epoch).collect();

    let lora_cfg = Qwen3DeepLoraConfig {
        layer_start: lc.layer_start,
        layer_end: lc.layer_end,
        rank: lc.rank,
        alpha: lc.alpha,
        lr: lc.lr,
        min_lr: lc.min_lr,
        weight_decay: lc.weight_decay,
        grad_clip_norm: lc.grad_clip_norm,
        grad_accum_steps: lc.grad_accum_steps,
        max_steps: lc.max_steps,
        seed: lc.lora_init_seed,
        ..Qwen3DeepLoraConfig::default()
    };

    // Parity prompts: 16 full-batch (`DEV_SMOKE (8)` + `CALIB_64[0..8]`) + 8 padded (`DEV_SMOKE (8)`).
    let dev_smoke = build_w7_dev_smoke(&spec);
    let calib_64 = build_w7_calib_64(&spec);
    let mut parity_full_16_prompts: Vec<String> = dev_smoke
        .iter()
        .map(|t| t.build_qwen3_prompt(&spec.base_model.prompt_suffix_required))
        .collect();
    for t in calib_64.iter().take(
        spec.base_model
            .reload_parity_full_batch_probes
            .saturating_sub(parity_full_16_prompts.len()),
    ) {
        parity_full_16_prompts.push(t.build_qwen3_prompt(&spec.base_model.prompt_suffix_required));
    }
    let parity_padded_8_prompts: Vec<String> = parity_full_16_prompts
        .iter()
        .take(spec.base_model.reload_parity_padded_partial_probes)
        .cloned()
        .collect();

    fs::create_dir_all(&cfg.work_dir)?;

    let mut arm_blobs: BTreeMap<String, W7ArmBlobManifest> = BTreeMap::new();
    let mut arm_blob_file_sha256: BTreeMap<String, String> = BTreeMap::new();
    let mut arm_summaries: BTreeMap<String, Value> = BTreeMap::new();

    let mut total_cache_nll_secs = pre_nll_secs;
    let mut total_train_secs = 0.0f64;
    let mut total_merge_save_secs = 0.0f64;
    let mut total_post_oof_secs = 0.0f64;
    let mut total_parity_secs = 0.0f64;
    let mut arm2_install_gpu_secs = 0.0f64;
    let mut arm2_install_rate = 0.0f64;
    let mut arm2_install_solved = 0usize;
    let mut arm2_nll_drop_frac = 0.0f64;
    let mut arm2_base_minus_lora_nll = 0.0f64;
    let mut arm2_rel_merge_err = 0.0f64;
    let mut arm2_lora_nll = 0.0f64;
    let mut arm2_post_merge_nll = 0.0f64;
    let mut arm2_oof_solved = 0usize;
    let mut arm2_oof_gross = 0usize;
    let mut arm2_oof_net = 0i64;

    let arm_inputs: [(&str, &Vec<TrainingSample>, usize); 3] = [
        ("arm_2_G1_verified", &arm2_all, arm2_max_seq),
        ("arm_3_G1_system2_ablated", &arm3_all, arm3_max_seq),
        ("arm_4_G1_shuffled_placebo", &arm4_all, arm4_max_seq),
    ];

    let mut arm2_cached_opt = Some(arm2_all_cached);

    for (arm_idx, (arm_name, samples, max_seq)) in arm_inputs.into_iter().enumerate() {
        model
            .restore_upper_weights(&base_snap)
            .map_err(|e| anyhow::anyhow!("restore base weights before {arm_name}: {e}"))?;

        let (cached_all, arm_pre_nll) = if arm_idx == 0 {
            (
                arm2_cached_opt
                    .take()
                    .ok_or_else(|| anyhow::anyhow!("arm_2 cached prefix already consumed"))?,
                pre_train_pure_miss_mean_nll,
            )
        } else {
            let t_c = Instant::now();
            let cached = cache_qwen3_prefix_samples(&mut model, samples, lc.layer_start)
                .map_err(|e| anyhow::anyhow!("cache {arm_name} prefix samples: {e}"))?;
            let pre_nll = eval_qwen3_cached_samples_nll(
                &model,
                &cached[0..exposed_n],
                lc.layer_start,
                lc.layer_end,
            )
            .map_err(|e| anyhow::anyhow!("eval {arm_name} pre NLL: {e}"))?;
            total_cache_nll_secs += t_c.elapsed().as_secs_f64();
            (cached, pre_nll)
        };

        let t_tr = Instant::now();
        let (mut adapter, _hist) = train_qwen3_deep_lora_scheduled_rust_cuda(
            &model,
            &cached_all,
            &slot_schedule,
            &cached_all[..2.min(cached_all.len())],
            &lora_cfg,
        )
        .map_err(|e| anyhow::anyhow!("train {arm_name}: {e}"))?;
        let tr_secs = t_tr.elapsed().as_secs_f64();
        total_train_secs += tr_secs;

        let t_nll_lora = Instant::now();
        let lora_attached_nll =
            eval_qwen3_lora_cached_nll(&model, &cached_all[0..exposed_n], &mut adapter)
                .map_err(|e| anyhow::anyhow!("eval {arm_name} lora_attached_nll: {e}"))?;
        total_cache_nll_secs += t_nll_lora.elapsed().as_secs_f64();

        let t_m = Instant::now();
        let merge_rep =
            merge_qwen3_lora_into_model(&mut model, &adapter, Some(&pca_basis), lc.merge_scale)
                .map_err(|e| anyhow::anyhow!("merge {arm_name}: {e}"))?;
        let mut snap = model
            .snapshot_upper_weights(lc.layer_start, lc.layer_end)
            .map_err(|e| anyhow::anyhow!("snapshot {arm_name}: {e}"))?;
        snap.lm_head = None;
        let weights_sha256 = snap.sha256_hex(&spec.base_model.base_rev_id);
        let blob_path = cfg.work_dir.join(format!("{arm_name}.bf16"));
        snap.save_binary_file(&blob_path, &spec.base_model.base_rev_id)
            .map_err(|e| anyhow::anyhow!("save {arm_name} blob: {e}"))?;
        let blob_file_sha = sha256_file_hex(&blob_path)?;
        let ms_secs = t_m.elapsed().as_secs_f64();
        total_merge_save_secs += ms_secs;

        let t_nll_post = Instant::now();
        let bf16_merged_nll = eval_qwen3_cached_samples_nll(
            &model,
            &cached_all[0..exposed_n],
            lc.layer_start,
            lc.layer_end,
        )
        .map_err(|e| anyhow::anyhow!("eval {arm_name} bf16_merged_nll: {e}"))?;
        total_cache_nll_secs += t_nll_post.elapsed().as_secs_f64();

        let base_minus_lora_nll = arm_pre_nll - lora_attached_nll;
        let nll_drop_frac = if arm_pre_nll > 1e-9 {
            (arm_pre_nll - bf16_merged_nll) / arm_pre_nll
        } else {
            0.0
        };
        let relative_merge_fidelity_err = if base_minus_lora_nll.abs() > 1e-9 {
            (lora_attached_nll - bf16_merged_nll).abs() / base_minus_lora_nll.abs()
        } else {
            f64::INFINITY
        };

        // OOF_200 retention check for EVERY trained arm (`log_delta_frob_nll_and_oof200: true`).
        let (arm_oof_vec, arm_oof_secs) =
            eval_oof_200_qwen3_raw(&mut model, &oof_probes, spec.base_model.uniform_batch_size)?;
        total_post_oof_secs += arm_oof_secs;
        let arm_oof_solved = arm_oof_vec.iter().filter(|&&b| b).count();
        let arm_oof_gross = base_oof_vec
            .iter()
            .zip(arm_oof_vec.iter())
            .filter(|&(&b, &a)| b && !a)
            .count();
        let arm_oof_net = (arm_oof_solved as i64) - (base_oof_solved as i64);

        // For `arm_2_G1_verified`: run greedy install eval on the 40 exposed prompts.
        let mut install_summary_opt = None;
        if arm_name == "arm_2_G1_verified" {
            let (inst_sum, _raws) = eval_w7_tasks_greedy_b16_with_raws(
                &mut model,
                &spec,
                &exposed_tasks,
                &cfg.rustc_bin,
            )?;
            arm2_install_gpu_secs = inst_sum.gpu_secs;
            arm2_install_solved = inst_sum.solved;
            arm2_install_rate = inst_sum.pass_rate;
            arm2_nll_drop_frac = nll_drop_frac;
            arm2_base_minus_lora_nll = base_minus_lora_nll;
            arm2_rel_merge_err = relative_merge_fidelity_err;
            arm2_lora_nll = lora_attached_nll;
            arm2_post_merge_nll = bf16_merged_nll;
            arm2_oof_solved = arm_oof_solved;
            arm2_oof_gross = arm_oof_gross;
            arm2_oof_net = arm_oof_net;
            install_summary_opt = Some(inst_sum);
        }

        // Capture full-vocab (151,936) parity reference (16 full + 8 padded, 8 greedy tokens).
        let t_par = Instant::now();
        let par_toks = spec.base_model.reload_parity_decode_tokens;
        let l16 = prefill_w7_logits_uniform_b16(&mut model, &spec, &parity_full_16_prompts)?;
        let l8 = prefill_w7_logits_uniform_b16(&mut model, &spec, &parity_padded_8_prompts)?;
        let (d16, _) = generate_w7_uniform_b16_with_cap(
            &mut model,
            &spec,
            &parity_full_16_prompts,
            par_toks,
            0.0,
            1.0,
            0,
            &vec![0u64; parity_full_16_prompts.len()],
        )?;
        let (d8, _) = generate_w7_uniform_b16_with_cap(
            &mut model,
            &spec,
            &parity_padded_8_prompts,
            par_toks,
            0.0,
            1.0,
            0,
            &vec![0u64; parity_padded_8_prompts.len()],
        )?;
        total_parity_secs += t_par.elapsed().as_secs_f64();

        let blob_manifest = W7ArmBlobManifest {
            blob_path: blob_path.display().to_string(),
            weights_sha256: weights_sha256.clone(),
            merge_delta_frob: merge_rep.total_bf16_delta_frob,
            lora_attached_nll,
            bf16_merged_nll,
            relative_merge_fidelity_err,
            oof_200_solved: arm_oof_solved,
            oof_200_gross_losses: arm_oof_gross,
            oof_200_net_delta: arm_oof_net,
            parity_full_16_logits_sha256: l16.iter().map(|v| sha256_f32_slice(v)).collect(),
            parity_full_16_greedy_tokens: d16.into_iter().map(|o| o.token_ids).collect(),
            parity_padded_8_logits_sha256: l8.iter().map(|v| sha256_f32_slice(v)).collect(),
            parity_padded_8_greedy_tokens: d8.into_iter().map(|o| o.token_ids).collect(),
        };
        arm_blobs.insert(arm_name.to_string(), blob_manifest);
        arm_blob_file_sha256.insert(arm_name.to_string(), blob_file_sha.clone());
        arm_summaries.insert(
            arm_name.to_string(),
            json!({
                "max_train_seq_len_observed": max_seq,
                "train_secs": tr_secs,
                "merge_save_secs": ms_secs,
                "pre_train_coding_nll": arm_pre_nll,
                "lora_attached_nll": lora_attached_nll,
                "bf16_merged_nll": bf16_merged_nll,
                "base_minus_lora_nll": base_minus_lora_nll,
                "nll_drop_frac": nll_drop_frac,
                "relative_merge_fidelity_err": relative_merge_fidelity_err,
                "merge_delta_frob": merge_rep.total_bf16_delta_frob,
                "weights_sha256": weights_sha256,
                "blob_file_sha256": blob_file_sha,
                "oof_200_solved": arm_oof_solved,
                "oof_200_gross_losses": arm_oof_gross,
                "oof_200_net_delta": arm_oof_net,
                "install_summary": install_summary_opt,
            }),
        );

        eprintln!(
            "[wave-w7-stage2b {arm_name}] train={tr_secs:.1}s frob={:.3} nll={arm_pre_nll:.3}->lora={lora_attached_nll:.3}->merged={bf16_merged_nll:.3} (drop={:.1}%, rel_err={relative_merge_fidelity_err:.3}) oof={arm_oof_solved}/200 (gross={arm_oof_gross}, net={arm_oof_net:+})",
            merge_rep.total_bf16_delta_frob,
            nll_drop_frac * 100.0
        );
    }

    // Restore base weights cleanly before dropping model.
    model
        .restore_upper_weights(&base_snap)
        .map_err(|e| anyhow::anyhow!("final restore base weights: {e}"))?;

    let stage_active_gpu_secs = base_oof_secs
        + pca_secs
        + replay_secs
        + arm3_gen_secs
        + total_cache_nll_secs
        + total_train_secs
        + total_post_oof_secs
        + arm2_install_gpu_secs
        + total_parity_secs;
    let stage_total_worker_secs = load_secs + stage_active_gpu_secs + total_merge_save_secs;
    let cum_dev_worker_secs = hdr_2a.cumulative_dev_worker_secs + stage_total_worker_secs;

    // Pre-Stage 2c 1.15x VAL launch gate
    let measured_g0_per_task = (arm2_install_gpu_secs / (exposed_n as f64)).max(0.5);
    let proj_2c = project_stage2c_val_worker_secs(
        &spec,
        Some(measured_g0_per_task),
        Some(base_oof_secs.max(anchor_rate(&spec, "oof_200_secs_conservative", 10.0))),
    );
    let safety_proj_val = spec.budgets.launch_gate_safety_factor * proj_2c;
    let within_launch_gate = cum_dev_worker_secs
        <= spec.budgets.wave_cumulative_dev_worker_cap_secs_lte
        && safety_proj_val <= spec.budgets.wave_cumulative_val_worker_cap_secs_lte;

    let v_inputs = W7VerdictInputs {
        actual_dev_worker_secs: cum_dev_worker_secs,
        pre_launch_val_checked: true,
        projected_val_worker_secs: proj_2c,
        prereq_receipt_valid: true,
        hygiene_passed: true,
        positive_control_pass_rate: 1.0,
        red_team_exact_code_rate: 1.0,
        arm_1_oof_200_solved: Some(base_oof_solved),
        pre_train_pure_miss_aggregate_mean_nll: Some(pre_train_pure_miss_mean_nll),
        arm4_matching_checked: true,
        arm4_complete_bipartite_matching_exists: true,
        stage2b_completed: true,
        post_merge_pure_miss_nll_drop_frac: Some(arm2_nll_drop_frac),
        post_merge_exposed_install_rate: Some(arm2_install_rate),
        arm2_full_dose_base_minus_lora_nll: Some(arm2_base_minus_lora_nll),
        arm2_full_dose_relative_merge_fidelity_err: Some(arm2_rel_merge_err),
        arm_2_oof_200_gross_losses: Some(arm2_oof_gross),
        arm_2_oof_200_net_delta: Some(arm2_oof_net),
        stage2c_completed: false,
        ..W7VerdictInputs::default()
    };
    let verdict = evaluate_w7_dual_verdict(&spec, &v_inputs);
    let stage_passed = verdict.run_validity == "VALID"
        && verdict.scientific_verdict.is_none()
        && within_launch_gate;

    let receipt = W7ReceiptHeader {
        stage: "stage2b".to_string(),
        spec_sha256: spec_sha,
        git_commit,
        git_tree_clean,
        binary_sha256: binary_sha,
        model_sha256: Some(base_sha),
        tokenizer_sha256: tok_sha,
        split_pool_sha256: dev_train_pool_sha,
        prev_receipt_sha256: Some(sha_2a),
        stage_passed,
        within_launch_gate,
        stage_active_gpu_secs,
        stage_total_worker_secs,
        cumulative_dev_worker_secs: cum_dev_worker_secs,
        cumulative_val_worker_secs: 0.0,
    };

    let manifest = W7Stage2bManifest {
        format: "rwkv-clm-wave-w7-stage2b/1".to_string(),
        receipt,
        exposed_task_ids: exposed.iter().map(|r| r.task_id.clone()).collect(),
        exposed_families: exposed.iter().map(|r| r.family.clone()).collect(),
        exposed_sig_classes: exposed.iter().map(|r| r.sig_class.clone()).collect(),
        arm2_targets,
        arm3_targets,
        arm4_targets,
        arm4_matched_donor_for_recipient: matched_donor_for_recipient,
        arm_blobs,
        parity_full_16_prompts,
        parity_padded_8_prompts,
    };

    let status_str = if stage_passed {
        "PASS".to_string()
    } else if verdict.run_validity != "VALID" {
        verdict.run_validity.clone()
    } else {
        verdict
            .scientific_verdict
            .clone()
            .unwrap_or_else(|| "FAIL_STAGE2B".to_string())
    };

    let mut report_val = serde_json::to_value(&manifest)?;
    if let Some(obj) = report_val.as_object_mut() {
        obj.insert("status".to_string(), json!(status_str));
        obj.insert("run_validity".to_string(), json!(verdict.run_validity));
        obj.insert(
            "scientific_verdict".to_string(),
            match &verdict.scientific_verdict {
                Some(s) => json!(s),
                None => Value::Null,
            },
        );
        obj.insert(
            "final_decision".to_string(),
            if stage_passed {
                Value::Null
            } else {
                json!(verdict.final_decision)
            },
        );
        obj.insert("verdict".to_string(), json!(verdict));
        obj.insert(
            "arm_blob_file_sha256".to_string(),
            json!(arm_blob_file_sha256),
        );
        obj.insert("arm_summaries".to_string(), json!(arm_summaries));
        obj.insert(
            "arm3_meta".to_string(),
            json!({
                "arm3_gen_secs": arm3_gen_secs,
                "identical_target_frac_vs_arm2": (arm3_identical_count as f64) / (exposed_n as f64),
                "fence_wrapped_fallback_count": arm3_wrap_fb_count,
            }),
        );
        obj.insert(
            "arm4_meta".to_string(),
            json!({
                "match_result": arm4_match,
                "match_cpu_secs": arm4_match_cpu_secs,
            }),
        );
        obj.insert(
            "install_and_retention".to_string(),
            json!({
                "pre_train_pure_miss_mean_nll": pre_train_pure_miss_mean_nll,
                "arm2_lora_attached_nll": arm2_lora_nll,
                "arm2_post_merge_nll": arm2_post_merge_nll,
                "arm2_base_minus_lora_nll": arm2_base_minus_lora_nll,
                "post_merge_pure_miss_nll_drop_frac": arm2_nll_drop_frac,
                "arm2_relative_merge_fidelity_err": arm2_rel_merge_err,
                "arm2_exposed_install_solved": arm2_install_solved,
                "arm2_exposed_install_total": exposed_n,
                "post_merge_exposed_install_rate": arm2_install_rate,
                "base_oof_200_solved": base_oof_solved,
                "arm2_oof_200_solved": arm2_oof_solved,
                "arm2_oof_200_gross_losses": arm2_oof_gross,
                "arm2_oof_200_net_delta": arm2_oof_net,
            }),
        );
        obj.insert(
            "pre_stage2c_launch_gate".to_string(),
            json!({
                "projected_val_worker_secs": proj_2c,
                "safety_adjusted_val_worker_secs": safety_proj_val,
                "val_worker_cap_secs": spec.budgets.wave_cumulative_val_worker_cap_secs_lte,
                "within_launch_gate": within_launch_gate,
            }),
        );
        obj.insert(
            "timings_secs".to_string(),
            json!({
                "load_secs": load_secs,
                "base_oof_secs": base_oof_secs,
                "pca_secs": pca_secs,
                "replay_secs": replay_secs,
                "arm3_gen_secs": arm3_gen_secs,
                "cache_and_nll_secs": total_cache_nll_secs,
                "train_secs": total_train_secs,
                "merge_save_secs": total_merge_save_secs,
                "post_oof_secs": total_post_oof_secs,
                "arm2_install_gpu_secs": arm2_install_gpu_secs,
                "parity_secs": total_parity_secs,
            }),
        );
        obj.insert("stage2c_arms".to_string(), Value::Null);
    }
    let report = sort_json_value(&report_val);

    if let Some(p) = cfg.out_path.parent() {
        fs::create_dir_all(p)?;
    }
    fs::write(&cfg.out_path, serde_json::to_string_pretty(&report)?)?;
    eprintln!(
        "[wave-w7-stage2b] status={status_str} | nll={pre_train_pure_miss_mean_nll:.3}->lora={arm2_lora_nll:.3}->merged={arm2_post_merge_nll:.3} (drop={:.1}%, rel_err={arm2_rel_merge_err:.3}) inst={arm2_install_solved}/{exposed_n} ({:.1}%) oof2={arm2_oof_solved}/200 (gross={arm2_oof_gross}, net={arm2_oof_net:+}) cum_dev={cum_dev_worker_secs:.1}s proj2c_safe={safety_proj_val:.1}s",
        arm2_nll_drop_frac * 100.0,
        arm2_install_rate * 100.0,
    );
    Ok(report)
}

// ===========================================================================
// 4. Strictly Post-2b Stage 1a-EVAL: Frozen Blob Verification + EVAL_FRESH QA
// ===========================================================================

#[derive(Debug, Clone)]
pub struct WaveW7Stage1aEvalConfig {
    pub enable_experiment: bool,
    pub spec_path: PathBuf,
    pub stage2b_receipt: PathBuf,
    pub tokenizer_path: PathBuf,
    pub repo_root: PathBuf,
    pub rustc_bin: String,
    pub out_path: PathBuf,
    pub allow_dirty_git: bool,
}

pub fn run_wave_w7_stage1a_eval(cfg: &WaveW7Stage1aEvalConfig) -> Result<Value> {
    if !cfg.enable_experiment {
        bail!("Wave W7 is default-off: pass --enable-experiment");
    }
    let t0 = Instant::now();
    let (spec, spec_sha) = W7Spec::load(&cfg.spec_path)?;
    let (git_commit, git_tree_clean) = git_head_and_clean(Some(&cfg.repo_root));
    let binary_sha = binary_sha256_hex();
    let tok_sha = sha256_file_hex(&cfg.tokenizer_path)?;

    // STRICTLY POST-2B: verify Stage 2b passed AND verify on-disk SHA-256 of ALL 3 frozen BF16
    // weight blobs BEFORE generating `EVAL_FRESH (256)`!
    let (hdr_2b, sha_2b, val_2b) = verify_prereq_receipt_header(
        &cfg.stage2b_receipt,
        "stage2b",
        &spec_sha,
        Some(&binary_sha),
        None,
        Some(&tok_sha),
        None,
        !cfg.allow_dirty_git,
    )?;
    let manifest_2b: W7Stage2bManifest = serde_json::from_value(val_2b.clone())
        .context("VOID_PREREQ_RECEIPT_INVALID: decode W7Stage2bManifest")?;
    let verified_frozen_blobs = verify_frozen_arm_blobs_on_disk(&manifest_2b, &val_2b)?;

    // ONLY NOW generate `EVAL_FRESH (256)` (`192` matched + `64` OOD-struct).
    let (eval_all_256, eval_matched_192, eval_ood_64) = build_w7_eval_fresh(&spec);
    let eval_pool_sha = hash_w7_task_pool(&eval_all_256);

    // Cross-split DEV-vs-EVAL zero-overlap check (IDs & normalized specs).
    let dev_train = build_w7_dev_train(&spec);
    let dev_smoke = build_w7_dev_smoke(&spec);
    let calib_64 = build_w7_calib_64(&spec);
    let mut dev_ids: BTreeSet<String> = BTreeSet::new();
    let mut dev_specs: BTreeSet<String> = BTreeSet::new();
    for t in dev_smoke
        .iter()
        .chain(calib_64.iter())
        .chain(dev_train.iter())
    {
        dev_ids.insert(t.id.clone());
        dev_specs.insert(normalized_spec_key_for_overlap(t));
    }
    let dev_eval_overlap = eval_all_256
        .iter()
        .filter(|t| {
            dev_ids.contains(&t.id) || dev_specs.contains(&normalized_spec_key_for_overlap(t))
        })
        .count();

    // Hygiene + 100% positive controls + 12/12 red-team + token bounds <= 1280.
    let hygiene = run_w7_hygiene_audit(
        &spec,
        &eval_all_256,
        Some(&cfg.tokenizer_path),
        &cfg.repo_root,
        &cfg.rustc_bin,
    )?;

    // Build exact 40 frozen exposed DEV tasks as `arm_0c_rebind` donors.
    let dev_train_by_id: BTreeMap<&str, &W7Task> =
        dev_train.iter().map(|t| (t.id.as_str(), t)).collect();
    let mut exposed_40_donors: Vec<W7Task> = Vec::with_capacity(manifest_2b.exposed_task_ids.len());
    for tid in &manifest_2b.exposed_task_ids {
        let t = dev_train_by_id.get(tid.as_str()).copied().ok_or_else(|| {
            anyhow::anyhow!(
                "VOID_PREREQ_RECEIPT_INVALID: Stage 2b exposed task `{tid}` not in DEV_TRAIN"
            )
        })?;
        exposed_40_donors.push(t.clone());
    }

    // Gated kill controls on pooled `EVAL_FRESH (256)` + diagnostic-only logs on `MATCHED_192` & `OOD_64`.
    let kills_pooled_256 =
        run_w7_kill_controls(&spec, &eval_all_256, &exposed_40_donors, &cfg.rustc_bin);
    let kills_matched_192_diag =
        run_w7_kill_controls(&spec, &eval_matched_192, &exposed_40_donors, &cfg.rustc_bin);
    let kills_ood_64_diag =
        run_w7_kill_controls(&spec, &eval_ood_64, &exposed_40_donors, &cfg.rustc_bin);

    let v_inputs = W7VerdictInputs {
        actual_dev_worker_secs: hdr_2b.cumulative_dev_worker_secs,
        prereq_receipt_valid: true,
        hygiene_passed: hygiene.hygiene_passed && dev_eval_overlap == 0,
        positive_control_pass_rate: hygiene.positive_control_pass_rate,
        red_team_exact_code_rate: hygiene.red_team_exact_code_rate,
        eval_fresh_kill_max_overall: Some(kills_pooled_256.max_overall),
        eval_fresh_kill_max_single_family: Some(kills_pooled_256.max_single_family),
        // Rev 5: Stage 1a-EVAL VOID stop leaves `scientific_verdict = null`.
        stage2b_completed: false,
        stage2c_completed: false,
        ..W7VerdictInputs::default()
    };
    let verdict = evaluate_w7_dual_verdict(&spec, &v_inputs);
    let stage_passed = verdict.run_validity == "VALID";

    let receipt = W7ReceiptHeader {
        stage: "stage1a-eval".to_string(),
        spec_sha256: spec_sha,
        git_commit,
        git_tree_clean,
        binary_sha256: binary_sha,
        model_sha256: hdr_2b.model_sha256,
        tokenizer_sha256: tok_sha,
        split_pool_sha256: eval_pool_sha,
        prev_receipt_sha256: Some(sha_2b),
        stage_passed,
        within_launch_gate: hdr_2b.within_launch_gate,
        stage_active_gpu_secs: 0.0,
        stage_total_worker_secs: 0.0,
        cumulative_dev_worker_secs: hdr_2b.cumulative_dev_worker_secs,
        cumulative_val_worker_secs: 0.0,
    };

    let report = sort_json_value(&json!({
        "format": "rwkv-clm-wave-w7-stage1a-eval/1",
        "receipt": receipt,
        "status": if stage_passed { "PASS" } else { verdict.run_validity.as_str() },
        "run_validity": verdict.run_validity,
        "scientific_verdict": Value::Null,
        "final_decision": if stage_passed { Value::Null } else { json!(verdict.final_decision) },
        "verdict": {
            "run_validity": verdict.run_validity,
            "scientific_verdict": Value::Null,
            "final_decision": if stage_passed { Value::Null } else { json!(verdict.final_decision) },
            "triggered_voids": verdict.triggered_voids,
            "triggered_scientific": Vec::<String>::new(),
        },
        "cpu_wall_secs": t0.elapsed().as_secs_f64(),
        "verified_frozen_arm_blobs": verified_frozen_blobs,
        "dev_eval_overlap": dev_eval_overlap,
        "hygiene": hygiene,
        "unsolved_by_all_kills": kills_pooled_256.unsolved_by_all_kills,
        "unsolved_by_all_kills_count": kills_pooled_256.unsolved_by_all_kills_count,
        "kill_controls_pooled_256": kills_pooled_256,
        "kill_controls_matched_192_diagnostic": kills_matched_192_diag,
        "kill_controls_ood_64_diagnostic": kills_ood_64_diag,
        "stage2c_arms": Value::Null,
    }));

    if let Some(p) = cfg.out_path.parent() {
        fs::create_dir_all(p)?;
    }
    fs::write(&cfg.out_path, serde_json::to_string_pretty(&report)?)?;
    eprintln!(
        "[wave-w7-stage1a-eval] status={} | refs={}/{} rt={}/{} dev_eval_ov={} kills_256_max={:.1}% fam_max={:.1}% unsolved_kills={}/256 ({:.1}s CPU)",
        report["status"].as_str().unwrap_or("?"),
        hygiene.positive_control_passed,
        hygiene.positive_control_total,
        hygiene.red_team_matched,
        hygiene.red_team_total,
        dev_eval_overlap,
        kills_pooled_256.max_overall * 100.0,
        kills_pooled_256.max_single_family * 100.0,
        kills_pooled_256.unsolved_by_all_kills_count,
        t0.elapsed().as_secs_f64()
    );
    Ok(report)
}

// ===========================================================================
// 5. Fresh-OS-Process Child Reload Evaluator & Stage 2c Sealed EVAL_FRESH (256)
// ===========================================================================

#[cfg(not(feature = "cuda"))]
pub fn run_wave_w7_eval_child(_req_json_path: &Path) -> Result<Value> {
    bail!("wave-w7-eval-child requires --features cuda")
}

#[cfg(feature = "cuda")]
pub fn run_wave_w7_eval_child(req_json_path: &Path) -> Result<Value> {
    let t_total = Instant::now();
    let req: W7ChildEvalRequest = serde_json::from_str(
        &fs::read_to_string(req_json_path)
            .with_context(|| format!("read W7 child request {}", req_json_path.display()))?,
    )?;
    let (spec, _spec_sha) = W7Spec::load(&req.spec_path)?;

    let engine = SwarmGpuEngine::new(BackendMode::Cuda)
        .map_err(|e| anyhow::anyhow!("child cuda init: {e}"))?;
    let t_load = Instant::now();
    let mut model = ResidentQwen3Encoder::load_safetensors_dir(&engine, &req.model_dir, None)
        .map_err(|e| anyhow::anyhow!("child load Qwen3: {e}"))?;
    model
        .load_lm_head(&req.model_dir)
        .map_err(|e| anyhow::anyhow!("child load lm_head: {e}"))?;

    let mut blob_file_sha256: Option<String> = None;
    let loaded_sha = if let Some(ref blob_p) = req.weights_blob_path {
        let exp_sha = req.expected_weights_sha256.as_deref().ok_or_else(|| {
            anyhow::anyhow!("child weights_blob_path set without expected_weights_sha256")
        })?;
        blob_file_sha256 = Some(sha256_file_hex(blob_p)?);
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
        if rb_sha != exp_sha {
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
        let base_sha = readback.sha256_hex(&spec.base_model.base_rev_id);
        if let Some(ref exp_sha) = req.expected_weights_sha256
            && &base_sha != exp_sha
        {
            bail!("child base readback sha256 mismatch: {base_sha} != {exp_sha}");
        }
        base_sha
    };
    let child_load_secs = t_load.elapsed().as_secs_f64();

    // Full-vocab (151,936) bit-exact last-step logit SHA-256 + 8-token greedy parity on 16-full + 8-padded.
    let t_par = Instant::now();
    let par_toks = spec.base_model.reload_parity_decode_tokens;

    let mut parity_full_ok = true;
    let mut child_full16_hashes = Vec::new();
    let mut child_full16_tokens = Vec::new();
    if !req.parity_full_16_prompts.is_empty() {
        let logits16 =
            prefill_w7_logits_uniform_b16(&mut model, &spec, &req.parity_full_16_prompts)?;
        child_full16_hashes = logits16.iter().map(|l| sha256_f32_slice(l)).collect();
        if !req.parity_full_16_logits_sha256.is_empty()
            && (child_full16_hashes.len() != req.parity_full_16_logits_sha256.len()
                || child_full16_hashes
                    .iter()
                    .zip(req.parity_full_16_logits_sha256.iter())
                    .any(|(a, b)| a != b))
        {
            parity_full_ok = false;
        }
        let zeros = vec![0u64; req.parity_full_16_prompts.len()];
        let (dec16, _) = generate_w7_uniform_b16_with_cap(
            &mut model,
            &spec,
            &req.parity_full_16_prompts,
            par_toks,
            0.0,
            1.0,
            0,
            &zeros,
        )?;
        child_full16_tokens = dec16.into_iter().map(|d| d.token_ids).collect();
        if !req.parity_full_16_greedy_tokens.is_empty()
            && (child_full16_tokens.len() != req.parity_full_16_greedy_tokens.len()
                || child_full16_tokens
                    .iter()
                    .zip(req.parity_full_16_greedy_tokens.iter())
                    .any(|(a, b)| a != b))
        {
            parity_full_ok = false;
        }
    }

    let mut parity_padded8_ok = true;
    let mut child_pad8_hashes = Vec::new();
    let mut child_pad8_tokens = Vec::new();
    if !req.parity_padded_8_prompts.is_empty() {
        let logits8 =
            prefill_w7_logits_uniform_b16(&mut model, &spec, &req.parity_padded_8_prompts)?;
        child_pad8_hashes = logits8.iter().map(|l| sha256_f32_slice(l)).collect();
        if !req.parity_padded_8_logits_sha256.is_empty()
            && (child_pad8_hashes.len() != req.parity_padded_8_logits_sha256.len()
                || child_pad8_hashes
                    .iter()
                    .zip(req.parity_padded_8_logits_sha256.iter())
                    .any(|(a, b)| a != b))
        {
            parity_padded8_ok = false;
        }
        let zeros = vec![0u64; req.parity_padded_8_prompts.len()];
        let (dec8, _) = generate_w7_uniform_b16_with_cap(
            &mut model,
            &spec,
            &req.parity_padded_8_prompts,
            par_toks,
            0.0,
            1.0,
            0,
            &zeros,
        )?;
        child_pad8_tokens = dec8.into_iter().map(|d| d.token_ids).collect();
        if !req.parity_padded_8_greedy_tokens.is_empty()
            && (child_pad8_tokens.len() != req.parity_padded_8_greedy_tokens.len()
                || child_pad8_tokens
                    .iter()
                    .zip(req.parity_padded_8_greedy_tokens.iter())
                    .any(|(a, b)| a != b))
        {
            parity_padded8_ok = false;
        }
    }
    let parity_secs = t_par.elapsed().as_secs_f64();

    let eval_summary = match req.eval_mode.as_str() {
        "parity_only" => None,
        "install_40" => {
            let dev_train = build_w7_dev_train(&spec);
            let by_id: BTreeMap<&str, &W7Task> =
                dev_train.iter().map(|t| (t.id.as_str(), t)).collect();
            let mut refs = Vec::with_capacity(req.target_task_ids.len());
            for tid in &req.target_task_ids {
                let t = by_id
                    .get(tid.as_str())
                    .copied()
                    .ok_or_else(|| anyhow::anyhow!("child install_40 unknown task `{tid}`"))?;
                refs.push(t);
            }
            let (sum, _) =
                eval_w7_tasks_greedy_b16_with_raws(&mut model, &spec, &refs, &req.rustc_bin)?;
            Some(sum)
        }
        "eval_fresh_256" | "eval_arm" => {
            let (eval_all_256, _, _) = build_w7_eval_fresh(&spec);
            let refs: Vec<&W7Task> = eval_all_256.iter().collect();
            let (sum, _) =
                eval_w7_tasks_greedy_b16_with_raws(&mut model, &spec, &refs, &req.rustc_bin)?;
            Some(sum)
        }
        other => bail!("unknown W7 child eval_mode `{other}`"),
    };

    let (oof_passed, oof_gpu_secs) = if req.run_oof_200 {
        let probes = build_w3_oof_200();
        let (p, gs) =
            eval_oof_200_qwen3_raw(&mut model, &probes, spec.base_model.uniform_batch_size)?;
        (Some(p), gs)
    } else {
        (None, 0.0)
    };

    let eval_gpu_secs = eval_summary.as_ref().map(|s| s.gpu_secs).unwrap_or(0.0);
    let active_gpu_secs = parity_secs + eval_gpu_secs + oof_gpu_secs;
    let total_worker_secs = child_load_secs + active_gpu_secs;

    let report = sort_json_value(&json!({
        "arm_name": req.arm_name,
        "eval_mode": req.eval_mode,
        "pid": std::process::id(),
        "host": current_hostname(),
        "loaded_weights_sha256": loaded_sha,
        "blob_file_sha256": blob_file_sha256,
        "parity_full_16_exact": parity_full_ok,
        "parity_padded_8_exact": parity_padded8_ok,
        "parity_exact": parity_full_ok && parity_padded8_ok,
        "max_abs_logit_diff": if parity_full_ok && parity_padded8_ok { json!(0.0) } else { Value::Null },
        "parity_full_16_logits_sha256": child_full16_hashes,
        "parity_full_16_greedy_tokens": child_full16_tokens,
        "parity_padded_8_logits_sha256": child_pad8_hashes,
        "parity_padded_8_greedy_tokens": child_pad8_tokens,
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
fn spawn_w7_eval_child(req: &W7ChildEvalRequest, work_dir: &Path) -> Result<Value> {
    fs::create_dir_all(work_dir)?;
    let req_path = work_dir.join(format!("child_req_{}.json", req.arm_name));
    fs::write(&req_path, serde_json::to_string_pretty(req)?)?;
    let exe = std::env::current_exe()?;
    let status = Command::new(exe)
        .args(["wave-w7-eval-child", "--request"])
        .arg(&req_path)
        .status()
        .context("spawn wave-w7-eval-child")?;
    if !status.success() {
        bail!(
            "wave-w7-eval-child failed for `{}` with status {}",
            req.arm_name,
            status
        );
    }
    let val: Value = serde_json::from_str(&fs::read_to_string(&req.out_json_path)?)?;
    Ok(val)
}

#[derive(Debug, Clone)]
pub struct WaveW7Stage2cConfig {
    pub enable_experiment: bool,
    pub spec_path: PathBuf,
    pub stage2b_receipt: PathBuf,
    pub stage1a_eval_receipt: PathBuf,
    pub model_dir: PathBuf,
    pub rustc_bin: String,
    pub work_dir: PathBuf,
    pub out_path: PathBuf,
    pub allow_dirty_git: bool,
}

#[cfg(not(feature = "cuda"))]
pub fn run_wave_w7_stage2c(_cfg: &WaveW7Stage2cConfig) -> Result<Value> {
    bail!("wave-w7-stage2c requires --features cuda")
}

#[cfg(feature = "cuda")]
pub fn run_wave_w7_stage2c(cfg: &WaveW7Stage2cConfig) -> Result<Value> {
    if !cfg.enable_experiment {
        bail!("Wave W7 is default-off: pass --enable-experiment");
    }
    let (spec, spec_sha) = W7Spec::load(&cfg.spec_path)?;
    let (git_commit, git_tree_clean) = git_head_and_clean(None);
    let binary_sha = binary_sha256_hex();
    let tok_sha = sha256_file_hex(&cfg.model_dir.join("tokenizer.json")).unwrap_or_default();

    // 1. Strictly verify BOTH Stage 2b and Stage 1a-EVAL prereq receipts (with hash-chain link).
    let (hdr_2b, sha_2b, val_2b) = verify_prereq_receipt_header(
        &cfg.stage2b_receipt,
        "stage2b",
        &spec_sha,
        Some(&binary_sha),
        None,
        Some(&tok_sha),
        None,
        !cfg.allow_dirty_git,
    )?;
    let (hdr_1ae, sha_1ae, val_1ae) = verify_prereq_receipt_header(
        &cfg.stage1a_eval_receipt,
        "stage1a-eval",
        &spec_sha,
        Some(&binary_sha),
        hdr_2b.model_sha256.as_deref(),
        Some(&tok_sha),
        Some(&sha_2b),
        !cfg.allow_dirty_git,
    )?;

    let manifest_2b: W7Stage2bManifest = serde_json::from_value(val_2b.clone())
        .context("VOID_PREREQ_RECEIPT_INVALID: decode W7Stage2bManifest")?;
    let verified_blobs = verify_frozen_arm_blobs_on_disk(&manifest_2b, &val_2b)?;

    // 2. Enforce 1.15x VAL launch gate BEFORE touching EVAL GPU!
    let proj_2c = val_2b
        .get("pre_stage2c_launch_gate")
        .and_then(|g| g.get("projected_val_worker_secs"))
        .and_then(Value::as_f64)
        .unwrap_or_else(|| project_stage2c_val_worker_secs(&spec, None, None));
    if spec.budgets.launch_gate_safety_factor * proj_2c
        > spec.budgets.wave_cumulative_val_worker_cap_secs_lte
    {
        bail!(
            "VOID_BUDGET_EXCEEDED: pre-Stage-2c VAL launch gate exceeded ({:.1}s > {:.1}s)",
            spec.budgets.launch_gate_safety_factor * proj_2c,
            spec.budgets.wave_cumulative_val_worker_cap_secs_lte
        );
    }

    let (eval_all_256, _eval_matched_192, _eval_ood_64) = build_w7_eval_fresh(&spec);
    let eval_pool_sha = hash_w7_task_pool(&eval_all_256);
    if eval_pool_sha != hdr_1ae.split_pool_sha256 {
        bail!(
            "VOID_PREREQ_RECEIPT_INVALID: EVAL_FRESH pool sha256 mismatch ({eval_pool_sha} != {})",
            hdr_1ae.split_pool_sha256
        );
    }

    // 3. Spawn 4 fresh OS child processes in canonical batch-16 order on canonical host.
    let mut arm_outs: BTreeMap<String, Value> = BTreeMap::new();
    let mut child_pids: BTreeSet<u64> = BTreeSet::new();
    let mut stage2c_active_gpu_secs = 0.0f64;
    let mut stage2c_val_worker_secs = 0.0f64;

    let arm_order = [
        "arm_1_G0_base",
        "arm_2_G1_verified",
        "arm_3_G1_system2_ablated",
        "arm_4_G1_shuffled_placebo",
    ];
    for arm_name in arm_order {
        let req = if arm_name == "arm_1_G0_base" {
            W7ChildEvalRequest {
                arm_name: arm_name.to_string(),
                spec_path: cfg.spec_path.clone(),
                model_dir: cfg.model_dir.clone(),
                weights_blob_path: None,
                expected_weights_sha256: hdr_2b.model_sha256.clone(),
                rustc_bin: cfg.rustc_bin.clone(),
                eval_mode: "eval_fresh_256".to_string(),
                target_task_ids: Vec::new(),
                parity_full_16_prompts: Vec::new(),
                parity_full_16_logits_sha256: Vec::new(),
                parity_full_16_greedy_tokens: Vec::new(),
                parity_padded_8_prompts: Vec::new(),
                parity_padded_8_logits_sha256: Vec::new(),
                parity_padded_8_greedy_tokens: Vec::new(),
                run_oof_200: true,
                out_json_path: cfg.work_dir.join(format!("stage2c_{arm_name}.json")),
            }
        } else {
            let bm = &manifest_2b.arm_blobs[arm_name];
            W7ChildEvalRequest {
                arm_name: arm_name.to_string(),
                spec_path: cfg.spec_path.clone(),
                model_dir: cfg.model_dir.clone(),
                weights_blob_path: Some(PathBuf::from(&bm.blob_path)),
                expected_weights_sha256: Some(bm.weights_sha256.clone()),
                rustc_bin: cfg.rustc_bin.clone(),
                eval_mode: "eval_fresh_256".to_string(),
                target_task_ids: Vec::new(),
                parity_full_16_prompts: manifest_2b.parity_full_16_prompts.clone(),
                parity_full_16_logits_sha256: bm.parity_full_16_logits_sha256.clone(),
                parity_full_16_greedy_tokens: bm.parity_full_16_greedy_tokens.clone(),
                parity_padded_8_prompts: manifest_2b.parity_padded_8_prompts.clone(),
                parity_padded_8_logits_sha256: bm.parity_padded_8_logits_sha256.clone(),
                parity_padded_8_greedy_tokens: bm.parity_padded_8_greedy_tokens.clone(),
                run_oof_200: true,
                out_json_path: cfg.work_dir.join(format!("stage2c_{arm_name}.json")),
            }
        };

        let res = spawn_w7_eval_child(&req, &cfg.work_dir)?;
        if let Some(pid) = res.get("pid").and_then(Value::as_u64) {
            child_pids.insert(pid);
        }
        stage2c_active_gpu_secs += res
            .get("active_gpu_secs")
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        stage2c_val_worker_secs += res
            .get("total_worker_secs")
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
        arm_outs.insert(arm_name.to_string(), res);
    }

    // 4. Parse all 4 arm summaries & compute ALL Rev 5 statistical tests via `crate::w6_ladder::stats::*`.
    let parse_summary = |name: &str| -> Result<W7BatchEvalSummary> {
        let sum: W7BatchEvalSummary =
            serde_json::from_value(arm_outs[name]["eval_summary"].clone())?;
        if sum.rows.len() != eval_all_256.len() {
            bail!(
                "VOID_HARNESS_DEFECT: {name} returned {} rows, expected {}",
                sum.rows.len(),
                eval_all_256.len()
            );
        }
        for (row, task) in sum.rows.iter().zip(eval_all_256.iter()) {
            if row.task_id != task.id {
                bail!(
                    "VOID_HARNESS_DEFECT: {name} task alignment mismatch ({} != {})",
                    row.task_id,
                    task.id
                );
            }
        }
        Ok(sum)
    };

    let s1 = parse_summary("arm_1_G0_base")?;
    let s2 = parse_summary("arm_2_G1_verified")?;
    let s3 = parse_summary("arm_3_G1_system2_ablated")?;
    let s4 = parse_summary("arm_4_G1_shuffled_placebo")?;

    let p1: Vec<bool> = s1.rows.iter().map(|r| r.passed).collect();
    let p2: Vec<bool> = s2.rows.iter().map(|r| r.passed).collect();
    let p3: Vec<bool> = s3.rows.iter().map(|r| r.passed).collect();
    let p4: Vec<bool> = s4.rows.iter().map(|r| r.passed).collect();

    // Primary pooled 256 contrasts + diagnostics
    let st_2v1 = compute_w6_paired_stats(&p2, &p1);
    let st_2v3 = compute_w6_paired_stats(&p2, &p3);
    let st_2v4 = compute_w6_paired_stats(&p2, &p4);
    let st_3v1 = compute_w6_paired_stats(&p3, &p1);
    let st_4v1 = compute_w6_paired_stats(&p4, &p1);

    // Matched_192 vs OOD_64 slices
    let mut p1_matched = Vec::new();
    let mut p2_matched = Vec::new();
    let mut p1_ood = Vec::new();
    let mut p2_ood = Vec::new();
    for (i, t) in eval_all_256.iter().enumerate() {
        if t.struct_key.is_ood_struct() {
            p1_ood.push(p1[i]);
            p2_ood.push(p2[i]);
        } else {
            p1_matched.push(p1[i]);
            p2_matched.push(p2[i]);
        }
    }
    let st_2v1_matched_192 = compute_w6_paired_stats(&p2_matched, &p1_matched);
    let st_2v1_ood_64 = compute_w6_paired_stats(&p2_ood, &p1_ood);
    let eval_matched_g0_solves = p1_matched.iter().filter(|&&b| b).count();
    let eval_ood_struct_net = st_2v1_ood_64.net_diff;

    // Unsolved-by-all-kills subset (`unsolved_by_all_kills: Vec<bool>` from Stage 1a-EVAL)
    let unsolved_by_all_kills: Vec<bool> =
        serde_json::from_value(val_1ae["unsolved_by_all_kills"].clone())
            .context("parse unsolved_by_all_kills from Stage 1a-EVAL receipt")?;
    if unsolved_by_all_kills.len() != eval_all_256.len() {
        bail!(
            "VOID_PREREQ_RECEIPT_INVALID: unsolved_by_all_kills len {} != {}",
            unsolved_by_all_kills.len(),
            eval_all_256.len()
        );
    }
    let mut p1_unkill = Vec::new();
    let mut p2_unkill = Vec::new();
    for (i, &is_unkill) in unsolved_by_all_kills.iter().enumerate() {
        if is_unkill {
            p1_unkill.push(p1[i]);
            p2_unkill.push(p2[i]);
        }
    }
    let st_2v1_unsolved_by_all_kills = compute_w6_paired_stats(&p2_unkill, &p1_unkill);

    // 10,000-iter cell sign-flip permutation test over `(family, struct_key)` cells
    let mut cell_nets_map: BTreeMap<String, i64> = BTreeMap::new();
    for (i, t) in eval_all_256.iter().enumerate() {
        let d = i64::from(p2[i]) - i64::from(p1[i]);
        *cell_nets_map.entry(t.cell_key()).or_insert(0) += d;
    }
    let cell_nets: Vec<i64> = cell_nets_map.values().copied().collect();
    let cell_perm_p1 = cell_sign_flip_permutation_p1(
        &cell_nets,
        spec.gates.eval_cell_permutation_iters,
        spec.gates.eval_cell_permutation_seed,
    );

    // Per-family breadth + LOFO jackknife
    let fams: Vec<W6Family> = eval_all_256.iter().map(|t| t.family).collect();
    let breadth = compute_w6_family_breadth(&fams, &p2, &p1);

    // Descriptive 3-state transition matrix (`compile_fail <-> compiled_fail <-> pass`)
    let c1: Vec<&str> = s1.rows.iter().map(|r| r.error_code.as_str()).collect();
    let c2: Vec<&str> = s2.rows.iter().map(|r| r.error_code.as_str()).collect();
    let trans_2v1 = compute_three_state_transition_matrix(&c2, &c1);

    // Fresh-reloaded `OOF_200` retention across all 4 arms
    let oof1: Vec<bool> =
        serde_json::from_value(arm_outs["arm_1_G0_base"]["oof_200_passed"].clone())?;
    let oof2: Vec<bool> =
        serde_json::from_value(arm_outs["arm_2_G1_verified"]["oof_200_passed"].clone())?;
    let oof3: Vec<bool> =
        serde_json::from_value(arm_outs["arm_3_G1_system2_ablated"]["oof_200_passed"].clone())?;
    let oof4: Vec<bool> =
        serde_json::from_value(arm_outs["arm_4_G1_shuffled_placebo"]["oof_200_passed"].clone())?;
    let oof1_solved = oof1.iter().filter(|&&b| b).count();
    let oof2_solved = oof2.iter().filter(|&&b| b).count();
    let oof3_solved = oof3.iter().filter(|&&b| b).count();
    let oof4_solved = oof4.iter().filter(|&&b| b).count();
    let oof2_gross = oof1
        .iter()
        .zip(oof2.iter())
        .filter(|&(&b, &a)| b && !a)
        .count();
    let oof2_net = (oof2_solved as i64) - (oof1_solved as i64);
    let oof3_gross = oof1
        .iter()
        .zip(oof3.iter())
        .filter(|&(&b, &a)| b && !a)
        .count();
    let oof4_gross = oof1
        .iter()
        .zip(oof4.iter())
        .filter(|&(&b, &a)| b && !a)
        .count();

    let all_reloads_exact = arm_outs.values().all(|v| {
        v.get("parity_exact")
            .and_then(Value::as_bool)
            .unwrap_or(false)
    }) && child_pids.len() == arm_order.len();

    // 5. Evaluate Rev 5 Dual Verdict (`run_validity` + unmasked `scientific_verdict` -> `final_decision`).
    let ir_2b = &val_2b["install_and_retention"];
    let v_inputs = W7VerdictInputs {
        actual_dev_worker_secs: hdr_2b.cumulative_dev_worker_secs,
        actual_val_worker_secs: stage2c_val_worker_secs,
        pre_launch_val_checked: true,
        projected_val_worker_secs: proj_2c,
        prereq_receipt_valid: true,
        hygiene_passed: true,
        positive_control_pass_rate: 1.0,
        red_team_exact_code_rate: 1.0,
        arm_1_oof_200_solved: Some(oof1_solved),
        base_model_decode_checked: true,
        base_forbidden_raw_think_token_count: s1.forbidden_think_token_count,
        base_smoke_length_stopped_count: 0,
        base_max_length_stopped_rate: s1.length_stopped_rate,
        base_length_stopped_gate_failed: s1.length_stopped_rate
            > spec.gates.base_max_length_stopped_rate_lte,
        stage1b2_checked: true,
        stage1b2_smoke_merge_wiring_and_reload_parity_passed: all_reloads_exact,
        eval_fresh_kill_max_overall: val_1ae
            .get("kill_controls_pooled_256")
            .and_then(|k| k.get("max_overall"))
            .and_then(Value::as_f64),
        eval_fresh_kill_max_single_family: val_1ae
            .get("kill_controls_pooled_256")
            .and_then(|k| k.get("max_single_family"))
            .and_then(Value::as_f64),
        eval_matched_g0_solves: Some(eval_matched_g0_solves),
        pre_train_pure_miss_aggregate_mean_nll: ir_2b
            .get("pre_train_pure_miss_mean_nll")
            .and_then(Value::as_f64),
        arm4_matching_checked: true,
        arm4_complete_bipartite_matching_exists: true,
        stage2b_completed: true,
        post_merge_pure_miss_nll_drop_frac: ir_2b
            .get("post_merge_pure_miss_nll_drop_frac")
            .and_then(Value::as_f64),
        post_merge_exposed_install_rate: ir_2b
            .get("post_merge_exposed_install_rate")
            .and_then(Value::as_f64),
        arm2_full_dose_base_minus_lora_nll: ir_2b
            .get("arm2_base_minus_lora_nll")
            .and_then(Value::as_f64),
        arm2_full_dose_relative_merge_fidelity_err: ir_2b
            .get("arm2_relative_merge_fidelity_err")
            .and_then(Value::as_f64),
        arm_2_oof_200_gross_losses: Some(oof2_gross),
        arm_2_oof_200_net_delta: Some(oof2_net),
        stage2c_completed: true,
        arm2_vs_arm1_net_gain: st_2v1.net_diff,
        arm2_vs_arm1_newcombe_ci95_hi_tasks: st_2v1.newcombe_ci95_hi_tasks,
        arm2_vs_arm1_unsolved_by_all_kills_net: st_2v1_unsolved_by_all_kills.net_diff,
        arm2_vs_arm1_mcnemar_p2: st_2v1.mcnemar_p2,
        arm2_vs_arm1_mcnemar_p1: st_2v1.mcnemar_p1,
        arm2_vs_arm1_cp95_win_lo: st_2v1.cp95_conditional_win_lo,
        arm2_vs_arm1_cell_perm_p1: cell_perm_p1,
        eval_positive_families: breadth.positive_families,
        eval_negative_families: breadth.negative_families,
        eval_lofo_all_positive: breadth.lofo_all_positive,
        eval_ood_struct_net,
        arm2_vs_arm3_net_gain: st_2v3.net_diff,
        arm2_vs_arm3_newcombe_ci95_hi_tasks: st_2v3.newcombe_ci95_hi_tasks,
        arm2_vs_arm3_mcnemar_p1: st_2v3.mcnemar_p1,
        arm2_vs_arm4_net_gain: st_2v4.net_diff,
        arm2_vs_arm4_newcombe_ci95_hi_tasks: st_2v4.newcombe_ci95_hi_tasks,
        arm2_vs_arm4_mcnemar_p1: st_2v4.mcnemar_p1,
        ..W7VerdictInputs::default()
    };

    let dual_verdict = evaluate_w7_dual_verdict(&spec, &v_inputs);
    let within_val_cap =
        stage2c_val_worker_secs <= spec.budgets.wave_cumulative_val_worker_cap_secs_lte;

    let receipt = W7ReceiptHeader {
        stage: "stage2c".to_string(),
        spec_sha256: spec_sha,
        git_commit,
        git_tree_clean,
        binary_sha256: binary_sha,
        model_sha256: hdr_2b.model_sha256,
        tokenizer_sha256: tok_sha,
        split_pool_sha256: eval_pool_sha,
        prev_receipt_sha256: Some(sha_1ae),
        stage_passed: dual_verdict.final_decision == "ADVANCE_TO_SPRINT24_G2",
        within_launch_gate: within_val_cap,
        stage_active_gpu_secs: stage2c_active_gpu_secs,
        stage_total_worker_secs: stage2c_val_worker_secs,
        cumulative_dev_worker_secs: hdr_2b.cumulative_dev_worker_secs,
        cumulative_val_worker_secs: stage2c_val_worker_secs,
    };

    let report = sort_json_value(&json!({
        "format": "rwkv-clm-wave-w7-stage2c/1",
        "receipt": receipt,
        "run_validity": dual_verdict.run_validity,
        "scientific_verdict": dual_verdict.scientific_verdict,
        "final_decision": dual_verdict.final_decision,
        "verdict": dual_verdict,
        "verdict_inputs": v_inputs,
        "verified_frozen_arm_blobs": verified_blobs,
        "fresh_process_pids": child_pids.into_iter().collect::<Vec<_>>(),
        "all_reloads_parity_exact": all_reloads_exact,
        "paired_comparisons": {
            "arm2_vs_arm1_pooled_256": st_2v1,
            "arm2_vs_arm1_matched_192": st_2v1_matched_192,
            "arm2_vs_arm1_ood_64": st_2v1_ood_64,
            "arm2_vs_arm1_unsolved_by_all_kills": st_2v1_unsolved_by_all_kills,
            "arm2_vs_arm3_pooled_256": st_2v3,
            "arm2_vs_arm4_pooled_256": st_2v4,
            "arm3_vs_arm1_pooled_256": st_3v1,
            "arm4_vs_arm1_pooled_256": st_4v1,
        },
        "cell_permutation": {
            "cells_count": cell_nets.len(),
            "iters": spec.gates.eval_cell_permutation_iters,
            "seed": spec.gates.eval_cell_permutation_seed,
            "p1": cell_perm_p1,
        },
        "family_breadth": breadth,
        "three_state_transition_arm2_vs_arm1": trans_2v1,
        "eval_matched_192_g0_solves": eval_matched_g0_solves,
        "eval_ood_64_net_gain": eval_ood_struct_net,
        "oof_200_retention": {
            "arm1_solved": oof1_solved,
            "arm2_solved": oof2_solved,
            "arm2_gross_losses": oof2_gross,
            "arm2_net_delta": oof2_net,
            "arm3_solved": oof3_solved,
            "arm3_gross_losses": oof3_gross,
            "arm4_solved": oof4_solved,
            "arm4_gross_losses": oof4_gross,
        },
        "arms": arm_outs,
    }));

    if let Some(p) = cfg.out_path.parent() {
        fs::create_dir_all(p)?;
    }
    fs::write(&cfg.out_path, serde_json::to_string_pretty(&report)?)?;

    eprintln!(
        "[wave-w7-stage2c] FINAL={} (validity={}, sci={:?}) | arm1={}/256 arm2={}/256 arm3={}/256 arm4={}/256 | net={:+} p2={:.4} p1={:.4} p_cell={:.4} ood_net={:+} unkill_net={:+} oof2={}/200 (gross={}) val_worker={:.1}s",
        dual_verdict.final_decision,
        dual_verdict.run_validity,
        dual_verdict.scientific_verdict,
        s1.solved,
        s2.solved,
        s3.solved,
        s4.solved,
        st_2v1.net_diff,
        st_2v1.mcnemar_p2,
        st_2v1.mcnemar_p1,
        cell_perm_p1,
        eval_ood_struct_net,
        st_2v1_unsolved_by_all_kills.net_diff,
        oof2_solved,
        oof2_gross,
        stage2c_val_worker_secs
    );
    Ok(report)
}

// ===========================================================================
// CPU Unit Tests (Sharding, Non-Singleton Exact-40 Selection, Budget Formulas)
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weight_rsi_w7::DEFAULT_W7_SPEC_PATH;

    fn load_rev5_spec() -> W7Spec {
        let manifest_rel = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../docs/prereg/sprint23_wave_w7_rustcore8_spec.json");
        let p = if manifest_rel.exists() {
            manifest_rel
        } else {
            PathBuf::from(DEFAULT_W7_SPEC_PATH)
        };
        let (spec, _) = W7Spec::load(&p).expect("load Rev 5 W7 spec");
        spec
    }

    #[test]
    fn test_shard_w7_dev_train_balanced_3_shards() {
        let spec = load_rev5_spec();
        let dev_train = build_w7_dev_train(&spec);
        assert_eq!(dev_train.len(), 256);

        let mut union = BTreeSet::new();
        let mut sizes = Vec::new();
        for s in 0..3 {
            let idxs = shard_w7_dev_train_indices(&dev_train, s, 3);
            sizes.push(idxs.len());
            let mut per_fam: BTreeMap<&str, usize> = BTreeMap::new();
            for &i in &idxs {
                assert!(union.insert(i), "duplicate index {i} across shards");
                *per_fam.entry(dev_train[i].family.code()).or_insert(0) += 1;
            }
            assert_eq!(per_fam.len(), 8);
            for (&fam, &cnt) in &per_fam {
                assert!(
                    (10..=11).contains(&cnt),
                    "shard {s} family {fam} unbalanced: {cnt}"
                );
            }
        }
        assert_eq!(union.len(), 256);
        assert_eq!(sizes, vec![85, 86, 85]);
    }

    #[test]
    fn test_select_w7_exposed_non_singleton_exact_40_zero_singletons() {
        let mut recs = Vec::new();
        let mut idx = 0usize;
        // 8 families x 2 sigs = 16 strata:
        // Make F01_sigB a singleton (count=1 -> MUST be excluded!)
        // Make F02_sigB count=2 (borderline pair -> if selected, MUST select both!)
        // Give all other strata 4 verified discoveries -> 14*4 + 2 = 58 eligible non-singleton.
        for fam in W6Family::ALL {
            for sig in ["sigA", "sigB"] {
                let count = match (fam.code(), sig) {
                    ("F01", "sigB") => 1,
                    ("F02", "sigB") => 2,
                    _ => 4,
                };
                for k in 0..count {
                    recs.push(W7DiscoveryRecord {
                        task_id: format!("t_{}_{}_{:02}_{:03}", fam.code(), sig, k, idx),
                        family: fam.code().to_string(),
                        sig_class: sig.to_string(),
                        struct_key: "s0_c0_x3".to_string(),
                        fn_name: "f".to_string(),
                        solved: true,
                        solved_round: Some(1),
                        pre_repair_error_code: "E_RUST_PUBLIC_TEST_FAILED".to_string(),
                        verified_fenced_solution: Some("```rust\npub fn f() {}\n```".to_string()),
                        rounds_used: 1,
                        noop_repair_draws: 0,
                        total_repair_draws: 1,
                        forbidden_think_tokens: 0,
                        length_stopped_draws: 0,
                        total_draws: 1,
                    });
                    idx += 1;
                }
            }
        }

        let (selected, elig_tot, elig_fams, excl_sing) =
            select_w7_exposed_non_singleton_discoveries(&recs, 40);
        assert_eq!(excl_sing, 1);
        assert_eq!(elig_tot, 58);
        assert_eq!(elig_fams, 8);
        assert_eq!(selected.len(), 40);

        let mut stratum_counts: BTreeMap<(String, String), usize> = BTreeMap::new();
        for r in &selected {
            assert_ne!((r.family.as_str(), r.sig_class.as_str()), ("F01", "sigB"));
            *stratum_counts
                .entry((r.family.clone(), r.sig_class.clone()))
                .or_insert(0) += 1;
        }
        for ((fam, sig), cnt) in &stratum_counts {
            assert!(
                *cnt >= 2,
                "selected stratum ({fam}, {sig}) became a singleton (cnt={cnt})"
            );
        }
    }

    #[test]
    fn test_rev5_budget_projection_anchors() {
        let spec = load_rev5_spec();
        let proj_2b = project_stage2b_worker_secs(&spec, None);
        let proj_2c = project_stage2c_val_worker_secs(&spec, None, None);
        assert!(
            (proj_2b - 2164.0).abs() < 1e-6,
            "Stage 2b conservative projection mismatch: {proj_2b}"
        );
        assert!(
            (proj_2c - 3224.8).abs() < 1e-6,
            "Stage 2c conservative projection mismatch: {proj_2c}"
        );
    }
}
