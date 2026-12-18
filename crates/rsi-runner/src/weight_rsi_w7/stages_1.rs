#![forbid(unsafe_code)]

//! Sprint 23 Flagship Wave `W7` (`RustCore-8 v3 x12`, `docs/prereg/sprint23_wave_w7_rustcore8_spec.json`,
//! Rev 5) — Shared GPU generation/evaluation/3-round-repair helpers and Stage 1 runners:
//! - Stage 1a-DEV (`0s` GPU): DEV-only hygiene, exact token bounds, `100%` positive controls,
//!   `12/12` red-team exact error codes, and 5-arm kill controls on pooled `DEV_TRAIN (256)`.
//! - Stage 1b-1 (`<= 90s` active GPU, `<= 160s` total worker): `DEV_SMOKE (8)` padded `b16` live
//!   smoke + positive control + base weight SHA-256 custody.
//! - Stage 1b-2 (`<= 500s` total worker): `OOF_200` floor, `16`-seed sampler canary, named `4`-step
//!   `ga=4` BF16 smoke merge wiring check, bit-exact base restore, and fresh-OS-process full-vocab
//!   `16 + 8` reload parity verification.
//! - Stage 1c (`<= 1150s` active GPU, `<= 1250s` total worker): `CALIB_64` `G0` band, `3`-round
//!   feedback+anti-copy repair recovery (`NO R0 blind`), `N=64` distinctness, and Stage 2a `1.15x`
//!   DEV launch gate.

use crate::backend::sort_json_value;
use crate::weight_rsi_w7::{
    W7ReceiptHeader, W7Spec, W7VerdictInputs, binary_sha256_hex, build_w7_calib_64,
    build_w7_dev_smoke, build_w7_dev_train, evaluate_w7_dual_verdict, git_head_and_clean,
    hash_w7_task_pool, run_w7_hygiene_audit, run_w7_kill_controls, sha256_file_hex,
};
use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[cfg(feature = "cuda")]
use crate::pnull_oof_stress_w3::build_w3_oof_200;
#[cfg(feature = "cuda")]
use crate::w5_tasks::extract_fenced_rust_block;
#[cfg(feature = "cuda")]
use crate::w6_ladder::stats::clopper_pearson_95;
#[cfg(feature = "cuda")]
use crate::w7_rustcore::probe::{build_w7_repair_prompt, normalize_rust};
#[cfg(feature = "cuda")]
use crate::w7_rustcore::{W7_PUB_COUNT, W7Task, W7VerifyOutcome, verify_w7_candidate};
#[cfg(feature = "cuda")]
use crate::weight_pilot_w5::eval_oof_200_qwen3_raw;
#[cfg(feature = "cuda")]
use crate::weight_rsi_w6::audit_raw_token_ids;
#[cfg(feature = "cuda")]
use crate::weight_rsi_w7::{
    W7ChildEvalRequest, W7DiscoveryRecord, W7TaskEvalRow, verify_prereq_receipt_header,
};
#[cfg(feature = "cuda")]
use anyhow::Context;
#[cfg(feature = "cuda")]
use rayon::prelude::*;
#[cfg(feature = "cuda")]
use std::collections::BTreeSet;
#[cfg(feature = "cuda")]
use std::process::Command;
#[cfg(feature = "cuda")]
use swarm_cuda::deep_qwen3_engine::{
    Qwen3DeepLoraConfig, cache_qwen3_prefix_samples, eval_qwen3_cached_samples_nll,
    eval_qwen3_lora_cached_nll, merge_qwen3_lora_into_model,
    train_qwen3_deep_lora_scheduled_rust_cuda,
};
#[cfg(feature = "cuda")]
use swarm_cuda::deep_weight_engine::TrainingSample;
#[cfg(feature = "cuda")]
use swarm_cuda::{
    BackendMode, Qwen3BatchGenOutput, Qwen3StopReason, Qwen3UpperWeightsSnapshot,
    ResidentQwen3Encoder, SwarmGpuEngine,
};

// ===========================================================================
// Shared Types, Hashing & Projection Helpers
// ===========================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W7BatchEvalSummary {
    pub total: usize,
    pub solved: usize,
    pub pass_rate: f64,
    pub pub_all_passed: usize,
    pub p_hid_given_pub: f64,
    pub length_stopped_count: usize,
    pub length_stopped_rate: f64,
    pub forbidden_think_token_count: usize,
    pub unexpected_special_token_count: usize,
    pub fenced_format_rate: f64,
    pub total_generated_tokens: usize,
    pub mean_generated_tokens: f64,
    pub active_gpu_secs: f64,
    pub cpu_verify_secs: f64,
    pub tokens_per_sec: f64,
    pub per_family: BTreeMap<String, (usize, usize)>,
    pub error_histogram: BTreeMap<String, usize>,
}

/// Deterministic SHA-256 hex digest over raw IEEE-754 little-endian `f32` bit patterns.
pub fn sha256_f32_slice(v: &[f32]) -> String {
    let mut h = Sha256::new();
    for &x in v {
        h.update(x.to_bits().to_le_bytes());
    }
    format!("{:x}", h.finalize())
}

fn resolve_tokenizer_file(path: &Path) -> PathBuf {
    if path.is_dir() {
        path.join("tokenizer.json")
    } else {
        path.to_path_buf()
    }
}

/// Project remaining Stage 2a + Stage 2b DEV worker-seconds strictly from measured Stage 1c unit
/// rates (`g0_secs_per_task`, `rec3_secs_per_miss`), observed warm-load floor, and
/// `spec.budgets.anchor_unit_rates`.
///
/// Returns `(proj_2a, proj_2b, proj_remaining_dev)`.
pub fn compute_w7_stage2ab_dev_projection(
    spec: &W7Spec,
    measured_warm_load_secs: f64,
    g0_secs_per_task: f64,
    rec3_secs_per_miss: f64,
) -> (f64, f64, f64) {
    let anchor = |key: &str, fallback: f64| -> f64 {
        spec.budgets
            .anchor_unit_rates
            .get(key)
            .copied()
            .unwrap_or(fallback)
    };
    let warm_load_rate =
        measured_warm_load_secs.max(anchor("warm_load_no_snapshot_conservative", 35.0));
    let n_workers_2a = spec.budgets.spark_workers_stage2a.len().max(1) as f64;
    let dev_train_n = spec.benchmark.splits.dev_train_total as f64;
    let max_misses_2a = spec.system2_discovery.max_misses_searched_dev_train as f64;

    let proj_2a = n_workers_2a * warm_load_rate
        + dev_train_n * g0_secs_per_task
        + max_misses_2a * rec3_secs_per_miss;

    let base_load_sha_rate = anchor("base_load_plus_snapshot_sha_conservative", 65.0);
    let oof_rate = anchor("oof_200_secs_conservative", 10.0);
    let pca_rate = anchor("pca_anchor_36_secs_conservative", 10.0);
    let rep16_rate = anchor("replay_self_16_secs_conservative", 45.0);
    let prefix_cache_rate = anchor("stage2b_prefix_cache_per_arm_conservative", 15.0);
    let step_ga8_rate = anchor("train_ga8_seq1808_secs_per_step_conservative", 17.0);
    let nll_eval_rate = anchor("stage2b_lora_plus_merged_nll_per_arm_conservative", 15.0);
    let merge_save_rate = anchor("merge_plus_snapshot_sha_blob_save_conservative", 90.0);
    let unique_coding_n = spec.lora_consolidation.unique_coding_tasks_exact as f64;
    let max_steps_per_arm = spec.lora_consolidation.max_steps as f64;

    let proj_2b = base_load_sha_rate
        + 4.0 * oof_rate
        + pca_rate
        + rep16_rate
        + unique_coding_n * g0_secs_per_task
        + 3.0 * prefix_cache_rate
        + 3.0 * max_steps_per_arm * step_ga8_rate
        + 3.0 * nll_eval_rate
        + 3.0 * merge_save_rate
        + unique_coding_n * g0_secs_per_task;

    (proj_2a, proj_2b, proj_2a + proj_2b)
}

#[cfg(feature = "cuda")]
fn dummy_pad_prompt_for(spec: &W7Spec) -> String {
    let base = spec.to_w6_compat_base_fields();
    format!(
        "<|im_start|>user\n1+1=<|im_end|>\n{}",
        base.prompt_suffix_required
    )
}

/// Uniform-batch-16 generation with an explicit token cap (used internally for the `8`-token
/// reload-parity check; all benchmark/discovery calls go through `generate_w7_uniform_b16` which
/// pins `spec.benchmark.max_answer_tokens`).
#[cfg(feature = "cuda")]
#[allow(clippy::too_many_arguments)]
pub fn generate_w7_uniform_b16_with_cap(
    model: &mut ResidentQwen3Encoder,
    spec: &W7Spec,
    prompts: &[String],
    max_toks: usize,
    temp: f32,
    top_p: f32,
    top_k: usize,
    seeds: &[u64],
) -> Result<(Vec<Qwen3BatchGenOutput>, f64)> {
    if prompts.len() != seeds.len() {
        bail!(
            "generate_w7_uniform_b16_with_cap length mismatch: {} prompts vs {} seeds",
            prompts.len(),
            seeds.len()
        );
    }
    if prompts.is_empty() {
        return Ok((Vec::new(), 0.0));
    }
    let base = spec.to_w6_compat_base_fields();
    let bsz = base.uniform_batch_size.max(1);
    let dummy_pad = dummy_pad_prompt_for(spec);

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
            refs.push(dummy_pad.as_str());
            chunk_seeds.push(0);
        }
        let batch_out = model
            .generate_sampled_batch_topk(
                &refs,
                max_toks,
                temp,
                top_p,
                top_k,
                &chunk_seeds,
                &base.eos_token_ids,
                &[],
                base.stop_after_rust_fence,
            )
            .map_err(|e| anyhow::anyhow!("generate_sampled_batch_topk: {e}"))?;
        outputs.extend(batch_out.into_iter().take(real_len));
    }
    Ok((outputs, t_gpu.elapsed().as_secs_f64()))
}

/// THE SINGLE UNIFIED `W7` BATCH-16 GENERATOR (`AGENTS.md §7.2` single-cap invariant):
/// ALWAYS passes `spec.benchmark.max_answer_tokens` (`512`) and pads partial tail batches to
/// `spec.base_model.uniform_batch_size` (`16`), discarding dummy outputs prior to return.
#[cfg(feature = "cuda")]
pub fn generate_w7_uniform_b16(
    model: &mut ResidentQwen3Encoder,
    spec: &W7Spec,
    prompts: &[String],
    temp: f32,
    top_p: f32,
    top_k: usize,
    seeds: &[u64],
) -> Result<(Vec<Qwen3BatchGenOutput>, f64)> {
    generate_w7_uniform_b16_with_cap(
        model,
        spec,
        prompts,
        spec.benchmark.max_answer_tokens,
        temp,
        top_p,
        top_k,
        seeds,
    )
}

/// Prefill last-position full-vocab logits (`151,936`) in a uniform padded batch of `16`.
#[cfg(feature = "cuda")]
pub fn prefill_w7_logits_uniform_b16(
    model: &mut ResidentQwen3Encoder,
    spec: &W7Spec,
    prompts: &[String],
) -> Result<Vec<Vec<f32>>> {
    let base = spec.to_w6_compat_base_fields();
    let bsz = base.uniform_batch_size.max(1);
    if prompts.len() > bsz {
        bail!(
            "prefill_w7_logits_uniform_b16 expects <= {bsz} prompts, got {}",
            prompts.len()
        );
    }
    let dummy_pad = dummy_pad_prompt_for(spec);
    let real_len = prompts.len();
    let mut refs: Vec<&str> = prompts.iter().map(String::as_str).collect();
    while refs.len() < bsz {
        refs.push(dummy_pad.as_str());
    }
    let logits = model
        .prefill_last_logits_batch(&refs[..bsz])
        .map_err(|e| anyhow::anyhow!("prefill_last_logits_batch: {e}"))?;
    Ok(logits.into_iter().take(real_len).collect())
}

/// Greedy (`T=0.0, top_p=1.0, top_k=0`) uniform-batch-16 `W7` task evaluator at
/// `spec.benchmark.max_answer_tokens`, auditing raw token IDs and verifying in parallel via
/// `verify_w7_candidate`.
#[cfg(feature = "cuda")]
pub fn eval_w7_tasks_greedy_b16(
    model: &mut ResidentQwen3Encoder,
    spec: &W7Spec,
    tasks: &[W7Task],
    rustc_bin: &str,
) -> Result<(Vec<W7TaskEvalRow>, W7BatchEvalSummary)> {
    let prompts: Vec<String> = tasks
        .iter()
        .map(|t| t.build_qwen3_prompt(&spec.base_model.prompt_suffix_required))
        .collect();
    let zeros = vec![0u64; prompts.len()];
    let (outputs, active_gpu_secs) =
        generate_w7_uniform_b16(model, spec, &prompts, 0.0, 1.0, 0, &zeros)?;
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
    let mut pub_all_passed = 0usize;
    let mut len_stop_cnt = 0usize;
    let mut forb_think_cnt = 0usize;
    let mut unexp_spec_cnt = 0usize;
    let mut fenced_cnt = 0usize;
    let mut total_gen_toks = 0usize;
    let mut per_family: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut error_histogram: BTreeMap<String, usize> = BTreeMap::new();
    let mut rows = Vec::with_capacity(tasks.len());

    for ((t, out), v) in tasks.iter().zip(outputs.iter()).zip(verdicts.iter()) {
        if v.passed {
            solved += 1;
        }
        if v.pub_passed == W7_PUB_COUNT {
            pub_all_passed += 1;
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
        *error_histogram.entry(v.error_code.clone()).or_insert(0) += 1;

        let fam_code = t.family.code().to_string();
        let fe = per_family.entry(fam_code.clone()).or_insert((0, 0));
        fe.1 += 1;
        if v.passed {
            fe.0 += 1;
        }

        rows.push(W7TaskEvalRow {
            task_id: t.id.clone(),
            split: t.split.as_str().to_string(),
            family: fam_code,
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
    let p_hid_given_pub = if pub_all_passed == 0 {
        0.0
    } else {
        (solved as f64) / (pub_all_passed as f64)
    };
    let summary = W7BatchEvalSummary {
        total: tasks.len(),
        solved,
        pass_rate: (solved as f64) / n,
        pub_all_passed,
        p_hid_given_pub,
        length_stopped_count: len_stop_cnt,
        length_stopped_rate: (len_stop_cnt as f64) / n,
        forbidden_think_token_count: forb_think_cnt,
        unexpected_special_token_count: unexp_spec_cnt,
        fenced_format_rate: (fenced_cnt as f64) / n,
        total_generated_tokens: total_gen_toks,
        mean_generated_tokens: (total_gen_toks as f64) / n,
        active_gpu_secs,
        cpu_verify_secs,
        tokens_per_sec: (total_gen_toks as f64) / active_gpu_secs.max(1e-6),
        per_family,
        error_histogram,
    };
    Ok((rows, summary))
}

/// Exact Rev 5 `3`-round feedback repair loop (`R1` feedback with buggy code, `R2` anti-copy fresh
/// rewrite with `include_prev_code = false`, `R3` feedback with buggy code — ZERO `R0` blind pass!).
///
/// Uses `spec.system2_discovery.sampling` (`T=1.0, top_p=0.98, top_k=50`), `build_w7_repair_prompt`,
/// and `normalize_rust` for `noop_edits`.
///
/// Returns `(records, repair_gpu_secs, noop_edits, total_attempts)`.
#[cfg(feature = "cuda")]
pub fn run_w7_3round_repair_loop(
    model: &mut ResidentQwen3Encoder,
    spec: &W7Spec,
    tasks: &[W7Task],
    g0_rows: &[W7TaskEvalRow],
    miss_indices: &[usize],
    rustc_bin: &str,
    seed_offset: u64,
) -> Result<(Vec<W7DiscoveryRecord>, f64, usize, usize)> {
    if tasks.len() != g0_rows.len() {
        bail!(
            "run_w7_3round_repair_loop length mismatch: {} tasks vs {} g0_rows",
            tasks.len(),
            g0_rows.len()
        );
    }
    if miss_indices.is_empty() {
        return Ok((Vec::new(), 0.0, 0, 0));
    }

    let s2 = &spec.system2_discovery;
    let samp = &s2.sampling;
    let max_stderr = s2.repair_feedback.max_rustc_stderr_chars;

    let mut prev_code: Vec<String> = Vec::with_capacity(miss_indices.len());
    let mut prev_err: Vec<String> = Vec::with_capacity(miss_indices.len());
    let mut prev_det: Vec<String> = Vec::with_capacity(miss_indices.len());
    let mut records: Vec<W7DiscoveryRecord> = Vec::with_capacity(miss_indices.len());

    for &ti in miss_indices {
        if ti >= tasks.len() {
            bail!(
                "run_w7_3round_repair_loop miss index {ti} out of bounds (len={})",
                tasks.len()
            );
        }
        let t = &tasks[ti];
        let g0 = &g0_rows[ti];
        let decoded_g0 = model.tokenizer().decode(&g0.raw_token_ids, true);
        let initial_code = extract_fenced_rust_block(&decoded_g0).unwrap_or(decoded_g0);
        prev_code.push(initial_code);
        prev_err.push(g0.error_code.clone());
        prev_det.push(g0.verify_detail.clone());
        records.push(W7DiscoveryRecord {
            task_id: t.id.clone(),
            family: t.family.code().to_string(),
            sig_class: t.sig_class.clone(),
            struct_key: t.struct_key.label(),
            fn_name: t.fn_name.clone(),
            solved: false,
            solved_round: None,
            pre_repair_error_code: g0.error_code.clone(),
            verified_fenced_solution: None,
            rounds_used: 0,
            noop_repair_draws: 0,
            total_repair_draws: 0,
            forbidden_think_tokens: 0,
            length_stopped_draws: 0,
            total_draws: 0,
        });
    }

    let mut repair_gpu_secs = 0.0f64;
    let mut noop_edits = 0usize;
    let mut total_attempts = 0usize;

    for round in 1..=s2.total_rounds {
        let active: Vec<usize> = (0..miss_indices.len())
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
                    &tasks[miss_indices[mi]],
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
                    .wrapping_add((round as u64).wrapping_mul(100_000))
                    .wrapping_add((mi as u64).wrapping_mul(31))
            })
            .collect();

        let (outs, round_gpu_secs) = generate_w7_uniform_b16(
            model,
            spec,
            &prompts,
            samp.temperature,
            samp.top_p,
            samp.top_k,
            &seeds,
        )?;
        repair_gpu_secs += round_gpu_secs;

        let verdicts: Vec<W7VerifyOutcome> = active
            .par_iter()
            .zip(outs.par_iter())
            .map(|(&mi, out)| {
                verify_w7_candidate(&tasks[miss_indices[mi]], &out.text, rustc_bin, max_stderr)
            })
            .collect();

        for (pos, &mi) in active.iter().enumerate() {
            let out = &outs[pos];
            let v = &verdicts[pos];
            let (f_cnt, _) = audit_raw_token_ids(
                &out.token_ids,
                &spec.base_model.forbidden_raw_token_ids,
                spec.base_model.unexpected_special_id_min,
                &spec.base_model.eos_token_ids,
            );
            let rec = &mut records[mi];
            rec.rounds_used = round;
            rec.total_draws += 1;
            rec.total_repair_draws += 1;
            rec.forbidden_think_tokens += f_cnt;
            if out.stop_reason == Qwen3StopReason::LengthLimit {
                rec.length_stopped_draws += 1;
            }

            total_attempts += 1;
            let nc = extract_fenced_rust_block(&out.text).unwrap_or_else(|| out.text.clone());
            if normalize_rust(&nc) == normalize_rust(&prev_code[mi]) {
                noop_edits += 1;
                rec.noop_repair_draws += 1;
            }

            if v.passed {
                rec.solved = true;
                rec.solved_round = Some(round);
                rec.verified_fenced_solution = Some(format!("```rust\n{}\n```", nc.trim()));
            } else {
                prev_code[mi] = nc;
                prev_err[mi] = v.error_code.clone();
                prev_det[mi] = v.detail.clone();
            }
        }
    }

    Ok((records, repair_gpu_secs, noop_edits, total_attempts))
}

#[cfg(feature = "cuda")]
fn count_changed_bf16_entries(
    a: &Qwen3UpperWeightsSnapshot,
    b: &Qwen3UpperWeightsSnapshot,
) -> usize {
    a.layers
        .iter()
        .zip(b.layers.iter())
        .map(|(la, lb)| {
            la.o_proj
                .iter()
                .zip(lb.o_proj.iter())
                .filter(|(x, y)| x != y)
                .count()
                + la.gate_proj
                    .iter()
                    .zip(lb.gate_proj.iter())
                    .filter(|(x, y)| x != y)
                    .count()
                + la.up_proj
                    .iter()
                    .zip(lb.up_proj.iter())
                    .filter(|(x, y)| x != y)
                    .count()
                + la.down_proj
                    .iter()
                    .zip(lb.down_proj.iter())
                    .filter(|(x, y)| x != y)
                    .count()
        })
        .sum()
}

#[cfg(feature = "cuda")]
fn max_abs_logit_diff(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
    let mut max_d = 0.0_f32;
    for (va, vb) in a.iter().zip(b.iter()) {
        for (&xa, &xb) in va.iter().zip(vb.iter()) {
            let d = (xa - xb).abs();
            if d.is_nan() {
                return f32::NAN;
            }
            if d > max_d {
                max_d = d;
            }
        }
    }
    max_d
}

// ===========================================================================
// Stage 1a-DEV (0s GPU): Hygiene, Token Bounds, 100% Pos, 12/12 Red-Team, 5 Kills
// ===========================================================================

#[derive(Debug, Clone)]
pub struct WaveW7Stage1aDevConfig {
    pub enable_experiment: bool,
    pub spec_path: PathBuf,
    pub tokenizer_path: PathBuf,
    pub repo_root: PathBuf,
    pub rustc_bin: String,
    pub out_path: PathBuf,
    pub allow_dirty_git: bool,
}

pub fn run_wave_w7_stage1a_dev(cfg: &WaveW7Stage1aDevConfig) -> Result<Value> {
    if !cfg.enable_experiment {
        bail!("Wave W7 is default-off: pass --enable-experiment");
    }
    let t_cpu = Instant::now();
    let (spec, spec_sha) = W7Spec::load(&cfg.spec_path)?;
    let (git_commit, git_tree_clean) = git_head_and_clean(Some(&cfg.repo_root));
    if !cfg.allow_dirty_git && !git_tree_clean {
        bail!("Wave W7 Stage 1a-DEV requires a clean git tree (or pass --allow-dirty-git for dev)");
    }
    let binary_sha256 = binary_sha256_hex();
    let tok_file = resolve_tokenizer_file(&cfg.tokenizer_path);
    let tokenizer_sha256 = sha256_file_hex(&tok_file).unwrap_or_else(|_| "unknown".to_string());

    // STRICT CUSTODY: Generate ONLY DEV_SMOKE (8), CALIB_64 (64), DEV_TRAIN (256) — NEVER EVAL_FRESH!
    let dev_smoke = build_w7_dev_smoke(&spec);
    let calib_64 = build_w7_calib_64(&spec);
    let dev_train = build_w7_dev_train(&spec);

    let dev_smoke_sha = hash_w7_task_pool(&dev_smoke);
    let calib_64_sha = hash_w7_task_pool(&calib_64);
    let dev_train_sha = hash_w7_task_pool(&dev_train);

    let mut all_dev = Vec::with_capacity(dev_smoke.len() + calib_64.len() + dev_train.len());
    all_dev.extend(dev_smoke.iter().cloned());
    all_dev.extend(calib_64.iter().cloned());
    all_dev.extend(dev_train.iter().cloned());
    let split_pool_sha256 = hash_w7_task_pool(&all_dev);

    // 1. Hygiene + exact token bounds + 100% positive controls + 12/12 exact red-team codes over 328 DEV tasks
    let tok_opt = if tok_file.exists() {
        Some(tok_file.as_path())
    } else {
        None
    };
    let hygiene = run_w7_hygiene_audit(&spec, &all_dev, tok_opt, &cfg.repo_root, &cfg.rustc_bin)?;

    // 2. 5-arm gated kill controls on pooled DEV_TRAIN (256) using strict LOO DEV_TRAIN donors
    let kills_dev_train = run_w7_kill_controls(&spec, &dev_train, &dev_train, &cfg.rustc_bin);

    // 3. Evaluate Rev 5 dual verdict
    let verdict_inputs = W7VerdictInputs {
        prereq_receipt_valid: true,
        hygiene_passed: hygiene.hygiene_passed,
        positive_control_pass_rate: hygiene.positive_control_pass_rate,
        red_team_exact_code_rate: hygiene.red_team_exact_code_rate,
        dev_train_kill_max_overall: Some(kills_dev_train.max_overall),
        dev_train_kill_max_single_family: Some(kills_dev_train.max_single_family),
        ..W7VerdictInputs::default()
    };
    let dual_verdict = evaluate_w7_dual_verdict(&spec, &verdict_inputs);
    let stage_passed = dual_verdict.run_validity == "VALID";
    let cpu_wall_secs = t_cpu.elapsed().as_secs_f64();

    let receipt = W7ReceiptHeader {
        stage: "stage1a-dev".to_string(),
        spec_sha256: spec_sha,
        git_commit,
        git_tree_clean,
        binary_sha256,
        model_sha256: None,
        tokenizer_sha256,
        split_pool_sha256,
        prev_receipt_sha256: None,
        stage_passed,
        within_launch_gate: true,
        stage_active_gpu_secs: 0.0,
        stage_total_worker_secs: 0.0,
        cumulative_dev_worker_secs: 0.0,
        cumulative_val_worker_secs: 0.0,
    };

    let status_str = if stage_passed {
        "PASS"
    } else {
        dual_verdict.run_validity.as_str()
    };

    let report = sort_json_value(&json!({
        "format": "rwkv-clm-wave-w7-stage1a-dev/1",
        "wave_id": spec.wave_id,
        "regime": spec.regime,
        "receipt": receipt,
        "status": status_str,
        "run_validity": dual_verdict.run_validity,
        "scientific_verdict": dual_verdict.scientific_verdict,
        "triggered_voids": dual_verdict.triggered_voids,
        "eval_fresh_generated": false,
        "cpu_wall_secs": cpu_wall_secs,
        "pool_hashes": {
            "dev_smoke_8": dev_smoke_sha,
            "calib_64": calib_64_sha,
            "dev_train_256": dev_train_sha,
            "all_dev_328": receipt.split_pool_sha256,
        },
        "pool_counts": {
            "dev_smoke": dev_smoke.len(),
            "calib_64": calib_64.len(),
            "dev_train": dev_train.len(),
            "all_dev": all_dev.len(),
        },
        "hygiene": hygiene,
        "kills_dev_train_256": kills_dev_train,
    }));

    if let Some(parent) = cfg.out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&cfg.out_path, serde_json::to_string_pretty(&report)?)?;
    eprintln!(
        "[wave-w7-stage1a-dev] status={} | tasks={} refs={}/{} rt={}/{} max_p={} max_r={} kills_max={:.1}% fam_max={:.1}% ({:.1}s CPU, 0.0s GPU)",
        status_str,
        all_dev.len(),
        hygiene.positive_control_passed,
        hygiene.positive_control_total,
        hygiene.red_team_matched,
        hygiene.red_team_total,
        hygiene.max_prompt_tokens,
        hygiene.max_ref_tokens,
        kills_dev_train.max_overall * 100.0,
        kills_dev_train.max_single_family * 100.0,
        cpu_wall_secs,
    );
    Ok(report)
}

// ===========================================================================
// Stage 1b-1 (<= 90s Active GPU, <= 160s Total Worker): DEV_SMOKE (8) Padded b16
// ===========================================================================

#[derive(Debug, Clone)]
pub struct WaveW7Stage1b1Config {
    pub enable_experiment: bool,
    pub spec_path: PathBuf,
    pub stage1a_dev_receipt: PathBuf,
    pub model_dir: PathBuf,
    pub repo_root: PathBuf,
    pub rustc_bin: String,
    pub out_path: PathBuf,
    pub allow_dirty_git: bool,
}

#[cfg(not(feature = "cuda"))]
pub fn run_wave_w7_stage1b1(_cfg: &WaveW7Stage1b1Config) -> Result<Value> {
    bail!("wave-w7-stage1b1 requires --features cuda")
}

#[cfg(feature = "cuda")]
pub fn run_wave_w7_stage1b1(cfg: &WaveW7Stage1b1Config) -> Result<Value> {
    if !cfg.enable_experiment {
        bail!("Wave W7 is default-off: pass --enable-experiment");
    }
    let (spec, spec_sha) = W7Spec::load(&cfg.spec_path)?;
    let (git_commit, git_tree_clean) = git_head_and_clean(Some(&cfg.repo_root));
    if !cfg.allow_dirty_git && !git_tree_clean {
        bail!("Wave W7 Stage 1b-1 requires a clean git tree (or pass --allow-dirty-git for dev)");
    }
    let binary_sha256 = binary_sha256_hex();
    let tok_file = resolve_tokenizer_file(&cfg.model_dir);
    let tokenizer_sha256 = sha256_file_hex(&tok_file)?;

    let (hdr_1a, sha_1a, val_1a) = verify_prereq_receipt_header(
        &cfg.stage1a_dev_receipt,
        "stage1a-dev",
        &spec_sha,
        Some(&binary_sha256),
        None,
        Some(&tokenizer_sha256),
        None,
        !cfg.allow_dirty_git,
    )?;

    let dev_smoke = build_w7_dev_smoke(&spec);
    let calib_64 = build_w7_calib_64(&spec);
    let dev_train = build_w7_dev_train(&spec);
    let mut all_dev = Vec::with_capacity(dev_smoke.len() + calib_64.len() + dev_train.len());
    all_dev.extend(dev_smoke.iter().cloned());
    all_dev.extend(calib_64.iter().cloned());
    all_dev.extend(dev_train.iter().cloned());
    let all_dev_sha = hash_w7_task_pool(&all_dev);
    if all_dev_sha != hdr_1a.split_pool_sha256 {
        bail!(
            "VOID_PREREQ_RECEIPT_INVALID: Stage 1a-DEV pool hash mismatch ({} != {})",
            all_dev_sha,
            hdr_1a.split_pool_sha256
        );
    }
    let dev_smoke_sha = hash_w7_task_pool(&dev_smoke);

    // Live scripted positive-control check on DEV_SMOKE (8)
    let max_stderr = spec
        .system2_discovery
        .repair_feedback
        .max_rustc_stderr_chars;
    let pos_passed = dev_smoke
        .par_iter()
        .filter(|t| {
            verify_w7_candidate(t, &t.fenced_reference(), &cfg.rustc_bin, max_stderr).passed
        })
        .count();
    let pos_rate = (pos_passed as f64) / (dev_smoke.len().max(1) as f64);

    // Load Qwen3-8B + lm_head + snapshot base upper weights + SHA-256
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
        .map_err(|e| anyhow::anyhow!("snapshot base upper weights: {e}"))?;
    base_snap.lm_head = None;
    let base_load_sha = base_snap.sha256_hex(&spec.base_model.base_rev_id);
    let base_load_plus_snapshot_sha_secs = t_load.elapsed().as_secs_f64();

    // Run DEV_SMOKE (8) in ONE padded b16 batch at max_answer_tokens = 512
    let (smoke_rows, smoke_summary) =
        eval_w7_tasks_greedy_b16(&mut model, &spec, &dev_smoke, &cfg.rustc_bin)?;

    let stage_active_gpu_secs = smoke_summary.active_gpu_secs;
    let stage_total_worker_secs = base_load_plus_snapshot_sha_secs + stage_active_gpu_secs;
    let cumulative_dev_worker_secs = hdr_1a.cumulative_dev_worker_secs + stage_total_worker_secs;
    let cumulative_val_worker_secs = hdr_1a.cumulative_val_worker_secs;

    let rt_rate_1a = val_1a["hygiene"]["red_team_exact_code_rate"]
        .as_f64()
        .unwrap_or(1.0);
    let verdict_inputs = W7VerdictInputs {
        stage1b1_active_gpu_secs: stage_active_gpu_secs,
        stage1b1_total_worker_secs: stage_total_worker_secs,
        actual_dev_worker_secs: cumulative_dev_worker_secs,
        actual_val_worker_secs: cumulative_val_worker_secs,
        prereq_receipt_valid: true,
        hygiene_passed: true,
        positive_control_pass_rate: pos_rate,
        red_team_exact_code_rate: rt_rate_1a,
        base_model_decode_checked: true,
        base_forbidden_raw_think_token_count: smoke_summary.forbidden_think_token_count,
        base_smoke_length_stopped_count: smoke_summary.length_stopped_count,
        base_max_length_stopped_rate: smoke_summary.length_stopped_rate,
        base_length_stopped_gate_failed: smoke_summary.length_stopped_count
            > spec.gates.base_smoke_max_length_stopped_count_eq,
        ..W7VerdictInputs::default()
    };
    let dual_verdict = evaluate_w7_dual_verdict(&spec, &verdict_inputs);
    let stage_passed = dual_verdict.run_validity == "VALID";
    let within_launch_gate = !dual_verdict
        .triggered_voids
        .iter()
        .any(|v| v == "VOID_BUDGET_EXCEEDED");

    let receipt = W7ReceiptHeader {
        stage: "stage1b1".to_string(),
        spec_sha256: spec_sha,
        git_commit,
        git_tree_clean,
        binary_sha256,
        model_sha256: Some(base_load_sha.clone()),
        tokenizer_sha256,
        split_pool_sha256: dev_smoke_sha,
        prev_receipt_sha256: Some(sha_1a),
        stage_passed,
        within_launch_gate,
        stage_active_gpu_secs,
        stage_total_worker_secs,
        cumulative_dev_worker_secs,
        cumulative_val_worker_secs,
    };

    let status_str = if stage_passed {
        "PASS"
    } else {
        dual_verdict.run_validity.as_str()
    };

    let report = sort_json_value(&json!({
        "format": "rwkv-clm-wave-w7-stage1b1/1",
        "wave_id": spec.wave_id,
        "regime": spec.regime,
        "receipt": receipt,
        "status": status_str,
        "run_validity": dual_verdict.run_validity,
        "scientific_verdict": dual_verdict.scientific_verdict,
        "triggered_voids": dual_verdict.triggered_voids,
        "base_load_sha": base_load_sha,
        "base_load_plus_snapshot_sha_secs": base_load_plus_snapshot_sha_secs,
        "live_positive_control": {
            "passed": pos_passed,
            "total": dev_smoke.len(),
            "pass_rate": pos_rate,
        },
        "smoke_summary": smoke_summary,
        "smoke_rows": smoke_rows,
    }));

    if let Some(parent) = cfg.out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&cfg.out_path, serde_json::to_string_pretty(&report)?)?;
    eprintln!(
        "[wave-w7-stage1b1] status={} | smoke={}/{} len_stop={} think={} active_gpu={:.1}s (cap {:.1}s) worker={:.1}s (cap {:.1}s) cum_dev={:.1}s",
        status_str,
        smoke_summary.solved,
        smoke_summary.total,
        smoke_summary.length_stopped_count,
        smoke_summary.forbidden_think_token_count,
        stage_active_gpu_secs,
        spec.budgets.stage1b1_smoke_active_gpu_cap_secs_lte,
        stage_total_worker_secs,
        spec.budgets.stage1b1_smoke_total_worker_cap_secs_lte,
        cumulative_dev_worker_secs,
    );
    Ok(report)
}

// ===========================================================================
// Stage 1b-2 (<= 500s Total Worker): OOF_200 + 16-Seed Canary + 4-Step Smoke Merge + Fresh Reload Parity
// ===========================================================================

#[derive(Debug, Clone)]
pub struct WaveW7Stage1b2Config {
    pub enable_experiment: bool,
    pub spec_path: PathBuf,
    pub stage1b1_receipt: PathBuf,
    pub model_dir: PathBuf,
    pub repo_root: PathBuf,
    pub rustc_bin: String,
    pub work_dir: PathBuf,
    pub out_path: PathBuf,
    pub allow_dirty_git: bool,
}

#[cfg(not(feature = "cuda"))]
pub fn run_wave_w7_stage1b2(_cfg: &WaveW7Stage1b2Config) -> Result<Value> {
    bail!("wave-w7-stage1b2 requires --features cuda")
}

#[cfg(feature = "cuda")]
pub fn run_wave_w7_stage1b2(cfg: &WaveW7Stage1b2Config) -> Result<Value> {
    if !cfg.enable_experiment {
        bail!("Wave W7 is default-off: pass --enable-experiment");
    }
    let (spec, spec_sha) = W7Spec::load(&cfg.spec_path)?;
    let (git_commit, git_tree_clean) = git_head_and_clean(Some(&cfg.repo_root));
    if !cfg.allow_dirty_git && !git_tree_clean {
        bail!("Wave W7 Stage 1b-2 requires a clean git tree (or pass --allow-dirty-git for dev)");
    }
    let binary_sha256 = binary_sha256_hex();
    let tok_file = resolve_tokenizer_file(&cfg.model_dir);
    let tokenizer_sha256 = sha256_file_hex(&tok_file)?;

    let (hdr_1b1, sha_1b1, _) = verify_prereq_receipt_header(
        &cfg.stage1b1_receipt,
        "stage1b1",
        &spec_sha,
        Some(&binary_sha256),
        None,
        Some(&tokenizer_sha256),
        None,
        !cfg.allow_dirty_git,
    )?;

    let dev_smoke = build_w7_dev_smoke(&spec);
    if dev_smoke.is_empty() {
        bail!("VOID_HARNESS_DEFECT: build_w7_dev_smoke returned 0 tasks");
    }
    let calib_64 = build_w7_calib_64(&spec);
    let dev_smoke_sha = hash_w7_task_pool(&dev_smoke);

    // Load Qwen3-8B + lm_head + base_snap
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
        .map_err(|e| anyhow::anyhow!("snapshot base upper weights: {e}"))?;
    base_snap.lm_head = None;
    let base_sha = base_snap.sha256_hex(&spec.base_model.base_rev_id);
    let base_load_plus_snapshot_sha_secs = t_load.elapsed().as_secs_f64();

    if hdr_1b1.model_sha256.as_deref() != Some(base_sha.as_str()) {
        bail!(
            "VOID_PREREQ_RECEIPT_INVALID: Stage 1b-1 model_sha256 mismatch (expected {base_sha}, got {:?})",
            hdr_1b1.model_sha256
        );
    }

    // (a) OOF_200 base floor (>= 150)
    let oof_probes = build_w3_oof_200();
    let (oof_res, oof_gpu_secs) =
        eval_oof_200_qwen3_raw(&mut model, &oof_probes, spec.base_model.uniform_batch_size)?;
    let oof_solved = oof_res.iter().filter(|&&b| b).count();

    // (b) 16-seed sampler canary on single high-entropy prompt from spec (>= 15/16 distinct raw outputs at T=1.0, top_p=0.98, top_k=50)
    let canary_spec = &spec.system2_discovery.sampler_canary_stage1b2;
    let samp = &spec.system2_discovery.sampling;
    let n_canary = canary_spec.num_seeds_on_single_high_entropy_prompt;
    let canary_prompt = format!(
        "<|im_start|>user\n{}<|im_end|>\n{}",
        canary_spec.prompt_user_text, spec.base_model.prompt_suffix_required
    );
    let canary_prompts = vec![canary_prompt; n_canary];
    let canary_seeds: Vec<u64> = (0..n_canary)
        .map(|i| {
            samp.seed_base
                .wrapping_add(10_000)
                .wrapping_add((i as u64).wrapping_mul(97))
                .wrapping_add(1)
        })
        .collect();
    let (canary_outs, canary_gpu_secs) = generate_w7_uniform_b16(
        &mut model,
        &spec,
        &canary_prompts,
        samp.temperature,
        samp.top_p,
        samp.top_k,
        &canary_seeds,
    )?;
    let canary_distinct_raw = canary_outs
        .iter()
        .map(|o| o.text.as_str())
        .collect::<BTreeSet<_>>()
        .len();
    let canary_distinct_norm = canary_outs
        .iter()
        .map(|o| normalize_rust(&o.text))
        .collect::<BTreeSet<_>>()
        .len();
    let mut canary_forbidden_think = 0usize;
    let mut canary_len_stopped = 0usize;
    for out in &canary_outs {
        let (fc, _) = audit_raw_token_ids(
            &out.token_ids,
            &spec.base_model.forbidden_raw_token_ids,
            spec.base_model.unexpected_special_id_min,
            &spec.base_model.eos_token_ids,
        );
        canary_forbidden_think += fc;
        if out.stop_reason == Qwen3StopReason::LengthLimit {
            canary_len_stopped += 1;
        }
    }
    let canary_len_stopped_rate = (canary_len_stopped as f64) / (n_canary.max(1) as f64);

    // Prepare 16-full (8 DEV_SMOKE + 8 CALIB_64) and 8-padded (8 DEV_SMOKE) parity probe prompts
    let n_full = spec.base_model.reload_parity_full_batch_probes;
    let n_pad = spec.base_model.reload_parity_padded_partial_probes;
    let mut p16: Vec<String> = Vec::with_capacity(n_full);
    for t in dev_smoke.iter().chain(calib_64.iter()).take(n_full) {
        p16.push(t.build_qwen3_prompt(&spec.base_model.prompt_suffix_required));
    }
    let p8: Vec<String> = p16.iter().take(n_pad).cloned().collect();

    // (c) Named 4-step ga=4 smoke merge wiring check (DEV_SMOKE (8) ref solutions x 2 epochs = 16 slots, no PCA)
    let t_smoke_train = Instant::now();
    let l16_base = prefill_w7_logits_uniform_b16(&mut model, &spec, &p16)?;

    let smoke_cfg = &spec.lora_consolidation.stage1b2_smoke_merge_wiring_check;
    let mut smoke_samples: Vec<TrainingSample> = Vec::with_capacity(dev_smoke.len());
    let mut dropped_smoke_samples = 0usize;
    for t in &dev_smoke {
        let prompt = t.build_qwen3_prompt(&spec.base_model.prompt_suffix_required);
        let p_ids = model.tokenizer().encode_with_special(&prompt);
        let mut r_ids = model.tokenizer().encode_with_special(&t.fenced_reference());
        r_ids.push(spec.base_model.eos_token_ids[0]);
        let prompt_len = p_ids.len();
        let mut full = p_ids;
        full.extend(r_ids);
        if full.len() < 2 || full.len() > spec.benchmark.max_train_seq_len {
            dropped_smoke_samples += 1;
            continue;
        }
        let mut loss_mask = vec![false; full.len() - 1];
        for slot in loss_mask
            .iter_mut()
            .take(full.len() - 1)
            .skip(prompt_len.saturating_sub(1))
        {
            *slot = true;
        }
        smoke_samples.push(TrainingSample {
            tokens: full,
            loss_mask,
        });
    }
    if dropped_smoke_samples > 0 || smoke_samples.len() != dev_smoke.len() {
        bail!(
            "VOID_HARNESS_DEFECT: Stage 1b-2 smoke merge dropped {dropped_smoke_samples} DEV_SMOKE samples at max_train_seq_len={}",
            spec.benchmark.max_train_seq_len
        );
    }

    let layer_start = spec.lora_consolidation.layer_start;
    let layer_end = spec.lora_consolidation.layer_end;
    let cached_smoke = cache_qwen3_prefix_samples(&mut model, &smoke_samples, layer_start)
        .map_err(|e| anyhow::anyhow!("cache Stage 1b-2 smoke samples: {e}"))?;
    let base_nll = eval_qwen3_cached_samples_nll(&model, &cached_smoke, layer_start, layer_end)
        .map_err(|e| anyhow::anyhow!("eval Stage 1b-2 base NLL: {e}"))?;

    let lora_cfg = Qwen3DeepLoraConfig {
        layer_start,
        layer_end,
        rank: spec.lora_consolidation.rank,
        alpha: smoke_cfg.alpha,
        lr: smoke_cfg.lr,
        min_lr: spec.lora_consolidation.min_lr,
        weight_decay: spec.lora_consolidation.weight_decay,
        grad_clip_norm: spec.lora_consolidation.grad_clip_norm,
        grad_accum_steps: smoke_cfg.grad_accum_steps,
        max_steps: smoke_cfg.steps,
        seed: spec.lora_consolidation.lora_init_seed,
        ..Qwen3DeepLoraConfig::default()
    };

    let total_slots = smoke_cfg.steps * smoke_cfg.grad_accum_steps;
    let sched: Vec<usize> = (0..total_slots).map(|k| k % cached_smoke.len()).collect();
    let (mut adapter, train_rep) = train_qwen3_deep_lora_scheduled_rust_cuda(
        &model,
        &cached_smoke,
        &sched,
        &cached_smoke,
        &lora_cfg,
    )
    .map_err(|e| anyhow::anyhow!("Stage 1b-2 smoke LoRA train: {e}"))?;
    let lora_attached_nll = eval_qwen3_lora_cached_nll(&model, &cached_smoke, &mut adapter)
        .map_err(|e| anyhow::anyhow!("Stage 1b-2 lora attached NLL: {e}"))?;
    let smoke_train_secs = t_smoke_train.elapsed().as_secs_f64();

    // (d) Merge (None PCA), snapshot, save blob, parent parity probes, restore base_snap
    let t_ms = Instant::now();
    let merge_rep = merge_qwen3_lora_into_model(
        &mut model,
        &adapter,
        None,
        spec.lora_consolidation.merge_scale,
    )
    .map_err(|e| anyhow::anyhow!("Stage 1b-2 smoke merge: {e}"))?;
    let bf16_merged_nll =
        eval_qwen3_cached_samples_nll(&model, &cached_smoke, layer_start, layer_end)
            .map_err(|e| anyhow::anyhow!("Stage 1b-2 bf16 merged NLL: {e}"))?;
    let mut merged_snap = model
        .snapshot_upper_weights(layer_start, layer_end)
        .map_err(|e| anyhow::anyhow!("Stage 1b-2 snapshot merged: {e}"))?;
    merged_snap.lm_head = None;
    let merged_sha = merged_snap.sha256_hex(&spec.base_model.base_rev_id);
    let changed_bf16_entries = count_changed_bf16_entries(&base_snap, &merged_snap);

    fs::create_dir_all(&cfg.work_dir)?;
    let blob_path = cfg.work_dir.join("stage1b2_smoke_merged.bin");
    merged_snap
        .save_binary_file(&blob_path, &spec.base_model.base_rev_id)
        .map_err(|e| anyhow::anyhow!("save Stage 1b-2 smoke merged blob: {e}"))?;
    let blob_file_sha256 = sha256_file_hex(&blob_path)?;
    let merge_save_secs = t_ms.elapsed().as_secs_f64();

    // Parent full-151,936-vocab logits + 8-token greedy parity probes on 16-full & 8-padded
    let t_par = Instant::now();
    let par_toks = spec.base_model.reload_parity_decode_tokens;
    let l16_merged = prefill_w7_logits_uniform_b16(&mut model, &spec, &p16)?;
    let l8_merged = prefill_w7_logits_uniform_b16(&mut model, &spec, &p8)?;
    let merged_vs_base_max_abs_logit_diff = max_abs_logit_diff(&l16_base, &l16_merged);
    let l16_all_finite = l16_merged.iter().all(|v| v.iter().all(|x| x.is_finite()));
    let l8_all_finite = l8_merged.iter().all(|v| v.iter().all(|x| x.is_finite()));
    let l16_sha: Vec<String> = l16_merged.iter().map(|v| sha256_f32_slice(v)).collect();
    let l8_sha: Vec<String> = l8_merged.iter().map(|v| sha256_f32_slice(v)).collect();
    let zeros_16 = vec![0u64; p16.len()];
    let zeros_8 = vec![0u64; p8.len()];
    let (d16, _) = generate_w7_uniform_b16_with_cap(
        &mut model, &spec, &p16, par_toks, 0.0, 1.0, 0, &zeros_16,
    )?;
    let (d8, _) =
        generate_w7_uniform_b16_with_cap(&mut model, &spec, &p8, par_toks, 0.0, 1.0, 0, &zeros_8)?;
    let parent_parity_secs = t_par.elapsed().as_secs_f64();

    // Restore base weights in parent & verify bit-exact restore
    let t_restore = Instant::now();
    model
        .restore_upper_weights(&base_snap)
        .map_err(|e| anyhow::anyhow!("restore base upper weights: {e}"))?;
    let mut rb_base = model
        .snapshot_upper_weights(layer_start, layer_end)
        .map_err(|e| anyhow::anyhow!("readback restored base: {e}"))?;
    rb_base.lm_head = None;
    let base_restore_exact = rb_base.sha256_hex(&spec.base_model.base_rev_id) == base_sha;
    let base_restore_secs = t_restore.elapsed().as_secs_f64();

    // Free parent GPU allocations BEFORE spawning fresh OS child process
    drop(model);
    drop(engine);

    // (e) Fresh OS child process full-vocab 16 + 8 bit-exact reload parity
    let child_out_path = cfg.work_dir.join("stage1b2_smoke_parity_child_out.json");
    let child_req = W7ChildEvalRequest {
        arm_name: "stage1b2_smoke_parity".to_string(),
        spec_path: cfg.spec_path.clone(),
        model_dir: cfg.model_dir.clone(),
        weights_blob_path: Some(blob_path.clone()),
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
        out_json_path: child_out_path.clone(),
    };
    let req_path = cfg.work_dir.join("stage1b2_smoke_parity_child_req.json");
    fs::write(&req_path, serde_json::to_string_pretty(&child_req)?)?;
    let exe = std::env::current_exe().context("resolve current_exe for wave-w7-eval-child")?;
    let status = Command::new(&exe)
        .args(["wave-w7-eval-child", "--request"])
        .arg(&req_path)
        .status()
        .context("spawn wave-w7-eval-child")?;
    if !status.success() {
        bail!("wave-w7-eval-child failed in Stage 1b-2 with status {status}");
    }
    let child_res: Value = serde_json::from_str(
        &fs::read_to_string(&child_out_path)
            .with_context(|| format!("read child output {}", child_out_path.display()))?,
    )?;

    let child_parity_exact = child_res["parity_exact"].as_bool().unwrap_or(false);
    let child_max_abs_logit_diff =
        child_res["max_abs_logit_diff"]
            .as_f64()
            .unwrap_or(if child_parity_exact {
                0.0
            } else {
                f64::INFINITY
            });
    let child_load_secs = child_res["child_load_secs"].as_f64().unwrap_or(0.0);
    let child_parity_secs = child_res["parity_secs"].as_f64().unwrap_or(0.0);

    let smoke_merge_wiring_ok = changed_bf16_entries > smoke_cfg.min_changed_bf16_entries_gt
        && merged_vs_base_max_abs_logit_diff.is_finite()
        && merged_vs_base_max_abs_logit_diff > smoke_cfg.min_merged_vs_base_max_abs_logit_diff_gt
        && (!smoke_cfg.require_bf16_merged_nll_lt_base_nll || bf16_merged_nll < base_nll)
        && merge_rep.total_bf16_delta_frob > 0.0
        && l16_all_finite
        && l8_all_finite;
    let reload_parity_ok = child_parity_exact
        && base_restore_exact
        && child_max_abs_logit_diff <= (spec.base_model.reload_parity_max_abs_logit_diff_eq as f64);
    let smoke_merge_and_parity_passed = smoke_merge_wiring_ok && reload_parity_ok;

    let stage_active_gpu_secs =
        oof_gpu_secs + canary_gpu_secs + smoke_train_secs + parent_parity_secs + child_parity_secs;
    let stage_total_worker_secs = base_load_plus_snapshot_sha_secs
        + stage_active_gpu_secs
        + merge_save_secs
        + base_restore_secs
        + child_load_secs;
    let cumulative_dev_worker_secs = hdr_1b1.cumulative_dev_worker_secs + stage_total_worker_secs;
    let cumulative_val_worker_secs = hdr_1b1.cumulative_val_worker_secs;

    let verdict_inputs = W7VerdictInputs {
        stage1b2_total_worker_secs: stage_total_worker_secs,
        actual_dev_worker_secs: cumulative_dev_worker_secs,
        actual_val_worker_secs: cumulative_val_worker_secs,
        prereq_receipt_valid: true,
        hygiene_passed: true,
        positive_control_pass_rate: 1.0,
        red_team_exact_code_rate: 1.0,
        arm_1_oof_200_solved: Some(oof_solved),
        base_model_decode_checked: true,
        base_forbidden_raw_think_token_count: canary_forbidden_think,
        base_max_length_stopped_rate: canary_len_stopped_rate,
        sampler_canary_distinct: Some(canary_distinct_raw),
        stage1b2_checked: true,
        stage1b2_smoke_merge_wiring_and_reload_parity_passed: smoke_merge_and_parity_passed,
        ..W7VerdictInputs::default()
    };
    let dual_verdict = evaluate_w7_dual_verdict(&spec, &verdict_inputs);
    let stage_passed = dual_verdict.run_validity == "VALID";
    let within_launch_gate = !dual_verdict
        .triggered_voids
        .iter()
        .any(|v| v == "VOID_BUDGET_EXCEEDED");

    let receipt = W7ReceiptHeader {
        stage: "stage1b2".to_string(),
        spec_sha256: spec_sha,
        git_commit,
        git_tree_clean,
        binary_sha256,
        model_sha256: Some(base_sha.clone()),
        tokenizer_sha256,
        split_pool_sha256: dev_smoke_sha,
        prev_receipt_sha256: Some(sha_1b1),
        stage_passed,
        within_launch_gate,
        stage_active_gpu_secs,
        stage_total_worker_secs,
        cumulative_dev_worker_secs,
        cumulative_val_worker_secs,
    };

    let status_str = if stage_passed {
        "PASS"
    } else {
        dual_verdict.run_validity.as_str()
    };

    let report = sort_json_value(&json!({
        "format": "rwkv-clm-wave-w7-stage1b2/1",
        "wave_id": spec.wave_id,
        "regime": spec.regime,
        "receipt": receipt,
        "status": status_str,
        "run_validity": dual_verdict.run_validity,
        "scientific_verdict": dual_verdict.scientific_verdict,
        "triggered_voids": dual_verdict.triggered_voids,
        "base_load_plus_snapshot_sha_secs": base_load_plus_snapshot_sha_secs,
        "oof_200": {
            "solved": oof_solved,
            "total": oof_probes.len(),
            "gpu_secs": oof_gpu_secs,
            "passed_floor": oof_solved >= spec.gates.oof_200_min_base_solved_gte,
        },
        "sampler_canary": {
            "num_seeds": n_canary,
            "distinct_raw": canary_distinct_raw,
            "distinct_norm": canary_distinct_norm,
            "min_required": canary_spec.min_distinct_raw_outputs_gte,
            "forbidden_think_token_count": canary_forbidden_think,
            "length_stopped_count": canary_len_stopped,
            "length_stopped_rate": canary_len_stopped_rate,
            "gpu_secs": canary_gpu_secs,
        },
        "smoke_merge_wiring": {
            "named_dataset": smoke_cfg.named_dataset,
            "steps": smoke_cfg.steps,
            "grad_accum_steps": smoke_cfg.grad_accum_steps,
            "optimizer_updates": train_rep.optimizer_updates,
            "base_nll": base_nll,
            "lora_attached_nll": lora_attached_nll,
            "bf16_merged_nll": bf16_merged_nll,
            "delta_frob": merge_rep.total_bf16_delta_frob,
            "changed_bf16_entries": changed_bf16_entries,
            "merged_vs_base_max_abs_logit_diff": merged_vs_base_max_abs_logit_diff,
            "merged_weights_sha256": merged_sha,
            "blob_path": blob_path.display().to_string(),
            "blob_file_sha256": blob_file_sha256,
            "base_restore_exact": base_restore_exact,
            "smoke_train_secs": smoke_train_secs,
            "merge_save_secs": merge_save_secs,
            "parent_parity_secs": parent_parity_secs,
            "base_restore_secs": base_restore_secs,
            "wiring_passed": smoke_merge_wiring_ok,
        },
        "child_reload_parity": child_res,
        "reload_parity_ok": reload_parity_ok,
        "smoke_merge_and_parity_passed": smoke_merge_and_parity_passed,
    }));

    if let Some(parent) = cfg.out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&cfg.out_path, serde_json::to_string_pretty(&report)?)?;
    eprintln!(
        "[wave-w7-stage1b2] status={} | oof={}/200 canary={}/{} changed_bf16={} max_logit_diff={:.4} nll={:.4}->{:.4} parity={} worker={:.1}s (cap {:.1}s) cum_dev={:.1}s",
        status_str,
        oof_solved,
        canary_distinct_raw,
        n_canary,
        changed_bf16_entries,
        merged_vs_base_max_abs_logit_diff,
        base_nll,
        bf16_merged_nll,
        reload_parity_ok,
        stage_total_worker_secs,
        spec.budgets.stage1b2_parity_total_worker_cap_secs_lte,
        cumulative_dev_worker_secs,
    );
    Ok(report)
}

// ===========================================================================
// Stage 1c (<= 1150s Active GPU, <= 1250s Total Worker): CALIB_64 G0 + 3-Round Repair + N=64 Distinctness + 1.15x Launch Gate
// ===========================================================================

#[derive(Debug, Clone)]
pub struct WaveW7Stage1cConfig {
    pub enable_experiment: bool,
    pub spec_path: PathBuf,
    pub stage1b2_receipt: PathBuf,
    pub model_dir: PathBuf,
    pub repo_root: PathBuf,
    pub rustc_bin: String,
    pub out_path: PathBuf,
    pub allow_dirty_git: bool,
}

#[cfg(not(feature = "cuda"))]
pub fn run_wave_w7_stage1c(_cfg: &WaveW7Stage1cConfig) -> Result<Value> {
    bail!("wave-w7-stage1c requires --features cuda")
}

#[cfg(feature = "cuda")]
pub fn run_wave_w7_stage1c(cfg: &WaveW7Stage1cConfig) -> Result<Value> {
    if !cfg.enable_experiment {
        bail!("Wave W7 is default-off: pass --enable-experiment");
    }
    let (spec, spec_sha) = W7Spec::load(&cfg.spec_path)?;
    let (git_commit, git_tree_clean) = git_head_and_clean(Some(&cfg.repo_root));
    if !cfg.allow_dirty_git && !git_tree_clean {
        bail!("Wave W7 Stage 1c requires a clean git tree (or pass --allow-dirty-git for dev)");
    }
    let binary_sha256 = binary_sha256_hex();
    let tok_file = resolve_tokenizer_file(&cfg.model_dir);
    let tokenizer_sha256 = sha256_file_hex(&tok_file)?;

    let (hdr_1b2, sha_1b2, _) = verify_prereq_receipt_header(
        &cfg.stage1b2_receipt,
        "stage1b2",
        &spec_sha,
        Some(&binary_sha256),
        None,
        Some(&tokenizer_sha256),
        None,
        !cfg.allow_dirty_git,
    )?;

    let calib_tasks = build_w7_calib_64(&spec);
    let split_pool_sha256 = hash_w7_task_pool(&calib_tasks);

    // Warm load Qwen3-8B + lm_head (no weight snapshot needed in Stage 1c)
    let engine = SwarmGpuEngine::new(BackendMode::Cuda)
        .map_err(|e| anyhow::anyhow!("SwarmGpuEngine init: {e}"))?;
    let t_load = Instant::now();
    let mut model = ResidentQwen3Encoder::load_safetensors_dir(&engine, &cfg.model_dir, None)
        .map_err(|e| anyhow::anyhow!("load Qwen3: {e}"))?;
    model
        .load_lm_head(&cfg.model_dir)
        .map_err(|e| anyhow::anyhow!("load lm_head: {e}"))?;
    let load_secs = t_load.elapsed().as_secs_f64();

    // 1. CALIB_64 G0 greedy evaluation at max_answer_tokens = 512
    let (g0_rows, g0_summary) =
        eval_w7_tasks_greedy_b16(&mut model, &spec, &calib_tasks, &cfg.rustc_bin)?;
    let k_solves = g0_summary.solved;
    let (g0_cp_lo, g0_cp_hi) = clopper_pearson_95(k_solves, calib_tasks.len());
    let g0_secs_per_task = g0_summary.active_gpu_secs / (calib_tasks.len().max(1) as f64);

    // 2. 3-round feedback repair (R1 feedback, R2 anti-copy fresh, R3 feedback — ZERO R0 blind!)
    let miss_indices: Vec<usize> = g0_rows
        .iter()
        .enumerate()
        .filter(|(_, r)| !r.passed)
        .map(|(i, _)| i)
        .collect();
    let (disc_records, repair_gpu_secs, noop_edits, total_attempts) = run_w7_3round_repair_loop(
        &mut model,
        &spec,
        &calib_tasks,
        &g0_rows,
        &miss_indices,
        &cfg.rustc_bin,
        77_000,
    )?;

    let misses_n = miss_indices.len();
    let recovered_n = disc_records.iter().filter(|r| r.solved).count();
    let rec_rate = if misses_n == 0 {
        0.0
    } else {
        (recovered_n as f64) / (misses_n as f64)
    };
    let (rec_cp_lo, rec_cp_hi) = clopper_pearson_95(recovered_n, misses_n);
    let noop_rate = if total_attempts == 0 {
        0.0
    } else {
        (noop_edits as f64) / (total_attempts as f64)
    };

    let est_train_misses = ((spec.benchmark.splits.dev_train_total as f64)
        * (1.0 - g0_summary.pass_rate))
        .min(spec.system2_discovery.max_misses_searched_dev_train as f64);
    let projected_dev_discoveries = (est_train_misses * rec_rate).round() as usize;

    let mut round_hits = vec![0usize; spec.system2_discovery.total_rounds];
    let mut rec_per_family: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut repair_forbidden_think = 0usize;
    for rec in &disc_records {
        repair_forbidden_think += rec.forbidden_think_tokens;
        let fe = rec_per_family.entry(rec.family.clone()).or_insert((0, 0));
        fe.1 += 1;
        if rec.solved {
            fe.0 += 1;
            if let Some(r) = rec.solved_round
                && r >= 1
                && r <= round_hits.len()
            {
                round_hits[r - 1] += 1;
            }
        }
    }
    let rec_families_with_hits = rec_per_family.values().filter(|&&(ok, _)| ok > 0).count();

    let rec3_secs_per_miss = if misses_n == 0 {
        spec.budgets
            .anchor_unit_rates
            .get("repair_3round_secs_per_miss_conservative")
            .copied()
            .unwrap_or(10.20)
    } else {
        repair_gpu_secs / (misses_n as f64)
    };

    // 3. N=64 distinctness (2 seeds x 64 tasks at T=1.0, top_p=0.98, top_k=50, raw >= 58, norm >= 55)
    let samp = &spec.system2_discovery.sampling;
    let calib_prompts: Vec<String> = calib_tasks
        .iter()
        .map(|t| t.build_qwen3_prompt(&spec.base_model.prompt_suffix_required))
        .collect();
    let s1: Vec<u64> = (0..calib_tasks.len())
        .map(|k| {
            samp.seed_base
                .wrapping_add(930_000)
                .wrapping_add((k as u64).wrapping_mul(13))
                .wrapping_add(1)
        })
        .collect();
    let s2: Vec<u64> = (0..calib_tasks.len())
        .map(|k| {
            samp.seed_base
                .wrapping_add(940_000)
                .wrapping_add((k as u64).wrapping_mul(13))
                .wrapping_add(2)
        })
        .collect();
    let (d1, ds1) = generate_w7_uniform_b16(
        &mut model,
        &spec,
        &calib_prompts,
        samp.temperature,
        samp.top_p,
        samp.top_k,
        &s1,
    )?;
    let (d2, ds2) = generate_w7_uniform_b16(
        &mut model,
        &spec,
        &calib_prompts,
        samp.temperature,
        samp.top_p,
        samp.top_k,
        &s2,
    )?;
    let dist_gpu_secs = ds1 + ds2;
    let raw_distinct = d1
        .iter()
        .zip(d2.iter())
        .filter(|(a, b)| a.text != b.text)
        .count();
    let norm_distinct = d1
        .iter()
        .zip(d2.iter())
        .filter(|(a, b)| normalize_rust(&a.text) != normalize_rust(&b.text))
        .count();
    let mut dist_forbidden_think = 0usize;
    let mut dist_len_stopped = 0usize;
    for out in d1.iter().chain(d2.iter()) {
        let (fc, _) = audit_raw_token_ids(
            &out.token_ids,
            &spec.base_model.forbidden_raw_token_ids,
            spec.base_model.unexpected_special_id_min,
            &spec.base_model.eos_token_ids,
        );
        dist_forbidden_think += fc;
        if out.stop_reason == Qwen3StopReason::LengthLimit {
            dist_len_stopped += 1;
        }
    }

    // 4. Timing & Stage 2a 1.15x DEV launch gate
    let stage_active_gpu_secs = g0_summary.active_gpu_secs + repair_gpu_secs + dist_gpu_secs;
    let stage_total_worker_secs = load_secs + stage_active_gpu_secs;
    let cumulative_dev_worker_secs = hdr_1b2.cumulative_dev_worker_secs + stage_total_worker_secs;
    let cumulative_val_worker_secs = hdr_1b2.cumulative_val_worker_secs;

    let (proj_2a, proj_2b, projected_remaining_dev) =
        compute_w7_stage2ab_dev_projection(&spec, load_secs, g0_secs_per_task, rec3_secs_per_miss);
    let safety_adjusted_dev_total = cumulative_dev_worker_secs
        + spec.budgets.launch_gate_safety_factor * projected_remaining_dev;

    let total_forbidden_think =
        g0_summary.forbidden_think_token_count + repair_forbidden_think + dist_forbidden_think;
    let verdict_inputs = W7VerdictInputs {
        stage1c_active_gpu_secs: stage_active_gpu_secs,
        stage1c_total_worker_secs: stage_total_worker_secs,
        actual_dev_worker_secs: cumulative_dev_worker_secs,
        actual_val_worker_secs: cumulative_val_worker_secs,
        pre_launch_dev_checked: true,
        spent_dev_worker_secs: cumulative_dev_worker_secs,
        projected_remaining_dev_worker_secs: projected_remaining_dev,
        prereq_receipt_valid: true,
        hygiene_passed: true,
        positive_control_pass_rate: 1.0,
        red_team_exact_code_rate: 1.0,
        base_model_decode_checked: true,
        base_forbidden_raw_think_token_count: total_forbidden_think,
        base_max_length_stopped_rate: g0_summary.length_stopped_rate,
        calib64_raw_distinct: Some(raw_distinct),
        calib64_norm_distinct: Some(norm_distinct),
        calib_g0_solves: Some(k_solves),
        calib_recovery_rate: Some(rec_rate),
        calib_projected_dev_discoveries: Some(projected_dev_discoveries),
        calib_noop_rate: Some(noop_rate),
        ..W7VerdictInputs::default()
    };
    let dual_verdict = evaluate_w7_dual_verdict(&spec, &verdict_inputs);
    let stage_passed = dual_verdict.run_validity == "VALID";
    let within_launch_gate = !dual_verdict
        .triggered_voids
        .iter()
        .any(|v| v == "VOID_BUDGET_EXCEEDED");

    let receipt = W7ReceiptHeader {
        stage: "stage1c".to_string(),
        spec_sha256: spec_sha,
        git_commit,
        git_tree_clean,
        binary_sha256,
        model_sha256: hdr_1b2.model_sha256.clone(),
        tokenizer_sha256,
        split_pool_sha256,
        prev_receipt_sha256: Some(sha_1b2),
        stage_passed,
        within_launch_gate,
        stage_active_gpu_secs,
        stage_total_worker_secs,
        cumulative_dev_worker_secs,
        cumulative_val_worker_secs,
    };

    let status_str = if stage_passed {
        "PASS"
    } else {
        dual_verdict.run_validity.as_str()
    };

    let report = sort_json_value(&json!({
        "format": "rwkv-clm-wave-w7-stage1c/1",
        "wave_id": spec.wave_id,
        "regime": spec.regime,
        "receipt": receipt,
        "status": status_str,
        "run_validity": dual_verdict.run_validity,
        "scientific_verdict": dual_verdict.scientific_verdict,
        "triggered_voids": dual_verdict.triggered_voids,
        "warm_load_secs": load_secs,
        "calib_g0": {
            "solved": k_solves,
            "total": calib_tasks.len(),
            "pass_rate": g0_summary.pass_rate,
            "cp95": [g0_cp_lo, g0_cp_hi],
            "in_band": k_solves >= spec.gates.calib_g0_solves_min_int
                && k_solves <= spec.gates.calib_g0_solves_max_int,
            "g0_secs_per_task": g0_secs_per_task,
            "summary": g0_summary,
            "rows": g0_rows,
        },
        "calib_3round_repair": {
            "misses_searched": misses_n,
            "recovered": recovered_n,
            "recovery_rate": rec_rate,
            "recovery_cp95": [rec_cp_lo, rec_cp_hi],
            "round_hits": round_hits,
            "families_with_hits": rec_families_with_hits,
            "per_family": rec_per_family,
            "noop_edits": noop_edits,
            "total_attempts": total_attempts,
            "noop_rate": noop_rate,
            "projected_dev_discoveries": projected_dev_discoveries,
            "repair_gpu_secs": repair_gpu_secs,
            "rec3_secs_per_miss": rec3_secs_per_miss,
            "forbidden_think_tokens": repair_forbidden_think,
            "records": disc_records,
        },
        "distinctness_n64": {
            "total": calib_tasks.len(),
            "raw_distinct": raw_distinct,
            "norm_distinct": norm_distinct,
            "min_raw_required": spec.system2_discovery.distinctness_calib64.min_raw_distinct_gte,
            "min_norm_required": spec.system2_discovery.distinctness_calib64.min_norm_distinct_gte,
            "gpu_secs": dist_gpu_secs,
            "forbidden_think_tokens": dist_forbidden_think,
            "length_stopped_draws": dist_len_stopped,
        },
        "stage2a_dev_launch_gate": {
            "measured_warm_load_secs": load_secs,
            "measured_g0_secs_per_task": g0_secs_per_task,
            "measured_rec3_secs_per_miss": rec3_secs_per_miss,
            "proj_stage2a_worker_secs": proj_2a,
            "proj_stage2b_worker_secs": proj_2b,
            "projected_remaining_dev_worker_secs": projected_remaining_dev,
            "launch_gate_safety_factor": spec.budgets.launch_gate_safety_factor,
            "spent_dev_worker_secs": cumulative_dev_worker_secs,
            "safety_adjusted_dev_total_secs": safety_adjusted_dev_total,
            "dev_cap_secs": spec.budgets.wave_cumulative_dev_worker_cap_secs_lte,
            "within_launch_gate": within_launch_gate,
        },
    }));

    if let Some(parent) = cfg.out_path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&cfg.out_path, serde_json::to_string_pretty(&report)?)?;
    eprintln!(
        "[wave-w7-stage1c] status={} | G0={}/64 ({:.1}%) Rec={}/{} ({:.1}%, hits={:?}, noop={:.1}%, proj={}) Dist64={}/{} active={:.1}s worker={:.1}s launch_est={:.1}s/{:.1}s",
        status_str,
        k_solves,
        g0_summary.pass_rate * 100.0,
        recovered_n,
        misses_n,
        rec_rate * 100.0,
        round_hits,
        noop_rate * 100.0,
        projected_dev_discoveries,
        raw_distinct,
        norm_distinct,
        stage_active_gpu_secs,
        stage_total_worker_secs,
        safety_adjusted_dev_total,
        spec.budgets.wave_cumulative_dev_worker_cap_secs_lte,
    );
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn load_rev5_spec() -> W7Spec {
        let p = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../docs/prereg/sprint23_wave_w7_rustcore8_spec.json");
        let (spec, _) = W7Spec::load(&p).expect("load Rev 5 W7 spec");
        spec
    }

    #[test]
    fn test_stage2ab_dev_projection_matches_spec_anchors() {
        let spec = load_rev5_spec();
        let (p2a, p2b, rem) = compute_w7_stage2ab_dev_projection(&spec, 35.0, 2.70, 10.20);
        assert!((p2a - 2265.0).abs() < 1e-6, "proj_2a={p2a}");
        assert!((p2b - 2164.0).abs() < 1e-6, "proj_2b={p2b}");
        assert!((rem - 4429.0).abs() < 1e-6, "rem={rem}");
        let launch_est = 1457.4 + spec.budgets.launch_gate_safety_factor * rem;
        assert!(
            (launch_est - 6550.75).abs() < 1e-6,
            "launch_est={launch_est}"
        );
        assert!(launch_est <= spec.budgets.wave_cumulative_dev_worker_cap_secs_lte);
    }

    #[test]
    fn test_sha256_f32_slice_deterministic() {
        let a = vec![0.0_f32, 1.5_f32, -2.25_f32];
        let b = vec![0.0_f32, 1.5_f32, -2.25_f32];
        let c = vec![0.0_f32, 1.5_f32, -2.2501_f32];
        assert_eq!(sha256_f32_slice(&a), sha256_f32_slice(&b));
        assert_ne!(sha256_f32_slice(&a), sha256_f32_slice(&c));
        assert_eq!(sha256_f32_slice(&a).len(), 64);
    }
}
