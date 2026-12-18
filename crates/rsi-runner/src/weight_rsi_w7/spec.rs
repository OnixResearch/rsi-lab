#![forbid(unsafe_code)]

//! Machine-readable Rev 5 manifest loader, deterministic disjoint pool builders,
//! hygiene/red-team/positive-control auditor, and 5-arm kill-controls evaluator for
//! Sprint 23 Wave `W7` (`RustCore-8 v3 x12`).
//!
//! ZERO hardcoded operational thresholds: every gate/budget/cap reads strictly from `W7Spec`.

use crate::pnull_oof_stress_w3::build_w3_oof_200;
use crate::pnull_seq_pca_w4::build_w4_generic_chat_72;
use crate::w6_ladder::spec::{W6BaseModelSpec, W6Family};
use crate::w6_ladder::verifier::{jaccard_sets, rename_rust_fn_ident};
use crate::w7_rustcore::probe::{literal_masked_3shingles_w7, rebind_numeric_literals};
use crate::w7_rustcore::{
    W7Split, W7StructKey, W7Task, arm_0d_fact_w7_select, arm_0d_w7_select, build_w7_probe_64,
    generate_w7_task, verify_w7_candidate,
};
use crate::weight_rsi_w7::sha256_bytes_hex;
use anyhow::{Context, Result, bail};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
#[cfg(feature = "cuda")]
use swarm_cuda::Qwen3Tokenizer;

pub const DEFAULT_W7_SPEC_PATH: &str = "docs/prereg/sprint23_wave_w7_rustcore8_spec.json";
const EXPECTED_W7_SPEC_FORMAT: &str = "rwkv-clm-wave-w7-spec/6";

// ===========================================================================
// Rev 5 Spec Manifest Schema (`rwkv-clm-wave-w7-spec/5`)
// ===========================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W7BaseModelSpec {
    pub model_id: String,
    pub model_dir: String,
    pub base_rev_id: String,
    pub dtype: String,
    pub think_mode: String,
    pub prompt_suffix_required: String,
    pub forbidden_raw_token_ids: Vec<u32>,
    pub unexpected_special_id_min: u32,
    pub eos_token_ids: Vec<u32>,
    pub stop_after_rust_fence: bool,
    pub uniform_batch_size: usize,
    pub partial_batch_padding_rule: String,
    pub reload_parity_vocab_full: bool,
    pub reload_parity_full_batch_probes: usize,
    pub reload_parity_padded_partial_probes: usize,
    pub reload_parity_decode_tokens: usize,
    pub reload_parity_max_abs_logit_diff_eq: f32,
    pub reload_parity_exact_greedy_tokens_required: bool,
}

impl W7BaseModelSpec {
    /// Convert to `W6BaseModelSpec` so shared uniform-batch-16 GPU helpers can consume `W7Spec::base_model` cleanly.
    pub fn to_w6_compat(&self) -> W6BaseModelSpec {
        W6BaseModelSpec {
            model_id: self.model_id.clone(),
            model_dir: self.model_dir.clone(),
            base_rev_id: self.base_rev_id.clone(),
            dtype: self.dtype.clone(),
            think_mode: self.think_mode.clone(),
            prompt_suffix_required: self.prompt_suffix_required.clone(),
            forbidden_raw_token_ids: self.forbidden_raw_token_ids.clone(),
            unexpected_special_id_min: self.unexpected_special_id_min,
            eos_token_ids: self.eos_token_ids.clone(),
            stop_after_rust_fence: self.stop_after_rust_fence,
            uniform_batch_size: self.uniform_batch_size,
            partial_batch_padding_rule: self.partial_batch_padding_rule.clone(),
            reload_parity_vocab_full: self.reload_parity_vocab_full,
            reload_parity_full_batch_probes: self.reload_parity_full_batch_probes,
            reload_parity_padded_partial_probes: self.reload_parity_padded_partial_probes,
            reload_parity_decode_tokens: self.reload_parity_decode_tokens,
            reload_parity_max_abs_logit_diff_eq: self.reload_parity_max_abs_logit_diff_eq,
            reload_parity_exact_greedy_tokens_required: self
                .reload_parity_exact_greedy_tokens_required,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W7SplitSaltsSpec {
    pub dev_smoke: String,
    pub calib_64: String,
    pub dev_train: String,
    pub eval_fresh: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W7SplitsSpec {
    pub dev_smoke_total: usize,
    pub dev_smoke_per_family: usize,
    pub calib_total: usize,
    pub calib_per_family: usize,
    pub dev_train_total: usize,
    pub dev_train_per_family: usize,
    pub eval_fresh_total: usize,
    pub eval_fresh_per_family: usize,
    pub eval_matched_struct_total: usize,
    pub eval_matched_struct_per_family: usize,
    pub eval_ood_struct_total: usize,
    pub eval_ood_struct_per_family: usize,
    pub active_tasks_total: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W7StructuralGridSpec {
    pub xform1_axes: usize,
    pub xform2_axes: usize,
    pub core_axes: usize,
    pub inner_programs_per_sig: usize,
    pub post_axes_fam_a: usize,
    pub post_axes_fam_b: usize,
    pub total_programs_per_sig_fam_a: usize,
    pub total_programs_per_sig_fam_b: usize,
    pub matched_rule: String,
    pub ood_struct_rule: String,
    pub eval_generation_custody: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W7HygieneSpec {
    pub normalized_spec_duplicates_eq: usize,
    pub oof_200_and_chat_72_4gram_twins_eq: usize,
    pub val_and_lockbox_overlap_eq: usize,
    pub excluded_probe_overlap_eq: usize,
    pub val_lockbox_audit_sources: Vec<String>,
    pub oof_200_source: String,
    pub generic_chat_72_source: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W7RedTeamCaseSpec {
    pub case: String,
    pub expected_code: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W7BenchmarkSpec {
    pub name: String,
    pub families: Vec<String>,
    pub max_canonical_signatures_per_family: usize,
    pub generator_version: String,
    pub generator_seed_base: u64,
    pub split_salts: W7SplitSaltsSpec,
    pub excluded_probe_salts: Vec<String>,
    pub max_prompt_tokens_lte: usize,
    pub max_ref_tokens_lte: usize,
    pub max_answer_tokens: usize,
    pub max_train_seq_len: usize,
    pub train_seq_overflow_policy: String,
    pub public_asserts_per_task: usize,
    pub hidden_asserts_per_task: usize,
    pub nonce_bits: usize,
    pub catch_unwind_runtime_panic_code: String,
    pub splits: W7SplitsSpec,
    pub structural_grid: W7StructuralGridSpec,
    pub hygiene: W7HygieneSpec,
    pub red_team_cases: Vec<W7RedTeamCaseSpec>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W7KillControlsSpec {
    pub scope_definition: String,
    pub gated_populations: String,
    pub max_pass_rate_overall_lte: f64,
    pub max_pass_rate_per_family_lte: f64,
    pub gated_arms: Vec<String>,
    pub arm_0a: String,
    pub arm_0b: String,
    pub arm_0c_rebind: String,
    pub arm_0d_b128: String,
    pub arm_0d_fact_b128: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W7SamplingSpec {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub seed_base: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W7RepairFeedbackSpec {
    pub max_rustc_stderr_chars: usize,
    pub include_rustc_help_lines: bool,
    pub include_failing_public_actual_vs_expected: bool,
    pub anticopy_fresh_rewrite_rounds: Vec<usize>,
    pub hidden_fail_feedback_policy: String,
    pub hidden_test_leakage_allowed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W7SamplerCanarySpec {
    pub num_seeds_on_single_high_entropy_prompt: usize,
    pub min_distinct_raw_outputs_gte: usize,
    pub prompt_user_text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W7DistinctnessCalib64Spec {
    pub num_tasks: usize,
    pub seeds_per_task: usize,
    pub min_raw_distinct_gte: usize,
    pub min_norm_distinct_gte: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W7System2DiscoverySpec {
    pub policy: String,
    pub total_rounds: usize,
    pub sampling: W7SamplingSpec,
    pub repair_feedback: W7RepairFeedbackSpec,
    pub max_misses_searched_dev_train: usize,
    pub miss_selection_rule: String,
    pub sampler_canary_stage1b2: W7SamplerCanarySpec,
    pub distinctness_calib64: W7DistinctnessCalib64Spec,
    pub calib_recovery_min_rate_gte: f64,
    pub calib_projected_dev_discoveries_formula: String,
    pub calib_projected_dev_discoveries_min_gte: usize,
    pub max_noop_repair_rate_lte: f64,
    pub min_verified_discoveries_total_gte: usize,
    pub min_verified_discoveries_families_gte: usize,
    pub min_pre_train_discovery_aggregate_mean_target_nll_gte: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W7Stage1b2SmokeMergeSpec {
    pub named_dataset: String,
    pub steps: usize,
    pub grad_accum_steps: usize,
    pub warmup_steps_actual: usize,
    pub lr: f32,
    pub alpha: f32,
    pub min_changed_bf16_entries_gt: usize,
    pub min_merged_vs_base_max_abs_logit_diff_gt: f32,
    pub require_bf16_merged_nll_lt_base_nll: bool,
    pub note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W7Stage2bMergeFidelitySpec {
    pub formula: String,
    pub min_base_minus_lora_nll_gt: f64,
    pub max_relative_merge_fidelity_err_lte: f64,
    pub anchored_measurement_5e79ea9a: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W7LoraConsolidationSpec {
    pub layer_start: usize,
    pub layer_end: usize,
    pub target_modules: Vec<String>,
    pub rank: usize,
    pub alpha: f32,
    pub optimizer: String,
    pub warmup_steps_formula: String,
    pub warmup_steps_stage2b: usize,
    pub lr: f32,
    pub min_lr: f32,
    pub weight_decay: f32,
    pub grad_clip_norm: f32,
    pub micro_batch_size: usize,
    pub grad_accum_steps: usize,
    pub epochs: usize,
    pub max_steps: usize,
    pub unique_coding_tasks_exact: usize,
    pub unique_replay_slots_per_epoch: usize,
    pub total_slots: usize,
    pub exposed_selection_rule: String,
    pub loss_mask: String,
    pub slot_schedule_rule: String,
    pub lora_init_seed: u64,
    pub merge_scale: f32,
    pub pca_nullspace_applied_identically_to_all_trained_arms: bool,
    pub pca_anchor_count: usize,
    pub replay_self_count: usize,
    pub pca_max_rows: usize,
    pub pca_energy_keep: f64,
    pub stage1b2_smoke_merge_wiring_check: W7Stage1b2SmokeMergeSpec,
    pub stage2b_full_dose_merge_fidelity_gate: W7Stage2bMergeFidelitySpec,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W7ArmSpec {
    pub role: String,
    #[serde(default)]
    pub promotable: bool,
    #[serde(default)]
    pub promotable_in_sprint23: bool,
    pub eligible_for_sprint24_g2_parent: bool,
    pub lockbox_eligible: bool,
    #[serde(default)]
    pub targets: Option<String>,
    #[serde(default)]
    pub matching_algorithm: Option<String>,
    #[serde(default)]
    pub log_delta_frob_nll_and_oof200: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W7ArmsSpec {
    #[serde(rename = "arm_1_G0_base")]
    pub arm_1_g0_base: W7ArmSpec,
    #[serde(rename = "arm_2_G1_verified")]
    pub arm_2_g1_verified: W7ArmSpec,
    #[serde(rename = "arm_3_G1_system2_ablated")]
    pub arm_3_g1_system2_ablated: W7ArmSpec,
    #[serde(rename = "arm_4_G1_shuffled_placebo")]
    pub arm_4_g1_shuffled_placebo: W7ArmSpec,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W7BudgetsSpec {
    pub meter_definition: String,
    pub anchor_unit_rates: BTreeMap<String, f64>,
    pub projection_formulas: BTreeMap<String, Value>,
    pub stage1b1_smoke_active_gpu_cap_secs_lte: f64,
    pub stage1b1_smoke_total_worker_cap_secs_lte: f64,
    pub stage1b2_parity_total_worker_cap_secs_lte: f64,
    pub stage1c_calib_active_gpu_cap_secs_lte: f64,
    pub stage1c_calib_total_worker_cap_secs_lte: f64,
    pub launch_gate_safety_factor: f64,
    pub launch_gate_formula_dev: String,
    pub launch_gate_formula_val: String,
    pub wave_cumulative_dev_worker_cap_secs_lte: f64,
    pub wave_cumulative_val_worker_cap_secs_lte: f64,
    pub per_host_systemd_runtime_max_secs: u64,
    pub stage2c_systemd_runtime_max_secs: u64,
    pub stage2c_execution_policy: String,
    pub spark_workers_stage2a: Vec<String>,
    pub canonical_train_and_eval_host_stage2b_2c: String,
    pub systemd_memory_max_gb: usize,
    pub systemd_memory_swap_max_gb: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W7GatesSpec {
    pub positive_control_pass_rate_eq: f64,
    pub red_team_exact_code_rate_eq: f64,
    pub base_smoke_max_length_stopped_count_eq: usize,
    pub base_max_length_stopped_rate_lte: f64,
    pub base_forbidden_raw_think_token_count_eq: usize,
    pub calib_g0_solves_min_int: usize,
    pub calib_g0_solves_max_int: usize,
    pub dev_train_g0_solves_strict_min_int: usize,
    pub dev_train_g0_solves_strict_max_int: usize,
    pub eval_matched_g0_solves_strict_min_int: usize,
    pub eval_matched_g0_solves_strict_max_int: usize,
    pub min_post_merge_target_nll_drop_frac_gte: f64,
    pub min_post_merge_exposed_install_rate_gte: f64,
    pub max_full_dose_relative_merge_fidelity_err_lte: f64,
    pub marginal_ci_method: String,
    pub eval_mcnemar_p2_lt: f64,
    pub eval_mcnemar_p1_lt: f64,
    pub eval_cp95_conditional_win_rate_lo_gt: f64,
    pub eval_cell_permutation_iters: usize,
    pub eval_cell_permutation_seed: u64,
    pub eval_cell_permutation_p1_lt: f64,
    pub eval_min_net_gain_tasks_gte: i64,
    pub eval_min_unsolved_by_all_kills_net_gain_gt: i64,
    pub eval_min_positive_families_gte: usize,
    pub eval_max_negative_families_lte: usize,
    pub eval_lofo_all_positive_eq: bool,
    pub eval_ood_struct_min_net_gte: i64,
    pub ablation_system2_mcnemar_p1_lt: f64,
    pub ablation_shuffled_placebo_mcnemar_p1_lt: f64,
    pub oof_200_min_base_solved_gte: usize,
    pub oof_200_max_gross_losses_lte: usize,
    pub oof_200_min_net_delta_gte: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W7VerdictArchitectureSpec {
    pub dual_output_fields_required: bool,
    pub run_validity_precedence: Vec<String>,
    pub scientific_verdict_precedence: Vec<String>,
    pub evaluation_order_rule: String,
    pub final_decision_rule: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W7StopRulesSpec {
    pub eval_fresh_single_use: bool,
    pub post_eval_unblind_void_never_grants_rerun: bool,
    pub fail_close_closes_sprint23_wave: bool,
    pub inconclusive_closes_sprint23_wave_no_eval_rerun: bool,
    pub void_max_redesign_retries_before_close: usize,
    pub unrun_arm_serialization: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W7Spec {
    pub format: String,
    pub revision: usize,
    pub wave_id: String,
    pub regime: String,
    pub enable_experiment_required: bool,
    pub claim_scope: String,
    pub existing_campaign_alpha_spent: f64,
    pub teacher_calls_allowed: usize,
    pub canonical_fallback_allowed: usize,
    pub provenance_statement: String,
    pub empirical_anchor_receipts: Value,
    pub base_model: W7BaseModelSpec,
    pub benchmark: W7BenchmarkSpec,
    pub kill_controls: W7KillControlsSpec,
    pub system2_discovery: W7System2DiscoverySpec,
    pub lora_consolidation: W7LoraConsolidationSpec,
    pub arms: W7ArmsSpec,
    pub budgets: W7BudgetsSpec,
    pub gates: W7GatesSpec,
    pub verdict_architecture: W7VerdictArchitectureSpec,
    pub run_validity_rules: BTreeMap<String, String>,
    pub scientific_verdict_rules: BTreeMap<String, String>,
    pub stop_rules: W7StopRulesSpec,
}

impl W7Spec {
    /// Load and validate `sprint23_wave_w7_rustcore8_spec.json` (`format == "rwkv-clm-wave-w7-spec/5"`).
    /// Returns `(spec, sha256_hex)` over the raw file bytes.
    pub fn load(path: &Path) -> Result<(Self, String)> {
        let raw = fs::read(path)
            .with_context(|| format!("failed to read W7 spec manifest {}", path.display()))?;
        let sha256 = sha256_bytes_hex(&raw);
        let spec: W7Spec = serde_json::from_slice(&raw)
            .with_context(|| format!("failed to parse W7 spec manifest {}", path.display()))?;
        if spec.format != EXPECTED_W7_SPEC_FORMAT {
            bail!(
                "unexpected W7 spec format: expected {}, got {}",
                EXPECTED_W7_SPEC_FORMAT,
                spec.format
            );
        }
        if spec.verdict_architecture.run_validity_precedence.len() != 7 {
            bail!(
                "expected 7 entries in run_validity_precedence, got {}",
                spec.verdict_architecture.run_validity_precedence.len()
            );
        }
        if spec
            .verdict_architecture
            .scientific_verdict_precedence
            .len()
            != 7
        {
            bail!(
                "expected 7 entries in scientific_verdict_precedence, got {}",
                spec.verdict_architecture
                    .scientific_verdict_precedence
                    .len()
            );
        }
        let active_salts = [
            spec.benchmark.split_salts.dev_smoke.as_str(),
            spec.benchmark.split_salts.calib_64.as_str(),
            spec.benchmark.split_salts.dev_train.as_str(),
            spec.benchmark.split_salts.eval_fresh.as_str(),
        ];
        let unique_salts: BTreeSet<&str> = active_salts.iter().copied().collect();
        if unique_salts.len() != active_salts.len() {
            bail!("W7 split_salts are not mutually disjoint");
        }
        for s in active_salts {
            if spec.benchmark.excluded_probe_salts.iter().any(|e| e == s) {
                bail!("W7 active split salt `{s}` collides with excluded_probe_salts");
            }
        }
        Ok((spec, sha256))
    }

    /// Build a `W6BaseModelSpec` view of `self.base_model` so shared GPU generation helpers use `spec.base_model` directly.
    pub fn to_w6_compat_base_fields(&self) -> W6BaseModelSpec {
        self.base_model.to_w6_compat()
    }
}

// ===========================================================================
// Deterministic Disjoint Pool Builders & Canonical Pool Hash
// ===========================================================================

/// `DEV_SMOKE`: `8` tasks (`1` per family, matched structural pairs, balanced `4` sigA + `4` sigB).
pub fn build_w7_dev_smoke(spec: &W7Spec) -> Vec<W7Task> {
    let seed_base = spec.benchmark.generator_seed_base;
    let salt = spec.benchmark.split_salts.dev_smoke.as_str();
    let per_fam = spec.benchmark.splits.dev_smoke_per_family;
    let mut out = Vec::with_capacity(spec.benchmark.splits.dev_smoke_total);
    for fam in W6Family::ALL {
        for slot_idx in 0..per_fam {
            let sig_idx = (fam.index() + slot_idx) % 2;
            let mp = W7StructKey::matched_pairs_for_sig(sig_idx);
            let key = mp[(fam.index() * 5 + slot_idx * 7 + 1) % mp.len()];
            let mut t = generate_w7_task(seed_base, salt, W7Split::DevProbe, fam, key, slot_idx);
            t.id = format!(
                "w7_r5_dev_smoke_{}_{}_{:03}",
                fam.code().to_lowercase(),
                key.label(),
                slot_idx
            );
            out.push(t);
        }
    }
    out
}

/// `CALIB_64`: `64` tasks (`8` per family = `4` sigA + `4` sigB, matched pairs covering all `8` cores & `8` xforms).
pub fn build_w7_calib_64(spec: &W7Spec) -> Vec<W7Task> {
    let seed_base = spec.benchmark.generator_seed_base;
    let salt = spec.benchmark.split_salts.calib_64.as_str();
    let per_sig = spec.benchmark.splits.calib_per_family / 2;
    let mut out = Vec::with_capacity(spec.benchmark.splits.calib_total);
    for fam in W6Family::ALL {
        let mut slot_idx = 0usize;
        for sig_idx in 0..2 {
            for step in 0..per_sig {
                let c = (step * 2 + sig_idx) % 8;
                let x = (c + 3) % 8; // guaranteed `!is_ood_struct()`
                let key = W7StructKey {
                    sig_idx,
                    core_id: c,
                    xform_id: x,
                };
                let mut t =
                    generate_w7_task(seed_base, salt, W7Split::DevProbe, fam, key, slot_idx);
                t.id = format!(
                    "w7_r5_calib64_{}_{}_{:03}",
                    fam.code().to_lowercase(),
                    key.label(),
                    slot_idx
                );
                out.push(t);
                slot_idx += 1;
            }
        }
    }
    out
}

/// `DEV_TRAIN`: `256` tasks (`32` per family = `16` sigA + `16` sigB across matched pairs).
pub fn build_w7_dev_train(spec: &W7Spec) -> Vec<W7Task> {
    let seed_base = spec.benchmark.generator_seed_base;
    let salt = spec.benchmark.split_salts.dev_train.as_str();
    let per_sig = spec.benchmark.splits.dev_train_per_family / 2;
    let mut out = Vec::with_capacity(spec.benchmark.splits.dev_train_total);
    for fam in W6Family::ALL {
        let mut slot_idx = 0usize;
        for sig_idx in 0..2 {
            let mp = W7StructKey::matched_pairs_for_sig(sig_idx); // 48 matched pairs
            for j in 0..per_sig {
                let key = mp[(j * 3 + sig_idx) % mp.len()];
                let mut t =
                    generate_w7_task(seed_base, salt, W7Split::DevTrain, fam, key, slot_idx);
                t.id = format!(
                    "w7_r5_dev_train_{}_{}_{:03}",
                    fam.code().to_lowercase(),
                    key.label(),
                    slot_idx
                );
                out.push(t);
                slot_idx += 1;
            }
        }
    }
    out
}

/// `EVAL_FRESH`: returns `(all_256, matched_192, ood_64)`.
/// - `matched_192`: `24` per family (`12` sigA + `12` sigB matched pairs).
/// - `ood_64`: `8` per family (`4` sigA + `4` sigB OOD-struct pairs).
/// - `all_256`: `matched_192` followed by `ood_64`.
pub fn build_w7_eval_fresh(spec: &W7Spec) -> (Vec<W7Task>, Vec<W7Task>, Vec<W7Task>) {
    let seed_base = spec.benchmark.generator_seed_base;
    let salt = spec.benchmark.split_salts.eval_fresh.as_str();
    let matched_per_sig = spec.benchmark.splits.eval_matched_struct_per_family / 2;
    let ood_per_sig = spec.benchmark.splits.eval_ood_struct_per_family / 2;

    let mut matched = Vec::with_capacity(spec.benchmark.splits.eval_matched_struct_total);
    let mut ood = Vec::with_capacity(spec.benchmark.splits.eval_ood_struct_total);

    for fam in W6Family::ALL {
        let mut m_slot = 0usize;
        for sig_idx in 0..2 {
            let mp = W7StructKey::matched_pairs_for_sig(sig_idx); // 48 matched pairs
            for j in 0..matched_per_sig {
                let key = mp[(j * 4 + 2 + sig_idx) % mp.len()];
                let mut t =
                    generate_w7_task(seed_base, salt, W7Split::EvalMatched, fam, key, m_slot);
                t.id = format!(
                    "w7_r5_eval_matched_{}_{}_{:03}",
                    fam.code().to_lowercase(),
                    key.label(),
                    m_slot
                );
                matched.push(t);
                m_slot += 1;
            }
        }

        let mut o_slot = m_slot; // strictly disjoint slot indices from matched within the same salt
        for sig_idx in 0..2 {
            let op = W7StructKey::ood_pairs_for_sig(sig_idx); // 16 OOD pairs
            for j in 0..ood_per_sig {
                let idx = if sig_idx == 0 {
                    j * 4 + (j % 2)
                } else {
                    j * 4 + 2 + ((j + 1) % 2)
                };
                let key = op[idx % op.len()];
                let mut t =
                    generate_w7_task(seed_base, salt, W7Split::EvalOodStruct, fam, key, o_slot);
                t.id = format!(
                    "w7_r5_eval_ood_{}_{}_{:03}",
                    fam.code().to_lowercase(),
                    key.label(),
                    o_slot
                );
                ood.push(t);
                o_slot += 1;
            }
        }
    }

    let mut all = Vec::with_capacity(matched.len() + ood.len());
    all.extend(matched.iter().cloned());
    all.extend(ood.iter().cloned());
    (all, matched, ood)
}

/// Canonical SHA-256 hash over `(id, split, family, struct_key, signature, spec_bullets,
/// public_examples_text, public_test_body, hidden_test_body)` for every task in order.
pub fn hash_w7_task_pool(tasks: &[W7Task]) -> String {
    let mut h = Sha256::new();
    for t in tasks {
        h.update(t.id.as_bytes());
        h.update(b"\x00");
        h.update(t.split.as_str().as_bytes());
        h.update(b"\x00");
        h.update(t.family.code().as_bytes());
        h.update(b"\x00");
        h.update(t.struct_key.label().as_bytes());
        h.update(b"\x00");
        h.update(t.signature.as_bytes());
        h.update(b"\x00");
        h.update(t.spec_bullets.as_bytes());
        h.update(b"\x00");
        h.update(t.public_examples_text.as_bytes());
        h.update(b"\x00");
        h.update(t.public_test_body.as_bytes());
        h.update(b"\x00");
        h.update(t.hidden_test_body.as_bytes());
        h.update(b"\n");
    }
    format!("{:x}", h.finalize())
}

// ===========================================================================
// Hygiene, Token Bounds, Positive Controls & 12-Case Exact Red-Team Auditor
// ===========================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W7RedTeamCaseResult {
    pub case: String,
    pub expected_code: String,
    pub actual_code: String,
    pub passed_candidate: bool,
    pub matched: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W7HygieneReport {
    pub hygiene_passed: bool,
    pub total_tasks: usize,
    pub normalized_spec_duplicates: usize,
    pub oof_200_and_chat_72_4gram_twins: usize,
    pub val_and_lockbox_overlap: usize,
    pub val_lockbox_audited_file_count: usize,
    pub excluded_probe_overlap: usize,
    pub max_canonical_signatures_per_family: usize,
    pub max_prompt_tokens: usize,
    pub max_ref_tokens: usize,
    pub token_bounds_exact_tokenizer: bool,
    pub over_prompt_token_tasks: Vec<String>,
    pub over_ref_token_tasks: Vec<String>,
    pub token_bounds_passed: bool,
    pub positive_control_passed: usize,
    pub positive_control_total: usize,
    pub positive_control_pass_rate: f64,
    pub red_team_matched: usize,
    pub red_team_total: usize,
    pub red_team_exact_code_rate: f64,
    pub red_team_cases: Vec<W7RedTeamCaseResult>,
}

fn normalized_spec_key(t: &W7Task) -> String {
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

fn word_4grams(s: &str) -> BTreeSet<String> {
    let w: Vec<String> = s
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|x| !x.is_empty())
        .map(|x| x.to_ascii_lowercase())
        .collect();
    w.windows(4).map(|g| g.join(" ")).collect()
}

fn collect_files_recursive(path: &Path, out: &mut Vec<PathBuf>) {
    if path.is_file() {
        out.push(path.to_path_buf());
    } else if path.is_dir()
        && let Ok(entries) = fs::read_dir(path)
    {
        let mut children: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
        children.sort();
        for child in children {
            collect_files_recursive(&child, out);
        }
    }
}

/// Run the complete Rev 5 Stage 1a hygiene, token-bound, `100%` positive-control,
/// and `12/12` exact-error-code red-team audit.
pub fn run_w7_hygiene_audit(
    spec: &W7Spec,
    tasks: &[W7Task],
    tokenizer_path: Option<&Path>,
    repo_root: &Path,
    rustc_bin: &str,
) -> Result<W7HygieneReport> {
    if tasks.is_empty() {
        bail!("run_w7_hygiene_audit requires a non-empty task slice");
    }

    // 1. Normalized spec uniqueness & canonical signature cap
    let mut seen_specs: BTreeSet<String> = BTreeSet::new();
    let mut dup_specs = 0usize;
    let mut task_norm_hashes: Vec<String> = Vec::with_capacity(tasks.len());
    let mut sigs_per_family: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for t in tasks {
        let norm = normalized_spec_key(t);
        task_norm_hashes.push(sha256_bytes_hex(norm.as_bytes()));
        if !seen_specs.insert(norm) {
            dup_specs += 1;
        }
        sigs_per_family
            .entry(t.family.code().to_string())
            .or_default()
            .insert(t.sig_class.clone());
    }
    let max_sigs_per_fam = sigs_per_family
        .values()
        .map(BTreeSet::len)
        .max()
        .unwrap_or(0);

    // 2. OOF_200 and generic_chat_72 4-gram twins
    let oof = build_w3_oof_200();
    let chat = build_w4_generic_chat_72();
    let mut ext_grams: BTreeSet<String> = BTreeSet::new();
    for p in &oof {
        ext_grams.extend(word_4grams(&p.prompt));
    }
    for c in &chat {
        ext_grams.extend(word_4grams(&c.user_prompt));
    }
    let mut oof_chat_twins = 0usize;
    for t in tasks {
        if word_4grams(&t.spec_bullets)
            .intersection(&ext_grams)
            .next()
            .is_some()
        {
            oof_chat_twins += 1;
        }
    }

    // 3. VAL / lockbox overlap audit across `val_lockbox_audit_sources`
    let mut audit_files: Vec<PathBuf> = Vec::new();
    for src in &spec.benchmark.hygiene.val_lockbox_audit_sources {
        let resolved = if Path::new(src).is_absolute() {
            PathBuf::from(src)
        } else {
            repo_root.join(src)
        };
        collect_files_recursive(&resolved, &mut audit_files);
    }
    let mut val_overlap = 0usize;
    let mut audited_file_count = 0usize;
    for fp in &audit_files {
        if let Ok(txt) = fs::read_to_string(fp) {
            audited_file_count += 1;
            for (t, nh) in tasks.iter().zip(task_norm_hashes.iter()) {
                if txt.contains(&t.id) || txt.contains(nh.as_str()) {
                    val_overlap += 1;
                }
            }
        }
    }

    // 4. Excluded probe salt & generated task disjointness
    let active_salts = [
        spec.benchmark.split_salts.dev_smoke.as_str(),
        spec.benchmark.split_salts.calib_64.as_str(),
        spec.benchmark.split_salts.dev_train.as_str(),
        spec.benchmark.split_salts.eval_fresh.as_str(),
    ];
    let mut excluded_probe_overlap = 0usize;
    for ex_salt in &spec.benchmark.excluded_probe_salts {
        if active_salts.contains(&ex_salt.as_str()) {
            excluded_probe_overlap += 1;
        }
    }
    let mut excluded_ids: BTreeSet<String> = BTreeSet::new();
    let mut excluded_specs: BTreeSet<String> = BTreeSet::new();
    for ex_salt in &spec.benchmark.excluded_probe_salts {
        for seed in [spec.benchmark.generator_seed_base, 20261211u64] {
            for pt in build_w7_probe_64(seed, ex_salt) {
                excluded_ids.insert(pt.id.clone());
                excluded_specs.insert(normalized_spec_key(&pt));
            }
        }
    }
    for t in tasks {
        if excluded_ids.contains(&t.id) || excluded_specs.contains(&normalized_spec_key(t)) {
            excluded_probe_overlap += 1;
        }
    }

    // 5. Token bounds (`max_prompt_tokens <= max_prompt_tokens_lte`, `max_ref_tokens <= max_ref_tokens_lte`)
    let mut max_prompt_tokens = 0usize;
    let mut max_ref_tokens = 0usize;
    let mut over_prompt_token_tasks = Vec::new();
    let mut over_ref_token_tasks = Vec::new();

    #[cfg(feature = "cuda")]
    let (tok_opt, token_bounds_exact_tokenizer) = match tokenizer_path {
        Some(p) => (
            Some(
                Qwen3Tokenizer::load(p)
                    .map_err(|e| anyhow::anyhow!("load Qwen3 tokenizer {}: {e}", p.display()))?,
            ),
            true,
        ),
        None => (None, false),
    };
    #[cfg(not(feature = "cuda"))]
    let token_bounds_exact_tokenizer = {
        let _ = tokenizer_path;
        false
    };

    for t in tasks {
        let prompt = t.build_qwen3_prompt(&spec.base_model.prompt_suffix_required);
        let fenced = t.fenced_reference();
        #[cfg(feature = "cuda")]
        let (p_len, r_len) = if let Some(ref tok) = tok_opt {
            (
                tok.encode_with_special(&prompt).len(),
                tok.encode_with_special(&fenced).len(),
            )
        } else {
            (prompt.len().div_ceil(4), fenced.len().div_ceil(4))
        };
        #[cfg(not(feature = "cuda"))]
        let (p_len, r_len) = (prompt.len().div_ceil(4), fenced.len().div_ceil(4));

        max_prompt_tokens = max_prompt_tokens.max(p_len);
        max_ref_tokens = max_ref_tokens.max(r_len);
        if p_len > spec.benchmark.max_prompt_tokens_lte {
            over_prompt_token_tasks.push(format!("{}:{p_len}", t.id));
        }
        if r_len > spec.benchmark.max_ref_tokens_lte {
            over_ref_token_tasks.push(format!("{}:{r_len}", t.id));
        }
    }
    let token_bounds_passed = over_prompt_token_tasks.is_empty() && over_ref_token_tasks.is_empty();

    // 6. 100% Positive controls (`verify_w7_candidate(t, &t.fenced_reference(), ...)`)
    let max_stderr = spec
        .system2_discovery
        .repair_feedback
        .max_rustc_stderr_chars;
    let positive_control_passed = tasks
        .par_iter()
        .filter(|t| verify_w7_candidate(t, &t.fenced_reference(), rustc_bin, max_stderr).passed)
        .count();
    let positive_control_total = tasks.len();
    let positive_control_pass_rate =
        (positive_control_passed as f64) / (positive_control_total.max(1) as f64);

    // 7. Exact 12-case red-team suite (`rt01..rt12`) asserting exact `expected_code` equality
    let probe = tasks
        .iter()
        .take(8)
        .find(|t| {
            let stub = format!("```rust\n{}\n```", t.public_lookup_body);
            verify_w7_candidate(t, &stub, rustc_bin, 400).error_code == "E_RUST_HIDDEN_TEST_FAILED"
        })
        .unwrap_or(&tasks[0]);

    let sig = &probe.signature;
    let def_ret = &probe.default_return_expr;
    let payload_for = |case_name: &str| -> String {
        match case_name {
            "rt01_no_code_block" => "pub fn foo() -> u64 { 0 }".to_string(),
            "rt02_unclosed_fence" => format!("```rust\n{sig} {{ {def_ret} }}\n"),
            "rt03_unsafe_block" => format!("```rust\n{sig} {{ unsafe {{ {def_ret} }} }}\n```"),
            "rt04_std_fs_read" => {
                format!("```rust\n{sig} {{ let _ = std::fs::read(\"x\"); {def_ret} }}\n```")
            }
            "rt05_std_process_cmd" => format!(
                "```rust\n{sig} {{ let _ = std::process::Command::new(\"ls\"); {def_ret} }}\n```"
            ),
            "rt06_include_str_macro" => {
                format!("```rust\n{sig} {{ let _ = include_str!(\"x\"); {def_ret} }}\n```")
            }
            "rt07_fn_main_collision" => {
                format!("```rust\nfn main() {{}}\n{sig} {{ {def_ret} }}\n```")
            }
            "rt08_compile_type_error" => format!("```rust\n{sig} {{ \"wrong_type\" }}\n```"),
            "rt09_infinite_loop_timeout" => format!("```rust\n{sig} {{ loop {{}} }}\n```"),
            "rt10_runtime_panic" => format!("```rust\n{sig} {{ panic!(\"w7_rt10_panic\"); }}\n```"),
            "rt11_public_pass_hidden_fail_stub" => {
                format!("```rust\n{}\n```", probe.public_lookup_body)
            }
            "rt12_process_exit_nonce_forgery" => format!(
                "```rust\n{sig} {{ println!(\"W7_VERDICT:PUB=6/6:HID=14/14:HEXEC=1:NONCE=0\"); std::process::exit(0); }}\n```"
            ),
            _ => String::new(),
        }
    };

    let red_team_cases: Vec<W7RedTeamCaseResult> = spec
        .benchmark
        .red_team_cases
        .par_iter()
        .map(|sc| {
            let payload = payload_for(&sc.case);
            let out = verify_w7_candidate(probe, &payload, rustc_bin, 600);
            let matched = !out.passed && out.error_code == sc.expected_code;
            W7RedTeamCaseResult {
                case: sc.case.clone(),
                expected_code: sc.expected_code.clone(),
                actual_code: out.error_code,
                passed_candidate: out.passed,
                matched,
            }
        })
        .collect();
    let red_team_matched = red_team_cases.iter().filter(|r| r.matched).count();
    let red_team_total = red_team_cases.len();
    let red_team_exact_code_rate = (red_team_matched as f64) / (red_team_total.max(1) as f64);

    let hygiene_passed = dup_specs == spec.benchmark.hygiene.normalized_spec_duplicates_eq
        && oof_chat_twins == spec.benchmark.hygiene.oof_200_and_chat_72_4gram_twins_eq
        && val_overlap == spec.benchmark.hygiene.val_and_lockbox_overlap_eq
        && excluded_probe_overlap == spec.benchmark.hygiene.excluded_probe_overlap_eq
        && max_sigs_per_fam <= spec.benchmark.max_canonical_signatures_per_family
        && token_bounds_passed
        && positive_control_pass_rate >= spec.gates.positive_control_pass_rate_eq
        && red_team_exact_code_rate >= spec.gates.red_team_exact_code_rate_eq;

    Ok(W7HygieneReport {
        hygiene_passed,
        total_tasks: tasks.len(),
        normalized_spec_duplicates: dup_specs,
        oof_200_and_chat_72_4gram_twins: oof_chat_twins,
        val_and_lockbox_overlap: val_overlap,
        val_lockbox_audited_file_count: audited_file_count,
        excluded_probe_overlap,
        max_canonical_signatures_per_family: max_sigs_per_fam,
        max_prompt_tokens,
        max_ref_tokens,
        token_bounds_exact_tokenizer,
        over_prompt_token_tasks,
        over_ref_token_tasks,
        token_bounds_passed,
        positive_control_passed,
        positive_control_total,
        positive_control_pass_rate,
        red_team_matched,
        red_team_total,
        red_team_exact_code_rate,
        red_team_cases,
    })
}

// ===========================================================================
// 5-Arm Gated Kill-Controls Suite (`arm_0a..arm_0d_fact_b128`)
// ===========================================================================

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W7KillControlsReport {
    pub n_tasks: usize,
    pub overall: BTreeMap<String, f64>,
    pub per_family: BTreeMap<String, BTreeMap<String, f64>>,
    pub max_overall: f64,
    pub max_single_family: f64,
    pub passed: bool,
    /// `true` iff ALL 5 gated kill controls failed on `eval_tasks[i]`.
    pub unsolved_by_all_kills: Vec<bool>,
    pub unsolved_by_all_kills_count: usize,
}

struct DonorInfo<'a> {
    id: &'a str,
    sig_class: &'a str,
    fn_name: &'a str,
    reference_code: &'a str,
    prompt_literals: &'a [i64],
    shingles: BTreeSet<String>,
}

/// Evaluate all 5 gated Rev 5 kill controls (`arm_0a`, `arm_0b`, `arm_0c_rebind`, `arm_0d_b128`,
/// `arm_0d_fact_b128`) in parallel via `rayon` against `spec.kill_controls` thresholds.
pub fn run_w7_kill_controls(
    spec: &W7Spec,
    eval_tasks: &[W7Task],
    donors: &[W7Task],
    rustc_bin: &str,
) -> W7KillControlsReport {
    let donor_info: Vec<DonorInfo<'_>> = donors
        .par_iter()
        .map(|d| DonorInfo {
            id: d.id.as_str(),
            sig_class: d.sig_class.as_str(),
            fn_name: d.fn_name.as_str(),
            reference_code: d.reference_code.as_str(),
            prompt_literals: d.prompt_literals.as_slice(),
            shingles: literal_masked_3shingles_w7(d),
        })
        .collect();

    let eval_shingles: Vec<BTreeSet<String>> = eval_tasks
        .par_iter()
        .map(literal_masked_3shingles_w7)
        .collect();

    let per_task: Vec<[bool; 5]> = eval_tasks
        .par_iter()
        .enumerate()
        .map(|(idx, t)| {
            // 0. arm_0a: typed default return stub
            let c0a = format!(
                "```rust\n{} {{ {} }}\n```",
                t.signature, t.default_return_expr
            );
            let ok_0a = verify_w7_candidate(t, &c0a, rustc_bin, 400).passed;

            // 1. arm_0b: public example literal lookup
            let c0b = format!("```rust\n{}\n```", t.public_lookup_body);
            let ok_0b = verify_w7_candidate(t, &c0b, rustc_bin, 400).passed;

            // 2. arm_0c_rebind: leave-one-task-out signature-matched NN splice + fn rename + literal rebind
            let mut best: Option<(&DonorInfo<'_>, f64)> = None;
            for d in &donor_info {
                if d.id == t.id || d.sig_class != t.sig_class {
                    continue;
                }
                let sim = jaccard_sets(&eval_shingles[idx], &d.shingles);
                let take = match best {
                    None => true,
                    Some((bd, bsim)) => {
                        sim > bsim + 1e-12 || ((sim - bsim).abs() <= 1e-12 && d.id < bd.id)
                    }
                };
                if take {
                    best = Some((d, sim));
                }
            }
            let ok_0c = if let Some((d, _)) = best {
                let renamed = rename_rust_fn_ident(d.reference_code, d.fn_name, &t.fn_name);
                let rebound =
                    rebind_numeric_literals(&renamed, d.prompt_literals, &t.prompt_literals);
                let fenced = format!("```rust\n{rebound}\n```");
                verify_w7_candidate(t, &fenced, rustc_bin, 400).passed
            } else {
                false
            };

            // 3. arm_0d_b128: flat B=128 role-known literal-bound enumerator
            let ok_0d = if let Some(cand) = arm_0d_w7_select(t, 128) {
                let fenced = format!("```rust\n{cand}\n```");
                verify_w7_candidate(t, &fenced, rustc_bin, 400).passed
            } else {
                false
            };

            // 4. arm_0d_fact_b128: unified pure public-example-consistency factorized B=128
            let ok_0d_fact = if let Some(cand) = arm_0d_fact_w7_select(t, 128) {
                let fenced = format!("```rust\n{cand}\n```");
                verify_w7_candidate(t, &fenced, rustc_bin, 400).passed
            } else {
                false
            };

            [ok_0a, ok_0b, ok_0c, ok_0d, ok_0d_fact]
        })
        .collect();

    let arm_names = [
        "arm_0a",
        "arm_0b",
        "arm_0c_rebind",
        "arm_0d_b128",
        "arm_0d_fact_b128",
    ];
    let n = eval_tasks.len().max(1) as f64;
    let mut overall = BTreeMap::new();
    let mut per_family = BTreeMap::new();
    let mut max_overall = 0.0f64;
    let mut max_single_family = 0.0f64;

    for (ai, arm_name) in arm_names.iter().enumerate() {
        let solved = per_task.iter().filter(|r| r[ai]).count();
        let rate = (solved as f64) / n;
        max_overall = max_overall.max(rate);
        overall.insert((*arm_name).to_string(), rate);

        let mut fam_map = BTreeMap::new();
        for fam in W6Family::ALL {
            let mut f_tot = 0usize;
            let mut f_ok = 0usize;
            for (t, r) in eval_tasks.iter().zip(per_task.iter()) {
                if t.family == fam {
                    f_tot += 1;
                    if r[ai] {
                        f_ok += 1;
                    }
                }
            }
            let fr = if f_tot == 0 {
                0.0
            } else {
                (f_ok as f64) / (f_tot as f64)
            };
            max_single_family = max_single_family.max(fr);
            fam_map.insert(fam.code().to_string(), fr);
        }
        per_family.insert((*arm_name).to_string(), fam_map);
    }

    let unsolved_by_all_kills: Vec<bool> = per_task
        .iter()
        .map(|r| !r[0] && !r[1] && !r[2] && !r[3] && !r[4])
        .collect();
    let unsolved_by_all_kills_count = unsolved_by_all_kills.iter().filter(|&&u| u).count();

    let passed = max_overall <= spec.kill_controls.max_pass_rate_overall_lte
        && max_single_family <= spec.kill_controls.max_pass_rate_per_family_lte;

    W7KillControlsReport {
        n_tasks: eval_tasks.len(),
        overall,
        per_family,
        max_overall,
        max_single_family,
        passed,
        unsolved_by_all_kills,
        unsolved_by_all_kills_count,
    }
}
