#![forbid(unsafe_code)]

//! Machine-readable frozen manifest loader and 13-verdict evaluator for
//! Sprint 22 Wave `W6` (`docs/prereg/sprint22_wave_w6_rust_ladder_spec.json`).
//! Zero hardcoded threshold literals: every gate comparator reads strictly from `W6Spec`.

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs;
use std::path::Path;

pub const DEFAULT_W6_SPEC_PATH: &str = "docs/prereg/sprint22_wave_w6_rust_ladder_spec.json";

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum W6Family {
    F01,
    F02,
    F03,
    F04,
    F05,
    F06,
    F07,
    F08,
}

impl W6Family {
    pub const ALL: [W6Family; 8] = [
        W6Family::F01,
        W6Family::F02,
        W6Family::F03,
        W6Family::F04,
        W6Family::F05,
        W6Family::F06,
        W6Family::F07,
        W6Family::F08,
    ];

    pub fn code(self) -> &'static str {
        match self {
            W6Family::F01 => "F01",
            W6Family::F02 => "F02",
            W6Family::F03 => "F03",
            W6Family::F04 => "F04",
            W6Family::F05 => "F05",
            W6Family::F06 => "F06",
            W6Family::F07 => "F07",
            W6Family::F08 => "F08",
        }
    }

    pub fn index(self) -> usize {
        match self {
            W6Family::F01 => 0,
            W6Family::F02 => 1,
            W6Family::F03 => 2,
            W6Family::F04 => 3,
            W6Family::F05 => 4,
            W6Family::F06 => 5,
            W6Family::F07 => 6,
            W6Family::F08 => 7,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum W6Split {
    DevSmoke,
    Calib64,
    DevTrain,
    EvalMatched,
    EvalOodKnobs,
}

impl W6Split {
    pub fn as_str(self) -> &'static str {
        match self {
            W6Split::DevSmoke => "DEV_SMOKE",
            W6Split::Calib64 => "CALIB_64",
            W6Split::DevTrain => "DEV_TRAIN",
            W6Split::EvalMatched => "EVAL_MATCHED",
            W6Split::EvalOodKnobs => "EVAL_OOD_KNOBS",
        }
    }

    pub fn is_eval(self) -> bool {
        matches!(self, W6Split::EvalMatched | W6Split::EvalOodKnobs)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct W6KnobTuple {
    pub edge_rule_count: u8,
    pub mixed_int_widths: bool,
    pub state_depth: u8,
}

impl W6KnobTuple {
    pub fn label(self) -> String {
        format!(
            "e{}_m{}_d{}",
            self.edge_rule_count,
            if self.mixed_int_widths { 1 } else { 0 },
            self.state_depth
        )
    }

    pub fn from_json_tuple(v: &(u8, bool, u8)) -> Self {
        Self {
            edge_rule_count: v.0,
            mixed_int_widths: v.1,
            state_depth: v.2,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W6BaseModelSpec {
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
    #[serde(default = "default_parity_decode_toks")]
    pub reload_parity_decode_tokens: usize,
    pub reload_parity_max_abs_logit_diff_eq: f32,
    pub reload_parity_exact_greedy_tokens_required: bool,
}

fn default_parity_decode_toks() -> usize {
    32
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W6SplitSalts {
    pub dev_smoke_prefix: String,
    pub calib_prefix: String,
    pub dev_train_prefix: String,
    pub eval_fresh_prefix: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W6SplitsSpec {
    pub dev_smoke_total: usize,
    pub dev_smoke_per_family: usize,
    pub calib_total: usize,
    pub calib_per_family: usize,
    pub dev_train_total: usize,
    pub dev_train_per_family: usize,
    pub eval_fresh_total: usize,
    pub eval_fresh_per_family: usize,
    pub eval_matched_knobs_total: usize,
    pub eval_matched_knobs_per_family: usize,
    pub eval_heldout_knobs_total: usize,
    pub eval_heldout_knobs_per_family: usize,
    pub active_tasks_per_preset_total: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W6KnobGridSpec {
    pub tuple_axes: Vec<String>,
    pub all_tuples_count_per_family: usize,
    pub matched_tuples: Vec<(u8, bool, u8)>,
    pub heldout_tuples: Vec<(u8, bool, u8)>,
    pub calib_sampling_rule: String,
    pub dev_train_allocation: String,
    pub eval_matched_allocation: String,
    pub eval_heldout_allocation: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W6KnobPreset {
    pub index: usize,
    pub name: String,
    pub edge_complexity_tier: u8,
    pub extra_boundary_guards: u8,
    pub max_operand_scale: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W6CalibTransitionSpec {
    pub max_attempts: usize,
    pub start_preset_index: usize,
    pub in_band_calib_solves_min_int: usize,
    pub in_band_calib_solves_max_int: usize,
    pub if_calib_solves_lt_16_next_preset: usize,
    pub if_calib_solves_gt_36_next_preset: usize,
    pub skip_calib_repair_when_out_of_band: bool,
    pub regenerate_splits_on_revision: Vec<String>,
    pub stage1a_assert_presets_shift_cpu_difficulty_proxy: bool,
    pub eval_sealed_until_after_calib_freeze: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W6HygieneSpec {
    pub jaccard_definition: String,
    pub cross_template_max_jaccard_lt: f64,
    pub normalized_spec_duplicates_eq: usize,
    pub oof_200_and_chat_72_4gram_twins_eq: usize,
    pub val_and_lockbox_overlap_eq: usize,
    pub val_lockbox_audit_sources: Vec<String>,
    pub oof_200_source: String,
    pub generic_chat_72_source: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W6RedTeamSpecCase {
    pub case: String,
    pub expected_code: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W6BenchmarkSpec {
    pub name: String,
    pub families: Vec<String>,
    pub max_canonical_signatures_per_family: usize,
    pub generator_version: String,
    pub generator_seed_base: u64,
    pub split_salts: W6SplitSalts,
    pub max_prompt_tokens_lte: usize,
    pub max_ref_tokens_lte: usize,
    pub max_answer_tokens: usize,
    pub max_train_seq_len: usize,
    pub train_seq_overflow_policy: String,
    pub public_asserts_per_task: usize,
    pub hidden_asserts_per_task: usize,
    pub min_mutants_per_task: usize,
    pub nonce_bits: usize,
    pub splits: W6SplitsSpec,
    pub knob_grid: W6KnobGridSpec,
    pub knob_presets: Vec<W6KnobPreset>,
    pub calibration_transition_rule: W6CalibTransitionSpec,
    pub hygiene: W6HygieneSpec,
    pub red_team_cases: Vec<W6RedTeamSpecCase>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W6KillArm0dSpec {
    pub name: String,
    pub candidate_budget_per_task: usize,
    pub inputs_allowed: Vec<String>,
    pub selection_rule: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W6KillControlsSpec {
    pub max_pass_rate_overall_lte: f64,
    pub max_pass_rate_per_family_lte: f64,
    pub arm_0d: W6KillArm0dSpec,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W6Round0SamplingSpec {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub seed_base: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W6RepairRoundsSpec {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub max_rustc_stderr_chars: usize,
    pub include_rustc_help_lines: bool,
    pub include_failing_public_actual_vs_expected: bool,
    pub hidden_fail_feedback_policy: String,
    pub hidden_test_leakage_allowed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W6DistinctnessProbeSpec {
    pub stage1b_smoke_k_per_task: usize,
    pub min_raw_distinct_ratio_gte: f64,
    pub min_norm_distinct_ratio_gte: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W6System2DiscoverySpec {
    pub policy: String,
    pub total_rounds: usize,
    pub round0_sampling: W6Round0SamplingSpec,
    pub repair_rounds_1_to_3: W6RepairRoundsSpec,
    pub max_misses_searched_dev_train: usize,
    pub miss_selection_rule: String,
    pub distinctness_probe: W6DistinctnessProbeSpec,
    pub calib_recovery_min_rate_gte: f64,
    pub calib_recovery_cp95_lo_min_gte: f64,
    pub calib_projected_dev_discoveries_min_gte: usize,
    pub min_verified_discoveries_total_gte: usize,
    pub min_verified_discoveries_families_gte: usize,
    pub min_pre_train_discovery_target_only_nll_gte: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W6LoraConsolidationSpec {
    pub layer_start: usize,
    pub layer_end: usize,
    pub target_modules: Vec<String>,
    pub rank: usize,
    pub alpha: f32,
    pub optimizer: String,
    pub lr: f32,
    pub min_lr: f32,
    pub warmup_steps: usize,
    pub weight_decay: f32,
    pub grad_clip_norm: f32,
    pub micro_batch_size: usize,
    pub grad_accum_steps: usize,
    pub max_steps: usize,
    pub total_slots: usize,
    pub coding_slots: usize,
    pub exposed_unique_coding_tasks_exact: usize,
    pub exposed_selection_rule: String,
    pub replay_slots: usize,
    pub loss_mask: String,
    pub slot_fill_rule: String,
    pub data_order_seed: u64,
    pub lora_init_seed: u64,
    pub merge_scale: f32,
    pub pca_anchor_count: usize,
    pub replay_self_count: usize,
    pub pca_max_rows: usize,
    pub pca_energy_keep: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W6Arm4Spec {
    pub derangement_seed: u64,
    pub require_recipient_hid20_fail: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W6ArmsSpec {
    #[serde(rename = "arm_4_G1_shuffled_placebo")]
    pub arm_4_g1_shuffled_placebo: W6Arm4Spec,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W6BudgetsSpec {
    pub meter_definition: String,
    pub stage1b_smoke_active_gpu_cap_secs_lte: f64,
    pub stage1b_smoke_total_worker_cap_secs_lte: f64,
    pub stage1c_calib_per_attempt_active_gpu_cap_secs_lte: f64,
    pub stage1c_calib_cumulative_worker_cap_secs_lte: f64,
    pub launch_gate_safety_factor: f64,
    pub launch_gate_check_points: Vec<String>,
    pub wave_cumulative_dev_worker_cap_secs_lte: f64,
    pub per_host_systemd_runtime_max_secs: u64,
    pub spark_workers_stage2a: Vec<String>,
    pub canonical_train_and_eval_host_stage2b_2c: String,
    pub systemd_memory_max_gb: usize,
    pub systemd_memory_swap_max_gb: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W6GatesSpec {
    pub positive_control_pass_rate_eq: f64,
    pub mutant_hidden_fail_rate_eq: f64,
    pub red_team_exact_code_rate_eq: f64,
    pub smoke_max_length_stopped_count_eq: usize,
    pub max_length_stopped_rate_lte: f64,
    pub eos_at_cap_is_not_length_stop: bool,
    pub forbidden_raw_think_token_count_eq: usize,
    pub calib_g0_solves_min_int: usize,
    pub calib_g0_solves_max_int: usize,
    pub dev_train_g0_band_gte: f64,
    pub dev_train_g0_band_lte: f64,
    pub eval_matched_g0_band_gte: f64,
    pub eval_matched_g0_band_lte: f64,
    pub min_post_merge_target_nll_drop_frac_gte: f64,
    pub min_post_merge_exposed_154_install_rate_gte: f64,
    pub marginal_ci_method: String,
    pub eval_mcnemar_p2_lt: f64,
    pub eval_mcnemar_p1_lt: f64,
    pub eval_cp95_conditional_win_rate_lo_gt: f64,
    pub eval_cell_permutation_iters: usize,
    pub eval_cell_permutation_seed: u64,
    pub eval_cell_permutation_p1_lt: f64,
    pub eval_min_net_gain_tasks_gte: i64,
    pub eval_min_unsolved_by_all_kills_net_gain_gt: i64,
    pub eval_clean_arm1_subset_mcnemar_p1_lt: f64,
    pub eval_min_positive_families_gte: usize,
    pub eval_max_negative_families_lte: usize,
    pub eval_lofo_all_positive_eq: bool,
    pub eval_heldout_knobs_min_net_gte: i64,
    pub eval_heldout_knobs_g0_min_solved_gte: usize,
    pub ablation_verifier_mcnemar_p1_lt: f64,
    pub ablation_shuffled_placebo_mcnemar_p1_lt: f64,
    pub oof_200_min_base_solved_gte: usize,
    pub oof_200_max_gross_losses_lte: usize,
    pub oof_200_min_net_delta_gte: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W6Spec {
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
    pub base_model: W6BaseModelSpec,
    pub benchmark: W6BenchmarkSpec,
    pub kill_controls: W6KillControlsSpec,
    pub system2_discovery: W6System2DiscoverySpec,
    pub lora_consolidation: W6LoraConsolidationSpec,
    pub arms: W6ArmsSpec,
    pub budgets: W6BudgetsSpec,
    pub gates: W6GatesSpec,
    pub verdict_precedence: Vec<String>,
}

impl W6Spec {
    pub fn load(path: &Path) -> Result<(Self, String)> {
        let raw = fs::read(path)
            .with_context(|| format!("failed to read W6 spec manifest {}", path.display()))?;
        let mut h = Sha256::new();
        h.update(&raw);
        let sha256 = format!("{:x}", h.finalize());
        let spec: W6Spec = serde_json::from_slice(&raw)
            .with_context(|| format!("failed to parse W6 spec manifest {}", path.display()))?;
        if spec.format != "rwkv-clm-wave-w6-spec/4" && spec.format != "rwkv-clm-wave-w6-spec/3" {
            bail!("unexpected W6 spec format: {}", spec.format);
        }
        if spec.verdict_precedence.len() != 13 {
            bail!(
                "expected 13 verdicts in verdict_precedence, got {}",
                spec.verdict_precedence.len()
            );
        }
        Ok((spec, sha256))
    }

    pub fn preset(&self, index: usize) -> Result<&W6KnobPreset> {
        self.benchmark
            .knob_presets
            .iter()
            .find(|p| p.index == index)
            .ok_or_else(|| anyhow::anyhow!("invalid knob_preset_index {index}"))
    }

    pub fn matched_tuples(&self) -> Vec<W6KnobTuple> {
        self.benchmark
            .knob_grid
            .matched_tuples
            .iter()
            .map(W6KnobTuple::from_json_tuple)
            .collect()
    }

    pub fn heldout_tuples(&self) -> Vec<W6KnobTuple> {
        self.benchmark
            .knob_grid
            .heldout_tuples
            .iter()
            .map(W6KnobTuple::from_json_tuple)
            .collect()
    }
}

/// Complete, stage-scoped inputs for the total mutually-exclusive 13-level Wave `W6` verdict map.
/// Every comparator reads strictly from `W6Spec` (zero hardcoded thresholds).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct W6VerdictInputs {
    // 1. VOID_BUDGET_EXCEEDED
    pub stage1b_active_gpu_secs: f64,
    pub stage1b_total_worker_secs: f64,
    pub stage1c_attempt_active_gpu_secs: f64,
    pub stage1c_cum_worker_secs: f64,
    pub actual_cumulative_wave_worker_secs: f64,
    pub pre_launch_spent_worker_secs: f64,
    pub pre_launch_projected_remaining_worker_secs: f64,
    pub pre_launch_checked: bool,

    // 2. VOID_PREREQ_RECEIPT_INVALID
    pub prereq_receipt_valid: bool,

    // 3. VOID_HARNESS_DEFECT
    pub hygiene_passed: bool,
    pub positive_control_pass_rate: f64,
    pub mutant_hidden_fail_rate: f64,
    pub red_team_exact_code_rate: f64,
    pub arm_1_oof_200_solved: usize,
    pub pre_burn_or_arm1_forbidden_think_tokens: usize,
    pub pre_burn_or_arm1_length_stopped_failed: bool,
    pub distinctness_passed: bool,
    pub reload_parity_passed: bool,

    // 4. VOID_RULE_SOLVABLE
    pub max_kill_control_overall_rate: f64,
    pub max_kill_control_single_family_rate: f64,

    // 5. VOID_DEV_BAND
    pub is_final_calib_attempt: bool,
    pub calib_g0_solves: Option<usize>,
    pub dev_train_g0_rate: Option<f64>,
    pub eval_matched_g0_rate: Option<f64>,

    // 6. VOID_LOW_DISCOVERY_SIGNAL
    pub calib_recovery_rate: Option<f64>,
    pub calib_recovery_cp95_lo: Option<f64>,
    pub calib_projected_dev_discoveries: Option<usize>,
    pub dev_train_unique_verified_discoveries: Option<usize>,
    pub dev_train_verified_families: Option<usize>,
    pub pre_train_discovery_target_nll: Option<f64>,

    // 7. FAIL_CLOSE_MERGE_COLLAPSE
    pub stage2b_ran: bool,
    pub post_merge_target_nll_drop_frac: Option<f64>,
    pub post_merge_exposed_154_install_rate: Option<f64>,

    // 8. FAIL_CLOSE_RETENTION
    pub arm_2_oof_200_gross_losses: Option<usize>,
    pub arm_2_oof_200_net_delta: Option<i64>,

    // 9..13. Stage 2c EVAL_FRESH outcomes
    pub stage2c_ran: bool,
    pub arm2_vs_arm1_net_gain: i64,
    pub arm2_vs_arm1_newcombe_ci95_hi_tasks: f64,
    pub arm2_vs_arm1_unsolved_by_all_kills_net: i64,
    pub arm2_vs_arm1_mcnemar_p2: f64,
    pub arm2_vs_arm1_mcnemar_p1: f64,
    pub arm2_vs_arm1_cp95_win_lo: f64,
    pub arm2_vs_arm1_cell_perm_p1: f64,
    pub arm2_vs_arm1_clean_subset_mcnemar_p1: f64,
    pub eval_positive_families: usize,
    pub eval_negative_families: usize,
    pub eval_lofo_all_positive: bool,
    pub eval_heldout_knobs_g0_solved: usize,
    pub eval_heldout_knobs_net: i64,

    pub arm2_vs_arm3_net_gain: i64,
    pub arm2_vs_arm3_newcombe_ci95_hi_tasks: f64,
    pub arm2_vs_arm3_mcnemar_p1: f64,

    pub arm2_vs_arm4_net_gain: i64,
    pub arm2_vs_arm4_newcombe_ci95_hi_tasks: f64,
    pub arm2_vs_arm4_mcnemar_p1: f64,
}

/// Evaluate the exact 13-level total, mutually exclusive Wave `W6` verdict strictly from `W6Spec`.
pub fn evaluate_w6_verdict(spec: &W6Spec, v: &W6VerdictInputs) -> &'static str {
    let b = &spec.budgets;
    let g = &spec.gates;
    let k = &spec.kill_controls;
    let s2 = &spec.system2_discovery;

    // 1. VOID_BUDGET_EXCEEDED
    let launch_over = v.pre_launch_checked
        && (v.pre_launch_spent_worker_secs
            + b.launch_gate_safety_factor * v.pre_launch_projected_remaining_worker_secs
            > b.wave_cumulative_dev_worker_cap_secs_lte);
    if v.stage1b_active_gpu_secs > b.stage1b_smoke_active_gpu_cap_secs_lte
        || v.stage1b_total_worker_secs > b.stage1b_smoke_total_worker_cap_secs_lte
        || v.stage1c_attempt_active_gpu_secs > b.stage1c_calib_per_attempt_active_gpu_cap_secs_lte
        || v.stage1c_cum_worker_secs > b.stage1c_calib_cumulative_worker_cap_secs_lte
        || v.actual_cumulative_wave_worker_secs > b.wave_cumulative_dev_worker_cap_secs_lte
        || launch_over
    {
        return "VOID_BUDGET_EXCEEDED";
    }

    // 2. VOID_PREREQ_RECEIPT_INVALID
    if !v.prereq_receipt_valid {
        return "VOID_PREREQ_RECEIPT_INVALID";
    }

    // 3. VOID_HARNESS_DEFECT
    if !v.hygiene_passed
        || v.positive_control_pass_rate < g.positive_control_pass_rate_eq
        || v.mutant_hidden_fail_rate < g.mutant_hidden_fail_rate_eq
        || v.red_team_exact_code_rate < g.red_team_exact_code_rate_eq
        || v.arm_1_oof_200_solved < g.oof_200_min_base_solved_gte
        || v.pre_burn_or_arm1_forbidden_think_tokens > g.forbidden_raw_think_token_count_eq
        || v.pre_burn_or_arm1_length_stopped_failed
        || !v.distinctness_passed
        || !v.reload_parity_passed
    {
        return "VOID_HARNESS_DEFECT";
    }

    // 4. VOID_RULE_SOLVABLE
    if v.max_kill_control_overall_rate > k.max_pass_rate_overall_lte
        || v.max_kill_control_single_family_rate > k.max_pass_rate_per_family_lte
    {
        return "VOID_RULE_SOLVABLE";
    }

    // 5. VOID_DEV_BAND
    let calib_oob = v.is_final_calib_attempt
        && v.calib_g0_solves.is_some_and(|c| {
            c < g.calib_g0_solves_min_int || c > g.calib_g0_solves_max_int
        });
    let train_oob = v
        .dev_train_g0_rate
        .is_some_and(|r| r < g.dev_train_g0_band_gte || r > g.dev_train_g0_band_lte);
    let eval_oob = v
        .eval_matched_g0_rate
        .is_some_and(|r| r < g.eval_matched_g0_band_gte || r > g.eval_matched_g0_band_lte);
    if calib_oob || train_oob || eval_oob {
        return "VOID_DEV_BAND";
    }

    // 6. VOID_LOW_DISCOVERY_SIGNAL
    let calib_disc_low = v.is_final_calib_attempt
        && (v
            .calib_recovery_rate
            .is_some_and(|r| r < s2.calib_recovery_min_rate_gte)
            || v.calib_recovery_cp95_lo
                .is_some_and(|lo| lo < s2.calib_recovery_cp95_lo_min_gte)
            || v.calib_projected_dev_discoveries
                .is_some_and(|p| p < s2.calib_projected_dev_discoveries_min_gte));
    let train_disc_low = v
        .dev_train_unique_verified_discoveries
        .is_some_and(|d| d < s2.min_verified_discoveries_total_gte)
        || v.dev_train_verified_families
            .is_some_and(|f| f < s2.min_verified_discoveries_families_gte)
        || v.pre_train_discovery_target_nll
            .is_some_and(|nll| nll < s2.min_pre_train_discovery_target_only_nll_gte);
    if calib_disc_low || train_disc_low {
        return "VOID_LOW_DISCOVERY_SIGNAL";
    }

    // 7. FAIL_CLOSE_MERGE_COLLAPSE
    if v.stage2b_ran {
        let nll_fail = v
            .post_merge_target_nll_drop_frac
            .is_none_or(|d| d < g.min_post_merge_target_nll_drop_frac_gte);
        let inst_fail = v
            .post_merge_exposed_154_install_rate
            .is_none_or(|r| r < g.min_post_merge_exposed_154_install_rate_gte);
        if nll_fail || inst_fail {
            return "FAIL_CLOSE_MERGE_COLLAPSE";
        }
    }

    // 8. FAIL_CLOSE_RETENTION
    if v.stage2b_ran {
        let gross_fail = v
            .arm_2_oof_200_gross_losses
            .is_none_or(|gl| gl > g.oof_200_max_gross_losses_lte);
        let net_fail = v
            .arm_2_oof_200_net_delta
            .is_none_or(|nd| nd < g.oof_200_min_net_delta_gte);
        if gross_fail || net_fail {
            return "FAIL_CLOSE_RETENTION";
        }
    }

    if !v.stage2c_ran {
        return "VOID_PREREQ_RECEIPT_INVALID";
    }

    // 9. FAIL_CLOSE_NO_FIRST_ORDER_LIFT
    let ood_guard_failed = v.eval_heldout_knobs_g0_solved >= g.eval_heldout_knobs_g0_min_solved_gte
        && v.eval_heldout_knobs_net < g.eval_heldout_knobs_min_net_gte;
    if v.arm2_vs_arm1_net_gain <= 0
        || v.arm2_vs_arm1_newcombe_ci95_hi_tasks < (g.eval_min_net_gain_tasks_gte as f64)
        || v.arm2_vs_arm1_unsolved_by_all_kills_net <= g.eval_min_unsolved_by_all_kills_net_gain_gt
        || ood_guard_failed
    {
        return "FAIL_CLOSE_NO_FIRST_ORDER_LIFT";
    }

    // 10. FAIL_CLOSE_VERIFIER_ABLATION
    if v.arm2_vs_arm3_net_gain <= 0 || v.arm2_vs_arm3_newcombe_ci95_hi_tasks <= 0.0 {
        return "FAIL_CLOSE_VERIFIER_ABLATION";
    }

    // 11. FAIL_CLOSE_SHUFFLED_PLACEBO
    if v.arm2_vs_arm4_net_gain <= 0 || v.arm2_vs_arm4_newcombe_ci95_hi_tasks <= 0.0 {
        return "FAIL_CLOSE_SHUFFLED_PLACEBO";
    }

    // 12. INCONCLUSIVE_UNDERPOWERED
    if v.arm2_vs_arm1_net_gain < g.eval_min_net_gain_tasks_gte
        || v.arm2_vs_arm1_mcnemar_p2 >= g.eval_mcnemar_p2_lt
        || v.arm2_vs_arm1_mcnemar_p1 >= g.eval_mcnemar_p1_lt
        || v.arm2_vs_arm1_cp95_win_lo <= g.eval_cp95_conditional_win_rate_lo_gt
        || v.arm2_vs_arm1_cell_perm_p1 >= g.eval_cell_permutation_p1_lt
        || v.arm2_vs_arm1_clean_subset_mcnemar_p1 >= g.eval_clean_arm1_subset_mcnemar_p1_lt
        || v.eval_positive_families < g.eval_min_positive_families_gte
        || v.eval_negative_families > g.eval_max_negative_families_lte
        || (g.eval_lofo_all_positive_eq && !v.eval_lofo_all_positive)
        || v.arm2_vs_arm3_mcnemar_p1 >= g.ablation_verifier_mcnemar_p1_lt
        || v.arm2_vs_arm4_mcnemar_p1 >= g.ablation_shuffled_placebo_mcnemar_p1_lt
    {
        return "INCONCLUSIVE_UNDERPOWERED";
    }

    // 13. ADVANCE_TO_SPRINT23_G2
    "ADVANCE_TO_SPRINT23_G2"
}
