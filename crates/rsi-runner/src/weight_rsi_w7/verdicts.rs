#![forbid(unsafe_code)]

//! `arm_4` Kuhn bipartite placebo matcher, exact pinned Qwen3 LoRA LR schedule,
//! and Rev 5 dual-verdict evaluator (`run_validity` + unmasked `scientific_verdict`
//! -> `final_decision`) for Sprint 23 Wave `W7` (`RustCore-8 v3 x12`).
//!
//! ZERO hardcoded operational thresholds: every comparator reads strictly from `W7Spec`.

use crate::w5_tasks::extract_fenced_rust_block;
use crate::w6_ladder::verifier::rename_rust_fn_ident;
use crate::w7_rustcore::{W7_HID_COUNT, W7Task, W7VerifyOutcome, verify_w7_candidate_ex};
use crate::weight_rsi_w7::spec::W7Spec;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

// ===========================================================================
// Exact Pinned Qwen3 LoRA LR Schedule (`deep_qwen3_engine.rs:5019-5026`)
// ===========================================================================

/// Computes the exact per-step learning rate vector for steps `1..=max_steps`
/// matching `crates/swarm-cuda/src/deep_qwen3_engine.rs:5019-5026` bit-for-bit:
/// `warmup = (max_steps / 10).max(1)`.
pub fn compute_qwen3_lora_lr_schedule(max_steps: usize, lr: f32, min_lr: f32) -> Vec<f32> {
    let warmup = (max_steps / 10).max(1);
    let mut out = Vec::with_capacity(max_steps);
    for step in 1..=max_steps {
        let step_lr = if step <= warmup {
            lr * (step as f32) / (warmup as f32)
        } else {
            let prog = ((step - warmup) as f32) / ((max_steps - warmup).max(1) as f32);
            let cos_w = 0.5 * (1.0 + (std::f32::consts::PI * prog).cos());
            min_lr + (lr - min_lr) * cos_w
        };
        out.push(step_lr);
    }
    out
}

// ===========================================================================
// `arm_4` Deterministic Sorted Kuhn Augmenting-Path Bipartite Matcher
// ===========================================================================

/// Rev 5 edge qualification predicate for `arm_4_G1_shuffled_placebo`:
/// donor `i -> recipient j` qualifies **iff** `nonce_attested && hidden_executed &&
/// error_code != "E_RUST_RUNTIME_PANIC" && hid_passed < W7_HID_COUNT`.
pub fn arm4_edge_qualifies(out: &W7VerifyOutcome) -> bool {
    out.nonce_attested
        && out.hidden_executed
        && out.error_code != "E_RUST_RUNTIME_PANIC"
        && out.hid_passed < W7_HID_COUNT
}

/// Deterministic sorted Kuhn augmenting-path perfect bipartite matching.
///
/// `adj[donor_i]` lists allowed `recipient_j` vertices (`0..n`).
/// Returns `Some(matched_donor_for_recipient)` of length `n` where
/// `matched_donor_for_recipient[j] = donor_i` (with edge `donor_i -> j` present in `adj`)
/// iff a size-`n` perfect matching exists; otherwise returns `None`.
pub fn find_kuhn_perfect_matching(adj: &[Vec<usize>]) -> Option<Vec<usize>> {
    let n = adj.len();
    if n == 0 {
        return Some(Vec::new());
    }
    let sorted_adj: Vec<Vec<usize>> = adj
        .iter()
        .map(|nbrs| {
            let mut v: Vec<usize> = nbrs.iter().copied().filter(|&r| r < n).collect();
            v.sort_unstable();
            v.dedup();
            v
        })
        .collect();

    fn dfs(
        u: usize,
        sorted_adj: &[Vec<usize>],
        visited_r: &mut [bool],
        match_r: &mut [Option<usize>],
    ) -> bool {
        for &v in &sorted_adj[u] {
            if visited_r[v] {
                continue;
            }
            visited_r[v] = true;
            if match_r[v].is_none() || dfs(match_r[v].unwrap(), sorted_adj, visited_r, match_r) {
                match_r[v] = Some(u);
                return true;
            }
        }
        false
    }

    let mut match_r: Vec<Option<usize>> = vec![None; n];
    for u in 0..n {
        let mut visited_r = vec![false; n];
        if !dfs(u, &sorted_adj, &mut visited_r, &mut match_r) {
            return None;
        }
    }

    let mut matched = Vec::with_capacity(n);
    for slot in match_r {
        matched.push(slot?);
    }
    Some(matched)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct W7Arm4MatchResult {
    pub n_tasks: usize,
    pub candidate_edges_tested: usize,
    pub qualifying_edges: usize,
    pub rejected_compile_or_firewall: usize,
    pub rejected_panic: usize,
    pub rejected_hidden_all_pass: usize,
    pub rejected_not_attested_or_unexecuted: usize,
    /// `Some(v)` of length `n_tasks` where `v[recipient_j] = donor_i` and `v[j] != j` for all `j`.
    pub matched_donor_for_recipient: Option<Vec<usize>>,
    pub perfect_matching_found: bool,
}

/// Build the within-family, within-signature non-panicking executed-`HID14`-fail directed
/// compatibility graph over `exposed_tasks` and solve for a deterministic complete size-`N`
/// derangement via Kuhn augmenting-path bipartite matching.
pub fn find_arm4_bipartite_matching(
    exposed_tasks: &[&W7Task],
    verified_codes: &[String],
    rustc_bin: &str,
) -> W7Arm4MatchResult {
    assert_eq!(
        exposed_tasks.len(),
        verified_codes.len(),
        "exposed_tasks and verified_codes length mismatch"
    );
    let n = exposed_tasks.len();
    if n == 0 {
        return W7Arm4MatchResult {
            n_tasks: 0,
            candidate_edges_tested: 0,
            qualifying_edges: 0,
            rejected_compile_or_firewall: 0,
            rejected_panic: 0,
            rejected_hidden_all_pass: 0,
            rejected_not_attested_or_unexecuted: 0,
            matched_donor_for_recipient: None,
            perfect_matching_found: false,
        };
    }

    let donor_bodies: Vec<String> = verified_codes
        .iter()
        .map(|raw| extract_fenced_rust_block(raw).unwrap_or_else(|| raw.clone()))
        .collect();

    let mut candidate_pairs: Vec<(usize, usize)> = Vec::new();
    for i in 0..n {
        for j in 0..n {
            if i != j
                && exposed_tasks[i].family == exposed_tasks[j].family
                && exposed_tasks[i].sig_class == exposed_tasks[j].sig_class
            {
                candidate_pairs.push((i, j));
            }
        }
    }

    let evals: Vec<(usize, usize, W7VerifyOutcome)> = candidate_pairs
        .par_iter()
        .map(|&(i, j)| {
            let renamed = rename_rust_fn_ident(
                &donor_bodies[i],
                &exposed_tasks[i].fn_name,
                &exposed_tasks[j].fn_name,
            );
            let fenced = format!("```rust\n{renamed}\n```");
            let out = verify_w7_candidate_ex(exposed_tasks[j], &fenced, rustc_bin, 400, true);
            (i, j, out)
        })
        .collect();

    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut qualifying_edges = 0usize;
    let mut rejected_compile_or_firewall = 0usize;
    let mut rejected_panic = 0usize;
    let mut rejected_hidden_all_pass = 0usize;
    let mut rejected_not_attested_or_unexecuted = 0usize;

    for (i, j, out) in &evals {
        if arm4_edge_qualifies(out) {
            adj[*i].push(*j);
            qualifying_edges += 1;
        } else if out.error_code == "E_RUST_RUNTIME_PANIC" {
            rejected_panic += 1;
        } else if out.nonce_attested && out.hidden_executed && out.hid_passed >= W7_HID_COUNT {
            rejected_hidden_all_pass += 1;
        } else if !out.nonce_attested
            && matches!(
                out.error_code.as_str(),
                "E_RUST_COMPILE_FAILED"
                    | "E_RUST_NO_CODE_BLOCK"
                    | "E_RUST_UNSAFE_FORBIDDEN"
                    | "E_RUST_FORBIDDEN_API"
                    | "E_RUST_COLLISION_ITEM"
                    | "E_RUST_TIMEOUT"
            )
        {
            rejected_compile_or_firewall += 1;
        } else {
            rejected_not_attested_or_unexecuted += 1;
        }
    }
    for nbrs in &mut adj {
        nbrs.sort_unstable();
        nbrs.dedup();
    }

    let matched = find_kuhn_perfect_matching(&adj).filter(|m| {
        m.len() == n
            && m.iter()
                .enumerate()
                .all(|(recipient, &donor)| donor != recipient)
    });
    let perfect_matching_found = matched.is_some();

    W7Arm4MatchResult {
        n_tasks: n,
        candidate_edges_tested: candidate_pairs.len(),
        qualifying_edges,
        rejected_compile_or_firewall,
        rejected_panic,
        rejected_hidden_all_pass,
        rejected_not_attested_or_unexecuted,
        matched_donor_for_recipient: matched,
        perfect_matching_found,
    }
}

// ===========================================================================
// Dual-Verdict Architecture (`run_validity` + `scientific_verdict` -> `final_decision`)
// ===========================================================================

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct W7VerdictInputs {
    // 1. VOID_BUDGET_EXCEEDED
    pub stage1b1_active_gpu_secs: f64,
    pub stage1b1_total_worker_secs: f64,
    pub stage1b2_total_worker_secs: f64,
    pub stage1c_active_gpu_secs: f64,
    pub stage1c_total_worker_secs: f64,
    pub actual_dev_worker_secs: f64,
    pub actual_val_worker_secs: f64,
    pub pre_launch_dev_checked: bool,
    pub spent_dev_worker_secs: f64,
    pub projected_remaining_dev_worker_secs: f64,
    pub pre_launch_val_checked: bool,
    pub projected_val_worker_secs: f64,

    // 2. VOID_PREREQ_RECEIPT_INVALID
    pub prereq_receipt_valid: bool,

    // 3. VOID_HARNESS_DEFECT
    pub hygiene_passed: bool,
    pub positive_control_pass_rate: f64,
    pub red_team_exact_code_rate: f64,
    pub arm_1_oof_200_solved: Option<usize>,
    pub base_model_decode_checked: bool,
    pub base_forbidden_raw_think_token_count: usize,
    pub base_smoke_length_stopped_count: usize,
    pub base_max_length_stopped_rate: f64,
    pub base_length_stopped_gate_failed: bool,
    pub sampler_canary_distinct: Option<usize>,
    pub calib64_raw_distinct: Option<usize>,
    pub calib64_norm_distinct: Option<usize>,
    pub stage1b2_checked: bool,
    pub stage1b2_smoke_merge_wiring_and_reload_parity_passed: bool,

    // 4. VOID_RULE_SOLVABLE
    pub dev_train_kill_max_overall: Option<f64>,
    pub dev_train_kill_max_single_family: Option<f64>,
    pub eval_fresh_kill_max_overall: Option<f64>,
    pub eval_fresh_kill_max_single_family: Option<f64>,

    // 5. VOID_DEV_BAND
    pub calib_g0_solves: Option<usize>,
    pub dev_train_g0_solves: Option<usize>,
    pub eval_matched_g0_solves: Option<usize>,

    // 6. VOID_LOW_DISCOVERY_SIGNAL
    pub calib_recovery_rate: Option<f64>,
    pub calib_projected_dev_discoveries: Option<usize>,
    pub calib_noop_rate: Option<f64>,
    pub dev_train_eligible_non_singleton_discoveries: Option<usize>,
    pub dev_train_verified_families: Option<usize>,
    pub pre_train_pure_miss_aggregate_mean_nll: Option<f64>,
    pub arm4_matching_checked: bool,
    pub arm4_complete_bipartite_matching_exists: bool,

    // Stage 2b Scientific Gates (FAIL_CLOSE_MERGE_COLLAPSE, FAIL_CLOSE_RETENTION)
    pub stage2b_completed: bool,
    pub post_merge_pure_miss_nll_drop_frac: Option<f64>,
    pub post_merge_exposed_install_rate: Option<f64>,
    pub arm2_full_dose_base_minus_lora_nll: Option<f64>,
    pub arm2_full_dose_relative_merge_fidelity_err: Option<f64>,
    pub arm_2_oof_200_gross_losses: Option<usize>,
    pub arm_2_oof_200_net_delta: Option<i64>,

    // Stage 2c Scientific Gates (FAIL_CLOSE_*, INCONCLUSIVE_UNDERPOWERED, ADVANCE_CANDIDATE)
    pub stage2c_completed: bool,
    pub arm2_vs_arm1_net_gain: i64,
    pub arm2_vs_arm1_newcombe_ci95_hi_tasks: f64,
    pub arm2_vs_arm1_unsolved_by_all_kills_net: i64,
    pub arm2_vs_arm1_mcnemar_p2: f64,
    pub arm2_vs_arm1_mcnemar_p1: f64,
    pub arm2_vs_arm1_cp95_win_lo: f64,
    pub arm2_vs_arm1_cell_perm_p1: f64,
    pub eval_positive_families: usize,
    pub eval_negative_families: usize,
    pub eval_lofo_all_positive: bool,
    pub eval_ood_struct_net: i64,

    pub arm2_vs_arm3_net_gain: i64,
    pub arm2_vs_arm3_newcombe_ci95_hi_tasks: f64,
    pub arm2_vs_arm3_mcnemar_p1: f64,

    pub arm2_vs_arm4_net_gain: i64,
    pub arm2_vs_arm4_newcombe_ci95_hi_tasks: f64,
    pub arm2_vs_arm4_mcnemar_p1: f64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct W7DualVerdict {
    pub run_validity: String,
    pub scientific_verdict: Option<String>,
    pub final_decision: String,
    pub triggered_voids: Vec<String>,
    pub triggered_scientific: Vec<String>,
}

/// Evaluate the Rev 5 dual verdict (`run_validity`, `scientific_verdict`, `final_decision`)
/// strictly by FIRST-MATCH over `spec.verdict_architecture.run_validity_precedence` and
/// `spec.verdict_architecture.scientific_verdict_precedence`, reading 100% of thresholds from `spec`.
pub fn evaluate_w7_dual_verdict(spec: &W7Spec, inp: &W7VerdictInputs) -> W7DualVerdict {
    let b = &spec.budgets;
    let g = &spec.gates;
    let k = &spec.kill_controls;
    let s2 = &spec.system2_discovery;
    let mf = &spec
        .lora_consolidation
        .stage2b_full_dose_merge_fidelity_gate;

    // -----------------------------------------------------------------------
    // 1. Run Validity Predicates (6 VOID_* checks)
    // -----------------------------------------------------------------------
    let void_budget = inp.stage1b1_active_gpu_secs > b.stage1b1_smoke_active_gpu_cap_secs_lte
        || inp.stage1b1_total_worker_secs > b.stage1b1_smoke_total_worker_cap_secs_lte
        || inp.stage1b2_total_worker_secs > b.stage1b2_parity_total_worker_cap_secs_lte
        || inp.stage1c_active_gpu_secs > b.stage1c_calib_active_gpu_cap_secs_lte
        || inp.stage1c_total_worker_secs > b.stage1c_calib_total_worker_cap_secs_lte
        || inp.actual_dev_worker_secs > b.wave_cumulative_dev_worker_cap_secs_lte
        || inp.actual_val_worker_secs > b.wave_cumulative_val_worker_cap_secs_lte
        || (inp.pre_launch_dev_checked
            && (inp.spent_dev_worker_secs
                + b.launch_gate_safety_factor * inp.projected_remaining_dev_worker_secs
                > b.wave_cumulative_dev_worker_cap_secs_lte))
        || (inp.pre_launch_val_checked
            && (b.launch_gate_safety_factor * inp.projected_val_worker_secs
                > b.wave_cumulative_val_worker_cap_secs_lte));

    let void_prereq = !inp.prereq_receipt_valid;

    let base_decode_defect = inp.base_model_decode_checked
        && (inp.base_forbidden_raw_think_token_count > g.base_forbidden_raw_think_token_count_eq
            || inp.base_smoke_length_stopped_count > g.base_smoke_max_length_stopped_count_eq
            || inp.base_max_length_stopped_rate > g.base_max_length_stopped_rate_lte
            || inp.base_length_stopped_gate_failed);

    let void_harness = !inp.hygiene_passed
        || inp.positive_control_pass_rate < g.positive_control_pass_rate_eq
        || inp.red_team_exact_code_rate < g.red_team_exact_code_rate_eq
        || inp
            .arm_1_oof_200_solved
            .is_some_and(|s| s < g.oof_200_min_base_solved_gte)
        || base_decode_defect
        || inp
            .sampler_canary_distinct
            .is_some_and(|d| d < s2.sampler_canary_stage1b2.min_distinct_raw_outputs_gte)
        || inp
            .calib64_raw_distinct
            .is_some_and(|d| d < s2.distinctness_calib64.min_raw_distinct_gte)
        || inp
            .calib64_norm_distinct
            .is_some_and(|d| d < s2.distinctness_calib64.min_norm_distinct_gte)
        || (inp.stage1b2_checked && !inp.stage1b2_smoke_merge_wiring_and_reload_parity_passed);

    let void_rule_solvable = inp
        .dev_train_kill_max_overall
        .is_some_and(|r| r > k.max_pass_rate_overall_lte)
        || inp
            .dev_train_kill_max_single_family
            .is_some_and(|r| r > k.max_pass_rate_per_family_lte)
        || inp
            .eval_fresh_kill_max_overall
            .is_some_and(|r| r > k.max_pass_rate_overall_lte)
        || inp
            .eval_fresh_kill_max_single_family
            .is_some_and(|r| r > k.max_pass_rate_per_family_lte);

    let void_dev_band = inp
        .calib_g0_solves
        .is_some_and(|c| c < g.calib_g0_solves_min_int || c > g.calib_g0_solves_max_int)
        || inp.dev_train_g0_solves.is_some_and(|c| {
            c < g.dev_train_g0_solves_strict_min_int || c > g.dev_train_g0_solves_strict_max_int
        })
        || inp.eval_matched_g0_solves.is_some_and(|c| {
            c < g.eval_matched_g0_solves_strict_min_int
                || c > g.eval_matched_g0_solves_strict_max_int
        });

    let void_low_discovery = inp
        .calib_recovery_rate
        .is_some_and(|r| r < s2.calib_recovery_min_rate_gte)
        || inp
            .calib_projected_dev_discoveries
            .is_some_and(|p| p < s2.calib_projected_dev_discoveries_min_gte)
        || inp
            .calib_noop_rate
            .is_some_and(|r| r > s2.max_noop_repair_rate_lte)
        || inp
            .dev_train_eligible_non_singleton_discoveries
            .is_some_and(|d| d < s2.min_verified_discoveries_total_gte)
        || inp
            .dev_train_verified_families
            .is_some_and(|f| f < s2.min_verified_discoveries_families_gte)
        || inp
            .pre_train_pure_miss_aggregate_mean_nll
            .is_some_and(|nll| nll < s2.min_pre_train_discovery_aggregate_mean_target_nll_gte)
        || (inp.arm4_matching_checked && !inp.arm4_complete_bipartite_matching_exists);

    let mut triggered_voids = Vec::new();
    let mut run_validity = "VALID".to_string();
    let mut found_void = false;
    for label in &spec.verdict_architecture.run_validity_precedence {
        let fired = match label.as_str() {
            "VOID_BUDGET_EXCEEDED" => void_budget,
            "VOID_PREREQ_RECEIPT_INVALID" => void_prereq,
            "VOID_HARNESS_DEFECT" => void_harness,
            "VOID_RULE_SOLVABLE" => void_rule_solvable,
            "VOID_DEV_BAND" => void_dev_band,
            "VOID_LOW_DISCOVERY_SIGNAL" => void_low_discovery,
            "VALID" => !found_void,
            _ => false,
        };
        if fired && label != "VALID" {
            triggered_voids.push(label.clone());
            if !found_void {
                run_validity = label.clone();
                found_void = true;
            }
        }
    }

    // -----------------------------------------------------------------------
    // 2. Scientific Verdict Predicates (strictly unmasked even if VOID fired)
    // -----------------------------------------------------------------------
    let max_rel_merge_err = g
        .max_full_dose_relative_merge_fidelity_err_lte
        .min(mf.max_relative_merge_fidelity_err_lte);
    let stage2b_merge_collapse = inp.stage2b_completed
        && (inp
            .post_merge_pure_miss_nll_drop_frac
            .is_none_or(|d| d < g.min_post_merge_target_nll_drop_frac_gte)
            || inp
                .post_merge_exposed_install_rate
                .is_none_or(|r| r < g.min_post_merge_exposed_install_rate_gte)
            || inp
                .arm2_full_dose_base_minus_lora_nll
                .is_none_or(|d| d <= mf.min_base_minus_lora_nll_gt)
            || inp
                .arm2_full_dose_relative_merge_fidelity_err
                .is_none_or(|e| e > max_rel_merge_err));

    let stage2b_retention_fail = (inp.stage2b_completed || inp.stage2c_completed)
        && (inp
            .arm_2_oof_200_gross_losses
            .is_none_or(|gl| gl > g.oof_200_max_gross_losses_lte)
            || inp
                .arm_2_oof_200_net_delta
                .is_none_or(|nd| nd < g.oof_200_min_net_delta_gte));

    let fail_no_lift = inp.stage2c_completed
        && (inp.arm2_vs_arm1_net_gain <= 0
            || inp.arm2_vs_arm1_newcombe_ci95_hi_tasks < (g.eval_min_net_gain_tasks_gte as f64)
            || inp.arm2_vs_arm1_unsolved_by_all_kills_net
                <= g.eval_min_unsolved_by_all_kills_net_gain_gt
            || inp.eval_ood_struct_net < g.eval_ood_struct_min_net_gte);

    let fail_system2_ablation = inp.stage2c_completed
        && (inp.arm2_vs_arm3_net_gain <= 0 || inp.arm2_vs_arm3_newcombe_ci95_hi_tasks <= 0.0);

    let fail_shuffled_placebo = inp.stage2c_completed
        && (inp.arm2_vs_arm4_net_gain <= 0 || inp.arm2_vs_arm4_newcombe_ci95_hi_tasks <= 0.0);

    let any_fail_close = stage2b_merge_collapse
        || stage2b_retention_fail
        || fail_no_lift
        || fail_system2_ablation
        || fail_shuffled_placebo;

    let inconclusive_underpowered = inp.stage2c_completed
        && !any_fail_close
        && (inp.arm2_vs_arm1_net_gain < g.eval_min_net_gain_tasks_gte
            || inp.arm2_vs_arm1_mcnemar_p2 >= g.eval_mcnemar_p2_lt
            || inp.arm2_vs_arm1_mcnemar_p1 >= g.eval_mcnemar_p1_lt
            || inp.arm2_vs_arm1_cp95_win_lo <= g.eval_cp95_conditional_win_rate_lo_gt
            || inp.arm2_vs_arm1_cell_perm_p1 >= g.eval_cell_permutation_p1_lt
            || inp.eval_positive_families < g.eval_min_positive_families_gte
            || inp.eval_negative_families > g.eval_max_negative_families_lte
            || (g.eval_lofo_all_positive_eq && !inp.eval_lofo_all_positive)
            || inp.arm2_vs_arm3_mcnemar_p1 >= g.ablation_system2_mcnemar_p1_lt
            || inp.arm2_vs_arm4_mcnemar_p1 >= g.ablation_shuffled_placebo_mcnemar_p1_lt);

    let mut triggered_scientific = Vec::new();
    let scientific_verdict =
        if !inp.stage2c_completed && !stage2b_merge_collapse && !stage2b_retention_fail {
            None
        } else {
            let mut chosen: Option<String> = None;
            for label in &spec.verdict_architecture.scientific_verdict_precedence {
                let fired = match label.as_str() {
                    "FAIL_CLOSE_MERGE_COLLAPSE" => stage2b_merge_collapse,
                    "FAIL_CLOSE_RETENTION" => stage2b_retention_fail,
                    "FAIL_CLOSE_NO_FIRST_ORDER_LIFT" => fail_no_lift,
                    "FAIL_CLOSE_SYSTEM2_ABLATION" => fail_system2_ablation,
                    "FAIL_CLOSE_SHUFFLED_PLACEBO" => fail_shuffled_placebo,
                    "INCONCLUSIVE_UNDERPOWERED" => inconclusive_underpowered,
                    "ADVANCE_CANDIDATE" => {
                        inp.stage2c_completed && !any_fail_close && !inconclusive_underpowered
                    }
                    _ => false,
                };
                if fired {
                    triggered_scientific.push(label.clone());
                    if chosen.is_none() {
                        chosen = Some(label.clone());
                    }
                }
            }
            chosen
        };

    // -----------------------------------------------------------------------
    // 3. Final Decision Rule
    // -----------------------------------------------------------------------
    let final_decision =
        if run_validity == "VALID" && scientific_verdict.as_deref() == Some("ADVANCE_CANDIDATE") {
            "ADVANCE_TO_SPRINT24_G2".to_string()
        } else if run_validity != "VALID" {
            run_validity.clone()
        } else {
            scientific_verdict
                .clone()
                .unwrap_or_else(|| "VOID_HARNESS_DEFECT".to_string())
        };

    W7DualVerdict {
        run_validity,
        scientific_verdict,
        final_decision,
        triggered_voids,
        triggered_scientific,
    }
}

// ===========================================================================
// Comprehensive Unit Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weight_rsi_w7::spec::{
        build_w7_calib_64, build_w7_dev_smoke, build_w7_dev_train, build_w7_eval_fresh,
        hash_w7_task_pool,
    };
    use std::collections::BTreeSet;
    use std::path::PathBuf;

    fn load_rev5_spec() -> W7Spec {
        let manifest_rel = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../docs/prereg/sprint23_wave_w7_rustcore8_spec.json");
        let p = if manifest_rel.exists() {
            manifest_rel
        } else {
            PathBuf::from(crate::weight_rsi_w7::DEFAULT_W7_SPEC_PATH)
        };
        let (spec, sha) = W7Spec::load(&p).expect("load frozen Rev 5 W7 spec");
        assert_eq!(sha.len(), 64);
        spec
    }

    fn clean_advancing_inputs() -> W7VerdictInputs {
        W7VerdictInputs {
            stage1b1_active_gpu_secs: 42.0,
            stage1b1_total_worker_secs: 107.0,
            stage1b2_total_worker_secs: 375.0,
            stage1c_active_gpu_secs: 900.0,
            stage1c_total_worker_secs: 975.0,
            actual_dev_worker_secs: 5800.0,
            actual_val_worker_secs: 3200.0,
            pre_launch_dev_checked: true,
            spent_dev_worker_secs: 1450.0,
            projected_remaining_dev_worker_secs: 4400.0,
            pre_launch_val_checked: true,
            projected_val_worker_secs: 3225.0,
            prereq_receipt_valid: true,
            hygiene_passed: true,
            positive_control_pass_rate: 1.0,
            red_team_exact_code_rate: 1.0,
            arm_1_oof_200_solved: Some(179),
            base_model_decode_checked: true,
            base_forbidden_raw_think_token_count: 0,
            base_smoke_length_stopped_count: 0,
            base_max_length_stopped_rate: 0.0,
            base_length_stopped_gate_failed: false,
            sampler_canary_distinct: Some(16),
            calib64_raw_distinct: Some(62),
            calib64_norm_distinct: Some(60),
            stage1b2_checked: true,
            stage1b2_smoke_merge_wiring_and_reload_parity_passed: true,
            dev_train_kill_max_overall: Some(0.17),
            dev_train_kill_max_single_family: Some(0.25),
            eval_fresh_kill_max_overall: Some(0.165),
            eval_fresh_kill_max_single_family: Some(0.25),
            calib_g0_solves: Some(30),
            dev_train_g0_solves: Some(115),
            eval_matched_g0_solves: Some(85),
            calib_recovery_rate: Some(0.41),
            calib_projected_dev_discoveries: Some(55),
            calib_noop_rate: Some(0.13),
            dev_train_eligible_non_singleton_discoveries: Some(48),
            dev_train_verified_families: Some(7),
            pre_train_pure_miss_aggregate_mean_nll: Some(0.096),
            arm4_matching_checked: true,
            arm4_complete_bipartite_matching_exists: true,
            stage2b_completed: true,
            post_merge_pure_miss_nll_drop_frac: Some(0.46),
            post_merge_exposed_install_rate: Some(0.55),
            arm2_full_dose_base_minus_lora_nll: Some(0.053),
            arm2_full_dose_relative_merge_fidelity_err: Some(0.16),
            arm_2_oof_200_gross_losses: Some(1),
            arm_2_oof_200_net_delta: Some(0),
            stage2c_completed: true,
            arm2_vs_arm1_net_gain: 18,
            arm2_vs_arm1_newcombe_ci95_hi_tasks: 28.0,
            arm2_vs_arm1_unsolved_by_all_kills_net: 12,
            arm2_vs_arm1_mcnemar_p2: 0.002,
            arm2_vs_arm1_mcnemar_p1: 0.001,
            arm2_vs_arm1_cp95_win_lo: 0.62,
            arm2_vs_arm1_cell_perm_p1: 0.004,
            eval_positive_families: 6,
            eval_negative_families: 0,
            eval_lofo_all_positive: true,
            eval_ood_struct_net: 2,
            arm2_vs_arm3_net_gain: 14,
            arm2_vs_arm3_newcombe_ci95_hi_tasks: 22.0,
            arm2_vs_arm3_mcnemar_p1: 0.003,
            arm2_vs_arm4_net_gain: 15,
            arm2_vs_arm4_newcombe_ci95_hi_tasks: 24.0,
            arm2_vs_arm4_mcnemar_p1: 0.002,
        }
    }

    #[test]
    fn test_load_frozen_rev5_spec() {
        let spec = load_rev5_spec();
        assert_eq!(spec.format, "rwkv-clm-wave-w7-spec/6");
        assert_eq!(spec.revision, 6);
        assert_eq!(spec.benchmark.splits.dev_train_total, 256);
        assert_eq!(spec.lora_consolidation.unique_coding_tasks_exact, 40);
        assert_eq!(spec.lora_consolidation.max_steps, 28);
        assert_eq!(spec.lora_consolidation.warmup_steps_stage2b, 2);
        assert_eq!(spec.benchmark.red_team_cases.len(), 12);
        assert_eq!(spec.kill_controls.gated_arms.len(), 5);

        // Verify deterministic pool builders & cross-split ID disjointness
        let smoke = build_w7_dev_smoke(&spec);
        let calib = build_w7_calib_64(&spec);
        let train = build_w7_dev_train(&spec);
        let (eval_all, eval_matched, eval_ood) = build_w7_eval_fresh(&spec);

        assert_eq!(smoke.len(), 8);
        assert_eq!(calib.len(), 64);
        assert_eq!(train.len(), 256);
        assert_eq!(eval_all.len(), 256);
        assert_eq!(eval_matched.len(), 192);
        assert_eq!(eval_ood.len(), 64);

        assert!(smoke.iter().all(|t| !t.struct_key.is_ood_struct()));
        assert!(calib.iter().all(|t| !t.struct_key.is_ood_struct()));
        assert!(train.iter().all(|t| !t.struct_key.is_ood_struct()));
        assert!(eval_matched.iter().all(|t| !t.struct_key.is_ood_struct()));
        assert!(eval_ood.iter().all(|t| t.struct_key.is_ood_struct()));

        let all_ids: BTreeSet<&str> = smoke
            .iter()
            .chain(calib.iter())
            .chain(train.iter())
            .chain(eval_all.iter())
            .map(|t| t.id.as_str())
            .collect();
        assert_eq!(all_ids.len(), 8 + 64 + 256 + 256);
        assert_eq!(
            hash_w7_task_pool(&smoke),
            hash_w7_task_pool(&build_w7_dev_smoke(&spec))
        );
    }

    #[test]
    fn test_pinned_28_step_lr_vector_matches_engine() {
        let spec = load_rev5_spec();
        let max_steps = spec.lora_consolidation.max_steps;
        let lr = spec.lora_consolidation.lr;
        let min_lr = spec.lora_consolidation.min_lr;
        assert_eq!(max_steps, 28);

        let sched = compute_qwen3_lora_lr_schedule(max_steps, lr, min_lr);
        assert_eq!(sched.len(), 28);

        // Replicate exact `crates/swarm-cuda/src/deep_qwen3_engine.rs:5019-5026` formula
        let warmup = (max_steps / 10).max(1);
        assert_eq!(warmup, spec.lora_consolidation.warmup_steps_stage2b);
        assert_eq!(warmup, 2);

        for step in 1..=max_steps {
            let expected = if step <= warmup {
                lr * (step as f32) / (warmup as f32)
            } else {
                let prog = ((step - warmup) as f32) / ((max_steps - warmup).max(1) as f32);
                let cos_w = 0.5 * (1.0 + (std::f32::consts::PI * prog).cos());
                min_lr + (lr - min_lr) * cos_w
            };
            assert_eq!(
                sched[step - 1].to_bits(),
                expected.to_bits(),
                "bit mismatch at step {step}"
            );
        }

        // Key pinned anchor values
        assert!((sched[0] - 1.0e-4).abs() < 1e-10); // step 1 = 0.5 * lr
        assert!((sched[1] - 2.0e-4).abs() < 1e-10); // step 2 = peak lr
        assert!((sched[27] - 2.0e-5).abs() < 1e-10); // step 28 = min_lr
        // Strict monotonic cosine decay from step 2..=28
        for s in 2..max_steps {
            assert!(
                sched[s] < sched[s - 1],
                "expected strict cosine decay at step {}: {} >= {}",
                s + 1,
                sched[s],
                sched[s - 1]
            );
        }

        // Also check 4-step Stage 1b-2 smoke warmup == 1
        let smoke_sched = compute_qwen3_lora_lr_schedule(
            spec.lora_consolidation
                .stage1b2_smoke_merge_wiring_check
                .steps,
            spec.lora_consolidation.stage1b2_smoke_merge_wiring_check.lr,
            min_lr,
        );
        assert_eq!(smoke_sched.len(), 4);
        assert!((smoke_sched[0] - 2.0e-4).abs() < 1e-10);
        assert!((smoke_sched[3] - 2.0e-5).abs() < 1e-10);
    }

    #[test]
    fn test_arm4_kuhn_matching_and_no_matching() {
        // 1. Valid bipartite graph requiring an augmenting path (0->{1}, 1->{2,0}, 2->{1,3}, 3->{2,0})
        let adj = vec![vec![1], vec![0, 2], vec![1, 3], vec![0, 2]];
        let matched = find_kuhn_perfect_matching(&adj).expect("perfect derangement exists");
        assert_eq!(matched.len(), 4);
        // Deterministic verification: every recipient j has a unique donor != j and edge (donor -> j) exists
        let unique_donors: BTreeSet<usize> = matched.iter().copied().collect();
        assert_eq!(unique_donors.len(), 4);
        for (recipient, &donor) in matched.iter().enumerate() {
            assert_ne!(donor, recipient, "fixed point found at {recipient}");
            assert!(
                adj[donor].contains(&recipient),
                "missing edge {donor} -> {recipient}"
            );
        }
        // Determinism check (same result regardless of unsorted/duplicate input order)
        let adj_unsorted = vec![vec![1, 1], vec![2, 0], vec![3, 1], vec![2, 0, 2]];
        assert_eq!(find_kuhn_perfect_matching(&adj_unsorted), Some(matched));

        // 2. Unmatchable graph (Hall violation: donors 0 and 2 can ONLY map to recipient 1,
        //    e.g., because edges to other recipients were blocked by HID14 pass or PANIC_HID)
        let blocked_adj = vec![vec![1], vec![0, 2], vec![1]];
        assert_eq!(find_kuhn_perfect_matching(&blocked_adj), None);

        // 3. Edge qualification predicate checks
        let ok_hid_fail = W7VerifyOutcome {
            passed: false,
            error_code: "E_RUST_PUBLIC_TEST_FAILED".to_string(),
            pub_passed: 0,
            hid_passed: 3,
            hidden_executed: true,
            nonce_attested: true,
            compile_ms: 10,
            exec_ms: 2,
            detail: String::new(),
        };
        assert!(arm4_edge_qualifies(&ok_hid_fail));

        let panic_hid = W7VerifyOutcome {
            passed: false,
            error_code: "E_RUST_RUNTIME_PANIC".to_string(),
            pub_passed: 0,
            hid_passed: 0,
            hidden_executed: true,
            nonce_attested: true,
            compile_ms: 10,
            exec_ms: 2,
            detail: "PANIC_HID".to_string(),
        };
        assert!(!arm4_edge_qualifies(&panic_hid));

        let unexecuted_hid = W7VerifyOutcome {
            passed: false,
            error_code: "E_RUST_PUBLIC_TEST_FAILED".to_string(),
            pub_passed: 0,
            hid_passed: 0,
            hidden_executed: false,
            nonce_attested: true,
            compile_ms: 10,
            exec_ms: 2,
            detail: String::new(),
        };
        assert!(!arm4_edge_qualifies(&unexecuted_hid));

        let unattested = W7VerifyOutcome {
            passed: false,
            error_code: "E_RUST_COMPILE_FAILED".to_string(),
            pub_passed: 0,
            hid_passed: 0,
            hidden_executed: true,
            nonce_attested: false,
            compile_ms: 10,
            exec_ms: 0,
            detail: String::new(),
        };
        assert!(!arm4_edge_qualifies(&unattested));

        let accidental_all_hid_pass = W7VerifyOutcome {
            passed: false,
            error_code: "E_RUST_PUBLIC_TEST_FAILED".to_string(),
            pub_passed: 5,
            hid_passed: W7_HID_COUNT,
            hidden_executed: true,
            nonce_attested: true,
            compile_ms: 10,
            exec_ms: 2,
            detail: String::new(),
        };
        assert!(!arm4_edge_qualifies(&accidental_all_hid_pass));
    }

    #[test]
    fn test_all_dual_verdicts_and_precedence() {
        let spec = load_rev5_spec();

        // 1. ADVANCE_TO_SPRINT24_G2
        let v_adv = evaluate_w7_dual_verdict(&spec, &clean_advancing_inputs());
        assert_eq!(v_adv.run_validity, "VALID");
        assert_eq!(
            v_adv.scientific_verdict.as_deref(),
            Some("ADVANCE_CANDIDATE")
        );
        assert_eq!(v_adv.final_decision, "ADVANCE_TO_SPRINT24_G2");
        assert!(v_adv.triggered_voids.is_empty());

        // 2. All 6 VOID_* verdicts individually
        {
            let mut inp = clean_advancing_inputs();
            inp.actual_dev_worker_secs = 7200.1;
            let v = evaluate_w7_dual_verdict(&spec, &inp);
            assert_eq!(v.run_validity, "VOID_BUDGET_EXCEEDED");
            assert_eq!(v.final_decision, "VOID_BUDGET_EXCEEDED");
        }
        {
            let mut inp = clean_advancing_inputs();
            inp.prereq_receipt_valid = false;
            let v = evaluate_w7_dual_verdict(&spec, &inp);
            assert_eq!(v.run_validity, "VOID_PREREQ_RECEIPT_INVALID");
            assert_eq!(v.final_decision, "VOID_PREREQ_RECEIPT_INVALID");
        }
        {
            let mut inp = clean_advancing_inputs();
            inp.base_forbidden_raw_think_token_count = 1;
            let v = evaluate_w7_dual_verdict(&spec, &inp);
            assert_eq!(v.run_validity, "VOID_HARNESS_DEFECT");
            assert_eq!(v.final_decision, "VOID_HARNESS_DEFECT");
        }
        {
            let mut inp = clean_advancing_inputs();
            inp.dev_train_kill_max_single_family = Some(0.36);
            let v = evaluate_w7_dual_verdict(&spec, &inp);
            assert_eq!(v.run_validity, "VOID_RULE_SOLVABLE");
            assert_eq!(v.final_decision, "VOID_RULE_SOLVABLE");
        }
        {
            let mut inp = clean_advancing_inputs();
            inp.dev_train_g0_solves = Some(38);
            let v = evaluate_w7_dual_verdict(&spec, &inp);
            assert_eq!(v.run_validity, "VOID_DEV_BAND");
            assert_eq!(v.final_decision, "VOID_DEV_BAND");
        }
        {
            let mut inp = clean_advancing_inputs();
            inp.arm4_complete_bipartite_matching_exists = false;
            let v = evaluate_w7_dual_verdict(&spec, &inp);
            assert_eq!(v.run_validity, "VOID_LOW_DISCOVERY_SIGNAL");
            assert_eq!(v.final_decision, "VOID_LOW_DISCOVERY_SIGNAL");
        }

        // 3. All 5 FAIL_CLOSE_* verdicts + INCONCLUSIVE_UNDERPOWERED
        {
            let mut inp = clean_advancing_inputs();
            inp.stage2c_completed = false;
            inp.arm2_full_dose_relative_merge_fidelity_err = Some(0.26);
            let v = evaluate_w7_dual_verdict(&spec, &inp);
            assert_eq!(v.run_validity, "VALID");
            assert_eq!(
                v.scientific_verdict.as_deref(),
                Some("FAIL_CLOSE_MERGE_COLLAPSE")
            );
            assert_eq!(v.final_decision, "FAIL_CLOSE_MERGE_COLLAPSE");
        }
        {
            let mut inp = clean_advancing_inputs();
            inp.stage2c_completed = false;
            inp.arm_2_oof_200_gross_losses = Some(5);
            let v = evaluate_w7_dual_verdict(&spec, &inp);
            assert_eq!(v.run_validity, "VALID");
            assert_eq!(
                v.scientific_verdict.as_deref(),
                Some("FAIL_CLOSE_RETENTION")
            );
            assert_eq!(v.final_decision, "FAIL_CLOSE_RETENTION");
        }
        {
            let mut inp = clean_advancing_inputs();
            inp.eval_ood_struct_net = -1;
            let v = evaluate_w7_dual_verdict(&spec, &inp);
            assert_eq!(v.run_validity, "VALID");
            assert_eq!(
                v.scientific_verdict.as_deref(),
                Some("FAIL_CLOSE_NO_FIRST_ORDER_LIFT")
            );
            assert_eq!(v.final_decision, "FAIL_CLOSE_NO_FIRST_ORDER_LIFT");
        }
        {
            let mut inp = clean_advancing_inputs();
            inp.arm2_vs_arm3_net_gain = 0;
            let v = evaluate_w7_dual_verdict(&spec, &inp);
            assert_eq!(v.run_validity, "VALID");
            assert_eq!(
                v.scientific_verdict.as_deref(),
                Some("FAIL_CLOSE_SYSTEM2_ABLATION")
            );
            assert_eq!(v.final_decision, "FAIL_CLOSE_SYSTEM2_ABLATION");
        }
        {
            let mut inp = clean_advancing_inputs();
            inp.arm2_vs_arm4_net_gain = -2;
            let v = evaluate_w7_dual_verdict(&spec, &inp);
            assert_eq!(v.run_validity, "VALID");
            assert_eq!(
                v.scientific_verdict.as_deref(),
                Some("FAIL_CLOSE_SHUFFLED_PLACEBO")
            );
            assert_eq!(v.final_decision, "FAIL_CLOSE_SHUFFLED_PLACEBO");
        }
        {
            let mut inp = clean_advancing_inputs();
            inp.arm2_vs_arm1_net_gain = 8; // positive + CI_hi >= 10, but < 10 -> INCONCLUSIVE
            inp.arm2_vs_arm1_newcombe_ci95_hi_tasks = 15.0;
            let v = evaluate_w7_dual_verdict(&spec, &inp);
            assert_eq!(v.run_validity, "VALID");
            assert_eq!(
                v.scientific_verdict.as_deref(),
                Some("INCONCLUSIVE_UNDERPOWERED")
            );
            assert_eq!(v.final_decision, "INCONCLUSIVE_UNDERPOWERED");
        }

        // 4. Multi-FAIL_CLOSE tie-breaking strictly by first-match precedence
        {
            let mut inp = clean_advancing_inputs();
            inp.arm_2_oof_200_net_delta = Some(-2); // FAIL_CLOSE_RETENTION (#2)
            inp.arm2_vs_arm1_net_gain = 0; // FAIL_CLOSE_NO_FIRST_ORDER_LIFT (#3)
            inp.arm2_vs_arm3_net_gain = 0; // FAIL_CLOSE_SYSTEM2_ABLATION (#4)
            inp.arm2_vs_arm4_net_gain = 0; // FAIL_CLOSE_SHUFFLED_PLACEBO (#5)
            let v = evaluate_w7_dual_verdict(&spec, &inp);
            assert_eq!(
                v.scientific_verdict.as_deref(),
                Some("FAIL_CLOSE_RETENTION")
            );
            assert_eq!(v.final_decision, "FAIL_CLOSE_RETENTION");
            assert_eq!(
                v.triggered_scientific,
                vec![
                    "FAIL_CLOSE_RETENTION",
                    "FAIL_CLOSE_NO_FIRST_ORDER_LIFT",
                    "FAIL_CLOSE_SYSTEM2_ABLATION",
                    "FAIL_CLOSE_SHUFFLED_PLACEBO",
                ]
            );
        }

        // 5. Post-EVAL VOID_DEV_BAND MUST unmask scientific_verdict = Some("ADVANCE_CANDIDATE")
        //    while setting final_decision = "VOID_DEV_BAND"!
        {
            let mut inp = clean_advancing_inputs();
            inp.eval_matched_g0_solves = Some(135); // > 134 -> VOID_DEV_BAND
            let v = evaluate_w7_dual_verdict(&spec, &inp);
            assert_eq!(v.run_validity, "VOID_DEV_BAND");
            assert_eq!(v.scientific_verdict.as_deref(), Some("ADVANCE_CANDIDATE"));
            assert_eq!(v.final_decision, "VOID_DEV_BAND");
        }

        // 6. Post-Stage-2b Stage 1a-EVAL VOID_RULE_SOLVABLE (Stage 2b passed, Stage 2c not run)
        //    MUST set scientific_verdict = None and final_decision = "VOID_RULE_SOLVABLE"!
        {
            let mut inp = clean_advancing_inputs();
            inp.stage2b_completed = true;
            inp.stage2c_completed = false;
            inp.eval_fresh_kill_max_overall = Some(0.28); // > 0.25 -> VOID_RULE_SOLVABLE
            let v = evaluate_w7_dual_verdict(&spec, &inp);
            assert_eq!(v.run_validity, "VOID_RULE_SOLVABLE");
            assert_eq!(v.scientific_verdict, None);
            assert_eq!(v.final_decision, "VOID_RULE_SOLVABLE");
        }
    }
}
