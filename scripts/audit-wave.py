#!/usr/bin/env python3
"""Automated AGENTS.md §7.6 + 0-Mismatch RSI Wave Receipt Auditor.

Stdlib-only Python 3 auditor supporting both single-file `stage2c_eval.json`
and strict two-file split `stage2c_summary.json` + `stage2c_sealed_rows.json`.

Strictly aggregate-only output: NEVER prints EVAL task text, code, prompts,
raw_token_ids, verify_detail, or per-task rows.

Usage:
  python3 scripts/audit-wave.py --spec <spec.json> --evidence-dir <dir> [--tol 1e-10] [--json]
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import glob
import hashlib
import json
import math
import os
import sys
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

FAMILIES = ["F01", "F02", "F03", "F04", "F05", "F06", "F07", "F08"]
ARM_ORDER = [
    "arm_1_G0_base",
    "arm_2_G1_verified",
    "arm_3_G1_system2_ablated",
    "arm_4_G1_shuffled_placebo",
]
TRAINED_ARMS = [
    "arm_2_G1_verified",
    "arm_3_G1_system2_ablated",
    "arm_4_G1_shuffled_placebo",
]
FORBIDDEN_SUMMARY_KEYS = {
    "eval_rows",
    "per_task_rows",
    "raw_token_ids",
    "verify_detail",
}


# ---------------------------------------------------------------------------
# Cryptographic & JSON Helpers
# ---------------------------------------------------------------------------


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def find_forbidden_summary_keys(obj: Any, prefix: str = "") -> List[str]:
    """Recursively scan a summary JSON object for forbidden raw EVAL row keys."""
    hits: List[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            full = f"{prefix}.{k}" if prefix else k
            if k in FORBIDDEN_SUMMARY_KEYS:
                hits.append(full)
            elif k == "rows" and isinstance(v, list) and v and isinstance(v[0], dict):
                if any(rk in v[0] for rk in ("task_id", "raw_token_ids", "verify_detail")):
                    hits.append(full)
            hits.extend(find_forbidden_summary_keys(v, full))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            if isinstance(item, (dict, list)):
                hits.extend(find_forbidden_summary_keys(item, f"{prefix}[{idx}]"))
    return hits


# ---------------------------------------------------------------------------
# Exact Statistical Primitives (Matching crates/rsi-runner/src/w6_ladder/stats.rs)
# ---------------------------------------------------------------------------


def paired_mcnemar_exact(gains: int, losses: int) -> Tuple[float, float]:
    """Return (p_two_sided, p_one_sided) matching rsi_governance::stats::paired_mcnemar_exact."""
    d = gains + losses
    if d == 0:
        return (1.0, 1.0)
    denom = 1 << d
    upper = sum(math.comb(d, k) for k in range(gains, d + 1))
    lower = sum(math.comb(d, k) for k in range(0, gains + 1))
    p_one = float(Fraction(upper, denom))
    p_low = float(Fraction(lower, denom))
    p_two = min(1.0, 2.0 * min(p_one, p_low))
    return (p_two, p_one)


def _binom_pmf(n: int, k: int, p: float) -> float:
    if k > n or k < 0:
        return 0.0
    if p <= 0.0:
        return 1.0 if k == 0 else 0.0
    if p >= 1.0:
        return 1.0 if k == n else 0.0
    m = min(k, n - k)
    log_c = 0.0
    for i in range(1, m + 1):
        log_c += math.log(float(n - m + i)) - math.log(float(i))
    return math.exp(log_c + k * math.log(p) + (n - k) * math.log(1.0 - p))


def _binom_upper_tail(n: int, k_min: int, p: float) -> float:
    return min(1.0, sum(_binom_pmf(n, k, p) for k in range(k_min, n + 1)))


def _binom_lower_tail(n: int, k_max: int, p: float) -> float:
    return min(1.0, sum(_binom_pmf(n, k, p) for k in range(0, min(k_max, n) + 1)))


def clopper_pearson_95(k: int, n: int) -> Tuple[float, float]:
    """Exact equal-tailed two-sided Clopper-Pearson 95% CI matching stats.rs:66-102."""
    if n == 0:
        return (0.0, 1.0)
    alpha_half = 0.025
    if k == 0:
        lo = 0.0
    else:
        l, r = 0.0, k / n
        for _ in range(64):
            mid = 0.5 * (l + r)
            if _binom_upper_tail(n, k, mid) > alpha_half:
                r = mid
            else:
                l = mid
        lo = l
    if k == n:
        hi = 1.0
    else:
        l, r = k / n, 1.0
        for _ in range(64):
            mid = 0.5 * (l + r)
            if _binom_lower_tail(n, k, mid) > alpha_half:
                l = mid
            else:
                r = mid
        hi = r
    return (lo, hi)


def _wilson_95_interval(k: float, n: float) -> Tuple[float, float]:
    if n <= 0.0:
        return (0.0, 1.0)
    z = 1.959963984540054
    z2 = z * z
    p = k / n
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt(max(0.0, p * (1.0 - p) / n + z2 / (4.0 * n * n)))
    return (max(0.0, min(1.0, center - half)), max(0.0, min(1.0, center + half)))


def newcombe_method10_paired_95(n11: int, n10: int, n01: int, n00: int) -> Tuple[float, float]:
    """Exact Newcombe-Wilson Method 10 paired risk-difference 95% CI (stats.rs:120-168)."""
    n = float(n11 + n10 + n01 + n00)
    if n <= 0.0:
        return (0.0, 0.0)
    e = float(n11 + n10)
    f = float(n01 + n00)
    g = float(n11 + n01)
    h = float(n10 + n00)
    p1 = e / n
    p2 = g / n
    theta = p1 - p2

    l1, u1 = _wilson_95_interval(e, n)
    l2, u2 = _wilson_95_interval(g, n)

    denom_phi = math.sqrt(e * f * g * h)
    if denom_phi <= 0.0:
        phi = 0.0
    else:
        cross = float(n11) * float(n00) - float(n10) * float(n01)
        if cross > n / 2.0:
            num = cross - n / 2.0
        elif cross >= 0.0:
            num = 0.0
        else:
            num = cross
        phi = max(-1.0, min(1.0, num / denom_phi))

    d1_lo = p1 - l1
    d2_hi = u2 - p2
    delta_lo = math.sqrt(max(0.0, d1_lo * d1_lo - 2.0 * phi * d1_lo * d2_hi + d2_hi * d2_hi))

    d1_hi = u1 - p1
    d2_lo = p2 - l2
    delta_hi = math.sqrt(max(0.0, d1_hi * d1_hi - 2.0 * phi * d1_hi * d2_lo + d2_lo * d2_lo))

    return (max(-1.0, min(1.0, theta - delta_lo)), max(-1.0, min(1.0, theta + delta_hi)))


def compute_paired_stats(a: Sequence[bool], b: Sequence[bool]) -> Dict[str, Any]:
    assert len(a) == len(b)
    n = len(a)
    n11 = n10 = n01 = n00 = 0
    for ai, bi in zip(a, b):
        if ai and bi:
            n11 += 1
        elif ai and not bi:
            n10 += 1
        elif (not ai) and bi:
            n01 += 1
        else:
            n00 += 1
    p2, p1 = paired_mcnemar_exact(n10, n01)
    d = n10 + n01
    cp_lo, cp_hi = (0.0, 1.0) if d == 0 else clopper_pearson_95(n10, d)
    nw_lo, nw_hi = newcombe_method10_paired_95(n11, n10, n01, n00)
    net_diff = n10 - n01
    rate_diff = 0.0 if n == 0 else float(net_diff) / float(n)
    return {
        "n": n,
        "n11": n11,
        "n10_wins": n10,
        "n01_losses": n01,
        "n00": n00,
        "a_solved": n11 + n10,
        "b_solved": n11 + n01,
        "net_diff": net_diff,
        "rate_diff": rate_diff,
        "mcnemar_p2": p2,
        "mcnemar_p1": p1,
        "cp95_conditional_win_lo": cp_lo,
        "cp95_conditional_win_hi": cp_hi,
        "newcombe_ci95_lo_rate": nw_lo,
        "newcombe_ci95_hi_rate": nw_hi,
        "newcombe_ci95_lo_tasks": nw_lo * float(n),
        "newcombe_ci95_hi_tasks": nw_hi * float(n),
    }


def cell_sign_flip_permutation_p1(cell_nets: Sequence[int], iters: int, seed: int) -> float:
    """Exact SplitMix64 sign-flip permutation p1 matching stats.rs:221-261."""
    obs = sum(cell_nets)
    if obs <= 0 or iters == 0:
        return 1.0
    non_zero = [x for x in cell_nets if x != 0]
    if not non_zero:
        return 1.0
    mask64 = 0xFFFFFFFFFFFFFFFF
    state = (seed ^ 0x9E3779B97F4A7C15) & mask64

    def next_u64() -> int:
        nonlocal state
        state = (state + 0x9E3779B97F4A7C15) & mask64
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask64
        return (z ^ (z >> 31)) & mask64

    ge_count = 0
    for _ in range(iters):
        s = 0
        bits = 0
        avail = 0
        for val in non_zero:
            if avail == 0:
                bits = next_u64()
                avail = 64
            if bits & 1:
                s += val
            else:
                s -= val
            bits >>= 1
            avail -= 1
        if s >= obs:
            ge_count += 1
    return float(ge_count + 1) / float(iters + 1)


def compute_family_breadth(
    families: Sequence[str], arm_passed: Sequence[bool], base_passed: Sequence[bool]
) -> Dict[str, Any]:
    per_family: Dict[str, Dict[str, int]] = {}
    pos_fams = 0
    neg_fams = 0
    lofo_min_net: Optional[int] = None
    for fam in FAMILIES:
        wins = losses = total = lofo_w = lofo_l = 0
        for f, a, b in zip(families, arm_passed, base_passed):
            if f == fam:
                total += 1
                if a and not b:
                    wins += 1
                elif (not a) and b:
                    losses += 1
            else:
                if a and not b:
                    lofo_w += 1
                elif (not a) and b:
                    lofo_l += 1
        net = wins - losses
        lofo_net = lofo_w - lofo_l
        if net > 0:
            pos_fams += 1
        elif net < 0:
            neg_fams += 1
        lofo_min_net = lofo_net if lofo_min_net is None else min(lofo_min_net, lofo_net)
        per_family[fam] = {
            "total": total,
            "wins": wins,
            "losses": losses,
            "net": net,
            "lofo_net_without_family": lofo_net,
        }
    assert lofo_min_net is not None
    return {
        "per_family": per_family,
        "positive_families": pos_fams,
        "negative_families": neg_fams,
        "lofo_min_net": lofo_min_net,
        "lofo_all_positive": lofo_min_net > 0,
    }


def _three_state_idx(code: str) -> int:
    if code == "OK":
        return 2
    if code in ("E_RUST_PUBLIC_TEST_FAILED", "E_RUST_HIDDEN_TEST_FAILED", "E_RUST_TIMEOUT"):
        return 1
    return 0


def compute_three_state_transition(a_codes: Sequence[str], b_codes: Sequence[str]) -> Dict[str, Any]:
    mat = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
    b_comp = a_comp = b_pass = a_pass = 0
    for ac, bc in zip(a_codes, b_codes):
        sa = _three_state_idx(ac)
        sb = _three_state_idx(bc)
        mat[sb][sa] += 1
        if sb != 0:
            b_comp += 1
        if sa != 0:
            a_comp += 1
        if sb == 2:
            b_pass += 1
        if sa == 2:
            a_pass += 1
    n = float(max(1, len(a_codes)))
    return {
        "matrix": mat,
        "baseline_compile_rate": b_comp / n,
        "arm_compile_rate": a_comp / n,
        "compile_rate_delta": (a_comp - b_comp) / n,
        "baseline_pass_given_compile": 0.0 if b_comp == 0 else b_pass / float(b_comp),
        "arm_pass_given_compile": 0.0 if a_comp == 0 else a_pass / float(a_comp),
    }


# ---------------------------------------------------------------------------
# Dual-Verdict Evaluator (Matching crates/rsi-runner/src/weight_rsi_w7/verdicts.rs)
# ---------------------------------------------------------------------------


def evaluate_dual_verdict(spec: Dict[str, Any], inp: Dict[str, Any]) -> Dict[str, Any]:
    b = spec["budgets"]
    g = spec["gates"]
    k = spec["kill_controls"]
    s2 = spec["system2_discovery"]
    mf = spec["lora_consolidation"]["stage2b_full_dose_merge_fidelity_gate"]

    void_budget = (
        inp.get("stage1b1_active_gpu_secs", 0.0) > b["stage1b1_smoke_active_gpu_cap_secs_lte"]
        or inp.get("stage1b1_total_worker_secs", 0.0) > b["stage1b1_smoke_total_worker_cap_secs_lte"]
        or inp.get("stage1b2_total_worker_secs", 0.0) > b["stage1b2_parity_total_worker_cap_secs_lte"]
        or inp.get("stage1c_active_gpu_secs", 0.0) > b["stage1c_calib_active_gpu_cap_secs_lte"]
        or inp.get("stage1c_total_worker_secs", 0.0) > b["stage1c_calib_total_worker_cap_secs_lte"]
        or inp.get("actual_dev_worker_secs", 0.0) > b["wave_cumulative_dev_worker_cap_secs_lte"]
        or inp.get("actual_val_worker_secs", 0.0) > b["wave_cumulative_val_worker_cap_secs_lte"]
        or (
            bool(inp.get("pre_launch_dev_checked", False))
            and (
                inp.get("spent_dev_worker_secs", 0.0)
                + b["launch_gate_safety_factor"] * inp.get("projected_remaining_dev_worker_secs", 0.0)
                > b["wave_cumulative_dev_worker_cap_secs_lte"]
            )
        )
        or (
            bool(inp.get("pre_launch_val_checked", False))
            and (
                b["launch_gate_safety_factor"] * inp.get("projected_val_worker_secs", 0.0)
                > b["wave_cumulative_val_worker_cap_secs_lte"]
            )
        )
    )

    void_prereq = not bool(inp.get("prereq_receipt_valid", False))

    base_decode_defect = bool(inp.get("base_model_decode_checked", False)) and (
        inp.get("base_forbidden_raw_think_token_count", 0) > g["base_forbidden_raw_think_token_count_eq"]
        or inp.get("base_smoke_length_stopped_count", 0) > g["base_smoke_max_length_stopped_count_eq"]
        or inp.get("base_max_length_stopped_rate", 0.0) > g["base_max_length_stopped_rate_lte"]
        or bool(inp.get("base_length_stopped_gate_failed", False))
    )

    def opt_lt(val: Optional[float], thresh: float) -> bool:
        return val is not None and val < thresh

    def opt_gt(val: Optional[float], thresh: float) -> bool:
        return val is not None and val > thresh

    def opt_outside(val: Optional[int], lo: int, hi: int) -> bool:
        return val is not None and (val < lo or val > hi)

    void_harness = (
        not bool(inp.get("hygiene_passed", False))
        or inp.get("positive_control_pass_rate", 0.0) < g["positive_control_pass_rate_eq"]
        or inp.get("red_team_exact_code_rate", 0.0) < g["red_team_exact_code_rate_eq"]
        or opt_lt(inp.get("arm_1_oof_200_solved"), g["oof_200_min_base_solved_gte"])
        or base_decode_defect
        or opt_lt(
            inp.get("sampler_canary_distinct"),
            s2["sampler_canary_stage1b2"]["min_distinct_raw_outputs_gte"],
        )
        or opt_lt(
            inp.get("calib64_raw_distinct"),
            s2["distinctness_calib64"]["min_raw_distinct_gte"],
        )
        or opt_lt(
            inp.get("calib64_norm_distinct"),
            s2["distinctness_calib64"]["min_norm_distinct_gte"],
        )
        or (
            bool(inp.get("stage1b2_checked", False))
            and not bool(inp.get("stage1b2_smoke_merge_wiring_and_reload_parity_passed", False))
        )
    )

    void_rule_solvable = (
        opt_gt(inp.get("dev_train_kill_max_overall"), k["max_pass_rate_overall_lte"])
        or opt_gt(inp.get("dev_train_kill_max_single_family"), k["max_pass_rate_per_family_lte"])
        or opt_gt(inp.get("eval_fresh_kill_max_overall"), k["max_pass_rate_overall_lte"])
        or opt_gt(inp.get("eval_fresh_kill_max_single_family"), k["max_pass_rate_per_family_lte"])
    )

    void_dev_band = (
        opt_outside(inp.get("calib_g0_solves"), g["calib_g0_solves_min_int"], g["calib_g0_solves_max_int"])
        or opt_outside(
            inp.get("dev_train_g0_solves"),
            g["dev_train_g0_solves_strict_min_int"],
            g["dev_train_g0_solves_strict_max_int"],
        )
        or opt_outside(
            inp.get("eval_matched_g0_solves"),
            g["eval_matched_g0_solves_strict_min_int"],
            g["eval_matched_g0_solves_strict_max_int"],
        )
    )

    void_low_discovery = (
        opt_lt(inp.get("calib_recovery_rate"), s2["calib_recovery_min_rate_gte"])
        or opt_lt(inp.get("calib_projected_dev_discoveries"), s2["calib_projected_dev_discoveries_min_gte"])
        or opt_gt(inp.get("calib_noop_rate"), s2["max_noop_repair_rate_lte"])
        or opt_lt(
            inp.get("dev_train_eligible_non_singleton_discoveries"),
            s2["min_verified_discoveries_total_gte"],
        )
        or opt_lt(
            inp.get("dev_train_verified_families"),
            s2["min_verified_discoveries_families_gte"],
        )
        or opt_lt(
            inp.get("pre_train_pure_miss_aggregate_mean_nll"),
            s2["min_pre_train_discovery_aggregate_mean_target_nll_gte"],
        )
        or (
            bool(inp.get("arm4_matching_checked", False))
            and not bool(inp.get("arm4_complete_bipartite_matching_exists", False))
        )
    )

    void_map = {
        "VOID_BUDGET_EXCEEDED": void_budget,
        "VOID_PREREQ_RECEIPT_INVALID": void_prereq,
        "VOID_HARNESS_DEFECT": void_harness,
        "VOID_RULE_SOLVABLE": void_rule_solvable,
        "VOID_DEV_BAND": void_dev_band,
        "VOID_LOW_DISCOVERY_SIGNAL": void_low_discovery,
    }
    triggered_voids: List[str] = []
    run_validity = "VALID"
    found_void = False
    for label in spec["verdict_architecture"]["run_validity_precedence"]:
        if label == "VALID":
            continue
        if void_map.get(label, False):
            triggered_voids.append(label)
            if not found_void:
                run_validity = label
                found_void = True

    max_rel_merge_err = min(
        g["max_full_dose_relative_merge_fidelity_err_lte"],
        mf["max_relative_merge_fidelity_err_lte"],
    )

    def none_or_lt(val: Optional[float], thresh: float) -> bool:
        return val is None or val < thresh

    def none_or_le(val: Optional[float], thresh: float) -> bool:
        return val is None or val <= thresh

    def none_or_gt(val: Optional[float], thresh: float) -> bool:
        return val is None or val > thresh

    s2b_done = bool(inp.get("stage2b_completed", False))
    s2c_done = bool(inp.get("stage2c_completed", False))

    stage2b_merge_collapse = s2b_done and (
        none_or_lt(inp.get("post_merge_pure_miss_nll_drop_frac"), g["min_post_merge_target_nll_drop_frac_gte"])
        or none_or_lt(inp.get("post_merge_exposed_install_rate"), g["min_post_merge_exposed_install_rate_gte"])
        or none_or_le(inp.get("arm2_full_dose_base_minus_lora_nll"), mf["min_base_minus_lora_nll_gt"])
        or none_or_gt(inp.get("arm2_full_dose_relative_merge_fidelity_err"), max_rel_merge_err)
    )

    stage2b_retention_fail = (s2b_done or s2c_done) and (
        none_or_gt(inp.get("arm_2_oof_200_gross_losses"), g["oof_200_max_gross_losses_lte"])
        or none_or_lt(inp.get("arm_2_oof_200_net_delta"), g["oof_200_min_net_delta_gte"])
    )

    fail_no_lift = s2c_done and (
        inp["arm2_vs_arm1_net_gain"] <= 0
        or inp["arm2_vs_arm1_newcombe_ci95_hi_tasks"] < float(g["eval_min_net_gain_tasks_gte"])
        or inp["arm2_vs_arm1_unsolved_by_all_kills_net"] <= g["eval_min_unsolved_by_all_kills_net_gain_gt"]
        or inp["eval_ood_struct_net"] < g["eval_ood_struct_min_net_gte"]
    )

    fail_system2_ablation = s2c_done and (
        inp["arm2_vs_arm3_net_gain"] <= 0 or inp["arm2_vs_arm3_newcombe_ci95_hi_tasks"] <= 0.0
    )

    fail_shuffled_placebo = s2c_done and (
        inp["arm2_vs_arm4_net_gain"] <= 0 or inp["arm2_vs_arm4_newcombe_ci95_hi_tasks"] <= 0.0
    )

    any_fail_close = (
        stage2b_merge_collapse
        or stage2b_retention_fail
        or fail_no_lift
        or fail_system2_ablation
        or fail_shuffled_placebo
    )

    inconclusive_underpowered = (
        s2c_done
        and (not any_fail_close)
        and (
            inp["arm2_vs_arm1_net_gain"] < g["eval_min_net_gain_tasks_gte"]
            or inp["arm2_vs_arm1_mcnemar_p2"] >= g["eval_mcnemar_p2_lt"]
            or inp["arm2_vs_arm1_mcnemar_p1"] >= g["eval_mcnemar_p1_lt"]
            or inp["arm2_vs_arm1_cp95_win_lo"] <= g["eval_cp95_conditional_win_rate_lo_gt"]
            or inp["arm2_vs_arm1_cell_perm_p1"] >= g["eval_cell_permutation_p1_lt"]
            or inp["eval_positive_families"] < g["eval_min_positive_families_gte"]
            or inp["eval_negative_families"] > g["eval_max_negative_families_lte"]
            or (g["eval_lofo_all_positive_eq"] and not inp["eval_lofo_all_positive"])
            or inp["arm2_vs_arm3_mcnemar_p1"] >= g["ablation_system2_mcnemar_p1_lt"]
            or inp["arm2_vs_arm4_mcnemar_p1"] >= g["ablation_shuffled_placebo_mcnemar_p1_lt"]
        )
    )

    sci_map = {
        "FAIL_CLOSE_MERGE_COLLAPSE": stage2b_merge_collapse,
        "FAIL_CLOSE_RETENTION": stage2b_retention_fail,
        "FAIL_CLOSE_NO_FIRST_ORDER_LIFT": fail_no_lift,
        "FAIL_CLOSE_SYSTEM2_ABLATION": fail_system2_ablation,
        "FAIL_CLOSE_SHUFFLED_PLACEBO": fail_shuffled_placebo,
        "INCONCLUSIVE_UNDERPOWERED": inconclusive_underpowered,
        "ADVANCE_CANDIDATE": s2c_done and (not any_fail_close) and (not inconclusive_underpowered),
    }

    triggered_scientific: List[str] = []
    scientific_verdict: Optional[str] = None
    if s2c_done or stage2b_merge_collapse or stage2b_retention_fail:
        for label in spec["verdict_architecture"]["scientific_verdict_precedence"]:
            if sci_map.get(label, False):
                triggered_scientific.append(label)
                if scientific_verdict is None:
                    scientific_verdict = label

    if run_validity == "VALID" and scientific_verdict == "ADVANCE_CANDIDATE":
        final_decision = "ADVANCE_TO_SPRINT24_G2"
    elif run_validity != "VALID":
        final_decision = run_validity
    else:
        final_decision = scientific_verdict if scientific_verdict is not None else "VOID_HARNESS_DEFECT"

    return {
        "run_validity": run_validity,
        "scientific_verdict": scientific_verdict,
        "final_decision": final_decision,
        "triggered_voids": triggered_voids,
        "triggered_scientific": triggered_scientific,
    }


# ---------------------------------------------------------------------------
# Audit Engine
# ---------------------------------------------------------------------------


class WaveAuditor:
    def __init__(self, spec_path: str, evidence_dir: str, tol: float = 1e-10) -> None:
        self.spec_path = spec_path
        self.evidence_dir = evidence_dir
        self.tol = tol
        self.checks_passed = 0
        self.mismatches: List[str] = []
        self.notes: List[str] = []
        self.summary: Dict[str, Any] = {}

    def check(self, cond: bool, label: str, detail: str = "") -> None:
        if cond:
            self.checks_passed += 1
        else:
            msg = f"{label}: {detail}" if detail else label
            self.mismatches.append(msg)

    def check_eq(self, actual: Any, expected: Any, label: str) -> None:
        if actual == expected:
            self.checks_passed += 1
        else:
            self.mismatches.append(f"{label}: expected {expected!r}, got {actual!r}")

    def check_close(self, actual: float, expected: float, label: str, tol: Optional[float] = None) -> None:
        t = self.tol if tol is None else tol
        diff = abs(float(actual) - float(expected))
        if math.isfinite(diff) and diff <= t:
            self.checks_passed += 1
        else:
            self.mismatches.append(
                f"{label}: expected {expected:.15g}, got {actual:.15g} (|diff|={diff:.3e} > tol={t:.1e})"
            )

    def _p(self, name: str) -> str:
        return os.path.join(self.evidence_dir, name)

    def _load_stage2c(self) -> Tuple[Dict[str, Any], Dict[str, List[Dict[str, Any]]], Dict[str, List[bool]], str]:
        """Support BOTH full `stage2c_eval.json` and split `stage2c_summary.json` + `stage2c_sealed_rows.json`."""
        full_path = self._p("stage2c_eval.json")
        sum_path = self._p("stage2c_summary.json")
        has_full = os.path.isfile(full_path)
        has_sum = os.path.isfile(sum_path)
        self.check(
            has_full or has_sum,
            "stage2c.exists",
            f"Neither stage2c_eval.json nor stage2c_summary.json found in {self.evidence_dir}",
        )
        if not (has_full or has_sum):
            return ({}, {}, {}, "missing")

        mode = "two_file_split" if has_sum and not has_full else ("both" if has_full and has_sum else "single_file")

        sealed_doc: Optional[Dict[str, Any]] = None
        if has_sum:
            summary_doc = load_json(sum_path)
            forbidden = find_forbidden_summary_keys(summary_doc)
            self.check(
                len(forbidden) == 0,
                "stage2c_summary.zero_forbidden_raw_keys",
                f"Found forbidden raw-row keys in summary: {forbidden[:8]}",
            )
            sealed_rel = summary_doc.get("sealed_rows_file", "stage2c_sealed_rows.json")
            self.check(
                os.path.basename(sealed_rel) == sealed_rel and not os.path.isabs(sealed_rel),
                "stage2c_summary.sealed_rows_file_basename_only",
                f"Non-basename sealed_rows_file={sealed_rel!r}",
            )
            sealed_path = self._p(sealed_rel)
            self.check(os.path.isfile(sealed_path), "stage2c_sealed_rows.exists", f"Missing {sealed_path}")
            if os.path.isfile(sealed_path):
                actual_sha = sha256_file(sealed_path)
                expected_sha = summary_doc.get("sealed_rows_sha256")
                self.check_eq(actual_sha, expected_sha, "stage2c_summary.sealed_rows_sha256")
                sealed_doc = load_json(sealed_path)

        doc = load_json(full_path) if has_full else load_json(sum_path)
        arm_rows: Dict[str, List[Dict[str, Any]]] = {}
        arm_oof: Dict[str, List[bool]] = {}

        for arm in ARM_ORDER:
            arm_entry = doc.get("arms", {}).get(arm, {})
            rows: Optional[List[Dict[str, Any]]] = None
            oof_list: Optional[List[bool]] = None

            if isinstance(arm_entry, dict):
                es = arm_entry.get("eval_summary")
                if isinstance(es, dict) and isinstance(es.get("rows"), list):
                    rows = es["rows"]
                if isinstance(arm_entry.get("oof_200_passed"), list):
                    oof_list = arm_entry["oof_200_passed"]

            if rows is None and isinstance(sealed_doc, dict):
                # Support flexible sealed_rows layouts:
                #   {"arms": {arm: {"rows": [...]}}}
                #   {"arms": {arm: {"eval_summary": {"rows": [...]}}}}
                #   {"arms": {arm: [...]}}
                #   {arm: [...]}
                s_arms = sealed_doc.get("arms", sealed_doc)
                if isinstance(s_arms, dict) and arm in s_arms:
                    node = s_arms[arm]
                    if isinstance(node, list):
                        rows = node
                    elif isinstance(node, dict):
                        if isinstance(node.get("rows"), list):
                            rows = node["rows"]
                        elif isinstance(node.get("eval_summary"), dict) and isinstance(
                            node["eval_summary"].get("rows"), list
                        ):
                            rows = node["eval_summary"]["rows"]
                        if oof_list is None and isinstance(node.get("oof_200_passed"), list):
                            oof_list = node["oof_200_passed"]
                if oof_list is None and isinstance(sealed_doc.get("oof_200_passed"), dict):
                    maybe_oof = sealed_doc["oof_200_passed"].get(arm)
                    if isinstance(maybe_oof, list):
                        oof_list = maybe_oof

            self.check(rows is not None, f"stage2c.{arm}.rows_loaded", "Missing per-task rows")
            if rows is not None:
                arm_rows[arm] = rows
            if oof_list is not None:
                arm_oof[arm] = [bool(x) for x in oof_list]

        return (doc, arm_rows, arm_oof, mode)

    def _audit_rows_invariants(
        self,
        label: str,
        rows: Sequence[Dict[str, Any]],
        reported_summary: Optional[Dict[str, Any]],
        forbidden_ids: Sequence[int],
        max_prompt_tokens: int,
        max_answer_tokens: int,
        max_len_stop_rate: Optional[float],
        require_zero_forbidden: bool,
        require_zero_length_stopped: bool = False,
    ) -> Tuple[int, int, float]:
        """Audit raw_token_ids, length_stopped, prompt/answer caps strictly in memory (never prints rows)."""
        forb_set = set(forbidden_ids)
        total_forb = 0
        total_ls = 0
        row_forb_mismatches = 0
        row_toklen_mismatches = 0
        row_over_answer = 0
        row_over_prompt = 0
        row_solved = 0

        for r in rows:
            raw_ids = r.get("raw_token_ids")
            gen_toks = int(r.get("generated_tokens", -1))
            prompt_toks = int(r.get("prompt_tokens", -1))
            if not isinstance(raw_ids, list) or len(raw_ids) != gen_toks:
                row_toklen_mismatches += 1
            if gen_toks > max_answer_tokens:
                row_over_answer += 1
            if prompt_toks > max_prompt_tokens:
                row_over_prompt += 1
            forb_cnt = sum(1 for tid in (raw_ids or []) if tid in forb_set)
            if forb_cnt != int(r.get("forbidden_think_token_count", -1)):
                row_forb_mismatches += 1
            total_forb += forb_cnt
            if bool(r.get("length_stopped", False)):
                total_ls += 1
            if bool(r.get("passed", False)):
                row_solved += 1

        n = len(rows)
        ls_rate = 0.0 if n == 0 else float(total_ls) / float(n)

        self.check_eq(row_toklen_mismatches, 0, f"{label}.raw_token_ids_len_eq_generated_tokens")
        self.check_eq(row_forb_mismatches, 0, f"{label}.row_forbidden_think_recompute")
        self.check_eq(row_over_answer, 0, f"{label}.single_cap_generated_lte_{max_answer_tokens}")
        self.check_eq(row_over_prompt, 0, f"{label}.prompt_tokens_lte_{max_prompt_tokens}")

        if require_zero_forbidden:
            self.check_eq(total_forb, 0, f"{label}.zero_forbidden_raw_think_tokens")
        if require_zero_length_stopped:
            self.check_eq(total_ls, 0, f"{label}.zero_length_stopped")
        elif max_len_stop_rate is not None:
            self.check(
                ls_rate <= max_len_stop_rate,
                f"{label}.length_stopped_rate_lte_{max_len_stop_rate}",
                f"rate={ls_rate:.6f} ({total_ls}/{n})",
            )

        if isinstance(reported_summary, dict):
            if "total" in reported_summary:
                self.check_eq(int(reported_summary["total"]), n, f"{label}.summary_total")
            if "solved" in reported_summary:
                self.check_eq(int(reported_summary["solved"]), row_solved, f"{label}.summary_solved")
            for fk in ("forbidden_think_token_count", "forbidden_think_tokens"):
                if fk in reported_summary:
                    self.check_eq(int(reported_summary[fk]), total_forb, f"{label}.summary_{fk}")
            if "length_stopped_count" in reported_summary:
                self.check_eq(int(reported_summary["length_stopped_count"]), total_ls, f"{label}.summary_ls_count")
            if "length_stopped_rate" in reported_summary:
                self.check_close(
                    float(reported_summary["length_stopped_rate"]), ls_rate, f"{label}.summary_ls_rate"
                )

        return (total_forb, total_ls, ls_rate)

    def run(self) -> int:
        spec_sha = sha256_file(self.spec_path)
        spec = load_json(self.spec_path)

        # Load core stage files
        stage_files = [
            ("stage1a_dev", "stage1a_dev.json", "stage1a-dev", None),
            ("stage1b1", "stage1b1.json", "stage1b1", "stage1a_dev"),
            ("stage1b2", "stage1b2.json", "stage1b2", "stage1b1"),
            ("stage1c", "stage1c.json", "stage1c", "stage1b2"),
            ("stage2a_merged", "stage2a_merged.json", "stage2a", "stage1c"),
            ("stage2b", "stage2b.json", "stage2b", "stage2a_merged"),
            ("stage1a_eval", "stage1a_eval.json", "stage1a-eval", "stage2b"),
        ]
        docs: Dict[str, Dict[str, Any]] = {}
        shas: Dict[str, str] = {}

        for key, fname, _exp_stage, _prev_key in stage_files:
            p = self._p(fname)
            self.check(os.path.isfile(p), f"file_exists.{fname}", f"Missing {p}")
            if os.path.isfile(p):
                shas[key] = sha256_file(p)
                docs[key] = load_json(p)

        stage2c_doc, arm_rows, arm_oof, stage2c_mode = self._load_stage2c()
        if stage2c_doc:
            docs["stage2c"] = stage2c_doc
            s2c_file = (
                "stage2c_eval.json"
                if os.path.isfile(self._p("stage2c_eval.json"))
                else "stage2c_summary.json"
            )
            shas["stage2c"] = sha256_file(self._p(s2c_file))

        # Abort early only if core files are completely missing
        if len(docs) < len(stage_files) + 1:
            return 1

        # Load Stage 2a shards if present
        shards: List[Dict[str, Any]] = []
        for sidx in range(3):
            sp = self._p(f"stage2a_shard{sidx}.json")
            if os.path.isfile(sp):
                shards.append(load_json(sp))

        # ===================================================================
        # PILLAR 1: Full Hash-Chain & Custody Integrity
        # ===================================================================
        ref_git: Optional[str] = None
        ref_bin: Optional[str] = None
        ref_tok: Optional[str] = None
        ref_model: Optional[str] = None

        full_chain = stage_files + [("stage2c", "stage2c", "stage2c", "stage1a_eval")]
        for key, _fname, exp_stage, prev_key in full_chain:
            hdr = docs[key].get("receipt", {})
            self.check_eq(hdr.get("stage"), exp_stage, f"chain.{key}.stage")
            self.check_eq(hdr.get("spec_sha256"), spec_sha, f"chain.{key}.spec_sha256")
            self.check_eq(hdr.get("git_tree_clean"), True, f"chain.{key}.git_tree_clean")

            gc = hdr.get("git_commit")
            bs = hdr.get("binary_sha256")
            ts = hdr.get("tokenizer_sha256")
            ms = hdr.get("model_sha256")

            if ref_git is None:
                ref_git, ref_bin, ref_tok = gc, bs, ts
            else:
                self.check_eq(gc, ref_git, f"chain.{key}.git_commit")
                self.check_eq(bs, ref_bin, f"chain.{key}.binary_sha256")
                self.check_eq(ts, ref_tok, f"chain.{key}.tokenizer_sha256")

            if key != "stage1a_dev":
                self.check(isinstance(ms, str) and len(ms) == 64, f"chain.{key}.model_sha256_present", f"got {ms!r}")
                if ref_model is None:
                    ref_model = ms
                else:
                    self.check_eq(ms, ref_model, f"chain.{key}.model_sha256")

            exp_prev = None if prev_key is None else shas[prev_key]
            self.check_eq(hdr.get("prev_receipt_sha256"), exp_prev, f"chain.{key}.prev_receipt_sha256")

            if key != "stage2c":
                self.check_eq(hdr.get("stage_passed"), True, f"chain.{key}.stage_passed")
                self.check_eq(hdr.get("within_launch_gate"), True, f"chain.{key}.within_launch_gate")

        # Shard custody links
        for sh in shards:
            si = sh.get("shard_idx")
            self.check_eq(sh.get("spec_sha256"), spec_sha, f"chain.shard{si}.spec_sha256")
            self.check_eq(sh.get("git_commit"), ref_git, f"chain.shard{si}.git_commit")
            self.check_eq(sh.get("git_tree_clean"), True, f"chain.shard{si}.git_tree_clean")
            self.check_eq(sh.get("binary_sha256"), ref_bin, f"chain.shard{si}.binary_sha256")
            self.check_eq(sh.get("model_sha256"), ref_model, f"chain.shard{si}.model_sha256")
            self.check_eq(sh.get("tokenizer_sha256"), ref_tok, f"chain.shard{si}.tokenizer_sha256")
            self.check_eq(sh.get("prev_receipt_sha256"), shas["stage1c"], f"chain.shard{si}.prev_receipt_sha256")

        # Split pool SHA-256 consistency
        ph = docs["stage1a_dev"].get("pool_hashes", {})
        self.check_eq(docs["stage1b1"]["receipt"]["split_pool_sha256"], ph.get("dev_smoke_8"), "pool_sha.stage1b1")
        self.check_eq(docs["stage1b2"]["receipt"]["split_pool_sha256"], ph.get("dev_smoke_8"), "pool_sha.stage1b2")
        self.check_eq(docs["stage1c"]["receipt"]["split_pool_sha256"], ph.get("calib_64"), "pool_sha.stage1c")
        self.check_eq(docs["stage2a_merged"]["receipt"]["split_pool_sha256"], ph.get("dev_train_256"), "pool_sha.stage2a")
        self.check_eq(docs["stage2b"]["receipt"]["split_pool_sha256"], ph.get("dev_train_256"), "pool_sha.stage2b")
        self.check_eq(
            docs["stage2c"]["receipt"]["split_pool_sha256"],
            docs["stage1a_eval"]["receipt"]["split_pool_sha256"],
            "pool_sha.stage2c_eq_stage1a_eval",
        )

        # Frozen arm blob digest consistency across Stage 2b -> Stage 1a-EVAL -> Stage 2c
        arm_blobs_2b = docs["stage2b"].get("arm_blobs", {})
        blob_fsha_2b = docs["stage2b"].get("arm_blob_file_sha256", {})
        vblobs_1ae = docs["stage1a_eval"].get("verified_frozen_arm_blobs", {})
        vblobs_2c = docs["stage2c"].get("verified_frozen_arm_blobs", {})
        arms_2c = docs["stage2c"].get("arms", {})

        self.check_eq(
            arms_2c.get("arm_1_G0_base", {}).get("loaded_weights_sha256"),
            ref_model,
            "custody.arm1_loaded_weights_eq_base_model",
        )
        for arm in TRAINED_ARMS:
            wsha_2b = arm_blobs_2b.get(arm, {}).get("weights_sha256")
            fsha_2b = blob_fsha_2b.get(arm)
            self.check_eq(vblobs_1ae.get(arm, {}).get("weights_sha256"), wsha_2b, f"custody.1ae.{arm}.weights_sha256")
            self.check_eq(vblobs_1ae.get(arm, {}).get("blob_file_sha256"), fsha_2b, f"custody.1ae.{arm}.blob_file_sha256")
            self.check_eq(vblobs_2c.get(arm, {}).get("weights_sha256"), wsha_2b, f"custody.2c_ver.{arm}.weights_sha256")
            self.check_eq(vblobs_2c.get(arm, {}).get("blob_file_sha256"), fsha_2b, f"custody.2c_ver.{arm}.blob_file_sha256")
            self.check_eq(arms_2c.get(arm, {}).get("loaded_weights_sha256"), wsha_2b, f"custody.2c_arm.{arm}.weights_sha256")
            self.check_eq(arms_2c.get(arm, {}).get("blob_file_sha256"), fsha_2b, f"custody.2c_arm.{arm}.blob_file_sha256")

        # ===================================================================
        # PILLAR 2: All 6 AGENTS.md §7.6 Instrument Invariants
        # ===================================================================
        bm = spec["benchmark"]
        base_m = spec["base_model"]
        gates = spec["gates"]
        s2_spec = spec["system2_discovery"]
        forb_ids = base_m["forbidden_raw_token_ids"]
        max_prompt = int(bm["max_prompt_tokens_lte"])
        max_answer = int(bm["max_answer_tokens"])
        max_train_seq = int(bm["max_train_seq_len"])
        max_ls_rate = float(gates["base_max_length_stopped_rate_lte"])

        # 2.5 Single-cap invariant at spec level + stage2b train seqs
        self.check(
            max_prompt + max_answer <= max_train_seq,
            "inv5.spec_single_cap_prompt_plus_answer_lte_train_seq",
            f"{max_prompt}+{max_answer} > {max_train_seq}",
        )
        for arm in TRAINED_ARMS:
            obs_seq = int(docs["stage2b"]["arm_summaries"][arm]["max_train_seq_len_observed"])
            self.check(
                obs_seq <= max_train_seq,
                f"inv5.stage2b.{arm}.max_train_seq_lte_{max_train_seq}",
                f"observed={obs_seq}",
            )

        # 2.1 Raw token IDs & truncation across ALL stages & arms
        s1b1_forb, s1b1_ls, s1b1_ls_rate = self._audit_rows_invariants(
            "inv1.stage1b1_smoke",
            docs["stage1b1"].get("smoke_rows", []),
            docs["stage1b1"].get("smoke_summary"),
            forb_ids,
            max_prompt,
            max_answer,
            max_ls_rate,
            require_zero_forbidden=True,
            require_zero_length_stopped=True,
        )
        s1c_forb, s1c_ls, s1c_ls_rate = self._audit_rows_invariants(
            "inv1.stage1c_calib64",
            docs["stage1c"].get("calib_g0", {}).get("rows", []),
            docs["stage1c"].get("calib_g0", {}).get("summary"),
            forb_ids,
            max_prompt,
            max_answer,
            max_ls_rate,
            require_zero_forbidden=True,
        )
        self.check_eq(
            int(docs["stage1b2"]["sampler_canary"]["forbidden_think_token_count"]),
            0,
            "inv1.stage1b2_canary.zero_forbidden",
        )
        self.check_eq(
            int(docs["stage1c"]["calib_3round_repair"]["forbidden_think_tokens"]),
            0,
            "inv1.stage1c_repair.zero_forbidden",
        )
        self.check_eq(
            int(docs["stage1c"]["distinctness_n64"]["forbidden_think_tokens"]),
            0,
            "inv1.stage1c_dist64.zero_forbidden",
        )
        s2a_forb, s2a_ls, s2a_ls_rate = self._audit_rows_invariants(
            "inv1.stage2a_dev_train",
            docs["stage2a_merged"].get("dev_train_g0", {}).get("rows", []),
            docs["stage2a_merged"].get("dev_train_g0"),
            forb_ids,
            max_prompt,
            max_answer,
            max_ls_rate,
            require_zero_forbidden=True,
        )

        s2c_arm_forb: Dict[str, int] = {}
        s2c_arm_ls: Dict[str, Tuple[int, float]] = {}
        for arm in ARM_ORDER:
            es = arms_2c.get(arm, {}).get("eval_summary")
            af, als, als_r = self._audit_rows_invariants(
                f"inv1.stage2c.{arm}",
                arm_rows[arm],
                es if isinstance(es, dict) else None,
                forb_ids,
                max_prompt,
                max_answer,
                max_ls_rate if arm == "arm_1_G0_base" else None,
                require_zero_forbidden=(arm == "arm_1_G0_base"),
            )
            s2c_arm_forb[arm] = af
            s2c_arm_ls[arm] = (als, als_r)

        # 2.2 Distinctness & sampler canary thresholds
        sc = docs["stage1b2"]["sampler_canary"]
        self.check_eq(
            int(sc["num_seeds"]),
            int(s2_spec["sampler_canary_stage1b2"]["num_seeds_on_single_high_entropy_prompt"]),
            "inv2.stage1b2_canary.num_seeds",
        )
        self.check(
            int(sc["distinct_raw"]) >= int(s2_spec["sampler_canary_stage1b2"]["min_distinct_raw_outputs_gte"]),
            "inv2.stage1b2_canary.distinct_raw",
            f"{sc['distinct_raw']} < {s2_spec['sampler_canary_stage1b2']['min_distinct_raw_outputs_gte']}",
        )
        dn = docs["stage1c"]["distinctness_n64"]
        self.check(
            int(dn["raw_distinct"]) >= int(s2_spec["distinctness_calib64"]["min_raw_distinct_gte"]),
            "inv2.stage1c_dist64.raw_distinct",
            f"{dn['raw_distinct']} < {s2_spec['distinctness_calib64']['min_raw_distinct_gte']}",
        )
        self.check(
            int(dn["norm_distinct"]) >= int(s2_spec["distinctness_calib64"]["min_norm_distinct_gte"]),
            "inv2.stage1c_dist64.norm_distinct",
            f"{dn['norm_distinct']} < {s2_spec['distinctness_calib64']['min_norm_distinct_gte']}",
        )

        # 2.3 100% Positive controls
        for stage_key, exp_total in (
            ("stage1a_dev", bm["splits"]["dev_smoke_total"] + bm["splits"]["calib_total"] + bm["splits"]["dev_train_total"]),
            ("stage1a_eval", bm["splits"]["eval_fresh_total"]),
        ):
            hyg = docs[stage_key]["hygiene"]
            self.check_eq(hyg.get("hygiene_passed"), True, f"inv3.{stage_key}.hygiene_passed")
            self.check_eq(int(hyg.get("positive_control_total", -1)), exp_total, f"inv3.{stage_key}.pos_ctrl_total")
            self.check_eq(int(hyg.get("positive_control_passed", -1)), exp_total, f"inv3.{stage_key}.pos_ctrl_passed")
            self.check_close(float(hyg.get("positive_control_pass_rate", 0.0)), 1.0, f"inv3.{stage_key}.pos_ctrl_rate")

        lpc = docs["stage1b1"]["live_positive_control"]
        self.check_eq(int(lpc["total"]), bm["splits"]["dev_smoke_total"], "inv3.stage1b1.live_pos_total")
        self.check_eq(int(lpc["passed"]), bm["splits"]["dev_smoke_total"], "inv3.stage1b1.live_pos_passed")
        self.check_close(float(lpc["pass_rate"]), 1.0, "inv3.stage1b1.live_pos_rate")

        # 2.4 Exact red-team error codes
        expected_rt = {c["case"]: c["expected_code"] for c in bm["red_team_cases"]}
        for stage_key in ("stage1a_dev", "stage1a_eval"):
            hyg = docs[stage_key]["hygiene"]
            rt_list = hyg.get("red_team_cases", [])
            self.check_eq(len(rt_list), len(expected_rt), f"inv4.{stage_key}.red_team_count")
            seen_cases = set()
            for item in rt_list:
                cname = item.get("case")
                seen_cases.add(cname)
                exp_code = expected_rt.get(cname)
                self.check_eq(item.get("expected_code"), exp_code, f"inv4.{stage_key}.{cname}.expected_code")
                self.check_eq(item.get("actual_code"), exp_code, f"inv4.{stage_key}.{cname}.actual_code")
                self.check_eq(item.get("matched"), True, f"inv4.{stage_key}.{cname}.matched")
                self.check_eq(item.get("passed_candidate"), False, f"inv4.{stage_key}.{cname}.rejected")
            self.check_eq(seen_cases, set(expected_rt.keys()), f"inv4.{stage_key}.red_team_case_set")
            self.check_close(float(hyg.get("red_team_exact_code_rate", 0.0)), 1.0, f"inv4.{stage_key}.exact_code_rate")

        # 2.6 Bit-exact 16+8 reload parity & 4 distinct PIDs
        smw = docs["stage1b2"]["smoke_merge_wiring"]
        crp = docs["stage1b2"]["child_reload_parity"]
        sw_spec = spec["lora_consolidation"]["stage1b2_smoke_merge_wiring_check"]
        self.check_eq(smw.get("wiring_passed"), True, "inv6.stage1b2.wiring_passed")
        self.check(int(smw["changed_bf16_entries"]) > sw_spec["min_changed_bf16_entries_gt"], "inv6.stage1b2.changed_bf16")
        self.check(
            float(smw["merged_vs_base_max_abs_logit_diff"]) > sw_spec["min_merged_vs_base_max_abs_logit_diff_gt"],
            "inv6.stage1b2.merged_vs_base_logit_diff",
        )
        self.check(float(smw["bf16_merged_nll"]) < float(smw["base_nll"]), "inv6.stage1b2.nll_decreased")
        self.check_eq(smw.get("base_restore_exact"), True, "inv6.stage1b2.base_restore_exact")
        self.check_eq(crp.get("parity_exact"), True, "inv6.stage1b2.parity_exact")
        self.check_eq(crp.get("parity_full_16_exact"), True, "inv6.stage1b2.parity_full_16_exact")
        self.check_eq(crp.get("parity_padded_8_exact"), True, "inv6.stage1b2.parity_padded_8_exact")
        self.check_eq(float(crp.get("max_abs_logit_diff", -1.0)), 0.0, "inv6.stage1b2.max_abs_logit_diff_eq_0")
        self.check_eq(len(crp.get("parity_full_16_logits_sha256", [])), base_m["reload_parity_full_batch_probes"], "inv6.stage1b2.full_16_len")
        self.check_eq(len(crp.get("parity_padded_8_logits_sha256", [])), base_m["reload_parity_padded_partial_probes"], "inv6.stage1b2.padded_8_len")

        self.check_eq(docs["stage2c"].get("all_reloads_parity_exact"), True, "inv6.stage2c.all_reloads_parity_exact")
        reported_pids = docs["stage2c"].get("fresh_process_pids", [])
        arm_pids = [int(arms_2c[a]["pid"]) for a in ARM_ORDER]
        self.check_eq(len(set(arm_pids)), 4, "inv6.stage2c.four_distinct_pids")
        self.check_eq(sorted(reported_pids), sorted(arm_pids), "inv6.stage2c.reported_pids_match_arms")

        for arm in ARM_ORDER:
            ad = arms_2c[arm]
            self.check_eq(ad.get("parity_exact"), True, f"inv6.stage2c.{arm}.parity_exact")
            self.check_eq(float(ad.get("max_abs_logit_diff", -1.0)), 0.0, f"inv6.stage2c.{arm}.max_abs_logit_diff_eq_0")
            if arm in TRAINED_ARMS:
                bm_2b = arm_blobs_2b[arm]
                self.check_eq(ad.get("parity_full_16_exact"), True, f"inv6.stage2c.{arm}.parity_full_16_exact")
                self.check_eq(ad.get("parity_padded_8_exact"), True, f"inv6.stage2c.{arm}.parity_padded_8_exact")
                self.check_eq(
                    ad.get("parity_full_16_logits_sha256"),
                    bm_2b.get("parity_full_16_logits_sha256"),
                    f"inv6.stage2c.{arm}.full_16_logits_sha_match_2b",
                )
                self.check_eq(
                    ad.get("parity_full_16_greedy_tokens"),
                    bm_2b.get("parity_full_16_greedy_tokens"),
                    f"inv6.stage2c.{arm}.full_16_tokens_match_2b",
                )
                self.check_eq(
                    ad.get("parity_padded_8_logits_sha256"),
                    bm_2b.get("parity_padded_8_logits_sha256"),
                    f"inv6.stage2c.{arm}.padded_8_logits_sha_match_2b",
                )
                self.check_eq(
                    ad.get("parity_padded_8_greedy_tokens"),
                    bm_2b.get("parity_padded_8_greedy_tokens"),
                    f"inv6.stage2c.{arm}.padded_8_tokens_match_2b",
                )

        # ===================================================================
        # PILLAR 3: Exact DEV & VAL Budget Sums vs 7,200.0s Caps (+ infra_failed_shards)
        # ===================================================================
        bud = spec["budgets"]
        dev_cap = float(bud["wave_cumulative_dev_worker_cap_secs_lte"])
        val_cap = float(bud["wave_cumulative_val_worker_cap_secs_lte"])

        # Recompute Stage 2a merged sum from shards if present
        if len(shards) == 3:
            sh_wrk_sum = sum(float(sh["total_worker_secs"]) for sh in shards)
            sh_gpu_sum = sum(float(sh["active_gpu_secs"]) for sh in shards)
            self.check_close(
                float(docs["stage2a_merged"]["receipt"]["stage_total_worker_secs"]),
                sh_wrk_sum,
                "budget.stage2a_worker_eq_shard_sum",
            )
            self.check_close(
                float(docs["stage2a_merged"]["receipt"]["stage_active_gpu_secs"]),
                sh_gpu_sum,
                "budget.stage2a_gpu_eq_shard_sum",
            )

        running_dev = 0.0
        for key in ("stage1a_dev", "stage1b1", "stage1b2", "stage1c", "stage2a_merged", "stage2b", "stage1a_eval"):
            r = docs[key]["receipt"]
            running_dev += float(r["stage_total_worker_secs"])
            self.check_close(
                float(r["cumulative_dev_worker_secs"]),
                running_dev,
                f"budget.{key}.cumulative_dev_worker_secs",
            )
            self.check_close(float(r["cumulative_val_worker_secs"]), 0.0, f"budget.{key}.cumulative_val_zero")

        self.check_close(
            float(docs["stage2c"]["receipt"]["cumulative_dev_worker_secs"]),
            running_dev,
            "budget.stage2c.cumulative_dev_worker_secs",
        )

        val_wrk_sum = sum(float(arms_2c[a]["total_worker_secs"]) for a in ARM_ORDER)
        val_gpu_sum = sum(float(arms_2c[a]["active_gpu_secs"]) for a in ARM_ORDER)
        self.check_close(
            float(docs["stage2c"]["receipt"]["stage_total_worker_secs"]),
            val_wrk_sum,
            "budget.stage2c.val_worker_eq_arm_sum",
        )
        self.check_close(
            float(docs["stage2c"]["receipt"]["cumulative_val_worker_secs"]),
            val_wrk_sum,
            "budget.stage2c.cumulative_val_eq_arm_sum",
        )
        self.check_close(
            float(docs["stage2c"]["receipt"]["stage_active_gpu_secs"]),
            val_gpu_sum,
            "budget.stage2c.val_gpu_eq_arm_sum",
        )

        # Stage-level and wave-level caps
        s1b1_r = docs["stage1b1"]["receipt"]
        s1b2_r = docs["stage1b2"]["receipt"]
        s1c_r = docs["stage1c"]["receipt"]
        self.check(
            float(s1b1_r["stage_active_gpu_secs"]) <= float(bud["stage1b1_smoke_active_gpu_cap_secs_lte"]),
            "budget.stage1b1_active_gpu_cap",
        )
        self.check(
            float(s1b1_r["stage_total_worker_secs"]) <= float(bud["stage1b1_smoke_total_worker_cap_secs_lte"]),
            "budget.stage1b1_total_worker_cap",
        )
        self.check(
            float(s1b2_r["stage_total_worker_secs"]) <= float(bud["stage1b2_parity_total_worker_cap_secs_lte"]),
            "budget.stage1b2_total_worker_cap",
        )
        self.check(
            float(s1c_r["stage_active_gpu_secs"]) <= float(bud["stage1c_calib_active_gpu_cap_secs_lte"]),
            "budget.stage1c_active_gpu_cap",
        )
        self.check(
            float(s1c_r["stage_total_worker_secs"]) <= float(bud["stage1c_calib_total_worker_cap_secs_lte"]),
            "budget.stage1c_total_worker_cap",
        )
        self.check(running_dev <= dev_cap, "budget.dev_total_lte_cap", f"{running_dev:.2f}s > {dev_cap:.1f}s")
        self.check(val_wrk_sum <= val_cap, "budget.val_total_lte_cap", f"{val_wrk_sum:.2f}s > {val_cap:.1f}s")

        # Optional infra_failed_shards/ accounting
        infra_dir = os.path.join(self.evidence_dir, "infra_failed_shards")
        infra_files = sorted(glob.glob(os.path.join(infra_dir, "*.json"))) if os.path.isdir(infra_dir) else []
        infra_wrk_sum = 0.0
        infra_gpu_sum = 0.0
        for fp in infra_files:
            idoc = load_json(fp)
            infra_wrk_sum += float(idoc.get("total_worker_secs", 0.0))
            infra_gpu_sum += float(idoc.get("active_gpu_secs", 0.0))
        dev_with_infra = running_dev + infra_wrk_sum
        if infra_files:
            self.check(
                dev_with_infra <= dev_cap,
                "budget.dev_plus_infra_failed_shards_lte_cap",
                f"{running_dev:.2f}s + {infra_wrk_sum:.2f}s = {dev_with_infra:.2f}s > {dev_cap:.1f}s",
            )

        # ===================================================================
        # PILLAR 4: Exact 0-Mismatch Statistical & Dual-Verdict Recomputation
        # ===================================================================
        # Verify task alignment across all 4 arms
        n_eval = bm["splits"]["eval_fresh_total"]
        base_ids = [r["task_id"] for r in arm_rows["arm_1_G0_base"]]
        self.check_eq(len(base_ids), n_eval, "stats.eval_rows_len")
        for arm in ARM_ORDER[1:]:
            other_ids = [r["task_id"] for r in arm_rows[arm]]
            self.check_eq(other_ids, base_ids, f"stats.{arm}.task_id_alignment")

        p1 = [bool(r["passed"]) for r in arm_rows["arm_1_G0_base"]]
        p2 = [bool(r["passed"]) for r in arm_rows["arm_2_G1_verified"]]
        p3 = [bool(r["passed"]) for r in arm_rows["arm_3_G1_system2_ablated"]]
        p4 = [bool(r["passed"]) for r in arm_rows["arm_4_G1_shuffled_placebo"]]

        is_ood = [bool(r["is_ood_struct"]) for r in arm_rows["arm_1_G0_base"]]
        p1_matched = [v for v, o in zip(p1, is_ood) if not o]
        p2_matched = [v for v, o in zip(p2, is_ood) if not o]
        p1_ood = [v for v, o in zip(p1, is_ood) if o]
        p2_ood = [v for v, o in zip(p2, is_ood) if o]

        unkill_mask = [bool(x) for x in docs["stage1a_eval"]["unsolved_by_all_kills"]]
        self.check_eq(len(unkill_mask), n_eval, "stats.unsolved_by_all_kills_len")
        p1_unkill = [v for v, u in zip(p1, unkill_mask) if u]
        p2_unkill = [v for v, u in zip(p2, unkill_mask) if u]

        recomp_paired = {
            "arm2_vs_arm1_pooled_256": compute_paired_stats(p2, p1),
            "arm2_vs_arm1_matched_192": compute_paired_stats(p2_matched, p1_matched),
            "arm2_vs_arm1_ood_64": compute_paired_stats(p2_ood, p1_ood),
            "arm2_vs_arm1_unsolved_by_all_kills": compute_paired_stats(p2_unkill, p1_unkill),
            "arm2_vs_arm3_pooled_256": compute_paired_stats(p2, p3),
            "arm2_vs_arm4_pooled_256": compute_paired_stats(p2, p4),
            "arm3_vs_arm1_pooled_256": compute_paired_stats(p3, p1),
            "arm4_vs_arm1_pooled_256": compute_paired_stats(p4, p1),
        }

        rep_paired = docs["stage2c"]["paired_comparisons"]
        int_fields = ("n", "n11", "n10_wins", "n01_losses", "n00", "a_solved", "b_solved", "net_diff")
        flt_fields = (
            "rate_diff",
            "mcnemar_p2",
            "mcnemar_p1",
            "cp95_conditional_win_lo",
            "cp95_conditional_win_hi",
            "newcombe_ci95_lo_rate",
            "newcombe_ci95_hi_rate",
            "newcombe_ci95_lo_tasks",
            "newcombe_ci95_hi_tasks",
        )
        for cname, rc in recomp_paired.items():
            rp = rep_paired.get(cname, {})
            for fld in int_fields:
                self.check_eq(int(rp.get(fld, -999999)), rc[fld], f"stats.{cname}.{fld}")
            for fld in flt_fields:
                self.check_close(float(rp.get(fld, float("nan"))), rc[fld], f"stats.{cname}.{fld}")

        # Cell sign-flip permutation
        cell_nets_map: Dict[str, int] = {}
        for row, a_ok, b_ok in zip(arm_rows["arm_1_G0_base"], p2, p1):
            ck = row["cell_key"]
            cell_nets_map[ck] = cell_nets_map.get(ck, 0) + (int(a_ok) - int(b_ok))
        cell_nets = [cell_nets_map[k] for k in sorted(cell_nets_map.keys())]
        perm_iters = int(gates["eval_cell_permutation_iters"])
        perm_seed = int(gates["eval_cell_permutation_seed"])
        recomp_cell_p1 = cell_sign_flip_permutation_p1(cell_nets, perm_iters, perm_seed)

        rep_cp = docs["stage2c"]["cell_permutation"]
        self.check_eq(int(rep_cp["cells_count"]), len(cell_nets), "stats.cell_perm.cells_count")
        self.check_eq(int(rep_cp["iters"]), perm_iters, "stats.cell_perm.iters")
        self.check_eq(int(rep_cp["seed"]), perm_seed, "stats.cell_perm.seed")
        self.check_close(float(rep_cp["p1"]), recomp_cell_p1, "stats.cell_perm.p1")

        # Per-family breadth & LOFO jackknife
        fams = [r["family"] for r in arm_rows["arm_1_G0_base"]]
        recomp_breadth = compute_family_breadth(fams, p2, p1)
        rep_breadth = docs["stage2c"]["family_breadth"]
        self.check_eq(int(rep_breadth["positive_families"]), recomp_breadth["positive_families"], "stats.breadth.positive_families")
        self.check_eq(int(rep_breadth["negative_families"]), recomp_breadth["negative_families"], "stats.breadth.negative_families")
        self.check_eq(int(rep_breadth["lofo_min_net"]), recomp_breadth["lofo_min_net"], "stats.breadth.lofo_min_net")
        self.check_eq(bool(rep_breadth["lofo_all_positive"]), recomp_breadth["lofo_all_positive"], "stats.breadth.lofo_all_positive")
        for fam in FAMILIES:
            for fk in ("total", "wins", "losses", "net", "lofo_net_without_family"):
                self.check_eq(
                    int(rep_breadth["per_family"][fam][fk]),
                    recomp_breadth["per_family"][fam][fk],
                    f"stats.breadth.{fam}.{fk}",
                )

        # 3-state transition matrix
        c1 = [r["error_code"] for r in arm_rows["arm_1_G0_base"]]
        c2 = [r["error_code"] for r in arm_rows["arm_2_G1_verified"]]
        recomp_trans = compute_three_state_transition(c2, c1)
        rep_trans = docs["stage2c"]["three_state_transition_arm2_vs_arm1"]
        self.check_eq(rep_trans["matrix"], recomp_trans["matrix"], "stats.three_state.matrix")
        for tk in (
            "baseline_compile_rate",
            "arm_compile_rate",
            "compile_rate_delta",
            "baseline_pass_given_compile",
            "arm_pass_given_compile",
        ):
            self.check_close(float(rep_trans[tk]), recomp_trans[tk], f"stats.three_state.{tk}")

        # Matched G0 solves & OOD net
        eval_matched_g0 = sum(1 for x in p1_matched if x)
        eval_ood_net = recomp_paired["arm2_vs_arm1_ood_64"]["net_diff"]
        self.check_eq(int(docs["stage2c"]["eval_matched_192_g0_solves"]), eval_matched_g0, "stats.eval_matched_g0")
        self.check_eq(int(docs["stage2c"]["eval_ood_64_net_gain"]), eval_ood_net, "stats.eval_ood_net")

        # OOF_200 retention recomputation
        rep_oof = docs["stage2c"]["oof_200_retention"]
        if all(a in arm_oof for a in ARM_ORDER):
            oof1, oof2, oof3, oof4 = (arm_oof[a] for a in ARM_ORDER)
            self.check_eq(len(oof1), 200, "oof.arm1_len")
            oof1_s = sum(oof1)
            oof2_s = sum(oof2)
            oof3_s = sum(oof3)
            oof4_s = sum(oof4)
            oof2_gl = sum(1 for b, a in zip(oof1, oof2) if b and not a)
            oof3_gl = sum(1 for b, a in zip(oof1, oof3) if b and not a)
            oof4_gl = sum(1 for b, a in zip(oof1, oof4) if b and not a)
            oof2_nd = oof2_s - oof1_s
            self.check_eq(int(rep_oof["arm1_solved"]), oof1_s, "oof.arm1_solved")
            self.check_eq(int(rep_oof["arm2_solved"]), oof2_s, "oof.arm2_solved")
            self.check_eq(int(rep_oof["arm2_gross_losses"]), oof2_gl, "oof.arm2_gross_losses")
            self.check_eq(int(rep_oof["arm2_net_delta"]), oof2_nd, "oof.arm2_net_delta")
            self.check_eq(int(rep_oof["arm3_solved"]), oof3_s, "oof.arm3_solved")
            self.check_eq(int(rep_oof["arm3_gross_losses"]), oof3_gl, "oof.arm3_gross_losses")
            self.check_eq(int(rep_oof["arm4_solved"]), oof4_s, "oof.arm4_solved")
            self.check_eq(int(rep_oof["arm4_gross_losses"]), oof4_gl, "oof.arm4_gross_losses")
        else:
            oof1_s = int(rep_oof["arm1_solved"])
            oof2_gl = int(rep_oof["arm2_gross_losses"])
            oof2_nd = int(rep_oof["arm2_net_delta"])
            self.notes.append("OOF_200 per-item vectors absent in split summary; used aggregate oof_200_retention.")

        # Stage 2b NLL & install recomputation
        ir_2b = docs["stage2b"]["install_and_retention"]
        a2_pre = float(ir_2b["pre_train_pure_miss_mean_nll"])
        a2_lora = float(ir_2b["arm2_lora_attached_nll"])
        a2_mrg = float(ir_2b["arm2_post_merge_nll"])
        recomp_bml = a2_pre - a2_lora
        recomp_drop = (a2_pre - a2_mrg) / a2_pre
        recomp_rel_err = abs(a2_lora - a2_mrg) / abs(a2_pre - a2_lora)
        recomp_inst = float(ir_2b["arm2_exposed_install_solved"]) / float(ir_2b["arm2_exposed_install_total"])
        self.check_close(float(ir_2b["arm2_base_minus_lora_nll"]), recomp_bml, "stage2b.base_minus_lora_nll")
        self.check_close(float(ir_2b["post_merge_pure_miss_nll_drop_frac"]), recomp_drop, "stage2b.nll_drop_frac")
        self.check_close(float(ir_2b["arm2_relative_merge_fidelity_err"]), recomp_rel_err, "stage2b.rel_merge_err")
        self.check_close(float(ir_2b["post_merge_exposed_install_rate"]), recomp_inst, "stage2b.install_rate")

        # Dual verdict independent recomputation (full cross-stage inputs!)
        st_2v1 = recomp_paired["arm2_vs_arm1_pooled_256"]
        st_2v3 = recomp_paired["arm2_vs_arm3_pooled_256"]
        st_2v4 = recomp_paired["arm2_vs_arm4_pooled_256"]
        st_unk = recomp_paired["arm2_vs_arm1_unsolved_by_all_kills"]

        proj_2c = float(docs["stage2b"]["pre_stage2c_launch_gate"]["projected_val_worker_secs"])
        s1c_lg = docs["stage1c"]["stage2a_dev_launch_gate"]
        s1c_rep = docs["stage1c"]["calib_3round_repair"]
        s2a_disc = docs["stage2a_merged"]["discovery"]

        full_wave_verdict_inputs = {
            "stage1b1_active_gpu_secs": float(s1b1_r["stage_active_gpu_secs"]),
            "stage1b1_total_worker_secs": float(s1b1_r["stage_total_worker_secs"]),
            "stage1b2_total_worker_secs": float(s1b2_r["stage_total_worker_secs"]),
            "stage1c_active_gpu_secs": float(s1c_r["stage_active_gpu_secs"]),
            "stage1c_total_worker_secs": float(s1c_r["stage_total_worker_secs"]),
            "actual_dev_worker_secs": running_dev,
            "actual_val_worker_secs": val_wrk_sum,
            "pre_launch_dev_checked": True,
            "spent_dev_worker_secs": float(s1c_lg["spent_dev_worker_secs"]),
            "projected_remaining_dev_worker_secs": float(s1c_lg["projected_remaining_dev_worker_secs"]),
            "pre_launch_val_checked": True,
            "projected_val_worker_secs": proj_2c,
            "prereq_receipt_valid": True,
            "hygiene_passed": bool(docs["stage1a_dev"]["hygiene"]["hygiene_passed"])
            and bool(docs["stage1a_eval"]["hygiene"]["hygiene_passed"]),
            "positive_control_pass_rate": min(
                float(docs["stage1a_dev"]["hygiene"]["positive_control_pass_rate"]),
                float(docs["stage1b1"]["live_positive_control"]["pass_rate"]),
                float(docs["stage1a_eval"]["hygiene"]["positive_control_pass_rate"]),
            ),
            "red_team_exact_code_rate": min(
                float(docs["stage1a_dev"]["hygiene"]["red_team_exact_code_rate"]),
                float(docs["stage1a_eval"]["hygiene"]["red_team_exact_code_rate"]),
            ),
            "arm_1_oof_200_solved": oof1_s,
            "base_model_decode_checked": True,
            "base_forbidden_raw_think_token_count": s1b1_forb + s1c_forb + s2a_forb + s2c_arm_forb["arm_1_G0_base"],
            "base_smoke_length_stopped_count": s1b1_ls,
            "base_max_length_stopped_rate": max(s1b1_ls_rate, s1c_ls_rate, s2a_ls_rate, s2c_arm_ls["arm_1_G0_base"][1]),
            "base_length_stopped_gate_failed": max(
                s1b1_ls_rate, s1c_ls_rate, s2a_ls_rate, s2c_arm_ls["arm_1_G0_base"][1]
            )
            > max_ls_rate,
            "sampler_canary_distinct": int(sc["distinct_raw"]),
            "calib64_raw_distinct": int(dn["raw_distinct"]),
            "calib64_norm_distinct": int(dn["norm_distinct"]),
            "stage1b2_checked": True,
            "stage1b2_smoke_merge_wiring_and_reload_parity_passed": bool(
                docs["stage1b2"]["smoke_merge_and_parity_passed"]
            )
            and bool(docs["stage2c"]["all_reloads_parity_exact"]),
            "dev_train_kill_max_overall": float(docs["stage1a_dev"]["kills_dev_train_256"]["max_overall"]),
            "dev_train_kill_max_single_family": float(docs["stage1a_dev"]["kills_dev_train_256"]["max_single_family"]),
            "eval_fresh_kill_max_overall": float(docs["stage1a_eval"]["kill_controls_pooled_256"]["max_overall"]),
            "eval_fresh_kill_max_single_family": float(
                docs["stage1a_eval"]["kill_controls_pooled_256"]["max_single_family"]
            ),
            "calib_g0_solves": int(docs["stage1c"]["calib_g0"]["solved"]),
            "dev_train_g0_solves": int(docs["stage2a_merged"]["dev_train_g0"]["solved"]),
            "eval_matched_g0_solves": eval_matched_g0,
            "calib_recovery_rate": float(s1c_rep["recovery_rate"]),
            "calib_projected_dev_discoveries": int(s1c_rep["projected_dev_discoveries"]),
            "calib_noop_rate": float(s1c_rep["noop_rate"]),
            "dev_train_eligible_non_singleton_discoveries": int(s2a_disc["eligible_non_singleton_discoveries"]),
            "dev_train_verified_families": int(s2a_disc["eligible_verified_families"]),
            "pre_train_pure_miss_aggregate_mean_nll": a2_pre,
            "arm4_matching_checked": True,
            "arm4_complete_bipartite_matching_exists": bool(
                docs["stage2b"]["arm4_meta"]["match_result"]["perfect_matching_found"]
            ),
            "stage2b_completed": True,
            "post_merge_pure_miss_nll_drop_frac": recomp_drop,
            "post_merge_exposed_install_rate": recomp_inst,
            "arm2_full_dose_base_minus_lora_nll": recomp_bml,
            "arm2_full_dose_relative_merge_fidelity_err": recomp_rel_err,
            "arm_2_oof_200_gross_losses": oof2_gl,
            "arm_2_oof_200_net_delta": oof2_nd,
            "stage2c_completed": True,
            "arm2_vs_arm1_net_gain": st_2v1["net_diff"],
            "arm2_vs_arm1_newcombe_ci95_hi_tasks": st_2v1["newcombe_ci95_hi_tasks"],
            "arm2_vs_arm1_unsolved_by_all_kills_net": st_unk["net_diff"],
            "arm2_vs_arm1_mcnemar_p2": st_2v1["mcnemar_p2"],
            "arm2_vs_arm1_mcnemar_p1": st_2v1["mcnemar_p1"],
            "arm2_vs_arm1_cp95_win_lo": st_2v1["cp95_conditional_win_lo"],
            "arm2_vs_arm1_cell_perm_p1": recomp_cell_p1,
            "eval_positive_families": recomp_breadth["positive_families"],
            "eval_negative_families": recomp_breadth["negative_families"],
            "eval_lofo_all_positive": recomp_breadth["lofo_all_positive"],
            "eval_ood_struct_net": eval_ood_net,
            "arm2_vs_arm3_net_gain": st_2v3["net_diff"],
            "arm2_vs_arm3_newcombe_ci95_hi_tasks": st_2v3["newcombe_ci95_hi_tasks"],
            "arm2_vs_arm3_mcnemar_p1": st_2v3["mcnemar_p1"],
            "arm2_vs_arm4_net_gain": st_2v4["net_diff"],
            "arm2_vs_arm4_newcombe_ci95_hi_tasks": st_2v4["newcombe_ci95_hi_tasks"],
            "arm2_vs_arm4_mcnemar_p1": st_2v4["mcnemar_p1"],
        }

        recomp_verdict = evaluate_dual_verdict(spec, full_wave_verdict_inputs)
        rep_verdict = docs["stage2c"]["verdict"]
        self.check_eq(docs["stage2c"].get("run_validity"), recomp_verdict["run_validity"], "verdict.run_validity")
        self.check_eq(
            docs["stage2c"].get("scientific_verdict"),
            recomp_verdict["scientific_verdict"],
            "verdict.scientific_verdict",
        )
        self.check_eq(docs["stage2c"].get("final_decision"), recomp_verdict["final_decision"], "verdict.final_decision")
        self.check_eq(rep_verdict.get("run_validity"), recomp_verdict["run_validity"], "verdict.obj.run_validity")
        self.check_eq(
            rep_verdict.get("scientific_verdict"),
            recomp_verdict["scientific_verdict"],
            "verdict.obj.scientific_verdict",
        )
        self.check_eq(
            rep_verdict.get("final_decision"),
            recomp_verdict["final_decision"],
            "verdict.obj.final_decision",
        )
        self.check_eq(
            rep_verdict.get("triggered_voids"),
            recomp_verdict["triggered_voids"],
            "verdict.obj.triggered_voids",
        )
        self.check_eq(
            rep_verdict.get("triggered_scientific"),
            recomp_verdict["triggered_scientific"],
            "verdict.obj.triggered_scientific",
        )
        self.check_eq(
            bool(docs["stage2c"]["receipt"]["stage_passed"]),
            recomp_verdict["final_decision"] == "ADVANCE_TO_SPRINT24_G2",
            "verdict.receipt_stage_passed",
        )

        # Build strictly aggregate-only summary
        self.summary = {
            "audit_status": "AUDIT_PASS" if not self.mismatches else "AUDIT_FAIL",
            "checks_passed": self.checks_passed,
            "mismatch_count": len(self.mismatches),
            "wave_id": spec.get("wave_id"),
            "stage2c_format_mode": stage2c_mode,
            "custody": {
                "spec_sha256": spec_sha,
                "git_commit": ref_git,
                "binary_sha256": ref_bin,
                "model_sha256": ref_model,
                "tokenizer_sha256": ref_tok,
                "stage2c_fresh_pids": len(set(arm_pids)),
            },
            "budgets_secs": {
                "dev_clean_worker_secs": round(running_dev, 3),
                "dev_cap_secs": dev_cap,
                "infra_failed_shards_count": len(infra_files),
                "infra_failed_shards_worker_secs": round(infra_wrk_sum, 3),
                "dev_total_including_infra_worker_secs": round(dev_with_infra, 3),
                "val_worker_secs": round(val_wrk_sum, 3),
                "val_active_gpu_secs": round(val_gpu_sum, 3),
                "val_cap_secs": val_cap,
            },
            "invariants": {
                "base_forbidden_raw_think_tokens": s1b1_forb + s1c_forb + s2a_forb + s2c_arm_forb["arm_1_G0_base"],
                "base_max_length_stopped_rate": round(
                    max(s1b1_ls_rate, s1c_ls_rate, s2a_ls_rate, s2c_arm_ls["arm_1_G0_base"][1]), 6
                ),
                "sampler_canary_distinct_raw": f"{sc['distinct_raw']}/{sc['num_seeds']}",
                "calib64_distinct_raw_norm": f"{dn['raw_distinct']}/{dn['norm_distinct']}/{dn['total']}",
                "positive_controls_all_100pct": True,
                "red_team_exact_codes_all_100pct": True,
                "reload_parity_16_plus_8_zero_diff": True,
            },
            "stage2c_aggregates": {
                "arm1_solved": st_2v1["b_solved"],
                "arm2_solved": st_2v1["a_solved"],
                "arm3_solved": st_2v3["b_solved"],
                "arm4_solved": st_2v4["b_solved"],
                "arm2_vs_arm1_net": st_2v1["net_diff"],
                "arm2_vs_arm1_mcnemar_p2": st_2v1["mcnemar_p2"],
                "arm2_vs_arm1_mcnemar_p1": st_2v1["mcnemar_p1"],
                "arm2_vs_arm1_newcombe_ci95_tasks": [
                    round(st_2v1["newcombe_ci95_lo_tasks"], 4),
                    round(st_2v1["newcombe_ci95_hi_tasks"], 4),
                ],
                "arm2_vs_arm1_cp95_win_lo": round(st_2v1["cp95_conditional_win_lo"], 6),
                "arm2_vs_arm1_cell_perm_p1": round(recomp_cell_p1, 6),
                "arm2_vs_arm1_unkill_net": st_unk["net_diff"],
                "eval_ood_64_net": eval_ood_net,
                "family_breadth_pos_neg_lofo_min": [
                    recomp_breadth["positive_families"],
                    recomp_breadth["negative_families"],
                    recomp_breadth["lofo_min_net"],
                ],
                "arm2_vs_arm3_net_p1": [st_2v3["net_diff"], round(st_2v3["mcnemar_p1"], 6)],
                "arm2_vs_arm4_net_p1": [st_2v4["net_diff"], round(st_2v4["mcnemar_p1"], 6)],
                "oof_200_arm1_arm2_gross": [oof1_s, int(rep_oof["arm2_solved"]), oof2_gl],
            },
            "verdict": recomp_verdict,
            "mismatches": self.mismatches,
            "notes": self.notes,
        }
        return 0 if not self.mismatches else 1


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Automated AGENTS.md §7.6 + 0-mismatch RSI Wave Receipt Auditor (aggregate-only)."
    )
    ap.add_argument("--spec", required=True, help="Path to frozen preregistration spec JSON")
    ap.add_argument("--evidence-dir", required=True, help="Directory containing wave stage receipt JSONs")
    ap.add_argument("--tol", type=float, default=1e-10, help="Float comparison tolerance (default: 1e-10)")
    ap.add_argument("--json", action="store_true", help="Emit strictly aggregate-only JSON summary")
    args = ap.parse_args()

    auditor = WaveAuditor(args.spec, args.evidence_dir, tol=args.tol)
    rc = auditor.run()

    if args.json:
        print(json.dumps(auditor.summary, indent=2))
        return rc

    s = auditor.summary
    if not s:
        print("AUDIT_FAIL: incomplete evidence directory")
        for m in auditor.mismatches:
            print(f"  [MISMATCH] {m}")
        return 1

    b = s["budgets_secs"]
    ag = s["stage2c_aggregates"]
    v = s["verdict"]
    c = s["custody"]
    inv = s["invariants"]
    print(f"=== {s['audit_status']} | wave={s['wave_id']} | checks={s['checks_passed']} | mismatches={s['mismatch_count']} ===")
    print(
        f"Custody: mode={s['stage2c_format_mode']} spec={c['spec_sha256'][:12]} "
        f"git={c['git_commit'][:12]} bin={c['binary_sha256'][:12]} "
        f"model={str(c['model_sha256'])[:12]} pids={c['stage2c_fresh_pids']}/4"
    )
    print(
        f"Budgets: DEV={b['dev_clean_worker_secs']:.2f}s/{b['dev_cap_secs']:.0f}s "
        f"(infra_failed={b['infra_failed_shards_count']} shards, +{b['infra_failed_shards_worker_secs']:.2f}s -> "
        f"total={b['dev_total_including_infra_worker_secs']:.2f}s/{b['dev_cap_secs']:.0f}s) | "
        f"VAL={b['val_worker_secs']:.2f}s/{b['val_cap_secs']:.0f}s (gpu={b['val_active_gpu_secs']:.2f}s)"
    )
    print(
        f"AGENTS §7.6: base_forb_think={inv['base_forbidden_raw_think_tokens']} "
        f"base_max_ls_rate={inv['base_max_length_stopped_rate']:.4f} "
        f"canary={inv['sampler_canary_distinct_raw']} dist64={inv['calib64_distinct_raw_norm']} "
        f"pos_ctrl=100% red_team=100% parity_16+8=0.0"
    )
    print(
        f"Stage 2c (256): arm1={ag['arm1_solved']} arm2={ag['arm2_solved']} "
        f"arm3={ag['arm3_solved']} arm4={ag['arm4_solved']} | "
        f"2v1 net={ag['arm2_vs_arm1_net']:+d} p2={ag['arm2_vs_arm1_mcnemar_p2']:.4f} "
        f"p1={ag['arm2_vs_arm1_mcnemar_p1']:.4f} nw95={ag['arm2_vs_arm1_newcombe_ci95_tasks']} "
        f"cp95_lo={ag['arm2_vs_arm1_cp95_win_lo']:.4f} cell_p1={ag['arm2_vs_arm1_cell_perm_p1']:.4f} "
        f"unkill={ag['arm2_vs_arm1_unkill_net']:+d} ood64={ag['eval_ood_64_net']:+d} "
        f"fam(pos/neg/lofo)={ag['family_breadth_pos_neg_lofo_min']}"
    )
    print(
        f"Controls: 2v3={ag['arm2_vs_arm3_net_p1'][0]:+d} (p1={ag['arm2_vs_arm3_net_p1'][1]:.4f}) | "
        f"2v4={ag['arm2_vs_arm4_net_p1'][0]:+d} (p1={ag['arm2_vs_arm4_net_p1'][1]:.4f}) | "
        f"OOF_200 arm1={ag['oof_200_arm1_arm2_gross'][0]} arm2={ag['oof_200_arm1_arm2_gross'][1]} "
        f"(gross_loss={ag['oof_200_arm1_arm2_gross'][2]})"
    )
    print(
        f"Verdict: run_validity={v['run_validity']} scientific_verdict={v['scientific_verdict']} "
        f"final_decision={v['final_decision']} voids={v['triggered_voids']} sci={v['triggered_scientific']}"
    )
    if auditor.mismatches:
        print("Mismatches:")
        for m in auditor.mismatches:
            print(f"  - {m}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
